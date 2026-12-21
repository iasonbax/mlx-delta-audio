"""Single-GPU-thread studio controller orchestrating Live Voice, Text turns, and A/B races."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch
from session import AudioSession, load_gemma4_audio
from stream_tracker import AudioStreamTracker, TrackerConfig

from .ab_live import run_ab_live_loop
from .ab_replay import run_ab_replay
from .audio_io import open_native_mic_stream
from .board import BoardState
from .inference import (
    MID_PROBE_MIN_TOKENS,
    MID_PROBE_STEP_TOKENS,
    decode_actions_streaming,
    prepare_turn_context,
    probe_mid_sentence_actions,
    transcribe_audio_embeds,
)
from .prompts import VISUAL_SYSTEM_PROMPT
from .session_logger import SessionLogger


class AudioStudioController:
    """Coordinates live continuous voice streaming, text turns, and A/B benchmarks.

    All MLX GPU work runs strictly on one dedicated `_gpu_thread` so Metal streams
    are never crossed across OS threads.
    """

    def __init__(self, model_id: str, wav_path: Path, out_path: Path, root_dir: Path):
        self.model_id = model_id
        self.wav_path = wav_path
        self.out_path = out_path
        self.root_dir = root_dir

        self.model = None
        self.processor = None
        self.session: AudioSession | None = None
        self.encoder: StreamingAudioEncoder | None = None

        self.board_live = BoardState()
        self.board_stream = BoardState()
        self.board_batch = BoardState()

        self.clients: list[queue.Queue[str]] = []
        self.client_lock = threading.Lock()
        self.history: list[str] = []

        self.logger = SessionLogger(root_dir, model_id, on_event=self.broadcast)

        self._cmd_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._live_stop = threading.Event()
        self._live_clear = threading.Event()
        self._ab_stop = threading.Event()
        self._ab_clear = threading.Event()
        self._ab_force_end = threading.Event()
        self._live_running = threading.Event()
        self._ab_running = threading.Event()
        self._ready = threading.Event()
        self._load_error: Exception | None = None
        self._shutdown = threading.Event()

        self._gpu_thread = threading.Thread(target=self._gpu_main, name="mlx-gpu", daemon=True)
        self._gpu_thread.start()

    def wait_until_ready(self) -> None:
        self._ready.wait()
        if self._load_error is not None:
            raise self._load_error

    def _gpu_main(self) -> None:
        try:
            self.model, self.processor, _ = load_gemma4_audio(self.model_id)
            self.session = AudioSession(
                self.model,
                self.processor,
                system_prompt=VISUAL_SYSTEM_PROMPT,
                enable_thinking=False,
            )
            self.encoder = StreamingAudioEncoder(self.model, self.processor)
            _ = encode_audio_batch(
                self.model, self.processor, np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)
            )
            warm_emb = self.encoder.push_pcm(np.zeros(int(SAMPLE_RATE * 0.6), dtype=np.float32))
            if warm_emb is not None:
                self.session.begin_audio_turn()
                self.session.audio_chunk(warm_emb, flush_now=True)
                self.session.end_audio_turn()
                self.session.answer(max_tokens=2, close_turn=False)
            self.encoder.reset()
            self.session.reset_to_system()
            self.logger.log("model_ready", {"model": self.model_id, "sys_kv_len": self.session.length})
        except Exception as exc:
            self._load_error = exc
            self._ready.set()
            return
        self._ready.set()

        while not self._shutdown.is_set():
            try:
                cmd, payload = self._cmd_q.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                if cmd == "live":
                    self._run_live_loop()
                elif cmd == "ab_live":
                    assert self.session is not None and self.encoder is not None
                    self._ab_running.set()
                    try:
                        run_ab_live_loop(
                            model=self.model,
                            processor=self.processor,
                            model_id=self.model_id,
                            session=self.session,
                            encoder=self.encoder,
                            board_stream=self.board_stream,
                            board_batch=self.board_batch,
                            stop_event=self._ab_stop,
                            force_end_event=self._ab_force_end,
                            clear_event=self._ab_clear,
                            shutdown_event=self._shutdown,
                            broadcast=self.broadcast,
                            logger=self.logger,
                            wav_path=self.wav_path,
                            out_path=self.out_path,
                            root_dir=self.root_dir,
                        )
                    finally:
                        self._ab_running.clear()
                elif cmd == "reset":
                    assert self.session is not None and self.encoder is not None
                    self.board_live.clear()
                    self.session.reset_to_system()
                    self.encoder.reset()
                    self.broadcast({"type": "board_sync", "mode": "live", "board": self.board_live.to_dict()})
                    self.logger.log("live_reset")
                elif cmd == "clear_board":
                    assert self.session is not None
                    self.board_live.clear()
                    prepare_turn_context(self.session, self.board_live)
                    self.broadcast({"type": "board_sync", "mode": "live", "board": self.board_live.to_dict()})
                    self.logger.log("live_board_cleared")
                elif cmd == "clear_ab":
                    self.board_stream.clear()
                    self.board_batch.clear()
                    self.broadcast({"type": "board_sync", "mode": "stream", "board": self.board_stream.to_dict()})
                    self.broadcast({"type": "board_sync", "mode": "batch", "board": self.board_batch.to_dict()})
                    self.logger.log("ab_boards_cleared")
                elif cmd == "move_shape":
                    mode = str(payload.get("mode", "live"))
                    board = self._board_for_mode(mode)
                    board.update_shape_coords(
                        str(payload.get("uid", "")),
                        float(payload.get("x", 50.0)),
                        float(payload.get("y", 50.0)),
                    )
                elif cmd == "text":
                    self._run_text_turn(str(payload.get("text", "")))
                elif cmd == "ab":
                    assert self.session is not None and self.encoder is not None
                    done_ev = payload.get("done_event")
                    result_box = payload.get("result_box")
                    res = run_ab_replay(
                        model=self.model,
                        processor=self.processor,
                        model_id=self.model_id,
                        session=self.session,
                        encoder=self.encoder,
                        board_stream=self.board_stream,
                        board_batch=self.board_batch,
                        wav=payload["wav"],
                        broadcast=self.broadcast,
                        logger=self.logger,
                        out_path=self.out_path,
                        root_dir=self.root_dir,
                        play_audio=bool(payload.get("play_audio", False)),
                        realtime_pacing=bool(payload.get("realtime_pacing", True)),
                        pause_between_s=float(payload.get("pause_between_s", 1.2)),
                    )
                    if result_box is not None:
                        result_box["result"] = res
                    if done_ev is not None:
                        done_ev.set()
            except Exception as exc:
                print(f"[mlx-gpu error] {exc}", file=sys.stderr, flush=True)
                self.logger.log("gpu_error", {"cmd": cmd, "error": str(exc)})
                self.broadcast({"type": "init", "model": self.model_id, "status": f"Fehler: {exc}"})
                if cmd == "ab" and payload.get("done_event") is not None:
                    payload["done_event"].set()

    def _board_for_mode(self, mode: str) -> BoardState:
        if mode == "stream":
            return self.board_stream
        if mode == "batch":
            return self.board_batch
        return self.board_live

    def broadcast(self, event: dict[str, Any]) -> None:
        msg = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        with self.client_lock:
            self.history.append(msg)
            if len(self.history) > 400:
                self.history = self.history[-200:]
            dead = []
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.clients.remove(q)

    def start_live(self) -> None:
        self._ab_stop.set()
        if self._live_running.is_set() and not self._live_stop.is_set():
            return
        self._live_stop.clear()
        self._cmd_q.put(("live", {}))

    def stop_live(self) -> None:
        self._live_stop.set()

    def start_ab_live(self) -> None:
        self._live_stop.set()
        if self._ab_running.is_set() and not self._ab_stop.is_set():
            return
        self._ab_stop.clear()
        self._ab_force_end.clear()
        self._cmd_q.put(("ab_live", {}))

    def stop_ab_live(self) -> None:
        self._ab_stop.set()

    def flush_ab_live(self) -> None:
        self._ab_force_end.set()

    def reset_live(self) -> None:
        self._live_stop.set()
        self._ab_stop.set()
        self._cmd_q.put(("reset", {}))

    def clear_live_board(self) -> None:
        if self._live_running.is_set():
            self._live_clear.set()
        else:
            self._cmd_q.put(("clear_board", {}))

    def clear_ab_boards(self) -> None:
        if self._ab_running.is_set():
            self._ab_clear.set()
        else:
            self._cmd_q.put(("clear_ab", {}))

    def move_shape(self, mode: str, uid: str, x: float, y: float) -> None:
        self._cmd_q.put(("move_shape", {"mode": mode, "uid": uid, "x": x, "y": y}))

    def send_text(self, text: str) -> None:
        was_live = not self._live_stop.is_set()
        self._live_stop.set()
        self._cmd_q.put(("text", {"text": text}))
        if was_live:
            self._cmd_q.put(("live", {}))

    def run_ab_race(
        self,
        wav: np.ndarray,
        *,
        play_audio: bool = False,
        realtime_pacing: bool = True,
        pause_between_s: float = 1.2,
    ) -> dict[str, Any]:
        self.stop_live()
        done_ev = threading.Event()
        box: dict[str, Any] = {}
        self._cmd_q.put(
            (
                "ab",
                {
                    "wav": wav,
                    "play_audio": play_audio,
                    "realtime_pacing": realtime_pacing,
                    "pause_between_s": pause_between_s,
                    "done_event": done_ev,
                    "result_box": box,
                },
            )
        )
        done_ev.wait()
        return box.get("result", {})

    def _run_live_loop(self) -> None:
        assert self.session is not None and self.encoder is not None
        self._live_stop.clear()
        self._live_clear.clear()
        self._live_running.set()

        pcm_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=512)
        tracker = AudioStreamTracker(
            self.encoder,
            self.session,
            mode="stream",
            config=TrackerConfig(rms_threshold=0.011, endpoint_silence_ms=750),
        )

        self.broadcast({"type": "live_state", "active": True})
        board_before = prepare_turn_context(self.session, self.board_live)
        self.logger.log("live_started", {"board": board_before})

        tokens_in_turn = 0
        last_probe_tokens = 0
        turn_id = 0
        chunk_idx = 0
        chunk_files: list[str] = []

        mic_stream = open_native_mic_stream(pcm_q)
        mic_stream.start()
        stale_ticks = 0
        try:
            while not self._live_stop.is_set() and not self._shutdown.is_set():
                if self._live_clear.is_set():
                    self._live_clear.clear()
                    self.board_live.clear()
                    tracker.reset_utterance()
                    board_before = prepare_turn_context(self.session, self.board_live)
                    self.broadcast({"type": "board_sync", "mode": "live", "board": self.board_live.to_dict()})
                    self.logger.log("live_board_cleared")

                try:
                    frame = pcm_q.get(timeout=0.12)
                    stale_ticks = 0
                except queue.Empty:
                    stale_ticks += 1
                    if stale_ticks >= 25:
                        stale_ticks = 0
                        self.logger.log("audio_stream_reopen", {"mode": "live"})
                        try:
                            mic_stream.stop()
                            mic_stream.close()
                        except Exception:
                            pass
                        mic_stream = open_native_mic_stream(pcm_q)
                        mic_stream.start()
                    continue

                rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
                self.broadcast({"type": "audio_frame", "mode": "live", "rms": round(rms, 4)})

                ev = tracker.feed(frame)
                if ev.kind == "speech_start":
                    turn_id = self.logger.next_turn_id()
                    tokens_in_turn = ev.new_tokens
                    last_probe_tokens = 0
                    chunk_idx = 0
                    chunk_files = []
                    board_before = self.board_live.summary_line()
                    self.logger.log("live_speech_start", {"turn_id": turn_id, "board_context": board_before})
                    if ev.new_tokens > 0:
                        if ev.chunk_pcm is not None:
                            chunk_files.append(self.logger.save_chunk_wav(turn_id, chunk_idx, ev.chunk_pcm))
                        chunk_idx += 1
                        self.broadcast(
                            {
                                "type": "kv_progress",
                                "mode": "live",
                                "tokens": tokens_in_turn,
                                "prefill_ms": round(ev.prefill_ms, 1),
                                "kv_len": self.session.length,
                            }
                        )
                elif ev.kind == "chunk_prefilled":
                    tokens_in_turn += ev.new_tokens
                    if ev.chunk_pcm is not None:
                        chunk_files.append(self.logger.save_chunk_wav(turn_id, chunk_idx, ev.chunk_pcm))
                    chunk_idx += 1
                    self.broadcast(
                        {
                            "type": "kv_progress",
                            "mode": "live",
                            "tokens": tokens_in_turn,
                            "prefill_ms": round(ev.prefill_ms, 1),
                            "kv_len": self.session.length,
                        }
                    )
                    if (
                        ev.metrics.is_speech
                        and pcm_q.qsize() < 4
                        and tokens_in_turn >= MID_PROBE_MIN_TOKENS
                        and tokens_in_turn - last_probe_tokens >= MID_PROBE_STEP_TOKENS
                        and self.session.audio_open
                    ):
                        probed = probe_mid_sentence_actions(self.session)
                        last_probe_tokens = tokens_in_turn
                        if probed is not None:
                            raw_p, acts_p, p_ms = probed
                            self.broadcast(
                                {
                                    "type": "visual_preview",
                                    "mode": "live",
                                    "tokens": tokens_in_turn,
                                    "raw": raw_p,
                                    "actions": acts_p,
                                    "board": self.board_live.preview_actions(acts_p),
                                }
                            )
                            self.logger.log(
                                "mid_probe",
                                {
                                    "turn_id": turn_id,
                                    "mode": "live",
                                    "tokens": tokens_in_turn,
                                    "probe_ms": round(p_ms, 1),
                                    "raw_output": raw_p,
                                    "parsed_actions": acts_p,
                                },
                            )
                elif ev.kind == "utterance_end":
                    tel = ev.telemetry
                    t_end = time.perf_counter()
                    self.broadcast({"type": "speech_end", "mode": "live"})

                    def _abort() -> bool:
                        if self._live_stop.is_set() or self._shutdown.is_set():
                            return True
                        while not pcm_q.empty():
                            try:
                                f = pcm_q.get_nowait()
                            except queue.Empty:
                                break
                            if tracker.check_barge_in(f):
                                return True
                        return False

                    dec = decode_actions_streaming(
                        self.session,
                        self.board_live,
                        t_origin=t_end,
                        base_offset_ms=tel.endpoint_flush_ms if tel else 0.0,
                        abort_check=_abort,
                        on_step_board=lambda snap, count, ms: self.broadcast(
                            {"type": "visual_step", "mode": "live", "board": snap, "count": count, "ms": round(ms, 1)}
                        ),
                    )
                    ttft_ms = dec.ttft_ms
                    vis_ms = dec.total_ms
                    raw = dec.raw
                    actions = dec.actions
                    board_snap = self.board_live.apply_actions(actions)

                    full_wav = (
                        ev.batch_waveform
                        if ev.batch_waveform is not None
                        else np.zeros(0, dtype=np.float32)
                    )
                    clip_rel = self.logger.save_utterance_wav(turn_id, "live", full_wav)

                    self.broadcast(
                        {
                            "type": "visual_done",
                            "mode": "live",
                            "turn_id": turn_id,
                            "source": "Voice",
                            "ttft_ms": round(ttft_ms or vis_ms, 1),
                            "visual_ready_ms": round(vis_ms, 1),
                            "total_tokens": tel.audio_tokens if tel else 0,
                            "kv_len": self.session.length,
                            "raw": raw,
                            "actions": actions,
                            "board": board_snap,
                            "clip": clip_rel,
                        }
                    )

                    # Post-turn verbatim transcript (aborts instantly if user speaks again)
                    transcript = ""
                    tr_ms = 0.0
                    if full_wav.size > 0 and self.model is not None and self.processor is not None:
                        embeds_t, _ = encode_audio_batch(self.model, self.processor, full_wav)
                        transcript, tr_ms = transcribe_audio_embeds(
                            self.session, embeds_t, abort_check=_abort
                        )
                        if transcript:
                            self.board_live.record_turn_note(transcript)
                            self.broadcast(
                                {
                                    "type": "transcript",
                                    "mode": "live",
                                    "turn_id": turn_id,
                                    "text": transcript,
                                    "clip": clip_rel,
                                }
                            )

                    self.logger.log(
                        "live_turn_done",
                        {
                            "turn_id": turn_id,
                            "duration_s": round(full_wav.size / SAMPLE_RATE, 2),
                            "clip": clip_rel,
                            "chunks": chunk_files,
                            "board_before": board_before,
                            "board_after": self.board_live.summary_line(),
                            "transcript": transcript,
                            "transcript_ms": round(tr_ms, 1),
                            "raw_output": raw,
                            "parsed_actions": actions,
                            "ttft_ms": round(ttft_ms or vis_ms, 1),
                            "visual_ready_ms": round(vis_ms, 1),
                            "audio_tokens": tel.audio_tokens if tel else 0,
                            "endpoint_flush_ms": round(tel.endpoint_flush_ms, 1) if tel else 0.0,
                            "skipped_silence_flush": tel.skipped_silence_flush if tel else False,
                        },
                    )

                    prepare_turn_context(self.session, self.board_live)
                    tokens_in_turn = 0
                    last_probe_tokens = 0
        finally:
            try:
                mic_stream.stop()
                mic_stream.close()
            except Exception:
                pass
            self._live_running.clear()
            self.broadcast({"type": "live_state", "active": False})
            self.logger.log("live_stopped")

    def _run_text_turn(self, text: str) -> None:
        assert self.session is not None
        turn_id = self.logger.next_turn_id()
        t0 = time.perf_counter()
        board_before = prepare_turn_context(self.session, self.board_live)
        if self.session.turn_open:
            self.session.text(f"{text}<turn|>\n<|turn>model\n")
            self.session.turn_open = False
            self.session.flush()
        else:
            self.session.add_text_user_turn(text)

        dec = decode_actions_streaming(
            self.session,
            self.board_live,
            t_origin=t0,
            on_step_board=lambda snap, count, ms: self.broadcast(
                {"type": "visual_step", "mode": "live", "board": snap, "count": count, "ms": round(ms, 1)}
            ),
        )
        ttft_ms = dec.ttft_ms
        vis_ms = dec.total_ms
        raw = dec.raw
        actions = dec.actions
        board_snap = self.board_live.apply_actions(actions)
        self.board_live.record_turn_note(text)
        prepare_turn_context(self.session, self.board_live)

        self.broadcast(
            {
                "type": "visual_done",
                "mode": "live",
                "turn_id": turn_id,
                "source": "Text",
                "ttft_ms": round(ttft_ms or vis_ms, 1),
                "visual_ready_ms": round(vis_ms, 1),
                "total_tokens": 0,
                "kv_len": self.session.length,
                "raw": raw,
                "actions": actions,
                "board": board_snap,
            }
        )
        self.logger.log(
            "text_turn_done",
            {
                "turn_id": turn_id,
                "input_text": text,
                "board_before": board_before,
                "board_after": self.board_live.summary_line(),
                "raw_output": raw,
                "parsed_actions": actions,
                "ttft_ms": round(ttft_ms or vis_ms, 1),
                "visual_ready_ms": round(vis_ms, 1),
            },
        )
