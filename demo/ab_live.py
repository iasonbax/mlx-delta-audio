"""Live microphone A/B race consuming `AudioStreamTracker` + `AudioSession` cleanly."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch
from stream_tracker import AudioStreamTracker, TrackerConfig

from .audio_io import open_native_mic_stream, save_wav_16k_mono, trim_silence
from .board import BoardState
from .inference import (
    MID_PROBE_MIN_TOKENS,
    MID_PROBE_STEP_TOKENS,
    decode_actions_streaming,
    prepare_turn_context,
    probe_mid_sentence_actions,
    save_ab_artifacts,
    transcribe_audio_embeds,
)
from .session_logger import SessionLogger

if TYPE_CHECKING:
    from session import AudioSession


def run_ab_live_loop(
    *,
    model: Any,
    processor: Any,
    model_id: str,
    session: AudioSession,
    encoder: StreamingAudioEncoder,
    board_stream: BoardState,
    board_batch: BoardState,
    stop_event: threading.Event,
    force_end_event: threading.Event,
    clear_event: threading.Event,
    shutdown_event: threading.Event,
    broadcast: Callable[[dict[str, Any]], None],
    logger: SessionLogger,
    wav_path: Path,
    out_path: Path,
    root_dir: Path,
) -> None:
    """Pure consumer of `AudioStreamTracker` racing Stream (left) vs Batch (right)."""
    stop_event.clear()
    force_end_event.clear()
    clear_event.clear()

    pcm_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=1024)
    turn_id = 0
    streamed_tokens = 0
    last_probe_tokens = 0
    first_preview_ts: float | None = None
    chunk_idx = 0
    chunk_files: list[str] = []
    board_before_summary = "empty"

    def _on_speech_start() -> None:
        nonlocal turn_id, streamed_tokens, last_probe_tokens, first_preview_ts, chunk_idx, chunk_files, board_before_summary
        turn_id = logger.next_turn_id()
        streamed_tokens = 0
        last_probe_tokens = 0
        first_preview_ts = None
        chunk_idx = 0
        chunk_files = []
        force_end_event.clear()

        # Sync Batch board to exact same pre-turn state as Stream
        snap = board_stream.clone()
        board_batch.shapes = snap.shapes
        board_batch.connectors = snap.connectors
        board_batch.cards = snap.cards
        board_batch.recent_turns = snap.recent_turns
        board_batch.bg = snap.bg
        board_batch.next_id = snap.next_id

        board_before_summary = prepare_turn_context(session, board_stream)
        broadcast(
            {
                "type": "ab_speech_start",
                "turn_id": turn_id,
                "board_stream": board_stream.to_dict(),
                "board_batch": board_batch.to_dict(),
            }
        )
        logger.log("ab_speech_start", {"turn_id": turn_id, "board_context": board_before_summary})

    tracker = AudioStreamTracker(
        encoder,
        session,
        mode="stream",
        config=TrackerConfig(rms_threshold=0.011, endpoint_silence_ms=950),
        on_speech_start=_on_speech_start,
    )

    broadcast({"type": "ab_live_state", "active": True})
    logger.log("ab_live_started", {"board": board_stream.summary_line()})
    mic_stream = open_native_mic_stream(pcm_q)
    mic_stream.start()
    stale_ticks = 0
    try:
        while not stop_event.is_set() and not shutdown_event.is_set():
            if clear_event.is_set():
                clear_event.clear()
                board_stream.clear()
                board_batch.clear()
                tracker.reset_utterance()
                session.reset_to_system()
                broadcast({"type": "board_sync", "mode": "stream", "board": board_stream.to_dict()})
                broadcast({"type": "board_sync", "mode": "batch", "board": board_batch.to_dict()})
                logger.log("ab_boards_cleared")

            ev = None
            try:
                frame = pcm_q.get(timeout=0.1)
                stale_ticks = 0
                rms_r = round(float(np.sqrt(np.mean(frame * frame) + 1e-12)), 4)
                broadcast({"type": "audio_frame", "mode": "stream", "rms": rms_r})
                broadcast({"type": "audio_frame", "mode": "batch", "rms": rms_r})
                ev = tracker.feed(frame)
            except queue.Empty:
                if tracker.in_speech and force_end_event.is_set():
                    force_end_event.clear()
                    ev = tracker.force_endpoint()
                else:
                    stale_ticks += 1
                    if stale_ticks >= 30:
                        stale_ticks = 0
                        logger.log("audio_stream_reopen", {"mode": "ab_live"})
                        try:
                            mic_stream.stop()
                            mic_stream.close()
                        except Exception:
                            pass
                        mic_stream = open_native_mic_stream(pcm_q)
                        mic_stream.start()

            if ev is None:
                continue

            if ev.kind in ("speech_start", "chunk_prefilled") and ev.new_tokens > 0:
                streamed_tokens += ev.new_tokens
                c_path = (
                    logger.save_chunk_wav(turn_id, chunk_idx, ev.chunk_pcm)
                    if ev.chunk_pcm is not None
                    else ""
                )
                if c_path:
                    chunk_files.append(c_path)
                chunk_idx += 1
                broadcast(
                    {
                        "type": "kv_progress",
                        "mode": "stream",
                        "tokens": streamed_tokens,
                        "prefill_ms": round(ev.prefill_ms, 1),
                        "kv_len": session.length,
                    }
                )
                logger.log(
                    "audio_chunk",
                    {
                        "turn_id": turn_id,
                        "mode": "ab_stream",
                        "chunk_idx": chunk_idx - 1,
                        "tokens": ev.new_tokens,
                        "total_tokens": streamed_tokens,
                        "encode_ms": round(ev.encode_ms, 1),
                        "prefill_ms": round(ev.prefill_ms, 1),
                        "kv_len": session.length,
                        "clip": c_path,
                    },
                    broadcast=False,
                )
                if (
                    ev.metrics.is_speech
                    and pcm_q.qsize() < 4
                    and streamed_tokens >= MID_PROBE_MIN_TOKENS
                    and streamed_tokens - last_probe_tokens >= MID_PROBE_STEP_TOKENS
                    and session.audio_open
                ):
                    probed = probe_mid_sentence_actions(session)
                    last_probe_tokens = streamed_tokens
                    if probed is not None:
                        raw_p, acts_p, p_ms = probed
                        if first_preview_ts is None:
                            first_preview_ts = time.perf_counter()
                        broadcast(
                            {
                                "type": "visual_preview",
                                "mode": "stream",
                                "tokens": streamed_tokens,
                                "raw": raw_p,
                                "actions": acts_p,
                                "board": board_stream.preview_actions(acts_p),
                            }
                        )
                        logger.log(
                            "mid_probe",
                            {
                                "turn_id": turn_id,
                                "mode": "ab_stream",
                                "tokens": streamed_tokens,
                                "probe_ms": round(p_ms, 1),
                                "raw_output": raw_p,
                                "parsed_actions": acts_p,
                            },
                        )

            if tracker.in_speech and force_end_event.is_set():
                force_end_event.clear()
                ev = tracker.force_endpoint()
                if ev is None:
                    continue

            if ev.kind != "utterance_end" or ev.telemetry is None:
                continue

            tel = ev.telemetry
            full_wav = ev.batch_waveform if ev.batch_waveform is not None else np.zeros(0, dtype=np.float32)
            save_wav_16k_mono(wav_path, trim_silence(full_wav))
            turn_clip_rel = logger.save_utterance_wav(turn_id, "ab", full_wav)

            # ── 1. LEFT (STREAM): tracker already flushed endpoint & opened model turn ──
            t_dec_s = time.perf_counter()
            broadcast({"type": "speech_end", "mode": "stream"})
            dec_s = decode_actions_streaming(
                session,
                board_stream,
                t_origin=t_dec_s,
                base_offset_ms=tel.endpoint_flush_ms,
                on_token=lambda piece, ttft: broadcast(
                    {"type": "token", "mode": "stream", "text": piece, "ttft_ms": ttft}
                ),
                on_step_board=lambda snap, count, ms: broadcast(
                    {"type": "visual_step", "mode": "stream", "board": snap, "count": count, "ms": round(ms, 1)}
                ),
            )
            stream_ttft_ms = dec_s.ttft_ms
            stream_visual_ms = dec_s.total_ms
            stream_first_vis_ms = (
                (first_preview_ts - t_dec_s) * 1000.0
                if first_preview_ts is not None
                else dec_s.first_action_ms
            )
            stream_raw = dec_s.raw
            stream_actions = dec_s.actions
            stream_board_snap = board_stream.apply_actions(stream_actions)

            broadcast(
                {
                    "type": "visual_done",
                    "mode": "stream",
                    "turn_id": turn_id,
                    "ttft_ms": round(stream_ttft_ms, 1),
                    "first_visual_ms": round(stream_first_vis_ms, 1),
                    "visual_ready_ms": round(stream_visual_ms, 1),
                    "decode_tokens": dec_s.decode_tokens,
                    "streamed_tokens": streamed_tokens,
                    "total_tokens": tel.audio_tokens,
                    "encode_ms": round(tel.encode_ms, 1),
                    "prefill_ms": round(tel.prefill_ms, 1),
                    "raw": stream_raw,
                    "actions": stream_actions,
                    "board": stream_board_snap,
                }
            )

            # ── 2. RIGHT (BATCH): runs on exact same live PCM ──
            prepare_turn_context(session, board_batch)
            t_end_b = time.perf_counter()
            broadcast({"type": "speech_end", "mode": "batch"})

            embeds_b, n_tok_b = encode_audio_batch(model, processor, full_wav)
            batch_enc_ms = (time.perf_counter() - t_end_b) * 1000.0

            t_pf_b = time.perf_counter()
            session.begin_audio_turn()
            session.audio_chunk(embeds_b, flush_now=False)
            session.end_audio_turn()
            batch_pf_ms = (time.perf_counter() - t_pf_b) * 1000.0
            broadcast(
                {
                    "type": "kv_progress",
                    "mode": "batch",
                    "tokens": n_tok_b,
                    "prefill_ms": round(batch_pf_ms, 1),
                    "kv_len": session.length,
                }
            )

            dec_b = decode_actions_streaming(
                session,
                board_batch,
                t_origin=t_end_b,
                base_offset_ms=0.0,
                on_token=lambda piece, ttft: broadcast(
                    {"type": "token", "mode": "batch", "text": piece, "ttft_ms": ttft}
                ),
                on_step_board=lambda snap, count, ms: broadcast(
                    {"type": "visual_step", "mode": "batch", "board": snap, "count": count, "ms": round(ms, 1)}
                ),
            )
            batch_ttft_ms = dec_b.ttft_ms
            batch_visual_ms = dec_b.total_ms
            batch_first_vis_ms = dec_b.first_action_ms
            batch_raw = dec_b.raw
            batch_actions = dec_b.actions
            batch_board_snap = board_batch.apply_actions(batch_actions)

            broadcast(
                {
                    "type": "visual_done",
                    "mode": "batch",
                    "turn_id": turn_id,
                    "ttft_ms": round(batch_ttft_ms, 1),
                    "first_visual_ms": round(batch_first_vis_ms, 1),
                    "visual_ready_ms": round(batch_visual_ms, 1),
                    "decode_tokens": dec_b.decode_tokens,
                    "streamed_tokens": 0,
                    "total_tokens": n_tok_b,
                    "encode_ms": round(batch_enc_ms, 1),
                    "prefill_ms": round(batch_pf_ms, 1),
                    "raw": batch_raw,
                    "actions": batch_actions,
                    "board": batch_board_snap,
                }
            )

            ttft_speedup = batch_ttft_ms / max(stream_ttft_ms, 1e-3)
            vis_speedup = batch_visual_ms / max(stream_visual_ms, 1e-3)
            broadcast(
                {
                    "type": "summary",
                    "stream_ttft_ms": stream_ttft_ms,
                    "batch_ttft_ms": batch_ttft_ms,
                    "stream_first_vis_ms": stream_first_vis_ms,
                    "batch_first_vis_ms": batch_first_vis_ms,
                    "stream_visual_ms": stream_visual_ms,
                    "batch_visual_ms": batch_visual_ms,
                    "ttft_speedup": ttft_speedup,
                    "vis_speedup": vis_speedup,
                }
            )

            transcript, tr_ms = transcribe_audio_embeds(session, embeds_b)
            if transcript:
                board_stream.record_turn_note(transcript)
                board_batch.record_turn_note(transcript)
            broadcast(
                {"type": "transcript", "mode": "ab", "turn_id": turn_id, "text": transcript, "clip": turn_clip_rel}
            )

            logger.log(
                "ab_turn_done",
                {
                    "turn_id": turn_id,
                    "duration_s": round(full_wav.size / SAMPLE_RATE, 2),
                    "silence_ms": round(tel.silence_ms, 1),
                    "skipped_silence_flush": tel.skipped_silence_flush,
                    "clip": turn_clip_rel,
                    "chunks": chunk_files,
                    "board_before": board_before_summary,
                    "board_after_stream": board_stream.summary_line(),
                    "board_after_batch": board_batch.summary_line(),
                    "transcript": transcript,
                    "transcript_ms": round(tr_ms, 1),
                    "stream_raw": stream_raw,
                    "stream_actions": stream_actions,
                    "stream_ttft_ms": round(stream_ttft_ms, 1),
                    "stream_visual_ms": round(stream_visual_ms, 1),
                    "stream_tail_flush_ms": round(tel.endpoint_flush_ms, 1),
                    "batch_raw": batch_raw,
                    "batch_actions": batch_actions,
                    "batch_ttft_ms": round(batch_ttft_ms, 1),
                    "batch_visual_ms": round(batch_visual_ms, 1),
                    "batch_encode_ms": round(batch_enc_ms, 1),
                    "batch_prefill_ms": round(batch_pf_ms, 1),
                    "ttft_speedup": round(ttft_speedup, 2),
                },
            )

            result = {
                "model": model_id,
                "duration_s": round(full_wav.size / SAMPLE_RATE, 2),
                "audio_tokens": int(n_tok_b),
                "transcript": transcript,
                "stream": {
                    "streamed_during_speech_tokens": streamed_tokens,
                    "bg_encode_ms": round(tel.encode_ms, 1),
                    "bg_prefill_ms": round(tel.prefill_ms, 1),
                    "tail_flush_ms": round(tel.endpoint_flush_ms, 1),
                    "ttft_after_speech_ms": round(stream_ttft_ms, 1),
                    "visual_ready_ms": round(stream_visual_ms, 1),
                    "raw": stream_raw,
                    "actions": stream_actions,
                },
                "batch": {
                    "encode_ms": round(batch_enc_ms, 1),
                    "prefill_ms": round(batch_pf_ms, 1),
                    "ttft_after_speech_ms": round(batch_ttft_ms, 1),
                    "visual_ready_ms": round(batch_visual_ms, 1),
                    "raw": batch_raw,
                    "actions": batch_actions,
                },
                "ttft_speedup": round(ttft_speedup, 2),
                "visual_speedup": round(vis_speedup, 2),
            }
            save_ab_artifacts(result, out_path, root_dir)
            # Keep buffered pcm_q frames intact so speech spoken during Batch is NEVER lost!
    finally:
        try:
            mic_stream.stop()
            mic_stream.close()
        except Exception:
            pass
        broadcast({"type": "ab_live_state", "active": False})
        logger.log("ab_live_stopped")
