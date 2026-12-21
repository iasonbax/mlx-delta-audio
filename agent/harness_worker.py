"""Warm Python MLX worker driven by macOS AudioHarness.app over stdin/stdout JSON-lines.

Connects to the native Swift `AVAudioEngine` Unix-domain bridge (`/tmp/audio-harness.sock`)
to receive AEC-cleaned 16 kHz mono float32 PCM frames, streams audio tokens directly into
Gemma 4's open KV cache, and reports live token/latency telemetry back to the Menu Bar HUD.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time
from typing import Any

import numpy as np

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch
from model_compat import DEFAULT_MODEL, RECOMMENDED_MODELS, list_cached_models
from session import AudioSession, DEFAULT_SYSTEM, load_gemma4_audio
from stream_tracker import AudioStreamTracker, TrackerConfig

AUDIO_SOCKET_PATH = "/tmp/audio-harness.sock"

_emit_lock = threading.Lock()


def emit(event: dict[str, Any]) -> None:
    with _emit_lock:
        sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
        sys.stdout.flush()


class AudioBridgeClient:
    """Connects to Swift AudioCapture Unix socket and pulls 16 kHz float32 PCM frames."""

    def __init__(self, path: str = AUDIO_SOCKET_PATH):
        self.path = path
        self.sock: socket.socket | None = None

    def connect(self, timeout: float = 5.0) -> None:
        self.close()
        deadline = time.monotonic() + timeout
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(1.0)
                s.connect(self.path)
                self.sock = s
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.1)
        raise RuntimeError(f"Audio bridge socket {self.path} unreachable: {last_err}")

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        chunks = []
        rem = n
        while rem > 0:
            part = self.sock.recv(rem)
            if not part:
                raise EOFError("Audio bridge disconnected")
            chunks.append(part)
            rem -= len(part)
        return b"".join(chunks)

    def _recv_line(self) -> dict[str, Any]:
        assert self.sock is not None
        buf = bytearray()
        while True:
            ch = self.sock.recv(1)
            if not ch:
                raise EOFError("Audio bridge closed")
            if ch == b"\n":
                return json.loads(buf.decode("utf-8"))
            buf.extend(ch)

    def pull_pcm(self, max_samples: int = 1280) -> tuple[np.ndarray, float]:
        """Requests up to `max_samples` (80 ms @ 16 kHz) of AEC-cleaned float32 PCM."""
        assert self.sock is not None
        req = json.dumps({"cmd": "pull_pcm", "max_samples": max_samples}) + "\n"
        self.sock.sendall(req.encode("utf-8"))
        hdr = self._recv_line()
        n_bytes = int(hdr.get("bytes", 0))
        rms = float(hdr.get("rms", 0.0))
        if n_bytes <= 0:
            return np.zeros(0, dtype=np.float32), rms
        raw = self._recv_exact(n_bytes)
        pcm = np.frombuffer(raw, dtype="<f4").copy()
        return pcm, rms


class WorkerState:
    def __init__(self):
        self.model = None
        self.processor = None
        self.model_id: str | None = None
        self.session: AudioSession | None = None
        self.encoder: StreamingAudioEncoder | None = None
        self.stop_event = threading.Event()
        self.listen_thread: threading.Thread | None = None
        self.lock = threading.Lock()

    def report_models(self) -> None:
        cached = list_cached_models()
        items = []
        for entry in RECOMMENDED_MODELS:
            mid = entry["id"]
            items.append(
                {
                    "id": mid,
                    "label": entry["label"],
                    "cached": mid in cached,
                    "size_gb": cached.get(mid, entry["est_gb"]),
                    "notes": entry["notes"],
                }
            )
        emit({"event": "models", "models": items, "loaded": self.model_id})

    def load_model(self, model_id: str, system_prompt: str = DEFAULT_SYSTEM, think: bool = False) -> None:
        emit({"event": "status", "message": f"Lade {model_id} …"})
        try:
            model, processor, check = load_gemma4_audio(model_id)
            session = AudioSession(
                model, processor, system_prompt=system_prompt, enable_thinking=think
            )
            encoder = StreamingAudioEncoder(model, processor)
            with self.lock:
                self.model = model
                self.processor = processor
                self.model_id = model_id
                self.session = session
                self.encoder = encoder
            emit(
                {
                    "event": "model_loaded",
                    "model": model_id,
                    "audio_ms_per_token": check.audio_ms_per_token,
                    "chunk_tokens": check.chunk_tokens,
                    "warnings": list(check.warnings),
                }
            )
            self.report_models()
        except Exception as exc:
            emit({"event": "error", "message": str(exc)})

    def stop_listening(self) -> None:
        self.stop_event.set()
        t = self.listen_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self.listen_thread = None
        emit({"event": "stopped"})

    def start_listening(
        self,
        *,
        mode: str = "stream",
        model_id: str | None = None,
        think: bool = False,
        rms_threshold: float = 0.012,
        endpoint_ms: int = 550,
        barge_in: bool = True,
    ) -> None:
        self.stop_listening()
        target_model = model_id or self.model_id or DEFAULT_MODEL
        if self.model is None or self.model_id != target_model:
            self.load_model(target_model, think=think)
            if self.model is None:
                return

        assert self.session is not None and self.encoder is not None
        self.session.enable_thinking = think
        self.stop_event.clear()

        def _loop():
            bridge = AudioBridgeClient()
            try:
                bridge.connect(timeout=5.0)
            except Exception as exc:
                emit({"event": "error", "message": str(exc)})
                return

            tracker = AudioStreamTracker(
                self.encoder,
                self.session,
                mode=mode,
                config=TrackerConfig(
                    rms_threshold=rms_threshold,
                    endpoint_silence_ms=endpoint_ms,
                ),
            )
            emit({"event": "listening", "mode": mode, "model": self.model_id})

            last_level_emit = 0.0
            try:
                while not self.stop_event.is_set():
                    pcm, rms = bridge.pull_pcm(max_samples=1280)
                    now = time.monotonic()
                    if now - last_level_emit >= 0.06:
                        emit(
                            {
                                "event": "level",
                                "rms": round(rms, 4),
                                "in_speech": tracker.in_speech,
                                "kv_len": self.session.length,
                            }
                        )
                        last_level_emit = now

                    if pcm.size == 0:
                        time.sleep(0.02)
                        continue

                    ev = tracker.feed(pcm)
                    if ev.kind == "speech_start":
                        emit({"event": "speech_start", "rms": round(ev.metrics.rms, 4)})
                    elif ev.kind == "chunk_prefilled":
                        emit(
                            {
                                "event": "chunk_prefilled",
                                "tokens": ev.new_tokens,
                                "encode_ms": round(ev.encode_ms, 1),
                                "prefill_ms": round(ev.prefill_ms, 1),
                                "kv_len": self.session.length,
                            }
                        )
                    elif ev.kind == "utterance_end":
                        tel = ev.telemetry
                        if mode == "batch" and ev.batch_waveform is not None:
                            t0 = time.perf_counter()
                            embeds, n_tok = encode_audio_batch(
                                self.model, self.processor, ev.batch_waveform
                            )
                            enc_ms = (time.perf_counter() - t0) * 1000.0
                            self.session.begin_audio_turn()
                            self.session.audio_chunk(embeds, flush_now=False)
                            pf_ms = self.session.end_audio_turn()
                            after_end_ms = (time.perf_counter() - t0) * 1000.0
                            audio_tokens = n_tok
                        else:
                            after_end_ms = tel.endpoint_flush_ms if tel else 0.0
                            enc_ms = tel.encode_ms if tel else 0.0
                            pf_ms = tel.prefill_ms if tel else 0.0
                            audio_tokens = tel.audio_tokens if tel else 0

                        emit(
                            {
                                "event": "turn_start",
                                "mode": mode,
                                "audio_tokens": audio_tokens,
                                "endpoint_flush_ms": round(after_end_ms, 1),
                            }
                        )

                        def _abort() -> bool:
                            if self.stop_event.is_set():
                                return True
                            if not barge_in:
                                return False
                            p, _ = bridge.pull_pcm(max_samples=1280)
                            if p.size > 0 and tracker.check_barge_in(p):
                                emit({"event": "barge_in"})
                                return True
                            return False

                        full_parts: list[str] = []
                        last_st = None
                        for piece, st in self.session.stream_answer(
                            max_tokens=20000, abort_check=_abort
                        ):
                            full_parts.append(piece)
                            last_st = st
                            emit({"event": "token", "text": piece})

                        ttft_ms = after_end_ms + (last_st.ttft_ms if last_st else 0.0)
                        emit(
                            {
                                "event": "turn_done",
                                "mode": mode,
                                "text": "".join(full_parts).strip(),
                                "audio_tokens": audio_tokens,
                                "encode_ms": round(enc_ms, 1),
                                "prefill_ms": round(pf_ms, 1),
                                "endpoint_flush_ms": round(after_end_ms, 1),
                                "ttft_ms": round(ttft_ms, 1),
                                "decode_ms": round(last_st.decode_ms if last_st else 0.0, 1),
                                "output_tokens": last_st.tokens if last_st else 0,
                                "aborted": bool(last_st and last_st.aborted),
                                "kv_len": self.session.length,
                            }
                        )
            except Exception as exc:
                if not self.stop_event.is_set():
                    emit({"event": "error", "message": str(exc)})
            finally:
                bridge.close()

        self.listen_thread = threading.Thread(target=_loop, daemon=True)
        self.listen_thread.start()

    def send_text(self, text: str) -> None:
        if self.session is None:
            emit({"event": "error", "message": "Kein Modell geladen."})
            return
        pf_ms = self.session.add_text_user_turn(text)
        emit({"event": "turn_start", "mode": "text", "audio_tokens": 0, "endpoint_flush_ms": round(pf_ms, 1)})
        parts: list[str] = []
        last_st = None
        for piece, st in self.session.stream_answer(max_tokens=20000):
            parts.append(piece)
            last_st = st
            emit({"event": "token", "text": piece})
        emit(
            {
                "event": "turn_done",
                "mode": "text",
                "text": "".join(parts).strip(),
                "audio_tokens": 0,
                "encode_ms": 0.0,
                "prefill_ms": round(pf_ms, 1),
                "endpoint_flush_ms": round(pf_ms, 1),
                "ttft_ms": round(pf_ms + (last_st.ttft_ms if last_st else 0.0), 1),
                "decode_ms": round(last_st.decode_ms if last_st else 0.0, 1),
                "output_tokens": last_st.tokens if last_st else 0,
                "aborted": False,
                "kv_len": self.session.length,
            }
        )


def main() -> None:
    state = WorkerState()
    state.report_models()
    emit({"event": "ready"})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            cmd = json.loads(raw)
        except json.JSONDecodeError:
            continue

        action = cmd.get("cmd")
        if action == "list_models":
            state.report_models()
        elif action == "load_model":
            state.load_model(
                str(cmd.get("model", DEFAULT_MODEL)),
                system_prompt=str(cmd.get("system", DEFAULT_SYSTEM)),
                think=bool(cmd.get("think", False)),
            )
        elif action == "start_listen":
            state.start_listening(
                mode=str(cmd.get("mode", "stream")),
                model_id=cmd.get("model"),
                think=bool(cmd.get("think", False)),
                rms_threshold=float(cmd.get("rms_threshold", 0.012)),
                endpoint_ms=int(cmd.get("endpoint_ms", 550)),
                barge_in=bool(cmd.get("barge_in", True)),
            )
        elif action == "stop":
            state.stop_listening()
        elif action == "reset":
            if state.session is not None:
                state.session.reset_to_system()
                emit({"event": "reset_done", "kv_len": state.session.length})
        elif action == "send_text":
            state.send_text(str(cmd.get("text", "")))
        elif action == "quit":
            state.stop_listening()
            break


if __name__ == "__main__":
    main()
