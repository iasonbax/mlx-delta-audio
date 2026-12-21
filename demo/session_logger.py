"""Structured debug logger for voice turns, audio snippets, and model internals.

Writes each studio run to `logs/sessions/<timestamp>/`:
  - `events.jsonl`: every button press, VAD event, chunk prefill, mid-sentence
    probe, model JSON output, board diff, latency breakdown, and verbatim transcript.
  - `clips/turn_XXX_<mode>.wav`: exact 16 kHz mono WAV of each spoken utterance.
  - `clips/turn_XXX_chunks/chunk_YYY.wav`: exact streamed audio snippets fed into
    the causal Conformer encoder (for bit-accurate debugging & replay).
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .audio_io import SAMPLE_RATE, save_wav_16k_mono


class SessionLogger:
    """Thread-safe JSONL + WAV snippet logger with live UI broadcast hook."""

    def __init__(
        self,
        root_dir: Path,
        model_id: str,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ):
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_dir = root_dir / "logs" / "sessions" / stamp
        self.clips_dir = self.session_dir / "clips"
        self.events_path = self.session_dir / "events.jsonl"
        self.clips_dir.mkdir(parents=True, exist_ok=True)

        self.model_id = model_id
        self._on_event = on_event
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self._turn_seq = 0
        self._recent: deque[dict[str, Any]] = deque(maxlen=150)

        self.log("session_init", {"model": model_id, "session_dir": str(self.session_dir)})

    def next_turn_id(self) -> int:
        with self._lock:
            self._turn_seq += 1
            return self._turn_seq

    def save_utterance_wav(self, turn_id: int, mode: str, pcm: np.ndarray) -> str:
        """Saves full spoken utterance WAV and returns relative path inside session dir."""
        if pcm is None or pcm.size == 0:
            return ""
        rel = f"clips/turn_{turn_id:03d}_{mode}.wav"
        save_wav_16k_mono(self.session_dir / rel, pcm)
        return rel

    def save_chunk_wav(self, turn_id: int, chunk_idx: int, pcm: np.ndarray) -> str:
        """Saves an individual streamed PCM snippet for debugging encoder boundaries."""
        if pcm is None or pcm.size == 0:
            return ""
        rel = f"clips/turn_{turn_id:03d}_chunks/chunk_{chunk_idx:03d}.wav"
        save_wav_16k_mono(self.session_dir / rel, pcm)
        return rel

    def log(self, kind: str, data: dict[str, Any] | None = None, *, broadcast: bool = True) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "elapsed_ms": round((time.perf_counter() - self._t0) * 1000.0, 1),
            "kind": kind,
            **(data or {}),
        }
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            self._recent.append(entry)

        if broadcast and self._on_event is not None:
            self._on_event({"type": "debug_log", "entry": entry})
        return entry

    def recent_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent)

    @staticmethod
    def pcm_duration_ms(pcm: np.ndarray) -> float:
        return round(float(pcm.size) / SAMPLE_RATE * 1000.0, 1)
