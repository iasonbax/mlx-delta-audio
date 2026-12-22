"""Regression tests for endpoint handling in AudioStreamTracker (CPU only, fake model)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np

AGENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AGENT))

from audio_tokens import SAMPLE_RATE  # noqa: E402
from stream_tracker import AudioStreamTracker, TrackerConfig  # noqa: E402

FRAME = int(SAMPLE_RATE * 0.08)  # 80 ms, as delivered by the microphone stream
CHUNK_FRAMES = 6  # 480 ms native chunk
PREFILL_COST_S = 0.05


class FakeEncoder:
    """Emits one 12-token chunk every CHUNK_FRAMES pushed frames, like the 480 ms encoder."""

    def __init__(self) -> None:
        self.pushes = 0

    def reset(self) -> None:
        self.pushes = 0

    def push_pcm(self, pcm: np.ndarray) -> np.ndarray | None:
        self.pushes += 1
        return np.zeros((12, 4), dtype=np.float32) if self.pushes % CHUNK_FRAMES == 0 else None

    def flush(self) -> np.ndarray | None:
        return None


class FakeSession:
    """Records prefilled chunks; each prefill costs PREFILL_COST_S of wall time."""

    def __init__(self) -> None:
        self.prefilled_chunks = 0

    def checkpoint(self) -> tuple:
        return ()

    def rewind(self, mark: tuple) -> None:
        pass

    def begin_audio_turn(self) -> None:
        pass

    def audio_chunk(self, embeds: np.ndarray, *, flush_now: bool = True) -> float:
        time.sleep(PREFILL_COST_S)
        self.prefilled_chunks += 1
        return PREFILL_COST_S * 1000.0

    def end_audio_turn(self) -> float:
        return 0.0


def _speech_frame(rng: np.random.Generator) -> np.ndarray:
    # Voiced-like 200 Hz tone: loud enough and low zero-crossing rate, so the VAD calls it speech.
    t = np.arange(FRAME, dtype=np.float32) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * 200.0 * t) + 0.01 * rng.standard_normal(FRAME)).astype(np.float32)


def _silence_frame() -> np.ndarray:
    return np.zeros(FRAME, dtype=np.float32)


def _make_tracker(config: TrackerConfig) -> tuple[AudioStreamTracker, FakeEncoder, FakeSession]:
    encoder, session = FakeEncoder(), FakeSession()
    # The fakes duck-type the encoder and session APIs the tracker uses.
    tracker = AudioStreamTracker(cast(Any, encoder), cast(Any, session), mode="stream", config=config)
    return tracker, encoder, session


def _feed_until_end(tracker: AudioStreamTracker, frames: list[np.ndarray]):
    for frame in frames:
        ev = tracker.feed(frame)
        if ev.kind == "utterance_end":
            return ev
    raise AssertionError("utterance_end was never reached")


def test_silent_chunk_at_silence_endpoint_is_not_prefilled() -> None:
    """The chunk completed by the endpoint frame is pure silence and must be skipped."""
    rng = np.random.default_rng(0)
    # Onset frame + 5 speech frames = chunk 1; then 12 silent frames (960 ms) reach the
    # 950 ms endpoint on frame 18, which is also the 18th push, i.e. a chunk boundary.
    frames = [_speech_frame(rng) for _ in range(6)] + [_silence_frame() for _ in range(12)]
    tracker, _, session = _make_tracker(TrackerConfig(endpoint_silence_ms=950))

    ev = _feed_until_end(tracker, frames)

    assert ev.telemetry is not None
    assert session.prefilled_chunks == 2, session.prefilled_chunks  # chunks at push 6 and 12 only
    assert ev.telemetry.audio_tokens == 24, ev.telemetry.audio_tokens
    assert ev.telemetry.skipped_silence_flush


def test_endpoint_time_includes_chunk_prefilled_in_endpoint_frame() -> None:
    """A chunk processed while handling the endpoint frame belongs to post-speech time."""
    rng = np.random.default_rng(1)
    # Continuous speech ends by max_utterance_s on the 6th frame, a chunk boundary.
    frames = [_speech_frame(rng) for _ in range(10)]
    config = TrackerConfig(max_utterance_s=0.42)
    tracker, _, session = _make_tracker(config)

    ev = _feed_until_end(tracker, frames)

    assert ev.telemetry is not None
    assert session.prefilled_chunks == 1, session.prefilled_chunks
    assert ev.telemetry.endpoint_flush_ms >= PREFILL_COST_S * 1000.0, ev.telemetry.endpoint_flush_ms


if __name__ == "__main__":
    test_silent_chunk_at_silence_endpoint_is_not_prefilled()
    test_endpoint_time_includes_chunk_prefilled_in_endpoint_frame()
    print("ok: 2/2 stream tracker endpoint tests passed")
