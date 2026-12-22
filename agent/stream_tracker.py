"""Real-time Audio Stream Tracker (VAD, Silence Gating, Incremental Prefill & Barge-In).

The audio counterpart to `KeyframeDeltaTracker` in `mlx-delta-cua`:
- Filters silent background frames so empty silence never bloats the KV cache.
- Keeps a rolling `pre_roll_ms` ringbuffer (default 240 ms) so word-initial
  consonants are never clipped when VAD triggers.
- Streams every 480 ms active-speech chunk straight through `StreamingAudioEncoder`
  and prefills it incrementally into `AudioSession`'s open KV cache while the user
  is still speaking.
- Skips redundant silence-tail work (the final flush and any chunk completed by
  the endpoint frame) once trailing VAD silence >= 520 ms.
- Times post-speech work from the arrival of the endpoint frame.
- Supports manual `force_endpoint()` and sustained-speech Barge-In detection.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from audio_tokens import (
    ChunkMetrics,
    SAMPLE_RATE,
    StreamingAudioEncoder,
    analyze_pcm_chunk,
)
from session import AudioSession


@dataclass
class TrackerConfig:
    rms_threshold: float = 0.012
    flux_threshold: float = 0.08
    pre_roll_ms: int = 240
    min_speech_ms: int = 200
    endpoint_silence_ms: int = 550
    silence_skip_flush_ms: float = 520.0
    max_utterance_s: float = 28.0
    barge_in_ms: int = 180
    barge_in_rms_mult: float = 1.6


@dataclass
class TurnTelemetry:
    utterance_ms: float = 0.0
    audio_tokens: int = 0
    chunks_prefilled: int = 0
    encode_ms: float = 0.0
    prefill_ms: float = 0.0
    endpoint_flush_ms: float = 0.0
    silence_ms: float = 0.0
    skipped_silence_flush: bool = False


@dataclass
class TrackerEvent:
    kind: str  # "idle" | "speech_start" | "chunk_prefilled" | "utterance_end" | "barge_in"
    metrics: ChunkMetrics
    new_tokens: int = 0
    encode_ms: float = 0.0
    prefill_ms: float = 0.0
    telemetry: TurnTelemetry | None = None
    batch_waveform: np.ndarray | None = None
    chunk_pcm: np.ndarray | None = None


class AudioStreamTracker:
    """Tracks acoustic activity and drives incremental KV-cache streaming."""

    def __init__(
        self,
        encoder: StreamingAudioEncoder,
        session: AudioSession,
        *,
        mode: str = "stream",
        config: TrackerConfig | None = None,
        on_speech_start: Callable[[], None] | None = None,
    ):
        if mode not in ("stream", "batch"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.encoder = encoder
        self.session = session
        self.mode = mode
        self.cfg = config or TrackerConfig()
        self.on_speech_start = on_speech_start

        self._prev_spec: np.ndarray | None = None
        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_samples = 0
        self._max_pre_roll_samples = int(SAMPLE_RATE * self.cfg.pre_roll_ms / 1000.0)

        self.in_speech = False
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.barge_in_ms = 0.0
        self._turn_pcm: list[np.ndarray] = []
        self._chunk_pcm_buf: list[np.ndarray] = []
        self._telemetry = TurnTelemetry()
        self.pre_turn_mark: tuple | None = None

    def reset_utterance(self) -> None:
        self.in_speech = False
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.barge_in_ms = 0.0
        self._turn_pcm = []
        self._chunk_pcm_buf = []
        self._telemetry = TurnTelemetry()
        self.encoder.reset()

    def _push_pre_roll(self, pcm: np.ndarray) -> None:
        self._pre_roll.append(pcm)
        self._pre_roll_samples += pcm.size
        while self._pre_roll_samples > self._max_pre_roll_samples and len(self._pre_roll) > 1:
            dropped = self._pre_roll.popleft()
            self._pre_roll_samples -= dropped.size

    def _drain_pre_roll(self) -> np.ndarray:
        if not self._pre_roll:
            return np.zeros(0, dtype=np.float32)
        out = np.concatenate(list(self._pre_roll), axis=0)
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        return out

    def _pop_chunk_pcm(self) -> np.ndarray | None:
        if not self._chunk_pcm_buf:
            return None
        out = np.concatenate(self._chunk_pcm_buf, axis=0)
        self._chunk_pcm_buf = []
        return out

    def check_barge_in(self, pcm: np.ndarray) -> bool:
        """Lightweight barge-in detector called while the model is generating/speaking."""
        wav = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return False
        chunk_ms = wav.size / SAMPLE_RATE * 1000.0
        metrics, self._prev_spec = analyze_pcm_chunk(
            wav,
            prev_spectrum=self._prev_spec,
            rms_threshold=self.cfg.rms_threshold * self.cfg.barge_in_rms_mult,
            flux_threshold=self.cfg.flux_threshold,
        )
        if metrics.is_speech:
            self.barge_in_ms += chunk_ms
            self._push_pre_roll(wav)
            if self.barge_in_ms >= self.cfg.barge_in_ms:
                self.barge_in_ms = 0.0
                return True
        else:
            self.barge_in_ms = max(0.0, self.barge_in_ms - chunk_ms * 0.5)
        return False

    def _finalize_utterance(
        self,
        metrics: ChunkMetrics,
        *,
        forced: bool = False,
        new_tok: int = 0,
        enc_ms: float = 0.0,
        pf_ms: float = 0.0,
        emitted_chunk_pcm: np.ndarray | None = None,
        t_endpoint: float | None = None,
    ) -> TrackerEvent:
        full_wav = (
            np.concatenate(self._turn_pcm, axis=0)
            if self._turn_pcm
            else np.zeros(0, dtype=np.float32)
        )
        if self.speech_ms < self.cfg.min_speech_ms:
            if self.mode == "stream" and self.pre_turn_mark is not None:
                self.session.rewind(self.pre_turn_mark)
            self.reset_utterance()
            return TrackerEvent("idle", metrics)

        self._telemetry.silence_ms = self.silence_ms
        if self.mode == "stream":
            t_end = time.perf_counter()
            skip_silence_tail = (
                (not forced)
                and self.silence_ms >= self.cfg.silence_skip_flush_ms
                and self._telemetry.audio_tokens > 0
            )
            self._telemetry.skipped_silence_flush = skip_silence_tail
            tail = None if skip_silence_tail else self.encoder.flush()
            tail_enc_ms = (time.perf_counter() - t_end) * 1000.0
            tail_pf_ms = 0.0
            if tail is not None:
                tail_pf_ms = self.session.audio_chunk(tail, flush_now=False)
                self._telemetry.audio_tokens += int(tail.shape[0])
                self._telemetry.chunks_prefilled += 1
            tail_pf_ms += self.session.end_audio_turn()
            self._telemetry.encode_ms += tail_enc_ms
            self._telemetry.prefill_ms += tail_pf_ms
            # Post-speech time starts when the endpoint frame arrived, so any chunk
            # encoded and prefilled while handling that frame is counted too.
            t_origin = t_endpoint if t_endpoint is not None else t_end
            self._telemetry.endpoint_flush_ms = (time.perf_counter() - t_origin) * 1000.0

        tel = self._telemetry
        self.reset_utterance()
        return TrackerEvent(
            "utterance_end",
            metrics,
            new_tokens=new_tok,
            encode_ms=enc_ms,
            prefill_ms=pf_ms,
            telemetry=tel,
            batch_waveform=full_wav,
            chunk_pcm=emitted_chunk_pcm,
        )

    def force_endpoint(self) -> TrackerEvent | None:
        """Manually closes an active utterance (e.g. UI flush button)."""
        if not self.in_speech:
            return None
        empty_metrics = ChunkMetrics(0.0, -96.0, 0.0, 0.0, False)
        return self._finalize_utterance(empty_metrics, forced=True)

    def feed(self, pcm: np.ndarray) -> TrackerEvent:
        """Consumes a mono 16 kHz float32 PCM frame and updates stream state."""
        t_frame = time.perf_counter()
        wav = np.asarray(pcm, dtype=np.float32).reshape(-1)
        chunk_ms = wav.size / SAMPLE_RATE * 1000.0
        metrics, self._prev_spec = analyze_pcm_chunk(
            wav,
            prev_spectrum=self._prev_spec,
            rms_threshold=self.cfg.rms_threshold,
            flux_threshold=self.cfg.flux_threshold,
        )

        if not self.in_speech:
            if not metrics.is_speech:
                self._push_pre_roll(wav)
                return TrackerEvent("idle", metrics)

            # Speech onset! Capture pre-roll so word-initial plosives stay intact.
            self.in_speech = True
            self.speech_ms = chunk_ms
            self.silence_ms = 0.0
            self._telemetry = TurnTelemetry()
            self.encoder.reset()

            pre = self._drain_pre_roll()
            initial = np.concatenate([pre, wav], axis=0) if pre.size > 0 else wav
            self._turn_pcm = [initial]
            self._chunk_pcm_buf = [initial]
            self._telemetry.utterance_ms = initial.size / SAMPLE_RATE * 1000.0

            if self.on_speech_start is not None:
                self.on_speech_start()

            if self.mode == "stream":
                self.pre_turn_mark = self.session.checkpoint()
                self.session.begin_audio_turn()
                t0 = time.perf_counter()
                emb = self.encoder.push_pcm(initial)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                if emb is not None:
                    pf_ms = self.session.audio_chunk(emb, flush_now=True)
                    n_tok = int(emb.shape[0])
                    self._telemetry.audio_tokens += n_tok
                    self._telemetry.chunks_prefilled += 1
                    self._telemetry.encode_ms += enc_ms
                    self._telemetry.prefill_ms += pf_ms
                    return TrackerEvent(
                        "speech_start",
                        metrics,
                        new_tokens=n_tok,
                        encode_ms=enc_ms,
                        prefill_ms=pf_ms,
                        chunk_pcm=self._pop_chunk_pcm(),
                    )
            return TrackerEvent("speech_start", metrics)

        # Already inside an active utterance
        self._turn_pcm.append(wav)
        self._chunk_pcm_buf.append(wav)
        self._telemetry.utterance_ms += chunk_ms

        if metrics.is_speech:
            self.speech_ms += chunk_ms
            self.silence_ms = 0.0
        else:
            self.silence_ms += chunk_ms

        enc_ms = 0.0
        pf_ms = 0.0
        new_tok = 0
        emitted_chunk_pcm: np.ndarray | None = None

        reached_endpoint = (
            self.silence_ms >= self.cfg.endpoint_silence_ms
            or (self._telemetry.utterance_ms / 1000.0) >= self.cfg.max_utterance_s
        )
        # A chunk completed by the endpoint frame lies entirely inside the trailing
        # silence once that silence covers a native chunk plus halo, so encoding and
        # prefilling it would only delay the answer.
        skip_silent_endpoint_chunk = (
            reached_endpoint
            and self.silence_ms >= self.cfg.silence_skip_flush_ms
            and self._telemetry.audio_tokens > 0
        )

        if self.mode == "stream" and not skip_silent_endpoint_chunk:
            t0 = time.perf_counter()
            emb = self.encoder.push_pcm(wav)
            enc_ms = (time.perf_counter() - t0) * 1000.0
            if emb is not None:
                pf_ms = self.session.audio_chunk(emb, flush_now=True)
                new_tok = int(emb.shape[0])
                self._telemetry.audio_tokens += new_tok
                self._telemetry.chunks_prefilled += 1
                self._telemetry.encode_ms += enc_ms
                self._telemetry.prefill_ms += pf_ms
                emitted_chunk_pcm = self._pop_chunk_pcm()

        if not reached_endpoint:
            kind = "chunk_prefilled" if new_tok > 0 else "idle"
            return TrackerEvent(
                kind,
                metrics,
                new_tokens=new_tok,
                encode_ms=enc_ms,
                prefill_ms=pf_ms,
                chunk_pcm=emitted_chunk_pcm,
            )

        return self._finalize_utterance(
            metrics,
            forced=False,
            new_tok=new_tok,
            enc_ms=enc_ms,
            pf_ms=pf_ms,
            emitted_chunk_pcm=emitted_chunk_pcm,
            t_endpoint=t_frame,
        )
