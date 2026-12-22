"""Stream vs. batch benchmark on real speech, through the same tracker path as the A/B Studio.

Each recording is fed in 80 ms frames through `AudioStreamTracker` with the A/B Studio
settings (`rms_threshold = 0.011`, end of speech after 950 ms of silence). When the endpoint
frame arrives, the stream turn is decoded first and the batch turn (encode and prefill the
whole recording) second, as in `demo/ab_live.py`. Frames are fed back to back without
real-time pacing and without mid-sentence probes; post-speech times are unaffected because
both clocks start at the endpoint frame.

Output schema `{"models": {model_id: {"clips": [...], "scaling": [...]}}}` (read by
`tests/plot_results.py`); running the script again for another model adds that model.
- clips: the demo recordings in `tests/data/`, replayed in recording order. Demo 3 continues
  on the whiteboard left by Demo 2, as in the live session.
- scaling: speech cut from the same recordings to fixed lengths, each followed by silence,
  on an empty whiteboard.

Usage:
    env/bin/python tests/bench_audio_stream.py --model mlx-community/gemma-4-e4b-it-4bit \
        --out tests/results/bench_e2b_vs_e4b.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agent"))

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch  # noqa: E402
from model_compat import DEFAULT_MODEL  # noqa: E402
from session import AudioSession, load_gemma4_audio  # noqa: E402
from stream_tracker import AudioStreamTracker, TrackerConfig  # noqa: E402

from demo.audio_io import trim_silence  # noqa: E402
from demo.board import BoardState  # noqa: E402
from demo.inference import (  # noqa: E402
    decode_actions_streaming,
    prepare_turn_context,
    transcribe_audio_embeds,
)
from demo.prompts import VISUAL_SYSTEM_PROMPT  # noqa: E402

DATA = ROOT / "tests" / "data"
# (file, continues on the previous clip's whiteboard)
DEMO_CLIPS = [
    ("demo1_multistep.wav", False),
    ("demo2_selfcorrection.wav", False),
    ("demo3_followup.wav", True),
]
FRAME = int(SAMPLE_RATE * 0.08)
TRAILING_SILENCE_S = 1.2
AB_STUDIO = TrackerConfig(rms_threshold=0.011, endpoint_silence_ms=950)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16 kHz mono 16-bit PCM")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0


class Bench:
    """Holds the model and runs one stream-then-batch turn on a waveform."""

    def __init__(self, model_id: str) -> None:
        self.model, self.processor, _ = load_gemma4_audio(model_id)
        self.session = AudioSession(
            self.model, self.processor, system_prompt=VISUAL_SYSTEM_PROMPT, enable_thinking=False
        )
        self.encoder = StreamingAudioEncoder(self.model, self.processor)

    def _stream_until_endpoint(self, wav: np.ndarray, board_stream: BoardState, board_batch: BoardState):
        def on_speech_start() -> None:
            snap = board_stream.clone()
            board_batch.shapes, board_batch.connectors, board_batch.cards = snap.shapes, snap.connectors, snap.cards
            board_batch.recent_turns, board_batch.bg, board_batch.next_id = snap.recent_turns, snap.bg, snap.next_id
            prepare_turn_context(self.session, board_stream)

        tracker = AudioStreamTracker(
            self.encoder, self.session, mode="stream", config=AB_STUDIO, on_speech_start=on_speech_start
        )
        padded = np.concatenate([wav, np.zeros(int(SAMPLE_RATE * TRAILING_SILENCE_S), dtype=np.float32)])
        for start in range(0, padded.size, FRAME):
            ev = tracker.feed(padded[start : start + FRAME])
            if ev.kind == "utterance_end":
                return ev
        raise RuntimeError("No end of speech detected; the recording needs trailing silence.")

    def turn(self, wav: np.ndarray, board_stream: BoardState, board_batch: BoardState, *, max_tokens: int) -> dict[str, Any]:
        ev = self._stream_until_endpoint(wav, board_stream, board_batch)
        tel = ev.telemetry
        t_dec = time.perf_counter()
        dec_s = decode_actions_streaming(
            self.session, board_stream, t_origin=t_dec, base_offset_ms=tel.endpoint_flush_ms, max_tokens=max_tokens
        )
        board_stream.apply_actions(dec_s.actions)

        full = ev.batch_waveform
        prepare_turn_context(self.session, board_batch)
        t_end_b = time.perf_counter()
        embeds_b, n_tok_b = encode_audio_batch(self.model, self.processor, full)
        enc_ms = (time.perf_counter() - t_end_b) * 1000.0
        t_pf = time.perf_counter()
        self.session.begin_audio_turn()
        self.session.audio_chunk(embeds_b, flush_now=False)
        self.session.end_audio_turn()
        pf_ms = (time.perf_counter() - t_pf) * 1000.0
        dec_b = decode_actions_streaming(self.session, board_batch, t_origin=t_end_b, max_tokens=max_tokens)
        board_batch.apply_actions(dec_b.actions)

        return {
            "recording_s": round(full.size / SAMPLE_RATE, 2),
            "stream_tokens": tel.audio_tokens,
            "batch_tokens": int(n_tok_b),
            "stream_endpoint_ms": round(tel.endpoint_flush_ms, 1),
            "stream_ttft_ms": round(dec_s.ttft_ms, 1),
            "batch_ttft_ms": round(dec_b.ttft_ms, 1),
            "batch_encode_ms": round(enc_ms, 1),
            "batch_prefill_ms": round(pf_ms, 1),
            "stream_total_ms": round(dec_s.total_ms, 1),
            "batch_total_ms": round(dec_b.total_ms, 1),
            "ttft_speedup": round(dec_b.ttft_ms / max(dec_s.ttft_ms, 1e-3), 2),
            "total_speedup": round(dec_b.total_ms / max(dec_s.total_ms, 1e-3), 2),
            "stream_out": dec_s.raw,
            "batch_out": dec_b.raw,
            "identical": dec_s.raw == dec_b.raw,
            "_embeds_b": embeds_b,
        }


def run_clips(bench: Bench) -> list[dict[str, Any]]:
    rows = []
    board_stream, board_batch = BoardState(), BoardState()
    for name, continues in DEMO_CLIPS:
        if not continues:
            board_stream, board_batch = BoardState(), BoardState()
        wav = read_wav(DATA / name)
        row = bench.turn(wav, board_stream, board_batch, max_tokens=96)
        transcript, _ = transcribe_audio_embeds(bench.session, row.pop("_embeds_b"))
        if transcript:
            board_stream.record_turn_note(transcript)
            board_batch.record_turn_note(transcript)
        rows.append({"clip": name, "transcript": transcript, **row})
        print(f"  {name:26s} stream {row['stream_ttft_ms']:6.1f} ms | batch {row['batch_ttft_ms']:6.1f} ms | identical {row['identical']}")
    return rows


def speech_pool() -> np.ndarray:
    return np.concatenate([trim_silence(read_wav(DATA / name)) for name, _ in DEMO_CLIPS])


def run_scaling(bench: Bench, durations: list[float]) -> list[dict[str, Any]]:
    pool = speech_pool()
    reps = int(np.ceil(max(durations) * SAMPLE_RATE / pool.size))
    pool = np.tile(pool, reps)
    rows = []
    for dur in durations:
        row = bench.turn(pool[: int(dur * SAMPLE_RATE)], BoardState(), BoardState(), max_tokens=8)
        row.pop("_embeds_b")
        rows.append({"duration_s": dur, "audio_tokens": row["batch_tokens"], **row})
        print(f"  {dur:5.1f} s speech  stream {row['stream_ttft_ms']:6.1f} ms | batch {row['batch_ttft_ms']:6.1f} ms")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream vs. batch on real speech (A/B Studio path)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--durations", default="1.5,3,6,10,20", help="Speech lengths in seconds")
    parser.add_argument("--out", required=True, help="JSON file; an existing file keeps its other models")
    args = parser.parse_args()
    durations = [float(x) for x in args.durations.split(",") if x.strip()]

    print(f"Loading {args.model} …")
    bench = Bench(args.model)
    bench.turn(speech_pool()[: int(1.5 * SAMPLE_RATE)], BoardState(), BoardState(), max_tokens=4)  # warm-up

    print("Demo recordings:")
    clips = run_clips(bench)
    print("Scaling:")
    scaling = run_scaling(bench, durations)

    out = Path(args.out)
    report = json.loads(out.read_text()) if out.exists() else {"models": {}}
    report["models"][args.model] = {"clips": clips, "scaling": scaling}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
