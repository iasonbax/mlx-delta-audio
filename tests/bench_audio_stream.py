"""A/B Latency Benchmark: Incremental Gemma 4 Audio-Token Streaming vs. Classic Batch.

Measures post-utterance Time-To-First-Token (TTFT_after_end) across utterance lengths
(1s, 3s, 6s, 10s synthetic speech-band waveforms, or a supplied WAV file).

Usage:
    python tests/bench_audio_stream.py --model mlx-community/gemma-4-e2b-it-4bit
    python tests/bench_audio_stream.py --model mlx-community/gemma-4-e4b-it-4bit --file sample.wav
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch
from live_agent import read_wav_16k_mono
from model_compat import DEFAULT_MODEL
from session import AudioSession, load_gemma4_audio


def make_synthetic_speech(seconds: float, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.2 * t)
    sig = env * (
        0.15 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 540.0 * t)
        + 0.02 * rng.standard_normal(n).astype(np.float32)
    )
    return sig.astype(np.float32)


def bench_one(model, processor, wav: np.ndarray, *, max_tokens: int = 24) -> dict:
    dur_s = wav.size / SAMPLE_RATE
    session = AudioSession(model, processor, enable_thinking=False)
    encoder = StreamingAudioEncoder(model, processor)

    # ── 1. Classic Batch (wait until speech ends -> encode whole utterance -> prefill -> decode)
    session.reset_to_system()
    t0 = time.perf_counter()
    embeds, n_tok_batch = encode_audio_batch(model, processor, wav)
    batch_enc_ms = (time.perf_counter() - t0) * 1000.0
    session.begin_audio_turn()
    session.audio_chunk(embeds, flush_now=False)
    batch_pf_ms = session.end_audio_turn()
    _, batch_st = session.answer(max_tokens=max_tokens)
    batch_ttft_after_end = batch_enc_ms + batch_pf_ms + batch_st.ttft_ms

    # ── 2. Incremental Stream (chunks prefill live during speech -> only tail flush at end)
    session.reset_to_system()
    encoder.reset()
    session.begin_audio_turn()
    step = int(SAMPLE_RATE * 0.08)
    bg_enc_ms = 0.0
    bg_pf_ms = 0.0
    chunks = 0
    for idx in range(0, wav.size, step):
        t_e = time.perf_counter()
        emb = encoder.push_pcm(wav[idx : idx + step])
        bg_enc_ms += (time.perf_counter() - t_e) * 1000.0
        if emb is not None:
            bg_pf_ms += session.audio_chunk(emb, flush_now=True)
            chunks += 1

    # Measure ONLY what happens AFTER the speaker finishes:
    t_end = time.perf_counter()
    tail = encoder.flush()
    if tail is not None:
        session.audio_chunk(tail, flush_now=False)
    session.end_audio_turn()
    tail_flush_ms = (time.perf_counter() - t_end) * 1000.0
    _, stream_st = session.answer(max_tokens=max_tokens)
    stream_ttft_after_end = tail_flush_ms + stream_st.ttft_ms

    speedup = batch_ttft_after_end / max(stream_ttft_after_end, 1e-3)
    return {
        "duration_s": round(dur_s, 2),
        "audio_tokens": int(n_tok_batch),
        "stream_chunks": chunks,
        "batch_encode_ms": round(batch_enc_ms, 1),
        "batch_prefill_ms": round(batch_pf_ms, 1),
        "batch_ttft_ms": round(batch_ttft_after_end, 1),
        "stream_bg_encode_ms": round(bg_enc_ms, 1),
        "stream_bg_prefill_ms": round(bg_pf_ms, 1),
        "stream_tail_flush_ms": round(tail_flush_ms, 1),
        "stream_ttft_ms": round(stream_ttft_after_end, 1),
        "ttft_speedup": round(speedup, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B benchmark: Gemma 4 Audio Stream vs Batch")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--file", default=None, help="Optional WAV file to benchmark instead of synthetic lengths")
    parser.add_argument("--durations", default="1.5,3.0,6.0,10.0", help="Comma-separated durations in seconds")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    print(f"Loading {args.model} …")
    model, processor, _ = load_gemma4_audio(args.model)

    # Warmup pass so Metal kernels & shaders are compiled
    _ = bench_one(model, processor, make_synthetic_speech(1.0), max_tokens=4)

    rows = []
    if args.file:
        wav = read_wav_16k_mono(args.file)
        rows.append(bench_one(model, processor, wav))
    else:
        for s in (float(x) for x in args.durations.split(",") if x.strip()):
            rows.append(bench_one(model, processor, make_synthetic_speech(s)))

    print("\n| Utterance | Audio Tok | Batch TTFT (after end) | Stream TTFT (after end) | Tail Flush | Speedup |")
    print("|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['duration_s']:5.1f} s | {r['audio_tokens']:9d} | "
            f"{r['batch_ttft_ms']:20.1f} ms | {r['stream_ttft_ms']:21.1f} ms | "
            f"{r['stream_tail_flush_ms']:8.1f} ms | **{r['ttft_speedup']:.1f}×** |"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"model": args.model, "results": rows}, indent=2))
        print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
