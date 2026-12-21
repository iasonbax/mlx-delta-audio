"""CLI live audio agent for Gemma 4 direct audio-token streaming on Apple Silicon.

Modes:
  --mode stream (default): Incremental 480 ms causal audio-token streaming directly
                           into Gemma 4's open KV cache while you speak.
  --mode batch:            Classic wait-for-silence baseline (encodes & prefills the
                           entire utterance only after you stop speaking).

Supports both live microphone capture (`sounddevice`) and deterministic WAV file
replay (`--file path.wav`) for reproducible A/B latency benchmarks.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time
import wave
from pathlib import Path

import numpy as np

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch
from model_compat import DEFAULT_MODEL
from session import AudioSession, DEFAULT_SYSTEM, load_gemma4_audio
from stream_tracker import AudioStreamTracker, TrackerConfig


def read_wav_16k_mono(path: str) -> np.ndarray:
    """Loads a PCM WAV file and resamples to 16 kHz mono float32."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    if n_ch > 1:
        audio = audio.reshape(-1, n_ch).mean(axis=1)

    if sr != SAMPLE_RATE:
        n_out = int(round(audio.size * SAMPLE_RATE / sr))
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio.astype(np.float32)


def run_wav_replay(
    model,
    processor,
    wav_path: str,
    *,
    mode: str,
    system_prompt: str,
    enable_thinking: bool,
    max_tokens: int,
    chunk_ms: int = 80,
) -> None:
    """Replays a WAV file in real-time-sized chunks and prints exact A/B latencies."""
    wav = read_wav_16k_mono(wav_path)
    duration_s = wav.size / SAMPLE_RATE
    print(f"\n[Audio] Loaded {wav_path} ({duration_s:.2f}s @ 16 kHz) — mode={mode}")

    session = AudioSession(
        model, processor, system_prompt=system_prompt, enable_thinking=enable_thinking
    )
    encoder = StreamingAudioEncoder(model, processor)

    if mode == "batch":
        t0 = time.perf_counter()
        embeds, n_tok = encode_audio_batch(model, processor, wav)
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        session.begin_audio_turn()
        session.audio_chunk(embeds, flush_now=False)
        pf_ms = session.end_audio_turn()
        answer, stats = session.answer(max_tokens=max_tokens)
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        print(f"Assistant: {answer}")
        print(
            f"[BATCH] tokens={n_tok} | encode={enc_ms:.1f}ms | prefill={pf_ms:.1f}ms | "
            f"TTFT_after_end={enc_ms + pf_ms + stats.ttft_ms:.1f}ms | "
            f"decode={stats.decode_ms:.1f}ms ({stats.tokens} tok) | total_after_end={e2e_ms:.1f}ms"
        )
        return

    # Stream mode: push 80 ms chunks incrementally as if arriving live from the microphone
    step = int(SAMPLE_RATE * chunk_ms / 1000.0)
    session.begin_audio_turn()
    enc_total = 0.0
    pf_total = 0.0
    chunks_prefilled = 0

    for idx in range(0, wav.size, step):
        frame = wav[idx : idx + step]
        t_enc = time.perf_counter()
        emb = encoder.push_pcm(frame)
        enc_total += (time.perf_counter() - t_enc) * 1000.0
        if emb is not None:
            pf_ms = session.audio_chunk(emb, flush_now=True)
            pf_total += pf_ms
            chunks_prefilled += 1
            print(
                f"  ↳ streamed chunk #{chunks_prefilled}: +{emb.shape[0]} audio tok "
                f"(prefill {pf_ms:.1f} ms)"
            )

    # Utterance end -> measure ONLY the latency AFTER the user stops speaking!
    t_end = time.perf_counter()
    tail = encoder.flush()
    if tail is not None:
        session.audio_chunk(tail, flush_now=False)
    tail_pf_ms = session.end_audio_turn()
    after_end_flush_ms = (time.perf_counter() - t_end) * 1000.0

    print("Assistant: ", end="", flush=True)
    parts: list[str] = []
    last_stats = None
    for piece, st in session.stream_answer(max_tokens=max_tokens):
        print(piece, end="", flush=True)
        parts.append(piece)
        last_stats = st
    print()

    ttft_after_end = after_end_flush_ms + (last_stats.ttft_ms if last_stats else 0.0)
    total_after_end = (time.perf_counter() - t_end) * 1000.0
    print(
        f"[STREAM] tokens={encoder.emitted_tokens} ({chunks_prefilled} live chunks) | "
        f"bg_encode={enc_total:.1f}ms | bg_prefill={pf_total:.1f}ms | "
        f"tail_flush={after_end_flush_ms:.1f}ms | TTFT_after_end={ttft_after_end:.1f}ms | "
        f"total_after_end={total_after_end:.1f}ms"
    )


def run_live_mic(
    model,
    processor,
    *,
    mode: str,
    system_prompt: str,
    enable_thinking: bool,
    max_tokens: int,
    rms_threshold: float,
    endpoint_ms: int,
    barge_in: bool,
) -> None:
    """Runs an interactive live microphone loop with streaming KV-cache prefill."""
    import sounddevice as sd

    session = AudioSession(
        model, processor, system_prompt=system_prompt, enable_thinking=enable_thinking
    )
    encoder = StreamingAudioEncoder(model, processor)
    tracker = AudioStreamTracker(
        encoder,
        session,
        mode=mode,
        config=TrackerConfig(
            rms_threshold=rms_threshold,
            endpoint_silence_ms=endpoint_ms,
        ),
    )

    pcm_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
    block_samples = int(SAMPLE_RATE * 0.08)  # 80 ms audio frames

    def _callback(indata, frames, time_info, status):
        del frames, time_info, status
        try:
            pcm_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    print(
        f"\n[AudioHarness CLI] Listening on default mic (16 kHz) | mode={mode} | "
        f"threshold={rms_threshold} | endpoint={endpoint_ms}ms | Ctrl+C to quit\n"
    )

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_samples,
        callback=_callback,
    ):
        while True:
            try:
                frame = pcm_q.get(timeout=0.25)
            except queue.Empty:
                continue

            ev = tracker.feed(frame)
            if ev.kind == "speech_start":
                print("\n🎙️  Listening…", end="", flush=True)
            elif ev.kind == "chunk_prefilled":
                print(
                    f" [+{ev.new_tokens}t {ev.prefill_ms:.0f}ms]",
                    end="",
                    flush=True,
                )
            elif ev.kind == "utterance_end":
                tel = ev.telemetry
                if mode == "batch" and ev.batch_waveform is not None:
                    t0 = time.perf_counter()
                    embeds, n_tok = encode_audio_batch(model, processor, ev.batch_waveform)
                    enc_ms = (time.perf_counter() - t0) * 1000.0
                    session.begin_audio_turn()
                    session.audio_chunk(embeds, flush_now=False)
                    pf_ms = session.end_audio_turn()
                    after_end_ms = (time.perf_counter() - t0) * 1000.0
                    print(f"\n[batch: {n_tok} tok, enc {enc_ms:.0f}ms, prefill {pf_ms:.0f}ms]")
                else:
                    after_end_ms = tel.endpoint_flush_ms if tel else 0.0
                    print(
                        f"\n[stream: {tel.audio_tokens if tel else 0} tok, "
                        f"endpoint flush {after_end_ms:.0f}ms]"
                    )

                def _abort_on_barge_in() -> bool:
                    if not barge_in:
                        return False
                    while not pcm_q.empty():
                        try:
                            f = pcm_q.get_nowait()
                        except queue.Empty:
                            break
                        if tracker.check_barge_in(f):
                            return True
                    return False

                print("🤖 ", end="", flush=True)
                last_st = None
                for piece, st in session.stream_answer(
                    max_tokens=max_tokens,
                    abort_check=_abort_on_barge_in,
                ):
                    print(piece, end="", flush=True)
                    last_st = st

                if last_st and last_st.aborted:
                    print("  ⚡ [Barge-In]")
                else:
                    ttft = after_end_ms + (last_st.ttft_ms if last_st else 0.0)
                    print(f"\n   ↳ TTFT={ttft:.0f}ms | decode={last_st.decode_ms if last_st else 0:.0f}ms\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 direct audio-token streaming agent (MLX)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF repo ID or local MLX Gemma 4 path")
    parser.add_argument("--mode", choices=("stream", "batch"), default="stream")
    parser.add_argument("--file", default=None, help="Optional WAV file for deterministic replay")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="System prompt")
    parser.add_argument("--think", action="store_true", help="Enable Gemma 4 <|thought> reasoning")
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--rms-threshold", type=float, default=0.012)
    parser.add_argument("--endpoint-ms", type=int, default=550)
    parser.add_argument("--no-barge-in", action="store_true")
    args = parser.parse_args()

    print(f"Loading {args.model} …")
    model, processor, check = load_gemma4_audio(args.model)
    print(
        f"Loaded {check.repo_id} ({check.model_type}, "
        f"{check.audio_ms_per_token}ms/tok, chunk={check.chunk_tokens} tok, "
        f"right_ctx={check.context_right})"
    )

    if args.file:
        run_wav_replay(
            model,
            processor,
            args.file,
            mode=args.mode,
            system_prompt=args.system,
            enable_thinking=args.think,
            max_tokens=args.max_tokens,
        )
    else:
        try:
            run_live_mic(
                model,
                processor,
                mode=args.mode,
                system_prompt=args.system,
                enable_thinking=args.think,
                max_tokens=args.max_tokens,
                rms_threshold=args.rms_threshold,
                endpoint_ms=args.endpoint_ms,
                barge_in=not args.no_barge_in,
            )
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
