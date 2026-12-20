"""Equivalence & unit tests for Gemma 4 causal audio streaming.

Run fast CPU-only validation (no weights needed):
    python tests/test_streaming_equivalence.py

Run full Apple Silicon MLX numerical equivalence against a live Gemma 4 checkpoint:
    python tests/test_streaming_equivalence.py --model mlx-community/gemma-4-e2b-it-4bit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

from audio_tokens import SAMPLE_RATE, analyze_pcm_chunk
from model_compat import IncompatibleModelError, validate_config_dict


def test_model_compat_rules() -> None:
    # 1. Valid Gemma 4 Edge model (E2B / E4B with strictly causal audio_config)
    valid_cfg = {
        "model_type": "gemma4",
        "audio_ms_per_token": 40,
        "quantization": {"bits": 4, "group_size": 64},
        "audio_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 12,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
        },
    }
    chk = validate_config_dict(valid_cfg, "mlx-community/gemma-4-e2b-it-4bit", estimated_gb=2.9, ram_gb=48.0)
    assert chk.audio_ms_per_token == 40
    assert chk.chunk_tokens == 12
    assert chk.context_right == 0
    assert not chk.warnings

    # 2. Gemma 4 26B/31B without audio_config MUST be rejected
    no_audio_cfg = {"model_type": "gemma4", "quantization": {"bits": 4}}
    try:
        validate_config_dict(no_audio_cfg, "mlx-community/gemma-4-26b-it-4bit", estimated_gb=15.0, ram_gb=48.0)
        raise AssertionError("Expected IncompatibleModelError for audio-less Gemma 4")
    except IncompatibleModelError:
        pass

    # 3. Non-Gemma4 model (e.g. Qwen3.5) MUST be rejected
    qwen_cfg = {"model_type": "qwen3_5", "vision_config": {}}
    try:
        validate_config_dict(qwen_cfg, "mlx-community/Qwen3.5-4B-MLX-4bit", estimated_gb=3.1, ram_gb=48.0)
        raise AssertionError("Expected IncompatibleModelError for Qwen3.5")
    except IncompatibleModelError:
        pass

    print("[PASS] test_model_compat_rules")


def test_vad_metrics() -> None:
    silence = np.zeros(1280, dtype=np.float32)
    m_sil, spec = analyze_pcm_chunk(silence)
    assert not m_sil.is_speech
    assert m_sil.rms < 1e-4

    # 440 Hz tone simulating voiced energy
    t = np.arange(1280, dtype=np.float32) / SAMPLE_RATE
    voiced = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    m_vox, _ = analyze_pcm_chunk(voiced, prev_spectrum=spec)
    assert m_vox.is_speech
    assert m_vox.rms > 0.08
    print("[PASS] test_vad_metrics")


def test_mlx_streaming_vs_batch(model_id: str) -> None:
    """Verifies:
    1. StreamingAudioEncoder (480 ms causal chunks) matches encode_audio_batch closely.
    2. AudioSession.checkpoint() / rewind() restores exact greedy logits across
       KVCache + RotatingKVCache layers.
    """
    import mlx.core as mx
    from audio_tokens import StreamingAudioEncoder, encode_audio_batch
    from session import AudioSession, load_gemma4_audio

    print(f"[MLX] Loading {model_id} …")
    model, processor, _ = load_gemma4_audio(model_id)

    # Synthetic 2.1s speech-like harmonic signal (crosses 4 native 480ms chunks + tail)
    rng = np.random.default_rng(42)
    n_samples = int(SAMPLE_RATE * 2.1)
    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
    wav = (
        0.18 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.09 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.02 * rng.standard_normal(n_samples).astype(np.float32)
    ).astype(np.float32)

    # 1. Batch reference encode
    batch_emb, n_batch = encode_audio_batch(model, processor, wav)

    # 2. Incremental 80 ms PCM streaming encode
    encoder = StreamingAudioEncoder(model, processor)
    step = int(SAMPLE_RATE * 0.08)
    pieces = []
    for i in range(0, wav.size, step):
        out = encoder.push_pcm(wav[i : i + step])
        if out is not None:
            pieces.append(out)
    tail = encoder.flush()
    if tail is not None:
        pieces.append(tail)
    stream_emb = mx.concatenate(pieces, axis=0)
    mx.eval(stream_emb)

    assert stream_emb.shape[0] == n_batch, (
        f"Token count mismatch: stream={stream_emb.shape[0]} vs batch={n_batch}"
    )

    # Cosine similarity on all interior tokens (excluding final edge frame)
    n_cmp = max(1, n_batch - 2)
    a = stream_emb[:n_cmp].astype(mx.float32)
    b = batch_emb[:n_cmp].astype(mx.float32)
    cos = mx.sum(a * b, axis=-1) / (
        mx.sqrt(mx.sum(a * a, axis=-1)) * mx.sqrt(mx.sum(b * b, axis=-1)) + 1e-8
    )
    mean_cos = float(mx.mean(cos).item())
    min_cos = float(mx.min(cos).item())
    max_abs = float(mx.max(mx.abs(a - b)).item())
    print(
        f"[MLX] Streaming vs Batch ({n_batch} tokens): "
        f"mean_cos={mean_cos:.6f} | min_cos={min_cos:.6f} | max_abs={max_abs:.5f}"
    )
    assert mean_cos > 0.995, f"Streaming encoder drifted from batch: mean_cos={mean_cos}"

    # 3. Checkpoint / Rewind exactness over KVCache + RotatingKVCache
    session = AudioSession(model, processor)
    mark = session.checkpoint()
    logits_before = mx.array(session.logits)

    session.begin_audio_turn()
    session.audio_chunk(stream_emb[:12], flush_now=True)
    session.rewind(mark)

    diff = float(mx.max(mx.abs(session.logits - logits_before)).item())
    assert diff == 0.0, f"Rewind logits mismatch: {diff}"

    # Verify next forward pass after rewind matches a fresh turn
    session.begin_audio_turn()
    session.audio_chunk(stream_emb[:12], flush_now=True)
    logits_after_1 = mx.array(session.logits)
    session.rewind(mark)
    session.begin_audio_turn()
    session.audio_chunk(stream_emb[:12], flush_now=True)
    logits_after_2 = mx.array(session.logits)
    replay_diff = float(mx.max(mx.abs(logits_after_1 - logits_after_2)).item())
    print(f"[MLX] Checkpoint/Rewind replay max_abs_diff={replay_diff:.6f}")
    assert replay_diff < 1e-4, f"Cache rewind replay mismatch: {replay_diff}"
    print("[PASS] test_mlx_streaming_vs_batch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Run live MLX equivalence on this Gemma 4 model")
    args = parser.parse_args()

    test_model_compat_rules()
    test_vad_metrics()
    if args.model:
        test_mlx_streaming_vs_batch(args.model)
    else:
        print("\n(Tip: pass --model mlx-community/gemma-4-e2b-it-4bit to run GPU streaming equivalence)")


if __name__ == "__main__":
    main()
