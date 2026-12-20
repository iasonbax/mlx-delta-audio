"""Gemma 4 Causal Streaming Audio Token Encoder & Lightweight Acoustic Gate.

Matches `mlx_vlm.models.gemma4.audio.AudioEncoder` bit-for-bit on Apple Silicon
while running incrementally in O(1) time per 480 ms (12-token) native chunk:

- USM log-mel spectrogram: 16 kHz, 20 ms window, 10 ms hop, 128 mel bins.
- SubSampleConvProjection (SSCP): 2x stride-2 Conv2d -> 4x temporal subsampling
  -> 1 audio soft token = 40 ms (25 Hz).
- 12 Conformer blocks with strictly causal chunked local attention
  (`attention_chunk_size = 12`, `attention_context_left = 13`,
   `attention_context_right = 0`) and causal depthwise LightConv1d (`kernel = 5`).

Because right-context is zero across all 12 Conformer layers, carrying a tiny
per-layer KV state (12 tokens) + depthwise-conv state (4 tokens) lets us stream
each 480 ms audio chunk straight into `embed_audio` -> LM `inputs_embeds` with
zero full-utterance re-encoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SAMPLE_RATE = 16_000
HOP_SAMPLES = 160          # 10 ms per mel frame
FRAME_SAMPLES = 320        # 20 ms Hann window
SUBSAMPLE_FACTOR = 4       # 2x stride-2 Conv2d in SSCP
SAMPLES_PER_TOKEN = HOP_SAMPLES * SUBSAMPLE_FACTOR  # 640 samples = 40 ms (25 Hz)
AUDIO_MS_PER_TOKEN = 40
NATIVE_CHUNK_TOKENS = 12   # 12 tokens * 40 ms = 480 ms
NATIVE_CHUNK_MEL_FRAMES = NATIVE_CHUNK_TOKENS * SUBSAMPLE_FACTOR  # 48 mel frames
NATIVE_CHUNK_SAMPLES = NATIVE_CHUNK_TOKENS * SAMPLES_PER_TOKEN    # 7,680 samples


@dataclass(frozen=True)
class ChunkMetrics:
    """Fast CPU-side acoustic statistics for VAD & silence gating (<0.2 ms)."""

    rms: float
    dbfs: float
    zcr: float
    spectral_flux: float
    is_speech: bool


def analyze_pcm_chunk(
    pcm: np.ndarray,
    *,
    prev_spectrum: np.ndarray | None = None,
    rms_threshold: float = 0.012,
    flux_threshold: float = 0.08,
) -> tuple[ChunkMetrics, np.ndarray]:
    """Computes lightweight energy, ZCR, and spectral flux on float32 mono PCM."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if x.size == 0:
        empty = np.zeros(129, dtype=np.float32)
        return ChunkMetrics(0.0, -96.0, 0.0, 0.0, False), empty

    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    dbfs = float(20.0 * math.log10(max(rms, 1e-5)))

    signs = x >= 0.0
    zcr = float(np.mean(signs[1:] != signs[:-1])) if x.size > 1 else 0.0

    # Coarse 256-pt magnitude spectrum over the chunk for fast spectral flux
    n_fft = 256
    if x.size < n_fft:
        padded = np.pad(x, (0, n_fft - x.size))
        spec = np.abs(np.fft.rfft(padded))
    else:
        n_frames = x.size // n_fft
        frames = x[: n_frames * n_fft].reshape(n_frames, n_fft)
        spec = np.mean(np.abs(np.fft.rfft(frames, axis=-1)), axis=0)
    spec = spec.astype(np.float32)
    spec_norm = spec / (float(np.linalg.norm(spec)) + 1e-6)

    if prev_spectrum is None or prev_spectrum.shape != spec_norm.shape:
        flux = 0.0
    else:
        diff = np.maximum(spec_norm - prev_spectrum, 0.0)
        flux = float(np.sum(diff))

    # Speech bands typically sit below 0.35 ZCR and above floor RMS
    is_speech = (rms >= rms_threshold and zcr < 0.45) or (
        rms >= rms_threshold * 0.65 and flux >= flux_threshold and zcr < 0.40
    )
    return ChunkMetrics(rms, dbfs, zcr, flux, is_speech), spec_norm


def encode_audio_batch(
    model: Any,
    processor: Any,
    waveform: np.ndarray,
    *,
    sampling_rate: int = SAMPLE_RATE,
) -> tuple[mx.array, int]:
    """Reference full-utterance batch encode through `audio_tower` + `embed_audio`.

    Returns `(embeds [N_tok, D_text], n_tokens)` matching Gemma4Processor exactly.
    """
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        d_text = model.config.text_config.hidden_size
        return mx.zeros((0, d_text), dtype=mx.bfloat16), 0

    fe = processor.feature_extractor
    feats = fe([wav], sampling_rate=sampling_rate, return_attention_mask=True)
    mel = mx.array(np.asarray(feats["input_features"][0], dtype=np.float32))[None]
    valid = mx.array(np.asarray(feats["input_features_mask"][0], dtype=np.bool_))[None]
    # AudioEncoder expects `mask` where True == invalid/padding.
    invalid_mask = ~valid

    enc, out_invalid = model.audio_tower(mel, invalid_mask)
    proj = model.embed_audio(enc)

    # Match Gemma4Processor._compute_audio_num_tokens
    ms_per_tok = int(getattr(model.config, "audio_ms_per_token", AUDIO_MS_PER_TOKEN))
    max_toks = int(getattr(model.config, "audio_soft_tokens_per_image", 750))
    n_expected = min(math.ceil((wav.size / sampling_rate * 1000.0) / ms_per_tok), max_toks)
    n_valid = int(mx.sum(~out_invalid[0]).item())
    n_tok = min(n_expected, n_valid, proj.shape[1])

    out = proj[0, :n_tok]
    mx.eval(out)
    return out, n_tok


class _ConformerStreamState:
    """Per-layer streaming state for Gemma 4's 12 strictly-causal Conformer blocks."""

    def __init__(self, audio_tower: Any):
        cfg = audio_tower.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.chunk_size = int(cfg.attention_chunk_size)
        self.max_past = max(0, int(cfg.attention_context_left) - 1)
        self.num_heads = int(cfg.num_attention_heads)
        self.hidden_size = int(cfg.hidden_size)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_pad = int(cfg.conv_kernel_size) - 1
        self.causal_valid_mask = audio_tower._build_causal_valid_mask()
        self.reset()

    def reset(self) -> None:
        self.past_k: list[mx.array] = [
            mx.zeros((1, self.max_past, self.num_heads, self.head_dim), dtype=mx.float32)
            for _ in range(self.num_layers)
        ]
        self.past_v: list[mx.array] = [
            mx.zeros((1, self.max_past, self.num_heads, self.head_dim), dtype=mx.float32)
            for _ in range(self.num_layers)
        ]
        self.past_valid: list[mx.array] = [
            mx.zeros((1, self.max_past), dtype=mx.bool_)
            for _ in range(self.num_layers)
        ]
        self.conv_buf: list[mx.array] = [
            mx.zeros((1, self.conv_pad, self.hidden_size), dtype=mx.float32)
            for _ in range(self.num_layers)
        ]

    def step_block(
        self,
        layer_idx: int,
        block: Any,
        x: mx.array,
        invalid_mask: mx.array,
    ) -> mx.array:
        """Runs one ConformerBlock on `[1, T_cur, D]` (`T_cur <= chunk_size`) with O(1) state."""
        T_cur = x.shape[1]
        x = block.feed_forward1(x)

        # ── Strictly-causal chunked self-attention with rolling 12-token KV state ──
        residual = x
        x_in = mx.clip(x, -block.gradient_clipping, block.gradient_clipping)
        x_in = block.norm_pre_attn(x_in)

        attn = block.self_attn
        q = attn.q_proj(x_in).astype(mx.float32).reshape(1, T_cur, self.num_heads, self.head_dim)
        k = attn.k_proj(x_in).astype(mx.float32).reshape(1, T_cur, self.num_heads, self.head_dim)
        v = attn.v_proj(x_in).astype(mx.float32).reshape(1, T_cur, self.num_heads, self.head_dim)

        per_dim_scale = nn.softplus(attn.per_dim_scale)
        q = q * (attn.q_scale * per_dim_scale)
        k = k * attn.k_scale

        valid_cur = ~invalid_mask  # [1, T_cur]

        # Pad short trailing chunk to `chunk_size` so `_rel_pos` geometry stays exact
        pad_len = self.chunk_size - T_cur
        if pad_len > 0:
            q_blk = mx.pad(q, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
            k_blk = mx.pad(k, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
            v_blk = mx.pad(v, [(0, 0), (0, pad_len), (0, 0), (0, 0)])
            valid_blk = mx.pad(valid_cur, [(0, 0), (0, pad_len)])
        else:
            q_blk, k_blk, v_blk, valid_blk = q, k, v, valid_cur

        k_ctx = mx.concatenate([self.past_k[layer_idx], k_blk], axis=1)
        v_ctx = mx.concatenate([self.past_v[layer_idx], v_blk], axis=1)
        valid_ctx = mx.concatenate([self.past_valid[layer_idx], valid_blk], axis=1)

        # Update rolling KV state with only real (unpadded) frames
        k_next = mx.concatenate([self.past_k[layer_idx], k], axis=1)[:, -self.max_past :]
        v_next = mx.concatenate([self.past_v[layer_idx], v], axis=1)[:, -self.max_past :]
        valid_next = mx.concatenate([self.past_valid[layer_idx], valid_cur], axis=1)[
            :, -self.max_past :
        ]
        self.past_k[layer_idx] = k_next
        self.past_v[layer_idx] = v_next
        self.past_valid[layer_idx] = valid_next

        # Reuse AudioAttention's exact relative position & softcap math
        query_blocks = q_blk[:, None, :, :, :]   # [1, 1, W, N, H]
        key_blocks = k_ctx[:, None, :, :, :]     # [1, 1, C, N, H]
        value_blocks = v_ctx[:, None, :, :, :]   # [1, 1, C, N, H]

        condition = (
            valid_ctx[:, None, None, None, :]
            & self.causal_valid_mask[None, None, None, :, :]
        )
        logits = attn._rel_pos(query_blocks, key_blocks)
        logits = mx.tanh(logits / attn.softcap) * attn.softcap
        logits = mx.where(condition, logits, attn.invalid_logits_value)

        probs = mx.softmax(logits, axis=-1)
        context = mx.einsum("bnuwc,bucnh->buwnh", probs, value_blocks)
        context = context.reshape(1, self.chunk_size, self.num_heads * self.head_dim)[:, :T_cur]
        attn_out = attn.post(context)
        attn_out = mx.clip(attn_out, -block.gradient_clipping, block.gradient_clipping)
        x = residual + block.norm_post_attn(attn_out)

        # Zero out invalid positions before causal LightConv1d
        x = x * valid_cur[:, :, None].astype(x.dtype)

        # ── Causal LightConv1d with 4-token rolling conv state ──
        lconv = block.lconv1d
        conv_res = x
        cx = lconv.pre_layer_norm(x)
        cx = lconv.linear_start(cx)
        cx1, cx2 = mx.split(cx, 2, axis=-1)
        cx = cx1 * mx.sigmoid(cx2)

        prev_buf = self.conv_buf[layer_idx].astype(cx.dtype)
        cx_padded = mx.concatenate([prev_buf, cx], axis=1)
        self.conv_buf[layer_idx] = cx_padded[:, -self.conv_pad :].astype(mx.float32)

        cx = mx.conv_general(
            cx_padded,
            lconv.depthwise_conv1d.weight,
            stride=1,
            padding=0,
            groups=cx_padded.shape[-1],
        )
        cx = mx.clip(cx, -lconv.gradient_clipping, lconv.gradient_clipping)
        cx = lconv.conv_norm(cx)
        cx = nn.silu(cx)
        cx = lconv.linear_end(cx)
        x = cx + conv_res

        x = block.feed_forward2(x)
        x = mx.clip(x, -block.gradient_clipping, block.gradient_clipping)
        return block.norm_out(x)


class StreamingAudioEncoder:
    """Incremental Gemma 4 audio encoder emitting `[N_tok, D_text]` embeddings chunk-by-chunk.

    Usage per utterance:
        encoder.reset()
        for pcm_chunk in mic_chunks:
            embeds = encoder.push_pcm(pcm_chunk)  # emits 12-token (480 ms) chunks as ready
            if embeds is not None:
                session.audio_chunk(embeds)
        tail = encoder.flush()                    # emits trailing <480 ms tokens at utterance end
        if tail is not None:
            session.audio_chunk(tail)

    Design details:
    - Waveform-to-mel runs incrementally on raw 16 kHz PCM using the exact USM
      parameters from `processor.feature_extractor` (no full-utterance FFT recompute).
    - SSCP (2x stride-2 Conv2d) runs on each 48-mel-frame block with a 4-frame left
      and 4-frame right halo (total 40 ms lookahead), producing exact interior SSCP
      tokens in <0.5 ms.
    - All 12 Conformer layers run with O(1) stateful KV (12 tokens) and depthwise
      conv (4 tokens) buffers — zero quadratic growth over long utterances.
    """

    # 4 mel frames = 1 SSCP output token (covers both stride-2 3x3 conv receptive fields)
    _HALO_MEL = 4

    def __init__(self, model: Any, processor: Any):
        self.model = model
        self.audio_tower = model.audio_tower
        self.embed_audio = model.embed_audio
        self.fe = processor.feature_extractor
        self.chunk_tokens = int(self.audio_tower.config.attention_chunk_size)
        self.chunk_mel = self.chunk_tokens * SUBSAMPLE_FACTOR
        self.max_tokens = int(getattr(model.config, "audio_soft_tokens_per_image", 750))
        self.state = _ConformerStreamState(self.audio_tower)
        self.reset()

    def reset(self) -> None:
        self.state.reset()
        # Semicausal left-padding matching Gemma4AudioFeatureExtractor (frame_length // 2 zeros)
        self._pcm_buf = np.zeros(self.fe.frame_length // 2, dtype=np.float32)
        self._mel_buf = np.zeros((0, self.fe.feature_size), dtype=np.float32)
        self._mel_left_halo: np.ndarray | None = None
        self.emitted_tokens = 0
        self.total_samples = 0

    def _pcm_to_new_mel(self, pcm: np.ndarray) -> np.ndarray:
        """Extracts exact USM log-mel frames for newly arrived PCM samples."""
        wav = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return np.zeros((0, self.fe.feature_size), dtype=np.float32)

        self.total_samples += wav.size
        if self.fe.input_scale_factor != 1.0:
            wav = wav * self.fe.input_scale_factor

        buf = np.concatenate([self._pcm_buf, wav])
        frame_size = self.fe.frame_length + 1
        if buf.size < frame_size:
            self._pcm_buf = buf
            return np.zeros((0, self.fe.feature_size), dtype=np.float32)

        n_frames = (buf.size - frame_size) // self.fe.hop_length + 1
        consumed = n_frames * self.fe.hop_length
        self._pcm_buf = buf[consumed:]

        # Build strided frames matching Gemma4AudioFeatureExtractor._extract_spectrogram
        strides = (buf.strides[0] * self.fe.hop_length, buf.strides[0])
        frames_raw = np.lib.stride_tricks.as_strided(
            buf, shape=(n_frames, frame_size), strides=strides
        )

        if self.fe.preemphasis > 0.0:
            if self.fe.preemphasis_htk_flavor:
                first = frames_raw[:, :1] * (1.0 - self.fe.preemphasis)
                rest = frames_raw[:, 1:-1] - self.fe.preemphasis * frames_raw[:, :-2]
                frames = np.concatenate([first, rest], axis=-1)
            else:
                frames = frames_raw[:, 1:] - self.fe.preemphasis * frames_raw[:, :-1]
        else:
            frames = frames_raw[:, :-1]

        frames = frames * self.fe.window
        stft = np.fft.rfft(frames, n=self.fe.fft_length, axis=-1)
        mag = np.abs(stft)
        mel = np.matmul(mag, self.fe.mel_filters)
        log_mel = np.log(mel + self.fe.mel_floor)

        if self.fe.per_bin_mean is not None:
            log_mel = log_mel - self.fe.per_bin_mean.squeeze(0)
        if self.fe.per_bin_stddev is not None:
            log_mel = log_mel / self.fe.per_bin_stddev.squeeze(0)

        return log_mel.astype(np.float32)

    def _encode_sscp_and_conformer(
        self,
        mel_chunk: np.ndarray,
        right_halo: np.ndarray | None,
        *,
        is_final: bool = False,
    ) -> mx.array:
        """Runs SSCP with exact boundary halos, then stateful 12-layer Conformer + embed_audio."""
        n_core = mel_chunk.shape[0]
        if n_core == 0:
            d_text = self.model.config.text_config.hidden_size
            return mx.zeros((0, d_text), dtype=mx.bfloat16)

        # Pad core mel frames up to a multiple of 4 (for final short chunks)
        pad_core = (-n_core) % SUBSAMPLE_FACTOR
        if pad_core > 0:
            core_padded = np.pad(mel_chunk, ((0, pad_core), (0, 0)))
            core_invalid = np.concatenate(
                [np.zeros(n_core, dtype=bool), np.ones(pad_core, dtype=bool)]
            )
        else:
            core_padded = mel_chunk
            core_invalid = np.zeros(n_core, dtype=bool)

        n_tok_core = core_padded.shape[0] // SUBSAMPLE_FACTOR

        # Assemble [left_halo (optional) | core | right_halo (optional)]
        parts = []
        masks = []
        drop_left_toks = 0
        if self._mel_left_halo is not None:
            parts.append(self._mel_left_halo)
            masks.append(np.zeros(self._HALO_MEL, dtype=bool))
            drop_left_toks = self._HALO_MEL // SUBSAMPLE_FACTOR

        parts.append(core_padded)
        masks.append(core_invalid)

        if right_halo is not None and right_halo.shape[0] > 0:
            parts.append(right_halo)
            masks.append(np.zeros(right_halo.shape[0], dtype=bool))

        mel_in = mx.array(np.concatenate(parts, axis=0))[None]
        mask_in = mx.array(np.concatenate(masks, axis=0))[None]

        sscp_out, sscp_mask = self.audio_tower.subsample_conv_projection(mel_in, mask_in)
        x = sscp_out[:, drop_left_toks : drop_left_toks + n_tok_core]
        cur_invalid = sscp_mask[:, drop_left_toks : drop_left_toks + n_tok_core]

        # Save last 4 valid mel frames as left halo for the next chunk
        if not is_final and n_core >= self._HALO_MEL:
            self._mel_left_halo = mel_chunk[-self._HALO_MEL :].copy()

        # Run through the 12 stateful causal Conformer blocks
        for idx, block in enumerate(self.audio_tower.layers):
            x = self.state.step_block(idx, block, x, cur_invalid)

        if self.audio_tower.output_proj is not None:
            x = self.audio_tower.output_proj(x)

        x = mx.where(cur_invalid[:, :, None], 0.0, x)
        proj = self.embed_audio(x)[0]  # [n_tok_core, D_text]

        # Cap at model's max audio sequence length
        remaining = max(0, self.max_tokens - self.emitted_tokens)
        if proj.shape[0] > remaining:
            proj = proj[:remaining]

        self.emitted_tokens += int(proj.shape[0])

        # Force evaluation of embeddings + rolling encoder states so MLX graphs never grow
        to_eval = [proj, *self.state.past_k, *self.state.past_v, *self.state.past_valid, *self.state.conv_buf]
        mx.eval(*to_eval)
        return proj

    def push_pcm(self, pcm: np.ndarray) -> mx.array | None:
        """Feeds new 16 kHz mono float32 PCM samples.

        Returns `[N_tok, D_text]` embeddings whenever one or more full 480 ms
        (12-token) chunks + 40 ms SSCP lookahead halo are ready, else `None`.
        """
        new_mel = self._pcm_to_new_mel(pcm)
        if new_mel.shape[0] > 0:
            self._mel_buf = np.concatenate([self._mel_buf, new_mel], axis=0)

        chunks_out: list[mx.array] = []
        # Need `chunk_mel + _HALO_MEL` mel frames to emit a full chunk with exact SSCP right halo
        while (
            self._mel_buf.shape[0] >= self.chunk_mel + self._HALO_MEL
            and self.emitted_tokens < self.max_tokens
        ):
            core = self._mel_buf[: self.chunk_mel]
            right_halo = self._mel_buf[self.chunk_mel : self.chunk_mel + self._HALO_MEL]
            self._mel_buf = self._mel_buf[self.chunk_mel :]
            emb = self._encode_sscp_and_conformer(core, right_halo, is_final=False)
            if emb.shape[0] > 0:
                chunks_out.append(emb)

        if not chunks_out:
            return None
        return chunks_out[0] if len(chunks_out) == 1 else mx.concatenate(chunks_out, axis=0)

    def flush(self) -> mx.array | None:
        """Flushes any remaining buffered PCM/mel (<480 ms) at utterance end."""
        # Pad remaining PCM tail to emit final mel frame matching batch extractor
        pad_tail = max(0, (self.fe.frame_length + 1) - self._pcm_buf.size)
        if self.total_samples > 0 and self._pcm_buf.size > (self.fe.frame_length // 2):
            tail_mel = self._pcm_to_new_mel(np.zeros(pad_tail, dtype=np.float32))
            if tail_mel.shape[0] > 0:
                self._mel_buf = np.concatenate([self._mel_buf, tail_mel], axis=0)

        if self._mel_buf.shape[0] == 0 or self.emitted_tokens >= self.max_tokens:
            return None

        chunks_out: list[mx.array] = []
        while self._mel_buf.shape[0] > 0 and self.emitted_tokens < self.max_tokens:
            take = min(self.chunk_mel, self._mel_buf.shape[0])
            core = self._mel_buf[:take]
            self._mel_buf = self._mel_buf[take:]
            right_halo = (
                self._mel_buf[: self._HALO_MEL]
                if self._mel_buf.shape[0] >= self._HALO_MEL
                else None
            )
            emb = self._encode_sscp_and_conformer(
                core, right_halo, is_final=(self._mel_buf.shape[0] == 0)
            )
            if emb.shape[0] > 0:
                chunks_out.append(emb)

        if not chunks_out:
            return None
        out = chunks_out[0] if len(chunks_out) == 1 else mx.concatenate(chunks_out, axis=0)

        # Trim to exact expected token count for total utterance duration
        ms_per_tok = int(getattr(self.model.config, "audio_ms_per_token", AUDIO_MS_PER_TOKEN))
        expected_total = min(
            math.ceil((self.total_samples / SAMPLE_RATE * 1000.0) / ms_per_tok),
            self.max_tokens,
        )
        overshoot = self.emitted_tokens - expected_total
        if overshoot > 0 and out.shape[0] > overshoot:
            out = out[: out.shape[0] - overshoot]
            self.emitted_tokens -= overshoot
            mx.eval(out)

        return out if out.shape[0] > 0 else None
