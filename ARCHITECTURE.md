# Streaming Audio Tokens Directly into an Unmodified Local Gemma 4 Model

Most local voice agents still treat live speech like an offline audio file. You talk into your microphone, a VAD waits `500–800 ms` to make sure you stopped, Whisper transcribes the entire clip into text, an LLM prefills that text from scratch, and a TTS engine speaks back — easily `1.5–4.0 seconds` of dead air, zero awareness of prosody or interruptions, and no way to pair live voice with live desktop actions.

**`mlx-delta-audio`** applies the exact same low-level harness philosophy as `mlx-delta-cua` (`Forschen/Vision`) to **unmodified, off-the-shelf Gemma 4 Edge models (`E2B` / `E4B`)** on Apple Silicon: **stream raw audio tokens directly into the model's live KV cache while the user is still speaking**, without modifying a single weight.

```mermaid
flowchart TB
    subgraph BATCH["Classic Batch / Wait-for-Silence"]
        direction TB
        B1["Full Utterance (e.g. 10.0 s PCM = 250 tok)"] --> B2["Wait for Endpoint Silence"]
        B2 --> B3["Encode Entire Audio (USM + 12x Conformer)"]
        B3 --> B4["Prefill All 250 Audio Tokens at Once"]
        B4 --> B5["Decode First Token (400 ms TTFT on E4B)"]
    end

    subgraph STREAM["Incremental Causal Audio-Token Streaming (Gemma 4)"]
        direction TB
        S1["16 kHz Mic Ringbuffer (80 ms frames)"] --> S2["CPU Acoustic Gate + 240 ms Pre-Roll (<0.2 ms)"]
        S2 -->|"Speech Active"| S3["Incremental USM Mel -> SSCP (4x Subsample = 25 Hz)"]
        S3 --> S4["O(1) Stateful Causal Conformer (12 tok = 480 ms, right_ctx=0)"]
        S4 --> S5["Direct inputs_embeds + PLE(0) + mm_type=3 -> Live KV Cache"]
        S5 -.->|"Mid-Sentence"| S8["Speculative probe_mid_sentence() via checkpoint()/rewind()"]
        S5 -->|"Silence >= 520 ms"| S6["Skip Redundant Silence Tail -> <audio|> -> Instant Decode (~23 ms TTFT!)"]
        S6 -.->|"User Interrupts"| S7["1-Token Abort + checkpoint()/rewind() Barge-In"]
    end
```

---

## 1. Core / Consumer Architecture (`agent/` vs. `demo/`)

The codebase enforces a strict boundary so the streaming engine can be embedded directly into macOS `VisionHarness.app` or any other voice agent without pulling in demo code:

```mermaid
flowchart LR
    subgraph CORE["Audio Core (agent/) — Zero UI Dependencies"]
        AT["audio_tokens.py\nStreamingAudioEncoder\n(25 Hz Causal Conformer)"]
        AS["session.py\nAudioSession\n(inputs_embeds, PLE, KV Checkpoints,\nprobe_mid_sentence, transcribe_embeds)"]
        ST["stream_tracker.py\nAudioStreamTracker\n(VAD, Pre-Roll, Silence-Tail Skip,\nforce_endpoint, Barge-In)"]
        MC["model_compat.py\nPre-Download Config & RAM Guard"]
        AT --> ST
        AS --> ST
    end

    subgraph DEMO["Studio & A/B Consumer (demo/)"]
        CT["controller.py\nSingle-GPU-Thread Loop"]
        AB["ab_live.py / ab_replay.py\nSplit-Screen A/B Runners"]
        BD["board.py + prompts.py\nBoardState + Compact Line-DSL"]
        LG["session_logger.py\nevents.jsonl + WAV Clips"]
        SV["server.py + static/\nHTTP/SSE + Konva + Chart.js"]
        CT --> AB
        CT --> BD
        CT --> LG
        CT --> SV
    end

    ST --> CT
    AS --> CT
    AT --> AB
```

---

## 2. What a Gemma 4 Audio Token Actually Is (25 Hz / 40 ms)

Just as Qwen3.5's Vision Tower turns every `32 × 32 px` desktop tile into **1 vision token**, Gemma 4's Universal Speech Model (USM) audio tower turns every **`40 ms` slice of 16 kHz audio** into **1 continuous audio soft token** (`25 tokens/second`):

1. **USM Log-Mel Frontend:** `16,000 Hz` mono PCM → `20 ms` Hann window (`320` samples), `10 ms` hop (`160` samples), `128` HTK mel bins (`100` mel frames/second).
2. **SubSampleConvProjection (SSCP):** Two stride-2 `3 × 3` Conv2d blocks downsample time by `4×` → `100 / 4 = 25` tokens/second (`40 ms` per token, `640` raw samples per token).
3. **12-Layer Causal Conformer (`mlx_vlm/models/gemma4/audio.py`):**
   - `attention_chunk_size = 12` (**480 ms** per native block)
   - `attention_context_left = 13` (12 past tokens = 480 ms left receptive field)
   - **`attention_context_right = 0`** (**zero future lookahead!**)
   - `ConformerLightConv1d`: `kernel_size = 5`, `causal_padding = 4` (**zero future lookahead!**)
4. **Multimodal Projection (`embed_audio`):** RMSNorm + Linear projects each `1024`/`1536`-dim Conformer output straight into Gemma 4's language-model embedding space.

Because **`attention_context_right == 0`** across all 12 Conformer layers, Gemma 4's audio tower is **natively causal**. Unlike bidirectional Whisper encoders (which force full-window re-encoding or suffer boundary drift), every 480 ms chunk depends strictly on the past.

---

## 3. O(1) Stateful Streaming Inside `StreamingAudioEncoder`

In [agent/audio_tokens.py](agent/audio_tokens.py), `StreamingAudioEncoder` wraps Gemma 4's exact weights without altering them:

- **Incremental Mel Extraction:** Only newly arrived 80 ms PCM frames run through `rfft` + `mel_filters`, keeping a 320-sample overlap tail matching `Gemma4AudioFeatureExtractor` bit-for-bit.
- **Exact SSCP Boundary Halo (40 ms lookahead):** Because SSCP's two `3 × 3` stride-2 convolutions touch 1 neighbor frame on each side, we feed `[4-frame left halo | 48-frame core | 4-frame right halo]` into SSCP (`<0.5 ms`) and slice out the exact 12 interior tokens.
- **Stateful 12-Layer Conformer (`_ConformerStreamState`):** Each layer keeps only:
  - `past_k`, `past_v`: `[1, 12, 8, 128]` (rolling 12-token local attention context)
  - `conv_buf`: `[1, 4, 1024]` (rolling 4-token depthwise `Conv1d` state)
  - Reuses `AudioAttention._rel_pos` and `AudioEncoder._build_causal_valid_mask()` directly, then calls `mx.eval()` on the new embeddings and rolling states so MLX computation graphs stay O(1) over arbitrary utterance lengths.

Verified in [tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py): streaming 80 ms PCM chunks through `StreamingAudioEncoder` matches full-utterance `encode_audio_batch` to **`mean_cos = 1.000000`** (`max_abs = 0.00036`).

---

## 4. Direct `inputs_embeds`, PLE Invariants, Hybrid Checkpointing & Silence-Tail Skip

In [agent/session.py](agent/session.py), `AudioSession` injects each freshly encoded `[12, D]` audio chunk straight into `model.language_model` via a tiny incremental prefill pass (`~15–22 ms` on Apple Silicon). Four Gemma 4 invariants must hold for exact output quality and minimum latency:

1. **`embed_scale` on text tokens:** Gemma 4 multiplies text embeddings by `language_model.model.embed_scale` (`sqrt(hidden_size)`), whereas `embed_audio` outputs are already scaled for the LM residual stream.
2. **Per-Layer Inputs (PLE) zero-masking on E2B/E4B:** Gemma 4 Edge models inject per-layer token embeddings (`hidden_size_per_layer_input = 256`). Matching `gemma4.py`, text tokens pass their real token IDs into `get_per_layer_inputs(...)`, while audio soft tokens **must pass `0`**.
3. **Hybrid `KVCache` + `RotatingKVCache` Checkpointing (`bos_mark` & `sys_mark`):** Gemma 4 alternates 4 sliding-window layers (`RotatingKVCache(max_size=512)`) with 1 full-attention layer (`KVCache`), sharing those caches across the upper 20 layers. `AudioSession.checkpoint()` records offsets for `KVCache` and evaluates/clones `prefix_cache_snapshot()` for `RotatingKVCache`, enabling:
   - **0 ms `sys_mark` rewind** (keep task system prompt hot forever)
   - **`bos_mark` verbatim transcription (`transcribe_embeds`)** cleanly bypassing custom system prompts for post-turn debug logging
   - **1-token Barge-In abort + rewind** when the user interrupts mid-response
   - **`probe_mid_sentence()`** speculative peeking while `<|audio>` is still open
4. **Silence-Tail Flush Skip (`agent/stream_tracker.py`):** A native chunk plus right halo covers `48 + 4 = 52` mel frames (`520 ms`). Whenever VAD detects `silence_ms >= 520 ms` at utterance end, every spoken millisecond has already cleared the encoder and been prefilled into the live KV cache during the silence wait — skipping the redundant `encoder.flush()` on pure trailing silence drops post-speech TTFT from ~80–100 ms down to **~13 ms (E2B)** and **~23 ms (E4B)**.

```mermaid
sequenceDiagram
    participant Mic as 16 kHz Mic (80 ms)
    participant VAD as AudioStreamTracker (VAD + Pre-Roll)
    participant Enc as StreamingAudioEncoder (Causal Conformer)
    participant LM as Gemma 4 LM (KVCache + RotatingKVCache)

    LM->>LM: Prefill BOS (bos_mark) + system prompt (sys_mark)
    Mic->>VAD: Silent frames -> gated (240 ms pre-roll kept)
    Mic->>VAD: Speech onset!
    VAD->>LM: Open <|turn>user\n<|audio>
    loop Every 480 ms While Speaker Talks
        Mic->>Enc: New PCM -> incremental mel -> 12 audio tokens
        Enc->>LM: inputs_embeds [1, 12, D] + PLE(0) + mm_type=3 (~18 ms)
        LM-->>LM: Optional probe_mid_sentence() via checkpoint()/rewind()
    end
    Mic->>VAD: Endpoint silence (>= 520 ms)
    VAD->>LM: Skip pure-silence tail -> <audio|><turn|>\n<|turn>model\n
    LM-->>LM: Instant first token (~13 ms E2B / ~23 ms E4B!)
```

---

## 5. Measured Scaling, Forecast & End-to-End Optimization

### O(1) Streaming vs. Super-Linear Batch Prefill (Measured 1.5–20 s, Forecast to 60 s)

Measured on Apple M4 Pro (48 GB) across `gemma-4-e2b-it-4bit` and `gemma-4-e4b-it-4bit`, with quadratic `O(N²)` LM prefill scaling projected out to Gemma 4's 30 s window (750 tokens) and 60 s continuous streaming (1,500 tokens):

![Audio Tokens Scaling & Forecast](assets/audio_tokens_forecast.png)

![E2B vs E4B Multi-Duration Scaling](assets/audio_scaling.png)

### Output Token Bottleneck: Verbose JSON vs. Compact Line-DSL

Even with a 10–24× TTFT speedup, autoregressive token decoding dominates perceived latency if each whiteboard action requires ~22 JSON tokens. Replacing JSON with a compact 1-line-per-action DSL (`D circle blue top-right`, `C 1 2`, `U 1 2` — ~5 tokens/action, rendered incrementally line-by-line via `extract_completed_actions`) reduced total post-speech reaction time by **1.4×–2.9×** and sped up mid-sentence probes from ~600 ms to ~120–180 ms:

![Verbose JSON vs Compact Line-DSL Optimization](assets/dsl_vs_json_latency.png)

### Live Studio Split-Screen Verification (12.4 s German Multi-Step Utterance)

![A/B Studio Screenshot](assets/screenshot_ab_benchmark.png)

---

## 6. Integrating into `VisionHarness.app` (Unified Audio + Vision)

Because `AudioSession`, `StreamingAudioEncoder`, and `AudioStreamTracker` have zero UI coupling:
- **Standalone now:** Run and benchmark from the terminal via `agent/live_agent.py` or inspect live turns & audio snippets via `tests/visual_audio_demo.py`.
- **macOS `VisionHarness.app`:** `agent/harness_worker.py` already speaks the exact same JSON-line stdin/stdout + Unix-domain socket (`/tmp/audio-harness.sock`) protocol as `Vision/agent/harness_worker.py`. On the Swift side, `VisionHarness.app` only needs an `AVAudioEngine` tap with `setVoiceProcessingEnabled(true)` (hardware Acoustic Echo Cancellation) pushing 16 kHz float32 PCM over `/tmp/audio-harness.sock`.
- **Unified Audio + Vision:** Since Gemma 4 E2B/E4B natively has both `vision_tower` and `audio_tower`, the exact same `AudioSession` can accept interleaved vision delta crops (`mm_token_type_ids = 1`) alongside live audio chunks (`mm_token_type_ids = 3`) in a single persistent KV cache.
