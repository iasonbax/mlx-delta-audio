# Streaming Audio Tokens Directly into an Unmodified Local Gemma 4 Model

Most local voice agents still treat live speech like an offline recording. A voice activity detector (VAD) waits until the user has stopped talking, the whole clip is transcribed or encoded, and only then does the language model start its prefill. Every millisecond of that compute lands after the user has finished speaking.

**`mlx-delta-audio`** applies the harness idea of its sister project `mlx-delta-cua` (which streams only the changed 32 × 32 px screen tiles into a vision encoder) to **unmodified, off-the-shelf Gemma 4 Edge models (`E2B` / `E4B`)** on Apple Silicon: **encode the microphone signal into audio tokens and prefill them into the model's live KV cache while the user is still speaking**, without changing a single weight.

```mermaid
flowchart TB
    subgraph BATCH["Classic Batch / Wait-for-Silence"]
        direction TB
        B1["Full utterance (e.g. 10 s PCM = 250 audio tokens)"] --> B2["Wait for end-of-speech"]
        B2 --> B3["Encode entire clip (USM frontend + 12 Conformer layers)"]
        B3 --> B4["Prefill all audio tokens at once"]
        B4 --> B5["Decode first token (about 360 ms TTFT on E4B at 10 s)"]
    end

    subgraph STREAM["Incremental Causal Audio-Token Streaming (Gemma 4)"]
        direction TB
        S1["16 kHz mic ring buffer (80 ms frames)"] --> S2["CPU acoustic gate + 240 ms pre-roll"]
        S2 -->|"speech active"| S3["Incremental USM mel -> SSCP (4x subsampling = 25 Hz)"]
        S3 --> S4["Stateful causal Conformer (12 tokens = 480 ms, right context 0)"]
        S4 --> S5["inputs_embeds + PLE(0) + mm_type 3 -> live KV cache"]
        S5 -.->|"mid-sentence"| S8["Speculative probe_mid_sentence() via checkpoint()/rewind()"]
        S5 -->|"silence >= 520 ms"| S6["Skip redundant silence tail -> <audio|> -> decode (about 21 to 27 ms TTFT on E4B)"]
        S6 -.->|"user interrupts"| S7["1-token abort + checkpoint()/rewind() barge-in"]
    end
```

---

## 1. Core / Consumer Architecture (`agent/` vs. `demo/`)

The codebase keeps a strict boundary so the streaming engine can be embedded into another voice agent (for example the macOS `VisionHarness.app` of the sister project) without pulling in demo code:

```mermaid
flowchart LR
    subgraph CORE["Audio Core (agent/), no UI dependencies"]
        AT["audio_tokens.py\nStreamingAudioEncoder\n(25 Hz causal Conformer)"]
        AS["session.py\nAudioSession\n(inputs_embeds, PLE, KV checkpoints,\nprobe_mid_sentence, transcribe_embeds)"]
        ST["stream_tracker.py\nAudioStreamTracker\n(VAD, pre-roll, silence-tail skip,\nforce_endpoint, barge-in)"]
        MC["model_compat.py\nPre-download config & RAM guard"]
        AT --> ST
        AS --> ST
    end

    subgraph DEMO["Studio & A/B Consumer (demo/)"]
        CT["controller.py\nSingle GPU thread loop"]
        AB["ab_live.py / ab_replay.py\nSplit-screen A/B runners"]
        BD["board.py + prompts.py\nBoardState + compact line DSL"]
        LG["session_logger.py\nevents.jsonl + WAV clips"]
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

## 2. What a Gemma 4 Audio Token Is (25 Hz / 40 ms)

Gemma 4's E2B and E4B models ship an audio encoder based on Google's Universal Speech Model (USM): two subsampling convolutions followed by 12 Conformer layers. It turns every **40 ms slice of 16 kHz audio** into **one continuous audio soft token** (25 tokens per second; Gemma 3n used 6.25 tokens per second). One input may hold up to 30 s of audio (`audio_seq_length = 750` in the processor config).

1. **USM log-mel frontend:** 16,000 Hz mono PCM, 10 ms hop (160 samples), 128 mel bins, i.e. 100 mel frames per second.
2. **Subsampling conv projection (SSCP):** two stride-2 `3 × 3` Conv2d blocks reduce time by 4×: 100 / 4 = 25 tokens per second (40 ms or 640 samples per token).
3. **12-layer Conformer** (`mlx_vlm/models/gemma4/audio.py`), values from the model's `config.json`:
   - `attention_chunk_size = 12` (480 ms per native block)
   - `attention_context_left = 13` (12 past tokens, 480 ms of left context)
   - **`attention_context_right = 0`** (no future tokens in attention)
   - light Conv1d with `conv_kernel_size = 5`, padded causally (4 past tokens, no future tokens)
4. **Projection into the language model:** the 1024-dim Conformer output is projected to 1536 dims (`output_proj_dims`) and then by `embed_audio` (RMSNorm + linear) into the LM embedding space (1536 dims on E2B, 2560 on E4B).

Because `attention_context_right == 0` in all 12 layers and the convolutions are causal, every 480 ms block depends only on the past. The only look-ahead in the whole tower is one mel frame at each SSCP boundary (Section 3). A bidirectional encoder such as Whisper's has no such property: a streaming system on top of it has to re-encode a sliding window and reconcile hypotheses (see Section 7).

---

## 3. Stateful Streaming Inside `StreamingAudioEncoder`

In [agent/audio_tokens.py](agent/audio_tokens.py), `StreamingAudioEncoder` runs Gemma 4's weights incrementally without altering them:

- **Incremental mel extraction:** only newly arrived 80 ms PCM frames run through `rfft` + `mel_filters`, with a 320-sample overlap tail that matches `Gemma4AudioFeatureExtractor`.
- **SSCP boundary halo (40 ms look-ahead):** the two `3 × 3` stride-2 convolutions touch one neighbouring frame on each side, so SSCP receives `[4-frame left halo | 48-frame core | 4-frame right halo]` and the 12 interior tokens are sliced out. A 480 ms block is therefore emitted once 520 ms of audio (52 mel frames) are available.
- **Stateful 12-layer Conformer (`_ConformerStreamState`):** each layer keeps only
  - `past_k`, `past_v`: `[1, 12, 8, 128]` (rolling 12-token attention context)
  - `conv_buf`: `[1, 4, 1024]` (rolling 4-token depthwise Conv1d state)
  - and reuses `AudioAttention._rel_pos` and `AudioEncoder._build_causal_valid_mask()`; `mx.eval()` on the new embeddings and states keeps the MLX graph bounded for arbitrarily long utterances.

[tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py) streams 80 ms PCM chunks through `StreamingAudioEncoder` and compares the result with full-utterance `encode_audio_batch`; on 22 December 2026 it reported `mean_cos = 1.000000` with a largest absolute difference of 0.00036 on E2B and 0.00050 on E4B; replaying from a checkpoint after `rewind()` differs by 0.0.

---

## 4. Direct `inputs_embeds`, PLE Invariants, Hybrid Checkpointing & Silence-Tail Skip

In [agent/session.py](agent/session.py), `AudioSession` injects each freshly encoded `[12, D]` audio block into `model.language_model` through a small incremental prefill pass. Four Gemma 4 invariants must hold for identical output and minimum latency:

1. **`embed_scale` only on text tokens:** Gemma 4 multiplies text embeddings by `language_model.model.embed_scale` (`sqrt(hidden_size)`), whereas `embed_audio` outputs are already scaled for the residual stream.
2. **Per-Layer Inputs (PLE) zero-masking on E2B/E4B:** the Edge models add per-layer token embeddings (`hidden_size_per_layer_input = 256`). As in `gemma4.py`, text tokens pass their real token IDs into `get_per_layer_inputs(...)`, audio soft tokens **must pass `0`**.
3. **Hybrid `KVCache` + `RotatingKVCache` checkpointing (`bos_mark`, `sys_mark`):** Gemma 4 interleaves sliding-window layers (`RotatingKVCache`, window 512) with full-attention layers (`KVCache`). E2B has 35 layers in a 4 : 1 pattern, and its top 20 layers reuse earlier KV caches; E4B has 42 layers in a 5 : 1 pattern with 18 KV-shared layers. `AudioSession.checkpoint()` records offsets for `KVCache` and clones `prefix_cache_snapshot()` for `RotatingKVCache`, which enables:
   - rewinding to `sys_mark` without re-prefilling the task system prompt
   - verbatim transcription from `bos_mark` (`transcribe_embeds`) for debug logs, bypassing the task prompt
   - a 1-token abort plus rewind when the user interrupts (barge-in)
   - `probe_mid_sentence()`: speculative decoding while `<|audio>` is still open, without touching the live stream
4. **Silence-tail flush skip (`agent/stream_tracker.py`):** a native block plus right halo covers 48 + 4 = 52 mel frames (520 ms). When the VAD has seen at least 520 ms of silence at the end of an utterance, every spoken millisecond has already been encoded and prefilled during that silence, so the final `encoder.flush()` on pure silence is skipped. The same holds for a chunk that the endpoint frame itself completes: it lies entirely inside the trailing silence and is not encoded either. With both skips, post-speech TTFT is about 12 ms on E2B and 21 to 27 ms on E4B.

**Cost per chunk.** In the three live A/B runs shown in the demo video (E4B, 56 chunks), each 480 ms block took on average 46 ms to encode and 38 ms to prefill: about 84 ms of GPU time per 480 ms of speech, a real-time factor of about 0.17.

**What "post-speech" means.** All post-speech times in this repository start when the end of the utterance has been detected: after `endpoint_silence_ms` of silence (550 ms by default, 750 ms in the Live Studio, 950 ms in the A/B Studio). The clock starts when the audio frame that completes this silence arrives, so any work done while handling that frame is counted. The silence wait itself is identical for both pipelines and is not included. `tests/bench_audio_stream.py` feeds its recordings through the same tracker, silence included, and uses the same clock.

```mermaid
sequenceDiagram
    participant Mic as 16 kHz mic (80 ms)
    participant VAD as AudioStreamTracker (VAD + pre-roll)
    participant Enc as StreamingAudioEncoder (causal Conformer)
    participant LM as Gemma 4 LM (KVCache + RotatingKVCache)

    LM->>LM: Prefill BOS (bos_mark) + system prompt (sys_mark)
    Mic->>VAD: Silent frames are gated (240 ms pre-roll kept)
    Mic->>VAD: Speech onset
    VAD->>LM: Open <|turn>user\n<|audio>
    loop Every 480 ms while the user talks
        Mic->>Enc: New PCM -> incremental mel -> 12 audio tokens
        Enc->>LM: inputs_embeds [1, 12, D] + PLE(0) + mm_type 3 (about 38 ms on E4B)
        LM-->>LM: Optional probe_mid_sentence() via checkpoint()/rewind()
    end
    Mic->>VAD: End-of-speech silence (>= 520 ms)
    VAD->>LM: Skip pure-silence tail -> <audio|><turn|>\n<|turn>model\n
    LM-->>LM: First token (about 12 ms E2B / 21 to 27 ms E4B)
```

---

## 5. Measurements

All measurements: Apple M4 Pro (48 GB), `gemma-4-e2b-it-4bit` and `gemma-4-e4b-it-4bit`, produced by [tests/bench_audio_stream.py](tests/bench_audio_stream.py) on 22 December 2026 (raw data in [tests/results/bench_e2b_vs_e4b.json](tests/results/bench_e2b_vs_e4b.json)). The script feeds 16 kHz recordings in 80 ms frames through `AudioStreamTracker` with the A/B Studio settings and then runs the stream turn and the batch turn as `demo/ab_live.py` does, without the browser UI and without mid-sentence probes.

### Post-speech TTFT across speech lengths (real speech, 1.5 to 20 s)

Speech is cut from the three demo recordings in [tests/data/](tests/data/) to fixed lengths and followed by silence:

![E2B vs E4B multi-duration scaling](assets/audio_scaling.png)

Streaming TTFT stays between 12.0 and 12.3 ms on E2B and between 21.1 and 27.2 ms on E4B from 1.5 s to 20 s; the small rise on E4B comes from decoding against a longer cache. Batch TTFT grows with every second of speech. On E2B the growth is close to linear, about 11 ms per second (32 ms + 0.46 ms per audio token). On E4B it is faster than linear: about 24 ms per additional second between 1.5 and 3 s, about 39 ms per second between 10 and 20 s (136.5 ms at 1.5 s, 747.6 ms at 20 s). Longer utterances and Gemma 4's 30 s limit were not measured.

### Demo recordings

| Demo (E4B) | Speech | Audio tokens stream / batch | TTFT stream vs. batch | All actions decoded |
|---|---:|---:|---:|---:|
| 1 · Multi-step | ≈ 12.3 s | 324 / 338 | 25.0 vs. 501.5 ms (20.1×) | 688 vs. 1,185 ms |
| 2 · Self-correction | ≈ 6.3 s | 180 / 188 | 22.3 vs. 303.9 ms (13.6×) | 368 vs. 649 ms |
| 3 · Follow-up | ≈ 5.8 s | 168 / 176 | 23.3 vs. 247.4 ms (10.6×) | 336 vs. 561 ms |

The stream prefills fewer tokens because it never encodes the trailing silence. On E4B the stream and batch action lists were identical in all three demos. On E2B (12.2 to 12.4 ms vs. 109.2 to 183.8 ms TTFT) they differed in all three: in Demo 1 only in notation (`C last2 last` vs. `C 1 2`), in Demo 2 both outputs were wrong, in Demo 3 the batch output was wrong.

### Output tokens: compact line DSL

Even with a constant TTFT, autoregressive decoding dominates the perceived latency when every whiteboard action needs many output tokens. The Studio therefore uses a compact one-line-per-action DSL (`D circle blue top-right`, `C 1 2`, `U 1 2`, about 6 tokens per action) that is rendered line by line during decoding (`extract_completed_actions`). With E4B the complete action list was ready after 464 ms on average for the stream versus 799 ms for batch (1.7×). Mid-sentence probes in the live runs take about 175 ms while the plan holds one action and grow to about 670 ms for five actions (E4B).

### Live Studio split screen (demo video)

The demo video ([assets/live_demo.mp4](assets/live_demo.mp4)) shows the three commands recorded live in the A/B Studio on E4B. Two differences to the replay above:

- Under the live load (browser UI, microphone thread, mid-sentence probes) both sides were slower: Demo 2 took 32.7 vs. 546.0 ms, Demo 3 37.4 vs. 416.5 ms.
- The live number for Demo 1 (29.6 vs. 731.3 ms) is not valid. The endpoint frame completed one more 480 ms chunk of pure silence, which was encoded and prefilled before the clock started (visible as "324 / 336 tok" in the video). Since 22 December 2026 such a chunk is skipped and the clock starts when the endpoint frame arrives ([agent/tests/test_stream_tracker.py](agent/tests/test_stream_tracker.py)).

In the A/B Studio both pipelines receive the identical PCM but run one after the other on the same GPU, each timed from its own start. The right panel therefore finishes later on screen than its own numbers suggest.

---

## 6. Integration into `VisionHarness.app` (Audio + Vision)

`AudioSession`, `StreamingAudioEncoder` and `AudioStreamTracker` have no UI coupling:

- **Standalone:** run and benchmark from the terminal via `agent/live_agent.py`, or inspect live turns and audio snippets via `tests/visual_audio_demo.py`.
- **macOS app:** `agent/harness_worker.py` speaks the JSON-line stdin/stdout + Unix domain socket protocol (`/tmp/audio-harness.sock`) of the sister project's harness worker. On the Swift side an `AVAudioEngine` tap with `setVoiceProcessingEnabled(true)` (hardware echo cancellation) would push 16 kHz float32 PCM over that socket.
- **Audio + vision in one cache (not implemented yet):** Gemma 4 E2B/E4B carry both a `vision_tower` and an `audio_tower`, so one `AudioSession` could in principle interleave vision delta crops (`mm_token_type_ids = 1`) with live audio blocks (`mm_token_type_ids = 3`) in a single persistent KV cache.

---

## 7. Related Work and Positioning

**Motivation: OpenAI Skydive.** On 14 December 2026 OpenAI introduced Skydive, a real-time voice and computer-use mode in the ChatGPT desktop app ([announcement](https://openai.com/index/meet-skydive/)). Two of its design choices are the ideas behind this repository and its sister project: the desktop is sent to the model as a live video feed instead of one screenshot per step, and the user's voice enters the model as a stream of audio tokens. According to OpenAI, Skydive often starts the first step of a task while the user is still describing it, and its response time (seeing new information and clicking) is 17× faster on the Default tier and 26× faster on the Fastest tier than existing ChatGPT computer use with the same model (GPT-6.1 Terra). OpenAI publishes no millisecond figures and does not describe how the audio is encoded. `mlx-delta-cua` and `mlx-delta-audio` explore the same two ideas with open, unmodified models on a laptop. The numbers are not comparable: Skydive reports computer-use reaction time, this repository reports TTFT after end-of-speech detection.

**Streamable speech encoders.** Chunked attention with bounded right context is the standard way to make Conformer and Transformer ASR encoders streamable, for example Emformer (Shi et al., 2020, [arXiv:2010.10759](https://arxiv.org/abs/2010.10759)) and the dynamic chunk attention of U2/WeNet (Zhang et al., 2020, [arXiv:2012.05481](https://arxiv.org/abs/2012.05481)). Google's Universal Speech Model uses chunk-wise attention as well (Zhang et al., 2023, [arXiv:2303.01037](https://arxiv.org/abs/2303.01037)). For Gemma 3n, Google describes its USM-based audio encoder as a streaming encoder and announced that follow-up implementations would enable low-latency streaming applications ([Gemma 3n developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/), June 2025). Gemma 4 E2B/E4B keep the same attention configuration (chunk 12, left context 13, right context 0) with a smaller 305M encoder at 25 tokens per second (Gemma Team, Gemma 4 Technical Report, 2026, [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)); the official inference path still processes complete clips of up to 30 s. The encoder was designed to be streamable; this repository makes use of that, it did not discover it.

Bidirectional encoders such as Whisper's need workarounds instead. Whisper-Streaming (Macháček et al., 2023, [arXiv:2307.14743](https://arxiv.org/abs/2307.14743)) re-runs Whisper on a growing buffer and only commits text once consecutive hypotheses agree (LocalAgreement), at about 3.3 s latency.

**Speech LLMs that consume audio while the user speaks.** The closest prior work is Freeze-Omni (Wang et al., 2024, [arXiv:2411.00774](https://arxiv.org/abs/2411.00774)): a trained chunk-wise streaming encoder feeds a frozen Qwen2-7B chunk by chunk, keeps separate encoder and LLM caches, and predicts after every chunk whether to keep listening or to answer. GLM-4-Voice ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)) uses a block-causal 12.5 Hz tokenizer so that input speech can be encoded while it streams in. Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) restricts its audio encoder's attention to 2 s blocks to support chunked prefill, and Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)) keeps chunked prefilling with 1 to 8 s windows. Moshi (Défossez et al., 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)) models user and system audio as two parallel 12.5 Hz streams in a model trained for full-duplex dialogue. LLaMA-Omni ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)) encodes the complete user instruction before decoding, and Mini-Omni ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)) streams its output but does not describe incremental input encoding. More recent work moves reasoning or KV preparation into the user's turn: SHANKS ([arXiv:2510.06917](https://arxiv.org/abs/2510.06917)) lets a fine-tuned Qwen2.5-Omni reason in 4 s chunks while the user speaks (re-encoding the speech so far for each chunk), PredGen ([arXiv:2506.15556](https://arxiv.org/abs/2506.15556)) drafts responses speculatively in a cascaded system, and OmniCast ([arXiv:2606.22983](https://arxiv.org/abs/2606.22983)) preloads KV state during user speech on the serving side. Commercially, GPT-4o is audio-native end to end ([system card, arXiv:2410.21276](https://arxiv.org/abs/2410.21276)), and OpenAI's Realtime API ends a user turn through server-side VAD after a configurable silence or through a semantic end-of-turn detector.

**What is new here, and what is not.** Incremental encoding and chunked prefill of user audio are established techniques. We found no earlier open implementation that applies them, without any training, to the off-the-shelf Gemma 3n or Gemma 4 checkpoints. The contribution of this repository is therefore practical: a small, open MLX harness that runs Gemma 4's audio encoder statefully, prefills every 480 ms block into the live KV cache, matched the batch output in every E4B test, and keeps TTFT after end-of-speech detection nearly constant in utterance length on a laptop. The endpoint wait itself is unchanged and is now the largest part of the perceived delay; a semantic end-of-turn signal, as in Freeze-Omni or OpenAI's semantic VAD, is the natural next step.

---

## 8. Limitations

- All numbers come from one machine (Apple M4 Pro, 48 GB), 4-bit MLX weights and single runs. The speech comes from three utterances by one speaker; the results show the mechanism, not a statistical result.
- The headline numbers come from a headless replay. Under the live load of the Studio (browser UI, microphone, mid-sentence probes) both pipelines were slower; see Section 5.
- Stream and batch outputs matched on E4B only. On E2B they differed in all three demos.
- The batch baseline is Gemma 4's own processor path in `mlx-vlm` (encode the whole clip, then prefill). It is not a Whisper + LLM cascade, which would add a separate transcription step.
- The task is a small whiteboard command language in German and English. Accuracy on open-ended speech tasks was not evaluated.
- Streaming beyond Gemma 4's 30 s audio limit per turn was not evaluated.
