# mlx-delta-audio

**Pure harness engineering: streaming live audio tokens directly into an unmodified, off-the-shelf Gemma 4 model on Apple Silicon (MLX).**

| Audio Token Rate | Native Causal Chunk | TTFT after End of Speech (E4B) | Lookahead (`context_right`) | Stack |
| :---: | :---: | :---: | :---: | :---: |
| **25 Hz** *(40 ms / token)* | **480 ms** *(12 tokens)* | **21–27 ms** *(6–28× faster than batch)* | **0 tokens** *(causal Conformer)* | Python · MLX · `sounddevice` |

---

## Demo

Three German voice commands on `gemma-4-e4b-it-4bit`, recorded live in the A/B Studio. **Audio-Token Stream** (left) prefills every 480 ms audio chunk into the KV cache while the user speaks and previews shapes mid-sentence. **Classic Batch** (right) waits for the end of speech and then encodes and prefills the whole recording. Both receive the identical audio:

https://github.com/user-attachments/assets/10ea1ef0-3d9f-45a3-b741-398d32706132

*(Video file: [assets/live_demo.mp4](assets/live_demo.mp4).)*

The same three recordings ([tests/data/](tests/data/)) replayed through the A/B pipeline with [tests/bench_audio_stream.py](tests/bench_audio_stream.py), raw data in [tests/results/bench_e2b_vs_e4b.json](tests/results/bench_e2b_vs_e4b.json):

| Demo | Spoken command (German) | Speech | Audio tokens stream / batch | TTFT stream vs. batch | All actions decoded | First preview (live run) |
|---|---|---:|---:|---:|---:|---:|
| 1 · Multi-step | „Male oben links einen roten Kreis, dann oben rechts einen blauen Kreis, verbinde …" (6 actions) | ≈ 12.3 s | 324 / 338 | 25.0 vs. 501.5 ms (**20.1×**) | 688 vs. 1,185 ms | 10.3 s before end of speech |
| 2 · Self-correction | „Zeichne oben links einen blauen Kreis. Nein, doch lieber einen roten Kreis, …" | ≈ 6.3 s | 180 / 188 | 22.3 vs. 303.9 ms (**13.6×**) | 368 vs. 649 ms | 3.8 s before |
| 3 · Follow-up | „Ändere den roten Kreis auf grün, löse die Verbindung auf und zeichne in die Mitte ein gelbes Quadrat mit Label fertig." | ≈ 5.8 s | 168 / 176 | 23.3 vs. 247.4 ms (**10.6×**) | 336 vs. 561 ms | 3.9 s before |

On E4B both pipelines produced the identical action list in all three replays and in the live recording, matching the spoken command. The first previews are speculative: in Demo 2 the first preview was the blue circle the speaker then took back.

> [!IMPORTANT]
> **How to read these numbers.**
> - All post-speech times start when the audio frame arrives in which the end of speech is detected, i.e. after 950 ms of silence. This wait is the same for both pipelines and is not included.
> - Both pipelines run one after the other on the same GPU, each timed from its own start.
> - The replay runs without the browser UI and without mid-sentence probes. In the live recording (video) both sides were slower under that load: 32.7 vs. 546.0 ms for Demo 2 and 37.4 vs. 416.5 ms for Demo 3.
> - The live number for Demo 1 (29.6 vs. 731.3 ms) is not valid: one 480 ms chunk of trailing silence was processed before the clock started. This was fixed on 22 December 2026 (that chunk is now skipped, and the clock starts at the endpoint frame); the replay above uses the fixed code.
>
> Details: [ARCHITECTURE.md, Section 4](ARCHITECTURE.md#4-direct-inputs_embeds-ple-invariants-hybrid-checkpointing--silence-tail-skip).

---

## Abstract

Typical local voice agents treat speech like an offline recording: wait for the end of speech, transcribe or encode the whole clip, then prefill it into a language model. All of that compute starts only after the user has stopped talking.

**`mlx-delta-audio`** applies the harness idea of its sister project `mlx-delta-cua` (which streams only the changed screen tiles into a vision encoder) to **unmodified Gemma 4 Edge models** (`gemma-4-e2b-it` / `gemma-4-e4b-it`, 4-bit MLX weights) on Apple Silicon:

1. **Causal 25 Hz audio tokens (`agent/audio_tokens.py`):** Gemma 4's 12-layer USM Conformer encoder has `attention_context_right = 0` and causal depthwise convolutions (`kernel = 5`). Carrying a small per-layer KV buffer (12 tokens) and conv buffer (4 tokens) lets us encode every incoming **480 ms** microphone chunk (12 audio soft tokens) incrementally; the result matches full batch encoding (`mean_cos = 1.000000`, largest absolute difference 0.00036 on E2B and 0.00050 on E4B, [tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py)).
2. **Direct `inputs_embeds` KV-cache prefill (`agent/session.py`):** every encoded chunk is injected into `language_model` via `inputs_embeds` (respecting Gemma 4's `embed_scale`, zero-masked Per-Layer Inputs for audio tokens and `mm_token_type_ids = 3`) **while the user is still speaking**. On E4B this costs about 84 ms of GPU time per 480 ms of speech.
3. **Hybrid `KVCache` + `RotatingKVCache` checkpointing and mid-sentence probing (`agent/session.py`, `agent/stream_tracker.py`):** snapshots of the full-attention and sliding-window caches enable system-prompt reuse, verbatim debug transcription, 1-token barge-in aborts, skipping the trailing silence once the VAD has seen ≥ 520 ms of it, and speculative `probe_mid_sentence()` previews without touching the open audio stream.

> **Technical walkthrough:** USM mel extraction, SSCP subsampling, stateful causal Conformer, Gemma 4 PLE and `RotatingKVCache` invariants, measurements, related work and limitations → **[ARCHITECTURE.md](ARCHITECTURE.md)**

---

## Benchmarks (Apple M4 Pro · 48 GB · Gemma 4, 4-bit)

### 1. Post-speech TTFT across speech lengths (`E2B` & `E4B`)

Real speech, cut from the three demo recordings to fixed lengths and followed by silence, fed through the same tracker path as the A/B Studio ([tests/bench_audio_stream.py](tests/bench_audio_stream.py)). Because every 480 ms chunk is prefilled during speech, TTFT after the end of speech stays nearly flat: about 12 ms on E2B and 21 to 27 ms on E4B. Classic Batch grows with every second of speech: on E2B by about 11 ms per second, on E4B by about 24 ms per second for short utterances and about 39 ms per second between 10 and 20 s.

![E2B vs E4B scaling](assets/audio_scaling.png)

| Speech | Audio tokens (batch)¹ | E2B stream vs. batch TTFT | E4B stream vs. batch TTFT |
|---:|---:|---:|---:|
| **1.5 s** | 62 | 12.0 vs. 62.2 ms (**5.2×**) | 21.2 vs. 136.5 ms (**6.4×**) |
| **3 s** | 100 | 12.0 vs. 79.5 ms (**6.6×**) | 21.3 vs. 172.3 ms (**8.1×**) |
| **6 s** | 174 | 12.2 vs. 109.2 ms (**9.0×**) | 21.1 vs. 245.8 ms (**11.6×**) |
| **10 s** | 272 | 12.3 vs. 156.1 ms (**12.7×**) | 27.2 vs. 359.5 ms (**13.2×**) |
| **20 s** | 524 | 12.2 vs. 272.9 ms (**22.3×**) | 26.9 vs. 747.6 ms (**27.8×**) |

¹ Including pre-roll and the trailing silence up to the end-of-speech detection.

### 2. Breakdown of one live utterance (Demo 3, live recording)

Batch spends its post-speech time on encoding and prefilling the whole recording; the stream only closes the turn and decodes. This is the live A/B Studio run with the browser UI, so both sides are slower than in the replay. Raw data in [tests/results/visual_ab_latest.json](tests/results/visual_ab_latest.json):

![Demo 3 A/B breakdown](assets/audio_benchmark_results.png)

### 3. Output tokens: compact line DSL

Whiteboard actions are emitted in a compact one-line DSL (`D circle blue top-right`, `C 1 2`, `U 1 2`, about 6 tokens per action) and rendered line by line during decoding. After the end of speech the stream only has to decode, so on E4B the complete action list is ready 1.7× sooner on average (464 vs. 799 ms over the three replays).

---

## Related Work

This project was prompted by OpenAI's [Skydive](https://openai.com/index/meet-skydive/) (14 December 2026), which sends the desktop to the model as a live video feed and the user's voice as a stream of audio tokens. The two sister projects `mlx-delta-cua` (vision) and `mlx-delta-audio` (audio) explore these ideas with open, unmodified models on a laptop; Skydive's speed-ups measure computer-use reaction time and are not comparable to the numbers here.

Incremental encoding and chunked prefill of user speech are not new: Freeze-Omni ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)), GLM-4-Voice ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)) and Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) use them in trained systems, and Google describes the USM-based audio encoder of Gemma 3n as a streaming encoder. What this repository adds is a training-free, open MLX implementation on off-the-shelf Gemma 4 checkpoints; on E4B its output matched batch processing in every test. Full discussion with sources: [ARCHITECTURE.md, Section 7](ARCHITECTURE.md#7-related-work-and-positioning).

---

## Studio Views (Live Multi-Turn Canvas & Structured Debug Log)

Every live turn and A/B test is recorded into `logs/sessions/<timestamp>/` (`events.jsonl`, utterance WAVs, per-chunk 480 ms snippets and a verbatim `bos_mark` transcript) and can be inspected in the browser with inline audio playback. `logs/` is git-ignored.

| Live Multi-Turn Studio | Structured Session Debug Log |
| :---: | :---: |
| ![Live Studio](assets/screenshot_live_studio.png) | ![Debug Log](assets/screenshot_debug_log.png) |

---

## Quickstart (Terminal)

### 1. Environment (dedicated `env/`)

```bash
./setup_env.sh
```

### 2. Interactive Live Studio & split-screen A/B benchmark

Defaults to `mlx-community/gemma-4-e4b-it-4bit` (best German/English multi-step and self-correction results in our tests); pass `--model mlx-community/gemma-4-e2b-it-4bit` on 16 GB Macs:

```bash
# Live Studio + A/B Benchmark + Debug Log at http://127.0.0.1:8765
env/bin/python tests/visual_audio_demo.py

# Lighter E2B model for 16 GB Macs
env/bin/python tests/visual_audio_demo.py --model mlx-community/gemma-4-e2b-it-4bit

# Replay your own 16 kHz mono WAV in the A/B view
env/bin/python tests/visual_audio_demo.py --file path/to/recording.wav --play
```

### 3. Live microphone terminal streaming (`stream` vs. `batch`)

```bash
env/bin/python agent/live_agent.py --mode stream --model mlx-community/gemma-4-e4b-it-4bit
env/bin/python agent/live_agent.py --mode batch  --model mlx-community/gemma-4-e4b-it-4bit
```

### 4. Tests, benchmarks & charts

```bash
# CPU unit tests (board state, normalizers, DSL/JSON parser, session logger; tracker endpoint handling)
env/bin/python tests/test_demo_board.py
env/bin/python agent/tests/test_stream_tracker.py

# GPU numerical equivalence (chunked streaming vs. full batch, plus rewind check)
env/bin/python tests/test_streaming_equivalence.py --model mlx-community/gemma-4-e2b-it-4bit

# Stream vs. batch on the three demo recordings and on 1.5 to 20 s of real speech (run once per model)
env/bin/python tests/bench_audio_stream.py --model mlx-community/gemma-4-e4b-it-4bit --out tests/results/bench_e2b_vs_e4b.json

# Regenerate the scaling chart from the saved results
env/bin/python tests/plot_results.py tests/results/bench_e2b_vs_e4b.json assets/audio_scaling.png
```

---

## Compatible Models (Checked Before Download)

[agent/model_compat.py](agent/model_compat.py) reads `config.json` (about 4 KB) first and blocks models without an audio tower (such as Gemma 4 26B/31B or Qwen3.5) before any weights are downloaded.

| Model | Est. RAM | Status | Notes |
|---|---:|:---:|---|
| `mlx-community/gemma-4-e4b-it-4bit` | ~4.6 GB | **Recommended** | Studio default; stream and batch output identical in all tests; up to 27.8× TTFT speed-up (20 s of speech) |
| `mlx-community/gemma-4-e2b-it-4bit` | ~2.9 GB | Supported | Fastest stream (about 12 ms TTFT), fits 16 GB Macs; stream and batch output differed in all three demos; in Demo 2 both were wrong |
| `mlx-community/gemma-4-e4b-it-OptiQ-4bit` | ~4.8 GB | Supported | Mixed-precision quantization; not benchmarked here |
| `mlx-community/gemma-4-e4b-it-8bit` | ~8.2 GB | Supported | 8-bit weights for 24 GB+ Macs; not benchmarked here |
| `gemma-4-26b` / `31b` / `Qwen3.5` | n/a | Blocked | No `audio_config` / `audio_tower` |

---

## Repository Structure

| Layer | Path | Description |
|---|---|---|
| **Docs** | [ARCHITECTURE.md](ARCHITECTURE.md) | Companion article: causal 25 Hz Conformer, incremental KV-cache prefill, PLE invariants, measurements, related work, limitations |
| **Audio Core (`agent/`)** | [agent/audio_tokens.py](agent/audio_tokens.py) | Incremental USM mel extractor, stateful 12-layer causal Conformer encoder (`StreamingAudioEncoder`), acoustic VAD |
| | [agent/session.py](agent/session.py) | Persistent Gemma 4 MLX `AudioSession` (`inputs_embeds`, PLE zero-masking, `checkpoint()`/`rewind()`, `probe_mid_sentence()`, `transcribe_embeds()`) |
| | [agent/stream_tracker.py](agent/stream_tracker.py) | Real-time VAD state machine, 240 ms pre-roll ring buffer, trailing-silence skip (≥ 520 ms), `force_endpoint()`, barge-in |
| | [agent/tests/test_stream_tracker.py](agent/tests/test_stream_tracker.py) | CPU regression tests for end-of-speech handling and timing |
| | [agent/model_compat.py](agent/model_compat.py) | Pre-download `config.json` and unified-memory validator |
| | [agent/live_agent.py](agent/live_agent.py) | Terminal CLI for live microphone streaming and WAV replay |
| | [agent/harness_worker.py](agent/harness_worker.py) | JSON-line worker for a future macOS `VisionHarness.app` integration |
| **Studio Consumer (`demo/`)** | [demo/prompts.py](demo/prompts.py) | Compact line-DSL prompt plus German/English colour, shape and position normalizers |
| | [demo/board.py](demo/board.py) | `BoardState`, incremental line/JSON extractor and reference resolver (`#id`, colour, shape, position) |
| | [demo/inference.py](demo/inference.py) | Thin wrappers over `AudioSession` (`decode_actions_streaming`, `probe_mid_sentence_actions`, `transcribe_audio_embeds`) |
| | [demo/ab_live.py](demo/ab_live.py) / [demo/ab_replay.py](demo/ab_replay.py) | Live-microphone A/B runner on `AudioStreamTracker`, and a WAV replay view for the Studio |
| | [demo/controller.py](demo/controller.py) / [demo/server.py](demo/server.py) | Single-GPU-thread controller and stdlib HTTP/SSE server (`/api/logs`, `/api/snapshot`, `/clips/*`) |
| | [demo/session_logger.py](demo/session_logger.py) | Structured `events.jsonl` plus WAV utterance and per-chunk recorder |
| | [demo/static/](demo/static/) | Light-mode UI (`index.html`, `styles.css`, `renderer.js`, `app.js`) |
| **Tests & Benchmarks (`tests/`)** | [tests/visual_audio_demo.py](tests/visual_audio_demo.py) | CLI entry point for the Studio and A/B benchmark |
| | [tests/bench_audio_stream.py](tests/bench_audio_stream.py) | Headless stream vs. batch benchmark through the A/B tracker path (demo recordings and 1.5 to 20 s of real speech) |
| | [tests/data/](tests/data/) | The three demo recordings (16 kHz mono WAV) |
| | [tests/test_demo_board.py](tests/test_demo_board.py) | CPU unit tests for board state, DSL/JSON parsing, normalizers and logger |
| | [tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py) | CPU + GPU numerical equivalence of streaming and batch encoding |
| | [tests/plot_results.py](tests/plot_results.py) | Chart generator for the figures in `assets/` |
