# mlx-delta-audio

**Pure harness engineering: streaming live audio tokens directly into an unmodified, off-the-shelf Gemma 4 model on Apple Silicon (MLX).**

| Audio Token Rate | Native Causal Chunk | TTFT after End of Speech (E4B) | Lookahead (`context_right`) | Stack |
| :---: | :---: | :---: | :---: | :---: |
| **25 Hz** *(40 ms / token)* | **480 ms** *(12 tokens)* | **22–24 ms** offline · **30–37 ms** live *(11–32× faster than batch)* | **0 tokens** *(causal Conformer)* | Python · MLX · `sounddevice` |

> [!NOTE]
> **Clean core / consumer split:** the audio streaming engine lives entirely in [`agent/`](agent/) (`StreamingAudioEncoder`, `AudioSession`, `AudioStreamTracker`) with no UI coupling. The Voice Studio and A/B benchmark in [`demo/`](demo/) only consume the `agent/` API.

---

## Demo

<!-- To embed the video: edit this file on github.com and drag assets/live_demo.mp4 onto the next line. GitHub replaces it with a user-attachments link that plays inline. -->

**[▶ Watch the 82 s demo (assets/live_demo.mp4)](assets/live_demo.mp4)**

Three German voice commands on `gemma-4-e4b-it-4bit`, recorded live in the A/B Studio. **Audio-Token Stream** (left) prefills every 480 ms audio chunk into the KV cache while the user speaks and previews shapes mid-sentence. **Classic Batch** (right) waits for the end of speech and then encodes and prefills the whole clip. Both receive the identical audio.

| Demo | Spoken command (German) | Audio tokens | TTFT stream vs. batch | All actions decoded | First canvas action (stream) |
|---|---|---:|---:|---:|---:|
| 1 · Multi-step | „Male oben links einen roten Kreis, dann oben rechts einen blauen Kreis, verbinde …" (6 actions) | 336 | 29.6 vs. 731.3 ms (**24.7×**) | 1,001 vs. 1,712 ms | 11.4 s before end of speech |
| 2 · Self-correction | „Zeichne oben links einen blauen Kreis. Nein, doch lieber einen roten Kreis, …" | 180 | 32.7 vs. 546.0 ms (**16.7×**) | 506 vs. 1,022 ms | 4.8 s before |
| 3 · Follow-up | „Ändere den roten Kreis auf grün, löse die Verbindung auf und zeichne in die Mitte ein gelbes Quadrat mit Label fertig." | 168 | 37.4 vs. 416.5 ms (**11.1×**) | 458 vs. 871 ms | 4.8 s before |

In all three runs both pipelines produced the identical action list, and it matched the spoken command.

> [!IMPORTANT]
> **How to read these numbers.** All post-speech times start when the end of the utterance has been *detected*, i.e. after 950 ms of silence in the A/B Studio. This wait is the same for both pipelines and is not included. Both pipelines run one after the other on the same GPU and are each timed from their own start. The offline benchmark below has no silence wait. Details: [ARCHITECTURE.md, Section 4](ARCHITECTURE.md#4-direct-inputs_embeds-ple-invariants-hybrid-checkpointing--silence-tail-skip).

---

## Abstract

Typical local voice agents treat speech like an offline recording: wait for the end of speech, transcribe or encode the whole clip, then prefill it into a language model. All of that compute starts only after the user has stopped talking.

**`mlx-delta-audio`** applies the harness idea of its sister project `mlx-delta-cua` (which streams only the changed screen tiles into a vision encoder) to **unmodified Gemma 4 Edge models** (`gemma-4-e2b-it` / `gemma-4-e4b-it`) on Apple Silicon:

1. **Causal 25 Hz audio tokens (`agent/audio_tokens.py`):** Gemma 4's 12-layer USM Conformer encoder has `attention_context_right = 0` and causal depthwise convolutions (`kernel = 5`). Carrying a small per-layer KV buffer (12 tokens) and conv buffer (4 tokens) lets us encode every incoming **480 ms** microphone chunk (12 audio soft tokens) incrementally; the result matches full batch encoding (`mean_cos = 1.000000` in [tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py)).
2. **Direct `inputs_embeds` KV-cache prefill (`agent/session.py`):** every encoded chunk is injected into `language_model` via `inputs_embeds` (respecting Gemma 4's `embed_scale`, zero-masked Per-Layer Inputs for audio tokens and `mm_token_type_ids = 3`) **while the user is still speaking**. On E4B this costs about 84 ms of GPU time per 480 ms of speech.
3. **Hybrid `KVCache` + `RotatingKVCache` checkpointing and mid-sentence probing (`agent/session.py`, `agent/stream_tracker.py`):** snapshots of the full-attention and sliding-window caches enable system-prompt reuse, verbatim debug transcription, 1-token barge-in aborts, skipping the silence tail once the VAD has seen ≥ 520 ms of silence, and speculative `probe_mid_sentence()` previews without touching the open audio stream.

> **Technical walkthrough:** USM mel extraction, SSCP subsampling, stateful causal Conformer, Gemma 4 PLE and `RotatingKVCache` invariants, measurements, related work and limitations → **[ARCHITECTURE.md](ARCHITECTURE.md)**

---

## Benchmarks (Apple M4 Pro · 48 GB · Unmodified Gemma 4, 4-bit)

### 1. Constant post-speech TTFT across utterance lengths (`E2B` & `E4B`)

Because every 480 ms chunk is prefilled during speech, TTFT after the end of speech stays flat (about 13 ms on E2B, 23 ms on E4B) regardless of utterance length. Classic Batch grows linearly with the number of audio tokens (E4B: about 52 ms + 1.3 ms per token, i.e. about +32 ms per second of speech). Measured on synthetic audio with [tests/bench_audio_stream.py](tests/bench_audio_stream.py); raw data in [tests/results/bench_e2b_vs_e4b.json](tests/results/bench_e2b_vs_e4b.json):

![E2B vs E4B scaling](assets/audio_scaling.png)

| Utterance | Audio tokens¹ | E2B stream vs. batch TTFT | E4B stream vs. batch TTFT |
|---:|---:|---:|---:|
| **1.5 s** | 52 | 13.4 vs. 57.6 ms (**4.3×**) | 22.1 vs. 108.6 ms (**4.9×**) |
| **3.0 s** | 89 | 13.3 vs. 82.0 ms (**6.2×**) | 24.2 vs. 178.1 ms (**7.4×**) |
| **6.0 s** | 164 | 13.5 vs. 110.3 ms (**8.2×**) | 23.2 vs. 260.6 ms (**11.3×**) |
| **10.0 s** | 264 | 13.3 vs. 161.5 ms (**12.1×**) | 24.4 vs. 400.1 ms (**16.4×**) |
| **20.0 s** | 514 | 13.6 vs. 330.6 ms (**24.4×**) | 22.7 vs. 715.9 ms (**31.5×**) |

¹ As counted by the Gemma 4 processor for the batch path.

### 2. Breakdown of one live utterance (Demo 3, 7.0 s)

Batch spends its post-speech time on encoding and prefilling the whole clip; the stream only prefills the last tail and then decodes. Raw data in [tests/results/visual_ab_latest.json](tests/results/visual_ab_latest.json):

![Demo 3 A/B breakdown](assets/audio_benchmark_results.png)

### 3. Output tokens: compact line DSL

Whiteboard actions are emitted in a compact one-line DSL (`D circle blue top-right`, `C 1 2`, `U 1 2`, about 5 tokens per action) and rendered line by line during decoding. On three recorded German turns (E4B) the full post-speech reaction took 674 / 281 / 382 ms for streaming versus 1,140 / 527 / 665 ms for batch. The light bars show an earlier verbose JSON prompt; that raw data is not included in the repository.

![Verbose JSON vs compact DSL latency](assets/dsl_vs_json_latency.png)

---

## Related Work

This project was prompted by OpenAI's [Skydive](https://openai.com/index/meet-skydive/) (14 December 2026), which sends the desktop to the model as a live video feed and the user's voice as a stream of audio tokens. The two sister projects `mlx-delta-cua` (vision) and `mlx-delta-audio` (audio) explore these ideas with open, unmodified models on a laptop; Skydive's speed-ups measure computer-use reaction time and are not comparable to the numbers here.

Incremental encoding and chunked prefill of user speech are not new: Freeze-Omni ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)), GLM-4-Voice ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)) and Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) use them in trained systems, and Google describes the USM-based audio encoder of Gemma 3n as a streaming encoder. What this repository adds is a training-free, open MLX implementation on off-the-shelf Gemma 4 checkpoints whose output is identical to batch processing. Full discussion with sources: [ARCHITECTURE.md, Section 7](ARCHITECTURE.md#7-related-work-and-positioning).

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

# Replay your own 16 kHz mono WAV deterministically in A/B mode
env/bin/python tests/visual_audio_demo.py --file path/to/recording.wav --play
```

### 3. Live microphone terminal streaming (`stream` vs. `batch`)

```bash
env/bin/python agent/live_agent.py --mode stream --model mlx-community/gemma-4-e4b-it-4bit
env/bin/python agent/live_agent.py --mode batch  --model mlx-community/gemma-4-e4b-it-4bit
```

### 4. Tests, benchmarks & charts

```bash
# CPU unit tests (board state, normalizers, DSL/JSON parser, session logger)
env/bin/python tests/test_demo_board.py

# GPU numerical equivalence (chunked streaming vs. full batch, plus rewind check)
env/bin/python tests/test_streaming_equivalence.py --model mlx-community/gemma-4-e2b-it-4bit

# Offline stream vs. batch benchmark on synthetic audio
env/bin/python tests/bench_audio_stream.py --model mlx-community/gemma-4-e4b-it-4bit --durations 1.5,3,6,10,20

# Regenerate charts from saved JSON results
env/bin/python tests/plot_results.py tests/results/bench_e2b_vs_e4b.json assets/audio_scaling.png
```

---

## Compatible Models (Checked Before Download)

[agent/model_compat.py](agent/model_compat.py) reads `config.json` (about 4 KB) first and blocks models without an audio tower (such as Gemma 4 26B/31B or Qwen3.5) before any weights are downloaded.

| Model | Est. RAM | Status | Notes |
|---|---:|:---:|---|
| `mlx-community/gemma-4-e4b-it-4bit` | ~4.6 GB | **Recommended** | Studio default; all measurements above; up to 31.5× TTFT speed-up (20 s offline) |
| `mlx-community/gemma-4-e2b-it-4bit` | ~2.9 GB | Supported | Fastest stream (about 13 ms TTFT), fits 16 GB Macs |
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
| | [agent/stream_tracker.py](agent/stream_tracker.py) | Real-time VAD state machine, 240 ms pre-roll ring buffer, silence-tail flush skip (≥ 520 ms), `force_endpoint()`, barge-in |
| | [agent/model_compat.py](agent/model_compat.py) | Pre-download `config.json` and unified-memory validator |
| | [agent/live_agent.py](agent/live_agent.py) | Terminal CLI for live microphone streaming and WAV replay |
| | [agent/harness_worker.py](agent/harness_worker.py) | JSON-line worker for a future macOS `VisionHarness.app` integration |
| **Studio Consumer (`demo/`)** | [demo/prompts.py](demo/prompts.py) | Compact line-DSL prompt plus German/English colour, shape and position normalizers |
| | [demo/board.py](demo/board.py) | `BoardState`, incremental line/JSON extractor and reference resolver (`#id`, colour, shape, position) |
| | [demo/inference.py](demo/inference.py) | Thin wrappers over `AudioSession` (`decode_actions_streaming`, `probe_mid_sentence_actions`, `transcribe_audio_embeds`) |
| | [demo/ab_live.py](demo/ab_live.py) / [demo/ab_replay.py](demo/ab_replay.py) | Live-microphone and deterministic WAV A/B runners on top of `AudioStreamTracker` |
| | [demo/controller.py](demo/controller.py) / [demo/server.py](demo/server.py) | Single-GPU-thread controller and stdlib HTTP/SSE server (`/api/logs`, `/api/snapshot`, `/clips/*`) |
| | [demo/session_logger.py](demo/session_logger.py) | Structured `events.jsonl` plus WAV utterance and per-chunk recorder |
| | [demo/static/](demo/static/) | Light-mode UI (`index.html`, `styles.css`, `renderer.js`, `app.js`) |
| **Tests & Benchmarks (`tests/`)** | [tests/visual_audio_demo.py](tests/visual_audio_demo.py) | CLI entry point for the Studio and A/B benchmark |
| | [tests/bench_audio_stream.py](tests/bench_audio_stream.py) | Offline stream vs. batch TTFT benchmark on synthetic audio |
| | [tests/test_demo_board.py](tests/test_demo_board.py) | CPU unit tests for board state, DSL/JSON parsing, normalizers and logger |
| | [tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py) | CPU + GPU numerical equivalence of streaming and batch encoding |
| | [tests/plot_results.py](tests/plot_results.py) | Chart generator for the figures in `assets/` |
