# mlx-delta-audio

**Pure harness engineering: streaming live audio tokens directly into an unmodified, off-the-shelf Gemma 4 model on Apple Silicon (MLX).**

| Audio Token Rate | Native Causal Chunk | Post-Speech TTFT (E4B) | Lookahead (`context_right`) | Stack |
| :---: | :---: | :---: | :---: | :---: |
| **25 Hz** *(40 ms / token)* | **480 ms** *(12 tokens)* | **~22–24 ms O(1)** *(up to 32× vs. Batch)* | **0 tokens** *(strictly causal Conformer)* | Python · MLX · `sounddevice` |

> [!NOTE]
> **Clean Core / Consumer Split:** The entire audio-streaming engine lives strictly inside [`agent/`](agent/) (`StreamingAudioEncoder`, `AudioSession`, `AudioStreamTracker`) with zero UI coupling. The interactive Voice Studio & A/B Benchmark inside [`demo/`](demo/) is a pure consumer of the `agent/` API — ready to plug straight into `VisionHarness.app` later.

---

## Live A/B Studio (Real Gemma 4 E4B Capture)

Speak any multi-step German or English command (including mid-sentence self-corrections like *"Male oben links einen blauen Kreis, nein einen roten Kreis..."*). **Audio-Token Stream** (left) prefills every 480 ms audio chunk live while you speak, previews shapes mid-sentence (**`-3.6 s` before speech even ends**), and starts final decoding in **~22–66 ms** — while **Classic Batch** (right) waits until silence and encodes/prefills the full clip from scratch:

![Live A/B Voice Benchmark Studio](assets/screenshot_ab_benchmark.png)

---

## Abstract

Traditional local voice agents run a slow **STT → LLM → TTS cascade** (wait for 500–800 ms of silence, transcribe the full clip with Whisper, ship text into an LLM, synthesize speech) — adding `1.5–4.0 s` of dead air while discarding prosody and mid-sentence intent.

**`mlx-delta-audio`** applies the exact same low-level harness principle as `mlx-delta-cua` (`Forschen/Vision`) directly to **unmodified Gemma 4 Edge models** (`gemma-4-e2b-it` / `gemma-4-e4b-it`) on Apple Silicon:

1. **Strictly Causal 25 Hz Audio Tokens (`agent/audio_tokens.py`):** Gemma 4's 12-layer USM Conformer encoder has **`attention_context_right = 0`** and causal depthwise convolutions (`kernel = 5`). Carrying a tiny O(1) per-layer KV buffer (12 tokens) + conv buffer (4 tokens) lets us encode every incoming **480 ms** microphone chunk (`12` audio soft tokens) incrementally with **`mean_cos = 1.000000`** vs. full batch encoding.
2. **Direct `inputs_embeds` KV-Cache Prefill (`agent/session.py`):** Every newly encoded 480 ms chunk is injected directly into `language_model` via `inputs_embeds` (respecting Gemma 4's `embed_scale`, Per-Layer Inputs `PLE` zero-masking for audio soft tokens, and `mm_token_type_ids = 3`) **while the user is still speaking**.
3. **Hybrid `KVCache` + `RotatingKVCache` Checkpointing & Mid-Sentence Probing (`agent/session.py`, `agent/stream_tracker.py`):** Snapshotting Gemma 4's full-attention and sliding-window (`max_size = 512`) caches gives 0 ms `sys_mark` reuse, `bos_mark` verbatim debug transcription, 1-token Barge-In aborts, silence-tail skipping when VAD silence ≥ 520 ms, and speculative `probe_mid_sentence()` live previews without mutating the open audio stream.

> **Deep Technical Walkthrough:** USM Mel extraction, SSCP 4× subsampling, stateful O(1) causal Conformer math, Gemma 4 PLE & `RotatingKVCache` invariants, and `VisionHarness` integration → **[ARCHITECTURE.md](ARCHITECTURE.md)**

---

## Benchmarks (Apple M4 Pro · 48 GB · Unmodified Gemma 4)

### 1. O(1) Post-Speech TTFT Scaling & 60 s Forecast (`E2B` & `E4B`)

Because Delta Audio Streaming prefills each 480 ms chunk live during speech, post-speech TTFT stays **flat O(1)** (~13 ms on E2B, ~23 ms on E4B) regardless of utterance length, while Classic Batch grows super-linearly with audio token count (`25 Hz`):

![Audio Tokens Scaling & Forecast](assets/audio_tokens_forecast.png)

| Utterance | Audio Tokens | E2B Stream vs. Batch TTFT | E4B Stream vs. Batch TTFT |
|---:|---:|---:|---:|
| **1.5 s** | 38 | 13.4 ms vs. 57.6 ms (**4.3×**) | 22.1 ms vs. 108.6 ms (**4.9×**) |
| **3.0 s** | 75 | 13.3 ms vs. 82.0 ms (**6.2×**) | 24.2 ms vs. 178.1 ms (**7.4×**) |
| **6.0 s** | 150 | 13.5 ms vs. 110.3 ms (**8.2×**) | 23.2 ms vs. 260.6 ms (**11.3×**) |
| **10.0 s** | 250 | 13.3 ms vs. 161.5 ms (**12.1×**) | 24.4 ms vs. 400.1 ms (**16.4×**) |
| **20.0 s** | 500 | 13.6 ms vs. 330.6 ms (**24.4×**) | 22.7 ms vs. 715.9 ms (**31.5×**) |

### 2. Real Recorded German Multi-Step Commands (`Verbose JSON` → `Compact Line-DSL`)

Switching the whiteboard output from verbose JSON (`~22 tokens/action`) to a compact line-oriented command DSL (`D circle blue top-right`, `C 1 2`, `U 1 2` — **~5 tokens/action**, rendered live line-by-line during decode) cut end-to-end post-speech reaction time by **1.4×–2.9×** while unlocking **100 % accuracy** on German self-corrections with `gemma-4-e4b-it-4bit`:

![Verbose JSON vs Compact DSL Latency](assets/dsl_vs_json_latency.png)

![Single-Utterance 12.4s A/B Breakdown](assets/audio_benchmark_results.png)

---

## Studio Views (Live Multi-Turn Canvas & Structured Debug Log)

Every live turn and A/B test is automatically recorded into `logs/sessions/<timestamp>/` (`events.jsonl` + full utterance WAVs + per-chunk 480 ms audio snippets + verbatim `bos_mark` transcript) and inspectable directly in the browser with inline audio playback:

| Live Multi-Turn Studio | Structured Session Debug Log |
| :---: | :---: |
| ![Live Studio](assets/screenshot_live_studio.png) | ![Debug Log](assets/screenshot_debug_log.png) |

---

## Quickstart (Terminal)

### 1. Environment (Dedicated `env/`)

```bash
./setup_env.sh
```

### 2. Interactive Live Studio & Split-Screen A/B Benchmark

Defaults to `mlx-community/gemma-4-e4b-it-4bit` (best German/English multi-step & self-correction accuracy; pass `--model mlx-community/gemma-4-e2b-it-4bit` on 16 GB Macs):

```bash
# Open interactive Live Studio + A/B Benchmark + Debug Log at http://127.0.0.1:8765
env/bin/python tests/visual_audio_demo.py

# Use the lighter E2B model on 16 GB Macs
env/bin/python tests/visual_audio_demo.py --model mlx-community/gemma-4-e2b-it-4bit

# Replay a saved WAV deterministically in A/B mode
env/bin/python tests/visual_audio_demo.py --file logs/demo_voice.wav --play
```

### 3. Live Microphone Terminal Streaming (`stream` vs. `batch`)

```bash
env/bin/python agent/live_agent.py --mode stream --model mlx-community/gemma-4-e4b-it-4bit
env/bin/python agent/live_agent.py --mode batch  --model mlx-community/gemma-4-e4b-it-4bit
```

### 4. Tests & Charts

```bash
# Pure-CPU unit tests (board state, normalizers, DSL/JSON parser, session logger)
env/bin/python tests/test_demo_board.py

# Full GPU numerical equivalence (causal chunk streaming vs. full batch + rewind check)
env/bin/python tests/test_streaming_equivalence.py --model mlx-community/gemma-4-e2b-it-4bit

# Regenerate 300 DPI charts from saved JSON benchmarks
env/bin/python tests/plot_results.py tests/results/bench_e2b_vs_e4b.json assets/audio_scaling.png
```

---

## Compatible Models (Checked Before Download)

[agent/model_compat.py](agent/model_compat.py) inspects `config.json` (~4 KB) upfront and blocks audio-less variants (such as Gemma 4 26B/31B or Qwen3.5) before downloading weights.

| Model | Est. RAM | Status | Notes |
|---|---:|:---:|---|
| `mlx-community/gemma-4-e4b-it-4bit` | ~4.6 GB | **Recommended** | Default for Studio — 100 % German multi-step & self-correction accuracy, up to 31.5× TTFT speedup |
| `mlx-community/gemma-4-e2b-it-4bit` | ~2.9 GB | Supported | Fastest lightweight 25 Hz audio stream (~13 ms O(1) TTFT, ideal for 16 GB Macs) |
| `mlx-community/gemma-4-e4b-it-OptiQ-4bit` | ~4.8 GB | Supported | PLE-safe mixed-precision quantization |
| `mlx-community/gemma-4-e4b-it-8bit` | ~8.2 GB | Supported | Highest acoustic fidelity on 24 GB+ Macs |
| `gemma-4-26b` / `31b` / `Qwen3.5` | — | Blocked | No `audio_config` / `audio_tower` |

---

## Repository Structure

| Layer | Path | Description |
|---|---|---|
| **Docs** | [ARCHITECTURE.md](ARCHITECTURE.md) | Deep-dive into Gemma 4's causal 25 Hz Conformer, incremental KV-cache prefill, PLE invariants, and `VisionHarness` integration |
| **Audio Core (`agent/`)** | [agent/audio_tokens.py](agent/audio_tokens.py) | Incremental USM Mel extractor, O(1) stateful 12-layer causal Conformer encoder (`StreamingAudioEncoder`), and `<0.2 ms` acoustic VAD |
| | [agent/session.py](agent/session.py) | Persistent Gemma 4 MLX `AudioSession` (`inputs_embeds`, PLE zero-masking, `checkpoint()`/`rewind()`, `probe_mid_sentence()`, `transcribe_embeds()`) |
| | [agent/stream_tracker.py](agent/stream_tracker.py) | Real-time VAD state machine, 240 ms pre-roll ringbuffer, silence-tail flush skip (≥520 ms), `force_endpoint()`, and Barge-In |
| | [agent/model_compat.py](agent/model_compat.py) | Pre-download `config.json` & Apple Silicon Unified Memory validator |
| | [agent/live_agent.py](agent/live_agent.py) | Terminal CLI for live mic streaming & WAV replay |
| | [agent/harness_worker.py](agent/harness_worker.py) | JSON-line worker ready for future integration into macOS `VisionHarness.app` |
| **Studio Consumer (`demo/`)** | [demo/prompts.py](demo/prompts.py) | Compact line-DSL prompt + German/English color/shape/position normalizers |
| | [demo/board.py](demo/board.py) | Single-source-of-truth `BoardState`, incremental line/JSON extractor & smart reference resolver (`#id`, color, shape, position) |
| | [demo/inference.py](demo/inference.py) | Thin consumer wrappers over `AudioSession` (`decode_actions_streaming`, `probe_mid_sentence_actions`, `transcribe_audio_embeds`) |
| | [demo/ab_live.py](demo/ab_live.py) / [demo/ab_replay.py](demo/ab_replay.py) | Live-mic and deterministic WAV A/B benchmark runners consuming `AudioStreamTracker` |
| | [demo/controller.py](demo/controller.py) / [demo/server.py](demo/server.py) | Single-GPU-thread controller & pure-stdlib HTTP/SSE server (`/api/logs`, `/api/snapshot`, `/clips/*`) |
| | [demo/session_logger.py](demo/session_logger.py) | Structured `events.jsonl` + WAV utterance & per-chunk audio snippet recorder |
| | [demo/static/](demo/static/) | Split minimalist light-mode UI (`index.html`, `styles.css`, `renderer.js`, `app.js`) |
| **Tests & Plots (`tests/`)** | [tests/visual_audio_demo.py](tests/visual_audio_demo.py) | Thin CLI entrypoint for the Studio & A/B benchmark |
| | [tests/test_demo_board.py](tests/test_demo_board.py) | Pure-CPU unit tests for board state, DSL/JSON parsing, normalizers, and logger |
| | [tests/test_streaming_equivalence.py](tests/test_streaming_equivalence.py) | CPU + GPU numerical equivalence (`mean_cos = 1.000000`, `rewind_diff = 0.0`) |
| | [tests/plot_results.py](tests/plot_results.py) | 300 DPI editorial chart generator (`audio_tokens_forecast.png`, `audio_scaling.png`, `dsl_vs_json_latency.png`, `audio_benchmark_results.png`) |
