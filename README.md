# mlx-delta-audio

**Pure harness engineering: streaming live audio tokens directly into an unmodified, off-the-shelf Gemma 4 model on Apple Silicon (MLX).**

| Audio Token Rate | Native Causal Chunk | Model Changes | Lookahead (`context_right`) | Stack |
| :---: | :---: | :---: | :---: | :---: |
| **25 Hz** *(40 ms / token)* | **480 ms** *(12 tokens)* | **None (stock Gemma 4)** | **0 tokens** *(strictly causal Conformer)* | Python · MLX · `sounddevice` |

> [!NOTE]
> **Terminal-First Research Core:** Designed as the clean audio counterpart to `mlx-delta-cua` (`Forschen/Vision`) so the `AudioSession` + `StreamingAudioEncoder` + `AudioStreamTracker` modules can be benchmarked standalone from the terminal today and plugged straight into the existing macOS `VisionHarness.app` later.

---

## Abstract

Traditional local voice assistants run a slow **STT → LLM → TTS cascade** (wait for 500–800 ms of silence, transcribe the full clip with Whisper, ship text into an LLM, synthesize speech) — adding `1.5–4.0 s` of latency while discarding tone, hesitation, and mid-sentence interrupts.

**`mlx-delta-audio`** applies the exact same low-level harness principle as `mlx-delta-cua` directly to **unmodified Gemma 4 Edge models** (`gemma-4-e2b-it` / `gemma-4-e4b-it`) on Apple Silicon:

1. **Strictly Causal 25 Hz Audio Tokens (`agent/audio_tokens.py`):** Gemma 4's 12-layer USM Conformer encoder has **`attention_context_right = 0`** and causal depthwise convolutions (`kernel = 5`). Carrying a tiny O(1) per-layer KV buffer (12 tokens) + conv buffer (4 tokens) lets us encode every incoming **480 ms** microphone chunk (`12` audio soft tokens) incrementally — zero full-utterance re-encoding.
2. **Direct `inputs_embeds` KV-Cache Prefill (`agent/session.py`):** Every newly encoded 480 ms audio chunk is injected directly into `language_model` via `inputs_embeds` (respecting Gemma 4's `embed_scale`, Per-Layer Inputs `PLE` zero-masking for audio soft tokens, and `mm_token_type_ids = 3`) **while the user is still speaking**. When the speaker finishes, almost the entire utterance is already warm inside the KV cache.
3. **Hybrid `KVCache` + `RotatingKVCache` Checkpointing & Barge-In (`agent/stream_tracker.py`):** Snapshotting Gemma 4's full-attention and sliding-window (`max_size = 512`) caches gives 0 ms `sys_mark` reuse, instant 1-token Barge-In aborts, and speculative `probe_mid_sentence()` peeking without mutating the live stream.

> **Deep Technical Walkthrough:** USM Mel extraction, SSCP 4× subsampling, stateful O(1) causal Conformer math, Gemma 4 PLE & `RotatingKVCache` invariants, and integration notes → **[ARCHITECTURE.md](ARCHITECTURE.md)**

---

## Quickstart (Terminal)

### 1. Environment (Dedicated `env/`)

```bash
./setup_env.sh
```

### 2. Visual Split-Screen A/B Demo (Record Once → Race Live for Video!)

Speak any German or English visual command (e.g. *"Zeichne einen blauen Kreis in die Mitte mit Label Start"* or *"Stell einen Timer auf 3 Minuten für Kaffee"*). The demo opens a 60 fps Split-Screen HTML5 Canvas at `http://127.0.0.1:8765`, races **Audio-Token Stream** (left) against **Classic Batch** (right) on the **exact same audio recording**, and generates a 300 DPI chart at `assets/audio_benchmark_results.png`:

```bash
# Record your voice live and immediately watch the side-by-side A/B race
env/bin/python tests/visual_audio_demo.py --record --play --model mlx-community/gemma-4-e2b-it-4bit

# Replay the saved recording identically for clean demo video takes
env/bin/python tests/visual_audio_demo.py --file logs/demo_voice.wav --play
```

### 3. Live Microphone Terminal Streaming (`stream` vs. `batch`)

```bash
# Default: incremental 480 ms audio-token streaming directly into Gemma 4's KV cache
env/bin/python agent/live_agent.py --mode stream --model mlx-community/gemma-4-e2b-it-4bit

# Classic baseline: wait until silence, encode + prefill full utterance from scratch
env/bin/python agent/live_agent.py --mode batch --model mlx-community/gemma-4-e2b-it-4bit
```

### 4. Multi-Duration Scaling Benchmark & Equivalence Tests

```bash
# Multi-duration A/B TTFT benchmark (1.5s, 3.0s, 6.0s, 10.0s) + 300 DPI chart
env/bin/python tests/bench_audio_stream.py --model mlx-community/gemma-4-e2b-it-4bit --out tests/results/bench_durations.json
env/bin/python tests/plot_results.py tests/results/bench_durations.json assets/audio_scaling.png

# Fast CPU-only compatibility & VAD tests (no weights needed)
env/bin/python tests/test_streaming_equivalence.py

# Full GPU numerical equivalence (causal chunk streaming vs. full batch + rewind check)
env/bin/python tests/test_streaming_equivalence.py --model mlx-community/gemma-4-e2b-it-4bit
```

---

## Compatible Models (Checked Before Download)

[agent/model_compat.py](agent/model_compat.py) inspects `config.json` (~4 KB) upfront and blocks audio-less variants (such as Gemma 4 26B/31B or Qwen3.5) before downloading weights.

| Model | Est. RAM | Status | Notes |
|---|---:|:---:|---|
| `mlx-community/gemma-4-e2b-it-4bit` | ~2.9 GB | Supported | Fastest local 25 Hz audio stream |
| `mlx-community/gemma-4-e4b-it-4bit` | ~4.6 GB | Supported | Stronger German/English audio understanding |
| `mlx-community/gemma-4-e4b-it-OptiQ-4bit` | ~4.8 GB | Supported | PLE-safe mixed-precision quantization |
| `mlx-community/gemma-4-e4b-it-8bit` | ~8.2 GB | Supported | Highest acoustic fidelity on 24 GB+ Macs |
| `gemma-4-26b` / `31b` / `Qwen3.5` | — | Blocked | No `audio_config` / `audio_tower` |

---

## Repository Structure

| Path | Description |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Deep-dive into Gemma 4's causal 25 Hz Conformer, incremental KV-cache prefill, PLE invariants, and `VisionHarness` integration path |
| [agent/audio_tokens.py](agent/audio_tokens.py) | Incremental USM Mel extractor, O(1) stateful 12-layer causal Conformer encoder (`StreamingAudioEncoder`), and `<0.2 ms` acoustic VAD gate |
| [agent/session.py](agent/session.py) | Persistent Gemma 4 MLX `AudioSession` (`inputs_embeds`, `embed_scale`, PLE zero-masking, `KVCache` + `RotatingKVCache` `checkpoint()`/`rewind()`, 1-token Barge-In decode) |
| [agent/stream_tracker.py](agent/stream_tracker.py) | Real-time VAD state machine, 240 ms pre-roll ringbuffer, silence gating, endpoint flush, and Barge-In detection |
| [agent/model_compat.py](agent/model_compat.py) | Pre-download `config.json` & Apple Silicon Unified Memory validator |
| [agent/live_agent.py](agent/live_agent.py) | Terminal CLI for live mic streaming, WAV replay, and `stream` vs. `batch` comparison |
| [agent/harness_worker.py](agent/harness_worker.py) | JSON-line worker ready for future integration into macOS `VisionHarness.app` |
| [tests/](tests/) | Split-screen visual A/B benchmark (`visual_audio_demo.py`), multi-duration scaling benchmark (`bench_audio_stream.py`), equivalence tests, and 300 DPI chart generator (`plot_results.py`) |
