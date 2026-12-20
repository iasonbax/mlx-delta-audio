"""Minimalist White Voice Studio & A/B Audio Benchmark for Gemma 4 (MLX).

Two modes inside one clean, light-mode interface at http://127.0.0.1:8765:
  1. Live Mode (`--live` or default): Continuous live microphone streaming into
     Gemma 4's KV cache with real-time visual canvas actions, Barge-In, and
     hybrid text+voice turns inside the same persistent session.
  2. A/B Benchmark Mode (`--ab` / `--record` / `--file`): Runs the exact same
     spoken audio through Audio-Token Stream (left) vs. Classic Batch (right),
     shows exact post-speech latency side-by-side, and renders a 300 DPI chart.

Usage:
    # Open interactive Live + A/B studio in your browser:
    env/bin/python tests/visual_audio_demo.py --model mlx-community/gemma-4-e2b-it-4bit

    # Record a spoken command from terminal & immediately run A/B race:
    env/bin/python tests/visual_audio_demo.py --record --play

    # Deterministically replay a saved WAV in A/B mode:
    env/bin/python tests/visual_audio_demo.py --file logs/demo_voice.wav --play
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, encode_audio_batch
from live_agent import read_wav_16k_mono
from model_compat import DEFAULT_MODEL
from session import AudioSession, load_gemma4_audio
from stream_tracker import AudioStreamTracker, TrackerConfig

VISUAL_SYSTEM_PROMPT = """You are a real-time voice-controlled visual canvas assistant receiving live audio tokens.
Listen to the user's spoken instruction (German or English) and immediately emit ONE compact JSON object — no markdown, no extra text.

Supported JSON actions:
- Draw a shape:   {"action":"draw","shape":"circle|square|triangle|star","color":"#2563eb","x":50,"y":50,"size":70,"label":"short label"}
- Change theme:   {"action":"theme","color":"#f8fafc","label":"Theme name"}
- Start timer:    {"action":"timer","seconds":120,"label":"Timer label"}
- Pin a note:     {"action":"note","text":"short note text"}
- Clear canvas:   {"action":"clear","label":"Cleared"}
- General answer: {"action":"reply","text":"concise reply in the user's language"}

Rules:
- Output ONLY one valid single-line JSON object starting with `{` and ending with `}`.
- Coordinates x and y are percentages 15..85.
- Match the user's language for `label` and `text`."""


def parse_visual_command(raw_text: str) -> dict[str, Any]:
    """Parses the first balanced JSON object from Gemma 4 output cleanly."""
    cleaned = raw_text.strip()
    start = cleaned.find("{")
    if start != -1:
        decoder = json.JSONDecoder()
        try:
            obj, _ = decoder.raw_decode(cleaned[start:])
            if isinstance(obj, dict) and "action" in obj:
                return obj
        except json.JSONDecodeError:
            pass
    return {"action": "reply", "text": cleaned or "(keine Ausgabe)"}


def save_wav_16k_mono(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    int16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())


def trim_silence(wav: np.ndarray, margin_s: float = 0.12) -> np.ndarray:
    active = np.where(np.abs(wav) > 0.008)[0]
    if active.size == 0:
        return wav
    margin = int(margin_s * SAMPLE_RATE)
    return wav[max(0, int(active[0]) - margin) : min(wav.size, int(active[-1]) + margin)]


def record_utterance_from_mic(out_path: Path) -> np.ndarray:
    """Interactive terminal recorder (Enter to start, Enter to stop)."""
    import sounddevice as sd

    print("\n" + "-" * 64)
    print("Sprachaufnahme (16 kHz Mono)")
    print('  z. B. "Zeichne einen blauen Kreis in die Mitte mit Label Start"')
    print('  oder  "Stell einen Timer auf 2 Minuten für Kaffee"')
    print("-" * 64)
    input("Enter zum Starten der Aufnahme … ")

    frames: list[np.ndarray] = []
    stop_flag = threading.Event()

    def _cb(indata, frame_count, time_info, status):
        del frame_count, time_info, status
        if not stop_flag.is_set():
            frames.append(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280, callback=_cb
    ):
        input("Aufnahme läuft — sprich jetzt, dann Enter zum Stoppen … ")
        stop_flag.set()

    if not frames:
        raise RuntimeError("Keine Audio-Samples aufgenommen.")
    wav = trim_silence(np.concatenate(frames, axis=0).astype(np.float32))
    save_wav_16k_mono(out_path, wav)
    print(f"Gespeichert: {out_path} ({wav.size / SAMPLE_RATE:.2f} s)\n")
    return wav


# ─────────────────────────────────────────────────────────────────────────────
# Minimalist White Studio UI (Live Voice + A/B Benchmark, Pure Stdlib HTTP/SSE)
# ─────────────────────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>mlx-delta-audio</title>
<style>
  :root {
    --bg: #ffffff;
    --surface: #f8f9fa;
    --track: #eef0f3;
    --border: #e5e7eb;
    --border-strong: #d1d5db;
    --ink: #111827;
    --muted: #6b7280;
    --subtle: #9ca3af;
    --stream: #0f766e;
    --batch: #9a6700;
    --rec: #b91c1c;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    padding: 20px 28px;
    gap: 18px;
    -webkit-font-smoothing: antialiased;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
    gap: 16px;
  }
  .brand { display: flex; align-items: baseline; gap: 12px; }
  .brand h1 { font-size: 17px; font-weight: 600; letter-spacing: -0.02em; }
  .brand .meta { font-size: 12px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  .tabs {
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
  }
  .tab {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 13px;
    font-weight: 500;
    padding: 6px 14px;
    border-radius: 6px;
    cursor: pointer;
  }
  .tab.active {
    background: var(--bg);
    color: var(--ink);
    box-shadow: 0 1px 2px rgba(0,0,0,0.06);
  }
  .status-pill {
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
    padding: 5px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
  }

  button.btn {
    border: 1px solid var(--border-strong);
    background: var(--bg);
    color: var(--ink);
    font-size: 13px;
    font-weight: 500;
    padding: 7px 14px;
    border-radius: 8px;
    cursor: pointer;
    transition: background 0.12s ease;
  }
  button.btn:hover { background: var(--surface); }
  button.btn.primary {
    background: var(--ink);
    color: #ffffff;
    border-color: var(--ink);
  }
  button.btn.primary:hover { background: #1f2937; }
  button.btn.recording {
    background: var(--rec);
    color: #ffffff;
    border-color: var(--rec);
  }
  button.btn:disabled { opacity: 0.45; cursor: not-allowed; }

  .view { display: none; flex: 1; flex-direction: column; gap: 16px; }
  .view.active { display: flex; }

  /* ── LIVE MODE ── */
  .live-layout {
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 18px;
    flex: 1;
    min-height: 540px;
  }
  .card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .toolbar-left { display: flex; align-items: center; gap: 8px; }
  .stage-box {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    position: relative;
    overflow: hidden;
    min-height: 360px;
  }
  canvas.stage { width: 100%; height: 100%; display: block; }
  .stage-tag {
    position: absolute;
    top: 10px;
    left: 12px;
    font-size: 11px;
    font-family: ui-monospace, monospace;
    color: var(--muted);
    background: rgba(255,255,255,0.92);
    border: 1px solid var(--border);
    padding: 3px 8px;
    border-radius: 5px;
  }
  .text-form { display: flex; gap: 8px; }
  .text-form input {
    flex: 1;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    color: var(--ink);
    background: var(--bg);
    outline: none;
  }
  .text-form input:focus { border-color: var(--ink); }

  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--subtle); font-weight: 600; }
  .wave-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  canvas.wave { width: 100%; height: 48px; display: block; }
  .kv-row { display: flex; align-items: center; gap: 10px; }
  .kv-track { flex: 1; height: 6px; background: var(--track); border-radius: 999px; overflow: hidden; }
  .kv-fill { height: 100%; width: 0%; transition: width 0.12s linear; border-radius: 999px; }
  .kv-fill.stream { background: var(--stream); }
  .kv-fill.batch  { background: var(--batch); }
  .kv-num { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); min-width: 118px; text-align: right; }

  .turn-log {
    flex: 1;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 360px;
  }
  .turn-item {
    border: 1px solid var(--border);
    background: var(--surface);
    border-radius: 8px;
    padding: 10px;
    font-size: 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .turn-item .turn-meta {
    font-family: ui-monospace, monospace;
    font-size: 11px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }
  .turn-item .turn-body {
    font-family: ui-monospace, monospace;
    color: var(--ink);
    word-break: break-word;
  }

  /* ── A/B MODE ── */
  .ab-controls {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 14px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    gap: 12px;
  }
  .ab-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    flex: 1;
    min-height: 490px;
  }
  .pane-head { display: flex; justify-content: space-between; align-items: baseline; }
  .pane-title { font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .tag-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .tag-dot.stream { background: var(--stream); }
  .tag-dot.batch  { background: var(--batch); }
  .stopwatch {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 26px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
  }
  .stopwatch.stream { color: var(--stream); }
  .stopwatch.batch  { color: var(--batch); }
  .card.active-pane { border-color: var(--ink); }
  .raw-out {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: var(--ink);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    min-height: 40px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .metric-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .metric-val { font-family: ui-monospace, monospace; font-size: 15px; font-weight: 600; margin-top: 2px; }

  footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
  }
  .speedup { font-family: ui-monospace, monospace; font-size: 14px; font-weight: 700; color: var(--stream); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>mlx-delta-audio</h1>
    <span class="meta" id="model-tag">Gemma 4 · 25 Hz Causal Audio Tokens</span>
  </div>
  <div class="tabs">
    <button class="tab active" id="tab-live" onclick="switchTab('live')">Live Studio</button>
    <button class="tab" id="tab-ab" onclick="switchTab('ab')">A/B Benchmark</button>
  </div>
  <div class="status-pill" id="global-status">Bereit</div>
</header>

<!-- ── VIEW 1: LIVE INTERACTIVE VOICE STUDIO ── -->
<main class="view active" id="view-live">
  <div class="live-layout">
    <section class="card">
      <div class="toolbar">
        <div class="toolbar-left">
          <button class="btn primary" id="btn-live-toggle" onclick="toggleLive()">Mikrofon starten</button>
          <button class="btn" onclick="clearLiveCanvas()">Canvas leeren</button>
          <button class="btn" onclick="resetSession()">Session zurücksetzen</button>
        </div>
        <span class="meta" style="font-size:12px;color:var(--muted)" id="live-kv-label">KV Cache: 0 tok</span>
      </div>
      <div class="stage-box">
        <div class="stage-tag" id="pill-live">Bereit — starte das Mikrofon und sprich los</div>
        <canvas class="stage" id="stage-live" width="840" height="460"></canvas>
      </div>
      <form class="text-form" onsubmit="sendText(event)">
        <input id="live-text-input" type="text" placeholder="Oder Text-Befehl in dieselbe Live-Session eingeben …"/>
        <button class="btn" type="submit">Senden</button>
      </form>
    </section>

    <aside class="card">
      <div class="label">Live Audio Stream (480 ms Chunks)</div>
      <div class="wave-box">
        <canvas class="wave" id="wave-live" width="300" height="48"></canvas>
        <div class="kv-row">
          <div class="kv-track"><div class="kv-fill stream" id="kv-live"></div></div>
          <span class="kv-num" id="kv-meta-live">0 audio tok</span>
        </div>
      </div>
      <div class="metrics" style="grid-template-columns: 1fr 1fr;">
        <div class="metric-box"><div class="label">Letzte TTFT</div><div class="metric-val" id="m-live-ttft">—</div></div>
        <div class="metric-box"><div class="label">Visual Ready</div><div class="metric-val" id="m-live-vis">—</div></div>
      </div>
      <div class="label" style="margin-top:4px">Verlauf</div>
      <div class="turn-log" id="live-log"></div>
    </aside>
  </div>
</main>

<!-- ── VIEW 2: A/B BENCHMARK (STREAM VS BATCH) ── -->
<main class="view" id="view-ab">
  <div class="ab-controls">
    <div style="display:flex;align-items:center;gap:8px;">
      <button class="btn primary" id="btn-ab-rec" onclick="toggleAbRecord()">Aufnehmen &amp; A/B starten</button>
      <button class="btn" id="btn-ab-replay" onclick="triggerAbReplay()">Letzte Aufnahme wiederholen</button>
      <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:5px;margin-left:6px;">
        <input type="checkbox" id="chk-play" checked/> Ton abspielen
      </label>
    </div>
    <span class="speedup" id="speedup-banner">—</span>
  </div>

  <div class="ab-grid">
    <section class="card" id="pane-stream">
      <div class="pane-head">
        <div class="pane-title"><span class="tag-dot stream"></span>Audio-Token Stream <span style="font-weight:400;font-size:12px;color:var(--muted)">480 ms live KV prefill</span></div>
        <div style="text-align:right">
          <div class="label">Wartezeit nach Sprache</div>
          <div class="stopwatch stream" id="sw-stream">0 ms</div>
        </div>
      </div>
      <div class="wave-box">
        <canvas class="wave" id="wave-stream" width="560" height="48"></canvas>
        <div class="kv-row">
          <span class="label">KV</span>
          <div class="kv-track"><div class="kv-fill stream" id="kv-stream"></div></div>
          <span class="kv-num" id="kv-meta-stream">0 audio tok</span>
        </div>
      </div>
      <div class="stage-box" style="min-height:270px">
        <div class="stage-tag" id="pill-stream">Bereit</div>
        <canvas class="stage" id="stage-stream" width="560" height="290"></canvas>
      </div>
      <div class="raw-out" id="out-stream">—</div>
      <div class="metrics">
        <div class="metric-box"><div class="label">TTFT nach Sprache</div><div class="metric-val" id="m-ttft-stream">—</div></div>
        <div class="metric-box"><div class="label">Visual Ready</div><div class="metric-val" id="m-vis-stream">—</div></div>
        <div class="metric-box"><div class="label">Live im KV-Cache</div><div class="metric-val" id="m-bg-stream">—</div></div>
      </div>
    </section>

    <section class="card" id="pane-batch">
      <div class="pane-head">
        <div class="pane-title"><span class="tag-dot batch"></span>Classic Batch <span style="font-weight:400;font-size:12px;color:var(--muted)">Wait-for-Silence</span></div>
        <div style="text-align:right">
          <div class="label">Wartezeit nach Sprache</div>
          <div class="stopwatch batch" id="sw-batch">0 ms</div>
        </div>
      </div>
      <div class="wave-box">
        <canvas class="wave" id="wave-batch" width="560" height="48"></canvas>
        <div class="kv-row">
          <span class="label">KV</span>
          <div class="kv-track"><div class="kv-fill batch" id="kv-batch"></div></div>
          <span class="kv-num" id="kv-meta-batch">0 audio tok</span>
        </div>
      </div>
      <div class="stage-box" style="min-height:270px">
        <div class="stage-tag" id="pill-batch">Bereit</div>
        <canvas class="stage" id="stage-batch" width="560" height="290"></canvas>
      </div>
      <div class="raw-out" id="out-batch">—</div>
      <div class="metrics">
        <div class="metric-box"><div class="label">TTFT nach Sprache</div><div class="metric-val" id="m-ttft-batch">—</div></div>
        <div class="metric-box"><div class="label">Visual Ready</div><div class="metric-val" id="m-vis-batch">—</div></div>
        <div class="metric-box"><div class="label">Encode + Prefill</div><div class="metric-val" id="m-bg-batch">—</div></div>
      </div>
    </section>
  </div>
</main>

<footer>
  <span>Lokale Apple Silicon MLX-Inferenz · Unmodifiziertes Gemma 4 · 16 kHz Mono Audio Tokens</span>
  <span id="footer-right">http://127.0.0.1</span>
</footer>

<script>
const panes = {
  live:   { rms: [], tokens: 0, expected: 120, items: [], bg: '#f8f9fa', swStart: null, swFrozen: null, text: '' },
  stream: { rms: [], tokens: 0, expected: 100, items: [], bg: '#f8f9fa', swStart: null, swFrozen: null, text: '' },
  batch:  { rms: [], tokens: 0, expected: 100, items: [], bg: '#f8f9fa', swStart: null, swFrozen: null, text: '' },
};
let liveActive = false;
let abRecording = false;

function switchTab(name) {
  document.getElementById('tab-live').classList.toggle('active', name === 'live');
  document.getElementById('tab-ab').classList.toggle('active', name === 'ab');
  document.getElementById('view-live').classList.toggle('active', name === 'live');
  document.getElementById('view-ab').classList.toggle('active', name === 'ab');
  drawStage(name === 'live' ? 'live' : 'stream');
  if (name === 'ab') drawStage('batch');
}

async function api(path, body = {}) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return res.json();
}

async function toggleLive() {
  if (!liveActive) {
    await api('/api/live/start');
  } else {
    await api('/api/live/stop');
  }
}
function clearLiveCanvas() {
  panes.live.items = [];
  panes.live.bg = '#f8f9fa';
  drawStage('live');
}
async function resetSession() {
  await api('/api/live/reset');
  clearLiveCanvas();
  document.getElementById('live-log').innerHTML = '';
}
async function sendText(e) {
  e.preventDefault();
  const inp = document.getElementById('live-text-input');
  const txt = inp.value.trim();
  if (!txt) return;
  inp.value = '';
  await api('/api/live/text', { text: txt });
}
async function toggleAbRecord() {
  const play = document.getElementById('chk-play').checked;
  if (!abRecording) {
    await api('/api/ab/record_start');
  } else {
    await api('/api/ab/record_stop', { play });
  }
}
async function triggerAbReplay() {
  const play = document.getElementById('chk-play').checked;
  await api('/api/ab/replay', { play });
}

function drawWave(mode) {
  const c = document.getElementById('wave-' + mode);
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const slice = panes[mode].rms.slice(-72);
  const barW = w / 72;
  const color = mode === 'batch' ? '#9a6700' : '#0f766e';
  for (let i = 0; i < slice.length; i++) {
    const v = Math.min(1, slice[i] * 7.5);
    const bh = Math.max(2, v * (h - 8));
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.25 + 0.75 * v;
    ctx.fillRect(i * barW + 1, (h - bh) / 2, Math.max(2, barW - 2), bh);
  }
  ctx.globalAlpha = 1;
}

function applyCommand(mode, cmd) {
  if (!cmd) return;
  if (cmd.action === 'clear') {
    panes[mode].items = [];
    panes[mode].bg = '#f8f9fa';
  } else if (cmd.action === 'theme') {
    panes[mode].bg = cmd.color || '#f1f5f9';
    panes[mode].items.push({ action: 'note', text: cmd.label || 'Theme aktualisiert' });
  } else if (cmd.action === 'timer') {
    panes[mode].items.push({ ...cmd, startedAt: Date.now() });
  } else {
    panes[mode].items.push(cmd);
  }
  drawStage(mode);
}

function drawStage(mode) {
  const c = document.getElementById('stage-' + mode);
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.fillStyle = panes[mode].bg;
  ctx.fillRect(0, 0, w, h);

  // Subtle architectural dot grid
  ctx.fillStyle = '#d1d5db';
  for (let x = 24; x < w; x += 28) {
    for (let y = 24; y < h; y += 28) {
      ctx.fillRect(x, y, 1.5, 1.5);
    }
  }

  for (const cmd of panes[mode].items) {
    if (cmd.action === 'draw') {
      const cx = ((cmd.x ?? 50) / 100) * w;
      const cy = ((cmd.y ?? 50) / 100) * h;
      const sz = Math.max(28, Math.min(130, cmd.size ?? 72));
      const col = cmd.color || '#111827';
      ctx.save();
      ctx.fillStyle = col;
      ctx.beginPath();
      if (cmd.shape === 'square') {
        ctx.roundRect(cx - sz/2, cy - sz/2, sz, sz, 10);
      } else if (cmd.shape === 'triangle') {
        ctx.moveTo(cx, cy - sz * 0.58);
        ctx.lineTo(cx + sz * 0.56, cy + sz * 0.46);
        ctx.lineTo(cx - sz * 0.56, cy + sz * 0.46);
        ctx.closePath();
      } else if (cmd.shape === 'star') {
        for (let i = 0; i < 10; i++) {
          const r = i % 2 === 0 ? sz * 0.54 : sz * 0.24;
          const a = (Math.PI / 5) * i - Math.PI / 2;
          const px = cx + Math.cos(a) * r, py = cy + Math.sin(a) * r;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.closePath();
      } else {
        ctx.arc(cx, cy, sz / 2, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.restore();
      if (cmd.label) {
        ctx.fillStyle = '#111827';
        ctx.font = '600 14px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(cmd.label, cx, cy + sz * 0.65 + 14);
      }
    } else if (cmd.action === 'timer') {
      const elapsed = Math.floor((Date.now() - (cmd.startedAt || Date.now())) / 1000);
      const sec = Math.max(0, (cmd.seconds ?? 60) - elapsed);
      const mm = String(Math.floor(sec / 60)).padStart(2, '0');
      const ss = String(sec % 60).padStart(2, '0');
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#d1d5db';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.roundRect(w/2 - 110, h/2 - 54, 220, 108, 12); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#111827'; ctx.textAlign = 'center';
      ctx.font = '700 38px ui-monospace, monospace';
      ctx.fillText(`${mm}:${ss}`, w/2, h/2 + 8);
      ctx.fillStyle = '#6b7280'; ctx.font = '500 13px -apple-system, sans-serif';
      ctx.fillText(cmd.label || 'Timer', w/2, h/2 + 34);
    } else if (cmd.action === 'note' || cmd.action === 'reply') {
      const txt = cmd.text || cmd.label || '';
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#d1d5db';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.roundRect(36, h/2 - 54, w - 72, 108, 10); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#111827'; ctx.font = '500 15px -apple-system, sans-serif'; ctx.textAlign = 'center';
      const words = txt.split(' ');
      let line = '', lines = [];
      for (const word of words) {
        if ((line + ' ' + word).length > 48) { lines.push(line); line = word; }
        else line = line ? line + ' ' + word : word;
      }
      if (line) lines.push(line);
      lines.slice(0, 4).forEach((l, idx) => ctx.fillText(l, w/2, h/2 - (lines.length - 1)*10 + idx*22));
    }
  }
}

function tickUI() {
  for (const mode of ['stream', 'batch']) {
    const s = panes[mode];
    if (s.swStart !== null && s.swFrozen === null) {
      document.getElementById('sw-' + mode).textContent = Math.round(performance.now() - s.swStart) + ' ms';
    }
  }
  // Tick active timers smoothly
  if (panes.live.items.some(i => i.action === 'timer')) drawStage('live');
  if (panes.stream.items.some(i => i.action === 'timer')) drawStage('stream');
  if (panes.batch.items.some(i => i.action === 'timer')) drawStage('batch');
  requestAnimationFrame(tickUI);
}
tickUI();

const es = new EventSource('/events');
es.onmessage = (e) => {
  const ev = JSON.parse(e.data);
  if (ev.type === 'init') {
    document.getElementById('model-tag').textContent = `${ev.model} · 25 Hz Causal Audio Tokens`;
    document.getElementById('global-status').textContent = ev.status || 'Bereit';
    if (ev.default_tab) switchTab(ev.default_tab);
  } else if (ev.type === 'live_state') {
    liveActive = ev.active;
    const btn = document.getElementById('btn-live-toggle');
    btn.textContent = liveActive ? 'Mikrofon stoppen' : 'Mikrofon starten';
    btn.className = liveActive ? 'btn recording' : 'btn primary';
    document.getElementById('pill-live').textContent = liveActive ? 'Hört zu (Live Audio Tokens)' : 'Pausiert';
    document.getElementById('global-status').textContent = liveActive ? 'Live aktiv' : 'Bereit';
  } else if (ev.type === 'ab_rec_state') {
    abRecording = ev.recording;
    const btn = document.getElementById('btn-ab-rec');
    btn.textContent = abRecording ? 'Stopp & A/B starten' : 'Aufnehmen & A/B starten';
    btn.className = abRecording ? 'btn recording' : 'btn primary';
    document.getElementById('global-status').textContent = abRecording ? 'Aufnahme läuft…' : 'Verarbeite…';
  } else if (ev.type === 'run_start') {
    switchTab('ab');
    const m = ev.mode;
    panes[m].rms = []; panes[m].tokens = 0; panes[m].expected = ev.expected_tokens || 100;
    panes[m].swStart = null; panes[m].swFrozen = null; panes[m].text = '';
    if (ev.clear_stage) { panes[m].items = []; panes[m].bg = '#f8f9fa'; }
    document.getElementById('sw-' + m).textContent = '0 ms';
    document.getElementById('kv-' + m).style.width = '0%';
    document.getElementById('kv-meta-' + m).textContent = '0 audio tok';
    document.getElementById('out-' + m).textContent = '…';
    document.getElementById('pill-' + m).textContent = 'Hört zu…';
    document.getElementById('pane-stream').classList.toggle('active-pane', m === 'stream');
    document.getElementById('pane-batch').classList.toggle('active-pane', m === 'batch');
    document.getElementById('global-status').textContent = m === 'stream' ? 'A/B: Audio-Token Stream' : 'A/B: Classic Batch';
    drawWave(m); drawStage(m);
  } else if (ev.type === 'audio_frame') {
    const m = ev.mode;
    panes[m].rms.push(ev.rms);
    drawWave(m);
  } else if (ev.type === 'kv_progress') {
    const m = ev.mode;
    panes[m].tokens = ev.tokens;
    const pct = Math.min(100, (ev.tokens / Math.max(1, panes[m].expected)) * 100);
    document.getElementById('kv-' + m).style.width = pct + '%';
    document.getElementById('kv-meta-' + m).textContent = `${ev.tokens} tok (${ev.prefill_ms}ms)`;
    if (m === 'live' && ev.kv_len !== undefined) {
      document.getElementById('live-kv-label').textContent = `KV Cache: ${ev.kv_len} tok`;
      document.getElementById('pill-live').textContent = `Streamt Audio-Tokens (+${ev.tokens} tok)`;
    }
  } else if (ev.type === 'speech_end') {
    const m = ev.mode;
    if (m === 'live') {
      document.getElementById('pill-live').textContent = 'Generiert…';
    } else {
      panes[m].swStart = performance.now();
      document.getElementById('pill-' + m).textContent = m === 'stream' ? 'Tail Flush + Decode' : 'Encode + Full Prefill…';
    }
  } else if (ev.type === 'token') {
    const m = ev.mode;
    if (m === 'stream' || m === 'batch') {
      panes[m].text += ev.text;
      document.getElementById('out-' + m).textContent = panes[m].text;
      if (ev.ttft_ms !== undefined && document.getElementById('m-ttft-' + m).textContent === '—') {
        document.getElementById('m-ttft-' + m).textContent = Math.round(ev.ttft_ms) + ' ms';
      }
    }
  } else if (ev.type === 'visual_done') {
    const m = ev.mode;
    applyCommand(m, ev.command);
    if (m === 'live') {
      document.getElementById('m-live-ttft').textContent = Math.round(ev.ttft_ms) + ' ms';
      document.getElementById('m-live-vis').textContent = Math.round(ev.visual_ready_ms) + ' ms';
      document.getElementById('kv-live').style.width = '0%';
      document.getElementById('kv-meta-live').textContent = `${ev.total_tokens} audio tok`;
      document.getElementById('live-kv-label').textContent = `KV Cache: ${ev.kv_len || 0} tok`;
      document.getElementById('pill-live').textContent = liveActive ? `Hört zu · letzte Reaktion ${Math.round(ev.visual_ready_ms)} ms` : `Fertig · ${Math.round(ev.visual_ready_ms)} ms`;
      const log = document.getElementById('live-log');
      const div = document.createElement('div');
      div.className = 'turn-item';
      div.innerHTML = `<div class="turn-meta"><span>${ev.source || 'Voice'} · ${ev.total_tokens} tok</span><span>TTFT ${Math.round(ev.ttft_ms)}ms · Vis ${Math.round(ev.visual_ready_ms)}ms</span></div><div class="turn-body">${(ev.raw || '').replace(/</g,'&lt;')}</div>`;
      log.prepend(div);
    } else {
      panes[m].swFrozen = ev.visual_ready_ms;
      document.getElementById('sw-' + m).textContent = Math.round(ev.visual_ready_ms) + ' ms';
      document.getElementById('m-ttft-' + m).textContent = Math.round(ev.ttft_ms) + ' ms';
      document.getElementById('m-vis-' + m).textContent = Math.round(ev.visual_ready_ms) + ' ms';
      document.getElementById('m-bg-' + m).textContent = m === 'stream'
        ? `${ev.streamed_tokens} / ${ev.total_tokens} tok`
        : `${Math.round(ev.encode_ms + ev.prefill_ms)} ms`;
      document.getElementById('kv-' + m).style.width = '100%';
      document.getElementById('kv-meta-' + m).textContent = `${ev.total_tokens} audio tok`;
      document.getElementById('pill-' + m).textContent = `Fertig · ${Math.round(ev.visual_ready_ms)} ms`;
    }
  } else if (ev.type === 'summary') {
    document.getElementById('pane-stream').classList.remove('active-pane');
    document.getElementById('pane-batch').classList.remove('active-pane');
    document.getElementById('global-status').textContent =
      `Stream ${ev.ttft_speedup.toFixed(1)}× schneller (TTFT)`;
    document.getElementById('speedup-banner').textContent =
      `TTFT ${Math.round(ev.stream_ttft_ms)} ms vs ${Math.round(ev.batch_ttft_ms)} ms (${ev.ttft_speedup.toFixed(1)}×)`;
  }
};
drawStage('live'); drawStage('stream'); drawStage('batch');
</script>
</body>
</html>
"""


class AudioStudioController:
    """Coordinates live continuous voice streaming AND A/B benchmark races for the UI.

    All MLX GPU work (model load, session prefill, checkpoint/rewind, live loop,
    text turns, and A/B races) executes strictly on ONE dedicated `_gpu_thread`
    so MLX Metal streams are never crossed between OS threads.
    """

    def __init__(self, model_id: str, wav_path: Path, out_path: Path):
        self.model_id = model_id
        self.wav_path = wav_path
        self.out_path = out_path

        self.model = None
        self.processor = None
        self.session: AudioSession | None = None
        self.encoder: StreamingAudioEncoder | None = None

        self.clients: list[queue.Queue[str]] = []
        self.client_lock = threading.Lock()
        self.history: list[str] = []

        # Single-GPU-thread command queue & cooperative stop signal
        self._cmd_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._live_stop = threading.Event()
        self._ready = threading.Event()
        self._load_error: Exception | None = None
        self._shutdown = threading.Event()

        # Browser-driven A/B recorder state (pure CPU sounddevice, no MLX!)
        self._ab_rec_stop = threading.Event()
        self._ab_rec_frames: list[np.ndarray] = []
        self._ab_rec_stream = None

        self._gpu_thread = threading.Thread(target=self._gpu_main, name="mlx-gpu", daemon=True)
        self._gpu_thread.start()

    def wait_until_ready(self) -> None:
        self._ready.wait()
        if self._load_error is not None:
            raise self._load_error

    def _gpu_main(self) -> None:
        """Owns ALL MLX arrays, caches, and Metal streams on one single thread."""
        try:
            self.model, self.processor, _ = load_gemma4_audio(self.model_id)
            self.session = AudioSession(
                self.model,
                self.processor,
                system_prompt=VISUAL_SYSTEM_PROMPT,
                enable_thinking=False,
            )
            self.encoder = StreamingAudioEncoder(self.model, self.processor)
            _ = encode_audio_batch(
                self.model, self.processor, np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)
            )
            self.session.reset_to_system()
        except Exception as exc:
            self._load_error = exc
            self._ready.set()
            return
        self._ready.set()

        while not self._shutdown.is_set():
            try:
                cmd, payload = self._cmd_q.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                if cmd == "live":
                    self._run_live_loop()
                elif cmd == "reset":
                    assert self.session is not None and self.encoder is not None
                    self.session.reset_to_system()
                    self.encoder.reset()
                elif cmd == "text":
                    self._run_text_turn(str(payload.get("text", "")))
                elif cmd == "ab":
                    done_ev = payload.get("done_event")
                    result_box = payload.get("result_box")
                    res = self._run_ab_race_on_gpu(
                        payload["wav"],
                        play_audio=bool(payload.get("play_audio", False)),
                        realtime_pacing=bool(payload.get("realtime_pacing", True)),
                        pause_between_s=float(payload.get("pause_between_s", 1.4)),
                    )
                    if result_box is not None:
                        result_box["result"] = res
                    if done_ev is not None:
                        done_ev.set()
            except Exception as exc:
                print(f"[mlx-gpu error] {exc}", file=sys.stderr, flush=True)
                self.broadcast({"type": "init", "model": self.model_id, "status": f"Fehler: {exc}"})
                if cmd == "ab" and payload.get("done_event") is not None:
                    payload["done_event"].set()

    def broadcast(self, event: dict[str, Any]) -> None:
        msg = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        with self.client_lock:
            self.history.append(msg)
            if len(self.history) > 300:
                self.history = self.history[-150:]
            dead = []
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.clients.remove(q)

    def start_live(self) -> None:
        self._live_stop.clear()
        self._cmd_q.put(("live", {}))

    def stop_live(self) -> None:
        self._live_stop.set()

    def reset_live(self) -> None:
        self._live_stop.set()
        self._cmd_q.put(("reset", {}))

    def send_text(self, text: str) -> None:
        was_live = not self._live_stop.is_set()
        self._live_stop.set()
        self._cmd_q.put(("text", {"text": text}))
        if was_live:
            self._cmd_q.put(("live", {}))

    def _run_live_loop(self) -> None:
        import sounddevice as sd

        assert self.session is not None and self.encoder is not None
        self._live_stop.clear()

        pcm_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
        tracker = AudioStreamTracker(
            self.encoder,
            self.session,
            mode="stream",
            config=TrackerConfig(rms_threshold=0.011, endpoint_silence_ms=520),
        )

        def _cb(indata, frames, time_info, status):
            del frames, time_info, status
            try:
                pcm_q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        self.broadcast({"type": "live_state", "active": True})
        tokens_in_turn = 0
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280, callback=_cb
            ):
                while not self._live_stop.is_set() and not self._shutdown.is_set():
                    try:
                        frame = pcm_q.get(timeout=0.12)
                    except queue.Empty:
                        continue

                    rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
                    self.broadcast({"type": "audio_frame", "mode": "live", "rms": round(rms, 4)})

                    ev = tracker.feed(frame)
                    if ev.kind == "speech_start":
                        tokens_in_turn = ev.new_tokens
                        if ev.new_tokens > 0:
                            self.broadcast(
                                {
                                    "type": "kv_progress",
                                    "mode": "live",
                                    "tokens": tokens_in_turn,
                                    "prefill_ms": round(ev.prefill_ms, 1),
                                    "kv_len": self.session.length,
                                }
                            )
                    elif ev.kind == "chunk_prefilled":
                        tokens_in_turn += ev.new_tokens
                        self.broadcast(
                            {
                                "type": "kv_progress",
                                "mode": "live",
                                "tokens": tokens_in_turn,
                                "prefill_ms": round(ev.prefill_ms, 1),
                                "kv_len": self.session.length,
                            }
                        )
                    elif ev.kind == "utterance_end":
                        tel = ev.telemetry
                        t_end = time.perf_counter()
                        self.broadcast({"type": "speech_end", "mode": "live"})

                        def _abort() -> bool:
                            if self._live_stop.is_set() or self._shutdown.is_set():
                                return True
                            while not pcm_q.empty():
                                try:
                                    f = pcm_q.get_nowait()
                                except queue.Empty:
                                    break
                                if tracker.check_barge_in(f):
                                    return True
                            return False

                        parts: list[str] = []
                        ttft_ms: float | None = None
                        for piece, _ in self.session.stream_answer(
                            max_tokens=72, abort_check=_abort
                        ):
                            if ttft_ms is None:
                                ttft_ms = (tel.endpoint_flush_ms if tel else 0.0) + (
                                    (time.perf_counter() - t_end) * 1000.0
                                )
                            parts.append(piece)
                            if "}" in "".join(parts):
                                break

                        vis_ms = (tel.endpoint_flush_ms if tel else 0.0) + (
                            (time.perf_counter() - t_end) * 1000.0
                        )
                        raw = "".join(parts).strip()
                        cmd = parse_visual_command(raw)
                        self.broadcast(
                            {
                                "type": "visual_done",
                                "mode": "live",
                                "source": "Voice",
                                "ttft_ms": round(ttft_ms or vis_ms, 1),
                                "visual_ready_ms": round(vis_ms, 1),
                                "total_tokens": tel.audio_tokens if tel else 0,
                                "kv_len": self.session.length,
                                "raw": raw,
                                "command": cmd,
                            }
                        )
                        tokens_in_turn = 0
        finally:
            self.broadcast({"type": "live_state", "active": False})

    def _run_text_turn(self, text: str) -> None:
        assert self.session is not None
        t0 = time.perf_counter()
        self.session.add_text_user_turn(text)
        parts: list[str] = []
        ttft_ms: float | None = None
        for piece, _ in self.session.stream_answer(max_tokens=72):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            parts.append(piece)
            if "}" in "".join(parts):
                break
        vis_ms = (time.perf_counter() - t0) * 1000.0
        raw = "".join(parts).strip()
        self.broadcast(
            {
                "type": "visual_done",
                "mode": "live",
                "source": "Text",
                "ttft_ms": round(ttft_ms or vis_ms, 1),
                "visual_ready_ms": round(vis_ms, 1),
                "total_tokens": 0,
                "kv_len": self.session.length,
                "raw": raw,
                "command": parse_visual_command(raw),
            }
        )

    def ab_record_start(self) -> None:
        import sounddevice as sd

        self.stop_live()
        self._ab_rec_frames = []
        self._ab_rec_stop.clear()

        def _cb(indata, frames, time_info, status):
            del frames, time_info, status
            if not self._ab_rec_stop.is_set():
                self._ab_rec_frames.append(indata[:, 0].copy())

        self._ab_rec_stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280, callback=_cb
        )
        self._ab_rec_stream.start()
        self.broadcast({"type": "ab_rec_state", "recording": True})

    def ab_record_stop(self, *, play: bool = True) -> None:
        self._ab_rec_stop.set()
        if self._ab_rec_stream is not None:
            self._ab_rec_stream.stop()
            self._ab_rec_stream.close()
            self._ab_rec_stream = None
        self.broadcast({"type": "ab_rec_state", "recording": False})
        if not self._ab_rec_frames:
            return
        wav = trim_silence(np.concatenate(self._ab_rec_frames, axis=0).astype(np.float32))
        save_wav_16k_mono(self.wav_path, wav)
        self._cmd_q.put(("ab", {"wav": wav, "play_audio": play, "realtime_pacing": True}))

    def ab_replay(self, *, play: bool = True) -> None:
        self.stop_live()
        if not self.wav_path.exists():
            return
        wav = read_wav_16k_mono(str(self.wav_path))
        self._cmd_q.put(("ab", {"wav": wav, "play_audio": play, "realtime_pacing": True}))

    def run_ab_race(
        self,
        wav: np.ndarray,
        *,
        play_audio: bool = False,
        realtime_pacing: bool = True,
        pause_between_s: float = 1.4,
    ) -> dict[str, Any]:
        """Synchronously submits an A/B race to the single MLX GPU thread and waits."""
        self.stop_live()
        done_ev = threading.Event()
        box: dict[str, Any] = {}
        self._cmd_q.put(
            (
                "ab",
                {
                    "wav": wav,
                    "play_audio": play_audio,
                    "realtime_pacing": realtime_pacing,
                    "pause_between_s": pause_between_s,
                    "done_event": done_ev,
                    "result_box": box,
                },
            )
        )
        done_ev.wait()
        return box.get("result", {})

    def _run_ab_race_on_gpu(
        self,
        wav: np.ndarray,
        *,
        play_audio: bool = False,
        realtime_pacing: bool = True,
        max_tokens: int = 64,
        pause_between_s: float = 1.4,
    ) -> dict[str, Any]:
        assert self.model is not None and self.processor is not None
        assert self.session is not None and self.encoder is not None
        sd = None
        if play_audio:
            import sounddevice as sd

        dur_s = wav.size / SAMPLE_RATE
        expected_tokens = max(1, int(np.ceil(dur_s * 25.0)))
        step = int(SAMPLE_RATE * 0.08)

        # ── RUN A: INCREMENTAL AUDIO-TOKEN STREAM ──
        self.broadcast({"type": "run_start", "mode": "stream", "expected_tokens": expected_tokens, "clear_stage": True})
        self.session.reset_to_system()
        self.encoder.reset()
        self.session.begin_audio_turn()

        if sd is not None:
            sd.play(wav, SAMPLE_RATE, blocking=False)

        t_play_s = time.perf_counter()
        bg_enc_ms = 0.0
        bg_pf_ms = 0.0
        streamed_during_speech = 0

        for idx in range(0, wav.size, step):
            frame = wav[idx : idx + step]
            if realtime_pacing:
                wait_s = t_play_s + (idx + frame.size) / SAMPLE_RATE - time.perf_counter()
                if wait_s > 0:
                    time.sleep(wait_s)
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            self.broadcast({"type": "audio_frame", "mode": "stream", "rms": round(rms, 4)})
            t_e = time.perf_counter()
            emb = self.encoder.push_pcm(frame)
            bg_enc_ms += (time.perf_counter() - t_e) * 1000.0
            if emb is not None:
                pf_ms = self.session.audio_chunk(emb, flush_now=True)
                bg_pf_ms += pf_ms
                streamed_during_speech += int(emb.shape[0])
                self.broadcast(
                    {"type": "kv_progress", "mode": "stream", "tokens": streamed_during_speech, "prefill_ms": round(pf_ms, 1)}
                )

        t_end_s = time.perf_counter()
        self.broadcast({"type": "speech_end", "mode": "stream"})
        tail = self.encoder.flush()
        if tail is not None:
            self.session.audio_chunk(tail, flush_now=False)
        self.session.end_audio_turn()
        stream_tail_flush_ms = (time.perf_counter() - t_end_s) * 1000.0

        stream_parts: list[str] = []
        stream_ttft_ms: float | None = None
        for piece, _ in self.session.stream_answer(max_tokens=max_tokens):
            if stream_ttft_ms is None:
                stream_ttft_ms = (time.perf_counter() - t_end_s) * 1000.0
            stream_parts.append(piece)
            self.broadcast({"type": "token", "mode": "stream", "text": piece, "ttft_ms": stream_ttft_ms})
            if "}" in "".join(stream_parts):
                break

        stream_visual_ms = (time.perf_counter() - t_end_s) * 1000.0
        stream_ttft_ms = stream_ttft_ms or stream_visual_ms
        stream_raw = "".join(stream_parts).strip()
        stream_cmd = parse_visual_command(stream_raw)

        self.broadcast(
            {
                "type": "visual_done",
                "mode": "stream",
                "ttft_ms": round(stream_ttft_ms, 1),
                "visual_ready_ms": round(stream_visual_ms, 1),
                "streamed_tokens": streamed_during_speech,
                "total_tokens": self.encoder.emitted_tokens,
                "encode_ms": round(bg_enc_ms, 1),
                "prefill_ms": round(bg_pf_ms, 1),
                "command": stream_cmd,
            }
        )

        if sd is not None:
            sd.stop()
        time.sleep(pause_between_s)

        # ── RUN B: CLASSIC BATCH ──
        self.broadcast({"type": "run_start", "mode": "batch", "expected_tokens": expected_tokens, "clear_stage": True})
        self.session.reset_to_system()

        if sd is not None:
            sd.play(wav, SAMPLE_RATE, blocking=False)

        t_play_b = time.perf_counter()
        for idx in range(0, wav.size, step):
            frame = wav[idx : idx + step]
            if realtime_pacing:
                wait_s = t_play_b + (idx + frame.size) / SAMPLE_RATE - time.perf_counter()
                if wait_s > 0:
                    time.sleep(wait_s)
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            self.broadcast({"type": "audio_frame", "mode": "batch", "rms": round(rms, 4)})

        t_end_b = time.perf_counter()
        self.broadcast({"type": "speech_end", "mode": "batch"})

        embeds_b, n_tok_b = encode_audio_batch(self.model, self.processor, wav)
        batch_enc_ms = (time.perf_counter() - t_end_b) * 1000.0

        t_pf_b = time.perf_counter()
        self.session.begin_audio_turn()
        self.session.audio_chunk(embeds_b, flush_now=False)
        self.session.end_audio_turn()
        batch_pf_ms = (time.perf_counter() - t_pf_b) * 1000.0
        self.broadcast({"type": "kv_progress", "mode": "batch", "tokens": n_tok_b, "prefill_ms": round(batch_pf_ms, 1)})

        batch_parts: list[str] = []
        batch_ttft_ms: float | None = None
        for piece, _ in self.session.stream_answer(max_tokens=max_tokens):
            if batch_ttft_ms is None:
                batch_ttft_ms = (time.perf_counter() - t_end_b) * 1000.0
            batch_parts.append(piece)
            self.broadcast({"type": "token", "mode": "batch", "text": piece, "ttft_ms": batch_ttft_ms})
            if "}" in "".join(batch_parts):
                break

        batch_visual_ms = (time.perf_counter() - t_end_b) * 1000.0
        batch_ttft_ms = batch_ttft_ms or batch_visual_ms
        batch_raw = "".join(batch_parts).strip()
        batch_cmd = parse_visual_command(batch_raw)

        self.broadcast(
            {
                "type": "visual_done",
                "mode": "batch",
                "ttft_ms": round(batch_ttft_ms, 1),
                "visual_ready_ms": round(batch_visual_ms, 1),
                "streamed_tokens": 0,
                "total_tokens": n_tok_b,
                "encode_ms": round(batch_enc_ms, 1),
                "prefill_ms": round(batch_pf_ms, 1),
                "command": batch_cmd,
            }
        )

        ttft_speedup = batch_ttft_ms / max(stream_ttft_ms, 1e-3)
        vis_speedup = batch_visual_ms / max(stream_visual_ms, 1e-3)
        self.broadcast(
            {
                "type": "summary",
                "stream_ttft_ms": stream_ttft_ms,
                "batch_ttft_ms": batch_ttft_ms,
                "stream_visual_ms": stream_visual_ms,
                "batch_visual_ms": batch_visual_ms,
                "ttft_speedup": ttft_speedup,
                "vis_speedup": vis_speedup,
            }
        )

        result = {
            "model": self.model_id,
            "duration_s": round(dur_s, 2),
            "audio_tokens": int(n_tok_b),
            "stream": {
                "streamed_during_speech_tokens": streamed_during_speech,
                "bg_encode_ms": round(bg_enc_ms, 1),
                "bg_prefill_ms": round(bg_pf_ms, 1),
                "tail_flush_ms": round(stream_tail_flush_ms, 1),
                "ttft_after_speech_ms": round(stream_ttft_ms, 1),
                "visual_ready_ms": round(stream_visual_ms, 1),
                "raw": stream_raw,
                "command": stream_cmd,
            },
            "batch": {
                "encode_ms": round(batch_enc_ms, 1),
                "prefill_ms": round(batch_pf_ms, 1),
                "ttft_after_speech_ms": round(batch_ttft_ms, 1),
                "visual_ready_ms": round(batch_visual_ms, 1),
                "raw": batch_raw,
                "command": batch_cmd,
            },
            "ttft_speedup": round(ttft_speedup, 2),
            "visual_speedup": round(vis_speedup, 2),
        }

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        try:
            from plot_results import plot_visual_ab
            plot_visual_ab(result, ROOT / "assets/audio_benchmark_results.png")
        except Exception:
            pass

        print("\n" + "-" * 68)
        print(f"A/B RESULT ({dur_s:.2f}s · {n_tok_b} tok · {self.model_id})")
        print(f"  Stream: TTFT {stream_ttft_ms:6.1f} ms | Visual {stream_visual_ms:6.1f} ms | {stream_raw}")
        print(f"  Batch : TTFT {batch_ttft_ms:6.1f} ms | Visual {batch_visual_ms:6.1f} ms | {batch_raw}")
        print(f"  Speedup: {ttft_speedup:.2f}× TTFT | {vis_speedup:.2f}× Visual")
        print("-" * 68)
        return result


def start_server(ctrl: AudioStudioController, port: int = 8765) -> str:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, obj: dict[str, Any], code: int = 200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}

            if self.path == "/api/live/start":
                ctrl.start_live()
                self._json({"ok": True})
            elif self.path == "/api/live/stop":
                ctrl.stop_live()
                self._json({"ok": True})
            elif self.path == "/api/live/reset":
                ctrl.reset_live()
                self._json({"ok": True})
            elif self.path == "/api/live/text":
                ctrl.send_text(str(body.get("text", "")))
                self._json({"ok": True})
            elif self.path == "/api/ab/record_start":
                ctrl.ab_record_start()
                self._json({"ok": True})
            elif self.path == "/api/ab/record_stop":
                ctrl.ab_record_stop(play=bool(body.get("play", True)))
                self._json({"ok": True})
            elif self.path == "/api/ab/replay":
                ctrl.ab_replay(play=bool(body.get("play", True)))
                self._json({"ok": True})
            else:
                self._json({"ok": False}, code=404)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q: queue.Queue[str] = queue.Queue(maxsize=256)
                with ctrl.client_lock:
                    replay = list(ctrl.history)
                    ctrl.clients.append(q)
                try:
                    for item in replay:
                        self.wfile.write(item.encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        msg = q.get()
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with ctrl.client_lock:
                        if q in ctrl.clients:
                            ctrl.clients.remove(q)
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{port}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimalist Gemma 4 Live Voice Studio & A/B Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--live", action="store_true", help="Start immediately in live microphone mode")
    parser.add_argument("--record", action="store_true", help="Record voice from terminal & run A/B race")
    parser.add_argument("--file", default=None, help="WAV file to replay in A/B mode")
    parser.add_argument("--play", action="store_true", help="Play audio through speakers during A/B race")
    parser.add_argument("--fast", action="store_true", help="Skip 1x real-time pacing in A/B mode")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "tests/results/visual_ab_latest.json"))
    args = parser.parse_args()

    print(f"Lade {args.model} …")
    wav_path = Path(args.file) if args.file else (ROOT / "logs/demo_voice.wav")
    ctrl = AudioStudioController(args.model, wav_path, Path(args.out))
    ctrl.wait_until_ready()
    url = start_server(ctrl, port=args.port)
    print(f"Studio läuft unter: {url}")

    default_tab = "ab" if (args.record or args.file) else "live"
    ctrl.broadcast({"type": "init", "model": args.model, "status": "Bereit", "default_tab": default_tab})

    if not args.no_open:
        import webbrowser
        webbrowser.open(url)

    if args.record:
        wav = record_utterance_from_mic(wav_path)
        ctrl.run_ab_race(wav, play_audio=args.play, realtime_pacing=not args.fast)
    elif args.file:
        wav = read_wav_16k_mono(args.file)
        ctrl.run_ab_race(wav, play_audio=args.play, realtime_pacing=not args.fast)
    elif args.live:
        ctrl.start_live()

    print("Ctrl+C zum Beenden.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        ctrl.stop_live()
        print("\nBeendet.")


if __name__ == "__main__":
    main()
