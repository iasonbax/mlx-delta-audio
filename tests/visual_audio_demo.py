"""Visual Split-Screen A/B Audio Reaction Benchmark (Demo-Video Ready).

Lets you speak a visual command (German or English) once — or replay any saved
WAV file — and runs the EXACT SAME audio through:
  LEFT  (Stream): Incremental 480 ms causal Gemma 4 audio-token KV-cache streaming
  RIGHT (Batch):  Classic wait-for-silence full-utterance encode + prefill

Serves a sleek local 60fps HTML5 Split-Screen Canvas & Live Stopwatch HUD at
http://127.0.0.1:8765 (pure Python stdlib, zero Node/Swift build needed) where
Gemma 4 directly drives visual actions (shapes, colors, theme, timer, notes)
from raw audio tokens — and saves JSON + a 300 DPI benchmark chart.

Usage:
    # 1. Speak your own command(s) live & immediately watch the A/B visual race:
    env/bin/python tests/visual_audio_demo.py --record --play

    # 2. Replay a recorded WAV deterministically for clean video takes:
    env/bin/python tests/visual_audio_demo.py --file logs/demo_voice.wav --play

    # 3. Continuous live voice-to-canvas mode (stream only):
    env/bin/python tests/visual_audio_demo.py --live
"""

from __future__ import annotations

import argparse
import json
import queue
import re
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

from audio_tokens import SAMPLE_RATE, StreamingAudioEncoder, analyze_pcm_chunk, encode_audio_batch
from live_agent import read_wav_16k_mono
from model_compat import DEFAULT_MODEL
from session import AudioSession, load_gemma4_audio
from stream_tracker import AudioStreamTracker, TrackerConfig

VISUAL_SYSTEM_PROMPT = """You are a real-time voice-controlled visual canvas engine receiving live audio tokens.
Listen to the user's spoken instruction (German or English) and immediately emit ONE compact JSON object — no markdown, no extra text.

Supported JSON actions:
- Draw a shape:   {"action":"draw","shape":"circle|square|triangle|star|heart","color":"#3b82f6","x":50,"y":50,"size":70,"label":"short label"}
- Change theme:   {"action":"theme","color":"#0f172a","accent":"#10b981","label":"Theme name"}
- Start timer:    {"action":"timer","seconds":120,"label":"Timer label"}
- Pin a note:     {"action":"note","text":"short note text","color":"#f59e0b"}
- Clear canvas:   {"action":"clear","label":"Cleared"}
- General answer: {"action":"reply","text":"concise spoken-language reply"}

Rules:
- Always output valid single-line JSON starting with `{` and ending with `}`.
- Coordinates x and y are percentages 15..85. Use vibrant hex colors.
- Match the user's language for `label` and `text`."""

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_visual_command(raw_text: str) -> dict[str, Any]:
    """Extracts a JSON visual command from Gemma 4 output, falling back to a reply card."""
    cleaned = raw_text.strip()
    m = JSON_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "action" in obj:
                return obj
        except json.JSONDecodeError:
            pass
    return {"action": "reply", "text": cleaned or "(no output)"}


def save_wav_16k_mono(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(pcm, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())


def record_utterance_from_mic(out_path: Path) -> np.ndarray:
    """Interactive terminal recorder (Enter to start, Enter to stop)."""
    import sounddevice as sd

    print("\n" + "=" * 68)
    print("🎙️  VOICE COMMAND RECORDER (16 kHz Mono)")
    print("Beispiele zum Einsprechen:")
    print('  • "Zeichne einen blauen Kreis in die Mitte mit Label Start"')
    print('  • "Mach einen großen gelben Stern rechts oben und schreib Fokus"')
    print('  • "Stell einen Timer auf 3 Minuten für Kaffee"')
    print("=" * 68)
    input("▶  Drücke [Enter] zum STARTEN der Aufnahme … ")

    frames: list[np.ndarray] = []
    stop_flag = threading.Event()

    def _cb(indata, frame_count, time_info, status):
        del frame_count, time_info, status
        if not stop_flag.is_set():
            frames.append(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1280, callback=_cb
    ):
        input("🔴 AUFNAHME LÄUFT — Sprich deinen Befehl, dann [Enter] zum STOPPEN … ")
        stop_flag.set()

    if not frames:
        raise RuntimeError("Keine Audio-Samples aufgenommen.")
    wav = np.concatenate(frames, axis=0).astype(np.float32)

    # Trim dead silence at very start/end while keeping 120 ms margin
    abs_wav = np.abs(wav)
    active = np.where(abs_wav > 0.01)[0]
    if active.size > 0:
        margin = int(0.12 * SAMPLE_RATE)
        s = max(0, int(active[0]) - margin)
        e = min(wav.size, int(active[-1]) + margin)
        wav = wav[s:e]

    save_wav_16k_mono(out_path, wav)
    print(f"✅ Gespeichert: {out_path} ({wav.size / SAMPLE_RATE:.2f} s)\n")
    return wav


# ─────────────────────────────────────────────────────────────────────────────
# Zero-dependency Local Visual Stage (HTTP + Server-Sent Events + HTML5 Canvas)
# ─────────────────────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>mlx-delta-audio — Gemma 4 Streaming vs. Batch</title>
<style>
  :root {
    --bg: #070a10; --panel: #0d121c; --border: #1e293b;
    --text: #e2e8f0; --muted: #94a3b8;
    --stream: #10b981; --stream-glow: rgba(16,185,129,0.22);
    --batch: #f59e0b; --batch-glow: rgba(245,158,11,0.20);
    --danger: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    min-height: 100vh; display: flex; flex-direction: column; padding: 20px 24px; gap: 16px;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid var(--border); padding-bottom: 14px;
  }
  .brand { display: flex; align-items: baseline; gap: 12px; }
  .brand h1 { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  .brand span { font-size: 13px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .badge {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; font-weight: 600; padding: 6px 12px; border-radius: 999px;
    background: #111827; border: 1px solid var(--border); color: var(--text);
  }
  .badge.win { background: rgba(16,185,129,0.14); border-color: var(--stream); color: #34d399; }
  .grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 18px; flex: 1; min-height: 540px;
  }
  .pane {
    background: var(--panel); border: 1px solid var(--border); border-radius: 16px;
    padding: 18px; display: flex; flex-direction: column; gap: 14px; position: relative;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .pane.active-stream { border-color: var(--stream); box-shadow: 0 0 36px var(--stream-glow); }
  .pane.active-batch  { border-color: var(--batch);  box-shadow: 0 0 36px var(--batch-glow); }
  .pane-head { display: flex; justify-content: space-between; align-items: center; }
  .pane-title { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; }
  .dot.stream { background: var(--stream); box-shadow: 0 0 10px var(--stream); }
  .dot.batch  { background: var(--batch);  box-shadow: 0 0 10px var(--batch); }
  .stopwatch {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 28px; font-weight: 800; letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
  }
  .stopwatch.stream { color: #34d399; }
  .stopwatch.batch  { color: #fbbf24; }
  .sub-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .wave-wrap {
    background: #080c14; border: 1px solid #172033; border-radius: 10px; padding: 10px 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  canvas.wave { width: 100%; height: 54px; display: block; }
  .kv-row { display: flex; align-items: center; gap: 10px; }
  .kv-bar-bg { flex: 1; height: 10px; background: #161f30; border-radius: 999px; overflow: hidden; }
  .kv-bar { height: 100%; width: 0%; transition: width 0.12s linear; border-radius: 999px; }
  .kv-bar.stream { background: linear-gradient(90deg, #059669, #34d399); }
  .kv-bar.batch  { background: linear-gradient(90deg, #d97706, #fbbf24); }
  .kv-meta { font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); min-width: 145px; text-align: right; }
  .stage-wrap {
    flex: 1; background: #060910; border: 1px solid #1a2438; border-radius: 12px;
    position: relative; overflow: hidden; min-height: 290px;
  }
  canvas.stage { width: 100%; height: 100%; display: block; }
  .stage-pill {
    position: absolute; top: 10px; left: 12px; font-size: 11px; font-family: ui-monospace, monospace;
    padding: 4px 9px; border-radius: 6px; background: rgba(13,18,28,0.85); border: 1px solid #1e293b; color: var(--muted);
  }
  .raw-out {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; color: #cbd5e1; background: #080c14; border: 1px solid #172033;
    border-radius: 8px; padding: 10px 12px; min-height: 44px; white-space: pre-wrap; word-break: break-word;
  }
  .metrics {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  }
  .metric-box {
    background: #090e17; border: 1px solid #172033; border-radius: 8px; padding: 8px 10px;
  }
  .metric-val { font-family: ui-monospace, monospace; font-size: 16px; font-weight: 700; margin-top: 2px; }
  footer {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 18px; font-size: 14px;
  }
  .speedup { font-weight: 800; font-size: 18px; color: #34d399; font-family: ui-monospace, monospace; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>mlx-delta-audio</h1>
    <span id="model-tag">Gemma 4 · 25 Hz Causal Audio Tokens</span>
  </div>
  <div class="badge" id="global-status">Waiting for benchmark…</div>
</header>

<div class="grid">
  <!-- LEFT: STREAM -->
  <section class="pane" id="pane-stream">
    <div class="pane-head">
      <div class="pane-title"><span class="dot stream"></span>Audio-Token Stream <span style="color:var(--muted);font-weight:500;font-size:13px;">(480 ms live KV prefill)</span></div>
      <div style="text-align:right">
        <div class="sub-label">Post-Speech Wait</div>
        <div class="stopwatch stream" id="sw-stream">0 ms</div>
      </div>
    </div>
    <div class="wave-wrap">
      <canvas class="wave" id="wave-stream" width="600" height="54"></canvas>
      <div class="kv-row">
        <span class="sub-label">KV Cache</span>
        <div class="kv-bar-bg"><div class="kv-bar stream" id="kv-stream"></div></div>
        <span class="kv-meta" id="kv-meta-stream">0 audio tok</span>
      </div>
    </div>
    <div class="stage-wrap">
      <div class="stage-pill" id="pill-stream">IDLE</div>
      <canvas class="stage" id="stage-stream" width="600" height="310"></canvas>
    </div>
    <div class="raw-out" id="out-stream">—</div>
    <div class="metrics">
      <div class="metric-box"><div class="sub-label">TTFT After Speech</div><div class="metric-val" id="m-ttft-stream">—</div></div>
      <div class="metric-box"><div class="sub-label">Visual Ready</div><div class="metric-val" id="m-vis-stream">—</div></div>
      <div class="metric-box"><div class="sub-label">Prefilled During Speech</div><div class="metric-val" id="m-bg-stream">—</div></div>
    </div>
  </section>

  <!-- RIGHT: BATCH -->
  <section class="pane" id="pane-batch">
    <div class="pane-head">
      <div class="pane-title"><span class="dot batch"></span>Classic Batch <span style="color:var(--muted);font-weight:500;font-size:13px;">(Wait-for-Silence)</span></div>
      <div style="text-align:right">
        <div class="sub-label">Post-Speech Wait</div>
        <div class="stopwatch batch" id="sw-batch">0 ms</div>
      </div>
    </div>
    <div class="wave-wrap">
      <canvas class="wave" id="wave-batch" width="600" height="54"></canvas>
      <div class="kv-row">
        <span class="sub-label">KV Cache</span>
        <div class="kv-bar-bg"><div class="kv-bar batch" id="kv-batch"></div></div>
        <span class="kv-meta" id="kv-meta-batch">0 audio tok</span>
      </div>
    </div>
    <div class="stage-wrap">
      <div class="stage-pill" id="pill-batch">IDLE</div>
      <canvas class="stage" id="stage-batch" width="600" height="310"></canvas>
    </div>
    <div class="raw-out" id="out-batch">—</div>
    <div class="metrics">
      <div class="metric-box"><div class="sub-label">TTFT After Speech</div><div class="metric-val" id="m-ttft-batch">—</div></div>
      <div class="metric-box"><div class="sub-label">Visual Ready</div><div class="metric-val" id="m-vis-batch">—</div></div>
      <div class="metric-box"><div class="sub-label">Encode + Prefill Wait</div><div class="metric-val" id="m-bg-batch">—</div></div>
    </div>
  </section>
</div>

<footer>
  <div id="footer-info">Identical 16 kHz spoken audio · Unmodified off-the-shelf Gemma 4 MLX weights</div>
  <div class="speedup" id="speedup-banner">—</div>
</footer>

<script>
const state = {
  stream: { rms: [], tokens: 0, expected: 100, items: [], bg: '#060910', accent: '#10b981', swStart: null, swFrozen: null, text: '' },
  batch:  { rms: [], tokens: 0, expected: 100, items: [], bg: '#060910', accent: '#f59e0b', swStart: null, swFrozen: null, text: '' },
};

function drawWave(mode) {
  const c = document.getElementById('wave-' + mode);
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const arr = state[mode].rms;
  const maxBars = 80;
  const slice = arr.slice(-maxBars);
  const barW = w / maxBars;
  const color = mode === 'stream' ? '#10b981' : '#f59e0b';
  for (let i = 0; i < slice.length; i++) {
    const v = Math.min(1, slice[i] * 7.5);
    const bh = Math.max(3, v * (h - 10));
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.35 + 0.65 * v;
    ctx.fillRect(i * barW + 1, (h - bh) / 2, Math.max(2, barW - 2), bh);
  }
  ctx.globalAlpha = 1;
}

function drawStage(mode) {
  const c = document.getElementById('stage-' + mode);
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.fillStyle = state[mode].bg;
  ctx.fillRect(0, 0, w, h);

  // subtle grid
  ctx.strokeStyle = 'rgba(148,163,184,0.08)';
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  for (const cmd of state[mode].items) {
    if (cmd.action === 'draw') {
      const cx = ((cmd.x ?? 50) / 100) * w;
      const cy = ((cmd.y ?? 50) / 100) * h;
      const sz = Math.max(24, Math.min(120, cmd.size ?? 68));
      const col = cmd.color || state[mode].accent;
      ctx.save();
      ctx.fillStyle = col;
      ctx.shadowColor = col;
      ctx.shadowBlur = 22;
      ctx.beginPath();
      if (cmd.shape === 'square') {
        ctx.roundRect(cx - sz/2, cy - sz/2, sz, sz, 12);
      } else if (cmd.shape === 'triangle') {
        ctx.moveTo(cx, cy - sz * 0.6);
        ctx.lineTo(cx + sz * 0.58, cy + sz * 0.48);
        ctx.lineTo(cx - sz * 0.58, cy + sz * 0.48);
        ctx.closePath();
      } else if (cmd.shape === 'star') {
        for (let i = 0; i < 10; i++) {
          const r = i % 2 === 0 ? sz * 0.55 : sz * 0.24;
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
        ctx.fillStyle = '#f8fafc';
        ctx.font = '600 15px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(cmd.label, cx, cy + sz * 0.72 + 12);
      }
    } else if (cmd.action === 'timer') {
      const sec = cmd.seconds ?? 60;
      const mm = String(Math.floor(sec / 60)).padStart(2, '0');
      const ss = String(sec % 60).padStart(2, '0');
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = state[mode].accent;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect(w/2 - 120, h/2 - 60, 240, 120, 18); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#f8fafc'; ctx.textAlign = 'center';
      ctx.font = '800 42px ui-monospace, monospace';
      ctx.fillText(`${mm}:${ss}`, w/2, h/2 + 8);
      ctx.fillStyle = '#94a3b8'; ctx.font = '600 14px -apple-system, sans-serif';
      ctx.fillText(cmd.label || 'Timer', w/2, h/2 + 38);
    } else if (cmd.action === 'note' || cmd.action === 'reply') {
      const txt = cmd.text || cmd.label || '';
      ctx.fillStyle = 'rgba(15,23,42,0.92)';
      ctx.strokeStyle = cmd.color || state[mode].accent;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect(36, h/2 - 58, w - 72, 116, 14); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#f8fafc'; ctx.font = '600 17px -apple-system, sans-serif'; ctx.textAlign = 'center';
      const words = txt.split(' ');
      let line = '', lines = [];
      for (const word of words) {
        if ((line + ' ' + word).length > 42) { lines.push(line); line = word; }
        else line = line ? line + ' ' + word : word;
      }
      if (line) lines.push(line);
      lines.slice(0, 4).forEach((l, idx) => ctx.fillText(l, w/2, h/2 - (lines.length - 1)*11 + idx*24));
    }
  }
}

function tickStopwatches() {
  for (const mode of ['stream', 'batch']) {
    const s = state[mode];
    if (s.swStart !== null && s.swFrozen === null) {
      const ms = Math.round(performance.now() - s.swStart);
      document.getElementById('sw-' + mode).textContent = ms + ' ms';
    }
  }
  requestAnimationFrame(tickStopwatches);
}
tickStopwatches();

const es = new EventSource('/events');
es.onmessage = (e) => {
  const ev = JSON.parse(e.data);
  if (ev.type === 'init') {
    document.getElementById('model-tag').textContent = `${ev.model} · 25 Hz Causal Audio Tokens`;
    document.getElementById('global-status').textContent = ev.status || 'Ready';
  } else if (ev.type === 'run_start') {
    const m = ev.mode;
    state[m].rms = []; state[m].tokens = 0; state[m].expected = ev.expected_tokens || 100;
    state[m].swStart = null; state[m].swFrozen = null; state[m].text = '';
    if (ev.clear_stage) { state[m].items = []; state[m].bg = '#060910'; }
    document.getElementById('sw-' + m).textContent = '0 ms';
    document.getElementById('kv-' + m).style.width = '0%';
    document.getElementById('kv-meta-' + m).textContent = '0 audio tok';
    document.getElementById('out-' + m).textContent = '…';
    document.getElementById('pill-' + m).textContent = 'LISTENING (LIVE AUDIO)';
    document.getElementById('pane-stream').classList.toggle('active-stream', m === 'stream');
    document.getElementById('pane-batch').classList.toggle('active-batch', m === 'batch');
    document.getElementById('global-status').textContent = m === 'stream' ? 'Running: Audio-Token Stream' : 'Running: Classic Batch';
    drawWave(m); drawStage(m);
  } else if (ev.type === 'audio_frame') {
    const m = ev.mode;
    state[m].rms.push(ev.rms);
    drawWave(m);
  } else if (ev.type === 'kv_progress') {
    const m = ev.mode;
    state[m].tokens = ev.tokens;
    const pct = Math.min(100, (ev.tokens / Math.max(1, state[m].expected)) * 100);
    document.getElementById('kv-' + m).style.width = pct + '%';
    document.getElementById('kv-meta-' + m).textContent = `${ev.tokens} tok (${ev.prefill_ms}ms)`;
  } else if (ev.type === 'speech_end') {
    const m = ev.mode;
    state[m].swStart = performance.now();
    document.getElementById('pill-' + m).textContent = m === 'stream' ? 'TAIL FLUSH + DECODE' : 'ENCODING + FULL PREFILL…';
  } else if (ev.type === 'token') {
    const m = ev.mode;
    state[m].text += ev.text;
    document.getElementById('out-' + m).textContent = state[m].text;
    if (ev.ttft_ms !== undefined && document.getElementById('m-ttft-' + m).textContent === '—') {
      document.getElementById('m-ttft-' + m).textContent = Math.round(ev.ttft_ms) + ' ms';
    }
  } else if (ev.type === 'visual_done') {
    const m = ev.mode;
    state[m].swFrozen = ev.visual_ready_ms;
    document.getElementById('sw-' + m).textContent = Math.round(ev.visual_ready_ms) + ' ms';
    document.getElementById('m-ttft-' + m).textContent = Math.round(ev.ttft_ms) + ' ms';
    document.getElementById('m-vis-' + m).textContent = Math.round(ev.visual_ready_ms) + ' ms';
    document.getElementById('m-bg-' + m).textContent = m === 'stream'
      ? `${ev.streamed_tokens} / ${ev.total_tokens} tok`
      : `${Math.round(ev.encode_ms + ev.prefill_ms)} ms`;
    document.getElementById('kv-' + m).style.width = '100%';
    document.getElementById('kv-meta-' + m).textContent = `${ev.total_tokens} audio tok`;
    document.getElementById('pill-' + m).textContent = `DONE · ${Math.round(ev.visual_ready_ms)} ms`;

    const cmd = ev.command;
    if (cmd.action === 'clear') { state[m].items = []; state[m].bg = '#060910'; }
    else if (cmd.action === 'theme') { state[m].bg = cmd.color || '#0f172a'; if (cmd.accent) state[m].accent = cmd.accent; state[m].items.push({action:'note', text: cmd.label || 'Theme Updated', color: cmd.accent}); }
    else { state[m].items.push(cmd); }
    drawStage(m);
  } else if (ev.type === 'summary') {
    document.getElementById('pane-stream').classList.remove('active-stream');
    document.getElementById('pane-batch').classList.remove('active-batch');
    const b = document.getElementById('global-status');
    b.className = 'badge win';
    b.textContent = `Stream ${ev.ttft_speedup.toFixed(1)}× faster TTFT · ${ev.vis_speedup.toFixed(1)}× faster Visual`;
    document.getElementById('speedup-banner').textContent =
      `TTFT: ${Math.round(ev.stream_ttft_ms)} ms vs ${Math.round(ev.batch_ttft_ms)} ms (${ev.ttft_speedup.toFixed(1)}×)`;
  }
};
drawStage('stream'); drawStage('batch');
</script>
</body>
</html>
"""


class VisualStageServer:
    """Lightweight local SSE server streaming live audio benchmark events to the browser."""

    def __init__(self, port: int = 8765):
        self.port = port
        self.clients: list[queue.Queue[str]] = []
        self.lock = threading.Lock()
        self.history: list[str] = []
        self.server: ThreadingHTTPServer | None = None

    def broadcast(self, event: dict[str, Any]) -> None:
        msg = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        with self.lock:
            self.history.append(msg)
            if len(self.history) > 400:
                self.history = self.history[-200:]
            dead = []
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.clients.remove(q)

    def start(self) -> str:
        stage = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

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
                    with stage.lock:
                        replay = list(stage.history)
                        stage.clients.append(q)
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
                        with stage.lock:
                            if q in stage.clients:
                                stage.clients.remove(q)
                else:
                    self.send_response(404)
                    self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        t = threading.Thread(target=self.server.serve_forever, daemon=True)
        t.start()
        return f"http://127.0.0.1:{self.port}"


def run_ab_visual_race(
    model,
    processor,
    model_id: str,
    wav: np.ndarray,
    stage: VisualStageServer,
    *,
    play_audio: bool = False,
    realtime_pacing: bool = True,
    max_tokens: int = 64,
    pause_between_s: float = 1.6,
) -> dict[str, Any]:
    """Runs identical spoken audio through Stream (left) and Batch (right) on the visual stage."""
    sd = None
    if play_audio:
        import sounddevice as sd

    dur_s = wav.size / SAMPLE_RATE
    expected_tokens = max(1, int(np.ceil(dur_s * 25.0)))
    step = int(SAMPLE_RATE * 0.08)  # 80 ms frames

    stage.broadcast({"type": "init", "model": model_id, "status": f"Audio: {dur_s:.2f}s ({expected_tokens} tok)"})

    session = AudioSession(
        model, processor, system_prompt=VISUAL_SYSTEM_PROMPT, enable_thinking=False
    )
    encoder = StreamingAudioEncoder(model, processor)

    # Warmup GPU shaders silently so Run A and Run B are 100% fair
    _ = encode_audio_batch(model, processor, np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32))
    session.reset_to_system()

    # ── RUN A: INCREMENTAL AUDIO-TOKEN STREAM ──────────────────────────────
    stage.broadcast({"type": "run_start", "mode": "stream", "expected_tokens": expected_tokens, "clear_stage": True})
    session.reset_to_system()
    encoder.reset()
    session.begin_audio_turn()

    if sd is not None:
        sd.play(wav, SAMPLE_RATE, blocking=False)

    t_play_start = time.perf_counter()
    bg_enc_ms = 0.0
    bg_pf_ms = 0.0
    streamed_during_speech = 0

    for idx in range(0, wav.size, step):
        frame = wav[idx : idx + step]
        if realtime_pacing:
            target_t = t_play_start + (idx + frame.size) / SAMPLE_RATE
            wait_s = target_t - time.perf_counter()
            if wait_s > 0:
                time.sleep(wait_s)

        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        stage.broadcast({"type": "audio_frame", "mode": "stream", "rms": round(rms, 4)})

        t_e = time.perf_counter()
        emb = encoder.push_pcm(frame)
        bg_enc_ms += (time.perf_counter() - t_e) * 1000.0
        if emb is not None:
            pf_ms = session.audio_chunk(emb, flush_now=True)
            bg_pf_ms += pf_ms
            streamed_during_speech += int(emb.shape[0])
            stage.broadcast(
                {
                    "type": "kv_progress",
                    "mode": "stream",
                    "tokens": streamed_during_speech,
                    "prefill_ms": round(pf_ms, 1),
                }
            )

    # Exact moment speaker stops:
    t_end_stream = time.perf_counter()
    stage.broadcast({"type": "speech_end", "mode": "stream"})

    tail = encoder.flush()
    if tail is not None:
        session.audio_chunk(tail, flush_now=False)
    session.end_audio_turn()
    stream_tail_flush_ms = (time.perf_counter() - t_end_stream) * 1000.0

    stream_parts: list[str] = []
    stream_ttft_ms: float | None = None
    for piece, st in session.stream_answer(max_tokens=max_tokens):
        if stream_ttft_ms is None:
            stream_ttft_ms = (time.perf_counter() - t_end_stream) * 1000.0
        stream_parts.append(piece)
        stage.broadcast({"type": "token", "mode": "stream", "text": piece, "ttft_ms": stream_ttft_ms})
        if "}" in "".join(stream_parts):
            break

    stream_visual_ms = (time.perf_counter() - t_end_stream) * 1000.0
    stream_ttft_ms = stream_ttft_ms or stream_visual_ms
    stream_raw = "".join(stream_parts).strip()
    stream_cmd = parse_visual_command(stream_raw)

    stage.broadcast(
        {
            "type": "visual_done",
            "mode": "stream",
            "ttft_ms": round(stream_ttft_ms, 1),
            "visual_ready_ms": round(stream_visual_ms, 1),
            "streamed_tokens": streamed_during_speech,
            "total_tokens": encoder.emitted_tokens,
            "encode_ms": round(bg_enc_ms, 1),
            "prefill_ms": round(bg_pf_ms, 1),
            "command": stream_cmd,
        }
    )

    if sd is not None:
        sd.stop()
    time.sleep(pause_between_s)

    # ── RUN B: CLASSIC BATCH (WAIT FOR SILENCE -> ENCODE -> PREFILL -> DECODE) ──
    stage.broadcast({"type": "run_start", "mode": "batch", "expected_tokens": expected_tokens, "clear_stage": True})
    session.reset_to_system()

    if sd is not None:
        sd.play(wav, SAMPLE_RATE, blocking=False)

    t_play_b = time.perf_counter()
    for idx in range(0, wav.size, step):
        frame = wav[idx : idx + step]
        if realtime_pacing:
            target_t = t_play_b + (idx + frame.size) / SAMPLE_RATE
            wait_s = target_t - time.perf_counter()
            if wait_s > 0:
                time.sleep(wait_s)
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        stage.broadcast({"type": "audio_frame", "mode": "batch", "rms": round(rms, 4)})

    # Exact moment speaker stops: NOW batch begins all work!
    t_end_batch = time.perf_counter()
    stage.broadcast({"type": "speech_end", "mode": "batch"})

    embeds_b, n_tok_b = encode_audio_batch(model, processor, wav)
    batch_enc_ms = (time.perf_counter() - t_end_batch) * 1000.0

    t_pf_b = time.perf_counter()
    session.begin_audio_turn()
    session.audio_chunk(embeds_b, flush_now=False)
    session.end_audio_turn()
    batch_pf_ms = (time.perf_counter() - t_pf_b) * 1000.0
    stage.broadcast(
        {"type": "kv_progress", "mode": "batch", "tokens": n_tok_b, "prefill_ms": round(batch_pf_ms, 1)}
    )

    batch_parts: list[str] = []
    batch_ttft_ms: float | None = None
    for piece, st in session.stream_answer(max_tokens=max_tokens):
        if batch_ttft_ms is None:
            batch_ttft_ms = (time.perf_counter() - t_end_batch) * 1000.0
        batch_parts.append(piece)
        stage.broadcast({"type": "token", "mode": "batch", "text": piece, "ttft_ms": batch_ttft_ms})
        if "}" in "".join(batch_parts):
            break

    batch_visual_ms = (time.perf_counter() - t_end_batch) * 1000.0
    batch_ttft_ms = batch_ttft_ms or batch_visual_ms
    batch_raw = "".join(batch_parts).strip()
    batch_cmd = parse_visual_command(batch_raw)

    stage.broadcast(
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
    stage.broadcast(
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
        "model": model_id,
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

    print("\n" + "=" * 68)
    print(f"A/B RESULT ({dur_s:.2f}s audio · {n_tok_b} tokens · {model_id})")
    print(f"  Stream (Left) : TTFT {stream_ttft_ms:6.1f} ms | Visual Ready {stream_visual_ms:6.1f} ms | {stream_raw}")
    print(f"  Batch  (Right): TTFT {batch_ttft_ms:6.1f} ms | Visual Ready {batch_visual_ms:6.1f} ms | {batch_raw}")
    print(f"  Speedup       : {ttft_speedup:.2f}× TTFT | {vis_speedup:.2f}× Visual Ready")
    print("=" * 68)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual Split-Screen A/B Audio Reaction Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--record", action="store_true", help="Record your voice live before A/B race")
    parser.add_argument("--file", default=None, help="WAV file to replay identically in Stream vs Batch")
    parser.add_argument("--play", action="store_true", help="Play audio through speakers during the A/B race")
    parser.add_argument("--fast", action="store_true", help="Skip 1x real-time pacing (measure raw compute speed)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")
    parser.add_argument("--out", default=str(ROOT / "tests/results/visual_ab_latest.json"))
    args = parser.parse_args()

    stage = VisualStageServer(port=args.port)
    url = stage.start()
    print(f"\n🖥️  Visual A/B Stage running at: {url}")

    if not args.no_open:
        import webbrowser
        webbrowser.open(url)

    print(f"Loading {args.model} …")
    model, processor, _ = load_gemma4_audio(args.model)

    wav_path = Path(args.file) if args.file else (ROOT / "logs/demo_voice.wav")
    if args.record or not wav_path.exists():
        wav = record_utterance_from_mic(wav_path)
    else:
        wav = read_wav_16k_mono(str(wav_path))

    result = run_ab_visual_race(
        model,
        processor,
        args.model,
        wav,
        stage,
        play_audio=args.play,
        realtime_pacing=not args.fast,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved JSON telemetry -> {out_path}")

    # Auto-render 300 DPI comparison chart
    try:
        from plot_results import plot_visual_ab
        chart_path = ROOT / "assets/audio_benchmark_results.png"
        plot_visual_ab(result, chart_path)
        print(f"Saved 300 DPI chart  -> {chart_path}")
    except Exception as exc:
        print(f"(Chart skipped: {exc})")

    print(f"\nStage stays open at {url} for screenshots/recording — press Ctrl+C to exit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
