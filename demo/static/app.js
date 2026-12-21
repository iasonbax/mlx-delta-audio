/* Studio State, REST Actions, Debug Log View & SSE Event Handler */

const panes = {
  live:   { rms: [], tokens: 0, expected: 120, board: emptyBoard(), swStart: null, swFrozen: null, text: '' },
  stream: { rms: [], tokens: 0, expected: 100, board: emptyBoard(), swStart: null, swFrozen: null, text: '' },
  batch:  { rms: [], tokens: 0, expected: 100, board: emptyBoard(), swStart: null, swFrozen: null, text: '' },
};

let liveActive = false;
let abLiveActive = false;

const EXAMPLE_PROMPTS = [
  '„Male oben links einen roten Kreis, dann oben rechts einen blauen Kreis, verbinde den roten und den blauen Kreis, zeichne unten links ein grünes Quadrat, unten rechts ein gelbes Dreieck und setze in die Mitte einen orangenen Stern.“',
  '„Zeichne oben links einen blauen Kreis — nein, doch lieber einen roten Kreis — dann unten rechts einen blauen Kreis und verbinde beide miteinander.“',
  '„Ändere den roten Kreis auf grün, löse die Verbindung auf und zeichne in die Mitte ein gelbes Quadrat mit Label Fertig.“',
];

function toggleExamples() {
  const panel = document.getElementById('examples-panel');
  if (!panel) return;
  panel.hidden = !panel.hidden;
}

function selectExample(idx) {
  const quoteEl = document.getElementById('script-quote');
  if (quoteEl) quoteEl.textContent = EXAMPLE_PROMPTS[idx] || EXAMPLE_PROMPTS[0];
  EXAMPLE_PROMPTS.forEach((_, i) => {
    const chip = document.getElementById('chip-' + i);
    if (chip) chip.classList.toggle('active', i === idx);
  });
}
selectExample(0);

function switchTab(name) {
  for (const t of ['live', 'ab', 'logs']) {
    document.getElementById('tab-' + t).classList.toggle('active', t === name);
    document.getElementById('view-' + t).classList.toggle('active', t === name);
  }
  if (name === 'live') drawStage('live');
  if (name === 'ab') { drawStage('stream'); drawStage('batch'); }
  if (name === 'logs') refreshLogs();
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
  await api(liveActive ? '/api/live/stop' : '/api/live/start');
}

async function clearLiveCanvas() {
  panes.live.board = emptyBoard();
  drawStage('live');
  await api('/api/live/clear');
}

async function resetSession() {
  await api('/api/live/reset');
  panes.live.board = emptyBoard();
  drawStage('live');
  document.getElementById('live-log').innerHTML = '';
  document.getElementById('live-transcript').textContent = '—';
}

async function sendText(e) {
  e.preventDefault();
  const inp = document.getElementById('live-text-input');
  const txt = inp.value.trim();
  if (!txt) return;
  inp.value = '';
  await api('/api/live/text', { text: txt });
}

async function toggleAbLive() {
  await api(abLiveActive ? '/api/ab/stop' : '/api/ab/start');
}

async function forceAbEnd() {
  await api('/api/ab/flush');
}

async function clearAbCanvases() {
  for (const m of ['stream', 'batch']) {
    panes[m].board = emptyBoard();
    panes[m].rms = [];
    document.getElementById('out-' + m).textContent = '—';
    document.getElementById('sw-' + m).textContent = '0 ms';
    document.getElementById('kv-' + m).style.width = '0%';
    document.getElementById('kv-meta-' + m).textContent = '0 audio tok';
    drawWave(m);
    drawStage(m);
  }
  document.getElementById('speedup-banner').textContent = '—';
  document.getElementById('ab-transcript').textContent = 'Canvas geleert';
  await api('/api/ab/clear');
}

async function refreshLogs() {
  try {
    const res = await fetch('/api/logs');
    const data = await res.json();
    document.getElementById('log-session-path').textContent = data.events_path || '—';
    document.getElementById('footer-right').textContent = 'Log: ' + (data.events_path || 'logs/sessions/');
    const list = document.getElementById('debug-list');
    list.innerHTML = '';
    (data.entries || []).slice().reverse().forEach(entry => list.appendChild(buildDebugEntryNode(entry)));
  } catch (err) {
    console.error('Failed to load logs', err);
  }
}

function buildDebugEntryNode(entry) {
  const div = document.createElement('div');
  div.className = 'debug-entry';
  const copy = { ...entry };
  const ts = copy.ts || '';
  const kind = copy.kind || 'event';
  const clip = copy.clip || '';
  delete copy.ts;
  delete copy.kind;
  delete copy.elapsed_ms;

  let html = `<div class="debug-head"><span class="debug-kind">${escHtml(kind)}</span><span>${escHtml(ts)} · ${entry.elapsed_ms ?? 0} ms</span></div>`;
  if (entry.transcript) {
    html += `<div><strong>Gehört:</strong> „${escHtml(entry.transcript)}“</div>`;
  }
  if (clip && clip.startsWith('clips/')) {
    html += `<audio class="debug-audio" controls preload="none" src="/${escHtml(clip)}"></audio>`;
  }
  html += `<pre class="debug-json">${escHtml(JSON.stringify(copy, null, 2))}</pre>`;
  div.innerHTML = html;
  return div;
}

function prependDebugEntry(entry) {
  const list = document.getElementById('debug-list');
  if (!list) return;
  list.prepend(buildDebugEntryNode(entry));
  while (list.children.length > 150) {
    list.removeChild(list.lastChild);
  }
}

window.addEventListener('resize', () => {
  drawStage('live'); drawStage('stream'); drawStage('batch');
});

function formatFirstVisual(ms) {
  if (typeof ms !== 'number' || isNaN(ms)) return '—';
  if (ms < 0) return `-${(Math.abs(ms) / 1000).toFixed(1)} s (live)`;
  return `+${Math.round(ms)} ms`;
}

const isSnapshot = new URLSearchParams(window.location.search).get('snapshot') === '1';

function tickUI() {
  for (const mode of ['stream', 'batch']) {
    const s = panes[mode];
    if (s.swStart !== null && s.swFrozen === null) {
      document.getElementById('sw-' + mode).textContent = Math.round(performance.now() - s.swStart) + ' ms';
    }
  }
  updateTimers();
  if (!isSnapshot) {
    requestAnimationFrame(tickUI);
  }
}
tickUI();

function handleEvent(ev) {
  if (ev.type === 'init') {
    document.getElementById('model-tag').textContent = `${ev.model} · 25 Hz Causal Audio Tokens`;
    document.getElementById('global-status').textContent = ev.status || 'Bereit';
    if (ev.session_dir) {
      document.getElementById('footer-right').textContent = 'Log: ' + ev.session_dir + '/events.jsonl';
    }
    const urlTab = new URLSearchParams(window.location.search).get('tab');
    if (urlTab && ['live', 'ab', 'logs'].includes(urlTab)) {
      switchTab(urlTab);
    } else if (ev.default_tab) {
      switchTab(ev.default_tab);
    }
  } else if (ev.type === 'debug_log' && ev.entry) {
    prependDebugEntry(ev.entry);
  } else if (ev.type === 'board_sync' && ev.board) {
    panes[ev.mode].board = ev.board;
    drawStage(ev.mode);
  } else if (ev.type === 'live_state') {
    liveActive = ev.active;
    const btn = document.getElementById('btn-live-toggle');
    btn.textContent = liveActive ? 'Mikrofon stoppen' : 'Mikrofon starten';
    btn.className = liveActive ? 'btn recording' : 'btn primary';
    document.getElementById('pill-live').textContent = liveActive ? 'Hört zu (Live Audio Tokens)' : 'Pausiert';
    document.getElementById('global-status').textContent = liveActive ? 'Live aktiv' : 'Bereit';
  } else if (ev.type === 'ab_live_state') {
    abLiveActive = ev.active;
    const btn = document.getElementById('btn-ab-live');
    btn.textContent = abLiveActive ? 'Live A/B stoppen' : 'Live A/B starten';
    btn.className = abLiveActive ? 'btn recording' : 'btn primary';
    document.getElementById('btn-ab-flush').style.display = abLiveActive ? 'inline-block' : 'none';
    document.getElementById('pill-stream').textContent = abLiveActive ? 'Hört live zu…' : 'Bereit';
    document.getElementById('pill-batch').textContent = abLiveActive ? 'Wartet auf Satzende…' : 'Bereit';
    document.getElementById('global-status').textContent = abLiveActive ? 'Live A/B aktiv — sprich einfach los' : 'Bereit';
  } else if (ev.type === 'ab_speech_start') {
    if (ev.board_stream) panes.stream.board = ev.board_stream;
    if (ev.board_batch) panes.batch.board = ev.board_batch;
    for (const m of ['stream', 'batch']) {
      panes[m].tokens = 0;
      panes[m].expected = 100;
      panes[m].swStart = null;
      panes[m].swFrozen = null;
      panes[m].text = '';
      document.getElementById('sw-' + m).textContent = '0 ms';
      document.getElementById('kv-' + m).style.width = '0%';
      document.getElementById('kv-meta-' + m).textContent = '0 audio tok';
      document.getElementById('out-' + m).textContent = '…';
      const firstEl = document.getElementById('m-first-' + m);
      firstEl.textContent = '—';
      firstEl.style.color = '';
      document.getElementById('m-vis-' + m).textContent = '—';
      document.getElementById('m-bg-' + m).textContent = '—';
      drawStage(m);
    }
    document.getElementById('pill-stream').textContent = 'Streamt & zeichnet live…';
    document.getElementById('pill-batch').textContent = 'Puffert Audio (wartet auf Satzende)…';
    document.getElementById('pane-stream').classList.add('active-pane');
    document.getElementById('pane-batch').classList.remove('active-pane');
    document.getElementById('global-status').textContent = 'Sprache erkannt — Stream reagiert live';
  } else if (ev.type === 'visual_preview' && ev.board) {
    const m = ev.mode;
    panes[m].board = ev.board;
    drawStage(m);
    if (m === 'live') {
      document.getElementById('pill-live').textContent = `Live-Vorschau während Sprache (${ev.tokens} tok)`;
    } else if (m === 'stream') {
      document.getElementById('pill-stream').textContent = `Live während Sprache (${ev.tokens} tok)`;
      document.getElementById('out-stream').textContent = ev.raw || '…';
    }
  } else if (ev.type === 'visual_step' && ev.board) {
    const m = ev.mode;
    panes[m].board = ev.board;
    drawStage(m);
    if (m === 'stream' || m === 'batch') {
      document.getElementById('pill-' + m).textContent = `Zeichnet live (${ev.count}. Aktion · ${Math.round(ev.ms)} ms)`;
    }
  } else if (ev.type === 'run_start') {
    switchTab('ab');
    const m = ev.mode;
    panes[m].rms = []; panes[m].tokens = 0; panes[m].expected = ev.expected_tokens || 100;
    panes[m].swStart = null; panes[m].swFrozen = null; panes[m].text = '';
    if (ev.board) panes[m].board = ev.board;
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
    panes[ev.mode].rms.push(ev.rms);
    drawWave(ev.mode);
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
      document.getElementById('pill-' + m).textContent = m === 'stream' ? 'Instant Decode' : 'Encode + Full Prefill…';
    }
  } else if (ev.type === 'token') {
    const m = ev.mode;
    if (m === 'stream' || m === 'batch') {
      panes[m].text += ev.text;
      document.getElementById('out-' + m).textContent = panes[m].text;
      if (ev.ttft_ms !== undefined && panes[m].swFrozen === null) {
        panes[m].swFrozen = ev.ttft_ms;
        document.getElementById('sw-' + m).textContent = Math.round(ev.ttft_ms) + ' ms';
      }
    }
  } else if (ev.type === 'visual_done' && ev.board) {
    const m = ev.mode;
    panes[m].board = ev.board;
    drawStage(m);
    if (m === 'live') {
      document.getElementById('m-live-ttft').textContent = Math.round(ev.ttft_ms) + ' ms';
      document.getElementById('m-live-vis').textContent = Math.round(ev.visual_ready_ms) + ' ms';
      document.getElementById('kv-live').style.width = '0%';
      document.getElementById('kv-meta-live').textContent = `${ev.total_tokens} audio tok`;
      document.getElementById('live-kv-label').textContent = `KV Cache: ${ev.kv_len || 0} tok`;
      document.getElementById('pill-live').textContent = liveActive
        ? `Hört zu · letzte Reaktion ${Math.round(ev.visual_ready_ms)} ms`
        : `Fertig · ${Math.round(ev.visual_ready_ms)} ms`;
      const log = document.getElementById('live-log');
      const div = document.createElement('div');
      div.className = 'turn-item';
      div.id = `turn-item-${ev.turn_id || ''}`;
      div.innerHTML = `<div class="turn-meta"><span>#${ev.turn_id || '?'} ${ev.source || 'Voice'} · ${ev.total_tokens} tok</span><span>TTFT ${Math.round(ev.ttft_ms)}ms · Vis ${Math.round(ev.visual_ready_ms)}ms</span></div><div class="turn-body">${escHtml(ev.raw || '')}</div>`;
      log.prepend(div);
    } else {
      panes[m].swFrozen = ev.ttft_ms;
      document.getElementById('sw-' + m).textContent = Math.round(ev.ttft_ms) + ' ms';
      const firstEl = document.getElementById('m-first-' + m);
      firstEl.textContent = formatFirstVisual(ev.first_visual_ms);
      firstEl.style.color = (ev.first_visual_ms < 0) ? '#15803d' : '';
      const tokSuffix = ev.decode_tokens ? ` (${ev.decode_tokens} tok)` : '';
      document.getElementById('m-vis-' + m).textContent = Math.round(ev.visual_ready_ms) + ' ms' + tokSuffix;
      document.getElementById('m-bg-' + m).textContent = m === 'stream'
        ? `${ev.streamed_tokens} / ${ev.total_tokens} tok`
        : `${Math.round(ev.encode_ms + ev.prefill_ms)} ms`;
      document.getElementById('kv-' + m).style.width = '100%';
      document.getElementById('kv-meta-' + m).textContent = `${ev.total_tokens} audio tok`;
      document.getElementById('pill-' + m).textContent = `Fertig · TTFT ${Math.round(ev.ttft_ms)} ms`;
    }
  } else if (ev.type === 'transcript') {
    if (ev.mode === 'live') {
      document.getElementById('live-transcript').textContent = `„${ev.text}“`;
      const item = document.getElementById(`turn-item-${ev.turn_id || ''}`);
      if (item && ev.text) {
        const p = document.createElement('div');
        p.style.color = '#6b7280';
        p.textContent = `Gehört: „${ev.text}“`;
        item.insertBefore(p, item.children[1]);
      }
    } else {
      document.getElementById('ab-transcript').textContent = `Gehört: „${ev.text}“`;
    }
  } else if (ev.type === 'summary') {
    document.getElementById('pane-stream').classList.remove('active-pane');
    document.getElementById('pane-batch').classList.remove('active-pane');
    document.getElementById('global-status').textContent =
      `Stream ${ev.ttft_speedup.toFixed(1)}× schneller (TTFT)`;
    document.getElementById('speedup-banner').textContent =
      `TTFT ${Math.round(ev.stream_ttft_ms)} ms vs ${Math.round(ev.batch_ttft_ms)} ms (${ev.ttft_speedup.toFixed(1)}×)`;
    renderAbChart(ev);
  }
}

if (isSnapshot) {
  fetch('/api/snapshot')
    .then(r => r.json())
    .then(data => {
      (data.events || []).forEach(handleEvent);
      const urlTab = new URLSearchParams(window.location.search).get('tab');
      if (urlTab && ['live', 'ab', 'logs'].includes(urlTab)) {
        switchTab(urlTab);
      }
    });
} else {
  const es = new EventSource('/events');
  es.onmessage = (e) => handleEvent(JSON.parse(e.data));
}

drawStage('live'); drawStage('stream'); drawStage('batch');
