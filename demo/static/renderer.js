/* Canvas, Waveform, Timer & Chart Renderers for mlx-delta-audio */

const konvaStages = {};
let abChart = null;

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function emptyBoard() {
  return { bg: '#f8f9fa', shapes: [], connectors: [], cards: [] };
}

function ensureStage(mode) {
  const el = document.getElementById('stage-' + mode);
  if (!el || typeof Konva === 'undefined') return null;
  const rect = el.getBoundingClientRect();
  const w = Math.max(100, Math.round(rect.width));
  const h = Math.max(100, Math.round(rect.height));

  if (!konvaStages[mode]) {
    const stage = new Konva.Stage({ container: el, width: w, height: h });
    const layer = new Konva.Layer();
    stage.add(layer);
    konvaStages[mode] = { stage, layer };
  } else if (konvaStages[mode].stage.width() !== w || konvaStages[mode].stage.height() !== h) {
    konvaStages[mode].stage.width(w);
    konvaStages[mode].stage.height(h);
  }
  return konvaStages[mode];
}

function drawWave(mode) {
  const c = document.getElementById('wave-' + mode);
  if (!c) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = c.getBoundingClientRect();
  const cw = Math.max(120, Math.round(rect.width * dpr));
  const ch = Math.max(40, Math.round(rect.height * dpr));
  if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch; }

  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);
  const slice = panes[mode].rms.slice(-72);
  const barW = cw / 72;
  const color = mode === 'batch' ? '#6b7280' : '#111827';
  for (let i = 0; i < slice.length; i++) {
    const v = Math.min(1, slice[i] * 7.5);
    const bh = Math.max(2 * dpr, v * (ch - 8 * dpr));
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.22 + 0.78 * v;
    ctx.fillRect(i * barW + dpr, (ch - bh) / 2, Math.max(2 * dpr, barW - 2 * dpr), bh);
  }
  ctx.globalAlpha = 1;
}

function drawStage(mode) {
  const el = document.getElementById('stage-' + mode);
  const cardsEl = document.getElementById('cards-' + mode);
  if (!el || !cardsEl) return;

  const board = panes[mode].board || emptyBoard();
  el.parentElement.style.backgroundColor = board.bg || '#f8f9fa';

  const shapes = board.shapes || [];
  const links = board.connectors || [];
  const cards = board.cards || [];

  const ks = ensureStage(mode);
  if (ks) {
    const { stage, layer } = ks;
    const w = stage.width(), h = stage.height();
    layer.destroyChildren();

    const posByUid = {};
    shapes.forEach(s => {
      const cx = ((s.x ?? 50) / 100) * w;
      const cy = ((s.y ?? 50) / 100) * h;
      const sz = Math.max(44, Math.min(130, s.size ?? 84));
      posByUid[s.uid] = { x: cx, y: cy, r: sz / 2 };
    });

    const linkNodes = [];
    function updateLinks() {
      linkNodes.forEach(({ line, fromUid, toUid }) => {
        const a = posByUid[fromUid], b = posByUid[toUid];
        if (!a || !b) return;
        const dx = b.x - a.x, dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 1;
        const sx = a.x + (dx / dist) * (a.r + 6);
        const sy = a.y + (dy / dist) * (a.r + 6);
        const ex = b.x - (dx / dist) * (b.r + 8);
        const ey = b.y - (dy / dist) * (b.r + 8);
        line.points([sx, sy, ex, ey]);
      });
    }

    links.forEach(lnk => {
      const a = posByUid[lnk.from_uid], b = posByUid[lnk.to_uid];
      if (!a || !b) return;
      const ctor = lnk.arrow ? Konva.Arrow : Konva.Line;
      const line = new ctor({
        points: [a.x, a.y, b.x, b.y],
        stroke: '#111827',
        fill: '#111827',
        strokeWidth: 2.2,
        pointerLength: 9,
        pointerWidth: 8,
        lineCap: 'round',
      });
      layer.add(line);
      linkNodes.push({ line, fromUid: lnk.from_uid, toUid: lnk.to_uid });
    });
    updateLinks();

    shapes.forEach(s => {
      const pt = posByUid[s.uid];
      const sz = pt.r * 2;
      const col = s.color || '#2563eb';
      const group = new Konva.Group({ x: pt.x, y: pt.y, draggable: true });

      let node;
      if (s.shape === 'square') {
        node = new Konva.Rect({ x: -sz / 2, y: -sz / 2, width: sz, height: sz, cornerRadius: 12, fill: col });
      } else if (s.shape === 'triangle') {
        node = new Konva.RegularPolygon({ x: 0, y: 6, sides: 3, radius: sz * 0.62, fill: col });
      } else if (s.shape === 'star') {
        node = new Konva.Star({ x: 0, y: 0, numPoints: 5, innerRadius: sz * 0.26, outerRadius: sz * 0.58, fill: col });
      } else {
        node = new Konva.Circle({ x: 0, y: 0, radius: sz / 2, fill: col });
      }
      group.add(node);

      group.add(new Konva.Text({
        text: '#' + s.id,
        x: -20,
        y: -7,
        width: 40,
        align: 'center',
        fontSize: 12,
        fontStyle: '600',
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
        fill: s.color_name === 'yellow' || s.color_name === 'white' ? '#111827' : '#ffffff',
        opacity: 0.85,
      }));

      const lbl = (s.label || '').trim();
      if (lbl) {
        group.add(new Konva.Text({
          text: lbl,
          x: -100,
          y: sz * 0.58 + 8,
          width: 200,
          align: 'center',
          fontSize: 14,
          fontStyle: '600',
          fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif',
          fill: '#111827',
        }));
      }

      group.on('dragmove', () => {
        posByUid[s.uid].x = group.x();
        posByUid[s.uid].y = group.y();
        updateLinks();
      });
      group.on('dragend', () => {
        s.x = (group.x() / w) * 100;
        s.y = (group.y() / h) * 100;
        api('/api/board/move', { mode, uid: s.uid, x: s.x, y: s.y });
      });
      layer.add(group);
    });
    layer.batchDraw();
  }

  cardsEl.innerHTML = '';
  cards.forEach(cmd => {
    const div = document.createElement('div');
    div.className = 'stage-card';
    if (cmd.action === 'timer') {
      const elapsed = Math.floor((Date.now() - (cmd.started_at_ms || Date.now())) / 1000);
      const sec = Math.max(0, (cmd.seconds ?? 60) - elapsed);
      const mm = String(Math.floor(sec / 60)).padStart(2, '0');
      const ss = String(sec % 60).padStart(2, '0');
      div.innerHTML = `<div class="timer-val">${mm}:${ss}</div><div class="card-sub">${escHtml(cmd.label || 'Timer')}</div>`;
    } else {
      div.innerHTML = `<div class="card-text">${escHtml(cmd.text || cmd.label || '')}</div>`;
    }
    cardsEl.appendChild(div);
  });
}

function renderAbChart(ev) {
  if (typeof Chart === 'undefined') return;
  document.getElementById('ab-chart-wrap').classList.add('visible');
  const ctx = document.getElementById('ab-chart').getContext('2d');
  if (abChart) abChart.destroy();
  const sTtft = Math.round(ev.stream_ttft_ms);
  const bTtft = Math.round(ev.batch_ttft_ms);
  abChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: [
        `Audio-Token Stream (${sTtft} ms)`,
        `Classic Batch (${bTtft} ms)`,
      ],
      datasets: [
        {
          label: `Post-Speech TTFT: Audio Encode + Prefill (ms · ${ev.ttft_speedup.toFixed(1)}× schneller)`,
          data: [sTtft, bTtft],
          backgroundColor: ['#111827', '#9ca3af'],
          borderRadius: 5,
          barThickness: 24,
        },
      ],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'top', align: 'end', labels: { boxWidth: 10, color: '#4b5563', font: { size: 11 } } },
      },
      scales: {
        x: { beginAtZero: true, grid: { color: '#f3f4f6' }, ticks: { color: '#6b7280', font: { size: 11 } } },
        y: { grid: { display: false }, ticks: { color: '#111827', font: { size: 12, weight: '600' } } },
      },
    },
  });
}

function updateTimers() {
  for (const mode of ['live', 'stream', 'batch']) {
    const cardsEl = document.getElementById('cards-' + mode);
    if (!cardsEl) continue;
    const timers = (panes[mode].board.cards || []).filter(i => i.action === 'timer');
    if (!timers.length) continue;
    const nodes = cardsEl.querySelectorAll('.timer-val');
    timers.forEach((cmd, idx) => {
      const n = nodes[idx];
      if (!n) return;
      const elapsed = Math.floor((Date.now() - (cmd.started_at_ms || Date.now())) / 1000);
      const sec = Math.max(0, (cmd.seconds ?? 60) - elapsed);
      n.textContent = `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
    });
  }
}
