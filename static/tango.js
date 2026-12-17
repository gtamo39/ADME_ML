// tango.js — Spotfire-style browser for an enumerated library. Drop the SDF, filter, look.
//
// Layout: one ROW per EnCode1 (24), the x axis is the EnCode2 index (32,440), one dot per compound.
// Everything is drawn into ONE canvas, labels and per-row counts included, so "Save view" writes a
// PNG that carries the whole view.
//
// No lag at 498,786 dots comes from three things:
//   * values live in typed arrays, one per field, never in row objects;
//   * a filter pass is a flat loop over a Uint8Array mask, ~20 ms for every filter at once;
//   * the draw has two paths — a per-pixel density pass while the set is huge, and real circles once
//     the filters cut it down, which is when you want to see individual compounds.
// The molblocks are never held: tango_parse.js keeps each record's byte offset and the page reads one
// record back with file.slice() when the pointer lands on its dot.
'use strict';

const $ = (id) => document.getElementById(id);
const ROW_H = 26, PAD_L = 158, PAD_R = 118, PAD_T = 34, PAD_B = 30;
const CIRCLE_LIMIT = 30000;        // at or below this many visible dots, draw real circles
const ROW_FIELD = 'EnCode1', COL_FIELD = 'EnCode2';

let FILE = null;                   // the dropped File; stays open so a molblock can be sliced back
let D = null;                      // {n, cols, start, len} from parseSdf
let MASK = null;                   // Uint8Array(n): 1 = passes every filter
let ROWC = null;                   // Uint32Array(nrows): visible compounds per row
let PICK = null;                   // Int32Array(w*h): record index under each canvas pixel, -1 = none
let NUM = [], CAT = [];            // filter descriptors
let VIS = 0;                       // visible compounds
let ROWS = null, COLS = null;      // the row / column dictionary columns
let RDKIT = null;
let hoverIdx = -1, drawPending = false;

// 24 muted hues, in the Spotfire spirit: distinct but pale enough to read as a band when they overlap
function rowColors(k) {
  const out = [];
  for (let i = 0; i < k; i++) {
    const h = (i * 360 / k + 15) % 360, s = 38 + (i % 3) * 9, l = 68 + (i % 2) * 7;
    out.push(`hsl(${h.toFixed(0)},${s}%,${l}%)`);
  }
  return out;
}
let COLORS = [];

// ---- filters ------------------------------------------------------------------------------
// a numeric filter is a [lo,hi] window over one Float32Array; a categorical one is an allow list.
function buildFilters() {
  NUM = []; CAT = [];
  for (const [name, col] of D.cols) {
    if (col.numeric) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < D.n; i++) { const v = col.num[i]; if (v === v) { if (v < lo) lo = v; if (v > hi) hi = v; } }
      if (!(lo <= hi)) continue;                       // a column of NaN only has nothing to filter on
      NUM.push({ name, col, min: lo, max: hi, lo, hi });
    } else if (col.dict.length > 1 && col.dict.length <= 60) {
      CAT.push({ name, col, on: new Uint8Array(col.dict.length).fill(1) });
    }
  }
  NUM.sort((a, b) => a.name.localeCompare(b.name));
}

// one pass over every row: does it survive every filter? Also counts the survivors per plot row.
function applyFilters() {
  const n = D.n, rows = ROWS.codes, nrows = ROWS.dict.length;
  MASK = MASK || new Uint8Array(n);
  ROWC = new Uint32Array(nrows);
  const active = NUM.filter((f) => f.lo > f.min || f.hi < f.max);
  const cats = CAT.filter((f) => f.on.some((v) => !v));
  let vis = 0;
  for (let i = 0; i < n; i++) {
    let ok = 1;
    for (let k = 0; k < active.length && ok; k++) {
      const v = active[k].col.num[i];
      if (!(v >= active[k].lo && v <= active[k].hi)) ok = 0;
    }
    for (let k = 0; k < cats.length && ok; k++) if (!cats[k].on[cats[k].col.codes[i]]) ok = 0;
    MASK[i] = ok;
    if (ok) { vis++; ROWC[rows[i]]++; }
  }
  VIS = vis;
}

// ---- drawing --------------------------------------------------------------------------------
function drawSoon() {
  if (drawPending) return;
  drawPending = true;
  requestAnimationFrame(() => { drawPending = false; applyFilters(); draw(); renderChips(); });
}

function draw() {
  const cv = $('plot'), ctx = cv.getContext('2d', { willReadFrequently: true });
  const nrows = ROWS.dict.length, ncols = COLS.dict.length;
  const W = cv.width, H = cv.height;
  const px0 = PAD_L, px1 = W - PAD_R, pw = px1 - px0, ph = H - PAD_T - PAD_B;

  ctx.fillStyle = '#fffdf7'; ctx.fillRect(0, 0, W, H);
  if (!PICK || PICK.length !== W * H) PICK = new Int32Array(W * H);
  PICK.fill(-1);

  // plot frame and one alternating band per row
  for (let r = 0; r < nrows; r++) {
    const y = PAD_T + r * (ph / nrows);
    ctx.fillStyle = r % 2 ? '#faf7f0' : '#fffdf7';
    ctx.fillRect(px0, y, pw, ph / nrows);
  }
  ctx.strokeStyle = '#e3ddd0'; ctx.lineWidth = 1;
  ctx.strokeRect(px0 + .5, PAD_T + .5, pw, ph);

  const rowH = ph / nrows, rad = Math.max(2.5, Math.min(7, rowH * 0.34));
  const rows = ROWS.codes, cols = COLS.codes;
  const xs = ncols > 1 ? (pw - 2 * rad) / (ncols - 1) : 0;

  if (VIS <= CIRCLE_LIMIT) {
    // few enough to show one circle per compound, the way Spotfire draws it
    ctx.globalAlpha = 0.75;
    for (let i = 0; i < D.n; i++) {
      if (!MASK[i]) continue;
      const x = px0 + rad + cols[i] * xs, y = PAD_T + rows[i] * rowH + rowH / 2;
      ctx.fillStyle = COLORS[rows[i]];
      ctx.beginPath(); ctx.arc(x, y, rad, 0, 6.2832); ctx.fill();
      stamp(PICK, W, H, x | 0, y | 0, rad | 0, i);
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(43,39,35,.35)'; ctx.lineWidth = .6;
    for (let i = 0; i < D.n; i++) {
      if (!MASK[i]) continue;
      const x = px0 + rad + cols[i] * xs, y = PAD_T + rows[i] * rowH + rowH / 2;
      ctx.beginPath(); ctx.arc(x, y, rad, 0, 6.2832); ctx.stroke();
    }
  } else {
    // too many to draw one by one: accumulate per pixel column, then paint each row as a density band
    const bw = Math.max(1, Math.round(pw));
    const acc = new Uint32Array(nrows * bw);
    for (let i = 0; i < D.n; i++) {
      if (!MASK[i]) continue;
      const bx = Math.min(bw - 1, (cols[i] * (bw - 1) / (ncols - 1)) | 0);
      acc[rows[i] * bw + bx]++;
      const px = px0 + bx, py = (PAD_T + rows[i] * rowH + rowH / 2) | 0;
      PICK[py * W + px] = i;
    }
    let peak = 1;
    for (let k = 0; k < acc.length; k++) if (acc[k] > peak) peak = acc[k];
    const band = Math.max(3, rowH * 0.66);
    for (let r = 0; r < nrows; r++) {
      const y = PAD_T + r * rowH + (rowH - band) / 2;
      ctx.fillStyle = COLORS[r];
      for (let b = 0; b < bw; b++) {
        const c = acc[r * bw + b];
        if (!c) continue;
        ctx.globalAlpha = 0.25 + 0.75 * Math.min(1, Math.log1p(c) / Math.log1p(peak));
        ctx.fillRect(px0 + b, y, 1, band);
      }
    }
    ctx.globalAlpha = 1;
    // widen the pick target so a 1 px column is still easy to hit
    for (let r = 0; r < nrows; r++) {
      const py = (PAD_T + r * rowH + rowH / 2) | 0;
      for (let b = 0; b < bw; b++) {
        const i = PICK[py * W + px0 + b];
        if (i < 0) continue;
        for (let dy = -3; dy <= 3; dy++) {
          const yy = py + dy;
          if (yy > PAD_T && yy < H - PAD_B && PICK[yy * W + px0 + b] < 0) PICK[yy * W + px0 + b] = i;
        }
      }
    }
  }

  // row labels on the left, live counts on the right — both on the canvas, so the PNG carries them
  ctx.font = '12px ui-monospace,Menlo,Consolas,monospace';
  ctx.textBaseline = 'middle';
  for (let r = 0; r < nrows; r++) {
    const y = PAD_T + r * rowH + rowH / 2;
    ctx.fillStyle = '#2b2723'; ctx.textAlign = 'right';
    ctx.fillText(ROWS.dict[r], px0 - 10, y);
    ctx.fillStyle = COLORS[r]; ctx.fillRect(px0 - 6, y - 4, 4, 8);
    const c = ROWC[r];
    ctx.fillStyle = c ? '#2b2723' : '#b9b2a6'; ctx.textAlign = 'left';
    ctx.font = c ? 'bold 12px ui-monospace,Menlo,Consolas,monospace' : '12px ui-monospace,Menlo,Consolas,monospace';
    ctx.fillText(c.toLocaleString(), px1 + 10, y);
    ctx.font = '12px ui-monospace,Menlo,Consolas,monospace';
  }
  ctx.textAlign = 'left'; ctx.fillStyle = '#6f675c'; ctx.font = '11px ui-monospace,Menlo,Consolas,monospace';
  ctx.fillText(ROW_FIELD, 8, PAD_T - 16);
  ctx.fillText('compounds', px1 + 10, PAD_T - 16);
  ctx.textAlign = 'center';
  ctx.fillText(`${COL_FIELD}  (${COLS.dict.length.toLocaleString()} values)`, (px0 + px1) / 2, H - 10);
  ctx.textAlign = 'left'; ctx.fillStyle = '#2b2723'; ctx.font = '13px ui-monospace,Menlo,Consolas,monospace';
  ctx.fillText(`${VIS.toLocaleString()} of ${D.n.toLocaleString()} compounds`, 8, 14);
  $('count').textContent = `${VIS.toLocaleString()} of ${D.n.toLocaleString()} rows`;
}

// mark a disc in the pick buffer so the hover test is a single array read
function stamp(pick, W, H, cx, cy, r, i) {
  const rr = Math.max(2, r);
  for (let dy = -rr; dy <= rr; dy++) {
    const y = cy + dy;
    if (y < 0 || y >= H) continue;
    const dx = Math.floor(Math.sqrt(rr * rr - dy * dy));
    for (let x = cx - dx; x <= cx + dx; x++) if (x >= 0 && x < W) pick[y * W + x] = i;
  }
}

// ---- hover panel ------------------------------------------------------------------------------
let hoverSeq = 0;
const PEEK_SKIP = new Set(['compound', 'RSN', 'Comments']);   // long free text; it overran the box

// read ONE record back out of the dropped file and show its structure and values.
async function showHover(i) {
  const seq = ++hoverSeq;
  const box = $('peek');
  const vals = [];
  for (const [name, col] of D.cols) {
    if (PEEK_SKIP.has(name)) continue;
    const v = col.numeric ? col.num[i] : col.dict[col.codes[i]];
    if (v === '' || v === undefined || (typeof v === 'number' && Number.isNaN(v))) continue;
    vals.push(`<div class="pk"><i>${name}</i><b>${typeof v === 'number' ? (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3)) : String(v)}</b></div>`);
  }
  box.innerHTML = `<div class="peekmol" id="peekmol">reading record…</div><div class="peektab">${vals.join('')}</div>`;
  box.style.display = 'block';
  const text = await FILE.slice(D.start[i], D.start[i] + D.len[i]).text();
  if (seq !== hoverSeq) return;                                  // the pointer already moved on
  let svg = '<span class="dim">no structure</span>';
  if (RDKIT) {
    let mol = null;
    try {
      mol = RDKIT.get_mol(text.slice(0, text.indexOf('M  END') + 6));
      if (mol && mol.is_valid()) svg = mol.get_svg_with_highlights(JSON.stringify({ width: 240, height: 180, backgroundColour: [0, 0, 0, 0] }));
    } catch (e) { svg = '<span class="dim">unreadable molblock</span>'; }
    if (mol) mol.delete();
  }
  const el = $('peekmol');
  if (el) el.innerHTML = svg;
}

// ---- filter panel ------------------------------------------------------------------------------
const fmt = (v) => (Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(3));

// the scoring run writes a _pred and a _confidence per model; every other numeric is a descriptor
const NGROUPS = ['PhysChem', 'ML predictions', 'ML confidences'];
const ngroup = (name) => (/_pred$/.test(name) ? 'ML predictions'
                        : /_confidence$/.test(name) ? 'ML confidences' : 'PhysChem');

function renderPanel() {
  const q = $('search').value.trim().toLowerCase();
  const hit = (s) => !q || s.toLowerCase().includes(q);
  const cat = CAT.filter((f) => hit(f.name)).map((f, ci) => `
    <div class="fblock">
      <div class="fname">${f.name}</div>
      <div class="chks">${f.col.dict.map((d, k) =>
        `<label><input type="checkbox" data-c="${CAT.indexOf(f)}" data-k="${k}"${f.on[k] ? ' checked' : ''}>${d || '(blank)'}</label>`).join('')}</div>
    </div>`).join('');
  const slider = (f) => {
    const i = NUM.indexOf(f), span = f.max - f.min || 1;
    const a = ((f.lo - f.min) / span) * 100, b = ((f.hi - f.min) / span) * 100;
    return `
    <div class="fblock">
      <div class="fname">${f.name}</div>
      <div class="frow"><span class="lo">${fmt(f.lo)}</span><span class="hi">${fmt(f.hi)}</span></div>
      <div class="slider">
        <div class="track"></div><div class="fill" style="left:${a}%;right:${100 - b}%"></div>
        <input type="range" class="r lo" data-i="${i}" min="0" max="1000" step="1" value="${Math.round(a * 10)}">
        <input type="range" class="r hi" data-i="${i}" min="0" max="1000" step="1" value="${Math.round(b * 10)}">
      </div>
    </div>`;
  };
  const head = (t, n) => (n ? `<div class="fgroup">${t}<b>${n}</b></div>` : '');
  $('filters').innerHTML = head('Library', CAT.filter((f) => hit(f.name)).length) + cat
    + NGROUPS.map((g) => {
        const fs = NUM.filter((f) => hit(f.name) && ngroup(f.name) === g);
        return head(g, fs.length) + fs.map(slider).join('');
      }).join('');

  $('filters').querySelectorAll('input[type=checkbox]').forEach((el) => el.addEventListener('change', () => {
    CAT[+el.dataset.c].on[+el.dataset.k] = el.checked ? 1 : 0;
    drawSoon();
  }));
  $('filters').querySelectorAll('input.r').forEach((el) => el.addEventListener('input', () => {
    const f = NUM[+el.dataset.i], span = f.max - f.min || 1;
    const block = el.closest('.fblock');
    const loEl = block.querySelector('input.lo'), hiEl = block.querySelector('input.hi');
    let a = +loEl.value, b = +hiEl.value;
    if (a > b) { if (el.classList.contains('lo')) a = b; else b = a; loEl.value = a; hiEl.value = b; }
    f.lo = f.min + (a / 1000) * span;
    f.hi = f.min + (b / 1000) * span;
    block.querySelector('span.lo').textContent = fmt(f.lo);
    block.querySelector('span.hi').textContent = fmt(f.hi);
    block.querySelector('.fill').style.left = (a / 10) + '%';
    block.querySelector('.fill').style.right = (100 - b / 10) + '%';
    drawSoon();
  }));
}

// Write every record the filters keep back out as an SDF. The bytes are sliced straight from the
// dropped file, so the molblocks and the data fields come back exactly as they went in. Neighbouring
// records merge into one run, which keeps the Blob to a few parts instead of half a million.
function saveSdf() {
  if (!FILE || !D) return;
  applyFilters();                  // a queued redraw could leave MASK a filter behind the sliders
  const parts = [];
  let from = -1, to = -1, n = 0;
  for (let i = 0; i < D.n; i++) {
    if (!MASK[i]) continue;
    n++;
    const a = D.start[i], b = a + D.len[i];
    if (from < 0) { from = a; to = b; }
    else if (a === to) { to = b; }
    else { parts.push(FILE.slice(from, to)); from = a; to = b; }
  }
  if (from >= 0) parts.push(FILE.slice(from, to));
  if (!n) { $('status').textContent = 'no compound passes the filters — nothing to save'; return; }
  console.assert(n === VIS, `export ${n} != on-screen ${VIS}`);
  const el = document.createElement('a');
  el.href = URL.createObjectURL(new Blob(parts, { type: 'chemical/x-mdl-sdfile' }));
  el.download = `Tango_selection_${n}.sdf`;
  el.click();
  setTimeout(() => URL.revokeObjectURL(el.href), 4000);
  $('status').textContent = `wrote ${n.toLocaleString()} of ${D.n.toLocaleString()} compounds`
    + ` — the ${VIS.toLocaleString()} now on screen, from ${parts.length.toLocaleString()} run(s)`;
}

// the Spotfire-style summary of what is actually narrowed, each one removable
function renderChips() {
  const items = [];
  NUM.forEach((f, i) => { if (f.lo > f.min || f.hi < f.max) items.push(`<div class="chip">${f.name}: ${fmt(f.lo)} … ${fmt(f.hi)}<button data-n="${i}">✕</button></div>`); });
  CAT.forEach((f, i) => { if (f.on.some((v) => !v)) items.push(`<div class="chip">${f.name}: ${f.on.reduce((s, v) => s + v, 0)} of ${f.on.length}<button data-c="${i}">✕</button></div>`); });
  $('chipcount').textContent = items.length ? `${items.length} filter${items.length > 1 ? 's' : ''} changed` : 'no filter changed';
  $('chips').innerHTML = items.join('');
  $('chips').querySelectorAll('button').forEach((el) => el.addEventListener('click', () => {
    if (el.dataset.n != null) { const f = NUM[+el.dataset.n]; f.lo = f.min; f.hi = f.max; }
    else { CAT[+el.dataset.c].on.fill(1); }
    renderPanel(); drawSoon();
  }));
}

// ---- load ---------------------------------------------------------------------------------------
async function load(file) {
  if (!file) return;
  FILE = file;
  $('drop').classList.add('busy');
  const t0 = performance.now();
  try {
    D = await parseSdf(file, (b, t, rows) => {
      $('progfill').style.width = Math.round(100 * b / t) + '%';
      $('status').textContent = `${rows.toLocaleString()} records · ${(b / 1e9).toFixed(2)} of ${(t / 1e9).toFixed(2)} GB`;
    });
    ROWS = D.cols.get(ROW_FIELD); COLS = D.cols.get(COL_FIELD);
    if (!ROWS || !COLS) throw new Error(`the SDF has no <${ROW_FIELD}> / <${COL_FIELD}> field`);
    if (ROWS.numeric || COLS.numeric) throw new Error(`${ROW_FIELD} and ${COL_FIELD} must be categorical`);
    COLORS = rowColors(ROWS.dict.length);
    buildFilters();
    $('app').style.display = '';
    sizeCanvas();
    renderPanel(); drawSoon();
    $('status').textContent = `${D.n.toLocaleString()} compounds · ${D.cols.size} fields · ${ROWS.dict.length} ${ROW_FIELD} × `
      + `${COLS.dict.length.toLocaleString()} ${COL_FIELD} · read in ${((performance.now() - t0) / 1000).toFixed(1)}s`;
  } catch (e) {
    $('status').textContent = 'could not read that SDF: ' + e.message;
  }
  $('drop').classList.remove('busy');
  $('progfill').style.width = '0%';
}

function sizeCanvas() {
  const cv = $('plot'), box = $('plotwrap');
  cv.width = Math.max(900, box.clientWidth - 2);
  cv.height = PAD_T + PAD_B + ROWS.dict.length * ROW_H;
  cv.style.width = cv.width + 'px'; cv.style.height = cv.height + 'px';
}

function wire() {
  const drop = $('drop'), fi = $('file');
  drop.addEventListener('click', () => fi.click());
  fi.addEventListener('change', () => load(fi.files[0]));
  ['dragenter', 'dragover'].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove('drag'); }));
  drop.addEventListener('drop', (ev) => load(ev.dataTransfer.files[0]));
  document.body.addEventListener('dragover', (e) => e.preventDefault());
  document.body.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) load(e.dataTransfer.files[0]); });

  $('search').addEventListener('input', renderPanel);
  $('reset').addEventListener('click', () => { NUM.forEach((f) => { f.lo = f.min; f.hi = f.max; }); CAT.forEach((f) => f.on.fill(1)); renderPanel(); drawSoon(); });
  $('savesdf').addEventListener('click', saveSdf);
  $('savepng').addEventListener('click', () => {
    $('plot').toBlob((b) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(b); a.download = 'SpotFire_Tango.png'; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    });
  });

  const cv = $('plot');
  cv.addEventListener('mousemove', (e) => {
    if (!PICK) return;
    const r = cv.getBoundingClientRect();
    const x = Math.round((e.clientX - r.left) * cv.width / r.width);
    const y = Math.round((e.clientY - r.top) * cv.height / r.height);
    const i = (x >= 0 && x < cv.width && y >= 0 && y < cv.height) ? PICK[y * cv.width + x] : -1;
    if (i === hoverIdx) { place(e); return; }
    hoverIdx = i;
    if (i < 0) { $('peek').style.display = 'none'; hoverSeq++; return; }
    place(e); showHover(i);
  });
  cv.addEventListener('mouseleave', () => { hoverIdx = -1; hoverSeq++; $('peek').style.display = 'none'; });
  const place = (e) => {
    const p = $('peek');
    p.style.left = Math.min(e.clientX + 16, innerWidth - p.offsetWidth - 10) + 'px';
    p.style.top = Math.min(e.clientY + 16, innerHeight - p.offsetHeight - 10) + 'px';
  };
  addEventListener('resize', () => { if (D) { sizeCanvas(); drawSoon(); } });
}

wire();
(async () => {
  try {
    const bin = Uint8Array.from(atob(window.__RDKIT_WASM_B64), (c) => c.charCodeAt(0));
    RDKIT = await initRDKitModule({ wasmBinary: bin });
    delete window.__RDKIT_WASM_B64;
  } catch (e) { /* values still work; the hover panel just shows no structure */ }
  $('status').textContent = (RDKIT ? 'RDKit ready · ' : '') + 'drop the enumeration SDF';
})();
