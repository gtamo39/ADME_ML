// app.js — static predictions viewer. Reads a predictions CSV in the browser, draws the same grid the
// interactive webapp draws, and never sends a byte anywhere. Ported from webapp/static/app.js; the
// colour maths, the MPO scope and the filter semantics are identical, so a cell means the same thing.
//
// The difference is scale. The enumeration CSV is ~500k rows, so rows live in typed arrays, the grid
// renders only the visible slice, and a structure is drawn by RDKit.js the first time it is shown.
'use strict';

const $ = (id) => document.getElementById(id);
const ROW_H = 101;              // must match `table.grid tbody tr{height}` in index.html
const OVERSCAN = 6;             // rows drawn above and below the window, so a fast scroll stays filled
const SVG_CACHE_MAX = 4000;     // drawn structures kept; beyond this the oldest are dropped
// A browser refuses to lay out an element taller than ~33.5M px, and 500k rows need 50.5M. Past the
// cap the last rows become unreachable, so above MAX_SCROLL_PX the scrollbar is COMPRESSED: its range
// maps proportionally onto the row range instead of 1 px per px. One wheel notch then moves several
// rows, which is what a half-million-row list needs anyway.
const MAX_SCROLL_PX = 8e6;

let RDKIT = null;               // the RDKit.js module, once the wasm is up
let COLS = [];                  // grid columns [{key,label,unit,cutoff,favorable,transform,color_slope,kind}]
let N = 0;                      // rows in the file
let CID = [], SMI = [];         // compound id and SMILES per row
let VAL = {}, CONF = {};        // key -> Float32Array(N) of value / confidence
let MPO = null;                 // Float32Array(N) or null when no formula is applied
let IDX = new Int32Array(0);    // row indices the filter lets through, in sort order
let SORT = { key: null, dir: 1 };
let FILTERS = [], FILTER_MODE = 'all';
let HIDDEN = new Set();
let PAL = null, SHARP = 4, BLEND = 20, SHAPE = 'curved';
const SHARP_DEFAULT = 4, BLEND_DEFAULT = 20;
const SVGS = new Map();         // row index -> grid svg string (insertion-ordered, so it doubles as LRU)

// ---- colour helpers (identical to webapp/static/app.js) ----------------------
const hexToRgb = (h) => { const n = parseInt(String(h).replace('#', ''), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; };

// confidence -> diverging gradient centred at split: azure above, ember below, paler near the split.
function confColor(c, pal) {
  if (c == null || !isFinite(c)) return '#f6f3ec';
  const split = pal.split, base = c > split ? pal.azure : pal.ember;
  const t = c > split ? (c - split) / (1 - split) : (split - c) / split;
  const a = 0.18 + 0.82 * Math.min(1, Math.max(0, t));
  const [r, g, b] = hexToRgb(base);
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

// per-endpoint transform into the modelling space where the cutoffs live.
function toModel(tf, v) {
  if (v == null || !isFinite(v)) return NaN;
  if (tf === 'log10') return Math.log10(v);
  if (tf === 'logit_pct') return Math.log10(v / (100 - v));
  return v;
}

// where a predicted value sits on the favorable axis: 0 = clearly bad, 0.5 = at the cutoff, 1 = good.
function gradPos(col, v) {
  if (v == null || !isFinite(v) || col.cutoff == null || !col.favorable) return null;
  const x = toModel(col.transform, v), cut = toModel(col.transform, col.cutoff);
  if (!isFinite(x) || !isFinite(cut)) return null;
  const sign = (col.favorable === '>=' || col.favorable === '>') ? 1 : -1;
  const t = 1 / (1 + Math.exp(-sign * (col.color_slope == null ? 2 : col.color_slope) * SHARP * (x - cut)));
  return isFinite(t) ? t : null;
}

// predicted value -> diverging fade: pale at the cutoff, saturating toward favorable or unfavorable.
function predColor(t, pal) {
  if (t == null) return '#eee8db';
  const [r, g, b] = hexToRgb(t >= 0.5 ? pal.fav : pal.unfav);
  const a = 0.10 + 0.80 * Math.min(1, Math.abs(t - 0.5) * 2);
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

function mpoColor(v, pal) {
  if (v == null || !isFinite(v)) return '#f6f3ec';
  const t = Math.min(1, Math.max(0, v));
  const [r, g, b] = hexToRgb(pal.fav);
  return `rgba(${r},${g},${b},${(0.12 + 0.78 * t).toFixed(3)})`;
}

// compact numeric formatting across the wide ADME range (uM in the thousands down to logD ~1).
function fmt(v) {
  if (v == null || !isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---- CSV reading -------------------------------------------------------------

// split one CSV line, honouring double quotes and doubled quotes inside them.
function splitLine(line) {
  if (line.indexOf('"') < 0) return line.split(',');
  const out = []; let cur = '', q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) {
      if (ch === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; }
      else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === ',') { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

// grow a Float32Array by doubling; typed arrays cannot push, and 500k x 26 columns must not be objects.
function grow(arr, need) {
  if (need <= arr.length) return arr;
  let cap = arr.length || 65536;
  while (cap < need) cap *= 2;
  const next = new Float32Array(cap);
  next.set(arr);
  return next;
}

// build the column list from the header: every <key>_pred that also has a <key>_confidence.
function columnsFromHeader(head) {
  const pos = Object.fromEntries(head.map((h, i) => [h, i]));
  const meta = window.MODELS_META.meta, order = window.MODELS_META.order;
  const keys = head.filter((h) => h.endsWith('_pred') && pos[h.replace(/_pred$/, '_confidence')] != null)
                   .map((h) => h.replace(/_pred$/, ''));
  // config order first, then any column the config does not know, in file order
  const ranked = [...order.filter((k) => keys.includes(k)), ...keys.filter((k) => !order.includes(k))];
  return {
    pos,
    cols: ranked.map((k) => Object.assign(
      { key: k, label: k, unit: null, cutoff: null, favorable: null, transform: 'identity',
        color_slope: 2, kind: 'regression' }, meta[k] || {})),
  };
}

// stream the file, parse into typed arrays, and report progress by bytes read.
async function readCsv(file) {
  const t0 = performance.now();
  const reader = file.stream().pipeThrough(new TextDecodeStreamSafe()).getReader();
  let buf = '', head = null, pos = null, n = 0, bytes = 0, last = 0;
  CID = []; SMI = []; VAL = {}; CONF = {}; MPO = null; SVGS.clear();

  for (;;) {
    const { value, done } = await reader.read();
    if (value) { buf += value; bytes += value.length; }
    let nl, from = 0;
    while ((nl = buf.indexOf('\n', from)) >= 0) {
      let line = buf.slice(from, nl);
      from = nl + 1;
      if (line.endsWith('\r')) line = line.slice(0, -1);
      if (!line) continue;
      if (head === null) {
        head = splitLine(line).map((h) => h.trim());
        const built = columnsFromHeader(head);
        pos = built.pos; COLS = built.cols;
        if (!COLS.length) throw new Error('no <key>_pred / <key>_confidence column pair in the header');
        if (pos.smiles == null) throw new Error('the header has no `smiles` column');
        for (const c of COLS) { VAL[c.key] = new Float32Array(0); CONF[c.key] = new Float32Array(0); }
        continue;
      }
      const f = splitLine(line);
      CID.push(pos.compound == null ? String(n) : f[pos.compound]);
      SMI.push(f[pos.smiles]);
      for (const c of COLS) {
        VAL[c.key] = grow(VAL[c.key], n + 1);
        CONF[c.key] = grow(CONF[c.key], n + 1);
        const v = parseFloat(f[pos[c.key + '_pred']]), q = parseFloat(f[pos[c.key + '_confidence']]);
        VAL[c.key][n] = isFinite(v) ? v : NaN;
        CONF[c.key][n] = isFinite(q) ? q : NaN;
      }
      n++;
      if (n - last >= 20000) { last = n; setProgress(bytes, file.size, `${n.toLocaleString()} rows`); await new Promise((r) => setTimeout(r)); }
    }
    buf = buf.slice(from);
    if (done) break;
  }
  N = n;
  for (const c of COLS) { VAL[c.key] = VAL[c.key].subarray(0, N); CONF[c.key] = CONF[c.key].subarray(0, N); }
  return ((performance.now() - t0) / 1000).toFixed(1);
}

// TextDecoderStream is not in every browser build; fall back to a decoder in a TransformStream.
function TextDecodeStreamSafe() {
  if (typeof TextDecoderStream === 'function') return new TextDecoderStream();
  const dec = new TextDecoder();
  return new TransformStream({ transform(chunk, ctrl) { ctrl.enqueue(dec.decode(chunk, { stream: true })); } });
}

// ---- MPO (same scope and semantics as the webapp) -----------------------------
const byKey = () => Object.fromEntries(COLS.map((c) => [c.key, c]));

function compileMPO(expr) {
  if (/=>|\bfunction\b|`|\bwindow\b|\bdocument\b|\bfetch\b|\bthis\b/.test(expr))
    throw new Error('disallowed token in formula');
  const f = new Function('S', 'with (S) { return (' + expr + '); }');
  const map = byKey();
  const desirability = function (ep, center, slope) {
    const c = map[ep];
    if (!c || c.favorable == null) return NaN;
    const cut = (center == null ? c.cutoff : center);
    if (cut == null) return NaN;
    const sign = (c.favorable === '>=' || c.favorable === '>') ? 1 : -1;
    const s = (slope == null ? 2 : slope);
    return 1 / (1 + Math.exp(-sign * s * (toModel(c.transform, this._v[ep]) - toModel(c.transform, cut))));
  };
  return (i) => {
    const scope = { _v: {} };
    for (const c of COLS) { scope[c.key] = VAL[c.key][i]; scope._v[c.key] = VAL[c.key][i]; }
    scope.d = desirability.bind(scope);
    scope.c = (ep) => (CONF[ep] ? CONF[ep][i] : NaN);
    scope.sigmoid = (x, center, slope) => (typeof x === 'string')
      ? desirability.call(scope, x, center, slope)
      : 1 / (1 + Math.exp(-(slope == null ? 1 : slope) * (x - (center || 0))));
    scope.mean = (...a) => a.reduce((s, x) => s + x, 0) / a.length;
    scope.clamp = (x, lo, hi) => Math.min(hi == null ? 1 : hi, Math.max(lo == null ? 0 : lo, x));
    Object.assign(scope, { min: Math.min, max: Math.max, exp: Math.exp, log: Math.log, abs: Math.abs, pow: Math.pow });
    const val = f(scope);
    return (typeof val === 'number' && isFinite(val)) ? val : NaN;
  };
}

// run the formula over every row; a bad expression leaves the previous MPO untouched.
function recomputeMPO() {
  const expr = $('mpo').value.trim();
  if (!expr) { MPO = null; $('mpostatus').textContent = ''; $('mpostatus').className = 'mpostatus'; return true; }
  let f;
  try { f = compileMPO(expr); } catch (e) { setMpoErr(e.message); return false; }
  const out = new Float32Array(N);
  try { for (let i = 0; i < N; i++) out[i] = f(i); } catch (e) { setMpoErr(e.message); return false; }
  MPO = out;
  $('mpostatus').textContent = '✓ applied to ' + N.toLocaleString() + ' rows';
  $('mpostatus').className = 'mpostatus ok';
  return true;
}
const setMpoErr = (m) => { $('mpostatus').textContent = '✗ ' + m; $('mpostatus').className = 'mpostatus err'; };

// ---- filters ------------------------------------------------------------------
const OPS = { '>': (a, b) => a > b, '>=': (a, b) => a >= b, '<': (a, b) => a < b,
              '<=': (a, b) => a <= b, '=': (a, b) => a === b, '≠': (a, b) => a !== b };
const newTerm = () => ({ field: '', op: '>', value: '' });

function filterFields() {
  return [{ v: 'mpo', t: 'MPO' },
          ...COLS.map((c) => ({ v: c.key, t: (c.label || c.key) + (c.unit ? ` (${c.unit})` : '') })),
          ...COLS.map((c) => ({ v: c.key + '_conf', t: c.key + '_conf (confidence)' }))];
}

// numeric value of one filter field on row i.
function fieldValue(i, f) {
  if (f === 'mpo') return MPO ? MPO[i] : NaN;
  if (VAL[f]) return VAL[f][i];
  const k = f.replace(/_conf$/, '');
  return CONF[k] ? CONF[k][i] : NaN;
}

const activeTerms = () => FILTERS.filter((t) => t.field && OPS[t.op] && t.value !== '' && isFinite(parseFloat(t.value)));

function passRow(i, terms) {
  if (!terms.length) return true;
  const test = (t) => { const v = fieldValue(i, t.field); return isFinite(v) && OPS[t.op](v, parseFloat(t.value)); };
  return FILTER_MODE === 'any' ? terms.some(test) : terms.every(test);
}

// rebuild IDX from the filter terms, then re-apply the active sort.
function applyFilters() {
  const terms = activeTerms();
  const keep = new Int32Array(N);
  let m = 0;
  for (let i = 0; i < N; i++) if (passRow(i, terms)) keep[m++] = i;
  IDX = keep.subarray(0, m);
  const el = $('filterstatus');
  if (!terms.length) { el.textContent = N ? `no filter · ${N.toLocaleString()} rows` : ''; el.className = 'filterstatus'; }
  else { el.textContent = `${terms.length} term${terms.length > 1 ? 's' : ''} · ${m.toLocaleString()} of ${N.toLocaleString()} rows`; el.className = 'filterstatus on'; }
  sortIdx();
}

function renderFilters() {
  const opts = filterFields();
  $('filterrows').innerHTML = FILTERS.map((t, i) => `
      <div class="term">
        <select class="fld" data-i="${i}">
          <option value="">(select a property)</option>
          ${opts.map((o) => `<option value="${o.v}"${o.v === t.field ? ' selected' : ''}>${esc(o.t)}</option>`).join('')}
        </select>
        <select class="op" data-i="${i}">
          ${Object.keys(OPS).map((o) => `<option${o === t.op ? ' selected' : ''}>${o}</option>`).join('')}
        </select>
        <input class="val" data-i="${i}" type="number" step="any" placeholder="value" value="${t.value}">
        <button class="lnk rm" data-i="${i}">&#8854; Remove term</button>
      </div>`).join('');
  $('filterrows').querySelectorAll('select.fld').forEach((el) => el.addEventListener('change', () => {
    FILTERS[+el.dataset.i].field = el.value; applyFilters(); drawGrid();
  }));
  $('filterrows').querySelectorAll('select.op').forEach((el) => el.addEventListener('change', () => {
    FILTERS[+el.dataset.i].op = el.value; applyFilters(); drawGrid();
  }));
  let timer = null;
  $('filterrows').querySelectorAll('input.val').forEach((el) => el.addEventListener('input', () => {
    FILTERS[+el.dataset.i].value = el.value;
    el.classList.toggle('err', el.value !== '' && !isFinite(parseFloat(el.value)));
    clearTimeout(timer); timer = setTimeout(() => { applyFilters(); drawGrid(); }, 200);
  }));
  $('filterrows').querySelectorAll('button.rm').forEach((el) => el.addEventListener('click', () => {
    FILTERS.splice(+el.dataset.i, 1);
    if (!FILTERS.length) FILTERS.push(newTerm());
    renderFilters(); applyFilters(); drawGrid();
  }));
}

// ---- sort ----------------------------------------------------------------------
function sortIdx() {
  if (!SORT.key) return;
  const k = SORT.key, dir = SORT.dir;
  if (k === 'compound') {
    const arr = Array.from(IDX).sort((a, b) => {
      const x = String(CID[a]).toLowerCase(), y = String(CID[b]).toLowerCase();
      return x < y ? -dir : x > y ? dir : 0;
    });
    IDX = Int32Array.from(arr);
    return;
  }
  const src = k === 'mpo' ? MPO : VAL[k];
  if (!src) return;
  // blanks always sink to the bottom, whichever way the column is sorted
  IDX = Int32Array.from(Array.from(IDX).sort((a, b) => {
    const x = src[a], y = src[b], nx = !isFinite(x), ny = !isFinite(y);
    if (nx && ny) return 0; if (nx) return 1; if (ny) return -1;
    return x < y ? -dir : x > y ? dir : 0;
  }));
}

function onSort(key) {
  SORT.dir = (SORT.key === key) ? -SORT.dir : (key === 'compound' ? 1 : -1);
  SORT.key = key;
  sortIdx(); drawGrid();
}

// ---- structure drawing ----------------------------------------------------------

// draw one SMILES with RDKit.js; '' when it does not parse. Cached, because scrolling revisits rows.
function svgFor(i, width, height, thin) {
  if (!thin && SVGS.has(i)) return SVGS.get(i);
  if (!RDKIT) return '';
  let out = '';
  let mol = null;
  try {
    mol = RDKIT.get_mol(String(SMI[i]));
    if (mol && mol.is_valid()) {
      const d = { width, height, backgroundColour: [0, 0, 0, 0] };
      if (thin) { d.bondLineWidth = 1.2; d.scaleBondWidth = false; }
      out = mol.get_svg_with_highlights(JSON.stringify(d));
    }
  } catch (e) { out = ''; }
  if (mol) mol.delete();
  if (!thin) {
    SVGS.set(i, out);
    if (SVGS.size > SVG_CACHE_MAX) SVGS.delete(SVGS.keys().next().value);
  }
  return out;
}

// ---- grid -----------------------------------------------------------------------
const shown = (k) => !HIDDEN.has(k);
const META_COLS = [{ k: 'struct', t: 'Structure' }, { k: 'compound', t: 'Compound' }, { k: 'mpo', t: 'MPO' }];

function renderHeader() {
  const cut = (c) => c.cutoff == null ? '' : `${c.favorable || ''} ${c.cutoff}`;
  const arrow = (k) => `<span class="ar">${SORT.key === k ? (SORT.dir > 0 ? '▲' : '▼') : ''}</span>`;
  const th = [], cg = [];
  if (shown('struct')) { th.push('<th>Structure</th>'); cg.push('<col style="width:168px">'); }
  if (shown('compound')) { th.push(`<th data-k="compound" class="sortable">Compound${arrow('compound')}</th>`); cg.push('<col style="width:150px">'); }
  if (shown('mpo')) { th.push(`<th data-k="mpo" class="sortable">MPO${arrow('mpo')}</th>`); cg.push('<col style="width:74px">'); }
  for (const c of COLS) {
    if (!shown(c.key)) continue;
    th.push(`<th data-k="${c.key}" class="sortable">${esc(c.label || c.key)}${arrow(c.key)}` +
            `<span class="u">${esc(c.unit || '')}${cut(c) ? ' · ' + esc(cut(c)) : ''}</span></th>`);
    cg.push('<col style="width:104px">');
  }
  const grid = $('grid');
  const old = grid.querySelector('colgroup');
  if (old) old.remove();
  grid.insertAdjacentHTML('afterbegin', `<colgroup>${cg.join('')}</colgroup>`);
  grid.querySelector('thead').innerHTML = `<tr>${th.join('')}</tr>`;
  grid.querySelectorAll('th.sortable').forEach((el) => el.addEventListener('click', () => onSort(el.dataset.k)));
}

function epCell(i, c, pal) {
  const v = VAL[c.key][i], q = CONF[c.key][i];
  if (!isFinite(v)) return '<td class="epcell empty"></td>';
  return `<td class="epcell">
      <div class="half conf" style="background:${confColor(q, pal)}"></div>
      <div class="half pred" style="background:${predColor(gradPos(c, v), pal)}"></div>
      <div class="divider"></div>
      <b class="cv">${isFinite(q) ? q.toFixed(2) : '—'}</b>
      <b class="pv">${fmt(v)}</b>
    </td>`;
}

// where the scroll position sits in the row list, and how tall the scrollable body must be.
function geometry() {
  const wrap = $('gridwrap'), n = IDX.length;
  const total = n * ROW_H, sizer = Math.min(total, MAX_SCROLL_PX);
  const win = Math.ceil(wrap.clientHeight / ROW_H);
  const maxFirst = Math.max(0, n - win);
  const top = total <= MAX_SCROLL_PX
    ? Math.floor(wrap.scrollTop / ROW_H)
    : Math.round((wrap.scrollTop / Math.max(1, sizer - wrap.clientHeight)) * maxFirst);
  const first = Math.max(0, Math.min(maxFirst, top) - OVERSCAN);
  const count = Math.min(n - first, win + 2 * OVERSCAN);
  // the two pad rows carry every row that is not drawn, scaled to the sizer when compressed
  const pad = Math.max(0, sizer - count * ROW_H);
  const topPad = maxFirst ? Math.round(pad * (first / maxFirst)) : 0;
  return { first, count, topPad, botPad: pad - topPad };
}

// render only the rows the scroll window exposes; the two pad rows carry the rest of the height.
function drawGrid() {
  renderHeader();
  const pal = PAL, n = IDX.length;
  const { first, count, topPad, botPad } = geometry();
  const cols = COLS.filter((c) => shown(c.key));
  const body = [];
  if (topPad > 0) body.push(`<tr style="height:${topPad}px"></tr>`);
  for (let r = first; r < first + count; r++) {
    const i = IDX[r];
    const td = [];
    if (shown('struct')) {
      const svg = svgFor(i, 160, 96, false);
      td.push(`<td class="meta struct" data-i="${i}">${svg || '<span class="noparse">unparsed SMILES</span>'}</td>`);
    }
    if (shown('compound')) td.push(`<td class="meta cid">${esc(CID[i])}</td>`);
    if (shown('mpo')) {
      const m = MPO ? MPO[i] : NaN;
      td.push(`<td class="mpocell" style="background:${mpoColor(isFinite(m) ? m : null, pal)}">${isFinite(m) ? m.toFixed(3) : '—'}</td>`);
    }
    for (const c of cols) td.push(epCell(i, c, pal));
    body.push(`<tr>${td.join('')}</tr>`);
  }
  if (botPad > 0) body.push(`<tr style="height:${botPad}px"></tr>`);
  $('rows').innerHTML = body.join('');
  setStatus(`${n.toLocaleString()} row${n === 1 ? '' : 's'} shown of ${N.toLocaleString()}`);
}

// ---- columns + colours panels -----------------------------------------------------
function renderColumns() {
  const all = [...META_COLS, ...COLS.map((c) => ({ k: c.key, t: c.label || c.key }))];
  $('colrows').innerHTML = all.map((c) =>
    `<label class="colchk"><input type="checkbox" data-k="${c.k}"${shown(c.k) ? ' checked' : ''}>${esc(c.t)}</label>`).join('');
  $('colrows').querySelectorAll('input').forEach((el) => el.addEventListener('change', () => {
    if (el.checked) HIDDEN.delete(el.dataset.k); else HIDDEN.add(el.dataset.k);
    $('colstatus').textContent = HIDDEN.size ? `${HIDDEN.size} hidden` : '';
    $('colstatus').className = HIDDEN.size ? 'filterstatus on' : 'filterstatus';
    drawGrid();
  }));
}

const COLOR_KEYS = ['fav', 'unfav', 'azure', 'ember'];

function renderColors() {
  COLOR_KEYS.forEach((k) => { $('c_' + k).value = PAL[k]; });
  ['azure', 'ember'].forEach((k) => { $('l_' + k).style.background = PAL[k]; });
  $('c_sharp').value = SHARP; $('sharpval').textContent = String(SHARP);
  $('c_blend').value = BLEND; $('blendval').textContent = BLEND + '%';
  $('c_shape').value = SHAPE;
  const root = document.documentElement;
  root.classList.toggle('shape-straight', SHAPE !== 'curved');
  root.style.setProperty('--blend', BLEND + '%');
  root.style.setProperty('--divop', Math.max(0, 1 - BLEND / 12).toFixed(2));
  const fade = (hex, a) => { const [r, g, b] = hexToRgb(hex); return `rgba(${r},${g},${b},${a})`; };
  $('l_bar').style.background = `linear-gradient(to right, ${fade(PAL.unfav, 0.9)}, ${fade(PAL.unfav, 0.1)},` +
                                ` ${fade(PAL.fav, 0.1)}, ${fade(PAL.fav, 0.9)})`;
  const base = window.MODELS_META.palette;
  const changed = COLOR_KEYS.filter((k) => PAL[k] !== String(base[k]).toLowerCase()).length
                  + (SHARP !== SHARP_DEFAULT ? 1 : 0) + (BLEND !== BLEND_DEFAULT ? 1 : 0) + (SHAPE !== 'curved' ? 1 : 0);
  $('colorstatus').textContent = changed ? `${changed} changed` : '';
  $('colorstatus').className = changed ? 'filterstatus on' : 'filterstatus';
}

// ---- status + progress --------------------------------------------------------------
const setStatus = (t) => { $('status').textContent = t; };

function setProgress(done, total, label) {
  const on = done != null;
  $('prog').classList.toggle('on', on);
  if (!on) return;
  const pct = total ? Math.min(100, Math.round((100 * done) / total)) : 0;
  $('progfill').style.width = pct + '%';
  $('progpct').textContent = pct + '%';
  if (label) setStatus(label);
}

const warn = (msg) => { $('warn').textContent = msg; $('warn').classList.toggle('on', !!msg); };

// ---- download -------------------------------------------------------------------
// a Float32 printed raw reads 0.8299999833106995; write the shortest decimal that reads back the same.
function f32(v) {
  for (let p = 1; p <= 9; p++) { const s = v.toPrecision(p); if (Math.fround(+s) === v) return String(+s); }
  return String(v);
}

// write the rows the filter currently shows, in the current sort order, same columns as the input.
function downloadCsv() {
  const head = ['compound', 'smiles', ...COLS.flatMap((c) => [c.key + '_pred', c.key + '_confidence'])];
  if (MPO) head.push('mpo');
  const out = [head.join(',')];
  for (let r = 0; r < IDX.length; r++) {
    const i = IDX[r];
    const row = [CID[i], SMI[i]];
    for (const c of COLS) {
      row.push(isFinite(VAL[c.key][i]) ? f32(VAL[c.key][i]) : '');
      row.push(isFinite(CONF[c.key][i]) ? f32(CONF[c.key][i]) : '');
    }
    if (MPO) row.push(isFinite(MPO[i]) ? f32(MPO[i]) : '');
    out.push(row.map((v) => (/[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : v)).join(','));
  }
  const url = URL.createObjectURL(new Blob([out.join('\n')], { type: 'text/csv' }));
  const a = document.createElement('a');
  a.href = url; a.download = 'filtered_predictions.csv'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ---- boot ---------------------------------------------------------------------------
async function bootRdkit() {
  try {
    const bin = Uint8Array.from(atob(window.__RDKIT_WASM_B64), (c) => c.charCodeAt(0));
    RDKIT = await initRDKitModule({ wasmBinary: bin });
    delete window.__RDKIT_WASM_B64;          // ~9 MB of base64 text; the module no longer needs it
  } catch (e) {
    warn('RDKit did not start, so structures are not drawn: ' + e.message + '. Values still load.');
  }
}

async function load(file) {
  if (!file) return;
  warn('');
  try {
    const secs = await readCsv(file);
    setProgress(null);
    if (!N) { warn('no data rows in that file'); return; }
    PAL = Object.fromEntries(Object.entries(window.MODELS_META.palette)
      .map(([k, v]) => [k, typeof v === 'string' ? v.toLowerCase() : v]));
    FILTERS = [newTerm()];
    SORT = { key: null, dir: 1 };
    HIDDEN.clear();
    IDX = Int32Array.from({ length: N }, (_, i) => i);
    ['legend', 'gridwrap'].forEach((k) => { $(k).style.display = ''; });
    ['p_mpo', 'p_filters', 'p_cols', 'p_colors'].forEach((k) => { $(k).style.display = ''; });
    $('download').disabled = false; $('clear').disabled = false;
    renderFilters(); renderColumns(); renderColors(); applyFilters(); drawGrid();
    const unknown = COLS.filter((c) => c.cutoff == null).map((c) => c.key);
    warn(unknown.length ? `read in ${secs}s. No cutoff in config/config.yaml for ${unknown.join(', ')} — `
         + 'those cells show the number with a neutral background.' : '');
    setStatus(`${N.toLocaleString()} rows · ${COLS.length} models · read in ${secs}s`);
  } catch (e) {
    setProgress(null);
    warn('could not read that file: ' + e.message);
  }
}

function wire() {
  const drop = $('drop'), fileInput = $('file');
  drop.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => load(fileInput.files[0]));
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.add('drag');
  }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.remove('drag');
  }));
  drop.addEventListener('drop', (e) => load(e.dataTransfer.files[0]));

  // the virtual window follows the scroll; rAF keeps it to one render per frame
  let pending = false;
  $('gridwrap').addEventListener('scroll', () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; drawGrid(); });
  });

  // hover preview: a fresh high-resolution render with thin bonds, same as the webapp
  const prev = $('preview');
  let hovered = -1;
  $('rows').addEventListener('mouseover', (e) => {
    const td = e.target.closest('td.struct');
    if (!td) return;
    if (+td.dataset.i === hovered) return;   // mouseover fires again for each path inside the svg
    hovered = +td.dataset.i;
    const svg = svgFor(+td.dataset.i, 400, 300, true);
    if (!svg) return;
    prev.innerHTML = svg; prev.style.display = 'block';
  });
  $('rows').addEventListener('mousemove', (e) => {
    if (prev.style.display !== 'block') return;
    const w = prev.offsetWidth, h = prev.offsetHeight;
    prev.style.left = Math.min(e.clientX + 18, innerWidth - w - 10) + 'px';
    prev.style.top = Math.min(e.clientY + 18, innerHeight - h - 10) + 'px';
  });
  $('rows').addEventListener('mouseout', (e) => {
    if (!e.relatedTarget || !e.relatedTarget.closest('td.struct')) { prev.style.display = 'none'; hovered = -1; }
  });

  $('addterm').addEventListener('click', () => { FILTERS.push(newTerm()); renderFilters(); });
  document.querySelectorAll('input[name=fmode]').forEach((el) => el.addEventListener('change', () => {
    FILTER_MODE = el.value; applyFilters(); drawGrid();
  }));
  $('mpoapply').addEventListener('click', () => { if (recomputeMPO()) { applyFilters(); drawGrid(); } });
  $('mpo').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('mpoapply').click(); });
  COLOR_KEYS.forEach((k) => $('c_' + k).addEventListener('input', () => { PAL[k] = $('c_' + k).value; renderColors(); drawGrid(); }));
  $('c_sharp').addEventListener('input', () => { SHARP = parseFloat($('c_sharp').value); renderColors(); drawGrid(); });
  $('c_blend').addEventListener('input', () => { BLEND = parseInt($('c_blend').value, 10); renderColors(); });
  $('c_shape').addEventListener('change', () => { SHAPE = $('c_shape').value; renderColors(); });
  $('download').addEventListener('click', downloadCsv);
  $('clear').addEventListener('click', () => location.reload());
}

wire();
bootRdkit().then(() => setStatus(RDKIT ? 'RDKit ready · drop a predictions CSV' : 'drop a predictions CSV'));
