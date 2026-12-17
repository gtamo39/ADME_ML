// tango_parse.js — byte-level streaming SDF reader for the Tango browser.
//
// The file is 2.17 GB because every record carries a molblock, and the page is re-opened with the
// same file each time, so the parser never decodes what it does not need:
//   * it scans RAW BYTES for newlines and only decodes the `> <field>` lines and their value;
//   * numeric values are read straight out of the bytes, with no TextDecoder and no String;
//   * the molblock is NOT kept. Each record's byte range is recorded instead, and the page reads a
//     single record back with file.slice() when the pointer lands on its dot.
// Result: ~2.17 GB in, ~60 MB of typed arrays out, and the structures still available on hover.
'use strict';

const NL = 10, GT = 62, SP = 32, LT = 60, DOLLAR = 36;

// is the line at [a,b) a `> <name>` field header? returns the name, or '' when it is not one.
function fieldName(buf, a, b, dec) {
  if (b - a < 4 || buf[a] !== GT) return '';
  let i = a + 1;
  while (i < b && buf[i] === SP) i++;
  if (buf[i] !== LT) return '';
  let j = b - 1;
  while (j > i && buf[j] !== 62) j--;          // last '>' on the line
  return j > i + 1 ? dec.decode(buf.subarray(i + 1, j)) : '';
}

// ASCII float straight from the bytes; NaN when the span is not a plain number.
function readFloat(buf, a, b) {
  while (a < b && buf[a] === SP) a++;
  while (b > a && (buf[b - 1] === SP || buf[b - 1] === 13)) b--;
  if (a >= b) return NaN;
  let i = a, sign = 1;
  if (buf[i] === 45) { sign = -1; i++; } else if (buf[i] === 43) i++;
  let v = 0, digits = 0;
  for (; i < b; i++) {
    const c = buf[i];
    if (c >= 48 && c <= 57) { v = v * 10 + (c - 48); digits++; } else break;
  }
  if (i < b && buf[i] === 46) {
    i++;
    for (let s = 0.1; i < b; i++, s *= 0.1) {
      const c = buf[i];
      if (c >= 48 && c <= 57) { v += (c - 48) * s; digits++; } else break;
    }
  }
  if (!digits) return NaN;
  if (i < b && (buf[i] === 101 || buf[i] === 69)) {          // exponent
    i++;
    let es = 1;
    if (buf[i] === 45) { es = -1; i++; } else if (buf[i] === 43) i++;
    let e = 0, ed = 0;
    for (; i < b; i++) { const c = buf[i]; if (c >= 48 && c <= 57) { e = e * 10 + (c - 48); ed++; } else break; }
    if (!ed) return NaN;
    v *= Math.pow(10, es * e);
  }
  return i === b ? sign * v : NaN;
}

// one growable column. `num` holds floats; `codes`+`dict` hold a dictionary-encoded string column.
function newColumn(name) {
  return { name, numeric: true, num: new Float32Array(1 << 16), codes: null, dict: [], index: new Map(), nonNumeric: 0 };
}

function putValue(col, buf, a, b, row, dec) {
  if (col.numeric) {
    const v = readFloat(buf, a, b);
    if (!Number.isNaN(v) || b <= a) { col.num[row] = b <= a ? NaN : v; return; }
    // first value that is not a number: the column becomes categorical, and what was read is re-encoded
    col.numeric = false;
    col.codes = new Int32Array(col.num.length);
    for (let i = 0; i < row; i++) col.codes[i] = intern(col, Number.isNaN(col.num[i]) ? '' : String(col.num[i]));
    col.num = null;
  }
  col.codes[row] = intern(col, dec.decode(buf.subarray(a, b)));
}

function intern(col, s) {
  let k = col.index.get(s);
  if (k === undefined) { k = col.dict.length; col.dict.push(s); col.index.set(s, k); }
  return k;
}

function growColumn(col, need) {
  const arr = col.numeric ? col.num : col.codes;
  if (need <= arr.length) return;
  let cap = arr.length;
  while (cap < need) cap *= 2;
  const next = col.numeric ? new Float32Array(cap) : new Int32Array(cap);
  next.set(arr);
  if (col.numeric) col.num = next; else col.codes = next;
}

// Stream `file`, returning {n, cols, start, len}. `onProgress(bytesRead, total, rows)` is called
// about twice a second so the page can show a bar and stay responsive.
async function parseSdf(file, onProgress) {
  const dec = new TextDecoder();
  const reader = file.stream().getReader();
  const cols = new Map();
  let start = new Uint32Array(1 << 16), len = new Uint32Array(1 << 16);
  let n = 0, recStart = 0, base = 0, pending = null, wantValue = null, lastTick = 0;

  for (;;) {
    const { value, done } = await reader.read();
    if (done && !pending) break;
    // join the tail of the previous chunk to this one, so no line is ever split
    let buf = value || new Uint8Array(0);
    if (pending) { const j = new Uint8Array(pending.length + buf.length); j.set(pending); j.set(buf, pending.length); buf = j; base -= pending.length; pending = null; }

    let i = 0, lineStart = 0;
    while (true) {
      const nl = buf.indexOf(NL, i);
      if (nl < 0) break;
      let end = nl;
      if (end > lineStart && buf[end - 1] === 13) end--;            // strip CR
      if (buf[lineStart] === DOLLAR && end - lineStart >= 4 && buf[lineStart + 1] === DOLLAR) {
        // `$$$$` closes a record: store its byte span, including this terminator line
        if (n + 1 > start.length) {
          const cap = start.length * 2;
          const s2 = new Uint32Array(cap); s2.set(start); start = s2;
          const l2 = new Uint32Array(cap); l2.set(len); len = l2;
        }
        start[n] = recStart;
        len[n] = (base + nl + 1) - recStart;
        n++;
        recStart = base + nl + 1;
        wantValue = null;
        if (n % 20000 === 0) {
          const now = performance.now();
          if (now - lastTick > 400) { lastTick = now; onProgress(base + nl, file.size, n); await new Promise((r) => setTimeout(r)); }
        }
      } else if (wantValue !== null) {
        let col = cols.get(wantValue);
        if (!col) { col = newColumn(wantValue); cols.set(wantValue, col); }
        growColumn(col, n + 1);
        putValue(col, buf, lineStart, end, n, dec);
        wantValue = null;
      } else {
        const name = fieldName(buf, lineStart, end, dec);
        if (name) wantValue = name;
      }
      i = nl + 1; lineStart = i;
    }
    base += buf.length;
    if (lineStart < buf.length) { pending = buf.slice(lineStart); }
    if (done) break;
  }
  // the last line may have no trailing newline, so its record never reached the loop above
  if (recStart < file.size) {
    if (n + 1 > start.length) {
      const s2 = new Uint32Array(n + 1); s2.set(start); start = s2;
      const l2 = new Uint32Array(n + 1); l2.set(len); len = l2;
    }
    if (pending && pending.length) {                 // a trailing `> <field>` value still to read
      const end = pending[pending.length - 1] === 13 ? pending.length - 1 : pending.length;
      if (wantValue !== null) {
        let col = cols.get(wantValue);
        if (!col) { col = newColumn(wantValue); cols.set(wantValue, col); }
        growColumn(col, n + 1);
        putValue(col, pending, 0, end, n, dec);
      }
    }
    start[n] = recStart; len[n] = file.size - recStart; n++;
  }
  for (const col of cols.values()) {
    if (col.numeric) col.num = col.num.subarray(0, n); else col.codes = col.codes.subarray(0, n);
    col.index = null;                                   // the dictionary stays, the lookup map is dropped
  }
  return { n, cols, start: start.subarray(0, n), len: len.subarray(0, n) };
}

if (typeof module !== 'undefined') module.exports = { parseSdf, readFloat, fieldName };
if (typeof window !== 'undefined') window.parseSdf = parseSdf;
