// QR code encoder (byte mode, error correction level M, versions 1 to 10: up to 213 bytes), no libraries, no network.
// Used by web/lan.js to show the address of the network access as a code that a phone camera can read.
// The page builds the picture with createElementNS (never innerHTML). Tests: tools/qr.test.js (they read the matrix back with an
// independent reader that checks the format bits, the Reed-Solomon codewords of every block and the text).
(function (root) {
  "use strict";
  // level M, per version: [error-correction codewords per block, [[blocks, data codewords per block], ...]]
  const M_TABLE = [null,
    [10, [[1, 16]]], [16, [[1, 28]]], [26, [[1, 44]]], [18, [[2, 32]]], [24, [[2, 43]]],
    [16, [[4, 27]]], [18, [[4, 31]]], [22, [[2, 38], [2, 39]]], [22, [[3, 36], [2, 37]]], [26, [[4, 43], [1, 44]]]];
  const MAX_VERSION = 10;

  // ---- GF(256) with the polynomial 0x11D
  const EXP = new Array(512), LOG = new Array(256);
  (function () { let x = 1; for (let i = 0; i < 255; i++) { EXP[i] = x; LOG[x] = i; x <<= 1; if (x & 0x100) x ^= 0x11d; } for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255]; })();
  const gmul = (a, b) => (a === 0 || b === 0 ? 0 : EXP[LOG[a] + LOG[b]]);
  function generator(n) { // product of (x - alpha^i), i = 0..n-1; highest degree first, without the leading 1
    let g = [1];
    for (let i = 0; i < n; i++) {
      const next = new Array(g.length + 1).fill(0);
      for (let j = 0; j < g.length; j++) { next[j] ^= g[j]; next[j + 1] ^= gmul(g[j], EXP[i]); }
      g = next;
    }
    return g.slice(1);
  }
  function rsRemainder(data, n) {
    const g = generator(n), r = new Array(n).fill(0);
    for (const b of data) {
      const f = b ^ r.shift(); r.push(0);
      if (f) for (let i = 0; i < n; i++) r[i] ^= gmul(g[i], f);
    }
    return r;
  }

  function capacityOf(version) { const [ec, groups] = M_TABLE[version]; let d = 0; for (const [n, k] of groups) d += n * k; return { ec, groups, data: d }; }
  function pickVersion(len) {
    for (let v = 1; v <= MAX_VERSION; v++) {
      const bits = 4 + (v < 10 ? 8 : 16) + len * 8;
      if (Math.ceil(bits / 8) <= capacityOf(v).data) return v;
    }
    throw new Error("QR: text too long (" + len + " bytes; the limit is 213)");
  }
  function utf8(text) { return Array.from(new TextEncoder().encode(String(text))); }

  function dataCodewords(bytes, version) {
    const cap = capacityOf(version), bits = [];
    const put = (val, n) => { for (let i = n - 1; i >= 0; i--) bits.push((val >>> i) & 1); };
    put(4, 4); put(bytes.length, version < 10 ? 8 : 16);
    for (const b of bytes) put(b, 8);
    const total = cap.data * 8;
    for (let i = 0; i < 4 && bits.length < total; i++) bits.push(0);
    while (bits.length % 8) bits.push(0);
    const out = [];
    for (let i = 0; i < bits.length; i += 8) { let v = 0; for (let j = 0; j < 8; j++) v = (v << 1) | bits[i + j]; out.push(v); }
    for (let pad = 0xec; out.length < cap.data; pad ^= 0xec ^ 0x11) out.push(pad);
    return out;
  }
  function interleave(data, version) {
    const cap = capacityOf(version), blocks = [], ecs = [];
    let at = 0;
    for (const [n, k] of cap.groups) for (let i = 0; i < n; i++) { const b = data.slice(at, at + k); at += k; blocks.push(b); ecs.push(rsRemainder(b, cap.ec)); }
    const out = [], longest = Math.max(...blocks.map((b) => b.length));
    for (let i = 0; i < longest; i++) for (const b of blocks) if (i < b.length) out.push(b[i]);
    for (let i = 0; i < cap.ec; i++) for (const e of ecs) out.push(e[i]);
    return out;
  }

  // ---- the matrix
  function alignmentCenters(version) {
    if (version === 1) return [];
    const n = Math.floor(version / 7) + 2, size = version * 4 + 17;
    const step = Math.ceil((version * 4 + 4) / (n * 2 - 2)) * 2;
    const r = [6];
    for (let pos = size - 7; r.length < n; pos -= step) r.splice(1, 0, pos);
    return r;
  }
  function bch(value, poly, bitsOfRemainder, topBit) { let rem = value; for (let i = 0; i < bitsOfRemainder; i++) rem = (rem << 1) ^ ((rem >>> topBit) * poly); return rem; }
  function formatBits(mask) { const data = (0 << 3) | mask; /* level M is 00 */ return ((data << 10) | bch(data, 0x537, 10, 9)) ^ 0x5412; }
  function versionBits(version) { return (version << 12) | bch(version, 0x1f25, 12, 11); }

  const MASKS = [
    (x, y) => (x + y) % 2 === 0, (x, y) => y % 2 === 0, (x, y) => x % 3 === 0, (x, y) => (x + y) % 3 === 0,
    (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0, (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
    (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0, (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0];

  function build(version, codewords, mask) {
    const size = version * 4 + 17;
    const mod = Array.from({ length: size }, () => new Array(size).fill(false));
    const fn = Array.from({ length: size }, () => new Array(size).fill(false));
    const set = (x, y, dark) => { if (x >= 0 && x < size && y >= 0 && y < size) { mod[y][x] = dark; fn[y][x] = true; } };
    for (let i = 0; i < size; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
    for (const [cx, cy] of [[3, 3], [size - 4, 3], [3, size - 4]])
      for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const d = Math.max(Math.abs(dx), Math.abs(dy)); set(cx + dx, cy + dy, d !== 2 && d !== 4); }
    const al = alignmentCenters(version);
    for (let i = 0; i < al.length; i++) for (let j = 0; j < al.length; j++) {
      if ((i === 0 && j === 0) || (i === 0 && j === al.length - 1) || (i === al.length - 1 && j === 0)) continue;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) set(al[i] + dx, al[j] + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1);
    }
    const drawFormat = (m) => {
      const b = formatBits(m), bit = (i) => ((b >>> i) & 1) === 1;
      for (let i = 0; i <= 5; i++) set(8, i, bit(i));
      set(8, 7, bit(6)); set(8, 8, bit(7)); set(7, 8, bit(8));
      for (let i = 9; i < 15; i++) set(14 - i, 8, bit(i));
      for (let i = 0; i < 8; i++) set(size - 1 - i, 8, bit(i));
      for (let i = 8; i < 15; i++) set(8, size - 15 + i, bit(i));
      set(8, size - 8, true);
    };
    drawFormat(0); // reserves the cells; rewritten with the real mask below
    if (version >= 7) {
      const b = versionBits(version);
      for (let i = 0; i < 18; i++) { const dark = ((b >>> i) & 1) === 1, a = size - 11 + (i % 3), c = Math.floor(i / 3); set(a, c, dark); set(c, a, dark); }
    }
    let k = 0;
    for (let right = size - 1; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let vert = 0; vert < size; vert++) for (let j = 0; j < 2; j++) {
        const x = right - j, upward = ((right + 1) & 2) === 0, y = upward ? size - 1 - vert : vert;
        if (!fn[y][x] && k < codewords.length * 8) { mod[y][x] = ((codewords[k >>> 3] >>> (7 - (k & 7))) & 1) === 1; k++; }
      }
    }
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (!fn[y][x] && MASKS[mask](x, y)) mod[y][x] = !mod[y][x];
    drawFormat(mask);
    return mod;
  }

  function penalty(m) {
    const n = m.length; let p = 0;
    for (let pass = 0; pass < 2; pass++) { // rows, then columns
      const at = (a, b) => (pass === 0 ? m[a][b] : m[b][a]);
      for (let a = 0; a < n; a++) {
        let run = 1;
        for (let b = 1; b <= n; b++) {
          if (b < n && at(a, b) === at(a, b - 1)) run++;
          else { if (run >= 5) p += 3 + (run - 5); run = 1; }
        }
        let bits = "";
        for (let b = 0; b < n; b++) bits += at(a, b) ? "1" : "0";
        for (const pat of ["10111010000", "00001011101"]) { let i = bits.indexOf(pat); while (i >= 0) { p += 40; i = bits.indexOf(pat, i + 1); } }
      }
    }
    for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) if (m[y][x] === m[y][x + 1] && m[y][x] === m[y + 1][x] && m[y][x] === m[y + 1][x + 1]) p += 3;
    let dark = 0; for (const r of m) for (const c of r) if (c) dark++;
    p += Math.floor(Math.abs((dark * 100) / (n * n) - 50) / 5) * 10;
    return p;
  }

  // encode(text) -> { size, modules: boolean[][] (true = dark), version, mask }
  function encode(text) {
    const bytes = utf8(text), version = pickVersion(bytes.length);
    const cw = interleave(dataCodewords(bytes, version), version);
    let best = null;
    for (let mask = 0; mask < 8; mask++) {
      const m = build(version, cw, mask), p = penalty(m);
      if (!best || p < best.p) best = { p, m, mask };
    }
    return { size: best.m.length, modules: best.m, version, mask: best.mask };
  }

  // toPath(qr, quiet) -> { path, view }: one SVG path of 1x1 squares (a run of dark modules in a row is one rectangle), with a quiet zone
  function toPath(qr, quiet) {
    const q = quiet == null ? 4 : quiet; let d = "";
    for (let y = 0; y < qr.size; y++) {
      let x = 0;
      while (x < qr.size) {
        if (!qr.modules[y][x]) { x++; continue; }
        let e = x; while (e < qr.size && qr.modules[y][e]) e++;
        d += "M" + (x + q) + " " + (y + q) + "h" + (e - x) + "v1h-" + (e - x) + "z"; x = e;
      }
    }
    return { path: d, view: qr.size + q * 2 };
  }
  // svg(qr, label) -> an <svg> element: black on white whatever the theme (a code on a dark background is not read by many phones)
  function svg(qr, label, doc) {
    const d = doc || document, NS = "http://www.w3.org/2000/svg", p = toPath(qr, 4);
    const s = d.createElementNS(NS, "svg");
    s.setAttribute("viewBox", "0 0 " + p.view + " " + p.view); s.setAttribute("role", "img"); s.setAttribute("aria-label", label || "");
    s.setAttribute("shape-rendering", "crispEdges"); s.setAttribute("class", "qr");
    const bg = d.createElementNS(NS, "rect"); bg.setAttribute("width", p.view); bg.setAttribute("height", p.view); bg.setAttribute("fill", "#fff");
    const fg = d.createElementNS(NS, "path"); fg.setAttribute("d", p.path); fg.setAttribute("fill", "#000");
    s.append(bg, fg);
    return s;
  }

  const api = { encode, toPath, svg, MAX_BYTES: 213, _internals: { rsRemainder, formatBits, versionBits, alignmentCenters, capacityOf, utf8 } };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BuritiQR = api;
})(typeof window !== "undefined" ? window : globalThis);
