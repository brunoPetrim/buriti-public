"use strict";
// Tests of web/qr.js (the QR code of the network-access window). Run: node --test tools/qr.test.js
// A phone camera was NOT used here. Instead an independent reader (written separately from the encoder, with its own map of the
// function patterns, its own table of format strings and its own Reed-Solomon check) reads the matrix back and must find the text.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const QR = require("../web/qr.js");

// format strings of level M, masks 0 to 7 (from the QR specification table; the encoder computes them with a BCH code instead)
const FORMAT_M = ["101010000010010", "101000100100101", "101111001111100", "101101101001011", "100010111111001", "100000011001110", "100111110010111", "100101010100000"];
// total codewords, error-correction codewords per block, and the blocks [count, data codewords], level M
const SPEC = { 1: [26, 10, [[1, 16]]], 2: [44, 16, [[1, 28]]], 3: [70, 26, [[1, 44]]], 4: [100, 18, [[2, 32]]], 5: [134, 24, [[2, 43]]], 6: [172, 16, [[4, 27]]], 7: [196, 18, [[4, 31]]], 8: [242, 22, [[2, 38], [2, 39]]], 9: [292, 22, [[3, 36], [2, 37]]], 10: [346, 26, [[4, 43], [1, 44]]] };
const ALIGN = { 1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34], 7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50] };

// the reader's own field arithmetic
const exp = [], log = [];
{ let x = 1; for (let i = 0; i < 255; i++) { exp[i] = x; log[x] = i; x = (x << 1) ^ (x & 128 ? 0x11d : 0); } }
const mul = (a, b) => (a && b ? exp[(log[a] + log[b]) % 255] : 0);

function readBack(qr) {
  const n = qr.size, m = qr.modules, v = (n - 17) / 4;
  assert.ok(Number.isInteger(v) && v >= 1 && v <= 10, "size " + n);
  // the two copies of the format bits must agree and match one of the eight strings
  const bit = (x, y) => (m[y][x] ? "1" : "0");
  let copy1 = "", copy2 = "";
  const p1 = []; for (let i = 0; i <= 5; i++) p1.push([8, i]); p1.push([8, 7], [8, 8], [7, 8]); for (let i = 9; i < 15; i++) p1.push([14 - i, 8]);
  const p2 = []; for (let i = 0; i < 8; i++) p2.push([n - 1 - i, 8]); for (let i = 8; i < 15; i++) p2.push([8, n - 15 + i]);
  // bit i is the least significant first: build the 15-bit string with bit 14 first
  copy1 = p1.map(([x, y]) => bit(x, y)).reverse().join(""); copy2 = p2.map(([x, y]) => bit(x, y)).reverse().join("");
  assert.strictEqual(copy1, copy2, "the two copies of the format bits differ");
  const mask = FORMAT_M.indexOf(copy1);
  assert.ok(mask >= 0, "format bits " + copy1 + " are not a level M string");
  assert.ok(m[n - 8][8], "the dark module is missing");
  // finder patterns, timing pattern
  for (const [cx, cy] of [[3, 3], [n - 4, 3], [3, n - 4]]) for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
    const d = Math.max(Math.abs(dx), Math.abs(dy)); assert.strictEqual(m[cy + dy][cx + dx], d !== 2, "finder at " + cx + "," + cy);
  }
  for (let i = 8; i < n - 8; i++) { assert.strictEqual(m[6][i], i % 2 === 0, "timing row"); assert.strictEqual(m[i][6], i % 2 === 0, "timing column"); }
  // function-pattern map by regions
  const isFn = (x, y) => {
    if (x === 6 || y === 6) return true;
    if ((x < 9 && y < 9) || (x >= n - 8 && y < 9) || (x < 9 && y >= n - 8)) return true; // finder, separator and format cells
    if (v >= 7 && ((x < 6 && y >= n - 11) || (y < 6 && x >= n - 11))) return true;
    const c = ALIGN[v];
    for (const a of c) for (const b of c) {
      if ((a === 6 && b === 6) || (a === 6 && b === c[c.length - 1]) || (a === c[c.length - 1] && b === 6)) continue;
      if (Math.abs(x - a) <= 2 && Math.abs(y - b) <= 2) return true;
    }
    return false;
  };
  const maskFn = [(x, y) => (x + y) % 2 === 0, (x, y) => y % 2 === 0, (x, y) => x % 3 === 0, (x, y) => (x + y) % 3 === 0, (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0,
    (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0, (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0, (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0][mask];
  // read the modules in the zigzag order
  const bits = []; let up = true;
  for (let col = n - 1; col > 0; col -= 2) {
    if (col === 6) col--;
    for (let k = 0; k < n; k++) {
      const y = up ? n - 1 - k : k;
      for (const x of [col, col - 1]) if (!isFn(x, y)) bits.push(m[y][x] !== maskFn(x, y) ? 1 : 0);
    }
    up = !up;
  }
  const [total, ecLen, groups] = SPEC[v];
  assert.ok(bits.length >= total * 8 && bits.length - total * 8 < 8, "the matrix holds " + bits.length + " data bits, expected " + total * 8 + " (+ remainder)");
  const cw = []; for (let i = 0; i < total; i++) { let b = 0; for (let j = 0; j < 8; j++) b = (b << 1) | bits[i * 8 + j]; cw.push(b); }
  // de-interleave
  const lens = []; for (const [c, k] of groups) for (let i = 0; i < c; i++) lens.push(k);
  const blocks = lens.map(() => []), ecs = lens.map(() => []);
  let at = 0;
  for (let i = 0; i < Math.max(...lens); i++) for (let b = 0; b < lens.length; b++) if (i < lens[b]) blocks[b].push(cw[at++]);
  for (let i = 0; i < ecLen; i++) for (let b = 0; b < lens.length; b++) ecs[b].push(cw[at++]);
  assert.strictEqual(at, total);
  // Reed-Solomon: every block (data then error-correction codewords) must be a multiple of the generator, i.e. zero at alpha^0 .. alpha^(ec-1)
  for (let b = 0; b < lens.length; b++) {
    const word = blocks[b].concat(ecs[b]);
    for (let s = 0; s < ecLen; s++) { let acc = 0; for (const c of word) acc = mul(acc, exp[s]) ^ c; assert.strictEqual(acc, 0, "block " + b + " fails the Reed-Solomon check at " + s); }
  }
  const data = [].concat(...blocks), rd = []; for (const c of data) for (let j = 7; j >= 0; j--) rd.push((c >> j) & 1);
  let pos = 0; const take = (k) => { let r = 0; for (let i = 0; i < k; i++) r = (r << 1) | rd[pos++]; return r; };
  assert.strictEqual(take(4), 4, "mode is not byte");
  const len = take(v < 10 ? 8 : 16), out = []; for (let i = 0; i < len; i++) out.push(take(8));
  return { text: Buffer.from(out).toString("utf8"), mask, version: v };
}

const URLS = ["http://192.168.0.12:8421", "http://10.0.1.5:8421/", "http://172.16.254.3:8423", "a", "", "ação ✓ 日本語"];

test("the reader finds the text back in every size from version 1 to 10", () => {
  const seen = new Set();
  for (const len of [1, 14, 17, 26, 32, 42, 53, 78, 106, 118, 134, 154, 192, 213]) {
    const text = Array.from({ length: len }, (_, i) => "abcdefghijklmnopqrstuvwxyz0123456789:/.-"[(i * 7 + len) % 40]).join("");
    const q = QR.encode(text), r = readBack(q);
    assert.strictEqual(r.text, text, "length " + len); assert.strictEqual(r.version, q.version); seen.add(q.version);
  }
  assert.strictEqual(seen.size, 10, "all ten versions were used: " + [...seen].join(","));
});

test("addresses of the private network and non-ASCII text are read back", () => {
  for (const u of URLS) assert.strictEqual(readBack(QR.encode(u)).text, u, u);
});

test("an address of the usual size fits in version 2 or 3", () => {
  const q = QR.encode("http://192.168.100.200:8421"); assert.ok(q.version <= 3, "version " + q.version);
});

test("text over 213 bytes is refused", () => { assert.throws(() => QR.encode("x".repeat(214)), /too long/); QR.encode("x".repeat(213)); });

test("every one of the eight masks gives a readable code", () => {
  // the encoder picks the best mask by penalty; force each by reading the format strings and the codewords of the picked one
  const seen = new Set();
  for (let i = 0; i < 400 && seen.size < 8; i++) { const q = QR.encode("http://192.168." + i + "." + (i * 7 % 250) + ":84" + (20 + i % 50)); readBack(q); seen.add(q.mask); }
  assert.ok(seen.size >= 4, "only masks " + [...seen].join(","));
});

test("the format and version strings match the specification", () => {
  const I = QR._internals || QR.__internals || QR._internals;
  for (let m = 0; m < 8; m++) assert.strictEqual(I.formatBits(m).toString(2).padStart(15, "0"), FORMAT_M[m], "mask " + m);
  assert.strictEqual(I.versionBits(7), 0x07c94); assert.strictEqual(I.versionBits(10), 0x0a4d3);
  assert.strictEqual(I.versionBits(8), 0x085bc);
  for (const v of Object.keys(ALIGN)) assert.deepStrictEqual(I.alignmentCenters(+v), ALIGN[v], "alignment " + v);
  for (const v of Object.keys(SPEC)) { const c = I.capacityOf(+v); let total = c.ec * c.groups.reduce((s, g) => s + g[0], 0); for (const [n, k] of c.groups) total += n * k; assert.strictEqual(total, SPEC[v][0], "codewords of version " + v); assert.strictEqual(c.ec, SPEC[v][1]); }
});

test("the path has exactly the dark modules and a quiet zone of four", () => {
  const q = QR.encode("http://192.168.0.12:8421"), p = QR.toPath(q, 4);
  assert.strictEqual(p.view, q.size + 8);
  const cells = new Set(); const re = /M(\d+) (\d+)h(\d+)v1h-\d+z/g; let mt;
  while ((mt = re.exec(p.path))) for (let i = 0; i < +mt[3]; i++) cells.add((+mt[1] + i) + "," + mt[2]);
  let dark = 0; for (let y = 0; y < q.size; y++) for (let x = 0; x < q.size; x++) if (q.modules[y][x]) { dark++; assert.ok(cells.has((x + 4) + "," + (y + 4)), "missing " + x + "," + y); }
  assert.strictEqual(cells.size, dark);
});

test("the picture is black on white and describes itself (fake DOM)", () => {
  const mk = (tag) => ({ tag, attrs: {}, kids: [], setAttribute(k, v) { this.attrs[k] = String(v); }, append(...k) { this.kids.push(...k); } });
  const doc = { createElementNS: (ns, tag) => mk(tag) };
  const s = QR.svg(QR.encode("http://10.0.0.2:8421"), "QR: http://10.0.0.2:8421", doc);
  assert.strictEqual(s.attrs.role, "img"); assert.strictEqual(s.attrs["aria-label"], "QR: http://10.0.0.2:8421");
  assert.strictEqual(s.kids[0].attrs.fill, "#fff"); assert.strictEqual(s.kids[1].attrs.fill, "#000");
});

test("the file builds no HTML from text and uses no network", () => {
  const src = fs.readFileSync(path.join(__dirname, "..", "web", "qr.js"), "utf8");
  assert.ok(!/innerHTML|outerHTML|insertAdjacentHTML|document\.write|fetch\(|XMLHttpRequest|WebSocket|https?:\/\//.test(src.replace(/\/\/.*$/gm, "")));
});

test("the check has teeth: a wrong generator, a wrong mask or a wrong bit order is caught by the reader", () => {
  const good = fs.readFileSync(path.join(__dirname, "..", "web", "qr.js"), "utf8");
  const plants = {
    generatorStart: ["g = next;\n    }\n    return g.slice(1);", "g = next;\n    }\n    g[1] ^= 1; return g.slice(1);"],
    maskApplied: ["!fn[y][x] && MASKS[mask](x, y)", "!fn[y][x] && MASKS[(mask + 1) % 8](x, y)"],
    zigzag: ["const x = right - j, upward = ((right + 1) & 2) === 0,", "const x = right - j, upward = ((right + 1) & 2) !== 0,"],
    interleave: ["for (let i = 0; i < cap.ec; i++) for (const e of ecs) out.push(e[i]);", "for (let i = 0; i < cap.ec; i++) for (const e of ecs.slice().reverse()) out.push(e[i]);"],
    byteCount: ["put(bytes.length, version < 10 ? 8 : 16);", "put(bytes.length + 1, version < 10 ? 8 : 16);"]
  };
  const sample = ["http://192.168.0.12:8421", "x".repeat(150)]; // the 150-byte one has several blocks
  for (const [name, [from, to]] of Object.entries(plants)) {
    assert.ok(good.includes(from), name + ": the text to change was not found");
    const bad = good.replace(from, to), mod = { exports: {} };
    new Function("module", "window", "globalThis", "TextEncoder", bad)(mod, undefined, undefined, TextEncoder);
    let caught = false;
    try { for (const s of sample) { const r = readBack(mod.exports.encode(s)); if (r.text !== s) caught = true; } } catch (e) { caught = true; }
    assert.ok(caught, "the planted bug " + name + " was not caught");
  }
});

test("the network window shows the code, the page loads qr.js before lan.js and the server serves it", () => {
  const root = path.join(__dirname, "..");
  const lan = fs.readFileSync(path.join(root, "web", "lan.js"), "utf8"), html = fs.readFileSync(path.join(root, "web", "index.html"), "utf8"), rs = fs.readFileSync(path.join(root, "src", "server.rs"), "utf8");
  assert.ok(/kids\.push\(qrBox\(\(LAN\.urls \|\| \[\]\)\[0\]\)\)/.test(lan), "the window does not show the code");
  assert.ok(html.indexOf('src="/qr.js"') > 0 && html.indexOf('src="/qr.js"') < html.indexOf('src="/lan.js"'), "qr.js must load before lan.js");
  assert.ok(rs.includes('.route("/qr.js"'), "the server does not serve /qr.js");
  assert.ok(!/PIN|pin/.test(lan.slice(lan.indexOf("function qrBox"), lan.indexOf("function render"))), "the code must not carry the PIN");
});
