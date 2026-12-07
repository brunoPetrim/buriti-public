// Layer slicer: builds a GGUF with the first N layers (plus embeddings, output norm and head) of a real model, from a
// local file or from a Hugging Face URL by HTTP Range requests (data download only). block_count is rewritten to N;
// nothing else in the metadata changes. llama.cpp and the own engine can both load the result if N holds one layer of each kind.
// Usage: node gguf-slice.js <src file or URL> <out.gguf> <N> [--header-bytes 33554432]
'use strict';
const fs = require('fs');
const cp = require('child_process');
const path = require('path');
const { parse } = require('./gguf-hdr.js');

const [src, out, nArg] = process.argv.slice(2);
const N = parseInt(nArg, 10);
if (!src || !out || !N) { console.error('usage: node gguf-slice.js <src> <out.gguf> <N>'); process.exit(2); }
const isUrl = /^https?:/.test(src);
const hb = process.argv.includes('--header-bytes') ? parseInt(process.argv[process.argv.indexOf('--header-bytes') + 1], 10) : 33554432;

function fetchRange(a, b, dest) { // inclusive range [a, b]
  if (!isUrl) {
    const fd = fs.openSync(src, 'r'); const buf = Buffer.alloc(b - a + 1); fs.readSync(fd, buf, 0, buf.length, a); fs.closeSync(fd); fs.writeFileSync(dest, buf); return;
  }
  for (let attempt = 0; attempt < 6; attempt++) {
    const r = cp.spawnSync('curl', ['-sL', '--fail', '-m', '3000', '-r', `${a}-${b}`, '-o', dest, src], { stdio: 'inherit' });
    if (r.status === 0 && fs.existsSync(dest) && fs.statSync(dest).size === b - a + 1) return;
    console.error('retry range', a, b);
  }
  throw new Error('range failed');
}

const tmp = out + '.hdrpart';
fetchRange(0, hb - 1, tmp);
const hbuf = fs.readFileSync(tmp); fs.unlinkSync(tmp);
const h = parse(hbuf);
const arch = h.kv.find((e) => e.k === 'general.architecture').v;
const bc = h.kv.find((e) => e.k === `${arch}.block_count`);
const keep = (name) => { const m = /^blk\.(\d+)\./.exec(name); return !m || parseInt(m[1], 10) < N; };
const sorted = [...h.tensors].sort((x, y) => x.off - y.off);
// total size of the source data: unknown for the last tensor -> only needed if it is kept; compute from dims for the last one
const BLK = { 0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 22], 7: [32, 24], 8: [32, 34], 10: [256, 84], 11: [256, 110], 12: [256, 144], 13: [256, 176], 14: [256, 210], 15: [256, 292], 30: [1, 2] };
function exact(t) { const b = BLK[t.type]; if (!b) throw new Error('size of type ' + t.type); const n = t.dims.reduce((p, q) => p * q, 1); return n / b[0] * b[1]; }
const sel = sorted.filter((t) => keep(t.name));
// patch block_count
if (bc.t === 4) { hbuf.writeUInt32LE(N, bc.start); } else if (bc.t === 10) { hbuf.writeBigUInt64LE(BigInt(N), bc.start); } else throw new Error('block_count type');
// find where tensor infos begin: parse again and compute from the position after the kv section = infoEnd - size of infos; simpler to re-serialise infos
// the kv section end: re-walk (tensor info start = position right after the last kv). parse() does not keep it, so recompute.
let infoStart;
{
  // cheap re-walk using parse on a copy with tensor count 0 is not possible; instead serialise: infoStart = infoEnd - sum(info sizes)
  let sz = 0; for (const t of h.tensors) sz += 8 + Buffer.byteLength(t.name) + 4 + 8 * t.dims.length + 4 + 8;
  infoStart = h.infoEnd - sz;
}
const A = h.align;
const ceil = (x) => Math.ceil(x / A) * A;
let pos = 0; const newOff = new Map();
for (const t of sel) { pos = ceil(pos); newOff.set(t.name, pos); pos += exact(t); }
const dataLen = pos;
const infos = [];
for (const t of sel) {
  const nb = Buffer.byteLength(t.name);
  const b = Buffer.alloc(8 + nb + 4 + 8 * t.dims.length + 4 + 8);
  let p = 0; b.writeBigUInt64LE(BigInt(nb), p); p += 8; b.write(t.name, p); p += nb; b.writeUInt32LE(t.dims.length, p); p += 4;
  for (const d of t.dims) { b.writeBigUInt64LE(BigInt(d), p); p += 8; }
  b.writeUInt32LE(t.type, p); p += 4; b.writeBigUInt64LE(BigInt(newOff.get(t.name)), p);
  infos.push(b);
}
const head = Buffer.from(hbuf.subarray(0, infoStart));
head.writeBigUInt64LE(BigInt(sel.length), 8);
const infoBuf = Buffer.concat(infos);
const dataStart = ceil(head.length + infoBuf.length);
const fd = fs.openSync(out, 'w');
fs.writeSync(fd, head); fs.writeSync(fd, infoBuf);
fs.writeSync(fd, Buffer.alloc(dataStart - head.length - infoBuf.length));
// copy tensors in source order, coalescing neighbours into big ranges (<= 256 MB per request)
let i = 0; const part = out + '.part';
while (i < sel.length) {
  let j = i; let start = h.dataStart + sel[i].off; let end = start + exact(sel[i]);
  while (j + 1 < sel.length && h.dataStart + sel[j + 1].off - end < 64 && end - start < 256 * 1024 * 1024) { j++; end = h.dataStart + sel[j].off + exact(sel[j]); }
  fetchRange(start, end - 1, part);
  const buf = fs.readFileSync(part);
  for (let k = i; k <= j; k++) { const o = h.dataStart + sel[k].off - start; fs.writeSync(fd, buf, o, exact(sel[k]), dataStart + newOff.get(sel[k].name)); }
  console.log(`tensors ${i}..${j} of ${sel.length}: ${((end - start) / 1048576).toFixed(0)} MB`);
  i = j + 1;
}
fs.closeSync(fd); try { fs.unlinkSync(part); } catch (e) { }
fs.truncateSync(out, dataStart + dataLen);
console.log('wrote', out, (dataStart + dataLen), 'bytes,', sel.length, 'tensors, block_count', N);
