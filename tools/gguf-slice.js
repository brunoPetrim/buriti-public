#!/usr/bin/env node
// Cuts the first N transformer layers (plus the embedding, the output head and the output norm) out of a LOCAL gpt-oss GGUF
// file and rewrites `gpt-oss.block_count`, so that both engines can load a small real-weights model in seconds. Data only: it
// reads and writes bytes, it never runs anything from the file. The vocabulary, the merges and the chat template are copied
// untouched (the metadata block is copied byte for byte; only the 4 bytes of block_count change).
//
//   node tools/gguf-slice.js SRC.gguf OUT.gguf --layers 2
//
// Sizes per type: F32 4 bytes, F16 2, Q8_0 34 per 32, MXFP4 17 per 32 (the only types of the gpt-oss file).
'use strict';
const fs = require('fs');
const [src, out] = process.argv.slice(2);
const li = process.argv.indexOf('--layers');
const keep = li < 0 ? 2 : Number(process.argv[li + 1]);
if (!src || !out || !(keep >= 1)) { console.error('usage: node tools/gguf-slice.js SRC.gguf OUT.gguf --layers N'); process.exit(2); }

const fd = fs.openSync(src, 'r');
const HEAD = 20 * 1024 * 1024;
const buf = Buffer.alloc(HEAD);
const got = fs.readSync(fd, buf, 0, HEAD, 0);
let p = 0;
const need = k => { if (p + k > got) throw new Error('header longer than the 20 MB read; raise HEAD'); };
const u32 = () => { need(4); const v = buf.readUInt32LE(p); p += 4; return v; };
const u64 = () => { need(8); const v = Number(buf.readBigUInt64LE(p)); p += 8; return v; };
const str = () => { const l = u64(); need(l); const s = buf.toString('utf8', p, p + l); p += l; return s; };
const sizeOf = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const skip = t => {
  if (t === 8) { str(); return; }
  if (t === 9) { const et = u32(), c = u64(); for (let i = 0; i < c; i++) skip(et); return; }
  need(sizeOf[t]); p += sizeOf[t];
};
if (buf.toString('latin1', 0, 4) !== 'GGUF') throw new Error('not a GGUF file');
p = 4;
const version = u32(), nTensors = u64(), nKv = u64();
if (version !== 3) throw new Error('GGUF version ' + version + ' not handled');
const kvStart = p;
let blockCountPos = -1;
let arch = '';
for (let i = 0; i < nKv; i++) {
  const k = str(); const t = u32();
  if (k === 'general.architecture') { const q = p; arch = str(); p = q; }
  if (k === 'gpt-oss.block_count') { if (t !== 4) throw new Error('block_count is not u32'); blockCountPos = p; }
  skip(t);
}
const kvEnd = p;
if (arch !== 'gpt-oss' || blockCountPos < 0) throw new Error('not a gpt-oss file');
const infos = [];
for (let i = 0; i < nTensors; i++) {
  const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64());
  const type = u32(); const offset = u64();
  infos.push({ name, dims, type, offset });
}
const infoEnd = p;
const dataStart = Math.ceil(infoEnd / 32) * 32; // general.alignment is absent: 32
const blk = { 0: [1, 4], 1: [1, 2], 8: [32, 34], 39: [32, 17] };
const nbytes = t => { const b = blk[t.type]; if (!b) throw new Error('type ' + t.type + ' not handled'); const n = t.dims.reduce((a, c) => a * c, 1); if (n % b[0]) throw new Error('not whole blocks: ' + t.name); return n / b[0] * b[1]; };
const wanted = t => /^(token_embd|output|output_norm)\./.test(t.name) || (/^blk\.(\d+)\./.test(t.name) && Number(t.name.match(/^blk\.(\d+)\./)[1]) < keep);
const kept = infos.filter(wanted);
const total = kept.reduce((a, t) => a + Math.ceil(nbytes(t) / 32) * 32, 0);
console.error(`keeping ${kept.length} of ${nTensors} tensors, ${(total / 1e9).toFixed(2)} GB of data`);

const head = [];
const hdr = Buffer.alloc(24); hdr.write('GGUF', 0, 'latin1'); hdr.writeUInt32LE(3, 4); hdr.writeBigUInt64LE(BigInt(kept.length), 8); hdr.writeBigUInt64LE(BigInt(nKv), 16);
const kv = Buffer.from(buf.subarray(kvStart, kvEnd));
kv.writeUInt32LE(keep, blockCountPos - kvStart);
head.push(hdr, kv);
let off = 0;
const tb = [];
for (const t of kept) {
  const nb = Buffer.alloc(8 + Buffer.byteLength(t.name) + 4 + 8 * t.dims.length + 4 + 8);
  let q = 0;
  nb.writeBigUInt64LE(BigInt(Buffer.byteLength(t.name)), q); q += 8; q += nb.write(t.name, q, 'utf8');
  nb.writeUInt32LE(t.dims.length, q); q += 4;
  for (const d of t.dims) { nb.writeBigUInt64LE(BigInt(d), q); q += 8; }
  nb.writeUInt32LE(t.type, q); q += 4;
  nb.writeBigUInt64LE(BigInt(off), q);
  tb.push(nb);
  off += Math.ceil(nbytes(t) / 32) * 32;
}
head.push(...tb);
let hb = Buffer.concat(head);
hb = Buffer.concat([hb, Buffer.alloc(Math.ceil(hb.length / 32) * 32 - hb.length)]);
const o = fs.openSync(out, 'w');
fs.writeSync(o, hb);
const CH = 8 * 1024 * 1024;
const chunk = Buffer.alloc(CH);
for (const t of kept) {
  const n = nbytes(t); let done = 0;
  while (done < n) {
    const k = Math.min(CH, n - done);
    const r = fs.readSync(fd, chunk, 0, k, dataStart + t.offset + done);
    if (r !== k) throw new Error('short read for ' + t.name);
    fs.writeSync(o, chunk, 0, k);
    done += k;
  }
  const pad = Math.ceil(n / 32) * 32 - n;
  if (pad) fs.writeSync(o, Buffer.alloc(pad));
}
fs.closeSync(o); fs.closeSync(fd);
console.error('wrote ' + out);
