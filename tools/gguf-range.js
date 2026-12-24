#!/usr/bin/env node
// Layer slicer by HTTP Range (round a24, ROADMAP item 11, second tier of the synthetic-model plan): cuts a REAL GGUF to its first N
// layers WITHOUT downloading the rest. It reads the header (growing Range requests until it parses), keeps every tensor that is not
// `blk.<k>.*` with k >= N, rewrites `<arch>.block_count` to N, truncates the per-layer arrays of the architecture keys that have exactly
// block_count entries (head_count_kv, feed_forward_length, sliding_window_pattern of some families), rewrites the tensor offsets and
// fetches only the byte ranges of the kept tensors. It is DATA only: it downloads bytes and writes a file; nothing is executed.
// A cap on the downloaded bytes and a limit on the source size keep it from filling a disk or a plan by mistake.
//
//   node tools/gguf-range.js <src file or https URL> <out.gguf> <N> [--max-download BYTES] [--max-source BYTES] [--max-header BYTES]
//
// The older tools/gguf-slice.js does the same with curl and without the caps or the array handling; this one needs no curl.
'use strict';
const fs = require('fs');
const { parse } = require('./gguf-hdr.js');

// (elements per block, bytes per block) of the ggml types (a tensor of an unknown type falls back to the distance to the next offset)
const BLK = { 0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 22], 7: [32, 24], 8: [32, 34], 10: [256, 84], 11: [256, 110], 12: [256, 144], 13: [256, 176], 14: [256, 210], 15: [256, 292], 16: [256, 66], 17: [256, 74], 18: [256, 98], 19: [256, 50], 20: [32, 18], 21: [256, 110], 22: [256, 82], 23: [256, 136], 24: [1, 1], 25: [1, 2], 26: [1, 4], 27: [1, 8], 28: [1, 8], 29: [256, 56], 30: [1, 2], 34: [256, 54], 35: [256, 66], 39: [32, 17] };
const ELEM = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

/** Bytes of a tensor from its type and dims; null when the type is unknown to this table. */
function tensorBytes(t) {
  const b = BLK[t.type];
  if (!b) return null;
  const n = t.dims.reduce((p, q) => p * q, 1);
  if (t.dims[0] % b[0] !== 0) throw new Error(`tensor ${t.name}: ${t.dims[0]} columns is not a multiple of the block size ${b[0]}`);
  return (n / b[0]) * b[1];
}

/** A source over a local file: { size, read(start, len) -> Buffer }. */
function fileSource(file) {
  const fd = fs.openSync(file, 'r');
  const size = fs.fstatSync(fd).size;
  return { size, read: async (start, len) => { const b = Buffer.alloc(len); fs.readSync(fd, b, 0, len, start); return b; }, close: () => fs.closeSync(fd) };
}

/** A source over an http(s) URL by Range requests (global fetch, redirects followed). */
async function urlSource(url, fetchFn) {
  const f = fetchFn || fetch;
  const r = await f(url, { headers: { Range: 'bytes=0-0' }, redirect: 'follow' });
  const cr = r.headers.get('content-range');
  const m = cr && /\/(\d+)$/.exec(cr);
  if (!m) throw new Error('the server did not answer the Range request with a Content-Range (cannot slice without Range support)');
  await r.arrayBuffer();
  return {
    size: Number(m[1]),
    read: async (start, len) => {
      // an empty read has no valid Range header (`bytes=N-(N-1)`): a CDN answers HTTP 400 to it (seen on a 4-shard source of Qwen3.8 Flash-Next, 2026-12-24)
      if (len <= 0) return Buffer.alloc(0);
      for (let attempt = 0; attempt < 5; attempt++) {
        try {
          const x = await f(url, { headers: { Range: `bytes=${start}-${start + len - 1}` }, redirect: 'follow' });
          if (x.status !== 206) {
            let body = '';
            try { body = (await x.text()).slice(0, 120).replace(/\s+/g, ' '); } catch (_) { /* the status is what matters */ }
            throw new Error('HTTP ' + x.status + ' (expected 206) for bytes ' + start + '-' + (start + len - 1) + (body ? ': ' + body : ''));
          }
          const b = Buffer.from(await x.arrayBuffer());
          if (b.length === len) return b;
        } catch (e) { if (attempt === 4) throw e; }
      }
      throw new Error('range failed');
    },
    close: () => {},
  };
}

/** Reads the header with growing requests until parse() succeeds. Returns { buf, h } (buf holds the bytes read so far). */
async function readHeader(src, maxHeader, counter, first) {
  let want = Math.min(src.size, first || (1 << 20));
  let buf = Buffer.alloc(0);
  for (;;) {
    if (want > maxHeader) throw new Error(`the header is larger than --max-header (${maxHeader} bytes): refused`);
    const more = await src.read(buf.length, want - buf.length);
    counter.n += more.length;
    buf = Buffer.concat([buf, more]);
    try {
      const h = parse(buf);
      if (h.infoEnd <= buf.length) return { buf, h };
    } catch (e) { if (!(e instanceof RangeError) && !/ERR_OUT_OF_RANGE|bad type|out of range/i.test(String(e && (e.code || e.message)))) throw e; }
    if (want >= src.size) throw new Error('the file ends inside the header (not a complete GGUF)');
    want = Math.min(src.size, want * 2);
  }
}

/** Patches: [{start, end, bytes}] applied to the header bytes from the end backwards. */
function applyPatches(buf, patches) {
  let out = buf;
  for (const p of patches.slice().sort((a, b) => b.start - a.start)) out = Buffer.concat([out.subarray(0, p.start), p.bytes, out.subarray(p.end)]);
  return out;
}

/**
 * Cuts `src` to its first `n` layers and writes `out`. Returns { fileSize, fetched, tensors, kept }.
 * opts: maxDownload (bytes of all the requests, header included; default 2 GB), maxSource (source size; default 64 GB), maxHeader (default 64 MB).
 */
async function sliceLayers(src, out, n, opts) {
  const o = Object.assign({ maxDownload: 2e9, maxSource: 64e9, maxHeader: 64 * 1048576 }, opts || {});
  if (!Number.isInteger(n) || n < 1) throw new Error('N must be a positive integer');
  if (src.size > o.maxSource) throw new Error(`the source is ${src.size} bytes, above --max-source ${o.maxSource}: refused`);
  const counter = { n: 0 };
  const { buf, h } = await readHeader(src, o.maxHeader, counter, o.firstRead);
  const plant = o.plant !== undefined ? o.plant : Number(process.env.BURITI_PLANT_A24_RANGE || 0); // test-only: 1 keeps one layer too many, 2 leaves block_count alone, 3 copies every tensor from a shifted source range
  const arch = (h.kv.find((e) => e.k === 'general.architecture') || {}).v;
  if (!arch) throw new Error('general.architecture is missing');
  const bcEntry = h.kv.find((e) => e.k === `${arch}.block_count`);
  if (!bcEntry) throw new Error(`${arch}.block_count is missing`);
  const oldN = bcEntry.v;
  if (n >= oldN) throw new Error(`N (${n}) is not below the layer count (${oldN})`);
  const keep = (name) => { const m = /^blk\.(\d+)\./.exec(name); return !m || parseInt(m[1], 10) < n + (plant === 1 ? 1 : 0); };
  const sorted = h.tensors.map((t, idx) => ({ t, idx })).sort((a, b) => a.t.off - b.t.off);
  const dataEnd = src.size - h.dataStart;
  const sizeOf = new Map();
  sorted.forEach(({ t }, k) => {
    let s = tensorBytes(t);
    if (s === null) s = (k + 1 < sorted.length ? sorted[k + 1].t.off : dataEnd) - t.off;
    if (t.off + s > dataEnd) throw new Error(`tensor ${t.name} goes past the end of the file`);
    sizeOf.set(t.name, s);
  });
  const sel = h.tensors.filter((t) => keep(t.name));
  const keptBytes = sel.reduce((p, t) => p + sizeOf.get(t.name), 0);
  if (counter.n + keptBytes > o.maxDownload) throw new Error(`the slice needs ${counter.n + keptBytes} bytes of download, above --max-download ${o.maxDownload}: refused (nothing of the tensors was fetched)`);

  // metadata patches: block_count, and the per-layer arrays of the architecture keys
  const patches = [];
  const num = Buffer.alloc(bcEntry.t === 10 ? 8 : 4);
  if (bcEntry.t === 10) num.writeBigUInt64LE(BigInt(plant === 2 ? oldN : n)); else num.writeUInt32LE(plant === 2 ? oldN : n);
  patches.push({ start: bcEntry.start, end: bcEntry.start + num.length, bytes: num });
  for (const e of h.kv) {
    if (!e.k.startsWith(arch + '.') || e.t !== 9 || !e.v || e.v.arr.length !== oldN || !(e.v.et in ELEM)) continue;
    const sz = ELEM[e.v.et];
    const head = Buffer.alloc(12); head.writeUInt32LE(e.v.et); head.writeBigUInt64LE(BigInt(n), 4);
    patches.push({ start: e.start, end: e.start + 12 + oldN * sz, bytes: Buffer.concat([head, buf.subarray(e.start + 12, e.start + 12 + n * sz)]) });
  }
  // find where the tensor infos begin (the metadata is patched in place, the infos are rewritten)
  let infoSize = 0;
  for (const t of h.tensors) infoSize += 8 + Buffer.byteLength(t.name) + 4 + 8 * t.dims.length + 4 + 8;
  const infoStart = h.infoEnd - infoSize;
  let head = applyPatches(buf.subarray(0, infoStart), patches);
  head.writeBigUInt64LE(BigInt(sel.length), 8);
  const A = h.align;
  const ceil = (x) => Math.ceil(x / A) * A;
  const newOff = new Map();
  let pos = 0;
  for (const t of sel) { newOff.set(t.name, pos); pos = ceil(pos + sizeOf.get(t.name)); }
  const infos = sel.map((t) => {
    const nb = Buffer.byteLength(t.name);
    const b = Buffer.alloc(8 + nb + 4 + 8 * t.dims.length + 4 + 8);
    let p = 0;
    b.writeBigUInt64LE(BigInt(nb), p); p += 8; b.write(t.name, p); p += nb; b.writeUInt32LE(t.dims.length, p); p += 4;
    for (const d of t.dims) { b.writeBigUInt64LE(BigInt(d), p); p += 8; }
    b.writeUInt32LE(t.type, p); p += 4; b.writeBigUInt64LE(BigInt(newOff.get(t.name)), p);
    return b;
  });
  const infoBuf = Buffer.concat(infos);
  const dataStart = ceil(head.length + infoBuf.length);
  const fd = fs.openSync(out, 'w');
  try {
    fs.writeSync(fd, head); fs.writeSync(fd, infoBuf); fs.writeSync(fd, Buffer.alloc(dataStart - head.length - infoBuf.length));
    // the kept tensors in source order, neighbours coalesced into ranges of at most 64 MB
    const inOrder = sorted.filter(({ t }) => keep(t.name)).map(({ t }) => t);
    let i = 0;
    while (i < inOrder.length) {
      let j = i;
      const start = inOrder[i].off;
      let end = start + sizeOf.get(inOrder[i].name);
      while (j + 1 < inOrder.length && inOrder[j + 1].off - end < ALIGN_GAP && end + sizeOf.get(inOrder[j + 1].name) - start <= 64 * 1048576) { j++; end = inOrder[j].off + sizeOf.get(inOrder[j].name); }
      const chunk = await src.read(h.dataStart + start, end - start);
      counter.n += chunk.length;
      if (counter.n > o.maxDownload) throw new Error(`downloaded more than --max-download ${o.maxDownload}: stopped`);
      for (let k = i; k <= j; k++) {
        const t = inOrder[k];
        fs.writeSync(fd, chunk, t.off - start + (plant === 3 ? ALIGN_GAP : 0), sizeOf.get(t.name), dataStart + newOff.get(t.name));
      }
      i = j + 1;
    }
    fs.ftruncateSync(fd, dataStart + pos);
  } finally { fs.closeSync(fd); }
  return { fileSize: dataStart + pos, fetched: counter.n, tensors: h.tensors.length, kept: sel.length, sourceSize: src.size };
}
const ALIGN_GAP = 256; // neighbouring tensors closer than this (padding only) are fetched in one request

module.exports = { sliceLayers, fileSource, urlSource, tensorBytes, readHeader };

if (require.main === module) {
  (async () => {
    const a = process.argv.slice(2);
    const opt = (nm) => { const i = a.indexOf(nm); return i < 0 ? undefined : Number(a[i + 1]); };
    const [srcArg, out, nArg] = a;
    if (!srcArg || !out || !nArg) { console.error('usage: node tools/gguf-range.js <src file or URL> <out.gguf> <N> [--max-download BYTES] [--max-source BYTES] [--max-header BYTES]'); process.exit(2); }
    const o = {};
    if (opt('--max-download')) o.maxDownload = opt('--max-download');
    if (opt('--max-source')) o.maxSource = opt('--max-source');
    if (opt('--max-header')) o.maxHeader = opt('--max-header');
    const src = /^https?:\/\//.test(srcArg) ? await urlSource(srcArg) : fileSource(srcArg);
    try { const r = await sliceLayers(src, out, parseInt(nArg, 10), o); console.log(`wrote ${out}: ${r.fileSize} bytes, ${r.kept} of ${r.tensors} tensors; downloaded ${r.fetched} of ${r.sourceSize} bytes`); } finally { src.close(); }
  })().catch((e) => { console.error('error:', e.message); process.exit(1); });
}
