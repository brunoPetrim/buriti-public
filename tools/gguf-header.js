#!/usr/bin/env node
// Reads ONLY the header of a GGUF file (metadata and tensor list; no tensor data) from a local file or by an HTTP Range
// request, and prints the metadata and the tensor table as JSON. Plain node, no dependencies; it never executes anything
// from the file. Data only (CLAUDE.md: reading a header is not running third-party code).
//
//   node tools/gguf-header.js SOURCE OUT.json [--limit BYTES] [--vocab VOCAB.json]
//
// SOURCE is a path or an https URL (Hugging Face `resolve` links redirect to a CDN; fetch follows them). Only the first
// `--limit` bytes (default 40 MB) are read, which covers the header of every model of the catalog that was tried
// (gpt-oss 20B: 13.0 MB, most of it the vocabulary). Large arrays (tokens, merges) are summarised in OUT.json; with
// --vocab they are also written in full to VOCAB.json as {tokens, types, merges} (used by tools/gptoss-ref.js --ids).
'use strict';
const fs = require('fs');

const [src, out] = process.argv.slice(2);
const opt = n => { const i = process.argv.indexOf(n); return i < 0 ? null : process.argv[i + 1]; };
const LIMIT = Number(opt('--limit') || 40e6);
const vocabOut = opt('--vocab');
if (!src || !out) { console.error('usage: node tools/gguf-header.js SOURCE OUT.json [--limit BYTES] [--vocab VOCAB.json]'); process.exit(2); }

async function head() {
  if (!/^https?:\/\//.test(src)) {
    const fd = fs.openSync(src, 'r'); const b = Buffer.alloc(LIMIT); const n = fs.readSync(fd, b, 0, LIMIT, 0); fs.closeSync(fd); return b.subarray(0, n);
  }
  const r = await fetch(src, { headers: { Range: `bytes=0-${LIMIT - 1}` } });
  if (r.status !== 206 && r.status !== 200) throw new Error('HTTP ' + r.status);
  const rd = r.body.getReader(); const chunks = []; let n = 0;
  while (n < LIMIT) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); n += value.length; }
  try { await rd.cancel(); } catch { /* the rest of the file is not needed */ }
  return Buffer.concat(chunks).subarray(0, LIMIT);
}

head().then(buf => {
  let p = 0;
  const need = k => { if (p + k > buf.length) throw new Error('header longer than --limit; raise it'); };
  const u32 = () => { need(4); const v = buf.readUInt32LE(p); p += 4; return v; };
  const u64 = () => { need(8); const v = Number(buf.readBigUInt64LE(p)); p += 8; return v; };
  const str = () => { const l = u64(); need(l); const s = buf.toString('utf8', p, p + l); p += l; return s; };
  const val = t => {
    switch (t) {
      case 0: need(1); return buf.readUInt8(p++);
      case 1: need(1); return buf.readInt8(p++);
      case 2: need(2); p += 2; return buf.readUInt16LE(p - 2);
      case 3: need(2); p += 2; return buf.readInt16LE(p - 2);
      case 4: return u32();
      case 5: need(4); p += 4; return buf.readInt32LE(p - 4);
      case 6: need(4); p += 4; return buf.readFloatLE(p - 4);
      case 7: need(1); return buf.readUInt8(p++) !== 0;
      case 8: return str();
      case 9: { const et = u32(), c = u64(), a = []; for (let i = 0; i < c; i++) a.push(val(et)); return a; }
      case 10: return u64();
      case 11: need(8); p += 8; return Number(buf.readBigInt64LE(p - 8));
      case 12: need(8); p += 8; return buf.readDoubleLE(p - 8);
      default: throw new Error('unknown value type ' + t);
    }
  };
  if (buf.toString('latin1', 0, 4) !== 'GGUF') throw new Error('not a GGUF file');
  p = 4;
  const version = u32(), nTensors = u64(), nKv = u64();
  if (nTensors > 1e6 || nKv > 1e5) throw new Error('implausible counts');
  const kv = {};
  for (let i = 0; i < nKv; i++) { const k = str(); kv[k] = val(u32()); }
  const tensors = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str(), nd = u32(), dims = []; for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32(), offset = u64(); tensors.push({ name, dims, type, offset });
  }
  const meta = {};
  for (const [k, v] of Object.entries(kv)) meta[k] = Array.isArray(v) && v.length > 64 ? { array_length: v.length, first: v.slice(0, 8) } : v;
  fs.writeFileSync(out, JSON.stringify({ version, nTensors, nKv, headerBytes: p, meta, tensors }, null, 1));
  if (vocabOut) fs.writeFileSync(vocabOut, JSON.stringify({ tokens: kv['tokenizer.ggml.tokens'], types: kv['tokenizer.ggml.token_type'], merges: kv['tokenizer.ggml.merges'] }));
  console.log(`GGUF v${version}: ${nTensors} tensors, ${nKv} metadata keys, header ${p} bytes`);
}).catch(e => { console.error(String(e.message || e)); process.exit(1); });
