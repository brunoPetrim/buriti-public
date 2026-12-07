// Reads a GGUF header (metadata + tensor infos) from a file that may be truncated after the header.
// Usage: node gguf-hdr.js file [--kv] [--tensors] [--filter regex]
// Exports parse(buf) for the slicer. Data only: nothing is executed from the file.
'use strict';
const fs = require('fs');

function parse(buf) {
  let p = 0;
  const u32 = () => { const v = buf.readUInt32LE(p); p += 4; return v; };
  const u64 = () => { const v = Number(buf.readBigUInt64LE(p)); p += 8; return v; };
  const str = () => { const n = u64(); const s = buf.toString('utf8', p, p + n); p += n; return s; };
  const rd = (t) => {
    switch (t) {
      case 0: return buf.readUInt8(p++);
      case 1: return buf.readInt8(p++);
      case 2: { const v = buf.readUInt16LE(p); p += 2; return v; }
      case 3: { const v = buf.readInt16LE(p); p += 2; return v; }
      case 4: return u32();
      case 5: { const v = buf.readInt32LE(p); p += 4; return v; }
      case 6: { const v = buf.readFloatLE(p); p += 4; return v; }
      case 7: return buf.readUInt8(p++) !== 0;
      case 8: return str();
      case 9: { const et = u32(); const n = u64(); const a = []; for (let i = 0; i < n; i++) a.push(rd(et)); return { arr: a, et }; }
      case 10: return u64();
      case 11: { const v = Number(buf.readBigInt64LE(p)); p += 8; return v; }
      case 12: { const v = buf.readDoubleLE(p); p += 8; return v; }
      default: throw new Error('bad type ' + t);
    }
  };
  if (buf.toString('latin1', 0, 4) !== 'GGUF') throw new Error('not GGUF');
  p = 4;
  const version = u32();
  const nT = u64();
  const nKV = u64();
  const kv = [];
  for (let i = 0; i < nKV; i++) { const k = str(); const t = u32(); const metaStart = p; const v = rd(t); kv.push({ k, t, v, start: metaStart }); }
  const tensors = [];
  for (let i = 0; i < nT; i++) {
    const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32(); const off = u64();
    tensors.push({ name, dims, type, off });
  }
  const infoEnd = p;
  let align = 32;
  const a = kv.find((x) => x.k === 'general.alignment'); if (a) align = a.v;
  const dataStart = Math.ceil(infoEnd / align) * align;
  return { version, kv, tensors, infoEnd, dataStart, align };
}
module.exports = { parse };

if (require.main === module) {
  const f = process.argv[2];
  const fd = fs.openSync(f, 'r');
  const size = fs.fstatSync(fd).size;
  const buf = Buffer.alloc(Math.min(size, 200 * 1024 * 1024));
  fs.readSync(fd, buf, 0, buf.length, 0);
  const h = parse(buf);
  const filt = process.argv.includes('--filter') ? new RegExp(process.argv[process.argv.indexOf('--filter') + 1]) : null;
  console.log('version', h.version, 'tensors', h.tensors.length, 'dataStart', h.dataStart);
  if (process.argv.includes('--kv')) for (const e of h.kv) {
    if (e.k.startsWith('tokenizer.ggml.') && e.v && e.v.arr) { console.log(e.k, '[array', e.v.arr.length, ']'); continue; }
    if (filt && !filt.test(e.k)) continue;
    const s = typeof e.v === 'string' && e.v.length > 120 ? e.v.slice(0, 120) + '...' : (e.v && e.v.arr ? JSON.stringify(e.v.arr) : e.v);
    console.log(e.k, '=', s);
  }
  if (process.argv.includes('--tensors')) for (const t of h.tensors) { if (!filt || filt.test(t.name)) console.log(t.name, t.dims.join('x'), 'type', t.type, 'off', t.off); }
}
