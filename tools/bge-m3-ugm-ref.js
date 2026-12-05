// Float-free reference of llama.cpp b12606 UGM tokenizer (llm_tokenizer_ugm) for the BGE-M3 vocabulary. Data only, no deps.
// usage: node bge-m3-ugm-ref.js VOCAB.json CHARSMAP.bin "text"   (VOCAB.json = {tokens,types} from tools/gguf-header.js --vocab)
'use strict';
const fs = require('fs');
const [vf, cf, ...texts] = process.argv.slice(2);
const V = JSON.parse(fs.readFileSync(vf)); const CM = fs.readFileSync(cf);
// the vocab json from gguf-header has no scores; read them from the sidecar if given via env
const scores = process.env.SCORES ? JSON.parse(fs.readFileSync(process.env.SCORES)) : V.scores;
const enc = new TextEncoder(), dec = new TextDecoder();
const xsz = CM.readUInt32LE(0); const xc = new Uint32Array(xsz / 4);
for (let i = 0; i < xc.length; i++) xc[i] = CM.readUInt32LE(4 + 4 * i);
const repl = CM.subarray(4 + xsz);
const base = i => (xc[i] >>> 10) << ((xc[i] & 512) >>> 6) >>> 0;
const lcheck = i => (xc[i] & ((1 << 31) | 0xff)) >>> 0;
const leaf = i => (xc[i] >>> 8) & 1;
const val = i => (xc[i] & 0x7fffffff) >>> 0;
function normPrefix(b, o) {
  let node = base(0), len = 0, off = 0;
  for (let p = o; p < b.length; p++) {
    const c = b[p]; if (c === 0) break;
    node = (node ^ c) >>> 0; if (lcheck(node) !== c) break;
    const lf = leaf(node); node = (node ^ base(node)) >>> 0;
    if (lf) { len = p - o + 1; off = val(node); }
  }
  if (len > 0) { let e = off; while (repl[e] !== 0) e++; return [repl.subarray(off, e), len]; }
  const c = b[o]; const n = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4; // valid-UTF8 check omitted (inputs here are valid)
  return [b.subarray(o, o + n), n];
}
const SP = [0xE2, 0x96, 0x81];
function normalize(text) {
  const b = enc.encode(text), out = []; let nonws = false, prep = false;
  for (let o = 0; o < b.length;) {
    const [s, used] = normPrefix(b, o);
    for (const c of s) {
      if (c !== 0x20) { if (!nonws) { nonws = true; out.push(...SP); prep = true; } out.push(c); }
      else nonws = false; // remove_extra_whitespaces = true: spaces are dropped
    }
    o += used;
  }
  return Uint8Array.from(out);
}
const trie = new Map(); // piece string -> id (normal/unused only)
let minScore = Infinity;
V.tokens.forEach((t, i) => { const ty = V.types[i]; if (ty === 1) minScore = Math.min(minScore, scores[i]); if (ty === 1 || ty === 4 || ty === 5) trie.set(t, i); });
const unkScore = minScore - 10;
function tokenize(text) {
  const nb = normalize(text); const s = dec.decode(nb); if (!nb.length) return [0, 2];
  // work on code points of the normalized string, byte offsets as in llama.cpp
  const cps = Array.from(s); const boff = [0]; for (const c of cps) boff.push(boff.at(-1) + enc.encode(c).length);
  const n = cps.length; const best = Array.from({ length: n + 1 }, () => ({ id: 3, from: 0, sc: -Infinity })); best[0] = { id: 3, from: 0, sc: 0 };
  for (let i = 0; i < n; i++) {
    let single = false, piece = '';
    for (let j = i; j < n && j - i < 64; j++) {
      piece += cps[j]; const id = trie.get(piece);
      if (id !== undefined) { if (j === i) single = true; const sc = best[i].sc + scores[id]; if (sc > best[j + 1].sc) best[j + 1] = { id, from: i, sc }; }
    }
    if (!single) { const sc = best[i].sc + unkScore; if (sc > best[i + 1].sc) best[i + 1] = { id: 3, from: i, sc }; }
  }
  const out = []; let prevUnk = false; let k = n;
  for (;;) { const t = best[k]; const unk = t.id === 3; if (!(prevUnk && unk)) out.push(t.id); if (t.from === 0) break; prevUnk = unk; k = t.from; }
  return [0, ...out.reverse(), 2];
}
module.exports = { tokenize, normalize };
if (require.main === module) for (const t of texts) console.log(JSON.stringify(t), JSON.stringify(tokenize(t)));
