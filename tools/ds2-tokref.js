#!/usr/bin/env node
// Independent reference of the DeepSeek-V2 tokenizer ("deepseek-llm" pre-tokenizer + byte-level BPE), for the tests of the own engine.
// It applies the real regular expressions of the model's tokenizer.json with the JavaScript regex engine (nothing of the Rust code is
// shared), cutting every piece with each expression in turn, then merges bytes with the GGUF merge list.
//
//   node tools/ds2-tokref.js TOKENIZER.json TEXTS.json OUT.json [VOCAB.json]
//
// TOKENIZER.json = the tokenizer.json of DeepSeek-V2-Lite-Chat (its pre_tokenizer gives the expressions); TEXTS.json = a JSON list of
// strings; VOCAB.json (optional, `node tools/gguf-header.js FILE OUT --vocab VOCAB.json`) = {tokens, merges}: with it the output also has
// the token ids. OUT.json = [{text, pieces, ids?}]. Data only: it reads three JSON files and writes one.
'use strict';
const fs = require('fs');
const [tokFile, textsFile, outFile, vocabFile] = process.argv.slice(2);
if (!tokFile || !textsFile || !outFile) { console.error('usage: node tools/ds2-tokref.js TOKENIZER.json TEXTS.json OUT.json [VOCAB.json]'); process.exit(2); }
const tj = JSON.parse(fs.readFileSync(tokFile, 'utf8'));
const pre = tj.pre_tokenizer.pretokenizers;
const regs = [0, 1, 2, 3, 4].map(i => new RegExp(pre[i].pattern.Regex, 'gu'));
regs.push(/\p{N}+/gu); // llama.cpp's last expression (the Hugging Face file splits digits one by one: same ids, no merge joins two digits)

function cutAll(pieces, re) {
  const out = [];
  for (const p of pieces) {
    let last = 0;
    re.lastIndex = 0;
    for (const m of p.matchAll(re)) {
      if (m[0].length === 0) continue;
      if (m.index > last) out.push(p.slice(last, m.index));
      out.push(m[0]);
      last = m.index + m[0].length;
    }
    if (last < p.length) out.push(p.slice(last));
  }
  return out;
}
const split = text => regs.reduce((ps, re) => cutAll(ps, re), text.length ? [text] : []);

// GPT-2 byte <-> unicode table
const bs = [];
for (let b = 33; b <= 126; b++) bs.push(b);
for (let b = 161; b <= 172; b++) bs.push(b);
for (let b = 174; b <= 255; b++) bs.push(b);
const cs = bs.slice();
let n = 0;
for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
const enc = new Map(bs.map((b, i) => [b, String.fromCodePoint(cs[i])]));

let ids = null;
if (vocabFile) {
  const v = JSON.parse(fs.readFileSync(vocabFile, 'utf8'));
  const rank = new Map(v.merges.map((m, i) => [m, i]));
  const tid = new Map(v.tokens.map((t, i) => [t, i]));
  ids = piece => {
    let syms = Array.from(Buffer.from(piece, 'utf8')).map(b => enc.get(b));
    for (;;) {
      let best = -1, bi = -1;
      for (let i = 0; i + 1 < syms.length; i++) { const r = rank.get(syms[i] + ' ' + syms[i + 1]); if (r !== undefined && (best < 0 || r < best)) { best = r; bi = i; } }
      if (bi < 0) break;
      syms.splice(bi, 2, syms[bi] + syms[bi + 1]);
    }
    return syms.map(s => tid.get(s));
  };
}
const texts = JSON.parse(fs.readFileSync(textsFile, 'utf8'));
const out = texts.map(text => {
  const pieces = split(text);
  const r = { text, pieces };
  if (ids) r.ids = pieces.flatMap(ids);
  return r;
});
fs.writeFileSync(outFile, JSON.stringify(out, null, 1));
console.log('wrote', out.length, 'cases to', outFile);
