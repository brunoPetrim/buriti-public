#!/usr/bin/env node
// Synthetic mini-model writer (round a24, ROADMAP item 11). Writes a valid GGUF v3 file with the REAL metadata keys and tensor names
// of an architecture (tools/gguf-arch-table.json), deterministic pseudo-random weights from a seed, F32 / F16 / Q8_0 tensors, a tiny
// vocabulary and a chat template. Plain node, no dependencies, no Python; it only writes a data file and never runs anything.
//
//   node tools/gguf-synth.js <arch|all> <out file or dir> [--seed N] [--dtype f32|f16|q8_0] [--layers N]
//   node tools/gguf-synth.js fixtures            writes tools/fixtures/synth/<arch>.gguf for every arch (the Rust smoke test reads them)
//
// The weights are NOT a model: they only make the loader and the forward pass run (and be compared bit for bit between paths).
// The table is cross-checked against the Rust loaders by tools/gguf-synth.test.js (names and keys found by text search).
'use strict';
const fs = require('fs');
const path = require('path');

const TABLE = JSON.parse(fs.readFileSync(path.join(__dirname, 'gguf-arch-table.json'), 'utf8'));
const ALIGN = 32;
const T_F32 = 0, T_F16 = 1, T_Q8_0 = 8;
const DTYPES = { f32: T_F32, f16: T_F16, q8_0: T_Q8_0 };
// (elements per block, bytes per block) of the types the writer produces
const BLOCK = { [T_F32]: [1, 4], [T_F16]: [1, 2], [T_Q8_0]: [32, 34] };

function plantId(opts) { return opts && opts.plant !== undefined ? opts.plant : Number(process.env.BURITI_PLANT_A24_SYNTH || 0); }

// ------------------------------------------------------------------ encoders

const f32a = new Float32Array(1);
const u32a = new Uint32Array(f32a.buffer);

/** float32 -> IEEE half bits, round to nearest even (inf and nan kept; the plant 5 truncates instead). */
function f16Bits(x, truncate) {
  f32a[0] = x;
  const b = u32a[0];
  const sign = (b >>> 16) & 0x8000;
  const e = (b >>> 23) & 0xff;
  let m = b & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  const ne = e - 127 + 15;
  if (ne >= 31) return sign | 0x7c00;
  if (ne <= 0) {
    if (ne < -10) return sign;
    m |= 0x800000;
    const shift = 14 - ne;
    let h = m >>> shift;
    const rem = m & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    if (!truncate && (rem > half || (rem === half && (h & 1)))) h++;
    return sign | h;
  }
  let h = (ne << 10) | (m >>> 13);
  const rem = m & 0x1fff;
  if (!truncate && (rem > 0x1000 || (rem === 0x1000 && (h & 1)))) h++;
  return sign | h;
}

/** IEEE half bits -> number (used by the tests to read the files back). */
function f16ToNumber(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return s * m * Math.pow(2, -24);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}

const roundAway = (x) => (x < 0 ? -Math.floor(-x + 0.5) : Math.floor(x + 0.5)); // Rust f32::round: half away from zero

/** Encodes `vals` (rows of `cols` values) as ggml type `ty`. Returns a Buffer. */
function encode(ty, vals, cols, opts) {
  const plant = plantId(opts);
  if (ty === T_F32) {
    const b = Buffer.alloc(vals.length * 4);
    vals.forEach((v, i) => b.writeFloatLE(v, i * 4));
    return b;
  }
  if (ty === T_F16) {
    const b = Buffer.alloc(vals.length * 2);
    vals.forEach((v, i) => b.writeUInt16LE(f16Bits(Math.fround(v), plant === 5), i * 2));
    return b;
  }
  if (ty === T_Q8_0) {
    if (cols % 32 !== 0 || vals.length % 32 !== 0) throw new Error(`Q8_0 needs columns that are a multiple of 32, got ${cols}`);
    const bs = plant === 3 ? 33 : 34; // plant 3: a block of the wrong size
    const b = Buffer.alloc((vals.length / 32) * bs);
    for (let o = 0; o < vals.length; o += 32) {
      let amax = 0;
      for (let k = 0; k < 32; k++) amax = Math.max(amax, Math.abs(vals[o + k]));
      const d = Math.fround(amax / 127);
      const id = d === 0 ? 0 : Math.fround(1 / d);
      const p = (o / 32) * bs;
      b.writeUInt16LE(f16Bits(d), p);
      for (let k = 0; k < 32; k++) {
        const q = Math.max(-127, Math.min(127, roundAway(Math.fround(vals[o + k] * id))));
        if (p + 2 + k < p + bs) b.writeInt8(q, p + 2 + k);
      }
    }
    return b;
  }
  throw new Error('type ' + ty);
}

// ------------------------------------------------------------------ deterministic weights

function hash32(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; } return h >>> 0; }
function makeRng(seed, name) {
  let st = (hash32(name) ^ Math.imul(seed >>> 0, 2654435761)) >>> 0;
  if (st === 0) st = 1;
  return () => { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; st ^= st >>> 15; st = Math.imul(st, 2246822519) >>> 0; return (st >>> 0) / 4294967296 * 2 - 1; }; // [-1, 1)
}

function values(name, kind, n, cols, seed, extra) {
  const r = makeRng(seed, name);
  const out = new Array(n);
  const mat = 1.5 / Math.sqrt(cols) * 1.7;
  for (let i = 0; i < n; i++) {
    let v;
    if (kind === 'mat') v = r() * mat;
    else if (kind === 'emb') v = r() * (extra && extra.embScale ? extra.embScale : mat);
    else if (name.endsWith('.bias')) v = r() * 0.2;
    else if (name.endsWith('shortconv.conv.weight')) v = r() * 0.9;
    else if (name.endsWith('ssm_conv1d.weight')) v = r() * 0.5;
    else if (name.endsWith('.ssm_a')) v = -0.5 - 0.25 * (r() + 1); // -exp(A_log): negative
    else if (name.includes('ffn_gate_inp')) v = r() * mat;
    else if (name.endsWith('layer_output_scale.weight')) v = 0.6 + 0.8 * (r() * 0.5 + 0.5);
    else v = 1 + r() * 0.3; // norms
    out[i] = Math.fround(v);
  }
  return out;
}

// ------------------------------------------------------------------ vocabularies

function byteChars() {
  const out = []; let n = 0;
  for (let b = 0; b < 256; b++) {
    const printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    out.push(printable ? String.fromCharCode(b) : String.fromCharCode(255 + (++n)));
  }
  return out;
}
const CHATML = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
const LLAMA3 = "{% for m in messages %}{{ '<|start_header_id|>' + m['role'] + '<|end_header_id|>\\n\\n' + m['content'] + '<|eot_id|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}";
const GEMMA = "{{ bos_token }}{% for m in messages %}{{ '<start_of_turn>' + m['role'] + '\\n' + m['content'] + '<end_of_turn>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}";
const GEMMA4 = "{{- bos_token -}}{{- '<|turn>' + role + '\\n' -}}{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- endif -%}";

function vocabBpe(arch) {
  const llama = arch === 'bpe-llama';
  const tokens = byteChars();
  const types = tokens.map(() => 1);
  const ctrl = llama ? ['<|begin_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>'] : ['<|im_start|>', '<|im_end|>', '<|endoftext|>'];
  for (const c of ctrl) { tokens.push(c); types.push(3); }
  return {
    size: tokens.length,
    meta: [
      { k: 'tokenizer.ggml.model', t: 'str', v: 'gpt2' }, { k: 'tokenizer.ggml.pre', t: 'str', v: llama ? 'llama-bpe' : 'qwen2' },
      { k: 'tokenizer.ggml.tokens', t: 'arr_str', v: tokens }, { k: 'tokenizer.ggml.merges', t: 'arr_str', v: ['z z'] },
      { k: 'tokenizer.ggml.token_type', t: 'arr_i32', v: types },
      { k: 'tokenizer.ggml.bos_token_id', t: 'u32', v: 256 }, { k: 'tokenizer.ggml.eos_token_id', t: 'u32', v: llama ? 259 : 257 },
      { k: 'tokenizer.ggml.add_bos_token', t: 'bool', v: llama },
      { k: 'tokenizer.chat_template', t: 'str', v: llama ? LLAMA3 : CHATML },
    ],
  };
}

function vocabSpm() {
  const tokens = ['<pad>', '<eos>', '<bos>', '<unk>'];
  const types = [3, 3, 3, 3];
  for (let b = 0; b < 256; b++) { tokens.push('<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>'); types.push(6); }
  for (let c = 97; c <= 122; c++) { tokens.push(String.fromCharCode(c)); types.push(1); }
  for (const s of ['<start_of_turn>', '<end_of_turn>', '▁']) { tokens.push(s); types.push(s.startsWith('<') ? 3 : 1); }
  return {
    size: tokens.length,
    meta: [
      { k: 'tokenizer.ggml.model', t: 'str', v: 'llama' }, { k: 'tokenizer.ggml.tokens', t: 'arr_str', v: tokens },
      { k: 'tokenizer.ggml.scores', t: 'arr_f32', v: tokens.map(() => 0) }, { k: 'tokenizer.ggml.token_type', t: 'arr_i32', v: types },
      { k: 'tokenizer.ggml.bos_token_id', t: 'u32', v: 2 }, { k: 'tokenizer.ggml.eos_token_id', t: 'u32', v: 1 },
      { k: 'tokenizer.ggml.add_bos_token', t: 'bool', v: true }, { k: 'tokenizer.ggml.add_space_prefix', t: 'bool', v: false },
      { k: 'tokenizer.chat_template', t: 'str', v: GEMMA },
    ],
  };
}

function vocabGemma4() {
  const tokens = ['<pad>', '<eos>', '<bos>', '<unk>', '<mask>', '<|turn>', '<turn|>', '<|think|>', '<|channel>', '<channel|>', '<|tool_response>', '<tool_response|>', '<|tool_call>', '<tool_call|>', '<|"|>'];
  const types = [3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4];
  for (let b = 0; b < 256; b++) { tokens.push('<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>'); types.push(6); }
  for (const s of ['▁', '\n', '\n\n', '\n\n\n']) { tokens.push(s); types.push(1); }
  for (let c = 97; c <= 122; c++) { tokens.push(String.fromCharCode(c)); types.push(1); }
  for (const s of ['bc', 'ab', '▁a', 'ca', 'é']) { tokens.push(s); types.push(1); }
  return {
    size: tokens.length,
    meta: [
      { k: 'tokenizer.ggml.model', t: 'str', v: 'gemma4' }, { k: 'tokenizer.ggml.tokens', t: 'arr_str', v: tokens },
      { k: 'tokenizer.ggml.scores', t: 'arr_f32', v: tokens.map(() => 0) }, { k: 'tokenizer.ggml.token_type', t: 'arr_i32', v: types },
      { k: 'tokenizer.ggml.merges', t: 'arr_str', v: ['b c', 'a b', '▁ a', 'c a'] },
      { k: 'tokenizer.ggml.bos_token_id', t: 'u32', v: 2 }, { k: 'tokenizer.ggml.eos_token_id', t: 'u32', v: 1 },
      { k: 'tokenizer.ggml.unknown_token_id', t: 'u32', v: 3 }, { k: 'tokenizer.ggml.padding_token_id', t: 'u32', v: 0 },
      { k: 'tokenizer.ggml.add_bos_token', t: 'bool', v: true }, { k: 'tokenizer.ggml.add_space_prefix', t: 'bool', v: false },
      { k: 'tokenizer.chat_template', t: 'str', v: GEMMA4 },
    ],
  };
}

function vocabLfm2() {
  const bc = byteChars();
  const sp = bc[32];
  const tokens = bc.slice();
  tokens.push('th', 'the', sp + 'the');
  const specials = ['<|startoftext|>', '<|im_start|>', '<|im_end|>', '<|endoftext|>'];
  tokens.push(...specials);
  const types = tokens.map((_, i) => (i >= tokens.length - specials.length ? 3 : 1));
  return {
    size: tokens.length,
    meta: [
      { k: 'tokenizer.ggml.model', t: 'str', v: 'gpt2' }, { k: 'tokenizer.ggml.pre', t: 'str', v: 'lfm2' },
      { k: 'tokenizer.ggml.tokens', t: 'arr_str', v: tokens }, { k: 'tokenizer.ggml.merges', t: 'arr_str', v: ['t h', 'th e', sp + ' the'] },
      { k: 'tokenizer.ggml.token_type', t: 'arr_i32', v: types },
      { k: 'tokenizer.ggml.bos_token_id', t: 'u32', v: tokens.length - 4 }, { k: 'tokenizer.ggml.eos_token_id', t: 'u32', v: tokens.length - 2 },
      { k: 'tokenizer.chat_template', t: 'str', v: CHATML.replace('{% for', '{{ bos_token }}{% for') },
    ],
  };
}


/** Byte-level BPE (gpt2) vocabulary with the given control tokens appended; 'eos'/'bos' name one of them. */
function vocabBytes(o) {
  const tokens = byteChars();
  const types = tokens.map(() => 1);
  for (const c of o.ctrl) { tokens.push(c); types.push(3); }
  const id = (c) => { const i = tokens.indexOf(c); if (i < 0) throw new Error('missing control token ' + c); return i; };
  const meta = [
    { k: 'tokenizer.ggml.model', t: 'str', v: 'gpt2' }, { k: 'tokenizer.ggml.pre', t: 'str', v: o.pre },
    { k: 'tokenizer.ggml.tokens', t: 'arr_str', v: tokens }, { k: 'tokenizer.ggml.merges', t: 'arr_str', v: ['z z'] },
    { k: 'tokenizer.ggml.token_type', t: 'arr_i32', v: types },
    { k: 'tokenizer.ggml.eos_token_id', t: 'u32', v: id(o.eos) },
  ];
  if (o.bos) meta.push({ k: 'tokenizer.ggml.bos_token_id', t: 'u32', v: id(o.bos) });
  meta.push({ k: 'tokenizer.chat_template', t: 'str', v: o.template });
  return { size: tokens.length, meta };
}
const OLMO = "{% for m in messages %}{{ '<|' + m['role'] + '|>\\n' + m['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}";
const GRANITE = "{% set truncate_history_thinking = truncate_history_thinking | default(true) %}" + CHATML;
const TEKKEN = "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'system' %}{{ '[SYSTEM_PROMPT]' + m['content'] + '[/SYSTEM_PROMPT]' }}{% elif m['role'] == 'user' %}{{ '[INST]' + m['content'] + '[/INST]' }}{% else %}{{ m['content'] + eos_token }}{% endif %}{% endfor %}";
const DEEPSEEK = "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}{{ 'User: ' + m['content'] + '\\n\\n' }}{% elif m['role'] == 'assistant' %}{{ 'Assistant: ' + m['content'] + eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";
const LFM3 = "{{- bos_token -}}{%- set enable_thinking = enable_thinking | default(true) -%}{%- for message in messages %}{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' -}}{%- if enable_thinking -%}{{- '<think>' -}}{%- else -%}{{- '<think></think>' -}}{%- endif -%}{%- endif %}";
const HARMONY = "{% for m in messages %}{{ '<|start|>' + m['role'] + '<|message|>' + m['content'] + '<|end|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant<|channel|>' }}{% endif %}";
const PHI3 = "{% for m in messages %}{{ '<|' + m['role'] + '|>\\n' + m['content'] + '<|end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}";

/** SentencePiece vocabulary of the Phi-3 mini layout: specials, byte tokens, letters and the four role tags. */
function vocabPhi3() {
  const v = vocabSpm();
  const tokens = v.meta.find((m) => m.k === 'tokenizer.ggml.tokens').v.slice();
  const types = v.meta.find((m) => m.k === 'tokenizer.ggml.token_type').v.slice();
  for (const s of ['<|system|>', '<|user|>', '<|assistant|>', '<|end|>', '<|endoftext|>']) { tokens.push(s); types.push(3); }
  const over = { 'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.token_type': types, 'tokenizer.ggml.scores': tokens.map(() => 0), 'tokenizer.chat_template': PHI3 };
  return { size: tokens.length, meta: v.meta.map((m) => (m.k in over ? Object.assign({}, m, { v: over[m.k] }) : m)) };
}

function vocabLfm3() {
  const v = vocabLfm2();
  return { size: v.size, meta: v.meta.map((m) => (m.k === 'tokenizer.chat_template' ? Object.assign({}, m, { v: LFM3 }) : m)) };
}

const BOS_DS = '<\uff5cbegin\u2581of\u2581sentence\uff5c>', EOS_DS = '<\uff5cend\u2581of\u2581sentence\uff5c>';

/** The chat template of a published file (the loaders of these two architectures accept no invented one). */
const realTemplate = (n) => fs.readFileSync(path.join(__dirname, 'fixtures', 'templates', n + '.jinja'), 'utf8').replace(/\r\n/g, '\n');

const VOCABS = { 'spm-phi3': vocabPhi3, lfm3: vocabLfm3, 
  'bpe-olmo': () => vocabBytes({ pre: 'olmo', ctrl: ['<|assistant|>', '<|user|>', '<|endoftext|>'], eos: '<|endoftext|>', template: OLMO }),
  'bpe-granite': () => vocabBytes({ pre: 'granite-docling', ctrl: ['<|im_start|>', '<|im_end|>', '<|endoftext|>'], eos: '<|endoftext|>', template: GRANITE }),
  tekken: () => vocabBytes({ pre: 'tekken', ctrl: ['<s>', '</s>', '[INST]', '[/INST]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]'], bos: '<s>', eos: '</s>', template: TEKKEN }),
  deepseek: () => vocabBytes({ pre: 'deepseek-llm', ctrl: [BOS_DS, EOS_DS], bos: BOS_DS, eos: EOS_DS, template: DEEPSEEK }),
  mellum: () => vocabBytes({ pre: 'mellum2', ctrl: ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>'], bos: '<|endoftext|>', eos: '<|im_end|>', template: realTemplate('mellum2') }),
  minicpm5: () => vocabBytes({ pre: 'minicpm5', ctrl: ['<s>', '</s>', '<|im_start|>', '<|im_end|>', '<think>', '</think>'], bos: '<s>', eos: '</s>', template: realTemplate('minicpm5') }),
  harmony: () => vocabBytes({ pre: 'gpt-4o', ctrl: ['<|start|>', '<|end|>', '<|message|>', '<|channel|>', '<|return|>', '<|call|>', '<|constrain|>', '<|endoftext|>'], eos: '<|return|>', template: HARMONY }),
  'bpe-llama': () => vocabBpe('bpe-llama'), 'bpe-qwen': () => vocabBpe('bpe-qwen'), 'spm-gemma': vocabSpm, gemma4: vocabGemma4, lfm2: vocabLfm2 };

// ------------------------------------------------------------------ expressions (no eval): numbers, names, + - * / and parentheses

function evalExpr(src, vars) {
  const toks = String(src).match(/[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[()+\-*/]/g);
  if (!toks || toks.join('') !== String(src).replace(/\s+/g, '')) throw new Error('bad expression: ' + src);
  let i = 0;
  const atom = () => {
    const t = toks[i++];
    if (t === '(') { const v = sum(); if (toks[i++] !== ')') throw new Error('missing ) in ' + src); return v; }
    if (/^\d/.test(t)) return Number(t);
    if (!(t in vars)) throw new Error(`unknown variable ${t} in ${src}`);
    return vars[t];
  };
  const prod = () => { let v = atom(); while (toks[i] === '*' || toks[i] === '/') { const o = toks[i++]; const r = atom(); v = o === '*' ? v * r : v / r; } return v; };
  const sum = () => { let v = prod(); while (toks[i] === '+' || toks[i] === '-') { const o = toks[i++]; const r = prod(); v = o === '+' ? v + r : v - r; } return v; };
  const v = sum();
  if (i !== toks.length) throw new Error('trailing tokens in ' + src);
  if (!Number.isInteger(v)) throw new Error(`expression ${src} is not an integer: ${v}`);
  return v;
}

function expand(list) { // resolves "@group" references of the table
  const out = [];
  for (const e of list) {
    if (typeof e === 'string' && e.startsWith('@')) out.push(...expand(TABLE.groups[e.slice(1)]));
    else out.push(e);
  }
  return out;
}

// ------------------------------------------------------------------ the plan: metadata and tensors of one architecture

/** Returns { arch, vars, meta: [{k,t,v}], tensors: [{name, dims, kind, ty, vals}] } without any bytes encoded yet. */
function plan(arch, o) {
  o = o || {};
  const def = TABLE.archs[arch];
  if (!def) throw new Error(`unknown architecture ${arch}; known: ${Object.keys(TABLE.archs).join(', ')}`);
  const spec = Object.assign({}, def.spec, o.spec || {});
  if (o.layers) spec.kinds = Array.from({ length: o.layers }, (_, i) => def.spec.kinds[i % def.spec.kinds.length]);
  const voc = VOCABS[def.vocab]();
  const vars = Object.assign({}, spec, { L: spec.kinds.length, V: voc.size });
  const kinds = spec.kinds;
  const lists = {
    kv_per_layer: kinds.map((k) => (k === 'conv' ? 0 : arch === 'gemma4' ? (k === 'swa' ? spec.KV_S : spec.KV_F) : spec.KV)),
    ff_per_layer: kinds.map(() => spec.FF),
    swa_flags: kinds.map((k) => k === 'swa'),
  };
  const meta = [];
  for (const e of expand(def.meta)) {
    const k = e.k.replace('{a}', arch);
    let v;
    if (e.t === 'str') v = String(e.v).replace('{a}', arch);
    else if (e.t === 'bool') v = !!e.v;
    else if (e.t.startsWith('arr_')) v = lists[e.v];
    else v = typeof e.v === 'number' ? e.v : evalExpr(e.v, vars);
    meta.push({ k, t: e.t, v });
  }
  meta.push(...voc.meta);
  const dtype = o.dtype || spec.dtype;
  const seed = o.seed === undefined ? 1 : o.seed;
  const tensors = [];
  const lv = (kind) => Object.assign({}, vars, (def.layer_vars && def.layer_vars[kind]) ? Object.fromEntries(Object.entries(def.layer_vars[kind]).map(([a, b]) => [a, vars[b]])) : { HDL: vars.HD, KVL: vars.KV });
  const flat = expand(def.tensors);
  const one = (e, i, kind) => {
    const name = e.n.replace('{i}', String(i));
    const v = i === undefined ? vars : lv(kind);
    const dims = e.d.map((x) => evalExpr(x, v));
    const n = dims.reduce((p, q) => p * q, 1);
    const cols = dims[0];
    let ty = T_F32;
    if (e.k === 'mat' || e.k === 'emb') ty = DTYPES[dtype];
    if (ty === T_Q8_0 && cols % 32 !== 0) ty = T_F16;
    let vals;
    if (e.special === 'rope_freqs') { const nrot = vars.HD_F / 8; vals = Array.from({ length: n }, (_, j) => (j < nrot ? 1 : 1e30)); vals = vals.map(Math.fround); }
    else if (e.special === 'rope_freqs_half') vals = Array.from({ length: n }, (_, j) => Math.fround(j < n / 2 ? 1 : 1e30));
    else vals = values(name, e.k, n, cols, seed, e.k === 'emb' ? { embScale: o.embScale } : undefined);
    tensors.push({ name, dims, kind: e.k, ty, vals });
  };
  for (const e of flat) if (!e.n.includes('{i}')) one(e);
  for (let i = 0; i < kinds.length; i++) {
    for (const e of flat) {
      if (!e.n.includes('{i}')) continue;
      if (e.on && !(Array.isArray(e.on) ? e.on.includes(kinds[i]) : e.on === kinds[i])) continue;
      one(e, i, kinds[i]);
    }
  }
  return { arch, vars, meta, tensors };
}

// ------------------------------------------------------------------ the GGUF writer

const wU32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0); return b; };
const wU64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b; };
const wStr = (s) => { const t = Buffer.from(s, 'utf8'); return Buffer.concat([wU64(t.length), t]); };
const GT = { u32: 4, i32: 5, f32: 6, bool: 7, str: 8, arr: 9 };

function wValue(t, v) {
  switch (t) {
    case 'u32': return wU32(v);
    case 'f32': { const b = Buffer.alloc(4); b.writeFloatLE(v); return b; }
    case 'bool': return Buffer.from([v ? 1 : 0]);
    case 'str': return wStr(v);
    case 'arr_str': return Buffer.concat([wU32(GT.str), wU64(v.length), ...v.map(wStr)]);
    case 'arr_i32': return Buffer.concat([wU32(GT.i32), wU64(v.length), ...v.map((x) => { const b = Buffer.alloc(4); b.writeInt32LE(x); return b; })]);
    case 'arr_f32': return Buffer.concat([wU32(GT.f32), wU64(v.length), ...v.map((x) => { const b = Buffer.alloc(4); b.writeFloatLE(x); return b; })]);
    case 'arr_bool': return Buffer.concat([wU32(GT.bool), wU64(v.length), Buffer.from(v.map((x) => (x ? 1 : 0)))]);
    default: throw new Error('meta type ' + t);
  }
}
const metaTypeId = (t) => (t.startsWith('arr_') ? GT.arr : GT[t]);

/** Serialises a plan to GGUF v3 bytes. `opts.plant` (or BURITI_PLANT_A24_SYNTH) breaks the file on purpose: see the planted bugs in the test. */
function write(p, opts) {
  const plant = plantId(opts);
  const kv = [];
  for (const m of p.meta) {
    if (plant === 4 && m.k.endsWith('.block_count')) continue; // plant 4: a missing key
    kv.push(wStr(m.k), wU32(metaTypeId(m.t)), wValue(m.t, m.v));
  }
  const nKv = p.meta.length - (plant === 4 ? 1 : 0);
  const datas = p.tensors.map((t, idx) => {
    let dims = t.dims;
    if (plant === 6 && idx === 0) dims = dims.slice().reverse(); // plant 6: the first tensor has its dims swapped
    return { t, dims, data: encode(t.ty, t.vals, t.dims[0], opts) };
  });
  const infos = [];
  let off = 0;
  datas.forEach(({ t, dims, data }, idx) => {
    let o = off;
    if (plant === 2 && idx === 1) o += ALIGN; // plant 2: a wrong offset
    infos.push(wStr(t.name), wU32(dims.length), ...dims.map(wU64), wU32(t.ty), wU64(o));
    off += Math.ceil(data.length / ALIGN) * ALIGN;
  });
  const head = Buffer.concat([Buffer.from('GGUF'), wU32(3), wU64(p.tensors.length), wU64(nKv), ...kv, ...infos]);
  const al = plant === 1 ? ALIGN - 1 : ALIGN; // plant 1: the data section starts at an unaligned position
  const dataStart = Math.ceil(head.length / al) * al;
  const parts = [head, Buffer.alloc(dataStart - head.length)];
  for (const { data } of datas) parts.push(data, Buffer.alloc(Math.ceil(data.length / ALIGN) * ALIGN - data.length));
  return Buffer.concat(parts);
}

function build(arch, o) { return write(plan(arch, o), o); }

// ------------------------------------------------------------------ CLI

if (require.main === module) {
  const a = process.argv.slice(2);
  const opt = (n) => { const i = a.indexOf(n); return i < 0 ? undefined : a[i + 1]; };
  const o = {};
  if (opt('--seed') !== undefined) o.seed = parseInt(opt('--seed'), 10);
  if (opt('--dtype') !== undefined) o.dtype = opt('--dtype');
  if (opt('--layers') !== undefined) o.layers = parseInt(opt('--layers'), 10);
  const [what, out] = a;
  if (what === 'fixtures') {
    const dir = path.join(__dirname, 'fixtures', 'synth');
    fs.mkdirSync(dir, { recursive: true });
    for (const arch of Object.keys(TABLE.archs)) { const b = build(arch, fixtureOpts(arch)); fs.writeFileSync(path.join(dir, arch + '.gguf'), b); console.log(arch, b.length, 'bytes'); }
  } else if (what && out) {
    const archs = what === 'all' ? Object.keys(TABLE.archs) : [what];
    for (const arch of archs) {
      const file = what === 'all' ? path.join(out, arch + '.gguf') : out;
      if (what === 'all') fs.mkdirSync(out, { recursive: true });
      const b = build(arch, o); fs.writeFileSync(file, b); console.log('wrote', file, b.length, 'bytes');
    }
  } else { console.error('usage: node tools/gguf-synth.js <arch|all|fixtures> [out] [--seed N] [--dtype f32|f16|q8_0] [--layers N]\narchs: ' + Object.keys(TABLE.archs).join(', ')); process.exit(2); }
}

/** The options of the committed fixtures: a fixed seed per architecture (the node test regenerates them and compares the bytes). */
function fixtureOpts(arch) { return { seed: 0x5eed0000 + hash32(arch) % 1000 }; }

module.exports = { TABLE, plan, write, build, encode, f16Bits, f16ToNumber, evalExpr, expand, fixtureOpts, hash32, BLOCK, DTYPES, ALIGN };
