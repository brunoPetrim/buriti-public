// Tests of tools/gguf-synth.js (synthetic mini models) and tools/gguf-range.js (layer slice by Range requests). Pure node, no network, no
// server, no model: the Range source is an in-memory buffer that records every request.
// An INDEPENDENT GGUF parser (below, DataView based, written without gguf-hdr.js) validates the written files; gguf-hdr.js (the repo's
// own reader) must also accept them. Planted bugs: BURITI_PLANT_A24_SYNTH=1..6 (writer) and BURITI_PLANT_A24_RANGE=1..3 (slicer); every
// one must make a check fail. They are exercised here through the `plant` option, which is the same switch as the env variable.
// Run: node --test tools/gguf-synth.test.js   (exported: the table and the fixtures are exported too)
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const S = require('./gguf-synth.js');
const R = require('./gguf-range.js');
const { parse } = require('./gguf-hdr.js');

// ------------------------------------------------------------------ independent parser and validator

function parseIndep(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let p = 0;
  const u32 = () => { const v = dv.getUint32(p, true); p += 4; return v; };
  const u64 = () => { const v = Number(dv.getBigUint64(p, true)); p += 8; return v; };
  const str = () => { const n = u64(); const s = new TextDecoder().decode(buf.subarray(p, p + n)); p += n; return s; };
  const skipVal = (t) => {
    const sizes = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
    if (t === 8) return str();
    if (t === 9) { const et = u32(); const n = u64(); const a = []; for (let i = 0; i < n; i++) a.push(skipVal(et)); return a; }
    if (!(t in sizes)) throw new Error('bad value type ' + t);
    let v;
    if (t === 4) v = dv.getUint32(p, true); else if (t === 5) v = dv.getInt32(p, true); else if (t === 6) v = dv.getFloat32(p, true); else if (t === 7 || t === 0) v = buf[p];
    p += sizes[t];
    return v;
  };
  assert.strictEqual(String.fromCharCode(...buf.subarray(0, 4)), 'GGUF');
  p = 4;
  const version = u32(); const nT = u64(); const nKV = u64();
  const kv = new Map();
  for (let i = 0; i < nKV; i++) { const k = str(); const t = u32(); kv.set(k, skipVal(t)); }
  const tensors = [];
  for (let i = 0; i < nT; i++) { const name = str(); const nd = u32(); const dims = []; for (let d = 0; d < nd; d++) dims.push(u64()); const type = u32(); const off = u64(); tensors.push({ name, dims, type, off }); }
  return { version, kv, tensors, infoEnd: p };
}

const BYTES = { 0: [1, 4], 1: [1, 2], 8: [32, 34] };
function problems(buf) {
  const out = [];
  let g;
  try { g = parseIndep(buf); } catch (e) { return ['unparseable: ' + e.message]; }
  if (g.version !== 3) out.push('version ' + g.version);
  const dataStart = Math.ceil(g.infoEnd / 32) * 32;
  if (!g.kv.has('general.alignment') && dataStart % 32 !== 0) out.push('data start not aligned');
  // where the data really starts: the padding up to the alignment must be zeros and the first tensor must begin there
  for (let i = g.infoEnd; i < dataStart; i++) if (buf[i] !== 0) out.push('padding before the data is not zero');
  const arch = g.kv.get('general.architecture');
  if (!arch) out.push('no general.architecture');
  const bc = g.kv.get(arch + '.block_count');
  if (bc === undefined) out.push('missing ' + arch + '.block_count');
  const names = new Set();
  let expect = 0;
  for (const t of g.tensors) {
    if (names.has(t.name)) out.push('duplicate ' + t.name);
    names.add(t.name);
    const b = BYTES[t.type];
    if (!b) { out.push(`${t.name}: unexpected type ${t.type}`); continue; }
    const n = t.dims.reduce((p, q) => p * q, 1);
    if (t.dims.some((d) => d < 1)) out.push(t.name + ': empty dim');
    if (t.dims[0] % b[0] !== 0) out.push(`${t.name}: columns not a multiple of the block`);
    const size = (n / b[0]) * b[1];
    if (t.off % 32 !== 0) out.push(`${t.name}: offset ${t.off} not aligned`);
    if (t.off !== expect) out.push(`${t.name}: offset ${t.off}, expected ${expect}`);
    expect = t.off + Math.ceil(size / 32) * 32;
    if (dataStart + t.off + size > buf.length) out.push(`${t.name}: goes past the end of the file`);
  }
  if (dataStart + expect !== buf.length) out.push(`file size ${buf.length}, expected ${dataStart + expect}`);
  if (bc !== undefined) {
    const layers = new Set(g.tensors.map((t) => /^blk\.(\d+)\./.exec(t.name)).filter(Boolean).map((m) => Number(m[1])));
    if (layers.size !== bc || Math.max(...layers) !== bc - 1) out.push(`block_count ${bc} but ${layers.size} layers have tensors`);
  }
  return out;
}

const dims = (g, name) => (g.tensors.find((t) => t.name === name) || { dims: null }).dims;
// hand-written expectations (independent of the table): global names and the per-layer names of a few architectures
const EXPECT = {
  llama: { global: ['token_embd.weight', 'output_norm.weight', 'output.weight'], layer: ['attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_down'].map((x) => x + '.weight'), layers: 2 },
  qwen2: { global: ['token_embd.weight', 'output_norm.weight'], layer: ['attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight', 'attn_q.bias', 'attn_k.bias', 'attn_v.bias', 'ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight'], layers: 2 },
  qwen3: { global: ['token_embd.weight', 'output_norm.weight'], layer: ['attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight', 'attn_q_norm.weight', 'attn_k_norm.weight', 'ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight'], layers: 2 },
  qwen3moe: { global: ['token_embd.weight', 'output_norm.weight'], layer: ['attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight', 'attn_q_norm.weight', 'attn_k_norm.weight', 'ffn_norm.weight', 'ffn_gate_inp.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight'], layers: 2 },
};

function llamaChecks(buf) { // shape checks of the llama file, by hand
  const out = [];
  const g = parseIndep(buf);
  const want = { 'token_embd.weight': [32, 260], 'output.weight': [32, 260], 'output_norm.weight': [32], 'blk.0.attn_q.weight': [32, 32], 'blk.1.attn_k.weight': [32, 16], 'blk.1.ffn_down.weight': [32, 32] };
  for (const [n, d] of Object.entries(want)) if (JSON.stringify(dims(g, n)) !== JSON.stringify(d)) out.push(`${n}: dims ${JSON.stringify(dims(g, n))}, expected ${JSON.stringify(d)}`);
  return out;
}

// ------------------------------------------------------------------ encoder hand cases

function encoderChecks(opts) {
  const out = [];
  const h = (x) => S.f16Bits(x, opts && opts.plant === 5);
  const f16cases = [[1, 0x3c00], [-2, 0xc000], [65504, 0x7bff], [65520, 0x7c00], [Math.pow(2, -24), 0x0001], [0.1, 0x2e66], [1 / 3, 0x3555], [1 + Math.pow(2, -11), 0x3c00], [1 + 3 * Math.pow(2, -11), 0x3c02], [0, 0], [Infinity, 0x7c00]];
  for (const [x, w] of f16cases) { const got = S.f16Bits(Math.fround(x), opts && opts.plant === 5); if (got !== w) out.push(`f16(${x}) = 0x${got.toString(16)}, expected 0x${w.toString(16)}`); }
  void h;
  // the file encoder goes through the same path
  const e = S.encode(1, [1 + 3 * Math.pow(2, -11), -2], 2, opts);
  if (e.readUInt16LE(0) !== 0x3c02 || e.readUInt16LE(2) !== 0xc000) out.push('encode F16 bytes differ');
  // Q8_0 by hand: amax 127 -> d = 1 (f16 0x3c00), values round half away from zero
  const v = new Array(32).fill(0); v[0] = 127; v[1] = 2.5; v[2] = -2.5; v[3] = 0.4; v[4] = -127;
  const q = S.encode(8, v, 32, opts);
  if (q.length !== 34) out.push('Q8_0 block is ' + q.length + ' bytes');
  else {
    if (q.readUInt16LE(0) !== 0x3c00) out.push('Q8_0 scale bytes');
    const want = [127, 3, -3, 0, -127, 0];
    want.forEach((w, i) => { if (q.readInt8(2 + i) !== w) out.push(`Q8_0 q[${i}] = ${q.readInt8(2 + i)}, expected ${w}`); });
  }
  const z = S.encode(8, new Array(32).fill(0), 32, opts);
  if (z.length === 34 && (z.readUInt16LE(0) !== 0 || z.subarray(2).some((b) => b !== 0))) out.push('Q8_0 of zeros');
  const f = S.encode(0, [1.5, -0.25], 2, opts);
  if (f.readFloatLE(0) !== 1.5 || f.readFloatLE(4) !== -0.25) out.push('F32 bytes');
  return out;
}

// ------------------------------------------------------------------ the checks of the writer, with an optional planted bug

function writerChecks(plant) {
  const o = plant ? { plant } : { plant: 0 };
  const out = [];
  out.push(...encoderChecks(o));
  const buf = S.build('llama', Object.assign({ seed: 7 }, o));
  out.push(...problems(buf));
  try { out.push(...llamaChecks(buf)); } catch (e) { out.push('llama shapes: ' + e.message); }
  return out;
}

test('the encoders match hand cases and a clean file has no problem', () => {
  assert.deepStrictEqual(writerChecks(0), []);
});

test('planted writer bugs are all caught (alignment, offset, dtype size, missing key, rounding, dims)', () => {
  for (const plant of [1, 2, 3, 4, 5, 6]) assert.ok(writerChecks(plant).length > 0, `planted bug ${plant} was not caught`);
});

test('every architecture of the table writes a valid file that the repo reader and the independent parser agree on', () => {
  for (const arch of Object.keys(S.TABLE.archs)) {
    const buf = S.build(arch, S.fixtureOpts(arch));
    assert.deepStrictEqual(problems(buf), [], arch);
    const g = parseIndep(buf);
    const h = parse(buf); // gguf-hdr.js, the repo's own reader
    assert.strictEqual(h.tensors.length, g.tensors.length, arch);
    assert.strictEqual(h.align, 32);
    assert.strictEqual(h.dataStart, Math.ceil(g.infoEnd / 32) * 32, arch);
    h.tensors.forEach((t, i) => { assert.strictEqual(t.name, g.tensors[i].name); assert.deepStrictEqual(t.dims, g.tensors[i].dims); assert.strictEqual(t.off, g.tensors[i].off); });
    assert.strictEqual(h.kv.find((e) => e.k === 'general.architecture').v, arch);
    // deterministic: the same seed gives the same bytes, another seed does not
    assert.ok(buf.equals(S.build(arch, S.fixtureOpts(arch))), arch + ' not deterministic');
    assert.ok(!buf.equals(S.build(arch, { seed: 12345 })), arch + ' ignores the seed');
  }
});

test('names of llama, qwen2, qwen3 and qwen3moe equal the hand-written lists, no more and no less', () => {
  for (const [arch, e] of Object.entries(EXPECT)) {
    const g = parseIndep(S.build(arch, S.fixtureOpts(arch)));
    const want = [...e.global];
    for (let i = 0; i < e.layers; i++) for (const n of e.layer) want.push(`blk.${i}.${n}`);
    assert.deepStrictEqual(g.tensors.map((t) => t.name).sort(), want.sort(), arch);
  }
});

test('lfm2 has convolution tensors on the conv layers and attention tensors on the others (layer kinds follow head_count_kv)', () => {
  const g = parseIndep(S.build('lfm2', S.fixtureOpts('lfm2')));
  const kv = g.kv.get('lfm2.attention.head_count_kv');
  assert.deepStrictEqual(kv, [0, 0, 1, 0, 1]);
  kv.forEach((k, i) => {
    const has = (n) => g.tensors.some((t) => t.name === `blk.${i}.${n}`);
    assert.strictEqual(has('shortconv.in_proj.weight'), k === 0, 'conv tensors of layer ' + i);
    assert.strictEqual(has('attn_q.weight'), k > 0, 'attention tensors of layer ' + i);
  });
  assert.deepStrictEqual(dims(g, 'blk.0.shortconv.in_proj.weight'), [32, 96]);
  assert.deepStrictEqual(dims(g, 'blk.0.shortconv.conv.weight'), [3, 32]);
  assert.strictEqual(g.tensors.find((t) => t.name === 'blk.0.shortconv.conv.weight').type, 0, 'conv taps are F32');
});

test('gemma4 has the per-layer head sizes of the sliding and the full layers, and the proportional rope_freqs', () => {
  const g = parseIndep(S.build('gemma4', S.fixtureOpts('gemma4')));
  assert.deepStrictEqual(dims(g, 'blk.0.attn_q.weight'), [32, 2 * 16]);
  assert.deepStrictEqual(dims(g, 'blk.1.attn_q.weight'), [32, 2 * 32]);
  assert.deepStrictEqual(dims(g, 'blk.1.attn_q_norm.weight'), [32]);
  assert.deepStrictEqual(dims(g, 'rope_freqs.weight'), [16]);
  assert.deepStrictEqual(g.kv.get('gemma4.attention.sliding_window_pattern'), [1, 0]);
});

test('the committed fixtures are exactly what the writer produces (tools/fixtures/synth)', () => {
  const dir = path.join(__dirname, 'fixtures', 'synth');
  for (const arch of Object.keys(S.TABLE.archs)) {
    const f = path.join(dir, arch + '.gguf');
    assert.ok(fs.existsSync(f), `missing ${f}: run node tools/gguf-synth.js fixtures`);
    assert.ok(fs.readFileSync(f).equals(S.build(arch, S.fixtureOpts(arch))), `${arch}.gguf is out of date: run node tools/gguf-synth.js fixtures`);
  }
  const extra = fs.readdirSync(dir).filter((x) => x.endsWith('.gguf') && !(x.slice(0, -5) in S.TABLE.archs));
  assert.deepStrictEqual(extra, [], 'fixtures of architectures that are not in the table');
});

// ------------------------------------------------------------------ the table against the Rust loaders (text search)

function rustSources() {
  const out = [];
  const walk = (d) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else if (e.name.endsWith('.rs')) out.push(fs.readFileSync(p, 'utf8')); } };
  const root = path.join(__dirname, '..', 'src');
  if (!fs.existsSync(root)) return null;
  walk(root);
  return out.join('\n');
}

/** Names and keys of the table that no Rust source mentions as a string literal. The per-layer stem is accepted too (`"attn_q"` of a loop over names). */
function driftOf(table, rs) {
  const miss = [];
  const lit = (s) => rs.includes('"' + s + '"');
  const litPrefix = (s) => rs.includes('"' + s); // a literal that starts with it (format strings like "gemma4.{k}")
  for (const [arch, def] of Object.entries(table.archs)) {
    if (!lit(arch)) miss.push(`${arch}: the architecture name is not a literal in the sources`);
    const metas = (function exp(l) { return l.flatMap((e) => (typeof e === 'string' ? exp(table.groups[e.slice(1)]) : [e])); })(def.meta);
    for (const m of metas) {
      const k = m.k.replace('{a}.', '');
      if (m.k.startsWith('{a}.')) { if (!lit(k) && !litPrefix(k)) miss.push(`${arch}: key ${k}`); } else if (!lit(m.k) && !litPrefix(m.k)) miss.push(`${arch}: key ${m.k}`);
    }
    const tens = (function exp(l) { return l.flatMap((e) => (typeof e === 'string' ? exp(table.groups[e.slice(1)]) : [e])); })(def.tensors);
    for (const t of tens) {
      const rest = t.n.replace('blk.{i}.', '');
      const stem = rest.replace(/\.(weight|bias)$/, '');
      if (!(lit(rest) || lit(stem) || lit(t.n))) miss.push(`${arch}: tensor ${t.n}`);
    }
  }
  return miss;
}

test('the architecture table agrees with the Rust loaders (every name and key is a literal in src/)', (t) => {
  const rs = rustSources();
  if (rs === null) { t.skip('no src/ next to tools/'); return; }
  assert.deepStrictEqual(driftOf(S.TABLE, rs), []);
});

test('the drift check itself sees a renamed tensor, a renamed key and an unknown architecture (planted)', (t) => {
  const rs = rustSources();
  if (rs === null) { t.skip('no src/ next to tools/'); return; }
  const bad = JSON.parse(JSON.stringify(S.TABLE));
  bad.archs.llama.tensors[0].n = 'token_embedding_zz.weight';
  bad.archs.llama.meta[1] = { k: '{a}.block_countt', t: 'u32', v: 'L' };
  bad.archs.nonexistent_arch_zz = bad.archs.qwen2;
  const miss = driftOf(bad, rs).join('\n');
  assert.match(miss, /token_embedding_zz/);
  assert.match(miss, /block_countt/);
  assert.match(miss, /nonexistent_arch_zz/);
});

test('the expression evaluator has no eval: arithmetic, variables, errors', () => {
  assert.strictEqual(S.evalExpr('H*HD+2', { H: 4, HD: 16 }), 66);
  assert.strictEqual(S.evalExpr('(E+E)/2', { E: 8 }), 8);
  assert.throws(() => S.evalExpr('E/3', { E: 8 }), /not an integer/);
  assert.throws(() => S.evalExpr('process.exit()', {}), /bad expression|unknown/);
  assert.throws(() => S.evalExpr('X', {}), /unknown variable/);
});

// ------------------------------------------------------------------ the Range slicer, on an in-memory source

function memSource(buf) {
  const log = [];
  return { size: buf.length, log, read: async (start, len) => { log.push([start, len]); return Buffer.from(buf.subarray(start, start + len)); }, close() {} };
}
const tmpFile = (tag) => path.join(os.tmpdir(), `buriti-a24-${process.pid}-${tag}.gguf`);

async function slice(arch, from, to, o) {
  const src = memSource(S.build(arch, { seed: 3, layers: from }));
  const out = tmpFile(arch + from + to + (o && o.plant ? 'p' + o.plant : ''));
  try {
    const r = await R.sliceLayers(src, out, to, o);
    return { r, src, bytes: fs.readFileSync(out) };
  } finally { try { fs.unlinkSync(out); } catch (e) { /* not written */ } }
}

test('a slice of the first N layers is byte-identical to the writer asked for N layers (arrays of per-layer keys included)', async () => {
  for (const [arch, from, to] of [['llama', 5, 2], ['qwen2', 4, 1], ['qwen3moe', 3, 2], ['lfm2', 6, 3], ['gemma4', 6, 2], ['gemma3', 4, 3]]) {
    const { bytes } = await slice(arch, from, to, { firstRead: 700 }); // a small first read: the header is fetched by growing requests
    const want = S.build(arch, { seed: 3, layers: to });
    assert.ok(bytes.equals(want), `${arch} ${from}->${to}: ${bytes.length} bytes, expected ${want.length}; ${bytes.equals(want)}`);
    assert.deepStrictEqual(problems(bytes), [], arch);
  }
});

test('the slice never requests the bytes of the dropped layers and fetches less than the file', async () => {
  const full = S.build('llama', { seed: 3, layers: 6 });
  const g = parseIndep(full);
  const dataStart = Math.ceil(g.infoEnd / 32) * 32;
  const dropped = g.tensors.filter((t) => /^blk\.([2-9])\./.test(t.name));
  const { r, src } = await slice('llama', 6, 2, { firstRead: 4096 });
  for (const [a, len] of src.log) {
    for (const t of dropped) {
      const size = (t.dims.reduce((p, q) => p * q, 1) / BYTES[t.type][0]) * BYTES[t.type][1];
      const lo = dataStart + t.off, hi = lo + size;
      assert.ok(a + len <= lo || a >= hi, `a request [${a}, ${a + len}) overlaps the dropped tensor ${t.name}`);
    }
  }
  assert.ok(r.fetched < full.length * 0.7, `fetched ${r.fetched} of ${full.length}`);
  assert.strictEqual(r.sourceSize, full.length);
});

test('the caps refuse: download, source size, header size, N not below the layer count', async () => {
  const buf = S.build('llama', { seed: 3, layers: 5 });
  const out = tmpFile('caps');
  const mk = () => memSource(buf);
  let s = mk();
  await assert.rejects(R.sliceLayers(s, out, 2, { maxDownload: 20000, firstRead: 4096 }), /max-download/);
  // the tensor ranges must not have been requested at all when the plan is already over the cap
  const g = parseIndep(buf);
  const dataStart = Math.ceil(g.infoEnd / 32) * 32;
  assert.ok(s.log.every(([a]) => a < dataStart), 'a tensor range was fetched although the cap refused the slice');
  s = mk();
  await assert.rejects(R.sliceLayers(s, out, 2, { maxSource: 1000 }), /max-source/);
  assert.strictEqual(s.log.length, 0, 'the source was read although it is above the limit');
  s = mk();
  await assert.rejects(R.sliceLayers(s, out, 2, { maxHeader: 1000, firstRead: 600 }), /max-header/);
  s = mk();
  await assert.rejects(R.sliceLayers(s, out, 5, {}), /not below the layer count/);
  await assert.rejects(R.sliceLayers(s, out, 0, {}), /positive integer/);
  assert.ok(!fs.existsSync(out), 'a refused slice left a file behind');
});

test('planted slicer bugs are caught (one layer too many, block_count unchanged, tensors copied from the wrong range)', async () => {
  const want = S.build('llama', { seed: 3, layers: 2 });
  for (const plant of [1, 2, 3]) {
    let caught = false;
    try { const { bytes } = await slice('llama', 5, 2, { plant }); caught = !bytes.equals(want) || problems(bytes).length > 0; } catch (e) { caught = true; }
    assert.ok(caught, `planted slicer bug ${plant} was not caught`);
  }
});

test('the url source needs a Content-Range and sends Range headers (fake fetch)', async () => {
  const buf = S.build('llama', { seed: 3, layers: 3 });
  const seen = [];
  const fake = async (url, init) => {
    const m = /bytes=(\d+)-(\d+)/.exec(init.headers.Range);
    seen.push(init.headers.Range);
    const a = Number(m[1]), b = Math.min(Number(m[2]), buf.length - 1);
    const body = buf.subarray(a, b + 1);
    return { status: 206, headers: { get: (k) => (k.toLowerCase() === 'content-range' ? `bytes ${a}-${b}/${buf.length}` : null) }, arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.length) };
  };
  const src = await R.urlSource('https://example.invalid/model.gguf', fake);
  assert.strictEqual(src.size, buf.length);
  const out = tmpFile('url');
  try {
    await R.sliceLayers(src, out, 1, {});
    assert.ok(fs.readFileSync(out).equals(S.build('llama', { seed: 3, layers: 1 })));
  } finally { try { fs.unlinkSync(out); } catch (e) { /* none */ } }
  assert.ok(seen.every((r) => /^bytes=\d+-\d+$/.test(r)));
  await assert.rejects(R.urlSource('https://example.invalid/x', async () => ({ status: 200, headers: { get: () => null }, arrayBuffer: async () => new ArrayBuffer(0) })), /Content-Range/);
});
