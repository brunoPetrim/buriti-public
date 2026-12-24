// Tests of the Inkling 2 rules of tools/cut-model.js (round a47; PRIVATE developer tool, pure node, synthetic GGUFs built by tools/lib-a33-test.js, the result re-read by
// the INDEPENDENT reader of that library). What is covered: `inkling2` (block attention residuals every `attn_res.block_size` layers, layer 0 special: a kept layer must
// keep both properties at its new index) and `inkling2_loop` (loop.start / loop.end are layer indices of the core and are rewritten; the loop tensors follow their layers).
// Written, tested only on synthetic files: no real Inkling 2 file was cut.
// Planted defects (BURITI_PLANT_A47_CUT=<n>, read by tools/cut-model.js, off by default); the last test runs this file again with each of them on and requires a failure:
//   1 loop.start / loop.end not rewritten    2 loop.end counts the epilogue layers too    3 the whole-block check of the core is skipped    4 the kind of layer 0 is not special
// Run: node tools/cut-inkling.test.js
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const cp = require('node:child_process');
const C = require('./cut-model.js');
const L = require('./lib-a33-test.js');

const IS_CHILD = process.env.BURITI_A47_CUT_CHILD === '1' || !!process.env.BURITI_PLANT_A47_CUT;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cut-inkling-test-'));
let seq = 0;
const tmpFile = (name) => path.join(tmp, `${seq++}-${name}`);
process.on('exit', () => { try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (_) { /* best effort */ } });
const quiet = () => {};

const NL = 12;
const BLOCK = 2;
const LOOP = { start: 4, end: 8, count: 3, rank: 4 };
const u32 = (key, v) => ({ key, t: 'u32', v });
const arr = (key, v) => ({ key, t: 'arr_u32', v });
const barr = (key, v) => ({ key, t: 'arr_bool', v });

/** An Inkling 2 file of 12 layers (block of 2; per-layer head counts and a sliding-window flag per layer), with the loop keys and the loop tensors of layers 4..7 when `looping`. */
function ink(looping) {
  const arch = looping ? 'inkling2_loop' : 'inkling2';
  const k = (x) => `${arch}.${x}`;
  const heads = Array.from({ length: NL }, (_, i) => 4 + (i % 3));
  const swa = Array.from({ length: NL }, (_, i) => i % 4 !== 3);
  const extra = [u32(k('attn_res.block_size'), BLOCK), arr(k('attention.head_count'), heads), barr(k('attention.sliding_window_pattern'), swa)];
  const more = [];
  if (looping) {
    extra.push(u32(k('loop.count'), LOOP.count), u32(k('loop.start'), LOOP.start), u32(k('loop.end'), LOOP.end), u32(k('loop.gate_rank'), LOOP.rank));
    for (let ip = LOOP.start; ip < LOOP.end; ip++) {
      more.push({ name: `blk.${ip}.loop_msg_query.weight`, dims: [32, 4], type: 0 });
      for (const c of ['q', 'k', 'v', 'ffn']) {
        more.push({ name: `blk.${ip}.loop_${c}_ctrl_down.weight`, dims: [64, LOOP.rank], type: 0 }, { name: `blk.${ip}.loop_${c}_ctrl_gain.weight`, dims: [LOOP.rank, 32], type: 0 },
          { name: `blk.${ip}.loop_${c}_ctrl_forget.weight`, dims: [LOOP.rank, 32], type: 0 });
      }
    }
  }
  const m = L.llamaLike(NL, { arch, moreTensors: more });
  const keys = new Set(extra.map((e) => e.key));
  const kv = m.kv.filter((e) => !keys.has(e.key)).concat(extra);
  return { kv, tensors: m.tensors, file: L.writeGguf(kv, m.tensors), heads, swa, arch };
}

async function cutBuf(buf, layers) {
  const src = tmpFile('src.gguf');
  const out = tmpFile('out.gguf');
  fs.writeFileSync(src, buf);
  const s = C.localSource(src);
  try {
    const res = await C.cutFile(s, out, { layers, log: quiet, first: 512 });
    return { res, out: fs.readFileSync(out) };
  } finally { s.close(); }
}

const layerOf = (n) => { const m = /^blk\.(\d+)\.(.*)$/.exec(n); return m ? [Number(m[1]), m[2]] : null; };

/** Every kept layer tensor is in the output under its new index with the same bytes, every other tensor is unchanged, nothing else is there. */
function verifyTensors(srcBuf, outBuf, keep) {
  const a = L.readGguf(srcBuf);
  const b = L.readGguf(outBuf);
  const want = [];
  for (const t of a.tensors) {
    const l = layerOf(t.name);
    if (l === null) want.push([t.name, t]); else if (keep.includes(l[0])) want.push([`blk.${keep.indexOf(l[0])}.${l[1]}`, t]);
  }
  assert.strictEqual(b.tensors.length, want.length, 'tensor count');
  for (const [name, t] of want) {
    const o = b.tensors.find((x) => x.name === name);
    assert.ok(o, `missing ${name}`);
    assert.deepStrictEqual(o.dims, t.dims, `dims of ${name}`);
    assert.ok(Buffer.compare(o.data, t.data) === 0, `bytes of ${name}`);
  }
  return b;
}

test('ARCHS knows inkling2 and inkling2_loop', () => {
  assert.ok(C.ARCHS.inkling2 && C.ARCHS.inkling2_loop && C.ARCHS.inkling2_loop.keepEdits);
});

test('inkling2: a prefix and whole blocks are cut, the per-layer arrays follow; a list that breaks the block rule or the first-layer rule is refused', async () => {
  const m = ink(false);
  const r = await cutBuf(m.file, '0-3');
  const b = verifyTensors(m.file, r.out, [0, 1, 2, 3]);
  assert.strictEqual(b.kv.get('inkling2.block_count'), 4);
  assert.deepStrictEqual(b.kv.get('inkling2.attention.head_count'), m.heads.slice(0, 4));
  assert.deepStrictEqual(b.kv.get('inkling2.attention.sliding_window_pattern'), m.swa.slice(0, 4));
  // whole blocks of other layers keep the block rule (4 and 5 start a block and its second layer, as 2 and 3 do)
  const r2 = await cutBuf(m.file, [0, 1, 4, 5]);
  const b2 = verifyTensors(m.file, r2.out, [0, 1, 4, 5]);
  assert.deepStrictEqual(b2.kv.get('inkling2.attention.head_count'), [0, 1, 4, 5].map((i) => m.heads[i]));
  // layer 1 would be layer 0 (the layer without an attention-residual query), layer 2 would end a block
  await assert.rejects(() => cutBuf(m.file, [1, 2]), /layer 1 is "mid:1" in the source but would be "first:0"/);
  await assert.rejects(() => cutBuf(m.file, [0, 2, 4]), /layer 2 is "mid:0" in the source but would be "mid:1"/);
  // layer 2 starts a block like layer 0 does, but layer 0 is the one without a query
  await assert.rejects(() => cutBuf(m.file, [2, 3]), /layer 2 is "mid:0" in the source but would be "first:0"/);
});

test('inkling2_loop: loop.start and loop.end follow the kept layers, the loop tensors are renumbered with them, loop.count stays', async () => {
  const m = ink(true);
  const k = 'inkling2_loop.';
  // the prelude block, one core block and the last block (the epilogue): 0 1 | 4 5 | 10 11
  const keep = [0, 1, 4, 5, 10, 11];
  const r = await cutBuf(m.file, keep);
  const b = verifyTensors(m.file, r.out, keep);
  assert.strictEqual(b.kv.get(k + 'block_count'), 6);
  assert.strictEqual(b.kv.get(k + 'loop.start'), 2);
  assert.strictEqual(b.kv.get(k + 'loop.end'), 4);
  assert.strictEqual(b.kv.get(k + 'loop.count'), LOOP.count);
  assert.strictEqual(b.kv.get(k + 'loop.gate_rank'), LOOP.rank);
  // the loop tensors of source layers 4 and 5 are now those of layers 2 and 3, and nothing else has any
  const loopNames = b.tensors.filter((t) => /loop_/.test(t.name)).map((t) => layerOf(t.name)[0]);
  assert.deepStrictEqual([...new Set(loopNames)].sort(), [2, 3]);
  assert.ok(b.tensors.some((t) => t.name === 'blk.2.loop_msg_query.weight') && b.tensors.some((t) => t.name === 'blk.3.loop_ffn_ctrl_forget.weight'));
  assert.deepStrictEqual(b.kv.get(k + 'attention.head_count'), keep.map((i) => m.heads[i]));
  // two core blocks and no epilogue: the core ends at the end of the file
  const r2 = await cutBuf(m.file, [0, 1, 4, 5, 6, 7]);
  const b2 = verifyTensors(m.file, r2.out, [0, 1, 4, 5, 6, 7]);
  assert.strictEqual(b2.kv.get(k + 'loop.start'), 2);
  assert.strictEqual(b2.kv.get(k + 'loop.end'), 6);
  // a file with the loop keys but no layer of the core kept, and a core that is not made of whole blocks, are refused
  await assert.rejects(() => cutBuf(m.file, '0-3'), /keep at least one whole block of the loop core/);
  await assert.rejects(() => cutBuf(m.file, [0, 1, 4, 5, 6]), /whole blocks of 2 layers/);
  // the prefix rule of the architecture still holds for the core (layer 4 would be layer 0)
  await assert.rejects(() => cutBuf(m.file, [4, 5]), /layer 4 is "mid:0" in the source but would be "first:0"/);
});

// ---------------------------------------------------------------- the planted defects
const PLANTS = 4;
test('planted defects: this file fails with each BURITI_PLANT_A47_CUT=1..' + PLANTS, { skip: IS_CHILD ? 'running as the child of the plant test' : false }, () => {
  const missed = [];
  for (let n = 1; n <= PLANTS; n++) {
    const env = Object.assign({}, process.env, { BURITI_PLANT_A47_CUT: String(n), BURITI_A47_CUT_CHILD: '1' });
    const r = cp.spawnSync(process.execPath, [__filename], { env, encoding: 'utf8', timeout: 120000 });
    if (r.status === null) assert.fail(`plant ${n}: the child did not finish (${r.error || 'killed'})`); // a time-out or a spawn failure is never "caught"
    if (r.status === 0) missed.push(n);
  }
  assert.deepStrictEqual(missed, [], 'planted defects that no test caught: ' + missed.join(','));
});
