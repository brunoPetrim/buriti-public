// Test of the `mistral4` rule of tools/cut-model.js (PRIVATE developer tool; pure node, a synthetic GGUF built by tools/lib-a33-test.js, the result re-read by the
// INDEPENDENT reader of that library). Round a54, agent m4. What is covered: the architecture is in ARCHS, the per-layer tensors of Mistral Small 4 (the MLA pair
// attn_q_a/attn_q_b, attn_kv_a_mqa, attn_k_b/attn_v_b and the FUSED experts ffn_gate_up_exps/ffn_down_exps, the router and its bias, the shared expert) are kept
// under their new layer index with the same bytes and the same 3-D shapes, `leading_dense_block_count` stays 0 (every layer is MoE), and an unknown
// architecture is still refused. What is NOT covered: a real mistral4 file (none was read), sharded sources (covered by cut-arch.test.js).
// Run: node tools/cut-mistral4.test.js
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const C = require('./cut-model.js');
const L = require('./lib-a33-test.js');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cut-m4-test-'));
let seq = 0;
const tmpFile = (name) => path.join(tmp, `${seq++}-${name}`);
process.on('exit', () => { try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (_) { /* best effort */ } });

const u32 = (key, v) => ({ key, t: 'u32', v });

/** Per-layer tensors of Mistral Small 4 at toy sizes (F32): [dims in GGUF order]. 4 experts of width 8 over 32 columns, MLA rank 16, 2 heads. */
function layerTensors(i) {
  const p = (s) => `blk.${i}.${s}`;
  const t = (name, dims) => ({ name: p(name), dims, type: 0 });
  return [
    t('attn_q_a.weight', [32, 16]), t('attn_q_a_norm.weight', [16]), t('attn_q_b.weight', [16, 2 * 24]),
    t('attn_kv_a_mqa.weight', [32, 16 + 8]), t('attn_kv_a_norm.weight', [16]),
    t('attn_k_b.weight', [16, 16, 2]), t('attn_v_b.weight', [16, 16, 2]), t('attn_output.weight', [32, 32]),
    t('ffn_norm.weight', [32]), t('ffn_gate_inp.weight', [32, 4]), t('exp_probs_b.bias', [4]),
    t('ffn_gate_up_exps.weight', [32, 16, 4]), t('ffn_down_exps.weight', [8, 32, 4]),
    t('ffn_gate_shexp.weight', [32, 8]), t('ffn_up_shexp.weight', [32, 8]), t('ffn_down_shexp.weight', [8, 32]),
  ];
}

function fixture(nl) {
  const more = [];
  for (let i = 0; i < nl; i++) more.push(...layerTensors(i));
  const m = L.llamaLike(nl, { arch: 'mistral4', moreTensors: more });
  const extra = [u32('mistral4.leading_dense_block_count', 0), u32('mistral4.expert_count', 4), u32('mistral4.expert_used_count', 2)];
  const keys = new Set(extra.map((e) => e.key));
  const kv = m.kv.filter((e) => !keys.has(e.key)).concat(extra);
  return { kv, tensors: m.tensors, file: L.writeGguf(kv, m.tensors) };
}

async function cutBuf(buf, layers) {
  const src = tmpFile('src.gguf');
  const out = tmpFile('out.gguf');
  fs.writeFileSync(src, buf);
  const s = C.localSource(src);
  try {
    const res = await C.cutFile(s, out, { layers, log: () => {}, first: 512 });
    return { res, out: fs.readFileSync(out) };
  } finally { s.close(); }
}

const layerOf = (n) => { const m = /^blk\.(\d+)\.(.*)$/.exec(n); return m ? [Number(m[1]), m[2]] : null; };

test('ARCHS knows mistral4 and still refuses an unknown architecture', async () => {
  assert.ok(C.ARCHS.mistral4);
  const m = L.llamaLike(4, { arch: 'mistral9' });
  await assert.rejects(() => cutBuf(m.file, '0-1'), /not one this tool knows how to cut/);
});

test('mistral4: two layers are cut with every per-layer tensor (fused experts, MLA pair, router bias) under its new index and the same bytes', async () => {
  const m = fixture(6);
  for (const keep of [[0, 1], [1, 4]]) {
    const r = await cutBuf(m.file, keep);
    const a = L.readGguf(m.file);
    const b = L.readGguf(r.out);
    assert.strictEqual(b.kv.get('mistral4.block_count'), 2);
    assert.strictEqual(b.kv.get('mistral4.leading_dense_block_count'), 0, 'every layer is a MoE layer: the dense count stays 0');
    assert.strictEqual(b.kv.get('mistral4.expert_count'), 4);
    const want = [];
    for (const t of a.tensors) {
      const l = layerOf(t.name);
      if (l === null) want.push([t.name, t]);
      else if (keep.includes(l[0])) want.push([`blk.${keep.indexOf(l[0])}.${l[1]}`, t]);
    }
    assert.strictEqual(b.tensors.length, want.length, 'tensor count');
    for (const [name, t] of want) {
      const o = b.tensors.find((x) => x.name === name);
      assert.ok(o, `missing ${name}`);
      assert.deepStrictEqual(o.dims, t.dims, `dims of ${name}`);
      assert.ok(Buffer.compare(o.data, t.data) === 0, `bytes of ${name}`);
    }
    // the fused tensor keeps its 3-D shape (columns, 2 * expert width, experts)
    const fused = b.tensors.find((x) => x.name === 'blk.0.ffn_gate_up_exps.weight');
    assert.deepStrictEqual(fused.dims, [32, 16, 4]);
  }
});

test('mistral4: a layer that does not exist is refused', async () => {
  const m = fixture(4);
  await assert.rejects(() => cutBuf(m.file, [0, 7]));
});
