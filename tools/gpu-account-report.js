#!/usr/bin/env node
'use strict';
// GPU accounting report (PRIVATE tool, ROADMAP item 125 step 1). Node standard library only; it runs nothing but reads a JSON file.
//
//   node tools/gpu-account-report.js <accounting.json>     the file written with BURITI_GPU_ACCOUNT_OUT=<path> by the driver test
//   node tools/gpu-account-report.js --self-test            canned JSON, checks the numbers, exit 1 on a mismatch
//
// Where the time of one token (or one prefill batch) goes, from the host's point of view:
//   cpu              host work outside the GPU (inputs, building steps, scaling logits, sampling), without the queue writes inside it
//   uploads          host time inside queue writes (host to device)
//   gpu compute      the sum of the GPU times of the steps (timestamp queries, level 2), scaled to the token count and capped at the
//                    host time of the GPU passes. Without a profile (level 1) it is UNKNOWN: the whole GPU-pass time is then shown as an
//                    upper bound and the verdict says so.
//   waiting          what is left of the host time of the GPU passes: submission and fence latency, the readback copy, the gaps between
//                    steps, plus whatever the isolated-step times underestimate. Readback time cannot be split from this on the decode fast path.
// Exit code 0 unless the self-test fails or the file cannot be read.

const fs = require('fs');

// planted defects for the test (BURITI_PLANT_A34_GPU1=<n>, ids 11 to 15; the Rust ones are 1 to 8)
const plant = (n) => process.env.BURITI_PLANT_A34_GPU1 === String(n);

const pct = (a, b) => (b > 0 ? (a / b) * 100 : 0);
const ms = (ns) => ns / 1e6;
const f1 = (x) => x.toFixed(1);
const f3 = (x) => x.toFixed(3);

function sum(rows, k) {
  return rows.reduce((s, r) => s + (r[k] || 0), 0);
}

// One phase of the JSON -> numbers (all times in ns, totals over the whole run unless it says per token).
function analyzePhase(name, ph, weightBytes) {
  const tokens = ph.tokens || 0;
  const host = ph.rows.filter((r) => !r.profiled);
  const prof = ph.rows.filter((r) => r.profiled);
  if (tokens === 0 && host.length === 0) return null;
  const n = Math.max(tokens, 1);
  const cpuRows = host.filter((r) => r.place === 'cpu');
  const gpuRows = host.filter((r) => r.place === 'gpu');
  const wall = sum(host, 'wall_ns');
  const gpuWall = sum(gpuRows, 'wall_ns');
  const uploadAll = sum(host, 'upload_ns');
  const uploadInGpu = sum(gpuRows, 'upload_ns');
  const uploadInCpu = uploadAll - uploadInGpu;
  const cpu = Math.max(0, sum(cpuRows, 'wall_ns') - uploadInCpu);
  const profTokens = ph.profiled_tokens || 0;
  const profGpu = sum(prof, 'gpu_ns');
  const haveProfile = profTokens > 0 && prof.length > 0;
  const room = Math.max(0, gpuWall - uploadInGpu);
  let compute;
  if (haveProfile) compute = Math.min((profGpu / profTokens) * tokens, room);
  else compute = room; // upper bound: all of the GPU-pass time
  const waiting = Math.max(0, room - compute);
  const transferBytes = plant(14) ? sum(host, 'down_bytes') : sum(host, 'up_bytes') + sum(host, 'down_bytes');
  const bytesDivisor = plant(13) ? host.length || 1 : n;
  // ops that stayed on the CPU, ranked by time
  const cpuOps = cpuRows
    .map((r) => ({ op: r.op, ns: r.wall_ns, count: r.count, up: r.up_bytes, down: r.down_bytes }))
    .sort((a, b) => (plant(12) ? a.ns - b.ns : b.ns - a.ns));
  // GPU time per op kind (profiled), summed over layers
  const byOp = new Map();
  for (const r of prof) {
    const e = byOp.get(r.op) || { op: r.op, ns: 0, steps: 0 };
    e.ns += r.gpu_ns;
    e.steps += r.count;
    byOp.set(r.op, e);
  }
  const gpuOps = [...byOp.values()].sort((a, b) => b.ns - a.ns);
  const layers = new Set(prof.filter((r) => r.layer !== null && r.layer !== undefined).map((r) => r.layer)).size;
  return {
    name, tokens, wall, cpu, uploads: uploadAll, compute, waiting, haveProfile, profTokens, layers,
    submits: sum(host, 'submits'), fences: sum(host, 'fences'),
    up: sum(host, 'up_bytes'), down: sum(host, 'down_bytes'),
    transferBytesPerToken: transferBytes / bytesDivisor,
    weightBytes: weightBytes || 0,
    cpuOps, gpuOps,
  };
}

function analyze(j) {
  if (!j || j.version !== 1 || !j.phases) throw new Error('not a version 1 accounting file');
  const out = { meta: j.meta || {}, noTimestamps: !!j.no_timestamps, phases: {} };
  for (const name of Object.keys(j.phases)) {
    const a = analyzePhase(name, j.phases[name], (j.meta || {}).weight_bytes);
    if (a) out.phases[name] = a;
  }
  return out;
}

// The items that are not GPU compute, biggest first: [{label, ns}].
function otherItems(a) {
  const items = [];
  for (const o of a.cpuOps) items.push({ label: `the CPU step "${o.op}"`, ns: o.ns });
  items.push({ label: 'uploads (host to device)', ns: a.uploads });
  items.push({ label: 'waiting on the device (readback copy, submission and fence latency)', ns: a.waiting });
  // a CPU op's own queue writes are already counted in `uploads`: show the CPU part without them
  return items.sort((x, y) => y.ns - x.ns);
}

function verdict(a) {
  if (a.wall <= 0) return `${a.name}: nothing was accounted.`;
  const notCompute = plant(11) ? a.compute : a.wall - a.compute;
  const share = pct(notCompute, a.wall);
  const items = otherItems(a);
  const big = items[0];
  const bound = a.haveProfile ? '' : ' (UPPER BOUND on the GPU share: no per-op profile, run with BURITI_GPU_ACCOUNT=2)';
  if (!a.haveProfile) {
    // without a profile the GPU compute is the whole GPU-pass time; the items other than waiting are all that can be named
    const named = items.filter((i) => !i.label.startsWith('waiting'));
    const top = named[0] || big;
    return `${a.name}: at most ${Math.round(100 - pct(a.wall - notCompute, a.wall))}% of the time is not the GPU pass; the biggest outside item is ${top.label}, ${f1(pct(top.ns, a.wall))}%${bound}.`;
  }
  return `${a.name}: ${Math.round(share)}% of the ${a.tokens === 1 ? 'token' : 'per-token'} time is not GPU compute: the biggest item is ${big.label}, ${f1(pct(big.ns, a.wall))}%.`;
}

function render(res) {
  const L = [];
  const m = res.meta;
  L.push('GPU accounting report');
  for (const k of Object.keys(m)) L.push(`  ${k}: ${m[k]}`);
  if (res.noTimestamps) L.push('  note: the adapter has no timestamp queries; profiled GPU times are host wall times of each step alone');
  for (const name of Object.keys(res.phases)) {
    const a = res.phases[name];
    const n = Math.max(a.tokens, 1);
    L.push('');
    L.push(`== ${a.name}: ${a.tokens} tokens, ${f3(ms(a.wall) / n)} ms per token accounted (${f1(a.tokens / Math.max(a.wall / 1e9, 1e-12))} tokens/s of accounted time) ==`);
    L.push('  where the time goes' + (a.haveProfile ? '' : ' (no per-op profile: GPU compute is an upper bound)'));
    const row = (label, ns) => L.push(`    ${label.padEnd(18)} ${f3(ms(ns) / n).padStart(9)} ms/token  ${f1(pct(ns, a.wall)).padStart(5)}%`);
    row('gpu compute', a.compute);
    row('transfers (uploads)', a.uploads);
    row('waiting on device', a.waiting);
    row('cpu', a.cpu);
    L.push(`  submissions per token ${f1(a.submits / n)}, fences per token ${f1(a.fences / n)}`);
    L.push('  ops that stayed on the CPU, by time:');
    if (a.cpuOps.length === 0) L.push('    (none)');
    for (const o of a.cpuOps) L.push(`    ${o.op.padEnd(40)} ${f3(ms(o.ns) / n).padStart(9)} ms/token  ${f1(pct(o.ns, a.wall)).padStart(5)}%`);
    if (a.gpuOps.length) {
      L.push(`  GPU time per op kind (one profiled pass of ${a.profTokens} tokens over ${a.layers} layers):`);
      const tot = a.gpuOps.reduce((s, o) => s + o.ns, 0);
      for (const o of a.gpuOps) L.push(`    ${o.op.padEnd(40)} ${f3(ms(o.ns) / Math.max(a.profTokens, 1)).padStart(9)} ms/token  ${f1(pct(o.ns, tot)).padStart(5)}%`);
    }
    const w = a.weightBytes;
    const per = a.transferBytesPerToken;
    L.push(`  transfers: ${f1(a.up / n / 1024)} KB up and ${f1(a.down / n / 1024)} KB down per token (${f1(per / 1024)} KB together)` +
      (w > 0 ? `; the model's weights are ${f1(w / 1048576)} MiB, so the per-token traffic is ${(pct(per, w)).toFixed(4)}% of the weights` : ''));
    L.push('  verdict: ' + verdict(a));
  }
  return L.join('\n');
}

// ------------------------------------------------------------------------------------------------ self-test

const row = (o) => Object.assign({ layer: null, op: '', place: 'cpu', profiled: false, count: 1, wall_ns: 0, gpu_ns: 0, up_bytes: 0, down_bytes: 0, submits: 0, fences: 0, wait_ns: 0, upload_ns: 0 }, o);

function canned() {
  const prof = [];
  for (let l = 0; l < 2; l++) {
    prof.push(row({ layer: l, op: 'qkv matmul', place: 'gpu', profiled: true, count: 3, gpu_ns: 150000, wall_ns: 200000 }));
    prof.push(row({ layer: l, op: 'attention', place: 'gpu', profiled: true, count: 1, gpu_ns: 100000, wall_ns: 150000 }));
    prof.push(row({ layer: l, op: 'mlp matmuls', place: 'gpu', profiled: true, count: 3, gpu_ns: 400000, wall_ns: 450000 }));
  }
  prof.push(row({ op: 'lm_head', place: 'gpu', profiled: true, gpu_ns: 100000, wall_ns: 120000 }));
  return {
    version: 1,
    meta: { model: 'canned.gguf', weight_bytes: 1000000000 },
    no_timestamps: false,
    phases: {
      decode: {
        tokens: 10,
        profiled_tokens: 1,
        rows: [
          row({ op: 'inputs', place: 'cpu', count: 10, wall_ns: 1000000, upload_ns: 200000, up_bytes: 4000 }),
          row({ op: 'gpu pass + readback logits', place: 'gpu', count: 10, wall_ns: 20000000, wait_ns: 19000000, down_bytes: 400000, submits: 10, fences: 10 }),
          row({ op: 'scale logits', place: 'cpu', count: 10, wall_ns: 300000 }),
          row({ op: 'sampling', place: 'cpu', count: 10, wall_ns: 500000 }),
        ].concat(prof),
      },
      prefill: { tokens: 0, profiled_tokens: 0, rows: [] },
    },
  };
}

function selfTest() {
  const fail = [];
  const eq = (what, got, want, tol) => {
    const ok = typeof want === 'number' ? Math.abs(got - want) <= (tol === undefined ? 1e-6 : tol) : got === want;
    if (!ok) fail.push(`${what}: got ${JSON.stringify(got)}, wanted ${JSON.stringify(want)}`);
  };
  const res = analyze(canned());
  const a = res.phases.decode;
  eq('prefill phase with nothing is dropped', Object.keys(res.phases).join(','), 'decode');
  eq('wall', a.wall, 21800000);
  eq('cpu without its uploads', a.cpu, 1600000);
  eq('uploads', a.uploads, 200000);
  // profile: (150+100+400)*2 layers + 100 = 1.4 ms for 1 token, scaled to 10 tokens = 14 ms
  eq('gpu compute', a.compute, 14000000);
  eq('waiting', a.waiting, 6000000);
  eq('shares add up to the whole', a.cpu + a.uploads + a.compute + a.waiting, a.wall);
  eq('submits', a.submits, 10);
  eq('fences', a.fences, 10);
  eq('bytes per token', a.transferBytesPerToken, 40400);
  eq('cpu ops ranked, biggest first', a.cpuOps.map((o) => o.op).join(','), 'inputs,sampling,scale logits');
  eq('gpu ops ranked, biggest first', a.gpuOps.map((o) => o.op).join(','), 'mlp matmuls,qkv matmul,attention,lm_head');
  eq('layers seen', a.layers, 2);
  const v = verdict(a);
  if (!/36% of the per-token time is not GPU compute/.test(v)) fail.push('verdict share: ' + v);
  if (!/biggest item is waiting on the device/.test(v)) fail.push('verdict item: ' + v);
  const text = render(res);
  for (const want of ['gpu compute', 'transfers (uploads)', 'waiting on device', 'ops that stayed on the CPU', 'sampling', 'GPU time per op kind', 'verdict:', '0.0040% of the weights']) {
    if (!text.includes(want)) fail.push('the report lacks ' + JSON.stringify(want));
  }
  // level 1 (no profile): the GPU share is an upper bound and the verdict says so
  const c1 = canned();
  c1.phases.decode.profiled_tokens = 0;
  c1.phases.decode.rows = c1.phases.decode.rows.filter((r) => !r.profiled);
  const a1 = analyze(c1).phases.decode;
  eq('level 1 compute = whole GPU pass', a1.compute, 20000000);
  eq('level 1 waiting', a1.waiting, 0);
  if (!/UPPER BOUND/.test(verdict(a1))) fail.push('level 1 verdict must say upper bound: ' + verdict(a1));
  let threw = false;
  try {
    analyze({ version: 2 });
  } catch (e) {
    threw = true;
  }
  if (!threw) fail.push('a file of another version must be refused');
  return fail;
}

function main(argv) {
  if (argv.includes('--self-test')) {
    const fail = selfTest();
    if (fail.length) {
      console.error('SELF-TEST FAILED:\n  ' + fail.join('\n  '));
      return 1;
    }
    console.log('gpu-account-report self-test: ok');
    return 0;
  }
  const file = argv.find((a) => !a.startsWith('--'));
  if (!file) {
    console.error('usage: node tools/gpu-account-report.js <accounting.json> | --self-test');
    return 1;
  }
  let j;
  try {
    j = JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (e) {
    console.error('cannot read ' + file + ': ' + e.message);
    return 1;
  }
  console.log(render(analyze(j)));
  return 0;
}

module.exports = { analyze, render, verdict, selfTest, canned };
if (require.main === module) process.exit(main(process.argv.slice(2)));
