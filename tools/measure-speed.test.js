// Pure parts of tools/measure-speed.js: parsing, the interleaved plan and the summary. No model, no program is run.
// Planted bugs: BURITI_PLANT_A28_MSPEED=1 (the plan stops rotating), 2 (a failed record counts as measured).
'use strict';

const assert = require('assert');
const m = require('./measure-speed.js');

const plant = Number(process.env.BURITI_PLANT_A28_MSPEED || 0);

const bench = '| model | size | params | backend | threads | test | t/s |\n| llama 1B | 762 MiB | 1.24 B | CPU | 4 | pp512 | 72.20 +- 0.00 |\n| llama 1B | 762 MiB | 1.24 B | CPU | 4 | tg64 | 14.70 +- 0.00 |\n';
assert.deepStrictEqual(m.parseLlamaBench(bench), { pp: 72.2, tg: 14.7 });
assert.strictEqual(m.parseLlamaBench('pp512 | 70'), null);

const own = 'PREFILL round=0 tokens=512 batch=32 threads=4 secs=10.000 tok_s=51.20 mul_s=8.000 act_quant_s=0.100 attention_s=1.000 silu_s=0.050 rest_s=0.950 by_format=Q4_K:6.000,Q6_K:2.000 logits=00ff\nGEN round=0 tokens=64 secs=4.000 tok_s=16.00 logits=abcd\n';
const p = m.parseBuriti(own);
assert.strictEqual(p.pp, 51.2);
assert.strictEqual(p.tg, 16);
assert.strictEqual(p.by_format, 'Q4_K:6.000,Q6_K:2.000');
assert.strictEqual(p.logits, '00ff');
assert.strictEqual(m.parseBuriti('PREFILL tok_s=1'), null);
// the line glued to the libtest prefix (seen in a real run)
assert.deepStrictEqual(m.parseBuriti('test native::prefill_bench::bench_prefill_real ... ' + own), p);

const spec = 'BENCH greedy       code-fix   OFF   8.64 tok/s  ON  14.74 tok/s  ratio 1.71  drafts  30 proposed  112 accepted   94 (84%)  generated 128  identical true  rounds off=[8.6] on=[14.7]\n';
assert.deepStrictEqual(m.parseSpec(spec), [{ sampling: 'greedy', prompt: 'code-fix', off: 8.64, on: 14.74, ratio: 1.71, drafts: 30, proposed: 112, accepted: 94, identical: true }]);
assert.strictEqual(m.parseSpec(''), null);

assert.strictEqual(m.median([3, 1, 2]), 2);
assert.strictEqual(m.median([4, 1, 2, 3]), 2.5);

const models = [{ name: 'a' }, { name: 'b' }];
let plan = m.plan('119', models, 3);
if (plant == 1) plan = plan.map((j, i) => Object.assign({}, j, { config: m.CONFIGS_119[i % 3].id }));
assert.strictEqual(plan.length, 3 * 2 * 3);
assert.deepStrictEqual([0, 1, 2].map((r) => plan.filter((j) => j.model === 'a' && j.round === r)[0].config), ['llama', 'buriti', 'noskip'], 'the order rotates');
assert.strictEqual(new Set(plan.map(m.key)).size, plan.length);
const p50 = m.plan('50', [{ name: 'a' }], 2);
assert.strictEqual(p50.length, 2 * 2 * m.CONFIGS_50.length);
assert.strictEqual(p50[0].config, 'default:batch16');
assert.strictEqual(p50[2 * m.CONFIGS_50.length].config, 'batch16', 'the pair order alternates');
assert.strictEqual(m.plan('120', models, 3).length, 2);

const rec = (step, config, round, data, ok = true) => ({ step, model: 'a', config, round, ok, data });
const d = (pp, tg, logits = 'x') => ({ pp, tg, mul_s: 1, attention_s: 1, act_quant_s: 0, silu_s: 0, rest_s: 0, secs: 2, by_format: '', logits });
const records = [
  rec('119', 'llama', 0, { pp: 100, tg: 20 }), rec('119', 'buriti', 0, d(70, 19)), rec('119', 'noskip', 0, d(66, 19)),
  rec('50', 'default:batch64', 0, d(50, 10)), rec('50', 'batch64', 0, d(55, 10)),
  rec('50', 'default:mm4k', 0, d(50, 10)), rec('50', 'mm4k', 0, d(50.5, 10, 'y')),
  rec('50', 'threads2', 0, null, false),
];
if (plant == 2) records[records.length - 1] = rec('50', 'threads2', 0, d(99, 99), true);
const s = m.summarize(records);
assert.match(s, /prefill 70\.0%, generation 95\.0%; skip on \/ skip off prefill 106\.1%/);
assert.match(s, /batch64: prefill 10\.0%, generation 0\.0% \(1 pairs\)\n/);
assert.match(s, /mm4k: .*ERROR: logits differ/);
assert.match(s, /above 5\.0%: batch64 /);
assert.match(s, /FAILED \(no good run yet\): 50\|a\|threads2\|0/);

const opts = m.parseArgs(['119', '--exe', 'x.exe', '--llama-bench', 'l.exe', '--guard', 'g.ps1', '--out', 'o', '--model', "a=m'x.gguf"]);
const cmd = m.command(opts, { step: '119', model: 'a', config: 'noskip', round: 0, env: { BURITI_NO_LAST_SKIP: '1' } }, 'log');
assert.match(cmd, /-ArgLine 'bench_prefill_real --ignored/);
assert.match(cmd, /-EnvLine 'BURITI_NO_LAST_SKIP=1;BURITI_TEST_MODEL=/);
assert.ok(cmd.includes("m''x.gguf"), 'quotes are doubled for PowerShell');
assert.match(m.command(opts, { step: '119', model: 'a', config: 'llama', round: 0, env: {} }, 'log'), /-ArgLine '-m .* -t 4 -p 512 -n 64 -r 1'/);

console.log('measure-speed tests OK'); console.log('# tests 1');
