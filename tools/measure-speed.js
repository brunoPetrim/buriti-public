#!/usr/bin/env node
// Speed measurements of the own engine, resumable, one model job at a time through the RAM guard (safe-run.ps1).
//
//   node tools/measure-speed.js <119|50|120|summary> --exe <buriti test exe> --llama-bench <llama-bench.exe>
//        --guard <safe-run.ps1> --out <folder> --model name=<file.gguf> [--model ...] [--rounds N] [--cool S] [--dry]
//
// 119  prefill against llama-bench, interleaved: llama.cpp, Buriti, Buriti without the last-layer skip (per-phase times)
// 50   speed-only knobs (prefill batch, matmat blocking, threads): each configuration paired with the default
// 120  prompt lookup off against on (the test `spec_bench`, which alternates inside one process)
//
// Every finished measurement is appended to <out>/results.jsonl and is skipped on the next run; `summary` rebuilds
// <out>/summary.txt from that file. Nothing listens on a port. llama-bench is third-party code: run only the reviewed
// package, with the owner's authorization.
'use strict';

const fs = require('fs');
const path = require('path');
const child = require('child_process');

const CONFIGS_50 = [
  { id: 'batch16', env: { BURITI_PREFILL_BATCH: '16' } },
  { id: 'batch64', env: { BURITI_PREFILL_BATCH: '64' } },
  { id: 'batch128', env: { BURITI_PREFILL_BATCH: '128' } },
  { id: 'mm4k', env: { BURITI_MM_BYTES: '4096' } },
  { id: 'mm16k32', env: { BURITI_MM_BYTES: '16384', BURITI_MM_ROWS: '32' } },
  { id: 'mm32k64', env: { BURITI_MM_BYTES: '32768', BURITI_MM_ROWS: '64' } },
  { id: 'threads2', env: { BURITI_BENCH_THREADS: '2' } },
  { id: 'threads3', env: { BURITI_BENCH_THREADS: '3' } },
];
const CONFIGS_119 = [
  { id: 'llama', env: {} },
  { id: 'buriti', env: {} },
  { id: 'noskip', env: { BURITI_NO_LAST_SKIP: '1' } },
];
const MIN_GAIN = 0.05; // ROADMAP 50: close the item when the best gain stays under about 5 percent

// ------------------------------------------------------------------ pure parts (tested by measure-speed.test.js)

function parseLlamaBench(text) {
  const pp = /pp512\s*\|\s*([\d.]+)/.exec(text);
  const tg = /tg64\s*\|\s*([\d.]+)/.exec(text);
  return pp && tg ? { pp: Number(pp[1]), tg: Number(tg[1]) } : null;
}

function fields(line) {
  const o = {};
  for (const m of line.matchAll(/(\w+)=(\S+)/g)) o[m[1]] = m[2];
  return o;
}

function parseBuriti(text) {
  // libtest with --test-threads=1 prints "test x ... " without a line break, so it glues to the first line
  const p = /^(?:test \S+ \.\.\. )?PREFILL .*$/m.exec(text);
  const g = /^GEN .*$/m.exec(text);
  if (!p || !g) return null;
  const a = fields(p[0]);
  const b = fields(g[0]);
  return {
    pp: Number(a.tok_s), tg: Number(b.tok_s), mul_s: Number(a.mul_s), attention_s: Number(a.attention_s), act_quant_s: Number(a.act_quant_s),
    silu_s: Number(a.silu_s), rest_s: Number(a.rest_s), secs: Number(a.secs), by_format: a.by_format || '', logits: a.logits, gen_logits: b.logits,
  };
}

function parseSpec(text) {
  const out = [];
  for (const m of text.matchAll(/^(?:test \S+ \.\.\. )?BENCH (\S+)\s+(\S+)\s+OFF\s+([\d.]+) tok\/s\s+ON\s+([\d.]+) tok\/s\s+ratio ([\d.]+)\s+drafts\s+(\d+) proposed\s+(\d+) accepted\s+(\d+) .*identical (\w+)/gm)) {
    out.push({ sampling: m[1], prompt: m[2], off: Number(m[3]), on: Number(m[4]), ratio: Number(m[5]), drafts: Number(m[6]), proposed: Number(m[7]), accepted: Number(m[8]), identical: m[9] === 'true' });
  }
  return out.length ? out : null;
}

function median(v) {
  const s = v.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

function spread(v) {
  const m = median(v);
  return v.length > 1 && m > 0 ? (Math.max(...v) - Math.min(...v)) / m : 0;
}

const pct = (x) => (Number.isFinite(x) ? (100 * x).toFixed(1) + '%' : '-');
const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : '-');

/** The measurements one step needs, in the order they run: rounds interleave the configurations (order rotates). */
function plan(step, models, rounds) {
  const out = [];
  for (let r = 0; r < rounds; r++) {
    for (const m of models) {
      if (step === '119') {
        for (let i = 0; i < CONFIGS_119.length; i++) {
          const c = CONFIGS_119[(i + r) % CONFIGS_119.length];
          out.push({ step, model: m.name, config: c.id, round: r, env: c.env });
        }
      } else if (step === '50') {
        for (const c of CONFIGS_50) {
          const pair = [{ step, model: m.name, config: 'default:' + c.id, round: r, env: {} }, { step, model: m.name, config: c.id, round: r, env: c.env }];
          out.push(...(r % 2 ? pair.reverse() : pair));
        }
      } else if (step === '120' && r === 0) {
        out.push({ step, model: m.name, config: 'spec_bench', round: 0, env: {} });
      }
    }
  }
  return out;
}

const key = (j) => [j.step, j.model, j.config, j.round].join('|');

function summarize(records) {
  const ok = records.filter((r) => r.ok);
  const lines = [];
  const models = [...new Set(ok.map((r) => r.model))];
  for (const m of models) {
    const of = (step, config) => ok.filter((r) => r.step === step && r.model === m && r.config === config);
    const own = of('119', 'buriti');
    const llama = of('119', 'llama');
    const noskip = of('119', 'noskip');
    if (own.length || llama.length) {
      const pairs = (a, b, k) => median(a.map((x) => { const y = b.find((z) => z.round === x.round); return y ? x.data[k] / y.data[k] : NaN; }));
      lines.push('[119] ' + m + ' (rounds: buriti ' + own.length + ', llama ' + llama.length + ', noskip ' + noskip.length + ')');
      lines.push('  prefill tok/s: llama.cpp ' + f1(median(llama.map((r) => r.data.pp))) + ', Buriti ' + f1(median(own.map((r) => r.data.pp))) + ', Buriti without skip ' + f1(median(noskip.map((r) => r.data.pp))));
      lines.push('  generation tok/s: llama.cpp ' + f1(median(llama.map((r) => r.data.tg))) + ', Buriti ' + f1(median(own.map((r) => r.data.tg))));
      lines.push('  Buriti / llama.cpp (per round, median): prefill ' + pct(pairs(own, llama, 'pp')) + ', generation ' + pct(pairs(own, llama, 'tg')) + '; skip on / skip off prefill ' + pct(pairs(own, noskip, 'pp')));
      lines.push('  Buriti prefill seconds (median): total ' + median(own.map((r) => r.data.secs)).toFixed(2) + ', multiplications ' + median(own.map((r) => r.data.mul_s)).toFixed(2)
        + ' (activation quantization ' + median(own.map((r) => r.data.act_quant_s)).toFixed(2) + '), attention ' + median(own.map((r) => r.data.attention_s)).toFixed(2)
        + ', silu ' + median(own.map((r) => r.data.silu_s)).toFixed(2) + ', rest ' + median(own.map((r) => r.data.rest_s)).toFixed(2));
      lines.push('  by format (first round): ' + (own[0] ? own[0].data.by_format : '-'));
      const hashes = new Set([...own, ...noskip].map((r) => r.data.logits));
      if (hashes.size > 1) lines.push('  ERROR: the logits differ between runs: ' + [...hashes].join(' '));
    }
    const base = [];
    const rows = [];
    for (const c of CONFIGS_50) {
      const a = of('50', c.id);
      const d = of('50', 'default:' + c.id);
      if (!a.length || !d.length) continue;
      const rel = (k) => median(a.map((x) => { const y = d.find((z) => z.round === x.round); return y ? x.data[k] / y.data[k] - 1 : NaN; }));
      base.push(...d);
      const same = a.every((x) => d.every((y) => x.data.logits === y.data.logits));
      rows.push({ id: c.id, pp: rel('pp'), tg: rel('tg'), n: a.length, same });
    }
    if (rows.length) {
      lines.push('[50] ' + m + ': default spread (max-min over median) prefill ' + pct(spread(base.map((r) => r.data.pp))) + ', generation ' + pct(spread(base.map((r) => r.data.tg))));
      for (const r of rows) lines.push('  ' + r.id + ': prefill ' + pct(r.pp) + ', generation ' + pct(r.tg) + ' (' + r.n + ' pairs)' + (r.same ? '' : ' ERROR: logits differ from the default'));
      const best = rows.filter((r) => r.pp > MIN_GAIN || r.tg > MIN_GAIN).map((r) => r.id);
      lines.push('  above ' + pct(MIN_GAIN) + ': ' + (best.length ? best.join(', ') + ' (repeat on another day before believing it)' : 'none'));
    }
    for (const r of of('120', 'spec_bench')) {
      lines.push('[120] ' + m + ': prompt lookup off and on, generation phase only, tok/s');
      for (const b of r.data) lines.push('  ' + b.sampling + ' ' + b.prompt + ': off ' + f1(b.off) + ', on ' + f1(b.on) + ', ratio ' + b.ratio.toFixed(2) + ', accepted ' + b.accepted + '/' + b.proposed + (b.identical ? '' : ' ERROR: tokens differ'));
    }
  }
  const failed = records.filter((r) => !r.ok && !ok.some((o) => key(o) === key(r)));
  if (failed.length) lines.push('FAILED (no good run yet): ' + [...new Set(failed.map(key))].join(', '));
  return lines.join('\n') + '\n';
}

// ------------------------------------------------------------------ running

function parseArgs(argv) {
  const o = { step: argv[0], models: [], rounds: 0, cool: 40, dry: false };
  for (let i = 1; i < argv.length; i++) {
    const a = argv[i];
    const next = () => { if (++i >= argv.length) throw new Error('missing value of ' + a); return argv[i]; };
    if (a === '--model') {
      const v = next();
      const eq = v.indexOf('=');
      if (eq < 1) throw new Error('--model name=<file>');
      o.models.push({ name: v.slice(0, eq), file: path.resolve(v.slice(eq + 1)) });
    } else if (a === '--exe') o.exe = path.resolve(next());
    else if (a === '--llama-bench') o.llama = path.resolve(next());
    else if (a === '--guard') o.guard = path.resolve(next());
    else if (a === '--out') o.out = path.resolve(next());
    else if (a === '--rounds') o.rounds = Number(next());
    else if (a === '--cool') o.cool = Number(next());
    else if (a === '--dry') o.dry = true;
    else throw new Error('unknown option ' + a);
  }
  return o;
}

const psq = (s) => "'" + String(s).replace(/'/g, "''") + "'";

function command(o, job, log) {
  const file = o.models.find((m) => m.name === job.model).file;
  const env = Object.assign({}, job.env);
  let exe = o.exe;
  let args;
  let minutes = 20;
  if (job.config === 'llama') {
    exe = o.llama;
    args = '-m ' + file + ' -t 4 -p 512 -n 64 -r 1';
  } else if (job.step === '120') {
    args = 'spec_bench --ignored --nocapture --test-threads=1';
    Object.assign(env, { BURITI_TEST_MODEL: file, BURITI_TEST_NEW: '128', BURITI_TEST_ROUNDS: '3' });
    minutes = 60;
  } else {
    args = 'bench_prefill_real --ignored --nocapture --test-threads=1';
    Object.assign(env, { BURITI_TEST_MODEL: file });
  }
  if (/\s/.test(file)) throw new Error('model paths with spaces are not supported: ' + file);
  const envLine = Object.entries(env).map(([k, v]) => k + '=' + v).join(';');
  return '& ' + psq(o.guard) + ' -Exe ' + psq(exe) + ' -ArgLine ' + psq(args) + ' -Log ' + psq(log) + ' -ModelFile ' + psq(file)
    + (envLine ? ' -EnvLine ' + psq(envLine) : '') + ' -MaxMinutes ' + minutes + ' -WorkDir ' + psq(o.out) + '; exit $LASTEXITCODE';
}

function load(out) {
  const f = path.join(out, 'results.jsonl');
  if (!fs.existsSync(f)) return [];
  // a line cut by a reboot is ignored (that measurement runs again)
  return fs.readFileSync(f, 'utf8').split('\n').flatMap((l) => { try { return l.trim() ? [JSON.parse(l)] : []; } catch (e) { return []; } });
}

function sleep(s) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, s * 1000);
}

function main(argv) {
  const o = parseArgs(argv);
  if (!o.out) throw new Error('--out is required');
  fs.mkdirSync(path.join(o.out, 'logs'), { recursive: true });
  const summary = () => fs.writeFileSync(path.join(o.out, 'summary.txt'), summarize(load(o.out)));
  if (o.step === 'summary') { summary(); process.stdout.write(fs.readFileSync(path.join(o.out, 'summary.txt'), 'utf8')); return 0; }
  if (!['119', '50', '120'].includes(o.step)) throw new Error('step: 119, 50, 120 or summary');
  for (const [k, v] of [['--exe', o.exe], ['--guard', o.guard], ...(o.step === '119' ? [['--llama-bench', o.llama]] : [])]) {
    if (!v || !fs.existsSync(v)) throw new Error(k + ' is required and must exist');
  }
  if (!o.models.length) throw new Error('--model name=<file> is required');
  for (const m of o.models) if (!fs.existsSync(m.file)) throw new Error('no such model: ' + m.file);
  const rounds = o.rounds > 0 ? o.rounds : (o.step === '119' ? 5 : 3);
  const jobs = plan(o.step, o.models, rounds);
  const done = new Set(load(o.out).filter((r) => r.ok).map(key));
  const todo = jobs.filter((j) => !done.has(key(j)));
  console.log(todo.length + ' of ' + jobs.length + ' measurements to run');
  for (const k of Object.keys(process.env)) if (k.startsWith('BURITI_')) delete process.env[k]; // nothing inherited
  let fails = 0;
  for (let i = 0; i < todo.length; i++) {
    const j = todo[i];
    const log = path.join(o.out, 'logs', [j.step, j.model, j.config.replace(':', '-'), j.round].join('_') + '.log');
    const cmd = command(o, j, log);
    if (o.dry) { console.log(cmd); continue; }
    if (j.step !== '120') sleep(o.cool);
    const r = child.spawnSync('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', cmd], { stdio: 'inherit' });
    const read = (f) => (fs.existsSync(f) ? fs.readFileSync(f, 'utf8').replace(/\r/g, '') : '');
    const text = read(log + '.out') + '\n' + read(log + '.err');
    const data = j.config === 'llama' ? parseLlamaBench(text) : j.step === '120' ? parseSpec(text) : parseBuriti(text);
    const ok = r.status === 0 && !!data && !/KILLED|REFUSED/.test(read(log));
    fs.appendFileSync(path.join(o.out, 'results.jsonl'), JSON.stringify({ step: j.step, model: j.model, config: j.config, round: j.round, ok, exit: r.status, at: new Date().toISOString(), data }) + '\n');
    summary();
    console.log('[' + (i + 1) + '/' + todo.length + '] ' + key(j) + (ok ? ' ok' : ' FAILED (see ' + log + ')'));
    fails = ok ? 0 : fails + 1;
    if (fails >= 3) { console.log('3 failures in a row: stopping'); return 1; }
  }
  return 0;
}

module.exports = { parseLlamaBench, parseBuriti, parseSpec, median, spread, plan, summarize, command, parseArgs, key, CONFIGS_50, CONFIGS_119 };

if (require.main === module) {
  try {
    process.exitCode = main(process.argv.slice(2));
  } catch (e) {
    console.error(e.message);
    process.exitCode = 2;
  }
}
