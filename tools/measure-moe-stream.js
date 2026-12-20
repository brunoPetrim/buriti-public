#!/usr/bin/env node
// Measures the MoE expert streaming switches (ROADMAP item 49) on a machine with an SSD and 8 to 16 GB of RAM running a MoE GGUF
// larger than half of that RAM. It only runs the already built test executable of Buriti (nothing is built, nothing downloaded).
//
//   1. build once:   cargo test --bin buriti --no-run          (prints the path of the test executable)
//   2. measure:      node tools/measure-moe-stream.js --exe <test executable> --model <moe.gguf> [--cache-mb 4096]
//                        [--rounds 3] [--prompt 200] [--gen 32] [--prefill-batch 32] [--out moe-stream.jsonl]
//                        [--drop-cache "<command that empties the OS file cache>"] [--force]
//
// Each run is a new process; the configurations are interleaved and their order rotates every round. Without --drop-cache the state
// of the OS file cache is NOT controlled (Linux: "sync; echo 3 | sudo tee /proc/sys/vm/drop_caches"; macOS: "sudo purge"; Windows:
// restart between runs, or nothing). Read volume: Linux from the process itself, Windows from the disk counter of the whole machine
// (close everything else), macOS not measured. Output identity is checked by a hash of all logits: the four "mapped" configurations
// must agree with each other, the two "lazy" ones with each other (the repacked kernels sum in another order on x86).
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

function configs(cacheMb) {
  const c = String(cacheMb);
  return [
    { name: 'base', group: 'mapped', env: {} },
    { name: 'prefetch', group: 'mapped', env: { BURITI_MOE_PREFETCH: '1' } },
    { name: 'cache', group: 'mapped', env: { BURITI_MOE_CACHE_MB: c } },
    { name: 'prefetch+cache', group: 'mapped', env: { BURITI_MOE_PREFETCH: '1', BURITI_MOE_CACHE_MB: c } },
    { name: 'lazy', group: 'lazy', env: { BURITI_MOE_LAZY_REPACK: '1', BURITI_MOE_CACHE_MB: c } },
    { name: 'lazy+prefetch', group: 'lazy', env: { BURITI_MOE_LAZY_REPACK: '1', BURITI_MOE_CACHE_MB: c, BURITI_MOE_PREFETCH: '1' } },
  ];
}

// "RESULT a=1 b=2 ..." -> { a: '1', b: '2' }; null when there is no such line
function parseResult(text) {
  const line = text.split(/\r?\n/).find((l) => l.includes('RESULT '));
  if (!line) return null;
  const out = {};
  for (const kv of line.slice(line.indexOf('RESULT ') + 7).trim().split(/\s+/)) {
    const i = kv.indexOf('=');
    if (i > 0) out[kv.slice(0, i)] = kv.slice(i + 1);
  }
  return out;
}

function median(v) {
  const s = v.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length === 0 ? NaN : s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// names of the groups whose runs do not all have the same hash
function differingGroups(runs) {
  const seen = {};
  for (const r of runs) (seen[r.group] = seen[r.group] || new Set()).add(r.hash);
  return Object.keys(seen).filter((g) => seen[g].size > 1);
}

function summary(runs, names) {
  return names.map((name) => {
    const mine = runs.filter((r) => r.name === name);
    const col = (k) => mine.map((r) => Number(r[k])).filter((x) => !Number.isNaN(x));
    const fmt = (k) => {
      const v = col(k);
      return v.length ? `${median(v).toFixed(3)} (${Math.min(...v).toFixed(3)}..${Math.max(...v).toFixed(3)})` : 'na';
    };
    return `${name.padEnd(16)} prefill tok/s ${fmt('prefill_tps')} | gen tok/s ${fmt('gen_tps')} | read MB ${fmt('read_mb')}`;
  });
}

// bytes of a GGUF, all shards of a split one
function modelBytes(file) {
  const m = /^(.*)-\d{5}-of-(\d{5})\.gguf$/.exec(path.basename(file));
  if (!m) return fs.statSync(file).size;
  const dir = path.dirname(file);
  return fs.readdirSync(dir)
    .filter((n) => n.startsWith(m[1] + '-') && n.endsWith(`-of-${m[2]}.gguf`))
    .reduce((a, n) => a + fs.statSync(path.join(dir, n)).size, 0);
}

function diskReadBytes() {
  if (process.platform !== 'win32') return null;
  const r = spawnSync('powershell.exe', ['-NoProfile', '-Command',
    "(Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk -Filter \"Name='_Total'\").DiskReadBytesPersec"], { encoding: 'utf8' });
  const n = Number((r.stdout || '').trim());
  return r.status === 0 && n > 0 ? n : null;
}

function main(argv) {
  const a = { rounds: '3', prompt: '200', gen: '32', 'prefill-batch': '32', out: 'moe-stream.jsonl', 'cache-mb': '' };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i].replace(/^--/, '');
    if (k === 'force') a.force = true;
    else a[k] = argv[++i];
  }
  if (!a.exe || !a.model) {
    console.error('usage: node tools/measure-moe-stream.js --exe <test executable> --model <moe.gguf> [options]');
    return 2;
  }
  const bytes = modelBytes(a.model);
  const ram = os.totalmem();
  console.log(`model ${(bytes / 1e9).toFixed(1)} GB, RAM ${(ram / 1e9).toFixed(1)} GB`);
  if (bytes <= ram / 2 && !a.force) {
    console.error('the model is not bigger than half of the RAM: its experts are repacked at load and the switches do nothing (--force to run anyway)');
    return 2;
  }
  const cacheMb = a['cache-mb'] || String(Math.max(512, Math.floor(ram / 4 / 1048576)));
  const all = configs(cacheMb);
  const runs = [];
  for (let round = 0; round < Number(a.rounds); round++) {
    for (let i = 0; i < all.length; i++) {
      const c = all[(i + round) % all.length];
      if (a['drop-cache']) spawnSync(a['drop-cache'], { shell: true, stdio: 'inherit' });
      const env = Object.assign({}, process.env);
      for (const k of Object.keys(env)) if (k.startsWith('BURITI_MOE_')) delete env[k];
      Object.assign(env, c.env, {
        BURITI_TEST_MODEL: path.resolve(a.model), BURITI_MOE_PROMPT: a.prompt, BURITI_MOE_GEN: a.gen, BURITI_PREFILL_BATCH: a['prefill-batch'],
      });
      const before = diskReadBytes();
      const r = spawnSync(path.resolve(a.exe), ['moe_stream_run', '--ignored', '--nocapture', '--test-threads=1'], { env, encoding: 'utf8', maxBuffer: 1 << 26 });
      const after = diskReadBytes();
      const res = parseResult(r.stdout || '');
      if (r.status !== 0 || !res) {
        console.error(`run failed (${c.name}, status ${r.status}):\n${r.stdout}\n${r.stderr}`);
        return 1;
      }
      if (before !== null && after !== null) res.read_mb = String(Math.round((after - before) / 1e6));
      Object.assign(res, { name: c.name, group: c.group, round, dropped_cache: !!a['drop-cache'] });
      runs.push(res);
      fs.appendFileSync(a.out, JSON.stringify(res) + '\n');
      console.log(`round ${round + 1} ${c.name}: prefill ${res.prefill_tps} gen ${res.gen_tps} read ${res.read_mb} MB hash ${res.hash}`);
    }
  }
  console.log(`\ncache budget ${cacheMb} MB; OS file cache ${a['drop-cache'] ? 'emptied before every run' : 'NOT controlled'}; median (min..max) of ${a.rounds} rounds`);
  summary(runs, all.map((c) => c.name)).forEach((l) => console.log(l));
  if (runs.some((r) => Number(r.eager) > 0)) console.log('WARNING: experts were repacked at load; the cache and lazy switches did nothing for them');
  if (runs.some((r) => Number(r.hint_failed) > 0)) console.log('WARNING: the OS refused some prefetch hints (hint_failed > 0)');
  const bad = differingGroups(runs);
  if (bad.length) {
    console.error(`OUTPUT DIFFERS inside the group(s): ${bad.join(', ')}`);
    return 1;
  }
  console.log('output identical inside each group. A difference between medians that is inside the min..max spread is noise, not a gain.');
  return 0;
}

module.exports = { configs, parseResult, median, differingGroups, summary };
if (require.main === module) process.exit(main(process.argv.slice(2)));
