#!/usr/bin/env node
'use strict';
// Reads the chat template (and the BOS/EOS token texts) out of a GGUF file WITHOUT executing anything, and helps compare the Rust
// interpreter's prompt with the one llama-server renders. Procedure: tools/compare-template.md. Pure node, no dependencies, ASCII only.
//
//   node tools/compare-template.js <model.gguf>                       print the metadata that matters and the template
//   node tools/compare-template.js <model.gguf> --out template.jinja  also write the template to a file
//   node tools/compare-template.js <model.gguf> --body request.json  print the request body to POST to llama-server /apply-template
//   node tools/compare-template.js --diff rust.txt llama.txt          first difference of two prompts (llama.txt may be the JSON that
//                                                                     /apply-template returns: its "prompt" field is used)
//   node tools/compare-template.js --batch <fixture.json> <model.gguf> [--out-dir <dir>] [--cases a,b] [--exe <test exe>] [--llama <llama-server.exe>] [--allow-big]
//                                                                     writes one request body per case of the fixture (tools/fixtures/tool-prompts/*.json
//                                                                     or any JSON with `cases`) and PRINTS the commands that render every case with the Rust
//                                                                     interpreter and with llama-server /apply-template in ONE pass. It starts nothing: it
//                                                                     only reads the GGUF header and writes the request bodies.
//   node tools/compare-template.js --self-test                        checks the reader on a synthetic file it writes to the temp folder

const fs = require('fs');
const os = require('os');
const path = require('path');

const TYPES = { U8: 0, I8: 1, U16: 2, I16: 3, U32: 4, I32: 5, F32: 6, BOOL: 7, STR: 8, ARR: 9, U64: 10, I64: 11, F64: 12 };
const SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const WANT_ARRAYS = new Set(['tokenizer.ggml.tokens']);

class Reader {
  constructor(file) {
    this.fd = fs.openSync(file, 'r');
    this.size = fs.fstatSync(this.fd).size;
    this.pos = 0;
    this.buf = Buffer.alloc(0);
    this.start = 0;
  }
  close() { fs.closeSync(this.fd); }
  take(n) {
    if (n < 0 || this.pos + n > this.size) throw new Error('read past the end of the file (corrupt header?)');
    if (this.pos < this.start || this.pos + n > this.start + this.buf.length) {
      const len = Math.min(Math.max(n, 4 << 20), this.size - this.pos);
      this.buf = Buffer.alloc(len);
      fs.readSync(this.fd, this.buf, 0, len, this.pos);
      this.start = this.pos;
    }
    const out = this.buf.subarray(this.pos - this.start, this.pos - this.start + n);
    this.pos += n;
    return out;
  }
  u8() { return this.take(1).readUInt8(0); }
  u32() { return this.take(4).readUInt32LE(0); }
  u64() { const v = this.take(8).readBigUInt64LE(0); if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('a length is too large'); return Number(v); }
  str() { const n = this.u64(); if (n > 64 << 20) throw new Error('a string is too long'); return this.take(n).toString('utf8'); }
  value(type, keep) {
    switch (type) {
      case TYPES.U8: return this.u8();
      case TYPES.I8: return this.take(1).readInt8(0);
      case TYPES.U16: return this.take(2).readUInt16LE(0);
      case TYPES.I16: return this.take(2).readInt16LE(0);
      case TYPES.U32: return this.u32();
      case TYPES.I32: return this.take(4).readInt32LE(0);
      case TYPES.F32: return this.take(4).readFloatLE(0);
      case TYPES.BOOL: return this.u8() !== 0;
      case TYPES.STR: return this.str();
      case TYPES.U64: return Number(this.take(8).readBigUInt64LE(0));
      case TYPES.I64: return Number(this.take(8).readBigInt64LE(0));
      case TYPES.F64: return this.take(8).readDoubleLE(0);
      case TYPES.ARR: {
        const et = this.u32();
        const n = this.u64();
        if (et === TYPES.ARR) throw new Error('arrays of arrays are not used by chat metadata');
        if (et === TYPES.STR) {
          const out = keep ? [] : null;
          for (let i = 0; i < n; i++) { const s = this.str(); if (keep) out.push(s); }
          return out;
        }
        const sz = SIZES[et];
        if (!sz) throw new Error('unknown array element type ' + et);
        this.take(n * sz);
        return null;
      }
      default: throw new Error('unknown value type ' + type);
    }
  }
}

function readMeta(file) {
  const r = new Reader(file);
  try {
    if (r.take(4).toString('latin1') !== 'GGUF') throw new Error('not a GGUF file (no GGUF magic)');
    const version = r.u32();
    if (version < 2 || version > 3) throw new Error('unsupported GGUF version ' + version);
    r.u64(); // tensor count
    const kv = r.u64();
    const meta = {};
    for (let i = 0; i < kv; i++) {
      const key = r.str();
      const type = r.u32();
      meta[key] = r.value(type, WANT_ARRAYS.has(key));
    }
    return meta;
  } finally {
    r.close();
  }
}

function tokenText(meta, key) {
  const id = meta[key];
  const toks = meta['tokenizer.ggml.tokens'];
  return typeof id === 'number' && Array.isArray(toks) ? toks[id] : undefined;
}

function firstDifference(a, b) {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i++;
  if (i === n && a.length === b.length) return null;
  const win = (s) => JSON.stringify(s.slice(Math.max(0, i - 40), i + 80));
  return { index: i, a: win(a), b: win(b), la: a.length, lb: b.length };
}

function loadPrompt(file) {
  const t = fs.readFileSync(file, 'utf8');
  if (file.endsWith('.json')) {
    const j = JSON.parse(t);
    if (typeof j.prompt === 'string') return j.prompt;
  }
  return t;
}

const BIG = 5 * 1024 * 1024 * 1024; // the limit of the development machine (CLAUDE.md, D274)

function safeName(s) { return String(s).replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 60) || 'case'; }

// The cases of a fixture: [{name, raw}] (raw = the request body text as a client would send it, key order kept).
function fixtureCases(file) {
  const j = JSON.parse(fs.readFileSync(file, 'utf8'));
  const list = Array.isArray(j) ? j : j.cases;
  if (!Array.isArray(list) || list.length === 0) throw new Error('the fixture has no cases (an array, or an object with a "cases" array)');
  return list.map((c, i) => {
    if (typeof c === 'string') return { name: 'case' + (i + 1), raw: c };
    const name = c.name || ('case' + (i + 1));
    if (typeof c.request_raw === 'string') return { name, raw: c.request_raw };
    if (c.request && typeof c.request === 'object') return { name, raw: JSON.stringify(c.request) };
    if (c.messages) return { name, raw: JSON.stringify(c) };
    throw new Error('case ' + name + ' has no request_raw, request or messages');
  });
}

// Writes the bodies and returns { meta, files:[{name, body, rust, llama}], lines }. Starts nothing, reads only the GGUF header.
function batchPlan(fixture, gguf, opts) {
  opts = opts || {};
  const base = path.basename(gguf).replace(/\.gguf$/i, '');
  if (/Llama-3\.2-1B-Instruct-f16/i.test(base)) throw new Error('refused: do not run llama.cpp on Llama-3.2-1B-Instruct-f16.gguf (it froze the development machine, D452); use another model');
  const size = fs.statSync(gguf).size;
  if (size > (opts.bigLimit || BIG) && !opts.allowBig) throw new Error('refused: the file is ' + (size / 1073741824).toFixed(1) + ' GB, above the 5 GB limit of the development machine (use --allow-big on a bigger machine)');
  const meta = readMeta(gguf);
  if (typeof meta['tokenizer.chat_template'] !== 'string') throw new Error('the file has no tokenizer.chat_template');
  let cases = fixtureCases(fixture);
  if (opts.cases && opts.cases.length) {
    const want = new Set(opts.cases);
    cases = cases.filter((c) => want.has(c.name));
    if (cases.length === 0) throw new Error('none of the cases matches --cases ' + opts.cases.join(','));
  }
  const dir = opts.outDir || path.join(os.tmpdir(), 'compare-template-batch-' + safeName(base));
  fs.mkdirSync(dir, { recursive: true });
  const used = new Set();
  const files = cases.map((c, i) => {
    JSON.parse(c.raw); // fail early on a broken body
    let stem = String(i + 1).padStart(2, '0') + '-' + safeName(c.name);
    while (used.has(stem)) stem += '_';
    used.add(stem);
    const body = path.join(dir, stem + '.body.json');
    fs.writeFileSync(body, c.raw);
    return { name: c.name, body, rust: path.join(dir, stem + '.rust.txt'), llama: path.join(dir, stem + '.llama.json') };
  });
  const exe = opts.exe || '<test exe>';
  const srv = opts.llama || '<llama-server.exe of the reviewed package>';
  const lines = [];
  lines.push('# ---- 0. one free port, chosen now (never a fixed one)');
  lines.push("$port = node -e \"const s=require('net').createServer().listen(0,'127.0.0.1',()=>{console.log(s.address().port);s.close()})\"");
  lines.push('# ---- 1. the Rust interpreter, every case (no weights are read: only the GGUF header)');
  lines.push("$env:BURITI_TEST_MODEL = '" + gguf + "'");
  for (const f of files) lines.push("$env:BURITI_TEST_BODY = '" + f.body + "'; $env:BURITI_TEST_OUT = '" + f.rust + "'; & '" + exe + "' dump_generic_prompt --ignored --nocapture");
  lines.push('# ---- 2. llama-server /apply-template, every case (LEAD ONLY, authorised; loopback; one process; only YOUR pid is stopped)');
  lines.push("$srv = Start-Process -PassThru -WindowStyle Hidden -FilePath '" + srv + "' -ArgumentList '-m','" + gguf + "','--jinja','--host','127.0.0.1','--port',$port,'--no-webui','-c','512','-ngl','0'");
  lines.push('try {');
  lines.push('  for ($i = 0; $i -lt 90; $i++) { try { Invoke-RestMethod "http://127.0.0.1:$port/health" | Out-Null; break } catch { Start-Sleep -Seconds 2 } }');
  for (const f of files) lines.push('  curl.exe -s "http://127.0.0.1:$port/apply-template" -H "Content-Type: application/json" --data-binary "@' + f.body + '" -o "' + f.llama + '"');
  lines.push('} finally { Stop-Process -Id $srv.Id -Force }');
  lines.push('# ---- 3. compare (IDENTICAL, or the first differing position)');
  for (const f of files) lines.push('node tools/compare-template.js --diff "' + f.rust + '" "' + f.llama + '"   # ' + f.name);
  return { meta, files, lines, dir };
}

function batchMain(argv) {
  const at = argv.indexOf('--batch');
  const fixture = argv[at + 1];
  const gguf = argv[at + 2];
  if (!fixture || !gguf || fixture.startsWith('--') || gguf.startsWith('--')) { console.error('usage: --batch <fixture.json> <model.gguf> [--out-dir d] [--cases a,b] [--exe e] [--llama s] [--allow-big]'); return 2; }
  const val = (k) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : undefined; };
  try {
    const plan = batchPlan(fixture, gguf, { outDir: val('--out-dir'), cases: val('--cases') ? val('--cases').split(',') : [], exe: val('--exe'), llama: val('--llama'), allowBig: argv.includes('--allow-big') });
    console.log('architecture : ' + plan.meta['general.architecture']);
    console.log('chat template: ' + plan.meta['tokenizer.chat_template'].length + ' chars');
    console.log(plan.files.length + ' request bodies written to ' + plan.dir + ' (nothing was started)\n');
    console.log(plan.lines.join('\n'));
    return 0;
  } catch (e) {
    console.error(String(e.message || e));
    return 1;
  }
}

function main(argv) {
  if (argv[0] === '--self-test') return selfTest();
  if (argv.includes('--batch')) return batchMain(argv);
  if (argv[0] === '--diff') {
    if (argv.length < 3) { console.error('usage: --diff rust.txt llama.txt'); return 2; }
    const d = firstDifference(loadPrompt(argv[1]), loadPrompt(argv[2]));
    if (!d) { console.log('IDENTICAL'); return 0; }
    console.log('DIFFERENT at char ' + d.index + ' (lengths ' + d.la + ' and ' + d.lb + ')\n  first : ' + d.a + '\n  second: ' + d.b);
    return 1;
  }
  const file = argv[0];
  if (!file) { console.error('usage: node tools/compare-template.js <model.gguf> [--out f] [--body request.json]'); return 2; }
  const meta = readMeta(file);
  const tmpl = meta['tokenizer.chat_template'];
  console.log('architecture : ' + meta['general.architecture']);
  console.log('tokenizer    : ' + meta['tokenizer.ggml.model'] + ' / pre ' + meta['tokenizer.ggml.pre']);
  console.log('bos token    : ' + JSON.stringify(tokenText(meta, 'tokenizer.ggml.bos_token_id')) + '  add_bos_token=' + meta['tokenizer.ggml.add_bos_token']);
  console.log('eos token    : ' + JSON.stringify(tokenText(meta, 'tokenizer.ggml.eos_token_id')));
  if (typeof tmpl !== 'string') { console.log('chat template: (none in the file)'); return 1; }
  console.log('chat template: ' + tmpl.length + ' chars');
  const oi = argv.indexOf('--out');
  if (oi >= 0 && argv[oi + 1]) { fs.writeFileSync(argv[oi + 1], tmpl); console.log('written to ' + argv[oi + 1]); }
  const bi = argv.indexOf('--body');
  if (bi >= 0 && argv[bi + 1]) {
    const body = fs.readFileSync(argv[bi + 1], 'utf8');
    JSON.parse(body); // fail early on a broken file
    console.log('request body for POST /apply-template:\n' + body.trim());
  }
  if (oi < 0) console.log('---- template ----\n' + tmpl);
  return 0;
}

function selfTest() {
  // a tiny GGUF written here: two keys and a token array, to prove the reader and the diff
  const parts = [];
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); return b; };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b; };
  const str = (s) => { const t = Buffer.from(s, 'utf8'); return Buffer.concat([u64(t.length), t]); };
  parts.push(Buffer.from('GGUF'), u32(3), u64(0), u64(4));
  parts.push(str('general.architecture'), u32(TYPES.STR), str('selftest'));
  parts.push(str('tokenizer.chat_template'), u32(TYPES.STR), str('{{ bos_token }}{% for m in messages %}x{% endfor %}'));
  parts.push(str('tokenizer.ggml.tokens'), u32(TYPES.ARR), u32(TYPES.STR), u64(2), str('<s>'), str('</s>'));
  parts.push(str('tokenizer.ggml.bos_token_id'), u32(TYPES.U32), u32(0));
  const f = path.join(os.tmpdir(), 'compare-template-selftest.gguf');
  fs.writeFileSync(f, Buffer.concat(parts));
  const meta = readMeta(f);
  fs.unlinkSync(f);
  const checks = [
    meta['general.architecture'] === 'selftest',
    meta['tokenizer.chat_template'].indexOf('bos_token') > 0,
    tokenText(meta, 'tokenizer.ggml.bos_token_id') === '<s>',
    firstDifference('abc', 'abc') === null,
    firstDifference('abcd', 'abxd').index === 2,
    firstDifference('ab', 'abc').index === 2,
  ];
  // the batch mode on the same synthetic file: bodies are written, the commands are printed, nothing is started
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'compare-template-batch-'));
  const g2 = path.join(dir, 'tiny.gguf');
  fs.writeFileSync(g2, Buffer.concat(parts));
  const fx = path.join(dir, 'fx.json');
  fs.writeFileSync(fx, JSON.stringify({ cases: [{ name: 'a b/c', request_raw: '{"messages":[{"role":"user","content":"hi"}]}' }, { name: 'second', request: { messages: [{ role: 'user', content: 'x' }], tools: [] } }] }));
  let batchOk = false;
  let refusedBig = false, refusedNoCase = false, refusedF16 = false;
  try {
    const plan = batchPlan(fx, g2, { outDir: path.join(dir, 'out'), exe: 'T.exe', llama: 'L.exe' });
    const txt = plan.lines.join('\n');
    batchOk = plan.files.length === 2 && plan.files[0].name === 'a b/c' && /01-a_b_c\.body\.json$/.test(plan.files[0].body) &&
      JSON.parse(fs.readFileSync(plan.files[1].body, 'utf8')).messages[0].content === 'x' &&
      txt.includes('dump_generic_prompt') && txt.includes('/apply-template') && txt.includes('--diff') && txt.includes('Stop-Process') && !/--port',?\s*'?\d{3,5}/.test(txt) &&
      txt.split('curl.exe').length === 3;
    try { batchPlan(fx, g2, { outDir: path.join(dir, 'out2'), cases: ['nope'] }); } catch (e) { refusedNoCase = /none of the cases/.test(e.message); }
    const f16 = path.join(dir, 'Llama-3.2-1B-Instruct-f16.gguf');
    fs.writeFileSync(f16, Buffer.concat(parts));
    try { batchPlan(fx, f16, { outDir: path.join(dir, 'out3') }); } catch (e) { refusedF16 = /froze/.test(e.message); }
    // the size limit, with a tiny limit so a small file stands for a big one; --allow-big lifts it
    try { batchPlan(fx, g2, { outDir: path.join(dir, 'out4'), bigLimit: 10 }); } catch (e) { refusedBig = /5 GB limit/.test(e.message); }
    refusedBig = refusedBig && batchPlan(fx, g2, { outDir: path.join(dir, 'out5'), bigLimit: 10, allowBig: true }).files.length === 2;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
  checks.push(batchOk, refusedNoCase, refusedF16, refusedBig);
  const bad = checks.map((c, i) => (c ? null : i)).filter((x) => x !== null);
  console.log(bad.length ? 'SELF-TEST FAILED: checks ' + bad.join(',') : 'self-test ok (' + checks.length + ' checks)');
  return bad.length ? 1 : 0;
}

process.exitCode = main(process.argv.slice(2));
