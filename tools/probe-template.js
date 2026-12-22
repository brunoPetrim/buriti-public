// Probe set for the generic chat path (item 141): the request bodies that tell, for ONE real GGUF, whether the Rust interpreter and the
// llama-server `/apply-template` agree on the behaviours llama.cpp (minja) applies BEFORE the template runs: the system role folded into
// the first user message, typed content, the `tool` role, tool calls with string or object arguments, `tools` offered to a template that
// ignores them, and how `{{ value }}` prints a list, an object and none.
//
// THIS SCRIPT STARTS NOTHING: no llama-server, no model, no test executable. It writes JSON request bodies, prints the procedure for
// the lead (who alone runs llama-server, with the owner's authorisation), and later compares the two answers it is given as files.
//
//   node tools/probe-template.js --emit <dir> [--model <name>]      write one <nn>-<name>.body.json per probe and print the procedure
//   node tools/probe-template.js --compare <dir> [--bos "<s>"]      read <stem>.rust.txt and <stem>.llama.json of every probe and diff them
//   node tools/probe-template.js --list                             the probes and what each one asks
//   node tools/probe-template.js --self-test                        proves the emitter and the comparison (planted differences are caught)
//
// Conventions: the Rust side is `dump_generic_prompt` (see tools/compare-template.md), the llama side is the answer of POST /apply-template
// (`{"prompt": "..."}`). llama-server removes a leading BOS text and lets the tokenizer add the real token: `--bos` removes the same text
// from the Rust side before the diff. The date a template writes with `strftime_now` is a legitimate difference: list it in the decision.
'use strict';
const fs = require('fs');
const path = require('path');

const WEATHER = { type: 'function', function: { name: 'get_weather', description: 'Weather of a city', parameters: { type: 'object', properties: { city: { type: 'string' }, days: { type: 'integer' }, tags: { type: 'array', items: { type: 'string' } } }, required: ['city'] } } };
const CALL_STR = { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Oslo","days":3,"tags":["a","b"],"opts":{"k":1},"none":null}' } };
const CALL_OBJ = { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: { city: 'Oslo', days: 3 } } };

// [name, what it asks, body]
const PROBES = [
  ['plain', 'the baseline: one user message', { messages: [{ role: 'user', content: 'Hello' }] }],
  ['system-first', 'a system message first (folded into the user message by llama.cpp when the template has no system role)', { messages: [{ role: 'system', content: 'Be brief' }, { role: 'user', content: 'Hello' }] }],
  ['system-two', 'two system messages (joined with a newline when folded)', { messages: [{ role: 'system', content: 'A' }, { role: 'system', content: 'B' }, { role: 'user', content: 'Hello' }] }],
  ['system-last', 'a system message followed by an assistant message (becomes a user message when folded)', { messages: [{ role: 'user', content: 'Hi' }, { role: 'system', content: 'Late' }, { role: 'assistant', content: 'Ok' }, { role: 'user', content: 'Go' }] }],
  ['typed-content', 'content as a list of text parts (joined with a newline for a template that wants a string)', { messages: [{ role: 'user', content: [{ type: 'text', text: 'one' }, { type: 'text', text: 'two' }] }] }],
  ['tools-offered', 'tools offered to a template; a template that never reads them must ignore them, not fail', { messages: [{ role: 'user', content: 'Weather in Oslo?' }], tools: [WEATHER] }],
  ['call-string-args', 'an assistant tool call whose arguments are a JSON string, and its tool result', { messages: [{ role: 'user', content: 'Weather in Oslo?' }, { role: 'assistant', content: null, tool_calls: [CALL_STR] }, { role: 'tool', tool_call_id: 'call_1', content: '{"temp":3}' }], tools: [WEATHER] }],
  ['call-object-args', 'the same call with the arguments already an object', { messages: [{ role: 'user', content: 'Weather in Oslo?' }, { role: 'assistant', content: '', tool_calls: [CALL_OBJ] }, { role: 'tool', tool_call_id: 'call_1', name: 'get_weather', content: 'cold' }], tools: [WEATHER] }],
  ['tool-role-no-tools', 'a tool message when no tools are offered (the template writes the role itself; llama.cpp does not rewrite it)', { messages: [{ role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Calling', tool_calls: [CALL_OBJ] }, { role: 'tool', content: 'cold' }, { role: 'user', content: 'Thanks' }] }],
  ['two-calls', 'two parallel calls in one assistant message, two results', { messages: [{ role: 'user', content: 'Two cities' }, { role: 'assistant', content: null, tool_calls: [CALL_OBJ, { id: 'call_2', type: 'function', function: { name: 'get_weather', arguments: { city: 'Rome' } } }] }, { role: 'tool', tool_call_id: 'call_1', content: 'cold' }, { role: 'tool', tool_call_id: 'call_2', content: 'warm' }], tools: [WEATHER] }],
  ['print-types', 'argument values of every JSON type (a template that prints them with {{ }} shows how a list, an object and none print: list items one after the other, object and none as nothing in llama.cpp)', { messages: [{ role: 'user', content: 'x' }, { role: 'assistant', content: '', tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: { s: 'text', n: 1, f: 2.5, b: true, l: ['A', 'B'], o: { k: 'v' }, z: null } } }] }], tools: [WEATHER] }],
  ['empty-content', 'an assistant message with empty content and a user message after it', { messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: '' }, { role: 'user', content: 'b' }] }],
];

function stem(i, name) { return String(i + 1).padStart(2, '0') + '-' + name; }

function emit(dir, model) {
  fs.mkdirSync(dir, { recursive: true });
  const files = PROBES.map(([name, , body], i) => {
    const s = stem(i, name);
    const b = path.join(dir, s + '.body.json');
    fs.writeFileSync(b, JSON.stringify(body));
    return { name, stem: s, body: b, rust: path.join(dir, s + '.rust.txt'), llama: path.join(dir, s + '.llama.json') };
  });
  const lines = [];
  const m = model || '<model.gguf>';
  lines.push('# ---- 1. the Rust interpreter for every probe (the test executable reads only the GGUF header)');
  lines.push("$env:BURITI_TEST_MODEL = '" + m + "'");
  for (const f of files) lines.push("$env:BURITI_TEST_BODY = '" + f.body + "'; $env:BURITI_TEST_OUT = '" + f.rust + "'; & '<test exe>' dump_generic_prompt --ignored --nocapture");
  lines.push('# ---- 2. LEAD ONLY (owner authorisation, 127.0.0.1, one process, a free port chosen now, stop only YOUR pid)');
  lines.push("$port = node -e \"const s=require('net').createServer().listen(0,'127.0.0.1',()=>{console.log(s.address().port);s.close()})\"");
  lines.push("$srv = Start-Process -PassThru -WindowStyle Hidden -FilePath '<llama-server.exe>' -ArgumentList '-m','" + m + "','--jinja','--host','127.0.0.1','--port',$port,'--no-webui','-c','512','-ngl','0'");
  lines.push('try {');
  lines.push('  for ($i = 0; $i -lt 90; $i++) { try { Invoke-RestMethod "http://127.0.0.1:$port/health" | Out-Null; break } catch { Start-Sleep -Seconds 2 } }');
  for (const f of files) lines.push('  curl.exe -s "http://127.0.0.1:$port/apply-template" -H "Content-Type: application/json" --data-binary "@' + f.body + '" -o "' + f.llama + '"');
  lines.push('} finally { Stop-Process -Id $srv.Id -Force }');
  lines.push('# ---- 3. compare (add --bos "<the BOS text>" when the file starts the prompt with it)');
  lines.push('node tools/probe-template.js --compare "' + dir + '"');
  lines.push('# A probe the llama-server REFUSES (HTTP error, or an answer without "prompt") is reported as REFUSED: that is a result too, paste it.');
  lines.push('# Never run this on Llama-3.2-1B-Instruct-f16.gguf (D452) nor on a file above 5 GB on the development machine.');
  return { files, lines };
}

function readLlama(file) {
  const t = fs.readFileSync(file, 'utf8');
  let j;
  try { j = JSON.parse(t); } catch (e) { return { refused: 'not JSON: ' + t.slice(0, 120) }; }
  if (typeof j.prompt !== 'string') return { refused: 'no "prompt" in the answer: ' + t.slice(0, 160) };
  return { prompt: j.prompt };
}

function firstDifference(a, b) {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i++;
  if (i === n && a.length === b.length) return null;
  const win = (s) => JSON.stringify(s.slice(Math.max(0, i - 40), i + 80));
  return { index: i, rust: win(a), llama: win(b), lr: a.length, ll: b.length };
}

// Compares every probe of `dir`. Returns { rows:[{name, status, detail}], identical, different, refused, missing }.
function compare(dir, bos) {
  const rows = [];
  PROBES.forEach(([name], i) => {
    const s = stem(i, name);
    const rf = path.join(dir, s + '.rust.txt');
    const lf = path.join(dir, s + '.llama.json');
    if (!fs.existsSync(rf) || !fs.existsSync(lf)) { rows.push({ name, status: 'MISSING', detail: (fs.existsSync(rf) ? '' : s + '.rust.txt ') + (fs.existsSync(lf) ? '' : s + '.llama.json') }); return; }
    const l = readLlama(lf);
    if (l.refused) { rows.push({ name, status: 'REFUSED', detail: l.refused }); return; }
    let r = fs.readFileSync(rf, 'utf8');
    if (bos && r.startsWith(bos)) r = r.slice(bos.length);
    const d = firstDifference(r, l.prompt);
    if (!d) rows.push({ name, status: 'IDENTICAL', detail: '' });
    else rows.push({ name, status: 'DIFFERENT', detail: 'at char ' + d.index + ' (lengths ' + d.lr + ' and ' + d.ll + ')\n      rust : ' + d.rust + '\n      llama: ' + d.llama });
  });
  const count = (k) => rows.filter((x) => x.status === k).length;
  return { rows, identical: count('IDENTICAL'), different: count('DIFFERENT'), refused: count('REFUSED'), missing: count('MISSING') };
}

function printReport(res) {
  for (const r of res.rows) console.log(r.status.padEnd(9) + ' ' + r.name + (r.detail ? '\n    ' + r.detail : ''));
  console.log('\n' + res.identical + ' identical, ' + res.different + ' different, ' + res.refused + ' refused, ' + res.missing + ' missing of ' + res.rows.length);
}

function selfTest() {
  const os = require('os');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'probe-template-'));
  const fail = (m) => { console.error('SELF-TEST FAILED: ' + m); process.exitCode = 1; };
  const { files, lines } = emit(dir, 'M.gguf');
  if (files.length !== PROBES.length) return fail('one body per probe');
  for (const f of files) { const b = JSON.parse(fs.readFileSync(f.body, 'utf8')); if (!Array.isArray(b.messages) || !b.messages.length) return fail('body ' + f.name); }
  const txt = lines.join('\n');
  if (!(txt.includes('/apply-template') && txt.includes('Stop-Process') && txt.includes('createServer().listen(0') && !/--port',\s*'?\d{3,5}/.test(txt))) return fail('procedure: free port, own pid, apply-template');
  if (new Set(files.map((f) => f.stem)).size !== files.length) return fail('stems are unique');
  // nothing written yet: every probe is MISSING
  if (compare(dir).missing !== PROBES.length) return fail('missing files are reported');
  // identical answers, the BOS stripped on the Rust side
  for (const f of files) { fs.writeFileSync(f.rust, '<s>text ' + f.name); fs.writeFileSync(f.llama, JSON.stringify({ prompt: 'text ' + f.name })); }
  let res = compare(dir, '<s>');
  if (res.identical !== PROBES.length) return fail('identical answers with --bos: ' + JSON.stringify(res));
  res = compare(dir);
  if (res.different !== PROBES.length) return fail('without --bos the leading text is a difference');
  // a planted difference in one probe, a refusal in another, a broken answer in a third
  fs.writeFileSync(files[1].llama, JSON.stringify({ prompt: 'text ' + files[1].name + '!' }));
  fs.writeFileSync(files[2].llama, JSON.stringify({ error: { code: 500, message: 'x' } }));
  fs.writeFileSync(files[3].llama, 'not json');
  res = compare(dir, '<s>');
  if (res.different !== 1 || res.refused !== 2 || res.identical !== PROBES.length - 3) return fail('planted difference, refusal and broken answer: ' + JSON.stringify(res));
  if (!res.rows[1].detail.includes('at char')) return fail('the first differing position is reported');
  fs.rmSync(dir, { recursive: true, force: true });
  if (!process.exitCode) console.log('self-test ok');
  return process.exitCode || 0;
}

function main(argv) {
  const val = (k) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : undefined; };
  if (argv.includes('--self-test')) return selfTest();
  if (argv.includes('--list')) { PROBES.forEach(([n, w], i) => console.log(stem(i, n) + '  ' + w)); return 0; }
  if (argv.includes('--emit')) {
    const dir = val('--emit');
    if (!dir || dir.startsWith('--')) { console.error('usage: --emit <dir> [--model <file.gguf>]'); return 2; }
    const model = val('--model');
    if (model && /Llama-3\.2-1B-Instruct-f16/i.test(model)) { console.error('refused: do not run llama.cpp on Llama-3.2-1B-Instruct-f16.gguf (D452)'); return 1; }
    const { files, lines } = emit(dir, model);
    console.log(files.length + ' request bodies written to ' + dir + ' (nothing was started)\n');
    console.log(lines.join('\n'));
    return 0;
  }
  if (argv.includes('--compare')) {
    const dir = val('--compare');
    if (!dir || dir.startsWith('--')) { console.error('usage: --compare <dir> [--bos "<s>"]'); return 2; }
    const res = compare(dir, val('--bos'));
    printReport(res);
    return res.different || res.refused || res.missing ? 1 : 0;
  }
  console.error('usage: --emit <dir> | --compare <dir> | --list | --self-test (see the header)');
  return 2;
}

if (require.main === module) process.exitCode = main(process.argv.slice(2));
module.exports = { PROBES, emit, compare, stem };
