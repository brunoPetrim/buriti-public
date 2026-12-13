// Compares llama-server's /apply-template with the prompt the Buriti code writes for Qwen3-Coder XML tool calls
// (src/tools/xml.rs; expected texts in tools/fixtures/qwen-xml-tool-prompts.json).
//
// RUN BY THE LEAD ONLY (it talks to a llama-server started by the lead, on 127.0.0.1; this script starts nothing and runs no
// third-party binary itself):
//   llama-server -m <Qwen3-Coder-Next or 30B-A3B gguf> --jinja --host 127.0.0.1 --port 8099 -c 2048 -t 2
//   node tools/compare-xml-tools.js --port 8099 --variant next      (30b for the Coder-30B-A3B file)
// Prints PASS/FAIL per case with the first differing position; exit code 1 on any FAIL.
'use strict';
const fs = require('fs');
const http = require('http');
const path = require('path');

const args = process.argv.slice(2);
const opt = (n, d) => { const i = args.indexOf('--' + n); return i >= 0 ? args[i + 1] : d; };
const port = Number(opt('port', '8099'));
const variant = opt('variant', 'next');
const fixture = JSON.parse(fs.readFileSync(opt('fixture', path.join(__dirname, 'fixtures', 'qwen-xml-tool-prompts.json')), 'utf8'));

function post(body) {
  return new Promise((resolve, reject) => {
    const data = Buffer.from(JSON.stringify(body));
    const req = http.request({ host: '127.0.0.1', port, path: '/apply-template', method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': data.length } }, (res) => {
      let s = '';
      res.on('data', (d) => (s += d));
      res.on('end', () => (res.statusCode === 200 ? resolve(JSON.parse(s)) : reject(new Error('HTTP ' + res.statusCode + ' ' + s.slice(0, 300)))));
    });
    req.on('error', reject);
    req.setTimeout(30000, () => req.destroy(new Error('timeout')));
    req.end(data);
  });
}

(async () => {
  let failed = 0;
  for (const c of fixture.cases.filter((x) => x.variants.includes(variant))) {
    try {
      const got = (await post(c.request)).prompt;
      if (got === c.expected) { console.log('PASS', c.name); continue; }
      let i = 0;
      while (i < got.length && i < c.expected.length && got[i] === c.expected[i]) i++;
      failed++;
      console.log('FAIL', c.name, 'first difference at', i, '\n  llama.cpp:', JSON.stringify(got.slice(Math.max(0, i - 40), i + 80)), '\n  buriti   :', JSON.stringify(c.expected.slice(Math.max(0, i - 40), i + 80)));
    } catch (e) {
      failed++;
      console.log('FAIL', c.name, String(e.message || e));
    }
  }
  process.exit(failed ? 1 : 0);
})();
