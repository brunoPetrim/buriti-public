'use strict';
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { PROBES, emit, compare } = require('./probe-template.js');

test('the probe emitter writes one body per probe and starts nothing', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'probe-t-'));
  const { files, lines } = emit(dir, 'M.gguf');
  assert.strictEqual(files.length, PROBES.length);
  for (const f of files) assert.ok(Array.isArray(JSON.parse(fs.readFileSync(f.body, 'utf8')).messages));
  const txt = lines.join('\n');
  assert.ok(txt.includes('/apply-template') && txt.includes('Stop-Process -Id $srv.Id'));
  assert.ok(!/--port',\s*'?\d{3,5}/.test(txt), 'no fixed port');
  fs.rmSync(dir, { recursive: true, force: true });
});

test('the comparison tells identical, different, refused and missing apart', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'probe-t-'));
  const { files } = emit(dir, 'M.gguf');
  assert.strictEqual(compare(dir).missing, PROBES.length);
  for (const f of files) { fs.writeFileSync(f.rust, '<s>A'); fs.writeFileSync(f.llama, JSON.stringify({ prompt: 'A' })); }
  assert.strictEqual(compare(dir, '<s>').identical, PROBES.length);
  fs.writeFileSync(files[0].llama, JSON.stringify({ prompt: 'B' }));
  fs.writeFileSync(files[1].llama, '{"error":1}');
  const r = compare(dir, '<s>');
  assert.deepStrictEqual([r.different, r.refused], [1, 1]);
  fs.rmSync(dir, { recursive: true, force: true });
});
