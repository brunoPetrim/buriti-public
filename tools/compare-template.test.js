'use strict';
// Runs the self-test of tools/compare-template.js (the GGUF reader, the diff and the --batch mode). Pure node; starts nothing but node itself.
const assert = require('assert');
const path = require('path');
const { spawnSync } = require('child_process');

const tool = path.join(__dirname, 'compare-template.js');
const r = spawnSync(process.execPath, [tool, '--self-test'], { encoding: 'utf8' });
assert.strictEqual(r.status, 0, 'self-test failed:\n' + r.stdout + r.stderr);
assert.ok(/self-test ok \((\d+) checks\)/.test(r.stdout), r.stdout);
// the batch mode refuses a missing model instead of throwing a stack
const missing = spawnSync(process.execPath, [tool, '--batch', path.join(__dirname, 'fixtures', 'tool-prompts', 'laguna.json'), path.join(__dirname, 'no-such-model.gguf')], { encoding: 'utf8' });
assert.strictEqual(missing.status, 1);
assert.ok(!/at Object|at Module/.test(missing.stderr), missing.stderr);
console.log('compare-template.test.js ok');
