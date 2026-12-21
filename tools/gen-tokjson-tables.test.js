'use strict';
// The generated Unicode tables of the generic tokenizer.json reader are what the generator gives (node only, no compile).
const assert = require('assert');
const { spawnSync } = require('child_process');
const path = require('path');

const r = spawnSync(process.execPath, [path.join(__dirname, 'gen-tokjson-tables.js'), '--check'], { encoding: 'utf8' });
assert.strictEqual(r.status, 0, 'src/hfmodel/tokjson/tables.rs is stale: run node tools/gen-tokjson-tables.js\n' + r.stdout + r.stderr);
console.log('gen-tokjson-tables.test.js: ok');
