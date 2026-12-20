// Pure functions of tools/measure-moe-stream.js (no model, no executable).
'use strict';
const assert = require('assert');
const m = require('./measure-moe-stream.js');

const r = m.parseResult('running 1 test\nRESULT load_s=1.0 gen_tps=2.5 hash=ab lookups=3\nok\n');
assert.deepStrictEqual(r, { load_s: '1.0', gen_tps: '2.5', hash: 'ab', lookups: '3' });
assert.strictEqual(m.parseResult('nothing'), null);
// libtest with one thread prints "test x ... " without a line break before the output
assert.strictEqual(m.parseResult('test a::b ... RESULT hash=1').hash, '1');
assert.strictEqual(m.median([3, 1, 2]), 2);
assert.strictEqual(m.median([4, 1, 2, 3]), 2.5);
assert.deepStrictEqual(m.differingGroups([{ group: 'mapped', hash: '1' }, { group: 'mapped', hash: '1' }, { group: 'lazy', hash: '2' }]), []);
assert.deepStrictEqual(m.differingGroups([{ group: 'mapped', hash: '1' }, { group: 'mapped', hash: '2' }, { group: 'lazy', hash: '2' }]), ['mapped']);
const cfgs = m.configs(100);
assert.strictEqual(cfgs.length, 6);
assert.deepStrictEqual(cfgs[0].env, {});
assert.ok(cfgs.filter((c) => c.group === 'lazy').every((c) => c.env.BURITI_MOE_LAZY_REPACK === '1'));
assert.ok(m.summary([{ name: 'base', gen_tps: '2', prefill_tps: '4', read_mb: 'na' }], ['base'])[0].includes('read MB na'));
console.log('measure-moe-stream: OK');
