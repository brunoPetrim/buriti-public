'use strict';
// Test of tools/gpu-account-report.js: canned accounting JSON -> the numbers and the verdict. Planted defects BURITI_PLANT_A34_GPU1=11..14.
const assert = require('assert');
const { test } = require('node:test');
const { selfTest, analyze, render, canned } = require('./gpu-account-report.js');

test('the accounting report: self-test, numbers and verdict', () => {
  const fail = selfTest();
  assert.deepStrictEqual(fail, [], 'self-test: ' + fail.join('; '));

  // the report prints from a JSON text that went through a file-like round trip
  const j = JSON.parse(JSON.stringify(canned()));
  const text = render(analyze(j));
  assert.ok(text.includes('== decode: 10 tokens'), text);
  assert.ok(!text.includes('== prefill'), 'an empty phase is not printed');
});
