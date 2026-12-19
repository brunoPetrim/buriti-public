"use strict";
// Run: node --test tools/compare-whisper-stats.test.js
const test = require("node:test");
const assert = require("node:assert");
const { compare } = require("./compare-whisper-stats.js");

const stats = (mean, std) => ({ n: 100, mean, std, min: -1, max: 1 });
const doc = (m, e) => ({ mel: stats(m, 0.5), encoder: stats(e, 2) });

test("equal files agree", () => assert.strictEqual(compare(doc(0.1, 0.3), doc(0.1, 0.3)).ok, true));
test("a mel mean off by 0.01 is over the limit", () => {
  const r = compare(doc(0.11, 0.3), doc(0.1, 0.3));
  assert.strictEqual(r.ok, false);
  assert.ok(r.lines.some((l) => l.startsWith("mel.mean") && l.includes("over the limit")));
});
test("the encoder difference is relative to its std", () => {
  assert.strictEqual(compare(doc(0.1, 0.33), doc(0.1, 0.3)).ok, true); // 0.03 / 2 = 0.015
  assert.strictEqual(compare(doc(0.1, 0.4), doc(0.1, 0.3)).ok, false); // 0.1 / 2 = 0.05
});
test("a missing part or a different size fails", () => {
  assert.strictEqual(compare({ mel: stats(0, 1) }, doc(0, 0)).ok, false);
  const a = doc(0, 0); a.mel.n = 99;
  assert.strictEqual(compare(a, doc(0, 0)).ok, false);
});
