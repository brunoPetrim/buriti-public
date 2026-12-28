// node tools/doors-lib.test.js: the pure helpers of the four doors (tools/doors-lib.js), with what a wrong helper would let pass.
"use strict";
const assert = require("assert");
const { median, noise, pieceOf, sseReader, behind } = require("./doors-lib.js");

assert.strictEqual(median([3, 1, 2]), 2);
assert.strictEqual(median([4, 1, 2, 3]), 2.5);
assert.strictEqual(median([1, NaN, 3]), 2, "a missing round is not a zero");
assert.ok(Number.isNaN(median([])));
assert.strictEqual(noise([90, 100, 110]), 0.1);
assert.strictEqual(noise([100]), 0);

assert.strictEqual(pieceOf({ choices: [{ delta: { content: "a" } }] }), "a");
assert.strictEqual(pieceOf({ choices: [{ delta: {} }] }), "");
assert.strictEqual(pieceOf({ choices: [] }), "");
assert.strictEqual(pieceOf({ type: "content_block_delta", delta: { text: "b" } }), "b");
assert.strictEqual(pieceOf({ type: "message_start" }), "");
assert.strictEqual(pieceOf(null), "");

// events cut anywhere, CRLF, comments, [DONE] and a broken line
const whole = 'event: x\r\ndata: {"a":1}\r\n\r\n: ping\ndata: {"a":2}\n\ndata: [DONE]\n\ndata: {bad\n';
for (let cut = 0; cut <= whole.length; cut++) {
  const r = sseReader(), ev = [...r(whole.slice(0, cut)), ...r(whole.slice(cut))];
  assert.deepStrictEqual(ev.map((e) => e.a || e.unreadable), [1, 2, "{bad"], "cut at " + cut);
}

// slower than the page: a time that grows, a speed that falls; inside 10% passes, noise widens the limit, a cost of the door is taken off
assert.strictEqual(behind([100, 100], [109, 109], { lower: true }).bad, false);
assert.strictEqual(behind([100, 100], [112, 112], { lower: true }).bad, true);
assert.strictEqual(behind([30, 30], [28, 28], { lower: false }).bad, false);
assert.strictEqual(behind([30, 30], [26, 26], { lower: false }).bad, true);
assert.strictEqual(behind([90, 100, 110], [118, 118, 118], { lower: true }).bad, false);
assert.strictEqual(behind([100, 100], [160, 160], { lower: true, extra: 60 }).bad, false);
assert.strictEqual(behind([100], [], { lower: true }).bad, true, "no number is a failure, never a pass");
console.log("doors-lib: all checks passed");
