// node tools/doors-lib.test.js: the pure helpers of the four doors (tools/doors-lib.js), with what a wrong helper would let pass.
"use strict";
const assert = require("assert");
const { median, noise, pieceOf, sseReader, behind, allowedMs, firstWord } = require("./doors-lib.js");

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

// the milliseconds allowed in the first word: 60 for every door; the command line gets max(60, 3 x the start of a command + 40)
assert.strictEqual(allowedMs("openai", 10), 60);
assert.strictEqual(allowedMs("anthropic", 500), 60, "only the command line starts a process");
assert.strictEqual(allowedMs("cli", 10), 70);
assert.strictEqual(allowedMs("cli", 5), 60, "never under 60");
assert.strictEqual(allowedMs("cli", 30), 130);
for (const odd of [NaN, undefined, null, 0, -4, Infinity]) assert.strictEqual(allowedMs("cli", odd), 60, "no measured start: the fixed 60 ms, " + odd);
{
  // the run that failed on a shared runner: the command line at 91 ms against 17 ms of the page, a command starts and ends in 10 ms
  const w = firstWord("cli", [17, 17, 17], [91, 91, 91], 10);
  assert.strictEqual(w.ms, 64); assert.strictEqual(w.allowMs, 70);
  assert.strictEqual(w.ok, true, "64 ms is inside the 70 ms the start of a command allows");
  assert.ok(w.ratio > w.allowed, "the ratio alone would have failed it");
  assert.match(w.detail, /^4\.76x the page \(allowed 1\.10x or 70 ms, 64 ms\)$/, w.detail);
  // the same numbers through another door get no such allowance, and a command line far behind still fails
  assert.strictEqual(firstWord("openai", [17, 17, 17], [91, 91, 91], 10).ok, false);
  assert.strictEqual(firstWord("cli", [17, 17, 17], [120, 120, 120], 10).ok, false, "93 ms over the page");
  assert.strictEqual(firstWord("cli", [17, 17, 17], [300, 300, 300], 30).ok, false, "a slow start widens the allowance, it does not remove it");
  // inside the ratio it passes whatever the milliseconds; no number is a failure
  assert.strictEqual(firstWord("openai", [1000, 1000], [1090, 1090], 10).ok, true);
  assert.strictEqual(firstWord("cli", [17, 17], [], 10).ok, false);
}
console.log("doors-lib: all checks passed");
