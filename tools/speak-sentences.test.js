// Sentence by sentence speaking (R92a, web/speak.js): the pure splitter and the wiring of the queue. Run: node --test tools/speak-sentences.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const S = require("../web/speak.js");
const SRC = fs.readFileSync(path.join(__dirname, "..", "web", "speak.js"), "utf8");
const split = S.splitSentences;

test("splits at . ! ? and at a newline, joining short pieces", () => {
  assert.deepEqual(split("Hello there my friend. How are you doing today? I am fine!", { min: 10, firstMin: 5 }), ["Hello there my friend.", "How are you doing today?", "I am fine!"]);
  assert.deepEqual(split("First line is here\nSecond line is here", { min: 10, firstMin: 5 }), ["First line is here", "Second line is here"]);
  assert.deepEqual(split("Ok. Yes. This one is long enough to stand alone.", { min: 20, firstMin: 20 }), ["Ok. Yes. This one is long enough to stand alone."]);
});

test("a number like 3.14, a dot inside a word and a title are not ends", () => {
  assert.deepEqual(split("Pi is about 3.14 today.", { min: 5, firstMin: 5 }), ["Pi is about 3.14 today."]);
  assert.deepEqual(split("See file a.b now.", { min: 5, firstMin: 5 }), ["See file a.b now."]);
  assert.deepEqual(split("Dr. Silva came. J. Silva left.", { min: 5, firstMin: 5 }), ["Dr. Silva came.", "J. Silva left."]);
  assert.deepEqual(split("Version 2.0.1 is out! Great.", { min: 5, firstMin: 5 }), ["Version 2.0.1 is out!", "Great."]);
});

test("a piece longer than the maximum is cut at a comma or a space, never lost", () => {
  const long = "palavra, ".repeat(100).trim();
  const parts = split(long, { max: 100, min: 10 });
  assert.ok(parts.length > 5);
  for (const p of parts) assert.ok(p.length <= 100, p.length);
  assert.equal(parts.join(" ").replace(/\s+/g, " "), long);
  const nospace = "x".repeat(250);
  assert.deepEqual(split(nospace, { max: 100 }).map((p) => p.length), [100, 100, 50]);
});

test("the first piece may be short so the voice starts early; the rest is joined up to the minimum", () => {
  const parts = split("Short start here. And now a second sentence that goes on. Third one. Fourth one is also short.", { firstMin: 10, min: 40 });
  assert.equal(parts[0], "Short start here.");
  assert.ok(parts.slice(1, -1).every((p) => p.length >= 40));
});

test("nothing, spaces and CJK marks do not crash", () => {
  assert.deepEqual(split(""), []);
  assert.deepEqual(split(null), []);
  assert.deepEqual(split("  \n \n"), []);
  assert.ok(split("\u4f60\u597d\u3002\u4eca\u5929\u5f88\u597d\uff01", { min: 1, firstMin: 1 }).length === 2);
  assert.deepEqual(split("...!?"), ["...!?"]);
});

test("no text is lost: the pieces joined hold every word", () => {
  const t = "Um dois tres. Quatro cinco seis! Sete oito nove? Dez onze doze.\nTreze quatorze quinze, dezesseis.";
  for (const o of [{ min: 1, firstMin: 1 }, { min: 30 }, { min: 200, max: 50 }]) {
    assert.deepEqual(split(t, o).join(" ").split(/\s+/), t.split(/\s+/));
  }
});

test("the queue makes one piece at a time, prefetches the next while one plays and stops on a second click", () => {
  assert.ok(/splitSentences\(lim\.text\)/.test(SRC));
  assert.ok(/pending = synth\(cur, choice, parts\[k \+ 1\]\)/.test(SRC), "the next piece is requested after the current one arrived");
  assert.ok(/if \(was\.synthing\)/.test(SRC) && /\/audiogen\/stop/.test(SRC), "a second click cancels the job in flight");
  assert.ok(/cur\.wake/.test(SRC), "a stop wakes the player that is waiting for the end of a piece");
  assert.ok(/announce\(/.test(SRC));
});
