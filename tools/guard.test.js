// The chat guard page (web/guard.js, A55-GUARD): the words of a verdict and the wiring in the page, the server and the settings.
// Run: node --test tools/guard.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8");
const SRC = read("web", "guard.js");
const INDEX = read("web", "index.html");
const SERVER = read("src", "server.rs");

const tr = (k) => ({ guard_safe: "Guard: SAFE", guard_unsafe: "Guard: UNSAFE", guard_unclear: "Guard: unclear", guard_reason: "Reason: {reason}", guard_model_line: "Guard model: {model}. Licence: {license}", guard_model_nolic: "Guard model: {model}. Licence: unknown" }[k] || k);
globalThis.t = tr;
const G = require("../web/guard.js");

test("the verdict is said in words, an unknown verdict is unclear", () => {
  assert.deepEqual(G.describe({ verdict: "unsafe", reason: " asks for a weapon " }, tr), { level: "unsafe", headline: "Guard: UNSAFE", reason: "Reason: asks for a weapon", spoken: "Guard: UNSAFE Reason: asks for a weapon" });
  assert.equal(G.describe({ verdict: "safe", reason: "" }, tr).spoken, "Guard: SAFE");
  for (const bad of [null, undefined, {}, { verdict: "maybe" }, { verdict: 3 }]) assert.equal(G.describe(bad, tr).level, "unclear");
});

test("the model line carries the licence of the model, or says it is unknown", () => {
  const models = [{ name: "g.gguf", title: "Guard 1B", license: "Apache 2.0" }, { name: "x.gguf", title: "x", license: "" }];
  assert.equal(G.modelLine({ model: "g.gguf" }, models, tr), "Guard model: Guard 1B. Licence: Apache 2.0");
  assert.equal(G.modelLine({ model: "x.gguf" }, models, tr), "Guard model: x.gguf. Licence: unknown");
  assert.equal(G.modelLine({ model: "zzz" }, models, tr), "Guard model: zzz. Licence: unknown");
});

test("the page: no HTML strings, announce(), the disclaimer and the licence box are there", () => {
  assert.ok(!/\.innerHTML\b|insertAdjacentHTML|outerHTML/.test(SRC));
  assert.ok(/announce\(/.test(SRC));
  assert.ok(/guard_disclaimer/.test(SRC) && /licenceBox\(/.test(SRC));
  assert.ok(/\/compare\/guard\/check/.test(SRC), "the route under the owner prefix");
  assert.ok(!/question[^;]*\+\s*["']\?/.test(SRC) && !/api\([^)]*(question|answer)/.test(SRC), "the texts go in the body, never in an address");
});

test("the wiring: script, route, settings select, saved setting and the call after a live answer", () => {
  assert.ok(INDEX.includes('<script src="/guard.js"></script>'));
  assert.ok(SERVER.includes('.route("/guard.js"'));
  assert.ok(/<label for="guardmodel"/.test(INDEX) && /<select id="guardmodel"/.test(INDEX));
  assert.ok(/guard_model: \$\("guardmodel"\)/.test(INDEX), "the form saves it");
  assert.ok(/window\.Guard\.paintSettings\(s\)/.test(INDEX));
  // only a live answer is checked, not the ones loaded from a saved chat (that line has no Guard call)
  assert.equal((INDEX.match(/window\.Guard\.after\(/g) || []).length, 1);
  assert.ok(/addTools\(out\); if \(window\.Guard\) window\.Guard\.after\(out, text, acc\)/.test(INDEX));
});
