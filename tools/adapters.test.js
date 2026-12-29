// Test of web/adapters.js (a70, ROADMAP 138): the list "Adapter for this conversation", what is sent, and the wiring in web/index.html. No browser, no
// server. The same checks run against MUTATED copies of the source (a planted bug each); every mutant must make a check fail.
// Run: node --test tools/adapters.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(ROOT, "web", "adapters.js"), "utf8"));
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));

function load(src) {
  const m = { exports: {} };
  vm.runInNewContext(src, { module: m }, { filename: "adapters.js" });
  return m.exports;
}
// the key itself, with its marker: the test does not depend on the wording
const tr = (k) => ({ adp_default: "default({names})", adp_gone: "gone({name})" }[k] || k);

const LAW = { id: "a-1", name: "law.gguf", scale: 0.5, on: true, fits: true };
const LAW2 = { id: "a-2", name: "law.gguf", scale: 1, on: false, fits: true };
const CITY = { id: "c-1", name: "My city", scale: 1, on: false, fits: true };
const OTHER = { id: "o-1", name: "other", scale: 1, on: false, fits: false };

function checks(P) {
  const bad = [];
  const eq = (name, a, b) => { if (JSON.stringify(a) !== JSON.stringify(b)) bad.push(name + ": " + JSON.stringify(a)); };
  const text = (list, v) => P.options(list, v, tr).map((o) => o.value + "=" + o.text);
  eq("the lines", text([LAW, CITY, OTHER], ""), ["=default(law.gguf)", "none=adp_none", "a-1=law.gguf", "c-1=My city"]);
  eq("none is on", text([CITY], "c-1"), ["=adp_default_none", "none=adp_none", "c-1=My city"]);
  eq("twins show the id", text([LAW, LAW2], ""), ["=default(law.gguf)", "none=adp_none", "a-1=law.gguf (a-1)", "a-2=law.gguf (a-2)"]);
  eq("a chosen one that no longer fits stays in sight", text([LAW, OTHER], "o-1").pop(), "o-1=gone(other)");
  eq("a chosen one that was removed", text([LAW], "x-9").pop(), "x-9=gone(x-9)");
  eq("the list is not known yet", text(null, "a-1").pop(), "a-1=a-1");
  eq("hidden with nothing to choose", [P.visible(null, ""), P.visible([], ""), P.visible([OTHER], "")], [false, false, false]);
  eq("shown", [P.visible([CITY], ""), P.visible([], "x-9"), P.visible(null, "none")], [true, true, true]);
  eq("nothing chosen, nothing sent", P.put({ a: 1 }, ""), { a: 1 });
  eq("sent", [P.put({ a: 1 }, "none"), P.put({}, "c-1")], [{ a: 1, adapter: "none" }, { adapter: "c-1" }]);
  return bad;
}

test("the list and what is sent", () => assert.deepStrictEqual(checks(load(SRC)), []));

test("every planted bug is caught", () => {
  const mutants = [
    ["all.filter((a) => a.on)", "all.filter((a) => !a.on)"],
    ["if (a.fits) out.push", "out.push"],
    ["twin ? a.name", "false ? a.name"],
    ["if (value && !out.some((o) => o.value === value))", "if (false)"],
    ["!!value || (list || []).some((a) => a.fits)", "(list || []).some((a) => a.fits)"],
    ["(list || []).some((a) => a.fits)", "(list || []).length > 0"],
    ["if (value) body.adapter = value;", "body.adapter = value;"],
    ["if (value) body.adapter = value;", ""],
  ];
  for (const [from, to] of mutants) {
    assert.ok(SRC.includes(from), "not in the source: " + from);
    assert.notDeepStrictEqual(checks(load(SRC.replace(from, to))), [], "not caught: " + from + " -> " + to);
  }
});

test("the page has the list, sends it, saves it and brings it back", () => {
  const row = INDEX.slice(INDEX.indexOf('id="adp-row"') - 80, INDEX.indexOf('id="adp-row"') + 700);
  assert.match(row, /hidden/, "the row starts hidden");
  assert.match(row, /<label[^>]*for="adp-sel"[^>]*data-i18n="adp_label"/, "the list has a label");
  assert.match(row, /<select[^>]*id="adp-sel"/);
  assert.match(INDEX, /<script src="\/?adapters\.js/, "the script is loaded");
  assert.match(INDEX, /thinkBody\(\(window\.Adapters \? window\.Adapters\.body/, "the request carries the choice");
  assert.match(INDEX, /adapter: window\.Adapters \? window\.Adapters\.value\(\)/, "the conversation keeps it");
  assert.ok((INDEX.match(/Adapters\.set\(/g) || []).length >= 2, "opening a conversation and starting one set the list");
  assert.match(INDEX, /Adapters\.load\(/, "a change in Models reads the list again");
});
