// Developer screen (web/dev.js): the pure helpers (level filter, the text Copy puts on the clipboard) and the markup rules of the
// project (real buttons, labels, no innerHTML, no polling of a hidden panel). Run: node --test tools/dev-screen.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const LF = String.fromCharCode(13, 10);
const read = (p) => fs.readFileSync(path.join(__dirname, "..", p), "utf8").split(LF).join(String.fromCharCode(10));
const { filterLines, linesText, num, secs, firstWord } = require("../web/dev.js");

const LINES = [
  { ts: 1, level: "info", text: "GET /v1/models 200 3 ms" },
  { ts: 2, level: "warn", text: "POST /v1/chat/completions 404 1 ms" },
  { ts: 3, level: "error", text: "[engine] load failed: out of memory" },
];

test("the level filter keeps the level and above", () => {
  assert.strictEqual(filterLines(LINES, "all").length, 3);
  assert.deepStrictEqual(filterLines(LINES, "warn").map((l) => l.ts), [2, 3]);
  assert.deepStrictEqual(filterLines(LINES, "error").map((l) => l.ts), [3]);
  assert.strictEqual(filterLines(null, "all").length, 0);
  assert.strictEqual(filterLines([{ ts: 9, text: "no level" }], "all").length, 1, "a line with no level counts as info");
  assert.strictEqual(filterLines([{ ts: 9, text: "no level" }], "warn").length, 0);
});

test("the copied text is newest first, one line each, with the level", () => {
  const txt = linesText(LINES, "warn", (ts) => "T" + ts);
  assert.strictEqual(txt, "T3  [error]  [engine] load failed: out of memory" + String.fromCharCode(10) + "T2  [warn]  POST /v1/chat/completions 404 1 ms");
  assert.strictEqual(linesText([], "all", String), "");
});

test("numbers", () => {
  assert.strictEqual(num(12.345, "en"), "12.3");
  assert.strictEqual(secs(1500, "en"), "1.5 s");
  assert.strictEqual(num(undefined, "en"), "0");
  assert.strictEqual(firstWord(2300, "en"), "2.3 s");
  assert.strictEqual(firstWord(0, "en"), "0 s");
  assert.strictEqual(firstWord(null, "en"), "-", "unknown is not zero");
  assert.strictEqual(firstWord(undefined, "en"), "-");
});

test("the source follows the interface rules", () => {
  const src = read("web/dev.js"), html = read("web/index.html");
  assert.ok(!/innerHTML/.test(src), "no innerHTML");
  for (const id of ["dev-copy", "dev-refresh"]) assert.ok(new RegExp('<button[^>]*id="' + id + '"').test(html), id + " is a button");
  assert.ok(/<label for="dev-level"/.test(html), "the filter has a label");
  assert.ok(/document\.hidden/.test(src) && /classList\.contains\("s-api"\)|s-api/.test(src), "no refresh while hidden");
  assert.ok(/<script src="\/dev\.js"><\/script>/.test(html), "the script is loaded");
  assert.ok(!/DEV_SIG|function loadDev/.test(html), "the old inline panel code is gone");
  const server = read("src/server.rs");
  assert.ok(/"\/dev\.js"/.test(server), "the route of the script exists");
});
