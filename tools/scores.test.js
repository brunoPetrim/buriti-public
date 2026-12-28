// The independent scores of the Models screen (web/scores.js). Run: node --test tools/scores.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").replace(/\r\n/g, "\n");
const { SCORES, SCORES_READ, SCORES_URL, scoreOf } = require("../web/scores.js");

test("every scored id is a catalog id, and the numbers are in order", () => {
  const catalog = new Set(JSON.parse(read("src", "catalog", "data.json")).models.map((m) => m.id));
  for (const [id, [s, lo, hi]] of Object.entries(SCORES)) {
    assert.ok(catalog.has(id), id + " is not in the catalog");
    assert.ok(0 <= lo && lo <= s && s <= hi && hi <= 100, id);
  }
  assert.match(SCORES_READ, /^\d{4}-\d\d-\d\d$/);
  assert.ok(SCORES_URL.startsWith("https://huggingface.co/"));
});

test("a model without a row of its own has no score, not even a relative of a scored one", () => {
  for (const id of ["muse-glimmer-1.5-30b", "qwen4-35b-a3b", "nemotron-labs-cascade-3", "", undefined, "constructor", "__proto__"]) assert.strictEqual(scoreOf(id), null, String(id));
  assert.deepStrictEqual(scoreOf("muse-glimmer-1.5-30b-iq3s"), { score: 73, low: 67, high: 79, date: SCORES_READ });
});

test("the page shows it beside the memory verdict and serves the file", () => {
  const page = read("web", "index.html");
  assert.ok(page.includes('fitBlock(e.fit, "cat:" + e.id), scoreBox(e.id), renderCatalogInfo(e)'));
  assert.ok(page.includes('<script src="/scores.js"></script>'));
  assert.ok(read("src", "server.rs").includes('"/scores.js"') && read("src", "webdev.rs").includes('"scores.js"'));
});
