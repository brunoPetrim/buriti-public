// Tests of the "the model only cited files" check of web/search.js (m30, 2026-12-09). Run: node --test tools/search-cite.test.js
// search.js is a browser script (it touches the page when loaded), so the test loads only the pure block between its markers.
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

function load(file = path.join(__dirname, "..", "web", "search.js")) {
  const src = fs.readFileSync(file, "utf8");
  const a = src.indexOf("// ---- pure part"), e = "// ---- end of pure part", b = src.indexOf(e);
  assert.ok(a >= 0 && b > a, "the pure block markers are missing from web/search.js");
  const box = {};
  vm.runInNewContext(src.slice(a, b + e.length) + "\nthis.srchStrip = srchStrip; this.srchOnlyCitations = srchOnlyCitations;", box);
  return box;
}
const { srchOnlyCitations: only, srchStrip: strip } = load();

test("the answers the owner saw are flagged", () => {
  assert.strictEqual(only("[file: hello-world-go.md] ```` ````"), true);
  assert.strictEqual(only([1,2,3,4,5].map((n) => "[" + n + "] file: notes.txt (part " + n + " of 10)").join("\n")), true, "five headers with their part counts");
  assert.strictEqual(only("[1] file: notes.txt, [2] file: notes.txt, [3] file: notes.txt, [4] file: notes.txt"), true);
  assert.strictEqual(only("[1] file: notes.txt (part 8 of 10)\n```\n```\n[2] file: notes.txt (part 9 of 10)"), true);
  assert.strictEqual(only("[file: notes.txt], for example [file: ...]"), true);
  assert.strictEqual(only("Passage 1, from the file \"roadmap.md\" (part 2 of 7):\n```\n```"), true);
  assert.strictEqual(only("```markdown\n```\n[file: a.md]\n```\n```"), true);
});

test("a real answer is never flagged, with or without a citation", () => {
  assert.strictEqual(only("The own engine reaches about 25 tokens per second [file: roadmap.md]."), false);
  assert.strictEqual(only("Sim."), false, "short, but no citation shape was cut");
  assert.strictEqual(only(""), false);
  assert.strictEqual(only(undefined), false);
  assert.strictEqual(only("```js\nconst a = 1;\n```"), false, "a code block with content is an answer");
  assert.strictEqual(strip("```Hello, world\n```").cut, 0, "a fence whose first line is a sentence is not an empty fence (seen in a 0.5B answer)");
  assert.strictEqual(only("```go run -o hello main.go\n```"), false);
  assert.strictEqual(only("O motor proprio le arquivos GGUF e roda Qwen2 [1] file: a.md"), false);
  assert.strictEqual(only("Nao encontrei nos documentos solicitados. [file: a.md]"), false);
});

test("the limit is 20 letters left after the citations are cut", () => {
  assert.strictEqual(strip("[file: a.md] abcdefghijklmnopqrs").letters, 19);
  assert.strictEqual(only("[file: a.md] abcdefghijklmnopqrs"), true);
  assert.strictEqual(only("[file: a.md] abcdefghijklmnopqrst"), false);
  assert.strictEqual(only("[file: a.md] \u00e1\u00e9\u00ed\u00f3\u00fa\u00e3\u00f5\u00e7\u00e1\u00e9\u00ed\u00f3\u00fa\u00e3\u00f5\u00e7\u00e1\u00e9\u00ed\u00f3"), false, "accented letters count as letters (20 here)");
});

test("the check has teeth: a planted bug in the block is caught by this file", () => {
  // the same block with the threshold turned into 0 and with the cut counter ignored must fail some assertion above
  const src = fs.readFileSync(path.join(__dirname, "..", "web", "search.js"), "utf8");
  const bugs = [src.replace("r.letters < 20", "r.letters < 0"), src.replace("r.cut > 0 && ", "")];
  for (const bug of bugs) {
    assert.notStrictEqual(bug, src, "the planted bug did not apply");
    const tmp = path.join(require("node:os").tmpdir(), "search-cite-planted-" + process.pid + ".js");
    fs.writeFileSync(tmp, bug);
    try {
      const b = load(tmp).srchOnlyCitations;
      const wrong = [b("[file: a.md] ```` ````") !== true, b("Sim.") !== false].some(Boolean);
      assert.ok(wrong, "a planted bug went unnoticed");
    } finally { fs.unlinkSync(tmp); }
  }
});
