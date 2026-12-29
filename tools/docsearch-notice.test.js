// Tests of the document-search notice and the "ask again without the search" one-shot (A18-DOCSEARCH). Run: node --test tools/docsearch-notice.test.js
// web/search.js is a browser script, so only the pure block between its markers is loaded (same way as tools/search-cite.test.js).
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const vm = require("node:vm");

const SEARCH_JS = path.join(__dirname, "..", "web", "search.js");
function load(file = SEARCH_JS) {
  const src = fs.readFileSync(file, "utf8");
  const a = src.indexOf("// ---- pure part"), e = "// ---- end of pure part", b = src.indexOf(e);
  assert.ok(a >= 0 && b > a, "the pure block markers are missing from web/search.js");
  const box = {};
  vm.runInNewContext(src.slice(a, b + e.length) + "\nthis.only = srchOnlyCitations; this.arm = srchSkipArm; this.take = srchSkipTake;", box);
  return box;
}

test("citations and empty fences only: flagged; any real text: not flagged", () => {
  const { only } = load();
  assert.strictEqual(only("[file: a.md]\n```\n```\n[file: b.md]"), true);
  assert.strictEqual(only("  \n\n"), false, "an empty answer has no citation shape: the model said nothing, that is another case");
  assert.strictEqual(only("Paris is the capital of France. [file: a.md]"), false);
  assert.strictEqual(only("```python\nprint(1)\n```"), false);
});

test("the skip is armed for one send of the same question and then cleared", () => {
  const { arm, take } = load();
  arm("what is the capital of France?", 1000);
  assert.strictEqual(take("what is the capital of France?", 2000), true);
  assert.strictEqual(take("what is the capital of France?", 2500), false, "one send only");
});

test("another question, an unarmed state and an old arm never skip the search", () => {
  const { arm, take } = load();
  assert.strictEqual(take("anything", 0), false, "nothing armed");
  arm("question one", 1000);
  assert.strictEqual(take("question two", 1500), false, "another text");
  assert.strictEqual(take("question one", 1600), false, "the other text already cleared it");
  arm("question one", 1000);
  assert.strictEqual(take("question one", 1000 + 60001), false, "expired (a send that never happened must not switch the search off later)");
  arm("  spaced  ", 5);
  assert.strictEqual(take("spaced", 6), true, "the text is compared trimmed, as the form does");
  arm("", 5);
  assert.strictEqual(take("", 6), false, "an empty question arms nothing");
});

test("the page wires the pieces: skip before the search, the button, the chip and the keys", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");
  const js = fs.readFileSync(SEARCH_JS, "utf8");
  assert.ok(html.indexOf("srchSkipTake(text, Date.now())") > 0 && html.indexOf("srchSkipTake(") < html.indexOf("if (SEARCH && text && !noSearch)"));
  assert.ok(html.includes("srchSkipArm(text, Date.now())") && html.includes('t("srch_again")') && html.includes("requestSubmit()"));
  assert.ok(html.includes('t("srch_once_note")'));
  assert.ok(js.includes('t("srch_chip")') && js.includes('t("srch_off_said")'));
  // the five new keys (srch_chip, srch_off_said, srch_again, srch_again_done, srch_once_note) are added by the lead: tools/check-i18n.js --strict checks them
});

test("the Rust instruction keeps the small-model rules (the Rust test checks the real text)", () => {
  const rs = fs.readFileSync(path.join(__dirname, "..", "src", "search", "text.rs"), "utf8");
  assert.ok(rs.includes("ignore them and answer it normally") && rs.includes("name a file only if you used its passage"));
});

test("the check has teeth: planted bugs in the one-shot are caught", () => {
  const src = fs.readFileSync(SEARCH_JS, "utf8");
  const bugs = [
    src.replace("  srchSkipText = null;\n  return hit;", "  return hit;"), // never cleared: the search stays off
    src.replace("&& now - srchSkipAt <= SRCH_SKIP_MS", ""), // never expires
    src.replace("srchSkipText === String(text || \"\").trim()", "true"), // any question skips
  ];
  for (const [i, bug] of bugs.entries()) {
    assert.notStrictEqual(bug, src, "planted bug " + i + " did not apply");
    const tmp = path.join(os.tmpdir(), "docsearch-planted-" + process.pid + "-" + i + ".js");
    fs.writeFileSync(tmp, bug);
    try {
      const { arm, take } = load(tmp);
      arm("q", 1000);
      const first = take("q", 1001), again = take("q", 1002);
      arm("q", 1000);
      const other = take("other", 1001);
      arm("q", 1000);
      const late = take("q", 1000 + 60001);
      assert.ok(!(first === true && again === false && other === false && late === false), "planted bug " + i + " went unnoticed");
    } finally { fs.unlinkSync(tmp); }
  }
});
