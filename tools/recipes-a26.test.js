// Tests of the second slice of the Recipes screen (web/recipes.js): conditions, spreadsheet and search steps, export, the preview of an import and the
// schedule form. No browser. Planted bugs are made on a copy of the source and each must make its scenario fail.
// Run: node --test tools/recipes-a26.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
globalThis.RecSteps = require("../web/recipes-steps.js"); // recipes.js uses it as a global of the page
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const read = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = read("web", "recipes.js");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

function validateScenario(X) {
  const keys = (steps) => X.validate({ title: "T", steps }).map((p) => p.key);
  const input = (source) => ({ kind: "input", source });
  const ask = { kind: "ask", prompt: "{input}", map: false };
  const cond = (o) => Object.assign(X.newStep("if"), o);
  const sheet = { kind: "sheet", question: "total?" };
  assert.deepEqual(keys([input("table"), sheet]), []);
  assert.deepEqual(keys([input("table"), ask]), ["rec_p_table"]);
  assert.deepEqual(keys([input("any"), sheet]), ["rec_p_sheet_input"]);
  assert.deepEqual(keys([input("table"), { kind: "sheet", question: " " }]), ["rec_p_question"]);
  assert.deepEqual(keys([input("any"), ask, cond({ text: "x" })]), ["rec_p_if_next"]);
  assert.deepEqual(keys([input("any"), cond({ text: "x" }), cond({ text: "y" }), ask]), ["rec_p_if_next"]);
  assert.deepEqual(keys([input("any"), cond({ text: " " }), ask]), ["rec_p_if_text"]);
  assert.deepEqual(keys([input("any"), cond({ test: "longer_than", chars: 0 }), ask]), ["rec_p_if_chars"]);
  assert.deepEqual(keys([input("any"), cond({ test: "shorter_than", chars: 5 }), ask]), []);
  assert.deepEqual(keys([input("any"), { kind: "search", query: "{input}" }, ask]), []);
  assert.deepEqual(keys([input("any"), { kind: "search", query: "" }, ask]), ["rec_p_question"]);
}
function gateScenario(X) {
  const r = { steps: [{ kind: "input", source: "any" }, { kind: "search", query: "{input}" }] };
  const st = { input: { text: "q" }, engineReady: true };
  assert.equal(X.whyNotRun(r, st), "rec_why_index");
  assert.equal(X.whyNotRun(r, Object.assign({ indexId: "a" }, st)), "");
  const t = { steps: [{ kind: "input", source: "table" }, { kind: "sheet", question: "q" }] };
  assert.equal(X.whyNotRun(t, st), "rec_why_input", "typed text is not a spreadsheet");
  assert.equal(X.whyNotRun(t, { input: { file: "a.csv" } }), "");
}
function exportScenario(X) {
  const r = { id: "secret-id", builtin: true, version: 1, title: "T", description: "d", steps: [{ kind: "input", source: "any" }, { kind: "save", name: "a.txt" }] };
  const out = X.exportOf(r);
  assert.deepEqual(Object.keys(out), ["format", "version", "recipe"]);
  assert.equal(out.format, "buriti-recipe");
  assert.deepEqual(Object.keys(out.recipe).sort(), ["description", "steps", "title", "version"], "no id, no ready-made flag");
}
function previewScenario(X) {
  const steps = [{ kind: "input", source: "any" }, { kind: "ask", prompt: "P <b>", map: true }, { kind: "if", test: "contains", text: "w" }, { kind: "save", name: "a.txt" }, { kind: "if", test: "longer_than", chars: 9 }, { kind: "search", query: "Q" }, { kind: "sheet", question: "S" }];
  const p = X.previewOf({ steps });
  assert.equal(p.length, steps.length, "every step is shown");
  assert.deepEqual(p.map((x) => x.text), ["", "P <b>", "w", "", "", "Q", "S"], "the exact instructions are shown");
  assert.equal(p[1].key, "rec_pv_ask_map");
  assert.equal(p[3].vars.name, "a.txt");
  assert.equal(p[4].vars.n, 9);
}
function timingScenario(X) {
  assert.deepEqual(X.timingOf("every", "15", ""), { every_minutes: 15, at: "" });
  assert.equal(X.timingOf("every", "14", ""), null);
  assert.equal(X.timingOf("every", "20.5", ""), null);
  assert.equal(X.timingOf("every", "999999", ""), null);
  assert.deepEqual(X.timingOf("daily", "", "07:30"), { every_minutes: 0, at: "07:30" });
  assert.equal(X.timingOf("daily", "", "24:00"), null);
  assert.equal(X.timingOf("daily", "", ""), null);
}

test("the new steps are validated like the server does", () => validateScenario(L));
test("the Start button asks for an index or a spreadsheet", () => gateScenario(L));
test("an export holds no id and no path", () => exportScenario(L));
test("the preview of an import shows every step and its exact text", () => previewScenario(L));
test("the schedule form refuses bad times", () => timingScenario(L));

const PLANTS = [
  ["a condition may be last", '|| steps[i + 1].kind === "if") out.push', '&& steps[i + 1].kind === "if") out.push', validateScenario],
  ["a search without an index starts", '&& !st.indexId) return "rec_why_index"', '&& false) return "rec_why_index"', gateScenario],
  ["the export keeps the id", "recipe: { version: 1, title: r.title", "recipe: { id: r.id, version: 1, title: r.title", exportScenario],
  ["the preview hides the prompt", "vars: {}, text: s.prompt }", 'vars: {}, text: "" }', previewScenario],
  ["short intervals are accepted", "n >= MIN_EVERY", "n >= 1", timingScenario],
];
for (const [name, from, to, scenario] of PLANTS) {
  test("planted bug is caught: " + name, () => {
    assert.ok(SRC.includes(from), "the planted text exists");
    assert.throws(() => scenario(load(SRC.replace(from, to))));
  });
}

test("every text of the second slice has an English text", () => {
  const keys = require("./lib-i18n-en").english();
  const used = new Set(["rec_st_skipped"]);
  for (const k of L.TESTS) used.add("rec_test_" + k);
  for (const k of ["any", "text", "file", "table"]) used.add("rec_pv_input_" + k);
  for (const k of ["ask", "ask_map", "translate", "sheet", "search", "save"].concat(L.TESTS.map((t) => "if_" + t))) used.add("rec_pv_" + k);
  for (const k of ["running", "done", "failed", "cancelled"]) used.add("rec_sched_st_" + k);
  for (const m of SRC.matchAll(/"(rec_(?:sched|import|export|imp|p|why|f|no|in)_[a-z_]+)"/g)) if (!m[1].endsWith("_")) used.add(m[1]);
  // ids of elements are not text keys
  for (const id of ["rec_imp_h"]) used.delete(id);
  for (const k of used) assert.ok(typeof keys[k] === "string" && keys[k].length > 0, "missing English text: " + k);
  for (const m of read("src", "recipes", "schedule.rs").concat(read("src", "recipes", "portable.rs")).matchAll(/coded\("(err_[a-z_]+)"/g)) assert.ok(keys[m[1]], "no English text for " + m[1]);
});

test("the server side of the wiring", () => {
  const api = read("src", "recipes", "api.rs"), sched = read("src", "recipes", "schedule.rs");
  assert.ok(/\/recipes\/import/.test(api) && /\/recipes\/schedules\/switch/.test(sched));
  assert.ok((sched.match(/owner_only\(&headers\)\?;/g) || []).length >= 5, "every schedule route is for the owner");
  assert.ok(/recipes::schedule::spawn/.test(read("src", "cli", "boot.rs")), "the scheduler is started with the server");
  assert.ok(/kind === "table"|kind = "table"/.test(SRC) && /Some\("table"\)/.test(read("src", "server.rs")), "the file browser lists spreadsheets");
  assert.ok(!/h\("section"/.test(SRC) && !SRC.includes("innerHTML"));
});
