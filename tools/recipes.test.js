// Tests of the pure logic of the Recipes screen (web/recipes.js) and of its wiring: no browser, no server. The scenarios are plain functions that take
// the logic object, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (a slug that is not unique, a step
// that can move above the input, the input step that can be removed, a progress announcement for every part of a long text, a file name with "..").
// Each planted bug must make its scenario fail. Also checks that every text the screen asks for exists in NEW-I18N-KEYS.json (or in the repository's
// English table once the lead has merged it), that the error codes of the Rust side have texts, that the limits match src/recipes/mod.rs and that the
// four ready-made recipes (src/recipes/builtin.json) pass the same validation as the editor.
// Run: node --test tools/recipes.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
globalThis.RecSteps = require("../web/recipes-steps.js"); // recipes.js uses it as a global of the page
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(ROOT, "web", "recipes.js"), "utf8"));
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));
const MODRS = LF(fs.readFileSync(path.join(ROOT, "src", "recipes", "mod.rs"), "utf8"));
const BUILTIN = JSON.parse(fs.readFileSync(path.join(ROOT, "src", "recipes", "builtin.json"), "utf8"));

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function slugScenario(X) {
  assert.equal(X.slugify("Summarize a document", []), "summarize-a-document");
  assert.equal(X.slugify("Resumo do contrato ção", []), "resumo-do-contrato-cao");
  assert.equal(X.slugify("  --A  B--  ", []), "a-b");
  assert.equal(X.slugify("", []), "recipe");
  assert.equal(X.slugify("日本語", []), "recipe", "no ASCII letters: a neutral id");
  assert.equal(X.slugify("run", []), "recipe", "a name that would clash with a route");
  assert.equal(X.slugify("New", []), "recipe");
  assert.equal(X.slugify("run", ["recipe"]), "recipe-2");
  // unique among the existing ids
  assert.equal(X.slugify("Notes", ["notes"]), "notes-2");
  assert.equal(X.slugify("Notes", ["notes", "notes-2"]), "notes-3");
  const long = X.slugify("a".repeat(100), []);
  assert.ok(long.length <= 48 && /^[a-z0-9][a-z0-9-]*$/.test(long));
}
function moveScenario(X) {
  const s = [X.newStep("input"), X.newStep("ask"), X.newStep("translate"), X.newStep("save")];
  const kinds = (a) => a.map((x) => x.kind).join(",");
  assert.equal(kinds(X.moveStep(s, 2, -1)), "input,translate,ask,save");
  assert.equal(kinds(X.moveStep(s, 1, 1)), "input,translate,ask,save");
  assert.equal(kinds(X.moveStep(s, 1, -1)), "input,ask,translate,save", "nothing moves above the input");
  assert.equal(kinds(X.moveStep(s, 0, 1)), "input,ask,translate,save", "the input does not move");
  assert.equal(kinds(X.moveStep(s, 3, 1)), "input,ask,translate,save", "the last step cannot go down");
  assert.equal(kinds(X.moveStep(s, 9, -1)), "input,ask,translate,save");
  assert.equal(kinds(s), "input,ask,translate,save", "the original list is never changed");
  assert.equal(kinds(X.removeStep(s, 2)), "input,ask,save");
  assert.equal(kinds(X.removeStep(s, 0)), "input,ask,translate,save", "the input step cannot be removed");
  assert.equal(kinds(X.removeStep(s, 7)), "input,ask,translate,save");
  assert.equal(kinds(X.addStep(s, "ask", 12)), "input,ask,translate,save,ask");
  assert.equal(kinds(X.addStep(s, "input", 12)), "input,ask,translate,save", "only the first step takes the input");
  assert.equal(kinds(X.addStep(s, "shell", 12)), "input,ask,translate,save", "only the four kinds of step exist");
  assert.equal(kinds(X.addStep(s, "ask", 4)), "input,ask,translate,save", "the limit of steps");
}
function fileScenario(X) {
  for (const ok of ["summary.txt", "my notes.md", "a-b_c.CSV", "x.json", "page.html", "a.b.txt"]) assert.ok(X.validFilename(ok), ok);
  for (const bad of ["", ".", "..", "../x.txt", "a/b.txt", "a\\b.txt", "C:x.txt", "x.txt:evil", "x.txt ", ".hidden.txt", "a..b.txt", "x", "x.exe", "x.bat", ".txt", "con.txt", "NUL.md", "com1.txt", "lpt9.txt", "a*b.txt", "tab\there.txt"]) assert.ok(!X.validFilename(bad), JSON.stringify(bad));
  assert.ok(X.validFilename("com0.txt"));
  assert.ok(!X.validFilename("a".repeat(100) + ".txt"));
}
function validateScenario(X) {
  const good = X.blankRecipe("a", "A");
  good.steps[1].prompt = "Summarize: {previous}";
  assert.deepEqual(X.validate(good), []);
  const keys = (r) => X.validate(r).map((p) => p.key);
  const mk = (f) => { const r = JSON.parse(JSON.stringify(good)); f(r); return r; };
  assert.deepEqual(keys(mk((r) => { r.title = "  "; })), ["rec_p_title"]);
  assert.deepEqual(keys(mk((r) => { r.steps = [r.steps[0]]; })), ["rec_p_steps"]);
  assert.deepEqual(keys(mk((r) => { r.steps[1].prompt = " "; })), ["rec_p_prompt"]);
  assert.deepEqual(keys(mk((r) => { r.steps[1].prompt = "Summarize"; })), ["rec_p_placeholder"]);
  assert.deepEqual(keys(mk((r) => { r.steps[1].prompt = "{input} {previous}"; r.steps[1].map = true; })), ["rec_p_map"]);
  assert.deepEqual(keys(mk((r) => { r.steps[1].prompt = "{input}"; r.steps[1].map = false; })), []);
  assert.deepEqual(keys(mk((r) => { r.steps[1].prompt = "{previous}" + "x".repeat(4000); })), ["rec_p_len"]);
  assert.deepEqual(keys(mk((r) => { r.steps[2].name = "../a.txt"; })), ["rec_p_file"]);
  assert.deepEqual(keys(mk((r) => { r.steps.splice(1, 0, { kind: "translate", language: "" }); })), ["rec_p_language"]);
  const p = X.validate(mk((r) => { r.steps[1].prompt = ""; r.steps[2].name = "x.exe"; }));
  assert.deepEqual(p.map((x) => [x.key, x.vars.n]), [["rec_p_prompt", 2], ["rec_p_file", 3]], "the step number is the position shown on the screen");
}
function announceScenario(X) {
  const step = (status, piece = 0, pieces = 0) => ({ kind: "ask", status, piece, pieces, result_chars: 0 });
  const run = (o) => Object.assign({ run: 1, recipe: "a", status: "running", current: 0, steps: [{ kind: "input", status: "running" }, step("pending"), { kind: "save", status: "pending" }], error: null, saved: null }, o);
  assert.equal(X.announceFor(null, null), null);
  assert.equal(X.announceFor(null, run({})).key, "rec_a_start");
  // the same step, the part counter moves: silence
  const a = run({ current: 1, steps: [{ kind: "input", status: "done" }, step("running", 0, 5), { kind: "save", status: "pending" }] });
  const b = run({ current: 1, steps: [{ kind: "input", status: "done" }, step("running", 3, 5), { kind: "save", status: "pending" }] });
  assert.equal(X.announceFor(a, b), null, "parts of a long step are never announced");
  assert.equal(X.announceFor(b, b), null);
  // a new step
  const n = X.announceFor(run({}), a);
  assert.equal(n.key, "rec_a_step");
  assert.deepEqual([n.vars.n, n.vars.total, n.vars.kind], [2, 3, "ask"]);
  assert.equal(X.announceFor(a, run({ status: "done", current: 2 })).key, "rec_a_done");
  assert.equal(X.announceFor(a, run({ status: "failed", current: 1 })).key, "rec_a_failed");
  assert.equal(X.announceFor(a, run({ status: "cancelled", current: 1 })).key, "rec_a_cancelled");
  // already final and polled again: silence
  const f = run({ status: "failed", current: 1 });
  assert.equal(X.announceFor(f, JSON.parse(JSON.stringify(f))), null);
  // a resumed run (same id, failed -> running) says which step it is on
  assert.equal(X.announceFor(f, run({ current: 1 })).key, "rec_a_step");
  // a brand new run after a finished one starts again
  assert.equal(X.announceFor(run({ status: "done", current: 2 }), run({ run: 2 })).key, "rec_a_start");
  // the signature changes with every visible change and only then
  assert.notEqual(X.viewSig(a), X.viewSig(b));
  assert.equal(X.viewSig(b), X.viewSig(JSON.parse(JSON.stringify(b))));
}
function runGateScenario(X) {
  const r = X.blankRecipe("a", "A");
  const st = (o) => Object.assign({ input: { mode: "text", text: "hi", file: "" }, outDir: "/out", engineReady: true, running: false }, o);
  assert.equal(X.whyNotRun(r, st({})), "");
  assert.equal(X.whyNotRun(r, st({ input: { mode: "text", text: "  ", file: "" } })), "rec_why_input");
  assert.equal(X.whyNotRun(r, st({ outDir: "" })), "rec_why_folder");
  assert.equal(X.whyNotRun(r, st({ engineReady: false })), "rec_why_engine");
  assert.equal(X.whyNotRun(r, st({ running: true })), "rec_why_busy");
  r.steps[0].source = "file";
  assert.equal(X.whyNotRun(r, st({})), "rec_why_input", "a document-only recipe does not take typed text");
  assert.equal(X.whyNotRun(r, st({ input: { mode: "file", text: "", file: "/a.pdf" } })), "");
  r.steps = r.steps.filter((s) => s.kind !== "save");
  assert.equal(X.whyNotRun(r, st({ outDir: "", input: { mode: "file", text: "", file: "/a.pdf" } })), "", "no folder is needed without a save step");
}

test("ids from titles", () => slugScenario(L));
test("steps move, are added and removed under the rules", () => moveScenario(L));
test("file names follow the rule of the server", () => fileScenario(L));
test("a draft is validated with the step number of the screen", () => validateScenario(L));
test("progress is announced once per step change, never per part", () => announceScenario(L));
test("the Start button says why it is off", () => runGateScenario(L));

test("copy of a recipe: a new id, the word copy, never the ready-made flag", () => {
  const taken = ["summarize-document"];
  const c = L.copyOf(Object.assign({}, BUILTIN[0], { builtin: true }), taken, "(copy)");
  assert.equal(c.title, "Summarize a document (copy)");
  assert.equal(c.id, "summarize-a-document-copy");
  assert.ok(!("builtin" in c));
  assert.deepEqual(L.validate(c), []);
  c.steps[1].prompt = "changed";
  assert.notEqual(BUILTIN[0].steps[1].prompt, "changed", "a copy does not share the steps");
});

test("the ready-made recipes pass the same validation as the editor", () => {
  assert.ok(BUILTIN.length >= 4 && new Set(BUILTIN.map((r) => r.id)).size === BUILTIN.length, "at least the first four, with different ids");
  for (const r of BUILTIN) {
    assert.deepEqual(L.validate(r), [], r.id);
    assert.ok(r.steps.every((s) => ["input", "ask", "translate", "save", "describe", "speak", "transcribe", "join", "image"].includes(s.kind)), r.id);
    assert.equal(r.steps[0].kind, "input");
  }
});

// ------------------------------------------------------------------------------------------------ planted bugs: each must break a scenario
const PLANTS = [
  ["slug is not made unique", `while (used.has(id) || RESERVED_IDS.includes(id)) id = base + "-" + n++;`, `while (RESERVED_IDS.includes(id)) id = base + "-" + n++;`, slugScenario],
  ["a step can move above the input", `if (i <= 0 || j <= 0 || i >= steps.length || j >= steps.length) return steps;`, `if (i <= 0 || j < 0 || i >= steps.length || j >= steps.length) return steps;`, moveScenario],
  ["the input step can be removed", `if (i <= 0 || i >= steps.length) return steps;`, `if (i < 0 || i >= steps.length) return steps;`, moveScenario],
  ["a second input step can be added", `if (!KINDS.includes(kind) || !canAdd(steps, max)) return steps;`, `if (!canAdd(steps, max)) return steps;`, moveScenario],
  ["a file name with two dots is accepted", ` || s.includes("..")) return false;`, `) return false;`, fileScenario],
  ["a device name is accepted", `if (DEVICE_NAMES.includes(dev)) return false;`, ``, fileScenario],
  ["the prompt may skip the text", `else if (!prev && !inp) out.push`, `else if (false) out.push`, validateScenario],
  ["a split step may use the input", `else if (s.map && (!prev || inp))`, `else if (s.map && !prev)`, validateScenario],
  ["every part is announced", `if (prev.current !== next.current || prev.status !== "running") return`, `if (prev.current !== next.current || prev.status !== "running" || viewSig(prev) !== viewSig(next)) return`, announceScenario],
  ["a finished run is announced again on every poll", `if (!fresh && prev.status === next.status && prev.current === next.current) return null;`, ``, announceScenario],
  ["Start ignores the missing folder", `if (recipe.steps.some((s) => s.kind === "save") && !st.outDir) return "rec_why_folder";`, ``, runGateScenario],
];
for (const [name, from, to, scenario] of PLANTS) {
  test("planted bug is caught: " + name, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = load(SRC.replace(from, to));
    assert.throws(() => scenario(X), undefined, "the scenario must fail on the mutated copy");
  });
}

// ------------------------------------------------------------------------------------------------ texts and wiring
function englishKeys() {
  return require("./lib-i18n-en").english(); // the English texts of the app itself (web/i18n*.js)
}

test("every text the screen asks for has an English text, and the placeholders match", () => {
  const keys = englishKeys();
  assert.ok(Object.keys(keys).length > 100, "the keys file was found");
  const used = new Set();
  for (const m of SRC.matchAll(/\bT\("([a-z0-9_]+)"\s*[,)]/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/\bkey: "([a-z0-9_]+)"/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/return "(rec_[a-z0-9_]+)";/g)) used.add(m[1]);
  for (const k of L.KINDS.concat(["input"])) { used.add("rec_s_" + k); used.add("rec_d_" + k); }
  for (const k of L.KINDS) used.add("rec_add_" + k);
  for (const k of L.SOURCES) used.add("rec_src_" + k);
  for (const k of ["pending", "running", "done", "failed"]) used.add("rec_st_" + k);
  for (const r of BUILTIN) { used.add(L.builtinKey(r.id, "t")); used.add(L.builtinKey(r.id, "d")); }
  for (const k of used) assert.ok(typeof keys[k] === "string" && keys[k].length > 0, "missing English text: " + k);
  // the ready-made recipes show the English of builtin.json when a translation is missing: the key text must equal it
  for (const r of BUILTIN) { assert.equal(keys[L.builtinKey(r.id, "t")], r.title); assert.equal(keys[L.builtinKey(r.id, "d")], r.description); }
  // {placeholders} used in the code for a key are in its text
  for (const m of SRC.matchAll(/T\("([a-z0-9_]+)", \{ ([^}]*) \}\)/g)) {
    const names = m[2].split(",").map((x) => x.trim().split(":")[0].trim()).filter(Boolean);
    for (const n of names) assert.ok(keys[m[1]].includes("{" + n + "}"), `${m[1]} lacks {${n}} (the code passes it)`);
  }
});

test("every error code of the Rust side has an English text with the right markers", () => {
  const keys = englishKeys();
  const dir = path.join(ROOT, "src", "recipes");
  let n = 0;
  for (const f of fs.readdirSync(dir).filter((x) => x.endsWith(".rs") && !x.endsWith("tests.rs"))) {
    const text = LF(fs.readFileSync(path.join(dir, f), "utf8"));
    for (const m of text.matchAll(/coded\(\s*"(err_[a-z0-9_]+)",\s*&\[([^\]]*)\]/g)) {
      n++;
      assert.ok(keys[m[1]] || m[1] === "err_engine_not_ready", "no English text for " + m[1] + " (" + f + ")");
      if (keys[m[1]]) {
        const argc = m[2].trim() ? m[2].split(",").filter((x) => x.trim()).length : 0;
        const markers = (keys[m[1]].match(/\{\d\}/g) || []).length;
        assert.ok(markers <= Math.max(argc, 0) || argc >= markers, m[1] + ": more markers than arguments");
      }
    }
  }
  assert.ok(n > 20, "the codes were found (" + n + ")");
});

test("the limits of the page match the Rust constants", () => {
  const rs = (name) => Number((MODRS.match(new RegExp("pub const " + name + ": [a-z0-9]+ = ([0-9_]+)")) || [])[1].replace(/_/g, ""));
  assert.equal(L.DEFAULT_LIMITS.max_steps, rs("MAX_STEPS"));
  assert.equal(L.DEFAULT_LIMITS.max_prompt, rs("MAX_PROMPT_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.max_title, rs("MAX_TITLE_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.max_desc, rs("MAX_DESC_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.max_filename, rs("MAX_FILENAME_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.max_recipes, rs("MAX_RECIPES"));
  const ext = MODRS.match(/SAVE_EXTENSIONS: \[&str; \d\] = \[([^\]]*)\]/)[1].match(/"([a-z]+)"/g).map((x) => x.replace(/"/g, ""));
  assert.deepEqual(L.DEFAULT_LIMITS.extensions, ext);
});

test("wiring: the menu button, the screen, the script, the route and the language hook", () => {
  assert.ok(INDEX.includes('<button id="t-rec" class="btn sec sm navicon" type="button" data-i18n-aria="rec_tab"'), "an icon button with a tooltip");
  assert.ok(INDEX.indexOf('id="t-cmp"') < INDEX.indexOf('id="t-rec"') && INDEX.indexOf('id="t-rec"') < INDEX.indexOf('id="t-lora"'), "after Compare, before Customize");
  assert.ok(INDEX.includes('<section id="s-rec"') && INDEX.includes('<div id="rec-screen"></div>'));
  assert.ok(INDEX.includes('<script src="/recipes-steps.js"></script>\n<script src="/recipes.js"></script>'), "the table of steps is loaded first");
  assert.equal((INDEX.match(/\["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3);
  assert.ok(INDEX.includes('if (typeof recRelang === "function") recRelang();'));
  const server = LF(fs.readFileSync(path.join(ROOT, "src", "server.rs"), "utf8"));
  assert.ok(server.includes('.route("/recipes.js", get(|| async { js(web!("recipes.js")) }))'));
  assert.ok(server.includes(".merge(crate::recipes::api::routes())"));
  const lan = LF(fs.readFileSync(path.join(ROOT, "src", "lan.rs"), "utf8"));
  assert.ok(lan.includes('("/api/recipes", OWNER)'), "the gate treats the recipe routes as owner-only (a row of the allow-list table)");
});

test("accessibility rules of the project in the page source", () => {
  assert.ok(!/<div[^>]*onclick/.test(SRC) && !SRC.includes('h("div", { class: "btn'), "controls are buttons");
  assert.ok(!SRC.includes("innerHTML"), "no innerHTML");
  assert.ok(SRC.includes("announce("), "state goes through announce()");
  assert.ok(!/setInterval\(/.test(SRC), "no timer that repaints on its own: the poll only runs while a run is going");
  // every button has a type
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  // the phone rules sit inside a media query
  const css = SRC.slice(SRC.indexOf("injectCss"), SRC.indexOf("// ----", SRC.indexOf("injectCss")));
  assert.ok(/@media \(max-width:600px\)/.test(css));
});

// ------------------------------------------------------------------------------------------------ layout facts found with the owner's eyes (2026-12-17)
// index.html has `section { display:none } section.on { display:block }` to switch the screens: a <section> inside the recipes page is hidden for ever
// (the whole list of recipes vanished). Only divs may be used inside the page.
test("the recipes page never creates a <section> (the screens CSS hides every section that is not .on)", () => {
  assert.ok(/section \{ display:none; \}/.test(INDEX), "the CSS rule this test protects is still in index.html");
  assert.ok(!/h\("section"/.test(SRC), "no h(\"section\") in recipes.js");
  assert.ok(!/createElement\("section"\)/.test(SRC), "no createElement(section) in recipes.js");
});

test("leaving the editor with changes asks first, through a modal", () => {
  assert.ok(/JSON\.stringify\(S\.draft\) !== S\.snap/.test(SRC), "Back compares the draft with the snapshot taken when the editor opened");
  assert.ok(/function confirmLeave\(\)/.test(SRC) && /showModal\(\)/.test(SRC), "a <dialog> with showModal");
  assert.ok(/S\.snap = JSON\.stringify\(S\.draft\)/.test(SRC), "the snapshot is taken when the editor opens");
});

test("without a loaded model the list shows the notice and blocks every way forward", () => {
  assert.ok(/rec_model_none/.test(SRC) && /rec_model_btn/.test(SRC) && /rec_model_note/.test(SRC));
  assert.ok(/aria-disabled", ok \? "false" : "true"/.test(SRC), "the buttons are aria-disabled when there is no model");
});

// owner's request (2026-12-17): the cards of a run take a colour from their state (green done, yellow working, red failed)
test("the cards of a run carry their state as a class, with a colour for done, running and failed in both themes", () => {
  assert.ok(/class: "rec-card rec-st-" \+ st\.status/.test(SRC), "the step card gets rec-st-<status>");
  for (const k of ["done", "running", "failed"]) assert.ok(new RegExp("#rec-screen \\.rec-card\\.rec-st-" + k + " \\{").test(SRC), "light colour for " + k);
  for (const k of ["done", "failed"]) assert.ok(new RegExp('data-theme="dark"\\] #rec-screen \\.rec-card\\.rec-st-' + k + " \\{").test(SRC), "dark colour for " + k);
});

// owner's request (2026-12-17): a step that saved a file shows the clean path and a button that shows the file in its folder (no download)
test("the save step has a Show in folder button that asks the server, which names the path itself", () => {
  assert.ok(/id: "rec-show-" \+ i/.test(SRC) && /rec_show_folder/.test(SRC), "a button on the save step once it is done");
  assert.ok(/post\("\/recipes\/run\/reveal", \{\}\)/.test(SRC), "the request carries no path");
  assert.ok(/fn run_reveal/.test(fs.readFileSync(path.join(ROOT, "src", "recipes", "api.rs"), "utf8")), "the route exists");
  const mod = fs.readFileSync(path.join(ROOT, "src", "recipes", "mod.rs"), "utf8");
  assert.ok(/strip_prefix\(r"\\\\\?\\"\)/.test(mod), "the extended-length prefix is dropped from the shown path");
});

// owner's request (2026-12-17): "Model in use: <name>" is on its own line after the sentence, highlighted, with the name in bold
test("the model in use is on its own highlighted line, apart from the explanation", () => {
  assert.ok(/h\("p", \{ class: "hint", id: "rec-model-note" \}, T\("rec_model_note"\)\), S\.modelName \? useLine\(\) : null/.test(SRC), "two separate paragraphs");
  assert.ok(/h\("strong", \{ class: "rec-model-name" \}, S\.modelName\)/.test(SRC), "the name in bold");
  assert.ok(/#rec-screen \.rec-model-use \{[^}]*background:var\(--user\)/.test(SRC), "highlighted");
});
