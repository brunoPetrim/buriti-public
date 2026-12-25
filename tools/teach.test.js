// Tests of the pure logic of the guided flow "Teach a small model" (web/teach.js) and of its wiring: no browser, no server. The scenarios are plain
// functions that take the logic object, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (the licence
// confirmation not required, a hopeless memory verdict allowed to train, the before and after columns swapped...). Each planted bug must make its
// scenario fail. Also checks that every text the screen asks for exists in English (the app's own table, or this round's NEW-I18N-KEYS.json before the
// lead merged it), that no text claims a general improvement, that the error codes of the Rust side have texts, that the defaults match src/distill/
// and that the routes the page calls exist.
// Run: node --test tools/teach.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const readIf = (...p) => { const f = path.join(ROOT, ...p); return fs.existsSync(f) ? LF(fs.readFileSync(f, "utf8")) : ""; };
const SRC = readIf("web", "teach.js");
const INDEX = readIf("web", "index.html");
const SERVER = readIf("src", "server.rs");
const MODRS = readIf("src", "distill", "mod.rs");
const FILTERRS = readIf("src", "distill", "filter.rs");
const APIRS = readIf("src", "distill", "api.rs");
const TEACHRS = readIf("src", "distill", "teach_api.rs");
const HELDRS = readIf("src", "distill", "heldout.rs");
const LORATEACH = readIf("src", "native", "lora_teach.rs");
const LORAAPI = readIf("src", "lora_train_api.rs");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function clampScenario(X) {
  assert.equal(X.clampInt("", 1, 5000, 1000), 1000, "an empty field gives the default");
  assert.equal(X.clampInt("0", 1, 5000, 1000), 1);
  assert.equal(X.clampInt("99999", 1, 5000, 1000), 5000, "never above the limit");
  assert.equal(X.clampInt("12.7", 1, 5000, 1000), 12);
  assert.equal(X.clampInt("abc", 1, 5000, 1000), 1000);
}

const MK = { busy: false, teacher: "a.gguf", student: "b.gguf", taskFile: "/x/tasks.tsv", outDir: "/o", ack: true, minChars: "", maxChars: "" };
function gateMakeScenario(X) {
  assert.equal(X.whyNotMake(MK), "");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { busy: true })), "tch_why_busy");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { teacher: "" })), "tch_why_teacher");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { student: "" })), "tch_why_student");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { taskFile: "" })), "tch_why_taskfile");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { outDir: "" })), "tch_why_folder");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { ack: false })), "tch_why_ack", "the licence is confirmed by the person, never assumed");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { minChars: "10", maxChars: "5" })), "tch_why_bounds");
  assert.equal(X.whyNotMake(Object.assign({}, MK, { minChars: "5" })), "", "a shortest answer inside the default longest one is fine");
  const R = { busy: false, student: "b.gguf", dataFile: "/d.jsonl" };
  assert.equal(X.whyNotRender(R), "");
  assert.equal(X.whyNotRender(Object.assign({}, R, { dataFile: "" })), "tch_why_data");
  assert.equal(X.whyNotRender(Object.assign({}, R, { student: "" })), "tch_why_student");
  assert.equal(X.whyNotRender(Object.assign({}, R, { busy: true })), "tch_why_busy");
  assert.equal(X.whyNotEstimate(Object.assign({}, R, { dataFile: "" })), "tch_why_data");
}

const TR = { busy: false, student: "b.gguf", dataFile: "/d.jsonl", estLevel: "ok", name: "taught" };
function gateTrainScenario(X) {
  assert.equal(X.whyNotTrain(TR), "");
  assert.equal(X.whyNotTrain(Object.assign({}, TR, { estLevel: "slow" })), "", "slow is allowed: the person was told how long it takes");
  assert.equal(X.whyNotTrain(Object.assign({}, TR, { estLevel: "hopeless" })), "tch_why_level", "a student that does not fit never starts");
  assert.equal(X.whyNotTrain(Object.assign({}, TR, { estLevel: "no" })), "tch_why_level");
  assert.equal(X.whyNotTrain(Object.assign({}, TR, { estLevel: "" })), "tch_why_estimate", "the memory check comes first");
  assert.equal(X.whyNotTrain(Object.assign({}, TR, { name: "  " })), "tch_why_name");
  assert.equal(X.whyNotTrain(Object.assign({}, TR, { dataFile: "" })), "tch_why_data");
  assert.equal(X.canTrain("ok"), true);
  assert.equal(X.canTrain("hopeless"), false);
}

const CMP = { busy: false, student: "b.gguf", heldFile: "/h.tsv", adapterId: "ad1" };
function gateCompareScenario(X) {
  assert.equal(X.whyNotCompare(CMP), "");
  assert.equal(X.whyNotCompare(Object.assign({}, CMP, { adapterId: "" })), "tch_why_adapter", "before and after needs the trained adapter");
  assert.equal(X.whyNotCompare(Object.assign({}, CMP, { heldFile: "" })), "tch_why_held");
  assert.equal(X.whyNotCompare(Object.assign({}, CMP, { busy: true })), "tch_why_busy");
}

function bodyScenario(X) {
  const b = X.makeBody({ teacher: "t.gguf", taskFile: "/x.tsv", outDir: "/o", name: " n ", maxPrompts: "99999", maxTokens: "5", ack: false, requireThink: true, keepThink: false, checkExpected: true, minChars: "", maxChars: "", seed: "" });
  assert.deepEqual(b, {
    model: "t.gguf", source: "tasks", file: "/x.tsv", out_dir: "/o", name: "n", max_prompts: 5000, max_tokens: 16, temperature: 0.5, licence_ack: false,
    filter: { min_chars: 1, max_chars: 8000, require_think: true, keep_think: false, check_expected: true }, seed: 1,
  });
  assert.deepEqual(X.filterBody({ minChars: "3", maxChars: "99999999", requireThink: false, keepThink: true, checkExpected: false }), { min_chars: 3, max_chars: 60000, require_think: false, keep_think: true, check_expected: false });
  assert.equal(X.makeBody({ seed: "42" }).seed, 42);
}

function dropScenario(X) {
  assert.deepEqual(X.dropLines({ drops: { no_think: 2, wrong_answer: 1, too_short: 0, too_long: 3 } }), [
    { key: "tch_drop_no_think", vars: { n: 2 } }, { key: "tch_drop_wrong", vars: { n: 1 } }, { key: "tch_drop_long", vars: { n: 3 } },
  ]);
  assert.deepEqual(X.dropLines({ drops: { too_short: 4 } }), [{ key: "tch_drop_short", vars: { n: 4 } }]);
  assert.deepEqual(X.dropLines(null), []);
  assert.deepEqual(X.dropLines({ drops: {} }), []);
}

function thinkScenario(X) {
  assert.equal(X.thinkKey("trained"), "tch_think_trained");
  assert.equal(X.thinkKey("shown_not_trained"), "tch_think_shown");
  assert.equal(X.thinkKey("hidden"), "tch_think_hidden", "a template that drops the reasoning is said so");
  assert.equal(X.thinkKey("none"), "");
  assert.equal(X.thinkKey(undefined), "");
}

function resultScenario(X) {
  const run = { status: "done", has_after: true, table: { prompts: 4, correct_before: 1, correct_after: 3 } };
  assert.deepEqual(X.resultLine(run), { key: "tch_result", vars: { n: 4, before: 1, after: 3 } });
  assert.deepEqual(X.resultLine(Object.assign({}, run, { has_after: false })), { key: "tch_result_before", vars: { n: 4, before: 1 } });
  assert.equal(X.resultLine(Object.assign({}, run, { status: "running" })), null, "no sentence before the run is done");
  assert.equal(X.resultLine(null), null);
}

function verdictScenario(X) {
  const t = (k) => ({ cust_level_ok: "OK", cust_level_no: "No", cust_verdict_ok: "Takes {time}, uses {mem}, {free} free.", cust_verdict_no: "Does not fit." }[k] || k);
  const v = X.verdictView({ verdict: { level: "ok", vars: {} }, seconds: 100, mem_mb: 2048, free_mb: 512 }, t);
  assert.deepEqual(v, { level: "ok", word: "OK", text: "Takes 2 min, uses 2.0 GB, 512 MB free.", fits: true });
  const w = X.verdictView({ verdict: { level: "weird" }, seconds: 1, mem_mb: 1, free_mb: 1 }, t);
  assert.equal(w.level, "no", "an unknown level is the cautious one");
  assert.equal(w.fits, false);
  assert.equal(X.verdictView(null, t), null);
}

function announceScenario(X) {
  assert.deepEqual(X.announceRun(null, { run: 1, status: "running" }), { key: "dst_ann_started", vars: {} });
  assert.equal(X.announceRun({ run: 1, status: "running" }, { run: 1, status: "running", written: 3 }), null, "a poll that moved nothing never speaks");
  assert.equal(X.announceRun({ run: 1, status: "done" }, { run: 1, status: "done", written: 3 }), null, "a finished job is not announced again");
  assert.deepEqual(X.announceRun({ run: 1, status: "running" }, { run: 1, status: "done", written: 7 }), { key: "dst_ann_done", vars: { n: 7 } });
  assert.deepEqual(X.announceRun({ run: 1, status: "running" }, { run: 1, status: "failed" }), { key: "dst_ann_failed", vars: {} });
  assert.deepEqual(X.announceRun({ run: 1, status: "running" }, { run: 1, status: "cancelled" }), { key: "dst_ann_cancelled", vars: {} });
  assert.equal(X.announceRun({ run: 1, status: "done" }, { run: 2, status: "done" }), null, "an old finished job found after a reload is not announced");
  assert.deepEqual(X.announceTrain({ state: "running" }, { state: "done" }), { key: "tch_ann_trained", vars: {} });
  assert.deepEqual(X.announceTrain({ state: "running" }, { state: "failed" }), { key: "tch_ann_train_failed", vars: {} });
  assert.equal(X.announceTrain({ state: "running" }, { state: "running", step: 4 }), null);
  assert.equal(X.announceTrain(null, { state: "done" }), null);
  assert.deepEqual(X.announceHeld({ run: 1, status: "running" }, { run: 1, status: "done" }), { key: "tch_ann_held_done", vars: {} });
  assert.deepEqual(X.announceHeld({ run: 1, status: "running" }, { run: 1, status: "cancelled" }), { key: "tch_ann_held_cancelled", vars: {} });
  assert.equal(X.announceHeld({ run: 1, status: "done" }, { run: 1, status: "done" }), null);
}

function sigScenario(X) {
  const r = (o) => Object.assign({ run: 1, status: "running", handled: 0, written: 0, skipped_empty: 0, cut: 0, drops: {}, error: null, restore: "pending" }, o);
  assert.equal(X.runSig(null), "");
  assert.equal(X.runSig(r({ handled: 3 })), X.runSig(r({ handled: 3 })));
  assert.notEqual(X.runSig(r({ handled: 3 })), X.runSig(r({ handled: 4 })), "a new count repaints");
  assert.notEqual(X.runSig(r({})), X.runSig(r({ drops: { wrong_answer: 1 } })), "a new drop repaints");
  const hh = (o) => Object.assign({ run: 1, status: "running", phase: "before", handled: 0, steps_total: 8, table: { correct_before: 0, correct_after: 0 } }, o);
  assert.notEqual(X.heldSig(hh({})), X.heldSig(hh({ phase: "after" })));
  assert.notEqual(X.heldSig(hh({})), X.heldSig(hh({ table: { correct_before: 1, correct_after: 0 } })));
  assert.equal(X.progressPct(1, 3), 33);
  assert.equal(X.progressPct(9, 3), 100);
  assert.equal(X.progressPct(0, 0), 0);
}

const SCENARIOS = { clampScenario, gateMakeScenario, gateTrainScenario, gateCompareScenario, bodyScenario, dropScenario, thinkScenario, resultScenario, verdictScenario, announceScenario, sigScenario };
for (const [name, fn] of Object.entries(SCENARIOS)) test("logic: " + name, () => fn(L));

// ------------------------------------------------------------------------------------------------ planted bugs: every one must be caught
const PLANTS = [
  ["a memory verdict of hopeless is allowed to train", 'level === "ok" || level === "slow"', 'level === "ok" || level === "slow" || level === "hopeless"', "gateTrainScenario"],
  ["the licence confirmation is not required", 'if (!st.ack) return "tch_why_ack";', "", "gateMakeScenario"],
  ["the bounds are not checked", 'if (f.min_chars > f.max_chars) return "tch_why_bounds";', "", "gateMakeScenario"],
  ["the comparison does not need the trained adapter", 'if (!st.adapterId) return "tch_why_adapter";', "", "gateCompareScenario"],
  ["the memory check is skipped", 'if (!st.estLevel) return "tch_why_estimate";', "", "gateTrainScenario"],
  ["the sentence swaps before and after", "before: t.correct_before, after: t.correct_after", "before: t.correct_after, after: t.correct_before", "resultScenario"],
  ["a sentence before the run is done", 'if (!run || run.status !== "done" || !run.table) return null;', "if (!run || !run.table) return null;", "resultScenario"],
  ["a number is not kept inside its limits", "return Math.min(hi, Math.max(lo, n));", "return n;", "clampScenario"],
  ["the wrong answers are not listed", 'if (num(d.wrong_answer) > 0) out.push({ key: "tch_drop_wrong", vars: { n: d.wrong_answer } });', "", "dropScenario"],
  ["a hidden think block is reported as trained", 'hidden: "tch_think_hidden"', 'hidden: "tch_think_trained"', "thinkScenario"],
  ["a finished job is announced again", "if (prev.status === next.status) return null;\n    if (next.status === \"done\") return { key: \"dst_ann_done\"", "if (next.status === \"done\") return { key: \"dst_ann_done\"", "announceScenario"],
  ["the licence confirmation is sent as true", "licence_ack: !!o.ack,", "licence_ack: true,", "bodyScenario"],
  ["the expected-answer rule is not sent", "check_expected: !!o.checkExpected", "check_expected: false", "bodyScenario"],
  ["an unknown memory level is taken as fine", '? v.level : "no";', '? v.level : "ok";', "verdictScenario"],
  ["a new drop does not repaint", "d.too_short, d.too_long, d.no_think, d.wrong_answer, ", "d.too_short, d.too_long, d.no_think, ", "sigScenario"],
];
for (const [what, from, to, scenario] of PLANTS) {
  test("planted: " + what, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = load(SRC.replace(from, to));
    assert.throws(() => SCENARIOS[scenario](X));
  });
}

// ------------------------------------------------------------------------------------------------ texts, codes, defaults, routes
function englishTable() {
  const o = {};
  try { Object.assign(o, require("./lib-i18n-en").english()); } catch (e) { /* the web tables are not in this folder */ }
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  if (fs.existsSync(p)) Object.assign(o, JSON.parse(fs.readFileSync(p, "utf8")));
  return o;
}
const appTable = () => { try { return Object.keys(require("./lib-i18n-en").english()).length > 100; } catch (e) { return false; } };

test("every text the screen asks for exists in English, with the placeholders it passes", () => {
  const en = englishTable();
  const used = new Set();
  for (const m of SRC.matchAll(/"((?:tch|dst|cust)_[a-z0-9_]*[a-z0-9])"/g)) used.add(m[1]);
  for (const k of ["dst_st_running", "dst_st_paused", "dst_st_paused_memory", "dst_st_restoring", "dst_st_done", "dst_st_failed", "dst_st_cancelled", "tch_held_st_done", "tch_held_st_failed", "tch_held_st_cancelled", "tch_held_st_restoring", "tch_train_done", "tch_train_failed", "tch_train_cancelled", "tch_train_idle", "cust_level_ok", "cust_level_slow", "cust_level_hopeless", "cust_level_no", "cust_verdict_ok", "cust_verdict_slow", "cust_verdict_hopeless", "cust_verdict_no"]) used.add(k);
  assert.ok(used.size > 60, "the screen has its texts: " + used.size);
  const own = [...used].filter((k) => k.startsWith("tch_"));
  const check = appTable() ? [...used] : own;
  const missing = check.filter((k) => !en[k]);
  assert.deepEqual(missing, [], "texts missing in English: " + missing.join(", "));
  for (const m of SRC.matchAll(/T\("((?:tch|dst)_[a-z0-9_]+)",\s*\{([^}]*)\}\)/g)) {
    const text = en[m[1]];
    if (!text) continue;
    for (const ph of text.matchAll(/\{(\w+)\}/g)) assert.ok(new RegExp("\\b" + ph[1] + "\\b").test(m[2]), m[1] + " needs {" + ph[1] + "} but the call passes: " + m[2]);
  }
  // the keys the logic returns are passed through T(key, vars): their placeholders are the vars of the logic
  const varsOf = { tch_drop_no_think: ["n"], tch_drop_wrong: ["n"], tch_drop_short: ["n"], tch_drop_long: ["n"], tch_result: ["n", "before", "after"], tch_result_before: ["n", "before"] };
  for (const [k, vars] of Object.entries(varsOf)) for (const ph of (en[k] || "").matchAll(/\{(\w+)\}/g)) assert.ok(vars.includes(ph[1]), k + " placeholder " + ph[1]);
});

test("no text of the screen claims a general improvement", () => {
  const en = englishTable();
  for (const k of ["tch_result", "tch_result_before", "tch_noise", "tch_held_hint", "tch_intro"]) {
    if (!en[k]) continue;
    assert.ok(!/\b(better|improv\w*|smarter|more accurate|more capable)\b/i.test(en[k]) || /\b(not|never|nothing|no)\b/i.test(en[k]), k + " must not claim a general improvement: " + en[k]);
  }
  for (const k of ["tch_result", "tch_result_before"]) if (en[k]) assert.ok(!/better|improv/i.test(en[k]), k + " counts answers on these questions and nothing more");
  if (en.tch_scope) assert.ok(/not/i.test(en.tch_scope) && /(other|else|general)/i.test(en.tch_scope), "the scope note says what the table does not show");
  if (en.tch_result) assert.ok(/these|held-back|held back/i.test(en.tch_result), "the result sentence names the questions it is about");
  if (en.tch_keep_note) assert.ok(/licen[cs]e/i.test(en.tch_keep_note), "the teacher's limit stays in front of the person");
  if (en.tch_think_hidden) assert.ok(/answer/i.test(en.tch_think_hidden), "a template that drops the reasoning says the model learns the answer only");
});

test("the error codes of the Rust side have texts", () => {
  const en = englishTable();
  const codes = new Map();
  for (const f of [TEACHRS, FILTERRS, HELDRS, LORATEACH]) for (const m of f.matchAll(/coded\("(err_teach_[a-z_]+)", &\[([^\]]*)\]/g)) codes.set(m[1], m[2].trim() ? m[2].split(",").length : 0);
  assert.ok(codes.size >= 5, "the Rust side has its codes: " + [...codes.keys()].join(", "));
  for (const [c, n] of codes) {
    assert.ok(en[c], "no English text for " + c);
    if (n > 0) assert.ok(en[c].includes("{0}"), c + " carries an argument and its text must show it as {0}");
  }
});

test("the defaults of the screen match the Rust constants", () => {
  const num = (src, name) => { const m = src.match(new RegExp("pub const " + name + ": [a-z0-9]+ = ([0-9_]+);")); assert.ok(m, name); return Number(m[1].replace(/_/g, "")); };
  assert.equal(L.DEFAULTS.min_chars, num(FILTERRS, "DEFAULT_MIN_CHARS"));
  assert.equal(L.DEFAULTS.max_chars, num(FILTERRS, "DEFAULT_MAX_CHARS"));
  assert.equal(L.DEFAULTS.max_chars_limit, num(FILTERRS, "MAX_CHARS_LIMIT"));
  assert.equal(L.DEFAULTS.max_prompts, num(MODRS, "DEFAULT_PROMPTS"));
  assert.equal(L.DEFAULTS.max_prompts_limit, num(MODRS, "MAX_PROMPTS"));
  assert.equal(L.DEFAULTS.max_tokens, num(MODRS, "DEFAULT_MAX_TOKENS"));
  assert.equal(L.DEFAULTS.max_tokens_limit, num(MODRS, "MAX_TOKENS_LIMIT"));
});

test("the routes the page calls exist in Rust, under the owner-only prefix", () => {
  const called = new Set();
  for (const m of SRC.matchAll(/"(\/(?:compare\/distill|lora)\/[a-z/]+)"/g)) called.add(m[1]);
  assert.ok(called.size >= 10, "the page calls its routes: " + [...called].join(", "));
  for (const r of called) {
    if (r.startsWith("/compare/distill/")) assert.ok(APIRS.includes('"' + r + '"') || TEACHRS.includes('"' + r + '"'), "route " + r);
    else assert.ok(LORAAPI.includes('"' + r + '"'), "route " + r);
  }
  assert.ok(/\/compare\/distill\/start/.test(SRC) && /source: "tasks"/.test(SRC), "the data step is the existing one, with the task-file source");
  assert.equal((TEACHRS.match(/owner_only\(&headers\)\?;/g) || []).length, 6, "all six handlers check the owner");
  assert.ok(/\.merge\(super::teach_api::routes\(\)\)/.test(APIRS), "the routes are merged under the data step's router");
  assert.ok(/super::teach_api::heldout_running\(\)/.test(APIRS), "the other jobs refuse to start while a held-out comparison runs");
});

test("the training is the existing one: the page never re-implements it", () => {
  assert.ok(/\/lora\/train\/start/.test(SRC) && /\/lora\/estimate/.test(SRC) && /\/lora\/train\/status/.test(SRC), "estimate, start and status of the Customize screen");
  assert.ok(!/\/lora\/(adapters\/use|train\/resume)/.test(SRC), "it does not change the adapter in use behind the person's back");
  assert.ok(/set_active/.test(TEACHRS) && /pub\(crate\) async fn set_active/.test(LORAAPI), "the held-out job switches the adapter through the Customize screen's own function");
});

test("page rules: real buttons, no HTML strings, no <section>, labelled fields, a real table", () => {
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(SRC), "no HTML strings");
  assert.ok(!/<section/.test(SRC.replace(/\/\/.*$/gm, "")), "a group is a div role=group (the page CSS hides every <section> that is not the screen shown)");
  assert.ok(/for: "dst-ack"|for: "tch-ack"/.test(SRC), "the confirmation has a label");
  assert.ok(/fieldset/.test(SRC) && /legend/.test(SRC), "the filter rules are a fieldset");
  assert.ok(/announce\(/.test(SRC), "state changes go through announce()");
  assert.ok(/textContent/.test(SRC), "text goes in with textContent");
  assert.ok(/h\("caption"/.test(SRC) && /scope: "col"/.test(SRC), "the result is a table with a caption and header cells");
  assert.ok(/aria-disabled/.test(SRC), "a step that is not ready says so in words and to the screen reader");
  for (const m of SRC.matchAll(/<input[^>]*>/g)) assert.fail("raw HTML input: " + m[0]);
});

test("wiring in the page and the server (checked when those files are in this folder)", { skip: !INDEX || !SERVER }, () => {
  assert.ok(/<div id="teach-screen"><\/div>/.test(INDEX), "the card has its place in the Customize screen");
  assert.ok(INDEX.indexOf('id="teach-screen"') > INDEX.indexOf('id="dist-screen"'), "after the data card");
  assert.ok(INDEX.indexOf('id="teach-screen"') < INDEX.indexOf('<!-- MODELOS -->'), "and inside the Customize section");
  assert.ok(/<script src="\/teach\.js"><\/script>/.test(INDEX));
  assert.ok(INDEX.indexOf('<script src="/teach.js">') > INDEX.indexOf('<script src="/distill.js">'), "after distill.js and lora.js: it chains the language change of that screen");
  assert.ok(/\.route\("\/teach\.js"/.test(SERVER) && /web!\("teach\.js"\)/.test(SERVER));
});
