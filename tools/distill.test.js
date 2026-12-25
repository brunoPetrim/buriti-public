// Tests of the pure logic of "make training data from a model" (web/distill.js) and of its wiring: no browser, no server. The scenarios are plain
// functions that take the logic object, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (the licence
// confirmation not required, a time that is rounded down, a progress announcement on every poll, a signature that ignores the count...). Each planted
// bug must make its scenario fail. Also checks that every text the screen asks for exists in English (in the app's own table, or in this round's
// NEW-I18N-KEYS.json before the lead merged it), that the error codes of the Rust side have texts, that the limits and the routes match src/distill/
// and that the page rules hold.
// Run: node --test tools/distill.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const readIf = (...p) => { const f = path.join(ROOT, ...p); return fs.existsSync(f) ? LF(fs.readFileSync(f, "utf8")) : ""; };
const SRC = readIf("web", "distill.js");
const INDEX = readIf("web", "index.html");
const MODRS = readIf("src", "distill", "mod.rs");
const APIRS = readIf("src", "distill", "api.rs");
const SERVER = readIf("src", "server.rs");
const MAINRS = readIf("src", "main.rs");
const COMPARE_API = readIf("src", "compare", "api.rs");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);
const { licenceNotices } = require("../web/licence.js");

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function clampScenario(X) {
  assert.equal(X.clampInt("", 1, 5000, 1000), 1000, "an empty field gives the default");
  assert.equal(X.clampInt("0", 1, 5000, 1000), 1);
  assert.equal(X.clampInt("99999", 1, 5000, 1000), 5000, "never above the limit");
  assert.equal(X.clampInt("12.7", 1, 5000, 1000), 12);
  assert.equal(X.clampInt("abc", 1, 5000, 1000), 1000);
  assert.equal(X.clampTemp("", 0.5), 0.5);
  assert.equal(X.clampTemp("3", 0.5), 2);
  assert.equal(X.clampTemp("-1", 0.5), 0);
  assert.equal(X.clampTemp("0,7", 0.5), 0.7);
  assert.equal(X.clampTemp("x", 0.5), 0.5);
}

function estimateScenario(X) {
  assert.equal(X.estimateSeconds(100, 200, 10), 2000);
  assert.equal(X.estimateSeconds(1, 15, 10), 2, "rounded up: a ceiling never promises less");
  for (const bad of [null, undefined, 0, -3, NaN, "x"]) assert.equal(X.estimateSeconds(100, 200, bad), null, "no speed, no number: " + bad);
  assert.equal(X.fmtDur(45), "45 s");
  assert.equal(X.fmtDur(89), "89 s");
  assert.equal(X.fmtDur(90), "2 min");
  assert.equal(X.fmtDur(2000), "33 min");
  assert.equal(X.fmtDur(7200), "2 h");
  assert.equal(X.fmtDur(7500), "2 h 5 min");
  assert.equal(X.fmtDur(3 * 86400), "3 d");
  assert.equal(X.estimateLine(0, 200, 10), null, "nothing checked yet");
  assert.deepEqual(X.estimateLine(100, 200, null), { key: "dst_est_unknown", vars: {} });
  assert.deepEqual(X.estimateLine(100, 200, 10), { key: "dst_est", vars: { time: "33 min", n: 100, tokens: 200, speed: "10.0" } });
}

function gateScenario(X) {
  const ok = { models: [{ name: "a" }], model: "a", source: "file", file: "/x/p.txt", outDir: "/x", ack: true, running: false };
  assert.equal(X.whyNotStart(ok), "");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { running: true })), "dst_why_busy");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { models: [] })), "dst_why_models");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { model: "" })), "dst_why_model");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { file: "" })), "dst_why_file");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { source: "chats", file: "" })), "", "saved chats need no file");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { outDir: "" })), "dst_why_folder");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { ack: false })), "dst_why_ack", "the licence is confirmed by the person, never assumed");
}

function licenceScenario(X) {
  assert.equal(X.licenceOf(null, licenceNotices).status, "unchecked");
  assert.equal(X.licenceOf({ name: "x.gguf", license: "", id: "" }, licenceNotices).status, "unchecked", "a model outside the catalog has no known licence");
  assert.equal(X.licenceOf({ name: "x.gguf", license: "LFM Open License v1.0 (USD 10M revenue cap)", id: "lfm2.5-1.2b-instruct" }, licenceNotices).status, "limits");
  assert.equal(X.licenceOf({ name: "y.gguf", license: "Apache 2.0", id: "q" }, licenceNotices).status, "none");
}

function progressScenario(X) {
  assert.equal(X.progressPct({ handled: 1, total: 3 }), 33);
  assert.equal(X.progressPct({ handled: 3, total: 3 }), 100);
  assert.equal(X.progressPct({ handled: 9, total: 3 }), 100, "never above 100");
  assert.equal(X.progressPct({ handled: 0, total: 0 }), 0);
  assert.equal(X.progressPct(null), 0);
  assert.equal(X.stateKey({ status: "running" }), "dst_st_running");
  assert.equal(X.stateKey({ status: "paused", paused_for: "user" }), "dst_st_paused");
  assert.equal(X.stateKey({ status: "paused", paused_for: "memory" }), "dst_st_paused_memory", "a pause for low memory says so");
  assert.equal(X.isActive({ status: "paused" }), true);
  assert.equal(X.isActive({ status: "restoring" }), true);
  assert.equal(X.isActive({ status: "done" }), false);
  assert.equal(X.isActive(null), false);
}

const V = (o) => Object.assign({ run: 1, status: "running", paused_for: null, pause_requested: false, total: 100, handled: 0, written: 0, skipped_empty: 0, cut: 0, tok_s: null, eta_s: null, error: null, restore: "pending", restore_error: null }, o);

function announceScenario(X) {
  assert.deepEqual(X.announceFor(null, V({})), { key: "dst_ann_started", vars: {} });
  assert.equal(X.announceFor(null, null), null);
  assert.equal(X.announceFor(V({ handled: 3 }), V({ handled: 4, written: 4 })), null, "a poll that moved nothing important never speaks");
  assert.deepEqual(X.announceFor(V({ handled: 9 }), V({ handled: 10 })), { key: "dst_ann_progress", vars: { pct: 10 } });
  assert.equal(X.announceFor(V({ handled: 10 }), V({ handled: 11 })), null, "only each 10 percent");
  assert.equal(X.announceFor(V({ handled: 95 }), V({ handled: 100 })), null, "the end speaks through its own state, not as progress");
  assert.deepEqual(X.announceFor(V({}), V({ status: "paused" })), { key: "dst_ann_paused", vars: {} });
  assert.deepEqual(X.announceFor(V({ status: "paused" }), V({})), { key: "dst_ann_resumed", vars: {} });
  assert.deepEqual(X.announceFor(V({}), V({ status: "done", written: 42 })), { key: "dst_ann_done", vars: { n: 42 } });
  assert.deepEqual(X.announceFor(V({}), V({ status: "failed" })), { key: "dst_ann_failed", vars: {} });
  assert.deepEqual(X.announceFor(V({}), V({ status: "cancelled" })), { key: "dst_ann_cancelled", vars: {} });
  assert.equal(X.announceFor(V({ run: 1, status: "done" }), V({ run: 2, status: "done" })), null, "an old finished job found after a reload is not announced");
}

function sigScenario(X) {
  assert.equal(X.viewSig(null), "");
  assert.equal(X.viewSig(V({ handled: 3 })), X.viewSig(V({ handled: 3 })));
  assert.notEqual(X.viewSig(V({ handled: 3 })), X.viewSig(V({ handled: 4 })), "a new count repaints");
  assert.notEqual(X.viewSig(V({})), X.viewSig(V({ status: "paused" })));
  assert.notEqual(X.viewSig(V({})), X.viewSig(V({ pause_requested: true })));
  assert.equal(X.viewSig(V({ eta_s: 100 })), X.viewSig(V({ eta_s: 101 })), "a second more or less of the time left does not repaint");
}

const SCENARIOS = { clampScenario, estimateScenario, gateScenario, licenceScenario, progressScenario, announceScenario, sigScenario };

for (const [name, fn] of Object.entries(SCENARIOS)) test("logic: " + name, () => fn(L));

// ------------------------------------------------------------------------------------------------ planted bugs: every one must be caught
const PLANTS = [
  ["the licence confirmation is not required", 'if (!st.ack) return "dst_why_ack";', "", "gateScenario"],
  ["the time is rounded down", "Math.ceil((num(prompts) * num(maxTokens)) / s)", "Math.floor((num(prompts) * num(maxTokens)) / s)", "estimateScenario"],
  ["the end is announced as progress too", "&& b > a && b < 10", "&& b > a", "announceScenario"],
  ["the count is not in the signature", "v.handled, v.written, v.skipped_empty", "v.written, v.skipped_empty", "sigScenario"],
  ["a number is not kept inside its limits", "return Math.min(hi, Math.max(lo, n));", "return n;", "clampScenario"],
  ["a model with no licence string is taken as unlimited", 'if (!model || !model.license) return { status: "unchecked", keys: [] };', 'if (!model || !model.license) return { status: "none", keys: [] };', "licenceScenario"],
  ["a pause for low memory is shown as a pause by the person", 'if (v.status === "paused" && v.paused_for === "memory") return "dst_st_paused_memory";', "", "progressScenario"],
];
for (const [what, from, to, scenario] of PLANTS) {
  test("planted: " + what, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = load(SRC.replace(from, to));
    assert.throws(() => SCENARIOS[scenario](X));
  });
}

// ------------------------------------------------------------------------------------------------ texts, codes, limits, routes
function englishTable() {
  const o = {};
  try { Object.assign(o, require("./lib-i18n-en").english()); } catch (e) { /* the web tables are not in this folder */ }
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  if (fs.existsSync(p)) Object.assign(o, JSON.parse(fs.readFileSync(p, "utf8")));
  return o;
}

test("every text the screen asks for exists in English, with the placeholders it passes", () => {
  const en = englishTable();
  const used = new Set();
  for (const m of SRC.matchAll(/"(dst_[a-z0-9_]*[a-z0-9])"/g)) used.add(m[1]);
  for (const k of ["dst_st_running", "dst_st_paused", "dst_st_paused_memory", "dst_st_restoring", "dst_st_done", "dst_st_failed", "dst_st_cancelled"]) used.add(k);
  assert.ok(used.size > 40, "the screen has its texts: " + used.size);
  const missing = [...used].filter((k) => !en[k]);
  assert.deepEqual(missing, [], "texts missing in English: " + missing.join(", "));
  for (const m of SRC.matchAll(/T\("(dst_[a-z0-9_]+)",\s*\{([^}]*)\}\)/g)) {
    const text = en[m[1]];
    for (const ph of text.matchAll(/\{(\w+)\}/g)) assert.ok(new RegExp("\\b" + ph[1] + "\\b").test(m[2]), m[1] + " needs {" + ph[1] + "} but the call passes: " + m[2]);
  }
  // the estimate line passes its variables through a helper
  for (const ph of en.dst_est.matchAll(/\{(\w+)\}/g)) assert.ok(["time", "n", "tokens", "speed"].includes(ph[1]), "dst_est placeholder " + ph[1]);
  // the texts that tell the person what the owner required
  assert.ok(/licen[cs]e/i.test(en.dst_lic_warn) && /train/i.test(en.dst_lic_warn), "the licence warning says what is forbidden");
  assert.ok(/style/i.test(en.dst_quality) && /fact/i.test(en.dst_quality), "the quality note says style and format over facts");
});

test("the error codes of the Rust side have texts", () => {
  const en = englishTable();
  const codes = new Map();
  for (const f of [MODRS, APIRS]) for (const m of f.matchAll(/coded\("(err_distill_[a-z_]+)", &\[([^\]]*)\]/g)) codes.set(m[1], m[2].trim() ? m[2].split(",").length : 0);
  assert.ok(codes.size >= 12, "the Rust side has its codes: " + [...codes.keys()].join(", "));
  for (const [c, n] of codes) {
    assert.ok(en[c], "no English text for " + c);
    if (n > 0) assert.ok(en[c].includes("{0}"), c + " carries an argument and its text must show it as {0}");
  }
});

test("the limits of the screen match the Rust limits", () => {
  const num = (name) => { const m = MODRS.match(new RegExp("pub const " + name + ": [a-z0-9]+ = ([0-9_]+);")); assert.ok(m, name); return Number(m[1].replace(/_/g, "")); };
  assert.equal(L.DEFAULT_LIMITS.max_prompts, num("MAX_PROMPTS"));
  assert.equal(L.DEFAULT_LIMITS.default_prompts, num("DEFAULT_PROMPTS"));
  assert.equal(L.DEFAULT_LIMITS.max_prompt_chars, num("MAX_PROMPT_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.default_max_tokens, num("DEFAULT_MAX_TOKENS"));
  assert.equal(L.DEFAULT_LIMITS.max_tokens, num("MAX_TOKENS_LIMIT"));
  assert.equal(L.DEFAULT_LIMITS.min_free_mb, num("MIN_FREE_MB"));
});

test("the routes the page calls exist in Rust, under the owner-only prefix", () => {
  for (const r of ["models", "preview", "start", "job", "pause", "resume", "cancel"]) assert.ok(APIRS.includes('"/compare/distill/' + r + '"'), "route " + r);
  assert.ok(/\/compare\/distill\/models/.test(SRC) && /\/compare\/distill\/preview/.test(SRC) && /\/compare\/distill\/start/.test(SRC) && /\/compare\/distill\/job/.test(SRC), "the page calls them");
  assert.ok(/"\/compare\/distill\/" \+ what/.test(SRC), "pause, resume and cancel go through one helper");
  assert.ok(/owner_only\(&headers\)\?;/.test(APIRS), "every handler checks the owner");
  assert.equal((APIRS.match(/owner_only\(&headers\)\?;/g) || []).length, 7, "all seven handlers");
});

test("page rules: real buttons, no HTML strings, no <section>, a labelled confirmation", () => {
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(SRC), "no HTML strings");
  assert.ok(!/<section/.test(SRC.replace(/\/\/.*$/gm, "")), "a group is a div role=group (the page CSS hides every <section> that is not the screen shown)");
  assert.ok(/for: "dst-ack"/.test(SRC), "the confirmation has a label");
  assert.ok(/fieldset/.test(SRC) && /legend/.test(SRC), "the radio group is a fieldset");
  assert.ok(/announce\(/.test(SRC), "state changes go through announce()");
  assert.ok(/textContent/.test(SRC), "text goes in with textContent");
});

test("wiring in the page, the server and the other jobs (checked when those files are in this folder)", { skip: !INDEX || !SERVER }, () => {
  assert.ok(/<div id="dist-screen"><\/div>/.test(INDEX), "the card has its place in the Customize screen");
  assert.ok(INDEX.indexOf('id="dist-screen"') > INDEX.indexOf('id="s-lora"'), "and it is inside the Customize section");
  assert.ok(/<script src="\/distill\.js"><\/script>/.test(INDEX));
  assert.ok(INDEX.indexOf('<script src="/distill.js">') > INDEX.indexOf('<script src="/lora.js">'), "after lora.js: it chains the language change of that screen");
  assert.ok(/\.route\("\/distill\.js"/.test(SERVER) && /web!\("distill\.js"\)/.test(SERVER));
  assert.ok(/crate::distill::api::routes\(\)/.test(SERVER));
  assert.ok(/^mod distill;/m.test(MAINRS));
  assert.ok(/crate::distill::(api::)?any_running\(\)/.test(COMPARE_API), "the comparison, the recipes, the pictures and the training refuse to start while this job runs");
});
