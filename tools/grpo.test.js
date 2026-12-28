// Tests of the pure logic of the "Learn from rewards" card (web/grpo.js) and of its wiring: no browser, no server. The scenarios are plain functions that
// take the logic object, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (the limits not applied, the busy
// state not looked at, a failed run reported as a result...). Each planted bug must make its scenario fail. Also checks that every text the screen asks for
// exists in English (the app's own table, or this round's NEW-I18N-KEYS.json before the lead merged it), that no text claims a general improvement, that the
// defaults and limits match src/grpo/spec.rs, that the error codes of the Rust side have texts, and that the routes the page calls exist and are owner-only.
// Run: node --test tools/grpo.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const readIf = (...p) => { const f = path.join(ROOT, ...p); return fs.existsSync(f) ? LF(fs.readFileSync(f, "utf8")) : ""; };
const SRC = readIf("web", "grpo.js");
const INDEX = readIf("web", "index.html");
const SERVER = readIf("src", "server.rs");
const LAN = readIf("src", "lan.rs");
const SPECRS = readIf("src", "grpo", "spec.rs");
const APIRS = readIf("src", "grpo", "api.rs");
const CHILDRS = readIf("src", "grpo", "child.rs");
const REAL = readIf("src", "native", "lora_grpo.rs");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function clampScenario(X) {
  assert.equal(X.clampNum("", 1, 200, 20, true), 20, "an empty field gives the default");
  assert.equal(X.clampNum("0", 1, 200, 20, true), 1);
  assert.equal(X.clampNum("99999", 1, 200, 20, true), 200, "never above the limit");
  assert.equal(X.clampNum("12.7", 1, 200, 20, true), 12, "a whole number rounds down");
  assert.equal(X.clampNum("abc", 1, 200, 20, true), 20);
  assert.equal(X.clampNum("0,0005", 0.000001, 0.001, 0.0001, false), 0.0005, "a decimal comma is read");
  assert.equal(X.clampNum("5", 0.000001, 0.001, 0.0001, false), 0.001, "a learning rate above the limit is cut to it");
}

function startScenario(X) {
  assert.equal(X.whyNotStart({ busy: true, model: "m", file: "f" }), "grp_why_busy", "a run going on blocks a second one");
  assert.equal(X.whyNotStart({ busy: false, model: "", file: "f" }), "grp_why_model");
  assert.equal(X.whyNotStart({ busy: false, model: "m", file: "" }), "grp_why_file");
  assert.equal(X.whyNotStart({ busy: false, model: "m", file: "f" }), "");
  const b = X.startBody({ model: "m.gguf", file: "/t/x.tsv", group: "100", steps: "100000", tasksPerStep: "0", maxNew: "2", lr: "9", temperature: "7", exactWeight: "", formatWeight: "-3", lengthPenalty: true });
  const lim = X.FALLBACK.limits;
  assert.equal(b.group_size, lim.group_size[1], "the group size is cut to its limit");
  assert.equal(b.steps, lim.steps[1]);
  assert.equal(b.tasks_per_step, lim.tasks_per_step[0]);
  assert.equal(b.max_new, lim.max_new[0]);
  assert.equal(b.lr, lim.lr[1]);
  assert.equal(b.temperature, lim.temperature[1]);
  assert.equal(b.exact_weight, X.FALLBACK.defaults.exact_weight, "an empty field gives the default");
  assert.equal(b.format_weight, 0, "a negative weight is cut to 0");
  assert.equal(b.model, "m.gguf");
  assert.equal(b.file, "/t/x.tsv");
  assert.equal(b.length_penalty, true);
  assert.equal(X.startBody({ model: "m", file: "f", lengthPenalty: false }).length_penalty, false);
  const d = X.startBody({ model: "m", file: "f" });
  for (const k of ["group_size", "steps", "tasks_per_step", "max_new", "lr", "temperature"]) assert.equal(d[k], X.FALLBACK.defaults[k], k + " defaults to the safe value");
}

function tableScenario(X) {
  const rows = Array.from({ length: 30 }, (_, i) => ({ step: i + 1, mean_reward: i / 10, mean_kl: 0.001 * i }));
  const t = X.tableRows(rows, 12);
  assert.equal(t.length, 12, "only the last steps are shown");
  assert.equal(t[0].step, "19");
  assert.equal(t[11].step, "30", "newest last");
  assert.equal(t[11].reward, "2.900");
  assert.equal(X.tableRows(null, 12).length, 0);
  assert.equal(X.tableRows([{ step: 1, mean_reward: null }], 12)[0].reward, "-", "a missing number is a dash");
}

function resultScenario(X) {
  assert.equal(X.resultLine({ status: "failed", first_mean: 0.1, last_mean: 0.9 }), null, "a failed run reports no result");
  assert.equal(X.resultLine({ status: "cancelled", first_mean: 0.1, last_mean: 0.9 }), null, "a cancelled run reports no result");
  assert.equal(X.resultLine({ status: "done", first_mean: null, last_mean: null }), null);
  const up = X.resultLine({ status: "done", steps: 20, first_mean: 0.25, last_mean: 1.25 });
  assert.equal(up.key, "grp_result");
  assert.deepEqual(up.vars, { first: "0.250", last: "1.250", steps: 20 });
  assert.equal(X.resultLine({ status: "done", steps: 20, first_mean: 1.25, last_mean: 0.25 }).key, "grp_result_flat", "a reward that did not rise says so");
  assert.equal(X.resultLine({ status: "done", steps: 20, first_mean: 0.5, last_mean: 0.5 }).key, "grp_result_flat");
  assert.deepEqual(X.resultNote({ status: "done", steps: 20, first_mean: 0.5, last_mean: 1 }), { key: "grp_result_avg", vars: { k: 5 } });
  assert.equal(X.resultNote({ status: "done", steps: 7, first_mean: 0.5, last_mean: 1 }), null, "one step each needs no note");
  assert.equal(X.resultNote({ status: "failed", steps: 20, first_mean: 0.5, last_mean: 1 }), null);
}

function stateScenario(X) {
  assert.deepEqual(X.stateKey({ status: "running", step: 3, steps: 20 }), { key: "grp_st_running", vars: { step: 3, steps: 20 } });
  assert.equal(X.stateKey({ status: "running", pause_requested: true, step: 3, steps: 20 }).key, "grp_pausing");
  assert.equal(X.stateKey({ status: "paused", paused_for: "memory" }).key, "grp_st_paused_memory");
  assert.equal(X.stateKey({ status: "paused", paused_for: "user" }).key, "grp_st_paused_user");
  assert.equal(X.stateKey({ status: "done", adapter_name: "GRPO x" }).vars.name, "GRPO x");
  assert.equal(X.stateKey({ status: "cancelled" }).key, "grp_st_cancelled");
  assert.equal(X.stateKey(null), null);
  assert.equal(X.isActive({ status: "running" }), true);
  assert.equal(X.isActive({ status: "paused" }), true);
  assert.equal(X.isActive({ status: "saving" }), true);
  assert.equal(X.isActive({ status: "done" }), false);
  assert.equal(X.isActive({ status: "cancelled" }), false);
  assert.equal(X.isActive(null), false);
}

function announceScenario(X) {
  const r1 = { run: 1, status: "running" };
  assert.equal(X.announceRun(null, r1).key, "grp_ann_started");
  assert.equal(X.announceRun(r1, { run: 1, status: "running", step: 2 }), null, "a poll that changed nothing says nothing");
  assert.equal(X.announceRun({ run: 1, status: "done" }, { run: 1, status: "done" }), null, "a finished run is announced once, not at every poll");
  assert.equal(X.announceRun({ run: 1, status: "failed" }, { run: 1, status: "failed" }), null);
  assert.equal(X.announceRun(r1, { run: 1, status: "done" }).key, "grp_ann_done");
  assert.equal(X.announceRun(r1, { run: 1, status: "failed" }).key, "grp_ann_failed");
  assert.equal(X.announceRun(r1, { run: 1, status: "cancelled" }).key, "grp_ann_cancelled");
  assert.equal(X.announceRun(r1, { run: 1, status: "paused", paused_for: "memory" }).key, "grp_st_paused_memory");
  assert.equal(X.announceRun({ run: 1, status: "done" }, { run: 2, status: "done" }), null, "an old finished run is not announced");
  assert.equal(X.runSig({ run: 1, status: "running", step: 2, rows: [] }) === X.runSig({ run: 1, status: "running", step: 3, rows: [] }), false, "a new step is a new signature");
  assert.equal(X.runSig({ run: 1, status: "running", step: 2, rows: [] }), X.runSig({ run: 1, status: "running", step: 2, rows: [] }));
  assert.equal(X.progressPct(5, 20), 25);
  assert.equal(X.progressPct(50, 20), 100);
  assert.equal(X.progressPct(1, 0), 0);
}

const SCENARIOS = { clampScenario, startScenario, tableScenario, resultScenario, stateScenario, announceScenario };

for (const [name, fn] of Object.entries(SCENARIOS)) test("logic: " + name, () => fn(L));

// ------------------------------------------------------------------------------------------------ planted bugs (each must be caught by its scenario)
const MUTANTS = [
  ["limits not applied", "return Math.min(hi, Math.max(lo, n));", "return n;", ["clampScenario", "startScenario"]],
  ["decimal comma not read", '.trim().replace(",", ".")', ".trim()", ["clampScenario"]],
  ["busy not looked at", 'if (st.busy) return "grp_why_busy";', "", ["startScenario"]],
  ["file not required", 'if (!st.file) return "grp_why_file";', "", ["startScenario"]],
  ["length penalty always on", "length_penalty: st.lengthPenalty !== false,", "length_penalty: true,", ["startScenario"]],
  ["oldest rows shown", "r.slice(Math.max(0, r.length - (max || 12)))", "r.slice(0, max || 12)", ["tableScenario"]],
  ["a failed run reports a result", 'run.status !== "done" ||', "", ["resultScenario"]],
  ["a flat reward reported as a rise", "num(run.last_mean) > num(run.first_mean)", "true", ["resultScenario"]],
  ["the note counts every step", "num(run && run.steps) / 4", "num(run && run.steps)", ["resultScenario"]],
  ["pause request not shown", "run.status === \"running\" && run.pause_requested", "false", ["stateScenario"]],
  ["a paused run is not active", 'r.status === "paused" ||', "", ["stateScenario"]],
  ["every poll announces", "if (prev.status === next.status) return null;", "", ["announceScenario"]],
  ["an old finished run is announced", "return isActive(next) ? { key: \"grp_ann_started\", vars: {} } : null;", "return { key: \"grp_ann_started\", vars: {} };", ["announceScenario"]],
];

for (const [label, from, to, scenarios] of MUTANTS) {
  test("planted bug is caught: " + label, () => {
    assert.ok(SRC.includes(from), "the mutation target is in the source: " + from);
    const X = load(SRC.replace(from, to));
    let caught = false;
    for (const s of scenarios) {
      try { SCENARIOS[s](X); } catch (e) { caught = true; }
    }
    assert.ok(caught, "no scenario of " + scenarios.join(", ") + " failed with: " + label);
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
  for (const m of SRC.matchAll(/"((?:grp|dst)_[a-z0-9_]*[a-z0-9])"/g)) used.add(m[1]);
  for (const k of ["grp_st_loading", "grp_st_running", "grp_st_saving", "grp_st_done", "grp_st_failed", "grp_st_cancelled", "grp_st_paused_user", "grp_st_paused_memory"]) used.add(k);
  assert.ok(used.size > 35, "the screen has its texts: " + used.size);
  const own = [...used].filter((k) => k.startsWith("grp_"));
  const check = appTable() ? [...used] : own;
  const missing = check.filter((k) => !en[k]);
  assert.deepEqual(missing, [], "texts missing in English: " + missing.join(", "));
  for (const m of SRC.matchAll(/T\("(grp_[a-z0-9_]+)",\s*\{([^}]*)\}\)/g)) {
    const text = en[m[1]];
    if (!text) continue;
    for (const ph of text.matchAll(/\{(\w+)\}/g)) assert.ok(new RegExp("\\b" + ph[1] + "\\b").test(m[2]), m[1] + " needs {" + ph[1] + "} but the call passes: " + m[2]);
  }
  // the keys the logic returns are passed through T(key, vars): their placeholders are the vars of the logic
  const varsOf = { grp_result: ["first", "last", "steps"], grp_result_flat: ["first", "last", "steps"], grp_st_running: ["step", "steps"], grp_st_done: ["name"] };
  for (const [k, vars] of Object.entries(varsOf)) for (const ph of (en[k] || "").matchAll(/\{(\w+)\}/g)) assert.ok(vars.includes(ph[1]), k + " placeholder " + ph[1]);
});

test("no text of the screen claims a general improvement, and the slow warning says what to expect", () => {
  const en = englishTable();
  for (const k of ["grp_result", "grp_result_flat", "grp_intro", "grp_slow", "grp_where"]) {
    if (!en[k]) continue;
    assert.ok(!/\b(better|improv\w*|smarter|more accurate|more capable)\b/i.test(en[k]) || /\b(not|never|nothing|no)\b/i.test(en[k]), k + " must not claim a general improvement: " + en[k]);
  }
  for (const k of ["grp_result", "grp_result_flat"]) if (en[k]) assert.ok(!/better|improv/i.test(en[k]) || /not/i.test(en[k]), k + " counts the tries of the run and nothing more");
  if (en.grp_slow) assert.ok(/slow/i.test(en.grp_slow) && /tiny/i.test(en.grp_slow) && /(graphics card|GPU)/i.test(en.grp_slow), "the warning says it is slow without a graphics card and that it is a tiny model learning a tiny task");
  if (en.grp_reward_hint) assert.ok(/(fixed|rules)/i.test(en.grp_reward_hint), "the scoring rules are shown as fixed rules");
  if (en.grp_hack) assert.ok(/(please|trick|game|without doing)/i.test(en.grp_hack) && /read/i.test(en.grp_hack), "the screen says that a reward can be hacked and what to do about it");
});

test("the defaults and the limits of the page are the ones of src/grpo/spec.rs", () => {
  assert.ok(SPECRS.length > 0, "spec.rs is there");
  const c = (n) => { const m = SPECRS.match(new RegExp("pub const " + n + ": [a-z0-9]+ = ([0-9eE._+-]+);")); assert.ok(m, "constant " + n); return Number(m[1].replace(/_/g, "")); };
  const F = L.FALLBACK;
  assert.deepEqual(F.limits.group_size, [2, c("MAX_GROUP")]);
  assert.deepEqual(F.limits.steps, [1, c("MAX_STEPS")]);
  assert.deepEqual(F.limits.tasks_per_step, [1, c("MAX_TASKS_PER_STEP")]);
  assert.deepEqual(F.limits.max_new, [c("MIN_NEW_TOKENS"), c("MAX_NEW_TOKENS")]);
  assert.deepEqual(F.limits.lr, [c("MIN_LR"), c("MAX_LR")]);
  assert.deepEqual(F.limits.temperature, [c("MIN_TEMP"), c("MAX_TEMP")]);
  assert.equal(F.limits.rank[1], c("MAX_RANK"));
  assert.equal(F.limits.tasks, c("MAX_TASKS"));
  assert.equal(F.defaults.group_size, c("DEFAULT_GROUP"));
  assert.equal(F.defaults.steps, c("DEFAULT_STEPS"));
  assert.equal(F.defaults.tasks_per_step, c("DEFAULT_TASKS_PER_STEP"));
  assert.equal(F.defaults.max_new, c("DEFAULT_NEW_TOKENS"));
  assert.equal(F.defaults.lr, c("DEFAULT_LR"));
  assert.equal(F.defaults.temperature, c("DEFAULT_TEMP"));
  assert.equal(F.defaults.rank, c("DEFAULT_RANK"));
  // the defaults are inside the limits
  for (const k of ["group_size", "steps", "tasks_per_step", "max_new", "lr", "temperature"]) assert.ok(F.defaults[k] >= F.limits[k][0] && F.defaults[k] <= F.limits[k][1], k + " default inside its limits");
});

test("the error codes of the Rust side have a text", () => {
  const en = englishTable();
  const codes = new Set();
  for (const src of [APIRS, CHILDRS, REAL, SPECRS]) for (const m of src.matchAll(/"(err_grpo_[a-z0-9_]+)"/g)) codes.add(m[1]);
  assert.ok(codes.size >= 8, "the codes: " + [...codes].join(", "));
  const missing = [...codes].filter((k) => !en[k]);
  assert.deepEqual(missing, [], "error codes without an English text: " + missing.join(", "));
});

test("the routes the page calls exist, are mounted and are owner only; the page is in the Customize screen", () => {
  const called = new Set([...SRC.matchAll(/(?:api|post|fetchJson)\("(\/[a-z/]+)"/g)].map((m) => m[1]));
  called.add("/grpo/" + "pause"); called.add("/grpo/" + "resume"); called.add("/grpo/" + "cancel");
  for (const p of called) {
    if (p.startsWith("/grpo/") && !p.endsWith("/")) assert.ok(APIRS.includes('.route("' + p + '"'), "the server has the route " + p);
  }
  for (const p of ["/grpo/start", "/grpo/status", "/grpo/pause", "/grpo/resume", "/grpo/cancel"]) assert.ok(APIRS.includes('.route("' + p + '"'), p);
  assert.ok(SERVER.includes("crate::grpo::api::routes()"), "the routes are mounted");
  assert.ok(/\("\/api\/grpo", OWNER\)/.test(LAN), "the network gate lists the routes as owner only");
  assert.ok(/fn owner\(/.test(APIRS) && (APIRS.match(/owner\(&headers\)\?;/g) || []).length >= 5, "every handler asks owner()");
  assert.ok(INDEX.includes('<div id="grpo-screen"></div>') && INDEX.includes('<script src="/grpo.js"></script>'), "the card is in the page");
  assert.ok(INDEX.indexOf('id="teach-screen"') < INDEX.indexOf('id="grpo-screen"'), "next to the teaching card");
  assert.ok(!/<section/.test(SRC.replace(/\/\/.*$/gm, "")), "no <section> inside a screen");
  assert.ok(!/innerHTML/.test(SRC), "the page is built with textContent and h() only");
});

test("the child process is the hidden argument of the executable and the job travels on stdin", () => {
  assert.ok(/CHILD_ARG: &str = "--grpo-child"/.test(CHILDRS));
  const main = readIf("src", "main.rs");
  assert.ok(main.includes("grpo::child::CHILD_ARG") && main.includes("grpo::child::child_main()"), "main.rs starts the child");
  assert.ok(!/\.arg\(.*tasks/.test(CHILDRS), "the tasks are not put on the command line");
});

test("the lines of the rules, as reward.rs writes them, have a text of the page with their numbers", () => {
  const rs = readIf("src", "grpo", "reward.rs");
  const lines = [...rs.matchAll(/format!\("([+-]\{(?:weight|per_token)\} [^"]*)"\)/g)].map((m) => m[1].replace(/\{weight\}/g, "0.5").replace("{per_token}", "0.002").replace("{free_tokens}", "32").replace("{max_penalty}", "0.5").replace(/\{\w+_OPEN\}|\{\w+_CLOSE\}/g, "<x>"));
  assert.equal(lines.length, 3, "one line for each rule of reward.rs");
  const got = lines.map((l) => L.ruleOf(l));
  assert.deepEqual(got.map((r) => r && r.key), ["grp_rule_exact", "grp_rule_format", "grp_rule_length"]);
  assert.equal(got[1].o.w, "0.5");
  assert.deepEqual([got[2].o.w, got[2].o.n, got[2].o.max], ["0.002", "32", "0.5"]);
  assert.equal(L.ruleOf("another line"), null);
});
