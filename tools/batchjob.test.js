// Tests of the pure logic of the batch job card (web/batchjob.js, P13 a56) and of its wiring: no browser, no server. The scenarios are plain functions
// that take the logic object, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (a missing prompt check, a
// setting that is saved wrong, a progress announcement on every poll, blank lines kept...). Each planted bug must make its scenario fail. Also checks
// that every text the screen asks for exists in English (in the app's own table, or in this round's NEW-I18N-KEYS.json before the lead merged it), that
// the routes the page calls exist in Rust, and that the page rules hold.
// Run: node --test tools/batchjob.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const readIf = (...p) => { const f = path.join(ROOT, ...p); return fs.existsSync(f) ? LF(fs.readFileSync(f, "utf8")) : ""; };
const SRC = readIf("web", "batchjob.js");
const INDEX = readIf("web", "index.html");
const MODRS = readIf("src", "batchjob", "mod.rs");
const APIRS = readIf("src", "batchjob", "api.rs");
const SERVER = readIf("src", "server.rs");
const MAINRS = readIf("src", "main.rs");
const LAN = readIf("src", "lan.rs");
const COMPARE_API = readIf("src", "compare", "api.rs");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function listScenario(X) {
  assert.deepEqual(X.splitPrompts("a\n\n  b  \r\n   \nc"), ["a", "b", "c"], "one per line, trimmed, blank lines left out, CRLF fine");
  assert.deepEqual(X.splitPrompts(""), []);
  assert.deepEqual(X.splitPrompts(null), []);
  assert.equal(X.clampInt("", 1, 8, 4), 4);
  assert.equal(X.clampInt("0", 1, 8, 4), 1);
  assert.equal(X.clampInt("99", 1, 8, 4), 8, "never above the limit");
  assert.equal(X.clampInt("abc", 1, 8, 4), 4);
}

function startScenario(X) {
  const ok = { models: [{ name: "m" }], model: "m", source: "list", listCount: 2, file: "", outDir: "/out", running: false };
  assert.equal(X.whyNotStart(ok), "");
  assert.equal(X.whyNotStart({ ...ok, running: true }), "bat_why_busy");
  assert.equal(X.whyNotStart({ ...ok, models: [] }), "bat_why_models");
  assert.equal(X.whyNotStart({ ...ok, model: "" }), "bat_why_model");
  assert.equal(X.whyNotStart({ ...ok, listCount: 0 }), "bat_why_list", "an empty list cannot start");
  assert.equal(X.whyNotStart({ ...ok, source: "file" }), "bat_why_file");
  assert.equal(X.whyNotStart({ ...ok, source: "file", file: "/p.txt" }), "");
  assert.equal(X.whyNotStart({ ...ok, source: "file", listCount: 0, file: "/p.txt" }), "", "the list is not needed when the prompts come from a file");
  assert.equal(X.whyNotStart({ ...ok, outDir: "" }), "bat_why_folder");
}

function streamScenario(X) {
  assert.deepEqual(X.readStreamSetting("0"), { mode: "off", n: 8 });
  assert.deepEqual(X.readStreamSetting(""), { mode: "off", n: 8 });
  assert.deepEqual(X.readStreamSetting("junk"), { mode: "off", n: 8 });
  assert.deepEqual(X.readStreamSetting("AUTO"), { mode: "auto", n: 8 });
  assert.deepEqual(X.readStreamSetting("12"), { mode: "count", n: 12 });
  assert.equal(X.streamSetting("off", 5), "0");
  assert.equal(X.streamSetting("auto", 5), "auto");
  assert.equal(X.streamSetting("count", 5), "5");
  assert.equal(X.streamSetting("count", 0), "1", "at least one layer");
  assert.equal(X.streamSetting("count", 99999), "9999");
  assert.equal(X.streamSetting("count", ""), "8");
  for (const v of ["0", "auto", "7"]) { const r = X.readStreamSetting(v); assert.equal(X.streamSetting(r.mode, r.n), v, "the setting round-trips: " + v); }
  assert.deepEqual(X.streamLine(null), { key: "bat_stream_off", vars: { reason: "" } });
  assert.deepEqual(X.streamLine({ active: false, reason: "the setting is off" }), { key: "bat_stream_off", vars: { reason: "the setting is off" } });
  assert.deepEqual(X.streamLine({ active: true, pinned: 3, streamed: 9, layers: 12, pinned_mb: 100, streamed_mb: 300, lookahead: 1 }), { key: "bat_stream_on", vars: { pinned: 3, streamed: 9, layers: 12, pinned_mb: 100, streamed_mb: 300, ahead: 1 } });
  assert.deepEqual(X.floorLines(null), []);
  const f = X.floorLines({ hdd_100_mb_s: 3000, sata_500_mb_s: null, nvme_3000_mb_s: 89 });
  assert.equal(f.length, 2, "a speed with no number is not shown");
  assert.deepEqual(f[0], { key: "bat_floor", vars: { speed: "100 MB/s", time: "50 min" } });
  assert.deepEqual(f[1], { key: "bat_floor", vars: { speed: "3000 MB/s", time: "89 s" } });
}

function estimateScenario(X) {
  assert.equal(X.fmtDur(45), "45 s");
  assert.equal(X.fmtDur(90), "2 min");
  assert.equal(X.fmtDur(7500), "2 h 5 min");
  assert.equal(X.estimateLine(null), null);
  assert.equal(X.estimateLine({ prompts: 0 }), null);
  assert.deepEqual(X.estimateLine({ prompts: 10, estimate_seconds: null }), { key: "bat_est_unknown", vars: {} });
  assert.deepEqual(X.estimateLine({ prompts: 100, max_tokens: 200, speed_tok_s: 10, estimate_seconds: 2000 }), { key: "bat_est", vars: { time: "33 min", n: 100, tokens: 200, speed: "10.0" } });
}

function progressScenario(X) {
  const v = (o) => Object.assign({ id: 1, status: "running", paused_for: null, handled: 0, total: 100, tok_s: null, eta_s: null, error: null, restore: "pending", restore_error: null }, o);
  assert.equal(X.progressPct(null), 0);
  assert.equal(X.progressPct(v({ handled: 37 })), 37);
  assert.equal(X.progressPct(v({ total: 0 })), 0);
  assert.equal(X.stateKey(v({ status: "paused", paused_for: "memory" })), "bat_st_paused_memory");
  assert.equal(X.stateKey(v({ status: "paused", paused_for: "user" })), "bat_st_paused");
  assert.equal(X.stateKey(v({ status: "done" })), "bat_st_done");
  assert.equal(X.isActive(v({ status: "restoring" })), true);
  assert.equal(X.isActive(v({ status: "done" })), false);
  // a poll that changed nothing has the same signature (it never repaints or speaks)
  assert.equal(X.viewSig(v({ handled: 5 })), X.viewSig(v({ handled: 5 })));
  assert.notEqual(X.viewSig(v({ handled: 5 })), X.viewSig(v({ handled: 6 })));
  assert.notEqual(X.viewSig(v({ id: 1 })), X.viewSig(v({ id: 2 })));
  // announcements: new job, a state change, each 10 percent crossed and never in between
  assert.deepEqual(X.announceFor(null, v({})), { key: "bat_ann_started", vars: {} });
  assert.equal(X.announceFor(null, v({ status: "done" })), null);
  assert.equal(X.announceFor(v({ handled: 11 }), v({ handled: 12 })), null, "no announcement on an ordinary poll");
  assert.deepEqual(X.announceFor(v({ handled: 19 }), v({ handled: 21 })), { key: "bat_ann_progress", vars: { pct: 20 } });
  assert.deepEqual(X.announceFor(v({}), v({ status: "paused" })), { key: "bat_ann_paused", vars: {} });
  assert.deepEqual(X.announceFor(v({ status: "paused" }), v({ status: "running" })), { key: "bat_ann_resumed", vars: {} });
  assert.deepEqual(X.announceFor(v({}), v({ status: "done", handled: 100 })), { key: "bat_ann_done", vars: { n: 100 } });
  assert.deepEqual(X.announceFor(v({}), v({ status: "failed" })), { key: "bat_ann_failed", vars: {} });
  assert.deepEqual(X.announceFor(v({}), v({ status: "cancelled" })), { key: "bat_ann_cancelled", vars: {} });
}

const SCENARIOS = { listScenario, startScenario, streamScenario, estimateScenario, progressScenario };

test("the pure logic does what the card says", () => {
  for (const f of Object.values(SCENARIOS)) f(L);
});

// ------------------------------------------------------------------------------------------------ planted bugs (each one must be caught)
function mutate(from, to) {
  assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
  return load(SRC.replace(from, to));
}
const PLANTS = [
  ["blank lines are kept", () => mutate(".filter((l) => l.length > 0)", ""), "listScenario"],
  ["an empty list can start", () => mutate('if (st.source === "list" && !st.listCount) return "bat_why_list";', ""), "startScenario"],
  ["a file source still needs a list", () => mutate('if (st.source === "file" && !st.file) return "bat_why_file";', 'if (st.source === "file" && !st.file) return "bat_why_file"; if (!st.listCount) return "bat_why_list";'), "startScenario"],
  ["automatic is saved as off", () => mutate('if (mode === "auto") return "auto";', 'if (mode === "auto") return "0";'), "streamScenario"],
  ["the count is not limited", () => mutate('String(clampInt(n, 1, 9999, 8))', "String(n)"), "streamScenario"],
  ["the disk floor shows speeds with no number", () => mutate("if (floor[k] != null) out.push", "out.push"), "streamScenario"],
  ["every poll is announced", () => mutate("b > a && b < 10", "true"), "progressScenario"],
  ["the signature ignores the count", () => mutate("v.handled, v.tok_s", "v.tok_s"), "progressScenario"],
  ["the estimate is rounded down", () => mutate("fmtDur(p.estimate_seconds)", "fmtDur(Math.floor(p.estimate_seconds / 3600) * 3600)"), "estimateScenario"],
];
for (const [name, build, scenario] of PLANTS) {
  test("planted bug caught: " + name, () => {
    const X = build();
    assert.throws(() => SCENARIOS[scenario](X), undefined, "the scenario " + scenario + " must fail");
  });
}

// ------------------------------------------------------------------------------------------------ texts, limits, routes, wiring
function englishTexts() {
  const keys = {};
  for (const f of [path.join(ROOT, "NEW-I18N-KEYS.json"), path.join(ROOT, "..", "NEW-I18N-KEYS.json")]) {
    if (fs.existsSync(f)) Object.assign(keys, JSON.parse(fs.readFileSync(f, "utf8")));
  }
  Object.assign(keys, require("./lib-i18n-en").english()); // the app's own English table, as every other screen test does
  let app = "";
  for (const n of ["i18n.js", "i18n2.js", "i18n3.js", "i18n4.js", "i18n5.js"]) app += readIf("web", n);
  return { keys, app };
}

test("every text of the screen exists in English, with the same placeholders", () => {
  const { keys, app } = englishTexts();
  const used = new Set([...SRC.matchAll(/\b(bat_[a-z0-9_]+)\b/g)].map((m) => m[1]));
  // the state and announcement keys are built from a status ("bat_st_" + status): list them from the logic
  for (const s of ["running", "paused", "restoring", "done", "failed", "cancelled"]) used.add("bat_st_" + s);
  used.add("bat_st_paused_memory");
  used.delete("bat_st_");
  assert.ok(used.size > 50, "the page asks for many texts (" + used.size + ")");
  for (const k of used) {
    const text = keys[k];
    assert.ok(text !== undefined || app.includes(k + ":") || app.includes('"' + k + '"'), "no English text for " + k);
  }
  // the placeholders the code passes are in the English text
  const VARS = { bat_file_chosen: ["name"], bat_folder_chosen: ["path"], bat_found: ["n", "width"], bat_found_skips: ["long", "dupes"], bat_sample: ["text"], bat_est: ["time", "n", "tokens", "speed"], bat_floor: ["speed", "time"],
    bat_stream_off: ["reason"], bat_stream_on: ["pinned", "streamed", "layers", "pinned_mb", "streamed_mb", "ahead"], bat_progress: ["done", "total", "width"], bat_speed: ["v"], bat_left: ["time"], bat_file_out: ["path"],
    bat_restore_failed: ["why"], bat_ann_done: ["n"], bat_ann_progress: ["pct"] };
  for (const [k, vars] of Object.entries(VARS)) for (const v of vars) assert.ok((keys[k] || "").includes("{" + v + "}"), k + " has no {" + v + "}");
  for (const code of ["err_batch_busy", "err_batch_no_prompts", "err_batch_no_folder", "err_batch_source", "err_batch_unknown"]) {
    assert.ok(keys[code] || app.includes(code), "the error code has a text: " + code);
    assert.ok([MODRS, APIRS].some((s) => s.includes('"' + code + '"')), "the Rust side uses " + code);
  }
  for (const m of (MODRS + APIRS).matchAll(/coded\("(err_batch_[a-z_]+)"/g)) assert.ok(keys[m[1]] || app.includes(m[1]), "text for " + m[1]);
});

test("the width limit of the screen matches the Rust one", { skip: !MODRS }, () => {
  const m = MODRS.match(/pub const DEFAULT_WIDTH: usize = (\d+);/);
  assert.ok(m);
  assert.equal(L.DEFAULT_LIMITS.default_width, Number(m[1]));
  assert.equal(L.DEFAULT_LIMITS.max_width, 8, "the most slots the engine can have (parallel::MAX_SLOTS)");
});

test("the routes the page calls exist in Rust, owner only", { skip: !APIRS }, () => {
  for (const r of ["/jobs/batch", "/jobs/batch/models", "/jobs/batch/preview", "/jobs/batch/stream", "/jobs/batch/{id}", "/jobs/batch/{id}/pause", "/jobs/batch/{id}/resume", "/jobs/batch/{id}/cancel"]) assert.ok(APIRS.includes('.route("' + r + '"'), "route " + r);
  for (const p of ['api("/jobs/batch/models")', 'api("/jobs/batch/stream")', 'post("/jobs/batch/preview"', 'post("/jobs/batch", b)', '"/jobs/batch/" + S.run.id + "/" + what', '"/jobs/batch/" + id']) assert.ok(SRC.includes(p), "the page calls " + p);
  assert.equal((APIRS.match(/owner_only\(&headers\)\?;/g) || []).length, 9, "all nine handlers check the owner");
  assert.ok(/\("\/api\/jobs\/batch", OWNER\)/.test(LAN), "the class of the routes is OWNER in lan::ROUTE_CLASSES");
  assert.ok(/a56_stream_the_batch_job_routes_are_owner_only/.test(LAN), "and a test row says so");
});

test("page rules: real buttons, no HTML strings, no <section>, labelled fields", () => {
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(SRC), "no HTML strings");
  assert.ok(!/<section/.test(SRC.replace(/\/\/.*$/gm, "")), "a group is a div role=group (the page CSS hides every <section> that is not the screen shown)");
  assert.ok(/fieldset/.test(SRC) && /legend/.test(SRC), "the radio group is a fieldset");
  assert.ok(/announce\(/.test(SRC), "state changes go through announce()");
  assert.ok(/textContent/.test(SRC), "text goes in with textContent");
  for (const id of ["bat-model", "bat-text", "bat-name", "bat-max-tokens", "bat-width", "bat-stream-mode"]) assert.ok(new RegExp('for: "' + id + '"').test(SRC), "label for " + id);
});

test("wiring in the page and the server (checked when those files are in this folder)", { skip: !INDEX || !SERVER }, () => {
  assert.ok(/<div id="batch-screen"><\/div>/.test(INDEX), "the card has its place in the Customize screen");
  assert.ok(INDEX.indexOf('id="batch-screen"') > INDEX.indexOf('id="s-lora"'), "and it is inside the Customize section");
  assert.ok(/<script src="\/batchjob\.js"><\/script>/.test(INDEX));
  assert.ok(INDEX.indexOf('<script src="/batchjob.js">') > INDEX.indexOf('<script src="/distill.js">'), "after distill.js and lora.js: it chains the language change of that screen");
  assert.ok(/\.route\("\/batchjob\.js"/.test(SERVER) && /web!\("batchjob\.js"\)/.test(SERVER));
  assert.ok(/crate::batchjob::api::routes\(\)/.test(SERVER));
  assert.ok(/^mod batchjob;/m.test(MAINRS));
  assert.ok(/crate::batchjob::api::any_running\(\)/.test(COMPARE_API), "the comparison and the training-data job refuse to start while this job runs");
});
