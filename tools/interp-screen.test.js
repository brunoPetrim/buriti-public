// Tests of the program screen (web/interp.js, ROADMAP 88) and of the relevance check of the document search (web/search.js, ROADMAP 29): the pure logic and the
// wiring, no browser and no server. The scenarios take the logic object, so they also run against copies of the source with a bug planted on purpose: every
// planted bug must make its scenario fail. Run: node --test tools/interp-screen.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const rd = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = rd("web", "interp.js"), SEARCH = rd("web", "search.js"), SHEETS = rd("web", "sheets.js"), INDEX = rd("web", "index.html");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
// the pure block of search.js, between its markers
function loadSearch(src) {
  const end = "// ---- end of pure part", a = src.indexOf("// ---- pure part"), b = src.indexOf(end);
  assert.ok(a >= 0 && b > a, "the pure block markers are missing from web/search.js");
  const box = {};
  vm.runInNewContext(src.slice(a, b) + "\nthis.state = srchRrState; this.pick = srchRrPick; this.fields = srchRrFields; this.notes = srchRrNotes;", box);
  return { state: box.state, pick: box.pick, fields: (...x) => JSON.parse(JSON.stringify(box.fields(...x))), notes: (r) => JSON.parse(JSON.stringify(box.notes(r))) };
}
function englishKeys() {
  const en = require("./lib-i18n-en").english();
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json"); // before the lead merges the round
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in en)) en[k] = v;
  return en;
}
const coded = (code) => JSON.stringify({ code, args: [], en: "x" });

// ------------------------------------------------------------------------------------------------ the program screen
function whyScenario(X) {
  const info = { id: "1" };
  assert.equal(X.whyNotAsk({ info, question: "q", busy: "" }), "");
  assert.equal(X.whyNotAsk({ info, question: "q", busy: "ipr_working_ask" }), "sheet_why_busy");
  assert.equal(X.whyNotAsk({ info: null, question: "q", busy: "" }), "ipr_why_table");
  assert.equal(X.whyNotAsk({ info, question: "  ", busy: "" }), "sheet_why_question");
  assert.equal(X.whyNotAsk({ info, question: "x".repeat(1000), busy: "" }), "");
  assert.equal(X.whyNotAsk({ info, question: "x".repeat(1001), busy: "" }), "sheet_why_long");
  assert.equal(X.whyNotRun({ info, code: "print(1);", busy: "" }), "");
  assert.equal(X.whyNotRun({ info: null, code: "print(1);", busy: "" }), "ipr_why_table");
  assert.equal(X.whyNotRun({ info, code: " \n", busy: "" }), "ipr_why_code");
  assert.equal(X.whyNotRun({ info, code: "é".repeat(8192), busy: "" }), "", "exactly 16 KB");
  assert.equal(X.whyNotRun({ info, code: "é".repeat(8193), busy: "" }), "ipr_why_code_long", "the limit is in bytes, like the server's");
  assert.equal(X.whyNotPaste("a,b\n1,2", ""), "");
  assert.equal(X.whyNotPaste(" ", ""), "ipr_why_paste");
  assert.equal(X.whyNotPaste("a", "ipr_opening"), "sheet_why_busy");
  assert.equal(X.whyNotPaste("x".repeat(X.MAX_FILE_BYTES + 1), ""), "err_sheet_big");
}
function viewScenario(X) {
  assert.equal(X.viewOf(null), null);
  const good = X.viewOf({ ok: true, code: "print(1);", output: "1\n", result: null, attempts: [{ code: "a", error: "e" }], floats: ["Price"] });
  assert.deepEqual(good, { ran: "print(1);", attempts: [{ code: "a", error: "e" }], floats: ["Price"], kind: "ok", error: "", output: "1\n", result: "" });
  assert.equal(X.viewOf({ ok: true, output: "", result: "3" }, "1 + 2").kind, "ok", "the value of the last line is a result");
  assert.equal(X.viewOf({ ok: true, output: " \n", result: null }, "x").kind, "silent");
  const bad = X.viewOf({ ok: false, code: "oops", output: "leftover", error: coded("err_interp_syntax") });
  assert.deepEqual([bad.kind, bad.output, bad.ran], ["fail", "", "oops"], "a program that failed never shows a result");
  assert.ok(bad.error.includes("err_interp_syntax"));
}
function staleScenario(X) {
  const v = X.viewOf({ ok: true, output: "1" }, "print(1);");
  assert.equal(X.isStale(v, "print(1);\n"), false, "spaces at the end change nothing");
  assert.equal(X.isStale(v, "print(2);"), true, "the result belongs to the program before the change");
  assert.equal(X.isStale(null, "print(2);"), false);
}
function floatScenario(X) {
  const of = (o) => X.showFloats(X.viewOf(o, "x"));
  assert.equal(of({ ok: true, output: "1.5", floats: ["Price"] }), true);
  assert.equal(of({ ok: true, output: "1", floats: [] }), false);
  assert.equal(of({ ok: false, error: "e", floats: ["Price"] }), false, "no number, no note about numbers");
}
function goneScenario(X) {
  assert.equal(X.tableGone(coded("err_sheet_unknown")), true);
  assert.equal(X.tableGone(coded("err_interp_runtime")), false);
  assert.equal(X.tableGone("plain text"), false);
  assert.equal(X.brief(" a\n b ", 10), "a b");
  assert.equal(X.brief("x".repeat(20), 5), "xxxxx...");
}

test("the program screen: why a button is off, what a reply means, changed programs, decimals", () => {
  const L = load(SRC);
  for (const s of [whyScenario, viewScenario, staleScenario, floatScenario, goneScenario]) s(L);
});

test("planted bugs of the program screen are caught", () => {
  const plants = [
    ["if (st.busy) return \"sheet_why_busy\";\n    if (!st.info) return \"ipr_why_table\";\n    const q", "if (!st.info) return \"ipr_why_table\";\n    const q", whyScenario],
    ["bytesOf(st.code) > MAX_CODE_BYTES", "st.code.length > MAX_CODE_BYTES", whyScenario],
    ["q.length > MAX_QUESTION_CHARS", "q.length >= MAX_QUESTION_CHARS", whyScenario],
    ["error: String(res.error || \"\"), output: \"\"", "error: String(res.error || \"\"), output: res.output", viewScenario],
    ["output.trim() || result.trim() ?", "output.trim() ?", viewScenario],
    ["!!view && view.ran.trim() !==", "!!view && view.ran.trim() ===", staleScenario],
    ["view.kind === \"ok\" && view.floats", "view.floats", floatScenario],
    ["=== \"err_sheet_unknown\"", "!== \"\"", goneScenario],
  ];
  for (const [from, to, scenario] of plants) {
    assert.equal(SRC.split(from).length, 2, "the plant finds its line: " + from);
    assert.throws(() => scenario(load(SRC.replace(from, () => to))), undefined, "not caught: " + to);
  }
});

// ------------------------------------------------------------------------------------------------ the relevance check
const own = (o) => Object.assign({ file: "a.gguf", installed: true, fits: true, engine_ready: true, usable: true }, o);
function rrStateScenario(X) {
  assert.equal(X.state([], ""), "none");
  assert.equal(X.state([own({ installed: false, usable: false })], ""), "none", "a catalog entry that is not installed does not count");
  assert.equal(X.state([own()], ""), "off", "off until the person turns it on");
  assert.equal(X.state([own()], "a.gguf"), "on");
  assert.equal(X.state([own()], "b.gguf"), "gone");
  assert.equal(X.state([own({ fits: false })], "a.gguf"), "memory");
  assert.equal(X.state([own({ engine_ready: false })], "a.gguf"), "engine");
  assert.equal(X.pick([own({ usable: false }), own({ file: "b.gguf" })]), "b.gguf", "the first one that can run now");
  assert.equal(X.pick([own({ usable: false })]), "a.gguf");
  assert.equal(X.pick([own({ installed: false })]), "");
  assert.equal(X.pick(undefined), "");
}
function rrFieldsScenario(X) {
  assert.deepEqual(X.fields("", true), {}, "off: the request is the same as before");
  assert.deepEqual(X.fields("a.gguf", true), { rerank: true, rerank_cut: true, rerank_model: "a.gguf", rerank_if_fresh: true });
  assert.deepEqual(X.fields("a.gguf", false), { rerank: true, rerank_cut: true, rerank_model: "a.gguf" });
}
function rrNotesScenario(X) {
  assert.deepEqual(X.notes({ sources: [] }), [], "no check was asked");
  assert.deepEqual(X.notes({ rerank: "applied", rerank_dropped: 17, sources: [{}] }), [["search_rerank_dropped", { n: 17 }]]);
  assert.deepEqual(X.notes({ rerank: "applied", rerank_dropped: 0, sources: [{}] }), []);
  assert.deepEqual(X.notes({ rerank: "applied", rerank_dropped: 20, sources: [] }).map((x) => x[0]), ["search_rerank_dropped", "srch_rr_nothing"], "nothing relevant is said clearly");
  for (const [code, key] of [["rerank_missing", "srch_rr_no_model"], ["rerank_engine_missing", "srch_rr_no_engine"], ["rerank_memory", "srch_rr_no_memory"], ["rerank_failed", "srch_rr_no_failed"], ["stale", "srch_rr_no_failed"]])
    assert.deepEqual(X.notes({ rerank: code, sources: [{}] }).map((x) => x[0]), [key, "srch_rr_not_run"], code);
}

test("the relevance check: its states, the request and the notes", () => {
  const X = loadSearch(SEARCH);
  for (const s of [rrStateScenario, rrFieldsScenario, rrNotesScenario]) s(X);
});

test("planted bugs of the relevance check are caught", () => {
  const plants = [
    ["if (!file) return {};", "", rrFieldsScenario],
    ["first ? { rerank_if_fresh: true } : {}", "{ rerank_if_fresh: true }", rrFieldsScenario],
    ["return e.fits ? \"on\" : \"memory\";", "return \"on\";", rrStateScenario],
    ["inst.find((x) => x.usable) || inst[0]", "inst[0]", rrStateScenario],
    ["if (r.rerank_dropped > 0)", "if (r.rerank_dropped > 99)", rrNotesScenario],
    ["if (!(r.sources || []).length) out.push([\"srch_rr_nothing\", {}]);", "", rrNotesScenario],
    ["if (r.rerank !== \"applied\") {", "if (false) {", rrNotesScenario],
  ];
  for (const [from, to, scenario] of plants) {
    assert.equal(SEARCH.split(from).length, 2, "the plant finds its line: " + from);
    assert.throws(() => scenario(loadSearch(SEARCH.replace(from, () => to))), undefined, "not caught: " + from);
  }
});

// searchFor and searchNotes themselves, with a fake server: the slow check must run once, after the update of an index that is out of date
function flow(replies, rr, updateFails) {
  const cut = (from, to) => { const a = SEARCH.indexOf(from), b = SEARCH.indexOf(to, a); assert.ok(a >= 0 && b > a, from); return SEARCH.slice(a, b); };
  const pure = cut("// ---- pure part", "// ---- end of pure part");
  const body = cut("// \x60first\x60: with the relevance check on", "const searchSources");
  const sent = [], said = [], signal = { aborted: false };
  const box = {
    SEARCH: { id: "ix" }, SRCH_N: "0", SRCH_RR: rr, CHAT_CTL: { signal }, console: { warn() {} }, setTimeout, srchSleep: () => Promise.resolve(),
    t: (k) => k, fmt: (s, o) => s + JSON.stringify(o), tm: (x) => x,
    post: async (p, b, s) => {
      if (p.endsWith("/update")) { if (updateFails) throw new Error("no"); return {}; }
      sent.push({ body: JSON.parse(JSON.stringify(b)), signal: s });
      return { json: async () => replies.shift() };
    },
    api: async () => ({ json: async () => ({ job: { id: "ix", state: "done" } }) }),
  };
  vm.runInNewContext(pure + body + "\nthis.go = searchFor; this.noteText = searchNotes;", box);
  return { sent, said, signal, notes: box.noteText, go: () => box.go("what is the total?", 5, (s) => said.push(s)) };
}
test("a question with the check on: one slow pass, after the update, and Stop reaches it", async () => {
  const done = { rerank: "applied", rerank_dropped: 3, sources: [{ file: "a.md", score: 0.5 }], stale: null };
  let f = flow([{ rerank: "stale", stale: { changed: 1 }, sources: [{ file: "a.md" }] }, done], "a.gguf");
  assert.equal(await f.go(), done);
  assert.deepEqual(f.sent.map((x) => x.body.rerank_if_fresh || false), [true, false]);
  assert.ok(f.sent.every((x) => x.body.rerank_cut && x.signal === f.signal), "the cut is asked and the Stop button reaches the request");
  assert.deepEqual(f.said, ["srch_rr_running", "srch_updating", "srch_rr_running"], "the person is told that it is slow");
  // the update failed: the check still has to run on the last index
  f = flow([{ rerank: "stale", stale: { changed: 1 }, sources: [] }, done], "a.gguf", true);
  assert.equal(await f.go(), done);
  // a fresh index: one request
  f = flow([done], "a.gguf");
  await f.go();
  assert.equal(f.sent.length, 1);
  // off: the request of before
  f = flow([{ sources: [], stale: null }], "");
  const r = await f.go();
  assert.deepEqual(f.sent[0].body, { question: "what is the total?", used_tokens: 5, passages: 0 });
  assert.deepEqual(f.said, ["srch_searching"]);
  assert.equal(f.notes(r), "srch_note_nothing");
  // the notes with the check on: the count, the honest text about the scores, and no second sentence about "nothing"
  assert.ok(f.notes(done).includes('search_rerank_dropped{"n":3}') && f.notes(done).includes("srch_rr_scores") && !f.notes(done).includes("srch_note_scores"));
  const none = f.notes({ rerank: "applied", rerank_dropped: 20, sources: [] });
  assert.ok(none.includes("srch_rr_nothing") && !none.includes("srch_note_nothing"));
});

// ------------------------------------------------------------------------------------------------ texts and wiring
test("every text exists in English and says what was measured", () => {
  const en = englishKeys(), used = new Set();
  for (const src of [SRC, SEARCH, SHEETS]) for (const m of src.matchAll(/"((?:ipr|srch_rr|search_rerank)_[a-z_]+)"/g)) used.add(m[1]);
  assert.ok(used.size > 45, "the scan found the keys: " + used.size);
  used.delete("srch_rr_"); // (a prefix, not a key)
  for (const k of used) assert.ok(en[k], "no English text: " + k);
  assert.match(en.srch_rr_cost, /55 to 90 seconds/);
  assert.match(en.srch_rr_measured, /15 of the 16/);
  assert.match(en.srch_rr_measured, /English/);
  assert.match(en.srch_rr_none, /Nothing is downloaded/);
  assert.match(en.ipr_meaning, /not proof/);
  assert.match(en.ipr_floats, /floating-point/);
  for (const k of ["err_interp_silent", "err_interp_no_table", "err_interp_ask_timeout"]) assert.ok(en[k] && rd("src", "interp", "ask.rs").includes('"' + k + '"'), k);
});

test("the wiring: script, route, development list, the button of the spreadsheet panel, the box of the search window", () => {
  assert.ok(INDEX.indexOf('<script src="/interp.js"></script>') > INDEX.indexOf('<script src="/sheets.js"></script>'));
  assert.ok(INDEX.includes("interpRelang()") && INDEX.includes('<div id="srch-rr" class="card" role="group"'));
  assert.ok(rd("src", "server.rs").includes('.route("/interp.js"') && rd("src", "webdev.rs").includes('"interp.js"'));
  assert.ok(SHEETS.includes("window.interpOpen(S.info)"));
  assert.ok(SEARCH.includes('localStorage.setItem("buriti-search-rerank"'), "kept with the other search choices");
  assert.ok(!/catalog\/download/.test(SEARCH.slice(SEARCH.indexOf("function renderRerank"), SEARCH.indexOf("let srchTick"))), "the check never downloads a model");
});

test("the page rules: no section, no HTML from text, real buttons, limits equal to the server's", () => {
  assert.ok(!/<section|h\("section"/.test(SRC) && !/innerHTML|insertAdjacentHTML/.test(SRC));
  assert.ok(!/<div[^>]*onclick/.test(SRC));
  assert.ok(SRC.includes('h("label", { for: "ip-q"') && SRC.includes('h("label", { for: "ip-code"') && SRC.includes('h("label", { for: "ip-paste"'));
  const L = load(SRC);
  assert.ok(rd("src", "interp", "mod.rs").includes("max_code_bytes: 16 << 10") && L.MAX_CODE_BYTES === 16 << 10);
  assert.ok(rd("src", "sheets", "ask.rs").includes("MAX_QUESTION_CHARS: usize = " + L.MAX_QUESTION_CHARS));
  assert.ok(rd("src", "sheets", "mod.rs").includes("MAX_FILE_BYTES: usize = 10 * 1024 * 1024") && L.MAX_FILE_BYTES === 10 * 1024 * 1024);
});
