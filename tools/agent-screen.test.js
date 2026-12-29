// Tests of the Agent screen (web/agent.js, A64): the pure logic, the texts and the wiring; no browser and no server. The scenarios take the logic object, so they
// also run against copies of the source with a bug planted on purpose. Run: node --test tools/agent-screen.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const rd = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = rd("web", "agent.js"), INDEX = rd("web", "index.html");
const RUST = ["mod", "api", "files", "toolbox", "model", "talk"].map((n) => rd("src", "agent", n + ".rs")).join("\n");
const load = (src) => { const m = { exports: {} }; new Function("module", src)(m); return m.exports; };
function englishKeys() {
  const en = require("./lib-i18n-en").english();
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json"); // before the lead merges the round
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in en)) en[k] = v;
  return en;
}
const LIM = { steps: { default: 8, min: 2, max: 30 }, minutes: { default: 15, min: 1, max: 120 }, tokens: { default: 8000, min: 500, max: 60000 }, tool_chars: { default: 4000, min: 500, max: 20000 } };

function offScenario(X) {
  const p = X.emptyPicks();
  assert.deepEqual([p.search, p.sheet, p.program, p.read, p.write, p.external], [false, false, false, false, false, []], "every tick is off at first");
}
function whyScenario(X) {
  const p = (o) => ({ ...X.emptyPicks(), ...o });
  assert.equal(X.whyNot("", p({ program: true }), false), "agent_why_goal");
  assert.equal(X.whyNot("x".repeat(4001), p({ program: true }), false), "agent_why_long");
  assert.equal(X.whyNot("x", p({}), false), "err_agent_no_tool");
  assert.equal(X.whyNot("x", p({ search: true }), false), "err_agent_need_index");
  assert.equal(X.whyNot("x", p({ sheet: true }), false), "err_agent_need_sheet");
  assert.equal(X.whyNot("x", p({ write: true }), false), "err_agent_need_folder");
  assert.equal(X.whyNot("x", p({ program: true }), true), "err_agent_busy");
  assert.equal(X.whyNot("x", p({ read: true, folder: "C:/x" }), false), "");
  assert.equal(X.whyNot("x", p({ external: ["a/b"] }), false), "");
}
function visibleScenario(X) {
  const cp = String.fromCodePoint;
  assert.equal(X.visible("a" + cp(0x202e) + "b"), "a[U+202E]b", "text that turns around is written out");
  assert.equal(X.visible("a" + cp(0x200b) + cp(0) + "b"), "a[U+200B][U+0000]b");
  assert.equal(X.visible("a\r\n\tb"), "a\n\tb");
}
function argsScenario(X) {
  const long = "y".repeat(5000);
  assert.deepEqual(X.argRows({ name: "a.txt", content: long, n: { k: 1 } }).map((r) => r[1].length > 4999 || r[1]), ["a.txt", true, '{\n "k": 1\n}'], "a question shows the whole arguments");
}
function newsScenario(X) {
  const run = (o) => ({ status: "running", steps: 1, pending: null, ...o });
  assert.equal(X.news(run({}), run({})), null, "nothing changed: nothing is announced again");
  assert.equal(X.news(run({}), run({ steps: 2 })).key, "agent_step");
  assert.equal(X.news(run({}), run({ status: "asking", pending: { call: 1, tool: "write_file", source: "" } })).key, "agent_ask_title");
  assert.equal(X.news(run({ status: "asking", pending: { call: 1 } }), run({ status: "asking", pending: { call: 1, left_secs: 3 } })), null);
  assert.equal(X.news(run({}), run({ status: "limit" })).key, "agent_st_limit");
}
function warnScenario(X) {
  const run = { entries: [{ kind: "note", note: "n" }, { kind: "answer", note: "unchecked", note2: "no file", more: ["other name"] }] };
  assert.deepEqual([X.warnings(run), X.warnings(null), X.warnings({ entries: [{ kind: "answer", note: "" }] })], [["unchecked", "no file", "other name"], [], []], "what the program knows about the answer is shown with it");
}
function bodyScenario(X) {
  const p = { ...X.emptyPicks(), program: true, folder: "C:/old", index: "i1" };
  const b = X.bodyOf(" go ", p, { steps: "99", tokens: "" }, LIM, false);
  assert.deepEqual([b.goal, b.steps, b.tokens, b.tools.folder, b.tools.index, b.review], ["go", 30, 8000, "", "", false], "an unticked tool sends no folder");
}
const ALL = { offScenario, whyScenario, visibleScenario, argsScenario, newsScenario, warnScenario, bodyScenario };
for (const [n, f] of Object.entries(ALL)) test(n, () => f(load(SRC)));

test("planted bugs are caught", () => {
  const plants = [
    ["offScenario", "search: false, index", "search: true, index"],
    ["whyScenario", "(p.read || p.write) && !p.folder", "p.read && !p.folder"],
    ["visibleScenario", "(c >= 0x2028 && c <= 0x202e)", "false"],
    ["argsScenario", 'typeof args[k] === "string" ? args[k]', 'typeof args[k] === "string" ? args[k].slice(0, 100)'],
    ["newsScenario", "pa.call !== pb.call", "true"],
    ["warnScenario", "[e.note, e.note2, ...(e.more || [])]).filter", "[e.note]).filter"],
    ["warnScenario", "...(e.more || [])]).filter", "]).filter"],
    ["bodyScenario", 'folder: p.read || p.write ? p.folder : ""', "folder: p.folder"],
  ];
  for (const [n, a, b] of plants) {
    assert.equal(SRC.split(a).length, 2, a);
    assert.throws(() => ALL[n](load(SRC.replace(a, b))), n + " did not catch: " + b);
  }
});

test("every key exists in English and the coded texts equal the server's", () => {
  const en = englishKeys(), X = load(SRC);
  const used = new Set([...SRC.matchAll(/"((?:err_)?agent_[a-z_]+)"/g)].map((m) => m[1]).filter((k) => !k.endsWith("_")));
  for (const s of ["running", "asking", "done", "stopped", "limit", "failed"]) used.add(X.statusKey({ status: s }));
  for (const s of ["running", "ok", "failed", "refused", "no_answer", "not_run"]) used.add(X.outcomeKey(s));
  for (const s of ["ok", "problem", "unclear"]) used.add(X.reviewKey(s));
  for (const k of Object.keys(LIM)) used.add("agent_n_" + k);
  for (const m of RUST.matchAll(/coded\(\s*"(err_agent_[a-z_]+)"/g)) used.add(m[1]);
  for (const k of used) assert.ok(en[k], "no English text for " + k);
  for (const m of RUST.matchAll(/coded\(\s*"(err_agent_[a-z_]+)",\s*&\[\],\s*"([^"]+)"/g)) assert.equal(en[m[1]], m[2], m[1]);
  for (const k of Object.keys(en)) if (/^(err_)?agent_/.test(k)) assert.ok(used.has(k), "a text that nothing uses: " + k);
});

test("the names and limits of the server are the ones of the page", () => {
  const X = load(SRC);
  for (const n of Object.keys(X.TOOL_KEYS)) assert.ok(rd("src", "agent", "toolbox.rs").includes('"' + n + '"'), n);
  assert.ok(RUST.includes("MAX_GOAL_CHARS: usize = 4_000") && X.GOAL_CHARS === 4000);
  for (const r of ["/agent", "/agent/run", "/agent/run/stop", "/agent/run/answer", "/agent/log"]) assert.ok(RUST.includes('.route("' + r + '"') && SRC.includes('"' + r + '"'), r);
});

test("wiring and accessibility", () => {
  assert.ok(INDEX.includes('<script src="/agent.js"></script>') && INDEX.includes('<div id="agent-screen"></div>') && INDEX.includes("agentRelang()"));
  assert.ok(rd("src", "server.rs").includes('.route("/agent.js"') && rd("src", "server.rs").includes("crate::agent::api::routes()") && rd("src", "webdev.rs").includes('"agent.js"'));
  assert.ok(rd("src", "lan.rs").includes('("/api/agent", OWNER)'), "the gate refuses the network");
  assert.ok(!/innerHTML|insertAdjacentHTML|h\("section"|h\("div", \{[^}]*onclick/.test(SRC), "text only, real buttons, no section inside a screen");
  assert.ok(!/localStorage|sessionStorage/.test(SRC), "the ticks are not stored");
});
