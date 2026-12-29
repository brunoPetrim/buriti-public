// Tests of tools/compare-verdict.js on saved logs (tools/fixtures/verdict/, from real runs of 2026-12, paths removed) and made-up ones.
// No model and no llama.cpp. The planted-bug test compiles a changed copy of the module and requires the same case table to fail.
// Run: node --test tools/compare-verdict.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const Module = require("module");
const { spawnSync } = require("child_process");

const TOOL = path.join(__dirname, "compare-verdict.js");
const V = require("./compare-verdict.js");
const fx = (n) => fs.readFileSync(path.join(__dirname, "fixtures", "verdict", n), "utf8");

// a made-up log: every part good unless an option says otherwise
function log({ identical = 11, chatIds = "IDENTICOS", row = {}, llamaTokens = 5, extra = "" } = {}) {
  const r = { top1: "True", order: "True", max: "0,0010", mean: "0,0005", ...row };
  const L = [`Tokenizacao identica em ${identical} de 11 textos`];
  for (let c = 0; c < 3; c++) L.push(`conversa ${c}: prompt de chat IDENTICO`, `conversa ${c}: ids do prompt ${chatIds} (9 tokens)`);
  L.push("=== x (x.gguf)", "");
  for (let t = 1; t <= 4; t++) L.push(`t${t}  5  ${t === 1 ? llamaTokens : 5}  ${r.top1}  ${r.order}  ${r.max}  ${r.mean}`);
  if (extra) L.push(extra);
  return L.join("\r\n");
}

function dumpFolder(ownShift, llamaShift) {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "verdict-"));
  const top = (s) => "IDS 1,2,3\r\n" + [[10, -0.5], [11, -1.5], [12, -2.5]].map(([id, lp], i) => `TOP ${id} ${lp - (i ? s : 0)}`).join("\r\n") + "\r\n";
  for (let t = 1; t <= 4; t++) {
    const w = (n, s) => fs.writeFileSync(path.join(d, n), String.fromCharCode(0xfeff) + top(s));
    w(`buriti_q_t${t}.txt`, ownShift); w(`llama_q_t${t}.txt`, llamaShift); w(`llama_q-float_t${t}.txt`, 0); w(`buriti_q-float_t${t}.txt`, ownShift);
  }
  return d;
}

// [name, function of the module, expected]
const CASES = [
  ["real Qwen 0.5B Q4_K_M", (m) => m.judge(fx("qwen-q4.log")).status, "noise"],
  ["real Nanbeige Q8_0: one top-1 flip", (m) => m.judge(fx("nanbeige-q8-full.log")).status, "undecided"],
  ["real Bolt: chat prompt differs", (m) => m.judge(fx("bolt-template.log")).status, "mismatch"],
  ["real Bolt: logits alone", (m) => m.judge(fx("bolt-template.log")).parts.logits.status, "undecided"],
  ["all equal", (m) => m.judge(log()).status, "same"],
  ["a token id differs", (m) => m.judge(log({ identical: 10 })).status, "mismatch"],
  ["llama.cpp added a BOS", (m) => m.judge(log({ llamaTokens: 6 })).status, "incomplete"],
  ["a mismatch wins over missing data", (m) => m.judge(log({ identical: 10, llamaTokens: 6 })).status, "mismatch"],
  ["float: just above the strict bar", (m) => m.judge(log({ row: { max: "0,0100", mean: "0,0050" } }), { float: true }).status, "noise"],
  ["float: mean 0.05", (m) => m.judge(log({ row: { max: "0,2000", mean: "0,0500" } }), { float: true }).status, "mismatch"],
  ["quantised: mean 0.9", (m) => m.judge(log({ row: { max: "2,0", mean: "0,9" } })).status, "mismatch"],
  ["error in the log", (m) => m.judge(log({ extra: "ERROR: the server did not start" })).status, "incomplete"],
  ["float ref: equal errors", (m) => m.judge(log({ row: { mean: "0,3", max: "0,5" } }), { tag: "x", floatErrors: m.errorsAgainstFloat(dumpFolder(0.3, 0.3), "q", "q-float") }).status, "noise"],
  ["float ref: own much further", (m) => m.judge(log({ row: { mean: "0,3", max: "0,5" } }), { tag: "x", floatErrors: m.errorsAgainstFloat(dumpFolder(0.6, 0.1), "q", "q-float") }).status, "mismatch"],
  ["float ref: missing dumps", (m) => m.judge(log({ row: { mean: "0,3", max: "0,5" } }), { floatErrors: m.errorsAgainstFloat(os.tmpdir(), "nothing", "none") }).status, "incomplete"],
];
const failures = (m) => CASES.filter(([, f, want]) => { try { return f(m) !== want; } catch (_) { return true; } }).map((c) => c[0]);

test("every case gives its verdict", () => {
  for (const [name, f, want] of CASES) assert.strictEqual(f(V), want, name);
});

test("the log is parsed: rows, decimal comma, the diagnostic section is not the one judged", () => {
  const l = V.parseLog(fx("nanbeige-q8.log"));
  assert.strictEqual(l.sections.length, 2);
  assert.strictEqual(V.primarySection(l).tag, "nanbeige-q8fa");
  assert.strictEqual(l.sections[0].rows[0].mean, 0.1193);
  assert.strictEqual(V.judge("").status, "incomplete");
});

test("float files are recognised by name", () => {
  for (const n of ["qwen2.5-0.5b-instruct-fp16.gguf", "x-F16.gguf", "gemma-bf16.gguf"]) assert.ok(V.isFloatName(n), n);
  for (const n of ["x-Q4_K_M.gguf", "f16x-Q8_0.gguf"]) assert.ok(!V.isFloatName(n), n);
});

test("TEETH: planted bugs in the verdict logic are caught by the case table", () => {
  const src = fs.readFileSync(TOOL, "utf8");
  const plant = (from, to) => {
    assert.ok(src.includes(from), "the text to plant is gone: " + from);
    const m = new Module(TOOL, module);
    m.filename = TOOL;
    m.paths = Module._nodeModulePaths(__dirname);
    m._compile(src.replace(from, () => to), TOOL);
    return m.exports;
  };
  const bugs = [
    ["chat ids ignored", 'if (differ) return { status: "mismatch"', 'if (false) return { status: "mismatch"'],
    ["token ids ignored", "if (t.identical < t.total || log.textDiffs.length)", "if (false)"],
    ["top-1 not required", "if (allTop1 && mean <= TH.QUANT_MEAN)", "if (mean <= TH.QUANT_MEAN)"],
    ["looser quantised bar", "QUANT_MEAN: 0.25,", "QUANT_MEAN: 0.5,"],
    ["looser strict bar", "STRICT_MAX: 0.0035,", "STRICT_MAX: 0.035,"],
    ["looser float bar", "FLOAT_ROUNDING_MEAN: 0.02,", "FLOAT_ROUNDING_MEAN: 0.2,"],
    ["BOS not checked", "if (other.length) return", "if (false) return"],
    ["any error ratio accepted", "RATIO: 1.25,", "RATIO: 100,"],
    ["decimal comma not read", '.replace(",", ".")', ""],
    ["incomplete worse than mismatch", "incomplete: 3, mismatch: 4", "incomplete: 4, mismatch: 3"],
    ["errors in the log ignored", "if (log.errors.length &&", "if (false &&"],
  ];
  for (const [name, from, to] of bugs) assert.notDeepStrictEqual(failures(plant(from, to)), [], "not caught: " + name);
});

test("command line: exit codes and the thresholds in the output", () => {
  const run = (...a) => spawnSync(process.execPath, [TOOL, ...a], { encoding: "utf8" });
  const f = (n) => path.join(__dirname, "fixtures", "verdict", n);
  const ok = run("--log", f("qwen-q4.log"), "--model", "qwen-q4_k_m.gguf");
  assert.strictEqual(ok.status, 0, ok.stdout + ok.stderr);
  assert.match(ok.stdout, /VERDICT: WITHIN QUANTISATION NOISE/);
  assert.match(ok.stdout, /Thresholds \(quantised file\)/);
  assert.strictEqual(run("--log", f("bolt-template.log"), "--kind", "quant").status, 1);
  assert.strictEqual(run("--log", f("nanbeige-q8.log"), "--kind", "quant", "--no-chat").status, 3, "no tokenizer lines in that log");
  assert.strictEqual(run("--log", f("qwen-q4.log")).status, 4);
});
