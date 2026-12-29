// Tests of tools/perf-history.js with SYNTHETIC blocks made by the real tools/ci-report.js from a made-up compare.json.
// Run: node --test tools/perf-history.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const Module = require("module");
const { spawnSync } = require("child_process");
const R = require("./ci-report.js");
const C = require("./ci-compare.js");
const P = require("./perf-history.js");

const TOOL = path.join(__dirname, "perf-history.js");
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "perf-"));
const speed = (pre, gen, spread = 5) => ({
  status: "measured",
  prefill: { n: 5, ratio_of_medians_pct: pre, spread_pct: spread },
  generation: { n: 5, ratio_of_medians_pct: gen, spread_pct: 4 },
});

function block({ pre = 120, gen = 90, flags = ["AVX2"], platform = "linux", arch = "x64", commit = "a".repeat(40), run = "1", at = "2026-12-05T10:00:00Z", ci = true, notes = [], spread = 5 } = {}) {
  const d = tmp();
  const variants = [{ label: "Q4_K_M", file: "q.gguf", speed: speed(pre, gen, spread) }, { label: "F16", file: "f.gguf", speed: { status: "skipped" } }];
  fs.writeFileSync(path.join(d, "compare.json"), JSON.stringify({ schema: C.SCHEMA, suite: "dense", llama_cpp: { tag: "b13683" }, machine: { cpu_model: "Fake CPU", platform, arch, cpu_flags_present: flags }, conditions: { threads: 4 }, models: [{ id: "qwen3-0.6b", variants }], notes }));
  const env = ci ? { GITHUB_ACTIONS: "true", RUNNER_OS: "Linux", RUNNER_ARCH: arch, GITHUB_RUN_ID: run, GITHUB_SHA: commit, BURITI_CI_JOB_NAME: "j" } : {};
  const rep = R.buildReport(d, env);
  rep.generated_at = at;
  return R.renderBlock(rep).block;
}
const texts = (...b) => b.map((t, i) => ({ name: `p${i}.txt`, text: t }));
const older = () => block({ pre: 50, gen: 40, commit: "b".repeat(40), run: "1", at: "2026-12-01T00:00:00Z" });
const newer = (o = {}) => block({ pre: 120, gen: 90, run: "2", ...o });

const CASES = [
  ["classes", (m) => [["x64", "linux", ["AVX2"]], ["x64", "linux", ["AVX2", "AVX512F"]], ["x64", "linux", ["AVX2", "AVX512F", "AVX512_VNNI"]], ["arm64", "linux", ["NEON", "DOTPROD"]], ["arm64", "linux", ["NEON", "DOTPROD", "I8MM"]], ["arm64", "darwin", ["NEON", "I8MM"]]]
    .map(([arch, platform, f]) => m.processorClass({ arch, platform, cpu_flags_present: f })).join(","), "x86-avx2,x86-avx512,x86-avx512-vnni,arm64-dotprod,arm64-i8mm,apple-arm64"],
  ["one row per measured file", (m) => { const r = m.collect([], texts(newer())); return `${r.added.length}/${r.skipped}/${r.added[0].prefill_pct}/${r.added[0].generation_pct}`; }, "1/1/120/90"],
  ["the same block twice adds once", (m) => { const r = m.collect([], texts(newer(), newer())); return `${r.added.length}/${r.duplicates}`; }, "1/1"],
  ["already in the history", (m) => m.collect(P.collect([], texts(newer())).added, texts(newer())).added.length, 0],
  ["an edited block is refused", (m) => { const r = m.collect([], texts(newer().replace('"ratio_of_medians_pct": 120', '"ratio_of_medians_pct": 190'))); return `${r.added.length}/${r.rejected.length}`; }, "0/1"],
  ["a block not made by CI is refused", (m) => m.collect([], texts(newer({ ci: false }))).added.length, 0],
  ["only the newest commit is in the table", (m) => { const g = m.summarize(P.collect([], texts(older(), newer())).added).groups; return `${g.length}/${g[0].prefill.median}/${g[0].runs}`; }, "1/120/1"],
  ["diagnostic runs are left out", (m) => { const s = m.summarize(P.collect([], texts(newer({ notes: ["DIAGNOSTIC: the own engine ran with BURITI_DIAG=1 (x)"] }))).added); return `${s.groups.length}/${s.diagnostic}`; }, "0/1"],
  ["a wide spread is marked", (m) => m.summarize(P.collect([], texts(newer({ spread: 30 }))).added).groups[0].unreliable, true],
];
const failures = (m) => CASES.filter(([, f, want]) => { try { return f(m) !== want; } catch (_) { return true; } }).map((c) => c[0]);

test("every case", () => {
  for (const [name, f, want] of CASES) assert.strictEqual(f(P), want, name);
});

test("TEETH: planted bugs are caught by the case table", () => {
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
    ["VNNI ignored", 'f.has("AVX512_VNNI") ? "x86-avx512-vnni" : "x86-avx512"', '"x86-avx512"'],
    ["i8mm ignored", 'f.has("I8MM") ? "arm64-i8mm" : ', ""],
    ["generation from prefill", "generation_pct: pct(sp.generation)", "generation_pct: pct(sp.prefill)"],
    ["no de-duplication", "if (have.has(row.key)) { duplicates++; continue; }", ""],
    ["commits mixed", "r.commit === newest.commit && ", ""],
    ["diagnostic runs counted", "if (r.diagnostic && r.diagnostic.length) { diagnostic++; continue; }", ""],
    ["spread ignored", "r.prefill_spread_pct > 20 ||", "r.prefill_spread_pct > 2000 ||"],
    ["local blocks accepted", "S.readInputs(texts, { allowLocal })", "S.readInputs(texts, { allowLocal: true })"],
  ];
  for (const [name, from, to] of bugs) assert.notDeepStrictEqual(failures(plant(from, to)), [], "not caught: " + name);
});

test("the table is placed between the markers and the rest of the file is kept", () => {
  const first = P.place(null, "T1\n");
  assert.ok(first.includes(P.BEGIN) && first.includes("T1"));
  const again = P.place("before\n" + P.BEGIN + "\nold\n" + P.END + "\nafter\n", "T2\n");
  assert.ok(again.startsWith("before\n") && again.endsWith("\nafter\n") && again.includes("T2") && !again.includes("old"));
  assert.throws(() => P.place(P.BEGIN + " x", "T\n"), /marker/);
  assert.throws(() => P.parseHistory("{}\n"), /line 1/);
});

test("command line: add twice, then the table", () => {
  const d = tmp(), h = path.join(d, "h.jsonl"), f = path.join(d, "b.txt"), md = path.join(d, "t.md");
  fs.writeFileSync(f, newer());
  const run = (...a) => spawnSync(process.execPath, [TOOL, ...a, "--history", h], { encoding: "utf8" });
  assert.match(run("add", f).stdout, /1 row\(s\) added/);
  assert.match(run("add", f).stdout, /0 row\(s\) added, 1 already there/);
  assert.strictEqual(P.parseHistory(fs.readFileSync(h, "utf8")).length, 1);
  assert.strictEqual(run("table", "--write", md).status, 0);
  assert.match(fs.readFileSync(md, "utf8"), /\| x86-avx2 \| qwen3-0.6b \| Q4_K_M \| 120% \| 90% \| 1 \|/);
});
