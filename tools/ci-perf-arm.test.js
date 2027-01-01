// Tests of tools/ci-perf-arm.js (the analysis and the report section of the manual perf-arm workflow). Run: node --test tools/ci-perf-arm.test.js
// Nothing is downloaded or run: the numbers are synthetic and say so. Self-contained (the workflow runs it in the public repository).
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const P = require("./ci-perf-arm.js");
const R = require("./ci-report.js");

// a synthetic bench_repack log in the format of the ignored test (src/native/neon_repack.rs): real-looking lines, `scale` times the base rates;
// `emulated` = the header and the suffix the test prints on a CPU that is not ARM64 (never speed rows)
function benchLog(scale, emulated) {
  const L = [emulated ? "bench_repack: EMULATED INSTRUCTIONS on this CPU: the rates below are NOT speed, they only prove the code runs" : "bench_repack: REAL ARM64 INSTRUCTIONS (32 groups of 8 rows x 4096 columns, best of 7 rounds of 3 pass(es), 1 thread)"];
  let v = 4;
  for (const kind of ["Q4K", "Q6K", "Q8_0", "Q5_0"]) {
    for (const n of [1, 4, 8]) {
      for (const label of ["plain sdot", "plain legacy vmull", "repacked sdot"]) {
        v += 0.37;
        const rate = label === "repacked sdot" ? v * scale : v;
        L.push(`${kind} x${n} ${label}: ${rate.toFixed(2)} Gmac/s ${(rate / v).toFixed(2)}x of plain sdot${emulated ? "  [EMULATED, not speed]" : ""}`);
      }
    }
  }
  return L.join("\n") + "\n";
}
const makeDir = () => fs.mkdtempSync(path.join(os.tmpdir(), "perf-arm-test-"));
const ENV = { GITHUB_ACTIONS: "true" };

// ------------------------------------------------------------------ the verdict rules
test("judge: a clear and consistent gain is a win, the mirror image is a loss, a small one is no change", () => {
  assert.strictEqual(P.judge([5, 6, 4, 5, 7], 1.5).verdict, "win");
  assert.strictEqual(P.judge([-5, -6, -4, -5, -7], 1.5).verdict, "loss");
  assert.strictEqual(P.judge([1, 0.5, 1.2, 0.8, 1], 1.5).verdict, "no change");
  assert.strictEqual(P.judge([5, 6, 4], 1.5).verdict, "too few rounds");
  assert.strictEqual(P.judge([5, 6, 4, 5, 7], null).verdict, "no noise estimate");
});

test("judge has teeth: the borderline cases are on the right side of each rule", () => {
  // the median is 3.0 and the threshold 3: a win; 2.9 is not
  assert.strictEqual(P.judge([3, 3, 3, 3, 3], 1.5).verdict, "win");
  assert.strictEqual(P.judge([2.9, 2.9, 2.9, 2.9, 2.9], 1.5).verdict, "no change");
  // a big median but one round in the wrong direction out of 5: 4 of 5 = 80% is enough, 3 of 5 is not
  assert.strictEqual(P.judge([9, 9, 9, 9, -1], 1.5).verdict, "win");
  assert.strictEqual(P.judge([9, 9, 9, -1, -1], 1.5).verdict, "no change");
  // the noise of the job raises the bar: 4% against noise 4 needs 6%
  assert.strictEqual(P.judge([4, 4, 4, 4, 4], 4).verdict, "no change");
  assert.strictEqual(P.judge([6.5, 6.5, 6.5, 6.5, 6.5], 4).verdict, "win");
  // the noise floor: a quiet A/A pair does not lower the bar below 3%
  assert.strictEqual(P.noisePct([0.1, -0.1, 0, 0.1, 0]), P.NOISE_FLOOR_PCT);
  assert.strictEqual(P.noisePct([4, -4, 0, 2, -2]), 4);
  assert.strictEqual(P.noisePct([]), null);
});

test("gainsPct pairs the rounds by number and skips a round missing or zero on either side", () => {
  const base = [{ round: 1, own_pp: 100, own_tg: 10 }, { round: 2, own_pp: 100, own_tg: null }, { round: 3, own_pp: 0, own_tg: 10 }, { round: 4, own_pp: 50, own_tg: 5 }];
  const cand = [{ round: 1, own_pp: 110, own_tg: 12 }, { round: 2, own_pp: 90, own_tg: 6 }, { round: 3, own_pp: 100, own_tg: 11 }, { round: 5, own_pp: 1, own_tg: 1 }];
  const g = P.gainsPct(cand, base, "prefill");
  assert.strictEqual(g.length, 2);
  assert.ok(Math.abs(g[0] - 10) < 1e-9 && Math.abs(g[1] + 10) < 1e-9);
  assert.strictEqual(P.gainsPct(cand, base, "generation").length, 2);
});

// ------------------------------------------------------------------ the analysis on synthetic raw numbers
const NROUNDS = 6;
// a configuration whose speed is `pp`/`tg` times a small deterministic wobble (percent, the same for every configuration of a round so that
// the paired gain is exactly the factor)
function cfg(id, ppf, tgf, extra) {
  const rounds = [];
  for (let r = 1; r <= NROUNDS; r++) rounds.push({ round: r, own_pp: 100 * ppf * (1 + 0.1 * r), own_tg: 20 * tgf * (1 + 0.05 * r), prompt_tokens: 560 });
  return Object.assign({ id, status: "ok", rounds, text: " red, green and blue." }, extra || {});
}
function raw(over) {
  const llama = [];
  for (let r = 1; r <= NROUNDS; r++) llama.push({ round: r, ok: true, pp: 100 * (1 + 0.1 * r), tg: 20 * (1 + 0.05 * r) });
  const base = {
    schema: P.SCHEMA, model: "qwen2.5-0.5b Q4_K_M", rounds: NROUNDS, threads: 4, machine: { platform: "linux", arch: "arm64" }, llama_cpp: { tag: "b13683", sha256_verified: true },
    conditions: "synthetic", llama_rounds: llama, diag: { baseline: ["[native] diag: Q4K: 1.0 ms"] }, notes: [],
    configs: [cfg("baseline", 1, 1), cfg("baseline_b", 1.004, 0.996), cfg("baseline_dotprod", 1, 1), cfg("prefetch1", 1, 1.02, { switches_line: "[native] experimental switches ON: prefetch 1" }), cfg("spin50", 1, 1.15, { switches_line: "x" }), cfg("ilp", 1, 1.1, { switches_line: "x" })],
  };
  return Object.assign(base, over || {});
}
const byId = (a, id) => a.candidates.find((c) => c.id === id);

test("analyze: a real gain is a win, a small one is no change, an unrun candidate is 'not run'", () => {
  const a = P.analyze(raw());
  assert.strictEqual(byId(a, "spin50").verdict, "win");
  assert.strictEqual(byId(a, "ilp").verdict, "win");
  assert.strictEqual(byId(a, "prefetch1").verdict, "no change");
  assert.strictEqual(byId(a, "m1tile").status, "not run");
  assert.ok(a.noise_pct.generation !== null && a.noise_pct.generation < 3);
  assert.ok(Math.abs(byId(a, "spin50").generation.median_gain_pct - 15) < 0.2);
  // the ratio against llama.cpp is in the rows
  assert.ok(byId(a, "spin50").generation.ratio_vs_llama.candidate.median_pct > byId(a, "spin50").generation.ratio_vs_llama.base.median_pct);
});

test("analyze: a candidate that changes the answer is WRONG ANSWER whatever its speed; kvq8 is informational", () => {
  const r = raw();
  r.configs.find((c) => c.id === "spin50").text = " red, green and BLUE!";
  r.configs.push(cfg("kvq8", 1, 1.3, { text: "different" }));
  const a = P.analyze(r);
  assert.strictEqual(byId(a, "spin50").verdict, "WRONG ANSWER");
  assert.strictEqual(byId(a, "kvq8").verdict, "informational");
  assert.strictEqual(byId(a, "kvq8").same_answer, null);
});

test("analyze: a switch the program never reported is refused, a failed or base-less configuration is named", () => {
  const r = raw();
  delete r.configs.find((c) => c.id === "ilp").switches_line;
  r.configs.find((c) => c.id === "prefetch1").status = "failed";
  r.configs.find((c) => c.id === "prefetch1").error = "the own engine failed to load the model";
  r.configs.push(cfg("m1tile", 1, 1, { switches_line: "x" }));
  const a = P.analyze(r);
  assert.strictEqual(byId(a, "ilp").verdict, "switch not seen by the program");
  assert.strictEqual(byId(a, "prefetch1").status, "failed");
  assert.match(byId(a, "prefetch1").why_failed, /failed to load/);
  // m1tile compares with baseline_dotprod, not with baseline
  assert.strictEqual(byId(a, "m1tile").base, "baseline_dotprod");
  r.configs.find((c) => c.id === "baseline_dotprod").status = "failed";
  assert.strictEqual(byId(P.analyze(r), "m1tile").status, "no base");
});

test("analyze: without a working A/A pair there is no verdict (no noise estimate), never a guess", () => {
  const r = raw();
  r.configs = r.configs.filter((c) => c.id !== "baseline_b");
  const a = P.analyze(r);
  assert.strictEqual(a.noise_pct.generation, null);
  assert.strictEqual(byId(a, "spin50").verdict, "no noise estimate");
});

test("analyze: a noisy job raises the bar (the same 5% gain is a win in a quiet job and not in a noisy one)", () => {
  const quiet = raw();
  quiet.configs.find((c) => c.id === "spin50").rounds.forEach((x) => { x.own_tg = quiet.configs[0].rounds[x.round - 1].own_tg * 1.05; });
  assert.strictEqual(byId(P.analyze(quiet), "spin50").verdict, "win");
  const noisy = JSON.parse(JSON.stringify(quiet));
  const b2 = noisy.configs.find((c) => c.id === "baseline_b");
  const swing = [1.09, 0.92, 1.1, 0.93, 1.08, 0.94]; // the baseline against itself moves by about 9%
  b2.rounds.forEach((x, i) => { x.own_tg = noisy.configs[0].rounds[i].own_tg * swing[i]; });
  const v = byId(P.analyze(noisy), "spin50");
  assert.notStrictEqual(v.verdict, "win");
  assert.ok(v.generation.threshold_pct > 5);
});

test("a 'both' candidate (combo) is a win only when no metric loses; one winning metric is reported as such", () => {
  const r = raw();
  const mk = (ppf, tgf) => cfg("combo", ppf, tgf, { switches_line: "x" });
  r.configs.push(mk(1.1, 1.1));
  assert.strictEqual(byId(P.analyze(r), "combo").verdict, "win");
  r.configs.pop();
  r.configs.push(mk(1.0, 1.1));
  assert.strictEqual(byId(P.analyze(r), "combo").verdict, "win on one metric");
  r.configs.pop();
  r.configs.push(mk(0.8, 1.2));
  assert.strictEqual(byId(P.analyze(r), "combo").verdict, "loss");
});

// ------------------------------------------------------------------ the candidate table, the plan and the environment guard
test("the candidates: unique ids, every base exists, every switch is a variable the engine documents, kernel candidates must give identical answers", () => {
  const ids = new Set(P.CANDIDATES.map((c) => c.id));
  assert.strictEqual(ids.size, P.CANDIDATES.length);
  const bases = new Set(P.BASELINES.map((b) => b.id));
  const known = new Set(["BURITI_ARM_PREFETCH", "BURITI_SPIN_POOL_US", "BURITI_DECODE_ROWS", "BURITI_ARM_DECODE_ILP", "BURITI_M1_TILE", "BURITI_NEON_MODE"]);
  for (const c of P.CANDIDATES) {
    assert.ok(bases.has(c.base), c.id + " base");
    for (const k of Object.keys(c.env)) assert.ok(known.has(k) && P.SWITCH_VARS.includes(k), c.id + " " + k);
    assert.ok(c.why && c.title, c.id);
    if (Object.keys(c.env).some((k) => k !== "BURITI_NEON_MODE")) assert.strictEqual(c.identical, true, c.id + ": a kernel or scheduling candidate must give the same answer");
  }
  assert.strictEqual(P.CANDIDATES.find((c) => c.id === "kvq8").identical, false);
  // every variable the Rust side reads (src/native/armperf.rs) is in the table of switches the guard refuses to find already set
  const rs = fs.existsSync(path.join(__dirname, "..", "src", "native", "armperf.rs")) ? fs.readFileSync(path.join(__dirname, "..", "src", "native", "armperf.rs"), "utf8") : null;
  if (rs) for (const m of rs.matchAll(/"(BURITI_[A-Z0-9_]+)"/g)) if (!/PLANT/.test(m[1])) assert.ok(P.SWITCH_VARS.includes(m[1]), m[1] + " is read by armperf.rs but missing from SWITCH_VARS");
});

test("the plan: the chosen candidates bring their base, always the A/A pair; an unknown candidate is refused; the order rotates", () => {
  assert.deepStrictEqual(P.planConfigs(P.pickCandidates("m1tile")).map((c) => c.id), ["baseline", "baseline_b", "baseline_dotprod", "m1tile"]);
  assert.deepStrictEqual(P.planConfigs(P.pickCandidates("spin50,ilp")).map((c) => c.id), ["baseline", "baseline_b", "spin50", "ilp"]);
  assert.strictEqual(P.planConfigs(P.pickCandidates("all")).length, P.BASELINES.length + P.CANDIDATES.length);
  assert.throws(() => P.pickCandidates("spin50,nope"), /unknown candidate\(s\): nope/);
  const l = ["a", "b", "c"];
  assert.deepStrictEqual(P.rotate(l, 0), ["a", "b", "c"]);
  assert.deepStrictEqual(P.rotate(l, 1), ["b", "c", "a"]);
  assert.deepStrictEqual(P.rotate(l, 3), ["a", "b", "c"]);
  // over a full cycle every configuration is first once
  assert.deepStrictEqual([0, 1, 2].map((k) => P.rotate(l, k)[0]).sort(), ["a", "b", "c"]);
});

// ------------------------------------------------------------------ the report section
function reportDir(rawObj, logs) {
  const d = makeDir();
  fs.writeFileSync(path.join(d, "perf_arm.json"), JSON.stringify(rawObj));
  for (const [n, t] of Object.entries(logs || {})) fs.writeFileSync(path.join(d, n), t);
  return d;
}
test("the report: the section arm_perf is read from perf_arm.json, rendered, and replaces the generic not-covered list", () => {
  const armLog = benchLog(1, false);
  const faster = benchLog(1.25, false);
  const d = reportDir(raw(), { "bench_repack_base.log": armLog, "bench_repack_cand.log": faster });
  fs.writeFileSync(path.join(d, "phases.tsv"), "perf_arm\t0\t900\nbench_repack_base\t0\t40\nbench_repack_cand\t0\t40\n");
  const rep = R.buildReport(d, ENV);
  assert.strictEqual(rep.arm_perf.status, "measured");
  assert.strictEqual(rep.arm_perf.candidates.find((c) => c.id === "spin50").verdict, "win");
  assert.strictEqual(rep.arm_perf.bench_repack.status, "measured");
  assert.ok(rep.arm_perf.bench_repack.rows.length > 0 && rep.arm_perf.bench_repack.rows.every((x) => Math.abs(x.ratio - 1.25) < 0.02));
  assert.match(rep.phases.perf_arm.what, /ARM64 performance candidates/);
  assert.match(rep.phases.bench_repack_cand.what, /BURITI_M1_TILE=1/);
  assert.strictEqual(rep.not_covered, rep.arm_perf.not_covered);
  const md = R.renderMd(rep);
  assert.match(md, /## ARM performance candidates \(perf-arm\)/);
  assert.match(md, /\| spin50 \| generation \|/);
  assert.match(md, /\*\*win\*\*/);
  assert.match(md, /A win needs a median gain of at least max\(3%, 1\.5 x noise\)/);
  assert.match(md, /ignored test bench_repack run twice/);
  assert.match(md, /Q4K x4 repacked sdot \| /);
  // the checksummed block carries it and verifies
  const blk = R.renderBlock(rep);
  assert.ok(R.verifyBlock(blk.block).ok);
});

test("the report: no perf_arm.json = 'not run' and nothing is printed; a damaged file is 'unreadable', never a crash", () => {
  const d = makeDir();
  const rep = R.buildReport(d, ENV);
  assert.strictEqual(rep.arm_perf.status, "not run");
  assert.ok(!/ARM performance candidates/.test(R.renderMd(rep)));
  const bad = makeDir();
  fs.writeFileSync(path.join(bad, "perf_arm.json"), "{not json");
  assert.strictEqual(R.buildReport(bad, ENV).arm_perf.status, "unreadable");
  const wrong = makeDir();
  fs.writeFileSync(path.join(wrong, "perf_arm.json"), JSON.stringify({ schema: "other/1" }));
  assert.strictEqual(R.buildReport(wrong, ENV).arm_perf.status, "unreadable");
});

test("the report: emulated bench_repack output is never a speed row of arm_perf", () => {
  const d = reportDir(raw(), { "bench_repack_base.log": benchLog(1, true), "bench_repack_cand.log": benchLog(1.25, true) });
  const rep = R.buildReport(d, ENV);
  assert.strictEqual(rep.arm_perf.bench_repack.rows.length, 0);
  assert.strictEqual(rep.arm_perf.bench_repack.status, "emulated only (not speed)");
});

test("the report: a failed configuration is listed with its reason and the report still renders", () => {
  const r = raw();
  r.configs.find((c) => c.id === "ilp").status = "failed";
  r.configs.find((c) => c.id === "ilp").error = "the own engine was not ready in time";
  const md = R.renderMd(R.buildReport(reportDir(r), ENV));
  assert.match(md, /Configurations that failed:/);
  assert.match(md, /- ilp: the own engine was not ready in time/);
  assert.match(md, /\| ilp \| generation \| - \| - \| - \| - \| failed/);
});

// ------------------------------------------------------------------ 2026-12-23: bisecting the combo, one switch per micro-benchmark run
test("answerDiff: names the first differing character and a few characters of each answer around it", () => {
  const d = P.answerDiff(" red, green and blue.", " red, green and BLUE!");
  assert.strictEqual(d.first_difference_at_char, 16);
  assert.strictEqual(d.base_length, 21);
  assert.match(d.base_around, /blue\./);
  assert.match(d.candidate_around, /BLUE!/);
  // one answer being a prefix of the other differs where the shorter one ends
  assert.strictEqual(P.answerDiff("abc", "abcd").first_difference_at_char, 3);
  // a missing text is an empty answer, never a crash
  assert.strictEqual(P.answerDiff(undefined, "x").first_difference_at_char, 0);
});

test("the diagnostic candidates run only when named, are judged like the others, and a wrong answer carries its diff", () => {
  const ids = P.DIAG_CANDIDATES.map((c) => c.id);
  assert.deepStrictEqual(ids, ["ilp_tile", "no_ilp", "pf_ilp_tile", "spin_ilp_tile", "pf_spin", "combo_twice"]);
  for (const id of ids) assert.ok(!P.pickCandidates("all").some((c) => c.id === id), id + " must not run with candidates=all");
  assert.deepStrictEqual(P.planConfigs(P.pickCandidates("ilp_tile,no_ilp")).map((c) => c.id), ["baseline", "baseline_b", "ilp_tile", "no_ilp"]);
  // every switch of a diagnostic candidate is a known experimental switch (the job would refuse to start otherwise) and the combo is its superset
  const combo = P.CANDIDATES.find((c) => c.id === "combo");
  for (const c of P.DIAG_CANDIDATES) for (const [k, v] of Object.entries(c.env)) { assert.ok(P.SWITCH_VARS.includes(k) || k === "BURITI_SPIN_POOL_US"); assert.strictEqual(combo.env[k], v); }
  // not run: absent from the analysis (no 'not run' rows added to every report)
  assert.ok(!P.analyze(raw()).candidates.some((c) => ids.includes(c.id)));
  const r = raw();
  r.configs.push(cfg("ilp_tile", 1, 1, { switches_line: "x", text: " red, green and BLUE!" }), cfg("no_ilp", 1, 1, { switches_line: "x" }));
  const a = P.analyze(r);
  assert.strictEqual(byId(a, "ilp_tile").verdict, "WRONG ANSWER");
  assert.strictEqual(byId(a, "ilp_tile").answer_diff.first_difference_at_char, 16);
  assert.strictEqual(byId(a, "no_ilp").same_answer, true);
  assert.strictEqual(byId(a, "no_ilp").answer_diff, undefined);
  const d = reportDir(r, {});
  const md = R.renderMd(R.buildReport(d, ENV));
  assert.match(md, /- ilp_tile gave a DIFFERENT ANSWER from baseline: first difference at character 16/);
});

// ------------------------------------------------------------------ a47: the model input and the named-only switch candidates
test("switch candidates: named only, every variable is in SWITCH_VARS and exists in the Rust source, bit-changing ones are informational", () => {
  const ids = P.SWITCH_CANDIDATES.map((c) => c.id);
  assert.deepStrictEqual(ids, ["repack_all", "repack_off", "no_repack", "no_neon_attn", "neon_attn_on", "no_q41_blocked", "no_iq_wide", "no_repack_iq4nl", "prefill_batch1", "accelerate", "accelerate_b128", "accelerate_b512", "no_mac_trial", "attn_pf0", "no_neon_batch", "plain_decode", "threads_minus1", "threads_half"]);
  for (const id of ids) assert.ok(!P.pickCandidates("all").some((c) => c.id === id), id + " must not run with candidates=all");
  assert.deepStrictEqual(P.planConfigs(P.pickCandidates("prefill_batch1,no_iq_wide")).map((c) => c.id), ["baseline", "baseline_b", "no_iq_wide", "prefill_batch1"]);
  const bases = new Set(P.BASELINES.map((b) => b.id));
  const srcDir = path.join(__dirname, "..", "src", "native");
  const src = fs.existsSync(srcDir) ? fs.readdirSync(srcDir).filter((f) => f.endsWith(".rs")).map((f) => fs.readFileSync(path.join(srcDir, f), "utf8")).join("\n") : null;
  for (const c of P.SWITCH_CANDIDATES) {
    assert.ok(bases.has(c.base) && c.why && c.title, c.id);
    assert.ok(c.identical === true || (c.identical === false && c.informational === true), c.id + ": a candidate that may change bits is informational");
    for (const k of Object.keys(c.env)) {
      assert.ok(P.SWITCH_VARS.includes(k), c.id + " " + k + " missing from SWITCH_VARS (the guard would not refuse it)");
      if (src) assert.ok(src.includes('"' + k + '"') || src.includes(k + "="), c.id + ": " + k + " is not read by any file of src/native");
    }
  }
});

test("switch candidates are judged like the others: identical:true needs the same answer, informational never gets a win headline", () => {
  const r = raw();
  r.configs.push(cfg("prefill_batch1", 0.4, 1, { text: " red, green and blue." }), cfg("repack_all", 1.2, 1.2, { text: "something else" }));
  let a = P.analyze(r);
  assert.strictEqual(byId(a, "prefill_batch1").verdict, "loss");
  assert.strictEqual(byId(a, "repack_all").verdict, "informational");
  assert.strictEqual(byId(a, "repack_all").same_answer, null);
  r.configs.find((c) => c.id === "prefill_batch1").text = "changed";
  a = P.analyze(r);
  assert.strictEqual(byId(a, "prefill_batch1").verdict, "WRONG ANSWER");
  // not run: absent from the analysis
  assert.ok(!P.analyze(raw()).candidates.some((c) => c.id === "no_repack"));
});

test("resolveModel: default, id:FORMAT, an IQ file, and refusals (unknown id, unknown format, embed model, bad text, missing hash)", () => {
  const models = { a: { kind: "chat", files: { Q4_K_M: { file: "a.gguf", sha256: "a".repeat(64) }, IQ4_XS: { file: "b.gguf", sha256: "b".repeat(64) } } }, e: { kind: "embed", files: { Q8_0: { file: "e.gguf", sha256: "c".repeat(64) } } }, n: { kind: "chat", files: { Q4_K_M: { file: "n.gguf" } } } };
  assert.strictEqual(P.resolveModel(models, "a").format, "Q4_K_M");
  assert.strictEqual(P.resolveModel(models, "a:IQ4_XS").spec.file, "b.gguf");
  assert.throws(() => P.resolveModel(models, "zzz"), /unknown model id: zzz/);
  assert.throws(() => P.resolveModel(models, "a:Q9"), /no file Q9/);
  assert.throws(() => P.resolveModel(models, "e"), /unknown model id/);
  assert.throws(() => P.resolveModel(models, "a b"), /must look like/);
  assert.throws(() => P.resolveModel(models, "n"), /no SHA-256/);
  assert.throws(() => P.resolveModel(models, "__proto__"), /unknown model id/);
  // the default is the model of the first jobs and it exists in the repository's own list
  const real = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  const d = P.resolveModel(real, "");
  assert.strictEqual(d.id + ":" + d.format, P.MODEL_ID + ":" + P.MODEL_FORMAT);
  assert.ok(P.resolveModel(real, "formats-llama3.2-1b:IQ4_XS").spec.sha256.length === 64);
});

test("the report names the model file and its size", () => {
  const r = raw({ model: "formats-llama3.2-1b IQ4_XS", model_file: { file: "x.gguf", bytes: 5 * 2 ** 20, sha256: "ab".repeat(32) } });
  const md = R.renderMd(R.buildReport(reportDir(r), ENV));
  assert.match(md, /Model formats-llama3\.2-1b IQ4_XS \(file x\.gguf, 5\.0 MiB, SHA-256 abababababababab\.\.\.\)/);
  assert.match(R.renderMd(R.buildReport(reportDir(raw()), ENV)), /file size not recorded/);
});

test("the report: the micro-benchmark once per switch gives one column per switch, each with its own ratio (a swapped log would show)", () => {
  const logs = {
    "bench_repack_base.log": benchLog(1, false), "bench_repack_cand.log": benchLog(1.5, false),
    "bench_repack_prefetch2.log": benchLog(1.1, false), "bench_repack_ilp.log": benchLog(1.2, false), "bench_repack_tile.log": benchLog(1.4, false),
  };
  const d = reportDir(raw(), logs);
  const rep = R.buildReport(d, ENV);
  const br = rep.arm_perf.bench_repack;
  assert.deepStrictEqual(br.singles.map((x) => x.id), ["prefetch2", "ilp", "tile"]);
  const mean = (x) => x.rows.reduce((s, r) => s + r.ratio, 0) / x.rows.length;
  assert.ok(Math.abs(mean(br.singles[0]) - 1.1) < 0.03 && Math.abs(mean(br.singles[1]) - 1.2) < 0.03 && Math.abs(mean(br.singles[2]) - 1.4) < 0.03);
  assert.deepStrictEqual(br.singles[2].switches, { BURITI_M1_TILE: "1" });
  const md = R.renderMd(rep);
  assert.match(md, /The same test once per switch/);
  assert.match(md, /\| kernel \| all three \| prefetch2 \| ilp \| tile \|/);
  assert.match(md, /\| Q4K x4 repacked sdot \| 1\.5x \| 1\.1x \| 1\.2x \| 1\.4x \|/);
  // a missing log is a missing column, not a crash and not a made-up number
  delete logs["bench_repack_ilp.log"];
  const d2 = reportDir(raw(), logs);
  assert.deepStrictEqual(R.buildReport(d2, ENV).arm_perf.bench_repack.singles.map((x) => x.id), ["prefetch2", "tile"]);
  // no per-switch log at all: the old report, without the field
  const d3 = reportDir(raw(), { "bench_repack_base.log": benchLog(1, false), "bench_repack_cand.log": benchLog(1.5, false) });
  assert.strictEqual(R.buildReport(d3, ENV).arm_perf.bench_repack.singles, undefined);
  assert.ok(R.verifyBlock(R.renderBlock(rep).block).ok);
});

test("a setting of one configuration never stays on for the next one (the program saves its settings)", () => {
  const all = P.BASELINES.concat(P.CANDIDATES, P.DIAG_CANDIDATES, P.SWITCH_CANDIDATES);
  let saved = {}; // what the program keeps between two processes: loadModel sends the saved settings back with the ones of the configuration on top
  for (const c of all.concat(all)) {
    saved = { ...saved, ...P.loadSettings(c) };
    assert.strictEqual(saved.kv_type, c.id === "kvq8" ? "q8_0" : "f16", c.id);
    for (const k of Object.keys(c.settings || {})) assert.ok(k in P.DEFAULT_SETTINGS, c.id + ": the setting " + k + " needs a default, or it leaks into the next configuration");
  }
  assert.ok(all.some((c) => c.id === "kvq8"), "the case that leaked is still in the list");
});

test("thread candidates: their own number, never the job's, and no other configuration changes it", () => {
  const all = P.BASELINES.concat(P.CANDIDATES, P.DIAG_CANDIDATES, P.SWITCH_CANDIDATES);
  const by = (id) => all.find((c) => c.id === id);
  assert.deepStrictEqual([4, 3, 1].map((n) => P.threadsOf(by("threads_minus1"), n)), [3, 2, 1]);
  assert.deepStrictEqual([4, 3, 1].map((n) => P.threadsOf(by("threads_half"), n)), [2, 1, 1]);
  for (const c of all) if (!c.id.startsWith("threads_")) assert.strictEqual(P.threadsOf(c, 4), 4, c.id);
  const src = fs.readFileSync(path.join(__dirname, "ci-perf-arm.js"), "utf8");
  assert.ok(src.includes("threads: threadsOf(cfg, threads), env:"), "the program is started with the number of the configuration");
});

test("every candidate can be named in the workflow input (its text check once refused the underscore)", () => {
  const p = path.join(__dirname, "..", ".github", "workflows", "perf-arm.yml");
  if (!fs.existsSync(p)) return;
  const m = /case "\$CANDIDATES" in \*\[!([^\]]+)\]\*\)/.exec(fs.readFileSync(p, "utf8"));
  assert.ok(m, "the check of the input");
  const ok = new RegExp("^[" + m[1] + "]+$");
  for (const c of P.CANDIDATES.concat(P.DIAG_CANDIDATES, P.SWITCH_CANDIDATES)) assert.match(c.id, ok);
});

test("the report names the back ends of llama.cpp and compares its prefill with small batches", () => {
  const raw = { llama_rounds: [{ pp: 200, pp_small: 50, backends: "MTL,BLAS" }, { pp: 100, pp_small: 30 }, { pp: 300, pp_small: 60 }, { pp: 400, pp_small: null }, { pp: null, pp_small: 10 }] };
  assert.deepStrictEqual(P.llamaBackend(raw), { registered: "MTL,BLAS", small_ubatch: 16, n: 3, prefill_tok_s: 200, prefill_small_tok_s: 50, small_vs_full_pct: 25 });
  const none = P.llamaBackend({ llama_rounds: [{ pp: 100 }] });
  assert.ok(none.registered === null && none.n === 0 && none.small_vs_full_pct === null, "an older or failed measure is unknown, not zero");
});

test("llama-bench runs on the CPU only in every call (the macOS package would pick the GPU)", () => {
  assert.deepStrictEqual(P.LLAMA_CPU_ARGS, ["-dev", "none", "-ngl", "0"]);
  const src = fs.readFileSync(path.join(__dirname, "ci-perf-arm.js"), "utf8");
  const calls = src.split("L.runLlamaBench(").slice(1);
  assert.ok(calls.length >= 2);
  for (const c of calls) assert.ok(c.slice(0, c.indexOf("})")).match(/extra: LLAMA_(CPU|SMALL)_ARGS/), "a llama-bench call without the CPU flags");
  assert.deepStrictEqual(P.LLAMA_SMALL_ARGS, [...P.LLAMA_CPU_ARGS, "-ub", "16"]);
  assert.ok(src.includes("settings: loadSettings(cfg)"), "loadModel gets the complete settings of the configuration");
});
