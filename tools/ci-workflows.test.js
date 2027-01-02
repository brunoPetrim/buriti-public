"use strict";
// Static checks of the comparison workflows (text only; nothing is run): every compare-llama workflow offers the rope_f64 diagnostic and
// hands it to the own engine as BURITI_ROPE_F64 (D176/D185). A workflow that loses either line would silently compare the f32 route only.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const dir = path.join(__dirname, "..", ".github", "workflows");
const names = ["compare-llama-dense", "compare-llama-formats", "compare-llama-moe-code", "compare-llama-embed-rerank"];
const has = (text) => ({ input: /\n {6}rope_f64:\n {8}description: "[^\n]*BURITI_ROPE_F64=1[^\n]*"\n {8}type: boolean\n {8}default: false\n/.test(text), env: /\n {10}BURITI_ROPE_F64: \$\{\{ inputs\.rope_f64 && '1' \|\| '' \}\}\n/.test(text) });
for (const n of names) {
  test(`${n}: the rope_f64 input exists and reaches the program`, () => {
    const p = path.join(dir, n + ".yml");
    if (!fs.existsSync(p)) return; // a checkout without workflows
    const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
    assert.deepStrictEqual(has(t), { input: true, env: true });
  });
}
test("the check has teeth: a workflow without the env line or the input is refused", () => {
  const good = "\n      rope_f64:\n        description: \"x BURITI_ROPE_F64=1 y\"\n        type: boolean\n        default: false\n\n          BURITI_ROPE_F64: ${{ inputs.rope_f64 && '1' || '' }}\n";
  assert.deepStrictEqual(has(good), { input: true, env: true });
  assert.strictEqual(has(good.replace("BURITI_ROPE_F64: ${{ inputs.rope_f64 && '1' || '' }}", "")).env, false);
  assert.strictEqual(has(good.replace("type: boolean", "type: string")).input, false);
});

// ---- the ARM64 kernel diagnostics: neon_legacy (BURITI_NEON_MODE=legacy) and diag_phases (BURITI_DIAG=1) ----
const hasDiag = (text) => ({
  neonInput: /\n {6}neon_legacy:\n {8}description: "[^\n]*BURITI_NEON_MODE=legacy[^\n]*"\n {8}type: boolean\n {8}default: false\n/.test(text),
  neonEnv: /\n {10}BURITI_NEON_MODE: \$\{\{ inputs\.neon_legacy && 'legacy' \|\| '' \}\}\n/.test(text),
  diagInput: /\n {6}diag_phases:\n {8}description: "[^\n]*BURITI_DIAG=1[^\n]*"\n {8}type: boolean\n {8}default: false\n/.test(text),
  diagEnv: /\n {10}BURITI_DIAG: \$\{\{ inputs\.diag_phases && '1' \|\| '' \}\}\n/.test(text),
});
for (const n of names) {
  test(`${n}: the neon_legacy and diag_phases inputs exist and reach the program`, () => {
    const p = path.join(dir, n + ".yml");
    if (!fs.existsSync(p)) return;
    const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
    assert.deepStrictEqual(hasDiag(t), { neonInput: true, neonEnv: true, diagInput: true, diagEnv: true });
  });
}
test("the diagnostic-switch check has teeth", () => {
  const good = "\n      neon_legacy:\n        description: \"x BURITI_NEON_MODE=legacy y\"\n        type: boolean\n        default: false\n      diag_phases:\n        description: \"x BURITI_DIAG=1 y\"\n        type: boolean\n        default: false\n\n          BURITI_NEON_MODE: ${{ inputs.neon_legacy && 'legacy' || '' }}\n          BURITI_DIAG: ${{ inputs.diag_phases && '1' || '' }}\n";
  assert.deepStrictEqual(hasDiag(good), { neonInput: true, neonEnv: true, diagInput: true, diagEnv: true });
  assert.strictEqual(hasDiag(good.replace("&& 'legacy'", "&& 'dotprod'")).neonEnv, false);
  assert.strictEqual(hasDiag(good.replace("inputs.diag_phases && '1'", "inputs.diag_phases && '0'")).diagEnv, false);
  assert.strictEqual(hasDiag(good.replace("diag_phases:", "diag_phase:")).diagInput, false);
});

// ---- validate-cli.yml (m31): the rules of the manual workflows hold, and every file it runs exists ----
test("validate-cli.yml: manual only, read-only, no secret, no cache, no upload, pinned actions, timeouts, three Unix runners and no Windows job", () => {
  const p = path.join(dir, "validate-cli.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const code = t.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  assert.match(code, /\non:\n  workflow_dispatch:\n/);
  assert.ok(!/\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code), "no automatic trigger");
  assert.match(code, /\npermissions:\n  contents: read\n/);
  assert.ok(!/secrets\.|actions\/cache|upload-artifact|download-artifact|GITHUB_TOKEN/.test(code), "no secret, cache or artifact");
  assert.match(code, /if: github\.event\.repository\.private == false/);
  const uses = [...code.matchAll(/uses: (\S+)/g)].map((m) => m[1]);
  assert.ok(uses.length >= 1);
  for (const u of uses) assert.match(u, /^actions\/[a-z-]+@[0-9a-f]{40}$/, "pinned official action: " + u);
  assert.match(code, /timeout-minutes: 120\n/);
  assert.ok(!/pip |pip3 |apt-get|brew |npm install|curl |wget /.test(code), "nothing is installed or downloaded by the workflow itself");
  const os_ = [...code.matchAll(/os: (\S+) \}/g)].map((m) => m[1]);
  assert.deepStrictEqual(os_.sort(), ["macos-15", "ubuntu-24.04-arm", "ubuntu-latest"]);
  assert.ok(!/windows/i.test(code), "Windows has no interactive console on the runner: no Windows job");
  // every command line step that runs something of ours names a file that exists in the repository
  for (const f of code.match(/tools\/[A-Za-z0-9._-]+\.(?:js|py)/g) || []) assert.ok(fs.existsSync(path.join(dir, "..", "..", f)), f + " exists");
  assert.match(code, /BURITI_CI_REQUIRED: build_release,node_lab_tests/);
  assert.match(code, /run cli_validate -- python3 tools\/ci-cli-pty\.py/);
});
test("validate-cli.yml check has teeth: an added push trigger or a cache step is refused", () => {
  const bad = (s) => /\n  (push|pull_request):/.test(s) || /actions\/cache/.test(s);
  assert.strictEqual(bad("\non:\n  workflow_dispatch:\n"), false);
  assert.strictEqual(bad("\non:\n  push:\n"), true);
  assert.strictEqual(bad("uses: actions/cache@abc"), true);
});

// ---- validate-audit.yml (a63): third-party code (cargo-audit) is built and run there
const auditProblems = (t) => {
  const code = t.replace(/\r\n/g, "\n").split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("not manual only");
  if (!/\npermissions:\n  contents: read\n/.test(code) || /: write/.test(code)) bad.push("permissions");
  if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(code)) bad.push("a secret");
  if (/actions\/cache|upload-artifact|download-artifact/.test(code)) bad.push("cache or artifact");
  if (!/if: github\.event\.repository\.private == false/.test(code)) bad.push("runs in the private repository");
  if (!/persist-credentials: false/.test(code)) bad.push("the token stays in the checkout");
  for (const m of code.matchAll(/uses: (\S+)/g)) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(m[1])) bad.push("not pinned: " + m[1]);
  if (!/CARGO_AUDIT_VERSION: "\d+\.\d+\.\d+"/.test(code)) bad.push("no exact version of the tool");
  const inst = code.split("\n").filter((l) => /cargo install/.test(l));
  if (inst.length !== 1 || !/ --locked\b/.test(inst[0]) || !/--version "=\$CARGO_AUDIT_VERSION"/.test(inst[0])) bad.push("the tool is not installed from its lock file at the pinned version");
  if (/pip |apt-get|brew |npm |npx |curl |wget |docker /.test(code)) bad.push("something else is installed");
  if (!/timeout-minutes: \d+/.test(code)) bad.push("no time limit");
  return bad;
};
test("validate-audit.yml: manual, read-only, no secret, no cache, the tool pinned and built from its own lock file", () => {
  const p = path.join(dir, "validate-audit.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8");
  assert.deepStrictEqual(auditProblems(t), []);
  // the check has teeth
  for (const [a, b] of [[" --locked", ""], ["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ['"=$CARGO_AUDIT_VERSION"', '"*"'], ["persist-credentials: false", "persist-credentials: true"], ["# v7.0.1", "\n      - uses: other/action@v1"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(auditProblems(t.split(a).join(b)).length > 0, "accepted without: " + a);
  }
});

// ---- the ARM64 legacy benchmark steps (ci.yml and validate-real.yml): the same two cargo tests with BURITI_NEON_MODE=legacy, ARM64 only ----
for (const f of ["ci.yml", "validate-real.yml"]) {
  test(`${f}: the legacy kernel benchmarks run on ARM64 with BURITI_NEON_MODE=legacy and their own phase names`, () => {
    const p = path.join(dir, f);
    if (!fs.existsSync(p)) return;
    const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
    const i = t.indexOf("run bench_kernels_legacy --");
    assert.ok(i > 0, "bench_kernels_legacy step");
    const stepStart = t.lastIndexOf("      - name:", i);
    const step = t.slice(stepStart, t.indexOf("\n      - name:", i + 1) > 0 ? t.indexOf("\n      - name:", i + 1) : t.length);
    assert.match(step, /if: always\(\) && runner\.arch == 'ARM64'/);
    assert.match(step, /\n {10}BURITI_NEON_MODE: legacy\n/);
    assert.match(step, /run bench_kernels_legacy -- cargo test --locked native::kernels::tests::bench_kernels -- --ignored --exact --nocapture/);
    assert.match(step, /run bench_kernels_mt_legacy -- cargo test --locked native::kernels::tests::bench_kernels_mt -- --ignored --exact --nocapture/);
    // the unforced run stays without the variable
    const firstBench = t.indexOf("run bench_kernels -- ");
    assert.ok(firstBench > 0 && !/BURITI_NEON_MODE/.test(t.slice(t.lastIndexOf("      - name:", firstBench), firstBench)));
  });
}

// ---- the bench_repack step of ci.yml (D223 item 6): ARM64 only, the exact test path, never fails the job
test("ci.yml: the bench_repack step runs the exact ignored test on ARM64 only, without stopping the job (both jobs that have an ARM64 leg)", () => {
  const p = path.join(dir, "ci.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const parts = t.split("run bench_repack --");
  assert.strictEqual(parts.length - 1, 2, "one step in the test job and one in the macos job");
  for (let k = 0; k < 2; k++) {
    const i = t.indexOf("run bench_repack --", k ? t.indexOf("run bench_repack --") + 1 : 0);
    const stepStart = t.lastIndexOf("      - name:", i);
    const step = t.slice(stepStart, t.indexOf("\n      - name:", i + 1));
    assert.match(step, /if: always\(\) && runner\.arch == 'ARM64'/);
    assert.match(step, /continue-on-error: true/);
    assert.match(step, /run bench_repack -- cargo test --locked native::kernels::neon_repack::tests::bench_repack -- --ignored --exact --nocapture/);
    assert.ok(!/secrets\.|actions\/cache|upload-artifact/.test(step));
  }
});

// ---- the VNNI (a67) and AVX-512 (a68) steps: x86-64 only; `--exact` of the other steps would never reach these tests
// a77: bench_iq_vnni is the phase name of the test a77_iqv_bench (the IQ repacked kernels), right after the AVX-512 step
for (const [name, mod, fn] of [["bench_kernels_vnni", "repack_vnni"], ["bench_kernels_avx512", "repack_avx512"], ["bench_iq_vnni", "repack_iq_vnni", "a77_iqv_bench"]]) test("ci.yml: " + name + " runs its exact test on x86-64 only, without stopping the job", () => {
  const p = path.join(dir, "ci.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const i = t.indexOf("run " + name + " --");
  assert.ok(i > 0);
  assert.strictEqual(t.split("run " + name + " --").length - 1, 1, "one step");
  const step = t.slice(t.lastIndexOf("      - name:", i), t.indexOf("\n      - name:", i));
  assert.match(step, /if: always\(\) && runner\.arch == 'X64'/);
  assert.match(step, /continue-on-error: true/);
  assert.ok(step.includes(`cargo test --locked native::${mod}::tests::${fn || name} -- --ignored --exact --nocapture`));
  assert.ok(!/secrets\.|actions\/cache|upload-artifact|BURITI_/.test(step));
});

// ---- a77: the repacked IQ NEON benchmark: ARM64 only, beside bench_repack in the two jobs that have an ARM64 leg, the exact test path
// (kernels -> neon -> neon_repack_iq -> tests), never with BURITI_NEON_MODE (there is no legacy variant of it) and never stopping the job
test("ci.yml: bench_iq_repack_arm runs the exact ignored test on ARM64 only, right after bench_repack, with no forced NEON mode", () => {
  const p = path.join(dir, "ci.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  assert.strictEqual(t.split("run bench_iq_repack_arm --").length - 1, 2, "one step in the test job and one in the macos job");
  let from = 0;
  for (let k = 0; k < 2; k++) {
    const i = t.indexOf("run bench_iq_repack_arm --", from);
    from = i + 1;
    const stepStart = t.lastIndexOf("      - name:", i);
    const step = t.slice(stepStart, t.indexOf("\n      - name:", i) > 0 ? t.indexOf("\n      - name:", i) : t.length);
    assert.match(step, /if: always\(\) && runner\.arch == 'ARM64'/);
    assert.match(step, /continue-on-error: true/);
    assert.match(step, /timeout-minutes: 10/);
    assert.match(step, /run bench_iq_repack_arm -- cargo test --locked native::kernels::neon::neon_repack_iq::tests::a77_iqn_bench_repack -- --ignored --exact --nocapture/);
    assert.ok(!/secrets\.|actions\/cache|upload-artifact|BURITI_NEON_MODE|\n {8}env:/.test(step));
    // the step before it is the bench_repack one
    const prev = t.slice(t.lastIndexOf("      - name:", stepStart - 1), stepStart);
    assert.ok(prev.includes("run bench_repack --"), "beside bench_repack");
  }
  assert.ok(!t.includes("bench_iq_repack_arm_legacy"));
  // the module chain of the test path, as the source registers it (skipped where the source is not in this checkout)
  const src = (f) => { const q = path.join(__dirname, "..", "src", "native", f); return fs.existsSync(q) ? fs.readFileSync(q, "utf8").replace(/\r\n/g, "\n") : null; };
  const k = src("kernels.rs"), n = src("neon.rs"), r = src("neon_repack_iq.rs"), tt = src("neon_repack_iq_tests.rs");
  if (k && n && r && tt) {
    assert.match(k, /#\[path = "neon\.rs"\]\nmod neon;/);
    assert.match(n, /#\[path = "neon_repack_iq\.rs"\]\n(?:#\[[^\n]*\]\n)*pub mod neon_repack_iq;/);
    assert.match(r, /#\[path = "neon_repack_iq_tests\.rs"\]\nmod tests;/);
    assert.match(tt, /#\[ignore\]\nfn a77_iqn_bench_repack\(\)/);
  }
});

// ---- validate-helpme.yml (a68): the speed step is on by default and reaches the driver as a checked word, never as the text of the input
test("validate-helpme.yml: the input speed is on by default and checked before it goes on the command line", () => {
  const p = path.join(dir, "validate-helpme.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  assert.match(t, /\n      speed:\n        description: [^\n]+\n        type: boolean\n        default: true\n/);
  assert.ok(t.includes('case "$IN_SPEED" in true) SP=true ;; *) SP=false ;; esac') && t.includes('--speed "$SP"'));
  assert.match(t, /\n      checks:\n        description: [^\n]+\n        type: boolean\n        default: true\n/);
  assert.ok(t.includes('case "$IN_CHECKS" in true) CK=true ;; *) CK=false ;; esac') && t.includes('--checks "$CK"'));
});

// ---- perf-arm.yml (a37): the manual ARM64 performance workflow keeps the rules of the comparison workflows ----
test("perf-arm.yml: manual only, read-only, no secret, no cache, no upload, pinned actions, timeouts, only ARM64 runners, only llama-bench", () => {
  const p = path.join(dir, "perf-arm.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const code = t.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  assert.match(code, /\non:\n  workflow_dispatch:\n/);
  assert.ok(!/\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code), "no automatic trigger");
  assert.match(code, /\npermissions:\n  contents: read\n/);
  assert.ok(!/secrets\.|actions\/cache|upload-artifact|download-artifact|GITHUB_TOKEN/.test(code), "no secret, cache or artifact");
  assert.match(code, /if: github\.event\.repository\.private == false/);
  const uses = [...code.matchAll(/uses: (\S+)/g)].map((m) => m[1]);
  assert.ok(uses.length >= 2);
  for (const u of uses) assert.match(u, /^actions\/[a-z-]+@[0-9a-f]{40}$/, "pinned official action: " + u);
  assert.ok(!/pip |pip3 |apt-get|brew |npm install|curl |wget |docker /.test(code), "nothing is installed or downloaded by the workflow itself");
  assert.ok(!/windows|ubuntu-latest\n\s+timeout/i.test(code.split("\n  perf:\n")[1] || ""), "the measuring job has no Windows or x86 runner");
  assert.ok(!/llama-server|llama-connect/.test(code), "only llama-bench is ever started");
  // every heavy step has a timeout; the job has one
  assert.match(code, /timeout-minutes: \$\{\{ matrix\.part == .ab. && 300 || 270 \}\}\n/);
  assert.match(code, /BURITI_CI_REQUIRED: \$\{\{ matrix\.part == .ab. && .build,perf_arm. || .build_tests. \}\}/);
  const heavy = code.split("\n      - name:").slice(1).filter((s) => /cargo (build|test)|ci-perf-arm\.js run/.test(s));
  assert.ok(heavy.length >= 5);
  for (const s of heavy) assert.match(s, /timeout-minutes: \d+/, "a heavy step without a timeout: " + s.slice(0, 60));
  // every file of ours it runs exists
  for (const f of code.match(/tools\/[A-Za-z0-9._-]+\.(?:js|py)\b/g) || []) assert.ok(fs.existsSync(path.join(dir, "..", "..", f)), f + " exists");
  assert.match(code, /'build,perf_arm'/); // the A/B part still requires the build and the paired rounds
  assert.match(code, /run perf_arm -- node tools\/ci-perf-arm\.js run /);
  // the plan refuses an unknown runner and offers only the two ARM64 ones
  const P = require("./ci-perf-arm.js");
  assert.deepStrictEqual(P.planMatrix("ubuntu-24.04-arm,macos-15").include.map((x) => x.os + ":" + x.part), ["ubuntu-24.04-arm:ab", "ubuntu-24.04-arm:kernels", "macos-15:ab", "macos-15:kernels"]);
  assert.throws(() => P.planMatrix("ubuntu-latest"), /unknown runner/);
  assert.throws(() => P.planMatrix(""), /no runner/);
  assert.match(code, /OSES: \$\{\{ format\('\{0\}\{1\}', \(inputs\.run_linux_arm \|\| !inputs\.run_mac\) && 'ubuntu-24\.04-arm,' \|\| '', inputs\.run_mac && 'macos-15,' \|\| ''\) \}\}/);
});
test("perf-arm.yml: the kernel A/B runs the exact ignored test twice, the second time with exactly the candidate switches of tools/ci-perf-arm.js", () => {
  const p = path.join(dir, "perf-arm.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const steps = t.split("\n      - name:");
  const find = (phase) => steps.find((s) => s.includes("run " + phase + " --"));
  const base = find("bench_repack_base"), cand = find("bench_repack_cand");
  assert.ok(base && cand);
  for (const s of [base, cand]) {
    assert.match(s, /if: always\(\)/);
    assert.match(s, /continue-on-error: true/);
    assert.match(s, /cargo test --locked native::kernels::neon_repack::tests::bench_repack -- --ignored --exact --nocapture/);
  }
  assert.ok(!/BURITI_/.test(base.replace(/BURITI_CI_/g, "")), "the base run has no switch");
  const P = require("./ci-perf-arm.js");
  const env = Object.fromEntries([...cand.matchAll(/\n {10}(BURITI_[A-Z0-9_]+): "([^"]*)"/g)].map((m) => [m[1], m[2]]));
  assert.deepStrictEqual(env, P.BENCH_REPACK_CAND_ENV);
  // the A/B step starts from a clean environment: no switch is set at the workflow level
  const head = t.split("\njobs:\n")[0];
  assert.ok(!P.SWITCH_VARS.some((k) => head.includes(k + ":")), "no experimental switch at the workflow level");
});
test("perf-arm.yml has teeth: a push trigger, a cache step or a llama-server mention is refused by the same rules", () => {
  const bad = (s) => /\n  (push|pull_request):/.test(s) || /actions\/cache|upload-artifact/.test(s) || /llama-server/.test(s);
  assert.strictEqual(bad("\non:\n  workflow_dispatch:\n"), false);
  assert.strictEqual(bad("\non:\n  push:\n"), true);
  assert.strictEqual(bad("uses: actions/upload-artifact@abc"), true);
  assert.strictEqual(bad("run: llama-server -m x"), true);
});

test("perf-arm.yml: the micro-benchmark also runs once per switch, each with exactly its one switch, and the logs are named like the ids", () => {
  const p = path.join(dir, "perf-arm.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const steps = t.split("\n      - name:");
  const P = require("./ci-perf-arm.js");
  for (const [id, sw] of Object.entries(P.BENCH_REPACK_SINGLES)) {
    const s = steps.find((x) => x.includes("run bench_repack_" + id + " --"));
    assert.ok(s, "a step for " + id);
    assert.match(s, /if: always\(\)/);
    assert.match(s, /continue-on-error: true/);
    assert.match(s, /cargo test --locked native::kernels::neon_repack::tests::bench_repack -- --ignored --exact --nocapture/);
    const env = Object.fromEntries([...s.matchAll(/\n {10}(BURITI_[A-Z0-9_]+): "([^"]*)"/g)].map((m) => [m[1], m[2]]));
    assert.deepStrictEqual(env, sw, "exactly one switch for " + id);
  }
  // the three single switches are exactly the three of the 'all three' run
  assert.deepStrictEqual(Object.assign({}, ...Object.values(P.BENCH_REPACK_SINGLES)), P.BENCH_REPACK_CAND_ENV);
});

// validate-real: the Mac job is split into three parallel parts (tests, release with the certificate store, mlx); Linux runs everything as part "all".
// A step of job `real` must either be one of the shared steps below or carry a part gate, otherwise a new step would run in no part
// (or in all three, and compile everything three times) without anybody noticing.
const REAL_SHARED = [
  "Folder for the downloaded data", "Cargo registry cache", "Stable Rust", "Record versions", "Helper that downloads one file",
  "CI report, partial", "CI report (log block", "Fail the job if the build",
];
function realSteps() {
  const p = path.join(dir, "validate-real.yml");
  if (!fs.existsSync(p)) return null;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const a = t.indexOf("\n    steps:\n"), b = t.indexOf("\n  cuda-static:");
  return { text: t, steps: t.slice(a, b).split(/\n {6}- /).slice(1) };
}
test("validate-real: every step is shared or gated by a part, and every Mac part has work", () => {
  const r = realSteps();
  if (!r) return;
  const ungated = r.steps.filter((s) => !s.includes("matrix.part")).map((s) => s.split("\n")[0]);
  for (const u of ungated) {
    assert.ok(u.startsWith("uses: ") || REAL_SHARED.some((n) => u.includes(n)), "step without a part gate: " + u);
  }
  for (const part of ["tests", "release", "mlx"]) {
    assert.ok(r.steps.some((s) => s.includes(`'|${part}|'`) || new RegExp(`'\\|[a-z|]*\\b${part}\\b[a-z|]*\\|'`).test(s)), "no step for part " + part);
    assert.match(r.text, new RegExp(`part: ${part}, required: "[^"]*", limit: \\d+`), "matrix row for " + part);
  }
  assert.match(r.text, /BURITI_CI_REQUIRED: \$\{\{ matrix\.required \}\}/);
  assert.match(r.text, /timeout-minutes: \$\{\{ matrix\.limit \}\}/);
  // the Mac parts must not all have the default gate (build, test): mlx needs a build step of its own
  const build = r.steps.find((s) => s.startsWith("name: Build the tests"));
  assert.ok(build && /\|tests\|mlx\|/.test(build), "the mlx part builds the tests itself");
});
// A free Mac is hard to get and a job that waits too long is cancelled by GitHub, so what fits in one Mac job stays in one, inside the 360 minutes of a job.
test("few Mac jobs: validate-real asks for three, validate-browsers for one, and the step limits fit the job limit", () => {
  const r = realSteps();
  if (!r) return;
  assert.strictEqual((r.text.match(/^ +- \{ name: .*os: macos-/gm) || []).length, 3);
  const sum = r.steps.filter((s) => s.includes("'|release|'")).reduce((n, s) => n + +((/timeout-minutes: (\d+)/.exec(s) || [])[1] || 0), 0);
  const limit = +/part: release, .*limit: (\d+)/.exec(r.text)[1];
  assert.ok(sum > 0 && sum < limit && limit <= 360, sum + " minutes of steps in a job of " + limit);
  const p = path.join(dir, "validate-browsers.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  assert.strictEqual((t.match(/^ +- \{ name: .*os: macos-/gm) || []).length, 1);
  for (const b of ["chrome", "firefox", "safari"]) {
    const s = t.split("\n      - name: ").find((x) => x.includes("run browser_" + b + " --"));
    assert.ok(s && s.includes("contains(matrix.browsers, '" + b + "')") && /timeout-minutes: 45/.test(s) && s.includes("--browser " + b + " "), b);
  }
});
test("validate-real: the check has teeth, an ungated new step is refused", () => {
  const r = realSteps();
  if (!r) return;
  const fake = "name: Some new heavy step\n        run: echo x";
  assert.ok(!(REAL_SHARED.some((n) => fake.split("\n")[0].includes(n)) || fake.startsWith("uses: ")));
});

// The folder of a test executable belongs to cargo and changes between versions: cargo 1.101 writes target/debug/build/<crate>/<hash>/out and has
// no target/debug/deps, which stopped the first run of validate-metal after a 15 minute build. The path is read from the line cargo prints.
const noComments = (t) => t.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
test("no workflow looks for an executable in target/debug/deps", () => {
  for (const f of fs.readdirSync(dir).filter((n) => /\.ya?ml$/.test(n))) {
    const t = noComments(fs.readFileSync(path.join(dir, f), "utf8").replace(/\r\n/g, "\n"));
    assert.ok(!/target\/(debug|release)\/deps/.test(t), f + " uses the deps folder of cargo");
  }
});
test("validate-metal: the path of the test executable is read from cargo's own line, coloured or not", () => {
  const p = path.join(dir, "validate-metal.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8");
  const m = /sed -n 's\/(.*?)\/\\1\/p' ci-out\/build_tests\.log/.exec(t);
  assert.ok(m, "the sed expression that reads the path");
  // the sed expression as a JavaScript one: \( \) are groups there and ( ) are literal
  const re = new RegExp(m[1].replace(/\\\/|\\\(|\\\)|\(|\)/g, (x) => ({ "\\/": "/", "\\(": "(", "\\)": ")", "(": "\\(", ")": "\\)" }[x])));
  const want = "target/debug/build/buriti/0f3a/out/buriti-0f3a", esc = String.fromCharCode(27);
  for (const line of ["  Executable unittests src/main.rs (" + want + ")", esc + "[1m" + esc + "[92m  Executable" + esc + "[0m unittests src/main.rs (" + want + ")"]) {
    assert.strictEqual((re.exec(line) || [])[1], want);
  }
  assert.strictEqual(re.exec("  Executable tests/sheet_child.rs (" + want + ")"), null);
});
test("validate-metal: the verdict accepts the adapter lines the tests print and refuses a bare test name", () => {
  const p = path.join(dir, "validate-metal.yml");
  if (!fs.existsSync(p)) return;
  const m = /grep -qE '([^']*adapter[^']*)' "\$log"/.exec(fs.readFileSync(p, "utf8"));
  assert.ok(m, "the grep of the adapter line");
  const re = new RegExp(m[1]);
  // libtest prints the name of the test without a line break, so the first line of a test is glued to it
  assert.ok(re.test("test gpu::model::tests::gpu_matches_cpu_engine ... adapter Apple Paravirtual device; GPU load 1.7 s; weights 463.1 MiB"));
  assert.ok(re.test("test gpu::model::tests::gpu_prefill_matches_sequential ... adapter Apple Paravirtual device; prefill capacity 64, built in 0.01 s"));
  assert.ok(re.test("test gpu::batch::tests::real_adapter_batch_ops ... [real] adapter: Apple Paravirtual device (Metal)"));
  assert.ok(!re.test("test gpu::batch::tests::real_adapter_batch_ops ... ok"));
});

// ---- retry-mac.yml (a68): asks again for the Mac jobs that never got a machine ----
test("retry-mac: watches every workflow that has a Mac, holds only the right to repeat, and runs nothing of the repository", () => {
  const y = fs.readFileSync(path.join(dir, "retry-mac.yml"), "utf8").replace(/\r\n/g, "\n");
  const watched = y.match(/workflows: \[([^\]]+)\]/)[1].split(",").map((s) => s.trim()).sort();
  const macs = fs.readdirSync(dir).filter((f) => f !== "retry-mac.yml").map((f) => fs.readFileSync(path.join(dir, f), "utf8")).filter((t) => /macos-/.test(t)).map((t) => t.match(/^name:\s*(.+?)\s*$/m)[1]).sort();
  assert.deepStrictEqual(watched, macs);
  assert.match(y, /permissions:\n {2}actions: write\n {2}checks: read\n\n/);
  assert.doesNotMatch(y, /uses:|secrets\.|pull_request/);
  assert.match(y, /not acquired by Runner/);
  // one request per run: a watcher that stays piles up one waiting run per attempt
  assert.doesNotMatch(y, /\n\s*(for try|while) |\nconcurrency:/);
  assert.match(y, /run_attempt < 7/);
  assert.ok(Number(y.match(/timeout-minutes: (\d+)/)[1]) <= 60);
});

// ---- validate-doors.yml (a69): third-party libraries run there, only at pinned versions and hashes ----
const doorsProblems = (t, lock) => {
  const code = t.replace(/\r\n/g, "\n").split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("not manual only");
  if (!/\npermissions:\n  contents: read\n/.test(code) || /: write/.test(code)) bad.push("permissions");
  if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(code)) bad.push("a secret");
  if (/actions\/cache|upload-artifact|download-artifact/.test(code)) bad.push("cache or artifact");
  if (!/if: github\.event\.repository\.private == false/.test(code)) bad.push("runs in the private repository");
  if (!/persist-credentials: false/.test(code)) bad.push("the token stays in the checkout");
  for (const m of code.matchAll(/uses: (\S+)/g)) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(m[1])) bad.push("not pinned: " + m[1]);
  const pip = code.split("\n").filter((l) => /pip install/.test(l));
  if (pip.length !== 1 || !/ --require-hashes\b/.test(pip[0]) || !/ --only-binary :all: /.test(pip[0]) || !/ -r tools\/ci-clients-requirements\.txt/.test(pip[0])) bad.push("libraries not pinned");
  if (/apt-get|brew |npm |npx |curl |wget |docker /.test(code)) bad.push("something else is installed");
  for (const s of code.split("\n      - ").slice(1)) if (/node tools\/ci-doors|cargo build|pip install/.test(s) && !/timeout-minutes: \d+/.test(s)) bad.push("a step without a time limit");
  for (const f of code.match(/tools\/[A-Za-z0-9._-]+\.(?:js|py|txt)/g) || []) if (!fs.existsSync(path.join(dir, "..", "..", f))) bad.push("missing file " + f);
  const items = lock.replace(/\r\n/g, "\n").split("\n").filter((l) => l && !l.startsWith("#") && !l.startsWith("    --hash="));
  if (items.length < 10 || !items.every((l) => /^[a-z0-9-]+==[0-9.]+ \\$/.test(l)) || !/\n    --hash=sha256:[0-9a-f]{64}/.test(lock)) bad.push("the list of libraries");
  return bad;
};
test("validate-doors.yml: manual, read-only, no secret, no cache, the libraries pinned by version and hash", () => {
  const p = path.join(dir, "validate-doors.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8"), lock = fs.readFileSync(path.join(__dirname, "ci-clients-requirements.txt"), "utf8");
  assert.deepStrictEqual(doorsProblems(t, lock), []);
  for (const [a, b] of [[" --require-hashes", ""], ["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], [" --only-binary :all:", ""], ["tools/ci-doors.js", "tools/ci-door.js"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(doorsProblems(t.split(a).join(b), lock).length > 0, "accepted without: " + a);
  }
  assert.ok(doorsProblems(t, lock.replace("openai==3.76.1", "openai>=3")).length > 0, "a loose version was accepted");
});

// ---- validate-continue.yml (a69): a program of other people runs there, with no network outside the machine ----
const continueProblems = (t) => {
  const code = t.replace(/\r\n/g, "\n").split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("not manual only");
  if (!/\npermissions:\n  contents: read\n/.test(code) || /: write/.test(code)) bad.push("permissions");
  if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(code)) bad.push("a secret");
  if (/actions\/cache|upload-artifact|download-artifact/.test(code)) bad.push("cache or artifact");
  if (!/if: github\.event\.repository\.private == false/.test(code)) bad.push("runs in the private repository");
  if (!/persist-credentials: false/.test(code)) bad.push("the token stays in the checkout");
  for (const m of code.matchAll(/uses: (\S+)/g)) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(m[1])) bad.push("not pinned: " + m[1]);
  if (/apt-get|brew |npm |npx |curl |wget |docker |pip /.test(code)) bad.push("something else is installed");
  if (/run:.*\$\{\{/.test(code)) bad.push("an input inside a command");
  // the client starts only without network, without a way to more rights and without the environment of the job
  const runs = code.split("\n").filter((l) => /ci-continue\.js run/.test(l));
  if (runs.length !== 1 || !/^\s*sudo unshare --net -- sh -c 'ip link set lo up && exec setpriv --reuid "\$1" --regid "\$2" --clear-groups --no-new-privs -- env -i /.test(runs[0])) bad.push("the client is not shut in");
  for (const s of code.split("\n      - ").slice(1)) if (/node tools\/ci-continue|ci-continue\.js run|cargo build/.test(s) && !/timeout-minutes: \d+/.test(s)) bad.push("a step without a time limit");
  for (const f of code.match(/tools\/[A-Za-z0-9._-]+\.js/g) || []) if (!fs.existsSync(path.join(dir, "..", "..", f))) bad.push("missing file " + f);
  return bad;
};
test("validate-continue.yml: manual, read-only, and the client runs with no network and no rights", () => {
  const p = path.join(dir, "validate-continue.yml");
  if (!fs.existsSync(p)) return;
  const t = fs.readFileSync(p, "utf8");
  assert.deepStrictEqual(continueProblems(t), []);
  for (const [a, b] of [["sudo unshare --net -- ", "sudo "], [" --no-new-privs", ""], [" --clear-groups", ""], ["env -i ", "env "], ["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], ["timeout-minutes: 50", "x: 1"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(continueProblems(t.split(a).join(b)).length > 0, "accepted without: " + a);
  }
});

// ---- the Mac runner has 7 GB: every job that builds the tests there builds one executable at a time, without debug information (2026-12-27)
const macBuild = (text) => {
  const bad = [];
  const jobs = text.split(/\n {2}(?=[a-z_-]+:\n {4})/);
  for (const j of jobs.filter((x) => /os: macos-|run_mac/.test(x) || /RUNNER_OS" = macOS/.test(x))) {
    if (!j.includes("run build -- cargo test --locked --no-run")) continue;
    if (!/if \[ "\$RUNNER_OS" = macOS \]; then echo "CARGO_PROFILE_DEV_DEBUG=0" >> "\$GITHUB_ENV"; fi/.test(j)) bad.push("debug information");
    const unit = j.indexOf("run build_unit -- cargo test --locked --bin buriti --no-run");
    if (unit < 0 || unit > j.indexOf("run build -- cargo test --locked --no-run")) bad.push("two big executables at once");
  }
  return bad;
};
for (const f of ["ci.yml", "validate-real.yml", "validate-models.yml"]) {
  test(f + ": the Mac jobs build one executable at a time and without debug information", () => {
    const p = path.join(dir, f);
    if (!fs.existsSync(p)) return;
    const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
    assert.ok(t.includes("run build_unit --"), "the check found the step");
    assert.deepStrictEqual(macBuild(t), []);
    assert.deepStrictEqual(macBuild(t.replaceAll("CARGO_PROFILE_DEV_DEBUG=0", "X=0")).length > 0, true);
    assert.deepStrictEqual(macBuild(t.replaceAll("run build_unit --", "run other --")).length > 0, true);
  });
}
