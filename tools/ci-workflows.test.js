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
