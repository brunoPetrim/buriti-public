// node --test tools/ci-targets.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");
const T = require("./ci-targets.js");

test("the built-in self-test passes", () => { T.selfTest(); });

test("the first error starts at the first error line, not at the final summary", () => {
  const r = T.firstError(T.SAMPLE_BUILD);
  assert.match(r.lines[0], /^error: failed to run custom build command for `ring/);
  assert.strictEqual(r.lines.length, 15);
});

test("run records a pass and a failure with the real exit code, and never fails the job", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cit-run-"));
  const script = path.join(__dirname, "ci-targets.js");
  const env = { ...process.env, BURITI_CI_OUT: dir };
  const ok = spawnSync(process.execPath, [script, "run", "good", "x86_64-unknown-linux-gnu", "--kind", "control", "--", process.execPath, "-e", "console.log('fine')"], { env, encoding: "utf8" });
  assert.strictEqual(ok.status, 0);
  const bad = spawnSync(process.execPath, [script, "run", "bad", "aarch64-linux-android", "--", process.execPath, "-e", "console.error('error: failed to run custom build command for `ring v1`'); process.exit(101)"], { env, encoding: "utf8" });
  assert.strictEqual(bad.status, 0, "the step itself always succeeds");
  const rs = Object.fromEntries(T.readAll(dir).map((r) => [r.name, r]));
  assert.strictEqual(rs.good.status, "pass");
  assert.strictEqual(rs.bad.status, "FAIL");
  assert.strictEqual(rs.bad.exit_code, 101);
  assert.match(rs.bad.first_error_summary, /ring/);
  assert.deepStrictEqual(rs.bad.crates, ["build script of ring v1"]);
  // a command that does not exist is a failure with the reason, not a crash
  spawnSync(process.execPath, [script, "run", "none", "t", "--", "this-command-does-not-exist-xyz"], { env });
  assert.strictEqual(T.readAll(dir).find((r) => r.name === "none").status, "FAIL");
  // the gate fails only for a failed control
  assert.strictEqual(spawnSync(process.execPath, [script, "gate"], { env }).status, 0);
  spawnSync(process.execPath, [script, "run", "ctl", "host", "--kind", "control", "--", process.execPath, "-e", "process.exit(3)"], { env });
  assert.strictEqual(spawnSync(process.execPath, [script, "gate"], { env }).status, 1);
});

test("the report section counts pass, FAIL and skipped", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cit-sec-"));
  T.record(dir, { name: "a", triple: "t", kind: "target", status: "pass", seconds: 1 });
  T.record(dir, { name: "b", triple: "t", kind: "target", status: "FAIL", first_error: ["error: boom"], first_error_summary: "error: boom" });
  T.record(dir, { name: "c", triple: "t", kind: "target", status: "skipped", reason: "r" });
  assert.deepStrictEqual(T.section(dir).targets.summary, { pass: 1, fail: 1, skipped: 1 });
});
