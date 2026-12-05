// Targets we cannot run (D163, workflow validate-targets.yml): records, per target, whether `cargo check` passes, the first lines
// of the first error and the wall time. A failure is a FINDING (it prepares the Android and iOS plan of the ROADMAP), not a bug of
// the workflow: every command runs through `run`, which never fails the job (only `gate` does, and only for the host control).
//
//   node tools/ci-targets.js run <name> <triple> [--kind control|target|features] [--note "text"] -- <command...>
//   node tools/ci-targets.js skip <name> <triple> <reason...>      (a target that is not feasible on this runner, with the reason)
//   node tools/ci-targets.js gate                                  (fails when a `control` entry failed: the plain host check)
//   node tools/ci-targets.js --self-test
// Files: <out>/targets/<name>.json and .log, with <out> = $BURITI_CI_OUT (default ci-out). Report section: `targets`.
// Nothing is linked and nothing runs: `cargo check` type-checks (and runs build scripts, which compile the C code of crates such as
// `ring` for the target: that is the part that needs a cross C compiler).
"use strict";
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const SCHEMA = "buriti-targets/1";
const ANSI = /\x1b\[[0-9;]*[A-Za-z]/g;
const stripAnsi = (s) => String(s).replace(ANSI, "");
const FIRST_ERROR_LINES = 15;

// The first error of a cargo run: from the first line `error...:` that is not the final "could not compile" summary, 15 lines at most.
function firstError(text) {
  const lines = stripAnsi(text).split(/\r?\n/);
  let at = lines.findIndex((l) => /^error(\[E\d+\])?:/.test(l) && !/^error: (could not compile|aborting due to)/.test(l));
  if (at < 0) at = lines.findIndex((l) => /^error/.test(l));
  if (at < 0) {
    // no cargo error line (rustup could not add the target, a tool is missing...): the last non-empty lines say why
    const tail = lines.filter((l) => l.trim()).slice(-FIRST_ERROR_LINES);
    return { lines: tail, summary: tail.length ? "no `error:` line; last output shown" : "no output" };
  }
  const chunk = lines.slice(at, at + FIRST_ERROR_LINES);
  return { lines: chunk, summary: chunk[0].slice(0, 200) };
}
// crates that did not compile or whose build script failed, and how many rustc errors the program itself has
function failedCrates(text) {
  const t = stripAnsi(text);
  const set = new Set();
  let m;
  const re1 = /failed to run custom build command for `([^`]+)`/g;
  while ((m = re1.exec(t))) set.add("build script of " + m[1]);
  const re2 = /could not compile `([^`]+)`/g;
  while ((m = re2.exec(t))) set.add(m[1]);
  const errors = (t.match(/^error(\[E\d+\])?:(?! could not compile| aborting due to)/gm) || []).length;
  return { crates: [...set].slice(0, 20), rustc_errors: errors };
}

function record(outDir, rec) {
  const d = path.join(outDir, "targets");
  fs.mkdirSync(d, { recursive: true });
  fs.writeFileSync(path.join(d, rec.name + ".json"), JSON.stringify(rec, null, 1) + "\n");
}

function run(outDir, name, triple, kind, note, cmd) {
  const t0 = Date.now();
  const chunks = [];
  let size = 0;
  const keep = (b) => { chunks.push(b); size += b.length; while (size > 3_000_000 && chunks.length > 1) size -= chunks.shift().length; };
  const finish = (code, extra) => {
    const text = Buffer.concat(chunks).toString("utf8") + (extra || "");
    const ok = code === 0;
    const rec = { schema: SCHEMA, name, triple, kind, command: cmd.join(" "), status: ok ? "pass" : "FAIL", exit_code: code, seconds: Math.round((Date.now() - t0) / 100) / 10, note: note || undefined };
    if (!ok) { const fe = firstError(text); rec.first_error = fe.lines; rec.first_error_summary = fe.summary; Object.assign(rec, failedCrates(text)); }
    fs.mkdirSync(path.join(outDir, "targets"), { recursive: true });
    fs.writeFileSync(path.join(outDir, "targets", name + ".log"), stripAnsi(text).split(/\r?\n/).slice(-300).join("\n"));
    record(outDir, rec);
    console.log(`[ci-targets] ${name} (${triple}): ${rec.status} in ${rec.seconds} s`);
    process.exit(0);
  };
  const ch = spawn(cmd[0], cmd.slice(1), { stdio: ["ignore", "pipe", "pipe"], shell: false });
  ch.stdout.on("data", (d) => { process.stdout.write(d); keep(d); });
  ch.stderr.on("data", (d) => { process.stderr.write(d); keep(d); });
  ch.on("error", (e) => finish(127, `\nerror: could not start ${cmd[0]}: ${e.message}\n`));
  ch.on("close", (code, sig) => finish(code === null ? 128 : code, sig ? `\nerror: ended by signal ${sig}\n` : ""));
}

function skip(outDir, name, triple, reason) {
  record(outDir, { schema: SCHEMA, name, triple, kind: "target", status: "skipped", reason });
  console.log(`[ci-targets] ${name} (${triple}): skipped: ${reason}`);
}

function readAll(dir) {
  const d = path.join(dir, "targets");
  let files = [];
  try { files = fs.readdirSync(d).filter((f) => f.endsWith(".json")); } catch (_) {}
  const out = [];
  for (const f of files.sort()) { try { out.push(JSON.parse(fs.readFileSync(path.join(d, f), "utf8"))); } catch (_) { out.push({ name: f, status: "unreadable" }); } }
  return out;
}

// ---------- report section `targets`
function section(dir) {
  const rs = readAll(dir);
  if (!rs.length) return { targets: { status: "not run" } };
  const count = (s) => rs.filter((r) => r.status === s).length;
  return {
    targets: {
      status: "measured",
      note: "cargo check (no linking, nothing runs) of the program and its tests, per target. A FAIL is a finding for the Android/iOS plan (ROADMAP), not a bug of the workflow. 'skipped' = not feasible on that runner, with the reason. Wall times are one run on a shared runner.",
      summary: { pass: count("pass"), fail: count("FAIL"), skipped: count("skipped") },
      results: rs.map((r) => ({ name: r.name, triple: r.triple, kind: r.kind, status: r.status, seconds: r.seconds, exit_code: r.exit_code, command: r.command, note: r.note, reason: r.reason, first_error_summary: r.first_error_summary, first_error: r.first_error, failed_crates: r.crates, rustc_errors: r.rustc_errors })),
    },
  };
}
function render(L, r) {
  const x = r.targets;
  if (!x || x.status === "not run") return;
  L.push("## Targets that cannot be run (cargo check; D163)");
  L.push(`- ${x.summary.pass} pass, ${x.summary.fail} FAIL, ${x.summary.skipped} skipped. ${x.note}`);
  L.push("");
  L.push("| name | target | status | seconds | first error |");
  L.push("|---|---|---|---|---|");
  for (const t of x.results) L.push(`| ${t.name} | ${t.triple} | ${t.status} | ${t.seconds ?? ""} | ${String(t.first_error_summary || t.reason || "").replace(/\|/g, "/").slice(0, 120)} |`);
  for (const t of x.results.filter((q) => q.status === "FAIL")) {
    L.push("");
    L.push(`### ${t.name} (${t.triple}): first error${t.failed_crates && t.failed_crates.length ? " (failed: " + t.failed_crates.join(", ") + (t.rustc_errors ? "; " + t.rustc_errors + " rustc error(s)" : "") + ")" : ""}`);
    L.push("```text");
    for (const l of t.first_error || []) L.push(l);
    L.push("```");
  }
  L.push("");
}

// ---------- self-test
const SAMPLE_BUILD = [
  "   Compiling ring v0.17.14", "error: failed to run custom build command for `ring v0.17.14`", "", "Caused by:", "  process didn't exit successfully: `/t/build-script-build` (exit status: 101)",
  "  --- stderr", "  error occurred in cc-rs: failed to find tool \"aarch64-linux-android-clang\": No such file or directory (os error 2)", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "",
  "error: could not compile `ring`", "",
].join("\n");
const SAMPLE_RUSTC = ["   Compiling buriti v0.3.0", "\x1b[0m\x1b[1m\x1b[38;5;9merror[E0425]\x1b[0m: cannot find function `foo` in module `libc`", " --> src/x.rs:10:5", "  |", "10|   libc::foo();", "error: could not compile `buriti` (bin \"buriti\") due to 1 previous error", ""].join("\n");
function selfTest() {
  const assert = require("assert");
  const a = firstError(SAMPLE_BUILD);
  assert.strictEqual(a.lines.length, FIRST_ERROR_LINES, "15 lines of the first error");
  assert.ok(/failed to run custom build command for `ring/.test(a.lines[0]), "starts at the FIRST error, not at the summary");
  assert.ok(!/could not compile/.test(a.lines[0]));
  const b = firstError(SAMPLE_RUSTC);
  assert.ok(/^error\[E0425\]: cannot find function/.test(b.lines[0]), "ANSI codes removed");
  assert.ok(b.lines.length <= FIRST_ERROR_LINES);
  const c = failedCrates(SAMPLE_BUILD);
  assert.deepStrictEqual(c.crates, ["build script of ring v0.17.14", "ring"]);
  assert.strictEqual(failedCrates(SAMPLE_RUSTC).rustc_errors, 1, "the summary line is not an error of its own");
  const d = firstError("info: component 'rust-std' for target 'x' is not available\nwarning: w\n");
  assert.ok(/no `error:` line/.test(d.summary), "no cargo error: the tail is shown");
  const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "cit-"));
  assert.strictEqual(section(dir).targets.status, "not run");
  record(dir, { name: "t1", triple: "x86_64-unknown-linux-musl", kind: "target", status: "FAIL", seconds: 1.5, first_error: ["error: x"], first_error_summary: "error: x" });
  record(dir, { name: "t2", triple: "aarch64-apple-ios", kind: "target", status: "pass", seconds: 2 });
  skip(dir, "t3", "aarch64-unknown-linux-gnu", "no cross gcc");
  const s = section(dir).targets;
  assert.deepStrictEqual(s.summary, { pass: 1, fail: 1, skipped: 1 });
  const L = [];
  render(L, { targets: s });
  assert.ok(L.join("\n").includes("### t1") && L.join("\n").includes("| t3 |"));
  console.log("ci-targets self-test: ok");
}

module.exports = { firstError, failedCrates, section, render, readAll, record, selfTest, SCHEMA, SAMPLE_BUILD, SAMPLE_RUSTC };

if (require.main === module) {
  const a = process.argv.slice(2);
  const out = process.env.BURITI_CI_OUT || "ci-out";
  if (a[0] === "--self-test") selfTest();
  else if (a[0] === "run") {
    const i = a.indexOf("--");
    if (!a[1] || !a[2] || i < 0 || i === a.length - 1) { console.error("usage: run <name> <triple> [--kind k] [--note text] -- <command...>"); process.exit(2); }
    const opt = (n, d) => { const j = a.indexOf("--" + n); return j >= 0 && j < i && a[j + 1] ? a[j + 1] : d; };
    run(out, a[1], a[2], opt("kind", "target"), opt("note", ""), a.slice(i + 1));
  } else if (a[0] === "skip") {
    if (!a[1] || !a[2] || !a[3]) { console.error("usage: skip <name> <triple> <reason...>"); process.exit(2); }
    skip(out, a[1], a[2], a.slice(3).join(" "));
  } else if (a[0] === "gate") {
    const bad = readAll(out).filter((r) => r.kind === "control" && r.status !== "pass");
    if (bad.length) { console.log("[ci-targets] the host control failed: " + bad.map((r) => r.name).join(", ")); process.exit(1); }
    console.log("[ci-targets] the host control passed");
  } else { console.error("usage: see the header of tools/ci-targets.js"); process.exit(2); }
}
