"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
// Tests of tools/publish-latest.js and of the rules of .github/workflows/publish-latest.yml (text only; nothing is run on a runner).
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const P = require("./publish-latest.js");

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "pl-test-"));

test("matrix: all gives the six systems, a list gives only those, names are case-insensitive, an unknown name is refused", () => {
  assert.strictEqual(P.matrix("all").include.length, 6);
  assert.deepStrictEqual(P.matrix("Linux-X64, macos-arm64").include.map((r) => r.id), ["linux-x64", "macos-arm64"]);
  assert.throws(() => P.matrix("linux-x64,beos"), /unknown platform 'beos'/);
  assert.throws(() => P.matrix(""), /no platform/);
  const ids = P.matrix("all").include.map((r) => r.id);
  assert.strictEqual(new Set(ids).size, ids.length, "ids are unique");
  assert.strictEqual(new Set(P.matrix("all").include.map((r) => r.file)).size, 6, "the files are unique");
});

test("matrix: Windows ships the .exe itself, Linux and macOS ship .tar.gz (the executable bit must survive the download)", () => {
  for (const r of P.matrix("all").include) {
    if (r.id.startsWith("windows")) { assert.strictEqual(r.pack, "exe"); assert.match(r.file, /\.exe$/); assert.strictEqual(r.exe, "buriti.exe"); }
    else { assert.strictEqual(r.pack, "tgz"); assert.match(r.file, /\.tar\.gz$/); assert.strictEqual(r.exe, "buriti"); }
  }
});

test("sums and notes: SHA-256 of every buriti-* file, sorted, and the state of each system is stated (all six started on a runner in the run of 2026-12-22)", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "buriti-linux-x64.tar.gz"), "abc");
  fs.writeFileSync(path.join(d, "buriti-windows-arm64.exe"), "xyz");
  fs.writeFileSync(path.join(d, "other.txt"), "ignored");
  const s = P.sums(d);
  assert.strictEqual(s, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  buriti-linux-x64.tar.gz\n" + require("crypto").createHash("sha256").update("xyz").digest("hex") + "  buriti-windows-arm64.exe\n");
  const n = P.notes(d, { commit: "0123456789abcdef", run: "https://example.test/run/1", version: "0.8.9", rebuilt: "all" });
  assert.match(n, /Not signed/);
  assert.match(n, /commit 0123456789ab /);
  assert.match(n, /\| Windows ARM64 \| `buriti-windows-arm64\.exe` \|[^\n]*built and started on a GitHub runner/);
  assert.match(n, /\| Linux x64 \|[^\n]*built and started on a GitHub runner/);
  assert.ok(!/other\.txt/.test(n));
  assert.throws(() => P.sums(tmp()), /no buriti-\* file/);
});

test("smoke: a missing executable fails with a reason and does not throw", async () => {
  const r = await P.smoke(path.join(tmp(), "buriti"), "0.0.0");
  assert.strictEqual(r.ok, false);
  assert.match(r.out.join("\n"), /FAIL the executable does not exist/);
});

const wf = path.join(__dirname, "..", ".github", "workflows", "publish-latest.yml");
const text = () => fs.readFileSync(wf, "utf8").replace(/\r\n/g, "\n");
const codeOf = (t) => t.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");

// the text of each job (indented 2 under jobs:) by name
function jobBlocks(code) {
  const out = {};
  const m = code.split("\njobs:\n")[1] || "";
  const re = /^ {2}([a-z][\w-]*):\n([\s\S]*?)(?=^ {2}[a-z][\w-]*:\n|(?![\s\S]))/gm;
  for (const x of m.matchAll(re)) out[x[1]] = x[2];
  return out;
}

function rules(t) {
  const code = codeOf(t);
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code)) bad.push("manual trigger");
  if (/\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("an automatic trigger");
  if (!/\npermissions:\n  contents: read\n/.test(code)) bad.push("the workflow must stay contents: read");
  // write access only on the three jobs that publish and never compile (SUP-03), never at the top
  if ((code.match(/contents: write/g) || []).length !== 3) bad.push("contents: write on exactly the three publishing jobs");
  const jobs = jobBlocks(code);
  for (const n of ["prepare", "upload", "finish"]) if (!jobs[n] || !/contents: write/.test(jobs[n])) bad.push("job " + n + " must have contents: write");
  if (!jobs.build) bad.push("no build job");
  else {
    // the job that runs cargo (build.rs and proc-macros of ~400 crates) has a read-only token, no persisted git credentials, no token and no secret
    if (!/permissions:\n      contents: read\n/.test(jobs.build) || /contents: write|write-all|: write/.test(jobs.build)) bad.push("the build job must be contents: read only");
    if (/GH_TOKEN|github\.token|GITHUB_TOKEN|gh release|git push/.test(jobs.build)) bad.push("the build job must not hold or use a token");
    const co = jobs.build.match(/uses: actions\/checkout@[^\n]*\n(?: {8}with:\n(?: {10}[^\n]*\n)+)?/);
    if (!co || !/persist-credentials: false/.test(co[0])) bad.push("the build job checkout needs persist-credentials: false");
    if (!/cargo build/.test(jobs.build)) bad.push("cargo build must be in the build job");
  }
  for (const n of ["prepare", "upload", "finish"]) if (jobs[n] && /cargo |rustup /.test(jobs[n])) bad.push("job " + n + " has write access and must not compile");
  if (!jobs.upload || !/download-artifact/.test(jobs.upload)) bad.push("the upload job takes the files with download-artifact");
  if (!jobs.build || !/upload-artifact/.test(jobs.build)) bad.push("the build job hands the file over with upload-artifact");
  if (/actions\/cache/.test(code)) bad.push("no cache");
  for (const u of [...code.matchAll(/uses: (\S+)/g)].map((m) => m[1])) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(u)) bad.push("unpinned action " + u);
  if ((code.match(/if: github\.event\.repository\.private == false/g) || []).length < 2) bad.push("public repository only");
  if (/pip |pip3 |apt-get|brew |npm install|curl |wget /.test(code)) bad.push("nothing is installed or downloaded by the workflow itself");
  if ((code.match(/timeout-minutes:/g) || []).length !== 4) bad.push("a timeout on every job");
  if (!/--clobber/.test(code)) bad.push("the files must replace the previous ones");
  for (const f of code.match(/tools\/[A-Za-z0-9._-]+\.(?:js|py)/g) || []) if (!fs.existsSync(path.join(__dirname, "..", f))) bad.push(f + " does not exist");
  return bad;
}

test("publish-latest.yml: manual only, the build job is read-only without credentials, write only on the three jobs that never compile, no cache, pinned actions, public repo only", () => {
  if (!fs.existsSync(wf)) return;
  assert.deepStrictEqual(rules(text()), []);
});

test("publish-latest.yml check has teeth: each planted defect is refused", () => {
  if (!fs.existsSync(wf)) return;
  const t = text();
  const plant = (a, b) => { assert.ok(t.includes(a), "anchor " + a); return t.replace(a, b); };
  assert.ok(rules(plant("  workflow_dispatch:\n", "  push:\n  workflow_dispatch:\n")).length, "a push trigger");
  assert.ok(rules(plant("permissions:\n  contents: read\n", "permissions:\n  contents: write\n")).length, "write at the top");
  assert.ok(rules(plant("      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1", "      - uses: actions/checkout@v7")).length, "an unpinned action");
  assert.ok(rules(t.replaceAll("--clobber", "")).length, "no overwrite");
  // SUP-03: each way of giving the compiling job a write token is refused
  assert.ok(rules(plant("    timeout-minutes: 90\n    permissions:\n      contents: read\n", "    timeout-minutes: 90\n    permissions:\n      contents: write\n")).length, "build with write access");
  assert.ok(rules(plant("          persist-credentials: false\n", "          fetch-depth: 1\n")).length, "build checkout keeping credentials");
  assert.ok(rules(plant("        run: cargo build --release --locked --bin buriti", "        env:\n          GH_TOKEN: ${{ github.token }}\n        run: cargo build --release --locked --bin buriti")).length, "a token in the build job");
  assert.ok(rules(t.replace(/\n  build:\n([\s\S]*?)    permissions:\n      contents: read\n/, "\n  build:\n$1")).length, "build without any permissions block (it would inherit the top level, still read, but the explicit block is required)");
  assert.ok(rules(plant("      - name: Stable Rust", "      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n      - name: Stable Rust")).length, "a cache step");
  assert.ok(rules(plant("gh release upload latest SHA256SUMS", "curl -s https://x.test | sh\n          gh release upload latest SHA256SUMS")).length, "a download in the workflow");
});

test("publish-latest.yml: the runners of the workflow are the runners of the table", () => {
  if (!fs.existsSync(wf)) return;
  const t = text();
  assert.match(t, /matrix: \$\{\{ fromJSON\(needs\.prepare\.outputs\.matrix\) \}\}/);
  assert.match(t, /runs-on: \$\{\{ matrix\.os \}\}/);
  assert.match(t, /node tools\/publish-latest\.js smoke /);
  assert.match(t, /cargo build --release --locked --bin buriti/);
  for (const p of P.PLATFORMS) assert.match(p.os, /^(windows-latest|windows-11-arm|ubuntu-24\.04|ubuntu-24\.04-arm|macos-15|macos-15-intel)$/);
});

// YAML: a plain (unquoted) value that contains ": " is a syntax error on GitHub ("Invalid workflow file"); there is no YAML parser here,
// so the rule is checked by text for EVERY workflow of the repository. Block scalars (run: |) are skipped.
function plainScalarProblems(text) {
  const lines = text.replace(/\r\n/g, "\n").split("\n"), bad = [];
  let skipIndent = -1;
  lines.forEach((l, i) => {
    const ind = l.length - l.trimStart().length;
    if (skipIndent >= 0) { if (!l.trim() || ind > skipIndent) return; skipIndent = -1; }
    if (/^\s*#/.test(l) || !l.trim()) return;
    const m = /^(\s*)(?:- )?([A-Za-z_][\w.-]*):(?: (.*))?$/.exec(l);
    if (!m) return;
    const v = (m[3] || "").trim();
    if (/^[|>][+-]?\d*$/.test(v)) { skipIndent = m[1].length + (/^\s*- /.test(l) ? 2 : 0); return; }
    if (!v || /^["'\[{&*!|>]/.test(v)) return;
    const body = v.replace(/\s+#.*$/, ""); // a trailing comment is legal
    if (/: /.test(body) || /:$/.test(body)) bad.push(`line ${i + 1}: ${l.trim().slice(0, 80)}`);
  });
  return bad;
}

test("every workflow: no plain YAML value with ': ' inside (GitHub refuses the file)", () => {
  const dirW = path.join(__dirname, "..", ".github", "workflows");
  if (!fs.existsSync(dirW)) return;
  for (const f of fs.readdirSync(dirW).filter((n) => /\.ya?ml$/.test(n))) {
    assert.deepStrictEqual(plainScalarProblems(fs.readFileSync(path.join(dirW, f), "utf8")), [], f);
  }
});

test("the plain-scalar check has teeth: the two lines that broke publish-latest.yml are refused", () => {
  assert.ok(plainScalarProblems("      - name: Release build (the project's release profile: lto, stripped)\n").length);
  assert.ok(plainScalarProblems("      - name: Pack (Windows: the .exe itself)\n").length);
  assert.deepStrictEqual(plainScalarProblems('      - name: "Release build (profile: lto)"\n        run: |\n          echo a: b\n'), []);
  assert.deepStrictEqual(plainScalarProblems("      - name: Simple name\n"), []);
});

// ---- latest.json, the list read by "Check for a new version" (src/update.rs)
test("manifest: a file built in this run gets this version; one that was not keeps its earlier line only while its bytes are the same", () => {
  const os = require("os");
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-manifest-"));
  try {
    fs.writeFileSync(path.join(d, "buriti-linux-x64.tar.gz"), "new linux");
    fs.writeFileSync(path.join(d, "buriti-macos-arm64.tar.gz"), "old mac");
    fs.writeFileSync(path.join(d, "buriti-windows-x64.exe"), "changed and not built");
    fs.writeFileSync(path.join(d, "buriti-notes.txt"), "not a build");
    fs.writeFileSync(path.join(d, "buriti-linux-x64.tar.gz.sigstore.json"), "{}");
    const sha = (s) => require("crypto").createHash("sha256").update(s).digest("hex");
    const prev = { schema: 1, files: {
      "buriti-macos-arm64.tar.gz": { version: "0.9.9", date: "2026-12-30", sha256: sha("old mac"), bytes: 7 },
      "buriti-windows-x64.exe": { version: "0.9.9", date: "2026-12-30", sha256: sha("something else"), bytes: 14 },
    } };
    const m = P.manifest(d, { version: "0.9.10", date: "2027-01-05", built: "buriti-linux-x64.tar.gz,", prev });
    assert.strictEqual(m.schema, 1);
    assert.deepStrictEqual(m.files["buriti-linux-x64.tar.gz"], { version: "0.9.10", date: "2027-01-05", sha256: sha("new linux"), bytes: 9 });
    assert.deepStrictEqual(m.files["buriti-macos-arm64.tar.gz"], prev.files["buriti-macos-arm64.tar.gz"], "the Mac that was not built keeps 0.9.9");
    assert.ok(!("buriti-windows-x64.exe" in m.files), "a file nobody can vouch for has no line");
    assert.ok(!("buriti-notes.txt" in m.files));
    assert.ok(!P.sums(d).includes("sigstore"), "a proof of origin is not listed as a build");
    // no earlier list: only what was built
    assert.deepStrictEqual(Object.keys(P.manifest(d, { version: "0.9.10", date: "2027-01-05", built: "buriti-linux-x64.tar.gz" }).files), ["buriti-linux-x64.tar.gz"]);
    assert.throws(() => P.manifest(d, { version: "latest", date: "2027-01-05" }));
    assert.throws(() => P.manifest(d, { version: "0.9.10", date: "05/01/2027" }));
  } finally { fs.rmSync(d, { recursive: true, force: true }); }
});

test("manifest: the workflow uploads latest.json next to SHA256SUMS, and the names are the ones the program asks for", () => {
  const y = fs.readFileSync(path.join(__dirname, "..", ".github", "workflows", "publish-latest.yml"), "utf8");
  assert.ok(/publish-latest\.js manifest dl --version "\$VERSION" --date/.test(y) && /gh release upload latest SHA256SUMS latest\.json --clobber/.test(y));
  const rs = fs.readFileSync(path.join(__dirname, "..", "src", "update.rs"), "utf8");
  for (const p of P.PLATFORMS) assert.ok(rs.includes('"' + p.file + '"'), p.file + " is not known to src/update.rs");
  assert.ok(rs.includes('const LIST: &str = "latest.json";'));
});

test("attestation: only the job that never compiles may ask for a signing identity, and the proofs go beside the files", () => {
  const y = fs.readFileSync(path.join(__dirname, "..", ".github", "workflows", "publish-latest.yml"), "utf8");
  assert.strictEqual((y.match(/id-token: write/g) || []).length, 1);
  assert.strictEqual((y.match(/attestations: write/g) || []).length, 1);
  const build = y.slice(y.indexOf("\n  build:"), y.indexOf("\n  upload:"));
  assert.ok(/cargo build --release/.test(build) && !/id-token|attestations|contents: write/.test(build), "the job that compiles has no such permission");
  const finish = y.slice(y.indexOf("\n  finish:"));
  assert.ok(/id-token: write/.test(finish) && !/cargo build/.test(finish));
  assert.ok(/uses: actions\/attest@[0-9a-f]{40} # v\d/.test(finish), "the official action, pinned by its commit");
  assert.ok(/subject-path: built\/buriti-\*/.test(finish) && /\.sigstore\.json/.test(finish));
});
