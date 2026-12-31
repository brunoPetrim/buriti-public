#!/usr/bin/env node
"use strict";
// Helper of the manual workflow .github/workflows/publish-latest.yml (public repository only): builds the matrix of platforms, smoke-tests the
// release executable that the runner just compiled, writes SHA256SUMS and the notes of the fixed release `latest`.
// Own code only: nothing third-party is executed or downloaded here. Nothing is signed (owner decision, 2026-12-22: wider testing first).
//
//   node tools/publish-latest.js matrix <all | id,id,...>        prints {"include":[...]} for strategy.matrix (unknown id: exit 1)
//   node tools/publish-latest.js smoke <exe> [--expect <x.y.z>]  --version, then the program starts, answers on 127.0.0.1 and is stopped (own pid)
//   node tools/publish-latest.js sums <dir>                      prints the SHA256SUMS text of every buriti-* file in <dir>
//   node tools/publish-latest.js notes <dir> --commit <sha> --run <url> --version <x.y.z> --rebuilt <ids>   prints the release notes (markdown)
//   node tools/publish-latest.js manifest <dir> --version <x.y.z> --date <YYYY-MM-DD> --built <names> --prev <latest.json>   prints latest.json
//   node tools/publish-latest.js proofs <dir> --ref <git ref> [--exe <buriti>]   every file of <dir>/latest.json and its <file>.sigstore.json
//                                              are given to `<exe> --verify-proof`: exit 1 when the program itself would refuse an update

const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const http = require("http");
const { spawnSync } = require("child_process");

// id -> runner image, executable name, how it is packed. Linux and macOS are packed in .tar.gz so that the executable bit survives the download.
const PLATFORMS = [
  { id: "windows-x64", label: "Windows x64", os: "windows-latest", exe: "buriti.exe", pack: "exe", file: "buriti-windows-x64.exe", tested: "ci" },
  { id: "windows-arm64", label: "Windows ARM64", os: "windows-11-arm", exe: "buriti.exe", pack: "exe", file: "buriti-windows-arm64.exe", tested: "ci" },
  { id: "linux-x64", label: "Linux x64", os: "ubuntu-24.04", exe: "buriti", pack: "tgz", file: "buriti-linux-x64.tar.gz", tested: "ci" },
  { id: "linux-arm64", label: "Linux ARM64", os: "ubuntu-24.04-arm", exe: "buriti", pack: "tgz", file: "buriti-linux-arm64.tar.gz", tested: "ci" },
  { id: "macos-arm64", label: "macOS Apple Silicon", os: "macos-15", exe: "buriti", pack: "tgz", file: "buriti-macos-arm64.tar.gz", tested: "ci" },
  { id: "macos-x64", label: "macOS Intel", os: "macos-15-intel", exe: "buriti", pack: "tgz", file: "buriti-macos-x64.tar.gz", tested: "ci" },
];

function matrix(list) {
  const want = (list == null ? "all" : String(list)).split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
  if (!want.length) throw new Error("no platform given (use all or a list of ids)");
  const ids = new Set(PLATFORMS.map((p) => p.id));
  for (const w of want) if (w !== "all" && !ids.has(w)) throw new Error(`unknown platform '${w}' (known: ${[...ids].join(", ")})`);
  const rows = want.includes("all") ? PLATFORMS : PLATFORMS.filter((p) => want.includes(p.id));
  return { include: rows.map((p) => ({ id: p.id, label: p.label, os: p.os, exe: p.exe, pack: p.pack, file: p.file })) };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const freePort = () => new Promise((res, rej) => { const s = require("net").createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });
const get = (port, p, token) => new Promise((res, rej) => {
  const req = http.get({ host: "127.0.0.1", port, path: p, headers: { "X-Buriti-Token": token || "" }, timeout: 10000 }, (r) => {
    let b = ""; r.setEncoding("utf8"); r.on("data", (d) => (b += d)); r.on("end", () => res({ status: r.statusCode, body: b }));
  });
  req.on("error", rej); req.on("timeout", () => req.destroy(new Error("timeout")));
});

// The executable must run for real: prints its version, starts on a free loopback port with a temporary data folder, serves the web page and
// the program settings route, and is stopped by its own pid. No model is loaded and nothing is downloaded (the program does not by itself).
async function smoke(exe, expect) {
  const out = [];
  const fail = (m) => { out.push("FAIL " + m); return { ok: false, out }; };
  if (!fs.existsSync(exe)) return fail("the executable does not exist: " + path.basename(exe));
  const v = spawnSync(exe, ["--version"], { encoding: "utf8", timeout: 30000 });
  if (v.status !== 0) return fail(`--version exited with ${v.status}: ${String(v.stderr || v.error || "").slice(0, 200)}`);
  out.push("version: " + String(v.stdout).trim().slice(0, 200));
  if (expect && !String(v.stdout).includes(expect)) return fail(`--version does not mention ${expect}`);
  const { launch } = require("./app-smoke.js");
  const home = fs.mkdtempSync(path.join(require("os").tmpdir(), "buriti-publish-"));
  const app = await launch({ exe, env: { BURITI_HOME: home, BURITI_PORT: String(await freePort()), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin") }, timeoutMs: 90000 });
  try {
    if (!app.ok) return fail("the program did not print its address: " + app.log().slice(0, 300).replace(/\s+/g, " "));
    out.push(`started on 127.0.0.1:${app.port} in ${app.startup_ms} ms`);
    const page = await get(app.port, "/", app.token);
    if (page.status !== 200 || !/<html/i.test(page.body) || !/Buriti/.test(page.body)) return fail(`the web page answered ${page.status} without the Buriti page`);
    out.push(`web page: ${page.status}, ${page.body.length} bytes`);
    const st = await get(app.port, "/api/settings", app.token);
    if (st.status !== 200) return fail(`/api/settings answered ${st.status}`);
    out.push("/api/settings: 200");
    return { ok: true, out };
  } finally {
    await app.stop();
    try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {}
  }
}

const sha256 = (f) => crypto.createHash("sha256").update(fs.readFileSync(f)).digest("hex");
function listAssets(dir) {
  // the proofs of origin (<file>.sigstore.json) lie beside the files and are not builds
  return fs.readdirSync(dir).filter((n) => /^buriti-/.test(n) && !/\.sigstore\.json$/.test(n) && fs.statSync(path.join(dir, n)).isFile()).sort();
}
function sums(dir) {
  const names = listAssets(dir);
  if (!names.length) throw new Error("no buriti-* file in " + dir);
  return names.map((n) => `${sha256(path.join(dir, n))}  ${n}`).join("\n") + "\n";
}

// The list the program reads when the person presses "Check for a new version" (src/update.rs): for every file its version, the day it was
// published, its size and its SHA-256. A file built in THIS run gets this run's version and day. A file that was not built keeps its line of
// the previous list, but only while its bytes are still the ones that line describes; otherwise it has no line (the program then says that
// there is no ready-made build, which is better than naming a version the file is not).
function manifest(dir, o) {
  if (!/^\d+\.\d+\.\d+$/.test(String(o.version))) throw new Error("--version must be x.y.z");
  if (!/^\d{4}-\d{2}-\d{2}$/.test(String(o.date))) throw new Error("--date must be YYYY-MM-DD");
  const built = new Set(String(o.built || "").split(/[\s,]+/).filter(Boolean));
  const prev = o.prev && o.prev.schema === 1 && o.prev.files ? o.prev.files : {};
  const files = {};
  for (const n of listAssets(dir)) {
    if (!PLATFORMS.some((p) => p.file === n)) continue;
    const sha = sha256(path.join(dir, n)), bytes = fs.statSync(path.join(dir, n)).size;
    if (built.has(n)) files[n] = { version: o.version, date: o.date, sha256: sha, bytes };
    else if (prev[n] && prev[n].sha256 === sha && prev[n].bytes === bytes) files[n] = prev[n];
  }
  return { schema: 1, files };
}

const TESTED = { ci: "built and started on a GitHub runner", "by-hand": "built on a runner; the CI runs it only by hand", never: "NOT tested: no run of the program on this system yet" };
function notes(dir, o) {
  const names = listAssets(dir);
  const rows = names.map((n) => {
    const p = PLATFORMS.find((x) => x.file === n);
    const mb = (fs.statSync(path.join(dir, n)).size / 1048576).toFixed(1);
    return `| ${p ? p.label : n} | \`${n}\` | ${mb} MB | \`${sha256(path.join(dir, n))}\` | ${p ? TESTED[p.tested] : ""} |`;
  });
  return [
    `Latest build of Buriti ${o.version}, built from commit ${String(o.commit).slice(0, 12)} (${o.run}). **Not signed** and meant for testers: Windows SmartScreen and macOS Gatekeeper will warn on the first start.`,
    "",
    "Only the newest build is kept: every publication overwrites these files. Platforms rebuilt in the last run: " + (o.rebuilt || "all") + ". A platform that was not rebuilt keeps its earlier file.",
    "",
    "| System | File | Size | SHA-256 | State |",
    "|---|---|---|---|---|",
    ...rows,
    "",
    "Check a download against `SHA256SUMS` before running it. Linux and macOS files are `.tar.gz` (the executable bit is kept): `tar -xzf <file>`, then `./buriti`. Put the program in its own folder: it creates `buriti-data` next to itself.",
    "",
  ].join("\n");
}

// The last check of the workflow (job `verify`): what a person's program would do with what is on the release NOW. <dir> holds the files
// downloaded from the release (latest.json, every buriti-* file and its <file>.sigstore.json); <exe> is the program this run built. For
// every line of latest.json: the file is there with the size and SHA-256 of the line, its proof is there, and `<exe> --verify-proof`
// (src/update_proof.rs: the function of the updater, the signer publish-latest.yml@refs/heads/main) accepts it. One control keeps the
// check honest: the same program must REFUSE a proof for a file it does not name. A run started from another branch is skipped, not
// failed (its proof names that branch, which the program refuses by design); so is a run that did not build the Linux x64 program.
const MAIN_REF = "refs/heads/main";
const PROOF_SUFFIX = ".sigstore.json";
function runExe(exe, args) {
  const r = spawnSync(exe, args, { encoding: "utf8", timeout: 120000 });
  return { status: r.status, stdout: String(r.stdout || "") + (r.error ? " " + r.error.message : "") };
}
function proofs(dir, o) {
  const out = [];
  if (o.ref !== MAIN_REF) {
    return { ok: true, skipped: true, out: ["skipped: not main (this run was started from " + (o.ref || "an unknown ref") + "; the program only accepts a proof made for publish-latest.yml@" + MAIN_REF + ", so the files of this run cannot be installed by \"Check for a new version\")"] };
  }
  if (!o.exe || !fs.existsSync(o.exe)) {
    return { ok: true, skipped: true, out: ["skipped: no Linux x64 build in this run (the proofs are checked by the program the run itself builds)"] };
  }
  const run = o.run || runExe;
  let list = null;
  try { list = JSON.parse(fs.readFileSync(path.join(dir, "latest.json"), "utf8")); } catch (_) {}
  const names = list && list.schema === 1 && list.files && typeof list.files === "object" ? Object.keys(list.files).sort() : [];
  if (!names.length) return { ok: false, skipped: false, out: ["FAIL latest.json is missing or lists no file: the program would find no update"] };
  let bad = 0, control = false;
  const fail = (m) => { bad++; out.push("FAIL " + m); };
  const line = (r) => String(r.stdout).trim().split("\n")[0].slice(0, 300);
  for (const n of names) {
    const file = path.join(dir, n), proof = file + PROOF_SUFFIX, want = list.files[n];
    if (!fs.existsSync(file)) { fail(n + ": listed in latest.json but not on the release"); continue; }
    const sha = sha256(file), bytes = fs.statSync(file).size;
    if (sha !== want.sha256 || bytes !== want.bytes) { fail(n + ": the file on the release is not the one latest.json describes (the program would discard the download)"); continue; }
    if (!fs.existsSync(proof)) { fail(n + ": no " + n + PROOF_SUFFIX + " on the release (the program would refuse this update)"); continue; }
    const r = run(o.exe, ["--verify-proof", file, proof]);
    if (r.status === 0 && line(r).startsWith("proof of origin OK: ") && line(r).includes(sha)) out.push("PASS " + n + " " + want.version + ": " + line(r));
    else { fail(n + ": the program refuses the proof of origin (exit " + r.status + "): " + line(r)); continue; }
    if (!control) {
      // the control: latest.json is a real file of the release that no proof names
      control = true;
      const c = run(o.exe, ["--verify-proof", path.join(dir, "latest.json"), proof]);
      if (c.status === 1 && line(c).startsWith("proof of origin REFUSED: ")) out.push("PASS control: a file the proof does not name is refused");
      else fail("control: the program did not refuse a proof for a file it does not name (exit " + c.status + "): " + line(c));
    }
  }
  for (const n of listAssets(dir)) if (!names.includes(n)) out.push("note: " + n + " is on the release without a line in latest.json (the program offers no update for it)");
  return { ok: bad === 0, skipped: false, out };
}

async function main(argv) {
  const [cmd, a, ...rest] = argv;
  const opt = (k) => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : undefined; };
  if (cmd === "matrix") { process.stdout.write(JSON.stringify(matrix(a)) + "\n"); return 0; }
  if (cmd === "sums") { process.stdout.write(sums(a)); return 0; }
  if (cmd === "notes") { process.stdout.write(notes(a, { commit: opt("--commit") || "?", run: opt("--run") || "?", version: opt("--version") || "?", rebuilt: opt("--rebuilt") })); return 0; }
  if (cmd === "smoke") {
    const r = await smoke(a, opt("--expect"));
    for (const l of r.out) console.log(l);
    return r.ok ? 0 : 1;
  }
  if (cmd === "manifest") {
    let prev = null;
    try { prev = JSON.parse(fs.readFileSync(opt("--prev"), "utf8")); } catch (_) {}
    process.stdout.write(JSON.stringify(manifest(a, { version: opt("--version"), date: opt("--date"), built: opt("--built"), prev }), null, 1) + "\n");
    return 0;
  }
  if (cmd === "proofs") {
    const r = proofs(a, { ref: opt("--ref"), exe: opt("--exe") });
    for (const l of r.out) console.log(l);
    return r.ok ? 0 : 1;
  }
  console.error("usage: publish-latest.js matrix|smoke|sums|notes|manifest|proofs ...");
  return 2;
}

module.exports = { PLATFORMS, matrix, sums, notes, smoke, manifest, proofs, MAIN_REF };
if (require.main === module) main(process.argv.slice(2)).then((c) => process.exit(c), (e) => { console.error("error: " + e.message); process.exit(1); });
