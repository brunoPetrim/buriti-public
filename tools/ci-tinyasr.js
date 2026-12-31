// The CI side of the TinyASR comparison (.github/workflows/compare-tinyasr.yml): the own engine against the library it was
// written from (dkaraush/tinyasr, Apache-2.0), on the same model file and the same recording, in a throw-away machine.
// The owner authorised running that library IN THE CI on 2026-12-30; it never runs on a developer machine.
//
//   node tools/ci-tinyasr.js matrix  [--x86 true] [--arm true] [--mac true]   the runners, for $GITHUB_OUTPUT
//   node tools/ci-tinyasr.js check                                            the manifest is well formed (no network)
//   node tools/ci-tinyasr.js fetch    --dir <work>    every file of tools/tinyasr-ci-manifest.json, size and SHA-256 checked
//   node tools/ci-tinyasr.js prepare  --dir <work>    the library and our small program side by side; the model unpacked
//   node tools/ci-tinyasr.js upstream --dir <work>    the library on every clip (after `cargo build --release --offline` in <work>/probe)
//   node tools/ci-tinyasr.js ours     --dir <work>    the ignored test a74_tasr_real_file on every clip (after `cargo test --no-run`)
//   node tools/ci-tinyasr.js compare  --dir <work>    token ids, text and encoder output; exit 1 when they do not agree
//
// What is compared: ONE piece of audio exactly as it is in the file (no voice detection on either side), greedy and beam 4.
// The library runs with its float kernels (TINYASR_KERNEL=f32 on ARM, TINYASR_INT8=0 elsewhere): the same weights as ours,
// no rounding of the activations. Its default kernels round the activations to 8 bits; that run is shown, never judged.
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto"), zlib = require("zlib");
const { spawnSync } = require("child_process");

const MANIFEST = path.join(__dirname, "tinyasr-ci-manifest.json");
const HOSTS = ["raw.githubusercontent.com", "huggingface.co"];
const BEAMS = [1, 4];
// The encoder outputs of two correct float programs differ by rounding only (another order of the sums, another exp): a few
// parts in 100000 of the size of the values. A wrong operator moves them by about their own size. The limits sit between the
// two, far from both: the largest difference under 2% and the mean difference under 0.2% of the root mean square of the output.
const TOL = { max: 0.02, mean: 0.002 };
const TEST = "native::tinyasr::tests::a74_tasr_real_file";

// ------------------------------------------------------------------------------------------------ pure parts (tested)

const hex64 = (s) => typeof s === "string" && /^[0-9a-f]{64}$/.test(s);

/** The problems of a manifest; empty = it can be used. A hash that is missing or a placeholder is a problem, never guessed. */
function manifestProblems(m) {
  const bad = [];
  const file = (what, f, needUrl) => {
    if (!f || typeof f !== "object") return bad.push(what + ": missing");
    if (!Number.isInteger(f.size) || f.size <= 0) bad.push(what + ": no size");
    if (!hex64(f.sha256)) bad.push(what + ": no SHA-256 (a placeholder is not a hash)");
    if (needUrl) {
      let u = null;
      try { u = new URL(f.url); } catch (_) { /* reported below */ }
      if (!u || u.protocol !== "https:" || !HOSTS.includes(u.hostname)) bad.push(what + ": the address is not https on " + HOSTS.join(" or "));
      else if (!/\/[0-9a-f]{40}\//.test(u.pathname)) bad.push(what + ": the address is not pinned to a commit");
    }
  };
  const up = m && m.upstream;
  if (!up || !/^[0-9a-f]{40}$/.test(up.commit || "")) bad.push("upstream: no commit");
  else if (up.base !== `https://raw.githubusercontent.com/${up.repo}/${up.commit}/`) bad.push("upstream: the base address is not the commit of the repository");
  const files = (up && up.files) || [];
  if (!files.some((f) => f.path === "Cargo.toml") || !files.some((f) => f.path === "src/lib.rs")) bad.push("upstream: Cargo.toml or src/lib.rs is not listed");
  for (const f of files) {
    if (typeof f.path !== "string" || !/^[A-Za-z0-9_][A-Za-z0-9_./-]*$/.test(f.path) || f.path.split("/").includes("..")) bad.push("upstream: unsafe path " + f.path);
    file("upstream " + f.path, f, false);
  }
  file("model", m && m.model, true);
  if (m && m.model && !/^[a-z0-9-]+\.tzf\.gz$/.test(m.model.name || "")) bad.push("model: unexpected name");
  const audio = (m && m.audio) || [];
  if (!audio.length) bad.push("audio: no clip");
  for (const a of audio) {
    file("audio " + a.name, a, true);
    if (!/^[a-z0-9_-]+\.wav$/.test(a.name || "") || !/^[a-z]{2}$/.test(a.language || "")) bad.push("audio: unexpected name or language: " + a.name);
  }
  return bad;
}

/** The matrix of the workflow from its three boxes; with none ticked, Linux x86-64. */
function matrix(o) {
  const all = [
    ["x86", { name: "Linux x86-64 (TinyASR)", os: "ubuntu-latest" }],
    ["arm", { name: "Linux ARM64 (TinyASR)", os: "ubuntu-24.04-arm" }],
    ["mac", { name: "macOS Apple Silicon (TinyASR)", os: "macos-15" }],
  ];
  const include = all.filter(([k]) => o[k]).map(([, v]) => v);
  return { include: include.length ? include : [all[0][1]] };
}

/** Every run: one for each clip and beam. */
function runs(m) {
  return m.audio.flatMap((a) => BEAMS.map((beam) => ({ clip: a.name, language: a.language, beam, id: `${a.name.replace(/\.wav$/, "")}-beam${beam}` })));
}

/** The JSON after `tag` in the output of a program (libtest may print the name of the test on the same line). */
function resultOf(text, tag) {
  for (const line of String(text).split(/\r?\n/)) {
    const i = line.indexOf(tag + " {");
    if (i < 0) continue;
    try { return JSON.parse(line.slice(i + tag.length + 1)); } catch (_) { return null; }
  }
  return null;
}

/** An encoder output file: `TASRENC1`, u32 frames, u32 width, f32 values. */
function readDump(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 16 || buf.toString("latin1", 0, 8) !== "TASRENC1") return null;
  const frames = buf.readUInt32LE(8), width = buf.readUInt32LE(12);
  if (buf.length !== 16 + frames * width * 4) return null;
  const v = new Float32Array(frames * width);
  for (let i = 0; i < v.length; i++) v[i] = buf.readFloatLE(16 + 4 * i);
  return { frames, width, v };
}

/** How far `a` (ours) is from `b` (the library): largest and mean difference, and both relative to the size of `b`. */
function encoderDiff(a, b) {
  if (!a || !b) return { ok: false, why: "an encoder output is missing or damaged" };
  if (a.frames !== b.frames || a.width !== b.width) return { ok: false, why: `shapes differ: ${a.frames} x ${a.width} against ${b.frames} x ${b.width}` };
  let max = 0, sum = 0, sq = 0, at = 0, bad = 0;
  for (let i = 0; i < b.v.length; i++) {
    if (!Number.isFinite(a.v[i]) || !Number.isFinite(b.v[i])) { bad++; continue; }
    const d = Math.abs(a.v[i] - b.v[i]);
    if (d > max) { max = d; at = i; }
    sum += d;
    sq += b.v[i] * b.v[i];
  }
  const n = Math.max(1, b.v.length);
  const rms = Math.sqrt(sq / n), mean = sum / n;
  const rel = (x) => (rms > 0 ? x / rms : Infinity);
  const ok = bad === 0 && rel(max) <= TOL.max && rel(mean) <= TOL.mean;
  return { ok, frames: b.frames, width: b.width, max, mean, rms, max_rel: rel(max), mean_rel: rel(mean), worst_frame: b.width ? Math.floor(at / b.width) : 0, worst_channel: b.width ? at % b.width : 0, not_numbers: bad };
}

/** One run compared. `ours`, `theirs`: the parsed result lines; `enc`: `encoderDiff` of the two dumps. */
function judge(ours, theirs, enc) {
  const checks = [];
  const add = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });
  if (!ours || !theirs) {
    add("both programs answered", false, !ours ? "the own engine printed no result" : "the library printed no result");
    return { ok: false, checks };
  }
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  add("the same samples went in", ours.samples === theirs.samples, `${ours.samples} and ${theirs.samples}`);
  add("the same number of encoder frames", ours.frames === theirs.frames && ours.width === theirs.width, `${ours.frames} x ${ours.width} and ${theirs.frames} x ${theirs.width}`);
  const first = (ours.tokens || []).findIndex((t, i) => t !== (theirs.tokens || [])[i]);
  add("token ids are equal", same(ours.tokens, theirs.tokens), same(ours.tokens, theirs.tokens) ? `${ours.tokens.length} tokens` : `ours ${(ours.tokens || []).length}, the library ${(theirs.tokens || []).length}; the first difference is at token ${first < 0 ? Math.min((ours.tokens || []).length, (theirs.tokens || []).length) : first}`);
  add("tokens are on the same frames", same(ours.token_frames, theirs.token_frames), "");
  add("the text is equal", ours.text === theirs.text, ours.text === theirs.text ? JSON.stringify(ours.text) : `ours ${JSON.stringify(ours.text)}, the library ${JSON.stringify(theirs.text)}`);
  add("the encoder output agrees", enc.ok, enc.why || `largest difference ${enc.max.toExponential(2)} (${(100 * enc.max_rel).toFixed(4)}% of the rms ${enc.rms.toFixed(4)}; limit ${100 * TOL.max}%), mean ${enc.mean.toExponential(2)} (${(100 * enc.mean_rel).toFixed(5)}%; limit ${100 * TOL.mean}%), worst at frame ${enc.worst_frame} channel ${enc.worst_channel}`);
  return { ok: checks.every((c) => c.ok), checks };
}

/** The lines of the report of all runs. */
function render(results) {
  const L = [];
  for (const r of results) {
    L.push(`${r.verdict.ok ? "PASS" : "FAIL"} ${r.id}`);
    for (const c of r.verdict.checks) L.push(`  ${c.ok ? "ok  " : "FAIL"} ${c.name}${c.detail ? ": " + c.detail : ""}`);
    if (r.note) L.push("  note: " + r.note);
  }
  return L;
}

// ------------------------------------------------------------------------------------------------ the parts that touch the machine

const arg = (n) => { const i = process.argv.indexOf("--" + n); return i > 0 ? process.argv[i + 1] : undefined; };
function notice(kind, title, text) { console.log(`::${kind} title=tinyasr ${title}::` + String(text).replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }
const sha256 = (b) => crypto.createHash("sha256").update(b).digest("hex");
const readManifest = () => JSON.parse(fs.readFileSync(MANIFEST, "utf8"));

/** Downloads `url` and returns its bytes only when size and SHA-256 are the expected ones. */
async function download(url, want, label) {
  const r = await fetch(url, { redirect: "follow" });
  if (!r.ok) throw new Error(`${label}: HTTP ${r.status}`);
  const b = Buffer.from(await r.arrayBuffer());
  if (b.length !== want.size) throw new Error(`${label}: ${b.length} bytes, the manifest says ${want.size}: refused`);
  const h = sha256(b);
  if (h !== want.sha256) throw new Error(`${label}: SHA-256 ${h}, the manifest says ${want.sha256}: refused`);
  return b;
}

function save(file, bytes) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, bytes);
}

async function fetchAll(dir) {
  const m = readManifest();
  const bad = manifestProblems(m);
  if (bad.length) throw new Error("the manifest cannot be used:\n" + bad.join("\n"));
  const up = path.join(dir, "upstream");
  if (fs.existsSync(dir) && fs.readdirSync(dir).length) throw new Error(dir + " is not empty: the files go into a new folder");
  for (const f of m.upstream.files) save(path.join(up, ...f.path.split("/")), await download(m.upstream.base + f.path, f, "upstream " + f.path));
  console.log(`upstream: ${m.upstream.files.length} files of ${m.upstream.repo} at ${m.upstream.commit}, all checked`);
  save(path.join(dir, m.model.name), await download(m.model.url, m.model, "model " + m.model.name));
  console.log(`model: ${m.model.name}, ${m.model.size} bytes, checked`);
  for (const a of m.audio) save(path.join(dir, a.name), await download(a.url, a, "audio " + a.name));
  console.log(`audio: ${m.audio.map((a) => a.name).join(", ")}, checked`);
}

// Our program takes one WAV shape only, the one a browser records: a header of 44 bytes and the samples. A file written by another tool can carry
// more chunks (the sample of whisper.cpp has a LIST chunk before its data); the samples are copied behind a plain header, unchanged.
function plainWav(b) {
  if (b.length < 12 || b.toString("latin1", 0, 4) !== "RIFF" || b.toString("latin1", 8, 12) !== "WAVE") throw new Error("not a WAV file");
  let fmt = null, data = null;
  for (let o = 12; o + 8 <= b.length; ) {
    const id = b.toString("latin1", o, o + 4), n = b.readUInt32LE(o + 4), end = Math.min(b.length, o + 8 + n);
    if (id === "fmt " && n >= 16) fmt = b.subarray(o + 8, o + 24);
    if (id === "data") { data = b.subarray(o + 8, end); break; }
    o = end + (n & 1);
  }
  if (!fmt || !data) throw new Error("the WAV file has no fmt or no data chunk");
  if (fmt.readUInt16LE(0) !== 1 || fmt.readUInt16LE(2) !== 1 || fmt.readUInt32LE(4) !== 16000 || fmt.readUInt16LE(14) !== 16) throw new Error("the WAV file is not 16 kHz mono 16-bit PCM");
  const h = Buffer.alloc(44);
  h.write("RIFF", 0, "latin1"); h.writeUInt32LE(36 + data.length, 4); h.write("WAVEfmt ", 8, "latin1"); h.writeUInt32LE(16, 16);
  fmt.copy(h, 20); h.write("data", 36, "latin1"); h.writeUInt32LE(data.length, 40);
  return Buffer.concat([h, data]);
}

function prepare(dir) {
  const m = readManifest();
  // both sides read the same plain file (the hash of the download was checked before this)
  for (const a of m.audio) { const p = path.join(dir, a.name); fs.writeFileSync(p, plainWav(fs.readFileSync(p))); }
  const lib = path.join(dir, "upstream", "src", "lib.rs");
  const entry = m.upstream.files.find((f) => f.path === "src/lib.rs");
  // once more before our lines are added: the file on the disk is still the one that was checked
  if (sha256(fs.readFileSync(lib)) !== entry.sha256) throw new Error("src/lib.rs of the library is not the checked file");
  fs.appendFileSync(lib, fs.readFileSync(path.join(__dirname, "ci-tinyasr", "probe.rs")));
  const probe = path.join(dir, "probe");
  save(path.join(probe, "Cargo.toml"), fs.readFileSync(path.join(__dirname, "ci-tinyasr", "Cargo.toml")));
  save(path.join(probe, "src", "main.rs"), fs.readFileSync(path.join(__dirname, "ci-tinyasr", "src", "main.rs")));
  // the library takes the plain file (its host unpacks the gzip); our engine reads the gzip itself
  const plain = zlib.gunzipSync(fs.readFileSync(path.join(dir, m.model.name)), { maxOutputLength: 512 << 20 });
  save(path.join(dir, "model.tzf"), plain);
  console.log(`prepared: the library with our probe module, the program in ${probe}, the model unpacked to ${plain.length} bytes (mark ${plain.toString("latin1", 0, 4)})`);
}

function upstream(dir) {
  const m = readManifest();
  const exe = path.join(dir, "probe", "target", "release", process.platform === "win32" ? "buriti-ci-tinyasr.exe" : "buriti-ci-tinyasr");
  let failed = 0;
  const one = (r, kernels, env) => {
    const out = path.join(dir, `${r.id}.${kernels}.upstream`);
    const p = spawnSync(exe, [path.join(dir, "model.tzf"), path.join(dir, r.clip), r.language, String(r.beam), out + ".enc"], { encoding: "utf8", env: { ...process.env, ...env }, maxBuffer: 64 << 20, timeout: 20 * 60 * 1000 });
    process.stdout.write((p.stdout || "") + (p.stderr || ""));
    const res = resultOf(p.stdout, "TINYASR-UPSTREAM");
    if (p.status !== 0 || !res) { failed += kernels === "float" ? 1 : 0; notice(kernels === "float" ? "error" : "warning", "library " + r.id, `${kernels} kernels: exit ${p.status}${p.error ? " " + p.error.message : ""}`); return; }
    fs.writeFileSync(out + ".json", JSON.stringify(res));
  };
  for (const r of runs(m)) {
    one(r, "float", { TINYASR_KERNEL: "f32", TINYASR_INT8: "0", INT8_DOT: "0" });
    one(r, "default", { TINYASR_KERNEL: "", TINYASR_INT8: "", INT8_DOT: "" });
  }
  if (failed) process.exit(1);
}

function ours(dir) {
  const m = readManifest();
  let failed = 0;
  for (const r of runs(m)) {
    const out = path.join(dir, `${r.id}.ours`);
    const env = { ...process.env, BURITI_TEST_TINYASR: path.join(dir, m.model.name), BURITI_TEST_WAV: path.join(dir, r.clip), BURITI_TEST_LANG: r.language, BURITI_TEST_BEAM: String(r.beam), BURITI_TEST_MARKS: out + ".marks", BURITI_TEST_DUMP: out + ".enc" };
    const p = spawnSync("cargo", ["test", "--locked", TEST, "--", "--ignored", "--exact", "--nocapture"], { encoding: "utf8", env, maxBuffer: 64 << 20, timeout: 40 * 60 * 1000 });
    process.stdout.write((p.stdout || "") + (p.stderr || ""));
    const res = resultOf(p.stdout, "TINYASR-RESULT");
    const marks = fs.existsSync(out + ".marks") ? fs.readFileSync(out + ".marks", "utf8").trim().split(/\r?\n/) : [];
    if (p.status !== 0 || !res) { failed++; notice("error", "own engine " + r.id, `exit ${p.status}${p.error ? " " + p.error.message : ""}; the last phase that started: ${marks[marks.length - 1] || "none"}`); continue; }
    fs.writeFileSync(out + ".json", JSON.stringify(res));
    notice("notice", "own engine " + r.id, `${res.tokens.length} tokens; milliseconds by phase: ${JSON.stringify(res.ms)}; text of the usual path (cut at silences): ${JSON.stringify(res.transcribe_text)}`);
  }
  if (failed) process.exit(1);
}

function compare(dir) {
  const m = readManifest();
  const json = (f) => (fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null);
  const dump = (f) => (fs.existsSync(f) ? readDump(fs.readFileSync(f)) : null);
  const results = runs(m).map((r) => {
    const base = path.join(dir, r.id);
    const [mine, theirs, loose] = [json(base + ".ours.json"), json(base + ".float.upstream.json"), json(base + ".default.upstream.json")];
    const verdict = judge(mine, theirs, encoderDiff(dump(base + ".ours.enc"), dump(base + ".float.upstream.enc")));
    // not judged: the library as it ships (activations rounded to 8 bits) against its own float kernels
    const note = theirs && loose ? `the library with its default kernels writes ${JSON.stringify(loose.tokens) === JSON.stringify(theirs.tokens) ? "the same tokens as" : "OTHER tokens than"} with its float kernels (${JSON.stringify(loose.text)})` : "";
    return { id: r.id, verdict, note };
  });
  const lines = render(results);
  console.log(["=== TINYASR-COMPARE BEGIN ===", ...lines, "=== TINYASR-COMPARE END ==="].join("\n"));
  const ok = results.every((r) => r.verdict.ok);
  notice(ok ? "notice" : "error", "comparison", lines.join("\n"));
  if (!ok) process.exit(1);
}

if (require.main === module) {
  const part = process.argv[2];
  const dir = arg("dir") ? path.resolve(arg("dir")) : null;
  const needDir = ["fetch", "prepare", "upstream", "ours", "compare"];
  (async () => {
    if (part === "matrix") {
      const line = "matrix=" + JSON.stringify(matrix({ x86: arg("x86") === "true", arm: arg("arm") === "true", mac: arg("mac") === "true" }));
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, line + "\n");
      console.log(line);
    } else if (part === "check") {
      const bad = manifestProblems(readManifest());
      if (bad.length) { console.error(bad.join("\n")); process.exit(1); }
      console.log("tools/tinyasr-ci-manifest.json: ok");
    } else if (needDir.includes(part) && dir) {
      await { fetch: fetchAll, prepare, upstream, ours, compare }[part](dir);
    } else {
      console.error("usage: node tools/ci-tinyasr.js <matrix|check|fetch|prepare|upstream|ours|compare> [--dir <work folder>]");
      process.exit(2);
    }
  })().catch((e) => { notice("error", String(part), String(e.message || e)); console.error(String(e.stack || e)); process.exit(1); });
}

module.exports = { plainWav, manifestProblems, matrix, runs, resultOf, readDump, encoderDiff, judge, render, TOL, BEAMS, TEST, MANIFEST };
