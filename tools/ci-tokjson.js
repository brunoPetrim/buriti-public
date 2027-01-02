// The CI side of the tokenizer.json comparison (.github/workflows/compare-tokjson.yml, ROADMAP item 20 part c): the tokenizer the own
// engine builds from a model's `tokenizer.json` (src/hfmodel/tokjson, src/native/tokenizer/json.rs) against the tokenizer of the GGUF
// of the same model, by token ids, on real files. Never proven on a real model before. Node only, no packages; nothing third-party
// is started: the files are data, and the only program that runs is this repository's own test executable.
//
//   node tools/ci-tokjson.js matrix [--x86 true] [--arm true] [--mac true]   the runners, for $GITHUB_OUTPUT
//   node tools/ci-tokjson.js check                                           the manifest is well formed (no network)
//   node tools/ci-tokjson.js fetch --dir <work>      every file of tools/ci-tokjson-manifest.json, checked before it is kept
//   node tools/ci-tokjson.js ours  --dir <work>      the ignored test once per model (after `cargo test --bin buriti --no-run`), the
//                                                    report block and the notices; exit 1 when a model differs or could not run
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const { spawnSync } = require("child_process");

const MANIFEST = path.join(__dirname, "ci-tokjson-manifest.json");
const TEST = "native::tokenizer::a75_json_real_tests::a75_tokjson_real_folder_matches_gguf";
const MORE_TEXTS = path.join(__dirname, "fixtures", "wordpiece-texts.json"); // 19 hard texts (accents, scripts, a word of 100 letters, empty)
const ALLOWED_NAMES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json", "generation_config.json"];

// planted bugs for the node tests (read once): 1 a file with the right size and a wrong git blob id is kept, 2 a wrong SHA-256 is kept
// when the git blob id is right, 3 a model whose test printed no result counts as equal
const PLANT = Number(process.env.BURITI_PLANT_A75_CITJ || 0);
const plant = (n) => PLANT === n;

// ------------------------------------------------------------------------------------------------ pure parts (tested)

const hex = (s, n) => typeof s === "string" && new RegExp(`^[0-9a-f]{${n}}$`).test(s);
const sha256 = (b) => crypto.createHash("sha256").update(b).digest("hex");
/** The id git gives a file: SHA-1 of "blob <length>\0" and the bytes (what Hugging Face sends as the ETag of a plain git file). */
const gitBlobSha1 = (b) => crypto.createHash("sha1").update("blob " + b.length + "\0").update(b).digest("hex");

/** The problems of a manifest; empty = it can be used. */
function manifestProblems(m) {
  const bad = [];
  const models = (m && m.models) || [];
  if (models.length < 2) bad.push("fewer than two models");
  const ids = new Set();
  for (const x of models) {
    const w = "model " + (x && x.id);
    if (!x || !/^[a-z0-9][a-z0-9._-]*$/.test(x.id || "") || ids.has(x.id)) { bad.push(w + ": bad or repeated id"); continue; }
    ids.add(x.id);
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/.test(x.repo || "")) bad.push(w + ": bad repository name");
    if (!hex(x.revision, 40)) bad.push(w + ": the revision is not a commit (a branch name is not pinned)");
    const files = x.files || [];
    if (!files.some((f) => f.name === "tokenizer.json")) bad.push(w + ": tokenizer.json is not listed");
    for (const f of files) {
      const fw = `${w} ${f.name}`;
      if (!ALLOWED_NAMES.includes(f.name)) bad.push(fw + ": not one of the tokenizer files (" + ALLOWED_NAMES.join(", ") + ")");
      if (!Number.isInteger(f.size) || f.size <= 0 || f.size > 64 << 20) bad.push(fw + ": no size (or above 64 MiB)");
      if (f.sha256 != null && !hex(f.sha256, 64)) bad.push(fw + ": the SHA-256 is not 64 hex characters (use null and a git blob id when it is not known; a placeholder is not a hash)");
      if (f.git_blob_sha1 != null && !hex(f.git_blob_sha1, 40)) bad.push(fw + ": the git blob id is not 40 hex characters");
      if (f.sha256 == null && f.git_blob_sha1 == null) bad.push(fw + ": neither a SHA-256 nor a git blob id: nothing to check the file against");
      if (f.sha256 == null && !/^TODO sha256/.test(f.todo || "")) bad.push(fw + ": a file without a SHA-256 must say so in a `todo` line");
    }
    const g = x.gguf;
    let u = null;
    try { u = new URL(g.url); } catch (_) { /* reported below */ }
    if (!g || !u || u.protocol !== "https:" || u.hostname !== "huggingface.co" || !/\.gguf$/.test(u.pathname)) bad.push(w + ": the GGUF address is not an https huggingface.co .gguf");
    else if (!hex(g.sha256, 64) || !Number.isInteger(g.bytes) || g.bytes <= 0 || path.basename(u.pathname) !== g.file) bad.push(w + ": the GGUF has no SHA-256, no size or another file name");
  }
  return bad;
}

/** The address of a tokenizer file: always the pinned commit. */
const fileUrl = (model, name) => `https://huggingface.co/${model.repo}/resolve/${model.revision}/${name}`;

/**
 * Is `buf` the file the manifest describes? Size first; then the SHA-256 when the manifest has one, and the git blob id when it has
 * one (both when both). `how` says which check accepted it. The computed SHA-256 is always returned.
 */
function verifyBytes(buf, spec) {
  const got = { sha256: sha256(buf), git_blob_sha1: gitBlobSha1(buf), size: buf.length };
  if (buf.length !== spec.size) return { ok: false, ...got, why: `${buf.length} bytes, the manifest says ${spec.size}` };
  if (spec.git_blob_sha1 != null && got.git_blob_sha1 !== spec.git_blob_sha1 && !plant(1)) return { ok: false, ...got, why: `git blob id ${got.git_blob_sha1}, the manifest says ${spec.git_blob_sha1}` };
  if (spec.sha256 != null) {
    if (got.sha256 !== spec.sha256 && !(plant(2) && spec.git_blob_sha1 != null)) return { ok: false, ...got, why: `SHA-256 ${got.sha256}, the manifest says ${spec.sha256}` };
    return { ok: true, ...got, how: "SHA-256" };
  }
  if (spec.git_blob_sha1 == null) return { ok: false, ...got, why: "the manifest has nothing to check this file against" };
  return { ok: true, ...got, how: "git blob id at the pinned commit (the manifest has no SHA-256 yet)" };
}

function matrix(o) {
  const all = [
    ["x86", { name: "Linux x86-64 (tokenizer.json)", os: "ubuntu-latest" }],
    ["arm", { name: "Linux ARM64 (tokenizer.json)", os: "ubuntu-24.04-arm" }],
    ["mac", { name: "macOS Apple Silicon (tokenizer.json)", os: "macos-15" }],
  ];
  const include = all.filter(([k]) => o[k]).map(([, v]) => v);
  return { include: include.length ? include : [all[0][1]] };
}

/** The JSON after `tag` in the output of the test (libtest may print the name of the test on the same line). */
function resultOf(text, tag = "TOKJSON-RESULT") {
  for (const line of String(text).split(/\r?\n/)) {
    const i = line.indexOf(tag + " {");
    if (i < 0) continue;
    try { return JSON.parse(line.slice(i + tag.length + 1)); } catch (_) { return null; }
  }
  return null;
}

/** The lines `IDS DIFFER ...` of the test with the two lines that follow each (the ids around the first difference). */
function differenceLines(text, max = 6) {
  const lines = String(text).split(/\r?\n/), out = [];
  for (let i = 0; i < lines.length && out.length < max * 3; i++) {
    const k = lines[i].indexOf("IDS DIFFER ");
    if (k >= 0) out.push(lines[i].slice(k).slice(0, 220), ...(lines.slice(i + 1, i + 3).filter((l) => /^\s+(tokenizer\.json|gguf):/.test(l)).map((l) => l.slice(0, 220))));
  }
  return out;
}

/** One model judged. `run` = { status, result, differences, fetched } */
function judge(model, run) {
  const r = run && run.result;
  if (!run || run.fetch_error) return { ok: false, line: `SKIP  ${model.id} (${model.tokenizer_kind}): the files were not fetched: ${(run && run.fetch_error) || "no fetch step"}` };
  if (!r) return { ok: plant(3), line: `ERROR ${model.id} (${model.tokenizer_kind}): the test printed no result (exit ${run.status}); ${String(run.tail || "").slice(-300)}` };
  // known_nfc = texts that differ only because the file normalizes to NFC and llama.cpp does not (the test proved it text by text)
  const nfc = Number.isInteger(r.known_nfc) && r.known_nfc > 0 ? r.known_nfc : 0;
  const same = r.texts > 0 && r.equal + nfc === r.texts && r.different === nfc;
  const line = `${same ? "SAME " : "DIFF "} ${model.id} (${model.tokenizer_kind}; GGUF tokenizer ${r.gguf_tokenizer}, architecture ${r.arch}): ${r.equal} of ${r.texts} texts give the same ids from tokenizer.json and from the GGUF` +
    (nfc ? `; ${nfc} more differ only by the NFC normalizer of the file (known: llama.cpp does not normalize)` : "") +
    (same ? "" : `; ${r.equal_unwrapped} are equal apart from a wrapping special token; first differences: ${(r.first || []).slice(0, 5).map((d) => `text ${d.text} at ${d.at} (${d.json_len} against ${d.gguf_len} ids)`).join(", ")}`);
  return { ok: same && run.status === 0, line };
}

// ------------------------------------------------------------------------------------------------ the parts that touch the machine

const argv = process.argv.slice(2);
const arg = (n, d) => { const i = argv.indexOf("--" + n); return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1] : d; };
function notice(kind, title, text) { console.log(`::${kind} title=tokjson ${title}::` + String(text).replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }
const readManifest = () => JSON.parse(fs.readFileSync(MANIFEST, "utf8"));

async function fetchAll(dir) {
  const L = require("./ci-llama.js");
  const m = readManifest();
  const bad = manifestProblems(m);
  if (bad.length) throw new Error("the manifest cannot be used:\n" + bad.join("\n"));
  fs.mkdirSync(dir, { recursive: true });
  const todo = [];
  let failed = 0;
  for (const x of m.models) {
    const folder = path.join(dir, x.id, "folder"), state = path.join(dir, x.id, "fetch.json");
    fs.mkdirSync(folder, { recursive: true });
    try {
      for (const f of x.files) {
        const r = await fetch(fileUrl(x, f.name), { redirect: "follow", signal: AbortSignal.timeout(180000) });
        if (!r.ok) throw new Error(`${f.name}: HTTP ${r.status}`);
        const b = Buffer.from(await r.arrayBuffer());
        const v = verifyBytes(b, f);
        if (!v.ok) throw new Error(`${f.name}: ${v.why}: refused, nothing was written`);
        fs.writeFileSync(path.join(folder, f.name), b);
        console.log(`${x.id}: ${f.name} ${v.size} bytes, accepted by ${v.how}; SHA-256 ${v.sha256}`);
        if (f.sha256 == null) todo.push(`${x.id} ${f.name}: "sha256": "${v.sha256}"`);
      }
      const g = x.gguf;
      await L.downloadVerified(g.url, path.join(dir, x.id, g.file), { sha256: g.sha256, bytes: g.bytes }, { hostSuffixes: ["huggingface.co"], log: (s) => console.log(`${x.id}: ${s}`) });
      fs.writeFileSync(state, JSON.stringify({ ok: true }));
    } catch (e) {
      failed++;
      fs.writeFileSync(state, JSON.stringify({ ok: false, error: String(e.message || e).slice(0, 400) }));
      notice("error", "fetch " + x.id, String(e.message || e));
    }
  }
  if (todo.length) notice("warning", "SHA-256 values to copy into tools/ci-tokjson-manifest.json", todo.join("\n"));
  if (failed) process.exit(1);
}

function ours(dir) {
  const m = readManifest();
  const lines = [];
  let ok = true;
  for (const x of m.models) {
    const base = path.join(dir, x.id);
    const st = fs.existsSync(path.join(base, "fetch.json")) ? JSON.parse(fs.readFileSync(path.join(base, "fetch.json"), "utf8")) : { ok: false, error: "no fetch step" };
    let run = { fetch_error: st.ok ? null : st.error };
    if (st.ok) {
      const env = { ...process.env, BURITI_TEST_TOKJSON_DIR: path.join(base, "folder"), BURITI_TEST_TOKJSON_GGUF: path.join(base, x.gguf.file), BURITI_TEST_FILE: MORE_TEXTS };
      const p = spawnSync("cargo", ["test", "--locked", "--bin", "buriti", TEST, "--", "--ignored", "--exact", "--nocapture"], { encoding: "utf8", env, maxBuffer: 64 << 20, timeout: 30 * 60 * 1000 });
      const out = (p.stdout || "") + (p.stderr || "");
      process.stdout.write(out);
      run = { status: p.status, result: resultOf(p.stdout), tail: out.replace(/\s+/g, " "), differences: differenceLines(p.stdout) };
    }
    const j = judge(x, run);
    ok = ok && j.ok;
    lines.push(j.line, ...(run.differences || []).map((l) => "    " + l));
  }
  lines.push(ok ? "VERDICT: the tokenizer built from tokenizer.json gives the ids of the GGUF tokenizer on every text, for every model" : "VERDICT: at least one model differs or could not run (lines DIFF, ERROR, SKIP)");
  console.log(["=== TOKJSON-COMPARE BEGIN ===", ...lines, "=== TOKJSON-COMPARE END ==="].join("\n"));
  notice(ok ? "notice" : "error", "comparison", lines.join("\n"));
  if (!ok) process.exit(1);
}

if (require.main === module) {
  const part = argv[0];
  const dir = arg("dir") ? path.resolve(arg("dir")) : null;
  (async () => {
    if (part === "matrix") {
      const line = "matrix=" + JSON.stringify(matrix({ x86: arg("x86") === "true", arm: arg("arm") === "true", mac: arg("mac") === "true" }));
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, line + "\n");
      console.log(line);
    } else if (part === "check") {
      const bad = manifestProblems(readManifest());
      if (bad.length) { console.error(bad.join("\n")); process.exit(1); }
      console.log("tools/ci-tokjson-manifest.json: ok");
    } else if (part === "fetch" && dir) await fetchAll(dir);
    else if (part === "ours" && dir) ours(dir);
    else { console.error("usage: node tools/ci-tokjson.js <matrix|check|fetch|ours> [--dir <work folder>]"); process.exit(2); }
  })().catch((e) => { notice("error", String(part), String(e.message || e)); console.error(String(e.stack || e)); process.exit(1); });
}

module.exports = { MANIFEST, TEST, MORE_TEXTS, ALLOWED_NAMES, manifestProblems, fileUrl, verifyBytes, gitBlobSha1, matrix, resultOf, differenceLines, judge };
