// Tests of the pure parts of tools/ci-tokjson.js (the manifest rules, the check of a downloaded file, the parsing, the verdict) and
// static checks of compare-tokjson.yml and of the Rust test it runs. Nothing is downloaded, built or started.
// Run: node --test tools/ci-tokjson.test.js      Planted bugs: BURITI_PLANT_A75_CITJ=1..3 (each makes at least one test here fail).
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const C = require("./ci-tokjson.js");

const root = path.join(__dirname, "..");
const manifest = () => JSON.parse(fs.readFileSync(C.MANIFEST, "utf8"));

test("the manifest in the repository can be used: two models of different tokenizer kinds, every file pinned to a commit and checkable", () => {
  const m = manifest();
  assert.deepStrictEqual(C.manifestProblems(m), []);
  assert.ok(m.models.length >= 2);
  assert.ok(m.models.some((x) => /BPE/.test(x.tokenizer_kind)) && m.models.some((x) => /WordPiece|Unigram|SentencePiece/.test(x.tokenizer_kind)), "different kinds");
  for (const x of m.models) {
    assert.match(C.fileUrl(x, "tokenizer.json"), /^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/[0-9a-f]{40}\/tokenizer\.json$/);
    assert.ok(x.files.reduce((n, f) => n + f.size, 0) < 32 << 20, "small files");
  }
  // the GGUF of each model is the catalog's own file (same address, size and hash), when the catalog is in the checkout
  const cat = path.join(root, "src", "catalog", "data.json");
  if (fs.existsSync(cat)) {
    const rows = JSON.parse(fs.readFileSync(cat, "utf8")).models;
    for (const x of m.models) {
      const r = rows.find((y) => y.id === x.gguf.catalog_id);
      assert.ok(r, x.gguf.catalog_id + " is in the catalog");
      assert.deepStrictEqual([x.gguf.url, x.gguf.sha256, x.gguf.bytes, x.gguf.file], [r.url, r.sha256, r.size, r.file], x.id);
    }
  }
  // the hashes shared with the bf16 manifest are the same there
  const bf = path.join(__dirname, "mlx-bf16-manifest.txt");
  const q = m.models.find((x) => x.repo === "mlx-community/Qwen3-0.6B-bf16");
  if (q && fs.existsSync(bf)) {
    const t = fs.readFileSync(bf, "utf8");
    assert.ok(t.includes("revision " + q.revision));
    for (const f of q.files.filter((f) => f.sha256 && /mlx-bf16-manifest/.test(f.source || ""))) assert.ok(t.includes(f.sha256 + "  " + f.name), f.name);
  }
});

test("the manifest rules have teeth", () => {
  const broken = (edit) => { const m = manifest(); edit(m); return C.manifestProblems(m); };
  assert.ok(broken((m) => { m.models[0].revision = "main"; }).some((p) => /not a commit/.test(p)), "a branch is not pinned");
  assert.ok(broken((m) => { m.models[0].files[0].sha256 = "TODO"; }).some((p) => /not 64 hex/.test(p)), "a placeholder is not a hash");
  assert.ok(broken((m) => { const f = m.models[1].files[0]; f.sha256 = null; f.git_blob_sha1 = null; }).some((p) => /nothing to check/.test(p)));
  assert.ok(broken((m) => { const f = m.models[1].files[0]; f.sha256 = null; delete f.todo; }).some((p) => /must say so/.test(p)), "a missing SHA-256 is never silent");
  assert.ok(broken((m) => { delete m.models[0].files[0].size; }).some((p) => /no size/.test(p)));
  assert.ok(broken((m) => { m.models[0].files.push({ name: "model.safetensors", size: 10, sha256: "0".repeat(64) }); }).some((p) => /not one of the tokenizer files/.test(p)), "weights are never fetched here");
  assert.ok(broken((m) => { m.models[0].files.push({ name: "../x.json", size: 10, sha256: "0".repeat(64) }); }).some((p) => /not one of the tokenizer files/.test(p)));
  assert.ok(broken((m) => { m.models[0].files = m.models[0].files.filter((f) => f.name !== "tokenizer.json"); }).some((p) => /not listed/.test(p)));
  assert.ok(broken((m) => { m.models[0].repo = "https://example.org/x"; }).some((p) => /repository name/.test(p)));
  assert.ok(broken((m) => { m.models[0].gguf.url = m.models[0].gguf.url.replace("https:", "http:"); }).some((p) => /GGUF address/.test(p)));
  assert.ok(broken((m) => { m.models[0].gguf.url = "https://example.org/a/b/resolve/main/x.gguf"; }).some((p) => /GGUF address/.test(p)));
  assert.ok(broken((m) => { m.models[0].gguf.sha256 = ""; }).some((p) => /no SHA-256/.test(p)));
  assert.ok(broken((m) => { m.models[1].id = m.models[0].id; }).some((p) => /repeated id/.test(p)));
  assert.ok(broken((m) => { m.models.pop(); }).some((p) => /fewer than two/.test(p)));
  assert.ok(C.manifestProblems(null).length > 0 && C.manifestProblems({}).length > 0);
});

test("a downloaded file is kept only when it is the file of the manifest", () => {
  const b = Buffer.from('{"version":"1.0","model":{"type":"WordPiece"}}\n');
  const sha = crypto.createHash("sha256").update(b).digest("hex"), git = C.gitBlobSha1(b);
  // git's own id of the empty file and of "hello\n" (known values of git)
  assert.strictEqual(C.gitBlobSha1(Buffer.alloc(0)), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
  assert.strictEqual(C.gitBlobSha1(Buffer.from("hello\n")), "ce013625030ba8dba906f756967f9e9ca394464a");
  assert.deepStrictEqual([C.verifyBytes(b, { size: b.length, sha256: sha }).ok, C.verifyBytes(b, { size: b.length, sha256: sha }).how], [true, "SHA-256"]);
  const byGit = C.verifyBytes(b, { size: b.length, sha256: null, git_blob_sha1: git });
  assert.ok(byGit.ok && /git blob id/.test(byGit.how) && byGit.sha256 === sha, "accepted by the git blob id, and the SHA-256 to copy is given");
  const other = Buffer.from(b); other[5] ^= 1; // the same size, another content
  assert.match(C.verifyBytes(other, { size: b.length, sha256: sha }).why, /^SHA-256 /);
  assert.match(C.verifyBytes(other, { size: b.length, sha256: null, git_blob_sha1: git }).why, /^git blob id /);
  assert.match(C.verifyBytes(other, { size: b.length, sha256: sha, git_blob_sha1: C.gitBlobSha1(other) }).why, /^SHA-256 /, "a right git id does not excuse a wrong SHA-256");
  assert.match(C.verifyBytes(b, { size: b.length, sha256: sha, git_blob_sha1: C.gitBlobSha1(other) }).why, /^git blob id /, "both are checked when both are written");
  assert.match(C.verifyBytes(b, { size: b.length + 1, sha256: sha }).why, /bytes, the manifest says/);
  assert.strictEqual(C.verifyBytes(b, { size: b.length, sha256: null, git_blob_sha1: null }).ok, false);
});

test("the matrix follows the boxes; with none ticked it is Linux x86-64", () => {
  const os_ = (o) => C.matrix(o).include.map((x) => x.os);
  assert.deepStrictEqual(os_({ x86: true, arm: true, mac: true }), ["ubuntu-latest", "ubuntu-24.04-arm", "macos-15"]);
  assert.deepStrictEqual(os_({}), ["ubuntu-latest"]);
});

const OUT = [
  "running 1 test",
  'test native::tokenizer::a75_json_real_tests::a75_tokjson_real_folder_matches_gguf ... IDS DIFFER text 5 at position 2: "Emoji"',
  "  tokenizer.json: 21 ids, around the difference [0..8]: [1, 2, 3, 4, 5, 6, 7, 8]",
  "  gguf:           20 ids, around the difference [0..8]: [1, 2, 9, 4, 5, 6, 7, 8]",
  'TOKJSON-RESULT {"arch":"bert","different":1,"equal":29,"equal_unwrapped":29,"first":[{"at":2,"gguf_len":20,"json_len":21,"text":5}],"gguf_tokenizer":"bert","texts":30}',
  "FAILED",
].join("\n");

test("the result line and the difference lines are found also after the name of the test", () => {
  const r = C.resultOf(OUT);
  assert.deepStrictEqual([r.texts, r.equal, r.different, r.first[0].at], [30, 29, 1, 2]);
  assert.strictEqual(C.resultOf('TOKJSON-RESULT {"texts":30,'), null);
  assert.strictEqual(C.resultOf("TOKJSON-SKIPPED set BURITI_TEST_TOKJSON_DIR"), null);
  const d = C.differenceLines(OUT);
  assert.deepStrictEqual(d.length, 3);
  assert.match(d[0], /^IDS DIFFER text 5 at position 2/);
  assert.match(d[2], /^\s+gguf:\s+20 ids/);
});

test("the verdict of a model: equal on every text, with a result, and a test that ended well", () => {
  const model = { id: "bge-small-en-v1.5", tokenizer_kind: "WordPiece" };
  const good = { arch: "bert", gguf_tokenizer: "bert", texts: 30, equal: 30, equal_unwrapped: 30, different: 0, first: [] };
  const j = C.judge(model, { status: 0, result: good });
  assert.ok(j.ok && /^SAME {2}bge-small-en-v1\.5 \(WordPiece; GGUF tokenizer bert, architecture bert\): 30 of 30 texts/.test(j.line));
  const d = C.judge(model, { status: 101, result: C.resultOf(OUT) });
  assert.ok(!d.ok && /^DIFF {2}bge.*29 of 30 texts.*29 are equal apart from a wrapping special token; first differences: text 5 at 2 \(21 against 20 ids\)/.test(d.line));
  assert.strictEqual(C.judge(model, { status: 101, result: null, tail: "error[E0432]: unresolved import" }).ok, false, "no result is never a pass");
  assert.match(C.judge(model, { status: 101, result: null, tail: "panicked: tokenizer.json was refused" }).line, /^ERROR bge.*tokenizer\.json was refused/);
  assert.strictEqual(C.judge(model, { status: 0, result: { ...good, texts: 0, equal: 0 } }).ok, false, "nothing compared is not a pass");
  assert.strictEqual(C.judge(model, { status: 101, result: good }).ok, false, "a test that failed after printing is not a pass");
  assert.match(C.judge(model, { fetch_error: "tokenizer.json: HTTP 404" }).line, /^SKIP {2}bge.*HTTP 404/);
  assert.strictEqual(C.judge(model, { fetch_error: "x" }).ok, false);
});

// ---- the workflow, and the Rust test it runs (text only) ----
const workflow = path.join(root, ".github", "workflows", "compare-tokjson.yml");
const problems = (t) => {
  const code = t.replace(/\r\n/g, "\n").split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("not manual only");
  if (!/\npermissions:\n  contents: read\n/.test(code) || /: write/.test(code)) bad.push("permissions");
  if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(code)) bad.push("a secret");
  if (/actions\/cache|upload-artifact|download-artifact/.test(code)) bad.push("cache or artifact");
  if ((code.match(/if: github\.event\.repository\.private == false/g) || []).length < 2) bad.push("a job runs in the private repository");
  if ((code.match(/persist-credentials: false/g) || []).length !== (code.match(/uses: actions\/checkout@/g) || []).length) bad.push("the token stays in a checkout");
  for (const m of code.matchAll(/uses: (\S+)/g)) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(m[1])) bad.push("not pinned: " + m[1]);
  if (/pip |apt-get|brew |npm |npx |curl |wget |docker |cargo install|llama-/.test(code)) bad.push("something is installed, downloaded or started outside tools/ci-tokjson.js");
  if (/run:.*\$\{\{/.test(code)) bad.push("an input inside a command");
  for (const s of code.split("\n      - ").slice(1)) if (/cargo (build|test)|ci-tokjson\.js (fetch|ours)/.test(s) && !/timeout-minutes: \d+/.test(s)) bad.push("a long step without a time limit: " + s.split("\n")[0]);
  if (!/\n    timeout-minutes: \d+\n/.test(code)) bad.push("no time limit on the job");
  if (!/ci-tokjson\.js fetch --dir "\$RUNNER_TEMP\//.test(code)) bad.push("the downloads do not go outside the checkout");
  if (!/BURITI_CI_REQUIRED: "tokjson_fetch,build_tests,tokjson_ours"/.test(code)) bad.push("the comparison is not required");
  return bad;
};

test("compare-tokjson.yml: manual, read-only, no secret, no cache, pinned actions, time limits, nothing third-party", () => {
  if (!fs.existsSync(workflow)) return; // a checkout without workflows
  const t = fs.readFileSync(workflow, "utf8");
  assert.deepStrictEqual(problems(t), []);
  for (const [a, b] of [["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], ["tokjson_ours\"", "tokjson_other\""], ["actions/checkout@", "someone/checkout@"], ["timeout-minutes: 120", "x: 1"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(problems(t.split(a).join(b)).length > 0, "accepted without: " + a);
  }
  for (const f of t.match(/tools\/[A-Za-z0-9._/-]+\.(?:json|js)\b/g) || []) assert.ok(fs.existsSync(path.join(root, f)), f + " exists");
  assert.ok(fs.existsSync(C.MORE_TEXTS), "the extra texts exist");
  assert.ok(Array.isArray(JSON.parse(fs.readFileSync(C.MORE_TEXTS, "utf8"))));
});

test("the Rust test the workflow runs exists under the name the driver uses, and reads the variables the driver sets", () => {
  const parts = C.TEST.split("::");
  const file = path.join(root, "src", "native", "tokenizer", parts[2] + ".rs");
  if (!fs.existsSync(file)) return; // a checkout without the sources
  const src = fs.readFileSync(file, "utf8");
  assert.ok(src.includes("fn " + parts[3] + "()"), "the ignored test");
  for (const v of ["BURITI_TEST_TOKJSON_DIR", "BURITI_TEST_TOKJSON_GGUF", "BURITI_TEST_FILE", "TOKJSON-RESULT {}", "IDS DIFFER text "]) assert.ok(src.includes(v), v);
  const drv = fs.readFileSync(path.join(__dirname, "ci-tokjson.js"), "utf8");
  for (const v of ["BURITI_TEST_TOKJSON_DIR", "BURITI_TEST_TOKJSON_GGUF", "BURITI_TEST_FILE"]) assert.ok(drv.includes(v + ":"), v);
  // the eleven fixed texts of the Rust test are the eleven of the token comparisons (tools/ci-compare-run.js)
  const R = require("./ci-compare-run.js");
  const body = /const TEXTS: \[&str; 11\] = \[\n([\s\S]*?)\n\];/.exec(src.replace(/\r\n/g, "\n"));
  assert.ok(body, "the list of texts");
  const rust = body[1].split("\n").map((l) => l.trim().replace(/,$/, "")).map((l) => JSON.parse(l.replace(/\\u\{([0-9a-f]+)\}/g, (_, h) => JSON.stringify(String.fromCodePoint(parseInt(h, 16))).slice(1, -1)).replace(/\\'/g, "'")));
  assert.deepStrictEqual(rust, R.TOKEN_TEXTS);
});

test("a difference that is only the NFC normalizer of the file is reported and does not fail the model; one more real difference does", () => {
  const model = { id: "qwen3-0.6b", tokenizer_kind: "BPE" };
  const r = { arch: "qwen3", gguf_tokenizer: "gpt2", texts: 30, equal: 29, equal_unwrapped: 29, different: 1, known_nfc: 1, first: [{ text: 14, at: 1, json_len: 12, gguf_len: 13 }] };
  const j = C.judge(model, { status: 0, result: r });
  assert.ok(j.ok && /^SAME {2}qwen3-0\.6b.*29 of 30 texts.*1 more differ only by the NFC normalizer/.test(j.line), j.line);
  assert.ok(!C.judge(model, { status: 0, result: { ...r, equal: 28, equal_unwrapped: 28, different: 2 } }).ok);
  assert.ok(!C.judge(model, { status: 0, result: { ...r, known_nfc: 0 } }).ok);
  assert.ok(!C.judge(model, { status: 0, result: { ...r, known_nfc: 2 } }).ok);
});
