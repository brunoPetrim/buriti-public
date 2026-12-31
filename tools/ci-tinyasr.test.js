// Tests of the pure parts of tools/ci-tinyasr.js (the manifest rules, the parsing, the verdict) and static checks of the workflow
// and of the files it needs. Nothing is downloaded, built or started. Run: node --test tools/ci-tinyasr.test.js
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs"), path = require("path");
const C = require("./ci-tinyasr.js");

const manifest = () => JSON.parse(fs.readFileSync(C.MANIFEST, "utf8"));

test("the manifest in the repository can be used: every file has a size and a hash, every address is https and pinned", () => {
  const m = manifest();
  assert.deepStrictEqual(C.manifestProblems(m), []);
  assert.strictEqual(m.upstream.commit, "c2e03f26442ab2e4b9e14c3919a85eede2f86d84");
  // the library is built from these files alone: its models and its web folder are never fetched
  assert.ok(m.upstream.files.every((f) => /^(Cargo\.toml|LICENSE|README\.md|src\/[a-z_/]+\.rs)$/.test(f.path)), "only sources");
  assert.ok(m.upstream.files.reduce((n, f) => n + f.size, 0) < 2 << 20, "under 2 MB of sources");
  assert.strictEqual(m.model.size, 32201841);
});

test("the manifest rules have teeth", () => {
  const broken = (edit) => { const m = manifest(); edit(m); return C.manifestProblems(m); };
  assert.ok(broken((m) => { m.model.sha256 = "TO-BE-FILLED"; }).some((p) => /model: no SHA-256/.test(p)), "a placeholder is not a hash");
  assert.ok(broken((m) => { m.upstream.files[3].sha256 = m.upstream.files[3].sha256.toUpperCase(); }).length > 0, "upper case is not what the tool computes");
  assert.ok(broken((m) => { delete m.audio[0].size; }).some((p) => /no size/.test(p)));
  assert.ok(broken((m) => { m.model.url = m.model.url.replace("https:", "http:"); }).some((p) => /https/.test(p)));
  assert.ok(broken((m) => { m.model.url = "https://example.org/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/x.tzf.gz"; }).some((p) => /https on/.test(p)), "another host");
  assert.ok(broken((m) => { m.model.url = m.model.url.replace(/[0-9a-f]{40}/, "main"); }).some((p) => /pinned/.test(p)), "a branch is not a commit");
  assert.ok(broken((m) => { m.upstream.commit = "main"; }).some((p) => /no commit/.test(p)));
  assert.ok(broken((m) => { m.upstream.base = "https://raw.githubusercontent.com/someone/else/" + m.upstream.commit + "/"; }).some((p) => /base address/.test(p)));
  assert.ok(broken((m) => { m.upstream.files.push({ path: "../outside.rs", size: 1, sha256: "0".repeat(64) }); }).some((p) => /unsafe path/.test(p)));
  assert.ok(broken((m) => { m.upstream.files.push({ path: "/etc/passwd", size: 1, sha256: "0".repeat(64) }); }).some((p) => /unsafe path/.test(p)));
  assert.ok(broken((m) => { m.upstream.files = m.upstream.files.filter((f) => f.path !== "src/lib.rs"); }).some((p) => /not listed/.test(p)));
  assert.ok(broken((m) => { m.audio = []; }).some((p) => /no clip/.test(p)));
  assert.ok(broken((m) => { m.audio[0].language = "english"; }).some((p) => /language/.test(p)));
  assert.ok(C.manifestProblems(null).length > 0 && C.manifestProblems({}).length > 0);
});

test("the matrix follows the boxes; with none ticked it is Linux x86-64", () => {
  const os = (o) => C.matrix(o).include.map((x) => x.os);
  assert.deepStrictEqual(os({ x86: true, arm: true }), ["ubuntu-latest", "ubuntu-24.04-arm"]);
  assert.deepStrictEqual(os({ mac: true }), ["macos-15"]);
  assert.deepStrictEqual(os({}), ["ubuntu-latest"]);
  assert.deepStrictEqual(os({ x86: true, arm: true, mac: true }).length, 3);
});

test("every clip runs greedy and with the beam of the library", () => {
  const r = C.runs({ audio: [{ name: "jfk.wav", language: "en" }, { name: "b-pt.wav", language: "pt" }] });
  assert.deepStrictEqual(r.map((x) => x.id), ["jfk-beam1", "jfk-beam4", "b-pt-beam1", "b-pt-beam4"]);
  assert.deepStrictEqual([r[0].beam, r[1].beam, r[3].language, r[3].clip], [1, 4, "pt", "b-pt.wav"]);
});

test("the result line is found also after the name of the test, and a damaged one is no result", () => {
  const out = "running 1 test\ntest native::tinyasr::tests::a74_tasr_real_file ... pack: 4 languages\nTINYASR-RESULT {\"tokens\":[5,6],\"text\":\"ok {x}\"}\nok\n";
  assert.deepStrictEqual(C.resultOf(out, "TINYASR-RESULT"), { tokens: [5, 6], text: "ok {x}" });
  assert.deepStrictEqual(C.resultOf("test a ... TINYASR-RESULT {\"tokens\":[]}\r\n", "TINYASR-RESULT"), { tokens: [] });
  assert.strictEqual(C.resultOf("TINYASR-RESULT {\"tokens\":[5,", "TINYASR-RESULT"), null);
  assert.strictEqual(C.resultOf("TINYASR-UPSTREAM {\"tokens\":[5]}", "TINYASR-RESULT"), null);
  assert.strictEqual(C.resultOf("", "TINYASR-RESULT"), null);
});

function dumpOf(frames, width, values) {
  const b = Buffer.alloc(16 + 4 * values.length);
  b.write("TASRENC1", 0, "latin1");
  b.writeUInt32LE(frames, 8);
  b.writeUInt32LE(width, 12);
  values.forEach((v, i) => b.writeFloatLE(v, 16 + 4 * i));
  return b;
}

test("an encoder file is read only when its size is its shape", () => {
  const d = C.readDump(dumpOf(2, 3, [1, 2, 3, 4, 5, 6]));
  assert.deepStrictEqual([d.frames, d.width, Array.from(d.v)], [2, 3, [1, 2, 3, 4, 5, 6]]);
  assert.strictEqual(C.readDump(dumpOf(2, 3, [1, 2, 3, 4, 5])), null, "a value is missing");
  assert.strictEqual(C.readDump(Buffer.from("TASRENC2" + "\0".repeat(8), "latin1")), null, "another mark");
  assert.strictEqual(C.readDump(Buffer.alloc(3)), null);
  assert.strictEqual(C.readDump("TASRENC1"), null);
});

test("the encoder outputs agree within rounding and disagree when a value is wrong", () => {
  const base = Array.from({ length: 200 }, (_, i) => Math.sin(i) * 2);
  const dump = (v) => C.readDump(dumpOf(20, 10, v));
  const same = C.encoderDiff(dump(base.map((v) => v * (1 + 1e-5))), dump(base));
  assert.ok(same.ok && same.max_rel < 1e-4 && same.mean_rel < 1e-4, JSON.stringify(same));
  // one value off by a seventh of the size of the output: the largest difference tells, and where
  const one = base.slice();
  one[57] += 0.2;
  const spike = C.encoderDiff(dump(one), dump(base));
  assert.ok(!spike.ok && spike.max_rel > C.TOL.max && spike.mean_rel < C.TOL.mean, JSON.stringify(spike));
  assert.deepStrictEqual([spike.worst_frame, spike.worst_channel], [5, 7]);
  // everything a little off: the mean tells
  const drift = C.encoderDiff(dump(base.map((v) => v * 1.01 + 0.005)), dump(base));
  assert.ok(!drift.ok && drift.mean_rel > C.TOL.mean && drift.max_rel < C.TOL.max, JSON.stringify(drift));
  // shapes, missing files, values that are not numbers
  assert.match(C.encoderDiff(C.readDump(dumpOf(10, 20, base)), dump(base)).why, /shapes differ/);
  assert.strictEqual(C.encoderDiff(null, dump(base)).ok, false);
  const nan = base.slice();
  nan[3] = NaN;
  assert.strictEqual(C.encoderDiff(dump(nan), dump(base)).ok, false);
  assert.strictEqual(C.encoderDiff(dump(base.map(() => 0)), dump(base.map(() => 0))).ok, false, "an output of zeros proves nothing");
});

test("the verdict asks for equal token ids, frames and text, and an encoder that agrees", () => {
  const enc = { ok: true, max: 1e-5, mean: 1e-6, rms: 1, max_rel: 1e-5, mean_rel: 1e-6, worst_frame: 0, worst_channel: 0 };
  const r = () => ({ samples: 176000, frames: 275, width: 512, tokens: [42, 7, 9], token_frames: [3, 4, 9], text: "And so" });
  const failed = (o, t, e) => C.judge(o, t, e || enc).checks.filter((c) => !c.ok).map((c) => c.name);
  assert.deepStrictEqual(failed(r(), r()), []);
  assert.strictEqual(C.judge(r(), r(), enc).ok, true);
  assert.deepStrictEqual(failed({ ...r(), tokens: [42, 8, 9] }, r()), ["token ids are equal"]);
  assert.match(C.judge({ ...r(), tokens: [42, 8, 9] }, r(), enc).checks.find((c) => !c.ok).detail, /first difference is at token 1/);
  assert.match(C.judge({ ...r(), tokens: [42, 7] }, r(), enc).checks.find((c) => !c.ok).detail, /first difference is at token 2/);
  assert.deepStrictEqual(failed({ ...r(), token_frames: [3, 5, 9] }, r()), ["tokens are on the same frames"]);
  assert.deepStrictEqual(failed({ ...r(), text: "and so" }, r()), ["the text is equal"]);
  assert.deepStrictEqual(failed({ ...r(), samples: 1 }, r()), ["the same samples went in"]);
  assert.deepStrictEqual(failed({ ...r(), frames: 274 }, r()), ["the same number of encoder frames"]);
  assert.deepStrictEqual(failed(r(), r(), { ok: false, why: "shapes differ" }), ["the encoder output agrees"]);
  assert.strictEqual(C.judge(null, r(), enc).ok, false);
  assert.strictEqual(C.judge(r(), null, enc).ok, false);
  const lines = C.render([{ id: "jfk-beam4", verdict: C.judge({ ...r(), text: "x" }, r(), enc), note: "n" }, { id: "jfk-beam1", verdict: C.judge(r(), r(), enc) }]);
  assert.ok(lines[0] === "FAIL jfk-beam4" && lines.some((l) => /^ {2}FAIL the text is equal: ours "x", the library "And so"$/.test(l)) && lines.includes("  note: n") && lines.includes("PASS jfk-beam1"));
});

// ---- the workflow and the files it needs (text only) ----
const root = path.join(__dirname, "..");
const workflow = path.join(root, ".github", "workflows", "compare-tinyasr.yml");
const problems = (t) => {
  const code = t.replace(/\r\n/g, "\n").split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("not manual only");
  if (!/\npermissions:\n  contents: read\n/.test(code) || /: write/.test(code)) bad.push("permissions");
  if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(code)) bad.push("a secret");
  if (/actions\/cache|upload-artifact|download-artifact/.test(code)) bad.push("cache or artifact");
  if ((code.match(/if: github\.event\.repository\.private == false/g) || []).length < 1) bad.push("runs in the private repository");
  if ((code.match(/persist-credentials: false/g) || []).length !== (code.match(/uses: actions\/checkout@/g) || []).length) bad.push("the token stays in a checkout");
  for (const m of code.matchAll(/uses: (\S+)/g)) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(m[1])) bad.push("not pinned: " + m[1]);
  if (/pip |apt-get|brew |npm |npx |curl |wget |docker |cargo install/.test(code)) bad.push("something is installed or downloaded outside tools/ci-tinyasr.js");
  for (const s of code.split("\n      - ").slice(1)) if (/cargo (build|test)|ci-tinyasr\.js (fetch|upstream|ours)/.test(s) && !/timeout-minutes: \d+/.test(s)) bad.push("a long step without a time limit: " + s.split("\n")[0]);
  if (!/\n    timeout-minutes: \d+\n/.test(code)) bad.push("no time limit on the job");
  if (!/cargo build --release --offline/.test(code)) bad.push("the library is not built offline");
  if (!/ci-tinyasr\.js fetch --dir "\$RUNNER_TEMP\//.test(code)) bad.push("the downloads do not go outside the checkout");
  if (!/BURITI_CI_REQUIRED: "?[a-z_,]*tasr_compare/.test(code)) bad.push("the comparison is not required");
  return bad;
};

test("compare-tinyasr.yml: manual, read-only, no secret, no cache, pinned actions, time limits, the library built offline from checked files", () => {
  if (!fs.existsSync(workflow)) return; // a checkout without workflows
  const t = fs.readFileSync(workflow, "utf8");
  assert.deepStrictEqual(problems(t), []);
  for (const [a, b] of [["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], [" --offline", ""], ["tasr_compare", "tasr_other"], ["actions/checkout@", "someone/checkout@"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(problems(t.split(a).join(b)).length > 0, "accepted without: " + a);
  }
  // every tool the workflow names exists, and the test it runs is in the source
  for (const f of t.match(/tools\/[A-Za-z0-9._/-]+\.(?:json|js)\b/g) || []) assert.ok(fs.existsSync(path.join(root, f)), f + " exists");
  const tests = path.join(root, "src", "native", "tinyasr", "tests.rs");
  if (fs.existsSync(tests)) assert.ok(fs.readFileSync(tests, "utf8").includes("fn " + C.TEST.split("::").pop() + "()"), "the ignored test exists");
});

test("our probe is small, has no dependency but the library, and what it appends only calls the library", () => {
  const dir = path.join(__dirname, "ci-tinyasr");
  const toml = fs.readFileSync(path.join(dir, "Cargo.toml"), "utf8");
  const deps = toml.slice(toml.indexOf("[dependencies]"), toml.indexOf("[profile.release]")).split("\n").filter((l) => /=/.test(l));
  assert.deepStrictEqual(deps, ['tinyasr = { path = "../upstream" }']);
  const probe = fs.readFileSync(path.join(dir, "probe.rs"), "utf8"), main = fs.readFileSync(path.join(dir, "src", "main.rs"), "utf8");
  assert.ok(/^\n\/\/ -+\n\/\/ Appended by Buriti's CI/.test(probe) && /pub mod buriti_probe \{/.test(probe));
  for (const src of [probe, main]) assert.ok(!/unsafe|std::process::Command|std::net|include!|extern "C"/.test(src), "no unsafe code, no process, no network");
  assert.ok(main.includes("tinyasr::buriti_probe::run(") && main.includes("TINYASR-UPSTREAM") && main.includes("TASRENC1"));
});

test("a WAV with extra chunks becomes the plain file our program reads, with the same samples", () => {
  const samples = Buffer.from([1, 0, 2, 0, 3, 0, 255, 127]);
  const fmt = Buffer.alloc(16); fmt.writeUInt16LE(1, 0); fmt.writeUInt16LE(1, 2); fmt.writeUInt32LE(16000, 4); fmt.writeUInt32LE(32000, 8); fmt.writeUInt16LE(2, 12); fmt.writeUInt16LE(16, 14);
  const chunk = (id, body) => { const h = Buffer.alloc(8); h.write(id, 0, "latin1"); h.writeUInt32LE(body.length, 4); return Buffer.concat([h, body, Buffer.alloc(body.length & 1)]); };
  const wav = (chunks) => { const body = Buffer.concat([Buffer.from("WAVE", "latin1"), ...chunks]); const h = Buffer.alloc(8); h.write("RIFF", 0, "latin1"); h.writeUInt32LE(body.length, 4); return Buffer.concat([h, body]); };
  const plain = wav([chunk("fmt ", fmt), chunk("data", samples)]);
  assert.strictEqual(plain.length, 44 + samples.length);
  // an odd-sized LIST chunk before the data, as an encoder writes it
  const out = C.plainWav(wav([chunk("fmt ", fmt), chunk("LIST", Buffer.from("INFOISFTabc", "latin1")), chunk("data", samples)]));
  assert.deepStrictEqual(out, plain, "byte for byte the plain file");
  assert.deepStrictEqual(C.plainWav(plain), plain, "a plain file stays as it is");
  assert.strictEqual(out.toString("latin1", 36, 40), "data");
  const stereo = Buffer.from(fmt); stereo.writeUInt16LE(2, 2);
  assert.throws(() => C.plainWav(wav([chunk("fmt ", stereo), chunk("data", samples)])), /16 kHz mono/);
  assert.throws(() => C.plainWav(wav([chunk("fmt ", fmt)])), /no data/);
  assert.throws(() => C.plainWav(Buffer.from("not a wav file at all")), /not a WAV/);
});
