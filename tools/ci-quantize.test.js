// Tests of the pure parts of tools/ci-quantize.js (the list of types, the GGUF header, the tensor-by-tensor comparison, the qsort
// verdict, the report lines) and static checks of compare-quantize.yml. Nothing is downloaded, built or started.
// Run: node --test tools/ci-quantize.test.js      Planted bugs: BURITI_PLANT_A75_CIQ=1..5 (each makes at least one test here fail).
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs"), os = require("os"), path = require("path");
const C = require("./ci-quantize.js");

// ---- a tiny GGUF writer for the tests: metadata, tensor table, aligned data ----
function gguf({ kv = [], tensors, align = 32, version = 3 }) {
  const parts = [];
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); parts.push(b); };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); parts.push(b); };
  const str = (s) => { const b = Buffer.from(s, "utf8"); u64(b.length); parts.push(b); };
  parts.push(Buffer.from("GGUF", "latin1")); u32(version); u64(tensors.length); u64(kv.length);
  for (const [k, t, v] of kv) {
    str(k); u32(t);
    if (t === 8) str(v);
    else if (t === 4) u32(v);
    else if (t === 9) { u32(v.type); u64(v.items.length); for (const x of v.items) v.type === 8 ? str(x) : u32(x); }
    else throw new Error("test writer: type " + t);
  }
  let rel = 0;
  const rels = tensors.map((t) => { const r = rel; rel = Math.ceil((rel + t.data.length) / align) * align; return r; });
  tensors.forEach((t, i) => { str(t.name); u32(t.dims.length); for (const d of t.dims) u64(d); u32(t.type); u64(rels[i]); });
  let head = Buffer.concat(parts);
  head = Buffer.concat([head, Buffer.alloc(Math.ceil(head.length / align) * align - head.length)]);
  const data = Buffer.alloc(rel);
  tensors.forEach((t, i) => t.data.copy(data, rels[i]));
  return Buffer.concat([head, data]);
}
const fill = (n, seed) => Buffer.from(Array.from({ length: n }, (_, i) => (i * 31 + seed * 7 + 3) & 255));
const side = (buf) => ({ header: C.parseGguf(buf, buf.length), read: (o, n) => buf.subarray(o, o + n) });
// two IQ1_S blocks (256 elements = 50 bytes each), one Q4_K block, one F32 vector
const base = () => [
  { name: "blk.0.attn_q.weight", dims: [256, 2], type: 19, data: fill(100, 1) },
  { name: "blk.0.ffn_down.weight", dims: [256, 1], type: 12, data: fill(144, 2) },
  { name: "output_norm.weight", dims: [5], type: 0, data: fill(20, 3) },
];
const KV = [["general.architecture", 8, "qwen3"], ["tokenizer.ggml.tokens", 9, { type: 8, items: ["a", "bc", "def"] }], ["some.numbers", 9, { type: 4, items: [1, 2, 3] }]];

test("the list of types: the default, `all`, any case and separators; an unknown type is refused, never dropped", () => {
  assert.deepStrictEqual(C.planTypes(""), C.DEFAULT_TYPES);
  assert.deepStrictEqual(C.planTypes(undefined), C.DEFAULT_TYPES);
  assert.strictEqual(C.DEFAULT_TYPES.length, 12);
  for (const t of ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "Q4_K_M", "Q2_K"]) assert.ok(C.DEFAULT_TYPES.includes(t), t);
  assert.deepStrictEqual(C.planTypes("iq1_s, q4-k-m  IQ1_S"), ["IQ1_S", "Q4_K_M"]);
  assert.deepStrictEqual(C.planTypes("ALL"), C.KNOWN_TYPES);
  assert.deepStrictEqual(C.planTypes("All"), C.KNOWN_TYPES);
  assert.throws(() => C.planTypes("IQ3_M,IQ9_Z"), /unknown quantization type\(s\): IQ9_Z/);
  assert.throws(() => C.planTypes("Q4_K_M; rm -rf /"), /unknown quantization type/);
  assert.throws(() => C.planTypes("F16"), /unknown/, "a float copy is not a quantization");
  // every default type is a type the Rust quantizer names (src/quantize/mod.rs), when the source is in the checkout
  const src = path.join(__dirname, "..", "src", "quantize", "mod.rs");
  if (fs.existsSync(src)) { const t = fs.readFileSync(src, "utf8"); for (const k of C.KNOWN_TYPES) assert.ok(t.includes('"' + k + '"'), k + " is a name of the quantizer"); }
});

test("the two qsort types run three times outside Windows, every other type once", () => {
  assert.deepStrictEqual(C.modesFor("IQ1_S", "linux"), ["default", "stable", "msvc"]);
  assert.deepStrictEqual(C.modesFor("IQ1_M", "darwin"), ["default", "stable", "msvc"]);
  assert.deepStrictEqual(C.modesFor("IQ1_M", "win32"), ["default"]);
  assert.deepStrictEqual(C.modesFor("IQ2_XXS", "linux"), ["default"]);
  assert.deepStrictEqual(C.modesFor("Q4_K_M", "darwin"), ["default"]);
});

test("the matrix follows the boxes; with none ticked it is Linux x86-64", () => {
  const os_ = (o) => C.matrix(o).include.map((x) => x.os);
  assert.deepStrictEqual(os_({ x86: true, arm: true, mac: true }), ["ubuntu-latest", "ubuntu-24.04-arm", "macos-15"]);
  assert.deepStrictEqual(os_({ mac: true }), ["macos-15"]);
  assert.deepStrictEqual(os_({}), ["ubuntu-latest"]);
});

test("the header: tensors with their place and size, metadata skipped whatever its type, alignment respected", () => {
  const buf = gguf({ kv: KV, tensors: base() });
  const h = C.parseGguf(buf, buf.length);
  assert.strictEqual(h.tensors.length, 3);
  assert.strictEqual(h.meta["general.architecture"], "qwen3");
  assert.deepStrictEqual(h.tensors.map((t) => [t.name, t.bytes, t.block]), [["blk.0.attn_q.weight", 100, 50], ["blk.0.ffn_down.weight", 144, 144], ["output_norm.weight", 20, 4]]);
  for (const [i, t] of h.tensors.entries()) { assert.strictEqual(t.offset % 32, 0); assert.deepStrictEqual(buf.subarray(t.offset, t.offset + t.bytes), base()[i].data); }
  // another alignment, named in the file
  const b64 = gguf({ kv: [["general.alignment", 4, 64], ...KV], tensors: base(), align: 64 });
  const h64 = C.parseGguf(b64, b64.length);
  assert.strictEqual(h64.align, 64);
  assert.deepStrictEqual(b64.subarray(h64.tensors[1].offset, h64.tensors[1].offset + 144), base()[1].data);
  // a cut header asks for more bytes; a cut data area and another file are errors
  assert.throws(() => C.parseGguf(buf.subarray(0, 60), buf.length), /need more bytes/);
  assert.throws(() => C.parseGguf(buf, buf.length - 30), /runs past the end/);
  assert.throws(() => C.parseGguf(Buffer.from("GGML0000000000000000000000000000"), 32), /not a GGUF/);
  // a tensor type the table does not know takes the bytes up to the next tensor, and says so
  const odd = base(); odd[1].type = 99;
  const ho = C.parseGguf(gguf({ tensors: odd }), gguf({ tensors: odd }).length);
  assert.ok(ho.tensors[1].size_from_gap && ho.tensors[1].bytes === 160);
});

test("identical tensors under different metadata and a different tensor order are identical", () => {
  const a = gguf({ kv: KV, tensors: base() });
  const b = gguf({ kv: [["general.name", 8, "written by another program"], ["general.quantization_version", 4, 2]], tensors: base().reverse() });
  const c = C.compareTensors(side(a), side(b));
  assert.deepStrictEqual([c.compared, c.equal, c.identical, c.n_different, c.different.length], [3, 3, true, 0, 0]);
  assert.deepStrictEqual(c.types, { IQ1_S: 1, Q4_K: 1, F32: 1 });
  assert.match(C.cmpLine(c), /^3 of 3 tensors byte-identical$/);
});

test("TEETH: one different byte is found, in whichever block it is, with the tensor, the block count and the place", () => {
  const ref = gguf({ kv: KV, tensors: base() });
  for (const at of [0, 49, 50, 99]) { // first and last byte of each of the two blocks
    const t = base(); t[0].data = Buffer.from(t[0].data); t[0].data[at] ^= 1;
    const c = C.compareTensors(side(gguf({ kv: KV, tensors: t })), side(ref));
    assert.strictEqual(c.identical, false, "byte " + at);
    assert.deepStrictEqual([c.equal, c.compared, c.n_different], [2, 3, 1]);
    assert.deepStrictEqual(c.different, [{ name: "blk.0.attn_q.weight", type: "IQ1_S", why: `1 of 2 blocks differ, the first at byte ${at}` }]);
  }
  // both blocks, and a chunk size smaller than the tensor (the comparison reads in pieces)
  const t = base(); t[0].data = Buffer.from(t[0].data); t[0].data[3] ^= 255; t[0].data[77] ^= 255;
  const c = C.compareTensors(side(gguf({ tensors: t })), side(ref), { chunk: 50 });
  assert.match(c.different[0].why, /^2 of 2 blocks differ, the first at byte 3$/);
  assert.match(C.cmpLine(c), /2 of 3 tensors byte-identical; first differing: blk\.0\.attn_q\.weight \[IQ1_S: 2 of 2 blocks/);
});

test("TEETH: another type with the same bytes, another shape, a missing and an extra tensor are all differences", () => {
  const ref = gguf({ tensors: base() });
  // IQ3_S and Q3_K both have 110-byte blocks: the same bytes under another type are NOT the same tensor
  const x = base(), y = base();
  x[1] = { name: "blk.0.ffn_down.weight", dims: [256, 1], type: 21, data: fill(110, 5) };
  y[1] = { name: "blk.0.ffn_down.weight", dims: [256, 1], type: 11, data: fill(110, 5) };
  const c1 = C.compareTensors(side(gguf({ tensors: x })), side(gguf({ tensors: y })));
  assert.strictEqual(c1.identical, false);
  assert.match(c1.different[0].why, /^type IQ3_S against Q3_K$/);
  const shape = base(); shape[0].dims = [2, 256];
  assert.match(C.compareTensors(side(gguf({ tensors: shape })), side(ref)).different[0].why, /^shape \[2,256\] against \[256,2\]$/);
  const fewer = C.compareTensors(side(gguf({ tensors: base().slice(0, 2) })), side(ref));
  assert.deepStrictEqual([fewer.identical, fewer.equal, fewer.missing_in_ours], [false, 2, ["output_norm.weight"]]);
  const more = C.compareTensors(side(ref), side(gguf({ tensors: base().slice(1) })));
  assert.deepStrictEqual([more.identical, more.missing_in_reference], [false, ["blk.0.attn_q.weight"]]);
  assert.match(C.cmpLine(more), /1 tensors only in ours \(blk\.0\.attn_q\.weight\)/);
  // two empty files prove nothing
  assert.strictEqual(C.compareTensors(side(gguf({ tensors: [] })), side(gguf({ tensors: [] }))).identical, false);
  // only the first differing tensors are named, all are counted
  const many = Array.from({ length: 12 }, (_, i) => ({ name: "t" + i, dims: [4], type: 0, data: fill(16, i) }));
  const other = many.map((t) => ({ ...t, data: fill(16, 100) }));
  const cm = C.compareTensors(side(gguf({ tensors: many })), side(gguf({ tensors: other })));
  assert.deepStrictEqual([cm.n_different, cm.different.length, cm.more_different], [12, 8, 4]);
});

test("the comparison of two files on the disk reads the header in pieces and gives the same result", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ciq-"));
  const big = Array.from({ length: 3000 }, (_, i) => "token-" + i + "-" + "x".repeat(40));
  const kv = [["tokenizer.ggml.tokens", 9, { type: 8, items: big }]];
  const t = base(); t[2].data = Buffer.from(t[2].data); t[2].data[19] ^= 4;
  fs.writeFileSync(path.join(dir, "a.gguf"), gguf({ kv, tensors: t }));
  fs.writeFileSync(path.join(dir, "b.gguf"), gguf({ kv: KV, tensors: base() }));
  const c = C.compareFiles(path.join(dir, "a.gguf"), path.join(dir, "b.gguf"));
  assert.deepStrictEqual([c.equal, c.compared, c.different[0].name, c.different[0].why], [2, 3, "output_norm.weight", "1 of 5 blocks differ, the first at byte 19"]);
  assert.strictEqual(C.compareFiles(path.join(dir, "b.gguf"), path.join(dir, "b.gguf")).identical, true);
});

const same = { identical: true, equal: 310, compared: 310, missing_in_ours: [], missing_in_reference: [], different: [], n_different: 0, types: { IQ1_S: 196, Q4_K: 114 } };
const diff = { identical: false, equal: 276, compared: 310, missing_in_ours: [], missing_in_reference: [], n_different: 34, types: {}, different: [{ name: "blk.3.ffn_up.weight", type: "IQ1_S", why: "2 of 12288 blocks differ, the first at byte 4410" }] };

test("the qsort verdict names the order that equals this system's llama-quantize", () => {
  assert.strictEqual(C.qsortVerdict({ default: same, stable: same, msvc: diff }).order, "stable");
  assert.match(C.qsortVerdict({ default: same, stable: same, msvc: diff }).text, /the default is right here/);
  const m = C.qsortVerdict({ default: diff, stable: diff, msvc: same });
  assert.strictEqual(m.order, "msvc");
  assert.match(m.text, /default of this system should change/);
  assert.strictEqual(C.qsortVerdict({ default: diff, stable: diff, msvc: diff }).order, "neither");
  assert.strictEqual(C.qsortVerdict({ default: same, stable: same, msvc: same }).order, "either");
  assert.strictEqual(C.qsortVerdict({ default: same, stable: null, msvc: same }).order, "unknown");
  assert.match(C.qsortVerdict({ default: diff, stable: same, msvc: diff }).text, /a defect/);
});

test("the report lines and the verdict of the job", () => {
  const ok = (cmp) => ({ ok: true, seconds: 1, cmp });
  const R = { platform: "linux", arch: "arm64", llama_tag: "b13683", source: "f16", imatrix: "m.imatrix.gguf", chunks: 6, threads: 4, error: null, types: [
    { type: "IQ3_M", reference: { ok: true }, ours: { default: ok(same) }, qsort: null },
    { type: "IQ1_S", reference: { ok: true }, ours: { default: ok(same), stable: ok(same), msvc: ok(diff) }, qsort: C.qsortVerdict({ default: same, stable: same, msvc: diff }) },
  ] };
  const L = C.render(R);
  assert.match(L[0], /^system linux\/arm64; llama\.cpp b13683; /);
  assert.ok(L.some((l) => /^SAME {2}IQ3_M: 310 of 310 tensors byte-identical \(reference tensor types: IQ1_S 196, Q4_K 114\)$/.test(l)));
  assert.ok(L.some((l) => /^DIFF {2}IQ1_S \[BURITI_IQ1_QSORT=msvc\]: 276 of 310 tensors byte-identical; first differing: blk\.3\.ffn_up\.weight \[IQ1_S: 2 of 12288 blocks differ, the first at byte 4410\]; and 30 more/.test(l)));
  assert.ok(L.some((l) => /^QSORT IQ1_S: the STABLE order equals/.test(l)));
  assert.strictEqual(C.allDefaultSame(R), true, "a forced run that differs is the experiment, not a failure");
  const bad = JSON.parse(JSON.stringify(R));
  bad.types[0].ours.default.cmp = diff;
  assert.strictEqual(C.allDefaultSame(bad), false);
  const noref = JSON.parse(JSON.stringify(R));
  noref.types[0].reference = { ok: false, error: "exit 1: unknown type" };
  assert.strictEqual(C.allDefaultSame(noref), false);
  assert.ok(C.render(noref).some((l) => /^NOREF IQ3_M: llama-quantize wrote no file: exit 1/.test(l)));
  const failed = JSON.parse(JSON.stringify(R));
  failed.types[1].ours.default = { ok: false, error: "quantize IQ1_S: error" };
  assert.strictEqual(C.allDefaultSame(failed), false);
  assert.ok(C.render(failed).some((l) => /^ERROR IQ1_S: quantize IQ1_S: error$/.test(l)));
  assert.strictEqual(C.allDefaultSame({ ...R, types: [] }), false, "nothing compared is not a pass");
  assert.strictEqual(C.allDefaultSame({ ...R, error: "the package has no llama-quantize" }), false);
});

test("only llama-quantize inside the verified folder is ever started", async () => {
  const root = path.join(os.tmpdir(), "pkg-root");
  assert.ok(C.checkQuantizeBinary(path.join(root, "build", "bin", "llama-quantize"), root));
  assert.ok(C.checkQuantizeBinary(path.join(root, "llama-quantize.exe"), root));
  for (const n of ["llama-server", "llama-bench", "llama-connect", "llama-cli", "llama-imatrix", "sh", "llama-quantize-evil"]) assert.throws(() => C.checkQuantizeBinary(path.join(root, n), root), /refused/, n);
  assert.throws(() => C.checkQuantizeBinary(path.join(os.tmpdir(), "elsewhere", "llama-quantize"), root), /not inside/);
  // the arguments are the fixed shape and nothing of the package is started for a type that is not known
  let seen = null;
  const fake = (exe, args, o) => { seen = { exe, args, cwd: o.cwd, stdio: o.stdio }; const E = require("events"); const p = new E(); p.stdout = new E(); p.stderr = new E(); p.kill = () => {}; setImmediate(() => { p.stderr.emit("data", "main: failed"); p.emit("close", 1, null); }); return p; };
  const r = await C.runLlamaQuantize({ bin: path.join(root, "llama-quantize"), root, source: "s.gguf", matrixFile: "m.gguf", out: path.join(os.tmpdir(), "never-written.gguf"), type: "IQ1_S", threads: 4, spawnFn: fake });
  assert.deepStrictEqual(seen.args, ["--imatrix", "m.gguf", "s.gguf", path.join(os.tmpdir(), "never-written.gguf"), "IQ1_S", "4"]);
  assert.strictEqual(seen.stdio[0], "ignore");
  assert.deepStrictEqual([r.ok, /exit 1: main: failed/.test(r.error)], [false, true]);
  assert.throws(() => C.runLlamaQuantize({ bin: path.join(root, "llama-quantize"), root, type: "COPY", spawnFn: fake }), /not a known type/);
});

// ---- the workflow and the files it needs (text only) ----
const root = path.join(__dirname, "..");
const workflow = path.join(root, ".github", "workflows", "compare-quantize.yml");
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
  if (/pip |apt-get|brew |npm |npx |curl |wget |docker |cargo install/.test(code)) bad.push("something is installed or downloaded outside tools/ci-quantize.js");
  if (/llama-server|llama-bench|llama-connect|llama-cli|llama-imatrix/.test(code)) bad.push("another binary of the package is named");
  if (/run:.*\$\{\{/.test(code) || /\n {10}.*\$\{\{ *inputs\./.test(code.split("\n").filter((l) => !/^ {10}[A-Z0-9_]+: \$\{\{ inputs\.[a-z0-9_]+ \}\}$/.test(l)).join("\n"))) bad.push("an input goes into a command instead of an environment variable");
  for (const s of code.split("\n      - ").slice(1)) if (/cargo (build|test)|ci-quantize\.js (run|answer)/.test(s) && !/timeout-minutes: \d+/.test(s)) bad.push("a long step without a time limit: " + s.split("\n")[0]);
  if (!/\n    timeout-minutes: \d+\n/.test(code)) bad.push("no time limit on the job");
  if (!/ci-quantize\.js run --bin target\/debug\/buriti --dir "\$RUNNER_TEMP\//.test(code)) bad.push("the downloads do not go outside the checkout");
  if (!/BURITI_CI_REQUIRED: "build,quant_run,quant_summary"/.test(code)) bad.push("the comparison is not required");
  if (!/ci-llama\.js check-manifest/.test(code)) bad.push("the manifest of the package is not checked first");
  return bad;
};

test("compare-quantize.yml: manual, read-only, no secret, no cache, pinned actions, time limits, only llama-quantize, inputs through the environment", () => {
  if (!fs.existsSync(workflow)) return; // a checkout without workflows
  const t = fs.readFileSync(workflow, "utf8");
  assert.deepStrictEqual(problems(t), []);
  for (const [a, b] of [["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], ["quant_summary\"", "quant_other\""], ["actions/checkout@", "someone/checkout@"], ['--types "$TYPES" --chunks', "--types ${{ inputs.types }} --chunks"], ["ci-llama.js check-manifest", "ci-llama.js prepare"], ["timeout-minutes: 200", "x: 1"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(problems(t.split(a).join(b)).length > 0, "accepted without: " + a);
  }
  for (const f of t.match(/tools\/[A-Za-z0-9._/-]+\.(?:json|js|txt)\b/g) || []) assert.ok(fs.existsSync(path.join(root, f)), f + " exists");
  // the default of the input is the default of the tool, and the workflow names no runner image itself (the tool does)
  const def = /\n      types:\n        description: "[^"\n]*"\n        type: string\n        default: "([A-Z0-9_,]+)"\n/.exec(t.replace(/\r\n/g, "\n"));
  assert.ok(def, "the types input");
  assert.deepStrictEqual(C.planTypes(def[1]), C.DEFAULT_TYPES);
});

test("the source model of the comparison has a size and a SHA-256 in the repository, and the package manifest covers the three systems", () => {
  const models = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  const f = models[C.MODEL.id].files[C.MODEL.label];
  assert.match(f.sha256, /^[0-9a-f]{64}$/);
  assert.ok(Number.isInteger(f.bytes) && f.bytes > 1e9 && f.bytes < 2e9 && /^https:\/\/huggingface\.co\//.test(f.url));
  const L = require("./ci-llama.js");
  const man = L.parseManifest(fs.readFileSync(path.join(__dirname, "llama-cpp-ci-manifest.txt"), "utf8"));
  for (const [p, a] of [["linux", "x64"], ["linux", "arm64"], ["darwin", "arm64"]]) assert.ok(man.files[L.assetName(man.tag, p, a)], p + "/" + a);
});

test("trailing dimensions of one are not a shape difference (llama-quantize writes four dimensions), a real one is", () => {
  assert.deepStrictEqual(C.trimDims([1024, 1, 1, 1]), [1024]);
  assert.deepStrictEqual(C.trimDims([1024, 151936, 1, 1]), [1024, 151936]);
  assert.deepStrictEqual(C.trimDims([1, 1]), [1]);
  assert.deepStrictEqual(C.trimDims([1, 4]), [1, 4]);
  assert.notDeepStrictEqual(C.trimDims([1024, 2]), C.trimDims([1024, 2, 3]));
});

// ---------- 2027-01-02: where the difference is, and notices that lose no line
test("a differing file says whether type, shape and size are equal and only block bytes differ, with the share of differing blocks per tensor type", () => {
  const ref = gguf({ kv: KV, tensors: base() });
  const t = base(); t[0].data = Buffer.from(t[0].data); t[0].data[60] ^= 1; // one of the two IQ1_S blocks
  const c = C.compareTensors(side(gguf({ kv: KV, tensors: t })), side(ref));
  assert.deepStrictEqual(c.by_type, { IQ1_S: { tensors: 1, tensors_different: 1, blocks: 2, blocks_different: 1, header_differs: 0 }, Q4_K: { tensors: 1, tensors_different: 0, blocks: 1, blocks_different: 0, header_differs: 0 }, F32: { tensors: 1, tensors_different: 0, blocks: 5, blocks_different: 0, header_differs: 0 } });
  assert.strictEqual(c.header_differs, 0);
  assert.strictEqual(C.diffShareLine(c), "type, shape and size are equal in all 1 differing tensors: only block bytes differ; share of differing blocks by reference tensor type: IQ1_S 50.00% of its blocks (1 of 2, in 1 of 1 tensors)");
  // another type with the same bytes is NOT "only block bytes"
  const u = base(); u[1].type = 13; u[1].data = fill(176, 2); u[0].data = Buffer.from(u[0].data); u[0].data[0] ^= 1;
  const d = C.compareTensors(side(gguf({ kv: KV, tensors: u })), side(ref));
  assert.strictEqual(d.header_differs, 1);
  assert.match(C.diffShareLine(d), /^1 of the 2 differing tensors differ in type, shape or size \(not only in block bytes\); share of differing blocks by reference tensor type: IQ1_S 50\.00% of its blocks \(1 of 2, in 1 of 1 tensors\); Q4_K no block compared \(1 tensor\(s\) differ in type, shape or size\)$/);
  // identical files, and a result written before the counts existed: no line
  assert.strictEqual(C.diffShareLine(C.compareTensors(side(ref), side(ref))), null);
  assert.strictEqual(C.diffShareLine(diff), null);
  // the report: one DIFFWHERE line under the DIFF line of that file, and the verdict is the same as before
  const R = { platform: "linux", arch: "x64", types: [{ type: "IQ1_M", reference: { ok: true }, ours: { default: { ok: true, cmp: c }, stable: { ok: true, cmp: C.compareTensors(side(ref), side(ref)) } }, qsort: null }] };
  const L = C.render(R);
  const i = L.findIndex((l) => /^DIFF {2}IQ1_M: 2 of 3 tensors byte-identical/.test(l));
  assert.ok(i > 0 && /^DIFFWHERE IQ1_M: type, shape and size are equal in all 1 differing tensors: only block bytes differ; share/.test(L[i + 1]), L.join("\n"));
  assert.strictEqual(L.filter((l) => /^DIFFWHERE/.test(l)).length, 1, "an identical file has no such line");
  assert.strictEqual(C.allDefaultSame(R), false);
});
test("the notices: whole lines only, none above the limit, no line of any type lost, the lines of a type kept together (the IQ1_M lines and the default line of IQ1_S were cut off)", () => {
  const long = (tag, type, mode) => `${tag} ${type}${mode ? " [BURITI_IQ1_QSORT=" + mode + "]" : ""}: 180 of 310 tensors byte-identical; first differing: ` + Array.from({ length: 4 }, (_, k) => `blk.${k}.ffn_up.weight [${type}: 2 of 12288 blocks differ, the first at byte 4410]`).join("; ") + "; and 126 more (reference tensor types: " + type + " 196, Q4_K 114)";
  const lines = ["system linux/x64; llama.cpp b13683"];
  for (const ty of ["IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"]) { lines.push(long("DIFF ", ty)); lines.push(`DIFFWHERE ${ty}: type, shape and size are equal in all 130 differing tensors: only block bytes differ; share of differing blocks by reference tensor type: ${ty} 0.31% of its blocks (420 of 135000, in 130 of 196 tensors)`); }
  for (const ty of ["IQ1_M", "IQ1_S"]) { for (const m of ["", "stable", "msvc"]) lines.push(long("DIFF ", ty, m)); lines.push(`QSORT ${ty}: NEITHER order equals this system's llama-quantize`); }
  lines.push("VERDICT: at least one default output differs");
  const parts = C.splitNotices(lines);
  assert.ok(parts.length >= 2, "this report does not fit one notice: " + parts.length);
  const esc = (s) => s.replace(/%/g, "%25").replace(/\n/g, "%0A");
  for (const p of parts) assert.ok(esc(p).length <= C.NOTICE_MAX, "a notice above the limit would be cut: " + esc(p).length);
  assert.deepStrictEqual(parts.join("\n").split("\n"), lines, "every line, whole, in the order of the report");
  // the old way: one notice, cut at the limit: the last types are gone
  const old = esc(lines.join("\n")).slice(0, C.NOTICE_MAX);
  assert.ok(!old.includes("DIFF  IQ1_S:") && !old.includes("QSORT IQ1_M"), "the fixture reproduces the loss");
  // the three runs and the QSORT line of one type are in the same notice
  for (const ty of ["IQ1_M", "IQ1_S"]) assert.strictEqual(parts.filter((p) => p.split("\n").some((l) => new RegExp("^[A-Z]+\\s+" + ty + "\\b").test(l))).length, 1, ty);
  // a short report stays one notice; a single line above the limit is cut and says so
  assert.deepStrictEqual(C.splitNotices(["a", "b"]), ["a\nb"]);
  const huge = C.splitNotices(["x".repeat(9000), "tail"]);
  assert.ok(huge.length === 2 && /\[line cut: the full line is in the job log\]$/.test(huge[0]) && huge[0].length <= C.NOTICE_MAX && huge[1] === "tail");
});
test("summary: the notices of a long report are numbered 'report N of M' and hold every DIFF line; the exit code is what it was", () => {
  const { spawnSync } = require("child_process");
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "qsum-"));
  const many = { ...diff, different: Array.from({ length: 4 }, (_, k) => ({ name: `blk.${k}.a_rather_long_tensor_name_to_fill_the_line.weight`, type: "IQ1_S", why: "2 of 12288 blocks differ, the first at byte 4410" })) };
  const types = C.DEFAULT_TYPES.map((type) => ({ type, reference: { ok: true }, ours: { default: { ok: true, cmp: many } }, qsort: null }));
  fs.writeFileSync(path.join(d, "results.json"), JSON.stringify({ platform: "linux", arch: "x64", llama_tag: "b13683", types }));
  const r = spawnSync(process.execPath, [path.join(__dirname, "ci-quantize.js"), "summary", "--dir", d], { encoding: "utf8" });
  assert.strictEqual(r.status, 1, "a default output differs: the job fails, as before");
  const n = r.stdout.split(/\r?\n/).filter((l) => l.startsWith("::error title=quantize comparison"));
  assert.ok(n.length >= 2 && n.every((l, i) => l.startsWith(`::error title=quantize comparison, report ${i + 1} of ${n.length}::`)), n.map((l) => l.slice(0, 60)).join(" | "));
  assert.ok(n.every((l) => l.length <= C.NOTICE_MAX + 80));
  assert.ok(n[0].includes("::VERDICT: at least one default output differs"), "the verdict is the first line of the first notice");
  for (const ty of C.DEFAULT_TYPES) assert.ok(n.some((l) => l.includes(`DIFF  ${ty}: 276 of 310`)), ty + " is in a notice");
  // all identical: exit 0, one notice of each kind
  fs.writeFileSync(path.join(d, "results.json"), JSON.stringify({ platform: "linux", arch: "x64", types: [{ type: "IQ3_M", reference: { ok: true }, ours: { default: { ok: true, cmp: same } }, qsort: null }] }));
  const g = spawnSync(process.execPath, [path.join(__dirname, "ci-quantize.js"), "summary", "--dir", d], { encoding: "utf8" });
  assert.strictEqual(g.status, 0);
  assert.ok(/^::notice title=quantize comparison::VERDICT: every default output/m.test(g.stdout) && /^::notice title=quantize identical types::SAME {2}IQ3_M/m.test(g.stdout));
});
