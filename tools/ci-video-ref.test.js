// Tests of the pure parts of tools/ci-video-ref.js (the manifest rules, the lock, the inputs, the arithmetic of the comparisons) and
// static checks of compare-video-ref.yml, of tools/ci-video-ref.py and of the Rust tests the workflow starts. Nothing is downloaded,
// built or started.
// Run: node --test tools/ci-video-ref.test.js
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs"), path = require("path");
const R = require("./ci-video-ref.js");

const root = path.join(__dirname, "..");
const manifest = () => JSON.parse(fs.readFileSync(R.MANIFEST, "utf8"));
const engine = () => JSON.parse(fs.readFileSync(R.ENGINE_MANIFEST, "utf8"));
const readLf = (rel) => { const p = path.join(root, rel); return fs.existsSync(p) ? fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n") : null; };
const clone = (o) => JSON.parse(JSON.stringify(o));
const H = (c) => c.repeat(64);

// ---- the manifest ----

test("the manifest in the repository is well formed; every model file is pinned to a commit with size and SHA-256", () => {
  const m = manifest();
  assert.deepStrictEqual(R.manifestProblems(m), []);
  for (const g of ["text_ref", "text_q8", "dit_ref"]) {
    assert.deepStrictEqual(R.pending(m, g), [], g + " has no FILL-IN");
    for (const f of m.groups[g].files) assert.match(f.url, /^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/[0-9a-f]{40}\//, f.name);
  }
  const sum = (g) => m.groups[g].files.reduce((n, f) => n + f.size, 0);
  assert.strictEqual(sum("text_ref"), 11361851208, "the text encoder in bfloat16");
  assert.strictEqual(sum("dit_ref"), 19999234384, "the transformer in float32");
  assert.ok(sum("dit_ref") > 15.6 * 2 ** 30, "the transformer does not fit in the memory of the runner whole: the script loads one block at a time");
  // the engine's Q8_0 comes from the same repository and commit as the Q4_K_M of the catalog
  const q4 = engine().files.find((f) => f.name === "text_encoder.gguf").url;
  assert.strictEqual(m.groups.text_q8.files[0].url, q4.replace("Q4_K_M", "Q8_0"));
  for (const f of m.groups.dit_src.files) assert.match(f.url, /^https:\/\/raw\.githubusercontent\.com\/Wan-Video\/Wan2\.2\/[0-9a-f]{40}\/wan\/modules\//);
  assert.strictEqual(new Set(m.groups.dit_src.files.map((f) => f.url.split("/")[5])).size, 1, "one commit for the source files");
});

test("a manifest that is not locked says exactly what is missing; a locked one has a wheel for every pinned library", () => {
  const m = manifest();
  const wait = [...R.GROUPS, "wheels"].flatMap((g) => R.pending(m, g));
  if (m.python.wheels.length === 0) {
    assert.strictEqual(m.python.version, R.FILL);
    assert.ok(wait.some((w) => w.includes("python.wheels is empty")) && wait.some((w) => w.includes("apply-lock")));
    assert.strictEqual(R.pending(m, "dit_src").length, 2, "the two source hashes come from the lock run");
  } else {
    assert.deepStrictEqual(wait, []);
    assert.doesNotThrow(() => R.applyLock(m, { python: m.python.version, wheels: m.python.wheels, sources: m.groups.dit_src.files.map((f) => ({ name: f.name, sha256: f.sha256 })) }));
  }
  assert.deepStrictEqual(R.pending(m, "nope"), ["no such group: nope"]);
});

test("teeth: an address that is not https, not pinned, on another host, a placeholder hash, a missing blob id are all refused", () => {
  const bad = (edit) => { const m = manifest(); edit(m); return R.manifestProblems(m).length > 0; };
  assert.ok(!bad(() => {}));
  const f = (m) => m.groups.text_ref.files[0];
  assert.ok(bad((m) => { f(m).url = f(m).url.replace("https:", "http:"); }));
  assert.ok(bad((m) => { f(m).url = f(m).url.replace(/resolve\/[0-9a-f]{40}/, "resolve/main"); }));
  assert.ok(bad((m) => { f(m).url = f(m).url.replace("huggingface.co", "example.org"); }));
  assert.ok(bad((m) => { f(m).url += "?download=true"; }));
  assert.ok(bad((m) => { f(m).sha256 = "TODO"; }));
  assert.ok(bad((m) => { f(m).sha256 = H("A"); }), "upper case is not the form of the hashes");
  assert.ok(bad((m) => { f(m).size = 0; }));
  assert.ok(bad((m) => { f(m).name = "../x"; }));
  assert.ok(bad((m) => { m.groups.text_ref.folder = "../text"; }));
  assert.ok(bad((m) => { delete m.groups.dit_src.files[0].git_blob_sha1; }));
  assert.ok(bad((m) => { m.groups.dit_src.files[0].url = m.groups.dit_src.files[0].url.replace("Wan-Video", "someone"); }));
  assert.ok(bad((m) => { delete m.groups.text_q8; }));
  assert.ok(bad((m) => { m.python.top[0] = "torch>=2"; }));
  assert.ok(bad((m) => { m.python.extra_index = "https://example.org/simple"; }));
  assert.ok(bad((m) => { m.python.wheels.push({ name: "x-1-py3-none-any.whl", url: "https://example.org/x-1-py3-none-any.whl", size: 1, sha256: H("a") }); }));
  assert.ok(bad((m) => { m.python.wheels.push({ name: "y-1-py3-none-any.whl", url: "https://files.pythonhosted.org/packages/aa/x-1-py3-none-any.whl", size: 1, sha256: H("a") }); }), "the name must be the one of the address");
});

test("urlOk: only plain https on the hosts of the kind", () => {
  assert.ok(R.urlOk("https://files.pythonhosted.org/packages/aa/bb/cc/x-1-py3-none-any.whl", "wheel"));
  assert.ok(R.urlOk("https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp312-cp312-linux_x86_64.whl", "wheel"));
  assert.ok(!R.urlOk("https://files.pythonhosted.org/packages/aa/x-1.tar.gz", "wheel"), "a source archive would run its own build script");
  assert.ok(!R.urlOk(["https://user", "files.pythonhosted.org/packages/aa/x-1-py3-none-any.whl"].join("@"), "wheel"), "no user name in an address");
  assert.ok(!R.urlOk("https://files.pythonhosted.org:8443/packages/aa/x-1-py3-none-any.whl", "wheel"));
  assert.ok(!R.urlOk("https://files.pythonhosted.org/packages/aa/x-1-py3-none-any.whl", "model"));
  assert.ok(!R.urlOk("not an address", "wheel"));
  assert.strictEqual(R.wheelName("https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp312-cp312-linux_x86_64.whl"), "torch-2.16.0+cpu-cp312-cp312-linux_x86_64.whl");
});

test("the engine's files come from the manifest of validate-video", () => {
  const e = engine();
  assert.deepStrictEqual(R.engineFiles(e, "engine_text").map((f) => f.name), ["text_encoder.gguf"]);
  assert.deepStrictEqual(R.engineFiles(e, "engine_dit").map((f) => f.name), ["dit.gguf"]);
  assert.strictEqual(R.engineFiles(e, "text_ref"), null);
  const broken = clone(e);
  broken.files[0].sha256 = "x";
  assert.throws(() => R.engineFiles(broken, "engine_dit"), /cannot be used/);
});

test("git blob id: the known ids of an empty file and of one line", () => {
  assert.strictEqual(R.gitBlobSha1(Buffer.alloc(0)), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
  assert.strictEqual(R.gitBlobSha1(Buffer.from("hello\n")), "ce013625030ba8dba906f756967f9e9ca394464a");
});

// ---- the lock ----

const REPORT = {
  install: [
    { metadata: { name: "torch", version: "2.16.0+cpu" }, download_info: { url: "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp312-cp312-linux_x86_64.whl", archive_info: { hashes: { sha256: H("1") } } } },
    { metadata: { name: "numpy" }, download_info: { url: "https://files.pythonhosted.org/packages/aa/bb/cc/numpy-2.6.0-cp312-cp312-manylinux_2_28_x86_64.whl", archive_info: { hash: "sha256=" + H("2") } } },
  ],
};

test("the pip report: wheels of the allowed hosts with their hashes; anything else is an error", () => {
  const w = R.wheelsOfReport(JSON.stringify(REPORT));
  assert.deepStrictEqual(w.map((x) => [x.name, x.sha256]), [["numpy-2.6.0-cp312-cp312-manylinux_2_28_x86_64.whl", H("2")], ["torch-2.16.0+cpu-cp312-cp312-linux_x86_64.whl", H("1")]]);
  const sdist = clone(REPORT);
  sdist.install[1].download_info.url = "https://files.pythonhosted.org/packages/aa/numpy-2.6.0.tar.gz";
  assert.throws(() => R.wheelsOfReport(sdist), /not a wheel of an allowed host/);
  const other = clone(REPORT);
  other.install[0].download_info.url = "https://example.org/torch-2.16.0-cp312-cp312-linux_x86_64.whl";
  assert.throws(() => R.wheelsOfReport(other), /not a wheel of an allowed host/);
  const nohash = clone(REPORT);
  delete nohash.install[0].download_info.archive_info;
  assert.throws(() => R.wheelsOfReport(nohash), /no SHA-256/);
  assert.throws(() => R.wheelsOfReport({ install: [] }), /nothing to install/);
});

test("the lock lines survive a notice of GitHub and come back as the same lock; apply-lock writes it or refuses", () => {
  const wheels = R.wheelsOfReport(REPORT).map((w, i) => ({ ...w, size: 1000 + i }));
  const more = ["transformers-5.27.1-py3-none-any.whl", "diffusers-0.44.0-py3-none-any.whl", "safetensors-0.8.0-cp38-abi3-manylinux_2_17_x86_64.whl"].map((n, i) => ({ name: n, url: "https://files.pythonhosted.org/packages/aa/bb/" + n, size: 50 + i, sha256: H("3") }));
  const lock = { python: "3.12", wheels: wheels.concat(more), sources: [{ name: "model.py", sha256: H("a") }, { name: "attention.py", sha256: H("b") }] };
  const lines = R.lockLines(lock);
  assert.ok(lines.every((l) => !l.includes("%")), "no % in what is printed");
  // as the notice prints it (line ends as %0A) and as a log prints it
  for (const text of [lines.join("%0A"), lines.map((l) => "2027-01-01T00:00:00Z " + l).join("\n")]) {
    const back = R.parseLock(text);
    assert.strictEqual(back.python, "3.12");
    assert.deepStrictEqual(back.wheels, lock.wheels);
    assert.deepStrictEqual(back.sources, lock.sources);
  }
  const base = manifest();
  base.python.version = R.FILL;
  base.python.wheels = [];
  for (const f of base.groups.dit_src.files) f.sha256 = R.FILL;
  const out = R.applyLock(base, R.parseLock(lines.join("\n")));
  assert.deepStrictEqual([...R.GROUPS, "wheels"].flatMap((g) => R.pending(out, g)), [], "nothing is left to fill in");
  assert.strictEqual(out.python.wheels.length, 5);
  assert.strictEqual(out.groups.dit_src.files[0].sha256, H("a"));
  assert.strictEqual(base.python.wheels.length, 0, "the input is not changed");
  // teeth: a lock without a wheel of a pinned library, without a source hash, without the Python line
  assert.throws(() => R.applyLock(base, { ...lock, wheels: lock.wheels.filter((w) => !w.name.startsWith("torch-")) }), /no wheel of torch==/);
  assert.throws(() => R.applyLock(base, { ...lock, sources: lock.sources.slice(1) }), /source model\.py/);
  assert.throws(() => R.applyLock(base, R.parseLock(lines.slice(1).join("\n"))), /python 3\.x/);
  assert.throws(() => R.parseLock("python 3.12\npython 3.13"), /more than one Python/);
  assert.throws(() => R.lockLines({ python: "3.12", wheels: [{ ...wheels[0], url: wheels[0].url + "~" }], sources: [] }));
  // long lists are cut at line ends into pieces one notice can hold
  const many = Array.from({ length: 60 }, (_, i) => "wheel " + H("f") + " 1 https://files.pythonhosted.org/packages/aa/p" + i + "-1-py3-none-any.whl");
  const parts = R.chunks(many);
  assert.ok(parts.length > 1 && parts.every((p) => p.join("\n").length <= 3000));
  assert.deepStrictEqual(parts.flat(), many);
});

// ---- the texts and the jobs ----

test("the prompts are the ones of the Rust dump test and the negative prompt is the one of the catalog", () => {
  const t = readLf("src/native/encoder/umt5_tests.rs"), c = readLf("src/videogen/catalog.rs");
  if (t === null || c === null) return; // a checkout without the source
  for (const p of R.PROMPTS) assert.ok(t.includes(JSON.stringify(p).replace("\\u00f4", "\u00f4")) || t.includes(`"${p}"`), p);
  const neg = R.negativePrompt(c);
  assert.ok(neg && neg.length > 50 && /[\u4e00-\u9fff]/.test(neg), "the negative prompt of Wan is Chinese text");
  assert.deepStrictEqual(R.texts(c), R.PROMPTS.concat(neg));
  assert.strictEqual(R.negativePrompt("nothing here"), null);
  assert.throws(() => R.texts("nothing here"), /WAN_DEFAULT_NEGATIVE/);
});

const row = (text, ids, dim, fill) => ({ text, ids, len: ids.length, dim, hidden: Array.from({ length: ids.length * dim }, (_, i) => fill(i)) });

test("the dump of the engine is checked, and the jobs of the reference are built from its token ids", () => {
  const dump = { repack: false, rows: [row("a", [5, 6, 7, 8, 1], 2, (i) => i), row("b", [9, 1], 2, (i) => -i)] };
  const d = R.readDump(JSON.stringify(dump), ["a", "b"]);
  assert.ok(d.rows[0].hidden instanceof Float32Array && d.rows[0].hidden.length === 10);
  assert.throws(() => R.readDump(dump, ["a", "c"]), /not of the texts/);
  const short = clone(dump);
  short.rows[1].hidden.pop();
  assert.throws(() => R.readDump(short), /wrong shape/);
  assert.throws(() => R.readDump({ rows: [] }), /no rows/);
  const two = R.refJobs(d.rows, false);
  assert.deepStrictEqual(two, { dim: 2, jobs: [{ name: "two-0", ids: [5, 6, 7, 8, 1], one_way: false }, { name: "two-1", ids: [9, 1], one_way: false }] });
  const both = R.refJobs(d.rows, true);
  assert.deepStrictEqual(both.jobs.map((j) => j.name), ["two-0", "two-1", "one-0", "one-1", "one-0-prefix"]);
  assert.strictEqual(both.jobs[0].name, "two-0", "the first job is the one the library's own forward is checked on");
  assert.deepStrictEqual(both.jobs[4], { name: "one-0-prefix", ids: [5, 6, 7], one_way: true });
  // padding ids beyond `len` are not handed over
  const padded = clone(dump);
  padded.rows[1].ids = [9, 1, 0, 0];
  assert.deepStrictEqual(R.refJobs(R.readDump(padded).rows, false).jobs[1].ids, [9, 1]);
});

// ---- the files and the arithmetic ----

test("f32 files are little-endian: the same bytes as the Rust test a76_reference_files_are_little_endian_f32_of_the_stated_length", () => {
  const bytes = [0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0x20, 0x3e];
  assert.deepStrictEqual([...R.f32ToBytes(Float32Array.from([1, -2, 0.15625]))], bytes);
  assert.deepStrictEqual([...R.bytesToF32(Buffer.from(bytes), 3)], [1, -2, 0.15625]);
  assert.throws(() => R.bytesToF32(Buffer.from(bytes), 2), /3 values, 2 expected/);
  assert.throws(() => R.bytesToF32(Buffer.alloc(7)), /not whole/);
  const rust = readLf("src/videogen/real_tests.rs");
  if (rust !== null) assert.ok(rust.includes("vec![0u8, 0, 0x80, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0x20, 0x3e]") && rust.includes("&[1.0, -2.0, 0.15625]"), "the Rust test holds the same bytes");
});

test("the fixed noise: the same seed gives the same values, about standard normal", () => {
  const a = R.noise(20001, 42), b = R.noise(20001, 42), c = R.noise(20001, 43);
  assert.deepStrictEqual(a, b);
  assert.notDeepStrictEqual(a.slice(0, 8), c.slice(0, 8));
  const mean = a.reduce((x, y) => x + y, 0) / a.length, sd = Math.sqrt(a.reduce((x, y) => x + (y - mean) ** 2, 0) / a.length);
  assert.ok(Math.abs(mean) < 0.03 && Math.abs(sd - 1) < 0.03, `mean ${mean}, spread ${sd}`);
  assert.ok(a.every(Number.isFinite));
  assert.strictEqual(R.noise(7, 1).length, 7, "an odd count works");
});

test("cosine and relative error: equal, opposite, scaled, and one wrong row or channel is found", () => {
  const a = Float32Array.from([1, 2, 3, 4, 5, 6]);
  assert.ok(Math.abs(R.pair(a, a).cosine - 1) < 1e-12 && R.pair(a, a).rel === 0);
  assert.ok(Math.abs(R.pair(a, a.map((x) => -x)).cosine + 1) < 1e-12);
  const half = R.pair(a.map((x) => x / 2), a);
  assert.ok(Math.abs(half.cosine - 1) < 1e-12 && Math.abs(half.rel - 0.5) < 1e-6, "a wrong scale keeps the cosine and shows in the relative error");
  assert.ok(Number.isNaN(R.pair(new Float32Array(4), a.slice(0, 4)).cosine), "a side of zeros has no cosine");
  // rows: the second of three rows is reversed
  const b = Float32Array.from([1, 2, 4, 3, 5, 6]);
  const rows = R.compareRows(b, a, 3, 2);
  assert.strictEqual(rows.min_at, 1);
  assert.ok(rows.cosines[0] > 0.999999 && rows.cosines[2] > 0.999999 && rows.min < 0.97);
  assert.ok(Math.abs(rows.mean - (2 + rows.min) / 3) < 1e-9);
  assert.throws(() => R.compareRows(a, a, 4, 2), /expected/);
  // a latent [C=2][F=2][H=1][W=2]: channel 1 wrong in frame 1 only
  const ref = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  const ours = Float32Array.from([1, 2, 3, 4, 5, 6, -7, -8]);
  const lat = R.compareLatent(ours, ref, [2, 2, 1, 2]);
  assert.ok(lat.channels[0].cosine > 0.999999 && lat.channels[1].cosine < 0.5);
  assert.ok(lat.frames[0].cosine > 0.999999 && lat.frames[1].cosine < 0.5, "frame 1 gathers the values 3, 4, 7, 8");
  assert.throws(() => R.compareLatent(ours, ref, [2, 2, 2, 2]), /expected/);
});

test("the readings: a text passes on its mean cosine, a forward on its whole cosine; the lines name the lowest token and the weak channels", () => {
  const dim = 4, n = 30;
  const ref = Float32Array.from({ length: n * dim }, (_, i) => Math.sin(i * 1.7) + 0.1);
  const good = R.compareRows(ref.map((x, i) => x + 0.01 * Math.cos(i)), ref, n, dim);
  assert.ok(R.textOk(good));
  const wrong = R.compareRows(ref.map((x, i) => Math.cos(i * 3.1)), ref, n, dim);
  assert.ok(!R.textOk(wrong), "unrelated vectors are red");
  const nan = R.compareRows(new Float32Array(n * dim), ref, n, dim);
  assert.ok(!R.textOk(nan), "a side of zeros is red, not green by accident");
  const ids = Array.from({ length: n }, (_, i) => 100 + i);
  const lines = R.renderRows("prompt 1", "x".repeat(80), ids, good);
  assert.match(lines[0], /^prompt 1 "x{57}\.\.\.": 30 tokens; cosine per token mean [01]\.\d{4}, lowest [01]\.\d{4} at token \d+ \(id 1\d\d\)/);
  assert.match(lines[1], /tokens under 0\.99: \d+; under 0\.9: 0; under 0\.5: 0/);
  assert.match(R.renderRows("p", "short", ids, R.compareRows(ref.slice(0, 8), ref.slice(0, 8), 2, dim))[1], /^ {2}per token: 1\.000 1\.000$/);
  const dims = [2, 1, 2, 2];
  const lr = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  assert.ok(R.latentOk(R.compareLatent(lr, lr, dims)));
  const bad = R.compareLatent(Float32Array.from([1, 2, 3, 4, -5, 6, -7, 8]), lr, dims);
  assert.ok(!R.latentOk(bad));
  const out = R.renderLatent(1000, bad);
  assert.match(out[0], /^timestep 1000: cosine -?0\.\d{4}, relative error \d+\.\d{3}/);
  assert.match(out[1], /channels under 0\.9: 1 \(-?0\.\d{3}\)$/);
  assert.match(R.renderLatent(500, R.compareLatent(lr, lr, dims))[1], /channels under 0\.9: none$/);
});

// ---- the inputs ----

const BOXES = { text: "true", text_q8: "false", one_way: "true", transformer: "true", lock: "false" };

test("the inputs: the defaults are accepted, wrong values are refused and shown, nothing is repaired", () => {
  const ok = R.checkInputs({ ...R.DEFAULTS, ...BOXES });
  assert.ok(ok.ok, ok.problems.join("; "));
  assert.deepStrictEqual(ok.value, { size: "480x256", width: 480, height: 256, frames: 9, timesteps: [1000, 500], text: true, text_q8: false, one_way: true, transformer: true, lock: false });
  const bad = (o) => !R.checkInputs({ ...R.DEFAULTS, ...BOXES, ...o }).ok;
  for (const t of ["", "0", "1001", "1000,", "1,2,3,4,5", "1000 ,500", "500.5", "1000;500", "1000\u200b"]) assert.ok(bad({ timesteps: t }), JSON.stringify(t));
  assert.ok(!bad({ timesteps: "1" }) && !bad({ timesteps: "999,750,500,250" }));
  assert.ok(bad({ size: "481x256" }) && bad({ frames: "10" }) && bad({ text: "yes" }) && bad({ lock: undefined }));
  assert.ok(bad({ text: "false", transformer: "false" }), "nothing ticked is refused");
  assert.ok(!bad({ text: "false", transformer: "false", lock: "true" }));
  assert.match(R.checkInputs({ ...R.DEFAULTS, ...BOXES, timesteps: "1000\u200b" }).problems[0], /\\u\{200b\}/);
});

test("the latent shape is the one of the engine, and the phases that must be green follow the boxes", () => {
  assert.deepStrictEqual(R.latentDims(480, 256, 9), [48, 3, 16, 30]);
  assert.deepStrictEqual(R.latentDims(160, 96, 1), [48, 1, 6, 10]);
  const pipe = readLf("src/videogen/pipeline.rs");
  if (pipe !== null) assert.ok(pipe.includes("PipeSpec { z: 48, vae_stride: 16, token_stride: 32, frames_per_latent: 4 }"), "the numbers of PipeSpec::WAN22_5B");
  const v = (o) => R.checkInputs({ ...R.DEFAULTS, ...BOXES, ...o }).value;
  assert.deepStrictEqual(R.requiredPhases(v({ lock: "true" })), ["lock"]);
  assert.deepStrictEqual(R.requiredPhases(v({})), ["fetch_engine", "build_tests", "ours_text", "python", "fetch_text_ref", "ref_text", "cmp_text", "ours_dit", "fetch_dit_ref", "ref_dit", "cmp_dit"]);
  assert.deepStrictEqual(R.requiredPhases(v({ transformer: "false" })), ["fetch_engine", "build_tests", "ours_text", "python", "fetch_text_ref", "ref_text", "cmp_text"]);
  assert.deepStrictEqual(R.requiredPhases(v({ text: "false", text_q8: "true", transformer: "false" })), ["fetch_engine", "build_tests", "ours_text", "python", "fetch_text_ref", "ref_text", "fetch_text_q8", "ours_text_q8", "cmp_text_q8"]);
  const gb = (o) => R.diskNeed(manifest(), engine(), v(o)) / 2 ** 30;
  assert.ok(gb({}) > 30 && gb({}) < 36, "about 33 GB with the default boxes: " + gb({}));
  assert.ok(gb({ transformer: "false" }) < gb({}) && gb({ text_q8: "true", transformer: "false" }) > gb({ transformer: "false" }));
});

// ---- static checks: the workflow, the Python script, the Rust tests ----

test("compare-video-ref.yml: manual only, read-only token, no secrets, no cache, no artifact, pinned actions, timeouts, every phase", () => {
  const y = readLf(".github/workflows/compare-video-ref.yml");
  assert.ok(y !== null);
  const body = y.split("\n").filter((l) => !l.trim().startsWith("#")).join("\n");
  assert.match(body, /\non:\n {2}workflow_dispatch:\n/);
  assert.ok(!/\n {2}(push|pull_request|schedule|workflow_run)\s*:/.test(body), "no other trigger");
  assert.match(body, /\npermissions:\n {2}contents: read\n\n/);
  assert.strictEqual((body.match(/permissions:/g) || []).length, 1);
  assert.ok(!/secrets\.|actions\/cache|upload-artifact|download-artifact|GITHUB_TOKEN|pull_request_target/.test(body));
  const uses = [...body.matchAll(/uses: (\S+)/g)].map((m) => m[1]);
  assert.ok(uses.length >= 2 && uses.every((u) => /^actions\/checkout@[0-9a-f]{40}$/.test(u)), "only the official checkout, pinned by commit");
  assert.strictEqual((body.match(/persist-credentials: false/g) || []).length, uses.length);
  assert.strictEqual((body.match(/github\.event\.repository\.private == false/g) || []).length, 2, "both jobs run only in the public repository");
  assert.ok((body.match(/timeout-minutes: \d+/g) || []).length >= 12);
  assert.ok(!/macos|windows/.test(body), "Linux only");
  // no input is written into a script: they all arrive through the environment
  for (const l of body.split("\n")) if (/^\s+(run:|node |if \[)/.test(l)) assert.ok(!l.includes("${{"), "an expression inside a script line: " + l.trim());
  const phases = [...body.matchAll(/ci-report\.js run ([a-z0-9_]+) --/g)].map((m) => m[1]);
  assert.strictEqual(new Set(phases).size, phases.length, "no phase twice");
  const every = new Set(["lock"]);
  for (const o of [{}, { text_q8: "true" }]) for (const p of R.requiredPhases(R.checkInputs({ ...R.DEFAULTS, ...BOXES, ...o }).value)) every.add(p);
  assert.deepStrictEqual(phases.slice().sort(), [...every].sort(), "the phases of the workflow are the phases the gate may ask for");
  assert.match(body, /BURITI_CI_REQUIRED: \$\{\{ needs\.plan\.outputs\.required \}\}/);
  // every step after the lock is skipped in a lock run
  const steps = body.split(/\n {6}- /).slice(1);
  for (const s of steps) if (/ci-report\.js run (?!lock )/.test(s)) assert.match(s, /if: \$\{\{ !cancelled\(\) && !inputs\.lock/, s.split("\n")[0]);
  assert.match(body, /node --test tools\/ci-video-ref\.test\.js/);
});

test("the Python script takes the arguments the driver passes and never reads a pickle", () => {
  const py = readLf("tools/ci-video-ref.py"), js = readLf("tools/ci-video-ref.js");
  assert.ok(py !== null);
  for (const a of ["--weights", "--jobs", "--out", "--src", "--latent", "--dims", "--text", "--text-dim", "--timesteps"]) {
    assert.ok(py.includes(`add_argument("${a}"`), "the script takes " + a);
    assert.ok(js.includes(`"${a}"`), "the driver passes " + a);
  }
  assert.ok(!/torch\.load|pickle|\.pth|weights_only|trust_remote_code|from_pretrained|hf_hub|requests|urllib|subprocess|os\.system/.test(py), "safetensors only, no network, no other program");
  assert.ok(py.includes("ref-%s.f32") && py.includes("ref-t%d.f32") && py.includes("ref-text.json") && py.includes("ref-dit.json"));
  assert.ok(py.includes('dtype="<f4"'), "little-endian f32 on both sides");
  // the numbers of the two models are the ones of the engine
  const dit = readLf("src/videogen/wan_dit.rs");
  assert.match(py, /in_dim=48, dim=3072, ffn_dim=14336, freq_dim=256, text_dim=4096,\s+out_dim=48, num_heads=24, num_layers=30/);
  if (dit !== null) for (const n of ["3072", "14336"]) assert.ok(dit.includes(n), "wan_dit.rs knows " + n);
  // python runs isolated (-I): nothing of the checkout or of the environment is imported
  assert.ok((js.match(/\["-I", SCRIPT,/g) || []).length === 2);
});

test("the Rust tests the workflow starts exist, are ignored, and read the variables the driver sets", () => {
  const video = readLf("src/videogen/real_tests.rs"), umt5t = readLf("src/native/encoder/umt5_tests.rs"), umt5 = readLf("src/native/encoder/umt5.rs");
  if (video === null || umt5t === null || umt5 === null) return; // a checkout without the source
  assert.strictEqual(R.TESTS.dit, "videogen::real_tests::a76_real_wan_forward_files");
  assert.strictEqual(R.TESTS.text, "native::encoder::umt5_tests::a75_real_umt5_dump");
  assert.match(video, /#\[test\]\n#\[ignore\]\nfn a76_real_wan_forward_files\(\) \{/);
  assert.match(umt5t, /#\[test\]\n#\[ignore\]\nfn a75_real_umt5_dump\(\) \{/);
  const js = readLf("tools/ci-video-ref.js");
  for (const k of ["BURITI_TEST_WAN_REF_LATENT", "BURITI_TEST_WAN_REF_TEXT", "BURITI_TEST_WAN_REF_T", "BURITI_TEST_WAN_REF_OUT", "BURITI_TEST_WAN_SIZE", "BURITI_TEST_WAN_FRAMES"]) assert.ok(video.includes(`"${k}"`) && js.includes(k), k);
  for (const k of ["BURITI_UMT5_FILE", "BURITI_UMT5_DUMP", "BURITI_UMT5_TEXTS", "BURITI_UMT5_REPACK"]) assert.ok(umt5t.includes(`"${k}"`) && js.includes(k), k);
  assert.ok(video.includes('format!("ours-t{i}.f32")') && js.includes("`ours-t${i}.f32`"), "the name of the output file on both sides");
  assert.ok(umt5t.includes('"text": t, "ids": ids, "len": len, "dim": ne, "hidden"'), "the fields of the dump the driver reads");
  // the one-way run is the measuring switch 9 of the engine's text encoder
  assert.ok(umt5.includes('"BURITI_PLANT_A23_UMT5"') && /planted\(9\)/.test(umt5) && js.includes('BURITI_PLANT_A23_UMT5: "9"'));
  assert.ok(video.includes('std::env::var("BURITI_PLANT_A76_VIDREF")'));
});
