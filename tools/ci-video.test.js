// Tests of the pure parts of tools/ci-video.js (the manifest rules, the inputs, the parsing of what the two tests print, the containers)
// and static checks of validate-video.yml and of the files it needs. Nothing is downloaded, built or started.
// Run: node --test tools/ci-video.test.js
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs"), path = require("path");
const V = require("./ci-video.js");

const root = path.join(__dirname, "..");
const manifest = () => JSON.parse(fs.readFileSync(V.MANIFEST, "utf8"));
const readLf = (rel) => { const p = path.join(root, rel); return fs.existsSync(p) ? fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n") : null; };

// ---- the manifest ----

test("the manifest in the repository can be used and holds the four files the engine opens, about 8.5 GB", () => {
  const m = manifest();
  assert.deepStrictEqual(V.manifestProblems(m), []);
  assert.deepStrictEqual(m.files.map((f) => f.name), V.NEEDED);
  const total = m.files.reduce((n, f) => n + f.size, 0);
  assert.strictEqual(total, 8502210585);
  assert.ok(total + 3 * 2 ** 30 < V.MIN_FREE, "the free space asked for leaves room for the build");
});

test("the manifest is the catalog: the same addresses, sizes and hashes as src/videogen/catalog.rs", () => {
  const src = readLf("src/videogen/catalog.rs");
  if (src === null) return; // a checkout without the source
  const cat = V.catalogFiles(src, V.MODEL);
  assert.ok(cat && cat.length === 5, "the entry has five files in the catalog");
  assert.deepStrictEqual(cat.filter((f) => !V.NEEDED.includes(f.name)).map((f) => f.name), ["LICENSE.txt"], "the only file not fetched is the licence text");
  const m = manifest();
  for (const f of m.files) {
    const c = cat.find((x) => x.name === f.name);
    assert.deepStrictEqual({ name: f.name, url: f.url, size: f.size, sha256: f.sha256 }, c, f.name);
  }
  assert.strictEqual(V.catalogFiles(src, "no-such-model"), null);
  // teeth: a catalog with another hash, another size or another revision is not the manifest
  const differs = (edit) => { const c2 = V.catalogFiles(edit(src), V.MODEL); return m.files.some((f) => JSON.stringify({ name: f.name, url: f.url, size: f.size, sha256: f.sha256 }) !== JSON.stringify(c2.find((x) => x.name === f.name))); };
  assert.ok(!differs((s) => s));
  assert.ok(differs((s) => s.replace("95b19697b7f98e65", "05b19697b7f98e65")));
  assert.ok(differs((s) => s.replace("size: 3_433_116_000", "size: 3_433_116_001")));
  assert.ok(differs((s) => s.replace("57437632ddd08bdcbd1508c866aa22e126ed51d2", "0".repeat(40))));
  assert.ok(differs((s) => s.replace('"/spiece.model"', '"/other.model"')));
});

test("the manifest rules have teeth", () => {
  const broken = (edit) => { const m = manifest(); edit(m); return V.manifestProblems(m); };
  assert.ok(broken((m) => { m.files[0].sha256 = "TO-BE-FILLED"; }).some((p) => /no SHA-256/.test(p)));
  assert.ok(broken((m) => { m.files[1].sha256 = m.files[1].sha256.toUpperCase(); }).length > 0);
  assert.ok(broken((m) => { delete m.files[2].size; }).some((p) => /no size/.test(p)));
  assert.ok(broken((m) => { m.files[0].url = m.files[0].url.replace("https:", "http:"); }).some((p) => /plain https/.test(p)));
  assert.ok(broken((m) => { m.files[0].url = m.files[0].url.replace("huggingface.co", "example.org"); }).some((p) => /plain https/.test(p)));
  assert.ok(broken((m) => { m.files[0].url = m.files[0].url.replace("https://", "https://user@"); }).some((p) => /plain https/.test(p)));
  assert.ok(broken((m) => { m.files[0].url = m.files[0].url.replace(/[0-9a-f]{40}/, "main"); }).some((p) => /pinned/.test(p)), "a branch is not a commit");
  assert.ok(broken((m) => { m.files[0].url += "/../x"; }).length > 0);
  assert.ok(broken((m) => { m.files[3].name = "../spiece.model"; }).length > 0);
  assert.ok(broken((m) => { m.files.pop(); }).some((p) => /not exactly/.test(p)));
  assert.ok(broken((m) => { m.files.push({ ...m.files[0], name: "extra.gguf" }); }).some((p) => /not exactly/.test(p)));
  assert.ok(broken((m) => { m.model = "another"; }).length > 0);
  assert.ok(V.manifestProblems(null).length > 0 && V.manifestProblems({}).length > 0);
});

// ---- the runners, the inputs, the budget ----

test("the matrix follows the boxes, has no Mac, and with none ticked it is Linux x86-64", () => {
  const os = (o) => V.matrix(o).include.map((x) => x.os);
  assert.deepStrictEqual(os({ x86: true, arm: true }), ["ubuntu-latest", "ubuntu-24.04-arm"]);
  assert.deepStrictEqual(os({ arm: true }), ["ubuntu-24.04-arm"]);
  assert.deepStrictEqual(os({}), ["ubuntu-latest"]);
  assert.ok(V.matrix({ x86: true, arm: true }).include.every((x) => /^linux-[a-z0-9]+$/.test(x.id) && !/mac/i.test(x.os)));
});

test("the default inputs are accepted and every wrong one is refused with the value shown", () => {
  const ok = (o) => V.checkInputs({ ...V.DEFAULTS, ...o });
  const d = ok({});
  assert.ok(d.ok, d.problems.join("; "));
  assert.deepStrictEqual(d.value, { size: "480x256", width: 480, height: 256, frames: 9, steps: 30, minutes: 300, guidance: "5", prompt: V.DEFAULTS.prompt });
  assert.ok(V.checkInputs({ ...V.SMALL, prompt: "x", minutes: "10" }).ok, "the tiny condition is a valid one");
  for (const size of ["832x480", "640x352", "64x64"]) assert.ok(ok({ size }).ok, size);
  for (const size of ["480x250", "480", "480X256", "0x256", "32x32", "864x480", "480x256 ", " 480x256", "480x256x3", "4800x256", "", undefined, "480x256\n"]) assert.ok(!ok({ size }).ok, "size " + JSON.stringify(size));
  for (const frames of ["1", "5", "81"]) assert.ok(ok({ frames }).ok, frames);
  for (const frames of ["0", "8", "10", "85", "9.0", "-3", "nine", "09", ""]) assert.ok(!ok({ frames }).ok, "frames " + frames);
  for (const steps of ["1", "50"]) assert.ok(ok({ steps }).ok);
  for (const steps of ["0", "51", "2.5", "", "1e1"]) assert.ok(!ok({ steps }).ok, "steps " + steps);
  for (const guidance of ["0", "1", "5.0", "7.25", "20"]) assert.ok(ok({ guidance }).ok, guidance);
  for (const guidance of ["21", "-1", "5.", ".5", "5,0", "1e1", "NaN", "", "5.125"]) assert.ok(!ok({ guidance }).ok, "guidance " + guidance);
  for (const minutes of ["10", "300"]) assert.ok(ok({ minutes }).ok);
  for (const minutes of ["9", "301", "abc", "", "60.5"]) assert.ok(!ok({ minutes }).ok, "minutes " + minutes);
  for (const prompt of ["a cat", "a calm lake, at dawn; 24 fps (wide shot)"]) assert.ok(ok({ prompt }).ok, prompt);
  for (const prompt of ["", " ", " a cat", "a cat ", 'a "cat"', "a cat's hat", "a\\cat", "a `cat`", "a\ncat", "a\tcat", "caf\u00e9", "a\u200bcat", "x".repeat(201)]) assert.ok(!ok({ prompt }).ok, "prompt " + JSON.stringify(prompt));
  // every problem is reported at once
  assert.strictEqual(V.checkInputs({}).problems.length, 6);
  assert.strictEqual(V.checkInputs({}).value, null);
});

test("a refused value is printed in a safe form: printable ASCII only, cut, with its length", () => {
  assert.strictEqual(V.show("480x256"), "[480x256] (7 characters)");
  assert.strictEqual(V.show("a\u200bb"), "[a\\u{200b}b] (3 characters)", "an invisible character is made visible");
  assert.strictEqual(V.show("a\nb\\c\x1b[31m"), "[a\\u{a}b\\u{5c}c\\u{1b}[31m] (10 characters)");
  assert.strictEqual(V.show(undefined), "(nothing)");
  const long = V.show("x".repeat(500));
  assert.ok(long.length < 120 && long.endsWith("... (500 characters)"));
  assert.ok(/^[\x20-\x7e]*$/.test(V.show("\u00e9\ud83d\ude00\r\n::error::x")));
  // the refusal itself carries the safe form
  const p = V.checkInputs({ ...V.DEFAULTS, size: "480x256\u200b" }).problems[0];
  assert.ok(p.includes("\\u{200b}") && /^[\x20-\x7e]*$/.test(p), p);
});

test("video tokens: 30 at the tiny condition, 360 at the default one", () => {
  assert.strictEqual(V.videoTokens(160, 96, 5), 30);
  assert.strictEqual(V.videoTokens(480, 256, 9), 360);
  assert.strictEqual(V.videoTokens(832, 480, 81), 26 * 15 * 21);
});

test("the disk: refused under 12 GB, and what is already in the folder counts", () => {
  const GB = 2 ** 30;
  assert.strictEqual(V.diskOk(14 * GB, 0).ok, true);
  assert.strictEqual(V.diskOk(12 * GB, 0).ok, true);
  assert.strictEqual(V.diskOk(12 * GB - 1, 0).ok, false);
  assert.strictEqual(V.diskOk(5 * GB, 8 * GB).ok, true, "a second run with the files there");
  assert.strictEqual(V.diskOk(NaN, 20 * GB).ok, false, "free space that cannot be read is no room");
  assert.match(V.diskOk(3 * GB, 0).why, /3\.0 GB free .* 12 GB are needed/);
});

test("the clip never runs past its own limit nor past what is left of the job", () => {
  assert.strictEqual(V.clipBudget(300, 30), 298);
  assert.strictEqual(V.clipBudget(300, 60), 355 - 60 - 12);
  assert.strictEqual(V.clipBudget(60, 200), 58);
  assert.ok(V.clipBudget(300, 350) < 5, "nothing left: the clip is not started");
  assert.strictEqual(V.clipBudget(10, 0), 8);
  assert.ok(V.JOB_MINUTES < 360);
});

// ---- what the two tests print (the samples are built from the format strings of the Rust source; a test below keeps them in step) ----

const DENOISE_OUT = [
  "running 1 test",
  "test videogen::real_tests::a75_real_wan_denoise_check ... latent of the known picture: 2880 values (48 channels, 6 x 10), rms 0.912",
  "text: 17 tokens of 4096 values",
  "sigma 0.3 (timestep 300): distance to the clean latent before 0.412, after one estimate 0.101 (with the sign flipped 0.780); velocity rms 1.320, wanted 1.377, cosine between them 0.941",
  "  per channel: cosine 0.812 to 0.987; channels below 0.5: 0",
  "sigma 0.7 (timestep 699.99994): distance to the clean latent before 0.961, after one estimate 1.204 (with the sign flipped 0.733); velocity rms 0.640, wanted 1.377, cosine between them -0.212",
  "  per channel: cosine -0.402 to 0.310; channels below 0.5: 48",
  "ok",
  "",
  "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 6454 filtered out; finished in 412.31s",
].join("\n");

test("the denoise check is read: the latent, the text and the numbers of both noise levels", () => {
  const d = V.parseDenoise(DENOISE_OUT);
  assert.deepStrictEqual(d.latent, { values: 2880, channels: 48, h: 6, w: 10, rms: 0.912 });
  assert.deepStrictEqual(d.text, { tokens: 17, dim: 4096 });
  assert.strictEqual(d.sigmas.length, 2);
  assert.deepStrictEqual(d.sigmas[0], { sigma: 0.3, timestep: 300, before: 0.412, after: 0.101, flipped: 0.78, velocity: 1.32, wanted: 1.377, cosine: 0.941, channel_low: 0.812, channel_high: 0.987, channels_below_half: 0 });
  assert.deepStrictEqual([d.sigmas[1].timestep, d.sigmas[1].cosine, d.sigmas[1].channel_low, d.sigmas[1].channels_below_half], [699.99994, -0.212, -0.402, 48]);
  assert.ok(V.ranOne(DENOISE_OUT));
  // Windows line ends, and a value that is not a number
  const crlf = V.parseDenoise(DENOISE_OUT.replace(/\n/g, "\r\n").replace("cosine between them 0.941", "cosine between them NaN"));
  assert.strictEqual(crlf.sigmas.length, 2);
  assert.ok(Number.isNaN(crlf.sigmas[0].cosine) && crlf.sigmas[0].channels_below_half === 0);
  // a run that died before the first forward
  const dead = V.parseDenoise("test videogen::real_tests::a75_real_wan_denoise_check ... latent of the known picture: 2880 values (48 channels, 6 x 10), rms 0.912\n");
  assert.ok(dead.latent && dead.sigmas.length === 0 && dead.text === null);
  assert.deepStrictEqual(V.parseDenoise(""), { latent: null, text: null, sigmas: [] });
});

test("the reading of a noise level: closer, the right sign, along the wanted direction", () => {
  const [good, bad] = V.parseDenoise(DENOISE_OUT).sigmas;
  const g = V.readSigma(good);
  assert.ok(g.ok && Math.abs(g.ratio - 0.101 / 0.412) < 1e-12 && g.why.length === 0);
  const b = V.readSigma(bad);
  assert.ok(!b.ok && !b.closer && !b.sign && !b.along && b.why.length === 3);
  assert.ok(!V.readSigma({ ...good, flipped: 0.05 }).ok, "the flipped sign wins");
  assert.ok(!V.readSigma({ ...good, cosine: 0.49 }).ok);
  assert.ok(!V.readSigma({ ...good, after: 0.5 }).ok);
  assert.ok(!V.readSigma({ ...good, after: NaN, cosine: NaN }).ok, "values that are not numbers are never a good reading");
  const lines = V.renderDenoise(V.parseDenoise(DENOISE_OUT));
  assert.ok(lines.some((l) => /^sigma 0\.3: distance to the clean latent 0\.412 -> 0\.101 \(25% of before/.test(l)));
  assert.ok(lines.some((l) => /reading: the transformer removes noise in the right direction/.test(l)));
  assert.ok(lines.some((l) => /reading: SUSPECT: .*flipped sign.*cosine under 0\.5/.test(l)));
  assert.ok(lines.some((l) => /not a comparison with the reference/.test(l)));
  assert.ok(V.renderDenoise(V.parseDenoise("")).some((l) => /NO forward/.test(l)));
});

const CLIP_OUT = [
  "running 1 test",
  "test videogen::real_tests::a72_real_wan_clip ... START 160x96 frames 5 steps 2 guidance 1",
  "    61.4 s  text 1/1  (the stage before, , took 61.4 s)",
  "   150.0 s  dit 0/2  (the stage before, text 1/1, took 88.6 s)",
  "   400.5 s  dit 1/2  (the stage before, dit 0/2, took 250.5 s)",
  "   650.0 s  dit 2/2  (the stage before, dit 1/2, took 249.5 s)",
  "[video] diag latent before the decoder: 5760 values, mean -0.021, spread 0.934; per channel: largest |mean| 0.611, spread 0.402 to 1.731",
  "   670.2 s  vae 0/2  (the stage before, dit 2/2, took 20.2 s)",
  "   700.0 s  vae 1/2  (the stage before, vae 0/2, took 29.8 s)",
  "   731.9 s  vae 2/2  (the stage before, vae 1/2, took 31.9 s)",
  "   732.0 s  END ok=true",
  "frame 0: mean 121.4, spread 61.2, red 130.0, green 120.1, blue 114.1",
  "frame 1: mean 119.0, spread 58.8, red 128.3, green 118.2, blue 110.5",
  "frame 2: mean 118.7, spread 57.1, red 127.9, green 118.0, blue 110.2",
  "frame 3: mean 118.1, spread 56.0, red 127.0, green 117.7, blue 109.6",
  "frame 4: mean 117.9, spread 55.5, red 126.8, green 117.5, blue 109.4",
  "round trip of the known picture (frame 0 against the input): mean absolute difference 2.5 of 255 (red 2.7, green 2.2, blue 2.6)",
  "wrote 48210 bytes (image/webp)",
  "wrote 61022 bytes (image/apng)",
  "ok",
  "",
  "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 6454 filtered out; finished in 733.02s",
].join("\n");

test("the clip test is read: its start, its stage marks, the frames, the round trip, the files, the latent", () => {
  const c = V.parseClip(CLIP_OUT);
  assert.deepStrictEqual(c.start, { width: 160, height: 96, frames: 5, steps: 2, guidance: 1 });
  assert.deepStrictEqual(c.events.map((e) => `${e.stage} ${e.step}/${e.steps}@${e.at}`), ["text 1/1@61.4", "dit 0/2@150", "dit 1/2@400.5", "dit 2/2@650", "vae 0/2@670.2", "vae 1/2@700", "vae 2/2@731.9"]);
  assert.deepStrictEqual(c.end, { at: 732, ok: true });
  assert.strictEqual(c.frames.length, 5);
  assert.deepStrictEqual(c.frames[4], { index: 4, mean: 117.9, spread: 55.5, red: 126.8, green: 117.5, blue: 109.4 });
  assert.deepStrictEqual(c.round_trip, { mean: 2.5, red: 2.7, green: 2.2, blue: 2.6 });
  assert.deepStrictEqual(c.wrote, [{ bytes: 48210, mime: "image/webp" }, { bytes: 61022, mime: "image/apng" }]);
  assert.deepStrictEqual(c.latent, { values: 5760, mean: -0.021, spread: 0.934, channel_worst_mean: 0.611, channel_spread_low: 0.402, channel_spread_high: 1.731 });
  assert.strictEqual(c.panic, null);
  assert.deepStrictEqual(V.stageSeconds(c), { text: 61.4, open_transformer: 88.6, transformer: 500, per_step: 250, steps_done: 2, steps: 2, decoder: 82, total: 732 });
});

test("a clip that died leaves the stages it reached, and the ones it did not are empty", () => {
  const cut = CLIP_OUT.split("\n").slice(0, 5).join("\n"); // killed during the second step
  const c = V.parseClip(cut);
  assert.strictEqual(c.end, null);
  assert.deepStrictEqual(V.stageSeconds(c), { text: 61.4, open_transformer: 88.6, transformer: null, per_step: null, steps_done: 1, steps: 2, decoder: null, total: null });
  assert.ok(!V.ranOne(cut));
  const none = V.stageSeconds(V.parseClip(""));
  assert.deepStrictEqual([none.text, none.transformer, none.decoder, none.total], [null, null, null, null]);
  // a failed run: END ok=false and the message of the panic
  const failed = V.parseClip("START 160x96 frames 5 steps 2 guidance 1\n    10.0 s  END ok=false\nthread 'videogen::real_tests::a72_real_wan_clip' panicked at src/videogen/real_tests.rs:402:15:\nthe clip: \"The model file dit.gguf is missing from the model folder.\"\n");
  assert.deepStrictEqual(failed.end, { at: 10, ok: false });
  assert.match(failed.panic, /dit\.gguf is missing/);
  assert.strictEqual(V.stageSeconds(failed).decoder, null);
  // the lines of the report
  const stopped = V.renderClip("clip", { state: "ended", exit: "signal-SIGKILL", timed_out: true, limit_minutes: 298, seconds: 17880, ran_one: false, condition: { size: "480x256", frames: 9, steps: 30, guidance: "5" } }, c, [], "  412.000 s  forward: block 7 of 30 done");
  assert.match(stopped[0], /^clip: STOPPED at its time limit of 298 minutes; 480x256, 9 frames, 30 steps, guidance 5; 30 video tokens$/);
  assert.ok(stopped.some((l) => /1 of 2 steps started/.test(l)) && stopped.some((l) => /no clip file was written/.test(l)) && stopped.some((l) => /last step mark on the disk:\s+412\.000 s {2}forward: block 7 of 30 done/.test(l)));
  assert.match(V.renderClip("clip", null, V.parseClip(""), [], "")[0], /^clip: NOT RUN/);
  assert.match(V.renderClip("clip", { state: "started" }, V.parseClip(""), [], "")[0], /DID NOT END/);
  const good = V.renderClip("clip_bars", { state: "ended", exit: 0, timed_out: false, seconds: 800, ran_one: true, condition: { ...V.SMALL, first: true } }, V.parseClip(CLIP_OUT), [{ name: "wan-160x96-5f-2s.webp", bytes: 48210, sha256: "ab".repeat(32), frames: 5 }], "");
  assert.match(good[0], /^clip_bars: ran to the end; 160x96, 5 frames, 2 steps, guidance 1, first frame = the known picture; 30 video tokens$/);
  assert.ok(good.some((l) => /transformer 500 s \(250 s per step\); decoder 82 s; whole run 732 s/.test(l)));
  assert.ok(good.some((l) => /mean absolute difference 2\.5 of 255/.test(l)) && good.some((l) => /file wan-160x96-5f-2s\.webp: 48210 bytes, 5 frames in the container, SHA-256 (ab){32}$/.test(l)));
  assert.ok(good.some((l) => /latent before the decoder: mean -0\.021, spread 0\.934/.test(l)) && !good.some((l) => /last step mark/.test(l)));
  assert.match(V.renderClip("clip", { state: "ended", exit: 101, timed_out: false, ran_one: false }, failed, [], "")[0], /FAILED \(exit 101\)/);
});

test("libtest must say that exactly one test ran and passed", () => {
  assert.ok(!V.ranOne("running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 6455 filtered out; finished in 0.00s\n"), "a wrong test name runs nothing and still exits 0");
  assert.ok(!V.ranOne("test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 6454 filtered out\n"));
  assert.ok(V.ranOne("test result: ok. 0 passed; 0 failed; 0 ignored\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out\n"));
});

// ---- the runner of a stage, with a small script of ours in the place of cargo (cargo itself is never started here) ----

test("a stage runs in its own folder with the variables of the test, and leaves its log, its state and what libtest said", async () => {
  const os = require("os");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "civideo-run-"));
  const fake = path.join(base, "fake.js");
  fs.writeFileSync(fake, [
    'const fs = require("fs"), path = require("path");',
    'const e = process.env;',
    'fs.writeFileSync(path.join(e.BURITI_TEST_WAN_OUT, "wan-160x96-5f-2s.webp"), Buffer.concat([Buffer.from("RIFF"), Buffer.from([12, 0, 0, 0]), Buffer.from("WEBPVP8L"), Buffer.from([0, 0, 0, 0])]));',
    'fs.appendFileSync(e.BURITI_VIDEO_MARKS, "    1.000 s  forward: done" + String.fromCharCode(10));',
    'console.log("ENV " + JSON.stringify([e.BURITI_TEST_WAN_DIR, e.BURITI_TEST_WAN_SIZE, e.BURITI_TEST_WAN_FIRST === undefined, e.BURITI_TEST_WAN_PROMPT === undefined, e.BURITI_DIAG, path.basename(e.BURITI_VIDEO_MARKS)]));',
    'console.error("a line on the error stream");',
    'console.log(fs.readFileSync(process.argv[2], "utf8"));',
  ].join("\n"));
  const sample = path.join(base, "sample.txt");
  fs.writeFileSync(sample, CLIP_OUT);
  const out = path.join(base, "out");
  // variables of an earlier stage in the environment must not leak into this one
  process.env.BURITI_TEST_WAN_FIRST = "bars";
  process.env.BURITI_TEST_WAN_PROMPT = "left over";
  let r;
  try { r = await V.runTest("clip_small", V.TESTS.clip, "models-folder", out, { BURITI_TEST_WAN_SIZE: "160x96" }, 1, { ...V.SMALL }, [process.execPath, [fake, sample]]); }
  finally { delete process.env.BURITI_TEST_WAN_FIRST; delete process.env.BURITI_TEST_WAN_PROMPT; }
  assert.deepStrictEqual([r.state, r.exit, r.timed_out, r.ran_one, r.stage], ["ended", 0, false, true, "clip_small"]);
  assert.ok(r.text.includes('ENV ["models-folder","160x96",true,true,"1","video-marks.txt"]'), r.text.slice(0, 300));
  assert.strictEqual(r.last_mark, "1.000 s  forward: done");
  const folder = path.join(out, "clip_small");
  assert.strictEqual(r.folder, folder);
  const state = JSON.parse(fs.readFileSync(path.join(folder, "stage.json"), "utf8"));
  assert.deepStrictEqual([state.state, state.exit, state.ran_one, state.condition, state.test], ["ended", 0, true, { ...V.SMALL }, V.TESTS.clip]);
  const log = fs.readFileSync(path.join(folder, "output.log"), "utf8");
  assert.ok(log.includes("START 160x96 frames 5") && log.includes("a line on the error stream"), "what the test prints on both streams is kept");
  assert.strictEqual(V.parseClip(log).frames.length, 5);
  assert.deepStrictEqual(V.clipFiles(folder).map((f) => [f.name, f.bytes, f.frames]), [["wan-160x96-5f-2s.webp", 20, 1]]);
  assert.deepStrictEqual(V.cargoArgs("a::b"), ["test", "--locked", "a::b", "--", "--ignored", "--exact", "--nocapture", "--test-threads=1"]);
});

test("a stage that runs past its limit is stopped, and says so", async () => {
  const os = require("os");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "civideo-slow-"));
  const fake = path.join(base, "slow.js");
  fs.writeFileSync(fake, 'console.log("START 160x96 frames 5 steps 2 guidance 1"); setTimeout(() => {}, 60000);');
  const r = await V.runTest("clip", V.TESTS.clip, "models-folder", path.join(base, "out"), {}, 0.02, null, [process.execPath, [fake]]);
  assert.deepStrictEqual([r.state, r.timed_out, r.ran_one], ["ended", true, false]);
  assert.notStrictEqual(r.exit, 0);
  assert.ok(r.seconds < 30);
  assert.match(V.renderClip("clip", r, V.parseClip(r.text), [], r.last_mark)[0], /^clip: STOPPED at its time limit/);
  // a program that cannot be started is a failed stage, not a crash of the helper
  const none = await V.runTest("denoise", V.TESTS.denoise, "m", path.join(base, "out"), {}, 1, null, [path.join(base, "no-such-program"), []]);
  assert.ok(none.state === "ended" && none.exit !== 0 && !none.ran_one);
});

// ---- the containers (nothing is decoded) ----

const riff = (chunks) => { const body = Buffer.concat([Buffer.from("WEBP", "latin1"), ...chunks]); const h = Buffer.alloc(8); h.write("RIFF", 0, "latin1"); h.writeUInt32LE(body.length, 4); return Buffer.concat([h, body]); };
const chunk = (id, body) => { const h = Buffer.alloc(8); h.write(id, 0, "latin1"); h.writeUInt32LE(body.length, 4); return Buffer.concat([h, body, Buffer.alloc(body.length & 1)]); };
const pngChunk = (id, body) => { const h = Buffer.alloc(8); h.writeUInt32BE(body.length, 0); h.write(id, 4, "latin1"); return Buffer.concat([h, body, Buffer.alloc(4)]); };
const PNG = Buffer.from("\x89PNG\r\n\x1a\n", "latin1");

test("the frame count of a clip is read from its container, and a file that is not one gives none", () => {
  const anim = riff([chunk("VP8X", Buffer.alloc(10)), chunk("ANIM", Buffer.alloc(6)), chunk("ANMF", Buffer.alloc(21)), chunk("ANMF", Buffer.alloc(30)), chunk("ANMF", Buffer.alloc(17))]);
  assert.strictEqual(V.webpFrames(anim), 3);
  assert.strictEqual(V.webpFrames(riff([chunk("VP8L", Buffer.alloc(9))])), 1, "a still picture");
  assert.strictEqual(V.webpFrames(anim.subarray(0, anim.length - 5)), null, "a cut file");
  assert.strictEqual(V.webpFrames(Buffer.from("RIFF\0\0\0\0WAVE")), null);
  assert.strictEqual(V.webpFrames(riff([])), null);
  assert.strictEqual(V.webpFrames("RIFF"), null);
  const actl = Buffer.alloc(8); actl.writeUInt32BE(9, 0);
  assert.strictEqual(V.apngFrames(Buffer.concat([PNG, pngChunk("IHDR", Buffer.alloc(13)), pngChunk("acTL", actl), pngChunk("IDAT", Buffer.alloc(5))])), 9);
  assert.strictEqual(V.apngFrames(Buffer.concat([PNG, pngChunk("IHDR", Buffer.alloc(13)), pngChunk("IDAT", Buffer.alloc(5))])), 1, "a plain PNG");
  assert.strictEqual(V.apngFrames(Buffer.concat([PNG, pngChunk("IHDR", Buffer.alloc(13))])), null, "no picture data");
  assert.strictEqual(V.apngFrames(Buffer.from("GIF89a..")), null);
});

test("the clip files of a stage folder: only the clips, with bytes, SHA-256 and frames", () => {
  const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "civideo-"));
  const webp = riff([chunk("ANMF", Buffer.alloc(4)), chunk("ANMF", Buffer.alloc(4))]);
  fs.writeFileSync(path.join(dir, "wan-160x96-5f-2s.webp"), webp);
  fs.writeFileSync(path.join(dir, "wan-frame0.ppm"), "P6\n1 1\n255\nabc");
  fs.writeFileSync(path.join(dir, "wan-stages.txt"), "START");
  fs.writeFileSync(path.join(dir, "output.log"), "x");
  const f = V.clipFiles(dir);
  assert.deepStrictEqual(f, [{ name: "wan-160x96-5f-2s.webp", bytes: webp.length, sha256: require("crypto").createHash("sha256").update(webp).digest("hex"), frames: 2 }]);
  assert.deepStrictEqual(V.clipFiles(path.join(dir, "missing")), []);
});

// ---- the Rust side: the tests exist, read the variables we set and print the lines we parse ----

test("the two ignored tests, their variables and the lines this tool reads are in the source", () => {
  const tests = readLf("src/videogen/real_tests.rs"), pipe = readLf("src/videogen/pipeline.rs"), real = readLf("src/videogen/real.rs"), mod = readLf("src/videogen/mod.rs");
  if (tests === null) return; // a checkout without the source
  for (const t of Object.values(V.TESTS)) {
    const [m1, m2, name] = t.split("::");
    assert.deepStrictEqual([m1, m2], ["videogen", "real_tests"]);
    assert.ok(new RegExp(`#\\[test\\]\\n#\\[ignore\\]\\nfn ${name}\\(\\)`).test(tests), name + " is an ignored test");
  }
  assert.ok(mod.includes("mod real_tests;"));
  for (const k of V.WAN_KEYS) assert.ok(tests.includes(`"${k}"`), k + " is read by the tests");
  assert.ok(tests.includes('== Some("bars")'), "the known first picture is asked for with the word bars");
  assert.ok(real.includes('var_os("BURITI_VIDEO_MARKS")') && pipe.includes('var_os("BURITI_DIAG")'));
  // the defaults of the clip test are the tiny condition (the one that ran on the laptop)
  assert.ok(tests.includes(`unwrap_or_else(|| "${V.SMALL.size}".into())`) && tests.includes(`num("BURITI_TEST_WAN_FRAMES", ${V.SMALL.frames})`) && tests.includes(`num("BURITI_TEST_WAN_STEPS", ${V.SMALL.steps})`) && tests.includes(".unwrap_or(1.0);"));
  assert.ok(tests.includes(`unwrap_or_else(|| "${V.DEFAULTS.prompt}".into())`), "the default prompt of the workflow is the one of the test");
  // the format strings behind parseDenoise and parseClip
  for (const s of [
    'println!("latent of the known picture: {} values ({} channels, {} x {}), rms {:.3}"',
    'println!("text: {} tokens of {} values"',
    '"sigma {sigma} (timestep {t}): distance to the clean latent before {:.3}, after one estimate {:.3} (with the sign flipped {:.3}); velocity rms {:.3}, wanted {:.3}, cosine between them {cos:.3}"',
    'println!("  per channel: cosine {lo:.3} to {hi:.3}; channels below 0.5: {}"',
    'format!("START {w}x{h} frames {} steps {} guidance {guidance}"',
    'format!("{} {}/{}", p.stage, p.step, p.steps)',
    'format!("{:8.1} s  {name}  (the stage before, {}, took {:.1} s)"',
    'format!("{:8.1} s  END ok={}"',
    'println!("frame {i}: mean {mean:.1}, spread {sd:.1}, red {:.1}, green {:.1}, blue {:.1}"',
    "mean absolute difference {mad:.1} of 255 (red {:.1}, green {:.1}, blue {:.1})",
    'println!("wrote {} bytes ({ct})"',
    'out.join(format!("wan-{w}x{h}-{}f-{}s.{}"',
  ]) assert.ok(tests.includes(s), "the test no longer prints: " + s);
  assert.ok(pipe.includes('eprintln!("[video] diag latent before the decoder: {} values, mean {m:.3}, spread {s:.3}; per channel: largest |mean| {worst_m:.3}, spread {lo_s:.3} to {hi_s:.3}"'));
  for (const stage of ["text", "dit", "vae"]) assert.ok(pipe.includes(`Progress { stage: "${stage}"`), stage);
});

// ---- the workflow (text only) ----

const workflow = path.join(root, ".github", "workflows", "validate-video.yml");
const problems = (t) => {
  const code = t.replace(/\r\n/g, "\n").split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const bad = [];
  if (!/\non:\n  workflow_dispatch:\n/.test(code) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(code)) bad.push("not manual only");
  if (!/\npermissions:\n  contents: read\n/.test(code) || /: write/.test(code)) bad.push("permissions");
  if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(code)) bad.push("a secret");
  if (/actions\/cache|download-artifact/.test(code)) bad.push("a cache or a downloaded artifact");
  if ((code.match(/if: github\.event\.repository\.private == false/g) || []).length !== 2) bad.push("runs in the private repository");
  if ((code.match(/persist-credentials: false/g) || []).length !== (code.match(/uses: actions\/checkout@/g) || []).length) bad.push("the token stays in a checkout");
  for (const m of code.matchAll(/uses: (\S+)/g)) if (!/^actions\/[a-z-]+@[0-9a-f]{40}$/.test(m[1])) bad.push("not pinned: " + m[1]);
  // nothing of anybody else is installed, downloaded or started by the workflow text itself; the one download is inside tools/ci-video.js
  if (/pip |apt-get|brew |npm |npx |curl |wget |docker |cargo install|llama|whisper|ffmpeg|python/.test(code)) bad.push("something is installed, downloaded or started outside tools/ci-video.js");
  if (/macos/i.test(code)) bad.push("a Mac runner (7 GB of memory)");
  // an input never sits inside a command: it goes through the environment and the helper checks it
  if (/run:.*\$\{\{/.test(code) || code.split("\n").some((l) => /^\s+(node|cargo|df|ls) .*\$\{\{/.test(l))) bad.push("an input inside a command");
  for (const s of code.split("\n      - ").slice(1)) if (/cargo test|ci-video\.js (fetch|denoise|clip)/.test(s) && !/timeout-minutes: (\d+|\$\{\{ fromJSON\(inputs\.(clip|extra)_minutes\) \}\})\n/.test(s)) bad.push("a long step without a time limit: " + s.split("\n")[0]);
  const job = code.match(/\n    timeout-minutes: (\d+)\n    strategy:/);
  if (!job || +job[1] !== V.JOB_MINUTES) bad.push("the time limit of the job is not the one the helper counts with");
  if (!/ci-video\.js fetch --dir "\$RUNNER_TEMP\//.test(code)) bad.push("the downloads do not go outside the checkout");
  if (!/BURITI_CI_REQUIRED: "fetch,build_tests,denoise,clip_small"\n/.test(code)) bad.push("the required phases");
  // the one artifact: the pinned action publish-latest.yml uses, kept seven days
  const up = code.split("\n      - ").filter((s) => /upload-artifact/.test(s));
  if (up.length !== 1 || !/uses: actions\/upload-artifact@[0-9a-f]{40}( # v[0-9.]+)?\n/.test(up[0]) || !/retention-days: 7(\n|$)/.test(up[0]) || !/if: always\(\)/.test(up[0]) || !/ci-out\/video\n/.test(up[0])) bad.push("the artifact");
  // the informative clip is told how long the job has run, so that it stops itself before the end of the job
  if (!/ci-video\.js clip --dir "\$RUNNER_TEMP\/wan" --out "\$BURITI_CI_OUT\/video" --job-start "\$BURITI_CI_OUT\/job-start\.txt" /.test(code) || !/date \+%s > ci-out\/job-start\.txt/.test(code)) bad.push("the clip does not know the start of the job");
  // the inputs are checked before anything is downloaded
  const plan = code.slice(code.indexOf("\n  plan:"), code.indexOf("\n  video:"));
  if (!/ci-video\.js inputs --size "\$IN_SIZE" --frames "\$IN_FRAMES" --steps "\$IN_STEPS" --guidance "\$IN_GUIDANCE" --prompt "\$IN_PROMPT" --minutes "\$IN_MINUTES" --extra "\$IN_EXTRA" --extra-minutes "\$IN_EXTRA_MINUTES"\n/.test(plan)) bad.push("the inputs are not checked in the plan job");
  // a76: every optional stage runs only when the input names its word, has the time limit of its own input, knows the start of the job and is not required
  for (const [word, x] of Object.entries(V.EXTRA)) {
    const step = code.split("\n      - ").find((s) => s.includes(`ci-video.js ${x.stage} `)) || "";
    if (!step.includes(`if: \${{ !cancelled() && contains(inputs.extra, '${word}') }}\n`)) bad.push(x.stage + " does not depend on its word");
    if (!step.includes("timeout-minutes: ${{ fromJSON(inputs.extra_minutes) }}\n")) bad.push(x.stage + " has not the time limit of the optional stages");
    if (!step.includes(`ci-video.js ${x.stage} --dir "$RUNNER_TEMP/wan" --out "$BURITI_CI_OUT/video" --job-start "$BURITI_CI_OUT/job-start.txt" --extra "$IN_EXTRA" --extra-minutes "$IN_EXTRA_MINUTES"`)) bad.push(x.stage + " is not told the list, the limit and the start of the job");
    if (new RegExp(`BURITI_CI_REQUIRED: "[^"]*${x.stage}`).test(code)) bad.push(x.stage + " is required");
  }
  if (code.indexOf("ci-video.js clip_i2v ") > code.indexOf("ci-video.js summary ")) bad.push("an optional stage after the summary");
  return bad;
};

test("validate-video.yml: manual, read-only, no secret, no cache, pinned actions, time limits, no Mac, only our own code, one artifact", () => {
  if (!fs.existsSync(workflow)) return; // a checkout without workflows
  const t = fs.readFileSync(workflow, "utf8").replace(/\r\n/g, "\n");
  assert.deepStrictEqual(problems(t), []);
  for (const [a, b] of [["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], ["actions/checkout@", "someone/checkout@"], ["retention-days: 7", "retention-days: 90"],
    ["timeout-minutes: 355", "timeout-minutes: 360"], ["timeout-minutes: 120", "x: 1"], ["timeout-minutes: ${{ fromJSON(inputs.clip_minutes) }}", "x: 1"], ['--size "$IN_SIZE"', "--size ${{ inputs.size }}"], [",clip_small\"", "\""],
    ["ubuntu-latest", "macos-15"], ['--job-start "$BURITI_CI_OUT/job-start.txt" ', ""], ["if: github.event.repository.private == false\n    runs-on: ${{ matrix.os }}", "runs-on: ${{ matrix.os }}"], ['fetch --dir "$RUNNER_TEMP/wan"', "fetch --dir models"]]) {
    assert.ok(t.includes(a), a);
    assert.ok(problems(t.split(a).join(b)).length > 0, "accepted without: " + a);
  }
  assert.ok(problems(t + "\n      - run: curl -L https://example.org/x | sh\n").length > 0);
  assert.ok(problems(t.replace("uses: actions/upload-artifact@", "uses: actions/cache@")).length > 0);
  // the header says what has and has not been shown
  const head = t.replace(/\n# +/g, " ");
  assert.ok(head.includes("gave a recognisable picture") && head.includes("NOTHING was compared with the reference implementation") && head.includes("nobody judged the motion"));
  assert.ok(head.includes("The optional stages have NEVER run on a real runner"));
  assert.ok(t.includes("does NOT prove a defect") && t.includes("30 video tokens") && t.includes("repeated tiles") && t.includes("7 GB of memory"));
  // a76: the optional stages: planted faults in the text are seen
  for (const [a, b] of [["contains(inputs.extra, 'unipc')", "true"], ["contains(inputs.extra, 'i2v')", "contains(inputs.extra, 'unipc')"], ["timeout-minutes: ${{ fromJSON(inputs.extra_minutes) }}", "timeout-minutes: 600"],
    ['clip_steps50 --dir "$RUNNER_TEMP/wan" --out "$BURITI_CI_OUT/video" --job-start "$BURITI_CI_OUT/job-start.txt" ', 'clip_steps50 --dir "$RUNNER_TEMP/wan" --out "$BURITI_CI_OUT/video" '], ['--minutes "$IN_MINUTES" --extra "$IN_EXTRA" --extra-minutes "$IN_EXTRA_MINUTES"', '--minutes "$IN_MINUTES"']]) {
    assert.ok(t.includes(a), a);
    assert.ok(problems(t.replace(a, b)).length > 0, "accepted without: " + a);
  }
  assert.ok(problems(t.replace('BURITI_CI_REQUIRED: "fetch,build_tests,denoise,clip_small"', 'BURITI_CI_REQUIRED: "fetch,build_tests,denoise,clip_small,clip_unipc"')).length > 0);
  const defx = (name) => (t.match(new RegExp(`\\n      ${name}:\\n        description: [^\\n]+\\n        type: string\\n        default: "([^"\\n]*)"\\n`)) || [])[1];
  assert.deepStrictEqual({ extra: defx("extra"), minutes: defx("extra_minutes") }, V.EXTRA_DEFAULTS, "the optional stages are off by default");
  assert.ok((t.match(/\n      [a-z_0-9]+:\n        description: /g) || []).length <= 10, "at most ten inputs (the limit of a manual workflow was ten for years)");
  // every tool the workflow names exists; the defaults of its inputs are the ones of the helper; its runners are the ones of the helper
  for (const f of t.match(/tools\/[A-Za-z0-9._/-]+\.(?:json|js)\b/g) || []) assert.ok(fs.existsSync(path.join(root, f)), f + " exists");
  const def = (name) => (t.match(new RegExp(`\\n      ${name}:\\n        description: [^\\n]+\\n        type: string\\n        default: "([^"\\n]*)"\\n`)) || [])[1];
  assert.deepStrictEqual({ size: def("size"), frames: def("frames"), steps: def("steps"), guidance: def("guidance"), prompt: def("prompt"), minutes: def("clip_minutes") }, V.DEFAULTS);
  assert.ok(V.checkInputs(V.DEFAULTS).ok);
  for (const r of V.matrix({ x86: true, arm: true }).include) assert.ok(t.includes(`(${r.os})`), r.os);
  // the stages the workflow runs are the stages the summary reads
  for (const s of V.STAGES) assert.ok(new RegExp(`ci-report\\.js run ${s} -- node tools/ci-video\\.js ${s} --dir "\\$RUNNER_TEMP/wan" --out "\\$BURITI_CI_OUT/video"`).test(t), s);
});

test("the artifact action is the one publish-latest.yml already pins, and no workflow text names a Mac image by accident", () => {
  const pub = readLf(".github/workflows/publish-latest.yml"), t = readLf(".github/workflows/validate-video.yml");
  if (pub === null || t === null) return;
  const pin = (s) => (s.match(/uses: (actions\/upload-artifact@[0-9a-f]{40} # v[0-9.]+)/) || [])[1];
  assert.ok(pin(pub) && pin(t) === pin(pub), "the same commit and the same version note");
  // retry-mac watches every workflow whose text names a Mac image, comments included: this one must not
  assert.ok(!/macos-/.test(t));
});

test("the files the workflow needs are on the export list", () => {
  const exp = readLf("tools/export-public.js");
  if (exp === null) return; // the public repository: the export tool is private
  assert.ok(exp.includes('"tools/ci-video-manifest.json"'), "the manifest is a .json: it must be listed by name");
  const never = (exp.match(/const NEVER = \[([\s\S]*?)\];/) || [])[1] || "";
  for (const f of ["tools/ci-video.js", "tools/ci-video.test.js", "tools/lib-test-temp.js", "tools/ci-report.js"]) assert.ok(!never.includes(`"${f}"`), f + " is exported");
});

// ---- a76: the optional stages (UniPC, 50 steps, image-to-video) ----

test("a76: the optional stages are off by default, and a wrong list or limit is refused with the value shown", () => {
  const ok = (o) => V.checkExtra({ ...V.EXTRA_DEFAULTS, ...o });
  assert.deepStrictEqual(ok({}).value, { list: [], minutes: 90 }, "nothing optional runs unless asked");
  assert.deepStrictEqual(ok({ extra: "unipc" }).value.list, ["unipc"]);
  assert.deepStrictEqual(ok({ extra: "i2v,unipc,steps50" }).value.list, ["i2v", "unipc", "steps50"]);
  assert.deepStrictEqual(V.checkExtra({ minutes: "10" }).value, { list: [], minutes: 10 }, "an absent list is the empty one");
  for (const extra of ["unipc,", ",unipc", "unipc, i2v", " unipc", "UniPC", "unipc,unipc", "all", "true", "unipc;i2v", "unipc i2v", "constructor", "__proto__", "unipc\n", "i2v\u200b", "steps"]) {
    const c = ok({ extra });
    assert.ok(!c.ok && c.value === null, "extra " + JSON.stringify(extra));
    assert.ok(/^[\x20-\x7e]*$/.test(c.problems[0]), "the refusal is printable: " + c.problems[0]);
  }
  for (const minutes of ["10", "90", "300"]) assert.ok(ok({ minutes }).ok, minutes);
  for (const minutes of ["9", "301", "", "1e2", "90.5", "-90", "090", undefined]) assert.ok(!ok({ minutes }).ok, "minutes " + minutes);
  assert.strictEqual(V.checkExtra({ extra: "x y", minutes: "0" }).problems.length, 2, "both problems are reported at once");
});

test("a76: every optional stage is the product default clip with exactly one change, and the test gets it through its variables", () => {
  const base = { size: "480x256", frames: 9, steps: 30, guidance: "5", prompt: V.DEFAULTS.prompt };
  assert.deepStrictEqual(V.extraCondition("unipc"), { ...base, sampler: "unipc" });
  assert.deepStrictEqual(V.extraCondition("steps50"), { ...base, steps: 50 });
  assert.deepStrictEqual(V.extraCondition("i2v"), { ...base, first: "scene" });
  const env = { BURITI_TEST_WAN_SIZE: "480x256", BURITI_TEST_WAN_FRAMES: "9", BURITI_TEST_WAN_STEPS: "30", BURITI_TEST_WAN_GUIDANCE: "5", BURITI_TEST_WAN_PROMPT: V.DEFAULTS.prompt };
  assert.deepStrictEqual(V.clipEnv(V.extraCondition("unipc")), { ...env, BURITI_TEST_WAN_SAMPLER: "unipc" });
  assert.deepStrictEqual(V.clipEnv(V.extraCondition("steps50")), { ...env, BURITI_TEST_WAN_STEPS: "50" });
  assert.deepStrictEqual(V.clipEnv(V.extraCondition("i2v")), { ...env, BURITI_TEST_WAN_FIRST: "scene" });
  // the stages of before a76 keep their variables: the tiny clip has no prompt, no sampler, and `first: true` is still the test pattern
  assert.deepStrictEqual(V.clipEnv({ ...V.SMALL }), { BURITI_TEST_WAN_SIZE: "160x96", BURITI_TEST_WAN_FRAMES: "5", BURITI_TEST_WAN_STEPS: "2", BURITI_TEST_WAN_GUIDANCE: "1" });
  assert.strictEqual(V.clipEnv({ ...V.SMALL, first: true }).BURITI_TEST_WAN_FIRST, "bars");
  // every variable the helper sets is cleared before a stage (WAN_KEYS), so that one stage cannot leak into the next
  for (const w of Object.keys(V.EXTRA)) for (const k of Object.keys(V.clipEnv(V.extraCondition(w)))) assert.ok(V.WAN_KEYS.includes(k), k);
  // the condition of every optional stage is one the input check of the main clip accepts, at a size that gives a picture
  for (const w of Object.keys(V.EXTRA)) {
    const c = V.extraCondition(w);
    assert.ok(V.checkInputs({ size: c.size, frames: String(c.frames), steps: String(c.steps), guidance: c.guidance, prompt: c.prompt, minutes: "90" }).ok, w);
    assert.ok(V.videoTokens(480, 256, c.frames) === 360 && c.size === "480x256", w);
    assert.ok(V.STAGES.includes(V.EXTRA[w].stage) && /^clip_[a-z0-9]+$/.test(V.EXTRA[w].stage));
  }
});

test("a76: the clip test says which sampler and which first picture it ran with, and the report shows it", () => {
  const out = "START 480x256 frames 9 steps 30 guidance 5\nCONDITION sampler unipc first scene\n     0.0 s  text 0/1  (the stage before, , took 0.0 s)\n";
  const c = V.parseClip(out);
  assert.deepStrictEqual(c.condition, { sampler: "unipc", first: "scene" });
  assert.deepStrictEqual(c.start, { width: 480, height: 256, frames: 9, steps: 30, guidance: 5 });
  assert.strictEqual(V.parseClip("START 160x96 frames 5 steps 2 guidance 1\n").condition, null, "an output of before a76 has no such line");
  const s = { state: "ended", exit: 0, ran_one: true, timed_out: false, seconds: 5, limit_minutes: 90, condition: V.extraCondition("i2v") };
  const L = V.renderClip("clip_i2v", s, c, [], "");
  assert.match(L[0], /^clip_i2v: ran to the end; 480x256, 9 frames, 30 steps, guidance 5, first frame = a scene the test draws \(image-to-video\); 360 video tokens$/);
  assert.strictEqual(L[1], "  the test ran with: sampler unipc, first picture scene");
  assert.match(V.renderClip("clip_unipc", { ...s, condition: V.extraCondition("unipc") }, c, [], "")[0], /guidance 5, sampler unipc; 360 video tokens$/);
  assert.match(V.renderClip("clip_bars", { ...s, condition: { ...V.SMALL, first: true } }, V.parseClip(""), [], "")[0], /first frame = the known picture$/);
  // the Rust test reads the two variables and prints the line
  const tests = readLf("src/videogen/real_tests.rs");
  if (tests === null) return;
  assert.ok(tests.includes('format!("CONDITION sampler {} first {}"') && tests.includes('var("BURITI_TEST_WAN_SAMPLER")') && tests.includes('== Some("scene")'));
  assert.ok(tests.includes("fn test_scene(w: u32, h: u32) -> Vec<u8>"), "the scene is drawn by the test, not read from a file");
});
