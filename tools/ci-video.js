// The CI side of the video check (.github/workflows/validate-video.yml): Buriti's own video engine (Wan 2.2 TI2V-5B) on the REAL
// weights, in a throw-away machine, because the development laptop stops dead in the transformer stage. Only our own code runs:
// the files are data (size and SHA-256 checked), the tests are the ignored tests of src/videogen/real_tests.rs.
//
//   node tools/ci-video.js matrix  [--x86 true] [--arm true]                the runners, for $GITHUB_OUTPUT
//   node tools/ci-video.js check                                            the manifest is well formed (no network)
//   node tools/ci-video.js inputs  --size WxH --frames N --steps N --guidance G --prompt "..." --minutes N [--extra LIST --extra-minutes N]
//                                                                           the inputs, refused or accepted
//   node tools/ci-video.js fetch   --dir <models>                           the four files of tools/ci-video-manifest.json with curl
//   node tools/ci-video.js denoise    --dir <models> --out <folder>         the ignored test a75_real_wan_denoise_check
//   node tools/ci-video.js clip_small --dir <models> --out <folder>         the ignored test a72_real_wan_clip at 160x96, 5 frames, 2 steps, guidance 1
//   node tools/ci-video.js clip_bars  --dir <models> --out <folder>         the same tiny clip started from a known picture (the round trip of the VAE)
//   node tools/ci-video.js clip       --dir <models> --out <folder> --size .. --frames .. --steps .. --guidance .. --prompt .. --minutes ..
//                                     [--job-start <file with the epoch seconds of the start of the job>]
//   node tools/ci-video.js clip_unipc | clip_steps50 | clip_i2v  --dir <models> --out <folder> --extra LIST --extra-minutes N [--job-start <file>]
//                                     the OPTIONAL stages (a76), each only when LIST names it (unipc, steps50, i2v): the product default
//                                     clip (480x256, 9 frames, 30 steps, guidance 5, the default prompt) with ONE thing changed: the UniPC
//                                     sampler; 50 steps; or image-to-video from a scene the test itself draws (no photograph, no download)
//   node tools/ci-video.js summary    --out <folder>                        seconds by stage, the numbers of the checks, the clip files
//
// Every stage has its own folder <out>/<stage>/ with: output.log (what the test printed), video-marks.txt (BURITI_VIDEO_MARKS: one
// line written through to the disk before every step of the transformer), wan-stages.txt and the clip files the test writes, and
// stage.json. Nothing here judges whether a clip LOOKS right: the folder is uploaded so that a person can look.
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const { spawn, spawnSync } = require("child_process");

const MANIFEST = path.join(__dirname, "ci-video-manifest.json");
const MODEL = "wan2.2-ti2v-5b";
const NEEDED = ["dit.gguf", "text_encoder.gguf", "vae.safetensors", "spiece.model"];
const HOST = "huggingface.co";
// the files are about 8.5 GB and the build of the tests needs room beside them
const MIN_FREE = 12 * 2 ** 30;
const TESTS = { denoise: "videogen::real_tests::a75_real_wan_denoise_check", clip: "videogen::real_tests::a72_real_wan_clip" };
// the condition that ran on the development laptop (the defaults of the test, written out so that a changed default cannot move it)
const SMALL = { size: "160x96", frames: "5", steps: "2", guidance: "1" };
const DEFAULTS = { size: "480x256", frames: "9", steps: "30", guidance: "5", prompt: "a red ball rolling on green grass, sunny day", minutes: "300" };
// the optional stages: the key is the word of the input `extra`, `change` is the ONE thing that differs from the default clip
const EXTRA = {
  unipc: { stage: "clip_unipc", change: { sampler: "unipc" }, what: "the UniPC sampler (the one of the reference implementation) in the place of Euler" },
  steps50: { stage: "clip_steps50", change: { steps: 50 }, what: "50 steps in the place of 30" },
  i2v: { stage: "clip_i2v", change: { first: "scene" }, what: "image-to-video: the first frame is a scene the test draws itself" },
};
const EXTRA_DEFAULTS = { extra: "", minutes: "90" };
const STAGES = ["denoise", "clip_small", "clip_bars", "clip", ...Object.values(EXTRA).map((x) => x.stage)];
const JOB_MINUTES = 355, RESERVE_MINUTES = 12;
const WAN_KEYS = ["BURITI_TEST_WAN_DIR", "BURITI_TEST_WAN_OUT", "BURITI_TEST_WAN_SIZE", "BURITI_TEST_WAN_FRAMES", "BURITI_TEST_WAN_STEPS", "BURITI_TEST_WAN_GUIDANCE", "BURITI_TEST_WAN_PROMPT", "BURITI_TEST_WAN_FIRST", "BURITI_TEST_WAN_SAMPLER"];

// ------------------------------------------------------------------------------------------------ pure parts (tested)

const hex64 = (s) => typeof s === "string" && /^[0-9a-f]{64}$/.test(s);

/** The problems of a manifest; empty = it can be used. */
function manifestProblems(m) {
  const bad = [];
  if (!m || typeof m !== "object" || !Array.isArray(m.files)) return ["the manifest has no list of files"];
  if (m.model !== MODEL) bad.push("the manifest is not the one of " + MODEL);
  const names = m.files.map((f) => f && f.name);
  if (JSON.stringify(names.slice().sort()) !== JSON.stringify(NEEDED.slice().sort())) bad.push("the files are not exactly " + NEEDED.join(", "));
  for (const f of m.files) {
    const what = String(f && f.name);
    if (!f || typeof f.name !== "string" || !/^[a-z_]+\.[a-z]+$/.test(f.name)) { bad.push(what + ": unsafe name"); continue; }
    if (!Number.isInteger(f.size) || f.size <= 0) bad.push(what + ": no size");
    if (!hex64(f.sha256)) bad.push(what + ": no SHA-256 (a placeholder is not a hash)");
    let u = null;
    try { u = new URL(f.url); } catch (_) { /* reported below */ }
    if (!u || u.href !== f.url || u.protocol !== "https:" || u.hostname !== HOST || u.username || u.password || u.search || u.hash) bad.push(what + ": the address is not a plain https address on " + HOST);
    else if (!/^\/[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+\/resolve\/[0-9a-f]{40}\/[A-Za-z0-9._/-]+$/.test(u.pathname) || u.pathname.includes("..")) bad.push(what + ": the address is not pinned to a commit");
  }
  return bad;
}

/** The files of one entry of src/videogen/catalog.rs, read from the Rust text: the `wan_url!` macro resolved to full addresses. */
function catalogFiles(src, id) {
  const text = String(src).replace(/\r\n/g, "\n");
  const bases = {};
  for (const m of text.matchAll(/\(([A-Z0-9]+), \$rest:literal\) => \{\s*concat!\("([^"]+)", \$rest\)/g)) bases[m[1]] = m[2];
  const at = text.indexOf(`id: "${id}"`);
  if (at < 0) return null;
  const from = text.indexOf("files: &[", at), to = text.indexOf("],", from);
  if (from < 0 || to < 0) return null;
  const out = [];
  for (const m of text.slice(from, to).matchAll(/VidFile \{ name: "([^"]+)", url: wan_url!\(([A-Z0-9]+)(?:, "([^"]*)")?\), size: ([0-9_]+), sha256: "([0-9a-f]{64})" \}/g)) {
    out.push({ name: m[1], url: bases[m[2]] && m[3] !== undefined ? bases[m[2]] + m[3] : null, size: Number(m[4].replace(/_/g, "")), sha256: m[5] });
  }
  return out;
}

/** The matrix of the workflow from its boxes; with none ticked, Linux x86-64. No macOS: its runner has 7 GB of memory. */
function matrix(o) {
  const all = [
    ["x86", { id: "linux-x64", name: "Linux x86-64 (video)", os: "ubuntu-latest" }],
    ["arm", { id: "linux-arm64", name: "Linux ARM64 (video)", os: "ubuntu-24.04-arm" }],
  ];
  const include = all.filter(([k]) => o[k]).map(([, v]) => v);
  return { include: include.length ? include : [all[0][1]] };
}

/** A refused value made safe to print: only printable ASCII, the rest as \u codes, cut at 80 characters, with its length. */
function show(v) {
  if (v === undefined || v === null) return "(nothing)";
  const s = String(v);
  const safe = Array.from(s.slice(0, 80)).map((c) => (/^[\x20-\x7e]$/.test(c) && c !== "\\" ? c : "\\u{" + c.codePointAt(0).toString(16) + "}")).join("");
  return `[${safe}]${s.length > 80 ? "..." : ""} (${s.length} characters)`;
}

/** The inputs of the workflow checked. Returns { ok, problems, value }; nothing is trimmed or repaired: a wrong value is refused and shown. */
function checkInputs(o) {
  const bad = [], v = {};
  const size = String(o.size === undefined ? "" : o.size).match(/^([1-9]\d{1,3})x([1-9]\d{1,3})$/);
  if (!size || [+size[1], +size[2]].some((n) => n % 32 !== 0 || n < 64 || n > 832)) bad.push("size must be WxH, both multiples of 32 from 64 to 832: " + show(o.size));
  else Object.assign(v, { size: o.size, width: +size[1], height: +size[2] });
  const int = (name, lo, hi, extra) => {
    const s = String(o[name] === undefined ? "" : o[name]);
    const n = /^[1-9]\d{0,2}$/.test(s) ? +s : NaN;
    if (!(n >= lo && n <= hi) || (extra && !extra(n))) return null;
    return n;
  };
  v.frames = int("frames", 1, 81, (n) => (n - 1) % 4 === 0);
  if (v.frames === null) bad.push("frames must be 4k+1 from 1 to 81 (1, 5, 9, ... 81): " + show(o.frames));
  v.steps = int("steps", 1, 50);
  if (v.steps === null) bad.push("steps must be a whole number from 1 to 50: " + show(o.steps));
  v.minutes = int("minutes", 10, 300);
  if (v.minutes === null) bad.push("the time limit of the clip must be a whole number of minutes from 10 to 300: " + show(o.minutes));
  const g = String(o.guidance === undefined ? "" : o.guidance);
  if (!/^\d{1,2}(\.\d{1,2})?$/.test(g) || +g > 20) bad.push("guidance must be a number from 0 to 20 with at most two decimals: " + show(o.guidance));
  else v.guidance = g;
  const p = o.prompt === undefined ? "" : String(o.prompt);
  if (!/^[\x20-\x7e]{1,200}$/.test(p) || /["'`\\]/.test(p) || !p.trim() || p !== p.trim()) bad.push("the prompt must be 1 to 200 printable ASCII characters, no quotes, no backslash, no line break, no space at the ends: " + show(o.prompt));
  else v.prompt = p;
  return { ok: bad.length === 0, problems: bad, value: bad.length ? null : v };
}

/** The inputs of the optional stages checked: `extra` is empty or a list of distinct words of EXTRA joined by commas (no spaces), `minutes`
 *  the time limit of EACH optional stage. Returns { ok, problems, value: { list, minutes } }; nothing is trimmed or repaired. */
function checkExtra(o) {
  const bad = [];
  const raw = o.extra === undefined || o.extra === null ? "" : String(o.extra);
  let list = [];
  if (raw !== "") {
    list = raw.split(",");
    if (!/^[a-z0-9]+(,[a-z0-9]+)*$/.test(raw) || list.some((w) => !Object.prototype.hasOwnProperty.call(EXTRA, w)) || new Set(list).size !== list.length) {
      bad.push(`extra must be empty or some of ${Object.keys(EXTRA).join(", ")} joined by commas, each once, no spaces: ` + show(o.extra));
      list = [];
    }
  }
  const s = String(o.minutes === undefined ? "" : o.minutes);
  const minutes = /^[1-9]\d{0,2}$/.test(s) && +s >= 10 && +s <= 300 ? +s : null;
  if (minutes === null) bad.push("the time limit of each optional stage must be a whole number of minutes from 10 to 300: " + show(o.minutes));
  return { ok: bad.length === 0, problems: bad, value: bad.length ? null : { list, minutes } };
}

/** The condition of an optional stage: the product default with its one change. */
function extraCondition(word) {
  return { size: DEFAULTS.size, frames: +DEFAULTS.frames, steps: +DEFAULTS.steps, guidance: DEFAULTS.guidance, prompt: DEFAULTS.prompt, ...EXTRA[word].change };
}

/** The variables of the clip test for a condition (`first`: true or "bars" = the known test pattern, "scene" = the drawn scene). */
function clipEnv(cond) {
  const env = { BURITI_TEST_WAN_SIZE: cond.size, BURITI_TEST_WAN_FRAMES: String(cond.frames), BURITI_TEST_WAN_STEPS: String(cond.steps), BURITI_TEST_WAN_GUIDANCE: String(cond.guidance) };
  if (cond.prompt) env.BURITI_TEST_WAN_PROMPT = cond.prompt;
  if (cond.first) env.BURITI_TEST_WAN_FIRST = cond.first === true ? "bars" : String(cond.first);
  if (cond.sampler) env.BURITI_TEST_WAN_SAMPLER = String(cond.sampler);
  return env;
}

/** Tokens the transformer sees: one for every 32 x 32 pixels of every latent frame (1 + (frames - 1) / 4). */
function videoTokens(width, height, frames) {
  return (width / 32) * (height / 32) * (1 + (frames - 1) / 4);
}

/** Is there room? `free` = free bytes of the disk, `have` = bytes of the files already in the folder. */
function diskOk(free, have) {
  const ok = Number.isFinite(free) && free + have >= MIN_FREE;
  return { ok, why: `${(free / 2 ** 30).toFixed(1)} GB free and ${(have / 2 ** 30).toFixed(1)} GB of the files already there; ${MIN_FREE / 2 ** 30} GB are needed (about 8.5 GB of files and the build of the tests)` };
}

/** Minutes the big clip may run: its own limit, and never past what is left of the job (so that the summary, the upload and the report still run). */
function clipBudget(minutes, elapsedMinutes, jobMinutes = JOB_MINUTES, reserve = RESERVE_MINUTES) {
  return Math.floor(Math.min(minutes - 2, jobMinutes - elapsedMinutes - reserve));
}

const NUM = "(-?(?:\\d+(?:\\.\\d+)?(?:e[+-]?\\d+)?|NaN|inf))";
const num = (s) => (s === "NaN" ? NaN : s === "inf" ? Infinity : s === "-inf" ? -Infinity : Number(s));

/** The arguments of cargo for one ignored test, alone, with what it prints shown. */
function cargoArgs(test) {
  return ["test", "--locked", test, "--", "--ignored", "--exact", "--nocapture", "--test-threads=1"];
}

/** libtest says it ran exactly one test and it passed (a wrong name runs none and still ends with 0). */
function ranOne(text) {
  return /test result: ok\. 1 passed; 0 failed;/.test(String(text));
}

/** The lines of `a75_real_wan_denoise_check`. */
function parseDenoise(text) {
  const t = String(text), out = { latent: null, text: null, sigmas: [] };
  let m = t.match(new RegExp(`latent of the known picture: (\\d+) values \\((\\d+) channels, (\\d+) x (\\d+)\\), rms ${NUM}`));
  if (m) out.latent = { values: +m[1], channels: +m[2], h: +m[3], w: +m[4], rms: num(m[5]) };
  m = t.match(/text: (\d+) tokens of (\d+) values/);
  if (m) out.text = { tokens: +m[1], dim: +m[2] };
  const line = new RegExp(`sigma ${NUM} \\(timestep ${NUM}\\): distance to the clean latent before ${NUM}, after one estimate ${NUM} \\(with the sign flipped ${NUM}\\); velocity rms ${NUM}, wanted ${NUM}, cosine between them ${NUM}(?:\\r?\\n\\s+per channel: cosine ${NUM} to ${NUM}; channels below 0\\.5: (\\d+))?`, "g");
  for (const s of t.matchAll(line)) {
    const [sigma, timestep, before, after, flipped, velocity, wanted, cosine] = s.slice(1, 9).map(num);
    out.sigmas.push({ sigma, timestep, before, after, flipped, velocity, wanted, cosine, channel_low: s[9] === undefined ? null : num(s[9]), channel_high: s[10] === undefined ? null : num(s[10]), channels_below_half: s[11] === undefined ? null : +s[11] });
  }
  return out;
}

/** How the numbers of one noise level read. A correct flow model brings the estimate much closer to the clean latent and points along noise - clean. */
function readSigma(s) {
  const closer = s.after < s.before, sign = s.after < s.flipped, along = s.cosine >= 0.5;
  const ok = closer && sign && along;
  const why = [];
  if (!closer) why.push("one estimate does not come closer to the clean latent");
  if (!sign) why.push("the flipped sign comes closer than the real one");
  if (!along) why.push("the velocity does not point along noise - clean (cosine under 0.5)");
  return { ok, closer, sign, along, ratio: s.before > 0 ? s.after / s.before : NaN, why };
}

/** The lines of `a72_real_wan_clip` (its own stage marks, the statistics of the frames, the files) and the latent line of BURITI_DIAG. */
function parseClip(text) {
  const t = String(text), out = { start: null, events: [], end: null, frames: [], round_trip: null, wrote: [], latent: null, panic: null };
  let m = t.match(new RegExp(`START (\\d+)x(\\d+) frames (\\d+) steps (\\d+) guidance ${NUM}`));
  if (m) out.start = { width: +m[1], height: +m[2], frames: +m[3], steps: +m[4], guidance: num(m[5]) };
  m = t.match(/CONDITION sampler ([a-z]+) first ([a-z]+)/);
  out.condition = m ? { sampler: m[1], first: m[2] } : null;
  for (const e of t.matchAll(/(\d+\.\d) s {2}([a-z]+) (\d+)\/(\d+) {2}\(the stage before, /g)) out.events.push({ at: +e[1], stage: e[2], step: +e[3], steps: +e[4] });
  m = t.match(/(\d+\.\d) s {2}END ok=(true|false)/);
  if (m) out.end = { at: +m[1], ok: m[2] === "true" };
  for (const f of t.matchAll(new RegExp(`frame (\\d+): mean ${NUM}, spread ${NUM}, red ${NUM}, green ${NUM}, blue ${NUM}`, "g"))) out.frames.push({ index: +f[1], mean: num(f[2]), spread: num(f[3]), red: num(f[4]), green: num(f[5]), blue: num(f[6]) });
  m = t.match(new RegExp(`mean absolute difference ${NUM} of 255 \\(red ${NUM}, green ${NUM}, blue ${NUM}\\)`));
  if (m) out.round_trip = { mean: num(m[1]), red: num(m[2]), green: num(m[3]), blue: num(m[4]) };
  for (const w of t.matchAll(/wrote (\d+) bytes \(([a-z/+.-]+)\)/g)) out.wrote.push({ bytes: +w[1], mime: w[2] });
  m = t.match(new RegExp(`\\[video\\] diag latent before the decoder: (\\d+) values, mean ${NUM}, spread ${NUM}; per channel: largest \\|mean\\| ${NUM}, spread ${NUM} to ${NUM}`));
  if (m) out.latent = { values: +m[1], mean: num(m[2]), spread: num(m[3]), channel_worst_mean: num(m[4]), channel_spread_low: num(m[5]), channel_spread_high: num(m[6]) };
  m = t.match(/panicked at [^\n]*\n([^\n]*)/);
  if (m) out.panic = m[1].trim().slice(0, 300);
  return out;
}

/** Seconds by stage from the marks of the clip test. A stage that did not end has null. */
function stageSeconds(c) {
  const first = (stage, pick) => { const e = c.events.filter((x) => x.stage === stage); return e.length ? pick(e) : null; };
  const text = first("text", (e) => e[0].at);
  const dit0 = first("dit", (e) => e[0].at);
  const ditN = first("dit", (e) => { const last = e[e.length - 1]; return last.step === last.steps ? last.at : null; });
  const ditDone = first("dit", (e) => e[e.length - 1].step);
  const steps = first("dit", (e) => e[0].steps);
  const end = c.end ? c.end.at : null;
  const diff = (a, b) => (a === null || b === null ? null : Math.round((b - a) * 10) / 10);
  const transformer = diff(dit0, ditN);
  return {
    text: text, // the text encoder opened, both prompts read
    open_transformer: diff(text, dit0), // with a first picture, also its encoding by the VAE
    transformer,
    per_step: transformer !== null && steps ? Math.round((transformer / steps) * 10) / 10 : null,
    steps_done: ditDone, steps,
    decoder: c.end && c.end.ok ? diff(ditN, end) : null,
    total: end,
  };
}

/** Frames of an animated WebP by its container alone (the ANMF chunks); 1 for a still picture, null when it is not a WebP. Nothing is decoded. */
function webpFrames(b) {
  if (!Buffer.isBuffer(b) || b.length < 12 || b.toString("latin1", 0, 4) !== "RIFF" || b.toString("latin1", 8, 12) !== "WEBP") return null;
  let n = 0, chunks = 0;
  for (let o = 12; o + 8 <= b.length; ) {
    const size = b.readUInt32LE(o + 4);
    if (o + 8 + size > b.length) return null;
    if (b.toString("latin1", o, o + 4) === "ANMF") n++;
    chunks++;
    o += 8 + size + (size & 1);
  }
  return chunks ? n || 1 : null;
}

/** Frames of an APNG by its container alone (the acTL chunk); 1 for a plain PNG, null when it is not a PNG. Nothing is decoded. */
function apngFrames(b) {
  if (!Buffer.isBuffer(b) || b.length < 8 || b.toString("latin1", 0, 8) !== "\x89PNG\r\n\x1a\n") return null;
  for (let o = 8; o + 12 <= b.length; ) {
    const size = b.readUInt32BE(o), id = b.toString("latin1", o + 4, o + 8);
    if (id === "acTL" && size >= 8 && o + 16 <= b.length) return b.readUInt32BE(o + 8);
    if (id === "IDAT" || id === "IEND") return 1;
    o += 12 + size;
  }
  return null;
}

const sha256 = (b) => crypto.createHash("sha256").update(b).digest("hex");

/** The clip files of a stage folder: name, bytes, SHA-256 and the frame count its container states. */
function clipFiles(folder) {
  if (!fs.existsSync(folder)) return [];
  return fs.readdirSync(folder).filter((n) => /^wan-.*\.(webp|png|mp4|bin)$/.test(n)).sort().map((name) => {
    const b = fs.readFileSync(path.join(folder, name));
    return { name, bytes: b.length, sha256: sha256(b), frames: name.endsWith(".webp") ? webpFrames(b) : name.endsWith(".png") ? apngFrames(b) : null };
  });
}

const sec = (v) => (v === null || v === undefined ? "not reached" : v + " s");

/** The lines of the denoise check. */
function renderDenoise(d) {
  const L = [];
  L.push(d.latent ? `latent of the known picture: ${d.latent.values} values (${d.latent.channels} channels, ${d.latent.h} x ${d.latent.w}), rms ${d.latent.rms}` : "the latent line was not printed (the VAE did not encode the picture?)");
  if (d.text) L.push(`text: ${d.text.tokens} tokens of ${d.text.dim} values`);
  if (!d.sigmas.length) L.push("NO forward of the transformer finished: no numbers");
  for (const s of d.sigmas) {
    const r = readSigma(s);
    L.push(`sigma ${s.sigma}: distance to the clean latent ${s.before} -> ${s.after} (${(100 * r.ratio).toFixed(0)}% of before; flipped sign ${s.flipped}); velocity rms ${s.velocity} against ${s.wanted} wanted; cosine ${s.cosine}` + (s.channel_low === null ? "" : `; per channel ${s.channel_low} to ${s.channel_high}, ${s.channels_below_half} below 0.5`));
    L.push(`  reading: ${r.ok ? "the transformer removes noise in the right direction at this level" : "SUSPECT: " + r.why.join("; ")}`);
  }
  if (d.sigmas.length) L.push("the reading is arithmetic, not a comparison with the reference implementation: 15 tokens per frame are far from the sizes the model was trained on, so a weak number here is a question, not a proved defect");
  return L;
}

/** The lines of one clip stage. `s` = stage.json, `c` = parseClip of its output, `files` = clipFiles, `lastMark` = the last line of video-marks.txt. */
function renderClip(name, s, c, files, lastMark) {
  const L = [];
  const firstWords = (f) => (!f ? "" : f === "scene" ? ", first frame = a scene the test draws (image-to-video)" : ", first frame = the known picture");
  const cond = s && s.condition ? `${s.condition.size}, ${s.condition.frames} frames, ${s.condition.steps} steps, guidance ${s.condition.guidance}${s.condition.sampler ? ", sampler " + s.condition.sampler : ""}${firstWords(s.condition.first)}` : "condition unknown";
  const tokens = c.start ? videoTokens(c.start.width, c.start.height, c.start.frames) : null;
  const state = !s ? "NOT RUN" : s.state !== "ended" ? "DID NOT END (the step or the job was stopped from outside)" : s.timed_out ? `STOPPED at its time limit of ${s.limit_minutes} minutes` : s.exit === 0 && s.ran_one ? "ran to the end" : `FAILED (exit ${s.exit})`;
  L.push(`${name}: ${state}; ${cond}${tokens ? `; ${tokens} video tokens` : ""}`);
  if (!s) return L;
  // what the test itself says it ran with (the sampler and the first picture): a variable that did not arrive shows here
  if (c.condition) L.push(`  the test ran with: sampler ${c.condition.sampler}, first picture ${c.condition.first}`);
  const t = stageSeconds(c);
  L.push(`  seconds: text ${sec(t.text)}; opening the transformer ${sec(t.open_transformer)}; transformer ${sec(t.transformer)}${t.per_step !== null ? ` (${t.per_step} s per step)` : t.steps ? ` (${t.steps_done} of ${t.steps} steps started)` : ""}; decoder ${sec(t.decoder)}; whole run ${sec(t.total)}; the step took ${s.seconds === undefined ? "?" : s.seconds} s with cargo`);
  if (c.latent) L.push(`  latent before the decoder: mean ${c.latent.mean}, spread ${c.latent.spread}; per channel the largest |mean| ${c.latent.channel_worst_mean}, spread ${c.latent.channel_spread_low} to ${c.latent.channel_spread_high} (the decoder was trained on a mean near 0 and a spread near 1)`);
  if (c.frames.length) {
    const sp = c.frames.map((f) => f.spread);
    L.push(`  frames: ${c.frames.length}; spread of the bytes ${Math.min(...sp)} to ${Math.max(...sp)} (under 2 = one flat colour); frame 0 mean ${c.frames[0].mean}, red ${c.frames[0].red}, green ${c.frames[0].green}, blue ${c.frames[0].blue}`);
  }
  if (c.round_trip) L.push(`  round trip of the known picture through the VAE (frame 0 against the input): mean absolute difference ${c.round_trip.mean} of 255 (red ${c.round_trip.red}, green ${c.round_trip.green}, blue ${c.round_trip.blue}); the development laptop measured 2.5`);
  for (const f of files) L.push(`  file ${f.name}: ${f.bytes} bytes, ${f.frames === null ? "frame count not readable from the container" : f.frames + " frames in the container"}, SHA-256 ${f.sha256}`);
  if (!files.length) L.push("  no clip file was written");
  if (c.panic) L.push("  the test stopped with: " + c.panic);
  if (s.state !== "ended" || s.timed_out || s.exit !== 0) L.push("  the last step mark on the disk: " + (lastMark || "none"));
  return L;
}

// ------------------------------------------------------------------------------------------------ the parts that touch the machine

const argv = process.argv.slice(2);
const arg = (n, d) => { const i = argv.indexOf("--" + n); return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1] : d; };
function notice(kind, title, text) { console.log(`::${kind} title=video ${title}::` + String(text).replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }
const readManifest = () => JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
const sizeOf = (p) => { try { return fs.statSync(p).size; } catch (_) { return 0; } };
const lastLine = (p) => { try { const l = fs.readFileSync(p, "utf8").trim().split(/\r?\n/); return l[l.length - 1].trim(); } catch (_) { return ""; } };

function freeBytes(dir) {
  if (typeof fs.statfsSync !== "function") throw new Error("this node cannot read the free space of a disk (fs.statfsSync): refused");
  const s = fs.statfsSync(dir);
  return Number(s.bavail) * Number(s.bsize);
}

function sha256File(file) {
  return new Promise((ok, bad) => {
    const h = crypto.createHash("sha256");
    fs.createReadStream(file, { highWaterMark: 4 << 20 }).on("data", (c) => h.update(c)).on("error", bad).on("end", () => ok(h.digest("hex")));
  });
}

async function fetchAll(dir) {
  const m = readManifest();
  const bad = manifestProblems(m);
  if (bad.length) throw new Error("the manifest cannot be used:\n" + bad.join("\n"));
  fs.mkdirSync(dir, { recursive: true });
  const have = m.files.reduce((n, f) => n + sizeOf(path.join(dir, f.name)) + sizeOf(path.join(dir, f.name + ".part")), 0);
  const room = diskOk(freeBytes(dir), have);
  console.log("disk: " + room.why);
  if (!room.ok) throw new Error("not enough room on the disk: " + room.why + ": refused, nothing was downloaded");
  for (const f of m.files) {
    const dest = path.join(dir, f.name), part = dest + ".part";
    if (sizeOf(dest) === f.size && (await sha256File(dest)) === f.sha256) { console.log(`${f.name}: already there, ${f.size} bytes, SHA-256 checked`); continue; }
    try { fs.unlinkSync(dest); } catch (_) { /* not there */ }
    const t0 = Date.now();
    for (let attempt = 1; attempt <= 3 && sizeOf(part) !== f.size; attempt++) {
      if (sizeOf(part) > f.size) fs.unlinkSync(part); // more than the manifest says: not a piece of the file
      // curl continues the piece that is on the disk; only https, also after a redirect; a stalled connection is dropped and tried again
      const r = spawnSync("curl", ["--fail", "--location", "--silent", "--show-error", "--proto", "=https", "--proto-redir", "=https", "--retry", "5", "--retry-delay", "10", "--retry-all-errors",
        "--connect-timeout", "30", "--speed-limit", "20000", "--speed-time", "120", "--continue-at", "-", "--user-agent", "buriti-ci", "--output", part, f.url],
        { stdio: "inherit", timeout: 30 * 60 * 1000 });
      console.log(`${f.name}: curl attempt ${attempt} ended with ${r.error ? r.error.message : "exit " + r.status}; ${sizeOf(part)} of ${f.size} bytes`);
    }
    const n = sizeOf(part);
    if (n !== f.size) throw new Error(`${f.name}: ${n} bytes, the manifest says ${f.size}: refused`);
    const h = await sha256File(part);
    if (h !== f.sha256) { fs.unlinkSync(part); throw new Error(`${f.name}: SHA-256 ${h}, the manifest says ${f.sha256}: refused and removed`); }
    fs.renameSync(part, dest);
    console.log(`${f.name}: ${f.size} bytes in ${Math.round((Date.now() - t0) / 1000)} s, size and SHA-256 checked`);
  }
  console.log(`fetched: the ${m.files.length} files of ${m.model}, ${m.files.reduce((n, f) => n + f.size, 0)} bytes, all checked`);
}

/** Runs one ignored test through cargo, in its own process group, with a time limit; what it prints goes to the log of the step and to output.log.
 *  `cmd` (program and arguments) exists for the node test, which puts a small script of its own in the place of cargo. */
function runTest(stage, test, dir, out, env, limitMinutes, condition, cmd) {
  return new Promise((resolve) => {
    const folder = path.join(out, stage);
    fs.mkdirSync(folder, { recursive: true });
    const marks = path.join(folder, "video-marks.txt"), state = path.join(folder, "stage.json");
    const full = { ...process.env };
    for (const k of WAN_KEYS) delete full[k];
    Object.assign(full, { BURITI_TEST_WAN_DIR: dir, BURITI_TEST_WAN_OUT: folder, BURITI_VIDEO_MARKS: marks, BURITI_DIAG: "1" }, env);
    const info = { stage, test, condition: condition || null, limit_minutes: limitMinutes, state: "started" };
    fs.writeFileSync(state, JSON.stringify(info));
    const log = fs.openSync(path.join(folder, "output.log"), "w");
    const t0 = Date.now();
    let text = "", timedOut = false;
    const group = process.platform !== "win32";
    const [program, args] = cmd || ["cargo", cargoArgs(test)];
    const ch = spawn(program, args, { env: full, stdio: ["ignore", "pipe", "pipe"], detached: group });
    const stop = () => { try { if (group) process.kill(-ch.pid, "SIGKILL"); else ch.kill(); } catch (_) { /* gone */ } };
    const take = (to) => (d) => { to.write(d); fs.writeSync(log, d); if (text.length < 16 << 20) text += d.toString("utf8"); };
    ch.stdout.on("data", take(process.stdout));
    ch.stderr.on("data", take(process.stderr));
    const limit = setTimeout(() => { timedOut = true; console.log(`[ci-video] ${stage}: the time limit of ${limitMinutes} minutes is over; stopping the test (our own process group)`); stop(); }, limitMinutes * 60000);
    const beat = setInterval(() => console.log(`[ci-video] ${stage}: ${Math.round((Date.now() - t0) / 60000)} minutes; the last step mark on the disk: ${lastLine(marks) || "none"}`), 10 * 60000);
    // a step that is stopped from outside must not leave the test running beside the next steps
    const onSignal = () => { stop(); process.exit(1); };
    process.once("SIGTERM", onSignal);
    process.once("SIGINT", onSignal);
    const done = (exit) => {
      clearTimeout(limit); clearInterval(beat);
      process.removeListener("SIGTERM", onSignal); process.removeListener("SIGINT", onSignal);
      try { fs.closeSync(log); } catch (_) { /* closed */ }
      Object.assign(info, { state: "ended", exit, timed_out: timedOut, seconds: Math.round((Date.now() - t0) / 1000), ran_one: ranOne(text) });
      fs.writeFileSync(state, JSON.stringify(info));
      resolve({ ...info, text, folder, last_mark: lastLine(marks) });
    };
    ch.on("error", (e) => { text += `could not start cargo: ${e.message}\n`; done(127); });
    ch.on("close", (code, sig) => done(code === null ? "signal-" + sig : code));
  });
}

async function denoise(dir, out) {
  const r = await runTest("denoise", TESTS.denoise, dir, out, {}, 40, { size: "160x96", frames: 1 });
  const d = parseDenoise(r.text);
  const lines = renderDenoise(d);
  const ok = r.exit === 0 && r.ran_one && d.sigmas.length > 0;
  if (!ok) lines.push(`the check did not finish: exit ${r.exit}${r.timed_out ? " (time limit)" : ""}${r.ran_one ? "" : "; libtest did not report one passed test"}; the last step mark on the disk: ${r.last_mark || "none"}`);
  console.log(["=== VIDEO-DENOISE BEGIN ===", ...lines, "=== VIDEO-DENOISE END ==="].join("\n"));
  notice(ok ? "notice" : "error", "denoise check", lines.join("\n"));
  if (!ok) process.exit(1);
}

async function clip(stage, dir, out, cond, limitMinutes) {
  const r = await runTest(stage, TESTS.clip, dir, out, clipEnv(cond), limitMinutes, cond);
  const lines = renderClip(stage, r, parseClip(r.text), clipFiles(r.folder), r.last_mark);
  const ok = r.exit === 0 && r.ran_one;
  console.log([`=== VIDEO-${stage.toUpperCase()} BEGIN ===`, ...lines, `=== VIDEO-${stage.toUpperCase()} END ===`].join("\n"));
  notice(ok ? "notice" : "error", stage, lines.join("\n"));
  if (!ok) process.exit(1);
}

function summary(out) {
  const L = [];
  let seen = 0;
  const optional = Object.values(EXTRA).map((x) => x.stage);
  for (const stage of STAGES) {
    const folder = path.join(out, stage);
    let s = null;
    try { s = JSON.parse(fs.readFileSync(path.join(folder, "stage.json"), "utf8")); } catch (_) { /* the stage did not start */ }
    if (!s && optional.includes(stage)) { L.push(`${stage}: not asked for, or not reached (an optional stage)`); continue; }
    const text = (() => { try { return fs.readFileSync(path.join(folder, "output.log"), "utf8"); } catch (_) { return ""; } })();
    if (s) seen++;
    if (stage === "denoise") {
      L.push(`denoise: ${!s ? "NOT RUN" : s.state !== "ended" ? "DID NOT END" : s.exit === 0 && s.ran_one ? "ran to the end in " + s.seconds + " s with cargo" : "FAILED (exit " + s.exit + ")"}`);
      if (s) L.push(...renderDenoise(parseDenoise(text)).map((l) => "  " + l));
      if (s && (s.state !== "ended" || s.exit !== 0)) L.push("  the last step mark on the disk: " + (lastLine(path.join(folder, "video-marks.txt")) || "none"));
    } else {
      L.push(...renderClip(stage, s, parseClip(text), clipFiles(folder), lastLine(path.join(folder, "video-marks.txt"))));
    }
  }
  L.push("what this does NOT say: whether a clip looks right. Open the uploaded folder and look; nothing here was compared with the reference implementation.");
  console.log(["=== VIDEO-SUMMARY BEGIN ===", ...L, "=== VIDEO-SUMMARY END ==="].join("\n"));
  notice(seen ? "notice" : "error", "summary", L.join("\n"));
  if (!seen) process.exit(1);
}

function inputsOf() {
  return checkInputs({ size: arg("size"), frames: arg("frames"), steps: arg("steps"), guidance: arg("guidance"), prompt: arg("prompt"), minutes: arg("minutes") });
}

// absent = the defaults (no optional stage), so that the command of before a76 still works
function extraOf() {
  return checkExtra({ extra: arg("extra", EXTRA_DEFAULTS.extra), minutes: arg("extra-minutes", EXTRA_DEFAULTS.minutes) });
}

/** Minutes of the job that are gone, from the file the first step wrote. */
function elapsedMinutes() {
  const started = Number(arg("job-start") ? lastLine(arg("job-start")) : NaN);
  return Number.isFinite(started) && started > 0 ? (Date.now() / 1000 - started) / 60 : 0;
}

function refuse(problems) {
  for (const p of problems) console.error("refused: " + p);
  notice("error", "inputs", problems.join("\n"));
  process.exit(1);
}

if (require.main === module) {
  const part = argv[0];
  const dir = arg("dir") ? path.resolve(arg("dir")) : null, out = arg("out") ? path.resolve(arg("out")) : null;
  (async () => {
    if (part === "matrix") {
      const line = "matrix=" + JSON.stringify(matrix({ x86: arg("x86") === "true", arm: arg("arm") === "true" }));
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, line + "\n");
      console.log(line);
    } else if (part === "check") {
      const bad = manifestProblems(readManifest());
      if (bad.length) { console.error(bad.join("\n")); process.exit(1); }
      console.log("tools/ci-video-manifest.json: ok");
    } else if (part === "inputs") {
      const c = inputsOf(), x = extraOf();
      if (!c.ok || !x.ok) refuse([...c.problems, ...x.problems]);
      const v = c.value;
      console.log(`optional stages: ${x.value.list.length ? x.value.list.map((w) => EXTRA[w].stage + " (" + EXTRA[w].what + ")").join("; ") + `; at most ${x.value.minutes} minutes each` : "none"}`);
      console.log(`inputs accepted: ${v.size}, ${v.frames} frames, ${v.steps} steps, guidance ${v.guidance}, at most ${v.minutes} minutes; ${videoTokens(v.width, v.height, v.frames)} video tokens, ${+v.guidance > 1 ? 2 : 1} forward(s) of the transformer per step; prompt ${show(v.prompt)}`);
    } else if (part === "fetch" && dir) {
      await fetchAll(dir);
    } else if (part === "denoise" && dir && out) {
      await denoise(dir, out);
    } else if (part === "clip_small" && dir && out) {
      await clip("clip_small", dir, out, { ...SMALL }, 40);
    } else if (part === "clip_bars" && dir && out) {
      await clip("clip_bars", dir, out, { ...SMALL, first: true }, 40);
    } else if (part === "clip" && dir && out) {
      const c = inputsOf();
      if (!c.ok) refuse(c.problems);
      const v = c.value;
      const elapsed = elapsedMinutes();
      const budget = clipBudget(v.minutes, elapsed);
      console.log(`[ci-video] clip: ${Math.round(elapsed)} minutes of the job are gone; the clip may run ${budget} minutes (its limit ${v.minutes}, the job ${JOB_MINUTES}, ${RESERVE_MINUTES} kept for the summary, the upload and the report)`);
      if (budget < 5) { notice("error", "clip", `not started: only ${budget} minutes are left of the job`); process.exit(1); }
      await clip("clip", dir, out, { size: v.size, frames: v.frames, steps: v.steps, guidance: v.guidance, prompt: v.prompt }, budget);
    } else if (Object.values(EXTRA).some((e) => e.stage === part) && dir && out) {
      const word = Object.keys(EXTRA).find((w) => EXTRA[w].stage === part);
      const x = extraOf();
      if (!x.ok) refuse(x.problems);
      if (!x.value.list.includes(word)) { console.log(`[ci-video] ${part}: not asked for (the input extra does not name ${word}); nothing was run`); return; }
      const elapsed = elapsedMinutes();
      const budget = clipBudget(x.value.minutes, elapsed);
      console.log(`[ci-video] ${part}: ${EXTRA[word].what}; ${Math.round(elapsed)} minutes of the job are gone; it may run ${budget} minutes (its limit ${x.value.minutes}, the job ${JOB_MINUTES}, ${RESERVE_MINUTES} kept for the summary, the upload and the report)`);
      if (budget < 5) { notice("error", part, `not started: only ${budget} minutes are left of the job`); process.exit(1); }
      await clip(part, dir, out, extraCondition(word), budget);
    } else if (part === "summary" && out) {
      summary(out);
    } else {
      console.error("usage: node tools/ci-video.js <matrix|check|inputs|fetch|denoise|clip_small|clip_bars|clip|clip_unipc|clip_steps50|clip_i2v|summary> [--dir <models>] [--out <folder>] ...");
      process.exit(2);
    }
  })().catch((e) => { notice("error", String(part), String(e.message || e)); console.error(String(e.stack || e)); process.exit(1); });
}

module.exports = { EXTRA, EXTRA_DEFAULTS, checkExtra, extraCondition, clipEnv, MANIFEST, MODEL, NEEDED, MIN_FREE, TESTS, SMALL, DEFAULTS, STAGES, JOB_MINUTES, RESERVE_MINUTES, WAN_KEYS, manifestProblems, catalogFiles, matrix, show, checkInputs, videoTokens, diskOk, clipBudget, ranOne, parseDenoise, readSigma, parseClip, stageSeconds, webpFrames, apngFrames, clipFiles, renderDenoise, renderClip, cargoArgs, runTest };
