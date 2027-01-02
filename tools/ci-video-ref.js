// The CI side of the comparison of Buriti's video engine with outside references (.github/workflows/compare-video-ref.yml):
//   A. the text encoder (umT5-XXL, two-way as the product runs it) against the `transformers` library on the official weights;
//   B. ONE forward of the transformer (Wan 2.2 TI2V-5B) against the official code of Wan-Video/Wan2.2 on the official weights.
// Third-party code (Python wheels, two source files of the official repository) runs ONLY in the throw-away machine of the workflow.
// Every download is listed with its size and SHA-256 in tools/ci-video-ref-manifest.json (the engine's own files in
// tools/ci-video-manifest.json); a group that still holds a FILL-IN is refused. The reference side is tools/ci-video-ref.py.
//
//   node tools/ci-video-ref.js check                                  the manifest is well formed; what is still to fill in (no network)
//   node tools/ci-video-ref.js inputs --size WxH --frames N --timesteps 1000,500 --text B --text-q8 B --one-way B --transformer B --lock B
//                                                                     the inputs checked; `required=` and `parts=` for $GITHUB_OUTPUT
//   node tools/ci-video-ref.js where  --candidates <dir,dir>          the candidate folder with the most free space, `dir=` for $GITHUB_OUTPUT
//   node tools/ci-video-ref.js venv   --dir <work>                    a virtual environment of the system Python (nothing installed)
//   node tools/ci-video-ref.js lock   --dir <work>                    what pip would install for the pinned libraries, each wheel downloaded and
//                                                                     hashed, and the SHA-256 of the two source files: printed, NOTHING installed or run
//   node tools/ci-video-ref.js apply-lock <text file>                 (on the developer machine) writes what a lock run printed into the manifest
//   node tools/ci-video-ref.js fetch  --group <name> --dir <work>     one group: engine_text, engine_dit, text_ref, text_q8, dit_ref, dit_src, wheels
//   node tools/ci-video-ref.js drop   --group <name> --dir <work>     removes the files of a group (the disk of the runner is small)
//   node tools/ci-video-ref.js install --dir <work>                   the checked wheels into the virtual environment, without any index
//   node tools/ci-video-ref.js python [--transformer true] --dir <work>   fetch wheels (and dit_src), then install: one phase of the report
//   node tools/ci-video-ref.js ours_text [--q8 true] [--one-way true] --dir <work>     the ignored test a75_real_umt5_dump
//   node tools/ci-video-ref.js ref_text  --dir <work>                 tools/ci-video-ref.py text
//   node tools/ci-video-ref.js cmp_text  [--q8 true] --dir <work>     token by token cosine, per prompt
//   node tools/ci-video-ref.js ours_dit  --dir <work> --size WxH --frames N --timesteps ..   the inputs written, then the ignored test a76_real_wan_forward_files
//   node tools/ci-video-ref.js ref_dit   --dir <work> --size WxH --frames N --timesteps ..   tools/ci-video-ref.py dit
//   node tools/ci-video-ref.js cmp_dit   --dir <work> --size WxH --frames N --timesteps ..   cosine and relative error, whole and per channel
//
// <work> holds: engine/ (text_encoder.gguf, dit.gguf), text_ref/, text_q8/, dit_ref/, src/wan/modules/, wheels/, venv/, out/.
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const { spawnSync } = require("child_process");
const V = require("./ci-video.js");

const MANIFEST = path.join(__dirname, "ci-video-ref-manifest.json");
const ENGINE_MANIFEST = path.join(__dirname, "ci-video-manifest.json");
const SCRIPT = path.join(__dirname, "ci-video-ref.py");
const FILL = "FILL-IN";
const GROUPS = ["text_ref", "text_q8", "dit_ref", "dit_src"];
const ENGINE_GROUPS = { engine_text: ["text_encoder.gguf"], engine_dit: ["dit.gguf"] };
// where a file may come from: model files, the official source at one commit, wheels
const HOSTS = {
  model: { "huggingface.co": /^\/[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+\/resolve\/[0-9a-f]{40}\/[A-Za-z0-9._/-]+$/ },
  source: { "raw.githubusercontent.com": /^\/Wan-Video\/Wan2\.2\/[0-9a-f]{40}\/wan\/modules\/[a-z0-9_]+\.py$/ },
  wheel: { "files.pythonhosted.org": /^\/packages\/[A-Za-z0-9._/%+-]+\.whl$/, "download.pytorch.org": /^\/whl\/[A-Za-z0-9._/%+-]+\.whl$/, "download-r2.pytorch.org": /^\/whl\/[A-Za-z0-9._/%+-]+\.whl$/ },
};
const TESTS = { text: "native::encoder::umt5_tests::a75_real_umt5_dump", dit: "videogen::real_tests::a76_real_wan_forward_files" };
// the four prompts of the laptop comparison with llama-server (the defaults of a75_real_umt5_dump without the empty one; a test keeps
// them equal to the Rust text); the fifth text is the product's default negative prompt, read from src/videogen/catalog.rs
const PROMPTS = ["a red ball rolling on green grass, sunny day", "A cat walks on the beach at sunset", "Um gato anda na praia ao p\u00f4r do sol.", "colour bars of a television test pattern with a red circle in the middle"];
const TEXT_DIM = 4096, LATENT_CHANNELS = 48, NOISE_SEED = 42;
// The limits that make a step red. They are NOT measured: nothing of this has run. A wrong operator gives a cosine far below them; what
// rounding of the Q4_K_M weights costs is exactly what the first run will say, and the limits should be tightened after it.
const TEXT_MIN_MEAN = 0.9, DIT_MIN_COS = 0.9;
const MARGIN = 2 * 2 ** 30;
const DEFAULTS = { size: "480x256", frames: "9", timesteps: "1000,500" };

// ------------------------------------------------------------------------------------------------ pure parts (tested)

const hex64 = (s) => typeof s === "string" && /^[0-9a-f]{64}$/.test(s);
const hex40 = (s) => typeof s === "string" && /^[0-9a-f]{40}$/.test(s);
const sha256 = (b) => crypto.createHash("sha256").update(b).digest("hex");
/** The id git gives a file: SHA-1 of `blob <bytes>\0` and the content. */
const gitBlobSha1 = (b) => crypto.createHash("sha1").update(Buffer.concat([Buffer.from(`blob ${b.length}\0`, "latin1"), b])).digest("hex");

/** Is `url` a plain https address of one of the allowed places of its kind? */
function urlOk(url, kind) {
  let u = null;
  try { u = new URL(url); } catch (_) { return false; }
  if (u.href !== url || u.protocol !== "https:" || u.username || u.password || u.search || u.hash || u.port) return false;
  const rule = HOSTS[kind] && HOSTS[kind][u.hostname];
  return !!rule && rule.test(u.pathname) && !u.pathname.includes("..");
}

/** The problems of the manifest that make it unusable whatever is asked (a FILL-IN is not one of them: see `pending`). */
function manifestProblems(m) {
  const bad = [];
  if (!m || typeof m !== "object" || !m.groups || typeof m.groups !== "object") return ["the manifest has no groups"];
  if (JSON.stringify(Object.keys(m.groups).sort()) !== JSON.stringify(GROUPS.slice().sort())) bad.push("the groups are not exactly " + GROUPS.join(", "));
  for (const g of GROUPS) {
    const grp = m.groups[g];
    if (!grp || !Array.isArray(grp.files) || !grp.files.length || typeof grp.folder !== "string" || !/^[a-z0-9_]+(\/[a-z0-9_]+)*$/.test(grp.folder)) { bad.push(g + ": no files or no safe folder"); continue; }
    const kind = g === "dit_src" ? "source" : "model";
    for (const f of grp.files) {
      const what = g + "/" + String(f && f.name);
      if (!f || typeof f.name !== "string" || !/^[A-Za-z0-9_][A-Za-z0-9._-]*$/.test(f.name)) { bad.push(what + ": unsafe name"); continue; }
      if (!Number.isInteger(f.size) || f.size <= 0) bad.push(what + ": no size");
      if (f.sha256 !== FILL && !hex64(f.sha256)) bad.push(what + ": the SHA-256 is neither a hash nor " + FILL);
      if (!urlOk(f.url, kind)) bad.push(what + ": the address is not a plain https address pinned to a commit on an allowed host");
      if (kind === "source" && !hex40(f.git_blob_sha1)) bad.push(what + ": no git blob SHA-1");
    }
    if (new Set(grp.files.map((f) => f && f.name)).size !== grp.files.length) bad.push(g + ": a name twice");
  }
  const p = m.python;
  if (!p || !Array.isArray(p.top) || !p.top.length || !Array.isArray(p.wheels)) return bad.concat("the manifest has no python section");
  for (const t of p.top) if (typeof t !== "string" || !/^[A-Za-z0-9_-]+==[0-9][0-9A-Za-z.+]*$/.test(t)) bad.push("python: not an exact version: " + String(t));
  for (const k of ["index", "extra_index"]) if (typeof p[k] !== "string" || !/^https:\/\/(pypi\.org\/simple|download\.pytorch\.org\/whl\/cpu)$/.test(p[k])) bad.push("python: " + k + " is not one of the two known indexes");
  if (p.version !== FILL && !/^3\.\d{1,2}$/.test(String(p.version))) bad.push("python: the version is neither 3.x nor " + FILL);
  for (const w of p.wheels) {
    const what = "wheel " + String(w && w.name);
    if (!w || typeof w.name !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._+-]*\.whl$/.test(w.name)) { bad.push(what + ": unsafe name"); continue; }
    if (!Number.isInteger(w.size) || w.size <= 0 || !hex64(w.sha256)) bad.push(what + ": no size or no SHA-256");
    if (!urlOk(w.url, "wheel") || wheelName(w.url) !== w.name) bad.push(what + ": the address is not a wheel of an allowed host with this name");
  }
  if (new Set(p.wheels.map((w) => w && w.name)).size !== p.wheels.length) bad.push("python: a wheel twice");
  return bad;
}

/** The file name of a wheel address (pip needs the real name, with its `+`). */
function wheelName(url) {
  try { return decodeURIComponent(new URL(url).pathname.split("/").pop()); } catch (_) { return null; }
}

/** What is still to fill in before `group` (a group name, or "wheels") can be fetched. Empty = ready. */
function pending(m, group) {
  if (group === "wheels") {
    const out = [];
    if (m.python.version === FILL) out.push("python.version is " + FILL);
    if (!m.python.wheels.length) out.push("python.wheels is empty");
    return out.length ? out.concat("run the workflow once with the box `lock` ticked and apply what it prints (node tools/ci-video-ref.js apply-lock <file>)") : out;
  }
  if (!m.groups[group]) return ["no such group: " + group];
  return m.groups[group].files.filter((f) => f.sha256 === FILL).map((f) => `${group}/${f.name}: the SHA-256 is ${FILL}`);
}

/** The files of an engine group, from the manifest of validate-video (which a test keeps equal to the catalog). */
function engineFiles(engineManifest, group) {
  const names = ENGINE_GROUPS[group];
  if (!names) return null;
  const bad = V.manifestProblems(engineManifest);
  if (bad.length) throw new Error("tools/ci-video-manifest.json cannot be used:\n" + bad.join("\n"));
  return names.map((n) => engineManifest.files.find((f) => f.name === n));
}

/** The product's default negative prompt, read from the Rust text of src/videogen/catalog.rs. */
function negativePrompt(catalogSrc) {
  const m = String(catalogSrc).match(/pub const WAN_DEFAULT_NEGATIVE: &str = "([^"\\]+)";/);
  return m ? m[1] : null;
}

/** The texts of the comparison: the four prompts and the negative prompt. */
function texts(catalogSrc) {
  const neg = negativePrompt(catalogSrc);
  if (!neg) throw new Error("WAN_DEFAULT_NEGATIVE was not found in src/videogen/catalog.rs");
  return PROMPTS.concat(neg);
}

/** The jobs of the reference: every text two-way; with `oneWay` every text one-way as well, and the first three tokens of text 0
 *  one-way (`one-0-prefix`), which proves that the mask of the reference really is one-way. `rows` = the rows of the engine's dump. */
function refJobs(rows, oneWay) {
  const jobs = rows.map((r, i) => ({ name: "two-" + i, ids: r.ids.slice(0, r.len), one_way: false }));
  if (oneWay) {
    rows.forEach((r, i) => jobs.push({ name: "one-" + i, ids: r.ids.slice(0, r.len), one_way: true }));
    if (rows[0].len > 3) jobs.push({ name: "one-0-prefix", ids: rows[0].ids.slice(0, 3), one_way: true });
  }
  return { dim: rows[0].dim, jobs };
}

/** The dump of a75_real_umt5_dump checked: { repack, rows: [{ text, ids, len, dim, hidden: Float32Array }] }. */
function readDump(json, wantTexts) {
  const d = typeof json === "string" ? JSON.parse(json) : json;
  if (!d || !Array.isArray(d.rows) || !d.rows.length) throw new Error("the dump of the engine has no rows");
  if (wantTexts && JSON.stringify(d.rows.map((r) => r.text)) !== JSON.stringify(wantTexts)) throw new Error("the dump of the engine is not of the texts that were asked for");
  return {
    repack: d.repack,
    rows: d.rows.map((r, i) => {
      if (!Number.isInteger(r.len) || r.len <= 0 || !Number.isInteger(r.dim) || r.dim <= 0 || !Array.isArray(r.ids) || r.ids.length < r.len || !Array.isArray(r.hidden) || r.hidden.length !== r.len * r.dim) throw new Error(`row ${i} of the dump of the engine has the wrong shape`);
      return { text: r.text, ids: r.ids, len: r.len, dim: r.dim, hidden: Float32Array.from(r.hidden) };
    }),
  };
}

/** Little-endian f32 bytes of a Float32Array (whatever the byte order of this machine). */
function f32ToBytes(a) {
  const b = Buffer.alloc(a.length * 4);
  for (let i = 0; i < a.length; i++) b.writeFloatLE(a[i], i * 4);
  return b;
}

/** A Float32Array from little-endian f32 bytes; `count` (when given) is the number of values the file must hold. */
function bytesToF32(b, count) {
  if (b.length % 4 !== 0) throw new Error(`${b.length} bytes are not whole f32 values`);
  if (count !== undefined && b.length !== count * 4) throw new Error(`${b.length / 4} values, ${count} expected`);
  const a = new Float32Array(b.length / 4);
  for (let i = 0; i < a.length; i++) a[i] = b.readFloatLE(i * 4);
  return a;
}

/** `n` standard normal values from a seed (mulberry32 and Box-Muller): the fixed latent of the transformer comparison. Both sides read
 *  the same file, so the generator only has to be fixed, not equal to anybody else's. */
function noise(n, seed) {
  let s = seed >>> 0;
  const next = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(next(), 1e-12), v = next(), r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

/** Cosine, relative error (rms of the difference over the rms of `b`) and the two rms of a[from..to) against b[from..to). `b` is the reference. */
function pair(a, b, from = 0, to = a.length) {
  let ab = 0, aa = 0, bb = 0, dd = 0;
  for (let i = from; i < to; i++) { const x = a[i], y = b[i], d = x - y; ab += x * y; aa += x * x; bb += y * y; dd += d * d; }
  const n = Math.max(1, to - from);
  return { cosine: aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : NaN, rel: bb > 0 ? Math.sqrt(dd / bb) : NaN, rms_a: Math.sqrt(aa / n), rms_b: Math.sqrt(bb / n) };
}

/** Row by row (`rows` rows of `dim` values): the cosine of every row, their mean, the lowest and where, and the whole as one vector. */
function compareRows(a, b, rows, dim) {
  if (a.length !== rows * dim || b.length !== rows * dim) throw new Error(`the two sides have ${a.length} and ${b.length} values, ${rows} rows of ${dim} expected`);
  const cos = [];
  for (let r = 0; r < rows; r++) cos.push(pair(a, b, r * dim, (r + 1) * dim).cosine);
  const min = Math.min(...cos);
  return { rows, cosines: cos, mean: cos.reduce((x, y) => x + y, 0) / rows, min, min_at: cos.indexOf(min), whole: pair(a, b) };
}

/** Channel by channel of a latent [C][F][H][W] and frame by frame: the transformer comparison. */
function compareLatent(a, b, dims) {
  const [c, f, h, w] = dims, per = f * h * w;
  if (a.length !== c * per || b.length !== c * per) throw new Error(`the two sides have ${a.length} and ${b.length} values, ${c * per} expected`);
  const channels = [];
  for (let ch = 0; ch < c; ch++) channels.push(pair(a, b, ch * per, (ch + 1) * per));
  const frames = [];
  for (let fr = 0; fr < f; fr++) {
    // the values of one latent frame are not contiguous: gather them
    const x = new Float32Array(c * h * w), y = new Float32Array(c * h * w);
    for (let ch = 0; ch < c; ch++) { const o = (ch * f + fr) * h * w; x.set(a.subarray(o, o + h * w), ch * h * w); y.set(b.subarray(o, o + h * w), ch * h * w); }
    frames.push(pair(x, y));
  }
  return { whole: pair(a, b), channels, frames };
}

const r3 = (x) => (Number.isFinite(x) ? x.toFixed(3) : String(x));
const r4 = (x) => (Number.isFinite(x) ? x.toFixed(4) : String(x));

/** The lines of one text against the reference. `label` says which pair; `ids` are the token ids (the lowest row is named by its id). */
function renderRows(label, text, ids, c) {
  const shown = text.length > 60 ? text.slice(0, 57) + "..." : text;
  const L = [`${label} ${JSON.stringify(shown)}: ${c.rows} tokens; cosine per token mean ${r4(c.mean)}, lowest ${r4(c.min)} at token ${c.min_at} (id ${ids[c.min_at]}); whole text cosine ${r4(c.whole.cosine)}, relative error ${r3(c.whole.rel)}, rms ${r3(c.whole.rms_a)} against ${r3(c.whole.rms_b)}`];
  if (c.rows <= 24) L.push("  per token: " + c.cosines.map(r3).join(" "));
  else L.push(`  tokens under 0.99: ${c.cosines.filter((x) => !(x >= 0.99)).length}; under 0.9: ${c.cosines.filter((x) => !(x >= 0.9)).length}; under 0.5: ${c.cosines.filter((x) => !(x >= 0.5)).length}`);
  return L;
}

/** Does a two-way text pass? The mean cosine per token must reach the limit and every value must be a number. */
function textOk(c) {
  return c.cosines.every(Number.isFinite) && c.mean >= TEXT_MIN_MEAN;
}

/** The lines of one forward of the transformer against the reference. */
function renderLatent(timestep, c) {
  const cs = c.channels.map((x) => x.cosine), rel = c.channels.map((x) => x.rel);
  const low = cs.map((x, i) => [x, i]).filter(([x]) => !(x >= DIT_MIN_COS)).map(([x, i]) => `${i} (${r3(x)})`);
  return [
    `timestep ${timestep}: cosine ${r4(c.whole.cosine)}, relative error ${r3(c.whole.rel)}, velocity rms ${r4(c.whole.rms_a)} (ours) against ${r4(c.whole.rms_b)} (reference)`,
    `  per channel: cosine ${r3(Math.min(...cs))} to ${r3(Math.max(...cs))}, relative error ${r3(Math.min(...rel))} to ${r3(Math.max(...rel))}; channels under ${DIT_MIN_COS}: ${low.length ? low.join(", ") : "none"}`,
    `  per latent frame: cosine ${c.frames.map((x) => r3(x.cosine)).join(" ")}`,
  ];
}

function latentOk(c) {
  return Number.isFinite(c.whole.cosine) && c.whole.cosine >= DIT_MIN_COS;
}

/** The latent shape [C, F, H, W] of a clip size, as PipeSpec::WAN22_5B.dims gives it. */
function latentDims(width, height, frames) {
  return [LATENT_CHANNELS, 1 + (frames - 1) / 4, height / 16, width / 16];
}

/** The inputs of the workflow checked (size and frames by the rules of validate-video). Nothing is repaired. */
function checkInputs(o) {
  const base = V.checkInputs({ size: o.size, frames: o.frames, steps: "1", guidance: "1", prompt: "x", minutes: "10" });
  const bad = base.problems.slice(), v = {};
  if (base.ok) Object.assign(v, { size: base.value.size, width: base.value.width, height: base.value.height, frames: base.value.frames });
  const t = String(o.timesteps === undefined ? "" : o.timesteps);
  if (!/^[1-9]\d{0,3}(,[1-9]\d{0,3}){0,3}$/.test(t) || t.split(",").some((x) => +x > 1000)) bad.push("timesteps must be one to four whole numbers from 1 to 1000, separated by commas: " + V.show(o.timesteps));
  else v.timesteps = t.split(",").map(Number);
  for (const k of ["text", "text_q8", "one_way", "transformer", "lock"]) {
    if (o[k] !== "true" && o[k] !== "false") bad.push(`the box ${k} must be true or false: ` + V.show(o[k]));
    else v[k] = o[k] === "true";
  }
  if (!bad.length && !v.lock && !v.text && !v.transformer && !v.text_q8) bad.push("nothing to do: tick text, text_q8, transformer or lock");
  return { ok: bad.length === 0, problems: bad, value: bad.length ? null : v };
}

/** The phases of the report that must be green for the boxes that are ticked. */
function requiredPhases(v) {
  if (v.lock) return ["lock"];
  const p = ["fetch_engine", "build_tests", "ours_text"]; // the transformer takes its text from the engine's text encoder
  const py = v.text || v.text_q8 || v.transformer;
  if (py) p.push("python");
  if (v.text || v.text_q8) p.push("fetch_text_ref", "ref_text");
  if (v.text) p.push("cmp_text");
  if (v.text_q8) p.push("fetch_text_q8", "ours_text_q8", "cmp_text_q8");
  if (v.transformer) p.push("ours_dit", "fetch_dit_ref", "ref_dit", "cmp_dit");
  return p;
}

/** Bytes the runner must hold at the worst moment, for the boxes that are ticked (the groups are dropped after use). */
function diskNeed(m, engine, v) {
  const sum = (files) => files.reduce((n, f) => n + f.size, 0);
  const eng = sum(engine.files.filter((f) => f.name === "text_encoder.gguf" || (v.transformer && f.name === "dit.gguf")));
  const peaks = [0];
  if (v.text || v.text_q8) peaks.push(sum(m.groups.text_ref.files) + (v.text_q8 ? sum(m.groups.text_q8.files) : 0));
  if (v.transformer) peaks.push(sum(m.groups.dit_ref.files));
  return eng + Math.max(...peaks) + 8 * 2 ** 30; // the build of the tests, the wheels and the virtual environment
}

/** The wheels of a pip report (`pip install --dry-run --report`): [{ name, url, sha256 }]. Anything that is not a wheel of an allowed host is an error. */
function wheelsOfReport(report) {
  const r = typeof report === "string" ? JSON.parse(report) : report;
  if (!r || !Array.isArray(r.install) || !r.install.length) throw new Error("the pip report lists nothing to install");
  return r.install.map((it) => {
    const info = it.download_info || {}, arch = info.archive_info || {};
    const h = (arch.hashes && arch.hashes.sha256) || (typeof arch.hash === "string" && arch.hash.startsWith("sha256=") ? arch.hash.slice(7) : null);
    const what = (it.metadata && it.metadata.name) || String(info.url);
    if (!urlOk(info.url, "wheel")) throw new Error(`${what}: pip would fetch ${V.show(info.url)}, which is not a wheel of an allowed host`);
    if (!hex64(h)) throw new Error(`${what}: the pip report has no SHA-256`);
    return { name: wheelName(info.url), url: info.url, sha256: h };
  }).sort((a, b) => (a.name < b.name ? -1 : 1));
}

/** The lines a lock run prints. `%` of an address is written `~` (a notice of GitHub has its own meaning for `%`). */
function lockLines(lock) {
  const L = [`python ${lock.python}`];
  for (const w of lock.wheels) {
    if (w.url.includes("~")) throw new Error("a wheel address with a ~ cannot be printed: " + w.url);
    L.push(`wheel ${w.sha256} ${w.size} ${w.url.replace(/%/g, "~")}`);
  }
  for (const s of lock.sources) L.push(`source ${s.name} ${s.sha256}`);
  return L;
}

/** What a lock run printed, read back from any text that holds its lines (a log, pasted notices). */
function parseLock(text) {
  const t = String(text), lock = { python: null, wheels: [], sources: [] };
  const py = [...t.matchAll(/python (3\.\d{1,2})(?![\d.])/g)].map((m) => m[1]);
  if (py.length) lock.python = py[0];
  if (new Set(py).size > 1) throw new Error("the text names more than one Python version");
  const seen = new Set();
  for (const m of t.matchAll(/wheel ([0-9a-f]{64}) (\d+) (https:\/\/[A-Za-z0-9._\/~+-]+\.whl)/g)) {
    const url = m[3].replace(/~/g, "%");
    if (seen.has(url)) continue;
    seen.add(url);
    lock.wheels.push({ name: wheelName(url), url, size: Number(m[2]), sha256: m[1] });
  }
  const src = new Map();
  for (const m of t.matchAll(/source ([a-z0-9_]+\.py) ([0-9a-f]{64})/g)) src.set(m[1], m[2]);
  lock.sources = [...src].map(([name, h]) => ({ name, sha256: h }));
  return lock;
}

/** The manifest with a lock written in. Refuses a lock that is not complete or does not make a usable manifest. */
function applyLock(m, lock) {
  const out = JSON.parse(JSON.stringify(m));
  if (!lock.python || !lock.wheels.length) throw new Error("the text holds no `python 3.x` line or no `wheel` line");
  out.python.version = lock.python;
  out.python.wheels = lock.wheels.slice().sort((a, b) => (a.name < b.name ? -1 : 1));
  for (const f of out.groups.dit_src.files) {
    const s = lock.sources.find((x) => x.name === f.name);
    if (!s) throw new Error(`the text holds no \`source ${f.name}\` line`);
    f.sha256 = s.sha256;
  }
  for (const top of out.python.top) {
    const [name, version] = top.split("==");
    const want = (name.replace(/-/g, "_") + "-" + version).toLowerCase();
    if (!out.python.wheels.some((w) => w.name.toLowerCase().startsWith(want + "-"))) throw new Error(`the lock has no wheel of ${top}`);
  }
  const bad = manifestProblems(out);
  if (bad.length) throw new Error("the lock does not make a usable manifest:\n" + bad.join("\n"));
  return out;
}

/** Text cut into pieces of at most `max` characters at line ends (one notice of GitHub each). */
function chunks(lines, max = 3000) {
  const out = [];
  let cur = [];
  for (const l of lines) {
    if (cur.length && cur.join("\n").length + 1 + l.length > max) { out.push(cur); cur = []; }
    cur.push(l);
  }
  if (cur.length) out.push(cur);
  return out;
}

// ------------------------------------------------------------------------------------------------ the parts that touch the machine

const argv = process.argv.slice(2);
const arg = (n, d) => { const i = argv.indexOf("--" + n); return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1] : d; };
function notice(kind, title, text) { console.log(`::${kind} title=video-ref ${title}::` + String(text).replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }
function block(name, lines, ok) {
  console.log([`=== VIDEO-REF-${name.toUpperCase()} BEGIN ===`, ...lines, `=== VIDEO-REF-${name.toUpperCase()} END ===`].join("\n"));
  notice(ok ? "notice" : "error", name, lines.join("\n"));
}
const readJson = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const readManifest = () => readJson(MANIFEST);
const sizeOf = (p) => { try { return fs.statSync(p).size; } catch (_) { return 0; } };
const repoText = (rel) => fs.readFileSync(path.join(__dirname, "..", rel), "utf8");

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

function curl(url, dest, minutes) {
  // only https, also after a redirect; a piece on the disk is continued; a stalled connection is dropped and tried again
  return spawnSync("curl", ["--fail", "--location", "--silent", "--show-error", "--proto", "=https", "--proto-redir", "=https", "--retry", "5", "--retry-delay", "10", "--retry-all-errors",
    "--connect-timeout", "30", "--speed-limit", "20000", "--speed-time", "120", "--continue-at", "-", "--user-agent", "buriti-ci", "--output", dest, url], { stdio: "inherit", timeout: minutes * 60000 });
}

/** The folder of a group inside the work folder, and its files. */
function groupOf(m, group, dir) {
  if (ENGINE_GROUPS[group]) return { folder: path.join(dir, "engine"), files: engineFiles(readJson(ENGINE_MANIFEST), group) };
  if (group === "wheels") return { folder: path.join(dir, "wheels"), files: m.python.wheels };
  if (!m.groups[group]) throw new Error("no such group: " + group);
  return { folder: path.join(dir, ...m.groups[group].folder.split("/")), files: m.groups[group].files };
}

async function fetchGroup(group, dir) {
  const m = readManifest();
  const bad = manifestProblems(m);
  if (bad.length) throw new Error("the manifest cannot be used:\n" + bad.join("\n"));
  if (!ENGINE_GROUPS[group]) {
    const wait = pending(m, group);
    if (wait.length) throw new Error(`the group ${group} cannot be fetched yet:\n` + wait.join("\n"));
  }
  const { folder, files } = groupOf(m, group, dir);
  fs.mkdirSync(folder, { recursive: true });
  const missing = files.reduce((n, f) => n + Math.max(0, f.size - sizeOf(path.join(folder, f.name)) - sizeOf(path.join(folder, f.name + ".part"))), 0);
  const free = freeBytes(folder);
  console.log(`disk: ${(free / 2 ** 30).toFixed(1)} GB free, ${(missing / 2 ** 30).toFixed(1)} GB still to fetch for ${group}`);
  if (free < missing + MARGIN) throw new Error(`not enough room on the disk for ${group}: ${(free / 2 ** 30).toFixed(1)} GB free, ${((missing + MARGIN) / 2 ** 30).toFixed(1)} GB needed: refused, nothing was downloaded`);
  for (const f of files) {
    const dest = path.join(folder, f.name), part = dest + ".part";
    if (sizeOf(dest) === f.size && (await sha256File(dest)) === f.sha256) { console.log(`${f.name}: already there, ${f.size} bytes, SHA-256 checked`); continue; }
    try { fs.unlinkSync(dest); } catch (_) { /* not there */ }
    const t0 = Date.now();
    for (let attempt = 1; attempt <= 3 && sizeOf(part) !== f.size; attempt++) {
      if (sizeOf(part) > f.size) fs.unlinkSync(part);
      const r = curl(f.url, part, 40);
      console.log(`${f.name}: curl attempt ${attempt} ended with ${r.error ? r.error.message : "exit " + r.status}; ${sizeOf(part)} of ${f.size} bytes`);
    }
    if (sizeOf(part) !== f.size) throw new Error(`${f.name}: ${sizeOf(part)} bytes, the manifest says ${f.size}: refused`);
    const h = await sha256File(part);
    if (h !== f.sha256) { fs.unlinkSync(part); throw new Error(`${f.name}: SHA-256 ${h}, the manifest says ${f.sha256}: refused and removed`); }
    if (f.git_blob_sha1 && gitBlobSha1(fs.readFileSync(part)) !== f.git_blob_sha1) { fs.unlinkSync(part); throw new Error(`${f.name}: the git blob SHA-1 is not the one of the manifest: refused and removed`); }
    fs.renameSync(part, dest);
    console.log(`${f.name}: ${f.size} bytes in ${Math.round((Date.now() - t0) / 1000)} s, size and SHA-256 checked`);
  }
  console.log(`fetched: ${group}, ${files.length} file(s), ${files.reduce((n, f) => n + f.size, 0)} bytes, all checked`);
}

function dropGroup(group, dir) {
  const { folder, files } = groupOf(readManifest(), group, dir);
  for (const f of files) for (const p of [path.join(folder, f.name), path.join(folder, f.name + ".part")]) { try { fs.unlinkSync(p); console.log("removed " + p); } catch (_) { /* not there */ } }
  console.log(`disk: ${(freeBytes(dir) / 2 ** 30).toFixed(1)} GB free after dropping ${group}`);
}

const venvPython = (dir) => path.join(dir, "venv", "bin", "python");

function run(program, args, minutes, what) {
  const r = spawnSync(program, args, { stdio: "inherit", timeout: minutes * 60000 });
  if (r.error || r.status !== 0) throw new Error(`${what}: ${r.error ? r.error.message : "exit " + r.status}`);
}

function pythonVersion(py) {
  const r = spawnSync(py, ["-I", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], { encoding: "utf8", timeout: 60000 });
  if (r.status !== 0) throw new Error("the Python of the virtual environment did not start");
  return r.stdout.trim();
}

function venv(dir) {
  fs.mkdirSync(dir, { recursive: true });
  if (!fs.existsSync(venvPython(dir))) run("python3", ["-I", "-m", "venv", path.join(dir, "venv")], 5, "python3 -m venv");
  console.log("virtual environment: Python " + pythonVersion(venvPython(dir)));
}

/** The lock run: pip resolves the pinned libraries WITHOUT installing (a report), every wheel of the report is downloaded and hashed, the
 *  two source files are downloaded and checked by size and git blob SHA-1. Nothing is installed, imported or started. */
async function lock(dir) {
  const m = readManifest();
  const bad = manifestProblems(m);
  if (bad.length) throw new Error("the manifest cannot be used:\n" + bad.join("\n"));
  venv(dir);
  const py = venvPython(dir), report = path.join(dir, "pip-report.json");
  run(py, ["-I", "-m", "pip", "install", "--dry-run", "--ignore-installed", "--only-binary", ":all:", "--disable-pip-version-check", "--no-cache-dir", "--quiet",
    "--index-url", m.python.index, "--extra-index-url", m.python.extra_index, "--report", report, ...m.python.top], 20, "pip --dry-run --report");
  const wheels = wheelsOfReport(fs.readFileSync(report, "utf8"));
  const folder = path.join(dir, "wheels");
  fs.mkdirSync(folder, { recursive: true });
  for (const w of wheels) {
    const dest = path.join(folder, w.name);
    try { fs.unlinkSync(dest); } catch (_) { /* not there */ }
    const r = curl(w.url, dest, 20);
    if (r.error || r.status !== 0) throw new Error(`${w.name}: curl ${r.error ? r.error.message : "exit " + r.status}`);
    const h = await sha256File(dest);
    if (h !== w.sha256) throw new Error(`${w.name}: the file has SHA-256 ${h}, the index said ${w.sha256}: refused`);
    w.size = sizeOf(dest);
  }
  const sources = [];
  const src = groupOf(m, "dit_src", dir);
  fs.mkdirSync(src.folder, { recursive: true });
  for (const f of src.files) {
    const dest = path.join(src.folder, f.name + ".lock");
    try { fs.unlinkSync(dest); } catch (_) { /* not there */ }
    const r = curl(f.url, dest, 5);
    if (r.error || r.status !== 0) throw new Error(`${f.name}: curl ${r.error ? r.error.message : "exit " + r.status}`);
    const b = fs.readFileSync(dest);
    fs.unlinkSync(dest);
    if (b.length !== f.size || gitBlobSha1(b) !== f.git_blob_sha1) throw new Error(`${f.name}: ${b.length} bytes with git blob SHA-1 ${gitBlobSha1(b)}; the manifest says ${f.size} and ${f.git_blob_sha1}: refused`);
    sources.push({ name: f.name, sha256: sha256(b) });
  }
  const lines = lockLines({ python: pythonVersion(py), wheels, sources });
  console.log(["=== VIDEO-REF-LOCK BEGIN ===", ...lines, "=== VIDEO-REF-LOCK END ==="].join("\n"));
  const parts = chunks(lines);
  parts.forEach((p, i) => notice("notice", `lock ${i + 1} of ${parts.length}`, p.join("\n")));
  notice("notice", "lock", `${wheels.length} wheels (${(wheels.reduce((n, w) => n + w.size, 0) / 2 ** 20).toFixed(0)} MB) and ${sources.length} source files hashed; nothing was installed or run. Paste the lock notices into a text file and run: node tools/ci-video-ref.js apply-lock <file>`);
}

function install(dir) {
  const m = readManifest();
  const wait = pending(m, "wheels");
  if (wait.length) throw new Error("the wheels are not pinned yet:\n" + wait.join("\n"));
  venv(dir);
  const py = venvPython(dir), have = pythonVersion(py);
  if (have !== m.python.version) throw new Error(`this runner has Python ${have}; the wheels were pinned for Python ${m.python.version}: run the lock again`);
  const folder = path.join(dir, "wheels");
  for (const w of m.python.wheels) if (sizeOf(path.join(folder, w.name)) !== w.size) throw new Error(`the wheel ${w.name} was not fetched`);
  // no index and no dependency resolution: exactly the files that were checked
  run(py, ["-I", "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check", "--no-cache-dir", "--quiet", ...m.python.wheels.map((w) => path.join(folder, w.name))], 20, "pip install of the checked wheels");
  console.log(`installed ${m.python.wheels.length} checked wheels, without any index`);
}

const outDir = (dir, ...more) => path.join(dir, "out", ...more);
const dumpFile = (dir, which) => outDir(dir, "text", `ours-${which}.json`);

async function oursText(dir, q8, oneWay) {
  const all = texts(repoText("src/videogen/catalog.rs"));
  const file = q8 ? path.join(groupOf(readManifest(), "text_q8", dir).folder, "text_encoder_q8.gguf") : path.join(dir, "engine", "text_encoder.gguf");
  if (!fs.existsSync(file)) throw new Error("the text encoder file was not fetched: " + file);
  fs.mkdirSync(outDir(dir, "text"), { recursive: true });
  const runs = q8 ? [["q8", {}]] : [["two", {}]].concat(oneWay ? [["one", { BURITI_PLANT_A23_UMT5: "9" }]] : []);
  const lines = [];
  let ok = true;
  for (const [which, extra] of runs) {
    const dump = dumpFile(dir, which);
    try { fs.unlinkSync(dump); } catch (_) { /* not there */ }
    // no repack: what the video engine does. The one-way run is the measuring switch 9 of BURITI_PLANT_A23_UMT5 (tests only).
    const r = await V.runTest("ours_text_" + which, TESTS.text, path.join(dir, "engine"), outDir(dir), { BURITI_UMT5_FILE: file, BURITI_UMT5_DUMP: dump, BURITI_UMT5_TEXTS: JSON.stringify(all), BURITI_UMT5_REPACK: "0", BURITI_PLANT_A23_UMT5: "0", ...extra }, 40, null);
    let rows = null;
    try { rows = readDump(fs.readFileSync(dump, "utf8"), all).rows; } catch (e) { lines.push(`${which}: no usable dump (${e.message})`); }
    if (r.exit !== 0 || !r.ran_one || !rows) { ok = false; lines.push(`${which}: the test did not finish: exit ${r.exit}${r.timed_out ? " (time limit)" : ""}${r.ran_one ? "" : "; libtest did not report one passed test"}`); continue; }
    lines.push(`${which}${which === "one" ? " (one-way switch)" : ""}: ${rows.length} texts, tokens ${rows.map((x) => x.len).join(", ")}, ${rows[0].dim} values per token, ${r.seconds} s with cargo; file ${path.basename(file)}`);
  }
  block(q8 ? "ours_text_q8" : "ours_text", lines, ok);
  if (!ok) process.exit(1);
}

function refText(dir, oneWay) {
  const all = texts(repoText("src/videogen/catalog.rs"));
  const rows = readDump(fs.readFileSync(dumpFile(dir, fs.existsSync(dumpFile(dir, "two")) ? "two" : "q8"), "utf8"), all).rows;
  const jobs = refJobs(rows, oneWay), jobsFile = outDir(dir, "text", "jobs.json");
  fs.writeFileSync(jobsFile, JSON.stringify(jobs));
  const weights = groupOf(readManifest(), "text_ref", dir).folder;
  run(venvPython(dir), ["-I", SCRIPT, "text", "--weights", weights, "--jobs", jobsFile, "--out", outDir(dir, "text")], 120, "the reference text encoder");
  const info = readJson(outDir(dir, "text", "ref-text.json"));
  const L = [`transformers ${info.transformers}, torch ${info.torch}, ${info.threads} threads, ${info.seconds} s; ${info.jobs.length} jobs`,
    `the library's own encoder forward against the loop over its blocks (first text): ${info.stack_check.ran ? `largest difference ${info.stack_check.max_abs_diff} of a largest value ${info.stack_check.largest}` : "COULD NOT RUN (" + info.stack_check.why + ")"}`,
    `one-way mask of the reference: ${info.one_way_check.ok === null ? "not asked" : (info.one_way_check.ok ? "really one-way" : "NOT one-way, the one-way numbers mean nothing") + " (" + info.one_way_check.why + ")"}`];
  const stackOk = !info.stack_check.ran || info.stack_check.max_abs_diff <= 1e-3 * Math.max(info.stack_check.largest, 1e-9);
  if (!stackOk) L.push("the loop does not equal the library's own forward: the reference is not trusted");
  block("ref_text", L, stackOk);
  if (!stackOk) process.exit(1);
}

function cmpText(dir, q8) {
  const all = texts(repoText("src/videogen/catalog.rs"));
  const ref = (name, n) => bytesToF32(fs.readFileSync(outDir(dir, "text", `ref-${name}.f32`)), n);
  const load = (which) => (fs.existsSync(dumpFile(dir, which)) ? readDump(fs.readFileSync(dumpFile(dir, which), "utf8"), all).rows : null);
  const info = readJson(outDir(dir, "text", "ref-text.json"));
  const L = [];
  let ok = true;
  const label = (i) => (i === all.length - 1 ? "negative prompt" : "prompt " + (i + 1));
  if (q8) {
    const rows = load("q8"), q4 = load("two");
    if (!rows) throw new Error("the Q8_0 dump of the engine is missing");
    L.push("the engine on the Q8_0 file, two-way, against the library on the official weights (the Q4_K_M numbers minus these = what the rounding of the weights costs):");
    rows.forEach((r, i) => { const c = compareRows(r.hidden, ref("two-" + i, r.len * r.dim), r.len, r.dim); ok = ok && textOk(c); L.push(...renderRows(label(i), r.text, r.ids, c)); });
    if (q4) {
      L.push("the engine against itself, Q4_K_M against Q8_0 (no library involved; rounding of the weights alone):");
      rows.forEach((r, i) => { if (q4[i].len === r.len) L.push(renderRows(label(i), r.text, r.ids, compareRows(q4[i].hidden, r.hidden, r.len, r.dim))[0]); });
    }
  } else {
    const two = load("two"), one = load("one");
    if (!two) throw new Error("the dump of the engine is missing");
    L.push(`TWO-WAY (the mode the product uses): the engine on the Q4_K_M file against the library on the official weights; red under a mean of ${TEXT_MIN_MEAN} (a limit chosen before any run)`);
    two.forEach((r, i) => { const c = compareRows(r.hidden, ref("two-" + i, r.len * r.dim), r.len, r.dim); ok = ok && textOk(c); L.push(...renderRows(label(i), r.text, r.ids, c)); });
    if (one && info.one_way_check.ok) {
      L.push("ONE-WAY (informative; the laptop comparison with llama-server had one token at 0.37 on one prompt): the engine with its one-way switch against the library with a one-way mask");
      one.forEach((r, i) => L.push(...renderRows(label(i), r.text, r.ids, compareRows(r.hidden, ref("one-" + i, r.len * r.dim), r.len, r.dim))));
    } else L.push("ONE-WAY: not compared (" + (one ? "the mask of the reference was not proved one-way" : "not asked, or the engine's one-way run is missing") + ")");
  }
  L.push("the weights differ by design (Q4_K_M or Q8_0 against bfloat16), so a cosine a little under 1 is rounding; what that costs was never measured before this run");
  block(q8 ? "cmp_text_q8" : "cmp_text", L, ok);
  if (!ok) process.exit(1);
}

function ditPaths(dir) {
  const d = outDir(dir, "dit");
  return { d, latent: path.join(d, "latent.f32"), text: path.join(d, "text.f32") };
}

async function oursDit(dir, v) {
  const all = texts(repoText("src/videogen/catalog.rs"));
  const rows = readDump(fs.readFileSync(dumpFile(dir, "two"), "utf8"), all).rows;
  const dims = latentDims(v.width, v.height, v.frames), p = ditPaths(dir);
  fs.mkdirSync(p.d, { recursive: true });
  const latent = f32ToBytes(noise(dims.reduce((a, b) => a * b, 1), NOISE_SEED)), text = f32ToBytes(rows[0].hidden);
  fs.writeFileSync(p.latent, latent);
  fs.writeFileSync(p.text, text);
  const L = [`inputs: latent ${dims.join(" x ")} of standard normal values (seed ${NOISE_SEED}; at timestep 1000 this is what the sampler holds at its first step), SHA-256 ${sha256(latent)}; text = the engine's own two-way output for ${JSON.stringify(rows[0].text)}, ${rows[0].len} rows of ${rows[0].dim}, SHA-256 ${sha256(text)}; timesteps ${v.timesteps.join(", ")}; ${V.videoTokens(v.width, v.height, v.frames)} video tokens`];
  for (let i = 0; i < v.timesteps.length; i++) { try { fs.unlinkSync(path.join(p.d, `ours-t${i}.f32`)); } catch (_) { /* not there */ } }
  const r = await V.runTest("ours_dit", TESTS.dit, path.join(dir, "engine"), outDir(dir), { BURITI_TEST_WAN_SIZE: v.size, BURITI_TEST_WAN_FRAMES: String(v.frames), BURITI_TEST_WAN_REF_LATENT: p.latent, BURITI_TEST_WAN_REF_TEXT: p.text, BURITI_TEST_WAN_REF_T: v.timesteps.join(","), BURITI_TEST_WAN_REF_OUT: p.d }, 90, { size: v.size, frames: v.frames });
  const wrote = v.timesteps.every((_, i) => sizeOf(path.join(p.d, `ours-t${i}.f32`)) === latent.length);
  const ok = r.exit === 0 && r.ran_one && wrote;
  L.push(ok ? `the engine ran ${v.timesteps.length} forward(s) in ${r.seconds} s with cargo` : `the engine did not finish: exit ${r.exit}${r.timed_out ? " (time limit)" : ""}${r.ran_one ? "" : "; libtest did not report one passed test"}${wrote ? "" : "; an output file is missing"}; the last step mark on the disk: ${r.last_mark || "none"}`);
  block("ours_dit", L, ok);
  if (!ok) process.exit(1);
}

function refDit(dir, v) {
  const m = readManifest(), p = ditPaths(dir), dims = latentDims(v.width, v.height, v.frames);
  run(venvPython(dir), ["-I", SCRIPT, "dit", "--src", path.join(dir, "src"), "--weights", groupOf(m, "dit_ref", dir).folder, "--latent", p.latent, "--dims", dims.join(","), "--text", p.text, "--text-dim", String(TEXT_DIM), "--timesteps", v.timesteps.join(","), "--out", p.d], 120, "the reference transformer");
  const info = readJson(path.join(p.d, "ref-dit.json"));
  const L = [`torch ${info.torch}, diffusers ${info.diffusers}, ${info.threads} threads; ${info.tokens} video tokens, ${info.text_rows} text rows; attention: ${info.attention}`];
  for (const r of info.runs) L.push(`timestep ${r.timestep}: ${r.seconds} s, velocity rms ${r4(r.velocity_rms)}; rms after block 1, 10, 20, 30: ${[0, 9, 19, 29].map((i) => r3(r.block_rms[i])).join(", ")}`);
  block("ref_dit", L, true);
}

function cmpDit(dir, v) {
  const p = ditPaths(dir), dims = latentDims(v.width, v.height, v.frames), n = dims.reduce((a, b) => a * b, 1);
  const L = [`ONE forward of the transformer: the engine on dit.gguf (Q4_K, Q6_K and F16 tensors) against the official code on the official float weights, the same latent, text and timestep; red under a cosine of ${DIT_MIN_COS} (a limit chosen before any run)`];
  let ok = true;
  v.timesteps.forEach((t, i) => {
    const c = compareLatent(bytesToF32(fs.readFileSync(path.join(p.d, `ours-t${i}.f32`)), n), bytesToF32(fs.readFileSync(path.join(p.d, `ref-t${i}.f32`)), n), dims);
    ok = ok && latentOk(c);
    L.push(...renderLatent(t, c));
  });
  L.push("not compared: the blocks one by one (the engine has no output per block), the sampler, the VAE, a whole clip. The official attention kernel (CUDA, half precision) is replaced by the same formula in float32.");
  block("cmp_dit", L, ok);
  if (!ok) process.exit(1);
}

function inputsOf() {
  return checkInputs({ size: arg("size", DEFAULTS.size), frames: arg("frames", DEFAULTS.frames), timesteps: arg("timesteps", DEFAULTS.timesteps), text: arg("text", "false"), text_q8: arg("text-q8", "false"), one_way: arg("one-way", "false"), transformer: arg("transformer", "false"), lock: arg("lock", "false") });
}

if (require.main === module) {
  const part = argv[0];
  const dir = arg("dir") ? path.resolve(arg("dir")) : null;
  const need = () => { const c = inputsOf(); if (!c.ok) { for (const p of c.problems) console.error("refused: " + p); notice("error", "inputs", c.problems.join("\n")); process.exit(1); } return c.value; };
  (async () => {
    if (part === "check") {
      const m = readManifest(), bad = manifestProblems(m);
      if (bad.length) { console.error(bad.join("\n")); process.exit(1); }
      const wait = [...GROUPS, "wheels"].flatMap((g) => pending(m, g));
      console.log("tools/ci-video-ref-manifest.json: well formed" + (wait.length ? "; still to fill in:\n  " + wait.join("\n  ") : "; nothing to fill in"));
    } else if (part === "inputs") {
      const v = need(), m = readManifest();
      const req = requiredPhases(v);
      const wait = v.lock ? [] : [...new Set([...(v.text || v.text_q8 || v.transformer ? pending(m, "wheels") : []), ...(v.transformer ? pending(m, "dit_src") : [])])];
      const gb = (diskNeed(m, readJson(ENGINE_MANIFEST), v) / 2 ** 30).toFixed(0);
      const line = `inputs accepted: ${v.lock ? "LOCK RUN (pins printed, nothing else)" : `text ${v.text}, one-way ${v.one_way}, text Q8_0 ${v.text_q8}, transformer ${v.transformer} at ${v.size} x ${v.frames} frames (${V.videoTokens(v.width, v.height, v.frames)} video tokens), timesteps ${v.timesteps.join(", ")}; about ${gb} GB of disk at the worst moment`}`;
      console.log(line);
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, `required=${req.join(",")}\n`);
      if (wait.length) { notice("error", "inputs", "the manifest is not ready for these boxes:\n" + wait.join("\n")); process.exit(1); }
      notice("notice", "inputs", line);
    } else if (part === "where") {
      const c = String(arg("candidates", "")).split(",").filter(Boolean).map((d) => path.resolve(d));
      const free = c.map((d) => { try { fs.mkdirSync(d, { recursive: true }); fs.accessSync(d, fs.constants.W_OK); return [d, freeBytes(d)]; } catch (_) { return [d, -1]; } }).sort((a, b) => b[1] - a[1]);
      for (const [d, f] of free) console.log(`${d}: ${f < 0 ? "cannot be used" : (f / 2 ** 30).toFixed(1) + " GB free"}`);
      if (!free.length || free[0][1] < 0) throw new Error("no candidate folder can be used");
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, `dir=${free[0][0]}\n`);
      console.log("dir=" + free[0][0]);
    } else if (part === "venv" && dir) venv(dir);
    else if (part === "lock" && dir) await lock(dir);
    else if (part === "apply-lock" && argv[1]) {
      const out = applyLock(readManifest(), parseLock(fs.readFileSync(argv[1], "utf8")));
      fs.writeFileSync(MANIFEST, JSON.stringify(out, null, 2) + "\n");
      console.log(`tools/ci-video-ref-manifest.json: Python ${out.python.version}, ${out.python.wheels.length} wheels and ${out.groups.dit_src.files.length} source hashes written; run node --test tools/ci-video-ref.test.js`);
    } else if (part === "fetch" && dir && arg("group")) { for (const g of arg("group").split(",")) await fetchGroup(g, dir); }
    else if (part === "drop" && dir && arg("group")) { for (const g of arg("group").split(",")) dropGroup(g, dir); }
    else if (part === "install" && dir) install(dir);
    else if (part === "python" && dir) {
      // the wheels (and, for the transformer, the two source files) fetched and checked, then installed without any index
      await fetchGroup("wheels", dir);
      if (arg("transformer") === "true") await fetchGroup("dit_src", dir);
      install(dir);
    }
    else if (part === "ours_text" && dir) await oursText(dir, arg("q8") === "true", arg("one-way") === "true");
    else if (part === "ref_text" && dir) refText(dir, arg("one-way") === "true");
    else if (part === "cmp_text" && dir) cmpText(dir, arg("q8") === "true");
    else if (part === "ours_dit" && dir) await oursDit(dir, need());
    else if (part === "ref_dit" && dir) refDit(dir, need());
    else if (part === "cmp_dit" && dir) cmpDit(dir, need());
    else {
      console.error("usage: node tools/ci-video-ref.js <check|inputs|where|venv|lock|apply-lock|fetch|drop|install|python|ours_text|ref_text|cmp_text|ours_dit|ref_dit|cmp_dit> [--dir <work>] ...");
      process.exit(2);
    }
  })().catch((e) => { notice("error", String(part), String(e.message || e)); console.error(String(e.stack || e)); process.exit(1); });
}

module.exports = { MANIFEST, ENGINE_MANIFEST, FILL, GROUPS, ENGINE_GROUPS, TESTS, PROMPTS, TEXT_DIM, TEXT_MIN_MEAN, DIT_MIN_COS, DEFAULTS, gitBlobSha1, urlOk, manifestProblems, wheelName, pending, engineFiles, negativePrompt, texts, refJobs, readDump, f32ToBytes, bytesToF32, noise, pair, compareRows, compareLatent, renderRows, textOk, renderLatent, latentOk, latentDims, checkInputs, requiredPhases, diskNeed, wheelsOfReport, lockLines, parseLock, applyLock, chunks };
