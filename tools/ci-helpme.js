// "Help us" battery in CI (manual workflow validate-helpme.yml). Driver and report section `helpme` in one file.
//
// What it does: starts OUR OWN release program on 127.0.0.1 (free port chosen at run time, temporary data folder and key file, token read from
// the start-up line, X-Buriti-Token header), asks the program's own battery (src/helpme/) to download the chosen small catalog models (SHA-256
// checked by the program) and run, polls `/api/helpme/status` until it ends (with a timeout and a visible progress line), then reads
// `/api/helpme/report?format=json` and `?format=txt` and writes <out>/helpme.json (read by readHelpme() below, section `helpme` of the CI
// report) plus <out>/helpme-report.txt and <out>/helpme-report.json.
//
//   node tools/ci-helpme.js --bin target/release/buriti [--out ci-out] [--models qwen3-0.6b] [--llama true|false] [--gpu true|false]
//        [--clip true|false] [--speed true|false] [--checks true|false] [--mlx-download <catalog mlx ids>] [--timeout-min 90] [--poll-ms 3000]
//   node tools/ci-helpme.js gate [--out ci-out]     exit 1, with an error notice, when the battery was refused at its start or ran nothing
//
// Routes and the start body are the ones of src/helpme/mod.rs (GET /api/helpme/plan, POST /api/helpme/start {models, download, mlx,
// mlx_download, clip, images, videos, gpu, llama, speed, checks}, GET /api/helpme/status {state, step, done, total, models, log_tail, elapsed_s},
// POST /api/helpme/stop, GET /api/helpme/report?format=txt|json). Terminal states: done, stopped, failed.
// The battery step `variants` (src/helpme/steps/variants.rs) reruns a model whose answers differ from the golden once per kernel switch: this
// file keeps the machine block lines (NEON mode, repacked kernels, NEON attention, switches set) and ALL items of section `models`, uncut.
// llama.cpp: only when `--llama true`; then the ONE reviewed package of tools/llama-cpp-ci-manifest.txt is prepared by tools/ci-llama.js
// (SHA-256 and size checked, tar listed first) and given to the program as BURITI_ENGINE. Nothing else third-party is executed.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const CATALOG = require("./catalog-data.js");
const { execFileSync } = require("child_process");

const SCHEMA = "buriti-helpme-ci/1";
const TERMINAL = new Set(["done", "stopped", "failed"]);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const cut = (s, n) => { const t = String(s == null ? "" : s); return t.length > n ? t.slice(0, n - 3) + "..." : t; };

// ------------------------------------------------------------------------------------------------ pure helpers (tested)

// "a, b ,c" -> ["a","b","c"]; empty and "none" -> []
function splitList(s) {
  return String(s == null ? "" : s).split(/[,\s]+/).map((x) => x.trim()).filter((x) => x && x.toLowerCase() !== "none");
}

// The catalog ids of src/catalog/data.json.
function catalogIds(src) {
  return CATALOG.lenient(src).models.map((m) => m.id);
}

// Checks the requested ids: plain shape, at most 8, known to the catalog. Returns { ids, errors }.
function validateModels(list, known) {
  const ids = [], errors = [];
  for (const raw of list) {
    const id = String(raw).trim();
    if (!/^[a-z0-9][a-z0-9._-]{0,63}$/.test(id)) { errors.push(`not a catalog id: ${cut(JSON.stringify(id), 40)}`); continue; }
    if (known && !known.includes(id)) { errors.push(`unknown catalog model id: ${id}`); continue; }
    if (!ids.includes(id)) ids.push(id);
  }
  if (ids.length > 8) errors.push("at most 8 models in one run");
  if (!ids.length && !errors.length) errors.push("no model chosen");
  return { ids: ids.slice(0, 8), errors };
}

const bool = (v) => /^(1|true|yes|on)$/i.test(String(v == null ? "" : v).trim());

// "voice:kokoro-82m-zh,whisper:base" -> the keys; anything else is refused (the program checks the ids again)
function validateAdd(list) {
  const bad = list.filter((k) => !/^(voice|whisper):[a-z0-9][a-z0-9._-]{0,63}$/.test(k));
  return { add: [...new Set(list)], errors: bad.map((k) => "not a voice or a Whisper: " + cut(k, 40)).concat(list.length > 8 ? ["at most 8 voices and Whisper models in one run"] : []) };
}

// The body of POST /api/helpme/start (src/helpme/mod.rs StartBody). Models are DOWNLOADED through the battery (it checks the SHA-256 and
// tests a model that is already installed as an installed one); nothing is installed on a fresh runner, so `models`, `images`, `videos`
// stay empty.
function buildStartBody(o) {
  return {
    models: [],
    download: o.models.slice(),
    llama: !!o.llama,
    gpu: !!o.gpu,
    mlx: [],
    mlx_download: (o.mlxDownload || []).slice(),
    clip: !!o.clip,
    add: (o.add || []).slice(), // `voice:<id>` and `whisper:<id>`: downloaded, then the speech step uses them
    images: [],
    videos: [],
    speed: !!o.speed, // "fastest settings of this computer" (src/helpme/steps/speed.rs)
    checks: !!o.checks, // memory after unloading, load time, permissions, secure connections, speech (src/helpme/steps/{memory,checks,speech}.rs)
  };
}

// strings of a JSON value, cleaned by `fn`
function mapStrings(v, fn) {
  if (typeof v === "string") return fn(v);
  if (Array.isArray(v)) return v.map((x) => mapStrings(x, fn));
  if (v && typeof v === "object") { const o = {}; for (const k of Object.keys(v)) o[k] = mapStrings(v[k], fn); return o; }
  return v;
}

// Second pass of redaction (the program already redacts the report at render time): the session token, the API key, the temporary folders,
// the home folders, the user name (only when it is long enough not to damage ordinary words), e-mail addresses.
function makeRedact(secrets, userName) {
  const HOME_RE = /(?:\/home\/|\/Users\/)[^\/\s"']+/g;
  const WINHOME_RE = /[A-Za-z]:\\Users\\[^\\\s"']+/g;
  const list = secrets.filter((x) => x && String(x).length >= 6).map(String).sort((a, b) => b.length - a.length);
  if (userName && String(userName).length >= 7) list.push(String(userName)); // "runner" (6) is an ordinary word of the report
  return (s) => {
    let t = String(s == null ? "" : s);
    for (const x of list) t = t.split(x).join("<redacted>");
    t = t.replace(HOME_RE, "/~").replace(WINHOME_RE, "C:\\~");
    t = t.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "<email>");
    t = t.replace(/(X-Buriti-Token:?\s*|#token=|Bearer\s+)[A-Za-z0-9._~+\/=-]{8,}/gi, "$1<redacted>");
    return t;
  };
}

const WORST = { FAIL: 3, FINDING: 2, PASS: 1, SKIPPED: 0 };

// From the JSON report of the battery: the machine block lines, ALL items of `models` (uncut), one summary per model and the counts.
function summarizeReport(rep) {
  const sections = Array.isArray(rep && rep.sections) ? rep.sections : [];
  const byId = (id) => sections.find((s) => s.id === id) || null;
  const machine = byId("machine"), models = byId("models");
  const items = models && Array.isArray(models.items) ? models.items : [];
  const names = [];
  for (const it of items) if (it.model && !names.includes(it.model)) names.push(it.model);
  const perModel = names.map((name) => {
    const mine = items.filter((i) => i.model === name);
    const gold = mine.find((i) => i.name === "golden comparison");
    const variants = mine.find((i) => i.name === "variants summary");
    const worst = mine.reduce((w, i) => (WORST[i.status] > (WORST[w] ?? -1) ? i.status : w), "SKIPPED");
    const fromGold = gold ? String(gold.detail || "").split(" (golden recorded")[0] : null;
    return {
      model: name,
      verdict: fromGold || (mine.length ? "no golden comparison item (worst item: " + worst + ")" : "no items"),
      status: worst,
      variants_summary: variants ? { status: variants.status, text: variants.detail } : null,
      item_count: mine.length,
    };
  });
  const sec = (id) => { const s = byId(id); return s ? { id: s.id, title: s.title, status: s.status, lines: s.lines || [], items: s.items || [] } : null; };
  return {
    machine_lines: machine ? machine.lines || [] : [],
    models_lines: models ? models.lines || [] : [],
    models_items: items,
    per_model: perModel,
    other_sections: ["health", "mlx", "api", "clip", "image", "embed", "video", "translate", "speech", "memory", "files", "net", "gpu", "llama", "speed", "bigger"].map(sec).filter(Boolean),
    counts: rep && rep.counts ? rep.counts : null,
    final_state: rep && rep.final_state ? rep.final_state : null,
    notes: Array.isArray(rep && rep.notes) ? rep.notes : [],
    partial: !!(rep && rep.partial),
  };
}

// What makes the JOB fail (not a finding of the report): the program refused to start the battery (for example HTTP 400 "Unknown model:
// nemotron-3-nano-4b." on a system where that model is not offered), or the battery ended without running a single step. Before this the
// refusal was one more failed driver step and the job stayed green with nothing tested. Returns the message, or null.
const START_STEP = "POST /api/helpme/start";
function fatalOf(R) {
  if (!R || !Array.isArray(R.steps)) return null;
  const start = R.steps.find((s) => s && typeof s.name === "string" && s.name.startsWith(START_STEP));
  if (start && start.ok === false) return "the battery refused to start: " + cut(start.detail || "no reason given", 400);
  if (!start || !R.job) return null; // the program did not get as far as the start: the failed steps say why
  const last = R.job.last || {};
  const c = R.summary && R.summary.counts ? R.summary.counts : null;
  const ran = c ? ["pass", "fail", "finding", "skipped"].reduce((n, k) => n + (Number(c[k]) || 0), 0) : null;
  if (TERMINAL.has(R.job.state) && !R.job.timed_out && (Number(last.total) || 0) === 0 && (Number(last.done) || 0) === 0) return `the battery ended (${R.job.state}) with zero steps: nothing was tested`;
  if (ran === 0) return `the battery ended (${R.job.state}) and its report has zero items: nothing was tested`;
  return null;
}

// The gate of the workflow (`node tools/ci-helpme.js gate --out ci-out`): { ok, message } from the text of <out>/helpme.json (null = no
// file: the battery was skipped because the build failed, and the build has a gate of its own).
function gateOf(text) {
  if (text == null) return { ok: true, message: "no helpme.json: the battery did not run (the gate of the build decides)" };
  let j;
  try { j = JSON.parse(text); } catch (_) { return { ok: false, message: "helpme.json does not parse" }; }
  const fatal = j && typeof j.fatal === "string" && j.fatal ? j.fatal : fatalOf(j);
  return fatal ? { ok: false, message: fatal } : { ok: true, message: "the battery started and ran steps" };
}

// ------------------------------------------------------------------------------------------------ client and polling

function makeClient(base, token, key) {
  const call = (method, p, body, timeoutMs = 30000) => fetch(base + p, {
    method,
    headers: { "X-Buriti-Token": token, ...(body !== undefined ? { "content-type": "application/json" } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });
  const json = async (method, p, body, timeoutMs) => {
    const r = await call(method, p, body, timeoutMs);
    const text = await r.text();
    let j = null; try { j = JSON.parse(text); } catch (_) { /* text */ }
    return { status: r.status, j, text };
  };
  return { base, token, key, call, json };
}

// One progress line per change of step, model state or done counter, and a heartbeat every `heartbeatMs`.
function progressLine(st) {
  const models = Array.isArray(st.models) ? st.models.map((m) => `${m.name}=${m.state}${m.verdict ? "(" + m.verdict + ")" : ""}`).join(" ") : "";
  return `state=${st.state} step=${st.step && st.step.id ? st.step.id : "-"} (${st.step && st.step.title ? st.step.title : ""}) ${st.done}/${st.total} elapsed=${st.elapsed_s}s ${models}`;
}

// Polls until a terminal state or the timeout. On the timeout it asks for a stop and waits `stopWaitMs` for the end.
// Returns { state, timed_out, polls, last, errors }.
async function pollJob(client, { timeoutMs, pollMs = 3000, heartbeatMs = 60000, stopWaitMs = 90000, log = console.log, now = Date.now } = {}) {
  const t0 = now();
  let polls = 0, lastKey = "", lastBeat = 0, last = null, errors = 0, timedOut = false, lastErr = "";
  for (;;) {
    let st = null;
    try {
      const r = await client.json("GET", "/api/helpme/status", undefined, 20000);
      if (r.status === 200 && r.j) st = r.j; else { errors++; lastErr = "status HTTP " + r.status; }
    } catch (e) { errors++; lastErr = e.message; }
    polls++;
    if (st) {
      last = st;
      const key = [st.state, st.step && st.step.id, st.done, st.total, (st.models || []).map((m) => m.state).join(",")].join("|");
      if (key !== lastKey || now() - lastBeat >= heartbeatMs) { log("  [helpme] " + progressLine(st)); lastKey = key; lastBeat = now(); }
      if (TERMINAL.has(st.state)) return { state: st.state, timed_out: timedOut, polls, last, errors };
    } else if (errors >= 20 && !last) {
      return { state: "unreachable", timed_out: false, polls, last, errors, error: lastErr };
    }
    if (!timedOut && now() - t0 > timeoutMs) {
      timedOut = true;
      log(`  [helpme] TIMEOUT after ${Math.round((now() - t0) / 1000)} s: asking the battery to stop`);
      try { await client.json("POST", "/api/helpme/stop", {}, 20000); } catch (_) { /* the wait below decides */ }
    }
    if (timedOut && now() - t0 > timeoutMs + stopWaitMs) return { state: last ? last.state : "unknown", timed_out: true, polls, last, errors, error: "the battery did not end within " + Math.round(stopWaitMs / 1000) + " s of the stop request" };
    await sleep(pollMs);
  }
}

// ------------------------------------------------------------------------------------------------ the machine at the start

function readOpt(f) { try { return fs.readFileSync(f, "utf8"); } catch (_) { return null; } }

function machineFacts(dir) {
  const cpus = os.cpus() || [];
  let ext = null;
  const ci = process.platform === "linux" ? readOpt("/proc/cpuinfo") : null;
  if (ci) {
    const m = /^(?:flags|Features)\s*:\s*(.+)$/m.exec(ci);
    if (m) {
      const want = new Set(["avx", "avx2", "avx512f", "avx512_vnni", "avx_vnni", "fma", "f16c", "bmi2", "sse4_2", "neon", "asimd", "asimddp", "asimdhp", "fphp", "i8mm", "bf16", "sve", "sve2", "sha2", "aes"]);
      ext = m[1].trim().split(/\s+/).filter((f) => want.has(f));
    }
  }
  let ramFree = Math.round(os.freemem() / 1048576);
  const mi = process.platform === "linux" ? readOpt("/proc/meminfo") : null;
  if (mi) { const m = /^MemAvailable:\s+(\d+) kB/m.exec(mi); if (m) ramFree = Math.round(+m[1] / 1024); }
  let diskFree = null;
  try {
    const out = String(execFileSync("df", ["-Pk", dir], { encoding: "utf8", timeout: 10000 })).trim().split("\n").pop().trim().split(/\s+/);
    if (/^\d+$/.test(out[3])) diskFree = Math.round(+out[3] / 1024);
  } catch (_) { /* no df */ }
  return {
    cpu_model: cpus[0] ? cpus[0].model : null,
    logical_cores: cpus.length,
    cpu_extensions_node: ext,
    ram_total_mb: Math.round(os.totalmem() / 1048576),
    ram_free_mb_at_start: ramFree,
    disk_free_mb_at_start: diskFree,
    os: `${process.platform} ${os.release()}`,
    arch: process.arch,
  };
}

// ------------------------------------------------------------------------------------------------ the run

async function run(opts) {
  const L = require("./netlab.js");
  const out = opts.out || "ci-out";
  fs.mkdirSync(out, { recursive: true });
  const secrets = [];
  const temps = [];
  let redact = makeRedact(secrets, (() => { try { return os.userInfo().username; } catch (_) { return null; } })());
  const R = {
    schema: SCHEMA, platform: process.platform, arch: process.arch, node: process.version, binary: null,
    options: { models: opts.models, llama: !!opts.llama, gpu: !!opts.gpu, clip: !!opts.clip, speed: !!opts.speed, checks: !!opts.checks, mlx_download: opts.mlxDownload || [], add: opts.add || [], timeout_min: opts.timeoutMin },
    machine_at_start: null, steps: [], job: null, summary: null, report_txt: null, report_json: null, notes: [],
  };
  const rec = L.recorder((s) => redact(s));
  R.steps = rec.steps;
  const mk = (tag) => { const d = L.mkTemp(tag); temps.push(d); secrets.push(d); return d; };
  let app = null;
  try {
    if (!fs.existsSync(opts.exe)) { R.notes.push("the executable was not found: " + path.basename(opts.exe)); return finish(R, out, temps, app, redact); }
    R.binary = { file: path.basename(opts.exe), bytes: fs.statSync(opts.exe).size };
    const home = mk("hu-home");
    R.machine_at_start = machineFacts(home);
    console.log("  [helpme] machine at start: " + JSON.stringify(R.machine_at_start));

    const env = {};
    if (opts.llama) {
      await rec.step("llama.cpp (input llama=true): the ONE reviewed package of tools/llama-cpp-ci-manifest.txt, SHA-256 and size checked, tar listed before extraction", async () => {
        const ll = require("./ci-llama.js");
        const r = await ll.prepareLlama({ manifestPath: path.join(__dirname, "llama-cpp-ci-manifest.txt"), outDir: path.join(mk("hu-llama"), "pkg"), downloadDir: mk("hu-llama-dl") });
        env.BURITI_ENGINE = r.server;
        R.llama = { tag: r.tag, asset: r.asset, sha256: r.sha256, bytes: r.bytes };
        return `${r.tag} ${r.asset}`;
      });
      if (!env.BURITI_ENGINE) R.notes.push("llama.cpp could not be prepared: the comparison step will find no engine and download nothing the manifest does not list");
    }

    const keyDir = mk("hu-key");
    const keyFile = path.join(keyDir, "Buriti", "key.bin");
    app = await L.launchApp({ exe: opts.exe, home, keyFile, env });
    if (app.token) secrets.push(app.token);
    redact = makeRedact(secrets, (() => { try { return os.userInfo().username; } catch (_) { return null; } })());
    rec.setRedact(redact);
    L.need(app.ok, "the program did not start: " + redact(app.log().slice(0, 300)).replace(/\s+/g, " "));
    const key = readOpt(path.join(keyDir, "Buriti", "api-key.txt"));
    if (key) secrets.push(key.trim());
    redact = makeRedact(secrets, null);
    rec.setRedact(redact);
    const client = makeClient(app.base, app.token, key);

    await rec.step("GET /api/helpme/plan answers", async () => { const r = await client.json("GET", "/api/helpme/plan"); L.need(r.status === 200, "HTTP " + r.status + " " + cut(r.text, 200)); return "HTTP 200"; });
    let started = false;
    await rec.step("POST /api/helpme/start (download of the chosen small models by the program, SHA-256 checked there)", async () => {
      const body = buildStartBody(opts);
      for (let i = 0; i < 5; i++) {
        const r = await client.json("POST", "/api/helpme/start", body);
        if (r.status === 200 && r.j && r.j.job_id) { started = true; return "job started: " + JSON.stringify(body); }
        if (r.status === 409 && i < 4) { await sleep(3000); continue; }
        throw new Error(`HTTP ${r.status}: ${cut(L.enOf(r.text), 300)}`);
      }
    });
    if (started) {
      console.log(`  [helpme] polling every ${opts.pollMs} ms, timeout ${opts.timeoutMin} min`);
      R.job = await pollJob(client, { timeoutMs: opts.timeoutMin * 60000, pollMs: opts.pollMs });
      await rec.step(`the battery ended (final state ${R.job.state}${R.job.timed_out ? ", TIMED OUT and stopped" : ""}; ${R.job.polls} polls)`, async () => {
        L.need(R.job.state === "done" && !R.job.timed_out, `state ${R.job.state}${R.job.error ? ": " + R.job.error : ""}`);
        return "done";
      });
      await rec.step("GET /api/helpme/report (json and txt) read in full", async () => {
        const j = await client.json("GET", "/api/helpme/report?format=json", undefined, 60000);
        const t = await client.json("GET", "/api/helpme/report?format=txt", undefined, 60000);
        L.need(j.status === 200 && j.j, "json report HTTP " + j.status);
        L.need(t.status === 200, "txt report HTTP " + t.status);
        R.report_json = mapStrings(j.j, redact);
        R.report_txt = redact(t.text);
        R.summary = summarizeReport(R.report_json);
        return `${R.report_txt.split("\n").length} lines; counts ${JSON.stringify(R.summary.counts)}`;
      });
    }
  } catch (e) {
    rec.steps.push({ name: "driver", ok: false, detail: redact(e && e.message ? e.message : e).slice(0, 400) });
  }
  return finish(R, out, temps, app, redact);
}

// The engine writes its self-tests and (with BURITI_DIAG=1) the memory figures of every unload to the console of the program, not to the
// battery's report. Keep those lines: the per-format timing lines ("diag") are left out, a repeated line is kept once with its count.
function engineLines(log, redact = (x) => x) {
  const seen = new Map();
  for (const l of String(log || "").split(/\r?\n/)) {
    if (!l.startsWith("[native]") || /^\[native\] diag\b/.test(l)) continue;
    const k = cut(redact(l), 300);
    seen.set(k, (seen.get(k) || 0) + 1);
  }
  return [...seen].slice(0, 80).map(([l, n]) => (n > 1 ? `${l} (${n} times)` : l));
}

async function finish(R, out, temps, app, redact) {
  if (app && app.log) R.engine_lines = engineLines(app.log(), redact);
  if (app) { try { await app.stop(); } catch (_) { /* gone */ } }
  const L = require("./netlab.js");
  for (const t of temps) L.rmrf(t);
  R.finished_ok = R.steps.every((s) => s.ok !== false) && !!R.summary;
  R.fatal = fatalOf(R);
  if (R.fatal) console.log("::error title=Help us battery::" + R.fatal.replace(/%/g, "%25").replace(/\r?\n/g, "%0A"));
  fs.writeFileSync(path.join(out, "helpme.json"), JSON.stringify(R, null, 1));
  if (R.report_txt != null) fs.writeFileSync(path.join(out, "helpme-report.txt"), R.report_txt);
  if (R.report_json != null) fs.writeFileSync(path.join(out, "helpme-report.json"), JSON.stringify(R.report_json, null, 1));
  // the whole report goes to the log too (uncut), so a reader of the job log has it even if the section is trimmed
  if (R.report_txt != null) { console.log("\n----- the full report of the battery (redacted) -----"); console.log(R.report_txt); console.log("----- end of the report -----"); }
  const bad = R.steps.filter((s) => s.ok === false);
  console.log(`\nhelpme driver: ${R.steps.filter((s) => s.ok === true).length} steps passed, ${bad.length} failed`);
  void redact;
  return R;
}

// ------------------------------------------------------------------------------------------------ section `helpme` of the CI report

const NOTE = "Only the manual validate-helpme workflow fills this: the 'Help us' battery of the RELEASE program (src/helpme/) run headless on 127.0.0.1 with temporary folders, over its own routes. The model files are downloaded by the program (SHA-256 checked there). The report below is the battery's own report (redacted by the program and once more by the driver). Times and speeds are one run on a shared runner: NOT a speed claim.";
const NOT_COVERED = [
  "Only the small catalog models chosen in the inputs (the CI runners have 7 to 16 GB of RAM): bigger models, images, videos, installed MLX folders and the page of the battery in a browser were not run.",
  "The GPU step finds no real GPU on a standard runner; a software renderer is never used as the GPU.",
  "The comparison with llama.cpp ran only when the input `llama` was true, with the one pinned package; its speed numbers are noise.",
  "A person using the battery: only the routes were driven.",
];

function readHelpme(dir, phases = {}) {
  const text = readOpt(path.join(dir, "helpme.json"));
  const ph = phases.helpme_run ? { status: phases.helpme_run.exit_code === 0 ? "ok" : "failed", exit_code: phases.helpme_run.exit_code, seconds: phases.helpme_run.seconds } : { status: "not run" };
  const out = { status: text != null ? "measured" : phases.helpme_run || phases.build_release ? "no result file" : "not run", note: NOTE, phase: ph, not_covered: NOT_COVERED };
  if (text == null) return out;
  let j;
  try { j = JSON.parse(text); } catch (_) { return { ...out, status: "unreadable" }; }
  if (!j || j.schema !== SCHEMA) return { ...out, status: "unreadable (schema " + cut(j && j.schema, 40) + ")" };
  const s = j.summary;
  out.platform = j.platform; out.arch = j.arch; out.node = j.node; out.binary = j.binary || null;
  out.options = j.options || null;
  out.runner = j.machine_at_start || null;
  out.job = j.job ? { state: j.job.state, timed_out: !!j.job.timed_out, polls: j.job.polls, errors: j.job.errors } : null;
  out.steps = (j.steps || []).slice(0, 40).map((x) => ({ name: cut(x.name, 220), result: x.ok === true ? "pass" : x.ok === false ? "FAIL" : "skipped", detail: x.detail === undefined ? undefined : cut(x.detail, 320) }));
  out.findings = out.steps.filter((x) => x.result === "FAIL");
  out.fatal = typeof j.fatal === "string" && j.fatal ? cut(j.fatal, 500) : null;
  if (s) {
    out.counts = s.counts; out.final_state = s.final_state; out.partial = s.partial; out.notes = (s.notes || []).slice(0, 20);
    // kept UNCUT on purpose (the owner's NEON investigation): the machine block and every item of section Models
    out.machine_lines = s.machine_lines;
    out.models_lines = s.models_lines;
    out.models_items = s.models_items;
    out.per_model = s.per_model;
    out.other_sections = s.other_sections;
  }
  out.engine_lines = Array.isArray(j.engine_lines) ? j.engine_lines : [];
  out.report_txt_lines = typeof j.report_txt === "string" ? j.report_txt.split("\n").length : 0;
  return out;
}

function renderMd(L, h) {
  if (!h || h.status === "not run") return;
  L.push("## 'Help us' battery of the release program (validate-helpme; times are NOISE)");
  L.push("- phase: " + h.phase.status + (h.phase.seconds !== undefined ? ", " + h.phase.seconds + " s" : "") + "; " + (h.status === "measured" ? `${h.platform}/${h.arch}, node ${h.node}` : h.status));
  if (h.status === "measured") {
    if (h.fatal) L.push("- **THE JOB FAILED: " + h.fatal + "**");
    if (h.options) L.push("- options: " + JSON.stringify(h.options));
    const r = h.runner;
    if (r) L.push(`- runner at start: CPU ${r.cpu_model || "?"}${r.cpu_extensions_node ? ", extensions " + r.cpu_extensions_node.join(" ") : ""}; ${r.logical_cores} logical cores; RAM ${r.ram_total_mb} MB total, ${r.ram_free_mb_at_start} MB free; disk free ${r.disk_free_mb_at_start == null ? "?" : r.disk_free_mb_at_start + " MB"}; ${r.os} ${r.arch}`);
    if (h.job) L.push(`- job: final state ${h.job.state}${h.job.timed_out ? " (TIMED OUT)" : ""}, ${h.job.polls} polls`);
    if (h.counts) L.push(`- battery counts: PASS ${h.counts.pass}, FAIL ${h.counts.fail}, FINDING ${h.counts.finding}, SKIPPED ${h.counts.skipped}${h.final_state ? "; final state: " + h.final_state : ""}`);
    for (const x of h.steps || []) L.push(`- ${x.result}: ${x.name}${x.detail ? " -- " + x.detail : ""}`);
    if (h.per_model && h.per_model.length) {
      L.push("");
      L.push("### Models: one line each");
      for (const m of h.per_model) L.push(`- ${m.model}: verdict ${m.verdict}; worst item ${m.status}${m.variants_summary ? "; variants summary (" + m.variants_summary.status + "): " + m.variants_summary.text : ""}`);
    }
    if (h.machine_lines) { L.push(""); L.push("### Machine block of the battery (uncut)"); for (const l of h.machine_lines) L.push("- " + l); }
    if (h.models_lines && h.models_lines.length) { L.push(""); L.push("### Models: lines (uncut)"); for (const l of h.models_lines) L.push("- " + l); }
    if (h.models_items && h.models_items.length) {
      L.push("");
      L.push("### Models: all items (uncut, variants included)");
      let g = null;
      for (const it of h.models_items) {
        if (it.model !== g) { g = it.model; if (g) L.push(`- model: ${g}`); }
        L.push(`  - ${it.status} ${it.name}${it.detail ? ": " + it.detail : ""}`);
      }
    }
    for (const s of h.other_sections || []) {
      if (!s.items.length && !s.lines.length) continue;
      L.push("");
      L.push(`### ${s.title} [${s.status}]`);
      for (const l of s.lines) L.push("- " + l);
      for (const it of s.items) L.push(`- ${it.status} ${it.name}${it.detail ? ": " + it.detail : ""}`);
    }
    if (h.engine_lines && h.engine_lines.length) { L.push(""); L.push("### Console of the engine (self-tests; memory after each unload)"); for (const l of h.engine_lines) L.push("- " + l); L.push(""); }
    for (const n of h.notes || []) L.push("- battery note: " + n);
    if (h.findings && h.findings.length) { L.push(""); L.push("**Failed driver steps:**"); for (const x of h.findings) L.push(`- ${x.name} -- ${x.detail || ""}`); }
  }
  L.push("");
  L.push("Not covered by this workflow:");
  for (const x of h.not_covered) L.push("- " + x);
  L.push("");
}

// ------------------------------------------------------------------------------------------------ command line

if (require.main === module) {
  const a = process.argv.slice(2);
  const arg = (n, d) => { const i = a.indexOf("--" + n); return i >= 0 && a[i + 1] !== undefined ? a[i + 1] : d; };
  if (a[0] === "gate") {
    const g = gateOf(readOpt(path.join(arg("out", "ci-out"), "helpme.json")));
    console.log(g.ok ? "[ci-helpme] gate ok: " + g.message : "::error title=Help us battery::" + g.message.replace(/%/g, "%25").replace(/\r?\n/g, "%0A"));
    process.exit(g.ok ? 0 : 1);
  }
  (async () => {
    let known = null;
    try { known = catalogIds(fs.readFileSync(path.join(__dirname, "..", CATALOG.DATA), "utf8")); } catch (_) { /* validated by the program anyway */ }
    const v = validateModels(splitList(arg("models", "qwen3-0.6b")), known && known.length ? known : null);
    if (v.errors.length) { console.error("ci-helpme: " + v.errors.join("; ")); process.exit(2); }
    const mlx = splitList(arg("mlx-download", ""));
    for (const id of mlx) if (!/^[a-z0-9][a-z0-9._-]{0,63}$/.test(id)) { console.error("ci-helpme: not an MLX catalog id: " + cut(id, 40)); process.exit(2); }
    const more = validateAdd(splitList(arg("add", "")));
    if (more.errors.length) { console.error("ci-helpme: " + more.errors.join("; ")); process.exit(2); }
    let tmin = parseInt(arg("timeout-min", "90"), 10); if (!(tmin >= 5 && tmin <= 300)) tmin = 90;
    let poll = parseInt(arg("poll-ms", "3000"), 10); if (!(poll >= 200 && poll <= 60000)) poll = 3000;
    const R = await run({ exe: arg("bin", "target/release/buriti"), out: arg("out", "ci-out"), models: v.ids, llama: bool(arg("llama", "false")), gpu: bool(arg("gpu", "false")), clip: bool(arg("clip", "false")), speed: bool(arg("speed", "false")), checks: bool(arg("checks", "false")), mlxDownload: mlx, add: more.add, timeoutMin: tmin, pollMs: poll });
    process.exit(R.steps.some((s) => s.ok === false) ? 1 : 0);
  })().catch((e) => { console.error("ci-helpme: " + e.message); process.exit(1); });
}

module.exports = { SCHEMA, fatalOf, gateOf, splitList, catalogIds, validateModels, validateAdd, bool, buildStartBody, mapStrings, makeRedact, summarizeReport, makeClient, progressLine, pollJob, machineFacts, run, readHelpme, renderMd, engineLines, NOT_COVERED };
