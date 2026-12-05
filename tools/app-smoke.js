// Smoke test of the REAL release executable (D159), driven over its own HTTP API with node (no packages, no browser).
// Own program only: it starts the executable that `cargo build --release` made, on 127.0.0.1, with a temporary data folder, and
// downloads ONE small catalog model through the program's own route (the program checks the SHA-256 before it keeps the file).
// Nothing third-party is started. Manual workflow only (validate-real.yml).
//
//   node tools/app-smoke.js [--bin target/release/buriti] [--out ci-out] [--catalog-src src/catalog.rs] [--download-timeout-min 20]
//   (local runs only: --home <folder> keeps the data folder; with --allow-installed a model already in <folder>/models is used instead of
//   downloaded, and the report says that the download route was NOT exercised)
//
// Environment: BURITI_BIN (same as --bin). Output: <out>/app-smoke.json, read by tools/ci-report.js (section `app_smoke`).
// Exit code 0 when every step passed, 1 otherwise (the workflow step never fails the job: the report shows it).
//
// What it checks, in order: the page is served and has a title; the API refuses a call without the session token; settings and engine
// status answer; the catalog answers and the smallest native chat model is picked; the model is downloaded by the app (SHA-256 checked
// by the app, and again here against src/catalog.rs when that file is present); the own engine (engine_kind native) is selected with
// that model and started; POST /api/chat with max_tokens 8 streams a non-empty answer and ends; GET /v1/models and POST
// /v1/chat/completions work with the stable key from api-key.txt and are refused without it; a saved conversation file exists and is
// not plain text; the engine is stopped. The session token and the API key are redacted from everything that is written.
// Facts recorded: size of the executable, start-up time, the engine log lines about the CPU path, the answer length (and a 40-character
// excerpt), pass or fail per step. Speed is labelled noisy: one run on a shared machine, NOT a speed claim.
"use strict";
const { spawn } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");

const SCHEMA = "buriti-app-smoke/1";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
const exists = (p) => { try { return fs.statSync(p).isFile(); } catch (_) { return false; } };

// the secrets (session token, API key) and the temporary folder never reach the report; the user part of a home path neither
const HOME_RE = new RegExp("/(?:ho" + "me|Us" + "ers)/[^/\\s\"']+", "g");
const WINHOME_RE = new RegExp("[A-Za-z]:\\\\(?:Us" + "ers)\\\\[^\\\\\\s\"']+", "g");
function makeRedactor(secrets, paths = true) {
  return (s) => {
    let t = String(s == null ? "" : s);
    for (const x of secrets) if (x && String(x).length >= 6) t = t.split(String(x)).join("<redacted>");
    return paths ? t.replace(HOME_RE, "/~").replace(WINHOME_RE, "C:\\~") : t;
  };
}
const freePort = () => new Promise((res, rej) => { const s = require("net").createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });

// "sha256" of the catalog entry `id` in the source of src/catalog.rs (the entries are written one field per line)
function catalogSha(src, id) {
  for (const e of String(src).split("CatalogEntry {").slice(2)) {
    const m = /(?:^|\s)id:\s*"([^"]+)"/.exec(e);
    if (m && m[1] === id) { const h = /(?:^|\s)sha256:\s*"([0-9a-f]{64})"/.exec(e); return h ? h[1] : null; }
  }
  return null;
}

// the smallest model the own engine runs that is a plain chat model (no embedder, reranker, vision, audio, translation, split shards)
function pickModel(entries) {
  const ok = (e) => e.native && !e.embedding && !e.rerank && !e.vision && !e.audio && !e.translation && (e.parts || 1) === 1 && e.size > 0;
  return entries.filter(ok).sort((a, b) => a.size - b.size)[0] || null;
}

// Starts the executable and waits for the line `http://127.0.0.1:<port>/#token=<hex>` on its output.
async function launch({ exe, args = [], env = {}, timeoutMs = 60000 }) {
  const t0 = Date.now();
  const proc = spawn(exe, args, { env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"] });
  let out = "";
  proc.stdout.on("data", (d) => (out += d));
  proc.stderr.on("data", (d) => (out += d));
  let exited = null;
  proc.on("exit", (code, sig) => { exited = { code, signal: sig }; });
  proc.on("error", (e) => { out += "\n[spawn error] " + e.message; exited = { code: null, signal: "spawn-error" }; });
  let m = null;
  while (!m && Date.now() - t0 < timeoutMs && !exited) {
    m = /http:\/\/127\.0\.0\.1:(\d+)\/#token=([0-9a-f]+)/.exec(out);
    if (!m) await sleep(100);
  }
  if (!m) m = /http:\/\/127\.0\.0\.1:(\d+)\/#token=([0-9a-f]+)/.exec(out);
  const stop = async () => {
    if (exited) return exited;
    try { proc.kill(); } catch (_) {}
    for (let i = 0; i < 100 && !exited; i++) await sleep(100);
    if (!exited) { try { proc.kill("SIGKILL"); } catch (_) {} await sleep(500); }
    return exited || { code: null, signal: "still-running" };
  };
  return { ok: !!m, port: m ? +m[1] : null, token: m ? m[2] : null, startup_ms: Date.now() - t0, log: () => out, exited: () => exited, stop };
}

async function run(opts) {
  const exe = opts.exe;
  const out = opts.out || "ci-out";
  fs.mkdirSync(out, { recursive: true });
  const ownHome = !opts.home; // a folder the caller gave is never deleted
  const home = opts.home || fs.mkdtempSync(path.join(os.tmpdir(), "buriti-smoke-home-"));
  const keyFile = path.join(home, "key.bin");
  const R = {
    schema: SCHEMA, platform: process.platform, arch: process.arch, node: process.version,
    own_home: ownHome, binary: null, startup_ms: null, model: null, timings_noisy: {}, chat: null, v1: null, history: null, engine_log: [], steps: [], notes: [],
  };
  let secrets = [];
  let redact = makeRedactor(secrets);
  const step = async (name, fn) => {
    const t = Date.now();
    try {
      const d = await fn();
      R.steps.push({ name, ok: true, ms: Date.now() - t, detail: d === undefined ? undefined : redact(typeof d === "string" ? d : JSON.stringify(d)).slice(0, 300) });
      return true;
    } catch (e) {
      R.steps.push({ name, ok: false, ms: Date.now() - t, detail: redact(e && e.message ? e.message : e).slice(0, 400) });
      return false;
    }
  };
  const skip = (name, why) => R.steps.push({ name, ok: null, detail: "skipped: " + why });
  const need = (c, msg) => { if (!c) throw new Error(msg); };
  let app = null;
  try {
    if (!exists(exe)) {
      R.steps.push({ name: "the release executable exists", ok: false, detail: `${path.basename(exe)} not found: the release build did not produce it` });
      return finish(R, out, home);
    }
    const st = fs.statSync(exe);
    R.binary = { file: path.basename(exe), bytes: st.size, mib: Math.round((st.size / 1048576) * 100) / 100, note: "size of the executable that was run; the validate-real job runs the release build (lto, codegen-units 1, strip, panic abort)" };
    app = await launch({ exe, env: { BURITI_HOME: home, BURITI_PORT: String(opts.port || (await freePort())), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: keyFile, ...(opts.env || {}) }, args: opts.args || [], timeoutMs: opts.startTimeoutMs || 60000 });
    R.startup_ms = app.startup_ms;
    if (!app.ok) {
      redact = makeRedactor([home]);
      R.steps.push({ name: "the program starts and prints its address", ok: false, detail: redact(app.log().slice(0, 300)).replace(/\s+/g, " ") + (app.exited() ? " (exited " + JSON.stringify(app.exited()) + ")" : "") });
      return finish(R, out, home, app);
    }
    secrets.push(app.token, home);
    redact = makeRedactor(secrets);
    R.steps.push({ name: "the program starts and prints its address", ok: true, ms: app.startup_ms, detail: "startup " + app.startup_ms + " ms (wall time until the address line)" });
    const base = `http://127.0.0.1:${app.port}`;
    const hdr = (extra) => ({ "X-Buriti-Token": app.token, ...(extra || {}) });
    const call = async (method, p, body, o = {}) => {
      const headers = o.auth === false ? {} : hdr();
      if (o.key) headers.Authorization = "Bearer " + o.key;
      if (body !== undefined) headers["content-type"] = "application/json";
      const r = await fetch(base + p, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(o.timeoutMs || 30000) });
      return r;
    };
    const json = async (method, p, body, o) => { const r = await call(method, p, body, o); const t = await r.text(); let j = null; try { j = JSON.parse(t); } catch (_) {} return { status: r.status, j, text: t }; };

    await step("GET / serves the page with its title", async () => {
      const r = await fetch(base + "/", { signal: AbortSignal.timeout(15000) });
      const t = await r.text();
      need(r.status === 200, "status " + r.status);
      const m = /<title>([^<]*)<\/title>/i.exec(t);
      need(m && m[1].trim(), "no <title> in the page");
      return `title "${m[1].trim().slice(0, 40)}", ${t.length} bytes`;
    });
    await step("the API refuses a call without the session token", async () => {
      const r = await fetch(base + "/api/settings", { signal: AbortSignal.timeout(15000) });
      need(r.status === 401, "expected 401, got " + r.status);
    });
    let settings = null;
    await step("GET /api/settings answers", async () => {
      const r = await json("GET", "/api/settings");
      need(r.status === 200 && r.j && typeof r.j === "object", "status " + r.status);
      settings = r.j;
      return `engine_kind ${r.j.engine_kind}`;
    });
    await step("GET /api/engine/status answers", async () => {
      const r = await json("GET", "/api/engine/status");
      need(r.status === 200 && r.j && typeof r.j.state === "string", "status " + r.status + " " + r.text.slice(0, 80));
      return "state " + r.j.state;
    });
    let pick = null;
    await step("GET /api/catalog answers and a small native chat model is picked", async () => {
      const r = await json("GET", "/api/catalog");
      need(r.status === 200 && r.j && Array.isArray(r.j.entries), "status " + r.status);
      pick = pickModel(r.j.entries);
      need(pick, "no native chat model in the catalog");
      R.model = { id: pick.id, file: pick.file, size_bytes: pick.size };
      return `${pick.id}, ${pick.size} bytes`;
    });
    let downloaded = false;
    if (!pick) skip("download of the model by the program", "no model was picked");
    else {
      downloaded = await step("the program downloads the model with its own SHA-256 check", async () => {
        const t0 = Date.now();
        if (opts.allowInstalled && pick.installed) {
          // a LOCAL run with a model that was put in the data folder by hand (--home and --allow-installed): the download route is not exercised
          R.notes.push("LOCAL RUN: the model was already in the data folder (--allow-installed), so the program's download route was NOT exercised in this run.");
        } else {
          const r = await json("POST", "/api/catalog/download", { id: pick.id });
          need(r.status === 200, "status " + r.status + " " + r.text.slice(0, 120));
          const limit = (opts.downloadTimeoutMin || 20) * 60000;
          let last = null;
          while (Date.now() - t0 < limit) {
            const d = await json("GET", "/api/downloads");
            last = d.j && Array.isArray(d.j) ? d.j.find((x) => x.id === pick.id) : null;
            if (last && last.state === "done") break;
            if (last && last.state === "error") throw new Error("the download failed: " + String(last.message || "").slice(0, 200));
            await sleep(opts.pollMs || 2000);
          }
          need(last && last.state === "done", "the download did not finish in " + (opts.downloadTimeoutMin || 20) + " min");
        }
        R.timings_noisy.download_seconds = Math.round((Date.now() - t0) / 100) / 10;
        const f = path.join(home, "models", pick.file);
        need(exists(f), "the model file is not in the models folder");
        const size = fs.statSync(f).size;
        need(size === pick.size, `file size ${size} differs from the catalog ${pick.size}`);
        const h = crypto.createHash("sha256");
        await new Promise((res, rej) => { fs.createReadStream(f).on("data", (c) => h.update(c)).on("end", res).on("error", rej); });
        const sha = h.digest("hex");
        R.model.sha256 = sha;
        let want = null;
        if (opts.catalogSrc) want = catalogSha(opts.catalogSrc, pick.id);
        if (want) { need(sha === want, "SHA-256 of the file differs from src/catalog.rs"); R.model.sha256_matches_catalog_source = true; }
        else R.notes.push("the SHA-256 was not compared with src/catalog.rs (file not given or entry not found); the program's own check still ran");
        return `${size} bytes, SHA-256 ${want ? "matches src/catalog.rs" : "computed (not compared)"}, ${R.timings_noisy.download_seconds} s (noisy)`;
      });
    }
    let started = false;
    if (!downloaded) skip("own engine selected, model chosen and started", "the model was not downloaded");
    else {
      started = await step("own engine (native) selected with that model and started", async () => {
        const s = { ...(settings || {}), engine_kind: "native", model: pick.file, model_path: "" };
        const r = await json("PUT", "/api/settings", s);
        need(r.status === 200 && r.j && r.j.settings && r.j.settings.engine_kind === "native" && r.j.settings.model === pick.file, "settings not accepted: " + r.status + " " + r.text.slice(0, 160));
        const t0 = Date.now();
        const sr = await json("POST", "/api/engine/start");
        if (sr.status !== 200) R.notes.push("POST /api/engine/start answered " + sr.status + " (" + redact(sr.text).slice(0, 120) + "); waiting for the status anyway");
        let state = "";
        let msg = "";
        while (Date.now() - t0 < (opts.engineTimeoutMs || 300000)) {
          const st = await json("GET", "/api/engine/status");
          state = st.j ? st.j.state : "";
          msg = st.j && st.j.message ? String(st.j.message) : "";
          if (state === "ready" || state === "error") break;
          await sleep(opts.pollMs || 1000);
        }
        need(state === "ready", "engine state " + state + (msg ? ": " + msg.slice(0, 160) : ""));
        R.timings_noisy.engine_ready_seconds = Math.round((Date.now() - t0) / 100) / 10;
        return `ready in ${R.timings_noisy.engine_ready_seconds} s (noisy)`;
      });
    }
    if (!started) skip("POST /api/chat streams an answer", "the engine did not start");
    else {
      await step("POST /api/chat (max_tokens 8) streams a non-empty answer and the stream ends", async () => {
        const t0 = Date.now();
        const r = await call("POST", "/api/chat", { messages: [{ role: "user", content: "Say hello in one short sentence." }], max_tokens: 8, temperature: 0 }, { timeoutMs: 180000 });
        if (r.status !== 200) throw new Error("status " + r.status + " " + (await r.text()).slice(0, 120));
        need(/text\/event-stream/.test(r.headers.get("content-type") || ""), "content-type " + r.headers.get("content-type"));
        const rd = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "", text = "", chunks = 0, done = false, first = null;
        for (;;) {
          const x = await rd.read();
          if (x.done) break;
          buf += dec.decode(x.value, { stream: true });
          let i;
          while ((i = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, i).trim();
            buf = buf.slice(i + 1);
            if (!line.startsWith("data:")) continue;
            const d = line.slice(5).trim();
            if (d === "[DONE]") { done = true; continue; }
            try {
              const j = JSON.parse(d);
              const c = j.choices && j.choices[0] && ((j.choices[0].delta && j.choices[0].delta.content) || (j.choices[0].message && j.choices[0].message.content) || j.choices[0].text);
              if (c) { if (first === null) first = Date.now() - t0; text += c; chunks++; }
            } catch (_) {}
          }
        }
        const total = Date.now() - t0;
        R.chat = { characters: text.length, content_chunks: chunks, done_marker: done, first_chunk_ms: first, total_ms: total, excerpt_40_chars: redact(text.slice(0, 40)), tokens_per_second_noisy: chunks > 1 && total > 0 ? Math.round((chunks / (total / 1000)) * 10) / 10 : null, note: "one run on a shared noisy machine, 8 tokens at most: NOT a speed claim" };
        need(text.trim().length > 0, "the answer is empty");
        need(chunks >= 1, "no content chunk arrived");
        return `${text.length} characters in ${chunks} chunks, ${done ? "[DONE] seen" : "stream ended without [DONE]"}`;
      });
    }
    // ---- /v1 with the stable key
    let key = "";
    try { key = fs.readFileSync(path.join(home, "api-key.txt"), "utf8").trim(); } catch (_) {}
    if (key) { secrets.push(key); redact = makeRedactor(secrets); }
    await step("api-key.txt exists in the temporary data folder", async () => { need(key.length >= 16, "no api-key.txt or it is too short"); });
    if (!key) skip("/v1/models and /v1/chat/completions", "no API key file");
    else {
      let id = "";
      await step("GET /v1/models works with the key and is refused without it", async () => {
        const a = await json("GET", "/v1/models", undefined, { auth: false, key });
        need(a.status === 200 && a.j && Array.isArray(a.j.data), "status " + a.status);
        id = (a.j.data[0] && a.j.data[0].id) || "";
        const b = await json("GET", "/v1/models", undefined, { auth: false });
        need(b.status === 401, "without the key: expected 401, got " + b.status);
        return `${a.j.data.length} model(s) listed`;
      });
      if (!started) skip("POST /v1/chat/completions", "the engine did not start");
      else {
        await step("POST /v1/chat/completions (max_tokens 8) answers with the key and is refused without it", async () => {
          const body = { model: id || undefined, messages: [{ role: "user", content: "Say hello." }], max_tokens: 8, temperature: 0, stream: false };
          const a = await json("POST", "/v1/chat/completions", body, { auth: false, key, timeoutMs: 180000 });
          need(a.status === 200 && a.j && a.j.choices && a.j.choices[0], "status " + a.status + " " + redact(a.text).slice(0, 120));
          const c = (a.j.choices[0].message && a.j.choices[0].message.content) || "";
          need(String(c).trim().length > 0, "the answer is empty");
          const b = await json("POST", "/v1/chat/completions", body, { auth: false, timeoutMs: 30000 });
          need(b.status === 401, "without the key: expected 401, got " + b.status);
          R.v1 = { models_listed: true, answer_characters: String(c).length };
          return `${String(c).length} characters`;
        });
      }
    }
    // ---- the history file is created and is not plain text
    await step("a saved conversation is a file that is not plain text", async () => {
      const marker = "smoke-marker-" + crypto.randomBytes(8).toString("hex");
      const c = await json("POST", "/api/chats");
      need(c.status === 200 && c.j && c.j.id, "create: status " + c.status);
      const p = await json("PUT", "/api/chats/" + c.j.id, { title: "title " + marker, messages: [{ role: "user", content: "text " + marker }, { role: "assistant", content: "reply " + marker }], model: "" });
      need(p.status === 200, "save: status " + p.status + " " + p.text.slice(0, 120));
      const f = path.join(home, "history", c.j.id + ".chat");
      need(exists(f), "the history file " + c.j.id + ".chat does not exist");
      const bytes = fs.readFileSync(f);
      const plain = bytes.includes(Buffer.from(marker)) || bytes.includes(Buffer.from("title ")) || bytes.includes(Buffer.from('"role"'));
      need(!plain, "the history file contains the plain text");
      const g = await json("GET", "/api/chats/" + c.j.id);
      need(g.status === 200 && g.j && JSON.stringify(g.j).includes(marker), "the conversation did not read back");
      const d = await json("DELETE", "/api/chats/" + c.j.id);
      R.history = { file_bytes: bytes.length, magic: bytes.subarray(0, 4).toString("latin1").replace(/[^\x20-\x7e]/g, "?"), plain_text_found: false, read_back_ok: true, deleted: d.status === 200 };
      return `${bytes.length} bytes, header "${R.history.magic}", no plain text, read back ok`;
    });
    if (started) {
      await step("POST /api/engine/stop stops the engine", async () => {
        const r = await json("POST", "/api/engine/stop");
        need(r.status === 200, "status " + r.status);
        let state = "";
        for (let i = 0; i < 30; i++) { const s = await json("GET", "/api/engine/status"); state = s.j ? s.j.state : ""; if (state === "stopped") break; await sleep(500); }
        need(state === "stopped", "state after stop: " + state);
      });
    }
  } catch (e) {
    R.steps.push({ name: "unexpected error", ok: false, detail: redact(String((e && e.stack) || e)).slice(0, 400) });
  }
  return finish(R, out, home, app, redact, secrets);
}

async function finish(R, out, home, app, redact = makeRedactor([home]), secrets = []) {
  if (app) {
    const log = app.log();
    R.engine_log = log.split(/\r?\n/).filter((l) => /\[native\]|neon|avx2|self-?test|autoteste|panic|panicked|warning|aviso/i.test(l)).slice(0, 20).map((l) => redact(l).slice(0, 240));
    const ex = await app.stop();
    R.exit_after_stop = ex;
    R.steps.push({ name: "the program ends when asked (no crash)", ok: !/panic/i.test(log), detail: redact(JSON.stringify(ex)) });
  }
  if (R.own_home !== false) { try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {} }
  R.summary = { passed: R.steps.filter((s) => s.ok === true).length, failed: R.steps.filter((s) => s.ok === false).length, skipped: R.steps.filter((s) => s.ok === null).length };
  R.notes.push("Timings and the speed of the answer come from one run on a shared GitHub-hosted runner: noisy, NOT a speed claim. The token and the API key are redacted.");
  // last line of defence: whatever slipped through, the secrets are replaced in the JSON text itself
  const body = makeRedactor([...secrets, app && app.token], false)(JSON.stringify(R, null, 1));
  fs.writeFileSync(path.join(out, "app-smoke.json"), body + "\n");
  return R;
}

async function main() {
  const exe = arg("bin", process.env.BURITI_BIN || path.join("target", "release", process.platform === "win32" ? "buriti.exe" : "buriti"));
  const srcPath = arg("catalog-src", path.join("src", "catalog.rs"));
  const R = await run({ exe, out: arg("out", process.env.BURITI_CI_OUT || "ci-out"), catalogSrc: exists(srcPath) ? fs.readFileSync(srcPath, "utf8") : null, downloadTimeoutMin: +arg("download-timeout-min", "20"), home: arg("home", ""), allowInstalled: process.argv.includes("--allow-installed") });
  console.log(JSON.stringify({ binary: R.binary, startup_ms: R.startup_ms, summary: R.summary }));
  for (const s of R.steps) console.log((s.ok === true ? "PASS " : s.ok === false ? "FAIL " : "SKIP ") + s.name + (s.detail ? "  " + s.detail : ""));
  for (const l of R.engine_log) console.log("engine log: " + l);
  process.exit(R.summary.failed ? 1 : 0);
}

if (require.main === module) main().catch((e) => { console.error("app-smoke failed: " + e.message); process.exit(1); });
module.exports = { run, launch, pickModel, catalogSha, makeRedactor, SCHEMA };
