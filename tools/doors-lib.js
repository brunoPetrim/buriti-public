// The four doors to the same engine: the page, the command line, the OpenAI API and the Anthropic API. Shared by tools/four-doors.js and
// tools/day-of-use.js. Node standard library only; the program under test is ours; loopback only, a free port, temporary data folder and key.
"use strict";
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");
const L = require("./netlab.js");

const DOORS = ["page", "cli", "openai", "anthropic"];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------------------------------------------ pure helpers (tested)

function median(v) {
  const s = v.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Half the distance between the best and the worst round, relative to the median: how far the same thing is from itself.
function noise(v) {
  const s = v.filter((x) => Number.isFinite(x));
  const m = median(s);
  return s.length > 1 && m > 0 ? (Math.max(...s) - Math.min(...s)) / 2 / m : 0;
}

// The text piece of one SSE event of any of the three HTTP doors ("" = the event carries no text).
function pieceOf(ev) {
  if (!ev || typeof ev !== "object") return "";
  if (Array.isArray(ev.choices)) { const d = ev.choices[0] && ev.choices[0].delta; return d && typeof d.content === "string" ? d.content : ""; }
  if (ev.type === "content_block_delta") return ev.delta && typeof ev.delta.text === "string" ? ev.delta.text : "";
  return "";
}

// An incremental reader of `data:` lines: returns the JSON events that became complete with this piece of the stream.
function sseReader() {
  let buf = "";
  return (chunk) => {
    buf += chunk;
    const out = [];
    let k;
    while ((k = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, k).replace(/\r$/, "");
      buf = buf.slice(k + 1);
      if (!line.startsWith("data:")) continue;
      const t = line.slice(5).trim();
      if (!t || t === "[DONE]") continue;
      try { out.push(JSON.parse(t)); } catch (_) { out.push({ unreadable: t.slice(0, 200) }); }
    }
    return out;
  };
}

// Is `door` slower than the page? `lower` = a smaller number is better (time); the other way for a speed. `extra` is a cost the door has by nature
// (the command line is a new process at every question), in the unit of the number.
function behind(page, door, { lower, limit = 0.1, extra = 0 }) {
  const p = median(page), d = median(door);
  if (!(p > 0) || !(d > 0)) return { ratio: NaN, bad: true, why: "no number" };
  const ratio = lower ? Math.max(0, d - extra) / p : p / d;
  const allowed = 1 + limit + Math.max(noise(page), noise(door));
  return { ratio, allowed, bad: ratio > allowed };
}

// The milliseconds a door may be behind the page in its first word whatever the ratio says: under 60 ms nobody notices, and the clock of a busy
// computer moves that much. The command line starts a process at every question, and on a shared machine the time of that start moves too (a
// check failed once at 66 ms, 91 against 17 ms, and gave 48 against 20 at the next attempt): its allowance grows with the measured start of a
// command, max(60, 3 x start + 40). `startMs` = that start (`buriti ps`), only for the command line.
function allowedMs(door, startMs) {
  return door === "cli" && Number.isFinite(startMs) && startMs > 0 ? Math.max(60, 3 * startMs + 40) : 60;
}

// The check "first word" of one door against the page: `{ ok, ms, allowMs, ratio, allowed, detail }`. The start of a command is taken off
// the time of the command line before the comparison.
function firstWord(door, pageMs, doorMs, startMs) {
  const f = (v, n = 0) => (Number.isFinite(v) ? v.toFixed(n) : "-");
  const extra = door === "cli" && Number.isFinite(startMs) ? startMs : 0;
  const v = behind(pageMs, doorMs, { lower: true, extra });
  const ms = median(doorMs) - extra - median(pageMs);
  const allowMs = allowedMs(door, startMs);
  return { ok: !v.bad || ms < allowMs, ms, allowMs, ratio: v.ratio, allowed: v.allowed, detail: `${f(v.ratio, 2)}x the page (allowed ${f(v.allowed, 2)}x or ${f(allowMs)} ms, ${f(ms)} ms)` };
}

// ------------------------------------------------------------------------------------------------ the program

// Starts the program with one model of the built-in engine and waits until it is ready. `settings` are added to the plain ones.
async function open({ exe, model, base, settings = {}, env = {}, keep = false, timeoutMs = 120000 }) {
  if (!keep) L.rmrf(base);
  const home = path.join(base, "home");
  fs.mkdirSync(home, { recursive: true });
  const keyFile = path.join(base, "k", "Buriti", "key.bin");
  if (!keep) fs.writeFileSync(path.join(home, "settings.json"), JSON.stringify({ engine_kind: "native", processor: "cpu", model_path: model, ctx_size: 4096, idle_unload: "never", ...settings }));
  const app = await L.launchApp({ exe, home, keyFile, env });
  if (!app.ok) throw new Error("the program did not start: " + app.log().slice(0, 400));
  app.modelPath = model; app.home = home; app.keyFile = keyFile; app.exe = exe;
  try {
    app.key = fs.readFileSync(path.join(base, "k", "Buriti", "api-key.txt"), "utf8").trim();
    await ready(app, timeoutMs);
    const m = await app.json("GET", "/v1/models", undefined, { auth: false, key: app.key });
    app.modelId = m.j.data[0].id;
  } catch (e) { await app.stop(); throw e; }
  return app;
}

async function ready(app, timeoutMs = 120000) {
  const t0 = Date.now();
  let asked = false, s = null;
  while (Date.now() - t0 < timeoutMs) {
    s = (await app.json("GET", "/api/engine/status")).j;
    if (s && s.state === "ready") return s;
    if (s && s.state === "error") throw new Error("the model did not load: " + JSON.stringify(s).slice(0, 300));
    if (s && s.state === "stopped" && !asked && Date.now() - t0 > 1500) { asked = true; await app.json("POST", "/api/engine/start", {}); }
    await sleep(150);
  }
  throw new Error("the model was not ready in time: " + JSON.stringify(s).slice(0, 300));
}

// ------------------------------------------------------------------------------------------------ one question through one door

// Returns { text, first (ms), rate (pieces per second after the first), n, ms, status }. Greedy; `signal` cancels.
async function ask(app, door, messages, { maxTokens = 48, signal, model } = {}) {
  if (door === "cli") return askCli(app, messages, maxTokens);
  const id = model || app.modelId;
  const [url, headers, body] = {
    page: ["/api/chat", { "X-Buriti-Token": app.token }, { messages, temperature: 0, max_tokens: maxTokens }],
    openai: ["/v1/chat/completions", { Authorization: "Bearer " + app.key }, { model: id, messages, temperature: 0, max_tokens: maxTokens, stream: true }],
    anthropic: ["/v1/messages", { "x-api-key": app.key, "anthropic-version": "2023-06-01" }, { model: id, messages, temperature: 0, max_tokens: maxTokens, stream: true }],
  }[door];
  const t0 = performance.now();
  const r = await fetch(app.base + url, { method: "POST", headers: { ...headers, "content-type": "application/json" }, body: JSON.stringify(body), signal });
  if (r.status !== 200) return { status: r.status, text: "", error: (await r.text()).slice(0, 400) };
  const read = sseReader(), dec = new TextDecoder();
  let first = 0, last = 0, n = 0, text = "", error = null;
  for await (const c of r.body) {
    for (const ev of read(dec.decode(c, { stream: true }))) {
      if (ev.error || ev.unreadable) error = JSON.stringify(ev).slice(0, 300);
      const p = pieceOf(ev);
      if (!p) continue;
      last = performance.now();
      if (!n++) first = last;
      text += p;
    }
  }
  return { status: 200, text, n, first: first - t0, rate: n > 1 ? (n - 1) / ((last - first) / 1000) : NaN, ms: performance.now() - t0, error };
}

// The environment of a command: the data folder and key of the instance under test, nothing of the shell's own BURITI_*.
function cliEnv(app) {
  const e = { ...process.env };
  for (const k of Object.keys(e)) if (k.startsWith("BURITI_")) delete e[k];
  return { ...e, BURITI_HOME: app.home, BURITI_KEY_FILE: app.keyFile, BURITI_PORT: String(app.port), BURITI_NO_BROWSER: "1" };
}

// Runs one command of the program. Resolves with { code, out, err, first, last, ms, pieces }.
function cli(app, args, { input, timeoutMs = 60000 } = {}) {
  return new Promise((resolve) => {
    const t0 = performance.now();
    const p = spawn(app.exe, args, { env: cliEnv(app), stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
    const dec = new TextDecoder();
    let out = "", err = "", first = 0, last = 0, pieces = 0, late = false;
    p.stdout.on("data", (d) => { last = performance.now(); if (!pieces++) first = last; out += dec.decode(d, { stream: true }); });
    p.stderr.on("data", (d) => (err += d));
    p.on("error", (e) => resolve({ code: null, out, err: String(e.message) }));
    const timer = setTimeout(() => { late = true; p.kill(); }, timeoutMs);
    p.on("close", (code) => { clearTimeout(timer); resolve({ code, out, err, late, pieces, first: first - t0, last: last - t0, ms: performance.now() - t0 }); });
    p.stdin.on("error", () => {});
    p.stdin.end(input === undefined ? "" : input);
  });
}

async function askCli(app, messages, maxTokens) {
  const users = messages.filter((m) => m.role === "user");
  if (users.length !== 1 || messages.length !== 1) throw new Error("the command line door takes one question (a conversation goes through `chat`)");
  const r = await cli(app, ["run", app.modelPath, users[0].content, "--temperature", "0", "--max-tokens", String(maxTokens)], { timeoutMs: 120000 });
  const text = r.out.replace(/\r?\n$/, "");
  if (r.code !== 0) return { status: r.code, text: "", error: (r.err || r.out).slice(0, 400) };
  // the pipe can join two pieces: the speed is taken from the tokens asked for, not from the pieces that arrived
  return { status: 200, text, n: r.pieces, first: r.first, span: r.last - r.first, ms: r.ms };
}

module.exports = { DOORS, L, sleep, median, noise, pieceOf, sseReader, behind, allowedMs, firstWord, open, ready, ask, cli };
