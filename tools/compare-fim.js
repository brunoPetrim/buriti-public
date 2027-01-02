#!/usr/bin/env node
// Private tool: fill-in-the-middle of the own engine against `/infill` of llama-server, on ONE code model file (ROADMAP 166).
//   node tools/compare-fim.js --exe <buriti> --llama <llama-server> --model <file.gguf> --out <result.json> [--tokens 24] [--threads 2] [--only own|llama]
// One engine in memory at a time: first the program (own engine, processor cpu, a new data folder, a free port), stopped; then llama-server
// on a free port of 127.0.0.1, stopped by the pid this tool started. Both are asked the same prefix and suffix, greedy, the same number of
// tokens. Compared: the number of prompt tokens, the first token and the text. The result is written after every case.
// llama-server is third-party: run it only from the reviewed package and with the owner's word (CLAUDE.md).
"use strict";
require("./lib-test-temp.js");
const fs = require("fs"), os = require("os"), path = require("path"), http = require("http"), { spawn } = require("child_process");
const S = require("./app-smoke.js");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const freePort = () => new Promise((res, rej) => { const s = require("net").createServer(); s.on("error", rej); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); });

// Short on purpose: llama-server keeps the whole prefix and suffix only when they fit its batch, and adds nothing when there is no extra context.
const CASES = [
  { id: "py-return", prefix: "def add(a, b):\n    ", suffix: "\n\nprint(add(2, 3))\n" },
  { id: "py-loop", prefix: "def total(values):\n    s = 0\n    for v in values:\n        ", suffix: "\n    return s\n" },
  { id: "js-arg", prefix: "function greet(name) {\n  console.log(\"Hello, \" + ", suffix: ");\n}\n" },
  { id: "c-body", prefix: "int max(int a, int b) {\n    if (a > b) {\n        ", suffix: "\n    }\n    return b;\n}\n" },
  { id: "empty-suffix", prefix: "import math\n\ndef area(radius):\n    return ", suffix: "" },
];

function options(argv) {
  const o = { tokens: 24, threads: 2, only: "" };
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, ""), v = argv[i + 1];
    if (!argv[i].startsWith("--") || v === undefined || !["exe", "llama", "model", "out", "tokens", "threads", "only"].includes(k)) throw new Error("unknown or incomplete option " + argv[i]);
    o[k] = typeof o[k] === "number" ? Number(v) : v;
  }
  if (!o.model || !o.out || (o.only !== "llama" && !o.exe) || (o.only !== "own" && !o.llama)) throw new Error("--model and --out are required, and --exe and --llama unless --only leaves one out");
  return o;
}

function call(port, method, p, body, headers = {}, timeoutMs = 600000) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? undefined : JSON.stringify(body);
    const h = { ...headers };
    if (payload !== undefined) { h["content-type"] = "application/json"; h["content-length"] = Buffer.byteLength(payload); }
    const req = http.request(`http://127.0.0.1:${port}${p}`, { method, headers: h }, (res) => { const parts = []; res.on("data", (c) => parts.push(c)); res.on("end", () => { const text = Buffer.concat(parts).toString("utf8"); let j = null; try { j = JSON.parse(text); } catch (_) {} resolve({ status: res.statusCode, j, text }); }); res.on("error", reject); });
    req.setTimeout(timeoutMs, () => req.destroy(new Error("timeout after " + timeoutMs + " ms")));
    req.on("error", reject);
    req.end(payload);
  });
}

async function own(o, save) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-fim-home-"));
  const env = { BURITI_HOME: home, BURITI_PORT: String(await freePort()), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin"), RAYON_NUM_THREADS: String(o.threads) };
  const app = await S.launch({ exe: o.exe, args: [], env, timeoutMs: 60000 });
  const out = { engine: "own", cases: {} };
  try {
    if (!app.ok) throw new Error("the program did not print its address");
    const tok = { "X-Buriti-Token": app.token };
    const set = await call(app.port, "GET", "/api/settings", undefined, tok);
    if (set.status !== 200) throw new Error("GET /api/settings answered " + set.status);
    const put = await call(app.port, "PUT", "/api/settings", { ...set.j, engine_kind: "native", model: "", model_path: o.model, processor: "cpu", speculative: "off" }, tok);
    if (put.status !== 200) throw new Error("the settings were not accepted: " + put.text.slice(0, 200));
    await call(app.port, "POST", "/api/engine/start", undefined, tok);
    const t0 = Date.now();
    let state = "", msg = "";
    while (Date.now() - t0 < 1200000) {
      const st = await call(app.port, "GET", "/api/engine/status", undefined, tok);
      state = st.j ? st.j.state : ""; msg = st.j && st.j.message ? String(st.j.message) : "";
      if (state === "ready" || state === "error") break;
      await sleep(1000);
    }
    if (state !== "ready") throw new Error("the engine is not ready (state " + state + (msg ? ": " + msg.slice(0, 200) : "") + ")");
    out.ready_s = Math.round((Date.now() - t0) / 100) / 10;
    const key = fs.readFileSync(path.join(home, "api-key.txt"), "utf8").trim();
    for (const c of CASES) {
      const body = { prompt: c.prefix, suffix: c.suffix, max_tokens: o.tokens, temperature: 0, stream: false, logprobs: 1 };
      let rec;
      try {
        const r = await call(app.port, "POST", "/v1/completions", body, { Authorization: "Bearer " + key });
        if (r.status !== 200 || !r.j || !r.j.choices || !r.j.choices[0]) rec = { error: "status " + r.status + " " + r.text.slice(0, 200) };
        else {
          const ch = r.j.choices[0], lp = ch.logprobs || {};
          rec = { text: ch.text, finish: ch.finish_reason, prompt_tokens: r.j.usage ? r.j.usage.prompt_tokens : null, completion_tokens: r.j.usage ? r.j.usage.completion_tokens : null, first: Array.isArray(lp.tokens) ? lp.tokens[0] : null };
        }
      } catch (e) { rec = { error: String(e.message || e).slice(0, 200) }; }
      out.cases[c.id] = rec;
      save(out);
    }
    await call(app.port, "POST", "/api/engine/stop", undefined, tok).catch(() => {});
  } catch (e) { out.error = String(e.message || e).split(home).join("<home>").slice(0, 300); }
  finally {
    await app.stop().catch(() => {});
    try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {}
  }
  save(out);
  return out;
}

async function llama(o, save) {
  const port = await freePort();
  const out = { engine: "llama.cpp", cases: {} };
  const child = spawn(o.llama, ["-m", o.model, "-t", String(o.threads), "--host", "127.0.0.1", "--port", String(port), "-c", "2048", "--no-webui"], { stdio: ["ignore", "ignore", "pipe"], windowsHide: true });
  let err = "";
  child.stderr.on("data", (c) => { err = (err + c.toString("utf8")).slice(-4000); });
  let exited = null;
  child.on("exit", (code) => { exited = code; });
  try {
    const t0 = Date.now();
    let ok = false;
    while (Date.now() - t0 < 1200000 && exited === null) {
      try { const h = await call(port, "GET", "/health", undefined, {}, 3000); if (h.status === 200) { ok = true; break; } } catch (_) {}
      await sleep(1000);
    }
    if (!ok) throw new Error("llama-server did not get ready" + (exited !== null ? " (it ended with code " + exited + ")" : "") + ": " + err.split(/\r?\n/).filter((l) => /error|fail|unknown|unsupported/i.test(l)).slice(-3).join(" | ").slice(0, 300));
    out.ready_s = Math.round((Date.now() - t0) / 100) / 10;
    for (const c of CASES) {
      const body = { input_prefix: c.prefix, input_suffix: c.suffix, n_predict: o.tokens, temperature: 0, top_k: 1, repeat_penalty: 1, cache_prompt: false, stream: false, n_probs: 1 };
      let rec;
      try {
        const r = await call(port, "POST", "/infill", body);
        if (r.status !== 200 || !r.j) rec = { error: "status " + r.status + " " + r.text.slice(0, 200) };
        else {
          const pr = Array.isArray(r.j.completion_probabilities) ? r.j.completion_probabilities[0] : null;
          rec = { text: r.j.content, finish: r.j.stop_type || (r.j.stopped_eos ? "eos" : r.j.stopped_limit ? "limit" : null), prompt_tokens: r.j.tokens_evaluated, completion_tokens: r.j.tokens_predicted, first: pr ? (pr.token !== undefined ? pr.token : pr.content) : null, prompt: typeof r.j.prompt === "string" ? r.j.prompt.slice(0, 400) : undefined };
        }
      } catch (e) { rec = { error: String(e.message || e).slice(0, 200) }; }
      // /infill of llama-server puts a line "filename" before the prefix when no file name is given (seen with the Qwen coders): the own
      // engine has no such line, so the same layout WITHOUT that line is also asked through /completion (the markers are parsed as tokens there)
      if (rec && typeof rec.prompt === "string" && /^(<s>)?filename\n/.test(rec.prompt)) {
        try {
          const plain = rec.prompt.replace(/^(<s>)?filename\n/, "");
          const r2 = await call(port, "POST", "/completion", { prompt: plain, n_predict: o.tokens, temperature: 0, top_k: 1, repeat_penalty: 1, cache_prompt: false, stream: false });
          if (r2.status === 200 && r2.j) rec.plain = { text: r2.j.content, prompt_tokens: r2.j.tokens_evaluated, completion_tokens: r2.j.tokens_predicted };
          else rec.plain = { error: "status " + r2.status + " " + r2.text.slice(0, 200) };
        } catch (e) { rec.plain = { error: String(e.message || e).slice(0, 200) }; }
      }
      out.cases[c.id] = rec;
      save(out);
    }
  } catch (e) { out.error = String(e.message || e).slice(0, 400); }
  finally {
    if (exited === null) { try { child.kill(); } catch (_) {} }
    for (let i = 0; i < 50 && exited === null; i++) await sleep(100);
  }
  save(out);
  return out;
}

// What the own engine never prints: the code markers (it stops there, llama-server prints them and goes on) and a rewritten suffix
// (its FIM stopper cuts at the first 24 characters of the suffix when 8 of them are visible: SUFFIX_HEAD_CHARS and
// SUFFIX_HEAD_MIN_VISIBLE of src/native/stopper.rs). The bracket guard of the stopper is NOT imitated here.
const MARK = /<\|file_separator\|>|<\|file_sep\|>|<file_sep>|<\|fim_(prefix|suffix|middle|pad)\|>|<fim_(prefix|suffix|middle|pad)>|<\|endoftext\|>|<eos>/;
function likeOwn(text, suffix) {
  let t = String(text);
  const m = MARK.exec(t);
  if (m) t = t.slice(0, m.index);
  const head = Array.from(suffix || "").slice(0, 24).join("");
  if (Array.from(head).filter((c) => !/\s/.test(c)).length >= 8) { const i = t.indexOf(head); if (i >= 0) t = t.slice(0, i); }
  return t;
}

/** The verdict of one case: same text, or where the two differ. `suffix` = the suffix of the case; `up_to_own_stop` says whether
 *  the llama.cpp text, cut where the own engine would have stopped, is the own text (the raw verdict is never changed by it). */
function judge(a, b, suffix) {
  if (!a || !b || a.error || b.error) return { verdict: "could not run", why: (a && a.error) || (b && b.error) || "missing" };
  const sameTokens = a.prompt_tokens === b.prompt_tokens;
  if (a.text === b.text) return { verdict: sameTokens ? "same" : "same text, other prompt length", prompt_tokens: [a.prompt_tokens, b.prompt_tokens], up_to_own_stop: true };
  let i = 0;
  while (i < a.text.length && i < b.text.length && a.text[i] === b.text[i]) i++;
  const cut = likeOwn(b.text, suffix);
  const upTo = cut === a.text || cut.trimEnd() === a.text.trimEnd();
  return { verdict: i === 0 ? "differs from the first character" : "differs after " + i + " characters", prompt_tokens: [a.prompt_tokens, b.prompt_tokens], same_prompt_length: sameTokens, up_to_own_stop: upTo };
}

async function main() {
  const o = options(process.argv.slice(2));
  const R = { tool: "compare-fim/1", model: path.basename(o.model), model_bytes: fs.statSync(o.model).size, tokens: o.tokens, threads: o.threads, cases: CASES, date: new Date().toISOString() };
  const write = () => fs.writeFileSync(o.out, JSON.stringify(R, null, 1));
  if (o.only !== "llama") { R.own = await own(o, (x) => { R.own = x; write(); }); await sleep(5000); }
  if (o.only !== "own") R.llama = await llama(o, (x) => { R.llama = x; write(); });
  if (R.own && R.llama) {
    R.verdicts = {};
    for (const c of CASES) {
      const l = R.llama.cases[c.id];
      // compared with the layout the own engine uses (no "filename" line) when llama-server added one
      R.verdicts[c.id] = l && l.plain && !l.plain.error ? { ...judge(R.own.cases[c.id], l.plain, c.suffix), against: "the same layout without the filename line" } : judge(R.own.cases[c.id], l, c.suffix);
    }
    const v = Object.values(R.verdicts);
    R.summary = `${v.filter((x) => x.verdict === "same").length} of ${v.length} cases with the same text and the same prompt length; ${v.filter((x) => x.up_to_own_stop && x.same_prompt_length !== false).length} of ${v.length} the same up to where the own engine stops (a code marker or the rewritten suffix)`;
  }
  write();
  console.log(R.model + ": " + (R.summary || "one engine only") + (R.own && R.own.error ? "; own: " + R.own.error : "") + (R.llama && R.llama.error ? "; llama.cpp: " + R.llama.error : ""));
  for (const c of CASES) console.log("  " + c.id + ": " + (R.verdicts ? JSON.stringify(R.verdicts[c.id]) : ""));
}
if (require.main === module) main().catch((e) => { console.error("compare-fim failed: " + e.message); process.exit(1); });
module.exports = { judge, CASES };
