#!/usr/bin/env node
// Private tool: what a small model writes when it is offered one tool, in the own engine and in llama-server (ROADMAP 161).
//   node tools/compare-toolcall.js --exe <buriti> --llama <llama-server> --model <file.gguf> --out <result.json> [--threads 2] [--only own|llama]
// One engine in memory at a time, free ports, a new data folder, greedy. Two questions with the tool `get_weather(city)`; the whole message of
// each engine is kept (text, tool calls, finish reason), so that "the model wrote it wrong" can be told from "our reader lost it".
// llama-server is third-party: run it only from the reviewed package and with the owner's word (CLAUDE.md).
"use strict";
require("./lib-test-temp.js");
const fs = require("fs"), os = require("os"), path = require("path"), http = require("http"), { spawn } = require("child_process");
const S = require("./app-smoke.js");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const freePort = () => new Promise((res, rej) => { const s = require("net").createServer(); s.on("error", rej); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); });
const TOOLS = [{ type: "function", function: { name: "get_weather", description: "Get the current weather in a city.", parameters: { type: "object", properties: { city: { type: "string", description: "The name of the city" } }, required: ["city"] } } }];
const CASES = [
  { id: "paris", text: "What is the weather in Paris right now?" },
  { id: "pt-lisboa", text: "Como esta o tempo em Lisboa agora?" },
];
function options(argv) {
  const o = { threads: 2, only: "" };
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, ""), v = argv[i + 1];
    if (!argv[i].startsWith("--") || v === undefined || !["exe", "llama", "model", "out", "threads", "only"].includes(k)) throw new Error("unknown or incomplete option " + argv[i]);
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
/** What is kept of one answer. */
function keep(r) {
  if (r.status !== 200 || !r.j || !r.j.choices || !r.j.choices[0]) return { error: "status " + r.status + " " + r.text.slice(0, 300) };
  const ch = r.j.choices[0], m = ch.message || {};
  return { finish: ch.finish_reason, content: m.content == null ? null : String(m.content).slice(0, 1200), tool_calls: (m.tool_calls || []).map((t) => ({ name: t.function && t.function.name, arguments: t.function && t.function.arguments })), reasoning: m.reasoning_content ? String(m.reasoning_content).slice(0, 300) : undefined };
}
/** One line a person can read: a good call, a call with something missing, or text. */
function judge(a) {
  if (!a || a.error) return "could not run: " + ((a && a.error) || "missing");
  if (!a.tool_calls.length) return "no call; text: " + JSON.stringify((a.content || "").slice(0, 160));
  const c = a.tool_calls[0];
  let args = null;
  try { args = typeof c.arguments === "string" ? JSON.parse(c.arguments) : c.arguments; } catch (_) {}
  if (c.name !== "get_weather") return "a call of another name: " + c.name;
  if (!args || typeof args.city !== "string" || !args.city) return "get_weather without a city: " + JSON.stringify(c.arguments);
  return "call get_weather(" + JSON.stringify(args.city) + ")";
}
async function ask(port, headers, save, out, extra) {
  for (const c of CASES) {
    let rec;
    try { rec = keep(await call(port, "POST", "/v1/chat/completions", { messages: [{ role: "user", content: c.text }], tools: TOOLS, temperature: 0, max_tokens: 160, stream: false, ...extra }, headers)); } catch (e) { rec = { error: String(e.message || e).slice(0, 200) }; }
    // the same question with no tool offered is not asked: only the offered-tool case is in question
    out.cases[c.id] = rec;
    save(out);
  }
}
async function own(o, save) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-tool-home-"));
  const env = { BURITI_HOME: home, BURITI_PORT: String(await freePort()), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin"), RAYON_NUM_THREADS: String(o.threads) };
  const app = await S.launch({ exe: o.exe, args: [], env, timeoutMs: 60000 });
  const out = { engine: "own", cases: {} };
  try {
    if (!app.ok) throw new Error("the program did not print its address");
    const tok = { "X-Buriti-Token": app.token };
    const set = await call(app.port, "GET", "/api/settings", undefined, tok);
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
    const key = fs.readFileSync(path.join(home, "api-key.txt"), "utf8").trim();
    await ask(app.port, { Authorization: "Bearer " + key }, save, out, {});
    await call(app.port, "POST", "/api/engine/stop", undefined, tok).catch(() => {});
  } catch (e) { out.error = String(e.message || e).split(home).join("<home>").slice(0, 300); }
  finally { await app.stop().catch(() => {}); try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {} }
  save(out);
  return out;
}
async function llama(o, save) {
  const port = await freePort();
  const out = { engine: "llama.cpp", cases: {} };
  const child = spawn(o.llama, ["-m", o.model, "-t", String(o.threads), "--host", "127.0.0.1", "--port", String(port), "-c", "2048", "--jinja", "--no-webui"], { stdio: ["ignore", "ignore", "pipe"], windowsHide: true });
  let err = "", exited = null;
  child.stderr.on("data", (c) => { err = (err + c.toString("utf8")).slice(-4000); });
  child.on("exit", (code) => { exited = code; });
  try {
    const t0 = Date.now();
    let ok = false;
    while (Date.now() - t0 < 1200000 && exited === null) {
      try { const h = await call(port, "GET", "/health", undefined, {}, 3000); if (h.status === 200) { ok = true; break; } } catch (_) {}
      await sleep(1000);
    }
    if (!ok) throw new Error("llama-server did not get ready" + (exited !== null ? " (it ended with code " + exited + ")" : "") + ": " + err.split(/\r?\n/).filter((l) => /error|fail|unknown|unsupported/i.test(l)).slice(-3).join(" | ").slice(0, 300));
    await ask(port, {}, save, out, { top_k: 1, repeat_penalty: 1, cache_prompt: false });
  } catch (e) { out.error = String(e.message || e).slice(0, 400); }
  finally { if (exited === null) { try { child.kill(); } catch (_) {} } for (let i = 0; i < 50 && exited === null; i++) await sleep(100); }
  save(out);
  return out;
}
async function main() {
  const o = options(process.argv.slice(2));
  const R = { tool: "compare-toolcall/1", model: path.basename(o.model), cases: CASES, date: new Date().toISOString() };
  const write = () => fs.writeFileSync(o.out, JSON.stringify(R, null, 1));
  if (o.only !== "llama") { R.own = await own(o, (x) => { R.own = x; write(); }); await sleep(5000); }
  if (o.only !== "own") R.llama = await llama(o, (x) => { R.llama = x; write(); });
  R.read = {};
  for (const c of CASES) R.read[c.id] = { own: R.own ? judge(R.own.cases[c.id]) : undefined, llama: R.llama ? judge(R.llama.cases[c.id]) : undefined };
  write();
  console.log(R.model + (R.own && R.own.error ? "; own: " + R.own.error : "") + (R.llama && R.llama.error ? "; llama.cpp: " + R.llama.error : ""));
  for (const c of CASES) console.log("  " + c.id + "\n    own:   " + R.read[c.id].own + "\n    llama: " + R.read[c.id].llama);
}
if (require.main === module) main().catch((e) => { console.error("compare-toolcall failed: " + e.message); process.exit(1); });
module.exports = { judge, keep };
