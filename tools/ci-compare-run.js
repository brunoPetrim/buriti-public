// Runner of the llama.cpp comparison workflows (compare-llama-*.yml, D164): own engine against llama.cpp b13683, one model per job.
//   node tools/ci-compare-run.js plan --suite dense|formats|moe-code|embed-rerank [--models a,b] [--macos true] [--mistral true] [--formats a,b] [--extended true]
//        prints `matrix=<json>` (for $GITHUB_OUTPUT) and the same on stdout: one entry per (model, platform)
//   node tools/ci-compare-run.js run --model <id> [--formats a,b] [--float true] [--rounds 5] [--cool 15] [--out ci-out] [--bin target/debug/buriti] ...
//        downloads the reviewed llama.cpp, the model files (SHA-256 checked), runs the comparison, writes <out>/compare.json
// It starts only: OUR program (the executable `cargo build --locked` made), `cargo test ... dump_tokens` (our own code, for the token ids),
// and, from the verified package, `llama-server` and `llama-bench` on 127.0.0.1 (tools/ci-llama.js refuses anything else).
// Nothing here edits anything outside --out and --data.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawn, execFileSync } = require("child_process");
const L = require("./ci-llama.js");
const { expandList } = require("./ci-list.js");
const C = require("./ci-compare.js");
const smoke = require("./app-smoke.js");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const GiB = 2 ** 30;
const PLATFORMS = { "ubuntu-latest": "Linux x86-64 (AVX2)", "ubuntu-24.04-arm": "Linux ARM64 (NEON)", "macos-15": "macOS Apple Silicon ARM64 (NEON)" };

// ---------------------------------------------------------------- the fixed prompts (the same as tools/compare-logits.ps1 and tools/compare-tokens.ps1)
const LOGIT_TEXTS = [
  "The capital of France is",
  "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
  "Once upon a time, in a small village near the sea,",
  "The year 2024 had 366 days, and 12345 divided by 5 is",
];
const CHAT_CONVS = [
  [{ role: "user", content: "Hello! What is 12345 + 678?" }],
  [{ role: "system", content: "You are a pirate." }, { role: "user", content: "Say hi" }, { role: "assistant", content: "Arr, hi!" }, { role: "user", content: "Again, please." }],
  [{ role: "user", content: "Explique em uma frase o que é um modelo de linguagem." }],
  [{ role: "user", content: "Write a Python function that reverses a string, and explain it in one sentence." }],
  [{ role: "user", content: "What is the capital of Brazil, and what is 17 times 23?" }],
];
// the token texts of compare-tokens.ps1 (JSON escapes kept so that the file stays ASCII)
const TOKEN_TEXTS = JSON.parse('["The quick brown fox jumps over the lazy dog.","Hello, world! It\'s a test: don\'t, can\'t, we\'ll, I\'M, THEY\'RE.","Numbers: 12345 and 6789012, 3.14159, 1,000,000 and 007.","def fib(n):\\n    if n <= 1:\\n        return n\\n    return fib(n-1) + fib(n-2)\\n","Ol\\u00e1, tudo bem? A\\u00e7\\u00e3o, cora\\u00e7\\u00e3o, \\u00f1and\\u00fa, \\u00fcber, na\\u00efve caf\\u00e9.","Emoji \\ud83d\\ude00\\ud83c\\udf89 and \\u4e2d\\u6587\\u5b57\\u7b26 and \\u0440\\u0443\\u0441\\u0441\\u043a\\u0438\\u0439 \\u0442\\u0435\\u043a\\u0441\\u0442 and \\u0627\\u0644\\u0639\\u0631\\u0628\\u064a\\u0629.","  leading spaces,   multiple    spaces   and trailing   ","line1\\nline2\\r\\n\\r\\nline4\\n\\n\\n  indented\\n","x=1;y=22;z=333;w=4444;url=https://example.com/a?b=1&c=2#d","<|begin_of_text|> <|eot_id|> <|im_end|> <start_of_turn> [INST] not special when typed by a user","tab\\tseparated\\tvalues\\tand \\u00a0 nbsp"]');
// the three conversations that the Rust test `dump_tokens` renders (src/native/model.rs); the order matters
const TOKEN_CONVS = [
  [{ role: "user", content: "Hello! What is 12345 + 678?" }],
  [{ role: "system", content: "  You are a pirate.  " }, { role: "user", content: "Say hi" }, { role: "assistant", content: "Arr, hi!" }, { role: "user", content: "Again, please." }],
  [{ role: "user", content: "What is 2+2?" }, { role: "assistant", content: "<think>\nThe user asks a sum.\n</think>\n\n4." }, { role: "user", content: "And 3+3?" }],
];
const EMBED_TEXTS = [
  "The capital of France is Paris.", "Paris is the capital and largest city of France.", "Berlin is the capital of Germany.",
  "A recipe for chocolate cake needs flour, sugar, eggs and cocoa.", "Bake the cake for 35 minutes at 180 degrees.",
  "A capital de França é Paris.", "def add(a, b):\n    return a + b", "How do I reverse a string in Python?", "SELECT name FROM users WHERE age > 30;", "12345 + 678 = 13023",
];
const RERANK_SETS = [
  { query: "What is the capital of France?", documents: ["Paris is the capital and largest city of France.", "Berlin is the capital of Germany and its largest city.", "Photosynthesis lets plants turn light into chemical energy.", "The Eiffel Tower is in Paris and was finished in 1889.", "Bananas are rich in potassium."], relevant: 0 },
  { query: "Qual é a capital do Brasil?", documents: ["A capital do Brasil é Brasília, inaugurada em 1960.", "A capital da Argentina é Buenos Aires.", "A mitocôndria é a organela que produz energia na célula.", "O Rio de Janeiro foi a capital do Brasil até 1960.", "O futebol é muito popular no país."], relevant: 0 },
  { query: "How do I reverse a string in Python?", documents: ["Use slicing: s[::-1] returns the reversed string.", "A Python list is a mutable ordered sequence.", "The Pacific is the largest ocean on Earth.", "Strings in Python are immutable sequences of characters.", "Reverse gear is used to move a car backwards."], relevant: 0 },
];

// ---------------------------------------------------------------- small helpers
const arg = (a, n, d) => { const i = a.indexOf("--" + n); return i >= 0 && a[i + 1] !== undefined ? a[i + 1] : d; };
// `--name` alone, or `--name true|yes|1|on`, is on; `--name false` is off; absent = the default
const flag = (a, n, d = false) => { const i = a.indexOf("--" + n); if (i < 0) return d; const v = a[i + 1]; return v === undefined || v.startsWith("--") ? true : /^(1|true|yes|on)$/i.test(v); };
const log = (...x) => console.log("[compare]", ...x);
// planted defects, tests only (BURITI_PLANT_A77_CMP): 1 = the error against the float run keeps a position whose prompt differs (the old behaviour)
const plantRun = (n) => Number(process.env.BURITI_PLANT_A77_CMP || 0) === n;
function freeGiB(dir) { try { const s = fs.statfsSync(dir); return (s.bavail * s.bsize) / GiB; } catch (_) { return Infinity; } }
// The big models and the float controls of compare-llama-big.yml (a76) live in their own manifest, tools/ci-big-manifest.json (same entry shape,
// checked by tools/ci-big.js); they are added to the table here so that `run --model <id>` finds them. An id of ci-compare-models.json always
// wins: the big manifest can add a model, never change one (tools/ci-big.js refuses a manifest that repeats an id).
function loadModels() {
  const base = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8"));
  const bigPath = path.join(__dirname, "ci-big-manifest.json");
  if (!fs.existsSync(bigPath)) return base;
  const big = JSON.parse(fs.readFileSync(bigPath, "utf8"));
  return { ...base, models: { ...(big.models || {}), ...base.models } };
}
function tryRun(cmd, args) { try { return execFileSync(cmd, args, { encoding: "utf8", timeout: 10000, stdio: ["ignore", "pipe", "ignore"] }); } catch (_) { return null; } }
function machineNow() {
  return C.collectMachine({ platform: process.platform, arch: process.arch, cpus: os.cpus(), totalmem: os.totalmem(), readFile: (p) => { try { return fs.readFileSync(p, "utf8"); } catch (_) { return null; } }, run: tryRun });
}
// data.tsv is read by tools/ci-report.js (real_models.data)
function noteData(out, name, status, msg) { try { fs.mkdirSync(out, { recursive: true }); fs.appendFileSync(path.join(out, "data.tsv"), `${name}\t${status}\t${String(msg).replace(/[\t\r\n]+/g, " ")}\n`); } catch (_) {} }

// ---------------------------------------------------------------- plan (the matrix of a workflow)
// `all` anywhere in the formats list (any case) is handed on as the single word "all"; runChatModel expands it from the files of the model
const normFormats = (f) => (f && expandList(f).all ? "all" : f || "");
function planMatrix(models, o) {
  const include = [];
  const oses = o.oses ? String(o.oses).split(",").map((s) => s.trim()).filter(Boolean) : null;
  const badOs = (oses || []).filter((x) => !PLATFORMS[x]);
  if (badOs.length) throw new Error(`unknown runner(s): ${badOs.join(", ")}; known: ${Object.keys(PLATFORMS).join(", ")}`);
  // `all` (any case, alone or inside the list) = every model of the suite (an opt-in model still needs its own input); tools/ci-list.js
  const wantedList = o.models ? expandList(o.models) : null;
  const wanted = wantedList && !wantedList.all ? wantedList.items : null;
  const unknown = (wantedList ? wantedList.items : []).filter((w) => !models[w] || models[w].suite !== o.suite);
  if (unknown.length) throw new Error(`unknown model(s) for suite ${o.suite}: ${unknown.join(", ")}; known: ${Object.keys(models).filter((k) => models[k].suite === o.suite).join(", ")}`);
  for (const [id, m] of Object.entries(models)) {
    if (m.suite !== o.suite) continue;
    if (m.opt_in && !o[m.opt_in]) continue; // an opt-in model (Mistral 7B) runs only when its input is on, even if it is named
    if (wanted && !wanted.includes(id)) continue;
    for (const p of m.platforms || Object.keys(PLATFORMS)) {
      if (oses && !oses.includes(p)) continue; // the runner boxes of the workflow
      if (p === "macos-15" && o.suite === "moe-code" && !o.macos && !oses) continue; // "Linux first" (an explicit runner choice wins)
      include.push({ model: id, os: p, name: `${m.title.split(" (")[0]} on ${PLATFORMS[p]}`, formats: normFormats(o.formats), extended: !!o.extended });
    }
  }
  return { include };
}

// ---------------------------------------------------------------- diagnostic switches of the own engine (environment only)
const DIAG_KEEP = 24;
// An empty value counts as "set" for BURITI_DIAG in the program (it tests presence), and a workflow input that is off arrives as an empty
// string: remove the empty ones so that "off" really is off. Returns the names it removed.
function normalizeDiagEnv(env = process.env) {
  const removed = [];
  for (const k of ["BURITI_DIAG", "BURITI_NEON_MODE"]) if (env[k] === "") { delete env[k]; removed.push(k); }
  return removed;
}
// The per-phase timing lines the own engine prints with BURITI_DIAG=1 (src/native/mod.rs: "[native] diag prefill ...", "[native] diag: <format>: ...",
// "[native] diag: outside the multiplications: ..."): only those, the LAST n of them, at most 220 characters each, and never a line that holds a
// path (a Windows drive, a home folder or a temp folder).
const DIAG_RE = /^\[native\] diag\b/;
const PATH_RE = /(?:[A-Za-z]:[\/]|\/(?:home|Users|tmp|var|private|runner|opt|usr)\/|\\)/;
function diagLines(text, n = DIAG_KEEP) {
  const out = String(text || "").split(/\r?\n/).map((l) => l.replace(/^\s*\d{4}-\d\d-\d\dT[\d:.]+Z\s+/, "")).filter((l) => DIAG_RE.test(l) && !PATH_RE.test(l)).map((l) => l.slice(0, 220));
  return n > 0 ? out.slice(-n) : [];
}
// the lines the program prints once, naming the kernels it chose: NEON, VNNI, AVX-512, Accelerate, joined by " | " ("[native] NEON kernels: dotprod (sdot) (dotprod detected, self-test passed)")
function neonModeLine(text) {
  const l = String(text || "").split(/\r?\n/).filter((x) => /^\[native\] (NEON kernels:|x86 kernels:|x86 VNNI kernels:|x86 512-bit kernels:|Accelerate failed|prompt reading through|prompt on this Mac:)/.test(x) && !PATH_RE.test(x));
  return l.length ? [...new Set(l)].map((x) => x.slice(0, 200)).join(" | ") : null;
}

// ---------------------------------------------------------------- the own engine, driven over its HTTP API
class OwnApp {
  // `env` (optional, a37 perf-arm): extra environment variables for THIS process of the program, on top of the inherited ones
  constructor({ exe, home, threads, port, env }) { this.exe = exe; this.home = home; this.threads = threads; this.port = port; this.env = env || {}; this.app = null; this.key = ""; }
  async start() {
    fs.mkdirSync(path.join(this.home, "models"), { recursive: true });
    this.app = await smoke.launch({ exe: this.exe, env: { BURITI_HOME: this.home, BURITI_PORT: String(this.port || (await L.freePort())), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(this.home, "key.bin"), ...this.env }, timeoutMs: 90000 });
    if (!this.app.ok) throw new Error("the program did not print its address: " + this.app.log().slice(0, 200).replace(/\s+/g, " "));
    this.base = `http://127.0.0.1:${this.app.port}`;
    return this;
  }
  async api(method, p, body, { timeoutMs = 60000, key = false } = {}) {
    const headers = key ? { Authorization: "Bearer " + this.apiKey() } : { "X-Buriti-Token": this.app.token };
    if (body !== undefined) headers["content-type"] = "application/json";
    const r = await fetch(this.base + p, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) });
    const t = await r.text();
    let j = null;
    try { j = JSON.parse(t); } catch (_) {}
    return { status: r.status, j, text: t };
  }
  apiKey() {
    if (!this.key) { try { this.key = fs.readFileSync(path.join(this.home, "api-key.txt"), "utf8").trim(); } catch (_) {} }
    if (!this.key) throw new Error("no api-key.txt in the data folder");
    return this.key;
  }
  async v1(method, p, body, o = {}) { const r = await this.api(method, p, body, { ...o, key: true }); if (r.status !== 200) throw new Error(`own engine ${method} ${p}: HTTP ${r.status} ${r.text.slice(0, 160)}`); return r.j; }
  // select the model (a file inside <home>/models) for the own engine on the CPU, with a fixed thread count, and wait until it is ready
  // `settings` (optional, a37 perf-arm): extra fields of the settings PUT, for example { kv_type: "q8_0" }
  async loadModel(file, { ctx = 2048, readyMs = 600000, settings = {} } = {}) {
    const abs = path.isAbsolute(file); // a file outside the models folder (local dry runs only): the program uses it where it is
    const s = await this.api("GET", "/api/settings");
    const put = await this.api("PUT", "/api/settings", { ...(s.j || {}), engine_kind: "native", model: abs ? "" : file, model_path: abs ? file : "", threads: this.threads, ctx_size: ctx, processor: "cpu", gpu_layers: 0, ...settings });
    if (put.status !== 200) throw new Error("settings not accepted: " + put.status + " " + put.text.slice(0, 160));
    await this.api("POST", "/api/engine/start");
    const t0 = Date.now();
    for (;;) {
      const st = await this.api("GET", "/api/engine/status");
      const state = st.j && st.j.state;
      if (state === "ready") return Math.round((Date.now() - t0) / 100) / 10;
      if (state === "error") throw new Error("the own engine failed to load the model: " + String((st.j && st.j.message) || "").slice(0, 200));
      if (Date.now() - t0 > readyMs) throw new Error("the own engine was not ready in time");
      await sleep(500);
    }
  }
  // `kwargs` (optional): chat_template_kwargs, the same spelling llama-server reads (src/openai.rs `parse_enable_thinking` reads
  // chat_template_kwargs.enable_thinking first). Absent = the program's default.
  async chatTop(messages, top = 20, kwargs) {
    const j = await this.v1("POST", "/v1/chat/completions", { messages, max_tokens: 1, temperature: 0, logprobs: true, top_logprobs: top, stream: false, ...(kwargs ? { chat_template_kwargs: kwargs } : {}) }, { timeoutMs: 300000 });
    const c = j.choices && j.choices[0] && j.choices[0].logprobs && j.choices[0].logprobs.content && j.choices[0].logprobs.content[0];
    if (!c || !Array.isArray(c.top_logprobs)) throw new Error("own engine: no top_logprobs in the chat answer");
    return { prompt_tokens: j.usage && j.usage.prompt_tokens, top: c.top_logprobs.map((t) => ({ token: t.token, bytes: t.bytes, lp: t.logprob })) };
  }
  async textTop(prompt, n = 5) {
    const j = await this.v1("POST", "/v1/completions", { prompt, max_tokens: 1, temperature: 0, logprobs: n, stream: false }, { timeoutMs: 300000 });
    const lp = j.choices && j.choices[0] && j.choices[0].logprobs;
    const tops = lp && lp.top_logprobs && lp.top_logprobs[0];
    if (!tops) throw new Error("own engine: no top_logprobs in the completion answer");
    return { prompt_tokens: j.usage && j.usage.prompt_tokens, top: Object.entries(tops).map(([token, v]) => ({ token, lp: v })) };
  }
  // one streamed completion: time of the first and of the last content chunk, and the token counts of the usage block
  async streamCompletion(prompt, maxTokens) {
    const t0 = Date.now();
    const r = await fetch(this.base + "/v1/completions", { method: "POST", headers: { Authorization: "Bearer " + this.apiKey(), "content-type": "application/json" }, body: JSON.stringify({ prompt, max_tokens: maxTokens, temperature: 0, stream: true, stream_options: { include_usage: true } }), signal: AbortSignal.timeout(900000) });
    if (r.status !== 200) throw new Error("own engine /v1/completions: HTTP " + r.status + " " + (await r.text()).slice(0, 120));
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "", first = null, last = null, chunks = 0, usage = null;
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
        if (d === "[DONE]") continue;
        let j;
        try { j = JSON.parse(d); } catch (_) { continue; }
        if (j.usage) usage = j.usage;
        const c = j.choices && j.choices[0] && j.choices[0].text;
        if (c) { const now = Date.now(); if (first === null) first = now; last = now; chunks++; }
      }
    }
    return { start: t0, first_ms: first === null ? null : first - t0, last_ms: last === null ? null : last - t0, chunks, usage };
  }
  async embeddings(model, input) { const j = await this.v1("POST", "/v1/embeddings", { model, input }, { timeoutMs: 600000 }); return j.data.slice().sort((a, b) => a.index - b.index).map((d) => d.embedding); }
  async rerank(model, query, documents) { const j = await this.v1("POST", "/v1/rerank", { model, query, documents, return_documents: false }, { timeoutMs: 600000 }); const s = new Array(documents.length).fill(null); for (const r of j.results) s[r.index] = r.relevance_score; return s; }
  // the per-phase lines of BURITI_DIAG=1 (diag_phases input of the workflows): the last N, English, no paths (see diagLines)
  diagLines(n = DIAG_KEEP) { return this.app ? diagLines(this.app.log(), n) : []; }
  logLines() { return this.app ? this.app.log().split(/\r?\n/).filter((l) => /\[native\]|neon|avx2|self-?test|panic|panicked/i.test(l)).slice(0, 12).map((l) => l.slice(0, 200)) : []; }
  async stop() { if (this.app) { try { await this.api("POST", "/api/engine/stop", undefined, { timeoutMs: 15000 }); } catch (_) {} const x = await this.app.stop(); this.app = null; return x; } return null; }
}

// ---------------------------------------------------------------- model files (SHA-256 checked before use)
// a file entry with a `revision` is downloaded from that commit of the repository, not from `main` (the URL in the json stays equal to src/catalog/data.json)
const pinnedUrl = (spec) => (spec.revision ? spec.url.replace("/resolve/main/", `/resolve/${spec.revision}/`) : spec.url);
async function fetchFile(spec, dest, out, label) {
  if (fs.existsSync(dest)) {
    const got = await L.sha256File(dest);
    if (got === spec.sha256) { noteData(out, label, "verified", `already present, SHA-256 ${got}`); return dest; }
    fs.unlinkSync(dest);
  }
  try {
    const r = await L.downloadVerified(pinnedUrl(spec), dest, { sha256: spec.sha256, bytes: spec.bytes }, { hostSuffixes: ["huggingface.co"], log });
    noteData(out, label, "verified", `${spec.source}; ${r.bytes} bytes; SHA-256 ${r.sha256}; ${r.seconds} s`);
    return dest;
  } catch (e) {
    noteData(out, label, "failed", e.message);
    throw e;
  }
}

// LOCAL dry runs only (--local LABEL=path): a hard link to a file that is already on this disk is put in the models folder, so that the own
// engine finds it by name; nothing is downloaded. Returns null when no local file was given for the label.
function localLink(ctx, label, f) {
  const src = ctx.local && ctx.local[label];
  if (!src) return null;
  const dest = path.join(ctx.home, "models", f.file);
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  if (!fs.existsSync(dest)) fs.linkSync(src, dest);
  return dest;
}

// ---------------------------------------------------------------- the data of one engine on one file
// plan of positions: raw text cuts and chat conversations
function cutWords(text, fracs) {
  const w = text.split(" ");
  const cuts = new Set();
  for (const f of fracs) { const n = Math.max(2, Math.round(w.length * f)); if (n < w.length) cuts.add(w.slice(0, n).join(" ")); }
  cuts.add(text);
  return [...cuts];
}
// The thinking switch of a chat request, THE SAME on both sides. An entry of the model table may say `"thinking": false` (or true): both
// engines are then asked with chat_template_kwargs { enable_thinking: <that> } (llama-server: /apply-template and /v1/chat/completions; the own
// engine: /v1/chat/completions, and BURITI_TEST_THINKING for the ids of `dump_tokens`). Absent = nothing is sent and each side uses its own
// default, as before. Why: llama-server b13683 defaults to thinking ON and the own engine writes the Gemma 4 prompt with thinking off, so the
// Gemma 4 template got a `<|think|>` system turn (7 tokens) on one side only: a different REQUEST, reported as "chat prompt ids 0 of 3" and
// every chat position excluded (compare-llama-big #3, 2027-01-02).
const thinkingKwargs = (t) => (typeof t === "boolean" ? { enable_thinking: t } : undefined);
function buildPlan(spec) {
  const texts = [];
  LOGIT_TEXTS.forEach((t, i) => cutWords(t, [0.4, 0.75]).forEach((c, j) => texts.push({ id: `t${i}.${j}`, text: c })));
  const th = typeof spec.thinking === "boolean" ? { thinking: spec.thinking } : {};
  const chats = spec.no_chat_template ? [] : CHAT_CONVS.map((m, i) => ({ id: `c${i}`, messages: m, ...th }));
  // `chat_thinking_extra` (default off; needs `thinking`): the first conversation once more with the OTHER setting, on both sides
  if (chats.length && spec.chat_thinking_extra === true && typeof spec.thinking === "boolean") chats.push({ id: spec.thinking ? "c0.think-off" : "c0.think-on", messages: CHAT_CONVS[0], thinking: !spec.thinking });
  return { texts, chats };
}

async function collectLlama(server, plan, spec, tokenTexts, wantTokens) {
  const r = { tokens: null, text: {}, chat: {} };
  if (wantTokens) {
    r.tokens = { texts: [], chats: [] };
    for (const t of tokenTexts) r.tokens.texts.push((await server.tokenize(t, { addSpecial: false, parseSpecial: false })).join(","));
    if (!spec.no_chat_template) for (const c of TOKEN_CONVS) { const p = await server.applyTemplate(c, thinkingKwargs(spec.thinking)); r.tokens.chats.push((await server.tokenize(p, { addSpecial: true, parseSpecial: true })).join(",")); }
  }
  for (const p of plan.texts) { const x = await server.completionTop(p.text, 10); r.text[p.id] = { prompt_tokens: x.tokens_evaluated, top: x.top }; }
  for (const p of plan.chats) { const x = await server.chatTop(p.messages, 20, thinkingKwargs(p.thinking)); r.chat[p.id] = x; }
  // what llama.cpp puts in front of a raw prompt: /completion tokenizes a text prompt with the special tokens of the file (a BOS when
  // `tokenizer.ggml.add_bos_token` says so); /tokenize without them is the plain text. Only read by rawPromptNote.
  if (plan.texts.length) try {
    const t = plan.texts[0].text;
    r.raw_probe = { special: await server.tokenize(t, { addSpecial: true, parseSpecial: true }), plain: await server.tokenize(t, { addSpecial: false, parseSpecial: false }) };
  } catch (_) {}
  return r;
}
async function collectOwn(app, plan) {
  const r = { text: {}, chat: {} };
  for (const p of plan.texts) r.text[p.id] = await app.textTop(p.text, 5);
  for (const p of plan.chats) r.chat[p.id] = await app.chatTop(p.messages, 20, thinkingKwargs(p.thinking));
  return r;
}
// When EVERY raw text position was left out because llama.cpp evaluated more prompt tokens than the own engine, say what llama.cpp put in
// front (from the probe of collectLlama). One line for the report, or null. It changes no number: the positions stay excluded.
function rawPromptNote(own, llama, plan) {
  const both = plan.texts.filter((p) => own.text[p.id] && llama.text[p.id] && typeof own.text[p.id].prompt_tokens === "number" && typeof llama.text[p.id].prompt_tokens === "number");
  if (!both.length) return null;
  const d = both.map((p) => llama.text[p.id].prompt_tokens - own.text[p.id].prompt_tokens);
  if (!d.every((x) => x === d[0]) || d[0] === 0) return null;
  const pr = llama.raw_probe;
  let front = "";
  if (pr && Array.isArray(pr.special) && Array.isArray(pr.plain)) {
    const n = pr.special.length - pr.plain.length;
    const tail = n > 0 && pr.special.slice(n).join(",") === pr.plain.join(",");
    front = tail ? `; llama.cpp starts a raw prompt with token id(s) ${pr.special.slice(0, n).join(",")} that the plain text does not have (the BOS the file asks for)`
      : n === 0 ? "; llama.cpp adds no special token to a raw prompt (its /tokenize with and without special tokens agree)" : "";
  }
  return `raw text prompts: on all ${both.length} positions llama.cpp evaluated ${Math.abs(d[0])} token(s) ${d[0] > 0 ? "MORE" : "FEWER"} than the own engine${front}. The two engines did not read the same raw prompt: no text position is compared`;
}

// own engine vs llama.cpp on the same positions
function compareLogits(own, llama, plan) {
  const excluded = [];
  const text = [], chat = [];
  for (const p of plan.texts) {
    const a = own.text[p.id], b = llama.text[p.id];
    if (!a || !b) continue;
    // the same prompt must give the same number of prompt tokens (a BOS added by one side only would be a false alarm)
    if (typeof a.prompt_tokens === "number" && typeof b.prompt_tokens === "number" && a.prompt_tokens !== b.prompt_tokens) { excluded.push(`${p.id}: prompt tokens differ (own ${a.prompt_tokens}, llama.cpp ${b.prompt_tokens})`); continue; }
    text.push(C.positionStats(a.top, b.top, { k: 5, mode: "string" }));
  }
  for (const p of plan.chats) {
    const a = own.chat[p.id], b = llama.chat[p.id];
    if (!a || !b) continue;
    if (typeof a.prompt_tokens === "number" && typeof b.prompt_tokens === "number" && a.prompt_tokens !== b.prompt_tokens) { excluded.push(`${p.id}: chat prompt tokens differ (own ${a.prompt_tokens}, llama.cpp ${b.prompt_tokens})`); continue; }
    chat.push(C.positionStats(a.top, b.top, { k: 10, mode: "bytes" }));
  }
  const out = {};
  if (chat.length) out.chat = C.aggregate(chat, 10);
  if (text.length) out.text = C.aggregate(text, 5);
  return { logits: out, excluded };
}
// Two runs read the same prompt at a position only when their prompt-token counts are equal (the counts are what the two APIs return; a
// count that one side does not give cannot refuse the position, as in compareLogits).
const samePrompt = (a, b) => plantRun(1) || !(typeof a.prompt_tokens === "number" && typeof b.prompt_tokens === "number" && a.prompt_tokens !== b.prompt_tokens);
// the error of an engine's quantized file against a float reference: chat positions with top-10, text with top-5. A position whose prompt
// differs between the two runs is NOT compared (logits of different prompts are not an error of the file): it is named in `dropped`.
// `only` (optional): { chat: Set of ids, text: Set of ids }, the positions to use.
function errorAgainst(data, ref, plan, only) {
  const chat = [], text = [], dropped = [], used = { chat: [], text: [] };
  for (const [kind, list, acc, opt] of [["chat", plan.chats, chat, { k: 10, mode: "bytes" }], ["text", plan.texts, text, { k: 5, mode: "string" }]]) {
    for (const p of list) {
      const a = data[kind][p.id], b = ref[kind][p.id];
      if (!a || !b || (only && !only[kind].has(p.id))) continue;
      if (!samePrompt(a, b)) { dropped.push(`${p.id}: prompt tokens differ (${a.prompt_tokens} against ${b.prompt_tokens} in the float run)`); continue; }
      acc.push(C.positionStats(a.top, b.top, opt));
      used[kind].push(p.id);
    }
  }
  return { chat: chat.length ? C.aggregate(chat, 10) : null, text: text.length ? C.aggregate(text, 5) : null, used, dropped };
}
// The "error against the float file" of one quantized file: each engine's run of the file against llama.cpp's run of the FLOAT file, on the
// positions where ALL THREE runs read the same prompt (so the two means are over the same positions and the ratio means something).
// Chat positions when at least one is left, else the text positions, else no ratio at all. Never a ratio over different prompts: the first
// float controls of Gemma 4 E2B and SEA-LION v5 E2B published 6.45 and 8.05 that way (compare-llama-big #3, 2027-01-02).
function errorVsFloat(odata, ldata, ref, plan) {
  const ok = { chat: new Set(), text: new Set() }, left = [];
  for (const [kind, list] of [["chat", plan.chats], ["text", plan.texts]]) for (const p of list) {
    const o = odata[kind][p.id], l = ldata[kind][p.id], f = ref[kind][p.id];
    if (!o || !l || !f) continue;
    if (samePrompt(o, f) && samePrompt(l, f)) ok[kind].add(p.id);
    else left.push(`${p.id} (own ${o.prompt_tokens}, llama.cpp ${l.prompt_tokens}, float run ${f.prompt_tokens})`);
  }
  const eo = errorAgainst(odata, ref, plan, ok), el = errorAgainst(ldata, ref, plan, ok);
  const dropped_note = left.length ? `${left.length} position(s) left out because the prompt tokens differ between the runs: ${left.slice(0, 6).join(", ")}${left.length > 6 ? ", ..." : ""}` : undefined;
  const head = eo.chat && el.chat ? { own: eo.chat, llama: el.chat, kind: "chat top-10", positions: eo.chat.positions } : eo.text && el.text ? { own: eo.text, llama: el.text, kind: "text top-5", positions: eo.text.positions } : null;
  if (!head) return { computed: false, why: left.length ? `not computed: no position where the three runs read the same prompt (${dropped_note})` : "not computed: no position in common with the float run" };
  return { computed: true, value: { ...head, dropped: left.length, dropped_note, ratio: C.errorRatio(head.own, head.llama), definition: "mean |dlogprob| of each engine's file against llama.cpp's float (F16) run of the same prompts, over the positions where the three runs have the same prompt tokens; ratio = own / llama.cpp" } };
}

// ---------------------------------------------------------------- token ids (own code: the ignored test dump_tokens)
async function ownTokenIds({ cargo, repo, model, texts, thinking, timeoutMs = 3600000, cargoArgs = ["test", "--locked", "--bin", "buriti", "dump_tokens", "--", "--ignored", "--nocapture"] }) {
  const tf = path.join(os.tmpdir(), "buriti-token-texts.json");
  fs.writeFileSync(tf, JSON.stringify(texts || TOKEN_TEXTS));
  return new Promise((resolve) => {
    // `thinking` (the entry's switch): dump_tokens renders the chat prompts with thinking off when BURITI_TEST_THINKING=0 (src/native/model.rs)
    const p = spawn(cargo, cargoArgs, { cwd: repo, env: { ...process.env, BURITI_TEST_MODEL: model, BURITI_TEST_FILE: tf, ...(typeof thinking === "boolean" ? { BURITI_TEST_THINKING: thinking ? "1" : "0" } : {}) }, stdio: ["ignore", "pipe", "pipe"] });
    let o = "";
    p.stdout.on("data", (d) => (o += d));
    p.stderr.on("data", (d) => (o += d));
    const timer = setTimeout(() => { try { p.kill("SIGKILL"); } catch (_) {} }, timeoutMs);
    p.on("error", (e) => { clearTimeout(timer); resolve({ ok: false, why: "could not start cargo: " + e.message }); });
    p.on("close", (code) => {
      clearTimeout(timer);
      const texts = {}, chats = {}, chatTexts = {};
      for (const l of o.split(/\r?\n/)) {
        let m;
        if ((m = /^TOK (\d+) (.*)$/.exec(l))) texts[+m[1]] = m[2].trim();
        else if ((m = /^CHATIDS (\d+) (.*)$/.exec(l))) chats[+m[1]] = m[2].trim();
        else if ((m = /^CHAT (\d+) (.*)$/.exec(l))) chatTexts[+m[1]] = m[2];
      }
      if (code !== 0 || !Object.keys(texts).length) resolve({ ok: false, why: `cargo test dump_tokens exit ${code}: ${o.split(/\r?\n/).filter((x) => /error|panicked/.test(x)).slice(0, 3).join(" | ").slice(0, 300) || "no TOK lines"}` });
      else resolve({ ok: true, texts, chats });
    });
  });
}
function compareTokens(own, llama, spec) {
  const r = { status: "measured", texts_total: llama.texts.length, texts_identical: 0, chat_total: spec.no_chat_template ? 0 : llama.chats.length, chat_identical: 0, first_difference: null };
  llama.texts.forEach((ids, i) => { if (own.texts[i] === ids) r.texts_identical++; else if (!r.first_difference) r.first_difference = `text ${i}: own ${String(own.texts[i]).slice(0, 80)} / llama.cpp ${ids.slice(0, 80)}`; });
  if (!spec.no_chat_template) llama.chats.forEach((ids, i) => { if (own.chats[i] === ids) r.chat_identical++; else if (!r.first_difference) r.first_difference = `chat ${i}: own ${String(own.chats[i]).slice(0, 80)} / llama.cpp ${ids.slice(0, 80)}`; });
  return r;
}

// ---------------------------------------------------------------- speed: interleaved rounds on the same VM
function tokenTextsFor(spec) { return spec.texts_file ? JSON.parse(fs.readFileSync(path.join(__dirname, "..", spec.texts_file), "utf8")) : TOKEN_TEXTS; }
const PARA = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets slowly behind the distant mountains and the birds return to their nests. ";
function prefillPrompt(round) { return Array.from({ length: 14 }, (_, i) => `Paragraph ${round}.${i + 1}: ${PARA}`).join(" ") + "Summarize in one word."; }
async function pairedSpeed({ app, llamaBin, llamaRoot, modelFile, threads, rounds, coolSeconds, genTokens = 64, llamaExtra = [] }) {
  const R = [];
  const res = { status: "measured", rounds: [], conditions: `llama-bench -p 512 -n ${genTokens} -r 1 -t ${threads} against the own engine (prompt of about 560 tokens, ${genTokens} generated tokens, temperature 0), interleaved ${rounds} rounds, ${coolSeconds} s apart, same VM`, gen_tokens: genTokens };
  // warm-up: the own engine reads the model into memory (llama-bench reads it from the same page cache)
  await app.streamCompletion("Write a long story about a fox.", 8).catch(() => {});
  // and llama.cpp's: one discarded llama-bench run (on the runners its first run of a job was often several times slower, 2026-12-20)
  await L.runLlamaBench({ bin: llamaBin, root: llamaRoot, model: modelFile, threads, pp: 512, tg: genTokens, reps: 1, extra: llamaExtra }).catch(() => {});
  for (let r = 1; r <= rounds; r++) {
    if (r > 1) await sleep(coolSeconds * 1000);
    const b = await L.runLlamaBench({ bin: llamaBin, root: llamaRoot, model: modelFile, threads, pp: 512, tg: genTokens, reps: 1, extra: llamaExtra });
    const g = await app.streamCompletion("Write a long story about a fox.", genTokens);
    const gen = g.chunks > 1 && g.usage && g.usage.completion_tokens > 8 && g.last_ms > g.first_ms ? ((g.usage.completion_tokens - 1) * 1000) / (g.last_ms - g.first_ms) : null;
    const pf = await app.streamCompletion(prefillPrompt(r), 1);
    // time to the first token includes ONE generation step: take it out when the generation speed is known
    const pt = pf.usage && pf.usage.prompt_tokens;
    const pre = pt && pf.first_ms ? (pt * 1000) / Math.max(1, pf.first_ms - (gen ? 1000 / gen : 0)) : null;
    R.push({ round: r, llama_ok: b.ok, llama_why: b.ok ? undefined : b.why, llama_pp: b.ok ? b.pp : null, llama_tg: b.ok ? b.tg : null, own_pp: pre, own_tg: gen, own_prompt_tokens: pt || null, own_gen_tokens: g.usage ? g.usage.completion_tokens : null });
    log(`round ${r}: llama.cpp pp ${b.ok ? b.pp.toFixed(1) : "FAILED"} tg ${b.ok ? b.tg.toFixed(2) : "-"} | own pp ${pre ? pre.toFixed(1) : "-"} tg ${gen ? gen.toFixed(2) : "-"}`);
  }
  res.rounds = R;
  res.prefill = C.ratioSummary(R.map((x) => ({ llama: x.llama_pp, own: x.own_pp })));
  res.generation = C.ratioSummary(R.map((x) => ({ llama: x.llama_tg, own: x.own_tg })));
  res.prompt_tokens = { own: R.find((x) => x.own_prompt_tokens) ? R.find((x) => x.own_prompt_tokens).own_prompt_tokens : null, llama: 512 };
  if (!res.prefill.n && !res.generation.n) { res.status = "failed"; res.why = (R.find((x) => x.llama_why) || {}).llama_why || "no valid round"; }
  return res;
}

// ---------------------------------------------------------------- one variant (one file) of a chat model
async function runVariant(ctx, spec, label, file, { floatRef = null, speed = true, tokens = true, keepData = false }) {
  const v = { label, file: path.basename(file), bytes: fs.statSync(file).size, sha256_verified: true, skipped: [] };
  const plan = buildPlan(spec);
  if (typeof spec.thinking === "boolean" && plan.chats.length) v.chat_thinking = `${spec.thinking ? "on" : "off"} on both sides (chat_template_kwargs.enable_thinking=${spec.thinking})${spec.chat_thinking_extra === true ? "; one extra position with the other setting" : ""}`;
  const llamaArgs = ["-m", file, "-t", String(ctx.threads), "-c", "4096", "-np", "1", ...(ctx.llamaDevice ? ["-dev", "none", "-ngl", "0"] : ["-ngl", "0"]), ...(spec.llama_args || [])];
  let ldata, odata, ltok = null;
  const server = new L.LlamaServer({ bin: ctx.llama.server, root: ctx.llama.root, args: llamaArgs });
  try {
    await server.start({ readyMs: spec.llama_ready_ms || 600000 }); // a76: a big file may ask for longer (tools/ci-big-manifest.json)
    v.llama_ready_seconds = server.ready_seconds;
    ldata = await collectLlama(server, plan, spec, tokenTextsFor(spec), tokens);
  } catch (e) {
    v.skipped.push("llama.cpp side failed: " + e.message.slice(0, 240));
    log("llama.cpp side failed:", e.message);
  } finally { await server.stop(); }
  // a76: `own_env` (for example BURITI_NO_REPACK=1 on a file near the RAM of the runner) and `own_ready_ms` come from the entry; absent = as before
  const app = new OwnApp({ exe: ctx.exe, home: ctx.home, threads: ctx.threads, env: spec.own_env });
  try {
    await app.start();
    if (spec.own_env) v.own_engine_env = Object.entries(spec.own_env).map(([k, x]) => `${k}=${x}`).join(" ");
    v.own_load_seconds_noise = await app.loadModel(ctx.local && ctx.local[label] ? file : path.basename(file), { readyMs: spec.own_ready_ms || 600000 });
    odata = await collectOwn(app, plan);
    if (ldata) {
      const cl = compareLogits(odata, ldata, plan);
      v.logits = cl.logits;
      const rn = rawPromptNote(odata, ldata, plan);
      if (rn) v.skipped.push(rn); // before the positions: the report keeps only the first lines
      if (cl.excluded.length) v.skipped.push(...cl.excluded.slice(0, 8).map((x) => "position excluded: " + x));
      if (floatRef && floatRef.llama && floatRef.own) {
        const e = errorVsFloat(odata, ldata, floatRef.llama, plan);
        if (e.computed) v.error_vs_float = e.value;
        else v.error_vs_float_not_computed = e.why;
        const ownF = errorAgainst(odata, floatRef.own, plan);
        if (ownF.chat) v.error_vs_float_own_engine = { own_vs_own_float: ownF.chat, positions: ownF.chat.positions, dropped: ownF.dropped.length };
      }
    }
    if (speed && ldata) v.speed = await pairedSpeed({ app, llamaBin: ctx.llama.bench, llamaRoot: ctx.llama.root, modelFile: file, threads: ctx.threads, rounds: ctx.rounds, coolSeconds: ctx.cool, llamaExtra: ctx.llamaDevice ? ["-dev", "none", "-ngl", "0"] : ["-ngl", "0"] });
    else if (speed) v.speed = { status: "skipped", why: "the llama.cpp side did not run" };
    else v.speed = { status: "skipped", why: "not measured for this file (float reference or not requested)" };
    v.own_engine_log = app.logLines();
    if (process.env.BURITI_DIAG === "1") v.own_engine_diag = app.diagLines();
    const nm = app.app ? neonModeLine(app.app.log()) : null;
    if (nm) v.neon_kernels = nm;
  } catch (e) {
    v.skipped.push("own engine side failed: " + e.message.slice(0, 240));
    log("own engine side failed:", e.message);
  } finally { await app.stop(); }
  if (tokens && ldata && ldata.tokens) {
    if (ctx.cargo) {
      const t = await ownTokenIds({ cargo: ctx.cargo, repo: ctx.repo, model: file, texts: tokenTextsFor(spec), thinking: spec.thinking });
      v.tokens = t.ok ? compareTokens(t, ldata.tokens, spec) : { status: "skipped", why: t.why };
    } else v.tokens = { status: "skipped", why: "token ids were not compared: cargo is not available or --no-tokens was given (the token ids of the own tokenizer come from `cargo test dump_tokens`)" };
  } else if (!tokens) v.tokens = { status: "skipped", why: "same vocabulary as the first file of this model: not repeated" };
  else v.tokens = { status: "skipped", why: "the llama.cpp side did not run" };
  v.verdicts = {
    tokens: C.tokensVerdict(v.tokens),
    logits: v.logits ? (label.startsWith("F16") || label === "float" ? C.logitsVerdictFloat(C.combineLogits(v.logits.chat, v.logits.text)) : C.logitsVerdictQuant(C.combineLogits(v.logits.chat, v.logits.text))) : "not run",
    error_ratio: v.error_vs_float ? C.errorRatioVerdict(v.error_vs_float.ratio) : v.error_vs_float_not_computed ? "not computed" : undefined,
    speed: v.speed && v.speed.status === "measured" ? `prefill ${v.speed.prefill.ratio_of_medians_pct}% (${C.speedLabel(v.speed.prefill.ratio_of_medians_pct, v.speed.prefill.spread_pct)}), generation ${v.speed.generation.ratio_of_medians_pct}% (${C.speedLabel(v.speed.generation.ratio_of_medians_pct, v.speed.generation.spread_pct)})` : "not measured",
  };
  return { v, plan, ldata, odata: keepData ? odata : null };
}

// ---------------------------------------------------------------- the model kinds
// The files to run for one model. Empty = the model's default list; `all` (any case, alone or inside the list) = every non-float file of the model
// (default and extended variants included), from the one table tools/ci-compare-models.json; other names are kept for the caller to validate.
function variantLabels(formats, spec) {
  const fx = formats ? expandList(formats) : null; // commas and/or spaces: the workflow description lists the labels with spaces and people paste them as they are (2026-12-08: six jobs died on 'unknown variant')
  if (!fx || (!fx.all && fx.items.length === 0)) return spec.default_variants || ["Q4_K_M"];
  if (!fx.all) return fx.items;
  const fl = spec.float_variant || "F16";
  return [...new Set([...Object.keys(spec.files).filter((l) => l !== fl), ...fx.items])];
}
async function runChatModel(ctx, id, spec, o) {
  const out = { id, title: spec.title, kind: "chat", variants: [] };
  const models = path.join(ctx.home, "models");
  fs.mkdirSync(models, { recursive: true });
  const labels = variantLabels(o.formats, spec);
  let list = labels.slice();
  if (o.extended && spec.extended_variants) list.push(...spec.extended_variants.filter((x) => !list.includes(x)));
  const unknown = list.filter((l) => !spec.files[l]);
  if (unknown.length) throw new Error(`unknown variant(s) for ${id}: ${unknown.join(", ")}`);
  const fl = spec.float_variant || (spec.files.F16 ? "F16" : null);
  let floatRef = null;
  let first = true;
  if (o.float && fl && spec.files[fl]) {
    const f = spec.files[fl];
    if (freeGiB(models) < f.bytes / GiB + 1.5) out.variants.push({ label: fl, skipped: [`not enough free disk for the float reference (${(f.bytes / GiB).toFixed(1)} GB needed)`], verdicts: {} });
    else {
      try {
        const file = await fetchFile(f, path.join(models, f.file), ctx.out, `${id} ${fl}`);
        const r = await runVariant(ctx, spec, fl, file, { speed: false, tokens: true, keepData: true });
        out.variants.push(r.v);
        floatRef = { llama: r.ldata, own: r.odata };
        first = false;
      } catch (e) { out.variants.push({ label: fl, skipped: ["float reference failed: " + e.message.slice(0, 200)], verdicts: {} }); }
      try { fs.unlinkSync(path.join(models, f.file)); } catch (_) {}
    }
  }
  for (const label of list) {
    const f = spec.files[label];
    if (os.totalmem() / GiB < (spec.min_ram_gib || 0)) { out.variants.push({ label, file: f.file, skipped: [`this runner has ${(os.totalmem() / GiB).toFixed(1)} GiB RAM, the model needs about ${spec.min_ram_gib}`], verdicts: {} }); continue; }
    if (freeGiB(models) < f.bytes / GiB + 1) { out.variants.push({ label, file: f.file, skipped: [`not enough free disk (${(f.bytes / GiB).toFixed(1)} GB needed)`], verdicts: {} }); continue; }
    let file;
    if (ctx.local && ctx.local[label]) file = ctx.local[label]; // LOCAL dry run only: a file that is already on this disk, not downloaded, not deleted
    else try { file = await fetchFile(f, path.join(models, f.file), ctx.out, `${id} ${label}`); } catch (e) { out.variants.push({ label, file: f.file, skipped: ["download or SHA-256 check failed: " + e.message.slice(0, 200)], verdicts: {} }); continue; }
    try {
      const r = await runVariant(ctx, spec, label, file, { floatRef, speed: o.speed !== false, tokens: first });
      out.variants.push(r.v);
      first = false;
    } catch (e) { out.variants.push({ label, file: f.file, skipped: ["variant failed: " + e.message.slice(0, 200)], verdicts: {} }); }
    if (!(ctx.local && ctx.local[label])) try { fs.unlinkSync(file); } catch (_) {} // each model is deleted after its job: the disk of a standard runner is 14 GB
  }
  return out;
}

// ---------------------------------------------------------------- WordPiece (BERT) embedders: the own `dump_encoder` test against llama-server
const WORDPIECE_TEXTS = path.join(__dirname, "fixtures", "wordpiece-texts.json");
function runProc(cmd, args, { cwd, env, timeoutMs }) {
  return new Promise((resolve) => {
    const p = spawn(cmd, args, { cwd, env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"] });
    let o = "";
    p.stdout.on("data", (d) => (o += d));
    p.stderr.on("data", (d) => (o += d));
    const timer = setTimeout(() => { try { p.kill("SIGKILL"); } catch (_) {} }, timeoutMs);
    p.on("error", (e) => { clearTimeout(timer); resolve({ code: null, out: "could not start: " + e.message }); });
    p.on("close", (code) => { clearTimeout(timer); resolve({ code, out: o }); });
  });
}
// the token ids and the vectors of the own encoder, written by the ignored test `dump_encoder` (our own code)
async function ownEncoderDumps({ cargo, repo, model, dir, texts = WORDPIECE_TEXTS, timeoutMs = 3600000, cargoArgs = ["test", "--locked", "--bin", "buriti", "dump_encoder", "--", "--ignored", "--nocapture"] }) {
  const files = {};
  for (const mode of ["tokens", "embed"]) {
    const file = path.join(dir, `encoder-${mode}.json`);
    try { fs.unlinkSync(file); } catch (_) {}
    const r = await runProc(cargo, cargoArgs, { cwd: repo, env: { BURITI_TEST_MODEL: model, BURITI_TEST_MODE: mode, BURITI_TEST_FILE: texts, BURITI_TEST_OUT: file }, timeoutMs });
    if (r.code !== 0 || !fs.existsSync(file)) return { ok: false, why: `cargo test dump_encoder (${mode}) exit ${r.code}: ${r.out.split(/\r?\n/).filter((x) => /error|panicked/.test(x)).slice(0, 3).join(" | ").slice(0, 300) || "no output file"}` };
    files[mode] = file;
  }
  return { ok: true, files };
}
// the last lines of a comparison script: the report keeps only a few thousand characters of the section
const shortOutput = (r) => ({ exit: r.code, lines: r.out.split(/\r?\n/).filter((l) => l.trim() && !/^ok /.test(l)).slice(-8).map((l) => l.slice(0, 160)) });
// the two comparison scripts against a llama-server that is already running on 127.0.0.1 (exit 1 = they differ, which is data)
async function compareWordpiece(server, dumps) {
  const ids = await runProc(process.execPath, [path.join(__dirname, "compare-wordpiece-ids.js"), String(server.port), dumps.tokens, WORDPIECE_TEXTS], { timeoutMs: 600000 });
  const vec = await runProc(process.execPath, [path.join(__dirname, "encoder-compare.js"), "embed", "--mine", dumps.embed, "--server", server.base, "--min-cos", "0.999"], { timeoutMs: 600000 });
  return { token_ids: shortOutput(ids), vectors: shortOutput(vec) };
}
const wordpieceVerdict = (w) => `token ids ${w.token_ids.exit === 0 ? "identical" : w.token_ids.exit === 1 ? "DIFFER" : "not compared"}, hard texts ${w.vectors.exit === 0 ? "all at cosine >= 0.999" : w.vectors.exit === 1 ? "with some text below cosine 0.999 (see the lines)" : "not compared"}`;

async function runEmbed(ctx, id, spec) {
  const models = path.join(ctx.home, "models");
  fs.mkdirSync(models, { recursive: true });
  const f = spec.files.Q8_0;
  const out = { title: spec.title, texts: EMBED_TEXTS.length, skipped: [] };
  const file = localLink(ctx, "Q8_0", f) || await fetchFile(f, path.join(models, f.file), ctx.out, `${id} ${f.file}`);
  let lv = null, ov = null, dumps = null;
  if (spec.wordpiece) {
    if (!ctx.cargo) out.skipped.push("WordPiece comparison skipped: cargo is not available or --no-tokens was given");
    else {
      const d = await ownEncoderDumps({ cargo: ctx.cargo, repo: ctx.repo, model: file, dir: ctx.data });
      if (d.ok) dumps = d.files; else out.skipped.push(d.why);
    }
  }
  const server = new L.LlamaServer({ bin: ctx.llama.server, root: ctx.llama.root, args: ["-m", file, "-t", String(ctx.threads), "-c", "2048", "-np", "1", "--embedding", ...(ctx.llamaDevice ? ["-dev", "none", "-ngl", "0"] : ["-ngl", "0"]), ...(spec.llama_args || [])] });
  try { await server.start({ readyMs: 300000 }); lv = await server.embeddings(EMBED_TEXTS); if (dumps) out.wordpiece = await compareWordpiece(server, dumps); } catch (e) { out.skipped.push("llama.cpp side failed: " + e.message.slice(0, 200)); } finally { await server.stop(); }
  const app = new OwnApp({ exe: ctx.exe, home: ctx.home, threads: ctx.threads });
  try { await app.start(); ov = await app.embeddings(f.file, EMBED_TEXTS); out.own_engine_log = app.logLines(); } catch (e) { out.skipped.push("own engine side failed: " + e.message.slice(0, 200)); } finally { await app.stop(); }
  if (lv && ov) {
    const cos = EMBED_TEXTS.map((_, i) => C.cosine(ov[i], lv[i]));
    out.dimensions = { own: ov[0].length, llama: lv[0].length };
    out.cosine_own_vs_llama = { mean: C.round(C.mean(cos), 6), min: C.round(Math.min(...cos), 6), per_text: cos.map((x) => C.round(x, 6)) };
    const pairs = [];
    for (let i = 0; i < EMBED_TEXTS.length; i++) for (let j = i + 1; j < EMBED_TEXTS.length; j++) pairs.push([i, j]);
    const so = pairs.map(([i, j]) => C.cosine(ov[i], ov[j])), sl = pairs.map(([i, j]) => C.cosine(lv[i], lv[j]));
    out.pairwise_similarity_spearman = C.round(C.spearman(so, sl), 4);
    out.pairwise_similarity_max_abs_diff = C.round(Math.max(...so.map((x, i) => Math.abs(x - sl[i]))), 5);
    out.verdict = out.cosine_own_vs_llama.min >= 0.999 ? "vectors agree (cosine >= 0.999 for every text)" : out.cosine_own_vs_llama.min >= 0.99 ? "close (cosine >= 0.99)" : "DIFFER (a cosine below 0.99)";
  }
  if (out.wordpiece) out.verdict = [out.verdict, wordpieceVerdict(out.wordpiece)].filter(Boolean).join("; ");
  try { fs.unlinkSync(file); } catch (_) {}
  return out;
}

async function runRerank(ctx, id, spec) {
  const models = path.join(ctx.home, "models");
  fs.mkdirSync(models, { recursive: true });
  const f = spec.files.Q8_0;
  const out = { title: spec.title, sets: [], skipped: [] };
  const file = localLink(ctx, "Q8_0", f) || await fetchFile(f, path.join(models, f.file), ctx.out, `${id} ${f.file}`);
  const lsc = [], osc = [];
  const server = new L.LlamaServer({ bin: ctx.llama.server, root: ctx.llama.root, args: ["-m", file, "-t", String(ctx.threads), "-c", "4096", "-np", "1", "--reranking", ...(ctx.llamaDevice ? ["-dev", "none", "-ngl", "0"] : ["-ngl", "0"])] });
  try { await server.start({ readyMs: 300000 }); for (const s of RERANK_SETS) lsc.push(await server.rerank(s.query, s.documents)); } catch (e) { out.skipped.push("llama.cpp side failed: " + e.message.slice(0, 200)); } finally { await server.stop(); }
  if (!spec.llama_only) {
    const app = new OwnApp({ exe: ctx.exe, home: ctx.home, threads: ctx.threads });
    try { await app.start(); for (const s of RERANK_SETS) osc.push(await app.rerank(f.file, s.query, s.documents)); out.own_engine_log = app.logLines(); } catch (e) { out.skipped.push("own engine side failed: " + e.message.slice(0, 200)); } finally { await app.stop(); }
  }
  const all = lsc.flat();
  if (all.length) out.llama_score_scale = C.scoreScale(all);
  RERANK_SETS.forEach((s, k) => {
    const set = { query: s.query, relevant_index: s.relevant, llama_scores: lsc[k] ? lsc[k].map((x) => C.round(x, 5)) : null, own_scores: osc[k] ? osc[k].map((x) => C.round(x, 5)) : null };
    if (lsc[k]) { const top = lsc[k].indexOf(Math.max(...lsc[k])); set.llama_top_is_relevant = top === s.relevant; }
    if (osc[k]) { const top = osc[k].indexOf(Math.max(...osc[k])); set.own_top_is_relevant = top === s.relevant; }
    if (lsc[k] && osc[k]) {
      set.spearman = C.round(C.spearman(osc[k], lsc[k]), 4);
      set.same_top1 = osc[k].indexOf(Math.max(...osc[k])) === lsc[k].indexOf(Math.max(...lsc[k]));
      // the own engine returns 0..1; llama.cpp may return a logit: compare on the scale that fits (the one with the smaller error)
      const dDirect = Math.max(...osc[k].map((x, i) => Math.abs(x - lsc[k][i])));
      const dSig = Math.max(...osc[k].map((x, i) => Math.abs(x - C.sigmoid(lsc[k][i]))));
      set.max_abs_diff_direct = C.round(dDirect, 5);
      set.max_abs_diff_after_sigmoid_of_llama = C.round(dSig, 5);
    }
    out.sets.push(set);
  });
  const both = out.sets.filter((s) => s.spearman !== undefined && s.spearman !== null);
  if (both.length) {
    out.spearman_min = Math.min(...both.map((s) => s.spearman));
    out.same_top1_all = both.every((s) => s.same_top1);
    const direct = both.every((s) => s.max_abs_diff_direct <= s.max_abs_diff_after_sigmoid_of_llama);
    // the figure that matters is the WORST set on the scale that fits (the verdict used the smallest of all, which hid 0.045 on ARM64, 2026-12-21)
    const worst = Math.max(...both.map((s) => (direct ? s.max_abs_diff_direct : s.max_abs_diff_after_sigmoid_of_llama)));
    const best = Math.min(...both.map((s) => Math.min(s.max_abs_diff_direct, s.max_abs_diff_after_sigmoid_of_llama)));
    out.best_max_abs_score_diff = C.round(best, 5);
    out.worst_max_abs_score_diff = C.round(worst, 5);
    out.score_scale_used_for_comparison = direct ? "llama.cpp score used as is" : "sigmoid of llama.cpp score";
    out.verdict = out.same_top1_all && out.spearman_min >= 0.9 ? (worst <= 0.02 ? "same ranking and scores within 0.02" : "same ranking; the scores differ by more than 0.02 (worst set " + C.round(worst, 3) + ")") : "DIFFERENT ranking";
  } else if (spec.llama_only) out.verdict = out.sets.every((s) => s.llama_top_is_relevant) ? "llama.cpp ranks the relevant passage first in every set (no own-engine side)" : "llama.cpp did NOT rank the relevant passage first in every set";
  try { fs.unlinkSync(file); } catch (_) {}
  return out;
}

// reads the five files of tools/mlx-bf16-manifest.txt (revision + SHA-256 per file) and downloads them into `dest`
async function fetchBf16Folder(spec, dest, out) {
  const man = fs.readFileSync(path.join(__dirname, "..", spec.folder.manifest), "utf8");
  const rev = (/^revision ([0-9a-f]{40})\s*$/m.exec(man) || [])[1];
  if (!rev) throw new Error("no revision in " + spec.folder.manifest);
  fs.mkdirSync(dest, { recursive: true });
  for (const l of man.split(/\r?\n/)) {
    const m = /^([0-9a-f]{64})\s+(\S+)\s*$/.exec(l);
    if (!m) continue;
    const url = `https://huggingface.co/${spec.folder.repo}/resolve/${rev}/${m[2]}`;
    // the manifest has the hash only: the size is bounded by a generous cap and the hash decides
    const maxBytes = m[2] === "model.safetensors" ? 2 * GiB : 64 * 1024 * 1024;
    await L.downloadVerified(url, path.join(dest, m[2]), { sha256: m[1], maxBytes }, { hostSuffixes: ["huggingface.co"], log });
    noteData(out, "convert " + m[2], "verified", "SHA-256 from " + spec.folder.manifest + ", revision " + rev);
  }
}
async function runConvert(ctx, id, spec, o) {
  const out = { title: spec.title, skipped: [] };
  const models = path.join(ctx.home, "models");
  fs.mkdirSync(models, { recursive: true });
  if (freeGiB(models) < 6) { out.skipped.push(`needs about 6 GB of free disk, only ${freeGiB(models).toFixed(1)} GB are free`); return out; }
  const dir = path.join(ctx.data, "Qwen3-0.6B-bf16");
  await fetchBf16Folder(spec, dir, ctx.out);
  const app = new OwnApp({ exe: ctx.exe, home: ctx.home, threads: ctx.threads });
  let convFile = null;
  try {
    await app.start();
    const t0 = Date.now();
    const st = await app.api("POST", "/api/convert/start", { path: dir, type: "F16" });
    if (st.status !== 200) throw new Error("convert/start: HTTP " + st.status + " " + st.text.slice(0, 200));
    let last = null;
    for (;;) {
      const d = await app.api("GET", "/api/downloads");
      last = Array.isArray(d.j) ? d.j.find((x) => String(x.id).startsWith("convert:")) : null;
      if (last && (last.state === "done" || last.state === "error")) break;
      if (Date.now() - t0 > 20 * 60000) throw new Error("the conversion did not finish in 20 minutes");
      await sleep(1000);
    }
    if (last.state !== "done") throw new Error("the conversion failed: " + String(last.message || "").slice(0, 200));
    out.convert_seconds_noise = Math.round((Date.now() - t0) / 100) / 10;
    const made = fs.readdirSync(models).filter((n) => /\.gguf$/.test(n));
    if (made.length !== 1) throw new Error("expected one .gguf in the models folder, found " + made.length);
    convFile = path.join(models, made[0]);
    out.converted_file = { name: made[0], bytes: fs.statSync(convFile).size, sha256: await L.sha256File(convFile) };
  } catch (e) { out.skipped.push("conversion failed: " + e.message.slice(0, 240)); } finally { await app.stop(); }
  try { fs.rmSync(dir, { recursive: true, force: true }); } catch (_) {}
  if (!convFile) return out;
  const cspec = { ...spec, no_chat_template: false };
  const conv = await runVariant(ctx, cspec, "F16-converted-by-the-app", convFile, { speed: false, tokens: true, keepData: true });
  out.converted = conv.v;
  // independent reference: the F16 file that llama.cpp's own converter made (the SAME model), read by both engines
  const rf = spec.files.F16_reference;
  if (freeGiB(models) > rf.bytes / GiB + 1) {
    try {
      const refFile = await fetchFile(rf, path.join(models, rf.file), ctx.out, `${id} ${rf.file}`);
      const ref = await runVariant(ctx, cspec, "F16-llama.cpp-converter", refFile, { speed: false, tokens: false, keepData: true });
      out.reference = ref.v;
      if (conv.odata && ref.odata && conv.ldata && ref.ldata) {
        const eo = errorAgainst(conv.odata, ref.odata, conv.plan), el = errorAgainst(conv.ldata, ref.ldata, conv.plan);
        out.converter_difference = { own_engine_on_both_files: eo.chat, llama_cpp_on_both_files: el.chat, note: "the two conversions of the same weights (ours bf16->F16 in the app, llama.cpp's own converter) read by the same engine; ~0 means the files behave alike" };
      }
      try { fs.unlinkSync(refFile); } catch (_) {}
    } catch (e) { out.skipped.push("reference F16 failed: " + e.message.slice(0, 200)); }
  } else out.skipped.push("not enough free disk for the llama.cpp-converted reference file");
  try { fs.unlinkSync(convFile); } catch (_) {}
  return out;
}

// ---------------------------------------------------------------- main
async function runMain(a) {
  normalizeDiagEnv();
  const id = arg(a, "model");
  const models = loadModels().models;
  if (!id || !models[id]) throw new Error("usage: run --model <id>; known: " + Object.keys(models).join(", "));
  const spec = models[id];
  const outDir = arg(a, "out", process.env.BURITI_CI_OUT || "ci-out");
  fs.mkdirSync(outDir, { recursive: true });
  const dataDir = arg(a, "data", fs.mkdtempSync(path.join(os.tmpdir(), "buriti-compare-")));
  const threads = +arg(a, "threads", String(os.cpus().length)) || os.cpus().length;
  const exe = arg(a, "bin", process.env.BURITI_BIN || path.join("target", "debug", process.platform === "win32" ? "buriti.exe" : "buriti"));
  if (!fs.existsSync(exe)) throw new Error("the own engine executable is missing: " + exe + " (cargo build --locked first)");
  const machine = machineNow();
  const rounds = +arg(a, "rounds", "5"), cool = +arg(a, "cool", "15");
  let llama;
  const llamaDir = arg(a, "llama-dir", "");
  if (llamaDir) {
    llama = { root: path.resolve(llamaDir), server: L.findBinary(llamaDir, "llama-server"), bench: L.findBinary(llamaDir, "llama-bench"), tag: "b13683", sha256_verified: false, note: "a folder given by --llama-dir: NOT downloaded or verified by this run (local test only)" };
  } else {
    const dl = fs.mkdtempSync(path.join(dataDir, "dl-"));
    const prep = await L.prepareLlama({ manifestPath: path.join(__dirname, "llama-cpp-ci-manifest.txt"), outDir: path.join(dataDir, "llama"), downloadDir: dl, log });
    llama = { ...prep, sha256_verified: true };
    noteData(outDir, "llama.cpp " + prep.tag, "verified", `${prep.asset}, SHA-256 ${prep.sha256}, ${prep.members} members listed before extraction`);
  }
  if (!llama.server || !llama.bench) throw new Error("llama-server or llama-bench not found in the package");
  const cargoOk = !flag(a, "no-tokens") && !!tryRun("cargo", ["--version"]);
  const ctx = { exe, out: outDir, data: dataDir, home: path.join(dataDir, "home"), threads, rounds, cool, llama, llamaDevice: !flag(a, "llama-default-device"), cargo: cargoOk ? "cargo" : null, repo: process.cwd(), local: Object.fromEntries(a.flatMap((x, i) => (x === "--local" && a[i + 1] ? [a[i + 1].split(/=(.*)/s).slice(0, 2)] : []))) };
  const comp = {
    schema: C.SCHEMA, suite: spec.suite, generated_with: "tools/ci-compare-run.js",
    llama_cpp: { tag: llama.tag, asset: llama.asset || null, sha256: llama.sha256 || null, sha256_verified: llama.sha256_verified, members: llama.members || null, devices: ctx.llamaDevice ? "-dev none -ngl 0 (CPU only)" : "-ngl 0 (default devices)", note: llama.note || undefined },
    machine,
    conditions: { threads, rounds, cool_seconds: cool, own_build: "development profile (opt-level 3, no LTO): `cargo build --locked`", summary: `both engines ${threads} threads, CPU only; llama-bench -p 512 -n 64 -r 1; own engine through /v1/completions (prompt of about 560 tokens, 64 tokens); ${rounds} interleaved rounds ${cool} s apart; medians; own engine = development build` },
    models: [], skipped: [], notes: [],
  };
  if (process.env.BURITI_NEON_MODE === "legacy") comp.notes.push("DIAGNOSTIC (ARM64): the own engine ran with BURITI_NEON_MODE=legacy (the vmull NEON kernels, not the sdot/dotprod ones). This is NOT the default route of the program on a CPU that has dotprod; compare these numbers with a run without it. It has no effect on x86-64.");
  if (process.env.BURITI_DIAG === "1") comp.notes.push("DIAGNOSTIC: the own engine ran with BURITI_DIAG=1 (per-phase timing counters; the lines are copied under each file). The counters cost a little speed: do NOT use the speed ratios of this run as the headline figure; compare them with a run without it.");
  if (process.env.BURITI_ROPE_F64 === "1") comp.notes.push("DIAGNOSTIC (D176): the own engine ran with BURITI_ROPE_F64=1 (RoPE sine and cosine computed in f64 and rounded to f32). This is NOT the default route of the program; compare these numbers with a run without it.");
  const o = { formats: arg(a, "formats", ""), extended: flag(a, "extended"), float: flag(a, "float", true), speed: !flag(a, "no-speed") };
  if (spec.kind === "chat") comp.models.push(await runChatModel(ctx, id, spec, o));
  else if (spec.kind === "embed") comp.embed = await runEmbed(ctx, id, spec);
  else if (spec.kind === "rerank") comp.rerank = await runRerank(ctx, id, spec);
  else if (spec.kind === "convert") comp.convert = await runConvert(ctx, id, spec, o);
  fs.writeFileSync(path.join(outDir, "compare.json"), JSON.stringify(comp, null, 1) + "\n");
  log("wrote " + path.join(outDir, "compare.json"));
  try { fs.rmSync(path.join(dataDir, "llama"), { recursive: true, force: true }); } catch (_) {}
  // 2026-12-21: Llama 3.2 1B on Linux x86-64 got HTTP 429 on both files, compared nothing in 1 s and the job still said "ok". The report is written
  // above (it names the skipped files); a chat model with no compared file at all is a FAILED job, not a green one.
  for (const mo of comp.models) {
    const compared = (mo.variants || []).some((v) => v.logits || v.tokens && v.tokens.status === "measured");
    if (!compared) throw new Error(`nothing was compared for ${mo.id}: ${(mo.variants || []).flatMap((v) => v.skipped || []).slice(0, 3).join(" | ") || "no variant ran"}`);
  }
  return comp;
}

module.exports = { errorVsFloat, rawPromptNote, thinkingKwargs, collectLlama, collectOwn, fetchFile, loadModels, noteData, pinnedUrl, ownEncoderDumps, compareWordpiece, wordpieceVerdict, variantLabels, normalizeDiagEnv, diagLines, neonModeLine, DIAG_KEEP, arg, flag, ownTokenIds, planMatrix, buildPlan, cutWords, compareLogits, errorAgainst, compareTokens, prefillPrompt, LOGIT_TEXTS, CHAT_CONVS, TOKEN_TEXTS, TOKEN_CONVS, EMBED_TEXTS, RERANK_SETS, OwnApp };

if (require.main === module) {
  const a = process.argv.slice(2);
  (async () => {
    if (a[0] === "plan") {
      const m = planMatrix(loadModels().models, { suite: arg(a, "suite"), models: arg(a, "models", ""), macos: flag(a, "macos"), mistral: flag(a, "mistral"), formats: arg(a, "formats", ""), extended: flag(a, "extended"), oses: arg(a, "oses", "") });
      if (!m.include.length) throw new Error("nothing selected");
      const line = JSON.stringify(m);
      console.log("matrix=" + line);
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, "matrix=" + line + "\n");
    } else if (a[0] === "run") {
      await runMain(a);
    } else { console.error("usage: node tools/ci-compare-run.js plan|run ... (see the header)"); process.exit(2); }
  })().catch((e) => { console.error("ci-compare-run: " + (e && e.message ? e.message : e)); process.exit(1); });
}
