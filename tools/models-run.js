// Drives the program's own HTTP API with ONE real model file and records the greedy continuation of 3 fixed prompts (D161).
// Own program only (nothing third-party is started); the model is data that the workflow already verified against a SHA-256.
//
//   node tools/models-run.js run     --bin <exe> --file <model.gguf> --label <name> --sha256 <64 hex> [--kind family|format] [--id <catalog id>]
//                                    [--out ci-out/models] [--golden-dir tools/fixtures/models] [--variant default|no_repack|no_neon_attn|neon_attn_check|neon_attn_diag|neon_legacy|neon_dotprod|scalar|prefill_batch1|repack_all|attn_stage_cvt|attn_stage_scores|attn_stage_pv] [--record]
//                                    [--how "<text>" | --how-file <path>] [--source <commit-or-tree-hash>]   (only used with --record, see below)
//   node tools/models-run.js convert --bin <exe> --folder <bf16 folder> --types F16,Q8_0,Q4_K_M [--out ci-out/models] [--record] [--keep F16,Q4_K_M --keep-dir <dir>]
//
// `run`: starts the program on 127.0.0.1 with a temporary data folder, selects the own engine (processor forced to cpu) with the file,
// waits until it is ready, asks the 3 prompts of tools/fixtures/models/prompts.json through POST /v1/chat/completions (temperature 0,
// 24 tokens, logprobs with 5 alternatives, and since round a76 the fields `sampler_request` of prompts.json: no repeat, frequency or
// presence penalty, so every token is the PLAIN FIRST CHOICE of the raw logits; the chat default has a repeat penalty of 1.05 even at
// temperature 0) and writes <out>/<label>.json. The run says which setting it asked with (`sampler`), a recorded file too
// (`settings.sampler`); a golden of the other setting is never compared (verdict "recorded with the old setting, not compared").
// --record refuses to write a file whose tokens are not all the first of their own list (the setting did not reach the sampler).
// A recording goes to a scratch --golden-dir first; it takes the place of the old file only through `node tools/ci-models.js adopt`,
// after a second run reproduced it. Without --record it compares with the golden of the same
// SHA-256 (tools/ci-models.js) and writes the verdict; with --record it writes the golden file instead (the owner's Windows machine).
// `convert`: converts a float folder to GGUF through POST /api/convert/start for each type, hashes each output, deletes it, and compares
// with tools/fixtures/models/convert-golden.json (or writes it with --record).
// --record also writes the provenance the README of tools/fixtures/models/ asks for (D223 item 4), in `recorded`: `how` = the text of --how
// (or the contents of --how-file) VERBATIM, else a generic sentence; `source` = --source (the tool cannot know it: a WARNING is printed and
// `source` is null when it is missing); `executable_sha256`/`executable_bytes` of --bin, computed here; `buriti_env` = the BURITI_* variables set
// in this process (a value that looks like a path is not written) plus the one the --variant adds; `host` = node, OS, release, arch;
// `model_sha256_argument` = the --sha256 given (null when the tool computed it); `command` = the command line with only base names.
// Goldens without these fields stay valid (tools/ci-models.js check only validates them when they are present).
// Exit code: 0 when the run itself worked (a mismatch with the golden is NOT a failure), 1 when the program could not do the work.
// The session token and the API key are redacted from everything written; no local path is written.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const M = require("./ci-models.js");
const S = require("./app-smoke.js");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const freePort = () => new Promise((res, rej) => { const s = require("net").createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });
const exists = (p) => { try { return fs.statSync(p).isFile(); } catch (_) { return false; } };
const hashFile = (f) => new Promise((res, rej) => { const h = crypto.createHash("sha256"); fs.createReadStream(f).on("data", (c) => h.update(c)).on("end", () => res(h.digest("hex"))).on("error", rej); });
const safeLabel = (s) => String(s).replace(/[^A-Za-z0-9_.\-]+/g, "-").slice(0, 60);
const engineLines = (log, redact) => log.split(/\r?\n/).filter((l) => /\[native\]|neon|avx2|self-?test|autoteste|panic|panicked|warning|aviso|cpu/i.test(l)).slice(0, 20).map((l) => redact(l).slice(0, 240));

// ---------------------------------------------------------------- provenance of a recorded golden (D223 item 4)
const SOURCE_RE = /^[0-9a-f]{7,64}$/;
// the text to store: --how verbatim; --how-file read as UTF-8 with the final line break removed (nothing else touched); else null
function howText(o) {
  if (o.how != null && o.howFile != null) throw new Error("give --how or --how-file, not both");
  if (o.how != null) return String(o.how);
  if (o.howFile != null) return fs.readFileSync(o.howFile, "utf8").replace(/\r?\n$/, "");
  return null;
}
// BURITI_* variables of this process; values that look like a path (or are long) are replaced, so that no local path reaches a golden
// One switch per variant (the bisect of validate-models): each changes ONE thing, so that a difference from the golden that goes away with it
// names the part of the engine to look at. The values are the diagnostic variables of CLAUDE.md.
const VARIANT_ENV = {
  no_repack: { BURITI_NO_REPACK: "1" },
  no_neon_attn: { BURITI_NO_NEON_ATTN: "1" },
  neon_attn_check: { BURITI_NEON_ATTN: "1" },
  neon_attn_diag: { BURITI_DIAG_NEON_ATTN: "1" },
  neon_legacy: { BURITI_NEON_MODE: "legacy" },
  neon_dotprod: { BURITI_NEON_MODE: "dotprod" },
  scalar: { BURITI_FORCE_GENERIC: "1" },
  // the prefill token by token (the batched kernels never run): a difference that goes away with it is in the batched prefill
  prefill_batch1: { BURITI_PREFILL_BATCH: "1" },
  // ARM64 cores without i8mm: the repack of Q4_K/Q6_K/Q5_0/Q8_0 that was the default before 2026-12-24 (the macOS runner is such a core)
  repack_all: { BURITI_ARM_REPACK_ALL: "1" },
  // the plain kernels on such a core (the default of 0.9.9; since 0.9.10 the repack is the default again)
  repack_off: { BURITI_ARM_REPACK_ALL: "0" },
  attn_stage_cvt: { BURITI_NEON_ATTN: "1", BURITI_NEON_ATTN_SCALAR_STAGE: "cvt" },
  attn_stage_scores: { BURITI_NEON_ATTN: "1", BURITI_NEON_ATTN_SCALAR_STAGE: "scores" },
  attn_stage_pv: { BURITI_NEON_ATTN: "1", BURITI_NEON_ATTN_SCALAR_STAGE: "pv" },
  // one FRESH program per prompt (no reused prefix, no earlier request in the process): a prompt that diverges only when it runs third is a cache or state effect
  // speculative decoding (prompt lookup) OFF through the setting, not an environment variable: a draft is checked in ONE batched pass, so a result that differs from the token-by-token pass on a CPU would show here (Mac, 25/12/2026: Qwen3 and Llama diverged at positions 13 and 9, where the log shows drafts)
  no_spec: {},
  alone: {},
  alone_neon_attn: { BURITI_NEON_ATTN: "1" },
  // the same prompts with the per-layer comparison of the NEON attention against the scalar code (DIAG_LAYERS, src/native/neon_attn.rs)
  neon_attn_layers: { BURITI_NEON_ATTN: "1", BURITI_DIAG_NEON_LAYERS: "1" },
};
function buritiEnv(env, variant) {
  const out = {};
  for (const k of Object.keys(env).filter((x) => /^BURITI_/.test(x)).sort()) {
    const v = String(env[k]);
    out[k] = v.length <= 24 && !/[\\/:]/.test(v) ? v : "<set, value not recorded>";
  }
  Object.assign(out, VARIANT_ENV[variant] || {});
  return out;
}
async function provenance(o) {
  const how = howText(o);
  if (o.source != null && !SOURCE_RE.test(String(o.source).toLowerCase())) throw new Error("--source must be a git commit or tree hash (7 to 64 hex characters)");
  const warnings = [];
  if (o.source == null) warnings.push("no --source <commit-or-tree-hash>: the source of the executable is NOT recorded; add it (README of tools/fixtures/models/, item 1)");
  const keep = new Set(["--label", "--id", "--kind", "--variant", "--sha256", "--source", "--date", "--types", "--keep"]);
  const cmd = [];
  const argv = o.argv || [];
  for (let i = 0; i < argv.length; i++) {
    const x = argv[i], prev = argv[i - 1] || "";
    if (prev === "--how" || prev === "--how-file") cmd.push("<" + prev.slice(2) + ">"); // free text, even one that starts with --
    else if (!x.startsWith("--") && prev.startsWith("--")) cmd.push(keep.has(prev) ? x : "<" + prev.slice(2) + ">"); // only the options above keep their value; paths and free text never
    else cmd.push(x);
  }
  let exeSha = null, exeBytes = null;
  try { exeSha = await hashFile(o.exe); exeBytes = fs.statSync(o.exe).size; } catch (_) { warnings.push("the executable could not be hashed"); }
  const fields = {
    source: o.source != null ? String(o.source).toLowerCase() : null,
    executable_sha256: exeSha, executable_bytes: exeBytes,
    buriti_env: buritiEnv(process.env, o.variant),
    host: { node: process.version, os: process.platform, os_release: os.release(), arch: process.arch },
    model_sha256_argument: /^[0-9a-f]{64}$/.test(o.sha256 || "") ? o.sha256 : null,
    command: ["node tools/models-run.js", ...cmd].join(" ").slice(0, 400),
  };
  return { how, fields, warnings };
}

async function startApp(o) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-models-home-"));
  const env = { BURITI_HOME: home, BURITI_PORT: String(await freePort()), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin"), ...(o.env || {}) };
  Object.assign(env, VARIANT_ENV[o.variant] || {});
  const app = await S.launch({ exe: o.exe, args: o.args || [], env, timeoutMs: o.startTimeoutMs || 60000 });
  return { app, home };
}
function api(app, home) {
  const secrets = [app.token, home];
  let redact = S.makeRedactor(secrets);
  const base = `http://127.0.0.1:${app.port}`;
  const call = async (method, p, body, opt = {}) => {
    const headers = opt.auth === false ? {} : { "X-Buriti-Token": app.token };
    if (opt.key) headers.Authorization = "Bearer " + opt.key;
    if (body !== undefined) headers["content-type"] = "application/json";
    const payload = body === undefined ? undefined : JSON.stringify(body);
    if (payload !== undefined) headers["content-length"] = Buffer.byteLength(payload);
    const r = await new Promise((resolve, reject) => {
      const req = require("http").request(base + p, { method, headers }, (res) => { const parts = []; res.on("data", (c) => parts.push(c)); res.on("end", () => resolve({ status: res.statusCode, text: Buffer.concat(parts).toString("utf8") })); res.on("error", reject); });
      req.setTimeout(opt.timeoutMs || 30000, () => req.destroy(new Error("timeout after " + (opt.timeoutMs || 30000) + " ms")));
      req.on("error", reject);
      req.end(payload);
    });
    const t = r.text;
    let j = null;
    try { j = JSON.parse(t); } catch (_) {}
    return { status: r.status, j, text: t };
  };
  return { call, secrets, redact: (s) => redact(s), addSecret: (x) => { secrets.push(x); redact = S.makeRedactor(secrets); } };
}

async function runModel(o) {
  const out = o.out || "ci-out/models";
  fs.mkdirSync(out, { recursive: true });
  if (/^alone/.test(o.variant || "") && !o._sub) {
    // one run per prompt, each in its own program; the runs are put together into the file of this variant
    const all = o.prompts || M.loadPrompts();
    let merged = null;
    for (const p of all.prompts) {
      const sub = await runModel({ ...o, prompts: { ...all, prompts: [p] }, _sub: true, record: false, out: path.join(out, "_sub") });
      if (!merged) { merged = sub; merged.runs = [...sub.runs]; }
      else { merged.runs.push(...sub.runs); merged.engine_log.push(...sub.engine_log); for (const k of Object.keys(sub.timings_noisy)) if (typeof sub.timings_noisy[k] === "number") merged.timings_noisy[k] = Math.round(((merged.timings_noisy[k] || 0) + sub.timings_noisy[k]) * 10) / 10; }
    }
    merged.variant = o.variant;
    merged.notes.push("one fresh program per prompt (variant alone)");
    merged.status = merged.runs.every((x) => x.ok) ? "ok" : merged.runs.some((x) => x.ok) ? "partial" : "error";
    fs.writeFileSync(path.join(out, safeLabel(o.label) + "." + o.variant + ".json"), JSON.stringify(merged, null, 1) + "\n");
    return merged;
  }
  const prompts = o.prompts || M.loadPrompts();
  const nTokens = o.nTokens || prompts.n_tokens || 24;
  const sampler = M.samplerOfPrompts(prompts); // { name: "plain", request: { repeat_penalty: 1, ... } } from prompts.json
  const R = {
    schema: M.SCHEMA_RUN, kind: o.kind || "family", label: o.label, id: o.id || null, variant: o.variant || "default", sampler: sampler.name, file: path.basename(o.file), size: null, sha256: o.sha256 || null,
    platform: process.platform, arch: process.arch, node: process.version, status: "error", error: null, engine_log: [], timings_noisy: {}, runs: [], comparison: null, notes: [],
  };
  let app = null, home = null, A = null;
  const finish = async () => {
    if (app) {
      const log = app.log();
      R.engine_log = engineLines(log, A ? A.redact : S.makeRedactor([home]));
      if (/panicked/i.test(log)) R.notes.push("the program printed a panic message");
      await app.stop();
    }
    if (home) { try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {} }
    let body = JSON.stringify(R, null, 1);
    body = S.makeRedactor([A && app && app.token, home, A && A.secrets[2]].filter(Boolean), false)(body);
    fs.writeFileSync(path.join(out, safeLabel(o.label) + (R.variant !== "default" ? "." + R.variant : "") + ".json"), body + "\n");
    return R;
  };
  try {
    if (!exists(o.file)) { R.error = "the model file does not exist"; return await finish(); }
    R.size = fs.statSync(o.file).size;
    if (!/^[0-9a-f]{64}$/.test(R.sha256 || "")) { R.sha256 = await hashFile(o.file); R.notes.push("the SHA-256 was computed here (not given by the workflow)"); }
    if (!exists(o.exe)) { R.error = "the program executable does not exist"; return await finish(); }
    if (process.env.BURITI_ROPE_F64 === "1") R.notes.push("BURITI_ROPE_F64=1: the sine and cosine of RoPE were computed in f64 (diagnostic D176); compare only with goldens recorded the same way");
    ({ app, home } = await startApp(o));
    if (!app.ok) { R.error = "the program did not print its address: " + S.makeRedactor([home])(app.log().slice(0, 200)).replace(/\s+/g, " "); return await finish(); }
    A = api(app, home);
    const set = await A.call("GET", "/api/settings");
    if (set.status !== 200) throw new Error("GET /api/settings answered " + set.status);
    const put = await A.call("PUT", "/api/settings", { ...set.j, engine_kind: "native", model: "", model_path: o.file, processor: "cpu", ...(o.variant === "no_spec" ? { speculative: "off" } : {}) });
    if (put.status !== 200) throw new Error("the settings were not accepted: " + A.redact(put.text).slice(0, 200));
    const t0 = Date.now();
    await A.call("POST", "/api/engine/start");
    let state = "", msg = "";
    // 30 min: a 6.5 GB model read from a hard disk after the page cache lost it needed more than the old 10 min (GigaChat, 2026-12-16)
    while (Date.now() - t0 < (o.engineTimeoutMs || 1800000)) {
      const st = await A.call("GET", "/api/engine/status");
      state = st.j ? st.j.state : "";
      msg = st.j && st.j.message ? String(st.j.message) : "";
      if (state === "ready" || state === "error") break;
      await sleep(o.pollMs || 1000);
    }
    if (state !== "ready") throw new Error("the engine is not ready (state " + state + (msg ? ": " + msg.slice(0, 200) : "") + ")");
    R.timings_noisy.engine_ready_seconds = Math.round((Date.now() - t0) / 100) / 10;
    if (msg) R.engine_status_message = A.redact(msg).slice(0, 200);
    let key = "";
    try { key = fs.readFileSync(path.join(home, "api-key.txt"), "utf8").trim(); } catch (_) {}
    if (key.length < 16) throw new Error("there is no api-key.txt in the data folder");
    A.addSecret(key);
    const tg = Date.now();
    for (const p of prompts.prompts) {
      const rec = { prompt_id: p.id, ok: false };
      try {
        const body = { messages: [{ role: "user", content: p.text }], max_tokens: nTokens, temperature: 0, ...sampler.request, logprobs: true, top_logprobs: prompts.top_logprobs || 5, stream: false };
        const r = await A.call("POST", "/v1/chat/completions", body, { auth: false, key, timeoutMs: o.chatTimeoutMs || 900000 });
        if (r.status !== 200 || !r.j || !r.j.choices || !r.j.choices[0]) throw new Error("status " + r.status + " " + A.redact(r.text).slice(0, 160));
        const ch = r.j.choices[0];
        rec.tokens = M.tokensOfChoice(ch);
        if (!rec.tokens.length) throw new Error("no logprobs came back");
        rec.finish_reason = ch.finish_reason || null;
        rec.prompt_tokens = r.j.usage ? r.j.usage.prompt_tokens : null;
        rec.excerpt_40 = A.redact(String((ch.message && ch.message.content) || "").replace(/\s+/g, " ")).slice(0, 40); // redact BEFORE cutting: a cut key would no longer match
        rec.digest = M.digestOf(rec.tokens);
        // asked for the plain first choice, every token must be the top of its own list
        if (sampler.name === M.SAMPLER_PLAIN) { const nf = M.notFirstChoice(rec.tokens); if (nf >= 0) { rec.not_first_choice_at = nf; R.notes.push(`WARNING: prompt ${p.id}: token ${nf} is not the first of its own list of choices although the request switched every penalty off`); } }
        rec.ok = true;
      } catch (e) { rec.error = A.redact(e && e.message ? e.message : e).slice(0, 300); }
      R.runs.push(rec);
    }
    R.timings_noisy.generation_seconds_all_prompts = Math.round((Date.now() - tg) / 100) / 10;
    R.timings_noisy.note = "one run on a shared noisy machine: NOT a speed claim";
    await A.call("POST", "/api/engine/stop").catch(() => {});
    R.status = R.runs.every((x) => x.ok) ? "ok" : R.runs.some((x) => x.ok) ? "partial" : "error";
    if (R.status !== "ok") R.error = R.runs.filter((x) => !x.ok).map((x) => x.prompt_id + ": " + x.error).join("; ").slice(0, 400);
    if (o.record) {
      if (R.status !== "ok") throw new Error("not recorded: " + R.error);
      const nf = R.runs.find((x) => x.not_first_choice_at !== undefined);
      if (nf) throw new Error(`not recorded: prompt ${nf.prompt_id}, token ${nf.not_first_choice_at} is not the first of its own list of choices, so this is not the plain first choice (does the program honor repeat_penalty in the request?)`);
      const prov = await provenance(o);
      for (const w of prov.warnings) { R.notes.push("WARNING: " + w); process.stderr.write("WARNING: " + w + "\n"); }
      const g = {
        schema: M.SCHEMA_GOLDEN, model: { file: R.file, size: R.size, sha256: R.sha256, label: o.label, catalog_id: o.id || null },
        recorded: { date: o.date || new Date().toISOString().slice(0, 10), platform: `${process.platform}/${process.arch}`, processor: "cpu", variant: R.variant, how: prov.how != null ? prov.how : "tools/models-run.js run --record, own engine on the CPU through /v1/chat/completions; " + (process.env.BURITI_ROPE_F64 === "1" ? "BURITI_ROPE_F64=1 (the RoPE sine and cosine in f64, D176); a dev-profile build of the working tree of 2026-12-06 on Windows x86-64" : "a debug build of the working tree of 2026-12-04 (before D161)"), ...prov.fields, engine_log: R.engine_log },
        settings: { n_tokens: nTokens, temperature: 0, ...(sampler.name === M.SAMPLER_PLAIN ? { sampler: sampler.name, sampler_request: sampler.request } : {}), top_logprobs: prompts.top_logprobs || 5, token_identity: "first 8 hex characters of the SHA-256 of the token bytes" },
        prompts: R.runs.map((x) => ({ id: x.prompt_id, prompt_tokens: x.prompt_tokens, finish_reason: x.finish_reason, excerpt_40: x.excerpt_40, digest: x.digest, tokens: x.tokens })),
      };
      const gdir = o.goldenDir || M.FIXTURES;
      const name = `golden-${safeLabel(o.label)}-${R.sha256.slice(0, 12)}.json`;
      fs.writeFileSync(path.join(gdir, name), compactGolden(g));
      R.notes.push("golden recorded: " + name);
    } else {
      const golden = M.findGolden(o.goldenDir || M.FIXTURES, R.sha256);
      R.comparison = M.compareRun(golden, R, nTokens);
      if (golden) R.comparison.golden = { recorded_on: golden.recorded && golden.recorded.platform, date: golden.recorded && golden.recorded.date };
    }
  } catch (e) {
    R.status = "error";
    R.error = (A ? A.redact : S.makeRedactor([home]))(e && e.message ? e.message : e).slice(0, 400);
  }
  return await finish();
}

// small JSON: one line per token
function compactGolden(g) {
  const head = JSON.stringify({ ...g, prompts: undefined }, null, 1).replace(/\n}$/, ",\n");
  const ps = g.prompts.map((p) => {
    const toks = p.tokens.map((t) => " " + JSON.stringify([t.k, t.lp, t.top])).join(",\n");
    return ` {"id": ${JSON.stringify(p.id)}, "prompt_tokens": ${JSON.stringify(p.prompt_tokens)}, "finish_reason": ${JSON.stringify(p.finish_reason)}, "excerpt_40": ${JSON.stringify(p.excerpt_40)}, "digest": ${JSON.stringify(p.digest)}, "tokens": [\n${toks.replace(/^ /gm, "  ")}\n ]}`;
  });
  return head + ` "prompts": [\n${ps.join(",\n")}\n ]\n}\n`;
}

// ---------------------------------------------------------------- converter and quantizer reproducibility
async function convertRun(o) {
  const out = o.out || "ci-out/models";
  fs.mkdirSync(out, { recursive: true });
  const types = (o.types || "F16,Q8_0,Q4_K_M").split(",").map((s) => s.trim()).filter(Boolean);
  const keep = (o.keep || "").split(",").map((s) => s.trim()).filter(Boolean);
  const R = { schema: M.SCHEMA_CONVERT, folder: path.basename(o.folder), platform: process.platform, arch: process.arch, status: "error", error: null, outputs: [], notes: [] };
  const gpath = path.join(o.goldenDir || M.FIXTURES, "convert-golden.json");
  const golden = !o.record && exists(gpath) ? JSON.parse(fs.readFileSync(gpath, "utf8")) : null;
  let app = null, home = null, A = null;
  try {
    const prov = o.record ? await provenance(o) : null;
    if (prov) for (const w of prov.warnings) { R.notes.push("WARNING: " + w); process.stderr.write("WARNING: " + w + "\n"); }
    ({ app, home } = await startApp(o));
    if (!app.ok) throw new Error("the program did not print its address");
    A = api(app, home);
    for (const type of types) {
      const t0 = Date.now();
      const rec = { type };
      try {
        const st = await A.call("POST", "/api/convert/start", { path: o.folder, type });
        if (st.status !== 200 || !st.j) throw new Error("status " + st.status + " " + A.redact(st.text).slice(0, 200));
        const id = st.j.id, seq = st.j.seq, name = st.j.output;
        let last = null;
        while (Date.now() - t0 < (o.timeoutMs || 40 * 60000)) {
          const d = await A.call("GET", "/api/downloads");
          last = d.j && Array.isArray(d.j) ? d.j.find((x) => x.id === id && (!x.detail || x.detail.seq === seq)) : null;
          if (last && last.state !== "running") break;
          await sleep(o.pollMs || 2000);
        }
        if (!last || last.state !== "done") throw new Error("the conversion did not finish: " + (last ? last.state + " " + String(last.message || "").slice(0, 120) : "timeout"));
        const f = path.join(home, "models", name);
        rec.bytes = fs.statSync(f).size;
        rec.sha256 = await hashFile(f);
        rec.seconds_noisy = Math.round((Date.now() - t0) / 100) / 10;
        if (keep.includes(type) && o.keepDir) {
          // the quantization-error test (D175) needs the F16 and the Q4_K_M files of THIS machine: move them out of the data folder, delete the rest
          fs.mkdirSync(o.keepDir, { recursive: true });
          const dest = path.join(o.keepDir, type + ".gguf");
          try { fs.renameSync(f, dest); } catch (_) { fs.copyFileSync(f, dest); fs.rmSync(f, { force: true }); }
          rec.kept_for_quant_error = true;
        } else fs.rmSync(f, { force: true }); // disk guard: one output at a time
        const g = golden && golden.outputs && golden.outputs.find((x) => x.type === type);
        if (g) { rec.windows_sha256 = g.sha256; rec.windows_bytes = g.bytes; rec.equal = g.sha256 === rec.sha256 && g.bytes === rec.bytes; }
        else rec.windows_sha256 = null;
      } catch (e) { rec.error = A.redact(e && e.message ? e.message : e).slice(0, 300); }
      R.outputs.push(rec);
    }
    R.status = R.outputs.every((x) => !x.error) ? "ok" : "error";
    if (R.status !== "ok") R.error = R.outputs.filter((x) => x.error).map((x) => x.type + ": " + x.error).join("; ").slice(0, 400);
    if (o.record && R.status === "ok") {
      const g = { schema: "buriti-model-convert-golden/1", folder: R.folder, source: o.source || null, recorded: { date: o.date || new Date().toISOString().slice(0, 10), platform: `${process.platform}/${process.arch}`, how: prov.how != null ? prov.how : "tools/models-run.js convert --record; a debug build of the working tree of 2026-12-04 (before D161)", ...prov.fields }, outputs: R.outputs.map((x) => ({ type: x.type, bytes: x.bytes, sha256: x.sha256 })) };
      fs.writeFileSync(gpath, JSON.stringify(g, null, 1) + "\n");
      R.notes.push("convert golden recorded");
    }
    if (!golden && !o.record) R.notes.push("tools/fixtures/models/convert-golden.json does not exist: every hash is \"not recorded\"");
  } catch (e) {
    R.error = (A ? A.redact : S.makeRedactor([home]))(e && e.message ? e.message : e).slice(0, 400);
  }
  if (app) await app.stop();
  if (home) { try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {} }
  fs.writeFileSync(path.join(out, "convert.json"), S.makeRedactor([A && app && app.token, home].filter(Boolean), false)(JSON.stringify(R, null, 1)) + "\n");
  return R;
}

async function main() {
  const a = process.argv.slice(2);
  const cmd = a[0];
  const arg = (n, d) => { const i = a.indexOf("--" + n); return i >= 0 && a[i + 1] ? a[i + 1] : d; };
  const exe = arg("bin", process.env.BURITI_BIN || path.join("target", "release", process.platform === "win32" ? "buriti.exe" : "buriti"));
  if (cmd === "run") {
    const R = await runModel({ exe, file: arg("file"), label: arg("label"), id: arg("id"), kind: arg("kind", "family"), sha256: arg("sha256"), out: arg("out", "ci-out/models"), goldenDir: arg("golden-dir"), variant: arg("variant", "default"), record: a.includes("--record"), date: arg("date"), how: arg("how"), howFile: arg("how-file"), source: arg("source"), argv: a.slice(1) });
    const c = R.comparison;
    console.log(`${R.label} [${R.variant}] ${R.status}${R.error ? ": " + R.error : ""}; sampler: ${R.sampler}${c ? "; verdict: " + c.verdict + (c.first_divergence != null ? " (first divergence at " + c.first_divergence + ")" : "") : ""}`);
    for (const r of R.runs) console.log(`  ${r.prompt_id}: ${r.ok ? r.tokens.length + " tokens, digest " + r.digest : "FAILED " + r.error}`);
    process.exit(R.status === "ok" ? 0 : 1);
  } else if (cmd === "convert") {
    const R = await convertRun({ exe, folder: arg("folder"), types: arg("types"), out: arg("out", "ci-out/models"), goldenDir: arg("golden-dir"), record: a.includes("--record"), source: arg("source"), date: arg("date"), keep: arg("keep", ""), keepDir: arg("keep-dir"), how: arg("how"), howFile: arg("how-file"), argv: a.slice(1) });
    console.log(`convert ${R.folder}: ${R.status}${R.error ? ": " + R.error : ""}`);
    for (const x of R.outputs) console.log(`  ${x.type}: ${x.error ? "FAILED " + x.error : x.bytes + " bytes " + x.sha256 + (x.windows_sha256 ? (x.equal ? " == windows" : " != windows") : " (not recorded)")}`);
    process.exit(R.status === "ok" ? 0 : 1);
  } else { console.error("usage: node tools/models-run.js run|convert ..."); process.exit(2); }
}
if (require.main === module) main().catch((e) => { console.error("models-run failed: " + e.message); process.exit(1); });
module.exports = { runModel, convertRun, compactGolden, provenance, buritiEnv };
