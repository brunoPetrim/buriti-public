// Cross-platform reproducibility of the own engine with real models (D161): the data and the logic behind the manual workflow
// .github/workflows/validate-models.yml. No packages, no network; it only reads files and prints.
//
//   node tools/ci-models.js matrix           build the job matrices from the workflow inputs (env MODELS, OSES, MISTRAL, FORMATS); prints
//                                            `key=value` lines for $GITHUB_OUTPUT. Unknown names are refused (exit 2).
//   node tools/ci-models.js entry <id>       url, SHA-256, file and size of a family model, from src/catalog/data.json (tab separated);
//                                            exit 3 with a message when the entry or its hash is missing: the workflow then SKIPS.
//   node tools/ci-models.js format <label>   the same for one quantization format of tools/fixtures/models/formats.json
//   node tools/ci-models.js sampler          which golden files were recorded with which sampler setting (round a76), and which old ones
//                                            provably hold the plain first choice already
//   node tools/ci-models.js adopt <new.json> <second.json> [--write] [--golden-dir <dir>]
//                                            a new recording replaces the old file only when a second run reproduces it (see adoptCommand)
//   node tools/ci-models.js regold-list [--golden-dir <dir>] <dir> [<dir> ...]
//                                            the golden files and where each model file is on this disk (tab separated; see regoldList)
//   node tools/ci-models.js check            tables against src/catalog/data.json, goldens against the tables, the workflow against the CI rules
//   node tools/ci-models.js --self-test      planted-bug proofs of the comparison and of the checks
//
// As a module it gives tools/models-run.js the comparison with the golden files, and tools/ci-report.js the section `models` of the
// single report block (buildModelsSection / renderModelsMd; nothing else of the report is touched).
//
// What a GOLDEN is: for one model FILE (identified by its SHA-256) the greedy continuation (temperature 0, 24 tokens, the 3 prompts of
// tools/fixtures/models/prompts.json) recorded on the owner's Windows x86-64 machine with the own engine on the CPU (AVX2 path), over
// the app's own /v1/chat/completions with logprobs. A token is identified by the first 8 hex characters of the SHA-256 of its BYTES
// (the HTTP API does not return token ids; two different ids with the same bytes are not told apart, which cannot change a verdict in
// practice). The golden keeps no model text except a 40-character excerpt.
// A mismatch is a FINDING, never hidden and never an automatic failure: float summation order can differ between CPUs.
//
// THE SAMPLER SETTING (round a76, 2027-01-01). Temperature 0 is not "the raw first choice" on the chat route of the own engine: its
// default applies a repeat penalty of 1.05 to every distinct token of the last 64 (prompt included) BEFORE the pick (src/native/mod.rs,
// `generate` and `apply_penalties`), while the log-probabilities it reports are the raw ones. So an old recording can hold a token that is
// not the top of its own list, and two machines can part there with a NEGATIVE raw gap, which the rule of the alternates refuses.
// Since round a76 the recorder, validate-models and the "Help us" battery all send the fields `sampler_request` of prompts.json
// ({ repeat_penalty: 1, frequency_penalty: 0, presence_penalty: 0 }: fields the /v1 route already had), which makes the pick the plain
// argmax of the raw logits. A golden says how it was recorded in `settings.sampler` ("plain"; a file without it is an old recording,
// "default"), a run in `sampler`. A golden and a run of different settings are NEVER compared: the verdict is the named state
// VERDICT_OLD ("recorded with the old setting, not compared"), not a difference. The same rule is in src/helpme/golden.rs (`old_recording`).
"use strict";
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");

const SCHEMA_GOLDEN = "buriti-model-golden/1";
const SCHEMA_RUN = "buriti-model-run/1";
const SCHEMA_CONVERT = "buriti-model-convert/1";
const FIXTURES = path.join(__dirname, "fixtures", "models");
const OSES = { "ubuntu-latest": "Linux x86-64 (AVX2)", "ubuntu-24.04-arm": "Linux ARM64 (NEON)", "macos-15": "macOS ARM64 (NEON)" };
const TOP = 5;
const SAMPLER_PLAIN = "plain"; // the plain first choice at every token
const SAMPLER_OLD = "default"; // the chat default of the own engine (repeat penalty 1.05): every recording before round a76
const PLAIN_REQUEST = { repeat_penalty: 1, frequency_penalty: 0, presence_penalty: 0 };
const VERDICT_OLD = "recorded with the old setting, not compared";
const VERDICT_RUN_OLD = "asked with the old setting, not compared";
const samplerOfGolden = (g) => (g && g.settings && g.settings.sampler === SAMPLER_PLAIN ? SAMPLER_PLAIN : SAMPLER_OLD);
const samplerOfRun = (r) => (r && r.sampler === SAMPLER_PLAIN ? SAMPLER_PLAIN : SAMPLER_OLD);
// What a request of the 3 fixed prompts adds to its body, from prompts.json: { name, request }. A prompts file without `sampler` is the old setting.
function samplerOfPrompts(p) {
  if (!p || p.sampler !== SAMPLER_PLAIN) return { name: SAMPLER_OLD, request: {} };
  const q = p.sampler_request;
  if (!q || typeof q !== "object" || JSON.stringify(Object.keys(q).sort().map((k) => [k, q[k]])) !== JSON.stringify(Object.keys(PLAIN_REQUEST).sort().map((k) => [k, PLAIN_REQUEST[k]]))) throw new Error("prompts.json says sampler 'plain' but its sampler_request is not " + JSON.stringify(PLAIN_REQUEST));
  return { name: SAMPLER_PLAIN, request: { ...q } };
}
// The first token of an answer that is NOT its own first choice (it is below the top of its own list of raw choices), or -1. With the
// plain setting there is none; two choices with the same rounded number are a tie and pass; a key-only token has nothing to check.
const notFirstChoice = (tokens) => normTokens(tokens).findIndex((t) => t && Array.isArray(t.top) && t.top.length > 0 && t.top[0][0] !== t.k && typeof t.lp === "number" && t.top[0][1] > t.lp);

// One row per own-engine family: the smallest catalog entry that fits a 14 GB disk (every standard runner has 14 GB and the model is
// deleted after its job). `def`: part of the default subset. `linux_only`: needs the Mistral input and is never started on macOS (7 GB RAM).
// Qwen3-MoE is NOT here: its smallest catalog file is 18.5 GB, which does not fit; Phi-4 (9 GB) neither.
const FAMILIES = [
  { id: "qwen2.5-0.5b", family: "Qwen2", def: true },
  { id: "qwen2.5-coder-0.5b", family: "Qwen2.5-Coder", def: false },
  { id: "qwen3-0.6b", family: "Qwen3", def: true },
  { id: "llama3.2-1b", family: "Llama 3.x", def: true },
  { id: "gemma3-1b", family: "Gemma 3", def: true },
  { id: "starcoder2-3b", family: "StarCoder2", def: true },
  // round a76: three base code models without a chat template, as StarCoder2 3B (the chat route writes plain text)
  { id: "deepseek-coder-1.3b-base", family: "DeepSeek Coder 1.3B base (llama, BPE with no pre-tokenizer name)", def: false },
  { id: "granite-3b-code-base", family: "Granite 3B Code base (llama, refact pre-tokenizer, biases)", def: false },
  { id: "codegemma-2b", family: "CodeGemma 2B (gemma, the first Gemma: 8 query heads on 1 KV head)", def: false },
  { id: "phi-4-mini", family: "Phi-4-mini", def: true },
  { id: "aion-1.0-2.3b", family: "Aion 1.0 Instruct 2.3B (aion: the Qwen3 layer with sliding and full layers)", def: false },
  // round a76: six architectures written from the llama.cpp source. Since 0.9.14 Spark-X2.5, K2-Horizon, Quark and Maple are verified (compared with
  // llama.cpp on the real files); Spark-X2.5 (both), K2-Horizon and Quark have a recorded answer since then, Mimir and Maple have none
  { id: "spark-x2.5-1.7b", family: "Spark-X2.5 1.7B (spark2_5: a gate per attention head, sliding and full layers with two rotary plans, exact GELU)", def: false },
  { id: "spark-x2.5-4b", family: "Spark-X2.5 4B (spark2_5, 36 layers; 2.6 GB)", def: false },
  { id: "k2-horizon-3.7b", family: "K2-Horizon 3.7B (k2-horizon: a dense layer with a group RMS norm; 3.2 GB: tight on the 7 GB macOS machine, as OLMoE)", def: false },
  { id: "dfm-mimir-v1.8-mini", family: "DFM Mimir v1.8 Mini (hrm_text: low/high stacks in cycles, causal mode of llama.cpp)", def: false },
  { id: "dfm-mimir-v1.8-1b", family: "DFM Mimir v1.8 1B (hrm_text, 128 cache slots over 32 layers)", def: false },
  { id: "quark-150m", family: "Quark 150M (quark: value residual, convolution blended with sliding attention, ReLU squared)", def: false },
  // 5 GB and about 10 GB of RAM: never on the 7 GB macOS machine
  { id: "maple-preview-20b-a1b", family: "Maple preview 20B-A1B (maple: Qwen3-MoE layer, ternary experts, clamped SwiGLU, RoPE on sliding layers only; 5 GB, Linux only, input mistral_7b)", def: false, linux_only: true },
  { id: "granite-3.1-3b-moe", family: "Granite-MoE", def: true },
  { id: "olmoe-1b-7b", family: "OLMoE (4.2 GB: fits the disk; tight on the 7 GB macOS machine)", def: false },
  { id: "phi-3.5-mini", family: "Phi-3.5 mini", def: false },
  { id: "gemma2-2b", family: "Gemma 2", def: false },
  { id: "mistral-7b-v0.3", family: "Mistral v0.3 (4.4 GB; Linux only, input mistral_7b)", def: false, linux_only: true },
  { id: "tinyllama-1.1b", family: "TinyLlama (Llama, Zephyr chat format)", def: false },
  { id: "mobilellama-1.4b", family: "MobileLLaMA 1.4B (Llama, Vicuna chat format)", def: false },
  { id: "mobilellama-2.7b", family: "MobileLLaMA 2.7B (Llama, Vicuna chat format, head dim 80)", def: false },
  { id: "granite-4.2-3b", family: "Granite 4.2 (dense)", def: false },
  { id: "granite-4.2-8b", family: "Granite 4.2 8B (dense; 5.3 GB file: fits the 14 GB disk; the 7 GB macOS machine is tight, as for Ornith and Ling)", def: false },
  { id: "gemma3-270m", family: "Gemma 3 270M (Q8_0, the smallest one)", def: false },
  { id: "nemotron-3-nano-4b", family: "Nemotron 3 Nano 4B (nemotron_h, state space layers and attention)", def: false },
  { id: "sea-lion-v5-e2b", family: "Gemma-SEA-LION v5 E2B (Gemma 4, text)", def: false },
  { id: "smollm3-3b", family: "SmolLM3 (NoPE layers)", def: false },
  { id: "nanbeige4.3-3b", family: "Nanbeige4.3 3B (looped Llama layers)", def: false },
  { id: "ternary-bonsai", family: "ternary-bonsai", def: false },
  { id: "ternary-bonsai-2-2b", family: "Ternary Bonsai 2 2B (Qwen 3.5 with rotated ternary weights)", def: false },
  { id: "ternary-bonsai-2-9b", family: "Ternary Bonsai 2 9B (Qwen 3.5 with rotated ternary weights; 2.6 GB)", def: false },
  { id: "ling-3.0-tiny", family: "Ling-3.0-tiny (bailingmoe3, linear and latent attention)", def: false },
  { id: "lfm2.5-8b-a1b", family: "Liquid LFM2.5 8B-A1B (lfm2moe, routed experts; 5.2 GB file: fits the 14 GB disk; the 7 GB macOS machine is tight, as for Ornith and Ling)", def: false },
  { id: "lfm2.5-1.2b", family: "Liquid LFM2.5 (gated short convolutions)", def: false },
  { id: "lfm3-1.7b", family: "Liquid LFM3 (convolutions, sliding window)", def: false },
  { id: "sea-lion-v4-4b", family: "Gemma-SEA-LION v4 4B (Gemma 3, text)", def: false },
  { id: "minicpm5-1b", family: "MiniCPM5 1B", def: false },
  { id: "minicpm5-2b", family: "MiniCPM5 2B", def: false },
  { id: "qwen3.5-4b", family: "Qwen 3.5 4B (Gated DeltaNet hybrid)", def: false },
  { id: "occ-4b", family: "OCC 4B (a fine-tune of Qwen 3.5 4B for agent work)", def: false },
  { id: "jan-v3.5-4b", family: "Jan v3.5 4B (Qwen 3 fine-tune)", def: false },
  { id: "qwen3-4b-2507", family: "Qwen3 4B Instruct 2507", def: false },
  { id: "ministral-3-3b", family: "Ministral 3 3B (mistral3)", def: false },
  { id: "qwen3.5-2b", family: "Qwen 3.5 2B (Gated DeltaNet hybrid)", def: false },
  { id: "hy-mt3-1.8b", family: "Hy-MT3 1.8B (hunyuan-dense, translation)", def: false },
  { id: "afrislm-2b", family: "TranslatePsy-AfriSLM 2B (a fine-tune of Qwen 3.5 2B, translation)", def: false },
  { id: "gemma4-e2b-qat", family: "Gemma 4 E2B QAT Q4_0 by Google (text only here)", def: false },
  { id: "qwen3vl-4b", family: "Qwen3-VL 4B (text only here)", def: false },
  { id: "ornith-1.5-9b", family: "Ornith 1.5 9B (Qwen 3.5 fine-tune; 5.8 GB)", def: false },
  // 8.5 GB: the largest file here. Never on the 7 GB macOS machine, and only with the input mistral_7b (the switch for the big Linux-only files);
  // whether it fits the 14 GB disk beside the build is NOT known (Phi-4, 9 GB, was judged not to): the first run says. Its first whole-file run anywhere.
  { id: "minicpm5-15b-a2.5b", family: "MiniCPM5 15B-A2.5B (minicpm5_moe, routed experts; 8.5 GB, Linux only, input mistral_7b)", def: false, linux_only: true },
];
// Quantization formats of Llama 3.2 1B Instruct (tools/fixtures/models/formats.json: Hub repository, pinned revision, SHA-256).
const DEFAULT_FORMATS = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q2_K", "Q3_K_M", "IQ4_XS", "IQ3_XXS", "IQ2_XS", "IQ1_S"];

const sha256 = (s) => crypto.createHash("sha256").update(s).digest("hex");
const rdJson = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const optJson = (p) => { try { return rdJson(p); } catch (_) { return null; } };

const CATALOG = require("./catalog-data.js");
// ---------------------------------------------------------------- catalog (the repository's own src/catalog/data.json)
function catalogEntries(src) {
  return CATALOG.lenient(src).models.map((e) => ({ id: e.id, file: e.file, url: e.url, size: e.size, sha256: e.sha256 }));
}
const loadCatalog = () => catalogEntries(fs.readFileSync(path.join(__dirname, "..", CATALOG.DATA), "utf8"));
const loadFormats = () => optJson(path.join(FIXTURES, "formats.json")) || [];
const loadPrompts = () => rdJson(path.join(FIXTURES, "prompts.json"));

// ---------------------------------------------------------------- the matrix of the workflow
const { expandList } = require("./ci-list.js");
const csv = (s) => String(s == null ? "" : s).split(/[,\s]+/).map((x) => x.trim()).filter(Boolean);
const SAFE = /^[A-Za-z0-9_.\-]+$/;
function planMatrix(inp = {}) {
  const notes = [];
  const refuse = (m) => { const e = new Error(m); e.refuse = true; throw e; };
  const oses = inp.oses ? csv(inp.oses) : Object.keys(OSES);
  for (const o of oses) if (!OSES[o]) refuse(`unknown runner "${String(o).slice(0, 40)}"; allowed: ${Object.keys(OSES).join(", ")}`);
  // `all` (any case, alone or inside the list) = every family that is not linux_only (Mistral 7B has its own input); shared parser: tools/ci-list.js
  const ids = expandList(inp.models, { all: FAMILIES.filter((f) => !f.linux_only).map((f) => f.id), def: FAMILIES.filter((f) => f.def).map((f) => f.id), noneOk: true }).items;
  const mistral = String(inp.mistral) === "true";
  if (mistral && !ids.includes("mistral-7b-v0.3")) ids.push("mistral-7b-v0.3");
  const include = [];
  const seen = new Set();
  for (const id of ids) {
    const fam = FAMILIES.find((f) => f.id === id);
    if (!fam) refuse(`unknown model "${String(id).slice(0, 40)}"; allowed: ${FAMILIES.map((f) => f.id).join(", ")}, all, none`);
    if (seen.has(id)) continue;
    seen.add(id);
    if (fam.linux_only && !mistral) { notes.push(`${id} needs the input mistral_7b: not started`); continue; }
    for (const os of oses) {
      if (fam.linux_only && os.startsWith("macos")) { notes.push(`${id} is not started on ${os} (7 GB of RAM)`); continue; }
      include.push({ os, id, label: id.replace(/[^A-Za-z0-9]+/g, "-"), name: `${fam.family.split(" (")[0]} on ${OSES[os]}` });
    }
  }
  const fmt = loadFormats();
  const labels = expandList(inp.formats, { all: fmt.map((f) => f.label), def: DEFAULT_FORMATS, noneOk: true }).items;
  for (const l of labels) if (!SAFE.test(l) || !fmt.some((f) => f.label === l)) refuse(`unknown format "${String(l).slice(0, 40)}"; allowed: ${fmt.map((f) => f.label).join(", ")}, all, none`);
  const formats = labels.length ? { include: oses.map((os) => ({ os, name: `Formats and converter on ${OSES[os]}` })) } : { include: [] };
  return { families: { include }, formats, formats_list: [...new Set(labels)].join(" "), has_families: include.length > 0, has_formats: formats.include.length > 0, notes };
}

// ---------------------------------------------------------------- tokens, logprobs, comparison
const keyOf = (bytes) => sha256(Buffer.from(bytes)).slice(0, 8);
const r4 = (x) => Math.round(x * 10000) / 10000;
// One /v1/chat/completions answer (stream false, logprobs true) -> compact tokens [{k, lp, top: [[k, lp], ...]}]. Also reads the
// legacy completions shape (tokens + token_logprobs + top_logprobs keyed by text) so that a change of shape is not silently empty.
function tokensOfChoice(choice) {
  const lp = choice && choice.logprobs;
  if (!lp) return [];
  const bytesOf = (e) => (Array.isArray(e.bytes) ? e.bytes : Array.from(Buffer.from(String(e.token == null ? "" : e.token), "utf8")));
  if (Array.isArray(lp.content)) {
    return lp.content.map((e) => ({ k: keyOf(bytesOf(e)), lp: r4(+e.logprob), top: (e.top_logprobs || []).slice(0, TOP).map((t) => [keyOf(bytesOf(t)), r4(+t.logprob)]) }));
  }
  if (Array.isArray(lp.tokens)) {
    return lp.tokens.map((t, i) => ({ k: keyOf(Buffer.from(String(t), "utf8")), lp: r4(+lp.token_logprobs[i]), top: Object.entries((lp.top_logprobs && lp.top_logprobs[i]) || {}).slice(0, TOP).map(([a, b]) => [keyOf(Buffer.from(a, "utf8")), r4(+b)]) }));
  }
  return [];
}
const digestOf = (tokens) => sha256(tokens.map((t) => t.k).join(",")).slice(0, 16);

// Golden prompt vs the run of the same prompt. Position of the first different token, the drift of the log-probabilities before it,
// and what the golden's own distribution says about the token the run chose (the gap is the margin of the golden's top-1 over it).
function compareTokens(g, r) {
  const gt = g.tokens, rt = r.tokens;
  const n = Math.min(gt.length, rt.length);
  let div = null;
  let maxd = 0;
  for (let i = 0; i < n; i++) {
    if (gt[i].k !== rt[i].k) { div = i; break; }
    if (typeof gt[i].lp === "number" && typeof rt[i].lp === "number") maxd = Math.max(maxd, Math.abs(gt[i].lp - rt[i].lp)); // a key-only token of an alternate has no number
  }
  if (div === null && gt.length !== rt.length) div = n; // one of the two stopped earlier (end of text) and the other did not
  const out = { same: div === null, golden_tokens: gt.length, run_tokens: rt.length, first_divergence: div, max_abs_dlogprob_before: r4(maxd) };
  if (div !== null) {
    const ge = gt[div], re = rt[div];
    out.golden_token_ended = !ge;
    out.run_token_ended = !re;
    if (ge && re) {
      const top = ge.top || [];
      const rank = top.findIndex((t) => t[0] === re.k);
      out.top1_differs = true; // greedy, but NOT necessarily the raw top-1: the sampler penalties run before the pick (see sampler_adjusted)
      out.run_token_rank_in_golden_top = rank >= 0 ? rank + 1 : null;
      out.golden_gap_top1_to_run_token = rank >= 0 ? r4(ge.lp - top[rank][1]) : null;
      const rtop = re.top || [];
      const rrank = rtop.findIndex((t) => t[0] === ge.k);
      out.golden_token_rank_in_run_top = rrank >= 0 ? rrank + 1 : null;
      out.run_gap_top1_to_golden_token = rrank >= 0 ? r4(re.lp - rtop[rrank][1]) : null;
      const gap = Math.min(...[out.golden_gap_top1_to_run_token, out.run_gap_top1_to_golden_token].filter((x) => x !== null));
      // The reported log-probabilities are RAW (before the sampler: repeat penalty etc., D91), but the token each side emitted was chosen
      // AFTER the sampler (the chat default has a repeat penalty of 1.05 even at temperature 0). A negative gap therefore means that one
      // side emitted a token that is NOT the top of its own raw distribution: a sampler decision, not a float near-tie and not a
      // sign error of this measure. Such a case is flagged and never counted as a near-tie.
      out.sampler_adjusted = Number.isFinite(gap) && gap < 0;
      out.near_tie = Number.isFinite(gap) && gap >= 0 && gap < NEAR_TIE;
      out.tie_gap = Number.isFinite(gap) ? r4(gap) : null;
      // Three honest classes (2026-12-09). The gap is read from RAW logprobs, but the token that was emitted was chosen AFTER the sampler
      // (repeat penalty), so when the sampler changed the pick (sampler_adjusted) the raw gap says nothing about whether the two engines
      // were close in the distribution that was really used: that is "unknown", NOT "not a near-tie" (a negative gap is no proof of a large one).
      out.tie_class = out.sampler_adjusted ? "unknown (gap on raw logits)" : out.near_tie ? "near-tie" : "not a near-tie";
    }
  }
  return out;
}
const NEAR_TIE = 0.05; // log-probability gap below which two candidates are a near-tie (float summation order can flip them)
const DRIFT = 0.01; // identical tokens but a log-probability that moved by more than this is reported as drift

// All prompts of a run against the golden of the same file. Verdict: same / diverges late / diverges early (the first divergence of
// the worst prompt: late = in the second half of the shorter continuation, early = in the first half).
// A golden may carry `alternatives`: OTHER ACCEPTED ANSWERS of the same file, one per class of machines (the float summation order of the
// non-AVX2 paths: Linux ARM64, macOS, x86 with BURITI_FORCE_GENERIC=1). A run that differs from the main golden but equals an alternate
// token for token on every prompt is "same" and the report says "same as the accepted answer for <family>"; anything else stays a finding.
// 2026-12-25; round a74 (2026-12-30) made the note and its facts mandatory. The same rules are in src/helpme/golden.rs (`alt_problems`):
//   family     the class of machines, as the report prints it (for example "ARM64")
//   machines   which machines gave this answer
//   source     the run id or the day of the report it was taken from
//   note       why it is accepted, in words
//   threshold  a number above 0 and at most ALT_THRESHOLD_MAX: at the first token where the alternate leaves the main answer, the
//              log-probability gap between the two choices (the smaller of what each side recorded) must be known, not negative, below it
//   prompts    ONLY the prompts that differ need be listed: [{ id, tokens }]; a prompt that is not listed must equal the main answer.
//              A token is its key ("5dd272b4") or the whole entry of the golden files ([key, logprob, [[key, logprob], ...]]).
// An alternate is exact tokens, never a tolerance: the threshold decides whether the alternate may EXIST, not which runs match it.
// An alternate that breaks a rule is REFUSED: never compared, and listed in `refused_alternatives`.
const ALT_THRESHOLD_MAX = 0.5;
const normTokens = (tokens) => (Array.isArray(tokens) ? tokens : []).map((t) => (typeof t === "string" ? { k: t, lp: null, top: [] } : Array.isArray(t) ? { k: t[0], lp: t[1], top: t[2] || [] } : t));
function altProblems(golden, alt) {
  if (!alt || typeof alt !== "object") return ["it is not an object"];
  const bad = [];
  const str = (x) => (typeof x === "string" ? x.trim() : "");
  if (!str(alt.family)) bad.push("it does not name its class of machines (family)");
  if (!str(alt.note)) bad.push("it has no note that says why it is accepted");
  if (!str(alt.machines) || !str(alt.source)) bad.push("it does not say which machines gave it (machines) and in which run or on which day (source)");
  if (!(typeof alt.threshold === "number" && alt.threshold > 0 && alt.threshold <= ALT_THRESHOLD_MAX)) bad.push("its threshold must be a number above 0 and at most " + ALT_THRESHOLD_MAX);
  // an alternate is exact tokens of ONE sampler setting: in a file recorded with the plain first choice, one that does not say it was taken
  // the same way is a leftover of the old recording (`adopt` moves those to stale_alternatives)
  if (samplerOfGolden(golden) === SAMPLER_PLAIN && alt.sampler !== SAMPLER_PLAIN) bad.push("it was taken with the old sampler setting and the main answer was recorded again with the plain first choice");
  const ps = Array.isArray(alt.prompts) ? alt.prompts : [];
  if (!ps.length) bad.push("it lists no prompt");
  let differs = 0;
  ps.forEach((p, i) => {
    const id = p && p.id;
    const m = ((golden && golden.prompts) || []).find((x) => x.id === id);
    if (!m) { bad.push(`prompt '${id}' is not a prompt of this file`); return; }
    if (ps.slice(0, i).some((q) => q && q.id === id)) bad.push(`prompt '${id}' is listed twice`);
    const toks = normTokens(p.tokens);
    if (!toks.length || toks.some((x) => !x || typeof x.k !== "string" || !x.k)) { bad.push(`prompt '${id}' has no tokens or an empty token`); return; }
    const c = compareTokens({ tokens: normTokens(m.tokens) }, { tokens: toks });
    if (c.same) return;
    differs++;
    const g = c.tie_gap;
    if (typeof g !== "number") bad.push(`prompt '${id}' leaves the main answer at token ${c.first_divergence} and the gap between the two choices cannot be read (one answer ended there, or neither lists the other's token)`);
    else if (!(g >= 0 && g < alt.threshold)) bad.push(`prompt '${id}' leaves the main answer at token ${c.first_divergence} with a gap of ${g.toFixed(4)}, which is not between 0 and its threshold ${alt.threshold}`);
  });
  if (!differs && ps.length && !bad.length) bad.push("it equals the main answer on every prompt it lists");
  return bad;
}
// The prompts an alternate stands for: its own where it lists one, the main answer everywhere else.
const altPrompts = (golden, alt) => (golden.prompts || []).map((m) => { const p = alt.prompts.find((x) => x.id === m.id); return p ? { ...p, tokens: normTokens(p.tokens) } : m; });
// The words of the report for a run that equals an alternate.
const altWords = (c) => `same as the accepted answer for ${c.matched_family} (machines: ${c.family_machines}; from: ${c.family_source}; where it leaves the main answer the gap between the two choices is below ${c.family_threshold}; ${c.family_note})`;
// A golden and a run of different sampler settings: the named state, with the facts, and NO prompt compared. null = compare.
function samplerMismatch(golden, run) {
  if (!golden) return null;
  const gs = samplerOfGolden(golden), rs = samplerOfRun(run);
  if (gs === rs) return null;
  const verdict = gs === SAMPLER_OLD ? VERDICT_OLD : VERDICT_RUN_OLD;
  return {
    status: "not compared", verdict, golden_sampler: gs, run_sampler: rs,
    golden_platform: (golden.recorded && golden.recorded.platform) || null, golden_date: (golden.recorded && golden.recorded.date) || null,
    why: gs === SAMPLER_OLD
      ? "the answer of this file was recorded with the chat default (a repeat penalty of 1.05 before the pick) and this run asked for the plain first choice at every token; the two can differ without any defect, so nothing is compared until the file is recorded again"
      : "this file was recorded with the plain first choice and this run was made with the chat default (a repeat penalty of 1.05 before the pick): run it again with the current tools",
    prompts: [],
  };
}
function compareRun(golden, run, nTokens = 24) {
  const sm = samplerMismatch(golden, run);
  if (sm) return sm;
  const main = compareRunOne(golden, run, nTokens);
  if (!golden || !Array.isArray(golden.alternatives) || !golden.alternatives.length) return main;
  const refused = [];
  let hit = null;
  for (const alt of golden.alternatives) {
    const why = altProblems(golden, alt);
    if (why.length) { refused.push(`${(alt && typeof alt.family === "string" && alt.family.trim()) || "(no family)"}: ${why[0]}`); continue; }
    if (hit || main.verdict === "same" || main.verdict === "could not compare") continue;
    const r = compareRunOne({ prompts: altPrompts(golden, alt), recorded: golden.recorded }, run, nTokens);
    if (r.verdict === "same") hit = { ...r, matched_family: alt.family.trim(), family_note: alt.note.trim(), family_machines: alt.machines.trim(), family_source: alt.source.trim(), family_threshold: alt.threshold, main_verdict: main.verdict, main_first_divergence: main.first_divergence };
  }
  const out = hit || main;
  if (refused.length) out.refused_alternatives = refused;
  return out;
}

function compareRunOne(golden, run, nTokens = 24) {
  if (!golden) return { status: "no golden", verdict: "no golden", prompts: [] };
  const prompts = [];
  for (const rp of run.runs) {
    const gp = (golden.prompts || []).find((x) => x.id === rp.prompt_id);
    if (!gp) { prompts.push({ prompt_id: rp.prompt_id, error: "the golden has no such prompt" }); continue; }
    if (!rp.ok) { prompts.push({ prompt_id: rp.prompt_id, error: "the run failed: " + String(rp.error || "").slice(0, 120) }); continue; }
    const one = compareTokens(gp, rp);
    // the keys of a run that differs (hashes only): what `ci-models.js alt` needs to record it as another accepted answer
    if (!one.same) one.run_keys = rp.tokens.map((x) => x.k).join(",");
    prompts.push({ prompt_id: rp.prompt_id, ...one });
  }
  const diverged = prompts.filter((p) => p.first_divergence != null);
  const failed = prompts.filter((p) => p.error);
  const drift = prompts.filter((p) => p.same && p.max_abs_dlogprob_before > DRIFT);
  let verdict;
  if (failed.length) verdict = "could not compare";
  else if (!diverged.length) verdict = "same";
  else {
    const first = Math.min(...diverged.map((p) => p.first_divergence));
    const len = Math.min(nTokens, ...diverged.map((p) => Math.min(p.golden_tokens, p.run_tokens) || nTokens));
    verdict = first >= Math.ceil(len / 2) ? "diverges late" : "diverges early";
  }
  const ties = diverged.filter((p) => p.near_tie).length;
  const unknownTies = diverged.filter((p) => p.sampler_adjusted).length;
  return {
    status: "compared",
    verdict,
    // where the golden was recorded: the divergences repeat at the same token on every platform when the golden is the odd one out (D468)
    golden_platform: (golden.recorded && golden.recorded.platform) || null,
    golden_date: (golden.recorded && golden.recorded.date) || null,
    prompts_same: prompts.filter((p) => p.same).length,
    prompts_total: prompts.length,
    first_divergence: diverged.length ? Math.min(...diverged.map((p) => p.first_divergence)) : null,
    diverged_at_a_near_tie: ties,
    diverged_tie_unknown_sampler_adjusted: unknownTies,
    drift_prompts: drift.length,
    max_abs_dlogprob_before: r4(Math.max(0, ...prompts.map((p) => p.max_abs_dlogprob_before || 0))),
    prompts,
  };
}

// Which families of FAMILIES have a golden, per golden set (2026-12-09). Two sets exist: tools/fixtures/models (default route, f32 RoPE) and
// tools/fixtures/models-ropef64 (BURITI_ROPE_F64=1, the rope_f64 input of validate-models). A family counts as covered when a golden file of the
// set carries the SHA-256 of the catalog file of that family. Mistral 7B is a family too (Linux only). `root` is the repository.
const GOLDEN_SETS = [
  { id: "default", name: "default route (f32 RoPE)", dir: "tools/fixtures/models" },
  { id: "rope_f64", name: "BURITI_ROPE_F64=1 (rope_f64 input)", dir: "tools/fixtures/models-ropef64" },
];
function goldenCoverage(root = path.join(__dirname, "..")) {
  let cat = [];
  try { cat = catalogEntries(fs.readFileSync(path.join(root, CATALOG.DATA), "utf8")); } catch (_) { return { status: "unknown", why: "src/catalog/data.json not readable" }; }
  const sets = [];
  for (const gs of GOLDEN_SETS) {
    const have = new Set();
    let files = [];
    try { files = fs.readdirSync(path.join(root, gs.dir)).filter((x) => x.startsWith("golden-") && x.endsWith(".json")); } catch (_) {}
    for (const f of files) { const j = optJson(path.join(root, gs.dir, f)); if (j && j.schema === SCHEMA_GOLDEN && j.model && j.model.sha256) have.add(j.model.sha256); }
    const covered = [], missing = [];
    for (const fam of FAMILIES) {
      const e = cat.find((x) => x.id === fam.id);
      (e && have.has(e.sha256) ? covered : missing).push(fam.id);
    }
    sets.push({ id: gs.id, name: gs.name, dir: gs.dir, goldens_in_dir: files.length, families_with_golden: covered, families_without_golden: missing });
  }
  return { status: "measured", sets };
}

function findGolden(dir, sha) {
  let files = [];
  try { files = fs.readdirSync(dir).filter((f) => /\.json$/.test(f) && f.startsWith("golden-")); } catch (_) {}
  for (const f of files) {
    const j = optJson(path.join(dir, f));
    if (j && j.schema === SCHEMA_GOLDEN && j.model && j.model.sha256 === sha) {
      // the file keeps one compact line per token, [key, logprob, [[key, logprob], ...]]
      for (const p of [...(j.prompts || []), ...((Array.isArray(j.alternatives) ? j.alternatives : []).flatMap((a) => (a && Array.isArray(a.prompts) ? a.prompts : [])))]) if (p && typeof p === "object") p.tokens = normTokens(p.tokens);
      return j;
    }
  }
  return null;
}

// ---------------------------------------------------------------- the `models` section of the report
const cut = (s, n) => { s = String(s == null ? "" : s); return s.length > n ? s.slice(0, n - 1) + "~" : s; };
function readDirJson(dir, prefix) {
  let files = [];
  try { files = fs.readdirSync(dir).filter((f) => f.endsWith(".json")).sort(); } catch (_) {}
  const out = [];
  for (const f of files) {
    const j = optJson(path.join(dir, f));
    if (j && typeof j.schema === "string" && j.schema.startsWith(prefix)) out.push(j);
    else if (!j) out.push({ schema: "unreadable", file: f });
  }
  return out;
}
function buildModelsSection(dir, phases = {}) {
  const sub = path.join(dir, "models");
  const runs = readDirJson(sub, "buriti-model-run/");
  const conv = readDirJson(sub, "buriti-model-convert/");
  const mPhases = Object.keys(phases).filter((p) => p.startsWith("model_run") || p === "batch_real" || p === "convert_run");
  const out = {
    status: runs.length || conv.length ? "measured" : mPhases.length ? "no result file" : "not run",
    note: "Only the manual validate-models workflow fills this. Greedy continuations (temperature 0, 24 tokens, 3 fixed prompts) of the own engine on this machine, compared with GOLDEN files recorded on the owner's Windows x86-64 machine (AVX2). A mismatch is a FINDING, not a failure: float summation order can differ between CPUs. Timings are one run on a shared noisy runner: NOT a speed claim.",
    not_covered: NOT_COVERED_MODELS,
    runs: [],
    convert: [],
    disk_notes: [],
    batch_checks: [],
    golden_coverage: goldenCoverage(),
  };
  out.golden_set_used = runs.some((j) => (j.notes || []).some((n) => /BURITI_ROPE_F64=1/.test(String(n)))) ? "rope_f64" : "default";
  for (const j of runs) {
    if (j.schema === "unreadable") { out.runs.push({ label: j.file, status: "unreadable" }); continue; }
    out.runs.push({
      kind: j.kind, label: j.label, variant: j.variant, file: j.file, size: j.size, sha256: j.sha256, platform: j.platform, arch: j.arch,
      // the first 8 lines of the engine, then the lines of the NEON attention diagnosis (BURITI_DIAG_NEON_ATTN), which come later in the log
      sampler: samplerOfRun(j),
      cpu_path: [...new Set([...(j.engine_log || []).filter((l) => !/DIAG/.test(l)).slice(0, 8), ...(j.engine_log || []).filter((l) => !/DIAG/.test(l) && /NEON|repack|kernels|experimental|attention/i.test(l)).slice(0, 8), ...(j.engine_log || []).filter((l) => /DIAG/.test(l)).slice(0, 16)])].map((l) => cut(l, 400)),
      status: j.status, error: j.error ? cut(j.error, 300) : undefined,
      verdict: j.comparison ? j.comparison.verdict : "no comparison",
      comparison: j.comparison ? { ...j.comparison, prompts: (j.comparison.prompts || []).map((p) => ({ ...p })) } : undefined,
      digests: (j.runs || []).map((r) => ({ prompt_id: r.prompt_id, digest: r.digest, tokens: r.tokens ? r.tokens.length : 0, finish: r.finish_reason, excerpt_40: r.excerpt_40 })),
      timings_noisy: j.timings_noisy,
      notes: (j.notes || []).slice(0, 6),
    });
  }
  for (const j of conv) {
    if (j.schema === "unreadable") continue;
    out.convert.push({ folder: j.folder, platform: j.platform, arch: j.arch, status: j.status, error: j.error ? cut(j.error, 300) : undefined, outputs: j.outputs || [], notes: j.notes || [] });
  }
  for (const n of ["batch_real"]) if (phases[n]) out.batch_checks.push({ phase: n, status: phases[n].exit_code === 0 ? "ok" : "FAILED", seconds: phases[n].seconds, what: "the ignored real test new_arch_real: batched prefill is bit-identical to token by token (logits and KV) on the real weights" });
  const dt = readTsv(path.join(dir, "data.tsv"));
  out.disk_notes = dt.filter((r) => /disk|model|format|bf16|convert/i.test(r[0]) && (r[1] === "skipped" || r[1] === "failed" || r[1] === "info" || r[1] === "verified")).map((r) => ({ name: r[0], status: r[1], message: cut(r[2], 200) }));
  out.summary = {
    runs: out.runs.length,
    same: out.runs.filter((r) => r.verdict === "same").length,
    diverges_late: out.runs.filter((r) => r.verdict === "diverges late").length,
    diverges_early: out.runs.filter((r) => r.verdict === "diverges early").length,
    no_golden: out.runs.filter((r) => r.verdict === "no golden").length,
    old_setting: out.runs.filter((r) => r.verdict === VERDICT_OLD || r.verdict === VERDICT_RUN_OLD).length,
    failed: out.runs.filter((r) => r.status && r.status !== "ok").length,
  };
  return out;
}
function readTsv(p) { try { return fs.readFileSync(p, "utf8").split(/\r?\n/).filter(Boolean).map((l) => l.split("\t")); } catch (_) { return []; } }
const NOT_COVERED_MODELS = [
  "Nothing of this ran on a real runner before the first run of validate-models: every golden comes from ONE Windows x86-64 machine (AVX2), recorded with a debug build of the working tree of 2026-12-04.",
  "The scalar (generic) path on x86: there is no switch to force it from outside the program. On ARM the formats without a NEON kernel (the IQ formats, Q2_K, Q3_K) DO run the generic path. BURITI_NO_REPACK=1 (input no_repack_variant) checks the non-repacked kernels, which is not the same thing.",
  "Token ids: the HTTP API returns the BYTES of each token; the golden and the report use a short hash of the bytes as identity.",
  "Models of 5 GB or more (a standard runner has 14 GB of disk): Phi-4, Qwen3-MoE (18.5 GB) and every 7B or larger entry except Mistral 7B (Linux, behind an input).",
  "GPU paths (the processor is forced to cpu), llama.cpp, vision and audio models, MLX folders, long prompts and sampling other than greedy.",
  "Speed: every timing is one run on a shared noisy virtual machine.",
];

function renderModelsMd(L, m) {
  if (!m || m.status === "not run") return;
  L.push("## Cross-platform reproducibility with real models (validate-models; timings are noisy, NOT a speed claim)");
  L.push("");
  L.push("A mismatch with the Windows goldens is a finding, not a failure (float summation order may differ between CPUs). Verdict: same = all prompts give the same 24 greedy tokens; diverges late = first different token in the second half; diverges early = in the first half.");
  if (m.status !== "measured") { L.push("- " + m.status); L.push(""); return; }
  const s = m.summary;
  L.push(`- runs ${s.runs}: same ${s.same}, diverges late ${s.diverges_late}, diverges early ${s.diverges_early}, no golden ${s.no_golden}${s.old_setting ? ", NOT COMPARED because the recording or the run has the old sampler setting " + s.old_setting : ""}, could not run ${s.failed}`);
  const gc = m.golden_coverage;
  if (gc && gc.status === "measured") {
    for (const gs of gc.sets) {
      const used = m.golden_set_used === gs.id ? " (the set these runs were compared with)" : "";
      L.push(`- golden set ${gs.name}${used}: ${gs.families_with_golden.length} of ${gs.families_with_golden.length + gs.families_without_golden.length} families have a golden; WITHOUT a golden: ${gs.families_without_golden.length ? gs.families_without_golden.join(", ") : "none"}`);
    }
  } else if (gc) L.push("- golden coverage: unknown (" + (gc.why || gc.status) + ")");
  for (const r of m.runs) {
    L.push("");
    L.push(`### ${r.kind || "?"} ${r.label}${r.variant && r.variant !== "default" ? " [" + r.variant + "]" : ""}: ${r.verdict}${r.status && r.status !== "ok" ? " (" + r.status + ")" : ""}`);
    if (r.error) L.push("- error: " + r.error);
    L.push(`- file ${r.file}, ${r.size} bytes, SHA-256 ${r.sha256}; ${r.platform}/${r.arch}`);
    for (const l of r.cpu_path || []) L.push("- engine log: " + l);
    const c = r.comparison;
    if (c && c.status === "not compared") L.push(`- ${c.verdict}: golden '${c.golden_sampler}'${c.golden_date ? " (" + c.golden_date + ")" : ""}, this run '${c.run_sampler}'; ${c.why}`);
    if (c && c.status === "compared") {
      if (c.matched_family) L.push(`- ${altWords(c)}; the main golden differs at position ${c.main_first_divergence}`);
      for (const x of c.refused_alternatives || []) L.push("- an alternate of this golden was REFUSED and never compared (" + x + ")");
      L.push(`- golden recorded on ${c.golden_platform || "an unknown platform"}${c.golden_date ? " (" + c.golden_date + ")" : ""}; this run: ${r.platform}/${r.arch}`);
      L.push(`- prompts same ${c.prompts_same} of ${c.prompts_total}; first divergence ${c.first_divergence === null ? "none" : "position " + c.first_divergence}; max |dlogprob| before it ${c.max_abs_dlogprob_before}; diverged at a near-tie ${c.diverged_at_a_near_tie}${c.diverged_tie_unknown_sampler_adjusted ? ", tie unknown (sampler-adjusted, gap on raw logits) " + c.diverged_tie_unknown_sampler_adjusted : ""}; drift prompts ${c.drift_prompts}`);
      for (const p of c.prompts) {
        if (p.error) { L.push(`  - ${p.prompt_id}: ${p.error}`); continue; }
        if (p.same) { L.push(`  - ${p.prompt_id}: same ${p.run_tokens} tokens, max |dlogprob| ${p.max_abs_dlogprob_before}`); continue; }
        L.push(`  - ${p.prompt_id}: diverges at position ${p.first_divergence} of ${p.golden_tokens}/${p.run_tokens}; top-1 ${p.top1_differs ? "differs" : "n/a"}; the run's token was rank ${p.run_token_rank_in_golden_top === null || p.run_token_rank_in_golden_top === undefined ? "outside the top 5" : p.run_token_rank_in_golden_top} in the golden (gap ${p.golden_gap_top1_to_run_token}); ${p.sampler_adjusted ? "tie: unknown (gap on raw logits; SAMPLER-ADJUSTED, gap " + p.tie_gap + ": an emitted token is not the raw top-1, so the raw gap cannot tell a tie from a real difference)" : p.near_tie ? "NEAR-TIE (gap " + p.tie_gap + ")" : "not a near-tie" + (p.tie_gap != null ? " (gap " + p.tie_gap + ")" : "")}; max |dlogprob| before ${p.max_abs_dlogprob_before}`);
        // short lines (at most KEYS_LINE_MAX characters), so that no cut of a CI notice takes a key away; `alt` takes one --keys per line
        if (p.run_keys) for (const l of keysLines(r.sha256, p.prompt_id, p.run_keys.split(","))) L.push("  - " + l);
      }
    }
    L.push("- token digests (compare these between jobs): " + (r.digests || []).map((d) => `${d.prompt_id} ${d.digest} (${d.tokens} tokens, ${d.finish || "?"}, ${JSON.stringify(d.excerpt_40 || "")})`).join("; "));
    if (r.timings_noisy) L.push("- timings (noisy): " + JSON.stringify(r.timings_noisy));
    for (const n of r.notes || []) L.push("- note: " + n);
  }
  for (const b of m.batch_checks) L.push(`- ${b.phase}: ${b.status}, ${b.seconds} s: ${b.what}`);
  for (const c of m.convert) {
    L.push("");
    L.push(`### converter and quantizer reproducibility (${c.folder}) on ${c.platform}/${c.arch}: ${c.status}`);
    if (c.error) L.push("- error: " + c.error);
    for (const o of c.outputs) L.push(`- ${o.type}: ${o.bytes} bytes, SHA-256 ${o.sha256}; recorded on Windows: ${o.windows_sha256 ? o.windows_sha256 + " (" + o.windows_bytes + " bytes) -> " + (o.equal ? "IDENTICAL" : "DIFFERENT") : "not recorded"}${o.seconds_noisy !== undefined ? "; " + o.seconds_noisy + " s (noisy)" : ""}`);
    for (const n of c.notes) L.push("- note: " + n);
  }
  if (m.disk_notes.length) {
    L.push("");
    L.push("Disk and downloads:");
    for (const d of m.disk_notes) L.push(`- ${d.name}: ${d.status}${d.message ? " (" + d.message + ")" : ""}`);
  }
  L.push("");
  L.push("Not covered:");
  for (const n of m.not_covered) L.push("- " + n);
  L.push("");
}
// The keys of a run as SHORT lines, `keys <first 12 of the file's SHA-256> <prompt> <part>/<parts>: k,k,...` (the same lines as
// `keys_lines` of src/helpme/golden.rs): the short report of a CI job keeps 160 characters of a line of the model sections.
const KEYS_LINE_MAX = 150, KEYS_PER_LINE = 12;
function keysLines(sha, promptId, keys) {
  const parts = Math.max(1, Math.ceil(keys.length / KEYS_PER_LINE));
  const out = [];
  for (let i = 0; i < keys.length; i += KEYS_PER_LINE) out.push(`keys ${String(sha || "").slice(0, 12)} ${promptId} ${i / KEYS_PER_LINE + 1}/${parts}: ${keys.slice(i, i + KEYS_PER_LINE).join(",")}`);
  return out;
}
const phaseWhat = (p) => (p.startsWith("model_run") ? "the own engine on this machine: 3 prompts x 24 greedy tokens through /v1/chat/completions, compared with the Windows golden (validate-models)" : p === "batch_real" ? "new_arch_real on the real file: batch prefill == token by token (validate-models)" : p === "convert_run" ? "converter and quantizer outputs hashed (validate-models)" : null);

// ---------------------------------------------------------------- checks of the tables, the goldens and the workflow
function checkAll(root = path.join(__dirname, "..")) {
  const problems = [];
  const cat = catalogEntries(fs.readFileSync(path.join(root, CATALOG.DATA), "utf8"));
  const hex64 = /^[0-9a-f]{64}$/;
  const known = new Map(); // sha256 -> label of a file the workflow can download
  for (const f of FAMILIES) {
    const e = cat.find((x) => x.id === f.id);
    if (!e) { problems.push(`family ${f.id}: not in src/catalog/data.json`); continue; }
    if (!hex64.test(e.sha256 || "")) problems.push(`family ${f.id}: no valid SHA-256 in src/catalog/data.json`);
    else known.set(e.sha256, f.id);
    if (!/^https:\/\/huggingface\.co\//.test(e.url || "")) problems.push(`family ${f.id}: the URL is not https://huggingface.co/`);
    if (!(e.size > 0)) problems.push(`family ${f.id}: no size`);
  }
  const fm = optJson(path.join(root, "tools", "fixtures", "models", "formats.json")) || [];
  if (!fm.length) problems.push("formats.json is missing or empty");
  for (const f of fm) {
    if (!hex64.test(f.sha256 || "")) problems.push(`format ${f.label}: bad SHA-256`);
    else known.set(f.sha256, "format " + f.label);
    if (!/^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/[0-9a-f]{40}\/[^/]+\.gguf$/.test(f.url || "")) problems.push(`format ${f.label}: the URL must be a pinned (40-hex revision) huggingface.co file`);
    if (!(f.size > 0)) problems.push(`format ${f.label}: no size`);
    if (!/^[A-Za-z0-9_]+$/.test(f.label || "")) problems.push(`format ${f.label}: unsafe label`);
  }
  for (const l of DEFAULT_FORMATS) if (!fm.some((f) => f.label === l)) problems.push(`default format ${l} is not in formats.json`);
  // the one place that says how the 3 prompts are asked: it must name the plain first choice and its exact request fields
  try { if (samplerOfPrompts(optJson(path.join(root, "tools", "fixtures", "models", "prompts.json"))).name !== SAMPLER_PLAIN) problems.push("prompts.json does not ask for the plain first choice (sampler: plain)"); } catch (e) { problems.push("prompts.json: " + e.message); }
  let goldens = 0;
  // both golden sets are checked the same way (the f64 set was not checked before 2026-12-09)
  const gfiles = [];
  for (const d of ["models", "models-ropef64"]) { const dir = path.join(root, "tools", "fixtures", d); for (const x of fs.existsSync(dir) ? fs.readdirSync(dir).filter((y) => y.startsWith("golden-")) : []) gfiles.push([dir, x]); }
  for (const [gdir, f] of gfiles) {
    const g = optJson(path.join(gdir, f));
    goldens++;
    if (!g || g.schema !== SCHEMA_GOLDEN) { problems.push(`${f}: not a golden file`); continue; }
    if (!known.has(g.model && g.model.sha256)) problems.push(`${f}: its SHA-256 is no file of the catalog or of formats.json (a golden for a file the workflow never downloads)`);
    const raw = fs.readFileSync(path.join(gdir, f), "utf8");
    if (/[A-Za-z]:\\|\/Users\/|\/home\//.test(raw)) problems.push(`${f}: a local path in a golden`);
    problems.push(...checkProvenance(f, g.recorded));
    for (const p of g.prompts || []) {
      if (!p.tokens || !p.tokens.length) problems.push(`${f}: prompt ${p.id} has no tokens`);
      if ((p.excerpt_40 || "").length > 40) problems.push(`${f}: excerpt longer than 40 characters`);
    }
    problems.push(...checkSampler(f, g));
    // every other accepted answer keeps the rules of altProblems (a note, the machines, the source, a gap below its threshold)
    if (g.alternatives != null && !Array.isArray(g.alternatives)) problems.push(`${f}: alternatives is not a list`);
    for (const a of Array.isArray(g.alternatives) ? g.alternatives : []) for (const why of altProblems(g, a)) problems.push(`${f}: alternate '${(a && a.family) || "(no family)"}': ${why}`);
  }
  const wf = path.join(root, ".github", "workflows", "validate-models.yml");
  if (fs.existsSync(wf)) problems.push(...checkWorkflow(fs.readFileSync(wf, "utf8")));
  else problems.push("validate-models.yml does not exist");
  return { problems, goldens, families: FAMILIES.length, formats: fm.length };
}
// Round a76: a file that SAYS it holds the plain first choice must show it (every token is the top of its own list), must say that a
// second run reproduced it (`reproduced`, written by `adopt`), and may not carry a setting this tool does not know. An old file (no
// `settings.sampler`) is valid and is simply never compared; its leftovers after a new recording live in `stale_alternatives`.
function checkSampler(f, g) {
  const p = [];
  const s = g.settings && g.settings.sampler;
  if (s != null && s !== SAMPLER_PLAIN) p.push(`${f}: settings.sampler is '${String(s).slice(0, 20)}'; the only setting a file may name is '${SAMPLER_PLAIN}' (an old recording names none)`);
  if (g.stale_alternatives != null && !Array.isArray(g.stale_alternatives)) p.push(`${f}: stale_alternatives is not a list`);
  if (s !== SAMPLER_PLAIN) return p;
  if (JSON.stringify(g.settings.sampler_request) !== JSON.stringify(PLAIN_REQUEST)) p.push(`${f}: marked plain, but settings.sampler_request is not ${JSON.stringify(PLAIN_REQUEST)}`);
  for (const pr of g.prompts || []) {
    const i = notFirstChoice(pr.tokens);
    if (i >= 0) p.push(`${f}: marked plain, but token ${i} of prompt ${pr.id} is not the first of its own list of choices`);
  }
  if (!(g.reproduced && g.reproduced.same_tokens === true)) p.push(`${f}: marked plain, but it does not say that a second run reproduced it (node tools/ci-models.js adopt)`);
  return p;
}
// D223 item 4: the provenance fields written by models-run.js --record. Old goldens do not have them and stay valid; when a field IS there it must be well formed.
function checkProvenance(f, rec) {
  const p = [];
  if (!rec) return p;
  if (rec.source != null && !/^[0-9a-f]{7,64}$/.test(rec.source)) p.push(`${f}: recorded.source is not a commit or tree hash`);
  if (rec.executable_sha256 != null && !/^[0-9a-f]{64}$/.test(rec.executable_sha256)) p.push(`${f}: recorded.executable_sha256 is not a SHA-256`);
  if (rec.model_sha256_argument != null && !/^[0-9a-f]{64}$/.test(rec.model_sha256_argument)) p.push(`${f}: recorded.model_sha256_argument is not a SHA-256`);
  if (rec.buriti_env != null && (typeof rec.buriti_env !== "object" || Object.keys(rec.buriti_env).some((k) => !/^BURITI_[A-Z0-9_]+$/.test(k)))) p.push(`${f}: recorded.buriti_env must map BURITI_* names to values`);
  if (rec.host != null && (typeof rec.host !== "object" || !rec.host.node || !rec.host.os || !rec.host.arch)) p.push(`${f}: recorded.host needs node, os and arch`);
  return p;
}
// The CI rules of CLAUDE.md applied to this workflow: manual only, read-only token, no secrets, official pinned actions, timeouts,
// no third-party binary, no model cache, no unverified download.
function checkWorkflow(yml) {
  const p = [];
  if (!/^on:\s*\n\s+workflow_dispatch:/m.test(yml)) p.push("workflow: must be workflow_dispatch only");
  if (/^\s+(push|pull_request|schedule|workflow_run):/m.test(yml)) p.push("workflow: another trigger found");
  if (!/^permissions:\s*\n\s+contents:\s*read\s*$/m.test(yml)) p.push("workflow: permissions must be contents: read");
  if (/secrets\./.test(yml)) p.push("workflow: secrets are not allowed");
  if (!/github\.event\.repository\.private == false/.test(yml)) p.push("workflow: no public-repository condition");
  for (const m of yml.matchAll(/^\s*-?\s*uses:\s*(\S+)/gm)) {
    if (!/^actions\/(checkout|cache)@[0-9a-f]{40}$/.test(m[1])) p.push(`workflow: action ${m[1]} is not an official action pinned by hash`);
    if (/actions\/cache/.test(m[1])) {
      const at = yml.indexOf(m[0]);
      const block = yml.slice(at, at + 600);
      if (!/~\/\.cargo\/registry\/cache/.test(block) || /models|\.gguf|real-data|REAL_DATA/.test(block.split("\n").slice(0, 9).join("\n"))) p.push("workflow: actions/cache may hold only the cargo registry");
    }
  }
  if (/llama-server|llama-bench|llama-cli|llama\.cpp\/releases|api\.github\.com\/repos\/ggml/i.test(yml.replace(/#.*$/gm, "").replace(/"[^"\n]*llama\.cpp[^"\n]*"/g, ""))) p.push("workflow: llama.cpp must not appear in a command");
  const jobsAt = yml.indexOf("\njobs:");
  const jobs = yml.slice(jobsAt).split(/\n  (?=[a-z][a-z0-9_-]*:\s*\n)/).slice(1);
  if (jobs.length === 0) p.push("workflow: no jobs found");
  for (const j of jobs) {
    const name = /^([a-z0-9_-]+):/.exec(j);
    if (!/timeout-minutes:\s*\d+/.test(j)) p.push(`workflow: job ${name ? name[1] : "?"} has no timeout`);
  }
  for (const m of yml.matchAll(/curl\s/g)) {
    const line = yml.slice(yml.lastIndexOf("\n", m.index) + 1, yml.indexOf("\n", m.index));
    if (!/--proto '=https'/.test(yml.slice(m.index, m.index + 300)) && !/^\s*#/.test(line)) p.push("workflow: a curl without --proto =https");
  }
  return p;
}

// ---------------------------------------------------------------- command line
function cli(argv) {
  const cmd = argv[0];
  if (cmd === "matrix") {
    try {
      const m = planMatrix({ models: process.env.MODELS, oses: process.env.OSES, mistral: process.env.MISTRAL, formats: process.env.FORMATS });
      const lines = [`families=${JSON.stringify(m.families)}`, `formats=${JSON.stringify(m.formats)}`, `formats_list=${m.formats_list}`, `has_families=${m.has_families}`, `has_formats=${m.has_formats}`];
      process.stdout.write(lines.join("\n") + "\n");
      for (const n of m.notes) console.error("note: " + n);
      return 0;
    } catch (e) { console.error("refused: " + e.message); return e.refuse ? 2 : 1; }
  }
  if (cmd === "entry" || cmd === "format") {
    const key = argv[1];
    if (!key || !SAFE.test(key)) { console.error("bad name"); return 2; }
    let e;
    if (cmd === "entry") e = loadCatalog().find((x) => x.id === key);
    else e = loadFormats().find((x) => x.label === key);
    if (!e) { console.error(`SKIPPED: ${key} is not in ${cmd === "entry" ? "src/catalog/data.json" : "tools/fixtures/models/formats.json"}`); return 3; }
    if (!/^[0-9a-f]{64}$/.test(e.sha256 || "") || !/^https:\/\/huggingface\.co\//.test(e.url || "") || !(e.size > 0)) { console.error(`SKIPPED: ${key} has no valid SHA-256, URL or size: nothing is invented, so it is not downloaded`); return 3; }
    if (!/^[A-Za-z0-9_.\-]+$/.test(e.file)) { console.error("SKIPPED: unsafe file name"); return 3; }
    process.stdout.write([e.url, e.sha256, e.file, e.size].join("\t") + "\n");
    return 0;
  }
  if (cmd === "check") {
    const r = checkAll();
    console.log(`${r.families} families, ${r.formats} formats, ${r.goldens} goldens checked`);
    const gc = goldenCoverage();
    if (gc.status === "measured") for (const gs of gc.sets) console.log(`golden set ${gs.id} (${gs.dir}): families WITHOUT a golden: ${gs.families_without_golden.length ? gs.families_without_golden.join(", ") : "none"}`);
    for (const p of r.problems) console.log("PROBLEM " + p);
    return r.problems.length ? 1 : 0;
  }
  if (cmd === "sampler") { const r = samplerCommand(argv.slice(1)); for (const l of r.lines) console.log(l); return r.code; }
  if (cmd === "adopt") {
    try { const r = adoptCommand(argv.slice(1)); for (const l of r.lines) console.log(l); return r.code; } catch (e) { console.error("refused: " + e.message); return 1; }
  }
  if (cmd === "regold-list") {
    const rest = argv.slice(1);
    const at = rest.indexOf("--golden-dir");
    const gdir = at >= 0 ? rest.splice(at, 2)[1] : undefined;
    for (const r of regoldList(rest, gdir || FIXTURES)) process.stdout.write([r.golden, r.label, r.id || "-", r.sampler, r.state, r.bytes, r.path || "-"].join("\t") + "\n");
    return 0;
  }
  if (cmd === "alt") {
    try { const r = altCommand(argv.slice(1)); for (const l of r.lines) console.log(l); return r.code; } catch (e) { console.error("refused: " + e.message); return 1; }
  }
  if (cmd === "--self-test") return selfTest();
  console.error("usage: node tools/ci-models.js matrix | entry <id> | format <label> | check | sampler | adopt <new.json> <second.json> [--write] | regold-list <dir>... | alt <golden.json> ... | --self-test");
  return 2;
}

// `node tools/ci-models.js alt <golden.json> --family <class> --machines <text> --source <run id or day> --note <why> --threshold <n>
//        --prompt <id> --keys <k1,k2,...> [--keys <the next part>] [--prompt <id> --keys ...] [--write]`
// A report prints the keys of a prompt on short lines ("keys <file> <prompt> 1/2: ..."): give one --keys per line, in order.
// In a file recorded with the plain first choice the alternate is marked `"sampler": "plain"` (the keys must come from a run that asked
// the same way: any report of the tools of round a76 or later). In an OLD recording the command still works and WARNS: the file is not
// compared with any run until it is recorded again, and `adopt` will then move the alternate to stale_alternatives.
// Adds another accepted answer to a golden file from the KEYS a report printed for a run that differs ("keys of this run"). Nothing is
// invented here: the gap at the token where the keys leave the main answer is read from the main answer's own list of choices, and the
// alternate is refused unless it passes altProblems. Without --write it only says what it would do. The file keeps its layout (the text
// before the alternate is not touched) and is parsed again before it is written.
function altEntryText(alt) {
  const q = JSON.stringify;
  const ps = alt.prompts.map((p) => ` {"id": ${q(p.id)}, "tokens": ${q(p.tokens)}}`);
  return ` {"family": ${q(alt.family)},\n  "machines": ${q(alt.machines)},\n  "source": ${q(alt.source)},\n  "threshold": ${q(alt.threshold)},\n  "note": ${q(alt.note)},\n${alt.sampler != null ? `  "sampler": ${q(alt.sampler)},\n` : ""}  "prompts": [\n${ps.join(",\n")}\n ]}`;
}
function altInsert(raw, alt) {
  const crlf = /\r\n/.test(raw);
  const text = raw.replace(/\r\n/g, "\n").replace(/\s+$/, "");
  const END = "\n ]\n}";
  if (!text.endsWith(END)) throw new Error("the file does not end the way tools/models-run.js writes a golden");
  const before = JSON.parse(text);
  if (before.schema !== SCHEMA_GOLDEN) throw new Error("not a golden file");
  const had = Array.isArray(before.alternatives) ? before.alternatives : [];
  if (before.alternatives != null && !had.length) throw new Error("the file has an empty or malformed list of alternatives: fix it by hand first");
  if (had.some((a) => a && String(a.family).trim().toLowerCase() === alt.family.trim().toLowerCase())) throw new Error(`the file already has an accepted answer for '${alt.family}'`);
  const why = altProblems(before, alt);
  if (why.length) throw new Error("this alternate would be refused: " + why.join("; "));
  const body = text.slice(0, -END.length);
  const out = (had.length ? body + ",\n" + altEntryText(alt) : body + "\n ],\n \"alternatives\": [\n" + altEntryText(alt)) + END + "\n";
  const after = JSON.parse(out);
  const strip = (j) => JSON.stringify({ ...j, alternatives: undefined });
  if (strip(after) !== strip(before) || JSON.stringify(after.alternatives.slice(0, -1)) !== JSON.stringify(had) || JSON.stringify(after.alternatives[had.length]) !== JSON.stringify(alt)) throw new Error("the edit would change something else in the file: nothing written");
  return crlf ? out.replace(/\n/g, "\r\n") : out;
}
function altCommand(argv) {
  const file = argv[0];
  if (!file || file.startsWith("--")) throw new Error("usage: alt <golden.json> --family .. --machines .. --source .. --note .. --threshold <n> --prompt <id> --keys <k1,k2,...> [--write]");
  let alt = { family: "", machines: "", source: "", threshold: NaN, note: "", prompts: [] };
  let write = false;
  for (let i = 1; i < argv.length; i++) {
    const a = argv[i], v = argv[i + 1];
    if (a === "--write") { write = true; continue; }
    if (v === undefined) throw new Error(a + " needs a value");
    i++;
    if (a === "--family" || a === "--machines" || a === "--source" || a === "--note") alt[a.slice(2)] = v.trim();
    else if (a === "--threshold") alt.threshold = Number(v);
    else if (a === "--prompt") alt.prompts.push({ id: v, tokens: [] });
    else if (a === "--keys") {
      if (!alt.prompts.length || argv[i - 2] === undefined || (argv[i - 3] !== "--prompt" && argv[i - 3] !== "--keys")) throw new Error("--keys comes right after its --prompt (or after the --keys of the part before it)");
      const keys = v.split(",").map((s) => s.trim()).filter(Boolean);
      if (!keys.length || keys.some((k) => !/^[0-9a-f]{8}$/.test(k))) throw new Error("--keys is a list of 8 hex digit token keys, as the report prints them");
      alt.prompts[alt.prompts.length - 1].tokens.push(...keys);
    } else throw new Error("unknown option " + a);
  }
  const raw = fs.readFileSync(file, "utf8");
  const g = JSON.parse(raw);
  const lines = [];
  const plain = samplerOfGolden(g) === SAMPLER_PLAIN;
  // the mark goes before the prompts, where altEntryText writes it
  if (plain) { const { prompts, ...head } = alt; alt = { ...head, sampler: SAMPLER_PLAIN, prompts }; }
  else lines.push("WARNING: this file is an OLD recording (chat default, repeat penalty 1.05): no run is compared with it until it is recorded again with the plain first choice, and this alternate will then be moved to stale_alternatives");
  const out = altInsert(raw, alt);
  for (const p of alt.prompts) {
    const m = g.prompts.find((x) => x.id === p.id);
    const c = compareTokens({ tokens: normTokens(m.tokens) }, { tokens: normTokens(p.tokens) });
    lines.push(`prompt '${p.id}': leaves the main answer at token ${c.first_divergence} of ${c.golden_tokens}/${c.run_tokens}; gap ${c.tie_gap} (read from the main answer's own choices), below the threshold ${alt.threshold}`);
  }
  if (write) { fs.writeFileSync(file, out); lines.push("written: " + path.basename(file) + " now has an accepted answer for '" + alt.family + "'"); }
  else lines.push("not written (add --write): the alternate passes the rules");
  return { code: 0, lines };
}

// ---------------------------------------------------------------- the sampler setting of the files, and a new recording taking the place of an old one
const goldenFiles = (dir) => { try { return fs.readdirSync(dir).filter((x) => x.startsWith("golden-") && x.endsWith(".json")).sort(); } catch (_) { return []; } };
// One golden as the sampler sees it. `holds_first_choices`: every token of every prompt is the top of its own list. `full`: no prompt
// stopped before n_tokens. An OLD file with both is PROVABLY the plain answer of the machine that recorded it (the same tokens give the same
// raw logits, and the plain pick is their top, step by step; the end of an answer that stopped early cannot be proved, the stop token is
// not in the file): the new recording must then give the very same keys, which `adopt` reports.
function samplerFacts(g) {
  const n = (g.settings && g.settings.n_tokens) || 24;
  const ps = g.prompts || [];
  const firsts = ps.map((p) => notFirstChoice(p.tokens));
  return {
    sampler: samplerOfGolden(g),
    holds_first_choices: firsts.every((i) => i < 0),
    not_first: ps.map((p, i) => (firsts[i] >= 0 ? `${p.id} token ${firsts[i]}` : null)).filter(Boolean),
    full: ps.every((p) => (p.tokens || []).length >= n),
    alternatives: Array.isArray(g.alternatives) ? g.alternatives.length : 0,
    stale_alternatives: Array.isArray(g.stale_alternatives) ? g.stale_alternatives.length : 0,
    reproduced: !!(g.reproduced && g.reproduced.same_tokens === true),
  };
}
// `sampler [--golden-dir <dir>]`: one line per file and the counts. Exit 0 always: old files are a state, not a failure.
function samplerCommand(argv) {
  const at = argv.indexOf("--golden-dir");
  const dir = at >= 0 && argv[at + 1] ? argv[at + 1] : FIXTURES;
  const lines = [];
  const n = { plain: 0, old: 0, old_proved: 0 };
  for (const f of goldenFiles(dir)) {
    const g = optJson(path.join(dir, f));
    if (!g || g.schema !== SCHEMA_GOLDEN) { lines.push(`${f}: not a golden file`); continue; }
    const s = samplerFacts(g);
    const gb = ((g.model && g.model.size) || 0) / 2 ** 30;
    if (s.sampler === SAMPLER_PLAIN) { n.plain++; lines.push(`${f}: plain${s.reproduced ? ", reproduced by a second run" : ", NOT reproduced"}${s.holds_first_choices ? "" : "; BROKEN: " + s.not_first.join(", ") + " is not a first choice"}; alternates ${s.alternatives}, stale ${s.stale_alternatives}`); continue; }
    n.old++;
    const proved = s.holds_first_choices && s.full;
    if (proved) n.old_proved++;
    lines.push(`${f}: OLD setting, ${gb.toFixed(2)} GB; ${proved ? "every token is already its own first choice and no prompt stopped early: the plain answer of the recording machine is PROVABLY these same keys" : s.holds_first_choices ? "every token is its own first choice, but a prompt stopped before the limit (the end cannot be proved)" : "the penalty changed the pick at: " + s.not_first.join(", ")}; alternates ${s.alternatives}`);
  }
  lines.push(`${n.plain + n.old} files: ${n.plain} recorded with the plain first choice, ${n.old} with the old setting (never compared until recorded again), ${n.old_proved} of those provably unchanged by the new setting`);
  return { code: 0, lines };
}
// `adopt <new.json> <second.json> [--write] [--golden-dir <dir>]`: the rule of 2026-12-31, "a new recording replaces the old one only after
// a second run reproduces it". <new.json> and <second.json> are two recordings of the SAME file made by two separate runs of
// `models-run.js run --record` into two scratch folders (never into the fixtures). Refused unless: both are golden files of the same
// model file (SHA-256, size), both were recorded with the plain first choice and hold only first choices, and every prompt has the same keys
// token for token. Then the first one is written over the file of the same SHA-256 in the golden folder (or added, when there is none),
// with `reproduced` (the facts of the second run) and, when the old file had other accepted answers, with those moved VERBATIM to
// `stale_alternatives`: they were tokens under the old setting, no run is compared with them, and they stay as the list of machine
// classes to look at again (`alt` adds the new ones from the keys of a run made with the current tools). Without --write it only says.
function adoptCommand(argv) {
  const files = [];
  let write = false, dir = FIXTURES;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--write") write = true;
    else if (argv[i] === "--golden-dir") { dir = argv[++i]; if (!dir) throw new Error("--golden-dir needs a value"); }
    else if (argv[i].startsWith("--")) throw new Error("unknown option " + argv[i]);
    else files.push(argv[i]);
  }
  if (files.length !== 2) throw new Error("usage: adopt <new.json> <second.json> [--write] [--golden-dir <dir>]");
  if (path.resolve(files[0]) === path.resolve(files[1])) throw new Error("the two recordings are the same file: the second must come from a second run");
  const r = adoptText(fs.readFileSync(files[0], "utf8"), fs.readFileSync(files[1], "utf8"), dir);
  if (write) { fs.writeFileSync(path.join(dir, r.name), r.text); r.lines.push("written: " + r.name); }
  else r.lines.push("not written (add --write): the new recording may take the place of the old one");
  return { code: 0, lines: r.lines };
}
function adoptText(rawA, rawB, dir) {
  const a = JSON.parse(rawA), b = JSON.parse(rawB);
  const lines = [];
  for (const [n, g] of [["first", a], ["second", b]]) {
    if (!g || g.schema !== SCHEMA_GOLDEN || !g.model || !/^[0-9a-f]{64}$/.test(g.model.sha256 || "")) throw new Error(`the ${n} file is not a golden file`);
    if (samplerOfGolden(g) !== SAMPLER_PLAIN) throw new Error(`the ${n} recording was not made with the plain first choice (settings.sampler)`);
    if (g.alternatives != null || g.stale_alternatives != null || g.reproduced != null) throw new Error(`the ${n} file is not a fresh recording (it already has alternatives or was adopted)`);
    for (const p of g.prompts || []) { const i = notFirstChoice(p.tokens); if (i >= 0) throw new Error(`the ${n} recording says plain, but token ${i} of prompt ${p.id} is not the first of its own list of choices`); }
    if (!(g.prompts || []).length) throw new Error(`the ${n} recording has no prompt`);
  }
  if (a.model.sha256 !== b.model.sha256 || a.model.size !== b.model.size) throw new Error("the two recordings are not of the same model file");
  if (a.prompts.length !== b.prompts.length) throw new Error("the two recordings do not have the same prompts");
  let maxd = 0;
  for (const pa of a.prompts) {
    const pb = b.prompts.find((x) => x.id === pa.id);
    if (!pb) throw new Error(`the second recording has no prompt ${pa.id}`);
    const c = compareTokens({ tokens: normTokens(pa.tokens) }, { tokens: normTokens(pb.tokens) });
    if (!c.same) throw new Error(`NOT REPRODUCED: prompt ${pa.id} differs between the two runs at token ${c.first_divergence} (${c.golden_tokens} and ${c.run_tokens} tokens); nothing replaces the old recording`);
    if (pa.prompt_tokens !== pb.prompt_tokens) throw new Error(`NOT REPRODUCED: prompt ${pa.id} has ${pa.prompt_tokens} prompt tokens in one run and ${pb.prompt_tokens} in the other`);
    maxd = Math.max(maxd, c.max_abs_dlogprob_before);
  }
  lines.push(`reproduced: ${a.prompts.length} prompts, the same keys token for token in the two runs (largest log-probability difference ${r4(maxd)})`);
  const ra = a.recorded || {}, rb = b.recorded || {};
  if (ra.executable_sha256 && rb.executable_sha256 && ra.executable_sha256 !== rb.executable_sha256) lines.push("WARNING: the two runs used two different executables");
  const name = `golden-${String(a.model.label).replace(/[^A-Za-z0-9_.\-]+/g, "-").slice(0, 60)}-${a.model.sha256.slice(0, 12)}.json`;
  // the file this one replaces: by SHA-256, whatever its name
  let old = null, oldName = null;
  for (const f of goldenFiles(dir)) { const j = optJson(path.join(dir, f)); if (j && j.schema === SCHEMA_GOLDEN && j.model && j.model.sha256 === a.model.sha256) { old = j; oldName = f; break; } }
  let stale = [];
  if (old) {
    if (oldName !== name) throw new Error(`the golden folder has this model file as ${oldName} and the new recording is named ${name}: record with the same --label (${old.model.label})`);
    const os = samplerOfGolden(old);
    lines.push(`replaces ${oldName}, recorded on ${(old.recorded && old.recorded.date) || "?"} with the ${os === SAMPLER_PLAIN ? "plain first choice" : "old setting"}`);
    for (const pa of a.prompts) {
      const po = (old.prompts || []).find((x) => x.id === pa.id);
      if (!po) { lines.push(`  ${pa.id}: the old file has no such prompt`); continue; }
      const c = compareTokens({ tokens: normTokens(po.tokens) }, { tokens: normTokens(pa.tokens) });
      const was = notFirstChoice(po.tokens);
      lines.push(`  ${pa.id}: ${c.same ? "the same keys as the old recording" : `differs from the old recording at token ${c.first_divergence} (${c.golden_tokens} and ${c.run_tokens} tokens)${was >= 0 && was <= c.first_divergence ? "; the old answer left its own first choice at token " + was : was < 0 ? "; UNEXPECTED: the old answer held only first choices, so the new setting alone does not explain it (another program, or the end of an answer that stopped early)" : ""}`}`);
    }
    stale = [...(Array.isArray(old.stale_alternatives) ? old.stale_alternatives : []), ...(Array.isArray(old.alternatives) ? old.alternatives : [])];
    // an old alternate that the new main answer now EQUALS is worth a word: that class of machines agrees with the plain answer
    for (const s of Array.isArray(old.alternatives) ? old.alternatives : []) {
      if (!s || !Array.isArray(s.prompts)) continue;
      const eq = a.prompts.every((pa) => { const sp = s.prompts.find((x) => x && x.id === pa.id) || (old.prompts || []).find((x) => x.id === pa.id); return sp && compareTokens({ tokens: normTokens(sp.tokens) }, { tokens: normTokens(pa.tokens) }).same; });
      lines.push(`  old alternate '${s.family}': ${eq ? "the new main answer EQUALS it" : "the new main answer differs from it"}; moved to stale_alternatives (never compared)`);
    }
  } else lines.push("no file of this SHA-256 in the golden folder: the recording is added (add its line to src/helpme/golden_table.rs)");
  // the text: the first recording byte for byte, with the two new fields before the prompts
  const text = rawA.replace(/\r\n/g, "\n");
  const MARK = '\n "prompts": [\n';
  if (text.split(MARK).length !== 2) throw new Error("the first file is not laid out the way tools/models-run.js writes a golden");
  const reproduced = { same_tokens: true, prompts: a.prompts.length, max_abs_dlogprob: r4(maxd), second_run: { date: rb.date || null, executable_sha256: rb.executable_sha256 || null, source: rb.source || null } };
  const extra = ` "reproduced": ${JSON.stringify(reproduced)},\n` + (stale.length ? ` "stale_alternatives": [\n${stale.map((s) => "  " + JSON.stringify(s)).join(",\n")}\n ],\n` : "");
  const out = text.replace(MARK, () => "\n" + extra + MARK.slice(1));
  const after = JSON.parse(out);
  const strip = (j) => JSON.stringify({ ...j, reproduced: undefined, stale_alternatives: undefined });
  if (strip(after) !== strip(a) || JSON.stringify(after.stale_alternatives || []) !== JSON.stringify(stale) || after.alternatives != null) throw new Error("the edit would change something else in the file: nothing written");
  const bad = checkSampler(name, after);
  if (bad.length) throw new Error(bad[0]);
  return { name, text: out, lines, stale: stale.length };
}
// `regold-list <dir> [<dir> ...]`: every golden file of the fixtures with the place of its model file on this disk. A model file is
// looked for by its NAME and its exact SIZE under the folders given (4 levels deep, .gguf only; when no file has the name, the one file
// of exactly that size is taken); nothing is hashed here (the recorder hashes
// the file, and `adopt` refuses a recording of another SHA-256). state: "present", "missing". One row per file, sorted by size.
function regoldList(dirs, goldenDir = FIXTURES) {
  const seen = new Map(); // lower-case name -> [{ path, size }]
  const walk = (d, depth) => {
    let es = [];
    try { es = fs.readdirSync(d, { withFileTypes: true }); } catch (_) { return; }
    for (const e of es) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) { if (depth < 4) walk(p, depth + 1); }
      else if (/\.gguf$/i.test(e.name)) { try { const k = e.name.toLowerCase(); if (!seen.has(k)) seen.set(k, []); seen.get(k).push({ path: p, size: fs.statSync(p).size }); } catch (_) {} }
    }
  };
  for (const d of dirs) walk(d, 0);
  const rows = [];
  for (const f of goldenFiles(goldenDir)) {
    const g = optJson(path.join(goldenDir, f));
    if (!g || g.schema !== SCHEMA_GOLDEN || !g.model) continue;
    // by name and size; else the ONE file of exactly this size under another name (a golden recorded from a renamed download)
    const bySize = [...seen.values()].flat().filter((x) => x.size === g.model.size);
    const hit = (seen.get(String(g.model.file).toLowerCase()) || []).find((x) => x.size === g.model.size) || (new Set(bySize.map((x) => path.basename(x.path).toLowerCase())).size === 1 ? bySize[0] : undefined);
    rows.push({ golden: f, label: g.model.label, id: g.model.catalog_id || null, sampler: samplerOfGolden(g), state: hit ? "present" : "missing", bytes: g.model.size, path: hit ? hit.path : null, sha256: g.model.sha256 });
  }
  return rows.sort((x, y) => x.bytes - y.bytes);
}

function selfTest() {
  const assert = require("assert");
  const tok = (k, lp, top) => ({ k, lp, top: top || [[k, lp]] });
  const mk = (ks) => ({ tokens: ks.map((k, i) => tok(k, -0.1 - i / 100, [[k, -0.1 - i / 100], ["zz" + i, -3]])) });
  const g = mk(["a", "b", "c", "d"]);
  assert.strictEqual(compareTokens(g, mk(["a", "b", "c", "d"])).same, true);
  const d2 = compareTokens(g, mk(["a", "b", "x", "d"]));
  assert.strictEqual(d2.first_divergence, 2);
  assert.strictEqual(compareTokens(g, mk(["a", "b"])).first_divergence, 2, "an earlier stop is a divergence");
  const keys = Array.from({ length: 24 }, (_, i) => "t" + i);
  const gold = { prompts: [{ id: "p", tokens: mk(keys).tokens }] };
  const run = (ks) => ({ runs: [{ prompt_id: "p", ok: true, tokens: mk(ks).tokens }] });
  assert.strictEqual(compareRun(gold, run(keys)).verdict, "same");
  assert.strictEqual(compareRun(gold, run(keys.map((k, i) => (i === 20 ? "X" : k)))).verdict, "diverges late");
  assert.strictEqual(compareRun(gold, run(keys.map((k, i) => (i === 3 ? "X" : k)))).verdict, "diverges early");
  assert.strictEqual(compareRun(null, run(keys)).verdict, "no golden");
  { // alternatives: a run equal to the second family is "same" and says so; a run equal to neither stays a finding
    const alt = keys.map((k, i) => (i === 20 ? "X" : k));
    const near = { prompts: [{ id: "p", tokens: gold.prompts[0].tokens.map((x, i) => (i === 20 ? { ...x, top: [[x.k, x.lp], ["X", x.lp - 0.01]] } : x)) }] };
    assert.ok(altProblems(gold, { family: "fam2", note: "n", machines: "m", source: "s", threshold: 0.05, prompts: [{ id: "p", tokens: alt }] }).length, "the gap at token 20 cannot be read: refused");
    const g2 = { ...near, alternatives: [{ family: "fam2", note: "n", machines: "m", source: "s", threshold: 0.05, prompts: [{ id: "p", tokens: alt }] }] };
    const r2 = compareRun(g2, run(alt));
    assert.strictEqual(r2.verdict, "same");
    assert.strictEqual(r2.matched_family, "fam2");
    assert.strictEqual(compareRun(g2, run(keys.map((k, i) => (i === 21 ? "Y" : k)))).verdict, "diverges late");
    assert.strictEqual(compareRun(g2, run(keys)).matched_family, undefined);
  }
  const bad = planMatrix({});
  assert.ok(bad.has_families && bad.has_formats);
  assert.throws(() => planMatrix({ models: "qwen3-0.6b; rm -rf /" }), /unknown model/);
  console.log("ci-models self-test: ok");
  return 0;
}

if (require.main === module) process.exitCode = cli(process.argv.slice(2));
module.exports = {
  FAMILIES, DEFAULT_FORMATS, OSES, SCHEMA_GOLDEN, SCHEMA_RUN, SCHEMA_CONVERT, FIXTURES, NEAR_TIE, DRIFT,
  SAMPLER_PLAIN, SAMPLER_OLD, PLAIN_REQUEST, VERDICT_OLD, VERDICT_RUN_OLD, KEYS_LINE_MAX, samplerOfGolden, samplerOfRun, samplerOfPrompts, notFirstChoice, samplerMismatch, keysLines, checkSampler, samplerFacts, samplerCommand, adoptCommand, adoptText, regoldList,
  planMatrix, keyOf, tokensOfChoice, digestOf, compareTokens, compareRun, altProblems, altWords, altInsert, altCommand, normTokens, ALT_THRESHOLD_MAX, findGolden, catalogEntries, loadCatalog, loadFormats, loadPrompts,
  goldenCoverage, GOLDEN_SETS, buildModelsSection, renderModelsMd, phaseWhat, checkAll, checkProvenance, checkWorkflow, NOT_COVERED_MODELS,
};
