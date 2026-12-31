// Cross-platform reproducibility of the own engine with real models (D161): the data and the logic behind the manual workflow
// .github/workflows/validate-models.yml. No packages, no network; it only reads files and prints.
//
//   node tools/ci-models.js matrix           build the job matrices from the workflow inputs (env MODELS, OSES, MISTRAL, FORMATS); prints
//                                            `key=value` lines for $GITHUB_OUTPUT. Unknown names are refused (exit 2).
//   node tools/ci-models.js entry <id>       url, SHA-256, file and size of a family model, from src/catalog/data.json (tab separated);
//                                            exit 3 with a message when the entry or its hash is missing: the workflow then SKIPS.
//   node tools/ci-models.js format <label>   the same for one quantization format of tools/fixtures/models/formats.json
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
  { id: "phi-4-mini", family: "Phi-4-mini", def: true },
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
    maxd = Math.max(maxd, Math.abs(gt[i].lp - rt[i].lp));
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
// A golden may carry `alternatives`: complete runs of the same file on another numerical family (the float summation order of the
// non-AVX2 paths: Linux ARM64, macOS, x86 with BURITI_FORCE_GENERIC=1). A run that differs from the main golden but equals an alternative
// token for token on every prompt is "same" and says which family it matched; anything else stays a finding. 2026-12-25.
function compareRun(golden, run, nTokens = 24) {
  const main = compareRunOne(golden, run, nTokens);
  if (!golden || main.verdict === "same" || main.verdict === "could not compare" || !Array.isArray(golden.alternatives)) return main;
  for (const alt of golden.alternatives) {
    const r = compareRunOne({ prompts: alt.prompts || [], recorded: golden.recorded }, run, nTokens);
    if (r.verdict === "same") return { ...r, matched_family: alt.family || "alternative", family_note: alt.note || "", main_verdict: main.verdict, main_first_divergence: main.first_divergence };
  }
  return main;
}

function compareRunOne(golden, run, nTokens = 24) {
  if (!golden) return { status: "no golden", verdict: "no golden", prompts: [] };
  const prompts = [];
  for (const rp of run.runs) {
    const gp = (golden.prompts || []).find((x) => x.id === rp.prompt_id);
    if (!gp) { prompts.push({ prompt_id: rp.prompt_id, error: "the golden has no such prompt" }); continue; }
    if (!rp.ok) { prompts.push({ prompt_id: rp.prompt_id, error: "the run failed: " + String(rp.error || "").slice(0, 120) }); continue; }
    prompts.push({ prompt_id: rp.prompt_id, ...compareTokens(gp, rp) });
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
      for (const p of [...(j.prompts || []), ...((j.alternatives || []).flatMap((a) => a.prompts || []))]) p.tokens = (p.tokens || []).map((t) => (Array.isArray(t) ? { k: t[0], lp: t[1], top: t[2] || [] } : t));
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
  L.push(`- runs ${s.runs}: same ${s.same}, diverges late ${s.diverges_late}, diverges early ${s.diverges_early}, no golden ${s.no_golden}, could not run ${s.failed}`);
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
    if (c && c.status === "compared") {
      if (c.matched_family) L.push(`- matched the alternative golden "${c.matched_family}" (the main golden differs at position ${c.main_first_divergence}): ${c.family_note}`);
      L.push(`- golden recorded on ${c.golden_platform || "an unknown platform"}${c.golden_date ? " (" + c.golden_date + ")" : ""}; this run: ${r.platform}/${r.arch}`);
      L.push(`- prompts same ${c.prompts_same} of ${c.prompts_total}; first divergence ${c.first_divergence === null ? "none" : "position " + c.first_divergence}; max |dlogprob| before it ${c.max_abs_dlogprob_before}; diverged at a near-tie ${c.diverged_at_a_near_tie}${c.diverged_tie_unknown_sampler_adjusted ? ", tie unknown (sampler-adjusted, gap on raw logits) " + c.diverged_tie_unknown_sampler_adjusted : ""}; drift prompts ${c.drift_prompts}`);
      for (const p of c.prompts) {
        if (p.error) { L.push(`  - ${p.prompt_id}: ${p.error}`); continue; }
        if (p.same) { L.push(`  - ${p.prompt_id}: same ${p.run_tokens} tokens, max |dlogprob| ${p.max_abs_dlogprob_before}`); continue; }
        L.push(`  - ${p.prompt_id}: diverges at position ${p.first_divergence} of ${p.golden_tokens}/${p.run_tokens}; top-1 ${p.top1_differs ? "differs" : "n/a"}; the run's token was rank ${p.run_token_rank_in_golden_top === null || p.run_token_rank_in_golden_top === undefined ? "outside the top 5" : p.run_token_rank_in_golden_top} in the golden (gap ${p.golden_gap_top1_to_run_token}); ${p.sampler_adjusted ? "tie: unknown (gap on raw logits; SAMPLER-ADJUSTED, gap " + p.tie_gap + ": an emitted token is not the raw top-1, so the raw gap cannot tell a tie from a real difference)" : p.near_tie ? "NEAR-TIE (gap " + p.tie_gap + ")" : "not a near-tie" + (p.tie_gap != null ? " (gap " + p.tie_gap + ")" : "")}; max |dlogprob| before ${p.max_abs_dlogprob_before}`);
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
  }
  const wf = path.join(root, ".github", "workflows", "validate-models.yml");
  if (fs.existsSync(wf)) problems.push(...checkWorkflow(fs.readFileSync(wf, "utf8")));
  else problems.push("validate-models.yml does not exist");
  return { problems, goldens, families: FAMILIES.length, formats: fm.length };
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
  if (cmd === "--self-test") return selfTest();
  console.error("usage: node tools/ci-models.js matrix | entry <id> | format <label> | check | --self-test");
  return 2;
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
    const g2 = { ...gold, alternatives: [{ family: "fam2", note: "n", prompts: [{ id: "p", tokens: mk(alt).tokens }] }] };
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
  planMatrix, keyOf, tokensOfChoice, digestOf, compareTokens, compareRun, findGolden, catalogEntries, loadCatalog, loadFormats, loadPrompts,
  goldenCoverage, GOLDEN_SETS, buildModelsSection, renderModelsMd, phaseWhat, checkAll, checkProvenance, checkWorkflow, NOT_COVERED_MODELS,
};
