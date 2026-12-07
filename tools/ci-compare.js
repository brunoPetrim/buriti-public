// Metrics, machine facts, verdicts and the `comparison` section of the CI report for the llama.cpp comparison workflows (D164).
// Pure functions (no network, no process is started here) so that tools/ci-compare.test.js can plant bugs and prove the numbers.
// The runner side (downloads, llama-server, llama-bench, the own engine over its HTTP API) is tools/ci-compare-run.js.
//
// Definitions (the same as the project's own comparison tools, tools/compare-logits.ps1 and the real-model tests):
//  - per position: the own engine's top-k log-probabilities against llama.cpp's top-k for the SAME prompt; tokens are matched by their
//    bytes (or by their text when no bytes are given);
//  - mean|dlp| = mean over the own top-k tokens that llama.cpp also lists in ITS top-k of |own logprob - llama logprob|; max|dlp| the largest;
//  - KL = KL(llama || own) over the tokens both list, each side renormalised over those tokens (a bounded estimate, not the full-vocabulary KL);
//  - top-1 agreement = the most probable token is the same; top-k overlap = how many of the k tokens both list; same order = the k tokens
//    come in the same order.
//  - speed is reported as the RATIO own / llama.cpp measured on the same VM in the same job, interleaved; the absolute tokens/s of a shared
//    runner are noise and are labelled so.
"use strict";
const fs = require("fs");
const path = require("path");

const SCHEMA = "buriti-ci-compare/1";

// ---------------------------------------------------------------- numbers
const round = (x, d = 4) => (typeof x === "number" && isFinite(x) ? Math.round(x * 10 ** d) / 10 ** d : null);
function median(a) {
  const s = a.filter((x) => typeof x === "number" && isFinite(x)).sort((x, y) => x - y);
  if (!s.length) return null;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);

// ---------------------------------------------------------------- logits
// entry: { token, bytes, lp }  ->  { key, lp }
function keyOf(t, mode = "bytes") {
  if (mode === "bytes" && Array.isArray(t.bytes) && t.bytes.length) return "b:" + t.bytes.join(",");
  return "s:" + String(t.token);
}
function norm(list, mode) {
  return list.filter((t) => typeof t.lp === "number" && isFinite(t.lp)).map((t) => ({ key: keyOf(t, mode), lp: t.lp })).sort((a, b) => b.lp - a.lp);
}

// one position: own top-k against reference top-k
function positionStats(own, ref, { k = 10, mode = "bytes" } = {}) {
  const A = norm(own, mode).slice(0, k), B = norm(ref, mode).slice(0, k);
  if (!A.length || !B.length) return null;
  const mapB = new Map(B.map((t) => [t.key, t.lp]));
  const common = A.filter((t) => mapB.has(t.key));
  const diffs = common.map((t) => Math.abs(t.lp - mapB.get(t.key)));
  let kl = null;
  if (common.length >= 2) {
    const pe = common.map((t) => Math.exp(mapB.get(t.key))), qe = common.map((t) => Math.exp(t.lp));
    const ps = pe.reduce((x, y) => x + y, 0), qs = qe.reduce((x, y) => x + y, 0);
    kl = 0;
    for (let i = 0; i < common.length; i++) { const p = pe[i] / ps, q = qe[i] / qs; if (p > 0 && q > 0) kl += p * Math.log(p / q); }
  }
  const n = Math.min(A.length, B.length, k);
  return {
    common: common.length,
    mean_abs: diffs.length ? mean(diffs) : null,
    max_abs: diffs.length ? Math.max(...diffs) : null,
    kl,
    top1: A[0].key === B[0].key,
    overlap: common.length / n,
    same_order: A.slice(0, n).map((t) => t.key).join("|") === B.slice(0, n).map((t) => t.key).join("|"),
  };
}

function aggregate(stats, k = 10) {
  const s = stats.filter(Boolean);
  const diffs = s.filter((x) => x.mean_abs !== null);
  const t1 = s.filter((x) => x.top1).length;
  return {
    positions: s.length,
    k,
    mean_abs_dlogprob: round(mean(diffs.map((x) => x.mean_abs))),
    max_abs_dlogprob: diffs.length ? round(Math.max(...diffs.map((x) => x.max_abs))) : null,
    kl_mean: round(mean(s.filter((x) => x.kl !== null).map((x) => x.kl)), 5),
    top1: `${t1}/${s.length}`,
    top1_pct: s.length ? round((100 * t1) / s.length, 1) : null,
    topk_overlap_pct: s.length ? round((100 * mean(s.map((x) => x.overlap))), 1) : null,
    same_order_pct: s.length ? round((100 * s.filter((x) => x.same_order).length) / s.length, 1) : null,
  };
}

// error of each engine against the float model: own/llama.cpp (the project's "ratio ~1.0")
function errorRatio(ownErr, llamaErr) {
  if (!ownErr || !llamaErr || !(llamaErr.mean_abs_dlogprob > 0) || !(ownErr.mean_abs_dlogprob >= 0)) return null;
  return round(ownErr.mean_abs_dlogprob / llamaErr.mean_abs_dlogprob, 3);
}

// ---------------------------------------------------------------- verdicts (heuristics taken from the project's own numbers: CLAUDE.md principle 2)
function tokensVerdict(t) {
  if (!t || t.status === "skipped") return "not run";
  const diff = (t.texts_total - t.texts_identical) + (t.chat_total - t.chat_identical);
  if (t.texts_total + t.chat_total === 0) return "not run";
  return diff === 0 ? "identical" : `DIFFERS in ${diff} of ${t.texts_total + t.chat_total}`;
}
// float reference file: the architecture proof (~0.003, top-10 identical)
function logitsVerdictFloat(a) {
  if (!a || !a.positions) return "not run";
  if (a.max_abs_dlogprob <= 0.02 && a.top1_pct === 100) return "matches (max |dlogprob| <= 0.02, top-1 identical)";
  if (a.mean_abs_dlogprob <= 0.05 && a.top1_pct >= 90) return "close (mean <= 0.05)";
  return "DIFFERS (more than the float tolerance)";
}
// quantized file, direct: 0.05 to 0.2 is the usual range (the activation quantization)
function logitsVerdictQuant(a) {
  if (!a || !a.positions) return "not run";
  if (a.mean_abs_dlogprob <= 0.25 && a.top1_pct >= 90) return "within the usual quantization noise (mean <= 0.25, top-1 >= 90%)";
  // D53 saw 0.65 on a hard numeric text with equal errors in both engines: the tail of the top-10 carries most of the mean
  if (a.mean_abs_dlogprob <= 0.7 && a.top1_pct >= 90) return "at the upper end of the range seen before (0.25 to 0.7; D53): compare against the float model before judging";
  return "LARGER than the usual quantization noise";
}
function errorRatioVerdict(r) {
  if (r === null || r === undefined) return "not computed";
  if (r >= 0.8 && r <= 1.25) return "equal error (ratio 0.8 to 1.25)";
  return r < 0.8 ? "own engine closer to the float model" : "own engine FURTHER from the float model";
}
function speedLabel(pct, spreadPct) {
  if (pct === null || pct === undefined) return "not measured";
  const base = pct >= 105 ? "ahead" : pct >= 95 ? "level" : "behind";
  return spreadPct !== null && spreadPct !== undefined && spreadPct > 20 ? base + " (rounds disagree: unreliable)" : base;
}

// ---------------------------------------------------------------- speed rounds
// rounds: [{ llama: number, own: number }] of one metric (prefill or generation tokens/s)
function ratioSummary(rounds) {
  const ok = rounds.filter((r) => typeof r.llama === "number" && typeof r.own === "number" && r.llama > 0 && r.own > 0);
  if (!ok.length) return { n: 0, status: "no valid round" };
  const per = ok.map((r) => (100 * r.own) / r.llama);
  const ml = median(ok.map((r) => r.llama)), mo = median(ok.map((r) => r.own));
  const med = median(per);
  return {
    n: ok.length,
    llama_median_tok_s_noise: round(ml, 2),
    own_median_tok_s_noise: round(mo, 2),
    ratio_of_medians_pct: round((100 * mo) / ml, 1),
    ratio_median_of_rounds_pct: round(med, 1),
    ratio_min_pct: round(Math.min(...per), 1),
    ratio_max_pct: round(Math.max(...per), 1),
    spread_pct: round((100 * (Math.max(...per) - Math.min(...per))) / med, 1),
    per_round_ratio_pct: per.map((x) => round(x, 1)),
    llama_rounds_noise: ok.map((r) => round(r.llama, 2)),
    own_rounds_noise: ok.map((r) => round(r.own, 2)),
  };
}

// ---------------------------------------------------------------- vectors (embeddings) and rankings
function cosine(a, b) {
  if (!a || !b || a.length !== b.length || !a.length) return null;
  let d = 0, x = 0, y = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; }
  return x > 0 && y > 0 ? d / Math.sqrt(x * y) : null;
}
function ranks(a) {
  const idx = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]);
  const r = new Array(a.length);
  for (let i = 0; i < idx.length;) { let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++; for (let t = i; t <= j; t++) r[idx[t][1]] = (i + j) / 2 + 1; i = j + 1; }
  return r;
}
function spearman(a, b) {
  if (!a || !b || a.length !== b.length || a.length < 2) return null;
  const ra = ranks(a), rb = ranks(b), ma = mean(ra), mb = mean(rb);
  let n = 0, x = 0, y = 0;
  for (let i = 0; i < ra.length; i++) { n += (ra[i] - ma) * (rb[i] - mb); x += (ra[i] - ma) ** 2; y += (rb[i] - mb) ** 2; }
  return x > 0 && y > 0 ? n / Math.sqrt(x * y) : null;
}
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
// the scale of a list of scores that llama.cpp returned: a value outside 0..1 proves a logit; all inside 0..1 may be a probability (not proof)
function scoreScale(scores) {
  const v = scores.filter((x) => typeof x === "number" && isFinite(x));
  if (!v.length) return { scale: "unknown", why: "no score" };
  const out = v.filter((x) => x < 0 || x > 1);
  if (out.length) return { scale: "logit", why: `${out.length} of ${v.length} scores are outside 0..1 (min ${round(Math.min(...v), 3)}, max ${round(Math.max(...v), 3)})`, min: round(Math.min(...v), 4), max: round(Math.max(...v), 4) };
  return { scale: "probability-like", why: `all ${v.length} scores are inside 0..1 (min ${round(Math.min(...v), 4)}, max ${round(Math.max(...v), 4)}): a logit would be unlikely to stay inside, but this is not a proof`, min: round(Math.min(...v), 4), max: round(Math.max(...v), 4) };
}

// ---------------------------------------------------------------- machine facts (CPU model, the flags that matter, threads)
const X86_FLAGS = { avx2: "avx2", fma: "fma", f16c: "f16c", avx512f: "avx512f", avx512bw: "avx512bw", avx512_vnni: "avx512_vnni", avx_vnni: "avx_vnni", amx_tile: "amx_tile" };
const ARM_FLAGS = { neon: "asimd", dotprod: "asimddp", fp16: "asimdhp", i8mm: "i8mm", bf16: "bf16", sve: "sve", sve2: "sve2" };
function parseCpuInfo(text) {
  const t = String(text || "");
  const model = (/^model name\s*:\s*(.+)$/m.exec(t) || [])[1] || null;
  const flagsLine = (/^flags\s*:\s*(.+)$/m.exec(t) || [])[1];
  const featLine = (/^Features\s*:\s*(.+)$/m.exec(t) || [])[1];
  const set = new Set((flagsLine || featLine || "").trim().split(/\s+/).filter(Boolean));
  const arch = flagsLine ? "x86" : featLine ? "arm" : null;
  const table = arch === "x86" ? X86_FLAGS : arch === "arm" ? ARM_FLAGS : {};
  const flags = {};
  for (const [k, f] of Object.entries(table)) flags[k] = set.has(f);
  return { model: model ? model.trim() : null, arch, flags };
}
// `lscpu` prints "Model name:  Neoverse-N2" on ARM Linux, where /proc/cpuinfo has no model name
function parseLscpuModel(text) { const m = /^Model name:\s*(.+)$/m.exec(String(text || "")); return m ? m[1].trim() : null; }
// macOS: lines "key: value" of `sysctl` for the few keys read
function parseSysctl(text) {
  const kv = {};
  for (const l of String(text || "").split(/\r?\n/)) { const m = /^([\w.]+):\s*(.*)$/.exec(l.trim()); if (m) kv[m[1]] = m[2]; }
  const on = (k) => kv[k] === "1";
  return {
    model: kv["machdep.cpu.brand_string"] || null,
    arch: "arm",
    flags: { neon: on("hw.optional.neon") || on("hw.optional.AdvSIMD"), dotprod: on("hw.optional.arm.FEAT_DotProd"), fp16: on("hw.optional.arm.FEAT_FP16"), i8mm: on("hw.optional.arm.FEAT_I8MM"), bf16: on("hw.optional.arm.FEAT_BF16"), sve: false, sve2: false },
    ncpu: kv["hw.ncpu"] ? +kv["hw.ncpu"] : null,
    memsize: kv["hw.memsize"] ? +kv["hw.memsize"] : null,
  };
}
// deps: { platform, arch, cpus (os.cpus()), totalmem, readFile(p)->string|null, run(cmd,args)->string|null }
function collectMachine(deps) {
  const { platform, arch, cpus, totalmem } = deps;
  let info = { model: null, arch: null, flags: {} };
  if (platform === "linux") {
    info = parseCpuInfo(deps.readFile("/proc/cpuinfo"));
    if (!info.model) info.model = parseLscpuModel(deps.run("lscpu", [])) || (cpus[0] && cpus[0].model.trim()) || null;
  } else if (platform === "darwin") {
    const keys = ["machdep.cpu.brand_string", "hw.ncpu", "hw.memsize", "hw.optional.neon", "hw.optional.AdvSIMD", "hw.optional.arm.FEAT_DotProd", "hw.optional.arm.FEAT_FP16", "hw.optional.arm.FEAT_I8MM", "hw.optional.arm.FEAT_BF16"];
    const lines = keys.map((k) => { const v = deps.run("sysctl", ["-n", k]); return v === null ? "" : `${k}: ${String(v).trim()}`; }).join("\n");
    info = parseSysctl(lines);
  }
  if (!info.model && cpus[0]) info.model = cpus[0].model.trim();
  const on = Object.entries(info.flags).filter(([, v]) => v).map(([k]) => k.toUpperCase());
  return {
    platform, arch,
    cpu_model: info.model,
    logical_cores: cpus.length,
    ram_gib: round(totalmem / 2 ** 30, 1),
    cpu_flags: info.flags,
    cpu_flags_present: on,
    note: "The CPU of a GitHub-hosted runner varies between runs (different generations are in the same pool): read the model and the flags of each run.",
  };
}

// ---------------------------------------------------------------- the report section
const NOT_COVERED_COMPARE = [
  "Nothing here is a speed claim by itself: every runner is a shared virtual machine whose CPU model varies between runs. The usable figure is the RATIO own engine / llama.cpp measured on the same VM in the same job, interleaved, with the spread of the rounds next to it.",
  "llama.cpp ran restricted to the CPU (`-dev none -ngl 0`); no GPU, no Metal, no Accelerate/BLAS path. Hosted runners have no usable GPU.",
  "The own engine was the DEVELOPMENT profile (opt-level 3, no LTO, `cargo build --locked`), the profile the README table was measured with; the release profile was not measured.",
  "Logit and token comparisons use a handful of fixed texts and chat prompts (a few positions each): they find a decoding error, they do not measure answer quality.",
  "llama.cpp b12606 only (the reviewed build); a newer llama.cpp can be faster or slower.",
  "Models above 2.5 GB are not run on the 7 GB macOS runner; the 14 GB disk of every standard runner limits what is downloaded (each model is deleted after its job).",
  "The first run of any of this on a real runner is still to happen: until a pasted block exists, nothing in the claims check is confirmed or contradicted.",
];

function renderComparisonMd(c) {
  const L = [];
  if (!c || c.status !== "measured") return L;
  L.push(`## Comparison with llama.cpp ${c.llama_cpp && c.llama_cpp.tag ? c.llama_cpp.tag : ""} (suite ${c.suite}; ratios are the usable figure, absolute tok/s are runner noise)`);
  const m = c.machine || {};
  L.push(`- machine: ${m.cpu_model || "?"}; ${m.platform || "?"}/${m.arch || "?"}; logical cores ${m.logical_cores}; threads used by both engines ${c.conditions && c.conditions.threads}; RAM ${m.ram_gib} GiB; CPU features present: ${(m.cpu_flags_present || []).join(" ") || "none of the tracked ones"}`);
  if (c.llama_cpp) L.push(`- llama.cpp package: ${c.llama_cpp.asset || "?"}, SHA-256 verified ${c.llama_cpp.sha256_verified === true ? "yes" : "NO"}, ${c.llama_cpp.members || "?"} members listed before extraction; only llama-server and llama-bench were started, on 127.0.0.1`);
  if (c.conditions) L.push(`- conditions: ${c.conditions.summary || JSON.stringify(c.conditions)}`);
  for (const mo of c.models || []) {
    L.push("");
    L.push(`### ${mo.title || mo.id}`);
    for (const v of mo.variants || []) {
      L.push(`- **${v.label}** (${v.file || ""}): tokens ${v.verdicts && v.verdicts.tokens}; logits ${v.verdicts && v.verdicts.logits}${v.verdicts && v.verdicts.error_ratio ? "; error against the float model " + v.verdicts.error_ratio : ""}; speed ${v.verdicts && v.verdicts.speed}`);
      if (v.tokens && v.tokens.status !== "skipped") L.push(`  - token ids: texts ${v.tokens.texts_identical}/${v.tokens.texts_total} identical, chat prompts ${v.tokens.chat_identical}/${v.tokens.chat_total} identical${v.tokens.first_difference ? "; first difference: " + v.tokens.first_difference : ""}`);
      else if (v.tokens) L.push(`  - token ids: skipped (${v.tokens.why})`);
      for (const [k, a] of Object.entries(v.logits || {})) if (a && a.positions !== undefined) L.push(`  - logits ${k}: positions ${a.positions}, mean|dlp| ${a.mean_abs_dlogprob}, max ${a.max_abs_dlogprob}, KL ${a.kl_mean}, top1 ${a.top1} (${a.top1_pct}%), top-${a.k} overlap ${a.topk_overlap_pct}%, same order ${a.same_order_pct}%`);
      if (v.error_vs_float) L.push(`  - against the float model: own ${v.error_vs_float.own && v.error_vs_float.own.mean_abs_dlogprob}, llama.cpp ${v.error_vs_float.llama && v.error_vs_float.llama.mean_abs_dlogprob}, ratio own/llama ${v.error_vs_float.ratio}`);
      const sp = v.speed;
      if (sp && sp.status === "measured") {
        for (const [k, s] of [["prefill", sp.prefill], ["generation", sp.generation]]) if (s && s.n) L.push(`  - ${k}: ${s.ratio_of_medians_pct}% of llama.cpp (median of ${s.n} rounds; rounds ${s.ratio_min_pct} to ${s.ratio_max_pct}%, spread ${s.spread_pct}%); llama.cpp ${s.llama_median_tok_s_noise} / own ${s.own_median_tok_s_noise} tok/s (noise)`);
        if (sp.prompt_tokens) L.push(`  - prompt tokens: own engine ${sp.prompt_tokens.own}, llama-bench ${sp.prompt_tokens.llama}; generated ${sp.gen_tokens}`);
      } else if (sp) L.push(`  - speed: ${sp.status}${sp.why ? " (" + sp.why + ")" : ""}`);
      if (v.neon_kernels) L.push(`  - own engine: ${v.neon_kernels}`);
      if (Array.isArray(v.own_engine_diag) && v.own_engine_diag.length) {
        L.push(`  - own engine per-phase lines (BURITI_DIAG=1, the last ${v.own_engine_diag.length}; the counters cost a little speed):`);
        L.push("    ```");
        for (const d of v.own_engine_diag) L.push("    " + d);
        L.push("    ```");
      }
      for (const s of v.skipped || []) L.push(`  - skipped: ${s}`);
    }
  }
  for (const k of ["embed", "rerank", "convert"]) {
    const e = c[k];
    if (!e) continue;
    L.push("");
    L.push(`### ${k} (${e.title || ""})`);
    L.push("```json");
    L.push(JSON.stringify(e, null, 1).slice(0, 6000));
    L.push("```");
  }
  for (const s of c.skipped || []) L.push(`- skipped: ${s.what}: ${s.why}`);
  for (const n of c.notes || []) L.push(`- note: ${n}`);
  L.push("");
  return L;
}

// the hook of tools/ci-report.js: the compare.json that tools/ci-compare-run.js wrote in the output folder
function readComparison(dir) {
  const f = path.join(dir, "compare.json");
  let t;
  try { t = fs.readFileSync(f, "utf8"); } catch (_) { return { status: "not run" }; }
  let j;
  try { j = JSON.parse(t); } catch (_) { return { status: "unreadable" }; }
  if (!j || j.schema !== SCHEMA) return { status: "unreadable", why: "wrong schema" };
  return { ...j, status: "measured", not_covered: NOT_COVERED_COMPARE };
}

module.exports = {
  SCHEMA, NOT_COVERED_COMPARE, round, median, mean, keyOf, positionStats, aggregate, errorRatio, tokensVerdict, logitsVerdictFloat, logitsVerdictQuant,
  errorRatioVerdict, speedLabel, ratioSummary, cosine, spearman, sigmoid, scoreScale, parseCpuInfo, parseLscpuModel, parseSysctl, collectMachine,
  renderComparisonMd, readComparison,
};
