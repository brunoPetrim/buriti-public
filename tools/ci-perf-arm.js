// perf-arm (round a37, part A): the driver, the analysis and the report section `arm_perf` of the manual workflow .github/workflows/perf-arm.yml.
//   node tools/ci-perf-arm.js run [--out ci-out] [--data <dir>] [--rounds 5] [--cool 4] [--candidates all|id,id] [--model <id>[:FORMAT]] [--bin target/debug/buriti] [--diag true]
//        downloads the pinned llama.cpp (SHA-256 checked, tools/ci-llama.js) and the model file (default Qwen 2.5 0.5B Q4_K_M; --model picks
//        another chat entry of tools/ci-compare-models.json, SHA-256 checked, an unknown id or format is refused), then, ROUND BY ROUND and in a rotating order, runs llama-bench once and the own engine once per
//        configuration (the baseline, a second baseline that measures the noise of the job itself, and one configuration per candidate: an
//        environment switch or a setting), each in its OWN process. Writes <out>/perf_arm.json (raw numbers only).
//   node tools/ci-perf-arm.js plan --oses ubuntu-24.04-arm,macos-15     prints matrix=<json> (for $GITHUB_OUTPUT): one job per runner
//   node tools/ci-perf-arm.js --self-test
// The report section is built from perf_arm.json by `readPerfArm` (called by tools/ci-report.js), so the verdict rules live in ONE place
// (`analyze`) and are re-applied to the raw numbers every time. How to read the section and how to turn a proven candidate into the default:
// docs/CI.md, section "perf-arm".
//
// SAFETY (same as the compare-llama workflows): the only third-party program that runs is the official llama.cpp build named in
// tools/llama-cpp-ci-manifest.txt (llama-bench only here; tools/ci-llama.js refuses everything else), downloaded over https and verified by
// SHA-256 and size BEFORE it is read; the model file is checked against a SHA-256 written in this repository. Nothing is uploaded.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");

const SCHEMA = "buriti-perf-arm/1";
const MODEL_ID = "qwen2.5-0.5b";
const MODEL_FORMAT = "Q4_K_M";
const IDENTITY_PROMPT = "The three primary colors are";

// What counts as a win INSIDE one job (the owner needs it in two jobs: docs/CI.md). All numbers are percent of the baseline's own speed.
const MIN_GAIN_PCT = 3; // a gain below this is never a win
const NOISE_MULT = 1.5; // and it must exceed this many times the noise measured by the A/A pair of the same job
const NOISE_FLOOR_PCT = 1.5; // the A/A noise is never taken below this
const MIN_ROUNDS = 5; // fewer valid paired rounds: no verdict
const POSITIVE_FRACTION = 0.8; // this share of the rounds must go the same way as the median

// The environment variables that change the engine on purpose. The job refuses to start when any of them is already set (the baseline would
// not be a baseline), and every configuration sets only its own.
const SWITCH_VARS = ["BURITI_ATTN_PREFETCH", "BURITI_ARM_PREFETCH", "BURITI_SPIN_POOL_US", "BURITI_DECODE_ROWS", "BURITI_ARM_DECODE_ILP", "BURITI_M1_TILE", "BURITI_NEON_MODE", "BURITI_DIAG", "BURITI_NO_REPACK", "BURITI_NO_REPACK_Q6", "BURITI_FORCE_GENERIC", "BURITI_FLOAT_ACT", "BURITI_NO_MAC_TRIAL",
  // the switches of the named-only candidates (SWITCH_CANDIDATES below); each name was checked against the Rust source (src/native/*.rs)
  "BURITI_ARM_REPACK_ALL", "BURITI_NO_NEON_ATTN", "BURITI_NEON_ATTN", "BURITI_NO_Q41_BLOCKED", "BURITI_NO_REPACK_Q4_1", "BURITI_NO_IQ_WIDE", "BURITI_IQ_WIDE", "BURITI_NO_REPACK_IQ4NL", "BURITI_REPACK_IQ4NL", "BURITI_PREFILL_BATCH", "BURITI_ACCELERATE", "BURITI_NO_NEON_BATCH", "BURITI_ARM_PLAIN_DECODE"];

// The configurations. `base` = the configuration the candidate is compared with (the same job, the same round). `identical`: the answer of the
// engine to IDENTITY_PROMPT must equal the baseline's byte for byte (every kernel candidate is written to give the same bits); the KV cache
// candidate changes the answers by design. `why` = the reason to believe in it, written BEFORE any measurement.
const BASELINES = [
  { id: "baseline", title: "the engine as it is (no switch)", env: {} },
  { id: "baseline_b", title: "the same again (A/A pair: measures the noise of this job)", env: {}, noise: true },
  { id: "baseline_dotprod", title: "the engine forced to the sdot kernels (BURITI_NEON_MODE=dotprod): the base of the M1 candidate on a CPU that has i8mm", env: { BURITI_NEON_MODE: "dotprod" } },
];
const CANDIDATES = [
  { id: "prefetch1", title: "prfm hints, 1 block ahead (BURITI_ARM_PREFETCH=1)", env: { BURITI_ARM_PREFETCH: "1" }, base: "baseline", metric: "generation", identical: true, why: "decode streams every weight once per token; a hint for the next block hides part of the memory latency the hardware prefetcher may leave" },
  { id: "prefetch2", title: "prfm hints, 2 blocks ahead (BURITI_ARM_PREFETCH=2)", env: { BURITI_ARM_PREFETCH: "2" }, base: "baseline", metric: "generation", identical: true, why: "as prefetch1, a longer distance for slower memory" },
  { id: "spin50", title: "spin pool, 50 us (BURITI_SPIN_POOL_US=50)", env: { BURITI_SPIN_POOL_US: "50" }, base: "baseline", metric: "generation", identical: true, why: "one token runs about 170 small parallel jobs; rayon workers sleep between them and each wake-up costs tens of microseconds" },
  { id: "spin200", title: "spin pool, 200 us (BURITI_SPIN_POOL_US=200)", env: { BURITI_SPIN_POOL_US: "200" }, base: "baseline", metric: "generation", identical: true, why: "as spin50, spinning through the serial part between two jobs of a layer" },
  { id: "rows64", title: "64 rows per decode task (BURITI_DECODE_ROWS=64)", env: { BURITI_DECODE_ROWS: "64" }, base: "baseline", metric: "generation", identical: true, why: "fewer, larger tasks: less scheduling per token; may lose balance on small matrices" },
  { id: "ilp", title: "split dependent sdot chains (BURITI_ARM_DECODE_ILP=1)", env: { BURITI_ARM_DECODE_ILP: "1" }, base: "baseline", metric: "generation", identical: true, why: "the sdot kernel keeps 4 accumulators with 4 dependent sdot each; 8 accumulators fill the pipeline" },
  { id: "m1tile", title: "two-activation sdot tile (BURITI_M1_TILE=1, on top of BURITI_NEON_MODE=dotprod)", env: { BURITI_NEON_MODE: "dotprod", BURITI_M1_TILE: "1" }, base: "baseline_dotprod", metric: "prefill", identical: true, why: "the prefill without i8mm is limited by the same dependent chains; two activations over the decoded weights double the independent work" },
  { id: "kvq8", title: "8-bit KV cache (the setting kv_type = q8_0; runs the NEON q8 attention)", env: {}, settings: { kv_type: "q8_0" }, base: "baseline", metric: "generation", identical: false, informational: true, why: "informational: it changes the answers (an approximation by design), so it can never become the default; it shows what the NEON q8 attention costs or gains on this CPU" },
  { id: "combo", title: "the believed combination (prefetch 1, ILP, M1 tile, spin pool 50 us)", env: { BURITI_ARM_PREFETCH: "1", BURITI_ARM_DECODE_ILP: "1", BURITI_M1_TILE: "1", BURITI_SPIN_POOL_US: "50" }, base: "baseline", metric: "both", identical: true, why: "what the author would try first if one run were allowed" },
];
// Diagnostic candidates (2026-12-23, after the "combo" of the macOS job gave a different answer from the baseline while every switch alone gave the
// same one): they never run with candidates=all, only when named, and they exist to bisect that interaction. ilp_tile = the combo without prefetch
// and without the spin pool; no_ilp = the combo without the ILP switch. Judge them like any other candidate (the answer must equal the baseline).
const DIAG_CANDIDATES = [
  { id: "ilp_tile", title: "diagnostic: ILP + M1 tile only (BURITI_ARM_DECODE_ILP=1, BURITI_M1_TILE=1)", env: { BURITI_ARM_DECODE_ILP: "1", BURITI_M1_TILE: "1" }, base: "baseline", metric: "both", identical: true, diagnostic: true, why: "the combo minus prefetch and spin pool: if this one gives a different answer, the interaction is between the ILP split and the tile" },
  { id: "no_ilp", title: "diagnostic: prefetch 1 + M1 tile + spin pool 50 us, no ILP", env: { BURITI_ARM_PREFETCH: "1", BURITI_M1_TILE: "1", BURITI_SPIN_POOL_US: "50" }, base: "baseline", metric: "both", identical: true, diagnostic: true, why: "the combo minus the ILP split: if this one gives the same answer as the baseline, the ILP split is part of the interaction" },
  { id: "pf_ilp_tile", title: "diagnostic: prefetch 1 + ILP + M1 tile (no spin pool)", env: { BURITI_ARM_PREFETCH: "1", BURITI_ARM_DECODE_ILP: "1", BURITI_M1_TILE: "1" }, base: "baseline", metric: "both", identical: true, diagnostic: true, why: "the combo minus the spin pool: if this one gives the other answer on the Mac, the spin pool is not the cause" },
  { id: "spin_ilp_tile", title: "diagnostic: spin pool 50 us + ILP + M1 tile (no prefetch)", env: { BURITI_SPIN_POOL_US: "50", BURITI_ARM_DECODE_ILP: "1", BURITI_M1_TILE: "1" }, base: "baseline", metric: "both", identical: true, diagnostic: true, why: "the combo minus prefetch: prefetch is a hint that changes no value, so this one should equal the baseline; if it does not, the spin pool with the F=1 kernels is the pair" },
  { id: "pf_spin", title: "diagnostic: prefetch 1 + spin pool 50 us (no ILP, no tile)", env: { BURITI_ARM_PREFETCH: "1", BURITI_SPIN_POOL_US: "50" }, base: "baseline", metric: "both", identical: true, diagnostic: true, why: "the combo without the kernel variants: both are value-neutral by construction; a different answer here would point at the spin pool claiming rows twice or missing one when prefetch changes the timing" },
  { id: "combo_twice", title: "diagnostic: the combo again (answer stability of the same configuration)", env: { BURITI_ARM_PREFETCH: "1", BURITI_ARM_DECODE_ILP: "1", BURITI_M1_TILE: "1", BURITI_SPIN_POOL_US: "50" }, base: "baseline", metric: "both", identical: true, diagnostic: true, why: "the same configuration as combo, run again: if its answer changes between two runs, the cause is a race in the spin pool (a nondeterministic answer), not a kernel" },
];
// Switch candidates (a47): the engine's existing default-ON / default-OFF switches, to measure paired speed with the real `model` input (any chat
// file of tools/ci-compare-models.json: a Q4_K_M, an IQ file ...). Like the diagnostic ones they run ONLY when named, never with candidates=all.
// `informational: true` + `identical: false` = the switch may change bits (another kernel or summation order), so the answer is not required to equal
// the baseline and the row never gets a win/loss headline: read the per-metric gains. The rows with identical:true are written to give the same bits
// (D-notes: blocked Q4_1 "bit-identical to two x4 calls"; IQ wide pass; prefill batch = batch_equals_sequential), so a different answer is a WRONG ANSWER.
// NOTE: BURITI_NO_Q41_BLOCKED, BURITI_NO_IQ_WIDE and BURITI_NO_REPACK_IQ4NL only act on x86-64 with AVX2 (the ARM runners of this workflow have no
// such path): there they are control rows, the expected verdict is "no change".
const SWITCH_CANDIDATES = [
  { id: "repack_all", title: "old repacking of Q4_K/Q6_K/Q5_0/Q8_0 on cores without i8mm (BURITI_ARM_REPACK_ALL=1)", env: { BURITI_ARM_REPACK_ALL: "1" }, base: "baseline", metric: "both", identical: false, informational: true, named_only: true, why: "informational: it picks other (repacked) kernels, so the summation order may change the answer; from 2026-12-24 to 0.9.9 these four formats were NOT repacked on cores without i8mm; since 0.9.10 they are again, so this row is now the default and a control row (the opposite is repack_off)" },
  { id: "repack_off", title: "plain kernels for Q4_K/Q6_K/Q5_0/Q8_0 on cores without i8mm, the default of 0.9.9 (BURITI_ARM_REPACK_ALL=0)", env: { BURITI_ARM_REPACK_ALL: "0" }, base: "baseline", metric: "both", identical: false, informational: true, named_only: true, why: "informational: since 0.9.10 these formats are repacked again on cores without i8mm (three paired jobs and a real M1 Pro said the repack is faster for the whole model); a LOSS of this row is the gain of that choice, and its answer speed shows what the choice costs or gives at the answer. On a core with i8mm this is a control row" },
  { id: "no_repack", title: "no Q4_K/Q6_K repacking (BURITI_NO_REPACK=1)", env: { BURITI_NO_REPACK: "1" }, base: "baseline", metric: "both", identical: false, informational: true, named_only: true, why: "informational: the unrepacked kernels may sum in another order; shows what the repacked kernels give on this CPU" },
  { id: "no_neon_attn", title: "scalar attention instead of the NEON one (BURITI_NO_NEON_ATTN=1)", env: { BURITI_NO_NEON_ATTN: "1" }, base: "baseline", metric: "both", identical: false, informational: true, named_only: true, why: "informational: the NEON attention sums in another order than the scalar one (checked to 2e-5 at run time), so bits may differ; shows what the NEON attention is worth. It is on by default on every system since 0.9.6" },
  { id: "neon_attn_on", title: "NEON attention without the run-time check of macOS (BURITI_NEON_ATTN=1)", env: { BURITI_NEON_ATTN: "1" }, base: "baseline", metric: "both", identical: false, informational: true, named_only: true, why: "informational: the NEON attention is on by default everywhere since 0.9.6; on macOS the first calls of every shape are compared with the scalar code and this row shows what that costs; on Linux ARM64 it is a control" },
  { id: "no_q41_blocked", title: "no blocked Q4_1 kernel (BURITI_NO_Q41_BLOCKED=1)", env: { BURITI_NO_Q41_BLOCKED: "1" }, base: "baseline", metric: "prefill", identical: true, named_only: true, why: "the blocked Q4_1 kernel is bit-identical to two x4 calls and to 8 single calls; x86-64 AVX2 only, so on ARM this is a control row (expected: no change)" },
  { id: "no_iq_wide", title: "IQ prefill in passes of 8 (BURITI_NO_IQ_WIDE=1)", env: { BURITI_NO_IQ_WIDE: "1" }, base: "baseline", metric: "prefill", identical: true, named_only: true, why: "the wide pass of the IQ formats (32 activations) gives the same sums as passes of 8 by construction; x86-64 AVX2 only, so on ARM this is a control row (expected: no change); it only means something with an IQ file" },
  { id: "no_repack_iq4nl", title: "IQ4_NL not repacked (BURITI_NO_REPACK_IQ4NL=1)", env: { BURITI_NO_REPACK_IQ4NL: "1" }, base: "baseline", metric: "prefill", identical: false, informational: true, named_only: true, why: "informational: the repacked IQ4_NL kernel may sum in another order; x86-64 AVX2 only (ARM never repacks it), so on ARM this is a control row; it only means something with an IQ4_NL file" },
  { id: "prefill_batch1", title: "prefill one token at a time (BURITI_PREFILL_BATCH=1)", env: { BURITI_PREFILL_BATCH: "1" }, base: "baseline", metric: "prefill", identical: true, named_only: true, why: "the batched prefill is proven identical to the token-by-token one (batch_equals_sequential, KV bytes included), so the answer must equal the baseline; the row shows what batching is worth on this CPU (expected: a clear loss)" },
  { id: "accelerate", title: "prompt through Apple's Accelerate library, 256 tokens per batch (BURITI_ACCELERATE=1)", env: { BURITI_ACCELERATE: "1" }, base: "baseline", metric: "prefill", identical: false, informational: true, named_only: true, why: "informational: the activations stay in float, so the bits change; llama.cpp loses 60% of its prompt speed on the M1 without this library. macOS only: on Linux this is a control row" },
  { id: "accelerate_b128", title: "the same with 128 tokens per batch", env: { BURITI_ACCELERATE: "1", BURITI_PREFILL_BATCH: "128" }, base: "baseline", metric: "prefill", identical: false, informational: true, named_only: true, why: "informational: a smaller batch stops sooner when the user presses Stop, but pays the conversion of the weights to float more often (on Linux it only changes the batch)" },
  { id: "accelerate_b512", title: "the same with 512 tokens per batch", env: { BURITI_ACCELERATE: "1", BURITI_PREFILL_BATCH: "512" }, base: "baseline", metric: "prefill", identical: false, informational: true, named_only: true, why: "informational: the batch of llama.cpp; the conversion of the weights is paid once per 512 tokens (on Linux it only changes the batch)" },
  // a72: on macOS the load of a model now tries Apple's library and may choose it (src/native/macauto.rs); this row keeps the engine's own kernels
  { id: "no_mac_trial", title: "no trial of Apple's library at the load: the engine's own kernels read the prompt (BURITI_NO_MAC_TRIAL=1)", env: { BURITI_NO_MAC_TRIAL: "1" }, base: "baseline", metric: "both", identical: false, informational: true, named_only: true, why: "informational: since 0.9.9 the baseline on a Mac is whatever the trial at the load chose (its line 'prompt on this Mac' is in the log of the program); when it chose the library, a LOSS of this row at the prompt is the gain of the choice, and its answer speed shows whether the choice costs anything. On Linux this is a control row" },
  { id: "attn_pf0", title: "no cache hint in the NEON attention (BURITI_ATTN_PREFETCH=0)", env: { BURITI_ATTN_PREFETCH: "0" }, base: "baseline", metric: "both", identical: true, named_only: true, why: "since 0.9.12 the NEON attention asks for the K and V rows 8 positions ahead (rows of one head sit kv_dim f16 apart, a stride the hardware prefetcher follows badly); a hint changes no value, so the answer must equal the baseline; a LOSS of this row at the answer is the gain of the hint. It needs a long context to show" },
  // a69: the two ARM changes of 0.9.6
  { id: "no_neon_batch", title: "prompt with every row decoded again for each token, as before 0.9.6 (BURITI_NO_NEON_BATCH=1)", env: { BURITI_NO_NEON_BATCH: "1" }, base: "baseline", metric: "prefill", identical: true, named_only: true, why: "0.9.6 decodes a row once for 4 or 8 prompt tokens; this puts the old way back, so a LOSS here is the gain of 0.9.6. It matters where the formats are not repacked (Apple M1, cores without i8mm); a control row on the Linux runner, which has i8mm" },
  { id: "plain_decode", title: "answer with the plain sdot kernel on Q8_0 and Q6_K (BURITI_ARM_PLAIN_DECODE=1)", env: { BURITI_ARM_PLAIN_DECODE: "1" }, base: "baseline", metric: "generation", identical: true, named_only: true, why: "on Neoverse N2 the repacked kernels run at 0.81 to 0.83 (Q8_0) and 0.94 (Q6_K) of the plain ones with one token; this reads the original rows of the file while generating (they must stay in memory too). Only acts on a core with i8mm" },
  // a68: thread counts. `threads_of(all)` gives the number for this configuration from the number of the job (one per logical CPU); every other configuration
  // sends the job's own number, so it never stays on. The answer does not depend on the number of threads.
  { id: "threads_minus1", title: "one thread less than logical CPUs", env: {}, threads_of: (n) => Math.max(1, n - 1), base: "baseline", metric: "both", identical: true, named_only: true, why: "one core stays free for the system and the web server: a parallel job no longer waits for the thread that was interrupted" },
  { id: "threads_half", title: "half of the logical CPUs", env: {}, threads_of: (n) => Math.max(1, n >> 1), base: "baseline", metric: "both", identical: true, named_only: true, why: "when the memory is the limit of the generation, fewer threads read as fast and wait less for each other; on a computer with slow cores the half is close to its fast cores" },
];
const threadsOf = (cfg, all) => (cfg.threads_of ? cfg.threads_of(all) : all);
// every candidate that may run, in the order of the report: the ones of candidates=all, then the named-only ones
// llama-bench on the CPU only, like tools/ci-compare-run.js: the macOS package has the Metal backend, and with the default devices the Mac jobs up to
// 2026-12-25 compared the own engine (CPU) with llama.cpp on the paravirtual GPU (46% to 185% at prefill, 534% to 993% at generation: not a comparison).
const LLAMA_CPU_ARGS = ["-dev", "none", "-ngl", "0"];
// Does llama.cpp multiply through a BLAS library (Apple's Accelerate in the macOS package, a CPU library that "-dev none" may not switch off)? Its BLAS
// back end takes a matrix product only from 32 tokens per batch, so the same prompt in batches of 16 cannot use it: a big loss there, next to a
// registered BLAS, points to the library. Smaller batches also cost something by themselves: the Linux job, which has no BLAS, is the control.
const SMALL_UB = 16;
const LLAMA_SMALL_ARGS = [...LLAMA_CPU_ARGS, "-ub", String(SMALL_UB)];
function llamaBackend(raw) {
  const rs = raw.llama_rounds || [];
  const named = rs.map((r) => r.backends).find(Boolean) || null;
  const pairs = rs.filter((r) => r.pp > 0 && r.pp_small > 0);
  const out = { registered: named, small_ubatch: SMALL_UB, n: pairs.length, prefill_tok_s: null, prefill_small_tok_s: null, small_vs_full_pct: null };
  if (pairs.length) {
    out.prefill_tok_s = r1(median(pairs.map((r) => r.pp)));
    out.prefill_small_tok_s = r1(median(pairs.map((r) => r.pp_small)));
    out.small_vs_full_pct = r1(median(pairs.map((r) => (100 * r.pp_small) / r.pp)));
  }
  return out;
}
// The settings of ONE configuration. The program SAVES its settings and loadModel sends the saved ones back, so whatever a configuration changes must be
// named for every other one too: until 2026-12-25 kv_type = q8_0 of `kvq8` stayed on for `combo` (the next one, hence its "wrong answer" on the Mac)
// and for every timed round after it.
const DEFAULT_SETTINGS = { kv_type: "f16" };
const loadSettings = (cfg) => ({ ...DEFAULT_SETTINGS, ...(cfg.settings || {}) });
const NAMED_ONLY = () => DIAG_CANDIDATES.concat(SWITCH_CANDIDATES);

// the model the job measures: "<id>" or "<id>:<FORMAT>" of tools/ci-compare-models.json (chat models only; every file there carries a SHA-256
// that tools/check-ci-hashes.js keeps equal to src/catalog/data.json). An unknown id or format is refused; the default is the model of the first jobs.
function resolveModel(models, arg) {
  const s = String(arg || "").trim() || MODEL_ID + ":" + MODEL_FORMAT;
  if (!/^[A-Za-z0-9._-]{1,64}(:[A-Za-z0-9_]{1,16})?$/.test(s)) throw new Error("--model must look like <id> or <id>:<FORMAT>, got " + JSON.stringify(s.slice(0, 80)));
  const [id, fmt] = s.split(":");
  const m = Object.prototype.hasOwnProperty.call(models || {}, id) ? models[id] : null;
  if (!m || m.kind !== "chat") throw new Error("unknown model id: " + id + "; chat models known: " + Object.keys(models || {}).filter((k) => models[k].kind === "chat").join(", "));
  const formats = Object.keys(m.files || {});
  const format = fmt || (formats.includes("Q4_K_M") ? "Q4_K_M" : formats[0]);
  if (!Object.prototype.hasOwnProperty.call(m.files || {}, format)) throw new Error("model " + id + " has no file " + format + "; known: " + formats.join(", "));
  const spec = m.files[format];
  if (!spec || !/^[0-9a-f]{64}$/.test(String(spec.sha256 || ""))) throw new Error("model " + id + " " + format + " has no SHA-256 in tools/ci-compare-models.json: refused");
  return { id, format, spec };
}

// the switches of the ignored test bench_repack for the second run (all kernel candidates together)
const BENCH_REPACK_CAND_ENV = { BURITI_ARM_PREFETCH: "2", BURITI_ARM_DECODE_ILP: "1", BURITI_M1_TILE: "1" };
// the same test once per switch (2026-12-23): the three switches together gave 1.3 to 1.7 times on Q8_0 and Q5_0 with several activations, and the
// end-to-end A/B could not tell which switch does it. The workflow runs the test once for each of these (log file bench_repack_<id>.log).
const BENCH_REPACK_SINGLES = { prefetch2: { BURITI_ARM_PREFETCH: "2" }, ilp: { BURITI_ARM_DECODE_ILP: "1" }, tile: { BURITI_M1_TILE: "1" } };

// where two answers first differ (character index) and a few characters of each around it: a WRONG ANSWER verdict says which text came out
function answerDiff(baseText, candText) {
  const a = typeof baseText === "string" ? baseText : "", b = typeof candText === "string" ? candText : "";
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  const cut = (s) => JSON.stringify(s.slice(Math.max(0, i - 12), i + 28));
  return { first_difference_at_char: i, base_length: a.length, candidate_length: b.length, base_around: cut(a), candidate_around: cut(b) };
}

const median = (a) => {
  const s = a.filter((x) => typeof x === "number" && Number.isFinite(x)).sort((x, y) => x - y);
  if (!s.length) return null;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const r1 = (x) => (typeof x === "number" ? Math.round(x * 10) / 10 : x);

// ------------------------------------------------------------------------------------------------ analysis (pure)

// per-round percent gain of `cand` over `base` on one metric ("prefill" -> own_pp, "generation" -> own_tg), only rounds valid in BOTH
function gainsPct(candRounds, baseRounds, metric) {
  const key = metric === "prefill" ? "own_pp" : "own_tg";
  const byRound = new Map((baseRounds || []).map((r) => [r.round, r[key]]));
  const out = [];
  for (const r of candRounds || []) {
    const b = byRound.get(r.round), c = r[key];
    if (typeof b === "number" && typeof c === "number" && b > 0 && c > 0) out.push((100 * (c - b)) / b);
  }
  return out;
}

// the noise of the job: the A/A pair (the same configuration twice), as half the spread of its per-round gains, its median offset, or the floor
function noisePct(aa) {
  if (!aa.length) return null;
  const med = median(aa);
  return Math.max(NOISE_FLOOR_PCT, Math.abs(med), (Math.max(...aa) - Math.min(...aa)) / 2);
}

// the verdict of ONE metric of ONE candidate in ONE job. A win needs: enough rounds, the median gain above the threshold, and the rounds
// agreeing with the median. A loss is the mirror image. Anything else is "no change" (a candidate is judged on the number, never on hope).
function judge(gains, noise) {
  if (noise === null || noise === undefined) return { verdict: "no noise estimate", n: gains.length };
  const threshold = Math.max(MIN_GAIN_PCT, NOISE_MULT * noise);
  const n = gains.length;
  const med = median(gains);
  const base = { n, median_gain_pct: med === null ? null : r1(med), threshold_pct: r1(threshold), noise_pct: r1(noise), per_round_gain_pct: gains.map(r1) };
  if (n < MIN_ROUNDS) return { ...base, verdict: "too few rounds" };
  const need = Math.ceil(POSITIVE_FRACTION * n);
  const pos = gains.filter((g) => g > 0).length, neg = gains.filter((g) => g < 0).length;
  const common = { ...base, positive_rounds: pos, negative_rounds: neg };
  if (med >= threshold && pos >= need) return { ...common, verdict: "win" };
  if (med <= -threshold && neg >= need) return { ...common, verdict: "loss" };
  return { ...common, verdict: "no change" };
}

function ratioVsLlama(rounds, llamaRounds, metric) {
  const C = require("./ci-compare.js");
  const lk = metric === "prefill" ? "pp" : "tg", ok = metric === "prefill" ? "own_pp" : "own_tg";
  const lmap = new Map((llamaRounds || []).map((r) => [r.round, r[lk]]));
  const s = C.ratioSummary((rounds || []).map((r) => ({ llama: lmap.get(r.round), own: r[ok] })));
  return s.n ? { n: s.n, median_pct: s.ratio_median_of_rounds_pct, spread_pct: s.spread_pct } : { n: 0 };
}

// the whole analysis of a perf_arm.json (raw numbers in, verdicts out)
function analyze(raw) {
  const cfgs = new Map((raw.configs || []).map((c) => [c.id, c]));
  const llama = raw.llama_rounds || [];
  const noiseOf = (metric) => {
    const a = cfgs.get("baseline"), b = cfgs.get("baseline_b");
    return a && b && a.status === "ok" && b.status === "ok" ? noisePct(gainsPct(b.rounds, a.rounds, metric)) : null;
  };
  const noise = { prefill: noiseOf("prefill"), generation: noiseOf("generation") };
  const text = (id) => (cfgs.get(id) || {}).text;
  const out = [];
  for (const cand of CANDIDATES.concat(NAMED_ONLY().filter((d) => cfgs.has(d.id)))) {
    const c = cfgs.get(cand.id);
    const base = cfgs.get(cand.base);
    const row = { id: cand.id, title: cand.title, why: cand.why, base: cand.base, target: cand.metric, informational: !!cand.informational };
    if (!c) { out.push({ ...row, status: "not run" }); continue; }
    if (c.status !== "ok") { out.push({ ...row, status: "failed", why_failed: c.error || "?" }); continue; }
    if (!base || base.status !== "ok") { out.push({ ...row, status: "no base", why_failed: "the base configuration " + cand.base + " did not run" }); continue; }
    row.status = "measured";
    // did the program report the switch? (the line "[native] experimental switches ON" of src/native/armperf.rs)
    // only the five variables of src/native/armperf.rs are announced in that line (BURITI_ARM_REPACK_ALL and the others are not)
    const ANNOUNCED = ["BURITI_ARM_PREFETCH", "BURITI_ARM_DECODE_ILP", "BURITI_SPIN_POOL_US", "BURITI_DECODE_ROWS", "BURITI_M1_TILE"];
    row.switch_seen = !Object.keys(cand.env || {}).some((k) => ANNOUNCED.includes(k)) || !!c.switches_line;
    row.same_answer = cand.identical ? (typeof c.text === "string" && c.text === text(cand.base)) : null;
    if (row.same_answer === false) row.answer_diff = answerDiff(text(cand.base), c.text);
    for (const metric of ["prefill", "generation"]) {
      const j = judge(gainsPct(c.rounds, base.rounds, metric), noise[metric]);
      j.ratio_vs_llama = { base: ratioVsLlama(base.rounds, llama, metric), candidate: ratioVsLlama(c.rounds, llama, metric) };
      row[metric] = j;
    }
    // the headline verdict: the metric the candidate aims at; "both" needs neither to lose
    const aim = cand.metric === "both" ? ["prefill", "generation"] : [cand.metric];
    let v;
    if (!row.switch_seen) v = "switch not seen by the program";
    else if (cand.identical && row.same_answer !== true) v = "WRONG ANSWER";
    else if (cand.informational) v = "informational";
    else if (aim.some((m) => row[m].verdict === "loss")) v = "loss";
    else if (aim.every((m) => row[m].verdict === "win")) v = "win";
    else if (cand.metric === "both" && aim.some((m) => row[m].verdict === "win")) v = "win on one metric";
    else v = aim.map((m) => row[m].verdict).join(" / ");
    row.verdict = v;
    out.push(row);
  }
  return { noise_pct: { prefill: noise.prefill === null ? null : r1(noise.prefill), generation: noise.generation === null ? null : r1(noise.generation) }, candidates: out };
}

// the repacked-kernel microbenchmark in two runs (base, candidates together): rows joined by format and variant
function repackTable(baseLog, candLog) {
  if (baseLog == null || candLog == null) return { status: "not run", rows: [] };
  const P = require("./ci-report.js").parseBenchRepack;
  const b = P(baseLog), c = P(candLog);
  const pick = (res) => new Map(res.rows.filter((x) => x.unit === "Gmac/s" && /repacked sdot$/.test(x.variant)).map((x) => [x.format + " " + x.variant, x.value]));
  const bm = pick(b), cm = pick(c);
  const rows = [];
  for (const [k, v] of bm) if (cm.has(k) && v > 0) rows.push({ kernel: k, base_gmacs: v, candidate_gmacs: cm.get(k), ratio: Math.round((cm.get(k) / v) * 100) / 100 });
  return { status: rows.length ? "measured" : b.emulated.length || c.emulated.length ? "emulated only (not speed)" : "no result lines", rows };
}

// the same microbenchmark once per switch: for each id with a log, the rows against the switches-off base (same join as repackTable)
function repackSingles(baseLog, logs) {
  const out = [];
  for (const id of Object.keys(BENCH_REPACK_SINGLES)) {
    const t = repackTable(baseLog, logs[id] == null ? null : logs[id]);
    if (t.status === "not run") continue;
    out.push({ id, switches: BENCH_REPACK_SINGLES[id], status: t.status, rows: t.rows });
  }
  return out;
}

const NOT_COVERED_PERF_ARM = [
  "One model file per job (the one named at the top of the section; the default is Qwen 2.5 0.5B Q4_K_M) and one prompt shape (a prompt of about 560 tokens, 64 generated tokens): a candidate that wins on one file is not proven on a 7B model, on another quantization or on another family.",
  "The switches that only act on x86-64 with AVX2 (no_q41_blocked, no_iq_wide, no_repack_iq4nl) are control rows on the ARM runners: they cannot show a gain there.",
  "Shared, noisy virtual machines (plus or minus 20% between jobs): only the paired comparison INSIDE one job is meaningful, and a result needs a second job before it is trusted (docs/CI.md).",
  "The Apple M1 runner is virtual and has no i8mm; the Linux ARM64 runner is a Neoverse N2 with i8mm. A real phone, a Graviton or an M2 and later may behave differently.",
  "The per-phase lines (BURITI_DIAG=1) cost a little speed: they explain where the time goes, they are never a speed figure.",
  "Nothing here changes a default: a proven candidate is turned into the default by a separate, tested change (docs/CI.md).",
];

function readPerfArm(dir) {
  const f = path.join(dir, "perf_arm.json");
  let t;
  try { t = fs.readFileSync(f, "utf8"); } catch (_) { return { status: "not run" }; }
  let raw;
  try { raw = JSON.parse(t); } catch (_) { return { status: "unreadable" }; }
  if (!raw || raw.schema !== SCHEMA) return { status: "unreadable", why: "wrong schema" };
  const rd = (n) => { try { return fs.readFileSync(path.join(dir, n), "utf8"); } catch (_) { return null; } };
  const a = analyze(raw);
  let rp = { status: "not run", rows: [] };
  try { rp = repackTable(rd("bench_repack_base.log"), rd("bench_repack_cand.log")); } catch (_) {}
  try {
    const logs = {};
    for (const id of Object.keys(BENCH_REPACK_SINGLES)) logs[id] = rd("bench_repack_" + id + ".log");
    const singles = repackSingles(rd("bench_repack_base.log"), logs);
    if (singles.length) rp = { ...rp, singles };
  } catch (_) {}
  return {
    status: "measured",
    model: raw.model, model_file: raw.model_file || null, machine: raw.machine, llama_cpp: raw.llama_cpp, conditions: raw.conditions, rounds: raw.rounds,
    rules: { min_gain_pct: MIN_GAIN_PCT, noise_multiplier: NOISE_MULT, noise_floor_pct: NOISE_FLOOR_PCT, min_rounds: MIN_ROUNDS, positive_fraction: POSITIVE_FRACTION },
    noise_pct: a.noise_pct,
    llama_backend: llamaBackend(raw),
    baseline: summaryOf(raw, "baseline"), baseline_dotprod: summaryOf(raw, "baseline_dotprod"),
    candidates: a.candidates,
    diag: raw.diag || {},
    failures: (raw.configs || []).filter((c) => c.status !== "ok").map((c) => ({ id: c.id, error: c.error })),
    bench_repack: rp,
    notes: raw.notes || [],
    not_covered: NOT_COVERED_PERF_ARM,
  };
}

function summaryOf(raw, id) {
  const c = (raw.configs || []).find((x) => x.id === id);
  if (!c || c.status !== "ok") return { status: c ? "failed" : "not run" };
  return { status: "ok", prefill_tok_s: r1(median(c.rounds.map((r) => r.own_pp))), generation_tok_s: r1(median(c.rounds.map((r) => r.own_tg))), vs_llama: { prefill: ratioVsLlama(c.rounds, raw.llama_rounds, "prefill"), generation: ratioVsLlama(c.rounds, raw.llama_rounds, "generation") } };
}

// ------------------------------------------------------------------------------------------------ rendering
const pct = (x) => (typeof x === "number" ? (x > 0 ? "+" : "") + x + "%" : "-");
function renderMd(L, s) {
  if (!s || s.status === "not run") return;
  L.push("## ARM performance candidates (perf-arm)");
  if (s.status !== "measured") { L.push(`${s.status}${s.why ? ": " + s.why : ""}`); L.push(""); return; }
  const mf = s.model_file;
  L.push(`Model ${s.model}${mf ? ` (file ${mf.file}, ${typeof mf.bytes === "number" ? (mf.bytes / 2 ** 20).toFixed(1) + " MiB" : "size unknown"}, SHA-256 ${String(mf.sha256 || "?").slice(0, 16)}...)` : " (file size not recorded)"}; llama.cpp ${s.llama_cpp && s.llama_cpp.tag}; ${s.rounds} interleaved rounds; ${s.conditions}`);
  L.push(`Noise of THIS job (the baseline against itself, half the spread of its per-round gains): prefill ${s.noise_pct.prefill === null ? "?" : "+-" + s.noise_pct.prefill + "%"}, generation ${s.noise_pct.generation === null ? "?" : "+-" + s.noise_pct.generation + "%"}. A win needs a median gain of at least max(${s.rules.min_gain_pct}%, ${s.rules.noise_multiplier} x noise) with ${Math.round(s.rules.positive_fraction * 100)}% of the rounds agreeing, and the same answer as the baseline. **One job is never enough: the owner needs the same verdict in two jobs (docs/CI.md).**`);
  const b = s.baseline, bd = s.baseline_dotprod;
  const vs = (x) => (x && x.n ? x.median_pct + "% of llama.cpp" : "?");
  if (b.status === "ok") L.push(`Baseline: prefill ${b.prefill_tok_s} tok/s (${vs(b.vs_llama.prefill)}), generation ${b.generation_tok_s} tok/s (${vs(b.vs_llama.generation)}).`);
  const lb = s.llama_backend;
  if (lb) L.push(`llama.cpp on this machine: back ends registered: ${lb.registered || "not reported"}; prefill ${lb.prefill_tok_s ?? "?"} tok/s with its normal batches, ${lb.prefill_small_tok_s ?? "?"} in batches of ${lb.small_ubatch} tokens (${lb.small_vs_full_pct ?? "?"}%, ${lb.n} rounds). A BLAS library is used only from 32 tokens per batch: a big loss here together with a registered BLAS points to that library; compare with the Linux job, which has none.`);
  if (bd.status === "ok") L.push(`Baseline forced to sdot: prefill ${bd.prefill_tok_s} tok/s (${vs(bd.vs_llama.prefill)}), generation ${bd.generation_tok_s} tok/s (${vs(bd.vs_llama.generation)}).`);
  L.push("");
  L.push("| candidate | aims at | prefill gain (median, rounds up/down) | generation gain | answer = baseline | vs llama.cpp (prefill / generation, base -> candidate) | verdict |");
  L.push("|---|---|---|---|---|---|---|");
  for (const c of s.candidates) {
    if (c.status !== "measured") { L.push(`| ${c.id} | ${c.target} | - | - | - | - | ${c.status}${c.why_failed ? ": " + String(c.why_failed).slice(0, 80) : ""} |`); continue; }
    const cell = (j) => `${pct(j.median_gain_pct)} (${j.positive_rounds ?? "-"}/${j.negative_rounds ?? "-"} of ${j.n}; need ${j.threshold_pct}%; ${j.verdict})`;
    const rv = (m) => `${(c[m].ratio_vs_llama.base.median_pct ?? "?")}% -> ${(c[m].ratio_vs_llama.candidate.median_pct ?? "?")}%`;
    L.push(`| ${c.id} | ${c.target} | ${cell(c.prefill)} | ${cell(c.generation)} | ${c.same_answer === null ? "n/a (changes answers)" : c.same_answer ? "yes" : "NO"} | ${rv("prefill")} / ${rv("generation")} | **${c.verdict}** |`);
  }
  L.push("");
  for (const c of s.candidates) if (c.answer_diff) L.push(`- ${c.id} gave a DIFFERENT ANSWER from ${c.base}: first difference at character ${c.answer_diff.first_difference_at_char} (lengths ${c.answer_diff.base_length} / ${c.answer_diff.candidate_length}); baseline ${c.answer_diff.base_around}, candidate ${c.answer_diff.candidate_around}`);
  for (const c of s.candidates) if (c.why) L.push(`- ${c.id}: ${c.title}. Expected because: ${c.why}.`);
  if (s.failures.length) { L.push(""); L.push("Configurations that failed:"); for (const f of s.failures) L.push(`- ${f.id}: ${String(f.error).slice(0, 200)}`); }
  const dk = Object.keys(s.diag || {});
  if (dk.length) {
    L.push("");
    L.push("Per-phase lines of the own engine (BURITI_DIAG=1, ONE run per configuration; the counters cost speed: these explain, they do not measure):");
    for (const k of dk) { L.push(`- **${k}**`); for (const l of (s.diag[k] || []).slice(-12)) L.push("    " + l); }
  }
  if (s.bench_repack && s.bench_repack.status !== "not run") {
    L.push("");
    L.push(`Repacked sdot kernels, one thread, ignored test bench_repack run twice (switches off, then prefetch 2 + ILP + tile on): ${s.bench_repack.status}`);
    if (s.bench_repack.rows.length) {
      L.push("| kernel | off (Gmac/s) | on (Gmac/s) | ratio |");
      L.push("|---|---|---|---|");
      for (const r of s.bench_repack.rows) L.push(`| ${r.kernel} | ${r.base_gmacs} | ${r.candidate_gmacs} | ${r.ratio}x |`);
    }
    if (s.bench_repack.singles && s.bench_repack.singles.length) {
      const ids = s.bench_repack.singles.map((x) => x.id);
      L.push("");
      L.push("The same test once per switch (ratio against switches off; one thread, one run each: a ratio between 0.95 and 1.05 is noise):");
      L.push("| kernel | all three | " + ids.join(" | ") + " |");
      L.push("|---|---|" + ids.map(() => "---").join("|") + "|");
      for (const r of s.bench_repack.rows) {
        const cells = s.bench_repack.singles.map((x) => { const f = x.rows.find((y) => y.kernel === r.kernel); return f ? f.ratio + "x" : "-"; });
        L.push(`| ${r.kernel} | ${r.ratio}x | ${cells.join(" | ")} |`);
      }
    }
  }
  for (const n of s.notes || []) L.push(`- note: ${n}`);
  L.push("");
}

// ------------------------------------------------------------------------------------------------ the run
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (...x) => console.log("[perf-arm]", ...x);

function pickCandidates(arg) {
  if (!arg || arg === "all") return CANDIDATES.slice();
  const want = arg.split(",").map((x) => x.trim()).filter(Boolean);
  const pool = CANDIDATES.concat(NAMED_ONLY());
  const bad = want.filter((w) => !pool.some((c) => c.id === w));
  if (bad.length) throw new Error("unknown candidate(s): " + bad.join(", ") + "; known: " + pool.map((c) => c.id).join(", "));
  return pool.filter((c) => want.includes(c.id));
}
// the configurations to run: the baselines the chosen candidates need (always baseline and its A/A twin), then the candidates
function planConfigs(cands) {
  const need = new Set(["baseline", "baseline_b"]);
  for (const c of cands) need.add(c.base);
  return [...BASELINES.filter((b) => need.has(b.id)), ...cands];
}
// rotate the order every round so that no configuration is always measured first (thermal drift) or last
const rotate = (list, k) => list.map((_, i) => list[(i + k) % list.length]);

async function ownRound(app, r, genTokens, prefillPrompt) {
  const g = await app.streamCompletion("Write a long story about a fox.", genTokens);
  const gen = g.chunks > 1 && g.usage && g.usage.completion_tokens > 8 && g.last_ms > g.first_ms ? ((g.usage.completion_tokens - 1) * 1000) / (g.last_ms - g.first_ms) : null;
  const pf = await app.streamCompletion(prefillPrompt(r), 1);
  const pt = pf.usage && pf.usage.prompt_tokens;
  const pre = pt && pf.first_ms ? (pt * 1000) / Math.max(1, pf.first_ms - (gen ? 1000 / gen : 0)) : null;
  return { own_pp: pre, own_tg: gen, prompt_tokens: pt || null };
}

async function runMain(a) {
  const CR = require("./ci-compare-run.js");
  const L = require("./ci-llama.js");
  const arg = (n, d) => CR.arg(a, n, d);
  const outDir = arg("out", process.env.BURITI_CI_OUT || "ci-out");
  fs.mkdirSync(outDir, { recursive: true });
  const dataDir = arg("data", fs.mkdtempSync(path.join(os.tmpdir(), "buriti-perf-arm-")));
  const rounds = +arg("rounds", "5"), cool = +arg("cool", "4"), genTokens = +arg("gen", "64");
  const threads = +arg("threads", String(os.cpus().length)) || os.cpus().length;
  const exe = arg("bin", process.env.BURITI_BIN || path.join("target", "debug", process.platform === "win32" ? "buriti.exe" : "buriti"));
  if (!fs.existsSync(exe)) throw new Error("the own engine executable is missing: " + exe + " (cargo build --locked first)");
  if (!(rounds >= 1 && rounds <= 20)) throw new Error("--rounds must be 1 to 20");
  const stray = SWITCH_VARS.filter((k) => process.env[k] !== undefined);
  if (stray.length) throw new Error("these variables are set in the environment and would spoil the baseline: " + stray.join(", "));
  const cands = pickCandidates(arg("candidates", "all"));
  const configs = planConfigs(cands);
  const wantDiag = CR.flag(a, "diag", true);

  // llama.cpp (verified) and the model file (verified)
  let llama;
  const llamaDir = arg("llama-dir", "");
  if (llamaDir) llama = { root: path.resolve(llamaDir), bench: L.findBinary(llamaDir, "llama-bench"), tag: "b13683", sha256_verified: false };
  else {
    const dl = fs.mkdtempSync(path.join(dataDir, "dl-"));
    const prep = await L.prepareLlama({ manifestPath: path.join(__dirname, "llama-cpp-ci-manifest.txt"), outDir: path.join(dataDir, "llama"), downloadDir: dl, log });
    llama = { ...prep, sha256_verified: true };
    CR.noteData(outDir, "llama.cpp " + prep.tag, "verified", `${prep.asset}, SHA-256 ${prep.sha256}`);
  }
  if (!llama.bench) throw new Error("llama-bench not found in the package");
  const chosen = resolveModel(CR.loadModels().models, arg("model", ""));
  const spec = chosen.spec;
  const home = path.join(dataDir, "home");
  fs.mkdirSync(path.join(home, "models"), { recursive: true });
  const modelFile = await CR.fetchFile(spec, path.join(home, "models", spec.file), outDir, `${chosen.id} ${chosen.format}`);
  let modelBytes = spec.bytes || null;
  try { modelBytes = fs.statSync(modelFile).size; } catch (_) {}

  const withApp = async (cfg, extraEnv, fn) => {
    const app = new CR.OwnApp({ exe, home, threads: threadsOf(cfg, threads), env: { ...cfg.env, ...extraEnv } });
    try {
      await app.start();
      await app.loadModel(spec.file, { ctx: 2048, settings: loadSettings(cfg) });
      return await fn(app);
    } finally { await app.stop().catch(() => {}); }
  };
  const state = new Map(configs.map((c) => [c.id, { id: c.id, env: c.env, threads: threadsOf(c, threads), settings: c.settings || null, base: c.base || null, status: "ok", rounds: [] }]));
  const fail = (id, e) => { const s = state.get(id); if (s.status === "ok") { s.status = "failed"; s.error = String(e && e.message ? e.message : e).slice(0, 300); } log(`configuration ${id} FAILED: ${s.error}`); };

  // 1. the answer of each configuration to one fixed prompt (greedy), and the line that proves the switch reached the program
  for (const cfg of configs) {
    try {
      await withApp(cfg, {}, async (app) => {
        const j = await app.v1("POST", "/v1/completions", { prompt: IDENTITY_PROMPT, max_tokens: 32, temperature: 0, stream: false }, { timeoutMs: 600000 });
        const st = state.get(cfg.id);
        st.text = String((j.choices && j.choices[0] && j.choices[0].text) || "");
        const sl = app.app.log().split(/\r?\n/).find((l) => /\[native\] experimental switches ON/.test(l));
        if (sl) st.switches_line = sl.replace(/^\s*\d{4}-\d\d-\d\dT[\d:.]+Z\s+/, "").slice(0, 200);
        const nm = CR.neonModeLine(app.app.log());
        if (nm) st.neon_line = nm;
      });
    } catch (e) { fail(cfg.id, e); }
  }

  // 2. the interleaved rounds
  const llamaRounds = [];
  let warm = false;
  for (let r = 1; r <= rounds; r++) {
    if (r > 1) await sleep(cool * 1000);
    if (!warm) { await L.runLlamaBench({ bin: llama.bench, root: llama.root, model: modelFile, threads, pp: 512, tg: genTokens, reps: 1, extra: LLAMA_CPU_ARGS }).catch(() => {}); warm = true; } // the first run of a job is often slow: discarded
    const b = await L.runLlamaBench({ bin: llama.bench, root: llama.root, model: modelFile, threads, pp: 512, tg: genTokens, reps: 1, extra: LLAMA_CPU_ARGS });
    const sm = await L.runLlamaBench({ bin: llama.bench, root: llama.root, model: modelFile, threads, pp: 512, tg: 1, reps: 1, extra: LLAMA_SMALL_ARGS });
    llamaRounds.push({ round: r, ok: b.ok, pp: b.ok ? b.pp : null, tg: b.ok ? b.tg : null, pp_small: sm.ok ? sm.pp : null, backends: b.ok ? b.backends : undefined, why: b.ok ? undefined : b.why });
    log(`round ${r}: llama.cpp pp ${b.ok ? b.pp.toFixed(1) : "FAILED"} tg ${b.ok ? b.tg.toFixed(2) : "-"}`);
    for (const cfg of rotate(configs, r - 1)) {
      const st = state.get(cfg.id);
      if (st.status !== "ok") continue;
      try {
        const res = await withApp(cfg, {}, (app) => ownRound(app, r, genTokens, CR.prefillPrompt));
        st.rounds.push({ round: r, ...res });
        log(`round ${r}: ${cfg.id.padEnd(17)} pp ${res.own_pp ? res.own_pp.toFixed(1) : "-"} tg ${res.own_tg ? res.own_tg.toFixed(2) : "-"}`);
      } catch (e) { fail(cfg.id, e); }
      await sleep(1000);
    }
  }

  // 3. the per-phase lines: ONE run per configuration with BURITI_DIAG=1 (the counters cost speed; the lines explain, they never measure)
  const diag = {};
  if (wantDiag) {
    for (const cfg of configs) {
      if (state.get(cfg.id).status !== "ok" || cfg.noise) continue;
      try {
        diag[cfg.id] = await withApp(cfg, { BURITI_DIAG: "1" }, async (app) => { await ownRound(app, 1, genTokens, CR.prefillPrompt); return app.diagLines(24); });
      } catch (e) { diag[cfg.id] = ["diag run failed: " + String(e && e.message ? e.message : e).slice(0, 160)]; }
    }
  }

  const raw = {
    schema: SCHEMA, generated_with: "tools/ci-perf-arm.js", model: `${chosen.id} ${chosen.format}`, model_file: { file: spec.file, bytes: modelBytes, sha256: spec.sha256 }, rounds, threads,
    machine: { platform: process.platform, arch: process.arch, cpus: os.cpus().slice(0, 1).map((c) => c.model) },
    llama_cpp: { tag: llama.tag, sha256_verified: llama.sha256_verified, asset: llama.asset || null, sha256: llama.sha256 || null, devices: LLAMA_CPU_ARGS.join(" ") + " (CPU only)" },
    conditions: `own engine through /v1/completions, one fresh process per configuration and round (prompt of about 560 tokens, ${genTokens} generated tokens, temperature 0); llama-bench -p 512 -n ${genTokens} -r 1 -t ${threads}; ${rounds} rounds ${cool} s apart, the configurations in a rotating order; development build`,
    llama_rounds: llamaRounds,
    configs: [...state.values()],
    diag,
    notes: [],
  };
  const strayNote = configs.filter((c) => state.get(c.id).neon_line).map((c) => `${c.id}: ${state.get(c.id).neon_line}`);
  if (strayNote.length) raw.notes.push(...strayNote.slice(0, 3));
  fs.writeFileSync(path.join(outDir, "perf_arm.json"), JSON.stringify(raw, null, 1) + "\n");
  log("wrote " + path.join(outDir, "perf_arm.json"));
  try { fs.rmSync(path.join(dataDir, "llama"), { recursive: true, force: true }); } catch (_) {}
  if (![...state.values()].some((s) => s.status === "ok" && s.rounds.length)) throw new Error("no configuration produced a single round");
  return raw;
}

// the runners this workflow may use: ARM64 only (an x86 runner has nothing to say about these candidates)
const RUNNERS = { "ubuntu-24.04-arm": "Linux ARM64 (Neoverse, dotprod and i8mm)", "macos-15": "macOS Apple Silicon (virtual M1, dotprod, no i8mm)" };
function planMatrix(oses) {
  const want = String(oses || "").split(",").map((x) => x.trim()).filter(Boolean);
  const bad = want.filter((w) => !RUNNERS[w]);
  if (bad.length) throw new Error("unknown runner(s): " + bad.join(", ") + "; allowed: " + Object.keys(RUNNERS).join(", "));
  if (!want.length) throw new Error("no runner selected");
  // two parallel jobs per runner (the single job hit the job time limit): "ab" = build the engine + the paired A/B rounds, "kernels" = build the tests + the micro-benchmarks
  const PARTS = { ab: "A/B rounds", kernels: "kernel benchmarks" };
  return { include: [...new Set(want)].flatMap((os_) => Object.keys(PARTS).map((part) => ({ os: os_, part, name: "perf-arm " + PARTS[part] + " (" + RUNNERS[os_] + ")" }))) };
}

// ------------------------------------------------------------------------------------------------ self-test
function selfTest() {
  const assert = require("assert");
  // the verdict rules on built-in samples (the full set is in tools/ci-perf-arm.test.js)
  assert.strictEqual(judge([5, 6, 4, 5, 7], 1.5).verdict, "win");
  assert.strictEqual(judge([1, 0.5, 1.2, 0.8, 1], 1.5).verdict, "no change");
  assert.strictEqual(judge([-5, -6, -4, -5, -7], 1.5).verdict, "loss");
  assert.strictEqual(judge([5, 6, 4], 1.5).verdict, "too few rounds");
  assert.deepStrictEqual(planConfigs(pickCandidates("m1tile")).map((c) => c.id), ["baseline", "baseline_b", "baseline_dotprod", "m1tile"]);
  console.log("ci-perf-arm self-test: ok");
}

module.exports = {
  LLAMA_CPU_ARGS, LLAMA_SMALL_ARGS, llamaBackend, DEFAULT_SETTINGS, loadSettings, threadsOf, SCHEMA, MODEL_ID, MODEL_FORMAT, MIN_GAIN_PCT, NOISE_MULT, NOISE_FLOOR_PCT, MIN_ROUNDS, POSITIVE_FRACTION, SWITCH_VARS, BASELINES, CANDIDATES, DIAG_CANDIDATES, SWITCH_CANDIDATES, resolveModel, BENCH_REPACK_CAND_ENV, BENCH_REPACK_SINGLES, answerDiff, repackSingles, NOT_COVERED_PERF_ARM,
  median, gainsPct, noisePct, judge, analyze, repackTable, readPerfArm, renderMd, pickCandidates, planConfigs, rotate, runMain, planMatrix, RUNNERS,
};

if (require.main === module) {
  const a = process.argv.slice(2);
  (async () => {
    if (a[0] === "--self-test") selfTest();
    else if (a[0] === "plan") {
      const i = a.indexOf("--oses");
      const line = "matrix=" + JSON.stringify(planMatrix(i >= 0 ? a[i + 1] : ""));
      console.log(line);
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, line + "\n");
    } else if (a[0] === "run") await runMain(a);
    else { console.error("usage: node tools/ci-perf-arm.js run [...] | --self-test (see the header)"); process.exit(2); }
  })().catch((e) => { console.error("ci-perf-arm: " + (e && e.message ? e.message : e)); process.exit(1); });
}
