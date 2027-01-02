// Builds ONE structured, recognisable report of a CI job (Linux / macOS) from the saved output of its steps.
// No packages, no network, nothing risky: it spawns only the command given to `run` (the workflow's own cargo steps) and
// otherwise just reads files. Usage:
//   node tools/ci-report.js run <phase> -- <command...>   run a step, tee its output to <out>/<phase>.log, record exit code and seconds
//                                                          (always exits 0 so that later steps and the report still happen)
//   node tools/ci-report.js report                         read <out>/*, write report.json, report.md, report.txt; print the block to the
//                                                          log between the markers; append the markdown to $GITHUB_STEP_SUMMARY
//   node tools/ci-report.js gate                           exit 1 if a required phase (build, test) failed (the last step of the job)
//   node tools/ci-report.js verify <file>                  check a pasted/downloaded block: sha256 and size of the JSON against the END line
//   node tools/ci-report.js machine-start                  writes <out>/machine_start.json (free RAM, free disk, swap ... at the START of a job)
//   node tools/ci-report.js --self-test                   parser and checksum checks on built-in samples (no files needed)
// <out> is $BURITI_CI_OUT (default "ci-out").
// D158: the manual validate-real workflow also runs extra phases (real models, the converter, the reranker, system-certs, node
// tests, platform probes). Their logs are read here and become the sections `real_models`, `platform` and `extra_phases` of the SAME
// checksummed block; nothing else is printed in a second block. Files read besides <phase>.log and phases.tsv:
//   data.tsv  (one line per downloaded dataset or note: name TAB status TAB message; status = verified | skipped | failed | info)
// D159: `app-smoke.json` (tools/app-smoke.js: the release executable driven over its own API) becomes the section `app_smoke`; the
// accessibility and report-a-problem suites of tools/browser-check.js become `browsers.a11y` and `browsers.report`; the phase
// `qwen17_answer` (Qwen3-1.7B 8-bit loaded and asked a short prompt) is one more entry of `real_models.runs`.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { spawn, execFileSync } = require("child_process");
const MACHINE = require("./ci-machine.js");

const SCHEMA = "buriti-ci-report/1";
const BEGIN = "=== BURITI-CI-REPORT v1 BEGIN ===";
const SEP = "--- HUMAN SUMMARY (not part of the checksum) ---";
const END_RE = /^=== BURITI-CI-REPORT v1 END sha256=([0-9a-f]{64}) bytes=(\d+) ===$/;
const PHASES = ["build", "test", "neon", "machine", "gpu", "bench_kernels", "bench_kernels_mt", "bench_kernels_legacy", "bench_kernels_mt_legacy", "bench_repack"];
const REQUIRED = ["build", "test"];
// phases of validate-real that read a real model or file (what each one is, for the report)
const REAL_PHASES = {
  mlx_real_speed: "Qwen3-0.6B MLX 4-bit: load, greedy generation, speed (noisy)",
  mlx_real_ref: "Qwen3-0.6B MLX 4-bit against the bf16 reference and the Q4_K_M GGUF (errors, KL, token ids)",
  mlx8_requant: "Qwen3-0.6B MLX 8-bit -> Q8_0: requantization error against the bf16 weights (D154)",
  mlx8_ref: "Qwen3-0.6B MLX 8-bit (through Q8_0) against the bf16 reference and the Q4_K_M GGUF (D154)",
  mlx8_speed: "Qwen3-0.6B MLX 8-bit: load, greedy generation, speed (noisy)",
  mlx_paired: "Qwen3-0.6B MLX 4-bit and 8-bit in ONE process, interleaved, 5 rounds: prefill and generation of each and the ratio (ROADMAP 102; noisy runner, an indication only)",
  mlx_a71_qwen3_5_0_8b_4bit: "Qwen3.5 0.8B MLX 4-bit: the text part of the folder loads and answers one question",
  mlx_a71_ministral_3_3b_instruct_2512_4bit: "Ministral 3 3B MLX 4-bit: the text part of the folder loads and answers one question",
  mlx_a71_qwen3_5_4b_4bit: "Qwen3.5 4B MLX 4-bit: the text part of the folder loads and answers one question (value heads reordered)",
  gemma4_direct: "Gemma 3 1B MLX 4-bit against the Gemma 3 1B Q4_K_M GGUF, direct (D154)",
  gemma8_direct: "Gemma 3 1B MLX 8-bit against the Gemma 3 1B Q4_K_M GGUF, direct (D154)",
  gemma4_long: "Gemma 3 1B MLX 4-bit, prompt above the 512-token sliding window, last position (D154)",
  gemma8_long: "Gemma 3 1B MLX 8-bit, prompt above the 512-token sliding window, last position (D154)",
  gemma4_speed: "Gemma 3 1B MLX 4-bit: load, greedy generation, speed (noisy)",
  gemma4_ref: "Gemma 3 1B MLX 4-bit against its float parent and the GGUF (only when a float manifest exists)",
  gemma8_ref: "Gemma 3 1B MLX 8-bit against its float parent and the GGUF (only when a float manifest exists)",
  gemma_spm: "Gemma 3 1B SentencePiece tokenizer.json against the GGUF tokenizer (D154)",
  mistral_spm: "Mistral 7B v0.3 SentencePiece tokenizer.json against the GGUF tokenizer (D154; only when asked)",
  convert_real: "safetensors -> GGUF converter on the Qwen3-0.6B bf16 folder: BF16 and F16 files bit-identical to the loader (D151)",
  rerank_real: "Qwen3-Reranker 0.6B Q8_0 in the own engine: ranking, determinism, limits (D152; no llama.cpp comparison is possible here)",
  gguf_real_batch: "Qwen3-0.6B Q4_K_M GGUF in the own engine: batch prefill == token by token on real weights, greedy reply",
  qwen17_answer: "Qwen3-1.7B MLX 8-bit (1.8 GB, through Q8_0): load with the own engine and complete 'The capital of France is' (D159; asserts: full length, not degenerate, names Paris)",
  mlx_coder05_answer: "Qwen2.5-Coder-0.5B-Instruct-4bit (0.3 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_coder05_speed: "Qwen2.5-Coder-0.5B-Instruct-4bit: load, greedy generation, speed (noisy)",
  mlx_coder3_answer: "Qwen2.5-Coder-3B-Instruct-4bit: load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_coder3_speed: "Qwen2.5-Coder-3B-Instruct-4bit: load, greedy generation, speed (noisy)",
  mlx_gemma_dwq_answer: "gemma-3-1b-it-4bit-DWQ (0.7 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_gemma_dwq_speed: "gemma-3-1b-it-4bit-DWQ: load, greedy generation, speed (noisy)",
  mlx_g4qat_answer: "gemma-3-4b-it-qat-4bit (3.0 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_g4qat_speed: "gemma-3-4b-it-qat-4bit: load, greedy generation, speed (noisy)",
  mlx_phi4mini_answer: "Phi-4-mini-instruct-4bit (2.2 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_phi4mini_speed: "Phi-4-mini-instruct-4bit: load, greedy generation, speed (noisy)",
  mlx_smollm3_answer: "SmolLM3-3B-4bit (1.7 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_smollm3_speed: "SmolLM3-3B-4bit: load, greedy generation, speed (noisy)",
  mlx_g270_answer: "gemma-3-270m-it-4bit (0.2 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_g270_speed: "gemma-3-270m-it-4bit: load, greedy generation, speed (noisy)",
  mlx_g1qat_answer: "gemma-3-1b-it-qat-4bit (0.7 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_g1qat_speed: "gemma-3-1b-it-qat-4bit: load, greedy generation, speed (noisy)",
  mlx_minicpm_answer: "MiniCPM5-2B-mlx-4Bit (1.4 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_minicpm_speed: "MiniCPM5-2B-mlx-4Bit: load, greedy generation, speed (noisy)",
  mlx_phi35_answer: "Phi-3.5-mini-instruct-4bit (2.1 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_phi35_speed: "Phi-3.5-mini-instruct-4bit: load, greedy generation, speed (noisy)",
  mlx_q17dwq_answer: "Qwen3-1.7B-4bit-DWQ-053125 (1.0 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_q17dwq_speed: "Qwen3-1.7B-4bit-DWQ-053125: load, greedy generation, speed (noisy)",
  mlx_q4bdwq_answer: "Qwen3-4B-Instruct-2507-4bit-DWQ-2510 (2.3 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_q4bdwq_speed: "Qwen3-4B-Instruct-2507-4bit-DWQ-2510: load, greedy generation, speed (noisy)",
  mlx_q4bthink_answer: "Qwen3-4B-Thinking-2507-4bit (2.3 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_q4bthink_speed: "Qwen3-4B-Thinking-2507-4bit: load, greedy generation, speed (noisy)",
  mlx_q4b8_answer: "Qwen3-4B-Instruct-2507-8bit (4.3 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_q4b8_speed: "Qwen3-4B-Instruct-2507-8bit: load, greedy generation, speed (noisy)",
  mlx_q8bdwq_answer: "Qwen3-8B-4bit-DWQ (4.6 GB of weights): load with the own engine and complete 'The capital of France is' (asserts: full length, not degenerate, names Paris)",
  mlx_q8bdwq_speed: "Qwen3-8B-4bit-DWQ: load, greedy generation, speed (noisy)",
};
// other extra phases (not real models)
const EXTRA_PHASE_NAMES = {
  health_mac_check_aarch64: "type check of the macOS health readers (tools/verify-health) for Apple Silicon",
  health_mac_check_x86_64: "type check of the macOS health readers (tools/verify-health) for Intel Macs",
  health: "hardware health: one reading of this machine, which values it gives (tools/ci-health.js reading)",
  health_kill: "hardware health: the program killed in the middle of a prompt and started again tells what was running (tools/ci-health.js kill)",
  tray_mac_check_aarch64: "type check of the macOS menu bar code (tools/verify-tray-mac) for Apple Silicon",
  tray_mac_check_x86_64: "type check of the macOS menu bar code (tools/verify-tray-mac) for Intel Macs",
  platform_probe: "operating-system probes: battery, rename over an existing file, mmap, file mode, case sensitivity",
  build_release: "cargo build --release --locked: wall time of the release build (lto, codegen-units 1); the size of the executable is in app_smoke (D159)",
  app_smoke: "the release executable started on 127.0.0.1 and driven over its own HTTP API: page, settings, model download with SHA-256, own engine, chat, /v1, history file (D159)",
  syscerts_build: "cargo build --features system-certs (the operating-system certificate store)",
  syscerts_netcfg: "cargo test --features system-certs netcfg",
  node_selftest: "node tools/ci-report.js --self-test",
  cli_selftest: "python3 tools/ci-cli-pty.py --self-test: the pty driver against a fake line editor (m31: validate-cli)",
  cli_validate: "the release CLI driven through a pseudo-terminal with one tiny model (tools/ci-cli-pty.py; the result is the section cli)",
  node_tests: "node --test on the tools/*.test.js files present in this checkout",
  helpme_run: "the 'Help us' battery of the release program driven headless over its own routes (tools/ci-helpme.js; the result is the section helpme)",
  // D164: the llama.cpp comparison workflows (tools/ci-compare-run.js writes compare.json)
  compare: "own engine against the pinned llama.cpp (tokens, logits, interleaved speed); the result is the section comparison (which names the build)",
  build_unit: "the unit test executable built alone, before the program and the other tests (two big compilations never share the memory)",
  build_tests: "cargo test --locked --bin buriti --no-run: the test target, built once, that provides the ignored test dump_tokens (the token ids of the own tokenizer)",
  // a37: the manual perf-arm workflow (tools/ci-perf-arm.js writes perf_arm.json; the result is the section arm_perf)
  perf_arm: "ARM64 performance candidates against the pinned llama.cpp, A/B inside the job (tools/ci-perf-arm.js); the result is the section arm_perf",
  bench_kernels_vnni: "ignored test bench_kernels_vnni (x86-64: the repacked kernels with AVX2 and with VNNI, one thread; no rows when the processor has no VNNI)",
  bench_kernels_avx512: "ignored test bench_kernels_avx512 (x86-64: the repacked kernels and the attention with AVX2, VNNI and AVX-512, one thread; no rows when the processor has no AVX-512 VNNI)",
  bench_iq_vnni: "ignored test a77_iqv_bench (x86-64: the repacked IQ kernels with AVX2 and with AVX-VNNI / AVX-512 VNNI, 1, 8 and 32 activations, one thread; no rows when the processor has no VNNI)",
  bench_iq_repack_arm: "ignored test a77_iqn_bench_repack (ARM64: the plain NEON IQ kernels against the repacked layout with sdot and, with i8mm, smmla, 1, 8 and 32 activations, one thread; no rows without dotprod or through the instruction emulator)",
  bench_repack_base: "ignored test bench_repack with no experimental switch (the repacked sdot kernels, one thread; the base of the A/B in arm_perf)",
  bench_repack_cand: "ignored test bench_repack with BURITI_ARM_PREFETCH=2, BURITI_ARM_DECODE_ILP=1 and BURITI_M1_TILE=1 (the candidate kernels; compared with bench_repack_base in arm_perf)",
  bench_repack_prefetch2: "ignored test bench_repack with only BURITI_ARM_PREFETCH=2 (one switch of the candidate kernels; compared with bench_repack_base in arm_perf)",
  bench_repack_ilp: "ignored test bench_repack with only BURITI_ARM_DECODE_ILP=1 (one switch of the candidate kernels; compared with bench_repack_base in arm_perf)",
  bench_repack_tile: "ignored test bench_repack with only BURITI_M1_TILE=1 (one switch of the candidate kernels; compared with bench_repack_base in arm_perf)",
};
const NOT_COVERED = [
  "Speed against llama.cpp: the CI downloads and runs no third-party binary.",
  "Real models: nothing is downloaded, so every test that needs a .gguf or a real MLX model skips itself (or is not run).",
  "Real GPU: standard runners have none; only the adapters the program can list offline are printed (a software renderer is not a GPU).",
  "Real MLX models and Apple GPU/Metal speed.",
  "Anything about the interface in a browser, screen readers, or use by a person.",
  "Performance claims: the micro-benchmarks in this report come from one run on a shared, noisy machine.",
];
// What a run of the manual validate-real workflow still does not cover, whatever it printed (D158).
const NOT_COVERED_REAL = [
  "Speed against llama.cpp and any comparison of logits or token ids WITH llama.cpp as it runs: the CI downloads and runs no third-party binary. (Known-good GGUF files made by llama.cpp are used as DATA: that is the only llama.cpp reference here.)",
  "Any GPU: no Vulkan, Metal, DirectX or CUDA kernel ran; the standard runners have none. The CUDA check, when run, is static.",
  "Large models: only small Qwen3 (0.6B and 1.7B), Qwen2.5-Coder 0.5B, Gemma 3 1B, Qwen3-Reranker 0.6B and MLX Qwen3 4B and 8B (4B 8-bit and 8B on Linux only; and, only if asked, the Mistral v0.3 tokenizer); nothing above 8B, no Llama, Phi, MoE or StarCoder2 real file.",
  "The release-app smoke test uses ONE small model (the smallest native chat entry of the catalog), one answer of at most 8 tokens, the own engine only: no long conversation, no vision or audio, no MLX folder through the app, no llama.cpp engine, no GPU; the speed it prints is one noisy run.",
  "Screen readers, use by a person and visual judgement: the browser checks of validate-browsers (layout, names, keys, dialog focus, contrast of text and field borders, the report-a-problem dialog) are automatic probes in headless preinstalled browsers, not an accessibility audit. Contrast skips text over images or gradients, disabled controls and the focus ring; Safari's key-driven checks are informational.",
  "Windows, Android and iOS; Intel macOS.",
  "Performance claims: every timing here is one run on a shared, noisy virtual machine.",
];
const PERF_DISCLAIMER =
  "SHARED NOISY CI RUNNER, single run, not comparable with the paired method of the project and NOT to be used as a speed claim.";

const stripAnsi = (s) => s.replace(/\x1b\[[0-9;]*[A-Za-z]/g, "");
// the runner's home and work folders are not worth publishing: replace the user part of a path
const HOME_RE = new RegExp("/(?:ho" + "me|Us" + "ers)/[^/\\s]+", "g");
const WINHOME_RE = new RegExp("[A-Za-z]:\\\\(?:Us" + "ers)\\\\[^\\\\\\s]+", "g");
const scrub = (s) => s.replace(HOME_RE, "/~").replace(WINHOME_RE, "C:\\~");
const sha256 = (s) => crypto.createHash("sha256").update(s, "utf8").digest("hex");

// ---------- parsing of `cargo test` output
function parseCargoTest(text) {
  const lines = stripAnsi(text).split(/\r?\n/);
  const out = { binaries: [], tests: new Map(), failures: [], build_error: null, finished_build: null };
  let cur = null;
  let inFail = null; // { test, lines }
  const closeFail = () => {
    if (!inFail) return;
    let panic = "";
    for (let i = 0; i < inFail.lines.length; i++) {
      if (/panicked at/.test(inFail.lines[i])) {
        panic = inFail.lines[i].trim();
        if (/:\s*$/.test(panic)) {
          const nxt = inFail.lines.slice(i + 1).find((l) => l.trim());
          if (nxt) panic += " " + nxt.trim();
        }
        break;
      }
    }
    if (!panic) panic = (inFail.lines.find((l) => l.trim()) || "").trim();
    out.failures.push({ binary: inFail.binary, test: inFail.test, panic: scrub(panic).slice(0, 300) });
    inFail = null;
  };
  for (const raw of lines) {
    const l = raw;
    let m;
    if ((m = /^\s*Running (.+?)\s*$/.exec(l)) || (m = /^\s*(Doc-tests .+?)\s*$/.exec(l))) {
      closeFail();
      cur = { name: scrub(m[1].replace(/\\/g, "/")).replace(/\s*\(.*\)$/, ""), declared: null, completed: 0, result: null, abort: null };
      out.binaries.push(cur);
      continue;
    }
    if ((m = /^\s*Finished .* in (.+)$/.exec(l))) out.finished_build = m[1].trim();
    if (/^error(\[E\d+\])?: /.test(l) && !/^error: test failed/.test(l) && !/^error: \d+ target/.test(l) && !out.build_error) out.build_error = scrub(l.trim()).slice(0, 300);
    if (!cur) continue;
    if ((m = /^running (\d+) tests?$/.exec(l))) { cur.declared = +m[1]; continue; }
    if ((m = /^test (\S+) \.\.\. (ok|FAILED|ignored|bench)\b/.exec(l))) {
      const st = m[2] === "bench" ? "ok" : m[2];
      cur.completed++;
      out.tests.set(m[1], st);
      continue;
    }
    if ((m = /^---- (\S+) stdout ----$/.exec(l))) { closeFail(); inFail = { test: m[1], binary: cur.name, lines: [] }; continue; }
    if ((m = /^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out; finished in ([\d.]+)s/.exec(l))) {
      closeFail();
      cur.result = { status: m[1] === "ok" ? "ok" : "failed", passed: +m[2], failed: +m[3], ignored: +m[4], measured: +m[5], filtered_out: +m[6], seconds: +m[7] };
      continue;
    }
    if (/^failures:\s*$/.test(l)) { closeFail(); continue; }
    if ((m = /process didn't exit successfully/.exec(l)) || (m = /\((?:exit code|signal): [^)]*\)/.exec(l))) cur.abort = (cur.abort ? cur.abort + " " : "") + scrub(l.trim()).slice(0, 200);
    if (inFail) inFail.lines.push(l);
  }
  closeFail();
  for (const b of out.binaries) {
    b.status = b.result ? b.result.status : "no_result";
    if (!b.result && b.abort) b.status = "aborted";
  }
  return out;
}

// ---------- validation groups, by test name
const GROUPS = [
  ["neon", /neon/i, "NEON kernels (the emulator on x86; the real instructions and the runtime self-test on ARM64)"],
  ["q4_1", /q4_1/i, "Q4_1 kernels (MLX path)"],
  ["golden_gguf", /golden/i, "golden hashes: the GGUF path is unchanged"],
  ["batch_equals_sequential", /batch_equals/i, "batch prefill == token by token (strict)"],
  ["hfmodel", /^hfmodel::/, "safetensors / MLX-folder loader (hfmodel)"],
  ["mlx", /mlx/i, "MLX tests (catalog, folders, API, equivalence)"],
  // D158: groups of the code that only ever ran on Windows x86-64 before (D137, D151, D152, D153, D154)
  ["mxfp4", /mxfp4/i, "MXFP4 kernels, incl. the NEON kernel and its emulator (D153)"],
  ["mlx_8bit_q8_0", /8bit|requant|q8_0.*mlx|mlx.*q8_0/i, "MLX 8-bit through Q8_0 (D154)"],
  ["spm_tokenizers", /spm|gemma|mistral/i, "SentencePiece tokenizers, Gemma 3 and Mistral v0.3 (D154)"],
  ["converter", /convert/i, "safetensors -> GGUF converter, incl. atomic rename, cancel, refusals (D151)"],
  ["rerank", /rerank/i, "reranker: /v1/rerank, the scorer, the second stage of the document search (D152)"],
  ["netcfg", /netcfg/i, "proxy and certificate settings (D138)"],
  ["documents_watcher", /watch_tests|::watch::|battery/i, "documents watcher, incl. the Linux battery rule (D148)"],
];
const MODEL_TEST_RE = /real_model|real_gguf|needs_model|with_model|real_file/i;

function validations(tests, aborted) {
  const res = {};
  for (const [id, re, what] of GROUPS) {
    const names = [...tests.keys()].filter((n) => re.test(n));
    const cnt = { ok: 0, failed: 0, ignored: 0 };
    for (const n of names) cnt[tests.get(n) === "FAILED" ? "failed" : tests.get(n) === "ignored" ? "ignored" : "ok"]++;
    res[id] = {
      what,
      status: names.length === 0 ? "not run" : cnt.failed ? "FAILED" : cnt.ok ? "ok" : "ignored only",
      matched: names.length,
      ...cnt,
      incomplete_run: aborted && names.length > 0 ? true : undefined,
      names: names.slice(0, 80).map((n) => `${n} ${tests.get(n)}`),
    };
  }
  return res;
}

// ---------- the benchmarks, as printed by bench_kernels and bench_kernels_mt
// `suffix` is "" for the default kernels and "_legacy" for the run with BURITI_NEON_MODE=legacy (ARM64): the rows carry the test name
// `bench_kernels<suffix>` / `bench_kernels_mt<suffix>`, so the two sets never mix.
function parseBench(text, suffix = "") {
  const rows = [];
  for (const l of stripAnsi(text).split(/\r?\n/)) {
    let m;
    if ((m = /^(\w+): ([\d.]+) Gelem\/s, ([\d.]+) GB\/s \(1 thread\)/.exec(l))) {
      rows.push({ test: "bench_kernels" + suffix, format: m[1], variant: "1 activation", threads: 1, value: +m[2], unit: "Gelem/s" });
      rows.push({ test: "bench_kernels" + suffix, format: m[1], variant: "1 activation", threads: 1, value: +m[3], unit: "GB/s of weights" });
    } else if ((m = /^(\w+) x(\d+): ([\d.]+) Gmac\/s \(1 thread\)/.exec(l))) {
      rows.push({ test: "bench_kernels" + suffix, format: m[1], variant: `${m[2]} activations`, threads: 1, value: +m[3], unit: "Gmac/s" });
    } else if ((m = /^(\w+) x(\d+) com (\d+) thread\(s\): ([\d.]+) GMAC\/s no total \(([\d.]+) por thread\)/.exec(l))) {
      rows.push({ test: "bench_kernels_mt" + suffix, format: m[1], variant: `${m[2]} activations`, threads: +m[3], value: +m[4], unit: "Gmac/s total" });
      rows.push({ test: "bench_kernels_mt" + suffix, format: m[1], variant: `${m[2]} activations`, threads: +m[3], value: +m[5], unit: "Gmac/s per thread" });
    }
  }
  return rows;
}

// ---------- bench_kernels_vnni (a67): "vnni Q4_K: x8 AVX2 a, VNNI b Gmac/s (r x); x1 AVX2 c, VNNI d Gmac/s (r x)"; without the instruction the test says so and measures nothing
function parseBenchVnni(text) {
  const rows = [];
  for (const l of text.split(/\r?\n/)) {
    const m = /vnni (\S+): x8 AVX2 ([\d.]+), VNNI ([\d.]+) Gmac\/s \([\d.]+x\); x1 AVX2 ([\d.]+), VNNI ([\d.]+) Gmac\/s/.exec(l);
    if (!m) continue;
    const row = (variant, v) => rows.push({ test: "bench_kernels_vnni", format: m[1], variant, threads: 1, value: +v, unit: "Gmac/s" });
    row("8 activations, AVX2", m[2]);
    row("8 activations, VNNI", m[3]);
    row("1 activation, AVX2", m[4]);
    row("1 activation, VNNI", m[5]);
  }
  return rows;
}

// ---------- bench_kernels_avx512 (a68): "avx512 Q4K: x8 AVX2 a, VNNI b, AVX512 c Gmac/s (r x of VNNI); x1 AVX2 d, VNNI e, AVX512 f Gmac/s (r x of VNNI)" and
// "avx512 attention hd64: block AVX2 a, AVX512 b Gmac/s (r x)"; without the instructions the test says so and measures nothing
function parseBenchAvx512(text) {
  const rows = [];
  const row = (format, variant, v) => rows.push({ test: "bench_kernels_avx512", format, variant, threads: 1, value: +v, unit: "Gmac/s" });
  for (const l of text.split(/\r?\n/)) {
    let m = /avx512 (\S+): x8 AVX2 ([\d.]+), VNNI ([\d.]+), AVX512 ([\d.]+) Gmac\/s \([\d.]+x of VNNI\); x1 AVX2 ([\d.]+), VNNI ([\d.]+), AVX512 ([\d.]+) Gmac\/s/.exec(l);
    if (m) {
      ["AVX2", "VNNI", "AVX-512"].forEach((n, i) => row(m[1], "8 activations, " + n, m[2 + i]));
      ["AVX2", "VNNI", "AVX-512"].forEach((n, i) => row(m[1], "1 activation, " + n, m[5 + i]));
    } else if ((m = /avx512 attention (hd\d+): block AVX2 ([\d.]+), AVX512 ([\d.]+) Gmac\/s \([\d.]+x\)/.exec(l))) {
      row("attention " + m[1], "block, AVX2", m[2]);
      row("attention " + m[1], "block, AVX-512", m[3]);
    }
  }
  return rows;
}

// ---------- bench_iq_vnni (a77): the ignored test native::repack_iq_vnni::tests::a77_iqv_bench (x86-64 leg). One line per format and per real kernel
// of the processor: "iqv IQ4XS Vex: x1 AVX2 a, VNNI b Gmac/s (r x); x8 AVX2 c, VNNI d Gmac/s (r x); x32 AVX2 e, VNNI f Gmac/s (r x)". The AVX2
// figures of a format are the same measurement on every line of that format, so they become rows once. Without the instructions the test
// prints "iqv: this processor has no VNNI, nothing to measure" and there are no rows.
const IQV_KERNELS = { Vex: "AVX-VNNI", Evex: "AVX-512 VNNI 256-bit", Z512: "AVX-512 VNNI 512-bit" };
function parseBenchIqVnni(text) {
  const rows = [], seen = new Set();
  const row = (format, variant, v) => rows.push({ test: "bench_iq_vnni", format, variant, threads: 1, value: +v, unit: "Gmac/s" });
  const acts = ["1 activation", "8 activations", "32 activations"];
  for (const l of stripAnsi(text).split(/\r?\n/)) {
    const m = /^iqv (\w+) (\w+): x1 AVX2 ([\d.]+), VNNI ([\d.]+) Gmac\/s \([\d.]+x\); x8 AVX2 ([\d.]+), VNNI ([\d.]+) Gmac\/s \([\d.]+x\); x32 AVX2 ([\d.]+), VNNI ([\d.]+) Gmac\/s \([\d.]+x\)\s*$/.exec(l);
    if (!m) continue;
    if (!seen.has(m[1])) { seen.add(m[1]); acts.forEach((a, i) => row(m[1], a + ", AVX2", m[3 + 2 * i])); }
    acts.forEach((a, i) => row(m[1], a + ", " + (IQV_KERNELS[m[2]] || m[2]), m[4 + 2 * i]));
  }
  return rows;
}

// ---------- bench_iq_repack_arm (a77): the ignored test native::kernels::neon::neon_repack_iq::tests::a77_iqn_bench_repack (ARM64 legs).
// Header "a77_iqn_bench_repack (ARM64): ns per product (...)" or "a77_iqn_bench_repack (EMULATED, not a speed): ...", a column line, then one
// line per format and n: "<fmt> <n> <plain ns> <repacked sdot ns> <ratio> <repacked smmla ns> <ratio>" (the last two are "-" without i8mm
// and for n = 1). Without dotprod: "a77_iqn_bench_repack: no dotprod on this CPU, nothing to measure".
// RULE: a table line is a row ONLY after the ARM64 header. After the EMULATED header (any machine that is not ARM64) the lines are counted
// and shown as a note, never as a measurement; a table line with no header before it is not a row either.
function parseBenchIqRepackArm(text) {
  const rows = [], emulated = [];
  let header = null, noDotprod = false;
  const row = (format, n, label, v, unit) => rows.push({ test: "bench_iq_repack_arm", format, variant: "x" + n + " " + label, threads: 1, value: +v, unit });
  for (const l of stripAnsi(text).split(/\r?\n/)) {
    if (/^a77_iqn_bench_repack: no dotprod on this CPU/.test(l)) { noDotprod = true; continue; }
    const h = /^a77_iqn_bench_repack \(([^)]*)\):/.exec(l);
    if (h) { header = h[1] === "ARM64" ? "real" : "emulated"; continue; }
    const m = /^(\w+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(?:([\d.]+)\s+([\d.]+)|-\s+-)\s*$/.exec(l);
    if (!m) continue;
    if (header !== "real") { if (header === "emulated") emulated.push(l.trim()); continue; }
    row(m[1], m[2], "plain sdot", m[3], "ns per product");
    row(m[1], m[2], "repacked sdot", m[4], "ns per product");
    row(m[1], m[2], "repacked sdot", m[5], "x of plain sdot");
    if (m[6] !== undefined) {
      row(m[1], m[2], "repacked smmla", m[6], "ns per product");
      row(m[1], m[2], "repacked smmla", m[7], "x of plain sdot");
    }
  }
  return { rows, emulated, no_dotprod: noDotprod };
}

// ---------- bench_repack (D223 item 6): the ignored test native::kernels::neon_repack::tests::bench_repack (ARM64 job)
// Lines: "<fmt> x<n> <label>: <v> Gmac/s <ratio>x of plain sdot" (label = plain sdot | plain legacy vmull | repacked sdot | repacked smmla),
// "<fmt> x<n> <label>: skipped (...)", and a header "bench_repack: REAL ARM64 INSTRUCTIONS ..." or "bench_repack: EMULATED INSTRUCTIONS ...".
// RULE: a line carrying "[EMULATED, not speed]", or any line after an EMULATED header, is NEVER a speed row: it is only counted and shown as a note.
function parseBenchRepack(text) {
  const rows = [], skipped = [], emulated = [];
  let headerEmulated = false;
  for (const l of stripAnsi(text).split(/\r?\n/)) {
    if (/^bench_repack: EMULATED/.test(l)) { headerEmulated = true; continue; }
    const m = /^(\w+) x(\d+) (plain sdot|plain legacy vmull|repacked sdot|repacked smmla|batched sdot a69|plain decode a69): (.*)$/.exec(l);
    if (!m) continue;
    const rest = m[4];
    if (headerEmulated || /\[EMULATED, not speed\]/.test(l)) { emulated.push(l.trim()); continue; }
    if (/^skipped/.test(rest)) { skipped.push(m[1] + " x" + m[2] + " " + m[3] + ": " + rest); continue; }
    const v = /^([\d.]+) Gmac\/s(?: ([\d.]+)x of plain sdot)?\s*$/.exec(rest);
    if (!v) continue;
    const variant = "x" + m[2] + " " + m[3];
    rows.push({ test: "bench_repack", format: m[1], variant, threads: 1, value: +v[1], unit: "Gmac/s" });
    if (v[2] !== undefined) rows.push({ test: "bench_repack", format: m[1], variant, threads: 1, value: +v[2], unit: "x of plain sdot" });
  }
  return { rows, skipped, emulated };
}

function markerJson(text, marker) {
  for (const l of stripAnsi(text).split(/\r?\n/)) {
    const i = l.indexOf(marker + " ");
    if (i >= 0) { try { return JSON.parse(l.slice(i + marker.length + 1)); } catch (_) { return { error: "unreadable JSON after " + marker }; } }
  }
  return null;
}

// ---------- the real-model phases of validate-real (D158). Everything the real tests print that D137/D145/D151-D154 need.
const STATS_RE = /^(.+?): positions=(\d+) mean\|dlp\|\(top10\)=([\d.]+) max\|dlp\|=([\d.]+) KL=([\d.-]+) top1=(\d+)\/(\d+) \(([\d.]+)%\) top10_overlap=([\d.]+)%/;
const SKIP_RE = /not set: skipped|!= 1: skipped|not set \/ missing|reranker test model absent/;
const cut = (l, n = 300) => scrub(l.trim()).slice(0, n);
function parseRealLog(text) {
  const out = { stats: [], ratios: [], token_ids: [], speed_noisy: [], greedy: [], requant: [], spm: [], long_prompt: [], convert: [], rerank_scores: [], engine_checks: [], answer: [], other: [], pos_lines: 0, skipped_silently: false };
  for (const raw of stripAnsi(text).split(/\r?\n/)) {
    // libtest with one thread prints "test x ... " without a newline, so the first line a test prints is glued to it: take the prefix off
    const l = raw.trim().replace(/^test \S+ \.\.\. (?!(?:ok|FAILED|ignored)\b)/, "");
    let m;
    if (!l) continue;
    if (SKIP_RE.test(l)) { out.skipped_silently = true; out.other.push(cut(l)); continue; }
    if (/^POS /.test(l)) { out.pos_lines++; continue; }
    if ((m = STATS_RE.exec(l))) {
      out.stats.push({ label: m[1], positions: +m[2], mean_abs_dlogprob_top10: +m[3], max_abs_dlogprob: +m[4], kl: +m[5], top1: m[6] + "/" + m[7], top1_pct: +m[8], top10_overlap_pct: +m[9] });
      continue;
    }
    if ((m = /^RATIO of errors (.+?): mean\|dlp\| ([\d.]+)x, KL ([\d.]+)x/.exec(l))) { out.ratios.push({ pair: m[1], mean_abs_ratio: +m[2], kl_ratio: +m[3] }); continue; }
    if (/^TOKEN IDS vs GGUF tokenizer:/.test(l)) { out.token_ids.push(cut(l)); continue; }
    // unanchored: libtest prints "test x ... " without a newline in front of our line on some runs (x64 job of 2026-12-21)
    if ((m = /(?:^|\s)LOAD ([\d.]+)s/.exec(l))) { out.load_seconds_noisy = +m[1]; continue; }
    if ((m = /^RSS before load (\d+) MiB, after load (\d+) MiB/.exec(l))) { out.rss_mib = { before: +m[1], after: +m[2] }; continue; }
    if ((m = /^SPEED round (\d+): prefill (\d+) tok in ([\d.]+)s = ([\d.]+) tok\/s; generation (\d+) tok in ([\d.]+)s = ([\d.]+) tok\/s/.exec(l))) {
      out.speed_noisy.push({ round: +m[1], prefill_tokens: +m[2], prefill_tok_s: +m[4], generation_tokens: +m[5], generation_tok_s: +m[7] });
      continue;
    }
    if (/(?:^|\s)PAIRED /.test(l)) { out.other.push(cut(l.replace(/^.*?PAIRED /, "PAIRED "))); continue; }
    if (/^GREEDY (text|float text|text0)/.test(l)) { out.greedy.push(cut(l)); continue; }
    if (/^(8-bit weights over|e_src |e_req |e_tot |e_req \/ e_src)/.test(l)) { out.requant.push(cut(l)); continue; }
    if ((m = /^SPM tokenizer vs GGUF: (\d+) texts, (\d+) chat prompts, (\d+) differences/.exec(l))) { out.spm.push({ texts: +m[1], chat_prompts: +m[2], differences: +m[3] }); continue; }
    if (/^tokenizer\.ggml\.(tokens|token_type): \d+ entries differ/.test(l) || /^(IDS|CHAT IDS) DIFFER/.test(l) || /^tokenizer\.ggml\.(bos|eos|add_)/.test(l)) { out.spm.push(cut(l)); continue; }
    if ((m = /: (\d+) prompt tokens, top1 id (\d+) = (.*)$/.exec(l))) { out.long_prompt.push({ prompt_tokens: +m[1], top1_id: +m[2], top1_text: cut(m[3], 60) }); continue; }
    if (/^\w+: \d+ bytes in .+, tensors \d+/.test(l) || /^token ids equal the reference GGUF/.test(l) || /logits and KV bytes bit-identical to the loader/.test(l)) { out.convert.push(cut(l)); continue; }
    if (/^scores (EN|PT):/.test(l)) { out.rerank_scores.push(cut(l)); continue; }
    // D159, mlx_real_model_answers_a_short_prompt: the completion (a 40-character excerpt only) and its two checks
    if ((m = /^ANSWER (\d+) prompt tokens, (\d+) generated, (\d+) distinct, ([\d.]+)s \(noisy\): (.*)$/.exec(l))) { out.answer.push({ prompt_tokens: +m[1], generated: +m[2], distinct_tokens: +m[3], seconds_noisy: +m[4], excerpt_40_chars: cut(m[5], 60) }); continue; }
    if ((m = /^ANSWER check: contains Paris (true|false), distinct tokens (\d+)/.exec(l))) { out.answer.push({ contains_paris: m[1] === "true", distinct_tokens: +m[2] }); continue; }
    if (/^loaded in \d+ s, \d+ layers/.test(l) || /^batch == token by token over/.test(l) || /^greedy reply \(/.test(l)) { out.engine_checks.push(cut(l)); continue; }
  }
  for (const k of ["stats", "other"]) out[k] = out[k].slice(0, 80);
  return out;
}

// ---------- the release-app smoke test (tools/app-smoke.js writes <out>/app-smoke.json) (D159)
const DOCUMENTED_RELEASE_MIB = 32; // what the project documents for the release executable
function readAppSmoke(dir, phases) {
  const text = readOpt(dir, "app-smoke.json");
  const ph = (n) => (phases[n] ? { status: phases[n].exit_code === 0 ? "ok" : "failed", exit_code: phases[n].exit_code, seconds: phases[n].seconds } : { status: "not run" });
  const out = {
    status: text != null ? "measured" : phases.app_smoke || phases.build_release ? "no result file" : "not run",
    note: "Only the manual validate-real workflow fills this: the RELEASE executable on 127.0.0.1 with a temporary data folder, driven over its own HTTP API. The token and the API key are redacted. Timings and the answer speed are one run on a shared noisy runner, NOT a speed claim.",
    release_build: { ...ph("build_release"), what: "cargo build --release --locked (lto = true, codegen-units = 1, strip, panic = abort)" },
    smoke_phase: ph("app_smoke"),
  };
  if (text == null) return out;
  let j;
  try { j = JSON.parse(text); } catch (_) { return { ...out, status: "unreadable" }; }
  out.platform = j.platform;
  out.arch = j.arch;
  out.binary = j.binary ? { ...j.binary, documented_mib: DOCUMENTED_RELEASE_MIB, last_measurement: "12.7 MB on Windows on 2026-11-29; 32.1 to 37.1 MiB on macOS ARM64, Linux ARM64 and Linux x86-64 on 2026-12-21 (0.8.9); 35.1, 37.1 and 40.6 MiB on the same three on 2026-12-22 (the 0.8.9 follow-up commit, validate-network), 36.8 and 39.9 MiB for the Windows ARM64 and x64 files of the latest release" } : null;
  out.startup_ms = j.startup_ms;
  out.model = j.model;
  out.timings_noisy = j.timings_noisy;
  out.chat = j.chat;
  out.v1 = j.v1;
  out.history = j.history;
  out.engine_log_lines = (j.engine_log || []).map((l) => cut(l, 240));
  out.summary = j.summary;
  out.steps = (j.steps || []).slice(0, 60).map((s) => ({ name: s.name, result: s.ok === true ? "pass" : s.ok === false ? "FAIL" : "skipped", ms: s.ms, detail: s.detail === undefined ? undefined : cut(String(s.detail), 300) }));
  out.notes = j.notes || [];
  return out;
}

function parseTsv(t) {
  const rows = [];
  for (const l of (t || "").split(/\r?\n/)) {
    const p = l.split("\t");
    if (p.length >= 2 && p[0]) rows.push({ name: p[0], status: p[1], message: cut(p.slice(2).join(" "), 400) });
  }
  return rows;
}

// "node --test": the default reporter prints "ℹ tests 5", the tap reporter "# tests 5"
function parseNodeTests(text) {
  const t = stripAnsi(text || "");
  // the LAST match: newer node versions (24) print per-file summaries before the final one (the x64 job of 2026-12-21 got "tests 1")
  const get = (k) => { const all = [...t.matchAll(new RegExp("^(?:\\u2139|#)\\s*" + k + "\\s+(\\d+)", "gm"))]; return all.length ? +all[all.length - 1][1] : null; };
  const r = { tests: get("tests"), pass: get("pass"), fail: get("fail"), skipped: get("skipped") };
  r.parsed = r.tests !== null && r.pass !== null && r.fail !== null;
  return r;
}

// ---------- browser checks (tools/browser-check.js writes <out>/browser-<name>.json) (D158)
// per suite: passed, failed, and how many of the failures are informational (Safari's key-driven checks, D159)
function bySuite(checks) {
  const r = {};
  for (const c of checks) {
    const s = (r[c.suite] = r[c.suite] || { passed: 0, failed: 0, failed_informational: 0 });
    if (c.ok) s.passed++;
    else { s.failed++; if (c.informational) s.failed_informational++; }
  }
  return r;
}
// the sections `browsers.a11y` and `browsers.report`: one digest per browser that ran the suite (D159)
function suiteDigest(results, suite) {
  const rows = [];
  for (const b of results) {
    if (!b.browser) continue;
    const cs = (b.checks || []).filter((c) => c.suite === suite);
    if (!cs.length) { rows.push({ browser: b.browser, version: b.version || null, ran: false, why: "no " + suite + " check ran (suite not selected, or the program or the browser did not start; see could_not)" }); continue; }
    const d = {
      browser: b.browser, version: b.version || null, ran: true, checks: cs.length,
      passed: cs.filter((c) => c.ok).length, failed: cs.filter((c) => !c.ok).length, failed_informational: cs.filter((c) => !c.ok && c.informational).length,
      failed_checks: cs.filter((c) => !c.ok).slice(0, 60).map((c) => ({ name: c.name, detail: c.detail ? cut(c.detail, 300) : undefined, informational: c.informational || undefined })),
    };
    if (suite === "a11y" && b.a11y_detail) {
      const a = b.a11y_detail;
      const rowsC = a.contrast || [];
      d.contrast = {
        rows: rowsC.length,
        rows_with_low_text: rowsC.filter((r) => r.text_low_count > 0).map((r) => ({ theme: r.theme, tab: r.tab, count: r.text_low_count, examples: (r.text_low || []).slice(0, 4).map((x) => cut(x, 120)) })),
        rows_with_low_border: rowsC.filter((r) => (r.border_low || []).length).map((r) => ({ theme: r.theme, tab: r.tab, examples: r.border_low.slice(0, 4) })),
        text_elements_examined: rowsC.reduce((n, r) => n + (r.examined_text || 0), 0),
        fields_examined: rowsC.reduce((n, r) => n + (r.examined_fields || 0), 0),
      };
      d.planted_bug_proof = a.planted || null;
      d.dialog_focus_after_close = (a.dialogs || []).map((x) => x.label + ": #" + x.focus_after_close + (x.focus_after_close === x.expected ? "" : " (expected #" + x.expected + ")"));
      d.subtabs = a.subtabs || [];
      d.notes = a.notes || [];
    }
    if (suite === "report" && b.report_detail) {
      d.facts = b.report_detail.facts || {};
      d.notes = b.report_detail.notes || [];
    }
    rows.push(d);
  }
  return rows;
}
function readBrowsers(dir) {
  const out = [];
  let files = [];
  try { files = fs.readdirSync(dir).filter((f) => /^browser-[a-z]+\.json$/.test(f)).sort(); } catch (_) {}
  for (const f of files) {
    let j;
    try { j = JSON.parse(fs.readFileSync(path.join(dir, f), "utf8")); } catch (_) { out.push({ file: f, status: "unreadable" }); continue; }
    const bad = (r) => r.over || r.error || (r.noName && r.noName.length) || (r.raw && (Array.isArray(r.raw) ? r.raw.length : r.raw)) || (r.broken && r.broken.length) || (r.errors && r.errors.length);
    out.push({
      browser: j.browser, version: j.version, platform: j.platform, arch: j.arch, backend: j.backend, capabilities: j.capabilities,
      summary: j.summary,
      checks: (j.checks || []).slice(0, 400),
      by_suite: bySuite(j.checks || []),
      a11y_detail: j.a11y || null,
      report_detail: j.report || null,
      layout_rows_total: (j.layout || []).length,
      layout_problem_rows: (j.layout || []).filter(bad).slice(0, 80).map((r) => JSON.parse(JSON.stringify(r, (k, v) => (typeof v === "string" ? scrub(v).slice(0, 200) : v)))),
      screenshots: (j.screenshots || []).slice(0, 300),
      could_not: (j.could_not || []).map((x) => cut(x, 400)),
      notes: j.notes || [],
    });
  }
  return out;
}

// ---------- the report
// the last non-empty lines of a log, at most 240 characters each, with the home folders removed and any session token or API key redacted
function failureTail(text, n = 8) {
  if (!text) return [];
  const lines = stripAnsi(text).split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  // the panic message (and the line after it) is usually far above the last lines: keep it, or the reason is lost
  const keep = new Set();
  lines.forEach((l, i) => { if (/panicked at/.test(l)) { keep.add(i); if (i + 1 < lines.length) keep.add(i + 1); } });
  const tail = lines.map((l, i) => [l, i]).filter(([, i]) => keep.has(i) && i < lines.length - n).slice(0, 4).map(([l]) => l);
  return tail.concat(lines.slice(-n))
    .map((l) => scrub(l).replace(/(token=|X-Buriti-Token:?\s*|Bearer\s+|api[-_]?key[=:]\s*)[A-Za-z0-9._~+\/=-]{8,}/gi, "$1<redacted>").slice(0, 240));
}
const readOpt = (dir, f) => { try { return fs.readFileSync(path.join(dir, f), "utf8"); } catch (_) { return null; } };

function readPhases(dir) {
  const t = readOpt(dir, "phases.tsv") || "";
  const res = {};
  for (const l of t.split(/\r?\n/)) {
    const p = l.split("\t");
    if (p.length >= 3 && p[0]) res[p[0]] = { exit_code: +p[1], seconds: +p[2] };
  }
  return res;
}

// The readers of the machine facts (ci-machine.js); `deps` lets a test hand in fake ones.
function machineNow() {
  const readFile = (p) => { try { return fs.readFileSync(p, "utf8"); } catch (_) { return null; } };
  const run = (cmd, args) => { try { return execFileSync(cmd, args, { encoding: "utf8", timeout: 10000, stdio: ["ignore", "pipe", "ignore"] }); } catch (_) { return null; } };
  // a47: free disk of the work folder (fs.statfsSync, Node 18.15+; null where it does not exist) and free RAM, for the "facts" of the machine block
  const freeDiskBytes = (p) => { try { const s = fs.statfsSync(p); return Number(s.bavail) * Number(s.bsize); } catch (_) { return null; } };
  return { platform: process.platform, arch: process.arch, cpus: os.cpus() || [], totalmem: os.totalmem(), freemem: os.freemem(), freeDiskBytes, cwd: process.cwd(), readFile, run };
}

/** `node tools/ci-report.js machine-start`: writes <out>/machine_start.json with the extra machine facts as they are NOW. A workflow runs it as one of its
 *  first steps, so that the report can say what the machine looked like at the START of the job (free RAM and free disk change during a build). */
function cmdMachineStart(outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const facts = MACHINE.collectExtraFacts(machineNow());
  fs.writeFileSync(path.join(outDir, "machine_start.json"), JSON.stringify({ schema: "buriti-machine-start/1", measured_at: new Date().toISOString(), facts }, null, 1) + "\n");
  console.log("[ci-report] machine facts at the start written to " + path.join(outDir, "machine_start.json"));
}
/** The facts for the report: the file written at the start of the job when it exists and is sound (`measured_when: "job start"`), else the
 *  facts as they are when the report is built (`measured_when: "report time"`; free RAM and disk then describe the END of the job). */
function machineFacts(dir, machineDeps) {
  const now = MACHINE.collectExtraFacts(machineDeps);
  const t = readOpt(dir, "machine_start.json");
  if (t != null) {
    try {
      const j = JSON.parse(t);
      if (j && j.schema === "buriti-machine-start/1" && j.facts && typeof j.facts === "object") {
        const facts = {};
        for (const k of Object.keys(now)) facts[k] = typeof j.facts[k] === "number" || typeof j.facts[k] === "boolean" ? j.facts[k] : null;
        // the rest of the facts do not change during a job: where the start file lacks one, take it from now
        for (const k of Object.keys(now)) if (facts[k] === null && !/^(free_|swap_)/.test(k)) facts[k] = now[k];
        return { measured_when: "job start", measured_at: String(j.measured_at || "").slice(0, 40) || null, ...facts, free_ram_bytes_at_report: now.free_ram_bytes, free_disk_bytes_at_report: now.free_disk_bytes };
      }
    } catch (_) {}
  }
  return { measured_when: "report time", measured_at: null, ...now };
}

/** The inputs of a workflow_dispatch run, read from the event file the runner gives (GITHUB_EVENT_PATH): the options that were ticked or typed. Only plain
 *  values of at most 200 characters, at most 60 keys, a key that looks like a secret is shown as "(hidden)". null when it was not a manual start. */
function dispatchInputs(e) {
  if (!e || !e.GITHUB_EVENT_PATH || e.GITHUB_EVENT_NAME !== "workflow_dispatch") return null;
  try {
    const st = fs.statSync(e.GITHUB_EVENT_PATH);
    if (!st.isFile() || st.size > (1 << 20)) return null;
    const ev = JSON.parse(fs.readFileSync(e.GITHUB_EVENT_PATH, "utf8"));
    const src = ev && typeof ev.inputs === "object" && ev.inputs ? ev.inputs : {};
    const out = {};
    for (const k of Object.keys(src).slice(0, 60)) {
      if (!/^[A-Za-z0-9_-]{1,64}$/.test(k)) continue;
      const v = src[k];
      if (/token|secret|password|passwd|credential|apikey|api_key/i.test(k)) { out[k] = "(hidden)"; continue; }
      if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") out[k] = String(v).slice(0, 200).replace(/[\r\n`]/g, " ");
    }
    return out;
  } catch (_) { return null; }
}

/** The `NEON CHECK FAILED` lines of a test log, each once. A test whose name holds `the_guard_of_the_tests_reports` provokes the check on purpose
 *  (native::vmath::neon_attn): its line is in every log and is no finding, so exactly the lines that name such a test are left out. */
const PROVOKED_NEON_CHECK = /NEON CHECK FAILED in '[^'\r\n]*the_guard_of_the_tests_reports[^'\r\n]*'/;
function neonChecksFailed(testLog) {
  const all = (testLog || "").match(/NEON CHECK FAILED in [^\r\n]{0,260}/g) || [];
  return [...new Set(all)].filter((l) => !PROVOKED_NEON_CHECK.test(l)).slice(0, 12);
}

function buildReport(dir, env = process.env, machineDeps = machineNow()) {
  const phases = readPhases(dir);
  const phaseStatus = {};
  const known = new Set(PHASES);
  for (const p of Object.keys(phases)) if (!known.has(p)) known.add(p); // extra phases of validate-real, in order of appearance
  const phaseOrder = [...PHASES, ...[...known].filter((p) => !PHASES.includes(p))];
  for (const p of phaseOrder) phaseStatus[p] = phases[p] ? { status: phases[p].exit_code === 0 ? "ok" : "failed", ...phases[p] } : { status: "not run" };
  // why a phase failed: the last lines of its own log (paths of the user removed, tokens redacted). Without this the report said only
  // "failed, exit 1" for a compare job that died after one second and the cause needed another round (2026-12-07).
  for (const p of phaseOrder) if (phases[p] && phases[p].exit_code !== 0 && phases[p].exit_code != null) { const t = failureTail(readOpt(dir, p + ".log")); if (t.length) phaseStatus[p].log_tail = t; }
  for (const p of phaseOrder) if (!PHASES.includes(p) && phases[p]) phaseStatus[p].what = REAL_PHASES[p] || EXTRA_PHASE_NAMES[p] || require("./ci-models.js").phaseWhat(p) || "(extra phase)";

  const testLog = readOpt(dir, "test.log");
  const main = testLog != null ? parseCargoTest(testLog) : null;
  const neonLog = readOpt(dir, "neon.log");
  const neon = neonLog != null ? parseCargoTest(neonLog) : null;
  const buildLog = readOpt(dir, "build.log");
  const build = buildLog != null ? parseCargoTest(buildLog) : null;

  const sum = { passed: 0, failed: 0, ignored: 0, filtered_out: 0, seconds: 0 };
  let aborted = false;
  const binaries = [];
  if (main) {
    for (const b of main.binaries) {
      if (b.status === "aborted" || b.status === "no_result") aborted = true;
      if (b.result) for (const k of Object.keys(sum)) sum[k] += b.result[k === "seconds" ? "seconds" : k] || 0;
      binaries.push({ name: b.name, status: b.status, declared: b.declared, completed_lines: b.completed, ...(b.result || {}), abort: b.abort || undefined });
    }
  }
  const tests = {
    status: main ? "measured" : "not run",
    note: "Counts come from the `test result:` line of each binary. A binary with no such line did not finish (crash or timeout).",
    run_aborted: aborted,
    totals: main ? sum : null,
    binaries,
    failures: main ? main.failures.slice(0, 200) : [],
    passed_but_need_a_model_file: main
      ? [...main.tests].filter(([n, s]) => s === "ok" && MODEL_TEST_RE.test(n)).map(([n]) => n).slice(0, 100)
      : [],
    // a failed check of the NEON attention (macOS) changes no test in the test build, so it is only seen here
    neon_checks_failed: neonChecksFailed(testLog),
    model_file_note: "Inferred from the test NAME only: a passing test of this kind has skipped itself in CI, because no model file exists there. The log of a passing test does not say so.",
  };

  const vtests = new Map(main ? main.tests : []);
  if (neon) for (const [k, v] of neon.tests) if (!vtests.has(k)) vtests.set(k, v);
  const val = validations(vtests, aborted);

  const bench = [];
  for (const [suffix, f] of [["", "bench_kernels.log"], ["", "bench_kernels_mt.log"], ["_legacy", "bench_kernels_legacy.log"], ["_legacy", "bench_kernels_mt_legacy.log"]]) {
    const t = readOpt(dir, f);
    if (t != null) bench.push(...parseBench(t, suffix));
  }
  const brText = readOpt(dir, "bench_repack.log");
  const br = brText != null ? parseBenchRepack(brText) : { rows: [], skipped: [], emulated: [] };
  bench.push(...br.rows);
  const vnText = readOpt(dir, "bench_kernels_vnni.log");
  if (vnText != null) bench.push(...parseBenchVnni(vnText));
  const wideText = readOpt(dir, "bench_kernels_avx512.log");
  if (wideText != null) bench.push(...parseBenchAvx512(wideText));
  const iqvText = readOpt(dir, "bench_iq_vnni.log");
  if (iqvText != null) bench.push(...parseBenchIqVnni(iqvText));
  const iqnText = readOpt(dir, "bench_iq_repack_arm.log");
  const iqn = iqnText != null ? parseBenchIqRepackArm(iqnText) : { rows: [], emulated: [], no_dotprod: false };
  bench.push(...iqn.rows);

  // ---- real models, data downloads, platform probes (only when the extra phases ran)
  const dataRows = parseTsv(readOpt(dir, "data.tsv"));
  const realRuns = [];
  for (const p of Object.keys(REAL_PHASES)) {
    const lg = readOpt(dir, p + ".log");
    if (lg == null && !phases[p]) continue;
    const parsed = lg != null ? parseCargoTest(lg) : null;
    const real = lg != null ? parseRealLog(lg) : null;
    const tl = parsed ? [...parsed.tests].map(([name, st]) => ({ name, status: st })) : [];
    const res = parsed && parsed.binaries.length ? parsed.binaries.map((b) => b.result).filter(Boolean) : [];
    realRuns.push({
      phase: p,
      what: REAL_PHASES[p],
      status: phases[p] ? (phases[p].exit_code === 0 ? "ok" : "failed") : "not run",
      exit_code: phases[p] ? phases[p].exit_code : null,
      seconds: phases[p] ? phases[p].seconds : null,
      tests: tl,
      test_counts: res.length ? { passed: res.reduce((a, b) => a + b.passed, 0), failed: res.reduce((a, b) => a + b.failed, 0), ignored: res.reduce((a, b) => a + b.ignored, 0) } : null,
      // the ignored tests return silently when their input is missing: a test that says "ok" and printed a skip line did NOT check anything
      did_not_check_anything: real ? real.skipped_silently || (real.stats.length === 0 && real.requant.length === 0 && real.spm.length === 0 && real.convert.length === 0 && real.rerank_scores.length === 0 && real.engine_checks.length === 0 && real.answer.length === 0 && real.long_prompt.length === 0 && real.speed_noisy.length === 0 && real.other.length === 0) : undefined,
      failures: parsed ? parsed.failures.slice(0, 20) : [],
      results: real,
    });
  }
  const realStatus = realRuns.length ? "measured" : "not run";
  const nodeLog = readOpt(dir, "node_tests.log");
  const platformLog = readOpt(dir, "platform_probe.log");
  const sysb = readOpt(dir, "syscerts_build.log");
  const sysn = readOpt(dir, "syscerts_netcfg.log");
  const sysnParsed = sysn != null ? parseCargoTest(sysn) : null;
  const platform = {
    status: platformLog != null || nodeLog != null || sysb != null || sysn != null ? "measured" : "not run",
    note: "probe = what the program itself saw on this runner (ci_platform_report). On a runner without a battery on_battery must be null (unknown) or false.",
    probe: platformLog != null ? markerJson(platformLog, "BURITI-CI-PLATFORM") || { status: "no marker line in platform_probe.log" } : { status: "not run" },
    system_certs: {
      note: "type-check and run of the code behind the Cargo feature system-certs. It does NOT prove that a particular company root certificate is trusted.",
      build: phases.syscerts_build ? (phases.syscerts_build.exit_code === 0 ? "ok" : "failed") : "not run",
      netcfg_tests: sysnParsed ? { status: phases.syscerts_netcfg && phases.syscerts_netcfg.exit_code === 0 ? "ok" : "failed", binaries: sysnParsed.binaries.map((b) => ({ name: b.name, ...(b.result || { status: b.status }) })), failures: sysnParsed.failures.slice(0, 20), first_error: sysnParsed.build_error } : "not run",
    },
    node_tests: nodeLog != null ? { ...parseNodeTests(nodeLog), exit_code: phases.node_tests ? phases.node_tests.exit_code : null, node_selftest_exit_code: phases.node_selftest ? phases.node_selftest.exit_code : null } : "not run",
  };

  const browsersFound = readBrowsers(dir);
  const appSmoke = readAppSmoke(dir, phases);
  let comparison = { status: "not run" }; // D164 hook
  try { comparison = require("./ci-compare.js").readComparison(dir); } catch (_) {}
  let armPerf = { status: "not run" }; // a37: the perf-arm workflow
  try { armPerf = require("./ci-perf-arm.js").readPerfArm(dir); } catch (_) {}
  const mt = readOpt(dir, "machine.log");
  const gt = readOpt(dir, "gpu.log");
  const ver = readOpt(dir, "versions.txt") || "";
  const verLine = (re) => { const m = re.exec(ver); return m ? m[1].trim() : null; };
  const cpus = machineDeps.cpus || [];
  const mach = MACHINE.collectMachine(machineDeps);
  const progMachine = mt != null ? markerJson(mt, "BURITI-CI-MACHINE") : null;
  const e = env;
  const inActions = e.GITHUB_ACTIONS === "true";
  const server = e.GITHUB_SERVER_URL || "https://github.com";
  return {
    schema: SCHEMA,
    generator: "buriti-ci",
    generated_by_ci: inActions,
    generated_at: new Date().toISOString(),
    note: inActions ? "Generated by the GitHub Actions workflow of the project (tools/ci-report.js)." : "NOT generated by CI: produced by running tools/ci-report.js by hand.",
    run: {
      repository: e.GITHUB_REPOSITORY || null,
      commit: e.GITHUB_SHA || null,
      ref: e.GITHUB_REF || null,
      event: e.GITHUB_EVENT_NAME || null,
      run_id: e.GITHUB_RUN_ID || null,
      run_attempt: e.GITHUB_RUN_ATTEMPT || null,
      workflow: e.GITHUB_WORKFLOW || null,
      job: e.GITHUB_JOB || null,
      matrix_name: e.BURITI_CI_JOB_NAME || null,
      // the options the person ticked or typed when starting a manual workflow (null for a push): without them a result cannot be read
      inputs: dispatchInputs(e),
      url: e.GITHUB_RUN_ID && e.GITHUB_REPOSITORY ? `${server}/${e.GITHUB_REPOSITORY}/actions/runs/${e.GITHUB_RUN_ID}` : null,
    },
    runner: { os: e.RUNNER_OS || null, arch: e.RUNNER_ARCH || null, image_os: e.ImageOS || null, image_version: e.ImageVersion || null },
    machine: {
      status: "measured",
      cpu_model: mach.cpu_model,
      cpu_model_source: mach.cpu_model_source,
      cpu_arch_family: mach.cpu_arch_family,
      cpu_extensions: mach.cpu_extensions,
      cpu_extensions_from_program: mach.cpu_extensions == null && progMachine && progMachine.features ? Object.entries(progMachine.features).filter(([, v]) => v === true).map(([k]) => k) : null,
      sve_vector_length_bits: mach.sve_vector_length_bits,
      cpu_note: "cpu_extensions: null = this platform gives the OS readers of the report no list (Windows); [] = known, none of the listed ones. sve_vector_length_bits comes from /proc/sys/abi/sve_default_vector_length (the DEFAULT length the kernel gives a process, at most the hardware maximum); null = unknown or no SVE.",
      logical_cores_node: cpus.length,
      ram_total_bytes_node: machineDeps.totalmem,
      // a47: cache sizes, performance/efficiency cores, container memory limit, swap, free RAM and disk, clock; each null when unreadable
      facts: machineFacts(dir, machineDeps),
      facts_note: "From the OS only (/sys, /proc, sysctl; nothing is run). null = not readable on this platform or runner. cgroup_memory_unlimited true = the container sets no memory limit. free_* describe the START of the job when facts.measured_when is 'job start' (a 'machine-start' step wrote machine_start.json), otherwise the moment the report was built.",
      os_platform: os.platform(),
      os_release: os.release(),
      os_version: typeof os.version === "function" ? os.version() : null,
      node: process.version,
      rustc: verLine(/^(rustc [^\n]+)/m),
      cargo: verLine(/^(cargo [^\n]+)/m),
      target_triple: verLine(/^host: (\S+)/m),
      seen_by_the_program: mt != null ? markerJson(mt, "BURITI-CI-MACHINE") || { status: "no marker line in machine.log" } : { status: "not run" },
      gpu_adapters_seen_by_the_program: gt != null ? markerJson(gt, "BURITI-CI-GPU") || { status: "no marker line in gpu.log" } : { status: "not run" },
    },
    phases: phaseStatus,
    build: {
      status: build ? (phaseStatus.build.status === "ok" ? "measured" : "failed") : "not run",
      profile: "test (the project's dev profile, opt-level 3)",
      step_seconds: phases.build ? phases.build.seconds : null,
      cargo_reported: build ? build.finished_build : main ? main.finished_build : null,
      first_error: (build && build.build_error) || (main && main.build_error) || null,
    },
    tests,
    validations: val,
    performance: {
      status: bench.length ? "measured" : "not run",
      disclaimer: PERF_DISCLAIMER,
      conditions: "1 run, ignored tests with --nocapture, default settings, on a shared virtual machine; the phases ran one after the other.",
      rows: bench,
      bench_repack: {
        status: brText == null ? "not run" : br.rows.length ? "measured" : br.emulated.length ? "emulated only (not speed)" : "no result lines",
        emulated_lines: br.emulated.length,
        skipped: br.skipped,
        note: "bench_repack: lines labelled [EMULATED, not speed] come from the instruction emulator (no ARM64 CPU) and are NEVER speed rows; they only prove the code ran.",
      },
      bench_iq_repack_arm: {
        status: iqnText == null ? "not run" : iqn.rows.length ? "measured" : iqn.emulated.length ? "emulated only (not speed)" : iqn.no_dotprod ? "no dotprod on this CPU (nothing measured)" : "no result lines",
        emulated_lines: iqn.emulated.length,
        note: "bench_iq_repack_arm: ns per product, LOWER is better (the ratio rows are plain / repacked, higher is better). Lines printed through the instruction emulator (no ARM64 CPU) are NEVER rows; they only prove the code ran.",
      },
    },
    real_models: {
      status: realStatus,
      note: "Only the manual validate-real workflow fills this. Every file was checked against a SHA-256 written in the repository before use; 'skipped' means nothing was downloaded and the test did not run. Timings and speeds are from a shared, noisy runner, one run: NOT a speed claim.",
      data: dataRows,
      runs: realRuns,
    },
    platform,
    app_smoke: appSmoke,
    comparison, // D164
    arm_perf: armPerf, // a37
    network: require("./ci-network.js").readNetwork(dir, phases), // D162
    firstrun: require("./ci-firstrun.js").readFirstrun(dir, phases), // D162
    cli: require("./ci-cli.js").readCli(dir, phases), // m31: validate-cli
    helpme: require("./ci-helpme.js").readHelpme(dir, phases), // a47: validate-helpme
    models: require("./ci-models.js").buildModelsSection(dir, phases), // D161
    ...require("./ci-targets.js").section(dir), // D177: the `targets` section (validate-targets wrote it since D163 but it was never put in the report)
    ...require("./ci-visiondocs.js").section(dir), // D163: the `vision_docs` section (it was written by validate-vision-docs but never put in the report)
    browsers: { status: browsersFound.length ? "measured" : "not run", note: "From tools/browser-check.js, run only by the manual validate-browsers workflow, with the browsers PRE-INSTALLED on the GitHub-hosted runner (owner exception, D158). Screenshots are not part of the report: only their names and SHA-256. D159: a11y = accessibility suite (arrow keys, dialogs, light and dark theme, contrast of text and field borders, with a planted-bug proof); report = the report-a-problem suite (no secret in the dialog, the link or the copied text; clipboard and link length per browser).", results: browsersFound.map((b) => { const { a11y_detail, report_detail, ...rest } = b; void a11y_detail; void report_detail; return rest; }), a11y: suiteDigest(browsersFound, "a11y"), report: suiteDigest(browsersFound, "report") },
    not_covered: comparison.status === "measured" ? comparison.not_covered : armPerf.status === "measured" ? armPerf.not_covered : realRuns.length || browsersFound.length || appSmoke.status !== "not run" ? NOT_COVERED_REAL : NOT_COVERED,
  };
}

// ---------- rendering
function fmt(n, d = 2) { return typeof n === "number" ? n.toFixed(d) : String(n); }
function renderMd(r) {
  const L = [];
  const p = r.run;
  L.push(`# Buriti CI report (${r.schema}, ${r.generated_by_ci ? "generated by CI" : "NOT generated by CI"})`);
  L.push("");
  L.push(`Commit \`${p.commit || "?"}\`, ref \`${p.ref || "?"}\`, event \`${p.event || "?"}\`, run ${p.run_id || "?"} attempt ${p.run_attempt || "?"}, job \`${p.job || "?"}\` ${p.matrix_name ? "(" + p.matrix_name + ")" : ""}`);
  {
    const inp = p.inputs;
    L.push(inp ? `Inputs of the run: ${Object.keys(inp).length ? Object.keys(inp).map((k) => `${k}=${inp[k]}`).join(", ") : "(none)"}` : "Inputs of the run: none (not a manual start, or the event file was not readable)");
  }
  L.push(`Runner: ${r.runner.os || "?"} ${r.runner.arch || "?"}, image ${r.runner.image_os || "?"} ${r.runner.image_version || "?"}`);
  L.push(MACHINE.summaryLine({ cpu_model: r.machine.cpu_model, cpu_extensions: r.machine.cpu_extensions, sve_vector_length_bits: r.machine.sve_vector_length_bits }, r.machine.cpu_extensions == null && r.machine.cpu_extensions_from_program ? Object.fromEntries(r.machine.cpu_extensions_from_program.map((k) => [k, true])) : null));
  L.push("");
  const m = r.machine, s = m.seen_by_the_program || {};
  L.push("## Machine");
  L.push(`- CPU: ${m.cpu_model || "?"}; logical cores ${m.logical_cores_node}; RAM ${fmt(m.ram_total_bytes_node / 2 ** 30, 1)} GiB; ${m.os_platform} ${m.os_release}`);
  L.push(`- ${m.rustc || "rustc ?"}; ${m.cargo || "cargo ?"}; target ${m.target_triple || "?"}`);
  if (m.facts) {
    const x = m.facts, mib = (b) => (typeof b === "number" ? (b >= 2 ** 30 ? fmt(b / 2 ** 30, 1) + " GiB" : fmt(b / 2 ** 20, 1) + " MiB") : "?");
    const kib = (b) => (typeof b === "number" ? (b >= 2 ** 20 ? fmt(b / 2 ** 20, 1) + " MiB" : fmt(b / 1024, 0) + " KiB") : "?");
    L.push(`- Caches: L1d ${kib(x.cache_l1d_bytes)}, L1i ${kib(x.cache_l1i_bytes)}, L2 ${kib(x.cache_l2_bytes)}, L3 ${kib(x.cache_l3_bytes)}; cores: performance ${x.performance_cores ?? "?"}, efficiency ${x.efficiency_cores ?? "?"}; clock now ${x.cpu_mhz_now ?? "?"} MHz, max ${x.cpu_mhz_max ?? "?"} MHz`);
    L.push(`- Memory (${x.measured_when}): free RAM ${mib(x.free_ram_bytes)}, swap ${mib(x.swap_total_bytes)}, container limit ${x.cgroup_memory_unlimited ? "none" : mib(x.cgroup_memory_limit_bytes)}, free disk of the work folder ${mib(x.free_disk_bytes)}`);
  }
  L.push(`- Seen by the program: ${s.status ? s.status : `arch ${s.arch}, features ${JSON.stringify(s.features)}, cores ${s.logical_cores}`}`);
  const g = m.gpu_adapters_seen_by_the_program;
  L.push(`- GPU adapters: ${g && g.adapters ? (g.adapters.length ? g.adapters.map((a) => `${a.name} (${a.backend}, ${a.device_type}${a.software ? ", software" : ""})`).join("; ") : "none" + (g.reason ? " (" + g.reason + ")" : "")) : (g && g.status) || "?"}`);
  L.push("");
  L.push("## Phases");
  L.push("| phase | status | exit | seconds |");
  L.push("|---|---|---|---|");
  for (const k of Object.keys(r.phases)) { const x = r.phases[k]; L.push(`| ${k} | ${x.status} | ${x.exit_code ?? ""} | ${x.seconds ?? ""} |`); }
  L.push("");
  const withTail = Object.keys(r.phases).filter((k) => r.phases[k].log_tail && r.phases[k].log_tail.length);
  if (withTail.length) {
    L.push("## Why a phase failed (the last lines of its own log)");
    for (const k of withTail) { L.push("**" + k + "** (exit " + r.phases[k].exit_code + ", " + r.phases[k].seconds + " s):"); for (const l of r.phases[k].log_tail) L.push("    " + l); L.push(""); }
  }
  L.push("## Tests (`cargo test`)");
  if (r.tests.totals) {
    const t = r.tests.totals;
    for (const l of r.tests.neon_checks_failed || []) L.push("- " + l);
    L.push(`Totals: ${t.passed} passed, ${t.failed} failed, ${t.ignored} ignored, ${t.filtered_out} filtered out (sum of the binaries that finished; ${fmt(t.seconds, 1)} s).${r.tests.run_aborted ? " **A test binary did not finish (crash or timeout): the totals are incomplete.**" : ""}`);
    L.push("");
    L.push("| binary | status | passed | failed | ignored | seconds |");
    L.push("|---|---|---|---|---|---|");
    for (const b of r.tests.binaries) L.push(`| ${b.name} | ${b.status}${b.abort ? " (" + b.abort + ")" : ""} | ${b.passed ?? ""} | ${b.failed ?? ""} | ${b.ignored ?? ""} | ${b.seconds ?? ""} |`);
  } else L.push("not run");
  if (r.tests.failures.length) { L.push(""); L.push("Failing tests:"); for (const f of r.tests.failures) L.push(`- \`${f.test}\` (${f.binary}): ${f.panic}`); }
  if (r.tests.passed_but_need_a_model_file.length) L.push(`\nProbably skipped for lack of a model file (by name): ${r.tests.passed_but_need_a_model_file.join(", ")}`);
  L.push("");
  L.push("## Validations that matter (by test name)");
  L.push("| group | status | ok | failed | matched |");
  L.push("|---|---|---|---|---|");
  for (const [id, v] of Object.entries(r.validations)) L.push(`| ${id}: ${v.what} | ${v.status}${v.incomplete_run ? " (run incomplete)" : ""} | ${v.ok} | ${v.failed} | ${v.matched} |`);
  L.push("");
  L.push("## Performance (micro-benchmarks)");
  L.push(`**${r.performance.disclaimer}**`);
  if (r.performance.rows.length) {
    L.push("");
    L.push("| test | format | variant | threads | value | unit |");
    L.push("|---|---|---|---|---|---|");
    for (const x of r.performance.rows) L.push(`| ${x.test} | ${x.format} | ${x.variant} | ${x.threads} | ${x.value} | ${x.unit} |`);
  } else L.push("\nnot run");
  const rb = r.performance.bench_repack;
  if (rb && rb.status !== "not run") {
    L.push("");
    L.push("bench_repack (repacked sdot/smmla against plain sdot/legacy; rows in the table above): " + rb.status);
    if (rb.emulated_lines) L.push("- " + rb.emulated_lines + " line(s) were EMULATED (not speed); they are not in the table above.");
    for (const x of rb.skipped) L.push("- " + x);
  }
  const ri = r.performance.bench_iq_repack_arm;
  if (ri && ri.status !== "not run") {
    L.push("");
    L.push("bench_iq_repack_arm (repacked IQ sdot/smmla against the plain NEON IQ kernels; ns per product, LOWER is better; rows in the table above): " + ri.status);
    if (ri.emulated_lines) L.push("- " + ri.emulated_lines + " line(s) were EMULATED (not speed); they are not in the table above.");
  }
  L.push("");
  renderRealMd(L, r);
  try { L.push(...require("./ci-compare.js").renderComparisonMd(r.comparison)); } catch (_) {} // D164 hook
  try { require("./ci-perf-arm.js").renderMd(L, r.arm_perf); } catch (_) {} // a37
  require("./ci-network.js").renderMd(L, r.network); // D162
  require("./ci-firstrun.js").renderMd(L, r.firstrun); // D162
  require("./ci-cli.js").renderMd(L, r.cli); // m31: validate-cli
  require("./ci-helpme.js").renderMd(L, r.helpme); // a47: validate-helpme
  require("./ci-models.js").renderModelsMd(L, r.models); // D161
  require("./ci-visiondocs.js").render(L, r); // D163
  require("./ci-targets.js").render(L, r); // D177
  L.push("## NOT covered by CI");
  for (const n of r.not_covered) L.push(`- ${n}`);
  return L.join("\n") + "\n";
}

function renderRealMd(L, r) {
  const rm = r.real_models;
  if (rm && rm.status !== "not run") {
    L.push("## Real-model results (validate-real; timings are noisy, NOT a speed claim)");
    L.push("");
    L.push("Data (SHA-256 checked before use):");
    for (const d of rm.data) L.push("- " + d.name + ": " + d.status + (d.message ? " (" + d.message + ")" : ""));
    for (const run of rm.runs) {
      L.push("");
      L.push("### " + run.phase + ": " + run.what);
      const c = run.test_counts;
      L.push("status " + run.status + ", exit " + run.exit_code + ", " + run.seconds + " s" + (c ? "; tests " + c.passed + " passed, " + c.failed + " failed, " + c.ignored + " ignored" : "") + (run.did_not_check_anything ? ". **THE TEST DID NOT CHECK ANYTHING (it returned early or printed nothing it measures)**" : ""));
      for (const f of run.failures) L.push("- FAILED " + f.test + ": " + f.panic);
      const x = run.results;
      if (!x) continue;
      for (const st of x.stats) L.push("- " + st.label + ": positions " + st.positions + ", mean|dlp| " + st.mean_abs_dlogprob_top10 + ", max " + st.max_abs_dlogprob + ", KL " + st.kl + ", top1 " + st.top1 + " (" + st.top1_pct + "%), top10 overlap " + st.top10_overlap_pct + "%");
      for (const q of x.ratios) L.push("- RATIO " + q.pair + ": mean|dlp| " + q.mean_abs_ratio + "x, KL " + q.kl_ratio + "x");
      for (const q of x.token_ids) L.push("- " + q);
      for (const q of x.requant) L.push("- " + q);
      for (const q of x.spm) L.push("- " + (typeof q === "string" ? q : "SPM tokenizer vs GGUF: " + q.texts + " texts, " + q.chat_prompts + " chat prompts, " + q.differences + " differences"));
      for (const q of x.long_prompt) L.push("- long prompt: " + q.prompt_tokens + " tokens, top1 id " + q.top1_id + " = " + q.top1_text);
      for (const q of x.convert) L.push("- " + q);
      for (const q of x.rerank_scores) L.push("- " + q);
      for (const q of x.engine_checks) L.push("- " + q);
      for (const q of x.answer) L.push("- answer: " + (q.generated !== undefined ? q.generated + " tokens generated from " + q.prompt_tokens + " prompt tokens, " + q.distinct_tokens + " distinct, excerpt " + JSON.stringify(q.excerpt_40_chars) + " (" + q.seconds_noisy + " s, noisy)" : "contains Paris " + q.contains_paris + ", distinct tokens " + q.distinct_tokens));
      for (const q of x.greedy) L.push("- " + q);
      if (x.rss_mib) L.push("- RSS " + x.rss_mib.before + " -> " + x.rss_mib.after + " MiB" + (x.load_seconds_noisy != null ? "; load " + x.load_seconds_noisy + " s (noisy)" : "; load time not captured"));
      for (const q of x.speed_noisy) L.push("- speed round " + q.round + " (noisy): prefill " + q.prefill_tok_s + " tok/s, generation " + q.generation_tok_s + " tok/s");
      for (const q of x.other) L.push("- " + q);
    }
    L.push("");
  }
  const ap = r.app_smoke;
  if (ap && ap.status !== "not run") {
    L.push("## Release app smoke test (validate-real; timings are noisy, NOT a speed claim)");
    L.push("- release build: " + ap.release_build.status + (ap.release_build.seconds !== undefined ? ", " + ap.release_build.seconds + " s wall time" : "") + "; smoke phase: " + ap.smoke_phase.status + (ap.smoke_phase.seconds !== undefined ? ", " + ap.smoke_phase.seconds + " s" : ""));
    if (ap.status === "measured") {
      if (ap.binary) L.push("- executable: " + ap.binary.file + ", " + ap.binary.bytes + " bytes = " + ap.binary.mib + " MiB (documented ~" + ap.binary.documented_mib + " MB; last measurement " + ap.binary.last_measurement + ")");
      L.push("- start-up (wall time until the address line): " + ap.startup_ms + " ms; platform " + ap.platform + "/" + ap.arch);
      if (ap.model) L.push("- model: " + ap.model.id + " (" + ap.model.size_bytes + " bytes), SHA-256 " + (ap.model.sha256_matches_catalog_source ? "matches src/catalog/data.json" : "computed, not compared") + "; download " + (ap.timings_noisy && ap.timings_noisy.download_seconds) + " s, engine ready " + (ap.timings_noisy && ap.timings_noisy.engine_ready_seconds) + " s (noisy)");
      if (ap.chat) L.push("- chat: " + ap.chat.characters + " characters in " + ap.chat.content_chunks + " chunks, [DONE] " + ap.chat.done_marker + ", first chunk " + ap.chat.first_chunk_ms + " ms, total " + ap.chat.total_ms + " ms, excerpt " + JSON.stringify(ap.chat.excerpt_40_chars) + ", tokens/s " + ap.chat.tokens_per_second_noisy + " (noisy)");
      if (ap.history) L.push("- history file: " + ap.history.file_bytes + " bytes, header " + JSON.stringify(ap.history.magic) + ", plain text found: " + ap.history.plain_text_found);
      for (const l of ap.engine_log_lines) L.push("- engine log: " + l);
      if (ap.summary) L.push("- steps: " + ap.summary.passed + " passed, " + ap.summary.failed + " failed, " + ap.summary.skipped + " skipped");
      for (const s of ap.steps) L.push("  - " + s.result + ": " + s.name + (s.detail ? " -- " + s.detail : ""));
      for (const n of ap.notes) L.push("- note: " + n);
    } else L.push("- " + ap.status);
    L.push("");
  }
  const bw = r.browsers;
  if (bw && bw.status !== "not run") {
    for (const [key, title] of [["a11y", "Accessibility suite (a11y)"], ["report", "Report-a-problem suite (report)"]]) {
      const ds = bw[key] || [];
      if (!ds.length) continue;
      L.push("## " + title + " per browser");
      for (const d of ds) {
        if (!d.ran) { L.push("- " + d.browser + " " + (d.version || "") + ": not run (" + d.why + ")"); continue; }
        L.push("- " + d.browser + " " + (d.version || "") + ": " + d.passed + " passed, " + d.failed + " failed (" + d.failed_informational + " informational)");
        for (const f of d.failed_checks) L.push("  - FAIL" + (f.informational ? " (informational)" : "") + ": " + f.name + (f.detail ? " -- " + f.detail : ""));
        if (d.contrast) {
          L.push("  - contrast: " + d.contrast.rows + " tab/theme rows, " + d.contrast.text_elements_examined + " text elements and " + d.contrast.fields_examined + " fields examined; rows with low text " + d.contrast.rows_with_low_text.length + ", rows with low field borders " + d.contrast.rows_with_low_border.length);
          for (const x of d.contrast.rows_with_low_text) L.push("    - low text " + x.theme + "/" + x.tab + ": " + x.count + " e.g. " + x.examples.join(" | "));
          for (const x of d.contrast.rows_with_low_border) L.push("    - low border " + x.theme + "/" + x.tab + ": " + x.examples.join(" | "));
          if (d.planted_bug_proof) L.push("  - planted-bug proof: text seen " + d.planted_bug_proof.text_seen + ", border seen " + d.planted_bug_proof.border_seen);
          if (d.dialog_focus_after_close.length) L.push("  - focus after closing a dialog: " + d.dialog_focus_after_close.join("; "));
        }
        if (d.facts) L.push("  - facts: " + JSON.stringify(d.facts));
      }
      L.push("");
    }
    L.push("## Browser checks (preinstalled browser, headless; one run)");
    for (const b of bw.results) {
      if (!b.browser) { L.push("- " + b.file + ": " + b.status); continue; }
      L.push("");
      L.push("### " + b.browser + " " + (b.version || "(did not start)") + " on " + b.platform + "/" + b.arch + " via " + b.backend);
      if (b.summary) L.push("checks passed " + b.summary.passed + ", failed " + b.summary.failed + "; layout rows " + b.summary.layout_rows + " (with a problem: " + b.layout_problem_rows.length + ")");
      for (const c of b.checks) if (!c.ok) L.push("- FAIL " + c.suite + ": " + c.name + (c.detail ? " -- " + c.detail : ""));
      for (const x of b.layout_problem_rows) L.push("- layout problem: " + JSON.stringify(x));
      for (const x of b.could_not) L.push("- COULD NOT: " + x);
      for (const x of b.notes) L.push("- note: " + x);
      L.push("- screenshots written (not pasted): " + b.screenshots.length);
    }
    L.push("");
  }
  const p = r.platform;
  if (p && p.status !== "not run") {
    L.push("## Platform probes (validate-real)");
    L.push("- probe: " + JSON.stringify(p.probe));
    L.push("- system-certs: build " + p.system_certs.build + "; netcfg tests " + (typeof p.system_certs.netcfg_tests === "string" ? p.system_certs.netcfg_tests : p.system_certs.netcfg_tests.status));
    L.push("- node tests: " + JSON.stringify(p.node_tests));
    L.push("");
  }
}

function renderBlock(r) {
  const body = JSON.stringify(r, null, 2);
  const md = renderMd(r);
  const end = `=== BURITI-CI-REPORT v1 END sha256=${sha256(body)} bytes=${Buffer.byteLength(body, "utf8")} ===`;
  return { body, md, block: [BEGIN, body, SEP, md.trimEnd(), end].join("\n") + "\n" };
}

// ---------- the short report in the job's notices
// The log of a job needs a login with admin rights; its notices are public. The runner keeps 10 notices per step and 4096 characters per message.
const NOTICE_MAX = 9, NOTICE_CHARS = 3800;
/** The markdown without what is the same in every run (what is not covered, downloads that were verified, groups and steps that passed). */
function digest(md) {
  const keep = [], alert = [];
  let skip = false;
  for (const line of md.split("\n")) {
    if (/^#/.test(line)) skip = /^## NOT covered/.test(line);
    else if (/^Not covered by this workflow/.test(line)) skip = true;
    if (skip || !line.trim() || /^\|[-| ]+\|$/.test(line)) continue;
    if (/^\| [^|]+ \| (ok \| 0|not run) \|/.test(line) || /^\| [^|]+: [^|]+ \| ok \| \d+ \| 0 \|/.test(line)) continue;
    if (/^- .*: verified \(|^- disk |^ *- pass: |^- note: |^Probably skipped for lack|: not run; no result file|^\*\*SHARED NOISY|^- [^:]+ \[(text\d+|chat|pos 0 only)\b[^\]]*\]: positions /.test(line)) continue;
    const l = line.replace(/^\| /, "").replace(/ \|$/, "").replace(/ \| /g, ", ").slice(0, 700);
    keep.push(l);
    if (/\bFAIL(ED)?\b|\| failed \||panicked|diverges_early|did not finish|DID NOT CHECK|mismatch/i.test(line) && !/^\| (group|binary|phase) \| status \|/.test(line) && !/\b0 failed\b/.test(line) && !PROVOKED_NEON_CHECK.test(line)) alert.push(l);
  }
  // a heading with nothing left under it says nothing
  const body = keep.filter((l, i) => !/^#{2,3} /.test(l) || (keep[i + 1] !== undefined && !/^## /.test(keep[i + 1])));
  return { alert, body };
}
// The section of the battery report that must never be lost to a cut ("1b. Hardware health": the temperatures, the disk, the memory errors
// of the machine that ran everything else), and the long per-model sections that are shortened to make room for it.
const PINNED_RE = /^(#{2,3}) 1b\. Hardware health\b/;
const LONG_RE = /^### Models: (all items|lines)\b/;
const headLevel = (l) => { const m = /^(#{1,6}) /.exec(l); return m ? m[1].length : 0; };
/** Takes the pinned section out of the digest lines: `{ pinned, rest }`. It runs from its heading to the next heading of its level or above;
 *  more than `room` characters of it are cut, and the cut is said. */
function splitPinned(body, room) {
  const a = body.findIndex((l) => PINNED_RE.test(l));
  if (a < 0) return { pinned: [], rest: body };
  const level = headLevel(body[a]);
  let b = a + 1;
  while (b < body.length && !(headLevel(body[b]) > 0 && headLevel(body[b]) <= level)) b++;
  const pinned = [];
  let used = 0;
  for (const l of body.slice(a, b)) {
    if (used + l.length + 1 > room) { pinned.push("(cut: the rest of this section is only in the log)"); break; }
    pinned.push(l); used += l.length + 1;
  }
  return { pinned, rest: [...body.slice(0, a), ...body.slice(b)] };
}
/** The per-model sections of the battery, shortened: `level` 1 leaves out the items that passed (their number is said per section), `level` 2
 *  also keeps only the first 160 characters of each line that is left. Lines outside those sections are not touched. */
function shortenLong(body, level) {
  const out = [];
  let inside = false, dropped = 0;
  const flush = () => { if (dropped) out.push(`  - (${dropped} PASS lines of this section are only in the log)`); dropped = 0; };
  for (const l of body) {
    if (headLevel(l) > 0) { flush(); inside = LONG_RE.test(l); out.push(l); continue; }
    if (!inside) { out.push(l); continue; }
    if (/^\s+- PASS\b/.test(l)) { dropped++; continue; }
    out.push(level >= 2 && l.length > 160 ? l.slice(0, 157) + "..." : l);
  }
  flush();
  return out;
}
function packParts(lines, chars) {
  const parts = [""];
  for (const l of lines) {
    if (parts[parts.length - 1].length + l.length + 1 > chars) parts.push("");
    parts[parts.length - 1] += l + "\n";
  }
  return parts;
}
/** The `::notice` lines of a report. What needs attention comes first, so a cut never hides it; a cut is said. The hardware health section of
 *  the battery comes right after it, whole, whatever the length of the rest: the long per-model sections are shortened (only when the report
 *  does not fit) and, if what needs attention alone would push it out, it goes first. */
function noticeLines(md, max = NOTICE_MAX, chars = NOTICE_CHARS) {
  const { alert, body } = digest(md);
  const { pinned, rest } = splitPinned(body, chars - 200);
  const head = [alert.length ? "NEEDS ATTENTION (" + alert.length + " lines):" : "Nothing marked as failed.", ...alert.slice(0, 40)];
  const build = (tail, pinnedFirst) => packParts(pinnedFirst ? [...pinned, "---", ...head, "---", ...tail] : [...head, "---", ...pinned, ...tail], chars);
  let tail = rest;
  let parts = build(tail, false);
  for (let level = 1; level <= 2 && parts.length > max; level++) { tail = shortenLong(rest, level); parts = build(tail, false); }
  // the packing of the first lines does not depend on the lines after them: this is where the pinned section ends
  if (pinned.length && packParts([...head, "---", ...pinned], chars).length > max) parts = build(tail, true);
  const cut = parts.length > max;
  const out = parts.slice(0, max);
  if (cut) out[max - 1] += "(cut: the rest is only in the log)\n";
  const esc = (s) => s.replace(/%/g, "%25").replace(/\r/g, "%0D").replace(/\n/g, "%0A");
  return out.map((t, i) => `::notice title=Buriti report ${i + 1} of ${out.length}::${esc(t.trimEnd())}`);
}

// ---------- verification of a pasted block
function verifyBlock(text) {
  const lines = stripAnsi(text).split(/\r?\n/).map((l) => l.replace(/^\d{4}-\d\d-\d\dT[\d:.]+Z /, "").replace(/\s+$/, ""));
  const b = lines.indexOf(BEGIN);
  if (b < 0) return { ok: false, why: "BEGIN marker not found" };
  const sep = lines.indexOf(SEP, b);
  if (sep < 0) return { ok: false, why: "separator line not found (text cut before the end of the JSON?)" };
  let end = null, endIdx = -1;
  for (let i = sep; i < lines.length; i++) { const m = END_RE.exec(lines[i]); if (m) { end = m; endIdx = i; break; } }
  if (!end) return { ok: false, why: "END line not found: the text was cut" };
  const body = lines.slice(b + 1, sep).join("\n");
  const bytes = Buffer.byteLength(body, "utf8");
  if (bytes !== +end[2]) return { ok: false, why: `size differs: ${bytes} bytes read, ${end[2]} expected` };
  if (sha256(body) !== end[1]) return { ok: false, why: "sha256 differs: the JSON was changed or cut" };
  try { JSON.parse(body); } catch (_) { return { ok: false, why: "JSON does not parse" }; }
  return { ok: true, why: "sha256 and size match", json: JSON.parse(body) };
}

// ---------- commands
function cmdRun(outDir, phase, cmd) {
  fs.mkdirSync(outDir, { recursive: true });
  const logFile = path.join(outDir, `${phase}.log`);
  const fd = fs.openSync(logFile, "w");
  const t0 = Date.now();
  const done = (code) => {
    fs.closeSync(fd);
    fs.appendFileSync(path.join(outDir, "phases.tsv"), `${phase}\t${code}\t${Math.round((Date.now() - t0) / 1000)}\n`);
    console.log(`[ci-report] phase ${phase}: exit ${code}`);
    process.exit(0);
  };
  const ch = spawn(cmd[0], cmd.slice(1), { stdio: ["ignore", "pipe", "pipe"], shell: false });
  const pass = (s) => (d) => { s.write(d); fs.writeSync(fd, d); };
  ch.stdout.on("data", pass(process.stdout));
  ch.stderr.on("data", pass(process.stderr));
  ch.on("error", (e) => { fs.writeSync(fd, `could not start: ${e.message}\n`); done(127); });
  ch.on("close", (code, sig) => done(code === null ? `signal-${sig}` : code));
}

function cmdReport(outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const r = buildReport(outDir);
  const { body, md, block } = renderBlock(r);
  fs.writeFileSync(path.join(outDir, "report.json"), body + "\n");
  fs.writeFileSync(path.join(outDir, "report.md"), md);
  fs.writeFileSync(path.join(outDir, "report.txt"), block);
  process.stdout.write("\n" + block);
  if (process.env.GITHUB_ACTIONS === "true") process.stdout.write(noticeLines(md).join("\n") + "\n");
  if (process.env.GITHUB_STEP_SUMMARY) {
    const extra = `\n<details><summary>Full block to paste back (between the markers; the same text is in report.txt of the artifact)</summary>\n\n\`\`\`text\n${block}\`\`\`\n\n</details>\n`;
    try { fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + extra); } catch (e) { console.log("[ci-report] could not write the job summary: " + e.message); }
  }
}

function cmdGate(outDir) {
  const ph = readPhases(outDir);
  const required = (process.env.BURITI_CI_REQUIRED || REQUIRED.join(",")).split(",").filter(Boolean);
  const bad = required.filter((p) => !ph[p] || ph[p].exit_code !== 0);
  if (bad.length) { console.log(`[ci-report] required phase failed or missing: ${bad.join(", ")}`); process.exit(1); }
  console.log("[ci-report] required phases ok");
}

// ---------- self-test (built-in samples; the fixtures of tools/ci-report.test.js cover real output)
function selfTest() {
  const assert = require("assert");
  const sample = [
    "     Running unittests src/main.rs", "(target/debug/deps/buriti-abc)", "", "running 4 tests",
    "test native::kernels::neon::tests::matches_generic ... ok", "test hfmodel::gate::tests::g ... ok",
    "test a::real_model_x ... ok", "test a::b ... FAILED", "", "failures:", "", "---- a::b stdout ----",
    "thread 'a::b' panicked at src/a.rs:10:5:", "assertion failed: x == 1", "", "failures:", "    a::b", "",
    "test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 7 filtered out; finished in 1.50s", "",
  ].join("\n");
  const p = parseCargoTest("\x1b[0m" + sample);
  assert.strictEqual(p.binaries[0].result.passed, 3);
  assert.strictEqual(p.binaries[0].result.failed, 1);
  assert.deepStrictEqual(p.failures.map((f) => f.test), ["a::b"]);
  assert.ok(/assertion failed/.test(p.failures[0].panic));
  const crash = parseCargoTest("     Running unittests src/main.rs\nrunning 3 tests\ntest a ... ok\nerror: test failed, to rerun pass `--bin x`\nprocess didn't exit successfully: `x` (signal: 11, SIGSEGV)\n");
  assert.strictEqual(crash.binaries[0].status, "aborted");
  const bench = parseBench("Q4_0: 1.50 Gelem/s, 2.00 GB/s (1 thread) [0]\nQ4_0 x4: 9.5 Gmac/s (1 thread) [0]\nQ4K x8 com 2 thread(s): 20.0 GMAC/s no total (10.0 por thread)\n");
  assert.strictEqual(bench.length, 5);
  const r = { schema: SCHEMA, generator: "buriti-ci", x: [1, 2, 3] };
  const b = renderBlock({ ...buildReport(fs.mkdtempSync(path.join(os.tmpdir(), "bci-")), {}), generated_at: "x" });
  assert.ok(verifyBlock(b.block).ok);
  const stamped = b.block.split("\n").map((l) => "2026-01-01T00:00:00.0000000Z " + l).join("\r\n");
  assert.ok(verifyBlock(stamped).ok, "timestamped CRLF log");
  assert.ok(!verifyBlock(b.block.replace('"buriti-ci"', '"buriti-cx"')).ok, "changed text must fail");
  assert.ok(!verifyBlock(b.block.split("\n").slice(0, -3).join("\n")).ok, "cut text must fail");
  void r;
  console.log("ci-report self-test: ok");
}

module.exports = { REAL_PHASES, neonChecksFailed, splitPinned, shortenLong, dispatchInputs, parseBenchRepack, parseBenchVnni, parseBenchAvx512, parseBenchIqVnni, parseBenchIqRepackArm, parseRealLog, parseTsv, parseNodeTests, parseCargoTest, parseBench, validations, buildReport, renderBlock, renderMd, digest, noticeLines, verifyBlock, BEGIN, SEP };

if (require.main === module) {
  const a = process.argv.slice(2);
  const out = process.env.BURITI_CI_OUT || "ci-out";
  if (a[0] === "--self-test") selfTest();
  else if (a[0] === "run") {
    const i = a.indexOf("--");
    if (!a[1] || i < 0 || i === a.length - 1) { console.error("usage: run <phase> -- <command...>"); process.exit(2); }
    cmdRun(out, a[1], a.slice(i + 1));
  } else if (a[0] === "report") cmdReport(out);
  else if (a[0] === "gate") cmdGate(out);
  else if (a[0] === "machine-start") cmdMachineStart(out);
  else if (a[0] === "verify") {
    const v = verifyBlock(fs.readFileSync(a[1], "utf8"));
    console.log(v.ok ? `OK: ${v.why}` : `NOT OK: ${v.why}`);
    process.exit(v.ok ? 0 : 1);
  } else { console.error("usage: see the header of tools/ci-report.js"); process.exit(2); }
}
