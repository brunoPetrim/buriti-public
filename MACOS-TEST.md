# macOS test plan (for the developer and their Claude)

You are reading this because someone asked you to test Buriti 0.4.0 on a Mac. **You do not have the project's history:
everything you need is here.** Reply to the person in Brazilian Portuguese; write files, code comments and commit text in English.

## What Buriti is
A small local server in Rust with a web UI that runs GGUF models, with two engines: llama.cpp (downloaded by the UI) or
Buriti's **own engine** (`src/native/`, CPU with AVX2 on x86-64 and **NEON on ARM64**; GPU through wgpu in `src/gpu/`).
Read `README.md` first (build, run, tests, performance table and how it was measured).

## What is known, and what is not
- All development and every measurement so far were on **one Windows 10 x86-64 laptop** (i7-7500U, 2 cores). An earlier
  version built and passed `cargo test` on Linux and macOS in CI; **0.4.0 has never run on a Mac**, and **the NEON kernels
  have never run on real ARM hardware** (only emulated in tests, with a runtime self-test that falls back to generic code).
- The GPU path (wgpu) was only tried on an NVIDIA GeForce 940MX through Vulkan. **Metal is untested.** The GPU path
  refuses mixture-of-experts, image and audio models; images and audio work on the CPU only.
- On macOS a force-killed Buriti can leave its `llama-server` child running (Windows and Linux have a guard; macOS has none).

## Your job, in this order. Stop and report if a step blocks you.
1. **Build and test.** `cargo build --release` and `cargo test` (the suite takes ~10 minutes; a few tests need model files and
   skip themselves). Report the exact result and the machine (chip, cores, RAM, macOS version, Rust version).
   **The CI also produces a machine-readable report** (a block between `=== BURITI-CI-REPORT v1 BEGIN ===` and `END` in the log of its "CI report" step, the same text in the job summary; produced by `tools/ci-report.js`). If you run or look at that workflow, copy the block into your answer or attach it, so the owner's Claude sees exactly what ran there. It is not a substitute for the steps below.
   There is also a manual workflow, **validate-real** (Actions tab > validate-real > Run workflow; `.github/workflows/validate-real.yml`), that runs the NEON tests and a real Qwen3-0.6B MLX model on an Apple Silicon runner and prints a second block, `BURITI-VALIDATE-REAL`; it has never run yet, its speed lines are noisy and not a claim, and it does not replace running the app by hand.
2. **Correctness before speed.** On Apple Silicon check that the NEON path is really used and agrees with the generic one
   (`src/native/neon.rs` self-test, `cargo test neon`), then compare **greedy output** (temperature 0) of Buriti's own engine
   with llama.cpp for 3 short prompts on one small model. A difference is a result to report, never to hide.
3. **Comparative speed table** (below): CPU and GPU, Buriti and llama.cpp, with the conditions.
4. **Fix what fails**, under the safety rules below, and re-run the affected tests.
5. **Hand the work back** (last section).

## Speed method (do not improvise; the numbers must be comparable)
- Models: small GGUFs from the catalog in `src/catalog.rs` (it has URL and SHA-256; use Buriti's own download, or verify the
  hash yourself). Suggested: Qwen 2.5 0.5B Q4_K_M, Qwen 2.5 1.5B Q4_K_M, Llama 3.2 3B Q4_K_M, and one 7 to 8B if the RAM allows.
- Four columns per model: **Buriti CPU**, **Buriti GPU (Metal)**, **llama.cpp CPU**, **llama.cpp Metal**.
  Buriti: start the binary with `BURITI_HOME=<empty temp folder>`, `BURITI_PORT`, `BURITI_NO_BROWSER=1`; set `engine_kind` to
  `native` and `processor` to `cpu` or `gpu` through `PUT /api/settings` (the session token is in the URL printed at start, header
  `X-Buriti-Token`; the `/v1` routes need the key from `GET /api/apikey`, as `Authorization: Bearer`). Use a prompt of about 500 tokens
  and 64 generated tokens over `/v1/chat/completions` with `stream: true` and `stream_options.include_usage`: prefill tok/s is
  `prompt_tokens` divided by the time to the first token, generation tok/s is `(completion_tokens - 1)` divided by the time
  from the first to the last token. llama.cpp: its own `llama-bench` with `-p 512 -n 64`.
- **Interleave** the runs (Buriti, llama.cpp, Buriti, ...), **at least 3 rounds, report the median**, rest 40 s between rounds, plug the
  Mac in, close other apps, and say whether the chip throttled. A laptop that heats up distorts a block of runs: do not call noise a gain.
- Report **ratios to llama.cpp** and, for the GPU, say which Metal device was used and whether the model fit.
- Write the result as a table plus a "Conditions" and a "Not covered" list in a new file, `MACOS-RESULTS.md`, at the repository root.

## MLX models (second model format; Apple Silicon and macOS only)
Buriti reads **MLX** model folders from Hugging Face (`mlx-community`, safetensors + `config.json` + `tokenizer.json`) **only in its own
engine**: no third-party converter and no llama.cpp. The loader builds an in-memory GGUF-like view of the folder (MLX affine 4-bit is
re-packed losslessly into the engine's Q4_1 blocks), so the same kernels run. The "MLX" tab of the Models page is visible on every system,
but download and use are **enabled only on macOS** (elsewhere the buttons are disabled with the reason). Design and contracts:
`docs/MLX-CONTRACTS.md` and the MLX entries of `docs/DECISIONS.md`. **Everything below has been built and tested on Windows only, with
test fixtures and emulated NEON: no real MLX model has run on a Mac yet. That is what you test.**

Do this after steps 1 and 2 above (the build and NEON checks must already pass), and stop at the first step that fails:
1. **Unit tests for the format**: `cargo test hfmodel` and `cargo test q4_1`. On macOS the gate is open by itself; on another system set
   `BURITI_TEST_MLX=1`. Report the counts. If a NEON Q4_1 test fails, that is the most important finding of the whole plan.
2. **Pick small models first** from the MLX tab (it lists the catalog with licence, size and a pinned revision): Qwen3 0.6B 4-bit, then
   Llama 3.2 1B Instruct 4-bit, then Qwen2.5 1.5B Instruct 4-bit. Download through the app (every file is checked against a SHA-256 from
   the catalog; a mismatch must be refused: try that once by editing a byte of a downloaded file and starting it, then restore it).
3. **Correctness by logits.** For each model also fetch the **float parent** listed in `docs/MLX-CONTRACTS.md` (for example the bf16
   repo of the same model), then compare the logits of Buriti's own engine on the MLX 4-bit folder against the float model with the
   procedure of `CLAUDE.md` ("Validar contra o llama.cpp por logits"; here the reference is the float model run by Buriti itself on
   the float folder, and the ratio of errors is what counts). Also compare the **token ids** of the prompt (`tools/compare-tokens.ps1`
   idea: the tokenizer comes from `tokenizer.json`, so compare with the ids the `tokenizers` library gives, or with the same model's GGUF
   in llama.cpp if you have one). Report the numbers and the condition; a wrong token id or an error ratio far from 1 is a bug, not noise.
4. **Chat** with each model in the web page and through `/v1`; check that the chat template is right (the `chat_template` of
   `tokenizer_config.json`) and that stop tokens end the answer. Try a long prompt (prefill in batch must equal token by token: the test
   `batch_equals_sequential` runs on an MLX fixture).
5. **Speed** with the method above (interleaved, 3+ rounds, median). There is no llama.cpp column for MLX models: report tok/s of the own
   engine for prefill and generation, the RAM used, and the same model as GGUF Q4_K_M in the own engine for context (different
   quantisation: say so). Do not compare with the `mlx` Python package unless you run it yourself, and say it was a different
   program.
6. **Refusals** (each must show a clear message in the page, not a crash): an MLX 6-bit or `mxfp4` folder (8-bit loads now and should be tried as a model, not as a refusal), a model with `rope_scaling`
   of type yarn or longrope, a folder missing `tokenizer.json`, a truncated safetensors file, a quantisation group size not in
   32/64/128. Report what each printed.
7. **Other systems still say no**: confirm nothing MLX is enabled on a non-macOS build (Windows or Linux: tab visible, buttons disabled
   with the reason). On iOS/iPadOS nothing applies: the app is not built there yet.
8. **CI**: the macOS job of `.github/workflows/ci.yml` is manual (`workflow_dispatch`) and runs the whole `cargo test --locked` (which
   includes the `hfmodel` and `q4_1` tests) and then `cargo test --locked neon -- --nocapture` on the GitHub macOS runners (Apple Silicon and Intel); the owner runs it from the Actions tab of the public repository. If it fails on your
   Mac too, the cause is the same; if it passes in CI but fails on your Mac, report the chip and macOS version.

### Where to record the results (the owner commits; you only edit files and list them in `MACOS-RESULTS.md`)
- `docs/DECISIONS.md`: a new entry (next free D number) with what was measured, the condition (chip, RAM, macOS, model, quantisation),
  what was **not** covered, and the caveats. Do not call noise a gain.
- `docs/MLX-CONTRACTS.md` and the MLX item of `docs/ROADMAP.md`: change "built, untested on a Mac" to what is now true, per model.
- The MLX catalog (`src/catalog_mlx.rs` or the JSON it reads): set the `verified` field only for the models that passed steps 3 and 4;
  leave the others unverified. Never mark a model verified from the logits alone without a chat check.
- `README.md` and the Help entry for MLX (`help_f_mlx` and its 34 translations: change the English text, tell the owner the other
  languages need a new translation) and the public site (English `index.html` plus the 33 translations and a rebuild, flow in `CLAUDE.md`):
  replace "not tested on a Mac" with the measured statement, or leave it if a step failed.
- `MACOS-TEST.md` itself: add what surprised you so the next tester does not repeat it.
Final message to the person (in Portuguese), as in the hand-back section, with a separate line for MLX: which models passed which steps.

## Safety rules
- **Third-party code:** `llama-bench` and `llama-server` are not ours. Get them only from the official llama.cpp releases (check the
  published digest) or build them from source after reading what you build, and ask the developer before running them. Run only
  `llama-bench` and `llama-server` on 127.0.0.1; never other binaries from the package (for example any "connect" or remote tool).
  Do not run scripts or install anything from other downloaded projects.
- **Never commit, push or open a pull request yourself.** Leave changes in the working tree on a branch; the developer commits.
- Do not publish personal data: no local paths, e-mails, keys or usernames in any file.

## Rules for fixes (the Windows version was tested by hand and must not change)
- Prefer changes gated by `#[cfg(target_os = "macos")]` or `#[cfg(target_arch = "aarch64")]`. A change to shared code must be the
  smallest possible and explained; if it touches the x86-64 or Windows path, say so, because only the owner can re-test that.
- Tests must have teeth: when you write a test, plant a bug on purpose and confirm it fails. Correctness comes before speed:
  kernels must give the same result as the float reference, and batch prefill must equal token-by-token exactly.
- Error and warning messages are in English with a code translated into 34 languages: after touching one run
  `node tools/check-errors.js` and `node tools/check-i18n.js --strict`. Texts that appear in the UI go into every `web/i18n*.js` language.
- Do not edit generated site files (the language folders, `sitemap.xml`, `assets/i18n/`): they are not part of the program.
- Do not "optimize" and call it done: show the before and after numbers, with the method above.

## Hand-back (the owner keeps the real source in a private repository, and each export **overwrites** the public one)
Everything you change here must be ported by hand to the private repository, or the next export erases it. So:
1. Work on a branch. Keep a list in `MACOS-RESULTS.md` named "Files changed": path, one line why, and whether shared or macOS-only.
2. Put in `MACOS-RESULTS.md` the exact commands you ran and what each printed, the failures you found (and which are fixed), and the
   failures you did not fix (with the error text).
3. Final message to the person (in Portuguese): what passed, what failed, the table, what changed, what still needs the owner
   (Windows re-test, anything in shared code), and what was **not** covered. Say plainly what is measured and what is only expected.
