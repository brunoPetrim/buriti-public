# Linux test plan (for the developer and their Claude)

You are reading this because someone asked you to test Buriti 0.4.0 on Linux. **You do not have the project's history:
everything you need is here.** Reply to the person in Brazilian Portuguese; write files, code comments and commit text in English.

## What Buriti is
A small local server in Rust with a web UI that runs GGUF models, with two engines: llama.cpp (downloaded by the UI) or
Buriti's **own engine** (`src/native/`, CPU with AVX2 on x86-64 and **NEON on ARM64**; GPU through wgpu in `src/gpu/`).
Read `README.md` first (build, run, tests, performance table and how it was measured).

## What is known, and what is not
- All development and every measurement so far were on **one Windows 10 x86-64 laptop** (i7-7500U, 2 cores). An earlier
  version built and passed `cargo test` on Linux in CI; **0.4.0 has never run on Linux**, and nobody has used the app by hand there.
- The GPU path (wgpu) was only tried on an NVIDIA GeForce 940MX through Vulkan on Windows. **Vulkan on Linux is untested.** It
  refuses mixture-of-experts, image and audio models; those work on the CPU only.
- The child-process guard on Linux (`src/child_guard.rs`, `PR_SET_PDEATHSIG`) was written but **never run**: it must be checked (step 4).
- The UI downloads the llama.cpp package for Linux (`bin-ubuntu-x64.tar.gz`, or the `-vulkan-` one for the GPU; ARM64 has its own).
  That download, the SHA-256 check and the `.tar.gz` extraction have **never run on Linux**.

## Your job, in this order. Stop and report if a step blocks you.
1. **Build and test.** `cargo build --release` and `cargo test` (the suite takes ~10 minutes; a few tests need model files and
   skip themselves). Report the exact result and the machine (CPU model, cores, RAM, distribution and kernel, glibc, Rust version,
   GPU and driver if any). Note any system package the build needed.
   **The CI also produces a machine-readable report** (a block between `=== BURITI-CI-REPORT v1 BEGIN ===` and `END` in the log of its "CI report" step, the same text in the job summary; produced by `tools/ci-report.js`). If you run or look at that workflow, copy the block into your answer or attach it, so the owner's Claude sees exactly what ran there. It is not a substitute for the steps below.
   There is also a manual workflow, **validate-real** (Actions tab > validate-real > Run workflow; `.github/workflows/validate-real.yml`), that runs the NEON tests and a real Qwen3-0.6B MLX model on a Linux ARM64 runner and prints a second block, `BURITI-VALIDATE-REAL`; it has never run yet, its speed lines are noisy and not a claim, and it does not replace running the app by hand.
2. **Run the app by hand.** Start the binary with `BURITI_HOME=<empty temp folder>`, `BURITI_PORT`, `BURITI_NO_BROWSER=1`; open the
   URL with `#token=` printed at start. Walk through: pick a small model from the catalog (it downloads with a SHA-256 check),
   start the own engine, chat, open an old conversation, change the language. Report what looked wrong (layout, fonts, file browser
   at `/api/fs` with Linux paths, a path with spaces or accents, dotfiles, symlinks).
3. **Correctness before speed.** On x86-64, check that the AVX2 path is used (`BURITI_DIAG=1`) and agrees with the float reference
   (`cargo test` covers it). On ARM64, check that NEON is really used (`cargo test neon`, the runtime self-test in `src/native/neon.rs`).
   Then compare **greedy output** (temperature 0) of Buriti's own engine with llama.cpp for 3 short prompts on one small model. A
   difference is a result to report, never to hide.
4. **Child guard.** With the llama.cpp engine running, `kill -9` the Buriti process and check with `ps` that `llama-server` is gone.
   Do the same with a normal exit. Report both results; if `llama-server` stays alive, that is a bug to fix (gated by `cfg(target_os = "linux")`).
5. **llama.cpp download from the UI** (the Engine tab): it should fetch the right package for your CPU, verify the digest and
   extract it. Report the file name chosen and any error. Ask the developer before running it for the first time (see safety rules).
6. **Comparative speed table** (below): CPU and, if you have a Vulkan GPU, GPU; Buriti and llama.cpp, with the conditions.
7. **Fix what fails**, under the safety rules below, and re-run the affected tests.
8. **Hand the work back** (last section).

## Speed method (do not improvise; the numbers must be comparable)
- Models: small GGUFs from the catalog in `src/catalog.rs` (it has URL and SHA-256; use Buriti's own download, or verify the
  hash yourself). Suggested: Qwen 2.5 0.5B Q4_K_M, Qwen 2.5 1.5B Q4_K_M, Llama 3.2 3B Q4_K_M, and one 7 to 8B if the RAM allows.
- Columns per model: **Buriti CPU**, **llama.cpp CPU**, and, with a Vulkan GPU, **Buriti GPU** and **llama.cpp Vulkan**.
  Buriti: set `engine_kind` to `native` and `processor` to `cpu` or `gpu` through `PUT /api/settings` (the session token is in the URL
  printed at start, header `X-Buriti-Token`; the `/v1` routes need the key from `GET /api/apikey`, as `Authorization: Bearer`). Use a
  prompt of about 500 tokens and 64 generated tokens over `/v1/chat/completions` with `stream: true` and
  `stream_options.include_usage`: prefill tok/s is `prompt_tokens` divided by the time to the first token, generation tok/s is
  `(completion_tokens - 1)` divided by the time from the first to the last token. llama.cpp: its own `llama-bench` with `-p 512 -n 64`.
- **Interleave** the runs (Buriti, llama.cpp, Buriti, ...), **at least 3 rounds, report the median**, rest 40 s between rounds, set
  the CPU governor to `performance` if you can (say what it was), close other apps, and say whether the CPU throttled
  (`sensors`/`turbostat`, if available). A hot machine distorts a block of runs: do not call noise a gain.
- Report **ratios to llama.cpp**; for the GPU, say which Vulkan device and driver were used and whether the model fit.
- Write the result as a table plus a "Conditions" and a "Not covered" list in a new file, `LINUX-RESULTS.md`, at the repository root.

## Safety rules
- **Third-party code:** `llama-bench` and `llama-server` are not ours. Get them only from the official llama.cpp releases (check the
  published digest) or build them from source after reading what you build, and ask the developer before running them. Run only
  `llama-bench` and `llama-server` on 127.0.0.1; never other binaries from the package (for example any "connect" or remote tool).
  Do not run scripts or install anything from other downloaded projects. Installing the system packages the Rust build needs
  from the distribution's own repositories is fine, but tell the developer which ones.
- **Never commit, push or open a pull request yourself.** Leave changes in the working tree on a branch; the developer commits.
- Do not publish personal data: no local paths, e-mails, keys or usernames in any file.

## Rules for fixes (the Windows version was tested by hand and must not change)
- Prefer changes gated by `#[cfg(target_os = "linux")]` or `#[cfg(unix)]`. A change to shared code must be the smallest possible and
  explained; if it touches the x86-64 or Windows path, say so, because only the owner can re-test that.
- Tests must have teeth: when you write a test, plant a bug on purpose and confirm it fails. Correctness comes before speed:
  kernels must give the same result as the float reference, and batch prefill must equal token-by-token exactly.
- Error and warning messages are in English with a code translated into 34 languages: after touching one run
  `node tools/check-errors.js` and `node tools/check-i18n.js --strict`. Texts that appear in the UI go into every `web/i18n*.js` language.
- Do not edit generated site files (the language folders, `sitemap.xml`, `assets/i18n/`): they are not part of the program.
- Do not "optimize" and call it done: show the before and after numbers, with the method above.

## Hand-back (the owner keeps the real source in a private repository, and each export **overwrites** the public one)
Everything you change here must be ported by hand to the private repository, or the next export erases it. So:
1. Work on a branch. Keep a list in `LINUX-RESULTS.md` named "Files changed": path, one line why, and whether shared or Linux-only.
2. Put in `LINUX-RESULTS.md` the exact commands you ran and what each printed, the failures you found (and which are fixed), and the
   failures you did not fix (with the error text).
3. Final message to the person (in Portuguese): what passed, what failed, the table, what changed, what still needs the owner
   (Windows re-test, anything in shared code), and what was **not** covered. Say plainly what is measured and what is only expected.
