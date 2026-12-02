# macOS test plan (for the developer and their Claude)

You are reading this because someone asked you to test Buriti 0.3.0 on a Mac. **You do not have the project's history:
everything you need is here.** Reply to the person in Brazilian Portuguese; write files, code comments and commit text in English.

## What Buriti is
A small local server in Rust with a web UI that runs GGUF models, with two engines: llama.cpp (downloaded by the UI) or
Buriti's **own engine** (`src/native/`, CPU with AVX2 on x86-64 and **NEON on ARM64**; GPU through wgpu in `src/gpu/`).
Read `README.md` first (build, run, tests, performance table and how it was measured).

## What is known, and what is not
- All development and every measurement so far were on **one Windows 10 x86-64 laptop** (i7-7500U, 2 cores). An earlier
  version built and passed `cargo test` on Linux and macOS in CI; **0.3.0 has never run on a Mac**, and **the NEON kernels
  have never run on real ARM hardware** (only emulated in tests, with a runtime self-test that falls back to generic code).
- The GPU path (wgpu) was only tried on an NVIDIA GeForce 940MX through Vulkan. **Metal is untested.** The GPU path
  refuses mixture-of-experts, image and audio models; images and audio work on the CPU only.
- On macOS a force-killed Buriti can leave its `llama-server` child running (Windows and Linux have a guard; macOS has none).

## Your job, in this order. Stop and report if a step blocks you.
1. **Build and test.** `cargo build --release` and `cargo test` (the suite takes ~10 minutes; a few tests need model files and
   skip themselves). Report the exact result and the machine (chip, cores, RAM, macOS version, Rust version).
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
