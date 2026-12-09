# macOS test plan (for the developer and their Claude)

You are reading this because someone asked you to test Buriti on a **real Mac**. **You do not have the project's history: everything you need is here.** Reply to the person in the language they use; write files, code comments and commit text in English.

## What Buriti is
A small local server in Rust with a web UI (34 languages), a command-line client, and OpenAI-, Anthropic- and Ollama-style APIs. It runs GGUF models, plus MLX and Safetensors folders on its own engine (`src/native/`: CPU with AVX2 on x86-64 and NEON on ARM64; GPU through wgpu in `src/gpu/`). llama.cpp is the alternative engine, downloaded by the UI. Read `README.md` first (build, run, tests, how speed was measured).

## Why this test exists
The owner develops on one Windows x86-64 laptop. There, every change already goes through the whole `cargo test` suite, the Node tests, replays of recorded model outputs, a comparison with llama.cpp, the web page and the CLI. The public CI also builds and tests on Linux x86-64, Linux ARM64 and a **virtual** Apple M1 on every push, and the outputs there matched llama.cpp token for token on the models tried.

What CI **cannot** do, and what you can: real Apple Silicon hardware (the CI M1 has no i8mm, so the `smmla` kernels have never run on a Mac), Metal, honest speed, a real terminal, Safari and VoiceOver, memory behaviour, battery and heat, and real third-party API clients. That is your job. Whatever else is in this file you only repeat to make sure your Mac agrees with CI.

**What you do not have:** the owner's private notes and decision log. The rules you need are in this file. Record everything in a new file, `MACOS-RESULTS.md`, at the repository root.

## Safety rules (hard)
- **Never commit, push or open a pull request yourself.** Work on a branch; the person commits.
- **Third-party code is not ours.** llama.cpp (`llama-bench`, `llama-server`) and any API client (Claude Code, Ollama, Continue, Open WebUI) must be approved by the person before each first run. Use llama.cpp only from the official release whose SHA-256 is pinned in `tools/llama-cpp-ci-manifest.txt` (or build it from source after reading it), only `llama-server` and `llama-bench`, only on 127.0.0.1. Never run any other binary of that package. Install nothing from other downloaded projects. If a permission is denied, stop that item and report it; never work around it.
- No personal data in any file: no local paths, e-mails, keys or user names.
- Use your own data folder and port: `BURITI_HOME=<empty temp folder> BURITI_NO_BROWSER=1 BURITI_PORT=8461`.

## Part A: agree with CI (about 1 hour)
1. Record the machine: chip, cores, RAM, macOS version, Rust version, and whether it has i8mm and dotprod (`sysctl hw.optional.arm.FEAT_I8MM`, `sysctl hw.optional.arm.FEAT_DotProd`). Plug the Mac in.
2. `cargo build --release --locked`, then `cargo test --locked` (about 15 to 25 minutes; tests that need model files skip themselves). Then `cargo test --locked neon -- --nocapture` and keep the `[native]` lines: `NEON kernels: ...`, `ARM64 repacked ... kernels: smmla|sdot|...`, `NEON kernels for Q5_1, IQ4_NL and Q5_K: ...`, `NEON attention (f16 KV cache): ...`. A line saying a self-test FAILED is the most important finding of the whole plan: paste it whole.
3. `node --test tools/`, `node tools/check-i18n.js --strict` and `node tools/check-errors.js`.
4. Replay of recorded outputs: `node tools/ci-models.js check`. Then, for one small model from `src/catalog.rs` (it has URL and SHA-256; use the app's own download or verify the hash yourself): `node tools/models-run.js run --bin target/release/buriti --file <model.gguf> --label <name> --sha256 <64 hex>`. The recordings were made on Windows AVX2: a mismatch on ARM is a **finding** to report (not a failure); say which prompt and token differ. Run each model twice: a repeat must be identical.

## Part B: real-hardware-only checks (the core of your job)
1. **Which NEON path runs.** Look at the log lines of A2. On an M2 or later (has i8mm) the repacked Q4_K, Q6_K, Q8_0, Q4_0, Q5_0 and Q5_K kernels should say `smmla`. Then compare the three modes on the same model, interleaved, 5 rounds, median, 40 s rest: default, `BURITI_NEON_MODE=legacy`, `BURITI_NEON_MODE=dotprod`. Logits for Q4_K and Q6_K models must be **identical** between the modes; any difference is a bug. Report tok/s with the condition (plugged in, apps closed, throttling).
2. **Speed against llama.cpp**, with the project's tool (needs the person's OK to run llama.cpp): `node tools/ci-compare-run.js run --model qwen3-0.6b --rounds 5 --cool 15 --out ci-out --bin target/release/buriti` (also `qwen2.5-0.5b`, `llama3.2-1b`, `gemma3-1b`). It downloads the pinned llama.cpp and checks tokens, logits and speed, interleaved. Report the ratios own/llama.cpp for prefill and generation per model, with the spread of the rounds. A run whose rounds disagree is repeated, never reported as a result. The speed numbers taken on CI runners were with the old kernels forced, so yours are the first honest ones.
3. **Metal** (never run anywhere). Set the processor to GPU (`PUT /api/settings`, token in the printed URL, header `X-Buriti-Token`), run one small model, and say which Metal device wgpu chose, whether the model fit, whether the answer equals the CPU answer for a greedy prompt (it may differ in the last bits: compare tokens, then logits), and the tok/s next to the CPU. Mixture-of-experts, image and audio models are refused on the GPU path by design.
4. **Memory.** Load a model, note the resident memory (Activity Monitor or `ps -o rss`), unload it (set the idle unload to `now` in Settings, or wait), and note it again after 30 seconds. The CI runner kept 692 MiB after an unload; the fix (`malloc_zone_pressure_relief`, opt-in with `BURITI_RELEASE_OWNED_PAGES=1` off Windows) was written without a Mac. Report before and after, with and without that variable.
5. **MLX and Safetensors folders** (macOS only). From the Models page, MLX tab, download two small models (Qwen3 0.6B 4-bit and one 8-bit) and chat. Also import a local MLX folder and a Safetensors float folder (Safetensors tab). Every download is SHA-256 checked: edit one byte of a downloaded file and confirm it is refused, then restore it. Compare the 4-bit logits with the float parent (the bf16 repo of the same model) run by the same program: the ratio of the errors is what counts. CI saw about 1.8 to 2 times the error of Q4_K_M for Qwen3 and 3.6 to 3.8 times for Gemma 3. Report what each refusal printed: a folder without `tokenizer.json`, a truncated safetensors file, a group size other than 32, 64 or 128, rope scaling yarn or longrope. Bits 2, 3, 4, 5, 6 and 8 and `mxfp4` are supported now.

## Part C: what only a person at a terminal and a screen can see
1. **The CLI in a real terminal** (Terminal.app, iTerm2, and the terminal of your editor): the `buriti` prompt and `buriti chat`. Check Left, Right, Home, End, Backspace, Delete, Up and Down (history), Ctrl+A, E, U, K, W, pasting several lines, a wide line and an emoji. **Ctrl+C must work like a shell prompt:** with text on the line it prints `^C`, drops the line and keeps running; on an empty line it prints `(press Ctrl+C again, or Ctrl+D, to exit)`; a second Ctrl+C in a row exits with status 130 (`echo $?`); Ctrl+D on an empty line exits. During a `chat` answer, Ctrl+C stops the answer and the prompt returns. After each case check that the terminal is back to normal (`stty -a`). Also run `python3 tools/ci-cli-pty.py --self-test`, then `python3 tools/ci-cli-pty.py --bin target/release/buriti --out ci-out --port 8461 --skip-chat`. That script has never been run: report any Python error verbatim.
2. **The web page in Safari, Chrome and Firefox** (CI cannot judge how it looks). Ask for a markdown document, a table, and code in Go, Java, JavaScript, Rust, PHP, TypeScript, HTML, CSS, JSON and curl, and check the colours, the Copy button, "Show raw text" and "Show formatted". Also check the Settings line about how long the model stays loaded, the developer card at the end of the API tab, the document search note, the dark theme, and a right-to-left language (Arabic). Say what looks wrong by describing it, not only that it works.
3. **VoiceOver and keyboard only:** tab order, the announcements (answer finished, copy done, search off), and whether code boxes and tables are reachable by Tab. Nothing about accessibility has been tested by a person yet, so every observation is new information.
4. **Document search with a small model.** Turn it on for a markdown file of 5 to 10 KB and ask something about it with Qwen 2.5 0.5B Q4_K_M and with 1.5B. The answer must be text about the file, not only file names. If the model answers only with citations, a note with a button to turn the search off must appear.

## Part D: API clients (only with the person's OK for each third-party program)
Point a real client at the printed address, using the key from `GET /api/apikey` as the bearer key: an OpenAI-compatible one (Continue, Open WebUI or the openai SDK), an Ollama one (the `ollama` Python or JS library, or a UI that speaks the Ollama API; the app answers on `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`), and Claude Code or the Anthropic SDK against `/v1/messages`. These were only tested with fake engines. Report what worked and the exact error of what did not. Also try `keep_alive` (seconds, `"5m"`, `0`, `-1`) on a chat call and look at `/api/ps`.

## Part E: fixing and improving (only after A to D are reported; one item at a time)
Rules for any code change:
- Prefer `#[cfg(target_os = "macos")]` or `#[cfg(target_arch = "aarch64")]`. A change to shared code must be the smallest possible and explained. Never touch the x86-64 or Windows path without saying so: only the owner can retest it.
- **Correctness before speed.** Every kernel has a test against the float or scalar reference. Kernels for 1, 4 and 8 activations must give **identical** results (strict equality, not tolerance), and batch prefill must equal token-by-token exactly, including the bytes of the KV cache. When you change the order of a sum, change it in both paths.
- **Tests with teeth:** when you write a test, plant a bug on purpose once and show that it fails.
- ARM code that cannot run on the owner's machine keeps a runtime self-test with a fall back to the generic code.
- Performance changes need before and after numbers measured as in B2 (interleaved, 3 or more rounds, median). Never call noise a gain. This laptop-class hardware heats up and lowers its clock: let it cool, and close everything else.
- No new dependency (crate) without writing its name, licence and size in `MACOS-RESULTS.md` first.
- Messages that reach the screen are English with a code (see `tools/check-errors.js`; run it and `node tools/check-i18n.js --strict` after touching one). New UI texts: write the English strings in your report; do **not** edit `web/i18n*.js` (the owner has the 34 languages translated).
- Good candidates, in this order: a failed self-test or wrong result found above; Metal problems from B3; the memory release from B4; kernels or scheduling that B1 and B2 show to be slow on real chips (SME on an M4, bf16 on M2 and later, thread count, big and little cores). Propose first in `MACOS-RESULTS.md` with the measured evidence, then implement.

## Part F: update the information (propose, do not publish)
The owner keeps the real source in a **private** repository, and each export **overwrites** this public one: whatever you change here is lost unless the owner ports it. So make the changes on a branch, list every file in `MACOS-RESULTS.md` under "Files changed" (path, one line why, shared or macOS-only), and send the branch or a patch to the person.
- `README.md`: replace statements that say a Mac or ARM was never tested with exactly what you measured (chip, model, quantisation, numbers with their conditions, and what was **not** covered). Do not copy the CI virtual-M1 numbers as speed claims.
- The app page and Help texts (`web/index.html`): fix only wrong or stale English text; list new English strings for the owner to translate.
- The site (`index.html` here and `i18n/<language>.json`): change the English text only if a statement is wrong. The 33 translations and the regeneration (`node tools/i18n-site.js sync`, then `build`, `check`, `node tools/verify-pages.js`) are the owner's step: list the keys that need translation. Do not edit generated files (the language folders, `sitemap.xml`, `assets/i18n/`).
- MLX catalog `verified` flags: set one only for a model that passed logits **and** a chat check.
- This file: add what surprised you, so the next tester does not repeat it.

## Hand-back (the final message to the person, plus `MACOS-RESULTS.md`)
1. Machine and versions.
2. A table per Part with PASS, FAIL, FINDING or NOT RUN, and for every number its condition.
3. The exact commands you ran and what each printed, including failures you did not fix (with the error text).
4. "Files changed".
5. A clear split: **measured** on this Mac, versus **expected**.
6. What was **not** covered.

Do not hide a difference: a difference from llama.cpp, from CI or from a recording is a result to report.
