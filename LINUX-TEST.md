# Linux test plan (for the developer and their Claude)

You are reading this because someone asked you to test Buriti on a **real Linux machine** (x86-64 or ARM64). **You do not have the project's history: everything you need is here.** Reply to the person in the language they use; write files, code comments and commit text in English.

## What Buriti is
A small local server in Rust with a web UI (34 languages), a command-line client, and OpenAI-, Anthropic- and Ollama-style APIs. It runs GGUF models, plus MLX and Safetensors folders on its own engine (`src/native/`: CPU with AVX2 on x86-64 and NEON on ARM64; GPU through wgpu in `src/gpu/`). llama.cpp is the alternative engine, downloaded by the UI. Read `README.md` first (build, run, tests, how speed was measured).

## Why this test exists
The owner develops on one Windows x86-64 laptop. The public CI builds and tests on Linux x86-64, Linux ARM64 and a virtual Apple M1 on every push (tests, model replays, comparison with llama.cpp, browsers, CLI in a pseudo-terminal), and the outputs matched llama.cpp token for token on the models tried. What CI **cannot** do, and you can: real hardware and honest speed, a real GPU (Vulkan), a real terminal, a desktop browser you can look at, the child-process guard, memory behaviour, real third-party API clients, and the distribution's own quirks (paths, fonts, glibc, permissions).

**What you do not have:** the owner's private notes and decision log. The rules you need are in this file. Record everything in a new file, `LINUX-RESULTS.md`, at the repository root.

## Safety rules (hard)
- **Never commit, push or open a pull request yourself.** Work on a branch; the person commits.
- **Third-party code is not ours.** llama.cpp (`llama-bench`, `llama-server`) and any API client must be approved by the person before each first run. Use llama.cpp only from the official release whose SHA-256 is pinned in `tools/llama-cpp-ci-manifest.txt` (or build it from source after reading it), only `llama-server` and `llama-bench`, only on 127.0.0.1. Never run any other binary of that package (for example any "connect" or remote tool). Install nothing from other downloaded projects. System packages the Rust build needs, from the distribution's own repositories, are fine: tell the person which ones. If a permission is denied, stop that item and report it.
- No personal data in any file: no local paths, e-mails, keys or user names.
- Use your own data folder and port: `BURITI_HOME=<empty temp folder> BURITI_NO_BROWSER=1 BURITI_PORT=8461`.

## Part A: agree with CI (about 1 hour)
1. Record the machine: CPU model, cores, RAM, distribution, kernel, glibc, Rust version, GPU and driver if any, and (ARM64) which of dotprod and i8mm the CPU has (`lscpu`, `grep -o -w -E 'asimddp|i8mm|sve' /proc/cpuinfo`).
2. `cargo build --release --locked`, then `cargo test --locked` (15 to 25 minutes; tests that need model files skip themselves). On ARM64 also `cargo test --locked neon -- --nocapture` and keep the `[native]` lines (`NEON kernels: ...`, `ARM64 repacked ... kernels: ...`, `NEON attention ...`). A line saying a self-test FAILED is the most important finding: paste it whole. On x86-64 check with `BURITI_DIAG=1` that the AVX2 path is used.
3. `node --test tools/`, `node tools/check-i18n.js --strict` and `node tools/check-errors.js`.
4. Replay of recorded outputs: `node tools/ci-models.js check`, then for one small model from `src/catalog.rs` (URL and SHA-256 are there): `node tools/models-run.js run --bin target/release/buriti --file <model.gguf> --label <name> --sha256 <64 hex>`. The recordings were made on Windows AVX2: a mismatch is a **finding** to report (which prompt, which token), not a failure. Run each model twice: a repeat must be identical.

## Part B: real-hardware-only checks
1. **Speed against llama.cpp** (needs the person's OK to run llama.cpp): `node tools/ci-compare-run.js run --model qwen3-0.6b --rounds 5 --cool 15 --out ci-out --bin target/release/buriti` (also `qwen2.5-0.5b`, `llama3.2-1b`, `gemma3-1b`). Report the ratios own/llama.cpp for prefill and generation per model, with the spread of the rounds. A run whose rounds disagree is repeated, never reported. Set the CPU governor to `performance` if you can (say what it was), close other apps, and say whether the CPU throttled (`sensors`, `turbostat`).
2. **ARM64 only:** compare the NEON modes on the same model, interleaved, 5 rounds, median, 40 s rest: default, `BURITI_NEON_MODE=legacy`, `BURITI_NEON_MODE=dotprod`. Logits for Q4_K and Q6_K must be **identical** between modes; any difference is a bug.
3. **Vulkan GPU** (if you have one): set the processor to GPU (`PUT /api/settings`; the session token is in the URL printed at start, header `X-Buriti-Token`), run one small model, and say which Vulkan device and driver wgpu chose, whether the model fit, whether the greedy answer equals the CPU answer (compare tokens, then logits), and tok/s next to the CPU. Mixture-of-experts, image and audio models are refused on the GPU path by design. Never run on Vulkan "software" adapters and call it a GPU result.
4. **Child guard** (`src/child_guard.rs`, `PR_SET_PDEATHSIG`; checked only in CI so far). With the llama.cpp engine running from the UI, `kill -9` the Buriti process and check with `ps` that `llama-server` is gone. Do the same with a normal exit. If `llama-server` stays alive, that is a bug (fix it under `cfg(target_os = "linux")`).
5. **llama.cpp download from the UI** (Engine tab): it should fetch the right package for your CPU (`bin-ubuntu-x64`, the `-vulkan-` one for a GPU, or the ARM64 one), verify the digest and extract the `.tar.gz`. Report the file name chosen and any error. Ask the person before the first run.
6. **Memory:** load a model, note the resident memory (`ps -o rss`), unload it (idle unload `now` in Settings), and note it again after 30 seconds, with and without `BURITI_RELEASE_OWNED_PAGES=1` (opt-in off Windows; if it frees the memory and nothing breaks over several load/unload cycles and a chat in between, say so: it decides whether it becomes the default).
7. **MLX and Safetensors folders** from the Models page (the own engine reads them on Linux too): one small MLX model and one Safetensors float folder; chat; edit one byte of a downloaded file and confirm it is refused.

## Part C: what only a person at a terminal and a screen can see
1. **The CLI in a real terminal:** `buriti` prompt and `buriti chat`. Left, Right, Home, End, Backspace, Delete, Up and Down (history), Ctrl+A, E, U, K, W, pasting several lines, a wide line, an emoji. **Ctrl+C like a shell prompt:** with text on the line it prints `^C`, drops the line and keeps running; on an empty line it prints `(press Ctrl+C again, or Ctrl+D, to exit)`; a second Ctrl+C in a row exits with status 130; Ctrl+D on an empty line exits; during a `chat` answer Ctrl+C stops the answer and the prompt returns. Check the terminal is back to normal afterwards (`stty -a`). Try at least two terminals and a Wayland and an X11 session if you can.
2. **The web page** in Firefox and Chrome/Chromium (CI cannot judge how it looks): formatted chat answers (markdown, a table, code in Go, Java, JavaScript, Rust, PHP, TypeScript, HTML, CSS, JSON, curl; colours, Copy button, "Show raw text" / "Show formatted"), Settings, the API tab, the dark theme, a right-to-left language. The file browser at `/api/fs` with Linux paths: a path with spaces or accents, dotfiles, symlinks. Describe what looks wrong, not only that it works.
3. **Screen reader and keyboard only** (Orca, if you can): tab order, announcements, code boxes and tables reachable by Tab. Nothing about accessibility has been tested by a person yet.
4. **Document search** with Qwen 2.5 0.5B and 1.5B Q4_K_M on a 5 to 10 KB markdown file: the answer must be text about the file, not only file names; if only citations come back, a note with a button to turn the search off must appear.

## Part D: API clients (only with the person's OK for each third-party program)
Point a real client at the printed address with the key from `GET /api/apikey` as the bearer key: an OpenAI-compatible one (Continue, Open WebUI, the openai SDK), an Ollama one (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`), and Claude Code or the Anthropic SDK against `/v1/messages`. These were only tested with fake engines. Report what worked and the exact error of what did not. Try `keep_alive` (seconds, `"5m"`, `0`, `-1`) and look at `/api/ps`.

## Part E: fixing and improving (only after A to D are reported; one item at a time)
- Prefer changes gated by `#[cfg(target_os = "linux")]`, `#[cfg(unix)]` or `#[cfg(target_arch = "aarch64")]`. A change to shared code is the smallest possible and explained; if it touches the x86-64 or Windows path, say so, because only the owner can retest it.
- **Correctness before speed:** kernels must equal the float or scalar reference; the 1-, 4- and 8-activation kernels give identical results (strict equality) and batch prefill equals token-by-token exactly, including the KV-cache bytes.
- **Tests with teeth:** plant a bug on purpose once and show the new test fails.
- ARM code the owner cannot run keeps a runtime self-test with a fall back to the generic code.
- Performance changes need before and after numbers (interleaved, 3 or more rounds, median). Never call noise a gain.
- No new crate without writing its name, licence and size in `LINUX-RESULTS.md` first.
- Messages that reach the screen are English with a code: run `node tools/check-errors.js` and `node tools/check-i18n.js --strict` after touching one. Do not edit `web/i18n*.js`: put new English strings in your report.

## Part F: update the information (propose, do not publish)
The owner keeps the real source in a **private** repository, and each export **overwrites** this public one. Work on a branch and list every file in `LINUX-RESULTS.md` under "Files changed" (path, one line why, shared or Linux-only). Update `README.md` statements about Linux with exactly what you measured (machine, model, numbers with conditions, what was **not** covered). Fix only wrong English text in `web/index.html` and the site; the 33 translations and the generated site files are the owner's step (list the keys that need translation).

## Hand-back (the final message to the person, plus `LINUX-RESULTS.md`)
1. Machine and versions. 2. A table per Part with PASS, FAIL, FINDING or NOT RUN, with the condition of every number. 3. The exact commands and what each printed, including failures you did not fix (error text). 4. "Files changed". 5. **Measured** on this machine versus **expected**. 6. What was **not** covered. A difference from llama.cpp, from CI or from a recording is a result to report, never to hide.
