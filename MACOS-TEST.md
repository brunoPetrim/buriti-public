# macOS test plan (for the developer and their Claude)

State of this plan: 2026-12-30, version 0.9.10 (the last version whose CI was read: the push CI passed on Linux x86-64, Linux ARM64 and a virtual Apple M1 with 6118, 6089 and 6088 tests, none failed).

You are reading this because someone asked you to test Buriti on a **real Mac**. **You do not have the project's history: everything you need is here.** Reply to the person in the language they use; write files, code comments and commit text in English.

## What Buriti is
A small local server in Rust with a web UI (34 languages), a command-line client, and OpenAI-, Anthropic- and Ollama-style APIs. It runs GGUF models, plus MLX and Safetensors folders, on its own engine (`src/native/`: CPU with AVX2 on x86-64 and NEON on ARM64; GPU through wgpu in `src/gpu/`, Metal on a Mac). llama.cpp is the alternative engine, downloaded by the UI. Read `README.md` first (build, run, tests, how speed was measured).

## Why this test exists
The owner develops on one Windows x86-64 laptop. The public CI builds and tests on Linux x86-64, Linux ARM64 and a **virtual** Apple M1 on every push. That virtual Mac has no i8mm instructions and no honest clock: on speed it does not stand for a real Mac (it showed no gain from Apple's Accelerate library where a real M1 Pro showed 1.5 to 2.5 times).

**What real Macs have told us so far** (two machines, through the "Help us" battery of Part 0; one run each, a busy computer or on battery, so none of it is a benchmark):
- Apple M1 Pro, version 0.9.8: 327 checks passed, none failed, 42 findings. Metal ran for the first time on a real Apple GPU (Qwen3 0.6B: the prompt 2.8 times faster than on the processor). Against llama.cpp on the processor: the prompt at 52 to 68% of llama.cpp in 8 of 10 models, the answer at 127 to 284%.
- Apple M5 (the first real Mac with i8mm), version 0.9.9: 427 passed, 1 failed, 50 findings. The failure was ours: the free memory of a Mac was read far too low (fixed in 0.9.10, see B4). Against llama.cpp: the prompt at 37 to 117%, the answer at 31 to 119%. The GPU gave the same tokens as the processor in 26 of 27 comparisons.

**What nobody has done yet, and you can:** run version 0.9.10 on a Mac at all (its macOS changes passed their tests in the CI only); a quiet, plugged-in, interleaved speed measurement (the two reports above disagree on the answer speed); the part of the battery called "Things only you can see"; the menu bar icon; the hardware health window; Safari and VoiceOver by a person; a real terminal; real third-party API clients on a Mac; an update of the program by its own button.

**What you do not have:** the owner's private notes and decision log. The rules you need are in this file. Record everything in a new file, `MACOS-RESULTS.md`, at the repository root.

## Safety rules (hard)
- **Never commit, push or open a pull request yourself.** Work on a branch; the person commits.
- **Third-party code is not ours.** llama.cpp (`llama-bench`, `llama-server`) and any API client (Claude Code, Ollama, Continue, Open WebUI) must be approved by the person before each first run. Use llama.cpp only from the official release whose SHA-256 is pinned in `tools/llama-cpp-ci-manifest.txt` (or build it from source after reading it), only `llama-server` and `llama-bench`, only on 127.0.0.1. Never run any other binary of that package. Install nothing from other downloaded projects. If a permission is denied, stop that item and report it; never work around it.
- No personal data in any file: no local paths, e-mails, keys or user names.
- Use your own data folder and port: `BURITI_HOME=<empty temp folder> BURITI_NO_BROWSER=1 BURITI_PORT=8461`.

## Part 0: the "Help us" battery (the fastest useful thing; 15 to 45 minutes)
Start the program, open the page, choose **Help us** and press **Everything**. It downloads the small models it needs (each checked against the SHA-256 of the catalog), then checks the machine, the models against the recorded answers, speed, the GPU, memory, MLX folders, voices and more, and saves a report after each step. Answer the part **Things only you can see** at the end: nobody has yet. Hand the report to the person (it holds hashes, numbers and the first words of the answers to its own fixed questions, nothing of your own chats; read it before sending). Plug the Mac in and close other programs first, and say so if you could not.

Reading it: a difference from a recorded answer is a **finding**, not a failure (the recordings were made on Windows with AVX2, and close choices flip with another order of sums); a report that ends in seconds with every model skipped is not a pass, and says so in capitals since 0.9.10.

## Part A: agree with CI (about 1 hour)
1. Record the machine: chip, cores, RAM, macOS version, Rust version, and whether it has i8mm and dotprod (`sysctl hw.optional.arm.FEAT_I8MM`, `sysctl hw.optional.arm.FEAT_DotProd`). Plug the Mac in.
2. `cargo build --release --locked`, then `cargo test --locked` (tests that need model files skip themselves; the CI Mac takes about 35 minutes). Then `cargo test --locked neon -- --nocapture` and keep the `[native]` lines about the NEON kernels and the NEON attention. A line saying a self-test or a check FAILED is the most important finding of the whole plan: paste it whole (one test provokes the check of the NEON attention on purpose).
3. `node --test tools/`, `node tools/check-i18n.js --strict` and `node tools/check-errors.js`.
4. Replay of recorded outputs: `node tools/ci-models.js check`. Then, for one small model of `src/catalog/data.json` (it has URL and SHA-256; use the app's own download or verify the hash yourself): `node tools/models-run.js run --bin target/release/buriti --file <model.gguf> --label <name> --sha256 <64 hex>`. A mismatch on ARM is a finding to report: say which prompt and token differ (the result file in `ci-out/models/` has the place, the gap and, since the version after 0.9.10, the keys of the run). Run each model twice: a repeat must be identical.

## Part B: real-hardware-only checks (the core of your job)
1. **Which NEON path runs.** Look at the log lines of A2. Defaults that changed, so that you know what you are looking at: the NEON attention is on by default on macOS since 0.9.6, with a check of its first calls against the plain code (`BURITI_NEON_ATTN=0` turns it off); since 0.9.10 a core without i8mm (an M1) rearranges the weights of the common formats again by default (`BURITI_ARM_REPACK_ALL=0` goes back). Compare on the same model, interleaved, 5 rounds, median, 40 s rest: default, `BURITI_NEON_MODE=legacy`, `BURITI_NEON_MODE=dotprod`. Whether the tokens are the same between the modes is a result to report (the older rule "logits identical between the modes" was not re-checked after these changes). Report tokens per second with the condition (plugged in, apps closed, throttling).
2. **How the prompt is read on this Mac.** When a model loads, a short trial chooses between the program's own kernels and Apple's Accelerate library; the log has a line `prompt on this Mac`. Report it for three models. `BURITI_NO_MAC_TRIAL=1` skips the trial and `BURITI_ACCELERATE=0` or `1` decides for the whole process: with them you can measure both ways yourself. This trial has never run on a real Mac.
3. **Speed against llama.cpp**, with the project's tool (needs the person's OK to run llama.cpp): `node tools/ci-compare-run.js run --model qwen3-0.6b --rounds 5 --cool 15 --out ci-out --bin target/release/buriti` (also `qwen2.5-0.5b`, `llama3.2-1b`, `gemma3-1b`). It downloads the pinned llama.cpp and checks tokens, logits and speed, interleaved. Report the ratios own/llama.cpp for the prompt and the answer per model, with the spread of the rounds. A run whose rounds disagree is repeated, never reported as a result.
4. **Metal.** Set the processor to GPU (`PUT /api/settings`, token in the printed URL, header `X-Buriti-Token`), run one small model, and say which Metal device was chosen, whether the model fit, whether the greedy answer equals the processor's (compare tokens, then logits), and the speed next to the processor. A family without a GPU path says so in the log. Never measured anywhere: the own engine's GPU against llama.cpp's GPU on the same Mac.
5. **Memory.** In 0.9.9 the free memory of a Mac that had compressed a lot was read as a few hundred MB; 0.9.10 reads it differently (and never counts on less than a quarter of the memory while the system reports normal pressure: a choice made from one report, not a measurement). Check that the "fits / does not fit" lines of the Models page make sense on your Mac, next to what Activity Monitor says. Then load a model, note the resident memory (`ps -o rss`), unload it (idle unload `now` in Settings, or wait), and note it again after 30 seconds. On the CI's virtual M1 about 250 MB stay after the first unload and the next model does not add to it; the cause is not known.
6. **MLX and Safetensors folders** (macOS only). From the Models page, MLX tab, download two small models and chat; also import a local MLX folder and a Safetensors float folder. Most of the MLX rows of the catalog are marked experimental because nobody ran them: say which ones you ran. Every download is SHA-256 checked: edit one byte of a downloaded file and confirm it is refused, then restore it. Report what each refusal printed (a folder without `tokenizer.json`, a truncated safetensors file).

## Part C: what only a person at a terminal and a screen can see
1. **The CLI in a real terminal** (Terminal.app, iTerm2, and the terminal of your editor): the `buriti` prompt and `buriti chat`. Check Left, Right, Home, End, Backspace, Delete, Up and Down (history), Ctrl+A, E, U, K, W, Ctrl+arrows, Tab, Ctrl+R, pasting several lines, a wide line and an emoji. **Ctrl+C must work like a shell prompt:** with text on the line it prints `^C`, drops the line and keeps running; on an empty line it prints `(press Ctrl+C again, or Ctrl+D, to exit)`; a second Ctrl+C in a row exits with status 130 (`echo $?`); Ctrl+D on an empty line exits. During a `chat` answer, Ctrl+C stops the answer and the prompt returns. After each case check that the terminal is back to normal (`stty -a`). Also `python3 tools/ci-cli-pty.py --self-test`, then `python3 tools/ci-cli-pty.py --bin target/release/buriti --out ci-out --port 8461 --skip-chat`: report any Python error verbatim.
2. **The menu bar icon and start with the system.** Turn on "Start with the system" in Settings, log out and in (or start the program with `--background`): a menu bar icon with Open, Start with the system and Quit should appear, in your language. This code has never been seen on a Mac: say what you see, including nothing.
3. **Hardware health.** Open the run log window: it shows what the computer is and how it is now, and keeps a small record while a model works. `buriti --health` prints the same reading. Say which values are missing or wrong for your Mac (temperatures, the disk, memory). Never seen by a person on macOS.
4. **The web page in Safari, Chrome and Firefox** (CI cannot judge how it looks). Ask for a markdown document, a table, and code in several languages, and check the colours, the Copy button, "Show raw text" and "Show formatted". Also the dark theme, a right-to-left language (Arabic), and a narrow window (the phone layout). Describe what looks wrong, not only that it works.
5. **VoiceOver and keyboard only:** tab order, the announcements (answer finished, copy done), and whether code boxes and tables are reachable by Tab. Nothing about accessibility has been tested by a person yet, so every observation is new information.
6. **Check for a new version** (Settings). It asks only when you press it. When a version newer than yours exists it downloads the file, checks its size, its SHA-256 and a proof of origin, replaces the program and starts again; that restart has never run on macOS. If nothing newer exists, report what the button said.

## Part D: API clients (only with the person's OK for each third-party program)
Point a real client at the printed address, using the key from `GET /api/apikey` as the bearer key: an OpenAI-compatible one (Continue, Open WebUI or the openai SDK), an Ollama one (the app answers on `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`), and Claude Code or the Anthropic SDK against `/v1/messages`. The page, the command line and the two APIs were proven with real models on Windows, and the CI drives the official OpenAI and Anthropic Python libraries and the command line of one coding assistant (Continue, on Linux x86-64) against it; no person has pointed a real client at Buriti on a Mac. Report what worked and the exact error of what did not. Also try `keep_alive` (seconds, `"5m"`, `0`, `-1`) on a chat call and look at `/api/ps`.

## Part E: fixing and improving (only after 0 to D are reported; one item at a time)
Rules for any code change:
- Prefer `#[cfg(target_os = "macos")]` or `#[cfg(target_arch = "aarch64")]`. A change to shared code must be the smallest possible and explained. Never touch the x86-64 or Windows path without saying so: only the owner can retest it.
- **Correctness before speed.** Every kernel has a test against the float or scalar reference. Kernels for 1, 4 and 8 activations must give **identical** results (strict equality, not tolerance), and batch prefill must equal token-by-token exactly, including the bytes of the KV cache. When you change the order of a sum, change it in both paths.
- **Tests with teeth:** when you write a test, plant a bug on purpose once and show that it fails.
- ARM code that cannot run on the owner's machine keeps a runtime self-test with a fall back to the generic code.
- Performance changes need before and after numbers measured as in B3 (interleaved, 3 or more rounds, median). Never call noise a gain. Let the Mac cool, and close everything else.
- No new dependency (crate) without writing its name, licence and size in `MACOS-RESULTS.md` first; nothing that needs Python, C or C++ to build or run the program.
- Messages that reach the screen are English with a code (see `tools/check-errors.js`; run it and `node tools/check-i18n.js --strict` after touching one). New UI texts: write the English strings in your report; do **not** edit `web/i18n*.js` (the owner has the 34 languages translated).
- Good candidates, in this order: a failed self-test or wrong result found above; Metal problems from B4; memory from B5; kernels or scheduling that B1 to B3 show to be slow on real chips. Propose first in `MACOS-RESULTS.md` with the measured evidence, then implement.

## Part F: update the information (propose, do not publish)
The owner keeps the real source in a **private** repository, and each export **overwrites** this public one: whatever you change here is lost unless the owner ports it. So make the changes on a branch, list every file in `MACOS-RESULTS.md` under "Files changed" (path, one line why, shared or macOS-only), and send the branch or a patch to the person.
- `README.md`: replace statements about a Mac with exactly what you measured (chip, model, quantisation, numbers with their conditions, and what was **not** covered). Do not copy the CI virtual-M1 numbers as speed claims.
- The app page and Help texts (`web/index.html`): fix only wrong or stale English text; list new English strings for the owner to translate.
- The site: change the English text only if a statement is wrong. The translations and the regeneration are the owner's step: list the keys that need translation. Do not edit generated files (the language folders, `sitemap.xml`, `assets/i18n/`).
- This file: add what surprised you, so the next tester does not repeat it.

## Hand-back (the final message to the person, plus `MACOS-RESULTS.md`)
1. Machine and versions.
2. A table per Part with PASS, FAIL, FINDING or NOT RUN, and for every number its condition.
3. The exact commands you ran and what each printed, including failures you did not fix (with the error text).
4. "Files changed".
5. A clear split: **measured** on this Mac, versus **expected**.
6. What was **not** covered.

Do not hide a difference: a difference from llama.cpp, from CI or from a recording is a result to report.
