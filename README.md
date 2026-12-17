# Buriti

A **lightweight, friendly local runner for AI models**, built to be accessible and to adapt to different computing, financial and social realities. Its goal is to put AI models within reach of everyone, especially the people who are usually left out for lack of resources: it runs open-source LLMs (GGUF files such as Qwen, Llama, Gemma, Mistral and Phi) on modest machines, with a clean web interface served by a small local server written in Rust, and it adapts to the memory and the processor you have.

[Ollama](https://ollama.com) was the inspiration and a guide for the start of the project.

You pick the engine that runs the model:

- **Buriti's own engine** (the main one and the recommended one), written from scratch in Rust and built into the executable: no download, no extra process, and it matches llama.cpp's speed on several models on x86-64 (see [Performance](#performance)). It is the goal of the project: if something fails there, open an issue.
- **llama.cpp** (`llama-server`), the alternative, downloaded for you from the UI with a SHA-256 check: the most compatible option (it runs the files the own engine does not run yet) and, today, the faster one on ARM64. **Automatic, visible fall back (0.6.0):** if you keep the built-in engine selected and pick a model it cannot run (the catalog says so, or it refuses the file when loading it because of its architecture, weight format or tokenizer), Buriti serves that model with llama.cpp when its package is installed and the screen says so and why; when the package is missing nothing is downloaded and the screen offers the install button. Your saved choice of engine is never changed, and any other failure (missing file, not enough memory, a bug) is shown as an error, not hidden by a switch. Not yet covered: swapping models by name through `/v1` still starts the saved engine directly; nothing was run with a real llama.cpp package and a real unsupported file.

Everything is configured from the browser, in **34 languages**. Your chats are stored **encrypted** on your machine, and nothing leaves it unless you click a download button.

> **Version 0.8.5.** New in 0.8.5 (written in the working tree on 2026-12-17; each item says what was measured and what was not): **tool calls on many more model families** in the own engine (see the Tool calling paragraph under Buriti Code: a real call was read back from ten models, the large ones were not run for lack of a big enough computer); the **IQ4_NL repack is on by default** (prompt processing 1.55 to 1.82 times faster in three interleaved rounds on one i7-7500U, distance to the float reference unchanged); a **background preparation of the fixed start of the chat** after a model loads, with an optional copy on disk (measured once with GigaChat 3.1: first answer 26.7 s against 718 s cold; the disk copy was tested only on a small model); an optional **draft model** for speculative decoding (`draft_model` in Settings, off by default: no speed gain measured on the development computer); **named models** (a base model with a system prompt and settings under a name that API clients use as `model`); a **Developer panel** (loaded models, speed of the last answers, a cleaned server log; only the owner's computer can read it); **Recipes**, a first version of step lists for people who are not from IT, with eleven ready-made recipes (summarize, translate, find dates and names, answer questions about a document, rewrite in plain language, fix spelling and grammar, decisions and tasks from meeting notes, summarize and translate, study questions, explain a hard document, notes into a formal e-mail; the prompts were written but nothing was tried with a real model yet), a button that shows the saved file in its folder, and colours for the state of each step of a run; **document search with small models** (a label when the search is on and a button to ask again without it); **more code colours** (Kotlin, C, C++, C#, SQL, YAML, TOML, Dockerfile, PowerShell); a **Qwen4 35B-A3B IQ1_S** catalog entry and updated Qwen3-Coder-Next texts (both experimental in the own engine, nothing run with the real files); and a fix for the intermittent PDF reader test on Windows. The new texts exist in 34 languages as AI translations that still need native review. Studies only, nothing implemented: SDXL and FLUX/Z-Image image models, DeepSeek V4.1 Flash, streaming of MoE experts from disk, per-machine automatic tuning.

> **Version 0.8.0.** New in 0.8.0 (written in the working tree on 2026-12-11; each item below says what was measured and what was not): **image generation** in the own engine (a new Image generation tab in Models and `POST /v1/images/generations`; SD-Turbo and SDXS-512 with a small TAESD decoder), TinyLlama 1.1B and MobileLLaMA 1.4B and 2.7B on the own engine, a choice of what happens when a conversation does not fit the context (leave out the oldest turns, keep the first and the newest, or stop), the model lists of the Models page shown newest first, a Delete button on every installed catalog model (disabled with the reason on the model in use), one GPU device kept per process instead of a new one at every load, and a fix of two unstable tests. Nothing of it ran on ARM, macOS or Linux, and the new screens were never seen with a screen reader. New in 0.7.0 (written in the working tree on 2026-12-10; the whole unit suite passed on Windows x86-64: 1413 tests, none failed; nothing of it ran on ARM, macOS or Linux, and the new screens were never seen in a real browser or with a screen reader): use Buriti from another computer of your network (PIN, a list of devices, a private history per device), a GPU selector and a GPU test in Settings, a **"Help us test Buriti"** battery on the Help screen (it runs a short set of checks on your computer and writes an English report with hardware only, nothing personal, that you can copy or attach to an issue; the GPU and llama.cpp steps are optional and were never run yet), `keep_alive` and the `X-Buriti-Keep-Alive` header on every route, faster decoding on the GPU and mixture-of-experts models partly on the GPU, YaRN for dense models and two DeepSeek-R1 distills in the catalog (running through llama.cpp until they are compared). Known problem: unloading a model from the GPU can hang the engine now and then (the page still answers; a fix is planned). New in 0.6.1: chat answers are shown formatted (see the chat bullet below). New in 0.6.0 (the sentences below were written when it was merged in the working tree): the Anthropic and Ollama API formats, the Buriti CLI, the Safetensors tab, the automatic fall back to llama.cpp, an optional 8-bit KV cache, prompt-lookup speculative decoding, continuous batching of the decode step, faster Q2_K/Q3_K, and ARM64 repacked kernels. The whole test suite ran on the merged 0.6.0 tree on Windows x86-64 (1276 unit tests and 21 integration tests passed, none failed; the 13 software-GPU-adapter tests were run one at a time, because they crash the Windows software driver when run in parallel). **Never run on a Mac or on real ARM hardware, never tried against a real Ollama or Claude Code client, and the new screens have not been rendered in a browser or checked with a screen reader.**

> **Status:** working and in active development. Tested by hand on Windows 10 x64. In a first round of manual CI workflows on GitHub-hosted virtual machines (2026-12-06) the program also built and ran on **Linux x86-64, Linux ARM64 and macOS Apple Silicon**; see [Checked on other systems](#checked-on-other-systems-ci-2026-12-06) for what that covers and what it does not. Nobody has used the app by hand on those systems, and Windows is not in CI. No pre-built binaries are published yet (see [Building](#building-from-source)).

## Features

- Chat UI with a ChatGPT-style sidebar of past conversations (encrypted at rest). Each conversation remembers its model: opening it selects that model again, choosing another model starts a new conversation, and if the file is gone the app says so. While the model writes, the screen follows it only while you are at the end.
- **Model catalog** with provider, release date, size, license, strengths and "best for" notes, plus a "recommended for your PC" hint and filters by use (conversation, documents, images, audio, code, translation). The first time you start a model, a window shows what it accepts and what is worth knowing about it. Or point Buriti at any `.gguf` file already on your disk. Files are used where they are: **nothing is uploaded or copied**.
- Step-by-step first-run guide: choose an engine, choose a model, start chatting.
- Settings in the UI: engine, model, CPU threads, context size, GPU layers, port.
- **Attachments:** drag, paste or pick text, code, PDF and Word (`.docx`) files in the chat. Files are read on your computer (PDF and Word text is extracted by an isolated child process of Buriti itself) and are never uploaded or saved in the history; only the file name, size and type are kept. From a Word document only the text is read (no headers, footnotes, comments or images). Scanned PDFs (no OCR) and password-protected files are refused with a clear message. Each model in the catalog says what it accepts.
- **Search in your own documents:** point to a file or folder and ask about it. Only the passages related to each question go to the model, with the file names. See [Searching your documents](#searching-your-documents).
- **Keep a document index up to date (optional, per index):** tick "Keep up to date" and Buriti re-reads the folder now and then (every 10 minutes by default, less often on weak computers), re-embedding only the files that changed. It waits while a chat or transcription is running or the laptop is on battery (the battery check exists on Windows and Linux only), never resumes a partial index by itself, and can be paused. Not observed on a very large folder or over a long run.
- **Audio (experimental):** attach a WAV, MP3, OGG/Opus or M4A file (not FLAC; up to 5 minutes) and ask about it with Voxtral Mini 3B on the **llama.cpp engine** or on Buriti's own engine (CPU only; checked against llama.cpp on synthetic English speech). The model covers these languages best: English, French, German, Spanish, Italian, Portuguese, Dutch and Hindi. Your browser converts the file (some browsers cannot read every format) and it is not saved in the history. Long audio needs a larger context in Settings. This path is new and has not yet been tested end to end.
- **Images (experimental):** ask about a picture with Qwen3-VL 2B, meant for photos of documents, receipts and screens, or with SmolVLM 500M, a tiny vision model. Both work on Buriti's own engine on the CPU only (llama.cpp is not given images by Buriti), one image per message. Both were checked against llama.cpp on synthetic images; neither was measured on real photos. Reading an image with Qwen3-VL is slow on a modest processor: on a 2-core laptop, with other work running, a large image took a few minutes from question to answer.
- **Export** a conversation as a Markdown file (plain text, not encrypted; attachments only by name).
- **Assistants (presets), conversation folders, edit and regenerate:** save a system prompt and settings as a named assistant and start a chat from it; group conversations into folders; edit a message you already sent (the conversation continues from there) or regenerate the last answer. Everything is stored encrypted with the rest of the history. Tested by unit tests and by a scripted browser run on one machine; not tried with a screen reader.
- **Requests at the same time:** a second request (for example an autocomplete while a long answer is being written) can run without waiting, when the computer has memory for it; Settings shows what it recommends.
- **Resources:** tokens per second under each answer, memory in use in Settings, and the model can be unloaded when idle. By default this happens after 15 minutes on a machine with about 8 GB of RAM or less, or when the model takes more than a quarter of the RAM; the next message loads it again.
- **Make a model smaller:** in the Models tab, create a smaller copy of a model you already have (Q8_0, Q5_K_M, Q4_K_M, Q5_0 or Q4_0). The quantizer is Buriti's own, written in Rust (no `llama-quantize` involved); on two test models its output was byte-identical to llama.cpp's for Q8_0, Q4_0, Q5_0, Q4_K_M and Q5_K_M (Q5_K_M and Q6_K were only compared where the model's rows allow it). It shows the exact size first, checks free disk space, can be cancelled and never touches the original. Not tested on large models or outside Windows.
- **Convert a Hugging Face folder to GGUF (API only for now):** `POST /api/convert/start` turns a float model folder (`config.json`, `tokenizer.json`, `model*.safetensors`; Qwen 2/2.5, Qwen 3, Llama 3.x, Mistral) into a GGUF file in the models folder, written tensor by tensor (F16, BF16, F32, or Q8_0/Q4_K_M/... through the quantizer). On Qwen3-0.6B the file gave logits bit-identical to the folder loaded directly by the own engine and the same token ids as a llama.cpp-converted GGUF; there is no button in the app yet and other architectures are refused. It was tested by hand on Windows with this one real model; in one CI round the converter also ran on Linux x86-64, Linux ARM64 and macOS Apple Silicon and its output files were byte-identical to the Windows ones (SHA-256 compared, test models only).
- **LoRA adapters:** add a small adapter file (a language, a subject or a style) on top of a model, used where it is on your disk. In Buriti's own engine it works on Qwen2, Qwen3 and Llama models without merging into the weights; with llama.cpp it is passed along. In a test with one real adapter the own engine and llama.cpp agreed on the top token and moved by similar amounts; the adapter made generation about 8% and prefill about 12 to 19% slower. On an F16 base the two engines agree to within 0.001 in logprob with an identical top-10 order. Not on the GPU (it computes on the CPU), not on other architectures.
- **Add any model from Hugging Face by address:** in the Models tab, paste a repository or a `.gguf` link; Buriti reads the public file list, offers the `.gguf` files and downloads the one you choose from a pinned commit, checking every file against the SHA-256 that Hugging Face publishes (https only, no account or token: gated and private repositories are refused, and so is a file without a published hash). Models split into several files (`-00001-of-0000N.gguf`) are downloaded as one job that can resume, and are shown and deleted as one model; they run on llama.cpp only (the own engine refuses them). Tested against a local fake server only: a real, large download from huggingface.co has not been tried yet.
- **"Fits on this computer":** each model card shows whether the model fits for the chosen context (fits, tight, does not fit, or unknown), with the reason in words, and Settings shows the same for the selected model. It is an estimate of memory (weights, attention cache, margin), not of speed. For Buriti's own engine on CPU it was calibrated on 4 models on one machine; for llama.cpp and for GPUs it is not calibrated.
- **Proxy and extra certificates for downloads (Settings, `BURITI_CA_FILE`):** for company computers; see the security note below. Tested only with local fake servers.
- **CUDA package of llama.cpp (Windows and Ubuntu, NVIDIA, optional):** Settings can download the CUDA build of llama.cpp and its CUDA runtime (both with SHA-256 checked, in their own folder, the default package untouched) and chooses CUDA 12 or 13 for your card. **It has not been run on an NVIDIA GPU yet**: the developers had no card with a recent enough driver, so treat it as untested and report what you see.
- **Translate button** next to the message box: opens a window with its **own translation model**, chosen there (TranslateGemma 4B, downloaded from the Models tab; if it is not installed the window takes you to its entry in Models). It is separate from the chat model, which is not touched. It translates between 51 languages and tells you, per language, whether the model's authors measured it well, less well, or not at all (their published evaluation). The text is not saved in your conversations. In the plain chat, TranslateGemma does not translate a normal message (it comes back unchanged) unless you paste its long official instruction, which the window adds for you.
- **Transcription with Whisper (optional):** a second engine for audio transcription (whisper.cpp, downloaded with a SHA-256 check, listening only on `127.0.0.1`), with real timestamps for subtitles (SRT, VTT). Not available on macOS (no official binary). Tested end to end on one 14-second Portuguese recording with the tiny, small and turbo models (the turbo model took about 4 times the audio length on a 2-core laptop, the small one about 0.8 times); see the Help page for the residual risk of its local port.
- **Suggestions and problem reports:** the Help page explains how to send them as issues on the project's GitHub page, with forms that ask for what helps (system, memory, model, engine) and warn against sending personal data. When something fails in the page (or the program closed unexpectedly), a bar offers **"Report this problem"**: a window shows the exact text that would go into the issue (version, system, memory, engine, model file name, the error and its technical details, the last events), cleaned of paths, user and host names, addresses, e-mails and keys, and never containing chat text, prompts or files. You can edit it and untick parts; the button only opens a prefilled form in your browser, under your own account. Buriti itself sends nothing (no telemetry, no call to GitHub); the last 20 events are kept in memory only.
- **For developers (own engine):** function calling, `/v1/embeddings` and JSON Schema constrained output (see [Buriti Code](#buriti-code-api-for-code-editors)).
- **Buriti Code:** an OpenAI-compatible API (`/v1/chat/completions`, `/v1/completions` with fill-in-the-middle, `/v1/responses`, `/v1/audio/transcriptions`, `/v1/models`) on `127.0.0.1`, so editors such as VS Code and JetBrains IDEs can use the loaded model for chat and autocomplete. See [Buriti Code](#buriti-code-api-for-code-editors).
- **Three API formats on the same address (0.6.0):** OpenAI (`/v1/...`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) and Ollama (`/api/chat`, `/api/generate`, ...). The API key is required on all of them. See [Three API formats](#three-api-formats-openai-anthropic-and-ollama).
- **Buriti CLI (0.6.0):** the same executable is a command line (`buriti list`, `pull`, `run`, `chat`, `ps`, `config`, `doctor`, ...) and a prompt embedded in the terminal where the server runs. See [Command line](#command-line-buriti-cli).
- **Safetensors tab (0.6.0):** plain float Hugging Face model folders run on the own engine on every system, can be downloaded, imported by folder or by Hugging Face address, and converted to GGUF. See [Models and engines](#models-and-engines).
- **Own-engine options (0.6.0, all on the CPU):** an optional 8-bit KV cache (Settings, about 53% of the f16 cache memory, a small approximation), prompt-lookup speculative decoding (Settings, `auto` by default, identical output), and continuous batching of the decode step for requests that run at the same time (`BURITI_NO_BATCHING=1` turns it off). Conditions and limits are in [Performance](#performance).
- **Chat answers shown formatted (0.6.1):** fenced code becomes a box with the language name, a **Copy** button and colours for JavaScript, TypeScript, JSON, Go, Rust, Python, Java, PHP, HTML (with the `<script>` and `<style>` inside it), CSS, shell/curl and markdown; outside the boxes headings, lists, tables, quotes, bold, italic and inline code are drawn. Each answer has a **Show raw text / Show formatted** switch and a **Copy message** button; what is saved and copied is always the original text. The model's text is never turned into HTML (only text nodes; a markdown link is shown as `text (address)`, not made clickable). It is checked by Node tests with a fake page (including planted bugs that fail them) and was not yet run in `validate-browsers` or with a screen reader; the colours are a reading aid, not a parser, so an unusual construct can get the wrong colour but never a wrong character. Your own messages are shown as plain text.
- **Image generation (new in 0.8.0, the own engine only, CPU):** the Image generation tab of the Models page downloads small distilled image models (SD-Turbo and SDXS-512 with a 2.4 M-parameter TAESD decoder) and draws a picture from a text with no cloud and no account; editors and tools can call the OpenAI-compatible `POST /v1/images/generations`. **What was measured** (an Intel i7-7500U with 2 cores and other programs compiling, so these are NOT speed benchmarks): a 512 x 512 picture took about 1.5 minutes with SDXS-512 and about 9 minutes with SD-Turbo (the full decoder is the bigger part of that); both pictures came out recognisable and right for the prompt (a red apple on a wooden table). **What was not measured:** a quiet machine, any other prompt, and the comparison of the pictures against the reference program (stable-diffusion.cpp, which only the maintainers use for that comparison and which is not offered to users). **Safety:** there is no image classifier; a short acceptable-use notice is shown before the first picture and a small list of blocked prompts covers the clearly illegal category (it can also block an innocent text that puts a minor word and a sexual word close together); you answer for what you generate under the licence of each model (SD-Turbo: Stability AI Community License, which asks for registration for commercial use; SDXS: tagged OpenRAIL++ with an unclear chain of licences). **Privacy:** the prompt is never logged; the recipe of a picture (prompt, seed, steps, model, size, version) is kept in the encrypted history of the device, and the picture itself only if you tick Keep generated images (off by default, with a disk cap).
- **Use it from another computer of your network (new, tested on Windows only, never with a second computer):** the network button in the top bar of the web page (off by default and off again at every start) opens a window that switches the access on, shows the address to type and a 6-digit PIN, and gives examples for the web page, the CLI (`BURITI_REMOTE` and `BURITI_PIN`) and the code assistant. Only private addresses are accepted, never the Internet; the traffic is plain HTTP inside your network, so use it only on a network you trust. Your saved conversations stay private: a device of the network starts with an empty history of its own unless you tick a box to show yours, and disconnecting a device makes a new PIN.
- **Also in the 0.6.1 tree (written overnight, tested on Windows x86-64 only, nothing run on ARM, macOS or Linux):** `keep_alive` (Settings: "unload right after each answer"; `keep_alive` in `/v1/chat/completions`, `/v1/completions` and the Ollama routes, as seconds, "5m", 0 or -1; `/api/ps` shows the real time left), a collapsed developer card in the API tab (loaded model with the time left, speed of the last answers, the last server log lines; in memory only), `GET /api/loaded` and `GET /api/devlog`; the CLI `buriti pull` for MLX and Safetensors folders, `buriti search` on Hugging Face and an editable prompt with a command history (`buriti history`; what you type to a model is never saved to disk); NEON kernels for Q5_1, IQ4_NL and Q5_K and a NEON attention on ARM64 (**not measured: there is no ARM machine here; the speed on ARM is expected, not known**); the Qwen3.5 checkpoint memory follows the free RAM; a Safetensors catalog model that is not downloaded now gets a memory verdict; the Anthropic format reports `input_tokens` at the start of a stream; a Whisper clip of silence no longer returns `[BLANK_AUDIO]`; a folder that is not a model gets its own error message; a swap by name through `/v1` follows the engine that is really serving. The new screens were never seen in a browser or with a screen reader.
- Light and dark themes (light is the default).
- Built-in tutorial and warnings for the usual pain points (weak PC, low RAM, SmartScreen, firewall, losing the history key).
- One executable: the web UI is embedded in the binary.

## Searching your documents

There are two ways to ask about your files, and the screen explains both and recommends one for the file you pick and for your computer:

| | Attach a file | Point to a file or folder |
|---|---|---|
| What the model gets | the whole text | only the passages related to the question |
| Best for | one short document that must be read completely (summarize, review, translate) | long or many documents, and asking again later |
| Limits | the context and memory | not good for "summarize everything" |
| Kept | no | an encrypted index on this computer |

- You choose the file or folder with Buriti's own file browser. Only the path is kept: nothing is copied or uploaded.
- Text, code, PDF and Word (`.docx`) files. Photos and scanned pages are not read.
- **Search by meaning** uses the small embedding model in the catalog (Qwen 3 Embedding 0.6B, 0.6 GB), running on the CPU in Buriti's own engine, whichever engine answers the chat. Without it, or without memory for it, the search is **by exact words** and the screen says so: synonyms and other languages are not found.
- The index is encrypted with the same key as the chat history. You can list, update and delete indexes. When a file changes (size or date), the next question updates the index first; the **Update** button also compares the content of every file.
- The number of passages per question follows your context size and computer (you can change it).
- The first indexing takes time, mostly on a weak computer, and shows its progress. You can cancel it: what was already done is kept, and updating the index finishes it.
- Limits: 2,000 files and 20,000 passages per index, 8 folder levels, 5 MB per text file, 20 MB per PDF or Word file, 500 MB in all, 50 indexes. Hidden files and folders, `node_modules`, `target` and `__pycache__` are skipped. Links and junctions inside the folder are not followed, and Buriti's own data and key files are never indexed.
- A short question (like "and the second one?") is searched together with the one before it. This is a simple rule and can still find the wrong passages: name the subject again if it does.
- The passages are given to the model as reference data, not as instructions. A model can still be influenced by what a document says, or answer wrongly: check the cited file.

## Models and engines

The catalog ships these models (mostly Q4_K_M, all with verified SHA-256):

| Model | Provider | Approx. size |
|---|---|---|
| Qwen 2.5 0.5B / 1.5B / 3B Instruct | Alibaba Cloud (Qwen) | 0.5 / 1.1 / 2.1 GB |
| Qwen 3 0.6B (with a "thinking" mode) | Alibaba Cloud (Qwen) | 0.4 GB |
| Qwen 3.5 0.8B (Gated DeltaNet hybrid, "thinking" mode; runs in the own engine and through llama.cpp: tokens, chat prompt and top-10 equal llama.cpp, and with the weights widened to F32 the logits agree to 0.0006; the 0.013 to 0.027 seen on the BF16 file comes from llama.cpp's own BF16 path) | Alibaba Cloud (Qwen) | 0.5 GB |
| Qwen 3.5 2B (same design, "thinking" mode; own engine, shown as experimental: tokens equal llama.cpp, quantized error 0.87 of llama.cpp's against its BF16) | Alibaba Cloud (Qwen) | 1.3 GB |
| Qwen 3.5 4B / 9B (same design, "thinking" mode; own engine, quantized files only: tokens and chat prompt equal llama.cpp, top answer equal on 4 of 4 texts) | Alibaba Cloud (Qwen) | 2.7 / 5.7 GB |
| MiniCPM 5 1B / 2B ("thinking" mode; own engine, checked against an F16 reference: largest log-probability difference 0.0026 and 0.002) | OpenBMB | 0.7 / 1.6 GB |
| Jan v3.5 4B (a Qwen 3 4B fine-tune with a casual voice; own engine, quantized file only: tokens and chat prompt equal llama.cpp, top answer equal on 4 of 4 texts) | Jan | 2.7 GB |
| Granite 4.2 3B (dense, 128k context, "thinking" mode; own engine: tokens equal llama.cpp, the error of each engine's Q4_K_M against the official BF16 is 0.330 for Buriti and 0.365 for llama.cpp; on the BF16 file itself the largest difference is 0.02 to 0.07, above the strict 0.003; tool calls: the prompt equals llama.cpp's in six conversations and one real call was read back (a call is not forced, so a small model can still get the format wrong)) | IBM | 2.2 GB |
| SmolLM3 3B ("thinking" mode with /think and /no_think; own engine, checked against the official F16: largest log-probability difference 0.0018, quantized error ratio 1.00; tool calls: one real call read back; the call is not forced, so a small model can still get the format wrong) | Hugging Face | 1.9 GB |
| Ornith 1.5 9B (a reasoning model tuned for terminal coding agents; own engine, quantized file only: tokens and chat prompt equal llama.cpp, top answer equal on 4 of 4 texts) | Ornith | 5.8 GB |
| Gemma-SEA-LION v4 4B (text; Gemma 3 4B tuned for Southeast Asian languages; own engine, quantized file only: tokens and chat prompt equal llama.cpp, top answer equal on 4 of 4 texts) | AI Singapore | 2.5 GB |
| GigaChat 3.1 10B-A1.8B (mixture of experts, strong in Russian and English; own engine, quantized file only: tokens and chat prompt equal llama.cpp, top answer equal on 4 of 4 texts, largest log-probability differences 0.19 to 0.67; every chat starts with a fixed system text of about 1,100 tokens that its template writes, so the first answer of a chat is slow on a weak computer; tool calls not available) | ai-sage | 6.5 GB |
| Gemma 3 1B Instruct | Google DeepMind | 0.8 GB |
| Gemma 4 E2B / E4B / 12B (text only; own engine, **experimental**: the 12B differs from llama.cpp by far more than quantization noise, see below) | Google DeepMind | 3.1 / 5.0 / 7.1 GB |
| Llama 3.2 1B / 3B Instruct | Meta | 0.8 / 2.0 GB |
| Phi-3.1 mini 4k Instruct | Microsoft | 2.4 GB |
| Phi-3.5 mini Instruct | Microsoft | 2.4 GB |
| Phi-4-mini Instruct | Microsoft | 2.5 GB |
| Mistral 7B Instruct v0.3 | Mistral AI | 4.4 GB |
| Qwen 3 1.7B / 4B / 8B | Alibaba Cloud (Qwen) | 1.1 / 2.5 / 5.0 GB |
| Qwen 2.5 7B Instruct | Alibaba Cloud (Qwen) | 4.7 GB |
| Qwen 3 Embedding 0.6B (for document search and `/v1/embeddings`, not for chat) | Alibaba Cloud (Qwen) | 0.6 GB |
| Gemma 3 4B Instruct (text only) | Google DeepMind | 2.5 GB |
| Llama 3.1 8B Instruct | Meta | 4.9 GB |
| Granite 3.1 3B A800M (mixture-of-experts) | IBM | 2.0 GB |
| OLMoE 1B-7B Instruct (mixture-of-experts) | Ai2 | 4.2 GB |
| Phi-4 14B | Microsoft | 9.1 GB |
| Gemma 2 2B / 9B Instruct | Google DeepMind | 1.7 / 5.8 GB |
| Mistral Nemo 12B, Mistral Small 24B Instruct | Mistral AI | 7.5 / 14.3 GB |
| StarCoder2 7B | BigCode | 4.4 GB |
| Qwen 3 30B A3B (mixture-of-experts) | Alibaba Cloud (Qwen) | 18.6 GB |
| Qwen2.5-Coder 1.5B Instruct / Base, 7B Instruct | Alibaba Cloud (Qwen) | 1.0 / 1.1 / 4.7 GB |
| StarCoder2 3B, 15B Instruct | BigCode | 1.8 / 9.9 GB |
| SmolVLM 500M Instruct (sees images; with its image encoder) | Hugging Face | 0.6 GB |
| Qwen3-VL 2B Instruct (sees images; with its image encoder) | Alibaba Cloud (Qwen) | 1.6 GB |
| Voxtral Mini 3B 2507 (hears audio; with its audio encoder; runs in the own engine (CPU only, checked against llama.cpp on synthetic English speech) and through llama.cpp) | Mistral AI | 3.2 GB |
| GLM-OCR (reads text from images of documents; with its image encoder; llama.cpp only) | Z.ai (Zhipu AI) | 1.4 GB |
| Granite Docling 258M (reads the text of a page image, with position tags; llama.cpp only; tried only on one synthetic page, where it missed the title and flattened a table: do not rely on headings or table structure) | IBM | 0.3 GB |
| TranslateGemma 4B (translation; community conversion; runs in Buriti's own engine and through llama.cpp; the model behind the Translate button, which is the recommended way to use it: in the plain chat it translates only when the message carries its long official instruction; checked against llama.cpp on four short texts) | Google DeepMind | 2.5 GB |
| EmbeddingGemma 300M, bge-m3 (embeddings for search, not for chat; llama.cpp only) | Google DeepMind, BAAI | 0.3 / 0.6 GB |
| gpt-oss 20B (reasoning model, mixture-of-experts; the reasoning is shown apart from the answer; runs through llama.cpp and, as experimental, in the own engine: same top token and same first 8 generated tokens as llama.cpp on the real file, but one text differs by 0.31 in logprob and there is no F16 file to check against; heavy: on a loaded 16 GB computer llama.cpp took about 11 minutes to load and about 1 to 3 tokens/s in a short test, the own engine 0.04 tokens/s generating cold and 1.8 tokens/s reading a long prompt once the file was in memory) | OpenAI | 12.1 GB |
| DeepSeek-R1 Distill Qwen 1.5B (reasoning: it thinks step by step inside `<think>` tags before answering; the 1.5B runs on the own engine and through llama.cpp, checked against llama.cpp on the F16 file: logits within 0.0011, same top-10) and Llama 8B (own engine and llama.cpp; token ids, chat ids and Q8_0 and Q4_K_M logits compared with llama.cpp: top-1 equal in 4 of 4 texts) / Qwen 14B (llama.cpp only; not compared in the own engine yet) | DeepSeek | 1.1 / 4.9 / 9.0 GB |

Each model has its own license, separate from Buriti's (see [License](#license)). Check it before commercial use: the Qwen 2.5 3B card is marked **non-commercial** (Qwen Research License) and Gemma has its own terms. StarCoder2 uses the BigCode OpenRAIL-M licence, which has use restrictions.

**Buriti's own engine** currently runs these architectures, each checked against llama.cpp: **Qwen 2 / 2.5, Qwen 3 (dense), Qwen 3.5 (0.8B, 4B and 9B), MiniCPM 5 (1B and 2B), Jan v3.5 4B (a Qwen 3 fine-tune), Granite 4.2 3B, SmolLM3 3B, Ornith 1.5 9B (a Qwen 3.5 fine-tune), Gemma-SEA-LION v4 4B (Gemma 3), GigaChat 3.1 10B-A1.8B (DeepSeek-style MLA with a sigmoid router), Llama 3.x (validated with 3.1 and 3.2), Gemma 3 (text only), Mistral 7B Instruct v0.3, Phi-3 mini 4k, StarCoder2** (3B and 15B, quantized files only) **Phi-4 14B, and the mixture-of-experts models OLMoE, Granite 3.1 MoE and Qwen3-30B-A3B** (quantized files only; MoE on the CPU). Qwen, Llama 3.2 and Gemma 3 were checked against an unquantized (F16) reference; Mistral 7B, Phi-3, Qwen 3.5 4B and 9B, Jan v3.5, Ornith, SEA-LION and GigaChat only with quantized files, so their evidence is weaker (Granite 4.2 was checked against the official BF16 by the ratio of the errors, not at the strict level); SmolLM3 was checked against the official F16 (largest difference 0.0018); MiniCPM 5 was checked against an F16 reference (largest difference 0.0026 for the 1B and 0.002 for the 2B). The tokens and the chat prompt of every one of them equal llama.cpp's. Supported weight formats: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `BF16`, `F32`, and `Q2_K`, `Q3_K` and the IQ family (`IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`). The `Q2_K`, `Q3_K` and IQ formats run on the CPU only, are noticeably slower than `Q4_K` in this engine, and were compared with llama.cpp on small models only (the speed percentages are in [Performance](#performance)). In 0.6.0 `Q2_K` and `Q3_K` are repacked into 8-row blocks on x86-64 (bit-identical to the old kernels), and the `IQ4_NL` repack exists but is **off by default** (`BURITI_REPACK_IQ4NL=1` turns it on) because it changes the order of the float sums (the owner has not decided yet whether it becomes the default). It runs on the **CPU** (AVX2/F16C on x86-64, NEON on ARM64) and, for Qwen 2.5 and 3, Llama 3.x, Gemma 3, Phi-4-mini and StarCoder2, optionally on the **GPU** through `wgpu` (Vulkan, DX12 or Metal): Settings > Processor chooses Automatic, CPU only or GPU. Automatic uses a dedicated GPU only when the model fits in its memory; on the one low-end GPU tested the prompt is read several times faster and the answer is generated at about the CPU speed. The GPU path is new and was tested on one machine.

Also in the own engine, **experimental** (the engine is tried first; it was tested against independent reference implementations, but NOT compared with llama.cpp on the real files, and most of these files are far too big for an ordinary computer): Ministral 3 and Devstral Small 2 (`mistral3`), DeepSeek-V2-Lite (MLA), Laguna XS 2.1 and S 2.1, Qwen3.5 / Qwen3.8 and Qwen3-Coder-Next, Qwen3.8-Flash-Next and Qwen4-35B-A3B (hyper-connections, n-gram table, sparse attention), GLM-5.3 and GLM-5.3-Flash, DeepSeek-R1 distills, bge-m3, EmbeddingGemma, GLM-OCR and Granite Docling. If one of them fails to load, the program says so and llama.cpp takes over; please report any wrong answer or crash from the Help page. **Gemma 4** (E2B, E4B and 12B, text only; no thinking mode, images or audio) is experimental too: on the real E2B file the tokens, the chat prompt and the top answer equal llama.cpp, and against a BF16 reference the difference stays inside the sensitivity of the model (the engine itself moves by the same amount when its activations are rounded), but it is not proven to the strict level. The E4B was compared with llama.cpp on a quantized file (tokens and chat prompt equal, top answer equal on 5 of 5 texts, largest log-probability differences 0.2 to 1.3, no float reference to say which engine is closer). **The 12B shows a real discrepancy:** tokens and chat prompt equal llama.cpp, but the largest differences reach 3.4 and one of four top answers differs; the cause is not found yet (the final internal state of the model already differs from llama.cpp's before the last step, so it is in the layers; the work continues in the next version), so the 12B stays experimental and its answers may be wrong.

**Experimental in the own engine (code merged 2026-12-07, no catalog entry is marked `native` for them):** BERT/XLM-R encoders (bge-m3, bge-reranker-v2-m3), EmbeddingGemma, GLM-OCR, Granite Docling, Qwen3.5 (dense, `qwen35moe` 35B-A3B) and Qwen3-Next. Compared with llama.cpp only in part: tokenization and chat-prompt ids match on the texts tried; logits were compared on quantized files (top-1 equal in most cases, no float reference yet) and the 27B, 35B and 80B models only as 4-layer slices. These models still run through llama.cpp by default; use the own engine for them at your own risk until they are marked as validated.

**Gemma 2** (CPU only), **Mistral Nemo 12B** and **StarCoder2 7B** are also supported, checked against llama.cpp by tokens and logits. **Mistral Small 24B 2501** is supported with weaker evidence: tokens and direct logits against llama.cpp on a quantized file, without a float reference.

The `Q2_K`, `Q3_K` and `IQ*` weight formats also run on the CPU (compared with llama.cpp on small models only, so the evidence is weaker than for `Q4_K_M`). Not supported by the own engine yet (use the llama.cpp engine instead): vision models other than SmolVLM 500M and Qwen3-VL (only the 2B was targeted), other mixture-of-experts models. Phi-3.5 mini, Phi-4-mini and Phi-4 are supported (validated by tokens and logits against llama.cpp).

**Safetensors models (0.6.0; every system).** Besides GGUF files and MLX folders, the Models page has a third sub-tab, **Safetensors**, for plain float Hugging Face folders (bf16, f16 or f32 weights next to `config.json` and `tokenizer.json`). They run on the own engine on the CPU on Windows, Linux and macOS: unlike the MLX tab there is no macOS restriction, because the tab takes float weights only and judges each folder from its own files (every tensor in the headers is F32, F16 or BF16, and `config.json` declares no quantization), never from its name. You can download one of four catalog models (Qwen3 0.6B, Gemma 3 1B it, Qwen2.5 0.5B Instruct, Llama 3.2 1B Instruct; every file pinned to one commit and checked against its SHA-256), point at a folder you already have (used where it is, never copied or uploaded), or paste a Hugging Face address. A float model needs about 2 bytes of memory per parameter, and each card has **Convert to GGUF** (as stored, F16, Q8_0 or Q4_K_M). Each card carries an evidence label: **validated** (compared with llama.cpp earlier: only Qwen3 0.6B and Gemma 3 1B) or **tested** (it loaded, its token ids equal those of a GGUF of the same model, the converted GGUF gave bit-identical logits; **not** compared with llama.cpp). Measured on Windows x86-64 only, on a busy machine: all four models were downloaded through the app, loaded, answered a question and converted; resident memory after the load was 1089 to 2647 MB for weights of 988 to 2604 MB; against an F16 GGUF the folder logits differed by a mean of 0.0009 (Qwen2.5 0.5B) and 0.0011 (Llama 3.2 1B) in logprob, top-1 equal in every position checked. **Not covered:** the page was never rendered in a browser; nothing ran on Linux, macOS or ARM; multi-shard float models, long prompts and sampling were not tried; Qwen2.5 and Llama were not compared with llama.cpp. This opens the old macOS-only gate for float folders only (an earlier decision changed in this respect; to be confirmed); quantized MLX folders still run only on macOS, and a float folder is not yet offered by the `/v1` model list off macOS.

**MLX models (macOS only; tested only in CI, not by hand on a Mac).** On macOS the own engine can also read **MLX** model folders from Hugging Face (`mlx-community`: `config.json`, `tokenizer.json` and safetensors), first for Qwen 2 / 2.5, Qwen 3, Llama 3.x, Mistral v0.3 and the text model of Gemma 3 (1B), 4-bit, 8-bit and float weights, and (new, only tested on synthetic folders) 2, 3, 5 and 6 bits. llama.cpp is not used for them and no converter is involved: the folder is read directly and the 4-bit weights are re-packed into the engine's `Q4_1` blocks and the 8-bit weights are converted to `Q8_0` while loading (the MLX bias has no place in `Q8_0`, so this step is not bit-exact; the extra error was measured on one model). The "MLX" tab of the Models page is visible on every system, but downloading and using these models is enabled only on macOS (elsewhere the buttons are disabled and say why). Downloads come from a curated catalog and every file is checked against a SHA-256. **Honest status: it has never been run on a Mac.** On Windows (x86 CPU, forced by a test switch) one real model, Qwen3 0.6B 4-bit, was loaded and compared with its bf16 original and with a `Q4_K_M` GGUF of the same model: the token ids match the GGUF, the answer is coherent, and the 4-bit MLX error against bf16 is about twice that of `Q4_K_M` (expected for a `Q4_1`-style format). One model of one family, short prompts only; other families, other bit widths, speed on a Mac and the NEON kernels on real ARM are unverified. CPU only. Phi, Gemma 3 4B and larger, and bit widths 1 and 7 are refused with a clear message. Widths: 2, 3, 4 and 5 bits load exactly (2 and 3 bits take as much memory as 4 bits, 5 bits take 6 bits per weight); 6 and 8 bits are converted to `Q8_0` (a small extra error). You can also point at an MLX folder already on your disk, or paste a Hugging Face address: Buriti checks the folder before using it and, for an address, before downloading any weight. Small files that Hugging Face publishes without a SHA-256 are checked against the Git blob hash of the pinned commit instead (weaker than a SHA-256; the weights always use SHA-256). None of this has run on a Mac.

**GPU:** the llama.cpp engine can be downloaded as a Vulkan build from the setup card (Windows and Linux) and the number of GPU layers is a setting. This path has **not been tested on a real GPU by the maintainer**.

## Quick start

1. [Build](#building-from-source) the program (or run a binary if you have one) and start it:

   ```
   buriti
   ```

2. Your browser opens at `http://127.0.0.1:8421/#token=...` (the console prints the same URL). The token changes on every start; if a tab stops working after a restart, open the new URL.
3. Follow the **"Let's get started"** card:
   - **Engine:** download llama.cpp (verified with SHA-256) or choose Buriti's own engine.
   - **Model:** pick one from the catalog (the recommended one is highlighted) or choose a `.gguf` already on your disk.
   - **Start** the engine and chat.
4. Next time the engine starts by itself.

**Where things are stored**

- Data lives in `buriti-data/` **next to the executable** (override with `BURITI_HOME`): `models/`, `engine/`, `history/`, `settings.json`, `engine.log`.
- The **history encryption key** is kept in your user profile, not next to the chats, so copying the Buriti folder does not copy the key: `%APPDATA%\Buriti\key.bin` (Windows), `~/.config/Buriti/key.bin` (Linux), `~/Library/Application Support/Buriti/key.bin` (macOS). **If you lose this file, old conversations cannot be recovered.**

**Tips**

- Weak PC? Start with Qwen 2.5 0.5B/1.5B, Qwen 3 0.6B or Gemma 3 1B. Models above ~3B are slow on CPUs with few cores, and Mistral 7B needs at least 8 GB of RAM.
- The default context size is 2048 tokens (a setting); larger contexts use more RAM.

## Performance

Speed of Buriti's own engine **relative to llama.cpp** (build b12606, same model, same 4 threads, CPU only, interleaved runs, 3 rounds, medians, a prompt of about 560 tokens), on an Intel Core i7-7500U (2 cores / 4 threads, AVX2 only), Q4_K_M unless noted, development build, measured on 2026-11-24:

| Model | Prefill tok/s (llama.cpp / Buriti) | Prefill ratio | Generation tok/s (llama.cpp / Buriti) | Generation ratio |
|---|---|---|---|---|
| Qwen 2.5 0.5B | 88.2 / 162.1 | 184% | 30.8 / 33.6 | 109% |
| Qwen3 0.6B | 143.3 / 144.6 | 101% | 33.2 / 30.4 | 91% |
| Gemma 3 1B | 48.6 / 87.5 | 180% | 16.3 / 16.8 | 103% |
| Llama 3.2 1B | 79.2 / 91.4 | 115% | 17.4 / 17.4 | 100% |
| Qwen 2.5 1.5B | 57.2 / 68.6 | 120% | 13.7 / 13.8 | 101% |
| Qwen2.5-Coder 1.5B (Q8_0) | 31.8 / 55.2 | 174% | 8.85 / 8.77 | 99% |
| StarCoder2 3B | 26.0 / 32.0 | 123% | 7.36 / 7.46 | 101% |
| Llama 3.2 3B | 27.0 / 33.1 | 122% | 7.05 / 6.89 | 98% |
| Phi-4-mini | 23.5 / 25.5 | 109% | 5.62 / 5.58 | 99% |
| Qwen3 4B | 20.1 / 25.0 | 124% | 5.42 / 5.53 | 102% |
| Mistral 7B v0.3 | 10.3 / 14.0 | 135% | 3.23 / 3.29 | 102% |
| Qwen2.5-Coder 7B | 11.5 / 15.5 | 135% | 3.23 / 3.25 | 101% |

- **Prefill** (prompt processing) is at or above llama.cpp on all 12 models (101 to 184%). **Generation** is within 91 to 109%: close, but not ahead.
- The weights of the Q4_K, Q6_K, Q8_0 and Q5_0 formats are repacked into interleaved rows when the model loads, which is where the prefill gains come from.

**Models added or measured again for 0.3.0** (same machine, method and prompt size, 2026-12-01; llama.cpp itself ran slower than on 2026-11-24 on some of them, so compare ratios within one table, not tok/s between the two):

| Model | Prefill tok/s (llama.cpp / Buriti) | Prefill ratio | Generation tok/s (llama.cpp / Buriti) | Generation ratio |
|---|---|---|---|---|
| Qwen 2.5 0.5B | 76.8 / 133.2 | 173% | 24.6 / 31.5 | 128% |
| Qwen2.5-Coder 1.5B (Q8_0) | 32.8 / 57.0 | 174% | 9.09 / 8.87 | 98% |
| Qwen3 1.7B | 55.2 / 64.2 | 116% | 12.95 / 12.55 | 97% |
| Gemma 2 2B | 38.5 / 48.4 | 126% | 8.18 / 8.18 | 100% |
| Granite 3.1 3B-A800M | 58.4 / 53.7 | 92% | 24.36 / 19.25 | 79% |
| Phi-3.5 mini | 22.0 / 23.4 | 106% | 6.31 / 5.94 | 94% |
| Gemma 3 4B | 24.9 / 31.5 | 126% | 5.87 / 5.77 | 98% |
| OLMoE 1B-7B | 33.0 / 44.2 | 134% | 12.26 / 16.91 | 138% |
| StarCoder2 7B | 11.2 / 14.4 | 129% | 3.32 / 3.32 | 100% |
| Qwen2.5 7B | 12.7 / 16.2 | 127% | 3.43 / 3.37 | 98% |
| Llama 3.1 8B | 11.4 / 14.9 | 131% | 2.69 / 3.16 | 117% |
| Qwen3 8B | 10.9 / 14.6 | 134% | 3.01 / 3.12 | 104% |
| Gemma 2 9B | 9.5 / 12.0 | 126% | 2.50 / 2.51 | 100% |
| Mistral Nemo 12B | 7.2 / 9.4 | 131% | 1.81 / 2.07 | 114% |

Only Granite 3.1 3B-A800M is behind llama.cpp (92% prefill, 79% generation). The OLMoE rounds disagreed a lot (prefill ratio 68 to 152%): read that row as unreliable. Phi-4 14B, Mistral Small 24B and Qwen3 30B were not measured.

- **Q2_K, Q3_K and IQ files** work on the own engine but are slow there: 29 to 67% of llama.cpp's prefill and 52 to 86% of its generation (0.5B and 1B models, 2026-12-01; **not remeasured** since the 0.6.0 repack, so do not read them as current for Q2_K/Q3_K). Prefer a Q4_K_M file, or the llama.cpp engine, for them.
- **0.6.0 own-engine changes, with their measurement conditions (all on the i7-7500U, shared and loaded machine, so only ratios inside one process mean something; none was compared with llama.cpp):**
  - *Q2_K/Q3_K repack:* Llama 3.2 1B Q2_K prefill 1.24x with the repack on against off, generation within noise; kernel micro-benchmarks +63 to +66% (Q2_K x1) and +2 to +24% (Q3_K). The opt-in IQ4_NL repack: 1.7x to 1.95x prefill on Qwen2.5 0.5B Q2_K, spread between runs large.
  - *Recurrence kernel for Qwen3.5/Qwen3-Next:* bit-identical; the delta-rule phase 30% faster in prefill and 15% in generation, but the whole forward is within noise (that phase is 5 to 8% of the time).
  - *8-bit KV cache (opt-in):* exactly 34/64 of the f16 bytes; **not lossless**: on five small models the best token changed in about 1 of 54 checked positions on two of them (mean KL 0.0004 to 0.012 nats); no perplexity or task benchmark was run; attention alone is slower at short contexts (up to about 2k tokens, 64-wide heads) and faster at long ones; end-to-end tokens/s were not measured.
  - *Prompt-lookup speculative decoding:* identical output proven on synthetic models and five real files; speed 1.2x to 1.7x when the answer repeats the input (code fixes, rewrites), about 1.0 in free chat, and two rows at 0.90 and 0.94 that are probably noise; a later "give up after rejected drafts" rule was only unit-tested, not benchmarked.
  - *Continuous batching of the decode step:* output proven bit-identical (synthetic models and two real ones); throughput gain measured **only on a loaded machine**: 1.5x to 1.8x at 4 requests, but the 2-request gain is **not proven** (the single-request control read 0.88x and 1.73x, so the noise is that large). Applies to plain decoder models; not to MoE, StarCoder2, Qwen3.5, gpt-oss, media requests or the GPU.
  - *ARM64:* repacked `sdot`/`smmla` kernels for Q4_K, Q6_K, Q8_0, Q4_0 and Q5_0. **Correct by emulator and tests only; nothing ran on ARM hardware and there is no speed claim.** Q4_K and Q6_K cost +5.6% and +1.0% resident memory (`BURITI_NO_REPACK=1` turns the repack off); the ARM64 numbers in [Limitations](#limitations) are the 0.5.2 ones.
- **GPU** (own engine, wgpu): on an NVIDIA GeForce 940MX (4 GiB, Vulkan) with Qwen 2.5 0.5B Q4_K_M, 202 tok/s of prefill against 167 tok/s for the llama.cpp Vulkan build (121%), and 22.1 tok/s of generation against 24.4 (91%). One GPU and one model: indicative only.
- **Not measured:** other CPUs (no AVX-VNNI or AVX-512 here), ARM64 speed, long contexts, Ollama's own overhead, and, beyond a small sample, the quality of the repacked Q8_0 and Q5_0 paths against llama.cpp. The measuring laptop throttles when hot, so every comparison is interleaved and run on a rested machine.

## Building from source

**Requirements:** Rust (stable, via [rustup](https://rustup.rs)) and a linker/C toolchain for your OS. There are no system libraries to install: TLS uses `rustls` (pure Rust).

```bash
git clone <this repository>
cd buriti
cargo build --release      # optimized binary with LTO: target/release/buriti
```

- **Windows:** either the MSVC build tools, or the GNU toolchain with MinGW-w64 (no Visual Studio needed), which is what the maintainer uses:
  ```powershell
  rustup default stable-x86_64-pc-windows-gnu
  winget install BrechtSanders.WinLibs.POSIX.UCRT   # then add its mingw64\bin folder to PATH
  cargo build --release
  ```
  The executable icon (`web/images/buriti_favicon.ico`) is embedded at build time by `build.rs` (it needs `windres` from MinGW, or `rc.exe` with MSVC). If the icon step fails the build still succeeds, just without the icon.
- **Linux:** a C linker is enough (`build-essential` on Debian/Ubuntu). No OpenSSL or other system libraries are needed.
- **macOS:** Xcode command line tools.

The first release build takes a few minutes (about 9 to 10 minutes on a 2-core laptop, because of LTO; 10 min 22 s measured on 2026-12-02) and produces an executable of **about 16 to 20 MB** (release build, lto, stripped, measured on 2026-12-07 in CI: 16.3 MiB on macOS ARM64, 17.6 MiB on Linux ARM64, 19.6 MiB on Linux x86-64; 16.7 MB on Windows on 2026-12-02) that runs from any folder: the web UI and images are embedded in it.

`cargo build` (without `--release`) is also optimized (`opt-level = 3`), because the engine is about 20 times slower without optimization. It builds faster; release adds LTO and stripping.

### Running

```bash
cargo run --release
# or run the binary directly:
./target/release/buriti          # Linux / macOS
.\target\release\buriti.exe      # Windows
```

Stop it with `Ctrl+C` (the engines are stopped too).

### Configuration

Everything day-to-day is in the UI. These environment variables are for deployment and development:

| Variable | Effect |
|---|---|
| `BURITI_HOME` | Data folder (default: `buriti-data` next to the executable). |
| `BURITI_PORT` | Force the web UI / API port (default `8421`, fails with a clear message if it is busy). Without it, Buriti reuses the last port it used (saved in `port.txt` in the data folder) and, if that one is busy, takes the next free port and says so in the console. The internal llama.cpp port (`8081` by default, editable in Settings) also moves to a free one automatically. |
| `BURITI_CA_FILE` | A PEM file with extra trusted certificates (for example the root certificate of a company network that inspects HTTPS), **added** to the built-in list for every download. Read at start. **Deliberately not editable from the web UI.** |
| `BURITI_ENGINE` | Path to a `llama-server` binary to use instead of the downloaded one. **Deliberately not editable from the web UI.** |
| `BURITI_KEY_FILE` | Path of the history encryption key. |
| `BURITI_NO_BROWSER` | If set, do not open the browser on start. |
| `BURITI_DIAG` | If set (`1`), the own engine prints timing per weight format and per phase to stderr. |
| `BURITI_NO_BATCHING` | If set (`1`), requests that run at the same time are not merged into one decode pass. Read once per process. |
| `BURITI_NO_REPACK` | If set (`1`), no weight repacking (x86-64 and ARM64); the IQ4_NL repack is ON by default since 0.8.5: `BURITI_NO_REPACK_IQ4NL=1` (or `BURITI_REPACK_IQ4NL=0`) goes back to the old kernel. Diagnostic. |
| `BURITI_NO_WARM` / `BURITI_NO_PREFIX_CACHE` | If set (`1`), no background preparation of the fixed start of the chat after a model loads, and no copy of it kept on disk between runs. |

PowerShell: `$env:BURITI_PORT = "9000"; .\buriti.exe`. Bash: `BURITI_PORT=9000 ./buriti`.

## Development

```
Cargo.toml, build.rs, buriti.rc     package, icon embedding
src/main.rs                         entry point: token, auto-start engine, open browser
src/server.rs                       /api routes, security (token + Host check), file browser
src/config.rs                       settings (editable from the web UI) and paths
src/history.rs                      encrypted history (ChaCha20-Poly1305)
src/search/                         search in your own documents: file walk, passages, encrypted index
src/catalog.rs                      model catalog (metadata + SHA-256)
src/download.rs                     verified downloads (models and the llama.cpp engine)
src/gpu.rs                          best-effort GPU detection
src/engine/                         `Engine` trait + the llama.cpp engine (child process)
src/anthropic.rs, src/ollama.rs     the Anthropic (`/v1/messages`) and Ollama (`/api/...`) API formats over the shared chat core
src/cli/                            the Buriti CLI: command registry, commands, embedded prompt
src/fallback.rs                     visible fall back to llama.cpp when the own engine refuses a model
src/catalog_st.rs, src/st_api.rs    the Safetensors tab: catalog and routes
src/native/                         Buriti's own engine:
    gguf.rs                           GGUF reader (mmap, bounds-checked)
    tokenizer.rs                      BPE and SentencePiece tokenizers, chat templates
    model.rs                          transformer forward pass (single token and batched prefill)
    kernels.rs, neon.rs, vmath.rs     int8 dot-product kernels (AVX2 / NEON), exp, attention
    quant.rs, f16.rs                  dequantization reference, f16 helpers (KV cache)
    quant_ik.rs, ggml_tables.rs       Q2_K, Q3_K and IQ formats (tables from ggml, MIT)
    repack_ik.rs, neon_repack.rs      Q2_K/Q3_K repack (x86-64) and ARM64 sdot/smmla repacked kernels
    kvq8.rs, spec.rs                  8-bit KV cache; prompt-lookup speculative decoding
    batch.rs, multi.rs                continuous batching of the decode step
    mod.rs                            engine glue, sampling, streaming
web/                                UI (HTML/JS, 34 languages), embedded in the binary
tools/                              translation checks (Node.js)
```

### Tests

```bash
cargo test            # 1276 unit tests and 21 integration tests passed on the merged 0.6.0 tree (about 13 min on a warm build; the 13 software-GPU-adapter tests are skipped and run one at a time); 108 diagnostics are ignored
```

The tests compare every kernel with a float reference, check that the batched prefill gives **bit-identical** results to token-by-token processing, and cover the tokenizers. One test uses a small model if available (`BURITI_TEST_MODEL`, default `buriti-data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf`) and skips itself otherwise.

Diagnostics (ignored by default), for example:

```bash
cargo test bench_kernels    -- --ignored --nocapture    # kernel micro-benchmark
cargo test bench_kernels_mt -- --ignored --nocapture    # sustained throughput with 1-4 threads
BURITI_TEST_MODEL=model.gguf cargo test dump_gguf -- --ignored --nocapture   # inspect a GGUF
```

### Contributing

- UI text goes in `web/i18n*.js` in **all** 34 languages (a missing key falls back to English). Translations are AI-generated and need review by native speakers, especially Yoruba, Amharic, Oromo, Igbo, Shona, Hausa, Zulu, Khmer, Papiamento and Haitian Creole.

## Buriti Code (API for code editors)

Buriti serves an OpenAI-compatible API at `http://127.0.0.1:8421/v1` (the port is the one printed at start-up; see `BURITI_PORT`), loopback only. Start the engine with a model first; requests made while it is not `ready` get HTTP 409.

- **Key:** a stable API key is created on first run and stored next to the history key (`%APPDATA%\Buriti\api-key.txt` on Windows). The web UI shows it on the **API** page, where you can also regenerate it. Send it as `Authorization: Bearer <key>`. The `Host` header must be `127.0.0.1:<port>` or `localhost:<port>`.
- **Endpoints:** `GET /v1/models`; `POST /v1/chat/completions` and `POST /v1/completions` (`stream` or not, `temperature`, `max_tokens`, `stop`, and the sampling options `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty` and `seed`; the same seed, prompt and options give the same text on the own engine). `/v1/completions` takes an optional `suffix`: with it, the model fills the gap between `prompt` (code before the cursor) and `suffix` (code after), which is how inline autocomplete works.
- **Token usage:** non-streaming responses always carry `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`; `prompt_tokens` counts the whole prompt, including the part the own engine reuses from its KV cache). Streaming responses carry it only when the request sets `"stream_options": {"include_usage": true}`, as one extra final chunk with `choices: []`, just before `data: [DONE]`; without that option no `usage` is sent. With llama.cpp the counts are the ones `llama-server` reports (on `/infill`, its `tokens_evaluated` and `tokens_predicted`).
- **Tool calling (`tools`), own engine only:** `tools` (type `function`), `tool_choice` (`auto`, `none`, `required` or a named function), assistant `tool_calls` and `role: "tool"` messages for multi-turn, streaming or not. Buriti writes the prompt exactly as the model's own chat template does (Qwen2.5/Qwen3, Llama 3.1+/3.2, Jan, SmolLM3, Phi-4-mini, Granite 3.x, Mistral Nemo, Ministral 3 and Devstral with JSON calls; the XML calls of Qwen3-Coder, Qwen4, Qwen3.5 (official and Ornith) and Granite 4.2 in each model's own layout; MiniCPM5, Laguna, Gemma 4, gpt-oss, DeepSeek-R1-0528 and GigaChat each with their own call format. A real call was read back from MiniCPM5 2B, Jan v3.5, SmolLM3, Ministral 3, Gemma 4 E4B, Phi-4-mini, Granite 3.1, Granite 4.2, Qwen3.5 and Ornith; the others are checked against the prompt of llama.cpp or of the template only (Mistral Nemo, Devstral, Laguna, Qwen3-VL, gpt-oss, DeepSeek-R1-0528, GigaChat). `tool_choice` "required" or a named function is enforced by a grammar for the XML models and refused for the other formats, use "auto") and reads the answer back into `tool_calls`. **There is no guarantee of valid JSON** (no constrained decoding): when the model produces a malformed call, an unknown function or non-object arguments, the raw text comes back as `content` with `finish_reason` unchanged and a top-level `buriti_tool_call_error` field, never an invented call. With `auto`, the call is not constrained. With `tool_choice` `required` or a named function, the call **is enforced** by a grammar built from the function's `parameters` schema: the answer is one call in the model's format with arguments that obey the schema (exactly one call; with `required` on Qwen, several are possible only if the request says `parallel_tool_calls: true`, and small models may then keep calling until the answer is cut). The same schema limits as `response_format` apply (below), and a schema that cannot be enforced is refused with an error. A call cut by `max_tokens` or `stop` is still flagged with `buriti_tool_call_error`. A forced call is only as sensible as the model: the arguments obey the schema, but their values may be wrong. In streaming, plain text flows live and a call is emitted whole in one chunk at the end. `GET /v1/models` reports `buriti_tools` for the loaded model (format, or why it is not supported and what to use). Models without tools in their template (Gemma, Phi, StarCoder2, Llama 3.0, Mistral for now) and the llama.cpp engine get HTTP 400 with the recommendation. **Quality:** tiny models fail often (Qwen2.5 0.5B and 1.5B got a valid call with the right function and argument in 5 of 5 easy single-call prompts, which says nothing about similar tools, nested schemas or several calls); for agents use Qwen2.5/Qwen3 or Llama 3.1/3.2 at 7B/8B or more (expected, not measured here).
- **Constrained JSON output (`response_format`), own engine only:** `{"type": "json_object"}` (any JSON object) or `{"type": "json_schema", "json_schema": {"schema": {...}}}`. The text is built under a grammar, so it is valid JSON that obeys the schema (supported: `type`, `enum`, `const`, `properties`/`required`, `items` with `minItems`/`maxItems`, `anyOf`/`oneOf`, `$ref`). Keywords that cannot be enforced (`pattern`, `minimum`, `maxLength`, `allOf`, ...) are rejected with an error, never ignored. Members come out required-first, alphabetical. Tell the model in the prompt that you want JSON; set a `max_tokens` large enough, because a cut answer is not valid JSON. Not combined with `tools`; the llama.cpp engine rejects it.
- **`logprobs`:** `/v1/chat/completions` takes `logprobs: true` and `top_logprobs` (0 to 20) and answers `choices[].logprobs.content[]` (`token`, `logprob`, `bytes`, `top_logprobs`); `/v1/completions` takes `logprobs` as a number from 0 to 5 and answers the legacy shape (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`, offsets in characters of the returned text). Streaming or not. The values are the log-softmax of the model's raw logits, **before** temperature, penalties, top-k/top-p and the JSON grammar of `response_format`, so the sampled token is not always the first alternative. A token that is only part of a character has its real bytes in `bytes`. The end-of-text token has no entry. Not combined with `tools`, and `echo` is not supported. With the llama.cpp engine the request is passed on and llama-server's own shape comes back (on `/v1/completions` it is not the legacy shape; on chat, thinking text that is not forwarded still has its entries).
- **Images:** `/v1/chat/completions` takes `image_url` content parts with a **base64 data URL** holding a PNG or JPEG (up to 5 MB and 24 megapixels; `detail` `low` sends only the reduced overview). Remote URLs are refused: Buriti never fetches anything. One image per request (remove older ones from the history), in a user message, not together with `tools`. It needs a model and engine that see images: today Buriti's own engine on the CPU with a vision model (the llama.cpp engine does not get images). The image is decoded in a separate process and resized by Buriti, so the pixels are close to, but not identical to, what the chat page sends.
- **Audio transcription:** `POST /v1/audio/transcriptions` (`multipart/form-data` with `file` and `model`; optional `language` as a two-letter code, `temperature`, and `response_format` `json`, `text`, `srt`, `vtt` or `verbose_json`). **WAV only** (PCM or float, 8 to 192 kHz, up to 8 channels; converted to 16 kHz mono by Buriti): compressed files (MP3, Ogg/Opus, M4A, FLAC) are refused, convert them first, for example `ffmpeg -i input.mp3 -ac 1 -ar 16000 audio.wav`. Up to 5 minutes and 25 MB. It needs an audio model (Voxtral Mini) and enough context. The transcription is the answer of an audio chat model to a transcription instruction, so it can differ from what was said; there is no streaming. **Subtitle times are coarse:** the model gives none, so the audio is cut at quiet moments into blocks of up to 30 s, each transcribed on its own, and the times are those of the blocks (no word timestamps).
- **Responses API:** `POST /v1/responses` implements a subset: `input` (a string, or messages with `input_text`/`input_image` parts, `function_call` and `function_call_output` items), `instructions`, `max_output_tokens`, `temperature`, `top_p`, `stream` (with the Responses events), `function` tools with `tool_choice` and `parallel_tool_calls`, and `text.format` (JSON). It stores nothing: `store: true`, `previous_response_id` and `conversation` are refused (send the whole conversation each time), and so are built-in tools, `reasoning`, `background` and other fields it does not implement. As in the chat, the own engine drops the oldest messages when a conversation no longer fits the context.
- **Not supported (rejected with a clear error, never ignored):** `functions` (the old format), `tools` on `/v1/completions`, `n` > 1, remote image URLs.
- **Audio detail:** in Settings you choose how finely audio reaches the model (own engine only): `Normal` (187 tokens per 30 s, as llama.cpp), `High` (375, twice the context, slower) or `Automatic` (High only with a context of 8192 or more and plenty of memory). High kept information that Normal lost in one test; it has been tested very little.
- **Audio in chat:** `/v1/chat/completions` takes one `input_audio` content part (base64 WAV) with an audio model, not together with `tools` or images.
- **Embeddings:** `POST /v1/embeddings` on the own engine (decoder models; `float` or `base64`; L2-normalized; `input` is a text or a list of up to 256 texts). Buriti picks the mode from your RAM and says so in the response (`buriti` field) and at `GET /v1/embeddings/plan`: a dedicated embedding model resident next to the chat model when memory is roomy (download Qwen 3 Embedding from the catalog and it is used by itself; or set `BURITI_EMBED_MODEL` to a .gguf in the models folder, or send its name in `model`), loaded only for the request on a tight machine, or the chat model itself (lower quality) when nothing else fits. BERT-style encoders, token-id inputs and `dimensions` are refused with a clear error.
- **Rerank:** `POST /v1/rerank` orders documents by how well they answer a query (Jina, Cohere v1 and LiteLLM clients can use `{base_url}/rerank`). Models: Qwen3-Reranker 0.6B on the own engine, or BGE reranker v2 m3 through llama.cpp (both in the catalog); scores are 0 to 1, `return_documents` is off by default and `instruction` is an extension. Unknown model names are refused, never mapped. The document search can use it as a second stage (`rerank: true` in `POST /api/search/<id>/query`), but on our 25-question test it gave **no gain** (23 of 25 answered without it, 22 with it), so it is off and has no switch on screen.
- **Choosing the model by name:** the `model` field of `/v1/chat/completions`, `/v1/completions` and `/v1/responses` may name an installed model (the id that `GET /v1/models` lists: a `.gguf` file name, `mlx/<id>` or an installed catalog id). If it is not the loaded one, Buriti swaps to it first (one model at a time; waits for requests in progress; a failed load restores the previous model). An unknown name is refused with `404` and `model_unknown`: it is no longer answered by whatever model is loaded. In Settings you can also set how long each model stays loaded when idle. Not tested with very large models, and a swap can cut a chat that the web page started at the same time.
- **Fill-in-the-middle** needs a model with FIM tokens: the Qwen2.5-Coder family works in both engines. Instruct variants tend to keep generating after the gap; base models stop cleanly. On the own engine the server also ends the completion when the model starts rewriting the text that already follows the cursor, or closes a block that the suffix already closes, and stops at `<|fim_pad|>`, `<|file_sep|>` and similar markers. A prompt that already contains the FIM markers as text (`<|fim_prefix|>...<|fim_middle|>`, as some plugins send it without `suffix`) is understood too. The model to prefer for autocomplete is **Qwen2.5-Coder 1.5B Base** (in the catalog; the Instruct one is for chat).
- **Prompt budget for autocomplete:** every keystroke recomputes the prompt (the KV cache only helps up to the edit point), and prefill on a CPU is slow, so a completion with `suffix` is limited to about **1024 prompt tokens** by default: the prefix is trimmed from its start and the suffix from its end, in whole lines (the text near the cursor is kept). Override per request with the optional field `max_prompt_tokens` (an extension of Buriti, clamped to 64..262144; it also applies to requests without `suffix`, which otherwise are limited only by the context). The cut points move in steps of about 1/8 of the budget, so they do not change on every keystroke (a moving start would invalidate the whole KV cache). On the own engine the budget counts real tokens; with llama.cpp it is an estimate (3 characters per token, so the real prompt ends up a bit smaller).
- **Requests and cancellation:** how many requests run at the same time is a setting (Settings, "Requests at the same time": automatic, one, or up to 8). Each extra one costs another KV cache in memory (the weights are shared) and does not make the computer faster: it lets a short request answer without waiting for a long one. Automatic stays at one on a machine with about 8 GB of RAM or less, with fewer than 4 CPU threads or when computing on the GPU; the own engine on the GPU always runs one at a time. With llama.cpp, the number is passed as `-np`, with the context multiplied so each request keeps the configured size (one means one: llama-server's own default would be 4). A request whose client already disconnected while waiting is dropped without any prefill. For `/v1/completions` **with `suffix`** (never chat) the rule is "latest wins": when a new request arrives from the same client (same `User-Agent`), older requests of that client that are still waiting or have not produced any text yet are ended with an empty, valid completion (editors fire one request per keystroke). Risk: two different programs with the same `User-Agent` asking for autocomplete at the same time would cancel each other. Turn it off with `BURITI_FIM_LATEST_WINS=0`.
- **Try it:**

```bash
curl http://127.0.0.1:8421/v1/chat/completions \
  -H "Authorization: Bearer $BURITI_KEY" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}'
```

For VS Code and JetBrains setup instructions, open the **Buriti Code** page in the web UI.

*Buriti Code is not affiliated with, endorsed by or sponsored by OpenAI, Anthropic, Ollama, Microsoft/GitHub, JetBrains, Continue or Cline. Those names are used only to say which tools or API formats it works with.*

## Three API formats: OpenAI, Anthropic and Ollama

*(0.6.0, merged in the working tree. Tested only against Buriti's own test suite with a fake engine, plus one real-model test per format that is marked ignored; **never against Claude Code, an Anthropic SDK, the Ollama CLI, Open WebUI, Continue or an Ollama library**. The field names and shapes follow the published API documentation as the authors read it, not a capture of real traffic, so a real client may need a field that is missing.)*

All three answer on the same address as the web screen (`http://127.0.0.1:<port>`, loopback only, no CORS, `Host` checked) and use the **same API key**, which is **always required** (the web UI shows it on the API page; `buriti key --show` prints it). Send it as `Authorization: Bearer <key>` or `x-api-key: <key>`. Ollama clients usually send no key: a client that cannot send one cannot use the Ollama routes. Start a model first; without one the requests fail (HTTP 409 on `/v1`, 503 in the Anthropic error shape).

| Format | Routes | How to point a client at it |
|---|---|---|
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`, `/v1/models` | base URL `http://127.0.0.1:8421/v1`, API key = the Buriti key |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens`, `GET /v1/models` (Anthropic shape when the request carries `anthropic-version`) | `ANTHROPIC_BASE_URL=http://127.0.0.1:8421` (no `/v1`), `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`) = the Buriti key, `ANTHROPIC_MODEL` = the loaded model |
| Ollama | `POST /api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version`, partial `POST /api/pull` | host `http://127.0.0.1:8421` with an `Authorization: Bearer <key>` header (for the Ollama Python library: `Client(host="http://127.0.0.1:8421", headers={"Authorization": "Bearer <key>"})`) |

**Anthropic format.** It is a layer over the same chat core as `/v1/responses`, so model swapping by name, tools and images follow the same rules as `/v1`. The names `buriti` and any `claude-...` mean the loaded model. Works: text, system prompts, history, streaming events, `tool_use`/`tool_result` and `tool_choice` (own engine and a model with tool support), base64 images with a vision model (not with tools), thinking blocks for models that think (`budget_tokens` has no effect), `stop_sequences`, sampling options and token counting (own engine only; images are refused there). Refused with a clear Anthropic-shaped error: documents/PDFs, citations, search results, images by URL or file, server tools (web search, code execution), MCP servers, structured output formats and prefilling the assistant answer; `cache_control`, `metadata`, `service_tier`, `anthropic-beta`, `context_management` and `output_config.effort` are accepted and ignored. Known limits: `input_tokens` in `message_start` is 0 (the real count arrives in `message_delta`), thinking blocks carry an empty signature, a stop sequence makes the usage approximate, and pings are not sent during a long prefill. Small local models often struggle with coding agents.

**Ollama format.** `chat` and `generate` stream one JSON object per line or answer at once, and take `options` (temperature, top_p, top_k, min_p, repeat_penalty, presence/frequency penalty, seed, num_predict, stop), `format` (`json` or a schema, own engine), `tools`, `images` and `think`, as far as the model and engine allow. What cannot be done is refused by name (`/api/create`, `/api/copy`, `/api/push`, `/api/blobs`, `/api/delete`, Mirostat, `template`, `context`); options accepted without effect (for example `num_ctx`) are listed in the `x-buriti-ignored-options` response header. `/api/pull` takes only catalog ids (SHA-256 checked); Hugging Face addresses are refused. `keep_alive` is accepted and has no effect; `/api/version` returns Buriti's own version, so a client that gates features on an Ollama version number may misjudge it; `/api/tags` lists the `.gguf` files of the models folder by file name. `POST /api/chat` is shared with the web interface: with the session token it goes to the page, without it to the Ollama route.

*Buriti is not affiliated with, sponsored or endorsed by Anthropic or by Ollama. "Claude", "Anthropic" and "Ollama" are names of their owners, used only to say which API format is spoken; no Anthropic service or model is involved.*

## Command line (Buriti CLI)

*(0.6.0, merged in the working tree. Run by hand on Windows x86-64 only. The commands `run`, `chat`, `transcribe`, `pull`, `quantize` and `engine install` were exercised only against a fake engine and error paths, not with a real model or a real download; the Linux, macOS and ARM builds contain the same code and were not run.)*

The same executable is a command line. Every command is a thin client of the running Buriti: it talks to `127.0.0.1` with the session token, which the instance writes to `cli-session-<port>.json` in the folder of the API key (user profile; mode 0600 on Unix) and deletes on a clean exit. If no Buriti is running, a command that needs one starts a temporary headless instance (no browser, no web screen, no automatic model load) and stops it when the command ends; `ps` and `stop` only report on a running one (exit code 3).

```text
buriti                      web screen + browser + a "buriti>" prompt in the same terminal (when stdin is a terminal)
buriti --no-cli             the same, without the prompt
buriti --cli                only the prompt: no browser, no web screen   (alias: buriti cli)
buriti serve --no-web       API only (/api and /v1), for servers and containers
buriti list                 installed models
buriti search <text>        search the catalogs and Hugging Face (--format, --catalog, --hf)
buriti pull <id|owner/repo> download a model: GGUF, or a Safetensors/MLX folder (catalog id or Hugging Face address), SHA-256 checked
buriti show <model>         what Buriti knows about an installed model
buriti rm <model> [--yes]   delete an installed model
buriti run <model> "text"   answer one prompt, streamed (without a prompt: chat; piped stdin is the prompt)
buriti chat [model]         interactive chat (/bye, /clear, /set, /show, /help)
buriti ps                   loaded model, memory, idle time left
buriti stop                 unload the model
buriti quantize <model> <TYPE> | --estimate   make a model smaller
buriti transcribe <file>    speech to text (--language, --format text|json|srt|vtt)
buriti config get|set <key> [value]   the same settings as the web screen, validated the same way
buriti key [--show] [--rotate]        the API key (printed only with --show)
buriti engine install|status          the llama.cpp package (the alternative engine)
buriti history [--clear|--on|--off]   the commands the prompt remembers (Up/Down in the prompt)
buriti doctor               hardware, versions, folders, ports
buriti version              the version
buriti help [command]       every command, flag and example
```

In a terminal the prompt has line editing (Up/Down for the history of commands, Left/Right/Home/End/Delete). Ctrl+C drops the line you were typing, on an empty line it prints a hint, and a second Ctrl+C in a row on an empty line leaves (exit status 130; in the embedded prompt that also stops the server); while a chat answer is being written, Ctrl+C stops the answer and gives the prompt back. The history is the file `cli-history.txt` in the data folder (at most 500 lines, never the API key; off with `buriti history --off`), and what you type to the model in `chat` is not written to disk. In the embedded prompt there are also `exit` (leave the prompt, the server keeps running) and `shutdown` (stop the server). `--json` on any command prints machine-readable output (one object per line for progress; errors go to stderr as `{"error","code"}`). Exit codes: 0 ok, 1 error, 2 usage, 3 no instance, 4 not found. The API key is never printed unless you ask and never goes on a command line or in the environment, and the CLI's HTTP client ignores proxy variables so the token never goes to a proxy. The full reference, from the same registry as `buriti help <command>`, is the **Buriti CLI** screen of the web page (tests fail if a command has no entry or the reverse). Known limits: no history or arrow-key editing when the input is not a terminal (plain lines), Ctrl+C while a command other than a chat answer runs (a download, a load) still ends the program, `pull` of MLX folders from the CLI is not implemented, and the CLI has no `/load` inside the prompt chat.

## Security and privacy

- The server listens on **127.0.0.1 only**. Each start creates a random session token (sent in the URL fragment and as an `X-Buriti-Token` header), and the `Host` header is checked to block DNS-rebinding attacks.
- Downloads (models and the llama.cpp engine) are accepted **only if the SHA-256 matches**: catalog hash for models, the release `digest` for the engine. Archives are extracted without running anything (zip-slip is blocked).
- The `/v1` API (and the Anthropic and Ollama formats, which are always key-protected, `GET /api/version` included) additionally requires the API key (compared in constant time), sends no CORS headers (a web page cannot call it from your browser), and refuses unsupported features instead of ignoring them.
- The path to the engine binary cannot be changed from the web UI, only through `BURITI_ENGINE`.
- **Company networks (proxy and certificates).** Settings has a proxy address (user and password optional; the password is kept in your user profile, not next to the program, and is never sent back to the page), a list of hosts that skip it, and a *Test connection* button that says whether a failure is the certificate, the proxy, the DNS or a blocked domain. `BURITI_CA_FILE` adds the certificates of a company network to the built-in list; a build made with `cargo build --release --features system-certs` also trusts the operating system's store (off by default). **Security note:** trusting the system store or a company certificate accepts that network's inspection of your traffic. Models stay protected by the SHA-256 built into the program, but the llama.cpp and Whisper packages take their hash from GitHub through the same connection, so a company certificate could replace a file and its hash together. That is why only the built-in list is trusted by default. **Proxy variables of the environment:** if no proxy is typed in Settings, downloads still follow the proxy of the environment. Measured: `HTTP_PROXY` with an `http://` server, in CI on Linux x86-64, Linux ARM64 and macOS (the Settings page says so under the proxy field). `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` of the environment are read by the same library (the CI steps that observe them are written and have not run yet). The operating system's own proxy settings (Windows Internet Settings, the macOS network settings, PAC files) are **not read** by this build: the HTTP library's `system-proxy` feature is off (checked in the dependency tree for every target, not by running a machine with such a setting). On such a network, type the proxy in Settings or set the environment variable. The *Do not use the proxy for* list of Settings applies to the proxy typed in Settings. The servers of Buriti itself on `127.0.0.1` never use a proxy. Tested only against local fake servers and proxies: no real company network was available.
- **Blocked sites and the offline kit.** When a download fails, the message names the site and the kind of failure (certificate, proxy, DNS, blocked, timeout) with a one-line hint; the list of sites Buriti contacts (`huggingface.co`, `hf.co`, `api.github.com`, `github.com` and GitHub's redirect host `githubusercontent.com`) is in Settings > Network, so IT knows what to allow. Where downloads are not allowed, *Save the offline kit list* writes a JSON of every model file with size, SHA-256 and address for the installed version; `node tools/offline-kit.js` prints it as a table and checks a folder of downloaded files (no network access). Models are pointed to, never copied; Buriti's own engine needs no llama.cpp package. The script `tools/offline-kit.js --help` lists what it can do. Tested only against local fake servers.
- Model files are read as untrusted input: the GGUF parser checks bounds everywhere, so a malformed file gives an error, not a crash.
- Chat history is encrypted with ChaCha20-Poly1305. The key is in your user profile. This protects the files from being opened by mistake or from another account or machine; it does **not** protect against someone who already controls your user session.
- Text you type is never interpreted as a special token (no injection of chat delimiters).
- Document search reads only inside the folder you chose (links are not followed), reads PDF and Word files in the isolated child processes, keeps its index encrypted like the history, and breaks anything shaped like a special token in the passages before they reach a model.
- Buriti has no telemetry. The network is used only when you click a download.

## Troubleshooting

- **Windows SmartScreen / antivirus warning:** the executable is not code-signed yet, so Windows may warn on first run. Release binaries built in CI with MSVC are planned.
- **Firewall prompt:** both servers bind to `127.0.0.1`, so you can safely block outside access.
- **Errors or an empty page after restarting Buriti:** the session token changed; open the new URL printed in the console.
- **No favicon:** browsers cache favicons per address for a long time; try a private window or clear site data for `127.0.0.1:8421`.
- **Port already in use:** Buriti takes the next free port by itself and prints the one it chose (it remembers it in `port.txt`). Set `BURITI_PORT` to force a specific port. If you use the API from an editor, update the URL when the port changes.
- **Slow replies:** choose a smaller model (see Tips), lower the context size, or use the llama.cpp engine.
- **The own engine refuses a model:** the message says why (unsupported architecture or weight format). With the llama.cpp package installed Buriti now switches to it by itself for that model and says so (see [Models and engines](#models-and-engines)); without the package the screen offers the install button.

## Checked on other systems (CI, 2026-12-06)

One manual round of workflows on GitHub-hosted virtual machines: Linux x86-64, Linux ARM64 and macOS Apple Silicon (a virtual M1), each run once. Every timing came from shared, noisy machines and is **not** a speed claim. Since 2026-12-09 the main CI also runs on Linux ARM64 and macOS Apple Silicon on every push. If you have a real Mac or Linux machine and want to help, [MACOS-TEST.md](MACOS-TEST.md) and [LINUX-TEST.md](LINUX-TEST.md) are prompts you can hand to your own Claude: they list what CI cannot check (real hardware, Metal/Vulkan, a real terminal, Safari/VoiceOver, memory, third-party API clients).

**What passed there (measured):**
- The release build, the first run (keys in the user profile with mode 0600, data folder, port fallback, loopback only), 300 chat requests per platform with every one answered, model swaps by name, the idle unload and the wake-up.
- Download paths against our own servers: proxy (with and without login, `NO_PROXY`, CONNECT), TLS with a throw-away certificate authority, 13 kinds of failure with the expected error code, an interrupted split download resumed from the partial file.
- One vision model (SmolVLM 500M) called a red square red and a green square green on both routes; document search gave the same hit counts on the three systems on a small synthetic corpus; the documents watcher saw added, changed and removed files and updated by itself.
- The greedy answers of the own engine, the F16 error test and the converter output; the model-answer differences between systems come from the order of float sums and from the platform's `sin`/`cos`; the error against F16 was the same on the three systems, measured on one model and one quantization format only.

**What it does not cover:** use of the app by a person; Windows; any GPU; models of 5 GB or more except one 7B model (Mistral) on Linux; most vision and audio models; MLX folders with real models on a Mac; a real company network (proxy, TLS inspection, firewall); speed; hours of use. Memory observations from one run (RSS after several model swaps and after the idle unload) are noise, not a measured leak or a clean result. The browser checks (Chrome, Firefox, Safari) found three problems in the test lab itself, fixed in the repository and not yet re-run.

## Limitations

- GPU: both paths (the own engine's `wgpu` and the llama.cpp Vulkan build) were measured on one low-end GPU only (NVIDIA 940MX). Images are not offered while the own engine runs on the GPU.
- MXFP4 and gpt-oss: the own engine has the MXFP4 kernels (AVX2, generic and NEON) and the gpt-oss architecture (experimental, see the model table); the NEON path of MXFP4 was not run with a gpt-oss model on ARM hardware, the 120B was never loaded, and the own engine does not offer tools, logprobs or a reasoning-effort choice for it.
- Own engine: see [Models and engines](#models-and-engines) for what it does not run yet. On ARM64 the NEON kernels were validated by emulation, cross-compilation and a built-in self-test, and since 2026-12-06 they also ran on real ARM64 machines in CI (Linux ARM64 and a virtual Apple M1): the error against the F16 model matched x86-64 within the measured spread, but the order of the sums differs, so greedy answers can differ from x86-64 after some tokens. Their speed was measured once on shared CI runners (development build, Q4_K_M, one run per model): on Linux ARM64 (Neoverse-N2, 4 threads) the own engine reads the prompt at 21 to 43% and generates at 48 to 53% of llama.cpp for Qwen 2.5 0.5B, Qwen3 0.6B, Llama 3.2 1B and Gemma 3 1B (and 35% and 45% for the Granite 3B MoE); on a virtual Apple M1 it is lower and noisy (about 12 to 25% and 27 to 62%); on x86-64 the same four models run at 106 to 168% (prompt) and 98 to 132% (generation). So the speed statements of this page are about x86-64; on ARM64 the own engine is correct but clearly slower than llama.cpp, and llama.cpp is the better choice there for speed.
- MLX models (see [Models and engines](#models-and-engines)) were built and tested on Windows with test fixtures. In CI, on a macOS Apple Silicon runner, real Qwen3 MLX models (4-bit and 8-bit) were loaded and answered a question, but nobody has used them by hand on a Mac, and the 2, 3, 5 and 6-bit widths and the folder and address import have not run on a real Mac.
- No pre-built binaries, installer or code signing yet.
- Tested by hand on one Windows machine so far; Linux x86-64, Linux ARM64 and macOS Apple Silicon only through one CI round (see [Checked on other systems](#checked-on-other-systems-ci-2026-12-06)).
- No editor plugin has been tested end to end.
- **What 0.6.0 does not cover (honest list):**
  - Nothing of 0.6.0 ran on a Mac or on real ARM hardware. The ARM64 repacked kernels (`sdot`/`smmla`) are correct by emulator and tests only: no speed was measured, and the ARM64 speed numbers above are those of 0.5.2. The macOS memory release after an idle unload (`malloc_zone_pressure_relief`) was written without a Mac and is untested.
  - No real Claude Code, Anthropic SDK, Ollama CLI/library, Open WebUI or Continue client was tried against the new API formats.
  - The new screens (Buriti CLI, the Safetensors sub-tab, the fall back line, the Anthropic and Ollama cards, the 8-bit KV and speculation settings) were never rendered in a browser and not tested with a screen reader or the keyboard; their texts exist in English and need the 34-language review.
  - Continuous batching: identity proven, throughput gain measured only on a loaded machine (n = 2 not proven); not for MoE, StarCoder2, Qwen3.5, gpt-oss, media or the GPU.
  - The Qwen3.5 checkpoint ring (a restart point every few thousand tokens, so an edit inside a long prompt does not recompute everything) was tested on synthetic models only; the KDA recurrence kernel is synthetic only (no model file, nothing marked native).
  - The full test suite ran once on the 0.5.3 tree; the later 0.6.0 pieces ran their own filtered tests. Several 0.6.0 CI workflows have not run yet.

## License

Buriti is open source, licensed under the [Apache License 2.0](LICENSE) (SPDX: `Apache-2.0`).

In plain words (the license text is what counts; this summary is not legal advice):

- You may use, study, modify and share Buriti, including commercially.
- Copies and derived works must keep the license and the attribution notices of the [NOTICE](NOTICE) file, and say which files were changed.
- The license includes a patent grant. It does not grant rights to the Buriti name or logo.
- It comes as is, without any warranty.

Copyright 2026 Petrim Tecnologia da Informação ([petrim.com.br](https://petrim.com.br)). Versions published before 2026-11-30 were released under the PolyForm Noncommercial License 1.0.0.

### Third-party licenses

- **Models have their own licenses**, independent of Buriti's, and Buriti's license does not change them. Some require attribution, restrict certain uses or forbid commercial use (the catalog marks these as non-commercial). The catalog shows each model's license as a summary; read the full terms on the model's card before using it commercially. Models you point Buriti at are used where they are and keep their own terms.
- **Dependencies:** on 2026-11-23, the license field of all 254 crates from the registry listed in `Cargo.lock` was checked (read from their `Cargo.toml`): every one is permissive (MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0 and similar, or a dual license that includes a permissive option). This is a check of the declared licenses, not a legal audit, and redistributing a build requires carrying their notices.
- **llama.cpp** (MIT license) is downloaded by the app on request and is not bundled in this repository.
- **ggml** (MIT license, part of llama.cpp): the lookup tables and block layouts of some quantization formats are included in the source; see [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).

## Acknowledgements

Buriti builds on the ideas and file formats of [llama.cpp](https://github.com/ggml-org/llama.cpp) and the GGUF format, and its engine is checked against llama.cpp. The name comes from the buriti palm.
