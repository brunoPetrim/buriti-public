GOLDENS OF validate-models: what they are and how to record one again (written 2026-12-09 from D161, D174-D176, D187 and the files themselves)

Two golden sets exist. A run is compared with ONE of them (the `--golden-dir` argument of tools/models-run.js; the workflow picks it):
  tools/fixtures/models/          the DEFAULT route of the program: no diagnostic variable. RoPE sine/cosine come from the platform's f32 call.
                                  30 files: the 11 families of FAMILIES in tools/ci-models.js and 19 quantization formats of Llama 3.2 1B.
  tools/fixtures/models-ropef64/  recorded with BURITI_ROPE_F64=1 (RoPE sine/cosine in f64, D176). Used only when the workflow input rope_f64
                                  is ticked. Only Qwen3 0.6B, Llama 3.2 1B and Mistral 7B v0.3 were recorded by the owner (see its own README
                                  for the families added later, if any).

HOW THE DEFAULT SET WAS RECORDED (the golden files say it in `recorded.how`; D161)
  - Date 2026-12-04, the owner's Windows 10 x86-64 machine (i7-7500U, AVX2, CPU only).
  - A COPY of the debug executable (dev profile = opt-level 3) built from the working tree of that morning, before D161.
  - BURITI_ROPE_F64 NOT set, and no other BURITI_* diagnostic variable (no BURITI_NO_REPACK, BURITI_FORCE_GENERIC, BURITI_NEON_MODE...).
    Evidence that the set is the f32-RoPE route: D176 measured, on the same machine, 0.000 max |dlogprob| between a fresh default run of
    Qwen3 0.6B Q4_K_M and this golden, and 0.3275 with BURITI_ROPE_F64=1. The kernels were whatever the program picks by itself on that
    CPU (AVX2 path, with the Q4_K/Q6_K repack on, which was the default then).
  - One command per file, from the repository root, every file first hashed against src/catalog.rs (or formats.json):
        node tools/models-run.js run --bin <copy of the exe> --file <model.gguf> --label <catalog id> --sha256 <64 hex of the file> \
             --kind family --id <catalog id> --record
    (`--kind format --id <label>` for the Llama 1B formats). `--record` writes tools/fixtures/models/golden-<label>-<first 12 of the SHA-256>.json;
    without it the same command compares with the golden of that SHA-256 and writes the verdict to ci-out/models/<label>.json.
  - What the run does (tools/models-run.js): starts the program on 127.0.0.1 with a temporary data folder and a free port, selects the own
    engine with the processor forced to cpu, waits until the model is ready, asks the 3 prompts of prompts.json (ids capital, code, pt)
    through POST /v1/chat/completions with stream false, temperature 0, max_tokens 24, logprobs true, top_logprobs 5. NOTHING else is sent, so
    the chat defaults apply (repeat_penalty 1.05, top_k 20, top_p 0.8 in the /v1 chat path): the golden records the path users actually use,
    NOT pure greedy on the raw logits. That is why a divergence can be "sampler-adjusted" (see tie_class in tools/ci-models.js).
  - A token is identified by the first 8 hex characters of the SHA-256 of its BYTES (the API returns bytes, not ids); the file keeps the
    log-probability, the 5 best alternatives and a 40-character excerpt per position; no model text beyond that and no local path.
  - Reproducibility check used by the owner: record twice; the two files must be identical (D161, D187).

HOW TO RECORD ANOTHER FAMILY (never edit an existing golden: add a new file)
  1. Take the exact catalog file (SHA-256 equal to src/catalog.rs). The tool does NOT check it: `node tools/ci-models.js check` flags a golden whose
     SHA-256 is no file of the catalog. `--record` overwrites a file of the same name: record into an empty folder (`--golden-dir`) and copy only the new file.
  2. Build the program (cargo build --bin buriti; the dev profile is fine for goldens, the CI uses release+LTO: that confound is known).
  3. Default set: run the command above with NO BURITI_* variable. rope_f64 set: BURITI_ROPE_F64=1 and --golden-dir tools/fixtures/models-ropef64.
  4. Run it twice and compare the two files byte for byte; node tools/ci-models.js check must pass.
  5. Say in `recorded.how` the machine, the build and the variable (the tool writes a generic text; edit it before committing).
  `node tools/ci-models.js check` lists the families that have no golden in each set (it is also printed in the validate-models report).
