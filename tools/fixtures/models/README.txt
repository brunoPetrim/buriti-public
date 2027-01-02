GOLDENS OF validate-models: what they are and how to record one again (written 2026-12-09 from D161, D174-D176, D187 and the files themselves)

Two golden sets exist. A run is compared with ONE of them (the `--golden-dir` argument of tools/models-run.js; the workflow picks it):
  tools/fixtures/models/          the DEFAULT route of the program: no diagnostic variable. RoPE sine/cosine come from the platform's f32 call.
                                  30 files: the 11 families of FAMILIES in tools/ci-models.js and 19 quantization formats of Llama 3.2 1B.
  tools/fixtures/models-ropef64/  recorded with BURITI_ROPE_F64=1 (RoPE sine/cosine in f64, D176). Used only when the workflow input rope_f64
                                  is ticked. Only Qwen3 0.6B, Llama 3.2 1B and Mistral 7B v0.3 were recorded by the owner (see its own README
                                  for the families added later, if any).

RE-RECORDING OF 2026-12-13 (owner authorization; D241): the 19 files `golden-llama3.2-1b-*` (the quantization formats) were recorded AGAIN, because the
IQ1_S, IQ1_M and IQ2_XXS files of 2026-12-04 no longer matched the program on the same machine. Each was recorded twice (identical) with a copy of the
dev-profile executable of the 0.8.2 working tree, and compared with llama.cpp (D241). The previous 19 are kept in tools/fixtures/models-archive-2026-12-04/
(not exported). The 11 family goldens were NOT re-recorded. The rule "never edit an existing golden" below still stands: a re-recording needs the owner's say-so
and the old files go to an archive folder.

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

PROVENANCE OF EVERY NEW GOLDEN (added 2026-12-09, n1; so that a golden can always be reproduced)
The Llama 3.2 1B drift of D216/D221 could not be traced because the file said only "a build of the working tree of 2026-12-04". From now on,
every golden you record (in either set, and convert-golden.json) must carry the facts below in `recorded.how`; the tool writes a generic
sentence, so edit the file before it is committed and record each fact:
  1. SOURCE: the commit hash of the tree the executable was built from (`git rev-parse HEAD`), or, when the tree had uncommitted changes (the
     owner's usual case), the hash of the tree: `git stash create` prints a commit for it, or hash the sorted list of `git ls-files -s`
     plus `git diff HEAD | sha256sum`. Never "the working tree of <date>" alone.
  2. BINARY: the SHA-256 of the exact executable that was run (`certutil -hashfile <exe> SHA256` on Windows, `sha256sum` elsewhere), its
     profile (dev = opt-level 3, or release+LTO) and the Rust version (`rustc -V`) plus the target triple.
  3. MACHINE: operating system and version, CPU model, the instruction sets the program selected (AVX2/F16C, NEON mode; the first lines of
     the engine log say it), the number of threads, and whether the processor was forced to cpu.
  4. ENVIRONMENT: every BURITI_* variable that was set (or the words "none set"): BURITI_ROPE_F64, BURITI_NO_REPACK, BURITI_NO_REPACK_Q6,
     BURITI_FORCE_GENERIC, BURITI_NEON_MODE, BURITI_FLOAT_ACT, BURITI_ACT_GGML, BURITI_PREFILL_BATCH, BURITI_MM_*. Also the BURITI_HOME
     settings that change the run (threads, context length) if they were not the defaults.
  5. MODEL: the SHA-256 of the .gguf (it is in the file name and must equal src/catalog.rs or formats.json) and where the file came from.
  6. CHECK: the date, and the command line (with `--golden-dir` if it was not the default), and "recorded twice, byte-identical" (or say
     it was recorded once).
When a later run drifts from a golden, rebuild the SOURCE of item 1 and run it the way items 2 to 4 say before blaming the code: the drift of
D216/D221 can only be settled by that comparison. Do NOT re-record an old file to make a run pass: add the new golden under a new name and
keep the old one, so that both builds stay comparable.

HOW TO RECORD WITH THE PROVENANCE (added 2026-12-10, s1; D223 item 4)
  Since this date `--record` writes most of the provenance list above by itself, into `recorded` (nothing third-party is run; the tool only reads):
    executable_sha256, executable_bytes   SHA-256 and size of the file given in --bin, computed in Node
    buriti_env                            the BURITI_* variables set in the process (a value that looks like a path is written as "<set, value not recorded>")
    host                                  node version, OS, OS release, CPU architecture
    model_sha256_argument                 the --sha256 given (null when the tool had to compute it); the file name and size are in `model`
    command                               the command line, with paths and free text replaced by <bin>, <file>, <how>...
    date                                  --date, else today
    source                                --source <commit-or-tree-hash>; the tool CANNOT know it. Without it a WARNING is printed (and kept in the
                                          run's notes), the golden is still written and `source` is null: add it before committing.
    how                                   --how "<text>" or --how-file <path>, stored VERBATIM. Without them the old generic sentence is written
                                          (edit it). Say in it: machine and CPU, the profile and rustc, the instruction sets the engine log shows,
                                          "recorded twice, byte-identical", where the .gguf came from.
  The exact command (one line per file; run it twice and compare the two files byte for byte):
        node tools/models-run.js run --bin <copy of the exe> --file <model.gguf> --label <catalog id> --sha256 <64 hex of the file>              --kind family --id <catalog id> --record --golden-dir <empty folder> --source <git rev-parse HEAD, or the tree hash>              --how "Windows 10 x86-64, i7-7500U (AVX2/F16C), dev profile (opt-level 3), rustc 1.xx, recorded twice byte-identical, file from <where>"
  The same options exist for `convert --record`. Goldens recorded before this date have none of the new fields and stay valid: `node tools/ci-models.js
  check` validates them only when they are present (source = 7 to 64 hex, executable_sha256 = 64 hex, buriti_env keys BURITI_*, host with node/os/arch).

TWO MORE DEEPSEEK-R1 DISTILLS (prepared 2026-12-09 by agent v1; NOTHING recorded yet)
  Files (unsloth, Q4_K_M; the catalog entries are in src/catalog.rs with native false):
    deepseek-r1-0528-qwen3-8b   DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf   5,027,785,216 bytes  sha256 a86349a4180c4e6bb43f874c29c404fa2be3f90b15509bd6d86f697dba724ec1
    deepseek-r1-distill-qwen-7b DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf 4,683,073,248 bytes  sha256 78272d8d32084548bd450394a560eb2d70de8232ab96a725769b1f9171235c1c
  WHEN: only AFTER (1) the owner-authorized llama.cpp comparison passed (tools/compare-deepseek-r1-new.ps1) and `native` was flipped to true,
        and (2) the YaRN dense path (src/native/gptoss/yarn.rs::dense_pair_freqs, used by model.rs for the R1-0528 file) is in the tree the
        golden is recorded from. A golden recorded before either would freeze an engine that is not validated.
  HOW (same as "HOW TO RECORD ANOTHER FAMILY" above, default set, no BURITI_* variable, empty --golden-dir, then copy only the new file):
        node tools/models-run.js run --bin <copy of the exe> --file <model.gguf> --label <catalog id> --sha256 <64 hex above> \
             --kind family --id <catalog id> --record --golden-dir <empty folder>
        record twice and compare the two files byte for byte; node tools/ci-models.js check must pass.
  BUILD: do NOT record from the debug build of an agent's working tree. Use a build of the merged tree after the lead's full test run, the same
        way as the 2026-12-04 set (a copy of the exe, so a later rebuild cannot change it), and say in recorded.how the machine, the commit and
        that no diagnostic variable was set. A debug (dev profile = opt-level 3) build is what the existing goldens used; the CI uses release+LTO
        and that confound is known (see above), so a golden recorded from a debug build is only valid for the debug-vs-release known confound.
  PROMPTS: the 3 prompts of prompts.json run through /v1/chat/completions; for these two models the answer starts inside <think>, so 24 tokens
        are mostly reasoning text: that is fine for a regression golden (it pins the logits path), and it says nothing about answer quality.
  FAMILIES (tools/ci-models.js): NOT added. Both files are 4.7 to 5.0 GB; add them only if the CI machine has the disk for one more download
        (the OLMoE family at 4.2 GB is already marked as tight on the 7 GB macOS machine).

GOLDENS ADDED ON 2026-12-16 (0.8.4; D265): 8 files, each recorded TWICE and byte-identical, for the models that the "Help us" battery offers: granite-4.2-3b, smollm3-3b, sea-lion-v4-4b, minicpm5-1b, minicpm5-2b, qwen3.5-4b, jan-v3.5-4b and ornith-1.5-9b (all Q4_K_M; the SHA-256 of each file equals src/catalog.rs). Recorded with a COPY of the dev-profile executable of the 0.8.4 working tree (the SHA-256 of that executable, the CPU, the Rust version and the commit it sat on are in each file, `recorded.how`), no BURITI_* variable set, on the owner's development machine. They are in the DEFAULT set only (no rope_f64 set was recorded). GigaChat 3.1 has NO golden: three attempts failed for reasons of the recording tool and of the machine (Node's 300 s wait for the first byte, a 10 min wait for the engine, then a model load that did not finish in 29 min on a saturated disk); see ROADMAP 0.8.5. `tools/models-run.js` now talks to the program with node:http (no 300 s limit) and waits up to 30 min for the engine.

OTHER ACCEPTED ANSWERS OF A FILE (`alternatives`; 2026-12-25, rules of round a74, 2026-12-30)
A golden is ONE answer, recorded on Windows x86-64 with AVX2. Some files give other tokens on another class of machines every time, because two
choices are close at one token and the sums run in another order there (ARM64 with NEON, x86 without AVX2). Such a run is not a defect and
should not show as a finding on every report, so a golden may carry other accepted answers:
  "alternatives": [
   {"family": "ARM64",                  the class of machines; the reports say "same as the accepted answer for ARM64"
    "machines": "...",                  which machines gave it (required)
    "source": "...",                    the run id or the day of the report it was taken from (required)
    "threshold": 0.3,                   a number above 0 and at most 0.5 (required; see the rule below)
    "note": "...",                      why it is accepted, in words (required)
    "prompts": [ {"id": "pt", "tokens": ["5dd272b4", ...]} ]   only the prompts that differ; a token is its key or the whole entry of a golden
   }]
Rules, the same in tools/ci-models.js (altProblems) and in src/helpme/golden.rs (alt_problems):
  - It is EXACT tokens, never a tolerance. A run is the accepted answer of a class only when every prompt equals it token for token; a prompt
    the alternate does not list must equal the main answer. A run that equals neither stays a finding, with the verdict of the main answer.
  - An alternate without family, machines, source or note is REFUSED: never compared, listed as refused in the report, and
    `node tools/ci-models.js check` and the tests fail for a file that carries one.
  - At the first token where the alternate leaves the main answer, the log-probability gap between the two choices must be known (the smaller
    of what each side recorded; with keys only, what the main answer recorded), not negative (a negative gap is a sampler decision, not a
    tie) and BELOW the stated threshold. The threshold is part of the file so that the reader sees how close the two choices were; 0.05 is
    what the reports call a near-tie, and nothing above 0.5 is taken. The Qwen3 0.6B alternate of 2026-12-25 has a gap of 0.3179 (it was
    written as "a near-tie" then; its threshold now says 0.35).
  - Record one only when the SAME different tokens came from more than one machine of the class (otherwise it is the result of one machine).
How to add one from a report: a run that differs prints `keys of this run` (validate-models) or `keys of prompt '<id>' in this run` (the
"Help us" battery): 24 keys of 8 hex digits. Then, from the repository root:
    node tools/ci-models.js alt tools/fixtures/models/<golden>.json --family ARM64 --machines "<which>" --source "<run or day>" \
         --note "<why>" --threshold <n> --prompt <id> --keys <k1,k2,...>            (prints the token and the gap; add --write to change the file)
The command reads the gap from the main answer's own list of choices, refuses what the rules refuse, leaves every byte before the alternate
as it is and parses the file again before writing. This is the one edit of an existing golden that is allowed: the main answer is not touched.

THE ALTERNATES OF 2026-12-31 (round a75), ALL WRITTEN WITH `ci-models.js alt` FROM THE KEYS OF A REPORT
  golden-aion-1.0-2.3b      'macOS ARM64 (Apple M1)': prompt code, token 11; gap 0.1444 on the main answer's side and 0.0422 on the run's side;
                            drift before it 0.0414; threshold 0.15. From validate-models #35 (run 53006331468), seen again in validate-helpme #9.
  golden-qwen2.5-0.5b       'Apple M5': prompt code, token 2; gap 0.0868 / 0.0663; drift before it 0.0311; threshold 0.1. From ONE Help us report
                            of a real Apple M5 (Buriti 0.9.11), not a CI run.
  golden-tinyllama-1.1b     'Apple M5': prompt pt, token 0 (the FIRST token: the whole answer is another one, 22 tokens instead of 10);
                            gap 0.1566 / 0.1063; threshold 0.2. Same report.
  With keys only the tool reads the gap on the main answer's side (the first number), so the threshold is above it.
NOT WRITTEN, AND WHY (the rule was not bent):
  - A SAMPLER DECISION (one side emitted a token that is not the top of its own raw list, so the smaller gap is negative) is refused by the
    rule: AfriSLM 2B on Linux x86-64 and ARM64 (pt, token 7: +1.3105 on the main side, -0.8444 and -0.9731 on the run's), Nemotron 3 Nano 4B
    on Linux ARM64 (pt, token 3: -1.1915), and on the Apple M5 MiniCPM5 1B (capital, 17: -1.2986), Gemma 3 1B (code, 16: -1.3161) and
    Gemma 2 2B (code, 17: -0.8767). The raw gap is not the gap the sampler saw (repeat penalty 1.05).
  - Gemma 3 270M Q8_0 on Linux ARM64 (pt, token 6, gap 0.2726) qualifies by its numbers, but the public report line was cut after 5 of its
    tokens: the next validate-helpme run of that model prints them and the alternate can be written then.

THE SAMPLER SETTING OF A RECORDING (round a76, 2027-01-01): THE PLAIN FIRST CHOICE
  Why: temperature 0 on the chat route of the own engine is NOT the raw first choice. Its default applies a repeat penalty of 1.05 to every
  distinct token of the last 64 (the prompt included) before the pick, while the log-probabilities of these files are the raw ones. An old
  recording can therefore hold a token that is not the top of its own list (42 of the 58 files of this folder did: `node tools/ci-models.js
  sampler` lists them), and where two machines part at such a place the raw gap is negative and the rule of the alternates refuses it.
  Now: prompts.json says `"sampler": "plain"` and `"sampler_request": {"repeat_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0}`
  (request fields the /v1 route already had). The recorder (tools/models-run.js), validate-models and the "Help us" battery all send these
  fields with the 3 prompts, so every token is the argmax of the raw logits. A file says how it was recorded in `settings.sampler`
  ("plain"; a file WITHOUT it is an old recording). A run says it in `sampler`.
  - A file and a run of different settings are NEVER compared: the verdict is "recorded with the old setting, not compared" (a state of its
    own in the reports, never a difference and never a failure).
  - A file marked plain must hold only first choices and must carry `reproduced` (`ci-models.js check` refuses it otherwise).
  - A new recording is made TWICE into two scratch folders (`--golden-dir`), never into this folder, and takes the place of the old file
    only through `node tools/ci-models.js adopt <first.json> <second.json> --write`, which refuses unless the two runs gave the same keys.
  - The alternates of the old file were tokens under the old setting: `adopt` moves them verbatim to `stale_alternatives` (never compared;
    they are the list of machine classes to look at again). A new alternate comes from the keys of a run made with the current tools and is
    marked `"sampler": "plain"` by `ci-models.js alt`; in a plain file an alternate without that mark is refused.
  - The keys of a run that differs are printed on SHORT lines, `keys <first 12 of the SHA-256> <prompt> 1/2: ...` and `2/2: ...` (at most
    150 characters, so the cut of a CI notice takes none away): give `alt` one `--keys` per line, in order.
  - Files above 5 GB (Ornith 1.5 9B today) cannot be recorded on the owner's laptop: they keep the old recording and are not compared.
