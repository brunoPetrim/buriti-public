mod advisor;
mod agent; // an agent that works in steps with ticked tools, owner only (a64, ROADMAP 87)
mod anthropic;
mod attach;
mod audio;
mod tts; // Portuguese text to phonemes for the audio generation (a40, fork D)
mod memavail; // available memory with a macOS fallback (a40: sysinfo answered 0 on a real Mac)
mod audiogen; // text to speech engine: the Kitten TTS 2 family in the own engine (a40, fork T2); needs `mod onnx;` and `mod tts;` registered by the lead
mod audiogen_api; // audio generation (text to speech): routes, POST /v1/audio/speech (a40, fork T3)
mod audiogen_catalog;
mod audiogen_store;
#[cfg(test)]
mod audiogen_api_tests;
mod autostart;
mod one_time; // the address given to the browser carries a one-time code, not the session token (a63)
mod instance;
mod tray_texts;
mod catalog;
mod catalog_mlx;
mod catalog_st;
mod child_guard;
mod winacl; // Windows: key files that only their owner opens, the counterpart of the 0600 of Unix (a63)
mod heavy; // lanes of the expensive routes: how many run at the same time, the network apart from the owner (a63)
mod hardening; // memory cap of reader children, scrubbed environments, absolute helper paths, safe .html results (a54)
mod netguard; // connection cap and timeouts of the HTTP servers (a54, NET-09)
mod clef_api; // POST /v1/systemone: typed decisions of a Clef decision model (a40, fork B)
#[cfg(test)]
mod clef_api_tests;
mod cli;
#[cfg(test)]
mod ci_report_tests;
mod config;
mod convstate;
mod ctxpolicy;
mod lan;
mod linktest;
mod docx;
mod download;
mod embeddings;
mod engine;
mod errcode;
mod fallback;
mod fim;
mod fit;
mod fit_api;
#[allow(dead_code)] // `enabled_tools` and `call` are for the agent loop (a64)
mod media_order; // where pictures and sound sit in the text of a request that has both (a69)
mod metrics; // GET /metrics: counts for monitoring programs (a70)
mod mcp; // MCP client: tools of other programs and servers, off by default, owner only (a64, ROADMAP 86)
mod lowprec; // what 8-bit floating point would do to the weights of the chosen file (a72, DS-7): GET /api/lowprec/model
mod memory_panel; // "Memory of this conversation" and the expert-load view (A55 DS-1, DS-6): GET /api/memory/*
mod fit_data;
mod fit_speed; // how slow a model that does not fit in memory will be: an upper bound from the disk (a44)
#[cfg(test)]
mod fit_speed_tests;
mod forced;
mod fsafe;
mod gpu;
mod gpu_ui;
mod grammar;
mod hf;
mod helpme;
mod imagegen;
mod forecast; // the next values of a spreadsheet column, with Chronos-3 in the own engine (a71)
mod diar; // who spoke when: segmentation, speaker vectors and clustering in the own engine (a70)
mod imgtools; // background removal (U2-Netp) and upscaling (Real-ESRGAN) in the own engine (a56)
mod videogen;
mod hfmodel;
mod history;
mod devlog;
mod devpanel;
mod idle;
mod residency;
mod resident;
mod pipeplan;
mod machines_api;
mod pipeline_run;
mod stage_client;
mod stage_service;
mod image;
mod imatrix;
#[allow(dead_code)] // the generic chat path (A33) uses part of it; the rest is the interpreter API
mod jinja;
mod jsonschema;
mod llama_opts;
mod lora_api;
mod lora_pick; // the adapters that a request chooses (a70)
mod quantize_errplan_api; // the plan by measured error of the "make smaller" window (a55-quant)
mod connect_api; // one click to connect Claude Code: POST /api/connect/claude-code (a44)
#[cfg(test)]
mod quantize_api_tests;
mod lora_child;
mod lora_data;
mod lora_tools;
mod lora_job;
mod lora_join;
mod lora_train_api;
mod logprobs;
mod mlx_api;
mod mlx_hf;
mod st_api;
mod named_models;
mod netcfg;
mod netfail;
mod attest; // verifies the attestation (Sigstore bundle) of a release file with this project's own code (round a73)
mod update; // "check for a new version": asked by the person in Settings, never by itself (round a73)
mod native;
mod offline_kit;
mod ollama;
mod ollama_delete; // A35-DECIDE: DELETE /api/delete
mod onnx; // a small pure-Rust ONNX interpreter for the TTS models (a40, fork T1a)
mod openai;
mod v1_swap;
mod page_files; // one text file per language, gzip and ETag of the page files (a68)
mod webdev;
mod embed; // the page files and the catalog rows: compiled in, or read from the repository in a BURITI_NO_EMBED program (a69)
mod import_chats;
mod organize;
mod organize_api;
mod parallel;
mod pdf;
mod pdf_scan;
#[allow(dead_code)] // API for the Models tab (D123); the server wiring comes from the main session
mod quantize;
mod recipes;
mod health; // the hardware: what it is, how it is, what was running when it stopped; owner only (a72): /api/health
mod remember; // facts the person saved about themselves, used across conversations; off by default, owner only (A64): /api/remember
mod compare;
mod distill;
mod batchjob; // many prompts through the batched decode path, with layer streaming when it is on (P13, a56): /api/jobs/batch
#[allow(dead_code)]
mod grpo;
mod guard;
mod sheetq;
mod sheets;
mod interp; // a restricted language for data analysis, run in a child process (a55)
mod report;
mod rerank;
#[cfg(test)]
mod rerank_tests;
mod runlog;
mod answer_now; // the "Answer now" button of the chat (A64): /api/answer-now
#[cfg(test)]
mod runlog_tests;
mod reasoning_effort;
mod responses;
mod photos;
mod search;
mod server;
mod split;
mod tinytrain; // a mini-DeepSeek trained from zero: blocks with a hand-written backward, AdamW and checkpoints (a72, DS-8a and DS-8b); no command or route yet
mod tools;
mod transcribe;
mod tray;
mod tray_linux;
mod dbus_wire;
#[allow(dead_code)] // the FFI half exists only on macOS; the pure half is tested everywhere
mod tray_mac;
mod translate;
mod translate_afrislm;
mod translate_hymt;
mod translate_langs;
mod translate_opus; // the Opus-MT models of the Translate window (a71)
mod translate_tiers;
mod translate_tiers_data;
mod translate_typed;
mod tinydata; // data of the tiny from-scratch trainer: BPE vocabulary trainer, text loader, token file, batches (a72, DS-8c)
mod v1_files; // /v1/files: files sent once and cited by id, encrypted on disk (a70)
mod v1_images;
#[allow(dead_code)] // video writers (a23 w5); the generation route wiring comes from the lead
mod video_out;
mod vad; // voice activity detection before the built-in Whisper (ROADMAP 93, a63)
mod wavconv;
mod whisper;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    child_guard::watch_parent();
    hardening::no_library_from_the_current_folder(); // before anything loads a library: the children start here too
    update::at_start(); // after an update: wait for the program that started this one, then drop the file of the previous version
    // Processo filho do leitor de PDF (D55): tratado ANTES de tudo (sem servidor, portas, navegador nem configurações).
    if std::env::args_os().nth(1).is_some_and(|a| a == pdf::PDF_CHILD_ARG) {
        std::process::exit(pdf::child_main());
    }
    // Scanned-page reader child (D157): same isolation as the PDF text one.
    if std::env::args_os().nth(1).is_some_and(|a| a == pdf_scan::SCAN_CHILD_ARG) {
        std::process::exit(pdf_scan::child_main());
    }
    // Spreadsheet reader child (A25-SHEETCHILD): same isolation as the PDF one.
    if std::env::args_os().nth(1).is_some_and(|a| a == sheets::child::SHEET_CHILD_ARG) {
        std::process::exit(sheets::child::child_main());
    }
    // Program runner child (a55-interp): same isolation as the spreadsheet reader.
    if std::env::args_os().nth(1).is_some_and(|a| a == interp::child::INTERP_CHILD_ARG) {
        std::process::exit(interp::child::child_main());
    }
    // DOCX reader child (D99): same isolation as the PDF one.
    if std::env::args_os().nth(1).is_some_and(|a| a == docx::DOCX_CHILD_ARG) {
        std::process::exit(docx::child_main());
    }
    // Image decoder child (D103): same isolation as the PDF one.
    if std::env::args_os().nth(1).is_some_and(|a| a == v1_images::IMAGE_CHILD_ARG) {
        std::process::exit(v1_images::child_main());
    }
    // LoRA training child (A25-LORACHILD): the real trainer runs here so that a bug of it cannot take the app down.
    if std::env::args_os().nth(1).is_some_and(|a| a == lora_child::CHILD_ARG) {
        std::process::exit(lora_child::child_main());
    }
    // GRPO child (a56): the engine that writes the answers and the trainer that learns from them, isolated like the LoRA trainer
    if std::env::args_os().nth(1).is_some_and(|a| a == grpo::child::CHILD_ARG) {
        std::process::exit(grpo::child::child_main());
    }

    // Importance-matrix child (A33-IMATRIX): the calibration runs here so that a bug of the model code cannot take the app down.
    if std::env::args_os().nth(1).is_some_and(|a| a == imatrix::child::CHILD_ARG) {
        std::process::exit(imatrix::child::child_main());
    }
    // Tiny from-scratch training child (a72, DS-8d): the driver runs here so that a defect of it cannot take the caller down.
    // Low-precision activations child (a74, DS-7): the model runs here with its activations rounded, never in the process of the chat.
    if std::env::args_os().nth(1).is_some_and(|a| a == lowprec::act::CHILD_ARG) {
        std::process::exit(lowprec::act::child_main());
    }
    if std::env::args_os().nth(1).is_some_and(|a| a == tinytrain::child::CHILD_ARG) {
        std::process::exit(tinytrain::child::child_main());
    }
    // `buriti --health [--json]` (a72): one reading of the computer, then exits; no server and nothing written.
    if std::env::args_os().nth(1).is_some_and(|a| a == health::HEALTH_ARG) {
        std::process::exit(health::cli_main());
    }
    // `buriti --verify-proof <file> <bundle.json>` (a74): would "Check for a new version" accept this proof of origin? Exit code 0 or 1.
    if std::env::args_os().nth(1).is_some_and(|a| a == update::proof::VERIFY_PROOF_ARG) {
        std::process::exit(update::proof::cli_main());
    }
    // `buriti --gpu-info [--json]` (G1, D62): lists GPU adapters and exits; also used as the isolated child of /api/system.
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::GPU_INFO_ARG) {
        std::process::exit(gpu::cli_main());
    }
    // `buriti --gpu-probe <selector>` (G10, D69): opens one adapter in this throw-away process; the server runs it before opening a GPU itself.
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::GPU_PROBE_ARG) {
        std::process::exit(gpu::probe_main());
    }
    // `buriti --gpu-bench [--json]` (G3, D63) and its per-adapter child: memory bandwidth of the GPUs and the CPU.
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::bench::GPU_BENCH_CHILD_ARG) {
        std::process::exit(gpu::bench::child_main());
    }
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::bench::GPU_BENCH_ARG) {
        std::process::exit(gpu::bench::cli_main());
    }
    // `buriti --gpu-matvec [--json]` (G4/G5, D64) and its per-adapter child: throughput of the matvec kernels.
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::mvbench::GPU_MATVEC_CHILD_ARG) {
        std::process::exit(gpu::mvbench::child_main());
    }
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::mvbench::GPU_MATVEC_ARG) {
        std::process::exit(gpu::mvbench::cli_main());
    }
    // `buriti --gpu-fast [--json]` (a68) and its child: every variant of the GPU kernels, measured on this GPU.
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::fast::GPU_FAST_CHILD_ARG) {
        std::process::exit(gpu::fast::child_main());
    }
    if std::env::args_os().nth(1).is_some_and(|a| a == gpu::fast::GPU_FAST_ARG) {
        std::process::exit(gpu::fast::cli_main());
    }
    // every other way of starting Buriti (the server, the CLI commands, the prompt) lives in `src/cli/`
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    // macOS menu bar icon (`tray_mac.rs`): only for a `--background` start with a desktop session, AppKit gets this main thread and the
    // server runs on a worker thread. Every other start is unchanged.
    #[cfg(target_os = "macos")]
    {
        if tray_mac::wants_main_thread_now(&args) {
            std::process::exit(tray_mac::run_with_main_thread(move || cli::main(args)));
        }
    }
    std::process::exit(cli::main(args))
}

