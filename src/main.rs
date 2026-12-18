mod anthropic;
mod attach;
mod audio;
mod catalog;
mod catalog_mlx;
mod catalog_st;
mod child_guard;
mod cli;
#[cfg(test)]
mod ci_report_tests;
mod config;
mod ctxpolicy;
mod lan;
mod docx;
mod download;
mod embeddings;
mod engine;
mod errcode;
mod fallback;
mod fim;
mod fit;
mod fit_api;
mod fit_data;
mod forced;
mod fsafe;
mod gpu;
mod gpu_ui;
mod grammar;
mod hf;
mod helpme;
mod imagegen;
mod hfmodel;
mod history;
mod devlog;
mod devpanel;
mod idle;
mod residency;
mod image;
mod jsonschema;
mod llama_opts;
mod lora_api;
mod logprobs;
mod mlx_api;
mod mlx_hf;
mod st_api;
mod named_models;
mod netcfg;
mod netfail;
mod native;
mod offline_kit;
mod ollama;
mod openai;
mod v1_swap;
mod webdev;
mod organize;
mod organize_api;
mod parallel;
mod pdf;
mod pdf_scan;
#[allow(dead_code)] // API for the Models tab (D123); the server wiring comes from the main session
mod quantize;
mod recipes;
mod compare;
mod report;
mod rerank;
#[cfg(test)]
mod rerank_tests;
mod reasoning_effort;
mod responses;
mod search;
mod server;
mod split;
mod tools;
mod transcribe;
mod translate;
mod translate_langs;
mod translate_tiers;
mod translate_tiers_data;
mod translate_typed;
mod v1_images;
mod wavconv;
mod whisper;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Processo filho do leitor de PDF (D55): tratado ANTES de tudo (sem servidor, portas, navegador nem configurações).
    if std::env::args_os().nth(1).is_some_and(|a| a == pdf::PDF_CHILD_ARG) {
        std::process::exit(pdf::child_main());
    }
    // Scanned-page reader child (D157): same isolation as the PDF text one.
    if std::env::args_os().nth(1).is_some_and(|a| a == pdf_scan::SCAN_CHILD_ARG) {
        std::process::exit(pdf_scan::child_main());
    }
    // DOCX reader child (D99): same isolation as the PDF one.
    if std::env::args_os().nth(1).is_some_and(|a| a == docx::DOCX_CHILD_ARG) {
        std::process::exit(docx::child_main());
    }
    // Image decoder child (D103): same isolation as the PDF one.
    if std::env::args_os().nth(1).is_some_and(|a| a == v1_images::IMAGE_CHILD_ARG) {
        std::process::exit(v1_images::child_main());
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
    // every other way of starting Buriti (the server, the CLI commands, the prompt) lives in `src/cli/`
    std::process::exit(cli::main(std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect()))
}

