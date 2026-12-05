mod attach;
mod audio;
mod catalog;
mod catalog_mlx;
mod child_guard;
#[cfg(test)]
mod ci_report_tests;
mod config;
mod docx;
mod download;
mod embeddings;
mod engine;
mod errcode;
mod fim;
mod fit;
mod fit_api;
mod fit_data;
mod forced;
mod gpu;
mod grammar;
mod hf;
mod hfmodel;
mod history;
mod idle;
mod image;
mod jsonschema;
mod llama_opts;
mod lora_api;
mod logprobs;
mod mlx_api;
mod netcfg;
mod netfail;
mod native;
mod offline_kit;
mod openai;
mod v1_swap;
mod organize;
mod organize_api;
mod parallel;
mod pdf;
mod pdf_scan;
#[allow(dead_code)] // API for the Models tab (D123); the server wiring comes from the main session
mod quantize;
mod report;
mod rerank;
#[cfg(test)]
mod rerank_tests;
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

use std::sync::Arc;

use config::Paths;
use engine::{llama_server::LlamaServerEngine, Engine};
use history::HistoryStore;
use server::{AppState, Engines};
use tokio::sync::RwLock;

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
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(run())
}

async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let paths = Paths::from_env();
    paths.ensure_dirs()?;
    let settings = paths.load_settings();
    netcfg::init(&paths); // BURITI_CA_FILE and the proxy, before any downloading client is built (D138)
    let history = HistoryStore::open(paths.history.clone(), &paths.key_file())?;

    // Token de sessão aleatório: só quem abre a URL impressa aqui acessa a API.
    let mut raw = [0u8; 24];
    getrandom::fill(&mut raw).map_err(|e| format!("sem fonte de aleatoriedade: {e}"))?;
    let token: String = raw.iter().map(|b| format!("{b:02x}")).collect();

    let api_key = paths.load_or_create_api_key()?;
    // panic record (redacted, no content) in buriti-data/crash/ for the next start (D143)
    report::install_panic_hook(&paths.home, vec![token.clone(), api_key.clone()]);

    // A porta é escolhida (e aberta) antes de tudo: se a preferida estiver ocupada, usa a próxima livre
    let (listener, port, port_note) = paths.bind_web().await?;
    let engines = Engines {
        llama: Arc::new(idle::IdleEngine::new(Arc::new(LlamaServerEngine::new(paths.clone(), settings.engine_port)), paths.clone())),
        native: Arc::new(idle::IdleEngine::new(Arc::new(native::NativeEngine::new(paths.clone())), paths.clone())),
    };

    // Vida real: se já há motor e modelo configurados, o motor sobe sozinho.
    let can_start = settings.engine_kind == "native" || paths.engine_binary().is_file();
    if can_start && settings.has_model() {
        let engine: Arc<dyn Engine> = engines.get(&settings.engine_kind);
        if let Err(e) = engine.start(&settings).await {
            eprintln!("Aviso: não foi possível iniciar o motor automaticamente: {e}");
        }
    }

    let state = Arc::new(AppState {
        paths: paths.clone(),
        settings: RwLock::new(settings),
        engines,
        history,
        downloads: download::Downloads::new(),
        whisper: whisper::Whisper::new(paths.clone()),
        token: token.clone(),
        api_key: RwLock::new(api_key),
        port,
    });
    search::spawn_watcher(state.clone()); // keeps the indexes marked "keep updated" current (D148)

    let url = format!("http://127.0.0.1:{port}/#token={token}");
    if let Some(n) = &port_note {
        println!("Aviso: {n}\n");
    }
    println!("Buriti rodando. Dados em: {}\nAbra no navegador (abrindo automaticamente):\n\n  {url}\n", paths.home.display());
    println!("Buriti Code - API compativel com a OpenAI: http://127.0.0.1:{port}/v1  (chave em {})\n", paths.api_key_file().display());
    if std::env::var_os("BURITI_NO_BROWSER").is_none() {
        open_browser(&url);
    }

    axum::serve(listener, server::router(state.clone()))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    state.engines.llama.stop().await;
    state.engines.native.stop().await;
    state.whisper.stop().await;
    // a conversion in progress stops and deletes its partial file
    state.downloads.stop_quantize(std::time::Duration::from_secs(10)).await;
    Ok(())
}

/// Abre a URL no navegador padrão (a URL só tem hex no fragmento, sem caracteres especiais de shell).
fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("cmd").args(["/C", "start", "", url]).creation_flags(0x0800_0000).spawn()
    };
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r {
        eprintln!("Não foi possível abrir o navegador automaticamente: {e}");
    }
}
