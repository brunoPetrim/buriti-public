//! Starting an instance: the full one of `buriti` / `buriti serve` (it used to be `run()` in `main.rs`) and the headless one that a
//! CLI-only command starts for its own duration (no browser, no web routes, no saved port, no automatic model load, no session file).

use std::sync::Arc;

use tokio::{sync::RwLock, task::JoinHandle};

use super::{
    client::{self, Client},
    ctx::{CliError, Ctx, Embedded},
};
use crate::{
    config::Paths,
    engine::{llama_server::LlamaServerEngine, Engine},
    history::HistoryStore,
    server::{self, AppState, Engines, Shared},
};

/// The options of `serve`.
#[derive(Clone, Debug, Default)]
pub struct ServeOpts {
    pub no_browser: bool,
    pub no_cli: bool,
    pub no_web: bool,
    /// Started by the system at login (`autostart.rs`): no browser, no prompt, and on Windows the tray icon.
    pub background: bool,
}

pub struct Built {
    pub state: Shared,
    pub listener: tokio::net::TcpListener,
    pub port: u16,
    pub port_note: Option<String>,
}

/// Everything `run()` did before it started listening: folders, settings, history, token, API key, engines and the shared state.
/// `headless`: bind a free port instead of the saved one (and never save it, so editors keep their API URL).
pub async fn build(headless: bool) -> Result<(Built, Paths), String> {
    let paths = Paths::from_env();
    paths.ensure_dirs().map_err(|e| e.to_string())?;
    let settings = paths.load_settings();
    crate::netcfg::init(&paths); // BURITI_CA_FILE and the proxy, before any downloading client is built (D138)
    let history = HistoryStore::open(paths.history.clone(), &paths.key_file())?;

    // random session token: only whoever opens the URL printed at start (or reads the private session file) reaches the API
    let mut raw = [0u8; 24];
    getrandom::fill(&mut raw).map_err(|e| format!("no source of randomness: {e}"))?;
    let token: String = raw.iter().map(|b| format!("{b:02x}")).collect();

    let api_key = paths.load_or_create_api_key()?;
    // panic record (redacted, no content) in buriti-data/crash/ for the next start (D143)
    crate::report::install_panic_hook(&paths.home, vec![token.clone(), api_key.clone()]);
    crate::devlog::init(vec![token.clone(), api_key.clone()], vec![paths.home.display().to_string()]);
    // the run log (off unless the setting says so): its folder and its writer thread; nothing is written while it is off
    crate::runlog::init(crate::runlog::dir_of(&paths.home), settings.run_log);
    // the hardware health: how the last run ended, then the flight recorder; nothing is written while no model works
    crate::health::init(&paths, &settings);

    let (listener, port, port_note) = if headless {
        let l = tokio::net::TcpListener::bind(("127.0.0.1", 0u16)).await.map_err(|e| format!("could not open a local port: {e}"))?;
        let p = l.local_addr().map_err(|e| e.to_string())?.port();
        (l, p, None)
    } else {
        // the port is chosen (and opened) before anything else: if the preferred one is busy, the next free one is used
        paths.bind_web().await?
    };
    let engines = Engines {
        llama: Arc::new(crate::idle::IdleEngine::new(Arc::new(LlamaServerEngine::new(paths.clone(), settings.engine_port)), paths.clone())),
        native: Arc::new(crate::idle::IdleEngine::new(Arc::new(crate::native::NativeEngine::new(paths.clone())), paths.clone())),
    };
    let state = Arc::new(AppState {
        paths: paths.clone(),
        settings: RwLock::new(settings),
        engines,
        history,
        downloads: crate::download::Downloads::new(),
        whisper: crate::whisper::Whisper::new(paths.clone()),
        token,
        api_key: RwLock::new(api_key),
        port,
    });
    Ok((Built { state, listener, port, port_note }, paths))
}

/// Stops everything an instance started (the engines, Whisper, a conversion in progress).
pub async fn shutdown(state: &Shared) {
    crate::lan::disable_now();
    crate::helpme::job::stop_all();
    crate::mcp::shutdown(state).await;
    crate::resident::unload_all(state).await;
    state.engines.llama.stop().await;
    state.engines.native.stop().await;
    state.whisper.stop().await;
    // a conversion in progress stops and deletes its partial file
    state.downloads.stop_quantize(std::time::Duration::from_secs(10)).await;
    state.downloads.stop_imatrix(std::time::Duration::from_secs(10)).await;
    // what the run log still holds in memory goes to disk (best effort)
    let _ = tokio::task::spawn_blocking(crate::runlog::flush_at_exit).await;
    // the last mark: this run ended as it should
    let _ = tokio::task::spawn_blocking(crate::health::end_at_exit).await;
}

// ------------------------------------------------------------------------------------------------ `buriti` / `buriti serve`

pub async fn serve(_ctx: &mut Ctx, opts: ServeOpts) -> Result<(), CliError> {
    // one instance per data folder: a second start shows the page of the one that runs and ends (`instance.rs`)
    let early = Paths::from_env();
    early.ensure_dirs().map_err(|e| CliError::fail(e.to_string()))?;
    let lock = match crate::instance::enter(&early, opts.background, opts.no_browser).await {
        Ok(crate::instance::Entry::Run(l)) => l,
        Ok(crate::instance::Entry::AlreadyRunning) => return Ok(()),
        Err(e) => return Err(CliError::fail(e)),
    };
    // a development program (BURITI_NO_EMBED) says what it is, and stops here when the catalog it reads from the disk is wrong
    #[cfg(buriti_no_embed)]
    eprintln!("{}", crate::catalog::data::dev_start().map_err(CliError::fail)?);
    let (b, paths) = build(false).await.map_err(CliError::fail)?;
    let Built { state, listener, port, port_note } = b;
    if let Some(l) = &lock {
        l.set_port(port);
    }
    let token = state.token.clone();
    // what the terminal shows: it keeps the token, so that it can be copied, opened later and opened again; the browser gets a one-time code
    let url = crate::instance::page_url(port, &token);

    let stop = Arc::new(tokio::sync::Notify::new());
    // the tray (Windows, only with --background and a desktop; `tray.rs`): its Quit stops the server like Ctrl+C
    let tray = crate::tray::start(opts.background, opts.no_web, crate::tray::StartArgs { port, paths: paths.clone(), quit: stop.clone() });
    // a start by the system: no console window, but only now that the tray runs, so that every failure above was printed on it
    // (Windows; a normal start and the CLI keep theirs; without a tray the console stays)
    crate::tray::detach_console(tray.is_some(), opts.background, opts.no_web);

    // Real life: when an engine and a model are already configured, the engine starts by itself.
    let settings = state.settings.read().await.clone();
    if let Some(w) = crate::autostart::startup_warning(settings.autostart) {
        eprintln!("{w}");
    }
    let can_start = settings.engine_kind == "native" || paths.engine_binary().is_file();
    if can_start && settings.has_model() {
        if let Err(e) = crate::fallback::start(&state.engines, &paths, &settings).await {
            eprintln!("Warning: could not start the engine automatically: {e}");
        }
    }
    crate::search::spawn_watcher(state.clone()); // keeps the indexes marked "keep updated" current (D148)
    crate::v1_files::spawn_cleaner(state.clone()); // files of `/v1/files` whose time is over (a70)
    crate::recipes::schedule::spawn(state.clone()); // scheduled recipes, only while the program runs (off by default)

    if let Err(e) = client::write_session(&paths, port, &token) {
        eprintln!("Warning: {e}; `buriti <command>` from another terminal will not find this instance.");
    }

    if let Some(n) = &port_note {
        println!("Warning: {n}\n");
    }
    if opts.no_web {
        println!("Buriti is running (API only, no web screen). Data in: {}\n", paths.home.display());
    } else {
        println!("Buriti is running. Data in: {}\nOpen in the browser (opening automatically):\n\n  {url}\n", paths.home.display());
    }
    println!("Buriti Code - OpenAI-compatible API: http://127.0.0.1:{port}/v1  (key in {})\n", paths.api_key_file().display());
    if !opts.no_browser && !opts.background && !opts.no_web && std::env::var_os("BURITI_NO_BROWSER").is_none() {
        open_page(port);
    }

    use std::io::IsTerminal;
    if !opts.no_cli && !opts.background && std::io::stdin().is_terminal() {
        let mut pctx = Ctx::new(paths.clone());
        pctx.embedded = Some(Embedded { port, token: token.clone(), shutdown: stop.clone() });
        tokio::spawn(super::prompt::run_embedded(pctx));
    }

    let stop2 = stop.clone();
    let served = axum::serve(crate::netguard::GuardedListener::new(listener, crate::netguard::MAIN_LIMITS), server::router_with(state.clone(), !opts.no_web)).with_graceful_shutdown(async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = stop2.notified() => {}
        }
    });
    let res = served.await;
    if let Some(t) = tray {
        t.close();
    }
    client::remove_session(&paths, port);
    shutdown(&state).await;
    // the last answers may still be waiting to be written (`convstate.rs`)
    let _ = tokio::task::spawn_blocking(|| crate::convstate::write_now(crate::convstate::FINISH_WAIT)).await;
    drop(lock);
    res.map_err(|e| CliError::fail(format!("server error: {e}")))
}

/// Opens the page of this instance in the default browser, with a new one-time code (`one_time.rs`).
pub fn open_page(port: u16) {
    open_code(port, &crate::one_time::mint(port));
}

/// The same with a code that another instance gave (a second start).
pub fn open_code(port: u16, code: &str) {
    if crate::one_time::looks_like_a_code(code) {
        open_browser(&crate::one_time::address(port, code));
    }
}

/// Opens the URL in the default browser (the URL only has hex in the fragment, no shell special characters).
fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = {
        use std::os::windows::process::CommandExt;
        std::process::Command::new(crate::hardening::system_exe("cmd.exe")).args(["/C", "start", "", url]).creation_flags(0x0800_0000).spawn()
    };
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new(crate::hardening::system_exe("open")).arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r {
        eprintln!("Could not open the browser automatically: {e}");
    }
}

// ------------------------------------------------------------------------------------------------ headless

/// An instance that lives inside this process for one command.
pub struct Headless {
    state: Shared,
    task: JoinHandle<()>,
}

pub async fn start_headless(_paths: &Paths) -> Result<(Client, Headless), String> {
    let (b, _paths) = build(true).await?;
    let Built { state, listener, port, .. } = b;
    let token = state.token.clone();
    let app = server::router_with(state.clone(), false);
    let task = tokio::spawn(async move {
        let _ = axum::serve(crate::netguard::GuardedListener::new(listener, crate::netguard::MAIN_LIMITS), app).await;
    });
    Ok((Client::new(port, token), Headless { state, task }))
}

pub async fn stop_headless(h: Headless) {
    shutdown(&h.state).await;
    h.task.abort();
}
