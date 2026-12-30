//! The Buriti CLI: subcommands of the same executable that are thin clients of the running instance's HTTP API, an interactive prompt
//! (embedded in `buriti`, or alone with `buriti --cli`) and the command reference served to the web screen "Buriti CLI".
//!
//! * `registry.rs`  the ONE table of commands (name, usage, flags, examples, output, exit codes): `help`, `--help`, the prompt and the
//!   screen (`GET /api/cli/commands`) all read it; a test fails when a handler and its entry disagree.
//! * `args.rs`      the small argument parser (flags come from the registry).
//! * `ctx.rs`       output, exit codes, line input, how a command reaches an instance.
//! * `client.rs`    finding the instance (session file) and the HTTP calls.
//! * `boot.rs`      starting the full instance (`serve`, it used to be `run()` in `main.rs`) and the headless one.
//! * `models.rs`, `talk.rs`, `admin.rs`  the commands; `prompt.rs` the interactive prompt.

use std::{future::Future, pin::Pin};

use axum::{extract::State, routing::get, Json, Router};
use serde_json::{json, Value};

pub mod admin;
pub mod args;
pub mod autostart_cmd;
pub mod boot;
pub mod client;
pub mod common;
pub mod complete;
pub mod ctx;
pub mod hfsearch;
pub mod lineedit;
pub mod lora_cmd;
mod lora_join_cmd;
pub mod linewidth;
pub mod models;
pub mod prompt;
pub mod quantize_cmd;
pub mod registry;
pub mod sigint;
pub mod talk;
pub mod termraw;
pub mod tinytrain_cmd;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_m27;
#[cfg(test)]
mod tests_m32;
#[cfg(test)]
mod tests_a19;
#[cfg(test)]
mod tests_a24_lora;
#[cfg(test)]
mod tests_a33_quantize;

use args::Args;
use ctx::{CliError, CliResult, Ctx};

type Fut<'a> = Pin<Box<dyn Future<Output = CliResult> + Send + 'a>>;
pub type Handler = for<'a> fn(&'a mut Ctx, Args) -> Fut<'a>;

macro_rules! h {
    ($f:path) => {{
        fn w<'a>(c: &'a mut Ctx, a: Args) -> Fut<'a> {
            Box::pin($f(c, a))
        }
        w as Handler
    }};
}

async fn serve_cmd(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti [serve] [--no-browser] [--port <n>] [--no-cli] [--no-web] [--background]")?;
    if ctx.in_prompt {
        return Err(CliError::usage("the server is already running in this terminal"));
    }
    if let Some(p) = a.port()? {
        std::env::set_var("BURITI_PORT", p.to_string());
    }
    let opts = boot::ServeOpts { no_browser: a.has("no-browser"), no_cli: a.has("no-cli"), no_web: a.has("no-web"), background: a.has("background") };
    boot::serve(ctx, opts).await
}

async fn cli_cmd(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti --cli")?;
    if ctx.in_prompt {
        return Err(CliError::usage("this already is the CLI prompt"));
    }
    prompt::run_cli_only(ctx).await
}

async fn prompt_only(_ctx: &mut Ctx, _a: Args) -> CliResult {
    Err(CliError::usage("this command only exists inside the interactive prompt (`buriti` in a terminal, or `buriti --cli`)"))
}

/// Every command that can be run, by name. A test compares these names with the registry.
pub fn handlers() -> Vec<(&'static str, Handler)> {
    vec![
        ("serve", h!(serve_cmd)),
        ("cli", h!(cli_cmd)),
        ("help", h!(admin::help)),
        ("version", h!(admin::version)),
        ("autostart", h!(autostart_cmd::autostart)),
        ("list", h!(models::list)),
        ("pull", h!(models::pull)),
        ("rm", h!(models::rm)),
        ("show", h!(models::show)),
        ("run", h!(talk::run)),
        ("chat", h!(talk::chat)),
        ("ps", h!(admin::ps)),
        ("stop", h!(admin::stop)),
        ("quantize", h!(quantize_cmd::quantize)),
        ("imatrix", h!(quantize_cmd::imatrix)),
        ("search", h!(models::search)),
        ("transcribe", h!(talk::transcribe)),
        ("config", h!(admin::config)),
        ("key", h!(admin::key)),
        ("engine", h!(admin::engine)),
        ("history", h!(admin::history)),
        ("lora", h!(lora_cmd::lora)),
        ("tinytrain", h!(tinytrain_cmd::tinytrain)),
        ("doctor", h!(admin::doctor)),
        ("exit", h!(prompt_only)),
        ("shutdown", h!(prompt_only)),
    ]
}

/// Runs one command: parses its arguments with the registry's flags, then calls its handler.
pub async fn dispatch(ctx: &mut Ctx, name: &str, argv: &[String]) -> CliResult {
    let cmd = registry::find(name).ok_or_else(|| CliError::usage(format!("unknown command \"{name}\"; `buriti help` lists them")))?;
    let a = args::parse(cmd, argv)?;
    ctx.json = a.json();
    ctx.port = a.port()?;
    if a.help {
        if ctx.json {
            ctx.say_json(&registry::command_json(cmd));
        } else {
            ctx.say(registry::render_command(cmd).trim_end());
        }
        return Ok(());
    }
    let (_, handler) = handlers().into_iter().find(|(n, _)| *n == name).ok_or_else(|| CliError::fail(format!("command \"{name}\" has no handler")))?;
    handler(ctx, a).await
}

/// What `main` hands over: the words after the executable name. Returns the process exit code.
pub fn main(args: Vec<String>) -> i32 {
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: could not start the runtime: {e}");
            return ctx::EXIT_FAIL;
        }
    };
    rt.block_on(async move {
        let mut ctx = Ctx::new(crate::config::Paths::from_env());
        ctx.json = args.iter().any(|a| a == "--json"); // a usage error is printed as JSON too when it was asked
        let res = top_level(&mut ctx, &args).await;
        let code = match res {
            Ok(()) => ctx::EXIT_OK,
            Err(e) => {
                prompt::print_error(&ctx, &e);
                // a start by the system owns its console window: keep the message readable before the window goes
                crate::tray::hold_console(args.iter().any(|a| a == "--background"));
                e.code
            }
        };
        ctx.finish().await;
        if code == ctx::EXIT_OK && lineedit::quit_requested() {
            return ctx::EXIT_INTERRUPT; // Ctrl+C twice in the prompt of `buriti`: the server was stopped normally first
        }
        code
    })
}

/// Which command the words ask for. No words = the server; `--cli` = the CLI-only prompt; `--no-cli`, `--port` ... without a command
/// = options of the server.
pub fn pick_command(args: &[String]) -> Result<(String, Vec<String>), CliError> {
    let Some(first) = args.first() else { return Ok(("serve".into(), vec![])) };
    match first.as_str() {
        "--cli" => Ok(("cli".into(), args[1..].to_vec())),
        "-h" | "--help" => Ok(("help".into(), vec![])),
        "-V" | "--version" => Ok(("version".into(), vec![])),
        f if f.starts_with('-') => Ok(("serve".into(), args.to_vec())),
        f => {
            if registry::find(f).is_none() {
                return Err(CliError::usage(format!("unknown command \"{f}\"; `buriti help` lists the commands")));
            }
            Ok((f.to_string(), args[1..].to_vec()))
        }
    }
}

async fn top_level(ctx: &mut Ctx, args: &[String]) -> CliResult {
    let (mut name, mut rest) = pick_command(args)?;
    // `buriti cli list` is `buriti list`
    if name == "cli" && rest.first().is_some_and(|w| !w.starts_with('-')) {
        let (n, r) = pick_command(&rest)?;
        (name, rest) = (n, r);
    }
    dispatch(ctx, &name, &rest).await
}

// ------------------------------------------------------------------------------------------------ routes

pub fn routes() -> Router<crate::server::Shared> {
    Router::new().route("/cli/commands", get(commands_handler)).route("/cli/ps", get(ps_handler))
}

/// The command reference for the "Buriti CLI" screen: the same table as `buriti help`.
async fn commands_handler() -> Json<Value> {
    Json(registry::reference_json())
}

/// What `buriti ps` shows, from the running instance.
async fn ps_handler(State(st): State<crate::server::Shared>) -> Json<Value> {
    let engine = crate::server::active(&st).await;
    let status = engine.status().await;
    let mut pids = vec![sysinfo::Pid::from_u32(std::process::id())];
    pids.extend(engine.child_pid().await.map(sysinfo::Pid::from_u32));
    let (app_mb, total_mb, used_mb) = {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
        let app: u64 = pids.iter().filter_map(|p| sys.process(*p)).map(|p| p.memory()).sum();
        let total = sys.total_memory() / 1_048_576;
        (app / 1_048_576, total, total.saturating_sub(crate::memavail::available_bytes(&sys) / 1_048_576))
    };
    let s = st.settings.read().await.clone();
    let model_bytes = s.model_file(&st.paths).ok().map(|p| crate::hfmodel::folder::bytes_of(&p)).unwrap_or(0);
    let limit = crate::idle::idle_minutes(crate::idle::setting_for(&s), total_mb, model_bytes);
    // the engine that really serves (llama.cpp while the automatic fall back is in force), like the state above
    #[allow(unused_mut)]
    let mut shown = crate::fallback::effective(&st.engines, &s).engine_kind;
    #[cfg(test)]
    if std::env::var("BURITI_PLANT_A28_ENGINEKIND").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|ek| ek == 1) {
        shown = s.engine_kind.clone();
    }
    Json(json!({
        "engine": shown,
        "state": status.state,
        "message": status.message,
        "model": crate::openai::model_id(&s),
        "app_mb": app_mb,
        "ram_used_mb": used_mb,
        "ram_total_mb": total_mb,
        "idle_limit_minutes": limit,
        "idle_left_seconds": engine.idle_remaining().map(|d| d.as_secs()),
        "port": st.port,
    }))
}
