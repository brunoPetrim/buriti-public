//! A CHILD INSTANCE of this program for one measurement: its own temporary data folder and key, a free loopback port, no switch inherited from the
//! environment, killed with its own handle. Used by the steps that need a fresh process (`speed`, `memory`, `files`, the GPU variants).

use std::{path::PathBuf, time::Duration};

use serde_json::Value;

use super::{clip, speed_hooks as hooks, Ctx, Target, STOPPED};
use crate::config::Settings;

pub struct Up {
    pub target: Target,
    /// the session token, for the routes of the page
    pub token: String,
    pub home: PathBuf,
    pub log: PathBuf,
}

/// Starts it and waits until its model is loaded (without settings: until it answers; the data folder is then left as the program makes it).
/// The process is put in `slot` at once, so that the caller can end it whatever happens. There is NO time limit here: the caller sets one.
pub async fn start(ctx: &Ctx, name: &str, settings: Option<&Settings>, env: &[(&'static str, String)], slot: &mut Option<tokio::process::Child>) -> Result<Up, String> {
    let home = ctx.tmp.join(name);
    let keys = ctx.tmp.join(format!("{name}-keys"));
    std::fs::create_dir_all(&ctx.tmp).map_err(|e| format!("could not create the scratch folder: {e}"))?;
    let port = std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(0);
    if port == 0 {
        return Err("no free local port".to_string());
    }
    if let Some(s) = settings {
        std::fs::create_dir_all(&home).map_err(|e| format!("could not create the scratch folder: {e}"))?;
        std::fs::write(home.join("settings.json"), serde_json::to_vec(s).map_err(|e| e.to_string())?).map_err(|e| format!("could not write the child's settings: {e}"))?;
    }
    let log_path = ctx.tmp.join(format!("{name}.log"));
    let log = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the executable: {e}"))?;
    let mut cmd = tokio::process::Command::new(exe);
    // a switch set for the program itself (a diagnostic, for example) would spoil the plain configuration
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("BURITI_") {
            cmd.env_remove(&k);
        }
    }
    cmd.args(["serve", "--no-web", "--no-cli", "--no-browser"])
        .env("BURITI_HOME", &home)
        .env("BURITI_PORT", port.to_string())
        .env("BURITI_KEY_FILE", keys.join("key.bin"))
        .env("BURITI_NO_BROWSER", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::from(log))
        .kill_on_drop(true);
    crate::hardening::scrub_secrets_tokio(&mut cmd);
    for (k, v) in hooks::QUIET {
        cmd.env(k, v);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    // the battery can be killed in the middle: its child must not stay behind with a model in memory
    cmd.env(crate::child_guard::PARENT_ENV, "1");
    crate::child_guard::before_spawn(&mut cmd);
    let child = cmd.spawn().map_err(|e| format!("could not start the child instance: {e}"))?;
    crate::child_guard::after_spawn(&child);
    *slot = Some(child);

    let session = keys.join(format!("cli-session-{port}.json"));
    let base = format!("http://127.0.0.1:{port}");
    let mut token = String::new();
    loop {
        if let Some(ch) = slot.as_mut() {
            if let Ok(Some(st)) = ch.try_wait() {
                return Err(format!("the child instance ended early (exit code {:?})", st.code()));
            }
        }
        if token.is_empty() {
            token = std::fs::read_to_string(&session).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
        }
        if !token.is_empty() {
            match state(ctx, &base, &token).await? {
                Some(s) if s == "ready" || settings.is_none() => break,
                _ => {}
            }
        }
        if ctx.job.sleep(Duration::from_millis(250)).await {
            return Err(STOPPED.to_string());
        }
    }
    let key = std::fs::read_to_string(keys.join("api-key.txt")).map(|s| s.trim().to_string()).map_err(|_| "the child instance has no API key file".to_string())?;
    Ok(Up { target: Target { base, key: Some(key) }, token, home, log: log_path })
}

/// The engine state of the child: `None` = it does not answer yet. An engine error is an `Err`.
async fn state(ctx: &Ctx, base: &str, token: &str) -> Result<Option<String>, String> {
    let req = ctx.http.get(format!("{base}/api/engine/status")).header("X-Buriti-Token", token).timeout(Duration::from_secs(10)).send();
    match ctx.job.or_stop(req).await {
        None => Err(STOPPED.to_string()),
        Some(Err(_)) => Ok(None),
        Some(Ok(r)) => {
            let v: Value = r.json().await.unwrap_or_default();
            if v["state"].as_str() == Some("error") {
                return Err(format!("the model did not load: {}", clip(&crate::errcode::english(v["message"].as_str().unwrap_or("")), 200)));
            }
            Ok(v["state"].as_str().map(str::to_string))
        }
    }
}

impl Up {
    /// A route of the page (`/api/...`) with the child's session token.
    pub async fn page(&self, ctx: &Ctx, method: reqwest::Method, path: &str, body: Option<Value>) -> Result<Value, String> {
        let mut rb = ctx.http.request(method, format!("{}{path}", self.target.base)).header("X-Buriti-Token", &self.token).timeout(Duration::from_secs(120));
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        match ctx.job.or_stop(rb.send()).await {
            None => Err(STOPPED.to_string()),
            Some(Err(e)) => Err(e.to_string()),
            Some(Ok(r)) if !r.status().is_success() => Err(format!("{path}: status {}", r.status().as_u16())),
            Some(Ok(r)) => Ok(r.json().await.unwrap_or(Value::Null)),
        }
    }

    /// Waits until the model is loaded again (after `/api/engine/start`). The caller sets the time limit.
    pub async fn ready(&self, ctx: &Ctx) -> Result<(), String> {
        loop {
            if state(ctx, &self.target.base, &self.token).await?.as_deref() == Some("ready") {
                return Ok(());
            }
            if ctx.job.sleep(Duration::from_millis(200)).await {
                return Err(STOPPED.to_string());
            }
        }
    }
}
