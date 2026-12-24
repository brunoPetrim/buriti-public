//! "Connect Claude Code" in one click (A44-CONNECT): `POST /api/connect/claude-code`, body `{"write": bool}` (default false = preview).
//! It puts the environment variables of the Anthropic-style API of this running program (the same ones the "Claude Code" snippet of the
//! API screen shows, `apiTexts()` in `web/index.html`) into the `env` object of `<home>/.claude/settings.json`.
//!
//! Safety rules (the file is the user's, and it may hold their own settings):
//! * a file that is not valid JSON, whose top level is not an object, or whose `env` is not an object is REFUSED and never overwritten;
//! * an existing file gets ONE backup `settings.json.buriti-backup-<unix seconds>` before a change (never over an older backup; when the merge
//!   changes nothing there is no backup and no write);
//! * only the keys of `env` that this module sets are touched; every other key of the file stays (the order may change);
//! * the write is atomic (a temporary file in the same folder, then a rename) and the new file is mode 0600 on Unix;
//! * the preview writes nothing and never shows the whole API key.
//!
//! Owner only (loopback): the row `/api/connect` of `lan::ROUTE_CLASSES`.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use axum::{body::Bytes, extract::State, http::StatusCode, routing::post, Json, Router};
use serde_json::{json, Map, Value};

use crate::errcode::coded;
use crate::server::Shared;

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/connect/claude-code", post(claude_code))
}

// ------------------------------------------------------------------------------------------------ pure parts (tested with a temp home)

/// The variables, in the order of the snippet. One truth with `apiTexts()` of `web/index.html` (a test reads the page and checks every name):
/// the base URL has no `/v1` (the clients add it), the key goes in `ANTHROPIC_AUTH_TOKEN`, the model name is `buriti` for the main and the small model.
pub(crate) fn env_values(port: u16, key: &str) -> Vec<(String, String)> {
    vec![
        ("ANTHROPIC_BASE_URL".to_string(), format!("http://127.0.0.1:{port}")),
        ("ANTHROPIC_AUTH_TOKEN".to_string(), key.to_string()),
        ("ANTHROPIC_MODEL".to_string(), "buriti".to_string()),
        ("ANTHROPIC_SMALL_FAST_MODEL".to_string(), "buriti".to_string()),
    ]
}

/// A secret shown on screen: the first 4 characters and `...`; a short value shows nothing of itself.
pub(crate) fn redact(v: &str) -> String {
    if v.chars().count() < 12 {
        return "...".to_string();
    }
    let head: String = v.chars().take(4).collect();
    format!("{head}...")
}

fn is_secret(name: &str) -> bool {
    name.contains("TOKEN") || name.contains("KEY")
}

pub(crate) fn home_of(home: Option<PathBuf>) -> Result<PathBuf, String> {
    match home {
        Some(h) if !h.as_os_str().is_empty() => Ok(h),
        _ => Err(coded("err_connect_nohome", &[], "Cannot find the home folder of this user, so the Claude Code settings file cannot be located.")),
    }
}

fn real_home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

pub(crate) fn settings_path(home: &Path) -> PathBuf {
    home.join(".claude").join("settings.json")
}

/// The settings file of ONE project: `<project>/.claude/settings.local.json` (Claude Code keeps that file out of git by default).
pub(crate) fn project_settings_path(project: &Path) -> PathBuf {
    project.join(".claude").join("settings.local.json")
}

/// `{"project": "<absolute folder>"}` of the body: `None` = the global file of the user's home. The folder must be an absolute path of
/// an existing directory (no network paths), so a typing mistake never creates a tree of folders.
pub(crate) fn parse_project(b: &[u8]) -> Result<Option<PathBuf>, String> {
    let bad = |p: &str| coded("err_connect_project", &[p], format!("{p} is not an existing folder (use the full path of the project folder); nothing was written."));
    let Ok(Value::Object(m)) = serde_json::from_slice::<Value>(b) else { return Ok(None) };
    let p = match m.get("project") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(p)) if p.trim().is_empty() => return Ok(None),
        Some(Value::String(p)) => p.trim().to_string(),
        Some(_) => return Err(bad("")),
    };
    let path = PathBuf::from(&p);
    if !path.is_absolute() || p.starts_with("\\\\") || p.starts_with("//") || !path.is_dir() {
        return Err(bad(&p));
    }
    Ok(Some(path))
}

/// `{"write": bool}`; an empty body is a preview.
pub(crate) fn parse_body(b: &[u8]) -> Result<bool, String> {
    if b.iter().all(|c| c.is_ascii_whitespace()) {
        return Ok(false);
    }
    match serde_json::from_slice::<Value>(b) {
        Ok(Value::Object(m)) => match m.get("write") {
            None => Ok(false),
            Some(Value::Bool(w)) => Ok(*w),
            Some(_) => Err(coded("err_connect_body", &[], "The request body must be a JSON object like {\"write\": true}.")),
        },
        _ => Err(coded("err_connect_body", &[], "The request body must be a JSON object like {\"write\": true}.")),
    }
}

struct Loaded {
    bytes: Vec<u8>,
    root: Map<String, Value>,
}

/// Reads the settings file. `Ok(None)` = the file does not exist; an error = the file must not be touched.
fn load(path: &Path) -> Result<Option<Loaded>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err(path, &e)),
    };
    let p = path.display().to_string();
    let text = String::from_utf8_lossy(&bytes);
    let text = text.trim_start_matches('\u{feff}');
    let root = match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(m)) => m,
        Ok(_) => {
            if plant(5) {
                Map::new()
            } else {
                return Err(coded("err_connect_not_object", &[&p], format!("{p} is JSON but not an object at the top level; it was left as it is.")));
            }
        }
        Err(e) => {
            if plant(4) {
                Map::new() // planted: an invalid file is overwritten as if it were empty
            } else {
                return Err(coded("err_connect_invalid_json", &[&p], format!("{p} is not valid JSON ({e}); it was left as it is. Fix or remove it and try again.")));
            }
        }
    };
    if let Some(env) = root.get("env") {
        if !env.is_object() && !plant(9) {
            return Err(coded("err_connect_env_not_object", &[&p], format!("In {p} the \"env\" entry is not an object; the file was left as it is.")));
        }
    }
    Ok(Some(Loaded { bytes, root }))
}

fn io_err(path: &Path, e: &std::io::Error) -> String {
    let p = path.display().to_string();
    let d = e.to_string();
    coded("err_connect_io", &[&p, &d], format!("Could not read or write {p}: {d}"))
}

fn env_object(root: &Map<String, Value>) -> Map<String, Value> {
    match root.get("env") {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    }
}

/// What the page shows before anything is written. Writes nothing.
pub(crate) fn preview(home: &Path, env: &[(String, String)]) -> Value {
    preview_at(&settings_path(home), env)
}

pub(crate) fn preview_at(path: &Path, env: &[(String, String)]) -> Value {
    let path = path.to_path_buf();
    let (exists, valid, existing, problem) = match load(&path) {
        Ok(None) => (false, true, vec![], Value::Null),
        Ok(Some(l)) => {
            let mut k: Vec<String> = env_object(&l.root).keys().cloned().collect();
            k.sort();
            (true, true, k, Value::Null)
        }
        Err(e) => (path.exists(), false, vec![], Value::String(e)),
    };
    let mut will_set = Map::new();
    for (k, v) in env {
        let shown = if is_secret(k) && !plant(3) { redact(v) } else { v.clone() };
        will_set.insert(k.clone(), Value::String(shown));
    }
    if plant(8) {
        let _ = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")));
        let _ = std::fs::write(&path, b"{}");
    }
    json!({ "path": path.display().to_string(), "exists": exists, "valid_json": valid, "problem": problem, "existing_env_keys": existing, "will_set": will_set })
}

fn open_new(path: &Path, overwrite: bool) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true);
    if overwrite {
        o.create(true).truncate(true);
    } else {
        o.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o.open(path)
}

/// The backup of the old file: a name that does not exist yet (`-1`, `-2` ... when the same second repeats).
fn make_backup(path: &Path, bytes: &[u8], now: u64) -> Result<PathBuf, String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "settings.json".into());
    let base = format!("{name}.buriti-backup-{now}");
    let mut n = 0u32;
    loop {
        let name = if n == 0 { base.clone() } else { format!("{base}-{n}") };
        let target = dir.join(name);
        match open_new(&target, plant(10)) {
            Ok(mut f) => {
                let body: &[u8] = if plant(7) { b"{}" } else { bytes };
                f.write_all(body).and_then(|_| f.sync_all()).map_err(|e| io_err(&target, &e))?;
                return Ok(target);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && n < 1000 => n += 1,
            Err(e) => return Err(io_err(&target, &e)),
        }
    }
}

fn write_atomic(path: &Path, data: &[u8], now: u64) -> Result<(), String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let tmp = dir.join(format!("settings.json.buriti-tmp-{}-{now}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let res = (|| -> std::io::Result<()> {
        let mut f = open_new(&tmp, false)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        if plant(6) {
            std::fs::copy(&tmp, path)?; // planted: the temporary file stays in the folder
            return Ok(());
        }
        std::fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res.map_err(|e| io_err(path, &e))
}

/// Merges the variables into `env` of the settings file. `now` = unix seconds (a parameter so the tests are exact).
pub(crate) fn write_settings(home: &Path, env: &[(String, String)], now: u64) -> Result<Value, String> {
    write_settings_at(&settings_path(home), env, now)
}

pub(crate) fn write_settings_at(path: &Path, env: &[(String, String)], now: u64) -> Result<Value, String> {
    let path = path.to_path_buf();
    let loaded = load(&path)?;
    let (old_bytes, mut root) = match loaded {
        Some(l) => (Some(l.bytes), l.root),
        None => (None, Map::new()),
    };
    if plant(5) {
        root = Map::new(); // planted: every other key of the file is lost
    }
    let mut env_obj = env_object(&root);
    if plant(1) {
        env_obj = Map::new(); // planted: the whole env is replaced
    }
    let mut keys = vec![];
    for (k, v) in env {
        env_obj.insert(k.clone(), Value::String(v.clone()));
        keys.push(k.clone());
    }
    root.insert("env".to_string(), Value::Object(env_obj));
    let new_root = Value::Object(root);
    let p = path.display().to_string();
    // nothing to change: no backup, no write
    if let Some(b) = &old_bytes {
        let text = String::from_utf8_lossy(b);
        if serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')).ok().as_ref() == Some(&new_root) {
            return Ok(json!({ "path": p, "backup": Value::Null, "keys_written": keys, "changed": false }));
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| io_err(dir, &e))?;
    }
    let backup = match &old_bytes {
        Some(b) if !plant(2) => Some(make_backup(&path, b, now)?),
        _ => None,
    };
    let mut out = serde_json::to_string_pretty(&new_root).map_err(|e| coded("err_connect_io", &[&p, &e.to_string()], format!("Could not read or write {p}: {e}")))?;
    out.push('\n');
    write_atomic(&path, out.as_bytes(), now)?;
    Ok(json!({ "path": p, "backup": backup.map(|b| b.display().to_string()), "keys_written": keys, "changed": true }))
}

// ------------------------------------------------------------------------------------------------ the route

async fn claude_code(State(st): State<Shared>, body: Bytes) -> Result<Json<Value>, ApiErr> {
    let write = parse_body(&body).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let project = parse_project(&body).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let path = match project {
        Some(p) => project_settings_path(&p),
        None => settings_path(&home_of(real_home()).map_err(|e| (StatusCode::BAD_REQUEST, e))?),
    };
    let key = st.api_key.read().await.clone();
    let env = env_values(st.port, &key);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let r = tokio::task::spawn_blocking(move || if write { write_settings_at(&path, &env, now) } else { Ok(preview_at(&path, &env)) })
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, coded("err_connect_io", &["", "internal failure"], "Could not read or write : internal failure")))?;
    r.map(Json).map_err(|e| (StatusCode::BAD_REQUEST, e))
}

// ------------------------------------------------------------------------------------------------ planted defects (tests only)

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A44_CONNECT").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
#[path = "connect_api_tests.rs"]
mod tests;
