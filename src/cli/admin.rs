//! Commands about the instance and the installation: ps, stop, config, key, engine, doctor, help, version.

use serde_json::{json, Map, Value};

use super::{
    args::Args,
    client::{candidate_ports, Client},
    common::{human, table, wait_download},
    ctx::{CliError, CliResult, Ctx},
    lineedit,
    registry::{self, Instance},
};

pub async fn ps(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti ps")?;
    let c = ctx.client(Instance::Require).await?;
    let p = c.get("/api/cli/ps").await?;
    if ctx.json {
        ctx.say_json(&p);
        return Ok(());
    }
    let mb = |k: &str| human(p[k].as_u64().unwrap_or(0) * 1_048_576);
    let idle = match (p["idle_left_seconds"].as_u64(), p["idle_limit_minutes"].as_u64().unwrap_or(0)) {
        (Some(s), lim) => format!("unloads in {} min {} s (limit {lim} min)", s / 60, s % 60),
        (None, 0) => "never unloads".to_string(),
        (None, lim) => format!("limit {lim} min (not counting now)"),
    };
    let rows = vec![
        vec!["ENGINE".to_string(), p["engine"].as_str().unwrap_or("").to_string()],
        vec!["STATE".to_string(), format!("{}{}", p["state"].as_str().unwrap_or(""), p["message"].as_str().map(|m| format!(" ({})", crate::errcode::english(m))).unwrap_or_default())],
        vec!["MODEL".to_string(), p["model"].as_str().filter(|m| !m.is_empty()).unwrap_or("(none selected)").to_string()],
        vec!["MEMORY".to_string(), format!("Buriti {}; machine {} used of {}", mb("app_mb"), mb("ram_used_mb"), mb("ram_total_mb"))],
        vec!["IDLE".to_string(), idle],
        vec!["PORT".to_string(), p["port"].to_string()],
    ];
    ctx.say(&table(&["", ""], &rows).lines().skip(1).collect::<Vec<_>>().join("\n"));
    Ok(())
}

pub async fn stop(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti stop")?;
    let c = ctx.client(Instance::Require).await?;
    c.post("/api/engine/stop", &json!({})).await?;
    if ctx.json {
        ctx.say_json(&json!({ "stopped": true }));
    } else {
        ctx.say("Model unloaded.");
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ config

/// Finds `a.b.c` inside objects.
pub fn get_path<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, |cur, seg| cur.get(seg))
}

pub fn set_path(v: &mut Value, path: &str, new: Value) -> bool {
    let segs: Vec<&str> = path.split('.').collect();
    let mut cur = v;
    for (i, s) in segs.iter().enumerate() {
        let Some(next) = cur.get_mut(*s) else { return false };
        if i + 1 == segs.len() {
            *next = new;
            return true;
        }
        cur = next;
    }
    false
}

/// The typed value of `raw` for a setting whose current value is `current`.
pub fn coerce(current: &Value, raw: &str) -> Result<Value, String> {
    match current {
        Value::Bool(_) => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" | "1" => Ok(json!(true)),
            "false" | "off" | "no" | "0" => Ok(json!(false)),
            _ => Err(format!("\"{raw}\" is not true or false")),
        },
        Value::Number(n) => {
            let t = raw.trim();
            if n.is_f64() {
                t.parse::<f64>().ok().filter(|f| f.is_finite()).map(|f| json!(f)).ok_or_else(|| format!("\"{raw}\" is not a number"))
            } else if n.is_u64() {
                t.parse::<u64>().map(|x| json!(x)).map_err(|_| format!("\"{raw}\" is not a whole number of 0 or more"))
            } else {
                t.parse::<i64>().map(|x| json!(x)).map_err(|_| format!("\"{raw}\" is not a whole number"))
            }
        }
        Value::String(_) => Ok(json!(raw)),
        Value::Array(_) | Value::Object(_) => {
            let v: Value = serde_json::from_str(raw).map_err(|e| format!("this setting takes JSON: {e}"))?;
            if (current.is_array() && v.is_array()) || (current.is_object() && v.is_object()) {
                Ok(v)
            } else {
                Err(format!("this setting takes a JSON {}", if current.is_array() { "list" } else { "object" }))
            }
        }
        Value::Null => Ok(serde_json::from_str(raw).unwrap_or_else(|_| json!(raw))),
    }
}

fn show_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

pub async fn config(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti config get [<key>] | buriti config set <key> <value>";
    a.needs(1, "get or set", U)?;
    let sub = a.pos[0].as_str();
    match sub {
        "get" => {
            a.max(2, U)?;
            let c = ctx.client(Instance::Boot).await?;
            let s = c.get("/api/settings").await?;
            match a.pos.get(1) {
                None => {
                    if ctx.json {
                        ctx.say_json(&s);
                    } else {
                        let o: &Map<String, Value> = s.as_object().ok_or_else(|| CliError::fail("the settings are not an object"))?;
                        let mut keys: Vec<&String> = o.keys().collect();
                        keys.sort();
                        let w = keys.iter().map(|k| k.len()).max().unwrap_or(0);
                        ctx.say(&keys.iter().map(|k| format!("{:<w$} = {}", k, show_value(&o[*k]), w = w)).collect::<Vec<_>>().join("\n"));
                    }
                }
                Some(k) => {
                    let v = get_path(&s, k).ok_or_else(|| unknown_key(&s, k))?;
                    if ctx.json {
                        let mut one = Map::new();
                        one.insert(k.clone(), v.clone());
                        ctx.say_json(&Value::Object(one));
                    } else {
                        ctx.say(&show_value(v));
                    }
                }
            }
            Ok(())
        }
        "set" => {
            a.needs(3, "the key and the value", U)?;
            a.max(3, U)?;
            let (key, raw) = (a.pos[1].clone(), a.pos[2].clone());
            let c = ctx.client(Instance::Boot).await?;
            let mut s = c.get("/api/settings").await?;
            let cur = get_path(&s, &key).ok_or_else(|| unknown_key(&s, &key))?.clone();
            let want = coerce(&cur, &raw).map_err(|e| CliError::usage(format!("{key}: {e}")))?;
            set_path(&mut s, &key, want.clone());
            let r = c.put("/api/settings", &s).await.map_err(|e| if e.code == 1 { CliError::usage(format!("{key}: {}", e.msg)) } else { e })?;
            let saved = get_path(&r["settings"], &key).cloned().unwrap_or(Value::Null);
            let adjusted = saved != want;
            let restarted = r["restarted"].as_bool().unwrap_or(false);
            if ctx.json {
                ctx.say_json(&json!({ "key": key, "value": saved, "adjusted": adjusted, "restarted": restarted }));
            } else {
                ctx.say(&format!("{key} = {}", show_value(&saved)));
                if adjusted {
                    ctx.note(&format!("note: the server adjusted the value (you asked for {}).", show_value(&want)));
                }
                if restarted {
                    ctx.note("The engine restarted with the new settings.");
                }
                if let Some(m) = r["message"].as_str() {
                    ctx.note(&format!("warning: {}", crate::errcode::english(m)));
                }
            }
            Ok(())
        }
        other => Err(CliError::usage(format!("unknown config command \"{other}\". Usage: {U}"))),
    }
}

fn unknown_key(settings: &Value, key: &str) -> CliError {
    let mut keys: Vec<String> = settings.as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    keys.sort();
    CliError::usage(format!("unknown setting \"{key}\". Settings: {}", keys.join(", ")))
}

// ------------------------------------------------------------------------------------------------ key

pub async fn key(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti key [--show] [--rotate]")?;
    let c = ctx.client(Instance::Boot).await?;
    let rotate = a.has("rotate");
    let r = if rotate { c.post("/api/apikey", &json!({})).await? } else { c.get("/api/apikey").await? };
    let key = r["key"].as_str().unwrap_or("").to_string();
    let show = a.has("show");
    let file = ctx.paths.api_key_file().display().to_string();
    if ctx.json {
        let mut o = json!({ "file": file, "length": key.len(), "rotated": rotate });
        if show {
            o["key"] = json!(key);
        }
        ctx.say_json(&o);
        return Ok(());
    }
    if show {
        ctx.say(&key);
        return Ok(());
    }
    if rotate {
        ctx.say("A new API key was created; the old one no longer works. Print it with `buriti key --show`.");
    }
    ctx.say(&format!("API key file: {file}\nThe key has {} characters and is not shown. Use `buriti key --show` to print it.", key.len()));
    Ok(())
}

// ------------------------------------------------------------------------------------------------ engine

pub async fn engine(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti engine install [--backend cpu|vulkan|cuda] | buriti engine status";
    a.needs(1, "install or status", U)?;
    a.max(1, U)?;
    match a.pos[0].as_str() {
        "install" => {
            let backend = a.get("backend").unwrap_or("cpu").to_string();
            if !["cpu", "vulkan", "cuda"].contains(&backend.as_str()) {
                return Err(CliError::usage("--backend must be cpu, vulkan or cuda"));
            }
            let c = ctx.client(Instance::Boot).await?;
            c.post("/api/engine/download", &json!({ "backend": backend })).await?;
            if !ctx.json {
                ctx.note(&format!("Downloading the llama.cpp package ({backend}); the file is checked against the SHA-256 of its release..."));
            }
            let id = if backend == "cuda" { "cuda-engine" } else { "engine" };
            wait_download(&c, ctx, id).await?;
            if ctx.json {
                ctx.say_json(&json!({ "status": "done", "id": id }));
            } else {
                ctx.say("Done. The package is installed; choose it with `buriti config set engine_kind llama`.");
            }
            Ok(())
        }
        "status" => {
            let c = ctx.client(Instance::Boot).await?;
            let sys = c.get("/api/system").await?;
            let s = c.get("/api/settings").await?;
            let o = json!({ "engine_kind": s["engine_kind"], "package_found": sys["engine_found"], "path": sys["engine_path"] });
            if ctx.json {
                ctx.say_json(&o);
            } else {
                ctx.say(&format!(
                    "selected engine: {}\nllama.cpp package: {} ({})",
                    s["engine_kind"].as_str().unwrap_or(""),
                    if sys["engine_found"].as_bool() == Some(true) { "installed" } else { "not installed (`buriti engine install`)" },
                    sys["engine_path"].as_str().unwrap_or("")
                ));
            }
            Ok(())
        }
        other => Err(CliError::usage(format!("unknown engine command \"{other}\". Usage: {U}"))),
    }
}

// ------------------------------------------------------------------------------------------------ doctor

pub async fn doctor(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti doctor")?;
    let paths = ctx.paths.clone();
    let mut warnings: Vec<String> = Vec::new();
    let ram_mb = {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        sys.total_memory() / 1_048_576
    };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let models = std::fs::read_dir(&paths.models).map(|d| d.filter_map(Result::ok).filter(|e| e.file_name().to_string_lossy().to_ascii_lowercase().ends_with(".gguf")).count()).unwrap_or(0);
    let package = paths.engine_binary().is_file();
    let ports: Vec<Value> = candidate_ports(&paths, ctx.port).iter().map(|p| json!({ "port": p, "session_file": super::client::session_file(&paths, *p).is_file() })).collect();

    let found: Option<Client> = match &ctx.embedded {
        Some(e) => Some(Client::new(e.port, e.token.clone())),
        None => Client::discover(&paths, ctx.port).await,
    };
    let mut instance = Value::Null;
    if let Some(c) = &found {
        let st = c.get("/api/engine/status").await.unwrap_or(Value::Null);
        let sysj = c.get("/api/system").await.unwrap_or(Value::Null);
        let s = c.get("/api/settings").await.unwrap_or(Value::Null);
        instance = json!({ "port": c.port, "engine_state": st["state"], "engine_kind": s["engine_kind"], "model": s["model"], "gpus": sysj["gpus"], "gpu_adapters": sysj["gpu_adapters"], "gpu_note": sysj["gpu_note"] });
        if s["engine_kind"].as_str() == Some("llama") && !package {
            warnings.push("llama.cpp is the selected engine but its package is not installed: `buriti engine install`".into());
        }
    } else {
        warnings.push("no instance is running (start one with `buriti`); GPU and engine details need one".into());
    }
    if models == 0 {
        warnings.push("no models installed: `buriti search <text>` then `buriti pull <id>`".into());
    }
    if ram_mb > 0 && ram_mb <= crate::idle::LOW_RAM_MB {
        warnings.push(format!("low memory ({} MB): prefer small models; the automatic idle unload is on", ram_mb));
    }
    let o = json!({
        "version": env!("CARGO_PKG_VERSION"), "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "cpu_threads": threads, "ram_mb": ram_mb,
        "home": paths.home.display().to_string(), "models_dir": paths.models.display().to_string(), "models": models,
        "engine_package": package, "ports": ports, "instance": instance, "warnings": warnings,
    });
    if ctx.json {
        ctx.say_json(&o);
        return Ok(());
    }
    let mut lines = vec![
        format!("Buriti {} on {} {}", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH),
        format!("CPU threads: {threads}   RAM: {}", human(ram_mb * 1_048_576)),
        format!("Data folder: {}", paths.home.display()),
        format!("Models: {models} in {}", paths.models.display()),
        format!("llama.cpp package: {}", if package { "installed" } else { "not installed" }),
        format!("Ports tried: {}", ports.iter().map(|p| format!("{}{}", p["port"], if p["session_file"].as_bool() == Some(true) { " (session file)" } else { "" })).collect::<Vec<_>>().join(", ")),
    ];
    match &found {
        Some(c) => {
            lines.push(format!("Instance: running on port {}, engine {}", c.port, o["instance"]["engine_state"].as_str().unwrap_or("?")));
            if let Some(g) = o["instance"]["gpus"].as_array() {
                lines.push(format!("GPUs: {}", if g.is_empty() { "none detected".to_string() } else { g.iter().map(|x| x["name"].as_str().map(str::to_string).unwrap_or_else(|| x.to_string())).collect::<Vec<_>>().join("; ") }));
            }
        }
        None => lines.push("Instance: not running".into()),
    }
    if !warnings.is_empty() {
        lines.push("Warnings:".into());
        lines.extend(warnings.iter().map(|w| format!("  - {w}")));
    }
    ctx.say(&lines.join("\n"));
    Ok(())
}

// ------------------------------------------------------------------------------------------------ help, version

pub async fn help(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(1, "buriti help [<command>]")?;
    match a.pos.first() {
        None => {
            if ctx.json {
                ctx.say_json(&json!({ "commands": registry::COMMANDS.iter().filter(|c| ctx.in_prompt || !c.prompt_only).map(registry::command_json).collect::<Vec<_>>() }));
            } else {
                ctx.say(registry::render_overview(ctx.in_prompt).trim_end());
            }
        }
        Some(n) => {
            let c = registry::find(n).ok_or_else(|| CliError::usage(format!("unknown command \"{n}\"; `buriti help` lists them")))?;
            if ctx.json {
                ctx.say_json(&registry::command_json(c));
            } else {
                ctx.say(registry::render_command(c).trim_end());
            }
        }
    }
    Ok(())
}

pub async fn version(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti version")?;
    if ctx.json {
        ctx.say_json(&json!({ "version": env!("CARGO_PKG_VERSION"), "os": std::env::consts::OS, "arch": std::env::consts::ARCH }));
    } else {
        ctx.say(&format!("buriti {}", env!("CARGO_PKG_VERSION")));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ history

pub async fn history(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti history [--clear | --on | --off]";
    a.max(0, U)?;
    if ["clear", "on", "off"].iter().filter(|f| a.has(f)).count() > 1 {
        return Err(CliError::usage(format!("choose one of --clear, --on, --off. Usage: {U}")));
    }
    let home = ctx.paths.home.clone();
    if a.has("clear") {
        lineedit::clear(&home).map_err(|e| CliError::fail(format!("could not delete the history: {e}")))?;
        if ctx.json {
            ctx.say_json(&json!({ "cleared": true }));
        } else {
            ctx.say("History deleted.");
        }
        return Ok(());
    }
    if a.has("on") || a.has("off") {
        lineedit::set_enabled(&home, a.has("on")).map_err(|e| CliError::fail(format!("could not change the history setting: {e}")))?;
        let on = lineedit::enabled(&home);
        if ctx.json {
            ctx.say_json(&json!({ "enabled": on }));
        } else if on {
            ctx.say("The prompt remembers the commands you type.");
        } else if a.has("on") {
            ctx.say("The history stays off for this run because BURITI_CLI_HISTORY says so.");
        } else {
            ctx.say("The prompt does not remember commands any more (the stored ones stay until `buriti history --clear`).");
        }
        return Ok(());
    }
    let entries = lineedit::load(&home);
    let on = lineedit::enabled(&home);
    if ctx.json {
        ctx.say_json(&json!({ "enabled": on, "file": lineedit::history_path(&home).display().to_string(), "entries": entries }));
        return Ok(());
    }
    for (i, e) in entries.iter().enumerate() {
        ctx.say(&format!("{:>4}  {e}", i + 1));
    }
    if entries.is_empty() {
        ctx.say("No commands stored yet.");
    }
    ctx.say(&format!("History is {}.", if on { "on" } else { "off" }));
    Ok(())
}
