//! Helpers shared by the command groups: model name resolution, waiting for the engine, following a download, text tables.

use std::time::Duration;

use serde_json::{json, Value};

use super::{
    client::Client,
    ctx::{CliError, Ctx},
};

pub fn human(bytes: u64) -> String {
    crate::download::quantize_job::human(bytes)
}

/// A left-aligned text table.
pub fn table(head: &[&str], rows: &[Vec<String>]) -> String {
    let mut w: Vec<usize> = head.iter().map(|h| h.chars().count()).collect();
    for r in rows {
        for (i, c) in r.iter().enumerate() {
            if i < w.len() {
                w[i] = w[i].max(c.chars().count());
            }
        }
    }
    let line = |cells: Vec<&str>| -> String {
        let mut s = String::new();
        for (i, c) in cells.iter().enumerate() {
            if i + 1 == cells.len() {
                s.push_str(c);
            } else {
                s.push_str(&format!("{:<width$}  ", c, width = w[i]));
            }
        }
        s.trim_end().to_string()
    };
    let mut out = vec![line(head.to_vec())];
    for r in rows {
        out.push(line(r.iter().map(String::as_str).collect()));
    }
    out.join("\n")
}

/// The name of an installed model from what the user typed: the exact name, ignoring case, with `.gguf` added, or a part of the
/// name when it is unique. Not found = exit 4; several = usage error that lists them.
pub fn pick_model(names: &[String], wanted: &str) -> Result<String, CliError> {
    let w = wanted.trim();
    if w.is_empty() {
        return Err(CliError::usage("the model name is empty"));
    }
    let lw = w.to_lowercase();
    if let Some(n) = names.iter().find(|n| n.as_str() == w) {
        return Ok(n.clone());
    }
    let same: Vec<&String> = names.iter().filter(|n| n.to_lowercase() == lw || n.to_lowercase() == format!("{lw}.gguf")).collect();
    if same.len() == 1 {
        return Ok(same[0].clone());
    }
    let part: Vec<&String> = names.iter().filter(|n| n.to_lowercase().contains(&lw)).collect();
    match part.len() {
        0 => Err(CliError::not_found(format!("no installed model matches \"{w}\" (see `buriti list`)"))),
        1 => Ok(part[0].clone()),
        _ => Err(CliError::usage(format!("\"{w}\" matches more than one model: {}", part.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")))),
    }
}

/// The installed models as `GET /api/models` lists them.
pub async fn installed(client: &Client) -> Result<Value, CliError> {
    client.get("/api/models").await
}

pub fn model_names(list: &Value) -> Vec<String> {
    list["models"].as_array().map(|a| a.iter().filter_map(|m| m["name"].as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// Resolves what the user typed to an installed model name.
pub async fn resolve_model(client: &Client, wanted: &str) -> Result<String, CliError> {
    let list = installed(client).await?;
    pick_model(&model_names(&list), wanted)
}

/// The path of the model in use when `wanted` is its file name (with or without `.gguf`, any case).
pub fn current_by_name(model_path: &str, wanted: &str) -> Option<String> {
    let name = model_path.rsplit(['/', '\\']).next().unwrap_or("").to_lowercase();
    let w = wanted.trim().to_lowercase();
    (!w.is_empty() && (name == w || name == format!("{w}.gguf"))).then(|| model_path.to_string())
}

/// Makes `wanted` (an installed name, or the absolute path of a .gguf) the model in use. The engine is not restarted when it already is.
pub async fn select_model(client: &Client, wanted: &str) -> Result<String, CliError> {
    let mut s = client.get("/api/settings").await?;
    let is_path = std::path::Path::new(wanted).is_absolute();
    let (name, path) = if is_path {
        if !std::path::Path::new(wanted).exists() {
            return Err(CliError::not_found(format!("no such file: {wanted}")));
        }
        (String::new(), wanted.to_string())
    } else {
        match resolve_model(client, wanted).await {
            Ok(n) => (n, String::new()),
            // a model used from another folder is not in the list of installed ones, but the API and `ps` call it by its file name
            Err(e) => match current_by_name(s["model_path"].as_str().unwrap_or(""), wanted) {
                Some(p) => (String::new(), p),
                None => return Err(e),
            },
        }
    };
    let is_path = is_path || !path.is_empty();
    let shown = if is_path { path.clone() } else { name.clone() };
    let same = s["model"].as_str() == Some(name.as_str()) && s["model_path"].as_str() == Some(path.as_str());
    if !same {
        s["model"] = json!(name);
        s["model_path"] = json!(path);
        client.put("/api/settings", &s).await?;
    }
    Ok(shown)
}

/// Waits until the engine can answer. Starts it when it is stopped; a model unloaded for being idle (sleeping) wakes by itself on the
/// next request. A failure of the engine is the error.
pub async fn ensure_ready(client: &Client, ctx: &mut Ctx) -> Result<(), CliError> {
    let mut started = false;
    let mut told = false;
    loop {
        let st = client.get("/api/engine/status").await?;
        match st["state"].as_str().unwrap_or("") {
            "ready" | "sleeping" => return Ok(()),
            "starting" => {
                if !told {
                    ctx.note("Loading the model...");
                    told = true;
                }
            }
            "error" => {
                let m = st["message"].as_str().map(crate::errcode::english).unwrap_or_else(|| "the engine failed to start".into());
                return Err(CliError::fail(m));
            }
            _ => {
                if started {
                    return Err(CliError::fail("the engine stopped right after starting (see the server log)"));
                }
                started = true;
                client.post("/api/engine/start", &json!({})).await?;
            }
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
}

/// Follows a job of `/api/downloads` until it ends. Human output: a progress line on stderr; `--json`: one object per line on stdout.
/// Returns the final entry.
pub async fn wait_download(client: &Client, ctx: &mut Ctx, id: &str) -> Result<Value, CliError> {
    let mut last_pct: i64 = -1;
    let mut last_emit = std::time::Instant::now();
    loop {
        let list = client.get("/api/downloads").await?;
        let item = list.as_array().and_then(|a| a.iter().find(|i| i["id"].as_str() == Some(id))).cloned();
        let Some(it) = item else {
            return Err(CliError::fail(format!("the job {id} is not in the list of downloads")));
        };
        let (done, total) = (it["done"].as_u64().unwrap_or(0), it["total"].as_u64().unwrap_or(0));
        match it["state"].as_str().unwrap_or("") {
            "done" => {
                if !ctx.json && ctx.tty {
                    eprintln!();
                }
                return Ok(it);
            }
            "error" => {
                let m = it["message"].as_str().map(crate::errcode::english).unwrap_or_else(|| "the job failed".into());
                return Err(CliError::fail(m));
            }
            _ => {}
        }
        let pct = if total > 0 { (done.saturating_mul(100) / total) as i64 } else { 0 };
        if ctx.json {
            if pct != last_pct && last_emit.elapsed() >= Duration::from_millis(500) {
                ctx.say_json(&json!({ "status": "downloading", "id": id, "done": done, "total": total }));
                last_emit = std::time::Instant::now();
                last_pct = pct;
            }
        } else if pct != last_pct {
            let line = format!("{id}: {pct}%  ({} of {})", human(done), human(total));
            if ctx.tty {
                eprint!("\r{line}   ");
            } else if pct % 10 == 0 {
                eprintln!("{line}");
            }
            last_pct = pct;
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
}
