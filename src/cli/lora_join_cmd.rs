//! `buriti lora join` (A70-TRAIN): a model and one or more adapters written as one new GGUF. A thin client of `lora_join.rs`: it asks for the
//! plan, prints it (with the licence of the base), starts the job and follows it. The files that go in are not changed.

use std::time::Duration;

use serde_json::{json, Value};

use super::{
    args::Args,
    common::human,
    ctx::{CliError, CliResult, Ctx},
    lora_cmd::{pick_adapter, resolve_model},
    quantize_cmd::pick_imatrix,
    registry::Instance,
};

pub const JOIN_USAGE: &str = "buriti lora join --adapter <id|name|file>[:strength] ... [--base <model>] [--type same|Q8_0|F16] [--imatrix <name>]";

/// `name:0.5` -> the name and the strength (1 when it is not given). Only a number after the last `:` is a strength: `C:\x.gguf` has none.
pub fn split_strength(s: &str) -> (&str, f64) {
    match s.rsplit_once(':') {
        Some((n, k)) if !n.is_empty() => match k.trim().parse::<f64>() {
            Ok(k) => (n, k),
            Err(_) => (s, 1.0),
        },
        _ => (s, 1.0),
    }
}

fn is_file_name(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    l.ends_with(".gguf") || l.ends_with(".safetensors")
}

/// The lines of the plan.
pub fn plan_text(p: &Value) -> String {
    let n = |k: &str| p[k].as_u64().unwrap_or(0);
    let types: Vec<&str> = p["types"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let mut s = format!(
        "{} -> {} ({}): {} tensors change ({}), {} are copied.",
        p["base"].as_str().unwrap_or("?"),
        p["output"].as_str().unwrap_or("?"),
        human(n("output_bytes")),
        n("changed"),
        types.join(", "),
        n("copied")
    );
    if p["lossy"].as_bool() == Some(true) {
        s.push_str("\nThe parts that change are written in a low-bit format again: small changes can be rounded away. --type Q8_0 keeps more of them, in a bigger file.");
    }
    let l = &p["licence"];
    if let Some(name) = l["license"].as_str() {
        s.push_str(&format!("\nThe licence of the base also applies to the new file: {name}."));
        if let Some(id) = l["catalog_id"].as_str() {
            s.push_str(&format!(" Its limits, if any: `buriti show {id}`."));
        }
    } else {
        s.push_str("\nThe file of the base does not say its licence; it also applies to the new file.");
    }
    s
}

/// How much of the change is in the file.
pub fn result_text(s: &Value) -> String {
    let pct = |k: &str| s[k].as_f64().unwrap_or(0.0) * 100.0;
    format!("Done: {} ({}). {:.0}% of what the adapters change is in the file; the rounding error is {:.0}% of the size of the change.", s["output"].as_str().unwrap_or(""), human(s["output_bytes"].as_u64().unwrap_or(0)), pct("kept"), pct("noise"))
}

/// What a joined file is made of, for `buriti show`.
pub fn joined_text(j: &Value) -> Option<String> {
    let base = j["base"].as_str().filter(|s| !s.is_empty())?;
    Some(format!("{base} + {}", j["adapters"].as_str().unwrap_or("?")))
}

pub async fn join(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(1, JOIN_USAGE)?;
    let wanted = a.all("adapter");
    if wanted.is_empty() {
        return Err(CliError::usage(format!("missing --adapter. Usage: {JOIN_USAGE}")));
    }
    let kind = a.get("type").unwrap_or("same");
    if crate::quantize::join::Target::parse(kind).is_err() {
        return Err(CliError::usage(format!("--type: \"{kind}\" is not one of same, Q8_0, F16")));
    }
    let c = ctx.client(Instance::Boot).await?;
    let list = c.get("/api/lora/adapters").await?;
    let list = list.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut adapters = Vec::new();
    for w in wanted {
        let (name, scale) = split_strength(w);
        adapters.push(if is_file_name(name) {
            // the instance may run in another folder
            let p = std::path::absolute(name).map_err(|e| CliError::fail(format!("{name}: {e}")))?;
            json!({ "path": p.display().to_string(), "scale": scale })
        } else {
            json!({ "id": pick_adapter(list, name)?, "scale": scale })
        });
    }
    let base = match a.get("base") {
        Some(b) => Some(resolve_model(&c, b).await?),
        None => None,
    };
    let imatrix = match a.get("imatrix") {
        Some(w) => {
            let l = c.get("/api/imatrix").await?;
            Some(pick_imatrix(l["items"].as_array().map(Vec::as_slice).unwrap_or(&[]), w)?)
        }
        None => None,
    };
    let body = json!({ "adapters": adapters, "base": base, "type": kind, "imatrix": imatrix });
    let plan = c.post("/api/lora/join/plan", &body).await?;
    if ctx.json {
        let mut p = plan.clone();
        p["status"] = json!("plan");
        ctx.say_json(&p);
    } else {
        ctx.say(&plan_text(&plan));
    }
    c.post("/api/lora/join", &body).await?;
    let mut last = u64::MAX;
    loop {
        let s = c.get("/api/lora/join/status").await?;
        match s["state"].as_str().unwrap_or("idle") {
            "running" => {
                let pct = s["done"].as_u64().unwrap_or(0).saturating_mul(100) / s["total"].as_u64().unwrap_or(0).max(1);
                if pct / 5 != last {
                    last = pct / 5;
                    if ctx.json {
                        ctx.say_json(&json!({ "status": "joining", "phase": s["phase"], "done": s["done"], "total": s["total"] }));
                    } else {
                        ctx.note(&format!("{}... {pct}%", s["phase"].as_str().unwrap_or("")));
                    }
                }
            }
            "done" => {
                let warnings: Vec<String> = s["warnings"].as_array().map(|w| w.iter().filter_map(Value::as_str).map(crate::errcode::english).collect()).unwrap_or_default();
                if ctx.json {
                    ctx.say_json(&json!({ "status": "done", "output": s["output"], "output_bytes": s["output_bytes"], "kept": s["kept"], "noise": s["noise"], "warnings": warnings }));
                } else {
                    warnings.iter().for_each(|w| ctx.note(&format!("Warning: {w}")));
                    ctx.say(&result_text(&s));
                }
                return Ok(());
            }
            "failed" => return Err(CliError::fail(s["error"].as_str().map(crate::errcode::english).unwrap_or_else(|| "joining failed".into()))),
            "cancelled" => return Err(CliError::fail("joining was cancelled; nothing was written")),
            _ => return Err(CliError::fail("nothing is being joined")),
        }
        tokio::time::sleep(Duration::from_millis(if cfg!(test) { 20 } else { 500 })).await;
    }
}
