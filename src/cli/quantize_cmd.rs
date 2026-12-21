//! `buriti quantize` (formats, per-tensor choices, presets, importance matrix) and `buriti imatrix make|list|delete` (A33-UI). Thin
//! clients of `/api/quantize/*` and `/api/imatrix/*`: the work happens in the instance. The pure helpers are tested in
//! `tests_a33_quantize.rs`.

use serde_json::{json, Value};

use super::{
    args::Args,
    common::{human, resolve_model, table, wait_download},
    ctx::{CliError, CliResult, Ctx},
    registry::Instance,
};

pub const QUANT_USAGE: &str = "buriti quantize <model> (--estimate | <TYPE> [--allow-requantize]) [--tensor-type <target=TYPE>]... [--preset <id>]... [--imatrix <name>]";
pub const IMATRIX_USAGE: &str = "buriti imatrix <model> [--text <file>] [--chunks <n>] [--ctx <n>] | buriti imatrix list | buriti imatrix delete <name> [--yes]";

/// The per-tensor choices of a command line: the presets (by id, with the strings the server listed) first, then the
/// `--tensor-type target=TYPE` lines, without repeating one. A preset the server does not know is a usage error that lists the ids.
pub fn collect_overrides(presets: &[Value], preset_ids: &[&str], tensor_types: &[&str]) -> Result<Vec<String>, CliError> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |s: String| {
        if !out.contains(&s) {
            out.push(s);
        }
    };
    for id in preset_ids {
        if crate::download::quantize_job::plant(7) {
            break; // planted: the presets are ignored
        }
        let Some(p) = presets.iter().find(|p| p["id"].as_str() == Some(*id)) else {
            let known: Vec<&str> = presets.iter().filter_map(|p| p["id"].as_str()).collect();
            return Err(CliError::usage(format!("unknown preset \"{id}\"; the presets are: {}", known.join(", "))));
        };
        for o in p["overrides"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            if let Some(s) = o.as_str() {
                add(s.to_string());
            }
        }
    }
    for t in tensor_types {
        let (target, ty) = t.split_once('=').unwrap_or(("", ""));
        if target.trim().is_empty() || ty.trim().is_empty() {
            return Err(CliError::usage(format!("--tensor-type \"{t}\": write it as target=TYPE (for example output=Q8_0 or name:blk.0.ffn_down=Q6_K)")));
        }
        add(format!("{}={}", target.trim(), ty.trim()));
    }
    Ok(out)
}

/// "Q4_K_M from model-f16.gguf; importance matrix x; output=Q8_0" for a file Buriti made (the `quantized` field of the list of models).
pub fn provenance_text(q: &Value) -> Option<String> {
    let ty = q["qtype"].as_str().filter(|s| !s.is_empty())?;
    let mut s = format!("{ty} from {}", q["from"].as_str().unwrap_or("?"));
    if let Some(i) = q["imatrix"].as_str().filter(|s| !s.is_empty()) {
        s.push_str(&format!("; importance matrix {i}"));
    }
    if let Some(o) = q["overrides"].as_str().filter(|s| !s.is_empty()) {
        s.push_str(&format!("; {}", o.replace(',', ", ")));
    }
    if q["requantized"].as_bool() == Some(true) {
        s.push_str("; made from an already quantized model");
    }
    Some(s)
}

/// The importance matrix named by `wanted`: the exact name, or a unique start of a name.
pub fn pick_imatrix(items: &[Value], wanted: &str) -> Result<String, CliError> {
    let w = wanted.trim();
    if w.is_empty() {
        return Err(CliError::usage("the importance matrix name is empty"));
    }
    let name = |i: &Value| i["name"].as_str().unwrap_or("").to_string();
    if let Some(i) = items.iter().find(|i| i["name"].as_str() == Some(w)) {
        return Ok(name(i));
    }
    let by_prefix: Vec<&Value> = items.iter().filter(|i| i["name"].as_str().is_some_and(|n| n.starts_with(w))).collect();
    match by_prefix.len() {
        0 => Err(CliError::not_found(format!("no importance matrix matches \"{w}\" (see `buriti imatrix list`)"))),
        1 => Ok(name(by_prefix[0])),
        _ => Err(CliError::usage(format!("\"{w}\" matches more than one importance matrix: {}", by_prefix.iter().map(|i| name(i)).collect::<Vec<_>>().join(", ")))),
    }
}

/// The note column of one format of the estimates.
fn note_of(x: &Value) -> String {
    if x["nothing_to_do"].as_bool() == Some(true) {
        "already this format".to_string()
    } else if x["fits"].as_bool() == Some(false) {
        "not enough free disk space".to_string()
    } else if x["needs_requantize"].as_bool() == Some(true) {
        "needs --allow-requantize".to_string()
    } else {
        x["warnings"].as_array().and_then(|w| w.first()).and_then(Value::as_str).map(crate::errcode::english).unwrap_or_default()
    }
}

/// The table of `--estimate`: every format with its bits and its size. With options (`with` = the answer for them) the size column is
/// the size WITH the options and a column shows the size without.
pub fn estimate_table(base: &Value, with: Option<&Value>) -> String {
    let shown = with.unwrap_or(base);
    let rows: Vec<Vec<String>> = shown["types"]
        .as_array()
        .map(|t| {
            t.iter()
                .map(|x| {
                    let ty = x["type"].as_str().unwrap_or("");
                    let bits = x["bits"].as_str().unwrap_or("").to_string();
                    let mut row = vec![ty.to_string(), bits, human(x["output_bytes"].as_u64().unwrap_or(0))];
                    if with.is_some() {
                        let plain = base["types"].as_array().and_then(|b| b.iter().find(|y| y["type"].as_str() == Some(ty)));
                        row.push(plain.map(|y| human(y["output_bytes"].as_u64().unwrap_or(0))).unwrap_or_default());
                    }
                    row.push(note_of(x));
                    row
                })
                .collect()
        })
        .unwrap_or_default();
    if with.is_some() {
        table(&["TYPE", "BITS", "OUTPUT (WITH OPTIONS)", "WITHOUT", "NOTE"], &rows)
    } else {
        table(&["TYPE", "BITS", "OUTPUT", "NOTE"], &rows)
    }
}

/// `buriti quantize <model> (--estimate | <TYPE> ...)`.
pub async fn quantize(ctx: &mut Ctx, a: Args) -> CliResult {
    a.needs(1, "the model", QUANT_USAGE)?;
    let estimate = a.has("estimate");
    if estimate {
        a.max(1, QUANT_USAGE)?;
    } else {
        a.needs(2, "the format (for example Q4_K_M)", QUANT_USAGE)?;
        a.max(2, QUANT_USAGE)?;
    }
    let (ids, mut tts) = (a.all("preset"), a.all("tensor-type"));
    if crate::download::quantize_job::plant(6) && tts.len() > 1 {
        tts = vec![tts[tts.len() - 1]]; // planted: only the last --tensor-type is kept
    }
    let c = ctx.client(Instance::Boot).await?;
    let name = resolve_model(&c, &a.pos[0]).await?;
    // what the server knows (the presets, the default sizes): asked when it is needed
    let base = if estimate || !ids.is_empty() { Some(c.get_q("/api/quantize/estimates", &[("model", name.as_str())]).await?) } else { None };
    let presets: Vec<Value> = base.as_ref().and_then(|b| b["presets"].as_array().cloned()).unwrap_or_default();
    let overrides = collect_overrides(&presets, &ids, &tts)?;
    if estimate {
        let base = base.unwrap_or(Value::Null);
        let with = if overrides.is_empty() { None } else { Some(c.get_q("/api/quantize/estimates", &[("model", name.as_str()), ("overrides", overrides.join(",").as_str())]).await?) };
        if ctx.json {
            let mut out = with.clone().unwrap_or_else(|| base.clone());
            if with.is_some() {
                if let Some(t) = out["types"].as_array_mut() {
                    for x in t.iter_mut() {
                        let plain = base["types"].as_array().and_then(|b| b.iter().find(|y| y["type"] == x["type"])).map(|y| y["output_bytes"].clone());
                        x["default_output_bytes"] = plain.unwrap_or(Value::Null);
                    }
                }
            }
            ctx.say_json(&out);
            return Ok(());
        }
        ctx.say(&format!("{} is {}.", name, human(base["input_bytes"].as_u64().unwrap_or(0))));
        if !overrides.is_empty() {
            ctx.say(&format!("With: {}", overrides.join(", ")));
        }
        ctx.say(&estimate_table(&base, with.as_ref()));
        return Ok(());
    }
    let kind = a.pos[1].clone();
    // the importance matrix: its name, checked against the list of the instance
    let imatrix = match a.get("imatrix") {
        Some(w) => {
            let l = c.get("/api/imatrix").await?;
            pick_imatrix(l["items"].as_array().map(Vec::as_slice).unwrap_or(&[]), w)?
        }
        None => String::new(),
    };
    let body = json!({ "model": name, "type": kind, "allow_requantize": a.has("allow-requantize"), "overrides": overrides, "imatrix": imatrix });
    let r = c.post("/api/quantize/start", &body).await.map_err(|e| if e.code == 1 { CliError::usage(e.msg) } else { e })?;
    let id = r["id"].as_str().unwrap_or("").to_string();
    let out = r["output"].as_str().unwrap_or("").to_string();
    if !ctx.json {
        let mut with = Vec::new();
        if !overrides.is_empty() {
            with.push(overrides.join(", "));
        }
        if !imatrix.is_empty() {
            with.push(format!("importance matrix {imatrix}"));
        }
        ctx.note(&format!("Converting {name} to {kind}{} -> {out} ...", if with.is_empty() { String::new() } else { format!(" ({})", with.join("; ")) }));
    }
    wait_download(&c, ctx, &id).await?;
    if ctx.json {
        ctx.say_json(&json!({ "status": "done", "id": id, "output": out }));
    } else {
        ctx.say(&format!("Done: {out}"));
    }
    Ok(())
}

/// The absolute path of a file given on the command line (relative to the current folder); it has to exist.
fn absolute_file(p: &str) -> Result<String, CliError> {
    let path = std::path::PathBuf::from(p.trim().trim_matches('"'));
    let abs = if path.is_absolute() { path } else { std::env::current_dir().map_err(|e| CliError::fail(format!("cannot read the current folder: {e}")))?.join(path) };
    if !abs.is_file() {
        return Err(CliError::not_found(format!("no such file: {}", abs.display())));
    }
    Ok(abs.display().to_string())
}

/// `buriti imatrix <model> [...] | list | delete <name>`.
pub async fn imatrix(ctx: &mut Ctx, a: Args) -> CliResult {
    a.needs(1, "the model, or list or delete", IMATRIX_USAGE)?;
    match a.pos[0].as_str() {
        "list" => {
            a.max(1, IMATRIX_USAGE)?;
            let c = ctx.client(Instance::Boot).await?;
            let l = c.get("/api/imatrix").await?;
            if ctx.json {
                ctx.say_json(&l);
                return Ok(());
            }
            let items = l["items"].as_array().cloned().unwrap_or_default();
            if items.is_empty() {
                ctx.say("No importance matrices yet. Make one with: buriti imatrix <model>");
                return Ok(());
            }
            let rows: Vec<Vec<String>> = items
                .iter()
                .map(|i| vec![i["name"].as_str().unwrap_or("").to_string(), i["model"].as_str().unwrap_or("").to_string(), i["chunks"].as_u64().unwrap_or(0).to_string(), human(i["bytes"].as_u64().unwrap_or(0)), i["dataset"].as_str().unwrap_or("").to_string()])
                .collect();
            ctx.say(&table(&["NAME", "MODEL", "CHUNKS", "SIZE", "DATASET"], &rows));
            Ok(())
        }
        "delete" => {
            a.needs(2, "the name of the importance matrix", IMATRIX_USAGE)?;
            a.max(2, IMATRIX_USAGE)?;
            let c = ctx.client(Instance::Boot).await?;
            let l = c.get("/api/imatrix").await?;
            let name = pick_imatrix(l["items"].as_array().map(Vec::as_slice).unwrap_or(&[]), &a.pos[1])?;
            if !ctx.confirm(&format!("Delete the importance matrix {name}?"), a.has("yes")).await? {
                return Err(CliError::fail("not deleted"));
            }
            c.post("/api/imatrix/delete", &json!({ "name": name })).await?;
            if ctx.json {
                ctx.say_json(&json!({ "removed": true, "name": name }));
            } else {
                ctx.say(&format!("Deleted: {name}"));
            }
            Ok(())
        }
        _ => {
            a.max(1, IMATRIX_USAGE)?;
            // the numbers and the file are checked here, before an instance is started for nothing
            let chunks = a.num::<u32>("chunks")?;
            let cx = a.num::<u32>("ctx")?;
            if chunks.is_some_and(|n| !(1..=400).contains(&n)) {
                return Err(CliError::usage("--chunks: use a number from 1 to 400"));
            }
            if cx.is_some_and(|n| !(64..=2048).contains(&n)) {
                return Err(CliError::usage("--ctx: use a number from 64 to 2048"));
            }
            let text = a.get("text").map(absolute_file).transpose()?;
            let wanted = a.pos[0].clone();
            let c = ctx.client(Instance::Boot).await?;
            let mut body = json!({});
            if std::path::Path::new(&wanted).is_absolute() && wanted.to_ascii_lowercase().ends_with(".gguf") {
                body["path"] = json!(wanted);
            } else {
                body["model"] = json!(resolve_model(&c, &wanted).await?);
            }
            if let Some(n) = chunks {
                body["chunks"] = json!(n);
            }
            if let Some(n) = cx {
                body["ctx"] = json!(n);
            }
            if let Some(t) = text {
                body["text_path"] = json!(t);
            }
            let r = c.post("/api/imatrix/start", &body).await.map_err(|e| if e.code == 1 { CliError::usage(e.msg) } else { e })?;
            let id = r["id"].as_str().unwrap_or("").to_string();
            let out = r["output"].as_str().unwrap_or("").to_string();
            if !ctx.json {
                ctx.note(&format!("Making the importance matrix {out} (the model runs in the own engine; this takes a while) ..."));
            }
            wait_download(&c, ctx, &id).await?;
            if ctx.json {
                ctx.say_json(&json!({ "status": "done", "id": id, "output": out }));
            } else {
                ctx.say(&format!("Done: {out}"));
            }
            Ok(())
        }
    }
}
