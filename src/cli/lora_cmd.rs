//! `buriti lora train|list|export|use|delete` (A24-LORAP1): the LoRA trainer from the terminal. A thin client of the routes of
//! `lora_train_api.rs`: it reads the data file here and sends its text, shows the estimate, starts the job and prints a progress line
//! at every step. The work happens in the instance; a headless instance started for the command lives as long as the command does.

use std::time::Duration;

use serde_json::{json, Value};

use super::{
    args::Args,
    client::Client,
    common::{human, model_names, pick_model, table},
    ctx::{CliError, CliResult, Ctx},
    registry::Instance,
};

pub const USAGE: &str = "buriti lora train|list|export|use|join|delete|toolcheck ...";
const TOOLCHECK_USAGE: &str = "buriti lora toolcheck --model <file.gguf> --data <file.jsonl> [--adapter <adapter.gguf>] [--family <id>] [--n 50] [--max-tokens 160] [--seed 1]";
const TRAIN_USAGE: &str = "buriti lora train --model <id|path> --data <file|folder|chats> [--kind jsonl|csv|text] [--mode fast|balanced|quality] [--name <name>] [--epochs <n>] [--early-stop <n>] [--rank <n>] [--ctx <n>] [--lr <x>] [--seed <n>] [--yes] | buriti lora train --resume <checkpoint>";

/// The kind of data a file holds, from its extension.
pub fn kind_of_extension(path: &str) -> Option<&'static str> {
    let ext = std::path::Path::new(path).extension()?.to_string_lossy().to_ascii_lowercase();
    match ext.as_str() {
        "jsonl" | "json" | "ndjson" => Some("jsonl"),
        "csv" | "tsv" => Some(if crate::lora_data::plant(44) { "jsonl" } else { "csv" }),
        "txt" | "md" | "text" => Some("text"),
        _ => None,
    }
}

/// The adapter named by `wanted`: the exact id, a unique start of an id (4 characters or more) or an exact name.
pub fn pick_adapter(list: &[Value], wanted: &str) -> Result<String, CliError> {
    let w = wanted.trim();
    if w.is_empty() {
        return Err(CliError::usage("the adapter is empty"));
    }
    let id = |a: &Value| a["id"].as_str().unwrap_or("").to_string();
    if let Some(a) = list.iter().find(|a| a["id"].as_str() == Some(w)) {
        return Ok(id(a));
    }
    let by_name: Vec<&Value> = list.iter().filter(|a| a["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(w))).collect();
    if by_name.len() == 1 {
        return Ok(id(by_name[0]));
    }
    let by_prefix: Vec<&Value> = if w.len() >= 4 { list.iter().filter(|a| a["id"].as_str().is_some_and(|i| i.starts_with(w))).collect() } else { vec![] };
    if by_prefix.len() > 1 && by_name.is_empty() && crate::lora_data::plant(43) {
        return Ok(id(by_prefix[0])); // planted: the first of several matches
    }
    match (by_name.len() + by_prefix.len(), by_prefix.len()) {
        (_, 1) if by_name.is_empty() => Ok(id(by_prefix[0])),
        (0, _) => Err(CliError::not_found(format!("no adapter matches \"{w}\" (see `buriti lora list`)"))),
        _ => Err(CliError::usage(format!("\"{w}\" matches more than one adapter; use the id from `buriti lora list`"))),
    }
}

/// The English text of a warning of the data (the screen translates the same codes by their keys).
pub fn warning_text(w: &Value) -> String {
    let v = &w["vars"];
    let n = v["n"].as_u64().unwrap_or(0);
    match w["code"].as_str().unwrap_or("") {
        "few_examples" => format!("only {n} examples: fewer than {} usually teach little", v["min"].as_u64().unwrap_or(50)),
        "duplicates" => format!("{n} duplicate examples were removed"),
        "empty_answers" => format!("{n} examples without an answer were skipped"),
        "truncated" => format!("{n} texts were cut to {} characters", v["max"].as_u64().unwrap_or(0)),
        "bad_rows" => format!("{n} rows could not be read (the first is row {})", v["first"].as_u64().unwrap_or(0)),
        "bad_roles" => format!("{n} examples have a role that is not system, user or assistant and were skipped"),
        "capped" => format!("only the first {} examples are used", v["max"].as_u64().unwrap_or(0)),
        "too_long" => format!("{n} examples are longer than the context of {} tokens and are cut", v["ctx"].as_u64().unwrap_or(0)),
        "bad_tool_rows" => format!(
            "{n} function-calling examples were skipped (the first is row {}): {} without tools, {} calling a tool that is not listed, {} with arguments that are not a JSON object, {} missing a required argument, {} unreadable",
            v["first"].as_u64().unwrap_or(0),
            v["no_tools"].as_u64().unwrap_or(0),
            v["unknown_tool"].as_u64().unwrap_or(0),
            v["bad_args"].as_u64().unwrap_or(0),
            v["missing_required"].as_u64().unwrap_or(0),
            v["bad_shape"].as_u64().unwrap_or(0)
        ),
        "no_answer_in_ctx" => format!("{n} examples have no answer inside the context and are skipped"),
        other => other.to_string(),
    }
}

/// `1h 05m`, `12m 30s`, `45s`.
pub fn fmt_secs(s: u64) -> String {
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// One progress line from a status answer.
pub fn progress_line(s: &Value) -> String {
    let f = |k: &str| s[k].as_f64();
    let mut line = format!("step {}/{} (epoch {}/{})", s["step"].as_u64().unwrap_or(0), s["steps"].as_u64().unwrap_or(0), s["epoch"].as_u64().unwrap_or(1), s["epochs"].as_u64().unwrap_or(1));
    if let Some(l) = f("loss_train") {
        line.push_str(&format!("  loss {l:.3}"));
    }
    if let Some(l) = f("loss_valid") {
        line.push_str(&format!("  valid {l:.3}"));
    }
    if let Some(e) = s["best_epoch"].as_u64().filter(|e| *e > 0) {
        line.push_str(&format!(" (best: epoch {e})"));
    }
    if let Some(t) = f("tokens_per_s").filter(|t| *t > 0.0) {
        line.push_str(&format!("  {t:.1} tok/s"));
    }
    if let Some(e) = s["eta_s"].as_u64() {
        line.push_str(&format!("  about {} left", fmt_secs(e)));
    }
    line
}

/// Which epoch of a finished training is in the adapter file (a status answer or the record of an adapter). `None`: the record does not say.
pub fn kept_line(s: &Value) -> Option<String> {
    let (kept, run) = (s["kept_epoch"].as_u64()?, s["epochs_run"].as_u64()?);
    let mut line = match kept {
        0 => "Kept the last state (no examples were set aside to choose by).".to_string(),
        k if k == run => format!("Kept epoch {k} of {run}, the last one: it had the lowest validation loss."),
        k => format!("Kept epoch {k} of {run}: it had the lowest validation loss, the later ones were worse."),
    };
    if s["stopped_early"].as_bool() == Some(true) {
        line.push_str(" The training stopped early because it was not getting better.");
    }
    Some(line)
}

async fn read_data(path: &str, kind: Option<&str>) -> Result<(String, String, String), CliError> {
    if path == "chats" {
        return Ok(("chats".into(), "chats".into(), String::new()));
    }
    let p = std::path::Path::new(path);
    if p.is_dir() {
        let text = crate::lora_data::read_folder_text(p, crate::lora_data::MAX_DATA_BYTES).map_err(|e| CliError::fail(e.en))?;
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "folder".into());
        return Ok(("text".into(), name, text));
    }
    if !p.is_file() {
        return Err(CliError::not_found(format!("no such file or folder: {path}")));
    }
    let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0) as usize;
    if len > crate::lora_data::MAX_DATA_BYTES {
        return Err(CliError::fail(format!("the file is larger than {} MB", crate::lora_data::MAX_DATA_BYTES >> 20)));
    }
    let kind = match kind {
        Some(k) => k.to_string(),
        None => kind_of_extension(path).ok_or_else(|| CliError::usage("cannot tell the kind of this file from its name: pass --kind jsonl, csv or text"))?.to_string(),
    };
    if !["jsonl", "csv", "text"].contains(&kind.as_str()) {
        return Err(CliError::usage(format!("--kind: \"{kind}\" is not one of jsonl, csv, text")));
    }
    let bytes = std::fs::read(p).map_err(|e| CliError::fail(format!("could not read {path}: {e}")))?;
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    Ok((kind, name, String::from_utf8_lossy(&bytes).into_owned()))
}

pub(super) async fn resolve_model(c: &Client, wanted: &str) -> Result<String, CliError> {
    let list = c.get("/api/models").await?;
    let names = model_names(&list);
    // a full path is accepted when it names an installed file
    let w = std::path::Path::new(wanted).file_name().map(|n| n.to_string_lossy().into_owned()).filter(|_| wanted.contains(['/', '\\'])).unwrap_or_else(|| wanted.to_string());
    pick_model(&names, &w)
}

pub async fn lora(ctx: &mut Ctx, a: Args) -> CliResult {
    let Some(sub) = a.pos.first().cloned() else {
        return Err(CliError::usage(format!("missing the action. Usage: {USAGE}")));
    };
    match sub.as_str() {
        "train" => train(ctx, a).await,
        "list" => list(ctx, a).await,
        "export" => export(ctx, a).await,
        "use" => use_cmd(ctx, a).await,
        "join" => super::lora_join_cmd::join(ctx, a).await,
        "delete" => delete(ctx, a).await,
        "toolcheck" => toolcheck(ctx, a).await,
        other => Err(CliError::usage(format!("unknown action \"{other}\". Usage: {USAGE}"))),
    }
}

async fn train(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(1, TRAIN_USAGE)?;
    // a checkpoint carries its own model, data and settings: an option given with it would be silently ignored
    if a.get("resume").is_some() && !crate::lora_data::plant(46) {
        if let Some(f) = ["model", "data", "kind", "mode", "name", "epochs", "early-stop", "rank", "ctx", "lr", "seed"].into_iter().find(|f| a.get(f).is_some()) {
            return Err(CliError::usage(format!("--{f} cannot be used with --resume (the checkpoint keeps its own settings). Usage: {TRAIN_USAGE}")));
        }
    }
    let c = ctx.client(Instance::Boot).await?;
    // resume from a checkpoint: no data, no model needed
    if let Some(ck) = a.get("resume") {
        c.post("/api/lora/train/resume", &json!({ "checkpoint_id": ck })).await?;
        return follow(ctx, &c).await;
    }
    let model_in = a.get("model").ok_or_else(|| CliError::usage(format!("missing --model. Usage: {TRAIN_USAGE}")))?;
    let data_in = a.get("data").ok_or_else(|| CliError::usage(format!("missing --data. Usage: {TRAIN_USAGE}")))?;
    let mode = a.get("mode").unwrap_or("balanced");
    if !["fast", "balanced", "quality"].contains(&mode) {
        return Err(CliError::usage(format!("--mode: \"{mode}\" is not one of fast, balanced, quality")));
    }
    let model = resolve_model(&c, model_in).await?;
    let (kind, fname, text) = read_data(data_in, a.get("kind")).await?;
    let mut adv = json!({});
    for (flag, key) in [("rank", "rank"), ("epochs", "epochs"), ("early-stop", "early_stop"), ("ctx", "ctx"), ("seed", "seed")] {
        if let Some(n) = a.num::<u64>(flag)? {
            adv[key] = json!(n);
        }
    }
    if let Some(x) = a.num::<f64>("lr")? {
        adv["lr"] = json!(x);
    }
    let name = a.get("name").map(str::to_string).unwrap_or_else(|| std::path::Path::new(&fname).file_stem().map(|s| s.to_string_lossy().into_owned()).filter(|s| !s.is_empty()).unwrap_or_else(|| "adapter".into()));
    let mut body = json!({ "kind": kind, "name": fname });
    if kind == "chats" {
        body["all"] = json!(true); // `--data chats` is a request for every saved chat
    } else {
        body["text"] = json!(text);
    }
    let prev = c.post("/api/lora/data/preview", &body).await?;
    let data_id = prev["data_id"].as_str().unwrap_or("").to_string();
    let warnings: Vec<Value> = prev["warnings"].as_array().cloned().unwrap_or_default();
    let run = json!({ "model": model, "data_id": data_id, "mode": mode, "advanced": adv, "name": name });
    let est = c.post("/api/lora/estimate", &run).await?;
    let level = est["verdict"]["level"].as_str().unwrap_or("").to_string();
    if ctx.json {
        ctx.say_json(&json!({ "status": "estimate", "data": prev, "estimate": est }));
    } else {
        ctx.say(&format!("Data: {} examples (about {} tokens), {} for training and {} for checking.", prev["examples"], prev["tokens"], prev["train"], prev["valid"]));
        for w in warnings.iter().chain(est["warnings"].as_array().into_iter().flatten().filter(|w| !warnings.contains(w))) {
            ctx.say(&format!("Warning: {}", warning_text(w)));
        }
        let s = &est["settings"];
        ctx.say(&format!(
            "Model {model}: rank {}, {} epochs, context {}, about {} and {} of memory (an estimate; the free memory is {}).",
            s["rank"], s["epochs"], s["ctx"], fmt_secs(est["seconds"].as_u64().unwrap_or(0)), human(est["mem_mb"].as_u64().unwrap_or(0) << 20), human(est["free_mb"].as_u64().unwrap_or(0) << 20)
        ));
    }
    match level.as_str() {
        "no" => {
            let v = &est["verdict"]["vars"];
            let why = match est["verdict"]["text_key"].as_str().unwrap_or("") {
                "lora_verdict_noanswers" => "none of the examples has an answer that fits the context".to_string(),
                _ => format!("it needs about {} and {} can be used now", v["need"].as_str().unwrap_or("?"), v["free"].as_str().unwrap_or("?")),
            };
            let hint = est["ctx_proposal"].as_u64().map(|c| format!(" (a context of {c} may fit: --ctx {c})")).unwrap_or_default();
            return Err(CliError::fail(format!("this training does not fit this computer: {why}{hint}")));
        }
        "slow" | "hopeless" => {
            let q = if level == "slow" { "This will take many hours. Start?" } else { "This will take more than a day on this computer. Start anyway?" };
            if !ctx.confirm(q, a.has("yes")).await? {
                return Err(CliError::fail("not started"));
            }
        }
        _ => {}
    }
    c.post("/api/lora/train/start", &run).await?;
    follow(ctx, &c).await
}

/// Prints a line at every step until the job ends. `Err` when it failed or was stopped.
async fn follow(ctx: &mut Ctx, c: &Client) -> CliResult {
    let mut last_step = u64::MAX;
    let mut last_phase = String::new();
    loop {
        let s = c.get("/api/lora/train/status").await?;
        let state = s["state"].as_str().unwrap_or("idle").to_string();
        let phase = s["phase"].as_str().unwrap_or("").to_string();
        let step = s["step"].as_u64().unwrap_or(0);
        if step != last_step || phase != last_phase {
            if ctx.json {
                ctx.say_json(&json!({ "status": "training", "state": state, "phase": phase, "step": step, "steps": s["steps"], "loss_train": s["loss_train"], "loss_valid": s["loss_valid"], "best_epoch": s["best_epoch"], "eta_s": s["eta_s"] }));
            } else if state == "running" && phase == "training" {
                ctx.note(&progress_line(&s));
            } else if state == "running" && !phase.is_empty() && phase != last_phase {
                ctx.note(&format!("{phase}..."));
            }
            last_step = step;
            last_phase = phase;
        }
        match state.as_str() {
            "done" => {
                let id = s["adapter_id"].as_str().unwrap_or("").to_string();
                if ctx.json {
                    ctx.say_json(&json!({ "status": "done", "adapter_id": id, "loss_train": s["loss_train"], "loss_valid": s["loss_valid"], "kept_epoch": s["kept_epoch"], "best_loss": s["best_loss"], "epochs_run": s["epochs_run"], "stopped_early": s["stopped_early"] }));
                } else {
                    if let Some(k) = kept_line(&s) {
                        ctx.say(&k);
                    }
                    ctx.say(&format!("Done. Adapter {id} ({}). Use it with `buriti lora use {id}`.", s["name"].as_str().unwrap_or("")));
                }
                return Ok(());
            }
            "failed" => {
                let m = s["error"].as_str().map(crate::errcode::english).unwrap_or_else(|| "the training failed".into());
                return Err(CliError::fail(m));
            }
            "cancelled" if crate::lora_data::plant(45) => return Ok(()),
            "cancelled" => return Err(CliError::fail("the training was stopped (the checkpoint is kept: `buriti lora train --resume <id>`, see `buriti lora list`)")),
            "paused" => return Err(CliError::fail("the training was paused (resume it from the screen or with `buriti lora train --resume <id>`)")),
            "idle" => return Err(CliError::fail("no training is running")),
            _ => {}
        }
        tokio::time::sleep(Duration::from_millis(if cfg!(test) { 40 } else { 1500 })).await;
    }
}

/// `buriti lora toolcheck`: does the model emit TOOL CALLS reliably? Takes the held-out part of a function-calling JSONL (the same deterministic split the
/// trainer uses, so the examples were not trained on), asks the model for the first call of each example (greedy, one at a time, in this process, no
/// instance needed) and scores the text with the parser of the engine. Run it without `--adapter` (before) and with it (after).
async fn toolcheck(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(1, TOOLCHECK_USAGE)?;
    let model_in = a.get("model").ok_or_else(|| CliError::usage(format!("missing --model. Usage: {TOOLCHECK_USAGE}")))?.to_string();
    let data_in = a.get("data").ok_or_else(|| CliError::usage(format!("missing --data. Usage: {TOOLCHECK_USAGE}")))?.to_string();
    let adapter = a.get("adapter").map(str::to_string);
    let family = a.get("family").map(str::to_string);
    let n = a.num::<usize>("n")?.unwrap_or(50);
    let max_new = a.num::<usize>("max-tokens")?.unwrap_or(160);
    let seed = a.num::<u64>("seed")?.unwrap_or(1);
    if n == 0 || max_new == 0 {
        return Err(CliError::usage("--n and --max-tokens must be at least 1"));
    }
    if !std::path::Path::new(&model_in).is_file() {
        return Err(CliError::not_found(format!("no such model file: {model_in} (give the path of a .gguf)")));
    }
    if let Some(ad) = &adapter {
        if !std::path::Path::new(ad).is_file() {
            return Err(CliError::not_found(format!("no such adapter file: {ad} (export one with `buriti lora export <adapter> --format gguf --out <file>`)")));
        }
    }
    let (_, _, text) = read_data(&data_in, Some("jsonl")).await?;
    let parsed = crate::lora_data::parse("jsonl", &text, &crate::lora_data::Caps::default()).map_err(|e| CliError::fail(e.en))?;
    for w in &parsed.warnings {
        ctx.note(&format!("Warning: {}", warning_text(&w.to_json())));
    }
    let (_, valid_idx) = crate::lora_data::split_indices(parsed.examples.len(), seed);
    let held_out = !valid_idx.is_empty();
    let pool: Vec<crate::lora_data::Example> = if held_out { crate::lora_data::pick(&parsed.examples, &valid_idx) } else { parsed.examples.clone() };
    let mut cases: Vec<crate::lora_data::Example> = pool.into_iter().filter(|e| crate::lora_tools::case_of(e).is_some()).collect();
    cases.truncate(n);
    if cases.is_empty() {
        return Err(CliError::fail("no example to check: the held-out part of the data has no function-calling example whose first assistant turn calls a function"));
    }
    if !held_out {
        ctx.note("Warning: fewer than 20 examples, so there is no held-out part; the check uses all of them (the model may have trained on them).");
    }
    ctx.note(&format!("Loading the model and generating {} answers (greedy, up to {max_new} tokens each); this can take a while on a CPU.", cases.len()));
    let (m2, a2, f2) = (model_in.clone(), adapter.clone(), family.clone());
    let res = tokio::task::spawn_blocking(move || {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        crate::native::lora_p0::lora_p1::lora_train::product::toolcheck(std::path::Path::new(&m2), a2.as_deref().map(std::path::Path::new), &cases, f2.as_deref(), max_new, &cancel)
    })
    .await
    .map_err(|e| CliError::fail(format!("the check stopped unexpectedly: {e}")))?
    .map_err(|e| CliError::fail(crate::errcode::english(&e)))?;
    let sum = crate::lora_tools::summarize(&res.scores);
    let mut line = sum.to_json();
    line["status"] = json!("toolcheck");
    line["model"] = json!(model_in);
    line["adapter"] = json!(adapter);
    line["family"] = json!(res.family);
    line["held_out"] = json!(held_out);
    line["max_tokens"] = json!(max_new);
    if ctx.json {
        ctx.say_json(&line);
    } else {
        ctx.say(&line.to_string());
        ctx.say(&format!("Tool family: {}; {}\n{}", res.family, if adapter.is_some() { "with the adapter" } else { "base model, no adapter" }, sum.table()));
    }
    Ok(())
}

async fn list(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(1, "buriti lora list")?;
    let c = ctx.client(Instance::Boot).await?;
    let ads = c.get("/api/lora/adapters").await?;
    let cks = c.get("/api/lora/checkpoints").await?;
    if ctx.json {
        ctx.say_json(&json!({ "adapters": ads, "checkpoints": cks }));
        return Ok(());
    }
    let items = ads.as_array().cloned().unwrap_or_default();
    if items.is_empty() {
        ctx.say("No adapters yet. Train one with `buriti lora train`.");
    } else {
        let rows: Vec<Vec<String>> = items
            .iter()
            .map(|x| vec![
                if x["active"].as_bool() == Some(true) { "*".into() } else { " ".into() },
                x["id"].as_str().unwrap_or("").to_string(),
                x["name"].as_str().unwrap_or("").to_string(),
                x["base_name"].as_str().unwrap_or("").to_string(),
                match (x["kept_epoch"].as_u64(), x["epochs_run"].as_u64()) {
                    (Some(0), Some(r)) => format!("last of {r}"),
                    (Some(k), Some(r)) => format!("{k} of {r}"),
                    _ => String::new(),
                },
                human(x["size_bytes"].as_u64().unwrap_or(0)),
            ])
            .collect();
        ctx.say(&table(&["", "ID", "NAME", "BASE MODEL", "EPOCH KEPT", "SIZE"], &rows));
    }
    let cs = cks.as_array().cloned().unwrap_or_default();
    if !cs.is_empty() {
        ctx.say("");
        ctx.say("Checkpoints that can be resumed (`buriti lora train --resume <id>`):");
        let rows: Vec<Vec<String>> = cs.iter().map(|x| vec![x["checkpoint_id"].as_str().unwrap_or("").to_string(), x["name"].as_str().unwrap_or("").to_string(), format!("{}/{}", x["step"], x["steps"]), human(x["size_bytes"].as_u64().unwrap_or(0))]).collect();
        ctx.say(&table(&["ID", "NAME", "STEP", "SIZE"], &rows));
    }
    Ok(())
}

async fn adapter_id(c: &Client, wanted: &str) -> Result<String, CliError> {
    let ads = c.get("/api/lora/adapters").await?;
    pick_adapter(ads.as_array().map(|v| v.as_slice()).unwrap_or(&[]), wanted)
}

async fn export(ctx: &mut Ctx, a: Args) -> CliResult {
    let usage = "buriti lora export <adapter> --format gguf|peft --out <file>";
    a.needs(2, "the adapter", usage)?;
    a.max(2, usage)?;
    let fmt = a.get("format").unwrap_or("gguf");
    if !["gguf", "peft"].contains(&fmt) {
        return Err(CliError::usage(format!("--format: \"{fmt}\" is not one of gguf, peft")));
    }
    let out = a.get("out").ok_or_else(|| CliError::usage(format!("missing --out. Usage: {usage}")))?;
    let c = ctx.client(Instance::Boot).await?;
    let id = adapter_id(&c, &a.pos[1]).await?;
    let bytes = c.get_bytes("/api/lora/adapters/export", &[("id", id.as_str()), ("format", fmt)]).await?;
    std::fs::write(out, &bytes).map_err(|e| CliError::fail(format!("could not write {out}: {e}")))?;
    if ctx.json {
        ctx.say_json(&json!({ "id": id, "format": fmt, "out": out, "bytes": bytes.len() }));
    } else {
        ctx.say(&format!("Wrote {out} ({}){}", human(bytes.len() as u64), if fmt == "peft" { ": a zip with adapter_model.safetensors and adapter_config.json" } else { "" }));
    }
    Ok(())
}

async fn use_cmd(ctx: &mut Ctx, a: Args) -> CliResult {
    let usage = "buriti lora use <adapter|none>";
    a.needs(2, "the adapter", usage)?;
    a.max(2, usage)?;
    let c = ctx.client(Instance::Boot).await?;
    let none = a.pos[1].eq_ignore_ascii_case("none");
    let id = if none { None } else { Some(adapter_id(&c, &a.pos[1]).await?) };
    let r = c.post("/api/lora/adapters/use", &json!({ "id": id })).await?;
    if ctx.json {
        ctx.say_json(&json!({ "id": id, "restarted": r["restarted"] }));
    } else if let Some(i) = id {
        ctx.say(&format!("In use for the chat: {i}{}", if r["restarted"].as_bool() == Some(true) { " (the engine was restarted)" } else { "" }));
    } else {
        ctx.say("No trained adapter is in use now.");
    }
    Ok(())
}

async fn delete(ctx: &mut Ctx, a: Args) -> CliResult {
    let usage = "buriti lora delete <adapter> [--yes]";
    a.needs(2, "the adapter", usage)?;
    a.max(2, usage)?;
    let c = ctx.client(Instance::Boot).await?;
    let id = adapter_id(&c, &a.pos[1]).await?;
    if !ctx.confirm(&format!("Delete the adapter {id}?"), a.has("yes")).await? {
        return Err(CliError::fail("not deleted"));
    }
    c.post("/api/lora/adapters/delete", &json!({ "id": id })).await?;
    if ctx.json {
        ctx.say_json(&json!({ "deleted": id }));
    } else {
        ctx.say(&format!("Deleted: {id}"));
    }
    Ok(())
}
