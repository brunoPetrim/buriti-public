//! Commands about models: list, pull, rm, show, quantize, search.

use serde_json::{json, Value};

use super::{
    args::Args,
    hfsearch,
    common::{human, model_names, pick_model, resolve_model, table, wait_download},
    client::Client,
    ctx::{CliError, CliResult, Ctx},
    registry::Instance,
};

fn source_text(m: &Value) -> String {
    if let Some(repo) = m["source"]["repo"].as_str() {
        format!("huggingface {repo}")
    } else if m["name"].as_str().is_some_and(|n| n.starts_with("mlx/")) {
        "mlx folder".to_string()
    } else {
        "local".to_string()
    }
}

pub async fn list(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(0, "buriti list")?;
    let c = ctx.client(Instance::Boot).await?;
    let mut l = c.get("/api/models").await?;
    let s = c.get("/api/settings").await?;
    let selected = if s["model_path"].as_str().is_some_and(|p| !p.is_empty()) {
        std::path::Path::new(s["model_path"].as_str().unwrap_or("")).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
    } else {
        s["model"].as_str().unwrap_or("").to_string()
    };
    if ctx.json {
        l["selected"] = json!(selected);
        ctx.say_json(&l);
        return Ok(());
    }
    let models = l["models"].as_array().cloned().unwrap_or_default();
    if models.is_empty() {
        ctx.say(&format!("No models installed in {}. Try `buriti search <text>` and `buriti pull <id>`.", l["dir"].as_str().unwrap_or("")));
        return Ok(());
    }
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|m| {
            let name = m["name"].as_str().unwrap_or("");
            vec![if name == selected { "*".into() } else { " ".into() }, name.to_string(), human(m["size"].as_u64().unwrap_or(0)), source_text(m)]
        })
        .collect();
    ctx.say(&table(&["", "NAME", "SIZE", "SOURCE"], &rows));
    Ok(())
}

/// Does it look like a Hugging Face address (`owner/repo`, a URL) and not a catalog id?
pub fn looks_like_hf(s: &str) -> bool {
    s.contains('/') || s.starts_with("http://") || s.starts_with("https://") || s.starts_with("hf.co")
}

/// The file to download from the choices of a repository. `Err` lists them.
pub fn choose_file(choices: &[Value], wanted: Option<&str>) -> Result<String, CliError> {
    if let Some(w) = wanted {
        return Ok(w.to_string());
    }
    let ids: Vec<(String, String)> = choices.iter().filter_map(|c| Some((c["id"].as_str()?.to_string(), c["quant"].as_str().unwrap_or("").to_string()))).collect();
    match ids.len() {
        0 => Err(CliError::fail("this repository has no complete .gguf model")),
        1 => Ok(ids[0].0.clone()),
        _ => {
            if let Some((id, _)) = ids.iter().find(|(_, q)| q.eq_ignore_ascii_case("Q4_K_M")) {
                return Ok(id.clone());
            }
            let list = choices
                .iter()
                .map(|c| format!("  {}  ({}, {})", c["id"].as_str().unwrap_or(""), c["quant"].as_str().unwrap_or("?"), human(c["size"].as_u64().unwrap_or(0))))
                .collect::<Vec<_>>()
                .join("\n");
            Err(CliError::usage(format!("this repository has several files; choose one with --file:\n{list}")))
        }
    }
}

/// Which kind of model a pull is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Gguf,
    Mlx,
    Safetensors,
}

impl Kind {
    pub fn parse(s: &str) -> Result<Kind, CliError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gguf" => Ok(Kind::Gguf),
            "mlx" => Ok(Kind::Mlx),
            "safetensors" | "st" => Ok(Kind::Safetensors),
            other => Err(CliError::usage(format!("--format: \"{other}\" is not one of gguf, mlx, safetensors"))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Gguf => "gguf",
            Kind::Mlx => "mlx",
            Kind::Safetensors => "safetensors",
        }
    }
}

/// What a pull decided: the job to follow and what to call the result.
struct Started {
    job: String,
    name: String,
}

/// Starts the download of a catalog entry of the MLX or Safetensors catalog (`kind`), when `want` is one. `Ok(None)` = not in it.
async fn pull_folder_catalog(c: &Client, kind: Kind, want: &str) -> Result<Option<Result<Started, String>>, CliError> {
    let (list, download) = if kind == Kind::Mlx { ("/api/mlx/catalog", "/api/mlx/download") } else { ("/api/st/catalog", "/api/st/download") };
    let cat = match c.get(list).await {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    let Some(e) = cat["entries"].as_array().and_then(|e| e.iter().find(|e| e["id"].as_str().is_some_and(|id| id.eq_ignore_ascii_case(want)))).cloned() else {
        return Ok(None);
    };
    let id = e["id"].as_str().unwrap_or("").to_string();
    let name = format!("mlx/{id}");
    if e["installed"].as_bool() == Some(true) {
        return Ok(Some(Err(name)));
    }
    let r = c.post(download, &json!({ "id": id })).await?;
    Ok(Some(Ok(Started { job: r["job"].as_str().unwrap_or("").to_string(), name })))
}

/// A Hugging Face repository that is a model folder (MLX or Safetensors): the lookup judges `config.json` and the listing, the
/// download route checks every file against the SHA-256 (or git blob id) published by Hugging Face and judges the finished folder.
async fn pull_folder_repo(c: &Client, ctx: &Ctx, want: &str, kind: Option<Kind>) -> Result<Result<Started, String>, CliError> {
    let look = c.post("/api/mlx/hf/lookup", &json!({ "input": want })).await?;
    let id = look["id"].as_str().unwrap_or("").to_string();
    let quant = look["quant"].as_str().unwrap_or("").to_string();
    let float = quant == "float" && !super::lineedit::planted(3);
    let kind = match kind {
        Some(Kind::Safetensors) if !float => return Err(CliError::usage(format!("{} is quantized ({quant}); it is an MLX model, not a plain Safetensors one (use --format mlx)", look["repo"].as_str().unwrap_or(want)))),
        Some(k) => k,
        None if float => Kind::Safetensors,
        None => Kind::Mlx,
    };
    if look["installed"].as_bool() == Some(true) {
        return Ok(Err(format!("mlx/{id}")));
    }
    if !ctx.json {
        ctx.note(&format!(
            "{}: {} model, {} ({} files, {}, license {}). Every file is checked against the SHA-256 published by Hugging Face.",
            look["repo"].as_str().unwrap_or(want),
            look["arch"].as_str().unwrap_or("?"),
            if float { "float".to_string() } else { quant.clone() },
            look["files"].as_u64().unwrap_or(0),
            human(look["size"].as_u64().unwrap_or(0)),
            look["license"].as_str().unwrap_or("unknown"),
        ));
    }
    let route = if kind == Kind::Safetensors { "/api/st/hf/download" } else { "/api/mlx/hf/download" };
    let r = c.post(route, &json!({ "input": want })).await?;
    Ok(Ok(Started { job: r["job"].as_str().unwrap_or("").to_string(), name: format!("mlx/{}", r["id"].as_str().unwrap_or(&id)) }))
}

pub async fn pull(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti pull <catalog-id | huggingface-address> [--format gguf|mlx|safetensors] [--file <path>] [--mmproj <path>]";
    a.needs(1, "the model", U)?;
    a.max(1, U)?;
    let want = a.pos[0].trim().to_string();
    let kind = a.get("format").map(Kind::parse).transpose()?;
    if kind.is_some_and(|k| k != Kind::Gguf) && (a.has("file") || a.has("mmproj")) {
        return Err(CliError::usage("--file and --mmproj are for a GGUF repository; a model folder is downloaded whole"));
    }
    let c = ctx.client(Instance::Boot).await?;
    let installed = |ctx: &Ctx, name: &str| {
        if ctx.json {
            ctx.say_json(&json!({ "status": "done", "id": name, "name": name, "already_installed": true }));
        } else {
            ctx.say(&format!("Already installed: {name}"));
        }
    };
    let (job, name): (String, String) = if !looks_like_hf(&want) {
        // a catalog id: the GGUF catalog first, then the MLX and Safetensors ones
        let entry = if kind.map_or(true, |k| k == Kind::Gguf) {
            let cat = c.get("/api/catalog").await?;
            cat["entries"].as_array().and_then(|e| e.iter().find(|e| e["id"].as_str().is_some_and(|id| id.eq_ignore_ascii_case(&want)))).cloned()
        } else {
            None
        };
        if let Some(e) = entry {
            let id = e["id"].as_str().unwrap_or("").to_string();
            let file = e["file"].as_str().unwrap_or("").to_string();
            if e["installed"].as_bool() == Some(true) {
                installed(ctx, &file);
                return Ok(());
            }
            c.post("/api/catalog/download", &json!({ "id": id })).await?;
            (id, file)
        } else {
            let mut found = None;
            for k in [Kind::Mlx, Kind::Safetensors] {
                if kind.is_some_and(|w| w != k) {
                    continue;
                }
                if let Some(r) = pull_folder_catalog(&c, k, &want).await? {
                    found = Some(r);
                    break;
                }
            }
            match found {
                Some(Ok(s)) => (s.job, s.name),
                Some(Err(name)) => {
                    installed(ctx, &name);
                    return Ok(());
                }
                None => return Err(CliError::not_found(format!("\"{want}\" is not a catalog id and does not look like a Hugging Face address (owner/repo). Try `buriti search {want}`"))),
            }
        }
    } else {
        let mut gguf_choices: Option<Vec<Value>> = None;
        let mut gguf_err: Option<CliError> = None;
        if kind.map_or(true, |k| k == Kind::Gguf) {
            let look = c.post("/api/hf/lookup", &json!({ "input": want })).await;
            match look {
                Ok(l) => {
                    let ch = l["choices"].as_array().cloned().unwrap_or_default();
                    if !ch.is_empty() || kind == Some(Kind::Gguf) {
                        gguf_choices = Some(ch);
                    }
                }
                Err(e) if kind == Some(Kind::Gguf) || e.code == 3 => return Err(e),
                // an address that is not valid or not found is the same for a model folder; the folder probe below says it if it is not
                Err(e) => gguf_err = Some(e),
            }
        }
        if let Some(choices) = gguf_choices {
            let file = choose_file(&choices, a.get("file"))?;
            let r = c.post("/api/hf/download", &json!({ "input": want, "file": file, "mmproj": a.get("mmproj").unwrap_or("") })).await?;
            (r["id"].as_str().unwrap_or("").to_string(), r["name"].as_str().unwrap_or("").to_string())
        } else {
            // no complete .gguf in the repository: a model folder (MLX or plain Safetensors)
            if a.has("file") || a.has("mmproj") {
                return Err(CliError::usage("this repository has no .gguf files, so --file and --mmproj do not apply (a model folder is downloaded whole)"));
            }
            match pull_folder_repo(&c, ctx, &want, kind).await {
                Ok(Ok(s)) => (s.job, s.name),
                Ok(Err(name)) => {
                    installed(ctx, &name);
                    return Ok(());
                }
                Err(e) => {
                    return Err(match gguf_err {
                        Some(g) => g,
                        None if kind.is_none() => CliError::new(e.code, format!("this repository has no complete .gguf model, and as a model folder: {}", e.msg)),
                        None => e,
                    })
                }
            }
        }
    };
    if !ctx.json {
        ctx.note(&format!("Downloading {name} (SHA-256 checked)..."));
    }
    wait_download(&c, ctx, &job).await?;
    if ctx.json {
        ctx.say_json(&json!({ "status": "done", "id": job, "name": name }));
    } else {
        ctx.say(&format!("Done: {name}"));
    }
    Ok(())
}

pub async fn rm(ctx: &mut Ctx, a: Args) -> CliResult {
    a.needs(1, "the model", "buriti rm <model> [--yes]")?;
    a.max(1, "buriti rm <model> [--yes]")?;
    let c = ctx.client(Instance::Boot).await?;
    let name = resolve_model(&c, &a.pos[0]).await?;
    if !ctx.confirm(&format!("Delete {name} and everything that belongs to it?"), a.has("yes")).await? {
        return Err(CliError::fail("not deleted"));
    }
    let r = if let Some(id) = name.strip_prefix("mlx/") {
        c.post("/api/mlx/remove", &json!({ "id": id })).await?
    } else {
        c.post("/api/models/delete", &json!({ "name": name })).await?
    };
    if ctx.json {
        ctx.say_json(&json!({ "removed": r["removed"], "name": name }));
    } else {
        ctx.say(&format!("Deleted: {name}"));
    }
    Ok(())
}

pub async fn show(ctx: &mut Ctx, a: Args) -> CliResult {
    a.needs(1, "the model", "buriti show <model>")?;
    a.max(1, "buriti show <model>")?;
    let c = ctx.client(Instance::Boot).await?;
    let list = c.get("/api/models").await?;
    let name = pick_model(&model_names(&list), &a.pos[0])?;
    let m = list["models"].as_array().and_then(|l| l.iter().find(|m| m["name"].as_str() == Some(name.as_str()))).cloned().unwrap_or(Value::Null);
    let s = c.get("/api/settings").await?;
    let selected = s["model"].as_str() == Some(name.as_str()) || s["model_path"].as_str().is_some_and(|p| p.ends_with(name.as_str()) && !p.is_empty());
    let cat = c.get("/api/catalog").await.unwrap_or(Value::Null);
    let entry = cat["entries"].as_array().and_then(|e| e.iter().find(|e| e["file"].as_str() == Some(name.as_str()))).cloned().unwrap_or(Value::Null);
    if ctx.json {
        ctx.say_json(&json!({ "name": name, "size": m["size"], "parts": m["parts"], "source": m["source"], "fit": m["fit"], "selected": selected, "catalog": if entry.is_null() { Value::Null } else { entry } }));
        return Ok(());
    }
    let mut rows: Vec<Vec<String>> = vec![
        vec!["name".into(), name.clone()],
        vec!["size".into(), human(m["size"].as_u64().unwrap_or(0))],
        vec!["parts".into(), m["parts"].as_u64().unwrap_or(1).to_string()],
        vec!["source".into(), source_text(&m)],
        vec!["in use".into(), if selected { "yes".into() } else { "no".into() }],
    ];
    if let Some(v) = m["fit"]["verdict"].as_str() {
        rows.push(vec!["memory fit".into(), v.to_string()]);
    }
    if !entry.is_null() {
        for (label, key) in [("catalog id", "id"), ("catalog name", "name"), ("provider", "provider"), ("license", "license")] {
            if let Some(t) = entry[key].as_str() {
                rows.push(vec![label.into(), t.to_string()]);
            }
        }
        let p = match &entry["params"] {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => String::new(),
        };
        if !p.is_empty() {
            rows.push(vec!["parameters".into(), p]);
        }
        if let Some(k) = entry["ctx_k"].as_u64() {
            rows.push(vec!["context".into(), format!("{k}K tokens")]);
        }
        rows.push(vec!["own engine".into(), if entry["native"].as_bool() == Some(true) { "runs in the own engine".into() } else { "llama.cpp".into() }]);
    }
    let w = rows.iter().map(|r| r[0].len()).max().unwrap_or(0);
    ctx.say(&rows.iter().map(|r| format!("{:<w$}  {}", r[0], r[1], w = w)).collect::<Vec<_>>().join("\n"));
    Ok(())
}

pub async fn quantize(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti quantize <model> (--estimate | <TYPE> [--allow-requantize])";
    a.needs(1, "the model", U)?;
    let estimate = a.has("estimate");
    if estimate {
        a.max(1, U)?;
    } else {
        a.needs(2, "the format (for example Q4_K_M)", U)?;
        a.max(2, U)?;
    }
    let c = ctx.client(Instance::Boot).await?;
    let name = resolve_model(&c, &a.pos[0]).await?;
    if estimate {
        let r = c.get_q("/api/quantize/estimates", &[("model", name.as_str())]).await?;
        if ctx.json {
            ctx.say_json(&r);
            return Ok(());
        }
        let rows: Vec<Vec<String>> = r["types"]
            .as_array()
            .map(|t| {
                t.iter()
                    .map(|x| {
                        let note = if x["nothing_to_do"].as_bool() == Some(true) {
                            "already this format".to_string()
                        } else if x["fits"].as_bool() == Some(false) {
                            "not enough free disk space".to_string()
                        } else if x["needs_requantize"].as_bool() == Some(true) {
                            "needs --allow-requantize".to_string()
                        } else {
                            x["warnings"].as_array().and_then(|w| w.first()).and_then(Value::as_str).map(crate::errcode::english).unwrap_or_default()
                        };
                        vec![x["type"].as_str().unwrap_or("").to_string(), human(x["output_bytes"].as_u64().unwrap_or(0)), note]
                    })
                    .collect()
            })
            .unwrap_or_default();
        ctx.say(&format!("{} is {}.", name, human(r["input_bytes"].as_u64().unwrap_or(0))));
        ctx.say(&table(&["TYPE", "OUTPUT", "NOTE"], &rows));
        return Ok(());
    }
    let kind = a.pos[1].clone();
    let r = c.post("/api/quantize/start", &json!({ "model": name, "type": kind, "allow_requantize": a.has("allow-requantize") })).await.map_err(|e| if e.code == 1 { CliError::usage(e.msg) } else { e })?;
    let id = r["id"].as_str().unwrap_or("").to_string();
    let out = r["output"].as_str().unwrap_or("").to_string();
    if !ctx.json {
        ctx.note(&format!("Converting {name} to {kind} -> {out} ..."));
    }
    wait_download(&c, ctx, &id).await?;
    if ctx.json {
        ctx.say_json(&json!({ "status": "done", "id": id, "output": out }));
    } else {
        ctx.say(&format!("Done: {out}"));
    }
    Ok(())
}

/// The catalog entries that match every word of `query`, at most `limit`.
pub fn filter_catalog(entries: &[Value], query: &str, limit: usize) -> Vec<Value> {
    let words: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).collect();
    entries
        .iter()
        .filter(|e| {
            let hay = ["id", "name", "desc", "provider", "file", "family"].iter().filter_map(|k| e[*k].as_str()).collect::<Vec<_>>().join(" ").to_lowercase();
            words.iter().all(|w| hay.contains(w.as_str()))
        })
        .take(limit)
        .map(|e| json!({ "id": e["id"], "name": e["name"], "size": e["size"], "params": e["params"], "installed": e["installed"], "native": e["native"] }))
        .collect()
}

pub async fn search(ctx: &mut Ctx, a: Args) -> CliResult {
    search_with(ctx, a, crate::hf::base()).await
}

/// `search` with the Hugging Face address given (the tests pass a fake server; the command passes `hf::base()`).
pub async fn search_with(ctx: &mut Ctx, a: Args, hf_base: String) -> CliResult {
    const U: &str = "buriti search <text> [--limit <n>] [--format gguf|mlx|safetensors] [--catalog | --hf]";
    a.needs(1, "the text to search", U)?;
    let query = a.rest_from(0);
    let limit = a.num::<usize>("limit")?.unwrap_or(20).max(1);
    let format = a.get("format").map(Kind::parse).transpose()?;
    let (only_catalog, only_hf) = (a.has("catalog"), a.has("hf"));
    if only_catalog && only_hf {
        return Err(CliError::usage(format!("--catalog and --hf exclude each other. Usage: {U}")));
    }
    // the built-in catalogs (GGUF, MLX, Safetensors): they need the instance
    let mut found: Vec<Value> = Vec::new();
    if !only_hf {
        let c = ctx.client(Instance::Boot).await?;
        for (path, kind) in [("/api/catalog", Kind::Gguf), ("/api/mlx/catalog", Kind::Mlx), ("/api/st/catalog", Kind::Safetensors)] {
            if format.is_some_and(|f| f != kind) {
                continue;
            }
            let cat = if kind == Kind::Gguf { c.get(path).await? } else { c.get(path).await.unwrap_or(Value::Null) };
            for mut e in filter_catalog(cat["entries"].as_array().map(Vec::as_slice).unwrap_or(&[]), &query, limit) {
                e["kind"] = json!(kind.name());
                found.push(e);
            }
        }
        found.truncate(limit);
    }
    // Hugging Face: the public listing, no account. A failure is a note when the catalog answered, the error when it is all there is.
    let mut hits: Vec<hfsearch::Hit> = Vec::new();
    let mut hf_error: Option<String> = None;
    if !only_catalog {
        if ctx.embedded.is_none() {
            crate::netcfg::init(&ctx.paths);
        }
        match hfsearch::search(&hf_base, &query, format.map(Kind::name), limit).await {
            Ok(h) => hits = h,
            Err(e) if only_hf => return Err(e),
            Err(e) => hf_error = Some(e.msg),
        }
    }
    if ctx.json {
        ctx.say_json(&json!({ "query": query, "results": found, "huggingface": hits.iter().map(hfsearch::Hit::to_json).collect::<Vec<_>>(), "huggingface_error": hf_error }));
        return Ok(());
    }
    if !found.is_empty() {
        let rows: Vec<Vec<String>> = found
            .iter()
            .map(|e| {
                let mut flags = Vec::new();
                if e["installed"].as_bool() == Some(true) {
                    flags.push("installed");
                }
                if e["native"].as_bool() == Some(true) {
                    flags.push("own engine");
                }
                vec![e["id"].as_str().unwrap_or("").to_string(), e["name"].as_str().unwrap_or("").to_string(), e["kind"].as_str().unwrap_or("").to_string(), human(e["size"].as_u64().unwrap_or(0)), flags.join(", ")]
            })
            .collect();
        ctx.say("Catalog (buriti pull <ID>):");
        ctx.say(&table(&["ID", "NAME", "FORMAT", "SIZE", ""], &rows));
    }
    if !hits.is_empty() {
        let rows: Vec<Vec<String>> = hits
            .iter()
            .map(|h| {
                vec![
                    h.repo.clone(),
                    h.params.map(hfsearch::params_text).unwrap_or_else(|| "?".into()),
                    if h.formats.is_empty() { "-".to_string() } else { h.formats.join(", ") },
                    h.license.clone().unwrap_or_else(|| "?".into()),
                    hfsearch::count_text(h.downloads),
                    if h.gated { "gated: cannot be pulled".to_string() } else { String::new() },
                ]
            })
            .collect();
        if !found.is_empty() {
            ctx.say("");
        }
        ctx.say("Hugging Face (buriti pull <REPO>; PARAMS is the parameter count, the size in bytes is shown when you pull):");
        ctx.say(&table(&["REPO", "PARAMS", "FORMAT", "LICENSE", "DOWNLOADS", ""], &rows));
    }
    if let Some(e) = &hf_error {
        ctx.note(&format!("Hugging Face search did not work: {e}"));
    }
    if found.is_empty() && hits.is_empty() {
        ctx.say(&format!("Nothing matches \"{query}\". For a model that is not listed, `buriti pull owner/repo` takes any Hugging Face address."));
    }
    Ok(())
}
