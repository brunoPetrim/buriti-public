//! `POST /v1/rerank` (D152): sort passages by how well they answer a question. The body and the answer follow the Jina and
//! Cohere APIs (`model`, `query`, `documents`, `top_n`, `return_documents`; `results[{index, relevance_score, document?}]`).
//!
//! Two ways to score a (question, passage) pair, chosen by the file:
//! - **own engine**, for Qwen3-Reranker (a decoder): the prompt of the model card, one forward pass per pair, and the score is
//!   `softmax([logit("no"), logit("yes")])[yes]` at the last position (the card's own recipe);
//! - **package llama-server** `--reranking`, for cross-encoders (BGE reranker v2 m3, architecture `bert`): the same server
//!   shape as the embedding one (`search/llama_embed.rs`: loopback, own port, ended when idle).
//!
//! Unlike `/v1/embeddings` there is no fallback to the chat model: a chat model is not a reranker, so what does not fit is an
//! error. The chat engine and the model it holds are never touched (no model swap, no lease: a reranker is its own process or
//! its own resident model, like the dedicated embedding model).

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

use crate::{
    catalog,
    embeddings::{measure_ram, plan, Mode, PlanInput},
    engine::BAD_REQUEST,
    native::model::Model,
    search::llama_embed,
    server::{active, Shared},
};

// ------------------------------------------------------------------ limits

/// Documents per request. A pair costs a forward pass of a few hundred tokens: 100 pairs are about a minute on a laptop CPU.
pub const MAX_DOCS: usize = 100;
/// Characters of the question and of one document (the token limit of the memory plan still applies).
pub const MAX_QUERY_CHARS: usize = 4_000;
pub const MAX_DOC_CHARS: usize = 32_000;
pub const MAX_INSTRUCTION_CHARS: usize = 1_000;
/// Tokens of one whole pair that the own engine accepts, whatever the memory plan says (the card's runs use 8192).
const MAX_PAIR_TOKENS: usize = 8192;
const RESIDENT_IDLE: Duration = Duration::from_secs(600);

/// The task sentence of the Qwen3-Reranker card, used when the client sends no `instruction`.
pub const DEFAULT_INSTRUCTION: &str = "Given a web search query, retrieve relevant passages that answer the query";

// ------------------------------------------------------------------ the request

#[derive(Debug)]
pub struct RerankRequest {
    pub model: Option<String>,
    pub query: String,
    pub docs: Vec<String>,
    /// how many results to return (already at most `docs.len()`)
    pub top_n: usize,
    pub return_documents: bool,
    /// Buriti extension (the "Instruct" line of Qwen3-Reranker); `None` = the card's default
    pub instruction: Option<String>,
}

const KNOWN: [&str; 6] = ["model", "query", "documents", "top_n", "return_documents", "instruction"];

/// Reads and validates the body. What is not implemented is refused with the name of the field, never ignored.
pub fn parse_request(v: &Value) -> Result<RerankRequest, String> {
    let obj = v.as_object().ok_or("O corpo deve ser um objeto JSON.")?;
    if let Some(k) = obj.keys().find(|k| !KNOWN.contains(&k.as_str())) {
        return Err(match k.as_str() {
            "max_chunks_per_doc" | "max_tokens_per_doc" | "rank_fields" | "truncate" | "normalized" | "return_text" => {
                format!("`{k}` não é suportado: o Buriti reordena os textos inteiros (e recusa os que passam do limite) em vez de cortá-los em pedaços.")
            }
            _ => format!("Campo não suportado em /v1/rerank: `{k}`. Aceitos: model, query, documents, top_n, return_documents e instruction (extensão do Buriti)."),
        });
    }
    let query = match obj.get("query") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(Value::String(_)) => return Err("`query` está vazio.".into()),
        Some(_) => return Err("`query` deve ser um texto.".into()),
        None => return Err("`query` ausente.".into()),
    };
    if query.chars().count() > MAX_QUERY_CHARS {
        return Err(format!("`query` tem mais de {MAX_QUERY_CHARS} caracteres."));
    }
    let arr = match obj.get("documents") {
        Some(Value::Array(a)) if a.is_empty() => return Err("`documents` está vazio: envie ao menos um texto.".into()),
        Some(Value::Array(a)) => a,
        Some(_) => return Err("`documents` deve ser uma lista de textos.".into()),
        None => return Err("`documents` ausente.".into()),
    };
    if arr.len() > MAX_DOCS {
        return Err(format!("`documents` tem {} textos; o máximo por pedido é {MAX_DOCS} (divida em pedidos menores).", arr.len()));
    }
    let mut docs = Vec::with_capacity(arr.len());
    for (i, d) in arr.iter().enumerate() {
        let text = match d {
            Value::String(s) => s.clone(),
            Value::Object(o) => {
                if let Some(k) = o.keys().find(|k| k.as_str() != "text") {
                    return Err(format!("`documents[{i}].{k}` não é suportado: um documento é um texto ou {{\"text\": \"...\"}}."));
                }
                match o.get("text") {
                    Some(Value::String(s)) => s.clone(),
                    _ => return Err(format!("`documents[{i}].text` deve ser um texto.")),
                }
            }
            _ => return Err(format!("`documents[{i}]` deve ser um texto ou {{\"text\": \"...\"}}.")),
        };
        if text.trim().is_empty() {
            return Err(format!("`documents[{i}]` está vazio."));
        }
        if text.chars().count() > MAX_DOC_CHARS {
            return Err(format!("`documents[{i}]` tem mais de {MAX_DOC_CHARS} caracteres; divida o texto em partes menores."));
        }
        docs.push(text);
    }
    let top_n = match obj.get("top_n") {
        None | Some(Value::Null) => docs.len(),
        Some(n) => match n.as_u64().filter(|n| *n > 0) {
            Some(n) => (n as usize).min(docs.len()),
            None => return Err("`top_n` deve ser um inteiro positivo.".into()),
        },
    };
    let return_documents = match obj.get("return_documents") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`return_documents` deve ser verdadeiro ou falso.".into()),
    };
    let instruction = match obj.get("instruction") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(Value::String(s)) if s.chars().count() > MAX_INSTRUCTION_CHARS => return Err(format!("`instruction` tem mais de {MAX_INSTRUCTION_CHARS} caracteres.")),
        Some(Value::String(s)) => Some(s.trim().to_string()),
        Some(_) => return Err("`instruction` (extensão do Buriti) deve ser um texto.".into()),
    };
    let model = obj.get("model").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    if obj.get("model").is_some_and(|m| !m.is_null() && !m.is_string()) {
        return Err("`model` deve ser um texto.".into());
    }
    Ok(RerankRequest { model, query, docs, top_n, return_documents, instruction })
}

/// The `top_n` best as (index, score): highest score first, the lower index first among equals.
pub fn rank(scores: &[f32], top_n: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(top_n);
    v
}

pub fn build_response(id: &str, model: &str, ranked: &[(usize, f32)], docs: &[String], return_documents: bool, tokens: usize, meta: Value) -> Value {
    let results: Vec<Value> = ranked
        .iter()
        .map(|(i, s)| {
            let mut r = json!({ "index": i, "relevance_score": s });
            if return_documents {
                r["document"] = json!({ "text": docs[*i] });
            }
            r
        })
        .collect();
    json!({ "id": id, "model": model, "results": results, "usage": { "prompt_tokens": tokens, "total_tokens": tokens }, "buriti": meta })
}

// ------------------------------------------------------------------ the own engine: Qwen3-Reranker

/// `sigmoid(yes - no)`, which equals `softmax([no, yes])[yes]` (the card's `exp(log_softmax)`), without overflow.
pub fn yes_no_score(no: f32, yes: f32) -> f32 {
    let d = f64::from(yes) - f64::from(no);
    (1.0 / (1.0 + (-d).exp())) as f32
}

const SYSTEM_PROMPT: &str = "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".";

/// The ids of the control pieces of the template; a file that lacks them is not a Qwen3-Reranker.
pub struct Template {
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    no: u32,
    yes: u32,
}

/// The prompt template of the model card, as ids. The fixed parts are tokenized exactly like the card does (pieces between
/// control tokens are encoded on their own); the question and the passage are always plain text and never become control tokens.
pub fn template(model: &Model) -> Result<Template, String> {
    let tok = &model.tok;
    let need = |s: &str| tok.lookup_text(s).ok_or_else(|| format!("{BAD_REQUEST} o arquivo não é um Qwen3-Reranker (falta o token `{s}`)."));
    let (im_start, im_end, think, end_think) = (need("<|im_start|>")?, need("<|im_end|>")?, need("<think>")?, need("</think>")?);
    let (no, yes) = (need("no")?, need("yes")?);
    let mut prefix = vec![im_start];
    prefix.extend(tok.encode_plain(&format!("system\n{SYSTEM_PROMPT}")));
    prefix.push(im_end);
    prefix.extend(tok.encode_plain("\n"));
    prefix.push(im_start);
    prefix.extend(tok.encode_plain("user\n"));
    let mut suffix = vec![im_end];
    suffix.extend(tok.encode_plain("\n"));
    suffix.push(im_start);
    suffix.extend(tok.encode_plain("assistant\n"));
    suffix.push(think);
    suffix.extend(tok.encode_plain("\n\n"));
    suffix.push(end_think);
    suffix.extend(tok.encode_plain("\n\n"));
    Ok(Template { prefix, suffix, no, yes })
}

/// Ids of the pair: prefix + `<Instruct>: ..\n<Query>: ..\n<Document>: ..` + suffix.
pub fn pair_ids(model: &Model, t: &Template, instruction: &str, query: &str, doc: &str) -> Vec<u32> {
    let tok = &model.tok;
    let mut ids = t.prefix.clone();
    ids.extend(tok.encode_plain(&format!("<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}")));
    ids.extend_from_slice(&t.suffix);
    ids
}

pub struct RerankJob {
    pub query: String,
    pub docs: Vec<String>,
    pub instruction: Option<String>,
    /// from the memory plan
    pub max_tokens: usize,
    pub kv_budget_bytes: u64,
}

#[derive(Debug)]
pub struct RerankOutput {
    pub scores: Vec<f32>,
    pub prompt_tokens: usize,
}

const CHUNK: usize = 32;

/// Scores every document (synchronous; run it inside the engine's thread pool). Each pair has its own session, so the score of a
/// document never depends on the others in the request. Everything is checked before the first forward pass.
pub fn rerank_job(model: &Model, job: &RerankJob) -> Result<RerankOutput, String> {
    if model.gguf_meta().get("general.architecture").and_then(|v| v.as_str()) != Some("qwen3") {
        return Err(format!("{BAD_REQUEST} o motor próprio só roda o Qwen3-Reranker; use o motor llama.cpp para este arquivo."));
    }
    let t = template(model)?;
    if t.yes as usize >= model.cfg.n_vocab || t.no as usize >= model.cfg.n_vocab {
        return Err(format!("{BAD_REQUEST} os ids de `yes` e `no` estão fora do vocabulário do modelo."));
    }
    let instruction = job.instruction.as_deref().unwrap_or(DEFAULT_INSTRUCTION);
    let kv_per_token = (model.cfg.n_layer * model.cfg.n_kv * model.cfg.head_dim * 2 * 2) as u64;
    let cap = job.max_tokens.min(MAX_PAIR_TOKENS).min(model.cfg.n_ctx_train).min((job.kv_budget_bytes / kv_per_token.max(1)) as usize).max(64);
    let mut all = Vec::with_capacity(job.docs.len());
    for (i, d) in job.docs.iter().enumerate() {
        let ids = pair_ids(model, &t, instruction, &job.query, d);
        if ids.len() > cap {
            return Err(format!(
                "{BAD_REQUEST} `documents[{i}]` com a pergunta tem {} tokens; o limite nesta máquina e com este modelo é {cap}. Divida o texto em partes menores.",
                ids.len()
            ));
        }
        all.push(ids);
    }
    let mut scores = Vec::with_capacity(all.len());
    let mut prompt_tokens = 0;
    let mut sess = None;
    for ids in &all {
        prompt_tokens += ids.len();
        let want = ids.len().next_power_of_two().max(256).min(cap).max(ids.len());
        if sess.as_ref().map(|(c, _)| *c) != Some(want) {
            sess = Some((want, model.new_session(want)));
        }
        let s = &mut sess.as_mut().unwrap().1;
        let mut pos = 0;
        let chunks: Vec<&[u32]> = ids.chunks(CHUNK).collect();
        for (n, c) in chunks.iter().enumerate() {
            model.forward_batch(s, c, pos, n + 1 == chunks.len());
            pos += c.len();
        }
        let (no, yes) = (s.logits[t.no as usize], s.logits[t.yes as usize]);
        if !no.is_finite() || !yes.is_finite() {
            return Err("o modelo produziu valores não finitos (estouro numérico).".into());
        }
        scores.push(yes_no_score(no, yes));
    }
    Ok(RerankOutput { scores, prompt_tokens })
}

struct Loaded {
    model: Model,
    pool: rayon::ThreadPool,
}

struct Resident {
    path: PathBuf,
    m: Arc<Loaded>,
    last_used: Instant,
}

static RESIDENT: Mutex<Option<Resident>> = Mutex::new(None);
/// One rerank request at a time (the CPU is all used by one), for both engines.
static GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2)
}

fn load(path: &Path, repack: bool) -> Result<Loaded, String> {
    let model = if repack { Model::load(path)? } else { Model::load_with(path, false)? };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads()).build().map_err(|e| format!("thread pool: {e}"))?;
    Ok(Loaded { model, pool })
}

/// Scores with the own engine. `keep`: the model stays resident (dropped after `RESIDENT_IDLE` without use); otherwise it is
/// loaded for this call and dropped after it.
pub async fn run_own(path: PathBuf, keep: bool, job: RerankJob) -> Result<RerankOutput, String> {
    let cached = {
        let mut r = RESIDENT.lock().unwrap_or_else(|e| e.into_inner());
        match r.as_mut() {
            Some(x) if x.path == path => {
                x.last_used = Instant::now();
                Some(x.m.clone())
            }
            _ => None,
        }
    };
    let loaded_now = cached.is_none();
    let m = match cached {
        Some(m) => m,
        None => {
            let p = path.clone();
            Arc::new(tokio::task::spawn_blocking(move || load(&p, keep)).await.map_err(|e| format!("rerank: {e}"))??)
        }
    };
    if keep && loaded_now {
        *RESIDENT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Resident { path: path.clone(), m: m.clone(), last_used: Instant::now() });
        tokio::spawn(reap_when_idle(path.clone()));
    }
    let m2 = m.clone();
    tokio::task::spawn_blocking(move || m2.pool.install(|| rerank_job(&m2.model, &job))).await.map_err(|e| format!("rerank: {e}"))?
}

async fn reap_when_idle(path: PathBuf) {
    loop {
        tokio::time::sleep(RESIDENT_IDLE).await;
        let mut r = RESIDENT.lock().unwrap_or_else(|e| e.into_inner());
        match r.as_ref() {
            Some(x) if x.path == path => {
                if x.last_used.elapsed() >= RESIDENT_IDLE {
                    *r = None;
                    eprintln!("[rerank] model dropped (idle)");
                    return;
                }
            }
            _ => return,
        }
    }
}

/// Drops the resident model now.
#[allow(dead_code)]
pub fn drop_resident() {
    *RESIDENT.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

// ------------------------------------------------------------------ which file, which engine

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Own,
    Llama,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Own => "own",
            Backend::Llama => "llama",
        }
    }
}

/// Is this GGUF a reranker, and which engine runs it? Read from the metadata only. A catalog file counts; so does any file that
/// says it ranks (`<arch>.pooling_type` = 4, a `classifier.output_labels` key or a `tokenizer.chat_template.rerank`).
pub fn classify(path: &Path) -> Result<Backend, String> {
    let g = crate::native::gguf::Gguf::open(path)?;
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("?").to_string();
    let file = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let by_meta = g.meta.get(&format!("{arch}.pooling_type")).and_then(|v| v.as_u64()) == Some(4)
        || g.meta.keys().any(|k| k.ends_with("classifier.output_labels") || k == "tokenizer.chat_template.rerank");
    let in_catalog = catalog::CATALOG.iter().any(|e| e.rerank && e.file == file);
    if !by_meta && !in_catalog {
        return Err("not_reranker".into());
    }
    match arch.as_str() {
        "qwen3" => Ok(Backend::Own),
        "bert" | "xlm-roberta" | "roberta" | "modern-bert" | "jina-bert-v2" | "nomic-bert" | "neo-bert" => Ok(Backend::Llama),
        other => Err(format!("unsupported:{other}")),
    }
}

/// The model of a request, resolved by the strict name rules of D146: the name of an installed `.gguf` of the models folder or a
/// catalog id of a reranker; no `model` (or an empty one) means the first installed catalog reranker, the own engine's first.
/// `Err((status, code, message))`.
pub fn resolve_model(models: &Path, requested: Option<&str>) -> Result<(String, PathBuf), (StatusCode, &'static str, String)> {
    let not_installed = |n: &str| (StatusCode::NOT_FOUND, "model_not_installed", format!("O modelo `{n}` não está instalado. Baixe-o na aba Modelos do Buriti."));
    match requested {
        None => {
            let mut c: Vec<&catalog::CatalogEntry> = catalog::CATALOG.iter().filter(|e| e.rerank && catalog::is_installed(models, e)).collect();
            c.sort_by_key(|e| !e.native);
            match c.first() {
                Some(e) => Ok((e.file.to_string(), models.join(e.file))),
                None => Err((StatusCode::NOT_FOUND, "model_not_installed", "Nenhum modelo de reranking está instalado. Baixe o Qwen 3 Reranker 0.6B na aba Modelos do Buriti, ou nomeie um arquivo em `model`.".into())),
            }
        }
        Some(name) => {
            let file = if crate::config::valid_model_name(name) && !crate::hfmodel::folder::is_mlx_name(name) {
                name.to_string()
            } else if let Some(e) = catalog::find(name) {
                if !e.rerank {
                    return Err((StatusCode::BAD_REQUEST, "model_not_reranker", format!("`{name}` não é um modelo de reranking. Use-o em /v1/chat/completions ou /v1/embeddings.")));
                }
                e.file.to_string()
            } else {
                return Err((StatusCode::NOT_FOUND, "model_unknown", format!("O modelo `{name}` não existe. Use o nome de um arquivo .gguf de reranking da pasta de modelos ou o id de um reranker do catálogo (qwen3-reranker-0.6b, bge-reranker-v2-m3).")));
            };
            // the exact name as listed: a case-insensitive file system would also open "A.GGUF" for "a.gguf"
            let listed = std::fs::read_dir(models).is_ok_and(|rd| rd.filter_map(|e| e.ok()).any(|e| e.file_name().to_str() == Some(file.as_str())));
            let p = models.join(&file);
            if !listed || !p.is_file() || !crate::config::is_gguf(&p) {
                return Err(not_installed(name));
            }
            Ok((file, p))
        }
    }
}

// ------------------------------------------------------------------ the route

fn api_err(status: StatusCode, kind: &str, code: &str, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": { "message": msg.into(), "type": kind, "param": null, "code": code } }))).into_response()
}

fn failure(e: String) -> Response {
    match e.strip_prefix(BAD_REQUEST) {
        Some(m) => api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_request", m.trim().to_string()),
        None => api_err(StatusCode::BAD_GATEWAY, "engine_error", "engine_error", crate::errcode::english(&e)),
    }
}

/// What the scoring needs from the app, so a test can call it without a server.
pub struct Scorer {
    pub models: PathBuf,
    pub llama_bin: PathBuf,
    pub llama_log: PathBuf,
}

/// Scores `docs` against `query` with the reranker file at `path`. Returns the scores in the order of `docs` and the tokens read.
/// `keep`: leave the reranker loaded for the next call. Takes the one-request-at-a-time gate.
pub async fn score(sc: &Scorer, backend: Backend, path: &Path, query: &str, docs: &[String], instruction: Option<&str>, keep: bool, plan_limits: (usize, u64)) -> Result<(Vec<f32>, usize), String> {
    let _gate = GATE.lock().await;
    match backend {
        Backend::Own => {
            let job = RerankJob { query: query.to_string(), docs: docs.to_vec(), instruction: instruction.map(str::to_string), max_tokens: plan_limits.0, kv_budget_bytes: plan_limits.1 };
            let o = run_own(path.to_path_buf(), keep, job).await?;
            Ok((o.scores, o.prompt_tokens))
        }
        Backend::Llama => {
            if instruction.is_some() {
                return Err(format!("{BAD_REQUEST} `instruction` só vale para o Qwen3-Reranker no motor próprio."));
            }
            if !sc.llama_bin.is_file() {
                return Err("o motor llama.cpp não está instalado: instale-o na interface do Buriti (este reranker precisa dele).".into());
            }
            let (raw, tokens) = llama_embed::run_rerank(&sc.llama_bin, path, &sc.llama_log, query, docs, keep).await?;
            // the cross-encoder answers a raw logit; Jina and Cohere clients expect 0..1
            Ok((raw.into_iter().map(|x| (1.0 / (1.0 + (-f64::from(x)).exp())) as f32).collect(), tokens))
        }
    }
}

/// `POST /v1/rerank`: the `/v1` middleware (Host and key) has already run.
pub async fn handler(State(st): State<Shared>, raw: Bytes) -> Response {
    let body = match serde_json::from_slice::<Value>(&raw) {
        Ok(v) if v.is_object() => v,
        Ok(_) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_request", "O corpo deve ser um objeto JSON."),
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_request", format!("JSON inválido: {e}")),
    };
    let req = match parse_request(&body) {
        Ok(r) => r,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_request", e),
    };
    let (name, path) = match resolve_model(&st.paths.models, req.model.as_deref()) {
        Ok(x) => x,
        Err((status, code, msg)) => return (status, Json(json!({ "error": { "message": msg, "type": if status == StatusCode::NOT_FOUND { "model_not_found" } else { "invalid_request_error" }, "param": "model", "code": code } }))).into_response(),
    };
    let backend = match classify(&path) {
        Ok(b) => b,
        Err(e) if e == "not_reranker" => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "model_not_reranker", format!("`{name}` não é um modelo de reranking (o arquivo não declara pooling de ranking). Use-o em /v1/chat/completions ou /v1/embeddings.")),
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "model_unsupported", format!("O Buriti não roda este reranker ({e}).")),
    };
    // the same memory plan as a dedicated embedding model; "does not fit" is an error (no chat model fallback here)
    let chat_id_file = st.settings.read().await.model_file(&st.paths).ok();
    let status = active(&st).await.status().await;
    let chat_on_gpu = status.message.as_deref().is_some_and(|m| m.starts_with("Calculando na GPU"));
    let (ram_total_mb, ram_available_mb) = measure_ram();
    let chat_bytes = chat_id_file.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);
    let vram_mb = crate::fim::read_vram_mb(crate::fim::gpu_name_from_status(status.message.as_deref()).as_deref()).await;
    let p = plan(&PlanInput { ram_total_mb, ram_available_mb, vram_mb, chat_on_gpu, chat_bytes, embed_bytes: std::fs::metadata(&path).ok().map(|m| m.len()) });
    if p.mode == Mode::Shared {
        return api_err(StatusCode::CONFLICT, "insufficient_memory", "insufficient_memory", format!("O modelo de reranking `{name}` não cabe na memória agora. {} {}", p.reason, p.recommendation));
    }
    let sc = Scorer { models: st.paths.models.clone(), llama_bin: st.paths.engine_binary(), llama_log: st.paths.home.join("rerank-engine.log") };
    let t0 = Instant::now();
    let (scores, tokens) = match score(&sc, backend, &path, &req.query, &req.docs, req.instruction.as_deref(), p.mode == Mode::Dedicated, p.limits()).await {
        Ok(x) => x,
        Err(e) => return failure(e),
    };
    eprintln!("[rerank] {} document(s), {tokens} tokens, engine {} in {:.1}s", req.docs.len(), backend.name(), t0.elapsed().as_secs_f32());
    let ranked = rank(&scores, req.top_n);
    let meta = json!({ "engine": backend.name(), "mode": p.mode.name(), "plan": p.to_json() });
    Json(build_response(&crate::openai::rand_id("rerank"), &name, &ranked, &req.docs, req.return_documents, tokens, meta)).into_response()
}
