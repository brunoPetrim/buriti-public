//! Search in the user's own documents (D104). The user points to a file or folder (nothing is copied); Buriti builds an
//! encrypted local index and, for each question, puts only the related passages in the prompt, naming the file.
//!
//! `walk` = what may be read and the text of each file; `text` = passages, budget, advice and the prompt block;
//! `store` = building, updating, encrypting and ranking; this file = the routes, the background job and the embedding
//! model. Meaning is searched with the embedding model of the catalog (D87) running in the own engine on the CPU,
//! whatever engine answers the chat; without it (or without memory for it) the search is by words, and the screen says so.

pub mod store;
pub mod text;
pub mod walk;

use std::{
    path::PathBuf,
    sync::{atomic::Ordering::SeqCst, Arc, Mutex},
    time::Instant,
};

use axum::{
    extract::{Path, State},
    http::StatusCode,
    routing::{delete, get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    attach,
    embeddings::{self, EmbedJob, Mode},
    errcode::coded,
    native::model::Model,
    server::{active, Shared},
};
use store::{Index, Progress, Store, VecModel};
use walk::Kind;

/// Longest question that is embedded (characters).
const MAX_QUESTION_CHARS: usize = 4_000;

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/search", get(state))
        .route("/search/inspect", post(inspect))
        .route("/search/read", post(read_file))
        .route("/search/index", post(create))
        .route("/search/cancel", post(cancel))
        .route("/search/{id}", delete(remove))
        .route("/search/{id}/update", post(update))
        .route("/search/{id}/query", post(query))
}

type ApiErr = (StatusCode, String);
fn err400(e: String) -> ApiErr {
    (StatusCode::BAD_REQUEST, e)
}
fn internal(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, ApiErr> {
    tokio::task::spawn_blocking(f).await.map_err(internal)?.map_err(err400)
}

// ------------------------------------------------------------------ places

fn store_of(st: &Shared) -> Store {
    Store::new(st.paths.home.join("search"), st.history.cipher())
}

/// Never indexed: Buriti's data and the files with keys.
fn excluded(st: &Shared) -> Vec<PathBuf> {
    [st.paths.home.clone(), st.paths.key_file(), st.paths.api_key_file()].into_iter().filter_map(|p| p.canonicalize().ok()).collect()
}

fn machine() -> text::Machine {
    let (ram_total_mb, _) = embeddings::measure_ram();
    text::Machine { ram_total_mb, threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2) }
}

// ------------------------------------------------------------------ embedding model

#[derive(Clone)]
struct EmbedFile {
    name: String,
    path: PathBuf,
    size: u64,
}

fn embed_file(st: &Shared, name: Option<&str>) -> Option<EmbedFile> {
    let name = match name {
        Some(n) => n.to_string(),
        None => embeddings::default_embed_model(&st.paths.models)?,
    };
    if !crate::config::valid_model_name(&name) {
        return None;
    }
    let path = st.paths.models.join(&name);
    if !crate::config::is_gguf(&path) || embeddings::check_embedder_file(&path).is_err() {
        return None;
    }
    let size = std::fs::metadata(&path).ok()?.len();
    Some(EmbedFile { name, path, size })
}

/// The memory plan of D77 for this file next to the chat model; `Shared` = it does not fit now.
async fn memory_plan(st: &Shared, size: u64) -> embeddings::Plan {
    let chat_bytes = {
        let s = st.settings.read().await;
        s.model_file(&st.paths).ok().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0)
    };
    let status = active(st).await.status().await;
    let chat_on_gpu = status.message.as_deref().is_some_and(|m| m.starts_with("Calculando na GPU"));
    let (ram_total_mb, ram_available_mb) = embeddings::measure_ram();
    embeddings::plan(&embeddings::PlanInput { ram_total_mb, ram_available_mb, vram_mb: None, chat_on_gpu, chat_bytes, embed_bytes: Some(size) })
}

fn embed_failed(e: String) -> String {
    let e = e.strip_prefix(crate::engine::BAD_REQUEST).unwrap_or(&e).trim().to_string();
    coded("err_search_embed", &[&e], format!("The embedding model failed: {e}"))
}

fn job_of(inputs: Vec<String>, plan: &embeddings::Plan) -> EmbedJob {
    let (max_tokens, kv) = plan.limits();
    // passages are about 300 tokens; a text of digits or of a rare script may need a few times that
    EmbedJob { inputs, normalize: true, dimensions: None, max_tokens: max_tokens.max(2_048), kv_budget_bytes: kv.max(96 << 20) }
}

/// The embedding model used while indexing: loaded at the first passage that needs it (an update without changes loads
/// nothing) and freed when the job ends.
struct ModelVec {
    file: EmbedFile,
    plan: embeddings::Plan,
    loaded: Option<(Model, rayon::ThreadPool)>,
}

impl VecModel for ModelVec {
    fn name(&self) -> &str {
        &self.file.name
    }
    fn size(&self) -> u64 {
        self.file.size
    }
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        if self.loaded.is_none() {
            embeddings::drop_resident(); // never two copies of the model
            let model = Model::load_with(&self.file.path, self.plan.mode == Mode::Dedicated).map_err(embed_failed)?;
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| embed_failed(e.to_string()))?;
            self.loaded = Some((model, pool));
        }
        let (model, pool) = self.loaded.as_ref().expect("just loaded");
        let job = job_of(texts, &self.plan);
        pool.install(|| embeddings::embed_job(model, &job)).map(|o| o.vectors).map_err(embed_failed)
    }
}

/// Models like Qwen3-Embedding expect the question (not the passages) to carry an instruction.
pub fn question_input(model: &str, question: &str) -> String {
    if model.to_ascii_lowercase().contains("qwen3-embedding") {
        format!("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{question}")
    } else {
        question.to_string()
    }
}

// ------------------------------------------------------------------ background job

#[derive(Clone)]
struct Job {
    id: String,
    path: String,
    progress: Arc<Progress>,
    started: Instant,
    /// "running", "done", "error" or "cancelled"
    state: &'static str,
    error: Option<String>,
}

static JOB: Mutex<Option<Job>> = Mutex::new(None);
/// Held while saving or deleting, so a deleted index is not written back by a job that was finishing.
static DISK: Mutex<()> = Mutex::new(());

fn job_lock() -> std::sync::MutexGuard<'static, Option<Job>> {
    JOB.lock().unwrap_or_else(|e| e.into_inner())
}

fn job_json() -> Value {
    match job_lock().as_ref() {
        None => Value::Null,
        Some(j) => json!({
            "id": j.id, "path": j.path, "state": j.state, "error": j.error,
            "phase": (["reading", "vectors", "saving"][j.progress.phase.load(SeqCst).min(2)]),
            "done": j.progress.done.load(SeqCst), "total": j.progress.total.load(SeqCst),
            "seconds": j.started.elapsed().as_secs(),
        }),
    }
}

/// Starts building `id` in the background; only one at a time.
async fn start(st: Shared, id: String, path: String, words_only: bool, verify: bool) -> Result<Json<Value>, ApiErr> {
    let progress = Arc::new(Progress::default());
    {
        let mut j = job_lock();
        if j.as_ref().is_some_and(|j| j.state == "running") {
            return Err((StatusCode::CONFLICT, coded("err_search_busy", &[], "Another index is being built. Wait for it or cancel it.")));
        }
        *j = Some(Job { id: id.clone(), path: path.clone(), progress: progress.clone(), started: Instant::now(), state: "running", error: None });
    }
    // the model, if it is there and fits; otherwise the index is by words (vectors already made are kept)
    let model = match embed_file(&st, None).filter(|_| !words_only) {
        Some(file) => {
            let plan = memory_plan(&st, file.size).await;
            (plan.mode != Mode::Shared).then(|| ModelVec { file, plan, loaded: None })
        }
        None => None,
    };
    let st2 = st.clone();
    let id2 = id.clone();
    tokio::spawn(async move {
        let progress2 = progress.clone();
        let result = tokio::task::spawn_blocking(move || run_job(&st2, id2, path, words_only, verify, model, &progress2))
            .await
            .unwrap_or_else(|e| Err(coded("err_search_failed", &[&e.to_string()], format!("Could not index the documents: {e}"))));
        let mut j = job_lock();
        if let Some(j) = j.as_mut().filter(|j| Arc::ptr_eq(&j.progress, &progress)) {
            match result {
                Ok(()) if progress.cancel.load(SeqCst) => j.state = "cancelled",
                Ok(()) => j.state = "done",
                Err(_) if progress.cancel.load(SeqCst) => j.state = "cancelled",
                Err(e) => {
                    j.state = "error";
                    j.error = Some(e);
                }
            }
        }
    });
    Ok(Json(json!({ "id": id })))
}

fn run_job(st: &Shared, id: String, path: String, words_only: bool, verify: bool, mut model: Option<ModelVec>, progress: &Progress) -> Result<(), String> {
    let store = store_of(st);
    let walk = walk::walk(&path, &excluded(st), walk::Limits::default())?;
    // a damaged or foreign old index is simply rebuilt
    let old = store.load(&id).ok();
    let existed = store.path(&id).is_ok_and(|p| p.is_file());
    let input = store::BuildInput { id: id.clone(), path, walk, old: old.as_ref(), words_only, verify };
    let t0 = Instant::now();
    let index = store::build(input, model.as_mut().map(|m| m as &mut dyn VecModel), &walk::doc_via_child, progress)?;
    let _disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    // a cancelled build is kept (what was done is useful); one being deleted is not
    if progress.discard.load(SeqCst) || (existed && !store.path(&id)?.is_file()) {
        return Err(coded("err_cancelled", &[], "cancelled"));
    }
    store.save(&index)?;
    // no names or paths in the log
    eprintln!("[search] indexed {} file(s), {} passage(s) in {:.1}s", index.meta.files, index.meta.passages, t0.elapsed().as_secs_f32());
    Ok(())
}

// ------------------------------------------------------------------ routes

async fn embedder_json(st: &Shared) -> Value {
    let entry = crate::catalog::CATALOG.iter().find(|e| e.embedding);
    let mut out = json!({
        "installed": false, "fits": false, "mode": null,
        "catalog_id": entry.map(|e| e.id), "download_bytes": entry.map_or(0, |e| e.size),
    });
    if let Some(file) = embed_file(st, None) {
        let plan = memory_plan(st, file.size).await;
        out["installed"] = json!(true);
        out["fits"] = json!(plan.mode != Mode::Shared);
        out["mode"] = json!(plan.mode.name());
        out["file"] = json!(file.name);
    }
    out
}

fn machine_json(m: text::Machine) -> Value {
    json!({ "ram_mb": m.ram_total_mb, "threads": m.threads, "passages": m.passages() })
}

async fn state(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let s = st.clone();
    let (list, damaged) = blocking(move || Ok(store_of(&s).list())).await?;
    let ctx = st.settings.read().await.ctx_size;
    Ok(Json(json!({
        "indexes": list, "damaged": damaged, "job": job_json(),
        "embedder": embedder_json(&st).await, "machine": machine_json(machine()), "ctx_size": ctx,
    })))
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
    #[serde(default)]
    words_only: bool,
}

/// One file read whole, for "attach" from the app's own file browser. Same limits as an attachment.
fn read_whole(path: &str, exclude: &[PathBuf]) -> Result<(walk::Found, String), String> {
    let w = walk::walk(path, exclude, walk::Limits::default())?;
    let f = w.files.first().filter(|_| !w.is_dir).ok_or_else(|| coded("err_search_path", &[], "Choose the full path of an existing file or folder."))?;
    if f.size > attach::MAX_FILE_BYTES as u64 {
        return Err(attach::too_big());
    }
    let bytes = walk::read_inside(&w.root, f)?;
    let t = walk::extract_with(&bytes, f.kind, &walk::doc_via_child)?;
    Ok((f.clone(), t))
}

fn kind_name(k: Kind, name: &str) -> &'static str {
    match k {
        Kind::Pdf => "pdf",
        Kind::Docx => "docx",
        Kind::Text => {
            let n = name.to_ascii_lowercase();
            if ["txt", "md", "markdown", "rst", "tex", "csv", "tsv", "log", "srt", "vtt"].iter().any(|e| n.ends_with(&format!(".{e}"))) {
                "text"
            } else {
                "code"
            }
        }
    }
}

async fn read_file(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let exclude = excluded(&st);
    blocking(move || {
        let (f, t) = read_whole(&b.path, &exclude)?;
        if t.trim().is_empty() {
            return Err(coded("err_search_notext", &[], "No text in this file (scanned pages and images are not read)."));
        }
        Ok(Json(json!({ "name": f.rel, "size": f.size, "kind": kind_name(f.kind, &f.rel), "text": t })))
    })
    .await
}

/// What is there, without indexing: numbers and the advice "attach or search".
fn look(path: &str, exclude: &[PathBuf], ctx: u32, m: text::Machine) -> Result<Value, String> {
    let w = walk::walk(path, exclude, walk::Limits::default())?;
    let bytes = w.bytes();
    let tokens = if !w.is_dir && bytes <= attach::MAX_FILE_BYTES as u64 {
        Some(text::tokens(read_whole(path, exclude)?.1.trim()))
    } else if w.is_dir && w.files.iter().all(|f| f.kind == Kind::Text) {
        Some((bytes as usize * 2).div_ceil(7))
    } else {
        None
    };
    let candidate = text::Candidate { is_dir: w.is_dir, files: w.files.len(), tokens, bytes };
    Ok(json!({
        "path": path.trim().trim_matches('"'), "is_dir": w.is_dir, "files": w.files.len(), "bytes": bytes, "tokens": tokens,
        "unsupported": w.unsupported, "too_big": w.too_big.len(), "links": w.links, "too_deep": w.too_deep,
        "advice": text::advise(candidate, ctx, m), "ctx_size": ctx, "machine": machine_json(m),
    }))
}

async fn inspect(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let exclude = excluded(&st);
    let ctx = st.settings.read().await.ctx_size;
    let store = store_of(&st);
    let mut out = blocking(move || {
        let mut v = look(&b.path, &exclude, ctx, machine())?;
        v["existing"] = json!(store.list().0.into_iter().find(|i| store::same_path(&i.path, &b.path)).map(|i| i.id));
        Ok(v)
    })
    .await?;
    out["embedder"] = embedder_json(&st).await;
    Ok(Json(out))
}

async fn create(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let path = b.path.trim().trim_matches('"').to_string();
    let exclude = excluded(&st);
    let store = store_of(&st);
    let p2 = path.clone();
    // errors about the choice itself come back now, not from the background job
    let id = blocking(move || {
        let w = walk::walk(&p2, &exclude, walk::Limits::default())?;
        if w.files.is_empty() {
            return Err(coded("err_search_empty", &[], "No readable text was found there."));
        }
        let (list, bad) = store.list();
        if let Some(i) = list.iter().find(|i| store::same_path(&i.path, &p2)) {
            return Ok(i.id.clone());
        }
        if list.len() + bad.len() >= store::MAX_INDEXES {
            let n = store::MAX_INDEXES.to_string();
            return Err(coded("err_search_full", &[&n], format!("Too many indexes (limit of {n}). Delete one first.")));
        }
        Ok(crate::history::HistoryStore::new_id())
    })
    .await?;
    start(st, id, path, b.words_only, false).await
}

#[derive(Deserialize, Default)]
struct UpdateBody {
    /// compare the content of every file (the button); `false` = only size and date (automatic, before a question)
    #[serde(default)]
    verify: bool,
}

async fn update(State(st): State<Shared>, Path(id): Path<String>, Json(b): Json<UpdateBody>) -> Result<Json<Value>, ApiErr> {
    let store = store_of(&st);
    let id2 = id.clone();
    let meta = blocking(move || store.meta(&id2)).await?;
    // a folder that is gone (unplugged drive) must not erase the index
    walk::walk(&meta.path, &excluded(&st), walk::Limits::default()).map_err(err400)?;
    start(st, id, meta.path, meta.words_only, b.verify).await
}

async fn cancel() -> Json<Value> {
    if let Some(j) = job_lock().as_ref() {
        j.progress.cancel.store(true, SeqCst);
    }
    Json(json!({ "ok": true }))
}

async fn remove(State(st): State<Shared>, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    let store = store_of(&st);
    blocking(move || {
        let _disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
        let mut was_building = false;
        if let Some(j) = job_lock().as_ref().filter(|j| j.id == id && j.state == "running") {
            j.progress.discard.store(true, SeqCst);
            j.progress.cancel.store(true, SeqCst);
            was_building = true;
        }
        match store.delete(&id) {
            Err(e) if !was_building => Err(e),
            _ => Ok(Json(json!({ "ok": true }))),
        }
    })
    .await
}

#[derive(Deserialize)]
struct QueryBody {
    question: String,
    /// tokens the question and its attachments already take
    #[serde(default)]
    used_tokens: usize,
    /// passages per question; 0 = automatic
    #[serde(default)]
    passages: usize,
}

/// The passages for a question, as the block to put before it. `vector` is `None` for a search by words.
fn answer(index: &Index, question: &str, vector: Option<&[f32]>, ctx: u32, used: usize, m: text::Machine, requested: usize) -> Result<Value, String> {
    let how = if vector.is_some() { store::How::Both } else { store::How::Words };
    let ranked = store::rank(index, question, vector, how);
    let budget = text::budget(ctx, used.max(text::tokens(question)), m, requested);
    let chosen = text::select(ranked.iter().map(|&i| (index.passages[i].text.as_str(), i)), budget);
    if chosen.is_empty() && !ranked.is_empty() {
        return Err(coded("err_search_context", &[], "The context is too small to add passages to this question. Raise the context in Settings or shorten the question."));
    }
    let hits: Vec<text::Hit> = chosen.iter().map(|&i| store::hit(index, i)).collect();
    let context = text::context(&hits);
    // fewer than wanted although there was more to send: the context was the limit
    let short = chosen.len() < budget.max_passages.min(ranked.len());
    Ok(json!({
        "tokens": text::tokens(&context),
        "context": context,
        "sources": hits.iter().map(|h| json!({ "file": h.file, "part": h.part, "of": h.of })).collect::<Vec<_>>(),
        "how": if vector.is_some() { "meaning" } else { "words" },
        "limit": budget.max_passages,
        "short_context": short,
    }))
}

async fn query(State(st): State<Shared>, Path(id): Path<String>, Json(b): Json<QueryBody>) -> Result<Json<Value>, ApiErr> {
    let question: String = b.question.trim().chars().take(MAX_QUESTION_CHARS).collect();
    if question.is_empty() {
        return Err(err400(coded("err_empty_messages", &[], "empty messages or a message with an invalid role")));
    }
    let store = store_of(&st);
    let exclude = excluded(&st);
    let (index, changes) = blocking(move || {
        let index = store.load(&id)?;
        let changes = walk::walk(&index.meta.path, &exclude, walk::Limits::default()).map(|w| store::stale(&index, &w));
        Ok((index, changes))
    })
    .await?;

    let mut note = None;
    let mut vector = None;
    match &index.meta.model {
        None => note = Some(if index.meta.words_only { "words_chosen" } else { "no_model" }),
        Some(name) => match embed_file(&st, Some(name)).filter(|f| f.size == index.meta.model_size) {
            None => note = Some("model_missing"),
            Some(file) => {
                let plan = memory_plan(&st, file.size).await;
                if plan.mode == Mode::Shared {
                    note = Some("memory");
                } else {
                    let job = job_of(vec![question_input(&file.name, &question)], &plan);
                    let out = embeddings::run_dedicated(file.path.clone(), plan.mode, job).await.map_err(|e| err400(embed_failed(e)))?;
                    vector = out.vectors.into_iter().next();
                }
            }
        },
    }
    if index.meta.partial {
        note = Some("stopped");
    }
    if index.meta.without_vector > 0 && note.is_none() {
        note = Some("partial");
    }
    if changes.is_err() {
        note = Some("root_missing");
    }
    let ctx = st.settings.read().await.ctx_size;
    let passages = index.meta.passages;
    let index_partial = index.meta.partial;
    let mut out = blocking(move || answer(&index, &question, vector.as_deref(), ctx, b.used_tokens, machine(), b.passages)).await?;
    out["note"] = json!(note);
    out["stale"] = match &changes {
        // an index the user stopped is not completed by itself before a question
        Ok(s) if s.any() && !index_partial => json!(s),
        _ => Value::Null,
    };
    out["total_passages"] = json!(passages);
    Ok(Json(out))
}

#[cfg(test)]
mod tests;
