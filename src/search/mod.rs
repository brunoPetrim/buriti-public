//! Search in the user's own documents (D104). The user points to a file or folder (nothing is copied); Buriti builds an
//! encrypted local index and, for each question, puts only the related passages in the prompt, naming the file.
//!
//! `walk` = what may be read and the text of each file; `text` = passages, budget, advice and the prompt block;
//! `store` = building, updating, encrypting and ranking; this file = the routes, the background job and the embedding
//! model. Meaning is searched with the embedding model of the catalog (D87) running in the own engine on the CPU,
//! whatever engine answers the chat; without it (or without memory for it) the search is by words, and the screen says so.

pub mod embedders;
pub mod llama_embed;
pub mod ocr;
pub mod prompts;
mod rerank_cut;
mod rerank_stage;
pub mod store;
pub mod text;
pub mod walk;
pub mod watch;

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
    server::{active, Shared},
};
use llama_embed::Backend;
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
        .route("/search/pause", post(watch_pause))
        .route("/search/{id}/watch", post(watch_set))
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

/// Never indexed or read: Buriti's data and the WHOLE folder that holds the key file (the history key, the API key, `proxy-password.txt`,
/// `cli-session-*.json` and whatever is added there later), not single files.
fn excluded(st: &Shared) -> Vec<PathBuf> {
    protected_roots(&st.paths.home, &st.paths.key_file(), &st.paths.api_key_file())
}

/// The folders and files that `walk` refuses (it compares canonical paths with `starts_with`, so a folder covers everything in it).
fn protected_roots(home: &std::path::Path, key_file: &std::path::Path, api_key_file: &std::path::Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = vec![home.to_path_buf(), key_file.to_path_buf(), api_key_file.to_path_buf()];
    if !plant_a39(6) {
        if let Some(dir) = key_file.parent().filter(|d| !d.as_os_str().is_empty()) {
            v.push(dir.to_path_buf());
        }
    }
    v.into_iter().filter_map(|p| p.canonicalize().ok()).collect()
}

/// Test-only planted defect (BURITI_PLANT_A39_LAN=6): only single key files are excluded, not their folder. False outside tests.
#[cfg(test)]
fn plant_a39(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A39_LAN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant_a39(_n: u32) -> bool {
    false
}

/// Test-only planted defect (`BURITI_PLANT_A63_RRSCREEN=<n>`, the relevance check of the screen): 1 a single passage is never judged
/// (`rerank_stage.rs`), 2 the check runs although the index is out of date, 3 the check never runs when the caller asks for a fresh index
/// first, 4 a reranker that is not installed is listed as usable. False outside tests.
#[cfg(test)]
fn plant_a63(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A63_RRSCREEN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant_a63(_n: u32) -> bool {
    false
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
    backend: Backend,
}

/// The embedding file `name` of the models folder (a GGUF that the own engine or the package llama-server can run);
/// without a name, the default of `embedders::default_file`.
fn embed_file(st: &Shared, name: Option<&str>) -> Option<EmbedFile> {
    let name = match name {
        Some(n) => n.to_string(),
        None => embedders::default_file(&st.paths.models, machine().ram_total_mb, llama_ready(st))?,
    };
    if !crate::config::valid_model_name(&name) {
        return None;
    }
    let path = st.paths.models.join(&name);
    if !crate::config::is_gguf(&path) {
        return None;
    }
    let backend = llama_embed::backend(&path)?;
    let size = std::fs::metadata(&path).ok()?.len();
    Some(EmbedFile { name, path, size, backend })
}

/// The package llama-server is installed (the models EmbeddingGemma and BGE-M3 need it).
fn llama_ready(st: &Shared) -> bool {
    st.paths.engine_binary().is_file()
}

fn engine_missing() -> String {
    coded("err_search_embed_engine", &[], "This embedding model runs in the llama.cpp engine, which is not installed. Install it in Settings, or choose another embedding model.")
}

/// The memory plan of D77 for this file next to the chat model; `Shared` = it does not fit now.
async fn memory_plan(st: &Shared, size: u64) -> embeddings::Plan {
    let chat_bytes = {
        let s = st.settings.read().await;
        s.model_file(&st.paths).ok().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0)
    };
    let status = active(st).await.status().await;
    let chat_on_gpu = status.message.as_deref().is_some_and(crate::errcode::is_gpu_on);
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
    loaded: Option<(embeddings::EmbedModel, rayon::ThreadPool)>,
    /// (llama-server, log file) of a model that runs there (D142)
    llama: Option<(PathBuf, PathBuf)>,
}

impl Drop for ModelVec {
    fn drop(&mut self) {
        // a model that does not stay resident ends with its job
        if self.llama.is_some() && self.plan.mode == Mode::OnDemand {
            llama_embed::release_blocking();
        }
    }
}

impl VecModel for ModelVec {
    fn name(&self) -> &str {
        &self.file.name
    }
    fn size(&self) -> u64 {
        self.file.size
    }
    fn document_input(&self, rel: &str, passage: &str) -> String {
        prompts::document_input(&self.file.name, rel, passage)
    }
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        if let Some((bin, log)) = &self.llama {
            let (bin, log, path) = (bin.clone(), log.clone(), self.file.path.clone());
            return tokio::runtime::Handle::current().block_on(llama_embed::run(&bin, &path, &log, &texts, true)).map_err(embed_failed);
        }
        if self.loaded.is_none() {
            embeddings::drop_resident(); // never two copies of the model
            let model = embeddings::EmbedModel::load(&self.file.path, self.plan.mode == Mode::Dedicated).map_err(embed_failed)?;
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| embed_failed(e.to_string()))?;
            self.loaded = Some((model, pool));
        }
        let (model, pool) = self.loaded.as_ref().expect("just loaded");
        let job = job_of(texts, &self.plan);
        pool.install(|| model.embed(&job)).map(|o| o.vectors).map_err(embed_failed)
    }
}

/// What each model expects around a question (Qwen3-Embedding, EmbeddingGemma: an instruction; BGE-M3: none).
pub fn question_input(model: &str, question: &str) -> String {
    prompts::query_input(model, question)
}

/// The vector of a question, from the engine that made the vectors of the index.
async fn embed_question(st: &Shared, file: &EmbedFile, plan: &embeddings::Plan, question: &str) -> Result<Vec<f32>, String> {
    let input = question_input(&file.name, question);
    let out = match file.backend {
        Backend::Own => embeddings::run_dedicated(file.path.clone(), plan.mode, job_of(vec![input], plan)).await?.vectors,
        Backend::Llama => llama_embed::run(&st.paths.engine_binary(), &file.path, &st.paths.home.join("embed-engine.log"), &[input], plan.mode == Mode::Dedicated).await?,
    };
    out.into_iter().next().ok_or_else(|| "no vector came back".to_string())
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
/// `embedder`: the file that makes the vectors (a new index: the user's choice; an update: the one the index records, so
/// vectors of two models never mix); `None` = the default of `embedders::default_file`.
async fn start(st: Shared, id: String, path: String, words_only: bool, verify: bool, embedder: Option<String>, images: bool) -> Result<Json<Value>, ApiErr> {
    let progress = Arc::new(Progress::default());
    take_slot(&id, &path, &progress)?;
    let model = make_model(&st, words_only, embedder.as_deref()).await;
    let reader = if images { Some(ocr::Ocr::open(&st).await) } else { None };
    let st2 = st.clone();
    let id2 = id.clone();
    tokio::spawn(async move {
        let progress2 = progress.clone();
        let result = tokio::task::spawn_blocking(move || run_job(&st2, id2, path, words_only, verify, model, reader, &progress2))
            .await
            .unwrap_or_else(|e| Err(coded("err_search_failed", &[&e.to_string()], format!("Could not index the documents: {e}"))));
        finish_job(&progress, result);
    });
    Ok(Json(json!({ "id": id })))
}

/// Takes the only job slot: one indexing job at a time, whoever asks (the user or the background scan).
fn take_slot(id: &str, path: &str, progress: &Arc<Progress>) -> Result<(), ApiErr> {
    let mut j = job_lock();
    if j.as_ref().is_some_and(|j| j.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_search_busy", &[], "Another index is being built. Wait for it or cancel it.")));
    }
    *j = Some(Job { id: id.to_string(), path: path.to_string(), progress: progress.clone(), started: Instant::now(), state: "running", error: None });
    Ok(())
}

/// The model, if it is there and fits; otherwise the index is by words (vectors already made are kept).
async fn make_model(st: &Shared, words_only: bool, embedder: Option<&str>) -> Option<ModelVec> {
    match embed_file(st, embedder).filter(|_| !words_only) {
        // a model of the llama.cpp engine without the engine: the vectors the index has are kept
        Some(file) if file.backend == Backend::Llama && !llama_ready(st) => None,
        Some(file) => {
            let plan = memory_plan(st, file.size).await;
            let llama = (file.backend == Backend::Llama).then(|| (st.paths.engine_binary(), st.paths.home.join("embed-engine.log")));
            (plan.mode != Mode::Shared).then(|| ModelVec { file, plan, loaded: None, llama })
        }
        None => None,
    }
}

fn finish_job(progress: &Arc<Progress>, result: Result<(), String>) {
    let mut j = job_lock();
    if let Some(j) = j.as_mut().filter(|j| Arc::ptr_eq(&j.progress, progress)) {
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
}

/// Writes a finished index unless it is being deleted. "Keep updated" may have been switched while the job ran: the
/// flag on disk wins over the one the job started with.
fn save_checked(store: &Store, mut index: Index, progress: &Progress, existed: bool) -> Result<(), String> {
    let _disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let id = index.meta.id.clone();
    // a cancelled build is kept (what was done is useful); one being deleted is not
    if progress.discard.load(SeqCst) || (existed && !store.path(&id)?.is_file()) {
        return Err(coded("err_cancelled", &[], "cancelled"));
    }
    if let Ok(m) = store.meta(&id) {
        index.meta.watch = m.watch;
    }
    store.save(&index)
}

#[allow(clippy::too_many_arguments)]
fn run_job(st: &Shared, id: String, path: String, words_only: bool, verify: bool, mut model: Option<ModelVec>, reader: Option<ocr::Ocr>, progress: &Progress) -> Result<(), String> {
    let store = store_of(st);
    let walk = walk::walk_with(&path, &excluded(st), walk::Limits::default(), reader.is_some())?;
    // a damaged or foreign old index is simply rebuilt
    let old = store.load(&id).ok();
    let existed = store.path(&id).is_ok_and(|p| p.is_file());
    let input = store::BuildInput { id: id.clone(), path, walk, old: old.as_ref(), words_only, verify };
    let t0 = Instant::now();
    let doc = |bytes: &[u8], kind: Kind| match &reader {
        Some(r) => r.read(bytes, kind, progress),
        None => walk::doc_via_child(bytes, kind),
    };
    let index = store::build(input, model.as_mut().map(|m| m as &mut dyn VecModel), &doc, progress)?;
    let (files, passages) = (index.meta.files, index.meta.passages);
    save_checked(&store, index, progress, existed)?;
    // no names or paths in the log
    eprintln!("[search] indexed {files} file(s), {passages} passage(s) in {:.1}s", t0.elapsed().as_secs_f32());
    Ok(())
}

// ------------------------------------------------------------------ keep updated (D148)

/// Starts the slow loop that looks at the watched folders. One look per tick, one index at a time, and only when the
/// machine is free: no answer being generated, not on battery, no other indexing job, not paused.
pub fn spawn_watcher(st: Shared) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(30));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            watch_tick(&st).await;
        }
    });
}

fn job_running() -> bool {
    job_lock().as_ref().is_some_and(|j| j.state == "running")
}

async fn watch_tick(st: &Shared) {
    if watch::WATCHER.paused() {
        return;
    }
    let store = store_of(st);
    let Ok((list, _)) = tokio::task::spawn_blocking(move || store.list()).await else { return };
    let m = machine();
    let interval = watch::interval_for(m.ram_total_mb, m.threads);
    let now = crate::history::now();
    // an index the user stopped is completed by the Update button, not by itself (same rule as before a question)
    for meta in list.into_iter().filter(|m| m.watch && !m.partial) {
        if !watch::WATCHER.due(&meta.id, now, interval) {
            continue;
        }
        if crate::idle::requests_in_progress() > 0 {
            watch::WATCHER.set_state(&meta.id, "wait_chat");
            return;
        }
        if watch::on_battery() == Some(true) {
            watch::WATCHER.set_state(&meta.id, "wait_battery");
            return;
        }
        if job_running() {
            return;
        }
        scan_one(st, meta, m, now).await;
        return;
    }
}

async fn scan_one(st: &Shared, meta: store::Meta, m: text::Machine, now: u64) {
    let (store, exclude, id) = (store_of(st), excluded(st), meta.id.clone());
    let pause = watch::pause_for(m.ram_total_mb, m.threads);
    // the cheap look first: names, sizes and dates; nothing is shown on screen unless something changed
    let (s2, e2, id2) = (store_of(st), exclude.clone(), id.clone());
    let peeked = tokio::task::spawn_blocking(move || {
        let env = watch::Env { store: &s2, exclude: &e2, doc: &walk::doc_via_child, busy: &|| false, pause: Default::default(), tick: Default::default(), now };
        watch::peek(&env, &id2)
    })
    .await;
    let peeked = match peeked {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return watch::WATCHER.note_error(&id, now, e),
        Err(e) => return watch::WATCHER.note_error(&id, now, e.to_string()),
    };
    if !matches!(peeked, watch::Peek::Changed(_)) {
        return watch::WATCHER.note(&id, now, &peeked);
    }
    let progress = Arc::new(Progress::default());
    if take_slot(&id, &meta.path, &progress).is_err() {
        return; // the user started a job meanwhile: next tick
    }
    let model = make_model(st, meta.words_only, meta.model.as_deref()).await;
    let reader = if meta.images { Some(ocr::Ocr::open(st).await) } else { None };
    let progress2 = progress.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut model = model;
        let busy = || crate::idle::requests_in_progress() > 0 || watch::on_battery() == Some(true);
        let doc = |bytes: &[u8], kind: Kind| match &reader {
            Some(r) => r.read(bytes, kind, &progress2),
            None => walk::doc_via_child(bytes, kind),
        };
        let env = watch::Env { store: &store, exclude: &exclude, doc: &doc, busy: &busy, pause, tick: std::time::Duration::from_secs(1), now };
        let save = |ix: Index| save_checked(&store, ix, &progress2, true);
        watch::scan(&watch::WATCHER, &env, &id, model.as_mut().map(|m| m as &mut dyn VecModel), &progress2, &save).map(|_| ())
    })
    .await
    .unwrap_or_else(|e| Err(coded("err_search_failed", &[&e.to_string()], format!("Could not index the documents: {e}"))));
    finish_job(&progress, result);
}

#[derive(Deserialize)]
struct WatchBody {
    on: bool,
}

/// "Keep updated" of one index, on or off.
async fn watch_set(State(st): State<Shared>, Path(id): Path<String>, Json(b): Json<WatchBody>) -> Result<Json<Value>, ApiErr> {
    let store = store_of(&st);
    blocking(move || {
        let _disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
        store.set_watch(&id, b.on)?;
        if !b.on {
            watch::WATCHER.forget(&id);
        }
        Ok(Json(json!({ "ok": true })))
    })
    .await
}

#[derive(Deserialize)]
struct PauseBody {
    paused: bool,
}

/// Pause or resume every scan (until the program closes).
async fn watch_pause(Json(b): Json<PauseBody>) -> Json<Value> {
    watch::WATCHER.set_paused(b.paused);
    Json(json!({ "paused": b.paused }))
}

/// What the screen shows about watching: the pause, the interval and one status line per watched index.
fn watch_json(list: &[store::Meta]) -> Value {
    let m = machine();
    let ids: Vec<String> = list.iter().filter(|i| i.watch).map(|i| i.id.clone()).collect();
    json!({
        "paused": watch::WATCHER.paused(), "interval": watch::interval_for(m.ram_total_mb, m.threads),
        // null = this system does not say
        "battery": watch::on_battery(), "items": watch::WATCHER.all(&ids),
    })
}

// ------------------------------------------------------------------ routes

/// One embedding model of the catalog as the screen needs it: is it there, does it fit now, which engine runs it.
async fn embedder_entry(st: &Shared, entry: &crate::catalog::CatalogEntry, recommended: &str) -> Value {
    let mut out = json!({
        "installed": false, "fits": false, "mode": null, "usable": false,
        "catalog_id": entry.id, "name": entry.name, "file": entry.file, "download_bytes": entry.size,
        "backend": if crate::catalog::own_engine_tries(entry) { "own" } else { "llama" }, "engine_ready": crate::catalog::own_engine_tries(entry) || llama_ready(st),
        "recommended": entry.id == recommended,
    });
    if let Some(file) = embed_file(st, Some(entry.file)) {
        let plan = memory_plan(st, file.size).await;
        out["installed"] = json!(true);
        out["fits"] = json!(plan.mode != Mode::Shared);
        out["mode"] = json!(plan.mode.name());
        out["backend"] = json!(file.backend.name());
        out["engine_ready"] = json!(file.backend == Backend::Own || llama_ready(st));
        out["usable"] = json!(plan.mode != Mode::Shared && (file.backend == Backend::Own || llama_ready(st)));
    }
    out
}

/// `embedder` = the default one (what an index uses when the user does not choose; same fields as before D142),
/// `list` = every embedding model of the catalog, with the recommendation for this machine.
async fn embedder_json(st: &Shared) -> Value {
    let (ram_mb, ready) = (machine().ram_total_mb, llama_ready(st));
    let recommended = embedders::recommend(ram_mb, ready);
    let mut list = Vec::new();
    for e in crate::catalog::CATALOG.iter().filter(|e| e.embedding && !e.rerank && !e.decision && !e.translation) {
        list.push(embedder_entry(st, e, recommended).await);
    }
    // the default: the one `embed_file(None)` would use, or else the recommended one (to offer its download)
    let default_file = embed_file(st, None).map(|f| f.name);
    let chosen = list
        .iter()
        .find(|v| default_file.as_deref().is_some_and(|f| v["file"] == f))
        .or_else(|| list.iter().find(|v| v["catalog_id"] == recommended))
        .or_else(|| list.first())
        .cloned()
        .unwrap_or(Value::Null);
    let mut out = chosen;
    out["list"] = json!(list);
    out
}

/// The rerankers of the catalog as the screen needs them for the relevance check (ROADMAP 29): nothing is downloaded or loaded here.
async fn rerankers_json(st: &Shared) -> Value {
    let mut list = Vec::new();
    for e in crate::catalog::CATALOG.iter().filter(|e| e.rerank) {
        // the screen asks every second while an index is built: the file is not opened here (the question itself checks it again)
        let installed = crate::catalog::is_installed(&st.paths.models, e);
        let fits = installed && {
            let size = std::fs::metadata(st.paths.models.join(e.file)).map(|m| m.len()).unwrap_or(e.size);
            memory_plan(st, size).await.mode != Mode::Shared
        };
        list.push(reranker_entry(e, installed, fits, crate::catalog::own_engine_tries(e) || llama_ready(st)));
    }
    json!(list)
}

fn reranker_entry(e: &crate::catalog::CatalogEntry, installed: bool, fits: bool, engine_ready: bool) -> Value {
    let usable = (installed || plant_a63(4)) && fits && engine_ready;
    json!({ "catalog_id": e.id, "name": e.name, "file": e.file, "download_bytes": e.size, "installed": installed, "fits": fits, "engine_ready": engine_ready, "usable": usable })
}

fn machine_json(m: text::Machine) -> Value {
    json!({ "ram_mb": m.ram_total_mb, "threads": m.threads, "passages": m.passages() })
}

async fn state(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let s = st.clone();
    let (list, damaged) = blocking(move || Ok(store_of(&s).list())).await?;
    let ctx = st.settings.read().await.ctx_size;
    let watching = watch_json(&list);
    Ok(Json(json!({
        "indexes": list, "damaged": damaged, "job": job_json(), "watch": watching,
        "embedder": embedder_json(&st).await, "rerankers": rerankers_json(&st).await, "machine": machine_json(machine()), "ctx_size": ctx,
    })))
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
    #[serde(default)]
    words_only: bool,
    /// read pictures and scanned pages with the loaded vision model
    #[serde(default)]
    read_images: bool,
    /// the embedding model for a new index (file name of the models folder); absent = the default
    #[serde(default)]
    embedder: Option<String>,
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
        Kind::Image => "image",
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
    let picked = b.path.clone();
    let mut out = blocking(move || {
        let mut v = look(&b.path, &exclude, ctx, machine())?;
        v["existing"] = json!(store.list().0.into_iter().find(|i| store::same_path(&i.path, &b.path)).map(|i| i.id));
        Ok(v)
    })
    .await?;
    let (exclude, path) = (excluded(&st), picked);
    let pictures = blocking(move || Ok(walk::walk_with(&path, &exclude, walk::Limits::default(), true).map(|w| w.files.iter().filter(|f| f.kind == Kind::Image).count()).unwrap_or(0))).await?;
    out["images"] = json!(pictures);
    out["vision"] = json!(active(&st).await.vision().is_some());
    out["embedder"] = embedder_json(&st).await;
    Ok(Json(out))
}

async fn create(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let path = b.path.trim().trim_matches('"').to_string();
    let exclude = excluded(&st);
    let store = store_of(&st);
    let p2 = path.clone();
    let images = b.read_images;
    if images && active(&st).await.vision().is_none() {
        return Err(err400(coded("err_search_novision", &[], "Reading images needs a loaded model that accepts images (for example GLM-OCR or Qwen3-VL). Load one and update the index.")));
    }
    // errors about the choice itself come back now, not from the background job
    let id = blocking(move || {
        let w = walk::walk_with(&p2, &exclude, walk::Limits::default(), images)?;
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
    // a model the user named must be usable now; the default may be missing (the index is then by words)
    if let (Some(name), false) = (&b.embedder, b.words_only) {
        let file = embed_file(&st, Some(name)).ok_or_else(|| err400(coded("err_search_embed_missing", &[name], format!("The embedding model {name} is not in the models folder or cannot be used for search."))))?;
        if file.backend == Backend::Llama && !llama_ready(&st) {
            return Err(err400(engine_missing()));
        }
    }
    start(st, id, path, b.words_only, false, b.embedder, images).await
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
    walk::walk_with(&meta.path, &excluded(&st), walk::Limits::default(), meta.images).map_err(err400)?;
    // an update keeps the embedder of the index: vectors of two models never mix. An index with a model that is gone is
    // updated with the vectors it has; an index made by words only gets the default model, as before.
    let embedder = meta.model.clone();
    start(st, id, meta.path, meta.words_only, b.verify, embedder, meta.images).await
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
        watch::WATCHER.forget(&id);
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
    /// sort the best rerank_stage::TOP passages with a reranking model first (D152); off by default
    #[serde(default)]
    rerank: bool,
    /// with `rerank`: leave out the passages the reranker finds unrelated (ROADMAP 29, `rerank_cut.rs`); off by default
    #[serde(default)]
    rerank_cut: bool,
    /// the reranker to use (a file of the models folder or a catalog id); absent = the first installed one
    #[serde(default)]
    rerank_model: Option<String>,
    /// skip the reranker when the index is out of date (the answer then says `"rerank": "stale"`): the screen updates the index and asks
    /// again, and a pass of a minute or more must not run twice
    #[serde(default)]
    rerank_if_fresh: bool,
}

/// Must the reranker wait for the update of the index?
fn rerank_waits(if_fresh: bool, stale: bool) -> bool {
    if plant_a63(2) {
        return false;
    }
    if_fresh && (stale || plant_a63(3))
}

/// The passages for a question, as the block to put before it. `vector` is `None` for a search by words.
fn answer(index: &Index, question: &str, vector: Option<&[f32]>, ctx: u32, used: usize, m: text::Machine, requested: usize) -> Result<Value, String> {
    answer_in_order(index, question, vector, ctx, used, m, requested, None)
}

/// `reordered`: the order of every ranked passage when a reranker already sorted them (D152); `None` = the first stage's own.
#[allow(clippy::too_many_arguments)]
fn answer_in_order(index: &Index, question: &str, vector: Option<&[f32]>, ctx: u32, used: usize, m: text::Machine, requested: usize, reordered: Option<Vec<usize>>) -> Result<Value, String> {
    let how = if vector.is_some() { store::How::Both } else { store::How::Words };
    let ranked = reordered.unwrap_or_else(|| store::rank(index, question, vector, how));
    let budget = text::budget(ctx, used.max(text::tokens(question)), m, requested);
    let chosen = text::select(ranked.iter().map(|&i| (index.passages[i].text.as_str(), i)), budget);
    if chosen.is_empty() && !ranked.is_empty() {
        return Err(coded("err_search_context", &[], "The context is too small to add passages to this question. Raise the context in Settings or shorten the question."));
    }
    let hits: Vec<text::Hit> = chosen.iter().map(|&i| store::hit(index, i)).collect();
    let context = text::context(&hits);
    // each source with its score (higher = closer; D227: there is no cut, so the number is shown, not used) and, for text
    // that a vision model read from a picture or a scan, the name of that model
    let scores = vector.and_then(|v| store::meaning_scores(index, v)).unwrap_or_else(|| store::keyword_scores(index, question));
    let sources: Vec<Value> = chosen
        .iter()
        .zip(&hits)
        .map(|(&i, h)| {
            let mut s = json!({ "file": h.file, "part": h.part, "of": h.of, "score": (scores[i] as f64 * 1000.0).round() / 1000.0 });
            if let Some(m) = &index.files[index.passages[i].file as usize].read_by {
                s["read_by"] = json!(m);
            }
            s
        })
        .collect();
    // fewer than wanted although there was more to send: the context was the limit
    let short = chosen.len() < budget.max_passages.min(ranked.len());
    Ok(json!({
        "tokens": text::tokens(&context),
        "context": context,
        "sources": sources,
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
        let changes = walk::walk_with(&index.meta.path, &exclude, walk::Limits::default(), index.meta.images).map(|w| store::stale(&index, &w));
        Ok((index, changes))
    })
    .await?;

    let mut note = None;
    let mut vector = None;
    match &index.meta.model {
        None => note = Some(if index.meta.words_only { "words_chosen" } else { "no_model" }),
        Some(name) => match embed_file(&st, Some(name)).filter(|f| f.size == index.meta.model_size) {
            None => note = Some("model_missing"),
            Some(file) if file.backend == Backend::Llama && !llama_ready(&st) => note = Some("engine_missing"),
            Some(file) => {
                let plan = memory_plan(&st, file.size).await;
                if plan.mode == Mode::Shared {
                    note = Some("memory");
                } else {
                    let v = embed_question(&st, &file, &plan, &question).await.map_err(|e| err400(embed_failed(e)))?;
                    // never compare vectors of another size (another model): by words, and say so
                    if v.len() == index.meta.dim {
                        vector = Some(v);
                    } else {
                        note = Some("model_mismatch");
                    }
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
    let index = std::sync::Arc::new(index);
    let (mut reordered, mut rerank_note, mut rerank_dropped) = (None, None, None);
    // (an index the user stopped is not completed by itself, so there is no update to wait for)
    let stale_now = matches!(&changes, Ok(s) if s.any()) && !index_partial;
    if b.rerank && rerank_waits(b.rerank_if_fresh, stale_now) {
        rerank_note = Some("stale");
    } else if b.rerank {
        match rerank_stage::order(&st, &index, &question, vector.as_deref(), b.rerank_cut, b.rerank_model.as_deref().filter(|m| !m.is_empty())).await {
            Ok((o, dropped)) => {
                (reordered, rerank_note) = (Some(o), Some("applied"));
                if b.rerank_cut {
                    rerank_dropped = Some(dropped);
                }
            }
            Err(why) => rerank_note = Some(why),
        }
    }
    let mut out = blocking(move || answer_in_order(&index, &question, vector.as_deref(), ctx, b.used_tokens, machine(), b.passages, reordered)).await?;
    if let Some(r) = rerank_note {
        out["rerank"] = json!(r);
    }
    // how many passages the reranker left out as unrelated (only when the cut was asked and ran); shown with the sources
    if let Some(n) = rerank_dropped {
        out["rerank_dropped"] = json!(n);
    }
    out["note"] = json!(note);
    out["stale"] = match &changes {
        // an index the user stopped is not completed by itself before a question
        Ok(s) if s.any() && !index_partial => json!(s),
        _ => Value::Null,
    };
    out["total_passages"] = json!(passages);
    Ok(Json(out))
}

/// The passages of index `id` for `question`, as the block that goes before a question (a recipe step; empty = no hit).
pub(crate) async fn context_for(st: Shared, id: String, question: String) -> Result<String, String> {
    let body = QueryBody { question, used_tokens: 0, passages: 0, rerank: false, rerank_cut: false, rerank_model: None, rerank_if_fresh: false };
    match query(State(st), Path(id), Json(body)).await {
        Ok(Json(v)) => Ok(if v["sources"].as_array().is_some_and(|a| !a.is_empty()) { v["context"].as_str().unwrap_or_default().to_string() } else { String::new() }),
        Err((_, e)) => Err(e),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod llama_embed_tests;

#[cfg(test)]
mod relevance_tests;

#[cfg(test)]
mod watch_tests;

#[cfg(test)]
mod exclude_tests;

#[cfg(test)]
mod rerank_screen_tests;
