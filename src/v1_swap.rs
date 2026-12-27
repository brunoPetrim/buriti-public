//! Loading the model a `/v1` request names, on demand (D146).
//!
//! A chat, completion or responses request whose `model` names an INSTALLED model other than the loaded one swaps the engine to
//! it, then answers. One model is resident at a time (the engines hold one model each): the swap stops the engine, starts it
//! with the new model and waits until it is ready; a failed load restores the previous model, so no half-started state stays.
//!
//! Matching is strict and by exact string: the id `/v1/models` lists (a `.gguf` file of the models folder, or `mlx/<id>`), or a
//! catalog id whose file is installed. No prefix, case or fuzzy matching, no paths (a name with a separator is not a model name),
//! never a file outside the models folder. The engine kind of the settings is respected (an MLX folder needs the own engine and is
//! refused, not switched, while llama.cpp is chosen).
//!
//! Serialisation: every request holds a shared lease on the loaded model until its response ends (a stream holds it until it is
//! dropped); a swap takes the exclusive side, so it waits for the requests in flight and no new request starts during it
//! (`tokio::sync::RwLock` queues readers behind a waiting writer). At most [`MAX_WAITING`] swaps wait; the next one is refused.
//! The swap itself runs in its own task: a client that gives up while the model loads does not leave the engine half started.
//!
//! The `/v1` errors stay in Portuguese and carry a stable `code` field (they do not go through the UI's `tm()`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        Arc, Mutex, OnceLock,
    },
    task::{Context, Poll},
    time::Duration,
};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use futures_util::Stream;
use serde_json::json;
use tokio::sync::{OwnedRwLockReadGuard, RwLock};

use crate::{
    catalog,
    config::{is_gguf, valid_model_name, Paths, Settings},
    engine::ByteStream,
    fit::{ModelSpec, Verdict},
    hfmodel,
    server::{AppState, Shared},
};

/// Swaps that may wait at once; the next request that needs one is refused with `model_swap_busy`.
pub const MAX_WAITING: usize = 8;
/// A swap that is still "starting" after this long is given up (the engines have their own, shorter limits).
const LOAD_LIMIT: Duration = Duration::from_secs(15 * 60);

#[derive(Default)]
struct Gate {
    rw: Arc<RwLock<()>>,
    waiting: AtomicUsize,
    /// a defect planted by a test (see `Bug`); always 0 outside the tests
    #[cfg(test)]
    bug: std::sync::atomic::AtomicU8,
}

/// Defects the tests plant in this code to prove they fail without it.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum Bug {
    None = 0,
    /// a switch that does not wait for the requests in flight
    NoWait = 1,
    /// a failed load that does not restore the previous model
    NoRestore = 2,
    /// the request that swapped the model queues again for a lease instead of keeping the model it loaded
    NoKeep = 3,
}

fn planted(g: &Gate, b: u8) -> bool {
    #[cfg(test)]
    {
        g.bug.load(SeqCst) == b
    }
    #[cfg(not(test))]
    {
        let _ = (g, b);
        false
    }
}

/// One gate per data folder (the process has one; the tests of this crate each have their own).
fn gate(st: &AppState) -> Arc<Gate> {
    static GATES: OnceLock<Mutex<HashMap<PathBuf, Arc<Gate>>>> = OnceLock::new();
    let mut g = GATES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    g.entry(st.paths.home.clone()).or_default().clone()
}

/// A request's right to the loaded model; dropping it lets a waiting swap go on.
pub struct Lease {
    _gate: OwnedRwLockReadGuard<()>,
    /// an extra resident model (`resident.rs`); `None` = the model of the settings
    slot: Option<crate::resident::SlotLease>,
}

struct Leased {
    inner: ByteStream,
    _lease: Lease,
}

impl Stream for Leased {
    type Item = <ByteStream as Stream>::Item;
    fn poll_next(mut self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

impl Lease {
    /// The engine of the extra resident model this request runs on (`None` = the active one).
    pub fn engine(&self) -> Option<Arc<dyn crate::engine::Engine>> {
        self.slot.as_ref().map(|s| s.engine.clone())
    }

    /// The name of that model, for the `model` field of the answer.
    pub fn served(&self) -> Option<String> {
        self.slot.as_ref().filter(|_| !crate::resident::plant(10)).map(|s| s.model.clone())
    }

    /// The response stream keeps the model until it is dropped.
    pub fn hold(self, inner: ByteStream) -> ByteStream {
        Box::pin(Leased { inner, _lease: self })
    }
}

/// What the `model` of a request asks for.
#[derive(Debug, PartialEq)]
pub enum Resolved {
    /// no `model`, or the loaded one: nothing changes
    Current,
    Other(Target),
}

#[derive(Debug, PartialEq)]
pub struct Target {
    /// the `Settings::model` value (`name.gguf` or `mlx/<id>`)
    pub model: String,
    pub path: PathBuf,
    pub mlx: bool,
}

#[derive(Debug, PartialEq)]
pub enum SwapErr {
    Unknown(String),
    NotInstalled(String),
    NotChat(String),
    MlxPlatform,
    EngineMismatch(String),
    NoFit(String),
    Busy,
    Load(String),
    /// the request names `buriti` (the loaded model) but no model is loaded
    NoModel,
}

/// The `model` name that means "the model loaded now" (reserved: `named_models` refuses it as a custom name).
pub const LOADED_ALIAS: &str = "buriti";

/// Planted bugs of A19-BURITI (`BURITI_PLANT_A19_BURITI=<n>`, test builds only): 1 = `buriti` is an ordinary unknown name again
/// (the OpenAI routes answer 404); 2 = with nothing loaded `buriti` is accepted silently (no coded error).
fn planted_alias(_n: u32) -> bool {
    #[cfg(test)]
    {
        crate::native::model::a19_plant("BURITI") == _n
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn api_err(status: StatusCode, kind: &str, code: &str, msg: String) -> Response {
    (status, Json(json!({ "error": { "message": msg, "type": kind, "param": "model", "code": code } }))).into_response()
}

impl SwapErr {
    pub fn code(&self) -> &'static str {
        match self {
            SwapErr::Unknown(_) => "model_unknown",
            SwapErr::NotInstalled(_) => "model_not_installed",
            SwapErr::NotChat(_) => "model_not_chat",
            SwapErr::MlxPlatform => "mlx_unsupported",
            SwapErr::EngineMismatch(_) => "engine_mismatch",
            SwapErr::NoFit(_) => "model_no_fit",
            SwapErr::Busy => "model_swap_busy",
            SwapErr::Load(_) => "model_load_failed",
            SwapErr::NoModel => "no_model_loaded",
        }
    }

    pub fn response(&self) -> Response {
        let code = self.code();
        match self {
            SwapErr::Unknown(n) => api_err(StatusCode::NOT_FOUND, "model_not_found", code, format!("The model `{n}` does not exist. Use one of the names from GET /v1/models.")),
            SwapErr::NotInstalled(n) => api_err(StatusCode::NOT_FOUND, "model_not_found", code, format!("The model `{n}` is not installed. Download it in the Models tab of Buriti.")),
            SwapErr::NotChat(n) => {
                let rerank = catalog::CATALOG.iter().any(|e| e.rerank && (e.id == n || e.file == n));
                let msg = if rerank { format!("`{n}` is a reranking model, not a chat model. Use it in /v1/rerank.") } else { format!("`{n}` is an embeddings model, not a chat model. Use it in /v1/embeddings.") };
                api_err(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg)
            }
            SwapErr::MlxPlatform => api_err(StatusCode::BAD_REQUEST, "invalid_request_error", code, "MLX models only work on macOS.".into()),
            SwapErr::EngineMismatch(n) => api_err(
                StatusCode::CONFLICT,
                "invalid_request_error",
                code,
                format!("The model `{n}` needs Buriti's own engine, but the engine chosen in Settings is llama.cpp. Change the engine in Settings."),
            ),
            SwapErr::NoFit(why) => api_err(StatusCode::CONFLICT, "insufficient_memory", code, format!("The requested model does not fit in this computer's memory. {why}")),
            SwapErr::Busy => api_err(StatusCode::TOO_MANY_REQUESTS, "server_busy", code, format!("There are already {MAX_WAITING} requests waiting for the model swap. Try again in a moment.")),
            SwapErr::NoModel => api_err(
                StatusCode::CONFLICT,
                "invalid_request_error",
                code,
                "`buriti` means the model that is loaded now, but no model is loaded. Open Buriti and choose a model, or name an installed one from GET /v1/models.".into(),
            ),
            SwapErr::Load(e) => api_err(StatusCode::BAD_GATEWAY, "engine_error", code, format!("Could not load the requested model (the previous one was restored): {}", crate::errcode::english(e))),
        }
    }
}

// ------------------------------------------------------------------------------------------ names

/// Is `name` a chat-capable `.gguf` of the models folder, complete (a split model by its first part, with every part there)?
fn installed_gguf(paths: &Paths, name: &str) -> bool {
    if !valid_model_name(name) || hfmodel::folder::is_mlx_name(name) || crate::split::is_later_shard(name) {
        return false;
    }
    // exact name as listed: a case-insensitive file system would also open "A.GGUF" for "a.gguf"
    let listed = std::fs::read_dir(&paths.models).is_ok_and(|rd| rd.filter_map(|e| e.ok()).any(|e| e.file_name().to_str() == Some(name)));
    let p = paths.models.join(name);
    if !listed || !p.is_file() || !is_gguf(&p) {
        return false;
    }
    !crate::split::is_first(name) || crate::split::group_in(&paths.models, name).is_some()
}

fn is_embedding_file(name: &str) -> bool {
    catalog::CATALOG.iter().any(|e| e.embedding && e.file == name)
}

/// The ids `/v1/models` lists besides the loaded one: installed chat models (no embedding models, no MLX on a system without it).
pub fn installed_ids(paths: &Paths) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&paths.models) {
        for e in rd.filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            if name.to_ascii_lowercase().ends_with(".gguf") && installed_gguf(paths, &name) && !is_embedding_file(&name) {
                out.push(name);
            }
        }
    }
    if hfmodel::gate::mlx_supported() {
        out.extend(hfmodel::folder::list_installed(paths).iter().filter_map(|v| v["name"].as_str().map(str::to_string)));
    }
    out.sort();
    out
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

/// Maps the `model` string of a request to an installed model. Pure of side effects (reads the models folder only).
pub fn resolve(paths: &Paths, cur: &Settings, requested: Option<&str>) -> Result<Resolved, SwapErr> {
    resolve_with(paths, cur, requested, hfmodel::gate::mlx_supported())
}

/// `resolve` with the platform answer given (the real one reads an environment variable that tests must not race on).
pub fn resolve_with(paths: &Paths, cur: &Settings, requested: Option<&str>, mlx_ok: bool) -> Result<Resolved, SwapErr> {
    let Some(name) = requested.map(str::trim).filter(|n| !n.is_empty()) else { return Ok(Resolved::Current) };
    // `buriti` (the name the examples of the API screen use) always means the model that is loaded now, on every route: never a swap,
    // and a clear coded error when nothing is loaded (A19-BURITI-1)
    if name.eq_ignore_ascii_case(LOADED_ALIAS) && !planted_alias(1) {
        return if cur.has_model() || planted_alias(2) { Ok(Resolved::Current) } else { Err(SwapErr::NoModel) };
    }
    if cur.has_model() && name == crate::openai::model_id(cur) {
        return Ok(Resolved::Current);
    }
    let (model, path, mlx) = if hfmodel::folder::is_mlx_name(name) {
        let listed = hfmodel::folder::list_installed(paths).iter().any(|v| v["name"].as_str() == Some(name));
        if !listed || !hfmodel::folder::present(&paths.models, name) {
            return Err(SwapErr::NotInstalled(name.to_string()));
        }
        (name.to_string(), paths.models.join("mlx").join(name.trim_start_matches("mlx/")), true)
    } else if name.to_ascii_lowercase().ends_with(".gguf") {
        // a file name: exact, no separators (`valid_model_name`), installed
        if !valid_model_name(name) {
            return Err(SwapErr::Unknown(name.to_string()));
        }
        if !installed_gguf(paths, name) {
            return Err(SwapErr::NotInstalled(name.to_string()));
        }
        (name.to_string(), paths.models.join(name), false)
    } else if let Some(e) = catalog::find(name) {
        if e.embedding {
            return Err(SwapErr::NotChat(name.to_string()));
        }
        if !installed_gguf(paths, e.file) {
            return Err(SwapErr::NotInstalled(name.to_string()));
        }
        (e.file.to_string(), paths.models.join(e.file), false)
    } else {
        return Err(SwapErr::Unknown(name.to_string()));
    };
    if !mlx && is_embedding_file(&model) {
        return Err(SwapErr::NotChat(name.to_string()));
    }
    if mlx {
        if !mlx_ok {
            return Err(SwapErr::MlxPlatform);
        }
        if cur.engine_kind != "native" {
            return Err(SwapErr::EngineMismatch(name.to_string()));
        }
    }
    if cur.model_file(paths).is_ok_and(|c| same_file(&c, &path)) {
        return Ok(Resolved::Current);
    }
    Ok(Resolved::Other(Target { model, path, mlx }))
}

/// A verdict that stops the swap: only a clear "does not fit" (unknown and tight go on, as everywhere else).
pub fn refuses(v: Verdict) -> bool {
    v == Verdict::NoFit
}

// ------------------------------------------------------------------------------------------ swap

async fn put(st: &Shared, s: &Settings) {
    let _ = st.paths.save_settings(s);
    *st.settings.write().await = s.clone();
}

/// The machine context a swap to `target` is judged with: the engine that WILL serve the new model (llama.cpp when the catalog says
/// the built-in engine does not run it, `fallback::planned_kind`), not the engine of the model it replaces and not blindly the saved
/// one. A model the built-in engine only refuses while loading is judged on the saved engine (that is all that is known before).
async fn swap_fit_context(st: &Shared, cur: &Settings, target: &Target) -> crate::fit_api::FitContext {
    let mut next = cur.clone();
    (next.model, next.model_path) = (target.model.clone(), String::new());
    // `BURITI_PLANT_N2=1` (tests only) plants the old defect: judge on the saved engine again
    let engine = if crate::idle::plant(1) { cur.engine_kind.clone() } else { crate::fallback::planned_kind(&st.paths, &next) };
    crate::fit_api::context(st, &crate::fit_api::Overrides { engine: Some(engine), ..Default::default() }).await
}

/// Replaces the loaded model with `target`. The caller holds the exclusive side of the gate.
async fn swap(st: &Shared, cur: Settings, target: Target, restore: bool) -> Result<(), SwapErr> {
    // memory (the project premise: adapt to the machine). One model is resident, so the loaded one is given back before the new
    // one starts; `fit_api::context` counts what the running engine holds as available for exactly that reason. The new model is
    // judged on the engine that will serve it (the built-in one, or llama.cpp where the catalog says the built-in one cannot run it).
    if !target.mlx {
        let fc = swap_fit_context(st, &cur, &target).await;
        let r = fc.eval(&ModelSpec::of_file(&target.path), &st.paths);
        if refuses(r.verdict) {
            return Err(SwapErr::NoFit(crate::errcode::english(&r.reason)));
        }
    }
    let mut new = cur.clone();
    (new.model, new.model_path) = (target.model, String::new());
    let new = new.sanitize().map_err(SwapErr::Load)?;
    // the engine that serves now may be llama.cpp through the automatic fall back
    let was_running = {
        let s = st.engines.get(&crate::fallback::active_kind(&st.engines, &cur.engine_kind, &cur)).status().await.state;
        matches!(s, "ready" | "starting" | "sleeping")
    };
    // unload first, then load: both engines are stopped, and so are the extra resident models
    crate::resident::unload_all(st).await;
    st.engines.llama.stop().await;
    st.engines.native.stop().await;
    put(st, &new).await;
    // the same start as the Settings page and the engine button: the built-in engine falls back to llama.cpp, visibly, for a model it
    // cannot run, and the wait follows the engine that really serves
    let loaded = match crate::fallback::start(&st.engines, &st.paths, &new).await {
        Ok(()) => crate::fallback::wait_ready(&st.engines, &st.paths, &new, LOAD_LIMIT).await,
        Err(e) => Err(e),
    };
    let Err(e) = loaded else { return Ok(()) };
    // restore: never leave the engine half started with the new model
    st.engines.llama.stop().await;
    st.engines.native.stop().await;
    crate::fallback::clear(&st.engines);
    if !restore {
        return Err(SwapErr::Load(e));
    }
    put(st, &cur).await;
    if was_running && cur.has_model() && crate::fallback::start(&st.engines, &st.paths, &cur).await.is_ok() {
        let _ = crate::fallback::wait_ready(&st.engines, &st.paths, &cur, LOAD_LIMIT).await;
    }
    Err(SwapErr::Load(e))
}

/// The lease to run one request on the model it names (or on the loaded one). May swap the model first, or, with
/// `resident_models` above 1, load it next to the loaded one.
pub async fn acquire(st: &Shared, requested: Option<&str>) -> Result<Lease, Response> {
    acquire_with(st, requested, true).await
}

/// `acquire` that always swaps the model of the settings (the Compare screen: one model in memory at a time, as before).
pub async fn acquire_single(st: &Shared, requested: Option<&str>) -> Result<Lease, Response> {
    acquire_with(st, requested, false).await
}

async fn acquire_with(st: &Shared, requested: Option<&str>, several: bool) -> Result<Lease, Response> {
    // a LoRA training holds the computer: the chat answers "busy" instead of loading a model on top of it (A24-LORAP1)
    if !crate::lora_job::plant(33) && crate::lora_job::is_busy(st.port) {
        return Err(api_err(StatusCode::CONFLICT, "server_busy", "lora_training", "A LoRA training is running on this computer. Wait until it ends, or pause it, to chat.".to_string()));
    }
    let gate = gate(st);
    // a named custom model runs on its base model (`named_models.rs`)
    let base = crate::named_models::redirect(st, requested).await?;
    let requested = base.as_deref().or(requested);
    let requested = requested.map(str::trim).filter(|n| !n.is_empty());
    loop {
        let cur = st.settings.read().await.clone();
        match resolve(&st.paths, &cur, requested).map_err(|e| e.response())? {
            Resolved::Current => {
                let g = gate.rw.clone().read_owned().await;
                // a swap may have run while this request waited: a named model must still be the loaded one
                let now = st.settings.read().await.clone();
                if requested.is_none() || matches!(resolve(&st.paths, &now, requested), Ok(Resolved::Current)) {
                    return Ok(Lease { _gate: g, slot: None });
                }
            }
            Resolved::Other(_) => {
                // an extra model that is already loaded only needs the shared side of the gate
                if several && cur.resident_models > 1 {
                    let g = gate.rw.clone().read_owned().await;
                    let now = st.settings.read().await.clone();
                    if let Ok(Resolved::Other(t)) = resolve(&st.paths, &now, requested) {
                        if let Some(slot) = crate::resident::hit(st, &now, &t).await {
                            return Ok(Lease { _gate: g, slot: Some(slot) });
                        }
                    }
                }
                if gate.waiting.fetch_add(1, SeqCst) >= MAX_WAITING {
                    gate.waiting.fetch_sub(1, SeqCst);
                    return Err(SwapErr::Busy.response());
                }
                let w = if planted(&gate, 1) { Arc::new(RwLock::new(())).write_owned().await } else { gate.rw.clone().write_owned().await }; // waits for the requests in flight
                gate.waiting.fetch_sub(1, SeqCst);
                let cur = st.settings.read().await.clone();
                // another request may have loaded it while this one waited
                if let Ok(Resolved::Other(target)) = resolve(&st.paths, &cur, requested) {
                    let (st2, restore) = (st.clone(), !planted(&gate, 2));
                    let done = tokio::spawn(async move {
                        // next to the loaded model when several may stay and it fits; otherwise the swap
                        let extra = if several { crate::resident::load(&st2, &cur, &target).await } else { Ok(None) };
                        let r = match extra {
                            Ok(None) => swap(&st2, cur, target, restore).await.map(|()| None),
                            r => r,
                        };
                        (r, w)
                    });
                    match done.await {
                        // the swapper keeps the model it just loaded: the exclusive guard becomes a lease at once. Letting it go and
                        // queueing again behind the other waiting swaps made the model change under it, so each request loaded the
                        // model several times (26 loads for 9 requests in the concurrent test; macOS runners timed out)
                        Ok((Ok(slot), w)) if slot.is_some() || !planted(&gate, 3) => return Ok(Lease { _gate: w.downgrade(), slot }),
                        Ok((Ok(_), _w)) => {}
                        Ok((Err(e), _w)) => return Err(e.response()),
                        Err(_) => return Err(SwapErr::Load("internal failure".into()).response()),
                    }
                }
            }
        }
    }
}

/// Loads the model of `was` again when it was chosen by its PATH (a file outside the models folder has no name that `acquire` could find). The
/// other settings stay as they are now. A recipe that moved the model uses it at its end (A63-RECIPES-1). Its own task, like a swap.
pub async fn put_back(st: &Shared, was: &Settings) -> Result<(), String> {
    let w = gate(st).rw.clone().write_owned().await;
    let cur = st.settings.read().await.clone();
    if cur.model == was.model && cur.model_path == was.model_path {
        return Ok(());
    }
    let mut new = cur;
    (new.model, new.model_path) = (was.model.clone(), was.model_path.clone());
    let new = new.sanitize()?;
    let st2 = st.clone();
    let done = tokio::spawn(async move {
        crate::resident::unload_all(&st2).await;
        st2.engines.llama.stop().await;
        st2.engines.native.stop().await;
        put(&st2, &new).await;
        let r = match crate::fallback::start(&st2.engines, &st2.paths, &new).await {
            Ok(()) => crate::fallback::wait_ready(&st2.engines, &st2.paths, &new, LOAD_LIMIT).await,
            Err(e) => Err(e),
        };
        drop(w);
        r
    });
    done.await.unwrap_or_else(|_| Err("internal failure".into()))
}

/// A35-DECIDE: the context size and the chat template of a NAMED model (`named_models.rs`). They are written into the settings (so the next load,
/// swap or restart uses them and the Settings page shows the context size); when the base model is the one the engine runs now, the engine
/// restarts with them, after the requests in flight end (exclusive side of the gate, like a swap; a failed restart puts the old settings back
/// and starts the old engine again). When another model is loaded the normal swap that follows loads the base with the new settings.
/// Nothing happens when the values already are the settings'. They are NOT put back afterwards.
pub async fn apply_runtime(st: &Shared, base: &str, ctx: Option<u32>, template: Option<&str>) -> Result<(), Response> {
    let wanted = |cur: &Settings| {
        let mut new = cur.clone();
        if let Some(c) = ctx.filter(|_| !crate::ollama_delete::plant(14)) {
            new.ctx_size = c;
        }
        if let Some(t) = template.filter(|_| !crate::ollama_delete::plant(15)) {
            new.chat_template = t.to_string();
        }
        new
    };
    {
        let cur = st.settings.read().await;
        let new = wanted(&*cur);
        if new.ctx_size == cur.ctx_size && new.chat_template == cur.chat_template {
            return Ok(());
        }
    }
    // exclusive: waits for the requests in flight, and no new one starts during the restart
    let w = gate(st).rw.clone().write_owned().await;
    let cur = st.settings.read().await.clone();
    let new = wanted(&cur).sanitize().map_err(|e| SwapErr::Load(e).response())?;
    if new.ctx_size == cur.ctx_size && new.chat_template == cur.chat_template {
        return Ok(()); // another request did it while this one waited
    }
    let same_model = matches!(resolve(&st.paths, &cur, Some(base)), Ok(Resolved::Current));
    let running = {
        let s = st.engines.get(&crate::fallback::active_kind(&st.engines, &cur.engine_kind, &cur)).status().await.state;
        matches!(s, "ready" | "starting" | "sleeping")
    };
    if !(same_model && running) || crate::ollama_delete::plant(16) {
        // nothing runs with the old values: the next load reads the new ones
        put(st, &new).await;
        return Ok(());
    }
    // the same steps as a swap, for the model that is already loaded; its own task, so a client that gives up does not leave the engine half started
    let st2 = st.clone();
    let done = tokio::spawn(async move {
        crate::resident::unload_all(&st2).await;
        st2.engines.llama.stop().await;
        st2.engines.native.stop().await;
        put(&st2, &new).await;
        let loaded = match crate::fallback::start(&st2.engines, &st2.paths, &new).await {
            Ok(()) => crate::fallback::wait_ready(&st2.engines, &st2.paths, &new, LOAD_LIMIT).await,
            Err(e) => Err(e),
        };
        let Err(e) = loaded else { return Ok(()) };
        st2.engines.llama.stop().await;
        st2.engines.native.stop().await;
        crate::fallback::clear(&st2.engines);
        put(&st2, &cur).await;
        if cur.has_model() && crate::fallback::start(&st2.engines, &st2.paths, &cur).await.is_ok() {
            let _ = crate::fallback::wait_ready(&st2.engines, &st2.paths, &cur, LOAD_LIMIT).await;
        }
        Err(SwapErr::Load(e))
    });
    let r = done.await;
    drop(w);
    match r {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(e.response()),
        Err(_) => Err(SwapErr::Load("internal failure".into()).response()),
    }
}

#[cfg(test)]
#[path = "v1_swap_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "v1_swap_fb_tests.rs"]
mod fb_tests;

#[cfg(test)]
#[path = "buriti_alias_tests.rs"]
mod buriti_alias_tests;
