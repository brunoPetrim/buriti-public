//! HTTP routes of the guided flow "teach a small model" (A55-TEACH): the parts that are NOT already routes of the data step (`api.rs`), the
//! LoRA trainer (`lora_train_api.rs`) or the comparison. The guided card of the Customize screen (`web/teach.js`) calls the old routes for
//! the data (`/api/compare/distill/start` with `source: "tasks"`), the memory verdict and the training (`/api/lora/*`), and these for the rest.
//! Every route is LOOPBACK OWNER ONLY (they sit under `/api/compare`, a prefix the network gate already lists as owner only, and each
//! handler also asks `owner_only`).
//!
//! - `POST /api/compare/distill/dataset`          `{file}` the JSONL file of the data step -> the data set held in memory for `/api/lora/estimate`
//!   and `/api/lora/train/start` (`{data_id, examples, train, valid}`): the training screen's own data format, no copy of the trainer
//! - `POST /api/compare/distill/render`           `{student, file, ctx?}` the FIRST example rendered with the student's chat template: text, token
//!   ids, counted positions, what became of the think block (`native/lora_teach.rs`)
//! - `POST /api/compare/distill/heldout/preview`  `{file}` how many held-out questions have an expected answer
//! - `POST /api/compare/distill/heldout/start`    `{model, file, adapter_id?, max_tokens?}` ONE at a time; asks the questions with the model as it
//!   is, then (with an adapter) with the adapter active; puts the adapters and the model back afterwards
//! - `GET  /api/compare/distill/heldout/job`      the state of the last held-out comparison (`{"run": null}` if none)
//! - `POST /api/compare/distill/heldout/cancel`   stops it
//!
//! Not covered by a test that starts the server: these handlers are thin wrappers around the pure functions below and in `heldout.rs`,
//! which the unit tests cover with fake backends (`teach_tests.rs`).

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use async_trait::async_trait;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    filter::{self, plant, Rules, Tasks},
    heldout::{self, Heldout, View as HView, DEFAULT_HELD_TOKENS},
    read_prompt_file, MAX_TOKENS_LIMIT,
};
use crate::{
    compare::{
        api::{owner_only, RealBackend},
        Answer, Backend, Params as AskParams, ANSWER_TIMEOUT, LOAD_TIMEOUT,
    },
    errcode::coded,
    lora_data::{self, Caps},
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/compare/distill/dataset", post(dataset))
        .route("/compare/distill/render", post(render))
        .route("/compare/distill/heldout/preview", post(held_preview))
        .route("/compare/distill/heldout/start", post(held_start))
        .route("/compare/distill/heldout/job", get(held_job))
        .route("/compare/distill/heldout/cancel", post(held_cancel))
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_distill_busy" | "err_distill_busy_other" | "err_engine_not_ready") => StatusCode::CONFLICT,
        _ => StatusCode::BAD_REQUEST,
    }
}

fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

/// Folders the program owns: nothing is read from there.
fn deny_list(st: &Shared) -> Vec<PathBuf> {
    vec![st.paths.home.canonicalize().unwrap_or_else(|_| st.paths.home.clone())]
}

/// The installed chat models plus the loaded one (which may have been chosen by path).
fn offered(st: &Shared, loaded: Option<&str>) -> Vec<String> {
    let mut v = crate::v1_swap::installed_ids(&st.paths);
    if let Some(l) = loaded {
        if !v.iter().any(|x| x == l) {
            v.push(l.to_string());
            v.sort();
        }
    }
    v
}

// ------------------------------------------------------------------------------------------------ the filter request (used by api.rs)

/// The filter options of a start request (all optional; a request with none and a plain source runs the plain data step).
#[derive(Deserialize, Default, Clone, Debug)]
pub struct FilterBody {
    #[serde(default)]
    pub min_chars: Option<usize>,
    #[serde(default)]
    pub max_chars: Option<usize>,
    #[serde(default)]
    pub require_think: bool,
    #[serde(default)]
    pub keep_think: bool,
    #[serde(default)]
    pub check_expected: bool,
}

/// The rules of a request, checked. `tasks` = the task file when the source is one (the expected-answer rule needs at least one expected answer).
pub fn rules_of(f: &FilterBody, tasks: Option<&Tasks>) -> Result<Rules, String> {
    let r = Rules {
        min_chars: f.min_chars.unwrap_or(filter::DEFAULT_MIN_CHARS),
        max_chars: f.max_chars.unwrap_or(filter::DEFAULT_MAX_CHARS).min(filter::MAX_CHARS_LIMIT),
        require_think: f.require_think,
        keep_think: f.keep_think,
        check_expected: f.check_expected,
    };
    if r.min_chars > r.max_chars && !plant(17) {
        return Err(coded("err_teach_bounds", &[], "The shortest answer is longer than the longest one allowed. Change the two limits."));
    }
    if r.check_expected && tasks.map_or(true, |t| t.with_expected == 0) && !plant(16) {
        return Err(coded("err_teach_no_expected", &[], "The expected-answer rule needs a task file with an expected answer on each line (prompt, a tab, the answer)."));
    }
    Ok(r)
}

/// Reads a task file (TSV: prompt, tab, expected answer) with the same care as a prompt file; `seed` = a seeded sample when the file is
/// longer than `max`.
pub async fn read_tasks(st: &Shared, file: &str, max: usize, seed: Option<u64>) -> Result<Tasks, ApiErr> {
    if file.trim().is_empty() {
        return Err(fail(coded("err_distill_no_file", &[], "Choose the file with the prompts.")));
    }
    let path = PathBuf::from(file.trim());
    let deny = deny_list(st);
    let text = tokio::task::spawn_blocking(move || read_prompt_file(&path, &deny)).await.map_err(err500)?.map_err(fail)?;
    Ok(filter::parse_tasks(&text, max, seed))
}

// ------------------------------------------------------------------------------------------------ the first example

/// The first example of a JSONL text (the file of the data step).
pub fn first_example_of(text: &str) -> Result<lora_data::Example, String> {
    let parsed = lora_data::parse("jsonl", text, &Caps::default()).map_err(data_err)?;
    let pick = if plant(18) { parsed.examples.into_iter().last() } else { parsed.examples.into_iter().next() };
    pick.ok_or_else(|| coded("err_teach_no_example", &[], "The file has no usable example (each line needs a question and an answer)."))
}

fn data_err(e: lora_data::DataError) -> String {
    let args: Vec<&str> = e.args.iter().map(String::as_str).collect();
    coded(e.code, &args, e.en.clone())
}

fn base_name(p: &str) -> String {
    p.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(p).chars().take(80).collect()
}

#[derive(Deserialize)]
struct DataBody {
    #[serde(default)]
    file: String,
}

async fn dataset(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<DataBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if b.file.trim().is_empty() {
        return Err(fail(coded("err_distill_no_file", &[], "Choose the file with the prompts.")));
    }
    let path = PathBuf::from(b.file.trim());
    let deny = deny_list(&st);
    let text = tokio::task::spawn_blocking(move || read_prompt_file(&path, &deny)).await.map_err(err500)?.map_err(fail)?;
    let parsed = tokio::task::spawn_blocking(move || lora_data::parse("jsonl", &text, &Caps::default())).await.map_err(err500)?.map_err(|e| fail(data_err(e)))?;
    let n = parsed.examples.len();
    let valid = lora_data::valid_count(n);
    let id = crate::lora_job::new_id();
    crate::lora_job::store_dataset(
        st.port,
        crate::lora_job::Dataset { id: id.clone(), name: base_name(&b.file), kind: "jsonl".to_string(), examples: parsed.examples, warnings: parsed.warnings, chars: parsed.chars },
    );
    Ok(Json(json!({ "data_id": id, "examples": n, "train": n - valid, "valid": valid })))
}

#[derive(Deserialize)]
struct RenderBody {
    #[serde(default)]
    student: String,
    #[serde(default)]
    file: String,
    #[serde(default)]
    ctx: Option<usize>,
}

/// The path of an installed model by its file name (the same rule as the trainer's own).
fn student_path(st: &Shared, name: &str) -> Result<PathBuf, String> {
    let name = name.trim();
    let listed = crate::v1_swap::installed_ids(&st.paths);
    if name.is_empty() || !name.to_ascii_lowercase().ends_with(".gguf") || !listed.iter().any(|m| m == name) {
        return Err(coded("err_lora_model_missing", &[name], format!("The model {name} is not installed.")));
    }
    Ok(st.paths.models.join(name))
}

async fn render(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RenderBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let path = student_path(&st, &b.student).map_err(fail)?;
    if b.file.trim().is_empty() {
        return Err(fail(coded("err_distill_no_file", &[], "Choose the file with the prompts.")));
    }
    let file = PathBuf::from(b.file.trim());
    let deny = deny_list(&st);
    let ctx = b.ctx.unwrap_or(512).clamp(64, 4096);
    let r = tokio::task::spawn_blocking(move || {
        let text = read_prompt_file(&file, &deny)?;
        let ex = first_example_of(&text)?;
        crate::native::lora_p0::lora_p1::lora_train::lora_teach::render_first(&path, &ex, ctx)
    })
    .await
    .map_err(err500)?
    .map_err(fail)?;
    Ok(Json(serde_json::to_value(&r).unwrap_or(Value::Null)))
}

// ------------------------------------------------------------------------------------------------ the held-out comparison

struct HActive {
    view: Arc<Mutex<HView>>,
    cancel: Arc<AtomicBool>,
    running: AtomicBool,
}

static HACTIVE: Mutex<Option<Arc<HActive>>> = Mutex::new(None);

fn held_active() -> Option<Arc<HActive>> {
    HACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

struct HGuard(Arc<HActive>);

impl Drop for HGuard {
    fn drop(&mut self) {
        self.0.running.store(false, Ordering::SeqCst);
    }
}

fn held_busy(a: &HActive) -> bool {
    a.running.load(Ordering::SeqCst) && matches!(a.view.lock().unwrap_or_else(|e| e.into_inner()).status, "running" | "restoring")
}

/// A held-out comparison is going on (`distill::api::any_running` includes it, and the other jobs already ask that).
pub fn heldout_running() -> bool {
    held_active().is_some_and(|a| held_busy(&a))
}

fn held_json(a: &HActive) -> Value {
    let v = a.view.lock().unwrap_or_else(|e| e.into_inner());
    json!({ "run": serde_json::to_value(&*v).unwrap_or(Value::Null) })
}

/// The first of the settings' adapters that the trainer made (the ones the Customize screen's "Use" button writes), if any.
async fn current_trained(st: &Shared) -> Option<String> {
    let dir = crate::lora_job::adapters_dir(&st.paths.home);
    let paths: Vec<String> = st.settings.read().await.lora.iter().map(|e| e.path.clone()).collect();
    let found = paths.into_iter().find(|p| std::path::Path::new(p).starts_with(&dir));
    found
}

/// The real backend with the trained adapter switched to `adapter` (None = no trained adapter) before the first answer.
struct AdapterBackend {
    inner: RealBackend,
    st: Shared,
    adapter: Option<String>,
    applied: tokio::sync::Mutex<bool>,
}

impl AdapterBackend {
    fn new(st: &Shared, adapter: Option<String>) -> AdapterBackend {
        AdapterBackend { inner: RealBackend { st: st.clone(), thinking: false }, st: st.clone(), adapter, applied: tokio::sync::Mutex::new(false) }
    }
}

#[async_trait]
impl Backend for AdapterBackend {
    async fn loaded(&self) -> Option<String> {
        self.inner.loaded().await
    }

    async fn answer(&self, model: &str, p: &AskParams, cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String> {
        {
            let mut done = self.applied.lock().await;
            if !*done {
                // the settings already hold what is wanted: nothing is changed (a change restarts the engine)
                if current_trained(&self.st).await != self.adapter {
                    crate::lora_train_api::set_active(&self.st, self.adapter.clone()).await.map_err(|(_, e)| e)?;
                }
                *done = true;
            }
        }
        self.inner.answer(model, p, cancel, on_loaded).await
    }

    async fn restore(&self, model: &str) -> Result<(), String> {
        self.inner.restore(model).await
    }
}

#[derive(Deserialize)]
struct HeldFileBody {
    #[serde(default)]
    file: String,
}

async fn read_heldout(st: &Shared, file: &str) -> Result<Heldout, ApiErr> {
    if file.trim().is_empty() {
        return Err(fail(coded("err_distill_no_file", &[], "Choose the file with the prompts.")));
    }
    let path = PathBuf::from(file.trim());
    let deny = deny_list(st);
    let text = tokio::task::spawn_blocking(move || read_prompt_file(&path, &deny)).await.map_err(err500)?.map_err(fail)?;
    Ok(heldout::parse_heldout(&text))
}

async fn held_preview(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<HeldFileBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let h = read_heldout(&st, &b.file).await?;
    let sample: Vec<String> = h.items.iter().take(3).map(|(p, _)| p.chars().take(200).collect()).collect();
    Ok(Json(json!({ "prompts": h.items.len(), "no_expected": h.no_expected, "skipped_long": h.skipped_long, "skipped_dupes": h.skipped_dupes, "capped": h.capped, "max": heldout::MAX_HELDOUT, "sample": sample })))
}

#[derive(Deserialize)]
struct HeldStartBody {
    #[serde(default)]
    model: String,
    #[serde(default)]
    file: String,
    #[serde(default)]
    adapter_id: Option<String>,
    #[serde(default)]
    max_tokens: Option<u32>,
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_distill_busy", &[], "A training-data job is already running. Wait for it to finish or cancel it."))
}

fn busy_other() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_distill_busy_other", &[], "The computer is busy with another job (a chat answer, a picture, a video, a comparison, a recipe or a training). Wait until it ends, then try again."))
}

async fn held_start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<HeldStartBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if super::api::any_running() {
        return Err(busy());
    }
    if crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) {
        return Err(busy_other());
    }
    let backend = RealBackend { st: st.clone(), thinking: false };
    let loaded = backend.loaded().await;
    let (st2, l2) = (st.clone(), loaded.clone());
    let installed = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(err500)?;
    let model = b.model.trim().to_string();
    if model.is_empty() {
        return Err(fail(coded("err_distill_pick", &[], "Choose the model that will write the answers.")));
    }
    if !installed.iter().any(|i| *i == model) {
        return Err(fail(coded("err_distill_model", &[model.as_str()], format!("The model {model} is not installed."))));
    }
    let h = read_heldout(&st, &b.file).await?;
    if h.items.is_empty() {
        return Err(fail(coded("err_teach_no_heldout", &[], "The held-out file has no question with an expected answer (prompt, a tab, the answer).")));
    }
    // the adapter must exist and belong to this model
    let adapter: Option<String> = match b.adapter_id.as_deref().map(str::trim).filter(|i| !i.is_empty()) {
        None => None,
        Some(id) => {
            let file = crate::lora_job::adapter_file(&st.paths.home, id).ok_or_else(|| fail(coded("err_lora_adapter_missing", &[], "That adapter does not exist.")))?;
            let meta = crate::lora_job::adapter_meta(&st.paths.home, id).unwrap_or(Value::Null);
            if meta["base_name"].as_str() != Some(model.as_str()) {
                return Err(fail(coded("err_teach_adapter_base", &[], "This adapter was trained on another model. Choose the model it was trained on.")));
            }
            Some(crate::lora_train_api::path_str(&file))
        }
    };
    let prev_adapter = current_trained(&st).await;
    let view = Arc::new(Mutex::new(HView::new(&model, adapter.clone(), &h)));
    let cancel = Arc::new(AtomicBool::new(false));
    let a = Arc::new(HActive { view: view.clone(), cancel: cancel.clone(), running: AtomicBool::new(true) });
    {
        let mut slot = HACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|x| held_busy(x)) {
            return Err(busy());
        }
        *slot = Some(a.clone());
    }
    let first = held_json(&a);
    let params = heldout::Params { model, items: h.items, max_tokens: b.max_tokens.unwrap_or(DEFAULT_HELD_TOKENS).clamp(16, MAX_TOKENS_LIMIT), answer_timeout: ANSWER_TIMEOUT, load_timeout: LOAD_TIMEOUT };
    tokio::spawn(crate::runlog::scoped_route("distill", async move {
        let _guard = HGuard(a);
        let before = AdapterBackend::new(&st, None);
        let after = adapter.map(|p| AdapterBackend::new(&st, Some(p)));
        let fin = heldout::run(&params, &view, &cancel, &before, after.as_ref().map(|x| x as &dyn Backend)).await;
        edit_status(&view, "restoring");
        // put back what the person had: the trained adapter that was in use, then the model that was loaded
        let mut restore_err: Option<String> = None;
        if current_trained(&st).await != prev_adapter {
            if let Err((_, e)) = crate::lora_train_api::set_active(&st, prev_adapter).await {
                restore_err = Some(e);
            }
        }
        if let Some(m) = loaded {
            if let Err(e) = before.restore(&m).await {
                restore_err = restore_err.or(Some(e));
            }
        }
        heldout::finish(&view, fin, restore_err);
    }));
    Ok(Json(first))
}

fn edit_status(view: &Mutex<HView>, s: &'static str) {
    view.lock().unwrap_or_else(|e| e.into_inner()).status = s;
}

async fn held_job(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(match held_active() {
        Some(a) => held_json(&a),
        None => json!({ "run": null }),
    }))
}

async fn held_cancel(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    match held_active() {
        Some(a) => {
            if held_busy(&a) {
                a.cancel.store(true, Ordering::SeqCst);
            }
            Ok(Json(held_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}
