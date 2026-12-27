//! HTTP routes of the recipes and the real generator (the loaded engine). All routes sit behind the session token and the loopback
//! `Host` check like the rest of `/api`, and they are LOOPBACK OWNER ONLY like `/api/lan*`: a device of the private network is refused
//! twice, by the gate (`lan::classify` lists `/api/recipes` as a management path) and here (the `x-buriti-remote` header that the gate
//! puts on every request that came from the network). A recipe reads files of this computer and writes files to it.
//!
//! - `GET    /api/recipes`                 the ready-made and the user's recipes, and the limits
//! - `PUT    /api/recipes/{id}`            create or replace a user recipe (body: the recipe)
//! - `DELETE /api/recipes/{id}`
//! - `POST   /api/recipes/run`             start one: `{recipe_id, input_text | input_file, out_dir?, overwrite?}`; ONE run at a time
//! - `GET    /api/recipes/run`             the state of the last run (`{"run": null}` if none), polled by the screen
//! - `POST   /api/recipes/run/cancel`      stops the run (also the model request that is in progress)
//! - `POST   /api/recipes/run/reveal`      shows the file that the run saved in the file manager (the page names no path)
//! - `POST   /api/recipes/import`          checks an exported recipe and returns it for a preview (nothing is saved)
//! - `GET/POST /api/recipes/schedules`, `.../schedules/switch`, `.../schedules/{id}/enable`, `DELETE .../schedules/{id}` (`schedule.rs`)
//! - `POST   /api/recipes/check`           what a run would use (models, licences, swaps, a rough load time) and what would stop it; same body as `run`
//! - `GET    /api/recipes/models`          the installed models the editor offers
//! - `POST   /api/recipes/run/answer`      the answer of the person to an `ask_person` step: `{text}`; the run goes on
//! - `GET    /api/recipes/run/media?step=` the picture or the recording of a step of the current run (no path is accepted)
//! - `POST   /api/recipes/run/resume`      continues a failed or cancelled run from the step that stopped (`out_dir?`, `overwrite?`, input)
//!
//! A recipe cannot be sent in the run request: only its id (the steps come from the store), so a page cannot run steps that the person
//! never saved. The text of a document is held in memory for the run and is never written to the recipe.

use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    extract::{DefaultBodyLimit, Path as UrlPath, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::Response,
    routing::{get, post, put},
    Json, Router,
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    check, each, plant, plant63,
    runner::{Budget, Env, Extra, FileReader, Generator, RunInput, RunView, Runner, CANCELLED, MAX_INPUT_CHARS, MAX_PIECES, MAX_STEP_CHARS},
    tools::{self, Tool, ToolOut},
    InputKind, Recipe, Step, Store, DEFAULT_EACH, MAX_DESC_CHARS, MAX_EACH, MAX_FILENAME_CHARS, MAX_PHOTOS, MAX_PROMPT_CHARS, MAX_RECIPES, MAX_STEPS, MAX_TITLE_CHARS, MAX_TOP, SAVE_EXTENSIONS,
};
use crate::{
    config::Settings,
    engine::{ByteStream, ChatMsg, ChatRequest, Engine, SamplingOpts},
    errcode::coded,
    search::walk,
    server::{active, Shared},
};

type ApiErr = (StatusCode, String);

/// The longest answer to an `ask_person` step (characters).
const MAX_ANSWER_CHARS: usize = 20_000;
/// The longest time of a scheduled run that moves models or runs another engine.
const SCHEDULED_LIMIT: Duration = Duration::from_secs(2 * 60 * 60);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/recipes", get(list))
        .route("/recipes/run", get(run_state).post(run_start).layer(DefaultBodyLimit::max(4 * 1024 * 1024)))
        .route("/recipes/run/cancel", post(run_cancel))
        .route("/recipes/run/reveal", post(run_reveal))
        .route("/recipes/run/answer", post(run_answer).layer(DefaultBodyLimit::max(256 * 1024)))
        .route("/recipes/run/media", get(run_media))
        .route("/recipes/check", post(check_run).layer(DefaultBodyLimit::max(4 * 1024 * 1024)))
        .route("/recipes/models", get(models))
        .route("/recipes/run/resume", post(run_resume).layer(DefaultBodyLimit::max(4 * 1024 * 1024)))
        .route("/recipes/{id}", put(save).delete(remove))
        .route("/recipes/import", post(import).layer(DefaultBodyLimit::max(256 * 1024)))
        .merge(super::schedule::routes())
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_recipe_not_found") => StatusCode::NOT_FOUND,
        Some("err_recipe_busy" | "err_engine_not_ready" | "err_recipe_waiting" | "err_recipe_machine_busy") => StatusCode::CONFLICT,
        Some("err_recipe_owner") => StatusCode::FORBIDDEN,
        Some("err_recipe_write") => StatusCode::INTERNAL_SERVER_ERROR,
        _ => StatusCode::BAD_REQUEST,
    }
}

pub(super) fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

/// The recipes belong to the person at this computer: a request that came through the network gate is refused.
pub fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(9) {
        return Err((StatusCode::FORBIDDEN, coded("err_recipe_owner", &[], "Recipes can only be used on the computer that runs Buriti.")));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the real generator

/// What one line of the answer stream carries.
#[derive(Debug, PartialEq)]
pub enum Piece {
    Text(String),
    Done,
    Skip,
}

/// One line of the event stream of the engine (`data: {json}`): the text of the answer (never the reasoning), the end, or an error.
pub fn sse_piece(line: &str) -> Result<Piece, String> {
    let Some(data) = line.strip_prefix("data:") else { return Ok(Piece::Skip) };
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(Piece::Done);
    }
    let Ok(v) = serde_json::from_str::<Value>(data) else { return Ok(Piece::Skip) };
    if let Some(e) = v.get("error") {
        let m = e["message"].as_str().or_else(|| e.as_str()).unwrap_or("the engine reported an error");
        return Err(crate::errcode::english(m));
    }
    let c = &v["choices"][0];
    let piece = c["delta"]["content"].as_str().or_else(|| c["text"].as_str()).unwrap_or("");
    Ok(if piece.is_empty() { Piece::Skip } else { Piece::Text(piece.to_string()) })
}

/// The engines of the program. A request is asked exactly like a chat message without history, under a lease of the model (`v1_swap`), so that a
/// request of an editor cannot change the model in the middle of an answer. The model of a step is loaded with the same swap as the `/v1` routes:
/// one model in memory, the one before leaves first, a load that fails puts the one before back.
pub struct EngineGen {
    st: Shared,
    /// the settings when the run (or its next part) started: a model chosen by its path has no name to load it by
    was: Settings,
    /// the model the next request goes to (none = whatever is loaded)
    name: Mutex<Option<String>>,
    think: AtomicBool,
    /// the last tool took the chat model out of the memory
    left: AtomicBool,
}

/// The message of a refused swap (`v1_swap::SwapErr::response`) as an error of the screen.
pub(super) async fn swap_error(resp: Response) -> String {
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap_or_default();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let msg = v["error"]["message"].as_str().unwrap_or("the model could not be loaded").to_string();
    coded("err_cmp_load", &[msg.as_str()], format!("The model could not be loaded: {msg}"))
}

/// `f`, given up when `cancel` is set (looked at every 200 ms).
async fn unless_cancelled<T>(cancel: &AtomicBool, f: impl std::future::Future<Output = T>) -> Result<T, String> {
    tokio::pin!(f);
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(CANCELLED.to_string());
        }
        if let Ok(r) = tokio::time::timeout(Duration::from_millis(200), &mut f).await {
            return Ok(r);
        }
    }
}

/// The text of an answer stream. Watches the cancel flag every 200 ms and, when it is set, returns at once: the stream is dropped, which stops the
/// generation (the same way the chat's Stop button does).
pub(super) async fn collect(mut s: ByteStream, cancel: &AtomicBool) -> Result<String, String> {
    let mut buf: Vec<u8> = vec![];
    let mut text = String::new();
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(CANCELLED.to_string());
        }
        match tokio::time::timeout(Duration::from_millis(200), s.next()).await {
            Err(_) => continue,
            Ok(None) => break,
            Ok(Some(Err(e))) => return Err(e.to_string()),
            Ok(Some(Ok(b))) => {
                buf.extend_from_slice(&b);
                while let Some(pos) = buf.iter().position(|&c| c == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    match sse_piece(String::from_utf8_lossy(&line).trim())? {
                        Piece::Text(t) => text.push_str(&t),
                        Piece::Done => return Ok(text),
                        Piece::Skip => {}
                    }
                    if text.chars().count() > MAX_STEP_CHARS {
                        return Ok(text);
                    }
                }
            }
        }
    }
    if !buf.is_empty() {
        if let Piece::Text(t) = sse_piece(String::from_utf8_lossy(&buf).trim())? {
            text.push_str(&t);
        }
    }
    Ok(text)
}

impl EngineGen {
    pub async fn new(st: &Shared) -> EngineGen {
        let was = st.settings.read().await.clone();
        EngineGen { st: st.clone(), name: Mutex::new(check::loaded_name(&was)), was, think: AtomicBool::new(false), left: AtomicBool::new(false) }
    }

    /// The model of the next request, loaded and held until the lease is dropped, and its engine, awake and ready.
    async fn ready(&self, cancel: &AtomicBool) -> Result<(crate::v1_swap::Lease, Arc<dyn Engine>), String> {
        let name = self.name.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let got = unless_cancelled(cancel, crate::v1_swap::acquire_single(&self.st, name.as_deref())).await?;
        let lease = match got {
            Ok(l) => l,
            Err(r) => return Err(swap_error(r).await),
        };
        let engine = active(&self.st).await;
        unless_cancelled(cancel, engine.wake()).await??;
        if engine.status().await.state == "starting" {
            let s = self.st.settings.read().await.clone();
            unless_cancelled(cancel, crate::fallback::wait_ready(&self.st.engines, &self.st.paths, &s, Duration::from_secs(15 * 60)))
                .await?
                .map_err(|e| coded("err_cmp_load", &[e.as_str()], format!("The model could not be loaded: {e}")))?;
        }
        // the engine that serves may have changed while it loaded (the fall back to llama.cpp)
        let engine = active(&self.st).await;
        if engine.status().await.state != "ready" {
            return Err(coded("err_engine_not_ready", &[], "The engine is not ready."));
        }
        Ok((lease, engine))
    }
}

#[async_trait]
impl Generator for EngineGen {
    async fn generate(&self, prompt: &str, temperature: f32, max_tokens: u32, cancel: &AtomicBool) -> Result<String, String> {
        let req = ChatRequest {
            messages: vec![ChatMsg { role: "user".into(), content: prompt.to_string() }],
            temperature: Some(temperature),
            max_tokens: Some(max_tokens),
            stop: vec![],
            sampling: SamplingOpts { enable_thinking: Some(self.think.load(Ordering::SeqCst)), ..Default::default() },
            images: vec![],
            audios: vec![],
            constraint: None,
        };
        let (_lease, engine) = self.ready(cancel).await?;
        collect(engine.chat(req).await?, cancel).await
    }

    async fn current_model(&self) -> Option<String> {
        check::loaded_name(&*self.st.settings.read().await)
    }

    async fn use_model(&self, name: &str, stop: &AtomicBool) -> Result<(), String> {
        let by_path = !self.was.model_path.is_empty() && check::loaded_name(&self.was).as_deref() == Some(name);
        if by_path {
            // a file outside the models folder: the swap by name does not know it
            unless_cancelled(stop, crate::v1_swap::put_back(&self.st, &self.was)).await?.map_err(|e| coded("err_cmp_load", &[e.as_str()], format!("The model could not be loaded: {e}")))?;
        }
        *self.name.lock().unwrap_or_else(|e| e.into_inner()) = Some(name.to_string());
        self.ready(stop).await.map(|_| ())
    }

    fn thinking(&self, on: bool) {
        self.think.store(on, Ordering::SeqCst);
    }

    fn left_memory(&self) -> bool {
        self.left.swap(false, Ordering::SeqCst)
    }

    async fn unload(&self) {
        tools::unload_chat(&self.st).await;
    }

    async fn tool(&self, call: Tool, stop: Arc<AtomicBool>) -> Result<ToolOut, String> {
        // the model that looks at a picture is the chat model of the step: held like for an answer
        let _held = match &call {
            Tool::Describe { .. } => Some(self.ready(&stop).await?),
            _ => None,
        };
        tools::run(&self.st, call, stop, &self.left).await
    }

    async fn sheet(&self, bytes: Vec<u8>, name: String, question: &str) -> Result<String, String> {
        // the file is read in a child process, like on the spreadsheet screen (A25-SHEETCHILD)
        let table = tokio::task::spawn_blocking(move || crate::sheets::child::open_isolated(&bytes, &name, None, None))
            .await
            .map_err(|_| coded("err_recipe_file", &["internal failure"], "The document could not be read: internal failure."))??;
        let (_lease, engine) = self.ready(&AtomicBool::new(false)).await?;
        let model = crate::sheets::api::EngineModel { engine };
        let a = crate::sheets::ask::ask(&table, question, &model, &crate::sheetq::RunLimits::default()).await?;
        Ok(sheet_text(&a))
    }

    async fn search(&self, index: &str, question: &str) -> Result<String, String> {
        crate::search::context_for(self.st.clone(), index.to_string(), question.to_string()).await
    }
}

/// A spreadsheet answer as text: the sentence, the query in plain words, the result rows (tab separated).
pub fn sheet_text(a: &crate::sheets::ask::Answer) -> String {
    let mut s = format!("{}\n\nQuery:\n{}\n\n", a.text, a.plain.join("\n"));
    if !a.warnings.is_empty() {
        s.push_str(&format!("Check this answer: {}.\n\n", a.warnings.join("; ")));
    }
    s.push_str(&a.columns.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join("\t"));
    for row in &a.rows {
        s.push('\n');
        s.push_str(&row.join("\t"));
    }
    s
}

// ------------------------------------------------------------------------------------------------ input files

/// The bytes of the spreadsheet the person picked: the same path rules as a document, .csv, .tsv, .txt or .xlsx, inside the size limit.
pub fn read_table_file(path: &Path, deny: &[PathBuf]) -> Result<(Vec<u8>, String), String> {
    let bad = |why: &str| coded("err_recipe_file", &[why], format!("The document could not be read: {why}."));
    crate::fsafe::local_abs_path(path)?; // NET-07
    if !path.is_absolute() || path.to_string_lossy().contains('\0') {
        return Err(bad("choose the full path of a document"));
    }
    let real = path.canonicalize().map_err(|_| bad("the file was not found"))?;
    if !super::plant26(9) && deny.iter().any(|d| real.starts_with(d)) {
        return Err(bad("this file is part of the program's own data"));
    }
    let name = real.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    if !["csv", "tsv", "txt", "xlsx"].contains(&ext.as_str()) {
        return Err(bad("this is not a spreadsheet (.csv, .tsv or .xlsx)"));
    }
    if !real.is_file() {
        return Err(bad("this is not a file"));
    }
    let max = crate::sheets::MAX_FILE_BYTES as u64;
    let file = std::fs::File::open(&real).map_err(|e| bad(&e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(max + 1).read_to_end(&mut bytes).map_err(|e| bad(&e.to_string()))?;
    if bytes.len() as u64 > max {
        return Err(bad("the file is too large"));
    }
    Ok((bytes, name))
}

/// The text of a document the person picked: an absolute path, a kind of file the program reads (text, code, PDF, DOCX), inside the
/// size limit of that kind, and not inside Buriti's own data. PDF and DOCX go to the isolated child processes (as for attachments).
pub fn read_input_file(path: &Path, deny: &[PathBuf]) -> Result<String, String> {
    let bad = |why: &str| coded("err_recipe_file", &[why], format!("The document could not be read: {why}."));
    crate::fsafe::local_abs_path(path)?; // NET-07
    if !path.is_absolute() || path.to_string_lossy().contains('\0') {
        return Err(bad("choose the full path of a document"));
    }
    let real = path.canonicalize().map_err(|_| bad("the file was not found"))?;
    if deny.iter().any(|d| real.starts_with(d)) {
        return Err(bad("this file is part of the program's own data"));
    }
    let name = real.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let Some(kind) = walk::kind_of(&name) else { return Err(bad("this kind of file is not read (text, code, PDF and Word documents are)")) };
    let meta = std::fs::metadata(&real).map_err(|_| bad("the file was not found"))?;
    if !meta.is_file() {
        return Err(bad("this is not a file"));
    }
    let max = kind.max_bytes();
    let file = std::fs::File::open(&real).map_err(|e| bad(&e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(max + 1).read_to_end(&mut bytes).map_err(|e| bad(&e.to_string()))?;
    if bytes.len() as u64 > max {
        return Err(bad("the file is too large"));
    }
    walk::extract_with(&bytes, kind, &walk::doc_via_child)
}

/// What the first step gets from the request: typed text or a file path, as the recipe allows.
pub fn pick_input(recipe: &Recipe, text: &str, file: &str) -> Result<RunInput, String> {
    let none = || coded("err_recipe_no_input", &[], "There is no text to work on: type a text or choose a document.");
    let kind = match recipe.steps.first() {
        Some(Step::Input { source, .. }) => *source,
        _ => InputKind::Any,
    };
    let has_text = !text.trim().is_empty();
    let has_file = !file.trim().is_empty();
    match kind {
        InputKind::Text if has_text => Ok(RunInput::Text(text.to_string())),
        InputKind::File | InputKind::Table | InputKind::Image | InputKind::Audio | InputKind::Folder if has_file => Ok(RunInput::File(PathBuf::from(file.trim()))),
        InputKind::Any if has_file => Ok(RunInput::File(PathBuf::from(file.trim()))),
        InputKind::Any if has_text => Ok(RunInput::Text(text.to_string())),
        _ => Err(none()),
    }
}

// ------------------------------------------------------------------------------------------------ the run in progress

struct Active {
    runner: tokio::sync::Mutex<Runner>,
    view: Arc<Mutex<RunView>>,
    cancel: Arc<AtomicBool>,
    running: AtomicBool,
    /// the schedule that started this run (none = the person did)
    schedule: Option<String>,
    home: PathBuf,
    port: u16,
    /// it moves models or runs another engine (`check::heavy`)
    heavy: bool,
    chat: bool,
}

static ACTIVE: Mutex<Option<Arc<Active>>> = Mutex::new(None);

fn active_run() -> Option<Arc<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

struct RunGuard(Arc<Active>);

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.0.running.store(false, Ordering::SeqCst);
    }
}

fn view_json(a: &Active) -> Value {
    let v = a.view.lock().unwrap_or_else(|e| e.into_inner());
    json!({ "run": serde_json::to_value(&*v).unwrap_or(Value::Null) })
}

/// A run counts as busy while its state says so; the `running` flag drops a moment after the final state is published.
fn is_busy(a: &Active) -> bool {
    a.running.load(Ordering::SeqCst) && a.view.lock().unwrap_or_else(|e| e.into_inner()).status == "running"
}

/// A recipe is running (the comparison of models refuses to start meanwhile: both move the loaded model).
pub fn any_running() -> bool {
    active_run().is_some_and(|a| is_busy(&a))
}

/// A recipe of the server on `port` moves models or runs an engine now: a picture, a speech or a video must not start on top of it.
pub fn blocks_media(port: u16) -> bool {
    !plant63(9) && active_run().is_some_and(|a| a.heavy && a.port == port && is_busy(&a))
}

/// Something heavy that is not a recipe runs on this computer.
fn machine_busy(st: &Shared) -> Result<(), ApiErr> {
    let busy = crate::compare::api::any_running()
        || crate::compare::images::any_running_on(st.port)
        || crate::compare::video::any_running_on(st.port)
        || crate::lora_job::is_busy(st.port)
        || crate::imagegen::api::is_busy(st.port)
        || crate::audiogen_api::is_busy(st.port)
        || crate::videogen::api::is_busy(st.port);
    if busy {
        return Err(fail(coded("err_recipe_machine_busy", &[], "Something else that uses much memory is running (a comparison, a picture, a video, a voice or a training). Wait until it ends and start the recipe again.")));
    }
    Ok(())
}

/// The state of the current run says that it waits for the answer of the person.
fn waits(a: &Active) -> bool {
    a.view.lock().unwrap_or_else(|e| e.into_inner()).status == "waiting"
}

/// Takes the `running` flag of a run that stopped. The task before may be just finishing: it gets a moment to hand the flag back.
async fn take(a: &Active) -> Result<(), ApiErr> {
    for k in 0..2 {
        if a.running.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            return Ok(());
        }
        if k == 0 && !is_busy(a) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        } else {
            break;
        }
    }
    Err(busy())
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_recipe_busy", &[], "A recipe is already running. Wait for it to finish or cancel it."))
}

fn spawn_run(a: Arc<Active>, gen: Arc<dyn Generator>, from: Option<usize>) {
    // the answers of the steps carry the source of the request (or `chat` for a scheduled run) and the route `recipe` in the run log
    tokio::spawn(crate::runlog::scoped_route("recipe", async move {
        let _guard = RunGuard(a.clone());
        let mut r = a.runner.lock().await;
        let from = from.unwrap_or_else(|| r.stopped_at());
        r.run(gen.as_ref(), from).await;
        if let Some(id) = &a.schedule {
            let v = a.view.lock().unwrap_or_else(|e| e.into_inner()).clone();
            super::schedule::note_result(&a.home, id, v.status, v.error.as_deref().unwrap_or(""));
        }
    }));
}

async fn ready_engine(st: &Shared) -> Result<(), ApiErr> {
    let engine = active(st).await;
    engine.wake().await.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if engine.status().await.state != "ready" {
        return Err((StatusCode::CONFLICT, coded("err_engine_not_ready", &[], "The engine is not ready.")));
    }
    Ok(())
}

/// Cancels the run in progress when a schedule started it (the off switch).
pub(super) fn cancel_scheduled() {
    if let Some(a) = active_run() {
        if a.schedule.is_some() && is_busy(&a) {
            a.cancel.store(true, Ordering::SeqCst);
        }
    }
}

/// Gives the `running` flag back (a resume takes it before it checks the rest).
fn release(a: &Active) {
    a.running.store(false, Ordering::SeqCst);
}

pub(super) fn deny_list(st: &Shared) -> Vec<PathBuf> {
    vec![st.paths.home.canonicalize().unwrap_or_else(|_| st.paths.home.clone())]
}

// ------------------------------------------------------------------------------------------------ handlers

fn recipe_json(r: &Recipe, builtin: bool) -> Value {
    let mut v = serde_json::to_value(r).unwrap_or(Value::Null);
    v["builtin"] = json!(builtin);
    v
}

async fn list(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let store = Store::new(&st.paths.home);
    let all = tokio::task::spawn_blocking(move || store.list()).await.map_err(err500)?;
    let items: Vec<Value> = all.iter().map(|(r, b)| recipe_json(r, *b)).collect();
    Ok(Json(json!({
        "recipes": items,
        "limits": {
            "max_steps": MAX_STEPS, "max_prompt": MAX_PROMPT_CHARS, "max_title": MAX_TITLE_CHARS, "max_desc": MAX_DESC_CHARS,
            "max_filename": MAX_FILENAME_CHARS, "extensions": SAVE_EXTENSIONS, "max_recipes": MAX_RECIPES,
            "max_input_chars": MAX_INPUT_CHARS, "max_pieces": MAX_PIECES,
            "max_each": MAX_EACH, "default_each": DEFAULT_EACH, "max_photos": MAX_PHOTOS, "max_top": MAX_TOP,
        },
    })))
}

async fn save(State(st): State<Shared>, headers: HeaderMap, UrlPath(id): UrlPath<String>, Json(r): Json<Recipe>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if r.id != id {
        return Err(fail(coded("err_recipe_invalid", &["the id does not match the address"], "This recipe cannot be used: the id does not match the address.")));
    }
    let store = Store::new(&st.paths.home);
    let r2 = r.clone();
    tokio::task::spawn_blocking(move || store.save(&r2)).await.map_err(err500)?.map_err(fail)?;
    Ok(Json(recipe_json(&r, false)))
}

async fn remove(State(st): State<Shared>, headers: HeaderMap, UrlPath(id): UrlPath<String>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let store = Store::new(&st.paths.home);
    let gone = id.clone();
    tokio::task::spawn_blocking(move || store.delete(&id)).await.map_err(err500)?.map_err(fail)?;
    super::schedule::forget_recipe(&st.paths.home, &gone);
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize, Default)]
pub(super) struct RunBody {
    pub(super) recipe_id: String,
    #[serde(default)]
    pub(super) input_text: String,
    #[serde(default)]
    pub(super) input_file: String,
    #[serde(default)]
    pub(super) out_dir: String,
    #[serde(default)]
    pub(super) overwrite: bool,
    #[serde(default)]
    pub(super) index_id: String,
}

#[derive(Deserialize)]
struct ImportBody {
    text: String,
}

async fn import(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<ImportBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let store = Store::new(&st.paths.home);
    let r: Recipe = tokio::task::spawn_blocking(move || {
        let taken: Vec<String> = store.list().into_iter().map(|(r, _)| r.id).collect();
        super::portable::import(&b.text, &taken)
    })
    .await
    .map_err(err500)?
    .map_err(fail)?;
    // what it would use on this computer, for the preview (nothing runs and nothing is downloaded)
    let plan = check::plan(&st, &r, None, deny_list(&st)).await.map_err(fail)?;
    Ok(Json(json!({ "recipe": r, "check": plan.to_json() })))
}

/// What a run would use and what would stop it. The input may still be missing.
async fn check_run(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let store = Store::new(&st.paths.home);
    let id = b.recipe_id.clone();
    let (recipe, _) = tokio::task::spawn_blocking(move || store.get(&id)).await.map_err(err500)?.map_err(fail)?;
    let input = pick_input(&recipe, &b.input_text, &b.input_file).ok();
    let plan = check::plan(&st, &recipe, input.as_ref(), deny_list(&st)).await.map_err(fail)?;
    Ok(Json(plan.to_json()))
}

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    check::offer(&st).await.map(Json).map_err(fail)
}

async fn run_start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    start_run(&st, b, None).await.map(Json)
}

/// Starts a run, for the person (`schedule` = none) or for the scheduler.
pub(super) async fn start_run(st: &Shared, b: RunBody, schedule: Option<String>) -> Result<Value, ApiErr> {
    if let Some(a) = active_run() {
        if is_busy(&a) {
            return Err(busy());
        }
        // the work of a run that waits for an answer is not thrown away by the next start (a scheduled one above all)
        if waits(&a) && !plant63(10) {
            return Err(fail(coded("err_recipe_waiting", &[], "A recipe waits for your answer. Answer it or cancel it before you start another one.")));
        }
    }
    if crate::distill::api::any_running() {
        // a training-data job holds a model of this computer (`src/distill/`)
        return Err((StatusCode::CONFLICT, coded("err_distill_busy", &[], "A training-data job is already running. Wait for it to finish or cancel it.")));
    }
    let store = Store::new(&st.paths.home);
    let id = b.recipe_id.clone();
    let (recipe, _) = tokio::task::spawn_blocking(move || store.get(&id)).await.map_err(err500)?.map_err(fail)?;
    let input = pick_input(&recipe, &b.input_text, &b.input_file).map_err(fail)?;
    let saves = recipe.steps.iter().any(|s| matches!(s, Step::Save { .. }));
    if saves && b.out_dir.trim().is_empty() {
        return Err(fail(coded("err_recipe_no_folder", &[], "Choose the folder where the result will be saved.")));
    }
    let index = (!b.index_id.trim().is_empty()).then(|| b.index_id.trim().to_string());
    if index.is_none() && recipe.steps.iter().any(|s| matches!(s, Step::Search { .. })) {
        return Err(fail(coded("err_recipe_no_index", &[], "Choose the document index to search.")));
    }
    if schedule.is_some() && super::schedule::asks_person(&recipe) {
        // the recipe was changed after it was scheduled
        return Err(fail(super::schedule::no_one_to_ask()));
    }
    let heavy = check::heavy(&recipe);
    if heavy {
        machine_busy(st)?;
    }
    let deny = deny_list(st);
    let plan = check::plan(st, &recipe, Some(&input), deny.clone()).await.map_err(fail)?;
    if let Some(p) = plan.problems.first() {
        return Err(fail(p.clone()));
    }
    // nobody is there to see a computer that runs out of memory: a scheduled run needs room to spare for every model
    if schedule.is_some() && heavy {
        if let Some(u) = plan.uses.iter().find(|u| u.verdict != "fits") {
            return Err(fail(coded("err_recipe_sched_memory", &[&u.title], format!("The scheduled run did not start: there is not enough free memory for {}.", u.title))));
        }
    }
    let (ctx, loaded) = {
        let s = st.settings.read().await;
        (s.ctx_size, check::loaded_name(&s))
    };
    // the loaded model must be ready when a step uses it; another model is loaded by its step
    if plan.uses.iter().any(|u| u.role == "chat" && (u.name.is_empty() || Some(&u.name) == loaded.as_ref())) {
        ready_engine(st).await?;
    }
    let chat = check::asks_chat(&recipe);
    let deny2 = deny.clone();
    let read_file: FileReader = Arc::new(move |p: &Path| read_input_file(p, &deny2));
    let out_dir = (!b.out_dir.trim().is_empty()).then(|| PathBuf::from(b.out_dir.trim()));
    let cancel = Arc::new(AtomicBool::new(false));
    let more = Extra { uses: plan.uses, warnings: plan.warnings, work: None, deadline: (schedule.is_some() && heavy).then_some(SCHEDULED_LIMIT) };
    let env = Env { input, out_dir, overwrite: b.overwrite, deny, read_file, index, stamp: true, more };
    let mut runner = Runner::new(recipe, Budget::from_ctx(ctx), env, cancel.clone());
    if heavy {
        // the plan took a moment: a run that started meanwhile keeps its folder
        if active_run().is_some_and(|x| is_busy(&x)) {
            return Err(busy());
        }
        // the pictures and recordings of the run before go away; this run gets its own folder
        let (home, id) = (st.paths.home.clone(), runner.run_id());
        let work = tokio::task::spawn_blocking(move || {
            each::clean_work(&home);
            each::new_work(&home, id)
        })
        .await
        .map_err(err500)?
        .map_err(fail)?;
        runner.env_mut().more.work = Some(work);
    }
    let gen = Arc::new(EngineGen::new(st).await);
    let a = Arc::new(Active {
        view: runner.view_handle(),
        runner: tokio::sync::Mutex::new(runner),
        cancel,
        running: AtomicBool::new(true),
        schedule,
        home: st.paths.home.clone(),
        port: st.port,
        heavy,
        chat,
    });
    {
        let mut slot = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        // two starts at the same moment: the second one loses
        if slot.as_ref().is_some_and(|x| is_busy(x)) {
            return Err(busy());
        }
        *slot = Some(a.clone());
    }
    let first = view_json(&a);
    spawn_run(a, gen, Some(0));
    Ok(first)
}

async fn run_state(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(match active_run() {
        Some(a) => view_json(&a),
        None => json!({ "run": null }),
    }))
}

async fn run_cancel(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    match active_run() {
        Some(a) => {
            if is_busy(&a) {
                a.cancel.store(true, Ordering::SeqCst);
            } else {
                // a run that waits for an answer has no task to stop
                let mut v = a.view.lock().unwrap_or_else(|e| e.into_inner());
                if v.status == "waiting" {
                    v.status = "cancelled";
                    v.question = None;
                    let at = v.current;
                    if let Some(s) = v.steps.get_mut(at) {
                        s.status = "pending";
                    }
                }
            }
            Ok(Json(view_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}

async fn run_reveal(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    // only the file that the current run wrote: the request carries no path
    let saved = active_run().and_then(|a| a.view.lock().unwrap_or_else(|e| e.into_inner()).saved.clone());
    let file = super::reveal_target(saved.as_deref()).map_err(fail)?;
    super::reveal(&file).map_err(|e| fail(coded("err_recipe_reveal", &[&e], format!("Could not open the folder: {e}"))))?;
    Ok(Json(json!({ "ok": true, "path": file })))
}

#[derive(Deserialize)]
struct AnswerBody {
    #[serde(default)]
    text: String,
}

/// The answer of the person: the run goes on with the step after the question.
async fn run_answer(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<AnswerBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let none = || fail(coded("err_recipe_no_run", &[], "There is no recipe run to continue."));
    let a = active_run().ok_or_else(none)?;
    if b.text.chars().count() > MAX_ANSWER_CHARS {
        return Err(fail(coded("err_recipe_input_big", &[&MAX_ANSWER_CHARS.to_string()], format!("The text is too long for a recipe (limit of {MAX_ANSWER_CHARS} characters)."))));
    }
    if !waits(&a) {
        return Err(if is_busy(&a) { busy() } else { none() });
    }
    if a.heavy {
        machine_busy(&st)?;
    }
    let gen = Arc::new(EngineGen::new(&st).await);
    take(&a).await?;
    let from = {
        let Ok(mut r) = a.runner.try_lock() else {
            release(&a);
            return Err(busy());
        };
        // cancelled in the meantime
        if !waits(&a) {
            release(&a);
            return Err(none());
        }
        let empty = b.text.trim().is_empty() && r.needs_answer();
        if empty || !r.answer(&b.text) {
            release(&a);
            return Err(if empty { fail(coded("err_recipe_no_input", &[], "There is no text to work on: type a text or choose a document.")) } else { none() });
        }
        r.stopped_at() + 1
    };
    a.cancel.store(false, Ordering::SeqCst);
    a.view.lock().unwrap_or_else(|e| e.into_inner()).status = "running";
    let first = view_json(&a);
    spawn_run(a, gen, Some(from));
    Ok(Json(first))
}

#[derive(Deserialize)]
struct MediaQuery {
    step: usize,
}

/// The picture or the recording of a step of the current run. The request names a step, never a path.
async fn run_media(headers: HeaderMap, Query(q): Query<MediaQuery>) -> Result<Response, ApiErr> {
    owner_only(&headers)?;
    let file = active_run().and_then(|a| a.view.lock().unwrap_or_else(|e| e.into_inner()).steps.get(q.step).and_then(|s| s.file.clone()));
    let gone = || (StatusCode::NOT_FOUND, coded("err_recipe_no_media", &[], "This picture or recording is no longer here."));
    let file = file.ok_or_else(gone)?;
    let mime = match super::types::ext_of(&file.to_string_lossy()).as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "wav" => "audio/wav",
        _ => return Err(gone()),
    };
    let bytes = tokio::task::spawn_blocking(move || std::fs::read(&file)).await.map_err(err500)?.map_err(|_| gone())?;
    Response::builder()
        .header(header::CONTENT_TYPE, mime)
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(axum::body::Body::from(bytes))
        .map_err(err500)
}

#[derive(Deserialize)]
struct ResumeBody {
    #[serde(default)]
    input_text: String,
    #[serde(default)]
    input_file: String,
    #[serde(default)]
    out_dir: String,
    #[serde(default)]
    overwrite: bool,
    #[serde(default)]
    index_id: String,
}

async fn run_resume(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<ResumeBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let Some(a) = active_run() else {
        return Err(fail(coded("err_recipe_no_run", &[], "There is no recipe run to continue.")));
    };
    if a.heavy {
        machine_busy(&st)?;
    }
    let gen = Arc::new(EngineGen::new(&st).await);
    take(&a).await?;
    let status = a.view.lock().unwrap_or_else(|e| e.into_inner()).status;
    if status != "failed" && status != "cancelled" {
        release(&a);
        return Err(fail(coded("err_recipe_no_run", &[], "There is no recipe run to continue.")));
    }
    // a recipe that moves models loads what each step needs by itself
    if a.chat && !a.heavy {
        if let Err(e) = ready_engine(&st).await {
            release(&a);
            return Err(e);
        }
    }
    {
        let Ok(mut r) = a.runner.try_lock() else {
            release(&a);
            return Err(busy());
        };
        if !b.out_dir.trim().is_empty() {
            r.env_mut().out_dir = Some(PathBuf::from(b.out_dir.trim()));
        }
        r.env_mut().overwrite = b.overwrite;
        if !b.index_id.trim().is_empty() {
            r.env_mut().index = Some(b.index_id.trim().to_string());
        }
        if !b.input_text.trim().is_empty() || !b.input_file.trim().is_empty() {
            match pick_input(r.recipe(), &b.input_text, &b.input_file) {
                Ok(i) => r.env_mut().input = i,
                Err(e) => {
                    release(&a);
                    return Err(fail(e));
                }
            }
        }
    }
    a.cancel.store(false, Ordering::SeqCst);
    let first = view_json(&a);
    a.view.lock().unwrap_or_else(|e| e.into_inner()).status = "running";
    spawn_run(a, gen, None);
    Ok(Json(first))
}
