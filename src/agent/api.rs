//! HTTP routes of the agent (A64). Behind the session token and the loopback `Host` check like the rest of `/api`, and for the OWNER of this computer
//! only: a device of the private network is refused by the gate (`lan::ROUTE_CLASSES`) and again here.
//!
//! - `GET  /api/agent`            the limits, their defaults and the external tools that are on
//! - `GET  /api/agent/run`        the state of the last run (`{"run": null}` if none), polled by the screen
//! - `POST /api/agent/run`        starts one (only ever because of a press; nothing schedules it); ONE run at a time
//! - `POST /api/agent/run/stop`
//! - `POST /api/agent/run/answer` Allow or Refuse for ONE call: `{call, allow}`
//! - `GET  /api/agent/log`        the whole log of the last run as text
//! - `/api/agent/trial`: the fixed small tasks (`trial_api.rs`)
//!
//! The list of tools of a run comes from the ticks of its request; nothing is remembered as "always allowed".

use std::{
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use axum::{
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{files::Folder, model::EngineModel, plant, toolbox, Board, Limits, RunGuard, Toolbox};
use crate::{errcode::coded, server::Shared};

pub(super) type ApiErr = (StatusCode, String);

/// The last run of this process (kept until the next one, for the log).
static LAST: Mutex<Option<Arc<Board>>> = Mutex::new(None);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/agent", get(state))
        .route("/agent/run", get(run_state).post(run_start))
        .route("/agent/run/stop", post(run_stop))
        .route("/agent/run/answer", post(run_answer))
        .route("/agent/log", get(run_log))
        .merge(super::trial_api::routes())
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_agent_busy" | "err_agent_machine_busy" | "err_engine_not_ready" | "err_agent_no_question") => StatusCode::CONFLICT,
        Some("err_agent_owner") => StatusCode::FORBIDDEN,
        _ => StatusCode::BAD_REQUEST,
    }
}
pub(super) fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

/// The agent belongs to the person at this computer: a request that came through the network gate is refused.
pub(super) fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(16) {
        return Err(fail(coded("err_agent_owner", &[], "The agent can only be used on the computer that runs Buriti.")));
    }
    Ok(())
}

pub(super) fn last() -> Option<Arc<Board>> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub(super) fn busy() -> String {
    coded("err_agent_busy", &[], "The agent is already working. Wait for it to finish or stop it.")
}

async fn state(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let tools: Vec<Value> = crate::mcp::enabled_tools(&st)
        .await
        .into_iter()
        .filter(|t| t.permission != crate::mcp::Permission::Off)
        .map(|t| json!({ "id": format!("{}/{}", t.server, t.name), "server": t.server_name, "name": t.name, "description": t.description, "asks": t.permission != crate::mcp::Permission::Always }))
        .collect();
    Ok(Json(json!({
        "steps": { "default": super::DEFAULT_STEPS, "min": 2, "max": super::MAX_STEPS },
        "minutes": { "default": super::DEFAULT_MINUTES, "min": 1, "max": super::MAX_MINUTES },
        "tokens": { "default": super::DEFAULT_TOKENS, "min": 500, "max": super::MAX_TOKENS },
        "tool_chars": { "default": super::DEFAULT_TOOL_CHARS, "min": 500, "max": super::MAX_TOOL_CHARS },
        "goal_chars": super::MAX_GOAL_CHARS,
        "external": tools,
    })))
}

async fn run_state(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(json!({ "run": last().map(|b| b.view()) })))
}

/// The ticks. Everything that is missing is OFF.
#[derive(Deserialize, Default)]
#[serde(default)]
struct Ticks {
    search: bool,
    index: String,
    sheet: bool,
    sheet_file: String,
    program: bool,
    read: bool,
    write: bool,
    folder: String,
    external: Vec<String>,
}

#[derive(Deserialize)]
struct RunBody {
    goal: String,
    #[serde(default)]
    tools: Ticks,
    steps: Option<usize>,
    minutes: Option<u64>,
    tokens: Option<u64>,
    tool_chars: Option<usize>,
    #[serde(default)]
    review: bool,
}

/// Another job of this computer uses or moves the loaded model.
pub(super) fn machine_busy(st: &Shared) -> Result<(), String> {
    if crate::recipes::api::any_running() || crate::compare::api::any_running() || crate::distill::api::any_running() || crate::lora_job::is_busy(st.port) {
        return Err(coded("err_agent_machine_busy", &[], "This computer is busy with a recipe, a comparison or a training. Wait for it to finish before you start the agent."));
    }
    Ok(())
}

/// Checks the ticks and opens what they name.
async fn build(st: &Shared, t: Ticks, tokens: Arc<AtomicU64>) -> Result<toolbox::Real, String> {
    let deny = vec![st.paths.home.clone(), st.paths.key_file(), st.paths.api_key_file()];
    let index = t.search.then(|| t.index.trim().to_string());
    if index.as_deref() == Some("") {
        return Err(coded("err_agent_need_index", &[], "Choose the documents to search, or untick this tool."));
    }
    let table = if t.sheet {
        let file = t.sheet_file.trim().to_string();
        if file.is_empty() {
            return Err(coded("err_agent_need_sheet", &[], "Choose the spreadsheet file, or untick this tool."));
        }
        let deny = deny.clone();
        let opened = tokio::task::spawn_blocking(move || {
            let deny: Vec<_> = deny.into_iter().map(|d| d.canonicalize().unwrap_or(d)).collect();
            let (bytes, name) = crate::recipes::api::read_table_file(Path::new(&file), &deny)?;
            crate::sheets::child::open_isolated(&bytes, &name, None, None)
        });
        Some(Arc::new(opened.await.unwrap_or_else(|_| Err("internal failure".into()))?))
    } else {
        None
    };
    let folder = if t.read || t.write {
        let path = t.folder.trim().to_string();
        if path.is_empty() {
            return Err(coded("err_agent_need_folder", &[], "Choose the folder, or untick reading and writing files."));
        }
        let f = tokio::task::spawn_blocking(move || Folder::open(&path, deny)).await.unwrap_or_else(|_| Err("internal failure".into()))?;
        Some(Arc::new(f))
    } else {
        None
    };
    let external = if t.external.is_empty() { Vec::new() } else { toolbox::picked(&t.external, crate::mcp::enabled_tools(st).await)? };
    let real = toolbox::Real {
        st: Some(st.clone()),
        model: Arc::new(EngineModel { st: st.clone() }),
        tokens,
        index,
        ask_table: table.is_some(),
        table,
        program: t.program,
        run_program: toolbox::run_in_child,
        folder,
        read: t.read,
        write: t.write,
        external,
    };
    if real.defs().is_empty() {
        return Err(coded("err_agent_no_tool", &[], "Tick at least one tool for the agent. For a plain question use the chat."));
    }
    Ok(real)
}

async fn run_start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let goal = b.goal.trim().to_string();
    if goal.is_empty() || goal.chars().count() > super::MAX_GOAL_CHARS {
        let n = super::MAX_GOAL_CHARS.to_string();
        return Err(fail(coded("err_agent_goal", &[&n], format!("Write a task of 1 to {n} characters."))));
    }
    if last().is_some_and(|b| b.alive()) || super::trial_api::is_running() {
        return Err(fail(busy()));
    }
    machine_busy(&st).map_err(fail)?;
    crate::sheets::api::ready_engine(&st).await.map_err(fail)?;
    let lim = Limits::from_request(b.steps, b.minutes, b.tokens, b.tool_chars);
    let tokens = Arc::new(AtomicU64::new(0));
    let tools = build(&st, b.tools, tokens.clone()).await.map_err(fail)?;
    let board = Arc::new(Board::new(&goal, lim.steps, tokens));
    {
        // two presses at once: the check and the entry are one step
        let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if l.as_ref().is_some_and(|b| b.alive()) {
            return Err(fail(busy()));
        }
        *l = Some(board.clone());
    }
    let (shown, review) = (board.clone(), b.review);
    tokio::spawn(crate::runlog::scoped_route("agent", async move {
        let guard = RunGuard(board);
        let model = EngineModel { st };
        super::run(&goal, &model, &tools, &lim, review, &guard.0).await;
    }));
    Ok(Json(json!({ "run": shown.view() })))
}

async fn run_stop(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if let Some(b) = last() {
        b.stop.store(true, Ordering::SeqCst);
    }
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct AnswerBody {
    call: u64,
    allow: bool,
}

async fn run_answer(headers: HeaderMap, Json(b): Json<AnswerBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let run = last().ok_or_else(|| fail(coded("err_agent_no_question", &[], "This question is no longer open.")))?;
    run.answer(b.call, b.allow).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

async fn run_log(headers: HeaderMap) -> Result<Response, ApiErr> {
    owner_only(&headers)?;
    let text = last().map(|b| b.log_text()).unwrap_or_default();
    Ok(([(header::CONTENT_TYPE, "text/plain; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], text).into_response())
}
