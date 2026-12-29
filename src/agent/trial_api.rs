//! The routes of the fixed tasks (A70, `trial.rs`), for the owner of this computer only, like the agent itself. The page has no button for them: they serve
//! `tools/agent-trials.js`, which starts the program with one model after the other and keeps the numbers.
//!
//! - `GET  /api/agent/trial`      the tasks, and the state and results of the last trial
//! - `POST /api/agent/trial`      starts one on the loaded model: `{runs, tasks, minutes}` (how many times, which ones, minutes for each; all optional)
//! - `POST /api/agent/trial/stop`

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::Duration,
};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    api::{busy as agent_busy, fail, last, machine_busy, owner_only, ApiErr},
    model::EngineModel,
    trial::{self, plant70, Row, Task},
    Model,
};
use crate::server::Shared;

const MAX_RUNS: usize = 20;
const MINUTES: u64 = 6;

#[derive(Default)]
struct Inner {
    status: &'static str,
    model: String,
    rows: Vec<Row>,
    error: Option<String>,
}

struct Trial {
    stop: AtomicBool,
    runs: usize,
    total: usize,
    date: String,
    inner: Mutex<Inner>,
}

impl Trial {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn view(&self) -> Value {
        let i = self.lock();
        json!({
            "status": i.status, "model": i.model, "runs": self.runs, "done": i.rows.len(), "total": self.total, "error": i.error,
            "rows": i.rows, "summary": trial::summary(&i.rows, self.runs, &self.date),
        })
    }
}

/// A task that dies leaves the trial closed, not running for ever.
struct Guard(Arc<Trial>);
impl Drop for Guard {
    fn drop(&mut self) {
        let mut i = self.0.lock();
        if i.status == "running" {
            i.status = "failed";
            i.error = Some("internal failure".into());
        }
    }
}

/// The last trial of this process.
static TRIAL: Mutex<Option<Arc<Trial>>> = Mutex::new(None);

fn current() -> Option<Arc<Trial>> {
    TRIAL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// A trial uses the loaded model now: the agent waits.
pub(super) fn is_running() -> bool {
    current().is_some_and(|t| t.lock().status == "running") && !plant70(9)
}

pub(super) fn routes() -> Router<Shared> {
    Router::new().route("/agent/trial", get(state).post(start)).route("/agent/trial/stop", post(stop))
}

async fn state(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let tasks: Vec<Value> = trial::all().iter().map(|t| json!({ "id": t.id, "kind": t.kind, "goal": t.goal })).collect();
    Ok(Json(json!({ "set": trial::SET, "ctx": trial::CTX, "tasks": tasks, "mistakes": trial::MISTAKES, "trial": current().map(|t| t.view()) })))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Body {
    runs: Option<usize>,
    tasks: Vec<String>,
    minutes: Option<u64>,
}

fn scratch() -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!("buriti-tasks-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)))
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Body>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let mut tasks: Vec<&'static Task> = Vec::new();
    for id in &b.tasks {
        let Some(t) = trial::task(id) else { return Err((StatusCode::BAD_REQUEST, "unknown task".into())) };
        tasks.push(t);
    }
    if tasks.is_empty() {
        tasks = trial::all();
    }
    if last().is_some_and(|b| b.alive()) || is_running() {
        return Err(fail(agent_busy()));
    }
    machine_busy(&st).map_err(fail)?;
    crate::sheets::api::ready_engine(&st).await.map_err(fail)?;
    let runs = b.runs.unwrap_or(1).clamp(1, MAX_RUNS);
    let limit = Duration::from_secs(60 * b.minutes.unwrap_or(MINUTES).clamp(1, 60));
    let date = crate::helpme::report::utc_iso(crate::helpme::report::now_unix())[..10].to_string();
    let t = Arc::new(Trial { stop: AtomicBool::new(false), runs, total: runs * tasks.len(), date, inner: Mutex::new(Inner { status: "running", ..Default::default() }) });
    {
        // two requests at once: the check and the entry are one step
        let mut l = TRIAL.lock().unwrap_or_else(|e| e.into_inner());
        if l.as_ref().is_some_and(|t| t.lock().status == "running") {
            return Err(fail(agent_busy()));
        }
        *l = Some(t.clone());
    }
    let shown = t.clone();
    tokio::spawn(crate::runlog::scoped_route("agent", async move {
        let t = Guard(t);
        let model: Arc<dyn Model> = Arc::new(EngineModel { st });
        if let Ok(i) = model.info().await {
            t.0.lock().model = i.name;
        }
        let base = scratch();
        let (halt, put) = (t.0.clone(), t.0.clone());
        let stop = move || halt.stop.load(Ordering::SeqCst);
        let r = trial::run_all(model, &base, &tasks, runs, limit, &stop, &mut move |row| put.lock().rows.push(row)).await;
        let _ = std::fs::remove_dir_all(&base); // made for this trial
        let mut i = t.0.lock();
        match r {
            Err(e) => (i.status, i.error) = ("failed", Some(e)),
            Ok(()) => i.status = if t.0.stop.load(Ordering::SeqCst) { "stopped" } else { "done" },
        }
    }));
    Ok(Json(json!({ "trial": shown.view() })))
}

async fn stop(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if let Some(t) = current() {
        t.stop.store(true, Ordering::SeqCst);
    }
    Ok(Json(json!({ "ok": true })))
}
