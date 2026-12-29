//! "Help us": a battery of tests the user starts from the Help screen, run on the user's own computer from the installed program (no source,
//! no cargo), doing what `MACOS-TEST.md` / `LINUX-TEST.md` ask of a person: machine facts, the models the user has (or small ones they choose
//! to download) against the recorded goldens, the local API routes, optionally the GPU and the comparison with llama.cpp. The result is one
//! English report that the user copies or saves and posts in an issue; the program never sends it.
//!
//! Routes (all under `/api`, session token): `GET /helpme/plan`, `POST /helpme/start`, `GET /helpme/status`, `POST /helpme/stop`,
//! `GET /helpme/report?format=txt|json&download=1`, `POST /helpme/answer` (what only a person can see, `eyes.rs`). One job at a time; it runs on a Tokio task and never blocks the server.
//! Safety: the settings are changed IN MEMORY only (the saved file is never touched) and put back at the end, on a stop and on a failure; the
//! model the user had loaded is unloaded (and not loaded again); nothing the user had is deleted; a stop is honoured at every safe point;
//! GPU work happens in a child process, never in the server; the report is redacted at render time.

pub mod eyes;
pub mod golden;
mod golden_table;
pub mod job;
pub mod plan;
pub mod report;
pub mod run;
pub mod saved;
pub mod steps;
pub mod tool_step;
pub mod video_golden;

#[cfg(test)]
mod tests;

use axum::{
    extract::{Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    errcode::coded,
    report::Private,
    server::{active, Shared},
};
use job::{Job, Options};

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/helpme/plan", get(plan_handler))
        .route("/helpme/start", post(start_handler).layer(axum::extract::DefaultBodyLimit::max(64 * 1024)))
        .route("/helpme/status", get(status_handler))
        .route("/helpme/stop", post(stop_handler))
        .route("/helpme/report", get(report_handler))
        .route("/helpme/answer", post(answer_handler).layer(axum::extract::DefaultBodyLimit::max(16 * 1024)))
}

type ApiErr = (StatusCode, String);

/// What must never reach the report: the session token, the API key, the data and model folders, the user's folders and names.
pub async fn private_of(st: &Shared) -> Private {
    let key = st.api_key.read().await.clone();
    Private::from_env(vec![st.token.clone(), key], vec![st.paths.home.display().to_string(), st.paths.models.display().to_string(), std::env::temp_dir().display().to_string()])
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct PlanQuery {
    /// the language of the page
    lang: String,
}

async fn plan_handler(State(st): State<Shared>, Query(q): Query<PlanQuery>) -> Json<Value> {
    Json(plan::build(&st, &q.lang).await)
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StartBody {
    models: Vec<String>,
    download: Vec<String>,
    llama: bool,
    gpu: bool,
    /// installed MLX folders (`mlx/<folder>`)
    mlx: Vec<String>,
    /// catalog ids of MLX folders to download
    mlx_download: Vec<String>,
    /// the photo search model
    clip: bool,
    /// installed image models
    images: Vec<String>,
    /// installed video models (one tiny clip each; refused when the clip does not fit the memory)
    videos: Vec<String>,
    /// the step "fastest settings of this computer" (the page ticks it by default; absent = off)
    speed: bool,
    /// the small tasks with files (absent = off)
    tasks: bool,
    /// memory after unloading, load time, permissions, secure connections, speech (ticked by default on the page; absent = off)
    checks: bool,
    /// ids of `steps::bigger` (never ticked by default)
    bigger: Vec<String>,
    /// one small model of each kind that is not installed (`steps::bigger::to_add`)
    add: Vec<String>,
    /// delete every model this battery downloads (absent = they stay)
    delete_after: bool,
}

fn bad(status: StatusCode, code: &str, args: &[&str], en: &str) -> ApiErr {
    (status, coded(code, args, en))
}

/// Why a battery cannot start now: a job runs, an engine is loading, or a download/conversion is in progress.
pub async fn busy(st: &Shared) -> bool {
    if job::current(st.port).is_some_and(|j| j.is_active()) {
        return true;
    }
    if active(st).await.status().await.state == "starting" {
        return true;
    }
    st.downloads.list().iter().any(|p| p.state == "running")
}

async fn start_handler(State(st): State<Shared>, Json(b): Json<StartBody>) -> Result<Json<Value>, ApiErr> {
    if busy(&st).await {
        return Err(bad(StatusCode::CONFLICT, "err_hm_busy", &[], "Another task is running (this battery, a download, a conversion or a model that is loading). Wait until it ends, or stop it, and try again."));
    }
    let inst = plan::installed(&st).await;
    let mut models: Vec<String> = vec![];
    for id in b.models.iter().take(64) {
        match inst.iter().find(|i| &i.model.id == id) {
            Some(i) if !models.contains(&i.model.id) => models.push(i.model.id.clone()),
            Some(_) => {}
            None => return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60)))),
        }
    }
    let ram_mb = steps::machine::basic(&st).ram_mb;
    let mut download: Vec<String> = vec![];
    for id in b.download.iter().take(32) {
        let Some(e) = crate::catalog::find(id) else {
            return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60))));
        };
        if !plan::offerable(e, ram_mb) || crate::catalog::parts_for(e.id).is_some() {
            return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[e.id], &format!("Unknown model: {}.", e.id)));
        }
        if crate::catalog::is_installed(&st.paths.models, e) {
            // already there: it is tested as an installed model
            if let Some(i) = inst.iter().find(|i| i.model.name == e.file) {
                if !models.contains(&i.model.id) {
                    models.push(i.model.id.clone());
                }
            }
        } else if !download.contains(&e.id.to_string()) {
            download.push(e.id.to_string());
        }
    }
    // MLX folders: only where the gate lets them run (the plan lists none elsewhere, so an id here is "unknown" there)
    let mlx_inst = plan::mlx_installed(&st).await;
    let mut mlx: Vec<String> = vec![];
    for id in b.mlx.iter().take(32) {
        match mlx_inst.iter().find(|i| &i.id == id) {
            Some(i) if !mlx.contains(&i.id) => mlx.push(i.id.clone()),
            Some(_) => {}
            None => return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60)))),
        }
    }
    let mut mlx_download: Vec<String> = vec![];
    for id in b.mlx_download.iter().take(16) {
        let ok = mlx_ok(st.port) && crate::catalog_mlx::find(id).is_some_and(|e| e.total_size() <= plan::size_cap_bytes(ram_mb));
        let Some(e) = crate::catalog_mlx::find(id).filter(|_| ok) else {
            return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60))));
        };
        if crate::mlx_api::is_installed(&st.paths.models, e) {
            // already there: it is tested as an installed folder
            let folder_id = format!("mlx/{}", e.id);
            if mlx_inst.iter().any(|i| i.id == folder_id) && !mlx.contains(&folder_id) {
                mlx.push(folder_id);
            }
        } else if !mlx_download.contains(&e.id.to_string()) {
            mlx_download.push(e.id.to_string());
        }
    }
    let clip = b.clip;
    let mut images: Vec<String> = vec![];
    for id in b.images.iter().take(16) {
        let Some(e) = crate::imagegen::catalog::find(id).filter(|e| crate::imagegen::catalog::is_installed(&st.paths.models, e)) else {
            return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60))));
        };
        if !images.iter().any(|x| x == e.id) {
            images.push(e.id.to_string());
        }
    }
    if !images.is_empty() && crate::imagegen::api::is_busy(st.port) {
        return Err(bad(StatusCode::CONFLICT, "err_hm_busy", &[], "Another task is running (this battery, a download, a conversion or a model that is loading). Wait until it ends, or stop it, and try again."));
    }
    let videos = match steps::video::validate_ids(st.port, &st.paths.models, &b.videos) {
        Ok(v) => v,
        Err((code, args, en)) => {
            let a: Vec<&str> = args.iter().map(String::as_str).collect();
            return Err(bad(StatusCode::BAD_REQUEST, code, &a, &en));
        }
    };
    if !videos.is_empty() && (crate::videogen::api::is_busy(st.port) || crate::imagegen::api::is_busy(st.port)) {
        return Err(bad(StatusCode::CONFLICT, "err_hm_busy", &[], "Another task is running (this battery, a download, a conversion or a model that is loading). Wait until it ends, or stop it, and try again."));
    }
    let offered = if b.bigger.is_empty() { vec![] } else { steps::bigger::offered(&st).await };
    let mut bigger: Vec<String> = vec![];
    for id in b.bigger.iter().take(16) {
        if offered.iter().all(|o| &o.key != id) {
            return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60))));
        }
        if !bigger.contains(id) {
            bigger.push(id.clone());
        }
    }
    let mut add: Vec<String> = vec![];
    for id in b.add.iter().take(8) {
        if !steps::bigger::may_add(id) {
            return Err(bad(StatusCode::BAD_REQUEST, "err_hm_bad_model", &[&crate::helpme::steps::clip(id, 60)], &format!("Unknown model: {}.", crate::helpme::steps::clip(id, 60))));
        }
        if !add.contains(id) && !steps::bigger::is_there(&st, id) {
            add.push(id.clone());
        }
    }
    // the speed step alone is enough when a small installed model fits
    let speed_alone = b.speed && inst.iter().any(|i| i.fits != "nofit" && i.model.size / 1_048_576 <= steps::speed::MAX_MB);
    let extras = (clip && !steps::extra::plant(5)) || !images.is_empty() || !videos.is_empty() || !bigger.is_empty() || !add.is_empty() || speed_alone;
    if models.is_empty() && download.is_empty() && mlx.is_empty() && mlx_download.is_empty() && !extras && !plant(4) {
        return Err(bad(StatusCode::BAD_REQUEST, "err_hm_no_model", &[], "There is no model to test. Tick one of the small models to download, or install a model in the Models tab."));
    }
    // memory: every chosen installed model says "does not fit" and nothing is to be downloaded
    let nofit_mlx = |id: &String| mlx_inst.iter().find(|i| &i.id == id).is_some_and(|i| i.fits == "nofit");
    if !extras && download.is_empty() && mlx_download.is_empty() && models.iter().all(|id| inst.iter().find(|i| &i.model.id == id).is_some_and(|i| i.fits == "nofit")) && mlx.iter().all(nofit_mlx) {
        return Err(bad(StatusCode::BAD_REQUEST, "err_hm_ram", &[], "None of the chosen models fits the memory of this computer."));
    }
    // disk: the downloads and, when the comparison is on and the package is missing, the package
    let need_mb: u64 = download.iter().filter_map(|id| crate::catalog::find(id)).map(|e| e.size / 1_048_576).sum::<u64>()
        + mlx_download.iter().filter_map(|id| crate::catalog_mlx::find(id)).map(|e| e.total_size() / 1_048_576).sum::<u64>()
        + if clip && !crate::photos::installed(&st.paths.models) { crate::photos::FILES.iter().map(|f| f.2).sum::<u64>() / 1_048_576 } else { 0 }
        + steps::bigger::disk_mb(&bigger, b.delete_after)
        + steps::bigger::disk_mb(&add, false)
        + if b.llama && !st.paths.engine_binary().is_file() { plan::LLAMA_DOWNLOAD_MB } else { 0 };
    if need_mb > 0 {
        let need = need_mb + 512;
        if let Some(free) = (st.downloads.free_space_fn())(&st.paths.models).map(|f| f / 1_048_576) {
            if free < need {
                return Err(bad(StatusCode::BAD_REQUEST, "err_hm_disk", &[&need.to_string(), &free.to_string()], &format!("There is not enough free disk space for what you chose ({need} MB needed, {free} MB free).")));
            }
        }
    }
    let j = Job::new(Options { models, download, llama: b.llama, gpu: b.gpu, mlx, mlx_download, clip, images, videos, speed: b.speed, tasks: b.tasks, checks: b.checks, bigger, add, delete_after: b.delete_after });
    // the answers of the person are about this computer, not about one battery: a second run keeps them
    let private = private_of(&st).await;
    if let Some(old) = job::current_or_saved(st.port, &st.paths.home, &private) {
        j.set_answers(old.answers());
    }
    if job::register(st.port, j.clone()).is_err() {
        return Err(bad(StatusCode::CONFLICT, "err_hm_busy", &[], "Another task is running (this battery, a download, a conversion or a model that is loading). Wait until it ends, or stop it, and try again."));
    }
    j.keep_at(&st.paths.home, private.clone());
    tokio::spawn(run::run(st.clone(), j.clone(), private));
    Ok(Json(json!({ "job_id": j.id })))
}

async fn status_handler(State(st): State<Shared>) -> Json<Value> {
    let p = private_of(&st).await;
    Json(match job::current_or_saved(st.port, &st.paths.home, &p) {
        Some(j) => j.status_json(&p),
        None => json!({ "state": "idle", "step": { "id": "", "title": "" }, "done": 0, "total": 0, "models": [], "log_tail": [], "started_at": null, "elapsed_s": 0, "can_stop": false }),
    })
}

async fn stop_handler(State(st): State<Shared>) -> Json<Value> {
    match job::current(st.port) {
        Some(j) if j.is_active() => {
            j.request_stop();
            Json(json!({ "state": "stopping" }))
        }
        Some(j) => Json(json!({ "state": j.state() })),
        None => Json(json!({ "state": "idle" })),
    }
}

/// One answer of "things only you can see": accepted while a battery runs and after it.
async fn answer_handler(State(st): State<Shared>, Json(b): Json<Value>) -> Result<Json<Value>, ApiErr> {
    let p = private_of(&st).await;
    let Some(j) = job::current_or_saved(st.port, &st.paths.home, &p) else {
        return Err(bad(StatusCode::NOT_FOUND, "err_hm_no_job", &[], "No battery has been run yet."));
    };
    match eyes::parse(&b, std::env::consts::OS) {
        Ok(a) => {
            j.answer(a);
            Ok(Json(json!({ "ok": true })))
        }
        Err(eyes::Refused::TooLong) => Err(bad(StatusCode::BAD_REQUEST, "err_hm_comment", &[&eyes::COMMENT_MAX.to_string()], &format!("The comment is longer than {} characters.", eyes::COMMENT_MAX))),
        Err(eyes::Refused::Unknown) => Err(bad(StatusCode::BAD_REQUEST, "err_hm_answer", &[], "This question or answer is not one of the list.")),
    }
}

#[derive(Deserialize, Default)]
struct ReportQuery {
    format: Option<String>,
    download: Option<String>,
}

async fn report_handler(State(st): State<Shared>, Query(q): Query<ReportQuery>) -> Result<Response, ApiErr> {
    let p = private_of(&st).await;
    let Some(j) = job::current_or_saved(st.port, &st.paths.home, &p) else {
        return Err(bad(StatusCode::NOT_FOUND, "err_hm_no_job", &[], "No battery has been run yet."));
    };
    let download = matches!(q.download.as_deref(), Some("1" | "true"));
    let date = report::utc_iso(j.started_unix);
    let day = &date[..10];
    if q.format.as_deref() == Some("json") {
        let mut r = Json(j.report_json(&p)).into_response();
        if download {
            r.headers_mut().insert(header::CONTENT_DISPOSITION, format!("attachment; filename=buriti-report-{day}.json").parse().unwrap());
        }
        return Ok(r);
    }
    let mut r = ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], j.report_txt(&p)).into_response();
    if download {
        r.headers_mut().insert(header::CONTENT_DISPOSITION, format!("attachment; filename=buriti-report-{day}.txt").parse().unwrap());
    }
    Ok(r)
}

/// Test-only: `BURITI_PLANT_B1=<n>` plants defect `n` in the real code, to prove the tests reprove it (1 = a stop is ignored, 2 = the user's
/// settings are not put back, 3 = the report is not redacted, 4 = a start with no model is accepted, 5 = the MLX step ignores the gate (no
/// SKIPPED line where MLX cannot run), 6 = the MLX repeat-run difference is counted as the same, 7 = an MLX folder the inspection refuses is
/// reported as a PASS, 8 = the recently added models get no special place in the download list). Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_B1").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// May the battery run MLX folders on the server of this port? The gate of the product (`hfmodel::gate::mlx_supported`: macOS, or the test
/// switch); the tests switch it per server port, so no other test sees a changed environment.
pub fn mlx_ok(port: u16) -> bool {
    #[cfg(test)]
    {
        if let Some((_, v)) = tests::MLX_PORTS.lock().unwrap().iter().rev().find(|(p, _)| *p == port) {
            return *v;
        }
    }
    let _ = port;
    crate::hfmodel::gate::mlx_supported()
}

/// The pause after unloading a model before the last memory reading (the leak check): 30 s, shorter only in tests (per server port).
pub fn unload_wait(port: u16) -> std::time::Duration {
    #[cfg(test)]
    {
        if let Some((_, ms)) = tests::WAIT_MS.lock().unwrap().iter().rev().find(|(p, _)| *p == port) {
            return std::time::Duration::from_millis(*ms);
        }
    }
    let _ = port;
    std::time::Duration::from_secs(30)
}
