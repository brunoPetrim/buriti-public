//! The routes of the forecast.
//!
//! * `GET  /api/forecast/model`     the file (size, licence, credits), installed, installing, working
//! * `POST /api/forecast/download`  starts the download (job `forecast`)
//! * `POST /api/forecast/delete`    removes the file (refused while it works or downloads)
//! * `POST /api/forecast/run`       `{id, value, date?, steps, repeat?: "sum"|"mean", season?}`; `id` is a table of `/api/sheets/open`, `value` and
//!   `date` are column numbers from 0. Nothing is written to disk.
//!
//! Network class (`lan.rs`): `/api/forecast` is an owner-only row, like the spreadsheets.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    catalog::{self, MODEL},
    chronos3::Chronos3,
    predict::{predict, Forecaster},
    series::{self, Repeat, Step},
    simple::{self, Rule, Verdict},
    MAX_CONTEXT, MAX_STEPS,
};
use crate::{
    errcode::{coded, coded_owned},
    server::Shared,
    sheets::table::Table,
};

type ApiErr = (StatusCode, String);
pub(crate) type Net = Box<dyn Forecaster + Send>;
pub(crate) type Loader = Arc<dyn Fn(&Path) -> Result<Net, String> + Send + Sync>;

/// Past steps sent for the chart.
const SHOWN: usize = 300;

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/forecast/model", get(model_route))
        .route("/forecast/download", post(download_route))
        .route("/forecast/delete", post(delete_route))
        .route("/forecast/run", post(run_route).layer(DefaultBodyLimit::max(4 * 1024)))
}

/// Forecasts that use the file now (at most one: it takes every core).
static WORKING: AtomicUsize = AtomicUsize::new(0);

struct Working;

impl Working {
    fn start() -> Option<Working> {
        WORKING.compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst).ok().map(|_| Working)
    }
}

impl Drop for Working {
    fn drop(&mut self) {
        WORKING.store(0, Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(crate) static LOADERS: std::sync::Mutex<Vec<(u16, Loader)>> = std::sync::Mutex::new(Vec::new());

fn loader(port: u16) -> Loader {
    #[cfg(test)]
    if let Some((_, l)) = LOADERS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return l.clone();
    }
    let _ = port;
    Arc::new(|dir: &Path| Ok(Box::new(Chronos3::load(dir)?) as Net))
}

// ------------------------------------------------------------------------------------------------ the forecast

#[derive(Deserialize)]
struct RunBody {
    id: String,
    value: usize,
    date: Option<usize>,
    steps: usize,
    repeat: Option<String>,
    season: Option<usize>,
}

/// What to forecast, checked before anything runs.
pub(crate) struct Ask {
    pub value: usize,
    pub date: Option<usize>,
    pub steps: usize,
    pub repeat: Option<Repeat>,
    pub season: Option<usize>,
}

/// The whole answer of `/run`.
pub(crate) fn run(net: &dyn Fn() -> Result<Net, String>, t: &Table, ask: &Ask, cancel: &AtomicBool) -> Result<Value, String> {
    if !(1..=MAX_STEPS).contains(&ask.steps) {
        let max = MAX_STEPS.to_string();
        return Err(coded("err_fc_steps", &[&max], format!("Choose from 1 to {max} steps.")));
    }
    // everything about the column is checked before the model is read
    let s = series::build(t, ask.date, ask.value, ask.repeat)?;
    let n = s.values.len();
    let (count, each) = simple::windows(n, ask.steps);
    let longest = n - count * each;
    let (season, source) = match ask.season {
        Some(k) if (2..=longest).contains(&k) => (Some(k), "you"),
        Some(_) => {
            let max = longest.to_string();
            return Err(coded("err_fc_season", &[&max], format!("The season must be a number of steps from 2 to {max} for this column.")));
        }
        None => match s.step.usual_season().filter(|k| *k <= longest) {
            Some(k) => (Some(k), "calendar"),
            None => (simple::find_season(&s.values).filter(|k| *k <= longest), "found"),
        },
    };
    let net = net().map_err(|e| coded_owned("err_fc_failed", vec![e.clone()], format!("The forecast failed: {e}")))?;
    let daily = s.step != Step::Row;
    let wrap = |e: String| if crate::errcode::code_of(&e).is_some() { e } else { coded_owned("err_fc_failed", vec![e.clone()], format!("The forecast failed: {e}")) };
    let f = predict(&*net, &s.values, ask.steps, daily, cancel).map_err(wrap)?;
    let c = simple::compare(&*net, &s.values, ask.steps, season, daily, cancel).map_err(wrap)?;
    let rule = c.as_ref().map_or(Rule::Last, |c| c.best);
    let simple = match (rule, season) {
        (Rule::Season, Some(k)) => simple::last_season(&s.values, k, ask.steps),
        _ => simple::last_value(&s.values, ask.steps),
    };
    let from = n.saturating_sub(SHOWN);
    let (unit, every) = s.step.name();
    Ok(json!({
        "column": t.cols[ask.value].name,
        "date_column": ask.date.map(|d| t.cols[d].name.clone()),
        "step": { "unit": unit, "every": every },
        "decimals": s.decimals,
        "points": n - s.gaps(), "gaps": s.gaps(), "skipped": s.skipped, "used": n.min(MAX_CONTEXT),
        // a gap is null
        "history": (from..n).map(|i| json!([s.label(i), Some(s.values[i]).filter(|v| v.is_finite())])).collect::<Vec<_>>(),
        "history_cut": from > 0,
        "forecast": (0..ask.steps).map(|i| json!({ "label": s.label(n + i), "low": f.low[i], "mid": f.mid[i], "high": f.high[i], "simple": simple[i] })).collect::<Vec<_>>(),
        "season": season, "season_from": season.map(|_| source),
        "rule": rule_name(rule),
        "check": c.map(|c| json!({
            "windows": c.windows, "each": c.each, "hidden": c.hidden, "model": c.model, "last": c.last, "season": c.season, "inside": c.inside,
            "verdict": match c.verdict { Verdict::Model => "model", Verdict::Same => "same", Verdict::Simple => "simple" },
        })),
        "model": MODEL.name,
    }))
}

fn rule_name(r: Rule) -> &'static str {
    match r {
        Rule::Last => "last",
        Rule::Season => "season",
    }
}

async fn run_route(State(st): State<Shared>, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    let bad = |m: String| (StatusCode::BAD_REQUEST, m);
    let table = crate::sheets::store_get(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, crate::sheets::err_unknown_table()))?;
    let repeat = match b.repeat.as_deref() {
        None | Some("") => None,
        Some("sum") => Some(Repeat::Sum),
        Some("mean") => Some(Repeat::Mean),
        Some(_) => return Err(bad("`repeat` must be \"sum\" or \"mean\".".to_string())),
    };
    let working = Working::start().ok_or_else(|| (StatusCode::CONFLICT, coded("err_fc_busy", &[], "Another forecast is running. Wait until it ends.")))?;
    // after the turn was taken, so that a delete cannot come in between
    if !catalog::installed(&st.paths.models) {
        return Err((StatusCode::CONFLICT, coded("err_fc_not_installed", &[], "Download the forecast model first.")));
    }
    let ask = Ask { value: b.value, date: b.date, steps: b.steps, repeat, season: b.season };
    let (dir, load) = (catalog::folder(&st.paths.models), loader(st.port));
    let cancel = Arc::new(AtomicBool::new(false));
    // the request that goes away stops the work
    let _stop = crate::whisper::native::CancelOnDrop(cancel.clone());
    tokio::task::spawn_blocking(move || {
        let _working = working; // until the work really ends, even if the request went away
        run(&|| load(&dir), &table, &ask, &cancel)
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "The forecast stopped unexpectedly.".to_string()))?
    .map(Json)
    .map_err(bad)
}

// ------------------------------------------------------------------------------------------------ the file

fn installing(st: &Shared) -> bool {
    st.downloads.list().iter().any(|p| p.id == catalog::JOB && p.state == "running")
}

async fn model_route(State(st): State<Shared>) -> Json<Value> {
    Json(json!({
        "job": catalog::JOB, "name": MODEL.name, "size": MODEL.size, "license": MODEL.license, "license_url": MODEL.license_url, "credits": MODEL.credits,
        "installed": catalog::installed(&st.paths.models), "installing": installing(&st), "working": WORKING.load(Ordering::SeqCst) > 0,
        "max_steps": MAX_STEPS, "experimental": true,
    }))
}

async fn download_route(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let dir = catalog::folder(&st.paths.models);
    // a folder without the file is not an installed model: clear it so the download can start
    if dir.exists() && !catalog::installed(&st.paths.models) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let base = crate::hf::test_origin().map(|u| u.origin().ascii_serialization());
    st.downloads
        .start_folder_root("forecast", "forecast", st.paths.clone(), catalog::JOB.to_string(), MODEL.id.to_string(), catalog::specs(base.as_deref()), None)
        .map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": catalog::JOB })))
}

async fn delete_route(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    // holds the turn while it deletes, so that no forecast starts on half a folder
    let Some(_turn) = Working::start() else {
        return Err((StatusCode::CONFLICT, coded("err_fc_busy", &[], "Another forecast is running. Wait until it ends.")));
    };
    if installing(&st) {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let root = st.paths.models.join("forecast");
    let mut removed = false;
    for p in [root.join(MODEL.id), root.join(format!("{}.partdir", MODEL.id))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            removed = true;
            std::fs::remove_dir_all(&p).map_err(|e| (StatusCode::BAD_REQUEST, coded_owned("err_dl_io", vec![e.to_string()], format!("Could not read or write the file: {e}"))))?;
        }
    }
    Ok(Json(json!({ "removed": removed })))
}
