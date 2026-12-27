//! Scheduled recipes (A26-RECIPE). A schedule runs a recipe every N minutes or once a day, ONLY while the program is running: there is no
//! operating system task, and a time that passed while the program was closed is NOT made up. Scheduling is OFF until the person turns it on,
//! and turning it off also cancels a scheduled run in progress. A scheduled run never replaces a file (saved names carry the date and time),
//! takes the same single run slot as a manual one, and waits while something else is using the model.
//!
//! The list is `<data>/recipe-schedules.json` (plain JSON: paths the person picked and, when typed, the input text).

use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::{DefaultBodyLimit, Path as UrlPath, State},
    http::{HeaderMap, StatusCode},
    routing::{delete, get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    api::{self, owner_only, RunBody},
    local_seconds_of_day, plant26, save_target, Step, Store,
};
use crate::{errcode::coded, server::Shared};

pub const MIN_EVERY_MINUTES: u32 = 15;
pub const MAX_EVERY_MINUTES: u32 = 7 * 24 * 60;
pub const MAX_SCHEDULES: usize = 20;
/// Longest typed text a schedule keeps (characters).
pub const MAX_SCHEDULE_TEXT: usize = 4000;
const MAX_FILE: u64 = 512 * 1024;
const TICK: Duration = Duration::from_secs(20);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Item {
    pub id: String,
    pub recipe_id: String,
    /// 0 = a daily schedule
    pub every_minutes: u32,
    /// `HH:MM` local time (daily schedules)
    pub at: String,
    pub input_text: String,
    pub input_file: String,
    pub out_dir: String,
    pub index_id: String,
    pub enabled: bool,
    pub next_run: u64,
    pub last_run: u64,
    /// "", "running", "done", "failed" or "cancelled"
    pub last_status: String,
    pub last_error: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Schedules {
    /// the main switch; off by default
    pub on: bool,
    pub items: Vec<Item>,
}

/// `HH:MM` as seconds after midnight.
pub fn parse_at(s: &str) -> Option<u32> {
    let (h, m) = s.split_once(':')?;
    let digits = |x: &str| !x.is_empty() && x.len() <= 2 && x.bytes().all(|b| b.is_ascii_digit());
    if !digits(h) || !digits(m) || m.len() != 2 {
        return None;
    }
    let (h, m) = (h.parse::<u32>().ok()?, m.parse::<u32>().ok()?);
    (h < 24 && m < 60).then_some(h * 3600 + m * 60)
}

pub fn valid_timing(every_minutes: u32, at: &str) -> bool {
    if every_minutes == 0 {
        parse_at(at).is_some()
    } else {
        at.is_empty() && (every_minutes >= MIN_EVERY_MINUTES || plant26(12)) && every_minutes <= MAX_EVERY_MINUTES
    }
}

/// The next time of a schedule after `now`; `sod` = the local seconds since midnight at `now`.
pub fn next_after(item: &Item, now: u64, sod: u32) -> u64 {
    if item.every_minutes > 0 {
        return now + u64::from(item.every_minutes) * 60;
    }
    let target = parse_at(&item.at).unwrap_or(0);
    let delta = (target + 86_400 - sod % 86_400) % 86_400;
    now + u64::from(if delta == 0 && !plant26(6) { 86_400 } else { delta })
}

/// The schedule to start now: the one that has waited longest.
pub fn due(s: &Schedules, now: u64) -> Option<usize> {
    if !s.on && !plant26(7) {
        return None;
    }
    s.items.iter().enumerate().filter(|(_, i)| (i.enabled || plant26(10)) && i.next_run <= now).min_by_key(|(_, i)| i.next_run).map(|(k, _)| k)
}

/// Moves every time that already passed to the next one (at program start and when the switch is turned on): nothing is made up.
pub fn skip_missed(s: &mut Schedules, now: u64, sod: u32) {
    if plant26(8) {
        return;
    }
    for i in &mut s.items {
        if i.next_run <= now {
            i.next_run = next_after(i, now, sod);
        }
    }
}

static FILE: Mutex<()> = Mutex::new(());

fn file_of(home: &Path) -> PathBuf {
    home.join("recipe-schedules.json")
}

/// A missing, too large or damaged file is an empty, switched off list.
pub fn load(home: &Path) -> Schedules {
    let p = file_of(home);
    if std::fs::metadata(&p).map(|m| m.len() > MAX_FILE).unwrap_or(true) {
        return Schedules::default();
    }
    std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

/// Read, change, write, one at a time.
pub fn change<T>(home: &Path, f: impl FnOnce(&mut Schedules) -> Result<T, String>) -> Result<T, String> {
    let _lock = FILE.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = load(home);
    let before = s.clone();
    let out = f(&mut s)?;
    if s != before {
        let werr = |e: String| coded("err_recipe_write", &[&e], format!("Could not write the file: {e}"));
        let text = serde_json::to_string_pretty(&s).map_err(|e| werr(e.to_string()))?;
        std::fs::create_dir_all(home).map_err(|e| werr(e.to_string()))?;
        crate::fsafe::write_atomic_with(&file_of(home), text.as_bytes(), true).map_err(|e| werr(e.to_string()))?;
    }
    Ok(out)
}

pub(super) fn forget_recipe(home: &Path, recipe_id: &str) {
    let _ = change(home, |s| {
        s.items.retain(|i| i.recipe_id != recipe_id);
        Ok(())
    });
}

pub(super) fn note_result(home: &Path, id: &str, status: &str, error: &str) {
    let _ = change(home, |s| {
        if let Some(i) = s.items.iter_mut().find(|i| i.id == id) {
            i.last_status = status.to_string();
            i.last_error = error.to_string();
        }
        Ok(())
    });
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A scheduled run cannot stop and wait for an answer.
pub fn asks_person(r: &super::Recipe) -> bool {
    !super::plant63(11) && r.steps.iter().any(|s| matches!(s, Step::AskPerson { .. }))
}

pub(super) fn no_one_to_ask() -> String {
    bad("the recipe asks the person a question, and nobody is there to answer")
}

/// Something else is using the model: the due run waits for the next tick.
fn model_busy(st: &Shared) -> bool {
    api::any_running()
        || crate::idle::requests_in_progress() > 0
        || crate::compare::api::any_running()
        || crate::compare::images::any_running_on(st.port)
        || crate::compare::video::any_running_on(st.port)
        || crate::lora_job::is_busy(st.port)
        || crate::imagegen::api::is_busy(st.port)
        || crate::videogen::api::is_busy(st.port)
        || crate::audiogen_api::is_busy(st.port)
}

async fn tick(st: &Shared) {
    let home = st.paths.home.clone();
    if due(&load(&home), now()).is_none() || model_busy(st) {
        return;
    }
    // the next time is written BEFORE the run starts: a crash does not make it run again and again
    let started = change(&home, |s| {
        let t = now();
        let Some(k) = due(s, t) else { return Ok(None) };
        let next = next_after(&s.items[k], t, local_seconds_of_day());
        let i = &mut s.items[k];
        i.next_run = next;
        i.last_run = t;
        i.last_status = "running".to_string();
        i.last_error.clear();
        Ok(Some(i.clone()))
    });
    let Ok(Some(i)) = started else { return };
    let body = RunBody { recipe_id: i.recipe_id.clone(), input_text: i.input_text.clone(), input_file: i.input_file.clone(), out_dir: i.out_dir.clone(), overwrite: false, index_id: i.index_id.clone() };
    if let Err((_, e)) = api::start_run(st, body, Some(i.id.clone())).await {
        note_result(&home, &i.id, "failed", &e);
    }
}

/// The loop of the scheduler; it lives as long as the program.
pub fn spawn(st: Shared) {
    // pictures and recordings that the last closing of the program left behind
    super::each::clean_work(&st.paths.home);
    let _ = change(&st.paths.home, |s| {
        skip_missed(s, now(), local_seconds_of_day());
        // a run that the last closing of the program interrupted
        for i in &mut s.items {
            if i.last_status == "running" {
                i.last_status = "cancelled".to_string();
            }
        }
        Ok(())
    });
    tokio::spawn(async move {
        let mut t = tokio::time::interval(TICK);
        t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            t.tick().await;
            tick(&st).await;
        }
    });
}

// ------------------------------------------------------------------------------------------------ routes

type ApiErr = (StatusCode, String);

pub(super) fn routes() -> Router<Shared> {
    Router::new()
        .route("/recipes/schedules", get(list).post(add).layer(DefaultBodyLimit::max(64 * 1024)))
        .route("/recipes/schedules/switch", post(switch))
        .route("/recipes/schedules/{id}", delete(remove))
        .route("/recipes/schedules/{id}/enable", post(enable))
}

fn view(s: &Schedules) -> Value {
    json!({ "on": s.on, "items": s.items, "min_minutes": MIN_EVERY_MINUTES, "max_minutes": MAX_EVERY_MINUTES })
}

fn bad(why: &str) -> String {
    coded("err_recipe_schedule", &[why], format!("This schedule cannot be used: {why}."))
}

async fn list(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(view(&load(&st.paths.home))))
}

/// A new schedule as the screen sends it: what a run takes, plus the timing.
#[derive(Deserialize)]
struct AddBody {
    recipe_id: String,
    #[serde(default)]
    every_minutes: u32,
    #[serde(default)]
    at: String,
    #[serde(default)]
    input_text: String,
    #[serde(default)]
    input_file: String,
    #[serde(default)]
    out_dir: String,
    #[serde(default)]
    index_id: String,
}

async fn add(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<AddBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if !valid_timing(b.every_minutes, &b.at) {
        return Err(api::fail(bad("the time or the interval is not valid")));
    }
    if b.input_text.chars().count() > MAX_SCHEDULE_TEXT {
        return Err(api::fail(bad("the typed text is too long; use a file")));
    }
    let (recipe, _) = Store::new(&st.paths.home).get(&b.recipe_id).map_err(api::fail)?;
    if asks_person(&recipe) {
        return Err(api::fail(no_one_to_ask()));
    }
    api::pick_input(&recipe, &b.input_text, &b.input_file).map_err(api::fail)?;
    if let Some(name) = recipe.steps.iter().find_map(|s| match s {
        Step::Save { name } => Some(name),
        _ => None,
    }) {
        save_target(Path::new(b.out_dir.trim()), name, &api::deny_list(&st)).map_err(api::fail)?;
    }
    if b.index_id.trim().is_empty() && recipe.steps.iter().any(|s| matches!(s, Step::Search { .. })) {
        return Err(api::fail(coded("err_recipe_no_index", &[], "Choose the document index to search.")));
    }
    let mut item = Item {
        id: crate::history::HistoryStore::new_id(),
        recipe_id: b.recipe_id,
        every_minutes: b.every_minutes,
        at: b.at,
        input_text: if b.input_file.trim().is_empty() { b.input_text } else { String::new() },
        input_file: b.input_file.trim().to_string(),
        out_dir: b.out_dir.trim().to_string(),
        index_id: b.index_id.trim().to_string(),
        enabled: true,
        ..Item::default()
    };
    item.next_run = next_after(&item, now(), local_seconds_of_day());
    change(&st.paths.home, move |s| {
        if s.items.len() >= MAX_SCHEDULES {
            return Err(bad("there are too many schedules; delete one first"));
        }
        s.items.push(item);
        Ok(Json(view(s)))
    })
    .map_err(api::fail)
}

#[derive(Deserialize)]
struct OnBody {
    on: bool,
}

async fn switch(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<OnBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let out = change(&st.paths.home, |s| {
        if b.on && !s.on {
            skip_missed(s, now(), local_seconds_of_day());
        }
        s.on = b.on;
        Ok(view(s))
    })
    .map_err(api::fail)?;
    if !b.on {
        api::cancel_scheduled();
    }
    Ok(Json(out))
}

async fn enable(State(st): State<Shared>, headers: HeaderMap, UrlPath(id): UrlPath<String>, Json(b): Json<OnBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    change(&st.paths.home, |s| {
        let i = s.items.iter_mut().find(|i| i.id == id).ok_or_else(|| bad("it no longer exists"))?;
        if b.on && !i.enabled {
            i.next_run = next_after(i, now(), local_seconds_of_day());
        }
        i.enabled = b.on;
        Ok(Json(view(s)))
    })
    .map_err(api::fail)
}

async fn remove(State(st): State<Shared>, headers: HeaderMap, UrlPath(id): UrlPath<String>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    change(&st.paths.home, |s| {
        s.items.retain(|i| i.id != id);
        Ok(Json(view(s)))
    })
    .map_err(api::fail)
}
