//! Routes of audio generation (text to speech). Merged by ONE line in `server.rs` (`.merge(crate::audiogen_api::routes())`) and ONE route in
//! the `/v1` router (`POST /v1/audio/speech`).
//!
//! * `GET  /api/audiogen/models`          the models (installed, installing, fit verdict, licence, credits, voices, languages)
//! * `POST /api/audiogen/download`        `{ "id" }` starts the folder download (job `audiogen:<id>`, kind `audiogen`)
//! * `POST /api/audiogen/delete`          `{ "id" }` removes `models/audiogen/<id>` (refused while that model speaks or downloads)
//! * `POST /api/audiogen/speak`           `{ model, text, voice?, speed?, lang?, keep? }` starts a job: ONE at a time (409 `err_aud_busy`)
//! * `GET  /api/audiogen/jobs`            the jobs of this run (newest first), the settings and the list of recipes
//! * `POST /api/audiogen/stop`            sets the cancel flag the engine honours between sentences
//! * `GET  /api/audiogen/file/{id}`       the WAV of a job (in memory) or of a kept recipe (`audio/wav`, marked synthetic)
//! * `POST /api/audiogen/settings`        `{ keep_audio?, cap_mb? }`
//! * `POST /api/audiogen/item/delete`     `{ id }` one recipe and its audio; `POST /api/audiogen/items/delete-all`
//! * `POST /v1/audio/speech`              the OpenAI shape (API key; `response_format` wav or pcm; the model must be named)
//!
//! Network class (`lan.rs`): `/api/audiogen` and `/v1/audio/speech` are OWNER-only rows of `ROUTE_CLASSES` (a job runs the engine on this
//! computer and the text is private): a paired device of the network cannot reach them.
//!
//! The text is never logged (only the model, the number of characters, the voice and the speed). The audio of a job lives in memory until it
//! is replaced; it is written to disk only when the user ticked `keep` or switched `Keep generated audio` on (default OFF), encrypted, under a
//! cap (`audiogen_store.rs`). Every WAV carries an `INFO` chunk and every response the header `X-Buriti-Synthetic: 1`: the speech is synthetic.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

use axum::{
    extract::{DefaultBodyLimit, Path as AxPath, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};

use crate::{
    audiogen::types::{Audio, SpeakRequest},
    audiogen_catalog::{self as catalog, AudEntry},
    audiogen_store::{self as store, Recipe, Store},
    download::PartSpec,
    errcode::coded,
    fit::{self, Machine},
    server::{AppState, Shared},
};

type ApiErr = (StatusCode, String);

/// The longest text accepted, in characters (one request; the engine speaks it sentence by sentence).
pub const TEXT_MAX_CHARS: usize = 4000;
/// The speeds the engine speaks at. `/v1` accepts the OpenAI range (0.25 to 4.0) and clamps it to these.
pub const SPEED_MIN: f32 = 0.5;
pub const SPEED_MAX: f32 = 2.0;
const V1_SPEED_MIN: f64 = 0.25;
const V1_SPEED_MAX: f64 = 4.0;
/// The jobs of this run that are listed (the others are forgotten) and the memory their audio may hold.
const JOBS_KEPT: usize = 10;
const HELD_WAV_BYTES: usize = 64 * 1024 * 1024;
const HELD_WAV_JOBS: usize = 5;

/// Test-only: `BURITI_PLANT_A40_TTSAPI=<n>` plants defect `n` in the real code to prove the tests reprove it (1 = no `X-Buriti-Synthetic`
/// header, 2 = a file id is not checked, 3 = the text cap is not enforced, 4 = a missing model name picks the first installed model, 5 = `/v1`
/// accepts `mp3`, 6 = the WAV is served as `text/html`, 7 = a paired device may call the routes (see `lan.rs`), 8 = `/v1` does not clamp the
/// speed, 9 = two jobs at once, 10 = a stop does nothing, 11 = the audio is kept although the setting is off, 12 = the disk cap is not
/// enforced, 13 = the recipe is not saved, 14 = a delete does nothing, 15 = the text is written to the log, 16 = an unknown voice is accepted,
/// 17 = no memory check, 18 = the WAV has no INFO chunk). Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A40_TTSAPI").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Test-only: the planted defect 7 re-opens the audio routes to a paired device (read by `lan.rs`).
pub fn lan_open() -> bool {
    plant(7)
}

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/audiogen/models", get(models_route))
        .route("/audiogen/download", post(download_route))
        .route("/audiogen/delete", post(delete_route))
        .route("/audiogen/speak", post(speak_route).layer(DefaultBodyLimit::max(64 * 1024)))
        .route("/audiogen/jobs", get(jobs_route))
        .route("/audiogen/stop", post(stop_route))
        .route("/audiogen/file/{id}", get(file_route))
        .route("/audiogen/settings", post(settings_route))
        .route("/audiogen/item/delete", post(item_delete_route))
        .route("/audiogen/items/delete-all", post(items_delete_all_route))
}

/// The job id of the downloads list for a catalog id (kind `audiogen`).
pub fn job_id(id: &str) -> String {
    format!("audiogen:{id}")
}

// ------------------------------------------------------------------------------------------------ the engine behind the routes

/// The speech engine. `model_dir` is the FOLDER of the model (`models/audiogen/<id>/`). The engine loads what it needs, speaks and frees
/// everything before it returns (also on an error and on a cancel). It looks at `cancel` between sentences and returns `Err("cancelled")`
/// promptly when it is set; `progress(done, total)` counts the sentences. Errors are English, without the text.
pub trait Speaker: Send + Sync {
    fn speak(&self, model_dir: &std::path::Path, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String>;
}

/// The real engine: the own Rust engine (`audiogen::engine`).
struct Native;

impl Speaker for Native {
    fn speak(&self, model_dir: &std::path::Path, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
        native_speak(model_dir, req, cancel, progress)
    }
}

/// THE ONE PLACE that touches the engine of fork T2 (`src/audiogen/engine.rs`): load the folder, speak, free.
fn native_speak(model_dir: &std::path::Path, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
    // Supertonic 3 has its own pipeline (characters, not phonemes; four graphs; voices in JSON)
    if crate::audiogen::supertonic::Supertonic::is_folder(model_dir) {
        return crate::audiogen::supertonic::speak(model_dir, req, cancel, progress);
    }
    // the single-language VITS voices (a74): characters in, one graph, the vocabulary in the config of the folder
    if crate::audiogen::vits::Vits::is_folder(model_dir) {
        return crate::audiogen::vits::speak(model_dir, req, cancel, progress);
    }
    let model = crate::audiogen::engine::AudioModel::load_lang(model_dir, &req.lang)?;
    model.synthesize(req, cancel, progress)
}

#[cfg(test)]
pub(crate) static SPEAKERS: Mutex<Vec<(u16, Option<Arc<dyn Speaker>>)>> = Mutex::new(Vec::new());

/// The engine a server on `port` uses: a test override or the real one.
pub fn speaker_for(port: u16) -> Option<Arc<dyn Speaker>> {
    #[cfg(test)]
    if let Some((_, s)) = SPEAKERS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return s.clone();
    }
    let _ = port;
    Some(Arc::new(Native))
}

// ------------------------------------------------------------------------------------------------ jobs

struct Inner {
    state: &'static str,
    done: u32,
    total: u32,
    started: Instant,
    ended: Option<Instant>,
    error: Option<String>,
    model: String,
    voice: String,
    lang: String,
    speed: f32,
    chars: usize,
    seconds: f32,
    kept: bool,
    wav: Option<Arc<Vec<u8>>>,
}

/// One speech job: a 16-hex id (also the id of its recipe), the cancel flag and the state.
pub struct Job {
    id: String,
    cancel: AtomicBool,
    inner: Mutex<Inner>,
}

fn jobs() -> &'static Mutex<HashMap<u16, Vec<Arc<Job>>>> {
    static J: OnceLock<Mutex<HashMap<u16, Vec<Arc<Job>>>>> = OnceLock::new();
    J.get_or_init(|| Mutex::new(HashMap::new()))
}

fn jobs_of(port: u16) -> Vec<Arc<Job>> {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).get(&port).cloned().unwrap_or_default()
}

impl Job {
    fn new(model: &str, voice: &str, lang: &str, speed: f32, chars: usize) -> Arc<Job> {
        Arc::new(Job {
            id: crate::history::HistoryStore::new_id(),
            cancel: AtomicBool::new(false),
            inner: Mutex::new(Inner { state: "running", done: 0, total: 0, started: Instant::now(), ended: None, error: None, model: model.to_string(), voice: voice.to_string(), lang: lang.to_string(), speed, chars, seconds: 0.0, kept: false, wav: None }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn is_active(&self) -> bool {
        matches!(self.lock().state, "running" | "stopping")
    }

    fn model(&self) -> String {
        self.lock().model.clone()
    }

    fn progress(&self, done: usize, total: usize) {
        let mut g = self.lock();
        g.done = done.min(u32::MAX as usize) as u32;
        g.total = total.max(1).min(u32::MAX as usize) as u32;
    }

    fn finish(&self, state: &'static str, error: Option<String>, wav: Option<Vec<u8>>, seconds: f32, kept: bool) {
        let mut g = self.lock();
        g.state = state;
        g.ended = Some(Instant::now());
        g.error = error;
        g.seconds = seconds;
        g.kept = kept;
        g.wav = wav.map(Arc::new);
    }

    /// Asks the engine to stop (honoured between sentences).
    fn stop(&self) -> bool {
        let mut g = self.lock();
        if !matches!(g.state, "running" | "stopping") {
            return false;
        }
        g.state = "stopping";
        drop(g);
        if !plant(10) {
            self.cancel.store(true, Ordering::SeqCst);
        }
        true
    }

    fn status_json(&self) -> Value {
        let g = self.lock();
        let end = g.ended.unwrap_or_else(Instant::now);
        json!({
            "id": self.id, "state": g.state, "done": g.done, "total": g.total, "elapsed_ms": end.duration_since(g.started).as_millis() as u64,
            "error": g.error, "model": g.model, "voice": g.voice, "lang": g.lang, "speed": g.speed, "chars": g.chars, "seconds": g.seconds,
            "has_result": g.wav.is_some(), "kept": g.kept,
        })
    }
}

/// Registers `job` as the newest of this server unless another is still running (`Err`). The oldest jobs are forgotten, and the audio of
/// the older ones is dropped when it would hold too much memory.
fn register(port: u16, job: Arc<Job>) -> Result<(), ()> {
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    let list = m.entry(port).or_default();
    if !plant(9) && list.iter().any(|j| j.is_active()) {
        return Err(());
    }
    list.insert(0, job);
    list.truncate(JOBS_KEPT);
    // the job just registered will hold its audio too: it counts as the first one held
    let (mut held, mut bytes) = (1usize, 0usize);
    for j in list.iter().skip(1) {
        let mut g = j.lock();
        if let Some(w) = g.wav.clone() {
            held += 1;
            bytes += w.len();
            if held > HELD_WAV_JOBS || bytes > HELD_WAV_BYTES {
                g.wav = None;
            }
        }
    }
    Ok(())
}

fn busy_now(port: u16) -> bool {
    jobs_of(port).iter().any(|j| j.is_active())
}

/// A speech job runs on this server (other heavy jobs do not start on top of it).
pub fn is_busy(port: u16) -> bool {
    busy_now(port)
}

// ------------------------------------------------------------------------------------------------ errors

/// A refusal: HTTP status, code, arguments and the English text. `/api` answers it as a coded message (translated by the page); `/v1` answers
/// the English text only (project rule: the errors of `/v1` are English and do not go through `tm()`).
pub struct Bad {
    pub status: StatusCode,
    pub code: &'static str,
    pub args: Vec<String>,
    pub en: String,
}

fn bad(status: StatusCode, code: &'static str, en: impl Into<String>) -> Bad {
    Bad { status, code, args: vec![], en: en.into() }
}

impl Bad {
    fn api(self) -> ApiErr {
        (self.status, crate::errcode::coded_owned(self.code, self.args, self.en))
    }
    fn v1(self) -> Response {
        let kind = if self.status == StatusCode::TOO_MANY_REQUESTS {
            "rate_limit_error"
        } else if self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let busy = self.code == "err_aud_busy";
        let mut r = crate::openai::oai_err(if busy { StatusCode::TOO_MANY_REQUESTS } else { self.status }, kind, self.en);
        if busy {
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("2"));
        }
        r
    }
}

fn err_not_ready() -> Bad {
    bad(StatusCode::SERVICE_UNAVAILABLE, "err_aud_not_ready", "Audio generation is not available in this build.")
}

fn err_busy() -> Bad {
    bad(StatusCode::CONFLICT, "err_aud_busy", "A speech is already being made. Wait until it ends or stop it.")
}

fn err_param(en: impl Into<String>) -> Bad {
    bad(StatusCode::BAD_REQUEST, "err_aud_param", en)
}

fn err_lang() -> Bad {
    bad(StatusCode::BAD_REQUEST, "err_tts_lang_unsupported", "This model has no voice for that language. Pick a model of the language you want in Models, Audio generation.")
}

// ------------------------------------------------------------------------------------------------ memory

#[cfg(test)]
pub static RAM_OVERRIDE: Mutex<Vec<(u16, u64, Option<u64>)>> = Mutex::new(Vec::new());

/// Total and available RAM in MiB (the same reading the other tabs use).
fn ram_now(port: u16) -> (u64, Option<u64>) {
    #[cfg(test)]
    if let Some((_, t, a)) = RAM_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _, _)| *p == port) {
        return (*t, *a);
    }
    let _ = port;
    fit::machine_ram(0)
}

/// The fit verdict of one model for this computer, in the shape of the other tabs' `fit` (so the page draws the same chip). The model is
/// loaded for the request and freed right after, so what counts is the memory free NOW.
pub fn fit_json(e: &AudEntry, port: u16) -> Value {
    let (total, avail) = ram_now(port);
    let c = |code: &str, args: &[String], en: String| crate::errcode::coded_owned(code, args.to_vec(), en);
    if total == 0 {
        return json!({ "verdict": "unknown", "weights_mb": e.min_ram_mb, "kv_mb": 0, "overhead_mb": 0, "needed_mb": e.min_ram_mb, "available_mb": 0, "memory": "ram",
            "reason": c("err_fit_unknown_ram", &[], "The memory of this computer could not be read.".into()), "hints": [] });
    }
    let m = Machine { ram_total_mb: total, ram_available_mb: avail, gpu: None, reserved_mb: 0 };
    let usable = fit::usable_ram_mb(&m);
    let needed = e.min_ram_mb as f64;
    let (verdict, code, en) = if usable >= needed * 1.15 {
        ("fits", "err_fit_fits", "Needs about {n} of the {a} this computer can give it.")
    } else if usable >= needed {
        ("tight", "err_fit_tight", "Needs about {n} of the {a} this computer can give it: it should run with little room. Close other programs or lower the context.")
    } else {
        ("no_fit", "err_fit_nofit", "Needs about {n} but this computer can give it only {a}.")
    };
    let (n, a) = (fit::fmt_mb(needed), fit::fmt_mb(usable));
    let en = en.replace("{n}", &n).replace("{a}", &a);
    json!({ "verdict": verdict, "weights_mb": e.min_ram_mb, "kv_mb": 0, "overhead_mb": 0, "needed_mb": e.min_ram_mb, "available_mb": usable.round() as u64, "memory": "ram",
        "reason": c(code, &[n, a], en), "hints": [] })
}

// ------------------------------------------------------------------------------------------------ the request

/// A checked request.
pub struct Parsed {
    pub model_field: String,
    pub text: String,
    pub voice: Option<String>,
    pub speed: f32,
    pub lang: Option<String>,
    pub keep: bool,
    /// `/v1`: the file format asked for (`wav` or `pcm`)
    pub format: &'static str,
}

fn text_error() -> Bad {
    bad(StatusCode::BAD_REQUEST, "err_aud_text", format!("Write a text of 1 to {TEXT_MAX_CHARS} characters."))
}

/// Reads and checks the fields common to both routes. `text_key` is `text` for `/api` and `input` for `/v1`; `v1` widens the speed range
/// (the OpenAI one) and clamps it.
pub fn parse(b: &Value, text_key: &str, v1: bool) -> Result<Parsed, Bad> {
    let Some(o) = b.as_object() else { return Err(err_param("The request body must be a JSON object.")) };
    let s = |k: &str| o.get(k).and_then(|v| v.as_str());
    if o.get(text_key).is_some_and(|v| !v.is_string()) {
        return Err(bad(StatusCode::BAD_REQUEST, "err_aud_text", format!("`{text_key}` must be text.")));
    }
    let text = s(text_key).unwrap_or("").trim().to_string();
    if text.is_empty() || (!plant(3) && text.chars().count() > TEXT_MAX_CHARS) || text.contains('\0') {
        return Err(text_error());
    }
    let voice = match o.get("voice").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(v)) if v.chars().count() <= 100 => Some(v.trim().to_string()).filter(|v| !v.is_empty()),
        Some(_) => return Err(err_param("`voice` must be a short text: the name of one of the voices of the model.")),
    };
    let speed = match o.get("speed").filter(|v| !v.is_null()) {
        None => 1.0,
        Some(v) => {
            let Some(x) = v.as_f64().filter(|x| x.is_finite()) else { return Err(err_param("`speed` must be a number.")) };
            if v1 {
                if !(V1_SPEED_MIN..=V1_SPEED_MAX).contains(&x) {
                    return Err(err_param("`speed` must be between 0.25 and 4.0 (this server speaks between 0.5 and 2.0 and clamps the value to that range)."));
                }
                if plant(8) {
                    x as f32
                } else {
                    (x as f32).clamp(SPEED_MIN, SPEED_MAX)
                }
            } else {
                if !(SPEED_MIN as f64..=SPEED_MAX as f64).contains(&x) {
                    return Err(err_param("`speed` must be between 0.5 and 2.0."));
                }
                x as f32
            }
        }
    };
    let lang = match o.get("lang").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(l)) => Some(catalog::canonical_lang(l).ok_or_else(|| err_param("`lang` must be a language code such as \"pt-BR\"."))?),
        Some(_) => return Err(err_param("`lang` must be a language code such as \"pt-BR\".")),
    };
    let format = if v1 {
        match o.get("response_format").filter(|v| !v.is_null()) {
            None => "wav",
            Some(Value::String(f)) if f.eq_ignore_ascii_case("wav") => "wav",
            Some(Value::String(f)) if f.eq_ignore_ascii_case("pcm") => "pcm",
            Some(Value::String(f)) if plant(5) && f.eq_ignore_ascii_case("mp3") => "wav",
            Some(_) => return Err(err_param("`response_format` must be \"wav\" or \"pcm\": this server has no encoder for mp3, opus, aac or flac.")),
        }
    } else {
        "wav"
    };
    Ok(Parsed { model_field: s("model").unwrap_or("").trim().to_string(), text, voice, speed, lang, keep: o.get("keep").and_then(|v| v.as_bool()).unwrap_or(false), format })
}

/// The catalog entry a request names: its id or display name. A model must be NAMED: there is no default.
fn resolve(st: &AppState, field: &str) -> Result<&'static AudEntry, Bad> {
    if field.is_empty() {
        if plant(4) {
            return catalog::all().into_iter().find(|e| catalog::is_installed(&st.paths.models, e)).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_aud_not_installed", "No audio model is installed."));
        }
        return Err(bad(StatusCode::BAD_REQUEST, "err_aud_model", "Name the model in `model` (an id of the audio models of the Models tab, \"Audio generation\")."));
    }
    let e = catalog::find_loose(field).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_aud_unknown", "That audio model is not in the catalog."))?;
    if !e.available {
        return Err(bad(StatusCode::BAD_REQUEST, "err_aud_unavailable", e.unavailable));
    }
    if !catalog::is_installed(&st.paths.models, e) {
        return Err(bad(StatusCode::NOT_FOUND, "err_aud_not_installed", "That audio model is not installed. Download it in the Models tab, \"Audio generation\"."));
    }
    Ok(e)
}

/// The voice id of the entry a request names (id or label, any case); empty = the first voice of the model.
fn pick_voice(e: &AudEntry, field: Option<&str>) -> Result<String, Bad> {
    match field {
        None => Ok(e.voices.first().map(|v| v.id.to_string()).unwrap_or_default()),
        Some(f) => {
            if let Some(v) = e.voices.iter().find(|v| v.id.eq_ignore_ascii_case(f) || v.label.eq_ignore_ascii_case(f)) {
                return Ok(v.id.to_string());
            }
            if plant(16) {
                return Ok(f.to_string());
            }
            let list = e.voices.iter().map(|v| v.id).collect::<Vec<_>>().join(", ");
            Err(bad(StatusCode::BAD_REQUEST, "err_aud_voice", format!("This model has no voice \"{f}\". Its voices: {list}.")))
        }
    }
}

/// Checks everything that depends on the model and starts the job. Returns the job and the handle of the worker (the `/v1` route waits for
/// it; the `/api` route lets it run).
async fn begin(st: &Shared, p: &Parsed, store: Store) -> Result<(Arc<Job>, tokio::task::JoinHandle<()>), Bad> {
    let speaker = speaker_for(st.port).ok_or_else(err_not_ready)?;
    let e = resolve(st, &p.model_field)?;
    let lang = p.lang.clone().unwrap_or_else(|| "pt-BR".to_string());
    if !catalog::speaks(e, &lang) {
        return Err(err_lang());
    }
    let voice = pick_voice(e, p.voice.as_deref())?;
    if !plant(9) && busy_now(st.port) {
        return Err(err_busy());
    }
    // a picture, a video or a LoRA training uses the same machine
    if crate::imagegen::api::is_busy(st.port) || crate::videogen::api::is_busy(st.port) || crate::lora_job::is_busy(st.port) || crate::recipes::api::blocks_media(st.port) {
        return Err(err_busy());
    }
    if !plant(17) {
        let f = fit_json(e, st.port);
        if f["verdict"] == "no_fit" {
            let (n, a) = (fit::fmt_mb(e.min_ram_mb as f64), fit::fmt_mb(f["available_mb"].as_u64().unwrap_or(0) as f64));
            return Err(Bad { status: StatusCode::BAD_REQUEST, code: "err_aud_ram", en: format!("Not enough free memory: this model needs about {n} and {a} can be used now. Close other programs and try again."), args: vec![n, a] });
        }
    }
    let job = Job::new(e.id, &voice, &lang, p.speed, p.text.chars().count());
    register(st.port, job.clone()).map_err(|_| err_busy())?;
    let dir = catalog::folder_of(&st.paths.models, e.id);
    let req = SpeakRequest { text: p.text.clone(), voice, speed: p.speed, lang };
    let keep = p.keep;
    let handle = tokio::task::spawn_blocking({
        let job = job.clone();
        move || run(job, speaker, dir, req, keep, store)
    });
    Ok((job, handle))
}

/// The worker: runs the engine (a panic is an error, not a crash), encodes the WAV and records the end state.
fn run(job: Arc<Job>, speaker: Arc<dyn Speaker>, dir: std::path::PathBuf, req: SpeakRequest, keep: bool, store: Store) {
    let model = job.model();
    let _work = crate::health::begin("voice", &model); // the mark of the flight recorder
    // the log line names the model and the numbers, never the text
    if plant(15) {
        crate::devpanel::log(format!("[audiogen] {model}, voice {}, speed {}: {}", req.voice, req.speed, req.text));
    } else {
        crate::devpanel::log(format!("[audiogen] {model}, {} characters, voice {}, speed {}, started", req.text.chars().count(), req.voice, req.speed));
    }
    let on = |d: usize, t: usize| job.progress(d, t);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| speaker.speak(&dir, &req, &job.cancel, &on)));
    let fail = |en: String| coded("err_aud_failed", &[&en], format!("Speech generation failed: {en}"));
    if job.cancel.load(Ordering::SeqCst) {
        job.finish("stopped", None, None, 0.0, false);
        crate::devpanel::log(format!("[audiogen] {model} stopped"));
        return;
    }
    match r {
        Err(_) => job.finish("failed", Some(fail("the engine stopped unexpectedly".into())), None, 0.0, false),
        Ok(Err(e)) => job.finish("failed", Some(fail(e)), None, 0.0, false),
        Ok(Ok(audio)) => {
            if audio.samples.is_empty() || audio.sample_rate == 0 {
                job.finish("failed", Some(fail("the engine made no sound".into())), None, 0.0, false);
            } else {
                let seconds = audio.samples.len() as f32 / audio.sample_rate as f32;
                let wav = wav_of(&audio, &model);
                // the recipe is always kept (no audio in it); the audio only when the user asked for it. Nothing of it is logged.
                let recipe = Recipe {
                    id: job.id.clone(),
                    created: crate::history::now(),
                    text: req.text.clone(),
                    model: model.clone(),
                    voice: req.voice.clone(),
                    lang: req.lang.clone(),
                    speed: req.speed,
                    seconds,
                    engine: env!("CARGO_PKG_VERSION").to_string(),
                    has_audio: false,
                    bytes: 0,
                };
                let kept = match store.record(recipe, &wav, keep) {
                    Ok(k) => k,
                    Err(_) => {
                        crate::devpanel::log("[audiogen] the list of speeches could not be updated");
                        false
                    }
                };
                job.finish("done", None, Some(wav), seconds, kept);
            }
        }
    }
    crate::devpanel::log(format!("[audiogen] {model} ended"));
}

// ------------------------------------------------------------------------------------------------ the WAV

/// The WAV of a speech: 16-bit mono PCM with an `INFO` chunk that says the speech is synthetic (`audiogen::wav`). The comment names the model.
pub fn wav_of(a: &Audio, model: &str) -> Vec<u8> {
    let comment = if plant(18) { String::new() } else { format!("Synthetic speech, Buriti, model {model}") };
    crate::audiogen::wav::wav_bytes(a, &comment)
}

/// The data of the chunk `id` of a RIFF/WAVE file (a walk over the chunks, not a text search): `None` when it is not there or is cut.
pub fn chunk_of<'a>(wav: &'a [u8], id: &[u8; 4]) -> Option<&'a [u8]> {
    if wav.len() < 12 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }
    let mut at = 12usize;
    while at + 8 <= wav.len() {
        let len = u32::from_le_bytes([wav[at + 4], wav[at + 5], wav[at + 6], wav[at + 7]]) as usize;
        let body = at + 8;
        let end = body.checked_add(len)?;
        if &wav[at..at + 4] == id {
            return wav.get(body..end.min(wav.len()));
        }
        at = end.checked_add(len % 2)?;
    }
    None
}

/// A response that carries audio: the type, `nosniff`, the synthetic mark, no cache.
fn audio_response(bytes: Vec<u8>, content_type: &'static str, name: &str, rate: u32) -> Response {
    let ct = if plant(6) { "text/html" } else { content_type };
    let mut r = (StatusCode::OK, bytes).into_response();
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if !plant(1) {
        h.insert("x-buriti-synthetic", HeaderValue::from_static("1"));
    }
    h.insert("x-buriti-sample-rate", HeaderValue::from(rate));
    if let Ok(v) = HeaderValue::from_str(&format!("inline; filename=\"{name}\"")) {
        h.insert(header::CONTENT_DISPOSITION, v);
    }
    r
}

// ------------------------------------------------------------------------------------------------ /api routes

fn device_store(st: &Shared, headers: &HeaderMap) -> Store {
    Store::of(&crate::lan::history_store(st, headers))
}

fn entry_json(e: &AudEntry, st: &Shared, running: &[String], active_model: Option<&str>) -> Value {
    let voices: Vec<Value> = e.voices.iter().map(|v| json!({ "id": v.id, "label": v.label, "gender": v.gender })).collect();
    json!({
        "id": e.id, "name": e.name, "family": e.family, "license": e.license, "license_url": e.license_url, "license_note": e.license_note,
        "credits": e.credits, "maker_request": e.maker_request, "size": e.total_size(), "ram_mb": e.min_ram_mb, "files": e.files.len(),
        "langs": e.langs, "planned": e.planned, "voices": voices, "sample_rate": e.sample_rate, "speed_note": e.speed_note,
        "experimental": e.experimental, "native": true, "available": e.available, "unavailable": e.unavailable,
        "installed": catalog::is_installed(&st.paths.models, e), "installing": running.contains(&job_id(e.id)),
        "speaking": active_model == Some(e.id), "fit": fit_json(e, st.port),
    })
}

async fn models_route(State(st): State<Shared>) -> Json<Value> {
    let running: Vec<String> = st.downloads.list().into_iter().filter(|p| p.state == "running").map(|p| p.id).collect();
    let active = jobs_of(st.port).into_iter().find(|j| j.is_active()).map(|j| j.model());
    let entries: Vec<Value> = catalog::all().into_iter().map(|e| entry_json(e, &st, &running, active.as_deref())).collect();
    Json(json!({
        "ready": speaker_for(st.port).is_some(), "busy": active.is_some(), "entries": entries, "text_max": TEXT_MAX_CHARS,
        "speed_min": SPEED_MIN, "speed_max": SPEED_MAX, "apache_url": catalog::license_apache_url(),
    }))
}

#[derive(serde::Deserialize)]
struct IdBody {
    id: String,
}

/// The files of a download. `base`: the fake server of the tests (`BURITI_HF_BASE`), which replaces the Hugging Face origin.
pub fn specs_of(e: &AudEntry, base: Option<&str>) -> Vec<PartSpec> {
    e.files
        .iter()
        .map(|f| {
            let url = match (base, f.url.strip_prefix(crate::hf::PUBLIC_BASE)) {
                (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
                _ => f.url.to_string(),
            };
            PartSpec { url, name: f.name.to_string(), size: f.size, sha256: f.sha256.to_string() }
        })
        .collect()
}

fn plan_error() -> ApiErr {
    (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid."))
}

async fn download_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(plan_error)?;
    if !e.available {
        return Err(bad(StatusCode::BAD_REQUEST, "err_aud_unavailable", e.unavailable).api());
    }
    // a folder of this name that is not complete (an old interrupted copy) is not an installed model: clear it so the download can start
    let dir = catalog::folder_of(&st.paths.models, e.id);
    if dir.exists() && !catalog::is_installed(&st.paths.models, e) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let job = job_id(e.id);
    st.downloads
        .start_folder_root("audiogen", "audiogen", st.paths.clone(), job.clone(), e.id.to_string(), specs_of(e, crate::hf::test_origin().map(|u| u.origin().ascii_serialization()).as_deref()), None)
        .map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": job })))
}

async fn delete_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(plan_error)?;
    let in_use = || (StatusCode::CONFLICT, coded("err_aud_in_use", &[], "This model is speaking now. Stop it first."));
    if jobs_of(st.port).iter().any(|j| j.is_active() && j.model() == e.id) {
        return Err(in_use());
    }
    if st.downloads.list().iter().any(|p| p.id == job_id(e.id) && p.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let root = st.paths.models.join("audiogen");
    let mut existed = false;
    for p in [root.join(e.id), root.join(format!("{}.partdir", e.id))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            existed = true;
            std::fs::remove_dir_all(&p).map_err(|er| (StatusCode::BAD_REQUEST, crate::errcode::coded_owned("err_dl_io", vec![er.to_string()], format!("Could not read or write the file: {er}"))))?;
        }
    }
    Ok(Json(json!({ "removed": existed })))
}

async fn speak_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiErr> {
    let p = parse(&b, "text", false).map_err(Bad::api)?;
    let store = device_store(&st, &headers);
    let (job, _handle) = begin(&st, &p, store).await.map_err(Bad::api)?;
    Ok(Json(job.status_json()))
}

fn store_fail(m: String) -> ApiErr {
    (StatusCode::BAD_REQUEST, m)
}

fn meta_json(m: &store::Meta) -> Value {
    // newest first; the audio itself is fetched one by one (`file/{id}`)
    let items: Vec<Value> = m.items.iter().rev().map(|r| serde_json::to_value(r).unwrap_or(Value::Null)).collect();
    json!({ "keep_audio": m.keep_audio, "cap_mb": m.cap_mb, "used_bytes": m.used_bytes(), "trimmed": m.trimmed, "items": items, "cap_mb_max": store::CAP_MB_MAX })
}

async fn jobs_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let list: Vec<Value> = jobs_of(st.port).iter().map(|j| j.status_json()).collect();
    let m = device_store(&st, &headers).load().map_err(store_fail)?;
    let mut v = meta_json(&m);
    v["jobs"] = Value::Array(list);
    v["busy"] = json!(busy_now(st.port));
    Ok(Json(v))
}

async fn stop_route(State(st): State<Shared>) -> Json<Value> {
    let stopping = jobs_of(st.port).iter().any(|j| j.stop());
    Json(json!({ "stopping": stopping }))
}

async fn file_route(State(st): State<Shared>, headers: HeaderMap, AxPath(id): AxPath<String>) -> Result<Response, ApiErr> {
    let missing = || (StatusCode::NOT_FOUND, coded("err_aud_item", &[], "That audio is not in your list."));
    if !plant(2) && !store::valid_id(&id) {
        return Err(missing());
    }
    let name = format!("buriti-speech-{}.wav", id.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>());
    // a job of this run first (its audio is in memory), then a kept recipe
    if let Some(wav) = jobs_of(st.port).into_iter().find(|j| j.id == id).and_then(|j| j.lock().wav.clone()) {
        return Ok(audio_response((*wav).clone(), "audio/wav", &name, rate_of(&wav)));
    }
    match device_store(&st, &headers).audio(&id) {
        Ok(wav) => Ok(audio_response(wav.clone(), "audio/wav", &name, rate_of(&wav))),
        Err(m) if crate::errcode::code_of(&m).as_deref() == Some("err_aud_item") => Err((StatusCode::NOT_FOUND, coded("err_aud_no_result", &[], "There is no audio for this speech."))),
        Err(m) => Err(store_fail(m)),
    }
}

/// The sample rate written in the `fmt ` chunk of a WAV made by `wav_bytes` (24000 when it cannot be read).
fn rate_of(wav: &[u8]) -> u32 {
    wav.get(24..28).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).filter(|r| *r > 0).unwrap_or(24_000)
}

#[derive(serde::Deserialize)]
struct SettingsBody {
    keep_audio: Option<bool>,
    cap_mb: Option<u64>,
}

async fn settings_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<SettingsBody>) -> Result<Json<Value>, ApiErr> {
    let m = device_store(&st, &headers).set_settings(b.keep_audio, b.cap_mb).map_err(store_fail)?;
    Ok(Json(meta_json(&m)))
}

async fn item_delete_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let removed = device_store(&st, &headers).delete(&b.id).map_err(store_fail)?;
    Ok(Json(json!({ "removed": removed })))
}

async fn items_delete_all_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let n = device_store(&st, &headers).delete_all().map_err(store_fail)?;
    Ok(Json(json!({ "removed": n })))
}

// ------------------------------------------------------------------------------------------------ /v1/audio/speech

/// Fields of the OpenAI route that this server does not implement: refused, never ignored. (`instructions` is IGNORED on purpose and says
/// so in the docs: these models have no way to take a style instruction.)
const V1_REFUSED: &[&str] = &["stream"];

/// Stops the job when the client goes away before the audio is done.
struct CancelOnDrop(Option<Arc<Job>>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(j) = self.0.take() {
            j.stop();
        }
    }
}

/// `POST /v1/audio/speech` (OpenAI shape). Behind the `/v1` guard (API key + loopback `Host`).
pub async fn v1_speech(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Value>) -> Response {
    match v1_inner(&st, &headers, b).await {
        Ok(r) => r,
        Err(e) => e.v1(),
    }
}

async fn v1_inner(st: &Shared, headers: &HeaderMap, b: Value) -> Result<Response, Bad> {
    if let Some(o) = b.as_object() {
        if let Some(k) = V1_REFUSED.iter().find(|k| o.get(**k).is_some_and(|v| !v.is_null())) {
            return Err(err_param(format!("`{k}` is not supported by this server.")));
        }
        match o.get("stream_format").filter(|v| !v.is_null()) {
            None => {}
            Some(Value::String(f)) if f == "audio" => {}
            Some(_) => return Err(err_param("`stream_format` must be \"audio\": the audio is sent whole, not as events.")),
        }
    }
    let p = parse(&b, "input", true)?;
    let store = device_store(st, headers);
    let (job, handle) = begin(st, &p, store).await?;
    let mut guard = CancelOnDrop(Some(job.clone()));
    let _ = handle.await;
    guard.0 = None;
    let (state, error, wav) = {
        let g = job.lock();
        (g.state, g.error.clone(), g.wav.clone())
    };
    match (state, wav) {
        ("done", Some(wav)) => {
            let rate = rate_of(&wav);
            if p.format == "pcm" {
                // raw 16-bit little-endian mono: the data chunk of the WAV
                let pcm = chunk_of(&wav, b"data").unwrap_or(&[]).to_vec();
                Ok(audio_response(pcm, "audio/pcm", "speech.pcm", rate))
            } else {
                Ok(audio_response((*wav).clone(), "audio/wav", "speech.wav", rate))
            }
        }
        ("stopped", _) => Err(bad(StatusCode::SERVICE_UNAVAILABLE, "err_aud_stopped", "The speech was stopped.")),
        _ => Err(bad(StatusCode::INTERNAL_SERVER_ERROR, "err_aud_failed", crate::errcode::english(&error.unwrap_or_default()))),
    }
}
