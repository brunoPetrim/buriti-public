//! Routes of image generation. Merged by ONE line in `server.rs` (`.merge(crate::imagegen::api::routes())`) and ONE route in the `/v1`
//! router (`POST /v1/images/generations`).
//!
//! * `GET  /api/imagegen/catalog`   the models (installed, installing, fit verdict, licence, speed note) and whether an engine exists
//! * `POST /api/imagegen/download`  `{ "id" }` starts the folder download (job `imagegen:<id>`, kind `imagegen`)
//! * `POST /api/imagegen/delete`    `{ "id" }` removes `models/imagegen/<id>` (refused while that model generates or downloads)
//! * `POST /api/imagegen/generate`  starts a job: ONE at a time (409 `err_img_busy` otherwise)
//! * `GET  /api/imagegen/status`    state, stage, step, steps, elapsed, error, seed
//! * `POST /api/imagegen/stop`      sets the cancel flag the backend honours between steps and between VAE blocks
//! * `GET  /api/imagegen/result`    the PNG of the last finished job (`image/png`)
//! * `POST /v1/images/generations`  the OpenAI shape (API key; `b64_json` only; `n` = 1)
//!
//! Network class (`lan.rs::classify`): everything under `/api/` is `Kind::Api` (a paired device with its session may generate; the
//! real session token never comes in from the network) and `/v1/` is `Kind::Api` too. Nothing here needs the loopback-only class.
//!
//! Nothing is stored: the prompt is never logged and the picture is never written anywhere (only kept in memory as the "last result" for
//! the Save button, replaced by the next job). The model is loaded by the backend for the request and freed before it returns.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::{Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};

use super::{
    blocklist,
    catalog::{self, ImgEntry},
    gallery::{self, Gallery, Recipe},
    png, GenRequest, ImageBackend, Progress,
};
use crate::{
    download::PartSpec,
    errcode::coded,
    fit::{self, Machine},
    server::{AppState, Shared},
};

type ApiErr = (StatusCode, String);

/// The longest prompt (and negative prompt) accepted, in characters. The text encoder reads 77 tokens; the rest is cut by the engine.
pub const PROMPT_MAX_CHARS: usize = 4000;
/// The most steps a request may ask for.
pub const STEPS_MAX: u32 = 50;
/// Seeds are kept below 2^53 so that a JavaScript number carries them exactly.
pub const SEED_MAX: u64 = (1u64 << 53) - 1;

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/imagegen/catalog", get(catalog_route))
        .route("/imagegen/download", post(download_route))
        .route("/imagegen/delete", post(delete_route))
        .route("/imagegen/generate", post(generate_route).layer(axum::extract::DefaultBodyLimit::max(64 * 1024)))
        .route("/imagegen/status", get(status_route))
        .route("/imagegen/stop", post(stop_route))
        .route("/imagegen/result", get(result_route))
        .route("/imagegen/gallery", get(gallery_route))
        .route("/imagegen/gallery/settings", post(gallery_settings_route))
        .route("/imagegen/gallery/image", get(gallery_image_route))
        .route("/imagegen/gallery/delete", post(gallery_delete_route))
        .route("/imagegen/gallery/delete-all", post(gallery_delete_all_route))
        .route("/imagegen/notice", post(notice_route))
}

/// The history store of the device that made the request (`lan::history_store`: the owner's, or a separate one for a device of the
/// network unless the owner shared the history) and the folder that names this device.
fn device_of(st: &Shared, headers: &HeaderMap) -> (Gallery, std::path::PathBuf) {
    let h = crate::lan::history_store(st, headers);
    (Gallery::of(&h), h.dir().to_path_buf())
}

/// The job id of the downloads list for a catalog id (kind `imagegen`).
pub fn job_id(id: &str) -> String {
    format!("imagegen:{id}")
}

// ------------------------------------------------------------------------------------------------ the one job

struct Inner {
    state: &'static str,
    stage: &'static str,
    step: u32,
    steps: u32,
    started: Instant,
    ended: Option<Instant>,
    error: Option<String>,
    seed: u64,
    model: String,
    width: u32,
    height: u32,
    png: Option<Arc<Vec<u8>>>,
    id: u64,
}

/// The job of one server (the last one, running or over).
pub struct Job {
    /// the device that started it: only that device sees its state and its picture (the folder of its history)
    scope: std::path::PathBuf,
    cancel: AtomicBool,
    inner: Mutex<Inner>,
}

static JOB_IDS: AtomicU64 = AtomicU64::new(1);

fn jobs() -> &'static Mutex<HashMap<u16, Arc<Job>>> {
    static J: OnceLock<Mutex<HashMap<u16, Arc<Job>>>> = OnceLock::new();
    J.get_or_init(|| Mutex::new(HashMap::new()))
}

fn current(port: u16) -> Option<Arc<Job>> {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).get(&port).cloned()
}

impl Job {
    fn new(model: &str, seed: u64, width: u32, height: u32, steps: u32, scope: std::path::PathBuf) -> Arc<Job> {
        Arc::new(Job {
            scope,
            cancel: AtomicBool::new(false),
            inner: Mutex::new(Inner { state: "running", stage: "text", step: 0, steps, started: Instant::now(), ended: None, error: None, seed, model: model.to_string(), width, height, png: None, id: JOB_IDS.fetch_add(1, Ordering::SeqCst) }),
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

    fn progress(&self, p: Progress) {
        let mut g = self.lock();
        g.stage = p.stage;
        g.step = p.step;
        g.steps = p.steps.max(1);
    }

    fn finish(&self, state: &'static str, error: Option<String>, png: Option<Vec<u8>>) {
        let mut g = self.lock();
        g.state = state;
        g.ended = Some(Instant::now());
        g.error = error;
        g.png = png.map(Arc::new);
    }

    /// Asks the backend to stop (honoured between steps and between VAE blocks).
    fn stop(&self) -> bool {
        let mut g = self.lock();
        if !matches!(g.state, "running" | "stopping") {
            return false;
        }
        g.state = "stopping";
        drop(g);
        if !super::plant(4) {
            self.cancel.store(true, Ordering::SeqCst);
        }
        true
    }

    fn status_json(&self) -> Value {
        let g = self.lock();
        let end = g.ended.unwrap_or_else(Instant::now);
        json!({
            "state": g.state, "stage": g.stage, "step": g.step, "steps": g.steps, "elapsed_ms": end.duration_since(g.started).as_millis() as u64,
            "error": g.error, "seed": g.seed, "model": g.model, "width": g.width, "height": g.height, "has_result": g.png.is_some(), "job": g.id,
        })
    }
}

/// Registers `job` as the one of this server unless another is still running (`Err`).
fn register(port: u16, job: Arc<Job>) -> Result<(), ()> {
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    if !super::plant(7) && m.get(&port).is_some_and(|j| j.is_active()) {
        return Err(());
    }
    m.insert(port, job);
    Ok(())
}

/// The job of this server, only when it belongs to the device that asks.
fn current_for(port: u16, scope: &std::path::Path) -> Option<Arc<Job>> {
    current(port).filter(|j| j.scope == scope || super::plant(21))
}

fn busy_now(port: u16) -> bool {
    current(port).is_some_and(|j| j.is_active())
}

/// A Create image job runs on this server (the image comparison does not start on top of it).
pub fn is_busy(port: u16) -> bool {
    busy_now(port)
}

// ------------------------------------------------------------------------------------------------ errors

/// A refusal: HTTP status, code, arguments and the English text. `/api` answers it as a coded message (translated by the page); `/v1`
/// answers the English text only (project rule: the errors of `/v1` are English and do not go through `tm()`).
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
        let kind = if self.status.is_server_error() { "server_error" } else { "invalid_request_error" };
        let mut r = crate::openai::oai_err(self.status, kind, self.en);
        if self.code == "err_img_busy" {
            r.headers_mut().insert(header::RETRY_AFTER, header::HeaderValue::from_static("5"));
        }
        r
    }
}

fn err_not_ready() -> Bad {
    bad(StatusCode::SERVICE_UNAVAILABLE, "err_img_not_ready", "Image generation is not available in this build yet.")
}

fn err_busy() -> Bad {
    bad(StatusCode::CONFLICT, "err_img_busy", "An image is already being generated. Wait until it ends or stop it.")
}

fn err_param(en: impl Into<String>) -> Bad {
    bad(StatusCode::BAD_REQUEST, "err_img_param", en)
}

// ------------------------------------------------------------------------------------------------ memory

#[cfg(test)]
pub static RAM_OVERRIDE: Mutex<Vec<(u16, u64, Option<u64>)>> = Mutex::new(Vec::new());

/// Total and available RAM in MiB (the same reading the other tabs use).
fn ram_now(port: u16) -> (u64, Option<u64>) {
    #[cfg(test)]
    if let Some((_, t, a)) = RAM_OVERRIDE.lock().unwrap().iter().rev().find(|(p, _, _)| *p == port) {
        return (*t, *a);
    }
    let _ = port;
    fit::machine_ram(0)
}

/// Total RAM in MiB (0 = unknown), with the test override of `ram_now`.
pub(crate) fn ram_total_mb(port: u16) -> u64 {
    ram_now(port).0
}

/// The fit verdict of one model for this computer, in the shape of the other tabs' `fit` (so the page draws the same chip). The model is
/// loaded for the request and freed right after, so what counts is the memory free NOW.
pub fn fit_json(e: &ImgEntry, port: u16) -> Value {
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
    pub prompt: String,
    pub negative: Option<String>,
    pub size: Option<u32>,
    pub steps: Option<u32>,
    pub seed: Option<u64>,
    pub guidance: Option<f32>,
    pub keep_prompt: bool,
    /// `true` (the default) = the small decoder when the model ships one; `decoder: "full"` asks for the full decoder
    pub fast_decode: bool,
}

fn as_u64(v: &Value, what: &str) -> Result<u64, Bad> {
    v.as_u64().ok_or_else(|| err_param(format!("`{what}` must be a whole number.")))
}

/// Reads and checks the fields common to both routes. The fields that depend on the model (sizes, steps default) are checked in `finish`.
pub fn parse(b: &Value) -> Result<Parsed, Bad> {
    let Some(o) = b.as_object() else { return Err(err_param("The request body must be a JSON object.")) };
    let s = |k: &str| o.get(k).and_then(|v| v.as_str());
    if o.get("prompt").is_some_and(|v| !v.is_string()) {
        return Err(bad(StatusCode::BAD_REQUEST, "err_img_prompt", "`prompt` must be text."));
    }
    let prompt = s("prompt").unwrap_or("").trim().to_string();
    if prompt.is_empty() || prompt.chars().count() > PROMPT_MAX_CHARS {
        return Err(bad(StatusCode::BAD_REQUEST, "err_img_prompt", format!("Write a prompt of 1 to {PROMPT_MAX_CHARS} characters.")));
    }
    if blocklist::is_blocked(&prompt) {
        crate::devpanel::log("[imagegen] a request was refused by the text rules");
        return Err(bad(StatusCode::BAD_REQUEST, "err_img_blocked", "This text asks for a kind of picture that Buriti does not draw. Change the text and try again."));
    }
    let negative = match o.get("negative_prompt") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) if n.chars().count() <= PROMPT_MAX_CHARS => Some(n.trim().to_string()).filter(|n| !n.is_empty()),
        Some(_) => return Err(bad(StatusCode::BAD_REQUEST, "err_img_prompt", format!("`negative_prompt` must be text of at most {PROMPT_MAX_CHARS} characters."))),
    };
    // size: "256x256" (a string, the OpenAI way) or `width` and `height`; only squares are offered
    let mut size = None;
    if let Some(v) = o.get("size").filter(|v| !v.is_null()) {
        let Some(t) = v.as_str() else { return Err(err_param("`size` must be a text like \"512x512\".")) };
        let (w, h) = t.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))).ok_or_else(|| err_param("`size` must be like \"512x512\"."))?;
        if w != h {
            return Err(err_param("Only square pictures are offered: use a size like \"512x512\"."));
        }
        size = Some(w);
    } else if let (Some(w), Some(h)) = (o.get("width").filter(|v| !v.is_null()), o.get("height").filter(|v| !v.is_null())) {
        let (w, h) = (as_u64(w, "width")?, as_u64(h, "height")?);
        if w != h {
            return Err(err_param("Only square pictures are offered: width and height must be equal."));
        }
        size = Some(w.min(u32::MAX as u64) as u32);
    }
    let steps = match o.get("steps").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = as_u64(v, "steps")?;
            if n == 0 || n > STEPS_MAX as u64 {
                return Err(err_param(format!("`steps` must be between 1 and {STEPS_MAX}.")));
            }
            Some(n as u32)
        }
    };
    let seed = match o.get("seed").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = as_u64(v, "seed")?;
            if n > SEED_MAX {
                return Err(err_param(format!("`seed` must be between 0 and {SEED_MAX}.")));
            }
            Some(n)
        }
    };
    let guidance = match o.get("guidance").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_f64() {
            Some(g) if g.is_finite() && (0.0..=20.0).contains(&g) => Some(g as f32),
            _ => return Err(err_param("`guidance` must be a number between 0 and 20.")),
        },
    };
    let fast_decode = match o.get("decoder").filter(|v| !v.is_null()) {
        None => true,
        Some(Value::String(d)) if d == "fast" => true,
        Some(Value::String(d)) if d == "full" => false,
        Some(_) => return Err(err_param("`decoder` must be \"fast\" or \"full\".")),
    };
    Ok(Parsed { model_field: s("model").unwrap_or("").trim().to_string(), prompt, negative, size, steps, seed, guidance, keep_prompt: o.get("keep_prompt").and_then(|v| v.as_bool()).unwrap_or(false), fast_decode })
}

pub fn random_seed() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut z = t ^ N.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::SeqCst) ^ ((std::process::id() as u64) << 32);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) % (1 << 32)
}

/// The catalog entry a request names: its id, name or file; empty = the first installed model.
fn resolve(st: &AppState, field: &str) -> Result<&'static ImgEntry, Bad> {
    if field.is_empty() {
        return catalog::all().into_iter().find(|e| catalog::is_installed(&st.paths.models, e)).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_img_not_installed", "No image model is installed. Download one in the Models tab, \"Image generation\"."));
    }
    let e = catalog::find_loose(field).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_img_unknown", "That image model is not in the catalog."))?;
    if !catalog::is_installed(&st.paths.models, e) {
        return Err(bad(StatusCode::NOT_FOUND, "err_img_not_installed", "That image model is not installed. Download it in the Models tab, \"Image generation\"."));
    }
    Ok(e)
}

/// Checks everything that depends on the model and starts the job. Returns the job and the handle of the worker (the `/v1` route waits
/// for it; the `/api` route lets it run).
async fn begin(st: &Shared, p: Parsed, gallery: Gallery, scope: std::path::PathBuf) -> Result<(Arc<Job>, tokio::task::JoinHandle<()>), Bad> {
    let backend = super::backend_for(st.port).ok_or_else(err_not_ready)?;
    let e = resolve(st, &p.model_field)?;
    let size = p.size.unwrap_or(e.default_size);
    if !super::plant(3) && !e.sizes.contains(&size) {
        let list = e.sizes.iter().map(|s| format!("{s}x{s}")).collect::<Vec<_>>().join(", ");
        return Err(err_param(format!("This model draws pictures of {list}.")));
    }
    let steps = p.steps.unwrap_or(e.default_steps);
    if steps > e.max_steps {
        return Err(err_param(format!("This model draws in 1 to {} steps.", e.max_steps)));
    }
    if busy_now(st.port) && !super::plant(7) {
        return Err(err_busy());
    }
    // an image comparison (Compare, Images tab) draws one picture at a time with the same engine
    if crate::compare::images::blocks_others(st.port) || crate::recipes::api::blocks_media(st.port) {
        return Err(err_busy());
    }
    // a video comparison (Compare, Video tab) or a LoRA training (or its side-by-side answer) uses the same machine
    if (!crate::videogen::plant(24) && crate::compare::video::blocks_others(st.port)) || crate::lora_job::is_busy(st.port) {
        return Err(err_busy());
    }
    // a video is being made with the same machine
    if !crate::videogen::plant(21) && crate::videogen::api::is_busy(st.port) {
        return Err(err_busy());
    }
    if !super::plant(8) {
        let f = fit_json(e, st.port);
        if f["verdict"] == "no_fit" {
            let (n, a) = (fit::fmt_mb(e.min_ram_mb as f64), fit::fmt_mb(f["available_mb"].as_u64().unwrap_or(0) as f64));
            return Err(Bad { status: StatusCode::BAD_REQUEST, code: "err_img_ram", en: format!("Not enough free memory: this model needs about {n} and {a} can be used now. Close other programs and try again."), args: vec![n, a] });
        }
    }
    let seed = p.seed.unwrap_or_else(random_seed);
    let req = GenRequest { prompt: p.prompt.clone(), negative_prompt: p.negative.clone(), width: size, height: size, steps, seed, guidance: p.guidance.unwrap_or(e.guidance), fast_decode: p.fast_decode };
    let job = Job::new(e.id, seed, size, size, steps, scope);
    register(st.port, job.clone()).map_err(|_| err_busy())?;
    let dir = catalog::folder_of(&st.paths.models, e.id);
    let keep = if super::plant(11) { true } else { p.keep_prompt };
    let history_dir = st.paths.history.clone();
    let rl = crate::runlog::current(); // the worker runs on another thread: the source of the request goes along
    let handle = tokio::task::spawn_blocking({
        let job = job.clone();
        move || run(job, backend, dir, req, keep, history_dir, gallery, rl)
    });
    Ok((job, handle))
}

/// The worker: runs the backend (a panic is an error, not a crash), encodes the PNG and records the end state.
#[allow(clippy::too_many_arguments)]
fn run(job: Arc<Job>, backend: Arc<dyn ImageBackend>, dir: std::path::PathBuf, req: GenRequest, keep_prompt: bool, history_dir: std::path::PathBuf, gallery: Gallery, rl: crate::runlog::Ctx) {
    // the log line names the model and the numbers, never the prompt
    let model = job.model();
    // the run log: the model, the numbers and how it ended, never the prompt
    let _work = crate::health::begin("picture", &model); // the mark of the flight recorder
    let t0 = std::time::Instant::now();
    let log_run = |outcome: &'static str, code: &str| {
        if crate::runlog::enabled() {
            let mut r = crate::runlog::Run::new("image");
            (r.source, r.route) = (rl.source, rl.route);
            r.model = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| model.clone());
            r.model_id = model.clone();
            r.engine = "own".to_string();
            r.processor = "cpu".to_string();
            r.total_ms = Some(t0.elapsed().as_millis() as u64);
            r.extra = vec![("steps", f64::from(req.steps)), ("width", f64::from(req.width)), ("height", f64::from(req.height))];
            r.outcome = outcome;
            r.error_code = code.to_string();
            crate::runlog::record(r);
        }
    };
    if super::plant(5) {
        crate::devpanel::log(format!("[imagegen] {model} {}x{}, {} steps: {}", req.width, req.height, req.steps, req.prompt));
    } else {
        crate::devpanel::log(format!("[imagegen] {model} {}x{}, {} steps, started", req.width, req.height, req.steps));
    }
    let on = |p: Progress| job.progress(p);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.generate(&dir, &req, &job.cancel, &on)));
    let fail = |en: String| coded("err_img_failed", &[&en], format!("Image generation failed: {en}"));
    if job.cancel.load(Ordering::SeqCst) {
        job.finish("stopped", None, None);
        crate::devpanel::log(format!("[imagegen] {model} stopped"));
        log_run("cancelled", "");
        return;
    }
    let mut end: (&'static str, &str) = ("ok", "");
    match r {
        Err(_) => {
            end = ("error", "err_img_failed");
            job.finish("failed", Some(fail("the engine stopped unexpectedly".into())), None)
        }
        Ok(Err(e)) => {
            end = ("error", "err_img_failed");
            job.finish("failed", Some(fail(e)), None)
        }
        Ok(Ok(res)) => match png::encode(&res.rgb, res.width, res.height, keep_prompt.then_some(req.prompt.as_str())) {
            Ok(bytes) => {
                if super::plant(9) {
                    let _ = std::fs::create_dir_all(&history_dir);
                    let _ = std::fs::write(history_dir.join("image.png"), &bytes);
                }
                // the recipe is always kept (no picture in it); the picture only when the user switched that on. Nothing of it is logged.
                let recipe = Recipe {
                    id: crate::history::HistoryStore::new_id(),
                    created: crate::history::now(),
                    prompt: req.prompt.clone(),
                    negative: req.negative_prompt.clone(),
                    seed: req.seed,
                    steps: req.steps,
                    guidance: req.guidance,
                    model: model.clone(),
                    size: req.width,
                    engine: env!("CARGO_PKG_VERSION").to_string(),
                    has_image: false,
                    bytes: 0,
                };
                if gallery.record(recipe, &bytes).is_err() {
                    crate::devpanel::log("[imagegen] the picture list could not be updated");
                }
                job.finish("done", None, Some(bytes))
            }
            Err(e) => {
                end = ("error", "err_img_failed");
                job.finish("failed", Some(fail(e)), None)
            }
        },
    }
    log_run(end.0, end.1);
    if super::plant(5) {
        crate::devpanel::log(format!("[imagegen] {model} ended: {}", req.prompt));
    } else {
        crate::devpanel::log(format!("[imagegen] {model} ended"));
    }
}

// ------------------------------------------------------------------------------------------------ /api routes

async fn catalog_route(State(st): State<Shared>) -> Json<Value> {
    let running: Vec<String> = st.downloads.list().into_iter().filter(|p| p.state == "running").map(|p| p.id).collect();
    let job = current(st.port).filter(|j| j.is_active());
    let entries: Vec<Value> = catalog::all()
        .into_iter()
        .map(|e| {
            json!({
                "id": e.id, "name": e.name, "family": e.family, "license": e.license, "license_url": e.license_url,
                "license_note": e.license_note, "size": e.total_size(), "ram_mb": e.min_ram_mb, "files": e.files.len(), "steps": e.default_steps, "max_steps": e.max_steps, "default_size": e.default_size,
                "sizes": e.sizes, "guidance": e.guidance, "speed_note": e.speed_note, "experimental": catalog::is_experimental(e), "native": true, "fast_decoder": e.has_fast_decoder(),
                "installed": catalog::is_installed(&st.paths.models, e), "installing": running.contains(&job_id(e.id)),
                "generating": job.as_ref().is_some_and(|j| j.model() == e.id),
                "fit": fit_json(e, st.port),
            })
        })
        .collect();
    Json(json!({ "ready": super::backend_for(st.port).is_some(), "busy": job.is_some(), "entries": entries, "steps_max": STEPS_MAX, "prompt_max": PROMPT_MAX_CHARS, "seed_max": SEED_MAX }))
}

#[derive(serde::Deserialize)]
struct IdBody {
    id: String,
}

/// The files of a download. `base`: the fake server of the tests (`BURITI_HF_BASE`), which replaces the Hugging Face origin.
pub fn specs_of(e: &ImgEntry, base: Option<&str>) -> Vec<PartSpec> {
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

async fn download_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))?;
    // a folder of this name that is not complete (an old interrupted copy) is not an installed model: clear it so the download can start
    let dir = catalog::folder_of(&st.paths.models, e.id);
    if dir.exists() && !catalog::is_installed(&st.paths.models, e) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let job = job_id(e.id);
    st.downloads.start_folder_root("imagegen", "imagegen", st.paths.clone(), job.clone(), e.id.to_string(), specs_of(e, crate::hf::test_origin().map(|u| u.origin().ascii_serialization()).as_deref()), None).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": job })))
}

async fn delete_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))?;
    if !super::plant(10) && current(st.port).is_some_and(|j| j.is_active() && j.model() == e.id) {
        return Err((StatusCode::CONFLICT, coded("err_img_in_use", &[], "This model is generating a picture now. Stop it first.")));
    }
    if crate::compare::images::uses_model(e.id) {
        return Err((StatusCode::CONFLICT, coded("err_img_in_use", &[], "This model is generating a picture now. Stop it first.")));
    }
    if st.downloads.list().iter().any(|p| p.id == job_id(e.id) && p.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let root = st.paths.models.join("imagegen");
    let mut existed = false;
    for p in [root.join(e.id), root.join(format!("{}.partdir", e.id))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            existed = true;
            std::fs::remove_dir_all(&p).map_err(|er| (StatusCode::BAD_REQUEST, crate::errcode::coded_owned("err_dl_io", vec![er.to_string()], format!("Could not read or write the file: {er}"))))?;
        }
    }
    Ok(Json(json!({ "removed": existed })))
}

async fn generate_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiErr> {
    let p = parse(&b).map_err(Bad::api)?;
    let (g, scope) = device_of(&st, &headers);
    let (job, _handle) = begin(&st, p, g, scope).await.map_err(Bad::api)?;
    Ok(Json(job.status_json()))
}

async fn status_route(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let (_, scope) = device_of(&st, &headers);
    Json(current_for(st.port, &scope).map(|j| j.status_json()).unwrap_or_else(|| json!({ "state": "idle", "stage": "", "step": 0, "steps": 0, "elapsed_ms": 0, "error": null, "seed": null, "model": null, "has_result": false, "job": 0 })))
}

async fn stop_route(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let (_, scope) = device_of(&st, &headers);
    let stopping = current_for(st.port, &scope).is_some_and(|j| j.stop());
    Json(json!({ "stopping": stopping }))
}

async fn result_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Response, ApiErr> {
    let (_, scope) = device_of(&st, &headers);
    let png = current_for(st.port, &scope).and_then(|j| j.lock().png.clone());
    match png {
        Some(b) => Ok(([(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "no-store")], (*b).clone()).into_response()),
        None => Err((StatusCode::NOT_FOUND, coded("err_img_no_result", &[], "There is no picture yet."))),
    }
}

// ------------------------------------------------------------------------------------------------ /v1/images/generations

/// Fields of the OpenAI route that this server does not implement: refused, never ignored.
const V1_REFUSED: &[&str] = &["quality", "style", "background", "output_format", "output_compression", "moderation", "image", "mask", "partial_images", "stream"];

/// Stops the job when the client goes away before the picture is done.
struct CancelOnDrop(Option<Arc<Job>>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(j) = self.0.take() {
            j.stop();
        }
    }
}

/// `POST /v1/images/generations` (OpenAI shape). Behind the `/v1` guard (API key + loopback `Host`).
pub async fn v1_generate(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Value>) -> Response {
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
        if !super::plant(1) {
            match o.get("n").filter(|v| !v.is_null()) {
                None => {}
                Some(v) if v.as_u64() == Some(1) => {}
                Some(_) => return Err(err_param("Only `n` = 1 is supported: one picture per request.")),
            }
        }
        if !super::plant(6) {
            match o.get("response_format").and_then(|v| v.as_str()) {
                None | Some("b64_json") => {}
                Some(_) => return Err(err_param("Only `response_format` = \"b64_json\" is supported: this server stores nothing, so there is no URL to give.")),
            }
        }
    }
    let p = parse(&b)?;
    let (g, scope) = device_of(st, headers);
    let (job, handle) = begin(st, p, g, scope).await?;
    let mut guard = CancelOnDrop(Some(job.clone()));
    let _ = handle.await;
    guard.0 = None;
    let (state, error, png, seed) = {
        let g = job.lock();
        (g.state, g.error.clone(), g.png.clone(), g.seed)
    };
    match (state, png) {
        ("done", Some(png)) => {
            let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            Ok(Json(json!({ "created": created, "data": [{ "b64_json": crate::audio::b64_encode(&png), "seed": seed }] })).into_response())
        }
        ("stopped", _) => Err(bad(StatusCode::SERVICE_UNAVAILABLE, "err_img_stopped", "The generation was stopped.")),
        _ => Err(bad(StatusCode::INTERNAL_SERVER_ERROR, "err_img_failed", crate::errcode::english(&error.unwrap_or_default()))),
    }
}

// ------------------------------------------------------------------------------------------------ the user's list of pictures

fn gallery_fail(m: String) -> ApiErr {
    (StatusCode::BAD_REQUEST, m)
}

fn gallery_json(m: &gallery::Meta) -> Value {
    // newest first; the pictures themselves are fetched one by one (`gallery/image`)
    let items: Vec<Value> = m.items.iter().rev().map(|r| serde_json::to_value(r).unwrap_or(Value::Null)).collect();
    json!({ "keep_images": m.keep_images, "cap_mb": m.cap_mb, "used_bytes": m.used_bytes(), "trimmed": m.trimmed, "notice_ack": m.notice_ack, "items": items, "cap_mb_max": gallery::CAP_MB_MAX })
}

async fn gallery_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    Ok(Json(gallery_json(&g.load().map_err(gallery_fail)?)))
}

#[derive(serde::Deserialize)]
struct SettingsBody {
    keep_images: Option<bool>,
    cap_mb: Option<u64>,
}

async fn gallery_settings_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<SettingsBody>) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    let m = g.set_settings(b.keep_images, b.cap_mb).map_err(gallery_fail)?;
    Ok(Json(gallery_json(&m)))
}

#[derive(serde::Deserialize)]
struct IdQuery {
    id: String,
}

async fn gallery_image_route(State(st): State<Shared>, headers: HeaderMap, Query(q): Query<IdQuery>) -> Result<Response, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    let bytes = g.image(&q.id).map_err(|m| (StatusCode::NOT_FOUND, m))?;
    Ok(([(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

async fn gallery_delete_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    let removed = g.delete(&b.id).map_err(gallery_fail)?;
    Ok(Json(json!({ "removed": removed })))
}

async fn gallery_delete_all_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    let n = g.delete_all().map_err(gallery_fail)?;
    Ok(Json(json!({ "removed": n })))
}

/// The acceptable-use notice was read: remembered on this device.
async fn notice_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    g.ack_notice().map_err(gallery_fail)?;
    Ok(Json(json!({ "ok": true })))
}
