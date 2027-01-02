//! Routes of video generation, mirroring `imagegen/api.rs`. Merged by ONE line in `server.rs` (`.merge(crate::videogen::api::routes())`).
//! Everything is OWNER ONLY (`lan.rs::classify`: `/api/videogen` is `Kind::Manage`, loopback): a clip takes hours of the whole computer and
//! a device of the network must not be able to start one.
//!
//! * `GET  /api/videogen/catalog`          the models (installed, installing, memory verdict, TIME verdict for the default clip, licence,
//!   `min_size`, `sizes_small` and `size_marks`: the sizes below the smallest one that gives a picture, accepted with a warning)
//! * `GET  /api/videogen/estimate`         the same verdicts for a model, size, frames and steps (`?model=&size=&frames=&steps=&guidance=`),
//!   plus `size_warning` (a coded message or null). The job status (`generate`, `job`) carries the same `size_warning`, and the
//!   `/v1/videos` object carries it in English as `warning`. A small size is never refused (owner, 2027-01-01).
//! * `POST /api/videogen/install`          `{ "id" }` starts the folder download (job `videogen:<id>`, kind `videogen`)
//! * `POST /api/videogen/delete`           `{ "id" }` removes `models/videogen/<id>` (refused while it generates or downloads)
//! * `POST /api/videogen/notice`           the acceptable-use notice was read on this device
//! * `POST /api/videogen/generate`         `{model, prompt, size: "WxH", frames, steps, guidance, seed, keep_prompt, image}`: ONE job at
//!   a time. `image` (optional) is a PNG or JPEG data URL: image-to-video, the picture becomes the first frame (`first_frame.rs`)
//! * `POST /v1/videos` ...                  the OpenAI-shaped API for other programs (`api/v1.rs`)
//! * `GET  /api/videogen/job`              state, stage, step/steps, elapsed, ETA, error, seed
//! * `POST /api/videogen/cancel`           sets the flag the backend honours at every step and inside the VAE
//! * `GET  /api/videogen/result?id=`       the video bytes (`video/mp4`, `image/webp`, ...) of the job `id` (or of a kept item)
//! * `GET  /api/videogen/gallery` (+ `/gallery/settings`, `/gallery/delete`, `/gallery/delete-all`)
//!
//! The prompt is never logged. The recipe is always kept; the video only when the user switched that on.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

pub mod v1;

use axum::{
    extract::{Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};

use super::{
    catalog::{self, VidEntry},
    gallery::{self, Gallery, Recipe},
    pipeline::uses_guidance,
    verdict::{self, TimeVerdict},
    GenRequest, Progress, VideoBackend,
};
use crate::{
    download::PartSpec,
    errcode::coded,
    fit::{self, Machine},
    imagegen::api::{random_seed, PROMPT_MAX_CHARS, SEED_MAX},
    server::{AppState, Shared},
};

type ApiErr = (StatusCode, String);

/// The most steps a request may ask for (a model's own maximum is lower or equal).
pub const STEPS_MAX: u32 = 100;

/// The largest request body: the starting picture as base64, plus the texts.
pub const MAX_BODY: usize = crate::image::MAX_FILE_BYTES.div_ceil(3) * 4 + 64 * 1024;

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/videogen/catalog", get(catalog_route))
        .route("/videogen/estimate", get(estimate_route))
        .route("/videogen/install", post(install_route))
        .route("/videogen/delete", post(delete_route))
        .route("/videogen/notice", post(notice_route))
        .route("/videogen/generate", post(generate_route).layer(axum::extract::DefaultBodyLimit::max(MAX_BODY)))
        .route("/videogen/job", get(job_route))
        .route("/videogen/cancel", post(cancel_route))
        .route("/videogen/result", get(result_route))
        .route("/videogen/gallery", get(gallery_route))
        .route("/videogen/gallery/settings", post(gallery_settings_route))
        .route("/videogen/gallery/delete", post(gallery_delete_route))
        .route("/videogen/gallery/delete-all", post(gallery_delete_all_route))
}

fn device_of(st: &Shared, headers: &HeaderMap) -> (Gallery, std::path::PathBuf) {
    let h = crate::lan::history_store(st, headers);
    (Gallery::of(&h), h.dir().to_path_buf())
}

/// The job id of the downloads list for a catalog id (kind `videogen`).
pub fn job_id(id: &str) -> String {
    format!("videogen:{id}")
}

/// Whether the entry may be offered for download: it has files, its licence text was read and it is not a data row.
pub fn downloadable(e: &VidEntry) -> bool {
    !e.files.is_empty() && e.downloadable && (e.licence_confirmed || super::plant(14))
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
    frames: u32,
    fps: u32,
    video: Option<Arc<Vec<u8>>>,
    content_type: &'static str,
    id: u64,
    estimate: TimeVerdict,
    /// the coded warning of a clip below the smallest size that gives a picture (`catalog::size_warning`), in English as well
    size_warning: Option<String>,
    size_warning_en: Option<String>,
}

pub struct Job {
    scope: std::path::PathBuf,
    /// the `/v1/videos` id (random, so that the id of an earlier run of the server never names a later video)
    public_id: String,
    created: u64,
    /// removed through `DELETE /v1/videos/{id}`: the `/v1` routes no longer know it
    deleted: AtomicBool,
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
    fn new(req: &GenRequest, e: &VidEntry, estimate: TimeVerdict, scope: std::path::PathBuf) -> Arc<Job> {
        let model = e.id;
        let size_warning = catalog::size_warning(e, req.width, req.height);
        let size_warning_en = size_warning.as_ref().map(|_| catalog::small_size_english(e, req.width, req.height));
        Arc::new(Job {
            scope,
            public_id: format!("video_{}", crate::history::HistoryStore::new_id()),
            created: crate::history::now(),
            deleted: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
            inner: Mutex::new(Inner {
                state: "running",
                stage: "text",
                step: 0,
                steps: 1,
                started: Instant::now(),
                ended: None,
                error: None,
                seed: req.seed,
                model: model.to_string(),
                width: req.width,
                height: req.height,
                frames: req.frames,
                fps: req.fps,
                video: None,
                content_type: "",
                id: JOB_IDS.fetch_add(1, Ordering::SeqCst),
                estimate,
                size_warning,
                size_warning_en,
            }),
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

    /// The English words of the small-size warning of this job, for `/v1/videos` (`None` = the size gives a picture).
    pub(crate) fn size_warning_english(&self) -> Option<String> {
        self.lock().size_warning_en.clone()
    }

    fn progress(&self, p: Progress) {
        let mut g = self.lock();
        g.stage = p.stage;
        g.step = p.step;
        g.steps = p.steps.max(1);
    }

    fn finish(&self, state: &'static str, error: Option<String>, video: Option<(Vec<u8>, &'static str)>) {
        let mut g = self.lock();
        g.state = state;
        g.ended = Some(Instant::now());
        g.error = error;
        if let Some((b, ct)) = video {
            g.video = Some(Arc::new(b));
            g.content_type = ct;
        } else {
            g.video = None;
        }
    }

    /// Asks the backend to stop (honoured at every step and inside the VAE).
    fn stop(&self) -> bool {
        let mut g = self.lock();
        if !matches!(g.state, "running" | "stopping") {
            return false;
        }
        g.state = "stopping";
        drop(g);
        if !super::plant(6) {
            self.cancel.store(true, Ordering::SeqCst);
        }
        true
    }

    fn status_json(&self) -> Value {
        let g = self.lock();
        let end = g.ended.unwrap_or_else(Instant::now);
        let elapsed = end.duration_since(g.started).as_millis() as u64;
        let active = matches!(g.state, "running" | "stopping");
        let frac = if g.state == "done" { 1.0 } else { verdict::fraction_done(&g.estimate, g.stage, g.step, g.steps) };
        let eta = if active { verdict::eta_ms(elapsed, frac) } else { None };
        let size_warning = if catalog::size_plant(3) { None } else { g.size_warning.clone() };
        json!({
            "size_warning": size_warning,
            "state": g.state, "stage": g.stage, "step": g.step, "steps": g.steps, "elapsed_ms": elapsed, "eta_ms": eta, "fraction": frac,
            "estimate_total_s": g.estimate.total_s.round() as u64, "error": g.error, "seed": g.seed, "model": g.model,
            "width": g.width, "height": g.height, "frames": g.frames, "fps": g.fps, "has_result": g.video.is_some(), "content_type": g.content_type, "extension": super::real::extension_of_mime(g.content_type), "job": g.id,
        })
    }
}

fn register(port: u16, job: Arc<Job>) -> Result<(), ()> {
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    if !super::plant(5) && m.get(&port).is_some_and(|j| j.is_active()) {
        return Err(());
    }
    m.insert(port, job);
    Ok(())
}

fn current_for(port: u16, scope: &std::path::Path) -> Option<Arc<Job>> {
    current(port).filter(|j| j.scope == scope)
}

fn busy_now(port: u16) -> bool {
    current(port).is_some_and(|j| j.is_active())
}

/// A Create video job runs on this server (Create image and the image comparison do not start on top of it).
pub fn is_busy(port: u16) -> bool {
    busy_now(port)
}

// ------------------------------------------------------------------------------------------------ errors

struct Bad {
    status: StatusCode,
    code: &'static str,
    args: Vec<String>,
    en: String,
}

fn bad(status: StatusCode, code: &'static str, en: impl Into<String>) -> Bad {
    Bad { status, code, args: vec![], en: en.into() }
}

impl Bad {
    fn api(self) -> ApiErr {
        (self.status, crate::errcode::coded_owned(self.code, self.args, self.en))
    }
}

fn err_not_ready() -> Bad {
    bad(StatusCode::SERVICE_UNAVAILABLE, "err_vid_not_ready", "Video generation is not available in this build yet.")
}

fn err_busy() -> Bad {
    bad(StatusCode::CONFLICT, "err_vid_busy", "A picture or a video is already being generated. Wait until it ends or stop it.")
}

fn err_param(en: impl Into<String>) -> Bad {
    bad(StatusCode::BAD_REQUEST, "err_vid_param", en)
}

fn err_image(detail: String) -> Bad {
    let en = format!("Cannot use that picture: {detail}");
    Bad { status: StatusCode::BAD_REQUEST, code: "err_vid_image", args: vec![detail], en }
}

// ------------------------------------------------------------------------------------------------ memory

#[cfg(test)]
pub static RAM_OVERRIDE: Mutex<Vec<(u16, u64, Option<u64>)>> = Mutex::new(Vec::new());

fn ram_now(port: u16) -> (u64, Option<u64>) {
    #[cfg(test)]
    if let Some((_, t, a)) = RAM_OVERRIDE.lock().unwrap().iter().rev().find(|(p, _, _)| *p == port) {
        return (*t, *a);
    }
    let _ = port;
    fit::machine_ram(0)
}

/// The memory verdict of a clip for this computer, in the shape of the other tabs' `fit` (so the page draws the same chip).
pub fn fit_json(e: &VidEntry, port: u16, size: &str, frames: u32) -> Value {
    let (w, h) = catalog::parse_size(size).unwrap_or((0, 0));
    let needed_mb = verdict::memory_need_mb(e, w, h, frames);
    let (total, avail) = ram_now(port);
    let c = |code: &str, args: &[String], en: String| crate::errcode::coded_owned(code, args.to_vec(), en);
    if total == 0 {
        return json!({ "verdict": "unknown", "weights_mb": e.arch.dit_mb, "kv_mb": 0, "overhead_mb": 0, "needed_mb": needed_mb, "available_mb": 0, "memory": "ram",
            "reason": c("err_fit_unknown_ram", &[], "The memory of this computer could not be read.".into()), "hints": [] });
    }
    let m = Machine { ram_total_mb: total, ram_available_mb: avail, gpu: None, reserved_mb: 0 };
    let usable = fit::usable_ram_mb(&m);
    let needed = needed_mb as f64;
    let (v, code, en) = if usable >= needed * 1.15 {
        ("fits", "err_fit_fits", "Needs about {n} of the {a} this computer can give it.")
    } else if usable >= needed {
        ("tight", "err_fit_tight", "Needs about {n} of the {a} this computer can give it: it should run with little room. Close other programs or lower the context.")
    } else {
        ("no_fit", "err_fit_nofit", "Needs about {n} but this computer can give it only {a}.")
    };
    let (n, a) = (fit::fmt_mb(needed), fit::fmt_mb(usable));
    let en = en.replace("{n}", &n).replace("{a}", &a);
    json!({ "verdict": v, "weights_mb": e.arch.dit_mb, "kv_mb": 0, "overhead_mb": 0, "needed_mb": needed_mb, "available_mb": usable.round() as u64, "memory": "ram",
        "reason": c(code, &[n, a], en), "hints": [] })
}

// ------------------------------------------------------------------------------------------------ the request

struct Parsed {
    model_field: String,
    prompt: String,
    negative: Option<String>,
    size: Option<String>,
    frames: Option<u32>,
    steps: Option<u32>,
    seed: Option<u64>,
    guidance: Option<f32>,
    /// `"euler"` (default) or `"unipc"`
    sampler: super::unipc::SamplerKind,
    /// the starting picture, still as the file the client sent
    image: Option<Vec<u8>>,
    /// accepted for the contract; nothing is embedded in the file yet (the writer takes no metadata)
    #[allow(dead_code)]
    keep_prompt: bool,
}

fn as_u64(v: &Value, what: &str) -> Result<u64, Bad> {
    v.as_u64().ok_or_else(|| err_param(format!("`{what}` must be a whole number.")))
}

fn parse(b: &Value) -> Result<Parsed, Bad> {
    let Some(o) = b.as_object() else { return Err(err_param("The request body must be a JSON object.")) };
    let s = |k: &str| o.get(k).and_then(|v| v.as_str());
    let image = match o.get("image") {
        None | Some(Value::Null) => None,
        Some(Value::String(url)) => Some(crate::v1_images::parse_data_url(url).map_err(err_image)?),
        Some(_) => return Err(err_image("`image` must be a data URL with a PNG or a JPEG.".into())),
    };
    if o.get("prompt").is_some_and(|v| !v.is_string()) {
        return Err(bad(StatusCode::BAD_REQUEST, "err_vid_prompt", "`prompt` must be text."));
    }
    let prompt = s("prompt").unwrap_or("").trim().to_string();
    if prompt.is_empty() || prompt.chars().count() > PROMPT_MAX_CHARS {
        return Err(bad(StatusCode::BAD_REQUEST, "err_vid_prompt", format!("Write a prompt of 1 to {PROMPT_MAX_CHARS} characters.")));
    }
    if !super::plant(4) && crate::imagegen::blocklist::is_blocked(&prompt) {
        crate::devpanel::log("[videogen] a request was refused by the text rules");
        return Err(bad(StatusCode::BAD_REQUEST, "err_vid_blocked", "This text asks for a kind of video that Buriti does not make. Change the text and try again."));
    }
    let negative = match o.get("negative_prompt") {
        None | Some(Value::Null) => None,
        // given and empty = "no negative prompt on purpose"; absent or null = the default of the model family (see `default_negative`)
        Some(Value::String(n)) if n.chars().count() <= PROMPT_MAX_CHARS => Some(n.trim().to_string()),
        Some(_) => return Err(bad(StatusCode::BAD_REQUEST, "err_vid_prompt", format!("`negative_prompt` must be text of at most {PROMPT_MAX_CHARS} characters."))),
    };
    let size = match o.get("size").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let Some(t) = v.as_str() else { return Err(err_param("`size` must be a text like \"640x352\".")) };
            if catalog::parse_size(t).is_none() {
                return Err(err_param("`size` must be like \"640x352\"."));
            }
            Some(t.to_string())
        }
    };
    let frames = match o.get("frames").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(as_u64(v, "frames")?.min(u32::MAX as u64) as u32),
    };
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
    let sampler = match o.get("sampler").filter(|v| !v.is_null()) {
        None => super::unipc::SamplerKind::default(),
        Some(v) => match v.as_str().and_then(super::unipc::SamplerKind::parse) {
            Some(k) => k,
            None => return Err(err_param("`sampler` must be \"euler\" or \"unipc\".")),
        },
    };
    Ok(Parsed { model_field: s("model").unwrap_or("").trim().to_string(), prompt, negative, size, frames, steps, seed, guidance, sampler, image, keep_prompt: o.get("keep_prompt").and_then(|v| v.as_bool()).unwrap_or(false) })
}

fn resolve(st: &AppState, field: &str) -> Result<&'static VidEntry, Bad> {
    if field.is_empty() {
        return catalog::all().into_iter().find(|e| catalog::is_installed(&st.paths.models, e)).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_vid_not_installed", "No video model is installed. Download one in the Models tab, \"Video generation\"."));
    }
    let e = catalog::find_loose(field).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_vid_unknown", "That video model is not in the catalog."))?;
    if !catalog::is_installed(&st.paths.models, e) {
        return Err(bad(StatusCode::NOT_FOUND, "err_vid_not_installed", "That video model is not installed. Download it in the Models tab, \"Video generation\"."));
    }
    Ok(e)
}

/// The checks of a clip that depend on the model: size, frames, steps. Returns the numbers to use.
fn check_clip(e: &VidEntry, size: Option<&str>, frames: Option<u32>, steps: Option<u32>) -> Result<(String, u32, u32, u32, u32), Bad> {
    let size = size.unwrap_or(e.default_size).to_string();
    // a size below the smallest one that gives a picture (`sizes_small`) is accepted: the answer carries a warning, nothing is refused
    if !super::plant(2) && !catalog::size_accepted(e, &size) {
        return Err(err_param(format!("This model makes videos of {}.", e.sizes.join(", "))));
    }
    let (w, h) = catalog::parse_size(&size).ok_or_else(|| err_param("`size` must be like \"640x352\"."))?;
    let frames = frames.unwrap_or(e.frames_default);
    if !super::plant(1) && !catalog::frames_ok(frames, e.arch.frames_per_latent) {
        let n = e.arch.frames_per_latent;
        return Err(err_param(format!("The number of frames must be {n}k+1 (for example 9, 13, 17).")));
    }
    if !super::plant(13) && frames > e.frames_max {
        return Err(err_param(format!("This model makes at most {} frames.", e.frames_max)));
    }
    let steps = steps.unwrap_or(e.steps_default);
    if !super::plant(16) && steps > e.steps_max {
        return Err(err_param(format!("This model uses 1 to {} steps.", e.steps_max)));
    }
    Ok((size, w, h, frames, steps))
}

async fn begin(st: &Shared, p: Parsed, gallery: Gallery, scope: std::path::PathBuf) -> Result<Arc<Job>, Bad> {
    let backend = super::backend_for(st.port).ok_or_else(err_not_ready)?;
    let e = resolve(st, &p.model_field)?;
    if !super::plant(3) && !gallery.load().map(|m| m.notice_ack).unwrap_or(false) {
        return Err(bad(StatusCode::FORBIDDEN, "err_vid_notice", "Read the notice about acceptable use before making a video."));
    }
    let (size, w, h, frames, steps) = check_clip(e, p.size.as_deref(), p.frames, p.steps)?;
    // decoded before the busy checks: nothing may be awaited between them and `register`
    let first_frame = match p.image {
        Some(file) if !super::first_frame::plant(1) => Some(
            tokio::task::spawn_blocking(move || super::first_frame::prepare(&file, w, h))
                .await
                .map_err(|_| err_image("the decoder stopped unexpectedly".into()))?
                .map_err(err_image)?,
        ),
        _ => None,
    };
    if !super::plant(5) && busy_now(st.port) {
        return Err(err_busy());
    }
    if crate::lora_job::is_busy(st.port) {
        return Err(err_busy());
    }
    if !super::plant(17) && (crate::imagegen::api::is_busy(st.port) || crate::compare::images::blocks_others(st.port)) {
        return Err(err_busy());
    }
    // a video comparison (Compare, Video tab) makes clips with the same engine
    if (!super::plant(22) && crate::compare::video::blocks_others(st.port)) || crate::recipes::api::blocks_media(st.port) {
        return Err(err_busy());
    }
    if !super::plant(9) {
        let f = fit_json(e, st.port, &size, frames);
        if f["verdict"] == "no_fit" {
            let (n, a) = (fit::fmt_mb(f["needed_mb"].as_u64().unwrap_or(0) as f64), fit::fmt_mb(f["available_mb"].as_u64().unwrap_or(0) as f64));
            return Err(Bad { status: StatusCode::BAD_REQUEST, code: "err_vid_ram", en: format!("Not enough free memory: this clip needs about {n} and {a} can be used now. Close other programs or choose a smaller clip."), args: vec![n, a] });
        }
    }
    let guidance = p.guidance.unwrap_or(e.guidance);
    let negative = match &p.negative {
        None => Some(catalog::default_negative(e.family)).filter(|n| !n.is_empty()).map(str::to_string),
        Some(n) => Some(n.clone()).filter(|n| !n.is_empty()),
    };
    let req = GenRequest { prompt: p.prompt.clone(), negative_prompt: negative, width: w, height: h, frames, steps, seed: p.seed.unwrap_or_else(random_seed), guidance, shift: e.shift, fps: e.fps, first_frame, sampler: p.sampler };
    // the progress of the job is paced by the slow end of the estimate (the cautious one); the ETA follows the real elapsed time anyway
    let (slow, _, _) = verdict::machine_speeds();
    let estimate = verdict::time_verdict(&verdict::work(e, w, h, frames, steps, uses_guidance(guidance)), &slow);
    let job = Job::new(&req, e, estimate, scope);
    register(st.port, job.clone()).map_err(|_| err_busy())?;
    let dir = catalog::folder_of(&st.paths.models, e.id);
    let out = super::out_for(st.port);
    let format = e.format;
    let rl = crate::runlog::current(); // the worker runs on another thread: the source of the request goes along
    tokio::task::spawn_blocking({
        let job = job.clone();
        move || run(job, backend, out, dir, req, format, gallery, rl)
    });
    Ok(job)
}

/// The worker: runs the backend (a panic is an error, not a crash), writes the file and records the end state.
#[allow(clippy::too_many_arguments)]
fn run(job: Arc<Job>, backend: Arc<dyn VideoBackend>, out: Arc<dyn super::VideoOut>, dir: std::path::PathBuf, req: GenRequest, format: &'static str, gallery: Gallery, rl: crate::runlog::Ctx) {
    let model = job.model();
    // the run log: the model, the numbers and how it ended, never the prompt
    let _work = crate::health::begin("video", &model); // the mark of the flight recorder
    let t0 = std::time::Instant::now();
    let log_run = |outcome: &'static str, code: &str| {
        if crate::runlog::enabled() {
            let mut r = crate::runlog::Run::new("video");
            (r.source, r.route) = (rl.source, rl.route);
            r.model = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| model.clone());
            r.model_id = model.clone();
            r.engine = "own".to_string();
            r.processor = "cpu".to_string();
            r.total_ms = Some(t0.elapsed().as_millis() as u64);
            r.extra = vec![("frames", f64::from(req.frames)), ("width", f64::from(req.width)), ("height", f64::from(req.height)), ("steps", f64::from(req.steps))];
            r.outcome = outcome;
            r.error_code = code.to_string();
            crate::runlog::record(r);
        }
    };
    if super::plant(8) {
        crate::devpanel::log(format!("[videogen] {model} {}x{}, {} frames, {} steps: {}", req.width, req.height, req.frames, req.steps, req.prompt));
    } else {
        crate::devpanel::log(format!("[videogen] {model} {}x{}, {} frames, {} steps, started", req.width, req.height, req.frames, req.steps));
    }
    let on = |p: Progress| job.progress(p);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.generate(&dir, &req, &job.cancel, &on)));
    let fail = |en: String| coded("err_vid_failed", &[&en], format!("Video generation failed: {en}"));
    if job.cancel.load(Ordering::SeqCst) {
        job.finish("stopped", None, None);
        crate::devpanel::log(format!("[videogen] {model} stopped"));
        log_run("cancelled", "");
        return;
    }
    let mut end: (&'static str, &str) = ("ok", "");
    match r {
        Err(_) => {
            end = ("error", "err_vid_failed");
            job.finish("failed", Some(fail("the engine stopped unexpectedly".into())), None)
        }
        Ok(Err(e)) => {
            end = ("error", "err_vid_failed");
            job.finish("failed", Some(fail(e)), None)
        }
        Ok(Ok(res)) => {
            job.progress(Progress { stage: "write", step: 0, steps: 1 });
            match out.write(&res.frames, res.width, res.height, res.fps, format) {
                Ok((bytes, ct)) => {
                    let recipe = Recipe {
                        id: crate::history::HistoryStore::new_id(),
                        created: crate::history::now(),
                        prompt: req.prompt.clone(),
                        negative: if catalog::plant_neg(2) { None } else { req.negative_prompt.clone() },
                        seed: req.seed,
                        steps: req.steps,
                        guidance: req.guidance,
                        model: model.clone(),
                        width: req.width,
                        height: req.height,
                        frames: req.frames,
                        fps: req.fps,
                        engine: env!("CARGO_PKG_VERSION").to_string(),
                        has_video: false,
                        bytes: 0,
                        content_type: ct.to_string(),
                        from_picture: req.first_frame.is_some() && !super::first_frame::plant(9),
                    };
                    if gallery.record(recipe, &bytes).is_err() {
                        crate::devpanel::log("[videogen] the video list could not be updated");
                    }
                    job.progress(Progress { stage: "write", step: 1, steps: 1 });
                    job.finish("done", None, Some((bytes, ct)))
                }
                Err(e) => {
                    end = ("error", "err_vid_failed");
                    job.finish("failed", Some(fail(e)), None)
                }
            }
        }
    }
    log_run(end.0, end.1);
    if super::plant(8) {
        crate::devpanel::log(format!("[videogen] {model} ended: {}", req.prompt));
    } else {
        crate::devpanel::log(format!("[videogen] {model} ended"));
    }
}

// ------------------------------------------------------------------------------------------------ routes

fn entry_json(st: &Shared, e: &VidEntry, installing: bool, generating: bool) -> Value {
    let (g, source) = verdict::cpu_gflops();
    let mut v = json!({
        "id": e.id, "name": e.name, "family": e.family, "license": e.license, "license_url": e.license_url, "license_note": e.license_note,
        "licence_confirmed": e.licence_confirmed, "downloadable": downloadable(e), "size": e.total_size(), "files": e.files.len(),
        "frames_default": e.frames_default, "frames_max": e.frames_max, "frames_step": e.arch.frames_per_latent, "fps": e.fps,
        "steps": e.steps_default, "max_steps": e.steps_max, "guidance": e.guidance, "shift": e.shift,
        "sizes": e.sizes, "default_size": e.default_size, "seconds_note": e.seconds_note, "format": super::real::shown_format(e.format), "speed_note": e.speed_note,
        "experimental": e.experimental, "native": true, "default_negative": catalog::default_negative(e.family),
        "installed": catalog::is_installed(&st.paths.models, e), "installing": installing, "generating": generating,
        "fit": fit_json(e, st.port, e.default_size, e.frames_default),
        "time": verdict::time_json(e, e.default_size, e.frames_default, e.steps_default, e.guidance),
        "cpu_gflops": g.round() as u64, "cpu_gflops_source": source,
    });
    // a76: the smallest size that gives a picture, the sizes below it (accepted with a warning) and every accepted size with its mark.
    // Added apart: the object above is already long for one `json!`.
    v["min_size"] = json!(e.min_size);
    v["sizes_small"] = json!(e.sizes_small);
    v["size_marks"] = catalog::size_marks(e);
    v
}

async fn catalog_route(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let running: Vec<String> = st.downloads.list().into_iter().filter(|p| p.state == "running").map(|p| p.id).collect();
    let job = current(st.port).filter(|j| j.is_active());
    let entries: Vec<Value> = catalog::all().into_iter().map(|e| entry_json(&st, e, running.contains(&job_id(e.id)), job.as_ref().is_some_and(|j| j.model() == e.id))).collect();
    let (g, _) = device_of(&st, &headers);
    let notice = g.load().map(|m| m.notice_ack).unwrap_or(false);
    Json(json!({ "ready": super::backend_for(st.port).is_some(), "busy": job.is_some(), "entries": entries, "steps_max": STEPS_MAX, "prompt_max": PROMPT_MAX_CHARS, "seed_max": SEED_MAX, "notice_ack": notice }))
}

#[derive(serde::Deserialize)]
struct EstimateQuery {
    model: Option<String>,
    size: Option<String>,
    frames: Option<u32>,
    steps: Option<u32>,
    guidance: Option<f32>,
}

/// The verdicts for a clip BEFORE it starts: the same refusals as `generate` for size, frames and steps, so the page can show them.
async fn estimate_route(State(st): State<Shared>, Query(q): Query<EstimateQuery>) -> Result<Json<Value>, ApiErr> {
    let e = match q.model.as_deref().filter(|m| !m.is_empty()) {
        Some(m) => catalog::find_loose(m).ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_vid_unknown", "That video model is not in the catalog.").api())?,
        None => catalog::find("wan2.2-ti2v-5b").ok_or_else(|| bad(StatusCode::NOT_FOUND, "err_vid_unknown", "That video model is not in the catalog.").api())?,
    };
    let (size, w, h, frames, steps) = check_clip(e, q.size.as_deref(), q.frames, q.steps).map_err(Bad::api)?;
    let guidance = q.guidance.unwrap_or(e.guidance);
    let size_warning = if catalog::size_plant(7) { None } else { catalog::size_warning(e, w, h) };
    Ok(Json(json!({ "time": verdict::time_json(e, &size, frames, steps, guidance), "fit": fit_json(e, st.port, &size, frames), "size_warning": size_warning })))
}

#[derive(serde::Deserialize)]
struct IdBody {
    id: String,
}

/// The files of a download. `base`: the fake server of the tests (`BURITI_HF_BASE`), which replaces the Hugging Face origin.
pub fn specs_of(e: &VidEntry, base: Option<&str>) -> Vec<PartSpec> {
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

async fn install_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))?;
    if !downloadable(e) {
        return Err((StatusCode::BAD_REQUEST, coded("err_vid_not_downloadable", &[], "This model cannot be downloaded yet: its files or its licence text are not confirmed.")));
    }
    let dir = catalog::folder_of(&st.paths.models, e.id);
    if dir.exists() && !catalog::is_installed(&st.paths.models, e) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let job = job_id(e.id);
    st.downloads.start_folder_root("videogen", "videogen", st.paths.clone(), job.clone(), e.id.to_string(), specs_of(e, crate::hf::test_origin().map(|u| u.origin().ascii_serialization()).as_deref()), None).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": job })))
}

async fn delete_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))?;
    if !super::plant(10) && current(st.port).is_some_and(|j| j.is_active() && j.model() == e.id) {
        return Err((StatusCode::CONFLICT, coded("err_vid_in_use", &[], "This model is making a video now. Stop it first.")));
    }
    if !super::plant(23) && crate::compare::video::uses_model(e.id) {
        return Err((StatusCode::CONFLICT, coded("err_vid_in_use", &[], "This model is making a video now. Stop it first.")));
    }
    if st.downloads.list().iter().any(|p| p.id == job_id(e.id) && p.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let root = st.paths.models.join("videogen");
    let mut existed = false;
    for p in [root.join(e.id), root.join(format!("{}.partdir", e.id))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            existed = true;
            std::fs::remove_dir_all(&p).map_err(|er| (StatusCode::BAD_REQUEST, crate::errcode::coded_owned("err_dl_io", vec![er.to_string()], format!("Could not read or write the file: {er}"))))?;
        }
    }
    Ok(Json(json!({ "removed": existed })))
}

async fn notice_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    g.ack_notice().map_err(gallery_fail)?;
    Ok(Json(json!({ "ok": true })))
}

async fn generate_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiErr> {
    let p = parse(&b).map_err(Bad::api)?;
    let (g, scope) = device_of(&st, &headers);
    let job = begin(&st, p, g, scope).await.map_err(Bad::api)?;
    Ok(Json(job.status_json()))
}

async fn job_route(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let (_, scope) = device_of(&st, &headers);
    Json(current_for(st.port, &scope).map(|j| j.status_json()).unwrap_or_else(|| json!({ "state": "idle", "stage": "", "step": 0, "steps": 0, "elapsed_ms": 0, "eta_ms": null, "fraction": 0.0, "error": null, "seed": null, "model": null, "has_result": false, "job": 0, "size_warning": null })))
}

async fn cancel_route(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let (_, scope) = device_of(&st, &headers);
    let stopping = current_for(st.port, &scope).is_some_and(|j| j.stop());
    Json(json!({ "stopping": stopping }))
}

#[derive(serde::Deserialize)]
struct ResultQuery {
    id: Option<String>,
}

fn video_response(bytes: Vec<u8>, ct: &str) -> Response {
    let ct = header::HeaderValue::from_str(ct).unwrap_or_else(|_| header::HeaderValue::from_static("application/octet-stream"));
    ([(header::CONTENT_TYPE, ct), (header::CACHE_CONTROL, header::HeaderValue::from_static("no-store"))], bytes).into_response()
}

/// The video of the job `id` (the number `job` of the status; empty = the current job) or, for a 16-character item id, of the kept list.
async fn result_route(State(st): State<Shared>, headers: HeaderMap, Query(q): Query<ResultQuery>) -> Result<Response, ApiErr> {
    let (g, scope) = device_of(&st, &headers);
    let id = q.id.unwrap_or_default();
    let none = || (StatusCode::NOT_FOUND, coded("err_vid_no_result", &[], "There is no video yet."));
    if id.is_empty() || (id.len() < 16 && id.parse::<u64>().is_ok()) {
        let job = current_for(st.port, &scope).ok_or_else(none)?;
        let (video, ct, jid) = {
            let i = job.lock();
            (i.video.clone(), i.content_type, i.id)
        };
        if !id.is_empty() && id.parse::<u64>().ok() != Some(jid) && !super::plant(15) {
            return Err(none());
        }
        return match video {
            Some(b) => Ok(video_response((*b).clone(), ct)),
            None => Err(none()),
        };
    }
    let (bytes, ct) = g.video(&id).map_err(|m| (StatusCode::NOT_FOUND, m))?;
    Ok(video_response(bytes, &ct))
}

// ------------------------------------------------------------------------------------------------ the user's list of clips

fn gallery_fail(m: String) -> ApiErr {
    (StatusCode::BAD_REQUEST, m)
}

fn gallery_json(m: &gallery::Meta) -> Value {
    let items: Vec<Value> = m.items.iter().rev().map(|r| serde_json::to_value(r).unwrap_or(Value::Null)).collect();
    json!({ "keep_videos": m.keep_videos, "cap_mb": m.cap_mb, "used_bytes": m.used_bytes(), "trimmed": m.trimmed, "notice_ack": m.notice_ack, "items": items, "cap_mb_max": gallery::CAP_MB_MAX })
}

async fn gallery_route(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    Ok(Json(gallery_json(&g.load().map_err(gallery_fail)?)))
}

#[derive(serde::Deserialize)]
struct SettingsBody {
    keep_videos: Option<bool>,
    cap_mb: Option<u64>,
}

async fn gallery_settings_route(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<SettingsBody>) -> Result<Json<Value>, ApiErr> {
    let (g, _) = device_of(&st, &headers);
    let m = g.set_settings(b.keep_videos, b.cap_mb).map_err(gallery_fail)?;
    Ok(Json(gallery_json(&m)))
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
