//! Routes of the image tools. Merged by ONE line in `server.rs` (`.merge(crate::imgtools::api::routes())`).
//!
//! * `POST /api/imgtools/select/...`    select an object with points: see `select_api.rs`
//! * `GET  /api/imgtools/models`        the models (installed, installing, available, licence, credits, limits, memory)
//! * `POST /api/imgtools/download`      `{ "id" }` starts the folder download (job `imgtools:<id>`, kind `imgtools`)
//! * `POST /api/imgtools/delete`        `{ "id" }` removes `models/imgtools/<id>` (refused while a tool runs with it or it downloads)
//! * `POST /api/imgtools/removebg`      `{ path | data, name?, out_dir?, mask? }` starts a job (ONE job at a time, 409 `err_imgt_busy`)
//! * `POST /api/imgtools/upscale`       `{ path | data, name?, out_dir?, scale? (2 or 4), tile? }` starts a job, with progress by tile
//! * `GET  /api/imgtools/jobs`          the jobs of this run (newest first)
//! * `POST /api/imgtools/stop`          sets the cancel flag of the running job (the upscaler looks at it between tiles)
//! * `GET  /api/imgtools/file/{id}/{which}`  `which` = `result` | `mask` | `source` (the picture as it was sent, for the before and after view)
//!
//! The input is a PATH the owner chose with the file browser of the app (kind `images`; only the path is sent, the file is read here) or the
//! picture itself as base64 (`data`, at most `MAX_FILE_BYTES`). The result is written into the folder the owner chose (`out_dir`; with a path and
//! no folder, the folder of the picture) and NEVER over an existing file. The picture is decoded in the isolated image child.
//!
//! Network class (`lan.rs`): `/api/imgtools` is an OWNER-only row of `ROUTE_CLASSES`: a paired device of the network cannot reach it.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

use axum::{
    extract::{DefaultBodyLimit, Path as AxPath, State},
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};

use crate::{
    download::PartSpec,
    errcode::{code_of, coded, coded_owned},
    server::Shared,
};

use super::{
    ben3,
    catalog::{self, Kind, ToolEntry},
    decode,
    net::{NetLoader, OnnxLoader},
    outfile, pngout, removebg, select_api, upscale, MAX_FILE_BYTES, REMOVEBG_MAX_PIXELS, UPSCALE_MAX_PIXELS,
};

pub(super) type ApiErr = (StatusCode, String);

/// The body of a request with a base64 picture: the largest file in base64 plus room for the other fields.
const BODY_MAX: usize = MAX_FILE_BYTES.div_ceil(3) * 4 + 8 * 1024;
const JOBS_KEPT: usize = 6;
/// Memory kept free for the rest of the computer when the budget of a job is computed.
const MARGIN_BYTES: u64 = 1 << 30;
/// The budget when the free memory cannot be read.
const UNKNOWN_BUDGET: u64 = 2 << 30;
/// The model's own memory beyond the picture, for the background tool (weights and activations at 320 x 320, an estimate).
const U2_MODEL_BYTES: u64 = 400 << 20;

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/imgtools/models", get(models_route))
        .route("/imgtools/download", post(download_route))
        .route("/imgtools/delete", post(delete_route))
        .route("/imgtools/removebg", post(removebg_route).layer(DefaultBodyLimit::max(BODY_MAX)))
        .route("/imgtools/upscale", post(upscale_route).layer(DefaultBodyLimit::max(BODY_MAX)))
        .route("/imgtools/jobs", get(jobs_route))
        .route("/imgtools/stop", post(stop_route))
        .route("/imgtools/file/{id}/{which}", get(file_route))
        // select an object with points (a70, `select_api.rs`)
        .route("/imgtools/select/open", post(select_api::open_route).layer(DefaultBodyLimit::max(BODY_MAX)))
        .route("/imgtools/select/points", post(select_api::points_route))
        .route("/imgtools/select/save", post(select_api::save_route))
        .route("/imgtools/select/close", post(select_api::close_route))
}

/// The job id of the downloads list for a catalog id (kind `imgtools`).
pub fn job_id(id: &str) -> String {
    format!("imgtools:{id}")
}

pub(super) fn err(status: StatusCode, code: &str, args: Vec<String>, en: impl AsRef<str>) -> ApiErr {
    (status, coded_owned(code, args, en))
}

fn human(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
    } else {
        format!("{} MB", b.div_ceil(1 << 20))
    }
}

// ------------------------------------------------------------------------------------------------ test hooks

#[cfg(test)]
pub(crate) static LOADERS: Mutex<Vec<(u16, Arc<dyn NetLoader>)>> = Mutex::new(Vec::new());
#[cfg(test)]
pub(crate) static RAM_OVERRIDE: Mutex<Vec<(u16, u64)>> = Mutex::new(Vec::new());

/// The loader a server on `port` uses: a test override or the real ONNX one.
fn loader_for(port: u16) -> Arc<dyn NetLoader> {
    #[cfg(test)]
    if let Some((_, l)) = LOADERS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return l.clone();
    }
    let _ = port;
    Arc::new(OnnxLoader)
}

/// The memory available now, in bytes (`None` = unknown).
pub(super) fn free_ram_bytes(port: u16) -> Option<u64> {
    #[cfg(test)]
    if let Some((_, b)) = RAM_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return Some(*b);
    }
    let _ = port;
    crate::fit::machine_ram(0).1.map(|mb| mb.saturating_mul(1 << 20))
}

/// What a job may use: the free memory minus a margin for the rest of the computer.
pub(crate) fn budget_of(free: Option<u64>) -> u64 {
    match free {
        Some(f) => f.saturating_sub(MARGIN_BYTES),
        None => UNKNOWN_BUDGET,
    }
}

// ------------------------------------------------------------------------------------------------ the work of a job (no HTTP)

pub struct Work {
    pub kind: Kind,
    /// the catalog id of the model (two models remove a background)
    pub model: &'static str,
    pub bytes: Arc<Vec<u8>>,
    pub stem: String,
    pub out_dir: PathBuf,
    pub model_file: PathBuf,
    pub scale: usize,
    pub tile: Option<usize>,
    pub keep_mask: bool,
    /// bytes the job may use (`budget_of`)
    pub budget: u64,
}

#[derive(Debug)]
pub struct Outcome {
    pub result: PathBuf,
    pub mask: Option<PathBuf>,
    pub w: usize,
    pub h: usize,
}

pub(super) fn model_err(e: String) -> String {
    if code_of(&e).is_some() {
        e
    } else {
        coded_owned("err_imgt_model", vec![e.clone()], format!("The model could not be run: {e}"))
    }
}

pub(super) fn write_err(e: String) -> String {
    coded_owned("err_imgt_write", vec![e.clone()], format!("Could not save the result: {e}"))
}

pub(super) fn too_large(w: usize, h: usize, max_px: usize) -> String {
    coded_owned(
        "err_imgt_too_large",
        vec![w.to_string(), h.to_string(), format!("{:.1}", max_px as f64 / 1e6)],
        format!("This picture is too large for this tool: {w} x {h} pixels; the limit is {:.1} megapixels.", max_px as f64 / 1e6),
    )
}

pub(super) fn memory_err(need: u64, have: u64) -> String {
    coded_owned(
        "err_imgt_memory",
        vec![human(need), human(have)],
        format!("This picture needs about {} of memory and about {} is free. Close other programs or use a smaller picture.", human(need), human(have)),
    )
}

/// The whole job: decode, check the memory, load the network, run, encode, write. Blocking. `progress(done, total)`.
pub fn execute(w: &Work, loader: &dyn NetLoader, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Outcome, String> {
    let steps = if w.kind == Kind::RemoveBg { 3 } else { 1 };
    progress(0, steps);
    let img = decode::decode_full(&w.bytes).map_err(|e| coded_owned("err_imgt_decode", vec![e.clone()], format!("Cannot read the picture: {e}")))?;
    let (pw, ph) = (img.w, img.h);
    match w.kind {
        Kind::RemoveBg => {
            if pw * ph > REMOVEBG_MAX_PIXELS {
                return Err(too_large(pw, ph, REMOVEBG_MAX_PIXELS));
            }
            let px = (pw * ph) as u64;
            let big = w.model == ben3::ID;
            let model_bytes = if big { ben3::MODEL_BYTES } else { U2_MODEL_BYTES };
            let need = model_bytes + px * 3 + px * 4 + px * 2; // picture + alpha + png buffer (an estimate)
            if need > w.budget {
                return Err(memory_err(need, w.budget));
            }
            progress(1, steps);
            let net = loader.load(&w.model_file).map_err(model_err)?;
            let cut = if big { ben3::remove_background(&img, &*net, cancel) } else { removebg::remove_background(&img, &*net, cancel) };
            let r = cut.map_err(model_err)?;
            drop(net); // the weights are not needed while the file is written
            progress(2, steps);
            let rgba = pngout::encode_rgba(&r.rgba, pw, ph).map_err(write_err)?;
            let result = outfile::write_unique(&w.out_dir, &w.stem, "_nobg", "png", &rgba).map_err(write_err)?;
            let mask = if w.keep_mask {
                let g = pngout::encode_gray(&r.alpha, pw, ph).map_err(write_err)?;
                Some(outfile::write_unique(&w.out_dir, &w.stem, "_mask", "png", &g).map_err(write_err)?)
            } else {
                None
            };
            progress(3, steps);
            Ok(Outcome { result, mask, w: pw, h: ph })
        }
        Kind::Upscale => {
            if pw * ph > UPSCALE_MAX_PIXELS {
                return Err(too_large(pw, ph, UPSCALE_MAX_PIXELS));
            }
            let tile = upscale::choose_tile(pw, ph, w.budget, w.tile).map_err(|(need, have)| memory_err(need, have))?;
            let net = loader.load(&w.model_file).map_err(model_err)?;
            let opts = upscale::Options { tile, scale: w.scale };
            let big = upscale::upscale(&img, &*net, &opts, cancel, progress).map_err(model_err)?;
            let png = pngout::encode_rgb(&big.data, big.w, big.h).map_err(write_err)?;
            let result = outfile::write_unique(&w.out_dir, &w.stem, &format!("_x{}", w.scale), "png", &png).map_err(write_err)?;
            Ok(Outcome { result, mask: None, w: big.w, h: big.h })
        }
        // selecting an object is not one job with a file at the end: `select_api.rs`
        Kind::Select => Err(model_err("this model works with points".to_string())),
    }
}

// ------------------------------------------------------------------------------------------------ jobs

struct Inner {
    state: &'static str,
    done: u32,
    total: u32,
    started: Instant,
    ended: Option<Instant>,
    error: Option<String>,
    kind: Kind,
    model: String,
    name: String,
    scale: usize,
    out_path: Option<PathBuf>,
    mask_path: Option<PathBuf>,
    w: usize,
    h: usize,
    source: Option<Arc<Vec<u8>>>,
}

pub struct Job {
    pub(super) id: String,
    pub(super) cancel: AtomicBool,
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
    pub(super) fn new(kind: Kind, model: &str, name: &str, scale: usize, source: Arc<Vec<u8>>) -> Arc<Job> {
        Arc::new(Job {
            id: crate::history::HistoryStore::new_id(),
            cancel: AtomicBool::new(false),
            inner: Mutex::new(Inner { state: "running", done: 0, total: 1, started: Instant::now(), ended: None, error: None, kind, model: model.to_string(), name: name.to_string(), scale, out_path: None, mask_path: None, w: 0, h: 0, source: Some(source) }),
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

    pub(super) fn progress(&self, done: usize, total: usize) {
        let mut g = self.lock();
        g.done = done.min(u32::MAX as usize) as u32;
        g.total = total.max(1).min(u32::MAX as usize) as u32;
    }

    pub(crate) fn stop(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        let mut g = self.lock();
        if g.state == "running" {
            g.state = "stopping";
        }
    }

    pub(super) fn finish(&self, r: Result<Outcome, String>) {
        self.finish_with(r.map(|o| (Some(o.result), o.mask, o.w, o.h)));
    }

    /// The end of a job: the result file (none when a picture was only opened), the mask file, the width and the height.
    pub(super) fn finish_with(&self, r: Result<(Option<PathBuf>, Option<PathBuf>, usize, usize), String>) {
        let stopped = self.cancel.load(Ordering::SeqCst);
        let mut g = self.lock();
        g.ended = Some(Instant::now());
        match r {
            Ok((result, mask, w, h)) => {
                g.state = "done";
                g.done = g.total;
                g.out_path = result;
                g.mask_path = mask;
                g.w = w;
                g.h = h;
            }
            Err(e) => {
                g.state = if stopped || code_of(&e).as_deref() == Some("err_cancelled") { "stopped" } else { "failed" };
                g.error = if g.state == "failed" { Some(e) } else { None };
            }
        }
    }

    pub fn status_json(&self) -> Value {
        let g = self.lock();
        let secs = g.ended.unwrap_or_else(Instant::now).duration_since(g.started).as_secs_f32();
        let name_of = |p: &Option<PathBuf>| p.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string());
        json!({
            "id": self.id, "kind": g.kind.as_str(), "state": g.state, "done": g.done, "total": g.total, "error": g.error,
            "model": g.model, "name": g.name, "scale": g.scale, "width": g.w, "height": g.h, "seconds": secs,
            "out_path": g.out_path.as_ref().map(|p| p.display().to_string()), "out_name": name_of(&g.out_path),
            "mask_name": name_of(&g.mask_path), "has_source": g.source.is_some(),
        })
    }
}

#[cfg(test)]
impl Job {
    pub(crate) fn new_for_tests() -> Arc<Job> {
        Job::new(Kind::RemoveBg, "u2netp", "t", 4, Arc::new(Vec::new()))
    }

    pub(crate) fn finish_cancelled_for_tests(&self) {
        self.finish(Err(coded("err_cancelled", &[], "Cancelled.")));
    }

    pub(crate) fn fail_for_tests(&self, msg: &str) {
        self.finish(Err(msg.to_string()));
    }
}

#[cfg(test)]
pub(crate) fn register_for_tests(port: u16, job: Arc<Job>) -> Result<(), ()> {
    register(port, job)
}

/// Registers a job unless one is running on this port.
pub(super) fn register(port: u16, job: Arc<Job>) -> Result<(), ()> {
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    let list = m.entry(port).or_default();
    if list.iter().any(|j| j.is_active()) {
        return Err(());
    }
    list.insert(0, job);
    // the oldest finished jobs go (and with them the picture they held for the before and after view)
    list.truncate(JOBS_KEPT);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the request

#[derive(serde::Deserialize, Default)]
pub struct ToolBody {
    pub path: Option<String>,
    pub data: Option<String>,
    pub name: Option<String>,
    pub out_dir: Option<String>,
    pub scale: Option<u32>,
    pub tile: Option<u32>,
    pub mask: Option<bool>,
    pub model: Option<String>,
}

pub(super) fn err_input() -> ApiErr {
    err(StatusCode::BAD_REQUEST, "err_imgt_input", vec![], "Choose one picture file (PNG or JPEG) or send its data.")
}

fn is_image_name(p: &Path) -> bool {
    let n = p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    [".png", ".jpg", ".jpeg"].iter().any(|e| n.ends_with(e))
}

fn file_too_big() -> ApiErr {
    err(StatusCode::PAYLOAD_TOO_LARGE, "err_imgt_file_big", vec![human(MAX_FILE_BYTES as u64)], format!("The picture file is larger than {}.", human(MAX_FILE_BYTES as u64)))
}

/// The picture of a request: its bytes, the stem its result files take their name from and the folder it came from (a path only).
pub fn prepare_input(b: &ToolBody) -> Result<(Vec<u8>, String, Option<PathBuf>), ApiErr> {
    match (&b.path, &b.data) {
        (Some(p), None) => {
            let path = Path::new(p.trim());
            crate::fsafe::local_abs_path(path).map_err(|e| (StatusCode::BAD_REQUEST, e))?; // NET-07: before any file-system call
            if !path.is_absolute() || !is_image_name(path) {
                return Err(err_input());
            }
            let meta = std::fs::metadata(path).map_err(|_| err_input())?;
            if !meta.is_file() {
                return Err(err_input());
            }
            if meta.len() > MAX_FILE_BYTES as u64 {
                return Err(file_too_big());
            }
            let bytes = std::fs::read(path).map_err(|_| err_input())?;
            if !decode::looks_like_image(&bytes) {
                return Err(err_input());
            }
            let stem = outfile::safe_stem(&path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
            Ok((bytes, stem, path.parent().map(Path::to_path_buf)))
        }
        (None, Some(d)) => {
            let d = d.trim();
            let d = if d.starts_with("data:") { d.split_once(',').map(|x| x.1).unwrap_or("") } else { d };
            if d.len() > MAX_FILE_BYTES.div_ceil(3) * 4 {
                return Err(file_too_big());
            }
            if d.is_empty() || d.len() % 4 != 0 {
                return Err(err_input());
            }
            let pad = d.bytes().rev().take(2).take_while(|&c| c == b'=').count();
            let bytes = crate::image::b64_decode_exact(d, d.len() / 4 * 3 - pad).map_err(|_| err_input())?;
            if !decode::looks_like_image(&bytes) {
                return Err(err_input());
            }
            Ok((bytes, outfile::safe_stem(b.name.as_deref().unwrap_or("")), None))
        }
        _ => Err(err_input()),
    }
}

/// The folder of the results: the one the owner chose, or (a path as input only) the folder of the picture. It must exist.
pub fn resolve_out_dir(chosen: Option<&str>, parent: Option<PathBuf>) -> Result<PathBuf, ApiErr> {
    let bad = || err(StatusCode::BAD_REQUEST, "err_imgt_out_dir", vec![], "Choose an existing folder to save the result in.");
    let p = match chosen.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => PathBuf::from(s),
        None => parent.ok_or_else(bad)?,
    };
    crate::fsafe::local_abs_path(&p).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if !p.is_absolute() || !p.is_dir() {
        return Err(bad());
    }
    Ok(p)
}

/// The scale of an upscale request (default 4).
pub fn parse_scale(s: Option<u32>) -> Result<usize, ApiErr> {
    match s.unwrap_or(4) {
        2 => Ok(2),
        4 => Ok(4),
        _ => Err(err(StatusCode::BAD_REQUEST, "err_imgt_scale", vec![], "The scale must be 2 or 4.")),
    }
}

fn entry_for(b: &ToolBody, kind: Kind) -> &'static ToolEntry {
    b.model.as_deref().and_then(catalog::find).filter(|e| e.kind == kind).unwrap_or_else(|| catalog::for_kind(kind))
}

async fn start(st: Shared, kind: Kind, b: ToolBody) -> Result<Json<Value>, ApiErr> {
    let e = entry_for(&b, kind);
    if !catalog::is_installed(&st.paths.models, e) {
        return Err(err(StatusCode::BAD_REQUEST, "err_imgt_not_installed", vec![], "Download the model of this tool first."));
    }
    let scale = if kind == Kind::Upscale { parse_scale(b.scale)? } else { 4 };
    let tile = b.tile.map(|t| (t as usize).clamp(32, 384));
    let keep_mask = b.mask.unwrap_or(false);
    let (bytes, stem, parent, out_dir) = tokio::task::spawn_blocking(move || {
        let (bytes, stem, parent) = prepare_input(&b)?;
        let out = resolve_out_dir(b.out_dir.as_deref(), parent.clone())?;
        Ok::<_, ApiErr>((bytes, stem, parent, out))
    })
    .await
    .map_err(|_| err_input())??;
    let _ = parent;
    let bytes = Arc::new(bytes);
    let job = Job::new(kind, e.id, &stem, scale, bytes.clone());
    register(st.port, job.clone()).map_err(|_| err(StatusCode::CONFLICT, "err_imgt_busy", vec![], "A picture tool is already running. Wait until it ends or stop it."))?;
    let work = Work { kind, model: e.id, bytes, stem, out_dir, model_file: catalog::file_path(&st.paths.models, e), scale, tile, keep_mask, budget: budget_of(free_ram_bytes(st.port)) };
    let loader = loader_for(st.port);
    let j = job.clone();
    tokio::task::spawn_blocking(move || {
        let r = execute(&work, &*loader, &j.cancel, &|d, t| j.progress(d, t));
        j.finish(r);
    });
    Ok(Json(job.status_json()))
}

async fn removebg_route(State(st): State<Shared>, Json(b): Json<ToolBody>) -> Result<Json<Value>, ApiErr> {
    start(st, Kind::RemoveBg, b).await
}

async fn upscale_route(State(st): State<Shared>, Json(b): Json<ToolBody>) -> Result<Json<Value>, ApiErr> {
    start(st, Kind::Upscale, b).await
}

// ------------------------------------------------------------------------------------------------ models, download, jobs

fn entry_json(e: &ToolEntry, st: &Shared, running: &[String], active_model: Option<&str>, free: Option<u64>) -> Value {
    json!({
        "id": e.id, "name": e.name, "kind": e.kind.as_str(), "size": e.total_size(), "ram_mb": e.min_ram_mb, "license": e.license,
        "license_url": e.license_url, "license_note": e.license_note, "limits": e.limits, "credits": e.credits,
        "speed_note": e.speed_note, "experimental": e.experimental, "native": true, "available": e.available(),
        "installed": catalog::is_installed(&st.paths.models, e), "installing": running.contains(&job_id(e.id)),
        "working": active_model == Some(e.id), "free_mb": free.map(|f| f >> 20),
    })
}

async fn models_route(State(st): State<Shared>) -> Json<Value> {
    let running: Vec<String> = st.downloads.list().into_iter().filter(|p| p.state == "running").map(|p| p.id).collect();
    let active = jobs_of(st.port).into_iter().find(|j| j.is_active()).map(|j| j.model());
    let free = free_ram_bytes(st.port);
    let entries: Vec<Value> = catalog::all().into_iter().map(|e| entry_json(e, &st, &running, active.as_deref(), free)).collect();
    Json(json!({
        "entries": entries, "busy": active.is_some(), "max_file_mb": MAX_FILE_BYTES >> 20,
        "upscale_max_megapixels": UPSCALE_MAX_PIXELS as f64 / 1e6, "removebg_max_megapixels": REMOVEBG_MAX_PIXELS as f64 / 1e6,
    }))
}

#[derive(serde::Deserialize)]
struct IdBody {
    id: String,
}

/// The files of a download. `base`: the fake server of the tests (`BURITI_HF_BASE`), which replaces the Hugging Face origin.
pub fn specs_of(e: &ToolEntry, base: Option<&str>) -> Vec<PartSpec> {
    let url_of = |url: &str| match (base, url.strip_prefix(crate::hf::PUBLIC_BASE)) {
        (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
        _ => url.to_string(),
    };
    let mut v = vec![PartSpec { url: url_of(e.url), name: e.file.to_string(), size: e.size, sha256: e.sha256.to_string() }];
    v.extend(e.extra.iter().map(|x| PartSpec { url: url_of(x.url), name: x.file.to_string(), size: x.size, sha256: x.sha256.to_string() }));
    v
}

fn plan_error() -> ApiErr {
    (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid."))
}

async fn download_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(plan_error)?;
    if !e.available() {
        return Err(err(StatusCode::BAD_REQUEST, "err_imgt_unavailable", vec![], "This model cannot be downloaded yet."));
    }
    // a folder that is not complete (an old interrupted copy) is not an installed model: clear it so the download can start
    let dir = catalog::folder_of(&st.paths.models, e.id);
    if dir.exists() && !catalog::is_installed(&st.paths.models, e) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let job = job_id(e.id);
    st.downloads
        .start_folder_root("imgtools", "imgtools", st.paths.clone(), job.clone(), e.id.to_string(), specs_of(e, crate::hf::test_origin().map(|u| u.origin().ascii_serialization()).as_deref()), None)
        .map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": job })))
}

async fn delete_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::find(&b.id).ok_or_else(plan_error)?;
    if jobs_of(st.port).iter().any(|j| j.is_active() && j.model() == e.id) {
        return Err(err(StatusCode::CONFLICT, "err_imgt_in_use", vec![], "A tool is running with this model. Stop it first."));
    }
    if st.downloads.list().iter().any(|p| p.id == job_id(e.id) && p.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    if e.kind == Kind::Select {
        select_api::forget(st.port); // the open picture holds a graph of this model
    }
    let root = st.paths.models.join("imgtools");
    let mut existed = false;
    for p in [root.join(e.id), root.join(format!("{}.partdir", e.id))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            existed = true;
            std::fs::remove_dir_all(&p).map_err(|er| (StatusCode::BAD_REQUEST, coded_owned("err_dl_io", vec![er.to_string()], format!("Could not read or write the file: {er}"))))?;
        }
    }
    Ok(Json(json!({ "removed": existed })))
}

async fn jobs_route(State(st): State<Shared>) -> Json<Value> {
    Json(json!({ "jobs": jobs_of(st.port).iter().map(|j| j.status_json()).collect::<Vec<_>>() }))
}

async fn stop_route(State(st): State<Shared>) -> Json<Value> {
    let mut n = 0;
    for j in jobs_of(st.port) {
        if j.is_active() {
            j.stop();
            n += 1;
        }
    }
    Json(json!({ "stopping": n }))
}

fn png_response(bytes: Vec<u8>, content_type: &'static str) -> Response {
    let mut r = (StatusCode::OK, bytes).into_response();
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    r
}

async fn file_route(State(st): State<Shared>, AxPath((id, which)): AxPath<(String, String)>) -> Result<Response, ApiErr> {
    let not_found = || err(StatusCode::NOT_FOUND, "err_imgt_gone", vec![], "That picture is no longer available.");
    if id.len() != 16 || !id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return Err(not_found());
    }
    let job = jobs_of(st.port).into_iter().find(|j| j.id == id).ok_or_else(not_found)?;
    let (source, result, mask) = {
        let g = job.lock();
        (g.source.clone(), g.out_path.clone(), g.mask_path.clone())
    };
    match which.as_str() {
        "source" => {
            let s = source.ok_or_else(not_found)?;
            Ok(png_response((*s).clone(), decode::content_type(&s)))
        }
        "result" | "mask" => {
            let p = (if which == "result" { result } else { mask }).ok_or_else(not_found)?;
            let bytes = tokio::fs::read(&p).await.map_err(|_| not_found())?;
            Ok(png_response(bytes, "image/png"))
        }
        _ => Err(not_found()),
    }
}
