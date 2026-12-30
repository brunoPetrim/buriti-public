//! Compare two VIDEO models on the same prompt (A23-CMPVID-1): the "Video" tab of the Compare screen, the third one after Text and Images.
//!
//! The person picks two INSTALLED video models (never a download), writes one prompt and picks one size, one number of seconds and one
//! seed for both (so the comparison is fair; the steps are per model); the program makes one clip with model A and, when it is over, one
//! with model B, and the screen shows the two clips side by side as players with the time each took. Strictly one clip at a time: the
//! video engine loads a model for each clip and frees it before returning, so there is never more than one video model in memory.
//!
//! * `GET  /api/compare/video/models`    the installed video models (sizes, fps, frames, steps, memory verdict), the limits, the notice flag
//! * `GET  /api/compare/video/estimate`  the TIME verdict of both models for the current choice (`?model_a&model_b&size&seconds&steps_a&steps_b`)
//! * `POST /api/compare/video/run`       start: `{model_a, model_b, prompt, size?, seconds?, steps_a?, steps_b?, seed?, confirm_long?}`; ONE at a time
//! * `GET  /api/compare/video/job`       the state of the last run (`{"run": null}` if none), polled by the screen
//! * `POST /api/compare/video/cancel`    stops it (also the clip in progress)
//! * `GET  /api/compare/video/result?side=a|b`  the clip of that side (`video/mp4`, `image/webp` or `image/apng`), kept in memory only
//!
//! The same rules as Create video apply, through the `VidHost` seam: the acceptable-use notice must have been read on this device, the
//! prompt goes through the same checks and the same blocklist, the same memory verdict refuses a model that does not fit, and the same TIME
//! verdict (arithmetic from the speed of the CPU, in words) is shown before the start. When either run is expected to exceed about ten minutes
//! the start is refused until the request carries `confirm_long: true` (the screen asks the person first). NOTHING is stored: no entry in the
//! gallery of Create video, no file; the two clips live in memory until the next comparison and reach the disk only when the person presses
//! Save in the browser. The prompt is never logged.
//!
//! Create video has its own job (one global job, its recipe goes to the gallery) and is NOT used here, for the same reason as in the image
//! comparison: it would store an entry for each clip. The runner calls the `VideoEngine` itself and takes the global lock in the other
//! direction: while a comparison runs Create video answers "busy" (`video::blocks_others`), and a comparison does not start while Create
//! video, an image comparison, a text comparison or a recipe runs.
//!
//! The seam to `src/videogen/` (agent w4) is ONLY `video_glue.rs` (the `VidHost` and `VideoEngine` of the real program); this file and its
//! tests do not name `videogen`, so they compile and run with fakes.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use axum::{
    extract::{Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{errcode::coded, server::Shared};

type ApiErr = (StatusCode, String);

/// One clip is dropped after this long (the whole call of the engine, weights loading included).
pub const CLIP_TIMEOUT: Duration = Duration::from_secs(4 * 60 * 60);
/// After a stop or a timeout the engine gets this long to return before the run gives up on it.
pub const STOP_GRACE: Duration = Duration::from_secs(90);
/// A run whose estimate for either model is above this needs `confirm_long`.
pub const LONG_SECS: u64 = 600;
pub const PROMPT_MAX_CHARS: usize = 4000;
pub const SEED_MAX: u64 = 9_007_199_254_740_991;

/// Test hook: `BURITI_PLANT_A23_CMPVID=<n>` switches on planted bug number `n` (only in test builds).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_CMPVID").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the seam to the video engine

/// What a clip needs (the same for both models except the steps and the frame count that follows the fps of each model).
#[derive(Clone, Debug, PartialEq)]
pub struct VidReq {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub steps: u32,
    pub seed: u64,
    pub guidance: f32,
}

#[derive(Clone, Debug)]
pub struct VidProgress {
    /// `text`, `denoise`, `decode` or `encode` (anything else is shown as a generic line)
    pub stage: &'static str,
    pub step: u32,
    pub steps: u32,
}

/// The finished clip: the bytes of a playable file.
pub struct VidOut {
    pub bytes: Vec<u8>,
    /// `video/mp4`, `image/webp` or `image/apng`
    pub mime: String,
    pub frames: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
}

/// The video engine, as the comparison sees it: loads the model of `dir`, makes one clip, frees the model before it returns.
pub trait VideoEngine: Send + Sync {
    fn generate(&self, dir: &Path, req: &VidReq, cancel: &AtomicBool, progress: &dyn Fn(VidProgress)) -> Result<VidOut, String>;
}

/// An installed video model, as the comparison needs it.
#[derive(Clone, Debug)]
pub struct VidInfo {
    pub id: String,
    pub name: String,
    pub dir: PathBuf,
    pub sizes: Vec<(u32, u32)>,
    pub default_size: (u32, u32),
    pub fps: u32,
    pub frames_default: u32,
    pub frames_max: u32,
    pub steps: u32,
    pub max_steps: u32,
    pub guidance: f32,
    pub experimental: bool,
    pub ram_mb: u64,
    /// the memory verdict of Create video (`{"verdict": "fits"|"tight"|"no_fit", ...}`), passed on to the screen as it is
    pub fit: Value,
}

/// The TIME verdict of one clip: the seconds the arithmetic expects (None = it cannot tell) and the verdict word.
#[derive(Clone, Debug)]
pub struct TimeVerdict {
    pub seconds: Option<u64>,
    pub verdict: String,
}

/// What Create video decides for the comparison (the real one is in `video_glue.rs`, the tests use a fake).
pub trait VidHost: Send + Sync {
    fn installed(&self, st: &Shared) -> Vec<VidInfo>;
    fn engine(&self, port: u16) -> Option<Arc<dyn VideoEngine>>;
    /// the acceptable-use notice of Create video was read on this device
    fn notice_read(&self, st: &Shared, headers: &HeaderMap) -> bool;
    /// the checks and the blocklist of Create video on the prompt; Ok = the prompt to use (trimmed)
    fn check_prompt(&self, prompt: &str) -> Result<String, ApiErr>;
    /// the memory verdict right now: Err = the (coded) message of a model that does not fit
    fn ram_check(&self, st: &Shared, info: &VidInfo) -> Result<(), String>;
    fn time_verdict(&self, st: &Shared, info: &VidInfo, width: u32, height: u32, frames: u32, steps: u32) -> TimeVerdict;
    /// a Create video job runs
    fn create_busy(&self, port: u16) -> bool;
    fn random_seed(&self) -> u64;
}

#[cfg(test)]
pub(crate) static HOSTS: Mutex<Vec<(u16, Arc<dyn VidHost>)>> = Mutex::new(Vec::new());

fn host_for(port: u16) -> Arc<dyn VidHost> {
    #[cfg(test)]
    {
        if let Some((_, h)) = HOSTS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
            return h.clone();
        }
    }
    let _ = port;
    super::video_glue::real_host()
}

// ------------------------------------------------------------------------------------------------ what the person asked for

#[derive(Clone)]
pub struct VidModel {
    pub id: String,
    pub name: String,
    pub dir: PathBuf,
    pub steps: u32,
    pub frames: u32,
    pub fps: u32,
    pub guidance: f32,
}

#[derive(Clone)]
pub struct VidParams {
    pub models: [VidModel; 2],
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    /// ONE seed for both clips
    pub seed: u64,
    pub timeout: Duration,
    pub grace: Duration,
    /// the port of the server that started it (0 in unit tests): the busy state is per server
    pub port: u16,
    /// the memory verdict of a model (by id), read right before its clip
    pub ram_ok: Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>,
}

/// What a request becomes (pure, tested with `VidInfo` values).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub size: (u32, u32),
    pub seconds: f32,
    pub frames: [u32; 2],
    pub steps: [u32; 2],
}

pub fn parse_size(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.trim().split_once('x')?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h))
}

/// The sizes both models make, in the order of model A.
pub fn common_sizes(a: &VidInfo, b: &VidInfo) -> Vec<(u32, u32)> {
    a.sizes.iter().copied().filter(|s| b.sizes.contains(s)).collect()
}

/// The seconds both models make at their default frame count (the shorter one), one decimal.
pub fn default_seconds(a: &VidInfo, b: &VidInfo) -> f32 {
    let s = |i: &VidInfo| i.frames_default as f32 / i.fps.max(1) as f32;
    ((s(a).min(s(b))) * 10.0).floor() / 10.0
}

/// The longest clip in seconds that both models make.
pub fn max_seconds(a: &VidInfo, b: &VidInfo) -> f32 {
    let s = |i: &VidInfo| i.frames_max as f32 / i.fps.max(1) as f32;
    ((s(a).min(s(b))) * 10.0).floor() / 10.0
}

fn frames_for(i: &VidInfo, seconds: f32) -> u32 {
    ((seconds * i.fps as f32).round() as u32).max(1)
}

/// The size, the seconds and the steps of a request. `size` None = the default of A when B makes it too, else the first common one.
/// `seconds` None = the shorter default of the two. Steps None = the default of each model. ONE number of seconds for both models: the
/// frames follow the fps of each one.
pub fn plan(a: &VidInfo, b: &VidInfo, size: Option<(u32, u32)>, seconds: Option<f32>, steps_a: Option<u32>, steps_b: Option<u32>) -> Result<Plan, String> {
    let size = match size {
        Some(s) => {
            for e in [a, b] {
                if !e.sizes.contains(&s) && !plant(11) {
                    let sz = format!("{}x{}", s.0, s.1);
                    return Err(coded("err_cmp_vid_size", &[sz.as_str(), e.name.as_str()], format!("{} does not make clips of {sz} pixels. Choose a size both models accept.", e.name)));
                }
            }
            s
        }
        None => {
            if b.sizes.contains(&a.default_size) {
                a.default_size
            } else {
                match common_sizes(a, b).first() {
                    Some(s) => *s,
                    None => return Err(coded("err_cmp_vid_nosize", &[], "These two models have no clip size in common.")),
                }
            }
        }
    };
    let seconds = seconds.unwrap_or_else(|| default_seconds(a, b));
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(coded("err_cmp_vid_seconds_bad", &[], "Choose a length in seconds above zero."));
    }
    let mut frames = [0u32; 2];
    for (k, e) in [a, b].into_iter().enumerate() {
        let n = frames_for(e, seconds);
        if n > e.frames_max && !plant(14) {
            let max = format!("{:.1}", e.frames_max as f32 / e.fps.max(1) as f32);
            return Err(coded("err_cmp_vid_seconds", &[e.name.as_str(), max.as_str()], format!("{} makes clips of up to {max} seconds.", e.name)));
        }
        frames[k] = n;
    }
    let mut steps = [0u32; 2];
    for (k, (e, given)) in [(a, steps_a), (b, steps_b)].into_iter().enumerate() {
        let n = given.unwrap_or(e.steps);
        if (n == 0 || n > e.max_steps) && !plant(12) {
            let max = e.max_steps.to_string();
            return Err(coded("err_cmp_vid_steps", &[e.name.as_str(), max.as_str()], format!("{} works in 1 to {max} steps.", e.name)));
        }
        steps[k] = n;
    }
    Ok(Plan { size, seconds, frames, steps })
}

/// The choice of the two models (before anything else is looked at).
pub fn check_pick(a: &str, b: &str) -> Result<(), String> {
    let (a, b) = (a.trim(), b.trim());
    if a.is_empty() || b.is_empty() {
        return Err(coded("err_cmp_vid_pick", &[], "Choose two video models."));
    }
    if a == b && !plant(8) {
        return Err(coded("err_cmp_vid_same", &[], "Choose two different video models."));
    }
    Ok(())
}

/// A run is long when the estimate of either model is above `LONG_SECS`.
pub fn is_long(times: &[TimeVerdict]) -> bool {
    times.iter().any(|t| t.seconds.is_some_and(|s| s > LONG_SECS))
}

// ------------------------------------------------------------------------------------------------ the state the screen polls

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct VidSide {
    pub model: String,
    pub name: String,
    /// `pending`, `running`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    pub stage: &'static str,
    pub step: u32,
    pub steps: u32,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    /// frames asked for
    pub frames: u32,
    pub fps: u32,
    pub guidance: f32,
    pub error: Option<String>,
    /// from the call of the engine to the clip (milliseconds); includes loading the weights
    pub total_ms: Option<u64>,
    pub bytes: Option<usize>,
    pub mime: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct VidView {
    pub run: u64,
    /// `running`, `done`, `failed` (a model could not make its clip) or `cancelled`
    pub status: &'static str,
    pub current: usize,
    pub sides: Vec<VidSide>,
    pub width: u32,
    pub height: u32,
    pub seconds: f32,
    pub seed: u64,
    pub prompt_chars: usize,
}

pub struct VidFile {
    pub bytes: Vec<u8>,
    pub mime: String,
}

type Clips = Arc<Mutex<[Option<Arc<VidFile>>; 2]>>;

static RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Calls of the engine that have not returned yet (a stopped clip whose engine is slow to stop): the next run never starts on top.
static IN_FLIGHT: Mutex<Vec<u16>> = Mutex::new(Vec::new());

struct InFlight(u16);

impl InFlight {
    fn new(port: u16) -> InFlight {
        IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).push(port);
        InFlight(port)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut v = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = v.iter().position(|p| *p == self.0) {
            v.remove(i);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Stop {
    Cancel,
    Timeout,
}

fn stage_name(s: &str) -> &'static str {
    match s {
        "text" => "text",
        "denoise" => "denoise",
        "decode" => "decode",
        "encode" => "encode",
        _ => "other",
    }
}

pub struct VidRunner {
    params: VidParams,
    view: Arc<Mutex<VidView>>,
    clips: Clips,
    cancel: Arc<AtomicBool>,
}

impl VidRunner {
    pub fn new(params: VidParams, cancel: Arc<AtomicBool>) -> VidRunner {
        let sides = params
            .models
            .iter()
            .map(|m| VidSide {
                model: m.id.clone(),
                name: m.name.clone(),
                status: "pending",
                stage: "text",
                step: 0,
                steps: m.steps,
                seed: params.seed,
                width: params.width,
                height: params.height,
                frames: m.frames,
                fps: m.fps,
                guidance: m.guidance,
                error: None,
                total_ms: None,
                bytes: None,
                mime: None,
            })
            .collect();
        let seconds = params.models[0].frames as f32 / params.models[0].fps.max(1) as f32;
        let view = VidView { run: RUN_SEQ.fetch_add(1, Ordering::SeqCst), status: "running", current: 0, sides, width: params.width, height: params.height, seconds, seed: params.seed, prompt_chars: params.prompt.chars().count() };
        VidRunner { params, view: Arc::new(Mutex::new(view)), clips: Arc::new(Mutex::new([None, None])), cancel }
    }

    pub fn view_handle(&self) -> Arc<Mutex<VidView>> {
        self.view.clone()
    }

    pub fn clips_handle(&self) -> Clips {
        self.clips.clone()
    }

    fn edit<R>(&self, f: impl FnOnce(&mut VidView) -> R) -> R {
        f(&mut self.view.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn cancelled(&self) -> bool {
        !plant(3) && self.cancel.load(Ordering::SeqCst)
    }

    fn fail(&self, i: usize, msg: String) {
        self.edit(|v| {
            v.sides[i].status = "failed";
            v.sides[i].error = Some(msg);
        });
    }

    /// Makes the clip of model `i`. Returns false when the engine did not return in time after a stop (the run must not go on).
    async fn run_side(&self, eng: &Arc<dyn VideoEngine>, i: usize) -> bool {
        let m = self.params.models[i].clone();
        if !plant(9) {
            if let Err(e) = (self.params.ram_ok)(&m.id) {
                self.fail(i, e);
                return true;
            }
        }
        self.edit(|v| {
            v.current = i;
            v.sides[i].status = "running";
        });
        let seed = if plant(2) && i == 1 { self.params.seed.wrapping_add(1) } else { self.params.seed };
        let req = VidReq { prompt: self.params.prompt.clone(), width: self.params.width, height: self.params.height, frames: m.frames, steps: m.steps, seed, guidance: m.guidance };
        let clip_cancel = Arc::new(AtomicBool::new(false));
        let guard = InFlight::new(self.params.port);
        let (e2, cc, dir, view) = (eng.clone(), clip_cancel.clone(), m.dir.clone(), self.view.clone());
        let id = m.id.clone();
        let t0 = Instant::now();
        let mut h = tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let _work = crate::health::begin("video", &id); // the mark of the flight recorder
            let on = |p: VidProgress| {
                let mut v = view.lock().unwrap_or_else(|e| e.into_inner());
                v.sides[i].stage = stage_name(p.stage);
                v.sides[i].step = p.step;
            };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e2.generate(&dir, &req, &cc, &on)))
        });
        let deadline = t0 + self.params.timeout;
        let mut why: Option<Stop> = None;
        let mut grace_end = t0;
        let joined = loop {
            tokio::select! {
                r = &mut h => break Some(r),
                _ = tokio::time::sleep(Duration::from_millis(25)) => {}
            }
            let now = Instant::now();
            if why.is_none() {
                if self.cancelled() {
                    why = Some(Stop::Cancel);
                } else if now >= deadline && !plant(4) {
                    why = Some(Stop::Timeout);
                }
                if why.is_some() {
                    clip_cancel.store(true, Ordering::SeqCst);
                    grace_end = now + self.params.grace;
                }
            } else if now >= grace_end {
                break None;
            }
        };
        let ms = t0.elapsed().as_millis() as u64;
        let stuck = joined.is_none();
        let timeout_msg = || coded("err_cmp_vid_timeout", &[], "The model took too long to make the clip and was stopped.");
        match (why, joined) {
            (Some(Stop::Cancel), _) => self.edit(|v| v.sides[i].status = "cancelled"),
            (Some(Stop::Timeout), _) => self.fail(i, if stuck { coded("err_cmp_vid_stuck", &[], "The video engine did not stop in time. Wait a moment before trying again.") } else { timeout_msg() }),
            (None, Some(Ok(Ok(Ok(out))))) => {
                let n = out.bytes.len();
                let (mime, frames, fps, width, height) = (out.mime.clone(), out.frames, out.fps, out.width, out.height);
                self.clips.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(Arc::new(VidFile { bytes: out.bytes, mime: out.mime }));
                self.edit(|v| {
                    v.sides[i].status = "done";
                    v.sides[i].total_ms = Some(ms);
                    v.sides[i].bytes = Some(n);
                    v.sides[i].mime = Some(mime);
                    v.sides[i].frames = frames;
                    v.sides[i].fps = fps;
                    v.sides[i].width = width;
                    v.sides[i].height = height;
                    v.sides[i].stage = "encode";
                    v.sides[i].step = v.sides[i].steps;
                });
            }
            (None, Some(Ok(Ok(Err(e))))) => self.fail(i, coded("err_vid_failed", &[e.as_str()], format!("Video generation failed: {e}"))),
            (None, _) => {
                let e = "the engine stopped unexpectedly";
                self.fail(i, coded("err_vid_failed", &[e], format!("Video generation failed: {e}")));
            }
        }
        // the run log (A36-RUNLOG): one line per clip, the model and the numbers, never the prompt
        if crate::runlog::enabled() {
            let (outcome, code) = match self.edit(|v| v.sides[i].status) {
                "done" => ("ok", ""),
                "cancelled" => ("cancelled", ""),
                _ => ("error", "err_vid_failed"),
            };
            let mut r = crate::runlog::Run::new("video");
            r.model = m.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| m.id.clone());
            r.model_id = m.id.clone();
            r.engine = "own".to_string();
            r.processor = "cpu".to_string();
            r.total_ms = Some(ms);
            r.extra = vec![("frames", f64::from(m.frames)), ("width", f64::from(self.params.width)), ("height", f64::from(self.params.height)), ("steps", f64::from(m.steps))];
            r.outcome = outcome;
            r.error_code = code.to_string();
            crate::runlog::record(r);
        }
        !stuck || plant(13)
    }

    /// Makes the clip of model A, then the one of model B. ONE clip at a time.
    pub async fn run(&self, eng: Arc<dyn VideoEngine>) {
        if plant(1) {
            // planted: both models at once
            tokio::join!(self.run_side(&eng, 0), self.run_side(&eng, 1));
        } else {
            for i in 0..2 {
                if i == 1 && self.cancelled() {
                    break;
                }
                let alive = self.run_side(&eng, i).await;
                if !alive {
                    break;
                }
                if plant(15) && self.view.lock().unwrap_or_else(|e| e.into_inner()).sides[i].status == "failed" {
                    break;
                }
            }
        }
        let cancelled = self.cancel.load(Ordering::SeqCst);
        self.edit(|v| {
            for s in v.sides.iter_mut().filter(|s| s.status == "pending") {
                s.status = "cancelled";
            }
            v.status = if cancelled {
                "cancelled"
            } else if v.sides.iter().any(|s| s.status == "failed") {
                "failed"
            } else {
                "done"
            };
        });
    }
}

// ------------------------------------------------------------------------------------------------ the run in progress

struct Active {
    view: Arc<Mutex<VidView>>,
    cancel: Arc<AtomicBool>,
    running: AtomicBool,
    clips: Clips,
    models: [String; 2],
    port: u16,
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

fn is_busy(a: &Active) -> bool {
    a.running.load(Ordering::SeqCst) && a.view.lock().unwrap_or_else(|e| e.into_inner()).status == "running"
}

/// A video comparison of the server on `port` is going on, or a clip of one is still inside the engine after a stop.
pub fn any_running_on(port: u16) -> bool {
    active_run().is_some_and(|a| a.port == port && is_busy(&a)) || (!plant(5) && IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).contains(&port))
}

/// What Create video (and the other comparisons) ask before they start (false when planted: the comparison does not block them).
pub fn blocks_others(port: u16) -> bool {
    !plant(16) && any_running_on(port)
}

/// The comparison makes a clip with this model now (Models must not delete it).
pub fn uses_model(id: &str) -> bool {
    !plant(18) && active_run().is_some_and(|a| is_busy(&a) && a.models.iter().any(|m| m == id))
}

fn view_json(a: &Active) -> Value {
    let v = a.view.lock().unwrap_or_else(|e| e.into_inner());
    json!({ "run": serde_json::to_value(&*v).unwrap_or(Value::Null) })
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_cmp_vid_busy", &[], "A clip is being made now (a comparison or Create video). Wait for it to finish or stop it."))
}

pub fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(10) {
        return Err((StatusCode::FORBIDDEN, coded("err_cmp_vid_owner", &[], "Comparing models can only be done on the computer that runs Buriti.")));
    }
    Ok(())
}

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/compare/video/models", get(models))
        .route("/compare/video/estimate", get(estimate))
        .route("/compare/video/run", post(run_start))
        .route("/compare/video/job", get(run_state))
        .route("/compare/video/cancel", post(run_cancel))
        .route("/compare/video/result", get(result))
}

fn engine_for(host: &Arc<dyn VidHost>, port: u16) -> Result<Arc<dyn VideoEngine>, ApiErr> {
    host.engine(port).ok_or((StatusCode::SERVICE_UNAVAILABLE, coded("err_vid_not_ready", &[], "Video generation is not available in this build yet.")))
}

fn size_str(s: (u32, u32)) -> String {
    format!("{}x{}", s.0, s.1)
}

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let host = host_for(st.port);
    let (st2, h2) = (st.clone(), host.clone());
    let list = tokio::task::spawn_blocking(move || h2.installed(&st2)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let models: Vec<Value> = list
        .iter()
        .map(|e| {
            json!({ "id": e.id, "name": e.name, "sizes": e.sizes.iter().map(|s| size_str(*s)).collect::<Vec<_>>(), "default_size": size_str(e.default_size),
                "fps": e.fps, "frames_default": e.frames_default, "frames_max": e.frames_max, "steps": e.steps, "max_steps": e.max_steps, "guidance": e.guidance,
                "experimental": e.experimental, "ram_mb": e.ram_mb, "fit": e.fit })
        })
        .collect();
    let ready = host.engine(st.port).is_some();
    Ok(Json(json!({
        "models": models, "ready": ready, "running": any_running_on(st.port) || host.create_busy(st.port), "notice_ack": host.notice_read(&st, &headers),
        "limits": { "prompt_max": PROMPT_MAX_CHARS, "seed_max": SEED_MAX, "long_secs": LONG_SECS },
    })))
}

fn pick_info(list: &[VidInfo], id: &str) -> Result<VidInfo, ApiErr> {
    let id = id.trim();
    list.iter().find(|e| e.id == id).cloned().ok_or_else(|| (StatusCode::BAD_REQUEST, coded("err_cmp_vid_model", &[id], format!("The video model {id} is not installed."))))
}

fn ram_refusal(host: &Arc<dyn VidHost>, st: &Shared, e: &VidInfo) -> Result<(), String> {
    host.ram_check(st, e)
}

/// The time verdicts of both models for a plan (the same function feeds the estimate route and the start).
fn verdicts(host: &Arc<dyn VidHost>, st: &Shared, a: &VidInfo, b: &VidInfo, p: &Plan) -> [TimeVerdict; 2] {
    [
        host.time_verdict(st, a, p.size.0, p.size.1, p.frames[0], p.steps[0]),
        host.time_verdict(st, b, p.size.0, p.size.1, p.frames[1], p.steps[1]),
    ]
}

#[derive(Deserialize)]
struct EstQuery {
    #[serde(default)]
    model_a: String,
    #[serde(default)]
    model_b: String,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    seconds: Option<f32>,
    #[serde(default)]
    steps_a: Option<u32>,
    #[serde(default)]
    steps_b: Option<u32>,
}

async fn estimate(State(st): State<Shared>, headers: HeaderMap, Query(q): Query<EstQuery>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    check_pick(&q.model_a, &q.model_b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let host = host_for(st.port);
    let (st2, h2) = (st.clone(), host.clone());
    let list = tokio::task::spawn_blocking(move || h2.installed(&st2)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let (a, b) = (pick_info(&list, &q.model_a)?, pick_info(&list, &q.model_b)?);
    let size = match q.size.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => Some(parse_size(s).ok_or_else(|| (StatusCode::BAD_REQUEST, coded("err_cmp_vid_size", &[s, "?"], format!("{s} is not a clip size."))))?),
        None => None,
    };
    let p = plan(&a, &b, size, q.seconds, q.steps_a, q.steps_b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let t = verdicts(&host, &st, &a, &b, &p);
    let sides: Vec<Value> = [&a, &b]
        .iter()
        .enumerate()
        .map(|(k, e)| json!({ "model": e.id, "name": e.name, "frames": p.frames[k], "steps": p.steps[k], "seconds": t[k].seconds, "verdict": t[k].verdict }))
        .collect();
    Ok(Json(json!({ "size": size_str(p.size), "clip_seconds": p.seconds, "long": is_long(&t), "long_secs": LONG_SECS, "sides": sides })))
}

#[derive(Deserialize)]
struct RunBody {
    #[serde(default)]
    model_a: String,
    #[serde(default)]
    model_b: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    seconds: Option<f32>,
    #[serde(default)]
    steps_a: Option<u32>,
    #[serde(default)]
    steps_b: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    confirm_long: bool,
}

async fn run_start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let host = host_for(st.port);
    if any_running_on(st.port) || crate::lora_job::is_busy(st.port) || super::api::any_running() || crate::recipes::api::any_running() || super::images::any_running_on(st.port) || (!plant(17) && host.create_busy(st.port)) {
        return Err(busy());
    }
    check_pick(&b.model_a, &b.model_b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    // the prompt and the blocklist: the checks of Create video
    let prompt = match host.check_prompt(&b.prompt) {
        Ok(p) => p,
        Err((_, m)) if plant(6) && crate::errcode::code_of(&m).as_deref() == Some("err_img_blocked") => b.prompt.trim().to_string(),
        Err(e) => return Err(e),
    };
    if let Some(s) = b.seed {
        if s > SEED_MAX {
            return Err((StatusCode::BAD_REQUEST, coded("err_vid_seed", &[], "The seed must be a whole number from 0 to 9007199254740991.")));
        }
    }
    let (st2, h2) = (st.clone(), host.clone());
    let list = tokio::task::spawn_blocking(move || h2.installed(&st2)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let (ea, eb) = (pick_info(&list, &b.model_a)?, pick_info(&list, &b.model_b)?);
    let size = match b.size.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => Some(parse_size(s).ok_or_else(|| (StatusCode::BAD_REQUEST, coded("err_cmp_vid_size", &[s, "?"], format!("{s} is not a clip size."))))?),
        None => None,
    };
    let p = plan(&ea, &eb, size, b.seconds, b.steps_a, b.steps_b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if !plant(7) && !host.notice_read(&st, &headers) {
        return Err((StatusCode::BAD_REQUEST, coded("err_cmp_vid_notice", &[], "Read the notice about what Buriti does not make before the first clip.")));
    }
    let engine = engine_for(&host, st.port)?;
    if !plant(9) {
        for e in [&ea, &eb] {
            ram_refusal(&host, &st, e).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
        }
    }
    // the TIME verdict: a run that is expected to take more than about ten minutes in either model needs the person's yes
    if !b.confirm_long && !plant(21) {
        let t = verdicts(&host, &st, &ea, &eb, &p);
        if is_long(&t) {
            return Err((StatusCode::CONFLICT, coded("err_cmp_vid_confirm", &[], "This comparison is expected to take more than 10 minutes for at least one model. Confirm it to start.")));
        }
    }
    let seed = b.seed.unwrap_or_else(|| host.random_seed());
    let model = |e: &VidInfo, k: usize| VidModel { id: e.id.clone(), name: e.name.clone(), dir: e.dir.clone(), steps: p.steps[k], frames: p.frames[k], fps: e.fps, guidance: e.guidance };
    let (st3, h3) = (st.clone(), host.clone());
    let infos: Vec<VidInfo> = vec![ea.clone(), eb.clone()];
    let ram_ok: Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync> = Arc::new(move |id: &str| match infos.iter().find(|e| e.id == id) {
        Some(e) => h3.ram_check(&st3, e),
        None => Ok(()),
    });
    let params = VidParams { models: [model(&ea, 0), model(&eb, 1)], prompt, width: p.size.0, height: p.size.1, seed, timeout: CLIP_TIMEOUT, grace: STOP_GRACE, port: st.port, ram_ok };
    let ids = [ea.id.clone(), eb.id.clone()];
    start_run(&st, params, engine, ids)
}

/// Registers the run and spawns it.
fn start_run(st: &Shared, params: VidParams, engine: Arc<dyn VideoEngine>, models: [String; 2]) -> Result<Json<Value>, ApiErr> {
    crate::devpanel::log(format!("[compare-video] {} + {} {}x{}, seeds equal, started", models[0], models[1], params.width, params.height));
    let cancel = Arc::new(AtomicBool::new(false));
    let port = params.port;
    let runner = VidRunner::new(params, cancel.clone());
    let a = Arc::new(Active { view: runner.view_handle(), cancel, running: AtomicBool::new(true), clips: runner.clips_handle(), models, port });
    {
        let mut slot = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        // two starts at the same moment: the second one loses
        if slot.as_ref().is_some_and(|x| is_busy(x)) {
            return Err(busy());
        }
        *slot = Some(a.clone());
    }
    let first = view_json(&a);
    let history_dir = st.paths.history.clone();
    tokio::spawn(crate::runlog::scoped_route("compare", async move {
        let _guard = RunGuard(a.clone());
        runner.run(engine).await;
        if plant(19) {
            // planted: the clips are written to the history folder
            let _ = std::fs::create_dir_all(&history_dir);
            for (i, c) in a.clips.lock().unwrap_or_else(|e| e.into_inner()).iter().enumerate() {
                if let Some(c) = c {
                    let _ = std::fs::write(history_dir.join(format!("compare-{i}.clip")), &c.bytes);
                }
            }
        }
        crate::devpanel::log("[compare-video] ended");
    }));
    Ok(Json(first))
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
            }
            Ok(Json(view_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}

#[derive(Deserialize)]
struct SideQuery {
    side: String,
}

/// `a` and `b` are the two sides (0 and 1 are accepted too, like the picture route of the image tab).
fn side_index(s: &str) -> Option<usize> {
    match s.trim() {
        "a" | "A" | "0" => Some(0),
        "b" | "B" | "1" => Some(1),
        _ => None,
    }
}

async fn result(headers: HeaderMap, Query(q): Query<SideQuery>) -> Result<Response, ApiErr> {
    owner_only(&headers)?;
    let none = || (StatusCode::NOT_FOUND, coded("err_cmp_vid_noclip", &[], "There is no clip yet."));
    let a = active_run().ok_or_else(none)?;
    let side = side_index(&q.side).ok_or_else(none)?;
    let side = if plant(20) { 1 - side } else { side };
    let f = a.clips.lock().unwrap_or_else(|e| e.into_inner())[side].clone().ok_or_else(none)?;
    // the type comes from the engine, but only a video or animated-image type is ever sent back
    let mime = match f.mime.as_str() {
        "video/mp4" => "video/mp4",
        "image/webp" => "image/webp",
        "image/apng" => "image/apng",
        _ => "application/octet-stream",
    };
    Ok(([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-store"), (header::X_CONTENT_TYPE_OPTIONS, "nosniff")], f.bytes.clone()).into_response())
}
