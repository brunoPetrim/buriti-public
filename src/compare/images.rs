//! Compare two IMAGE models on the same prompt (A20-CMPIMG-1): the "Images" tab of the Compare screen.
//!
//! The person picks two INSTALLED image models (never a download), writes one prompt and picks one size and one seed for both (so the
//! comparison is fair); the program draws one picture with model A and, when it is over, one with model B, and the screen shows the two
//! pictures side by side with the time each took. Strictly one picture at a time: the image engine loads a model for each picture and
//! frees it before returning (`ImageBackend` contract), so there is never more than one image model in memory.
//!
//! * `GET  /api/compare/images/models`      the installed image models (sizes, steps, fit), the limits, whether the notice was read
//! * `POST /api/compare/images/run`         start: `{model_a, model_b, prompt, size?, steps_a?, steps_b?, seed?, decoder?}`; ONE at a time
//! * `GET  /api/compare/images/run`         the state of the last run (`{"run": null}` if none), polled by the screen
//! * `POST /api/compare/images/run/cancel`  stops it (also the picture in progress, between steps)
//! * `GET  /api/compare/images/picture?side=0|1`  the PNG of that side (`image/png`), kept in memory only
//!
//! The same rules as Create image apply: the acceptable-use notice must have been read on this device (`/api/imagegen/notice`), the
//! prompt goes through the same checks and the same blocklist (`imagegen::api::parse`), the same memory verdict (`fit_json`) refuses a
//! model that does not fit. NOTHING is stored: no recipe in the picture list, no file; the two pictures live in memory until the next
//! comparison and are written to disk only when the person presses Save in the browser. The prompt is never logged.
//!
//! The job system of Create image (`imagegen::api::Job`: one global job, its recipe goes to the picture list) is NOT used: it would store
//! a recipe for each picture. The runner calls the `ImageBackend` itself and takes the same global lock in the other direction: while a
//! comparison runs Create image and the `/v1` images route answer "busy" (`images::blocks_others`), and a comparison does not start
//! while a Create image job runs.
//!
//! Memory (A27-E7): when the verdict of an image model is not "fits" and a chat model is loaded, the chat model is unloaded before the
//! drawing (`Engine::release`: it loads again on the next request), the view says so (`chat_unloaded`) and the screen tells the person.
//! Nothing is unloaded when the model cannot fit on this computer even with all the memory free. The verdict looks at the memory that
//! is free NOW; it is read at the start (both models) and again right before each picture; a model that does not fit fails alone with a
//! message, the other one is still drawn.
//!
//! The time of a picture is the whole call of the engine: it includes loading the weights of that model (the engine loads them for each
//! picture). `load_ms` is the part spent opening them and building the networks (`imagegen::loadclock`), `draw_ms` the rest.

use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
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

use crate::{
    errcode::coded,
    imagegen::{
        api as igapi,
        catalog::{self, ImgEntry},
        gallery::Gallery,
        loadclock, png, GenRequest, ImageBackend, Progress,
    },
    fit::Machine,
    server::Shared,
};

type ApiErr = (StatusCode, String);

/// One picture is dropped after this long (the whole call of the engine, weights loading included).
pub const PICTURE_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// After a stop or a timeout the engine gets this long to return before the run gives up on it (the next picture never starts while
/// the engine still holds the first model: the busy state lasts until it really returns).
pub const STOP_GRACE: Duration = Duration::from_secs(60);

/// Test hook: `BURITI_PLANT_A20_CMPIMG=<n>` switches on planted bug number `n` (only in test builds).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A20_CMPIMG").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ what the person asked for

/// One of the two models of a run, resolved from the catalog.
#[derive(Clone)]
pub struct ImgModel {
    pub id: String,
    pub name: String,
    /// the folder of the model (`models/imagegen/<id>`)
    pub dir: PathBuf,
    pub steps: u32,
    pub guidance: f32,
}

#[derive(Clone)]
pub struct ImgParams {
    pub models: [ImgModel; 2],
    pub prompt: String,
    pub size: u32,
    /// ONE seed for both pictures
    pub seed: u64,
    pub fast_decode: bool,
    pub timeout: Duration,
    pub grace: Duration,
    /// the port of the server that started it (0 in unit tests): the busy state is per server
    pub port: u16,
    /// the memory verdict of a model (by id), read right before its picture
    pub ram_ok: Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>,
}

/// The sizes and steps of a request (pure, tested with catalog entries). `size` None = the default both models accept: the default of A
/// when B accepts it, else the first size of A that B accepts. Steps None = the default of each model (the rule of Create image).
pub fn plan(a: &ImgEntry, b: &ImgEntry, size: Option<u32>, steps_a: Option<u32>, steps_b: Option<u32>) -> Result<(u32, [u32; 2]), String> {
    let size = match size {
        Some(s) => {
            for e in [a, b] {
                if !e.sizes.contains(&s) && !plant(11) {
                    return Err(coded("err_cmp_img_size", &[s.to_string().as_str(), e.name], format!("{} does not draw pictures of {s} x {s} pixels. Choose a size both models accept.", e.name)));
                }
            }
            s
        }
        None => {
            if b.sizes.contains(&a.default_size) {
                a.default_size
            } else {
                match a.sizes.iter().copied().find(|s| b.sizes.contains(s)) {
                    Some(s) => s,
                    None => return Err(coded("err_cmp_img_nosize", &[], "These two models have no picture size in common.")),
                }
            }
        }
    };
    let mut steps = [0u32; 2];
    for (i, (e, given)) in [(a, steps_a), (b, steps_b)].into_iter().enumerate() {
        let n = given.unwrap_or(e.default_steps);
        if (n == 0 || n > e.max_steps) && !plant(12) {
            let max = e.max_steps.to_string();
            return Err(coded("err_cmp_img_steps", &[e.name, max.as_str()], format!("{} draws in 1 to {max} steps.", e.name)));
        }
        steps[i] = n;
    }
    Ok((size, steps))
}

/// The choice of the two models (before anything else is looked at).
pub fn check_pick(a: &str, b: &str) -> Result<(), String> {
    let (a, b) = (a.trim(), b.trim());
    if a.is_empty() || b.is_empty() {
        return Err(coded("err_cmp_img_pick", &[], "Choose two image models."));
    }
    if a == b && !plant(8) {
        return Err(coded("err_cmp_img_same", &[], "Choose two different image models."));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the state the screen polls

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct ImgSide {
    pub model: String,
    pub name: String,
    /// `pending`, `running`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    /// `text`, `unet` or `vae` while it runs
    pub stage: &'static str,
    pub step: u32,
    pub steps: u32,
    pub seed: u64,
    pub size: u32,
    pub guidance: f32,
    pub error: Option<String>,
    /// from the call of the engine to the picture (milliseconds); includes loading the weights
    pub total_ms: Option<u64>,
    /// the part of `total_ms` spent loading the model, and the rest; `None` when the engine measured nothing
    pub load_ms: Option<u64>,
    pub draw_ms: Option<u64>,
    pub png_bytes: Option<usize>,
}

#[derive(Serialize, Clone, Debug)]
pub struct ImgView {
    pub run: u64,
    /// `running`, `done`, `failed` (a model could not draw) or `cancelled`
    pub status: &'static str,
    pub current: usize,
    pub sides: Vec<ImgSide>,
    pub size: u32,
    pub seed: u64,
    /// `fast` or `full`
    pub decoder: &'static str,
    pub prompt_chars: usize,
    /// the chat model was unloaded to make room (A27-E7)
    pub chat_unloaded: bool,
}

/// Unloads the chat model when the memory for image model `id` is short; `true` = it did.
pub type FreeChat = Arc<dyn Fn(String) -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync>;

type Pics = Arc<Mutex<[Option<Arc<Vec<u8>>>; 2]>>;

static RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Calls of the engine that have not returned yet (a stopped picture whose engine is slow to stop): the next run never starts on top.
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

pub struct ImgRunner {
    params: ImgParams,
    view: Arc<Mutex<ImgView>>,
    pics: Pics,
    cancel: Arc<AtomicBool>,
    free_chat: Option<FreeChat>,
}

impl ImgRunner {
    pub fn new(params: ImgParams, cancel: Arc<AtomicBool>) -> ImgRunner {
        let sides = params
            .models
            .iter()
            .map(|m| ImgSide {
                model: m.id.clone(),
                name: m.name.clone(),
                status: "pending",
                stage: "text",
                step: 0,
                steps: m.steps,
                seed: params.seed,
                size: params.size,
                guidance: m.guidance,
                error: None,
                total_ms: None,
                load_ms: None,
                draw_ms: None,
                png_bytes: None,
            })
            .collect();
        let view = ImgView { run: RUN_SEQ.fetch_add(1, Ordering::SeqCst), status: "running", current: 0, sides, size: params.size, seed: params.seed, decoder: if params.fast_decode { "fast" } else { "full" }, prompt_chars: params.prompt.chars().count(), chat_unloaded: false };
        ImgRunner { params, view: Arc::new(Mutex::new(view)), pics: Arc::new(Mutex::new([None, None])), cancel, free_chat: None }
    }

    /// `unloaded` = the chat model was already released before the run started.
    pub fn with_free_chat(mut self, free: FreeChat, unloaded: bool) -> ImgRunner {
        self.free_chat = Some(free);
        self.edit(|v| v.chat_unloaded = unloaded);
        self
    }

    pub fn view_handle(&self) -> Arc<Mutex<ImgView>> {
        self.view.clone()
    }

    pub fn pics_handle(&self) -> Pics {
        self.pics.clone()
    }

    fn edit<R>(&self, f: impl FnOnce(&mut ImgView) -> R) -> R {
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

    /// Draws with model `i`. Returns false when the engine did not return in time after a stop (the run must not go on).
    async fn run_side(&self, be: &Arc<dyn ImageBackend>, i: usize) -> bool {
        let m = self.params.models[i].clone();
        // a chat request may have loaded the chat model again since the start
        if let Some(free) = self.free_chat.as_ref().filter(|_| !loadclock::plant(6)) {
            if free(m.id.clone()).await && !loadclock::plant(7) {
                self.edit(|v| v.chat_unloaded = true);
            }
        }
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
        let req = GenRequest { prompt: self.params.prompt.clone(), negative_prompt: None, width: self.params.size, height: self.params.size, steps: m.steps, seed, guidance: m.guidance, fast_decode: self.params.fast_decode };
        let pic_cancel = Arc::new(AtomicBool::new(false));
        let guard = InFlight::new(self.params.port);
        let (be2, pc, dir, view) = (be.clone(), pic_cancel.clone(), m.dir.clone(), self.view.clone());
        let id = m.id.clone();
        let t0 = Instant::now();
        let mut h = tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let _work = crate::health::begin("picture", &id); // the mark of the flight recorder
            let on = |p: Progress| {
                let mut v = view.lock().unwrap_or_else(|e| e.into_inner());
                v.sides[i].stage = p.stage;
                v.sides[i].step = p.step;
            };
            loadclock::reset();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| be2.generate(&dir, &req, &pc, &on)));
            (r, loadclock::take_ms())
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
                    pic_cancel.store(true, Ordering::SeqCst);
                    grace_end = now + self.params.grace;
                }
            } else if now >= grace_end {
                break None;
            }
        };
        let ms = t0.elapsed().as_millis() as u64;
        let stuck = joined.is_none();
        let load = joined.as_ref().and_then(|r| r.as_ref().ok()).and_then(|x| x.1).map(|l| l.min(ms));
        let joined = joined.map(|r| r.map(|x| x.0));
        let timeout_msg = || coded("err_cmp_img_timeout", &[], "The model took too long to draw the picture and was stopped.");
        match (why, joined) {
            (Some(Stop::Cancel), _) => self.edit(|v| v.sides[i].status = "cancelled"),
            (Some(Stop::Timeout), _) => self.fail(i, if stuck { coded("err_cmp_img_stuck", &[], "The image engine did not stop in time. Wait a moment before trying again.") } else { timeout_msg() }),
            (None, Some(Ok(Ok(Ok(res))))) => match png::encode(&res.rgb, res.width, res.height, if plant(14) { Some(self.params.prompt.as_str()) } else { None }) {
                Ok(bytes) => {
                    let n = bytes.len();
                    self.pics.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(Arc::new(bytes));
                    self.edit(|v| {
                        v.sides[i].status = "done";
                        v.sides[i].total_ms = Some(ms);
                        v.sides[i].load_ms = load;
                        v.sides[i].draw_ms = load.map(|l| if loadclock::plant(10) { ms } else { ms - l });
                        v.sides[i].png_bytes = Some(n);
                        v.sides[i].stage = "vae";
                        v.sides[i].step = v.sides[i].steps;
                    });
                }
                Err(e) => self.fail(i, coded("err_img_failed", &[e.as_str()], format!("Image generation failed: {e}"))),
            },
            (None, Some(Ok(Ok(Err(e))))) => self.fail(i, coded("err_img_failed", &[e.as_str()], format!("Image generation failed: {e}"))),
            (None, _) => {
                let e = "the engine stopped unexpectedly";
                self.fail(i, coded("err_img_failed", &[e], format!("Image generation failed: {e}")));
            }
        }
        // the run log (A36-RUNLOG): one line per picture, the model and the numbers, never the prompt
        if crate::runlog::enabled() {
            let (outcome, code) = match self.edit(|v| v.sides[i].status) {
                "done" => ("ok", ""),
                "cancelled" => ("cancelled", ""),
                _ => ("error", "err_img_failed"),
            };
            let mut r = crate::runlog::Run::new("image");
            r.model = m.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| m.id.clone());
            r.model_id = m.id.clone();
            r.engine = "own".to_string();
            r.processor = "cpu".to_string();
            r.total_ms = Some(ms);
            r.extra = vec![("steps", f64::from(m.steps)), ("width", f64::from(self.params.size)), ("height", f64::from(self.params.size))];
            r.outcome = outcome;
            r.error_code = code.to_string();
            crate::runlog::record(r);
        }
        !stuck || plant(13)
    }

    /// Draws with model A, then with model B. ONE picture at a time.
    pub async fn run(&self, be: Arc<dyn ImageBackend>) {
        if plant(1) {
            // planted: both models at once
            tokio::join!(self.run_side(&be, 0), self.run_side(&be, 1));
        } else {
            for i in 0..2 {
                if i == 1 && self.cancelled() {
                    break;
                }
                let alive = self.run_side(&be, i).await;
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
    view: Arc<Mutex<ImgView>>,
    cancel: Arc<AtomicBool>,
    running: AtomicBool,
    pics: Pics,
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

/// An image comparison of the server on `port` is going on, or a picture of one is still inside the engine after a stop.
pub fn any_running_on(port: u16) -> bool {
    active_run().is_some_and(|a| a.port == port && is_busy(&a)) || (!plant(5) && IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).contains(&port))
}

/// What Create image and the `/v1` images route ask before they start (false when planted: the comparison does not block them).
pub fn blocks_others(port: u16) -> bool {
    !plant(16) && any_running_on(port)
}

/// The comparison draws with this model now (Models must not delete it).
pub fn uses_model(id: &str) -> bool {
    !plant(18) && active_run().is_some_and(|a| is_busy(&a) && a.models.iter().any(|m| m == id))
}

fn view_json(a: &Active) -> Value {
    let v = a.view.lock().unwrap_or_else(|e| e.into_inner());
    json!({ "run": serde_json::to_value(&*v).unwrap_or(Value::Null) })
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_cmp_img_busy", &[], "A picture is being drawn now (a comparison or Create image). Wait for it to finish or stop it."))
}

pub fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(10) {
        return Err((StatusCode::FORBIDDEN, coded("err_cmp_img_owner", &[], "Comparing models can only be done on the computer that runs Buriti.")));
    }
    Ok(())
}

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/compare/images/models", get(models))
        .route("/compare/images/run", get(run_state).post(run_start))
        .route("/compare/images/run/cancel", post(run_cancel))
        .route("/compare/images/picture", get(picture))
}

fn backend_for(st: &Shared) -> Result<Arc<dyn ImageBackend>, ApiErr> {
    crate::imagegen::backend_for(st.port).ok_or((StatusCode::SERVICE_UNAVAILABLE, coded("err_img_not_ready", &[], "Image generation is not available in this build yet.")))
}

/// The acceptable-use notice of Create image was read on this device (the same flag, `/api/imagegen/notice`).
fn notice_read(st: &Shared, headers: &HeaderMap) -> bool {
    let h = crate::lan::history_store(st, headers);
    Gallery::of(&h).load().map(|m| m.notice_ack).unwrap_or(false)
}

fn installed(st: &Shared) -> Vec<&'static ImgEntry> {
    catalog::all().into_iter().filter(|e| catalog::is_installed(&st.paths.models, e)).collect()
}

/// The verdict is "tight" or "no_fit".
fn memory_short(e: &ImgEntry, port: u16) -> bool {
    matches!(igapi::fit_json(e, port)["verdict"].as_str(), Some("tight" | "no_fit"))
}

/// Could the model fit if nothing else used the memory? Unloading the chat model is pointless when it cannot.
fn fits_when_free(e: &ImgEntry, total_mb: u64) -> bool {
    let m = Machine { ram_total_mb: total_mb, ram_available_mb: None, gpu: None, reserved_mb: 0 };
    loadclock::plant(8) || total_mb == 0 || crate::fit::usable_ram_mb(&m) >= e.min_ram_mb as f64
}

async fn chat_loaded(st: &Shared) -> bool {
    st.engines.llama.status().await.state == "ready" || st.engines.native.status().await.state == "ready" || crate::resident::held_mb(st) > 0
}

/// Unloads the chat model (either engine) when memory is short for `e` and it can make a difference.
async fn free_chat_for(st: &Shared, e: &ImgEntry) -> bool {
    if !memory_short(e, st.port) || !fits_when_free(e, igapi::ram_total_mb(st.port)) {
        return false;
    }
    let llama = st.engines.llama.release().await;
    let native = st.engines.native.release().await;
    // the models held besides the settings one (ROADMAP item 17)
    let extra = crate::resident::held_mb(st) > 0;
    crate::resident::unload_all(st).await;
    if llama || native || extra {
        crate::devpanel::log("[compare-images] memory is short: the chat model was unloaded");
    }
    llama || native || extra
}

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let loaded = chat_loaded(&st).await && !loadclock::plant(11);
    let total = igapi::ram_total_mb(st.port);
    let list: Vec<Value> = installed(&st)
        .into_iter()
        .map(|e| {
            json!({ "id": e.id, "name": e.name, "family": e.family, "default_size": e.default_size, "sizes": e.sizes, "steps": e.default_steps, "max_steps": e.max_steps,
                "guidance": e.guidance, "experimental": catalog::is_experimental(e), "fast_decoder": e.has_fast_decoder(), "ram_mb": e.min_ram_mb, "fit": igapi::fit_json(e, st.port),
                "can_free": loaded && fits_when_free(e, total) })
        })
        .collect();
    let ready = backend_for(&st).is_ok();
    Ok(Json(json!({
        "models": list, "ready": ready, "running": any_running_on(st.port) || igapi::is_busy(st.port), "notice_ack": notice_read(&st, &headers),
        "limits": { "prompt_max": igapi::PROMPT_MAX_CHARS, "steps_max": igapi::STEPS_MAX, "seed_max": igapi::SEED_MAX },
    })))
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
    size: Option<u32>,
    #[serde(default)]
    steps_a: Option<u32>,
    #[serde(default)]
    steps_b: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    decoder: Option<String>,
}

fn bad_api(b: igapi::Bad) -> ApiErr {
    (b.status, crate::errcode::coded_owned(b.code, b.args, b.en))
}

fn ram_refusal(e: &ImgEntry, st: &Shared) -> Result<(), String> {
    let f = igapi::fit_json(e, st.port);
    if f["verdict"] == "no_fit" {
        let (n, a) = (crate::fit::fmt_mb(e.min_ram_mb as f64), crate::fit::fmt_mb(f["available_mb"].as_u64().unwrap_or(0) as f64));
        return Err(coded("err_cmp_img_ram", &[e.name, n.as_str(), a.as_str()], format!("Not enough free memory for {}: it needs about {n} and {a} can be used now. Close other programs and try again.", e.name)));
    }
    Ok(())
}

async fn run_start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if any_running_on(st.port) || crate::lora_job::is_busy(st.port) || super::api::any_running() || crate::recipes::api::any_running() || super::video::any_running_on(st.port) || (!plant(17) && igapi::is_busy(st.port)) {
        return Err(busy());
    }
    check_pick(&b.model_a, &b.model_b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    // the prompt, the blocklist, the size and the seed: the checks of Create image
    let mut o = serde_json::Map::new();
    o.insert("prompt".into(), Value::String(b.prompt.clone()));
    if let Some(s) = b.size {
        o.insert("size".into(), Value::String(format!("{s}x{s}")));
    }
    if let Some(s) = b.seed {
        o.insert("seed".into(), json!(s));
    }
    if let Some(d) = &b.decoder {
        o.insert("decoder".into(), Value::String(d.clone()));
    }
    let parsed = match igapi::parse(&Value::Object(o)) {
        Ok(p) => p,
        Err(e) if plant(6) && e.code == "err_img_blocked" => igapi::Parsed { model_field: String::new(), prompt: b.prompt.trim().to_string(), negative: None, size: b.size, steps: None, seed: b.seed, guidance: None, keep_prompt: false, fast_decode: true },
        Err(e) => return Err(bad_api(e)),
    };
    let pick = |id: &str| -> Result<&'static ImgEntry, ApiErr> {
        let id = id.trim();
        let e = catalog::find(id).filter(|e| catalog::is_installed(&st.paths.models, e));
        e.ok_or_else(|| (StatusCode::BAD_REQUEST, coded("err_cmp_img_model", &[id], format!("The image model {id} is not installed."))))
    };
    let (ea, eb) = (pick(&b.model_a)?, pick(&b.model_b)?);
    let (size, steps) = plan(ea, eb, parsed.size, b.steps_a, b.steps_b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if !plant(7) && !notice_read(&st, &headers) {
        return Err((StatusCode::BAD_REQUEST, coded("err_cmp_img_notice", &[], "Read the notice about what Buriti does not draw before the first picture.")));
    }
    let backend = backend_for(&st)?;
    let total = igapi::ram_total_mb(st.port);
    // a model that could not fit even on a free machine is refused below as before: nothing is unloaded for this comparison
    let never = [ea, eb].into_iter().any(|e| memory_short(e, st.port) && !fits_when_free(e, total));
    let mut unloaded = false;
    if !never {
        for e in [ea, eb] {
            unloaded |= free_chat_for(&st, e).await;
        }
    }
    // after an unload each picture is judged on its own by the runner, so the screen still learns what happened
    if !plant(9) && !unloaded {
        for e in [ea, eb] {
            ram_refusal(e, &st).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
        }
    }
    let seed = parsed.seed.unwrap_or_else(igapi::random_seed);
    let model = |e: &ImgEntry, steps: u32| ImgModel { id: e.id.to_string(), name: e.name.to_string(), dir: catalog::folder_of(&st.paths.models, e.id), steps, guidance: e.guidance };
    let st2 = st.clone();
    let ram_ok: Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync> = Arc::new(move |id: &str| match catalog::find(id) {
        Some(e) => ram_refusal(e, &st2),
        None => Ok(()),
    });
    let params = ImgParams { models: [model(ea, steps[0]), model(eb, steps[1])], prompt: parsed.prompt.clone(), size, seed, fast_decode: parsed.fast_decode, timeout: PICTURE_TIMEOUT, grace: STOP_GRACE, port: st.port, ram_ok };
    let models = [ea.id.to_string(), eb.id.to_string()];
    start_run(&st, params, backend, models, unloaded)
}

/// Registers the run and spawns it.
fn start_run(st: &Shared, params: ImgParams, backend: Arc<dyn ImageBackend>, models: [String; 2], unloaded: bool) -> Result<Json<Value>, ApiErr> {
    crate::devpanel::log(format!("[compare-images] {} + {} {}x{}, seeds equal, started", models[0], models[1], params.size, params.size));
    let cancel = Arc::new(AtomicBool::new(false));
    let port = params.port;
    let st2 = st.clone();
    let free: FreeChat = Arc::new(move |id: String| -> Pin<Box<dyn Future<Output = bool> + Send>> {
        let st = st2.clone();
        Box::pin(async move {
            match catalog::find(&id) {
                Some(e) => free_chat_for(&st, e).await,
                None => false,
            }
        })
    });
    let runner = ImgRunner::new(params, cancel.clone()).with_free_chat(free, unloaded);
    let a = Arc::new(Active { view: runner.view_handle(), cancel, running: AtomicBool::new(true), pics: runner.pics_handle(), models, port });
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
        runner.run(backend).await;
        if plant(19) {
            // planted: the pictures are written to the history folder
            let _ = std::fs::create_dir_all(&history_dir);
            for (i, p) in a.pics.lock().unwrap_or_else(|e| e.into_inner()).iter().enumerate() {
                if let Some(p) = p {
                    let _ = std::fs::write(history_dir.join(format!("compare-{i}.png")), p.as_slice());
                }
            }
        }
        crate::devpanel::log("[compare-images] ended");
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
    side: usize,
}

async fn picture(headers: HeaderMap, Query(q): Query<SideQuery>) -> Result<Response, ApiErr> {
    owner_only(&headers)?;
    let none = || (StatusCode::NOT_FOUND, coded("err_cmp_img_nopic", &[], "There is no picture yet."));
    let a = active_run().ok_or_else(none)?;
    if q.side > 1 {
        return Err(none());
    }
    let side = if plant(20) { 1 - q.side } else { q.side };
    let bytes = a.pics.lock().unwrap_or_else(|e| e.into_inner())[side].clone().ok_or_else(none)?;
    Ok(([(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "no-store")], (*bytes).clone()).into_response())
}
