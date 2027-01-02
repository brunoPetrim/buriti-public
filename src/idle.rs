//! Idle unload of the chat model (D85): a thin layer around an [`Engine`] that stops it after some time without requests and
//! starts it again, with the same settings, on the next request. It works the same for both engines.
//!
//! While unloaded the status is `"sleeping"`. Every request path calls [`Engine::wake`] before looking at the status; the
//! capabilities of the unloaded model (vision, tools) are cached so the UI and the request checks keep seeing them.

use std::{
    pin::Pin,
    sync::{Arc, Mutex, Weak},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures_util::Stream;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
};

/// Minutes used by the automatic mode on a machine where keeping the model resident hurts.
pub const AUTO_MINUTES: u64 = 15;
/// Machines with this much RAM (MiB) or less count as low memory (8 GB sticks report a bit under 8192).
pub const LOW_RAM_MB: u64 = 8_600;

/// Minutes without requests after which the model is unloaded; 0 = keep it loaded. `setting` is `auto`, `never` or a
/// number of minutes. In `auto`: unload on a low-memory machine or when the model file takes more than a quarter of the
/// RAM; otherwise keep it. The thresholds are a heuristic, not a measurement.
pub fn idle_minutes(setting: &str, ram_total_mb: u64, model_bytes: u64) -> u64 {
    match setting {
        "never" => 0,
        "auto" => {
            let model_mb = model_bytes / (1024 * 1024);
            let tight = ram_total_mb > 0 && (ram_total_mb <= LOW_RAM_MB || model_mb > ram_total_mb / 4);
            if tight {
                AUTO_MINUTES
            } else {
                0
            }
        }
        n => n.parse().unwrap_or(0),
    }
}

/// The keep-loaded setting that applies to the model of `s` (D146): its own entry in `idle_models`, else `idle_unload`.
pub fn setting_for(s: &Settings) -> &str {
    s.idle_models.get(&crate::openai::model_id(s)).map(String::as_str).unwrap_or(&s.idle_unload)
}

/// The idle limit a setting means: `None` = keep the model loaded, `Some(0)` = unload right after each answer (`now`).
pub fn idle_limit(setting: &str, ram_total_mb: u64, model_bytes: u64) -> Option<Duration> {
    if setting == "now" {
        return Some(Duration::ZERO);
    }
    match idle_minutes(setting, ram_total_mb, model_bytes) {
        0 => None,
        m => Some(Duration::from_secs(m * 60)),
    }
}

/// The limit for the machine and model of these settings.
fn machine_limit(s: &Settings, paths: &Paths) -> Option<Duration> {
    let model_bytes = s.model_file(paths).ok().map(|p| crate::fit::weights_bytes_of(&p)).unwrap_or(0); // every shard of a split model
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    idle_limit(setting_for(s), sys.total_memory() / 1_048_576, model_bytes)
}

/// How long the model stays loaded after a request, as the `keep_alive` field of the API calls says (Ollama's meaning).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepAlive {
    /// -1 or any negative value: never unload (until another request says otherwise)
    Forever,
    /// a time after the last answer; zero = unload right after the answer
    For(Duration),
}

const KEEP_ALIVE_HELP: &str = "`keep_alive` must be a number of seconds (-1 = keep loaded, 0 = unload after the answer) or a duration string such as \"5m\" or \"1h30m\".";
/// Anything above this many seconds counts as "forever" (also keeps `Duration` arithmetic far from overflow).
const KEEP_ALIVE_MAX_SECS: f64 = 100.0 * 365.0 * 86_400.0;

fn keep_from_secs(secs: f64) -> KeepAlive {
    if secs < 0.0 || secs >= KEEP_ALIVE_MAX_SECS {
        KeepAlive::Forever
    } else {
        KeepAlive::For(Duration::from_secs_f64(secs))
    }
}

/// A Go-style duration (`300ms`, `5m`, `1h30m`, `-1h`, `1.5h`), or a bare number of seconds. Returns seconds (may be negative).
fn parse_duration_secs(s: &str) -> Option<f64> {
    let s = s.trim();
    let (neg, mut rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    if rest.is_empty() {
        return None;
    }
    let mut total = 0.0f64;
    let mut parts = 0;
    while !rest.is_empty() {
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
        let (num, tail) = rest.split_at(end);
        if num.is_empty() || num.matches('.').count() > 1 || num == "." {
            return None;
        }
        let n: f64 = num.parse().ok()?;
        let unit_end = tail.find(|c: char| c.is_ascii_digit() || c == '.').unwrap_or(tail.len());
        let (unit, next) = tail.split_at(unit_end);
        let mult = match unit {
            "ns" => 1e-9,
            "us" | "\u{b5}s" | "\u{3bc}s" => 1e-6,
            "ms" => 1e-3,
            "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            "" if parts == 0 && next.is_empty() => 1.0, // a bare number: seconds
            _ => return None,
        };
        total += n * mult;
        parts += 1;
        rest = next;
    }
    Some(if neg { -total } else { total })
}

/// Reads the `keep_alive` field of a request body: `Ok(None)` when absent or null (the setting applies).
pub fn parse_keep_alive(body: &serde_json::Value) -> Result<Option<KeepAlive>, String> {
    use serde_json::Value;
    match body.get("keep_alive") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_f64().filter(|x| x.is_finite()).map(|x| Some(keep_from_secs(x))).ok_or_else(|| KEEP_ALIVE_HELP.to_string()),
        Some(Value::String(s)) => parse_duration_secs(s).filter(|x| x.is_finite()).map(|x| Some(keep_from_secs(x))).ok_or_else(|| KEEP_ALIVE_HELP.to_string()),
        Some(_) => Err(KEEP_ALIVE_HELP.to_string()),
    }
}

/// The HTTP header that carries `keep_alive` for clients that cannot put a field in the body (Anthropic and OpenAI-Responses clients).
pub const KEEP_ALIVE_HEADER: &str = "x-buriti-keep-alive";
/// The same name as shown in messages (header names are case-insensitive).
const KEEP_ALIVE_HEADER_SHOWN: &str = "X-Buriti-Keep-Alive";

/// Reads the `X-Buriti-Keep-Alive` header with the same parser and values as the body field (seconds, "5m", 0, -1). `Ok(None)` when
/// the header is absent or empty; a bad value is an error that names the HEADER. The value is only read here: it is never logged and
/// never passed to the engine child as an argument.
pub fn keep_alive_from_headers(headers: &axum::http::HeaderMap) -> Result<Option<KeepAlive>, String> {
    let Some(v) = headers.get(KEEP_ALIVE_HEADER) else { return Ok(None) };
    let help = || KEEP_ALIVE_HELP.replace("`keep_alive`", &format!("`{KEEP_ALIVE_HEADER_SHOWN}`"));
    let text = v.to_str().map_err(|_| help())?.trim();
    if text.is_empty() {
        return Ok(None);
    }
    parse_keep_alive(&serde_json::json!({ "keep_alive": text })).map_err(|_| help())
}

/// Applies the header to a JSON body: the BODY wins (a non-null `keep_alive` stays as it is), else the header's value becomes the
/// body's field, which every route already reads. A bad header is refused even when the body has its own value.
pub fn apply_header_keep_alive(headers: &axum::http::HeaderMap, body: &mut serde_json::Value) -> Result<(), String> {
    let from_header = keep_alive_from_headers(headers)?;
    if from_header.is_none() || !body.is_object() {
        return Ok(());
    }
    let has_body_value = body.get("keep_alive").is_some_and(|k| !k.is_null());
    if has_body_value && !plant_s2(2) {
        return Ok(());
    }
    let text = headers.get(KEEP_ALIVE_HEADER).and_then(|v| v.to_str().ok()).unwrap_or("").trim().to_string();
    body["keep_alive"] = serde_json::Value::String(text);
    Ok(())
}

/// Test-only: `BURITI_PLANT_S2=<n>` plants defect `n` of the header work: 1 = `/v1/messages` ignores the header, 2 = the header wins
/// over the body. Never true outside tests.
pub fn plant_s2(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_S2").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Test-only: `BURITI_PLANT_N2=<n>` plants defect `n` in the real code, to prove the tests reprove it. Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_N2").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// How long a separate resident model (the dedicated embeddings model, the reranker) stays loaded after an answer: the request's
/// `keep_alive` when it gave one, else `default`. `None` = never unload, `Some(0)` = unload right after the answer.
pub fn resident_limit(default: Duration, keep: Option<KeepAlive>) -> Option<Duration> {
    match keep {
        None => Some(default),
        Some(KeepAlive::Forever) => None,
        Some(KeepAlive::For(d)) => Some(d),
    }
}

/// What the watcher of a [`ResidentSlot`] does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReapStep {
    /// the model was idle for its limit: it has been dropped
    Dropped,
    /// look again after this long (never more than [`REAP_TICK`], so a shorter `keep_alive` of a later request is noticed)
    Wait(Duration),
}

/// Longest sleep of the watcher of a [`ResidentSlot`].
pub const REAP_TICK: Duration = Duration::from_secs(30);

struct Slotted<T> {
    path: std::path::PathBuf,
    value: Arc<T>,
    last_used: Instant,
    limit: Option<Duration>,
}

/// The one resident model of a kind (dedicated embeddings model, reranker) with its own idle rule. `keep_alive` of a request sets the
/// limit that applies after that request (Ollama's meaning, same parser as the chat model); a request that gives none goes back to
/// the default. Time is passed in, so tests need no sleeping.
pub struct ResidentSlot<T> {
    m: Mutex<Option<Slotted<T>>>,
}

impl<T> ResidentSlot<T> {
    pub const fn new() -> Self {
        Self { m: Mutex::new(None) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Slotted<T>>> {
        self.m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The resident model when it is this file; counts as a use now with the limit of this request.
    pub fn hit(&self, path: &std::path::Path, limit: Option<Duration>, now: Instant) -> Option<Arc<T>> {
        let mut g = self.lock();
        let x = g.as_mut().filter(|x| x.path == path)?;
        (x.last_used, x.limit) = (now, limit);
        Some(x.value.clone())
    }

    /// Makes this the resident model (replaces another one).
    pub fn put(&self, path: std::path::PathBuf, value: Arc<T>, limit: Option<Duration>, now: Instant) {
        *self.lock() = Some(Slotted { path, value, last_used: now, limit });
    }

    /// End of a request: the idle time counts from now. A limit of zero drops the model at once (returns true).
    pub fn finish(&self, path: &std::path::Path, limit: Option<Duration>, now: Instant) -> bool {
        let mut g = self.lock();
        let Some(x) = g.as_mut().filter(|x| x.path == path) else { return false };
        (x.last_used, x.limit) = (now, limit);
        if limit.is_some_and(|l| l.is_zero()) && !plant(2) {
            *g = None;
            return true;
        }
        false
    }

    /// One step of the watcher of `path`; `None` = it is no longer the resident model (replaced or already dropped): stop watching.
    pub fn step(&self, path: &std::path::Path, now: Instant) -> Option<ReapStep> {
        let mut g = self.lock();
        let (last_used, limit) = g.as_ref().filter(|x| x.path == path).map(|x| (x.last_used, x.limit))?;
        let idle = now.saturating_duration_since(last_used);
        Some(match limit {
            Some(l) if idle >= l => {
                *g = None;
                ReapStep::Dropped
            }
            Some(l) => ReapStep::Wait((l - idle).clamp(Duration::from_millis(50), REAP_TICK)),
            None => ReapStep::Wait(REAP_TICK),
        })
    }

    pub fn is_resident(&self, path: &std::path::Path) -> bool {
        self.lock().as_ref().is_some_and(|x| x.path == path)
    }

    /// Drops the resident model now.
    pub fn clear(&self) {
        *self.lock() = None;
    }
}

/// Watches the resident model of `path` until it is dropped (idle) or replaced; `dropped` is called once when the idle limit drops it.
pub async fn reap_loop<T: Send + Sync + 'static>(slot: &'static ResidentSlot<T>, path: std::path::PathBuf, dropped: fn()) {
    loop {
        match slot.step(&path, Instant::now()) {
            None => return,
            Some(ReapStep::Dropped) => {
                dropped();
                return;
            }
            Some(ReapStep::Wait(d)) => tokio::time::sleep(d).await,
        }
    }
}

/// What the loaded model's idle layer knows (for `/api/loaded`, `/api/ps` and the Settings screen).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeepInfo {
    /// unloaded for being idle: loads again on the next request
    pub sleeping: bool,
    /// a response is being produced
    pub busy: bool,
    /// never unloads (setting `never`, `auto` on a roomy machine, or `keep_alive: -1`)
    pub forever: bool,
    /// the limit in force
    pub limit: Option<Duration>,
    /// time left before the unload (None while busy, sleeping or forever)
    pub left: Option<Duration>,
    /// the limit comes from a request's `keep_alive`, not from the setting
    pub from_request: bool,
}

/// Time source of the idle timer; tests move it forward instead of sleeping.
#[derive(Default)]
struct Clock {
    skew_ms: std::sync::atomic::AtomicU64,
}

impl Clock {
    fn now(&self) -> Instant {
        Instant::now() + Duration::from_millis(self.skew_ms.load(std::sync::atomic::Ordering::Relaxed))
    }
    #[cfg(test)]
    fn advance(&self, d: Duration) {
        self.skew_ms.fetch_add(d.as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Clone)]
struct Cached {
    vision: Option<crate::image::VisionCaps>,
    audio: Option<crate::audio::AudioCaps>,
    tools: crate::tools::ToolSupport,
    /// the thinking switch, the thinking limit and the typed translation of the loaded model
    thinks: (bool, bool, bool),
    /// a77: the thinking of a request that does not name the switch (false for the Gemma 4 family)
    think_default: bool,
}

impl Cached {
    /// What the page and the API ask about the model, kept while it is unloaded.
    fn of(e: &dyn Engine) -> Cached {
        Cached { vision: e.vision(), audio: e.audio(), tools: e.tool_support(), thinks: if plant_a67() == 2 { Default::default() } else { thinks(e) }, think_default: e.thinking_default() }
    }
}

fn thinks(e: &dyn Engine) -> (bool, bool, bool) {
    (e.thinking_switch(), e.thinking_limit(), e.typed_translation())
}

/// Test-only: `BURITI_PLANT_A67_IDLE`: 1 = the thinking options of the model are not passed on, 2 = they are lost while it is unloaded.
fn plant_a67() -> u32 {
    if cfg!(test) { std::env::var("BURITI_PLANT_A67_IDLE").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 }
}

struct St {
    settings: Option<Settings>,
    /// the limit of the settings (None = keep loaded)
    limit: Option<Duration>,
    /// `keep_alive` of the request being served or served last (wins over `limit`); cleared by start and stop
    request_keep: Option<KeepAlive>,
    /// `keep_alive` announced by the API layer, taken by the next request that starts
    pending_keep: Option<KeepAlive>,
    /// at least one request was served since the model was loaded (a limit of zero never unloads a model nobody has used)
    served: bool,
    last: Instant,
    /// requests being served (from before the wake until the response stream is dropped)
    busy: usize,
    sleeping: Option<Cached>,
    /// bumped by start and stop, so an unload or a wake in progress notices that the user changed the engine
    generation: u64,
}

impl St {
    /// The limit in force: the request's `keep_alive` when it gave one, else the setting's.
    fn effective(&self) -> Option<Duration> {
        match self.request_keep {
            Some(KeepAlive::Forever) => None,
            Some(KeepAlive::For(d)) => Some(d),
            None => self.limit,
        }
    }
}

struct Core {
    clock: Clock,
    inner: Arc<dyn Engine>,
    st: Mutex<St>,
    /// held while unloading or loading again, so a request never runs against a half-unloaded engine
    transition: tokio::sync::Mutex<()>,
}

impl Core {
    fn st(&self) -> std::sync::MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One watcher step: unload if nothing is running and the limit has passed.
    async fn sleep_if_idle(&self) {
        let Ok(_t) = self.transition.try_lock() else { return };
        let (limit, generation) = {
            let s = self.st();
            let Some(limit) = s.effective() else { return };
            if s.busy > 0 || s.sleeping.is_some() || s.settings.is_none() || self.clock.now().saturating_duration_since(s.last) < limit || (limit.is_zero() && !s.served) {
                return;
            }
            (limit, s.generation)
        };
        if self.inner.status().await.state != "ready" {
            self.st().last = self.clock.now(); // the clock starts when the model is ready, not when it starts loading
            return;
        }
        let cached = Cached::of(&*self.inner);
        {
            let mut s = self.st();
            if s.busy > 0 || s.generation != generation || self.clock.now().saturating_duration_since(s.last) < limit {
                return;
            }
            s.sleeping = Some(cached);
            s.served = false;
        }
        self.inner.stop().await;
        let line = format!("[idle] model unloaded after {} s without requests; it loads again on the next one", limit.as_secs());
        eprintln!("{line}");
        crate::devpanel::log(line);
    }

    async fn wake_now(&self) -> Result<(), String> {
        let _t = self.transition.lock().await;
        let (settings, generation) = {
            let mut s = self.st();
            s.last = self.clock.now();
            if s.sleeping.take().is_none() {
                return Ok(());
            }
            let Some(settings) = s.settings.clone() else { return Ok(()) };
            (settings, s.generation)
        };
        crate::devpanel::log(format!("[engine] {} loading {} again after the idle unload", self.inner.name(), crate::openai::model_id(&settings)));
        let _work = crate::health::loading(&*self.inner, &settings).await; // the mark of the flight recorder, until the model is ready
        self.inner.start(&settings).await?;
        while self.st().generation == generation && self.inner.status().await.state == "starting" {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        self.st().last = self.clock.now();
        Ok(())
    }
}

pub struct IdleEngine {
    core: Arc<Core>,
    paths: Paths,
    tick: Duration,
    /// replaces the limit computed from the settings (tests)
    limit_override: Option<Duration>,
    watching: std::sync::Once,
}

impl IdleEngine {
    pub fn new(inner: Arc<dyn Engine>, paths: Paths) -> Self {
        Self::with(inner, paths, Duration::from_secs(5), None)
    }

    fn with(inner: Arc<dyn Engine>, paths: Paths, tick: Duration, limit_override: Option<Duration>) -> Self {
        let st = St { settings: None, limit: None, request_keep: None, pending_keep: None, served: false, last: Instant::now(), busy: 0, sleeping: None, generation: 0 };
        let core = Arc::new(Core { clock: Clock::default(), inner, st: Mutex::new(st), transition: tokio::sync::Mutex::new(()) });
        Self { core, paths, tick, limit_override, watching: std::sync::Once::new() }
    }

    fn watch(&self) {
        self.watching.call_once(|| {
            let (core, tick): (Weak<Core>, Duration) = (Arc::downgrade(&self.core), self.tick);
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(tick).await;
                    let Some(core) = core.upgrade() else { break };
                    core.sleep_if_idle().await;
                }
            });
        });
    }

    fn model_name(&self) -> String {
        self.core.st().settings.as_ref().map(crate::openai::model_id).unwrap_or_default()
    }

    /// What the run log knows about an answer that starts now: source and route (of the request), model NAME, engine, processor and
    /// context size. Called only while the log is on; the numbers of the answer are added when the stream ends (`Held`).
    async fn run_template(&self) -> crate::runlog::Run {
        let settings = self.core.st().settings.clone();
        let status = self.core.inner.status().await;
        let engine = crate::runlog::engine_word(self.core.inner.name());
        let msg = status.message.as_deref();
        let processor = if let Some(name) = crate::fim::gpu_name_from_status(msg) {
            name
        } else if msg.is_some_and(crate::errcode::is_gpu_on) || (engine == "llama.cpp" && settings.as_ref().is_some_and(|s| s.gpu_layers > 0)) {
            "gpu".to_string()
        } else {
            "cpu".to_string()
        };
        let mut run = crate::runlog::Run::new("text");
        run.model = self.model_name();
        run.engine = engine.to_string();
        run.processor = processor;
        run.ctx = settings.as_ref().map(|s| u64::from(s.ctx_size));
        run
    }

    /// The mark of the flight recorder for one request, on the disk before the engine starts (or the wait for it is over).
    async fn mark(&self, stage: &'static str) -> crate::health::Work {
        let settings = self.core.st().settings.clone();
        crate::health::asking(&*self.core.inner, settings.as_ref(), stage).await
    }

    fn busy(&self) -> Busy {
        let mut s = self.core.st();
        s.busy += 1;
        REQUESTS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        s.last = self.core.clock.now();
        s.request_keep = s.pending_keep.take(); // a request that gives no `keep_alive` goes back to the setting
        Busy(self.core.clone())
    }
}

/// Requests in progress on any engine (chat, completion, transcription): the background re-indexing of documents (D148)
/// waits while this is not zero, so a scan never competes with an answer.
static REQUESTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn requests_in_progress() -> usize {
    REQUESTS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Counts one request in progress.
struct Busy(Arc<Core>);

impl Drop for Busy {
    fn drop(&mut self) {
        let _ = REQUESTS.fetch_update(std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst, |n| Some(n.saturating_sub(1)));
        let zero = {
            let mut s = self.0.st();
            s.busy = s.busy.saturating_sub(1);
            s.last = self.0.clock.now();
            s.served = true;
            s.busy == 0 && s.effective().is_some_and(|l| l.is_zero())
        };
        // "unload right after the answer": do not wait for the next tick of the watcher
        if zero {
            if let Ok(h) = tokio::runtime::Handle::try_current() {
                let core = self.0.clone();
                h.spawn(async move { core.sleep_if_idle().await });
            }
        }
    }
}

/// What the developer panel shows about one answer: measured on the chunks the engine produced, like the chat screen does
/// (tokens - 1 over the time between the first and the last chunk).
struct AnswerStats {
    model: String,
    first: Option<Instant>,
    last: Instant,
    chunks: u64,
    tokens: u64,
    prompt: u64,
    started: Instant,
    /// when the request arrived here (before a model that left memory was loaded again)
    asked: Instant,
    /// the first chunk that carried words (answer or thinking), not the first chunk of any kind
    word: Option<Instant>,
    /// tokens of the prompt that the engine took from the previous request instead of reading again (the final usage chunk of the own engine)
    cached: Option<u64>,
}

impl AnswerStats {
    fn new(model: String, asked: Instant, started: Instant) -> Self {
        Self { model, first: None, last: started, chunks: 0, tokens: 0, prompt: 0, started, asked, word: None, cached: None }
    }

    fn seen(&mut self, b: &[u8], now: Instant) {
        self.last = now;
        self.first.get_or_insert(now);
        self.chunks += 1;
        if let Some(n) = completion_tokens(b) {
            self.tokens = n;
        }
        if let Some(n) = usage_tokens(b, "prompt_tokens") {
            self.prompt = n;
        }
        if let Some(n) = usage_tokens(b, "cached_tokens") {
            self.cached = Some(n);
        }
        if self.word.is_none() && has_words(b) {
            self.word = Some(now);
        }
    }

    /// Time to the first word as the caller waited for it, in ms.
    fn first_word_ms(&self) -> Option<u64> {
        let from = if first_plant(3) { self.started } else { self.asked };
        self.word.map(|w| w.saturating_duration_since(from).as_millis() as u64)
    }
}

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A30_FIRST=<n>`.
fn first_plant(n: u8) -> bool {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A30_FIRST").ok().and_then(|v| v.parse::<u8>().ok()) == Some(n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

/// Does this chunk of the stream carry words of the answer or of the thinking? Not an empty delta, a usage block or an error
/// message of ours.
fn has_words(bytes: &[u8]) -> bool {
    if first_plant(1) {
        return true;
    }
    let Ok(text) = std::str::from_utf8(bytes) else { return false };
    if text.contains("\"buriti_error\"") {
        return false;
    }
    ["\"content\":\"", "\"reasoning_content\":\"", "\"text\":\""]
        .iter()
        .enumerate()
        .filter(|(i, _)| !(*i == 1 && first_plant(2)))
        .any(|(_, key)| text.match_indices(key).any(|(at, _)| !text[at + key.len()..].starts_with('"')))
}

/// The `completion_tokens` an engine reports in its final usage chunk, if this chunk has it.
fn completion_tokens(bytes: &[u8]) -> Option<u64> {
    usage_tokens(bytes, "completion_tokens")
}

/// A number of the usage block (`prompt_tokens` or `completion_tokens`) of a chunk, if it has it.
fn usage_tokens(bytes: &[u8], key: &str) -> Option<u64> {
    let text = std::str::from_utf8(bytes).ok()?;
    let pat = format!("\"{key}\":");
    let at = text.rfind(&pat)? + pat.len();
    let digits: String = text[at..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// `wait_ms` (request arrived until the answer began), `prefill_ms` (answer began until the first word) and `cached_tokens` of the run log.
fn wait_numbers(st: &AnswerStats) -> Vec<(&'static str, f64)> {
    let mut v = vec![("wait_ms", st.started.saturating_duration_since(st.asked).as_millis() as f64)];
    if let Some(w) = st.word {
        v.push(("prefill_ms", w.saturating_duration_since(st.started).as_millis() as f64));
    }
    if let Some(c) = st.cached {
        v.push(("cached_tokens", c as f64));
    }
    v
}

/// Tokens and tokens per second of an answer, or None when it was too short to measure.
fn answer_speed(first: Option<Instant>, last: Instant, chunks: u64, tokens: u64) -> Option<(u64, f64)> {
    let n = if tokens > 0 { tokens } else { chunks };
    let secs = last.saturating_duration_since(first?).as_secs_f64();
    (n >= 2 && secs > 0.0).then(|| (n, (n - 1) as f64 / secs))
}

/// The response stream keeps the engine busy until it is dropped.
struct Held {
    inner: ByteStream,
    _busy: Busy,
    stats: Option<AnswerStats>,
    /// the run log's record of this answer (only while the log is on; numbers and fixed words, never the text)
    run: Option<crate::runlog::Run>,
    /// the stream reached its end / carried an error of the engine (for the run log's result)
    ended: bool,
    errored: bool,
    /// counted as waiting until the first word (`metrics.rs`)
    wait: Option<crate::metrics::Waiting>,
    /// the mark of the flight recorder (`health/`): "prompt" until the first word, then "answer"; its end is the end of the stream
    work: crate::health::Work,
    spoke: bool,
}

impl Held {
    fn new(inner: ByteStream, busy: Busy, model: String, asked: Instant, run: Option<crate::runlog::Run>, wait: crate::metrics::Waiting, work: crate::health::Work) -> Self {
        Self { inner, _busy: busy, stats: Some(AnswerStats::new(model, asked, Instant::now())), run, ended: false, errored: false, wait: Some(wait), work, spoke: false }
    }
}

/// Does this chunk of the stream say that the engine failed? (Our own `buriti_error`, or the `error` object of llama-server.)
fn has_error_marker(bytes: &[u8]) -> bool {
    let has = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
    has(b"\"buriti_error\"") || has(b"data: {\"error\"")
}

/// The end mark of the stream. The doors that build one JSON answer stop reading there and never see the end of the stream itself. A line start is
/// needed: the same words inside an answer are JSON text, where a line break is always escaped.
fn has_end_marker(bytes: &[u8]) -> bool {
    let mark = b"data: [DONE]";
    bytes.starts_with(mark) || bytes.windows(mark.len() + 1).any(|w| w[0] == b'\n' && &w[1..] == mark)
}

impl Stream for Held {
    type Item = <ByteStream as Stream>::Item;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let r = self.inner.as_mut().poll_next(cx);
        if let (Poll::Ready(Some(Ok(b))), Some(st)) = (&r, self.stats.as_mut()) {
            st.seen(b, Instant::now());
            if st.word.is_some() && !crate::metrics::plant(5) {
                self.wait = None;
            }
        }
        if !self.spoke && self.stats.as_ref().is_some_and(|s| s.word.is_some()) {
            self.spoke = true;
            self.work.stage("answer"); // a message to another thread: the stream never waits for the disk
        }
        if self.stats.is_some() {
            match &r {
                Poll::Ready(None) => self.ended = true,
                Poll::Ready(Some(Err(_))) => self.errored = true,
                Poll::Ready(Some(Ok(b))) if has_error_marker(b) => self.errored = true,
                Poll::Ready(Some(Ok(b))) if has_end_marker(b) && !crate::metrics::plant(26) => self.ended = true,
                _ => {}
            }
        }
        r
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let Some(st) = self.stats.take() else { return };
        let speed = answer_speed(st.first, st.last, st.chunks, st.tokens);
        let outcome = if self.errored {
            "error"
        } else if self.ended {
            "ok"
        } else {
            "cancelled"
        };
        crate::metrics::answer(&crate::metrics::Answer {
            outcome,
            prompt: st.prompt,
            cached: st.cached.unwrap_or(0),
            output: speed.map_or(st.tokens, |s| s.0),
            tps: speed.map(|s| s.1),
            first_ms: st.first_word_ms(),
            total_ms: st.last.saturating_duration_since(st.asked).as_millis() as u64,
        });
        if let Some((n, tps)) = speed {
            crate::devpanel::answer(&st.model, st.prompt, n, tps, st.last.saturating_duration_since(st.started).as_millis() as u64, st.first_word_ms());
        }
        if let Some(mut run) = self.run.take() {
            run.prompt_tokens = (st.prompt > 0).then_some(st.prompt);
            run.output_tokens = speed.map(|s| s.0).or((st.tokens > 0).then_some(st.tokens));
            run.tps = speed.map(|s| s.1);
            run.first_ms = st.first_word_ms();
            // where the wait went (numbers only): before the answer started (a model loaded again, the queue), then reading the prompt, and how much of
            // the prompt did not have to be read because the previous request had it
            run.extra.extend(wait_numbers(&st));
            run.total_ms = Some(st.last.saturating_duration_since(st.asked).as_millis() as u64);
            run.outcome = outcome;
            if self.errored {
                run.error_code = "err_engine_stream".to_string();
            }
            crate::runlog::record(run);
        }
    }
}

impl IdleEngine {
    fn thinks(&self) -> (bool, bool, bool) {
        if plant_a67() == 1 {
            return Default::default();
        }
        if let Some(c) = &self.core.st().sleeping {
            return c.thinks;
        }
        thinks(&*self.core.inner)
    }
}

#[async_trait]
impl Engine for IdleEngine {
    fn name(&self) -> &'static str {
        self.core.inner.name()
    }

    async fn start(&self, settings: &Settings) -> Result<(), String> {
        self.watch();
        let _t = self.core.transition.lock().await;
        let limit = self.limit_override.or_else(|| machine_limit(settings, &self.paths));
        {
            let mut s = self.core.st();
            s.generation += 1;
            s.sleeping = None;
            s.settings = Some(settings.clone());
            s.limit = limit;
            s.request_keep = None;
            s.pending_keep = None;
            s.served = false;
            s.last = self.core.clock.now();
        }
        crate::devpanel::log(format!("[engine] {} loading {}", self.core.inner.name(), crate::openai::model_id(settings)));
        let work = crate::health::loading(&*self.core.inner, settings).await;
        let r = self.core.inner.start(settings).await;
        if r.is_ok() {
            crate::health::until_loaded(work, self.core.inner.clone());
        }
        if let Err(e) = &r {
            self.core.st().settings = None;
            crate::devpanel::log(format!("[engine] load failed: {e}"));
        }
        r
    }

    /// The idle unload on demand (A27-E7): same as `sleep_if_idle` without the time limit. Never under a request in progress and never
    /// while a load or a wake is going on.
    async fn release(&self) -> bool {
        let Ok(_t) = self.core.transition.try_lock() else { return false };
        let free = |s: &St| (s.busy == 0 || crate::imagegen::loadclock::plant(4)) && s.sleeping.is_none() && s.settings.is_some();
        let generation = {
            let s = self.core.st();
            if !free(&s) {
                return false;
            }
            s.generation
        };
        if self.core.inner.status().await.state != "ready" {
            return false;
        }
        let cached = Cached::of(&*self.core.inner);
        {
            let mut s = self.core.st();
            if !free(&s) || s.generation != generation {
                return false;
            }
            if !crate::imagegen::loadclock::plant(5) {
                s.sleeping = Some(cached);
            }
            s.served = false;
        }
        self.core.inner.stop().await;
        let line = "[idle] model unloaded to free memory for another job; it loads again on the next request";
        eprintln!("{line}");
        crate::devpanel::log(line);
        true
    }

    /// Does not wait for the transition lock: Stop must work while a wake is still loading the model.
    async fn stop(&self) {
        {
            let mut s = self.core.st();
            s.generation += 1;
            s.sleeping = None;
            s.settings = None;
            s.request_keep = None;
            s.pending_keep = None;
        }
        crate::devpanel::log(format!("[engine] {} stopped", self.core.inner.name()));
        self.core.inner.stop().await;
    }

    async fn status(&self) -> EngineStatus {
        if self.core.st().sleeping.is_some() {
            return EngineStatus { state: "sleeping", message: None };
        }
        self.core.inner.status().await
    }

    /// Runs in its own task: a client that gives up while the model loads must not leave the engine half started.
    async fn wake(&self) -> Result<(), String> {
        let core = self.core.clone();
        tokio::spawn(async move { core.wake_now().await }).await.map_err(|e| format!("wake: {e}"))?
    }

    async fn child_pid(&self) -> Option<u32> {
        self.core.inner.child_pid().await
    }

    fn child_endpoint(&self) -> Option<(u16, String)> {
        self.core.inner.child_endpoint()
    }

    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        let asked = Instant::now();
        let wait = crate::metrics::waiting();
        let busy = self.busy();
        self.wake().await?;
        let work = self.mark(if req.images.is_empty() && req.audios.is_empty() { "prompt" } else { "encoder" }).await;
        let inner = self.core.inner.chat(req).await?;
        let run = if crate::runlog::enabled() { Some(self.run_template().await) } else { None };
        Ok(Box::pin(Held::new(inner, busy, self.model_name(), asked, run, wait, work)))
    }

    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        let asked = Instant::now();
        let wait = crate::metrics::waiting();
        let busy = self.busy();
        self.wake().await?;
        let work = self.mark("prompt").await;
        let inner = self.core.inner.complete(req).await?;
        let run = if crate::runlog::enabled() { Some(self.run_template().await) } else { None };
        Ok(Box::pin(Held::new(inner, busy, self.model_name(), asked, run, wait, work)))
    }

    async fn transcribe(&self, job: crate::engine::TranscribeJob) -> Result<ByteStream, String> {
        let busy = self.busy();
        self.wake().await?;
        let work = self.mark("transcription").await;
        let inner = self.core.inner.transcribe(job).await?;
        Ok(Box::pin(Held { inner, _busy: busy, stats: None, run: None, ended: false, errored: false, wait: None, work, spoke: false }))
    }

    async fn embed(&self, job: crate::embeddings::EmbedJob) -> Result<crate::embeddings::EmbedOutput, String> {
        let _busy = self.busy();
        self.wake().await?;
        self.core.inner.embed(job).await
    }

    fn idle_remaining(&self) -> Option<Duration> {
        let s = self.core.st();
        if s.sleeping.is_some() || s.settings.is_none() || s.busy > 0 {
            return None;
        }
        s.effective().map(|l| l.saturating_sub(self.core.clock.now().saturating_duration_since(s.last)))
    }

    fn keep_info(&self) -> Option<KeepInfo> {
        let s = self.core.st();
        s.settings.as_ref()?;
        let limit = s.effective();
        let idle = s.sleeping.is_none() && s.busy == 0;
        Some(KeepInfo {
            sleeping: s.sleeping.is_some(),
            busy: s.busy > 0,
            forever: limit.is_none(),
            limit,
            left: if idle { limit.map(|l| l.saturating_sub(self.core.clock.now().saturating_duration_since(s.last))) } else { None },
            from_request: s.request_keep.is_some(),
        })
    }

    fn set_keep_alive(&self, k: Option<KeepAlive>) {
        self.core.st().pending_keep = k;
    }

    /// No request to serve (an empty Ollama call): the value counts at once, and a zero unloads now.
    async fn apply_keep_alive(&self, k: Option<KeepAlive>) {
        {
            let mut s = self.core.st();
            s.request_keep = k;
            s.pending_keep = None;
            s.served = true;
            s.last = self.core.clock.now();
        }
        self.core.sleep_if_idle().await;
    }

    fn vision(&self) -> Option<crate::image::VisionCaps> {
        if let Some(c) = &self.core.st().sleeping {
            return c.vision;
        }
        self.core.inner.vision()
    }

    fn audio(&self) -> Option<crate::audio::AudioCaps> {
        if let Some(c) = &self.core.st().sleeping {
            return c.audio.clone();
        }
        self.core.inner.audio()
    }

    fn tool_support(&self) -> crate::tools::ToolSupport {
        if let Some(c) = &self.core.st().sleeping {
            return c.tools.clone();
        }
        self.core.inner.tool_support()
    }

    // Without these three the default of the trait (`false`) hid the thinking options of the page from every model (found with a real one, 2026-12-27);
    // `a67_every_question_of_the_trait_is_passed_on` keeps the next one from being forgotten.
    fn thinking_switch(&self) -> bool {
        self.thinks().0
    }

    fn thinking_limit(&self) -> bool {
        self.thinks().1
    }

    fn thinking_default(&self) -> bool {
        if let Some(c) = &self.core.st().sleeping {
            return c.think_default;
        }
        self.core.inner.thinking_default()
    }

    fn typed_translation(&self) -> bool {
        self.thinks().2
    }

    fn supports_constraint(&self) -> bool {
        self.core.inner.supports_constraint()
    }

    fn count_prompt_tokens(&self, messages: &[crate::engine::ChatMsg], thinking: bool) -> Option<usize> {
        self.core.inner.count_prompt_tokens(messages, thinking)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Bytes;
    use futures_util::StreamExt;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[derive(Default)]
    struct Fake {
        loaded: AtomicBool,
        starts: AtomicUsize,
    }

    #[async_trait]
    impl Engine for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        async fn start(&self, _: &Settings) -> Result<(), String> {
            self.starts.fetch_add(1, SeqCst);
            self.loaded.store(true, SeqCst);
            Ok(())
        }
        async fn stop(&self) {
            self.loaded.store(false, SeqCst);
        }
        async fn status(&self) -> EngineStatus {
            EngineStatus { state: if self.loaded.load(SeqCst) { "ready" } else { "stopped" }, message: None }
        }
        async fn chat(&self, _: ChatRequest) -> Result<ByteStream, String> {
            if !self.loaded.load(SeqCst) {
                return Err("not loaded".into());
            }
            Ok(Box::pin(futures_util::stream::iter(vec![Ok(Bytes::from_static(b"x"))])))
        }
        async fn complete(&self, _: CompletionRequest) -> Result<ByteStream, String> {
            Err("unused".into())
        }
        fn thinking_switch(&self) -> bool {
            self.loaded.load(SeqCst)
        }
        fn thinking_limit(&self) -> bool {
            self.loaded.load(SeqCst)
        }
        fn typed_translation(&self) -> bool {
            self.loaded.load(SeqCst)
        }
    }

    const LIMIT: Duration = Duration::from_millis(150);

    fn setup() -> (Arc<Fake>, IdleEngine) {
        let fake = Arc::new(Fake::default());
        let paths = {
            let home = std::env::temp_dir().join("buriti-idle-test");
            Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home }
        };
        let engine = IdleEngine::with(fake.clone(), paths, Duration::from_millis(20), Some(LIMIT));
        (fake, engine)
    }

    fn request() -> ChatRequest {
        ChatRequest { messages: vec![], temperature: None, max_tokens: None, stop: vec![], sampling: Default::default(), images: vec![], audios: vec![], constraint: None }
    }

    async fn pass_the_limit() {
        tokio::time::sleep(LIMIT * 3).await;
    }

    /// The page asks the wrapper, never the engine: what the wrapper forgets does not exist for the person.
    #[tokio::test]
    async fn a67_the_thinking_options_reach_the_page_also_while_the_model_sleeps() {
        let (fake, engine) = setup();
        assert_eq!((engine.thinking_switch(), engine.thinking_limit(), engine.typed_translation()), (false, false, false));
        engine.start(&Settings::default()).await.unwrap();
        assert_eq!((engine.thinking_switch(), engine.thinking_limit(), engine.typed_translation()), (true, true, true));
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst), "should have been unloaded");
        assert_eq!((engine.thinking_switch(), engine.thinking_limit(), engine.typed_translation()), (true, true, true), "lost while unloaded");
    }

    #[test]
    fn a67_every_question_of_the_trait_is_passed_on() {
        let names = |text: &str, from: &str| -> std::collections::BTreeSet<String> {
            let text = text.replace("\r\n", "\n");
            let at = text.find(from).unwrap_or_else(|| panic!("{from} not found"));
            let body = &text[at..];
            let body = &body[..body.find("\n}\n").expect("the end of the block")];
            body.lines().filter_map(|l| l.strip_prefix("    ")).filter_map(|l| l.strip_prefix("async ").unwrap_or(l).strip_prefix("fn ")).map(|l| l.split(['(', '<']).next().unwrap().to_string()).collect()
        };
        let asked = names(include_str!("engine/mod.rs"), "pub trait Engine");
        let passed = names(include_str!("idle.rs"), "impl Engine for IdleEngine {");
        assert!(asked.len() > 10 && asked.contains("thinking_limit"), "the trait was not read: {asked:?}");
        let forgotten: Vec<_> = asked.difference(&passed).collect();
        assert!(forgotten.is_empty(), "IdleEngine does not pass on {forgotten:?}: the page would get the default of the trait");
    }

    #[tokio::test]
    async fn unloads_when_idle_and_loads_again_on_the_next_request() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst), "should have been unloaded");
        assert_eq!(engine.status().await.state, "sleeping");
        let mut stream = engine.chat(request()).await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), Bytes::from_static(b"x"));
        assert_eq!(fake.starts.load(SeqCst), 2);
        assert_eq!(engine.status().await.state, "ready");
    }

    /// Several requests at once (D92): one of them finishing must not make the engine look idle.
    #[tokio::test]
    async fn never_unloads_while_any_of_several_responses_is_open() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        let first = engine.chat(request()).await.unwrap();
        let second = engine.chat(request()).await.unwrap();
        drop(first);
        pass_the_limit().await;
        assert!(fake.loaded.load(SeqCst), "unloaded while another response was still open");
        drop(second);
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst));
    }

    #[tokio::test]
    async fn never_unloads_while_a_response_is_open() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        let stream = engine.chat(request()).await.unwrap();
        pass_the_limit().await;
        assert!(fake.loaded.load(SeqCst), "unloaded during a response");
        drop(stream);
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst));
    }

    /// A27-E7. Planted (`BURITI_PLANT_A27_E7`): 4 = a request in progress does not protect the model, 5 = released like a stop.
    #[tokio::test]
    async fn release_frees_the_model_and_the_next_request_loads_it_again() {
        let (fake, engine) = clocked(None);
        assert!(!engine.release().await, "nothing was started");
        engine.start(&Settings::default()).await.unwrap();
        let answer = engine.chat(request()).await.unwrap();
        assert!(!engine.release().await, "a request in progress keeps the model");
        assert!(fake.loaded.load(SeqCst));
        drop(answer);
        assert!(engine.release().await);
        assert!(!fake.loaded.load(SeqCst));
        assert_eq!(engine.status().await.state, "sleeping");
        assert!(!engine.release().await, "nothing left to free");
        engine.wake().await.unwrap();
        assert!(fake.loaded.load(SeqCst), "the next request loads it again");
    }

    #[tokio::test]
    async fn stop_by_the_user_is_not_a_sleep() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        pass_the_limit().await;
        engine.stop().await;
        assert_eq!(engine.status().await.state, "stopped");
        engine.wake().await.unwrap();
        assert!(!fake.loaded.load(SeqCst), "wake must not start an engine the user stopped");
        assert!(engine.chat(request()).await.is_err());
    }

    /// An engine whose idle timer only moves when the test moves the clock (the watcher ticks once an hour).
    fn clocked(limit: Option<Duration>) -> (Arc<Fake>, IdleEngine) {
        let fake = Arc::new(Fake::default());
        let home = std::env::temp_dir().join("buriti-idle-test");
        let paths = Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home };
        (fake.clone(), IdleEngine::with(fake, paths, Duration::from_secs(3600), limit))
    }

    const MIN: Duration = Duration::from_secs(60);

    async fn answer_once(engine: &IdleEngine) {
        let mut s = engine.chat(request()).await.unwrap();
        while s.next().await.is_some() {}
        drop(s);
    }

    #[tokio::test]
    async fn the_timer_follows_the_injected_clock() {
        let (fake, engine) = clocked(Some(30 * MIN));
        engine.start(&Settings::default()).await.unwrap();
        engine.core.clock.advance(29 * MIN);
        engine.core.sleep_if_idle().await;
        assert!(fake.loaded.load(SeqCst), "unloaded before the limit");
        let left = engine.keep_info().unwrap().left.unwrap();
        assert!(left <= MIN && left > Duration::from_secs(55), "{left:?}");
        assert!(engine.idle_remaining().unwrap() <= MIN);
        engine.core.clock.advance(2 * MIN);
        engine.core.sleep_if_idle().await;
        assert!(!fake.loaded.load(SeqCst), "still loaded after the limit");
        let i = engine.keep_info().unwrap();
        assert!(i.sleeping && i.left.is_none());
    }

    #[tokio::test]
    async fn a_request_keep_alive_wins_and_the_next_request_goes_back_to_the_setting() {
        let (fake, engine) = clocked(Some(30 * MIN));
        engine.start(&Settings::default()).await.unwrap();
        // 10 s beats the 30 minutes of the setting
        engine.set_keep_alive(Some(KeepAlive::For(Duration::from_secs(10))));
        answer_once(&engine).await;
        let i = engine.keep_info().unwrap();
        assert!(i.from_request && i.limit == Some(Duration::from_secs(10)), "{i:?}");
        engine.core.clock.advance(Duration::from_secs(11));
        engine.core.sleep_if_idle().await;
        assert!(!fake.loaded.load(SeqCst));
        // -1 keeps it for ever, however long it waits
        engine.set_keep_alive(Some(KeepAlive::Forever));
        answer_once(&engine).await;
        assert!(fake.loaded.load(SeqCst));
        engine.core.clock.advance(Duration::from_secs(400 * 86_400));
        engine.core.sleep_if_idle().await;
        assert!(fake.loaded.load(SeqCst), "keep_alive -1 unloaded");
        let i = engine.keep_info().unwrap();
        assert!(i.forever && i.left.is_none() && engine.idle_remaining().is_none());
        // a request that says nothing goes back to the 30 minutes
        answer_once(&engine).await;
        assert!(!engine.keep_info().unwrap().from_request);
        engine.core.clock.advance(31 * MIN);
        engine.core.sleep_if_idle().await;
        assert!(!fake.loaded.load(SeqCst), "the setting did not apply again");
    }

    #[tokio::test]
    async fn keep_alive_zero_unloads_right_after_the_answer() {
        let (fake, engine) = clocked(Some(60 * MIN));
        engine.start(&Settings::default()).await.unwrap();
        engine.set_keep_alive(Some(KeepAlive::For(Duration::ZERO)));
        let stream = engine.chat(request()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(fake.loaded.load(SeqCst), "unloaded during the answer");
        drop(stream);
        for _ in 0..100 {
            if !fake.loaded.load(SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!fake.loaded.load(SeqCst), "keep_alive 0 did not unload after the answer");
    }

    #[tokio::test]
    async fn the_unload_at_once_setting_waits_for_a_first_answer() {
        let (fake, engine) = clocked(Some(Duration::ZERO));
        engine.start(&Settings::default()).await.unwrap();
        engine.core.sleep_if_idle().await;
        assert!(fake.loaded.load(SeqCst), "a model nobody has used was unloaded");
        answer_once(&engine).await;
        for _ in 0..100 {
            if !fake.loaded.load(SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!fake.loaded.load(SeqCst), "the model stayed after its answer");
    }

    #[tokio::test]
    async fn a_call_without_a_request_applies_at_once() {
        let (fake, engine) = clocked(Some(60 * MIN));
        engine.start(&Settings::default()).await.unwrap();
        engine.apply_keep_alive(Some(KeepAlive::Forever)).await;
        engine.core.clock.advance(2 * 60 * MIN);
        engine.core.sleep_if_idle().await;
        assert!(fake.loaded.load(SeqCst));
        engine.apply_keep_alive(Some(KeepAlive::For(Duration::ZERO))).await;
        assert!(!fake.loaded.load(SeqCst), "keep_alive 0 with no request did not unload");
        assert_eq!(engine.status().await.state, "sleeping");
    }

    #[test]
    fn keep_alive_spellings() {
        let p = |v: serde_json::Value| parse_keep_alive(&serde_json::json!({ "keep_alive": v }));
        let secs = |n: f64| Ok(Some(KeepAlive::For(Duration::from_secs_f64(n))));
        assert_eq!(parse_keep_alive(&serde_json::json!({})), Ok(None));
        assert_eq!(p(serde_json::Value::Null), Ok(None));
        assert_eq!(p(serde_json::json!(0)), secs(0.0));
        assert_eq!(p(serde_json::json!(300)), secs(300.0));
        assert_eq!(p(serde_json::json!(1.5)), secs(1.5));
        assert_eq!(p(serde_json::json!(-1)), Ok(Some(KeepAlive::Forever)));
        assert_eq!(p(serde_json::json!(-0.5)), Ok(Some(KeepAlive::Forever)));
        assert_eq!(p(serde_json::json!(1e30)), Ok(Some(KeepAlive::Forever)));
        assert_eq!(p(serde_json::json!("0")), secs(0.0));
        assert_eq!(p(serde_json::json!("0s")), secs(0.0));
        assert_eq!(p(serde_json::json!("5m")), secs(300.0));
        assert_eq!(p(serde_json::json!("1h30m")), secs(5400.0));
        assert_eq!(p(serde_json::json!("1.5h")), secs(5400.0));
        assert_eq!(p(serde_json::json!("90s")), secs(90.0));
        assert_eq!(p(serde_json::json!("250ms")), secs(0.25));
        assert_eq!(p(serde_json::json!(" 10m ")), secs(600.0));
        assert_eq!(p(serde_json::json!("-1")), Ok(Some(KeepAlive::Forever)));
        assert_eq!(p(serde_json::json!("-1m")), Ok(Some(KeepAlive::Forever)));
        assert_eq!(p(serde_json::json!("300")), secs(300.0), "a bare number in a string is seconds");
        for bad in [serde_json::json!(""), serde_json::json!("soon"), serde_json::json!("5x"), serde_json::json!("1h30"), serde_json::json!("m5"), serde_json::json!("1..5s"), serde_json::json!("5 m"), serde_json::json!("--1"), serde_json::json!("."), serde_json::json!([]), serde_json::json!({}), serde_json::json!(true)] {
            let e = p(bad.clone()).expect_err(&format!("{bad} was accepted"));
            assert!(e.contains("keep_alive"), "{e}");
        }
    }

    #[test]
    fn the_unload_at_once_setting() {
        assert_eq!(idle_limit("now", 64_000, 1 << 30), Some(Duration::ZERO));
        assert_eq!(idle_limit("never", 4_000, 1 << 30), None);
        assert_eq!(idle_limit("30", 64_000, 1 << 30), Some(30 * MIN));
        let mut s = Settings { idle_unload: " NOW ".into(), ..Settings::default() };
        s.idle_models.insert("a.gguf".into(), "now".into());
        let s = s.sanitize().unwrap();
        assert_eq!(s.idle_unload, "now");
        assert_eq!(s.idle_models["a.gguf"], "now");
    }

    #[test]
    fn answer_speed_from_chunks_and_usage() {
        let usage = br#"data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens": 11,"total_tokens":20}}"#;
        assert_eq!(completion_tokens(usage), Some(11));
        assert_eq!(usage_tokens(usage, "prompt_tokens"), Some(9));
        assert_eq!(usage_tokens(br#"data: {"choices":[]}"#, "prompt_tokens"), None);
        assert_eq!(completion_tokens(br#"data: {"choices":[{"delta":{"content":"hi"}}]}"#), None);
        assert_eq!(completion_tokens(&[0xff, 0xfe]), None);
        let t = Instant::now();
        let later = t + Duration::from_secs(2);
        assert_eq!(answer_speed(Some(t), later, 5, 0), Some((5, 2.0)));
        assert_eq!(answer_speed(Some(t), later, 5, 11), Some((11, 5.0)), "the engine's count wins over the chunk count");
        assert_eq!(answer_speed(Some(t), later, 1, 0), None, "one token cannot be timed");
        assert_eq!(answer_speed(Some(t), t, 9, 9), None);
        assert_eq!(answer_speed(None, t, 9, 9), None);
    }

    #[test]
    fn the_first_word_is_timed_from_the_request_and_only_by_words() {
        let t = Instant::now();
        let at = |ms: u64| t + Duration::from_millis(ms);
        // the request arrived at 0, the engine answered the call at 4000 (a model loaded again), words came later
        let mut st = AnswerStats::new("m".into(), t, at(4000));
        for empty in [
            br#"data: {"choices":[{"delta":{"role":"assistant","content":null}}]}"#.as_slice(),
            br#"data: {"choices":[{"delta":{"content":""},"finish_reason":null}]}"#,
            br#"data: {"choices":[{"index":0,"text":""}],"object":"text_completion"}"#,
            br#"data: {"choices":[{"delta":{"content":"[oops]"}}],"buriti_error":{"code":"x"}}"#,
        ] {
            st.seen(empty, at(4100));
        }
        assert_eq!(st.first_word_ms(), None, "no words yet");
        st.seen(br#"data: {"choices":[{"delta":{"reasoning_content":"hm"}}]}"#, at(4500));
        st.seen(br#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#, at(6000));
        assert_eq!(st.first_word_ms(), Some(4500), "thinking counts as words, and the load is part of the wait");
        for words in [br#"data: {"choices":[{"delta":{"content":"a"}}]}"#.as_slice(), br#"data: {"choices":[{"index":0,"text":"b"}]}"#] {
            let mut st = AnswerStats::new("m".into(), t, t);
            st.seen(words, at(10));
            assert_eq!(st.first_word_ms(), Some(10));
        }
    }

    #[test]
    fn automatic_mode_follows_the_machine() {
        let gb = 1024 * 1024 * 1024;
        assert_eq!(idle_minutes("auto", 8_100, gb / 2), AUTO_MINUTES, "low-memory machine");
        assert_eq!(idle_minutes("auto", 32_000, 2 * gb), 0, "roomy machine, small model");
        assert_eq!(idle_minutes("auto", 16_000, 5 * gb), AUTO_MINUTES, "model above a quarter of the RAM");
        assert_eq!(idle_minutes("auto", 0, 5 * gb), 0, "unknown RAM keeps the model");
        assert_eq!(idle_minutes("never", 4_000, gb), 0);
        assert_eq!(idle_minutes("30", 64_000, gb), 30);
    }
}

#[cfg(test)]
#[path = "keep_alive_routes_tests.rs"]
mod routes_tests;

#[cfg(test)]
mod a46_wait_tests {
    use super::*;

    /// The numbers that say where the wait of a chat answer went (a46): arrival to start, start to first word, and the reused prompt tokens.
    #[test]
    fn a46_wait_numbers_split_the_wait_and_read_the_cached_tokens() {
        let t0 = Instant::now();
        let started = t0 + std::time::Duration::from_millis(1200);
        let mut st = AnswerStats::new("m".into(), t0, started);
        st.seen(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n", started + std::time::Duration::from_millis(4500));
        st.seen(b"data: {\"usage\":{\"prompt_tokens\":555,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":512}}}\n\n", started + std::time::Duration::from_millis(6000));
        let v = wait_numbers(&st);
        assert_eq!(v, vec![("wait_ms", 1200.0), ("prefill_ms", 4500.0), ("cached_tokens", 512.0)]);
        assert_eq!(st.prompt, 555);
        // an engine that reports no cached count writes no such number, and a run with no word has no prefill time
        let mut st2 = AnswerStats::new("m".into(), t0, started);
        st2.seen(b"data: {\"usage\":{\"prompt_tokens\":10}}\n\n", started);
        assert_eq!(wait_numbers(&st2), vec![("wait_ms", 1200.0)]);
    }
}
