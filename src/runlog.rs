//! The run log (A36-RUNLOG, spec in `docs/specs/run-log.md`): a local history of what the program ran (chat, code, command line,
//! pictures, video, transcription, embeddings, reranking). ONE line per run: the model, the machine and the speed. NEVER the content:
//! no prompt, no answer, no document name, no path, no key. Off by default; nothing leaves the computer.
//!
//! The performance contract:
//! * `record` costs ONE atomic load while the log is off, and a `try_send` on a bounded channel while it is on. A full channel drops the
//!   run and counts it; the request is never delayed.
//! * ONE writer thread owns the files (`<data>/logs/runs-YYYY-MM.jsonl`). It takes the machine snapshot (at most once every 3 seconds,
//!   never on the request path), appends in batches (64 lines or 2 seconds), and runs the deletes, so writing and deleting never race.
//!   A write error is counted and the lines are dropped; the program never fails because of the log.
//! * Reading (the screen's `GET`) runs in a blocking task, never on the writer and never on an async worker.
//!
//! The source of a run (`chat`, `code`, `cli`, `network`) and the route family are worked out in ONE place, `scope_layer`, from the
//! path and the headers, and handed down in a task-local value (`current`). Work that is spawned into another task wraps its future
//! with `scoped` / `scoped_route`.

use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};

use axum::{
    extract::{Query, Request},
    http::{HeaderMap, StatusCode},
    middleware::Next,
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use serde_json::{json, Value};

use crate::{errcode::coded, server::Shared};

/// Planted defects for the tests (`BURITI_PLANT_A36_RUNLOG=<n>`), always false outside tests. Read once per process.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A36_RUNLOG").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ fixed words

pub const SOURCES: [&str; 4] = ["chat", "code", "cli", "network"];
pub const KINDS: [&str; 6] = ["text", "image", "video", "transcribe", "embed", "rerank"];
pub const ROUTES: [&str; 13] = ["chat", "v1_chat", "anthropic", "ollama", "responses", "images", "videos", "audio", "embeddings", "rerank", "compare", "recipe", "agent"];
pub const ENGINES: [&str; 4] = ["own", "llama.cpp", "whisper.cpp", "other"];
pub const OUTCOMES: [&str; 3] = ["ok", "cancelled", "error"];
/// The keys of one stored line, in the order they are written.
pub const ENTRY_KEYS: [&str; 18] = [
    "ts", "source", "kind", "route", "model", "model_id", "engine", "processor", "prompt_tokens", "output_tokens", "first_ms", "tps", "total_ms", "ctx", "extra", "outcome",
    "error_code", "machine",
];
/// The header the command line client sends. Only a label: it grants nothing.
pub const CLIENT_HEADER: &str = "x-buriti-client";
const REMOTE_HEADER: &str = "x-buriti-remote";
const MODEL_MAX: usize = 120;
const PROCESSOR_MAX: usize = 60;
const SAMPLE_TTL: Duration = Duration::from_secs(3);
const QUEUE: usize = 1024;

fn pick(list: &[&'static str], v: &str, default: &'static str) -> &'static str {
    list.iter().copied().find(|x| *x == v).unwrap_or(default)
}

/// The numbers a kind may carry in `extra` (any other key is dropped).
pub(crate) fn extra_keys(kind: &str) -> &'static [&'static str] {
    match kind {
        "image" => &["steps", "width", "height"],
        "video" => &["frames", "width", "height", "steps"],
        "transcribe" => &["audio_seconds"],
        "embed" => &["inputs"],
        "rerank" => &["documents"],
        // where the wait of a chat answer went: before the answer began, reading the prompt, and the prompt tokens reused from the last request
        "text" => &["wait_ms", "prefill_ms", "cached_tokens"],
        _ => &[],
    }
}

// ------------------------------------------------------------------------------------------------ the source of a run

/// Who asked and through which door. Set by `scope_layer`, read where a run ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ctx {
    pub source: &'static str,
    pub route: &'static str,
    /// the request comes from the "Help us" battery (header `x-buriti-client: helpme`): it has its own report and is not logged here
    pub skip: bool,
}

tokio::task_local! {
    static CTX: Ctx;
}

/// The source and the route of the request this code runs for (`chat` when there is none: the program's own work).
pub fn current() -> Ctx {
    CTX.try_with(|c| *c).unwrap_or(Ctx { source: "chat", route: "", skip: false })
}

/// The source and the route of a request, from its path and headers: the one place that decides. A device of the private network is
/// `network` (the header is put by the gate, never by the client), the command line says so in a header, the `/v1`, Anthropic,
/// Ollama and Responses doors are `code`, everything else of the web page is `chat`.
pub fn ctx_of(path: &str, headers: &HeaderMap) -> Ctx {
    let ollama = matches!(path, "/api/generate" | "/api/embed" | "/api/embeddings") || (path == "/api/chat" && !headers.contains_key("x-buriti-token"));
    let route = if path.starts_with("/v1/") {
        match path {
            "/v1/messages" | "/v1/messages/count_tokens" => "anthropic",
            "/v1/responses" => "responses",
            "/v1/embeddings" => "embeddings",
            "/v1/rerank" => "rerank",
            p if p.starts_with("/v1/audio/") => "audio",
            p if p.starts_with("/v1/images") => "images",
            p if p.starts_with("/v1/videos") => "videos",
            _ => "v1_chat",
        }
    } else if ollama {
        if path == "/api/embed" || path == "/api/embeddings" {
            "embeddings"
        } else {
            "ollama"
        }
    } else if path.starts_with("/api/compare") {
        "compare"
    } else if path.starts_with("/api/recipes") {
        "recipe"
    } else if path.starts_with("/api/imagegen") {
        "images"
    } else if path.starts_with("/api/videogen") {
        "videos"
    } else if path.starts_with("/api/transcribe") {
        "audio"
    } else {
        "chat"
    };
    let label = headers.get(CLIENT_HEADER).and_then(|h| h.to_str().ok()).map(|v| v.trim().to_ascii_lowercase()).unwrap_or_default();
    let cli = label == "cli";
    let skip = label == "helpme" && !headers.contains_key(REMOTE_HEADER);
    let source = if headers.contains_key(REMOTE_HEADER) {
        "network"
    } else if cli {
        "cli"
    } else if path.starts_with("/v1/") || ollama {
        "code"
    } else {
        "chat"
    };
    Ctx { source, route, skip }
}

/// The middleware (`server::router_with`): runs the rest of the request with the source set. When the log is off it does nothing.
pub async fn scope_layer(req: Request, next: Next) -> Response {
    if !enabled() {
        return next.run(req).await;
    }
    let ctx = ctx_of(req.uri().path(), req.headers());
    CTX.scope(ctx, next.run(req)).await
}

/// Runs `f` (spawned work: a job, a background run) with the source of the request that starts it.
pub fn scoped<F: std::future::Future>(f: F) -> impl std::future::Future<Output = F::Output> {
    CTX.scope(current(), f)
}

/// Like `scoped`, with the route family named by the caller (work that is not started by a request of its own).
pub fn scoped_route<F: std::future::Future>(route: &'static str, f: F) -> impl std::future::Future<Output = F::Output> {
    let c = current();
    CTX.scope(Ctx { route, ..c }, f)
}

// ------------------------------------------------------------------------------------------------ what a producer hands over

/// One run, as a producer reports it: plain numbers and short fixed words. Built only when `enabled()`.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// unix seconds at the end of the run (0 = now)
    pub ts: i64,
    pub source: &'static str,
    pub kind: &'static str,
    pub route: &'static str,
    /// the file or folder NAME of the model (never a path)
    pub model: String,
    /// the catalog id when the producer knows it (empty = the writer looks the file up in the catalog)
    pub model_id: String,
    pub engine: String,
    pub processor: String,
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub first_ms: Option<u64>,
    pub tps: Option<f64>,
    pub total_ms: Option<u64>,
    pub ctx: Option<u64>,
    /// numbers only; the keys a kind may use are in `extra_keys`
    pub extra: Vec<(&'static str, f64)>,
    pub outcome: &'static str,
    /// a code like `err_xxx`; never the text of an error
    pub error_code: String,
    /// not to be written (the request came from the "Help us" battery)
    pub skip: bool,
}

impl Run {
    /// A run of `kind` with the source and the route of the current request.
    pub fn new(kind: &'static str) -> Run {
        let c = current();
        Run { kind, source: c.source, route: c.route, outcome: "ok", skip: c.skip, ..Default::default() }
    }
}

/// `own`, `llama.cpp` or `other` from the name an engine reports.
pub fn engine_word(name: &str) -> &'static str {
    if name.starts_with("Buriti") || name == "own" {
        "own"
    } else if name.contains("llama") {
        "llama.cpp"
    } else {
        "other"
    }
}

/// The catalog id of a model file ("" when it is not in the catalog).
pub fn catalog_id(file: &str) -> &'static str {
    crate::catalog::CATALOG.iter().find(|e| e.file == file).map(|e| e.id).unwrap_or("")
}

/// A run in progress: the time starts at `begin`, and when it is dropped before `finish` (the client left, the task was cancelled)
/// the run is written as `cancelled`. `begin` gives `None` while the log is off, so the producer builds nothing.
pub struct Pending {
    pub run: Run,
    t0: Instant,
    done: bool,
}

impl Pending {
    pub fn begin(kind: &'static str, model: &str, engine: &str) -> Option<Pending> {
        if !enabled() || current().skip {
            return None;
        }
        let mut run = Run::new(kind);
        run.model = model.chars().take(200).collect();
        run.engine = engine.to_string();
        Some(Pending { run, t0: Instant::now(), done: false })
    }

    pub fn finish(mut self, outcome: &'static str, code: &str) {
        self.close(outcome, code);
    }

    /// The request was refused before any model work (a bad parameter): it was not a run, nothing is written.
    pub fn discard(mut self) {
        self.done = true;
    }

    fn close(&mut self, outcome: &'static str, code: &str) {
        if self.done {
            return;
        }
        self.done = true;
        let mut r = std::mem::take(&mut self.run);
        r.outcome = outcome;
        r.error_code = code.to_string();
        r.total_ms = Some(self.t0.elapsed().as_millis() as u64);
        record(r);
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.close("cancelled", "");
    }
}

/// `Pending::finish` for the `Option` the producers hold.
pub fn finish(p: Option<Pending>, outcome: &'static str, code: &str) {
    if let Some(p) = p {
        p.finish(outcome, code);
    }
}

/// An error code for a failed HTTP answer (`err_http_502`): a code, never the text of the error.
pub fn http_code(status: u16) -> String {
    format!("err_http_{status}")
}

// ------------------------------------------------------------------------------------------------ cleaning (the writer cleans again)

fn clean_model(s: &str) -> String {
    // a name, never a path: only the last part of anything with a separator
    let name = if plant(4) { s } else { s.rsplit(['/', '\\']).find(|p| !p.is_empty()).unwrap_or("") };
    let flat: String = name.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let cleaned = crate::devlog::clean_with_pin(&flat, None);
    cleaned.chars().take(MODEL_MAX).collect()
}

fn clean_processor(s: &str) -> String {
    let name = s.rsplit(['/', '\\']).find(|p| !p.is_empty()).unwrap_or("");
    let flat: String = name.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    crate::devlog::clean_with_pin(&flat, None).chars().take(PROCESSOR_MAX).collect()
}

/// A catalog id: letters, digits and `._:-` only, at most 80 characters (anything else is dropped).
fn clean_id(s: &str) -> String {
    if s.len() <= 80 && s.chars().all(|c| c.is_ascii_alphanumeric() || "._:-".contains(c)) {
        s.to_string()
    } else {
        String::new()
    }
}

/// An error code: `[a-z0-9_]` only, at most 60 characters; anything else (free text) becomes empty.
fn clean_code(s: &str) -> String {
    if !s.is_empty() && s.len() <= 60 && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_') {
        s.to_string()
    } else {
        String::new()
    }
}

fn num(v: f64) -> Value {
    if v.fract() == 0.0 && v < 1e15 {
        json!(v as u64)
    } else {
        json!((v * 100.0).round() / 100.0)
    }
}

// ------------------------------------------------------------------------------------------------ the stored line

/// The machine at the time of a run (taken by the writer thread, at most once every 3 seconds). No temperature: it is not portable.
#[derive(Serialize, Clone, Debug, Default, PartialEq)]
pub struct Machine {
    pub ram_total_mb: u64,
    pub ram_used_mb: u64,
    pub ram_free_mb: u64,
    pub swap_used_mb: u64,
    pub cpu_load_pct: Option<f64>,
    pub cpu_mhz: Option<u64>,
    pub app_rss_mb: u64,
    pub on_battery: Option<bool>,
}

#[derive(Serialize)]
struct Entry {
    ts: i64,
    source: &'static str,
    kind: &'static str,
    route: &'static str,
    model: String,
    model_id: String,
    engine: &'static str,
    processor: String,
    prompt_tokens: Option<u64>,
    output_tokens: Option<u64>,
    first_ms: Option<u64>,
    tps: Option<f64>,
    total_ms: Option<u64>,
    ctx: Option<u64>,
    extra: BTreeMap<&'static str, Value>,
    outcome: &'static str,
    error_code: String,
    machine: Machine,
}

/// The line of one run: every field is cleaned again here (unknown keys dropped, strings cut, a path cut to a name).
pub(crate) fn build_line(run: &Run, machine: &Machine) -> Option<(i64, String)> {
    let ts = if run.ts > 0 { run.ts } else { crate::devpanel::now_secs() };
    let kind = pick(&KINDS, run.kind, "text");
    let model = clean_model(&run.model);
    let mut model_id = clean_id(&run.model_id);
    if model_id.is_empty() {
        model_id = catalog_id(&model).to_string();
    }
    let allowed = extra_keys(kind);
    let mut extra: BTreeMap<&'static str, Value> = BTreeMap::new();
    for (k, v) in run.extra.iter() {
        if let Some(key) = allowed.iter().find(|a| **a == *k) {
            if v.is_finite() && *v >= 0.0 {
                extra.insert(*key, num(*v));
            }
        }
    }
    let e = Entry {
        ts,
        source: pick(&SOURCES, run.source, "chat"),
        kind,
        route: pick(&ROUTES, run.route, "chat"),
        model,
        model_id,
        engine: pick(&ENGINES, &run.engine, "other"),
        processor: clean_processor(&run.processor),
        prompt_tokens: run.prompt_tokens,
        output_tokens: run.output_tokens,
        first_ms: run.first_ms,
        tps: run.tps.filter(|t| t.is_finite() && *t >= 0.0).map(|t| (t * 10.0).round() / 10.0),
        total_ms: run.total_ms,
        ctx: run.ctx,
        extra,
        outcome: pick(&OUTCOMES, run.outcome, "ok"),
        error_code: clean_code(&run.error_code),
        machine: machine.clone(),
    };
    serde_json::to_string(&e).ok().map(|s| (ts, s))
}

fn month_file_name(ts: i64) -> String {
    format!("runs-{}.jsonl", &crate::ollama::rfc3339(ts.max(0), 0)[..7])
}

fn is_run_file(n: &str) -> bool {
    let Some(mid) = n.strip_prefix("runs-").and_then(|r| r.strip_suffix(".jsonl")) else { return false };
    let b = mid.as_bytes();
    b.len() == 7 && b[4] == b'-' && b[..4].iter().all(u8::is_ascii_digit) && b[5..].iter().all(u8::is_ascii_digit)
}

/// The month files of a folder, oldest first.
fn run_files(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if is_run_file(&name) {
                v.push((name, e.path()));
            }
        }
    }
    v.sort();
    v
}

// ------------------------------------------------------------------------------------------------ the machine sampler

/// Takes the machine snapshot; the last one is reused for 3 seconds, so a burst of runs costs one sample. Lives in the writer thread.
pub(crate) struct Sampler {
    sys: sysinfo::System,
    last: Option<(Instant, Machine)>,
    count: Arc<AtomicU64>,
}

impl Sampler {
    pub(crate) fn new(count: Arc<AtomicU64>) -> Sampler {
        let mut sys = sysinfo::System::new();
        sys.refresh_cpu_all(); // the first reading of the load needs an earlier one to compare with
        Sampler { sys, last: None, count }
    }

    pub(crate) fn get(&mut self, now: Instant) -> Machine {
        if !plant(6) {
            if let Some((at, m)) = &self.last {
                if now.saturating_duration_since(*at) < SAMPLE_TTL {
                    return m.clone();
                }
            }
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        let m = self.sample();
        self.last = Some((now, m.clone()));
        m
    }

    fn sample(&mut self) -> Machine {
        self.sys.refresh_memory();
        self.sys.refresh_cpu_all();
        let pid = sysinfo::Pid::from_u32(std::process::id());
        let pids = [pid];
        self.sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
        let mb = |b: u64| b / 1_048_576;
        let total = self.sys.total_memory();
        let avail = crate::memavail::available_bytes(&self.sys);
        let cpus = self.sys.cpus();
        let load = if cpus.is_empty() { None } else { Some(cpus.iter().map(|c| f64::from(c.cpu_usage())).sum::<f64>() / cpus.len() as f64) };
        let clocks: Vec<u64> = cpus.iter().map(|c| c.frequency()).filter(|f| *f > 0).collect();
        let cpu_mhz = if clocks.is_empty() { None } else { Some(clocks.iter().sum::<u64>() / clocks.len() as u64) };
        Machine {
            ram_total_mb: mb(total),
            ram_used_mb: mb(total.saturating_sub(avail)),
            ram_free_mb: mb(avail),
            swap_used_mb: mb(self.sys.used_swap()),
            cpu_load_pct: load.map(|l| (l * 10.0).round() / 10.0),
            cpu_mhz,
            app_rss_mb: self.sys.process(pid).map(|p| mb(p.memory())).unwrap_or(0),
            on_battery: crate::search::watch::on_battery(),
        }
    }
}

// ------------------------------------------------------------------------------------------------ the log (queue, writer, reader)

/// How much of the history a delete takes (the three periods remove the entries NEWER than now minus the period).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    Day,
    Week,
    Month,
    All,
}

impl Span {
    pub fn parse(s: &str) -> Option<Span> {
        match s {
            "24h" => Some(Span::Day),
            "week" => Some(Span::Week),
            "month" => Some(Span::Month),
            "all" => Some(Span::All),
            _ => None,
        }
    }

    fn seconds(self) -> Option<i64> {
        match self {
            Span::Day => Some(86_400),
            Span::Week => Some(7 * 86_400),
            Span::Month => Some(30 * 86_400),
            Span::All => None,
        }
    }
}

enum Msg {
    Run(Box<Run>),
    Flush(SyncSender<()>),
    Clear { span: Span, now: i64, reply: SyncSender<Result<usize, String>> },
    Stop(SyncSender<()>),
}

#[derive(Default)]
struct Stats {
    dropped: AtomicU64,
    write_errors: AtomicU64,
    samples: Arc<AtomicU64>,
    accepted: AtomicU64,
    written: AtomicU64,
}

/// Called by the writer before it handles each run (tests make the writer slow with it).
pub(crate) type Hook = Arc<dyn Fn() + Send + Sync>;

pub struct Log {
    dir: PathBuf,
    enabled: AtomicBool,
    tx: SyncSender<Msg>,
    stats: Arc<Stats>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Log {
    pub fn new(dir: PathBuf, on: bool) -> Log {
        Log::with(dir, on, QUEUE, None)
    }

    pub(crate) fn with(dir: PathBuf, on: bool, capacity: usize, hook: Option<Hook>) -> Log {
        let (tx, rx) = mpsc::sync_channel(capacity.max(1));
        let stats = Arc::new(Stats::default());
        let (d, s) = (dir.clone(), stats.clone());
        let handle = std::thread::Builder::new().name("runlog".into()).spawn(move || writer_loop(rx, d, s, hook)).ok();
        Log { dir, enabled: AtomicBool::new(on), tx, stats, handle }
    }

    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Hands a run to the writer. Never blocks (a full queue drops the run and counts it), never touches a file.
    pub fn record(&self, mut run: Run) {
        if !self.enabled.load(Ordering::Relaxed) && !plant(3) {
            return;
        }
        if run.skip {
            return;
        }
        if run.ts == 0 {
            run.ts = crate::devpanel::now_secs();
        }
        let msg = Msg::Run(Box::new(run));
        if plant(1) {
            // planted: the request waits for room in the queue
            match self.tx.send(msg) {
                Ok(()) => self.stats.accepted.fetch_add(1, Ordering::Relaxed),
                Err(_) => self.stats.dropped.fetch_add(1, Ordering::Relaxed),
            };
            return;
        }
        match self.tx.try_send(msg) {
            Ok(()) => self.stats.accepted.fetch_add(1, Ordering::Relaxed),
            Err(_) => self.stats.dropped.fetch_add(1, Ordering::Relaxed),
        };
    }

    /// A control message (flush, delete, stop) waits for room in the queue, at most 3 seconds. Only called off the request path.
    fn send_ctl(&self, mut msg: Msg) -> bool {
        let t0 = Instant::now();
        loop {
            match self.tx.try_send(msg) {
                Ok(()) => return true,
                Err(TrySendError::Disconnected(_)) => return false,
                Err(TrySendError::Full(m)) => {
                    if t0.elapsed() > Duration::from_secs(3) {
                        return false;
                    }
                    msg = m;
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    /// Waits until everything queued so far is on disk (the screen reads after this).
    pub fn flush_sync(&self) -> bool {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_ctl(Msg::Flush(tx)) && rx.recv_timeout(Duration::from_secs(5)).is_ok()
    }

    /// Deletes by the writer thread. Returns how many entries were removed.
    pub fn clear(&self, span: Span, now: i64) -> Result<usize, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        if !self.send_ctl(Msg::Clear { span, now, reply: tx }) {
            return Err("the run log writer is not available".to_string());
        }
        rx.recv_timeout(Duration::from_secs(60)).map_err(|_| "the run log did not answer in time".to_string())?
    }

    pub fn dropped(&self) -> u64 {
        self.stats.dropped.load(Ordering::Relaxed)
    }

    pub fn write_errors(&self) -> u64 {
        self.stats.write_errors.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn samples(&self) -> u64 {
        self.stats.samples.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn accepted(&self) -> u64 {
        self.stats.accepted.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn written(&self) -> u64 {
        self.stats.written.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    /// The newest entries first, with the filters (blocking: call it from a blocking task).
    pub fn read(&self, f: &Filter) -> Value {
        self.flush_sync();
        let limit = f.limit.clamp(1, 2000);
        let files = run_files(&self.dir);
        let total: u64 = files.iter().filter_map(|(_, p)| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
        let mut all: Vec<(i64, Value)> = Vec::new();
        let mut early = false;
        for (_, path) in files.iter().rev() {
            let Ok(bytes) = std::fs::read(path) else { continue };
            let text = String::from_utf8_lossy(&bytes);
            for line in text.lines().rev() {
                let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
                let Some(ts) = v.get("ts").and_then(Value::as_i64) else { continue };
                if f.before.is_some_and(|b| ts >= b) || !f.matches(&v) {
                    continue;
                }
                all.push((ts, v));
                if all.len() >= limit + 101 {
                    early = true;
                    break;
                }
            }
            if early || all.len() > limit {
                early = true;
                break;
            }
        }
        all.sort_by_key(|(ts, _)| std::cmp::Reverse(*ts));
        // entries of the same second as the last one shown come along, so a page that starts "before" it loses none
        let mut n = limit.min(all.len());
        while n > 0 && n < all.len() && all[n].0 == all[n - 1].0 {
            n += 1;
        }
        let more = n < all.len() || early;
        let entries: Vec<Value> = all.into_iter().take(n).map(|(_, v)| v).collect();
        json!({
            "enabled": self.is_enabled(),
            "entries": entries,
            "more": more,
            "total_files_bytes": total,
            "dropped": self.dropped(),
            "write_errors": self.write_errors(),
        })
    }
}

impl Drop for Log {
    fn drop(&mut self) {
        let (tx, rx) = mpsc::sync_channel(1);
        let stopped = self.send_ctl(Msg::Stop(tx)) && rx.recv_timeout(Duration::from_secs(3)).is_ok();
        if stopped {
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}

/// What the screen asks for. Filters are exact matches; `model` matches the file name or the catalog id.
#[derive(Clone, Debug, Default)]
pub struct Filter {
    pub limit: usize,
    pub before: Option<i64>,
    pub source: Option<String>,
    pub kind: Option<String>,
    pub model: Option<String>,
    pub outcome: Option<String>,
}

impl Filter {
    fn matches(&self, v: &Value) -> bool {
        let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("");
        self.source.as_deref().is_none_or(|x| x == s("source"))
            && self.kind.as_deref().is_none_or(|x| x == s("kind"))
            && self.outcome.as_deref().is_none_or(|x| x == s("outcome"))
            && self.model.as_deref().is_none_or(|x| x == s("model") || x == s("model_id"))
    }
}

// ------------------------------------------------------------------------------------------------ the writer thread

struct Writer {
    dir: PathBuf,
    stats: Arc<Stats>,
    buf: Vec<(i64, String)>,
    sampler: Sampler,
    last_flush: Instant,
}

impl Writer {
    fn add(&mut self, run: &Run) {
        let machine = self.sampler.get(Instant::now());
        if let Some(line) = build_line(run, &machine) {
            self.buf.push(line);
        }
    }

    /// Appends what is buffered, one append per month file. A failure is counted and the lines are dropped.
    fn flush(&mut self) {
        self.last_flush = Instant::now();
        if self.buf.is_empty() {
            return;
        }
        let lines = std::mem::take(&mut self.buf);
        let mut by_file: BTreeMap<String, (String, u64)> = BTreeMap::new();
        for (ts, line) in &lines {
            let e = by_file.entry(month_file_name(*ts)).or_default();
            e.0.push_str(line);
            e.0.push('\n');
            e.1 += 1;
        }
        if std::fs::create_dir_all(&self.dir).is_err() {
            self.stats.write_errors.fetch_add(lines.len() as u64, Ordering::Relaxed);
            return;
        }
        for (name, (text, n)) in by_file {
            let mut o = std::fs::OpenOptions::new();
            o.create(true).append(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600); // what this person ran and when is for this person
            }
            let r = o.open(self.dir.join(name)).and_then(|mut f| f.write_all(text.as_bytes()));
            match r {
                Ok(()) => self.stats.written.fetch_add(n, Ordering::Relaxed),
                Err(_) => self.stats.write_errors.fetch_add(n, Ordering::Relaxed),
            };
        }
    }
}

fn writer_loop(rx: Receiver<Msg>, dir: PathBuf, stats: Arc<Stats>, hook: Option<Hook>) {
    // the sampler counts its samples into the shared stats
    let sampler = Sampler::new(stats.samples.clone());
    let mut w = Writer { dir, stats, buf: Vec::new(), sampler, last_flush: Instant::now() };
    loop {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(Msg::Run(run)) => {
                if let Some(h) = &hook {
                    h();
                }
                w.add(&run);
            }
            Ok(Msg::Flush(reply)) => {
                w.flush();
                let _ = reply.send(());
            }
            Ok(Msg::Clear { span, now, reply }) => {
                w.flush();
                let _ = reply.send(clear_files(&w.dir, span, now));
            }
            Ok(Msg::Stop(reply)) => {
                w.flush();
                let _ = reply.send(());
                return;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                w.flush();
                return;
            }
        }
        if !w.buf.is_empty() && (w.buf.len() >= 64 || w.last_flush.elapsed() >= Duration::from_secs(2)) {
            w.flush();
        }
    }
}

/// The delete. The three periods remove the entries NEWER than `now` minus the period (the older ones stay); `All` removes every file.
/// A month file left without lines is deleted; a changed one is replaced atomically. Returns the number of entries removed.
fn clear_files(dir: &Path, span: Span, now: i64) -> Result<usize, String> {
    let cutoff = span.seconds().map(|s| now - s);
    let mut removed_total = 0usize;
    for (_, path) in run_files(dir) {
        let bytes = std::fs::read(&path).map_err(|e| format!("could not read a log file: {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        let mut keep: Vec<&str> = Vec::new();
        let mut removed = 0usize;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let remove = match cutoff {
                None => true,
                Some(c) => match serde_json::from_str::<Value>(line).ok().and_then(|v| v.get("ts").and_then(Value::as_i64)) {
                    Some(ts) if plant(2) => ts < c,
                    Some(ts) => ts >= c,
                    None => false,
                },
            };
            if remove {
                removed += 1;
            } else {
                keep.push(line);
            }
        }
        if removed == 0 && cutoff.is_some() {
            continue;
        }
        if keep.is_empty() {
            std::fs::remove_file(&path).map_err(|e| format!("could not delete a log file: {e}"))?;
        } else {
            let mut out = keep.join("\n");
            out.push('\n');
            crate::fsafe::write_atomic_with(&path, out.as_bytes(), true).map_err(|e| format!("could not rewrite a log file: {e}"))?;
        }
        removed_total += removed;
    }
    Ok(removed_total)
}

// ------------------------------------------------------------------------------------------------ the process-wide log

static ENABLED: AtomicBool = AtomicBool::new(false);
static GLOBAL: RwLock<Option<Arc<Log>>> = RwLock::new(None);

/// ONE atomic load: is the log on? Producers ask before they build anything.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn global() -> Option<Arc<Log>> {
    GLOBAL.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Boot: the folder of the files (`<data>/logs`) and the saved setting. Replaces an earlier log (the tests start several).
pub fn init(dir: PathBuf, on: bool) -> Arc<Log> {
    let log = Arc::new(Log::new(dir, on));
    let old = std::mem::replace(&mut *GLOBAL.write().unwrap_or_else(|e| e.into_inner()), Some(log.clone()));
    ENABLED.store(on, Ordering::Relaxed);
    drop(old);
    log
}

/// The switch of the setting `run_log`.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    if let Some(l) = global() {
        l.set_enabled(on);
    }
}

/// Reports a finished run. While the log is off this is one atomic load and nothing else.
pub fn record(run: Run) {
    if !enabled() && !plant(3) {
        return;
    }
    if let Some(l) = global() {
        l.record(run);
    }
}

/// At shutdown: what is queued goes to disk (best effort, a short wait).
pub fn flush_at_exit() {
    if let Some(l) = global() {
        let _ = l.flush_sync();
    }
}

/// The folder of the files inside the data folder.
pub fn dir_of(home: &Path) -> PathBuf {
    home.join("logs")
}

// ------------------------------------------------------------------------------------------------ the report-a-problem lines

/// The last `n` runs as compact lines for a problem report: time, source, kind, engine, processor, tokens, speed, result and error
/// code. No model name, no path.
pub fn report_lines(log: &Log, n: usize) -> Vec<String> {
    let v = log.read(&Filter { limit: n, ..Default::default() });
    let get = |e: &Value, k: &str| e.get(k).and_then(Value::as_str).unwrap_or("-").to_string();
    let numf = |e: &Value, k: &str| match e.get(k) {
        Some(x) if x.is_u64() => x.as_u64().unwrap_or(0).to_string(),
        Some(x) if x.is_f64() => format!("{:.1}", x.as_f64().unwrap_or(0.0)),
        _ => "-".to_string(),
    };
    v["entries"]
        .as_array()
        .map(|a| {
            a.iter()
                .take(n)
                .map(|e| {
                    let ts = e.get("ts").and_then(Value::as_i64).unwrap_or(0);
                    let when = crate::ollama::rfc3339(ts.max(0), 0);
                    let code = get(e, "error_code");
                    format!(
                        "{} {} {} {} {} in={} out={} tps={} {}{}",
                        &when[..19],
                        get(e, "source"),
                        get(e, "kind"),
                        get(e, "engine"),
                        get(e, "processor"),
                        numf(e, "prompt_tokens"),
                        numf(e, "output_tokens"),
                        numf(e, "tps"),
                        get(e, "outcome"),
                        if code == "-" || code.is_empty() { String::new() } else { format!(" {code}") }
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The lines the report carries: none unless the user ticked the box (`include`).
pub fn report_lines_if(include: bool, log: &Log, n: usize) -> Vec<String> {
    if !include && !plant(5) {
        return Vec::new();
    }
    report_lines(log, n)
}

/// `report_lines_if` for the global log, off the async threads.
pub async fn report_lines_global(include: bool, n: usize) -> Vec<String> {
    if !include && !plant(5) {
        return Vec::new();
    }
    let Some(log) = global() else { return Vec::new() };
    tokio::task::spawn_blocking(move || report_lines_if(include, &log, n)).await.unwrap_or_default()
}

// ------------------------------------------------------------------------------------------------ routes

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/runlog", get(get_runlog)).route("/runlog/clear", post(clear_runlog))
}

/// The log belongs to the person at this computer: a request that came through the network gate is refused (the gate refuses it too).
fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) {
        return Err((StatusCode::FORBIDDEN, coded("err_runlog_owner", &[], "The run log can only be used on the computer that runs Buriti.")));
    }
    Ok(())
}

fn bad_limit() -> ApiErr {
    (StatusCode::BAD_REQUEST, coded("err_runlog_limit", &[], "Invalid paging: `limit` is a whole number from 1 to 2000 and `before` a whole number of seconds."))
}

fn parse_filter(q: &std::collections::HashMap<String, String>) -> Result<Filter, ApiErr> {
    let limit = match q.get("limit") {
        None => 200,
        Some(s) => match s.trim().parse::<usize>() {
            Ok(n) if (1..=2000).contains(&n) => n,
            _ => return Err(bad_limit()),
        },
    };
    let before = match q.get("before").filter(|s| !s.trim().is_empty()) {
        None => None,
        Some(s) => Some(s.trim().parse::<i64>().map_err(|_| bad_limit())?),
    };
    let opt = |k: &str| q.get(k).map(|s| s.chars().take(200).collect::<String>()).filter(|s| !s.is_empty());
    Ok(Filter { limit, before, source: opt("source"), kind: opt("kind"), model: opt("model"), outcome: opt("outcome") })
}

async fn get_runlog(headers: HeaderMap, Query(q): Query<std::collections::HashMap<String, String>>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let f = parse_filter(&q)?;
    let Some(log) = global() else {
        return Ok(Json(json!({ "enabled": enabled(), "entries": [], "more": false, "total_files_bytes": 0, "dropped": 0, "write_errors": 0 })));
    };
    let v = tokio::task::spawn_blocking(move || log.read(&f)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(v))
}

async fn clear_runlog(headers: HeaderMap, Json(body): Json<Value>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let Some(span) = body.get("range").and_then(Value::as_str).and_then(Span::parse) else {
        return Err((StatusCode::BAD_REQUEST, coded("err_runlog_range", &[], "Choose what to delete: the last 24 hours, the last week, the last month or all of the history.")));
    };
    let Some(log) = global() else { return Ok(Json(json!({ "removed": 0 }))) };
    let now = crate::devpanel::now_secs();
    let removed = tokio::task::spawn_blocking(move || log.clear(span, now))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(json!({ "removed": removed })))
}
