//! `GET /metrics`: numbers about the use of this program, in the text format that Prometheus and the programs like it read (a70, ROADMAP 134).
//! Format: <https://prometheus.io/docs/instrumenting/exposition_formats/>, version 0.0.4 (read on 2026-12-28).
//!
//! - Same door as `/v1`: the API key and a loopback `Host` (`openai::guard`), and never from the network (`lan::ROUTE_CLASSES`). A monitoring
//!   program sends the key as `Authorization: Bearer <key>`.
//! - Counts only: no text, no name of a file, no path. A label has one of a few fixed words; the model is its catalog id, and a model that is
//!   not in the catalog is `custom`, because the name of its file was chosen by the person.
//! - The numbers start at zero when the program starts and live in memory only.
//!
//! Test-only planted defects (`BURITI_PLANT_A70_API=<n>`; 10 and up are in `v1_files.rs`): 1 the route answers without the key, 2 the network gate
//! lets it pass, 3 the label of a model is the name of its file, 4 the last bucket of a histogram leaves out the values above every bound,
//! 5 a request that got its first word still counts as waiting, 6 the time of an answer counts the first token as generated.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, MutexGuard,
    },
    time::Instant,
};

use axum::{
    extract::{Request, State},
    http::header,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};

use crate::{runlog, server::Shared};

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A70_API").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

pub fn router(state: Shared) -> Router<Shared> {
    let r = Router::new().route("/metrics", get(handler));
    if plant(1) {
        return r;
    }
    r.layer(middleware::from_fn_with_state(state, crate::openai::guard))
}

// ------------------------------------------------------------------------------------------------ what is counted

/// Upper bounds in seconds. A model read from a slow disk or a long prompt on a small computer takes minutes, so they go far.
const FIRST_WORD: [f64; 12] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];
const WHOLE_ANSWER: [f64; 12] = [0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0];

struct Hist {
    bounds: &'static [f64; 12],
    /// values up to each bound (not cumulative)
    n: [u64; 12],
    count: u64,
    sum: f64,
}

impl Hist {
    const fn new(bounds: &'static [f64; 12]) -> Hist {
        Hist { bounds, n: [0; 12], count: 0, sum: 0.0 }
    }

    fn add(&mut self, v: f64) {
        self.count += 1;
        self.sum += v;
        if let Some(i) = self.bounds.iter().position(|b| v <= *b) {
            self.n[i] += 1;
        }
    }

    fn write(&self, out: &mut String, name: &str, help: &str) {
        head(out, name, "histogram", help);
        let mut total = 0;
        for (b, n) in self.bounds.iter().zip(self.n) {
            total += n;
            let _ = writeln!(out, "{name}_bucket{{le=\"{b}\"}} {total}");
        }
        let all = if plant(4) { total } else { self.count };
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {all}\n{name}_sum {}\n{name}_count {}", self.sum, self.count);
    }
}

struct Counts {
    /// (door, class of the status)
    http: BTreeMap<(&'static str, &'static str), u64>,
    /// by result: `ok`, `cancelled`, `error`
    answers: BTreeMap<&'static str, u64>,
    prompt: u64,
    cached: u64,
    output: u64,
    /// tokens after the first one of each answer, and the seconds they took
    timed_tokens: u64,
    timed_seconds: f64,
    last_tps: f64,
    first: Hist,
    whole: Hist,
}

impl Counts {
    const fn new() -> Counts {
        Counts { http: BTreeMap::new(), answers: BTreeMap::new(), prompt: 0, cached: 0, output: 0, timed_tokens: 0, timed_seconds: 0.0, last_tps: 0.0, first: Hist::new(&FIRST_WORD), whole: Hist::new(&WHOLE_ANSWER) }
    }

    fn answer(&mut self, a: &Answer) {
        *self.answers.entry(a.outcome).or_default() += 1;
        self.prompt += a.prompt;
        self.cached += a.cached.min(a.prompt);
        self.output += a.output;
        if let Some(tps) = a.tps.filter(|t| t.is_finite() && *t > 0.0) {
            // the speed is measured from the first token to the last one, so the first is not in it
            let n = if plant(6) { a.output } else { a.output.saturating_sub(1) };
            self.timed_tokens += n;
            self.timed_seconds += a.output.saturating_sub(1) as f64 / tps;
            self.last_tps = tps;
        }
        if let Some(ms) = a.first_ms {
            self.first.add(ms as f64 / 1000.0);
        }
        self.whole.add(a.total_ms as f64 / 1000.0);
    }
}

static COUNTS: Mutex<Counts> = Mutex::new(Counts::new());

fn counts() -> MutexGuard<'static, Counts> {
    COUNTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// One answer of the chat or completion engine that ended (`idle::Held`).
pub struct Answer {
    /// `ok`, `cancelled` or `error`
    pub outcome: &'static str,
    pub prompt: u64,
    /// prompt tokens that did not have to be read again
    pub cached: u64,
    pub output: u64,
    pub tps: Option<f64>,
    pub first_ms: Option<u64>,
    pub total_ms: u64,
}

pub fn answer(a: &Answer) {
    counts().answer(a);
}

static WAITING: AtomicUsize = AtomicUsize::new(0);

/// A request that has no word of its answer yet: in the queue, loading the model or reading the prompt. Counted until it is dropped.
pub struct Waiting(());

pub fn waiting() -> Waiting {
    WAITING.fetch_add(1, Ordering::SeqCst);
    Waiting(())
}

impl Drop for Waiting {
    fn drop(&mut self) {
        WAITING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The door of a request as a fixed word; `None` = not a request to a model or to the API (the page, its settings).
fn door(path: &str) -> Option<&'static str> {
    let Some(rest) = path.strip_prefix("/v1/") else {
        return match path {
            "/api/chat" => Some("chat"),
            "/api/generate" => Some("ollama_generate"),
            "/api/embed" | "/api/embeddings" => Some("ollama_embed"),
            _ => None,
        };
    };
    if rest == "chat/completions" {
        return Some("v1_chat_completions");
    }
    const DOORS: [(&str, &str); 11] = [
        ("completions", "v1_completions"),
        ("responses", "v1_responses"),
        ("messages", "v1_messages"),
        ("embeddings", "v1_embeddings"),
        ("rerank", "v1_rerank"),
        ("audio", "v1_audio"),
        ("images", "v1_images"),
        ("videos", "v1_videos"),
        ("files", "v1_files"),
        ("models", "v1_models"),
        ("systemone", "v1_systemone"),
    ];
    let first = rest.split('/').next().unwrap_or("");
    Some(DOORS.iter().find(|(p, _)| *p == first).map_or("v1_other", |(_, w)| *w))
}

fn status_class(status: u16) -> &'static str {
    match status / 100 {
        2 => "2xx",
        3 => "3xx",
        4 => "4xx",
        5 => "5xx",
        _ => "1xx",
    }
}

/// The middleware that counts the requests (`server::router_with`). A streamed answer counts when it begins.
pub async fn layer(req: Request, next: Next) -> Response {
    let Some(door) = door(req.uri().path()) else { return next.run(req).await };
    let r = next.run(req).await;
    *counts().http.entry((door, status_class(r.status().as_u16()))).or_default() += 1;
    r
}

// ------------------------------------------------------------------------------------------------ the answer

/// What is read at the moment of the request.
#[derive(Default)]
struct Now {
    /// (catalog id or `custom`, engine)
    models: BTreeSet<(String, &'static str)>,
    /// how many are in memory (two `custom` ones share one label)
    loaded: usize,
    in_progress: usize,
    waiting: usize,
    /// bytes: this program, available, total
    memory: Option<(u64, u64, u64)>,
}

/// The catalog id of a model, or `custom`.
fn model_label(name: &str) -> String {
    if plant(3) {
        return name.to_string();
    }
    let id = runlog::catalog_id(name);
    if id.is_empty() { "custom".into() } else { id.into() }
}

/// The memory of the computer now (the sampler of the run log: at most one reading every 3 seconds, off the async threads).
fn memory() -> (u64, u64, u64) {
    static SAMPLER: Mutex<Option<runlog::Sampler>> = Mutex::new(None);
    let mut s = SAMPLER.lock().unwrap_or_else(|e| e.into_inner());
    let m = s.get_or_insert_with(|| runlog::Sampler::new(Default::default())).get(Instant::now());
    let mb = |v: u64| v * 1_048_576;
    (mb(m.app_rss_mb), mb(m.ram_free_mb), mb(m.ram_total_mb))
}

async fn now(st: &Shared) -> Now {
    let mut n = Now { in_progress: crate::idle::requests_in_progress(), waiting: WAITING.load(Ordering::SeqCst), ..Now::default() };
    let engine = crate::server::active(st).await;
    let id = crate::openai::model_id(&*st.settings.read().await);
    if !id.is_empty() && engine.status().await.state == "ready" {
        n.models.insert((model_label(&id), runlog::engine_word(engine.name())));
        n.loaded += 1;
    }
    for x in crate::resident::loaded(st).await {
        n.models.insert((model_label(&x.model), runlog::engine_word(x.engine)));
        n.loaded += 1;
    }
    n.memory = tokio::task::spawn_blocking(memory).await.ok();
    n
}

fn head(out: &mut String, name: &str, kind: &str, help: &str) {
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
}

fn one(out: &mut String, name: &str, kind: &str, help: &str, v: impl std::fmt::Display) {
    head(out, name, kind, help);
    let _ = writeln!(out, "{name} {v}");
}

/// A label value with the three characters that the format escapes.
fn label(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn render(c: &Counts, n: &Now) -> String {
    let mut o = String::with_capacity(6 * 1024);
    head(&mut o, "buriti_build_info", "gauge", "Version of Buriti.");
    let _ = writeln!(o, "buriti_build_info{{version=\"{}\"}} 1", env!("CARGO_PKG_VERSION"));

    head(&mut o, "buriti_http_requests_total", "counter", "Requests by door and class of the HTTP status; a streamed answer counts when it begins.");
    for ((door, status), v) in &c.http {
        let _ = writeln!(o, "buriti_http_requests_total{{door=\"{door}\",status=\"{status}\"}} {v}");
    }
    head(&mut o, "buriti_answers_total", "counter", "Chat and completion answers that ended, by result.");
    for result in runlog::OUTCOMES {
        let _ = writeln!(o, "buriti_answers_total{{result=\"{result}\"}} {}", c.answers.get(result).copied().unwrap_or(0));
    }
    one(&mut o, "buriti_prompt_tokens_total", "counter", "Prompt tokens of the answers, the reused ones included.", c.prompt);
    one(&mut o, "buriti_prompt_tokens_cached_total", "counter", "Prompt tokens reused from an earlier request instead of read again.", c.cached);
    one(&mut o, "buriti_output_tokens_total", "counter", "Tokens written by the models.", c.output);
    one(&mut o, "buriti_generation_tokens_total", "counter", "Tokens after the first one of each answer; divide its rate by the rate of buriti_generation_seconds_total for the speed.", c.timed_tokens);
    one(&mut o, "buriti_generation_seconds_total", "counter", "Seconds from the first to the last token of the answers.", c.timed_seconds);
    one(&mut o, "buriti_last_answer_tokens_per_second", "gauge", "Speed of the last answer that was long enough to measure (0 = none yet).", c.last_tps);
    c.first.write(&mut o, "buriti_time_to_first_word_seconds", "From the request to the first word, with the queue, the loading of the model and the reading of the prompt.");
    c.whole.write(&mut o, "buriti_answer_duration_seconds", "From the request to the end of the answer.");

    one(&mut o, "buriti_requests_in_progress", "gauge", "Requests that hold an engine now.", n.in_progress);
    one(&mut o, "buriti_requests_waiting", "gauge", "Chat and completion requests with no word of the answer yet: in the queue, loading the model or reading the prompt.", n.waiting);
    one(&mut o, "buriti_models_loaded", "gauge", "Chat models in memory.", n.loaded);
    head(&mut o, "buriti_model_info", "gauge", "The models in memory: catalog id, or custom for a model that is not in the catalog.");
    for (id, engine) in &n.models {
        let _ = writeln!(o, "buriti_model_info{{model=\"{}\",engine=\"{engine}\"}} 1", label(id));
    }
    if let Some((app, free, total)) = n.memory {
        one(&mut o, "process_resident_memory_bytes", "gauge", "Memory of the Buriti process; llama.cpp runs in a process of its own and is not in it.", app);
        one(&mut o, "buriti_memory_available_bytes", "gauge", "Memory of the computer that is free to use.", free);
        one(&mut o, "buriti_memory_total_bytes", "gauge", "Memory of the computer.", total);
    }
    o
}

async fn handler(State(st): State<Shared>) -> Response {
    let n = now(&st).await;
    let text = render(&counts(), &n);
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], text).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(prompt: u64, cached: u64, output: u64, tps: Option<f64>, first_ms: Option<u64>, total_ms: u64) -> Answer {
        Answer { outcome: "ok", prompt, cached, output, tps, first_ms, total_ms }
    }

    fn value(text: &str, series: &str) -> f64 {
        let l = text.lines().find(|l| l.strip_prefix(series).is_some_and(|r| r.starts_with(' '))).unwrap_or_else(|| panic!("{series} is not in\n{text}"));
        l.rsplit(' ').next().unwrap().parse().unwrap()
    }

    /// The rules of the format: HELP and TYPE once and before the samples, no line without a number, a line feed at the end, no series twice.
    fn check_format(text: &str) {
        assert!(text.ends_with('\n') && !text.contains('\r'));
        let mut kinds: BTreeMap<String, String> = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for l in text.lines() {
            if let Some(r) = l.strip_prefix("# TYPE ") {
                let (n, k) = r.split_once(' ').unwrap();
                assert!(["counter", "gauge", "histogram"].contains(&k), "{l}");
                assert!(kinds.insert(n.into(), k.into()).is_none(), "TYPE twice: {n}");
                assert!(k != "counter" || n.ends_with("_total"), "{n}");
                continue;
            }
            if l.starts_with("# HELP ") {
                continue;
            }
            let (series, v) = l.rsplit_once(' ').unwrap();
            assert!(v.parse::<f64>().is_ok(), "{l}");
            assert!(seen.insert(series.to_string()), "twice: {series}");
            let name = series.split('{').next().unwrap();
            let base = ["_bucket", "_sum", "_count"].iter().find_map(|s| name.strip_suffix(*s)).filter(|b| kinds.get(*b).is_some_and(|k| k == "histogram")).unwrap_or(name);
            assert!(kinds.contains_key(base), "a sample before its TYPE: {l}");
        }
    }

    #[test]
    fn a70_api_metrics_add_up() {
        let mut c = Counts::new();
        c.answer(&a(100, 60, 21, Some(10.0), Some(400), 2_400));
        c.answer(&a(50, 0, 11, Some(5.0), Some(400_000), 402_000)); // the first word came after the last bound
        c.answer(&Answer { outcome: "cancelled", ..a(10, 0, 0, None, None, 20) });
        c.http.insert(("v1_messages", "2xx"), 3);
        let t = render(&c, &Now::default());
        check_format(&t);
        for (s, v) in [
            ("buriti_answers_total{result=\"ok\"}", 2.0),
            ("buriti_answers_total{result=\"cancelled\"}", 1.0),
            ("buriti_answers_total{result=\"error\"}", 0.0),
            ("buriti_prompt_tokens_total", 160.0),
            ("buriti_prompt_tokens_cached_total", 60.0),
            ("buriti_output_tokens_total", 32.0),
            ("buriti_generation_tokens_total", 30.0),
            ("buriti_generation_seconds_total", 4.0),
            ("buriti_last_answer_tokens_per_second", 5.0),
            ("buriti_http_requests_total{door=\"v1_messages\",status=\"2xx\"}", 3.0),
            ("buriti_time_to_first_word_seconds_bucket{le=\"0.25\"}", 0.0),
            ("buriti_time_to_first_word_seconds_bucket{le=\"0.5\"}", 1.0),
            ("buriti_time_to_first_word_seconds_bucket{le=\"300\"}", 1.0),
            ("buriti_time_to_first_word_seconds_bucket{le=\"+Inf\"}", 2.0),
            ("buriti_time_to_first_word_seconds_count", 2.0),
            ("buriti_answer_duration_seconds_count", 3.0),
        ] {
            assert_eq!(value(&t, s), v, "{s}");
        }
    }

    #[test]
    fn a70_api_metrics_name_a_model_only_by_its_catalog_id() {
        let known = &crate::catalog::CATALOG[0];
        assert_eq!(model_label(known.file), known.id);
        for private in ["my-private-model.gguf", "C:\\models\\ana.gguf", ""] {
            assert_eq!(model_label(private), "custom");
        }
        let n = Now { models: [("custom".to_string(), "own")].into(), loaded: 2, memory: Some((1, 2, 3)), ..Now::default() };
        let t = render(&Counts::new(), &n);
        check_format(&t);
        assert_eq!(value(&t, "buriti_models_loaded"), 2.0);
        assert_eq!(value(&t, "buriti_model_info{model=\"custom\",engine=\"own\"}"), 1.0);
        assert_eq!(value(&t, "process_resident_memory_bytes"), 1.0);
        assert_eq!(label("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }

    #[test]
    fn a70_api_metrics_doors_are_fixed_words() {
        assert_eq!(door("/v1/chat/completions"), Some("v1_chat_completions"));
        assert_eq!(door("/v1/messages/count_tokens"), Some("v1_messages"));
        assert_eq!(door("/v1/files/file-0123/content"), Some("v1_files"));
        assert_eq!(door("/v1/secret-name/x"), Some("v1_other"));
        assert_eq!(door("/api/chat"), Some("chat"));
        for p in ["/", "/metrics", "/api/chats/0123456789abcdef", "/api/settings", "/v1"] {
            assert_eq!(door(p), None, "{p}");
        }
        assert_eq!([status_class(200), status_class(304), status_class(404), status_class(502)], ["2xx", "3xx", "4xx", "5xx"]);
    }
}

#[cfg(test)]
#[path = "metrics_files_http_tests.rs"]
mod http_tests;
