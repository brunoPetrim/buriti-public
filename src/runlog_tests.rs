//! Tests of the run log (A36-RUNLOG, `src/runlog.rs`; spec in `docs/specs/run-log.md`). No real model: fake engines and fake streams.
//!
//! Planted defects (`BURITI_PLANT_A36_RUNLOG=<n>`): 1 `record` blocks on a full queue, 2 `clear` removes the OLDER side, 3 a run is written
//! while the log is off, 4 a path survives in `model`, 5 `include_runlog` is ignored (the log is in every report), 6 the sampler runs per run.
//! Every test that touches the process-wide log (`init`, `set_enabled`, `record`) takes `lock()`: the global is one per process.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    body::Bytes,
    http::{HeaderMap, HeaderValue},
};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    runlog::{
        ctx_of, current, dir_of, enabled, global, init, record, report_lines_if, scope_layer, set_enabled, Hook, Log, Pending, Run, Sampler, Span, ENTRY_KEYS,
    },
    runlog::Filter,
    server::{router, AppState, Engines},
};

static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// 2026-12-01T00:00:00Z
const DEC1: i64 = 1_796_083_200;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-runlog-{tag}-{}-{}", std::process::id(), HistoryStore::new_id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    v.sort();
    v
}

fn read_lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path).unwrap().lines().map(str::to_string).collect()
}

fn run_at(ts: i64, model: &str) -> Run {
    let mut r = Run::new("text");
    r.ts = ts;
    r.model = model.to_string();
    r.engine = "own".to_string();
    r.processor = "cpu".to_string();
    r.prompt_tokens = Some(10);
    r.output_tokens = Some(20);
    r.first_ms = Some(100);
    r.tps = Some(12.34);
    r.total_ms = Some(2000);
    r.ctx = Some(2048);
    r
}

fn all(limit: usize) -> Filter {
    Filter { limit, ..Default::default() }
}

fn models_in(log: &Log) -> Vec<String> {
    let v = log.read(&all(2000));
    let mut m: Vec<String> = v["entries"].as_array().unwrap().iter().map(|e| e["model"].as_str().unwrap().to_string()).collect();
    m.sort();
    m
}

fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in pairs {
        h.insert(*k, HeaderValue::from_static(*v));
    }
    h
}

// ------------------------------------------------------------------------------------------------ the log

#[test]
fn a_disabled_log_writes_nothing_and_queues_nothing() {
    let dir = tmp("off");
    let log = Log::new(dir.clone(), false);
    for i in 0..10 {
        log.record(run_at(DEC1 + i, "m.gguf"));
    }
    assert!(log.flush_sync());
    assert_eq!(log.accepted(), 0, "no message was queued while the log is off");
    assert_eq!(log.written(), 0);
    assert!(!dir.exists() || names(&dir).is_empty(), "no file: {:?}", names(&dir));
}

#[test]
fn lines_are_valid_json_with_exactly_the_allowed_keys_in_order_in_the_month_of_their_time() {
    let dir = tmp("on");
    let log = Log::new(dir.clone(), true);
    assert!(crate::ollama::rfc3339(DEC1, 0).starts_with("2026-12-01"), "the constant is the first of December");
    let nov = DEC1 - 43_200;
    log.record(run_at(nov, "a.gguf"));
    log.record(run_at(DEC1 + 10, "b.gguf"));
    let mut img = Run::new("image");
    img.ts = DEC1 + 20;
    img.model = "sd-turbo".to_string();
    img.model_id = "sd-turbo".to_string();
    img.engine = "own".to_string();
    img.extra = vec![("steps", 4.0), ("width", 512.0), ("height", 512.0), ("prompt_text", 1.0)];
    log.record(img);
    assert!(log.flush_sync());
    assert_eq!(names(&dir), vec!["runs-2026-11.jsonl".to_string(), "runs-2026-12.jsonl".to_string()], "one file per month, by the time of the run");
    let dec = read_lines(&dir.join("runs-2026-12.jsonl"));
    let novl = read_lines(&dir.join("runs-2026-11.jsonl"));
    assert_eq!((dec.len(), novl.len()), (2, 1));
    for line in dec.iter().chain(novl.iter()) {
        let v: Value = serde_json::from_str(line).expect("a valid JSON line");
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        keys.sort();
        let mut want = ENTRY_KEYS.to_vec();
        want.sort();
        assert_eq!(keys, want, "exactly the allowed keys");
        let mut at = 0;
        for k in ENTRY_KEYS {
            let p = line.find(&format!("\"{k}\":")).unwrap_or_else(|| panic!("key {k} missing in {line}"));
            assert!(p >= at, "key {k} is out of order in {line}");
            at = p;
        }
        let mut mk: Vec<&str> = v["machine"].as_object().unwrap().keys().map(|k| k.as_str()).collect();
        mk.sort();
        assert_eq!(mk, vec!["app_rss_mb", "cpu_load_pct", "cpu_mhz", "on_battery", "ram_free_mb", "ram_total_mb", "ram_used_mb", "swap_used_mb"]);
        assert!(!line.contains('\n'));
    }
    let b: Value = serde_json::from_str(&dec[0]).unwrap();
    assert_eq!((b["source"].as_str(), b["kind"].as_str(), b["outcome"].as_str(), b["engine"].as_str()), (Some("chat"), Some("text"), Some("ok"), Some("own")));
    assert_eq!((b["prompt_tokens"].as_u64(), b["output_tokens"].as_u64(), b["first_ms"].as_u64(), b["total_ms"].as_u64(), b["ctx"].as_u64()), (Some(10), Some(20), Some(100), Some(2000), Some(2048)));
    assert_eq!(b["tps"].as_f64(), Some(12.3), "speed with one decimal");
    let i: Value = serde_json::from_str(&dec[1]).unwrap();
    assert_eq!(i["extra"], json!({ "steps": 4, "width": 512, "height": 512 }), "only the numbers of the kind, the unknown key is dropped");
    assert_eq!(i["model_id"], "sd-turbo");

    // newest first, filters, paging
    let v = log.read(&all(10));
    let ts: Vec<i64> = v["entries"].as_array().unwrap().iter().map(|e| e["ts"].as_i64().unwrap()).collect();
    assert_eq!(ts, vec![DEC1 + 20, DEC1 + 10, nov]);
    assert_eq!(v["more"], false);
    assert_eq!(v["enabled"], true);
    assert!(v["total_files_bytes"].as_u64().unwrap() > 0);
    let count = |f: Filter| log.read(&f)["entries"].as_array().unwrap().len();
    assert_eq!(count(Filter { source: Some("code".into()), ..all(10) }), 0);
    assert_eq!(count(Filter { source: Some("chat".into()), ..all(10) }), 3);
    assert_eq!(count(Filter { kind: Some("image".into()), ..all(10) }), 1);
    assert_eq!(count(Filter { model: Some("b.gguf".into()), ..all(10) }), 1);
    assert_eq!(count(Filter { model: Some("sd-turbo".into()), ..all(10) }), 1, "the catalog id matches too");
    assert_eq!(count(Filter { outcome: Some("error".into()), ..all(10) }), 0);
    assert_eq!(count(Filter { before: Some(DEC1 + 20), ..all(10) }), 2, "`before` pages backwards");
    let page = log.read(&all(1));
    assert_eq!(page["entries"].as_array().unwrap().len(), 1);
    assert_eq!(page["more"], true);
}

#[test]
fn a_page_does_not_split_a_second() {
    let dir = tmp("ties");
    let log = Log::new(dir, true);
    for m in ["x1", "x2", "x3"] {
        log.record(run_at(DEC1 + 5, m));
    }
    log.record(run_at(DEC1 + 4, "x0"));
    let page = log.read(&all(1));
    assert_eq!(page["entries"].as_array().unwrap().len(), 3, "the three runs of the same second come together: the next page loses none");
    assert_eq!(page["more"], true);
}

#[test]
fn a_full_queue_drops_and_counts_and_never_blocks_the_caller() {
    let dir = tmp("full");
    let hook: Hook = Arc::new(|| std::thread::sleep(Duration::from_millis(40)));
    let log = Log::with(dir, true, 4, Some(hook));
    let t0 = Instant::now();
    let mut sent = 0u64;
    for i in 0..300 {
        log.record(run_at(DEC1 + i, "m.gguf"));
        sent += 1;
        if t0.elapsed() > Duration::from_secs(2) {
            break;
        }
    }
    let took = t0.elapsed();
    assert!(took < Duration::from_millis(500), "record waited for the writer: {took:?} for {sent} runs");
    assert!(log.dropped() > 0, "a full queue drops runs and counts them");
    assert_eq!(log.accepted() + log.dropped(), sent, "every run is either queued or counted as dropped");
}

#[test]
fn a_write_error_is_counted_and_the_program_goes_on() {
    let dir = tmp("werr");
    // the "folder" of the log is a file: nothing can be created inside it
    std::fs::write(&dir, b"not a folder").unwrap();
    let log = Log::new(dir.clone(), true);
    log.record(run_at(DEC1, "m.gguf"));
    assert!(log.flush_sync());
    assert_eq!(log.write_errors(), 1);
    assert_eq!(log.written(), 0);
    let v = log.read(&all(10));
    assert_eq!(v["entries"].as_array().unwrap().len(), 0);
    assert_eq!(v["write_errors"], 1);
    let _ = std::fs::remove_file(&dir);
}

#[test]
fn the_machine_sample_is_taken_by_the_writer_and_reused_for_three_seconds() {
    let count = Arc::new(AtomicU64::new(0));
    let mut s = Sampler::new(count.clone());
    let t = Instant::now();
    let first = s.get(t);
    let _ = s.get(t + Duration::from_millis(900));
    let _ = s.get(t + Duration::from_millis(2900));
    assert_eq!(count.load(Ordering::Relaxed), 1, "a burst inside three seconds costs one sample");
    let _ = s.get(t + Duration::from_millis(3100));
    assert_eq!(count.load(Ordering::Relaxed), 2, "after three seconds a new sample");
    assert!(first.ram_total_mb > 0 && first.ram_free_mb <= first.ram_total_mb, "{first:?}");

    // never on the request path: while the writer is still busy with its hook, nothing was sampled
    let dir = tmp("sampler");
    let hook: Hook = Arc::new(|| std::thread::sleep(Duration::from_millis(300)));
    let log = Log::with(dir, true, 16, Some(hook));
    log.record(run_at(DEC1, "m.gguf"));
    assert_eq!(log.samples(), 0, "the request path took no sample");
    assert!(log.flush_sync());
    assert_eq!(log.samples(), 1);
    // a burst through the whole writer: one sample (two if the machine stalled for three seconds)
    let dir = tmp("sampler2");
    let log = Log::new(dir, true);
    for i in 0..25 {
        log.record(run_at(DEC1 + i, "m.gguf"));
    }
    assert!(log.flush_sync());
    assert!(log.samples() <= 2, "{} samples for one burst", log.samples());
}

#[test]
fn clear_removes_the_newer_side_for_the_periods_and_everything_for_all() {
    let now = DEC1 + 20 * 86_400;
    let case = |span: &str| {
        let dir = tmp(&format!("clear-{span}"));
        let log = Log::new(dir.clone(), true);
        for (age, m) in [(3_600, "a"), (3 * 86_400, "b"), (10 * 86_400, "c"), (40 * 86_400, "d")] {
            log.record(run_at(now - age, m));
        }
        assert!(log.flush_sync());
        let removed = log.clear(Span::parse(span).unwrap(), now).unwrap();
        let left = models_in(&log);
        let files = names(&dir);
        assert!(files.iter().all(|f| !f.ends_with(".tmp")), "no temporary file is left: {files:?}");
        (removed, left, files)
    };
    let (n, left, files) = case("24h");
    assert_eq!((n, left), (1, vec!["b".to_string(), "c".to_string(), "d".to_string()]), "the last 24 hours: the newest goes, the older stay");
    assert_eq!(files, vec!["runs-2026-11.jsonl".to_string(), "runs-2026-12.jsonl".to_string()]);
    let (n, left, _) = case("week");
    assert_eq!((n, left), (2, vec!["c".to_string(), "d".to_string()]));
    let (n, left, files) = case("month");
    assert_eq!((n, left), (3, vec!["d".to_string()]));
    assert_eq!(files, vec!["runs-2026-11.jsonl".to_string()], "a month file left empty is deleted");
    let (n, left, files) = case("all");
    assert_eq!((n, left.len()), (4, 0));
    assert!(files.is_empty(), "all history: the files are gone: {files:?}");
    assert!(Span::parse("year").is_none() && Span::parse("").is_none() && Span::parse("24H").is_none());
}

#[test]
fn hostile_strings_do_not_reach_the_file_and_the_report_needs_the_box() {
    let dir = tmp("privacy");
    let log = Log::new(dir.clone(), true);
    // the sample paths are built at run time: the export scanner refuses local-path look-alikes in any exported file
    let win = ["C:", "Users", "maria", "Documents", "mymodel-7b.gguf"].join("\\");
    let mut r = run_at(DEC1, &win);
    r.model_id = "../../etc/passwd".to_string();
    r.engine = "evil-engine".to_string();
    r.processor = ["", "home", "maria", "secret-gpu"].join("/");
    r.error_code = "Error: could not open C:\\secret\\file for maria@example.com".to_string();
    r.source = "../x";
    r.route = "<script>";
    r.kind = "image";
    r.extra = vec![("steps", 4.0), ("prompt", 99.0), ("steps_bad", f64::NAN), ("width", -5.0)];
    log.record(r);
    // a prompt-like text as the model name, and a token
    log.record(run_at(DEC1 + 1, &"Please summarise my private contract with ACME Corp ".repeat(50)));
    log.record(run_at(DEC1 + 2, "tok-0123456789abcdef0123456789abcdef0123"));
    assert!(log.flush_sync());
    let text = std::fs::read_to_string(dir.join("runs-2026-12.jsonl")).unwrap();
    for bad in ["maria", "Users", "Documents", "passwd", "evil-engine", "example.com", "0123456789abcdef0123456789abcdef0123", "<script>"] {
        assert!(!text.contains(bad), "{bad} reached the file: {text}");
    }
    let lines: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[0]["model"], "mymodel-7b.gguf", "a path is cut to the name");
    assert_eq!(lines[0]["model_id"], "");
    assert_eq!(lines[0]["engine"], "other");
    assert_eq!(lines[0]["processor"], "secret-gpu");
    assert_eq!(lines[0]["source"], "chat");
    assert_eq!(lines[0]["route"], "chat");
    assert_eq!(lines[0]["error_code"], "", "free text never becomes an error code");
    assert_eq!(lines[0]["extra"], json!({ "steps": 4 }), "numbers of the kind only");
    assert!(lines[1]["model"].as_str().unwrap().chars().count() <= 120);

    // the report: without the box nothing of the log is in it
    assert!(report_lines_if(false, &log, 20).is_empty(), "no box, no lines");
    let with = report_lines_if(true, &log, 20);
    assert_eq!(with.len(), 3);
    for l in &with {
        assert!(!l.contains("mymodel") && !l.contains("maria") && !l.contains("tok-"), "a model name or a path in a report line: {l}");
    }
    assert!(with[2].contains("chat image other secret-gpu in=10 out=20 tps=12.3 ok"), "{}", with[2]);
    let sys = crate::report::Sys::default();
    let p = crate::report::Private::default();
    let ev = [crate::report::Event { kind: "error".into(), msg: "x".into(), ..Default::default() }];
    let plain = crate::report::prepare(&ev, &sys, &p);
    let none = crate::report::append_runs(crate::report::prepare(&ev, &sys, &p), &[], &p);
    assert_eq!(plain.blocks, none.blocks, "no lines, no change");
    let lines = vec![format!("2026-12-01T00:00:00 chat text own cpu in=1 out=2 tps=3.0 ok {}", ["C:", "Users", "maria", "x.gguf"].join("\\"))];
    let added = crate::report::append_runs(crate::report::prepare(&ev, &sys, &p), &lines, &p);
    assert!(added.blocks.events.contains("Last runs (no content):") && !added.blocks.events.contains("maria"), "{}", added.blocks.events);
}

// ------------------------------------------------------------------------------------------------ the source of a run

#[test]
fn the_source_and_the_route_come_from_the_path_and_the_headers() {
    let tok = ("x-buriti-token", "t");
    let cases: Vec<(&str, Vec<(&'static str, &'static str)>, &str, &str)> = vec![
        ("/api/chat", vec![tok], "chat", "chat"),
        ("/api/chat", vec![], "code", "ollama"),
        ("/api/chat", vec![tok, ("x-buriti-client", "cli")], "cli", "chat"),
        ("/api/generate", vec![], "code", "ollama"),
        ("/api/embed", vec![], "code", "embeddings"),
        ("/api/embeddings", vec![], "code", "embeddings"),
        ("/v1/chat/completions", vec![], "code", "v1_chat"),
        ("/v1/completions", vec![], "code", "v1_chat"),
        ("/v1/messages", vec![], "code", "anthropic"),
        ("/v1/responses", vec![], "code", "responses"),
        ("/v1/embeddings", vec![], "code", "embeddings"),
        ("/v1/rerank", vec![], "code", "rerank"),
        ("/v1/audio/transcriptions", vec![], "code", "audio"),
        ("/v1/images/generations", vec![], "code", "images"),
        ("/v1/videos", vec![], "code", "videos"),
        ("/v1/chat/completions", vec![("x-buriti-client", "cli")], "cli", "v1_chat"),
        ("/api/compare/run", vec![tok], "chat", "compare"),
        ("/api/recipes/run", vec![tok], "chat", "recipe"),
        ("/api/imagegen/generate", vec![tok], "chat", "images"),
        ("/api/videogen/generate", vec![tok], "chat", "videos"),
        ("/api/transcribe", vec![tok], "chat", "audio"),
        ("/api/translate", vec![tok], "chat", "chat"),
        // a device of the private network: the gate puts the header, and it wins over everything
        ("/api/chat", vec![tok, ("x-buriti-remote", "1")], "network", "chat"),
        ("/v1/chat/completions", vec![("x-buriti-remote", "1")], "network", "v1_chat"),
        ("/v1/chat/completions", vec![("x-buriti-remote", "1"), ("x-buriti-client", "cli")], "network", "v1_chat"),
    ];
    for (path, hs, source, route) in cases {
        let c = ctx_of(path, &headers(&hs));
        assert_eq!((c.source, c.route, c.skip), (source, route, false), "{path} {hs:?}");
    }
    // the battery of "Help us" is left out, but a device of the network cannot claim it
    assert!(ctx_of("/v1/chat/completions", &headers(&[("x-buriti-client", "helpme")])).skip);
    assert!(!ctx_of("/v1/chat/completions", &headers(&[("x-buriti-client", "helpme"), ("x-buriti-remote", "1")])).skip);
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn the_middleware_hands_the_source_down_to_the_handler_and_to_spawned_work() {
    let _g = lock();
    set_enabled(true);
    let app = axum::Router::new()
        .fallback(|| async {
            let here = current();
            // spawned work keeps the source of the request through `scoped`, and takes a route of its own through `scoped_route`
            let a = tokio::spawn(crate::runlog::scoped(async { current() })).await.unwrap();
            let b = tokio::spawn(crate::runlog::scoped_route("compare", async { current() })).await.unwrap();
            let lost = tokio::spawn(async { current() }).await.unwrap();
            format!("{}|{}|{}|{}|{}|{}", here.source, here.route, a.source, b.route, b.source, lost.source)
        })
        .layer(axum::middleware::from_fn(scope_layer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let http = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(10)).build().unwrap();
    let body = http.post(format!("http://127.0.0.1:{port}/v1/chat/completions")).header("x-buriti-client", "cli").send().await.unwrap().text().await.unwrap();
    assert_eq!(body, "cli|v1_chat|cli|compare|cli|chat", "the source follows the request; work spawned without `scoped` falls back to chat");
    set_enabled(false);
    let off = http.post(format!("http://127.0.0.1:{port}/v1/chat/completions")).header("x-buriti-client", "cli").send().await.unwrap().text().await.unwrap();
    assert!(off.starts_with("chat||"), "while the log is off the middleware does nothing: {off}");
}

// ------------------------------------------------------------------------------------------------ a text answer through the engine layer

struct Fake {
    mode: AtomicU8,
    loaded: AtomicBool,
}

fn stream_of(items: Vec<String>, delay_ms: u64) -> ByteStream {
    let s = futures_util::stream::unfold(items.into_iter(), move |mut it| async move {
        let x = it.next()?;
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        Some((Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(x)), it))
    });
    Box::pin(s)
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _: &Settings) -> Result<(), String> {
        self.loaded.store(true, Ordering::SeqCst);
        Ok(())
    }
    async fn stop(&self) {
        self.loaded.store(false, Ordering::SeqCst);
    }
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: if self.loaded.load(Ordering::SeqCst) { "ready" } else { "stopped" }, message: None }
    }
    async fn chat(&self, _: ChatRequest) -> Result<ByteStream, String> {
        let word = |i: u32| format!("data: {}\n\n", json!({ "choices": [{ "delta": { "content": format!("SECRETWORD{i}") } }] }));
        let usage = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":4}}\n\n".to_string();
        let items = match self.mode.load(Ordering::SeqCst) {
            // an engine error inside the stream
            2 => vec![word(0), "data: {\"buriti_error\":{\"code\":\"x\",\"en\":\"boom with a private prompt text\"}}\n\n".to_string()],
            _ => vec![word(0), word(1), word(2), word(3), usage, "data: [DONE]\n\n".to_string()],
        };
        Ok(stream_of(items, 30))
    }
    async fn complete(&self, _: CompletionRequest) -> Result<ByteStream, String> {
        Err("unused".into())
    }
}

fn request() -> ChatRequest {
    ChatRequest { messages: vec![], temperature: None, max_tokens: None, stop: vec![], sampling: Default::default(), images: vec![], audios: vec![], constraint: None }
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_text_answer_is_logged_with_its_numbers_and_never_its_words() {
    let _g = lock();
    let dir = tmp("held");
    init(dir.clone(), true);
    let fake = Arc::new(Fake { mode: AtomicU8::new(0), loaded: AtomicBool::new(false) });
    let home = tmp("held-home");
    let paths = Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home };
    let engine = crate::idle::IdleEngine::new(fake.clone(), paths);
    let model = "runlog-held-test.gguf";
    engine.start(&Settings { model: model.to_string(), ..Settings::default() }).await.unwrap();

    // 1. a whole answer
    let mut s = engine.chat(request()).await.unwrap();
    while s.next().await.is_some() {}
    drop(s);
    // 2. the client leaves after the first piece
    let mut s = engine.chat(request()).await.unwrap();
    assert!(s.next().await.is_some());
    drop(s);
    // 3. an error of the engine inside the stream
    fake.mode.store(2, Ordering::SeqCst);
    let mut s = engine.chat(request()).await.unwrap();
    while s.next().await.is_some() {}
    drop(s);
    // 4. the guard of the producers that are not streams: finished, and dropped before the end
    let p = Pending::begin("embed", "runlog-pending-ok.gguf", "own").expect("the log is on");
    p.finish("ok", "");
    let p = Pending::begin("embed", "runlog-pending-gone.gguf", "own").expect("the log is on");
    drop(p);

    let log = global().expect("the global log");
    assert!(log.flush_sync());
    let v = log.read(&Filter { model: Some(model.to_string()), ..all(50) });
    let e = v["entries"].as_array().unwrap();
    assert_eq!(e.len(), 3, "{v}");
    // newest first: error, cancelled, ok
    assert_eq!((e[0]["outcome"].as_str(), e[0]["error_code"].as_str()), (Some("error"), Some("err_engine_stream")));
    assert_eq!(e[1]["outcome"], "cancelled");
    assert_eq!(e[2]["outcome"], "ok");
    let ok = &e[2];
    assert_eq!((ok["kind"].as_str(), ok["source"].as_str(), ok["engine"].as_str(), ok["processor"].as_str()), (Some("text"), Some("chat"), Some("other"), Some("cpu")));
    assert_eq!((ok["prompt_tokens"].as_u64(), ok["output_tokens"].as_u64(), ok["ctx"].as_u64()), (Some(9), Some(4), Some(2048)));
    assert!(ok["tps"].as_f64().unwrap() > 0.0, "{ok}");
    assert!(ok["first_ms"].as_u64().is_some() && ok["total_ms"].as_u64().unwrap() > 0, "{ok}");
    assert!(e[1]["tps"].is_null(), "one piece is no honest speed");
    for p in ["runlog-pending-ok.gguf", "runlog-pending-gone.gguf"] {
        let r = log.read(&Filter { model: Some(p.to_string()), ..all(5) });
        assert_eq!(r["entries"].as_array().unwrap().len(), 1, "{p}");
        let want = if p.ends_with("ok.gguf") { "ok" } else { "cancelled" };
        assert_eq!(r["entries"][0]["outcome"], want, "{p}");
    }
    let text: String = std::fs::read_dir(&dir).unwrap().flatten().map(|f| std::fs::read_to_string(f.path()).unwrap_or_default()).collect();
    assert!(!text.contains("SECRETWORD") && !text.contains("boom with a private prompt text"), "the words of an answer or of an error reached the log");
    set_enabled(false);
}

// ------------------------------------------------------------------------------------------------ the routes

struct NoEngine;

#[async_trait]
impl Engine for NoEngine {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _: ChatRequest) -> Result<ByteStream, String> {
        Err("unused".into())
    }
    async fn complete(&self, _: CompletionRequest) -> Result<ByteStream, String> {
        Err("unused".into())
    }
}

struct Rig {
    port: u16,
    paths: Paths,
}

async fn rig() -> Rig {
    let dir = tmp("http");
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(NoEngine);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths: paths.clone(),
        settings: RwLock::new(Settings::default()),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, paths }
}

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
    let http = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(20)).build().unwrap();
    let mut req = http.request(method.parse().unwrap(), format!("http://127.0.0.1:{}/api{path}", r.port)).header("X-Buriti-Token", "t");
    if remote {
        req = req.header("x-buriti-remote", "1");
    }
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.expect("request");
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

fn code_in(v: &Value) -> String {
    v.get("code").and_then(Value::as_str).map(str::to_string).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_else(|| format!("not coded: {v}"))
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn the_routes_through_http() {
    let _g = lock();
    let r = rig().await;
    init(dir_of(&r.paths.home), false);
    let url = format!("http://127.0.0.1:{}/api/runlog", r.port);
    let http = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(20)).build().unwrap();

    // token and Host
    assert_eq!(http.get(&url).send().await.unwrap().status().as_u16(), 401);
    assert_eq!(http.get(&url).header("X-Buriti-Token", "t").header("Host", "evil.example").send().await.unwrap().status().as_u16(), 401);
    assert_eq!(http.post(format!("{url}/clear")).json(&json!({ "range": "all" })).send().await.unwrap().status().as_u16(), 401);

    // owner only: a device of the network is refused by the handler, and the gate lists both paths as management paths
    for (m, p) in [("GET", "/runlog"), ("POST", "/runlog/clear")] {
        let (code, v) = call(&r, m, p, Some(json!({ "range": "all" })), true).await;
        assert_eq!(code, 403, "{m} {p}: {v}");
        assert_eq!(code_in(&v), "err_runlog_owner");
    }
    assert_eq!(crate::lan::classify_for_test("/api/runlog", &axum::http::Method::GET), "manage");
    assert_eq!(crate::lan::classify_for_test("/api/runlog/clear", &axum::http::Method::POST), "manage");
    assert_eq!(crate::lan::classify_for_test("/api/runlogx", &axum::http::Method::GET), "manage"); // no row = owner only (allow-list)

    // off by default: an empty answer with the counters
    let (code, v) = call(&r, "GET", "/runlog", None, false).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!((v["enabled"].as_bool(), v["entries"].as_array().map(Vec::len), v["more"].as_bool()), (Some(false), Some(0), Some(false)));
    for k in ["total_files_bytes", "dropped", "write_errors"] {
        assert!(v[k].is_number(), "{k}: {v}");
    }

    // bad paging and a bad range are coded 400s
    for q in ["limit=0", "limit=2001", "limit=abc", "limit=-1", "before=x"] {
        let (code, v) = call(&r, "GET", &format!("/runlog?{q}"), None, false).await;
        assert_eq!((code, code_in(&v).as_str()), (400, "err_runlog_limit"), "{q}");
    }
    for body in [json!({ "range": "year" }), json!({}), json!({ "range": 5 }), json!({ "range": "ALL" })] {
        let (code, v) = call(&r, "POST", "/runlog/clear", Some(body.clone()), false).await;
        assert_eq!((code, code_in(&v).as_str()), (400, "err_runlog_range"), "{body}");
    }

    // the setting: a round trip through the settings route, the file and the switch of the log
    let (_, s) = call(&r, "GET", "/settings", None, false).await;
    assert_eq!(s["run_log"], false, "off by default: {s}");
    assert!(!enabled());
    let mut on = s.clone();
    on["run_log"] = json!(true);
    let (code, v) = call(&r, "PUT", "/settings", Some(on), false).await;
    assert_eq!(code, 200, "{v}");
    assert!(enabled() && global().unwrap().is_enabled(), "the switch follows the setting");
    assert!(r.paths.load_settings().run_log, "the setting is in the file");
    // a save that does not touch the field leaves the log as it is
    let mut other = s.clone();
    other["run_log"] = json!(true);
    other["threads"] = json!(3);
    let (code, _) = call(&r, "PUT", "/settings", Some(other), false).await;
    assert_eq!(code, 200);
    assert!(enabled());

    // a run goes in, comes out through the route with filters and paging, and the delete removes it
    for (i, m) in ["http-a.gguf", "http-b.gguf"].iter().enumerate() {
        record(run_at(crate::devpanel::now_secs() - 10 + i as i64, m));
    }
    let (code, v) = call(&r, "GET", "/runlog?model=http-a.gguf&source=chat&kind=text&outcome=ok", None, false).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["enabled"], true);
    assert_eq!(v["entries"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["entries"][0]["model"], "http-a.gguf");
    assert!(v["entries"][0]["machine"]["ram_total_mb"].as_u64().unwrap() > 0);
    let (_, v) = call(&r, "GET", "/runlog?limit=1&source=chat&kind=text", None, false).await;
    assert_eq!(v["entries"].as_array().unwrap().len(), 1);
    let (code, v) = call(&r, "POST", "/runlog/clear", Some(json!({ "range": "24h" })), false).await;
    assert_eq!(code, 200, "{v}");
    assert!(v["removed"].as_u64().unwrap() >= 2, "{v}");
    let (_, v) = call(&r, "GET", "/runlog?model=http-a.gguf", None, false).await;
    assert_eq!(v["entries"].as_array().unwrap().len(), 0, "{v}");
    let (code, v) = call(&r, "POST", "/runlog/clear", Some(json!({ "range": "all" })), false).await;
    assert_eq!(code, 200, "{v}");

    // and off again
    let (code, _) = call(&r, "PUT", "/settings", Some(s), false).await;
    assert_eq!(code, 200);
    assert!(!enabled() && !r.paths.load_settings().run_log);
    let _ = std::fs::remove_dir_all(&r.paths.home);
}

#[test]
fn old_settings_files_load_with_the_log_off_and_the_field_survives_a_save() {
    let old: Settings = serde_json::from_str(r#"{ "model": "m.gguf", "ctx_size": 4096 }"#).unwrap();
    assert!(!old.run_log, "a file without the field loads as off");
    assert!(!Settings::default().run_log);
    let on: Settings = serde_json::from_str(r#"{ "run_log": true }"#).unwrap();
    assert!(on.clone().sanitize().unwrap().run_log);
    assert_eq!(serde_json::to_value(&on).unwrap()["run_log"], true);
}

/// A chat run keeps the three numbers that say where its wait went (a46); the other kinds keep theirs.
#[test]
fn a46_a_text_run_keeps_the_wait_numbers() {
    assert_eq!(crate::runlog::extra_keys("text"), &["wait_ms", "prefill_ms", "cached_tokens"]);
    assert_eq!(crate::runlog::extra_keys("embed"), &["inputs"]);
    assert!(crate::runlog::extra_keys("unknown").is_empty());
}
