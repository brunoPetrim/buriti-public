//! The importance-matrix routes over real HTTP (axum, fake engine, a stand-in runner and the tiny synthetic model copied to the models folder).
//! Planted bugs (`BURITI_PLANT_A33_IMATRIX=<n>`) and the test that must fail:
//!   16 a device of the network may start, cancel and delete   -> only_the_owner_starts_cancels_and_deletes
//!   17 a model that does not fit is let through               -> a_model_that_does_not_fit_is_refused_with_the_numbers
//!   18 (see tests.rs) the name check lets `..` through        -> delete_checks_the_name_and_removes_the_file_and_the_record
//!   19 (see tests.rs) the record stays behind                 -> delete_checks_the_name_and_removes_the_file_and_the_record
//!
//! Not covered: the memory check against a real machine (the model of the test is 30 KB; the decision is tested as a pure function), a chat
//! answer in progress, a training or a picture running at the same time (`other_heavy`, which is the check of the LoRA trainer).

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    child::{Runner, OVERRIDES},
    run::{RunEnd, Spec, Update},
    tests::scratch,
    *,
};
use crate::{
    config::Settings,
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{AppState, Engines, Shared},
};

struct FakeEngine;

#[async_trait]
impl Engine for FakeEngine {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

/// The stand-in for the child: "done" writes the matrix and its record, "wait" runs until a cancel.
struct Script {
    mode: &'static str,
    seen: Mutex<Vec<Spec>>,
}

impl Runner for Script {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        self.seen.lock().unwrap().push(spec.clone());
        if self.mode == "wait" {
            on(&Update { phase: "running", chunk: 0, chunks: spec.chunks, tokens: 0 });
            // a time limit: a planted defect that never raises the flag must fail the test, not hang the runtime at its end
            let t0 = std::time::Instant::now();
            while !cancel.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(10));
            }
            return Ok(RunEnd::Interrupted);
        }
        for c in 1..=spec.chunks {
            on(&Update { phase: "running", chunk: c, chunks: spec.chunks, tokens: c as u64 * spec.ctx as u64 });
        }
        std::fs::write(&spec.out_path, b"matrix").unwrap();
        write_meta(&spec.out_path, &spec.model_name, spec.chunks, "Buriti calibration text", spec.ctx, spec.chunks as u64 * spec.ctx as u64).unwrap();
        Ok(RunEnd::Done { chunks: spec.chunks, tokens: spec.chunks as u64 * spec.ctx as u64, tensors: 15 })
    }
}

struct Rig {
    port: u16,
    st: Shared,
    home: PathBuf,
    script: Arc<Script>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        OVERRIDES.lock().unwrap_or_else(|e| e.into_inner()).retain(|(p, _)| *p != self.port);
    }
}

async fn rig(mode: &'static str) -> Rig {
    let home = scratch("http");
    let paths = Paths { home: home.clone(), models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    // the tiny synthetic model, under the name the person would see
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join("llama.gguf"), paths.models.join("tiny.gguf")).unwrap();
    let history = HistoryStore::open(home.join("history"), &home.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(FakeEngine);
    let settings = Settings { engine_kind: "native".into(), processor: "cpu".into(), ..Settings::default() };
    let st = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let app = crate::server::router(st.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let script = Arc::new(Script { mode, seen: Mutex::new(Vec::new()) });
    OVERRIDES.lock().unwrap_or_else(|e| e.into_inner()).push((port, script.clone() as Arc<dyn Runner>));
    Rig { port, st, home, script }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap()
}

impl Rig {
    async fn call_as(&self, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
        let url = format!("http://127.0.0.1:{}/api{path}", self.port);
        let mut r = if method == "GET" { client().get(url) } else { client().post(url) };
        r = r.header("X-Buriti-Token", "t");
        if remote {
            r = r.header("x-buriti-remote", "1");
        }
        if let Some(b) = body {
            r = r.json(&b);
        }
        let resp = r.send().await.expect("request");
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap();
        (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }
    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        self.call_as(method, path, body, false).await
    }
    async fn wait_state(&self, id: &str, want: &str) -> Value {
        for _ in 0..1500 {
            let (_, list) = self.call("GET", "/downloads", None).await;
            if let Some(p) = list.as_array().and_then(|a| a.iter().find(|p| p["id"] == id && p["state"] == want)) {
                return p.clone();
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{id} never reached {want}");
    }
    fn matrices(&self) -> PathBuf {
        self.home.join("imatrix")
    }
}

fn code_of(v: &Value) -> String {
    match v {
        Value::Object(_) => v["code"].as_str().unwrap_or("(no code)").to_string(),
        Value::String(s) => crate::errcode::code_of(s).unwrap_or_else(|| format!("(not coded) {s}")),
        other => other.to_string(),
    }
}

#[tokio::test]
async fn the_list_is_empty_and_gives_the_defaults() {
    let r = rig("done").await;
    let (c, v) = r.call("GET", "/imatrix", None).await;
    assert_eq!(c, 200);
    assert_eq!(v, json!({ "items": [], "default_chunks": 40, "default_ctx": 512 }));
    // a matrix put in the folder by hand shows up
    std::fs::create_dir_all(r.matrices()).unwrap();
    std::fs::write(r.matrices().join("hand.imatrix.gguf"), b"12345").unwrap();
    let (_, v) = r.call("GET", "/imatrix", None).await;
    assert_eq!(v["items"][0]["name"], "hand.imatrix.gguf");
    assert_eq!(v["items"][0]["bytes"], 5);
    let _ = std::fs::remove_dir_all(&r.home);
}

#[tokio::test]
async fn a_start_runs_the_job_and_the_list_shows_the_matrix() {
    let r = rig("done").await;
    let (c, v) = r.call("POST", "/imatrix/start", Some(json!({ "model": "tiny.gguf", "chunks": 3, "ctx": 64 }))).await;
    assert_eq!(c, 200, "{v}");
    assert_eq!((v["ok"].clone(), v["id"].as_str(), v["output"].as_str()), (json!(true), Some("imatrix:tiny.imatrix.gguf"), Some("tiny.imatrix.gguf")));
    let p = r.wait_state("imatrix:tiny.imatrix.gguf", "done").await;
    assert_eq!((p["kind"].as_str(), p["done"].as_u64(), p["total"].as_u64()), (Some("imatrix"), Some(3), Some(3)));
    assert_eq!(p["detail"]["phase"], "done");
    let spec = r.script.seen.lock().unwrap()[0].clone();
    assert_eq!((spec.chunks, spec.ctx, spec.text_path.clone(), spec.model_name.as_str()), (3, 64, None, "tiny.gguf"));
    assert_eq!(spec.model_path, r.st.paths.models.join("tiny.gguf"));
    assert_eq!(spec.out_path, r.matrices().join("tiny.imatrix.gguf"), "the client never chooses the output path");
    let (_, l) = r.call("GET", "/imatrix", None).await;
    assert_eq!((l["items"][0]["name"].as_str(), l["items"][0]["model"].as_str(), l["items"][0]["chunks"].as_u64()), (Some("tiny.imatrix.gguf"), Some("tiny.gguf"), Some(3)));
    // the defaults when the body gives none, and a second matrix of the same model gets another name
    let (c, v) = r.call("POST", "/imatrix/start", Some(json!({ "model": "tiny.gguf" }))).await;
    assert_eq!(c, 200, "{v}");
    assert_eq!(v["output"], "tiny-2.imatrix.gguf");
    r.wait_state("imatrix:tiny-2.imatrix.gguf", "done").await;
    let spec = r.script.seen.lock().unwrap()[1].clone();
    assert_eq!((spec.chunks, spec.ctx), (40, 512));
    // a path of a file of the person works like a name of the folder, and so does a text file
    let txt = r.home.join("my notes.txt");
    std::fs::write(&txt, "some words ".repeat(50)).unwrap();
    let path = r.st.paths.models.join("tiny.gguf");
    let (c, v) = r.call("POST", "/imatrix/start", Some(json!({ "path": path.display().to_string(), "text_path": txt.display().to_string(), "chunks": 1, "ctx": 64 }))).await;
    assert_eq!(c, 200, "{v}");
    r.wait_state(v["id"].as_str().unwrap(), "done").await;
    assert_eq!(r.script.seen.lock().unwrap()[2].text_path, Some(txt));
    let _ = std::fs::remove_dir_all(&r.home);
}

#[tokio::test]
async fn the_parameters_are_checked_before_anything_starts() {
    let r = rig("done").await;
    let bad: Vec<(Value, &str)> = vec![
        (json!({ "model": "tiny.gguf", "chunks": 0 }), "err_imatrix_params"),
        (json!({ "model": "tiny.gguf", "chunks": 401 }), "err_imatrix_params"),
        (json!({ "model": "tiny.gguf", "ctx": 63 }), "err_imatrix_params"),
        (json!({ "model": "tiny.gguf", "ctx": 2049 }), "err_imatrix_params"),
        (json!({}), "err_model_name"),
        (json!({ "model": "../tiny.gguf" }), "err_model_name"),
        (json!({ "model": "tiny.gguf", "path": "x" }), "err_model_name"),
        (json!({ "path": "relative/tiny.gguf" }), "err_model_path"),
        (json!({ "model": "gone.gguf" }), "err_model_missing"),
        (json!({ "model": "tiny.gguf", "text_path": "relative.txt" }), "err_imatrix_text"),
        (json!({ "model": "tiny.gguf", "text_path": r.home.join("nothing.txt").display().to_string() }), "err_imatrix_text"),
    ];
    for (body, want) in bad {
        let (c, v) = r.call("POST", "/imatrix/start", Some(body.clone())).await;
        assert_eq!(c, 400, "{body}: {v}");
        assert_eq!(code_of(&v), want, "{body}: {v}");
    }
    assert!(r.script.seen.lock().unwrap().is_empty(), "no job reached the runner");
    let (_, l) = r.call("GET", "/downloads", None).await;
    assert_eq!(l, json!([]), "no progress entry");
    let _ = std::fs::remove_dir_all(&r.home);
}

#[tokio::test]
async fn only_the_owner_starts_cancels_and_deletes() {
    let r = rig("done").await;
    std::fs::create_dir_all(r.matrices()).unwrap();
    std::fs::write(r.matrices().join("keep.imatrix.gguf"), b"x").unwrap();
    for (path, body) in [("/imatrix/start", json!({ "model": "tiny.gguf" })), ("/imatrix/cancel", json!({})), ("/imatrix/delete", json!({ "name": "keep.imatrix.gguf" }))] {
        let (c, v) = r.call_as("POST", path, Some(body), true).await;
        assert_eq!(c, 403, "{path}: {v}");
        assert_eq!(code_of(&v), "err_imatrix_owner", "{path}");
    }
    assert!(r.matrices().join("keep.imatrix.gguf").exists(), "a device of the network deleted nothing");
    assert!(r.script.seen.lock().unwrap().is_empty());
    // the list is read-only: a paired device may see it (the quantize screen needs it)
    let (c, v) = r.call_as("GET", "/imatrix", None, true).await;
    assert_eq!(c, 200, "{v}");
    assert_eq!(v["items"][0]["name"], "keep.imatrix.gguf");
    // and the owner can
    let (c, _) = r.call("POST", "/imatrix/delete", Some(json!({ "name": "keep.imatrix.gguf" }))).await;
    assert_eq!(c, 200);
    let _ = std::fs::remove_dir_all(&r.home);
}

#[tokio::test]
async fn one_job_at_a_time_and_a_cancel_ends_it() {
    let r = rig("wait").await;
    let (c, v) = r.call("POST", "/imatrix/start", Some(json!({ "model": "tiny.gguf", "chunks": 5, "ctx": 64 }))).await;
    assert_eq!(c, 200, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    let (c, v2) = r.call("POST", "/imatrix/start", Some(json!({ "model": "tiny.gguf" }))).await;
    assert_eq!(c, 409, "{v2}");
    assert_eq!(code_of(&v2), "err_imatrix_busy");
    // the first job runs on its own thread: under load it may not have reached the runner yet when the second request is refused, so wait for it
    for _ in 0..200 {
        if !r.script.seen.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!(r.script.seen.lock().unwrap().len(), 1, "the second request never reached the runner (or the first never did)");
    let (c, _) = r.call("POST", "/imatrix/cancel", Some(json!({}))).await;
    assert_eq!(c, 200);
    let p = r.wait_state(&id, "error").await;
    assert_eq!(code_of(&Value::String(p["message"].as_str().unwrap().to_string())), "err_imatrix_cancelled");
    assert!(!r.matrices().join("tiny.imatrix.gguf").exists());
    // and the next one starts
    let (c, v) = r.call("POST", "/imatrix/start", Some(json!({ "model": "tiny.gguf", "chunks": 5, "ctx": 64 }))).await;
    assert_eq!(c, 200, "{v}");
    r.st.downloads.cancel_imatrix();
    r.wait_state(v["id"].as_str().unwrap(), "error").await;
    let _ = std::fs::remove_dir_all(&r.home);
}

#[tokio::test]
async fn delete_checks_the_name_and_removes_the_file_and_the_record() {
    let r = rig("done").await;
    let d = r.matrices();
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("a.imatrix.gguf"), b"x").unwrap();
    write_meta(&d.join("a.imatrix.gguf"), "tiny.gguf", 3, "d", 64, 192).unwrap();
    std::fs::write(r.home.join("outside.imatrix.gguf"), b"x").unwrap();
    for bad in ["../outside.imatrix.gguf", "..\\outside.imatrix.gguf", "sub/a.imatrix.gguf", "a.gguf", ""] {
        let (c, v) = r.call("POST", "/imatrix/delete", Some(json!({ "name": bad }))).await;
        assert_eq!((c, code_of(&v).as_str()), (400, "err_imatrix_name"), "{bad:?}: {v}");
    }
    assert!(r.home.join("outside.imatrix.gguf").exists(), "a file outside the folder is never touched");
    let (c, v) = r.call("POST", "/imatrix/delete", Some(json!({ "name": "gone.imatrix.gguf" }))).await;
    assert_eq!((c, code_of(&v).as_str()), (404, "err_imatrix_missing"), "{v}");
    let (c, _) = r.call("POST", "/imatrix/delete", Some(json!({ "name": "a.imatrix.gguf" }))).await;
    assert_eq!(c, 200);
    assert!(!d.join("a.imatrix.gguf").exists() && !meta_path(&d.join("a.imatrix.gguf")).exists());
    let (_, l) = r.call("GET", "/imatrix", None).await;
    assert_eq!(l["items"], json!([]));
    let _ = std::fs::remove_dir_all(&r.home);
}

#[test]
fn a_model_that_does_not_fit_is_refused_with_the_numbers() {
    use crate::fit::{fmt_mb, FitResult, Verdict};
    let res = |verdict| FitResult { verdict, weights_mb: 6000, kv_mb: 100, overhead_mb: 300, needed_mb: 6400, available_mb: 2000, memory: "ram", reason: String::new(), hints: Vec::new() };
    for ok in [Verdict::Fits, Verdict::Tight, Verdict::Unknown] {
        assert!(api::nofit_error(&res(ok)).is_none(), "{ok:?} goes on");
    }
    let e = api::nofit_error(&res(Verdict::NoFit)).expect("does not fit");
    let (code, args, en) = crate::errcode::parse(&e).unwrap();
    assert_eq!(code, "err_imatrix_nofit");
    assert_eq!(args, vec![fmt_mb(6400.0), fmt_mb(2000.0)]);
    assert!(en.contains(&args[0]) && en.contains(&args[1]), "{en}");
}
