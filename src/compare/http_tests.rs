//! The comparison routes through a real HTTP server (axum on a free port, a temporary data folder with two installed model files, a FAKE
//! backend installed through `api::TEST_BACKEND`). ONE test function on purpose: the comparison in progress is process-wide state
//! (`api::ACTIVE`) and so is the test backend. It checks the token, the owner-only rule, the list of models, the refusals, one comparison
//! to the end, the second start that is refused while one runs, and the cancel. The gate side (`lan::classify`) is tested in `lan.rs`
//! and `lan/http_tests.rs`.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{api::TEST_BACKEND, Answer, Backend, Params, CANCELLED};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

struct Eng;

#[async_trait]
impl Engine for Eng {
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

/// An engine that is still loading for the first `left` status questions (a setting was changed a moment ago), then answers.
struct Loading {
    left: std::sync::atomic::AtomicUsize,
}

#[async_trait]
impl Engine for Loading {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        let loading = self.left.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)).is_ok();
        EngineStatus { state: if loading { "starting" } else { "ready" }, message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        let c = json!({ "choices": [{ "index": 0, "delta": { "content": "SHIP" }, "finish_reason": "stop" }] });
        let b = axum::body::Bytes::from(format!("data: {c}\n\ndata: [DONE]\n\n"));
        Ok(Box::pin(futures_util::stream::once(async move { Ok::<_, Box<dyn std::error::Error + Send + Sync>>(b) })))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

/// The real backend asks a model whose engine is loading again (the same model name, another adapter): it waits for the load instead of
/// failing with "the engine is not ready", and a cancel ends the wait.
#[tokio::test]
async fn the_real_backend_waits_for_an_engine_that_is_loading() {
    let params = |limit: u64| Params {
        models: ["a.gguf".into(), "a.gguf".into()],
        prompt: "Where is my parcel?".into(),
        system: String::new(),
        temperature: 0.0,
        max_tokens: 8,
        answer_timeout: Duration::from_secs(10),
        load_timeout: Duration::from_secs(limit),
    };
    let loading = |n: usize| Arc::new(Loading { left: n.into() });
    let (r, st) = rig_with(loading(6)).await;
    st.settings.write().await.model = "a.gguf".into();
    let be = super::api::RealBackend { st: st.clone(), thinking: false };
    let go = AtomicBool::new(false);
    let a = be.answer("a.gguf", &params(10), &go, &|_| {}).await.expect("the load ends, so there is an answer");
    assert_eq!(a.text, "SHIP");
    let _ = std::fs::remove_dir_all(&r.dir);

    let (r, st) = rig_with(loading(usize::MAX)).await;
    st.settings.write().await.model = "a.gguf".into();
    let be = super::api::RealBackend { st, thinking: false };
    let e = be.answer("a.gguf", &params(1), &go, &|_| {}).await.expect_err("a load that never ends");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_cmp_load"), "{e}");
    let stop = AtomicBool::new(true);
    assert_eq!(be.answer("a.gguf", &params(10), &stop, &|_| {}).await.expect_err("cancelled"), CANCELLED);
    let _ = std::fs::remove_dir_all(&r.dir);
}

struct FakeBe {
    slow: AtomicBool,
}

#[async_trait]
impl Backend for FakeBe {
    async fn loaded(&self) -> Option<String> {
        None
    }
    async fn answer(&self, model: &str, _p: &Params, cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String> {
        on_loaded(3);
        if self.slow.load(Ordering::SeqCst) {
            for _ in 0..300 {
                if cancel.load(Ordering::SeqCst) {
                    return Err(CANCELLED.to_string());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        Ok(Answer { text: format!("<b>RESULT</b> {model}"), tokens: 5, first_token_ms: Some(100), total_ms: 500 })
    }
    async fn restore(&self, _model: &str) -> Result<(), String> {
        Ok(())
    }
}

pub(super) struct Rig {
    port: u16,
    pub(super) dir: std::path::PathBuf,
}

pub(super) async fn rig() -> Rig {
    rig_with(Arc::new(Eng)).await.0
}

async fn rig_with(engine: Arc<dyn Engine>) -> (Rig, crate::server::Shared) {
    let dir = std::env::temp_dir().join(format!("buriti-cmp-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    std::fs::create_dir_all(dir.join("history")).unwrap();
    for n in ["a.gguf", "b.gguf"] {
        std::fs::write(dir.join("models").join(n), b"GGUF\0\0\0\0").unwrap();
    }
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings::default()),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let shared = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    (Rig { port, dir }, shared)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(20)).no_proxy().build().unwrap()
}

pub(super) async fn call_h(r: &Rig, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
    let url = format!("http://127.0.0.1:{}/api{path}", r.port);
    let mut req = client().request(method.parse().unwrap(), url).header("X-Buriti-Token", "t");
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

pub(super) async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    call_h(r, method, path, body, false).await
}

pub(super) fn code_in(v: &Value) -> String {
    v.get("code").and_then(Value::as_str).map(str::to_string).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_else(|| format!("not coded: {v}"))
}

fn status_of(v: &Value) -> String {
    v["run"]["status"].as_str().unwrap_or("none").to_string()
}

async fn wait_for(r: &Rig, want: &[&str]) -> Value {
    for _ in 0..150 {
        let (code, v) = call(r, "GET", "/compare/run", None).await;
        assert_eq!(code, 200);
        if want.contains(&status_of(&v).as_str()) {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the comparison never reached {want:?}");
}

fn body(a: &str, b: &str) -> Value {
    json!({ "model_a": a, "model_b": b, "prompt": "Why is the sky blue?" })
}

#[tokio::test]
async fn the_compare_routes_through_http() {
    let _serial = super::HTTP_SERIAL.lock().await;
    let r = rig().await;
    let fake = Arc::new(FakeBe { slow: AtomicBool::new(false) });
    *TEST_BACKEND.lock().unwrap() = Some(fake.clone());

    // token and Host
    let url = format!("http://127.0.0.1:{}/api/compare/models", r.port);
    assert_eq!(client().get(&url).send().await.unwrap().status().as_u16(), 401);
    assert_eq!(client().get(&url).header("X-Buriti-Token", "t").header("Host", "evil.example").send().await.unwrap().status().as_u16(), 401);

    // the installed models
    let (code, v) = call(&r, "GET", "/compare/models", None).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["models"], json!(["a.gguf", "b.gguf"]));
    assert!(v["loaded"].is_null());
    assert!(v["limits"]["max_prompt"].as_u64().unwrap() > 100);

    // owner only: a request with the header of the network gate is refused and nothing starts
    for (m, p) in [("GET", "/compare/models"), ("GET", "/compare/run"), ("POST", "/compare/run"), ("POST", "/compare/run/cancel")] {
        let (code, v) = call_h(&r, m, p, Some(body("a.gguf", "b.gguf")), true).await;
        assert_eq!(code, 403, "{m} {p}: {v}");
        assert_eq!(code_in(&v), "err_cmp_owner", "{m} {p}");
    }
    let (_, v) = call(&r, "GET", "/compare/run", None).await;
    assert!(v["run"].is_null(), "nothing was started by the refused calls: {v}");

    // refusals before anything runs
    let (code, v) = call(&r, "POST", "/compare/run", Some(body("a.gguf", "a.gguf"))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_cmp_same"));
    let (code, v) = call(&r, "POST", "/compare/run", Some(body("a.gguf", "nope.gguf"))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_cmp_model"));
    let (code, v) = call(&r, "POST", "/compare/run", Some(body("a.gguf", "../a.gguf"))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_cmp_model"));
    let (code, v) = call(&r, "POST", "/compare/run", Some(json!({ "model_a": "a.gguf", "model_b": "b.gguf", "prompt": "  " }))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_cmp_prompt"));
    let (_, v) = call(&r, "GET", "/compare/run", None).await;
    assert!(v["run"].is_null(), "a refused start leaves no comparison: {v}");

    // one comparison to the end; the answers are plain text (a tag in the answer is not interpreted by the server either)
    let (code, v) = call(&r, "POST", "/compare/run", Some(body("a.gguf", "b.gguf"))).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["run"]["sides"].as_array().unwrap().len(), 2);
    assert_eq!(v["run"]["temperature"], 0.0);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    assert_eq!(v["run"]["sides"][0]["text"], "<b>RESULT</b> a.gguf");
    assert_eq!(v["run"]["sides"][1]["text"], "<b>RESULT</b> b.gguf");
    assert_eq!(v["run"]["sides"][1]["tok_s"], 10.0);
    assert_eq!(v["run"]["restore"], "none");

    // a second start while one runs is refused; cancel stops it
    fake.slow.store(true, Ordering::SeqCst);
    let (code, _) = call(&r, "POST", "/compare/run", Some(body("b.gguf", "a.gguf"))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["running"]).await;
    assert_eq!(v["run"]["sides"][0]["model"], "b.gguf");
    let (code, v) = call(&r, "POST", "/compare/run", Some(body("a.gguf", "b.gguf"))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_busy"));
    let t0 = std::time::Instant::now();
    let (code, _) = call(&r, "POST", "/compare/run/cancel", None).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["cancelled", "done", "failed"]).await;
    assert_eq!(status_of(&v), "cancelled", "{v}");
    assert!(t0.elapsed() < Duration::from_secs(5), "the answer in progress was stopped");
    assert_eq!(v["run"]["sides"][1]["status"], "cancelled");

    // and a new one can start after it
    fake.slow.store(false, Ordering::SeqCst);
    let (code, _) = call(&r, "POST", "/compare/run", Some(body("a.gguf", "b.gguf"))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done");

    *TEST_BACKEND.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&r.dir);
}
