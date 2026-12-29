//! The routes of the agent through a real HTTP server (a free port, a temporary data folder, a FAKE engine that answers from a script). ONE test function on
//! purpose: the run is process-wide state (`api::LAST`), so two tests would race.

use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::body::Bytes;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

type BoxErr = Box<dyn std::error::Error + Send + Sync>;

/// Answers with the next text of the script; an empty script writes slowly and never ends.
struct Eng(Mutex<VecDeque<String>>);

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
        let next = self.0.lock().unwrap().pop_front();
        let Some(text) = next else {
            let s = futures_util::stream::unfold((), |_| async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                Some((Ok::<Bytes, BoxErr>(Bytes::from(format!("data: {}\n\n", json!({ "choices": [{ "delta": { "content": "." } }] })))), ()))
            });
            return Ok(Box::pin(s));
        };
        let b = Bytes::from(format!("data: {}\n\ndata: [DONE]\n\n", json!({ "choices": [{ "delta": { "content": text } }] })));
        Ok(Box::pin(futures_util::stream::iter(vec![Ok::<Bytes, BoxErr>(b)])))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    dir: PathBuf,
    eng: Arc<Eng>,
}

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-agent-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("home/history")).unwrap();
    std::fs::create_dir_all(dir.join("work")).unwrap();
    let home = dir.join("home");
    let paths = Paths { home: home.clone(), models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json") };
    let history = HistoryStore::open(home.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let eng = Arc::new(Eng(Mutex::new(VecDeque::new())));
    let engine: Arc<dyn Engine> = eng.clone();
    // the native engine is the one that `v1_swap` holds without starting a program; the fake stands for both
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { ctx_size: 8_192, ..Settings::default() }),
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
    Rig { port, dir, eng }
}

async fn call_h(r: &Rig, method: &str, path: &str, body: Option<Value>, remote: bool, token: &str) -> (u16, Value) {
    let c = reqwest::Client::builder().timeout(Duration::from_secs(20)).no_proxy().build().unwrap();
    let mut req = c.request(method.parse().unwrap(), format!("http://127.0.0.1:{}/api{path}", r.port)).header("X-Buriti-Token", token);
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

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    call_h(r, method, path, body, false, "t").await
}

fn code_in(v: &Value) -> String {
    v.get("code").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| format!("not coded: {v}"))
}

/// Starts a run. Jobs of other tests of this process may hold the computer for a moment: that refusal is tried again for at most 30 s.
async fn start(r: &Rig, script: &[Value], body: Value) -> (u16, Value) {
    start_at(r, "/agent/run", script, body).await
}
async fn start_at(r: &Rig, path: &str, script: &[Value], body: Value) -> (u16, Value) {
    *r.eng.0.lock().unwrap() = script.iter().map(Value::to_string).collect();
    let t0 = Instant::now();
    loop {
        let (code, v) = call(r, "POST", path, Some(body.clone())).await;
        if code_in(&v) != "err_agent_machine_busy" || t0.elapsed() > Duration::from_secs(30) {
            return (code, v);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Polls until the state is one of `want` (at most 20 s).
async fn wait_for(r: &Rig, want: &[&str]) -> Value {
    wait_at(r, "/agent/run", "run", want).await
}
async fn wait_at(r: &Rig, path: &str, key: &str, want: &[&str]) -> Value {
    let t0 = Instant::now();
    let mut v = Value::Null;
    while t0.elapsed() < Duration::from_secs(20) {
        v = call(r, "GET", path, None).await.1[key].clone();
        if want.contains(&v["status"].as_str().unwrap_or("none")) {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the run never reached {want:?}: {v}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_routes_of_the_agent() {
    let r = rig().await;
    let work = r.dir.join("work");
    let body = |tools: Value| json!({ "goal": "write a note", "tools": tools });

    // the owner only, and only with the token of the session
    for (m, p, b) in [
        ("GET", "/agent", None),
        ("GET", "/agent/run", None),
        ("POST", "/agent/run", Some(body(json!({ "program": true })))),
        ("POST", "/agent/run/stop", Some(json!({}))),
        ("POST", "/agent/run/answer", Some(json!({ "call": 1, "allow": true }))),
        ("GET", "/agent/log", None),
        ("GET", "/agent/trial", None),
        ("POST", "/agent/trial", Some(json!({}))),
        ("POST", "/agent/trial/stop", Some(json!({}))),
    ] {
        let (code, v) = call_h(&r, m, p, b.clone(), true, "t").await;
        assert_eq!((code, code_in(&v).as_str()), (403, "err_agent_owner"), "{m} {p} answered the network");
        assert_eq!(call_h(&r, m, p, b, false, "wrong").await.0, 401, "{m} {p} without the token");
    }
    assert!(call(&r, "GET", "/agent/run", None).await.1["run"].is_null(), "nothing started");

    let (code, v) = call(&r, "GET", "/agent", None).await;
    assert_eq!((code, v["steps"]["default"].as_u64(), v["steps"]["max"].as_u64()), (200, Some(8), Some(30)));
    assert!(v["external"].is_array());

    // what is missing is said before anything starts
    for (b, want) in [
        (body(json!({})), "err_agent_no_tool"),
        (json!({ "goal": "x" }), "err_agent_no_tool"),
        (json!({ "goal": " ", "tools": { "program": true } }), "err_agent_goal"),
        (body(json!({ "search": true })), "err_agent_need_index"),
        (body(json!({ "sheet": true })), "err_agent_need_sheet"),
        (body(json!({ "write": true })), "err_agent_need_folder"),
        (body(json!({ "read": true, "folder": r.dir.join("home") })), "err_agent_folder"),
        (body(json!({ "external": ["no/tool"] })), "err_agent_tool_gone"),
    ] {
        let (code, v) = start(&r, &[], b).await;
        assert_eq!((code, code_in(&v).as_str()), (400, want));
    }

    // a whole run with a question: the file exists only after Allow, and the log can be saved
    let write = json!({ "action": "write_file", "args": { "name": "note.txt", "content": "hello" } });
    let done = json!({ "action": "answer", "text": "The note is there." });
    let on = body(json!({ "write": true, "folder": work }));
    let (code, v) = start(&r, &[write.clone(), done.clone()], on.clone()).await;
    assert_eq!(code, 200, "{v}");
    let v = wait_for(&r, &["asking"]).await;
    assert_eq!((v["pending"]["args"]["content"].as_str(), work.join("note.txt").exists()), (Some("hello"), false));
    let (code, e) = call(&r, "POST", "/agent/run", Some(on.clone())).await;
    assert_eq!((code, code_in(&e).as_str()), (409, "err_agent_busy"), "one run at a time");
    let n = v["pending"]["call"].as_u64().unwrap();
    assert_eq!(call(&r, "POST", "/agent/run/answer", Some(json!({ "call": n + 1, "allow": true }))).await.0, 409);
    assert_eq!(call(&r, "POST", "/agent/run/answer", Some(json!({ "call": n, "allow": true }))).await.0, 200);
    let v = wait_for(&r, &["done", "failed", "limit"]).await;
    assert_eq!(v["answer"], "The note is there.", "{v}");
    assert_eq!(std::fs::read_to_string(work.join("note.txt")).unwrap(), "hello");
    let (code, log) = call(&r, "GET", "/agent/log", None).await;
    assert!(code == 200 && log.as_str().is_some_and(|s| s.contains("write_file") && s.contains("note.txt")), "{log}");

    // refused: nothing is written
    let write = json!({ "action": "write_file", "args": { "name": "second.txt", "content": "x" } });
    assert_eq!(start(&r, &[write, done], on).await.0, 200);
    let v = wait_for(&r, &["asking"]).await;
    call(&r, "POST", "/agent/run/answer", Some(json!({ "call": v["pending"]["call"], "allow": false }))).await;
    wait_for(&r, &["done"]).await;
    assert!(!work.join("second.txt").exists());

    // Stop while the model writes without an end
    assert_eq!(start(&r, &[], body(json!({ "program": true }))).await.0, 200);
    wait_for(&r, &["running"]).await;
    assert_eq!(call(&r, "POST", "/agent/run/stop", Some(json!({}))).await.0, 200);
    let v = wait_for(&r, &["stopped", "failed", "done", "limit"]).await;
    assert_eq!(v["status"], "stopped", "{v}");

    // the fixed tasks: one of them with its numbers, then one that never ends and keeps the agent waiting
    let (code, v) = call(&r, "GET", "/agent/trial", None).await;
    assert!(code == 200 && v["trial"].is_null() && v["tasks"].as_array().is_some_and(|t| t.len() == super::trial::TASKS.len()), "{v}");
    assert_eq!(call(&r, "POST", "/agent/trial", Some(json!({ "tasks": ["nope"] }))).await.0, 400);
    let one = json!({ "tasks": ["word"], "runs": 1 });
    let script = [json!({ "action": "read_file", "args": { "name": "code.txt" } }), json!({ "action": "answer", "text": "lantern" })];
    assert_eq!(start_at(&r, "/agent/trial", &script, one.clone()).await.0, 200);
    let v = wait_at(&r, "/agent/trial", "trial", &["done", "failed", "stopped"]).await;
    assert_eq!((v["status"].as_str(), &v["summary"]["calls"], v["rows"][0]["grade"].as_str()), (Some("done"), &json!([1, 1]), Some("right")), "{v}");
    assert_eq!(start_at(&r, "/agent/trial", &[], one.clone()).await.0, 200);
    for (p, b) in [("/agent/run", body(json!({ "program": true }))), ("/agent/trial", one)] {
        let (code, e) = call(&r, "POST", p, Some(b)).await;
        assert_eq!((code, code_in(&e).as_str()), (409, "err_agent_busy"), "{p} started during a trial");
    }
    assert_eq!(call(&r, "POST", "/agent/trial/stop", Some(json!({}))).await.0, 200);
    let v = wait_at(&r, "/agent/trial", "trial", &["done", "failed", "stopped"]).await;
    assert_eq!((v["status"].as_str(), v["done"].as_u64()), (Some("stopped"), Some(0)), "{v}");
    let _ = std::fs::remove_dir_all(&r.dir);
}
