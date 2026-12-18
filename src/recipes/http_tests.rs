//! The recipe routes through a real HTTP server (axum on a free port, a temporary data folder, a FAKE engine that answers "RESULT", or
//! slowly for the cancel). ONE test function on purpose: the run in progress is process-wide state (`api::ACTIVE`), so two tests would
//! race. It checks the token, the owner-only rule (a request that carries the header of the network gate is refused), the life of a
//! recipe, one run to the end, the refusal to replace a file and the confirm, the second run that is refused while one runs, the cancel
//! and the resume. The gate side of the owner-only rule (`lan::classify`) is tested in `lan.rs` and `lan/http_tests.rs`.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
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

struct Eng {
    ready: AtomicBool,
    slow: AtomicBool,
}

type BoxErr = Box<dyn std::error::Error + Send + Sync>;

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
        EngineStatus { state: if self.ready.load(Ordering::SeqCst) { "ready" } else { "stopped" }, message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        if self.slow.load(Ordering::SeqCst) {
            let s = futures_util::stream::unfold(0u32, |i| async move {
                tokio::time::sleep(Duration::from_millis(100)).await;
                let b = Bytes::from(format!("data: {}\n\n", json!({ "choices": [{ "delta": { "content": "." } }] })));
                Some((Ok::<Bytes, BoxErr>(b), i + 1))
            });
            return Ok(Box::pin(s));
        }
        let b = Bytes::from(format!("data: {}\n\ndata: [DONE]\n\n", json!({ "choices": [{ "delta": { "content": "RESULT" } }] })));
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
    let dir = std::env::temp_dir().join(format!("buriti-rec-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let eng = Arc::new(Eng { ready: AtomicBool::new(true), slow: AtomicBool::new(false) });
    let engine: Arc<dyn Engine> = eng.clone();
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
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, dir, eng }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(20)).no_proxy().build().unwrap()
}

async fn call_h(r: &Rig, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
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

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    call_h(r, method, path, body, false).await
}

fn code_in(v: &Value) -> String {
    v.get("code").and_then(Value::as_str).map(str::to_string).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_else(|| format!("not coded: {v}"))
}

fn status_of(v: &Value) -> String {
    v["run"]["status"].as_str().unwrap_or("none").to_string()
}

/// Polls the run until its status is one of `want` (at most about 15 s).
async fn wait_for(r: &Rig, want: &[&str]) -> Value {
    for _ in 0..150 {
        let (code, v) = call(r, "GET", "/recipes/run", None).await;
        assert_eq!(code, 200);
        if want.contains(&status_of(&v).as_str()) {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the run never reached {want:?}");
}

fn recipe_body(id: &str) -> Value {
    json!({
        "version": 1, "id": id, "title": "Mine", "description": "",
        "steps": [
            { "kind": "input", "source": "any", "label": "" },
            { "kind": "ask", "prompt": "Do this: {previous}", "map": false, "temperature": 0.2 },
            { "kind": "save", "name": "out.txt" }
        ]
    })
}

#[tokio::test]
async fn the_recipe_routes_through_http() {
    let r = rig().await;
    let out1 = std::env::temp_dir().join(format!("buriti-rec-out1-{}-{}", std::process::id(), HistoryStore::new_id()));
    let out2 = std::env::temp_dir().join(format!("buriti-rec-out2-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(&out1).unwrap();
    std::fs::create_dir_all(&out2).unwrap();
    let (o1, o2) = (out1.display().to_string(), out2.display().to_string());

    // token and Host
    let url = format!("http://127.0.0.1:{}/api/recipes", r.port);
    assert_eq!(client().get(&url).send().await.unwrap().status().as_u16(), 401);
    assert_eq!(client().get(&url).header("X-Buriti-Token", "t").header("Host", "evil.example").send().await.unwrap().status().as_u16(), 401);

    // the ready-made recipes
    let (code, v) = call(&r, "GET", "/recipes", None).await;
    assert_eq!(code, 200);
    let list = v["recipes"].as_array().unwrap();
    assert_eq!(list.len(), super::builtin().len());
    assert!(list.iter().all(|x| x["builtin"] == true));
    assert!(v["limits"]["max_steps"].as_u64().unwrap() >= 2);

    // owner only: a request that carries the header of the network gate is refused, and nothing is started or written
    for (m, p) in [("GET", "/recipes"), ("GET", "/recipes/run"), ("POST", "/recipes/run"), ("POST", "/recipes/run/cancel"), ("POST", "/recipes/run/resume"), ("PUT", "/recipes/mine"), ("DELETE", "/recipes/mine")] {
        let (code, v) = call_h(&r, m, p, Some(if m == "PUT" { recipe_body("mine") } else { json!({ "recipe_id": "summarize-document", "input_text": "x", "out_dir": o1 }) }), true).await;
        assert_eq!(code, 403, "{m} {p}: {v}");
        assert_eq!(code_in(&v), "err_recipe_owner", "{m} {p}");
    }
    assert!(!r.dir.join("recipes").join("mine.json").exists());
    let (_, v) = call(&r, "GET", "/recipes/run", None).await;
    assert!(v["run"].is_null(), "nothing was started by the refused calls: {v}");

    // saving and listing
    let (code, _) = call(&r, "PUT", "/recipes/mine", Some(recipe_body("mine"))).await;
    assert_eq!(code, 200);
    let (_, v) = call(&r, "GET", "/recipes", None).await;
    let nb = super::builtin().len();
    assert_eq!(v["recipes"].as_array().unwrap().len(), nb + 1);
    assert_eq!(v["recipes"][nb]["id"], "mine");
    assert_eq!(v["recipes"][nb]["builtin"], false);
    let (code, v) = call(&r, "PUT", "/recipes/other", Some(recipe_body("mine"))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_invalid"), "the id must match the address");
    let (code, v) = call(&r, "PUT", "/recipes/summarize-document", Some(recipe_body("summarize-document"))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_builtin"));
    let mut bad = recipe_body("bad");
    bad["steps"] = json!([{ "kind": "ask", "prompt": "{previous}" }, { "kind": "save", "name": "a.txt" }]);
    let (code, v) = call(&r, "PUT", "/recipes/bad", Some(bad)).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_invalid"));
    let mut shell = recipe_body("shell");
    shell["steps"][1] = json!({ "kind": "shell", "command": "calc" });
    let (code, _) = call(&r, "PUT", "/recipes/shell", Some(shell)).await;
    assert!(code == 400 || code == 422, "a step that is not one of the four kinds is refused (got {code})");
    assert!(!r.dir.join("recipes").join("shell.json").exists() && !r.dir.join("recipes").join("bad.json").exists());

    // refusals before anything runs
    let (code, v) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "nope", "input_text": "x", "out_dir": o1 }))).await;
    assert_eq!((code, code_in(&v).as_str()), (404, "err_recipe_not_found"));
    let (code, v) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "  ", "out_dir": o1 }))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_no_input"));
    let (code, v) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "x" }))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_no_folder"));
    r.eng.ready.store(false, Ordering::SeqCst);
    let (code, v) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "x", "out_dir": o1 }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_engine_not_ready"));
    r.eng.ready.store(true, Ordering::SeqCst);
    let (_, v) = call(&r, "GET", "/recipes/run", None).await;
    assert!(v["run"].is_null(), "a refused start leaves no run: {v}");
    let (code, v) = call(&r, "POST", "/recipes/run/resume", Some(json!({}))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_no_run"));

    // one run to the end
    let (code, v) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "hello world", "out_dir": o1 }))).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["run"]["steps"].as_array().unwrap().len(), 3);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    assert_eq!(v["run"]["steps"][1]["result"], "RESULT");
    assert_eq!(std::fs::read_to_string(out1.join("out_17122026_145335.txt")).unwrap(), "RESULT");

    // the same run again: the file exists, so it stops and asks; nothing is replaced
    std::fs::write(out1.join("out_17122026_145335.txt"), "old").unwrap();
    let (code, _) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "hello", "out_dir": o1 }))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "failed");
    assert_eq!(code_in(&Value::String(v["run"]["error"].as_str().unwrap().to_string())), "err_recipe_exists");
    assert_eq!(v["run"]["current"], 2);
    assert_eq!(std::fs::read_to_string(out1.join("out_17122026_145335.txt")).unwrap(), "old");
    // resume without the confirm fails again; with it the file is replaced
    let (code, _) = call(&r, "POST", "/recipes/run/resume", Some(json!({ "out_dir": o1 }))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "failed");
    assert_eq!(std::fs::read_to_string(out1.join("out_17122026_145335.txt")).unwrap(), "old");
    let (code, _) = call(&r, "POST", "/recipes/run/resume", Some(json!({ "out_dir": o1, "overwrite": true }))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    assert_eq!(std::fs::read_to_string(out1.join("out_17122026_145335.txt")).unwrap(), "RESULT");
    let (code, v) = call(&r, "POST", "/recipes/run/resume", Some(json!({}))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_no_run"), "a finished run cannot be resumed");

    // a second run while one is in progress is refused; cancel stops the request; resume finishes
    r.eng.slow.store(true, Ordering::SeqCst);
    let (code, _) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "hello", "out_dir": o2 }))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["running"]).await;
    assert_eq!(v["run"]["status"], "running");
    let (code, v) = call(&r, "POST", "/recipes/run", Some(json!({ "recipe_id": "mine", "input_text": "again", "out_dir": o2 }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_recipe_busy"));
    let (code, v) = call(&r, "POST", "/recipes/run/resume", Some(json!({}))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_recipe_busy"), "a run in progress cannot be resumed");
    let t0 = std::time::Instant::now();
    let (code, _) = call(&r, "POST", "/recipes/run/cancel", None).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["cancelled", "done", "failed"]).await;
    assert_eq!(status_of(&v), "cancelled", "{v}");
    assert!(t0.elapsed() < Duration::from_secs(5), "the model request was stopped");
    assert_eq!(v["run"]["current"], 1);
    assert!(!out2.join("out_17122026_145335.txt").exists(), "a cancelled run saved nothing");
    r.eng.slow.store(false, Ordering::SeqCst);
    let (code, _) = call(&r, "POST", "/recipes/run/resume", Some(json!({}))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    assert_eq!(std::fs::read_to_string(out2.join("out_17122026_145335.txt")).unwrap(), "RESULT");

    // deleting
    let (code, _) = call(&r, "DELETE", "/recipes/mine", None).await;
    assert_eq!(code, 200);
    let (code, v) = call(&r, "DELETE", "/recipes/mine", None).await;
    assert_eq!((code, code_in(&v).as_str()), (404, "err_recipe_not_found"));
    let (code, v) = call(&r, "DELETE", "/recipes/summarize-document", None).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_recipe_builtin"));

    let _ = std::fs::remove_dir_all(&out1);
    let _ = std::fs::remove_dir_all(&out2);
    let _ = std::fs::remove_dir_all(&r.dir);
}
