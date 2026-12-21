//! Named custom models (a18). Pure tests of the name rules, the merge rule, the value checks, the base check and the storage, plus one
//! real-HTTP test with an engine that echoes the request it received (so the test sees which base model served it and which prompt and
//! parameters arrived), through `/v1/chat/completions`, `/v1/messages`, the Ollama chat route, `/v1/models` and `/api/tags`.
//!
//! Planted defects (`BURITI_PLANT_A18_NAMED=<n>`, run the tests with the variable set and each must fail at least one test):
//! 1 the stored values win over the request's; 2 the stored system prompt is added even when the request has its own;
//! 3 the stored `stop` replaces the request's; 4 the reserved names (`buriti`, `claude...`) are accepted;
//! 5 a missing base model is not an error; 6 (in `lan.rs`) the path is not owner-only; 7 deleting a name deletes the base model file.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

const MAGIC: &[u8] = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0";

fn named(name: &str, base: &str) -> Named {
    Named { name: name.into(), base: base.into(), ..Default::default() }
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-nm-{tag}-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(d.join("models")).unwrap();
    d
}

fn paths_of(dir: &std::path::Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------- name rules

#[test]
fn names_follow_the_rules() {
    let longest = "x".repeat(MAX_NAME);
    for ok in ["helper", "My-Model_2.1", "a", longest.as_str()] {
        assert!(check_name(ok).is_ok(), "{ok}");
    }
    let too_long = "x".repeat(MAX_NAME + 1);
    for bad in ["", " ", "has space", "with/slash", "back\\slash", "-lead", ".lead", "a:latest", "ação", "q.gguf", "Q.GGUF", too_long.as_str()] {
        assert_eq!(code(&check_name(bad).unwrap_err()), "err_nm_name", "{bad:?}");
    }
    // the words that already mean "the loaded model" on the API
    for reserved in ["buriti", "BURITI", "claude", "claude-3-opus", "Claude-x"] {
        assert_eq!(code(&check_name(reserved).unwrap_err()), "err_nm_name", "{reserved}");
    }
}

#[test]
fn a_name_that_is_a_real_model_collides() {
    let dir = tmp("coll");
    let paths = paths_of(&dir);
    std::fs::write(paths.models.join("mine.gguf"), MAGIC).unwrap();
    let cat = crate::catalog::CATALOG.iter().find(|e| !e.embedding).unwrap();
    assert!(collides(&paths, "", cat.id));
    assert!(collides(&paths, "", &cat.id.to_ascii_uppercase()), "case is ignored");
    assert!(collides(&paths, "", cat.file));
    assert!(collides(&paths, "", "mine.gguf"), "an installed file");
    assert!(collides(&paths, "loaded-by-path.gguf", "loaded-by-path.gguf"), "the loaded model");
    assert!(!collides(&paths, "", "my-helper"));
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------------------------------------- values

#[test]
fn values_are_checked_and_cleaned() {
    let mut n = named("x", "a.gguf");
    n.system = "  Be brief.  \n".into();
    n.stop = vec!["END".into(), "".into()];
    n.temperature = Some(0.7);
    assert!(normalize(&mut n).is_ok());
    assert_eq!((n.system.as_str(), n.stop.clone()), ("Be brief.", vec!["END".to_string()]), "trimmed, empty stop dropped");
    let bad: Vec<Box<dyn Fn(&mut Named)>> = vec![
        Box::new(|n: &mut Named| n.temperature = Some(2.5)),
        Box::new(|n: &mut Named| n.temperature = Some(-0.1)),
        Box::new(|n: &mut Named| n.temperature = Some(f64::NAN)),
        Box::new(|n: &mut Named| n.top_p = Some(1.5)),
        Box::new(|n: &mut Named| n.repeat_penalty = Some(0.0)),
        Box::new(|n: &mut Named| n.repeat_penalty = Some(9.0)),
        Box::new(|n: &mut Named| n.top_k = Some(100_001)),
        Box::new(|n: &mut Named| n.system = "x".repeat(MAX_SYSTEM_CHARS + 1)),
        Box::new(|n: &mut Named| n.stop = (0..=MAX_STOPS).map(|i| format!("s{i}")).collect()),
        Box::new(|n: &mut Named| n.stop = vec!["y".repeat(MAX_STOP_CHARS + 1)]),
    ];
    for (i, f) in bad.iter().enumerate() {
        let mut n = named("x", "a.gguf");
        f(&mut n);
        assert_eq!(code(&normalize(&mut n).unwrap_err()), "err_nm_invalid", "case {i}");
    }
}

// ---------------------------------------------------------------------------------------------- the merge rule

fn full() -> Named {
    Named { system: "Be brief.".into(), temperature: Some(0.5), top_p: Some(0.75), top_k: Some(40), repeat_penalty: Some(1.5), stop: vec!["END".into()], ..named("helper", "b.gguf") }
}

#[test]
fn stored_values_fill_what_the_request_leaves_out() {
    let mut body = json!({ "model": "helper", "messages": [{ "role": "user", "content": "hi" }] });
    merge(&full(), &mut body);
    assert_eq!(body["model"], "b.gguf", "the base model is what runs");
    assert_eq!(body["messages"][0], json!({ "role": "system", "content": "Be brief." }), "prepended as the first message");
    assert_eq!(body["messages"][1]["content"], "hi");
    assert_eq!((body["temperature"].clone(), body["top_p"].clone(), body["top_k"].clone(), body["repeat_penalty"].clone()), (json!(0.5), json!(0.75), json!(40), json!(1.5)));
    assert_eq!(body["stop"], json!(["END"]));
    // a null in the request counts as absent
    let mut body = json!({ "model": "helper", "temperature": null, "stop": null, "messages": [{ "role": "user", "content": "hi" }] });
    merge(&full(), &mut body);
    assert_eq!((body["temperature"].clone(), body["stop"].clone()), (json!(0.5), json!(["END"])));
}

#[test]
fn request_values_always_win() {
    let mut body = json!({ "model": "helper", "temperature": 0.0, "top_p": 0.5, "top_k": 0, "repeat_penalty": 1.0, "stop": ["X"],
        "messages": [{ "role": "user", "content": "hi" }] });
    merge(&full(), &mut body);
    // even a zero (greedy) from the request beats the stored value
    assert_eq!((body["temperature"].clone(), body["top_p"].clone(), body["top_k"].clone(), body["repeat_penalty"].clone()), (json!(0.0), json!(0.5), json!(0), json!(1.0)));
    assert_eq!(body["stop"], json!(["X"]), "the request's stop list replaces the stored one, no union");
    let mut body = json!({ "model": "helper", "stop": [], "messages": [{ "role": "user", "content": "hi" }] });
    merge(&full(), &mut body);
    assert_eq!(body["stop"], json!([]), "an explicit empty list is the request's choice too");
}

#[test]
fn the_stored_system_prompt_is_used_only_when_the_request_has_none() {
    for role in ["system", "developer"] {
        let mut body = json!({ "model": "helper", "messages": [{ "role": role, "content": "Mine" }, { "role": "user", "content": "hi" }] });
        merge(&full(), &mut body);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2, "{role}: nothing is added");
        assert_eq!(msgs[0]["content"], "Mine");
    }
    // a name without a stored prompt adds nothing
    let mut n = full();
    n.system.clear();
    let mut body = json!({ "model": "helper", "messages": [{ "role": "user", "content": "hi" }] });
    merge(&n, &mut body);
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    // not an object / no messages: no panic
    let mut v = json!("x");
    merge(&full(), &mut v);
    let mut v = json!({ "model": "helper" });
    merge(&full(), &mut v);
    assert_eq!(v["model"], "b.gguf");
}

// ---------------------------------------------------------------------------------------------- base model and storage

#[test]
fn a_missing_base_model_is_a_clear_error() {
    let dir = tmp("base");
    let paths = paths_of(&dir);
    std::fs::write(paths.models.join("a.gguf"), MAGIC).unwrap();
    let cur = Settings { model: "a.gguf".into(), engine_kind: "native".into(), ..Settings::default() };
    let n = named("helper", "b.gguf");
    let e = check_base(&paths, &cur, &n).unwrap_err();
    assert!(e.contains("helper") && e.contains("b.gguf") && e.contains("not installed"), "{e}");
    assert!(check_base(&paths, &cur, &named("helper", "no-such-model")).unwrap_err().contains("not a model of this server"));
    std::fs::write(paths.models.join("b.gguf"), MAGIC).unwrap();
    assert!(check_base(&paths, &cur, &n).is_ok());
    assert!(check_base(&paths, &cur, &named("helper", "a.gguf")).is_ok(), "the loaded model");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_list_is_plain_json_next_to_the_settings() {
    let dir = tmp("store");
    let paths = paths_of(&dir);
    assert!(load(&paths).is_empty());
    save(&paths, &[full(), named("other", "a.gguf")]).unwrap();
    assert!(dir.join(FILE).is_file());
    let text = std::fs::read_to_string(dir.join(FILE)).unwrap();
    assert!(serde_json::from_str::<Value>(&text).is_ok(), "plain JSON");
    let back = load(&paths);
    assert_eq!(back.len(), 2);
    assert_eq!(back[0], full());
    assert_eq!(listed(&paths), vec![("helper".to_string(), "b.gguf".to_string()), ("other".to_string(), "a.gguf".to_string())]);
    std::fs::write(dir.join(FILE), "{ not json").unwrap();
    assert!(load(&paths).is_empty(), "a damaged file is an empty list, never a panic");
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------------------------------------- real HTTP

/// An engine that answers with what it was asked: the model it runs, the messages and the sampling values.
#[derive(Default)]
struct Echo {
    loaded: Mutex<Option<String>>,
    /// every start: the model, the context size and the chat template the settings carried (A35-DECIDE)
    starts: Mutex<Vec<(String, u32, String)>>,
}

#[async_trait]
impl Engine for Echo {
    fn name(&self) -> &'static str {
        "echo"
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        *self.loaded.lock().unwrap() = Some(s.model.clone());
        self.starts.lock().unwrap().push((s.model.clone(), s.ctx_size, s.chat_template.clone()));
        Ok(())
    }
    async fn stop(&self) {
        *self.loaded.lock().unwrap() = None;
    }
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: if self.loaded.lock().unwrap().is_some() { "ready" } else { "stopped" }, message: None }
    }
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        let msgs: Vec<Value> = req.messages.iter().map(|m| json!([m.role, m.content])).collect();
        let text = json!({ "model": *self.loaded.lock().unwrap(), "msgs": msgs, "temperature": req.temperature, "top_p": req.sampling.top_p,
            "top_k": req.sampling.top_k, "repeat_penalty": req.sampling.repeat_penalty, "stop": req.stop })
        .to_string();
        let c = json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": "stop" }] });
        let s = stream::once(async move { Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {c}\n\ndata: [DONE]\n\n"))) });
        Ok(Box::pin(s))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    echo: Arc<Echo>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn rig() -> Rig {
    let dir = tmp("http");
    let models = dir.join("models");
    for f in ["a.gguf", "b.gguf"] {
        std::fs::write(models.join(f), MAGIC).unwrap();
    }
    let paths = paths_of(&dir);
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let echo = Arc::new(Echo::default());
    let engine: Arc<dyn Engine> = echo.clone();
    let settings = Settings { model: "a.gguf".into(), engine_kind: "native".into(), processor: "cpu".into(), ..Settings::default() };
    echo.start(&settings).await.unwrap();
    let state = Arc::new(AppState {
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
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, dir, echo }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap()
}

/// `/api/...` with the session token: `(status, text)`.
async fn api(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    let mut r = client().request(method.parse().unwrap(), format!("http://127.0.0.1:{port}/api{path}")).header("X-Buriti-Token", "t");
    if let Some(b) = body {
        r = r.json(&b);
    }
    let r = r.send().await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

/// `/v1/...` and the Ollama routes with the API key: `(status, json)`.
async fn key_call(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let mut r = client().request(method.parse().unwrap(), format!("http://127.0.0.1:{port}{path}")).header("Authorization", "Bearer testkey");
    if let Some(b) = body {
        r = r.json(&b);
    }
    let r = r.send().await.unwrap();
    let s = r.status().as_u16();
    (s, r.json().await.unwrap_or(Value::Null))
}

/// What the echo engine saw, from the text of an OpenAI chat answer.
fn seen(v: &Value) -> Value {
    serde_json::from_str(v["choices"][0]["message"]["content"].as_str().unwrap_or("{}")).unwrap_or(Value::Null)
}

fn chat_body(model: &str, extra: Value) -> Value {
    let mut b = json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }] });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

#[tokio::test]
async fn a_named_model_works_on_every_chat_route() {
    let r = rig().await;
    let p = r.port;
    // create
    let spec = json!({ "base": "b.gguf", "system": "Be brief.", "temperature": 0.5, "top_p": 0.75, "top_k": 40, "repeat_penalty": 1.5, "stop": ["END"] });
    let (s, text) = api(p, "PUT", "/named-models/helper", Some(spec)).await;
    assert_eq!(s, 200, "{text}");
    let listed_now: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(listed_now["models"][0]["name"], "helper");
    assert_eq!(listed_now["models"][0]["base_ready"], true);
    assert!(r.dir.join(FILE).is_file());

    // OpenAI chat: the base ran, the stored prompt and parameters arrived
    let (s, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("helper", json!({})))).await;
    assert_eq!(s, 200, "{v}");
    let e = seen(&v);
    assert_eq!(e["model"], "b.gguf");
    assert_eq!(e["msgs"], json!([["system", "Be brief."], ["user", "hi"]]));
    assert_eq!((e["temperature"].clone(), e["top_p"].clone(), e["top_k"].clone(), e["repeat_penalty"].clone()), (json!(0.5), json!(0.75), json!(40), json!(1.5)));
    assert_eq!(e["stop"], json!(["END"]));

    // the request wins; its own system message is used alone
    let over = json!({ "temperature": 0.25, "top_k": 5, "stop": ["X"], "messages": [{ "role": "system", "content": "Mine" }, { "role": "user", "content": "hi" }] });
    let (s, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("helper", over))).await;
    assert_eq!(s, 200, "{v}");
    let e = seen(&v);
    assert_eq!(e["msgs"], json!([["system", "Mine"], ["user", "hi"]]));
    assert_eq!((e["temperature"].clone(), e["top_k"].clone(), e["stop"].clone()), (json!(0.25), json!(5), json!(["X"])));
    assert_eq!(e["top_p"], json!(0.75), "what the request leaves out still comes from the stored values");

    // a plain model name is untouched by all this
    let (_, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("b.gguf", json!({})))).await;
    let e = seen(&v);
    assert_eq!(e["msgs"], json!([["user", "hi"]]));
    assert_eq!(e["temperature"], Value::Null);

    // Anthropic Messages
    let (s, v) = key_call(p, "POST", "/v1/messages", Some(json!({ "model": "helper", "max_tokens": 16, "messages": [{ "role": "user", "content": "hi" }] }))).await;
    assert_eq!(s, 200, "{v}");
    let e: Value = serde_json::from_str(v["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!((e["model"].clone(), e["msgs"][0].clone()), (json!("b.gguf"), json!(["system", "Be brief."])));
    assert_eq!(e["top_k"], json!(40));
    let (_, v) = key_call(p, "POST", "/v1/messages", Some(json!({ "model": "helper", "max_tokens": 16, "system": "Mine", "messages": [{ "role": "user", "content": "hi" }] }))).await;
    let e: Value = serde_json::from_str(v["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(e["msgs"], json!([["system", "Mine"], ["user", "hi"]]));

    // Ollama chat (a `:latest` tag means nothing)
    let (s, v) = key_call(p, "POST", "/api/chat", Some(json!({ "model": "helper:latest", "stream": false, "messages": [{ "role": "user", "content": "hi" }] }))).await;
    assert_eq!(s, 200, "{v}");
    let e: Value = serde_json::from_str(v["message"]["content"].as_str().unwrap()).unwrap();
    assert_eq!((e["model"].clone(), e["msgs"][0].clone()), (json!("b.gguf"), json!(["system", "Be brief."])));

    // listings
    let (_, v) = key_call(p, "GET", "/v1/models", None).await;
    let m = v["data"].as_array().unwrap().iter().find(|m| m["id"] == "helper").expect("listed in /v1/models").clone();
    assert_eq!(m["buriti_base"], "b.gguf");
    let (_, v) = key_call(p, "GET", "/api/tags", None).await;
    assert!(v["models"].as_array().unwrap().iter().any(|m| m["name"] == "helper"), "listed in /api/tags");

    // switch the loaded model back to `a`, so that `b` is only an installed file (a loaded model keeps answering without its file)
    let (s, _) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("a.gguf", json!({})))).await;
    assert_eq!(s, 200);
    // the base model goes missing: a clear error that names both, on both API shapes
    std::fs::remove_file(r.dir.join("models").join("b.gguf")).unwrap();
    let (s, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("helper", json!({})))).await;
    let msg = v["error"]["message"].as_str().unwrap_or("").to_string();
    assert_eq!((s, v["error"]["code"].clone()), (404, json!("named_model_base_missing")), "{v}");
    assert!(msg.contains("helper") && msg.contains("b.gguf"), "{msg}");
    let (s, v) = key_call(p, "POST", "/v1/messages", Some(json!({ "model": "helper", "max_tokens": 16, "messages": [{ "role": "user", "content": "hi" }] }))).await;
    assert_eq!((s, v["error"]["type"].clone()), (404, json!("not_found_error")), "{v}");
    let (_, text) = api(p, "GET", "/named-models", None).await;
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["models"][0]["base_ready"], false, "the screen can show it");

    // deleting the name never touches the base model
    std::fs::write(r.dir.join("models").join("b.gguf"), MAGIC).unwrap();
    let (s, text) = api(p, "DELETE", "/named-models/helper", None).await;
    assert_eq!(s, 200, "{text}");
    assert!(r.dir.join("models").join("b.gguf").is_file(), "the base model file is still there");
    assert!(serde_json::from_str::<Value>(&text).unwrap()["models"].as_array().unwrap().is_empty());
    let (s, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("helper", json!({})))).await;
    assert_eq!((s, v["error"]["code"].clone()), (404, json!("model_unknown")), "{v}");
    let (s, text) = api(p, "DELETE", "/named-models/helper", None).await;
    assert_eq!((s, code(&text).as_str()), (404, "err_nm_not_found"));
}

#[tokio::test]
async fn bad_names_and_values_are_refused() {
    let r = rig().await;
    let p = r.port;
    let ok = json!({ "base": "a.gguf" });
    let cat_id = crate::catalog::CATALOG.iter().find(|e| !e.embedding).unwrap().id;
    let too_long = "n".repeat(MAX_NAME + 1);
    for name in ["buriti", "Claude-x", "a.gguf", "b.gguf", cat_id, "bad%20name", too_long.as_str()] {
        let (s, text) = api(p, "PUT", &format!("/named-models/{name}"), Some(ok.clone())).await;
        assert_eq!((s, code(&text).as_str()), (400, "err_nm_name"), "{name}: {text}");
    }
    for (body, want) in [
        (json!({ "base": "no-such-model" }), "err_nm_base"),
        (json!({ "base": "" }), "err_nm_base"),
        (json!({ "base": "a.gguf", "temperature": 5.0 }), "err_nm_invalid"),
        (json!({ "base": "a.gguf", "top_k": 1_000_000 }), "err_nm_invalid"),
    ] {
        let (s, text) = api(p, "PUT", "/named-models/fine", Some(body.clone())).await;
        assert_eq!((s, code(&text).as_str()), (400, want), "{body}: {text}");
    }
    let (_, text) = api(p, "GET", "/named-models", None).await;
    assert!(serde_json::from_str::<Value>(&text).unwrap()["models"].as_array().unwrap().is_empty(), "nothing was saved");
    assert!(!r.dir.join(FILE).exists());
    // two names that differ only by case would be confusing: refused; replacing the same name is fine
    assert_eq!(api(p, "PUT", "/named-models/Mine", Some(ok.clone())).await.0, 200);
    assert_eq!(api(p, "PUT", "/named-models/Mine", Some(json!({ "base": "b.gguf" }))).await.0, 200);
    let (s, text) = api(p, "PUT", "/named-models/mine", Some(ok)).await;
    assert_eq!((s, code(&text).as_str()), (400, "err_nm_name"), "{text}");
    // the session token is needed
    let x = client().get(format!("http://127.0.0.1:{p}/api/named-models")).send().await.unwrap();
    assert_eq!(x.status().as_u16(), 401);
}

// ---------------------------------------------------------------------------------------------- context size and template per name (A35-DECIDE)
// Planted defects (`BURITI_PLANT_A35_DECIDE=<n>`): 11 the context size is not range checked; 12 an unknown template id is accepted; 13 the values are not applied
// when the name is used; 14 only the template is applied (the context size is dropped); 15 only the context size is applied; 16 the engine is not restarted
// when the base model is the loaded one (the settings change but the running engine keeps the old values).

#[test]
fn the_context_size_and_the_template_are_checked() {
    for ok in [256u32, 4096, 32768] {
        let mut n = named("x", "a.gguf");
        n.ctx = Some(ok);
        assert!(normalize(&mut n).is_ok(), "{ok}");
    }
    for bad in [0u32, 255, 32769, 1_000_000] {
        let mut n = named("x", "a.gguf");
        n.ctx = Some(bad);
        assert_eq!(code(&normalize(&mut n).unwrap_err()), "err_nm_invalid", "ctx {bad}");
    }
    let mut n = named("x", "a.gguf");
    n.template = Some("  GENERIC ".into());
    normalize(&mut n).unwrap();
    assert_eq!(n.template.as_deref(), Some("generic"), "trimmed and lower case");
    n.template = Some("  ".into());
    normalize(&mut n).unwrap();
    assert_eq!(n.template, None, "an empty template means not set");
    for bad in ["nonsense", "chatml", "generic2", "auto,generic"] {
        let mut n = named("x", "a.gguf");
        n.template = Some(bad.into());
        assert_eq!(code(&normalize(&mut n).unwrap_err()), "err_nm_invalid", "template {bad}");
    }
    // the stored form keeps both
    let dir = tmp("ctxstore");
    let paths = paths_of(&dir);
    let mut n = named("w", "a.gguf");
    n.ctx = Some(8192);
    n.template = Some("generic".into());
    save(&paths, &[n.clone()]).unwrap();
    assert_eq!(load(&paths), vec![n]);
    // an entry saved before these fields existed still loads
    std::fs::write(dir.join(FILE), r#"{"models":[{"name":"old","base":"a.gguf","system":"x"}]}"#).unwrap();
    let back = load(&paths);
    assert_eq!((back[0].ctx, back[0].template.clone()), (None, None));
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn a_named_model_applies_its_context_size_and_template_when_it_is_used() {
    let r = rig().await;
    let p = r.port;
    for bad in [json!({ "base": "a.gguf", "ctx": 100 }), json!({ "base": "a.gguf", "ctx": 40000 }), json!({ "base": "a.gguf", "template": "nonsense" })] {
        let (s, text) = api(p, "PUT", "/named-models/bad", Some(bad.clone())).await;
        assert_eq!((s, code(&text).as_str()), (400, "err_nm_invalid"), "{bad}: {text}");
    }
    let settings = |text: String| -> (u64, String) {
        let v: Value = serde_json::from_str(&text).unwrap();
        (v["ctx_size"].as_u64().unwrap(), v["chat_template"].as_str().unwrap().to_string())
    };
    let starts = |r: &Rig| r.echo.starts.lock().unwrap().clone();
    let (s, text) = api(p, "PUT", "/named-models/wide", Some(json!({ "base": "a.gguf", "ctx": 8192, "template": "generic" }))).await;
    assert_eq!(s, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((v["models"][0]["ctx"].clone(), v["models"][0]["template"].clone()), (json!(8192), json!("generic")), "the screen can show and edit them");
    // before the name is used, the settings are the plain ones
    assert_eq!(settings(api(p, "GET", "/settings", None).await.1), (2048, "auto".to_string()));
    let n0 = starts(&r).len();
    // the base model is the loaded one: the engine restarts with the name's values, and the settings now carry them
    let (s, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("wide", json!({})))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(seen(&v)["model"], "a.gguf");
    let st = starts(&r);
    assert_eq!(st.len(), n0 + 1, "one restart: {st:?}");
    assert_eq!(st.last().unwrap(), &("a.gguf".to_string(), 8192, "generic".to_string()));
    assert_eq!(settings(api(p, "GET", "/settings", None).await.1), (8192, "generic".to_string()));
    // the same values again: no restart
    let (s, _) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("wide", json!({})))).await;
    assert_eq!(s, 200);
    assert_eq!(starts(&r).len(), n0 + 1, "nothing to change");
    // a name on another model: the swap that follows loads the base with the name's context size; a value the name does not set stays
    std::fs::write(r.dir.join("models").join("b.gguf"), MAGIC).unwrap();
    assert_eq!(api(p, "PUT", "/named-models/other", Some(json!({ "base": "b.gguf", "ctx": 4096 }))).await.0, 200);
    let (s, v) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("other", json!({})))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(seen(&v)["model"], "b.gguf");
    let st = starts(&r);
    assert_eq!(st.len(), n0 + 2, "{st:?}");
    assert_eq!(st.last().unwrap(), &("b.gguf".to_string(), 4096, "generic".to_string()));
    // a plain request never changes them
    let (s, _) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("b.gguf", json!({})))).await;
    assert_eq!(s, 200);
    assert_eq!(starts(&r).len(), n0 + 2);
    assert_eq!(settings(api(p, "GET", "/settings", None).await.1), (4096, "generic".to_string()));
    // the template alone, back to auto, on the loaded model
    assert_eq!(api(p, "PUT", "/named-models/plain", Some(json!({ "base": "b.gguf", "template": "auto" }))).await.0, 200);
    let (s, _) = key_call(p, "POST", "/v1/chat/completions", Some(chat_body("plain", json!({})))).await;
    assert_eq!(s, 200);
    assert_eq!(starts(&r).last().unwrap(), &("b.gguf".to_string(), 4096, "auto".to_string()));
    // the Anthropic and Ollama routes go through the same path
    let (s, _) = key_call(p, "POST", "/v1/messages", Some(json!({ "model": "wide", "max_tokens": 8, "messages": [{ "role": "user", "content": "hi" }] }))).await;
    assert_eq!(s, 200);
    assert_eq!(starts(&r).last().unwrap(), &("a.gguf".to_string(), 8192, "generic".to_string()));
    let (s, _) = key_call(p, "POST", "/api/chat", Some(json!({ "model": "other", "stream": false, "messages": [{ "role": "user", "content": "hi" }] }))).await;
    assert_eq!(s, 200);
    assert_eq!(starts(&r).last().unwrap(), &("b.gguf".to_string(), 4096, "generic".to_string()));
}
