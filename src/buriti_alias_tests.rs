//! A19-BURITI-1: the `/v1` model name `buriti` means "the model that is loaded now" on EVERY route (OpenAI chat, completions,
//! responses, embeddings; Anthropic messages; Ollama chat and generate), never a swap and never a 404; with nothing loaded the answer
//! is a clear error (OpenAI routes: 409 with `code: no_model_loaded`). Fake engine, real HTTP server (same rig as `anthropic_http_tests`).
//!
//! Planted bugs (`BURITI_PLANT_A19_BURITI=<n>`, read from the environment, run from the compiled test executable): 1 = `buriti` is an
//! ordinary unknown name again (the OpenAI routes answer 404, as before); 2 = with nothing loaded `buriti` is accepted silently.
//! Each must make `buriti_means_the_loaded_model_on_every_route` or `buriti_with_nothing_loaded_is_a_coded_error` fail.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

struct Fake {
    chats: Mutex<usize>,
    completions: Mutex<usize>,
}

fn sse(chunks: &[Value]) -> ByteStream {
    let mut v: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = chunks.iter().map(|c| Ok(Bytes::from(format!("data: {c}\n\n")))).collect();
    v.push(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
    Box::pin(stream::iter(v))
}

#[async_trait]
impl Engine for Fake {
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
        *self.chats.lock().unwrap() += 1;
        Ok(sse(&[
            json!({ "choices": [{ "index": 0, "delta": { "content": "ok" }, "finish_reason": null }] }),
            json!({ "choices": [{ "index": 0, "delta": { "content": "" }, "finish_reason": "stop" }], "usage": { "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4 } }),
        ]))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        *self.completions.lock().unwrap() += 1;
        Ok(sse(&[json!({ "choices": [{ "index": 0, "text": "ok", "finish_reason": "stop" }], "usage": { "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4 } })]))
    }
}

const KEY: &str = "testkey";

async fn rig(model: &str) -> (u16, Arc<Fake>) {
    let fake = Arc::new(Fake { chats: Mutex::new(0), completions: Mutex::new(0) });
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-alias-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let settings = Settings { engine_kind: "native".into(), model: model.into(), ctx_size: 4096, ..Settings::default() };
    let engine: Arc<dyn Engine> = fake.clone();
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    (port, fake)
}

async fn post(port: u16, path: &str, body: &Value) -> (u16, String) {
    let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap();
    let r = c
        .post(format!("http://127.0.0.1:{port}{path}"))
        .header("Authorization", format!("Bearer {KEY}"))
        .header("x-api-key", KEY)
        .header("anthropic-version", "2023-06-01")
        .header("Content-Type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .expect("request");
    (r.status().as_u16(), r.text().await.expect("body"))
}

/// (route, body) of every route that takes a model name and runs it, with `name` as the model.
fn bodies(name: &str) -> Vec<(&'static str, Value)> {
    let msgs = json!([{ "role": "user", "content": "hi" }]);
    vec![
        ("/v1/chat/completions", json!({ "model": name, "messages": msgs })),
        ("/v1/completions", json!({ "model": name, "prompt": "hi" })),
        ("/v1/responses", json!({ "model": name, "input": "hi" })),
        ("/v1/messages", json!({ "model": name, "max_tokens": 16, "messages": msgs })),
        ("/api/chat", json!({ "model": name, "messages": msgs, "stream": false })),
        ("/api/generate", json!({ "model": name, "prompt": "hi", "stream": false })),
    ]
}

#[tokio::test]
async fn buriti_means_the_loaded_model_on_every_route() {
    let (port, fake) = rig("local-model").await;
    for name in ["buriti", "BURITI", " buriti "] {
        for (route, body) in bodies(name) {
            let (status, text) = post(port, route, &body).await;
            assert_eq!(status, 200, "{route} with model {name:?}: {text}");
        }
    }
    // 3 spellings x (chat completions, responses, messages, ollama chat, ollama generate) reach `chat`; completions reach `complete`
    // (the exact split depends on the route, so only "something ran on every request" is asserted)
    assert!(*fake.chats.lock().unwrap() + *fake.completions.lock().unwrap() >= 18, "every request reached the loaded engine");
    // embeddings: `buriti` is the chat model, not an unknown name (the fake engine cannot embed: any answer but a 404 is the proof)
    for name in ["buriti", "BURITI"] {
        let (status, text) = post(port, "/v1/embeddings", &json!({ "model": name, "input": "hi" })).await;
        assert_ne!(status, 404, "embeddings with model {name:?}: {text}");
        assert!(!text.contains("model_not_found"), "{text}");
    }
    // the rule is not "any name is accepted": a name that is not installed is still a 404 on the OpenAI route
    let (status, text) = post(port, "/v1/chat/completions", &json!({ "model": "no-such-model.gguf", "messages": [{ "role": "user", "content": "hi" }] })).await;
    assert_eq!(status, 404, "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["error"]["code"], "model_not_installed");
}

#[tokio::test]
async fn buriti_with_nothing_loaded_is_a_coded_error() {
    let (port, fake) = rig("").await;
    // the OpenAI routes: 409 with the stable code
    for (route, body) in bodies("buriti").into_iter().take(3) {
        let (status, text) = post(port, route, &body).await;
        assert_eq!(status, 409, "{route}: {text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["error"]["code"], "no_model_loaded", "{route}: {text}");
        assert!(v["error"]["message"].as_str().unwrap().contains("no model is loaded"), "{text}");
    }
    let (status, text) = post(port, "/v1/embeddings", &json!({ "model": "buriti", "input": "hi" })).await;
    assert_eq!(status, 409, "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["error"]["code"], "no_model_loaded", "{text}");
    // Anthropic and Ollama keep their own error shapes, but say the same thing and never run anything
    for (route, body) in bodies("buriti").into_iter().skip(3) {
        let (status, text) = post(port, route, &body).await;
        assert!(status >= 400, "{route}: {status} {text}");
        assert!(text.contains("no model is loaded"), "{route}: {text}");
    }
    assert_eq!(*fake.chats.lock().unwrap() + *fake.completions.lock().unwrap(), 0, "nothing reached the engine");
}

/// The reserved name is the same one `named_models` refuses and the one `v1_swap::resolve` answers (they cannot drift apart).
#[test]
fn the_alias_constant_is_the_reserved_name() {
    assert_eq!(crate::v1_swap::LOADED_ALIAS, "buriti");
    assert!(crate::named_models::check_name(crate::v1_swap::LOADED_ALIAS).is_err());
    let paths = Paths { home: std::env::temp_dir(), models: std::env::temp_dir().join("buriti-alias-none"), engine_dir: std::env::temp_dir(), history: std::env::temp_dir(), settings_file: std::env::temp_dir().join("s.json") };
    let loaded = Settings { model: "m.gguf".into(), ..Settings::default() };
    assert_eq!(crate::v1_swap::resolve_with(&paths, &loaded, Some("Buriti"), false), Ok(crate::v1_swap::Resolved::Current));
    assert_eq!(crate::v1_swap::resolve_with(&paths, &Settings::default(), Some("buriti"), false), Err(crate::v1_swap::SwapErr::NoModel));
}
