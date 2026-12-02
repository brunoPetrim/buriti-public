//! D91 through the real HTTP server (axum) with a fake engine: what is refused (and never reaches the engine), what the engine
//! is asked for, and the response shapes, streamed or not. No model needed.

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

/// Answers with two chunks; like the own engine, it only reports `logprobs` when asked. Records what it was asked.
#[derive(Default)]
struct Fake {
    asked: Mutex<Vec<Option<usize>>>,
}

fn answer(chat: bool, logprobs: Option<usize>) -> ByteStream {
    let chunk = |text: &str, finish: Option<&str>, tok: &str| {
        let mut choice = if chat { json!({ "index": 0, "delta": { "content": text }, "finish_reason": finish }) } else { json!({ "index": 0, "text": text, "finish_reason": finish }) };
        if let Some(n) = logprobs {
            let top: Vec<Value> = (0..n.max(1)).map(|i| json!({ "token": format!("t{i}"), "logprob": -1.0, "bytes": [] })).collect();
            choice["logprobs"] = if chat {
                json!({ "content": [{ "token": tok, "logprob": -0.5, "bytes": tok.as_bytes(), "top_logprobs": top }] })
            } else {
                json!({ "tokens": [tok], "token_logprobs": [-0.5], "top_logprobs": [{}], "text_offset": [0] })
            };
        }
        Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {}\n\n", json!({ "choices": [choice] }))))
    };
    Box::pin(stream::iter(vec![chunk("a", None, "a"), chunk("b", Some("stop"), "b"), Ok(Bytes::from_static(b"data: [DONE]\n\n"))]))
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
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.asked.lock().unwrap().push(req.sampling.logprobs);
        Ok(answer(true, req.sampling.logprobs))
    }
    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        self.asked.lock().unwrap().push(req.sampling.logprobs);
        Ok(answer(false, req.sampling.logprobs))
    }
    fn tool_support(&self) -> crate::tools::ToolSupport {
        crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None })
    }
}

async fn rig() -> (u16, Arc<Fake>) {
    let dir = std::env::temp_dir().join(format!("buriti-logprobs-test-{}-{}", std::process::id(), rand_suffix()));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake::default());
    let engine: Arc<dyn Engine> = fake.clone();
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { engine_kind: "native".into(), ..Settings::default() }),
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
    (port, fake)
}

fn rand_suffix() -> u64 {
    let mut b = [0u8; 8];
    let _ = getrandom::fill(&mut b);
    u64::from_le_bytes(b)
}

async fn post(port: u16, path: &str, body: Value) -> (u16, String) {
    let r = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{port}{path}"))
        .header("Authorization", "Bearer testkey")
        .json(&body)
        .send()
        .await
        .expect("request");
    (r.status().as_u16(), r.text().await.expect("body"))
}

fn events(sse: &str) -> Vec<Value> {
    sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|j| serde_json::from_str(j).ok()).collect()
}

const CHAT: &str = "/v1/chat/completions";
const COMPL: &str = "/v1/completions";

fn chat(extra: Value) -> Value {
    let mut b = json!({ "messages": [{ "role": "user", "content": "hi" }] });
    b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    b
}

#[tokio::test]
async fn invalid_and_unsupported_requests_are_refused_before_the_engine() {
    let (port, fake) = rig().await;
    let tools = json!([{ "type": "function", "function": { "name": "f", "parameters": { "type": "object", "properties": {} } } }]);
    for (path, body, word) in [
        (CHAT, chat(json!({ "logprobs": true, "top_logprobs": 21 })), "top_logprobs"),
        (CHAT, chat(json!({ "top_logprobs": 2 })), "logprobs: true"),
        (CHAT, chat(json!({ "logprobs": 3 })), "true or false"),
        (CHAT, chat(json!({ "logprobs": true, "tools": tools.clone() })), "tools"),
        (COMPL, json!({ "prompt": "x", "logprobs": 6 }), "0 to 5"),
        (COMPL, json!({ "prompt": "x", "logprobs": true }), "0 to 5"),
        (COMPL, json!({ "prompt": "x", "top_logprobs": 2 }), "chat/completions"),
        (COMPL, json!({ "prompt": "x", "logprobs": 1, "echo": true }), "echo"),
    ] {
        let (status, text) = post(port, path, body.clone()).await;
        assert_eq!(status, 400, "{body}: {text}");
        let msg = serde_json::from_str::<Value>(&text).unwrap()["error"]["message"].as_str().unwrap().to_string();
        assert!(msg.contains(word), "{body}: {msg}");
    }
    assert!(fake.asked.lock().unwrap().is_empty(), "nothing refused reaches the engine");
    // tool_choice "none" parses no call, so the combination is fine
    let (status, text) = post(port, CHAT, chat(json!({ "logprobs": true, "tools": tools, "tool_choice": "none" }))).await;
    assert_eq!(status, 200, "{text}");
}

#[tokio::test]
async fn chat_shape_streamed_and_not() {
    let (port, fake) = rig().await;
    let (status, text) = post(port, CHAT, chat(json!({}))).await;
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert!(v["choices"][0].get("logprobs").is_none(), "without logprobs the response is as before: {v}");

    let (_, text) = post(port, CHAT, chat(json!({ "logprobs": true }))).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "ab");
    let content = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 2, "the entries of every chunk are kept: {v}");
    assert_eq!(content[1]["token"], "b");
    assert_eq!(content[0]["top_logprobs"], json!([]), "no top_logprobs asked: cut even if the engine sends one");

    let (_, text) = post(port, CHAT, chat(json!({ "logprobs": true, "top_logprobs": 3, "stream": true }))).await;
    let with: Vec<Value> = events(&text).into_iter().filter(|e| e["choices"][0]["logprobs"].is_object()).collect();
    assert_eq!(with.len(), 2, "{text}");
    assert_eq!(with[0]["choices"][0]["delta"]["content"], "a");
    assert_eq!(with[0]["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array().unwrap().len(), 3);
    assert!(text.trim_end().ends_with("data: [DONE]"));
    assert_eq!(*fake.asked.lock().unwrap(), vec![None, Some(0), Some(3)]);
}

#[tokio::test]
async fn legacy_completion_shape_streamed_and_not() {
    let (port, fake) = rig().await;
    let (_, text) = post(port, COMPL, json!({ "prompt": "x" })).await;
    assert!(serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["logprobs"].is_null());
    let (_, text) = post(port, COMPL, json!({ "prompt": "x", "logprobs": 0 })).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"], json!(["a", "b"]), "{v}");
    assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(lp["text_offset"].as_array().unwrap().len(), 2);
    let (_, text) = post(port, COMPL, json!({ "prompt": "x", "logprobs": 5, "stream": true })).await;
    let tokens: Vec<Value> = events(&text).iter().filter_map(|e| e["choices"][0]["logprobs"]["tokens"][0].as_str().map(Value::from)).collect();
    assert_eq!(tokens, vec![json!("a"), json!("b")], "{text}");
    assert_eq!(*fake.asked.lock().unwrap(), vec![None, Some(0), Some(5)]);
}
