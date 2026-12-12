//! D234 through the real HTTP server with a fake engine: what the engine receives when the conversation does not fit, for the web chat
//! (`/api/chat`), `/v1/chat/completions`, `/v1/messages` and the Ollama `/api/chat`, with the policy on every setting, an engine that counts
//! tokens exactly and one that cannot (llama.cpp). No model.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatMsg, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

/// An engine that records what it is asked. `exact` = it counts tokens itself (the own engine): 1 token per 4 characters and 4 per message
/// (the numbers do not matter, only that it differs from `ctxpolicy::estimate`).
struct Fake {
    exact: bool,
    counted: std::sync::atomic::AtomicUsize,
    asked: Mutex<Vec<Vec<ChatMsg>>>,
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
        self.asked.lock().unwrap().push(req.messages);
        let c = json!({ "choices": [{ "index": 0, "delta": { "content": "ok" }, "finish_reason": "stop" }], "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 } });
        let chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = vec![Ok(Bytes::from(format!("data: {c}\n\n"))), Ok(Bytes::from_static(b"data: [DONE]\n\n"))];
        Ok(Box::pin(stream::iter(chunks)))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    fn count_prompt_tokens(&self, messages: &[ChatMsg], _thinking: bool) -> Option<usize> {
        self.counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.exact.then(|| messages.iter().map(|m| m.content.len() / 4 + 4).sum())
    }
}

async fn rig(exact: bool, ctx: u32, policy: &str) -> (u16, Arc<Fake>) {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-ctxp-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake { exact, counted: Default::default(), asked: Mutex::new(vec![]) });
    let engine: Arc<dyn Engine> = fake.clone();
    let settings = Settings { engine_kind: "native".into(), model: "fake.gguf".into(), ctx_size: ctx, context_overflow: policy.into(), ..Settings::default() };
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
    (port, fake)
}

async fn post(port: u16, path: &str, body: &Value) -> (u16, Option<String>, String) {
    post_as(port, path, body, path == WEB).await
}

/// `web` = the web page's chat (it carries the session token); without it `/api/chat` is the Ollama format.
async fn post_as(port: u16, path: &str, body: &Value, web: bool) -> (u16, Option<String>, String) {
    let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap();
    let mut rb = c.post(format!("http://127.0.0.1:{port}{path}")).header("Authorization", "Bearer testkey").header("x-api-key", "testkey").header("anthropic-version", "2023-06-01").json(body);
    if web {
        rb = rb.header("X-Buriti-Token", "t");
    }
    let r = rb.send().await.expect("request");
    let (st, dropped) = (r.status().as_u16(), r.headers().get(crate::ctxpolicy::HEADER).map(|v| v.to_str().unwrap().to_string()));
    (st, dropped, r.text().await.expect("body"))
}

/// system + `n` turns of a 40-character question and a 40-character answer, then a last question: each message about 14 tokens
/// by the exact counter (40 / 4 + 4) and about 16 by the estimate (40 / 3.5 rounded up is 12, plus 4).
fn convo(n: usize) -> Vec<Value> {
    let mut v = vec![json!({ "role": "system", "content": "You are a careful assistant, answer briefly" })];
    for i in 0..n {
        v.push(json!({ "role": "user", "content": format!("question number {i:03} {}", "q".repeat(21)) }));
        v.push(json!({ "role": "assistant", "content": format!("answer number {i:03} {}", "a".repeat(23)) }));
    }
    v.push(json!({ "role": "user", "content": format!("the last question {}", "z".repeat(22)) }));
    v
}

fn sent(fake: &Fake) -> Vec<String> {
    fake.asked.lock().unwrap().last().expect("the engine was asked").iter().map(|m| m.content.clone()).collect()
}

const WEB: &str = "/api/chat";
const V1: &str = "/v1/chat/completions";

#[tokio::test]
async fn window_drops_whole_old_turns_on_every_route_and_says_so() {
    for exact in [true, false] {
        // ctx 512, the answer may take 128: a budget of 384 tokens; 30 turns do not fit
        let (port, fake) = rig(exact, 512, "window").await;
        for path in [WEB, V1] {
            let body = json!({ "messages": convo(30), "max_tokens": 128, "stream": false });
            let (st, dropped, text) = post(port, path, &body).await;
            assert_eq!(st, 200, "{path} {text}");
            let n: usize = dropped.unwrap_or_else(|| panic!("{path} exact={exact}: no {} header", crate::ctxpolicy::HEADER)).parse().unwrap();
            let kept = sent(&fake);
            assert_eq!(kept.len() + n, 62, "{path}: kept + dropped = what was sent ({kept:?})");
            assert!(n >= 2 && n % 2 == 0, "whole turns: {n}");
            assert_eq!(kept[0], "You are a careful assistant, answer briefly", "{path}: the system prompt stays");
            assert!(kept.last().unwrap().starts_with("the last question"), "{path}: the last user message stays");
            assert!(kept[1].starts_with("question number"), "{path}: it starts at a turn, not at an answer");
            // the oldest went, the newest turns stayed
            assert!(!kept.iter().any(|m| m.starts_with("question number 000")), "{path}: the oldest turn is gone");
            assert!(kept.iter().any(|m| m.starts_with("answer number 029")), "{path}: the newest turn stays");
            let tokens: usize = if exact { kept.iter().map(|m| m.len() / 4 + 4).sum() } else { kept.iter().map(|m| crate::attach::estimate_tokens(m) + 4).sum::<usize>() + 3 };
            assert!(tokens <= 384, "{path}: {tokens} tokens do not fit the budget of 384");
            // not one turn too many dropped: one more would still fit
            assert!(tokens + 2 * if exact { 14 } else { 16 } > 384, "{path}: {tokens} is far under the budget; too much was dropped");
        }
    }
}

#[tokio::test]
async fn a_conversation_that_fits_is_sent_untouched_and_without_the_header() {
    let (port, fake) = rig(true, 4096, "window").await;
    for path in [WEB, V1] {
        let (st, dropped, text) = post(port, path, &json!({ "messages": convo(5) })).await;
        assert_eq!((st, dropped.clone()), (200, None), "{path} {text}");
        assert_eq!(sent(&fake).len(), 12);
    }
}

#[tokio::test]
async fn middle_keeps_the_first_turn() {
    let (port, fake) = rig(true, 512, "middle").await;
    let (st, dropped, text) = post(port, V1, &json!({ "messages": convo(30), "max_tokens": 128 })).await;
    assert_eq!(st, 200, "{text}");
    assert!(dropped.is_some());
    let kept = sent(&fake);
    assert_eq!(kept[0], "You are a careful assistant, answer briefly");
    assert!(kept[1].starts_with("question number 000"), "the first turn stays: {kept:?}");
    assert!(kept[2].starts_with("answer number 000"));
    assert!(!kept.iter().any(|m| m.starts_with("question number 001")), "the second turn is gone");
    assert!(kept.iter().any(|m| m.starts_with("answer number 029")), "the newest stays");
    assert!(kept.last().unwrap().starts_with("the last question"));
}

#[tokio::test]
async fn stop_refuses_with_a_clear_error_and_sends_nothing() {
    let (port, fake) = rig(true, 512, "stop").await;
    let (st, dropped, text) = post(port, V1, &json!({ "messages": convo(30), "max_tokens": 128 })).await;
    assert_eq!((st, dropped), (400, None), "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("does not fit in the context") && msg.contains("the limit is 384"), "{msg}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "the OpenAI error shape");
    // the web chat gets the coded error the page translates
    let (st, _, text) = post(port, WEB, &json!({ "messages": convo(30), "max_tokens": 128 })).await;
    assert_eq!(st, 400);
    assert_eq!(crate::errcode::code_of(&text).as_deref(), Some("err_ctx_full"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty(), "nothing reached the engine");
    // a conversation that fits still works
    let (st, _, text) = post(port, V1, &json!({ "messages": convo(3) })).await;
    assert_eq!(st, 200, "{text}");
}

#[tokio::test]
async fn the_other_api_formats_use_the_same_policy() {
    let (port, fake) = rig(true, 512, "window").await;
    // Anthropic format: the system prompt is a field of its own
    let msgs: Vec<Value> = convo(30).into_iter().skip(1).collect();
    let (st, _, text) = post(port, "/v1/messages", &json!({ "model": "fake.gguf", "max_tokens": 128, "system": "You are a careful assistant, answer briefly", "messages": msgs })).await;
    assert_eq!(st, 200, "{text}");
    let kept = sent(&fake);
    assert!(kept.len() < 62, "{}", kept.len());
    assert_eq!(kept[0], "You are a careful assistant, answer briefly");
    assert!(kept.last().unwrap().starts_with("the last question"));
    // Ollama format
    let (st, _, text) = post_as(port, "/api/chat", &json!({ "model": "fake.gguf", "stream": false, "options": { "num_predict": 128 }, "messages": convo(30) }), false).await;
    assert_eq!(st, 200, "{text}");
    let kept = sent(&fake);
    assert!(kept.len() < 62 && kept[0].starts_with("You are"), "{}", kept.len());
}

#[tokio::test]
async fn the_policy_comes_from_the_setting_and_a_bad_value_is_the_default() {
    let (port, fake) = rig(true, 512, "banana").await; // not sanitised here: parse() must still fall back
    let (st, dropped, text) = post(port, V1, &json!({ "messages": convo(30), "max_tokens": 128 })).await;
    assert_eq!(st, 200, "{text}");
    assert!(dropped.is_some());
    assert!(sent(&fake).len() < 62);
}

#[tokio::test]
async fn a_short_chat_never_runs_the_tokenizer() {
    use std::sync::atomic::Ordering::SeqCst;
    let (port, fake) = rig(true, 4096, "window").await;
    let (st, _, text) = post(port, V1, &json!({ "messages": convo(3) })).await;
    assert_eq!(st, 200, "{text}");
    assert_eq!(fake.counted.load(SeqCst), 0, "bytes alone prove it fits: no count");
    // a long one does count (and is cut)
    let (st, dropped, _) = post(port, V1, &json!({ "messages": convo(150), "max_tokens": 128 })).await;
    assert_eq!(st, 200);
    assert!(fake.counted.load(SeqCst) > 0 && dropped.is_some());
}
