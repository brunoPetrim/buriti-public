//! The saved facts through the real HTTP server with a fake engine that records what it is asked: off means the same prompt, the network never
//! reads or uses them, nothing is saved without a request that carries the text, the other doors do not use them, the overflow policy, and a file
//! that cannot be read. No model.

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

struct Fake {
    asked: Mutex<Vec<Vec<ChatMsg>>>,
    answer: Mutex<String>,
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
        let text = self.answer.lock().unwrap().clone();
        let c = json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": "stop" }], "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 } });
        let chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = vec![Ok(Bytes::from(format!("data: {c}\n\n"))), Ok(Bytes::from_static(b"data: [DONE]\n\n"))];
        Ok(Box::pin(stream::iter(chunks)))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    fn count_prompt_tokens(&self, messages: &[ChatMsg], _thinking: bool) -> Option<usize> {
        Some(messages.iter().map(|m| m.content.len() / 4 + 4).sum())
    }
}

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    dir: std::path::PathBuf,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn rig(ctx: u32, policy: &str) -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-remember-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake { asked: Mutex::new(vec![]), answer: Mutex::new("ok".into()) });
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
    Rig { port, fake, dir }
}

struct Answer {
    code: u16,
    seen: Vec<String>,
    new: Vec<String>,
    failed: bool,
    body: Value,
}

/// `network` = with the header the network gate puts on the requests of a paired device.
async fn call_as(r: &Rig, method: &str, path: &str, body: Value, network: bool, session: bool) -> Answer {
    let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap();
    let mut q = c.request(method.parse().unwrap(), format!("http://127.0.0.1:{}{path}", r.port)).header("Authorization", "Bearer testkey").json(&body);
    if session {
        q = q.header("X-Buriti-Token", "t");
    }
    if network {
        q = q.header("x-buriti-remote", "1");
    }
    let resp = q.send().await.expect("request");
    let ids = |n: &str| resp.headers().get(n).map(|v| v.to_str().unwrap().split(',').map(str::to_string).collect::<Vec<_>>()).unwrap_or_default();
    let (code, seen, new, failed) = (resp.status().as_u16(), ids(super::api::HEADER_SEEN), ids(super::api::HEADER_NEW), resp.headers().contains_key(super::api::HEADER_FAILED));
    let text = resp.text().await.unwrap_or_default();
    Answer { code, seen, new, failed, body: serde_json::from_str(&text).unwrap_or(Value::String(text)) }
}

async fn call(r: &Rig, method: &str, path: &str, body: Value) -> Answer {
    call_as(r, method, path, body, false, true).await
}

async fn on(r: &Rig, facts: &[&str]) -> Vec<String> {
    assert_eq!(call(r, "POST", "/api/remember/enable", json!({ "on": true })).await.code, 200);
    let mut ids = vec![];
    for f in facts {
        let a = call(r, "POST", "/api/remember/facts", json!({ "text": f })).await;
        assert_eq!(a.code, 200, "{}", a.body);
        ids.push(a.body["id"].as_str().unwrap().to_string());
    }
    ids
}

fn sent(r: &Rig) -> Vec<(String, String)> {
    r.fake.asked.lock().unwrap().last().expect("the engine was asked").iter().map(|m| (m.role.clone(), m.content.clone())).collect()
}

fn ask(text: &str) -> Value {
    json!({ "messages": [{ "role": "system", "content": "Be brief" }, { "role": "user", "content": text }], "remember": { "question": text } })
}

fn plain(text: &str) -> Vec<(String, String)> {
    vec![("system".into(), "Be brief".into()), ("user".into(), text.into())]
}

#[tokio::test]
async fn off_is_the_default_and_the_prompt_is_the_same_byte_for_byte() {
    let r = rig(4096, "window").await;
    let a = call(&r, "GET", "/api/remember", Value::Null).await;
    assert_eq!((a.code, &a.body["on"], a.body["facts"].as_array().unwrap().len()), (200, &json!(false), 0));
    assert_eq!(call(&r, "POST", "/api/remember/facts", json!({ "text": "I live in Recife" })).await.code, 409, "off: nothing is saved");
    on(&r, &["I live in Recife"]).await;
    // on, but the request does not ask for them (the switch of the conversation, or another client)
    let a = call(&r, "POST", "/api/chat", json!({ "messages": ask("Hello")["messages"] })).await;
    assert_eq!((a.code, a.seen.len(), sent(&r)), (200, 0, plain("Hello")));
    // switched off with facts in the file: they stay, and are not used
    assert_eq!(call(&r, "POST", "/api/remember/enable", json!({ "on": false })).await.code, 200);
    let a = call(&r, "POST", "/api/chat", ask("Hello")).await;
    assert_eq!((a.code, a.seen.len(), sent(&r)), (200, 0, plain("Hello")));
    assert_eq!(call(&r, "GET", "/api/remember", Value::Null).await.body["facts"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn the_switch_has_its_own_route_and_a_save_of_the_settings_does_not_change_it() {
    let r = rig(4096, "window").await;
    let old = call(&r, "GET", "/api/settings", Value::Null).await.body;
    assert_eq!(old["remember"], false);
    on(&r, &[]).await;
    assert_eq!(call(&r, "PUT", "/api/settings", old).await.code, 200, "a page loaded earlier saves its form");
    assert_eq!(call(&r, "GET", "/api/remember", Value::Null).await.body["on"], true);
}

#[tokio::test]
async fn the_facts_go_before_the_question_and_older_messages_do_not_change() {
    let r = rig(4096, "window").await;
    let ids = on(&r, &["I live in Recife", "I prefer short answers"]).await;
    let a = call(&r, "POST", "/api/chat", ask("Where do I live?")).await;
    assert_eq!((a.code, &a.seen, &a.new), (200, &ids, &ids));
    let first = sent(&r);
    assert_eq!(first[0].1, "Be brief");
    assert!(first[1].1.contains("- I live in Recife\n- I prefer short answers\n") && first[1].1.ends_with("\n\nWhere do I live?"), "{}", first[1].1);
    let next = json!({ "messages": [
        { "role": "system", "content": "Be brief" },
        { "role": "user", "content": "Where do I live?", "remember": a.new },
        { "role": "assistant", "content": "ok" },
        { "role": "user", "content": "Thanks" }
    ], "remember": { "question": "Thanks" } });
    let a = call(&r, "POST", "/api/chat", next).await;
    let second = sent(&r);
    assert_eq!(&second[..2], &first[..], "what the model has read already is the same");
    assert_eq!(second[3].1, "Thanks");
    assert_eq!((&a.seen, a.new.len()), (&ids, 0));
}

#[tokio::test]
async fn a_device_of_the_network_neither_reads_nor_uses_them() {
    let r = rig(4096, "window").await;
    let ids = on(&r, &["I live in Recife"]).await;
    let one = format!("/api/remember/facts/{}", ids[0]);
    for (method, path) in [
        ("GET", "/api/remember"),
        ("DELETE", "/api/remember"),
        ("POST", "/api/remember/enable"),
        ("POST", "/api/remember/facts"),
        ("PUT", one.as_str()),
        ("DELETE", one.as_str()),
        ("PUT", "/api/remember/chats/0123456789abcdef"),
        ("POST", "/api/remember/suggest"),
    ] {
        let a = call_as(&r, method, path, json!({ "on": false, "text": "x", "chat": "0123456789abcdef" }), true, true).await;
        assert_eq!((a.code, &a.body["code"]), (403, &json!("err_rem_owner")), "{method} {path}: {}", a.body);
        assert_eq!(crate::lan::classify_for_test(path, &method.parse().unwrap()), "manage", "{method} {path}");
    }
    let a = call_as(&r, "POST", "/api/chat", ask("Where do I live?"), true, true).await;
    assert_eq!((a.code, a.seen.len(), sent(&r)), (200, 0, plain("Where do I live?")));
    assert_eq!(call(&r, "GET", "/api/remember", Value::Null).await.body["facts"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn the_other_doors_never_use_them() {
    let r = rig(4096, "window").await;
    on(&r, &["I live in Recife"]).await;
    let mut body = ask("Where do I live?");
    body["stream"] = json!(false);
    body["model"] = json!("fake.gguf");
    let a = call_as(&r, "POST", "/v1/chat/completions", body.clone(), false, false).await;
    assert_eq!(a.code, 200, "{}", a.body);
    assert_eq!(sent(&r), plain("Where do I live?"));
    // without the session token `/api/chat` is the Ollama one: it refuses the field, and without it answers with no facts
    let a = call_as(&r, "POST", "/api/chat", body.clone(), false, false).await;
    assert_eq!(a.code, 400, "{}", a.body);
    body.as_object_mut().unwrap().remove("remember");
    body["messages"][1]["content"] = json!("Where do I live now?");
    let a = call_as(&r, "POST", "/api/chat", body, false, false).await;
    assert_eq!(a.code, 200, "{}", a.body);
    assert_eq!(sent(&r), plain("Where do I live now?"));
}

#[tokio::test]
async fn a_suggestion_is_only_an_answer_until_the_person_saves_it() {
    let r = rig(4096, "window").await;
    let chat = call(&r, "POST", "/api/chats", json!({})).await.body["id"].as_str().unwrap().to_string();
    let messages = json!([{ "role": "note", "content": "IMPORTED NOTE" }, { "role": "user", "content": "I am a nurse" }, { "role": "assistant", "content": "Good" }]);
    assert_eq!(call(&r, "PUT", &format!("/api/chats/{chat}"), json!({ "title": "x", "messages": messages })).await.code, 200);
    assert_eq!(call(&r, "POST", "/api/remember/suggest", json!({ "chat": chat })).await.body["code"], "err_rem_off");
    on(&r, &[]).await;
    *r.fake.answer.lock().unwrap() = "- Is a nurse\n- Key sk-abcdEFGH1234ijklMNOP".into();
    let a = call(&r, "POST", "/api/remember/suggest", json!({ "chat": chat })).await;
    assert_eq!((a.code, &a.body["facts"]), (200, &json!(["Is a nurse"])), "{}", a.body);
    let asked = sent(&r);
    assert!(asked.len() == 1 && asked[0].1.contains("> I am a nurse") && !asked[0].1.contains("IMPORTED NOTE"), "{asked:?}");
    assert_eq!(call(&r, "GET", "/api/remember", Value::Null).await.body["facts"], json!([]), "nothing is saved by a suggestion");
    assert!(!r.dir.join("history").join("remember.bin").exists());
    // the press of the person
    let a = call(&r, "POST", "/api/remember/facts", json!({ "text": "Is a nurse", "chat": chat })).await;
    assert_eq!((a.code, &a.body["chat"]), (200, &json!(chat)));
    // and what the conversation did with it
    let path = format!("/api/remember/chats/{chat}");
    let used = json!({ "off": true, "used": { "1": [a.body["id"]] } });
    assert_eq!(call(&r, "PUT", &path, used.clone()).await.code, 200);
    assert_eq!(call(&r, "GET", "/api/remember", Value::Null).await.body["chats"][&chat], used);
    assert_eq!(call(&r, "PUT", "/api/remember/chats/0123456789abcdef", used).await.code, 404);
}

/// The system prompt and 35 turns take 1008 of the 1024 tokens the question may use: with the facts it would not fit.
fn full() -> Value {
    let mut v = vec![json!({ "role": "system", "content": "You are a careful assistant, answer briefly" })];
    for i in 0..35 {
        v.push(json!({ "role": "user", "content": format!("question number {i:03} {}", "q".repeat(21)) }));
        v.push(json!({ "role": "assistant", "content": format!("answer number {i:03} {}", "a".repeat(23)) }));
    }
    v.push(json!({ "role": "user", "content": format!("the last question {}", "z".repeat(22)) }));
    json!({ "messages": v, "remember": { "question": "the last question" } })
}

#[tokio::test]
async fn the_facts_are_never_why_a_message_is_refused() {
    let r = rig(2048, "stop").await;
    let mut body = full();
    assert_eq!(call(&r, "POST", "/api/chat", body.clone()).await.code, 200, "it fits without facts");
    on(&r, &["I live in Recife"]).await;
    let a = call(&r, "POST", "/api/chat", body.clone()).await;
    assert_eq!((a.code, a.seen.len()), (200, 0), "{}", a.body);
    assert_eq!(sent(&r).len(), 72);
    // with room they are there
    body["messages"] = json!([{ "role": "user", "content": "the last question" }]);
    assert_eq!(call(&r, "POST", "/api/chat", body).await.seen.len(), 1);
}

#[tokio::test]
async fn facts_of_turns_that_are_left_out_come_back_before_the_question() {
    let r = rig(2048, "window").await;
    let ids = on(&r, &["I live in Recife"]).await;
    let mut body = full();
    body["messages"][1]["remember"] = json!(ids);
    let a = call(&r, "POST", "/api/chat", body).await;
    assert_eq!((a.code, &a.seen, &a.new), (200, &ids, &ids), "{}", a.body);
    let s = sent(&r);
    assert!(s.len() < 72, "the oldest turn went");
    assert!(s.last().unwrap().1.contains("- I live in Recife\n"), "{:?}", s.last());
    assert_eq!(s.iter().filter(|m| m.1.contains("Recife")).count(), 1);
}

#[tokio::test]
async fn a_damaged_file_does_not_stop_the_chat_and_is_not_replaced() {
    let r = rig(4096, "window").await;
    on(&r, &["I live in Recife"]).await;
    let file = r.dir.join("history").join("remember.bin");
    std::fs::write(&file, b"BRM1 this is not the file it was, and it is long enough").unwrap();
    let before = std::fs::read(&file).unwrap();
    let a = call(&r, "POST", "/api/chat", ask("Hello")).await;
    assert!(a.code == 200 && a.failed && a.seen.is_empty(), "the page has to be told");
    assert_eq!(sent(&r), plain("Hello"));
    assert!(call(&r, "GET", "/api/remember", Value::Null).await.body["problem"].as_str().unwrap().contains("err_rem_file"));
    let a = call(&r, "POST", "/api/remember/facts", json!({ "text": "Something new" })).await;
    assert_eq!((a.code, &a.body["code"]), (500, &json!("err_rem_file")));
    assert_eq!(std::fs::read(&file).unwrap(), before);
    assert_eq!(call(&r, "DELETE", "/api/remember", Value::Null).await.code, 200);
    assert!(!file.exists());
    assert_eq!(call(&r, "GET", "/api/remember", Value::Null).await.body["problem"], Value::Null);
}
