//! The Ollama-format API (`ollama.rs`) through the real HTTP server (axum) with a fake engine: exact NDJSON shape and field names,
//! streaming order, what is refused (and never reaches the engine), what the engine receives, key and Host checks, the name
//! collision test with the web interface's `/api/` routes, embeddings and the model routes. The last test (ignored) runs the
//! smallest own-engine model for real. `BURITI_PLANT_OLLAMA=<n>` plants a defect in the real code (see `planted`).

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

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Plain,
    /// `<think>why</think>Hi` as text
    Think,
    /// a Hermes tool call as text
    Tool,
    /// an error chunk after the first text
    Fails,
}

struct Seen {
    chat: Vec<ChatRequest>,
    completions: Vec<(String, Option<String>, Vec<String>)>,
    embeds: Vec<(Vec<String>, bool)>,
}

struct Fake {
    mode: Mutex<Mode>,
    seen: Mutex<Seen>,
}

fn chunk(text: &str, finish: Option<&str>) -> Value {
    json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": finish }] })
}

fn with_usage(mut c: Value, p: u64, n: u64) -> Value {
    c["usage"] = json!({ "prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n });
    c
}

fn sse(chunks: Vec<Value>) -> ByteStream {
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
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.seen.lock().unwrap().chat.push(req);
        let mode = *self.mode.lock().unwrap();
        Ok(sse(match mode {
            Mode::Plain => vec![chunk("Hel", None), chunk("lo", None), with_usage(chunk("", Some("stop")), 7, 2)],
            Mode::Think => vec![chunk("<think>wh", None), chunk("y</think>\n\nHi", None), with_usage(chunk("", Some("stop")), 7, 3)],
            Mode::Tool => vec![chunk("<tool_call>\n{\"name\": \"f\", ", None), chunk("\"arguments\": {\"a\": 1}}\n</tool_call>", None), with_usage(chunk("", Some("stop")), 9, 5)],
            Mode::Fails => vec![chunk("Hel", None), json!({ "error": { "message": "boom" } })],
        }))
    }
    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        self.seen.lock().unwrap().completions.push((req.prompt.clone(), req.suffix.clone(), req.stop.clone()));
        let c = |t: &str, f: Option<&str>| json!({ "choices": [{ "index": 0, "text": t, "finish_reason": f }] });
        Ok(sse(vec![c("ab", None), with_usage(c("c", Some("length")), 4, 2)]))
    }
    fn tool_support(&self) -> crate::tools::ToolSupport {
        crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None })
    }
    fn supports_constraint(&self) -> bool {
        true
    }
    async fn embed(&self, job: crate::embeddings::EmbedJob) -> Result<crate::embeddings::EmbedOutput, String> {
        self.seen.lock().unwrap().embeds.push((job.inputs.clone(), job.normalize));
        let v = if job.normalize { vec![0.6, 0.8] } else { vec![3.0, 4.0] };
        Ok(crate::embeddings::EmbedOutput { vectors: job.inputs.iter().map(|_| v.clone()).collect(), prompt_tokens: 5, pooling: crate::embeddings::Pooling::Mean, pooling_from_file: false, normalized: job.normalize })
    }
}

const KEY: &str = "testkey";

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    dir: std::path::PathBuf,
}

async fn rig_with(engine: Arc<dyn Engine>, settings: Settings, fake: Arc<Fake>) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-ollama-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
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
    Rig { port, fake, dir }
}

async fn rig() -> Rig {
    let fake = Arc::new(Fake { mode: Mutex::new(Mode::Plain), seen: Mutex::new(Seen { chat: vec![], completions: vec![], embeds: vec![] }) });
    let engine: Arc<dyn Engine> = fake.clone();
    let s = Settings { engine_kind: "native".into(), model: "fake.gguf".into(), ctx_size: 4096, ..Settings::default() };
    rig_with(engine, s, fake).await
}

fn gguf(dir: &std::path::Path, name: &str) {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&[0u8; 64]);
    std::fs::write(dir.join("models").join(name), b).unwrap();
}

struct Reply {
    status: u16,
    headers: reqwest::header::HeaderMap,
    text: String,
}

async fn call(port: u16, method: &str, path: &str, body: Option<Value>, auth: Option<(&str, &str)>) -> Reply {
    let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(20)).no_proxy().build().unwrap();
    let mut r = c.request(method.parse().unwrap(), format!("http://127.0.0.1:{port}{path}"));
    if let Some((h, v)) = auth {
        r = r.header(h, v);
    }
    if let Some(b) = body {
        r = r.json(&b);
    }
    let r = r.send().await.expect("request");
    let (status, headers) = (r.status().as_u16(), r.headers().clone());
    Reply { status, headers, text: r.text().await.expect("body") }
}

fn bearer() -> Option<(&'static str, &'static str)> {
    Some(("Authorization", "Bearer testkey"))
}

async fn post(port: u16, path: &str, body: Value) -> Reply {
    call(port, "POST", path, Some(body), bearer()).await
}

async fn get(port: u16, path: &str) -> Reply {
    call(port, "GET", path, None, bearer()).await
}

fn lines(text: &str) -> Vec<Value> {
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON ({e}): {l}"))).collect()
}

fn one(r: &Reply) -> Value {
    serde_json::from_str(&r.text).unwrap_or_else(|e| panic!("not JSON ({e}): {}", r.text))
}

fn chat_body(extra: Value) -> Value {
    let mut b = json!({ "model": "fake.gguf", "messages": [{ "role": "user", "content": "hi" }] });
    b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    b
}

fn has_error(r: &Reply, status: u16, word: &str) {
    assert_eq!(r.status, status, "{}", r.text);
    let v = one(r);
    let msg = v["error"].as_str().unwrap_or_else(|| panic!("the Ollama error shape is {{\"error\": \"...\"}}: {}", r.text));
    assert!(msg.to_lowercase().contains(&word.to_lowercase()), "`{word}` not in: {msg}");
    assert_eq!(v.as_object().unwrap().len(), 1, "only the `error` member: {}", r.text);
}

const DURATIONS: [&str; 5] = ["total_duration", "load_duration", "prompt_eval_duration", "eval_count", "eval_duration"];

// ------------------------------------------------------------------------------------------------ security

#[tokio::test]
async fn the_key_and_the_host_are_always_required() {
    let r = rig().await;
    let body = Some(chat_body(json!({})));
    // no key, wrong key, a key of another length, every route
    for (m, p) in [("POST", "/api/chat"), ("POST", "/api/generate"), ("GET", "/api/tags"), ("POST", "/api/show"), ("GET", "/api/ps"), ("GET", "/api/version"), ("POST", "/api/embed"), ("POST", "/api/embeddings"), ("POST", "/api/pull"), ("POST", "/api/create"), ("DELETE", "/api/delete")] {
        for auth in [None, Some(("Authorization", "Bearer wrong")), Some(("Authorization", "Bearer testkey2")), Some(("x-api-key", ""))] {
            let reply = call(r.port, m, p, body.clone(), auth).await;
            has_error(&reply, 401, "API key");
            assert!(!reply.text.contains(KEY));
        }
    }
    // both ways of sending the right key
    assert_eq!(call(r.port, "GET", "/api/version", None, Some(("Authorization", "Bearer testkey"))).await.status, 200);
    assert_eq!(call(r.port, "GET", "/api/version", None, Some(("x-api-key", "testkey"))).await.status, 200);
    // the web interface's session token is not a key for these routes (and the key is not a token for the web routes)
    has_error(&call(r.port, "GET", "/api/tags", None, Some(("x-buriti-token", "t"))).await, 401, "API key");
    assert_eq!(call(r.port, "GET", "/api/settings", None, bearer()).await.status, 401);
    // a Host that is not loopback (DNS rebinding)
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    let x = c.get(format!("http://127.0.0.1:{}/api/version", r.port)).header("Host", "evil.example").header("Authorization", "Bearer testkey").send().await.unwrap();
    assert_eq!(x.status().as_u16(), 401);
    assert!(x.text().await.unwrap().contains("Invalid Host"));
    // no CORS headers, not even on an answer
    let ok = get(r.port, "/api/version").await;
    assert!(ok.headers.keys().all(|k| !k.as_str().starts_with("access-control-")), "{:?}", ok.headers);
    assert!(!ok.text.contains(KEY));
}

// ------------------------------------------------------------------------------------------------ chat

#[tokio::test]
async fn chat_streams_ndjson_with_the_ollama_fields() {
    let r = rig().await;
    let reply = post(r.port, "/api/chat", chat_body(json!({}))).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    assert_eq!(reply.headers["content-type"], "application/x-ndjson");
    assert!(!reply.text.contains("data:"), "NDJSON, not SSE: {}", reply.text);
    let objs = lines(&reply.text);
    assert_eq!(objs.len(), 3, "{}", reply.text); // "Hel", "lo", the final object
    for o in &objs {
        assert_eq!(o["model"], "fake.gguf");
        assert!(o["created_at"].as_str().unwrap().ends_with('Z'));
        assert_eq!(o["message"]["role"], "assistant");
    }
    assert_eq!((objs[0]["message"]["content"].as_str(), objs[0]["done"].as_bool()), (Some("Hel"), Some(false)));
    assert_eq!((objs[1]["message"]["content"].as_str(), objs[1]["done"].as_bool()), (Some("lo"), Some(false)));
    let last = &objs[2];
    assert_eq!(last["done"], true);
    assert_eq!(last["done_reason"], "stop");
    assert_eq!(last["message"]["content"], "");
    for k in DURATIONS {
        assert!(last[k].is_u64(), "{k} missing in {last}");
    }
    assert_eq!(last["prompt_eval_count"], 7);
    assert_eq!(last["eval_count"], 2);
    assert!(last["total_duration"].as_u64().unwrap() >= last["eval_duration"].as_u64().unwrap());
    // `done` is true only in the last one
    assert_eq!(objs.iter().filter(|o| o["done"] == true).count(), 1);
    // what the engine got
    let seen = r.fake.seen.lock().unwrap();
    assert_eq!(seen.chat.len(), 1);
    assert_eq!((seen.chat[0].messages[0].role.as_str(), seen.chat[0].messages[0].content.as_str()), ("user", "hi"));
}

#[tokio::test]
async fn chat_without_stream_is_one_object() {
    let r = rig().await;
    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    assert_eq!(reply.headers["content-type"], "application/json");
    let o = one(&reply);
    assert_eq!(o["message"], json!({ "role": "assistant", "content": "Hello" }));
    assert_eq!((o["done"].clone(), o["done_reason"].clone()), (json!(true), json!("stop")));
    assert_eq!(o["prompt_eval_count"], 7);
    assert_eq!(o["eval_count"], 2);
    for k in DURATIONS {
        assert!(o[k].is_u64(), "{k}");
    }
    // the loaded model by its other names
    for m in ["buriti", "fake.gguf:latest", "FAKE.GGUF"] {
        let (status, name) = {
            let x = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "model": m }))).await;
            (x.status, one(&x)["model"].clone())
        };
        if m == "FAKE.GGUF" {
            assert_eq!(status, 404, "names are exact");
        } else {
            assert_eq!((status, name), (200, json!("fake.gguf")), "{m}");
        }
    }
}

#[tokio::test]
async fn options_reach_the_engine_and_the_rest_is_listed_not_hidden() {
    let r = rig().await;
    let opts = json!({ "temperature": 0.3, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1, "seed": 42, "num_predict": 17, "stop": ["END", "STOP"], "num_ctx": 8192, "num_thread": 2, "made_up": 1 });
    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "options": opts, "keep_alive": "5m" }))).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    let ignored = reply.headers["x-buriti-ignored-options"].to_str().unwrap().to_string();
    for k in ["num_ctx", "num_thread", "made_up"] {
        assert!(ignored.split(',').any(|x| x == k), "{k} in {ignored}");
    }
    assert!(!ignored.contains("temperature") && !ignored.contains("top_k"), "{ignored}");
    {
        let seen = r.fake.seen.lock().unwrap();
        let q = &seen.chat[0];
        assert_eq!(q.temperature, Some(0.3));
        assert_eq!(q.max_tokens, Some(17));
        assert_eq!(q.stop, vec!["END".to_string(), "STOP".to_string()]);
        let s = &q.sampling;
        assert_eq!((s.top_p, s.top_k, s.min_p, s.repeat_penalty, s.seed), (Some(0.9), Some(40), Some(0.05), Some(1.1), Some(42)));
    }
    // num_ctx equal to the real context is not an ignored option
    let same = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "options": { "num_ctx": 4096 } }))).await;
    assert!(!same.headers.contains_key("x-buriti-ignored-options"));
    // -1 is "no limit"
    post(r.port, "/api/chat", chat_body(json!({ "stream": false, "options": { "num_predict": -1 } }))).await;
    assert_eq!(r.fake.seen.lock().unwrap().chat.last().unwrap().max_tokens, None);
    // what changes the answer and cannot be done is refused
    let n = r.fake.seen.lock().unwrap().chat.len();
    for (o, w) in [
        (json!({ "mirostat": 2 }), "mirostat"),
        (json!({ "tfs_z": 0.5 }), "tfs_z"),
        (json!({ "typical_p": 0.5 }), "typical_p"),
        (json!({ "temperature": "hot" }), "temperature"),
        (json!({ "top_p": 2 }), "top_p"),
        (json!({ "num_predict": 0 }), "num_predict"),
        (json!({ "stop": [1] }), "stop"),
    ] {
        has_error(&post(r.port, "/api/chat", chat_body(json!({ "options": o }))).await, 400, w);
    }
    assert_eq!(r.fake.seen.lock().unwrap().chat.len(), n, "refusals never reach the engine");
}

#[tokio::test]
async fn invalid_and_unsupported_requests_are_refused_by_name() {
    let r = rig().await;
    let cases: Vec<(&str, Value, &str)> = vec![
        ("/api/chat", chat_body(json!({ "logprobs": true })), "logprobs"),
        ("/api/chat", chat_body(json!({ "stream": "yes" })), "stream"),
        ("/api/chat", chat_body(json!({ "format": 3 })), "format"),
        ("/api/chat", chat_body(json!({ "think": "max" })), "think"),
        ("/api/chat", chat_body(json!({ "keep_alive": [] })), "keep_alive"),
        ("/api/chat", chat_body(json!({ "messages": [{ "role": "robot", "content": "x" }] })), "role"),
        ("/api/chat", chat_body(json!({ "messages": [{ "role": "assistant", "content": "x", "images": ["iVBORabc"] }] })), "images"),
        ("/api/chat", chat_body(json!({ "messages": [{ "role": "user", "content": "x", "images": ["notanimage"] }] })), "base64"),
        ("/api/chat", json!({ "messages": [] }), "model"),
        ("/api/generate", json!({ "model": "fake.gguf", "prompt": "x", "template": "{{ .Prompt }}" }), "template"),
        ("/api/generate", json!({ "model": "fake.gguf", "prompt": "x", "context": [1, 2] }), "context"),
        ("/api/generate", json!({ "model": "fake.gguf", "prompt": "x", "raw": true, "system": "s" }), "raw"),
        ("/api/generate", json!({ "model": "fake.gguf", "prompt": "x", "wat": 1 }), "wat"),
        ("/api/embed", json!({ "model": "m", "input": "x", "wat": 1 }), "wat"),
    ];
    for (p, b, w) in cases {
        has_error(&post(r.port, p, b).await, 400, w);
    }
    // not JSON, not an object
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    for body in ["{nope", "[1]"] {
        let x = c.post(format!("http://127.0.0.1:{}/api/chat", r.port)).header("Authorization", "Bearer testkey").body(body).send().await.unwrap();
        assert_eq!(x.status().as_u16(), 400);
        assert!(serde_json::from_str::<Value>(&x.text().await.unwrap()).unwrap()["error"].is_string());
    }
    // an image the engine cannot take is the core's refusal, in the Ollama shape
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==";
    has_error(&post(r.port, "/api/chat", chat_body(json!({ "messages": [{ "role": "user", "content": "x", "images": [png] }] }))).await, 400, "images");
    // an unknown model
    has_error(&post(r.port, "/api/chat", chat_body(json!({ "model": "nope:latest" }))).await, 404, "nope");
    assert!(r.fake.seen.lock().unwrap().chat.is_empty(), "nothing above reached the engine");
}

#[tokio::test]
async fn not_implemented_routes_are_refused_by_name() {
    let r = rig().await;
    for (m, p, w) in [
        ("POST", "/api/create", "/api/create"),
        ("POST", "/api/copy", "/api/copy"),
        ("POST", "/api/push", "/api/push"),
        ("POST", "/api/blobs/sha256:abc", "/api/blobs"),
        ("HEAD", "/api/blobs/sha256:abc", ""),
    ] {
        let reply = call(r.port, m, p, Some(json!({ "model": "x" })), bearer()).await;
        assert_eq!(reply.status, 501, "{m} {p}: {}", reply.text);
        if m != "HEAD" {
            has_error(&reply, 501, w);
            assert!(one(&reply)["error"].as_str().unwrap().contains("not implemented"));
        }
    }
}

#[tokio::test]
async fn an_empty_chat_or_generate_only_loads_the_model() {
    let r = rig().await;
    let c = post(r.port, "/api/chat", chat_body(json!({ "messages": [] }))).await;
    assert_eq!(c.status, 200, "{}", c.text);
    let o = one(&c);
    assert_eq!((o["done"].clone(), o["done_reason"].clone(), o["message"]["content"].clone()), (json!(true), json!("load"), json!("")));
    let g = post(r.port, "/api/generate", json!({ "model": "fake.gguf" })).await;
    let o = one(&g);
    assert_eq!((o["done"].clone(), o["done_reason"].clone(), o["response"].clone()), (json!(true), json!("load"), json!("")));
    assert!(r.fake.seen.lock().unwrap().chat.is_empty());
}

#[tokio::test]
async fn format_becomes_the_grammar_and_a_schema_too() {
    let r = rig().await;
    for f in [json!("json"), json!({ "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"] })] {
        let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "format": f }))).await;
        assert_eq!(reply.status, 200, "{}", reply.text);
        assert!(r.fake.seen.lock().unwrap().chat.last().unwrap().constraint.is_some());
    }
    // no format: no grammar
    post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await;
    assert!(r.fake.seen.lock().unwrap().chat.last().unwrap().constraint.is_none());
    // a broken schema is the core's refusal
    has_error(&post(r.port, "/api/chat", chat_body(json!({ "format": { "type": "banana" } }))).await, 400, "");
}

#[tokio::test]
async fn thinking_goes_to_its_own_field_only_when_asked() {
    let r = rig().await;
    *r.fake.mode.lock().unwrap() = Mode::Think;
    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "think": true }))).await;
    let o = one(&reply);
    assert_eq!(o["message"]["thinking"], "why");
    assert_eq!(o["message"]["content"], "Hi");
    // streamed: thinking first, then the text; both before the final object
    let s = lines(&post(r.port, "/api/chat", chat_body(json!({ "think": true }))).await.text);
    let kinds: Vec<&str> = s.iter().map(|o| if o["done"] == true { "done" } else if o["message"]["thinking"].is_string() { "think" } else { "text" }).collect();
    assert_eq!(kinds.first(), Some(&"think"));
    assert_eq!(kinds.last(), Some(&"done"));
    let first_text = kinds.iter().position(|k| *k == "text").unwrap();
    assert!(kinds[..first_text].iter().all(|k| *k == "think"), "{kinds:?}");
    assert_eq!(s.iter().filter_map(|o| o["message"]["thinking"].as_str()).collect::<String>(), "why");
    // not asked: the text is left as the model wrote it
    let o = one(&post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await);
    assert!(o["message"]["thinking"].is_null());
    assert!(o["message"]["content"].as_str().unwrap().starts_with("<think>"));
}

#[tokio::test]
async fn tool_calls_have_the_ollama_shape() {
    let r = rig().await;
    *r.fake.mode.lock().unwrap() = Mode::Tool;
    let tools = json!([{ "type": "function", "function": { "name": "f", "description": "d", "parameters": { "type": "object", "properties": { "a": { "type": "integer" } } } } }]);
    let history = json!([
        { "role": "user", "content": "call f" },
        { "role": "assistant", "content": "", "tool_calls": [{ "function": { "name": "f", "arguments": { "a": 0 } } }] },
        { "role": "tool", "tool_name": "f", "content": "0" },
        { "role": "user", "content": "again" }
    ]);
    let o = one(&post(r.port, "/api/chat", chat_body(json!({ "stream": false, "tools": tools.clone(), "messages": history.clone() }))).await);
    let call = &o["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "f");
    assert_eq!(call["arguments"], json!({ "a": 1 }), "arguments is an object, not text: {o}");
    assert_eq!(o["message"]["content"], "");
    assert_eq!(o["done_reason"], "stop");
    // the history reached the engine as text of the model's template (the call and its result are in it)
    {
        let seen = r.fake.seen.lock().unwrap();
        let all: String = seen.chat[0].messages.iter().map(|m| m.content.clone()).collect::<Vec<_>>().join("\n");
        assert!(all.contains("\"name\": \"f\"") && all.contains("again"), "{all}");
    }
    // streamed: the call comes in one object before the final one
    let s = lines(&post(r.port, "/api/chat", chat_body(json!({ "tools": tools, "messages": history }))).await.text);
    let with_calls: Vec<&Value> = s.iter().filter(|o| o["message"]["tool_calls"].is_array()).collect();
    assert_eq!(with_calls.len(), 1, "{s:?}");
    assert_eq!(with_calls[0]["done"], false);
    assert_eq!(s.last().unwrap()["done"], true);
    // a call text without `tools` stays plain text
    let o = one(&post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await);
    assert!(o["message"]["tool_calls"].is_null());
}

#[tokio::test]
async fn an_engine_failure_in_the_stream_is_an_error_object() {
    let r = rig().await;
    *r.fake.mode.lock().unwrap() = Mode::Fails;
    let s = lines(&post(r.port, "/api/chat", chat_body(json!({}))).await.text);
    assert_eq!(s.last().unwrap()["error"], "boom");
    assert!(s.iter().all(|o| o["done"] != true), "no done:true after a failure");
    has_error(&post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await, 500, "boom");
}

// ------------------------------------------------------------------------------------------------ generate

#[tokio::test]
async fn generate_answers_in_response_and_builds_the_chat() {
    let r = rig().await;
    let reply = post(r.port, "/api/generate", json!({ "model": "fake.gguf", "prompt": "why?", "system": "be brief" })).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    let objs = lines(&reply.text);
    assert_eq!(objs.iter().filter_map(|o| o["response"].as_str()).collect::<String>(), "Hello");
    assert!(objs.iter().all(|o| o["message"].is_null()));
    let last = objs.last().unwrap();
    assert_eq!((last["done"].clone(), last["done_reason"].clone()), (json!(true), json!("stop")));
    for k in DURATIONS {
        assert!(last[k].is_u64(), "{k}");
    }
    {
        let seen = r.fake.seen.lock().unwrap();
        let m = &seen.chat[0].messages;
        assert_eq!((m[0].role.as_str(), m[0].content.as_str()), ("system", "be brief"));
        assert_eq!((m[1].role.as_str(), m[1].content.as_str()), ("user", "why?"));
    }
    let o = one(&post(r.port, "/api/generate", json!({ "model": "fake.gguf", "prompt": "x", "stream": false })).await);
    assert_eq!((o["response"].clone(), o["done"].clone()), (json!("Hello"), json!(true)));
}

#[tokio::test]
async fn generate_raw_and_suffix_complete_the_prompt_as_it_is() {
    let r = rig().await;
    let o = one(&post(r.port, "/api/generate", json!({ "model": "fake.gguf", "prompt": "def f(", "suffix": "\n    return 1", "stream": false, "options": { "stop": ["\n\n"] } })).await);
    assert_eq!(o["response"], "abc");
    assert_eq!(o["done_reason"], "length");
    assert_eq!(o["prompt_eval_count"], 4);
    let o = one(&post(r.port, "/api/generate", json!({ "model": "fake.gguf", "prompt": "RAW", "raw": true, "stream": false })).await);
    assert_eq!(o["response"], "abc");
    let seen = r.fake.seen.lock().unwrap();
    assert!(seen.chat.is_empty(), "no chat template was applied");
    assert_eq!(seen.completions[0], ("def f(".to_string(), Some("\n    return 1".to_string()), vec!["\n\n".to_string()]));
    assert_eq!(seen.completions[1], ("RAW".to_string(), None, vec![]));
}

// ------------------------------------------------------------------------------------------------ embeddings

#[tokio::test]
async fn embed_and_embeddings_use_the_core() {
    let r = rig().await;
    let reply = post(r.port, "/api/embed", json!({ "model": "any-embed-model", "input": ["a", "b"], "truncate": true, "keep_alive": "1m" })).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    let o = one(&reply);
    assert_eq!(o["embeddings"], json!([[0.6f32, 0.8f32], [0.6f32, 0.8f32]]));
    assert_eq!(o["prompt_eval_count"], 5);
    assert!(o["total_duration"].is_u64());
    assert!(o.get("data").is_none() && o.get("usage").is_none(), "no OpenAI fields: {o}");
    let o = one(&post(r.port, "/api/embed", json!({ "model": "m", "input": "single" })).await);
    assert_eq!(o["embeddings"].as_array().unwrap().len(), 1);
    // the old route: one prompt, one vector, not normalized
    let o = one(&post(r.port, "/api/embeddings", json!({ "model": "m", "prompt": "single" })).await);
    assert_eq!(o["embedding"], json!([3.0, 4.0]));
    {
        let seen = r.fake.seen.lock().unwrap();
        assert_eq!(seen.embeds[0], (vec!["a".to_string(), "b".to_string()], true));
        assert_eq!(seen.embeds[2], (vec!["single".to_string()], false));
    }
    has_error(&post(r.port, "/api/embed", json!({ "model": "m" })).await, 400, "input");
    has_error(&post(r.port, "/api/embeddings", json!({ "model": "m", "prompt": 5 })).await, 400, "prompt");
}

// ------------------------------------------------------------------------------------------------ models

#[tokio::test]
async fn tags_show_ps_and_version() {
    let r = rig().await;
    gguf(&r.dir, "Tiny-1B-Instruct-Q4_K_M.gguf");
    gguf(&r.dir, "fake.gguf");
    std::fs::write(r.dir.join("models").join("notes.txt"), "x").unwrap();
    std::fs::write(r.dir.join("models").join("bad.gguf"), "not gguf").unwrap();
    let o = one(&get(r.port, "/api/tags").await);
    let names: Vec<&str> = o["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["Tiny-1B-Instruct-Q4_K_M.gguf", "fake.gguf"]);
    let m = &o["models"][0];
    assert_eq!(m["model"], m["name"]);
    assert_eq!(m["size"], 68);
    assert!(m["modified_at"].as_str().unwrap().ends_with('Z'));
    assert_eq!(m["details"]["format"], "gguf");
    assert_eq!(m["details"]["quantization_level"], "Q4_K_M");
    assert!(m["digest"].is_string());
    // show
    let s = post(r.port, "/api/show", json!({ "model": "Tiny-1B-Instruct-Q4_K_M.gguf" })).await;
    assert_eq!(s.status, 200, "{}", s.text);
    let s = one(&s);
    assert_eq!(s["details"]["quantization_level"], "Q4_K_M");
    assert!(s["capabilities"].as_array().unwrap().iter().any(|c| c == "completion"));
    let s = one(&post(r.port, "/api/show", json!({ "name": "fake.gguf:latest" })).await);
    assert!(s["capabilities"].as_array().unwrap().iter().any(|c| c == "tools"), "the loaded model reports what the engine takes: {s}");
    has_error(&post(r.port, "/api/show", json!({ "model": "nope" })).await, 404, "not found");
    has_error(&post(r.port, "/api/show", json!({})).await, 400, "model");
    // ps: the loaded model
    let p = one(&get(r.port, "/api/ps").await);
    assert_eq!(p["models"][0]["name"], "fake.gguf");
    assert_eq!(p["models"][0]["size_vram"], 0);
    // version: Buriti's own
    assert_eq!(one(&get(r.port, "/api/version").await), json!({ "version": env!("CARGO_PKG_VERSION") }));
}

#[tokio::test]
async fn pull_is_catalog_only_and_refuses_the_rest() {
    let r = rig().await;
    has_error(&post(r.port, "/api/pull", json!({ "model": "hf.co/someone/some-model-GGUF:Q4_K_M" })).await, 501, "Hugging Face");
    has_error(&post(r.port, "/api/pull", json!({ "model": "someone/model" })).await, 501, "Models tab");
    has_error(&post(r.port, "/api/pull", json!({ "model": "no-such-model" })).await, 404, "catalog");
    has_error(&post(r.port, "/api/pull", json!({ "model": "x", "insecure": true })).await, 400, "insecure");
    has_error(&post(r.port, "/api/pull", json!({})).await, 400, "model");
}

#[test]
fn pull_progress_lines_and_names() {
    let p = |state, done, total, message: Option<&str>| crate::download::Progress { id: "m1".into(), kind: "model", state, done, total, message: message.map(str::to_string), detail: None };
    assert_eq!(pull_line(&p("running", 5, 10, None), "ab"), json!({ "status": "pulling m1", "digest": "sha256:ab", "total": 10, "completed": 5 }));
    assert_eq!(pull_line(&p("done", 10, 10, None), "ab"), json!({ "status": "success" }));
    assert_eq!(pull_line(&p("error", 1, 10, Some("sha mismatch")), "ab"), json!({ "error": "sha mismatch" }));
}

// ------------------------------------------------------------------------------------------------ collisions

fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// The names the Ollama API takes under `/api/`, against every `.route(...)` of the program: a web route with the same name makes
/// the router panic at start (or, for `chat`, is dispatched by the token header). A duplicate fails this test first.
#[test]
fn ollama_names_do_not_collide_with_web_routes() {
    let names: Vec<&str> = ROUTES.iter().map(|(_, p)| p.trim_start_matches("/api/")).map(|p| p.split('/').next().unwrap()).collect();
    assert!(names.len() >= 13);
    let mut files = Vec::new();
    rust_files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let mut hits: Vec<(String, String)> = Vec::new();
    for f in &files {
        let fname = f.file_name().unwrap().to_string_lossy().to_string();
        if fname.starts_with("ollama") || fname.contains("tests") || fname.contains("test_") {
            continue;
        }
        let src = std::fs::read_to_string(f).unwrap();
        for (i, l) in src.lines().enumerate() {
            let l = l.trim_start();
            if l.starts_with("//") {
                continue;
            }
            for n in &names {
                // a web route (relative to the `/api` nest) or a full `/api/<name>` route
                let v1 = matches!(fname.as_str(), "openai.rs");
                let pats = if v1 { vec![format!(".route(\"/api/{n}")] } else { vec![format!(".route(\"/{n}\""), format!(".route(\"/{n}/"), format!(".route(\"/api/{n}")] };
                for pat in pats {
                    if l.contains(&pat) {
                        hits.push((format!("{fname}:{}", i + 1), (*n).to_string()));
                    }
                }
            }
        }
    }
    // the only shared name is the web interface's own chat route, which `server::guard` hands over by the token header
    let allowed = ("server.rs", "chat");
    let bad: Vec<_> = hits.iter().filter(|(w, n)| !(w.starts_with(allowed.0) && n == allowed.1)).collect();
    assert!(bad.is_empty(), "web routes with Ollama names: {bad:?}");
    assert_eq!(hits.iter().filter(|(_, n)| n == "chat").count(), 1, "{hits:?}");
}

#[tokio::test]
async fn api_chat_goes_to_the_web_interface_with_a_token_and_to_ollama_without() {
    let r = rig().await;
    // the web interface: the session token, no key. It must not be answered by the Ollama code.
    let web = call(r.port, "POST", "/api/chat", Some(json!({ "no": "chat" })), Some(("x-buriti-token", "t"))).await;
    assert_ne!(web.status, 401, "the token is accepted by the web route: {}", web.text);
    assert!(!web.text.contains("API key"), "{}", web.text);
    // without the token it is the Ollama route: the key decides
    has_error(&call(r.port, "POST", "/api/chat", Some(chat_body(json!({}))), None).await, 401, "API key");
    // the token with a wrong Host is still refused by the web guard
    assert_eq!(post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await.status, 200);
    // other web routes are untouched by the Ollama guard
    assert_eq!(call(r.port, "GET", "/api/settings", None, Some(("x-buriti-token", "t"))).await.status, 200);
    assert_eq!(call(r.port, "GET", "/api/settings", None, None).await.status, 401);
}

// ------------------------------------------------------------------------------------------------ pure pieces

#[test]
fn rfc3339_known_values() {
    assert_eq!(rfc3339(0, 0), "1970-01-01T00:00:00.000000000Z");
    assert_eq!(rfc3339(1_700_000_000, 5), "2023-11-14T22:13:20.000000005Z");
    assert_eq!(rfc3339(951_782_400, 0), "2000-02-29T00:00:00.000000000Z");
}

#[test]
fn quantization_is_read_from_the_file_name() {
    assert_eq!(quant_of("Qwen3-0.6B-Q4_K_M.gguf"), "Q4_K_M");
    assert_eq!(quant_of("Llama-3.2-1B-Instruct-Q4_0.gguf"), "Q4_0");
    assert_eq!(quant_of("model-IQ4_NL.gguf"), "IQ4_NL");
    assert_eq!(quant_of("gemma-3-1b-it-f16.gguf"), "F16");
    assert_eq!(quant_of("Qwen3-Embedding-0.6B-Q8_0.gguf"), "Q8_0");
    assert_eq!(quant_of("plain.gguf"), "");
}

#[test]
fn the_think_splitter_holds_back_partial_tags() {
    let mut s = Splitter::Start(String::new());
    let mut think = String::new();
    let mut text = String::new();
    for t in ["<th", "ink>a", "b</th", "ink>", "\n\nok", " go"] {
        for p in s.feed(t) {
            match p {
                Piece::Think(x) => think.push_str(&x),
                Piece::Text(x) => text.push_str(&x),
            }
        }
    }
    assert_eq!((think.as_str(), text.as_str()), ("ab", "ok go"));
    // no think block: the text passes whole
    let mut s = Splitter::Start(String::new());
    let all: String = ["Hel", "lo"].iter().flat_map(|t| s.feed(t)).filter_map(|p| if let Piece::Text(x) = p { Some(x) } else { None }).collect();
    assert_eq!(all, "Hello");
}

#[test]
fn image_formats_are_told_by_their_first_bytes() {
    assert!(image_url("iVBORw0KGgo").unwrap().starts_with("data:image/png;base64,"));
    assert!(image_url("/9j/4AAQ").unwrap().starts_with("data:image/jpeg;base64,"));
    assert!(image_url("UklGRg").unwrap().starts_with("data:image/webp;base64,"));
    assert_eq!(image_url("data:image/png;base64,AA").unwrap(), "data:image/png;base64,AA");
    assert!(image_url("hello").is_err());
}

// ------------------------------------------------------------------------------------------------ a real model

/// The smallest own-engine model, for real: BURITI_TEST_MODEL=<gguf> cargo test --bin buriti real_model_ollama -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn real_model_ollama() {
    let path = std::env::var("BURITI_TEST_MODEL").unwrap_or_else(|_| "buriti-data/models/Qwen3-0.6B-Q4_K_M.gguf".into());
    if !std::path::Path::new(&path).exists() {
        eprintln!("model missing, skipping: {path}");
        return;
    }
    let engine = Arc::new(crate::native::NativeEngine::new(Paths::from_env()));
    let s = Settings { model_path: path.clone(), engine_kind: "native".into(), processor: "cpu".into(), ctx_size: 2048, ..Default::default() };
    engine.start(&s).await.expect("start");
    let t0 = std::time::Instant::now();
    while engine.status().await.state != "ready" {
        assert!(t0.elapsed().as_secs() < 300, "the model did not load");
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    let fake = Arc::new(Fake { mode: Mutex::new(Mode::Plain), seen: Mutex::new(Seen { chat: vec![], completions: vec![], embeds: vec![] }) });
    let r = rig_with(engine, s, fake).await;
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy().to_string();
    let t = std::time::Instant::now();
    let o = one(&post(r.port, "/api/chat", json!({ "model": name, "stream": false, "think": false, "options": { "temperature": 0, "num_predict": 24 }, "messages": [{ "role": "user", "content": "Say hello in one short sentence." }] })).await);
    println!("chat: {} | {} prompt, {} eval | {} ms", o["message"]["content"], o["prompt_eval_count"], o["eval_count"], t.elapsed().as_millis());
    assert!(!o["message"]["content"].as_str().unwrap().trim().is_empty());
    assert!(o["eval_count"].as_u64().unwrap() > 0 && o["prompt_eval_count"].as_u64().unwrap() > 0);
    let s = lines(&post(r.port, "/api/generate", json!({ "model": name, "prompt": "Count: 1, 2, 3,", "think": false, "options": { "temperature": 0, "num_predict": 12 } })).await.text);
    println!("generate: {} objects, last {}", s.len(), s.last().unwrap());
    assert_eq!(s.last().unwrap()["done"], true);
    assert!(s.len() > 2);
}

/// `keep_alive` end to end: the value of a request moves `expires_at` of `/api/ps`, -1 pushes it centuries away, and an empty call
/// with 0 (what `ollama stop` sends) unloads the model, which then is not listed.
#[tokio::test]
async fn keep_alive_moves_expires_at_and_zero_unloads() {
    let fake = Arc::new(Fake { mode: Mutex::new(Mode::Plain), seen: Mutex::new(Seen { chat: vec![], completions: vec![], embeds: vec![] }) });
    let home = std::env::temp_dir().join(format!("buriti-ollama-keep-{}", std::process::id()));
    let paths = Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home };
    let s = Settings { engine_kind: "native".into(), model: "fake.gguf".into(), ctx_size: 4096, ..Settings::default() };
    let idle = Arc::new(crate::idle::IdleEngine::new(fake.clone(), paths));
    idle.start(&s).await.unwrap();
    let r = rig_with(idle, s, fake).await;
    let expires = |p: &Value| p["models"][0]["expires_at"].as_str().unwrap_or("").to_string();
    let year = |t: &str| t[..4].parse::<u32>().unwrap_or(0);
    let secs_from_now = |t: &str| {
        // "YYYY-MM-DDTHH:MM:SS" of today to seconds: compare with the same formatter instead of parsing
        let now = crate::devpanel::now_secs();
        (0..=900).find(|d| crate::ollama::rfc3339(now + d, 0)[..19] == t[..19]).unwrap_or(-1)
    };

    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "keep_alive": "10m" }))).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    let near = expires(&one(&get(r.port, "/api/ps").await));
    let d = secs_from_now(&near);
    assert!((595..=601).contains(&d), "expires_at is {near}, {d} s from now, not about 10 minutes");

    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "keep_alive": -1 }))).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    let far = expires(&one(&get(r.port, "/api/ps").await));
    assert!(year(&far) > 2300, "keep_alive -1: {far}");

    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false, "keep_alive": "soon" }))).await;
    assert_eq!(reply.status, 400, "{}", reply.text);

    let reply = post(r.port, "/api/chat", json!({ "model": "fake.gguf", "keep_alive": 0 })).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    assert_eq!(one(&reply)["done_reason"], "unload");
    assert_eq!(one(&get(r.port, "/api/ps").await), json!({ "models": [] }), "an unloaded model is still listed");
    // the next request loads it again
    let reply = post(r.port, "/api/chat", chat_body(json!({ "stream": false }))).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    assert_eq!(one(&get(r.port, "/api/ps").await)["models"][0]["name"], "fake.gguf");
    let _ = std::fs::remove_dir_all(&r.dir);
}

/// A21: the Ollama `think` level (`low`, `medium`, `high`) becomes the gpt-oss reasoning effort of the chat body; a plain boolean sets none.
/// Planted defect: `BURITI_PLANT_A21_EFFORT=7` drops the level (caught here).
#[test]
fn a21_think_level_becomes_the_reasoning_effort() {
    let conv = |think: Value| {
        let body = json!({ "model": "m", "messages": [{ "role": "user", "content": "x" }], "think": think });
        let c = convert_chat(&body).unwrap();
        c.chat.get("reasoning_effort").and_then(Value::as_str).map(str::to_string)
    };
    assert_eq!(conv(json!("high")), Some("high".to_string()));
    assert_eq!(conv(json!("low")), Some("low".to_string()));
    assert_eq!(conv(json!("medium")), Some("medium".to_string()));
    assert_eq!(conv(json!(true)), None, "a plain true is a switch, not a level");
    assert_eq!(conv(json!(false)), None);
    assert!(convert_chat(&json!({ "model": "m", "messages": [], "think": "extreme" })).is_err(), "an unknown level is still refused");
    let g = convert_generate(&json!({ "model": "m", "prompt": "x", "think": "high" })).unwrap();
    assert_eq!(g.chat["reasoning_effort"], "high");
}

// ------------------------------------------------------------------------------------------------ DELETE /api/delete (A35-DECIDE)
// Planted defects (`BURITI_PLANT_A35_DECIDE=<n>`): 1 the name is not checked (path traversal reaches the file lookup); 2 the loaded model is deleted;
// 4 a model that does not exist answers 200; 5 only the first file of a model is removed; 6 deleting a named model deletes its base file;
// 7 the older `name` field is ignored; 8 the answer has a body (9 is in `lan.rs`).

async fn delete_call(port: u16, body: Value) -> Reply {
    call(port, "DELETE", "/api/delete", Some(body), bearer()).await
}

fn models_dir(r: &Rig) -> std::path::PathBuf {
    r.dir.join("models")
}

#[tokio::test]
async fn delete_removes_a_model_with_everything_that_belongs_to_it() {
    let r = rig().await;
    let m = models_dir(&r);
    for f in ["old.gguf", "keep.gguf", "old2.gguf"] {
        gguf(&r.dir, f);
    }
    std::fs::write(m.join("old.mmproj.gguf"), b"x").unwrap();
    std::fs::write(m.join("old.gguf.source.json"), b"{}").unwrap();
    let reply = delete_call(r.port, json!({ "model": "old.gguf" })).await;
    assert_eq!(reply.status, 200, "{}", reply.text);
    assert!(reply.text.is_empty(), "an empty body: {:?}", reply.text);
    for gone in ["old.gguf", "old.mmproj.gguf", "old.gguf.source.json"] {
        assert!(!m.join(gone).exists(), "{gone} is removed");
    }
    assert!(m.join("keep.gguf").is_file(), "another model stays");
    // the second time: 404 in the Ollama shape, naming the model
    let again = delete_call(r.port, json!({ "model": "old.gguf" })).await;
    assert_eq!(again.status, 404, "{}", again.text);
    assert_eq!(one(&again), json!({ "error": "model 'old.gguf' not found" }));
    // the older `name` field and the `:latest` tag
    let old = delete_call(r.port, json!({ "name": "old2.gguf:latest" })).await;
    assert_eq!((old.status, old.text.as_str()), (200, ""), "{}", old.text);
    assert!(!m.join("old2.gguf").exists());
    // a catalog id stands for its file
    let e = crate::catalog::CATALOG.iter().find(|e| !e.embedding && e.file != "fake.gguf").unwrap();
    gguf(&r.dir, e.file);
    assert_eq!(delete_call(r.port, json!({ "model": e.id })).await.status, 200);
    assert!(!m.join(e.file).exists());
}

#[tokio::test]
async fn delete_removes_every_shard_of_a_split_model_and_not_a_later_shard_alone() {
    let r = rig().await;
    let m = models_dir(&r);
    for f in ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"] {
        gguf(&r.dir, f);
    }
    // a later shard alone is not a model of the list: not found, nothing removed
    let later = delete_call(r.port, json!({ "model": "big-00002-of-00002.gguf" })).await;
    assert_eq!(later.status, 404, "{}", later.text);
    assert!(m.join("big-00002-of-00002.gguf").is_file());
    assert_eq!(delete_call(r.port, json!({ "model": "big-00001-of-00002.gguf" })).await.status, 200);
    assert!(!m.join("big-00001-of-00002.gguf").exists() && !m.join("big-00002-of-00002.gguf").exists(), "both shards go");
}

#[tokio::test]
async fn delete_never_reaches_a_file_outside_the_models_folder() {
    let r = rig().await;
    // a decoy next to the models folder and one inside it
    std::fs::write(r.dir.join("decoy.gguf"), b"GGUF").unwrap();
    gguf(&r.dir, "inside.gguf");
    let absolute = r.dir.join("decoy.gguf").to_string_lossy().to_string();
    for bad in ["../decoy.gguf", "..\\decoy.gguf", "sub/../../decoy.gguf", "a/b.gguf", absolute.as_str(), "models/inside.gguf", "x\u{0}.gguf"] {
        let reply = delete_call(r.port, json!({ "model": bad })).await;
        assert_eq!(reply.status, 400, "{bad:?}: {}", reply.text);
        assert!(one(&reply)["error"].as_str().unwrap().contains("not a model name"), "{}", reply.text);
    }
    assert!(r.dir.join("decoy.gguf").is_file() && models_dir(&r).join("inside.gguf").is_file(), "nothing was removed");
    // names that are valid but not models of this folder, and an MLX folder name
    for nf in ["decoy.gguf", "nothing", "mlx/some-folder", "INSIDE.GGUF"] {
        let reply = delete_call(r.port, json!({ "model": nf })).await;
        assert_eq!(reply.status, 404, "{nf}: {}", reply.text);
    }
    assert!(models_dir(&r).join("inside.gguf").is_file(), "the spelling must be exact");
    // a body that is not usable
    for (body, word) in [(json!({}), "required"), (json!({ "model": "" }), "required"), (json!({ "model": 5 }), "string"), (json!([1]), "object")] {
        has_error(&delete_call(r.port, body.clone()).await, 400, word);
    }
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    let x = c.delete(format!("http://127.0.0.1:{}/api/delete", r.port)).header("Authorization", "Bearer testkey").body("not json").send().await.unwrap();
    assert_eq!(x.status().as_u16(), 400);
}

#[tokio::test]
async fn delete_refuses_the_model_that_is_loaded() {
    let r = rig().await; // the rig loads `fake.gguf`
    gguf(&r.dir, "fake.gguf");
    let reply = delete_call(r.port, json!({ "model": "fake.gguf" })).await;
    has_error(&reply, 409, "loaded");
    assert!(models_dir(&r).join("fake.gguf").is_file(), "the file stays");
    // a split model is refused through any of its parts
    let fake = Arc::new(Fake { mode: Mutex::new(Mode::Plain), seen: Mutex::new(Seen { chat: vec![], completions: vec![], embeds: vec![] }) });
    let engine: Arc<dyn Engine> = fake.clone();
    let s = Settings { engine_kind: "native".into(), model: "big-00002-of-00002.gguf".into(), ctx_size: 4096, ..Settings::default() };
    let r2 = rig_with(engine, s, fake).await;
    gguf(&r2.dir, "big-00001-of-00002.gguf");
    gguf(&r2.dir, "big-00002-of-00002.gguf");
    has_error(&delete_call(r2.port, json!({ "model": "big-00001-of-00002.gguf" })).await, 409, "loaded");
    assert!(models_dir(&r2).join("big-00001-of-00002.gguf").is_file() && models_dir(&r2).join("big-00002-of-00002.gguf").is_file());
}

#[tokio::test]
async fn delete_of_a_named_model_removes_the_name_and_never_its_base_file() {
    let r = rig().await;
    gguf(&r.dir, "base.gguf");
    let token = Some(("x-buriti-token", "t"));
    let put = call(r.port, "PUT", "/api/named-models/helper", Some(json!({ "base": "base.gguf", "system": "Be brief." })), token).await;
    assert_eq!(put.status, 200, "{}", put.text);
    let reply = delete_call(r.port, json!({ "model": "helper" })).await;
    assert_eq!((reply.status, reply.text.as_str()), (200, ""), "{}", reply.text);
    assert!(models_dir(&r).join("base.gguf").is_file(), "the base model file is still there");
    let list = call(r.port, "GET", "/api/named-models", None, token).await;
    assert!(one(&list)["models"].as_array().unwrap().is_empty(), "{}", list.text);
    assert_eq!(delete_call(r.port, json!({ "model": "helper" })).await.status, 404);
}

// ------------------------------------------------------------------------------------------------ POST /api/transcribe (A35-DECIDE, the chat's "Transcribe audio" button)

fn silent_wav(seconds: u32) -> Vec<u8> {
    let n = 16_000 * seconds;
    let mut v = b"RIFF".to_vec();
    v.extend_from_slice(&(36 + n * 2).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    for x in [1u16, 1] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.extend_from_slice(&16_000u32.to_le_bytes());
    v.extend_from_slice(&32_000u32.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&(n * 2).to_le_bytes());
    v.extend(std::iter::repeat_n(0u8, (n * 2) as usize));
    v
}

#[tokio::test]
async fn the_chat_transcribe_route_is_behind_the_session_token_and_reads_the_form_the_page_sends() {
    let r = rig().await;
    let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(20)).no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/api/transcribe", r.port);
    // no token, or the API key instead of the token: refused
    assert_eq!(c.post(&url).body("x").send().await.unwrap().status().as_u16(), 401);
    assert_eq!(c.post(&url).header("Authorization", "Bearer testkey").body("x").send().await.unwrap().status().as_u16(), 401);
    // with the token it reaches the handler, which wants a multipart form
    let bad = c.post(&url).header("X-Buriti-Token", "t").body("x").send().await.unwrap();
    assert_eq!(bad.status().as_u16(), 400);
    assert!(bad.text().await.unwrap().contains("multipart/form-data"));
    // the form the page builds (`file` + `model`): parsed and decoded, then the engine is asked; the fake model cannot hear, and the message is the one the page maps
    let mut body = b"--BOUND\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nburiti\r\n--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n".to_vec();
    body.extend(silent_wav(2));
    body.extend_from_slice(b"\r\n--BOUND--\r\n");
    let res = c.post(&url).header("X-Buriti-Token", "t").header("Content-Type", "multipart/form-data; boundary=BOUND").body(body).send().await.unwrap();
    let status = res.status().as_u16();
    let v: Value = res.json().await.unwrap();
    assert_eq!(status, 400, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("does not accept audio"), "{v}");
}
