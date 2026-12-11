//! n2: `keep_alive` on the routes D219 left out (embeddings, `/api/embed`, rerank, `/v1/messages`, `/v1/responses`, Whisper) and the
//! idle rule of the separate resident models (`ResidentSlot`). Fake engine only: no model is loaded. `BURITI_PLANT_N2=<n>` plants a
//! defect in the real code (`idle::plant`): 2 = a zero limit does not drop the resident model, 3 = Whisper ignores the request's value,
//! 4 = `/v1/messages` drops the field.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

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

const SECS: fn(u64) -> Duration = Duration::from_secs;

// ------------------------------------------------------------------------------------------------ the resident slot (no model)

#[test]
fn the_limit_of_a_resident_model_follows_the_request() {
    let d = SECS(600);
    assert_eq!(resident_limit(d, None), Some(d), "no value: the default");
    assert_eq!(resident_limit(d, Some(KeepAlive::Forever)), None);
    assert_eq!(resident_limit(d, Some(KeepAlive::For(SECS(7)))), Some(SECS(7)));
    assert_eq!(resident_limit(d, Some(KeepAlive::For(Duration::ZERO))), Some(Duration::ZERO));
    // the same values the chat routes read
    let k = |v: Value| parse_keep_alive(&json!({ "keep_alive": v })).unwrap().map(|k| resident_limit(d, Some(k)));
    assert_eq!(k(json!("5m")), Some(Some(SECS(300))));
    assert_eq!(k(json!(-1)), Some(None));
    assert_eq!(k(json!(0)), Some(Some(Duration::ZERO)));
}

#[test]
fn a_resident_model_leaves_when_its_limit_has_passed_and_not_before() {
    let slot: ResidentSlot<u32> = ResidentSlot::new();
    let (p, other) = (Path::new("m.gguf"), Path::new("o.gguf"));
    let t0 = Instant::now();
    assert!(slot.hit(p, Some(SECS(600)), t0).is_none(), "nothing resident yet");
    slot.put(p.to_path_buf(), Arc::new(7), Some(SECS(600)), t0);
    assert!(slot.is_resident(p) && !slot.is_resident(other));
    assert_eq!(slot.hit(other, Some(SECS(600)), t0), None, "another file is not this model");
    assert_eq!(slot.hit(p, Some(SECS(600)), t0).as_deref(), Some(&7));
    assert_eq!(slot.step(p, t0 + SECS(599)), Some(ReapStep::Wait(SECS(1))));
    assert_eq!(slot.step(p, t0 + SECS(601)), Some(ReapStep::Dropped));
    assert!(!slot.is_resident(p), "dropped");
    assert_eq!(slot.step(p, t0 + SECS(602)), None, "a watcher of a gone model stops");
}

#[test]
fn a_request_value_replaces_the_default_until_the_next_request() {
    let slot: ResidentSlot<u32> = ResidentSlot::new();
    let p = Path::new("m.gguf");
    let t0 = Instant::now();
    slot.put(p.to_path_buf(), Arc::new(1), Some(SECS(600)), t0);
    // "5m": gone at 300 s, not at 299
    slot.hit(p, Some(SECS(300)), t0);
    assert_eq!(slot.step(p, t0 + SECS(299)), Some(ReapStep::Wait(SECS(1))));
    assert_eq!(slot.step(p, t0 + SECS(300)), Some(ReapStep::Dropped));
    // "-1": still there after a year, and the watcher only waits one tick
    slot.put(p.to_path_buf(), Arc::new(1), None, t0);
    assert_eq!(slot.step(p, t0 + SECS(365 * 86_400)), Some(ReapStep::Wait(REAP_TICK)));
    // the next request gives nothing: back to the default, counted from that request
    let t1 = t0 + SECS(1000);
    slot.hit(p, Some(SECS(600)), t1);
    assert_eq!(slot.step(p, t1 + SECS(599)), Some(ReapStep::Wait(SECS(1))));
    assert_eq!(slot.step(p, t1 + SECS(600)), Some(ReapStep::Dropped));
    // a long wait is cut at one tick, so a shorter value given by a later request is noticed
    slot.put(p.to_path_buf(), Arc::new(1), Some(SECS(3600)), t0);
    assert_eq!(slot.step(p, t0), Some(ReapStep::Wait(REAP_TICK)));
}

#[test]
fn the_idle_time_counts_from_the_end_of_the_answer_and_zero_drops_at_once() {
    let slot: ResidentSlot<u32> = ResidentSlot::new();
    let p = Path::new("m.gguf");
    let t0 = Instant::now();
    // a long answer: it started at t0, ended at t0 + 100 s; the 10 s limit counts from the end
    slot.put(p.to_path_buf(), Arc::new(1), Some(SECS(10)), t0);
    assert!(!slot.finish(p, Some(SECS(10)), t0 + SECS(100)));
    assert_eq!(slot.step(p, t0 + SECS(105)), Some(ReapStep::Wait(SECS(5))), "not dropped while the answer was running");
    assert_eq!(slot.step(p, t0 + SECS(110)), Some(ReapStep::Dropped));
    // keep_alive 0: the model is gone when the answer is over
    slot.put(p.to_path_buf(), Arc::new(1), Some(Duration::ZERO), t0);
    assert!(slot.is_resident(p), "during the answer it is still there");
    assert!(slot.finish(p, Some(Duration::ZERO), t0), "finish reports the drop");
    assert!(!slot.is_resident(p), "keep_alive 0 leaves nothing resident");
    // finishing a model that is not the resident one changes nothing
    slot.put(p.to_path_buf(), Arc::new(1), Some(SECS(600)), t0);
    assert!(!slot.finish(Path::new("o.gguf"), Some(Duration::ZERO), t0));
    assert!(slot.is_resident(p));
    slot.clear();
    assert!(!slot.is_resident(p));
}

static WATCHED: ResidentSlot<u32> = ResidentSlot::new();
static DROPPED: AtomicBool = AtomicBool::new(false);

#[tokio::test]
async fn the_watcher_drops_an_idle_model_and_ends() {
    let p = std::path::PathBuf::from("watched.gguf");
    WATCHED.put(p.clone(), Arc::new(1), Some(Duration::from_millis(60)), Instant::now());
    let w = tokio::spawn(reap_loop(&WATCHED, p.clone(), || DROPPED.store(true, Ordering::SeqCst)));
    tokio::time::timeout(SECS(10), w).await.expect("the watcher ends").unwrap();
    assert!(DROPPED.load(Ordering::SeqCst) && !WATCHED.is_resident(&p));
}

// ------------------------------------------------------------------------------------------------ the routes (fake engine)

type Keeps = Mutex<Vec<Option<KeepAlive>>>;

struct Fake {
    keeps: Keeps,
    chats: Mutex<usize>,
}

#[async_trait]
impl Engine for Arc<Fake> {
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
        let c = json!({ "choices": [{ "index": 0, "delta": { "content": "ok" }, "finish_reason": "stop" }] });
        Ok(Box::pin(stream::once(async move { Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {c}\n\ndata: [DONE]\n\n"))) })))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn embed(&self, job: crate::embeddings::EmbedJob) -> Result<crate::embeddings::EmbedOutput, String> {
        Ok(crate::embeddings::EmbedOutput { vectors: job.inputs.iter().map(|_| vec![0.6, 0.8]).collect(), prompt_tokens: 3, pooling: crate::embeddings::Pooling::Mean, pooling_from_file: false, normalized: job.normalize })
    }
    fn set_keep_alive(&self, k: Option<KeepAlive>) {
        self.keeps.lock().unwrap().push(k);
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

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-n2-keep-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake { keeps: Mutex::new(vec![]), chats: Mutex::new(0) });
    let engine: Arc<dyn Engine> = Arc::new(fake.clone());
    let settings = Settings { engine_kind: "native".into(), model: "local-model".into(), ctx_size: 4096, ..Settings::default() };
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

async fn post(r: &Rig, path: &str, body: Value) -> (u16, String) {
    let c = reqwest::Client::builder().timeout(SECS(60)).no_proxy().build().unwrap();
    let resp = c.post(format!("http://127.0.0.1:{}{path}", r.port)).header("Authorization", "Bearer testkey").json(&body).send().await.expect("request");
    (resp.status().as_u16(), resp.text().await.expect("body"))
}

fn last_keep(r: &Rig) -> Option<Option<KeepAlive>> {
    r.fake.keeps.lock().unwrap().last().copied()
}

/// One request per route, each with the same field; what the engine's idle layer was told is what the request said.
#[tokio::test]
async fn keep_alive_reaches_the_engine_on_the_messages_responses_and_embeddings_routes() {
    let r = rig().await;
    let msg = |extra: Value| {
        let mut b = json!({ "model": "local-model", "max_tokens": 8, "messages": [{ "role": "user", "content": "hi" }] });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    };
    // Anthropic /v1/messages
    let (s, t) = post(&r, "/v1/messages", msg(json!({ "keep_alive": "5m" }))).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(300)))), "/v1/messages \"5m\"");
    let (s, t) = post(&r, "/v1/messages", msg(json!({ "keep_alive": -1, "stream": true }))).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::Forever)), "/v1/messages -1");
    let (s, t) = post(&r, "/v1/messages", msg(json!({}))).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(None), "/v1/messages without the field goes back to the setting");
    // OpenAI /v1/responses
    let (s, t) = post(&r, "/v1/responses", json!({ "model": "local-model", "input": "hi", "keep_alive": 0 })).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(Duration::ZERO))), "/v1/responses 0");
    // embeddings of the chat model (no dedicated model is installed): its own idle layer takes the value
    let (s, t) = post(&r, "/v1/embeddings", json!({ "input": "a", "keep_alive": "30s" })).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(30)))), "/v1/embeddings");
    let (s, t) = post(&r, "/api/embed", json!({ "model": "local-model", "input": ["a"], "keep_alive": "1h" })).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(3600)))), "/api/embed");
    let (s, t) = post(&r, "/api/embeddings", json!({ "model": "local-model", "prompt": "a", "keep_alive": -1 })).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::Forever)), "/api/embeddings");
}

#[tokio::test]
async fn a_bad_keep_alive_is_refused_before_any_model_work() {
    let r = rig().await;
    let msg = json!({ "model": "local-model", "max_tokens": 8, "messages": [{ "role": "user", "content": "hi" }] });
    let cases: Vec<(&str, Value)> = vec![
        ("/v1/messages", { let mut b = msg.clone(); b["keep_alive"] = json!("soon"); b }),
        ("/v1/messages", { let mut b = msg.clone(); b["keep_alive"] = json!([1]); b }),
        ("/v1/responses", json!({ "model": "local-model", "input": "hi", "keep_alive": "soon" })),
        ("/v1/embeddings", json!({ "input": "a", "keep_alive": "5 minutes" })),
        ("/v1/embeddings", json!({ "input": "a", "keep_alive": true })),
        ("/v1/rerank", json!({ "query": "q", "documents": ["a"], "keep_alive": "soon" })),
        ("/api/embed", json!({ "model": "local-model", "input": "a", "keep_alive": "soon" })),
    ];
    for (path, body) in cases {
        let (s, t) = post(&r, path, body.clone()).await;
        assert_eq!(s, 400, "{path} {body}: {t}");
        assert!(t.contains("keep_alive"), "{path}: the answer names the field: {t}");
    }
    assert!(r.fake.keeps.lock().unwrap().is_empty(), "the engine was told nothing");
    assert_eq!(*r.fake.chats.lock().unwrap(), 0, "no chat was started");
}

/// The rerank body: the field is accepted and read (a model is not needed to check that).
#[test]
fn the_rerank_body_accepts_keep_alive() {
    let ok = |extra: Value| {
        let mut b = json!({ "query": "q", "documents": ["a", "b"] });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        crate::rerank::parse_request(&b)
    };
    assert_eq!(ok(json!({})).unwrap().keep_alive, None);
    assert_eq!(ok(json!({ "keep_alive": "10m" })).unwrap().keep_alive, Some(KeepAlive::For(SECS(600))));
    assert_eq!(ok(json!({ "keep_alive": -1 })).unwrap().keep_alive, Some(KeepAlive::Forever));
    assert_eq!(ok(json!({ "keep_alive": 0 })).unwrap().keep_alive, Some(KeepAlive::For(Duration::ZERO)));
    assert!(ok(json!({ "keep_alive": "never" })).unwrap_err().contains("keep_alive"));
    assert!(ok(json!({ "keepalive": 1 })).unwrap_err().contains("keep_alive"), "a misspelt field is still refused, and the list names the right one");
}

// ------------------------------------------------------------------------------------------------ s2: the `X-Buriti-Keep-Alive` header
// `BURITI_PLANT_S2=<n>`: 1 = `/v1/messages` ignores the header, 2 = the header wins over the body (also Whisper's form field).

fn headers_with(v: &str) -> axum::http::HeaderMap {
    let mut h = axum::http::HeaderMap::new();
    h.insert(KEEP_ALIVE_HEADER, axum::http::HeaderValue::from_str(v).unwrap());
    h
}

async fn post_h(r: &Rig, path: &str, header: Option<&str>, body: Value) -> (u16, String) {
    let c = reqwest::Client::builder().timeout(SECS(60)).no_proxy().build().unwrap();
    let mut req = c.post(format!("http://127.0.0.1:{}{path}", r.port)).header("Authorization", "Bearer testkey").json(&body);
    if let Some(h) = header {
        req = req.header("X-Buriti-Keep-Alive", h);
    }
    let resp = req.send().await.expect("request");
    (resp.status().as_u16(), resp.text().await.expect("body"))
}

#[test]
fn the_header_is_read_with_the_parser_of_the_body_field() {
    let k = |v: &str| keep_alive_from_headers(&headers_with(v));
    assert_eq!(k("300").unwrap(), Some(KeepAlive::For(SECS(300))));
    assert_eq!(k("5m").unwrap(), Some(KeepAlive::For(SECS(300))));
    assert_eq!(k("1h30m").unwrap(), Some(KeepAlive::For(SECS(5400))));
    assert_eq!(k("0").unwrap(), Some(KeepAlive::For(Duration::ZERO)));
    assert_eq!(k("-1").unwrap(), Some(KeepAlive::Forever));
    assert_eq!(k("  7 ").unwrap(), Some(KeepAlive::For(SECS(7))), "spaces around the value are ignored");
    assert_eq!(k("").unwrap(), None, "an empty header (an unset variable in a client) is no header");
    assert_eq!(keep_alive_from_headers(&axum::http::HeaderMap::new()).unwrap(), None);
    for bad in ["soon", "5 minutes", "NaN", "1e999x"] {
        let e = k(bad).unwrap_err();
        assert!(e.contains("X-Buriti-Keep-Alive") && !e.contains("`keep_alive`"), "{bad}: the error names the header: {e}");
    }
    // the body wins; null counts as absent; a bad header is refused even when the body has a value
    let mut b = json!({ "keep_alive": "10s" });
    apply_header_keep_alive(&headers_with("5m"), &mut b).unwrap();
    assert_eq!(b["keep_alive"], "10s");
    let mut b = json!({ "keep_alive": null });
    apply_header_keep_alive(&headers_with("5m"), &mut b).unwrap();
    assert_eq!(parse_keep_alive(&b).unwrap(), Some(KeepAlive::For(SECS(300))));
    let mut b = json!({ "keep_alive": "10s" });
    assert!(apply_header_keep_alive(&headers_with("soon"), &mut b).is_err());
}

/// One request per route with only the header: the engine's idle layer is told the header's value.
#[tokio::test]
async fn the_keep_alive_header_reaches_the_engine_on_every_route() {
    let r = rig().await;
    let msg = json!({ "model": "local-model", "max_tokens": 8, "messages": [{ "role": "user", "content": "hi" }] });
    let cases: Vec<(&str, &str, Value, KeepAlive)> = vec![
        ("/v1/messages", "5m", msg.clone(), KeepAlive::For(SECS(300))),
        ("/v1/messages", "-1", { let mut b = msg.clone(); b["stream"] = json!(true); b }, KeepAlive::Forever),
        ("/v1/chat/completions", "90", msg.clone(), KeepAlive::For(SECS(90))),
        ("/v1/completions", "2m", json!({ "model": "local-model", "prompt": "hi" }), KeepAlive::For(SECS(120))),
        ("/v1/responses", "0", json!({ "model": "local-model", "input": "hi" }), KeepAlive::For(Duration::ZERO)),
        ("/v1/embeddings", "30s", json!({ "input": "a" }), KeepAlive::For(SECS(30))),
        ("/api/embed", "1h", json!({ "model": "local-model", "input": ["a"] }), KeepAlive::For(SECS(3600))),
        ("/api/embeddings", "-1", json!({ "model": "local-model", "prompt": "a" }), KeepAlive::Forever),
        ("/api/chat", "45", json!({ "model": "local-model", "stream": false, "messages": [{ "role": "user", "content": "hi" }] }), KeepAlive::For(SECS(45))),
        ("/api/generate", "10m", json!({ "model": "local-model", "stream": false, "prompt": "hi" }), KeepAlive::For(SECS(600))),
    ];
    for (path, h, body, want) in cases {
        let before = r.fake.keeps.lock().unwrap().len();
        let (s, t) = post_h(&r, path, Some(h), body).await;
        assert!(s != 400, "{path} header {h}: {s} {t}");
        let keeps = r.fake.keeps.lock().unwrap();
        assert_eq!(keeps.len(), before + 1, "{path}: the engine was told once");
        assert_eq!(keeps.last().copied(), Some(Some(want)), "{path} header {h}");
    }
    // no header and no body field: the setting applies, as before
    let (s, _) = post_h(&r, "/v1/messages", None, msg).await;
    assert_eq!(s, 200);
    assert_eq!(last_keep(&r), Some(None), "no header, no field");
}

#[tokio::test]
async fn the_body_wins_over_the_keep_alive_header() {
    let r = rig().await;
    let msg = |k: Value| json!({ "model": "local-model", "max_tokens": 8, "keep_alive": k, "messages": [{ "role": "user", "content": "hi" }] });
    let (s, t) = post_h(&r, "/v1/messages", Some("5m"), msg(json!(10))).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(10)))), "/v1/messages: the body's 10 s, not the header's 5 min");
    let (s, t) = post_h(&r, "/v1/chat/completions", Some("-1"), msg(json!("20s"))).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(20)))), "/v1/chat/completions");
    let (s, t) = post_h(&r, "/v1/embeddings", Some("1h"), json!({ "input": "a", "keep_alive": 0 })).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(Duration::ZERO))), "/v1/embeddings: a body 0 is a value, not absence");
    let (s, t) = post_h(&r, "/api/chat", Some("1h"), json!({ "model": "local-model", "stream": false, "keep_alive": "15s", "messages": [{ "role": "user", "content": "hi" }] })).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(15)))), "/api/chat");
    // a null body field counts as absent: the header applies
    let (s, t) = post_h(&r, "/v1/messages", Some("7"), msg(Value::Null)).await;
    assert_eq!(s, 200, "{t}");
    assert_eq!(last_keep(&r), Some(Some(KeepAlive::For(SECS(7)))));
}

#[tokio::test]
async fn a_bad_keep_alive_header_is_refused_naming_the_header() {
    let r = rig().await;
    let msg = json!({ "model": "local-model", "max_tokens": 8, "messages": [{ "role": "user", "content": "hi" }] });
    let cases: Vec<(&str, Value)> = vec![
        ("/v1/messages", msg.clone()),
        ("/v1/chat/completions", msg.clone()),
        ("/v1/completions", json!({ "model": "local-model", "prompt": "hi" })),
        ("/v1/responses", json!({ "model": "local-model", "input": "hi" })),
        ("/v1/embeddings", json!({ "input": "a" })),
        ("/v1/rerank", json!({ "query": "q", "documents": ["a"] })),
        ("/v1/audio/transcriptions", json!({})),
        ("/api/embed", json!({ "model": "local-model", "input": "a" })),
        ("/api/embeddings", json!({ "model": "local-model", "prompt": "a" })),
        ("/api/chat", json!({ "model": "local-model", "messages": [{ "role": "user", "content": "hi" }] })),
        ("/api/generate", json!({ "model": "local-model", "prompt": "hi" })),
    ];
    for (path, body) in cases {
        let (s, t) = post_h(&r, path, Some("soon"), body).await;
        assert_eq!(s, 400, "{path}: {t}");
        assert!(t.contains("X-Buriti-Keep-Alive"), "{path}: the answer names the header: {t}");
    }
    assert!(r.fake.keeps.lock().unwrap().is_empty(), "the engine was told nothing");
    assert_eq!(*r.fake.chats.lock().unwrap(), 0, "no chat was started");
}
