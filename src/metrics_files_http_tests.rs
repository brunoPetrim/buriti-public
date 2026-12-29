//! `GET /metrics` and `/v1/files` through the real HTTP server (axum) with a fake engine behind the idle layer the program uses. No model.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    audio::AudioCaps,
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    image::VisionCaps,
    media_order::IMAGE,
    server::{router, AppState, Engines},
    v1_images::tests::png_bytes,
    wavconv::tests::wav,
};

#[derive(Default)]
struct Fake {
    asked: Mutex<Vec<ChatRequest>>,
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "Buriti (fake)"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.asked.lock().unwrap().push(req);
        let end = json!({ "choices": [{ "index": 0, "delta": { "content": "" }, "finish_reason": "stop" }], "usage": { "prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9 } });
        let chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = vec![
            Ok(Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"private answer\"},\"finish_reason\":null}]}\n\n")),
            Ok(Bytes::from(format!("data: {end}\n\n"))),
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];
        Ok(Box::pin(stream::iter(chunks)))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    fn audio(&self) -> Option<AudioCaps> {
        Some(AudioCaps { chunk_seconds: 30, tokens_per_chunk: 187, languages: vec![] })
    }
    fn vision(&self) -> Option<VisionCaps> {
        Some(VisionCaps { tile: 8, per_tile: 4, max_grid: 2, longest_edge: 0, fit: None })
    }
}

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    home: std::path::PathBuf,
}

async fn rig() -> Rig {
    let home = std::env::temp_dir().join(format!("buriti-{}", crate::openai::rand_id("a70api")));
    std::fs::create_dir_all(&home).unwrap();
    let paths = Paths { home: home.clone(), models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json") };
    let history = HistoryStore::open(home.join("history"), &home.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake::default());
    let engine: Arc<dyn Engine> = Arc::new(crate::idle::IdleEngine::new(fake.clone(), paths.clone()));
    let settings = Settings { engine_kind: "native".into(), ctx_size: 8192, model_path: home.join("diary-of-ana.gguf").display().to_string(), ..Settings::default() };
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
    Rig { port, fake, home }
}

impl Rig {
    fn ask(&self, method: &str, path: &str) -> reqwest::RequestBuilder {
        let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap();
        c.request(reqwest::Method::from_bytes(method.as_bytes()).unwrap(), format!("http://127.0.0.1:{}{path}", self.port)).header("Authorization", "Bearer testkey")
    }

    async fn upload(&self, name: &str, data: &[u8], anthropic: bool) -> (u16, Value) {
        let mut body = format!("--BnD\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n--BnD\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n\r\n").into_bytes();
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n--BnD--\r\n");
        let mut r = self.ask("POST", "/v1/files").header("Content-Type", "multipart/form-data; boundary=BnD").body(body);
        if anthropic {
            r = r.header("anthropic-version", "2023-06-01");
        }
        json_of(r).await
    }

    /// The id of a file that must be accepted.
    async fn id(&self, name: &str, data: &[u8]) -> String {
        let (s, v) = self.upload(name, data, false).await;
        assert_eq!(s, 200, "{v}");
        v["id"].as_str().unwrap().to_string()
    }

    async fn post(&self, path: &str, body: &Value) -> (u16, Value) {
        json_of(self.ask("POST", path).header("Content-Type", "application/json").body(body.to_string())).await
    }

    fn last(&self) -> ChatRequest {
        self.fake.asked.lock().unwrap().pop().expect("the engine was not asked")
    }

    fn never_asked(&self) -> bool {
        self.fake.asked.lock().unwrap().is_empty()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

async fn json_of(r: reqwest::RequestBuilder) -> (u16, Value) {
    let r = r.send().await.expect("request");
    let s = r.status().as_u16();
    let t = r.text().await.unwrap();
    (s, serde_json::from_str(&t).unwrap_or(Value::String(t)))
}

const CHAT: &str = "/v1/chat/completions";

fn user(parts: Value) -> Value {
    json!({ "messages": [{ "role": "user", "content": parts }] })
}

fn picture() -> Vec<u8> {
    png_bytes(20, 9, png::ColorType::Rgb, png::BitDepth::Eight, &vec![200; 20 * 9 * 3])
}

fn sound() -> Vec<u8> {
    let data: Vec<u8> = (0..16_000).flat_map(|i| ((i % 100) as i16 * 50).to_le_bytes()).collect();
    wav(1, 16, 1, 16_000, &data)
}

// ------------------------------------------------------------------------------------------------ metrics

fn value(text: &str, series: &str) -> f64 {
    text.lines().find_map(|l| l.strip_prefix(series)?.strip_prefix(' ')?.parse().ok()).unwrap_or(0.0)
}

async fn metrics(r: &Rig) -> String {
    let a = r.ask("GET", "/metrics").send().await.unwrap();
    assert_eq!(a.status(), 200);
    assert_eq!(a.headers()["content-type"], "text/plain; version=0.0.4; charset=utf-8");
    a.text().await.unwrap()
}

#[tokio::test]
async fn a70_api_metrics_need_the_key_and_say_nothing_private() {
    let r = rig().await;
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/metrics", r.port);
    assert_eq!(c.get(&url).send().await.unwrap().status(), 401, "no key");
    assert_eq!(c.get(&url).header("Authorization", "Bearer wrong").send().await.unwrap().status(), 401);
    assert_eq!(c.get(&url).header("X-Buriti-Token", "t").send().await.unwrap().status(), 401, "the token of the page is not the key");
    assert_eq!(c.get(&url).header("Authorization", "Bearer testkey").header("Host", "evil.example").send().await.unwrap().status(), 401);

    let before = metrics(&r).await;
    let id = r.id("secret-name.txt", b"private file").await;
    let (s, v) = r.post(CHAT, &user(json!([{ "type": "text", "text": "private question" }, { "type": "file", "file": { "file_id": id.clone() } }]))).await;
    assert_eq!(s, 200, "{v}");
    let after = metrics(&r).await;
    // other tests of this process count too: the numbers can only be larger
    for (series, by) in [
        ("buriti_answers_total{result=\"ok\"}", 1.0),
        ("buriti_prompt_tokens_total", 7.0),
        ("buriti_output_tokens_total", 2.0),
        ("buriti_time_to_first_word_seconds_count", 1.0),
        ("buriti_answer_duration_seconds_count", 1.0),
        ("buriti_http_requests_total{door=\"v1_chat_completions\",status=\"2xx\"}", 1.0),
        ("buriti_http_requests_total{door=\"v1_files\",status=\"2xx\"}", 1.0),
    ] {
        assert!(value(&after, series) >= value(&before, series) + by, "{series}\n{after}");
    }
    assert!(after.contains("buriti_model_info{model=\"custom\",engine=\"own\"} 1\n"), "{after}");
    for private in ["private", "secret-name", "diary-of-ana", "testkey", id.as_str(), "gguf"] {
        assert!(!after.contains(private), "`{private}` is in the metrics");
    }
}

/// A request waits until its first word, not until its end; the count is of the process, so the test asks the type and not the total.
#[tokio::test]
async fn a70_api_a_request_stops_waiting_at_its_first_word() {
    use futures_util::StreamExt;
    let r = rig().await;
    let e = crate::idle::IdleEngine::new(r.fake.clone(), Paths { home: r.home.clone(), models: r.home.join("models"), engine_dir: r.home.join("engine"), history: r.home.join("history"), settings_file: r.home.join("settings.json") });
    let req = |text: &str| {
        let messages = vec![crate::engine::ChatMsg { role: "user".into(), content: text.into() }];
        ChatRequest { messages, temperature: None, max_tokens: None, stop: vec![], sampling: Default::default(), images: vec![], audios: vec![], constraint: None }
    };
    // many at once, more than the other tests of the process can hold
    const N: usize = 200;
    let mut open = Vec::new();
    for _ in 0..N {
        open.push(e.chat(req("x")).await.unwrap());
    }
    let waiting = || super::WAITING.load(super::Ordering::SeqCst);
    assert!(waiting() >= N, "{}", waiting());
    for s in open.iter_mut() {
        s.next().await.unwrap().unwrap(); // the first word
    }
    assert!(waiting() < N / 2, "{} still wait after their first word", waiting());
}

// ------------------------------------------------------------------------------------------------ files

#[tokio::test]
async fn a70_api_files_are_sent_listed_read_and_deleted() {
    let r = rig().await;
    let (s, v) = r.upload("notes.txt", b"hello", false).await;
    assert_eq!(s, 200, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    assert_eq!((&v["object"], &v["bytes"], &v["filename"], &v["purpose"], &v["status"]), (&json!("file"), &json!(5), &json!("notes.txt"), &json!("user_data"), &json!("processed")));
    assert_eq!(v["expires_at"].as_u64().unwrap() - v["created_at"].as_u64().unwrap(), 30 * 86_400);
    let (s, got) = json_of(r.ask("GET", &format!("/v1/files/{id}"))).await;
    assert_eq!((s, &got), (200, &v));
    let (_, l) = json_of(r.ask("GET", "/v1/files?purpose=user_data")).await;
    assert_eq!(l, json!({ "object": "list", "data": [v], "first_id": id, "last_id": id, "has_more": false }));
    let c = r.ask("GET", &format!("/v1/files/{id}/content")).send().await.unwrap();
    assert_eq!((c.status().as_u16(), c.headers()["content-disposition"].to_str().unwrap()), (200, "attachment; filename=\"notes.txt\""));
    assert_eq!(&c.bytes().await.unwrap()[..], b"hello");

    // the same file in the Anthropic shape
    let (_, a) = json_of(r.ask("GET", &format!("/v1/files/{id}")).header("anthropic-version", "2023-06-01")).await;
    assert_eq!((&a["type"], &a["mime_type"], &a["size_bytes"]), (&json!("file"), &json!("text/plain"), &json!(5)));
    assert!(a["created_at"].as_str().unwrap().ends_with('Z'), "{a}");

    let (s, d) = json_of(r.ask("DELETE", &format!("/v1/files/{id}"))).await;
    assert_eq!((s, d), (200, json!({ "id": id, "object": "file", "deleted": true })));
    let (s, e) = json_of(r.ask("GET", &format!("/v1/files/{id}"))).await;
    assert_eq!((s, &e["error"]["type"]), (404, &json!("invalid_request_error")));
    let (s, e) = json_of(r.ask("GET", &format!("/v1/files/{id}")).header("anthropic-version", "2023-06-01")).await;
    assert_eq!((s, &e["error"]["type"]), (404, &json!("not_found_error")));
    assert_eq!(std::fs::read_dir(r.home.join("api-files")).unwrap().flatten().filter(|e| !e.file_name().to_string_lossy().ends_with(".lock")).count(), 0);
}

#[tokio::test]
async fn a70_api_files_refuse_what_cannot_be_read_and_strangers() {
    let r = rig().await;
    let (s, v) = r.upload("a.mp3", b"ID3\x03\0\0\0", false).await;
    assert_eq!(s, 400, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("WAV"), "{v}");
    let (s, v) = json_of(r.ask("POST", "/v1/files").header("Content-Type", "application/json").body("{}")).await;
    assert_eq!(s, 400, "{v}");
    // the upload has a limit of its own, above the 8 MB of the other routes: a sound of 9 MB is accepted
    let big = wav(1, 16, 1, 16_000, &vec![0u8; 9 << 20]);
    assert_eq!(r.upload("long.wav", &big, false).await.0, 200);
    // no key, and a request that the network gate marked (it refuses these routes before; this is the second lock)
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    assert_eq!(c.get(format!("http://127.0.0.1:{}/v1/files", r.port)).send().await.unwrap().status(), 401);
    assert_eq!(json_of(r.ask("GET", "/v1/files").header("x-buriti-remote", "1")).await.0, 403);
    let id = r.id("a.txt", b"of the owner").await;
    let (s, v) = json_of(r.ask("POST", CHAT).header("x-buriti-remote", "1").body(user(json!([{ "type": "file", "file": { "file_id": id } }])).to_string())).await;
    assert_eq!(s, 403, "{v}");
    assert!(r.never_asked());
}

/// The Settings page: it lists and deletes with the token of the session, without the key of `/v1`.
#[tokio::test]
async fn a70_api_the_page_lists_and_deletes_the_stored_files() {
    let r = rig().await;
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/api/files-store", r.port);
    let page = |m: &str, tail: &str| c.request(reqwest::Method::from_bytes(m.as_bytes()).unwrap(), format!("{url}{tail}")).header("X-Buriti-Token", "t");
    let on_disk = || std::fs::read_dir(r.home.join("api-files")).map(|d| d.flatten().filter(|e| !e.file_name().to_string_lossy().ends_with(".lock")).count()).unwrap_or(0);

    let (s, v) = json_of(page("GET", "")).await;
    assert_eq!((s, &v["files"], &v["count"], &v["bytes"]), (200, &json!([]), &json!(0), &json!(0)), "nothing was sent yet: {v}");
    let a = r.id("a.txt", b"aaa").await;
    r.id("b.txt", b"bbbb").await;
    r.id("c.txt", b"c").await;
    let (_, v) = json_of(page("GET", "")).await;
    let names: Vec<&str> = v["files"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap()).collect();
    assert_eq!((names.len(), &v["count"], &v["max_count"]), (3, &json!(3), &json!(200)));
    let first = v["files"].as_array().unwrap().iter().find(|f| f["id"] == a.as_str()).unwrap();
    assert_eq!((&first["name"], &first["bytes"], first["ends"].as_u64().unwrap() - first["sent"].as_u64().unwrap()), (&json!("a.txt"), &json!(3), 30 * 86_400));

    // no token, the key of `/v1` in its place, a device of the network
    assert_eq!(c.get(&url).send().await.unwrap().status(), 401);
    assert_eq!(c.get(&url).header("Authorization", "Bearer testkey").send().await.unwrap().status(), 401);
    for (m, tail) in [("GET", String::new()), ("DELETE", String::new()), ("DELETE", format!("/{a}"))] {
        let (s, v) = json_of(page(m, &tail).header("x-buriti-remote", "1")).await;
        assert_eq!((s, &v["code"]), (403, &json!("err_api_files_owner")), "{m} {tail}: {v}");
    }
    assert_eq!(on_disk(), 6, "content and entry of three files");

    let (s, v) = json_of(page("DELETE", &format!("/{a}"))).await;
    assert_eq!((s, v["files"].as_array().unwrap().len()), (200, 2), "{v}");
    assert_eq!(on_disk(), 4, "the sealed content left the disk");
    let (s, v) = json_of(page("DELETE", &format!("/{a}"))).await;
    assert_eq!((s, &v["code"]), (404, &json!("err_api_files_gone")));
    let (s, v) = json_of(page("DELETE", "")).await;
    assert_eq!((s, &v["files"], &v["count"]), (200, &json!([]), &json!(0)), "{v}");
    assert_eq!(on_disk(), 0);
}

#[tokio::test]
async fn a70_api_the_days_of_the_settings_count_for_new_files() {
    let r = rig().await;
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/api/settings", r.port);
    let (_, mut s) = json_of(c.get(&url).header("X-Buriti-Token", "t")).await;
    assert_eq!(s["api_file_days"], 30);
    let life = |v: &Value| v["expires_at"].as_u64().unwrap() - v["created_at"].as_u64().unwrap();
    let (_, old) = r.upload("old.txt", b"x", false).await;
    s["model_path"] = json!("");
    let mut save = |days: Value| {
        s["api_file_days"] = days;
        json_of(c.put(&url).header("X-Buriti-Token", "t").header("Content-Type", "application/json").body(s.to_string()))
    };
    for bad in [0, 91] {
        let (code, v) = save(json!(bad)).await;
        assert_eq!((code, &v["code"]), (400, &json!("err_api_file_days")), "{bad}: {v}");
    }
    let (code, v) = save(json!(7)).await;
    assert_eq!((code, &v["settings"]["api_file_days"]), (200, &json!(7)), "{v}");

    let (_, new) = r.upload("new.txt", b"x", false).await;
    assert_eq!(life(&new), 7 * 86_400);
    let (_, still) = json_of(r.ask("GET", &format!("/v1/files/{}", old["id"].as_str().unwrap()))).await;
    assert_eq!(life(&still), 30 * 86_400, "a file already stored keeps its date");
    // the time that the request asks for wins
    let body = "--BnD\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n--BnD\r\nContent-Disposition: form-data; name=\"expires_after[seconds]\"\r\n\r\n3600\r\n--BnD\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\n\r\nx\r\n--BnD--\r\n";
    let (code, v) = json_of(r.ask("POST", "/v1/files").header("Content-Type", "multipart/form-data; boundary=BnD").body(body)).await;
    assert_eq!((code, life(&v)), (200, 3_600), "{v}");
}

#[tokio::test]
async fn a70_api_a_cited_file_reaches_the_model_through_chat_completions() {
    let r = rig().await;
    let text = r.id("notes.md", "\u{FEFF}line `one`".as_bytes()).await;
    let (s, v) = r.post(CHAT, &user(json!([{ "type": "text", "text": "Summarize:" }, { "type": "file", "file": { "file_id": text } }, { "type": "text", "text": "Be short." }]))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().messages[0].content, "Summarize:\n\n### File: notes.md\n```\nline `one`\n```\n\nBe short.");

    // a picture keeps its place in the text
    let pic = r.id("p.png", &picture()).await;
    let (s, v) = r.post(CHAT, &user(json!([{ "type": "text", "text": "What is" }, { "type": "file", "file": { "file_id": pic } }]))).await;
    assert_eq!(s, 200, "{v}");
    let q = r.last();
    assert_eq!((q.messages[0].content.as_str(), q.images.len(), q.images[0].msg), (format!("What is{IMAGE}").as_str(), 1, 0));

    let snd = r.id("s.wav", &sound()).await;
    let (s, v) = r.post(CHAT, &user(json!([{ "type": "file", "file": { "file_id": snd } }, { "type": "text", "text": "What was said?" }]))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().audios[0].samples.len(), 16_000);

    // a PDF is read once: the second request uses the text that was kept (sealed) beside it
    let doc = b"%PDF-1.4 a70 chat test, sixty bytes of a document that is not one";
    let pdf = r.id("d.pdf", doc).await;
    let want = format!("### File: d.pdf\n```\nthe text of {} bytes\n```", doc.len());
    for _ in 0..2 {
        let (s, v) = r.post(CHAT, &user(json!([{ "type": "file", "file": { "file_id": pdf } }]))).await;
        assert_eq!(s, 200, "{v}");
        assert_eq!(r.last().messages[0].content, want);
    }
    assert_eq!(crate::v1_files::http_reads().lock().unwrap().iter().filter(|d| d[..] == doc[..]).count(), 1, "read again");

    // the content in the request itself, and what is refused before the engine
    let (s, v) = r.post(CHAT, &user(json!([{ "type": "file", "file": { "filename": "x.txt", "file_data": "data:text/plain;base64,aGk=" } }]))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().messages[0].content, "### File: x.txt\n```\nhi\n```");
    let gone = "file-0123456789abcdef01234567";
    let (s, v) = r.post(CHAT, &user(json!([{ "type": "file", "file": { "file_id": gone } }]))).await;
    assert_eq!(s, 404, "{v}");
    let (s, v) = r.post(CHAT, &json!({ "messages": [{ "role": "system", "content": [{ "type": "file", "file": { "file_id": gone } }] }] })).await;
    assert!(s == 400 && v["error"]["message"].as_str().unwrap().contains("user messages"), "{v}");
    let many: Vec<Value> = (0..11).map(|_| json!({ "type": "file", "file": { "file_data": "aGk=" } })).collect();
    assert_eq!(r.post(CHAT, &user(json!(many))).await.0, 400);
    assert!(r.never_asked());
}

#[tokio::test]
async fn a70_api_a_cited_file_reaches_the_model_through_responses_and_messages() {
    let r = rig().await;
    let text = r.id("n.txt", b"body").await;
    let pic = r.id("p.png", &picture()).await;
    let snd = r.id("s.wav", &sound()).await;
    let ask = |parts: Value| json!({ "input": [{ "role": "user", "content": parts }] });
    let (s, v) = r.post("/v1/responses", &ask(json!([{ "type": "input_file", "file_id": text.clone() }, { "type": "input_text", "text": "Why?" }]))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().messages[0].content, "### File: n.txt\n```\nbody\n```\n\nWhy?");
    for p in [json!({ "type": "input_image", "file_id": pic.clone(), "detail": "low" }), json!({ "type": "input_file", "file_id": pic.clone() })] {
        let (s, v) = r.post("/v1/responses", &ask(json!([p]))).await;
        assert_eq!(s, 200, "{v}");
        assert_eq!(r.last().images.len(), 1);
    }
    let (s, v) = r.post("/v1/responses", &ask(json!([{ "type": "input_file", "file_id": snd.clone() }]))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().audios.len(), 1);
    let (s, v) = r.post("/v1/responses", &ask(json!([{ "type": "input_image", "file_id": text.clone() }]))).await;
    assert!(s == 400 && v["error"]["message"].as_str().unwrap().contains("PNG"), "{v}");

    let msgs = |b: Value| json!({ "model": "buriti", "max_tokens": 9, "messages": [{ "role": "user", "content": [b, { "type": "text", "text": "Why?" }] }] });
    let doc = |id: &str| json!({ "type": "document", "title": "Report 1/2", "context": "from ana", "source": { "type": "file", "file_id": id } });
    let (s, v) = r.post("/v1/messages", &msgs(doc(&text))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().messages[0].content, "### File: Report 1/2\nfrom ana\n```\nbody\n```\n\nWhy?");
    let (s, v) = r.post("/v1/messages", &msgs(json!({ "type": "image", "source": { "type": "file", "file_id": pic.clone() } }))).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.last().images.len(), 1);
    // a picture in a document block, a request for citations and an id that is not there
    let mut cite = doc(&text);
    cite["citations"] = json!({ "enabled": true });
    for (b, status, word) in [(doc(&pic), 400, "document"), (cite, 400, "citations"), (doc("file-0123456789abcdef01234567"), 404, "No file")] {
        let (s, v) = r.post("/v1/messages", &msgs(b)).await;
        assert_eq!((s, &v["type"]), (status, &json!("error")), "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(word), "{v}");
    }
    assert!(r.never_asked());
}
