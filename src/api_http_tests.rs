//! D103 through the real HTTP server (axum) with a fake engine: audio transcriptions, images, forced `tool_choice` and
//! `/v1/responses`. What is refused (and never reaches the engine), what the engine receives, and the answers. No model.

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
    server::{router, AppState, Engines},
    v1_images::tests::{data_url, png_bytes},
    wavconv::tests::wav,
};

/// What the fake can do and what it answers.
#[derive(Clone)]
struct Setup {
    audio: bool,
    vision: bool,
    constraint: bool,
    ctx: u32,
    /// the chunks of the answer
    reply: Vec<Value>,
    /// the engine has its own transcription (as llama.cpp may), behind the idle wrapper the server uses
    own_transcribe: bool,
    /// port of a fake whisper-server: the settings choose Whisper and the model is "installed" (D122)
    whisper_port: Option<u16>,
    /// the engine reports the Qwen3-Coder XML tool format instead of the Hermes JSON one
    xml_tools: bool,
    /// the settings choose Whisper with the built-in engine, behind a fake model (`whisper::native_tests`): no server of any kind
    whisper_native: bool,
}

fn chunk(text: &str, finish: Option<&str>) -> Value {
    json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": finish }] })
}

impl Default for Setup {
    fn default() -> Self {
        let mut last = chunk("", Some("stop"));
        last["usage"] = json!({ "prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9 });
        Setup { audio: true, vision: true, constraint: true, ctx: 4096, reply: vec![chunk(" hello", None), chunk(" world", None), last], own_transcribe: false, whisper_port: None, xml_tools: false, whisper_native: false }
    }
}

struct Fake {
    setup: Setup,
    asked: Mutex<Vec<ChatRequest>>,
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
        self.asked.lock().unwrap().push(req);
        let mut chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = self.setup.reply.iter().map(|c| Ok(Bytes::from(format!("data: {c}\n\n")))).collect();
        chunks.push(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
        Ok(Box::pin(stream::iter(chunks)))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn transcribe(&self, job: crate::engine::TranscribeJob) -> Result<ByteStream, String> {
        if !self.setup.own_transcribe {
            return self.chat(job.into_chat()).await;
        }
        // text chunks, the shape of a raw completion
        let text = format!("own {} {}", job.language.unwrap_or_default(), job.audio.samples.len());
        let c = json!({ "choices": [{ "index": 0, "text": text, "finish_reason": "stop" }] });
        let chunk: Result<Bytes, Box<dyn std::error::Error + Send + Sync>> = Ok(Bytes::from(format!("data: {c}\n\n")));
        Ok(Box::pin(stream::iter(vec![chunk])))
    }
    fn tool_support(&self) -> crate::tools::ToolSupport {
        if self.setup.xml_tools {
            return crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::QwenXml { next: true, schemas: vec![] });
        }
        crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None })
    }
    fn supports_constraint(&self) -> bool {
        self.setup.constraint
    }
    fn audio(&self) -> Option<AudioCaps> {
        self.setup.audio.then(|| AudioCaps { chunk_seconds: 30, tokens_per_chunk: 187, languages: vec![] })
    }
    fn vision(&self) -> Option<VisionCaps> {
        self.setup.vision.then_some(VisionCaps { tile: 8, per_tile: 4, max_grid: 2, longest_edge: 0, fit: None })
    }
}

async fn rig(setup: Setup) -> (u16, Arc<Fake>) {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-api-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let ctx_size = setup.ctx;
    let fake = Arc::new(Fake { setup, asked: Mutex::new(vec![]) });
    let mut engine: Arc<dyn Engine> = fake.clone();
    if fake.setup.own_transcribe {
        engine = Arc::new(crate::idle::IdleEngine::new(engine, paths.clone()));
    }
    let whisper = crate::whisper::Whisper::new(paths.clone());
    let mut settings = Settings { engine_kind: "native".into(), ctx_size, ..Settings::default() };
    if let Some(p) = fake.setup.whisper_port {
        std::fs::create_dir_all(paths.whisper_models_dir()).unwrap();
        std::fs::write(paths.whisper_models_dir().join("ggml-tiny.bin"), b"m").unwrap();
        whisper.attach_for_test(p, "/pfx", "tiny", 0).await;
        (settings.transcribe_engine, settings.whisper_model) = ("whisper".into(), "tiny".into());
    }
    if fake.setup.whisper_native {
        std::fs::create_dir_all(paths.whisper_models_dir()).unwrap();
        std::fs::write(paths.whisper_models_dir().join("ggml-tiny.bin"), b"m").unwrap();
        whisper.set_loader_for_test(crate::whisper::native_tests::fake_loader(crate::whisper::native_tests::canned_handler(), false).0);
        (settings.transcribe_engine, settings.whisper_model, settings.whisper_engine) = ("whisper".into(), "tiny".into(), "native".into());
    }
    let state = Arc::new(AppState {
        whisper,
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

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap()
}

async fn post(port: u16, path: &str, content_type: &str, body: Vec<u8>) -> (u16, String) {
    let r = client()
        .post(format!("http://127.0.0.1:{port}{path}"))
        .header("Authorization", "Bearer testkey")
        .header("Content-Type", content_type)
        .body(body)
        .send()
        .await
        .expect("request");
    (r.status().as_u16(), r.text().await.expect("body"))
}

async fn post_json(port: u16, path: &str, body: &Value) -> (u16, String) {
    post(port, path, "application/json", body.to_string().into_bytes()).await
}

fn message(text: &str) -> String {
    serde_json::from_str::<Value>(text).unwrap()["error"]["message"].as_str().unwrap_or_else(|| panic!("no error message in {text}")).to_string()
}

const TRANSCRIBE: &str = "/v1/audio/transcriptions";
const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";
const FORM: &str = "multipart/form-data; boundary=BnD";

fn form(parts: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for (n, v) in parts {
        let file = if *n == "file" { "; filename=\"a.wav\"" } else { "" };
        out.extend(format!("--BnD\r\nContent-Disposition: form-data; name=\"{n}\"{file}\r\n\r\n").bytes());
        out.extend_from_slice(v);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"--BnD--\r\n");
    out
}

/// One second of 44.1 kHz stereo.
fn stereo_wav(seconds: usize) -> Vec<u8> {
    let data: Vec<u8> = (0..44100 * seconds).flat_map(|i| [(i % 100) as i16 * 50, (i % 70) as i16 * -50]).flat_map(i16::to_le_bytes).collect();
    wav(1, 16, 2, 44100, &data)
}

// ------------------------------------------------------------------ audio

#[tokio::test]
async fn whisper_transcribes_with_real_times_and_needs_no_chat_model() {
    use crate::whisper::tests::fake_whisper;
    let (wport, seen) = fake_whisper().await;
    // the chat engine cannot hear at all: Whisper does not need it
    let (port, fake) = rig(Setup { audio: false, whisper_port: Some(wport), ..Default::default() }).await;
    let w = stereo_wav(2);
    let ask = |fmt: &str, lang: Option<&str>| {
        let mut parts: Vec<(&str, Vec<u8>)> = vec![("model", b"whisper-1".to_vec()), ("file", w.clone()), ("response_format", fmt.as_bytes().to_vec())];
        if let Some(l) = lang {
            parts.push(("language", l.as_bytes().to_vec()));
        }
        let body = form(&parts.iter().map(|(n, v)| (*n, v.as_slice())).collect::<Vec<_>>());
        async move { post(port, TRANSCRIBE, FORM, body).await }
    };
    let (st, text) = ask("json", Some("en")).await;
    assert_eq!((st, serde_json::from_str::<Value>(&text).unwrap()), (200, json!({ "text": "Hello there. General Kenobi." })), "{text}");
    let (st, srt) = ask("srt", None).await;
    assert_eq!(st, 200, "{srt}");
    assert_eq!(srt, "1
00:00:00,000 --> 00:00:02,500
Hello there.

2
00:00:02,500 --> 00:00:06,500
General Kenobi.

");
    let (_, vtt) = ask("vtt", None).await;
    assert!(vtt.starts_with("WEBVTT

00:00:00.000 --> 00:00:02.500
Hello there.
"), "{vtt}");
    let (_, v) = ask("verbose_json", None).await;
    let v: Value = serde_json::from_str(&v).unwrap();
    assert_eq!((v["segments"][1]["start"].as_f64(), v["segments"][1]["end"].as_f64(), v["language"].as_str()), (Some(2.5), Some(6.5), Some("english")));
    assert_eq!(v["duration"].as_f64(), Some(2.0), "the duration of the audio sent, not of the model");
    let (_, t) = ask("text", None).await;
    assert_eq!(t, "Hello there. General Kenobi.
");
    // the server was asked with one block: no 30 s splitting, one request per call, and the chat engine was never used
    assert_eq!(seen.lock().unwrap().len(), 5);
    assert!(fake.asked.lock().unwrap().is_empty());
    // a server error becomes a 502, a server that is not installed or has no model a 409
    let (st, e) = ask("json", Some("xx")).await;
    assert_eq!(st, 502, "{e}");
    assert!(message(&e).contains("500"), "{e}");
}

#[tokio::test]
async fn whisper_gives_word_times_and_the_other_engines_refuse_them() {
    use crate::whisper::tests::fake_whisper;
    let (wport, _seen) = fake_whisper().await;
    let (port, _fake) = rig(Setup { audio: false, whisper_port: Some(wport), ..Default::default() }).await;
    let w = stereo_wav(2);
    let ask = |extra: Vec<(&str, &'static [u8])>| {
        let mut parts: Vec<(&str, &[u8])> = vec![("model", &b"m"[..]), ("file", &w[..]), ("response_format", &b"verbose_json"[..])];
        parts.extend(extra);
        let body = form(&parts);
        async move { post(port, TRANSCRIBE, FORM, body).await }
    };
    // `word` alone: the words and no segments, as the OpenAI API does
    let (st, t) = ask(vec![("timestamp_granularities[]", &b"word"[..])]).await;
    let v: Value = serde_json::from_str(&t).unwrap();
    assert_eq!(st, 200, "{t}");
    assert_eq!(v["words"][1], json!({ "word": "there.", "start": 1.0, "end": 2.5 }), "{t}");
    assert_eq!(v["words"].as_array().unwrap().len(), 4);
    assert!(v.get("segments").is_none(), "{t}");
    // both, in any order: segments and words
    let (st, t) = ask(vec![("timestamp_granularities[]", &b"word"[..]), ("timestamp_granularities[]", &b"segment"[..])]).await;
    let v: Value = serde_json::from_str(&t).unwrap();
    assert_eq!((st, v["segments"].as_array().map(Vec::len), v["words"].as_array().map(Vec::len)), (200, Some(2), Some(4)), "{t}");
    // segments only: no words
    let (_, t) = ask(vec![("timestamp_granularities[]", &b"segment"[..])]).await;
    let v: Value = serde_json::from_str(&t).unwrap();
    assert!(v.get("words").is_none() && v["segments"].is_array(), "{t}");
    // a chat audio model gives no word times: refused, not ignored
    let (port2, fake) = rig(Setup::default()).await;
    let body = form(&[("model", b"m"), ("file", &w), ("response_format", b"verbose_json"), ("timestamp_granularities[]", &b"word"[..])]);
    let (st, t) = post(port2, TRANSCRIBE, FORM, body).await;
    assert_eq!(st, 400, "{t}");
    assert!(message(&t).contains("Whisper") && message(&t).contains("word"), "{t}");
    assert!(fake.asked.lock().unwrap().is_empty());
}

#[tokio::test]
async fn transcription_converts_the_wav_and_returns_the_text() {
    let (port, fake) = rig(Setup::default()).await;
    let w = stereo_wav(2);
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"whisper-1"), ("file", &w), ("language", b"pt")])).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), json!({ "text": "hello world" }));
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"m"), ("file", &w), ("response_format", b"text"), ("temperature", b"0.3")])).await;
    assert_eq!((status, text.as_str()), (200, "hello world\n"));
    let asked = fake.asked.lock().unwrap();
    let a = &asked[0];
    assert_eq!(a.audios.len(), 1);
    assert_eq!(a.audios[0].samples.len(), 32000, "2 s resampled to 16 kHz mono");
    assert_eq!(crate::audio::parse_wav(&a.audios[0].wav).unwrap(), a.audios[0].samples);
    assert_eq!(a.messages.len(), 1);
    assert_eq!(a.messages[0].content, "Transcribe audio to text (language: pt)");
    assert_eq!((a.temperature, a.sampling.repeat_penalty, a.max_tokens), (Some(0.0), Some(1.0), Some(80)));
    assert_eq!(asked[1].messages[0].content, "Transcribe audio to text");
    assert_eq!(asked[1].temperature, Some(0.3));
}

#[tokio::test]
async fn an_engine_can_have_its_own_transcription() {
    let (port, fake) = rig(Setup { own_transcribe: true, ..Default::default() }).await;
    let w = stereo_wav(2);
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"m"), ("file", &w), ("language", b"de")])).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), json!({ "text": "own de 32000" }));
    assert!(fake.asked.lock().unwrap().is_empty(), "not the chat route");
}

#[tokio::test]
async fn transcription_refuses_what_it_does_not_do() {
    let (port, fake) = rig(Setup::default()).await;
    let w = stereo_wav(1);
    for (body, word) in [
        (form(&[("model", b"m"), ("file", b"ID3\x03\0\0\0\0\0\0mp3 data")]), "MP3"),
        (form(&[("model", b"m"), ("file", b"OggS\0\x02 opus")]), "Ogg"),
        (form(&[("model", b"m"), ("file", &w), ("response_format", b"xml")]), "response_format"),
        (form(&[("model", b"m"), ("file", &w), ("prompt", b"x")]), "prompt"),
        (form(&[("file", &w)]), "model"),
        (form(&[("model", b"m")]), "file"),
    ] {
        let (status, text) = post(port, TRANSCRIBE, FORM, body).await;
        assert_eq!(status, 400, "{word}: {text}");
        assert!(message(&text).contains(word), "{word}: {text}");
    }
    let (status, text) = post_json(port, TRANSCRIBE, &json!({ "model": "m" })).await;
    assert_eq!(status, 400);
    assert!(message(&text).contains("multipart"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty());
    // the key is required here as everywhere else
    // An unauthorized request is answered with 401 before its body is read; the server then closes the connection with data
    // still unread and the client may see a reset (Windows error 10053) instead of the answer. Both mean "refused": what must
    // hold is that the engine is never asked. (This was the intermittent failure of the full suite, seen on 2026-12-02.)
    let refused = |r: Result<reqwest::Response, reqwest::Error>| match r {
        Ok(r) => r.status().as_u16() == 401,
        Err(e) => e.is_request(),
    };
    let r = client().post(format!("http://127.0.0.1:{port}{TRANSCRIBE}")).header("Content-Type", FORM).body(form(&[("model", b"m"), ("file", &w)])).send().await;
    assert!(refused(r), "a request without the key must be refused");
    let r = client().post(format!("http://127.0.0.1:{port}{TRANSCRIBE}")).header("Authorization", "Bearer testkey").header("Host", "evil.example").header("Content-Type", FORM).body(form(&[("model", b"m"), ("file", &w)])).send().await;
    assert!(refused(r), "a request with a foreign Host must be refused");
    assert!(fake.asked.lock().unwrap().is_empty());
}

#[tokio::test]
async fn transcription_body_limit_is_its_own() {
    let (port, fake) = rig(Setup { ctx: 32768, ..Default::default() }).await;
    // 55 s of 44.1 kHz stereo is 9.7 MB, over the 8 MB limit of the other /v1 routes
    let w = stereo_wav(55);
    assert!(w.len() > 9 * 1024 * 1024);
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"m"), ("file", &w)])).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(fake.asked.lock().unwrap()[0].audios[0].samples.len(), 55 * 16000);
    // The chat keeps its limit. The server answers 413 and stops reading while the client is still sending 9 MB: on Windows the client
    // can then see the connection reset (WSAECONNABORTED, os error 10053) instead of the answer (the Windows CI of 0.8.2 saw exactly that),
    // so a transport error is accepted like in the check below; what must not happen is a 200 or a request that reached the engine
    // (`fake.asked` is checked at the end).
    let r = client().post(format!("http://127.0.0.1:{port}{CHAT}")).header("Authorization", "Bearer testkey").header("Content-Type", "application/json").body(json!({ "messages": [{ "role": "user", "content": "x".repeat(9 << 20) }] }).to_string()).send().await;
    assert!(r.map_or(true, |r| r.status().as_u16() == 413), "the chat keeps its limit");
    // above the transcription limit the server stops reading
    let r = client().post(format!("http://127.0.0.1:{port}{TRANSCRIBE}")).header("Authorization", "Bearer testkey").header("Content-Type", FORM).body(vec![0u8; crate::transcribe::MAX_BODY + 1]).send().await;
    assert!(r.map_or(true, |r| r.status().as_u16() == 413));
    assert_eq!(fake.asked.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn transcription_needs_audio_context_and_a_complete_answer() {
    let w = stereo_wav(2);
    let f = || form(&[("model", b"m"), ("file", &w)]);
    let (port, _) = rig(Setup { audio: false, ..Default::default() }).await;
    let (status, text) = post(port, TRANSCRIBE, FORM, f()).await;
    assert_eq!(status, 400);
    assert!(message(&text).contains("does not accept audio"), "{text}");
    let (port, fake) = rig(Setup { ctx: 256, ..Default::default() }).await;
    let (status, text) = post(port, TRANSCRIBE, FORM, f()).await;
    assert_eq!(status, 400);
    assert!(message(&text).contains("context"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty());
    // a cut transcription and an engine error are errors, not text
    let (port, _) = rig(Setup { reply: vec![chunk("half", Some("length"))], ..Default::default() }).await;
    let (status, text) = post(port, TRANSCRIBE, FORM, f()).await;
    assert_eq!(status, 400, "{text}");
    let mut e = chunk("[boom]", Some("stop"));
    e["buriti_error"] = json!({ "code": "err_audio_invalid", "en": "boom happened" });
    let (port, _) = rig(Setup { reply: vec![e], ..Default::default() }).await;
    let (status, text) = post(port, TRANSCRIBE, FORM, f()).await;
    assert_eq!(status, 502, "{text}");
    assert_eq!(message(&text), "boom happened");
    let (port, _) = rig(Setup { reply: vec![chunk("never ends", None)], ..Default::default() }).await;
    assert_eq!(post(port, TRANSCRIBE, FORM, f()).await.0, 502);
}

// ------------------------------------------------------------------ images

fn image_part(w: u32, h: u32) -> Value {
    let png = png_bytes(w, h, png::ColorType::Rgb, png::BitDepth::Eight, &vec![200; (w * h * 3) as usize]);
    json!({ "type": "image_url", "image_url": { "url": data_url("image/png", &png) } })
}

#[tokio::test]
async fn an_image_reaches_the_engine_as_tiles_of_its_message() {
    let (port, fake) = rig(Setup::default()).await;
    let body = json!({ "messages": [{ "role": "system", "content": "s" }, { "role": "user", "content": [image_part(20, 9), { "type": "text", "text": "what is it?" }] }] });
    let (status, text) = post_json(port, CHAT, &body).await;
    assert_eq!(status, 200, "{text}");
    let asked = fake.asked.lock().unwrap();
    let r = &asked[0];
    // the mark keeps the place where the picture was written (ROADMAP 62)
    assert_eq!(r.messages[1].content, format!("{}what is it?", crate::media_order::IMAGE));
    assert_eq!(r.images.len(), 1);
    assert_eq!((r.images[0].msg, r.images[0].grid, r.images[0].tiles.len()), (1, (2, 2), 5));
    assert!(r.images[0].tiles.iter().all(|t| t.len() == 8 * 8 * 3 && t.iter().all(|&b| b == 200)));
}

#[tokio::test]
async fn images_that_cannot_be_handled_are_refused() {
    let (port, fake) = rig(Setup::default()).await;
    let user = |content: Value| json!({ "messages": [{ "role": "user", "content": content }] });
    let remote = json!({ "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } });
    let broken = json!({ "type": "image_url", "image_url": { "url": data_url("image/png", b"\x89PNG\r\n\x1a\nnope") } });
    let five = user(json!([image_part(2, 2), image_part(2, 2), image_part(2, 2), image_part(2, 2), image_part(2, 2)]));
    for (body, word) in [(user(json!([remote])), "does not fetch"), (user(json!([broken])), "Cannot read"), (five, "4 images per request")] {
        let (status, text) = post_json(port, CHAT, &body).await;
        assert_eq!(status, 400, "{word}: {text}");
        assert!(message(&text).contains(word), "{word}: {text}");
    }
    assert!(fake.asked.lock().unwrap().is_empty());
    let (port, fake) = rig(Setup { vision: false, ..Default::default() }).await;
    let (status, text) = post_json(port, CHAT, &user(json!([image_part(2, 2)]))).await;
    assert_eq!(status, 400);
    assert!(message(&text).contains("does not accept images"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty());
    // 5 tiles x 4 vectors + 8 = 28 tokens do not fit in a context of 24
    let (port, fake) = rig(Setup { ctx: 24, ..Default::default() }).await;
    let (status, text) = post_json(port, CHAT, &user(json!([image_part(20, 20)]))).await;
    assert_eq!(status, 400, "{text}");
    assert!(message(&text).contains("context"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty());
}

/// A21-S26: several images in one message and in several messages reach the engine in order, each pointing at its message.
#[tokio::test]
async fn several_images_reach_the_engine_in_order() {
    let (port, fake) = rig(Setup::default()).await;
    let body = json!({ "messages": [
        { "role": "user", "content": [image_part(2, 2), { "type": "text", "text": "first" }, image_part(4, 4)] },
        { "role": "assistant", "content": "ok" },
        { "role": "user", "content": [{ "type": "text", "text": "and this?" }, image_part(8, 8)] }] });
    let (status, text) = post_json(port, CHAT, &body).await;
    assert_eq!(status, 200, "{text}");
    let asked = fake.asked.lock().unwrap();
    let r = &asked[0];
    assert_eq!(r.images.iter().map(|i| i.msg).collect::<Vec<_>>(), vec![0, 0, 2]);
    let m = crate::media_order::IMAGE;
    assert_eq!(r.messages[2].content, format!("and this?{m}"), "a picture written after the text stays after it");
    assert_eq!((r.messages[0].content.matches(m).count(), crate::media_order::scrub(&r.messages[0].content).as_str()), (2, "first"));
}

/// a69 (ROADMAP 62): a picture and a sound clip in one request keep their place in the text; a model without one of the two, or `tools`, is refused
/// with the text it always had.
#[tokio::test]
async fn a69_a_picture_and_a_sound_reach_the_engine_in_the_written_order() {
    use crate::media_order::{AUDIO, IMAGE, REFUSED};
    let clip = crate::audio::b64_encode(&crate::audio::wav_from_samples(&vec![100; 16_000]));
    let sound = json!({ "type": "input_audio", "input_audio": { "data": clip.clone(), "format": "wav" } });
    let text = |s: &str| json!({ "type": "text", "text": s });
    let body = json!({ "messages": [{ "role": "user", "content": [text("listen"), sound, text("look"), image_part(4, 4), text("answer")] }] });
    let (port, fake) = rig(Setup::default()).await;
    let (status, t) = post_json(port, CHAT, &body).await;
    assert_eq!(status, 200, "{t}");
    {
        let asked = fake.asked.lock().unwrap();
        let r = &asked[0];
        assert_eq!(r.messages[0].content, format!("listen{AUDIO}look{IMAGE}answer"));
        assert_eq!((r.images.len(), r.images[0].msg, r.audios.len(), r.audios[0].msg), (1, 0, 1, 0));
    }
    // the page: `media_order` says which one was attached first
    let tile = crate::audio::b64_encode(&[9u8; 8 * 8 * 3]);
    for (order, want) in [(json!(["image", "audio"]), format!("{IMAGE}hi{AUDIO}")), (json!(["audio", "image"]), format!("hi{AUDIO}{IMAGE}"))] {
        let b = json!({ "messages": [{ "role": "user", "content": "hi", "images": [{ "grid": [0, 0], "tiles": [tile.clone()] }], "audios": [clip.clone()], "media_order": order }] });
        let r = client().post(format!("http://127.0.0.1:{port}/api/chat")).header("X-Buriti-Token", "t").json(&b).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        assert_eq!(fake.asked.lock().unwrap().last().unwrap().messages[0].content, want);
    }
    // refused: no eyes, no ears, tools
    for setup in [Setup { vision: false, ..Default::default() }, Setup { audio: false, ..Default::default() }] {
        let (port, fake) = rig(setup).await;
        let (status, t) = post_json(port, CHAT, &body).await;
        assert_eq!((status, message(&t).as_str()), (400, REFUSED));
        assert!(fake.asked.lock().unwrap().is_empty());
    }
    let mut with_tools = body.clone();
    with_tools["tools"] = tools();
    let (status, t) = post_json(port, CHAT, &with_tools).await;
    assert_eq!((status, message(&t).as_str()), (400, REFUSED));
}

/// A21-S26: images together with `tools`: the image goes to the message that carries it AFTER the template rendered the messages
/// (two tool results are merged into one turn, so the index of the request is not the index of the prompt).
#[tokio::test]
async fn images_work_together_with_tools() {
    let (port, fake) = rig(Setup::default()).await;
    let body = json!({ "tools": tools(), "messages": [
        { "role": "system", "content": "s" },
        { "role": "user", "content": "look" },
        { "role": "assistant", "content": "", "tool_calls": [{ "id": "a", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }, { "id": "b", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Rome\"}" } }] },
        { "role": "tool", "tool_call_id": "a", "content": "sunny" },
        { "role": "tool", "tool_call_id": "b", "content": "rain" },
        { "role": "user", "content": [{ "type": "text", "text": "what is in this picture?" }, image_part(20, 9)] }] });
    let (status, text) = post_json(port, CHAT, &body).await;
    assert_eq!(status, 200, "{text}");
    let asked = fake.asked.lock().unwrap();
    let r = &asked[0];
    assert_eq!(r.images.len(), 1);
    let at = r.images[0].msg;
    assert_eq!(r.messages[at].role, "user");
    assert!(r.messages[at].content.contains("what is in this picture?"), "{:?}", r.messages);
    // the body had 6 messages; the template gives 5 (system, user, assistant, the two tool results as ONE user turn, the picture's turn)
    assert_eq!((r.messages.len(), at), (5, 4), "{:?}", r.messages);
    assert!(r.messages.iter().all(|m| !m.content.contains("buriti-image-")), "no sentinel is left in the prompt");
    assert!(r.messages[at].content.contains(&format!("what is in this picture?{}", crate::media_order::IMAGE)), "the picture stays where it was written");
    // a request that types the sentinel is not trusted: the image would be found twice
    let mut tricky = body.clone();
    tricky["messages"][1]["content"] = json!("\u{E000}buriti-image-0\u{E000}");
    let (status, text) = post_json(port, CHAT, &tricky).await;
    assert_eq!(status, 400, "{text}");
    assert!(message(&text).contains("more than once"), "{text}");
}

// ------------------------------------------------------------------ forced tool_choice

fn tools() -> Value {
    json!([{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } }])
}

const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

#[tokio::test]
async fn a_forced_choice_constrains_the_engine() {
    let (port, fake) = rig(Setup { reply: vec![chunk(CALL, Some("stop"))], ..Default::default() }).await;
    let body = |choice: Value| json!({ "messages": [{ "role": "user", "content": "x" }], "tools": tools(), "tool_choice": choice });
    for choice in [json!("required"), json!({ "type": "function", "function": { "name": "get_weather" } })] {
        let (status, text) = post_json(port, CHAT, &body(choice)).await;
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert!(v.get("buriti_tool_call_error").is_none());
    }
    assert_eq!(post_json(port, CHAT, &body(json!("auto"))).await.0, 200);
    let asked = fake.asked.lock().unwrap();
    for r in &asked[..2] {
        let g = r.constraint.as_ref().expect("a grammar");
        assert!(g.matches(CALL.as_bytes()));
        assert!(!g.matches(b"The weather is nice."));
    }
    assert!(asked[2].constraint.is_none(), "auto is not constrained");
}

// ------------------------------------------------------------------ Qwen3-Coder XML tool calls (XML tool calls, 2026-12-12)

const XML_CALL: &str = "Let me look.
<tool_call>
<function=get_weather>
<parameter=city>
007
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call>";

fn xml_tools() -> Value {
    json!([{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" } }, "required": ["city"] } } }])
}

#[tokio::test]
async fn xml_tool_calls_come_back_as_typed_tool_calls_streamed_and_not() {
    let (port, fake) = rig(Setup { xml_tools: true, reply: vec![chunk(XML_CALL, Some("stop"))], ..Default::default() }).await;
    let body = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": xml_tools() });
    let (status, text) = post_json(port, CHAT, &body).await;
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!((v["choices"][0]["finish_reason"].as_str(), m["content"].as_str()), (Some("tool_calls"), Some("Let me look.")), "{text}");
    assert_eq!(m["tool_calls"][0]["function"]["name"], "get_weather");
    // the string parameter keeps its text ("007"), the integer one is a number
    assert_eq!(m["tool_calls"][0]["function"]["arguments"], "{\"city\":\"007\",\"days\":3}", "{text}");
    assert!(v.get("buriti_tool_call_error").is_none());
    // streamed: the text comes out live, the call whole at the end
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let (status, sse) = post_json(port, CHAT, &streamed).await;
    assert_eq!(status, 200, "{sse}");
    let d = sse_deltas(&sse);
    assert_eq!(d.iter().filter_map(|x| x["content"].as_str()).collect::<String>(), "Let me look.", "{sse}");
    let calls: Vec<&Value> = d.iter().filter_map(|x| x.get("tool_calls")).collect();
    assert_eq!(calls.len(), 1, "{sse}");
    assert_eq!(calls[0][0]["function"]["arguments"], "{\"city\":\"007\",\"days\":3}");
    assert!(sse.contains("\"finish_reason\":\"tool_calls\"") && !sse.contains("buriti_tool_call_error") && !sse.contains("<tool_call>"), "{sse}");
    // the prompt the engine got is the XML one (the engine is the fake: it only records the request)
    let asked = fake.asked.lock().unwrap();
    let system = &asked[0].messages[0];
    assert!(system.role == "system" && system.content.contains("<function>
<name>get_weather</name>") && system.content.contains("<required>[\"city\"]</required>"), "{}", system.content);
    drop(asked);
    // forcing a call is accepted for this format now (its own grammar, `tools/xml_forced.rs`); the fake engine ignores the constraint
    for choice in [json!("required"), json!({ "type": "function", "function": { "name": "get_weather" } })] {
        let mut b = body.clone();
        b["tool_choice"] = choice;
        let (status, text) = post_json(port, CHAT, &b).await;
        assert_eq!(status, 200, "{text}");
    }
}

#[tokio::test]
async fn a_bad_xml_call_comes_back_as_text_with_the_error() {
    // the integer parameter is not a number, and the call is cut off in the second case
    for call in ["<tool_call>
<function=get_weather>
<parameter=city>
x
</parameter>
<parameter=days>
soon
</parameter>
</function>
</tool_call>", "<tool_call>
<function=get_weather>
<parameter=city>
Par"] {
        let (port, _) = rig(Setup { xml_tools: true, reply: vec![chunk(call, Some("length"))], ..Default::default() }).await;
        let body = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": xml_tools() });
        let (status, text) = post_json(port, CHAT, &body).await;
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((v["choices"][0]["message"]["content"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some(call), Some("length")), "{text}");
        assert!(v["choices"][0]["message"].get("tool_calls").is_none() && v["buriti_tool_call_error"].is_string(), "{text}");
        let mut streamed = body.clone();
        streamed["stream"] = json!(true);
        let (_, sse) = post_json(port, CHAT, &streamed).await;
        assert_eq!(sse_deltas(&sse).iter().filter_map(|x| x["content"].as_str()).collect::<String>(), call, "{sse}");
        assert!(sse.contains("buriti_tool_call_error") && !sse.contains("\"tool_calls\""), "{sse}");
    }
}

#[tokio::test]
async fn a_choice_that_cannot_be_forced_is_refused() {
    let (port, fake) = rig(Setup::default()).await;
    let mut bad_schema = tools();
    bad_schema[0]["function"]["parameters"]["properties"]["city"]["minLength"] = json!(2);
    for (body, word) in [
        (json!({ "messages": [{ "role": "user", "content": "x" }], "tools": bad_schema, "tool_choice": "required" }), "minLength"),
        (json!({ "messages": [{ "role": "user", "content": "x" }], "tool_choice": "required" }), "no `tools`"),
    ] {
        let (status, text) = post_json(port, CHAT, &body).await;
        assert_eq!(status, 400, "{word}: {text}");
        assert!(message(&text).contains(word), "{word}: {text}");
    }
    assert!(fake.asked.lock().unwrap().is_empty());
    let (port, fake) = rig(Setup { constraint: false, ..Default::default() }).await;
    let (status, text) = post_json(port, CHAT, &json!({ "messages": [{ "role": "user", "content": "x" }], "tools": tools(), "tool_choice": "required" })).await;
    assert_eq!(status, 400);
    assert!(message(&text).contains("own engine"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty());
}

// ------------------------------------------------------------------ responses

#[tokio::test]
async fn responses_text_streamed_and_not() {
    let (port, fake) = rig(Setup::default()).await;
    let (status, text) = post_json(port, RESPONSES, &json!({ "input": "hi", "instructions": "be brief", "max_output_tokens": 50, "temperature": 0.2 })).await;
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((v["object"].as_str(), v["status"].as_str()), (Some("response"), Some("completed")));
    assert_eq!(v["output"][0]["type"], "message");
    assert_eq!(v["output"][0]["content"][0], json!({ "type": "output_text", "text": " hello world", "annotations": [], "logprobs": [] }));
    assert_eq!(v["usage"]["input_tokens"], 7);
    {
        let asked = fake.asked.lock().unwrap();
        let r = &asked[0];
        assert_eq!(r.messages.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect::<Vec<_>>(), [("system", "be brief"), ("user", "hi")]);
        assert_eq!((r.max_tokens, r.temperature), (Some(50), Some(0.2)));
    }
    let (status, sse) = post_json(port, RESPONSES, &json!({ "input": "hi", "stream": true })).await;
    assert_eq!(status, 200);
    let names: Vec<&str> = sse.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
    assert_eq!(names.first(), Some(&"response.created"));
    assert_eq!(names.last(), Some(&"response.completed"));
    let data: Vec<Value> = sse.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str(j).unwrap()).collect();
    assert_eq!(names, data.iter().map(|d| d["type"].as_str().unwrap()).collect::<Vec<_>>());
    let deltas: String = data.iter().filter(|d| d["type"] == "response.output_text.delta").map(|d| d["delta"].as_str().unwrap()).collect();
    assert_eq!(deltas, " hello world");
    assert_eq!(data.last().unwrap()["response"]["usage"]["total_tokens"], 9);
}

#[tokio::test]
async fn responses_function_tools_and_images() {
    let (port, fake) = rig(Setup { reply: vec![chunk(CALL, Some("stop"))], ..Default::default() }).await;
    let tool = json!({ "type": "function", "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } });
    let (status, text) = post_json(port, RESPONSES, &json!({ "input": "weather in Paris?", "tools": [tool], "tool_choice": "required" })).await;
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["output"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!((v["output"][0]["type"].as_str(), v["output"][0]["name"].as_str()), (Some("function_call"), Some("get_weather")));
    assert_eq!(v["output"][0]["arguments"], "{\"city\":\"Paris\"}");
    assert!(fake.asked.lock().unwrap()[0].constraint.as_ref().unwrap().matches(CALL.as_bytes()));
    // the second turn: the call and its output come back in `input`
    let call_id = v["output"][0]["call_id"].clone();
    let input = json!([{ "role": "user", "content": "weather in Paris?" }, v["output"][0], { "type": "function_call_output", "call_id": call_id, "output": "20 C" }]);
    let (status, text) = post_json(port, RESPONSES, &json!({ "input": input, "tools": [tool] })).await;
    assert_eq!(status, 200, "{text}");
    let last = fake.asked.lock().unwrap().last().unwrap().messages.last().unwrap().content.clone();
    assert!(last.contains("<tool_response>") && last.contains("20 C"), "{last}");
    // an image
    let png = png_bytes(4, 4, png::ColorType::Rgb, png::BitDepth::Eight, &[9; 48]);
    let input = json!([{ "role": "user", "content": [{ "type": "input_text", "text": "?" }, { "type": "input_image", "image_url": data_url("image/png", &png) }] }]);
    assert_eq!(post_json(port, RESPONSES, &json!({ "input": input })).await.0, 200);
    assert_eq!(fake.asked.lock().unwrap().last().unwrap().images.len(), 1);
}

/// A27: the streamed Responses call through the server (D391 had no HTTP test): the XML call arrives in one delta, the JSON one in several.
#[tokio::test]
async fn responses_streamed_calls_over_http() {
    let tool = json!({ "type": "function", "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" } }, "required": ["city"] } });
    for (xml, text, args) in [(true, XML_CALL, "{\"city\":\"007\",\"days\":3}"), (false, CALL, "{\"city\":\"Paris\"}")] {
        let chars: Vec<char> = text.chars().collect();
        let mut reply: Vec<Value> = chars.chunks(5).map(|c| chunk(&c.iter().collect::<String>(), None)).collect();
        reply.push(chunk("", Some("stop")));
        let (port, _) = rig(Setup { xml_tools: xml, reply, ..Default::default() }).await;
        let (status, sse) = post_json(port, RESPONSES, &json!({ "input": "weather?", "tools": [tool], "stream": true })).await;
        assert_eq!(status, 200, "{sse}");
        let data: Vec<Value> = sse.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str(j).unwrap()).collect();
        let deltas: Vec<&str> = data.iter().filter(|d| d["type"] == "response.function_call_arguments.delta").map(|d| d["delta"].as_str().unwrap()).collect();
        assert_eq!(deltas.concat(), args, "{sse}");
        assert_eq!(deltas.len() == 1, xml, "{deltas:?}");
        let last = data.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        assert_eq!(last["response"]["output"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call").count(), 1, "{last}");
    }
}

#[tokio::test]
async fn responses_refusals_and_failures() {
    let (port, fake) = rig(Setup::default()).await;
    for (body, word) in [(json!({ "input": "x", "store": true }), "store"), (json!({ "input": "x", "previous_response_id": "r" }), "previous_response_id"), (json!({ "input": "x", "tools": [{ "type": "web_search" }] }), "web_search")] {
        let (status, text) = post_json(port, RESPONSES, &body).await;
        assert_eq!(status, 400, "{text}");
        assert!(message(&text).contains(word), "{text}");
    }
    assert_eq!(post(port, RESPONSES, "application/json", b"{nope".to_vec()).await.0, 400);
    let r = client().post(format!("http://127.0.0.1:{port}{RESPONSES}")).json(&json!({ "input": "x" })).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    assert!(fake.asked.lock().unwrap().is_empty());
    let mut e = chunk("[x]", Some("stop"));
    e["buriti_error"] = json!({ "code": "err_ctx_short", "en": "does not fit" });
    let (port, _) = rig(Setup { reply: vec![e], ..Default::default() }).await;
    let (status, text) = post_json(port, RESPONSES, &json!({ "input": "x" })).await;
    assert_eq!(status, 502);
    assert_eq!(message(&text), "does not fit");
    let (_, sse) = post_json(port, RESPONSES, &json!({ "input": "x", "stream": true })).await;
    assert!(sse.contains("event: response.failed") && !sse.contains("response.completed"), "{sse}");
}

// -------------------------------------------------------- reasoning_content (D136)

/// A chunk that carries only thinking text (what llama.cpp sends for a model that thinks aloud, such as gpt-oss).
fn thought(text: &str) -> Value {
    json!({ "choices": [{ "index": 0, "delta": { "reasoning_content": text, "content": null }, "finish_reason": null }] })
}

fn sse_deltas(sse: &str) -> Vec<Value> {
    sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| serde_json::from_str::<Value>(d).unwrap()["choices"][0]["delta"].clone()).collect()
}

#[tokio::test]
async fn reasoning_content_passes_through_v1_chat_streamed_and_not() {
    let mut last = chunk("", Some("stop"));
    last["usage"] = json!({ "prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11 });
    let reply = vec![thought("The user "), thought("wants hi."), chunk("Hi", None), chunk("!", None), last];
    let (port, _) = rig(Setup { reply, ..Default::default() }).await;
    let (status, text) = post_json(port, CHAT, &json!({ "messages": [{ "role": "user", "content": "hi" }] })).await;
    assert_eq!(status, 200, "{text}");
    let m = &serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"];
    assert_eq!((m["content"].as_str(), m["reasoning_content"].as_str()), (Some("Hi!"), Some("The user wants hi.")), "{text}");
    let (status, sse) = post_json(port, CHAT, &json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": true })).await;
    assert_eq!(status, 200, "{sse}");
    let d = sse_deltas(&sse);
    let thinking: String = d.iter().filter_map(|x| x["reasoning_content"].as_str()).collect();
    let said: String = d.iter().filter_map(|x| x["content"].as_str()).collect();
    assert_eq!((thinking.as_str(), said.as_str()), ("The user wants hi.", "Hi!"), "{sse}");
    // the thinking comes before the answer, and never in the same delta as the text
    let first_text = d.iter().position(|x| x["content"].as_str().is_some_and(|c| !c.is_empty())).unwrap();
    assert!(d[..first_text].iter().any(|x| x.get("reasoning_content").is_some()), "{sse}");
    // with tools the live text path passes it too
    let tools = json!([{ "type": "function", "function": { "name": "f", "parameters": { "type": "object", "properties": {} } } }]);
    let (_, sse) = post_json(port, CHAT, &json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": true, "tools": tools })).await;
    let d = sse_deltas(&sse);
    assert_eq!(d.iter().filter_map(|x| x["reasoning_content"].as_str()).collect::<String>(), "The user wants hi.", "{sse}");
    assert_eq!(d.iter().filter_map(|x| x["content"].as_str()).collect::<String>(), "Hi!", "{sse}");
}

#[tokio::test]
async fn without_reasoning_the_v1_chat_shape_is_unchanged() {
    let (port, _) = rig(Setup::default()).await;
    let (_, text) = post_json(port, CHAT, &json!({ "messages": [{ "role": "user", "content": "hi" }] })).await;
    let m = &serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"];
    assert_eq!(m, &json!({ "role": "assistant", "content": " hello world" }), "no reasoning_content field when the engine sent none");
    let (_, sse) = post_json(port, CHAT, &json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": true })).await;
    assert!(!sse.contains("reasoning_content"), "{sse}");
}

// ------------------------------------------------------ clips that are too short (D135, D138)

#[tokio::test]
async fn a_clip_under_one_and_a_half_seconds_is_refused_before_the_engine() {
    let (port, fake) = rig(Setup::default()).await;
    // 1 s of 44.1 kHz stereo: 16000 samples at 16 kHz
    let short = stereo_wav(1);
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"m"), ("file", &short)])).await;
    assert_eq!(status, 400, "{text}");
    assert!(message(&text).contains("too short") && message(&text).contains("1.0 s"), "{text}");
    assert!(fake.asked.lock().unwrap().is_empty(), "the engine never saw it");
    // 1.5 s passes (the boundary is inclusive): 24000 samples
    let secs15: Vec<u8> = (0..16000 * 3 / 2).flat_map(|i| ((i % 100) as i16 * 50).to_le_bytes()).collect();
    let w = wav(1, 16, 1, 16000, &secs15);
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"m"), ("file", &w)])).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(fake.asked.lock().unwrap().len(), 1);
    // Whisper is not affected (D135): a 1 s clip reaches it
    let (wport, seen) = crate::whisper::tests::fake_whisper().await;
    let (port, _) = rig(Setup { whisper_port: Some(wport), ..Default::default() }).await;
    let (status, text) = post(port, TRANSCRIBE, FORM, form(&[("model", b"m"), ("file", &short)])).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(seen.lock().unwrap().len(), 1);
}

// ------------------------------------------------------ /api/network (D138)

#[tokio::test]
async fn the_network_route_saves_validates_and_never_returns_the_password() {
    let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (port, _) = rig(Setup::default()).await;
    let url = format!("http://127.0.0.1:{port}/api/network");
    let call = |method: &str, body: Option<Value>, token: bool| {
        let c = client();
        let mut r = if method == "GET" { c.get(&url) } else { c.put(&url) };
        if token {
            r = r.header("X-Buriti-Token", "t");
        }
        if let Some(b) = body {
            r = r.json(&b);
        }
        async move {
            let resp = r.send().await.unwrap();
            (resp.status().as_u16(), resp.text().await.unwrap())
        }
    };
    assert_eq!(call("GET", None, false).await.0, 401, "the token is needed");
    let (st, text) = call("PUT", Some(json!({ "proxy_url": "http://proxy.corp.example:3128", "proxy_user": "ana", "proxy_password": "s3cret-pw", "no_proxy": "127.0.0.1,localhost" })), true).await;
    assert_eq!(st, 200, "{text}");
    assert!(!text.contains("s3cret-pw"));
    let (st, text) = call("GET", None, true).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((st, v["proxy_url"].as_str(), v["has_password"].as_bool(), v["system_certs"].as_bool()), (200, Some("http://proxy.corp.example:3128"), Some(true), Some(cfg!(feature = "system-certs"))), "{text}");
    assert!(!text.contains("s3cret-pw"), "{text}");
    // a refused value is a 400 with a code, and the saved values stay
    let (st, text) = call("PUT", Some(json!({ "proxy_url": "socks5://x:1" })), true).await;
    assert_eq!((st, crate::errcode::code_of(&text).as_deref()), (400, Some("err_proxy_url")), "{text}");
    assert_eq!(serde_json::from_str::<Value>(&call("GET", None, true).await.1).unwrap()["proxy_url"], "http://proxy.corp.example:3128");
    let (_, _) = call("PUT", Some(json!({ "proxy_url": "" })), true).await;
    crate::netcfg::reset_for_test();
}

// ------------------------------------------------------ /api/offline-kit (D147)

#[tokio::test]
async fn the_offline_kit_route_needs_the_token_and_lists_the_files_of_this_build() {
    let (port, _) = rig(Setup::default()).await;
    let url = format!("http://127.0.0.1:{port}/api/offline-kit");
    let r = client().get(&url).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401, "the session token is needed");
    // the API key of /v1 is not the session token
    let r = client().get(&url).header("Authorization", "Bearer testkey").send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    let r = client().get(&url).header("X-Buriti-Token", "t").send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let text = r.text().await.unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
    let files = v["files"].as_array().unwrap();
    let q = crate::catalog::find("qwen3-0.6b").unwrap();
    let row = files.iter().find(|f| f["id"] == "qwen3-0.6b" && f["kind"] == "model").unwrap();
    assert_eq!((row["file"].as_str(), row["sha256"].as_str(), row["size"].as_u64()), (Some(q.file), Some(q.sha256), Some(q.size)));
    assert!(v["hosts"].as_array().unwrap().iter().any(|h| h["host"] == "huggingface.co"));
    assert!(!text.contains("testkey"), "the key never goes into the list");
}

// ------------------------------------------------------------------ D152: /v1/rerank (refusals; the models are tested in rerank_tests)

#[tokio::test]
async fn rerank_route_has_the_v1_guard_and_refuses_before_any_model_work() {
    let (port, fake) = rig(Setup::default()).await;
    let url = format!("http://127.0.0.1:{port}/v1/rerank");
    let body = json!({ "query": "q", "documents": ["a", "b"] });
    // the key is required (the same middleware as the rest of /v1)
    let r = client().post(&url).json(&body).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    let r = client().post(&url).header("Authorization", "Bearer wrong").json(&body).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    // a foreign Host is refused even with the key (DNS rebinding)
    let r = client().post(&url).header("Authorization", "Bearer testkey").header("Host", "evil.example:80").json(&body).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    // bad bodies: 400 with the field named
    for (b, word) in [(json!({ "documents": ["a"] }), "query"), (json!({ "query": "q", "documents": [] }), "documents"), (json!({ "query": "q", "documents": ["a"], "rank_fields": ["x"] }), "rank_fields"), (json!({ "query": "q", "documents": ["a"], "top_n": 0 }), "top_n")] {
        let (s, t) = post_json(port, "/v1/rerank", &b).await;
        assert_eq!(s, 400, "{b}: {t}");
        assert!(message(&t).contains(word), "{t}");
    }
    let (s, t) = post(port, "/v1/rerank", "application/json", b"not json".to_vec()).await;
    assert_eq!(s, 400, "{t}");
    // no reranker installed: a clear 404 with a stable code, and the chat engine was never asked
    let (s, t) = post_json(port, "/v1/rerank", &body).await;
    assert_eq!(s, 404, "{t}");
    assert_eq!(serde_json::from_str::<Value>(&t).unwrap()["error"]["code"], "model_not_installed");
    let (s, t) = post_json(port, "/v1/rerank", &json!({ "model": "rerank-english-v3.0", "query": "q", "documents": ["a"] })).await;
    assert_eq!((s, serde_json::from_str::<Value>(&t).unwrap()["error"]["code"].as_str().map(str::to_string)), (404, Some("model_unknown".to_string())));
    let (s, t) = post_json(port, "/v1/rerank", &json!({ "model": "qwen3-0.6b", "query": "q", "documents": ["a"] })).await;
    assert_eq!((s, serde_json::from_str::<Value>(&t).unwrap()["error"]["code"].as_str().map(str::to_string)), (400, Some("model_not_reranker".to_string())));
    assert!(fake.asked.lock().unwrap().is_empty());
}

// ------------------------------------------------------ the built-in Whisper engine through the route (ROADMAP item 34)

#[tokio::test]
async fn the_built_in_whisper_engine_answers_every_format_with_no_server_and_no_chat_model() {
    let (port, fake) = rig(Setup { audio: false, whisper_native: true, ..Default::default() }).await;
    let w = stereo_wav(2);
    let ask = |fmt: &str, extra: Vec<(&str, &'static [u8])>| {
        let mut parts: Vec<(&str, &[u8])> = vec![("model", &b"whisper-1"[..]), ("file", &w[..]), ("response_format", fmt.as_bytes())];
        parts.extend(extra);
        let body = form(&parts);
        async move { post(port, TRANSCRIBE, FORM, body).await }
    };
    let (st, t) = ask("json", vec![("language", &b"pt"[..])]).await;
    assert_eq!((st, serde_json::from_str::<Value>(&t).unwrap()), (200, json!({ "text": "Ol\u{e1} mundo. Tudo bem?" })), "{t}");
    let (st, srt) = ask("srt", vec![]).await;
    assert_eq!((st, srt.as_str()), (200, "1\n00:00:00,000 --> 00:00:02,500\nOl\u{e1} mundo.\n\n2\n00:00:02,500 --> 00:00:06,500\nTudo bem?\n\n"));
    let (_, vtt) = ask("vtt", vec![]).await;
    assert!(vtt.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nOl\u{e1} mundo.\n"), "{vtt}");
    let (_, v) = ask("verbose_json", vec![]).await;
    let v: Value = serde_json::from_str(&v).unwrap();
    assert_eq!((v["segments"][1]["start"].as_f64(), v["segments"][1]["end"].as_f64(), v["language"].as_str()), (Some(2.5), Some(6.5), Some("pt")));
    assert_eq!(v["duration"].as_f64(), Some(2.0));
    let (_, text) = ask("text", vec![]).await;
    assert_eq!(text, "Ol\u{e1} mundo. Tudo bem?\n");
    assert!(fake.asked.lock().unwrap().is_empty(), "the chat engine was never used");
    // word times are built in since A26-I106; this fake model gives none, so the route says so instead of answering with empty times
    let (st, e) = ask("verbose_json", vec![("timestamp_granularities[]", &b"word"[..])]).await;
    assert_eq!(st, 502, "{e}");
    assert!(message(&e).contains("no word times"), "{e}");
}

#[tokio::test]
async fn a63_vad_filter_field_of_the_transcription_route() {
    let (port, _fake) = rig(Setup { audio: false, whisper_native: true, ..Default::default() }).await;
    let quiet = crate::transcribe::wav_of(&vec![0i16; 48_000]);
    let ask = |fmt: &str, vad: Option<&'static [u8]>| {
        let mut parts: Vec<(&str, &[u8])> = vec![("model", &b"whisper-1"[..]), ("file", &quiet[..]), ("response_format", fmt.as_bytes())];
        parts.extend(vad.map(|v| ("vad_filter", v)));
        let body = form(&parts);
        async move { post(port, TRANSCRIBE, FORM, body).await }
    };
    // off by default, and off when said so: the (fake) model hears the clip
    for vad in [None, Some(&b"false"[..]), Some(&b"0"[..])] {
        let (st, t) = ask("json", vad).await;
        assert_eq!((st, serde_json::from_str::<Value>(&t).unwrap()), (200, json!({ "text": "Ol\u{e1} mundo. Tudo bem?" })), "{t}");
    }
    let note = crate::vad::NO_SPEECH_NOTE;
    let (st, t) = ask("json", Some(&b"true"[..])).await;
    assert_eq!((st, serde_json::from_str::<Value>(&t).unwrap()), (200, json!({ "text": "", "note": note })), "{t}");
    let (_, t) = ask("verbose_json", Some(&b"True"[..])).await;
    assert_eq!(serde_json::from_str::<Value>(&t).unwrap(), json!({ "task": "transcribe", "duration": 3.0, "text": "", "segments": [], "note": note }));
    let (st, t) = ask("srt", Some(&b"1"[..])).await;
    assert_eq!((st, t.as_str()), (200, ""));
    let (_, t) = ask("vtt", Some(&b"1"[..])).await;
    assert_eq!(t, "WEBVTT\n\n");
    let (st, t) = ask("json", Some(&b"maybe"[..])).await;
    assert!(st == 400 && message(&t).contains("vad_filter"), "{t}");
    // the formats without a place for a note have it in a header
    let body = form(&[("model", &b"whisper-1"[..]), ("file", &quiet[..]), ("response_format", &b"text"[..]), ("vad_filter", &b"true"[..])]);
    let r = client().post(format!("http://127.0.0.1:{port}{TRANSCRIBE}")).header("Authorization", "Bearer testkey").header("Content-Type", FORM).body(body).send().await.unwrap();
    assert_eq!(r.headers().get("x-buriti-note").and_then(|h| h.to_str().ok()), Some(note));
    assert_eq!(r.text().await.unwrap(), "\n");
    // another engine: refused with the reason, never ignored
    let (port, _fake) = rig(Setup { audio: false, ..Default::default() }).await;
    let (st, t) = post(port, TRANSCRIBE, FORM, form(&[("model", &b"whisper-1"[..]), ("file", &quiet[..]), ("vad_filter", &b"true"[..])])).await;
    assert!(st == 400 && message(&t).contains("built-in Whisper engine only"), "{t}");
}
