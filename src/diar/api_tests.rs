//! The catalog, the form fields, the shape of the answer, and the whole request through the real HTTP server with a fake Whisper model and fake
//! speaker networks. No model file is read and nothing is downloaded.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    api::{body, parse_speakers, Loader, LOADERS},
    catalog,
    join::Line,
    nets::{EmbNet, SegNet},
    pipeline_tests::{talk, Loudness, Pitch},
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    native::whisper::{align::Word, decode::Segment, Transcript},
    server::{router, AppState, Engines},
    whisper::native_tests::{fake_loader, FakeModel},
};

#[test]
fn a70_diar_catalog_rows_are_complete() {
    for f in &catalog::FILES {
        assert!(f.url.starts_with("https://huggingface.co/") && f.url.ends_with(".onnx"), "{}", f.name);
        // a pinned revision, never a branch that can move
        let rev = f.url.split("/resolve/").nth(1).and_then(|r| r.split('/').next()).unwrap();
        assert!(rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_hexdigit()), "{}", f.url);
        assert!(f.sha256.len() == 64 && f.sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "{}", f.name);
        assert!(f.size > 1_000_000 && !f.license.is_empty() && f.license_url.starts_with("https://") && !f.credits.is_empty());
    }
    assert!(catalog::FILES[1].credits[0].contains("CC BY 4.0"), "the licence asks for the credit");
    assert_eq!(catalog::total_size(), 32_517_217);
    let s = catalog::specs(Some("http://127.0.0.1:9/"));
    assert!(s.iter().all(|p| p.url.starts_with("http://127.0.0.1:9/") && p.url.contains("/resolve/")));
    assert_eq!(catalog::specs(None)[0].url, catalog::FILES[0].url);
}

#[test]
fn a70_diar_the_number_of_people_is_checked() {
    assert_eq!((parse_speakers("1"), parse_speakers("20")), (Ok(1), Ok(20)));
    for bad in ["0", "21", "-1", "two", "1.5", ""] {
        assert!(parse_speakers(bad).unwrap_err().contains("num_speakers"), "{bad}");
    }
}

#[test]
fn a70_diar_the_answer_has_the_shape_of_the_openai_api() {
    let lines = [Line { start: 0.031, end: 1.999, text: "Hi.".into(), speaker: Some(1) }, Line { start: 2.0, end: 3.0, text: "Hm.".into(), speaker: None }];
    assert_eq!(
        body(&lines, "Hi. Hm.", 3.2),
        json!({
            "task": "transcribe", "duration": 3.2, "text": "Hi. Hm.", "usage": { "type": "duration", "seconds": 4 },
            "segments": [
                { "type": "transcript.text.segment", "id": "seg_0", "start": 0.03, "end": 2.0, "text": "Hi.", "speaker": "B" },
                { "type": "transcript.text.segment", "id": "seg_1", "start": 2.0, "end": 3.0, "text": "Hm.", "speaker": "unknown" },
            ],
        })
    );
}

// ------------------------------------------------------------------------------------------------ through HTTP

struct Idle;

#[async_trait]
impl Engine for Idle {
    fn name(&self) -> &'static str {
        "idle"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _r: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _r: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    dir: PathBuf,
    whisper: Arc<FakeModel>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn seg(words: &[(f32, f32, &str)], start: f32, end: f32) -> Segment {
    let words: Vec<Word> = words.iter().map(|w| Word { start_s: w.0, end_s: w.1, text: format!(" {}", w.2) }).collect();
    Segment { start_s: start, end_s: end, text: words.iter().map(|w| w.text.as_str()).collect(), words, ..Default::default() }
}

/// What Whisper would hear in `talk()`: the first piece holds two people.
fn heard(with_words: bool) -> Transcript {
    let mut segments = vec![
        seg(&[(0.5, 1.5, "Hello"), (1.5, 3.8, "there."), (4.8, 6.0, "Good"), (6.0, 7.8, "morning.")], 0.0, 8.0),
        seg(&[(8.6, 10.0, "How"), (10.0, 11.0, "are"), (11.0, 12.8, "you?")], 8.5, 13.0),
        seg(&[(14.0, 17.0, "Fine.")], 13.5, 18.0),
    ];
    if !with_words {
        segments.iter_mut().for_each(|s| s.words.clear());
    }
    Transcript { text: "unused".into(), language: Some("en".into()), segments }
}

async fn rig(engine: &str) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-diar-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(paths.whisper_models_dir()).unwrap();
    std::fs::write(paths.whisper_models_dir().join("ggml-tiny.bin"), b"m").unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let whisper = crate::whisper::Whisper::new(paths.clone());
    // word times only when the route asks for them, as the real engine does
    let (loader, _, model) = fake_loader(Box::new(|_, o, _| Ok(heard(o.word_timestamps))), false);
    whisper.set_loader_for_test(loader);
    let nets: Loader = Arc::new(|_: &Path| Ok((Box::new(Loudness) as Box<dyn SegNet + Send>, Box::new(Pitch::new()) as Box<dyn EmbNet + Send>)));
    LOADERS.lock().unwrap().push((port, nets));
    let idle: Arc<dyn Engine> = Arc::new(Idle);
    let state = Arc::new(AppState {
        whisper,
        paths,
        settings: RwLock::new(Settings { transcribe_engine: engine.into(), whisper_model: "tiny".into(), whisper_engine: "native".into(), ..Default::default() }),
        engines: Engines { llama: idle.clone(), native: idle },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, dir, whisper: model }
}

impl Rig {
    fn install(&self) {
        let d = catalog::folder(&self.dir.join("models"));
        std::fs::create_dir_all(&d).unwrap();
        for f in &catalog::FILES {
            std::fs::write(d.join(f.file), b"not read: the networks are fakes").unwrap();
        }
    }

    async fn send(&self, req: reqwest::RequestBuilder) -> (u16, Value) {
        let r = req.header("X-Buriti-Token", "t").header("Authorization", "Bearer testkey").send().await.expect("request");
        let status = r.status().as_u16();
        let text = r.text().await.expect("body");
        // the routes of the page answer an error as text, which may be the JSON of a coded error
        (status, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    async fn ask(&self, path: &str, extra: &[(&str, &str)]) -> (u16, Value) {
        let wav = crate::transcribe::wav_of(&talk());
        let mut out: Vec<u8> = Vec::new();
        let fields = [("model", "whisper-1"), ("response_format", "diarized_json")];
        for (n, v) in fields.iter().chain(extra) {
            out.extend(format!("--BnD\r\nContent-Disposition: form-data; name=\"{n}\"\r\n\r\n{v}\r\n").bytes());
        }
        out.extend_from_slice(b"--BnD\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n");
        out.extend_from_slice(&wav);
        out.extend_from_slice(b"\r\n--BnD--\r\n");
        self.send(client().post(self.url(path)).header("Content-Type", "multipart/form-data; boundary=BnD").body(out)).await
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().timeout(std::time::Duration::from_secs(60)).build().unwrap()
}

const V1: &str = "/v1/audio/transcriptions";

#[tokio::test]
async fn a70_diar_a_transcript_says_who_spoke() {
    let r = rig("whisper").await;
    r.install();
    // the API and the route of the page are the same code
    for path in [V1, "/api/transcribe"] {
        let (st, v) = r.ask(path, &[("chunking_strategy", "auto")]).await;
        assert_eq!(st, 200, "{path}: {v}");
        let got: Vec<(&str, &str)> = v["segments"].as_array().unwrap().iter().map(|s| (s["speaker"].as_str().unwrap(), s["text"].as_str().unwrap())).collect();
        assert_eq!(got, vec![("A", "Hello there."), ("B", "Good morning."), ("A", "How are you?"), ("B", "Fine.")], "{path}");
        assert_eq!((v["task"].as_str(), v["duration"].as_f64(), v["usage"]["seconds"].as_u64()), (Some("transcribe"), Some(18.0), Some(18)));
        assert_eq!(v["text"], "Hello there. Good morning. How are you? Fine.");
        assert_eq!((v["segments"][0]["end"].as_f64(), v["segments"][1]["start"].as_f64()), (Some(3.8), Some(4.8)));
    }
    let (st, v) = r.ask(V1, &[("num_speakers", "1")]).await;
    assert_eq!(st, 200, "{v}");
    assert!(v["segments"].as_array().unwrap().iter().all(|s| s["speaker"] == "A"), "{v}");
    assert_eq!(v["segments"].as_array().unwrap().len(), 3, "nothing to cut with one person");
}

#[tokio::test]
async fn a70_diar_without_the_models_it_is_refused_before_any_work() {
    let r = rig("whisper").await;
    let (st, v) = r.ask(V1, &[]).await;
    assert_eq!((st, v["error"]["type"].as_str()), (409, Some("speaker_model_not_ready")), "{v}");
    assert!(r.whisper.asked.lock().unwrap().is_empty(), "the transcription must not have started");
}

#[tokio::test]
async fn a70_diar_what_it_does_not_do_is_refused() {
    let r = rig("whisper").await;
    r.install();
    for (extra, word) in [(("num_speakers", "0"), "num_speakers"), (("chunking_strategy", "server_vad"), "chunking_strategy"), (("known_speaker_names[]", "Ana"), "known_speaker_names"), (("timestamp_granularities[]", "word"), "verbose_json")] {
        let (st, v) = r.ask(V1, &[extra]).await;
        assert_eq!(st, 400, "{extra:?}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains(word), "{v}");
    }
    let (st, v) = r.ask("/v1/audio/translations", &[]).await;
    assert_eq!(st, 400, "{v}");
    let other = rig("voxtral").await;
    other.install();
    let (st, v) = other.ask(V1, &[]).await;
    assert!(st == 400 && v["error"]["message"].as_str().unwrap().contains("Whisper"), "{v}");
    assert!(r.whisper.asked.lock().unwrap().is_empty() && other.whisper.asked.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a70_diar_the_model_card_and_the_delete() {
    let r = rig("whisper").await;
    let (st, v) = r.send(client().get(r.url("/api/diar/model"))).await;
    assert_eq!((st, v["installed"].as_bool(), v["installing"].as_bool(), v["files"].as_array().map(Vec::len)), (200, Some(false), Some(false), Some(2)), "{v}");
    assert_eq!((v["files"][0]["license"].as_str(), v["files"][1]["license"].as_str()), (Some("MIT"), Some("CC-BY-4.0")));
    r.install();
    let (_, v) = r.send(client().get(r.url("/api/diar/model"))).await;
    assert_eq!(v["installed"], true);
    // the counter is one for the whole process: another test may be working right now
    let mut last = (0, Value::Null);
    for _ in 0..600 {
        last = r.send(client().post(r.url("/api/diar/delete"))).await;
        if last.0 != 409 {
            break;
        }
        assert_eq!(last.1["code"], "err_diar_in_use", "{}", last.1);
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!((last.0, last.1["removed"].as_bool()), (200, Some(true)), "{}", last.1);
    assert!(!catalog::installed(&r.dir.join("models")));
}
