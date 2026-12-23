//! Tests of `POST /v1/systemone` (`clef_api.rs`, fork B of the Clef lot): the request rules, the answer shape through the real HTTP
//! server with a fake decision model, which file is a decision model, and the guard of the route. No model file.
//!
//! NOT RUN when written (the lot forbids compiling). Planted bugs 10 to 13 of `BURITI_PLANT_A40_CLEFB` (top of `native/clef/encode.rs`)
//! are caught here; every test is named `a40_clefb_...`.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    clef_api::{self, Decider, TEST_DECIDER},
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    native::clef::{
        encode::{self, encode_tests::byte_tokenizer, ClefError, Tokenizer, E_BAD, E_CONTEXT, E_IMAGES, E_MODEL_REQUIRED, E_NEEDS_NATIVE, E_NOT_DECISION},
        types::{Encoded, Question, QuestionScores},
    },
    native::gguf::Value as GV,
    server::{router, AppState, Engines},
};

// ------------------------------------------------------------------ the request

fn parse(body: &str) -> Result<clef_api::SystemOneRequest, ClefError> {
    let v: Value = serde_json::from_str(body).expect("test JSON");
    clef_api::parse_request(body, &v)
}

const OK_BODY: &str = r#"{"model":"clef-flash","state":{"b":1,"a":"x"},"questions":{"zeta":{"type":"noul","instructions":"Is it so?"},"alpha":{"type":"choice","criteria":{"y":"why","n":"no"}}}}"#;

#[test]
fn a40_clefb_a_request_keeps_the_order_of_the_questions_and_writes_the_state_sorted() {
    let r = parse(OK_BODY).unwrap();
    assert_eq!(r.model, "clef-flash");
    assert_eq!(r.questions.iter().map(|q| q.id.as_str()).collect::<Vec<_>>(), ["zeta", "alpha"], "the client's order, not alphabetical");
    assert_eq!(r.state_text, r#"{"a":"x","b":1}"#);
    assert_eq!(r.keep_alive, None);
    // a text state is written as it is, a null state as `null`
    assert_eq!(parse(r#"{"model":"m","state":"just text","questions":{"q":{"type":"noul"}}}"#).unwrap().state_text, "just text");
    assert_eq!(parse(r#"{"model":"m","state":null,"questions":{"q":{"type":"noul"}}}"#).unwrap().state_text, "null");
    // keep_alive reaches the request; an empty list of images is nothing
    let r = parse(r#"{"model":" m ","state":"s","questions":{"q":{"type":"noul"}},"keep_alive":"5m","images":[]}"#).unwrap();
    assert_eq!((r.model.as_str(), r.keep_alive.is_some()), ("m", true));
}

#[test]
fn a40_clefb_what_is_not_implemented_or_not_understood_is_refused_naming_the_field() {
    let q = r#""questions":{"q":{"type":"noul"}}"#;
    let bad = |body: String, code: &str, word: &str| {
        let e = parse(&body).unwrap_err();
        assert_eq!(e.code, code, "{body}: {}", e.message);
        assert!(e.message.contains(word), "{body}: {}", e.message);
    };
    // text only: images and videos are refused, never dropped
    bad(format!(r#"{{"model":"m","state":"s",{q},"images":["AAAA"]}}"#), E_IMAGES, "images");
    bad(format!(r#"{{"model":"m","state":"s",{q},"videos":[[1]]}}"#), E_IMAGES, "videos");
    bad(format!(r#"{{"model":"m","state":"s",{q},"images":"AAAA"}}"#), E_BAD, "images");
    // a field the route does not know
    for field in ["temperature", "stream", "options", "format", "think"] {
        bad(format!(r#"{{"model":"m","state":"s",{q},"{field}":1}}"#), E_BAD, field);
    }
    bad(format!(r#"{{"state":"s",{q}}}"#), E_MODEL_REQUIRED, "model");
    bad(format!(r#"{{"model":"  ","state":"s",{q}}}"#), E_MODEL_REQUIRED, "model");
    bad(format!(r#"{{"model":3,"state":"s",{q}}}"#), E_BAD, "model");
    bad(format!(r#"{{"model":"m",{q}}}"#), E_BAD, "state");
    bad(r#"{"model":"m","state":"s"}"#.to_string(), E_BAD, "questions");
    bad(r#"{"model":"m","state":"s","questions":[]}"#.to_string(), E_BAD, "questions");
    bad(r#"{"model":"m","state":"s","questions":{}}"#.to_string(), E_BAD, "empty");
    bad(format!(r#"{{"model":"m","state":"s",{q},"keep_alive":"soon"}}"#), E_BAD, "keep_alive");
}

// ------------------------------------------------------------------ the route class

#[test]
fn a40_clefb_a_paired_device_of_the_network_does_not_reach_the_route() {
    assert_eq!(crate::lan::route_row("/v1/systemone"), Some(crate::lan::RouteClass::Manage), "the owner of this computer only");
}

// ------------------------------------------------------------------ the HTTP server

struct NoEngine;

#[async_trait]
impl Engine for NoEngine {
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
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

/// A server on a free port with an empty models folder; returns the port and the folder.
async fn rig() -> (u16, PathBuf) {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-clef-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(NoEngine);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths: paths.clone(),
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
    (port, paths.models)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).no_proxy().build().unwrap()
}

async fn post(port: u16, body: &str) -> (u16, Value) {
    let r = client().post(format!("http://127.0.0.1:{port}/v1/systemone")).header("Authorization", "Bearer testkey").header("Content-Type", "application/json").body(body.to_string()).send().await.expect("request");
    let status = r.status().as_u16();
    let text = r.text().await.expect("body");
    (status, serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text })))
}

fn err_code(v: &Value) -> String {
    v["error"]["code"].as_str().unwrap_or("").to_string()
}

fn err_msg(v: &Value) -> String {
    v["error"]["message"].as_str().unwrap_or("").to_string()
}

/// A GGUF with only metadata: enough for the route to read the architecture.
fn gguf_with(models: &Path, file: &str, meta: Vec<(&str, GV)>) {
    let meta: Vec<(String, GV)> = meta.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    crate::hfmodel::testkit_model::write_gguf_file(&models.join(file), &meta, &[]);
}

fn clef_meta() -> Vec<(&'static str, GV)> {
    vec![("general.architecture", GV::S("clef".into())), ("clef.ssm.state_size", GV::U(128)), ("clef.full_attention_interval", GV::U(4))]
}

#[tokio::test]
async fn a40_clefb_the_route_has_the_v1_guard() {
    let (port, _) = rig().await;
    let url = format!("http://127.0.0.1:{port}/v1/systemone");
    let r = client().post(&url).header("Content-Type", "application/json").body(OK_BODY).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401, "no key");
    let r = client().post(&url).header("Authorization", "Bearer wrong").header("Content-Type", "application/json").body(OK_BODY).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401, "a wrong key");
    let r = client().post(&url).header("Authorization", "Bearer testkey").header("Host", "evil.example:80").header("Content-Type", "application/json").body(OK_BODY).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401, "a foreign Host is refused even with the key (DNS rebinding)");
    // a GET is not the route
    let r = client().get(&url).header("Authorization", "Bearer testkey").send().await.unwrap();
    assert_eq!(r.status().as_u16(), 405);
}

#[tokio::test]
async fn a40_clefb_bad_bodies_are_a_400_with_a_stable_code_and_the_field_named() {
    let (port, _) = rig().await;
    for (body, code, word) in [
        ("not json", E_BAD, "JSON"),
        ("[1]", E_BAD, "object"),
        (r#"{"state":"s","questions":{"q":{"type":"noul"}}}"#, E_MODEL_REQUIRED, "model"),
        (r#"{"model":"m","state":"s","questions":{"q":{"type":"noul"}},"stream":true}"#, E_BAD, "stream"),
        (r#"{"model":"m","state":"s","questions":{"q":{"type":"noul"}},"images":["AAAA"]}"#, E_IMAGES, "images"),
        (r#"{"model":"m","state":"s","questions":{"q":{"type":"maybe"}}}"#, E_BAD, "noul, choice, or score"),
    ] {
        let (s, v) = post(port, body).await;
        assert_eq!(s, 400, "{body}: {v}");
        assert_eq!(err_code(&v), code, "{body}");
        assert!(err_msg(&v).contains(word), "{body}: {v}");
    }
}

#[tokio::test]
async fn a40_clefb_the_model_must_be_an_installed_decision_model_of_this_engine() {
    let (port, models) = rig().await;
    let body = |m: &str| format!(r#"{{"model":"{m}","state":"s","questions":{{"q":{{"type":"noul"}}}}}}"#);
    // not installed: the catalog id of a chat model, a file name, a name that is nothing
    let (s, v) = post(port, &body("qwen3-0.6b")).await;
    assert_eq!((s, err_code(&v).as_str()), (404, "model_not_installed"), "{v}");
    let (s, v) = post(port, &body("clef-flash.gguf")).await;
    assert_eq!((s, err_code(&v).as_str()), (404, "model_not_installed"), "{v}");
    let (s, v) = post(port, &body("no-such-model-anywhere")).await;
    assert_eq!((s, err_code(&v).as_str()), (404, "model_unknown"), "{v}");
    // a file that is not a GGUF is not installed either
    std::fs::write(models.join("fake.gguf"), b"not a gguf at all").unwrap();
    let (s, v) = post(port, &body("fake.gguf")).await;
    assert_eq!((s, err_code(&v).as_str()), (404, "model_not_installed"), "{v}");
    // a chat model: a 400 that says so (planted bug 12 takes any GGUF for a decision model)
    gguf_with(&models, "chat.gguf", vec![("general.architecture", GV::S("llama".into()))]);
    let (s, v) = post(port, &body("chat.gguf")).await;
    assert_eq!((s, err_code(&v).as_str()), (400, E_NOT_DECISION), "{v}");
    assert!(err_msg(&v).contains("llama"), "{v}");
    // a Clef file whose backbone the own engine does not run (Clef 2: no Qwen3.5 body): a 400 that says there is no other engine for it
    gguf_with(&models, "clef2.gguf", vec![("general.architecture", GV::S("clef".into()))]);
    let (s, v) = post(port, &body("clef2.gguf")).await;
    assert_eq!((s, err_code(&v).as_str()), (400, E_NEEDS_NATIVE), "{v}");
    assert!(err_msg(&v).contains("llama.cpp"), "{v}");
}

// ---- a fake decision model: the encoder is the real one, the head is a rule (the last option is the most likely)

struct Fake {
    tok: Tokenizer,
    n_ctx: usize,
    fail: bool,
    seen: Mutex<Option<Encoded>>,
    tokens: AtomicUsize,
}

impl Decider for Fake {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn encode(&self, state_text: &str, questions: &[Question]) -> Result<Encoded, ClefError> {
        let e = encode::encode_record(&self.tok, state_text, questions, encode::DEFAULT_MAX_LENGTH, None)?;
        self.tokens.store(e.ids.len(), Ordering::SeqCst);
        *self.seen.lock().unwrap() = Some(e.clone());
        Ok(e)
    }
    fn decide(&self, enc: &Encoded) -> Result<Vec<QuestionScores>, String> {
        if self.fail {
            return Err("the head broke".into());
        }
        // option i of k gets (i + 1) / (1 + 2 + ... + k)
        Ok(enc
            .questions
            .iter()
            .map(|q| {
                let k = q.option_spans.len();
                let total = (k * (k + 1) / 2) as f32;
                QuestionScores { id: q.id.clone(), kind: q.kind, option_ids: Vec::new(), probs: (0..k).map(|i| (i + 1) as f32 / total).collect() }
            })
            .collect())
    }
}

fn fake(n_ctx: usize, fail: bool) -> Arc<Fake> {
    Arc::new(Fake { tok: byte_tokenizer(), n_ctx, fail, seen: Mutex::new(None), tokens: AtomicUsize::new(0) })
}

/// The tests that put a fake model in the route take turns, and the route goes back to the real engine when they end.
static TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        *TEST_DECIDER.lock().unwrap() = None;
    }
}

#[tokio::test]
async fn a40_clefb_the_answers_follow_the_reference_shape_and_the_usage_counts_the_whole_prompt() {
    let _turn = TURN.lock().await;
    let _reset = Reset;
    let (port, models) = rig().await;
    gguf_with(&models, "clef-flash.gguf", clef_meta());
    let f = fake(100_000, false);
    *TEST_DECIDER.lock().unwrap() = Some(f.clone());
    let body = r#"{"model":"clef-flash.gguf","state":{"ticket":"printer on fire","n":3},"questions":{"zeta":{"type":"noul","instructions":"Is it urgent?"},"mid":{"type":"choice","instructions":"Which team?","criteria":{"z":"zeta team","a":"alpha team","m":"mid team"}},"how":{"type":"score","instructions":"How bad?","criteria":["fine","bad","terrible"]}}}"#;
    let (s, v) = post(port, body).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(v["model"], "clef-flash.gguf");
    // option i of k has the probability (i + 1) / (k (k + 1) / 2), in the order of the options of the prompt (a, m, z for the choice)
    assert_eq!(v["answers"]["zeta"], json!({ "type": "noul", "noul": 0.3333 }));
    assert_eq!(v["answers"]["mid"], json!({ "type": "choice", "choice": "z", "confidence": 0.5, "probabilities": { "a": 0.1667, "m": 0.3333, "z": 0.5 } }));
    assert_eq!(v["answers"]["how"], json!({ "type": "score", "score": 1.3333, "confidence": 0.5, "legend": { "0": "fine", "1": "bad", "2": "terrible" }, "probabilities": { "0": 0.1667, "1": 0.3333, "2": 0.5 } }));
    assert_eq!(v["answers"].as_object().unwrap().len(), 3);
    // usage: the tokens of the WHOLE prompt (frame, state and schema), no output tokens
    let n = f.tokens.load(Ordering::SeqCst);
    assert!(n > 200, "the prompt is the frame plus three questions: {n}");
    assert_eq!(v["usage"], json!({ "input_tokens": n, "output_tokens": 0 }));
    // what reached the head: the questions in the client's order and the state text between the frame and the schema
    let seen = f.seen.lock().unwrap().clone().unwrap();
    assert_eq!(seen.questions.iter().map(|q| q.id.as_str()).collect::<Vec<_>>(), ["zeta", "mid", "how"]);
    let text: String = seen.ids.iter().map(|&i| if i < 256 { i as u8 as char } else { '?' }).collect();
    assert!(text.contains(r#"STATE:\n{"n":3,"ticket":"printer on fire"}"#.replace("\\n", "\n").as_str()), "{text}");
}

#[tokio::test]
async fn a40_clefb_an_input_above_the_context_of_the_model_is_refused_with_the_numbers() {
    let _turn = TURN.lock().await;
    let _reset = Reset;
    let (port, models) = rig().await;
    gguf_with(&models, "clef-flash.gguf", clef_meta());
    *TEST_DECIDER.lock().unwrap() = Some(fake(120, false));
    let (s, v) = post(port, r#"{"model":"clef-flash.gguf","state":"s","questions":{"q":{"type":"noul"}}}"#).await;
    assert_eq!((s, err_code(&v).as_str()), (400, E_CONTEXT), "{v}");
    assert!(err_msg(&v).contains("120"), "{v}");
}

#[tokio::test]
async fn a40_clefb_a_failure_of_the_engine_is_a_502_not_a_400() {
    let _turn = TURN.lock().await;
    let _reset = Reset;
    let (port, models) = rig().await;
    gguf_with(&models, "clef-flash.gguf", clef_meta());
    *TEST_DECIDER.lock().unwrap() = Some(fake(100_000, true));
    let (s, v) = post(port, r#"{"model":"clef-flash.gguf","state":"s","questions":{"q":{"type":"noul"}}}"#).await;
    assert_eq!((s, err_code(&v).as_str()), (502, "engine_error"), "{v}");
    assert!(err_msg(&v).contains("the head broke"), "{v}");
}
