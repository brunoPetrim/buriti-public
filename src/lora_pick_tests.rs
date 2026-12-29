//! a70: which adapters a request gets. First the reading and the search, then every door over real HTTP with a fake engine that notes what it
//! was asked for: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` and the page's `/api/chat`. No model.
//! Planted: `BURITI_PLANT_A70_ADAPTERS=9` (an unknown name is ignored) and `10` (a path is a name).

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::LoraEntry,
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    native::model::lora_tests::Files,
    server::{router, AppState, Engines},
};

fn have() -> Vec<Installed> {
    let a = |id: &str, label: &str, names: &[&str], path: &str, scale: f32, on: bool| Installed { id: id.into(), label: label.into(), names: names.iter().map(|n| n.to_string()).collect(), path: path.into(), scale, on };
    vec![
        a("a-00000001", "law.gguf", &["law.gguf", "law"], "/m/law.gguf", 0.5, true),
        a("a-00000002", "Medical.gguf", &["Medical.gguf", "Medical"], "/m/Medical.gguf", 1.0, false),
        a("a-00000003", "law.gguf", &["law.gguf", "law"], "/other/law.gguf", 1.0, true),
        a("00112233445566ff", "My city", &["My city"], "/t/adapter.gguf", 1.0, false),
    ]
}

fn pick(body: Value) -> Result<Option<Vec<(String, f32)>>, String> {
    let Some(ask) = parse(&body)? else { return Ok(None) };
    Ok(Some(resolve(&ask, &have())?.into_iter().map(|p| (p.path.display().to_string(), p.scale)).collect()))
}

fn one(path: &str, scale: f32) -> Result<Option<Vec<(String, f32)>>, String> {
    Ok(Some(vec![(path.to_string(), scale)]))
}

fn code(r: Result<Option<Vec<(String, f32)>>, String>) -> String {
    let e = r.expect_err("accepted");
    crate::errcode::code_of(&e).unwrap_or(e)
}

#[test]
fn a_request_without_a_word_or_with_an_empty_list_keeps_the_settings() {
    for b in [json!({}), json!({ "lora": null, "adapter": null }), json!({ "lora": [] })] {
        assert_eq!(pick(b.clone()), Ok(None), "{b}");
    }
    for b in [json!({ "adapter": "none" }), json!({ "adapter": " None " }), json!({ "adapter": [] })] {
        assert_eq!(pick(b.clone()), Ok(Some(vec![])), "{b}");
    }
}

#[test]
fn an_adapter_is_found_by_number_id_file_name_and_given_name() {
    // the field of llama-server: a number of the list; the scale of the card when none is given
    assert_eq!(pick(json!({ "lora": [{ "id": 0 }] })), one("/m/law.gguf", 0.5));
    assert_eq!(pick(json!({ "lora": [{ "id": 0, "scale": 1.5 }] })), one("/m/law.gguf", 1.5));
    assert_eq!(pick(json!({ "lora": [{ "id": 2, "scale": 0 }] })), one("/other/law.gguf", 0.0));
    assert_eq!(pick(json!({ "lora": [{ "id": "a-00000003", "scale": 0.25 }] })), one("/other/law.gguf", 0.25));
    // by name
    for n in ["a-00000002", "Medical.gguf", "Medical", "medical", " MEDICAL.GGUF "] {
        assert_eq!(pick(json!({ "adapter": n })), one("/m/Medical.gguf", 1.0), "{n}");
    }
    assert_eq!(pick(json!({ "adapter": "my city" })), one("/t/adapter.gguf", 1.0));
    assert_eq!(pick(json!({ "adapter": ["Medical", "My city"] })), Ok(Some(vec![("/m/Medical.gguf".into(), 1.0), ("/t/adapter.gguf".into(), 1.0)])));
}

#[test]
fn an_adapter_that_is_not_there_is_an_error_and_never_silence() {
    for b in [json!({ "adapter": "gone" }), json!({ "adapter": ["Medical", "gone"] }), json!({ "lora": [{ "id": 4 }] }), json!({ "lora": [{ "id": "gone" }] })] {
        assert_eq!(code(pick(b.clone())), "err_adapter_unknown", "{b}");
    }
    assert_eq!(code(pick(json!({ "adapter": "law" }))), "err_adapter_twin", "two files with one name: never a guess");
    let e = pick(json!({ "adapter": "gone" })).unwrap_err();
    assert!(!e.contains("law") && !e.contains("/m/"), "the error must not tell what is installed: {e}");
}

#[test]
fn a_path_is_never_a_name() {
    // even the path of an installed one
    for p in ["/m/law.gguf", "../law.gguf", "C:\\m\\law.gguf", "\\\\host\\share\\x.gguf", "sub/law"] {
        for b in [json!({ "adapter": p }), json!({ "adapter": [p] }), json!({ "lora": [{ "id": p }] })] {
            let e = pick(b.clone()).expect_err("a path was accepted");
            assert!(e.contains("not by a path"), "{b}: {e}");
        }
    }
}

#[test]
fn what_makes_no_sense_is_refused() {
    let many: Vec<Value> = (0..lora::MAX_ADAPTERS + 1).map(|i| json!({ "id": i })).collect();
    for b in [
        json!({ "lora": [{ "id": 0 }], "adapter": "law" }),
        json!({ "lora": "law" }),
        json!({ "lora": [0] }),
        json!({ "lora": [{ "scale": 1.0 }] }),
        json!({ "lora": [{ "id": -1 }] }),
        json!({ "lora": [{ "id": 1.5 }] }),
        json!({ "lora": [{ "id": 0, "scale": -0.1 }] }),
        json!({ "lora": [{ "id": 0, "scale": 1000 }] }),
        json!({ "lora": [{ "id": 0, "scale": "1" }] }),
        json!({ "lora": [{ "id": 1 }, { "id": "Medical" }] }),
        json!({ "lora": many }),
        json!({ "adapter": 1 }),
        json!({ "adapter": [1] }),
        json!({ "adapter": "" }),
        json!({ "adapter": "a\nb" }),
        json!({ "adapter": "x".repeat(201) }),
    ] {
        assert!(pick(b.clone()).is_err(), "accepted: {b}");
    }
}

// ------------------------------------------------------------------ over HTTP

type Asked = Option<Vec<AdapterPick>>;

#[derive(Default)]
struct Fake {
    asked: Mutex<Vec<Asked>>,
}

fn answer(text: bool) -> ByteStream {
    let part = if text { json!({ "index": 0, "text": "hi", "finish_reason": "stop" }) } else { json!({ "index": 0, "delta": { "content": "hi" }, "finish_reason": "stop" }) };
    let c = json!({ "choices": [part], "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 } });
    let chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = vec![Ok(Bytes::from(format!("data: {c}\n\n"))), Ok(Bytes::from_static(b"data: [DONE]\n\n"))];
    Box::pin(stream::iter(chunks))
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
        self.asked.lock().unwrap().push(req.sampling.adapters);
        Ok(answer(false))
    }
    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        self.asked.lock().unwrap().push(req.sampling.adapters);
        Ok(answer(true))
    }
}

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    /// the folder of the files, removed at the end
    files: Files,
}

const TRAINED: &str = "00112233445566ff";

async fn rig() -> Rig {
    let files = Files::new("lora-pick");
    let dir = files.dir.clone();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    // an adapter that was trained here and is not in the card
    let trained = dir.join("adapters").join(TRAINED);
    std::fs::create_dir_all(&trained).unwrap();
    std::fs::write(trained.join("adapter.gguf"), b"x").unwrap();
    std::fs::write(trained.join("meta.json"), json!({ "name": "My city", "created": 1 }).to_string()).unwrap();
    let entry = |n: &str, scale: f32| LoraEntry { path: dir.join(n).display().to_string(), scale };
    std::fs::write(dir.join("base.gguf"), b"x").unwrap();
    let settings = Settings { engine_kind: "native".into(), processor: "cpu".into(), model_path: dir.join("base.gguf").display().to_string(), lora: vec![entry("law.gguf", 0.5), entry("medical.gguf", 0.0)], ..Settings::default() };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake::default());
    let engine: Arc<dyn Engine> = fake.clone();
    let st = Arc::new(AppState {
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
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, fake, files }
}

impl Rig {
    async fn call(&self, path: &str, body: Option<Value>) -> (u16, String) {
        let c = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).no_proxy().build().unwrap();
        let url = format!("http://127.0.0.1:{}{path}", self.port);
        let r = match body {
            Some(b) => c.post(url).json(&b),
            None => c.get(url),
        };
        let r = r.header("Authorization", "Bearer testkey").header("X-Buriti-Token", "t").send().await.expect("request");
        (r.status().as_u16(), r.text().await.unwrap())
    }
    /// What the engine was asked for since the last look.
    fn asked(&self) -> Vec<Option<Vec<(PathBuf, f32)>>> {
        std::mem::take(&mut *self.fake.asked.lock().unwrap()).into_iter().map(|a| a.map(|v| v.into_iter().map(|p| (p.path, p.scale)).collect())).collect()
    }
}

/// The doors, each with a small valid body.
fn doors() -> [(&'static str, Value); 5] {
    let msg = json!([{ "role": "user", "content": "hello" }]);
    [
        ("/v1/chat/completions", json!({ "model": "buriti", "messages": msg })),
        ("/v1/completions", json!({ "model": "buriti", "prompt": "hello" })),
        ("/v1/responses", json!({ "model": "buriti", "input": "hello" })),
        ("/v1/messages", json!({ "model": "buriti", "max_tokens": 8, "messages": msg })),
        ("/api/chat", json!({ "messages": msg })),
    ]
}

#[tokio::test]
async fn every_door_takes_the_adapters_of_the_request() {
    let r = rig().await;
    let law = r.files.path("law.gguf");
    let trained = r.files.path("adapters").join(TRAINED).join("adapter.gguf");
    for (door, body) in doors() {
        let with = |extra: Value| {
            let mut b = body.clone();
            for (k, v) in extra.as_object().unwrap() {
                b[k] = v.clone();
            }
            b
        };
        for (extra, want) in [
            (json!({}), None),
            (json!({ "lora": [] }), None),
            (json!({ "adapter": "none" }), Some(vec![])),
            (json!({ "adapter": "law" }), Some(vec![(law.clone(), 0.5)])),
            (json!({ "lora": [{ "id": 0, "scale": 2.0 }] }), Some(vec![(law.clone(), 2.0)])),
            (json!({ "adapter": "My city" }), Some(vec![(trained.clone(), 1.0)])),
            (json!({ "adapter": TRAINED }), Some(vec![(trained.clone(), 1.0)])),
        ] {
            let (st, text) = r.call(door, Some(with(extra.clone()))).await;
            assert_eq!(st, 200, "{door} {extra}: {text}");
            assert_eq!(r.asked(), vec![want], "{door} {extra}");
        }
        for extra in [json!({ "adapter": "gone" }), json!({ "adapter": law.display().to_string() }), json!({ "lora": [{ "id": 9 }] })] {
            let (st, text) = r.call(door, Some(with(extra.clone()))).await;
            assert_eq!(st, 400, "{door} {extra}: {text}");
            assert!(r.asked().is_empty(), "{door} {extra}: the engine answered all the same");
        }
    }
}

#[tokio::test]
async fn the_lists_give_names_and_never_paths() {
    let r = rig().await;
    let folder = r.files.dir.file_name().unwrap().to_string_lossy().into_owned();
    let (st, text) = r.call("/v1/models", None).await;
    assert_eq!(st, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    let list = v["data"].as_array().unwrap().iter().find_map(|m| m["buriti_adapters"].as_array()).unwrap_or_else(|| panic!("no adapters in {text}")).clone();
    let short: Vec<(&str, f64, bool)> = list.iter().map(|a| (a["name"].as_str().unwrap(), a["scale"].as_f64().unwrap(), a["default"].as_bool().unwrap())).collect();
    assert_eq!(short, [("law.gguf", 0.5, true), ("medical.gguf", 1.0, false), ("My city", 1.0, false)]);
    assert_eq!(list[2]["id"], json!(TRAINED));
    assert!(!json!(list).to_string().contains(&folder), "a path in the list: {text}");
    // each id can be sent back
    for a in &list {
        let (st, t) = r.call("/v1/completions", Some(json!({ "model": "buriti", "prompt": "hello", "adapter": a["id"] }))).await;
        assert_eq!(st, 200, "{t}");
    }
    // the page: the same, plus whether it fits the model (there is none here)
    let (st, text) = r.call("/api/lora/choices", None).await;
    assert_eq!(st, 200, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["adapters"].as_array().unwrap().len(), 3);
    assert!(v["adapters"].as_array().unwrap().iter().all(|a| a["fits"] == json!(false)) && !text.contains(&folder), "{text}");
}
