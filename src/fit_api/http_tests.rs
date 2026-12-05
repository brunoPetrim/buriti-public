//! D132: `GET /api/fit` and the `fit` field of the catalog and installed lists, over real HTTP with a fake engine and a tiny synthetic
//! GGUF (the file of the LoRA tests). The machine is the real one: the tests assert what must hold on any machine.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    native::model::lora_tests::*,
    server::{router, AppState, Engines, Shared},
};

struct Fake;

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
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    _st: Shared,
    files: Files,
    base: std::path::PathBuf,
}

async fn rig() -> Rig {
    let files = Files::new("fit-http");
    let dir = files.dir.clone();
    let base = files.path("base.gguf");
    write_base(&base_weights("llama", 7), F32, "llama", &base);
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    // an installed copy in the models folder, so that the installed list has an entry
    std::fs::copy(&base, paths.models.join("tiny.gguf")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Fake);
    let settings = Settings { engine_kind: "native".into(), model_path: base.display().to_string(), processor: "cpu".into(), ..Settings::default() };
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
    let app = router(st.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Rig { port, _st: st, files, base }
}

impl Rig {
    async fn get(&self, path_and_query: &str, token: Option<&str>) -> (u16, Value, String) {
        let c = reqwest::Client::builder().timeout(Duration::from_secs(60)).no_proxy().build().unwrap();
        let mut r = c.get(format!("http://127.0.0.1:{}/api{path_and_query}", self.port));
        if let Some(t) = token {
            r = r.header("X-Buriti-Token", t);
        }
        let resp = r.send().await.expect("request");
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap();
        (code, serde_json::from_str(&text).unwrap_or(Value::Null), text)
    }
}

fn enc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn code(text: &str) -> String {
    crate::errcode::code_of(text).unwrap_or_else(|| format!("(not coded) {text}"))
}

fn hint_codes(v: &Value) -> Vec<String> {
    v["hints"].as_array().unwrap().iter().map(|h| code(h.as_str().unwrap())).collect()
}

#[tokio::test]
async fn the_fit_route_needs_the_token() {
    let r = rig().await;
    let (c, _, _) = r.get("/fit?model=qwen3-4b", None).await;
    assert!(c == 401 || c == 403, "{c}");
    let (c, _, _) = r.get("/fit?model=qwen3-4b", Some("wrong")).await;
    assert!(c == 401 || c == 403, "{c}");
}

#[tokio::test]
async fn an_installed_file_is_read_from_its_header() {
    let r = rig().await;
    let q = format!("/fit?model={}&ctx=2048", enc(&r.base.display().to_string()));
    let (c, v, text) = r.get(&q, Some("t")).await;
    assert_eq!(c, 200, "{text}");
    assert_ne!(v["verdict"], "unknown", "{text}");
    assert_eq!(v["ctx"], 2048);
    assert_eq!(v["engine"], "native");
    assert!(code(v["reason"].as_str().unwrap()).starts_with("err_fit_"), "{text}");
    // read from the file, not from the table: no "estimated" hint
    assert!(!hint_codes(&v).contains(&"err_fit_hint_table".to_string()), "{text}");
    // the same model by its name in the models folder
    let (c, v2, text) = r.get("/fit?model=tiny.gguf&ctx=2048", Some("t")).await;
    assert_eq!(c, 200, "{text}");
    assert_eq!(v2["needed_mb"], v["needed_mb"]);
}

#[tokio::test]
async fn the_context_and_the_engine_change_the_numbers() {
    let r = rig().await;
    let m = enc(&r.base.display().to_string());
    let (_, small, _) = r.get(&format!("/fit?model={m}&ctx=1024"), Some("t")).await;
    let (_, big, _) = r.get(&format!("/fit?model={m}&ctx=65536"), Some("t")).await;
    assert!(big["kv_mb"].as_u64() >= small["kv_mb"].as_u64(), "{small} {big}");
    let (_, llama, _) = r.get(&format!("/fit?model={m}&ctx=1024&engine=llama"), Some("t")).await;
    assert_eq!(llama["engine"], "llama");
    assert_eq!(llama["overhead_mb"], crate::fit::LLAMA_BASE_MB as u64, "{llama}");
    assert_eq!(small["overhead_mb"], crate::fit::OWN_BASE_MB as u64, "{small}");
}

#[tokio::test]
async fn a_catalog_entry_that_is_not_downloaded_uses_the_table() {
    let r = rig().await;
    let (c, v, text) = r.get("/fit?model=qwen3-4b&ctx=4096", Some("t")).await;
    assert_eq!(c, 200, "{text}");
    assert_ne!(v["verdict"], "unknown");
    assert!(hint_codes(&v).contains(&"err_fit_hint_table".to_string()), "{text}");
    // Qwen3-4B: 36 layers x 8 heads x 128 x (K and V) x 2 bytes x 4096 tokens = 576 MiB of KV
    assert_eq!(v["kv_mb"], 576, "{text}");
}

#[tokio::test]
async fn bad_requests_get_coded_errors() {
    let r = rig().await;
    let (c, _, text) = r.get("/fit", Some("t")).await;
    assert_eq!((c, code(&text).as_str()), (400, "err_fit_no_model"));
    let (c, _, text) = r.get("/fit?model=no-such-model", Some("t")).await;
    assert_eq!((c, code(&text).as_str()), (404, "err_fit_unknown_model"));
    // a relative path is not a way to read files
    let (c, _, text) = r.get("/fit?model=..%5C..%5Csecret.gguf", Some("t")).await;
    assert_eq!((c, code(&text).as_str()), (404, "err_fit_unknown_model"));
    // an absolute path that is not a GGUF is refused too
    let txt = r.files.path("notes.txt");
    std::fs::write(&txt, "hello").unwrap();
    let (c, _, _) = r.get(&format!("/fit?model={}", enc(&txt.display().to_string())), Some("t")).await;
    assert_eq!(c, 404);
}

#[tokio::test]
async fn the_lists_carry_the_verdict_for_the_current_settings() {
    let r = rig().await;
    let (c, v, text) = r.get("/catalog", Some("t")).await;
    assert_eq!(c, 200, "{text}");
    let entries = v["entries"].as_array().unwrap();
    assert!(entries.len() >= 30);
    for e in entries {
        let f = &e["fit"];
        assert!(["fits", "tight", "no_fit", "unknown"].contains(&f["verdict"].as_str().unwrap_or("")), "{}: {f}", e["id"]);
        assert!(!f["reason"].as_str().unwrap_or("").is_empty(), "{}", e["id"]);
    }
    let (c, m, text) = r.get("/models", Some("t")).await;
    assert_eq!(c, 200, "{text}");
    let tiny = m["models"].as_array().unwrap().iter().find(|m| m["name"] == "tiny.gguf").expect("installed model listed");
    assert_ne!(tiny["fit"]["verdict"], "unknown", "{tiny}");
}
