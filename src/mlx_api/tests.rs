//! The MLX routes: the catalog shape (with and without the gate), the gated download, `remove` on every platform and a whole
//! install -> list -> remove cycle against a local mock server (nothing goes to the internet).

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use axum::{extract::Path as AxPath, response::IntoResponse, routing::get, Router};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;

use super::*;
use crate::{
    catalog_mlx::MlxFile,
    config::{Paths, Settings},
    download::Downloads,
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    errcode,
    hfmodel::gate::testenv::{Switch, ENV},
    history::HistoryStore,
    server::{router, Engines},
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
    models: PathBuf,
    state: Arc<AppState>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn rig() -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-mlxapi-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Fake);
    let dl = Downloads::new();
    dl.set_hf_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { processor: "cpu".into(), ..Default::default() }),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: dl,
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, models: dir.join("models"), dir, state }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

impl Rig {
    async fn post(&self, path: &str, body: &Value) -> (u16, String) {
        let r = client().post(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", "t").json(body).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn get(&self, path: &str) -> Value {
        let r = client().get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", "t").send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        serde_json::from_str(&r.text().await.unwrap()).unwrap()
    }
}

fn code(body: &str) -> Option<String> {
    errcode::code_of(body)
}

#[tokio::test]
async fn the_catalog_route_has_the_documented_shape_on_every_platform() {
    let g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let r = rig().await;
    for (sw, supported) in [(None, cfg!(target_os = "macos")), (Some("1"), true)] {
        let _s = Switch::set(sw);
        let v = r.get("/mlx/catalog").await;
        assert_eq!(v["supported"], json!(supported));
        assert_eq!(v["reason_code"], if supported { Value::Null } else { json!("err_mlx_platform") });
        let entries = v["entries"].as_array().unwrap();
        assert_eq!(entries.len(), catalog_mlx::MLX_CATALOG.len());
        for e in entries {
            for k in ["id", "name", "family", "arch", "params_b", "bits", "group", "size", "license", "license_url", "ctx", "files", "installed", "installing", "fit", "note_key"] {
                assert!(e.get(k).is_some(), "missing {k}");
            }
            assert_eq!((e["installed"].clone(), e["installing"].clone()), (json!(false), json!(false)));
            assert!(e["fit"].is_object(), "fit: {}", e["fit"]);
            assert!(e["size"].as_u64().unwrap() > 0);
        }
    }
    drop(g);
}

#[tokio::test]
async fn download_is_refused_without_the_gate_and_unknown_ids_are_404() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let r = rig().await;
    if !cfg!(target_os = "macos") {
        let _s = Switch::set(None);
        let (st, body) = r.post("/mlx/download", &json!({ "id": catalog_mlx::MLX_CATALOG[0].id })).await;
        assert_eq!((st, code(&body).as_deref()), (400, Some("err_mlx_platform")), "{body}");
        assert!(r.state.downloads.list().is_empty());
        assert!(!r.models.join("mlx").exists());
    }
    let _s = Switch::set(Some("1"));
    let (st, body) = r.post("/mlx/download", &json!({ "id": "nope" })).await;
    assert_eq!(st, 404, "{body}");
    let (st, _) = r.post("/mlx/download", &json!({ "id": "../x" })).await;
    assert_eq!(st, 404);
    assert!(r.state.downloads.list().is_empty());
}

#[tokio::test]
async fn remove_works_without_the_gate_and_refuses_bad_ids() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    let dir = r.models.join("mlx").join("some-model");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    std::fs::create_dir_all(r.models.join("mlx").join("some-model.partdir")).unwrap();
    let (st, body) = r.post("/mlx/remove", &json!({ "id": "some-model" })).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap(), json!({ "removed": true }));
    assert!(!dir.exists() && !r.models.join("mlx").join("some-model.partdir").exists());
    let (_, body) = r.post("/mlx/remove", &json!({ "id": "some-model" })).await;
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap(), json!({ "removed": false }));
    // other folders are never touched by a bad id
    std::fs::create_dir_all(r.models.join("keep")).unwrap();
    std::fs::write(r.models.join("keep").join("x"), "1").unwrap();
    for id in ["", ".", "..", "../keep", "..\\keep", "a/b", "mlx/a", "x.partdir"] {
        let (st, body) = r.post("/mlx/remove", &json!({ "id": id })).await;
        assert_eq!((st, code(&body).as_deref()), (400, Some("err_dl_plan")), "{id:?}: {body}");
    }
    assert!(r.models.join("keep").join("x").is_file());
}

#[test]
fn specs_follow_the_catalog_and_the_test_base() {
    let e = &catalog_mlx::MLX_CATALOG[0];
    let real = specs_of(e, None);
    assert_eq!(real.len(), e.files.len());
    assert!(real.iter().all(|s| s.url.starts_with("https://huggingface.co/") && s.url.contains("/resolve/")));
    let fake = specs_of(e, Some("http://127.0.0.1:9999/"));
    for (a, b) in real.iter().zip(&fake) {
        assert_eq!(b.url, a.url.replacen("https://huggingface.co", "http://127.0.0.1:9999", 1));
        assert_eq!((&a.name, a.size, &a.sha256), (&b.name, b.size, &b.sha256));
    }
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

#[tokio::test]
async fn an_install_is_listed_and_removed() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    // a tiny "model" served by a mock that mimics the Hugging Face paths (`/<repo>/resolve/<rev>/<file>`)
    let data: HashMap<String, Vec<u8>> = [("config.json", b"{\"a\":1}".to_vec()), ("model.safetensors", vec![7u8; 4096]), ("tokenizer.json", b"{}".to_vec()), ("tokenizer_config.json", b"{}".to_vec())]
        .into_iter()
        .map(|(n, d)| (n.to_string(), d))
        .collect();
    let served = Arc::new(data.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = Router::new().route(
        "/{user}/{repo}/resolve/{rev}/{name}",
        get(move |AxPath((_u, _r, _rev, name)): AxPath<(String, String, String, String)>| {
            let served = served.clone();
            async move {
                match served.get(&name) {
                    Some(d) => d.clone().into_response(),
                    None => axum::http::StatusCode::NOT_FOUND.into_response(),
                }
            }
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let files: Vec<MlxFile> = data
        .iter()
        .map(|(n, d)| MlxFile { name: leak(n.clone()), url: leak(format!("https://huggingface.co/u/r/resolve/{rev}/{n}")), size: d.len() as u64, sha256: leak(format!("{:x}", Sha256::digest(d))) })
        .collect();
    let entry: &'static MlxEntry = Box::leak(Box::new(MlxEntry {
        id: "tiny-test",
        name: "Tiny",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 0.1,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://example.org/l",
        source_repo: "u/r",
        ctx: 2048,
        files: Box::leak(files.into_boxed_slice()),
        note_key: "",
    }));
    let r = rig().await;
    assert!(!is_installed(&r.models, entry));
    let specs = specs_of(entry, Some(&format!("http://127.0.0.1:{port}")));
    r.state.downloads.start_folder(r.state.paths.clone(), job_id(entry.id), entry.id.to_string(), specs).unwrap();
    let mut done = None;
    for _ in 0..300 {
        if let Some(p) = r.state.downloads.list().into_iter().find(|p| p.id == "mlx:tiny-test" && p.state != "running") {
            done = Some(p);
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let p = done.expect("finished");
    assert_eq!(p.state, "done", "{:?}", p.message);
    assert!(is_installed(&r.models, entry));
    assert_eq!(std::fs::read(r.models.join("mlx/tiny-test/model.safetensors")).unwrap(), vec![7u8; 4096]);
    // the remove route deletes it (the id is not in the catalog on purpose: any plain id works)
    let (st, body) = r.post("/mlx/remove", &json!({ "id": "tiny-test" })).await;
    assert_eq!((st, body.as_str()), (200, "{\"removed\":true}"));
    assert!(!is_installed(&r.models, entry));
}

#[tokio::test]
async fn an_installed_catalog_model_is_reported_installed() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    let r = rig().await;
    let e = &catalog_mlx::MLX_CATALOG[0];
    let dir = r.models.join("mlx").join(e.id);
    std::fs::create_dir_all(&dir).unwrap();
    for f in e.files.iter().skip(1) {
        std::fs::write(dir.join(f.name), "x").unwrap();
    }
    let v = r.get("/mlx/catalog").await;
    assert_eq!(v["entries"][0]["installed"], json!(false), "a folder with a missing file is not installed");
    std::fs::write(dir.join(e.files[0].name), "x").unwrap();
    let v = r.get("/mlx/catalog").await;
    assert_eq!(v["entries"][0]["installed"], json!(true));
    assert_eq!(v["entries"][1]["installed"], json!(false));
}
