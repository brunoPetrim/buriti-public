//! The Safetensors routes: catalog shape, download (also against a wrong hash), import of a local folder, quantized folders refused.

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
    catalog_st::StFile,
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
    let dir = std::env::temp_dir().join(format!("buriti-stapi-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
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

use crate::hfmodel::{
    testkit::{tmp_dir, write_text, TmpDir},
    testkit_model::{float_dir, mlx_dir_with, spec_qwen3, Extra, TinySpec},
    testkit_tok::toy_tokenizer_json,
};

fn tok() -> String {
    toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)])
}

fn float_folder() -> TmpDir {
    let d = float_dir(&TinySpec { vocab: 320, ..spec_qwen3() }, 3, &Extra::default());
    write_text(&d.path, "tokenizer.json", &tok());
    d
}

fn mlx_folder(bits: u32) -> TmpDir {
    let d = mlx_dir_with(&TinySpec { vocab: 320, ..spec_qwen3() }, 3, 32, &Extra { bits, ..Default::default() }, &|_| {}, &|_| {}).unwrap();
    write_text(&d.path, "tokenizer.json", &tok());
    d
}

fn p(d: &TmpDir) -> String {
    d.path.display().to_string()
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

#[tokio::test]
async fn the_catalog_route_has_the_documented_shape_on_every_platform() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let r = rig().await;
    for sw in [None, Some("1")] {
        let _s = Switch::set(sw);
        let v = r.get("/st/catalog").await;
        let entries = v["entries"].as_array().unwrap();
        assert_eq!(entries.len(), catalog_st::ST_CATALOG.len());
        for e in entries {
            for k in ["id", "name", "family", "arch", "params_b", "dtype", "size", "weights", "ram", "license", "license_url", "ctx", "langs", "uses", "evidence", "files", "installed", "installing", "fit", "note_key"] {
                assert!(e.get(k).is_some(), "missing {k}");
            }
            assert_eq!((e["installed"].clone(), e["installing"].clone()), (json!(false), json!(false)));
            assert!(e["fit"].is_object() && e["size"].as_u64().unwrap() >= e["weights"].as_u64().unwrap());
            assert_eq!(e["ram"], e["weights"], "bf16 and f16 are held as stored");
            assert!(matches!(e["evidence"].as_str(), Some("validated" | "tested")));
        }
        assert!(v["added"].as_array().unwrap().is_empty());
    }
}

#[tokio::test]
async fn downloads_of_unknown_ids_are_404_and_start_nothing() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    for id in ["nope", "../x", "mlx/qwen3-0.6b-bf16", "qwen3-0.6b-4bit"] {
        let (st, body) = r.post("/st/download", &json!({ "id": id })).await;
        assert_eq!((st, code(&body).as_deref()), (404, Some("err_dl_plan")), "{id}: {body}");
    }
    assert!(r.state.downloads.list().is_empty() && !r.models.join("mlx").exists());
}

/// A catalog entry that points at a mock of the Hugging Face paths (`/<user>/<repo>/resolve/<rev>/<file>`); `bad` is a file whose
/// served bytes differ from the SHA-256 in the entry.
async fn mock_entry(id: &'static str, bad: Option<&str>) -> (&'static StEntry, u16) {
    let data: HashMap<String, Vec<u8>> = [("config.json", b"{\"a\":1}".to_vec()), ("model.safetensors", vec![7u8; 4096]), ("tokenizer.json", b"{}".to_vec()), ("tokenizer_config.json", b"{}".to_vec())]
        .into_iter()
        .map(|(n, d)| (n.to_string(), d))
        .collect();
    let mut served = data.clone();
    if let Some(b) = bad {
        served.get_mut(b).unwrap()[0] ^= 1; // same size, one bit different
    }
    let served = Arc::new(served);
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
    let files: Vec<StFile> = data
        .iter()
        .map(|(n, d)| StFile { name: leak(n.clone()), url: leak(format!("https://huggingface.co/u/r/resolve/{rev}/{n}")), size: d.len() as u64, sha256: leak(format!("{:x}", Sha256::digest(d))) })
        .collect();
    let e: &'static StEntry = Box::leak(Box::new(StEntry {
        id,
        name: "Tiny",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 0.1,
        dtype: "bf16",
        license: "Apache-2.0",
        license_url: "https://example.org/l",
        source_repo: "u/r",
        ctx: 2048,
        released: "2025-01",
        langs: "",
        uses: &["chat"],
        evidence: "tested",
        files: Box::leak(files.into_boxed_slice()),
        note_key: "",
    }));
    (e, port)
}

async fn wait_job(r: &Rig, id: &str) -> crate::download::Progress {
    for _ in 0..500 {
        if let Some(p) = r.state.downloads.list().into_iter().find(|p| p.id == id && p.state != "running") {
            return p;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("job {id} did not finish");
}

#[tokio::test]
async fn an_install_has_kind_st_is_verified_and_removed() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let (entry, port) = mock_entry("tiny-st", None).await;
    let r = rig().await;
    assert!(!is_installed(&r.models, entry));
    let specs = specs_of(entry, Some(&format!("http://127.0.0.1:{port}")));
    r.state.downloads.start_folder_kind("st", r.state.paths.clone(), job_id(entry.id), entry.id.to_string(), specs, None).unwrap();
    let p = wait_job(&r, "st:tiny-st").await;
    assert_eq!((p.state, p.kind), ("done", "st"), "{:?}", p.message);
    assert!(is_installed(&r.models, entry));
    assert_eq!(std::fs::read(r.models.join("mlx/tiny-st/model.safetensors")).unwrap(), vec![7u8; 4096]);
    // the MLX tab never sees a job of this tab: its jobs have kind "mlx"
    assert!(r.state.downloads.list().iter().all(|p| p.kind != "mlx"));
    let (st, body) = r.post("/st/remove", &json!({ "id": "tiny-st" })).await;
    assert_eq!((st, body.as_str()), (200, "{\"removed\":true}"));
    assert!(!is_installed(&r.models, entry));
}

#[tokio::test]
async fn a_file_with_the_wrong_sha256_is_refused_and_nothing_is_installed() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    for bad in ["model.safetensors", "config.json", "tokenizer.json"] {
        let (entry, port) = mock_entry(leak(format!("bad-{}", bad.replace('.', "-"))), Some(bad)).await;
        let r = rig().await;
        let specs = specs_of(entry, Some(&format!("http://127.0.0.1:{port}")));
        r.state.downloads.start_folder_kind("st", r.state.paths.clone(), job_id(entry.id), entry.id.to_string(), specs, None).unwrap();
        let p = wait_job(&r, &job_id(entry.id)).await;
        assert_eq!(p.state, "error", "{bad}");
        assert_eq!(code(p.message.as_deref().unwrap_or("")).as_deref(), Some("err_sha"), "{bad}: {:?}", p.message);
        assert!(!is_installed(&r.models, entry), "{bad}");
        assert!(!r.models.join("mlx").join(entry.id).exists(), "no folder appears: {bad}");
    }
}

#[tokio::test]
async fn a_local_float_folder_is_inspected_and_imported_on_every_platform() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    r.state.settings.write().await.engine_kind = "llama".into();
    let d = float_folder();
    let (st, body) = r.post("/st/inspect", &json!({ "path": p(&d) })).await;
    assert_eq!(st, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((v["arch"].clone(), v["quant"].clone()), (json!("qwen3"), json!("float")));
    assert!(r.state.settings.read().await.model_path.is_empty(), "inspecting selects nothing");
    let (st, body) = r.post("/st/import", &json!({ "path": format!(" \"{}\" ", p(&d)) })).await;
    assert_eq!(st, 200, "{body}");
    let s = r.state.settings.read().await.clone();
    assert_eq!((s.model_path.as_str(), s.model.as_str(), s.engine_kind.as_str()), (p(&d).as_str(), "", "native"), "pointed at, not copied; the own engine");
    assert_eq!(std::fs::read_dir(&r.models).unwrap().count(), 0);
}

#[tokio::test]
async fn a_quantized_folder_is_refused_in_this_tab_with_the_reason_of_the_platform() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let r = rig().await;
    let q = mlx_folder(4);
    for (sw, want) in [(None, if cfg!(target_os = "macos") { "err_st_not_float" } else { "err_mlx_platform" }), (Some("1"), "err_st_not_float")] {
        let _s = Switch::set(sw);
        for route in ["/st/inspect", "/st/import"] {
            let (st, body) = r.post(route, &json!({ "path": p(&q) })).await;
            assert_eq!((st, code(&body).as_deref()), (400, Some(want)), "{route} {sw:?}: {body}");
        }
    }
    assert!(r.state.settings.read().await.model_path.is_empty());
    assert!(!r.dir.join("settings.json").exists(), "a refused import saves nothing");
    // not a folder at all, a GGUF-looking file, an empty folder: coded, settings untouched
    let _s = Switch::set(None);
    let none = tmp_dir("st-none");
    let file = none.path.join("model.gguf");
    std::fs::write(&file, b"GGUF").unwrap();
    for path in [file.display().to_string(), none.path.display().to_string(), "relative/path".to_string(), String::new()] {
        for route in ["/st/inspect", "/st/import"] {
            let (st, body) = r.post(route, &json!({ "path": path })).await;
            assert_eq!(st, 400, "{route} {path:?}: {body}");
            assert!(code(&body).is_some(), "{route} {path:?}: {body}");
        }
    }
    assert!(!r.dir.join("settings.json").exists());
}

#[tokio::test]
async fn a_float_folder_in_the_models_folder_is_listed_here_and_a_quantized_one_is_not() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    let (f, q) = (float_folder(), mlx_folder(4));
    for (src, id) in [(&f, "someone--float-model"), (&q, "someone--quant-model")] {
        let dst = r.models.join("mlx").join(id);
        std::fs::create_dir_all(&dst).unwrap();
        for e in std::fs::read_dir(&src.path).unwrap().flatten() {
            std::fs::copy(e.path(), dst.join(e.file_name())).unwrap();
        }
    }
    let v = r.get("/st/catalog").await;
    let ids: Vec<&str> = v["added"].as_array().unwrap().iter().map(|a| a["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["someone--float-model"]);
    // the MLX tab still lists both (it is unchanged), the catalog ids of this tab are not in its list
    let m = r.get("/mlx/catalog").await;
    assert_eq!(m["added"].as_array().unwrap().len(), 2);
    // removing goes through this tab's route too
    let (st, _) = r.post("/st/remove", &json!({ "id": "someone--float-model" })).await;
    assert_eq!(st, 200);
    assert!(r.get("/st/catalog").await["added"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn no_id_of_this_catalog_shows_up_in_the_mlx_tab_as_an_added_folder() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    let e = &catalog_st::ST_CATALOG[0];
    let dst = r.models.join("mlx").join(e.id);
    std::fs::create_dir_all(&dst).unwrap();
    let f = float_folder();
    for en in std::fs::read_dir(&f.path).unwrap().flatten() {
        std::fs::copy(en.path(), dst.join(en.file_name())).unwrap();
    }
    assert!(r.get("/mlx/catalog").await["added"].as_array().unwrap().is_empty());
    assert!(r.get("/st/catalog").await["added"].as_array().unwrap().is_empty(), "a catalog id is listed as the catalog entry, not as an added folder");
}

/// m25 (ROADMAP item 13): a catalog model that is not downloaded had no attention layout, so its `fit` verdict was always `unknown`
/// (seen as "unknown in the first call", before anything was installed). Fails without `fit_data::row_for_st`.
#[tokio::test]
async fn a_catalog_model_that_is_not_downloaded_has_a_verdict_not_unknown() {
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    let v = r.get("/st/catalog").await;
    for e in v["entries"].as_array().unwrap() {
        assert_eq!(e["installed"], json!(false));
        let reason = e["fit"]["reason"].to_string();
        // the verdict depends on the machine (fits, tight or no_fit) but a layout is always known; RAM that cannot be read is the
        // only other way to get `unknown`
        if !reason.contains("err_fit_unknown_ram") {
            assert_ne!(e["fit"]["verdict"], json!("unknown"), "{}: {}", e["id"], e["fit"]);
            assert!(e["fit"]["kv_mb"].as_u64().unwrap() > 0, "{}: the KV cache comes from the table: {}", e["id"], e["fit"]);
        }
    }
    // every catalog entry has a row of the same architecture and trained context as the card says
    for e in catalog_st::ST_CATALOG {
        let a = crate::fit_data::row_for_st(e.id).unwrap_or_else(|| panic!("{} has no layout row", e.id));
        assert_eq!((a.name.as_str(), a.ctx_train), (e.arch, e.ctx), "{}", e.id);
    }
    assert!(crate::fit_data::row_for_st("not-in-the-catalog").is_none());
}
