//! "Make this model smaller" through the real HTTP server (D124): estimates, start and progress, cancel, refusals, free-space
//! check, token. A synthetic float GGUF written here; no model and no third-party program. Every wait has a deadline.

use std::{
    path::{Path as FsPath, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    errcode,
    history::HistoryStore,
    native::gguf::{Dtype, Gguf},
    quantize::{self, QType},
    server::{router, AppState, Engines},
};

use super::quantize_job;
use super::Downloads;

// ------------------------------------------------------------------------------------------------ a tiny GGUF writer

struct Lcg(u64);
impl Lcg {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    put_str(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_str(out, v);
}
fn kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    put_str(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

/// A llama-like float model: `layers` blocks, hidden `h`, ffn `f`. Rows are multiples of 256, so every format applies.
pub(crate) fn write_synthetic(path: &FsPath, layers: usize, h: u64, f: u64) {
    let mut tensors: Vec<(String, Vec<u64>)> = vec![("token_embd.weight".into(), vec![h, 32]), ("output_norm.weight".into(), vec![h]), ("output.weight".into(), vec![h, 32])];
    for l in 0..layers {
        for (n, d) in [("attn_q", [h, h]), ("attn_k", [h, h / 2]), ("attn_v", [h, h / 2]), ("attn_output", [h, h]), ("ffn_gate", [h, f]), ("ffn_up", [h, f]), ("ffn_down", [f, h])] {
            tensors.push((format!("blk.{l}.{n}.weight"), d.to_vec()));
        }
        tensors.push((format!("blk.{l}.attn_norm.weight"), vec![h]));
    }
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&5u64.to_le_bytes());
    kv_str(&mut head, "general.architecture", "llama");
    kv_u32(&mut head, "llama.block_count", layers as u32);
    kv_u32(&mut head, "llama.attention.head_count", 4);
    kv_u32(&mut head, "llama.attention.head_count_kv", 4);
    kv_u32(&mut head, "general.file_type", 0);
    let mut off = 0u64;
    for (name, dims) in &tensors {
        put_str(&mut head, name);
        head.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&0u32.to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
        off += (dims.iter().product::<u64>() * 4).div_ceil(32) * 32;
    }
    head.resize(head.len().div_ceil(32) * 32, 0);
    let mut w = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    std::io::Write::write_all(&mut w, &head).unwrap();
    let mut rng = Lcg(7);
    for (name, dims) in &tensors {
        let n = dims.iter().product::<u64>() as usize;
        let norm = name.ends_with("norm.weight");
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            bytes.extend_from_slice(&(if norm { 1.0 } else { rng.f() }).to_le_bytes());
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        std::io::Write::write_all(&mut w, &bytes).unwrap();
    }
}

// ------------------------------------------------------------------------------------------------ the server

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

pub(crate) struct Rig {
    pub(crate) port: u16,
    pub(crate) dir: PathBuf,
    pub(crate) models: PathBuf,
    pub(crate) downloads: Arc<Downloads>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.downloads.cancel_quantize();
        // give a running thread a moment to delete its partial file before the folder goes
        std::thread::sleep(Duration::from_millis(200));
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(crate) async fn rig(threads: u32) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-quantui-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Fake);
    let downloads = Downloads::new();
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { engine_kind: "native".into(), threads, ..Settings::default() }),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: downloads.clone(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, models: dir.join("models"), dir, downloads }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(60)).no_proxy().build().unwrap()
}

impl Rig {
    pub(crate) async fn get(&self, path: &str) -> (u16, String) {
        let r = client().get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", "t").send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    pub(crate) async fn post(&self, path: &str, body: &Value) -> (u16, String) {
        let r = client().post(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", "t").json(body).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    pub(crate) async fn json(&self, path: &str) -> Value {
        let (st, t) = self.get(path).await;
        assert_eq!(st, 200, "{path}: {t}");
        serde_json::from_str(&t).unwrap()
    }
    /// the progress entry of `id`
    async fn job(&self, id: &str) -> Option<Value> {
        self.json("/downloads").await.as_array().unwrap().iter().find(|p| p["id"] == id).cloned()
    }
    /// waits (deadline 120 s) until the job is no longer running; returns its last entry
    pub(crate) async fn finished(&self, id: &str) -> Value {
        let t0 = Instant::now();
        loop {
            if let Some(j) = self.job(id).await {
                if j["state"] != "running" {
                    return j;
                }
            }
            assert!(t0.elapsed() < Duration::from_secs(120), "the job did not finish: {:?}", self.job(id).await);
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    pub(crate) fn files(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.models).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        v.sort();
        v
    }
    pub(crate) fn small(&self, name: &str) -> PathBuf {
        let p = self.models.join(name);
        write_synthetic(&p, 2, 256, 512);
        p
    }
}

fn code(body: &str) -> String {
    errcode::code_of(body).unwrap_or_else(|| panic!("not a coded error: {body}"))
}

// ------------------------------------------------------------------------------------------------ tests

#[tokio::test]
async fn estimates_give_the_exact_size_of_every_type_and_the_free_space() {
    let rig = rig(0).await;
    let src = rig.small("tiny.gguf");
    rig.downloads.set_free_space_fn(Arc::new(|_| Some(10_000_000_000)));
    let v = rig.json("/quantize/estimates?model=tiny.gguf").await;
    assert_eq!(v["input_bytes"].as_u64(), Some(std::fs::metadata(&src).unwrap().len()));
    assert_eq!(v["free_bytes"].as_u64(), Some(10_000_000_000));
    assert_eq!((v["already_quantized"].as_bool(), v["can_convert"].as_bool()), (Some(false), Some(true)));
    let types = v["types"].as_array().unwrap();
    assert_eq!(types.len(), QType::ALL.len());
    let exact = quantize::estimates(&src).unwrap();
    for (t, e) in types.iter().zip(&exact) {
        assert_eq!(t["type"].as_str(), Some(e.qtype.name()));
        assert_eq!(t["output_bytes"].as_u64(), Some(e.output_bytes), "{t}");
        assert_eq!(t["needs_requantize"], false);
        assert_eq!(t["fits"], true);
        assert!(t["need_bytes"].as_u64().unwrap() >= e.output_bytes + (64 << 20));
    }
    // smaller formats have smaller files
    let size = |n: &str| types.iter().find(|t| t["type"] == n).unwrap()["output_bytes"].as_u64().unwrap();
    assert!(size("Q8_0") > size("Q5_K_M") && size("Q5_K_M") > size("Q4_K_M") && size("Q4_K_M") < size("Q8_0"));
    // nothing fits in 100 MB of free space; an unknown value does not block
    rig.downloads.set_free_space_fn(Arc::new(|_| Some(1_000_000)));
    let v = rig.json("/quantize/estimates?model=tiny.gguf").await;
    assert!(v["types"].as_array().unwrap().iter().all(|t| t["fits"] == false));
    rig.downloads.set_free_space_fn(Arc::new(|_| None));
    let v = rig.json("/quantize/estimates?model=tiny.gguf").await;
    assert!(v["free_bytes"].is_null() && v["types"].as_array().unwrap().iter().all(|t| t["fits"] == true));
    // a local file works the same
    let v = rig.json(&format!("/quantize/estimates?path={}", urlenc(&src.display().to_string()))).await;
    assert_eq!(v["types"].as_array().unwrap().len(), QType::ALL.len());
}

pub(crate) fn urlenc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

#[tokio::test]
async fn a_conversion_reports_progress_ends_and_the_new_model_is_listed_and_loads() {
    let rig = rig(0).await;
    let src = rig.small("tiny.gguf");
    let before = std::fs::read(&src).unwrap();
    let expect = quantize::plan(&src, QType::Q8_0).unwrap().output_bytes;
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "q8_0" })).await;
    assert_eq!(st, 200, "{body}");
    let r: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((r["id"].as_str(), r["output"].as_str()), (Some("quantize:tiny.gguf"), Some("tiny-Q8_0.gguf")));
    let seq = r["seq"].as_u64().unwrap();
    let j = rig.finished("quantize:tiny.gguf").await;
    assert_eq!(j["state"], "done", "{j}");
    assert_eq!(j["kind"], "quantize");
    assert_eq!(j["done"], j["total"], "{j}");
    assert!(j["total"].as_u64().unwrap() > 0);
    assert_eq!(j["detail"]["output"], "tiny-Q8_0.gguf");
    assert_eq!(j["detail"]["seq"].as_u64(), Some(seq), "the job number of the start answer is the one in the progress");
    assert_eq!(j["detail"]["output_bytes"].as_u64(), Some(expect), "the size announced is the size written");
    assert_eq!(rig.files(), vec!["tiny-Q8_0.gguf", "tiny.gguf"], "no .part left");
    assert_eq!(std::fs::metadata(rig.models.join("tiny-Q8_0.gguf")).unwrap().len(), expect);
    assert_eq!(std::fs::read(&src).unwrap(), before, "the source is untouched");
    // listed by the models route, and the file loads with the new format
    let models = rig.json("/models").await;
    let names: Vec<&str> = models["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["tiny-Q8_0.gguf", "tiny.gguf"]);
    let g = Gguf::open(&rig.models.join("tiny-Q8_0.gguf")).unwrap();
    assert!(Gguf::dtype_of(&g.tensors["blk.0.ffn_up.weight"]).unwrap() == Dtype::Q8_0);
    drop(g);
    // the source can be deleted at once (nothing keeps it open)
    std::fs::remove_file(&src).unwrap();
    std::fs::remove_file(rig.models.join("tiny-Q8_0.gguf")).unwrap();
    // a second conversion of the same model is a new job under the same id
    rig.small("tiny.gguf");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q4_K_M" })).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
    assert!(rig.files().contains(&"tiny-Q4_K_M.gguf".to_string()));
}

#[tokio::test]
async fn an_existing_output_is_never_overwritten() {
    let rig = rig(0).await;
    rig.small("tiny.gguf");
    std::fs::write(rig.models.join("tiny-Q8_0.gguf"), b"precious").unwrap();
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!(st, 200, "{body}");
    let r: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(r["output"], "tiny-Q8_0-2.gguf");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
    assert_eq!(std::fs::read(rig.models.join("tiny-Q8_0.gguf")).unwrap(), b"precious");
    assert!(rig.models.join("tiny-Q8_0-2.gguf").is_file());
    // the quantizer itself also refuses an existing output (second line of defence)
    let e = quantize::run(&rig.models.join("tiny.gguf"), &rig.models.join("tiny-Q8_0.gguf"), QType::Q8_0, &Default::default()).unwrap_err();
    assert_eq!(code(&e), "err_quant_output_exists");
}

#[tokio::test]
async fn a_source_that_is_already_quantized_needs_the_explicit_permission() {
    let rig = rig(0).await;
    let src = rig.small("f.gguf");
    quantize::run(&src, &rig.models.join("q8.gguf"), QType::Q8_0, &Default::default()).unwrap();
    let v = rig.json("/quantize/estimates?model=q8.gguf").await;
    assert_eq!(v["already_quantized"], true);
    let q4 = v["types"].as_array().unwrap().iter().find(|t| t["type"] == "Q4_0").unwrap().clone();
    assert_eq!(q4["needs_requantize"], true);
    assert!(q4["warnings"].as_array().unwrap().iter().any(|w| code(w.as_str().unwrap()) == "warn_quant_requantize"), "{q4}");
    // same format: nothing to do
    let q8 = v["types"].as_array().unwrap().iter().find(|t| t["type"] == "Q8_0").unwrap().clone();
    assert_eq!(q8["nothing_to_do"], true);
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "q8.gguf", "type": "Q4_0" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_quant_already_quantized"), "{body}");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "q8.gguf", "type": "Q4_0", "allow_requantize": false })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_quant_already_quantized"));
    assert!(rig.job("quantize:q8.gguf").await.is_none(), "nothing started");
    assert_eq!(rig.files(), vec!["f.gguf", "q8.gguf"]);
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "q8.gguf", "type": "Q8_0", "allow_requantize": true })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_quant_nothing_to_do"), "{body}");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "q8.gguf", "type": "Q4_0", "allow_requantize": true })).await;
    assert_eq!(st, 200, "{body}");
    let j = rig.finished("quantize:q8.gguf").await;
    assert_eq!(j["state"], "done", "{j}");
    let warns: Vec<String> = j["detail"]["warnings"].as_array().unwrap().iter().map(|w| code(w.as_str().unwrap())).collect();
    assert!(warns.contains(&"warn_quant_requantize".to_string()), "{warns:?}");
}

#[tokio::test]
async fn a_local_file_outside_the_models_folder_is_converted_into_the_models_folder() {
    let rig = rig(0).await;
    let other = rig.dir.join("elsewhere");
    std::fs::create_dir_all(&other).unwrap();
    let src = other.join("My Model (v2).gguf");
    write_synthetic(&src, 2, 256, 512);
    let (st, body) = rig.post("/quantize/start", &json!({ "path": src.display().to_string(), "type": "Q5_K_M" })).await;
    assert_eq!(st, 200, "{body}");
    let r: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(r["output"], "My Model (v2)-Q5_K_M.gguf");
    assert_eq!(rig.finished("quantize:My Model (v2).gguf").await["state"], "done");
    assert_eq!(rig.files(), vec!["My Model (v2)-Q5_K_M.gguf"]);
    assert_eq!(std::fs::read_dir(&other).unwrap().count(), 1, "nothing is written next to the source");
}

#[tokio::test]
async fn bad_sources_and_types_are_refused_and_nothing_is_created() {
    let rig = rig(0).await;
    rig.small("ok.gguf");
    std::fs::write(rig.models.join("notgguf.gguf"), b"this is not a gguf file at all").unwrap();
    std::fs::write(rig.models.join("notes.txt"), b"x").unwrap();
    let outside = rig.dir.join("outside.gguf");
    write_synthetic(&outside, 1, 256, 512);
    let files = rig.files();
    let rel = format!("..{}outside.gguf", std::path::MAIN_SEPARATOR);
    for (body, want) in [
        (json!({ "model": "../outside.gguf", "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": rel, "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": "sub/ok.gguf", "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": "sub\\ok.gguf", "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": "a..b.gguf", "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": "notes.txt", "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": "", "type": "Q8_0" }), "err_model_name"),
        (json!({ "type": "Q8_0" }), "err_model_name"),
        (json!({ "model": "ok.gguf", "path": outside.display().to_string(), "type": "Q8_0" }), "err_model_name"),
        (json!({ "path": "models/ok.gguf", "type": "Q8_0" }), "err_model_path"),
        (json!({ "path": "ok.gguf", "type": "Q8_0" }), "err_model_path"),
        (json!({ "path": rig.dir.join("notes.txt").display().to_string(), "type": "Q8_0" }), "err_model_path"),
        (json!({ "model": "missing.gguf", "type": "Q8_0" }), "err_model_missing"),
        (json!({ "path": rig.dir.join("none.gguf").display().to_string(), "type": "Q8_0" }), "err_model_missing"),
        (json!({ "model": "notgguf.gguf", "type": "Q8_0" }), "err_not_gguf"),
        (json!({ "model": "ok.gguf", "type": "Q9_9" }), "err_quant_unknown_type"),
        (json!({ "model": "ok.gguf", "type": "../../x" }), "err_quant_unknown_type"),
        (json!({ "model": "ok.gguf", "type": "" }), "err_quant_unknown_type"),
    ] {
        let (st, text) = rig.post("/quantize/start", &body).await;
        assert_eq!(st, 400, "{body}: {text}");
        assert_eq!(code(&text), want, "{body}: {text}");
    }
    // the same checks guard the estimates
    for q in ["model=..%2Foutside.gguf", "model=notgguf.gguf", "path=ok.gguf", "model=missing.gguf", ""] {
        let (st, text) = rig.get(&format!("/quantize/estimates?{q}")).await;
        assert_eq!(st, 400, "{q}: {text}");
    }
    // a client-chosen output is not even a field
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "ok.gguf", "type": "Q8_0", "output": outside.with_file_name("hacked.gguf").display().to_string() })).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(rig.finished("quantize:ok.gguf").await["state"], "done");
    assert!(!rig.dir.join("hacked.gguf").exists());
    let mut now = rig.files();
    now.retain(|f| f != "ok-Q8_0.gguf");
    assert_eq!(now, files, "only the expected output appeared");
    assert!(rig.json("/downloads").await.as_array().unwrap().len() == 1, "the refused requests left no job");
}

#[tokio::test]
async fn without_the_session_token_or_with_a_foreign_host_nothing_works() {
    let rig = rig(0).await;
    rig.small("ok.gguf");
    let base = format!("http://127.0.0.1:{}/api/quantize", rig.port);
    let c = client();
    let r = c.get(format!("{base}/estimates?model=ok.gguf")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    let r = c.get(format!("{base}/estimates?model=ok.gguf")).header("X-Buriti-Token", "wrong").send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    for p in ["start", "cancel"] {
        let r = c.post(format!("{base}/{p}")).json(&json!({ "model": "ok.gguf", "type": "Q8_0" })).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 401, "{p}");
    }
    let r = c.post(format!("{base}/start")).header("Host", "evil.example").header("X-Buriti-Token", "t").json(&json!({ "model": "ok.gguf", "type": "Q8_0" })).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    assert_eq!(rig.files(), vec!["ok.gguf"]);
    assert!(rig.downloads.list().is_empty());
}

#[tokio::test]
async fn not_enough_free_space_is_refused_before_anything_is_written() {
    let rig = rig(0).await;
    rig.small("tiny.gguf");
    let need = quantize::plan(&rig.models.join("tiny.gguf"), QType::Q8_0).unwrap().output_bytes;
    let need = need + quantize_job::margin(need);
    // one byte short
    rig.downloads.set_free_space_fn(Arc::new(move |_| Some(need - 1)));
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_quant_no_space"), "{body}");
    let (_, args, _) = errcode::parse(&body).unwrap();
    assert_eq!(args.len(), 2, "needed and free, for the message");
    assert_eq!(rig.files(), vec!["tiny.gguf"]);
    assert!(rig.downloads.list().is_empty(), "no job was registered");
    // exactly enough: it runs
    rig.downloads.set_free_space_fn(Arc::new(move |_| Some(need)));
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
    // the real function answers for a real folder (not asserted on the number: it depends on the machine)
    assert!(quantize_job::free_disk_space(&rig.models).is_some_and(|f| f > 0) || cfg!(not(any(windows, target_os = "linux", target_os = "macos"))));
}

#[test]
fn the_output_name_is_plain_unique_and_always_a_valid_model_name() {
    let d = std::env::temp_dir().join(format!("buriti-quantname-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let name = |s: &str, q| quantize_job::output_name(&d, FsPath::new(s), q);
    assert_eq!(name("Qwen2.5-1.5B-F16.gguf", QType::Q4KM), "Qwen2.5-1.5B-F16-Q4_K_M.gguf");
    for stem in ["a..b.gguf", "..gguf", ".gguf", "we/ird\\na:me*.gguf", "ção ü.gguf"] {
        let n = name(stem, QType::Q8_0);
        assert!(crate::config::valid_model_name(&n) && !n.contains(".."), "{stem} -> {n}");
    }
    std::fs::write(d.join("m-Q8_0.gguf"), b"x").unwrap();
    std::fs::write(d.join("m-Q8_0-2.gguf.part"), b"x").unwrap();
    assert_eq!(name("m.gguf", QType::Q8_0), "m-Q8_0-3.gguf");
    assert_eq!(quantize_job::margin(0), 64 << 20);
    assert_eq!(quantize_job::margin(10_000_000_000), 200_000_000);
    assert_eq!((quantize_job::human(340_000_000), quantize_job::human(1_234_000_000)), ("340 MB".into(), "1.23 GB".into()));
    let _ = std::fs::remove_dir_all(&d);
}

// the slow ones: a bigger file and one thread, so there is time to look at the running job

fn big(rig: &Rig) {
    write_synthetic(&rig.models.join("big.gguf"), 14, 256, 2048);
}

async fn running_with_progress(rig: &Rig) -> Value {
    let t0 = Instant::now();
    loop {
        if let Some(j) = rig.job("quantize:big.gguf").await {
            if j["state"] != "running" {
                panic!("the job ended before it could be observed: {j}");
            }
            if j["done"].as_u64().unwrap() > 0 {
                return j;
            }
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "no progress");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

#[tokio::test]
async fn cancelling_leaves_no_partial_file_and_no_output_and_a_new_job_can_start() {
    let rig = rig(1).await;
    big(&rig);
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "big.gguf", "type": "Q4_K_M" })).await;
    assert_eq!(st, 200, "{body}");
    let j = running_with_progress(&rig).await;
    assert!(j["total"].as_u64().unwrap() > j["done"].as_u64().unwrap());
    assert!(j["detail"]["tensors"].as_u64().unwrap() > 1);
    assert!(rig.models.join("big-Q4_K_M.gguf.part").exists(), "the partial file exists while it runs");
    let (st, _) = rig.post("/quantize/cancel", &json!({})).await;
    assert_eq!(st, 200);
    let j = rig.finished("quantize:big.gguf").await;
    assert_eq!(j["state"], "error", "{j}");
    assert_eq!(code(j["message"].as_str().unwrap()), "err_quant_cancelled");
    assert_eq!(rig.files(), vec!["big.gguf"], "no .part and no output");
    // the generic cancel of the downloads list works on the same id
    let (st, _) = rig.post("/quantize/start", &json!({ "model": "big.gguf", "type": "Q4_0" })).await;
    assert_eq!(st, 200, "a cancelled job does not block the next one");
    running_with_progress(&rig).await;
    let (st, _) = rig.post("/downloads/cancel", &json!({ "id": "quantize:big.gguf" })).await;
    assert_eq!(st, 200);
    assert_eq!(code(rig.finished("quantize:big.gguf").await["message"].as_str().unwrap()), "err_quant_cancelled");
    assert_eq!(rig.files(), vec!["big.gguf"]);
}

#[tokio::test]
async fn only_one_conversion_runs_at_a_time() {
    let rig = rig(1).await;
    big(&rig);
    rig.small("tiny.gguf");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "big.gguf", "type": "Q4_K_M" })).await;
    assert_eq!(st, 200, "{body}");
    running_with_progress(&rig).await;
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!((st, code(&body).as_str()), (409, "err_quant_busy"), "{body}");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "big.gguf", "type": "Q8_0" })).await;
    assert_eq!((st, code(&body).as_str()), (409, "err_quant_busy"), "{body}");
    assert!(rig.job("quantize:tiny.gguf").await.is_none());
    rig.post("/quantize/cancel", &json!({})).await;
    rig.finished("quantize:big.gguf").await;
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!(st, 200, "free again once the first ended: {body}");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
}

#[tokio::test]
async fn shutdown_stops_a_running_conversion_and_removes_its_partial_file() {
    let rig = rig(1).await;
    big(&rig);
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "big.gguf", "type": "Q4_K_M" })).await;
    assert_eq!(st, 200, "{body}");
    running_with_progress(&rig).await;
    rig.downloads.stop_quantize(Duration::from_secs(30)).await;
    let j = rig.job("quantize:big.gguf").await.unwrap();
    assert_eq!(j["state"], "error", "{j}");
    assert_eq!(rig.files(), vec!["big.gguf"]);
}
