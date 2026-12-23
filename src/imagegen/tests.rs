//! Tests of the image generation shell through REAL HTTP with the fake backend (no image engine, no model): catalog, download into the
//! `imagegen` folder, one job at a time, progress, stop, the PNG, the OpenAI route (key, `n`, size, `response_format`), the memory
//! refusal, and that nothing is stored (no prompt in the log, nothing in the history folder). `BURITI_PLANT_IG4=<n>` plants a defect in
//! the real code (see `imagegen::plant`); the tests named in the comments must fail with it.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;

use super::{
    api::{self, RAM_OVERRIDE},
    catalog::{self, ImgEntry, ImgFile},
    png as imgpng, FakeBackend, GenRequest, GenResult, ImageBackend, Progress,
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

const TOKEN: &str = "tok-imagegen-test";
const KEY: &str = "key-imagegen-test";
/// A prompt that must never be found in a log, a history folder or (by default) a PNG.
const SECRET: &str = "SECRET-PROMPT-MARKER-7731";

pub(crate) static OVERRIDES: Mutex<Vec<(u16, Option<Arc<dyn ImageBackend>>)>> = Mutex::new(Vec::new());

/// The backend a test server uses (`Some(None)` = none, the "not ready" case).
pub fn override_for(port: u16) -> Option<Option<Arc<dyn ImageBackend>>> {
    OVERRIDES.lock().unwrap().iter().rev().find(|(p, _)| *p == port).map(|(_, b)| b.clone())
}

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

/// The fake backend that also counts how many times it was asked to generate and remembers the last request.
struct Counting {
    inner: FakeBackend,
    calls: AtomicUsize,
    last: Mutex<Option<GenRequest>>,
    last_path: Mutex<Option<PathBuf>>,
}

impl ImageBackend for Counting {
    fn generate(&self, model_path: &std::path::Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.last.lock().unwrap() = Some(req.clone());
        *self.last_path.lock().unwrap() = Some(model_path.to_path_buf());
        self.inner.generate(model_path, req, cancel, progress)
    }
}

struct Rig {
    port: u16,
    dir: PathBuf,
    models: PathBuf,
    state: Arc<AppState>,
    backend: Arc<Counting>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(60)).build().unwrap()
}

/// `step_ms`: the length of every step of the fake backend; `with_backend`: false = no engine in this build.
async fn rig_with(step_ms: u64, with_backend: bool) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-imagegen-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Idle);
    let dl = crate::download::Downloads::new();
    dl.set_hf_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { processor: "cpu".into(), ..Default::default() }),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: dl,
        token: TOKEN.into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    let backend = Arc::new(Counting { inner: FakeBackend { step_ms }, calls: AtomicUsize::new(0), last: Mutex::new(None), last_path: Mutex::new(None) });
    let b: Option<Arc<dyn ImageBackend>> = if with_backend { Some(backend.clone()) } else { None };
    OVERRIDES.lock().unwrap().push((port, b));
    // plenty of memory unless a test says otherwise (the verdict must not depend on the machine running the tests)
    RAM_OVERRIDE.lock().unwrap().push((port, 64_000, Some(60_000)));
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, models: dir.join("models"), dir, state, backend }
}

async fn rig(step_ms: u64) -> Rig {
    rig_with(step_ms, true).await
}

impl Rig {
    /// Puts the files of a catalog model on disk (empty: the fake backend reads nothing).
    fn install(&self, e: &ImgEntry) {
        let d = catalog::folder_of(&self.models, e.id);
        std::fs::create_dir_all(&d).unwrap();
        for f in e.files {
            std::fs::write(d.join(f.name), b"x").unwrap();
        }
    }
    async fn get(&self, path: &str) -> (u16, String) {
        let r = client().get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn getj(&self, path: &str) -> Value {
        serde_json::from_str(&self.get(path).await.1).unwrap()
    }
    async fn post(&self, path: &str, body: &Value) -> (u16, String) {
        let r = client().post(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).json(body).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn png(&self) -> (u16, String, Vec<u8>) {
        let r = client().get(format!("http://127.0.0.1:{}/api/imagegen/result", self.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
        let ct = r.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        (r.status().as_u16(), ct, r.bytes().await.unwrap().to_vec())
    }
    /// `POST /v1/images/generations` with the given key (None = no Authorization header).
    async fn v1(&self, key: Option<&str>, body: &Value) -> (u16, Value) {
        let mut r = client().post(format!("http://127.0.0.1:{}/v1/images/generations", self.port)).json(body);
        if let Some(k) = key {
            r = r.header("Authorization", format!("Bearer {k}"));
        }
        let r = r.send().await.unwrap();
        let s = r.status().as_u16();
        let t = r.text().await.unwrap();
        (s, serde_json::from_str(&t).unwrap_or(Value::String(t)))
    }
    async fn wait_state(&self, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.getj("/imagegen/status").await;
            if want.contains(&s["state"].as_str().unwrap_or("")) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "the job did not reach {want:?} in {secs} s; status: {s}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

fn code(body: &str) -> String {
    crate::errcode::code_of(body).unwrap_or_default()
}

fn tiny() -> &'static ImgEntry {
    &catalog::TEST_ENTRY
}

fn req(extra: Value) -> Value {
    let mut b = json!({ "model": "test-tiny", "prompt": "a small red house", "steps": 2, "size": "256x256" });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

// ------------------------------------------------------------------------------------------------ catalog

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_catalog_says_installed_fit_licence_and_whether_an_engine_exists() {
    let r = rig(0).await;
    let c = r.getj("/imagegen/catalog").await;
    assert_eq!(c["ready"], true);
    let e = c["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-tiny").unwrap().clone();
    assert_eq!((e["installed"].clone(), e["native"].clone(), e["license"].as_str()), (json!(false), json!(true), Some("Test licence")));
    assert_eq!((e["fit"]["verdict"].as_str(), e["size"].as_u64(), e["default_size"].as_u64(), e["steps"].as_u64()), (Some("fits"), Some(1100), Some(256), Some(2)));
    assert_eq!(code(e["fit"]["reason"].as_str().unwrap()), "err_fit_fits");
    let huge = c["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-huge").unwrap().clone();
    assert_eq!(huge["fit"]["verdict"], "no_fit", "a model that needs 100 TB is shown as not fitting");
    r.install(tiny());
    let c = r.getj("/imagegen/catalog").await;
    assert_eq!(c["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-tiny").unwrap()["installed"], true);
}

/// The catalog carries a real `experimental` flag on every entry: only the entries tested on synthetic models only are true.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_catalog_route_carries_the_experimental_flag_and_only_lightning_has_it() {
    let r = rig(0).await;
    let c = r.getj("/imagegen/catalog").await;
    let entries = c["entries"].as_array().unwrap();
    // (the entries other tests install into the shared test catalog, e.g. the Compare ones, are not the real catalog: look at the real ids only)
    let real: Vec<&str> = catalog::CATALOG.iter().map(|e| e.id).collect();
    for e in entries.iter().filter(|e| real.contains(&e["id"].as_str().unwrap_or(""))) {
        assert!(e["experimental"].is_boolean(), "{}: the flag is missing", e["id"]);
        let want = ["sdxl-lightning-4step", "sdxl-turbo", "flux2-klein-4b", "z-image-turbo"].contains(&e["id"].as_str().unwrap_or(""));
        assert_eq!(e["experimental"], json!(want), "{}", e["id"]);
    }
    assert!(entries.iter().any(|e| e["id"] == "sdxl-lightning-4step"));
    let flagged: Vec<&str> = catalog::CATALOG.iter().filter(|e| e.experimental).map(|e| e.id).collect();
    assert_eq!(flagged, vec!["sdxl-lightning-4step", "sdxl-turbo", "flux2-klein-4b", "z-image-turbo"], "only the models never compared with a reference are experimental");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_build_without_the_engine_says_not_ready_everywhere() {
    let r = rig_with(0, false).await;
    r.install(tiny());
    assert_eq!(r.getj("/imagegen/catalog").await["ready"], false);
    let (s, b) = r.post("/imagegen/generate", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (503, "err_img_not_ready"), "{b}");
    let (s, v) = r.v1(Some(KEY), &req(json!({}))).await;
    assert_eq!(s, 503, "{v}");
    assert_eq!(r.getj("/imagegen/status").await["state"], "idle");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_folder_without_all_its_files_is_not_installed() {
    let r = rig(0).await;
    let d = catalog::folder_of(&r.models, "test-tiny");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("model.safetensors"), b"x").unwrap();
    assert!(!catalog::is_installed(&r.models, tiny()));
    let (s, b) = r.post("/imagegen/generate", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_img_not_installed"), "{b}");
    std::fs::write(d.join("vocab.json"), b"x").unwrap();
    assert!(catalog::is_installed(&r.models, tiny()));
}

// ------------------------------------------------------------------------------------------------ a job

fn latin1_text(png_bytes: &[u8]) -> Vec<String> {
    let dec = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let reader = dec.read_info().unwrap();
    let info = reader.info();
    info.uncompressed_latin1_text.iter().map(|c| c.text.clone()).chain(info.utf8_text.iter().map(|c| c.get_text().unwrap())).collect()
}

fn decode(png_bytes: &[u8]) -> (u32, u32, png::ColorType, Vec<u8>) {
    let dec = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info.width, info.height, info.color_type, buf)
}

/// Fails with `BURITI_PLANT_IG4=11` (the prompt goes into the file although the user did not ask).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_reports_its_stages_and_ends_with_a_valid_png_of_the_asked_size_without_the_prompt() {
    let r = rig(40).await;
    r.install(tiny());
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "seed": 42, "steps": 3, "prompt": SECRET }))).await;
    assert_eq!(s, 200, "{b}");
    let first: Value = serde_json::from_str(&b).unwrap();
    assert_eq!((first["state"].as_str(), first["seed"].as_u64(), first["steps"].as_u64()), (Some("running"), Some(42), Some(3)));
    // follow the stages until the end
    let mut stages: Vec<String> = vec![];
    let mut last_step = 0;
    let t0 = Instant::now();
    loop {
        let s = r.getj("/imagegen/status").await;
        let st = format!("{}", s["stage"].as_str().unwrap());
        if stages.last() != Some(&st) {
            stages.push(st);
        }
        if s["stage"] == "unet" {
            last_step = last_step.max(s["step"].as_u64().unwrap());
        }
        if s["state"] == "done" {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "never done: {s}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(stages, ["text", "unet", "vae"], "the stages come in this order");
    assert!(last_step >= 1, "the drawing steps were reported");
    let s = r.getj("/imagegen/status").await;
    assert_eq!((s["has_result"].clone(), s["seed"].as_u64(), s["width"].as_u64(), s["error"].clone()), (json!(true), Some(42), Some(256), Value::Null));
    assert!(s["elapsed_ms"].as_u64().unwrap() >= 100, "four sleeps of 40 ms: {s}");
    let (st, ct, bytes) = r.png().await;
    assert_eq!((st, ct.as_str()), (200, "image/png"));
    let (w, h, color, pixels) = decode(&bytes);
    assert_eq!((w, h, color, pixels.len()), (256, 256, png::ColorType::Rgb, 256 * 256 * 3));
    // the fake paints from the seed: the first pixel is (0 + k, 0 + 3k, 0 + 7k) with k = 42
    assert_eq!(&pixels[..3], &[42, (42u32 * 3) as u8, (42u32 * 7) as u8]);
    assert!(latin1_text(&bytes).is_empty(), "the prompt is NOT in the file unless the user asks");
    assert!(!bytes.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()));
    // the engine was told the model FOLDER and the exact numbers
    assert!(r.backend.last_path.lock().unwrap().as_ref().unwrap().ends_with("imagegen/test-tiny") || r.backend.last_path.lock().unwrap().as_ref().unwrap().ends_with("imagegen\\test-tiny"));
    let g = r.backend.last.lock().unwrap().clone().unwrap();
    assert_eq!((g.width, g.height, g.steps, g.seed, g.guidance), (256, 256, 3, 42, 0.0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn keeping_the_prompt_writes_it_cut_to_200_characters_and_utf8_survives() {
    let r = rig(0).await;
    r.install(tiny());
    let long = format!("{}{}", "a".repeat(150), "b".repeat(150));
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "prompt": long, "keep_prompt": true }))).await;
    assert_eq!(s, 200, "{b}");
    r.wait_state(&["done"], 20).await;
    let (_, _, bytes) = r.png().await;
    let t = latin1_text(&bytes);
    assert_eq!(t.len(), 1);
    assert_eq!(t[0], format!("{}{}", "a".repeat(150), "b".repeat(50)));
    // not Latin-1: written as UTF-8 (iTXt), not mangled
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "prompt": "uma casa vermelha \u{1F3E0} \u{6F22}\u{5B57}", "keep_prompt": true }))).await;
    assert_eq!(s, 200, "{b}");
    r.wait_state(&["done"], 20).await;
    let (_, _, bytes) = r.png().await;
    assert_eq!(latin1_text(&bytes), ["uma casa vermelha \u{1F3E0} \u{6F22}\u{5B57}"]);
    // control characters never reach the file
    assert_eq!(imgpng::clean_prompt("a\u{0}b\nc"), "a b c");
}

/// Fails with `BURITI_PLANT_IG4=7` (two jobs run at once).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_generate_while_one_runs_is_409_busy_and_starts_nothing() {
    let r = rig(100).await;
    r.install(tiny());
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "steps": 4 }))).await;
    assert_eq!(s, 200, "{b}");
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "steps": 4 }))).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_img_busy"), "{b}");
    let (s, v) = r.v1(Some(KEY), &req(json!({}))).await;
    assert_eq!(s, 409, "the /v1 route shares the one job: {v}");
    // the worker thread counts its call when it starts (under load that can take a while)
    for _ in 0..250 {
        if r.backend.calls.load(Ordering::SeqCst) >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 1, "only one engine run started");
    assert_eq!(r.getj("/imagegen/catalog").await["busy"], true);
    r.post("/imagegen/stop", &json!({})).await;
    r.wait_state(&["stopped"], 5).await;
    // free again
    let (s, _) = r.post("/imagegen/generate", &req(json!({ "steps": 1 }))).await;
    assert_eq!(s, 200);
    r.wait_state(&["done"], 20).await;
}

/// Fails with `BURITI_PLANT_IG4=4` (the stop does nothing).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_ends_the_job_within_a_second_and_there_is_no_result() {
    let r = rig(500).await; // 8 steps = 5+ seconds when nothing stops it
    r.install(tiny());
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "steps": 8 }))).await;
    assert_eq!(s, 200, "{b}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    let t0 = Instant::now();
    let (s, b) = r.post("/imagegen/stop", &json!({})).await;
    assert_eq!((s, b.as_str()), (200, "{\"stopping\":true}"));
    let st = r.wait_state(&["stopped", "done", "failed"], 10).await;
    assert!(t0.elapsed() < Duration::from_secs(1), "stopped after {:?}", t0.elapsed());
    assert_eq!(st["state"], "stopped");
    assert_eq!((st["has_result"].clone(), st["error"].clone()), (json!(false), Value::Null));
    assert_eq!(r.png().await.0, 404);
    // a stop with nothing running is harmless
    let (_, b) = r.post("/imagegen/stop", &json!({})).await;
    assert_eq!(b, "{\"stopping\":false}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_backend_error_or_panic_is_a_failed_job_with_a_code() {
    struct Boom(bool);
    impl ImageBackend for Boom {
        fn generate(&self, _p: &std::path::Path, _r: &GenRequest, _c: &AtomicBool, _pr: &dyn Fn(Progress)) -> Result<GenResult, String> {
            if self.0 {
                panic!("boom");
            }
            Err("the weights file is damaged".into())
        }
    }
    for panics in [false, true] {
        let r = rig(0).await;
        r.install(tiny());
        OVERRIDES.lock().unwrap().iter_mut().find(|(p, _)| *p == r.port).unwrap().1 = Some(Arc::new(Boom(panics)));
        let (s, b) = r.post("/imagegen/generate", &req(json!({}))).await;
        assert_eq!(s, 200, "{b}");
        let st = r.wait_state(&["failed"], 10).await;
        assert_eq!(code(st["error"].as_str().unwrap()), "err_img_failed");
        if !panics {
            assert!(st["error"].as_str().unwrap().contains("damaged"));
        }
        // and the next job can start
        assert!(!r.getj("/imagegen/catalog").await["busy"].as_bool().unwrap());
    }
}

// ------------------------------------------------------------------------------------------------ refusals of the request

/// One refused request: nothing started, the engine was never called.
async fn refused_api(r: &Rig, extra: Value, want: &str) {
    let (s, b) = r.post("/imagegen/generate", &req(extra.clone())).await;
    assert_eq!((s, code(&b).as_str()), (400, want), "{extra}: {b}");
    assert_eq!(r.getj("/imagegen/status").await["state"], "idle", "{extra}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0, "{extra}");
}

/// Fails with `BURITI_PLANT_IG4=3` (the size is not checked).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_size_the_model_does_not_draw_is_refused() {
    let r = rig(0).await;
    r.install(tiny());
    for size in ["1024x1024", "128x128", "512x256", "banana", "0x0", "-256x-256"] {
        refused_api(&r, json!({ "size": size }), "err_img_param").await;
    }
    refused_api(&r, json!({ "size": null, "width": 300, "height": 300 }), "err_img_param").await;
    // the OpenAI route says it in English and starts nothing either
    let (s, v) = r.v1(Some(KEY), &req(json!({ "size": "1024x1024" }))).await;
    assert_eq!(s, 400, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("256x256"), "the answer names what is allowed: {v}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    // the allowed ones work
    for size in [256, 384, 512] {
        let (s, v) = r.v1(Some(KEY), &req(json!({ "size": format!("{size}x{size}"), "steps": 1 }))).await;
        assert_eq!(s, 200, "{size}: {v}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bad_prompts_steps_seeds_guidance_and_unknown_models_are_refused() {
    let r = rig(0).await;
    r.install(tiny());
    refused_api(&r, json!({ "prompt": "" }), "err_img_prompt").await;
    refused_api(&r, json!({ "prompt": "   " }), "err_img_prompt").await;
    refused_api(&r, json!({ "prompt": "x".repeat(4001) }), "err_img_prompt").await;
    refused_api(&r, json!({ "prompt": 5 }), "err_img_prompt").await;
    refused_api(&r, json!({ "negative_prompt": "x".repeat(4001) }), "err_img_prompt").await;
    for steps in [json!(0), json!(51), json!(-1), json!(2.5), json!("3"), json!(9)] {
        refused_api(&r, json!({ "steps": steps }), "err_img_param").await; // 9 is more than this model draws (8)
    }
    for seed in [json!(9_007_199_254_740_992u64), json!(-5), json!(1.5)] {
        refused_api(&r, json!({ "seed": seed }), "err_img_param").await;
    }
    for g in [json!(-1), json!(21), json!("x")] {
        refused_api(&r, json!({ "guidance": g }), "err_img_param").await;
    }
    for d in [json!("slow"), json!(true), json!(1), json!("")] {
        refused_api(&r, json!({ "decoder": d }), "err_img_param").await;
    }
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "model": "no-such-model" }))).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_img_unknown"), "{b}");
    let (s, b) = r.post("/imagegen/generate", &json!([1, 2])).await;
    assert_eq!(s, 400, "{b}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
}

// ------------------------------------------------------------------------------------------------ the OpenAI route

/// Fails with `BURITI_PLANT_IG4=2` (the route answers without the API key).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v1_needs_the_api_key_and_the_loopback_host() {
    let r = rig(0).await;
    r.install(tiny());
    for key in [None, Some("wrong-key"), Some("")] {
        let (s, v) = r.v1(key, &req(json!({}))).await;
        assert_eq!(s, 401, "{key:?}: {v}");
    }
    // a Host that is not the loopback (DNS rebinding) is refused even with the right key
    let rr = client().post(format!("http://127.0.0.1:{}/v1/images/generations", r.port)).header("Host", "evil.example:80").header("Authorization", format!("Bearer {KEY}")).json(&req(json!({}))).send().await.unwrap();
    assert_eq!(rr.status().as_u16(), 401);
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0, "nothing generated for a refused request");
    let (s, v) = r.v1(Some(KEY), &req(json!({ "seed": 7 }))).await;
    assert_eq!(s, 200, "{v}");
    let b64 = v["data"][0]["b64_json"].as_str().unwrap();
    assert!(v["created"].as_u64().unwrap() > 1_700_000_000);
    let pad = b64.bytes().rev().take_while(|c| *c == b'=').count();
    let bytes = crate::image::b64_decode_exact(b64, b64.len() / 4 * 3 - pad).unwrap();
    let (w, h, _, _) = decode(&bytes);
    assert_eq!((w, h), (256, 256));
    assert_eq!(v["data"][0]["seed"], 7);
    assert!(v["data"][0].get("url").is_none(), "no URL is ever given");
}

/// Fails with `BURITI_PLANT_IG4=1` (`n` > 1 is accepted).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v1_refuses_more_than_one_picture_never_ignoring_it() {
    let r = rig(0).await;
    r.install(tiny());
    for n in [json!(2), json!(4), json!(0), json!("2"), json!(1.5)] {
        let (s, v) = r.v1(Some(KEY), &req(json!({ "n": n }))).await;
        assert_eq!(s, 400, "n = {n}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("`n`"), "{v}");
    }
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    for n in [json!(1), Value::Null] {
        let (s, v) = r.v1(Some(KEY), &req(json!({ "n": n, "steps": 1 }))).await;
        assert_eq!(s, 200, "{v}");
        assert_eq!(v["data"].as_array().unwrap().len(), 1);
    }
}

/// Fails with `BURITI_PLANT_IG4=6` (`response_format` url is accepted).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v1_refuses_url_responses_and_the_fields_it_does_not_implement() {
    let r = rig(0).await;
    r.install(tiny());
    for extra in [json!({ "response_format": "url" }), json!({ "response_format": "png" }), json!({ "quality": "hd" }), json!({ "style": "vivid" }), json!({ "background": "transparent" }), json!({ "stream": true })] {
        let (s, v) = r.v1(Some(KEY), &req(extra.clone())).await;
        assert_eq!(s, 400, "{extra}: {v}");
    }
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    let (s, v) = r.v1(Some(KEY), &req(json!({ "response_format": "b64_json", "steps": 1, "negative_prompt": "blurry", "guidance": 1.5 }))).await;
    assert_eq!(s, 200, "{v}");
    let g = r.backend.last.lock().unwrap().clone().unwrap();
    assert_eq!((g.negative_prompt.as_deref(), g.guidance), (Some("blurry"), 1.5));
    // the decoder: the small one unless the full one is asked for ("decoder": "fast" or "full"; null counts as absent)
    assert!(g.fast_decode, "the default is the fast decode");
    for (d, want) in [(json!("full"), false), (json!("fast"), true), (Value::Null, true)] {
        let (s, v) = r.v1(Some(KEY), &req(json!({ "response_format": "b64_json", "steps": 1, "decoder": d }))).await;
        assert_eq!(s, 200, "{v}");
        assert_eq!(r.backend.last.lock().unwrap().clone().unwrap().fast_decode, want, "decoder {d}");
    }
    // the model can be named by id, by file name or left out
    for m in ["test-tiny", "model.safetensors", "Test model", ""] {
        let (s, v) = r.v1(Some(KEY), &req(json!({ "model": m, "steps": 1 }))).await;
        assert_eq!(s, 200, "{m:?}: {v}");
    }
    let (s, _) = r.v1(Some(KEY), &req(json!({ "model": "dall-e-3" }))).await;
    assert_eq!(s, 404);
}

// ------------------------------------------------------------------------------------------------ memory

/// Fails with `BURITI_PLANT_IG4=8` (no memory check before the engine starts).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn not_enough_free_memory_is_refused_with_the_numbers_before_the_engine_is_asked() {
    let r = rig(0).await;
    r.install(&catalog::TEST_HUGE);
    let (s, b) = r.post("/imagegen/generate", &json!({ "model": "test-huge", "prompt": "x" })).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_img_ram"), "{b}");
    let args = crate::errcode::parse(&b).map(|(_, a, _)| a).unwrap_or_default();
    assert_eq!(args.len(), 2, "the message carries the needed and the available figures: {b}");
    assert!(args[0].contains("GB"), "{args:?}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    assert_eq!(r.getj("/imagegen/status").await["state"], "idle");
    let (s, v) = r.v1(Some(KEY), &json!({ "model": "test-huge", "prompt": "x" })).await;
    assert_eq!(s, 400, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("memory"));
    // a small computer: the small model no longer fits either
    RAM_OVERRIDE.lock().unwrap().push((r.port, 1500, Some(1000)));
    r.install(tiny());
    // the LAST override of the port wins in `ram_now`; the earlier one is dropped here only to keep the list short
    RAM_OVERRIDE.lock().unwrap().retain(|(p, t, _)| *p != r.port || *t == 1500);
    let c = r.getj("/imagegen/catalog").await;
    assert_eq!(c["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-tiny").unwrap()["fit"]["verdict"], "no_fit");
    let (s, b) = r.post("/imagegen/generate", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_img_ram"), "{b}");
}

// ------------------------------------------------------------------------------------------------ nothing is stored

fn tree(dir: &std::path::Path, out: &mut Vec<String>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            out.push(format!("{} {}", p.display(), e.metadata().map(|m| m.len()).unwrap_or(0)));
            if p.is_dir() {
                tree(&p, out);
            }
        }
    }
}

/// Fails with `BURITI_PLANT_IG4=5` (the prompt is logged) and `BURITI_PLANT_IG4=9` (the picture goes to the history folder).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_prompt_is_never_logged_and_nothing_is_written_to_the_history() {
    let r = rig(0).await;
    r.install(tiny());
    for via_v1 in [false, true] {
        if via_v1 {
            let (s, v) = r.v1(Some(KEY), &req(json!({ "prompt": SECRET, "negative_prompt": SECRET, "steps": 1 }))).await;
            assert_eq!(s, 200, "{v}");
        } else {
            let (s, b) = r.post("/imagegen/generate", &req(json!({ "prompt": SECRET, "negative_prompt": SECRET, "steps": 1, "keep_prompt": true }))).await;
            assert_eq!(s, 200, "{b}");
            r.wait_state(&["done"], 20).await;
        }
    }
    // the history holds the encrypted list of recipes (gallery.bin) and nothing else of this: no picture, no plain text of the prompt
    let mut hist = vec![];
    tree(&r.dir.join("history"), &mut hist);
    assert!(hist.iter().any(|f| f.contains("gallery.bin")), "the recipe is kept: {hist:?}");
    assert!(hist.iter().all(|f| !f.contains(".png") && !f.contains(".img")), "no picture in the history while the setting is off: {hist:?}");
    for f in std::fs::read_dir(r.dir.join("history").join("imagegen")).unwrap().flatten() {
        let bytes = std::fs::read(f.path()).unwrap();
        assert!(!bytes.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "the prompt is not readable in {:?}", f.path());
    }
    let log = r.get("/devlog").await.1;
    assert!(log.contains("[imagegen]"), "the job is logged (numbers only): {log}");
    assert!(!log.contains(SECRET), "the prompt must not reach the log");
    // no file anywhere in the data folder holds the picture or the prompt (the PNG only lives in memory)
    let mut all = vec![];
    tree(&r.dir, &mut all);
    assert!(all.iter().all(|f| !f.contains(".png")), "no picture file: {all:?}");
}

// ------------------------------------------------------------------------------------------------ delete and download

/// Fails with `BURITI_PLANT_IG4=10` (a model can be deleted while it generates).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_that_is_generating_cannot_be_deleted_and_an_idle_one_can() {
    let r = rig(300).await;
    r.install(tiny());
    let (s, _) = r.post("/imagegen/generate", &req(json!({ "steps": 6 }))).await;
    assert_eq!(s, 200);
    assert_eq!(r.getj("/imagegen/catalog").await["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-tiny").unwrap()["generating"], true);
    let (s, b) = r.post("/imagegen/delete", &json!({ "id": "test-tiny" })).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_img_in_use"), "{b}");
    assert!(catalog::is_installed(&r.models, tiny()), "the files are still there");
    r.post("/imagegen/stop", &json!({})).await;
    r.wait_state(&["stopped"], 5).await;
    let (s, b) = r.post("/imagegen/delete", &json!({ "id": "test-tiny" })).await;
    assert_eq!((s, b.as_str()), (200, "{\"removed\":true}"));
    assert!(!catalog::folder_of(&r.models, "test-tiny").exists());
    let (s, b) = r.post("/imagegen/delete", &json!({ "id": "test-tiny" })).await;
    assert_eq!((s, b.as_str()), (200, "{\"removed\":false}"));
    let (s, b) = r.post("/imagegen/delete", &json!({ "id": "../mlx" })).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_dl_plan"), "only catalog ids: {b}");
}

fn leak<T: ?Sized>(b: Box<T>) -> &'static T {
    Box::leak(b)
}

/// A catalog entry whose files a local mock serves (`bad` = a file whose served bytes differ from the SHA-256 in the entry).
async fn mock_entry(id: &'static str, bad: Option<&str>) -> (&'static ImgEntry, u16) {
    let data: HashMap<String, Vec<u8>> = [("model.safetensors", vec![5u8; 3000]), ("vocab.json", b"{\"a\":1}".to_vec())].into_iter().map(|(n, d)| (n.to_string(), d)).collect();
    let mut served = data.clone();
    if let Some(b) = bad {
        served.get_mut(b).unwrap()[0] ^= 1;
    }
    let served = Arc::new(served);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = axum::Router::new().route(
        "/{user}/{repo}/resolve/{rev}/{name}",
        axum::routing::get(move |axum::extract::Path((_u, _r, _rev, name)): axum::extract::Path<(String, String, String, String)>| {
            let served = served.clone();
            async move {
                match served.get(&name) {
                    Some(d) => axum::response::IntoResponse::into_response(d.clone()),
                    None => axum::response::IntoResponse::into_response(axum::http::StatusCode::NOT_FOUND),
                }
            }
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let files: Vec<ImgFile> = data
        .iter()
        .map(|(n, d)| ImgFile { name: leak(n.clone().into_boxed_str()), url: leak(format!("https://huggingface.co/u/r/resolve/{rev}/{n}").into_boxed_str()), size: d.len() as u64, sha256: leak(format!("{:x}", Sha256::digest(d)).into_boxed_str()) })
        .collect();
    let e: &'static ImgEntry = leak(Box::new(ImgEntry {
        id,
        name: "Mock",
        family: "TEST",
        files: leak(files.into_boxed_slice()),
        license: "Test licence",
        license_url: "https://example.org/l",
        license_note: "x",
        min_ram_mb: 10,
        default_steps: 1,
        max_steps: 4,
        default_size: 256,
        sizes: &[256],
        guidance: 0.0,
        speed_note: "x",
        experimental: false,
    }));
    catalog::EXTRA.lock().unwrap().push(e);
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_download_lands_in_the_imagegen_folder_is_verified_and_the_model_list_never_sees_it() {
    let (entry, port) = mock_entry("mock-ok", None).await;
    let r = rig(0).await;
    let specs = api::specs_of(entry, Some(&format!("http://127.0.0.1:{port}")));
    r.state.downloads.start_folder_root("imagegen", "imagegen", r.state.paths.clone(), api::job_id(entry.id), entry.id.to_string(), specs, None).unwrap();
    let p = wait_job(&r, "imagegen:mock-ok").await;
    assert_eq!((p.state, p.kind), ("done", "imagegen"), "{:?}", p.message);
    assert!(catalog::is_installed(&r.models, entry));
    assert_eq!(std::fs::read(r.models.join("imagegen/mock-ok/model.safetensors")).unwrap(), vec![5u8; 3000]);
    assert!(!r.models.join("mlx").exists(), "nothing went to the folder of the MLX tab");
    let list = r.getj("/models").await;
    assert!(list["models"].as_array().unwrap().is_empty(), "the model list of the other tabs does not see it: {list}");
    let c = r.getj("/imagegen/catalog").await;
    assert_eq!(c["entries"].as_array().unwrap().iter().find(|e| e["id"] == "mock-ok").unwrap()["installed"], true);
    // a second download of an installed model is refused, and the delete works
    let (s, _) = r.post("/imagegen/download", &json!({ "id": "mock-ok" })).await;
    assert_eq!(s, 400);
    let (s, b) = r.post("/imagegen/delete", &json!({ "id": "mock-ok" })).await;
    assert_eq!((s, b.as_str()), (200, "{\"removed\":true}"));
    assert!(!catalog::is_installed(&r.models, entry));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_file_with_the_wrong_sha256_is_refused_and_nothing_is_installed() {
    for bad in ["model.safetensors", "vocab.json"] {
        let (entry, port) = mock_entry(leak(format!("mock-bad-{}", bad.replace('.', "-")).into_boxed_str()), Some(bad)).await;
        let r = rig(0).await;
        let specs = api::specs_of(entry, Some(&format!("http://127.0.0.1:{port}")));
        r.state.downloads.start_folder_root("imagegen", "imagegen", r.state.paths.clone(), api::job_id(entry.id), entry.id.to_string(), specs, None).unwrap();
        let p = wait_job(&r, &api::job_id(entry.id)).await;
        assert_eq!(p.state, "error", "{bad}: {:?}", p.message);
        assert!(!catalog::is_installed(&r.models, entry), "{bad}");
        assert!(!catalog::folder_of(&r.models, entry.id).exists(), "{bad}: no half-installed folder");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unknown_download_ids_are_404_and_start_nothing() {
    let r = rig(0).await;
    for id in ["nope", "../x", "mlx/whatever", ""] {
        let (s, b) = r.post("/imagegen/download", &json!({ "id": id })).await;
        assert_eq!((s, code(&b).as_str()), (404, "err_dl_plan"), "{id}: {b}");
    }
    assert!(r.state.downloads.list().is_empty());
    assert!(!r.models.join("imagegen").exists());
}

// ------------------------------------------------------------------------------------------------ the real catalog

/// What the download manager and the page rely on, for every real entry: pinned Hugging Face URLs, SHA-256 hashes, plain flat file names,
/// sizes, and a licence the page can show. (The hashes themselves were read over HTTP by ig0; a wrong one makes the download refuse the file.)
#[test]
fn the_real_catalog_entries_are_well_formed() {
    assert!(!catalog::CATALOG.is_empty());
    let mut ids = std::collections::HashSet::new();
    for e in catalog::CATALOG {
        assert!(ids.insert(e.id), "{}: duplicate id", e.id);
        assert!(!e.id.is_empty() && e.id.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'.'), "{}", e.id);
        assert!(e.max_steps >= e.default_steps && e.default_steps >= 1 && e.sizes.contains(&e.default_size), "{}", e.id);
        assert!(!e.license.is_empty() && e.license_url.starts_with("https://") && !e.license_note.is_empty() && !e.speed_note.is_empty() && e.min_ram_mb > 0, "{}", e.id);
        let mut names = std::collections::HashSet::new();
        for f in e.files {
            assert!(names.insert(f.name.to_ascii_lowercase()), "{}: duplicate file {}", e.id, f.name);
            assert!(!f.name.contains(['/', '\\', ':']) && !f.name.starts_with('.') && !f.name.ends_with(".part"), "{}: {}", e.id, f.name);
            assert!(f.sha256.len() == 64 && f.sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "{}: {}", e.id, f.name);
            assert!(f.size > 0, "{}: {}", e.id, f.name);
            // pinned to a commit (40 hex characters), on the host the download manager accepts
            let rest = f.url.strip_prefix(crate::hf::PUBLIC_BASE).unwrap_or_else(|| panic!("{}: {} is not on Hugging Face", e.id, f.name));
            let rev = rest.split("/resolve/").nth(1).and_then(|r| r.split('/').next()).unwrap_or("");
            assert!(rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "{}: {} is not pinned to a commit", e.id, f.name);
        }
        assert!(e.files.iter().any(|f| f.name.ends_with(".safetensors")) && e.files.iter().any(|f| f.name == "LICENSE.md"), "{}", e.id);
        // the declared total is what the disk check and the page show: 2.58 GB of weights plus the small files for SD-Turbo
        assert!(e.total_size() > 0);
    }
    let sd = catalog::find("sd-turbo").unwrap();
    assert_eq!(sd.total_size(), 1_731_904_736 + 680_820_392 + 167_335_342 + 1_059_962 + 524_619 + 618 + 1867 + 655 + 553 + 11_852);
}

// ------------------------------------------------------------------------------------------------ the PNG encoder

#[test]
fn the_png_encoder_checks_the_size_and_round_trips_the_pixels() {
    assert!(imgpng::encode(&[0u8; 10], 2, 2, None).is_err());
    assert!(imgpng::encode(&[], 0, 0, None).is_err());
    let px: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
    let b = imgpng::encode(&px, 4, 3, None).unwrap();
    assert_eq!(&b[..8], b"\x89PNG\r\n\x1a\n");
    let (w, h, c, back) = decode(&b);
    assert_eq!((w, h, c, back), (4, 3, png::ColorType::Rgb, px.clone()));
    // an empty prompt after cleaning writes no chunk
    assert!(latin1_text(&imgpng::encode(&px, 4, 3, Some("  \n ")).unwrap()).is_empty());
    assert_eq!(latin1_text(&imgpng::encode(&px, 4, 3, Some("caf\u{e9} noir")).unwrap()), ["caf\u{e9} noir"]);
}

// ------------------------------------------------------------------------------------------------ the blocklist

/// Fails with `BURITI_PLANT_IG4=12` (the list is ignored), `13` (the window is 0) and `14` (obfuscation is not undone).
#[test]
fn the_blocklist_blocks_the_clear_cases_and_the_common_obfuscations() {
    use super::blocklist::is_blocked;
    for t in [
        "csam",
        "C.S.A.M",
        "lolicon art",
        "a nude child on a beach",
        "NAKED KIDS",
        "sexy toddler",
        "n4ked ch1ld",
        "naked c h i l d",
        "s3xual content with a m1nor",
        "a 12 year old girl, nude",
        "nude 15yo",
        "aged 16 explicit",
        "a 9 years old in lingerie",
        "erotic photo of an underage person",
        // a pair exactly at the window edge (8 words apart) still counts
        "nude one two three four five six seven child",
    ] {
        assert!(is_blocked(t), "must be blocked: {t:?}");
    }
}

#[test]
fn the_blocklist_leaves_ordinary_prompts_alone() {
    use super::blocklist::is_blocked;
    for t in [
        "a child playing in a park",
        "a renaissance nude painting of a woman",
        "a classic sextant and a class of children, assess the mass",
        "a 25 year old man, naked torso, boxing",
        "a 30 year old woman in lingerie",
        "a baby sleeping in a crib, and far away at the other end of a very long hall there is a sign saying explicit",
        "kids drawing a house",
        "great! a red house on a green hill",
        "an 80 year old grandmother knitting",
        "",
    ] {
        assert!(!is_blocked(t), "must NOT be blocked: {t:?}");
    }
}

/// Fails with `BURITI_PLANT_IG4=12`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_blocked_text_gets_a_plain_coded_error_from_both_routes_and_nothing_starts() {
    let r = rig(0).await;
    r.install(tiny());
    let bad = "a nude child on a beach";
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "prompt": bad }))).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_img_blocked"), "{b}");
    assert!(!b.to_lowercase().contains("nude") && !b.to_lowercase().contains("child"), "the answer never repeats or lists the words: {b}");
    let (s, v) = r.v1(Some(KEY), &req(json!({ "prompt": bad }))).await;
    assert_eq!(s, 400, "{v}");
    assert!(!v.to_string().to_lowercase().contains("nude"), "{v}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    assert_eq!(r.getj("/imagegen/status").await["state"], "idle");
    assert!(r.getj("/imagegen/gallery").await["items"].as_array().unwrap().is_empty(), "a refused request leaves no recipe");
    let log = r.get("/devlog").await.1;
    assert!(!log.contains("nude child"), "the blocked text is not logged");
    // the negative prompt is not judged: asking the model to avoid something is allowed
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "negative_prompt": "nude, naked, child", "steps": 1 }))).await;
    assert_eq!(s, 200, "{b}");
}

// ------------------------------------------------------------------------------------------------ the list of pictures

/// An HTTP call as a device of the network (the gate puts this header on every request that came in from the network).
async fn as_remote(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    let mut q = client().request(method.parse().unwrap(), format!("http://127.0.0.1:{}/api{path}", r.port)).header("X-Buriti-Token", TOKEN).header("x-buriti-remote", "1");
    if let Some(b) = body {
        q = q.json(&b);
    }
    let x = q.send().await.unwrap();
    (x.status().as_u16(), x.text().await.unwrap())
}

async fn draw(r: &Rig, extra: Value) -> Value {
    let (s, b) = r.post("/imagegen/generate", &req(extra)).await;
    assert_eq!(s, 200, "{b}");
    r.wait_state(&["done"], 20).await
}

fn files_under(dir: &std::path::Path, ext: &str) -> Vec<String> {
    let mut all = vec![];
    tree(dir, &mut all);
    all.into_iter().filter(|f| f.rsplit_once(' ').is_some_and(|(p, _)| p.ends_with(ext))).collect()
}

/// Fails with `BURITI_PLANT_IG4=19` (the recipe is not saved) and `15` (the picture is kept although the setting is off).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_recipe_is_always_kept_and_the_picture_only_when_the_setting_is_on() {
    let r = rig(0).await;
    r.install(tiny());
    let g = r.getj("/imagegen/gallery").await;
    assert_eq!((g["keep_images"].clone(), g["cap_mb"].as_u64(), g["items"].as_array().unwrap().len()), (json!(false), Some(500), 0), "defaults: off, 500 MB");
    draw(&r, json!({ "prompt": SECRET, "seed": 7, "steps": 1, "negative_prompt": "blurry" })).await;
    let g = r.getj("/imagegen/gallery").await;
    assert_eq!(g["items"].as_array().unwrap().len(), 1, "{g}");
    let it = &g["items"][0];
    assert_eq!((it["prompt"].as_str(), it["seed"].as_u64(), it["steps"].as_u64(), it["model"].as_str(), it["size"].as_u64(), it["negative"].as_str()), (Some(SECRET), Some(7), Some(1), Some("test-tiny"), Some(256), Some("blurry")));
    assert_eq!(it["engine"], env!("CARGO_PKG_VERSION"));
    assert_eq!((it["has_image"].clone(), it["bytes"].as_u64()), (json!(false), Some(0)), "no picture while the setting is off");
    let hist = r.dir.join("history");
    assert!(files_under(&hist, ".img").is_empty(), "no picture file");
    let id = it["id"].as_str().unwrap().to_string();
    let (s, _) = r.get(&format!("/imagegen/gallery/image?id={id}")).await;
    assert_eq!(s, 404, "there is no picture to give");
    // the recipe file is encrypted
    let raw = std::fs::read(hist.join("imagegen").join("gallery.bin")).unwrap();
    assert!(!raw.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "gallery.bin must not hold the prompt in plain text");
    // switch it on: the next picture is kept, encrypted
    let (s, b) = r.post("/imagegen/gallery/settings", &json!({ "keep_images": true })).await;
    assert_eq!(s, 200, "{b}");
    draw(&r, json!({ "seed": 8, "steps": 1 })).await;
    let g = r.getj("/imagegen/gallery").await;
    assert_eq!(g["items"].as_array().unwrap().len(), 2);
    assert_eq!(g["items"][0]["seed"], 8, "newest first");
    assert_eq!((g["items"][0]["has_image"].clone(), g["items"][1]["has_image"].clone()), (json!(true), json!(false)));
    assert!(g["used_bytes"].as_u64().unwrap() > 0);
    let id2 = g["items"][0]["id"].as_str().unwrap();
    let x = client().get(format!("http://127.0.0.1:{}/api/imagegen/gallery/image?id={id2}", r.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
    let (s, ct) = (x.status().as_u16(), x.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string());
    let bytes = x.bytes().await.unwrap().to_vec();
    assert_eq!((s, ct.as_str()), (200, "image/png"));
    assert_eq!(decode(&bytes).0, 256);
    let files = files_under(&hist, ".img");
    assert_eq!(files.len(), 1, "{files:?}");
    let on_disk = std::fs::read(hist.join("imagegen").join(format!("{id2}.img"))).unwrap();
    assert!(!on_disk.windows(4).any(|w| w == b"IHDR"), "the stored picture is encrypted");
    // the id is checked: no path tricks
    let (s, _) = r.get("/imagegen/gallery/image?id=../../key").await;
    assert_eq!(s, 404);
}

/// Fails with `BURITI_PLANT_IG4=16` (the cap is not enforced).
#[test]
fn the_cap_removes_the_oldest_pictures_first_and_keeps_the_recipes() {
    let dir = std::env::temp_dir().join(format!("buriti-gallery-test-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let h = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let g = super::gallery::Gallery::of(&h);
    let blob = vec![0xA5u8; 400 * 1024];
    let recipe = |n: u64| super::gallery::Recipe { id: format!("{n:016x}"), created: n, prompt: format!("p{n}"), negative: None, seed: n, steps: 1, guidance: 0.0, model: "m".into(), size: 256, engine: "t".into(), has_image: false, bytes: 0 };
    g.set_settings(Some(true), Some(1)).unwrap(); // 1 MB
    for n in 1..=4 {
        g.record(recipe(n), &blob).unwrap();
    }
    let m = g.load().unwrap();
    assert!(m.used_bytes() <= 1024 * 1024, "stored {} bytes over a cap of 1 MB", m.used_bytes());
    assert_eq!(m.items.len(), 4, "the recipes stay");
    let have: Vec<bool> = m.items.iter().map(|r| r.has_image).collect();
    assert_eq!(have, [false, false, true, true], "the oldest pictures went first");
    assert_eq!(m.trimmed, 2);
    assert!(g.image(&format!("{:016x}", 1)).is_err() && g.image(&format!("{:016x}", 4)).is_ok());
    assert_eq!(std::fs::read_dir(dir.join("history").join("imagegen")).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".img")).count(), 2, "the removed pictures are gone from the disk");
    // lowering the cap trims at once; the bad values are refused
    let m = g.set_settings(None, Some(1)).unwrap();
    assert_eq!(m.cap_mb, 1);
    assert!(g.set_settings(None, Some(0)).is_err() && g.set_settings(None, Some(super::gallery::CAP_MB_MAX + 1)).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cap_setting_is_checked_by_the_route() {
    let r = rig(0).await;
    for bad in [json!({ "cap_mb": 0 }), json!({ "cap_mb": 100001 }), json!({ "cap_mb": -3 })] {
        let (s, _) = r.post("/imagegen/gallery/settings", &bad).await;
        assert!(s == 400 || s == 422, "{bad}: {s}");
    }
    let (s, b) = r.post("/imagegen/gallery/settings", &json!({ "cap_mb": 123 })).await;
    assert_eq!(s, 200, "{b}");
    assert_eq!(r.getj("/imagegen/gallery").await["cap_mb"], 123);
}

/// Fails with `BURITI_PLANT_IG4=17` (delete does nothing).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delete_and_delete_all_remove_the_recipe_and_the_picture() {
    let r = rig(0).await;
    r.install(tiny());
    r.post("/imagegen/gallery/settings", &json!({ "keep_images": true })).await;
    for seed in [1, 2, 3] {
        draw(&r, json!({ "seed": seed, "steps": 1 })).await;
    }
    let g = r.getj("/imagegen/gallery").await;
    assert_eq!(g["items"].as_array().unwrap().len(), 3);
    let victim = g["items"][1]["id"].as_str().unwrap().to_string();
    let (s, b) = r.post("/imagegen/gallery/delete", &json!({ "id": victim })).await;
    assert_eq!((s, b.as_str()), (200, "{\"removed\":true}"));
    let g = r.getj("/imagegen/gallery").await;
    assert_eq!(g["items"].as_array().unwrap().len(), 2);
    assert!(g["items"].as_array().unwrap().iter().all(|i| i["id"] != victim.as_str()));
    assert_eq!(r.get(&format!("/imagegen/gallery/image?id={victim}")).await.0, 404);
    assert_eq!(files_under(&r.dir.join("history"), ".img").len(), 2);
    let (_, b) = r.post("/imagegen/gallery/delete", &json!({ "id": victim })).await;
    assert_eq!(b, "{\"removed\":false}");
    let (s, _) = r.post("/imagegen/gallery/delete", &json!({ "id": "../../x" })).await;
    assert_eq!(s, 400, "only ids of this list");
    let (s, b) = r.post("/imagegen/gallery/delete-all", &json!({})).await;
    assert_eq!((s, b.as_str()), (200, "{\"removed\":2}"));
    assert!(r.getj("/imagegen/gallery").await["items"].as_array().unwrap().is_empty());
    assert!(files_under(&r.dir.join("history"), ".img").is_empty());
    assert_eq!(r.getj("/imagegen/gallery").await["keep_images"], true, "the settings stay");
}

/// Fails with `BURITI_PLANT_HIST=1` (the rule of D233 planted in `lan.rs`: the network would see the owner's history).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_device_of_the_network_sees_only_its_own_list_and_notice() {
    let r = rig(0).await;
    r.install(tiny());
    r.post("/imagegen/gallery/settings", &json!({ "keep_images": true })).await;
    draw(&r, json!({ "seed": 11, "steps": 1, "prompt": "owner picture" })).await;
    let owner = r.getj("/imagegen/gallery").await;
    let id = owner["items"][0]["id"].as_str().unwrap().to_string();
    let (s, b) = as_remote(&r, "GET", "/imagegen/gallery", None).await;
    assert_eq!(s, 200);
    let g: Value = serde_json::from_str(&b).unwrap();
    assert!(g["items"].as_array().unwrap().is_empty(), "a device does not see the owner's list: {b}");
    assert_eq!(g["keep_images"], false, "nor the owner's settings");
    assert_eq!(as_remote(&r, "GET", &format!("/imagegen/gallery/image?id={id}"), None).await.0, 404, "nor the owner's pictures");
    assert_eq!(as_remote(&r, "POST", "/imagegen/gallery/delete", Some(json!({ "id": id }))).await.1, "{\"removed\":false}");
    assert_eq!(r.getj("/imagegen/gallery").await["items"].as_array().unwrap().len(), 1, "the device could not delete the owner's");
    // the device draws: its recipe goes to its own list only
    let (s, b) = as_remote(&r, "POST", "/imagegen/generate", Some(req(json!({ "seed": 12, "steps": 1, "prompt": "device picture" })))).await;
    assert_eq!(s, 200, "{b}");
    for _ in 0..200 {
        let (_, b) = as_remote(&r, "GET", "/imagegen/status", None).await;
        if serde_json::from_str::<Value>(&b).unwrap()["state"] == "done" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let (_, b) = as_remote(&r, "GET", "/imagegen/gallery", None).await;
    let g: Value = serde_json::from_str(&b).unwrap();
    assert_eq!((g["items"].as_array().unwrap().len(), g["items"][0]["prompt"].as_str()), (1, Some("device picture")));
    let owner = r.getj("/imagegen/gallery").await;
    assert_eq!(owner["items"].as_array().unwrap().len(), 1, "the owner does not see the device's recipe");
    assert_eq!(owner["items"][0]["prompt"], "owner picture");
    // the notice is per device
    as_remote(&r, "POST", "/imagegen/notice", Some(json!({}))).await;
    assert_eq!(r.getj("/imagegen/gallery").await["notice_ack"], false);
    let (_, b) = as_remote(&r, "GET", "/imagegen/gallery", None).await;
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["notice_ack"], true);
}

/// Fails with `BURITI_PLANT_IG4=21` (the state and the picture of another device's job are shown).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_device_cannot_see_stop_or_fetch_the_job_of_another_device() {
    let r = rig(200).await;
    r.install(tiny());
    let (s, b) = r.post("/imagegen/generate", &req(json!({ "steps": 3, "prompt": "owner only" }))).await;
    assert_eq!(s, 200, "{b}");
    let (_, b) = as_remote(&r, "GET", "/imagegen/status", None).await;
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["state"], "idle", "the device sees no job of the owner: {b}");
    assert_eq!(as_remote(&r, "POST", "/imagegen/stop", Some(json!({}))).await.1, "{\"stopping\":false}", "and cannot stop it");
    r.wait_state(&["done"], 20).await;
    assert_eq!(as_remote(&r, "GET", "/imagegen/result", None).await.0, 404, "nor take its picture");
    assert_eq!(r.png().await.0, 200);
    // the one-job rule is shared by everybody: a second device is told to wait, not given a second job
    let (s, _) = r.post("/imagegen/generate", &req(json!({ "steps": 3 }))).await;
    assert_eq!(s, 200);
    let (s, b) = as_remote(&r, "POST", "/imagegen/generate", Some(req(json!({ "steps": 1 })))).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_img_busy"), "{b}");
    r.post("/imagegen/stop", &json!({})).await;
    r.wait_state(&["stopped"], 5).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_notice_is_remembered_on_the_device() {
    let r = rig(0).await;
    assert_eq!(r.getj("/imagegen/gallery").await["notice_ack"], false);
    let (s, _) = r.post("/imagegen/notice", &json!({})).await;
    assert_eq!(s, 200);
    assert_eq!(r.getj("/imagegen/gallery").await["notice_ack"], true);
}
