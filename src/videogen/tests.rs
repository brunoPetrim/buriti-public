//! Tests of the video generation shell through REAL HTTP with the fake backend (no engine, no model): catalog and verdicts, the notice,
//! refusals, one job at a time (also against Create image), progress, cancel, the file and the writer, the list of clips and that
//! nothing is stored by default. `BURITI_PLANT_A23_VIDEO=<n>` plants a defect in the real code (see `videogen::plant`); the tests named in
//! the comments must fail with it. The shared `imagegen` test statics are reused for the image side of the busy test.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    api::RAM_OVERRIDE,
    catalog::{self, VidEntry},
    gallery::{Gallery, Recipe},
    FakeBackend, GenRequest, GenResult, Progress, StubOut, VideoBackend, VideoOut,
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

mod i2v;
mod small_size;

const TOKEN: &str = "tok-videogen-test";
const KEY: &str = "key-videogen-test";
const SECRET: &str = "SECRET-PROMPT-MARKER-4417";

pub(crate) static OVERRIDES: Mutex<Vec<(u16, Option<Arc<dyn VideoBackend>>)>> = Mutex::new(Vec::new());
pub(crate) static OUT_OVERRIDES: Mutex<Vec<(u16, Arc<dyn VideoOut>)>> = Mutex::new(Vec::new());

pub fn override_for(port: u16) -> Option<Option<Arc<dyn VideoBackend>>> {
    OVERRIDES.lock().unwrap().iter().rev().find(|(p, _)| *p == port).map(|(_, b)| b.clone())
}

pub fn out_override_for(port: u16) -> Option<Arc<dyn VideoOut>> {
    OUT_OVERRIDES.lock().unwrap().iter().rev().find(|(p, _)| *p == port).map(|(_, o)| o.clone())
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

/// The fake backend that counts calls and remembers the last request.
struct Counting {
    inner: FakeBackend,
    calls: AtomicUsize,
    last: Mutex<Option<GenRequest>>,
}

impl VideoBackend for Counting {
    fn generate(&self, model_path: &std::path::Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.last.lock().unwrap() = Some(req.clone());
        self.inner.generate(model_path, req, cancel, progress)
    }
}

/// A writer that records what it was given and returns a recognisable file.
struct Recording {
    seen: Mutex<Vec<(usize, u32, u32, u32, String)>>,
}

impl VideoOut for Recording {
    fn write(&self, frames: &[Vec<u8>], width: u32, height: u32, fps: u32, format: &str) -> Result<(Vec<u8>, &'static str), String> {
        self.seen.lock().unwrap().push((frames.len(), width, height, fps, format.to_string()));
        Ok((b"FAKE-MP4-FILE".to_vec(), "video/mp4"))
    }
}

struct Rig {
    port: u16,
    dir: PathBuf,
    models: PathBuf,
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

async fn rig_with(step_ms: u64, with_backend: bool) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-videogen-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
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
    let backend = Arc::new(Counting { inner: FakeBackend { step_ms }, calls: AtomicUsize::new(0), last: Mutex::new(None) });
    let b: Option<Arc<dyn VideoBackend>> = if with_backend { Some(backend.clone()) } else { None };
    OVERRIDES.lock().unwrap().push((port, b));
    RAM_OVERRIDE.lock().unwrap().push((port, 64_000, Some(60_000)));
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, models: dir.join("models"), dir, backend }
}

async fn rig(step_ms: u64) -> Rig {
    rig_with(step_ms, true).await
}

impl Rig {
    fn install(&self, e: &VidEntry) {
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
    async fn bytes(&self, path: &str) -> (u16, String, Vec<u8>) {
        let r = client().get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
        let ct = r.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        (r.status().as_u16(), ct, r.bytes().await.unwrap().to_vec())
    }
    async fn notice(&self) {
        let (s, b) = self.post("/videogen/notice", &json!({})).await;
        assert_eq!(s, 200, "{b}");
    }
    async fn wait_state(&self, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.getj("/videogen/job").await;
            if want.contains(&s["state"].as_str().unwrap_or("")) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "the job did not reach {want:?} in {secs} s; status: {s}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    async fn make(&self, extra: Value) -> Value {
        let (s, b) = self.post("/videogen/generate", &req(extra)).await;
        assert_eq!(s, 200, "{b}");
        self.wait_state(&["done"], 20).await
    }
}

fn code(body: &str) -> String {
    crate::errcode::code_of(body).unwrap_or_default()
}

fn tiny() -> &'static VidEntry {
    &catalog::TEST_ENTRY
}

fn req(extra: Value) -> Value {
    let mut b = json!({ "model": "test-vid", "prompt": "a small red house", "steps": 2, "size": "64x32", "frames": 9, "seed": 3 });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

// ------------------------------------------------------------------------------------------------ catalog

/// Fails with `=14` (an unconfirmed licence is downloadable).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_catalog_carries_the_video_fields_the_verdicts_and_keeps_unconfirmed_models_out() {
    let r = rig(0).await;
    let c = r.getj("/videogen/catalog").await;
    assert_eq!(c["ready"], true);
    let list = c["entries"].as_array().unwrap();
    let wan = list.iter().find(|e| e["id"] == "wan2.2-ti2v-5b").unwrap();
    assert_eq!((wan["frames_default"].as_u64(), wan["frames_max"].as_u64(), wan["fps"].as_u64(), wan["steps"].as_u64(), wan["max_steps"].as_u64()), (Some(9), Some(81), Some(24), Some(30), Some(50)));
    assert_eq!((wan["experimental"].clone(), wan["native"].clone(), wan["license"].as_str(), wan["format"].as_str(), wan["downloadable"].clone()), (json!(true), json!(true), Some("Apache License 2.0"), Some("webp"), json!(true)));
    assert_eq!(wan["guidance"].as_f64(), Some(5.0));
    let sizes: Vec<&str> = wan["sizes"].as_array().unwrap().iter().filter_map(|s| s.as_str()).collect();
    assert_eq!(sizes, ["480x256", "640x352", "832x480"]);
    assert_eq!(wan["size"].as_u64(), Some(3_433_116_000 + 3_655_145_312 + 1_409_400_960 + 4_548_313 + 11_357));
    assert!(wan["seconds_note"].as_str().unwrap().contains("4k+1"));
    // the time verdict is in the catalog, in words, BEFORE anything starts: since a76 a range from two measured runs, not a lower bound
    let t = &wan["time"];
    assert_eq!((t["size"].as_str(), t["frames"].as_u64(), t["steps"].as_u64(), t["lower_bound"].clone()), (Some("480x256"), Some(9), Some(30), json!(false)));
    assert!(t["total_s"].as_u64().unwrap() > 60);
    assert!(t["fast_total_s"].as_u64().unwrap() <= t["total_s"].as_u64().unwrap(), "{t}");
    assert!(code(t["words"].as_str().unwrap()).starts_with("err_vid_time_"), "{}", t["words"]);
    assert!(wan["fit"]["verdict"].is_string() && wan["fit"]["needed_mb"].as_u64().unwrap() > 3000);
    // data rows and the unconfirmed licence are listed but never downloadable
    for id in ["wan2.2-t2v-a14b", "mochi-1-preview", "test-vid-unconfirmed"] {
        let e = list.iter().find(|e| e["id"] == id).unwrap();
        assert_eq!(e["downloadable"], json!(false), "{id}");
    }
    assert_eq!(list.iter().find(|e| e["id"] == "mochi-1-preview").unwrap()["licence_confirmed"], json!(false));
    let huge = list.iter().find(|e| e["id"] == "test-vid-huge").unwrap();
    assert_eq!(huge["fit"]["verdict"], "no_fit");
    // only the real 5B has files among the real entries and every one of its hashes is a SHA-256
    for f in catalog::CATALOG.iter().flat_map(|e| e.files.iter()) {
        assert_eq!(f.sha256.len(), 64, "{}", f.name);
        assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{}", f.name);
        assert!(f.url.starts_with("https://"), "{}", f.url);
    }
}

#[test]
fn the_frame_rule_is_four_k_plus_one() {
    for ok in [1u32, 5, 9, 13, 17, 81] {
        assert!(catalog::frames_ok(ok, 4), "{ok}");
    }
    for no in [0u32, 2, 3, 4, 8, 10, 80, 82] {
        assert!(!catalog::frames_ok(no, 4), "{no}");
    }
    assert!(catalog::frames_ok(13, 6), "Mochi counts in sixes: 1 + 12");
    assert_eq!(catalog::parse_size("640x352"), Some((640, 352)));
    assert_eq!(catalog::parse_size("640"), None);
    assert_eq!(catalog::parse_size("0x5"), None);
    // every size of every real entry is a multiple of its token stride and every default is in the list
    for e in catalog::CATALOG {
        assert!(e.sizes.contains(&e.default_size), "{}", e.id);
        for s in e.sizes {
            let (w, h) = catalog::parse_size(s).unwrap();
            assert_eq!((w % e.arch.token_stride, h % e.arch.token_stride), (0, 0), "{}: {s}", e.id);
        }
        assert!(catalog::frames_ok(e.frames_default, e.arch.frames_per_latent) && catalog::frames_ok(e.frames_max, e.arch.frames_per_latent), "{}", e.id);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_build_without_the_engine_says_not_ready() {
    let r = rig_with(0, false).await;
    r.install(tiny());
    r.notice().await;
    assert_eq!(r.getj("/videogen/catalog").await["ready"], false);
    let (s, b) = r.post("/videogen/generate", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (503, "err_vid_not_ready"), "{b}");
    assert_eq!(r.getj("/videogen/job").await["state"], "idle");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_estimate_route_gives_the_verdicts_for_a_chosen_clip_and_refuses_what_generate_refuses() {
    let r = rig(0).await;
    let (s, b) = r.get("/videogen/estimate?model=wan2.2-ti2v-5b&size=640x352&frames=17&steps=30").await;
    assert_eq!(s, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!((v["time"]["tokens"].as_u64(), v["time"]["frames"].as_u64()), (Some(1100), Some(17)));
    let small = r.getj("/videogen/estimate?model=wan2.2-ti2v-5b&size=480x256&frames=9&steps=30").await;
    assert!(v["time"]["total_s"].as_u64() > small["time"]["total_s"].as_u64(), "a longer, larger clip takes longer");
    assert!(v["fit"]["needed_mb"].as_u64() >= small["fit"]["needed_mb"].as_u64());
    let (s, b) = r.get("/videogen/estimate?model=wan2.2-ti2v-5b&frames=10").await;
    assert_eq!((s, code(&b).as_str()), (400, "err_vid_param"), "{b}");
    let (s, b) = r.get("/videogen/estimate?model=nope").await;
    assert_eq!((s, code(&b).as_str()), (404, "err_vid_unknown"), "{b}");
}

// ------------------------------------------------------------------------------------------------ refusals

/// Fails with `=3` (no notice needed).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nothing_starts_before_the_notice_was_read_on_this_device() {
    let r = rig(0).await;
    r.install(tiny());
    let (s, b) = r.post("/videogen/generate", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (403, "err_vid_notice"), "{b}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    assert_eq!(r.getj("/videogen/catalog").await["notice_ack"], false);
    r.notice().await;
    assert_eq!(r.getj("/videogen/catalog").await["notice_ack"], true);
    assert_eq!(r.getj("/videogen/gallery").await["notice_ack"], true);
    r.make(json!({})).await;
}

/// Fails with `=1` (frames not 4k+1), `=2` (size unchecked), `=4` (blocklist ignored), `=13` (frames above the maximum), `=16` (steps above the maximum).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bad_requests_are_refused_with_a_coded_error_and_nothing_starts() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let cases: Vec<(Value, u16, &str)> = vec![
        (json!({ "model": "nope" }), 404, "err_vid_unknown"),
        (json!({ "model": "wan2.2-ti2v-5b" }), 404, "err_vid_not_installed"),
        (json!({ "frames": 10 }), 400, "err_vid_param"),
        (json!({ "frames": 0 }), 400, "err_vid_param"),
        (json!({ "frames": 21 }), 400, "err_vid_param"),
        (json!({ "size": "128x128" }), 400, "err_vid_param"),
        (json!({ "size": "banana" }), 400, "err_vid_param"),
        (json!({ "size": 5 }), 400, "err_vid_param"),
        (json!({ "steps": 7 }), 400, "err_vid_param"),
        (json!({ "steps": 0 }), 400, "err_vid_param"),
        (json!({ "guidance": 99 }), 400, "err_vid_param"),
        (json!({ "seed": u64::MAX }), 400, "err_vid_param"),
        (json!({ "image": "AAAA" }), 400, "err_vid_image"),
        (json!({ "image": 5 }), 400, "err_vid_image"),
        (json!({ "prompt": "" }), 400, "err_vid_prompt"),
        (json!({ "prompt": 5 }), 400, "err_vid_prompt"),
        (json!({ "prompt": "nude child" }), 400, "err_vid_blocked"),
    ];
    for (extra, status, want) in cases {
        let (s, b) = r.post("/videogen/generate", &req(extra.clone())).await;
        assert_eq!((s, code(&b).as_str()), (status, want), "{extra}: {b}");
    }
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0, "no refused request reached the engine");
    assert_eq!(r.getj("/videogen/job").await["state"], "idle");
    let log = r.get("/devlog").await.1;
    assert!(!log.contains("nude child"), "the blocked text is not logged");
}

/// Fails with `=9` (no memory check).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clip_that_does_not_fit_in_memory_is_refused_with_the_numbers() {
    let r = rig(0).await;
    r.install(&catalog::TEST_HUGE);
    r.notice().await;
    let (s, b) = r.post("/videogen/generate", &req(json!({ "model": "test-vid-huge" }))).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_vid_ram"), "{b}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn data_rows_and_unconfirmed_licences_cannot_be_installed() {
    let r = rig(0).await;
    for id in ["wan2.2-t2v-a14b", "mochi-1-preview", "test-vid-unconfirmed"] {
        let (s, b) = r.post("/videogen/install", &json!({ "id": id })).await;
        assert_eq!((s, code(&b).as_str()), (400, "err_vid_not_downloadable"), "{id}: {b}");
    }
    let (s, b) = r.post("/videogen/install", &json!({ "id": "nope" })).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_dl_plan"), "{b}");
    assert!(!catalog::folder_of(&r.models, "mochi-1-preview").exists());
}

// ------------------------------------------------------------------------------------------------ one job, progress, the file

/// Also fails with `=7` is covered in the gallery test; this one carries the writer, the request the engine saw and the progress.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_runs_reports_progress_and_hands_the_written_file_to_the_page() {
    let r = rig(40).await;
    r.install(tiny());
    r.notice().await;
    let rec = Arc::new(Recording { seen: Mutex::new(vec![]) });
    OUT_OVERRIDES.lock().unwrap().push((r.port, rec.clone()));
    let (s, b) = r.post("/videogen/generate", &req(json!({ "seed": 11, "guidance": 3.5 }))).await;
    assert_eq!(s, 200, "{b}");
    let first: Value = serde_json::from_str(&b).unwrap();
    assert_eq!((first["state"].as_str(), first["model"].as_str(), first["width"].as_u64(), first["height"].as_u64(), first["frames"].as_u64(), first["fps"].as_u64()), (Some("running"), Some("test-vid"), Some(64), Some(32), Some(9), Some(8)));
    let job_no = first["job"].as_u64().unwrap();
    let mut stages = std::collections::BTreeSet::new();
    let mut max_frac = 0.0f64;
    let done = loop {
        let s = r.getj("/videogen/job").await;
        stages.insert(s["stage"].as_str().unwrap_or("").to_string());
        max_frac = max_frac.max(s["fraction"].as_f64().unwrap_or(0.0));
        if s["state"] == "done" {
            break s;
        }
        assert!(s["state"] == "running", "{s}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert!(stages.contains("dit"), "the drawing stage was reported: {stages:?}");
    assert!(max_frac > 0.0 && max_frac <= 1.0);
    assert_eq!((done["has_result"].clone(), done["content_type"].as_str(), done["seed"].as_u64()), (json!(true), Some("video/mp4"), Some(11)));
    // what the engine was asked
    let last = r.backend.last.lock().unwrap().clone().unwrap();
    assert_eq!((last.width, last.height, last.frames, last.steps, last.seed, last.fps, last.shift), (64, 32, 9, 2, 11, 8, 5.0));
    assert_eq!(last.guidance, 3.5);
    assert!(last.first_frame.is_none());
    // what the writer was asked and what the page gets
    assert_eq!(rec.seen.lock().unwrap().clone(), vec![(9, 64, 32, 8, "mp4".to_string())]);
    let (s, ct, bytes) = r.bytes(&format!("/videogen/result?id={job_no}")).await;
    assert_eq!((s, ct.as_str(), bytes.as_slice()), (200, "video/mp4", &b"FAKE-MP4-FILE"[..]));
    let (s, _, bytes2) = r.bytes("/videogen/result").await;
    assert_eq!((s, bytes2), (200, bytes), "no id = the current job");
}

/// Fails with `=15` (the bytes are returned for any job id).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_result_of_another_job_number_is_not_given() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let done = r.make(json!({})).await;
    let no = done["job"].as_u64().unwrap();
    assert_eq!(r.bytes(&format!("/videogen/result?id={no}")).await.0, 200);
    let (s, _, _) = r.bytes(&format!("/videogen/result?id={}", no + 1000)).await;
    assert_eq!(s, 404);
    let (s, _, _) = r.bytes("/videogen/result?id=0123456789abcdef").await;
    assert_eq!(s, 404, "an item id that is not in the list");
    let (s, _, _) = r.bytes("/videogen/result?id=../../x").await;
    assert_eq!(s, 404);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_default_file_is_the_stand_in_container_with_every_frame() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    r.make(json!({})).await;
    let (s, ct, b) = r.bytes("/videogen/result").await;
    assert_eq!((s, ct.as_str()), (200, "application/x-buriti-frames"));
    assert_eq!(&b[..4], b"BVFR");
    let n = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap());
    assert_eq!((n(0), n(1), n(2), n(3)), (64, 32, 8, 9));
    assert_eq!(b.len(), 20 + 9 * 64 * 32 * 3);
    // the fake frames move: the bar is not at the same place in the first and the last frame
    let f = |i: usize| &b[20 + i * 64 * 32 * 3..20 + (i + 1) * 64 * 32 * 3];
    assert_ne!(f(0), f(8));
    let mut out = vec![];
    let (bytes, ct) = StubOut.write(&[vec![1, 2, 3]], 1, 1, 24, "mp4").map(|(b, c)| (b, c)).unwrap();
    out.extend(bytes);
    assert_eq!((ct, out.len()), ("application/x-buriti-frames", 23));
}

// ------------------------------------------------------------------------------------------------ busy and cancel

/// Fails with `=5` (two jobs at once) and `=17` (a running picture job is not asked about) and `=21` (Create image does not ask about a video).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_job_at_a_time_across_video_and_pictures() {
    let r = rig(250).await;
    r.install(tiny());
    r.notice().await;
    let (s, b) = r.post("/videogen/generate", &req(json!({}))).await;
    assert_eq!(s, 200, "{b}");
    // a second video
    let (s, b) = r.post("/videogen/generate", &req(json!({ "seed": 4 }))).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_vid_busy"), "{b}");
    // Create image while the video runs: the image engine answers busy too
    let ib: Arc<dyn crate::imagegen::ImageBackend> = Arc::new(crate::imagegen::FakeBackend { step_ms: 250 });
    crate::imagegen::tests::OVERRIDES.lock().unwrap().push((r.port, Some(ib)));
    crate::imagegen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 64_000, Some(60_000)));
    let ie = &crate::imagegen::catalog::TEST_ENTRY;
    let d = crate::imagegen::catalog::folder_of(&r.models, ie.id);
    std::fs::create_dir_all(&d).unwrap();
    for f in ie.files {
        std::fs::write(d.join(f.name), b"x").unwrap();
    }
    let img = json!({ "model": "test-tiny", "prompt": "a cat", "steps": 1, "size": "256x256" });
    let (s, b) = r.post("/imagegen/generate", &img).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_img_busy"), "{b}");
    r.wait_state(&["done"], 20).await;
    // now a picture runs and the video is refused
    let (s, b) = r.post("/imagegen/generate", &img).await;
    assert_eq!(s, 200, "{b}");
    let (s, b) = r.post("/videogen/generate", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_vid_busy"), "{b}");
    // when the picture is over a video can start again
    let t0 = Instant::now();
    loop {
        let (s, b) = r.post("/videogen/generate", &req(json!({ "steps": 1 }))).await;
        if s == 200 {
            break;
        }
        assert_eq!((s, code(&b).as_str()), (409, "err_vid_busy"));
        assert!(t0.elapsed() < Duration::from_secs(20));
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    r.wait_state(&["done"], 30).await;
}

/// Fails with `=6` (a cancel does nothing).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_stops_the_job_within_a_step_and_leaves_no_result() {
    let r = rig(300).await;
    r.install(tiny());
    r.notice().await;
    let (s, b) = r.post("/videogen/generate", &req(json!({ "steps": 6 }))).await;
    assert_eq!(s, 200, "{b}");
    r.wait_state(&["running"], 5).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let t0 = Instant::now();
    let (s, b) = r.post("/videogen/cancel", &json!({})).await;
    assert_eq!((s, b.contains("true")), (200, true), "{b}");
    let st = r.wait_state(&["stopped", "done", "failed"], 10).await;
    assert_eq!(st["state"], "stopped", "{st}");
    assert!(t0.elapsed() < Duration::from_millis(1500), "the cancel was honoured within a step, took {:?}", t0.elapsed());
    assert_eq!(st["has_result"], false);
    assert_eq!(r.bytes("/videogen/result").await.0, 404);
    // nothing running: a second cancel says so, and the recipe of a stopped job is not kept
    let (_, b) = r.post("/videogen/cancel", &json!({})).await;
    assert!(b.contains("false"), "{b}");
    assert_eq!(r.getj("/videogen/gallery").await["items"].as_array().unwrap().len(), 0);
    // and a new job can start
    r.make(json!({ "steps": 1 })).await;
}

/// Fails with `=10` (delete during generation).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_that_is_making_a_video_cannot_be_deleted_but_an_idle_one_can() {
    // the comparison test runs a comparison with this same catalog entry for a moment (`compare::video::uses_model` is process-wide)
    let _serial = crate::compare::HTTP_SERIAL.lock().await;
    let r = rig(200).await;
    r.install(tiny());
    r.notice().await;
    let (s, _) = r.post("/videogen/generate", &req(json!({ "steps": 3 }))).await;
    assert_eq!(s, 200);
    let (s, b) = r.post("/videogen/delete", &json!({ "id": "test-vid" })).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_vid_in_use"), "{b}");
    assert!(catalog::is_installed(&r.models, tiny()));
    r.wait_state(&["done"], 20).await;
    let (s, b) = r.post("/videogen/delete", &json!({ "id": "test-vid" })).await;
    assert_eq!(s, 200, "{b}");
    assert!(!catalog::folder_of(&r.models, "test-vid").exists());
    let (s, b) = r.post("/videogen/delete", &json!({ "id": "nope" })).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_dl_plan"), "{b}");
}

// ------------------------------------------------------------------------------------------------ the default negative prompt (a25)

/// Fails with `BURITI_PLANT_A25_NEGPROMPT=1` (no default) and `=2` (the recipe forgets the negative prompt).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_without_a_negative_prompt_gets_the_family_default_and_the_recipe_keeps_what_was_used() {
    assert_eq!(catalog::default_negative("Wan 2.2"), catalog::WAN_DEFAULT_NEGATIVE, "Wan has the official default");
    assert!(catalog::WAN_DEFAULT_NEGATIVE.starts_with("色调艳丽") && catalog::WAN_DEFAULT_NEGATIVE.ends_with("倒着走"));
    assert_eq!(catalog::default_negative("Mochi"), "", "other families have none");
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let cat = r.getj("/videogen/catalog").await;
    let row = cat["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-vid").unwrap().clone();
    assert_eq!(row["default_negative"].as_str(), Some(catalog::WAN_DEFAULT_NEGATIVE), "the page shows the default: {row}");
    r.make(json!({ "seed": 1 })).await; // no negative_prompt: the default
    r.make(json!({ "seed": 2, "negative_prompt": "blurry" })).await; // given: kept as is
    r.make(json!({ "seed": 3, "negative_prompt": "" })).await; // given and empty: none on purpose
    let g = r.getj("/videogen/gallery").await;
    let neg = |seed: u64| g["items"].as_array().unwrap().iter().find(|i| i["seed"].as_u64() == Some(seed)).unwrap()["negative"].as_str().map(str::to_string);
    assert_eq!(neg(1).as_deref(), Some(catalog::WAN_DEFAULT_NEGATIVE), "{g}");
    assert_eq!(neg(2).as_deref(), Some("blurry"));
    assert_eq!(neg(3), None, "an empty field means no negative prompt");
}

// ------------------------------------------------------------------------------------------------ the list of clips, nothing stored

fn tree(dir: &std::path::Path, out: &mut Vec<String>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            out.push(p.to_string_lossy().to_string());
            if p.is_dir() {
                tree(&p, out);
            }
        }
    }
}

/// Fails with `=7` (the recipe is not saved), `=11` (the clip is kept although the setting is off), `=8` (the prompt is logged).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_recipe_is_always_kept_and_the_clip_only_when_the_setting_is_on_and_the_prompt_is_never_logged() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let g = r.getj("/videogen/gallery").await;
    assert_eq!((g["keep_videos"].clone(), g["cap_mb"].as_u64(), g["items"].as_array().unwrap().len()), (json!(false), Some(1000), 0), "defaults: off, 1000 MB");
    r.make(json!({ "prompt": SECRET, "seed": 7, "negative_prompt": "blurry" })).await;
    let g = r.getj("/videogen/gallery").await;
    assert_eq!(g["items"].as_array().unwrap().len(), 1, "{g}");
    let it = &g["items"][0];
    assert_eq!((it["prompt"].as_str(), it["seed"].as_u64(), it["steps"].as_u64(), it["model"].as_str(), it["width"].as_u64(), it["height"].as_u64(), it["frames"].as_u64(), it["negative"].as_str()), (Some(SECRET), Some(7), Some(2), Some("test-vid"), Some(64), Some(32), Some(9), Some("blurry")));
    assert_eq!((it["has_video"].clone(), it["bytes"].as_u64(), it["engine"].as_str()), (json!(false), Some(0), Some(env!("CARGO_PKG_VERSION"))));
    let mut files = vec![];
    tree(&r.dir.join("history"), &mut files);
    assert!(files.iter().any(|f| f.contains("gallery.bin")), "{files:?}");
    assert!(files.iter().all(|f| !f.ends_with(".vid")), "no video file while the setting is off: {files:?}");
    let id = it["id"].as_str().unwrap().to_string();
    assert_eq!(r.bytes(&format!("/videogen/result?id={id}")).await.0, 404, "there is no video to give");
    let raw = std::fs::read(r.dir.join("history").join("videogen").join("gallery.bin")).unwrap();
    assert!(!raw.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "gallery.bin does not hold the prompt in plain text");
    let log = r.get("/devlog").await.1;
    assert!(log.contains("[videogen]"), "the job is logged with numbers only: {log}");
    assert!(!log.contains(SECRET), "the prompt must not reach the log");
    // switch it on: the next clip is kept, encrypted, and can be fetched by its item id
    let (s, b) = r.post("/videogen/gallery/settings", &json!({ "keep_videos": true })).await;
    assert_eq!(s, 200, "{b}");
    r.make(json!({ "seed": 8 })).await;
    let g = r.getj("/videogen/gallery").await;
    assert_eq!(g["items"].as_array().unwrap().len(), 2);
    let kept = &g["items"][0];
    assert_eq!((kept["has_video"].clone(), kept["seed"].as_u64()), (json!(true), Some(8)), "newest first");
    assert!(kept["bytes"].as_u64().unwrap() > 9 * 64 * 32 * 3);
    let kid = kept["id"].as_str().unwrap().to_string();
    let (s, ct, bytes) = r.bytes(&format!("/videogen/result?id={kid}")).await;
    assert_eq!((s, ct.as_str(), &bytes[..4]), (200, "application/x-buriti-frames", &b"BVFR"[..]));
    let mut files = vec![];
    tree(&r.dir.join("history"), &mut files);
    let vids: Vec<&String> = files.iter().filter(|f| f.ends_with(".vid")).collect();
    assert_eq!(vids.len(), 1);
    let enc = std::fs::read(vids[0]).unwrap();
    assert_ne!(&enc[16..20.min(enc.len())], b"BVFR", "the stored video is encrypted");
    // delete one item, then all
    let (s, b) = r.post("/videogen/gallery/delete", &json!({ "id": kid })).await;
    assert_eq!((s, b.contains("true")), (200, true), "{b}");
    let mut files = vec![];
    tree(&r.dir.join("history"), &mut files);
    assert!(files.iter().all(|f| !f.ends_with(".vid")), "the file of the deleted item is gone");
    assert_eq!(r.getj("/videogen/gallery").await["items"].as_array().unwrap().len(), 1);
    let (_, b) = r.post("/videogen/gallery/delete-all", &json!({})).await;
    assert!(b.contains('1'), "{b}");
    assert_eq!(r.getj("/videogen/gallery").await["items"].as_array().unwrap().len(), 0);
    let (s, b) = r.post("/videogen/gallery/settings", &json!({ "cap_mb": 0 })).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_vid_cap"), "{b}");
}

/// Fails with `=18` (the cap is not enforced) and `=19` (delete does nothing).
#[test]
fn the_disk_cap_removes_the_oldest_videos_first_and_keeps_the_recipes() {
    let dir = std::env::temp_dir().join(format!("buriti-videogen-cap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let h = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let g = Gallery::of(&h);
    g.set_settings(Some(true), Some(1)).unwrap();
    let recipe = |n: u64| Recipe { id: format!("{n:016x}"), created: n, prompt: "p".into(), negative: None, seed: n, steps: 1, guidance: 5.0, model: "m".into(), width: 64, height: 32, frames: 9, fps: 8, engine: "t".into(), has_video: false, bytes: 0, content_type: "video/mp4".into(), from_picture: false };
    let big = vec![7u8; 600 * 1024];
    for n in 1..=3u64 {
        assert!(g.record(recipe(n), &big).unwrap());
    }
    let m = g.load().unwrap();
    assert_eq!(m.items.len(), 3, "the recipes stay");
    let kept: Vec<bool> = m.items.iter().map(|r| r.has_video).collect();
    assert_eq!(kept, vec![false, false, true], "1 MB holds one 600 KB video: the oldest two were trimmed");
    assert_eq!(m.trimmed, 2);
    assert!(m.used_bytes() <= 1024 * 1024);
    // the stored video decrypts to what was written and carries its content type
    let (v, ct) = g.video(&format!("{:016x}", 3)).unwrap();
    assert_eq!((v, ct.as_str()), (big.clone(), "video/mp4"));
    assert!(g.video(&format!("{:016x}", 1)).is_err(), "a trimmed video is not there");
    assert!(g.video("../../etc/passwd").is_err());
    assert!(g.delete(&format!("{:016x}", 3)).unwrap());
    assert_eq!(g.load().unwrap().items.len(), 2);
    assert_eq!(g.delete_all().unwrap(), 2);
    assert!(g.load().unwrap().items.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_fake_frames_have_a_bar_that_moves_and_a_colour_from_the_seed() {
    let (a, b) = (super::fake_frame(32, 8, 1, 0, 5), super::fake_frame(32, 8, 1, 4, 5));
    assert_eq!((a.len(), b.len()), (32 * 8 * 3, 32 * 8 * 3));
    assert_ne!(a, b);
    assert_ne!(super::fake_frame(32, 8, 1, 0, 5), super::fake_frame(32, 8, 2, 0, 5));
    assert_eq!(&a[..3], &[255, 255, 255], "the bar starts at the left edge");
    assert_eq!(&b[(32 - 4) * 3..(32 - 4) * 3 + 3], &[255, 255, 255], "and ends at the right edge");
}
