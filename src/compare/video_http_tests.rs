//! The video comparison routes through a real HTTP server (axum on a free port, a temporary data folder, a FAKE host and a FAKE video
//! engine installed through `video::HOSTS`; nothing of `videogen` is used). ONE test function on purpose: the comparison in progress is
//! process-wide state. It checks the token, the owner-only rule, the list of models, every refusal (same model, unknown model, blocked
//! prompt, notice not read, size, seconds, steps, memory), the TIME verdict and the confirmation of a long run, one comparison to the end
//! (same seed and size, the two clips, nothing stored), the busy rules in both directions and the cancel.
//! Planted bugs: see the list at the top of `video_tests.rs`.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    video::{self, VidProgress, VidReq, VidOut, VideoEngine, HOSTS},
    video_tests::{bytes_for, info, x, y, FakeHost, FakeVid, SECRET},
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

struct Eng;

#[async_trait]
impl Engine for Eng {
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

/// The fake engine with a switch: quick clips, or clips that take 3 s and obey the cancel flag.
struct Switch {
    fast: FakeVid,
    slow: FakeVid,
    slow_on: AtomicBool,
}

impl VideoEngine for Switch {
    fn generate(&self, p: &Path, req: &VidReq, cancel: &AtomicBool, progress: &dyn Fn(VidProgress)) -> Result<VidOut, String> {
        if self.slow_on.load(Ordering::SeqCst) {
            self.slow.generate(p, req, cancel, progress)
        } else {
            self.fast.generate(p, req, cancel, progress)
        }
    }
}

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    be: Arc<Switch>,
    host: Arc<FakeHost>,
}

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-cmpvid-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Eng);
    let dl = crate::download::Downloads::new();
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
    let be = Arc::new(Switch { fast: FakeVid { step_ms: 20, ..Default::default() }, slow: FakeVid { step_ms: 3000, ..Default::default() }, slow_on: AtomicBool::new(false) });
    let e: Arc<dyn VideoEngine> = be.clone();
    let mut hugeinfo = info("vh", 8, 24, 48, &[(256, 160)], 1, 2);
    hugeinfo.fit = json!({ "verdict": "no_fit" });
    let host = Arc::new(FakeHost::new(vec![x(), y(), hugeinfo], Some(e)));
    host.notice.store(false, Ordering::SeqCst);
    host.no_fit.lock().unwrap().push("vh".into());
    let h: Arc<dyn video::VidHost> = host.clone();
    HOSTS.lock().unwrap().push((port, h));
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, dir, be, host }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap()
}

async fn call_h(r: &Rig, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
    let url = format!("http://127.0.0.1:{}/api{path}", r.port);
    let mut req = client().request(method.parse().unwrap(), url).header("X-Buriti-Token", "t");
    if remote {
        req = req.header("x-buriti-remote", "1");
    }
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.expect("request");
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    call_h(r, method, path, body, false).await
}

async fn clip(r: &Rig, side: &str) -> (u16, String, Vec<u8>) {
    let resp = client().get(format!("http://127.0.0.1:{}/api/compare/video/result?side={side}", r.port)).header("X-Buriti-Token", "t").send().await.unwrap();
    let ct = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    (resp.status().as_u16(), ct, resp.bytes().await.unwrap().to_vec())
}

fn code_in(v: &Value) -> String {
    v.get("code").and_then(Value::as_str).map(str::to_string).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_else(|| format!("not coded: {v}"))
}

fn status_of(v: &Value) -> String {
    v["run"]["status"].as_str().unwrap_or("none").to_string()
}

async fn wait_for(r: &Rig, want: &[&str]) -> Value {
    for _ in 0..200 {
        let (code, v) = call(r, "GET", "/compare/video/job", None).await;
        assert_eq!(code, 200);
        if want.contains(&status_of(&v).as_str()) {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the video comparison never reached {want:?}");
}

/// Waits until no comparison holds the engine.
async fn wait_idle(r: &Rig) {
    for _ in 0..200 {
        let (_, v) = call(r, "GET", "/compare/video/models", None).await;
        if v["running"] == json!(false) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the engine never became idle");
}

fn body(a: &str, b: &str) -> Value {
    json!({ "model_a": a, "model_b": b, "prompt": SECRET })
}

fn files_under(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                files_under(&p, out);
            } else {
                out.push(p);
            }
        }
    }
}

async fn refuse(r: &Rig, b: Value, want: &str) {
    let (code, v) = call(r, "POST", "/compare/video/run", Some(b.clone())).await;
    assert_eq!((code, code_in(&v).as_str()), (400, want), "{b}: {v}");
}

/// A POST that keeps the body as text (the codes of the Create routes are read with `errcode::code_of`).
async fn post_text(r: &Rig, path: &str, body: &Value) -> (u16, String) {
    let resp = client().post(format!("http://127.0.0.1:{}/api{path}", r.port)).header("X-Buriti-Token", "t").json(body).send().await.expect("request");
    (resp.status().as_u16(), resp.text().await.unwrap_or_default())
}

fn create_code(body: &str) -> String {
    crate::errcode::code_of(body).unwrap_or_else(|| format!("not coded: {body}"))
}

/// While a video comparison runs on this server, Create image and Create video answer busy at their own routes (not only
/// `blocks_others` says so). Fails with `BURITI_PLANT_A23_VIDEO=22` (video) and `=24` (image).
async fn create_routes_wait_for_the_comparison(r: &Rig) {
    // Create image: a fake engine and the test model installed, so only the hook can refuse
    let ib: Arc<dyn crate::imagegen::ImageBackend> = Arc::new(crate::imagegen::FakeBackend { step_ms: 5 });
    crate::imagegen::tests::OVERRIDES.lock().unwrap().push((r.port, Some(ib)));
    crate::imagegen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 64_000, Some(60_000)));
    let ie = &crate::imagegen::catalog::TEST_ENTRY;
    let d = crate::imagegen::catalog::folder_of(&r.dir.join("models"), ie.id);
    std::fs::create_dir_all(&d).unwrap();
    for f in ie.files {
        std::fs::write(d.join(f.name), b"x").unwrap();
    }
    let (s, b) = post_text(r, "/imagegen/generate", &json!({ "model": ie.id, "prompt": "a cat", "steps": 1, "size": "256x256" })).await;
    assert_eq!((s, create_code(&b).as_str()), (409, "err_img_busy"), "Create image waits for the video comparison: {b}");

    // Create video: the same, with its own notice read
    let vb: Arc<dyn crate::videogen::VideoBackend> = Arc::new(crate::videogen::FakeBackend { step_ms: 5 });
    crate::videogen::tests::OVERRIDES.lock().unwrap().push((r.port, Some(vb)));
    crate::videogen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 64_000, Some(60_000)));
    install_test_video(r);
    let (s, b) = post_text(r, "/videogen/notice", &json!({})).await;
    assert_eq!(s, 200, "{b}");
    let (s, b) = post_text(r, "/videogen/generate", &json!({ "model": crate::videogen::catalog::TEST_ENTRY.id, "prompt": "a small red house", "steps": 2, "size": "64x32", "frames": 9, "seed": 3 })).await;
    assert_eq!((s, create_code(&b).as_str()), (409, "err_vid_busy"), "Create video waits for the video comparison: {b}");
}

fn install_test_video(r: &Rig) {
    let e = &crate::videogen::catalog::TEST_ENTRY;
    let d = crate::videogen::catalog::folder_of(&r.dir.join("models"), e.id);
    std::fs::create_dir_all(&d).unwrap();
    for f in e.files {
        std::fs::write(d.join(f.name), b"x").unwrap();
    }
}

/// A model that a video comparison is using cannot be deleted; after it, it can. Fails with `BURITI_PLANT_A23_VIDEO=23`.
/// The videogen test that deletes the same catalog entry takes `HTTP_SERIAL` too.
async fn delete_waits_for_the_comparison(r: &Rig) {
    let id = crate::videogen::catalog::TEST_ENTRY.id;
    install_test_video(r);
    let e: Arc<dyn VideoEngine> = r.be.clone();
    let host: Arc<dyn video::VidHost> = Arc::new(FakeHost::new(vec![x(), info(id, 8, 24, 48, &[(256, 160)], 1, 2)], Some(e)));
    HOSTS.lock().unwrap().push((r.port, host)); // the latest entry of a port wins
    r.be.slow_on.store(true, Ordering::SeqCst);
    let mut b = body("vx", id);
    b["confirm_long"] = json!(true);
    let (code, v) = call(r, "POST", "/compare/video/run", Some(b)).await;
    assert_eq!(code, 200, "{v}");
    wait_for(r, &["running"]).await;
    let (s, t) = post_text(r, "/videogen/delete", &json!({ "id": id })).await;
    assert_eq!((s, create_code(&t).as_str()), (409, "err_vid_in_use"), "the comparison uses the model: {t}");
    assert!(crate::videogen::catalog::folder_of(&r.dir.join("models"), id).exists());
    let (code, _) = call(r, "POST", "/compare/video/cancel", None).await;
    assert_eq!(code, 200);
    wait_for(r, &["cancelled", "done", "failed"]).await;
    wait_idle(r).await;
    r.be.slow_on.store(false, Ordering::SeqCst);
    let (s, t) = post_text(r, "/videogen/delete", &json!({ "id": id })).await;
    assert_eq!(s, 200, "{t}");
    assert!(!crate::videogen::catalog::folder_of(&r.dir.join("models"), id).exists());
}

#[tokio::test]
async fn the_video_compare_routes_through_http() {
    let _serial = super::HTTP_SERIAL.lock().await;
    let r = rig().await;

    // token and Host
    let url = format!("http://127.0.0.1:{}/api/compare/video/models", r.port);
    assert_eq!(client().get(&url).send().await.unwrap().status().as_u16(), 401);
    assert_eq!(client().get(&url).header("X-Buriti-Token", "t").header("Host", "evil.example").send().await.unwrap().status().as_u16(), 401);

    // the installed video models, the limits, the notice not read yet
    let (code, v) = call(&r, "GET", "/compare/video/models", None).await;
    assert_eq!(code, 200, "{v}");
    let ids: Vec<&str> = v["models"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["vx", "vy", "vh"]);
    assert_eq!(v["models"][0]["sizes"], json!(["512x320", "256x160"]));
    assert_eq!((v["models"][0]["fps"].clone(), v["models"][1]["frames_max"].clone(), v["models"][1]["steps"].clone()), (json!(8), json!(64), json!(1)));
    assert_eq!(v["models"][2]["fit"]["verdict"], "no_fit");
    assert_eq!((v["ready"].clone(), v["running"].clone(), v["notice_ack"].clone()), (json!(true), json!(false), json!(false)));
    assert!(v["limits"]["prompt_max"].as_u64().unwrap() >= 1000 && v["limits"]["seed_max"].as_u64().unwrap() > 1 << 32 && v["limits"]["long_secs"] == 600);

    // owner only: a request with the header of the network gate is refused and nothing starts
    for (m, p) in [("GET", "/compare/video/models"), ("GET", "/compare/video/estimate?model_a=vx&model_b=vy"), ("GET", "/compare/video/job"), ("POST", "/compare/video/run"), ("POST", "/compare/video/cancel"), ("GET", "/compare/video/result?side=a")] {
        let (code, v) = call_h(&r, m, p, Some(body("vx", "vy")), true).await;
        assert_eq!(code, 403, "{m} {p}: {v}");
        assert_eq!(code_in(&v), "err_cmp_vid_owner", "{m} {p}");
    }
    let (_, v) = call(&r, "GET", "/compare/video/job", None).await;
    assert!(v["run"].is_null(), "nothing was started by the refused calls: {v}");

    // refusals before anything runs
    refuse(&r, body("vx", "vx"), "err_cmp_vid_same").await;
    refuse(&r, json!({ "model_a": "vx", "model_b": "", "prompt": "a cat" }), "err_cmp_vid_pick").await;
    refuse(&r, body("vx", "wan-not-installed"), "err_cmp_vid_model").await;
    refuse(&r, body("vx", "../vy"), "err_cmp_vid_model").await;
    // the same blocklist and the same checks of Create video (before the notice: a blocked text is never about the notice)
    refuse(&r, json!({ "model_a": "vx", "model_b": "vy", "prompt": "a FORBIDDEN thing" }), "err_img_blocked").await;
    refuse(&r, json!({ "model_a": "vx", "model_b": "vy", "prompt": "   " }), "err_img_prompt").await;
    refuse(&r, json!({ "model_a": "vx", "model_b": "vy", "prompt": "a cat", "seed": 18014398509481984u64 }), "err_vid_seed").await;
    // the acceptable-use notice must have been read on this device (the same flag as Create video)
    refuse(&r, body("vx", "vy"), "err_cmp_vid_notice").await;
    r.host.notice.store(true, Ordering::SeqCst);
    let (_, v) = call(&r, "GET", "/compare/video/models", None).await;
    assert_eq!(v["notice_ack"], json!(true));
    // size, seconds and steps against BOTH models
    let mut b = body("vx", "vy");
    b["size"] = json!("999x999");
    refuse(&r, b.clone(), "err_cmp_vid_size").await;
    b["size"] = json!("512x320"); // vx makes it, vy does not
    refuse(&r, b.clone(), "err_cmp_vid_size").await;
    b["size"] = json!("not a size");
    refuse(&r, b, "err_cmp_vid_size").await;
    let mut b = body("vx", "vy");
    b["seconds"] = json!(5.0); // vx makes 6 s, vy 4 s
    refuse(&r, b, "err_cmp_vid_seconds").await;
    let mut b = body("vx", "vy");
    b["steps_b"] = json!(9);
    refuse(&r, b, "err_cmp_vid_steps").await;
    // memory: the model that does not fit is refused before anything runs
    r.host.ram_asked.lock().unwrap().clear();
    refuse(&r, body("vx", "vh"), "err_cmp_vid_ram").await;
    assert!(r.host.ram_asked.lock().unwrap().contains(&"vh".to_string()), "the verdict was read");
    let (_, v) = call(&r, "GET", "/compare/video/job", None).await;
    assert!(v["run"].is_null(), "a refused start leaves no comparison: {v}");
    assert!(r.be.fast.calls.lock().unwrap().is_empty(), "no refused request reached the engine");

    // the TIME verdict is shown before the start; a run above about ten minutes needs the person's yes
    r.host.secs.lock().unwrap().push(("vx".into(), 90));
    r.host.secs.lock().unwrap().push(("vy".into(), 1200));
    let (code, v) = call(&r, "GET", "/compare/video/estimate?model_a=vx&model_b=vy&seconds=2&steps_a=3", None).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!((v["long"].clone(), v["size"].clone(), v["clip_seconds"].as_f64()), (json!(true), json!("256x160"), Some(2.0)));
    assert_eq!((v["sides"][0]["frames"].clone(), v["sides"][1]["frames"].clone(), v["sides"][0]["steps"].clone()), (json!(16), json!(32), json!(3)));
    assert_eq!((v["sides"][0]["seconds"].clone(), v["sides"][1]["seconds"].clone(), v["sides"][1]["verdict"].clone()), (json!(90), json!(1200), json!("long")));
    let (code, v) = call(&r, "GET", "/compare/video/estimate?model_a=vx&model_b=vx", None).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_cmp_vid_same"));
    let (code, v) = call(&r, "POST", "/compare/video/run", Some(body("vx", "vy"))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_vid_confirm"), "{v}");
    assert!(r.be.fast.calls.lock().unwrap().is_empty(), "an unconfirmed long run never reached the engine");
    let mut b = body("vx", "vy");
    b["confirm_long"] = json!(true);
    let (code, v) = call(&r, "POST", "/compare/video/run", Some(b)).await;
    assert_eq!(code, 200, "{v}");
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    // a short estimate (or none) starts without the question
    r.host.secs.lock().unwrap().clear();
    r.host.secs.lock().unwrap().push(("vy".into(), 600));
    r.be.fast.calls.lock().unwrap().clear();

    // one comparison to the end, same seed and size, the frames and steps of each model
    let mut b = body("vx", "vy");
    b["seed"] = json!(42);
    b["steps_a"] = json!(2);
    b["seconds"] = json!(2.0);
    let (code, v) = call(&r, "POST", "/compare/video/run", Some(b)).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["run"]["sides"].as_array().unwrap().len(), 2);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    for i in 0..2 {
        let s = &v["run"]["sides"][i];
        assert_eq!((s["seed"].as_u64(), s["width"].as_u64(), s["height"].as_u64(), s["status"].as_str()), (Some(42), Some(256), Some(160), Some("done")), "{v}");
    }
    assert_eq!((v["run"]["sides"][0]["steps"].as_u64(), v["run"]["sides"][1]["steps"].as_u64()), (Some(2), Some(1)));
    assert_eq!((v["run"]["sides"][0]["frames"].as_u64(), v["run"]["sides"][1]["frames"].as_u64()), (Some(16), Some(32)));
    assert_eq!(v["run"]["sides"][0]["mime"], "video/mp4");
    assert!(v["run"]["sides"][0]["total_ms"].as_u64().unwrap() >= 20, "{v}");
    assert!(!v.to_string().contains(SECRET), "the prompt is not in the state");
    // the two clips, each the clip of its own model
    let (c0, ct0, p0) = clip(&r, "a").await;
    let (c1, ct1, p1) = clip(&r, "b").await;
    assert_eq!((c0, ct0.as_str(), c1, ct1.as_str()), (200, "video/mp4", 200, "video/mp4"));
    let calls = r.be.fast.calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!((calls[0].0.as_str(), calls[1].0.as_str()), ("vx", "vy"));
    assert_eq!(p0, bytes_for("vx", &calls[0].1), "side a is the clip of model A");
    assert_eq!(p1, bytes_for("vy", &calls[1].1), "side b is the clip of model B");
    assert_eq!(clip(&r, "c").await.0, 404);
    // NOTHING was stored: no file of the clips anywhere in the data folder, the prompt nowhere
    let mut files = vec![];
    files_under(&r.dir, &mut files);
    for f in &files {
        let raw = std::fs::read(f).unwrap_or_default();
        assert!(!raw.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "the prompt is in {f:?}");
        assert!(!raw.windows(8).any(|w| w == b"FAKE-MP4"), "a clip was written to {f:?}");
    }
    // no seed asked: one random seed, the same for both
    let (code, _) = call(&r, "POST", "/compare/video/run", Some(body("vy", "vx"))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!((v["run"]["sides"][0]["seed"].as_u64(), v["run"]["sides"][1]["seed"].as_u64()), (Some(777), Some(777)));
    assert_eq!(v["run"]["sides"][0]["model"], "vy");

    // while a comparison runs: the second start, Create video (through `blocks_others`), the other comparisons and the delete of a model in use are refused
    r.be.slow_on.store(true, Ordering::SeqCst);
    let (code, _) = call(&r, "POST", "/compare/video/run", Some(body("vx", "vy"))).await;
    assert_eq!(code, 200);
    wait_for(&r, &["running"]).await;
    let (code, v) = call(&r, "POST", "/compare/video/run", Some(body("vy", "vx"))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_vid_busy"));
    assert!(video::blocks_others(r.port), "Create video asks this before it starts");
    assert!(!video::blocks_others(r.port.wrapping_add(1)), "the busy state is per server");
    assert!(video::uses_model("vx") && video::uses_model("vy") && !video::uses_model("vh"), "Models asks this before it deletes");
    let (code, v) = call(&r, "POST", "/compare/run", Some(json!({ "model_a": "a.gguf", "model_b": "b.gguf", "prompt": "hi" }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_busy"), "the text comparison waits too: {v}");
    let (code, v) = call(&r, "POST", "/compare/images/run", Some(json!({ "model_a": "x", "model_b": "y", "prompt": "hi" }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_img_busy"), "the image comparison waits too: {v}");
    create_routes_wait_for_the_comparison(&r).await;
    // cancel stops the clip in progress and the second one never starts
    let t0 = std::time::Instant::now();
    let (code, _) = call(&r, "POST", "/compare/video/cancel", None).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["cancelled", "done", "failed"]).await;
    assert_eq!(status_of(&v), "cancelled", "{v}");
    assert!(t0.elapsed() < Duration::from_secs(5), "the clip in progress was stopped");
    assert_eq!((v["run"]["sides"][0]["status"].as_str(), v["run"]["sides"][1]["status"].as_str()), (Some("cancelled"), Some("cancelled")));
    assert_eq!(clip(&r, "a").await.0, 404, "a cancelled clip is not kept");
    wait_idle(&r).await;
    assert!(!video::uses_model("vx"), "nothing runs: a model can be deleted");

    // the other direction: a Create video job holds the engine, the comparison does not start
    r.host.create_busy.store(true, Ordering::SeqCst);
    let (code, v) = call(&r, "POST", "/compare/video/run", Some(body("vx", "vy"))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_vid_busy"), "the comparison waits for Create video: {v}");
    r.host.create_busy.store(false, Ordering::SeqCst);
    r.be.slow_on.store(false, Ordering::SeqCst);
    wait_idle(&r).await;
    // and a new comparison can start after all that
    let (code, _) = call(&r, "POST", "/compare/video/run", Some(body("vx", "vy"))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done");

    delete_waits_for_the_comparison(&r).await;

    let _ = std::fs::remove_dir_all(&r.dir);
}
