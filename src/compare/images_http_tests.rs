//! The image comparison routes through a real HTTP server (axum on a free port, a temporary data folder with image models "installed" as
//! empty files, a FAKE image engine installed through `imagegen::tests::OVERRIDES`). ONE test function on purpose: the comparison in
//! progress is process-wide state. It checks the token, the owner-only rule, the list of models, every refusal (same model, unknown
//! model, blocked prompt, notice not read, size, steps, memory), one comparison to the end (same seed and size, the two pictures,
//! nothing stored), the busy rules in both directions with Create image (and the text comparison), the delete guard and the cancel.
//! Planted bugs: see the list at the top of `images_tests.rs`.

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

use super::images_tests::{rgb_for, FakeImg, SECRET};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    imagegen::{
        api::RAM_OVERRIDE,
        catalog::{self, ImgEntry, ImgFile},
        png, GenRequest, GenResult, ImageBackend, Progress,
    },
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

/// The fake engine with a switch: quick pictures, or pictures that take 3 s and obey the cancel flag.
struct Switch {
    fast: FakeImg,
    slow: FakeImg,
    slow_on: AtomicBool,
}

impl ImageBackend for Switch {
    fn generate(&self, p: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        if self.slow_on.load(Ordering::SeqCst) {
            self.slow.generate(p, req, cancel, progress)
        } else {
            self.fast.generate(p, req, cancel, progress)
        }
    }
}

static CMPB: ImgEntry = ImgEntry {
    id: "cmpimg-b",
    name: "Compare test B",
    family: "TEST",
    files: &[ImgFile { name: "model.safetensors", url: "https://huggingface.co/test/cmpimg-b/resolve/0000000000000000000000000000000000000000/model.safetensors", size: 10, sha256: "4444444444444444444444444444444444444444444444444444444444444444" }],
    license: "Test licence",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    min_ram_mb: 1000,
    default_steps: 1,
    max_steps: 4,
    default_size: 256,
    sizes: &[256, 128],
    guidance: 0.0,
    speed_note: "Test estimate.",
    experimental: true,
};

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    be: Arc<Switch>,
}

fn install(models: &Path, e: &ImgEntry) {
    let d = catalog::folder_of(models, e.id);
    std::fs::create_dir_all(&d).unwrap();
    for f in e.files {
        std::fs::write(d.join(f.name), b"x").unwrap();
    }
}

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-cmpimg-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    std::fs::create_dir_all(dir.join("history")).unwrap();
    {
        let mut extra = catalog::EXTRA.lock().unwrap();
        if !extra.iter().any(|e| e.id == CMPB.id) {
            extra.push(&CMPB);
        }
    }
    for e in [&catalog::TEST_ENTRY, &catalog::TEST_HUGE, &CMPB] {
        install(&dir.join("models"), e);
    }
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
    let be = Arc::new(Switch { fast: FakeImg { step_ms: 20, ..Default::default() }, slow: FakeImg { step_ms: 3000, ..Default::default() }, slow_on: AtomicBool::new(false) });
    let b: Arc<dyn ImageBackend> = be.clone();
    crate::imagegen::tests::OVERRIDES.lock().unwrap().push((port, Some(b)));
    // plenty of memory unless a test says otherwise: the verdict must not depend on the machine that runs the tests
    RAM_OVERRIDE.lock().unwrap().push((port, 64_000, Some(60_000)));
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, dir, be }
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

async fn picture(r: &Rig, side: u32) -> (u16, String, Vec<u8>) {
    let resp = client().get(format!("http://127.0.0.1:{}/api/compare/images/picture?side={side}", r.port)).header("X-Buriti-Token", "t").send().await.unwrap();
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
        let (code, v) = call(r, "GET", "/compare/images/run", None).await;
        assert_eq!(code, 200);
        if want.contains(&status_of(&v).as_str()) {
            return v;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the image comparison never reached {want:?}");
}

/// Waits until neither a comparison nor a Create image job holds the engine.
async fn wait_idle(r: &Rig) {
    for _ in 0..200 {
        let (_, v) = call(r, "GET", "/compare/images/models", None).await;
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
    let (code, v) = call(r, "POST", "/compare/images/run", Some(b.clone())).await;
    assert_eq!((code, code_in(&v).as_str()), (400, want), "{b}: {v}");
}

#[tokio::test]
async fn the_image_compare_routes_through_http() {
    let _serial = super::HTTP_SERIAL.lock().await;
    let r = rig().await;

    // token and Host
    let url = format!("http://127.0.0.1:{}/api/compare/images/models", r.port);
    assert_eq!(client().get(&url).send().await.unwrap().status().as_u16(), 401);
    assert_eq!(client().get(&url).header("X-Buriti-Token", "t").header("Host", "evil.example").send().await.unwrap().status().as_u16(), 401);

    // the installed image models (never a download), the limits, the notice not read yet
    let (code, v) = call(&r, "GET", "/compare/images/models", None).await;
    assert_eq!(code, 200, "{v}");
    let ids: Vec<&str> = v["models"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["test-tiny", "test-huge", "cmpimg-b"], "only the installed ones, never the whole catalog");
    assert_eq!(v["models"][0]["sizes"], json!([256, 384, 512]));
    assert_eq!(v["models"][2]["steps"], 1);
    assert_eq!((v["models"][0]["experimental"].clone(), v["models"][2]["experimental"].clone()), (json!(false), json!(true)), "the picker list carries the experimental flag");
    assert_eq!((v["ready"].clone(), v["running"].clone(), v["notice_ack"].clone()), (json!(true), json!(false), json!(false)));
    assert!(v["limits"]["prompt_max"].as_u64().unwrap() >= 1000 && v["limits"]["seed_max"].as_u64().unwrap() > 1 << 32);

    // owner only: a request with the header of the network gate is refused and nothing starts
    // (the last finished run of another test of this process may still be there: what counts is that it does not change)
    let (_, before) = call(&r, "GET", "/compare/images/run", None).await;
    for (m, p) in [("GET", "/compare/images/models"), ("GET", "/compare/images/run"), ("POST", "/compare/images/run"), ("POST", "/compare/images/run/cancel"), ("GET", "/compare/images/picture?side=0")] {
        let (code, v) = call_h(&r, m, p, Some(body("test-tiny", "cmpimg-b")), true).await;
        assert_eq!(code, 403, "{m} {p}: {v}");
        assert_eq!(code_in(&v), "err_cmp_img_owner", "{m} {p}");
    }
    let (_, v) = call(&r, "GET", "/compare/images/run", None).await;
    assert_eq!(v["run"]["run"], before["run"]["run"], "nothing was started by the refused calls: {v}");

    // refusals before anything runs
    refuse(&r, body("test-tiny", "test-tiny"), "err_cmp_img_same").await;
    refuse(&r, json!({ "model_a": "test-tiny", "model_b": "", "prompt": "a cat" }), "err_cmp_img_pick").await;
    refuse(&r, body("test-tiny", "sdxs-512"), "err_cmp_img_model").await; // in the catalog but not installed here
    refuse(&r, body("test-tiny", "../cmpimg-b"), "err_cmp_img_model").await;
    // the same blocklist and the same checks of Create image (before the notice: a blocked text is never about the notice)
    refuse(&r, json!({ "model_a": "test-tiny", "model_b": "cmpimg-b", "prompt": "csam" }), "err_img_blocked").await;
    refuse(&r, json!({ "model_a": "test-tiny", "model_b": "cmpimg-b", "prompt": "   " }), "err_img_prompt").await;
    refuse(&r, json!({ "model_a": "test-tiny", "model_b": "cmpimg-b", "prompt": "a cat", "seed": 18014398509481984u64 }), "err_img_param").await;
    // the acceptable-use notice must have been read on this device (the same flag as Create image)
    refuse(&r, body("test-tiny", "cmpimg-b"), "err_cmp_img_notice").await;
    let (code, _) = call(&r, "POST", "/imagegen/notice", None).await;
    assert_eq!(code, 200);
    let (_, v) = call(&r, "GET", "/compare/images/models", None).await;
    assert_eq!(v["notice_ack"], json!(true));
    // size and steps against BOTH models
    let mut b = body("test-tiny", "cmpimg-b");
    b["size"] = json!(999);
    refuse(&r, b.clone(), "err_cmp_img_size").await;
    b["size"] = json!(512); // test-tiny draws it, cmpimg-b does not
    refuse(&r, b.clone(), "err_cmp_img_size").await;
    let mut b = body("test-tiny", "cmpimg-b");
    b["steps_b"] = json!(9);
    refuse(&r, b, "err_cmp_img_steps").await;
    // memory: the model that does not fit is refused before anything runs (test-huge never fits, so nothing is unloaded for it)
    refuse(&r, body("test-tiny", "test-huge"), "err_cmp_img_ram").await;
    let (_, v) = call(&r, "GET", "/compare/images/run", None).await;
    assert_eq!(v["run"]["run"], before["run"]["run"], "a refused start leaves no comparison: {v}");
    assert!(r.be.fast.calls.lock().unwrap().is_empty(), "no refused request reached the engine");

    // one comparison to the end, same seed and size, the steps of each model
    let mut b = body("test-tiny", "cmpimg-b");
    b["seed"] = json!(42);
    b["steps_a"] = json!(2);
    let (code, v) = call(&r, "POST", "/compare/images/run", Some(b)).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["run"]["sides"].as_array().unwrap().len(), 2);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done", "{v}");
    for i in 0..2 {
        assert_eq!((v["run"]["sides"][i]["seed"].as_u64(), v["run"]["sides"][i]["size"].as_u64(), v["run"]["sides"][i]["status"].as_str()), (Some(42), Some(256), Some("done")), "{v}");
    }
    assert_eq!((v["run"]["sides"][0]["steps"].as_u64(), v["run"]["sides"][1]["steps"].as_u64()), (Some(2), Some(1)));
    assert_eq!(v["run"]["decoder"], "fast");
    assert!(v["run"]["sides"][0]["total_ms"].as_u64().unwrap() >= 20, "{v}");
    assert!(!v.to_string().contains(SECRET), "the prompt is not in the state");
    // the two pictures, each the picture of its own model
    let (c0, ct0, p0) = picture(&r, 0).await;
    let (c1, ct1, p1) = picture(&r, 1).await;
    assert_eq!((c0, ct0.as_str(), c1, ct1.as_str()), (200, "image/png", 200, "image/png"));
    assert_eq!(p0, png::encode(&rgb_for("test-tiny", 256), 256, 256, None).unwrap(), "side 0 is the picture of model A");
    assert_eq!(p1, png::encode(&rgb_for("cmpimg-b", 256), 256, 256, None).unwrap(), "side 1 is the picture of model B");
    for p in [&p0, &p1] {
        assert!(!p.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "the prompt is not written into the picture");
    }
    let (c, _, _) = picture(&r, 2).await;
    assert_eq!(c, 404);
    // NOTHING was stored: no recipe in the Create image list, no picture file anywhere in the data folder
    let (_, g) = call(&r, "GET", "/imagegen/gallery", None).await;
    assert_eq!(g["items"], json!([]), "no recipe was recorded: {g}");
    let mut files = vec![];
    files_under(&r.dir, &mut files);
    let pngs: Vec<_> = files.iter().filter(|f| f.extension().is_some_and(|e| e == "png")).collect();
    assert!(pngs.is_empty(), "no picture was written: {pngs:?}");
    for f in &files {
        let raw = std::fs::read(f).unwrap_or_default();
        assert!(!raw.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "the prompt is in {f:?}");
    }
    // no seed asked: one random seed, the same for both
    let (code, _) = call(&r, "POST", "/compare/images/run", Some(body("cmpimg-b", "test-tiny"))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    let (s0, s1) = (v["run"]["sides"][0]["seed"].as_u64().unwrap(), v["run"]["sides"][1]["seed"].as_u64().unwrap());
    assert_eq!(s0, s1);
    assert!(s0 < 1 << 53);
    assert_eq!(v["run"]["sides"][0]["model"], "cmpimg-b");

    // while a comparison runs: the second start, Create image, the text comparison and the delete of a model in use are refused
    r.be.slow_on.store(true, Ordering::SeqCst);
    let (code, _) = call(&r, "POST", "/compare/images/run", Some(body("test-tiny", "cmpimg-b"))).await;
    assert_eq!(code, 200);
    wait_for(&r, &["running"]).await;
    let (code, v) = call(&r, "POST", "/compare/images/run", Some(body("cmpimg-b", "test-tiny"))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_img_busy"));
    let (code, v) = call(&r, "POST", "/imagegen/generate", Some(json!({ "model": "test-tiny", "prompt": "a cat", "steps": 1 }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_img_busy"), "Create image waits for the comparison: {v}");
    let (code, v) = call(&r, "POST", "/compare/run", Some(json!({ "model_a": "a.gguf", "model_b": "b.gguf", "prompt": "hi" }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_busy"), "the text comparison waits too: {v}");
    let (code, v) = call(&r, "POST", "/imagegen/delete", Some(json!({ "id": "test-tiny" }))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_img_in_use"), "the model that is drawing cannot be deleted: {v}");
    assert!(catalog::is_installed(&r.dir.join("models"), &catalog::TEST_ENTRY));
    // cancel stops the picture in progress and the second one never starts
    let t0 = std::time::Instant::now();
    let (code, _) = call(&r, "POST", "/compare/images/run/cancel", None).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["cancelled", "done", "failed"]).await;
    assert_eq!(status_of(&v), "cancelled", "{v}");
    assert!(t0.elapsed() < Duration::from_secs(5), "the picture in progress was stopped");
    assert_eq!((v["run"]["sides"][0]["status"].as_str(), v["run"]["sides"][1]["status"].as_str()), (Some("cancelled"), Some("cancelled")));
    assert_eq!(picture(&r, 0).await.0, 404, "a cancelled picture is not kept");
    wait_idle(&r).await;

    // the other direction: a Create image job holds the engine, the comparison does not start
    let (code, v) = call(&r, "POST", "/imagegen/generate", Some(json!({ "model": "test-tiny", "prompt": "a cat", "steps": 1 }))).await;
    assert_eq!(code, 200, "{v}");
    let (code, v) = call(&r, "POST", "/compare/images/run", Some(body("test-tiny", "cmpimg-b"))).await;
    assert_eq!((code, code_in(&v).as_str()), (409, "err_cmp_img_busy"), "the comparison waits for Create image: {v}");
    let (code, _) = call(&r, "POST", "/imagegen/stop", None).await;
    assert_eq!(code, 200);
    for _ in 0..200 {
        let (_, s) = call(&r, "GET", "/imagegen/status", None).await;
        if s["state"] != "running" && s["state"] != "stopping" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    r.be.slow_on.store(false, Ordering::SeqCst);
    wait_idle(&r).await;
    // and a new comparison can start after all that
    let (code, _) = call(&r, "POST", "/compare/images/run", Some(body("test-tiny", "cmpimg-b"))).await;
    assert_eq!(code, 200);
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "done");

    let _ = std::fs::remove_dir_all(&r.dir);
}

/// A27-E7: memory is short (16 GB machine, 1.2 GB free) and the chat engine says "ready". The verdict of the models is "no_fit" now but
/// they would fit on a free machine, so the chat model is released, the start is accepted, the view says so and each picture is still
/// judged on its own. Planted (`BURITI_PLANT_A27_E7`): 8 = unloads even for a model that never fits, 11 = `can_free` is never true.
#[tokio::test]
async fn short_memory_releases_the_chat_model_and_says_so() {
    let _serial = super::HTTP_SERIAL.lock().await;
    let r = rig().await;
    let (_, v) = call(&r, "GET", "/compare/images/models", None).await;
    let of = |v: &Value, id: &str| v["models"].as_array().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap();
    assert_eq!(of(&v, "test-tiny")["can_free"], true, "{v}");
    assert_eq!(of(&v, "test-huge")["can_free"], false, "{v}");
    let (code, v) = call(&r, "POST", "/imagegen/notice", Some(json!({}))).await;
    assert_eq!(code, 200, "{v}");
    {
        let mut o = RAM_OVERRIDE.lock().unwrap();
        o.retain(|(p, _, _)| *p != r.port);
        o.push((r.port, 16_000, Some(1_200)));
    }
    refuse(&r, body("test-tiny", "test-huge"), "err_cmp_img_ram").await;
    let (code, v) = call(&r, "POST", "/compare/images/run", Some(body("test-tiny", "cmpimg-b"))).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["run"]["chat_unloaded"], true, "{v}");
    let v = wait_for(&r, &["done", "failed", "cancelled"]).await;
    assert_eq!(status_of(&v), "failed", "the fake engine frees no memory: {v}");
    assert_eq!(code_in(&v["run"]["sides"][0]["error"]), "err_cmp_img_ram", "{v}");
}
