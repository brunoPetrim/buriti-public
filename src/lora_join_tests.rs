//! The routes and the job of "Join into one file" over real HTTP: a tiny synthetic model in the models folder, adapters in the adapters
//! folder, and the real writer (`quantize::join`, in this process instead of the child: `Trainer::join` has it as the default). What the
//! joined numbers are is proved in `native/lora_join_tests.rs`.
//! Plants (`BURITI_PLANT_A70_JOIN=<n>`): 9 `a70_join_refuses_a_base_that_changed_...`, 10 `a70_join_and_training_refuse_each_other`,
//! 12 `a70_join_routes_are_owner_only`.

use std::time::Duration;

use tokio::sync::RwLock;

use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    lora_data::Example,
    lora_job::{tests::temp_home, Inspect, Params, RunEnd, RunSpec, Update},
    native::model::lora_tests::{base_weights, make_adapter, write_adapter, write_base, F32},
    server::{router, AppState, Engines},
};

const TOKEN: &str = "tok-lora-join";
const ONE: &str = "00000000000000a1";
const TWO: &str = "00000000000000b2";

struct Quiet;

#[async_trait::async_trait]
impl Engine for Quiet {
    fn name(&self) -> &'static str {
        "quiet"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, _r: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _r: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

/// Joins with the real writer, or (`slow`) behaves like a child that is stopped halfway: writes a partial file and waits for the cancel.
struct Joiner {
    slow: bool,
}

impl Trainer for Joiner {
    fn supports(&self, _m: &Path) -> Result<String, &'static str> {
        Ok("qwen2".into())
    }
    fn inspect(&self, _m: &Path, _d: &[Example], _p: &Params, _s: usize) -> Result<Inspect, String> {
        Err("not used".into())
    }
    fn run(&self, _s: &RunSpec, _c: &AtomicBool, _on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        Err("not used".into())
    }
    fn export_peft(&self, _a: &Path, _b: &Path) -> Result<Vec<u8>, String> {
        Err("not used".into())
    }
    fn compare(&self, _b: &Path, _a: &Path, _p: &str, _c: &AtomicBool) -> Result<(String, String), String> {
        Err("not used".into())
    }
    fn join(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(u64, u64)) -> Result<Report, String> {
        if !self.slow {
            return join::run(spec, cancel, on);
        }
        std::fs::write(crate::quantize::part_path(&spec.output), b"half").unwrap();
        on(1, 4);
        let t0 = Instant::now();
        while !cancel.load(Ordering::SeqCst) {
            assert!(t0.elapsed() < Duration::from_secs(60), "nobody cancelled");
            std::thread::sleep(Duration::from_millis(10));
        }
        Err("killed".into())
    }
}

struct Rig {
    port: u16,
    dir: PathBuf,
    state: Arc<AppState>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn put_adapter(home: &Path, id: &str, name: &str, base_name: &str, base_sha: &str) {
    let d = lora_job::adapters_dir(home).join(id);
    std::fs::create_dir_all(&d).unwrap();
    write_adapter(&make_adapter(2, 4.0, 5, 0.4, &[F32], false), "qwen2", &d.join("adapter.gguf"));
    std::fs::write(d.join("meta.json"), json!({ "id": id, "name": name, "base_name": base_name, "base_sha256": base_sha }).to_string()).unwrap();
}

async fn rig(slow: bool) -> Rig {
    let dir = temp_home("join");
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    std::fs::create_dir_all(&paths.history).unwrap();
    let (base, other) = (paths.models.join("base-qwen.gguf"), paths.models.join("other-qwen.gguf"));
    write_base(&base_weights("qwen2", 7), F32, "qwen2", &base);
    write_base(&base_weights("qwen2", 8), F32, "qwen2", &other);
    let sha = lora_job::sha256_file(&base, &AtomicBool::new(false)).unwrap();
    put_adapter(&dir, ONE, "My poems", "base-qwen.gguf", &sha);
    put_adapter(&dir, TWO, "Style", "base-qwen.gguf", &sha);
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Quiet);
    let settings = Settings { engine_kind: "native".into(), model_path: base.display().to_string(), processor: "cpu".into(), threads: 2, ..Settings::default() };
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: TOKEN.into(),
        api_key: RwLock::new("key-lora-join".into()),
        port,
    });
    lora_job::OVERRIDES.lock().unwrap().push((port, Arc::new(Joiner { slow })));
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, dir, state }
}

impl Rig {
    async fn send(&self, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
        let url = format!("http://127.0.0.1:{}/api/lora{path}", self.port);
        let c = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(120)).build().unwrap();
        let mut r = match &body {
            Some(b) => c.post(url).json(b),
            None => c.get(url),
        }
        .header("X-Buriti-Token", TOKEN);
        if remote {
            r = r.header("x-buriti-remote", "1");
        }
        let resp = r.send().await.expect("request");
        let code = resp.status().as_u16();
        let t = resp.text().await.unwrap();
        (code, serde_json::from_str(&t).unwrap_or(Value::String(t)))
    }
    async fn ok(&self, path: &str, body: Value) -> Value {
        let (c, v) = self.send(path, Some(body), false).await;
        assert_eq!(c, 200, "{path}: {v}");
        v
    }
    /// The code of a refusal of both the plan and the start.
    async fn refused(&self, body: Value) -> (u16, String) {
        let (c, v) = self.send("/join/plan", Some(body.clone()), false).await;
        let (c2, v2) = self.send("/join", Some(body), false).await;
        assert_eq!((c, &v["code"]), (c2, &v2["code"]), "the plan and the start disagree: {v} {v2}");
        assert!(v["error"].is_string(), "the shape of the errors: {v}");
        (c, v["code"].as_str().unwrap_or("").to_string())
    }
    async fn status(&self) -> Value {
        self.send("/join/status", None, false).await.1
    }
    async fn wait(&self) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.status().await;
            // the machine is given back a moment after the end is written
            if s["state"] != "running" && !lora_job::is_busy(self.port) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "the join did not end: {s}");
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }
    fn files(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.state.paths.models).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        v.sort();
        v
    }
}

fn one() -> Value {
    json!({ "adapters": [{ "id": ONE }] })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_routes_are_owner_only() {
    let r = rig(false).await;
    for (path, body) in [("/join/plan", Some(one())), ("/join", Some(one())), ("/join/status", None), ("/join/cancel", Some(json!({})))] {
        let (c, v) = r.send(path, body, true).await;
        assert_eq!((c, v["code"].as_str()), (403, Some("err_cmp_owner")), "{path}: {v}");
    }
    assert!(current(r.port).is_none());
    assert_eq!(r.files(), ["base-qwen.gguf", "other-qwen.gguf"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_plans_writes_and_lists_the_new_model() {
    let r = rig(false).await;
    assert_eq!(r.status().await["state"], "idle");
    let body = json!({ "adapters": [{ "id": ONE, "scale": 0.5 }, { "id": TWO }] });
    let p = r.ok("/join/plan", body.clone()).await;
    assert_eq!((p["output"].as_str(), p["base"].as_str(), p["type"].as_str()), (Some("base-qwen-joined-My-poems-and-1-more.gguf"), Some("base-qwen.gguf"), Some("same")), "{p}");
    assert_eq!((p["changed"].as_u64(), p["lossy"].as_bool()), (Some(14), Some(false)));
    assert!(p["need_bytes"].as_u64() > p["output_bytes"].as_u64() && p["licence"].is_object(), "{p}");
    assert_eq!(r.files().len(), 2, "a plan writes nothing");
    let s = r.ok("/join", body.clone()).await;
    assert_eq!(s["output"], p["output"]);
    let end = r.wait().await;
    assert_eq!(end["state"], "done", "{end}");
    assert_eq!(end["output_bytes"], p["output_bytes"], "the plan is exact");
    assert_eq!(end["done"], end["total"]);
    assert!(end["kept"].as_f64().unwrap() > 0.999 && end["warnings"].as_array().unwrap().is_empty(), "{end}");
    let out = r.state.paths.models.join(p["output"].as_str().unwrap());
    let j = join::joined(&out).expect("the file says it was joined");
    assert_eq!((j.adapters.as_str(), j.base.as_str()), ("My poems x0.5, Style", "base-qwen.gguf"));
    assert_eq!(Some(j.base_sha256), lora_job::sha256_file(&r.state.paths.models.join("base-qwen.gguf"), &AtomicBool::new(false)));
    // the list of models says what it is
    let shown = crate::download::quantize_job::joined_cached(&out).unwrap();
    assert_eq!((shown["adapters"].as_str(), shown["type"].as_str()), (Some("My poems x0.5, Style"), Some("same")), "{shown}");
    assert!(crate::download::quantize_job::joined_cached(&r.state.paths.models.join("base-qwen.gguf")).is_none());
    // a second join gets another name
    assert_eq!(r.ok("/join/plan", body).await["output"], "base-qwen-joined-My-poems-and-1-more-2.gguf");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_refuses_a_base_that_changed_and_says_when_the_person_chose_another() {
    let r = rig(false).await;
    // the record of the adapter names another file: the model was replaced since the training
    put_adapter(&r.dir, ONE, "My poems", "base-qwen.gguf", &"f".repeat(64));
    r.ok("/join", one()).await;
    let end = r.wait().await;
    assert_eq!(end["state"], "failed", "{end}");
    assert_eq!(crate::errcode::code_of(end["error"].as_str().unwrap()).as_deref(), Some("err_lora_join_base"));
    assert_eq!(r.files().len(), 2, "nothing was written: {:?}", r.files());
    // a base chosen by the person is used, and the result says that it is another one
    let v = r.ok("/join", json!({ "adapters": [{ "id": TWO }], "base": "other-qwen.gguf", "type": "F16" })).await;
    assert_eq!(v["output"], "other-qwen-joined-Style-F16.gguf");
    let end = r.wait().await;
    assert_eq!(end["state"], "done", "{end}");
    let w = end["warnings"].as_array().unwrap();
    assert!(w.iter().any(|x| crate::errcode::code_of(x.as_str().unwrap()).as_deref() == Some("warn_lora_join_other_base")), "{end}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_refusals_have_codes() {
    let r = rig(false).await;
    let file = lora_job::adapters_dir(&r.dir).join(ONE).join("adapter.gguf").display().to_string();
    for (body, status, code) in [
        (json!({}), 400, "err_lora_join_none"),
        (json!({ "adapters": [{ "id": "00000000000000ff" }] }), 404, "err_lora_adapter_missing"),
        (json!({ "adapters": [{ "id": "../x" }] }), 404, "err_lora_adapter_missing"),
        (json!({ "adapters": [{ "path": "relative.gguf" }] }), 400, "err_lora_path"),
        (json!({ "adapters": [{ "path": file }] }), 400, "err_lora_join_base_choose"),
        (json!({ "adapters": [{ "id": ONE }], "base": "missing.gguf" }), 404, "err_lora_model_missing"),
        (json!({ "adapters": [{ "id": ONE }], "base": "../base-qwen.gguf" }), 404, "err_lora_model_missing"),
        (json!({ "adapters": [{ "id": ONE }], "type": "Q2_K" }), 400, "err_lora_join_target"),
        (json!({ "adapters": [{ "id": ONE, "scale": 9.0 }] }), 400, "err_lora_join_scale"),
        (json!({ "adapters": [{ "id": ONE }], "imatrix": "none.imatrix.gguf" }), 400, "err_imatrix_missing"),
    ] {
        assert_eq!(r.refused(body.clone()).await, (status, code.to_string()), "{body}");
    }
    // a file of the person works when the model is given
    assert_eq!(r.ok("/join/plan", json!({ "adapters": [{ "path": file }], "base": "base-qwen.gguf" })).await["output"], "base-qwen-joined-adapter.gguf");
    // no room on the disk: the plan says it, the start refuses
    r.state.downloads.set_free_space_fn(Arc::new(|_| Some(1000)));
    let p = r.ok("/join/plan", one()).await;
    assert_eq!((p["fits"].as_bool(), p["free_bytes"].as_u64()), (Some(false), Some(1000)), "{p}");
    let (c, v) = r.send("/join", Some(one()), false).await;
    assert_eq!((c, v["code"].as_str()), (400, Some("err_quant_no_space")), "{v}");
    assert!(current(r.port).is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_cancel_deletes_the_partial_file() {
    let r = rig(true).await;
    r.ok("/join", one()).await;
    let t0 = Instant::now();
    while r.status().await["done"] != 1 {
        assert!(t0.elapsed() < Duration::from_secs(60), "no progress: {}", r.status().await);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(r.status().await["phase"], "joining");
    assert!(r.files().iter().any(|f| f.ends_with(".part")));
    // one at a time, and nothing else of the trainer beside it
    let (c, v) = r.send("/join", Some(one()), false).await;
    assert_eq!((c, v["code"].as_str()), (409, Some("err_lora_join_busy")), "{v}");
    assert!(lora_job::is_busy(r.port), "the server is busy for the chat, the pictures and the training");
    r.ok("/join/cancel", json!({})).await;
    let end = r.wait().await;
    assert_eq!((end["state"].as_str(), end.get("error")), (Some("cancelled"), None), "{end}");
    assert_eq!(r.files(), ["base-qwen.gguf", "other-qwen.gguf"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_and_training_refuse_each_other() {
    let r = rig(true).await;
    // a side-by-side answer (or a training) holds the machine: the request is refused before the files are read
    let guard = lora_job::begin_compare(r.port).unwrap();
    let (c, v) = r.send("/join", Some(json!({ "adapters": [] })), false).await;
    assert_eq!((c, v["code"].as_str()), (409, Some("err_lora_busy")), "{v}");
    drop(guard);
    // a join in progress refuses the training
    r.ok("/join", one()).await;
    assert_eq!(may_start(&r.state).unwrap_err().code, "err_lora_join_busy");
    stop(r.port);
    r.wait().await;
}
