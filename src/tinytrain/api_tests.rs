//! Tests of the job and the routes of "Train a tiny model from zero" (DS-8e) over real HTTP, with a FAKE runner (no child process, no
//! training): the owner-only rules, a whole run, pause and resume, stop, one training at a time, the refusals with their codes, the
//! folders (a new one per model, nothing left by a run that did not finish), the loss curve and "Show in folder".
//! Planted bugs (`BURITI_PLANT_A72_TS=<n>`, test builds only), each caught:
//!   1  a device of the network may use the routes            -> a72_ts_the_routes_need_the_token_and_are_owner_only
//!   2  two runs can start at the same time                   -> a72_ts_only_one_run_at_a_time
//!   3  another training is not looked at                     -> a72_ts_it_refuses_while_another_training_runs
//!   4  a pause throws the run away                           -> a72_ts_pause_keeps_the_run_and_resume_continues
//!   5  the curve keeps the points after the checkpoint       -> a72_ts_the_curve_goes_back_and_stays_small
//!   6  a stop leaves the folders behind                      -> a72_ts_stop_discards_everything
//!   7  the number of steps is not checked                    -> a72_ts_bad_requests_are_refused_with_codes
//!   8  a pause or a stop is never passed on                  -> a72_ts_pause_keeps_the_run_and_resume_continues, a72_ts_stop_discards_everything
//!   9  "Show in folder" takes any id as a folder name        -> a72_ts_show_in_folder_only_for_our_models
//!   10 the curve grows without a limit                       -> a72_ts_the_curve_goes_back_and_stays_small
//!   11 a file that is not plain text is accepted             -> a72_ts_bad_requests_are_refused_with_codes
//!   12 the other trainings are not told that this one runs   -> a72_ts_a_run_trains_and_leaves_one_model
//! The tests of what comes back after a restart of the program (round a74) are in `api_resume_tests.rs`, a child of this module.
//! The tests take the serial lock of the LoRA job tests (`lora_job::tests::temp_home`): the program runs one training at a time.
//! None of this ever ran (round a72: written and checked by reading).

use std::time::{Duration, Instant};

#[path = "api_resume_tests.rs"]
mod resume;

use async_trait::async_trait;
use tokio::sync::RwLock;

use super::super::run::{Done, StepInfo};
use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    lora_job,
    server::{router, AppState, Engines},
};

const TOKEN: &str = "tok-tinytrain";
const KEY: &str = "key-tinytrain";

// ------------------------------------------------------------------------------------------------ the fake runner

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// "trains": one line per step, a sample every 5 steps, a checkpoint at a cancel, a model file at the end
    Train,
    /// ends with an error text before the first step
    Fail,
    /// panics
    Panic,
    /// writes a checkpoint at step 5, then ends with an error at step 6 (the first session only)
    CrashAfterCheckpoint,
}

struct FakeRunner {
    mode: Mode,
    step_ms: AtomicU64,
    specs: Mutex<Vec<Spec>>,
}

impl FakeRunner {
    fn new(mode: Mode, step_ms: u64) -> Arc<FakeRunner> {
        Arc::new(FakeRunner { mode, step_ms: AtomicU64::new(step_ms), specs: Mutex::new(Vec::new()) })
    }
    fn count(&self) -> usize {
        self.specs.lock().unwrap().len()
    }
}

fn fake_loss(step: u64) -> f64 {
    6.0 / (1.0 + step as f64 * 0.1)
}

impl Runner for FakeRunner {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        self.specs.lock().unwrap().push(spec.clone());
        std::fs::create_dir_all(&spec.work).map_err(|e| e.to_string())?;
        let ckpt = checkpoint_path(&spec.work);
        let total = if spec.steps != 0 { spec.steps } else { spec.plan.steps };
        let mut step: u64 = if spec.resume {
            std::fs::read_to_string(&ckpt).map_err(|_| "there is no run to resume".to_string())?.trim().parse().map_err(|_| "the checkpoint is damaged".to_string())?
        } else {
            if ckpt.exists() {
                return Err("the folder already holds a run".to_string());
            }
            on(&Update::Phase { phase: "vocabulary", done: 5, total: 10 });
            on(&Update::Phase { phase: "tokenizing", done: 10, total: 10 });
            0
        };
        match self.mode {
            Mode::Fail => return Err("the fake text gives too few tokens".to_string()),
            Mode::Panic => panic!("a bug in the fake trainer"),
            _ => {}
        }
        on(&Update::Phase { phase: "training", done: 0, total: 0 });
        let mut heldout = None;
        while step < total {
            if cancel.load(Ordering::SeqCst) {
                std::fs::write(&ckpt, step.to_string()).map_err(|e| e.to_string())?;
                return Ok(RunEnd::Interrupted { step, reason: "cancelled" });
            }
            std::thread::sleep(Duration::from_millis(self.step_ms.load(Ordering::SeqCst)));
            step += 1;
            let loss = fake_loss(step);
            // like the driver: once computed, the held-out loss is repeated on every step
            if step >= 10 {
                heldout = Some(loss + 0.25);
            }
            on(&Update::Step(StepInfo { step, total, loss, heldout, lr: 1e-3, grad_norm: 1.0, tokens_per_s: 1000.0, eta_s: (total - step) as f64 * 0.01 }));
            if step % 5 == 0 {
                on(&Update::Sample { step, greedy: format!("greedy {step}"), sampled: format!("drawn {step}") });
            }
            if self.mode == Mode::CrashAfterCheckpoint && !spec.resume && step == 6 {
                std::fs::write(&ckpt, "5").map_err(|e| e.to_string())?;
                return Err("the fake child crashed".to_string());
            }
        }
        on(&Update::Phase { phase: "exporting", done: 0, total: 0 });
        std::fs::write(&spec.out, b"GGUF fake model").map_err(|e| e.to_string())?;
        Ok(RunEnd::Done(Done { steps: total, loss: fake_loss(total), heldout, out: spec.out.clone(), params: 355_904, bytes: 15, vocab: 700 }))
    }
}

// ------------------------------------------------------------------------------------------------ the rig

struct Rec;

#[async_trait]
impl Engine for Rec {
    fn name(&self) -> &'static str {
        "rec"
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

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    state: Arc<AppState>,
    runner: Arc<FakeRunner>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        TEST_FOREIGN.lock().unwrap_or_else(|e| e.into_inner()).retain(|p| *p != self.port);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(60)).build().unwrap()
}

async fn rig_with(mode: Mode, step_ms: u64) -> Rig {
    let dir = lora_job::tests::temp_home("tinytrain"); // takes the serial lock of the trainings for this test thread
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    std::fs::create_dir_all(&paths.history).unwrap();
    std::fs::create_dir_all(dir.join("texts")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Rec);
    let settings = Settings { engine_kind: "native".into(), processor: "cpu".into(), ..Settings::default() };
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: TOKEN.into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    let runner = FakeRunner::new(mode, step_ms);
    OVERRIDES.lock().unwrap().push((port, runner.clone()));
    forget_port(port);
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, dir, state, runner }
}

fn code(v: &Value) -> &str {
    v["code"].as_str().unwrap_or("")
}

impl Rig {
    async fn raw(&self, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Vec<u8>) {
        let url = format!("http://127.0.0.1:{}{path}", self.port);
        let mut r = if method == "GET" { client().get(url) } else { client().post(url) };
        r = r.header("X-Buriti-Token", TOKEN);
        if remote {
            r = r.header("x-buriti-remote", "1");
        }
        if let Some(b) = body {
            r = r.json(&b);
        }
        let resp = r.send().await.expect("request");
        let code = resp.status().as_u16();
        (code, resp.bytes().await.unwrap().to_vec())
    }
    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        let (c, b) = self.raw(method, &format!("/api/tinytrain{path}"), body, false).await;
        let t = String::from_utf8_lossy(&b).into_owned();
        (c, serde_json::from_str(&t).unwrap_or(Value::String(t)))
    }
    async fn status(&self) -> Value {
        let (c, v) = self.call("GET", "/status", None).await;
        assert_eq!(c, 200, "{v}");
        v
    }
    fn home(&self) -> &Path {
        &self.state.paths.home
    }
    /// A text file of `bytes` bytes in the folder of the test.
    fn text(&self, name: &str, bytes: usize) -> String {
        let p = self.dir.join("texts").join(name);
        let line = "Once upon a time there was a small model that read the same line again.\n";
        let mut s = String::new();
        while s.len() < bytes {
            s.push_str(line);
        }
        s.truncate(bytes);
        std::fs::write(&p, s).unwrap();
        p.display().to_string()
    }
    fn body(&self, file: &str, steps: u64) -> Value {
        json!({ "file": file, "size": "tiny", "steps": steps, "seed": 7 })
    }
    /// Waits until the run is in one of `want`. A run that ended in another way fails at once.
    async fn wait(&self, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.status().await;
            let now = s["run"]["status"].as_str().unwrap_or("").to_string();
            if want.contains(&now.as_str()) {
                return s;
            }
            assert!(!["done", "failed", "stopped", "paused"].contains(&now.as_str()), "the run ended as {now}, not as one of {want:?}: {s}");
            assert!(t0.elapsed() < Duration::from_secs(secs), "the run did not reach {want:?}: {s}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    async fn wait_step(&self, min: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.status().await;
            if s["run"]["step"].as_u64().unwrap_or(0) >= min {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "step {min} not reached: {s}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    fn folders(&self, of: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(of).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
        v.sort();
        v
    }
    fn model_folders(&self) -> Vec<String> {
        self.folders(&models_dir(self.home()))
    }
    fn work_folders(&self) -> Vec<String> {
        self.folders(&work_root(self.home()))
    }
}

// ------------------------------------------------------------------------------------------------ the routes

const ROUTES: [(&str, &str); 7] = [
    ("POST", "/api/tinytrain/start"),
    ("GET", "/api/tinytrain/status"),
    ("POST", "/api/tinytrain/pause"),
    ("POST", "/api/tinytrain/resume"),
    ("POST", "/api/tinytrain/stop"),
    ("GET", "/api/tinytrain/models"),
    ("POST", "/api/tinytrain/reveal"),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_the_routes_need_the_token_and_are_owner_only() {
    let r = rig_with(Mode::Train, 1).await;
    let file = r.text("a.txt", 4000);
    for (m, p) in ROUTES {
        let url = format!("http://127.0.0.1:{}{p}", r.port);
        let no_token = if m == "GET" { client().get(&url) } else { client().post(&url).json(&json!({})) };
        assert_eq!(no_token.send().await.unwrap().status().as_u16(), 401, "{p}: no token");
        let (c, b) = r.raw(m, p, if m == "GET" { None } else { Some(r.body(&file, 5)) }, true).await;
        let text = String::from_utf8_lossy(&b).into_owned();
        assert_eq!(c, 403, "{m} {p} must be owner only: {text}");
        assert!(text.contains("err_tt_owner"), "{text}");
        // the table of the network gate (ROUTE_CLASSES) has the row
        assert_eq!(crate::lan::route_row(p), Some(crate::lan::RouteClass::Manage), "{p}");
    }
    assert!(!is_running_on(r.port) && r.runner.count() == 0 && r.model_folders().is_empty(), "nothing started");
    assert_eq!(crate::lan::route_row("/api/tinytrainx"), None, "a prefix must end at a path boundary");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_the_status_has_the_sizes_with_their_estimates() {
    let r = rig_with(Mode::Train, 1).await;
    let s = r.status().await;
    assert!(s["run"].is_null());
    assert_eq!(s["models"], json!([]));
    assert_eq!(s["limits"]["steps"], json!([1, MAX_STEPS]));
    let cores = s["cores"].as_u64().unwrap() as usize;
    assert!(cores >= 1);
    let sizes = s["sizes"].as_array().unwrap();
    assert_eq!(sizes.iter().map(|z| z["id"].as_str().unwrap()).collect::<Vec<_>>(), SIZES.to_vec());
    for z in sizes {
        let p = Plan::by_name(z["id"].as_str().unwrap()).unwrap();
        assert_eq!(z["steps"].as_u64(), Some(p.steps));
        assert_eq!(z["params"].as_u64(), Some(Layout::new(&p.model).n_params as u64));
        // the estimate is the arithmetic of the driver, for one step on this computer
        let (got, want) = (z["seconds_per_step"].as_f64().unwrap(), estimate_seconds(&p, 1, cores));
        assert!(want > 0.0 && (got - want).abs() <= want * 1e-12, "{got} is not {want}");
        assert_eq!(z["memory_bytes"].as_u64(), Some(estimate_memory(&p.model, p.grad_slots)));
        assert_eq!((z["batch"].as_u64(), z["seq"].as_u64(), z["vocab"].as_u64()), (Some(p.batch as u64), Some(p.seq() as u64), Some(p.vocab_size as u64)));
        assert_eq!(z["min_bytes"].as_u64(), Some((p.batch * p.seq() + 1) as u64));
    }
    assert!(sizes[0]["params"].as_u64() < sizes[1]["params"].as_u64(), "smallest first");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_a_run_trains_and_leaves_one_model() {
    let r = rig_with(Mode::Train, 10).await;
    let file = r.text("stories.txt", 4000);
    let (c, first) = r.call("POST", "/start", Some(r.body(&file, 30))).await;
    assert_eq!(c, 200, "{first}");
    assert_eq!((first["run"]["status"].as_str(), first["run"]["steps"].as_u64(), first["run"]["size"].as_str(), first["run"]["seed"].as_u64()), (Some("starting"), Some(30), Some("tiny"), Some(7)));
    // while it runs the other trainings are told to wait (the LoRA trainer and GRPO ask `lora_train_api::other_busy`)
    r.wait_step(2).await;
    assert!(is_running_on(r.port), "the run does not count as running");
    assert!(crate::lora_train_api::other_busy(r.port), "the LoRA trainer would start next to this run");
    r.runner.step_ms.store(0, Ordering::SeqCst);
    let done = r.wait(&["done"], 30).await;
    let run = &done["run"];
    assert_eq!((run["step"].as_u64(), run["steps"].as_u64(), run["phase"].as_str()), (Some(30), Some(30), Some("exporting")));
    let curve: Vec<(u64, f64)> = run["curve"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap(), p[1].as_f64().unwrap())).collect();
    assert_eq!(curve.iter().map(|p| p.0).collect::<Vec<_>>(), (1..=30).collect::<Vec<u64>>(), "one point per step");
    assert!(curve[0].1 > curve[29].1 && (curve[29].1 - fake_loss(30)).abs() < 1e-12);
    assert_eq!(run["loss"].as_f64(), Some(fake_loss(30)));
    // the driver repeats its held-out loss on every step: a point only where it was computed (here: the last step; the size evaluates every 100)
    assert_eq!(run["heldout_curve"], json!([[30, fake_loss(30) + 0.25]]));
    assert_eq!(run["heldout"].as_f64(), Some(fake_loss(30) + 0.25));
    let samples = run["samples"].as_array().unwrap();
    assert_eq!(samples.iter().map(|s| s["step"].as_u64().unwrap()).collect::<Vec<_>>(), vec![5, 10, 15, 20, 25, 30]);
    assert_eq!((samples[5]["greedy"].as_str(), samples[5]["sampled"].as_str()), (Some("greedy 30"), Some("drawn 30")));
    assert!(run["wanted"].is_null() && run["error"].is_null() && run["eta_s"].is_null());
    assert_eq!((run["params"].as_u64(), run["vocab"].as_u64(), run["bytes"].as_u64()), (Some(355_904), Some(700), Some(15)));
    assert!(!is_running_on(r.port));
    // the model: a new folder with the file and its description; the folder of the run is gone
    let id = run["model_id"].as_str().unwrap().to_string();
    assert_eq!(r.model_folders(), vec![id.clone()]);
    let file1 = models_dir(r.home()).join(&id).join("tinytrain-tiny.gguf");
    assert_eq!(std::fs::read(&file1).unwrap(), b"GGUF fake model");
    assert!(r.work_folders().is_empty(), "the folder of the run is removed");
    let listed = done["models"].as_array().unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!((listed[0]["id"].as_str(), listed[0]["size"].as_str(), listed[0]["steps"].as_u64(), listed[0]["text"].as_str(), listed[0]["file"].as_str()), (Some(id.as_str()), Some("tiny"), Some(30), Some("stories.txt"), Some("tinytrain-tiny.gguf")));
    assert!(listed[0]["created"].as_u64().unwrap() > 0);
    let home_text = r.home().display().to_string();
    assert!(!done["models"].to_string().contains(&home_text.replace('\\', "\\\\")) && !done["models"].to_string().contains(&home_text), "the list names no path");
    // what the child was given
    let spec = r.runner.specs.lock().unwrap()[0].clone();
    assert_eq!(spec.text, std::path::PathBuf::from(&file));
    assert_eq!((spec.plan.name.as_str(), spec.steps, spec.seed, spec.resume, spec.f16, spec.min_free_mb), ("tiny", 30, 7, false, false, MIN_FREE_MB));
    assert_eq!(spec.out, file1);
    assert_eq!(spec.work, work_root(r.home()).join(&id));
    // "Show in folder": the page names the id, the program finds the file
    let (c, v) = r.call("POST", "/reveal", Some(json!({ "id": id }))).await;
    assert_eq!(c, 200, "{v}");
    assert!(crate::recipes::REVEALED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|f| Path::new(f) == file1));
    // a second run makes ANOTHER model; the first one is untouched
    let (c, second) = r.call("POST", "/start", Some(r.body(&file, 5))).await;
    assert_eq!(c, 200, "{second}");
    let done2 = r.wait(&["done"], 30).await;
    let id2 = done2["run"]["model_id"].as_str().unwrap().to_string();
    assert_ne!(id, id2);
    assert_eq!(r.model_folders().len(), 2);
    assert_eq!(done2["models"].as_array().unwrap().len(), 2);
    assert_eq!(std::fs::read(&file1).unwrap(), b"GGUF fake model", "the first model was touched");
    let (c, list) = r.call("GET", "/models", None).await;
    assert_eq!((c, list["models"].as_array().map(|a| a.len())), (200, Some(2)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_only_one_run_at_a_time() {
    let r = rig_with(Mode::Train, 10).await;
    let file = r.text("a.txt", 4000);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 500))).await;
    assert_eq!(c, 200, "{v}");
    r.wait_step(1).await;
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 5))).await;
    assert_eq!((c, code(&v)), (409, "err_tt_busy"), "{v}");
    assert_eq!(r.runner.count(), 1, "a second child was started");
    assert_eq!(r.model_folders().len(), 1, "the refused start left a folder");
    let (c, _) = r.call("POST", "/stop", None).await;
    assert_eq!(c, 200);
    r.wait(&["stopped"], 20).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_it_refuses_while_another_training_runs() {
    let r = rig_with(Mode::Train, 5).await;
    let file = r.text("a.txt", 4000);
    TEST_FOREIGN.lock().unwrap().push(r.port);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 5))).await;
    assert_eq!((c, code(&v)), (409, "err_tt_busy_other"), "{v}");
    assert!(r.runner.count() == 0 && r.model_folders().is_empty() && r.status().await["run"].is_null(), "nothing started");
    // a paused run does not come back while the other training goes on
    TEST_FOREIGN.lock().unwrap().retain(|p| *p != r.port);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 500))).await;
    assert_eq!(c, 200, "{v}");
    r.wait_step(2).await;
    r.call("POST", "/pause", None).await;
    r.wait(&["paused"], 20).await;
    TEST_FOREIGN.lock().unwrap().push(r.port);
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!((c, code(&v)), (409, "err_tt_busy_other"), "{v}");
    assert_eq!((r.runner.count(), r.status().await["run"]["status"].as_str().map(str::to_string)), (1, Some("paused".to_string())));
    TEST_FOREIGN.lock().unwrap().retain(|p| *p != r.port);
    r.call("POST", "/stop", None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_pause_keeps_the_run_and_resume_continues() {
    let r = rig_with(Mode::Train, 10).await;
    let file = r.text("a.txt", 4000);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 300))).await;
    assert_eq!(c, 200, "{v}");
    r.wait_step(4).await;
    let (c, v) = r.call("POST", "/pause", None).await;
    assert_eq!(c, 200, "{v}");
    assert!(["pause", ""].contains(&v["run"]["wanted"].as_str().unwrap_or("")), "{v}");
    let paused = r.wait(&["paused"], 20).await;
    let at = paused["run"]["step"].as_u64().unwrap();
    assert!((4..300).contains(&at), "paused at {at}");
    assert_eq!((paused["run"]["paused_for"].as_str(), paused["run"]["can_resume"].as_bool()), (Some("user"), Some(true)));
    assert!(paused["run"]["wanted"].is_null() && paused["run"]["eta_s"].is_null());
    assert_eq!(paused["run"]["curve"].as_array().unwrap().len() as u64, at);
    // the run is kept on disk and holds nothing else: the other trainings may start
    let id = r.model_folders()[0].clone();
    let work = work_root(r.home()).join(&id);
    assert_eq!(std::fs::read_to_string(checkpoint_path(&work)).unwrap(), at.to_string());
    assert!(!is_running_on(r.port), "a paused run counts as running");
    assert!(paused["models"].as_array().unwrap().is_empty(), "an unfinished run is not a model");
    // a second pause and a pause of a paused run change nothing
    let (c, v) = r.call("POST", "/pause", None).await;
    assert_eq!((c, v["run"]["status"].as_str()), (200, Some("paused")));
    // resume: a new session of the child on the same folder, from the checkpoint
    r.runner.step_ms.store(0, Ordering::SeqCst);
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!(c, 200, "{v}");
    assert!(is_active(v["run"]["status"].as_str().unwrap()), "{v}");
    let done = r.wait(&["done"], 30).await;
    let specs = r.runner.specs.lock().unwrap().clone();
    assert_eq!(specs.len(), 2);
    assert!(!specs[0].resume && specs[1].resume, "the second session continues the checkpoint");
    assert_eq!((&specs[0].work, &specs[0].out, specs[0].steps, specs[0].seed, &specs[0].text), (&specs[1].work, &specs[1].out, specs[1].steps, specs[1].seed, &specs[1].text));
    let steps: Vec<u64> = done["run"]["curve"].as_array().unwrap().iter().map(|p| p[0].as_u64().unwrap()).collect();
    assert_eq!(steps, (1..=300).collect::<Vec<u64>>(), "the curve of the two sessions is one curve, no step twice");
    assert_eq!(done["run"]["model_id"].as_str(), Some(id.as_str()));
    assert!(models_dir(r.home()).join(&id).join("tinytrain-tiny.gguf").is_file() && r.work_folders().is_empty());
    // nothing to resume any more
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!((c, code(&v)), (400, "err_tt_nothing"), "{v}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_stop_discards_everything() {
    let r = rig_with(Mode::Train, 10).await;
    let file = r.text("a.txt", 4000);
    // while it runs
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 500))).await;
    assert_eq!(c, 200, "{v}");
    r.wait_step(3).await;
    assert_eq!((r.model_folders().len(), r.work_folders().len()), (1, 1));
    let (c, v) = r.call("POST", "/stop", None).await;
    assert_eq!(c, 200, "{v}");
    let stopped = r.wait(&["stopped"], 20).await;
    assert_eq!(stopped["run"]["can_resume"].as_bool(), Some(false));
    assert!(r.model_folders().is_empty() && r.work_folders().is_empty(), "a stopped run left {:?} {:?}", r.model_folders(), r.work_folders());
    assert!(stopped["models"].as_array().unwrap().is_empty() && !is_running_on(r.port));
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!((c, code(&v)), (400, "err_tt_nothing"), "{v}");
    // while it is paused: at once
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 500))).await;
    assert_eq!(c, 200, "{v}");
    r.wait_step(2).await;
    r.call("POST", "/pause", None).await;
    r.wait(&["paused"], 20).await;
    assert_eq!((r.model_folders().len(), r.work_folders().len()), (1, 1));
    let (c, v) = r.call("POST", "/stop", None).await;
    assert_eq!((c, v["run"]["status"].as_str()), (200, Some("stopped")), "{v}");
    assert!(r.model_folders().is_empty() && r.work_folders().is_empty(), "a discarded run left {:?} {:?}", r.model_folders(), r.work_folders());
    // a pause, then a start: the paused run is replaced and its folders go
    let (c, _) = r.call("POST", "/start", Some(r.body(&file, 500))).await;
    assert_eq!(c, 200);
    r.wait_step(2).await;
    r.call("POST", "/pause", None).await;
    r.wait(&["paused"], 20).await;
    let old = r.model_folders()[0].clone();
    r.runner.step_ms.store(0, Ordering::SeqCst);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 5))).await;
    assert_eq!(c, 200, "{v}");
    let done = r.wait(&["done"], 30).await;
    let id = done["run"]["model_id"].as_str().unwrap().to_string();
    assert_ne!(id, old);
    assert_eq!(r.model_folders(), vec![id]);
    assert!(r.work_folders().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_bad_requests_are_refused_with_codes() {
    let r = rig_with(Mode::Train, 1).await;
    let good = r.text("good.txt", 4000);
    let short = r.text("short.txt", 200);
    let empty = r.text("empty.txt", 0);
    let pdf = r.text("paper.pdf", 4000);
    let binary = r.dir.join("texts").join("binary.txt");
    let mut bytes = vec![b'a'; 4000];
    bytes[100] = 0;
    std::fs::write(&binary, bytes).unwrap();
    let missing = r.dir.join("texts").join("missing.txt").display().to_string();
    let folder = r.dir.join("texts").display().to_string();
    let cases: Vec<(Value, &str)> = vec![
        (json!({ "size": "tiny" }), "err_tt_no_file"),
        (json!({ "file": "  ", "size": "tiny" }), "err_tt_no_file"),
        (json!({ "file": missing, "size": "tiny" }), "err_tt_file"),
        (json!({ "file": folder, "size": "tiny" }), "err_tt_file"),
        (json!({ "file": "texts/good.txt", "size": "tiny" }), "err_tt_file"),
        (json!({ "file": empty, "size": "tiny" }), "err_tt_empty"),
        (json!({ "file": binary.display().to_string(), "size": "tiny" }), "err_tt_not_text"),
        (json!({ "file": pdf, "size": "tiny" }), "err_tt_not_text"),
        (json!({ "file": short, "size": "tiny" }), "err_tt_short"),
        (json!({ "file": good, "size": "huge" }), "err_tt_size"),
        (json!({ "file": good }), "err_tt_size"),
        (json!({ "file": good, "size": "tiny", "steps": 0 }), "err_tt_steps"),
        (json!({ "file": good, "size": "tiny", "steps": MAX_STEPS + 1 }), "err_tt_steps"),
    ];
    for (b, want) in cases {
        let (c, v) = r.call("POST", "/start", Some(b.clone())).await;
        assert_eq!((c, code(&v)), (400, want), "{b} -> {v}");
    }
    assert!(r.runner.count() == 0 && r.model_folders().is_empty() && r.status().await["run"].is_null(), "a refused request started something");
    for p in ["/pause", "/stop"] {
        let (c, v) = r.call("POST", p, None).await;
        assert_eq!((c, v["run"].is_null()), (200, true), "{p} with no run: {v}");
    }
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!((c, code(&v)), (400, "err_tt_nothing"), "{v}");
    // the pure rules
    assert_eq!(min_text_bytes(&Plan::tiny()), 16 * 64 + 1);
    let (plan, steps) = plan_of(&StartBody { size: "small".into(), ..Default::default() }).unwrap();
    assert_eq!((plan.name.as_str(), steps), ("small", Plan::small().steps));
    assert!(memory_ok(100, Some(2000), 1024) && !memory_ok(1000, Some(2000), 1024) && memory_ok(1000, None, 1024) && memory_ok(976, Some(2000), 1024));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_a_failure_is_told_and_leaves_nothing() {
    for (mode, text) in [(Mode::Fail, "the fake text gives too few tokens"), (Mode::Panic, "the training stopped unexpectedly")] {
        let r = rig_with(mode, 1).await;
        let file = r.text("a.txt", 4000);
        let (c, v) = r.call("POST", "/start", Some(r.body(&file, 20))).await;
        assert_eq!(c, 200, "{v}");
        let failed = r.wait(&["failed"], 20).await;
        let e: Value = serde_json::from_str(failed["run"]["error"].as_str().unwrap()).unwrap();
        assert_eq!((code(&e), e["args"][0].as_str()), ("err_tt_failed", Some(text)));
        assert_eq!(failed["run"]["can_resume"].as_bool(), Some(false));
        assert!(r.model_folders().is_empty() && r.work_folders().is_empty() && !is_running_on(r.port), "a failed run left something");
        let (c, v) = r.call("POST", "/resume", None).await;
        assert_eq!((c, code(&v)), (400, "err_tt_nothing"), "{v}");
        // the next start works
        let (c, _) = r.call("POST", "/start", Some(r.body(&file, 20))).await;
        assert_eq!(c, 200);
        r.wait(&["failed"], 20).await;
    }
    // a child that died after a checkpoint: the run can be continued from it
    let r = rig_with(Mode::CrashAfterCheckpoint, 1).await;
    let file = r.text("a.txt", 4000);
    let (c, _) = r.call("POST", "/start", Some(r.body(&file, 12))).await;
    assert_eq!(c, 200);
    let failed = r.wait(&["failed"], 20).await;
    assert_eq!((failed["run"]["can_resume"].as_bool(), failed["run"]["step"].as_u64()), (Some(true), Some(6)));
    assert_eq!((r.model_folders().len(), r.work_folders().len()), (1, 1), "the checkpoint is kept");
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!(c, 200, "{v}");
    let done = r.wait(&["done"], 20).await;
    assert!(done["run"]["error"].is_null());
    let steps: Vec<u64> = done["run"]["curve"].as_array().unwrap().iter().map(|p| p[0].as_u64().unwrap()).collect();
    assert_eq!(steps, (1..=12).collect::<Vec<u64>>(), "step 6 was computed twice (before the crash and after the checkpoint of step 5) and is there once");
}

// ------------------------------------------------------------------------------------------------ the curve

#[test]
fn a72_ts_the_curve_goes_back_and_stays_small() {
    let (mut c, mut stride) = (Vec::new(), 1u64);
    for s in 1..=10 {
        push_point(&mut c, &mut stride, s, 10.0 - s as f64);
    }
    push_point(&mut c, &mut stride, 11, f64::NAN);
    assert_eq!((c.len(), stride, c[9]), (10, 1, (10, 0.0)));
    // a resumed run goes back to the checkpoint of step 5: steps 6 to 10 are computed again
    push_point(&mut c, &mut stride, 6, 3.5);
    assert_eq!(c.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(c[5], (6, 3.5));
    // a long run: the curve never grows past its limit, and what is kept is evenly spread
    let (mut c, mut stride) = (Vec::new(), 1u64);
    for s in 1..=50_000u64 {
        push_point(&mut c, &mut stride, s, 1.0 / s as f64);
        assert!(c.len() < MAX_POINTS, "{} points at step {s}", c.len());
    }
    assert!(stride >= 64 && stride.is_power_of_two(), "stride {stride}");
    assert!(c.len() >= MAX_POINTS / 2 - 1, "only {} points are left", c.len());
    assert!(c.iter().all(|p| p.0 % stride == 0) && c.windows(2).all(|w| w[1].0 == w[0].0 + stride), "the points are not every {stride} steps");
    assert!(c.last().unwrap().0 + stride > 50_000);
}

// ------------------------------------------------------------------------------------------------ show in folder

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a72_ts_show_in_folder_only_for_our_models() {
    let r = rig_with(Mode::Train, 0).await;
    let home = r.home().to_path_buf();
    let make = |dir: &Path, file: &str, named: &str| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(file), b"GGUF").unwrap();
        std::fs::write(dir.join("meta.json"), json!({ "id": "x", "name": "n", "file": named, "created": 5 }).to_string()).unwrap();
    };
    let good = "0123456789abcdef";
    make(&models_dir(&home).join(good), "tinytrain-tiny.gguf", "tinytrain-tiny.gguf");
    // a folder beside the models, reached with a path in the place of the id
    make(&home.join("tinytrain").join("evil"), "x.gguf", "x.gguf");
    // folders of ours whose description points elsewhere, or at something that is not a model file
    make(&models_dir(&home).join("1111111111111111"), "tinytrain-tiny.gguf", "../0123456789abcdef/tinytrain-tiny.gguf");
    make(&models_dir(&home).join("2222222222222222"), "notes.txt", "notes.txt");
    make(&models_dir(&home).join("3333333333333333"), "tinytrain-tiny.gguf", "gone.gguf");
    assert_eq!(model_file(&home, good).map(|f| f.0), Some(models_dir(&home).join(good).join("tinytrain-tiny.gguf")));
    for bad in ["../evil", "..", "", "0123456789ABCDEF", "0123456789abcde", "1111111111111111", "2222222222222222", "3333333333333333", "4444444444444444"] {
        assert!(model_file(&home, bad).is_none(), "{bad:?} was taken for a model");
        let (c, v) = r.call("POST", "/reveal", Some(json!({ "id": bad }))).await;
        assert_eq!((c, code(&v)), (404, "err_tt_model_gone"), "{bad:?}: {v}");
    }
    let (c, v) = r.call("POST", "/reveal", Some(json!({ "id": good }))).await;
    assert_eq!(c, 200, "{v}");
    // only the good one is listed
    let listed = list_models(&home);
    assert_eq!(listed.iter().map(|m| m["id"].as_str().unwrap()).collect::<Vec<_>>(), vec![good]);
}
