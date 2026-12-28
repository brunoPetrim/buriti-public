//! Tests of the job and the routes of GRPO (A56-GRPO) over real HTTP, with a FAKE runner (no model, no child process): the owner-only rules,
//! a whole run in which the reward rises, pause, resume, cancel, one run at a time, the refusals with their codes, the limits, the adapter
//! folder (new, never reused) and the protocol of the child. Planted bugs (`BURITI_PLANT_A56_GRPO=<n>`, test builds only), each caught:
//!   5  an existing adapter folder is reused                         -> a56_the_adapter_folder_is_new_and_never_reused
//!   6  two runs can start at the same time                          -> a56_only_one_run_at_a_time
//!   7  the cancel is not passed on                                  -> a56_cancel_stops_the_run_and_leaves_no_adapter
//!   8  another running training is not looked at                    -> a56_it_refuses_while_another_training_runs
//!   10 the limits of the numbers are not checked                    -> a56_bad_requests_are_refused_with_codes, a56_the_limits_are_checked
//! (1 to 4, 12 and 13 are in `native/lora_grpo_tests.rs`.)

use std::{
    io::Cursor,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    api::{self, asked, claim_dir, no_signal, reward_of, spec_of, tasks_of, Row, StartBody, FORM, TEST_FOREIGN},
    child::{self, apply_control_line, read_events, ChildFlags, Control, Runner},
    reward::{RewardRule, RewardSpec, Task},
    spec::*,
    update::GrpoConfig,
    Policy, RunConfig, Sample, Sampler, WeightedAnswer,
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    lora_job,
    native::model::lora_tests::{base_weights, write_base, F32},
    server::{router, AppState, Engines},
};

const TOKEN: &str = "tok-grpo";
const KEY: &str = "key-grpo";
const GOOD_TEXT: &str = "<think>one and one</think><answer>2</answer>";
const BAD_TEXT: &str = "<answer>3</answer>";

// ------------------------------------------------------------------------------------------------ the fake runner

/// A two-armed policy: answer 0 is right, answer 1 is wrong. A tabular softmax, so that the loop of the real run (`grpo::run`) can be driven
/// end to end and the reward can be seen to rise.
struct Bandit {
    theta: [f64; 2],
    rng: u64,
    lr_scale: f64,
}

impl Bandit {
    fn probs(&self, t: f64) -> [f64; 2] {
        let a = (self.theta[0] / t).exp();
        let b = (self.theta[1] / t).exp();
        [a / (a + b), b / (a + b)]
    }
    fn uni(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Sampler for Bandit {
    fn sample_group(&mut self, _task: &Task, g: usize, temperature: f64) -> Result<Vec<Sample>, String> {
        let mut out = Vec::new();
        for _ in 0..g {
            let p = self.probs(temperature);
            let tok = if self.uni() < p[0] { 0 } else { 1 };
            out.push(Sample { tokens: vec![tok as u32], text: if tok == 0 { GOOD_TEXT } else { BAD_TEXT }.to_string(), logp: vec![p[tok].ln()], ref_logp: vec![0.5f64.ln()] });
        }
        Ok(out)
    }
}

impl Policy for Bandit {
    fn score(&mut self, _task: &Task, s: &Sample) -> Result<Vec<f64>, String> {
        Ok(vec![self.probs(1.0)[s.tokens[0] as usize].ln()])
    }
    fn apply(&mut self, items: &[WeightedAnswer], lr: f64) -> Result<(), String> {
        let mut grad = [0f64; 2];
        for it in items {
            let p = self.probs(1.0);
            let tok = it.sample.tokens[0] as usize;
            for k in 0..2 {
                grad[k] += it.coef[0] * ((k == tok) as usize as f64 - p[k]);
            }
        }
        for k in 0..2 {
            self.theta[k] -= lr * self.lr_scale * grad[k];
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// runs the real loop over the bandit and writes an adapter file
    Learn,
    /// ends with an error text
    Fail,
    /// panics
    Panic,
}

struct FakeRunner {
    mode: Mode,
    step_ms: u64,
    runs: AtomicU64,
    specs: Mutex<Vec<Spec>>,
}

impl FakeRunner {
    fn new(mode: Mode, step_ms: u64) -> Arc<FakeRunner> {
        Arc::new(FakeRunner { mode, step_ms, runs: AtomicU64::new(0), specs: Mutex::new(Vec::new()) })
    }
}

impl Runner for FakeRunner {
    fn supports(&self, _model: &Path) -> Result<String, &'static str> {
        Ok("qwen2".to_string())
    }

    fn run(&self, spec: &Spec, ctl: &Control, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        let n = self.runs.fetch_add(1, Ordering::SeqCst) + 1;
        self.specs.lock().unwrap().push(spec.clone());
        let steps = spec.cfg.steps as u64;
        on(&Update::phase("loading", steps));
        match self.mode {
            Mode::Fail => return Err("the fake model could not be loaded".to_string()),
            Mode::Panic => panic!("a bug in the fake trainer"),
            Mode::Learn => {}
        }
        // the test makes the default rate (1e-4) learn in a few steps
        let mut b = Bandit { theta: [0.0, 0.0], rng: spec.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, lr_scale: 10_000.0 };
        let t0 = Instant::now();
        let stats = super::run(&mut b, &spec.tasks, &spec.reward, &spec.cfg, &ctl.cancel, &mut |st| {
            let mut u = Update::phase("running", steps);
            u.step = st.step as u64 + 1;
            u.mean_reward = Some(st.mean_reward);
            u.loss = Some(st.loss);
            u.mean_kl = Some(st.mean_kl);
            u.clip_fraction = Some(st.clip_fraction);
            u.zero_std_groups = Some(st.zero_std_groups);
            u.secs = t0.elapsed().as_secs_f64();
            on(&u);
            std::thread::sleep(Duration::from_millis(self.step_ms));
            let mut said = false;
            while ctl.pause.load(Ordering::SeqCst) && !ctl.cancel.load(Ordering::SeqCst) {
                if !said {
                    let mut p = Update::phase("paused", steps);
                    p.step = u.step;
                    p.paused_for = Some("user");
                    on(&p);
                    said = true;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if said {
                let mut r = Update::phase("running", steps);
                r.step = u.step;
                on(&r);
            }
        })?;
        if ctl.cancel.load(Ordering::SeqCst) {
            return Ok(RunEnd::Interrupted { step: stats.len() as u64 });
        }
        std::fs::create_dir_all(&spec.out_dir).map_err(|e| e.to_string())?;
        std::fs::write(spec.out_dir.join("adapter.gguf"), format!("fake adapter of run {n}")).map_err(|e| e.to_string())?;
        Ok(RunEnd::Done { steps: stats.len() as u64, first_mean: stats.first().map(|s| s.mean_reward), last_mean: stats.last().map(|s| s.mean_reward) })
    }
}

// ------------------------------------------------------------------------------------------------ the rig

struct Rec {
    keep: Mutex<Vec<String>>,
}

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
    async fn apply_keep_alive(&self, keep: Option<crate::idle::KeepAlive>) {
        self.keep.lock().unwrap().push(format!("{keep:?}"));
    }
}

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    tasks_dir: std::path::PathBuf,
    state: Arc<AppState>,
    engine: Arc<Rec>,
    runner: Arc<FakeRunner>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        TEST_FOREIGN.lock().unwrap_or_else(|e| e.into_inner()).retain(|p| *p != self.port);
        let _ = std::fs::remove_dir_all(&self.dir);
        let _ = std::fs::remove_dir_all(&self.tasks_dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(60)).build().unwrap()
}

async fn rig_with(mode: Mode, step_ms: u64) -> Rig {
    let dir = lora_job::tests::temp_home("grpo");
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    std::fs::create_dir_all(&paths.history).unwrap();
    let base = paths.models.join("base-qwen.gguf");
    write_base(&base_weights("qwen2", 7), F32, "qwen2", &base);
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let rec = Arc::new(Rec { keep: Mutex::new(vec![]) });
    let engine: Arc<dyn Engine> = rec.clone();
    let settings = Settings { engine_kind: "native".into(), model_path: base.display().to_string(), processor: "cpu".into(), ..Settings::default() };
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
    child::OVERRIDES.lock().unwrap().push((port, runner.clone()));
    api::forget_port(port);
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    let tasks_dir = std::env::temp_dir().join(format!("grpo-tasks-{}-{}", std::process::id(), port));
    std::fs::create_dir_all(&tasks_dir).unwrap();
    Rig { port, dir, tasks_dir, state, engine: rec, runner }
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
        let (c, b) = self.raw(method, &format!("/api/grpo{path}"), body, false).await;
        let t = String::from_utf8_lossy(&b).into_owned();
        (c, serde_json::from_str(&t).unwrap_or(Value::String(t)))
    }
    async fn status(&self) -> Value {
        let (c, v) = self.call("GET", "/status", None).await;
        assert_eq!(c, 200, "{v}");
        v
    }
    fn tasks_file(&self, name: &str, text: &str) -> String {
        let p = self.tasks_dir.join(name);
        std::fs::write(&p, text).unwrap();
        p.display().to_string()
    }
    fn good_tasks(&self) -> String {
        let text: Vec<String> = (0..6).map(|i| format!("What is {i} + 1?\t{}", i + 1)).collect();
        self.tasks_file("tasks.tsv", &text.join("\n"))
    }
    fn body(&self, file: &str) -> Value {
        json!({ "model": "base-qwen.gguf", "file": file, "steps": 15, "group_size": 6, "tasks_per_step": 2 })
    }
    async fn wait(&self, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.status().await;
            if want.contains(&s["run"]["status"].as_str().unwrap_or("")) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "the run did not reach {want:?}: {s}");
            tokio::time::sleep(Duration::from_millis(15)).await;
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
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    fn adapters(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(lora_job::adapters_dir(&self.state.paths.home)).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
        v.sort();
        v
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

// ------------------------------------------------------------------------------------------------ the routes

const ROUTES: [(&str, &str); 5] = [("POST", "/api/grpo/start"), ("GET", "/api/grpo/status"), ("POST", "/api/grpo/pause"), ("POST", "/api/grpo/resume"), ("POST", "/api/grpo/cancel")];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_the_routes_need_the_token_and_are_refused_for_a_device_of_the_network() {
    let r = rig_with(Mode::Learn, 1).await;
    for (m, p) in ROUTES {
        let url = format!("http://127.0.0.1:{}{p}", r.port);
        let no_token = if m == "GET" { client().get(&url) } else { client().post(&url).json(&json!({})) };
        assert_eq!(no_token.send().await.unwrap().status().as_u16(), 401, "{p}: no token");
        let (c, b) = r.raw(m, p, if m == "GET" { None } else { Some(json!({ "model": "base-qwen.gguf", "file": "x" })) }, true).await;
        assert_eq!(c, 403, "{m} {p} must be owner only: {}", String::from_utf8_lossy(&b));
    }
    assert!(api::is_running_on(r.port) == false && r.adapters().is_empty() && r.runner.specs.lock().unwrap().is_empty(), "nothing started");
    // the table of the network gate (ROUTE_CLASSES) has the row
    for (_, p) in ROUTES {
        assert_eq!(crate::lan::route_row(p), Some(crate::lan::RouteClass::Manage), "{p}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_the_status_has_the_defaults_the_limits_and_the_reward_in_words() {
    let r = rig_with(Mode::Learn, 1).await;
    let s = r.status().await;
    assert!(s["run"].is_null());
    assert_eq!((s["defaults"]["group_size"].as_u64(), s["defaults"]["steps"].as_u64(), s["defaults"]["lr"].as_f64()), (Some(DEFAULT_GROUP as u64), Some(DEFAULT_STEPS as u64), Some(DEFAULT_LR)));
    assert_eq!(s["limits"]["steps"], json!([1, MAX_STEPS]));
    assert_eq!(s["limits"]["group_size"], json!([2, MAX_GROUP]));
    let lines: Vec<String> = s["reward_lines"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    assert_eq!(lines, RewardSpec::arithmetic_default().describe());
    assert!(lines.iter().any(|l| l.contains("expected answer")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_a_run_learns_and_leaves_one_new_adapter() {
    let r = rig_with(Mode::Learn, 1).await;
    let file = r.good_tasks();
    let (c, first) = r.call("POST", "/start", Some(r.body(&file))).await;
    assert_eq!(c, 200, "{first}");
    assert_eq!(first["run"]["steps"], 15);
    assert!(first["run"]["reward_lines"].as_array().unwrap().len() >= 2);
    // another job is told to wait while the run goes on (the trainer's "busy" list asks `is_running_on`)
    let done = r.wait(&["done", "failed", "cancelled"], 30).await;
    assert_eq!(done["run"]["status"], "done", "{done}");
    let rows = done["run"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 15, "one row per step");
    let rewards: Vec<f64> = rows.iter().map(|x| x["mean_reward"].as_f64().unwrap()).collect();
    let (head, tail) = (mean(&rewards[..3]), mean(&rewards[rewards.len() - 3..]));
    assert!(tail > head + 0.2, "the reward did not rise: first steps {head:.3}, last steps {tail:.3}");
    assert_eq!(done["run"]["first_mean"].as_f64(), Some(rewards[0]));
    assert_eq!(done["run"]["last_mean"].as_f64(), Some(*rewards.last().unwrap()));
    // the adapter: a new folder under the adapters of the trainer, listed with the base it was trained on
    let id = done["run"]["adapter_id"].as_str().unwrap().to_string();
    assert_eq!(r.adapters(), vec![id.clone()]);
    let file1 = lora_job::adapters_dir(&r.state.paths.home).join(&id).join("adapter.gguf");
    assert_eq!(std::fs::read_to_string(&file1).unwrap(), "fake adapter of run 1");
    let listed = lora_job::list_adapters(&r.state.paths.home);
    assert_eq!(listed.len(), 1);
    assert_eq!((listed[0]["base_name"].as_str(), listed[0]["trained_with"].as_str()), (Some("base-qwen.gguf"), Some("buriti-grpo")));
    assert!(listed[0]["base_sha256"].as_str().is_some_and(|s| s.len() == 64));
    assert!(!r.state.paths.home.join("grpo-work").join(&id).exists(), "the scratch folder is removed");
    assert!(!r.engine.keep.lock().unwrap().is_empty(), "the chat model is unloaded before the child opens its own copy");
    // what the child was given: the reward, the numbers, the NEW folder
    let spec = r.runner.specs.lock().unwrap()[0].clone();
    assert_eq!((spec.cfg.group_size, spec.cfg.steps, spec.cfg.tasks_per_step, spec.tasks.len()), (6, 15, 2, 6));
    assert_eq!(spec.tasks[0], Task { id: "t0".into(), prompt: asked("What is 0 + 1?"), expected: "1".into() });
    assert_eq!(spec.out_dir, lora_job::adapters_dir(&r.state.paths.home).join(&id));
    // a second run makes ANOTHER adapter; the first one is untouched
    let (c, second) = r.call("POST", "/start", Some(r.body(&file))).await;
    assert_eq!(c, 200, "{second}");
    let done2 = r.wait(&["done", "failed", "cancelled"], 30).await;
    assert_eq!(done2["run"]["status"], "done");
    let id2 = done2["run"]["adapter_id"].as_str().unwrap().to_string();
    assert_ne!(id, id2);
    assert_eq!(r.adapters().len(), 2);
    assert_eq!(std::fs::read_to_string(&file1).unwrap(), "fake adapter of run 1", "the first adapter was overwritten");
}

/// Seen in the CI (Linux, 2026-12-26): the system gave the port of a finished test to the next one, and the run got the fake trainer of the
/// finished test, the one that panics.
#[test]
fn a61_a_port_used_again_gets_the_newest_runner() {
    let port = 1; // no server of a test ever listens here
    let (old, new) = (FakeRunner::new(Mode::Panic, 1), FakeRunner::new(Mode::Learn, 1));
    child::OVERRIDES.lock().unwrap().push((port, old.clone()));
    child::OVERRIDES.lock().unwrap().push((port, new.clone()));
    let got = child::runner_for(port);
    child::OVERRIDES.lock().unwrap().retain(|(p, _)| *p != port);
    let is = |r: &Arc<FakeRunner>| std::ptr::eq(Arc::as_ptr(&got) as *const u8, Arc::as_ptr(r) as *const u8);
    assert!(is(&new) && !is(&old), "the runner of a finished test was used");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_cancel_stops_the_run_and_leaves_no_adapter() {
    let r = rig_with(Mode::Learn, 25).await;
    let file = r.good_tasks();
    let mut b = r.body(&file);
    b["steps"] = json!(200);
    let (c, v) = r.call("POST", "/start", Some(b)).await;
    assert_eq!(c, 200, "{v}");
    r.wait_step(2).await;
    let (c, _) = r.call("POST", "/cancel", Some(json!({}))).await;
    assert_eq!(c, 200);
    let s = r.wait(&["cancelled", "done", "failed"], 5).await;
    assert_eq!(s["run"]["status"], "cancelled", "{s}");
    assert!(r.adapters().is_empty(), "a cancelled run leaves no adapter folder: {:?}", r.adapters());
    assert!(!api::is_running_on(r.port));
    // the slot is free again
    let (c, _) = r.call("POST", "/start", Some(r.body(&file))).await;
    assert_eq!(c, 200);
    let _ = r.call("POST", "/cancel", Some(json!({}))).await;
    r.wait(&["cancelled", "done"], 30).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_pause_holds_the_steps_and_resume_goes_on() {
    let r = rig_with(Mode::Learn, 20).await;
    let file = r.good_tasks();
    let mut b = r.body(&file);
    b["steps"] = json!(200);
    r.call("POST", "/start", Some(b)).await;
    r.wait_step(2).await;
    let (c, v) = r.call("POST", "/pause", Some(json!({}))).await;
    assert_eq!(c, 200);
    assert!(v["run"]["pause_requested"] == true || v["run"]["status"] == "paused", "{v}");
    let s = r.wait(&["paused"], 5).await;
    assert_eq!(s["run"]["paused_for"], "user");
    let at = s["run"]["step"].as_u64().unwrap();
    tokio::time::sleep(Duration::from_millis(250)).await;
    let later = r.status().await;
    assert_eq!(later["run"]["step"].as_u64().unwrap(), at, "the steps went on while paused");
    r.call("POST", "/resume", Some(json!({}))).await;
    r.wait_step(at + 2).await;
    assert_eq!(r.status().await["run"]["status"], "running");
    r.call("POST", "/cancel", Some(json!({}))).await;
    r.wait(&["cancelled"], 10).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_only_one_run_at_a_time() {
    let r = rig_with(Mode::Learn, 25).await;
    let file = r.good_tasks();
    let mut b = r.body(&file);
    b["steps"] = json!(200);
    let (c, _) = r.call("POST", "/start", Some(b.clone())).await;
    assert_eq!(c, 200);
    assert!(api::is_running_on(r.port));
    // the other jobs of the computer see it (the trainer's busy list)
    assert!(crate::lora_train_api::other_busy(r.port), "the LoRA trainer would start next to a GRPO run");
    let (c, e) = r.call("POST", "/start", Some(b.clone())).await;
    assert_eq!((c, e["code"].as_str()), (409, Some("err_grpo_busy")), "{e}");
    assert_eq!(r.adapters().len(), 1, "the refused start made no folder");
    r.call("POST", "/cancel", Some(json!({}))).await;
    r.wait(&["cancelled"], 10).await;
    let (c, _) = r.call("POST", "/start", Some(b)).await;
    assert_eq!(c, 200, "the slot is free after the run ended");
    r.call("POST", "/cancel", Some(json!({}))).await;
    r.wait(&["cancelled"], 10).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_it_refuses_while_another_training_runs() {
    let r = rig_with(Mode::Learn, 1).await;
    let file = r.good_tasks();
    TEST_FOREIGN.lock().unwrap().push(r.port);
    let (c, e) = r.call("POST", "/start", Some(r.body(&file))).await;
    assert_eq!((c, e["code"].as_str()), (409, Some("err_grpo_busy_other")), "{e}");
    assert!(r.adapters().is_empty() && r.runner.specs.lock().unwrap().is_empty());
    assert!(r.status().await["run"].is_null());
    TEST_FOREIGN.lock().unwrap().retain(|p| *p != r.port);
    let (c, _) = r.call("POST", "/start", Some(r.body(&file))).await;
    assert_eq!(c, 200, "it starts once the other job is gone");
    r.wait(&["done"], 30).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_bad_requests_are_refused_with_codes() {
    let r = rig_with(Mode::Learn, 1).await;
    let file = r.good_tasks();
    let no_answers = r.tasks_file("no-answers.tsv", "What is 1 + 1?\nWhat is 2 + 2?\n");
    let own_data = r.state.paths.home.join("inside.tsv");
    std::fs::write(&own_data, "a\tb\n").unwrap();
    let mut cases: Vec<(Value, u16, &str)> = vec![
        (json!({ "model": "", "file": file }), 400, "err_grpo_no_model"),
        (json!({ "model": "missing.gguf", "file": file }), 400, "err_grpo_model"),
        (json!({ "model": "../base-qwen.gguf", "file": file }), 400, "err_grpo_model"),
        (json!({ "model": "base-qwen.gguf", "file": "" }), 400, "err_grpo_no_file"),
        (json!({ "model": "base-qwen.gguf", "file": no_answers }), 400, "err_grpo_no_tasks"),
        (json!({ "model": "base-qwen.gguf", "file": own_data.display().to_string() }), 400, "err_distill_file"),
        (json!({ "model": "base-qwen.gguf", "file": r.tasks_dir.join("not-there.tsv").display().to_string() }), 400, "err_distill_file"),
    ];
    // the limits
    for (k, v) in [
        ("group_size", json!(1)),
        ("group_size", json!(MAX_GROUP + 1)),
        ("steps", json!(MAX_STEPS + 1)),
        ("steps", json!(0)),
        ("tasks_per_step", json!(MAX_TASKS_PER_STEP + 1)),
        ("lr", json!(0.5)),
        ("lr", json!(1e-9)),
        ("temperature", json!(3.0)),
        ("temperature", json!(0.0)),
        ("max_new", json!(2)),
        ("max_new", json!(5000)),
        ("rank", json!(0)),
        ("rank", json!(1000)),
        ("exact_weight", json!(0.0)),
        ("format_weight", json!(-1.0)),
    ] {
        let mut b = r.body(&file);
        b[k] = v.clone();
        cases.push((b, 400, "err_grpo_params"));
    }
    for (body, status, code) in cases {
        let (c, e) = r.call("POST", "/start", Some(body.clone())).await;
        assert_eq!((c, e["code"].as_str()), (status, Some(code)), "{body}: {e}");
    }
    assert!(r.adapters().is_empty() && r.runner.specs.lock().unwrap().is_empty() && r.status().await["run"].is_null(), "a refused request starts nothing and makes no folder");
    // a task file where only some lines have an answer: those lines are used, the others are counted
    let mixed = r.tasks_file("mixed.tsv", "What is 1 + 1?\t2\nWhat is 2 + 2?\nWhat is 3 + 3?\t6\n");
    let (c, v) = r.call("POST", "/start", Some(r.body(&mixed))).await;
    assert_eq!(c, 200, "{v}");
    assert_eq!((v["run"]["tasks"].as_u64(), v["skipped_without_answer"].as_u64()), (Some(2), Some(1)));
    r.wait(&["done"], 30).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a56_a_failed_or_crashed_run_leaves_no_adapter_and_says_so() {
    for mode in [Mode::Fail, Mode::Panic] {
        let r = rig_with(mode, 1).await;
        let file = r.good_tasks();
        let (c, v) = r.call("POST", "/start", Some(r.body(&file))).await;
        assert_eq!(c, 200, "{v}");
        let s = r.wait(&["failed", "done", "cancelled"], 10).await;
        assert_eq!(s["run"]["status"], "failed", "{s}");
        let err = s["run"]["error"].as_str().unwrap();
        assert_eq!(crate::errcode::code_of(err).as_deref(), Some("err_grpo_failed"), "{err}");
        assert!(r.adapters().is_empty(), "a failed run leaves nothing: {:?}", r.adapters());
        assert!(!api::is_running_on(r.port), "the slot is free after a failure");
    }
}

// ------------------------------------------------------------------------------------------------ pure parts

#[test]
fn a56_the_adapter_folder_is_new_and_never_reused() {
    let base = lora_job::tests::temp_home("grpo-claim").join("adapters");
    std::fs::create_dir_all(&base).unwrap();
    let old = base.join("aaaaaaaaaaaaaaaa");
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join("adapter.gguf"), "the first adapter").unwrap();
    let mut ids = vec!["bbbbbbbbbbbbbbbb".to_string(), "aaaaaaaaaaaaaaaa".to_string(), "not-an-id".to_string()];
    let (id, dir) = claim_dir(&base, &mut || ids.pop().unwrap()).expect("a free id");
    assert_eq!(id, "bbbbbbbbbbbbbbbb", "the malformed id and the taken one were skipped");
    assert!(dir.is_dir());
    assert_eq!(std::fs::read_to_string(old.join("adapter.gguf")).unwrap(), "the first adapter");
    let _ = std::fs::remove_dir_all(base.parent().unwrap());
}

#[test]
fn a56_the_limits_are_checked() {
    let tasks = vec![Task { id: "t0".into(), prompt: "p".into(), expected: "1".into() }];
    let ok = spec_of(&StartBody::default(), tasks.clone()).expect("the defaults are inside the limits");
    assert_eq!((ok.cfg.group_size, ok.cfg.steps, ok.max_new, ok.rank), (DEFAULT_GROUP, DEFAULT_STEPS, DEFAULT_NEW_TOKENS, DEFAULT_RANK));
    assert_eq!(ok.alpha, (DEFAULT_RANK * 2) as f32);
    assert!(ok.reward.rules.len() == 3 && matches!(ok.reward.rules[0], RewardRule::ExactAnswer { weight } if weight == 1.0));
    let bad = |f: &dyn Fn(&mut StartBody)| {
        let mut b = StartBody::default();
        f(&mut b);
        spec_of(&b, tasks.clone()).is_err()
    };
    assert!(bad(&|b| b.steps = Some(MAX_STEPS + 1)));
    assert!(bad(&|b| b.tasks_per_step = Some(MAX_TASKS_PER_STEP + 1)));
    assert!(bad(&|b| b.group_size = Some(MAX_GROUP + 1)));
    assert!(bad(&|b| b.lr = Some(MAX_LR * 2.0)));
    assert!(bad(&|b| b.temperature = Some(MAX_TEMP + 0.1)));
    assert!(bad(&|b| b.max_new = Some(MAX_NEW_TOKENS + 1)));
    assert!(bad(&|b| b.rank = Some(MAX_RANK + 1)));
    assert!(bad(&|b| b.exact_weight = Some(0.0)));
    assert!(bad(&|b| b.format_weight = Some(f64::NAN)));
    assert!(spec_of(&StartBody::default(), vec![]).is_err(), "no task");
    let many: Vec<Task> = (0..MAX_TASKS + 1).map(|i| Task { id: format!("t{i}"), prompt: format!("p{i}"), expected: "1".into() }).collect();
    assert!(spec_of(&StartBody::default(), many).is_err());
    // the length penalty can be left out; its start follows the answer budget
    let b = StartBody { length_penalty: Some(false), ..StartBody::default() };
    assert_eq!(spec_of(&b, tasks.clone()).unwrap().reward.rules.len(), 2);
    assert!(matches!(reward_of(1.0, 0.5, true, 96).rules[2], RewardRule::LengthPenalty { free_tokens: 48, .. }));
}

#[test]
fn a56_only_the_lines_with_an_expected_answer_become_tasks() {
    let t = crate::distill::filter::parse_tasks("q one\t1\nq two\nq three\t3\n", 100, None);
    let (tasks, without) = tasks_of(&t);
    assert_eq!(without, 1);
    assert_eq!(tasks.iter().map(|x| (x.id.as_str(), x.prompt.as_str(), x.expected.as_str())).collect::<Vec<_>>(), vec![("t0", asked("q one").as_str(), "1"), ("t1", asked("q three").as_str(), "3")]);
}

fn sample_spec() -> Spec {
    Spec {
        model_path: "/m/base.gguf".into(),
        tasks: vec![Task { id: "t0".into(), prompt: "What is 1 + 1?".into(), expected: "2".into() }, Task { id: "t1".into(), prompt: "tab\there".into(), expected: "x".into() }],
        reward: RewardSpec::arithmetic_default(),
        cfg: RunConfig { group_size: 6, temperature: 0.8, tasks_per_step: 3, steps: 12, lr: 2e-4, grpo: GrpoConfig { clip_eps: 0.1, beta: 0.02, std_eps: 1e-5 } },
        max_new: 80,
        rank: 4,
        alpha: 8.0,
        seed: 42,
        out_dir: "/a/new".into(),
        work_dir: "/w/new".into(),
        ckpt_layers: false,
        threads: 2,
        min_free_mb: 500,
    }
}

#[test]
fn a56_the_job_survives_the_trip_to_the_child() {
    let s = sample_spec();
    let back = spec_from_json(&serde_json::from_str(&spec_to_json(&s).to_string()).unwrap()).expect("the job file");
    assert_eq!((back.cfg.group_size, back.cfg.temperature, back.cfg.tasks_per_step, back.cfg.steps, back.cfg.lr), (6, 0.8, 3, 12, 2e-4));
    assert_eq!((back.cfg.grpo.clip_eps, back.cfg.grpo.beta, back.cfg.grpo.std_eps), (0.1, 0.02, 1e-5));
    assert_eq!((back.max_new, back.rank, back.alpha, back.seed, back.ckpt_layers, back.threads, back.min_free_mb), (80, 4, 8.0, 42, false, 2, 500));
    assert_eq!((back.tasks, back.reward), (s.tasks.clone(), s.reward.clone()));
    assert_eq!((back.model_path, back.out_dir, back.work_dir), (s.model_path, s.out_dir, s.work_dir));
    let mut v = spec_to_json(&sample_spec());
    v["v"] = json!(99);
    assert!(spec_from_json(&v).is_err(), "another protocol version");
    let mut v = spec_to_json(&sample_spec());
    v["tasks"] = json!("nope");
    assert!(spec_from_json(&v).is_err());
}

/// A question that does not ask for the tags gets the sentence that does; a run whose answers all score the same says so after three steps.
#[test]
fn a69_the_form_is_asked_for_and_a_run_without_signal_is_said() {
    assert_eq!(asked("What is 2 + 3?  "), format!("What is 2 + 3?\n{FORM}"));
    let own = "2 + 3? Give it inside <answer></answer>.";
    assert_eq!(asked(own), own);
    let row = |step, z| Row { step, mean_reward: 0.0, loss: None, mean_kl: None, clip_fraction: None, zero_std_groups: z };
    assert!(!no_signal(&[row(1, Some(1.0)), row(2, Some(1.0))]), "two steps say little");
    assert!(no_signal(&[row(1, Some(1.0)), row(2, Some(1.0)), row(3, Some(1.0))]));
    assert!(!no_signal(&[row(1, Some(1.0)), row(2, Some(0.5)), row(3, Some(1.0))]));
    assert!(!no_signal(&[row(1, None), row(2, None), row(3, None)]));
}

#[test]
fn a56_the_progress_lines_round_trip_and_garbage_is_counted() {
    let mut up = Update::phase("running", 12);
    up.step = 3;
    up.mean_reward = Some(0.75);
    up.loss = Some(-0.01);
    up.mean_kl = Some(0.002);
    up.clip_fraction = Some(0.0);
    up.zero_std_groups = Some(0.25);
    up.best = Some((1.5, "<think>2 and 3</think><answer>5</answer>".to_string()));
    up.secs = 12.5;
    let mut paused = Update::phase("paused", 12);
    paused.step = 3;
    paused.paused_for = Some("memory");
    let ends: Vec<Result<RunEnd, String>> = vec![
        Ok(RunEnd::Done { steps: 12, first_mean: Some(0.5), last_mean: Some(1.25) }),
        Ok(RunEnd::Interrupted { step: 4 }),
        Err("the model could not be opened".to_string()),
    ];
    let mut text = String::new();
    text.push_str(&format!("{}\n", encode_update(&up)));
    text.push_str("a library printed this\n");
    text.push_str(&format!("{}\n", encode_update(&paused)));
    text.push_str("{\"v\":2,\"t\":\"update\",\"step\":1}\n");
    text.push_str(&format!("{}\n", "x".repeat(MAX_LINE_FOR_TEST + 10)));
    for e in &ends {
        text.push_str(&format!("{}\n", encode_end(e)));
    }
    let (events, garbage) = read_events(&mut Cursor::new(text.into_bytes()));
    assert_eq!(garbage, 3, "the printed line, the other version and the oversize line");
    assert_eq!(events.len(), 5);
    assert_eq!(events[0], Event::Update(up.clone()));
    assert_eq!(events[1], Event::Update(paused));
    for (i, e) in ends.iter().enumerate() {
        assert_eq!(events[2 + i], Event::End(e.clone()));
    }
    // a number that is not finite is sent as null, never as text the other side could not read
    let mut nan = Update::phase("running", 1);
    nan.step = 1;
    nan.mean_reward = Some(f64::NAN);
    assert_eq!(decode_event(&encode_update(&nan), 65536).map(|e| matches!(e, Event::Update(u) if u.mean_reward.is_none())), Ok(true));
}

const MAX_LINE_FOR_TEST: usize = 64 * 1024;

#[test]
fn a56_the_control_lines_of_the_parent_move_the_flags_of_the_child() {
    let f = ChildFlags::default();
    assert!(!apply_control_line(&f, "stop it"), "an unknown line means nothing");
    assert!(apply_control_line(&f, "pause\n") && f.pause.load(Ordering::SeqCst) && !f.cancel.load(Ordering::SeqCst));
    assert!(apply_control_line(&f, "resume") && !f.pause.load(Ordering::SeqCst));
    assert!(apply_control_line(&f, " cancel ") && f.cancel.load(Ordering::SeqCst));
}
