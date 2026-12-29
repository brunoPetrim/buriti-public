//! Tests of the LoRA job (A24-LORAP1): the state machine with a FAKE trainer (no model, no tokenizer), the settings, the estimate
//! arithmetic and the store of adapters and checkpoints. Planted bugs (`BURITI_PLANT_A24_LORAP1=<n>`) and the test that must fail:
//!   21 stop does not set the cancel flag              -> stop_keeps_a_checkpoint_and_the_run_can_be_continued
//!   22 pause is treated as stop                       -> pause_then_resume_continues_from_the_checkpoint
//!   23 two jobs at once are accepted                  -> one_training_at_a_time_and_the_busy_state_is_shared
//!   24 the checkpoint is deleted before a resume      -> pause_then_resume_continues_from_the_checkpoint, a_checkpoint_resumes_after_the_app_was_closed
//!   26 the memory verdict always says it fits         -> the_estimate_follows_the_measured_run_and_refuses_what_does_not_fit
//!   27 the hash of the base model is not recorded     -> a_finished_training_stores_the_adapter_with_its_settings_and_no_data
//!   29 deleting an adapter deletes nothing            -> adapters_and_checkpoints_are_listed_and_deleted
//!   34 the work folder (with the data) stays after the end -> a_finished_training_stores_the_adapter_with_its_settings_and_no_data
//!   35 a failed run leaves the state "running"        -> a_failing_trainer_ends_in_failed_with_a_coded_error

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use super::*;
use crate::lora_data::{Example, Msg};

static NEXT_PORT: AtomicU64 = AtomicU64::new(40_000);

/// A port number for the registry (no socket is opened: the registry only needs distinct numbers).
pub(crate) fn fake_port() -> u16 {
    NEXT_PORT.fetch_add(1, Ordering::SeqCst) as u16
}

pub(crate) fn examples(n: usize) -> Vec<Example> {
    (0..n).map(|i| Example { msgs: vec![Msg { role: "user".into(), content: format!("question {i}") }, Msg { role: "assistant".into(), content: format!("answer {i}") }] }).collect()
}

// The program runs ONE training at a time (the busy check looks at every port), so the tests that start jobs must not overlap: the first
// call of a test to temp_home takes this lock and keeps it until the test thread ends (the thread-local is dropped with the thread).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
thread_local! {
    static HELD: std::cell::RefCell<Option<std::sync::MutexGuard<'static, ()>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn temp_home(tag: &str) -> PathBuf {
    HELD.with(|h| {
        let mut h = h.borrow_mut();
        if h.is_none() {
            *h = Some(SERIAL.lock().unwrap_or_else(|e| e.into_inner()));
        }
    });
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-lorajob-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn inspect_like_qwen05(n: usize) -> Inspect {
    Inspect {
        arch: "qwen2".into(),
        n_layer: 24,
        vocab: 151_936,
        d: 896,
        layer_params: 357_826_560,
        head_params: 136_134_656,
        file_bytes: 400 << 20,
        examples: n,
        skipped: 0,
        cut: 0,
        tokens: n as u64 * 60,
        counted: n as u64 * 13,
        mem: vec![(512, 1.5, 0.9), (384, 1.2, 0.8), (256, 1.0, 0.7), (128, 0.8, 0.6)],
        threads: 4,
    }
}

/// A trainer that does nothing real: `steps` steps of `step_ms`, a checkpoint file holding the step, an adapter file at the end.
pub(crate) struct Fake {
    pub steps: u64,
    pub step_ms: u64,
    pub fail: Mutex<Option<String>>,
    pub panic: AtomicBool,
    /// the step each run started at (0 = from nothing): proves a resume read the checkpoint
    pub starts: Mutex<Vec<u64>>,
    /// write a real tiny adapter for this architecture at the end (so `use` and the loader accept it)
    pub real_adapter: Option<&'static str>,
    pub compare_calls: Mutex<Vec<String>>,
    /// `inspect` says the training needs far more memory than any computer has
    pub huge_memory: AtomicBool,
}

impl Fake {
    pub fn new(steps: u64, step_ms: u64) -> Arc<Fake> {
        Fake::with_adapter(steps, step_ms, None)
    }

    pub fn with_adapter(steps: u64, step_ms: u64, real_adapter: Option<&'static str>) -> Arc<Fake> {
        Arc::new(Fake { steps, step_ms, fail: Mutex::new(None), panic: AtomicBool::new(false), starts: Mutex::new(vec![]), real_adapter, compare_calls: Mutex::new(vec![]), huge_memory: AtomicBool::new(false) })
    }
}

impl Trainer for Fake {
    fn supports(&self, model: &Path) -> Result<String, &'static str> {
        if model.file_name().is_some_and(|n| n.to_string_lossy().contains("qwen") || n.to_string_lossy().contains("base")) {
            Ok("qwen2".into())
        } else {
            Err("lora_why_arch")
        }
    }
    fn inspect(&self, _m: &Path, data: &[Example], p: &Params, _s: usize) -> Result<Inspect, String> {
        let mut i = inspect_like_qwen05(data.len());
        // the ladder of a real model starts with the context that was asked
        i.mem[0].0 = p.ctx;
        if self.huge_memory.load(Ordering::SeqCst) {
            i.mem = vec![(p.ctx, 900_000.0, 800_000.0), (256, 700_000.0, 600_000.0)];
        }
        Ok(i)
    }
    fn run(&self, spec: &RunSpec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        if self.panic.load(Ordering::SeqCst) {
            panic!("the fake trainer panics");
        }
        if let Some(e) = self.fail.lock().unwrap().clone() {
            return Err(e);
        }
        let start: u64 = std::fs::read_to_string(&spec.ckpt_path).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(0);
        self.starts.lock().unwrap().push(start);
        let epochs = spec.params.epochs as u64;
        for s in start..self.steps {
            if cancel.load(Ordering::SeqCst) {
                std::fs::write(&spec.ckpt_path, s.to_string()).unwrap();
                return Ok(RunEnd::Interrupted { step: s });
            }
            std::thread::sleep(Duration::from_millis(self.step_ms));
            let step = s + 1;
            let every = step % 5 == 0;
            if every {
                std::fs::write(&spec.ckpt_path, step.to_string()).unwrap();
            }
            on(&Update {
                phase: "training",
                step,
                steps: self.steps,
                epoch: 1 + step * epochs / (self.steps + 1),
                epochs,
                loss_train: Some(3.0 - step as f64 * 0.01),
                loss_valid: if every { Some(3.1 - step as f64 * 0.01) } else { None },
                tokens_per_s: 100.0,
                eta_s: Some((self.steps - step) * self.step_ms / 1000),
                checkpoint: every,
                valid_fresh: every,
                best_epoch: if step >= 5 { 1 } else { 0 },
                best_loss: if step >= 5 { Some(3.05) } else { None },
            });
        }
        std::fs::create_dir_all(&spec.out_dir).unwrap();
        match self.real_adapter {
            Some(arch) => crate::native::model::lora_tests::write_adapter(&crate::native::model::lora_tests::make_adapter(4, 8.0, 8, 0.3, &[crate::native::model::lora_tests::F32], false), arch, &spec.out_dir.join("adapter.gguf")),
            None => std::fs::write(spec.out_dir.join("adapter.gguf"), b"GGUF-fake-adapter").unwrap(),
        }
        Ok(RunEnd::Done { steps: self.steps, loss_train: Some(2.5), loss_valid: Some(2.6), examples: spec.train.len(), kept: Kept { epoch: 1, epochs_run: 1, loss_last: Some(2.9), stopped_early: false } })
    }
    fn export_peft(&self, _a: &Path, _b: &Path) -> Result<Vec<u8>, String> {
        Ok(b"PK-fake-zip".to_vec())
    }
    fn compare(&self, _b: &Path, _a: &Path, prompt: &str, _c: &AtomicBool) -> Result<(String, String), String> {
        self.compare_calls.lock().unwrap().push(prompt.to_string());
        Ok((format!("base says: {prompt}"), format!("adapted says: {prompt}")))
    }
}

fn launch_args(model_path: &Path, n: usize) -> Launch {
    let (train, valid) = (examples(n), examples(n / 10));
    Launch { name: "My adapter".into(), model: "qwen-test.gguf".into(), model_path: model_path.to_path_buf(), params: params_for("fast", &Advanced::default()).unwrap(), ckpt_layers: false, mem_mb: 900, train, valid, base_sha: Some("ab".repeat(32)) }
}

pub(crate) fn wait_state(port: u16, want: &[&str], secs: u64) -> Arc<Job> {
    let t0 = Instant::now();
    loop {
        if let Some(j) = current(port) {
            if want.contains(&j.state()) {
                return j;
            }
        }
        assert!(t0.elapsed() < Duration::from_secs(secs), "the job did not reach {want:?} in {secs} s; now: {:?}", current(port).map(|j| j.status_json()));
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn wait_step(j: &Job, min: u64, secs: u64) {
    let t0 = Instant::now();
    while j.status_json()["step"].as_u64().unwrap_or(0) < min {
        assert!(t0.elapsed() < Duration::from_secs(secs), "step {min} not reached: {}", j.status_json());
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_finished_training_stores_the_adapter_with_its_settings_and_no_data() {
    let (port, home) = (fake_port(), temp_home("done"));
    let fake = Fake::new(12, 2);
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let j = launch(port, &home, fake.clone(), launch_args(&model, 40)).unwrap();
    assert!(valid_id(&j.id) && valid_id(&j.adapter_id));
    let done = wait_state(port, &["done", "failed"], 20);
    let st = done.status_json();
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!((st["step"].as_u64(), st["steps"].as_u64()), (Some(12), Some(12)));
    assert_eq!(st["adapter_id"], j.adapter_id.as_str());
    assert!(st["loss_train"].as_f64().unwrap() < 3.0);
    assert!(!st["curve"].as_array().unwrap().is_empty());
    assert!(st["curve"].as_array().unwrap().iter().any(|p| p["valid"].is_f64()), "the validation points are on the curve");
    assert_eq!((st["kept_epoch"].as_u64(), st["epochs_run"].as_u64(), st["stopped_early"].as_bool()), (Some(1), Some(1), Some(false)), "the status says which epoch is in the file");
    assert_eq!((st["best_epoch"].as_u64(), st["best_loss"].as_f64()), (Some(1), Some(3.05)));
    assert!(!is_busy(port), "a finished job is not busy");
    // the store: adapter.gguf and meta.json (settings, base hash, name), no data anywhere in the adapter folder
    let list = list_adapters(&home);
    assert_eq!(list.len(), 1);
    let m = &list[0];
    assert_eq!(m["id"], j.adapter_id.as_str());
    assert_eq!(m["name"], "My adapter");
    assert_eq!(m["base_name"], "qwen-test.gguf");
    assert_eq!(m["base_sha256"].as_str(), Some("ab".repeat(32).as_str()), "the hash of the base model is recorded");
    assert_eq!(m["settings"]["rank"], 4);
    assert_eq!((m["kept_epoch"].as_u64(), m["loss_valid"].as_f64(), m["loss_valid_last"].as_f64(), m["stopped_early"].as_bool()), (Some(1), Some(2.6), Some(2.9), Some(false)), "{m}");
    assert_eq!(m["settings"]["early_stop"], 3, "the early stop is on by default");
    assert_eq!(m["size_bytes"], 17);
    assert!(adapter_file(&home, &j.adapter_id).is_some());
    let dir = adapters_dir(&home).join(&j.adapter_id);
    let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    assert_eq!(names, vec!["adapter.gguf", "meta.json"], "the adapter folder holds no training data");
    // the work folder (with the conversations) is gone
    assert!(!done.work_path().exists(), "the work folder with the training data must be deleted at the end");
    assert!(list_checkpoints(&home).is_empty());
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn the_hash_of_the_base_model_is_computed_when_not_given() {
    let (port, home) = (fake_port(), temp_home("sha"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"hello").unwrap();
    let mut l = launch_args(&model, 10);
    l.base_sha = None;
    launch(port, &home, Fake::new(2, 1), l).unwrap();
    wait_state(port, &["done"], 20);
    // sha256("hello")
    assert_eq!(list_adapters(&home)[0]["base_sha256"], "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn one_training_at_a_time_and_the_busy_state_is_shared() {
    let (port, home) = (fake_port(), temp_home("busy"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    assert!(!is_busy(port));
    let j = launch(port, &home, Fake::new(400, 5), launch_args(&model, 20)).unwrap();
    assert!(is_busy(port), "a running training makes the server busy");
    let e = launch(port, &home, Fake::new(5, 1), launch_args(&model, 20)).err().expect("a second training must be refused");
    assert_eq!((e.status, e.code), (409, "err_lora_busy"));
    // another server (another port) is not affected
    assert!(!is_busy(fake_port()));
    // a comparison cannot start on top of it
    assert_eq!(begin_compare(port).err().map(|e| e.code), Some("err_lora_busy"));
    stop(port).unwrap();
    wait_state(port, &["cancelled"], 10);
    assert!(!is_busy(port));
    // a comparison makes it busy too, and ends when its guard is dropped
    let g = begin_compare(port).unwrap();
    assert!(is_busy(port));
    assert_eq!(launch(port, &home, Fake::new(2, 1), launch_args(&model, 20)).err().map(|e| e.code), Some("err_lora_busy"), "no training while a comparison runs");
    drop(g);
    assert!(!is_busy(port));
    let _ = j;
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn pause_then_resume_continues_from_the_checkpoint() {
    let (port, home) = (fake_port(), temp_home("pause"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let fake = Fake::new(60, 8);
    let j = launch(port, &home, fake.clone(), launch_args(&model, 20)).unwrap();
    wait_step(&j, 7, 10);
    pause(port).unwrap();
    assert_eq!(j.status_json()["phase"], "pausing", "the screen is told at once");
    let paused = wait_state(port, &["paused", "cancelled"], 10);
    assert_eq!(paused.state(), "paused", "a pause must end in the paused state, not cancelled");
    assert!(!is_busy(port), "a paused job holds no memory and is not busy");
    let at = paused.status_json()["step"].as_u64().unwrap();
    assert!((7..60).contains(&at), "paused at step {at}");
    let ck = list_checkpoints(&home);
    assert_eq!(ck.len(), 1, "the paused job has a checkpoint");
    assert_eq!(ck[0]["checkpoint_id"], j.id.as_str());
    // resume: a new thread, from the checkpoint written at the pause
    let r = resume_paused(port, fake.clone()).unwrap();
    assert_eq!(r.id, j.id, "the same job");
    let done = wait_state(port, &["done", "failed"], 30);
    assert_eq!(done.state(), "done", "{}", done.status_json());
    let starts = fake.starts.lock().unwrap().clone();
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[0], 0);
    assert!(starts[1] >= 7, "the second run must start from the checkpoint, not from zero: {starts:?}");
    assert_eq!(done.status_json()["step"], 60);
    // nothing to resume any more
    assert_eq!(resume_paused(port, fake).err().map(|e| e.code), Some("err_lora_nothing_to_resume"));
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn stop_keeps_a_checkpoint_and_the_run_can_be_continued() {
    let (port, home) = (fake_port(), temp_home("stop"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let fake = Fake::new(300, 4);
    let j = launch(port, &home, fake.clone(), launch_args(&model, 20)).unwrap();
    wait_step(&j, 6, 10);
    stop(port).unwrap();
    let t0 = Instant::now();
    let s = wait_state(port, &["cancelled", "paused", "done"], 10);
    assert_eq!(s.state(), "cancelled");
    assert!(t0.elapsed() < Duration::from_secs(5), "a stop must be quick");
    assert!(s.status_json()["step"].as_u64().unwrap() < 300, "the run really stopped early");
    assert_eq!(list_checkpoints(&home).len(), 1, "nothing is lost: the checkpoint stays");
    // a stop with nothing running is an error with a code; a paused job can be stopped directly
    assert_eq!(stop(port).err().map(|e| e.code), Some("err_lora_not_running"));
    assert_eq!(pause(port).err().map(|e| e.code), Some("err_lora_not_running"));
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_checkpoint_resumes_after_the_app_was_closed() {
    let (port, home) = (fake_port(), temp_home("restart"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let fake = Fake::new(40, 6);
    let j = launch(port, &home, fake.clone(), launch_args(&model, 30)).unwrap();
    wait_step(&j, 12, 10);
    stop(port).unwrap();
    wait_state(port, &["cancelled"], 10);
    let id = j.id.clone();
    // "close the app": the registry is empty, only the files remain
    forget(port);
    assert!(current(port).is_none());
    let ck = list_checkpoints(&home);
    assert_eq!(ck.len(), 1);
    assert_eq!(ck[0]["name"], "My adapter");
    assert_eq!(ck[0]["model"], "qwen-test.gguf");
    assert!(ck[0]["step"].as_u64().unwrap() >= 5, "job.json carries the step of the last checkpoint: {}", ck[0]);
    let model2 = model.clone();
    let resolve = move |n: &str| (n == "qwen-test.gguf").then(|| model2.clone());
    // the checkpoint of a model that is not installed any more is refused with the model's name
    let gone = |_: &str| -> Option<PathBuf> { None };
    assert_eq!(resume_checkpoint(port, &home, &id, &gone, fake.clone()).err().map(|e| e.code), Some("err_lora_model_gone"));
    assert_eq!(resume_checkpoint(port, &home, "../../etc", &resolve, fake.clone()).err().map(|e| e.code), Some("err_lora_checkpoint"), "an id that is not 16 hex is never a path");
    assert_eq!(resume_checkpoint(port, &home, "0000000000000000", &resolve, fake.clone()).err().map(|e| e.code), Some("err_lora_checkpoint"));
    let r = resume_checkpoint(port, &home, &id, &resolve, fake.clone()).unwrap();
    assert_eq!(r.id, id);
    let done = wait_state(port, &["done", "failed"], 30);
    assert_eq!(done.state(), "done", "{}", done.status_json());
    let starts = fake.starts.lock().unwrap().clone();
    assert!(starts.len() == 2 && starts[1] >= 5, "the resumed run started from the checkpoint: {starts:?}");
    assert_eq!(list_adapters(&home).len(), 1);
    assert_eq!(list_adapters(&home)[0]["id"], done.status_json()["adapter_id"]);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_failing_trainer_ends_in_failed_with_a_coded_error() {
    let (port, home) = (fake_port(), temp_home("fail"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let fake = Fake::new(10, 1);
    *fake.fail.lock().unwrap() = Some("the loss is not finite at step 3".into());
    launch(port, &home, fake.clone(), launch_args(&model, 20)).unwrap();
    let s = wait_state(port, &["failed", "done"], 10);
    assert_eq!(s.state(), "failed", "a failed run must not stay \"running\"");
    let st = s.status_json();
    let code = crate::errcode::code_of(st["error"].as_str().unwrap()).unwrap();
    assert_eq!(code, "err_lora_failed");
    assert!(crate::errcode::english(st["error"].as_str().unwrap()).contains("not finite"));
    assert!(!is_busy(port), "a failed job is not busy");
    assert!(list_adapters(&home).is_empty(), "no adapter from a failed run");
    // nothing to resume from: the folder with the data is not left behind
    assert!(!s.work_path().exists());
    // a panic of the trainer is a failure, not a crash of the server
    *fake.fail.lock().unwrap() = None;
    fake.panic.store(true, Ordering::SeqCst);
    launch(port, &home, fake.clone(), launch_args(&model, 20)).unwrap();
    let s = wait_state(port, &["failed", "done"], 10);
    assert_eq!(s.state(), "failed");
    assert!(crate::errcode::english(s.status_json()["error"].as_str().unwrap()).contains("unexpectedly"));
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn adapters_and_checkpoints_are_listed_and_deleted() {
    let (port, home) = (fake_port(), temp_home("store"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let j = launch(port, &home, Fake::new(3, 1), launch_args(&model, 20)).unwrap();
    wait_state(port, &["done"], 10);
    let id = j.adapter_id.clone();
    // folders that are not ids, and folders without meta.json, are ignored
    std::fs::create_dir_all(adapters_dir(&home).join("not-an-id")).unwrap();
    std::fs::create_dir_all(adapters_dir(&home).join("0123456789abcdef")).unwrap();
    assert_eq!(list_adapters(&home).len(), 1);
    assert!(adapter_file(&home, "../x").is_none());
    assert!(adapter_meta(&home, &id).is_some());
    assert_eq!(delete_adapter(&home, "0123456789abcdef").err().map(|e| e.code), Some("err_lora_adapter_missing"));
    delete_adapter(&home, &id).unwrap();
    assert!(!adapters_dir(&home).join(&id).exists(), "the adapter folder must be gone");
    assert!(list_adapters(&home).is_empty());
    // checkpoints: delete one, refuse a bad id, refuse one that runs
    let j2 = launch(port, &home, Fake::new(500, 5), launch_args(&model, 20)).unwrap();
    wait_step(&j2, 6, 10);
    assert_eq!(delete_checkpoint(port, &home, &j2.id).err().map(|e| e.code), Some("err_lora_busy"), "the checkpoint of a running job is not deleted");
    stop(port).unwrap();
    wait_state(port, &["cancelled"], 10);
    assert_eq!(delete_checkpoint(port, &home, "zzzz").err().map(|e| e.code), Some("err_lora_checkpoint"));
    delete_checkpoint(port, &home, &j2.id).unwrap();
    assert!(list_checkpoints(&home).is_empty());
    assert!(!work_dir(&home).join(&j2.id).exists());
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn the_curve_is_thinned_and_keeps_the_validation_points_and_the_last_one() {
    let (port, home) = (fake_port(), temp_home("curve"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let j = launch(port, &home, Fake::new(1500, 0), launch_args(&model, 20)).unwrap();
    let s = wait_state(port, &["done", "failed"], 60);
    assert_eq!(s.state(), "done");
    let st = j.status_json();
    let curve = st["curve"].as_array().unwrap();
    // the fake reports a validation loss every 5 steps and those points are always kept, so only the others are bounded
    let plain = curve.iter().filter(|p| !p["valid"].is_f64()).count();
    assert!(plain <= CURVE_MAX + 1 && curve.len() < 1500, "the curve is thinned: {} points ({} without validation)", curve.len(), plain);
    assert_eq!(curve.last().unwrap()["step"], 1500, "the last point is kept");
    assert!(curve.iter().any(|p| p["valid"].is_f64()), "the validation points are kept");
    assert!(curve.windows(2).all(|w| w[0]["step"].as_u64() < w[1]["step"].as_u64()), "the steps stay in order");
    let _ = std::fs::remove_dir_all(&home);
}

// ---------------------------------------------------------------------------------------------------------------------
// Settings and estimate
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn the_modes_and_the_advanced_box_make_the_settings() {
    let f = params_for("fast", &Advanced::default()).unwrap();
    let b = params_for("balanced", &Advanced::default()).unwrap();
    let q = params_for("quality", &Advanced::default()).unwrap();
    assert!(f.rank < b.rank && b.rank < q.rank && f.epochs <= b.epochs && b.epochs < q.epochs && f.ctx < b.ctx && b.ctx < q.ctx);
    assert_eq!((b.rank, b.epochs, b.ctx, b.batch), (8, 2, 512, 4));
    assert_eq!(b.alpha, 16.0, "alpha defaults to twice the rank");
    let a = Advanced { rank: Some(16), alpha: None, lr: Some(1e-3), epochs: Some(5), ctx: Some(300), seed: Some(9), early_stop: None, gpu: false };
    let p = params_for("fast", &a).unwrap();
    assert_eq!((p.rank, p.alpha, p.lr, p.epochs, p.ctx, p.seed), (16, 32.0, 1e-3, 5, 300, 9));
    let e = params_for("turbo", &Advanced::default()).unwrap_err();
    assert_eq!(e.code, "err_lora_mode");
    for (adv, what) in [
        (Advanced { rank: Some(0), ..Default::default() }, "rank"),
        (Advanced { rank: Some(65), ..Default::default() }, "rank"),
        (Advanced { alpha: Some(0.0), ..Default::default() }, "alpha"),
        (Advanced { alpha: Some(f32::NAN), ..Default::default() }, "alpha"),
        (Advanced { lr: Some(0.5), ..Default::default() }, "lr"),
        (Advanced { lr: Some(0.0), ..Default::default() }, "lr"),
        (Advanced { epochs: Some(0), ..Default::default() }, "epochs"),
        (Advanced { epochs: Some(21), ..Default::default() }, "epochs"),
        (Advanced { ctx: Some(63), ..Default::default() }, "ctx"),
        (Advanced { ctx: Some(5000), ..Default::default() }, "ctx"),
        (Advanced { early_stop: Some(21), ..Default::default() }, "early_stop"),
    ] {
        let e = params_for("balanced", &adv).unwrap_err();
        assert_eq!((e.code, e.args[0].as_str()), ("err_lora_param", what), "{adv:?}");
    }
    let v = Advanced::from_json(&serde_json::json!({ "rank": 12, "lr": 0.0003, "epochs": 4, "seed": 5 }));
    assert_eq!((v.rank, v.epochs, v.seed, v.ctx, v.early_stop), (Some(12), Some(4), Some(5), None, None));
    let off = params_for("quality", &Advanced::from_json(&serde_json::json!({ "early_stop": 0 }))).unwrap();
    assert_eq!(off.early_stop, 0, "0 switches it off");
    assert_eq!(params_from_json(&params_json(&off)), Some(off));
    // on by default, and too patient to touch any of the three modes
    for m in MODES {
        let q = params_for(m, &Advanced::default()).unwrap();
        assert!(q.early_stop > 0 && q.epochs <= 1 + q.early_stop, "{m}: {q:?}");
    }
    assert_eq!(params_from_json(&params_json(&p)), Some(p));
}

#[test]
fn the_estimate_follows_the_measured_run_and_refuses_what_does_not_fit() {
    // D339: 303 positions, 65 counted, 4 threads, 1 epoch, no validation: 34.9 s measured; the arithmetic must land near it
    let mut ins = inspect_like_qwen05(1);
    ins.tokens = 303;
    ins.counted = 65;
    let p = Params { rank: 8, alpha: 16.0, lr: 5e-4, epochs: 1, ctx: 512, batch: 2, seed: 7, early_stop: 0 };
    let s = run_seconds(&ins, &p, 0.0, false);
    assert!((s - 34.9).abs() < 4.0, "the estimate for the measured run is {s:.1} s, the run took 34.9 s");
    // proportional to the epochs, to the positions, and a third more with checkpointed layers
    let p3 = Params { epochs: 3, ..p.clone() };
    assert!((run_seconds(&ins, &p3, 0.0, false) / s - 3.0).abs() < 1e-9);
    assert!((run_seconds(&ins, &p, 0.0, true) / s - CKPT_FACTOR).abs() < 1e-9);
    let mut big = ins.clone();
    big.tokens *= 10;
    big.counted *= 10;
    assert!((run_seconds(&big, &p, 0.0, false) / s - 10.0).abs() < 1e-6);
    // half the threads, double the time (inside the clamp)
    let mut slow = ins.clone();
    slow.threads = 2;
    assert!((run_seconds(&slow, &p, 0.0, false) / s - 2.0).abs() < 1e-9);
    // a model twice as heavy costs more
    let mut heavy = ins.clone();
    heavy.layer_params *= 2;
    assert!(run_seconds(&heavy, &p, 0.0, false) > 1.6 * s);

    // the verdicts: ok / slow / hopeless by time, no by memory
    let machine = (16_000u64, Some(12_000u64));
    let ok = estimate(&{ let mut i = inspect_like_qwen05(200); i.tokens = 6000; i.counted = 1300; i }, &p, 0.1, machine.0, machine.1);
    assert_eq!((ok.level, ok.text_key), ("ok", "lora_verdict_ok"), "{ok:?}");
    assert!(!ok.ckpt_layers && ok.mem_mb == 1536, "{ok:?}");
    let slow_ins = { let mut i = inspect_like_qwen05(5000); i.tokens = 600_000; i.counted = 130_000; i };
    let slow_v = estimate(&slow_ins, &p, 0.1, machine.0, machine.1);
    assert!(matches!(slow_v.level, "slow" | "hopeless"), "{slow_v:?}");
    let hopeless = estimate(&slow_ins, &Params { epochs: 20, ..p.clone() }, 0.1, machine.0, machine.1);
    assert_eq!(hopeless.level, "hopeless", "{hopeless:?}");
    assert!(hopeless.vars["time"].as_str().unwrap().contains("days") || hopeless.vars["time"].as_str().unwrap().contains(" h"));
    // memory: plain does not fit but with checkpointed layers it does
    let tight = estimate(&inspect_like_qwen05(200), &p, 0.1, 3000, Some(1900));
    assert!(tight.ckpt_layers && tight.level != "no", "{tight:?}");
    // nothing fits: a clear no, with a smaller context proposed when one fits
    let nofit = estimate(&inspect_like_qwen05(200), &p, 0.1, 2400, Some(1300));
    assert_eq!((nofit.level, nofit.text_key), ("no", "lora_verdict_nofit"), "a computer that cannot hold the training must be told so: {nofit:?}");
    assert!(nofit.vars["need"].is_string() && nofit.vars["free"].is_string());
    assert_eq!(nofit.ctx_proposal, Some(256), "the largest shorter context that fits is proposed: {nofit:?}");
    // no answer inside the context: no
    let mut none = inspect_like_qwen05(10);
    none.counted = 0;
    assert_eq!(estimate(&none, &p, 0.1, 16_000, Some(12_000)).text_key, "lora_verdict_noanswers");
    // the time text is readable
    assert_eq!(fmt_dur(30.0), "1 min");
    assert_eq!(fmt_dur(3600.0), "60 min");
    assert_eq!(fmt_dur(2.0 * 3600.0), "2.0 h");
    assert_eq!(fmt_dur(72.0 * 3600.0), "3.0 days");
}

#[test]
fn datasets_wait_between_the_preview_and_the_start_and_are_kept_per_server() {
    let (a, b) = (fake_port(), fake_port());
    let mk = |id: &str| Dataset { id: id.to_string(), name: "n".into(), kind: "jsonl".into(), examples: examples(30), warnings: vec![], chars: 1 };
    store_dataset(a, mk("aaaa"));
    store_dataset(b, mk("bbbb"));
    assert!(find_dataset(a, "aaaa").is_some() && find_dataset(b, "bbbb").is_some());
    assert!(find_dataset(a, "bbbb").is_none(), "another server's data is not visible");
    for i in 0..DATA_KEEP + 1 {
        store_dataset(a, mk(&format!("d{i}")));
    }
    assert!(find_dataset(a, "aaaa").is_none(), "the oldest data of a server is dropped past the limit");
    assert!(find_dataset(a, &format!("d{}", DATA_KEEP)).is_some());
    assert!(find_dataset(b, "bbbb").is_some());
    let d = find_dataset(a, "d0").or_else(|| find_dataset(a, "d1")).unwrap();
    let (t, v) = split(&d, 3);
    assert_eq!((t.len(), v.len()), (27, 3));
    assert_eq!(split(&d, 3).1, v, "deterministic");
}

/// The conversations of a training and its job file are for the person who runs Buriti only.
#[cfg(unix)]
#[test]
fn a63_the_job_files_are_for_this_person_only() {
    use std::os::unix::fs::PermissionsExt;
    let home = temp_home("a63mode");
    let f = home.join("data.json");
    std::fs::write(&f, "old").unwrap();
    std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o644)).unwrap();
    write_json(&f, &serde_json::json!({ "train": ["x"] })).unwrap();
    assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(read_json(&f).unwrap()["train"][0], "x", "the file is replaced whole");
    let _ = std::fs::remove_dir_all(&home);
}
