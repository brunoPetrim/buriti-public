//! Tests of what comes back after a restart of the program (round a74, the follow-up of DS-8e): the state file of a run
//! (`saved.rs`), the restore (`restore_from_disk`, `job_from_saved`) and the resume of a restored run, over real HTTP.
//!
//! Two kinds of runner. The tests of the state file and of the screen's data use NO runner (the state is written by hand). The
//! two tests that compare bits use the REAL driver (`run::run`) in this process, on a model of about 25 thousand parameters (the
//! plan of `tests_run.rs`, 20 steps, a checkpoint every 5): the job of the screen asks for the size `tiny`, and the runner of the
//! test swaps the plan for the small one, in every session alike. "The program restarts" is `forget_port`: the job in memory is
//! forgotten and the next request looks at the disk, which is all a new process would have.
//!
//! Planted bugs (`BURITI_PLANT_A74_TTRES=<n>`, test builds only, read once per process), each caught:
//!   1  the disk is never looked at                       -> a74_ttres_a_paused_run_comes_back_and_ends_with_the_same_bits (and the others over HTTP)
//!   2  a run whose program died comes back as running    -> a74_ttres_a_killed_run_comes_back_interrupted_and_ends_with_the_same_bits, a74_ttres_the_screen_data_of_a_restored_run
//!   3  the hash of the state file is not checked         -> a74_ttres_damaged_state_files_are_refused_and_hide_nothing
//!   4  one damaged file hides the other runs             -> a74_ttres_damaged_state_files_are_refused_and_hide_nothing
//!   5  the loss curve is not restored                    -> a74_ttres_a_paused_run_comes_back_and_ends_with_the_same_bits, a74_ttres_the_screen_data_of_a_restored_run
//!   6  a restored run starts again instead of continuing -> a74_ttres_a_paused_run_comes_back_and_ends_with_the_same_bits
//!   7  nothing is written at a pause                     -> a74_ttres_a_paused_run_comes_back_and_ends_with_the_same_bits
//!   8  the seed is not restored                          -> a74_ttres_a_paused_run_comes_back_and_ends_with_the_same_bits, a74_ttres_the_screen_data_of_a_restored_run
//!   9  a state file is accepted in another run's folder  -> a74_ttres_damaged_state_files_are_refused_and_hide_nothing
//!   10 a stop of an interrupted run does nothing         -> a74_ttres_the_screen_data_of_a_restored_run
//!   11 the damaged state files are not counted           -> a74_ttres_damaged_state_files_are_refused_and_hide_nothing
//!   12 the step of the checkpoint is ignored             -> a74_ttres_the_screen_data_of_a_restored_run
//! Every test that touches a job takes the serial lock of the trainings (`rig_with` -> `lora_job::tests::temp_home`). The runner of
//! the tests never waits without a limit (60 s). None of this ever ran (round a74: written and checked by reading).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::super::super::saved::{self, Saved, STATE_FILE};
use super::super::*;
use super::*;
use crate::tinytrain::tests_run::{micro_plan, TEXT_LONG};

const STEPS: u64 = 20;

// ------------------------------------------------------------------------------------------------ the real driver as the runner

/// Runs the driver itself in this process with the small plan of `tests_run.rs`. `hold_at` (0 = never): in the FIRST session of a
/// run the runner waits after the line of that step, until `release` or 60 seconds, so that the test can act at a known step.
struct RealRunner {
    hold_at: AtomicU64,
    held: AtomicBool,
    release: AtomicBool,
    specs: Mutex<Vec<Spec>>,
}

impl RealRunner {
    fn new() -> Arc<RealRunner> {
        Arc::new(RealRunner { hold_at: AtomicU64::new(0), held: AtomicBool::new(false), release: AtomicBool::new(false), specs: Mutex::new(Vec::new()) })
    }
    fn arm(&self, step: u64) {
        self.held.store(false, Ordering::SeqCst);
        self.release.store(false, Ordering::SeqCst);
        self.hold_at.store(step, Ordering::SeqCst);
    }
    async fn wait_held(&self) {
        let t0 = Instant::now();
        while !self.held.load(Ordering::SeqCst) {
            assert!(t0.elapsed() < Duration::from_secs(60), "the run never reached the step where the test holds it");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    fn last(&self) -> Spec {
        self.specs.lock().unwrap().last().cloned().expect("a session was started")
    }
}

impl Runner for RealRunner {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        self.specs.lock().unwrap().push(spec.clone());
        let mut s = spec.clone();
        let mut plan = micro_plan(258, STEPS);
        plan.name = spec.plan.name.clone();
        s.plan = plan;
        s.min_free_mb = 0;
        let hold = if spec.resume { 0 } else { self.hold_at.load(Ordering::SeqCst) };
        crate::tinytrain::run::run(&s, cancel, &mut |u: &Update| {
            on(u);
            if let Update::Step(st) = u {
                if hold != 0 && st.step == hold {
                    self.held.store(true, Ordering::SeqCst);
                    let t0 = Instant::now();
                    while !self.release.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(60) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
            }
        })
    }
}

/// A server whose runs are done by the real driver, with the state file written every 5 steps (the checkpoints of the small plan).
async fn real_rig() -> (Rig, Arc<RealRunner>) {
    let r = rig_with(Mode::Train, 0).await;
    let real = RealRunner::new();
    OVERRIDES.lock().unwrap().push((r.port, real.clone()));
    TEST_SAVE_EVERY.lock().unwrap().push((r.port, 5));
    (r, real)
}

fn long_text(r: &Rig) -> String {
    let p = r.dir.join("texts").join("long.txt");
    std::fs::write(&p, TEXT_LONG).unwrap();
    p.display().to_string()
}

fn curve_of(run: &Value) -> Vec<(u64, f64)> {
    run["curve"].as_array().expect("a curve").iter().map(|p| (p[0].as_u64().unwrap(), p[1].as_f64().unwrap())).collect()
}

fn steps_of(run: &Value) -> Vec<u64> {
    curve_of(run).iter().map(|p| p.0).collect()
}

/// The same points; the losses may differ in their last bits (a number that went through the text of the state file).
fn same_curve(a: &[(u64, f64)], b: &[(u64, f64)], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: {a:?} against {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!(x.0 == y.0 && (x.1 - y.1).abs() <= 1e-9 * x.1.abs().max(1.0), "{what}: {x:?} against {y:?}");
    }
}

fn model_bytes(r: &Rig, id: &str) -> Vec<u8> {
    std::fs::read(models_dir(r.home()).join(id).join(model_file_name("tiny"))).expect("the model file of a finished run")
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().filter_map(|e| e.ok()) {
        std::fs::copy(e.path(), to.join(e.file_name())).unwrap_or_else(|x| panic!("copying {:?}: {x}", e.file_name()));
    }
}

/// "The program was closed and started again": nothing of the job is left in memory.
fn restart(r: &Rig) {
    forget_port(r.port);
}

/// A whole run that never stops; its model id and the bytes of its file.
async fn uninterrupted(r: &Rig, real: &RealRunner, file: &str) -> (String, Vec<u8>) {
    real.arm(0);
    let (c, v) = r.call("POST", "/start", Some(r.body(file, STEPS))).await;
    assert_eq!(c, 200, "{v}");
    let done = r.wait(&["done"], 120).await;
    assert_eq!(steps_of(&done["run"]), (1..=STEPS).collect::<Vec<u64>>());
    let id = done["run"]["model_id"].as_str().unwrap().to_string();
    let bytes = model_bytes(r, &id);
    assert!(bytes.len() > 1000 && bytes.starts_with(b"GGUF"), "the real driver wrote a model file");
    (id, bytes)
}

// ------------------------------------------------------------------------------------------------ pause, restart, resume

/// A run is paused at step 7, the program "restarts", the run is there again with its settings and its curve, and continued it
/// ends with the SAME BYTES of model file as the run that never stopped. Catches plants 1, 5, 6, 7 and 8.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a74_ttres_a_paused_run_comes_back_and_ends_with_the_same_bits() {
    let (r, real) = real_rig().await;
    let file = long_text(&r);
    let (id_a, bytes_a) = uninterrupted(&r, &real, &file).await;

    real.arm(7);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, STEPS))).await;
    assert_eq!(c, 200, "{v}");
    real.wait_held().await;
    let (c, v) = r.call("POST", "/pause", None).await;
    assert_eq!(c, 200, "{v}");
    real.release.store(true, Ordering::SeqCst);
    let paused = r.wait(&["paused"], 60).await;
    assert_eq!((paused["run"]["step"].as_u64(), paused["run"]["restored"].as_bool()), (Some(7), Some(false)), "{paused}");
    let before = curve_of(&paused["run"]);
    assert_eq!(before.iter().map(|p| p.0).collect::<Vec<_>>(), (1..=7).collect::<Vec<u64>>());
    let id_b = r.work_folders()[0].clone();
    assert_ne!(id_a, id_b);
    let work = work_root(r.home()).join(&id_b);
    // on disk: the state of a paused run, whole, and no temporary file
    // the screen says "paused" a moment before the state file is rewritten: wait for the file, with a limit
    let mut on_disk = saved::read(&work).expect("the state file of the paused run");
    for _ in 0..100 {
        if on_disk.status == "paused" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        if let Ok(s) = saved::read(&work) {
            on_disk = s;
        }
    }
    assert_eq!((on_disk.status.as_str(), on_disk.paused_for.as_deref(), on_disk.step, on_disk.steps, on_disk.seed, on_disk.size.as_str()), ("paused", Some("user"), 7, STEPS, 7, "tiny"));
    assert_eq!((on_disk.id.as_str(), on_disk.text.as_str(), on_disk.curve.len()), (id_b.as_str(), file.as_str(), 7));
    assert!(!work.join(format!("{STATE_FILE}.tmp")).exists(), "a temporary state file was left");

    restart(&r);
    assert!(!is_running_on(r.port), "after a restart nothing runs");
    let back = r.status().await;
    let run = &back["run"];
    assert_eq!(run["status"].as_str(), Some("paused"), "a paused run must come back paused after a restart: {back}");
    assert_eq!((run["restored"].as_bool(), run["can_resume"].as_bool(), run["paused_for"].as_str()), (Some(true), Some(true), Some("user")));
    assert_eq!((run["step"].as_u64(), run["steps"].as_u64(), run["seed"].as_u64(), run["size"].as_str()), (Some(7), Some(STEPS), Some(7), Some("tiny")));
    assert_eq!((run["name"].as_str(), run["file"].as_str()), (paused["run"]["name"].as_str(), paused["run"]["file"].as_str()));
    assert!(run["wanted"].is_null() && run["error"].is_null() && run["eta_s"].is_null() && run["model_id"].is_null());
    same_curve(&curve_of(run), &before, "the curve after the restart");
    assert_eq!(run["loss"].as_f64().map(|x| (x - before[6].1).abs() < 1e-9), Some(true), "the last loss is the one of step 7");
    assert_eq!(back["damaged"].as_u64(), Some(0));
    assert!(!is_running_on(r.port) && !crate::lora_train_api::other_busy(r.port), "a run that waits after a restart holds nothing");
    assert_eq!(back["models"].as_array().map(|a| a.len()), Some(1), "only the finished run is a model");

    let sessions = real.specs.lock().unwrap().len();
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!(c, 200, "{v}");
    assert_eq!(v["run"]["restored"].as_bool(), Some(false), "a continued run is no longer `found on disk`");
    let done = r.wait(&["done"], 120).await;
    assert_eq!(real.specs.lock().unwrap().len(), sessions + 1);
    let spec = real.last();
    assert!(spec.resume, "the restored run must continue its checkpoint");
    assert_eq!((spec.seed, spec.steps, spec.plan.name.as_str(), spec.text.display().to_string()), (7, STEPS, "tiny", file.clone()));
    assert_eq!((&spec.work, &spec.out), (&work, &models_dir(r.home()).join(&id_b).join(model_file_name("tiny"))));
    assert_eq!(steps_of(&done["run"]), (1..=STEPS).collect::<Vec<u64>>(), "one curve of the two sessions, no step twice, none missing");
    same_curve(&curve_of(&done["run"])[..7], &before, "the first seven points are the ones from before the restart");
    assert_eq!(done["run"]["model_id"].as_str(), Some(id_b.as_str()));
    assert!(model_bytes(&r, &id_b) == bytes_a, "the run that was paused, found again after a restart and continued does not end with the bytes of the run that never stopped");
    assert!(r.work_folders().is_empty(), "the folder of the finished run is removed (and its state file with it)");
    // nothing comes back after the next restart
    restart(&r);
    let after = r.status().await;
    assert!(after["run"].is_null() && after["models"].as_array().unwrap().len() == 2, "{after}");
}

// ------------------------------------------------------------------------------------------------ the program dies

/// The folder of a run as a kill of the program at step 12 leaves it (state file of step 10, saying `training`; checkpoint of step
/// 10) is found at the next start: the run is INTERRUPTED, never running, shows step 10 and the curve to there, and continued it
/// ends with the same bytes as the run that never stopped. Catches plants 1, 2 and 6.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a74_ttres_a_killed_run_comes_back_interrupted_and_ends_with_the_same_bits() {
    let (r, real) = real_rig().await;
    let file = long_text(&r);
    let (_, bytes_a) = uninterrupted(&r, &real, &file).await;

    real.arm(12);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, STEPS))).await;
    assert_eq!(c, 200, "{v}");
    real.wait_held().await;
    let id = r.work_folders()[0].clone();
    let work = work_root(r.home()).join(&id);
    // what a kill at this moment leaves on disk
    let backup = r.dir.join("killed");
    copy_dir(&work, &backup);
    let left = saved::read(&work).expect("the state file of a run at work");
    assert_eq!((left.status.as_str(), left.step, left.curve.len()), ("training", 10, 10), "the state on disk is the one of the last checkpoint");
    // end the run of this process (the test has no way to kill the program), then put the folder back as the kill left it
    let (c, _) = r.call("POST", "/stop", None).await;
    assert_eq!(c, 200);
    real.release.store(true, Ordering::SeqCst);
    r.wait(&["stopped"], 60).await;
    assert!(r.work_folders().is_empty() && r.model_folders().len() == 1, "the stopped run left its folders");
    copy_dir(&backup, &work);

    restart(&r);
    let back = r.status().await;
    let run = &back["run"];
    assert_eq!(run["status"].as_str(), Some("interrupted"), "a run whose program died must come back as interrupted: {back}");
    assert!(!is_running_on(r.port), "an interrupted run counts as running");
    assert_eq!((run["restored"].as_bool(), run["can_resume"].as_bool(), run["step"].as_u64(), run["steps"].as_u64()), (Some(true), Some(true), Some(10), Some(STEPS)));
    assert!(run["wanted"].is_null() && run["paused_for"].is_null() && run["tokens_per_s"].is_null());
    assert_eq!(steps_of(run), (1..=10).collect::<Vec<u64>>());
    same_curve(&curve_of(run), &left.curve, "the curve of the interrupted run");
    // a pause of a run that is not at work changes nothing
    let (c, v) = r.call("POST", "/pause", None).await;
    assert_eq!((c, v["run"]["status"].as_str()), (200, Some("interrupted")));

    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!(c, 200, "{v}");
    let done = r.wait(&["done"], 120).await;
    assert!(real.last().resume, "the interrupted run must continue its checkpoint");
    assert_eq!(steps_of(&done["run"]), (1..=STEPS).collect::<Vec<u64>>(), "steps 11 and 12 were computed before the kill and again after it, and are there once");
    assert!(model_bytes(&r, &id) == bytes_a, "the run that was killed at step 12 and continued from its checkpoint does not end with the bytes of the run that never stopped");
    assert!(r.work_folders().is_empty());
}

// ------------------------------------------------------------------------------------------------ state written by hand

fn a_saved(id: &str, status: &str, step: u64) -> Saved {
    Saved {
        id: id.to_string(),
        status: status.to_string(),
        paused_for: if status == "paused" { Some("memory".to_string()) } else { None },
        size: "tiny".to_string(),
        text: "/texts/stories.txt".to_string(),
        name: "my tiny model".to_string(),
        seed: 7,
        steps: 40,
        threads: 2,
        step,
        loss: (step > 0).then(|| 10.0 - step as f64 * 0.25),
        heldout: (step >= 10).then_some(6.5),
        curve: (1..=step).map(|s| (s, 10.0 - s as f64 * 0.25)).collect(),
        heldout_curve: if step >= 10 { vec![(10, 6.5)] } else { Vec::new() },
        stride: 1,
        samples: (1..=step / 5).filter(|k| k + 6 > step / 5).map(|k| SampleView { step: k * 5, greedy: format!("greedy {}", k * 5), sampled: format!("drawn {}", k * 5) }).collect(),
        error: None,
        updated: 1000,
    }
}

/// The folder of a run with its state file and, when `ckpt_step` is given, a file that starts like a checkpoint of that step.
fn put_run(home: &Path, s: &Saved, ckpt_step: Option<u64>) -> std::path::PathBuf {
    let work = work_root(home).join(&s.id);
    std::fs::create_dir_all(&work).unwrap();
    saved::write(&work, s).expect("writing a state file");
    if let Some(k) = ckpt_step {
        let mut b = b"BTINYCK1".to_vec();
        for x in [0x1234u64, k, 0, 0] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(checkpoint_path(&work), b).unwrap();
    }
    work
}

/// What the screen is given for a run found on disk, for every state a run can be saved in; the step of the checkpoint decides what
/// is shown; a stop removes everything. No runner is used. Catches plants 2, 5, 8, 10 and 12.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a74_ttres_the_screen_data_of_a_restored_run() {
    let r = rig_with(Mode::Train, 0).await;
    let id = "00000000000000a1";
    // every state in which a child was at work comes back as interrupted, and the header of the checkpoint is read
    for st in ["starting", "preparing", "training", "exporting"] {
        assert_eq!(super::super::super::optim::checkpoint_step(&checkpoint_path(&put_run(r.home(), &a_saved(id, st, 10), Some(10)))), Some(10));
        let j = job_from_saved(r.home(), r.port, a_saved(id, st, 10)).expect("a job");
        let v = view_json(&j);
        assert_eq!((v["status"].as_str(), v["restored"].as_bool(), v["can_resume"].as_bool()), (Some("interrupted"), Some(true), Some(true)), "saved as {st}: {v}");
    }
    // the state file is newer than the checkpoint by 4 steps (a kill at step 14, checkpoint of step 10): the screen shows step 10
    put_run(r.home(), &a_saved(id, "training", 14), Some(10));
    restart(&r);
    let s = r.status().await;
    let run = &s["run"];
    assert_eq!(run["status"].as_str(), Some("interrupted"), "{s}");
    assert_eq!((run["step"].as_u64(), run["steps"].as_u64(), run["seed"].as_u64(), run["size"].as_str(), run["name"].as_str()), (Some(10), Some(40), Some(7), Some("tiny"), Some("my tiny model")), "the run continues from its checkpoint: {s}");
    assert_eq!(steps_of(run), (1..=10).collect::<Vec<u64>>(), "the points after the checkpoint are computed again, so they are not shown");
    assert_eq!((run["loss"].as_f64(), run["heldout"].as_f64()), (Some(7.5), Some(6.5)));
    assert_eq!(run["heldout_curve"], json!([[10, 6.5]]));
    assert_eq!(run["samples"].as_array().unwrap().iter().map(|x| x["step"].as_u64().unwrap()).collect::<Vec<_>>(), vec![5, 10]);
    assert_eq!((run["file"].as_str().map(|f| f.contains("stories.txt")), run["phase"].as_str(), run["restored"].as_bool()), (Some(true), Some(""), Some(true)));
    assert!(run["paused_for"].is_null() && run["wanted"].is_null() && run["error"].is_null() && run["model_id"].is_null() && run["eta_s"].is_null());
    assert!(models_dir(r.home()).join(id).is_dir(), "the folder of the model is there again for the continued run");
    // a stop of the interrupted run removes its folders, at once
    let (c, v) = r.call("POST", "/stop", None).await;
    assert_eq!((c, v["run"]["status"].as_str(), v["run"]["can_resume"].as_bool()), (200, Some("stopped"), Some(false)), "{v}");
    assert!(r.work_folders().is_empty() && r.model_folders().is_empty(), "a discarded run left {:?} {:?}", r.work_folders(), r.model_folders());
    let (c, v) = r.call("POST", "/resume", None).await;
    assert_eq!((c, code(&v)), (400, "err_tt_nothing"), "{v}");
    restart(&r);
    assert!(r.status().await["run"].is_null(), "a discarded run came back");

    // no checkpoint (it is gone, or the program died while the text was prepared): the run starts again, so no step and no curve is shown
    put_run(r.home(), &a_saved(id, "training", 10), None);
    restart(&r);
    let s = r.status().await;
    assert_eq!((s["run"]["status"].as_str(), s["run"]["step"].as_u64(), s["run"]["can_resume"].as_bool(), s["run"]["curve"].as_array().map(|a| a.len())), (Some("interrupted"), Some(0), Some(true), Some(0)), "{s}");
    r.call("POST", "/stop", None).await;

    // a paused run keeps its reason; a failed run keeps its error and can continue only with a checkpoint
    put_run(r.home(), &a_saved(id, "paused", 10), Some(10));
    restart(&r);
    let s = r.status().await;
    assert_eq!((s["run"]["status"].as_str(), s["run"]["paused_for"].as_str(), s["run"]["step"].as_u64()), (Some("paused"), Some("memory"), Some(10)), "{s}");
    r.call("POST", "/stop", None).await;
    let mut failed = a_saved(id, "failed", 10);
    failed.error = Some("the text file changed".to_string());
    put_run(r.home(), &failed, Some(10));
    restart(&r);
    let s = r.status().await;
    assert_eq!((s["run"]["status"].as_str(), s["run"]["error"].as_str(), s["run"]["can_resume"].as_bool()), (Some("failed"), Some("the text file changed"), Some(true)), "{s}");
    // a start replaces the run that waits: its folders go, and nothing of it comes back
    let file = r.text("a.txt", 4000);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 5))).await;
    assert_eq!(c, 200, "{v}");
    let done = r.wait(&["done"], 30).await;
    assert_eq!(done["run"]["restored"].as_bool(), Some(false));
    assert!(r.work_folders().is_empty() && !models_dir(r.home()).join(id).exists(), "the replaced run left its folders");

    // a run that had in fact finished (its model and its description are there, the work folder was not removed yet) is not shown again
    let done_id = done["run"]["model_id"].as_str().unwrap().to_string();
    let leftover = put_run(r.home(), &a_saved(&done_id, "exporting", 40), Some(40));
    restart(&r);
    let s = r.status().await;
    assert!(s["run"].is_null() && !leftover.exists() && s["models"].as_array().unwrap().len() == 1, "{s}");
}

// ------------------------------------------------------------------------------------------------ damaged files

/// A zeroed, cut, foreign, altered or misplaced state file is refused with a text, never a panic, and the good run beside it is
/// still found and shown; the screen is told how many were left out. Catches plants 3, 4, 9 and 11.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a74_ttres_damaged_state_files_are_refused_and_hide_nothing() {
    let r = rig_with(Mode::Train, 0).await;
    let home = r.home().to_path_buf();
    let good = a_saved("00000000000000a1", "paused", 10);
    let bytes = saved::encode(&good).unwrap();
    let text = String::from_utf8(bytes.clone()).unwrap();

    // the bytes: round trip, then every way the file can be wrong
    assert_eq!(saved::decode(&bytes, &good.id).unwrap(), good);
    let altered = text.replacen("\"seed\":7", "\"seed\":8", 1);
    assert_ne!(altered, text, "the test must change a number inside the file");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("zeroed", vec![0u8; bytes.len()]),
        ("half zeroed", [&bytes[..bytes.len() / 2], &vec![0u8; bytes.len() - bytes.len() / 2][..]].concat()),
        ("cut in the middle", bytes[..bytes.len() / 2].to_vec()),
        ("cut by one byte", bytes[..bytes.len() - 1].to_vec()),
        ("only the header", text.split('\n').next().unwrap().as_bytes().to_vec()),
        ("another program", b"{\"hello\": \"world\"}\n".to_vec()),
        ("not text", vec![0xff, 0xfe, 0x00, 0x41]),
        ("a checkpoint", b"BTINYCK1\0\0\0\0\0\0\0\0".to_vec()),
        ("a bad hash", text.replacen("BURITI-TINYTRAIN-RUN ", "BURITI-TINYTRAIN-RUN x", 1).into_bytes()),
        ("one number altered", altered.clone().into_bytes()),
    ];
    for (what, b) in &cases {
        let got = std::panic::catch_unwind(|| saved::decode(b, &good.id));
        match got {
            Ok(Err(e)) => assert!(!e.is_empty() && e.is_ascii(), "{what}: {e}"),
            Ok(Ok(_)) => panic!("a state file that is {what} was accepted"),
            Err(_) => panic!("a state file that is {what} made the reader panic"),
        }
    }
    assert!(saved::decode(&bytes, "00000000000000b2").is_err(), "a state file was accepted in the folder of another run");
    // a file with the right hash whose fields break the limits of the program
    let wrong = |f: &dyn Fn(&mut Saved)| {
        let mut s = good.clone();
        f(&mut s);
        saved::decode(&saved::encode(&s).unwrap(), &s.id)
    };
    assert!(wrong(&|s| s.step = s.steps + 1).is_err(), "more steps done than asked");
    assert!(wrong(&|s| s.steps = 0).is_err() && wrong(&|s| s.steps = MAX_STEPS + 1).is_err());
    assert!(wrong(&|s| s.size = "huge".into()).is_err() && wrong(&|s| s.status = "done".into()).is_err() && wrong(&|s| s.status = "stopped".into()).is_err());
    assert!(wrong(&|s| s.curve = vec![(3, 1.0), (2, 1.0)]).is_err() && wrong(&|s| s.curve = vec![(41, 1.0)]).is_err() && wrong(&|s| s.stride = 0).is_err());
    assert!(wrong(&|s| s.curve = (1..=MAX_POINTS as u64 + 1).map(|i| (i, 1.0)).collect()).is_err(), "a curve past the limit of the screen");
    assert!(wrong(&|s| s.text = " ".into()).is_err() && wrong(&|s| s.paused_for = Some("mood".into())).is_err() && wrong(&|s| s.id = "../x".into()).is_err());
    assert!(wrong(&|s| s.name = "another name".into()).is_ok(), "a valid change is accepted");

    // on disk: writing is whole or nothing
    let missing = work_root(&home).join("00000000000000ff");
    assert!(saved::write(&missing, &good).is_err() && !missing.exists(), "a state file must not bring back the folder of a removed run");
    let work = work_root(&home).join(&good.id);
    std::fs::create_dir_all(&work).unwrap();
    saved::write(&work, &good).unwrap();
    // what a freeze in the middle of the NEXT write leaves: a zeroed temporary file beside the good one
    std::fs::write(work.join(format!("{STATE_FILE}.tmp")), vec![0u8; 300]).unwrap();
    assert_eq!(saved::read(&work).unwrap(), good, "the last whole state is still read");
    let mut newer = good.clone();
    newer.step = 12;
    newer.curve.push((12, 7.0));
    saved::write(&work, &newer).unwrap();
    assert_eq!(saved::read(&work).unwrap(), newer);
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 1, "only the state file is left after a write");
    saved::write(&work, &good).unwrap();

    // five damaged folders beside the good one
    let put = |id: &str, b: &[u8]| {
        let d = work_root(&home).join(id);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(STATE_FILE), b).unwrap();
    };
    put("00000000000000c1", &vec![0u8; bytes.len()]);
    put("00000000000000c2", &bytes[..bytes.len() / 2]);
    put("00000000000000c3", b"not a state file at all");
    put("00000000000000c4", &bytes); // the file of another run, copied here
    put("00000000000000c5", altered.as_bytes());
    std::fs::create_dir_all(work_root(&home).join("00000000000000c6")).unwrap(); // a folder with no state file is not counted
    let found = saved::scan(&home);
    assert_eq!(found.runs, vec![good.clone()], "the good run must be found beside the damaged ones, and only it");
    assert_eq!(found.damaged.iter().map(|d| d.0.as_str()).collect::<Vec<_>>(), vec!["00000000000000c1", "00000000000000c2", "00000000000000c3", "00000000000000c4", "00000000000000c5"]);
    assert!(found.damaged.iter().all(|d| !d.1.is_empty()), "every refusal says why");
    // two good runs: the newest first
    let mut second = a_saved("00000000000000a2", "paused", 5);
    second.updated = 2000;
    put_run(&home, &second, None);
    assert_eq!(saved::scan(&home).runs.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), vec!["00000000000000a2", "00000000000000a1"]);
    std::fs::remove_dir_all(work_root(&home).join(&second.id)).unwrap();

    // over HTTP: the good run is shown and the screen is told that five were left out
    restart(&r);
    let s = r.status().await;
    assert_eq!((s["run"]["status"].as_str(), s["run"]["name"].as_str(), s["run"]["restored"].as_bool()), (Some("paused"), Some("my tiny model"), Some(true)), "{s}");
    assert_eq!(s["damaged"].as_u64(), Some(5), "{s}");
    // a start cleans the work folders: nothing is damaged any more
    let (c, _) = r.call("POST", "/stop", None).await;
    assert_eq!(c, 200);
    let file = r.text("a.txt", 4000);
    let (c, v) = r.call("POST", "/start", Some(r.body(&file, 5))).await;
    assert_eq!(c, 200, "{v}");
    let done = r.wait(&["done"], 30).await;
    assert_eq!(done["damaged"].as_u64(), Some(0), "{done}");
    assert!(r.work_folders().is_empty());
}
