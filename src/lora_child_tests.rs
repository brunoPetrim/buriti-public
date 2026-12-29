//! Tests of the LoRA training child (A25-LORACHILD): the JSON-lines protocol (pure), the job file, and the parent against a STAND-IN child:
//! the test executable itself started with a filter that selects `stand_in` and an environment variable that says what to play (finish,
//! crash, hang, pause, garbage, error). Planted bugs (`BURITI_PLANT_A25_LORACHILD=<n>`) and the test that must fail:
//!   1 a cancel (pause/stop) is never sent to the child   -> a_pause_reaches_the_child_and_ends_with_its_checkpoint
//!   2 the progress lines never reach the job             -> a_clean_run_reports_its_progress_and_the_end
//!   3 a child that crashed counts as done                -> a_crashing_child_is_an_error_and_the_app_goes_on, a_job_whose_child_crashes_fails_and_the_next_one_runs
//!   4 the child is left running after a timeout          -> a_hung_child_is_killed_and_does_not_outlive_the_run
//!   5 a crash of a one-shot job counts as an answer      -> a_crash_in_inspect_or_compare_is_an_error
//!   6 compare runs inside the app                        -> compare_runs_in_the_child
//!   7 inspect runs inside the app                        -> inspect_runs_in_the_child
//!   8 the memory ladder is lost on the way back          -> inspect_runs_in_the_child
//! And `BURITI_PLANT_A27_F126=1` (a dead comparison or data check uses the training message) -> a_crash_in_inspect_or_compare_is_an_error

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use super::*;
use crate::lora_job::{params_for, Advanced};

const MODE: &str = "BURITI_TEST_LORA_CHILD_MODE";
const ALIVE: &str = "BURITI_TEST_LORA_ALIVE";

// ---------------------------------------------------------------------------------------------------------------------
// The stand-in child
// ---------------------------------------------------------------------------------------------------------------------

fn upd(step: u64, checkpoint: bool) -> Update {
    Update { phase: "training", step, steps: 10, epoch: 1, epochs: 2, loss_train: Some(3.0 - step as f64 * 0.1), loss_valid: if checkpoint { Some(3.1) } else { None }, tokens_per_s: 50.0, eta_s: Some(10 - step), checkpoint, valid_fresh: checkpoint, best_epoch: checkpoint as u64, best_loss: if checkpoint { Some(3.1) } else { None } }
}

fn kept() -> crate::lora_job::Kept {
    crate::lora_job::Kept { epoch: 2, epochs_run: 5, loss_last: Some(3.4), stopped_early: true }
}

/// Selected by the parent through the test filter. Without the environment variable (an ordinary run of the suite) it does nothing.
#[test]
fn stand_in() {
    let Ok(mode) = std::env::var(MODE) else { return };
    // libtest with --test-threads=1 prints "test <name> ... " WITHOUT a newline before the test runs: end that line so the first protocol line is not glued to it
    {
        use std::io::Write;
        let _ = std::io::stdout().write_all(b"\n");
        let _ = std::io::stdout().flush();
    }
    if std::env::var_os(SPEC_ENV).is_some_and(|v| v == *SPEC_STDIN) {
        stand_in_one_shot(&mode);
    }
    // the job file must reach the child intact
    let spec = std::fs::read(std::env::var_os(SPEC_ENV).expect("spec path")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).map(|v| spec_from_json(&v));
    let spec = match spec {
        Some(Ok(s)) => s,
        _ => {
            emit(&encode_end(&End::Error("the stand-in could not read its job file".into())));
            std::process::exit(3);
        }
    };
    match mode.as_str() {
        "slow_start" => {
            // a child whose start takes longer than the silence limit: the silence clock must not have started yet
            std::thread::sleep(Duration::from_secs(4));
            let _ = std::fs::create_dir_all(&spec.out_dir);
            emit(&encode_update(&upd(1, false)));
            emit(&encode_end(&End::Done { steps: 1, loss_train: Some(2.7), loss_valid: Some(3.1), examples: spec.train.len(), kept: kept() }));
            std::process::exit(0);
        }
        "mute" => {
            // never says a word: only the start limit can stop it
            std::thread::sleep(Duration::from_secs(60));
            std::process::exit(9);
        }
        "finish" => {
            // the real trainer writes the adapter into `out_dir`; the parent then writes the record of the adapter next to it
            let _ = std::fs::create_dir_all(&spec.out_dir);
            emit(&encode_update(&upd(1, false)));
            emit(&encode_update(&upd(2, false)));
            emit(&encode_update(&upd(3, true)));
            emit(&encode_end(&End::Done { steps: 3, loss_train: Some(2.7), loss_valid: Some(3.1), examples: spec.train.len(), kept: kept() }));
            std::process::exit(0);
        }
        "crash" => {
            emit(&encode_update(&upd(1, false)));
            std::process::abort();
        }
        "silent_exit" => std::process::exit(7),
        "hang" => {
            emit(&encode_update(&upd(1, false)));
            let alive = std::env::var_os(ALIVE).map(PathBuf::from);
            let t0 = Instant::now();
            let mut n = 0u64;
            while t0.elapsed() < Duration::from_secs(60) {
                n += 1;
                if let Some(a) = &alive {
                    // write a temporary file and rename it: a plain write empties the file first, and a kill that lands between the emptying
                    // and the writing left it empty for good, which the test read as "the child never started" (x86 CI of 0.9.4)
                    let tmp = a.with_extension("tmp");
                    if std::fs::write(&tmp, n.to_string()).is_ok() {
                        let _ = std::fs::rename(&tmp, a);
                    }
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            std::process::exit(9);
        }
        "pause" => {
            let cancel = Arc::new(AtomicBool::new(false));
            watch_control(cancel.clone());
            for step in 1..=100u64 {
                if cancel.load(Ordering::SeqCst) {
                    let _ = std::fs::write(&spec.ckpt_path, step.to_string());
                    emit(&encode_end(&End::Interrupted { step }));
                    std::process::exit(0);
                }
                emit(&encode_update(&upd(step.min(9), false)));
                std::thread::sleep(Duration::from_millis(30));
            }
            // nobody asked it to stop: ends as if done (so a parent that never sent the cancel is seen)
            emit(&encode_end(&End::Done { steps: 100, loss_train: None, loss_valid: None, examples: 0, kept: kept() }));
            std::process::exit(0);
        }
        "garbage" => {
            println!("running 1 test");
            println!("{}", "x".repeat(MAX_LINE + 100));
            println!("{{\"v\":9,\"t\":\"update\",\"step\":1}}");
            println!("{{\"v\":1,\"t\":\"zzz\"}}");
            println!("not json at all");
            emit(&encode_update(&upd(1, true)));
            emit(&encode_end(&End::Done { steps: 1, loss_train: None, loss_valid: None, examples: 1, kept: kept() }));
            std::process::exit(0);
        }
        "error" => {
            let e = crate::errcode::coded("err_lora_no_answers", &[], "None of the examples has an answer that fits in the context. Raise the context or check the data.");
            emit(&encode_end(&End::Error(e)));
            std::process::exit(0);
        }
        other => panic!("unknown stand-in mode {other}"),
    }
}

fn trainer(mode: &str, silence_ms: u64, grace_ms: u64, extra: &[(&str, String)]) -> ChildTrainer {
    let mut env = vec![(MODE.to_string(), mode.to_string())];
    env.extend(extra.iter().map(|(k, v)| (k.to_string(), v.clone())));
    ChildTrainer {
        exe: std::env::current_exe().unwrap(),
        args: ["lora_child::tests::stand_in", "--exact", "--nocapture", "--test-threads=1"].iter().map(|s| s.to_string()).collect(),
        env,
        silence: Duration::from_millis(silence_ms),
        start: Duration::from_secs(180), // the start of the test binary is NOT part of the silence (it was on the Mac CI of 0.9.2 and 0.9.4)
        grace: Duration::from_millis(grace_ms),
    }
}

fn scratch(tag: &str) -> PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-lorachild-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn spec_in(dir: &Path) -> RunSpec {
    RunSpec {
        model_path: dir.join("m.gguf"),
        train: crate::lora_job::tests::examples(5),
        valid: crate::lora_job::tests::examples(1),
        params: params_for("fast", &Advanced::default()).unwrap(),
        ckpt_path: dir.join("train.ckpt"),
        ckpt_every: 10,
        ckpt_layers: false,
        out_dir: dir.join("out"),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The protocol (pure)
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn the_protocol_round_trips_every_message() {
    let u = upd(7, true);
    let Event::Update(d) = decode_event(&encode_update(&u)).unwrap() else { panic!("not an update") };
    assert_eq!(format!("{u:?}"), format!("{d:?}"));
    // a loss that is not a number travels as "none", never as a broken line
    let mut nan = upd(1, false);
    nan.loss_train = Some(f64::NAN);
    nan.tokens_per_s = f64::INFINITY;
    let Event::Update(d) = decode_event(&encode_update(&nan)).unwrap() else { panic!() };
    assert!(d.loss_train.is_none() && d.tokens_per_s == 0.0);
    for e in [End::Done { steps: 9, loss_train: Some(1.5), loss_valid: None, examples: 40, kept: kept() }, End::Interrupted { step: 4 }, End::Error("boom".into())] {
        let Event::End(d) = decode_event(&encode_end(&e)).unwrap() else { panic!("not an end") };
        assert_eq!(format!("{e:?}"), format!("{d:?}"));
    }
    // an unknown phase becomes "training"; a very long error is cut
    let l = decode_event(r#"{"v":1,"t":"update","step":3,"phase":"dancing"}"#).unwrap();
    assert!(matches!(l, Event::Update(ref x) if x.phase == "training" && x.step == 3));
    let Event::End(End::Error(m)) = decode_event(&encode_end(&End::Error("é".repeat(10_000)))).unwrap() else { panic!() };
    assert_eq!(m.chars().count(), MAX_ERR_CHARS);
    assert!(encode_end(&End::Error("é".repeat(10_000))).len() <= MAX_LINE);
}

#[test]
fn the_protocol_refuses_what_it_does_not_understand() {
    assert_eq!(decode_event("hello").unwrap_err(), ProtoErr::NotJson);
    assert_eq!(decode_event("[1,2]").unwrap_err(), ProtoErr::NotJson);
    assert_eq!(decode_event("").unwrap_err(), ProtoErr::NotJson);
    assert_eq!(decode_event(r#"{"t":"update","step":1}"#).unwrap_err(), ProtoErr::Missing("v"));
    assert_eq!(decode_event(r#"{"v":2,"t":"update","step":1}"#).unwrap_err(), ProtoErr::Version(2));
    assert_eq!(decode_event(r#"{"v":1,"t":"update"}"#).unwrap_err(), ProtoErr::Missing("step"));
    assert!(matches!(decode_event(r#"{"v":1,"t":"zzz"}"#), Err(ProtoErr::Kind(_))));
    assert!(matches!(decode_event(r#"{"v":1}"#), Err(ProtoErr::Kind(_))));
    assert!(matches!(decode_event(r#"{"v":1,"t":"end","kind":"maybe"}"#), Err(ProtoErr::Kind(_))));
    assert_eq!(decode_event(r#"{"v":1,"t":"end","kind":"done"}"#).unwrap_err(), ProtoErr::Missing("steps"));
    let long = format!("{{\"v\":1,\"t\":\"end\",\"kind\":\"error\",\"error\":\"{}\"}}", "a".repeat(MAX_LINE));
    assert_eq!(decode_event(&long).unwrap_err(), ProtoErr::TooLong);
    // a line that ends with the carriage return of a Windows pipe still decodes
    assert!(decode_event("{\"v\":1,\"t\":\"end\",\"kind\":\"interrupted\",\"step\":2}\r").is_ok());
}

#[test]
fn a_line_longer_than_the_limit_is_dropped_without_being_held_and_the_next_one_is_read() {
    let mut data = Vec::new();
    data.extend_from_slice(b"short\n");
    data.extend_from_slice(&vec![b'z'; 50_000]);
    data.extend_from_slice(b"\nafter\nlast-without-break");
    let mut r = Cursor::new(data);
    let mut buf = Vec::new();
    assert_eq!(read_bounded_line(&mut r, &mut buf, 100).unwrap(), LineRead::Line);
    assert_eq!(buf, b"short");
    assert_eq!(read_bounded_line(&mut r, &mut buf, 100).unwrap(), LineRead::Oversize);
    assert!(buf.is_empty(), "the oversize line is not kept");
    assert_eq!(read_bounded_line(&mut r, &mut buf, 100).unwrap(), LineRead::Line);
    assert_eq!(buf, b"after");
    assert_eq!(read_bounded_line(&mut r, &mut buf, 100).unwrap(), LineRead::Line);
    assert_eq!(buf, b"last-without-break");
    assert_eq!(read_bounded_line(&mut r, &mut buf, 100).unwrap(), LineRead::Eof);
    // exactly at the limit is accepted, one byte more is not
    let mut r = Cursor::new(b"12345\n123456\n".to_vec());
    assert_eq!(read_bounded_line(&mut r, &mut buf, 5).unwrap(), LineRead::Line);
    assert_eq!(read_bounded_line(&mut r, &mut buf, 5).unwrap(), LineRead::Oversize);
    // an oversize line at the very end of the input
    let mut r = Cursor::new(vec![b'q'; 500]);
    assert_eq!(read_bounded_line(&mut r, &mut buf, 5).unwrap(), LineRead::Oversize);
    assert_eq!(read_bounded_line(&mut r, &mut buf, 5).unwrap(), LineRead::Eof);
}

#[test]
fn the_job_file_round_trips_and_a_foreign_one_is_refused() {
    let dir = scratch("spec");
    let s = spec_in(&dir);
    let v = spec_to_json(&s);
    let back = spec_from_json(&serde_json::from_str(&v.to_string()).unwrap()).unwrap();
    assert_eq!(back.model_path, s.model_path);
    assert_eq!((back.train.len(), back.valid.len()), (5, 1));
    assert_eq!(back.train[2].msgs[0].content, s.train[2].msgs[0].content);
    assert_eq!(back.params, s.params);
    assert_eq!((back.ckpt_path, back.ckpt_every, back.ckpt_layers, back.out_dir), (s.ckpt_path, 10, false, s.out_dir));
    let mut other = v.clone();
    other["v"] = json!(2);
    assert!(spec_from_json(&other).is_err());
    let mut broken = v;
    broken["params"] = json!({ "rank": 4 });
    assert!(spec_from_json(&broken).is_err());
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------------------------------------------------------------
// The parent against the stand-in child
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn a_clean_run_reports_its_progress_and_the_end() {
    let dir = scratch("finish");
    let mut seen: Vec<Update> = Vec::new();
    let r = trainer("finish", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |u: &Update| seen.push(u.clone()));
    match r {
        Ok(RunEnd::Done { steps, loss_train, examples, kept: k, .. }) => assert_eq!((steps, loss_train, examples, k), (3, Some(2.7), 5, kept())),
        other => panic!("expected done, got {other:?}"),
    }
    assert_eq!(seen.iter().map(|u| u.step).collect::<Vec<_>>(), vec![1, 2, 3], "every progress line reaches the job, in order");
    assert!(seen[2].checkpoint && seen[2].valid_fresh && seen[2].loss_valid == Some(3.1));
    assert!(!seen[0].checkpoint && seen[0].loss_valid.is_none());
    assert!(!dir.join("child-spec.json").exists(), "the job file (with the person's data) is removed at the end");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn lines_that_are_not_protocol_are_ignored() {
    let dir = scratch("garbage");
    let mut steps = Vec::new();
    let r = trainer("garbage", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |u: &Update| steps.push(u.step));
    assert!(matches!(r, Ok(RunEnd::Done { steps: 1, .. })), "{r:?}");
    assert_eq!(steps, vec![1], "the oversize, the foreign-version, the unknown and the plain lines are skipped");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_slow_start_is_not_silence() {
    let dir = scratch("slowstart");
    // silence 1.5 s, but the child needs 4 s to say its first line: when the clock began at the spawn it was killed before it spoke
    let r = trainer("slow_start", 1_500, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {});
    assert!(matches!(r, Ok(RunEnd::Done { steps: 1, .. })), "{r:?}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_child_that_never_speaks_is_stopped_by_the_start_limit() {
    let dir = scratch("mute");
    let mut tr = trainer("mute", 1_500, 30_000, &[]);
    tr.start = Duration::from_millis(2_500);
    let t0 = Instant::now();
    let e = tr.run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("a mute child is an error");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_child_crashed"), "{e}");
    assert!(crate::errcode::english(&e).contains("stopped answering"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(40), "stopped by the start limit and not by the child ending: {:?}", t0.elapsed());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_crashing_child_is_an_error_and_the_app_goes_on() {
    let dir = scratch("crash");
    let mut n = 0;
    let r = trainer("crash", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| n += 1);
    let e = r.expect_err("an aborted child is not a finished training");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_child_crashed"), "{e}");
    assert!(crate::errcode::english(&e).contains("stopped unexpectedly"), "{e}");
    assert_eq!(n, 1, "the progress before the crash was delivered");
    // the process that is asking is still here, and the next run works
    let r2 = trainer("finish", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {});
    assert!(matches!(r2, Ok(RunEnd::Done { .. })));
    // a child that leaves without a word is a crash too
    let e = trainer("silent_exit", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("no end line");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_child_crashed"));
    assert!(e.contains("exit code 7"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_hung_child_is_killed_and_does_not_outlive_the_run() {
    let dir = scratch("hang");
    let alive = dir.join("alive.txt");
    let t0 = Instant::now();
    // 3 s of silence AFTER the first line of the child: the start of the test binary on a busy 3-core virtual Mac took more than 15 s and then more than 25 s when the silence clock began at the spawn (CI of 0.9.2 and 0.9.4), so the clock now starts at the first line and the child has surely written its counter file by the kill
    let r = trainer("hang", 3_000, 45_000, &[(ALIVE, alive.to_string_lossy().to_string())]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {});
    let e = r.expect_err("a hung child is an error");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_child_crashed"), "{e}");
    assert!(crate::errcode::english(&e).contains("stopped answering"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(150), "the timeout came from the silence limit, not from the child (the child lives 60 s after its start)");
    // the stand-in writes a counter every 50 ms for 60 s: a killed child stops writing
    std::thread::sleep(Duration::from_millis(300));
    let c1 = std::fs::read_to_string(&alive).unwrap_or_default();
    assert!(!c1.is_empty(), "the child had started");
    std::thread::sleep(Duration::from_millis(700));
    let c2 = std::fs::read_to_string(&alive).unwrap_or_default();
    assert_eq!(c1, c2, "the child is still running after the run ended (an orphan)");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_pause_reaches_the_child_and_ends_with_its_checkpoint() {
    let dir = scratch("pause");
    let spec = spec_in(&dir);
    let cancel = AtomicBool::new(false);
    let mut seen = 0u32;
    // the cancel is raised after the third report, as the job manager does on a pause or a stop
    let r = trainer("pause", 30_000, 30_000, &[]).run(&spec, &cancel, &mut |_u: &Update| {
        seen += 1;
        if seen == 3 {
            cancel.store(true, Ordering::SeqCst);
        }
    });
    match r {
        Ok(RunEnd::Interrupted { step }) => assert!(step >= 3, "step {step}"),
        other => panic!("expected an interrupted run, got {other:?}"),
    }
    assert!(spec.ckpt_path.is_file(), "the child wrote the checkpoint before it ended");
    assert!(seen < 100, "the child stopped early");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_child_that_does_not_stop_after_a_cancel_is_killed_when_the_time_is_up() {
    // a child that ignores the cancel: the "hang" stand-in never reads its input
    let dir = scratch("grace");
    let cancel = AtomicBool::new(true);
    let t0 = Instant::now();
    let e = trainer("hang", 30_000, 600, &[]).run(&spec_in(&dir), &cancel, &mut |_u: &Update| {}).expect_err("killed after the grace period");
    assert!(crate::errcode::english(&e).contains("did not stop in time"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(12));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_error_of_the_trainer_keeps_its_code() {
    let dir = scratch("error");
    let e = trainer("error", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("the child reported an error");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_no_answers"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_missing_executable_is_an_error_not_a_panic() {
    let dir = scratch("noexe");
    let mut t = trainer("finish", 1000, 1000, &[]);
    t.exe = dir.join("does-not-exist");
    let e = t.run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("cannot start");
    assert!(e.contains("could not start the training process"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------------------------------------------------------------
// Through the job manager
// ---------------------------------------------------------------------------------------------------------------------

fn launch_for(model: &Path) -> crate::lora_job::Launch {
    crate::lora_job::Launch {
        name: "child test".into(),
        model: "qwen-test.gguf".into(),
        model_path: model.to_path_buf(),
        params: params_for("fast", &Advanced::default()).unwrap(),
        ckpt_layers: false,
        mem_mb: 100,
        train: crate::lora_job::tests::examples(20),
        valid: crate::lora_job::tests::examples(2),
        base_sha: Some("cd".repeat(32)),
    }
}

#[test]
fn a_job_whose_child_crashes_fails_and_the_next_one_runs() {
    let (port, home) = (crate::lora_job::tests::fake_port(), crate::lora_job::tests::temp_home("child"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let j = crate::lora_job::launch(port, &home, Arc::new(trainer("crash", 30_000, 30_000, &[])), launch_for(&model)).unwrap();
    let failed = crate::lora_job::tests::wait_state(port, &["failed", "done"], 60);
    let st = failed.status_json();
    assert_eq!(st["state"], "failed", "{st}");
    let err = st["error"].as_str().unwrap();
    assert_eq!(crate::errcode::code_of(err).as_deref(), Some("err_lora_child_crashed"), "{err}");
    assert_eq!(st["step"], 1, "the progress before the crash is kept");
    assert!(!crate::lora_job::is_busy(port), "a failed job does not hold the machine");
    assert!(!failed.work_path().join("child-spec.json").exists());
    drop(j);
    // the next training is accepted and finishes
    let port2 = crate::lora_job::tests::fake_port();
    crate::lora_job::launch(port2, &home, Arc::new(trainer("finish", 30_000, 30_000, &[])), launch_for(&model)).unwrap();
    let done = crate::lora_job::tests::wait_state(port2, &["failed", "done"], 60);
    assert_eq!(done.status_json()["state"], "done", "{}", done.status_json());
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn a_pause_of_a_job_goes_through_the_child() {
    let (port, home) = (crate::lora_job::tests::fake_port(), crate::lora_job::tests::temp_home("childpause"));
    let model = home.join("qwen-test.gguf");
    std::fs::write(&model, b"x").unwrap();
    let j = crate::lora_job::launch(port, &home, Arc::new(trainer("pause", 30_000, 30_000, &[])), launch_for(&model)).unwrap();
    let t0 = Instant::now();
    while j.status_json()["step"].as_u64().unwrap_or(0) < 2 {
        assert!(t0.elapsed() < Duration::from_secs(60), "no progress: {}", j.status_json());
        std::thread::sleep(Duration::from_millis(10));
    }
    crate::lora_job::pause(port).unwrap();
    let paused = crate::lora_job::tests::wait_state(port, &["paused", "failed", "done"], 60);
    assert_eq!(paused.status_json()["state"], "paused", "{}", paused.status_json());
    assert!(paused.work_path().join("train.ckpt").is_file());
    let _ = std::fs::remove_dir_all(home);
}

// ---------------------------------------------------------------------------------------------------------------------
// The one-shot jobs (inspect, compare)
// ---------------------------------------------------------------------------------------------------------------------

/// The stand-in of a one-shot job: reads it from stdin like the real child and answers from what it received.
fn stand_in_one_shot(mode: &str) -> ! {
    let job = match read_job(&mut std::io::stdin().lock()) {
        Ok(j) => j,
        Err(e) => {
            emit(&encode_end(&End::Error(e)));
            std::process::exit(3);
        }
    };
    if mode == "crash" {
        std::process::abort();
    }
    let value = match job["op"].as_str() {
        Some("inspect") => {
            let mut i = crate::lora_job::tests::inspect_like_qwen05(job["data"].as_array().map_or(0, Vec::len));
            i.arch = job["model_path"].as_str().unwrap_or("").to_string();
            i.cut = job["sample"].as_u64().unwrap_or(0) as usize;
            inspect_to_json(&i)
        }
        Some("compare") => json!({ "base": format!("base of {}", job["prompt"].as_str().unwrap_or("")), "adapted": job["adapter"] }),
        Some("join") => {
            for done in [10u64, 40] {
                emit(&encode_update(&Update { phase: "joining", step: done, steps: 40, ..Update::default() }));
            }
            // what arrived goes back in the answer
            json!({
                "input_bytes": 1, "output_bytes": 2, "changed": job["spec"]["adapters"].as_array().map_or(0, Vec::len), "copied": 3,
                "kept": job["spec"]["adapters"][0]["scale"], "noise": 0.5, "elapsed_ms": 4, "warnings": [job["spec"]["target"], job["spec"]["output"]],
            })
        }
        other => {
            emit(&encode_end(&End::Error(format!("unknown op {other:?}"))));
            std::process::exit(0);
        }
    };
    emit(&encode_end(&End::Result(value)));
    std::process::exit(0);
}

#[test]
fn inspect_runs_in_the_child() {
    let data = crate::lora_job::tests::examples(7);
    let p = params_for("fast", &Advanced::default()).unwrap();
    let i = trainer("oneshot", 30_000, 30_000, &[]).inspect(Path::new("no-such-model.gguf"), &data, &p, 1200).expect("the child answers");
    let mut want = crate::lora_job::tests::inspect_like_qwen05(7);
    want.arch = "no-such-model.gguf".into();
    want.cut = 1200;
    assert_eq!(format!("{i:?}"), format!("{want:?}"));
    assert!(!want.mem.is_empty(), "the ladder is part of what has to survive");
}

#[test]
fn compare_runs_in_the_child() {
    let (a, b) = trainer("oneshot", 30_000, 30_000, &[])
        .compare(Path::new("base.gguf"), Path::new("adapter.gguf"), "hi there", &AtomicBool::new(false))
        .expect("the child answers");
    assert_eq!((a.as_str(), b.as_str()), ("base of hi there", "adapter.gguf"));
}

fn join_spec() -> crate::quantize::join::Spec {
    use crate::quantize::join::{Piece, Spec, Target};
    let piece = |p: &str, scale| Piece { path: p.into(), scale, label: p.into() };
    Spec {
        base: "base.gguf".into(),
        adapters: vec![piece("a.gguf", 0.25), piece("b.gguf", 1.0)],
        output: "out.gguf".into(),
        target: Target::Q8,
        imatrix: None,
        imatrix_name: String::new(),
        base_sha256: String::new(),
        threads: 1,
        slab_elems: 0,
    }
}

#[test]
fn a70_join_runs_in_the_child_and_its_progress_arrives() {
    let mut seen = Vec::new();
    let r = trainer("oneshot", 30_000, 30_000, &[]).join(&join_spec(), &AtomicBool::new(false), &mut |d, t| seen.push((d, t))).expect("the child answers");
    assert_eq!((r.changed, r.copied, r.kept, r.noise), (2, 3, 0.25, 0.5));
    assert_eq!(r.warnings, ["Q8_0", "out.gguf"]);
    assert_eq!(seen.last(), Some(&(40, 40)), "{seen:?}");
}

/// `BURITI_PLANT_A70_JOIN=11`: a dead child counts as a finished join.
#[test]
fn a70_join_a_crash_of_the_child_is_an_error() {
    let e = trainer("crash", 30_000, 30_000, &[]).join(&join_spec(), &AtomicBool::new(false), &mut |_, _| {}).expect_err("a crash is not a joined file");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_join_crashed"), "{e}");
    assert!(!crate::errcode::english(&e).contains("training"), "not a training: {e}");
}

#[test]
fn a_crash_in_inspect_or_compare_is_an_error() {
    let t = trainer("crash", 30_000, 30_000, &[]);
    let p = params_for("fast", &Advanced::default()).unwrap();
    let check = |e: String, code: &str| {
        assert_eq!(crate::errcode::code_of(&e).as_deref(), Some(code), "{e}");
        assert!(!crate::errcode::english(&e).contains("training"), "not a training: {e}");
        // the route keeps the code (an unknown one would become err_lora_failed)
        assert_eq!(crate::lora_train_api::coded_in(&e).code, code, "{e}");
    };
    let e = t.compare(Path::new("b"), Path::new("a"), "q", &AtomicBool::new(false)).expect_err("a crash is not an answer");
    check(e, "err_lora_compare_crashed");
    let e = t.inspect(Path::new("b"), &crate::lora_job::tests::examples(2), &p, 4).expect_err("a crash is not an answer");
    check(e, "err_lora_inspect_crashed");

    let mut gone = trainer("oneshot", 30_000, 30_000, &[]);
    gone.exe = PathBuf::from("no-such-executable-f126");
    let e = gone.compare(Path::new("b"), Path::new("a"), "q", &AtomicBool::new(false)).expect_err("no executable");
    assert!(e.contains("could not start the comparison process"), "{e}");
}

#[test]
fn a_job_on_stdin_is_read_whole_and_what_follows_stays() {
    let body = r#"{"v":1,"op":"compare"}"#;
    let mut r = Cursor::new(format!("{}\n{body}cancel\n", body.len()).into_bytes());
    assert_eq!(read_job(&mut r).unwrap()["op"], "compare");
    let mut buf = Vec::new();
    assert_eq!(read_bounded_line(&mut r, &mut buf, 16).unwrap(), LineRead::Line);
    assert_eq!(buf, b"cancel");
    assert!(read_job(&mut Cursor::new(b"nine\n{}".to_vec())).is_err());
    assert!(read_job(&mut Cursor::new(b"50\n{}".to_vec())).is_err(), "a short job is refused");
    assert!(read_job(&mut Cursor::new(format!("{}\n", MAX_JOB + 1).into_bytes())).is_err());
}
