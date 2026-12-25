//! Tests of the importance-matrix child (A33-IMATRIX): the JSON-lines protocol (pure), the job, and the parent against a STAND-IN child: the test
//! executable itself started with a filter that selects `stand_in` and an environment variable that says what to play (finish, crash, hang,
//! cancel, garbage, error). The pattern of `lora_child_tests.rs`.
//! Planted bugs (`BURITI_PLANT_A33_IMATRIX=<n>`) and the test that must fail:
//!   10 a cancel is never sent to the child                -> a_cancel_reaches_the_child_and_ends_the_run
//!   11 the progress lines never reach the job             -> a_clean_run_reports_its_progress_and_the_end
//!   12 a child that crashed counts as done                -> a_crashing_child_is_an_error_and_the_app_goes_on
//!   13 the child is left running after a timeout          -> a_hung_child_is_killed_and_does_not_outlive_the_run
//!   23 the job loses the block size on the way            -> the_job_round_trips_and_a_foreign_one_is_refused, a_clean_run_reports_its_progress_and_the_end
//!
//! Not covered: the real child (the test executable cannot be it) with a real model: `child_main` itself runs only in a real run.

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

use super::*;

const MODE: &str = "BURITI_TEST_IMATRIX_CHILD_MODE";
const ALIVE: &str = "BURITI_TEST_IMATRIX_ALIVE";

fn upd(chunk: u32, chunks: u32, tokens: u64) -> Update {
    Update { phase: "running", chunk, chunks, tokens }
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
    let job = match read_job(&mut std::io::stdin().lock()) {
        Ok(j) => j,
        Err(e) => {
            emit(&encode_end(&End::Error(e)));
            std::process::exit(3);
        }
    };
    let spec = match spec_from_json(&job) {
        Ok(s) => s,
        Err(e) => {
            emit(&encode_end(&End::Error(format!("the stand-in could not read its job: {e}"))));
            std::process::exit(3);
        }
    };
    match mode.as_str() {
        "finish" => {
            // what the child received travels back in the reports, so the parent test can check that the job arrived intact
            emit(&encode_update(&Update { phase: "loading", chunk: 0, chunks: 0, tokens: 0 }));
            for c in 1..=3u32 {
                emit(&encode_update(&upd(c, spec.chunks, spec.ctx as u64 * c as u64)));
            }
            emit(&encode_update(&Update { phase: "saving", chunk: spec.chunks, chunks: spec.chunks, tokens: 0 }));
            emit(&encode_end(&End::Done { chunks: spec.chunks, tokens: spec.chunks as u64 * spec.ctx as u64, tensors: spec.model_name.len() + spec.text_path.as_ref().map_or(0, |_| 100) }));
            std::process::exit(0);
        }
        "crash" => {
            emit(&encode_update(&upd(1, 3, 16)));
            std::process::abort();
        }
        "silent_exit" => std::process::exit(7),
        "hang" => {
            emit(&encode_update(&upd(1, 3, 16)));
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
        "cancel" => {
            let cancel = std::sync::Arc::new(AtomicBool::new(false));
            watch_control(cancel.clone());
            for c in 1..=100u32 {
                if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    emit(&encode_end(&End::Interrupted));
                    std::process::exit(0);
                }
                emit(&encode_update(&upd(c.min(9), 100, c as u64)));
                std::thread::sleep(Duration::from_millis(30));
            }
            // nobody asked it to stop: ends as if done (so a parent that never sent the cancel is seen)
            emit(&encode_end(&End::Done { chunks: 100, tokens: 0, tensors: 0 }));
            std::process::exit(0);
        }
        "garbage" => {
            println!("running 1 test");
            println!("{}", "x".repeat(MAX_LINE + 100));
            println!("{{\"v\":9,\"t\":\"update\",\"chunk\":1}}");
            println!("{{\"v\":1,\"t\":\"zzz\"}}");
            println!("not json at all");
            emit(&encode_update(&upd(1, 1, 8)));
            emit(&encode_end(&End::Done { chunks: 1, tokens: 8, tensors: 1 }));
            std::process::exit(0);
        }
        "error" => {
            let e = crate::errcode::coded("err_imatrix_engine", &["Gemma 4"], "An importance matrix can only be made for a model that the built-in engine runs (Gemma 4 is not supported for this yet).");
            emit(&encode_end(&End::Error(e)));
            std::process::exit(0);
        }
        other => panic!("unknown stand-in mode {other}"),
    }
}

fn runner(mode: &str, silence_ms: u64, grace_ms: u64, extra: &[(&str, String)]) -> ChildRunner {
    let mut env = vec![(MODE.to_string(), mode.to_string())];
    env.extend(extra.iter().map(|(k, v)| (k.to_string(), v.clone())));
    ChildRunner {
        exe: std::env::current_exe().unwrap(),
        args: ["imatrix::child::tests::stand_in", "--exact", "--nocapture", "--test-threads=1"].iter().map(|s| s.to_string()).collect(),
        env,
        silence: Duration::from_millis(silence_ms),
        start: Duration::from_secs(180), // the start of the test binary is NOT part of the silence
        grace: Duration::from_millis(grace_ms),
    }
}

fn spec_in(dir: &Path) -> Spec {
    Spec { model_path: dir.join("m.gguf"), text_path: None, chunks: 7, ctx: 256, out_path: dir.join("out.imatrix.gguf"), model_name: "m.gguf".into(), threads: 2 }
}

fn scratch(tag: &str) -> PathBuf {
    super::super::tests::scratch(tag)
}

// ---------------------------------------------------------------------------------------------------------------------
// The protocol (pure)
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn the_protocol_round_trips_every_message() {
    let u = upd(7, 40, 3584);
    let Event::Update(d) = decode_event(&encode_update(&u)).unwrap() else { panic!("not an update") };
    assert_eq!(d, u);
    for phase in ["loading", "saving"] {
        let u = Update { phase, chunk: 0, chunks: 0, tokens: 0 };
        assert_eq!(decode_event(&encode_update(&u)).unwrap(), Event::Update(u));
    }
    for e in [End::Done { chunks: 9, tokens: 4608, tensors: 15 }, End::Interrupted, End::Error("boom".into())] {
        assert_eq!(decode_event(&encode_end(&e)).unwrap(), Event::End(e));
    }
    // an unknown phase becomes "running"; a very long error is cut and still fits in a line
    assert!(matches!(decode_event(r#"{"v":1,"t":"update","chunk":3,"phase":"dancing"}"#), Ok(Event::Update(ref x)) if x.phase == "running" && x.chunk == 3));
    let Event::End(End::Error(m)) = decode_event(&encode_end(&End::Error("é".repeat(10_000)))).unwrap() else { panic!() };
    assert_eq!(m.chars().count(), MAX_ERR_CHARS);
    assert!(encode_end(&End::Error("é".repeat(10_000))).len() <= MAX_LINE);
}

#[test]
fn the_protocol_refuses_what_it_does_not_understand() {
    assert_eq!(decode_event("hello").unwrap_err(), ProtoErr::NotJson);
    assert_eq!(decode_event("[1,2]").unwrap_err(), ProtoErr::NotJson);
    assert_eq!(decode_event("").unwrap_err(), ProtoErr::NotJson);
    assert_eq!(decode_event(r#"{"t":"update","chunk":1}"#).unwrap_err(), ProtoErr::Missing("v"));
    assert_eq!(decode_event(r#"{"v":2,"t":"update","chunk":1}"#).unwrap_err(), ProtoErr::Version(2));
    assert_eq!(decode_event(r#"{"v":1,"t":"update"}"#).unwrap_err(), ProtoErr::Missing("chunk"));
    assert!(matches!(decode_event(r#"{"v":1,"t":"zzz"}"#), Err(ProtoErr::Kind(_))));
    assert!(matches!(decode_event(r#"{"v":1,"t":"end","kind":"maybe"}"#), Err(ProtoErr::Kind(_))));
    assert_eq!(decode_event(r#"{"v":1,"t":"end","kind":"done"}"#).unwrap_err(), ProtoErr::Missing("chunks"));
    let long = format!("{{\"v\":1,\"t\":\"end\",\"kind\":\"error\",\"error\":\"{}\"}}", "a".repeat(MAX_LINE));
    assert_eq!(decode_event(&long).unwrap_err(), ProtoErr::TooLong);
    assert!(decode_event("{\"v\":1,\"t\":\"end\",\"kind\":\"interrupted\"}\r").is_ok(), "the carriage return of a Windows pipe");
    // the bounded reader of the LoRA child is the one used here
    let mut r = Cursor::new(b"short\nlonglonglong\nafter".to_vec());
    let mut buf = Vec::new();
    assert_eq!(read_bounded_line(&mut r, &mut buf, 8).unwrap(), LineRead::Line);
    assert_eq!(read_bounded_line(&mut r, &mut buf, 8).unwrap(), LineRead::Oversize);
    assert_eq!(read_bounded_line(&mut r, &mut buf, 8).unwrap(), LineRead::Line);
    assert_eq!(buf, b"after");
}

#[test]
fn the_job_round_trips_and_a_foreign_one_is_refused() {
    let dir = scratch("spec");
    let mut s = spec_in(&dir);
    s.text_path = Some(dir.join("my text.txt"));
    let back = spec_from_json(&serde_json::from_str(&spec_to_json(&s).to_string()).unwrap()).unwrap();
    assert_eq!(back, s);
    // the default text travels as "none"
    s.text_path = None;
    let back = spec_from_json(&spec_to_json(&s)).unwrap();
    assert_eq!(back, s);
    assert_eq!((back.chunks, back.ctx, back.threads), (7, 256, 2));
    let mut other = spec_to_json(&s);
    other["v"] = json!(2);
    assert!(spec_from_json(&other).is_err());
    let mut broken = spec_to_json(&s);
    broken.as_object_mut().unwrap().remove("ctx");
    assert!(spec_from_json(&broken).is_err());
    let mut broken = spec_to_json(&s);
    broken.as_object_mut().unwrap().remove("out_path");
    assert!(spec_from_json(&broken).is_err());
    // the job is read from the input as `<length>\n<json>`, and what follows (the cancel line) stays in the buffer
    let body = spec_to_json(&s).to_string();
    let mut r = Cursor::new(format!("{}\n{}cancel\n", body.len(), body).into_bytes());
    assert_eq!(spec_from_json(&read_job(&mut r).unwrap()).unwrap(), s);
    let mut rest = String::new();
    std::io::BufRead::read_line(&mut r, &mut rest).unwrap();
    assert_eq!(rest, "cancel\n");
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------------------------------------------------------------
// The parent against the stand-in child
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn a_clean_run_reports_its_progress_and_the_end() {
    let dir = scratch("finish");
    let mut seen: Vec<Update> = Vec::new();
    let r = runner("finish", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |u: &Update| seen.push(u.clone()));
    // the end carries what the child computed from the job it received: the chunks, the block size and the model name
    match r {
        Ok(RunEnd::Done { chunks, tokens, tensors }) => assert_eq!((chunks, tokens, tensors), (7, 7 * 256, "m.gguf".len())),
        other => panic!("expected done, got {other:?}"),
    }
    let running: Vec<(u32, u32, u64)> = seen.iter().filter(|u| u.phase == "running").map(|u| (u.chunk, u.chunks, u.tokens)).collect();
    assert_eq!(running, vec![(1, 7, 256), (2, 7, 512), (3, 7, 768)], "every progress line reaches the job, in order, with the block size of the job");
    assert_eq!(seen.first().unwrap().phase, "loading");
    assert_eq!(seen.last().unwrap().phase, "saving");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn lines_that_are_not_protocol_are_ignored() {
    let dir = scratch("garbage");
    let mut chunks = Vec::new();
    let r = runner("garbage", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |u: &Update| chunks.push(u.chunk));
    assert!(matches!(r, Ok(RunEnd::Done { chunks: 1, tokens: 8, .. })), "{r:?}");
    assert_eq!(chunks, vec![1], "the oversize, the foreign-version, the unknown and the plain lines are skipped");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_crashing_child_is_an_error_and_the_app_goes_on() {
    let dir = scratch("crash");
    let mut n = 0;
    let r = runner("crash", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| n += 1);
    let e = r.expect_err("an aborted child is not a finished matrix");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_imatrix_child_crashed"), "{e}");
    assert!(crate::errcode::english(&e).contains("stopped unexpectedly"), "{e}");
    assert_eq!(n, 1, "the progress before the crash was delivered");
    // the process that is asking is still here, and the next run works
    let r2 = runner("finish", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {});
    assert!(matches!(r2, Ok(RunEnd::Done { .. })));
    // a child that leaves without a word is a crash too
    let e = runner("silent_exit", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("no end line");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_imatrix_child_crashed"));
    assert!(e.contains("exit code 7"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_hung_child_is_killed_and_does_not_outlive_the_run() {
    let dir = scratch("hang");
    let alive = dir.join("alive.txt");
    let t0 = Instant::now();
    // 3 s of silence AFTER the first line of the child (the clock used to start at the spawn, and the start of the test binary on a busy 3-core virtual Mac took longer than the limit)
    let r = runner("hang", 3_000, 30_000, &[(ALIVE, alive.to_string_lossy().to_string())]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {});
    let e = r.expect_err("a hung child is an error");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_imatrix_child_crashed"), "{e}");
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
fn a_cancel_reaches_the_child_and_ends_the_run() {
    let dir = scratch("cancel");
    let cancel = AtomicBool::new(false);
    let mut seen = 0u32;
    // the cancel is raised after the third report, as the job manager does on a stop
    let r = runner("cancel", 30_000, 30_000, &[]).run(&spec_in(&dir), &cancel, &mut |_u: &Update| {
        seen += 1;
        if seen == 3 {
            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });
    assert_eq!(r, Ok(RunEnd::Interrupted), "the child saw the cancel and ended by itself");
    assert!(seen < 100, "the child stopped early");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_child_that_does_not_stop_after_a_cancel_is_killed_when_the_time_is_up() {
    // a child that ignores the cancel: the "hang" stand-in never reads its input
    let dir = scratch("grace");
    let cancel = AtomicBool::new(true);
    let t0 = Instant::now();
    let e = runner("hang", 30_000, 600, &[]).run(&spec_in(&dir), &cancel, &mut |_u: &Update| {}).expect_err("killed after the grace period");
    assert!(crate::errcode::english(&e).contains("did not stop in time"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(12));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_error_of_the_work_keeps_its_code() {
    let dir = scratch("error");
    let e = runner("error", 30_000, 30_000, &[]).run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("the child reported an error");
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_imatrix_engine"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_missing_executable_is_an_error_not_a_panic() {
    let dir = scratch("noexe");
    let mut t = runner("finish", 1000, 1000, &[]);
    t.exe = dir.join("does-not-exist");
    let e = t.run(&spec_in(&dir), &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("cannot start");
    assert!(e.contains("could not start the importance matrix process"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}
