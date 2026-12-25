//! Unit tests of the batch job (P13, a56) with a FAKE model (no model, no network). Every rule has a planted bug
//! (`BURITI_PLANT_A56_STREAM=<n>`, test builds only, read once per process) that at least one test below must catch:
//!   5 the answer of the next prompt of the window is written under this prompt -> results_equal_the_sequential_run_and_keep_the_order
//!   6 the results of a window are written in reverse order                      -> results_equal_the_sequential_run_and_keep_the_order
//!   7 the cancel flag is not looked at                                          -> cancel_keeps_what_was_written (a hang is a catch)
//!   8 a pause is not honoured                                                   -> pause_waits_until_resume, low_memory_pauses_by_itself
//!   9 a folder of the program's own data is accepted                            -> program_folders_are_refused_and_files_are_never_overwritten
//!  10 the upper limit of the window is not applied                              -> the_width_is_clamped
//!  11 the estimate counts a speed-up that nobody measured                       -> the_estimates
//!  12 the first window is as wide as the others (the model is loaded by many)   -> the_first_prompt_runs_alone_and_the_window_is_bounded
//!  13 every window holds one request too many                                   -> the_first_prompt_runs_alone_and_the_window_is_bounded
//!  14 a failed prompt is skipped as if it had worked                            -> a_failed_prompt_fails_the_job
//!  15 the routes are open to the network (lan.rs)                               -> lan::tests::a56_stream_the_batch_job_routes_are_owner_only

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::*;

static N: AtomicUsize = AtomicUsize::new(0);

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-batch-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("not coded: {e}"))
}

const STAMP: &str = "01012026_000000";

// ------------------------------------------------------------------------------------------------ the fake model

#[derive(Default)]
struct Fake {
    loaded: Option<String>,
    calls: Mutex<Vec<String>>,
    restored: Mutex<Vec<String>>,
    /// requests being answered right now, and the most there ever were
    now: AtomicUsize,
    max: AtomicUsize,
    /// the first call is in flight; set when another call starts meanwhile
    first_inflight: AtomicBool,
    first_shared: AtomicBool,
    /// sets this flag while it answers call number `n` (1-based)
    cancel_at: Option<(usize, Arc<AtomicBool>)>,
    /// this prompt fails
    fail_on: Option<String>,
}

/// "p3" takes (8 - 3) * 8 ms: a later prompt of a window is faster than an earlier one, so completion order is not submission order.
fn delay_ms(prompt: &str) -> u64 {
    prompt.strip_prefix('p').and_then(|n| n.parse::<u64>().ok()).map_or(5, |i| (8u64.saturating_sub(i)) * 8)
}

#[async_trait]
impl Backend for Fake {
    async fn loaded(&self) -> Option<String> {
        self.loaded.clone()
    }
    async fn answer(&self, _model: &str, p: &AskParams, _cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String> {
        on_loaded(1);
        let n = {
            let mut c = self.calls.lock().unwrap();
            c.push(p.prompt.clone());
            c.len()
        };
        if n == 1 {
            self.first_inflight.store(true, Ordering::SeqCst);
        } else if self.first_inflight.load(Ordering::SeqCst) {
            self.first_shared.store(true, Ordering::SeqCst);
        }
        let inflight = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.max.fetch_max(inflight, Ordering::SeqCst);
        if let Some((k, f)) = &self.cancel_at {
            if *k == n {
                f.store(true, Ordering::SeqCst);
            }
        }
        tokio::time::sleep(Duration::from_millis(delay_ms(&p.prompt))).await;
        self.now.fetch_sub(1, Ordering::SeqCst);
        if n == 1 {
            self.first_inflight.store(false, Ordering::SeqCst);
        }
        if self.fail_on.as_deref() == Some(p.prompt.as_str()) {
            return Err("boom".to_string());
        }
        Ok(Answer { text: format!("answer to {}", p.prompt), tokens: p.prompt.len() as u64, first_token_ms: Some(10), total_ms: 100 })
    }
    async fn restore(&self, model: &str) -> Result<(), String> {
        self.restored.lock().unwrap().push(model.to_string());
        Ok(())
    }
}

fn flags() -> (Arc<AtomicBool>, Arc<AtomicBool>) {
    (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)))
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("p{i}")).collect()
}

/// A runner over a new folder: the runner, the path of its file and the handle of its view.
fn setup(prompts: &[String], width: usize, cancel: &Arc<AtomicBool>, pause: &Arc<AtomicBool>) -> (Runner, PathBuf, Arc<Mutex<View>>) {
    let dir = tmp();
    let (path, file) = open_result_file(&dir, "", &[], STAMP).unwrap();
    let p = Params {
        model: "t.gguf".into(),
        prompts: prompts.to_vec(),
        max_tokens: 256,
        temperature: 0.0,
        width,
        answer_timeout: Duration::from_millis(2000),
        load_timeout: Duration::from_millis(2000),
        min_free_mb: 768,
        poll: Duration::from_millis(5),
    };
    let r = Runner::new(p, file, path.display().to_string(), cancel.clone(), pause.clone());
    let v = r.view_handle();
    (r, path, v)
}

/// A job that does not stop when it must is a failure of the test (and a catch of the planted bug), not a hung test run.
async fn limited<F: std::future::Future>(f: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(10), f).await.expect("the job did not stop in time")
}

/// `(index, prompt, answer)` of every line of the file.
fn rows(path: &PathBuf) -> Vec<(u64, String, String)> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| {
            let j: serde_json::Value = serde_json::from_str(l).expect("a line is valid JSON");
            (j["index"].as_u64().unwrap(), j["prompt"].as_str().unwrap().to_string(), j["answer"].as_str().unwrap().to_string())
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ the pure parts

#[test]
fn inline_prompts_follow_the_prompt_rules() {
    let long = "x".repeat(MAX_PROMPT_CHARS + 1);
    let list = vec!["  first  ".to_string(), "".to_string(), "   ".to_string(), "second\nwith a line break".to_string(), "first".to_string(), long, "third".to_string()];
    let p = collect_inline(&list, 100);
    assert_eq!(p.list, vec!["first", "second\nwith a line break", "third"], "trimmed, empties dropped, the same prompt once, a line break kept");
    assert_eq!((p.skipped_long, p.skipped_dupes, p.capped), (1, 1, false));
    let p = collect_inline(&names(10), 3);
    assert_eq!(p.list, vec!["p0", "p1", "p2"]);
    assert!(p.capped, "the person is told that more prompts were left out");
    assert!(!collect_inline(&names(3), 3).capped);
    assert!(collect_inline(&[], 5).list.is_empty());
}

#[test]
fn the_width_is_clamped() {
    assert_eq!(clean_width(Some(3), "auto"), 3);
    assert_eq!(clean_width(Some(0), "auto"), 1);
    assert_eq!(clean_width(Some(1000), "auto"), MAX_WIDTH, "never wider than the engine can serve");
    assert_eq!(clean_width(None, "auto"), DEFAULT_WIDTH);
    assert_eq!(clean_width(None, "2"), 2, "the setting parallel gives the window when it is a number");
    assert_eq!(clean_width(None, "99"), MAX_WIDTH);
    assert_eq!(clean_width(None, "junk"), DEFAULT_WIDTH);
    assert_eq!(clean_width(Some(5), "2"), 5, "the request wins over the setting");
}

#[test]
fn a_result_line_is_one_escaped_json_object() {
    let prompt = "Say \"hi\" and a back\\slash,\nthen a new line\tand a tab: caf\u{e9} {braces}";
    let answer = "Line 1\nLine 2 with \"quotes\" and </script> and \u{2028}\r\nend";
    let line = result_line(7, prompt, answer, 42);
    assert!(!line.contains('\n') && !line.contains('\r'), "a JSONL line has no raw line break: {line}");
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!((v["index"].as_u64(), v["prompt"].as_str(), v["answer"].as_str(), v["tokens"].as_u64()), (Some(7), Some(prompt), Some(answer), Some(42)));
}

#[test]
fn the_request_is_checked() {
    let installed = vec!["a.gguf".to_string(), "b.gguf".to_string()];
    assert!(validate("a.gguf", &installed, 3).is_ok());
    assert_eq!(code(&validate("", &installed, 3).unwrap_err()), "err_distill_pick");
    assert_eq!(code(&validate("zzz.gguf", &installed, 3).unwrap_err()), "err_distill_model");
    assert_eq!(code(&validate("a.gguf", &installed, 0).unwrap_err()), "err_batch_no_prompts");
}

#[test]
fn the_estimates() {
    // a ceiling from the speed of ONE request: the window can only make it shorter, by an amount nobody has measured
    assert_eq!(estimate_seconds(100, 200, Some(10.0)), Some(2000));
    assert_eq!(estimate_seconds(1, 15, Some(10.0)), Some(2), "rounded up");
    assert_eq!(estimate_seconds(100, 200, None), None, "no speed measured yet: no number");
    assert_eq!(estimate_seconds(100, 200, Some(0.0)), None);
    assert_eq!(estimate_seconds(100, 200, Some(f64::NAN)), None);
    // the disk floor: passes = ceil(prompts / width) * max_tokens, each pass reads the streamed bytes once
    let at = |width| stream_floor_seconds(8_000_000_000, 3000.0, 100, 256, width).unwrap();
    assert_eq!(at(4), (8.0e9f64 / 3.0e9 * 25.0 * 256.0).ceil() as u64);
    assert_eq!(at(1), (8.0e9f64 / 3.0e9 * 100.0 * 256.0).ceil() as u64);
    assert!(at(1) > 3 * at(4), "four prompts per pass: the disk is needed a quarter as often");
    assert_eq!(stream_floor_seconds(8_000_000_000, 3000.0, 5, 10, 0), stream_floor_seconds(8_000_000_000, 3000.0, 5, 10, 1), "a window of zero counts as one");
    assert_eq!(stream_floor_seconds(8_000_000_000, 0.0, 100, 256, 4), None);
    assert_eq!(stream_floor_seconds(8_000_000_000, f64::NAN, 100, 256, 4), None);
}

#[tokio::test]
async fn join_ordered_keeps_the_order_whatever_finishes_first() {
    let mk = |i: u64, ms: u64| -> Pin<Box<dyn Future<Output = u64> + Send>> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            i
        })
    };
    let out = limited(join_ordered(vec![mk(0, 40), mk(1, 5), mk(2, 20), mk(3, 0)])).await;
    assert_eq!(out, vec![0, 1, 2, 3]);
    let empty: Vec<Pin<Box<dyn Future<Output = u64> + Send>>> = Vec::new();
    assert!(limited(join_ordered(empty)).await.is_empty());
}

#[test]
fn program_folders_are_refused_and_files_are_never_overwritten() {
    let root = tmp();
    let data = root.join("data");
    std::fs::create_dir_all(data.join("sub")).unwrap();
    let deny = vec![data.canonicalize().unwrap()];
    assert_eq!(code(&open_result_file(&data, "", &deny, STAMP).unwrap_err()), "err_distill_folder");
    assert_eq!(code(&open_result_file(&data.join("sub"), "", &deny, STAMP).unwrap_err()), "err_distill_folder", "a subfolder too");
    assert_eq!(code(&open_result_file(&root.join("missing"), "", &[], STAMP).unwrap_err()), "err_distill_folder");
    assert_eq!(code(&open_result_file(std::path::Path::new("rel"), "", &[], STAMP).unwrap_err()), "err_distill_folder", "a relative folder");
    assert_eq!(code(&open_result_file(&root, "../evil", &[], STAMP).unwrap_err()), "err_distill_name", "a name cannot leave the folder");
    // a file that is there is never touched: the next one gets another name
    let (p1, mut f1) = open_result_file(&root, "", &[], STAMP).unwrap();
    std::io::Write::write_all(&mut f1, b"keep me\n").unwrap();
    drop(f1);
    let (p2, _f2) = open_result_file(&root, "", &[], STAMP).unwrap();
    assert_ne!(p1, p2, "the same stamp gives a new name");
    assert_eq!(std::fs::read_to_string(&p1).unwrap(), "keep me\n");
    assert!(p1.file_name().unwrap().to_string_lossy().starts_with("batch_"), "the default name says what it is");
    let _ = std::fs::remove_dir_all(&root);
}

// ------------------------------------------------------------------------------------------------ the runner

#[tokio::test]
async fn results_equal_the_sequential_run_and_keep_the_order() {
    let prompts = names(8);
    let run_with = |width: usize| {
        let prompts = prompts.clone();
        async move {
            let (cancel, pause) = flags();
            let (mut r, path, view) = setup(&prompts, width, &cancel, &pause);
            let f = Fake { loaded: Some("c.gguf".into()), ..Default::default() };
            let none = || -> Option<u64> { None };
            limited(r.run(&f, &none)).await;
            let v = view.lock().unwrap().clone();
            (rows(&path), v, f.max.load(Ordering::SeqCst), path)
        }
    };
    let (seq, vs, max1, p1) = run_with(1).await;
    let (win, vw, maxw, p3) = run_with(3).await;
    assert_eq!(max1, 1, "a window of one is the sequential run");
    assert!(maxw >= 2, "the window of three really answered together ({maxw})");
    assert_eq!(seq, win, "the batch gives the same results as one prompt at a time");
    for (i, (idx, prompt, answer)) in win.iter().enumerate() {
        assert_eq!((*idx as usize, prompt.as_str()), (i, prompts[i].as_str()), "the order of the prompts is kept");
        assert_eq!(answer, &format!("answer to {}", prompts[i]), "every answer is under its own prompt");
    }
    for v in [&vs, &vw] {
        assert_eq!((v.status, v.handled, v.total, v.restore), ("done", 8, 8, "restored"));
        assert_eq!(v.tokens, prompts.iter().map(|p| p.len() as u64).sum::<u64>());
        assert!(v.tok_s.is_some() && v.eta_s.is_none());
    }
    assert_eq!((vs.width, vw.width), (1, 3));
    assert_ne!(vs.id, vw.id, "every job has its own number");
    for p in [p1, p3] {
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }
}

#[tokio::test]
async fn the_first_prompt_runs_alone_and_the_window_is_bounded() {
    for width in [2usize, 3, 5] {
        let (cancel, pause) = flags();
        let (mut r, path, _view) = setup(&names(12), width, &cancel, &pause);
        let f = Fake::default();
        let none = || -> Option<u64> { None };
        limited(r.run(&f, &none)).await;
        assert!(!f.first_shared.load(Ordering::SeqCst), "width {width}: the first prompt (it loads the model) ran with others");
        assert_eq!(f.max.load(Ordering::SeqCst), width, "width {width}: the window fills up and never goes past its width");
        assert_eq!(f.calls.lock().unwrap().len(), 12, "every prompt asked exactly once");
        assert_eq!(rows(&path).len(), 12);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

#[tokio::test]
async fn cancel_keeps_what_was_written() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&names(6), 2, &cancel, &pause);
    // call 1 is the first prompt alone; call 2 opens the second window (p1, p2) and the person cancels while it is answered
    let f = Fake { cancel_at: Some((2, cancel.clone())), loaded: Some("c.gguf".into()), ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!(v.status, "cancelled");
    assert_eq!(v.handled, 3, "the window in progress is finished and written, no new one starts");
    assert_eq!(rows(&path).iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(f.calls.lock().unwrap().len(), 3);
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"], "the model is put back also after a cancel");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn cancel_while_paused_ends_the_job() {
    let (cancel, pause) = flags();
    pause.store(true, Ordering::SeqCst);
    let (mut r, path, view) = setup(&names(4), 2, &cancel, &pause);
    let f = Fake::default();
    let none = || -> Option<u64> { None };
    let c2 = cancel.clone();
    let v2 = view.clone();
    let helper = async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(v2.lock().unwrap().status, "paused");
        c2.store(true, Ordering::SeqCst);
    };
    tokio::join!(limited(r.run(&f, &none)), helper);
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.handled), ("cancelled", 0));
    assert!(f.calls.lock().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn pause_waits_until_resume() {
    let (cancel, pause) = flags();
    pause.store(true, Ordering::SeqCst);
    let (mut r, path, view) = setup(&names(4), 2, &cancel, &pause);
    let f = Fake::default();
    let none = || -> Option<u64> { None };
    let (p2, v2) = (pause.clone(), view.clone());
    let f_ref = &f;
    let helper = async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(f_ref.calls.lock().unwrap().is_empty(), "nothing is asked while the job is paused");
        let st = { let g = v2.lock().unwrap(); (g.status, g.paused_for) };
        assert_eq!(st, ("paused", Some("user")));
        p2.store(false, Ordering::SeqCst);
    };
    tokio::join!(limited(r.run(&f, &none)), helper);
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.handled), ("done", 4));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn low_memory_pauses_by_itself() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&names(3), 2, &cancel, &pause);
    let f = Fake::default();
    // the memory is low until the helper says otherwise
    let high = Arc::new(AtomicBool::new(false));
    let h2 = high.clone();
    let mem = move || -> Option<u64> { if h2.load(Ordering::SeqCst) { Some(100_000) } else { Some(100) } };
    let (p2, v2) = (pause.clone(), view.clone());
    let f_ref = &f;
    let helper = async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(f_ref.calls.lock().unwrap().is_empty(), "nothing is asked while the memory is low");
        let st = {
            let g = v2.lock().unwrap();
            (g.status, g.paused_for)
        };
        assert_eq!(st, ("paused", Some("memory")));
        // the memory is enough now and the person resumes
        high.store(true, Ordering::SeqCst);
        p2.store(false, Ordering::SeqCst);
    };
    tokio::join!(limited(r.run(&f, &mem)), helper);
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.handled), ("done", 3));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn a_failed_prompt_fails_the_job() {
    let (cancel, pause) = flags();
    let prompts: Vec<String> = ["p0", "p1", "bad", "p3", "p4"].iter().map(|s| s.to_string()).collect();
    let (mut r, path, view) = setup(&prompts, 3, &cancel, &pause);
    let f = Fake { fail_on: Some("bad".into()), loaded: Some("c.gguf".into()), ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!(v.status, "failed");
    assert!(v.error.is_some());
    // p0 alone, then the window p1, bad, p3: p1 is written, the failure stops the job, p3 (done at the same time) is not written
    assert_eq!(rows(&path).iter().map(|r| r.1.clone()).collect::<Vec<_>>(), vec!["p0", "p1"]);
    assert_eq!(v.handled, 2);
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"]);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
