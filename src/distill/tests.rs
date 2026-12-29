//! Unit tests of "make training data from a model" with a FAKE model (no model, no network). Every rule has a planted bug
//! (`BURITI_PLANT_A54_DIST=<n>`, test builds only) that at least one test below must catch:
//!   1 an existing file is reused and emptied          -> an_existing_file_is_never_overwritten
//!   2 a file name may leave the chosen folder         -> a_name_cannot_leave_the_folder
//!   3 the cancel flag is not looked at between prompts -> cancel_keeps_what_was_written, cancel_while_paused_ends_the_job (a hang is a catch)
//!   4 the limit of prompts is ignored                 -> the_prompt_limit_is_kept
//!   5 the JSONL text is not escaped                   -> a_line_is_one_escaped_example_the_trainer_reads
//!   6 a pause is not honoured                         -> pause_waits_until_resume
//!   7 the memory guard is ignored                     -> low_memory_pauses_by_itself
//!   8 an empty answer is written as an example        -> empty_answers_are_not_written
//!   9 a folder of the program's own data is accepted  -> program_data_folders_are_refused
//!  10 the licence confirmation is not required        -> the_request_is_checked

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::*;
use crate::{
    history::{Chat, Message},
    lora_data::{self, Caps},
};

static N: AtomicUsize = AtomicUsize::new(0);

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-dist-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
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
    /// sets this flag while it answers call number `n` (1-based)
    cancel_at: Option<(usize, Arc<AtomicBool>)>,
    /// the answer of call number `n` (1-based) is this text
    texts: Vec<(usize, String)>,
    fail_at: Option<usize>,
    tokens: Option<u64>,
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
        if let Some((k, f)) = &self.cancel_at {
            if *k == n {
                f.store(true, Ordering::SeqCst);
            }
        }
        if self.fail_at == Some(n) {
            return Err("boom".to_string());
        }
        let text = self.texts.iter().find(|(k, _)| *k == n).map(|(_, t)| t.clone()).unwrap_or_else(|| format!("answer to {}", p.prompt));
        Ok(Answer { text, tokens: self.tokens.unwrap_or(12), first_token_ms: Some(100), total_ms: 1100 })
    }
    async fn restore(&self, model: &str) -> Result<(), String> {
        self.restored.lock().unwrap().push(model.to_string());
        Ok(())
    }
}

fn flags() -> (Arc<AtomicBool>, Arc<AtomicBool>) {
    (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)))
}

/// A runner over a new folder: the runner, the path of its file and the handle of its view.
fn setup(prompts: &[&str], cancel: &Arc<AtomicBool>, pause: &Arc<AtomicBool>) -> (Runner, PathBuf, Arc<Mutex<View>>) {
    let dir = tmp();
    let (path, file) = open_output(&dir, "", &[], STAMP).unwrap();
    let p = Params {
        model: "t.gguf".into(),
        prompts: prompts.iter().map(|s| s.to_string()).collect(),
        max_tokens: 256,
        temperature: 0.0,
        answer_timeout: Duration::from_millis(500),
        load_timeout: Duration::from_millis(500),
        min_free_mb: 768,
        poll: Duration::from_millis(5),
    };
    let r = Runner::new(p, file, path.display().to_string(), cancel.clone(), pause.clone());
    let v = r.view_handle();
    (r, path, v)
}

/// A job that does not stop when it must is a failure of the test (and a catch of the planted bug), not a hung test run.
async fn limited<F: std::future::Future>(f: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(5), f).await.expect("the job did not stop in time")
}

fn lines_of(path: &PathBuf) -> Vec<String> {
    std::fs::read_to_string(path).unwrap().lines().map(str::to_string).collect()
}

// ------------------------------------------------------------------------------------------------ the prompts

#[test]
fn prompts_are_read_one_per_line_and_from_json_lines() {
    let long = "x".repeat(MAX_PROMPT_CHARS + 1);
    let text = format!(
        "\u{feff}What is the capital of France?\n\n  Explain tides.  \nWhat is the capital of France?\n{{\"prompt\":\"From JSON\"}}\n{{\"instruction\":\"Do it\"}}\n{{\"messages\":[{{\"role\":\"system\",\"content\":\"s\"}},{{\"role\":\"user\",\"content\":\"First user\"}},{{\"role\":\"assistant\",\"content\":\"a\"}}]}}\n{{\"nothing\":1}}\n{long}\n"
    );
    let p = parse_prompts(&text, 100);
    assert_eq!(p.list, vec!["What is the capital of France?", "Explain tides.", "From JSON", "Do it", "First user"]);
    assert_eq!(p.skipped_dupes, 1);
    assert_eq!(p.skipped_long, 1);
    assert!(!p.capped);
    // a line that starts like JSON but is not JSON is a plain prompt
    assert_eq!(parse_prompts("{not json at all", 10).list, vec!["{not json at all"]);
}

#[test]
fn the_prompt_limit_is_kept() {
    let text: String = (0..10).map(|i| format!("question {i}\n")).collect();
    let p = parse_prompts(&text, 3);
    assert_eq!(p.list, vec!["question 0", "question 1", "question 2"]);
    assert!(p.capped, "the person is told that more prompts were left out");
    let p = parse_prompts(&text, 10);
    assert_eq!(p.list.len(), 10);
    assert!(!p.capped);
}

fn chat(id: &str, msgs: &[(&str, &str)]) -> Chat {
    Chat {
        id: id.into(),
        title: id.into(),
        created: 1,
        updated: 1,
        messages: msgs.iter().map(|(r, c)| Message { role: r.to_string(), content: c.to_string(), attachments: vec![] }).collect(),
        model: String::new(),
        custom_title: false,
        adapter: String::new(),
    }
}

#[test]
fn chats_give_the_first_question_of_each() {
    let chats = vec![
        chat("a", &[("user", "  First of a  "), ("assistant", "x"), ("user", "second of a")]),
        chat("b", &[("assistant", "no question"), ("user", "")]),
        chat("c", &[("user", "First of c")]),
        chat("d", &[("user", "First of a")]),
    ];
    let p = prompts_from_chats(&chats, 100);
    assert_eq!(p.list, vec!["First of a", "First of c"]);
    assert_eq!(p.skipped_dupes, 1);
    assert_eq!(prompts_from_chats(&chats, 1).list.len(), 1);
}

#[test]
fn a_prompt_file_is_read_with_the_same_care_as_a_document() {
    let dir = tmp();
    let ok = dir.join("p.txt");
    std::fs::write(&ok, "one\ntwo\n").unwrap();
    assert_eq!(read_prompt_file(&ok, &[]).unwrap(), "one\ntwo\n");
    let exe = dir.join("p.exe");
    std::fs::write(&exe, "one").unwrap();
    assert_eq!(code(&read_prompt_file(&exe, &[]).unwrap_err()), "err_distill_file", "not a text file");
    assert_eq!(code(&read_prompt_file(&dir.join("missing.txt"), &[]).unwrap_err()), "err_distill_file");
    assert_eq!(code(&read_prompt_file(std::path::Path::new("rel/p.txt"), &[]).unwrap_err()), "err_distill_file", "a relative path");
    let big = dir.join("big.txt");
    std::fs::write(&big, vec![b'a'; MAX_FILE_BYTES as usize + 1]).unwrap();
    assert_eq!(code(&read_prompt_file(&big, &[]).unwrap_err()), "err_distill_file", "too large");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn program_data_folders_are_refused() {
    let root = tmp();
    let data = root.join("data");
    std::fs::create_dir_all(data.join("sub")).unwrap();
    std::fs::write(data.join("p.txt"), "one").unwrap();
    let deny = vec![data.canonicalize().unwrap()];
    assert_eq!(code(&open_output(&data, "", &deny, STAMP).unwrap_err()), "err_distill_folder");
    assert_eq!(code(&open_output(&data.join("sub"), "", &deny, STAMP).unwrap_err()), "err_distill_folder", "a subfolder too");
    assert_eq!(code(&read_prompt_file(&data.join("p.txt"), &deny).unwrap_err()), "err_distill_file", "and a file inside it");
    assert!(std::fs::read_dir(&data).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".jsonl")), "nothing was written there");
    // folders that are not usable
    assert_eq!(code(&open_output(&root.join("missing"), "", &[], STAMP).unwrap_err()), "err_distill_folder");
    assert_eq!(code(&open_output(&data.join("p.txt"), "", &[], STAMP).unwrap_err()), "err_distill_folder", "a file is not a folder");
    assert_eq!(code(&open_output(std::path::Path::new("rel/dir"), "", &[], STAMP).unwrap_err()), "err_distill_folder", "a relative path");
    let _ = std::fs::remove_dir_all(&root);
}

// ------------------------------------------------------------------------------------------------ the output file

#[test]
fn an_existing_file_is_never_overwritten() {
    use std::io::Write;
    let dir = tmp();
    let (p1, mut f1) = open_output(&dir, "mine", &[], STAMP).unwrap();
    f1.write_all(b"keep this").unwrap();
    drop(f1);
    assert_eq!(p1.file_name().unwrap().to_string_lossy(), format!("mine_{STAMP}.jsonl"));
    assert_eq!(p1.parent().unwrap(), dir.canonicalize().unwrap());
    // the same date and time again: a new file with a number, the first one untouched
    let (p2, _f2) = open_output(&dir, "mine", &[], STAMP).unwrap();
    assert_ne!(p1, p2, "a second file, not the first one again");
    assert_eq!(p2.file_name().unwrap().to_string_lossy(), format!("mine_1_{STAMP}.jsonl"));
    assert_eq!(std::fs::read_to_string(&p1).unwrap(), "keep this");
    // the default name
    let (p3, _f3) = open_output(&dir, "  ", &[], STAMP).unwrap();
    assert_eq!(p3.file_name().unwrap().to_string_lossy(), format!("distill_{STAMP}.jsonl"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_name_cannot_leave_the_folder() {
    let root = tmp();
    let chosen = root.join("chosen");
    std::fs::create_dir_all(&chosen).unwrap();
    let too_long = "n".repeat(MAX_BASE_CHARS + 1);
    let bads: Vec<&str> = vec!["../evil", "..\\evil", "a/b", "a\\b", "x:y", ".hidden", "con..trick", "name\0x", too_long.as_str()];
    for bad in bads {
        let e = open_output(&chosen, bad, &[], STAMP).unwrap_err();
        assert_eq!(code(&e), "err_distill_name", "{bad:?}");
    }
    // nothing was created, inside or outside the folder
    assert_eq!(std::fs::read_dir(&chosen).unwrap().count(), 0);
    let outside: Vec<String> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    assert_eq!(outside, vec!["chosen"], "nothing next to the chosen folder");
    // plain names are fine, with spaces, accents and dots
    for good in ["capitais", "Capitals 2", "perguntas-sobre-ciencia", "v1.2_final", "açaí"] {
        let (p, _f) = open_output(&chosen, good, &[], STAMP).unwrap();
        assert_eq!(p.parent().unwrap(), chosen.canonicalize().unwrap(), "{good}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_line_is_one_escaped_example_the_trainer_reads() {
    let prompt = "Say \"hi\" and a back\\slash,\nthen a new line\tand a tab: caf\u{e9} \u{1f600} {braces} [brackets]";
    let answer = "Line 1\nLine 2 with \"quotes\" and \\ and </script> and \u{2028} separator\r\nend";
    let line = jsonl_line(prompt, answer);
    assert!(!line.contains('\n') && !line.contains('\r'), "a JSONL line has no raw line break: {line}");
    let v: serde_json::Value = serde_json::from_str(&line).expect("the line is valid JSON");
    assert_eq!(v["messages"][0]["role"], "user");
    assert_eq!(v["messages"][0]["content"], prompt);
    assert_eq!(v["messages"][1]["role"], "assistant");
    assert_eq!(v["messages"][1]["content"], answer);
    // and the data loader of the LoRA trainer reads it back as one example
    let other = jsonl_line("A different question", "A different answer");
    let parsed = lora_data::parse("jsonl", &format!("{line}\n{other}\n"), &Caps::default()).expect("the trainer reads the file");
    assert_eq!(parsed.examples.len(), 2);
    assert_eq!(parsed.examples[0].msgs.len(), 2);
    assert_eq!(parsed.examples[0].msgs[0].role, "user");
    assert_eq!(parsed.examples[0].msgs[1].role, "assistant");
}

// ------------------------------------------------------------------------------------------------ the request

#[test]
fn the_request_is_checked() {
    let installed = vec!["a.gguf".to_string(), "b.gguf".to_string()];
    assert!(validate("a.gguf", &installed, true, 3).is_ok());
    assert_eq!(code(&validate("", &installed, true, 3).unwrap_err()), "err_distill_pick");
    assert_eq!(code(&validate("zzz.gguf", &installed, true, 3).unwrap_err()), "err_distill_model");
    assert_eq!(code(&validate("a.gguf", &installed, false, 3).unwrap_err()), "err_distill_ack", "the licence is confirmed by the person, never assumed");
    assert_eq!(code(&validate("a.gguf", &installed, true, 0).unwrap_err()), "err_distill_no_prompts");
}

#[test]
fn the_time_is_a_ceiling_from_the_measured_speed() {
    assert_eq!(estimate_seconds(100, 200, Some(10.0)), Some(2000));
    assert_eq!(estimate_seconds(1, 15, Some(10.0)), Some(2), "rounded up");
    assert_eq!(estimate_seconds(100, 200, None), None, "no speed measured yet: no number");
    assert_eq!(estimate_seconds(100, 200, Some(0.0)), None);
    assert_eq!(estimate_seconds(100, 200, Some(f64::NAN)), None);
    assert_eq!(estimate_seconds(100, 200, Some(-3.0)), None);
}

// ------------------------------------------------------------------------------------------------ the runner

#[tokio::test]
async fn every_prompt_becomes_one_example_in_order() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["one", "two", "three"], &cancel, &pause);
    let f = Fake { loaded: Some("c.gguf".into()), ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!(*f.calls.lock().unwrap(), vec!["one", "two", "three"], "one request at a time, in order");
    assert_eq!((v.status, v.handled, v.written, v.skipped_empty, v.total), ("done", 3, 3, 0, 3));
    assert_eq!(v.tokens, 36);
    assert_eq!(v.tok_s, Some(11.0), "33 tokens after the first of each, in 3 s");
    assert_eq!(v.eta_s, None, "nothing is left");
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"], "the model that was loaded before is put back");
    assert_eq!(v.restore, "restored");
    assert!(last_speed().is_some(), "the speed is kept for the estimate of the next job");
    let lines = lines_of(&path);
    assert_eq!(lines.len(), 3);
    for (i, line) in lines.iter().enumerate() {
        let j: serde_json::Value = serde_json::from_str(line).unwrap();
        let p = ["one", "two", "three"][i];
        assert_eq!(j["messages"][0]["content"], p);
        assert_eq!(j["messages"][1]["content"], format!("answer to {p}"));
    }
    // the trainer reads the whole file
    let parsed = lora_data::parse("jsonl", &std::fs::read_to_string(&path).unwrap(), &Caps::default()).unwrap();
    assert_eq!(parsed.examples.len(), 3);
    assert_eq!(parsed.examples[2].prompt(), "three");
    assert_eq!(parsed.examples[2].answer(), "answer to three");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn nothing_loaded_before_nothing_to_put_back() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["one"], &cancel, &pause);
    let f = Fake::default();
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    assert!(f.restored.lock().unwrap().is_empty());
    assert_eq!(view.lock().unwrap().restore, "none");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn cancel_keeps_what_was_written() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["a", "b", "c", "d", "e"], &cancel, &pause);
    // the flag is set while the first answer is made: the second prompt must never be asked
    let f = Fake { loaded: Some("c.gguf".into()), cancel_at: Some((1, cancel.clone())), ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!(*f.calls.lock().unwrap(), vec!["a"], "the other prompts were never asked");
    assert_eq!(v.status, "cancelled");
    assert_eq!((v.handled, v.written), (1, 1));
    assert_eq!(lines_of(&path).len(), 1, "the answer that was made is kept");
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"], "the previous model is put back after a cancel too");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn cancel_while_paused_ends_the_job() {
    let (cancel, pause) = flags();
    pause.store(true, Ordering::SeqCst);
    let (mut r, path, view) = setup(&["a", "b"], &cancel, &pause);
    let f = Fake::default();
    let none = || -> Option<u64> { None };
    let c2 = cancel.clone();
    let ctl = async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        c2.store(true, Ordering::SeqCst);
    };
    limited(async { tokio::join!(r.run(&f, &none), ctl) }).await;
    let v = view.lock().unwrap().clone();
    assert_eq!(v.status, "cancelled");
    assert_eq!(v.written, 0);
    assert!(f.calls.lock().unwrap().is_empty());
    assert!(path.exists(), "the (empty) file stays: nothing is deleted behind the person's back");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn pause_waits_until_resume() {
    let (cancel, pause) = flags();
    pause.store(true, Ordering::SeqCst);
    let (mut r, path, view) = setup(&["a", "b"], &cancel, &pause);
    let f = Fake::default();
    let none = || -> Option<u64> { None };
    let (p2, v2) = (pause.clone(), view.clone());
    let mut seen: Option<(View, usize)> = None;
    let ctl = async {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let v = v2.lock().unwrap().clone();
        seen = Some((v, f.calls.lock().unwrap().len()));
        p2.store(false, Ordering::SeqCst);
    };
    limited(async { tokio::join!(r.run(&f, &none), ctl) }).await;
    let (during, calls_during) = seen.unwrap();
    assert_eq!(during.status, "paused");
    assert_eq!(during.paused_for, Some("user"));
    assert_eq!((during.written, calls_during), (0, 0), "nothing is asked while paused");
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.written, v.paused_for), ("done", 2, None), "after the resume the job goes on to the end");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn low_memory_pauses_by_itself() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["a", "b"], &cancel, &pause);
    let f = Fake::default();
    let free = Arc::new(AtomicU64::new(100));
    let free2 = free.clone();
    let guard = move || Some(free2.load(Ordering::SeqCst));
    let (p2, v2, free3) = (pause.clone(), view.clone(), free.clone());
    let mut seen: Option<(View, bool)> = None;
    let ctl = async {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let v = v2.lock().unwrap().clone();
        seen = Some((v, p2.load(Ordering::SeqCst)));
        free3.store(4096, Ordering::SeqCst);
        p2.store(false, Ordering::SeqCst);
    };
    limited(async { tokio::join!(r.run(&f, &guard), ctl) }).await;
    let (during, flag_during) = seen.unwrap();
    assert_eq!((during.status, during.paused_for, during.written), ("paused", Some("memory"), 0), "the job stopped itself and says why");
    assert!(flag_during);
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.written), ("done", 2), "it goes on when the memory is back and the person resumes");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn empty_answers_are_not_written() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["a", "b", "c"], &cancel, &pause);
    let f = Fake { texts: vec![(2, String::new()), (3, "  \n ".to_string())], ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.handled, v.written, v.skipped_empty), ("done", 3, 1, 2));
    assert_eq!(lines_of(&path).len(), 1, "an example with no answer would teach silence");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn answers_that_hit_the_token_limit_are_counted() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["a", "b"], &cancel, &pause);
    let f = Fake { tokens: Some(256), ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!((v.written, v.cut), (2, 2), "written, but the person is told they were cut");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn a_failed_answer_stops_the_job_and_keeps_the_file() {
    let (cancel, pause) = flags();
    let (mut r, path, view) = setup(&["a", "b", "c"], &cancel, &pause);
    let f = Fake { loaded: Some("c.gguf".into()), fail_at: Some(2), ..Default::default() };
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert_eq!(v.status, "failed");
    assert_eq!(v.error.as_deref(), Some("boom"));
    assert_eq!((v.handled, v.written), (1, 1));
    assert_eq!(f.calls.lock().unwrap().len(), 2, "the third prompt was not asked");
    assert_eq!(lines_of(&path).len(), 1);
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"], "the previous model is put back after a failure too");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
