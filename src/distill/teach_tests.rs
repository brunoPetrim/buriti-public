//! Unit tests of the guided flow "teach a small model" (A55-TEACH): the filter stage, the task file, the held-out comparison and the small pure
//! parts of its routes, all with a FAKE model (no model, no network, no server). Planted bugs, `BURITI_PLANT_A55_TEACH=<n>` (test builds only);
//! every one must be caught by at least one test below (the lead's `tools/plants.js` table row: filter `teach_tests::` for 1 to 18, and
//! `lora_teach::tests` for 20 to 23, which live in `src/native/lora_teach.rs`):
//!   1 a number is searched as text (`12` found in `112`)             -> a55_numbers_are_matched_by_value, a55_the_filter_drops_by_rule_and_counts
//!   2 the lower length bound is off by one                           -> a55_the_filter_drops_by_rule_and_counts
//!   3 the upper bound looks at the answer only (not the reasoning)   -> a55_the_filter_drops_by_rule_and_counts
//!   4 the think-block rule is ignored                                -> a55_the_filter_drops_by_rule_and_counts
//!   5 the expected answer is searched in the raw text (reasoning)    -> a55_the_filter_drops_by_rule_and_counts
//!   6 the limit of tasks is not applied                              -> a55_tasks_are_read_with_their_expected_answers_and_a_seeded_sample
//!   7 the seed is ignored by the shuffle                             -> a55_tasks_are_read_with_their_expected_answers_and_a_seeded_sample, a55_two_runs_with_the_same_seed_write_the_same_bytes
//!   8 a missing think block is counted as a short answer             -> a55_the_filter_drops_by_rule_and_counts
//!   9 the runner uses the expected answer of the next prompt         -> a55_a_run_writes_only_what_passes_and_reports_the_drops
//!  10 the held-out score reads the thinking too                      -> a55_the_held_out_table_counts_before_and_after
//!  11 the first run is counted as the second                         -> a55_the_held_out_table_counts_before_and_after
//!  12 the second run uses the first backend (no adapter)             -> a55_the_held_out_table_counts_before_and_after
//!  13 the cancel flag is not looked at                               -> a55_a_held_out_cancel_stops_the_run
//!  14 the table says every question was asked twice                  -> a55_the_held_out_table_counts_before_and_after
//!  15 a row with no expected answer is kept with an empty one        -> a55_the_held_out_file_leaves_out_rows_without_an_expected_answer
//!  16 the expected-answer rule is accepted without expected answers  -> a55_the_rules_of_a_request_are_checked
//!  17 shortest answer longer than the longest is accepted            -> a55_the_rules_of_a_request_are_checked
//!  18 the first example is the last one                              -> a55_the_first_example_is_the_first_line

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::{
    filter::{self, answer_has, judge, parse_tasks, split_think, Counts, Rules, Tasks, Verdict, Why},
    heldout::{self, parse_heldout, Final, Table},
    teach_api::{first_example_of, rules_of, FilterBody},
    *,
};
use crate::lora_data::{self, Caps};

static N: AtomicUsize = AtomicUsize::new(0);

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-teach-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("not coded: {e}"))
}

const STAMP: &str = "01012026_000000";

// ------------------------------------------------------------------------------------------------ the fake teacher

/// Answers by prompt (an unknown prompt gets an empty answer); can set a flag or fail at call number `n` (1-based).
#[derive(Default)]
struct Script {
    by_prompt: Vec<(String, String)>,
    calls: Mutex<Vec<String>>,
    cancel_at: Option<(usize, Arc<AtomicBool>)>,
    fail_at: Option<usize>,
}

fn script(rows: &[(&str, &str)]) -> Script {
    Script { by_prompt: rows.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(), ..Default::default() }
}

#[async_trait]
impl Backend for Script {
    async fn loaded(&self) -> Option<String> {
        None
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
        let text = self.by_prompt.iter().find(|(q, _)| *q == p.prompt).map(|(_, t)| t.clone()).unwrap_or_default();
        Ok(Answer { text, tokens: 12, first_token_ms: Some(100), total_ms: 1100 })
    }
    async fn restore(&self, _model: &str) -> Result<(), String> {
        Ok(())
    }
}

async fn limited<F: std::future::Future>(f: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(5), f).await.expect("the job did not stop in time")
}

fn flags() -> (Arc<AtomicBool>, Arc<AtomicBool>) {
    (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)))
}

/// A runner with the filter stage on, over a new folder.
fn setup(prompts: &[String], rules: Rules, expected: Vec<Option<String>>) -> (Runner, PathBuf, Arc<Mutex<View>>) {
    let (cancel, pause) = flags();
    let dir = tmp();
    let (path, file) = open_output(&dir, "", &[], STAMP).unwrap();
    let p = Params {
        model: "t.gguf".into(),
        prompts: prompts.to_vec(),
        max_tokens: 256,
        temperature: 0.0,
        answer_timeout: Duration::from_millis(500),
        load_timeout: Duration::from_millis(500),
        min_free_mb: 768,
        poll: Duration::from_millis(5),
    };
    let r = Runner::new(p, file, path.display().to_string(), cancel, pause).with_filter(rules, expected);
    let v = r.view_handle();
    (r, path, v)
}

fn lines_of(path: &PathBuf) -> Vec<String> {
    std::fs::read_to_string(path).unwrap().lines().map(str::to_string).collect()
}

// ------------------------------------------------------------------------------------------------ the expected answer and the think block

#[test]
fn a55_numbers_are_matched_by_value() {
    assert!(answer_has("It is 12.", "12"));
    assert!(!answer_has("It is 112.", "12"), "12 is not inside 112");
    assert!(!answer_has("It is 12.5", "12"), "12 is not 12.5");
    assert!(answer_has("It is 12.50", "12.5"));
    assert!(answer_has("1,000 apples", "1000"), "a comma before exactly three digits is a thousands separator");
    assert!(answer_has("I paid 3,5 euros", "3.5"), "any other comma between digits is a decimal comma");
    assert!(answer_has("x = -3", "-3"));
    assert!(!answer_has("5-3", "-3"), "a minus after a digit is not a sign");
    assert!(answer_has("The capital is  PARIS.", "paris"), "text: no case, no runs of spaces");
    assert!(!answer_has("Lyon", "paris"));
    assert!(answer_has("anything", ""), "no expectation: nothing to check");
    assert_eq!(filter::numbers_in("a 1,000,000 b 2.5 c -7."), vec![1_000_000.0, 2.5, -7.0]);
}

#[test]
fn a55_think_blocks_are_split_strictly() {
    let p = split_think("<think>\nstep one\n</think>\n\nThe answer is 4.");
    assert_eq!((p.reasoning.as_deref(), p.answer.as_str(), p.well_formed), (Some("step one"), "The answer is 4.", true));
    let p = split_think("step one\n</think>\nfour");
    assert_eq!((p.reasoning.as_deref(), p.answer.as_str(), p.well_formed), (Some("step one"), "four", true), "a lone closing tag (the opening one was in the prompt)");
    let p = split_think("<think>cut off");
    assert_eq!((p.reasoning, p.answer.as_str(), p.well_formed), (None, "", false), "a thought that never closes");
    let p = split_think("<think></think>four");
    assert_eq!((p.reasoning, p.answer.as_str(), p.well_formed), (None, "four", false), "an empty block");
    let p = split_think("plain");
    assert_eq!((p.reasoning, p.answer.as_str(), p.well_formed), (None, "plain", true));
    assert!(!split_think("<think>a</think>b<think>c</think>d").well_formed, "two blocks");
}

#[test]
fn a55_the_filter_drops_by_rule_and_counts() {
    let rules = Rules { min_chars: 5, max_chars: 60, require_think: true, keep_think: true, check_expected: true };
    let long_thought = format!("<think>{}</think>The answer is 4.", "r".repeat(100));
    let cases: Vec<(&str, String, Option<&str>)> = vec![
        ("good", "<think>2 plus 2 is 4</think>The answer is 4.".to_string(), Some("4")),
        ("plain text", "The answer is 4.".to_string(), Some("4")),
        ("cut thought", "<think>hmm 4".to_string(), Some("4")),
        ("empty", "  ".to_string(), Some("4")),
        ("thought only", "<think>x</think>".to_string(), Some("4")),
        ("short", "<think>x</think>ok".to_string(), None),
        ("exactly the minimum", "<think>x</think>abcde".to_string(), None),
        ("long reasoning", long_thought, Some("4")),
        ("wrong answer, lucky thought", "<think>maybe 4</think>The answer is 5.".to_string(), Some("4")),
        ("112 is not 12", "<think>t</think>The answer is 112.".to_string(), Some("12")),
    ];
    let want: Vec<Verdict> = vec![
        Verdict::Keep("<think>\n2 plus 2 is 4\n</think>\n\nThe answer is 4.".to_string()),
        Verdict::Drop(Why::NoThink),
        Verdict::Drop(Why::NoThink),
        Verdict::Drop(Why::Empty),
        Verdict::Drop(Why::NoThink),
        Verdict::Drop(Why::TooShort),
        Verdict::Keep("<think>\nx\n</think>\n\nabcde".to_string()),
        Verdict::Drop(Why::TooLong),
        Verdict::Drop(Why::WrongAnswer),
        Verdict::Drop(Why::WrongAnswer),
    ];
    let mut counts = Counts::default();
    for ((name, raw, exp), w) in cases.iter().zip(want.iter()) {
        let got = judge(raw, *exp, &rules);
        assert_eq!(&got, w, "{name}");
        if let Verdict::Drop(why) = got {
            counts.add(why);
        }
    }
    assert_eq!(counts, Counts { too_short: 1, too_long: 1, no_think: 3, wrong_answer: 2 });
    assert_eq!(counts.total(), 7);
    // the neutral rules keep any non-empty answer and write the answer without the think block
    let plain = Rules::default();
    assert_eq!(judge("<think>x</think>four", None, &plain), Verdict::Keep("four".to_string()));
    assert_eq!(judge("four", Some("nine"), &plain), Verdict::Keep("four".to_string()), "the expected answer is only checked when asked for");
    assert_eq!(judge("", None, &plain), Verdict::Drop(Why::Empty));
    // keep_think without require_think: a missing block is not an error, the answer alone is written
    let soft = Rules { keep_think: true, ..Rules::default() };
    assert_eq!(judge("four", None, &soft), Verdict::Keep("four".to_string()));
}

// ------------------------------------------------------------------------------------------------ the task file

#[test]
fn a55_tasks_are_read_with_their_expected_answers_and_a_seeded_sample() {
    let text = "\u{feff}prompt\texpected\nWhat is 2+2?\t4\r\nCapital of France?\tParis\nWhat is 2+2?\t5\nNo expectation here\nline two\\nbroken\t7\n\n\t\n";
    let t = parse_tasks(text, 100, None);
    assert_eq!(t.prompts, vec!["What is 2+2?", "Capital of France?", "No expectation here", "line two\nbroken"]);
    assert_eq!(t.expected, vec![Some("4".to_string()), Some("Paris".to_string()), None, Some("7".to_string())]);
    assert_eq!((t.skipped_dupes, t.with_expected, t.capped, t.skipped_long), (1, 3, false, 0));
    // the limit
    let twenty: String = (0..20).map(|i| format!("q{i}\t{i}\n")).collect();
    let t = parse_tasks(&twenty, 5, None);
    assert_eq!(t.prompts, vec!["q0", "q1", "q2", "q3", "q4"]);
    assert!(t.capped, "the person is told that more tasks were left out");
    // the seeded sample: the same seed gives the same sample, another seed another one, and every prompt keeps its own expected answer
    let a = parse_tasks(&twenty, 5, Some(1));
    let b = parse_tasks(&twenty, 5, Some(1));
    let c = parse_tasks(&twenty, 5, Some(2));
    assert_eq!(a, b, "same seed, same sample");
    assert_ne!(a.prompts, c.prompts, "another seed, another sample");
    assert_ne!(a.prompts, t.prompts, "a seeded sample is not the first lines");
    assert_eq!(a.prompts.len(), 5);
    for (p, e) in a.prompts.iter().zip(a.expected.iter()) {
        assert_eq!(e.as_deref(), Some(&p[1..]), "the expected answer follows its prompt through the shuffle");
    }
    // a prompt that is too long is skipped and counted
    let long = format!("{}\t1\nshort\t2\n", "x".repeat(MAX_PROMPT_CHARS + 1));
    let t = parse_tasks(&long, 10, None);
    assert_eq!((t.prompts.len(), t.skipped_long), (1, 1));
}

// ------------------------------------------------------------------------------------------------ the runner with the filter

#[tokio::test]
async fn a55_a_run_writes_only_what_passes_and_reports_the_drops() {
    let t = parse_tasks("p1\t4\np2\t7\np3\t4\np4\t4\np5\t9\n", 100, None);
    let rules = Rules { require_think: true, keep_think: true, check_expected: true, ..Rules::default() };
    let (mut r, path, view) = setup(&t.prompts, rules, t.expected.clone());
    let f = script(&[
        ("p1", "<think>two plus two</think>The answer is 4."),
        ("p2", "<think>hmm</think>The answer is 4."),
        ("p3", "The answer is 4."),
        ("p4", ""),
        ("p5", "<think>ok</think>It is 9 indeed."),
    ]);
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert!(v.filter_on);
    assert_eq!((v.status, v.handled, v.written, v.skipped_empty), ("done", 5, 2, 1));
    assert_eq!(v.drops, Counts { too_short: 0, too_long: 0, no_think: 1, wrong_answer: 1 });
    let lines = lines_of(&path);
    assert_eq!(lines.len(), 2);
    let first: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(first["messages"][0]["content"], "p1");
    assert_eq!(first["messages"][1]["content"], "<think>\ntwo plus two\n</think>\n\nThe answer is 4.");
    // the trainer reads the file as it is
    let parsed = lora_data::parse("jsonl", &std::fs::read_to_string(&path).unwrap(), &Caps::default()).unwrap();
    assert_eq!(parsed.examples.len(), 2);
    assert!(parsed.examples[1].msgs[1].content.contains("</think>"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[tokio::test]
async fn a55_the_plain_data_step_is_unchanged_without_a_filter() {
    let (cancel, pause) = flags();
    let dir = tmp();
    let (path, file) = open_output(&dir, "", &[], STAMP).unwrap();
    let p = Params {
        model: "t.gguf".into(),
        prompts: vec!["a".into(), "b".into()],
        max_tokens: 256,
        temperature: 0.0,
        answer_timeout: Duration::from_millis(500),
        load_timeout: Duration::from_millis(500),
        min_free_mb: 768,
        poll: Duration::from_millis(5),
    };
    let mut r = Runner::new(p, file, path.display().to_string(), cancel, pause);
    let view = r.view_handle();
    let f = script(&[("a", "<think>x</think>hello"), ("b", "")]);
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    let v = view.lock().unwrap().clone();
    assert!(!v.filter_on);
    assert_eq!((v.written, v.skipped_empty, v.drops.total()), (1, 1, 0));
    let j: serde_json::Value = serde_json::from_str(&lines_of(&path)[0]).unwrap();
    assert_eq!(j["messages"][1]["content"], "hello", "the plain step still removes the think block");
    let _ = std::fs::remove_dir_all(&dir);
}

async fn run_seeded(seed: u64) -> (Vec<u8>, Vec<String>) {
    let text: String = (0..12).map(|i| format!("q{i}\t{i}\n")).collect();
    let t: Tasks = parse_tasks(&text, 8, Some(seed));
    let rows: Vec<(String, String)> = (0..12).map(|i| (format!("q{i}"), format!("<think>t</think>The result is {i}."))).collect();
    let f = Script { by_prompt: rows, ..Default::default() };
    let rules = Rules { require_think: true, keep_think: true, check_expected: true, ..Rules::default() };
    let (mut r, path, view) = setup(&t.prompts, rules, t.expected.clone());
    let none = || -> Option<u64> { None };
    limited(r.run(&f, &none)).await;
    assert_eq!(view.lock().unwrap().written, 8, "every answer of the fake teacher is right");
    let calls = f.calls.lock().unwrap().clone();
    let bytes = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    (bytes, calls)
}

#[tokio::test]
async fn a55_two_runs_with_the_same_seed_write_the_same_bytes() {
    let (a, calls_a) = run_seeded(42).await;
    let (b, calls_b) = run_seeded(42).await;
    assert_eq!(a, b, "same prompt file, same seed, same teacher: the same file, byte for byte");
    assert_eq!(calls_a, calls_b);
    assert_eq!(calls_a.len(), 8);
    let (c, calls_c) = run_seeded(43).await;
    assert_ne!(calls_a, calls_c, "another seed asks another sample");
    assert_ne!(a, c);
    // each line pairs its prompt with the answer written for that prompt
    for line in String::from_utf8(a).unwrap().lines() {
        let j: serde_json::Value = serde_json::from_str(line).unwrap();
        let q = j["messages"][0]["content"].as_str().unwrap();
        assert!(j["messages"][1]["content"].as_str().unwrap().ends_with(&format!("The result is {}.", &q[1..])), "{line}");
    }
}

// ------------------------------------------------------------------------------------------------ the held-out comparison

fn held_params(items: Vec<(String, String)>) -> heldout::Params {
    heldout::Params { model: "t.gguf".into(), items, max_tokens: 64, answer_timeout: Duration::from_millis(500), load_timeout: Duration::from_millis(500) }
}

fn four() -> heldout::Heldout {
    parse_heldout("q1\t1\nq2\t2\nq3\t3\nq4\t4\n")
}

#[tokio::test]
async fn a55_the_held_out_table_counts_before_and_after() {
    let h = four();
    let base = script(&[("q1", "1"), ("q2", "wrong"), ("q3", "nope"), ("q4", "<think>the answer is 4</think>I do not know")]);
    let tuned = script(&[("q1", "1"), ("q2", "2"), ("q3", "It is 3"), ("q4", "4")]);
    let view = Mutex::new(heldout::View::new("t.gguf", Some("adapter".to_string()), &h));
    let cancel = AtomicBool::new(false);
    let fin = limited(heldout::run(&held_params(h.items.clone()), &view, &cancel, &base, Some(&tuned))).await;
    heldout::finish(&view, fin.clone(), None);
    assert_eq!(fin, Final::Done);
    let v = view.lock().unwrap().clone();
    assert_eq!(v.table, Table { prompts: 4, correct_before: 1, correct_after: 4 }, "a thought that mentions the answer does not count");
    assert_eq!((v.status, v.handled, v.steps_total, v.has_after), ("done", 8, 8, true));
    let before: Vec<Option<bool>> = v.rows.iter().map(|r| r.before).collect();
    let after: Vec<Option<bool>> = v.rows.iter().map(|r| r.after).collect();
    assert_eq!(before, vec![Some(true), Some(false), Some(false), Some(false)]);
    assert_eq!(after, vec![Some(true); 4]);
    assert_eq!(base.calls.lock().unwrap().len(), 4, "each run asks every question once");
    assert_eq!(tuned.calls.lock().unwrap().len(), 4, "and the second run goes to the second backend");
}

#[tokio::test]
async fn a55_a_held_out_run_without_an_adapter_has_no_second_column() {
    let h = four();
    let base = script(&[("q1", "1"), ("q2", "2")]);
    let view = Mutex::new(heldout::View::new("t.gguf", None, &h));
    let cancel = AtomicBool::new(false);
    let fin = limited(heldout::run(&held_params(h.items.clone()), &view, &cancel, &base, None)).await;
    heldout::finish(&view, fin, None);
    let v = view.lock().unwrap().clone();
    assert_eq!(v.table, Table { prompts: 4, correct_before: 2, correct_after: 0 });
    assert_eq!((v.has_after, v.steps_total, v.handled), (false, 4, 4));
    assert!(v.rows.iter().all(|r| r.after.is_none()));
}

#[tokio::test]
async fn a55_a_held_out_cancel_stops_the_run() {
    let h = four();
    let cancel = Arc::new(AtomicBool::new(false));
    let base = Script { cancel_at: Some((2, cancel.clone())), ..script(&[("q1", "1"), ("q2", "2"), ("q3", "3"), ("q4", "4")]) };
    let view = Mutex::new(heldout::View::new("t.gguf", None, &h));
    let fin = limited(heldout::run(&held_params(h.items.clone()), &view, &cancel, &base, None)).await;
    assert_eq!(fin, Final::Cancelled);
    assert_eq!(base.calls.lock().unwrap().len(), 2, "the third question was never asked");
    heldout::finish(&view, fin, None);
    assert_eq!(view.lock().unwrap().status, "cancelled");
    // a failed answer stops it with the error
    let failing = Script { fail_at: Some(2), ..script(&[("q1", "1")]) };
    let view = Mutex::new(heldout::View::new("t.gguf", None, &h));
    let fin = limited(heldout::run(&held_params(h.items.clone()), &view, &AtomicBool::new(false), &failing, None)).await;
    assert_eq!(fin, Final::Failed("boom".to_string()));
    heldout::finish(&view, fin, Some("put-back failed".to_string()));
    let v = view.lock().unwrap().clone();
    assert_eq!((v.status, v.error.as_deref(), v.restore_error.as_deref()), ("failed", Some("boom"), Some("put-back failed")));
}

#[test]
fn a55_the_held_out_file_leaves_out_rows_without_an_expected_answer() {
    let h = parse_heldout("prompt\texpected\nq1\t1\nq2\nq3\t\nq4\t4\nq1\t9\n");
    assert_eq!(h.items, vec![("q1".to_string(), "1".to_string()), ("q4".to_string(), "4".to_string())], "a row that cannot be scored is not asked");
    assert_eq!((h.no_expected, h.skipped_dupes), (2, 1));
}

// ------------------------------------------------------------------------------------------------ the routes' pure parts

#[test]
fn a55_the_rules_of_a_request_are_checked() {
    assert_eq!(rules_of(&FilterBody::default(), None), Ok(Rules::default()));
    let bad = FilterBody { min_chars: Some(10), max_chars: Some(5), ..Default::default() };
    assert_eq!(code(&rules_of(&bad, None).unwrap_err()), "err_teach_bounds");
    let wants = FilterBody { check_expected: true, ..Default::default() };
    assert_eq!(code(&rules_of(&wants, None).unwrap_err()), "err_teach_no_expected", "no task file");
    let none = Tasks { prompts: vec!["a".into()], expected: vec![None], ..Default::default() };
    assert_eq!(code(&rules_of(&wants, Some(&none)).unwrap_err()), "err_teach_no_expected", "a task file with no expected answer");
    let some = Tasks { prompts: vec!["a".into()], expected: vec![Some("1".into())], with_expected: 1, ..Default::default() };
    assert!(rules_of(&wants, Some(&some)).unwrap().check_expected);
    let big = FilterBody { max_chars: Some(10_000_000), ..Default::default() };
    assert_eq!(rules_of(&big, None).unwrap().max_chars, filter::MAX_CHARS_LIMIT);
}

#[test]
fn a55_the_first_example_is_the_first_line() {
    let text = format!("{}\n{}\n", jsonl_line("first question", "first answer"), jsonl_line("second question", "second answer"));
    let e = first_example_of(&text).unwrap();
    assert_eq!(e.prompt(), "first question");
    assert_eq!(e.answer(), "first answer");
    assert!(first_example_of("").is_err(), "an empty file has no example");
    let _ = first_example_of("not json at all\n"); // whatever the answer, never a panic
}
