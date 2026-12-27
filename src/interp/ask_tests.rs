//! Tests of the program screen's flow (A63): a scripted model, the real checker and the real interpreter in this process (no child, no model file).
//! Planted bugs, `BURITI_PLANT_A63_INTERPASK=<n>` (test builds only); each must fail at least one test here:
//!   1 a program that does not work is never sent back     -> a_broken_program_is_repaired_with_its_error
//!   2 the model is not told the error                     -> a_broken_program_is_repaired_with_its_error
//!   3 the model is asked one time too many                -> a_program_that_never_works_is_shown_with_its_error
//!   4 an answer that is too long is run                   -> an_answer_that_is_too_long_is_not_run
//!   5 a refused program reaches the runner                -> a_refused_construct_never_reaches_the_runner
//!   6 the decimals that became floats are not reported    -> the_columns_that_become_floats_are_named
//!   7 a program that never reads the table is run        -> a67_a_bare_answer_that_never_reads_the_table_is_refused

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use async_trait::async_trait;

use super::{
    api::answer_json,
    ask::{ask, extract_program, float_columns, repair_note, system_prompt, Runner, EXAMPLES, REPAIRS},
    err_crash, err_runtime, err_steps,
    verify::{verify_source, BUILTINS},
    Limits,
};
use crate::{
    errcode::{code_of, english},
    grammar::Grammar,
    sheets::{self, ask::Model, Table},
};

fn table() -> Arc<Table> {
    let csv = "Date,Region,Status,Amount\n2024-01-10,North,paid,10.50\n2024-01-20,South,open,20.25\n2024-02-05,North,paid,30\n2024-02-11,South,paid,\n2024-03-02,South,paid,100.10\n";
    Arc::new(sheets::open(csv.as_bytes(), "sales.csv", None, Some(true), &sheets::Limits::default()).expect("the sample table"))
}

fn lim() -> Limits {
    Limits { max_steps: 300_000, max_wall_ms: 5000, ..Limits::default() }
}

/// The interpreter in this process, counting the programs that reach it.
fn runner(calls: &Arc<AtomicUsize>) -> Runner {
    let calls = calls.clone();
    Arc::new(move |code: &str, t: &Table| {
        calls.fetch_add(1, Ordering::SeqCst);
        super::run(code, Some(t.clone()), &lim())
    })
}

struct Script {
    replies: Mutex<Vec<String>>,
    seen: Mutex<Vec<Vec<(String, String)>>>,
}

impl Script {
    fn new(replies: &[&str]) -> Script {
        Script { replies: Mutex::new(replies.iter().map(|s| s.to_string()).collect()), seen: Mutex::new(vec![]) }
    }
    fn asked(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

#[async_trait]
impl Model for Script {
    async fn complete(&self, messages: &[(String, String)], _grammar: Option<Arc<Grammar>>) -> Result<String, String> {
        self.seen.lock().unwrap().push(messages.to_vec());
        let mut r = self.replies.lock().unwrap();
        if r.is_empty() {
            return Err("the script has no more replies".to_string());
        }
        Ok(r.remove(0))
    }
}

const GOOD: &str = "print(\"total\", sum(col(\"Amount\")));";
const BROKEN: &str = "let t = 0;\nfor r in rows() { t ++ r.Amount; }\nprint(t);";

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

#[tokio::test]
async fn a_good_program_runs_at_once_and_the_model_never_sees_the_whole_table() {
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[GOOD]));
    let a = ask(table(), "  what is the total?  ", &model, runner(&calls)).await.unwrap();
    assert_eq!(a.code, GOOD);
    assert_eq!(a.run.as_ref().unwrap().output, "total 160.85\n");
    assert!(a.error.is_none() && a.attempts.is_empty());
    assert_eq!((model.asked(), calls.load(Ordering::SeqCst)), (1, 1));
    let seen = model.seen.lock().unwrap();
    let all: String = seen[0].iter().map(|m| m.1.as_str()).collect::<Vec<_>>().join("\n");
    assert!(all.contains("\"Amount\" (decimal)") && all.contains("Question: what is the total?") && all.contains("2024-01-10"), "{all}");
    assert!(!all.contains("100.1") && !all.contains("2024-03-02"), "the fifth row stays here");
}

#[tokio::test]
async fn a_broken_program_is_repaired_with_its_error() {
    let fenced = format!("Here it is:\n```text\n{GOOD}\n```\nDone.");
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[BROKEN, &fenced]));
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert_eq!(a.code, GOOD);
    assert_eq!(a.run.as_ref().expect("the second program worked").output, "total 160.85\n");
    assert_eq!(a.attempts.len(), 1);
    assert_eq!((a.attempts[0].code.as_str(), code(&a.attempts[0].error).as_str()), (BROKEN, "err_interp_syntax"));
    let seen = model.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[1].iter().map(|m| m.0.as_str()).collect::<Vec<_>>(), ["system", "user", "assistant", "user"]);
    assert_eq!(seen[1][2].1, BROKEN);
    let note = &seen[1][3].1;
    assert!(note.contains(&english(&a.attempts[0].error)), "the error itself goes back: {note}");
    assert!(note.contains("Line 2 is: for r in rows()"), "with the line it points at: {note}");
}

#[tokio::test]
async fn a_runtime_error_names_the_columns_and_only_the_last_program_goes_back() {
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[BROKEN, "print(sum(col(\"Amont\")));", GOOD]));
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert_eq!(a.attempts.iter().map(|x| code(&x.error)).collect::<Vec<_>>(), ["err_interp_syntax", "err_interp_runtime"]);
    assert!(a.run.is_some());
    assert_eq!(calls.load(Ordering::SeqCst), 2, "the program with the syntax error never reached the runner");
    let seen = model.seen.lock().unwrap();
    assert_eq!(seen[2].len(), 4, "a small context: the first failure is not repeated");
    assert!(seen[2][3].1.contains("Region, Status, Amount"), "{}", seen[2][3].1);
}

#[tokio::test]
async fn a_program_that_never_works_is_shown_with_its_error() {
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[BROKEN, BROKEN, BROKEN, GOOD]));
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert_eq!(model.asked(), 1 + REPAIRS, "asked again at most {REPAIRS} times");
    assert!(a.run.is_none());
    assert_eq!(a.code, BROKEN, "the person sees the program and can correct it");
    assert_eq!(code(a.error.as_deref().unwrap()), "err_interp_syntax");
    assert_eq!(a.attempts.len(), REPAIRS);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let v = answer_json(&a, &float_columns(&table()));
    assert_eq!((v["ok"].as_bool(), v["output"].is_null(), v["attempts"].as_array().map(|x| x.len())), (Some(false), true, Some(REPAIRS)));
    assert_eq!(v["floats"][0], "Amount");
}

#[tokio::test]
async fn an_answer_that_is_too_long_is_not_run() {
    let long = format!("{}{GOOD}", "# a comment that goes on\n".repeat(400));
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[&long, GOOD]));
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert_eq!(a.attempts.len(), 1, "the long one was not accepted");
    assert_eq!(code(&a.attempts[0].error), "err_interp_refused");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let seen = model.seen.lock().unwrap();
    assert!(seen[1][2].1.chars().count() <= 4000, "the long reply is not sent back whole");
}

#[tokio::test]
async fn a_refused_construct_never_reaches_the_runner() {
    for (bad, want) in [("open(\"secrets.txt\");", "err_interp_refused"), ("import os\nprint(1);", "err_interp_syntax"), ("eval(\"1\");", "err_interp_refused")] {
        let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[bad, bad, bad]));
        let a = ask(table(), "read a file", &model, runner(&calls)).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0, "{bad}");
        assert_eq!(code(a.error.as_deref().unwrap()), want, "{bad}");
        assert!(a.run.is_none());
    }
}

#[tokio::test]
async fn a_program_that_prints_nothing_goes_back_and_then_is_shown_as_it_is() {
    let silent = "let x = sum(col(\"Amount\"));";
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[silent, GOOD]));
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert_eq!(code(&a.attempts[0].error), "err_interp_silent");
    assert!(model.seen.lock().unwrap()[1][3].1.contains("print(...)"));
    assert_eq!(a.run.unwrap().output, "total 160.85\n");
    // never prints: it did run, so it is not an error
    let model = Script::new(&[silent, silent, silent]);
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert!(a.error.is_none());
    assert_eq!(a.run.unwrap().output, "");
}

#[tokio::test]
async fn a67_a_bare_answer_that_never_reads_the_table_is_refused() {
    // seen on a real 0.5B model: the "program" is the number the model made up
    for bare in ["1700", "print(\"total\", 1700);", "# rows()\nprint(\"rows()\");", "let rows = 3;\nprint(rows);"] {
        let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&[bare, GOOD]));
        let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
        assert_eq!(code(&a.attempts[0].error), "err_interp_no_table", "{bare}");
        assert_eq!((a.run.unwrap().output.as_str(), calls.load(Ordering::SeqCst)), ("total 160.85\n", 1), "{bare}: only the second one ran");
        assert!(model.seen.lock().unwrap()[1][3].1.contains("compute it from rows()"), "{bare}");
    }
    // never reads it: an error, not a result
    let (calls, model) = (Arc::new(AtomicUsize::new(0)), Script::new(&["1700", "1700", "1700"]));
    let a = ask(table(), "the total", &model, runner(&calls)).await.unwrap();
    assert_eq!((code(a.error.as_deref().unwrap()).as_str(), a.run.is_none(), calls.load(Ordering::SeqCst)), ("err_interp_no_table", true, 0));
    // counting the rows or naming the columns is reading the table
    for ok in ["print(nrows());", "print(len(columns()));", "print(len(rows()));"] {
        let a = ask(table(), "how many", &Script::new(&[ok]), runner(&calls)).await.unwrap();
        assert!(a.error.is_none() && a.attempts.is_empty(), "{ok}");
    }
}

#[tokio::test]
async fn a_crash_of_the_runner_is_not_blamed_on_the_program() {
    let model = Script::new(&[GOOD, GOOD, GOOD]);
    let run: Runner = Arc::new(|_: &str, _: &Table| Err(err_crash()));
    let a = ask(table(), "the total", &model, run).await.unwrap();
    assert_eq!(model.asked(), 1, "the model cannot repair that");
    assert_eq!(code(a.error.as_deref().unwrap()), "err_interp_crash");
    assert_eq!(a.code, GOOD);
}

#[tokio::test]
async fn questions_tables_and_models_that_cannot_be_used_are_errors() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = Script::new(&[]);
    let long = "x".repeat(1001);
    for q in ["", "   ", long.as_str()] {
        assert_eq!(code(&ask(table(), q, &model, runner(&calls)).await.unwrap_err()), "err_sheet_question");
    }
    let mut big = (*table()).clone();
    big.rows = 2_000_000; // only the count is looked at
    assert_eq!(code(&ask(Arc::new(big), "q", &model, runner(&calls)).await.unwrap_err()), "err_interp_table");
    assert_eq!(model.asked(), 0, "none of these reached the model");
    assert!(ask(table(), "q", &model, runner(&calls)).await.unwrap_err().contains("no more replies"));
}

#[test]
fn every_example_of_the_prompt_works() {
    let want = ["South 120.35\nNorth 40.5\n", "30\n", "2024-03 70.1\n"];
    assert_eq!(EXAMPLES.len(), want.len());
    for ((q, src), w) in EXAMPLES.iter().zip(want) {
        verify_source(src, &Limits::default()).unwrap_or_else(|e| panic!("{q}: {}", english(&e)));
        let o = super::run(src, Some((*table()).clone()), &lim()).unwrap_or_else(|e| panic!("{q}: {}", english(&e)));
        assert_eq!(o.output, w, "{q}");
    }
}

#[test]
fn the_prompt_describes_every_function_and_stays_short() {
    let p = system_prompt();
    for (name, _, _) in BUILTINS {
        assert!(p.contains(&format!("{name}(")), "`{name}` is not in the reference");
    }
    assert!(p.len() < 7000, "{} bytes: a small context must hold it", p.len());
}

#[test]
fn the_program_is_taken_out_of_the_reply() {
    for (reply, want) in [
        ("print(1);", "print(1);"),
        ("  \nprint(1);\n", "print(1);"),
        ("```\nprint(1);\nprint(2);\n```", "print(1);\nprint(2);"),
        ("Sure:\n```python\nprint(1);\n```\nIt prints 1.\n```\nother\n```", "print(1);"),
        ("```print(1);```", "print(1);"),
        ("```let x = 1;\nprint(x);\n```", "let x = 1;\nprint(x);"),
        ("```\nprint(1);", "print(1);"),
        ("<think>```\nno\n```</think>\nprint(3);", "print(3);"),
        ("", ""),
        ("```", ""),
    ] {
        assert_eq!(extract_program(reply), want, "{reply:?}");
    }
}

#[test]
fn the_repair_note_quotes_the_line_only_when_there_is_one() {
    let n = repair_note(&err_runtime(2, "division by zero"), "let a = 0;\n  print(1 / a);");
    assert!(n.contains("division by zero") && n.contains("Line 2 is: print(1 / a);"), "{n}");
    let n = repair_note(&err_runtime(9, "division by zero"), "print(1);");
    assert!(!n.contains("is: "), "{n}");
    let e = verify_source("let a = 1;\nnope(a);", &Limits::default()).unwrap_err();
    assert!(repair_note(&e, "let a = 1;\nnope(a);").contains("Line 2 is: nope(a);"));
    assert!(!repair_note(&err_steps(10), "while true { }").contains("Line 10"), "a count of steps is not a line");
}

#[test]
fn the_columns_that_become_floats_are_named() {
    assert_eq!(float_columns(&table()), ["Amount"]);
    let whole = sheets::open(b"a,b\n1,x\n2,y\n", "w.csv", None, Some(true), &sheets::Limits::default()).unwrap();
    assert!(float_columns(&whole).is_empty(), "whole numbers stay exact");
}

#[test]
fn the_ask_route_is_owner_only() {
    assert_eq!(crate::lan::route_row("/api/interp/ask"), Some(crate::lan::RouteClass::Manage));
}
