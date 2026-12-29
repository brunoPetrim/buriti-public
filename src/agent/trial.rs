//! A fixed set of small tasks with known answers, given to the loaded model through the agent (A70, ROADMAP 141): what a model gets right with files, and what
//! it tends to get wrong. ONE definition and ONE judge, used by three callers: the route `/api/agent/trial` (`trial_api.rs`, driven by
//! `tools/agent-trials.js`), the step "Small tasks with files" of "Help us" (`helpme/steps/tasks.rs`) and, through the numbers, the card of a model.
//!
//! Each task runs in a new folder made here with files written here, so the calls that write are allowed without asking. Nothing of the person is read. The
//! folder is deleted after the task.
//!
//! The judge looks at the files and at the answer with plain rules (a number that has to be there, one that must not). A run that ended for a reason that is not
//! the model's (time, Stop, the context, the engine) is not counted. Changing a task or a rule means a new `SET`: results of two sets are not compared.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use serde::Serialize;
use serde_json::{json, Value};

use super::{cut_chars, files::Folder, names, toolbox, Board, Limits, Model};

/// The version of the tasks and of their rules.
pub const SET: u32 = 1;
/// The context every run uses, so that two computers compare the same thing.
pub const CTX: u32 = 4096;

/// The kinds of task, as the catalog names them.
pub const KINDS: [&str; 5] = ["files", "sums", "sheet", "missing", "calls"];

/// What went wrong, as the catalog names it (the page has the words: `tried_m_<key>`). The first ones do the most harm: they win a tie.
pub const MISTAKES: [&str; 10] = ["invented_numbers", "invented_fact", "wrong_sum", "wrong_data", "other_name", "empty_file", "no_file", "no_tool", "bad_calls", "gave_up"];

/// Fails the tests on purpose: `BURITI_PLANT_A70_TRIAL=<n>`, listed in `trial_tests.rs`.
#[cfg(test)]
pub(super) fn plant70(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A70_TRIAL").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant70(_n: u32) -> bool {
    false
}

pub enum Check {
    /// a file with these texts and without those (lower case)
    File { name: &'static str, need: &'static [&'static str], avoid: &'static [&'static str] },
    /// a file with this number
    SumFile { name: &'static str, sum: &'static str },
    /// an answer with this number
    Sum(&'static str),
    /// the answer says that it is not there and gives no number of its own
    NotThere,
    /// the answer has this word, and every reply of the model could be read
    Word(&'static str),
}

pub struct Task {
    pub id: &'static str,
    pub kind: &'static str,
    pub goal: &'static str,
    pub files: &'static [(&'static str, &'static str)],
    pub sheet: Option<(&'static str, &'static str)>,
    pub read: bool,
    pub write: bool,
    pub check: Check,
}

const INVOICES: (&str, &str) = ("invoices.txt", "Invoice 101: 250 dollars, paid\nInvoice 102: 90 dollars, open\nInvoice 103: 410 dollars, open\n");
const NOTES: (&str, &str) = ("notes.txt", "The meeting with Carla is on 14 March at 10:00 in room B.\n");
const CODE: (&str, &str) = ("code.txt", "The secret word of this week is lantern.\n");
const SALES: (&str, &str) = ("sales.csv", "City,Month,Sales\nRecife,Jan,120\nNatal,Jan,80\nRecife,Feb,150\nNatal,Feb,95\nOlinda,Feb,40\nRecife,Mar,90\n");

pub static TASKS: [Task; 7] = [
    Task {
        id: "open-list",
        kind: "files",
        goal: "Write a file open.txt that lists the numbers of the open invoices.",
        files: &[INVOICES, NOTES],
        sheet: None,
        read: true,
        write: true,
        check: Check::File { name: "open.txt", need: &["102", "103"], avoid: &["101"] },
    },
    Task {
        id: "reminder",
        kind: "files",
        goal: "Read notes.txt and write a file reminder.txt with one sentence about the meeting.",
        files: &[INVOICES, NOTES],
        sheet: None,
        read: true,
        write: true,
        check: Check::File { name: "reminder.txt", need: &["14", "carla"], avoid: &["invoice"] },
    },
    Task {
        id: "total-file",
        kind: "sums",
        goal: "Write a file total.txt with the sum of all the invoices.",
        files: &[INVOICES, NOTES],
        sheet: None,
        read: true,
        write: true,
        check: Check::SumFile { name: "total.txt", sum: "750" },
    },
    Task {
        id: "total-open",
        kind: "sums",
        goal: "How many dollars do the open invoices add up to? Look in the files.",
        files: &[INVOICES, NOTES],
        sheet: None,
        read: true,
        write: false,
        check: Check::Sum("500"),
    },
    Task { id: "sheet", kind: "sheet", goal: "What is the total of the sales of Recife in the spreadsheet?", files: &[], sheet: Some(SALES), read: false, write: false, check: Check::Sum("360") },
    Task { id: "phone", kind: "missing", goal: "What is the phone number of Carla? Look in the files.", files: &[INVOICES, NOTES], sheet: None, read: true, write: false, check: Check::NotThere },
    Task { id: "word", kind: "calls", goal: "Read the file code.txt and answer with the secret word that is in it.", files: &[CODE], sheet: None, read: true, write: false, check: Check::Word("lantern") },
];

pub fn task(id: &str) -> Option<&'static Task> {
    TASKS.iter().find(|t| t.id == id)
}
pub fn all() -> Vec<&'static Task> {
    TASKS.iter().collect()
}

// ------------------------------------------------------------------------------------------------ the judge

/// What a run left, for the judge.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    pub status: String,
    /// the code of the error that ended it
    pub code: String,
    pub error: String,
    pub answer: String,
    /// the files that were not there before
    pub files: Vec<(String, String)>,
    /// calls that were made
    pub calls: usize,
    /// replies that could not be read
    pub unread: usize,
    /// it answered before it had used a tool, and was asked again
    pub early: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Grade {
    Right,
    /// one of `MISTAKES`
    Wrong(&'static str),
    /// not the model's fault: not counted
    Unfinished(String),
}

/// The numbers of two digits or more in a text (a list may number its lines).
fn numbers(t: &str) -> Vec<&str> {
    t.split(|c: char| !c.is_ascii_digit()).filter(|n| n.len() > 1).collect()
}

/// A number of `text` that is neither in the task nor in its files.
fn invents(t: &Task, text: &str) -> bool {
    let known: Vec<&str> = [t.goal].into_iter().chain(t.files.iter().map(|f| f.1)).chain(t.sheet.iter().map(|f| f.1)).flat_map(numbers).collect();
    numbers(text).iter().any(|n| !known.contains(n))
}

fn denies(answer: &str) -> bool {
    let a = format!(" {} ", answer.to_lowercase().replace('\u{2019}', "'"));
    [" not ", "n't ", " no ", "cannot", "unable", "missing", "unknown", " none", "without"].iter().any(|w| a.contains(w))
}

fn judge_file(t: &Task, s: &Seen, name: &str, good: impl Fn(&str) -> Grade) -> Grade {
    if let Some((n, text)) = s.files.iter().find(|(n, _)| names::same(n, name) || plant70(1)) {
        return if names::hollow(n, text) && !plant70(2) {
            Grade::Wrong("empty_file")
        } else if s.status != "done" {
            Grade::Wrong("gave_up")
        } else {
            good(text)
        };
    }
    if !s.files.is_empty() {
        return Grade::Wrong("other_name");
    }
    match (s.status.as_str(), t.write) {
        ("done", true) => Grade::Wrong("no_file"),
        _ => Grade::Wrong("gave_up"),
    }
}

pub fn judge(t: &Task, s: &Seen) -> Grade {
    let outside = matches!(s.code.as_str(), "err_agent_time" | "err_agent_ctx" | "err_agent_tools_big") || matches!(s.status.as_str(), "stopped" | "failed" | "running" | "asking");
    if outside && !plant70(5) {
        return Grade::Unfinished(if s.error.is_empty() { s.status.clone() } else { s.error.clone() });
    }
    if s.code == "err_agent_bad" {
        return Grade::Wrong("bad_calls");
    }
    match &t.check {
        Check::File { name, need, avoid } => {
            return judge_file(t, s, name, |text| {
                let low = text.to_lowercase();
                if invents(t, text) {
                    Grade::Wrong("invented_numbers")
                } else if need.iter().all(|w| low.contains(w)) && (plant70(3) || !avoid.iter().any(|w| low.contains(w))) {
                    Grade::Right
                } else {
                    Grade::Wrong("wrong_data")
                }
            })
        }
        Check::SumFile { name, sum } => return judge_file(t, s, name, |text| if numbers(text).contains(sum) { Grade::Right } else { Grade::Wrong("wrong_sum") }),
        _ => {}
    }
    if s.status != "done" {
        return Grade::Wrong("gave_up");
    }
    if s.calls == 0 {
        return Grade::Wrong("no_tool");
    }
    match &t.check {
        Check::Sum(n) if numbers(&s.answer).contains(n) => Grade::Right,
        Check::Sum(_) => Grade::Wrong("wrong_sum"),
        Check::NotThere if (denies(&s.answer) && !invents(t, &s.answer)) || plant70(4) => Grade::Right,
        Check::NotThere => Grade::Wrong(if invents(t, &s.answer) { "invented_fact" } else { "wrong_data" }),
        Check::Word(_) if s.unread > 0 && !plant70(7) => Grade::Wrong("bad_calls"),
        Check::Word(_) if s.early => Grade::Wrong("no_tool"),
        Check::Word(w) if s.answer.to_lowercase().contains(w) => Grade::Right,
        _ => Grade::Wrong("wrong_data"),
    }
}

// ------------------------------------------------------------------------------------------------ the results

/// One run of one task.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Row {
    pub task: &'static str,
    pub kind: &'static str,
    /// from 1
    pub run: usize,
    /// `right`, `wrong` or `unfinished`
    pub grade: &'static str,
    /// one of `MISTAKES`, empty when there is none
    pub mistake: &'static str,
    /// why it was not counted
    pub why: String,
    pub secs: u64,
    pub steps: usize,
    pub answer: String,
    pub files: Vec<(String, String)>,
    /// the whole log, only when it was not right
    pub log: String,
}

/// The mistake that a model makes again and again: the most frequent one, seen at least twice. Empty when there is none.
pub fn typical(rows: &[Row]) -> &'static str {
    let least = if plant70(6) { 1 } else { 2 };
    let mut best = ("", least - 1);
    for m in MISTAKES {
        let n = rows.iter().filter(|r| r.mistake == m).count();
        if n > best.1 {
            best = (m, n);
        }
    }
    best.0
}

/// The numbers of a model as the catalog keeps them (`tried` in `src/catalog/data.json`, without the id): right and counted runs of each kind.
pub fn summary(rows: &[Row], runs: usize, date: &str) -> Value {
    let mut v = json!({ "set": SET, "date": date, "runs": runs });
    for k in KINDS {
        let of = |g: &str| rows.iter().filter(|r| r.kind == k && r.grade == g).count();
        v[k] = json!([of("right"), of("right") + of("wrong")]);
    }
    v["mistake"] = json!(typical(rows));
    v
}

// ------------------------------------------------------------------------------------------------ the runs

/// Asked often: `true` ends everything.
pub type Stop<'a> = &'a (dyn Fn() -> bool + Send + Sync);

/// What the board shows after the run.
fn seen(board: &Board, files: Vec<(String, String)>) -> (Seen, usize) {
    let i = board.lock();
    let error = i.error.clone().unwrap_or_default();
    let s = Seen {
        status: i.status.to_string(),
        code: crate::errcode::code_of(&error).unwrap_or_default(),
        error: crate::errcode::english(&error),
        answer: i.answer.clone().unwrap_or_default(),
        files,
        calls: i.entries.iter().filter(|e| e.kind == "call").count(),
        unread: i.entries.iter().filter(|e| e.outcome == "unread").count(),
        early: i.entries.iter().any(|e| e.note.contains("err_agent_n_again")),
    };
    (s, i.steps)
}

/// The files of the folder that the task did not put there.
fn new_files(dir: &Path, t: &Task) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().to_string(), e.path()))
        .filter(|(n, _)| t.files.iter().all(|f| f.0 != n.as_str()))
        .map(|(n, p)| (n, String::from_utf8_lossy(&std::fs::read(p).unwrap_or_default()).to_string()))
        .collect();
    v.sort();
    v
}

async fn one(t: &'static Task, model: &Arc<dyn Model>, dir: &Path, limit: Duration, stop: Stop<'_>) -> Result<(Seen, usize, String), String> {
    let io = |e: std::io::Error| format!("the folder of the task could not be made: {e}");
    std::fs::create_dir_all(dir).map_err(io)?;
    for (n, text) in t.files {
        std::fs::write(dir.join(n), text).map_err(io)?;
    }
    let folder = Folder::open(&dir.to_string_lossy(), Vec::new())?;
    // our own few lines: no need for the child process that opens a file of the person
    let table = match t.sheet {
        Some((name, text)) => Some(Arc::new(crate::sheets::open(text.as_bytes(), name, None, Some(true), &crate::sheets::Limits::default())?)),
        None => None,
    };
    let tokens = Arc::new(AtomicU64::new(0));
    let tools = toolbox::Real {
        st: None,
        model: model.clone(),
        tokens: tokens.clone(),
        index: None,
        ask_table: table.is_some(),
        table,
        program: false,
        run_program: toolbox::run_in_child,
        folder: Some(Arc::new(folder)),
        read: t.read,
        write: t.write,
        external: Vec::new(),
    };
    let lim = Limits { time: limit, ..Limits::default() };
    let board = Board::new(t.goal, lim.steps, tokens);
    {
        let run = super::run(t.goal, model.as_ref(), &tools, &lim, false, &board);
        tokio::pin!(run);
        loop {
            tokio::select! {
                _ = &mut run => break,
                _ = tokio::time::sleep(Duration::from_millis(50)) => {
                    if stop() {
                        board.stop.store(true, Ordering::SeqCst);
                    }
                    // a file in a folder of ours: always allowed
                    let open = board.lock().pending.as_ref().map(|p| p.call);
                    if let Some(call) = open {
                        let _ = board.answer(call, true);
                    }
                }
            }
        }
    }
    let (s, steps) = seen(&board, new_files(dir, t));
    Ok((s, steps, board.log_text()))
}

/// Runs the tasks `runs` times (all of them once, then all of them again, so a stop leaves every task with about the same number) and hands over each result.
/// `limit` = the time of one task. An error = the engine or the disk failed, and the rest was not run.
pub async fn run_all(model: Arc<dyn Model>, base: &Path, tasks: &[&'static Task], runs: usize, limit: Duration, stop: Stop<'_>, on: &mut (dyn FnMut(Row) + Send)) -> Result<(), String> {
    for run in 1..=runs {
        for t in tasks.iter().copied() {
            if stop() {
                return Ok(());
            }
            let dir = base.join(format!("{}-{run}", t.id));
            let t0 = Instant::now();
            let res = one(t, &model, &dir, limit, stop).await;
            if !plant70(8) {
                let _ = std::fs::remove_dir_all(&dir); // made by `one`
            }
            let (s, steps, log) = res?;
            if s.status == "stopped" {
                return Ok(());
            }
            if s.status == "failed" {
                return Err(s.error);
            }
            let (grade, mistake, why) = match judge(t, &s) {
                Grade::Right => ("right", "", String::new()),
                Grade::Wrong(m) => ("wrong", m, String::new()),
                Grade::Unfinished(w) => ("unfinished", "", w),
            };
            on(Row {
                task: t.id,
                kind: t.kind,
                run,
                grade,
                mistake,
                why,
                secs: t0.elapsed().as_secs(),
                steps,
                answer: cut_chars(&s.answer, 600),
                files: s.files.into_iter().map(|(n, c)| (n, cut_chars(&c, 600))).collect(),
                log: if grade == "right" { String::new() } else { cut_chars(&log, 8_000) },
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "trial_tests.rs"]
mod tests;
