//! The HELD-OUT comparison of "teach a small model" (A55-TEACH, ROADMAP 113 (d)).
//!
//! A held-out file is a TSV (`prompt<TAB>expected`, the same shape as the task file of the filter stage) of questions that were NOT in the
//! training data. The chosen model answers every one of them twice when an adapter is given: first as it is (before), then with the
//! trained adapter active (after). An answer counts as correct when its answer part (the text after a think block, never the thinking)
//! contains the expected text or number (`filter::answer_has`). The result is a table `{prompts, correct_before, correct_after}` and the
//! rows behind it.
//!
//! What the table says: on THESE questions, with THIS scoring rule, the two runs got that many right. It does not say the model got better
//! at anything else, it does not measure the quality of the writing, and with a few dozen questions a difference of one or two answers is
//! noise. No text of the program may claim a general improvement (the screen says so too).
//!
//! The model side is the same `compare::Backend` the data step uses (`compare::RealBackend` in the program, a fake in the tests); the
//! adapter switch is done by the backend the caller passes for the second run (`teach_api.rs`), so this file stays pure.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex,
    },
    time::Duration,
};

use serde::Serialize;

use super::filter::{self, plant};
use crate::{
    compare::{Backend, Params as AskParams, CANCELLED},
    errcode::coded,
};

/// Most held-out questions one comparison takes (each is asked once or twice).
pub const MAX_HELDOUT: usize = 200;
pub const DEFAULT_HELD_TOKENS: u32 = 256;

/// The questions with an expected answer. A row without one is left out and counted (it cannot be scored).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Heldout {
    pub items: Vec<(String, String)>,
    pub no_expected: usize,
    pub skipped_long: usize,
    pub skipped_dupes: usize,
    pub capped: bool,
}

pub fn parse_heldout(text: &str) -> Heldout {
    let t = filter::parse_tasks(text, MAX_HELDOUT, None);
    let mut items = Vec::new();
    let mut no_expected = 0usize;
    for (p, e) in t.prompts.iter().zip(t.expected.iter()) {
        match e {
            Some(e) => items.push((p.clone(), e.clone())),
            // planted: a row with no expected answer is kept with an empty one, which every answer "contains"
            None if plant(15) => items.push((p.clone(), String::new())),
            None => no_expected += 1,
        }
    }
    Heldout { items, no_expected, skipped_long: t.skipped_long, skipped_dupes: t.skipped_dupes, capped: t.capped }
}

/// The result table the screen shows.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub prompts: usize,
    pub correct_before: usize,
    pub correct_after: usize,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Row {
    pub prompt: String,
    pub expected: String,
    pub before: Option<bool>,
    pub after: Option<bool>,
}

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Serialize, Clone, Debug)]
pub struct View {
    pub run: u64,
    /// `running`, `restoring`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    /// `before` or `after`
    pub phase: &'static str,
    pub model: String,
    /// the adapter of the second run (None: only the first run is made)
    pub adapter: Option<String>,
    pub has_after: bool,
    /// answers asked so far and answers to ask in all (prompts times the number of runs)
    pub handled: usize,
    pub steps_total: usize,
    pub table: Table,
    pub rows: Vec<Row>,
    pub no_expected: usize,
    pub error: Option<String>,
    pub restore_error: Option<String>,
}

impl View {
    pub fn new(model: &str, adapter: Option<String>, h: &Heldout) -> View {
        let has_after = adapter.is_some();
        let rows = h.items.iter().map(|(p, e)| Row { prompt: p.chars().take(200).collect(), expected: e.chars().take(200).collect(), before: None, after: None }).collect();
        View {
            run: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            status: "running",
            phase: "before",
            model: model.to_string(),
            adapter,
            has_after,
            handled: 0,
            steps_total: h.items.len() * if has_after { 2 } else { 1 },
            table: Table { prompts: h.items.len(), correct_before: 0, correct_after: 0 },
            rows,
            no_expected: h.no_expected,
            error: None,
            restore_error: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub model: String,
    pub items: Vec<(String, String)>,
    pub max_tokens: u32,
    pub answer_timeout: Duration,
    pub load_timeout: Duration,
}

/// How the run ended (the caller puts the previous adapters and model back, then calls `finish`).
#[derive(Clone, Debug, PartialEq)]
pub enum Final {
    Done,
    Failed(String),
    Cancelled,
}

fn edit<R>(view: &Mutex<View>, f: impl FnOnce(&mut View) -> R) -> R {
    f(&mut view.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Asks every question of the held-out list with `before`, then with `after` when there is one, and scores the answers. ONE request at a
/// time; the cancel flag is looked at before every request and the model request in progress is stopped by the backend.
pub async fn run(p: &Params, view: &Mutex<View>, cancel: &AtomicBool, before: &dyn Backend, after: Option<&dyn Backend>) -> Final {
    let noop = |_ms: u64| {};
    let mut phases: Vec<(&'static str, &dyn Backend)> = vec![("before", before)];
    if let Some(a) = after {
        // planted: the second run uses the first backend too (no adapter ever)
        phases.push(("after", if plant(12) { before } else { a }));
    }
    let limit = p.load_timeout + p.answer_timeout;
    for (phase, be) in phases {
        edit(view, |v| v.phase = phase);
        for (i, (prompt, expected)) in p.items.iter().enumerate() {
            if !plant(13) && cancel.load(Ordering::SeqCst) {
                return Final::Cancelled;
            }
            let ask = AskParams {
                models: [p.model.clone(), p.model.clone()],
                prompt: prompt.clone(),
                system: String::new(),
                temperature: 0.0,
                max_tokens: p.max_tokens,
                answer_timeout: p.answer_timeout,
                load_timeout: p.load_timeout,
            };
            let res = match tokio::time::timeout(limit, be.answer(&p.model, &ask, cancel, &noop)).await {
                Ok(r) => r,
                Err(_) => Err(coded("err_distill_timeout", &[], "The model took too long to answer and was stopped.")),
            };
            match res {
                Ok(a) => {
                    // the answer part only: a thought that mentions the expected number must not count
                    let part = if plant(10) { a.text.clone() } else { filter::split_think(&a.text).answer };
                    let ok = !part.trim().is_empty() && filter::answer_has(&part, expected);
                    edit(view, |v| {
                        v.handled += 1;
                        // planted: the first run is counted as the second one
                        let second = (phase == "after") != plant(11);
                        if second {
                            v.rows[i].after = Some(ok);
                            if ok {
                                v.table.correct_after += 1;
                            }
                        } else {
                            v.rows[i].before = Some(ok);
                            if ok {
                                v.table.correct_before += 1;
                            }
                        }
                    });
                }
                Err(e) if e == CANCELLED => return Final::Cancelled,
                Err(e) => return Final::Failed(e),
            }
        }
    }
    Final::Done
}

/// Sets the final state (after the put-back of the adapters and of the previous model, whose failure is `restore_error`).
pub fn finish(view: &Mutex<View>, fin: Final, restore_error: Option<String>) {
    edit(view, |v| {
        v.restore_error = restore_error;
        match fin {
            Final::Done => v.status = "done",
            Final::Cancelled => v.status = "cancelled",
            Final::Failed(e) => {
                v.error = Some(e);
                v.status = "failed";
            }
        }
        // planted: the table claims every question was asked twice
        if plant(14) {
            v.table.prompts *= 2;
        }
    });
}
