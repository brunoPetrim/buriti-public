//! One pass, many tokens (ROADMAP-PERFORMANCE P13, round a56): a BATCH JOB. The person gives a list of prompts (typed in the card, or a text / JSONL
//! file chosen with the file browser: the path is read where it is, never uploaded) and a folder; the loaded model answers them together, and every
//! prompt and answer is appended to a JSONL file, `{"index":0,"prompt":"..","answer":"..","tokens":12}`, in the order of the prompts.
//!
//! How the weights are read once for many tokens: nothing new in the engine. Several requests that run at the same time on one loaded model share one
//! forward pass per token (continuous batching of the decode, `native/batch.rs`, D205; the prefill of a request is already a batch over its tokens),
//! so the weights of every layer are read once for all of them. This job only keeps a WINDOW of `width` requests going at once (the first prompt
//! alone, so the model is loaded once) and writes the results in prompt order. With layer streaming on (`native/layer_stream.rs`, P12: setting
//! `stream_layers`) that single read of the weights is the one the disk has to deliver, so the cost of the disk is divided by the number of rows in
//! a pass; this is arithmetic (`stream_floor_seconds`), not a measurement. The engine serves as many requests at once as its slots allow
//! (setting `parallel`); a window wider than that only queues, with the same results.
//!
//! - `mod.rs` (this file): the limits, the pure parts (the prompts, the JSONL line, the width, the estimates) and the runner (progress, pause,
//!   cancel, the memory guard, the put-back of the previous model) behind `compare::Backend`, so the tests use a FAKE model.
//! - `api.rs`: the routes (`/api/jobs/batch*`, loopback owner only, class OWNER in `lan::ROUTE_CLASSES`).
//! - `tests.rs`: unit tests with a fake backend; planted bugs under `BURITI_PLANT_A56_STREAM=<n>` (ids 5 to 14, list at the top of `tests.rs`).
//!
//! Rules kept (the same as `distill`, whose helpers are reused): a file is NEVER overwritten (name with date and time, a taken name gets a number);
//! it is created only inside the folder the person chose (canonical path, not inside the program's own data); every answer is written and flushed
//! as soon as its turn comes, so a cancel or a crash keeps what was done; one heavy job at a time; the job pauses by itself when the free memory is low.
//!
//! What this does NOT do: it does not make a single chat answer faster (one request is one token per pass); it does not check the answers; it
//! does not use the GPU path any differently; the gain of the window was not measured on a model larger than the RAM, and not even on one that fits.

pub mod api;
#[cfg(test)]
mod tests;

use std::{
    fs::File,
    future::Future,
    io::Write,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    task::Poll,
    time::{Duration, Instant},
};

use serde::Serialize;
use serde_json::json;

use crate::{
    compare::{Answer, Backend, Params as AskParams, CANCELLED},
    distill::{Prompts, MAX_PROMPT_CHARS},
    errcode::coded,
};

pub use crate::distill::{DEFAULT_MAX_TOKENS, MAX_PROMPTS, MAX_TOKENS_LIMIT, MIN_FREE_MB};

/// Requests kept going at once when neither the request nor the setting `parallel` says.
pub const DEFAULT_WIDTH: usize = 4;
/// Most requests in a window (the most slots the engine can have).
pub const MAX_WIDTH: usize = crate::parallel::MAX_SLOTS;

/// Test hook: `BURITI_PLANT_A56_STREAM=<n>` switches on planted bug `n` (only in test builds; ids 5 to 14 are this module's).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    crate::native::model::layer_stream::plant() == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the prompts

/// The prompts typed or sent in a list: trimmed, empty ones left out, longer than `MAX_PROMPT_CHARS` left out (counted), the same prompt twice asked
/// once (counted), at most `max`. Same rules as the prompts of a file (`distill::parse_prompts`), but a prompt may contain line breaks.
pub fn collect_inline(list: &[String], max: usize) -> Prompts {
    let mut out = Prompts::default();
    let mut seen = std::collections::HashSet::new();
    for raw in list {
        let p = raw.trim();
        if p.is_empty() {
            continue;
        }
        if p.chars().count() > MAX_PROMPT_CHARS {
            out.skipped_long += 1;
            continue;
        }
        if !seen.insert(p.to_string()) {
            out.skipped_dupes += 1;
            continue;
        }
        if out.list.len() >= max {
            out.capped = true;
            break;
        }
        out.list.push(p.to_string());
    }
    out
}

/// How many requests the window holds: the request's own number, else the setting `parallel` when it is a number, else `DEFAULT_WIDTH`; always 1 to
/// `MAX_WIDTH`.
pub fn clean_width(requested: Option<usize>, parallel_setting: &str) -> usize {
    let n = requested.or_else(|| parallel_setting.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_WIDTH);
    // planted 10: the upper limit is not applied
    if plant(10) {
        return n.max(1);
    }
    n.clamp(1, MAX_WIDTH)
}

// ------------------------------------------------------------------------------------------------ the output

/// One result as a JSONL line (no line break inside: JSON escapes them).
pub fn result_line(index: usize, prompt: &str, answer: &str, tokens: u64) -> String {
    json!({ "index": index, "prompt": prompt, "answer": answer, "tokens": tokens }).to_string()
}

/// The result file inside `dir`, with the safety rules of `distill::open_output` (never an existing file, never outside the chosen folder, never in
/// the program's own data). `base` empty = `batch`.
pub fn open_result_file(dir: &std::path::Path, base: &str, deny: &[std::path::PathBuf], stamp: &str) -> Result<(std::path::PathBuf, File), String> {
    let base = if base.trim().is_empty() { "batch" } else { base };
    // planted 9: the folders of the program's own data are accepted
    let deny: &[std::path::PathBuf] = if plant(9) { &[] } else { deny };
    crate::distill::open_output(dir, base, deny, stamp)
}

// ------------------------------------------------------------------------------------------------ the request

/// The checks of a request before anything starts. `installed` = the names the screen offers.
pub fn validate(model: &str, installed: &[String], prompts: usize) -> Result<(), String> {
    let m = model.trim();
    if m.is_empty() {
        return Err(coded("err_distill_pick", &[], "Choose the model that will write the answers."));
    }
    if !installed.iter().any(|i| i == m) {
        return Err(coded("err_distill_model", &[m], format!("The model {m} is not installed.")));
    }
    if prompts == 0 {
        return Err(coded("err_batch_no_prompts", &[], "There are no prompts to answer. Type or paste some, or choose a file with one prompt per line."));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the estimates (pure)

/// The longest the job can take, in seconds: every answer as long as the limit, at `tok_s` tokens per second of ONE request. The window can only
/// make it shorter, and by how much has not been measured, so this is a ceiling. None = the speed is not known yet.
pub fn estimate_seconds(prompts: usize, max_tokens: u32, tok_s: Option<f64>) -> Option<u64> {
    let s = tok_s.filter(|s| s.is_finite() && *s > 0.0)?;
    // planted 11: the window is counted as a speed-up that nobody measured
    let gain = if plant(11) { 4.0 } else { 1.0 };
    Some(((prompts as f64 * max_tokens as f64) / (s * gain)).ceil() as u64)
}

/// With layer streaming on: the least time the DISK needs for the decoding of the job, in seconds. Every pass reads the `streamed_bytes` once and
/// serves up to `width` prompts, so there are `ceil(prompts / width) * max_tokens` passes. A lower bound (the prefill and the compute are not
/// counted: the real time is the larger of this and the compute time), computed from the disk speed `disk_mb_s` (MB of 10^6 bytes per second); it
/// is arithmetic, not a measurement. None for a speed that is not a positive number.
pub fn stream_floor_seconds(streamed_bytes: u64, disk_mb_s: f64, prompts: usize, max_tokens: u32, width: usize) -> Option<u64> {
    let per_pass = crate::native::model::layer_stream::pass_seconds(streamed_bytes, disk_mb_s, 0.0)?;
    let passes = prompts.div_ceil(width.max(1)) as f64 * max_tokens as f64;
    Some((per_pass * passes).ceil() as u64)
}

// ------------------------------------------------------------------------------------------------ the runner

/// What the person asked for (already validated).
#[derive(Clone, Debug)]
pub struct Params {
    pub model: String,
    pub prompts: Vec<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    /// requests kept going at once
    pub width: usize,
    pub answer_timeout: Duration,
    pub load_timeout: Duration,
    /// the job pauses by itself below this much free memory (MiB)
    pub min_free_mb: u64,
    /// how often a paused job looks at the flags
    pub poll: Duration,
}

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Serialize, Clone, Debug)]
pub struct View {
    /// the number of the job (`GET /api/jobs/batch/<id>`)
    pub id: u64,
    /// `running`, `paused`, `restoring`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    /// why it is paused: `user` or `memory`
    pub paused_for: Option<&'static str>,
    pub model: String,
    /// the file as a person reads it
    pub file: String,
    pub total: usize,
    /// prompts answered and written
    pub handled: usize,
    pub width: usize,
    pub tokens: u64,
    /// tokens per second of the whole job (all the requests together), from the start of the first window
    pub tok_s: Option<f64>,
    /// seconds left, from the average time of the prompts done so far
    pub eta_s: Option<u64>,
    pub error: Option<String>,
    pub loaded_before: Option<String>,
    /// `pending`, `none` (nothing to put back), `restored` or `failed`
    pub restore: &'static str,
    pub restore_error: Option<String>,
    /// layer streaming was active when the job started
    pub stream: bool,
}

type AnswerFuture<'a> = Pin<Box<dyn Future<Output = Result<Answer, String>> + Send + 'a>>;

/// Runs the futures together and returns their outputs in the order of the futures (the same as `futures::future::join_all`, which the crate does
/// not enable).
pub(crate) async fn join_ordered<'a, T>(futs: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>) -> Vec<T> {
    let mut futs: Vec<Option<Pin<Box<dyn Future<Output = T> + Send + 'a>>>> = futs.into_iter().map(Some).collect();
    let mut out: Vec<Option<T>> = futs.iter().map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut pending = false;
        for (i, slot) in futs.iter_mut().enumerate() {
            if let Some(f) = slot {
                match f.as_mut().poll(cx) {
                    Poll::Ready(v) => {
                        out[i] = Some(v);
                        *slot = None;
                    }
                    Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    })
    .await;
    out.into_iter().flatten().collect()
}

pub struct Runner {
    params: Params,
    view: Arc<Mutex<View>>,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    out: File,
}

impl Runner {
    /// `out` = the file just created by `open_result_file`; `shown` = its path as a person reads it.
    pub fn new(params: Params, out: File, shown: String, cancel: Arc<AtomicBool>, pause: Arc<AtomicBool>) -> Runner {
        let stream = crate::native::model::layer_stream::live_json()["active"].as_bool().unwrap_or(false);
        let view = View {
            id: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            status: "running",
            paused_for: None,
            model: params.model.clone(),
            file: shown,
            total: params.prompts.len(),
            handled: 0,
            width: params.width,
            tokens: 0,
            tok_s: None,
            eta_s: None,
            error: None,
            loaded_before: None,
            restore: "pending",
            restore_error: None,
            stream,
        };
        Runner { params, view: Arc::new(Mutex::new(view)), cancel, pause, out }
    }

    pub fn view_handle(&self) -> Arc<Mutex<View>> {
        self.view.clone()
    }

    fn edit<R>(&self, f: impl FnOnce(&mut View) -> R) -> R {
        f(&mut self.view.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn cancelled(&self) -> bool {
        !plant(7) && self.cancel.load(Ordering::SeqCst)
    }

    /// Writes one result and flushes it (what was made is kept even if the program stops).
    fn write_line(&mut self, index: usize, prompt: &str, answer: &str, tokens: u64) -> Result<(), String> {
        let mut line = result_line(index, prompt, answer, tokens);
        line.push('\n');
        self.out.write_all(line.as_bytes()).and_then(|_| self.out.flush()).map_err(|e| coded("err_distill_write", &[&e.to_string()], format!("Could not write the training file: {e}")))
    }

    /// Waits while the person paused (or the memory is low); false = a cancel arrived while waiting.
    async fn wait_turn(&self, free_mb: &(dyn Fn() -> Option<u64> + Send + Sync)) -> bool {
        loop {
            if self.cancelled() {
                return false;
            }
            if !self.pause.load(Ordering::SeqCst) && free_mb().is_some_and(|f| f < self.params.min_free_mb) {
                self.edit(|v| v.paused_for = Some("memory"));
                self.pause.store(true, Ordering::SeqCst);
            }
            // planted 8: a pause is not honoured
            if self.pause.load(Ordering::SeqCst) && !plant(8) {
                self.edit(|v| {
                    v.status = "paused";
                    if v.paused_for.is_none() {
                        v.paused_for = Some("user");
                    }
                });
                tokio::time::sleep(self.params.poll).await;
                continue;
            }
            self.edit(|v| {
                v.status = "running";
                v.paused_for = None;
            });
            return true;
        }
    }

    /// Answers the prompts window by window (the first one alone, so the model is loaded once), then puts back the model that was loaded before.
    pub async fn run(&mut self, be: &dyn Backend, free_mb: &(dyn Fn() -> Option<u64> + Send + Sync)) {
        let before = be.loaded().await.filter(|m| !m.is_empty());
        self.edit(|v| v.loaded_before = before.clone());
        let model = self.params.model.clone();
        let total = self.params.prompts.len();
        let width = self.params.width.max(1);
        let cancel = self.cancel.clone();
        let noop = |_ms: u64| {};
        let limit = self.params.load_timeout + self.params.answer_timeout;
        let started = Instant::now();
        let mut tokens_total = 0u64;
        let mut failed: Option<String> = None;
        let mut stopped = false;
        let mut i = 0usize;
        while i < total && !stopped {
            if !self.wait_turn(free_mb).await {
                break;
            }
            // planted 12: the first window is as wide as the others; planted 13: every window holds one request too many
            let size = if i == 0 && !plant(12) { 1 } else if plant(13) { width + 1 } else { width };
            let end = (i + size).min(total);
            let futs: Vec<AnswerFuture<'_>> = (i..end)
                .map(|k| {
                    let ask = AskParams {
                        models: [model.clone(), model.clone()],
                        prompt: self.params.prompts[k].clone(),
                        system: String::new(),
                        temperature: self.params.temperature,
                        max_tokens: self.params.max_tokens,
                        answer_timeout: self.params.answer_timeout,
                        load_timeout: self.params.load_timeout,
                    };
                    let (model, cancel, noop) = (&model, &cancel, &noop);
                    let f: AnswerFuture<'_> = Box::pin(async move {
                        match tokio::time::timeout(limit, be.answer(model, &ask, cancel, noop)).await {
                            Ok(r) => r,
                            Err(_) => Err(coded("err_distill_timeout", &[], "The model took too long to answer and was stopped.")),
                        }
                    });
                    f
                })
                .collect();
            let results = join_ordered(futs).await;
            let n = results.len();
            let order: Vec<usize> = if plant(6) { (0..n).rev().collect() } else { (0..n).collect() };
            for off in order {
                let k = i + off;
                // planted 5: the answer of the next prompt of the window is written under this prompt
                let pick = if plant(5) && n > 1 { (off + 1) % n } else { off };
                match &results[pick] {
                    Ok(a) => {
                        let prompt = self.params.prompts[k].clone();
                        if let Err(e) = self.write_line(k, &prompt, &a.text, a.tokens) {
                            failed = Some(e);
                            stopped = true;
                            break;
                        }
                        tokens_total += a.tokens;
                        let done = self.edit(|v| {
                            v.handled += 1;
                            v.tokens = tokens_total;
                            v.handled
                        });
                        let wall = started.elapsed().as_secs_f64();
                        let tok_s = (wall > 0.0 && tokens_total > 0).then(|| ((tokens_total as f64 / wall) * 10.0).round() / 10.0);
                        let eta = (wall / done as f64 * (total - done) as f64).round() as u64;
                        self.edit(|v| {
                            v.tok_s = tok_s;
                            v.eta_s = Some(eta);
                        });
                    }
                    Err(e) if e == CANCELLED => {
                        stopped = true;
                        break;
                    }
                    // planted 14: a failed prompt is skipped and the job goes on as if it had worked
                    Err(_) if plant(14) => continue,
                    Err(e) => {
                        failed = Some(e.clone());
                        stopped = true;
                        break;
                    }
                }
            }
            i = end;
        }
        let complete = self.edit(|v| v.handled) == total;
        self.edit(|v| {
            v.status = "restoring";
            v.paused_for = None;
            v.eta_s = None;
        });
        // put the model that was loaded before back (also after a cancel or a failure); nothing was loaded: nothing to put back
        match before {
            Some(m) => match be.restore(&m).await {
                Ok(()) => self.edit(|v| v.restore = "restored"),
                Err(e) => self.edit(|v| {
                    v.restore = "failed";
                    v.restore_error = Some(e);
                }),
            },
            None => self.edit(|v| v.restore = "none"),
        }
        self.edit(|v| {
            v.error = failed.clone();
            v.status = if failed.is_some() {
                "failed"
            } else if !complete {
                "cancelled"
            } else {
                "done"
            };
        });
    }
}
