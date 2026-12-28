//! Compare two models on the same question (A19-COMPARE-1).
//!
//! The person picks two INSTALLED models and one question; the SAME prompt goes to model A and then, after A is unloaded and B is loaded,
//! to model B. The two answers come back with the speed of each (time to first token, tokens per second, total time) so the person can
//! choose. One model is in memory at a time (the project premise: a weak machine), so the two runs are strictly one after the other and
//! the cost is the sum of the loads and of the answers. Nothing is stored: the question and the answers live in memory until the next
//! comparison (no chat history, no file).
//!
//! - `mod.rs` (this file): the limits, the types, the runner (order, cancel, timeout, restore of the model that was loaded before) behind
//!   the `Backend` trait so the tests use a FAKE one, and the pure speed arithmetic.
//! - `api.rs`: the routes (`/api/compare/*`, loopback owner only) and the real backend (the model swap of `/v1`, then the loaded engine).
//! - `tests.rs`, `http_tests.rs`: unit tests with a fake backend and the routes through a real HTTP server, planted bugs under
//!   `BURITI_PLANT_A19_COMPARE=<n>` (list at the top of `tests.rs`).
//!
//! The answers are plain text for the screen (it never turns them into HTML). The tokens are counted as the pieces of the answer
//! stream (one piece is one token for both engines, but that is an approximation, so the screen says "about").

pub mod api;
pub mod evals; // the own questions with an expected answer (ROADMAP 90)
pub mod images;
pub mod video;
pub mod video_glue;
#[cfg(test)]
mod http_tests;
#[cfg(test)]
mod images_http_tests;
#[cfg(test)]
mod images_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod video_http_tests;
#[cfg(test)]
mod video_tests;

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde::Serialize;

use crate::errcode::coded;

/// The comparison tests that start a server share process-wide state (the run in progress): they take this lock first.
#[cfg(test)]
pub(crate) static HTTP_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// What a backend returns when it stopped because the cancel flag was set.
pub const CANCELLED: &str = "comparison cancelled";
pub const MAX_PROMPT_CHARS: usize = 8000;
pub const MAX_SYSTEM_CHARS: usize = 2000;
/// Longest answer that is kept per model (characters).
pub const MAX_ANSWER_CHARS: usize = 60_000;
/// Tokens an answer may have when the request does not say.
pub const DEFAULT_MAX_TOKENS: u32 = 512;
pub const MAX_TOKENS_LIMIT: u32 = 2048;
/// One answer (the generation, after the model is loaded) is dropped after this long.
pub const ANSWER_TIMEOUT: Duration = Duration::from_secs(900);
/// The wait for a model to load (the swap has its own limit of 15 minutes; this one is the outer safety net).
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// Test hook: `BURITI_PLANT_A19_COMPARE=<n>` switches on planted bug number `n` (only in test builds).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A19_COMPARE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// What the person asked for (validated by `validate`).
#[derive(Clone, Debug)]
pub struct Params {
    pub models: [String; 2],
    pub prompt: String,
    pub system: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub answer_timeout: Duration,
    pub load_timeout: Duration,
}

/// What one model produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub text: String,
    /// pieces of the answer stream (about one per token)
    pub tokens: u64,
    /// from the request to the first piece of text (milliseconds); None when the model said nothing
    pub first_token_ms: Option<u64>,
    /// from the request to the end of the answer
    pub total_ms: u64,
}

/// The model side of the comparison. The real one swaps the loaded model and asks the engine; the tests use a fake.
#[async_trait]
pub trait Backend: Send + Sync {
    /// The name of the model that is loaded now (None when there is none).
    async fn loaded(&self) -> Option<String>;
    /// Makes `model` the loaded one (unloading the previous), asks it, returns its answer. Calls `on_loaded(load_ms)` once the model is
    /// ready and the question is about to be sent. Must stop and return `Err(CANCELLED)` soon after `cancel` is set.
    async fn answer(&self, model: &str, p: &Params, cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String>;
    /// Loads `model` again (the one that was loaded before the comparison).
    async fn restore(&self, model: &str) -> Result<(), String>;
}

/// The checks of a request before anything starts. `installed` = the names the screen offers.
pub fn validate(model_a: &str, model_b: &str, prompt: &str, system: &str, installed: &[String]) -> Result<(), String> {
    let (a, b) = (model_a.trim(), model_b.trim());
    if a.is_empty() || b.is_empty() {
        return Err(coded("err_cmp_pick", &[], "Choose two models."));
    }
    if a == b && !plant(10) {
        return Err(coded("err_cmp_same", &[], "Choose two different models."));
    }
    for m in [a, b] {
        if !installed.iter().any(|i| i == m) {
            return Err(coded("err_cmp_model", &[m], format!("The model {m} is not installed.")));
        }
    }
    if prompt.trim().is_empty() {
        return Err(coded("err_cmp_prompt", &[], "Type the question to ask both models."));
    }
    if prompt.chars().count() > MAX_PROMPT_CHARS {
        let n = MAX_PROMPT_CHARS.to_string();
        return Err(coded("err_cmp_long", &[n.as_str()], format!("The question is too long (at most {MAX_PROMPT_CHARS} characters).")));
    }
    if system.chars().count() > MAX_SYSTEM_CHARS {
        let n = MAX_SYSTEM_CHARS.to_string();
        return Err(coded("err_cmp_long_system", &[n.as_str()], format!("The instructions are too long (at most {MAX_SYSTEM_CHARS} characters).")));
    }
    Ok(())
}

/// Tokens per second of the generation itself: the wait for the first token (loading the question, thinking) is NOT counted, so a model
/// that is slow to start but fast to write is not shown as slow. None when there are fewer than two tokens or no time between them.
pub fn tokens_per_sec(tokens: u64, first_token_ms: Option<u64>, total_ms: u64) -> Option<f64> {
    let first = if plant(6) { 0 } else { first_token_ms? };
    if tokens < 2 || total_ms <= first {
        return None;
    }
    let n = if plant(6) { tokens } else { tokens - 1 };
    let v = n as f64 * 1000.0 / (total_ms - first) as f64;
    Some((v * 10.0).round() / 10.0)
}

/// `text` cut to `n` characters (on a character boundary).
fn cap(text: &str, n: usize) -> &str {
    match text.char_indices().nth(n) {
        Some((i, _)) => &text[..i],
        None => text,
    }
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Side {
    pub model: String,
    /// `pending`, `loading`, `running`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    pub text: String,
    pub text_chars: usize,
    /// the answer was cut (the characters limit, or the tokens limit of the request was reached)
    pub cut: bool,
    pub error: Option<String>,
    pub tokens: u64,
    pub load_ms: Option<u64>,
    pub first_token_ms: Option<u64>,
    pub total_ms: Option<u64>,
    pub tok_s: Option<f64>,
}

impl Side {
    fn new(model: &str) -> Side {
        Side { model: model.to_string(), status: "pending", text: String::new(), text_chars: 0, cut: false, error: None, tokens: 0, load_ms: None, first_token_ms: None, total_ms: None, tok_s: None }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct View {
    pub run: u64,
    /// `running`, `restoring`, `done`, `failed` (a model could not answer) or `cancelled`
    pub status: &'static str,
    /// the side that is working (0 or 1)
    pub current: usize,
    pub sides: Vec<Side>,
    pub prompt_chars: usize,
    pub temperature: f32,
    /// the model that was loaded before the comparison (None: there was none)
    pub loaded_before: Option<String>,
    /// `pending`, `none` (nothing to restore), `restored` or `failed`
    pub restore: &'static str,
    pub restore_error: Option<String>,
}

static RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct Runner {
    params: Params,
    view: Arc<Mutex<View>>,
    cancel: Arc<AtomicBool>,
}

impl Runner {
    pub fn new(params: Params, cancel: Arc<AtomicBool>) -> Runner {
        let view = View {
            run: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            status: "running",
            current: 0,
            sides: params.models.iter().map(|m| Side::new(m)).collect(),
            prompt_chars: params.prompt.chars().count(),
            temperature: params.temperature,
            loaded_before: None,
            restore: "pending",
            restore_error: None,
        };
        Runner { params, view: Arc::new(Mutex::new(view)), cancel }
    }

    pub fn view_handle(&self) -> Arc<Mutex<View>> {
        self.view.clone()
    }

    fn edit<R>(&self, f: impl FnOnce(&mut View) -> R) -> R {
        f(&mut self.view.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn cancelled(&self) -> bool {
        !plant(3) && self.cancel.load(Ordering::SeqCst)
    }

    async fn run_side(&self, be: &dyn Backend, i: usize) {
        let model = self.params.models[i].clone();
        self.edit(|v| {
            v.current = i;
            v.sides[i].status = "loading";
        });
        let on_loaded = |ms: u64| {
            self.edit(|v| {
                v.sides[i].load_ms = Some(ms);
                v.sides[i].status = "running";
            })
        };
        let limit = if plant(2) { Duration::from_secs(3600 * 24) } else { self.params.load_timeout + self.params.answer_timeout };
        let res = match tokio::time::timeout(limit, be.answer(&model, &self.params, &self.cancel, &on_loaded)).await {
            Ok(r) => r,
            Err(_) => Err(coded("err_cmp_timeout", &[], "The model took too long to answer and was stopped.")),
        };
        self.edit(|v| {
            let s = &mut v.sides[i];
            match res {
                Ok(a) => {
                    s.status = "done";
                    s.text_chars = a.text.chars().count();
                    s.cut = s.text_chars > MAX_ANSWER_CHARS || a.tokens >= self.params.max_tokens as u64;
                    s.text = if plant(9) { a.text.clone() } else { cap(&a.text, MAX_ANSWER_CHARS).to_string() };
                    s.tokens = a.tokens;
                    s.first_token_ms = a.first_token_ms;
                    s.total_ms = Some(a.total_ms);
                    s.tok_s = tokens_per_sec(a.tokens, a.first_token_ms, a.total_ms);
                }
                Err(e) if e == CANCELLED => s.status = "cancelled",
                Err(e) => {
                    s.status = "failed";
                    s.error = Some(e);
                }
            }
        });
    }

    /// Runs model A, then model B, then puts back the model that was loaded before. ONE model request at a time.
    pub async fn run(&self, be: &dyn Backend) {
        let before = be.loaded().await.filter(|m| !m.is_empty());
        self.edit(|v| v.loaded_before = before.clone());
        if plant(1) {
            // planted: both models at once
            tokio::join!(self.run_side(be, 0), self.run_side(be, 1));
        } else {
            for i in 0..2 {
                if i == 1 && self.cancelled() {
                    break;
                }
                self.run_side(be, i).await;
                if plant(7) && self.view.lock().unwrap_or_else(|e| e.into_inner()).sides[i].status == "failed" {
                    break;
                }
            }
        }
        // the sides that never started
        self.edit(|v| {
            for s in v.sides.iter_mut().filter(|s| s.status == "pending") {
                s.status = "cancelled";
            }
            v.status = "restoring";
        });
        // put the model that was loaded before back (also after a cancel or a failure); nothing was loaded: nothing to put back
        let restore_to = if plant(5) { Some(before.clone().unwrap_or_default()) } else { before };
        if let Some(m) = restore_to.filter(|_| !plant(4)) {
            match be.restore(&m).await {
                Ok(()) => self.edit(|v| v.restore = "restored"),
                Err(e) => self.edit(|v| {
                    v.restore = "failed";
                    v.restore_error = Some(e);
                }),
            }
        } else {
            self.edit(|v| v.restore = "none");
        }
        let cancelled = self.cancel.load(Ordering::SeqCst);
        self.edit(|v| {
            v.status = if cancelled {
                "cancelled"
            } else if v.sides.iter().any(|s| s.status == "failed") {
                "failed"
            } else {
                "done"
            };
        });
    }
}
