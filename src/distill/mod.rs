//! Make training data from a model (A54-DIST, ROADMAP 113 "distillation by synthetic data").
//!
//! The person picks one INSTALLED chat model (the "teacher"), a list of prompts (a text or JSONL file, one prompt per line, or the first
//! question of each saved chat) and a folder. The teacher answers every prompt through the same path the chat uses (`compare::Backend`, the
//! model swap of `/v1` and the loaded engine, local, no network), and every prompt and answer is appended to a JSONL file as ONE chat
//! example, `{"messages":[{"role":"user",..},{"role":"assistant",..}]}`, the shape the LoRA trainer reads (`lora_data.rs`). The file is then used
//! in step 3 of the Customize screen.
//!
//! - `mod.rs` (this file): the limits, the pure parts (reading the prompts, the JSONL line, the output file, the time estimate, the check
//!   of a request) and the runner (progress, pause and resume, cancel, the memory guard, the put-back of the previous model) behind the
//!   `compare::Backend` trait, so the tests use a FAKE model.
//! - `api.rs`: the routes (`/api/compare/distill/*`, loopback owner only; they sit under `/api/compare` so the network gate already treats
//!   them as owner-only) and the real backend.
//! - `tests.rs`: unit tests with a fake backend; planted bugs under `BURITI_PLANT_A54_DIST=<n>` (list at the top of `tests.rs`).
//!
//! Rules kept here: a file is NEVER overwritten (the name carries the date and time and a taken name gets a number); the file is created
//! only inside the folder the person chose (canonical path, not inside the program's own data, a plain generated name); every answer is
//! written and flushed as soon as it is made, so a cancel or a crash keeps what was done; one heavy job at a time (the other jobs ask
//! `any_running`, through `compare::api::any_running`); the job pauses by itself when the free memory is low.
//!
//! What this does NOT do: it does not check that the answers are good, and it does not train anything. A student trained on a few thousand
//! answers copies the style and format of the teacher much better than its facts (the screen says so). Many model licences forbid training
//! another model on their outputs: the screen shows the limit of the chosen model and asks for a confirmation before it starts.

pub mod api;
pub mod filter;
pub mod heldout;
pub mod teach_api;
#[cfg(test)]
mod teach_tests;
#[cfg(test)]
mod tests;

use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use serde::Serialize;
use serde_json::{json, Value};

use crate::{
    compare::{Answer, Backend, Params as AskParams, CANCELLED},
    errcode::coded,
};

/// Most prompts one job may take (a few thousand answers already take hours on a weak computer).
pub const MAX_PROMPTS: usize = 5000;
pub const DEFAULT_PROMPTS: usize = 1000;
/// A prompt longer than this (characters) is skipped and counted.
pub const MAX_PROMPT_CHARS: usize = 4000;
/// Tokens of one answer when the request does not say, and the most it may ask.
pub const DEFAULT_MAX_TOKENS: u32 = 256;
pub const MAX_TOKENS_LIMIT: u32 = 2048;
/// Largest prompt file read (bytes).
pub const MAX_FILE_BYTES: u64 = 8 << 20;
/// Saved chats read for their first question.
pub const MAX_CHATS: usize = 5000;
/// The job pauses by itself below this much free memory (MiB).
pub const MIN_FREE_MB: u64 = 768;
/// Longest base name of the output file (characters), before the date and time.
pub const MAX_BASE_CHARS: usize = 60;
/// The extensions of a prompt file.
pub const PROMPT_EXTENSIONS: [&str; 7] = ["txt", "md", "jsonl", "json", "csv", "tsv", "log"];

/// Test hook: `BURITI_PLANT_A54_DIST=<n>` switches on planted bug number `n` (only in test builds).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A54_DIST").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the prompts

/// The prompts of one source, after the limits.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prompts {
    pub list: Vec<String>,
    /// skipped because they were longer than `MAX_PROMPT_CHARS`
    pub skipped_long: usize,
    /// skipped because the same prompt was already taken
    pub skipped_dupes: usize,
    /// there were more prompts than the limit: the rest was left out
    pub capped: bool,
}

/// The prompt a line carries: the line itself, or, for a JSON object, its `prompt`, `instruction` or `question`, or the first user
/// message of its `messages`. `None` = a JSON line with no prompt in it (skipped without a count: it is not a prompt).
fn prompt_of_line(line: &str) -> Option<String> {
    if line.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(line) {
            for k in ["prompt", "instruction", "question"] {
                if let Some(s) = v.get(k).and_then(Value::as_str) {
                    return Some(s.to_string());
                }
            }
            if let Some(ms) = v.get("messages").and_then(Value::as_array) {
                return ms.iter().find(|m| m.get("role").and_then(Value::as_str) == Some("user")).and_then(|m| m.get("content").and_then(Value::as_str)).map(str::to_string);
            }
            return None;
        }
    }
    Some(line.to_string())
}

/// Takes prompts one by one, keeping the limits.
struct Collector {
    out: Prompts,
    seen: HashSet<String>,
    max: usize,
}

impl Collector {
    fn new(max: usize) -> Collector {
        Collector { out: Prompts::default(), seen: HashSet::new(), max }
    }

    /// Adds one prompt; false = the limit was reached and the reading must stop.
    fn push(&mut self, raw: &str) -> bool {
        let p = raw.trim();
        if p.is_empty() {
            return true;
        }
        if p.chars().count() > MAX_PROMPT_CHARS {
            self.out.skipped_long += 1;
            return true;
        }
        if !self.seen.insert(p.to_string()) {
            self.out.skipped_dupes += 1;
            return true;
        }
        if self.out.list.len() >= self.max && !plant(4) {
            self.out.capped = true;
            return false;
        }
        self.out.list.push(p.to_string());
        true
    }
}

/// The prompts of a text: one per line (blank lines are ignored); a line that is a JSON object gives its prompt field.
pub fn parse_prompts(text: &str, max: usize) -> Prompts {
    let mut c = Collector::new(max);
    for raw in text.trim_start_matches('\u{feff}').lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Some(p) = prompt_of_line(line) else { continue };
        if !c.push(&p) {
            break;
        }
    }
    c.out
}

/// The prompts of the saved chats: the first user message of each one.
pub fn prompts_from_chats(chats: &[crate::history::Chat], max: usize) -> Prompts {
    let mut c = Collector::new(max);
    for chat in chats {
        let Some(m) = chat.messages.iter().find(|m| m.role == "user" && !m.content.trim().is_empty()) else { continue };
        if !c.push(&m.content) {
            break;
        }
    }
    c.out
}

/// The text of a prompt file the person chose: an absolute local path, a text-like file, not inside the program's own data, inside the
/// size limit.
pub fn read_prompt_file(path: &Path, deny: &[PathBuf]) -> Result<String, String> {
    let bad = |why: &str| coded("err_distill_file", &[why], format!("The questions file could not be read: {why}."));
    crate::fsafe::local_abs_path(path)?;
    if !path.is_absolute() || path.to_string_lossy().contains('\0') {
        return Err(bad("choose the full path of a file"));
    }
    let real = path.canonicalize().map_err(|_| bad("the file was not found"))?;
    if !plant(9) && deny.iter().any(|d| real.starts_with(d)) {
        return Err(bad("this file is part of the program's own data"));
    }
    let ext = real.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if !PROMPT_EXTENSIONS.contains(&ext.as_str()) {
        return Err(bad("this is not a text file (.txt, .md, .jsonl, .json, .csv, .tsv or .log)"));
    }
    if !real.is_file() {
        return Err(bad("this is not a file"));
    }
    let file = File::open(&real).map_err(|e| bad(&e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes).map_err(|e| bad(&e.to_string()))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(bad("the file is too large"));
    }
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

// ------------------------------------------------------------------------------------------------ the output

/// One example as a JSONL line (no line break inside: JSON escapes them): the shape the LoRA trainer reads.
pub fn jsonl_line(prompt: &str, answer: &str) -> String {
    if plant(5) {
        // planted: the text goes in as it is, without escaping
        return format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"{prompt}\"}},{{\"role\":\"assistant\",\"content\":\"{answer}\"}}]}}");
    }
    json!({ "messages": [{ "role": "user", "content": prompt }, { "role": "assistant", "content": answer }] }).to_string()
}

/// The base name the person typed for the file: letters, digits, space, `-`, `_` and `.` (not first, never two dots), at most 60
/// characters. Empty = `distill`.
pub fn clean_base(name: &str) -> Result<String, String> {
    let n = name.trim();
    if n.is_empty() {
        return Ok("distill".to_string());
    }
    if plant(2) {
        return Ok(n.to_string());
    }
    let ok = n.chars().count() <= MAX_BASE_CHARS && !n.starts_with('.') && !n.contains("..") && n.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | ' ' | '.'));
    if !ok {
        return Err(coded("err_distill_name", &[], "Use a plain name for the file: letters, digits, spaces, hyphens and underscores, at most 60 characters."));
    }
    Ok(n.to_string())
}

/// Creates the output file inside `dir`, named `<base>_<stamp>.jsonl` (a taken name gets `_1`, `_2`... after the base): NEVER an existing
/// file. `deny` = folders the program owns. Returns the path and the open file.
pub fn open_output(dir: &Path, base: &str, deny: &[PathBuf], stamp: &str) -> Result<(PathBuf, File), String> {
    let bad_folder = || coded("err_distill_folder", &[], "Choose an existing folder for the training file.");
    let base = clean_base(base)?;
    crate::fsafe::local_abs_path(dir)?;
    if !dir.is_absolute() || dir.to_string_lossy().contains('\0') {
        return Err(bad_folder());
    }
    let real = dir.canonicalize().map_err(|_| bad_folder())?;
    if !real.is_dir() {
        return Err(bad_folder());
    }
    if !plant(9) && deny.iter().any(|d| real.starts_with(d)) {
        return Err(bad_folder());
    }
    for n in 0..100u32 {
        let stem = if n == 0 { base.clone() } else { format!("{base}_{n}") };
        let name = crate::recipes::stamped_name(&format!("{stem}.jsonl"), stamp);
        let target = real.join(&name);
        if !plant(2) && target.parent() != Some(real.as_path()) {
            return Err(coded("err_distill_name", &[], "Use a plain name for the file: letters, digits, spaces, hyphens and underscores, at most 60 characters."));
        }
        let mut oo = std::fs::OpenOptions::new();
        oo.write(true);
        if plant(1) {
            // planted: an existing file is emptied and reused
            oo.create(true).truncate(true);
        } else {
            oo.create_new(true);
        }
        match oo.open(&target) {
            Ok(f) => return Ok((target, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(coded("err_distill_write", &[&e.to_string()], format!("Could not write the training file: {e}"))),
        }
    }
    Err(coded("err_distill_exists", &[], "Too many files with this name already exist in that folder. Choose another folder or name."))
}

// ------------------------------------------------------------------------------------------------ the request

/// The checks of a request before anything starts. `installed` = the names the screen offers.
pub fn validate(model: &str, installed: &[String], licence_ack: bool, prompts: usize) -> Result<(), String> {
    let m = model.trim();
    if m.is_empty() {
        return Err(coded("err_distill_pick", &[], "Choose the model that will write the answers."));
    }
    if !installed.iter().any(|i| i == m) {
        return Err(coded("err_distill_model", &[m], format!("The model {m} is not installed.")));
    }
    if !licence_ack && !plant(10) {
        return Err(coded("err_distill_ack", &[], "Confirm that the licence of this model allows training another model on its answers."));
    }
    if prompts == 0 {
        return Err(coded("err_distill_no_prompts", &[], "There are no questions to answer. Choose a file with one question per line, or the saved chats."));
    }
    Ok(())
}

/// The longest the job can take, in seconds: every answer as long as the limit, at `tok_s` tokens per second. The time to read each
/// prompt is not counted and most answers are shorter, so this is a ceiling, not a forecast. None = the speed is not known yet.
pub fn estimate_seconds(prompts: usize, max_tokens: u32, tok_s: Option<f64>) -> Option<u64> {
    let s = tok_s.filter(|s| s.is_finite() && *s > 0.0)?;
    Some(((prompts as f64 * max_tokens as f64) / s).ceil() as u64)
}

static LAST_SPEED: Mutex<Option<f64>> = Mutex::new(None);

/// The writing speed (tokens per second) measured by the last job of this session, for the estimate of the next one.
pub fn last_speed() -> Option<f64> {
    *LAST_SPEED.lock().unwrap_or_else(|e| e.into_inner())
}

fn set_last_speed(v: Option<f64>) {
    if let Some(s) = v.filter(|s| s.is_finite() && *s > 0.0) {
        *LAST_SPEED.lock().unwrap_or_else(|e| e.into_inner()) = Some((s * 10.0).round() / 10.0);
    }
}

// ------------------------------------------------------------------------------------------------ the runner

/// What the person asked for (already validated).
#[derive(Clone, Debug)]
pub struct Params {
    pub model: String,
    pub prompts: Vec<String>,
    pub max_tokens: u32,
    pub temperature: f32,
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
    pub run: u64,
    /// `running`, `paused`, `restoring`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    /// why it is paused: `user` or `memory`
    pub paused_for: Option<&'static str>,
    pub model: String,
    /// the file as a person reads it
    pub file: String,
    pub total: usize,
    /// prompts dealt with (written or skipped)
    pub handled: usize,
    /// lines in the file
    pub written: usize,
    /// answers that came back empty (not written)
    pub skipped_empty: usize,
    /// answers that stopped at the token limit (written, but cut)
    pub cut: usize,
    pub tokens: u64,
    /// tokens per second of the writing itself (the wait for the first token is not counted)
    pub tok_s: Option<f64>,
    /// seconds left, from the average time of the prompts done so far
    pub eta_s: Option<u64>,
    pub error: Option<String>,
    pub loaded_before: Option<String>,
    /// `pending`, `none` (nothing to put back), `restored` or `failed`
    pub restore: &'static str,
    pub restore_error: Option<String>,
    /// the filter stage is on (A55-TEACH): `drops` says how many answers each rule left out
    pub filter_on: bool,
    pub drops: filter::Counts,
}

pub struct Runner {
    params: Params,
    view: Arc<Mutex<View>>,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    out: File,
    /// the filter stage and the expected answer of each prompt (same order as `params.prompts`); None = the plain data step
    filter: Option<(filter::Rules, Vec<Option<String>>)>,
}

impl Runner {
    /// `out` = the file just created by `open_output`; `shown` = its path as a person reads it.
    pub fn new(params: Params, out: File, shown: String, cancel: Arc<AtomicBool>, pause: Arc<AtomicBool>) -> Runner {
        let view = View {
            run: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            status: "running",
            paused_for: None,
            model: params.model.clone(),
            file: shown,
            total: params.prompts.len(),
            handled: 0,
            written: 0,
            skipped_empty: 0,
            cut: 0,
            tokens: 0,
            tok_s: None,
            eta_s: None,
            error: None,
            loaded_before: None,
            restore: "pending",
            restore_error: None,
            filter_on: false,
            drops: filter::Counts::default(),
        };
        Runner { params, view: Arc::new(Mutex::new(view)), cancel, pause, out, filter: None }
    }

    /// Switches the filter stage on (A55-TEACH, DS-2): `expected[i]` is the expected answer of prompt `i` (may be shorter than the prompts).
    pub fn with_filter(mut self, rules: filter::Rules, expected: Vec<Option<String>>) -> Runner {
        self.view.lock().unwrap_or_else(|e| e.into_inner()).filter_on = true;
        self.filter = Some((rules, expected));
        self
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

    /// Writes one example and flushes it (what was made is kept even if the program stops).
    fn write_line(&mut self, prompt: &str, answer: &str) -> Result<(), String> {
        let mut line = jsonl_line(prompt, answer);
        line.push('\n');
        self.out.write_all(line.as_bytes()).and_then(|_| self.out.flush()).map_err(|e| coded("err_distill_write", &[&e.to_string()], format!("Could not write the training file: {e}")))
    }

    /// Waits while the person paused (or the memory is low); false = a cancel arrived while waiting.
    async fn wait_turn(&self, free_mb: &(dyn Fn() -> Option<u64> + Send + Sync)) -> bool {
        loop {
            if self.cancelled() {
                return false;
            }
            if !self.pause.load(Ordering::SeqCst) && !plant(7) && free_mb().is_some_and(|f| f < self.params.min_free_mb) {
                self.edit(|v| v.paused_for = Some("memory"));
                self.pause.store(true, Ordering::SeqCst);
            }
            if self.pause.load(Ordering::SeqCst) && !plant(6) {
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

    /// Asks the model every prompt, one at a time, then puts back the model that was loaded before. ONE model request at a time.
    pub async fn run(&mut self, be: &dyn Backend, free_mb: &(dyn Fn() -> Option<u64> + Send + Sync)) {
        let before = be.loaded().await.filter(|m| !m.is_empty());
        self.edit(|v| v.loaded_before = before.clone());
        let model = self.params.model.clone();
        let total = self.params.prompts.len();
        let noop = |_ms: u64| {};
        let (mut wall_ms, mut gen_ms, mut gen_tokens) = (0u64, 0u64, 0u64);
        let mut failed: Option<String> = None;
        let mut i = 0usize;
        while i < total {
            if !self.wait_turn(free_mb).await {
                break;
            }
            let prompt = self.params.prompts[i].clone();
            let ask = AskParams {
                models: [model.clone(), model.clone()],
                prompt: prompt.clone(),
                system: String::new(),
                temperature: self.params.temperature,
                max_tokens: self.params.max_tokens,
                answer_timeout: self.params.answer_timeout,
                load_timeout: self.params.load_timeout,
            };
            let limit = self.params.load_timeout + self.params.answer_timeout;
            let res: Result<Answer, String> = match tokio::time::timeout(limit, be.answer(&model, &ask, &self.cancel, &noop)).await {
                Ok(r) => r,
                Err(_) => Err(coded("err_distill_timeout", &[], "The model took too long to answer and was stopped.")),
            };
            match res {
                Ok(a) => {
                    // the verdict: the filter stage (A55-TEACH) when it is on, else the plain rule (no think block, nothing empty)
                    let verdict = match &self.filter {
                        Some((rules, expected)) => {
                            // planted (A55_TEACH 9): the expected answer of the NEXT prompt is used
                            let at = if filter::plant(9) { i + 1 } else { i };
                            filter::judge(&a.text, expected.get(at).and_then(|e| e.as_deref()), rules)
                        }
                        None => {
                            let text = crate::recipes::runner::strip_think(&a.text).trim().to_string();
                            if text.is_empty() && !plant(8) {
                                filter::Verdict::Drop(filter::Why::Empty)
                            } else {
                                filter::Verdict::Keep(text)
                            }
                        }
                    };
                    match verdict {
                        filter::Verdict::Drop(filter::Why::Empty) => self.edit(|v| v.skipped_empty += 1),
                        filter::Verdict::Drop(why) => self.edit(|v| v.drops.add(why)),
                        filter::Verdict::Keep(text) => {
                            if let Err(e) = self.write_line(&prompt, &text) {
                                failed = Some(e);
                                break;
                            }
                            let cut = a.tokens >= self.params.max_tokens as u64;
                            self.edit(|v| {
                                v.written += 1;
                                if cut {
                                    v.cut += 1;
                                }
                            });
                        }
                    }
                    wall_ms += a.total_ms;
                    gen_ms += a.total_ms.saturating_sub(a.first_token_ms.unwrap_or(0));
                    gen_tokens += a.tokens.saturating_sub(1);
                    i += 1;
                    let tok_s = (gen_ms > 0 && gen_tokens > 0).then(|| ((gen_tokens as f64 * 1000.0 / gen_ms as f64) * 10.0).round() / 10.0);
                    let eta = (wall_ms / i as u64).saturating_mul((total - i) as u64) / 1000;
                    self.edit(|v| {
                        v.handled = i;
                        v.tokens += a.tokens;
                        v.tok_s = tok_s;
                        v.eta_s = Some(eta);
                    });
                }
                Err(e) if e == CANCELLED => break,
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        set_last_speed(self.edit(|v| v.tok_s));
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
