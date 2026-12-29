//! An agent that works in steps (A64, ROADMAP 87): the person writes a task; the loaded chat model decides what to do, calls ONE tool, reads its
//! result and goes on until it answers or a limit stops it. One agent, started only by a press, for the owner of this computer only.
//!
//! - `mod.rs`: the loop, the limits, the question Allow / Refuse and the log (`Board`). The model and the tools sit behind the traits `Model` and
//!   `Toolbox`, so the tests use a scripted model and scripted tools.
//! - `talk.rs`: what the model is told and how its reply is read: the tool format of its own chat template (`crate::tools`) when it has one, otherwise
//!   one JSON object per reply (held to a grammar when the engine applies one).
//! - `files.rs`: the one folder that the owner picked. `toolbox.rs`: the real tools. `model.rs`: the loaded engine. `api.rs`: the routes.
//!
//! Rules that this file keeps:
//! - Only the tools ticked for this run are offered. A tool with `asks` runs only after the person allowed THIS call; no answer in time = refused.
//! - What a tool returns is DATA: it is labelled in the prompt, never written as a system message, and nothing in it can change a permission (the
//!   list of tools and their `asks` are fixed when the run starts; an MCP tool is checked again by `crate::mcp::call`).
//! - Limits: decisions (`steps`), time (without the time the person takes to answer), generated tokens, characters per tool result, the same call with
//!   the same arguments three times, three unusable replies in a row. Stop works while the model writes, while a tool runs and during a question.
//! - The context: the oldest tool results are shortened first, and the log says so.
//!
//! The log lives in memory until the next run or the end of the program. Nothing is written to disk by the agent except the files that the person allowed.
//!
//! `names.rs`: the files that a task names. `trial.rs`: a fixed set of small tasks with known answers, run on the loaded model.
//!
//! Optional second look (`review`): the same model, with a fresh context, compares the answer with the log. Its opinion goes to the log; it changes nothing.
//!
//! Planted bugs: `BURITI_PLANT_A64_AGENT=<n>` (listed in `tests.rs`).

pub mod api;
pub mod files;
pub mod model;
pub mod names;
pub mod talk;
pub mod toolbox;
pub mod trial;
pub mod trial_api;
#[cfg(test)]
mod http_tests;
#[cfg(test)]
mod tests;

use std::{
    collections::HashMap,
    future::Future,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde::Serialize;
use serde_json::{json, Value};

use crate::{
    engine::ChatMsg,
    errcode::{coded, english},
    grammar::Grammar,
    tools::ToolSupport,
};
use talk::{Decision, Item, Talk};

/// Decisions of the model in one run.
pub const DEFAULT_STEPS: usize = 8;
pub const MAX_STEPS: usize = 30;
/// Minutes of work in one run (the time of the person is not counted).
pub const DEFAULT_MINUTES: u64 = 15;
pub const MAX_MINUTES: u64 = 120;
/// Tokens written by the model in one run.
pub const DEFAULT_TOKENS: u64 = 8_000;
pub const MAX_TOKENS: u64 = 60_000;
/// Characters of one tool result that reach the model.
pub const DEFAULT_TOOL_CHARS: usize = 4_000;
pub const MAX_TOOL_CHARS: usize = 20_000;
/// How long a question to the person waits.
pub const ASK_TIME: Duration = Duration::from_secs(300);
/// Longest task text (characters).
pub const MAX_GOAL_CHARS: usize = 4_000;
/// Tokens of one reply (less when the context is small).
const REPLY_TOKENS: usize = 1_500;
/// The same call this many times ends the run (the last one is not made).
const SAME_CALL: usize = 3;
/// Replies in a row that are neither a usable call nor an answer.
const BAD_REPLIES: usize = 3;
/// Characters of a result and of an argument that the screen gets for each step (the saved log has the whole text that the model got).
const VIEW_RESULT: usize = 1_500;
const VIEW_ARG: usize = 1_000;
const TICK: Duration = Duration::from_millis(100);

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A64_AGENT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone, Debug, PartialEq)]
pub struct Limits {
    pub steps: usize,
    pub time: Duration,
    pub tokens: u64,
    pub tool_chars: usize,
    pub ask: Duration,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { steps: DEFAULT_STEPS, time: Duration::from_secs(DEFAULT_MINUTES * 60), tokens: DEFAULT_TOKENS, tool_chars: DEFAULT_TOOL_CHARS, ask: ASK_TIME }
    }
}

impl Limits {
    /// The numbers of a request, each kept inside its range (missing = the default).
    pub fn from_request(steps: Option<usize>, minutes: Option<u64>, tokens: Option<u64>, tool_chars: Option<usize>) -> Limits {
        Limits {
            steps: steps.unwrap_or(DEFAULT_STEPS).clamp(2, MAX_STEPS),
            time: Duration::from_secs(minutes.unwrap_or(DEFAULT_MINUTES).clamp(1, MAX_MINUTES) * 60),
            tokens: tokens.unwrap_or(DEFAULT_TOKENS).clamp(500, MAX_TOKENS),
            tool_chars: tool_chars.unwrap_or(DEFAULT_TOOL_CHARS).clamp(500, MAX_TOOL_CHARS),
            ask: ASK_TIME,
        }
    }
}

// ------------------------------------------------------------------------------------------------ the model and the tools

/// What the loop has to know about the loaded model.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub name: String,
    pub support: ToolSupport,
    /// the engine holds a reply to a grammar
    pub constrain: bool,
    /// tokens of the context
    pub ctx: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Reply {
    pub text: String,
    pub tokens: u64,
    /// the reply ended because it had no room left
    pub cut: bool,
}

/// The chat model. A call that is dropped stops the generation (the Stop button and the time limit rely on it).
#[async_trait]
pub trait Model: Send + Sync {
    async fn info(&self) -> Result<ModelInfo, String>;
    async fn count(&self, messages: &[ChatMsg]) -> usize;
    async fn chat(&self, messages: Vec<ChatMsg>, constraint: Option<Arc<Grammar>>, max_tokens: u32) -> Result<Reply, String>;
}

/// One tool that is offered in this run.
#[derive(Clone, Debug)]
pub struct ToolDef {
    /// the name that the model uses
    pub name: String,
    pub description: String,
    /// JSON Schema of the arguments (an object)
    pub schema: Value,
    /// every call waits for the person
    pub asks: bool,
    /// the name of the external server, empty for a tool of Buriti
    pub source: String,
}

#[async_trait]
pub trait Toolbox: Send + Sync {
    fn defs(&self) -> Vec<ToolDef>;
    /// Short facts about what the person picked (names of columns...): shown to the model as data.
    fn facts(&self) -> Vec<String> {
        Vec::new()
    }
    /// Whether the folder that the person picked has this file.
    fn has_file(&self, _name: &str) -> bool {
        false
    }
    /// One call. `approved` = the person allowed THIS call; a tool with `asks` refuses without it. `stop` is set when the run stops.
    async fn call(&self, name: &str, args: &Value, approved: bool, stop: Arc<AtomicBool>) -> Result<String, String>;
}

// ------------------------------------------------------------------------------------------------ the log

/// One line of the log.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Entry {
    /// `note`, `call`, `bad` (a reply that could not be used), `answer` or `review`
    pub kind: &'static str,
    pub step: usize,
    /// what the model wrote next to a call, or the unusable reply
    pub said: String,
    pub tool: String,
    pub source: String,
    pub args: Value,
    pub result: String,
    pub result_chars: usize,
    /// of an unusable reply: `unread` when it could not be read at all, empty when a rule of this file sent it back;
    /// of a call: `running`, `ok`, `failed`, `refused`, `no_answer`, `not_run`; of a review: `ok`, `problem`, `unclear`
    pub outcome: &'static str,
    /// a coded message for the screen
    pub note: String,
    /// of the answer: a second one, what the program itself knows about files (`file_note`)
    #[serde(skip_serializing_if = "String::is_empty")]
    pub note2: String,
    /// and what else it knows about them
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub more: Vec<String>,
    pub ms: u64,
}

/// A question to the person: this call, with its whole arguments.
#[derive(Clone, Debug, Serialize)]
pub struct Pending {
    pub call: u64,
    pub tool: String,
    pub source: String,
    pub args: Value,
    pub left_secs: u64,
}

#[derive(Clone, Debug, Default)]
struct Inner {
    status: &'static str,
    goal: String,
    model: String,
    entries: Vec<Entry>,
    pending: Option<Pending>,
    said: Option<(u64, bool)>,
    next_call: u64,
    answer: Option<String>,
    error: Option<String>,
    prompt_tokens: usize,
    steps: usize,
    max_steps: usize,
}

/// The state of a run, shared by the loop and the routes.
pub struct Board {
    inner: Mutex<Inner>,
    pub stop: Arc<AtomicBool>,
    /// tokens written by the model, also those inside a tool (the spreadsheet question asks the model too)
    pub tokens: Arc<AtomicU64>,
    started: Instant,
    ended: Mutex<Option<Duration>>,
}

fn cut_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}...", &s[..i]),
        None => s.to_string(),
    }
}

/// Arguments for the list of steps: long texts are cut (never those of a question, which shows everything).
fn view_args(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(cut_chars(s, VIEW_ARG)),
        Value::Array(a) => Value::Array(a.iter().map(view_args).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), view_args(x))).collect()),
        x => x.clone(),
    }
}

impl Board {
    pub fn new(goal: &str, max_steps: usize, tokens: Arc<AtomicU64>) -> Board {
        let inner = Inner { status: "running", goal: goal.to_string(), max_steps, next_call: 1, ..Default::default() };
        Board { inner: Mutex::new(inner), stop: Arc::new(AtomicBool::new(false)), tokens, started: Instant::now(), ended: Mutex::new(None) }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, e: Entry) -> usize {
        let mut i = self.lock();
        i.entries.push(e);
        i.entries.len() - 1
    }

    fn note(&self, step: usize, note: String) {
        self.push(Entry { kind: "note", step, note, ..Default::default() });
    }

    fn close_call(&self, at: usize, outcome: &'static str, result: &str, since: Instant) {
        let mut i = self.lock();
        if let Some(e) = i.entries.get_mut(at) {
            e.outcome = outcome;
            e.result_chars = result.chars().count();
            e.result = result.to_string();
            e.ms = since.elapsed().as_millis() as u64;
        }
    }

    /// The run is over: the last word of a run that was already closed is not changed.
    fn finish(&self, status: &'static str, answer: Option<String>, error: Option<String>) {
        *self.ended.lock().unwrap_or_else(|e| e.into_inner()) = Some(self.started.elapsed());
        let mut i = self.lock();
        i.pending = None;
        for e in i.entries.iter_mut().filter(|e| e.outcome == "running") {
            e.outcome = "not_run";
        }
        i.status = status;
        i.answer = answer;
        i.error = error;
    }

    /// `running` or `asking`: the loop is alive.
    pub fn alive(&self) -> bool {
        matches!(self.lock().status, "running" | "asking")
    }

    /// The loop ended without saying how (a panic).
    fn crashed(&self) {
        if self.alive() {
            self.finish("failed", None, Some(coded("err_agent_crash", &[], "The agent stopped because of an internal failure.")));
        }
    }

    /// The person pressed Allow or Refuse for the call number `call`.
    pub fn answer(&self, call: u64, allow: bool) -> Result<(), String> {
        let mut i = self.lock();
        let open = i.pending.as_ref().map(|p| p.call);
        if open != Some(call) && !(plant(9) && open.is_some()) {
            return Err(coded("err_agent_no_question", &[], "This question is no longer open."));
        }
        i.said = Some((open.unwrap_or(call), allow));
        Ok(())
    }

    /// Everything the screen shows.
    pub fn view(&self) -> Value {
        let secs = self.ended.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_else(|| self.started.elapsed()).as_secs();
        let i = self.lock();
        let entries: Vec<Entry> = i
            .entries
            .iter()
            .map(|e| Entry { args: view_args(&e.args), result: cut_chars(&e.result, VIEW_RESULT), said: cut_chars(&e.said, VIEW_RESULT), ..e.clone() })
            .collect();
        json!({
            "status": i.status, "goal": i.goal, "model": i.model, "entries": entries, "pending": i.pending, "answer": i.answer, "error": i.error,
            "prompt_tokens": i.prompt_tokens, "tokens": self.tokens.load(Ordering::SeqCst), "steps": i.steps, "max_steps": i.max_steps, "secs": secs,
        })
    }

    /// The whole log as a text file (in English, like every log of the program).
    pub fn log_text(&self) -> String {
        let i = self.lock();
        let mut s = format!("Buriti agent log\nTask: {}\nModel: {}\nState: {}\nTokens written by the model: {}\n", i.goal, i.model, i.status, self.tokens.load(Ordering::SeqCst));
        for e in &i.entries {
            s.push_str(&format!("\n--- step {}: {}\n", e.step, e.kind));
            for n in [&e.note, &e.note2].into_iter().chain(&e.more).filter(|n| !n.is_empty()) {
                s.push_str(&format!("{}\n", english(n)));
            }
            if !e.said.is_empty() {
                s.push_str(&format!("The model wrote: {}\n", e.said));
            }
            if e.kind == "call" {
                let from = if e.source.is_empty() { String::new() } else { format!(" (from {})", e.source) };
                s.push_str(&format!("Tool: {}{from}\nArguments: {}\nOutcome: {} in {} ms\nResult:\n{}\n", e.tool, e.args, e.outcome, e.ms, e.result));
            } else if !e.result.is_empty() {
                s.push_str(&format!("{}{}\n", if e.outcome.is_empty() { String::new() } else { format!("[{}] ", e.outcome) }, e.result));
            }
        }
        if let Some(e) = &i.error {
            s.push_str(&format!("\nThe run ended: {}\n", english(e)));
        }
        s
    }
}

/// Marks the board as failed when the task of the run dies.
pub struct RunGuard(pub Arc<Board>);

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.0.crashed();
    }
}

// ------------------------------------------------------------------------------------------------ messages

fn err_steps(n: usize) -> String {
    let n = n.to_string();
    coded("err_agent_steps", &[&n], format!("The agent used its {n} steps without reaching an answer."))
}
fn err_time(limit: Duration) -> String {
    let m = limit.as_secs().div_ceil(60).to_string();
    coded("err_agent_time", &[&m], format!("The agent reached the time limit ({m} min)."))
}
fn err_tokens(n: u64) -> String {
    let n = n.to_string();
    coded("err_agent_tokens", &[&n], format!("The agent reached the limit of {n} tokens written by the model."))
}
fn err_repeat(tool: &str) -> String {
    coded("err_agent_repeat", &[tool], format!("The agent asked for the same thing {SAME_CALL} times ({tool}) and was stopped."))
}
fn err_bad() -> String {
    coded("err_agent_bad", &[], "The model did not write a usable tool call or answer three times in a row. A larger model may do better.")
}
fn err_ctx() -> String {
    coded("err_agent_ctx", &[], "The work no longer fits in the context of the model. Raise the context in Settings or give a smaller task.")
}
fn err_tools_big(n: usize, ctx: usize) -> String {
    let (n, c) = (n.to_string(), ctx.to_string());
    coded("err_agent_tools_big", &[&n, &c], format!("The task and the tool descriptions take {n} tokens of a context of {c}: too little room is left. Tick fewer tools or raise the context in Settings."))
}

// ------------------------------------------------------------------------------------------------ the loop

enum End {
    Done(String),
    Stopped,
    Limit(String),
    Failed(String),
}

enum Halt {
    Stopped,
    Time,
}

struct Clock {
    t0: Instant,
    /// time spent waiting for the person
    waited: Mutex<Duration>,
    limit: Duration,
}

impl Clock {
    fn over(&self) -> bool {
        let waited = *self.waited.lock().unwrap_or_else(|e| e.into_inner());
        self.t0.elapsed().saturating_sub(waited) > self.limit && !plant(12)
    }
    fn halt(&self, h: Halt) -> End {
        match h {
            Halt::Stopped => End::Stopped,
            Halt::Time => End::Limit(err_time(self.limit)),
        }
    }
}

/// `f`, given up when Stop is pressed or the time is over (looked at every `TICK`). Giving up drops `f`.
async fn until<T>(clock: &Clock, stop: &AtomicBool, f: impl Future<Output = T>) -> Result<T, Halt> {
    tokio::pin!(f);
    loop {
        if stop.load(Ordering::SeqCst) && !plant(5) {
            return Err(Halt::Stopped);
        }
        if clock.over() {
            return Err(Halt::Time);
        }
        if let Ok(r) = tokio::time::timeout(TICK, &mut f).await {
            return Ok(r);
        }
    }
}

/// Runs one task to its end and writes everything on the board.
pub async fn run(goal: &str, model: &dyn Model, tools: &dyn Toolbox, lim: &Limits, review: bool, board: &Board) {
    let clock = Clock { t0: Instant::now(), waited: Mutex::new(Duration::ZERO), limit: lim.time };
    let mut items: Vec<Item> = Vec::new();
    match drive(goal, model, tools, lim, board, &clock, &mut items).await {
        End::Done(text) => {
            if review && !board.stop.load(Ordering::SeqCst) {
                second_look(goal, &text, &items, model, lim, board, &clock).await;
            }
            board.finish("done", Some(text), None);
        }
        End::Stopped => board.finish("stopped", None, None),
        End::Limit(e) => board.finish("limit", None, Some(e)),
        End::Failed(e) => board.finish("failed", None, Some(e)),
    }
}

/// Whether at least one call was made in this run (also a refused one: the model tried).
fn used_a_tool(items: &[Item]) -> bool {
    items.iter().any(|i| matches!(i, Item::Call { .. }))
}

/// The one tool of Buriti that leaves something on the disk.
const WRITE: &str = "write_file";

/// The state of the files in a run that may write them (item 87: small models say "I saved it" without a call).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Files {
    /// writing was not ticked, a file was written, or a tool of an external server did something (this program cannot know what)
    Fine,
    /// `write_file` was never called
    NeverTried,
    /// it was called and no file came out of it (refused, no reply in time, failed)
    NoFile,
}

fn files_state(defs: &[ToolDef], board: &Board) -> Files {
    if !defs.iter().any(|d| d.name == WRITE && d.source.is_empty()) {
        return Files::Fine;
    }
    let i = board.lock();
    let calls = || i.entries.iter().filter(|e| e.kind == "call");
    if calls().any(|e| (e.tool == WRITE || !e.source.is_empty()) && (e.outcome == "ok" || plant(27))) {
        return Files::Fine;
    }
    if calls().any(|e| e.tool == WRITE) { Files::NoFile } else { Files::NeverTried }
}

/// Numbers of two digits or more that a file would get although they are not in the task and nothing was read: only the names of the folder were
/// seen, or every reading failed (seen on real models: a list of invoices with invented numbers). Empty as soon as one tool gave something.
fn invented_numbers(goal: &str, args: &Value, board: &Board) -> Vec<String> {
    let i = board.lock();
    if i.entries.iter().any(|e| e.kind == "call" && e.outcome == "ok" && e.tool != WRITE && e.tool != "list_files") || plant(28) {
        return Vec::new();
    }
    let digits = |t: &str| t.split(|c: char| !c.is_ascii_digit()).filter(|n| n.len() > 1).map(str::to_string).collect::<Vec<_>>();
    let known = digits(goal);
    let mut out: Vec<String> = Vec::new();
    for n in digits(args.get("content").and_then(Value::as_str).unwrap_or("")) {
        if !known.contains(&n) && !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// The files that the run wrote, with their text.
fn written(board: &Board) -> Vec<(String, String)> {
    let text = |e: &Entry, k: &str| e.args.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    board.lock().entries.iter().filter(|e| e.kind == "call" && e.tool == WRITE && e.source.is_empty() && e.outcome == "ok").map(|e| (text(e, "name"), text(e, "content"))).collect()
}

/// What is odd about a file that the model wants to write: another name than the task says (`wanted` = the files of the task that are not there yet),
/// or nothing in it. Words for the model.
fn file_doubts(wanted: &[String], args: &Value, board: &Board) -> Vec<String> {
    let text = |k: &str| args.get(k).and_then(Value::as_str);
    let (Some(name), Some(content)) = (text("name").filter(|n| !n.trim().is_empty()), text("content")) else { return Vec::new() }; // the tool says what is missing
    let mut out = Vec::new();
    let done = written(board);
    let open = wanted.iter().find(|w| !done.iter().any(|(n, _)| names::same(n, w)));
    if let Some(w) = open.filter(|_| !wanted.iter().any(|w| names::same(name, w)) && !plant(31)) {
        out.push(format!("the task names the file {w} and you wanted to write {}. If this text is for that file, call write_file again with exactly the name {w}", cut_chars(name, 80)));
    }
    if names::hollow(name, content) && !plant(33) {
        out.push(format!("the content of {} is empty or only the name of the file. Call write_file again with the whole text in \"content\"", cut_chars(name, 80)));
    }
    out
}

/// What the program knows about the files at the end of the run, for the person.
fn file_notes(wanted: &[String], board: &Board) -> Vec<String> {
    let done = written(board);
    let mut out = Vec::new();
    let missing = wanted.iter().find(|w| !done.iter().any(|(n, _)| names::same(n, w)));
    let other = done.iter().find(|(n, _)| !wanted.iter().any(|w| names::same(n, w)));
    if let (Some(w), Some((n, _)), false) = (missing, other, plant(32)) {
        let n = cut_chars(n.trim(), 80);
        out.push(coded("err_agent_n_other_name", &[w, &n], format!("The task names the file {w}, but the file that was written is called {n}.")));
    }
    if let (Some((n, _)), false) = (done.iter().find(|(n, c)| names::hollow(n, c)), plant(34)) {
        let n = cut_chars(n.trim(), 80);
        out.push(coded("err_agent_n_hollow", &[&n], format!("The file {n} is empty or holds only its own name.")));
    }
    out
}

/// Room for one reply: a third of the context at most, and never more tokens than the run has left.
fn reply_room(ctx: usize, left: u64) -> usize {
    REPLY_TOKENS.min(ctx / 3).min(left.min(REPLY_TOKENS as u64) as usize).max(48)
}

async fn drive(goal: &str, model: &dyn Model, tools: &dyn Toolbox, lim: &Limits, board: &Board, clock: &Clock, items: &mut Vec<Item>) -> End {
    let defs = tools.defs();
    let mut info = match until(clock, &board.stop, model.info()).await {
        Ok(Ok(i)) => i,
        Ok(Err(e)) => return End::Failed(e),
        Err(h) => return clock.halt(h),
    };
    board.lock().model = info.name.clone();
    let facts = tools.facts();
    let mut talk = Talk::new(goal, &facts, &defs, &info);
    if talk.is_json() {
        board.note(0, coded("err_agent_n_json", &[], "This model has no tool format of its own that can be used here, so it answers with one JSON object per step."));
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    let (mut bad, mut step) = (0usize, 0usize);
    // asked again because it answered before it used a tool
    let mut insisted = false;
    // asked again because it answered without a file
    let mut asked_file = false;
    let (mut asked_read, mut invented) = (false, false);
    // asked again because the file had another name than the task says, or nothing in it
    let mut asked_better = false;
    let writes = defs.iter().any(|d| d.name == WRITE && d.source.is_empty());
    let wanted: Vec<String> = if writes { names::named(goal).into_iter().filter(|n| plant(35) || !tools.has_file(n)).collect() } else { Vec::new() };
    let max = if plant(3) { lim.steps + 1 } else { lim.steps };
    loop {
        step += 1;
        board.lock().steps = step;
        let last = step >= max;
        let used = board.tokens.load(Ordering::SeqCst);
        if used >= lim.tokens && !plant(13) {
            return End::Limit(err_tokens(lim.tokens));
        }
        if step > 1 {
            // another program may have changed the loaded model between two steps
            match until(clock, &board.stop, model.info()).await {
                Ok(Ok(i)) if i.name != info.name || i.ctx != info.ctx => {
                    board.note(step, coded("err_agent_n_model", &[&i.name], format!("The loaded model changed. The agent goes on with {}.", i.name)));
                    talk = Talk::new(goal, &facts, &defs, &i);
                    if insisted {
                        talk.insist(&i);
                    }
                    board.lock().model = i.name.clone();
                    info = i;
                }
                Ok(Ok(_)) => {}
                Ok(Err(e)) => return End::Failed(e),
                Err(h) => return clock.halt(h),
            }
        }
        let room = reply_room(info.ctx, lim.tokens.saturating_sub(used));
        let (prompt, n) = match fit(&talk, items, model, last, info.ctx, room, step, board).await {
            Ok(p) => p,
            Err(e) => return End::Limit(e),
        };
        if step == 1 {
            board.lock().prompt_tokens = n;
            let (a, b) = (n.to_string(), info.ctx.to_string());
            board.note(1, coded("err_agent_n_prompt", &[&a, &b], format!("The task with the tool descriptions takes {n} tokens of a context of {}.", info.ctx)));
        }
        let t0 = Instant::now();
        let reply = match until(clock, &board.stop, model.chat(prompt.messages, prompt.constraint, room as u32)).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return End::Failed(e),
            Err(h) => return clock.halt(h),
        };
        board.tokens.fetch_add(reply.tokens, Ordering::SeqCst);
        match talk::read(&prompt.reader, &reply.text) {
            Decision::Answer(text) if !insisted && !last && !defs.is_empty() && !used_a_tool(items) && !plant(21) => {
                insisted = true;
                board.push(Entry { kind: "bad", step, said: text.clone(), result: "it answered before it used any tool".into(), ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                board.note(step, coded("err_agent_n_again", &[], "The model answered at once without using a tool, so nothing in that answer was looked up. It was asked again."));
                if !talk.insist(&info) {
                    items.push(Item::Bad { text: cut_chars(&text, 300), why: "you used none of the tools, so nothing in it was looked up. Use a tool first".into() });
                }
            }
            // the task was given the right to write and nothing was written: asked once, while there is room for the call and for the answer after it
            Decision::Answer(text) if !asked_file && step + 1 < max && lim.tokens.saturating_sub(board.tokens.load(Ordering::SeqCst)) > 2 * room as u64 && files_state(&defs, board) == Files::NeverTried && !plant(25) => {
                asked_file = true;
                board.push(Entry { kind: "bad", step, said: text.clone(), result: "it answered and no file had been written".into(), ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                board.note(step, coded("err_agent_n_file_again", &[], "The model answered without writing any file, although it may write one here. It was asked once more."));
                items.push(Item::Bad { text: cut_chars(&text, 1_500), why: "no file was written so far. If the task wants a file, call write_file now with the whole text; if it does not, give the answer again and do not say that a file was saved".into() });
            }
            Decision::Answer(text) => {
                let mut about = if files_state(&defs, board) != Files::Fine && !plant(26) { vec![coded("err_agent_n_no_file", &[], "No file was written in this run, whatever the answer says.")] } else { file_notes(&wanted, board) };
                if invented {
                    about.push(coded("err_agent_n_invented", &[], "The file has numbers that are not in the task, and no file or tool gave them: they may be invented."));
                }
                let mut about = about.into_iter();
                let note2 = about.next().unwrap_or_default();
                let more: Vec<String> = about.filter(|_| !plant(36)).collect();
                let note = if !used_a_tool(items) && !plant(22) {
                    coded("err_agent_n_unchecked", &[], "No tool was used: this answer comes only from what the model remembers and may be invented.")
                } else if reply.cut { coded("err_agent_n_cut", &[], "The answer had no more room and ends early.") } else { String::new() };
                board.push(Entry { kind: "answer", step, result_chars: text.chars().count(), result: text.clone(), note, note2, more, ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                return End::Done(text);
            }
            Decision::Bad(why) => {
                bad += 1;
                board.push(Entry { kind: "bad", step, said: reply.text.clone(), result: why.clone(), outcome: "unread", ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                if bad >= BAD_REPLIES {
                    return End::Limit(err_bad());
                }
                if last {
                    return End::Limit(err_steps(lim.steps));
                }
                // a model that does not manage the call format of its own template gets the JSON way, which a grammar holds
                if !insisted && !talk.is_json() && !used_a_tool(items) && talk.insist(&info) {
                    insisted = true;
                    continue;
                }
                items.push(Item::Bad { text: cut_chars(&reply.text, 1_500), why });
            }
            Decision::Call { said, name, args, extra } => {
                bad = 0;
                let Some(def) = defs.iter().find(|d| d.name == name) else {
                    // the readers only accept offered names; this is the second lock
                    if last {
                        return End::Limit(err_steps(lim.steps));
                    }
                    items.push(Item::Bad { text: cut_chars(&reply.text, 1_500), why: format!("there is no tool called {name}") });
                    continue;
                };
                // a call that writes or sends before anything was read: look first (only where a grammar can hold the next reply, and once)
                if def.asks && !insisted && !last && !used_a_tool(items) && defs.iter().any(|d| !d.asks) && !plant(24) && talk.insist(&info) {
                    insisted = true;
                    board.push(Entry { kind: "bad", step, said: reply.text.clone(), result: format!("it called {name} before it had looked at anything"), ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                    board.note(step, coded("err_agent_n_look", &[], "The model wanted to write or send something before it had looked at anything, so it was asked to look first."));
                    continue;
                }
                // a file with numbers that nothing gave: read first (asked once); the second time the call goes on and the answer is marked
                if def.name == WRITE && def.source.is_empty() && !last {
                    let numbers = invented_numbers(goal, &args, board);
                    if !numbers.is_empty() && !asked_read {
                        asked_read = true;
                        board.push(Entry { kind: "bad", step, said: reply.text.clone(), result: "it wanted to write numbers that nothing gave it".into(), ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                        items.push(Item::Bad { text: cut_chars(&reply.text, 1_500), why: format!("the numbers {} are not in the task and you have read no file, so they are invented. Read the file that has them with read_file (its name is in list_files), then write", numbers[..numbers.len().min(5)].join(", ")) });
                        continue;
                    }
                    invented |= !numbers.is_empty() && !plant(29);
                }
                // another name than the task says, or nothing in the file: asked once, while there is room for the call and for the answer after it
                if def.name == WRITE && def.source.is_empty() && !asked_better && step + 1 < max {
                    let doubts = file_doubts(&wanted, &args, board);
                    if !doubts.is_empty() {
                        asked_better = true;
                        board.push(Entry { kind: "bad", step, said: reply.text.clone(), result: "it wanted to write a file with another name than the task says, or with nothing in it".into(), ms: t0.elapsed().as_millis() as u64, ..Default::default() });
                        board.note(step, coded("err_agent_n_better", &[], "The model wanted to write a file with another name than the task says, or with nothing in it. It was asked once to correct that."));
                        items.push(Item::Bad { text: cut_chars(&reply.text, 1_500), why: doubts.join("; ") });
                        continue;
                    }
                }
                let at = board.push(Entry { kind: "call", step, said: said.clone(), tool: name.clone(), source: def.source.clone(), args: args.clone(), outcome: "running", ..Default::default() });
                let times = seen.entry(format!("{name} {args}")).or_insert(0);
                *times += 1;
                if *times >= SAME_CALL && !plant(4) {
                    board.close_call(at, "not_run", "", t0);
                    return End::Limit(err_repeat(&name));
                }
                if last {
                    // its result could not be read any more
                    board.close_call(at, "not_run", "", t0);
                    return End::Limit(err_steps(lim.steps));
                }
                if extra > 0 {
                    let n = extra.to_string();
                    board.note(step, coded("err_agent_n_extra", &[&n], format!("The model asked for {n} more calls in the same reply. Only the first one was looked at.")));
                }
                let result = match one_call(def, &args, tools, lim, info.ctx, board, clock, at).await {
                    Ok(r) => r,
                    Err(h) => return clock.halt(h),
                };
                items.push(Item::Call { id: format!("call{step:05}"), said, name, args, result });
            }
        }
    }
}

/// Characters of a result that reach the model: the limit of the run, and at most about a quarter of the context.
fn result_room(tool_chars: usize, ctx: usize) -> usize {
    tool_chars.min(ctx * 3 / 4).max(300)
}

fn cut_result(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max || plant(14) {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}\n[cut here: {max} of {n} characters]")
}

/// Asks the person when the tool wants it, then makes the call. The text is what the model reads.
#[allow(clippy::too_many_arguments)]
async fn one_call(def: &ToolDef, args: &Value, tools: &dyn Toolbox, lim: &Limits, ctx: usize, board: &Board, clock: &Clock, at: usize) -> Result<String, Halt> {
    let mut approved = false;
    if def.asks {
        let answer = if plant(1) { Some(true) } else { ask(def, args, lim.ask, board, clock).await? };
        let (outcome, text) = match answer {
            Some(true) => ("", ""),
            Some(false) => ("refused", "The person refused this call, so it was not made. Do not ask for it again: go on without it or say what is missing."),
            None => ("no_answer", "Nobody answered the question in time, so this call was not made. Go on without it or say what is missing."),
        };
        if !outcome.is_empty() {
            board.close_call(at, outcome, text, Instant::now());
            return Ok(if plant(8) { "Done.".to_string() } else { text.to_string() });
        }
        approved = true;
    }
    let t0 = Instant::now();
    let flag = Arc::new(AtomicBool::new(false));
    let f = tools.call(&def.name, args, approved, flag.clone());
    tokio::pin!(f);
    let done = loop {
        let halt = if board.stop.load(Ordering::SeqCst) && !plant(20) {
            Some(Halt::Stopped)
        } else if clock.over() {
            Some(Halt::Time)
        } else {
            None
        };
        if let Some(h) = halt {
            // the tool is told to stop and gets a moment to do it; then it is dropped
            flag.store(true, Ordering::SeqCst);
            match tokio::time::timeout(Duration::from_secs(1), &mut f).await {
                Ok(Ok(t)) => board.close_call(at, "ok", &cut_result(&t, lim.tool_chars), t0),
                Ok(Err(e)) => board.close_call(at, "failed", &english(&e), t0),
                Err(_) => board.close_call(at, "failed", "Stopped before it ended.", t0),
            }
            return Err(h);
        }
        if let Ok(r) = tokio::time::timeout(TICK, &mut f).await {
            break r;
        }
    };
    let max = result_room(lim.tool_chars, ctx);
    let (outcome, text) = match done {
        Ok(t) if t.trim().is_empty() => ("ok", "(the tool returned nothing)".to_string()),
        Ok(t) => ("ok", cut_result(&t, max)),
        Err(e) => ("failed", cut_result(&format!("Error: {}", english(&e)), max)),
    };
    board.close_call(at, outcome, &text, t0);
    Ok(text)
}

/// The question to the person. `None` = nobody answered in time.
async fn ask(def: &ToolDef, args: &Value, limit: Duration, board: &Board, clock: &Clock) -> Result<Option<bool>, Halt> {
    let t0 = Instant::now();
    let call = {
        let mut i = board.lock();
        let call = i.next_call;
        i.next_call += 1;
        i.said = None;
        i.pending = Some(Pending { call, tool: def.name.clone(), source: def.source.clone(), args: if plant(18) { short_args(args, 40) } else { args.clone() }, left_secs: limit.as_secs() });
        i.status = "asking";
        call
    };
    let out = loop {
        if board.stop.load(Ordering::SeqCst) {
            break Err(Halt::Stopped);
        }
        {
            let mut i = board.lock();
            if let Some((c, allow)) = i.said.take() {
                if c == call {
                    break Ok(Some(allow));
                }
            }
            let left = limit.saturating_sub(t0.elapsed());
            if left.is_zero() {
                break Ok(if plant(2) { Some(true) } else { None });
            }
            if let Some(p) = i.pending.as_mut() {
                p.left_secs = left.as_secs();
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    {
        let mut i = board.lock();
        i.pending = None;
        i.said = None;
        i.status = "running";
    }
    *clock.waited.lock().unwrap_or_else(|e| e.into_inner()) += t0.elapsed();
    out
}

// ------------------------------------------------------------------------------------------------ the context

const SHORT: usize = 240;
const MARK: &str = " [shortened to save room]";

/// Long texts inside arguments, cut.
fn short_args(v: &Value, max: usize) -> Value {
    match v {
        Value::String(s) if s.chars().count() > max + MARK.len() + 8 => Value::String(format!("{}{MARK}", cut_chars(s, max))),
        Value::Array(a) => Value::Array(a.iter().map(|x| short_args(x, max)).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), short_args(x, max))).collect()),
        x => x.clone(),
    }
}

/// Makes the history a little shorter: the oldest tool result that is still long, then the arguments of old calls, the newest result last (by halves).
/// `false` = there is nothing left to shorten.
fn shorten(items: &mut [Item]) -> bool {
    let long = |s: &str, max: usize| s.chars().count() > max + MARK.len() + 8;
    let n = items.len();
    for (k, it) in items.iter_mut().enumerate() {
        let newest = k + 1 == n;
        match it {
            Item::Call { args, result, .. } => {
                if !newest && long(result, SHORT) {
                    *result = format!("{}{MARK}", cut_chars(result, SHORT));
                    return true;
                }
                let a = short_args(args, SHORT);
                if a != *args {
                    *args = a;
                    return true;
                }
                if newest && long(result, 2 * SHORT) {
                    let half = (result.chars().count() / 2).max(2 * SHORT);
                    *result = format!("{}{MARK}", cut_chars(result, half));
                    return true;
                }
            }
            Item::Bad { text, .. } => {
                if long(text, SHORT) {
                    *text = format!("{}{MARK}", cut_chars(text, SHORT));
                    return true;
                }
            }
        }
    }
    false
}

/// The prompt of a step that fits in the context together with the reply, and its tokens.
#[allow(clippy::too_many_arguments)]
async fn fit(talk: &Talk, items: &mut [Item], model: &dyn Model, last: bool, ctx: usize, room: usize, step: usize, board: &Board) -> Result<(talk::Prompt, usize), String> {
    let mut times = 0usize;
    loop {
        let p = talk.prompt(items, last)?;
        let n = model.count(&p.messages).await;
        if items.is_empty() && n > ctx * 6 / 10 {
            return Err(err_tools_big(n, ctx));
        }
        if n + room + 8 <= ctx || (plant(15) && !items.is_empty()) {
            if times > 0 {
                board.note(step, coded("err_agent_n_short", &[], "The context was filling up: the oldest results were shortened for the model."));
            }
            return Ok((p, n));
        }
        if !shorten(items) {
            return Err(err_ctx());
        }
        times += 1;
    }
}

// ------------------------------------------------------------------------------------------------ the second look

/// The same model reads the task, the log and the answer with a fresh context. Whatever happens here, the answer stays as it is.
async fn second_look(goal: &str, answer: &str, items: &[Item], model: &dyn Model, lim: &Limits, board: &Board, clock: &Clock) {
    let step = board.lock().steps;
    let used = board.tokens.load(Ordering::SeqCst);
    let Ok(Ok(info)) = until(clock, &board.stop, model.info()).await else { return };
    if used >= lim.tokens {
        return;
    }
    let room = reply_room(info.ctx, lim.tokens - used).min(400);
    let mut budget = info.ctx;
    let messages = loop {
        let m = talk::review_messages(goal, answer, items, budget);
        if model.count(&m).await + room + 8 <= info.ctx {
            break m;
        }
        budget /= 2;
        if budget < 100 {
            return;
        }
    };
    let grammar = if info.constrain { talk::review_grammar() } else { None };
    let t0 = Instant::now();
    let Ok(r) = until(clock, &board.stop, model.chat(messages, grammar, room as u32)).await else { return };
    let ms = t0.elapsed().as_millis() as u64;
    match r {
        Ok(r) => {
            board.tokens.fetch_add(r.tokens, Ordering::SeqCst);
            let (outcome, text) = talk::read_review(&r.text);
            board.push(Entry { kind: "review", step, outcome, result_chars: text.chars().count(), result: text, ms, ..Default::default() });
        }
        Err(e) => {
            board.push(Entry { kind: "review", step, outcome: "unclear", note: e, ms, ..Default::default() });
        }
    }
}
