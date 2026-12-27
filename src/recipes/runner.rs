//! The step runner of the recipes: runs the steps of a `Recipe` one after the other, keeps the state that the screen polls, can be
//! cancelled between two model requests (and DURING one: the generator watches the same flag) and can resume from the step that
//! failed. ONE model request at a time, always: the runner is a plain sequential loop.
//!
//! The model is behind the `Generator` trait so the tests use a fake one; the real one (the loaded engine) is in `api.rs`.
//!
//! Long text: a step with `map` cuts `{previous}` into pieces of at most `Budget::piece_chars` characters (by paragraphs, then by
//! sentences, then by characters), runs the prompt once per piece and joins the answers with a blank line. THIS LOSES COHERENCE:
//! each piece is answered without seeing the others, so something that depends on two distant parts of the text is not seen.
//!
//! Third slice (A63-RECIPES): a step may ask for another model (`use_model`; the model of the person comes back at the end, also after an error,
//! a cancel, a time limit or a pause); a `for_each` step runs the steps after it once per file (`Each`: a file that fails is left out and listed,
//! three failures in a row stop the run); `ask_person` ENDS the task with the state `waiting`, so nothing is held while the person thinks, and
//! `answer` plus a new `run` go on. Pictures and recordings are files in the work folder of the run.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde::Serialize;

use super::{
    each,
    models::Use,
    plant, plant26, plant63, save_target, test_passes,
    tools::{Tool, ToolOut},
    types::{self, FileKind, Kind, Value},
    InputKind, Recipe, Step,
};
use crate::errcode::coded;

/// What a generator returns when it stopped because the cancel flag was set.
pub const CANCELLED: &str = "recipe cancelled";
/// Longest text the first step accepts (characters).
pub const MAX_INPUT_CHARS: usize = 600_000;
/// Longest answer of one step that is kept (characters).
pub const MAX_STEP_CHARS: usize = 400_000;
/// The most pieces one map step may make; more would run for hours on a weak machine.
pub const MAX_PIECES: usize = 60;
/// How much of a result the polled state carries (the rest stays in the runner).
pub const VIEW_CHARS: usize = 20_000;
/// Prompt of the translate step; `{language}` is replaced (the name is validated: no braces).
pub const TRANSLATE_PROMPT: &str = "Translate the following text into {language}. Write only the translation, nothing else. Keep the paragraphs and the line breaks.\n\nText:\n{previous}";

/// A picture, a recording or a voice takes longer than one answer: the limit of a tool step is this many times `Budget::call_timeout`.
const TOOL_FACTOR: u32 = 12;
/// Files in a row that fail before the run stops (something is wrong with more than one file).
const MAX_STREAK: u32 = 3;
/// How many failed files the state lists.
const MAX_PROBLEMS: usize = 20;

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

/// One request to the model: the text of its answer. Must stop and return `Err(CANCELLED)` soon after `cancel` is set.
#[async_trait]
pub trait Generator: Send + Sync {
    async fn generate(&self, prompt: &str, temperature: f32, max_tokens: u32, cancel: &AtomicBool) -> Result<String, String>;

    /// The answer to a question about the spreadsheet in `bytes` (file name `name`).
    async fn sheet(&self, _bytes: Vec<u8>, _name: String, _question: &str) -> Result<String, String> {
        Err(coded("err_recipe_tool", &[], "This step is not available here."))
    }

    /// The passages of the document index `index` for `question` (empty = nothing related was found).
    async fn search(&self, _index: &str, _question: &str) -> Result<String, String> {
        Err(coded("err_recipe_tool", &[], "This step is not available here."))
    }

    /// The name of the chat model that is loaded (`None` = none, or the model has no name).
    async fn current_model(&self) -> Option<String> {
        None
    }

    /// Makes `name` the loaded model and waits until it answers. One heavy model at a time: the one before leaves the memory first.
    async fn use_model(&self, _name: &str, _stop: &AtomicBool) -> Result<(), String> {
        Err(coded("err_recipe_tool", &[], "This step is not available here."))
    }

    /// The next answers may think first (`true`) or must not.
    fn thinking(&self, _on: bool) {}

    /// The last `tool` had to take the chat model out of the memory (asked once after each tool).
    fn left_memory(&self) -> bool {
        false
    }

    /// Takes the chat model out of the memory (a picture model comes next).
    async fn unload(&self) {}

    /// A step that is not a chat request. A media result is written to the file named in the call. Must return soon after `stop` is set.
    async fn tool(&self, _call: Tool, _stop: Arc<AtomicBool>) -> Result<ToolOut, String> {
        Err(coded("err_recipe_tool", &[], "This step is not available here."))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Characters of a piece of text of a map step (about 40% of the context).
    pub piece_chars: usize,
    /// Tokens the answer of one request may have.
    pub max_tokens: u32,
    /// A model request that takes longer than this fails (the generation is dropped).
    pub call_timeout: Duration,
}

impl Budget {
    /// From the context size of the loaded model (tokens). The program estimates 3.5 characters per token (`attach::estimate_tokens`).
    pub fn from_ctx(ctx: u32) -> Budget {
        let ctx = (ctx as usize).clamp(512, 262_144);
        Budget { piece_chars: ctx * 7 / 2 * 40 / 100, max_tokens: ((ctx / 4) as u32).clamp(64, 2048), call_timeout: Duration::from_secs(900) }
    }
}

/// What the first step works on.
#[derive(Clone, Debug)]
pub enum RunInput {
    Text(String),
    File(PathBuf),
}

pub type FileReader = Arc<dyn Fn(&Path) -> Result<String, String> + Send + Sync>;

pub struct Env {
    pub input: RunInput,
    /// The folder the `save` steps write to.
    pub out_dir: Option<PathBuf>,
    /// Replace a file that already exists (the person confirmed).
    pub overwrite: bool,
    /// Canonical folders a `save` may never write into (Buriti's own data).
    pub deny: Vec<PathBuf>,
    pub read_file: FileReader,
    /// The document index of the `search` steps, chosen for this run.
    pub index: Option<String>,
    /// Add the date and time of the save to the name of the file (the real runs do; the unit tests of the runner keep plain names).
    pub stamp: bool,
    pub more: Extra,
}

/// What the check before the run decided (`check.rs`).
#[derive(Default)]
pub struct Extra {
    /// the model of every step that uses one
    pub uses: Vec<Use>,
    pub warnings: Vec<String>,
    /// the folder where this run writes its pictures and recordings
    pub work: Option<PathBuf>,
    /// the longest time of the whole run (scheduled runs that move models)
    pub deadline: Option<Duration>,
}

/// The files of a `for_each` step while the steps after it are repeated.
struct Each {
    /// the `for_each` step and the step where the repeated part ends
    at: usize,
    end: usize,
    files: Vec<PathBuf>,
    what: FileKind,
    /// the file in progress
    k: usize,
    open: bool,
    /// name of the file and its result
    outs: Vec<(String, String)>,
    streak: u32,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Problem {
    pub file: String,
    pub error: String,
}

/// The progress line of a loop.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct EachView {
    pub step: usize,
    /// files finished (also the ones that failed) and files in all
    pub done: usize,
    pub total: usize,
    pub file: String,
    /// files of the folder above the limit of the step
    pub left_out: usize,
    pub failed: usize,
    pub problems: Vec<Problem>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct StepView {
    pub kind: &'static str,
    /// `pending`, `running`, `waiting` (a question to the person), `done`, `failed` or `skipped` (a condition was false)
    pub status: &'static str,
    /// pieces already answered / pieces in all (a map step; 0 and 0 otherwise)
    pub piece: usize,
    pub pieces: usize,
    pub result: Option<String>,
    pub result_chars: usize,
    pub result_cut: bool,
    /// the file a `save` step wrote
    pub detail: Option<String>,
    pub error: Option<String>,
    /// "image" or "audio": the result is a file the page can ask for
    pub media: Option<&'static str>,
    #[serde(skip)]
    pub file: Option<PathBuf>,
    /// the model that answered this step
    pub model: Option<String>,
}

impl StepView {
    fn new(kind: &'static str) -> StepView {
        StepView { kind, status: "pending", piece: 0, pieces: 0, result: None, result_chars: 0, result_cut: false, detail: None, error: None, media: None, file: None, model: None }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct RunView {
    pub run: u64,
    pub recipe: String,
    /// `running`, `waiting` (for the answer of the person), `done`, `failed` or `cancelled`
    pub status: &'static str,
    /// "" or what the run does besides the step: `loading` a model or `restoring` the one of the person
    pub phase: &'static str,
    pub current: usize,
    pub steps: Vec<StepView>,
    pub error: Option<String>,
    pub saved: Option<String>,
    /// files written to the chosen folder
    pub saved_count: usize,
    /// heavy models loaded so far
    pub swaps: usize,
    pub warnings: Vec<String>,
    pub question: Option<String>,
    pub each: Option<EachView>,
}

enum End {
    Done,
    Waiting,
    Cancelled,
    Failed(String),
}

enum Fail {
    Cancelled,
    Err(String),
}

pub struct Runner {
    recipe: Recipe,
    budget: Budget,
    env: Env,
    view: Arc<Mutex<RunView>>,
    cancel: Arc<AtomicBool>,
    results: Vec<Option<Value>>,
    each: Option<Each>,
    /// the model of the person, and the one in memory now (none = not known, or taken out for a picture)
    original: Option<String>,
    held: Option<String>,
    think: bool,
}

/// `text` cut to `n` characters (on a character boundary).
pub fn cap_chars(text: &str, n: usize) -> &str {
    match text.char_indices().nth(n) {
        Some((i, _)) => &text[..i],
        None => text,
    }
}

/// Removes `<think>...</think>` blocks that a reasoning model may print (an unclosed one removes the rest).
pub fn strip_think(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("<think>") {
        out.push_str(&rest[..i]);
        match rest[i..].find("</think>") {
            Some(j) => rest = &rest[i + j + "</think>".len()..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// `template` with `{input}` and `{previous}` replaced, in ONE pass over the template: a `{previous}` that is written inside the
/// document text is never replaced a second time.
pub fn fill(template: &str, input: &str, previous: &str) -> String {
    if plant(2) {
        return template.replace("{input}", input).replace("{previous}", previous);
    }
    let mut out = String::with_capacity(template.len() + input.len() + previous.len());
    let mut rest = template;
    while let Some(pos) = rest.find('{') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        if let Some(r) = after.strip_prefix("{input}") {
            out.push_str(input);
            rest = r;
        } else if let Some(r) = after.strip_prefix("{previous}") {
            out.push_str(previous);
            rest = r;
        } else {
            out.push('{');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn split_paragraphs(text: &str) -> Vec<String> {
    let t = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = vec![];
    for block in t.split("\n\n") {
        let b = block.trim();
        if !b.is_empty() {
            out.push(b.to_string());
        }
    }
    out
}

/// A paragraph longer than `max` characters, cut at the end of a sentence, else at a space, else at `max`.
fn split_long(p: &str, max: usize) -> Vec<String> {
    let chars: Vec<char> = p.chars().collect();
    if chars.len() <= max {
        return vec![p.to_string()];
    }
    let mut out = vec![];
    let mut start = 0;
    while chars.len() - start > max {
        let window = &chars[start..start + max];
        let cut = window
            .iter()
            .rposition(|c| matches!(*c, '.' | '!' | '?' | '\n'))
            .filter(|i| i + 1 >= max / 2)
            .map(|i| i + 1)
            .or_else(|| window.iter().rposition(|c| c.is_whitespace()).filter(|i| i + 1 >= max / 2).map(|i| i + 1))
            .unwrap_or(max);
        let piece: String = chars[start..start + cut].iter().collect();
        let t = piece.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
        start += cut;
    }
    let tail: String = chars[start..].iter().collect();
    let t = tail.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

/// Cuts a long text into pieces of at most `max` characters: whole paragraphs together while they fit, a paragraph that is too long
/// on its own is cut by sentences. Only whitespace is lost at the cuts; the pieces, in order, hold the whole text.
pub fn chunk_text(text: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let slack = if plant(3) { 1 } else { 0 };
    let mut pieces: Vec<String> = vec![];
    let mut cur = String::new();
    let mut cur_len = 0usize;
    for para in split_paragraphs(text) {
        for part in split_long(&para, max) {
            let plen = part.chars().count();
            let sep = if cur.is_empty() { 0 } else { 2 };
            if !cur.is_empty() && cur_len + sep + plen > max + slack {
                pieces.push(std::mem::take(&mut cur));
                cur_len = 0;
            }
            if !cur.is_empty() {
                cur.push_str("\n\n");
                cur_len += 2;
            }
            cur.push_str(&part);
            cur_len += plen;
        }
    }
    if !cur.is_empty() && !plant(1) {
        pieces.push(cur);
    }
    pieces
}

impl Runner {
    pub fn new(recipe: Recipe, budget: Budget, env: Env, cancel: Arc<AtomicBool>) -> Runner {
        let n = recipe.steps.len();
        let steps = recipe.steps.iter().map(|s| StepView::new(s.kind_name())).collect();
        let view = RunView {
            run: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            recipe: recipe.id.clone(),
            status: "running",
            phase: "",
            current: 0,
            steps,
            error: None,
            saved: None,
            saved_count: 0,
            swaps: 0,
            warnings: env.more.warnings.clone(),
            question: None,
            each: None,
        };
        Runner { recipe, budget, env, view: Arc::new(Mutex::new(view)), cancel, results: vec![None; n], each: None, original: None, held: None, think: false }
    }

    /// The number of this run (the name of its work folder).
    pub fn run_id(&self) -> u64 {
        self.v().run
    }

    /// The state the screen polls (cloned; cheap, the results are capped).
    pub fn view_handle(&self) -> Arc<Mutex<RunView>> {
        self.view.clone()
    }

    pub fn recipe(&self) -> &Recipe {
        &self.recipe
    }

    pub fn env_mut(&mut self) -> &mut Env {
        &mut self.env
    }

    fn v(&self) -> MutexGuard<'_, RunView> {
        self.view.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn cancelled(&self) -> bool {
        !plant(5) && self.cancel.load(Ordering::SeqCst)
    }

    /// The step the run stopped at (a failed or cancelled run resumes there).
    pub fn stopped_at(&self) -> usize {
        self.v().current
    }

    /// Runs the steps from `from` to the end. Steps before `from` keep their results; the later ones are cleared first. If a step
    /// before `from` has no result (it never ran), the run starts at the first step that has none. The final state is published only after
    /// the model of the person is back.
    pub async fn run(&mut self, gen: &dyn Generator, from: usize) {
        let first_missing = self.results.iter().position(|r| r.is_none()).unwrap_or(self.results.len());
        let from = if plant(6) { 0 } else { from.min(first_missing) };
        for j in from..self.results.len() {
            self.results[j] = None;
        }
        if self.each.as_ref().is_some_and(|e| from <= e.at) {
            self.each = None;
        }
        if let Some(e) = &mut self.each {
            e.streak = 0;
        }
        {
            let no_loop = self.each.is_none();
            let mut v = self.v();
            v.status = "running";
            v.phase = "";
            v.error = None;
            v.question = None;
            v.current = from;
            if no_loop {
                v.each = None;
            }
            for j in from..v.steps.len() {
                let kind = v.steps[j].kind;
                v.steps[j] = StepView::new(kind);
            }
        }
        self.original = gen.current_model().await;
        self.held = self.original.clone();
        let end = match self.env.more.deadline {
            None => self.steps(gen, from).await,
            Some(d) => {
                let in_time = tokio::time::timeout(d, self.steps(gen, from)).await;
                in_time.unwrap_or_else(|_| {
                    let min = (d.as_secs() / 60).to_string();
                    // whether a model was being loaded is not known: the model of the person is asked for again
                    self.held = None;
                    End::Failed(coded("err_recipe_deadline", &[&min], format!("The scheduled run took longer than {min} minutes and was stopped.")))
                })
            }
        };
        self.put_back(gen).await;
        let at = self.stopped_at();
        match end {
            End::Done => self.finish("done", None),
            End::Waiting => self.finish("waiting", None),
            End::Cancelled => {
                if let Some(s) = self.v().steps.get_mut(at) {
                    s.status = "pending";
                }
                self.finish("cancelled", None);
            }
            End::Failed(e) => {
                if let Some(s) = self.v().steps.get_mut(at) {
                    s.status = "failed";
                    s.error = Some(e.clone());
                }
                self.finish("failed", Some(e));
            }
        }
    }

    async fn steps(&mut self, gen: &dyn Generator, from: usize) -> End {
        let n = self.recipe.steps.len();
        let mut i = from;
        loop {
            // the end of the repeated steps: the result of this file is kept and the next file starts
            if self.each.as_ref().is_some_and(|e| e.open && i >= e.end) {
                self.keep_result();
                let next = self.each.as_ref().map(|e| e.k + 1).unwrap_or(0);
                match self.open_from(next).await {
                    Ok(Some(j)) => {
                        i = j;
                        continue;
                    }
                    Ok(None) => {}
                    Err(e) => return End::Failed(e),
                }
            }
            if i >= n {
                return End::Done;
            }
            // `current` is the step that runs next (or the one that failed): a cancelled run resumes there
            self.v().current = i;
            if self.cancelled() {
                return End::Cancelled;
            }
            // decided from the steps and the kept results only, so a resume decides the same way
            if self.skipped(i) {
                self.results[i] = Some(self.previous_value(i));
                self.v().steps[i].status = "skipped";
                i += 1;
                continue;
            }
            if let Step::AskPerson { question, .. } = &self.recipe.steps[i] {
                let mut v = self.v();
                v.steps[i].status = "waiting";
                v.question = Some(question.clone());
                return End::Waiting;
            }
            self.v().steps[i].status = "running";
            let got = self.exec(gen, i).await;
            // a voice or a ranking model needed the room of the chat model: the next chat step (or the end) loads it again, and that is counted
            if gen.left_memory() {
                self.held = None;
            }
            match got {
                Ok(value) => {
                    self.store(i, value);
                    i += 1;
                }
                Err(Fail::Cancelled) => return End::Cancelled,
                Err(Fail::Err(e)) => {
                    if !self.leave_file_out(i, &e) {
                        return End::Failed(e);
                    }
                    let (next, end) = self.each.as_ref().map(|x| (x.k + 1, x.end)).unwrap_or((0, n));
                    match self.open_from(next).await {
                        Ok(Some(j)) => i = j,
                        Ok(None) => i = end,
                        Err(e) => return End::Failed(e),
                    }
                }
            }
        }
    }

    fn store(&mut self, i: usize, value: Value) {
        let text = value.text();
        let shown = cap_chars(&text, VIEW_CHARS);
        {
            let mut v = self.v();
            let st = &mut v.steps[i];
            st.status = "done";
            st.result = Some(shown.to_string());
            st.result_chars = text.chars().count();
            st.result_cut = shown.len() < text.len();
            if let Value::Media { kind, path } = &value {
                st.media = Some(kind.name());
                st.file = Some(path.clone());
            }
        }
        self.results[i] = Some(value);
    }

    /// The question the run stopped at replaces the text: an empty answer would leave nothing.
    pub fn needs_answer(&self) -> bool {
        matches!(self.recipe.steps.get(self.stopped_at()), Some(Step::AskPerson { keep: false, .. }))
    }

    /// The answer of the person to the question the run stopped at. False = the run is not waiting.
    pub fn answer(&mut self, text: &str) -> bool {
        let i = self.stopped_at();
        let Some(Step::AskPerson { keep, .. }) = self.recipe.steps.get(i) else { return false };
        let answer = text.trim();
        let value = if *keep { format!("{}\n\n{answer}", self.previous(i)) } else { answer.to_string() };
        self.store(i, Value::Text(value));
        self.v().question = None;
        true
    }

    /// Puts the model of the person back. The cancel of the run does not stop this, and a failure is a warning, not a lost result.
    async fn put_back(&mut self, gen: &dyn Generator) {
        let Some(o) = self.original.clone() else { return };
        if self.held.as_ref() == Some(&o) || plant63(4) {
            return;
        }
        self.count_load("restoring");
        let calm = AtomicBool::new(plant63(5) && self.cancel.load(Ordering::SeqCst));
        let r = gen.use_model(&o, &calm).await;
        let mut v = self.view.lock().unwrap_or_else(|e| e.into_inner());
        v.phase = "";
        match r {
            Ok(()) => self.held = Some(o),
            Err(e) => v.warnings.push(coded("err_recipe_restore", &[&o, &e], format!("The model {o} could not be loaded again: {}", crate::errcode::english(&e)))),
        }
    }

    fn count_load(&self, phase: &'static str) {
        let mut v = self.v();
        if !plant63(7) {
            v.swaps += 1;
        }
        v.phase = phase;
    }

    /// The model of step `i` answers from here on: nothing happens when it is the one in memory.
    async fn model_for(&mut self, gen: &dyn Generator, i: usize) -> Result<(), Fail> {
        let mine = self.env.more.uses.iter().find(|u| u.step == i && u.role == "chat");
        self.think = mine.is_some_and(|u| u.think);
        gen.thinking(self.think);
        let want = mine.map(|u| u.name.clone()).filter(|n| !n.is_empty()).or_else(|| self.original.clone());
        let Some(want) = want else { return Ok(()) };
        self.v().steps[i].model = Some(want.clone());
        if self.held.as_ref() == Some(&want) {
            return Ok(());
        }
        self.count_load("loading");
        self.held = None;
        let r = gen.use_model(&want, &self.cancel).await;
        self.v().phase = "";
        match r {
            Ok(()) => {
                self.held = Some(want);
                Ok(())
            }
            Err(_) if self.cancel.load(Ordering::SeqCst) => Err(Fail::Cancelled),
            Err(e) => Err(Fail::Err(e)),
        }
    }

    // ---------------------------------------------------------------------------------------- the files of a loop

    /// The list of a `for_each` step (from the folder of the input or from the photo search) and its first file.
    async fn start_each(&mut self, i: usize, what: FileKind, limit: u32) -> Result<Value, Fail> {
        let limit = limit as usize;
        let (files, left) = match self.previous_value(i) {
            Value::Files(f) if !f.is_empty() => {
                let left = f.len().saturating_sub(limit);
                (f.into_iter().take(limit).collect(), left)
            }
            _ => {
                let RunInput::File(dir) = self.env.input.clone() else {
                    return Err(Fail::Err(no_input()));
                };
                let deny = self.env.deny.clone();
                blocking(move || each::list_folder(&dir, what, limit, &deny)).await?
            }
        };
        let (_, end) = types::loop_of(&self.recipe.steps).unwrap_or((i, self.recipe.steps.len()));
        self.v().each = Some(EachView { step: i, done: 0, total: files.len(), file: String::new(), left_out: left, failed: 0, problems: vec![] });
        self.each = Some(Each { at: i, end, files, what, k: 0, open: true, outs: vec![], streak: 0 });
        match self.open_from(0).await {
            Ok(Some(_)) => Ok(self.results[i].clone().unwrap_or(Value::Text(String::new()))),
            // `open_from` gives an error when no file could be read at all
            Ok(None) => Err(Fail::Err(no_input())),
            Err(e) => Err(Fail::Err(e)),
        }
    }

    /// Opens file `k` or the first one after it that can be read: its value becomes the result of the `for_each` step and the repeated steps start
    /// clean. Gives the first repeated step, or `None` when no file is left (the loop is closed).
    async fn open_from(&mut self, mut k: usize) -> Result<Option<usize>, String> {
        let Some((at, end, what)) = self.each.as_ref().map(|e| (e.at, e.end, e.what)) else { return Ok(None) };
        let mut last = String::new();
        loop {
            let Some(path) = self.each.as_ref().and_then(|e| e.files.get(k).cloned()) else { break };
            self.clear_repeated(at, end);
            if let Some(e) = &mut self.each {
                e.k = k;
            }
            if let Some(x) = &mut self.v().each {
                x.file = name_of(&path);
            }
            let (rd, deny) = (self.env.read_file.clone(), self.env.deny.clone());
            let got = blocking(move || match what {
                FileKind::Text => rd(path.as_path()).and_then(usable_text).map(Value::Text),
                FileKind::Image => each::media_file(&path, Kind::Image, &deny).map(|path| Value::Media { kind: Kind::Image, path }),
                FileKind::Audio => each::media_file(&path, Kind::Audio, &deny).map(|path| Value::Media { kind: Kind::Audio, path }),
            })
            .await;
            match got {
                Ok(v) => {
                    self.store(at, v);
                    return Ok(Some(at + 1));
                }
                Err(Fail::Err(e)) => {
                    self.note_problem(&e);
                    last = e;
                }
                Err(Fail::Cancelled) => {}
            }
            k += 1;
        }
        let nothing = self.each.as_ref().is_some_and(|e| e.outs.is_empty());
        if nothing {
            let why = self.v().each.as_ref().and_then(|x| x.problems.last().map(|p| p.error.clone())).unwrap_or(last);
            // a resume starts the list again
            self.each = None;
            self.v().current = at;
            return Err(coded("err_recipe_all_failed", &[&why], format!("No file could be worked on. The last problem: {}", crate::errcode::english(&why))));
        }
        if let Some(e) = &mut self.each {
            e.open = false;
        }
        // the last file may have failed in the middle: the steps after the loop must not look unfinished
        for j in at + 1..end {
            if self.results[j].is_none() {
                self.results[j] = Some(Value::Text(String::new()));
            }
        }
        Ok(None)
    }

    /// Forgets what the repeated steps gave for the file before (and removes the pictures and recordings this run made for it).
    fn clear_repeated(&mut self, at: usize, end: usize) {
        for j in at + 1..end {
            if let (Some(Value::Media { path, .. }), Some(work)) = (self.results[j].take(), &self.env.more.work) {
                if path.starts_with(work) {
                    let _ = std::fs::remove_file(&path);
                    let _ = std::fs::remove_file(path.with_extension("webp"));
                }
            }
            let mut v = self.v();
            let kind = v.steps[j].kind;
            v.steps[j] = StepView::new(kind);
        }
    }

    fn keep_result(&mut self) {
        let Some(e) = &self.each else { return };
        let text = self.results[e.end - 1].as_ref().map(Value::text).unwrap_or_default();
        let name = e.files.get(e.k).map(|p| name_of(p)).unwrap_or_default();
        if let Some(e) = &mut self.each {
            e.streak = 0;
            if !(plant63(32) && !e.outs.is_empty()) {
                e.outs.push((name, text));
            }
        }
        if let Some(x) = &mut self.v().each {
            x.done += 1;
        }
    }

    /// A step failed: true = it was one file of a loop, which is left out and listed. Three in a row stop the run (it resumes at that file).
    fn leave_file_out(&mut self, i: usize, error: &str) -> bool {
        let Some(e) = &mut self.each else { return false };
        if !e.open || i <= e.at || i >= e.end {
            return false;
        }
        e.streak += 1;
        if e.streak >= MAX_STREAK {
            return false;
        }
        self.note_problem(error);
        true
    }

    fn note_problem(&self, error: &str) {
        if let Some(x) = &mut self.v().each {
            x.done += 1;
            x.failed += 1;
            if x.problems.len() < MAX_PROBLEMS {
                let file = x.file.clone();
                x.problems.push(Problem { file, error: error.to_string() });
            }
        }
    }

    /// The texts of all files (after a loop), or of the steps above, in one text.
    fn join_texts(&self, i: usize, titles: bool) -> String {
        let text = match &self.each {
            Some(e) if e.end == i => {
                e.outs.iter().map(|(name, t)| if titles { format!("{name}\n{t}") } else { t.clone() }).collect::<Vec<_>>().join("\n\n")
            }
            _ => {
                let gives_text = |s: &Step| {
                    matches!(
                        s,
                        Step::Ask { .. } | Step::Translate { .. } | Step::Sheet { .. } | Step::Search { .. } | Step::Describe { .. } | Step::Transcribe { .. } | Step::Rank { .. } | Step::AskPerson { .. } | Step::Join { .. }
                    )
                };
                let inside = |j: usize| self.each.as_ref().is_some_and(|e| j > e.at && j < e.end);
                (1..i)
                    .filter(|j| gives_text(&self.recipe.steps[*j]) && !inside(*j) && !self.skipped(*j))
                    .filter_map(|j| self.results[j].as_ref().map(Value::text))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            }
        };
        cap_chars(&text, MAX_STEP_CHARS).to_string()
    }

    fn finish(&self, status: &'static str, error: Option<String>) {
        let mut v = self.v();
        v.phase = "";
        v.status = status;
        v.error = error;
    }

    fn previous_value(&self, i: usize) -> Value {
        if i == 0 {
            return Value::Text(String::new());
        }
        self.results[i - 1].clone().unwrap_or(Value::Text(String::new()))
    }

    fn previous(&self, i: usize) -> String {
        self.previous_value(i).text()
    }

    fn input_text(&self) -> String {
        self.results[0].as_ref().map(Value::text).unwrap_or_default()
    }

    /// Step `i` is left out: the step before it is a condition that is false.
    fn skipped(&self, i: usize) -> bool {
        if i == 0 || plant26(1) {
            return false;
        }
        match &self.recipe.steps[i - 1] {
            Step::If { test, text, chars } => !test_passes(*test, text, *chars, &self.previous(i)),
            _ => false,
        }
    }

    /// A tool step: the same cancel flag and time limit as a model request.
    async fn guarded<F: std::future::Future<Output = Result<String, String>>>(&self, f: F) -> Result<String, Fail> {
        let secs = self.budget.call_timeout.as_secs().to_string();
        let started = tokio::time::Instant::now();
        tokio::pin!(f);
        loop {
            if self.cancelled() {
                return Err(Fail::Cancelled);
            }
            if started.elapsed() >= self.budget.call_timeout {
                return Err(Fail::Err(coded("err_recipe_timeout", &[&secs], format!("The model took longer than {secs} seconds to answer one request, so the recipe stopped."))));
            }
            if let Ok(r) = tokio::time::timeout(Duration::from_millis(200), &mut f).await {
                return match r {
                    Ok(t) => Ok(cap_chars(t.trim(), MAX_STEP_CHARS).to_string()),
                    Err(_) if self.cancel.load(Ordering::SeqCst) => Err(Fail::Cancelled),
                    Err(e) => Err(Fail::Err(e)),
                };
            }
        }
    }

    /// A tool step. After a cancel, a time limit or a drop the tool is told to stop, and it gets a minute to give its memory back before anything
    /// else is loaded.
    async fn run_tool(&self, gen: &dyn Generator, call: Tool) -> Result<ToolOut, Fail> {
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let stop = Arc::new(AtomicBool::new(false));
        let _guard = Stop(stop.clone());
        let limit = self.budget.call_timeout * TOOL_FACTOR;
        let secs = limit.as_secs().to_string();
        let started = tokio::time::Instant::now();
        let f = gen.tool(call, stop.clone());
        tokio::pin!(f);
        loop {
            let why = if self.cancelled() {
                Some(Fail::Cancelled)
            } else if started.elapsed() >= limit {
                Some(Fail::Err(coded("err_recipe_timeout", &[&secs], format!("The model took longer than {secs} seconds to answer one request, so the recipe stopped."))))
            } else {
                None
            };
            if let Some(w) = why {
                stop.store(true, Ordering::SeqCst);
                let _ = tokio::time::timeout(Duration::from_secs(60), &mut f).await;
                return Err(w);
            }
            if let Ok(r) = tokio::time::timeout(Duration::from_millis(200), &mut f).await {
                return match r {
                    Ok(v) => Ok(v),
                    Err(_) if self.cancel.load(Ordering::SeqCst) => Err(Fail::Cancelled),
                    Err(e) => Err(Fail::Err(e)),
                };
            }
        }
    }

    async fn tool_text(&self, gen: &dyn Generator, call: Tool) -> Result<Value, Fail> {
        match self.run_tool(gen, call).await? {
            ToolOut::Text(t) => {
                let t = strip_think(&t);
                let t = cap_chars(t.trim(), MAX_STEP_CHARS);
                if t.is_empty() {
                    return Err(Fail::Err(coded("err_recipe_nothing", &[], "This step found nothing to pass on (no speech in the recording, or no description of the picture).")));
                }
                Ok(Value::Text(t.to_string()))
            }
            _ => Err(Fail::Err(coded("err_recipe_tool", &[], "This step is not available here."))),
        }
    }

    /// Where step `i` writes its picture or recording.
    fn work_file(&self, i: usize, ext: &str) -> Result<PathBuf, Fail> {
        let k = self.each.as_ref().filter(|e| e.open).map(|e| e.k + 1).unwrap_or(0);
        match &self.env.more.work {
            Some(d) => Ok(d.join(format!("step{}_{k}.{ext}", i + 1))),
            None => Err(Fail::Err(coded("err_recipe_tool", &[], "This step is not available here."))),
        }
    }

    fn media_before(&self, i: usize) -> Result<PathBuf, Fail> {
        match self.previous_value(i) {
            Value::Media { path, .. } => Ok(path),
            _ => Err(Fail::Err(no_input())),
        }
    }

    async fn exec(&mut self, gen: &dyn Generator, i: usize) -> Result<Value, Fail> {
        let step = self.recipe.steps[i].clone();
        if super::models::choice_of(&step).is_some() {
            self.model_for(gen, i).await?;
        }
        match step {
            Step::Input { source, .. } if matches!(source, InputKind::Image | InputKind::Audio | InputKind::Folder) => {
                let RunInput::File(p) = self.env.input.clone() else { return Err(Fail::Err(no_input())) };
                let deny = self.env.deny.clone();
                match source {
                    // the files are listed by the `for_each` step, which knows their kind and the limit
                    InputKind::Folder => Ok(Value::Files(vec![])),
                    InputKind::Audio => blocking(move || each::media_file(&p, Kind::Audio, &deny)).await.map(|path| Value::Media { kind: Kind::Audio, path }),
                    _ => blocking(move || each::media_file(&p, Kind::Image, &deny)).await.map(|path| Value::Media { kind: Kind::Image, path }),
                }
            }
            Step::ForEach { what, limit } => self.start_each(i, what, limit).await,
            Step::Join { titles } => Ok(Value::Text(self.join_texts(i, titles))),
            // `steps` stops there and never comes here
            Step::AskPerson { .. } => Ok(self.previous_value(i)),
            Step::Describe { prompt, .. } => {
                let file = self.media_before(i)?;
                self.tool_text(gen, Tool::Describe { file, prompt, max_tokens: self.answer_tokens() }).await
            }
            Step::Transcribe { language } => {
                let file = self.media_before(i)?;
                self.tool_text(gen, Tool::Transcribe { file, language }).await
            }
            Step::Image { prompt, model } => {
                let text = fill(&prompt, &self.input_text(), &self.previous(i));
                let max = crate::imagegen::api::PROMPT_MAX_CHARS;
                if text.trim().is_empty() || text.chars().count() > max {
                    return Err(Fail::Err(coded("err_recipe_img_text", &[&max.to_string()], format!("The description of the picture must have 1 to {max} characters. Make it shorter with a step before this one."))));
                }
                let out = self.work_file(i, "png")?;
                let model = self.env.more.uses.iter().find(|u| u.step == i).map(|u| u.name.clone()).unwrap_or(model);
                let webp = self.recipe.steps.iter().any(|s| matches!(s, Step::Save { name } if types::ext_of(name) == "webp"));
                // one heavy model at a time: the chat model leaves first
                if !plant63(6) {
                    gen.unload().await;
                }
                self.held = None;
                self.count_load("");
                self.run_tool(gen, Tool::Image { prompt: text, model, out: out.clone(), webp }).await?;
                Ok(Value::Media { kind: Kind::Image, path: out })
            }
            Step::Speak { language, voice, speed } => {
                let text = self.previous(i);
                let max = super::tools::MAX_SPEAK_CHARS;
                if text.trim().is_empty() || text.chars().count() > max {
                    return Err(Fail::Err(coded("err_recipe_speak_text", &[&max.to_string()], format!("The text to read aloud must have 1 to {max} characters. Make it shorter with a step before this one."))));
                }
                let out = self.work_file(i, "wav")?;
                self.run_tool(gen, Tool::Speak { text, language, voice, speed, out: out.clone() }).await?;
                Ok(Value::Media { kind: Kind::Audio, path: out })
            }
            Step::FindPhotos { query, limit } => {
                let q = fill(&query, &self.input_text(), &self.previous(i));
                let q = cap_chars(q.trim(), super::MAX_PHOTO_QUERY).to_string();
                match self.run_tool(gen, Tool::FindPhotos { query: q, limit: limit as usize }).await? {
                    ToolOut::Files(f) if !f.is_empty() => Ok(Value::Files(f)),
                    _ => Err(Fail::Err(coded("err_recipe_no_hits", &[], "Nothing related to the question was found in the documents."))),
                }
            }
            Step::Rank { query, top } => {
                let prev = self.previous(i);
                let items = each::items_of(&prev);
                let max = crate::rerank::MAX_DOCS;
                if items.is_empty() || items.len() > max {
                    return Err(Fail::Err(coded("err_recipe_rank_items", &[&items.len().to_string(), &max.to_string()], format!("There are {} lines to sort and the step takes 1 to {max}.", items.len()))));
                }
                let sep = if prev.replace("\r\n", "\n").trim().contains("\n\n") { "\n\n" } else { "\n" };
                let q = fill(&query, &self.input_text(), &prev);
                let q = cap_chars(q.trim(), crate::rerank::MAX_QUERY_CHARS).to_string();
                let ToolOut::Order(order) = self.run_tool(gen, Tool::Rank { query: q, items: items.clone() }).await? else {
                    return Err(Fail::Err(coded("err_recipe_tool", &[], "This step is not available here.")));
                };
                let best: Vec<&str> = order.iter().filter_map(|k| items.get(*k)).take(top as usize).map(String::as_str).collect();
                Ok(Value::Text(best.join(sep)))
            }
            Step::Input { source: InputKind::Table, .. } => {
                let (_, name) = self.table_file().await?;
                Ok(Value::Text(format!("Spreadsheet: {name}")))
            }
            Step::Input { .. } => self.exec_input().await.map(Value::Text),
            // the text passes through; whether the next step runs is decided by `skipped`
            Step::If { .. } => Ok(self.previous_value(i)),
            Step::Sheet { question, .. } => {
                let (bytes, name) = self.table_file().await?;
                self.guarded(gen.sheet(bytes, name, &question)).await.map(Value::Text)
            }
            Step::Search { query } => {
                let prev = self.previous(i);
                let input = self.input_text();
                let Some(index) = self.env.index.clone() else {
                    return Err(Fail::Err(coded("err_recipe_no_index", &[], "Choose the document index to search.")));
                };
                let question = fill(&query, &input, &prev);
                let found = self.guarded(gen.search(&index, &question)).await?;
                if found.is_empty() {
                    return Err(Fail::Err(coded("err_recipe_no_hits", &[], "Nothing related to the question was found in the documents.")));
                }
                Ok(Value::Text(found))
            }
            Step::Ask { prompt, map, temperature, .. } => {
                let prev = self.previous(i);
                let input = self.input_text();
                self.exec_ask(gen, i, &prompt, map, temperature, &input, &prev).await.map(Value::Text)
            }
            Step::Translate { language, .. } => {
                let prev = self.previous(i);
                let prompt = TRANSLATE_PROMPT.replace("{language}", &language);
                self.exec_ask(gen, i, &prompt, true, 0.1, "", &prev).await.map(Value::Text)
            }
            Step::Save { name } => {
                let prev = self.previous_value(i);
                self.exec_save(i, &name, prev).await
            }
        }
    }

    /// The most tokens of one answer: a model that thinks first needs room for that too.
    fn answer_tokens(&self) -> u32 {
        if self.think {
            self.budget.max_tokens.saturating_mul(2)
        } else {
            self.budget.max_tokens
        }
    }

    /// The bytes and the name of the spreadsheet picked for this run.
    async fn table_file(&self) -> Result<(Vec<u8>, String), Fail> {
        let RunInput::File(p) = self.env.input.clone() else {
            return Err(Fail::Err(coded("err_recipe_no_input", &[], "There is no text to work on: type a text or choose a document.")));
        };
        let deny = self.env.deny.clone();
        tokio::task::spawn_blocking(move || super::api::read_table_file(&p, &deny))
            .await
            .map_err(|e| Fail::Err(coded("err_recipe_file", &[&e.to_string()], format!("The document could not be read: {e}"))))?
            .map_err(Fail::Err)
    }

    async fn exec_input(&mut self) -> Result<String, Fail> {
        let text = match self.env.input.clone() {
            RunInput::Text(t) => t,
            RunInput::File(p) => {
                let rd = self.env.read_file.clone();
                tokio::task::spawn_blocking(move || rd(p.as_path()))
                    .await
                    .map_err(|e| Fail::Err(coded("err_recipe_file", &[&e.to_string()], format!("The document could not be read: {e}"))))?
                    .map_err(Fail::Err)?
            }
        };
        if text.trim().is_empty() {
            return Err(Fail::Err(coded("err_recipe_no_input", &[], "There is no text to work on: type a text or choose a document.")));
        }
        let n = text.chars().count();
        if n > MAX_INPUT_CHARS {
            return Err(Fail::Err(coded("err_recipe_input_big", &[&MAX_INPUT_CHARS.to_string()], format!("The text is too long for a recipe (limit of {MAX_INPUT_CHARS} characters)."))));
        }
        Ok(text)
    }

    async fn generate_once(&self, gen: &dyn Generator, prompt: &str, temperature: f32) -> Result<String, Fail> {
        if self.cancelled() {
            return Err(Fail::Cancelled);
        }
        let secs = self.budget.call_timeout.as_secs().to_string();
        let r = tokio::time::timeout(self.budget.call_timeout, gen.generate(prompt, temperature, self.answer_tokens(), &self.cancel)).await;
        match r {
            Err(_) => Err(Fail::Err(coded("err_recipe_timeout", &[&secs], format!("The model took longer than {secs} seconds to answer one request, so the recipe stopped.")))),
            Ok(Err(e)) => {
                if e == CANCELLED || self.cancel.load(Ordering::SeqCst) {
                    Err(Fail::Cancelled)
                } else {
                    Err(Fail::Err(e))
                }
            }
            Ok(Ok(t)) => {
                let t = strip_think(&t);
                let t = cap_chars(t.trim(), MAX_STEP_CHARS).to_string();
                if t.is_empty() {
                    Err(Fail::Err(coded("err_recipe_empty", &[], "The model answered nothing. Try again or change the instruction.")))
                } else {
                    Ok(t)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn exec_ask(&mut self, gen: &dyn Generator, i: usize, prompt: &str, map: bool, temperature: f32, input: &str, prev: &str) -> Result<String, Fail> {
        if !map {
            let filled = fill(prompt, input, prev);
            // the prompt must fit the context with room for the answer (70% of it)
            let limit = self.budget.piece_chars * 7 / 4;
            if filled.chars().count() > limit {
                return Err(Fail::Err(coded(
                    "err_recipe_too_long",
                    &[&filled.chars().count().to_string(), &limit.to_string()],
                    format!("The text is too long for one request ({} characters; this model takes about {limit}). Use a shorter text or a step that splits it.", filled.chars().count()),
                )));
            }
            return self.generate_once(gen, &filled, temperature).await;
        }
        let pieces = if plant(8) { vec![prev.to_string()] } else { chunk_text(prev, self.budget.piece_chars) };
        if pieces.len() > MAX_PIECES {
            return Err(Fail::Err(coded("err_recipe_pieces", &[&pieces.len().to_string(), &MAX_PIECES.to_string()], format!("The text needs {} pieces and the limit is {MAX_PIECES}. Use a shorter text.", pieces.len()))));
        }
        let total = pieces.len();
        {
            let mut v = self.v();
            v.steps[i].piece = 0;
            v.steps[i].pieces = total;
        }
        let mut answers: Vec<String> = Vec::with_capacity(total);
        for (k, p) in pieces.iter().enumerate() {
            let filled = fill(prompt, "", p);
            answers.push(self.generate_once(gen, &filled, temperature).await?);
            self.v().steps[i].piece = k + 1;
        }
        Ok(answers.join("\n\n"))
    }

    async fn exec_save(&mut self, i: usize, name: &str, value: Value) -> Result<Value, Fail> {
        let Some(dir) = self.env.out_dir.clone() else {
            return Err(Fail::Err(coded("err_recipe_no_folder", &[], "Choose the folder where the result will be saved.")));
        };
        let deny = self.env.deny.clone();
        // the files of a loop are numbered and carry the name of the file they come from
        let name = match self.each.as_ref().filter(|e| e.open) {
            Some(e) => each::numbered_name(name, e.k, &e.files.get(e.k).map(|p| name_of(p)).unwrap_or_default()),
            None => name.to_string(),
        };
        let name2 = if self.env.stamp { super::stamped_name(&name, &super::local_stamp()) } else { name };
        let overwrite = self.env.overwrite;
        let v2 = value.clone();
        let path = blocking(move || match &v2 {
            Value::Media { path, .. } => each::save_media(&dir, &name2, path, &deny),
            other => write_result(&dir, &name2, &other.text(), overwrite, &deny),
        })
        .await?;
        let shown = super::display_path(&path);
        let mut v = self.v();
        v.steps[i].detail = Some(shown.clone());
        v.saved = Some(shown);
        v.saved_count += 1;
        drop(v);
        Ok(value)
    }
}

fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

fn no_input() -> String {
    coded("err_recipe_no_input", &[], "There is no text to work on: type a text or choose a document.")
}

/// The rules of an input text, for a file of a loop.
fn usable_text(text: String) -> Result<String, String> {
    if text.trim().is_empty() {
        return Err(no_input());
    }
    if text.chars().count() > MAX_INPUT_CHARS {
        return Err(coded("err_recipe_input_big", &[&MAX_INPUT_CHARS.to_string()], format!("The text is too long for a recipe (limit of {MAX_INPUT_CHARS} characters).")));
    }
    Ok(text)
}

/// File work off the async threads.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, Fail> {
    match tokio::task::spawn_blocking(f).await {
        Ok(r) => r.map_err(Fail::Err),
        Err(e) => Err(Fail::Err(coded("err_recipe_file", &[&e.to_string()], format!("The document could not be read: {e}")))),
    }
}

/// Writes the result: a new file is created only if it does not exist (so two runs never overwrite each other unnoticed); an existing
/// file is replaced only when the person confirmed (`overwrite`).
pub fn write_result(dir: &Path, name: &str, text: &str, overwrite: bool, deny: &[PathBuf]) -> Result<PathBuf, String> {
    use std::io::Write;
    let target = save_target(dir, name, deny)?;
    // NET-17 (round a54): a result saved as .html is the text, escaped, in a page that runs no script (a model answer shaped by a poisoned
    // document must not be able to run code when the owner opens the file)
    let page;
    let text = if crate::hardening::is_html_name(name) && !crate::hardening::plant_a54(15) {
        page = crate::hardening::html_page(text);
        page.as_str()
    } else {
        text
    };
    let exists = target.exists();
    let replace = overwrite || plant(4);
    if exists && !replace {
        return Err(coded("err_recipe_exists", &[name], format!("The file '{name}' already exists in that folder. Replace it, or choose another folder.")));
    }
    let werr = |e: std::io::Error| coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}"));
    if exists {
        crate::fsafe::write_atomic(&target, text.as_bytes()).map_err(werr)?;
    } else {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&target) {
            Ok(mut f) => f.write_all(text.as_bytes()).map_err(werr)?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(coded("err_recipe_exists", &[name], format!("The file '{name}' already exists in that folder. Replace it, or choose another folder.")));
            }
            Err(e) => return Err(werr(e)),
        }
    }
    Ok(target)
}
