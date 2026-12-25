//! The step runner of the recipes: runs the steps of a `Recipe` one after the other, keeps the state that the screen polls, can be
//! cancelled between two model requests (and DURING one: the generator watches the same flag) and can resume from the step that
//! failed. ONE model request at a time, always: the runner is a plain sequential loop.
//!
//! The model is behind the `Generator` trait so the tests use a fake one; the real one (the loaded engine) is in `api.rs`.
//!
//! Long text: a step with `map` cuts `{previous}` into pieces of at most `Budget::piece_chars` characters (by paragraphs, then by
//! sentences, then by characters), runs the prompt once per piece and joins the answers with a blank line. THIS LOSES COHERENCE:
//! each piece is answered without seeing the others, so something that depends on two distant parts of the text is not seen.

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

use super::{plant, plant26, save_target, test_passes, InputKind, Recipe, Step};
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
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct StepView {
    pub kind: &'static str,
    /// `pending`, `running`, `done`, `failed` or `skipped` (a condition was false)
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
}

#[derive(Serialize, Clone, Debug)]
pub struct RunView {
    pub run: u64,
    pub recipe: String,
    /// `running`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    pub current: usize,
    pub steps: Vec<StepView>,
    pub error: Option<String>,
    pub saved: Option<String>,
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
    results: Vec<Option<String>>,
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
        let steps = recipe
            .steps
            .iter()
            .map(|s| StepView { kind: s.kind_name(), status: "pending", piece: 0, pieces: 0, result: None, result_chars: 0, result_cut: false, detail: None, error: None })
            .collect();
        let view = RunView { run: RUN_SEQ.fetch_add(1, Ordering::SeqCst), recipe: recipe.id.clone(), status: "running", current: 0, steps, error: None, saved: None };
        Runner { recipe, budget, env, view: Arc::new(Mutex::new(view)), cancel, results: vec![None; n] }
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
    /// before `from` has no result (it never ran), the run starts at the first step that has none.
    pub async fn run(&mut self, gen: &dyn Generator, from: usize) {
        let first_missing = self.results.iter().position(|r| r.is_none()).unwrap_or(self.results.len());
        let from = if plant(6) { 0 } else { from.min(first_missing) };
        for j in from..self.results.len() {
            self.results[j] = None;
        }
        {
            let mut v = self.v();
            v.status = "running";
            v.error = None;
            v.current = from;
            for j in from..v.steps.len() {
                let kind = v.steps[j].kind;
                v.steps[j] = StepView { kind, status: "pending", piece: 0, pieces: 0, result: None, result_chars: 0, result_cut: false, detail: None, error: None };
            }
        }
        for i in from..self.recipe.steps.len() {
            // `current` is the step that runs next (or the one that failed): a cancelled run resumes there
            self.v().current = i;
            if self.cancelled() {
                self.finish("cancelled", None);
                return;
            }
            // decided from the steps and the kept results only, so a resume decides the same way
            if self.skipped(i) {
                self.results[i] = Some(self.previous(i));
                self.v().steps[i].status = "skipped";
                continue;
            }
            self.v().steps[i].status = "running";
            match self.exec(gen, i).await {
                Ok(text) => {
                    let (shown, chars, cut) = {
                        let s = cap_chars(&text, VIEW_CHARS);
                        (s.to_string(), text.chars().count(), s.len() < text.len())
                    };
                    self.results[i] = Some(text);
                    let mut v = self.v();
                    let st = &mut v.steps[i];
                    st.status = "done";
                    st.result = Some(shown);
                    st.result_chars = chars;
                    st.result_cut = cut;
                }
                Err(Fail::Cancelled) => {
                    {
                        let mut v = self.v();
                        v.steps[i].status = "pending";
                    }
                    self.finish("cancelled", None);
                    return;
                }
                Err(Fail::Err(e)) => {
                    {
                        let mut v = self.v();
                        v.steps[i].status = "failed";
                        v.steps[i].error = Some(e.clone());
                    }
                    self.finish("failed", Some(e));
                    return;
                }
            }
        }
        self.finish("done", None);
    }

    fn finish(&self, status: &'static str, error: Option<String>) {
        let mut v = self.v();
        v.status = status;
        v.error = error;
    }

    fn previous(&self, i: usize) -> String {
        if i == 0 {
            return String::new();
        }
        self.results[i - 1].clone().unwrap_or_default()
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

    async fn exec(&mut self, gen: &dyn Generator, i: usize) -> Result<String, Fail> {
        let step = self.recipe.steps[i].clone();
        match step {
            Step::Input { source: InputKind::Table, .. } => {
                let (_, name) = self.table_file().await?;
                Ok(format!("Spreadsheet: {name}"))
            }
            Step::Input { .. } => self.exec_input().await,
            // the text passes through; whether the next step runs is decided by `skipped`
            Step::If { .. } => Ok(self.previous(i)),
            Step::Sheet { question } => {
                let (bytes, name) = self.table_file().await?;
                self.guarded(gen.sheet(bytes, name, &question)).await
            }
            Step::Search { query } => {
                let prev = self.previous(i);
                let input = self.results[0].clone().unwrap_or_default();
                let Some(index) = self.env.index.clone() else {
                    return Err(Fail::Err(coded("err_recipe_no_index", &[], "Choose the document index to search.")));
                };
                let question = fill(&query, &input, &prev);
                let found = self.guarded(gen.search(&index, &question)).await?;
                if found.is_empty() {
                    return Err(Fail::Err(coded("err_recipe_no_hits", &[], "Nothing related to the question was found in the documents.")));
                }
                Ok(found)
            }
            Step::Ask { prompt, map, temperature } => {
                let prev = self.previous(i);
                let input = self.results[0].clone().unwrap_or_default();
                self.exec_ask(gen, i, &prompt, map, temperature, &input, &prev).await
            }
            Step::Translate { language } => {
                let prev = self.previous(i);
                let prompt = TRANSLATE_PROMPT.replace("{language}", &language);
                self.exec_ask(gen, i, &prompt, true, 0.1, "", &prev).await
            }
            Step::Save { name } => {
                let prev = self.previous(i);
                self.exec_save(i, &name, prev).await
            }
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
        let r = tokio::time::timeout(self.budget.call_timeout, gen.generate(prompt, temperature, self.budget.max_tokens, &self.cancel)).await;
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

    async fn exec_save(&mut self, i: usize, name: &str, text: String) -> Result<String, Fail> {
        let Some(dir) = self.env.out_dir.clone() else {
            return Err(Fail::Err(coded("err_recipe_no_folder", &[], "Choose the folder where the result will be saved.")));
        };
        let deny = self.env.deny.clone();
        let name_now = if self.env.stamp { super::stamped_name(name, &super::local_stamp()) } else { name.to_string() };
        let (name2, overwrite) = (name_now, self.env.overwrite);
        let t2 = text.clone();
        let path = tokio::task::spawn_blocking(move || write_result(&dir, &name2, &t2, overwrite, &deny))
            .await
            .map_err(|e| Fail::Err(coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}"))))?
            .map_err(Fail::Err)?;
        let shown = super::display_path(&path);
        let mut v = self.v();
        v.steps[i].detail = Some(shown.clone());
        v.saved = Some(shown);
        Ok(text)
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
