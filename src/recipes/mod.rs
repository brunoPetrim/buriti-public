//! Recipes (A18-RECIPES-1): saved, fixed, step-by-step workflows that a person builds and runs from the screen.
//!
//! A recipe is an ORDERED LIST of steps and nothing else. Every kind of step is already inside the program: `input` (typed text, a
//! document or a spreadsheet the user picked with the app's own file browser), `ask` (one request to the model that is loaded,
//! with a prompt that can use `{input}` and `{previous}`), `translate` (an `ask` with a fixed prompt), `sheet` (a question about the
//! spreadsheet of the input, run by the query program of `src/sheets/`), `search` (passages of a document index the user built),
//! `if` (skips ONLY the next step when a plain test of the previous text is false) and `save` (a text file in a folder the user
//! chose). The third slice (A63-RECIPES) added a model per step (`models.rs`), pictures and recordings (`types.rs`: what each step takes and
//! gives; `tools.rs`: the engines behind `image`, `speak`, `transcribe`, `describe`, `find_photos` and `rank`) and the steps `for_each`, `join`
//! and `ask_person` (`each.rs`). There is no shell, no network, no code and no step chosen by the model: the order is the user's. A recipe holds no path
//! and no index id: files, folders and the index are chosen on this computer when it runs.
//!
//! A recipe is stored as plain JSON in `<data>/recipes/<id>.json` (`Store`); the user never sees the file, the screen builds it.
//! A stored recipe holds only steps: the text of a document is never in it (the type has no field for it and unknown fields are
//! refused). Example recipes ship as DATA (`builtin.json`), read-only; the screen copies one to make a user recipe.
//!
//! - `portable.rs`: import of a recipe from a file (untrusted text: checked, previewed, saved only when accepted).
//! - `schedule.rs`: runs a recipe on a timer while the program runs (no operating system scheduler; off by default).
//! - `runner.rs`: the step runner (state, cancel, resume, chunking of long texts). One model request at a time.
//! - `api.rs`: the HTTP routes (`/api/recipes*`, loopback owner only) and the real generator (the loaded engine).
//! - `tests.rs`: unit tests with a FAKE generator, planted bugs under `BURITI_PLANT_A18_RECIPES=<n>`.

pub mod api;
pub mod check;
pub mod each;
pub mod models;
pub mod portable;
pub mod runner;
pub mod schedule;
pub mod tools;
pub mod types;
#[cfg(test)]
mod a63_tests;
#[cfg(test)]
mod a26_tests;
#[cfg(test)]
mod http_tests;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::errcode::coded;

pub const VERSION: u32 = 1;
pub const MAX_STEPS: usize = 12;
pub const MAX_PROMPT_CHARS: usize = 4000;
pub const MAX_TITLE_CHARS: usize = 80;
pub const MAX_DESC_CHARS: usize = 400;
pub const MAX_LABEL_CHARS: usize = 120;
/// Longest phrase an `if` step looks for.
pub const MAX_TEST_CHARS: usize = 200;
pub const MAX_RECIPE_BYTES: u64 = 64 * 1024;
/// How many user recipes the folder may hold.
pub const MAX_RECIPES: usize = 200;
/// Longest file name a `save` step may write.
pub const MAX_FILENAME_CHARS: usize = 100;
/// The only kinds of file a recipe may write (plain text, pictures and recordings; never something that can be run). Which one goes with which
/// result is in `types.rs`.
pub const SAVE_EXTENSIONS: [&str; 8] = ["txt", "md", "csv", "json", "html", "png", "webp", "wav"];
/// The most files a `for_each` step goes over, and the number a new one starts with.
pub const MAX_EACH: u32 = 200;
pub const DEFAULT_EACH: u32 = 20;
/// The most photos a `find_photos` step gives, and the most lines a `rank` step keeps.
pub const MAX_PHOTOS: u32 = 50;
pub const MAX_TOP: u32 = 100;
/// The longest question a `find_photos` step sends to the photo search.
pub const MAX_PHOTO_QUERY: usize = 400;
/// An id that would clash with a route (`/api/recipes/run`).
const RESERVED_IDS: [&str; 6] = ["run", "new", "schedules", "import", "check", "models"];

/// Test hook: `BURITI_PLANT_A18_RECIPES=<n>` switches on planted bug number `n` (only in test builds).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A18_RECIPES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Planted bugs of the second slice: `BURITI_PLANT_A26_RECIPE=<n>` (only in test builds).
#[cfg(test)]
pub(crate) fn plant26(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A26_RECIPE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant26(_n: u32) -> bool {
    false
}

/// Planted bugs of the third slice: `BURITI_PLANT_A63_RECIPES=<n>` (only in test builds; the list is at the top of `a63_tests.rs`).
#[cfg(test)]
pub(crate) fn plant63(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A63_RECIPES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant63(_n: u32) -> bool {
    false
}

fn default_temp() -> f32 {
    0.2
}
fn default_speed() -> f32 {
    1.0
}
fn default_each() -> u32 {
    DEFAULT_EACH
}
fn default_photos() -> u32 {
    12
}
fn default_top() -> u32 {
    5
}
fn yes() -> bool {
    true
}

/// What the person may give to the first step when the recipe runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    Text,
    File,
    Any,
    /// A spreadsheet (CSV or XLSX) picked with the file browser; the `sheet` steps ask about it.
    Table,
    /// A picture (PNG or JPEG) picked with the file browser; the `describe` steps look at it.
    Image,
    /// A recording (WAV) picked with the file browser; the `transcribe` steps listen to it.
    Audio,
    /// A folder; the `for_each` step goes over the files that are directly in it.
    Folder,
}

/// The test of an `if` step, on the text the step receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IfTest {
    Contains,
    NotContains,
    LongerThan,
    ShorterThan,
}

/// Whether the step after an `if` runs. `contains` ignores upper and lower case; the lengths count characters and are strict.
pub fn test_passes(test: IfTest, phrase: &str, chars: u32, previous: &str) -> bool {
    let found = || {
        if plant26(2) {
            previous.contains(phrase)
        } else {
            previous.to_lowercase().contains(&phrase.to_lowercase())
        }
    };
    let n = previous.chars().count();
    let chars = chars as usize;
    match test {
        IfTest::Contains => found(),
        IfTest::NotContains => !found(),
        IfTest::LongerThan => n > chars || (plant26(11) && n == chars),
        IfTest::ShorterThan => n < chars,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    /// The text the recipe works on: typed, or read from a document picked with the file browser.
    Input {
        source: InputKind,
        #[serde(default)]
        label: String,
    },
    /// One request to the loaded model. With `map` the text of `{previous}` is cut into pieces that fit the context, the
    /// prompt runs once per piece and the answers are joined (joining loses coherence between the pieces).
    Ask {
        prompt: String,
        #[serde(default)]
        map: bool,
        #[serde(default = "default_temp")]
        temperature: f32,
        /// which chat model answers (`models.rs`)
        #[serde(default = "models::loaded", skip_serializing_if = "models::is_loaded")]
        model: String,
    },
    /// Translate the previous text into a language (the loaded chat model does it; part by part when the text is long).
    Translate {
        language: String,
        #[serde(default = "models::loaded", skip_serializing_if = "models::is_loaded")]
        model: String,
    },
    /// Run the NEXT step only when the test of the previous text is true; the text passes through unchanged either way.
    If {
        test: IfTest,
        #[serde(default)]
        text: String,
        #[serde(default)]
        chars: u32,
    },
    /// A question about the spreadsheet of the input (the model writes a query, the program runs it).
    Sheet {
        question: String,
        #[serde(default = "models::loaded", skip_serializing_if = "models::is_loaded")]
        model: String,
    },
    /// The passages of a document index (chosen when the recipe runs) for a question that can use `{input}` and `{previous}`.
    Search { query: String },
    /// Draw a picture from the text (an installed picture model; the chat model leaves the memory meanwhile).
    Image {
        prompt: String,
        /// "" = the first installed picture model, else a catalog id
        #[serde(default)]
        model: String,
    },
    /// Read the text aloud into a WAV file (an installed voice model).
    Speak {
        language: String,
        /// "" = the first voice of the model
        #[serde(default)]
        voice: String,
        #[serde(default = "default_speed")]
        speed: f32,
    },
    /// The text of a recording (the installed Whisper model).
    Transcribe {
        /// "" = found by the model, else a two-letter code
        #[serde(default)]
        language: String,
    },
    /// The answer of a chat model that sees pictures to an instruction about the picture.
    Describe {
        prompt: String,
        #[serde(default = "models::vision")]
        model: String,
    },
    /// Run the steps after this one, up to a `join` or to the end, once for every file.
    ForEach {
        what: types::FileKind,
        #[serde(default = "default_each")]
        limit: u32,
    },
    /// After a `for_each`: ends the repeated steps and puts the results of all files in one text. Elsewhere: the texts of the steps above in one text.
    Join {
        /// write the name of the file above each result
        #[serde(default = "yes")]
        titles: bool,
    },
    /// Stop, show the text and a question, and go on with the answer of the person.
    AskPerson {
        question: String,
        /// put the answer under the text (true) or let it take the place of the text
        #[serde(default)]
        keep: bool,
    },
    /// The pictures of the photo search that match a description.
    FindPhotos {
        query: String,
        #[serde(default = "default_photos")]
        limit: u32,
    },
    /// The lines of the text that answer a question best, the best first (an installed ranking model).
    Rank {
        query: String,
        #[serde(default = "default_top")]
        top: u32,
    },
    /// Write the previous text, picture or recording to a file in the folder the user chooses when the recipe runs. Passes it on.
    Save { name: String },
}

impl Step {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Step::Input { .. } => "input",
            Step::Ask { .. } => "ask",
            Step::Translate { .. } => "translate",
            Step::If { .. } => "if",
            Step::Sheet { .. } => "sheet",
            Step::Search { .. } => "search",
            Step::Save { .. } => "save",
            Step::Image { .. } => "image",
            Step::Speak { .. } => "speak",
            Step::Transcribe { .. } => "transcribe",
            Step::Describe { .. } => "describe",
            Step::ForEach { .. } => "for_each",
            Step::Join { .. } => "join",
            Step::AskPerson { .. } => "ask_person",
            Step::FindPhotos { .. } => "find_photos",
            Step::Rank { .. } => "rank",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub version: u32,
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    pub steps: Vec<Step>,
}

// ------------------------------------------------------------------------------------------------ validation

/// An id: `a-z`, `0-9`, `-` and `_`, 1 to 48 characters, starting with a letter or digit, not a reserved word. It becomes a file name.
pub fn valid_id(s: &str) -> bool {
    if s.is_empty() || s.len() > 48 || RESERVED_IDS.contains(&s) {
        return false;
    }
    let first = s.as_bytes()[0];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_' || (plant(7) && (b == b'.' || b == b'/' || b.is_ascii_uppercase())))
}

fn no_control(s: &str, allow_newlines: bool) -> bool {
    s.chars().all(|c| !c.is_control() || (allow_newlines && matches!(c, '\n' | '\r' | '\t')))
}

/// A language name for the translate step: letters, spaces, `-`, `(` and `)`, 2 to 40 characters.
pub fn valid_language(s: &str) -> bool {
    let n = s.chars().count();
    (2..=40).contains(&n) && s.trim() == s && s.chars().all(|c| c.is_alphabetic() || matches!(c, ' ' | '-' | '(' | ')'))
}

/// The name of a file a `save` step writes: one plain name, no folder part, no `..`, no drive or stream marker, no device name,
/// no hidden file, and only the extensions of `SAVE_EXTENSIONS`.
pub fn valid_filename(name: &str) -> bool {
    let n = name.chars().count();
    if n == 0 || n > MAX_FILENAME_CHARS || name == "." || name == ".." {
        return false;
    }
    if name.starts_with('.') || name.ends_with('.') || name.ends_with(' ') || name.starts_with(' ') {
        return false;
    }
    if !plant(3) && name.contains("..") {
        return false;
    }
    if name.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')) {
        return false;
    }
    let Some((stem, ext)) = name.rsplit_once('.') else { return false };
    if stem.is_empty() || !SAVE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) {
        return false;
    }
    // Windows device names are refused whatever the extension ("con.txt" is the console there)
    let dev = stem.split('.').next().unwrap_or("").trim_end().to_ascii_lowercase();
    let reserved = matches!(dev.as_str(), "con" | "prn" | "aux" | "nul")
        || ((dev.starts_with("com") || dev.starts_with("lpt")) && dev.len() == 4 && dev.as_bytes()[3].is_ascii_digit() && dev.as_bytes()[3] != b'0');
    !reserved
}

fn has_token(prompt: &str, tok: &str) -> bool {
    prompt.contains(tok)
}

pub fn validate(r: &Recipe) -> Result<(), String> {
    let bad = |why: &str| coded("err_recipe_invalid", &[why], format!("This recipe cannot be used: {why}."));
    if r.version != VERSION {
        return Err(bad("unknown version"));
    }
    if !valid_id(&r.id) {
        return Err(coded("err_recipe_id", &[], "A recipe id uses only lowercase letters, digits, - and _ (at most 48 characters)."));
    }
    let title = r.title.trim();
    if title.is_empty() || title.chars().count() > MAX_TITLE_CHARS || !no_control(title, false) {
        return Err(bad("the title is empty, too long or has control characters"));
    }
    if r.description.chars().count() > MAX_DESC_CHARS || !no_control(&r.description, true) {
        return Err(bad("the description is too long"));
    }
    if r.steps.len() < 2 || r.steps.len() > MAX_STEPS {
        return Err(bad(&format!("a recipe has 2 to {MAX_STEPS} steps")));
    }
    if !matches!(r.steps[0], Step::Input { .. }) {
        return Err(bad("the first step must take the input"));
    }
    let table = matches!(r.steps[0], Step::Input { source: InputKind::Table, .. });
    if table && !r.steps.iter().any(|s| matches!(s, Step::Sheet { .. })) {
        return Err(bad("a spreadsheet input needs a spreadsheet step"));
    }
    for (i, s) in r.steps.iter().enumerate() {
        match s {
            Step::Input { label, .. } => {
                if i != 0 {
                    return Err(bad("only the first step takes the input"));
                }
                if label.chars().count() > MAX_LABEL_CHARS || !no_control(label, false) {
                    return Err(bad("the input label is too long"));
                }
            }
            Step::Ask { prompt, map, temperature, .. } => {
                if prompt.trim().is_empty() || prompt.chars().count() > MAX_PROMPT_CHARS || !no_control(prompt, true) {
                    return Err(bad("the prompt of a model step is empty, too long or has control characters"));
                }
                let (prev, inp) = (has_token(prompt, "{previous}"), has_token(prompt, "{input}"));
                if !prev && !inp {
                    return Err(bad("the prompt of a model step must say where the text goes ({previous} or {input})"));
                }
                if *map && (!prev || inp) {
                    return Err(bad("a step that splits a long text must use {previous} and not {input}"));
                }
                if !temperature.is_finite() || *temperature < 0.0 || *temperature > 1.5 {
                    return Err(bad("the temperature must be between 0 and 1.5"));
                }
            }
            Step::Translate { language, .. } => {
                if !valid_language(language) {
                    return Err(bad("the language of the translate step is not valid"));
                }
            }
            Step::If { test, text, chars } => {
                if i + 1 >= r.steps.len() || matches!(r.steps[i + 1], Step::If { .. }) {
                    return Err(bad("a condition must be followed by a step that is not a condition"));
                }
                match test {
                    IfTest::Contains | IfTest::NotContains => {
                        if text.trim().is_empty() || text.chars().count() > MAX_TEST_CHARS || !no_control(text, false) {
                            return Err(bad("the words of a condition are empty, too long or have control characters"));
                        }
                    }
                    IfTest::LongerThan | IfTest::ShorterThan => {
                        if *chars == 0 || *chars as usize > runner::MAX_INPUT_CHARS {
                            return Err(bad("the length of a condition is out of range"));
                        }
                    }
                }
            }
            Step::Sheet { question, .. } => {
                if question.trim().is_empty() || question.chars().count() > crate::sheets::ask::MAX_QUESTION_CHARS || !no_control(question, true) {
                    return Err(bad("the question of a spreadsheet step is empty, too long or has control characters"));
                }
                if !table && !plant26(3) {
                    return Err(bad("a spreadsheet step needs a spreadsheet as the input"));
                }
            }
            Step::Search { query } => {
                if query.trim().is_empty() || query.chars().count() > MAX_PROMPT_CHARS || !no_control(query, true) {
                    return Err(bad("the question of a search step is empty, too long or has control characters"));
                }
            }
            Step::Save { name } => {
                if !valid_filename(name) {
                    return Err(bad_name(name));
                }
            }
            Step::Image { prompt, model } => {
                if prompt.trim().is_empty() || prompt.chars().count() > MAX_PROMPT_CHARS || !no_control(prompt, true) {
                    return Err(bad("the description of a picture step is empty, too long or has control characters"));
                }
                if !valid_code(model, 60) {
                    return Err(bad("the picture model of a step is not valid"));
                }
            }
            Step::Speak { language, voice, speed } => {
                if language.is_empty() || !valid_code(language, 20) || !valid_code(voice, 60) {
                    return Err(bad("the language or the voice of a speech step is not valid"));
                }
                if !speed.is_finite() || !(0.5..=2.0).contains(speed) {
                    return Err(bad("the speed of a speech step must be between 0.5 and 2"));
                }
            }
            Step::Transcribe { language } => {
                if !language.is_empty() && !(language.len() == 2 && language.bytes().all(|b| b.is_ascii_lowercase())) {
                    return Err(bad("the language of a transcription step is not valid"));
                }
            }
            Step::Describe { prompt, .. } => {
                if prompt.trim().is_empty() || prompt.chars().count() > MAX_PROMPT_CHARS || !no_control(prompt, true) {
                    return Err(bad("the instruction of a picture description step is empty, too long or has control characters"));
                }
            }
            Step::ForEach { limit, .. } => {
                if (*limit == 0 || *limit > MAX_EACH) && !plant63(21) {
                    return Err(bad(&format!("a recipe goes over 1 to {MAX_EACH} files")));
                }
            }
            Step::Join { .. } => {}
            Step::AskPerson { question, .. } => {
                if question.trim().is_empty() || question.chars().count() > MAX_DESC_CHARS || !no_control(question, true) {
                    return Err(bad("the question to the person is empty, too long or has control characters"));
                }
            }
            Step::FindPhotos { query, limit } => {
                if query.trim().is_empty() || query.chars().count() > MAX_PHOTO_QUERY || !no_control(query, true) || *limit == 0 || *limit > MAX_PHOTOS {
                    return Err(bad("the description or the number of photos of a photo search step is not valid"));
                }
            }
            Step::Rank { query, top } => {
                if query.trim().is_empty() || query.chars().count() > MAX_PROMPT_CHARS || !no_control(query, true) || *top == 0 || *top > MAX_TOP {
                    return Err(bad("the question or the number of results of a ranking step is not valid"));
                }
            }
        }
        if models::choice_of(s).is_some_and(|m| models::parse(m).is_none()) {
            return Err(bad("the model of a step is not valid"));
        }
    }
    types::flow(&r.steps).map_err(|why| bad(&why))?;
    Ok(())
}

/// A catalog id, a voice or a language code: letters, digits, `-`, `_` and `.`, never two dots in a row; empty is allowed.
fn valid_code(s: &str, max: usize) -> bool {
    s.len() <= max && !s.contains("..") && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn bad_name(name: &str) -> String {
    coded("err_recipe_filename", &[name], format!("'{name}' is not a usable file name (a plain name ending in .txt, .md, .csv, .json, .html, .png, .webp or .wav)."))
}

// ------------------------------------------------------------------------------------------------ the store

const BUILTIN_JSON: &str = include_str!("builtin.json");

/// The recipes that ship with the program (data, read-only).
pub fn builtin() -> &'static Vec<Recipe> {
    static B: std::sync::OnceLock<Vec<Recipe>> = std::sync::OnceLock::new();
    B.get_or_init(|| serde_json::from_str::<Vec<Recipe>>(BUILTIN_JSON).unwrap_or_default())
}

pub fn is_builtin(id: &str) -> bool {
    builtin().iter().any(|r| r.id == id)
}

pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(home: &Path) -> Store {
        Store { dir: home.join("recipes") }
    }

    fn file(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn read(&self, id: &str) -> Result<Recipe, String> {
        let p = self.file(id);
        let meta = std::fs::metadata(&p).map_err(|_| coded("err_recipe_not_found", &[id], format!("There is no recipe '{id}'.")))?;
        if meta.len() > MAX_RECIPE_BYTES {
            return Err(coded("err_recipe_invalid", &["the file is too large"], "This recipe cannot be used: the file is too large."));
        }
        let text = std::fs::read_to_string(&p).map_err(|e| coded("err_recipe_invalid", &[&e.to_string()], format!("This recipe cannot be used: {e}.")))?;
        let r: Recipe = serde_json::from_str(&text).map_err(|e| coded("err_recipe_invalid", &[&e.to_string()], format!("This recipe cannot be used: {e}.")))?;
        validate(&r)?;
        if r.id != id {
            return Err(coded("err_recipe_invalid", &["the id does not match the file"], "This recipe cannot be used: the id does not match the file."));
        }
        Ok(r)
    }

    /// `(recipe, is_builtin)`: a built-in one by id, else a user one.
    pub fn get(&self, id: &str) -> Result<(Recipe, bool), String> {
        if let Some(b) = builtin().iter().find(|r| r.id == id) {
            return Ok((b.clone(), true));
        }
        if !valid_id(id) {
            return Err(coded("err_recipe_id", &[], "A recipe id uses only lowercase letters, digits, - and _ (at most 48 characters)."));
        }
        self.read(id).map(|r| (r, false))
    }

    /// Built-in recipes first, then the user's by title. A file that does not validate is left out (never an error for the list).
    pub fn list(&self) -> Vec<(Recipe, bool)> {
        let mut out: Vec<(Recipe, bool)> = builtin().iter().cloned().map(|r| (r, true)).collect();
        let mut mine: Vec<Recipe> = vec![];
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten().take(MAX_RECIPES * 2) {
                let name = e.file_name().to_string_lossy().to_string();
                let Some(id) = name.strip_suffix(".json") else { continue };
                if !valid_id(id) || is_builtin(id) {
                    continue;
                }
                if let Ok(r) = self.read(id) {
                    mine.push(r);
                }
                if mine.len() >= MAX_RECIPES {
                    break;
                }
            }
        }
        mine.sort_by(|a, b| a.title.to_lowercase().cmp(&b.title.to_lowercase()).then_with(|| a.id.cmp(&b.id)));
        out.extend(mine.into_iter().map(|r| (r, false)));
        out
    }

    pub fn save(&self, r: &Recipe) -> Result<(), String> {
        validate(r)?;
        if is_builtin(&r.id) {
            return Err(coded("err_recipe_builtin", &[], "The ready-made recipes cannot be changed: make a copy and change the copy."));
        }
        let json = serde_json::to_string_pretty(r).map_err(|e| e.to_string())?;
        if json.len() as u64 > MAX_RECIPE_BYTES {
            return Err(coded("err_recipe_invalid", &["the recipe is too large"], "This recipe cannot be used: the recipe is too large."));
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}")))?;
        if !self.file(&r.id).exists() && self.list().iter().filter(|(_, b)| !*b).count() >= MAX_RECIPES {
            return Err(coded("err_recipe_limit", &[&MAX_RECIPES.to_string()], format!("There are already {MAX_RECIPES} recipes: delete one first.")));
        }
        crate::fsafe::write_atomic_with(&self.file(&r.id), json.as_bytes(), true).map_err(|e| coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}")))
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        if is_builtin(id) {
            return Err(coded("err_recipe_builtin", &[], "The ready-made recipes cannot be changed: make a copy and change the copy."));
        }
        if !valid_id(id) {
            return Err(coded("err_recipe_id", &[], "A recipe id uses only lowercase letters, digits, - and _ (at most 48 characters)."));
        }
        match std::fs::remove_file(self.file(id)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(coded("err_recipe_not_found", &[id], format!("There is no recipe '{id}'."))),
            Err(e) => Err(coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}"))),
        }
    }
}

// ------------------------------------------------------------------------------------------------ the name of the saved file

/// `summary.txt` becomes `summary_17122026_145335.txt` (the local day, month, year, then hour, minute and second of the save): two runs never
/// clash, and the files sort and are easy to find. The stem is shortened when the whole name would pass the limit of a file name.
pub fn stamped_name(name: &str, stamp: &str) -> String {
    if plant(12) {
        return name.to_string();
    }
    let (stem, ext) = match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    };
    let tail = format!("_{stamp}{ext}");
    let room = MAX_FILENAME_CHARS.saturating_sub(tail.chars().count());
    let stem: String = stem.chars().take(room).collect();
    format!("{stem}{tail}")
}

/// `DDMMYYYY_HHMMSS`.
pub fn format_stamp(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64) -> String {
    format!("{d:02}{mo:02}{y:04}_{h:02}{mi:02}{s:02}")
}

/// A Unix time (seconds) as UTC year, month, day, hour, minute, second (the fallback when the system has no local time call).
pub fn utc_parts(secs: i64) -> (i64, i64, i64, i64, i64, i64) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    (y, m, d, rem / 3600, rem % 3600 / 60, rem % 60)
}

/// The local time now (the computer's clock and time zone); UTC when the system call fails.
#[cfg(not(test))]
#[allow(dead_code)]
fn local_parts() -> (i64, i64, i64, i64, i64, i64) {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            millis: u16,
        }
        extern "system" {
            fn GetLocalTime(t: *mut SystemTime);
        }
        let mut t = SystemTime { year: 0, month: 0, day_of_week: 0, day: 0, hour: 0, minute: 0, second: 0, millis: 0 };
        // SAFETY: GetLocalTime only writes the structure it is given (the SYSTEMTIME layout of the Windows API).
        unsafe { GetLocalTime(&mut t) };
        if (1..=12).contains(&t.month) && (1..=31).contains(&t.day) {
            return (t.year as i64, t.month as i64, t.day as i64, t.hour as i64, t.minute as i64, t.second as i64);
        }
    }
    #[cfg(unix)]
    {
        use std::ffi::{c_char, c_int, c_long};
        #[repr(C)]
        struct Tm {
            sec: c_int,
            min: c_int,
            hour: c_int,
            mday: c_int,
            mon: c_int,
            year: c_int,
            wday: c_int,
            yday: c_int,
            isdst: c_int,
            gmtoff: c_long,
            zone: *const c_char,
        }
        extern "C" {
            fn localtime_r(t: *const c_long, out: *mut Tm) -> *mut Tm;
        }
        let secs = now as c_long;
        let mut tm = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, gmtoff: 0, zone: std::ptr::null() };
        // SAFETY: localtime_r is thread-safe and only writes `tm` (the `struct tm` layout of glibc and macOS).
        let r = unsafe { localtime_r(&secs, &mut tm) };
        if !r.is_null() && (0..12).contains(&tm.mon) && (1..=31).contains(&tm.mday) {
            return (tm.year as i64 + 1900, tm.mon as i64 + 1, tm.mday as i64, tm.hour as i64, tm.min as i64, tm.sec as i64);
        }
    }
    utc_parts(now)
}

#[cfg(not(test))]
pub fn local_stamp() -> String {
    let (y, mo, d, h, mi, s) = local_parts();
    format_stamp(y, mo, d, h, mi, s)
}

/// Seconds since local midnight (the daily schedules).
#[cfg(not(test))]
pub fn local_seconds_of_day() -> u32 {
    let (_, _, _, h, mi, s) = local_parts();
    (h * 3600 + mi * 60 + s).clamp(0, 86_399) as u32
}

#[cfg(test)]
pub fn local_seconds_of_day() -> u32 {
    12 * 3600
}

/// In the tests the stamp is a fixed one, so the names of the files can be checked.
#[cfg(test)]
pub fn local_stamp() -> String {
    "17122026_145335".to_string()
}

// ------------------------------------------------------------------------------------------------ showing the saved file

/// The path as a person reads it. The Windows file functions return the extended-length form (`\\?\C:\dir\file`); that prefix is dropped
/// (`\\?\UNC\server\share` becomes `\\server\share`). On other systems the path is unchanged.
pub fn display_path(p: &Path) -> String {
    let s = p.display().to_string();
    if plant(10) {
        return s;
    }
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{rest}");
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return rest.to_string();
    }
    s
}

/// Which file may be shown: the one the run wrote (the server knows it; the page never names a path), and it must still be there.
pub fn reveal_target(saved: Option<&str>) -> Result<String, String> {
    let no_file = || coded("err_recipe_no_file", &[], "The saved file was not found. Run the recipe again.");
    let Some(f) = saved else { return Err(no_file()) };
    let p = Path::new(f);
    if !p.is_absolute() || f.contains('\0') || f.contains('"') || (!plant(11) && !p.is_file()) {
        return Err(no_file());
    }
    Ok(f.to_string())
}

/// Shows `file` selected in the system's file manager. Nothing in the file is opened or run: Explorer with `/select,`, `open -R` on macOS, and on
/// other systems the folder that holds it (`xdg-open` on the folder).
#[cfg(not(test))]
pub fn reveal(file: &str) -> Result<(), String> {
    use std::process::Command;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        Command::new(crate::hardening::system_exe("explorer.exe")).raw_arg(format!("/select,\"{file}\"")).spawn().map(|_| ()).map_err(|e| e.to_string())
    }
    #[cfg(target_os = "macos")]
    {
        Command::new(crate::hardening::system_exe("open")).arg("-R").arg(file).spawn().map(|_| ()).map_err(|e| e.to_string())
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dir = Path::new(file).parent().ok_or_else(|| "the file has no folder".to_string())?;
        Command::new("xdg-open").arg(dir).spawn().map(|_| ()).map_err(|e| e.to_string())
    }
}

/// In the tests nothing is started: the call is recorded.
#[cfg(test)]
pub static REVEALED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
#[cfg(test)]
pub fn reveal(file: &str) -> Result<(), String> {
    REVEALED.lock().unwrap_or_else(|e| e.into_inner()).push(file.to_string());
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the save step

/// Where a `save` step writes: `name` inside `dir`, never anywhere else. `dir` must be an absolute existing folder and must not be
/// inside one of `deny` (Buriti's own data). A symbolic link in the place of the file is refused.
pub fn save_target(dir: &Path, name: &str, deny: &[PathBuf]) -> Result<PathBuf, String> {
    if !valid_filename(name) {
        return Err(bad_name(name));
    }
    let bad_folder = || coded("err_recipe_folder", &[], "Choose an existing folder for the result.");
    crate::fsafe::local_abs_path(dir)?; // NET-07
    if !dir.is_absolute() || dir.to_string_lossy().contains('\0') {
        return Err(bad_folder());
    }
    let real = dir.canonicalize().map_err(|_| bad_folder())?;
    if !real.is_dir() {
        return Err(bad_folder());
    }
    if deny.iter().any(|d| real.starts_with(d)) {
        return Err(coded("err_recipe_folder", &[], "Choose an existing folder for the result."));
    }
    let target = real.join(name);
    if target.parent() != Some(real.as_path()) {
        return Err(bad_name(name));
    }
    if let Ok(m) = std::fs::symlink_metadata(&target) {
        if m.file_type().is_symlink() || m.is_dir() {
            return Err(bad_name(name));
        }
    }
    Ok(target)
}
