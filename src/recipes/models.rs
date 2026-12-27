//! A model per step (A63-RECIPES-1). The field `model` of the steps that ask a chat model (`ask`, `translate`, `sheet`, `describe`) is one of
//!   `loaded`            the model that is loaded when the recipe starts (the default)
//!   `model:<name>`      an installed model by its name (`name.gguf` or `mlx/<id>`)
//!   `can:<capability>`  the best INSTALLED model that has the capability: `vision`, `code`, `reasoning`, `languages`
//!
//! `choose` decides BEFORE the run, for every step, which model will answer. A model that is not installed, or that does not fit in this
//! computer, is replaced by the loaded one with a visible warning; nothing is ever downloaded. `loads` walks the recipe the way the runner
//! does and counts how many times a heavy model will be loaded (`runner.rs` counts the real ones; a test compares both).
//!
//! Everything here is pure (the machine and the folders are read by `check.rs`), so the tests need no model.

use serde::Serialize;

use super::{plant63, types, Step};
use crate::errcode::coded;

pub const LOADED: &str = "loaded";
/// Longest `model` field.
pub const MAX_MODEL_CHARS: usize = 200;
pub const CAPS: [&str; 4] = ["vision", "code", "reasoning", "languages"];

pub fn loaded() -> String {
    LOADED.to_string()
}
pub fn is_loaded(s: &String) -> bool {
    s == LOADED
}
pub fn vision() -> String {
    "can:vision".to_string()
}

#[derive(Clone, Debug, PartialEq)]
pub enum Choice<'a> {
    Loaded,
    Named(&'a str),
    Can(&'a str),
}

/// The meaning of a `model` field; `None` = not a valid one. A name is a plain file name or `mlx/<folder>`: never a path.
pub fn parse(s: &str) -> Option<Choice<'_>> {
    if s == LOADED {
        return Some(Choice::Loaded);
    }
    if s.chars().count() > MAX_MODEL_CHARS || s.chars().any(char::is_control) {
        return None;
    }
    if let Some(c) = s.strip_prefix("can:") {
        return CAPS.contains(&c).then_some(Choice::Can(c));
    }
    let name = s.strip_prefix("model:")?;
    let plain = name.strip_prefix("mlx/").unwrap_or(name);
    let ok = !plain.trim().is_empty() && plain.trim() == plain && (plant63(1) || (!plain.contains("..") && !plain.contains(['/', '\\', ':'])));
    ok.then_some(Choice::Named(name))
}

/// The `model` field of a step that asks a chat model.
pub fn choice_of(step: &Step) -> Option<&str> {
    match step {
        Step::Ask { model, .. } | Step::Translate { model, .. } | Step::Sheet { model, .. } | Step::Describe { model, .. } => Some(model),
        _ => None,
    }
}

/// An installed chat model, as the choice sees it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Have {
    /// the name the engine is asked with
    pub name: String,
    /// the catalog id ("" = a file that is not in the catalog)
    pub id: String,
    pub title: String,
    pub license: String,
    pub size_mb: u64,
    pub vision: bool,
    /// reads documents only (OCR): it does not describe a picture
    pub ocr: bool,
    pub code: bool,
    pub reasoning: bool,
    /// languages the catalog states (0 = not stated)
    pub languages: u32,
    /// made for translation, for completion or for sound only: never chosen by a capability
    pub special: bool,
    /// "fits", "tight", "no_fit" or "unknown"
    pub verdict: &'static str,
}

fn has(h: &Have, cap: &str) -> bool {
    match cap {
        "vision" => h.vision && !h.ocr,
        "code" => h.code,
        "reasoning" => h.reasoning,
        "languages" => h.languages >= 10,
        _ => false,
    }
}

/// The best installed model for a capability: one that fits before one that is tight, then the larger one (the only measure of quality the
/// catalog has), then the loaded one, then by name. One that does not fit is never chosen.
pub fn best<'a>(cap: &str, have: &'a [Have], loaded: Option<&str>) -> Option<&'a Have> {
    let rank = |h: &Have| match h.verdict {
        "fits" => 2,
        "no_fit" => 0,
        _ => 1,
    };
    let mut c: Vec<&Have> = have.iter().filter(|h| !h.special && has(h, cap) && (rank(h) > 0 || plant63(2))).collect();
    c.sort_by(|a, b| {
        let l = |h: &Have| loaded == Some(h.name.as_str());
        rank(b).cmp(&rank(a)).then(b.size_mb.cmp(&a.size_mb)).then(l(b).cmp(&l(a))).then(a.name.cmp(&b.name))
    });
    c.first().copied()
}

/// What one step will use: a chat model, or the model of a tool (pictures, voice, transcription, photo search, ranking).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Use {
    /// position of the step (0 = the input)
    pub step: usize,
    /// "chat", "image", "speech", "transcribe", "photos" or "rank"
    pub role: &'static str,
    pub name: String,
    pub id: String,
    pub title: String,
    pub license: String,
    pub size_mb: u64,
    pub verdict: &'static str,
    /// the model that was asked for is not here: this one takes its place
    pub fallback: bool,
    /// the answer of this step may think first
    #[serde(skip)]
    pub think: bool,
}

/// The chat model of every step that asks one, and the warnings. `loaded` is the model in use now (it is in `have` when it is installed).
pub fn choose(steps: &[Step], have: &[Have], loaded: Option<&str>) -> (Vec<Use>, Vec<String>) {
    let (mut out, mut warn) = (vec![], vec![]);
    let current = have.iter().find(|h| Some(h.name.as_str()) == loaded);
    for (i, s) in steps.iter().enumerate() {
        let Some(field) = choice_of(s) else { continue };
        let n = (i + 1).to_string();
        let mut think = false;
        let mut say = |w: String| {
            if !plant63(3) {
                warn.push(w);
            }
        };
        let (got, fallback) = match parse(field) {
            None | Some(Choice::Loaded) => (current, false),
            Some(Choice::Named(name)) => match have.iter().find(|h| h.name == name) {
                Some(h) if h.verdict == "no_fit" && loaded != Some(name) => {
                    say(coded("err_recipe_model_nofit", &[&n, name], format!("Step {n}: the model {name} does not fit in the memory of this computer. The loaded model takes its place.")));
                    (current, true)
                }
                Some(h) => (Some(h), false),
                None => {
                    say(coded("err_recipe_model_missing", &[&n, name], format!("Step {n}: the model {name} is not installed on this computer. The loaded model takes its place.")));
                    (current, true)
                }
            },
            Some(Choice::Can(cap)) => match best(cap, have, loaded) {
                Some(h) => {
                    think = cap == "reasoning";
                    (Some(h), false)
                }
                None => {
                    say(coded("err_recipe_no_capability", &[&n], format!("Step {n}: no installed model that fits has the ability this step asks for. The loaded model takes its place.")));
                    (current, true)
                }
            },
        };
        out.push(match got {
            Some(h) => Use { step: i, role: "chat", name: h.name.clone(), id: h.id.clone(), title: h.title.clone(), license: h.license.clone(), size_mb: h.size_mb, verdict: h.verdict, fallback, think },
            // the loaded model is not a file of the models folder: only its name is known
            None => Use { step: i, role: "chat", name: loaded.unwrap_or("").to_string(), title: loaded.unwrap_or("").to_string(), verdict: "unknown", fallback, ..Use::default() },
        });
    }
    (out, warn)
}

/// The sizes (MB) of the heavy models the run will load, in order, with the repeated steps counted `files` times. The first chat model is
/// already in memory; the last load puts the model of the person back. The length is the number of swaps the screen shows.
pub fn loads(steps: &[Step], uses: &[Use], loaded: Option<&str>, loaded_mb: u64, files: usize) -> Vec<u64> {
    let mut out = vec![];
    let mut held: Option<&str> = loaded;
    for i in order(steps, files) {
        let mine = uses.iter().find(|u| u.step == i);
        if matches!(steps[i], Step::Image { .. }) {
            // the chat model leaves the memory: one heavy model at a time
            out.push(mine.map(|u| u.size_mb).unwrap_or(0));
            held = None;
        } else if let Some(u) = mine.filter(|u| u.role == "chat" && !u.name.is_empty()) {
            if held != Some(u.name.as_str()) {
                out.push(u.size_mb);
                held = Some(u.name.as_str());
            }
        }
    }
    if loaded.is_some() && held != loaded {
        out.push(loaded_mb);
    }
    out
}

/// The steps in the order they run when the loop goes over `files` files (conditions are taken as true: the count is the most that can happen).
fn order(steps: &[Step], files: usize) -> Vec<usize> {
    match types::loop_of(steps) {
        None => (0..steps.len()).collect(),
        Some((at, end)) => {
            let mut v: Vec<usize> = (0..=at).collect();
            for _ in 0..files.max(1) {
                v.extend(at + 1..end);
            }
            v.extend(end..steps.len());
            v
        }
    }
}

/// How long loading `mb` takes, as a range in seconds. NOT measured: it takes a disk between 80 MB/s (an old hard disk) and 500 MB/s (a SATA
/// SSD); the screen says it is a rough estimate.
pub fn load_seconds(mb: u64) -> (u64, u64) {
    (mb.div_ceil(500), mb.div_ceil(80))
}
