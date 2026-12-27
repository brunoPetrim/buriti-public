//! Import of a recipe from a file (A26-RECIPE). The text is UNTRUSTED: it is size limited, parsed strictly (unknown fields and unknown kinds
//! of step are refused), validated by the same rules as a recipe made on the screen, checked for invisible characters that would make the
//! preview show something else than what the model receives, and given a NEW id (an import never replaces a recipe). Nothing is written
//! here: the screen shows a preview and saves with the normal `PUT` only when the person accepts. A recipe holds no path and no index id.
//!
//! Format: `{"format":"buriti-recipe","version":1,"recipe":{"version":1,"title":..,"description":..,"steps":[..]}}`.

use serde::Deserialize;
use serde_json::{Map, Value};

use super::{is_builtin, plant26, valid_id, validate, Recipe, Step, MAX_RECIPE_BYTES};
use crate::errcode::coded;

pub const FORMAT: &str = "buriti-recipe";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    format: String,
    version: u32,
    recipe: Map<String, Value>,
}

/// Characters that change or hide what is shown: text direction controls, zero width space, word joiner, byte order mark, tag characters.
/// The zero width joiner and non-joiner stay (Persian, Indic scripts and emoji need them).
fn hidden(c: char) -> bool {
    matches!(c, '\u{200B}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{2069}' | '\u{FEFF}' | '\u{E0000}'..='\u{E007F}')
}

fn texts(r: &Recipe) -> Vec<&str> {
    let mut out = vec![r.title.as_str(), r.description.as_str()];
    for s in &r.steps {
        match s {
            Step::Input { label, .. } => out.push(label),
            Step::Ask { prompt, model, .. } | Step::Describe { prompt, model } | Step::Image { prompt, model } => out.extend([prompt.as_str(), model.as_str()]),
            Step::Translate { language, model } => out.extend([language.as_str(), model.as_str()]),
            Step::If { text, .. } => out.push(text),
            Step::Sheet { question, model } => out.extend([question.as_str(), model.as_str()]),
            Step::Search { query } | Step::FindPhotos { query, .. } | Step::Rank { query, .. } => out.push(query),
            Step::Speak { language, voice, .. } => out.extend([language.as_str(), voice.as_str()]),
            Step::Transcribe { language } => out.push(language),
            Step::AskPerson { question, .. } => out.push(question),
            Step::ForEach { .. } | Step::Join { .. } => {}
            Step::Save { name } => out.push(name),
        }
    }
    out
}

/// An id from the title that is not in `taken` and not a ready-made or reserved one.
pub fn free_id(title: &str, taken: &[String]) -> String {
    let mut base = String::new();
    for c in title.chars() {
        if c.is_ascii_alphanumeric() {
            base.push(c.to_ascii_lowercase());
        } else if !base.is_empty() && !base.ends_with('-') {
            base.push('-');
        }
        if base.len() >= 40 {
            break;
        }
    }
    let base = base.trim_end_matches('-').to_string();
    let base = if valid_id(&base) { base } else { "recipe".to_string() };
    let used = |id: &str| taken.iter().any(|t| t == id) || is_builtin(id);
    let mut id = base.clone();
    let mut n = 2;
    while used(&id) && !plant26(5) {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

pub fn import(text: &str, taken: &[String]) -> Result<Recipe, String> {
    let bad = |why: &str| coded("err_recipe_import", &[why], format!("This file cannot be imported: {why}."));
    if text.len() as u64 > MAX_RECIPE_BYTES {
        return Err(bad("the file is too large"));
    }
    let env: Envelope = serde_json::from_str(text.trim_start_matches('\u{FEFF}')).map_err(|_| bad("it is not an exported Buriti recipe"))?;
    if env.format != FORMAT || env.version != 1 {
        return Err(bad("it is not an exported Buriti recipe"));
    }
    let mut map = env.recipe;
    map.insert("id".to_string(), Value::String("imported".to_string()));
    let mut r: Recipe = serde_json::from_value(Value::Object(map)).map_err(|e| bad(&e.to_string()))?;
    validate(&r)?;
    if !plant26(4) && texts(&r).iter().any(|t| t.chars().any(hidden)) {
        return Err(bad("it has invisible characters that hide what it says"));
    }
    r.id = free_id(&r.title, taken);
    Ok(r)
}
