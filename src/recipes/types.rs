//! What each step takes and gives (A63-RECIPES-2). A recipe is still a plain list, so the check is one walk from the first step to the last:
//! every step declares the kind of value it works on, and a step that cannot work on what the step before it gives is refused when the recipe
//! is saved, imported and run (the editor offers only the steps that fit, `web/recipes-steps.js` holds the same table).
//!
//! A picture or a recording is NEVER held in memory between two steps: a step writes a file in the work folder of the run and passes the
//! reference (`Value::Media`); an input picture or recording is used where it is.

use std::path::PathBuf;

use super::{plant63, InputKind, Step};

/// The kinds of value that go from one step to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    Image,
    Audio,
    /// the spreadsheet of the input; a text step sees its name
    Table,
    /// the files of a folder
    Files,
    /// a list of pictures (the photo search)
    Photos,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::Image => "image",
            Kind::Audio => "audio",
            Kind::Table => "table",
            Kind::Files => "files",
            Kind::Photos => "photos",
        }
    }
}

/// What a step gave.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Text(String),
    /// one picture (`Kind::Image`) or one recording (`Kind::Audio`): the reference to the file, never its bytes
    Media { kind: Kind, path: PathBuf },
    Files(Vec<PathBuf>),
}

fn file_name(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

impl Value {
    /// The value as text: the text itself, the name of a media file, the names of a list (one per line).
    pub fn text(&self) -> String {
        match self {
            Value::Text(t) => t.clone(),
            Value::Media { path, .. } => file_name(path),
            Value::Files(f) => f.iter().map(|p| file_name(p)).collect::<Vec<_>>().join("\n"),
        }
    }
}

/// Extensions of a saved text, picture and recording.
pub const TEXT_EXT: [&str; 5] = ["txt", "md", "csv", "json", "html"];
pub const IMAGE_EXT: [&str; 2] = ["png", "webp"];
pub const AUDIO_EXT: [&str; 1] = ["wav"];

pub fn ext_of(name: &str) -> String {
    name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default()
}

/// The input kind as the kind of value it gives.
pub fn input_gives(k: InputKind) -> Kind {
    match k {
        InputKind::Text | InputKind::File | InputKind::Any => Kind::Text,
        InputKind::Table => Kind::Table,
        InputKind::Image => Kind::Image,
        InputKind::Audio => Kind::Audio,
        InputKind::Folder => Kind::Files,
    }
}

/// A step that works on text also takes the spreadsheet of the input (its name).
fn textual(k: Kind) -> bool {
    matches!(k, Kind::Text | Kind::Table)
}

/// Can `step` work on a value of kind `prev`?
pub fn takes(step: &Step, prev: Kind) -> bool {
    if plant63(20) {
        return true;
    }
    match step {
        Step::Input { .. } => false,
        Step::Describe { .. } => prev == Kind::Image,
        Step::Transcribe { .. } => prev == Kind::Audio,
        Step::ForEach { what, .. } => match prev {
            Kind::Files => true,
            Kind::Photos => *what == FileKind::Image,
            _ => false,
        },
        Step::Save { name } => {
            let e = ext_of(name);
            match prev {
                Kind::Image => IMAGE_EXT.contains(&e.as_str()),
                Kind::Audio => AUDIO_EXT.contains(&e.as_str()),
                // a folder is not a result; a list of photos is saved as their names
                Kind::Files => false,
                _ => TEXT_EXT.contains(&e.as_str()),
            }
        }
        _ => textual(prev),
    }
}

/// What `step` gives when it works on `prev`.
pub fn gives(step: &Step, prev: Kind) -> Kind {
    match step {
        Step::Input { source, .. } => input_gives(*source),
        Step::If { .. } | Step::Save { .. } => prev,
        Step::Image { .. } => Kind::Image,
        Step::Speak { .. } => Kind::Audio,
        Step::FindPhotos { .. } => Kind::Photos,
        Step::ForEach { what, .. } => match what {
            FileKind::Text => Kind::Text,
            FileKind::Image => Kind::Image,
            FileKind::Audio => Kind::Audio,
        },
        _ => Kind::Text,
    }
}

/// Which files of the folder a `for_each` step takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Text,
    Image,
    Audio,
}

/// The template of a step that may use `{input}` and `{previous}`.
fn template(s: &Step) -> Option<&str> {
    match s {
        Step::Ask { prompt, .. } | Step::Image { prompt, .. } => Some(prompt),
        Step::Search { query } | Step::FindPhotos { query, .. } | Step::Rank { query, .. } => Some(query),
        _ => None,
    }
}

/// Where the loop of the recipe is: the `for_each` step and the step where the repeated part ends (the `join`, or the number of steps).
pub fn loop_of(steps: &[Step]) -> Option<(usize, usize)> {
    let at = steps.iter().position(|s| matches!(s, Step::ForEach { .. }))?;
    let end = steps[at..].iter().position(|s| matches!(s, Step::Join { .. })).map(|k| at + k).unwrap_or(steps.len());
    Some((at, end))
}

/// The kind of value each step gives, or why the steps do not fit together (English, for the refusal of the server).
pub fn flow(steps: &[Step]) -> Result<Vec<Kind>, String> {
    let mut out: Vec<Kind> = Vec::with_capacity(steps.len());
    let lp = loop_of(steps);
    for (i, s) in steps.iter().enumerate() {
        let n = i + 1;
        let Some(&prev) = out.last() else {
            out.push(gives(s, Kind::Text));
            continue;
        };
        if !takes(s, prev) {
            return Err(format!("step {n} ({}) cannot work on what the step before it gives ({})", s.kind_name(), prev.name()));
        }
        if !textual(out[0]) && template(s).is_some_and(|t| t.contains("{input}")) {
            return Err(format!("step {n} uses {{input}}, but the input of this recipe is not a text"));
        }
        if matches!(steps[i - 1], Step::If { .. }) {
            // a step that is left out passes on what it received: it must give the same kind, and it must not open or close a loop
            if matches!(s, Step::ForEach { .. } | Step::Join { .. }) || (gives(s, prev) != prev && !(textual(prev) && gives(s, prev) == Kind::Text)) {
                return Err(format!("step {n} comes after a condition, so it must be a step that gives back the same kind of result it takes"));
            }
        }
        if let Some((at, end)) = lp {
            if i != at && matches!(s, Step::ForEach { .. }) {
                return Err("a recipe repeats its steps for each file only once".to_string());
            }
            if i > at && i < end && matches!(s, Step::AskPerson { .. }) {
                return Err("a question to the person cannot be among the steps that are repeated for each file".to_string());
            }
        }
        out.push(gives(s, prev));
    }
    if lp.is_some_and(|(at, _)| at + 1 >= steps.len()) {
        return Err("the step that repeats for each file needs at least one step after it".to_string());
    }
    Ok(out)
}
