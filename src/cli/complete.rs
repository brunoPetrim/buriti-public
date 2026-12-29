//! Tab completion of the prompt (A19, item 12): a pure function from the line and the cursor to the candidates. It reads the command
//! registry (command names, options, the values of a few options) and a list of installed model names that the caller gives; it
//! never touches the network and never reads a file itself.
//!
//! * `buriti>` prompt (`Kind::Command`): the first word is a command name; after it, an option (`--json`, `--format` ...) when the word
//!   starts with `-`; the value of an option that has a short fixed list (`--format`, `--backend`); the sub-word of `config` and
//!   `engine`; a command name after `help`; an installed model name where the command takes a model (the first positional word of
//!   `run`, `chat`, `show`, `rm`, `quantize`).
//! * `>>>` prompt of a chat (`Kind::Chat`): only the slash commands (`/bye`, `/clear`, `/set ...`), and only when the line starts with
//!   `/`: ordinary text that is being sent to the model is never touched.
//! * A word that holds a quote or a backslash is left alone (no guessing about quoting).

use super::lineedit::planted_a19;
use super::registry;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// the `buriti>` prompt
    Command,
    /// the `>>>` prompt of a chat
    Chat,
    /// a question (yes/no) or anything else: no completion
    None,
}

pub struct CompleteCtx<'a> {
    pub kind: Kind,
    /// installed model names (a `.gguf` file name or `mlx/<id>`)
    pub models: &'a [String],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// the word being completed is `line[start..end]`
    pub start: usize,
    pub end: usize,
    /// every full word that fits, sorted, without duplicates
    pub candidates: Vec<String>,
    /// the longest text that all the candidates start with
    pub common: String,
}

impl Completion {
    fn none(start: usize, end: usize) -> Self {
        Completion { start, end, candidates: Vec::new(), common: String::new() }
    }
}

/// The commands whose first positional word is an installed model.
pub const MODEL_COMMANDS: &[&str] = &["run", "chat", "show", "rm", "quantize"];
/// `(command, first word)` lists.
const SUBWORDS: &[(&str, &[&str])] = &[("config", &["get", "set"]), ("engine", &["install", "status"]), ("lora", &["train", "list", "export", "use", "join", "delete", "toolcheck"])];
/// `(command, option, values)`; the option name has no dashes.
const FLAG_VALUES: &[(&str, &str, &[&str])] = &[
    ("pull", "format", &["gguf", "mlx", "safetensors"]),
    ("search", "format", &["gguf", "mlx", "safetensors"]),
    ("transcribe", "format", &["text", "json", "srt", "vtt"]),
    ("engine", "backend", &["cpu", "vulkan", "cuda"]),
    ("lora", "kind", &["jsonl", "csv", "text"]),
    ("lora", "mode", &["fast", "balanced", "quality"]),
    ("lora", "format", &["gguf", "peft"]),
    ("lora", "type", &["same", "Q8_0", "F16"]),
];
const SLASH: &[&str] = &["/bye", "/clear", "/exit", "/help", "/quit", "/set", "/show"];
const SLASH_SET: &[&str] = &["system", "temperature", "max_tokens"];

fn words_of(chars: &[char]) -> Vec<String> {
    let s: String = chars.iter().collect();
    s.split_whitespace().map(str::to_string).collect()
}

fn has_quote(s: &str) -> bool {
    s.contains(['"', '\'', '\\'])
}

/// The commands that can be typed at the prompt.
fn command_names() -> Vec<String> {
    registry::COMMANDS.iter().filter(|c| c.name != "serve" && c.name != "cli").map(|c| c.name.to_string()).collect()
}

/// The longest common beginning of the candidates (by characters).
pub fn common_prefix(c: &[String]) -> String {
    let Some(first) = c.first() else { return String::new() };
    if planted_a19(4) {
        return first.clone();
    }
    let mut n = first.chars().count();
    for s in &c[1..] {
        n = n.min(first.chars().zip(s.chars()).take_while(|(a, b)| a == b).count());
    }
    first.chars().take(n).collect()
}

fn finish(start: usize, end: usize, word: &str, pool: Vec<String>) -> Completion {
    let mut candidates: Vec<String> = if planted_a19(5) { pool } else { pool.into_iter().filter(|c| c.starts_with(word)).collect() };
    candidates.sort();
    candidates.dedup();
    let common = common_prefix(&candidates);
    Completion { start, end, candidates, common }
}

/// The completion for the word that ends at `cursor` (a character index into `line`).
pub fn complete(line: &[char], cursor: usize, cc: &CompleteCtx) -> Completion {
    let cursor = cursor.min(line.len());
    let mut start = cursor;
    while start > 0 && !line[start - 1].is_whitespace() {
        start -= 1;
    }
    let word: String = line[start..cursor].iter().collect();
    if has_quote(&word) {
        return Completion::none(start, cursor);
    }
    let before = words_of(&line[..start]);
    if before.iter().any(|w| has_quote(w)) {
        return Completion::none(start, cursor);
    }
    match cc.kind {
        Kind::None => Completion::none(start, cursor),
        Kind::Chat => {
            if before.is_empty() && word.starts_with('/') {
                finish(start, cursor, &word, SLASH.iter().map(|s| s.to_string()).collect())
            } else if before.len() == 1 && before[0] == "/set" {
                finish(start, cursor, &word, SLASH_SET.iter().map(|s| s.to_string()).collect())
            } else {
                Completion::none(start, cursor)
            }
        }
        Kind::Command => complete_command(start, cursor, &word, &before, cc),
    }
}

fn complete_command(start: usize, cursor: usize, word: &str, before: &[String], cc: &CompleteCtx) -> Completion {
    if before.is_empty() {
        return finish(start, cursor, word, command_names());
    }
    let name = if before[0] == "?" { "help" } else { before[0].as_str() };
    let Some(cmd) = registry::find(name) else { return Completion::none(start, cursor) };
    // an option
    if word.starts_with('-') {
        let mut pool: Vec<String> = cmd.flags.iter().chain(registry::GLOBAL_FLAGS.iter()).map(|f| format!("--{}", f.name)).collect();
        pool.dedup();
        return finish(start, cursor, word, pool);
    }
    // the value of the option just before
    if let Some(prev) = before.last().and_then(|p| p.strip_prefix("--")) {
        if !prev.contains('=') {
            if let Some(f) = registry::flag_spec(cmd, prev) {
                if !f.arg.is_empty() {
                    let values = FLAG_VALUES.iter().find(|(c, fl, _)| *c == cmd.name && *fl == prev).map(|(_, _, v)| *v).unwrap_or(&[]);
                    return finish(start, cursor, word, values.iter().map(|s| s.to_string()).collect());
                }
            }
        }
    }
    // the position among the words that are not options (a value of an option is skipped)
    let mut pos = 0usize;
    let mut i = 1;
    while i < before.len() {
        let w = &before[i];
        if let Some(n) = w.strip_prefix("--") {
            let takes = !n.contains('=') && registry::flag_spec(cmd, n).is_some_and(|f| !f.arg.is_empty());
            i += if takes { 2 } else { 1 };
        } else {
            pos += 1;
            i += 1;
        }
    }
    if pos == 0 {
        if cmd.name == "help" {
            return finish(start, cursor, word, command_names());
        }
        if cmd.name == "imatrix" {
            // the first word is a model, or list / delete
            let mut pool: Vec<String> = vec!["list".to_string(), "delete".to_string()];
            pool.extend(cc.models.iter().filter(|m| !m.contains(char::is_whitespace) && !has_quote(m)).cloned());
            return finish(start, cursor, word, pool);
        }
        if let Some((_, subs)) = SUBWORDS.iter().find(|(c, _)| *c == cmd.name) {
            return finish(start, cursor, word, subs.iter().map(|s| s.to_string()).collect());
        }
        if MODEL_COMMANDS.contains(&cmd.name) {
            let pool: Vec<String> = cc.models.iter().filter(|m| !m.contains(char::is_whitespace) && !has_quote(m)).cloned().collect();
            return finish(start, cursor, word, pool);
        }
    }
    Completion::none(start, cursor)
}
