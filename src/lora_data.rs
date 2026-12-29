//! Training data for the LoRA trainer (A24-LORAP1): pure parsers that turn what the person brings (a JSONL of conversations, a CSV of
//! prompt and answer, plain text, a folder of `.txt` files, or the saved chats) into a list of conversations, with the warnings the
//! screen shows, the caps that keep the computer safe, duplicate detection and the deterministic split into training and validation.
//!
//! Nothing here touches the network, the model or a tokenizer: the chat template of the chosen model (its own, through the engine's
//! tokenizer) and the assistant-only loss mask are applied later by the trainer (`native/lora_train.rs`), which is the only code that
//! knows the model. The estimate of tokens here is `characters / 4` and is called an estimate everywhere it is shown.
//!
//! Formats:
//! - JSONL: one JSON object per line, either `{"messages": [{"role", "content"}, ...]}` or `{"prompt", "completion"}` (also the aliases
//!   `instruction`/`question` and `response`/`answer`/`output`). Roles: `system`, `user`, `assistant` (and the common `human`, `gpt`,
//!   `bot`, `model`). A line that is not valid, or has an unknown role, is skipped and counted.
//! - JSONL with tools (a44, `lora_tools.rs`): OpenAI `{"messages": [.., {"role":"assistant","tool_calls":[..]}, {"role":"tool",..}], "tools": [..]}` or the
//!   Hermes / ShareGPT shape `{"conversations": [{"from","value"}], "tools": ".."}`. Kept in a model-independent form; the trainer writes the text with the
//!   tool-prompt renderer of the engine for the family of the chosen model. A line that cannot be used is skipped and counted in the `bad_tool_rows` warning.
//! - CSV: two columns, prompt then answer. The delimiter (comma, semicolon or tab) is read from the first line; quotes and quoted
//!   line breaks follow RFC 4180. A first row of known header words is a header (columns picked by name); otherwise the first two
//!   columns are used and the first row is data.
//! - Text: split into chunks at paragraph ends; each chunk is one continuation example (the beginning is the prompt, the rest is
//!   the answer the model learns to write).
//! - Folder: the `.txt` files of one folder, read in name order and handled as text.
//! - Chats: the saved conversations (only their text; attachments are not read).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Largest text accepted from a file (bytes).
pub const MAX_DATA_BYTES: usize = 24 << 20;
/// Most examples kept (the rest is dropped with a warning).
pub const MAX_EXAMPLES: usize = 20_000;
/// Longest content of one message (characters); longer ones are cut with a warning.
pub const MAX_ITEM_CHARS: usize = 16_000;
/// A set smaller than this still trains, with a warning.
pub const MIN_GOOD_EXAMPLES: usize = 50;
/// Target size of a chunk of plain text (characters).
pub const CHUNK_CHARS: usize = 1500;
/// The instruction that precedes the beginning of a text chunk (the text examples teach continuation).
pub const CONTINUE_PROMPT: &str = "Continue the text.";
/// Files read from a folder.
pub const MAX_FOLDER_FILES: usize = 500;

/// A planted bug of this module (`BURITI_PLANT_A24_LORAP1=<n>`, only in test builds).
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A24_LORAP1").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// A planted bug of "keep the best epoch" (`BURITI_PLANT_A70_TRAIN=<n>`, only in test builds): 1 the LAST state is exported, 2 the best epoch is not
/// saved in the checkpoint, 3 the early stop never stops, 4 every later epoch replaces the best one, 5 an epoch end left without a validation by a
/// pause is not validated on resume, 6 the child process does not send which epoch was kept, 7 the status hides the kept epoch.
pub fn a70_plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A70_TRAIN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Msg {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Example {
    pub msgs: Vec<Msg>,
}

impl Example {
    /// The question of the example: the text of its last user message ("" when none).
    pub fn prompt(&self) -> String {
        self.msgs.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default()
    }
    /// The answer: the text of its last assistant message.
    pub fn answer(&self) -> String {
        self.msgs.iter().rev().find(|m| m.role == "assistant").map(|m| crate::lora_tools::display_text(&m.content)).unwrap_or_default()
    }
    /// The size in tokens, estimated at one token per four characters plus a few for the markers of each message.
    pub fn approx_tokens(&self) -> usize {
        self.msgs.iter().map(|m| m.content.chars().count() / 4 + 6).sum::<usize>() + 4
    }
}

/// A notice for the screen: `code` is stable, `text_key` is the interface text, `vars` fill its `{placeholders}`.
#[derive(Clone, Debug, PartialEq)]
pub struct Warning {
    pub code: &'static str,
    pub text_key: &'static str,
    pub vars: Value,
}

impl Warning {
    fn new(code: &'static str, text_key: &'static str, vars: Value) -> Warning {
        Warning { code, text_key, vars }
    }
    pub fn to_json(&self) -> Value {
        json!({ "code": self.code, "text_key": self.text_key, "vars": self.vars })
    }
}

/// An error of the data (a whole file that cannot be used). `code` is an `err_*` key.
#[derive(Clone, Debug, PartialEq)]
pub struct DataError {
    pub code: &'static str,
    pub args: Vec<String>,
    pub en: String,
}

fn derr(code: &'static str, args: Vec<String>, en: impl Into<String>) -> DataError {
    DataError { code, args, en: en.into() }
}

#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub max_bytes: usize,
    pub max_examples: usize,
    pub max_item_chars: usize,
}

impl Default for Caps {
    fn default() -> Caps {
        Caps { max_bytes: MAX_DATA_BYTES, max_examples: MAX_EXAMPLES, max_item_chars: MAX_ITEM_CHARS }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Parsed {
    pub examples: Vec<Example>,
    pub warnings: Vec<Warning>,
    /// total characters of the kept examples
    pub chars: usize,
}

/// Counters of what was skipped while reading, turned into warnings at the end.
#[derive(Default)]
struct Stats {
    empty_answers: usize,
    truncated: usize,
    bad_rows: usize,
    first_bad: Option<usize>,
    bad_roles: usize,
    /// function-calling lines that were not used (a44): how many, the first row, and how many for each reason (`lora_tools::Skip::index`)
    tool_rows: usize,
    tool_first: Option<usize>,
    tool_reasons: [usize; 5],
}

impl Stats {
    fn tool_skip(&mut self, row: usize, why: crate::lora_tools::Skip) {
        self.tool_rows += 1;
        self.tool_first.get_or_insert(row);
        self.tool_reasons[why.index()] += 1;
    }
    fn bad(&mut self, row: usize) {
        self.bad_rows += 1;
        self.first_bad.get_or_insert(row);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------------------------------------------------

/// Reads `text` as `kind` (`jsonl`, `csv` or `text`). `chats` and folders have their own entry points.
pub fn parse(kind: &str, text: &str, caps: &Caps) -> Result<Parsed, DataError> {
    if text.len() > caps.max_bytes {
        let mb = (caps.max_bytes >> 20).to_string();
        return Err(derr("err_lora_data_big", vec![mb.clone()], format!("The file is larger than {mb} MB; use a smaller one.")));
    }
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut st = Stats::default();
    let raw = match kind {
        "jsonl" => parse_jsonl(text, caps, &mut st),
        "csv" => parse_csv(text, caps, &mut st),
        "text" => text_examples(text, CHUNK_CHARS),
        other => return Err(derr("err_lora_data_kind", vec![other.to_string()], format!("Unknown kind of data: {other}."))),
    };
    finish(raw, caps, st)
}

/// The text of the `.txt` files of `dir` (not recursive, name order), joined by blank lines, to be read as `text`.
pub fn read_folder_text(dir: &std::path::Path, max_bytes: usize) -> Result<String, DataError> {
    let rd = std::fs::read_dir(dir).map_err(|e| derr("err_lora_data_folder", vec![e.to_string()], format!("The folder could not be read: {e}")))?;
    let mut names: Vec<std::path::PathBuf> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("txt")))
        .collect();
    names.sort();
    names.truncate(MAX_FOLDER_FILES);
    if names.is_empty() {
        return Err(derr("err_lora_data_folder_empty", vec![], "The folder has no .txt files."));
    }
    let mut out = String::new();
    for p in names {
        let bytes = std::fs::read(&p).map_err(|e| derr("err_lora_data_folder", vec![e.to_string()], format!("The folder could not be read: {e}")))?;
        if out.len() + bytes.len() > max_bytes {
            let mb = (max_bytes >> 20).to_string();
            return Err(derr("err_lora_data_big", vec![mb.clone()], format!("The file is larger than {mb} MB; use a smaller one.")));
        }
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(String::from_utf8_lossy(&bytes).trim());
    }
    Ok(out)
}

/// The saved chats as examples: every chat is one conversation (system, user and assistant messages with text; a trailing user
/// message without an answer is dropped). Only the answers of the assistant are trained (the trainer's mask). A chat without an
/// assistant message is skipped.
pub fn from_chats(chats: &[crate::history::Chat], caps: &Caps) -> Result<Parsed, DataError> {
    let mut st = Stats::default();
    let mut raw = Vec::new();
    for c in chats {
        let msgs: Vec<(String, String)> = c.messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
        if let Some(mut ex) = build(&msgs, caps, &mut st, true) {
            if !plant(8) {
                while ex.msgs.last().is_some_and(|m| m.role != "assistant") {
                    ex.msgs.pop();
                }
            }
            if ex.msgs.iter().any(|m| m.role == "assistant") || plant(8) {
                raw.push(ex);
            }
        }
    }
    finish(raw, caps, st)
}

// ---------------------------------------------------------------------------------------------------------------------
// Building one example
// ---------------------------------------------------------------------------------------------------------------------

fn norm_role(r: &str) -> Option<&'static str> {
    match r.trim().to_ascii_lowercase().as_str() {
        "system" => Some("system"),
        "user" | "human" => Some("user"),
        "assistant" | "gpt" | "bot" | "model" => Some("assistant"),
        _ => None,
    }
}

fn cut_chars(s: &str, max: usize) -> (String, bool) {
    if plant(9) || s.chars().count() <= max {
        return (s.to_string(), false);
    }
    (s.chars().take(max).collect(), true)
}

/// Builds an example from (role, content) pairs: roles normalised, texts trimmed and cut, empty messages dropped. `None` = the
/// example cannot be used (an unknown role, or no assistant answer with text). `lenient`: unknown roles drop the message instead of the
/// example (the saved chats may hold tool or note messages).
fn build(pairs: &[(String, String)], caps: &Caps, st: &mut Stats, lenient: bool) -> Option<Example> {
    let mut msgs = Vec::new();
    let mut empty_answer = false;
    for (r, c) in pairs {
        let Some(role) = norm_role(r) else {
            if lenient {
                continue;
            }
            st.bad_roles += 1;
            return None;
        };
        let c = c.trim();
        if c.is_empty() {
            if role == "assistant" {
                empty_answer = true;
            }
            continue;
        }
        let (c, cut) = cut_chars(c, caps.max_item_chars);
        if cut {
            st.truncated += 1;
        }
        msgs.push(Msg { role: role.to_string(), content: c });
    }
    let has_answer = msgs.iter().any(|m| m.role == "assistant");
    if !has_answer && !plant(5) {
        if empty_answer {
            st.empty_answers += 1;
        }
        return None;
    }
    if msgs.is_empty() {
        return None;
    }
    Some(Example { msgs })
}

fn pair(prompt: &str, answer: &str, caps: &Caps, st: &mut Stats) -> Option<Example> {
    build(&[("user".to_string(), prompt.to_string()), ("assistant".to_string(), answer.to_string())], caps, st, false)
}

// ---------------------------------------------------------------------------------------------------------------------
// JSONL
// ---------------------------------------------------------------------------------------------------------------------

fn text_of(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let t: Vec<String> = parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str).map(str::to_string).or_else(|| p.as_str().map(str::to_string))).collect();
            if t.is_empty() {
                None
            } else {
                Some(t.join("\n"))
            }
        }
        Value::Null => Some(String::new()),
        _ => None,
    }
}

fn first_str(o: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| o.get(*k)).and_then(text_of)
}

fn parse_jsonl(text: &str, caps: &Caps, st: &mut Stats) -> Vec<Example> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            st.bad(i + 1);
            continue;
        };
        let Some(o) = v.as_object() else {
            st.bad(i + 1);
            continue;
        };
        // a44: a line with tools (OpenAI or Hermes/ShareGPT shape) is read by lora_tools; the old shapes below are untouched
        if crate::lora_tools::is_tools_line(o) {
            match crate::lora_tools::convert(line, &|s| cut_chars(s, caps.max_item_chars)) {
                Ok((e, cut)) => {
                    st.truncated += cut;
                    out.push(e);
                }
                Err(why) => {
                    if !crate::lora_tools::plant(5) {
                        st.tool_skip(i + 1, why);
                    }
                }
            }
            continue;
        }
        let ex = if let Some(ms) = o.get("messages").and_then(Value::as_array) {
            let mut pairs = Vec::new();
            let mut ok = true;
            for m in ms {
                match (m.get("role").and_then(Value::as_str), m.get("content").and_then(text_of)) {
                    (Some(r), Some(c)) => pairs.push((r.to_string(), c)),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                build(&pairs, caps, st, false)
            } else {
                st.bad(i + 1);
                continue;
            }
        } else if let (Some(p), Some(c)) = (first_str(o, &["prompt", "instruction", "question"]), first_str(o, &["completion", "response", "answer", "output"])) {
            if p.trim().is_empty() {
                st.bad(i + 1);
                continue;
            }
            pair(&p, &c, caps, st)
        } else {
            st.bad(i + 1);
            continue;
        };
        if let Some(e) = ex {
            out.push(e);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------------------------------------------------

/// The delimiter of the first line: the most frequent of comma, semicolon and tab outside quotes (comma on a tie).
pub fn detect_delimiter(text: &str) -> char {
    let first: &str = text.lines().next().unwrap_or("");
    let (mut c, mut s, mut t) = (0usize, 0usize, 0usize);
    let mut q = false;
    for ch in first.chars() {
        match ch {
            '"' => q = !q,
            ',' if !q => c += 1,
            ';' if !q => s += 1,
            '\t' if !q => t += 1,
            _ => {}
        }
    }
    if s > c && s >= t {
        ';'
    } else if t > c && t > s {
        '\t'
    } else {
        ','
    }
}

/// Splits CSV text into rows of cells (RFC 4180: quotes double to escape, a quoted cell may hold line breaks).
pub fn csv_rows(text: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut cell = String::new();
    let mut in_q = false;
    let mut cell_started = false;
    let mut it = text.chars().peekable();
    while let Some(ch) = it.next() {
        if in_q {
            if ch == '"' {
                if it.peek() == Some(&'"') {
                    cell.push('"');
                    it.next();
                } else {
                    in_q = false;
                }
            } else {
                cell.push(ch);
            }
            continue;
        }
        match ch {
            '"' if !cell_started || cell.is_empty() => {
                in_q = true;
                cell_started = true;
            }
            c if c == delim => {
                row.push(std::mem::take(&mut cell));
                cell_started = false;
            }
            '\r' => {}
            '\n' => {
                row.push(std::mem::take(&mut cell));
                cell_started = false;
                if !(row.len() == 1 && row[0].trim().is_empty()) {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
            }
            c => {
                cell.push(c);
                cell_started = true;
            }
        }
    }
    if cell_started || !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        if !(row.len() == 1 && row[0].trim().is_empty()) {
            rows.push(row);
        }
    }
    rows
}

const PROMPT_WORDS: [&str; 8] = ["prompt", "question", "input", "instruction", "user", "pergunta", "pregunta", "human"];
const ANSWER_WORDS: [&str; 8] = ["answer", "completion", "response", "output", "resposta", "respuesta", "assistant", "bot"];

/// Which columns hold the prompt and the answer, and whether the first row is a header.
fn header_columns(first: &[String]) -> Option<(usize, usize)> {
    let low: Vec<String> = first.iter().map(|c| c.trim().to_lowercase()).collect();
    let p = low.iter().position(|c| PROMPT_WORDS.contains(&c.as_str()));
    let a = low.iter().position(|c| ANSWER_WORDS.contains(&c.as_str()));
    match (p, a) {
        (Some(p), Some(a)) if p != a => Some((p, a)),
        _ => None,
    }
}

fn parse_csv(text: &str, caps: &Caps, st: &mut Stats) -> Vec<Example> {
    let delim = detect_delimiter(text);
    let rows = csv_rows(text, delim);
    let mut out = Vec::new();
    let (mut pi, mut ai, mut start) = (0usize, 1usize, 0usize);
    if let Some(first) = rows.first() {
        if !plant(1) {
            if let Some((p, a)) = header_columns(first) {
                (pi, ai, start) = (p, a, 1);
            }
        }
    }
    for (i, r) in rows.iter().enumerate().skip(start) {
        if r.len() <= pi.max(ai) {
            st.bad(i + 1);
            continue;
        }
        if r[pi].trim().is_empty() {
            st.bad(i + 1);
            continue;
        }
        if let Some(e) = pair(&r[pi], &r[ai], caps, st) {
            out.push(e);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// Plain text
// ---------------------------------------------------------------------------------------------------------------------

/// Cuts at the last whitespace at or before `max` characters (never inside a word unless there is no space).
fn cut_at_space(s: &str, max: usize) -> usize {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    if chars.len() <= max {
        return s.len();
    }
    let limit = chars[max].0;
    match s[..limit].rfind(char::is_whitespace) {
        Some(p) if p > limit / 2 => p,
        _ => limit,
    }
}

/// Chunks of about `chunk` characters made of whole paragraphs (a paragraph longer than the chunk is cut at spaces).
pub fn chunks_of(text: &str, chunk: usize) -> Vec<String> {
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let t = cur.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
        cur.clear();
    };
    for para in norm.split("\n\n") {
        let mut p = para.trim();
        if p.is_empty() {
            continue;
        }
        while p.chars().count() > chunk {
            let at = cut_at_space(p, chunk);
            if !cur.is_empty() {
                flush(&mut cur, &mut out);
            }
            out.push(p[..at].trim().to_string());
            p = p[at..].trim_start();
        }
        if p.is_empty() {
            continue;
        }
        if !cur.is_empty() && cur.chars().count() + p.chars().count() + 2 > chunk {
            flush(&mut cur, &mut out);
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(p);
    }
    flush(&mut cur, &mut out);
    out
}

/// One continuation example per chunk: the first quarter (cut at a space, at least 40 characters) is the prompt, the rest the answer.
pub fn text_examples(text: &str, chunk: usize) -> Vec<Example> {
    let mut out = Vec::new();
    for c in chunks_of(text, chunk) {
        let n = c.chars().count();
        if n < 80 {
            continue;
        }
        let head_len = cut_at_space(&c, (n / 4).max(40));
        let (head, tail) = c.split_at(head_len);
        let (head, tail) = (head.trim(), tail.trim());
        if head.is_empty() || tail.chars().count() < 20 {
            continue;
        }
        let tail = if plant(7) { &tail[..tail.len() / 2] } else { tail };
        out.push(Example {
            msgs: vec![Msg { role: "user".into(), content: format!("{CONTINUE_PROMPT}\n\n{head}") }, Msg { role: "assistant".into(), content: tail.to_string() }],
        });
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// Finishing: duplicates, caps, warnings
// ---------------------------------------------------------------------------------------------------------------------

fn fnv(h: u64, b: &[u8]) -> u64 {
    let mut h = h;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// A hash of the whole conversation (roles and texts, with separators that cannot be inside a text).
pub fn example_hash(e: &Example) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for m in &e.msgs {
        h = fnv(h, m.role.as_bytes());
        h = fnv(h, &[0x1f]);
        h = fnv(h, m.content.as_bytes());
        h = fnv(h, &[0x1e]);
    }
    h
}

fn finish(raw: Vec<Example>, caps: &Caps, st: Stats) -> Result<Parsed, DataError> {
    let mut warnings = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut examples = Vec::with_capacity(raw.len());
    let mut dups = 0usize;
    for e in raw {
        if !plant(2) && !seen.insert(example_hash(&e)) {
            dups += 1;
            continue;
        }
        examples.push(e);
    }
    let mut capped = false;
    if !plant(6) && examples.len() > caps.max_examples {
        examples.truncate(caps.max_examples);
        capped = true;
    }
    if examples.is_empty() {
        return Err(derr("err_lora_data_empty", vec![], "No usable examples were found in this data. Each example needs a question and an answer."));
    }
    if st.bad_rows > 0 {
        warnings.push(Warning::new("bad_rows", "lora_warn_bad_rows", json!({ "n": st.bad_rows, "first": st.first_bad.unwrap_or(0) })));
    }
    if st.bad_roles > 0 {
        warnings.push(Warning::new("bad_roles", "lora_warn_roles", json!({ "n": st.bad_roles })));
    }
    if st.tool_rows > 0 {
        let r = st.tool_reasons;
        warnings.push(Warning::new(
            "bad_tool_rows",
            "lora_warn_toolrows",
            json!({ "n": st.tool_rows, "first": st.tool_first.unwrap_or(0), "no_tools": r[0], "unknown_tool": r[1], "bad_args": r[2], "missing_required": r[3], "bad_shape": r[4] }),
        ));
    }
    if st.empty_answers > 0 {
        warnings.push(Warning::new("empty_answers", "lora_warn_empty", json!({ "n": st.empty_answers })));
    }
    if dups > 0 {
        warnings.push(Warning::new("duplicates", "lora_warn_dups", json!({ "n": dups })));
    }
    if st.truncated > 0 {
        warnings.push(Warning::new("truncated", "lora_warn_trunc", json!({ "n": st.truncated, "max": caps.max_item_chars })));
    }
    if capped {
        warnings.push(Warning::new("capped", "lora_warn_capped", json!({ "max": caps.max_examples })));
    }
    if examples.len() < MIN_GOOD_EXAMPLES {
        warnings.push(Warning::new("few_examples", "lora_warn_few", json!({ "n": examples.len(), "min": MIN_GOOD_EXAMPLES })));
    }
    let chars = examples.iter().map(|e| e.msgs.iter().map(|m| m.content.chars().count()).sum::<usize>()).sum();
    Ok(Parsed { examples, warnings, chars })
}

// ---------------------------------------------------------------------------------------------------------------------
// The split
// ---------------------------------------------------------------------------------------------------------------------

/// How many examples go to validation: 10% (rounded), at least one when there are 20 or more, none below that.
pub fn valid_count(n: usize) -> usize {
    if plant(3) || n < 20 {
        return 0;
    }
    ((n + 5) / 10).max(1)
}

fn mix(seed: u64, k: u64) -> u64 {
    let mut z = seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x632B_E59B_D9B4_E019);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Training and validation indices of `n` examples: a Fisher-Yates shuffle seeded by `seed` picks the validation ones; both lists are
/// in ascending order. The same `(n, seed)` always gives the same split.
pub fn split_indices(n: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let v = valid_count(n);
    let mut idx: Vec<usize> = (0..n).collect();
    let s = if plant(4) { 0 } else { seed };
    let mut state = mix(s, 0x5eed) | 1;
    for i in (1..n).rev() {
        state = mix(state, i as u64) | 1;
        let j = (state % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    let mut valid: Vec<usize> = idx[..v].to_vec();
    let mut train: Vec<usize> = idx[v..].to_vec();
    valid.sort_unstable();
    train.sort_unstable();
    (train, valid)
}

/// The examples at `idx`.
pub fn pick(ex: &[Example], idx: &[usize]) -> Vec<Example> {
    idx.iter().filter_map(|&i| ex.get(i).cloned()).collect()
}

/// The sample the screen shows: the first `n` examples as `{prompt, answer}`, each cut to 300 characters.
pub fn sample(ex: &[Example], n: usize) -> Vec<Value> {
    let cut = |s: String| -> String {
        if s.chars().count() > 300 {
            let mut t: String = s.chars().take(300).collect();
            t.push('\u{2026}');
            t
        } else {
            s
        }
    };
    ex.iter().take(n).map(|e| json!({ "prompt": cut(e.prompt()), "answer": cut(e.answer()) })).collect()
}

#[cfg(test)]
#[path = "lora_data_tests.rs"]
mod tests;
