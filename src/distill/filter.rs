//! The FILTER stage of "teach a small model" (A55-TEACH, DS-2 of `docs/ROADMAP-DEEPSEEK.md`, ROADMAP 113 part of step (a)).
//!
//! The data step (`mod.rs`) asks a teacher model every prompt and writes the answers. This file decides which answers are kept. Everything
//! here is PURE (no model, no file, no clock): the same text in gives the same verdict out, so two runs with the same prompt file, the same
//! seed and the same teacher write byte-identical files.
//!
//! The rules (every one is optional and off or neutral by default):
//! - length bounds: the ANSWER (the text after the think block) must have at least `min_chars` and the written example at most `max_chars`
//!   characters;
//! - format: `require_think` = the raw answer is a think block with something in it, then an answer (`<think>..</think>answer`; a lone
//!   closing tag is accepted because some templates put the opening tag in the prompt; a cut-off thought, two blocks or an empty block fail);
//! - the expected answer: a task file is a TSV, `prompt<TAB>expected`; with `check_expected` the ANSWER part (never the thinking) must
//!   contain the expected text (case and spaces ignored) or, when the expected text is a number, a number of the same value (so `12` is not
//!   found in `112` or `12.5`; `1,000` and `1000` are the same number; `3,5` is 3.5).
//!
//! The written text is canonical: with `keep_think` the example is `<think>\nREASONING\n</think>\n\nANSWER` (the student's chat template
//! decides later where the reasoning goes: see `native/lora_teach.rs`), without it only the answer.
//!
//! Planted bugs: `BURITI_PLANT_A55_TEACH=<n>` (test builds only), the list is at the top of `teach_tests.rs`.

use std::collections::HashSet;

use serde::Serialize;

use super::MAX_PROMPT_CHARS;

pub const DEFAULT_MIN_CHARS: usize = 1;
pub const DEFAULT_MAX_CHARS: usize = 8000;
/// The largest `max_chars` the request may ask for (the same ceiling as one answer of the comparison).
pub const MAX_CHARS_LIMIT: usize = 60_000;

/// Test hook: `BURITI_PLANT_A55_TEACH=<n>` switches on planted bug number `n` (only in test builds). The numbers 1 to 9 are in this file and
/// in `mod.rs`, 10 to 15 in `heldout.rs`, 16 to 18 in `teach_api.rs`, 20 to 23 in `native/lora_teach.rs` (which reads the same variable).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A55_TEACH").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the rules

#[derive(Clone, Debug, PartialEq)]
pub struct Rules {
    pub min_chars: usize,
    pub max_chars: usize,
    pub require_think: bool,
    pub keep_think: bool,
    pub check_expected: bool,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules { min_chars: DEFAULT_MIN_CHARS, max_chars: DEFAULT_MAX_CHARS, require_think: false, keep_think: false, check_expected: false }
    }
}

/// Why an answer was not kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// nothing came back (or nothing after the think block when no think block was asked for): counted with the empty answers of the job
    Empty,
    TooShort,
    TooLong,
    NoThink,
    WrongAnswer,
}

/// What the screen shows next to "written": how many answers each rule dropped.
#[derive(Serialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub too_short: usize,
    pub too_long: usize,
    pub no_think: usize,
    pub wrong_answer: usize,
}

impl Counts {
    pub fn add(&mut self, why: Why) {
        match why {
            Why::Empty => {}
            Why::TooShort => self.too_short += 1,
            Why::TooLong => self.too_long += 1,
            // planted: a missing think block is counted as a short answer
            Why::NoThink if plant(8) => self.too_short += 1,
            Why::NoThink => self.no_think += 1,
            Why::WrongAnswer => self.wrong_answer += 1,
        }
    }

    pub fn total(&self) -> usize {
        self.too_short + self.too_long + self.no_think + self.wrong_answer
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// the text to write as the assistant message
    Keep(String),
    Drop(Why),
}

// ------------------------------------------------------------------------------------------------ the think block

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// A raw answer cut into its reasoning and its answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Parts {
    /// the text of the think block (None: there is none, or it is empty)
    pub reasoning: Option<String>,
    /// the text after the think block (the whole text when there is no block; the text before an opening tag that never closes)
    pub answer: String,
    /// false for a cut-off thought, an empty block or a stray tag
    pub well_formed: bool,
}

pub fn split_think(raw: &str) -> Parts {
    if let Some(i) = raw.rfind(CLOSE) {
        let before = raw[..i].trim();
        let after = raw[i + CLOSE.len()..].trim();
        let reasoning = before.strip_prefix(OPEN).unwrap_or(before).trim();
        let stray = reasoning.contains(OPEN) || after.contains(OPEN);
        return Parts { reasoning: (!reasoning.is_empty()).then(|| reasoning.to_string()), answer: after.to_string(), well_formed: !reasoning.is_empty() && !stray };
    }
    if let Some(i) = raw.find(OPEN) {
        return Parts { reasoning: None, answer: raw[..i].trim().to_string(), well_formed: false };
    }
    Parts { reasoning: None, answer: raw.trim().to_string(), well_formed: true }
}

fn compose(reasoning: &str, answer: &str) -> String {
    format!("{OPEN}\n{reasoning}\n{CLOSE}\n\n{answer}")
}

// ------------------------------------------------------------------------------------------------ the expected answer

fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// The numbers written in a text, in order. A `-` right before a digit (and not after a letter or digit) is a sign. A comma followed by
/// exactly three digits is a thousands separator, any other comma between digits is a decimal comma; a point between digits is a decimal
/// point; a point or comma at the end of a sentence belongs to the sentence.
pub fn numbers_in(s: &str) -> Vec<f64> {
    let ch: Vec<char> = s.chars().collect();
    let n = ch.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let starts = ch[i].is_ascii_digit() || (ch[i] == '-' && i + 1 < n && ch[i + 1].is_ascii_digit() && (i == 0 || !ch[i - 1].is_alphanumeric()));
        if !starts {
            i += 1;
            continue;
        }
        let mut tok = String::new();
        let mut j = i;
        if ch[j] == '-' {
            tok.push('-');
            j += 1;
        }
        let mut dot = false;
        while j < n {
            let c = ch[j];
            if c.is_ascii_digit() {
                tok.push(c);
                j += 1;
            } else if (c == '.' || c == ',') && j + 1 < n && ch[j + 1].is_ascii_digit() {
                if c == ',' {
                    let mut k = j + 1;
                    while k < n && ch[k].is_ascii_digit() {
                        k += 1;
                    }
                    if k - (j + 1) == 3 && !dot {
                        // thousands separator
                        j += 1;
                        continue;
                    }
                }
                if dot {
                    break;
                }
                tok.push('.');
                dot = true;
                j += 1;
            } else {
                break;
            }
        }
        if let Ok(v) = tok.parse::<f64>() {
            out.push(v);
        }
        i = j.max(i + 1);
    }
    out
}

/// The expected text as ONE number (`None` when it is not just a number).
fn parse_number(e: &str) -> Option<f64> {
    if !e.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '+')) {
        return None;
    }
    let v = numbers_in(e.trim_start_matches('+'));
    (v.len() == 1).then(|| v[0])
}

/// Does `answer` contain `expected`? A number is compared by value, a text without case and without runs of spaces. An empty expected
/// text is always found (a row with no expectation is not checked).
pub fn answer_has(answer: &str, expected: &str) -> bool {
    let e = expected.trim();
    if e.is_empty() {
        return true;
    }
    if let Some(x) = parse_number(e) {
        if plant(1) {
            // planted: the digits are searched as text (`12` is found in `112`)
            return norm(answer).contains(&norm(e));
        }
        return numbers_in(answer).iter().any(|y| (y - x).abs() <= 1e-9 * x.abs().max(1.0));
    }
    norm(answer).contains(&norm(e))
}

// ------------------------------------------------------------------------------------------------ the verdict

/// Keeps or drops one raw answer of the teacher. `expected` = the expected answer of this prompt (None when the task file has none).
pub fn judge(raw: &str, expected: Option<&str>, r: &Rules) -> Verdict {
    if raw.trim().is_empty() {
        return Verdict::Drop(Why::Empty);
    }
    let p = split_think(raw);
    let think_ok = p.reasoning.is_some() && p.well_formed;
    if r.require_think && !think_ok && !plant(4) {
        return Verdict::Drop(Why::NoThink);
    }
    if p.answer.is_empty() {
        // a thought with no answer after it is a broken format when a think block was asked for
        return Verdict::Drop(if r.require_think && p.reasoning.is_some() { Why::NoThink } else { Why::Empty });
    }
    let a_len = p.answer.chars().count();
    let too_short = if plant(2) { a_len <= r.min_chars } else { a_len < r.min_chars };
    if too_short {
        return Verdict::Drop(Why::TooShort);
    }
    let text = match (&p.reasoning, r.keep_think && think_ok) {
        (Some(re), true) => compose(re, &p.answer),
        _ => p.answer.clone(),
    };
    let measured = if plant(3) { a_len } else { text.chars().count() };
    if measured > r.max_chars {
        return Verdict::Drop(Why::TooLong);
    }
    if r.check_expected {
        if let Some(e) = expected.map(str::trim).filter(|e| !e.is_empty()) {
            // the answer part only: a lucky number inside the reasoning must not pass
            let hay: &str = if plant(5) { raw } else { p.answer.as_str() };
            if !answer_has(hay, e) {
                return Verdict::Drop(Why::WrongAnswer);
            }
        }
    }
    Verdict::Keep(text)
}

// ------------------------------------------------------------------------------------------------ the task file

/// The prompts of a task file (TSV: `prompt<TAB>expected`, one task per line, a header line `prompt<TAB>expected` is ignored, the two
/// characters `\n` in a prompt are a line break) with the expected answer of each (None when the column is missing or empty).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tasks {
    pub prompts: Vec<String>,
    pub expected: Vec<Option<String>>,
    pub skipped_long: usize,
    pub skipped_dupes: usize,
    pub capped: bool,
    pub with_expected: usize,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A shuffle that depends on the seed and on nothing else (Fisher-Yates over splitmix64).
pub fn shuffle<T>(v: &mut [T], seed: u64) {
    let mut s = if plant(7) { 0 } else { seed };
    for i in (1..v.len()).rev() {
        let j = (splitmix(&mut s) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

fn is_header(prompt: &str, expected: Option<&str>) -> bool {
    let p = prompt.to_ascii_lowercase();
    let e = expected.map(str::to_ascii_lowercase).unwrap_or_default();
    (p == "prompt" || p == "question") && (e == "expected" || e == "answer" || e == "expected answer")
}

/// Reads the task file. Duplicate prompts (the first wins) and prompts longer than `MAX_PROMPT_CHARS` are skipped and counted. With a
/// `seed` the accepted tasks are shuffled before the limit `max` is applied (so a capped file takes a seeded sample, not its first lines);
/// without it the first `max` tasks are taken.
pub fn parse_tasks(text: &str, max: usize, seed: Option<u64>) -> Tasks {
    let mut rows: Vec<(String, Option<String>)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let (mut long, mut dupes) = (0usize, 0usize);
    let mut first = true;
    for raw in text.trim_start_matches('\u{feff}').lines() {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        let mut cells = line.split('\t');
        let prompt = cells.next().unwrap_or("").trim().replace("\\n", "\n");
        let expected = cells.next().map(|c| c.trim().to_string()).filter(|c| !c.is_empty());
        if first {
            first = false;
            if is_header(&prompt, expected.as_deref()) {
                continue;
            }
        }
        if prompt.is_empty() {
            continue;
        }
        if prompt.chars().count() > MAX_PROMPT_CHARS {
            long += 1;
            continue;
        }
        if !seen.insert(prompt.clone()) {
            dupes += 1;
            continue;
        }
        rows.push((prompt, expected));
    }
    if let Some(s) = seed {
        shuffle(&mut rows, s);
    }
    let capped = rows.len() > max;
    if !plant(6) {
        rows.truncate(max);
    }
    let with_expected = rows.iter().filter(|r| r.1.is_some()).count();
    let (prompts, expected): (Vec<String>, Vec<Option<String>>) = rows.into_iter().unzip();
    Tasks { prompts, expected, skipped_long: long, skipped_dupes: dupes, capped, with_expected }
}
