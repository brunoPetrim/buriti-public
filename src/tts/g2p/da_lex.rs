//! The exceptions lexicon of the Danish front end: common words whose pronunciation the rules would
//! get wrong (the soft d, the silent letters, the vowel r, function words) and the frequent words
//! of the language whose stod is written. The file is hand-written (see `data/da_exceptions.txt`).
//!
//! Format: one entry per line, `word pronunciation`. The pronunciation is written directly in the
//! one-character ASCII codes of `da.rs` (a stress mark `'` right BEFORE the stressed vowel, `:` the
//! length, `?` the stod right after the vowel, `@` the schwa, `6` the vowel r, `D` the soft d, `R`
//! the uvular r, `S` sj, `N` ng ...). A word without a stress mark is a function word with no stress.
//! `#` starts a comment. A malformed line is skipped and counted (`lex_errors`), never a panic. A
//! repeated word keeps its FIRST entry and is counted by `lex_duplicates`.

use std::collections::HashMap;
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/da_exceptions.txt");

struct Lex {
    map: HashMap<String, String>,
    errors: Vec<String>,
    duplicates: Vec<String>,
}

fn valid_code(c: char) -> bool {
    matches!(
        c,
        'a' | 'A' | 'e' | 'E' | 'i' | 'o' | 'O' | 'u' | 'y' | '2' | '9' | '@' | '6' | 'I' | 'U' | 'p' | 'b' | 't' | 'd' | 'k' | 'g' | 'f' | 'v' | 's' | 'S' | 'C' | 'F' | 'h' | 'm' | 'n'
            | 'N' | 'l' | 'R' | 'j' | 'w' | 'z' | 'D' | '?' | ':' | '\'' | ','
    )
}


fn is_vowel_code(c: char) -> bool {
    matches!(c, 'a' | 'A' | 'e' | 'E' | 'i' | 'o' | 'O' | 'u' | 'y' | '2' | '9' | '@' | '6' | 'I' | 'U')
}

/// A stress mark written before a consonant moves to the vowel that follows it (the file is written
/// by hand and a mark before an onset is the usual slip); a second mark while one waits is dropped
/// and a mark with no vowel after it vanishes.
pub(crate) fn fix_stress(spec: &str) -> String {
    let mut out = String::new();
    let mut pending: Option<char> = None;
    for c in spec.chars() {
        if c == '\'' || c == ',' {
            if pending.is_none() {
                pending = Some(c);
            }
            continue;
        }
        if is_vowel_code(c) {
            if let Some(p) = pending.take() {
                out.push(p);
            }
        }
        out.push(c);
    }
    out
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map: HashMap<String, String> = HashMap::new();
        let mut errors = Vec::new();
        let mut duplicates = Vec::new();
        for (n, line) in RAW.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            if line.trim().is_empty() {
                continue;
            }
            let (word, spec) = match line.trim_start().split_once(char::is_whitespace) {
                Some(x) => x,
                None => {
                    errors.push(format!("line {}: no pronunciation", n + 1));
                    continue;
                }
            };
            let word = word.trim().to_string();
            let spec = spec.trim().to_string();
            if word.is_empty() || spec.is_empty() || spec.contains(char::is_whitespace) || !spec.chars().all(valid_code) {
                errors.push(format!("line {}: bad entry", n + 1));
                continue;
            }
            if map.contains_key(&word) {
                duplicates.push(word);
                continue;
            }
            map.insert(word, fix_stress(&spec));
        }
        Lex { map, errors, duplicates }
    })
}

/// The pronunciation (codes) of a lowercase word.
pub(crate) fn lookup(word: &str) -> Option<&'static str> {
    lex().map.get(word).map(|v| v.as_str())
}

/// The problems found while reading the file (empty when the file is well formed).
#[cfg(test)]
pub(crate) fn lex_errors() -> &'static [String] {
    &lex().errors
}

/// The words that appear twice (the first entry is the one used).
#[cfg(test)]
pub(crate) fn lex_duplicates() -> &'static [String] {
    &lex().duplicates
}

/// How many entries the lexicon has.
#[cfg(test)]
pub(crate) fn lex_len() -> usize {
    lex().map.len()
}

/// All entries (word, codes), for the tests.
#[cfg(test)]
pub(crate) fn lex_entries() -> Vec<(&'static String, &'static String)> {
    lex().map.iter().collect()
}
