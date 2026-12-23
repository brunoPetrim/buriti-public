//! The exceptions lexicon of the German front end: function words that carry no stress mark, words whose
//! vowel length the rules get wrong, words of foreign origin, names and a few words that the splitter
//! would cut wrongly. The file is hand-written (see `de_exceptions.txt`; in the repository it goes to
//! `src/tts/data/de_exceptions.txt`).
//!
//! Format: one entry per line, `word phones` (any whitespace between), the phones in ASCII names
//! separated by spaces (`from_ascii_de`), the stress mark `'` right before the VOWEL of the stressed
//! syllable and `,` for a secondary stress (each its own token); `#` starts a comment. A malformed line is
//! skipped and counted (`lex_errors`), never a panic.

use super::de_rules::from_ascii_de;
use super::Phone;
use std::collections::HashMap;
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/de_exceptions.txt");

#[allow(dead_code)]
struct Lex {
    map: HashMap<String, Vec<Phone>>,
    errors: Vec<String>,
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map = HashMap::new();
        let mut errors = Vec::new();
        for (n, line) in RAW.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            if line.trim().is_empty() {
                continue;
            }
            let (word, ph) = match line.trim_start().split_once(char::is_whitespace) {
                Some(x) => x,
                None => {
                    errors.push(format!("line {}: no phones", n + 1));
                    continue;
                }
            };
            let word = word.trim().to_string();
            let mut phones: Vec<Phone> = Vec::new();
            let mut ok = !word.is_empty();
            for tok in ph.split_whitespace() {
                match from_ascii_de(tok) {
                    Some(p) => phones.push(p),
                    None => {
                        errors.push(format!("line {}: unknown phone {}", n + 1, tok));
                        ok = false;
                    }
                }
            }
            if ok && !phones.is_empty() {
                if map.insert(word.clone(), phones).is_some() {
                    errors.push(format!("line {}: duplicate word {}", n + 1, word));
                }
            } else if phones.is_empty() {
                errors.push(format!("line {}: no phones", n + 1));
            }
        }
        Lex { map, errors }
    })
}

/// The lexicon entry of a lowercase word.
pub(crate) fn lookup(word: &str) -> Option<&'static [Phone]> {
    lex().map.get(word).map(|v| v.as_slice())
}

/// The problems found while reading the file (empty when the file is well formed).
#[cfg(test)]
pub(crate) fn lex_errors() -> &'static [String] {
    &lex().errors
}

/// How many entries the lexicon has.
#[cfg(test)]
pub(crate) fn lex_len() -> usize {
    lex().map.len()
}

/// Every entry as (word, phones), for the tests.
#[cfg(test)]
pub(crate) fn lex_entries() -> Vec<(&'static String, &'static Vec<Phone>)> {
    lex().map.iter().collect()
}
