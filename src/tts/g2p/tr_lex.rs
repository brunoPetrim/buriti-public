//! The exceptions lexicon of the Turkish front end: words whose stress is not on the last
//! syllable (place names, adverbs, some native nouns, loanwords), words that carry no stress
//! (clitics) and words whose spelling the rules read wrongly. The file is hand-written (see
//! `tr_exceptions.txt`; in the repository it goes to `src/tts/data/tr_exceptions.txt`).
//!
//! Format: one entry per line, `word respelling` (any whitespace between). The respelling is
//! written in Turkish letters with an apostrophe right before the stressed vowel (a stress on a
//! consonant moves to the next vowel) and a leading hyphen for a word without stress; the rules
//! of `tr_rules` turn it into phones, so the lexicon never has to spell out the phones. `#` starts
//! a comment. A malformed line is skipped and counted (`lex_errors`), never a panic.

use super::tr_rules::respell_phones;
use super::Phone;
use std::collections::HashMap;
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/tr_exceptions.txt");

#[allow(dead_code)]
struct Lex {
    map: HashMap<String, Vec<Phone>>,
    errors: Vec<String>,
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map: HashMap<String, Vec<Phone>> = HashMap::new();
        let mut errors: Vec<String> = Vec::new();
        for (n, line) in RAW.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            if line.trim().is_empty() {
                continue;
            }
            let (word, resp) = match line.trim_start().split_once(char::is_whitespace) {
                Some(x) => x,
                None => {
                    errors.push(format!("line {}: no respelling", n + 1));
                    continue;
                }
            };
            let word = word.trim().to_string();
            let resp = resp.trim();
            if word.is_empty() || resp.is_empty() {
                errors.push(format!("line {}: empty word or respelling", n + 1));
                continue;
            }
            let phones = respell_phones(resp);
            if phones.is_empty() {
                errors.push(format!("line {}: no phones for {}", n + 1, word));
                continue;
            }
            if map.insert(word.clone(), phones).is_some() {
                errors.push(format!("line {}: duplicate word {}", n + 1, word));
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

/// Every word of the lexicon (for the tests that check all entries).
#[cfg(test)]
pub(crate) fn lex_words() -> Vec<&'static str> {
    lex().map.keys().map(|k| k.as_str()).collect()
}
