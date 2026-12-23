//! The exceptions lexicon of the Swedish front end: words whose pronunciation the rules would get
//! wrong (function words, short vowels before a single consonant, words with stress that the
//! spelling does not show, silent letters, month and weekday names, number words, loanwords).
//! The file is hand-written (see `data/sv_exceptions.txt`).
//!
//! Format: one entry per line, `word phones`. The phones are ASCII names separated by spaces
//! (`from_ascii_sv`); a stress mark `'` (primary) or `,` (secondary) is glued BEFORE the vowel it
//! stresses and `:` is glued after a long vowel (`d 'e:` is d + stressed long e). `#` starts a
//! comment. A malformed line is skipped and counted (`lex_errors`), never a panic.

use super::sv::{from_ascii_sv, ph_sv as ph};
use super::Phone;
use std::collections::HashMap;
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/sv_exceptions.txt");

struct Lex {
    map: HashMap<String, Vec<Phone>>,
    errors: Vec<String>,
}

/// The phones of a spec written in the ASCII notation of this file; `None` for an unknown name.
pub(crate) fn parse_spec(spec: &str) -> Option<Vec<Phone>> {
    let mut out: Vec<Phone> = Vec::new();
    for tok in spec.split_whitespace() {
        let mut t = tok;
        loop {
            if let Some(r) = t.strip_prefix('\'') {
                out.push(ph::STRESS);
                t = r;
                continue;
            }
            if let Some(r) = t.strip_prefix(',') {
                out.push(ph::SECONDARY);
                t = r;
                continue;
            }
            break;
        }
        if t.is_empty() {
            continue;
        }
        let (head, long) = if t.len() > 1 && t.ends_with(':') { (&t[..t.len() - 1], true) } else { (t, false) };
        let p = from_ascii_sv(head)?;
        out.push(p);
        if long {
            out.push(ph::LONG);
        }
    }
    Some(out)
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map: HashMap<String, Vec<Phone>> = HashMap::new();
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
            let (word, spec) = match line.trim_start().split_once(char::is_whitespace) {
                Some(x) => x,
                None => {
                    errors.push(format!("line {}: no phones", n + 1));
                    continue;
                }
            };
            let word = word.trim().to_string();
            match parse_spec(spec) {
                Some(phones) if !phones.is_empty() && !word.is_empty() => {
                    if map.insert(word.clone(), phones).is_some() {
                        errors.push(format!("line {}: duplicate word {}", n + 1, word));
                    }
                }
                Some(_) => errors.push(format!("line {}: no phones", n + 1)),
                None => errors.push(format!("line {}: unknown phone in {}", n + 1, spec.trim())),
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

/// All the entries (word, phones), for the tests.
#[cfg(test)]
pub(crate) fn lex_entries() -> Vec<(&'static String, &'static Vec<Phone>)> {
    lex().map.iter().collect()
}
