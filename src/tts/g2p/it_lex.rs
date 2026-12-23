//! The exceptions lexicon of the Italian front end: words whose pronunciation the rules would get
//! wrong (function words that carry no stress, open or closed e and o, stress that the spelling
//! does not show, hiatus, loanwords, the dz of z, the gli that is not a palatal). The file is
//! hand-written (see `data/it_exceptions.txt`).
//!
//! Format: one entry per line, `word respelling`. The respelling is written with the ordinary
//! letters of the language and drives the SAME rules as any other word, so the length of the stressed
//! vowel, the doubled consonants and the voicing come out right by themselves:
//! - a stress mark is written right AFTER the vowel: ``a` `` and ``a'`` both stress an a, i or u;
//!   ``e` `` and ``o` `` are the OPEN e and o, `e'` and `o'` the closed ones (perche' = perch\u{e9});
//! - a leading `=` says the word has no stress at all (articles, prepositions, clitics);
//! - `|` blocks the digraph rules (g|licine reads g + l + i);
//! - capitals: `Z` is the voiced affricate dz, `S` a voiceless s between vowels, `C` and `G` the
//!   soft c and g with no vowel after them, `I` and `U` a vowel that is always a syllable of its own.
//!
//! The word (left) is also written with the markers, so the file is plain ASCII. `#` starts a
//! comment. A malformed line is skipped and counted (`lex_errors`), never a panic.

use std::collections::HashMap;
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/it_exceptions.txt");

struct Lex {
    map: HashMap<String, String>,
    errors: Vec<String>,
}

/// The markers of the file as the accented letters the rules read.
pub(crate) fn convert_spec(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let mark = if i + 1 < chars.len() { chars[i + 1] } else { '\0' };
        if (mark == '`' || mark == '\'') && matches!(c, 'a' | 'e' | 'i' | 'o' | 'u') {
            let grave = mark == '`';
            let r = match (c, grave) {
                ('a', _) => '\u{e0}',
                ('e', true) => '\u{e8}',
                ('e', false) => '\u{e9}',
                ('i', _) => '\u{ec}',
                ('o', true) => '\u{f2}',
                ('o', false) => '\u{f3}',
                (_, _) => '\u{f9}',
            };
            out.push(r);
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map: HashMap<String, String> = HashMap::new();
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
                    errors.push(format!("line {}: no respelling", n + 1));
                    continue;
                }
            };
            let word = convert_spec(word.trim());
            let spec = spec.trim();
            if word.is_empty() || spec.is_empty() || spec.contains(char::is_whitespace) {
                errors.push(format!("line {}: bad entry", n + 1));
                continue;
            }
            let spec = convert_spec(spec);
            if map.insert(word.clone(), spec).is_some() {
                errors.push(format!("line {}: duplicate word {}", n + 1, word));
            }
        }
        Lex { map, errors }
    })
}

/// The respelling of a lowercase word (it may start with `=`: no stress).
pub(crate) fn lookup(word: &str) -> Option<&'static str> {
    lex().map.get(word).map(|v| v.as_str())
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

/// All entries (word, respelling), for the tests.
#[cfg(test)]
pub(crate) fn lex_entries() -> Vec<(&'static String, &'static String)> {
    lex().map.iter().collect()
}
