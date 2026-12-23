//! The exceptions of the English front end: a small hand-written list of words (brands, new words,
//! interjections, words the normaliser produces) and a few homographs chosen by the neighbouring
//! words. The dictionary of the voice-model maker is loaded at run time (`en_dict.rs`); this list
//! is checked BEFORE it, so a line here overrides the dictionary.
//!
//! Format of `en_exceptions.txt`: one entry per line, `word symbols` (whitespace between), the
//! symbols being the model's symbols written directly (UTF-8); `#` starts a comment. A malformed
//! line is skipped and counted (`lex_errors`), never a panic.

use super::en_symbols::all_in_vocab;
use std::collections::HashMap;
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/en_exceptions.txt");

#[allow(dead_code)]
struct Lex {
    map: HashMap<String, String>,
    errors: Vec<String>,
}

fn parse(raw: &str) -> Lex {
    let mut map: HashMap<String, String> = HashMap::new();
    let mut errors: Vec<String> = Vec::new();
    for (n, line) in raw.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        let line = match line.find('#') {
            Some(i) => &line[..i],
            None => line,
        };
        if line.trim().is_empty() {
            continue;
        }
        let (word, syms) = match line.trim_start().split_once(char::is_whitespace) {
            Some(x) => x,
            None => {
                errors.push(format!("line {}: no symbols", n + 1));
                continue;
            }
        };
        let word = word.trim().to_string();
        let syms = syms.trim().to_string();
        if word.is_empty() || syms.is_empty() || !all_in_vocab(&syms) {
            errors.push(format!("line {}: bad symbols", n + 1));
            continue;
        }
        if map.insert(word.clone(), syms).is_some() {
            errors.push(format!("line {}: duplicate word {}", n + 1, word));
        }
    }
    Lex { map, errors }
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| parse(RAW))
}

/// The lexicon entry of a lowercase word.
pub(crate) fn lookup(word: &str) -> Option<&'static str> {
    lex().map.get(word).map(|s| s.as_str())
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

/// Words that follow, as the previous word, a verb: the verb reading of a noun/verb pair.
const VERB_PREV: &[&str] = &[
    "to", "will", "would", "can", "could", "shall", "should", "may", "might", "must", "please", "i", "you", "we", "they", "not", "don't", "doesn't", "didn't", "won't", "cannot", "can't", "let's",
    "and", "or", "then", "who", "just",
];

/// Words that follow, as the previous word, a noun phrase: the noun reading.
const NOUN_PREV: &[&str] = &[
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their", "new", "no", "any", "some", "every", "each", "of", "for",
];

/// Noun/verb pairs stressed on the first or the second syllable: (word, noun, verb).
const PAIRS: &[(&str, &str, &str)] = &[
    ("record", "\u{0279}\u{02C8}\u{025B}k\u{0259}\u{0279}d", "\u{0279}\u{0259}k\u{02C8}\u{0254}\u{0279}d"),
    ("present", "p\u{0279}\u{02C8}\u{025B}z\u{1D4A}nt", "p\u{0279}iz\u{02C8}\u{025B}nt"),
    ("project", "p\u{0279}\u{02C8}\u{0251}\u{02A4}\u{025B}kt", "p\u{0279}\u{0259}\u{02A4}\u{02C8}\u{025B}kt"),
    ("object", "\u{02C8}\u{0251}b\u{02A4}\u{025B}kt", "\u{0259}b\u{02A4}\u{02C8}\u{025B}kt"),
    ("permit", "p\u{02C8}\u{025C}\u{0279}m\u{026A}t", "p\u{0259}\u{0279}m\u{02C8}\u{026A}t"),
    ("produce", "p\u{0279}\u{02C8}Od\u{0259}s", "p\u{0279}\u{0259}d\u{02C8}us"),
    ("rebel", "\u{0279}\u{02C8}\u{025B}b\u{1D4A}l", "\u{0279}\u{026A}b\u{02C8}\u{025B}l"),
    ("refuse", "\u{0279}\u{02C8}\u{025B}fjus", "\u{0279}\u{026A}fj\u{02C8}uz"),
    ("subject", "s\u{02C8}\u{028C}b\u{02A4}\u{025B}kt", "s\u{0259}b\u{02A4}\u{02C8}\u{025B}kt"),
    ("survey", "s\u{02C8}\u{025C}\u{0279}vA", "s\u{0259}\u{0279}v\u{02C8}A"),
    ("suspect", "s\u{02C8}\u{028C}sp\u{025B}kt", "s\u{0259}sp\u{02C8}\u{025B}kt"),
    ("conduct", "k\u{02C8}\u{0251}nd\u{028C}kt", "k\u{0259}nd\u{02C8}\u{028C}kt"),
    ("contract", "k\u{02C8}\u{0251}nt\u{0279}\u{00E6}kt", "k\u{0259}nt\u{0279}\u{02C8}\u{00E6}kt"),
    ("contest", "k\u{02C8}\u{0251}nt\u{025B}st", "k\u{0259}nt\u{02C8}\u{025B}st"),
    ("convert", "k\u{02C8}\u{0251}nv\u{025C}\u{0279}t", "k\u{0259}nv\u{02C8}\u{025C}\u{0279}t"),
    ("export", "\u{02C8}\u{025B}ksp\u{0254}\u{0279}t", "\u{025B}ksp\u{02C8}\u{0254}\u{0279}t"),
    ("import", "\u{02C8}\u{026A}mp\u{0254}\u{0279}t", "\u{026A}mp\u{02C8}\u{0254}\u{0279}t"),
    ("increase", "\u{02C8}\u{026A}nk\u{0279}is", "\u{026A}nk\u{0279}\u{02C8}is"),
    ("insult", "\u{02C8}\u{026A}ns\u{028C}lt", "\u{026A}ns\u{02C8}\u{028C}lt"),
    ("progress", "p\u{0279}\u{02C8}\u{0251}\u{0261}\u{0279}\u{025B}s", "p\u{0279}\u{0259}\u{0261}\u{0279}\u{02C8}\u{025B}s"),
    ("protest", "p\u{0279}\u{02C8}Ot\u{025B}st", "p\u{0279}\u{0259}t\u{02C8}\u{025B}st"),
    ("transport", "t\u{0279}\u{02C8}\u{00E6}nsp\u{0254}\u{0279}t", "t\u{0279}\u{00E6}nsp\u{02C8}\u{0254}\u{0279}t"),
];

fn starts_with_vowel_sound(w: &str) -> bool {
    let l = w.to_ascii_lowercase();
    if l.starts_with("hour") || l.starts_with("honest") || l.starts_with("honor") || l.starts_with("heir") {
        return true;
    }
    if l.starts_with("uni") || l.starts_with("use") || l.starts_with("usu") || l.starts_with("eu") || l.starts_with("one") || l.starts_with("once") {
        return false;
    }
    matches!(l.chars().next(), Some('a') | Some('e') | Some('i') | Some('o') | Some('u'))
}

/// The reading of a word that depends on its neighbours: "the" before a vowel sound, the verb or
/// noun reading of `record`/`present`/..., `read`, `lead`, `live`, `wind`, `use`, `close`.
/// `prev` and `next` are the lowercase words next to it (`None` at a pause or an end).
pub fn heteronym(word: &str, prev: Option<&str>, next: Option<&str>) -> Option<String> {
    let verb_ctx = prev.map_or(false, |p| VERB_PREV.contains(&p));
    let noun_ctx = prev.map_or(false, |p| NOUN_PREV.contains(&p));
    match word {
        "the" => {
            if next.map_or(false, starts_with_vowel_sound) {
                return Some("\u{00F0}i".to_string());
            }
            None
        }
        "read" => {
            let past = prev.map_or(false, |p| matches!(p, "had" | "has" | "have" | "was" | "were" | "been" | "already" | "just"));
            if past {
                Some("\u{0279}\u{02C8}\u{025B}d".to_string())
            } else {
                Some("\u{0279}\u{02C8}id".to_string())
            }
        }
        "lead" => Some("l\u{02C8}id".to_string()),
        "live" => {
            let adj = prev.map_or(false, |p| matches!(p, "a" | "the" | "is" | "was" | "are" | "were" | "on" | "very" | "so"));
            if adj {
                Some("l\u{02C8}Iv".to_string())
            } else {
                Some("l\u{02C8}\u{026A}v".to_string())
            }
        }
        "wind" => {
            if verb_ctx {
                Some("w\u{02C8}Ind".to_string())
            } else {
                Some("w\u{02C8}\u{026A}nd".to_string())
            }
        }
        "use" => {
            if noun_ctx || prev.map_or(false, |p| matches!(p, "in" | "no" | "of")) {
                Some("j\u{02C8}us".to_string())
            } else {
                Some("j\u{02C8}uz".to_string())
            }
        }
        "close" => {
            let near = prev.map_or(false, |p| matches!(p, "very" | "so" | "too" | "quite" | "how" | "as" | "is" | "are" | "was" | "were" | "be" | "pretty" | "really"));
            if near && !verb_ctx {
                Some("kl\u{02C8}Os".to_string())
            } else {
                Some("kl\u{02C8}Oz".to_string())
            }
        }
        _ => {
            for (w, noun, verb) in PAIRS.iter() {
                if *w == word {
                    return Some(if verb_ctx { verb.to_string() } else { noun.to_string() });
                }
            }
            None
        }
    }
}
