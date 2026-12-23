//! The public functions of the American English front end: `normalize`, `g2p` and the `Result`
//! forms `try_normalize` and `g2p_text` (they report a text that is too long).
//!
//! The words are looked up in the voice-model maker's dictionary (`EnDict`, loaded at run time
//! from a downloaded file, see `en_dict.rs`), after the small hand-written list of
//! `en_lex.rs`; a word that is in neither goes to the letter-to-sound rules of `en_rules.rs`.

use super::en_dict::EnDict;
use super::en_lex;
use super::en_norm;
use super::en_rules;
use super::en_symbols::intern_str;
use super::{PauseKind, Seg};

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = en_norm::clean(text)?;
    Ok(en_norm::normalize_chars(&chars))
}

/// Like `try_normalize`; an empty string when the text is refused (too long).
pub fn normalize(text: &str) -> String {
    try_normalize(text).unwrap_or_default()
}

fn pause_of(c: char) -> Option<PauseKind> {
    match c {
        ',' | ';' | ':' => Some(PauseKind::Comma),
        '.' => Some(PauseKind::Period),
        '?' => Some(PauseKind::Question),
        '!' => Some(PauseKind::Exclamation),
        '\u{2014}' => Some(PauseKind::Dash),
        '\n' => Some(PauseKind::Paragraph),
        _ => None,
    }
}

fn push_pause(segs: &mut Vec<Seg>, k: PauseKind) {
    if segs.is_empty() {
        return;
    }
    if let Some(Seg::Pause(last)) = segs.last() {
        if *last == k {
            return;
        }
    }
    segs.push(Seg::Pause(k));
}

/// Short all-capital words that are read as words, not letter by letter.
const CAPS_WORDS: &[&str] = &[
    "no", "so", "on", "in", "or", "it", "is", "as", "at", "be", "by", "do", "go", "he", "if", "me", "my", "of", "to", "up", "we", "an", "ok", "the", "and", "for", "you", "can", "but", "not", "all",
    "are", "was", "his", "her", "she", "him", "has", "had", "one", "two", "new", "now", "old", "see", "who", "why", "yes", "yet", "day", "did", "get", "how", "man", "may", "off", "our", "out", "say",
    "too", "use", "win", "any", "its", "let", "put", "run", "stop",
];

fn has_vowel_letter(s: &str) -> bool {
    s.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y'))
}

/// Is an all-capital word read as a word (NASA, STOP) rather than spelled (FBI, HTML)?
fn read_as_word(lower: &str) -> bool {
    if CAPS_WORDS.contains(&lower) {
        return true;
    }
    lower.len() >= 4 && has_vowel_letter(lower)
}

fn word_seg(text: &str, sym: &str) -> Option<Seg> {
    let phones = intern_str(sym);
    if phones.is_empty() {
        None
    } else {
        Some(Seg::Word { text: text.to_string(), phones })
    }
}

/// One word of the normalised text (it may have hyphens and apostrophes).
fn push_word(dict: &EnDict, segs: &mut Vec<Seg>, word: &str, prev: Option<&str>, next: Option<&str>) {
    let t = word.trim_matches(|c: char| c == '\'' || c == '-');
    if t.is_empty() {
        return;
    }
    let letters: Vec<char> = t.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.is_empty() {
        return;
    }
    let plain = !t.contains('\'') && !t.contains('-');
    let all_upper = letters.iter().all(|c| c.is_uppercase());
    let key = en_rules::fold(t);
    if key.is_empty() {
        return;
    }
    if plain && all_upper {
        let spelled = if letters.len() == 1 {
            letters[0] != 'A' && letters[0] != 'I'
        } else {
            !read_as_word(&key)
        };
        if spelled {
            if let Some(seg) = word_seg(t, &en_rules::spell(&key)) {
                segs.push(seg);
            }
            return;
        }
    }
    let sym = match en_lex::heteronym(&key, prev, next) {
        Some(s) => s,
        None => match en_lex::lookup(&key) {
            Some(s) => s.to_string(),
            None => dict.symbols(&key),
        },
    };
    if let Some(seg) = word_seg(t, &sym) {
        segs.push(seg);
    }
}

enum Tok {
    W(String),
    P(PauseKind),
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(dict: &EnDict, text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text)?;
    let mut toks: Vec<Tok> = Vec::new();
    let mut word = String::new();
    for c in norm.chars() {
        if en_norm::is_letter(c) || c == '\'' || c == '-' {
            word.push(c);
        } else {
            if !word.is_empty() {
                toks.push(Tok::W(std::mem::take(&mut word)));
            }
            if let Some(k) = pause_of(c) {
                toks.push(Tok::P(k));
            }
        }
    }
    if !word.is_empty() {
        toks.push(Tok::W(word));
    }
    let mut segs: Vec<Seg> = Vec::new();
    for (k, t) in toks.iter().enumerate() {
        match t {
            Tok::P(kind) => push_pause(&mut segs, *kind),
            Tok::W(w) => {
                let prev: Option<String> = if k > 0 {
                    match &toks[k - 1] {
                        Tok::W(p) => Some(en_rules::fold(p)),
                        _ => None,
                    }
                } else {
                    None
                };
                let next: Option<String> = match toks.get(k + 1) {
                    Some(Tok::W(p)) => Some(en_rules::fold(p)),
                    _ => None,
                };
                push_word(dict, &mut segs, w, prev.as_deref(), next.as_deref());
            }
        }
    }
    Ok(segs)
}

/// Like `g2p_text`; no segments when the text is refused.
pub fn g2p(dict: &EnDict, text: &str) -> Vec<Seg> {
    g2p_text(dict, text).unwrap_or_default()
}
