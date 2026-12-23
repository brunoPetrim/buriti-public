//! The public functions of the French front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long). The lead re-exports them
//! with the suffix `_fr` (see NOTES.md).

use super::fr_lex::{self, ph_fr};
use super::fr_norm;
use super::fr_rules::{clitic_phones, letter_name, word_phones};
use super::{PauseKind, Phone, Seg};

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = fr_norm::clean(text)?;
    Ok(fr_norm::normalize_chars(&chars))
}

/// Like `try_normalize`; an empty string when the text is refused (too long).
pub fn normalize(text: &str) -> String {
    try_normalize(text).unwrap_or_default()
}

fn pause_of(ch: char) -> Option<PauseKind> {
    match ch {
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

fn has_vowel_letter(piece: &str) -> bool {
    piece.chars().any(|ch| {
        matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'à' | 'â' | 'ä' | 'é' | 'è' | 'ê' | 'ë' | 'î' | 'ï' | 'ô' | 'ö' | 'ù' | 'û' | 'ü' | 'ÿ' | 'œ')
    })
}

/// One piece of a word (no hyphen). Clitics before an apostrophe (`l'`, `qu'`) join the word that
/// follows. A word without any vowel (sncf, bgl) is spelled by the names of its letters.
fn push_word(segs: &mut Vec<Seg>, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let parts: Vec<&str> = piece.split('\'').collect();
    let main = parts[parts.len() - 1];
    let mut phones: Vec<Phone> = Vec::new();
    for clit in &parts[..parts.len() - 1] {
        if !clit.is_empty() {
            phones.extend(clitic_phones(clit));
        }
    }
    if parts.len() == 1 && !has_vowel_letter(main) && fr_lex::lookup(main).is_none() {
        // spelled, one segment per letter name
        for ch in main.chars() {
            if let Some(name) = letter_name(ch) {
                for n in name.split(' ') {
                    let ph = word_phones(n);
                    if !ph.is_empty() {
                        segs.push(Seg::Word { text: n.to_string(), phones: ph });
                    }
                }
            }
        }
        return;
    }
    if !main.is_empty() {
        phones.extend(word_phones(main));
    }
    if !phones.is_empty() {
        segs.push(Seg::Word { text: piece.to_string(), phones });
    }
}

fn flush(segs: &mut Vec<Seg>, word: &mut String) {
    if word.is_empty() {
        return;
    }
    let w = word.trim_matches(|x| x == '-' || x == '\'').to_string();
    word.clear();
    if w.is_empty() {
        return;
    }
    // a whole hyphenated or elided word in the lexicon (peut-être, aujourd'hui) is one word
    if (w.contains('-') || w.contains('\'')) && fr_lex::lookup(&w).is_some() {
        if let Some(p) = fr_lex::lookup(&w) {
            segs.push(Seg::Word { text: w.clone(), phones: p.to_vec() });
            return;
        }
    }
    for piece in w.split('-') {
        push_word(segs, piece);
    }
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text)?;
    let mut segs: Vec<Seg> = Vec::new();
    let mut word = String::new();
    for ch in norm.chars() {
        if fr_norm::is_letter(ch) || ch == '-' || ch == '\'' {
            word.push(ch);
        } else if let Some(k) = pause_of(ch) {
            flush(&mut segs, &mut word);
            push_pause(&mut segs, k);
        } else {
            flush(&mut segs, &mut word);
        }
    }
    flush(&mut segs, &mut word);
    Ok(segs)
}

/// Like `g2p_text`; no segments when the text is refused.
pub fn g2p(text: &str) -> Vec<Seg> {
    g2p_text(text).unwrap_or_default()
}

/// The stress mark phone, for the tests.
#[allow(dead_code)]
pub(crate) const STRESS: Phone = ph_fr::STRESS;
