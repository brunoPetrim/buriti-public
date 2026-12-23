//! The public functions of the Korean front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long).

use super::ko_norm;
use super::ko_rules::word_phones;
use super::{PauseKind, Seg};

/// The text as Hangul words and pause marks, with numbers, dates, money, Latin letters and symbols written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = ko_norm::clean(text)?;
    Ok(ko_norm::normalize_chars(&chars))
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

fn flush(segs: &mut Vec<Seg>, word: &mut String) {
    if word.is_empty() {
        return;
    }
    let phones = word_phones(word);
    if !phones.is_empty() {
        segs.push(Seg::Word { text: std::mem::take(word), phones });
    } else {
        word.clear();
    }
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text)?;
    let mut segs: Vec<Seg> = Vec::new();
    let mut word = String::new();
    for c in norm.chars() {
        if ko_norm::is_letter(c) {
            word.push(c);
        } else if let Some(k) = pause_of(c) {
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
