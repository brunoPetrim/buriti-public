//! The public functions of the Swahili front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long).

use super::sw_norm;
use super::sw_rules::{letter_name, ph_sw, word_phones};
use super::{PauseKind, Seg};

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = sw_norm::clean(text)?;
    Ok(sw_norm::normalize_chars(&chars))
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

fn has_vowel_letter(piece: &str) -> bool {
    piece.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u'))
}

/// One piece of a word (no hyphen). A word without any vowel (ccm, tv, pc) is spelled by the names of
/// its letters; a word the rules cannot read at all gives no segment.
fn push_word(segs: &mut Vec<Seg>, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let phones = word_phones(piece);
    if !phones.is_empty() && has_vowel_letter(piece) {
        segs.push(Seg::Word { text: piece.to_string(), phones });
        return;
    }
    let mut any = false;
    for c in piece.chars() {
        if let Some(name) = letter_name(c) {
            for w in name.split(' ') {
                let mut ph = word_phones(w);
                // a spelled letter is always stressed, also when its name is a function word (si, vi)
                if !ph.is_empty() && !ph.contains(&ph_sw::STRESS) {
                    ph.insert(0, ph_sw::STRESS);
                }
                if !ph.is_empty() {
                    segs.push(Seg::Word { text: w.to_string(), phones: ph });
                    any = true;
                }
            }
        }
    }
    if !any && !phones.is_empty() {
        segs.push(Seg::Word { text: piece.to_string(), phones });
    }
}

fn flush(segs: &mut Vec<Seg>, word: &mut String) {
    if word.is_empty() {
        return;
    }
    for piece in word.split('-') {
        push_word(segs, piece);
    }
    word.clear();
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text)?;
    let mut segs: Vec<Seg> = Vec::new();
    let mut word = String::new();
    for c in norm.chars() {
        if sw_norm::is_letter(c) || c == '-' {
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
