//! The public functions of the Brazilian Portuguese front end: `normalize`, `g2p` and the
//! `Result` forms `try_normalize` and `g2p_text` (they report a text that is too long and the
//! variant that is not implemented).

use super::pt_norm;
use super::pt_rules::{letter_name, word_phones};
use super::{PauseKind, PtVariant, Seg, ERR_VARIANT_UNSUPPORTED};

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str, v: PtVariant) -> Result<String, String> {
    if v != PtVariant::Br {
        return Err(ERR_VARIANT_UNSUPPORTED.to_string());
    }
    let chars = pt_norm::clean(text)?;
    Ok(pt_norm::normalize_chars(&chars))
}

/// Like `try_normalize`; an empty string when the text is refused (too long, variant not implemented).
pub fn normalize(text: &str, v: PtVariant) -> String {
    try_normalize(text, v).unwrap_or_default()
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

/// One piece of a word (no hyphen). A word without any vowel (cpf, bgl) is spelled by the names of
/// its letters; a word the rules cannot read at all gives no segment.
fn push_word(segs: &mut Vec<Seg>, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let phones = word_phones(piece);
    let has_vowel_letter = piece.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'á' | 'à' | 'â' | 'ã' | 'é' | 'ê' | 'í' | 'ó' | 'ô' | 'õ' | 'ú' | 'ü' | 'y'));
    if !phones.is_empty() && has_vowel_letter {
        segs.push(Seg::Word { text: piece.to_string(), phones });
        return;
    }
    // spelled
    let mut any = false;
    for c in piece.chars() {
        if let Some(name) = letter_name(c) {
            let ph = word_phones(name);
            if !ph.is_empty() {
                segs.push(Seg::Word { text: name.to_string(), phones: ph });
                any = true;
            }
        }
    }
    if !any && !phones.is_empty() {
        segs.push(Seg::Word { text: piece.to_string(), phones });
    }
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(text: &str, v: PtVariant) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text, v)?;
    let mut segs: Vec<Seg> = Vec::new();
    let mut word = String::new();
    // a closure cannot borrow `segs` twice, so the word is flushed by this small helper
    fn flush(segs: &mut Vec<Seg>, word: &mut String) {
        if word.is_empty() {
            return;
        }
        for piece in word.split('-') {
            push_word(segs, piece);
        }
        word.clear();
    }
    for c in norm.chars() {
        if super::pt_norm::is_letter(c) || c == '-' {
            word.push(c);
        } else if let Some(k) = pause_of(c) {
            flush(&mut segs, &mut word);
            push_pause(&mut segs, k);
        } else {
            flush(&mut segs, &mut word);
        }
    }
    flush(&mut segs, &mut word);
    // a text does not end with a pause that has no word before it
    Ok(segs)
}

/// Like `g2p_text`; no segments when the text is refused.
pub fn g2p(text: &str, v: PtVariant) -> Vec<Seg> {
    g2p_text(text, v).unwrap_or_default()
}
