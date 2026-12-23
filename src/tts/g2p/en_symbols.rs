//! The model symbols of the English front end.
//!
//! Unlike the Portuguese front end, the English one does not keep an inventory of its own: the
//! dictionary of the voice-model maker already writes words in the model's symbols (Misaki US
//! style: A I O W Y for the diphthongs, ʤ ʧ for the affricates, ɹ for r, T for the flap, ᵊ for a
//! syllabic l or n, ᵻ for the reduced vowel before d, s, z), and the letter-to-sound rules write
//! the same style. A `Phone` of an English segment is therefore ONE model symbol (one `char`,
//! interned from the closed vocabulary below), and `to_model_symbols_en` only joins them.

#![allow(dead_code)]

use super::{PauseKind, Phone, Seg};

/// Every symbol the model accepts (the vocabulary list, without the space and without the
/// combining tilde, which this front end never writes). The tests carry their own copy.
pub const VOCAB: &str = "\
;:,.!?\u{2014}\u{2026}\"()\u{201C}\u{201D}\
\u{02A3}\u{02A5}\u{02A6}\u{02A8}\u{1D5D}\u{AB67}AIOQSTWY\u{1D4A}abcdefhijklmnopqrstuvwxyz\
\u{0251}\u{0250}\u{0252}\u{00E6}\u{03B2}\u{0254}\u{0255}\u{00E7}\u{0256}\u{00F0}\u{02A4}\u{0259}\u{025A}\
\u{025B}\u{025C}\u{025F}\u{0261}\u{0265}\u{0268}\u{026A}\u{029D}\u{026F}\u{0270}\u{014B}\u{0273}\u{0272}\u{0274}\
\u{00F8}\u{0278}\u{03B8}\u{0153}\u{0279}\u{027E}\u{027B}\u{0281}\u{027D}\u{0282}\u{0283}\u{0288}\u{02A7}\
\u{028A}\u{028B}\u{028C}\u{0263}\u{0264}\u{03C7}\u{028E}\u{0292}\u{0294}\u{02C8}\u{02CC}\u{02D0}\u{02B0}\u{02B2}\
\u{2193}\u{2192}\u{2197}\u{2198}\u{1D7B}\u{0295}\u{0127}\u{02E4}\u{0291}\u{028F}\u{0289}";

/// The symbols used by the English rules, as named constants.
pub mod ph_en {
    use super::Phone;
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const SECONDARY: Phone = "\u{02CC}"; // ˌ
}

/// The one-symbol `Phone` of a character of the vocabulary (`None` for anything else, including
/// the space).
pub fn intern(c: char) -> Option<Phone> {
    let all: &'static str = VOCAB;
    for (i, v) in all.char_indices() {
        if v == c {
            return Some(&all[i..i + v.len_utf8()]);
        }
    }
    None
}

/// The phones of a string of model symbols (characters outside the vocabulary are dropped).
pub fn intern_str(s: &str) -> Vec<Phone> {
    s.chars().filter_map(intern).collect()
}

/// Is every character of the string a symbol of the vocabulary?
pub fn all_in_vocab(s: &str) -> bool {
    s.chars().all(|c| intern(c).is_some())
}

fn pause_symbol(k: PauseKind) -> &'static str {
    match k {
        PauseKind::Comma => ",",
        PauseKind::Period => ".",
        PauseKind::Question => "?",
        PauseKind::Exclamation => "!",
        PauseKind::Dash => "\u{2014}",
        PauseKind::Paragraph => ".",
    }
}

/// The segments as one string of model symbols: the phones of a word are joined, the words are
/// separated by one space and the punctuation mark of a pause is glued right after the word.
pub fn to_model_symbols_en(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let mut w = String::new();
                for p in phones {
                    w.push_str(p);
                }
                if w.is_empty() {
                    continue;
                }
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&w);
            }
            Seg::Pause(k) => {
                if out.is_empty() {
                    continue;
                }
                // a line break after a mark that already ends the sentence adds nothing
                if *k == PauseKind::Paragraph && (out.ends_with('.') || out.ends_with('!') || out.ends_with('?') || out.ends_with(',') || out.ends_with('\u{2014}')) {
                    continue;
                }
                out.push_str(pause_symbol(*k));
            }
        }
    }
    out
}
