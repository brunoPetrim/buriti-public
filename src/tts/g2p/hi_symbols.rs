//! The phones of the Hindi front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and Kokoro were trained on the output of espeak-ng (`hi`, with ties) folded by misaki's tie
//! table, with one shared phoneme vocabulary (the same one the Portuguese front end writes, see
//! `pt_symbols.rs`). The front end keeps its own inventory (`ph_hi`) and this file is the only place that
//! knows the models' conventions. Nothing here reads espeak-ng.
//!
//! The inventory is already written with the symbols of the vocabulary (ɡ U+0261, ʧ, ʤ, the aspiration
//! mark ʰ after the stop, ː for length, U+0303 for a nasal vowel), so the table is the identity; the one
//! job of this file is the stress mark, which stands right before the VOWEL of its syllable (after the
//! onset), as in `pt_symbols.rs`.
//!
//! | internal phone(s)                | model symbol(s)        | status |
//! |----------------------------------|------------------------|--------|
//! | ə ɑː ɪ iː ʊ uː eː ɛː oː ɔː ɔ æ ɛ | themselves             | UNSURE: espeak may write a and ʌ for ɑ and ə |
//! | nasal vowels                     | vowel + U+0303 (+ ː)   | UNSURE |
//! | kʰ ɡʰ ʧʰ ʤʰ ʈʰ ɖʰ tʰ dʰ pʰ bʰ ɽʰ | stop + ʰ               | UNSURE: espeak may write the voiced ones with ʱ, which is not in the vocabulary |
//! | ʈ ɖ ɳ ɽ ɲ ŋ ʋ ʃ ɾ q x ɣ         | themselves             | plain |
//! | geminate consonant               | consonant + ː          | UNSURE |
//! | stress mark                      | ˈ moved to just before the vowel | as pt |
//! | pauses                           | , . ? ! and the dash   | as pt: paragraph is written as "." |
//!
//! Not covered: secondary stress and the ɦ of ह (written h), the dental mark of त थ द ध (plain t d).

use super::hi_rules::{is_vowel_phone, ph_hi, plant_hi};
use super::{PauseKind, Phone, Seg};

fn is_mark(p: Phone) -> bool {
    p == ph_hi::STRESS || p == ph_hi::STRESS2
}

/// The symbols of ONE word (the phones of a `Seg::Word`) as one string, the stress mark moved to the
/// vowel of its syllable. A mark with no vowel after it is dropped.
pub(crate) fn word_symbols_hi(p: &[Phone]) -> String {
    let mut out = String::new();
    let mut pending: Option<Phone> = None;
    for &ph in p {
        if is_mark(ph) {
            if plant_hi(16) {
                // planted bug: the mark stays before the onset
                out.push_str(ph);
            } else {
                pending = Some(ph);
            }
            continue;
        }
        if is_vowel_phone(ph) {
            if let Some(m) = pending.take() {
                out.push_str(m);
            }
        }
        out.push_str(ph);
    }
    out
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it.
pub fn to_model_symbols_hi(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_hi(phones);
                if w.is_empty() {
                    continue;
                }
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&w);
            }
            Seg::Pause(k) => out.push_str(match k {
                PauseKind::Comma => ",",
                PauseKind::Period => ".",
                PauseKind::Question => "?",
                PauseKind::Exclamation => "!",
                PauseKind::Dash => "\u{2014}",
                PauseKind::Paragraph => ".",
            }),
        }
    }
    out
}
