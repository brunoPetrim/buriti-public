//! The phones of the Swahili front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and Kokoro were trained on the output of espeak-ng (`sw`) folded by misaki's tie
//! table, with one shared phoneme vocabulary (the same one the Portuguese front end writes, see
//! `pt_symbols.rs`). The front end keeps its own inventory (`ph_sw`) and this file is the only place
//! that knows the models' conventions. Nothing here reads espeak-ng.
//!
//! | internal phone(s)                | model symbol(s)        | status |
//! |----------------------------------|------------------------|--------|
//! | a e i o u                        | a e i o u              | plain; UNSURE whether espeak writes e and o as the open vowels |
//! | j w h f v s z t d k p b l m n    | themselves             | plain |
//! | ɡ                                | ɡ (U+0261)             | plain |
//! | tʃ, dʒ                           | ʧ, ʤ                   | as pt (misaki ties); UNSURE whether espeak writes j as ɟ |
//! | ʃ θ ð ɣ x ɲ ŋ                    | themselves             | plain |
//! | r                                | r                      | UNSURE (trill r, not the tap) |
//! | syllabic m, syllabic n           | m, n                   | the model vocabulary has no syllabic mark (U+0329) |
//! | prenasalised stops mb nd nj ŋɡ nz | two symbols: m b, n d, n ʤ, ŋ ɡ, n z | the superscript nasals of the IPA (ᵐ ⁿ ᵑ) are NOT in the vocabulary |
//! | stress mark                      | ˈ moved to just before the vowel (or the syllabic nasal) | as pt |
//! | pauses                           | , . ? ! and the dash   | as pt: paragraph is written as "." |
//!
//! There are no diphthongs in Swahili (every vowel letter is a syllable) and no length: nothing is
//! folded into the I A W O symbols of the Portuguese table.
//!
//! Not covered: secondary stress and the phrase-level linking of the final consonant with the next word.

use super::sw_rules::ph_sw;
use super::{PauseKind, Phone, Seg};

fn is_vowel_phone(p: Phone) -> bool {
    p == ph_sw::A || p == ph_sw::E || p == ph_sw::I || p == ph_sw::O || p == ph_sw::U || p == ph_sw::M_SYL || p == ph_sw::N_SYL
}

/// The symbol of a phone.
fn plain(p: Phone) -> &'static str {
    if p == ph_sw::TCH {
        "\u{02A7}" // ʧ
    } else if p == ph_sw::DZH {
        "\u{02A4}" // ʤ
    } else if p == ph_sw::M_SYL {
        "m"
    } else if p == ph_sw::N_SYL {
        "n"
    } else {
        p
    }
}

/// The symbols of ONE word (the phones of a `Seg::Word`) as one string, the stress mark moved to the
/// vowel (or the syllabic nasal) of its syllable. A mark with no vowel after it is dropped.
pub(crate) fn word_symbols_sw(p: &[Phone]) -> String {
    let mut res = String::new();
    let mut pending = false;
    for &cur in p {
        if cur == ph_sw::STRESS {
            pending = true;
            continue;
        }
        if pending && is_vowel_phone(cur) {
            res.push_str(ph_sw::STRESS);
            pending = false;
        }
        res.push_str(plain(cur));
    }
    res
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it.
pub fn to_model_symbols_sw(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_sw(phones);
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
