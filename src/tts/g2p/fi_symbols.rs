//! The phones of the Finnish front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and Kokoro were trained on the output of espeak-ng folded by misaki's tie table, with
//! one shared phoneme vocabulary (the same one the Portuguese front end writes, see `pt_symbols.rs`).
//! The front end keeps its own inventory (`ph_fi`) and this file is the only place that knows the
//! models' conventions. Nothing here reads espeak-ng.
//!
//! | internal phone(s)                     | model symbol(s)       | status |
//! |---------------------------------------|-----------------------|--------|
//! | ɑ æ e i o u y ø                       | themselves            | plain (UNSURE: espeak may write the vowel of `a` as `ɑ` or `a`) |
//! | ː (length)                            | ː                     | plain, written after the long vowel or consonant |
//! | vowel + ɪ / ʊ / ʏ (diphthongs)        | two symbols           | UNSURE: NOT folded to I, W as pt does (a folded `aɪ` would be `I`) |
//! | tʃ                                    | ʧ                     | as pt |
//! | ɡ ʋ ŋ ʃ ʒ and the plain consonants    | themselves            | plain |
//! | stress marks ˈ ˌ                      | moved to just before the vowel of the syllable | as pt |
//! | pauses                                | , . ? ! and the dash  | as pt: paragraph is written as "." |
//!
//! Not covered: the secondary stress of words of more than four syllables beyond the third, the
//! stress of compounds, and the phrase-level linking of words.

use super::fi_rules::ph_fi;
use super::{PauseKind, Phone, Seg};

fn is_vowel_phone(p: Phone) -> bool {
    p == ph_fi::A || p == ph_fi::AE || p == ph_fi::E || p == ph_fi::I || p == ph_fi::O || p == ph_fi::U || p == ph_fi::Y || p == ph_fi::OE
}

fn is_mark(s: &str) -> bool {
    s == ph_fi::STRESS || s == ph_fi::STRESS2
}

/// The symbol of a phone that has no context rule.
fn plain(p: Phone) -> &'static str {
    if p == ph_fi::TCH {
        "\u{02A7}" // ʧ
    } else {
        p
    }
}

/// The symbols of ONE word (the phones of a `Seg::Word`) as one string, the stress mark moved to the
/// vowel of its syllable.
pub(crate) fn word_symbols_fi(p: &[Phone]) -> String {
    let mut res = String::new();
    let mut pending: Option<&'static str> = None;
    for &ph in p {
        if ph == ph_fi::STRESS || ph == ph_fi::STRESS2 {
            pending = Some(ph);
            continue;
        }
        if is_vowel_phone(ph) {
            if let Some(m) = pending.take() {
                res.push_str(m);
            }
        }
        res.push_str(plain(ph));
    }
    res
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it.
pub fn to_model_symbols_fi(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_fi(phones);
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
