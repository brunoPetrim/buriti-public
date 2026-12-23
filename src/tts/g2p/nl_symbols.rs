//! The phones of the Dutch front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and Kokoro were trained on the output of espeak-ng (`nl`) folded by misaki's tie table,
//! with one shared phoneme vocabulary (the same one the Portuguese front end writes, see
//! `pt_symbols.rs`). The front end keeps its own inventory (`ph_nl`) and this file is the only place that
//! knows the models' conventions. Nothing here reads espeak-ng.
//!
//! | internal phone(s)                         | model symbol(s)        | status |
//! |-------------------------------------------|------------------------|--------|
//! | ɑ ɛ ɪ ɔ ʏ ə i y u, aː eː oː yː øː          | themselves             | plain (the length mark is a symbol of its own) |
//! | ɛi œy ɑu aːi oːi ui eːu iu ai ɔi yu       | the two characters      | UNSURE: misaki folds only the English ties (aɪ eɪ ɔɪ oʊ aʊ), not these |
//! | tʃ dʒ                                     | ʧ ʤ                    | as pt (loanwords only, from the lexicon) |
//! | ɡ (loanwords)                             | ɡ (U+0261)             | as the misaki fold |
//! | ɣ x ʋ ʃ ʒ ŋ ɲ c h r                       | themselves             | plain |
//! | stress mark                               | ˈ or ˌ moved to just before the vowel | as pt |
//! | pauses                                    | , . ? ! and the dash   | as pt: paragraph is written as "." |
//!
//! Not covered: the secondary stress of compounds that espeak writes, and the linking of the final
//! consonant of a word with the vowel of the next.

use super::nl_rules::{is_vowel_phone, ph_nl};
use super::{PauseKind, Phone, Seg};

fn is_mark(s: &str) -> bool {
    s == ph_nl::STRESS || s == ph_nl::STRESS2
}

/// The symbol of a phone that has no context rule.
fn plain(p: Phone) -> &'static str {
    if p == ph_nl::TSH {
        "\u{02A7}" // ʧ
    } else if p == ph_nl::DZH {
        "\u{02A4}" // ʤ
    } else {
        p
    }
}

/// The symbols of ONE word (the phones of a `Seg::Word`) as one string, the stress mark moved to the
/// vowel of its syllable.
pub(crate) fn word_symbols_nl(p: &[Phone]) -> String {
    let mut res = String::new();
    let mut pending: Option<&str> = None;
    for &ph in p {
        if is_mark(ph) {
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
pub fn to_model_symbols_nl(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_nl(phones);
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
