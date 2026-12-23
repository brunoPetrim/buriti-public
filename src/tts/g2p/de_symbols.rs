//! The phones of the German front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and Kokoro were trained on the output of espeak-ng (`de`, with ties) folded by misaki's
//! tie table, with one shared phoneme vocabulary (the same one the Portuguese front end writes, see
//! `pt_symbols.rs`). The front end keeps its own inventory (`ph_de`) and this file is the only place that
//! knows the models' conventions. Nothing here reads espeak-ng.
//!
//! | internal phone(s)                         | model symbol(s)    | status |
//! |-------------------------------------------|--------------------|--------|
//! | aɪ, aʊ                                    | I, W               | as pt (misaki folds a^ɪ and a^ʊ) |
//! | ɔɪ (eu, äu)                               | Y                  | UNSURE: misaki folds ɔ^ɪ to Y, but espeak may write ɔʏ for German `eu` (then ɔ ʏ) |
//! | ʦ (z, tz)                                 | ʦ                  | UNSURE: espeak with ties writes t͡s; the vocabulary has ʦ; without ties it would be `ts` |
//! | ʧ (tsch), ʤ                               | ʧ, ʤ              | as pt |
//! | pf                                        | p f                | UNSURE: the vocabulary has no ligature for it |
//! | long vowels                               | vowel + ː          | plain (the vocabulary has ː) |
//! | ɐ ə ɛ ɔ ɪ ʊ ʏ œ ø ç x ʁ ŋ ʃ ʒ ɡ           | themselves         | plain |
//! | stress marks ˈ ˌ                          | moved to just before the vowel | as pt |
//! | pauses                                    | , . ? ! and the dash | as pt: the paragraph is written as "." |
//!
//! Not covered: the glottal stop (espeak does not write it in `de` as far as the author remembers), nasal
//! vowels of French loanwords, and the phrase-level linking of words.

use super::de_rules::{is_vowel_phone, ph_de};
use super::{PauseKind, Phone, Seg};

fn is_mark(s: &str) -> bool {
    s == ph_de::STRESS || s == ph_de::STRESS2
}

/// The symbol of a phone (the diphthongs and the affricates are folded as the models expect).
fn plain(p: Phone) -> &'static str {
    if p == ph_de::AI {
        "I"
    } else if p == ph_de::AU {
        "W"
    } else if p == ph_de::OI {
        "Y"
    } else {
        p
    }
}

/// The symbols of ONE word (the phones of a `Seg::Word`) as one string, the stress mark moved to the
/// vowel of its syllable.
pub(crate) fn word_symbols_de(p: &[Phone]) -> String {
    let mut items: Vec<(&'static str, bool)> = Vec::new(); // (symbol, starts a vowel)
    for &ph in p {
        if is_mark(ph) {
            items.push((ph, false));
            continue;
        }
        items.push((plain(ph), is_vowel_phone(ph)));
    }
    // a stress mark stands right before the vowel of its syllable, not before the onset
    let mut res = String::new();
    let mut pending: Option<&'static str> = None;
    for (s, v) in items {
        if is_mark(s) {
            pending = Some(s);
        } else {
            if v {
                if let Some(m) = pending.take() {
                    res.push_str(m);
                }
            }
            res.push_str(s);
        }
    }
    res
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it.
pub fn to_model_symbols_de(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_de(phones);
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
