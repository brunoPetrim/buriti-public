//! The phones of the Turkish front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and the Kokoro family were trained on the output of espeak-ng (`tr`) in the misaki
//! symbol style. The Turkish inventory of `tr_rules::ph_tr` is already written with the symbols
//! of the vocabulary (the dotless i is the unrounded back vowel, ö is the front rounded
//! mid vowel, ü is `y`, the affricates are the single-symbol ties, the hard g is the script g, a
//! long vowel or consonant carries the length mark). The only job left here is the stress mark:
//! it must stand right before the vowel of the stressed syllable.
//!
//! Not covered: secondary stress, the velar l (not in the vocabulary), vowel reduction.

use super::tr_rules::ph_tr;
use super::{PauseKind, Phone, Seg};

fn is_vowel_phone(p: Phone) -> bool {
    p == ph_tr::A || p == ph_tr::E || p == ph_tr::IDOTLESS || p == ph_tr::I || p == ph_tr::O || p == ph_tr::OE || p == ph_tr::U || p == ph_tr::UE
}

/// The symbols of one word; the stress mark is moved right before the next vowel.
pub fn word_symbols_tr(phones: &[Phone]) -> String {
    let mut out = String::new();
    let mut pending = false;
    for &p in phones {
        if p == ph_tr::STRESS {
            pending = true;
            continue;
        }
        if pending && is_vowel_phone(p) {
            out.push_str(ph_tr::STRESS);
            pending = false;
        }
        out.push_str(p);
    }
    out
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it.
pub fn to_model_symbols_tr(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_tr(phones);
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
