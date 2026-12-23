//! The phones of the French front end written in the symbols of the target models.
//!
//! Kitten TTS 2, Kokoro and Canora were trained on the output of espeak-ng (`fr-fr`) folded by
//! misaki's tie table, with one shared phoneme vocabulary. The French inventory of `ph_fr` is
//! already written in those symbols (IPA; the nasal vowels are the base vowel plus the combining
//! tilde U+0303, which the vocabulary has as a symbol of its own; the g is U+0261), and the stress
//! mark already stands right before the vowel of the stressed syllable, so this file only joins
//! the pieces: one space between words, the punctuation mark of each pause.
//!
//! | internal phone(s)              | model symbol(s)               | status |
//! |--------------------------------|-------------------------------|--------|
//! | a e i o u y ø œ ə ɛ ɔ ɑ        | themselves                    | UNSURE: espeak may write /ɑ/ as a, ø as ø, ə as ə |
//! | ɑ̃ ɛ̃ ɔ̃ œ̃                       | base vowel + U+0303           | UNSURE: espeak ties |
//! | j w ɥ                          | themselves                    | |
//! | ʃ ʒ ɲ ŋ ʁ ɡ                    | themselves                    | |
//! | stress                         | ˈ before the vowel            | UNSURE: monosyllables of function words have none |
//! | pauses                         | , . ? ! and the dash          | paragraph is written as "." (as pt) |
//!
//! Not covered: secondary stress (ˌ), liaison marks.

use super::{PauseKind, Seg};

/// The symbols as strings: one string per phone, " " between words, the mark of each pause.
pub fn to_model_symbols_fr_vec(segs: &[Seg]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                if !out.is_empty() {
                    out.push(" ".to_string());
                }
                for p in phones {
                    out.push((*p).to_string());
                }
            }
            Seg::Pause(k) => out.push(
                match k {
                    PauseKind::Comma => ",",
                    PauseKind::Period => ".",
                    PauseKind::Question => "?",
                    PauseKind::Exclamation => "!",
                    PauseKind::Dash => "\u{2014}",
                    PauseKind::Paragraph => ".",
                }
                .to_string(),
            ),
        }
    }
    out
}

/// The segments as the one string the model is fed with (words separated by one space,
/// punctuation glued after the word it follows).
pub fn to_model_symbols_fr(segs: &[Seg]) -> String {
    let mut out = String::new();
    for sym in to_model_symbols_fr_vec(segs) {
        out.push_str(&sym);
    }
    out
}
