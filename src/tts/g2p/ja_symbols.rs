//! The Japanese phones written as the symbols of the models.
//!
//! The phones the Japanese rules produce (`ja_rules::ph_ja`) ARE already symbols of the shared
//! vocabulary of Kitten TTS 2 / Kokoro (no separate internal inventory, no stress mark: pitch accent
//! is not written):
//!
//! | what | symbol(s) |
//! |------|-----------|
//! | vowels a i e o, u (unrounded)      | a i e o ɯ |
//! | long vowel (ー, おう, えい, ああ)   | the vowel + ː |
//! | ん before p b m / t d n ts ch r / k g / ny | m / n / ŋ / ɲ |
//! | ん before a vowel, s sh h f y w      | the vowel before it + the combining tilde (U+0303) |
//! | ん at the end of a word, after a pause | ɴ |
//! | っ before a consonant               | the consonant + ː |
//! | し ち つ ふ ひ に                    | ɕ ʨ ʦ ɸ ç ɲ |
//! | じ ず after a pause, ん or っ; elsewhere | ʥ ʣ ; ʑ z |
//! | ら行, が行                          | ɾ, ɡ (U+0261) |
//! | きゃ ぎゃ びゃ ぴゃ みゃ りゃ        | kʲ ɡʲ bʲ pʲ mʲ ɾʲ + vowel (しゃ ちゃ じゃ にゃ ひゃ: ɕ ʨ ʥ ɲ ç + vowel) |
//! | devoiced i, u between voiceless consonants | the vowel is dropped (see `DEVOICE_DROP`) |
//!
//! Words are separated by one space and the pauses are written right after the word.

use super::{PauseKind, Seg};

/// The segments as one string of model symbols.
pub fn to_model_symbols_ja(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                for p in phones {
                    out.push_str(p);
                }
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
