//! The phones of the Danish front end written in the symbols of the target models.
//!
//! Kitten TTS 2 (and Kokoro) were trained on the output of espeak-ng folded by misaki's tie table,
//! with one shared phoneme vocabulary. The inventory of `ph_da` is already written with the
//! vocabulary's symbols (IPA letters, the affricate \u{2a8} as one symbol, the length mark \u{2d0}, the
//! stod \u{294}, the secondary stress \u{2cc}) and the stress mark already stands right before the
//! stressed vowel, so this file only joins the phones, separates the words with one space and
//! writes the punctuation right after the word it follows.
//!
//! | internal phone | model symbol | note |
//! |----------------|--------------|------|
//! | a e \u{25b} i o \u{254} u y \u{f8} \u{153} \u{259} \u{250} \u{26a} \u{28a} \u{251} | the same | vowels |
//! | p b t d f v s h m n l j w z | the same | |
//! | g | \u{261} | U+0261 (the vocabulary has no plain g) |
//! | \u{255} \u{2a8} \u{283} \u{14b} \u{281} \u{f0} | the same | sj, tj, loan sh, ng, r, the soft d |
//! | stod, length, stress, secondary | \u{294} \u{2d0} \u{2c8} \u{2cc} | |
//! | pauses | , . ? ! and the dash | the paragraph is written as "." |

use super::{PauseKind, Seg};

fn pause_symbol(k: &PauseKind) -> &'static str {
    match k {
        PauseKind::Comma => ",",
        PauseKind::Period => ".",
        PauseKind::Question => "?",
        PauseKind::Exclamation => "!",
        PauseKind::Dash => "\u{2014}",
        PauseKind::Paragraph => ".",
    }
}

/// The segments as the string the models are fed: words separated by one space, each pause
/// written right after the word it follows.
pub fn to_model_symbols_da(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let word: String = phones.iter().copied().collect();
                if word.is_empty() {
                    continue;
                }
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&word);
            }
            Seg::Pause(k) => out.push_str(pause_symbol(k)),
        }
    }
    out
}

/// One sentence of text as the model string (normalise, rules, symbols); the Err is the coded error
/// of a text that is too long.
pub fn phonemes_da(sentence: &str) -> Result<String, String> {
    let segs = super::da::g2p_text(sentence)?;
    Ok(to_model_symbols_da(&segs))
}
