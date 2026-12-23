//! The phones of the Italian front end written in the symbols of the target models.
//!
//! Kitten TTS 2 (and Kokoro) were trained on the output of espeak-ng (`it`) folded by misaki's tie
//! table, with one shared phoneme vocabulary. The Italian inventory of `ph_it` is already written
//! with the vocabulary's symbols (IPA letters, the affricates as the single symbols \u{2a6} \u{2a3}
//! \u{2a7} \u{2a4}, the length mark \u{2d0}), and the stress mark already stands right before the
//! stressed vowel, so this file only joins the phones, separates the words with one space and writes
//! the punctuation right after the word it follows.
//!
//! | internal phone              | model symbol | note |
//! |-----------------------------|--------------|------|
//! | a e \u{25b} i o \u{254} u   | the same     | open and closed e, o |
//! | j w                         | the same     | the glides of ia, ie, io, uo |
//! | p b t d k f v s z m n l r   | the same     | |
//! | g                           | \u{261}      | U+0261 (the vocabulary has no plain g) |
//! | \u{283} \u{14b} \u{272} \u{28e} | the same | sc, n before k g, gn, gli |
//! | ts dz tS dZ                 | \u{2a6} \u{2a3} \u{2a7} \u{2a4} | one symbol each |
//! | length                      | \u{2d0}      | after a double consonant and after a long stressed vowel |
//! | stress                      | \u{2c8}      | before the vowel |
//! | pauses                      | , . ? ! and the dash | the paragraph is written as "." |
//!
//! Not covered: the secondary stress (\u{2cc}) of the long words and the falling diphthongs written
//! as one symbol: a falling diphthong is the vowel followed by i or u.

use super::{PauseKind, Seg};

const PUNCT_COMMA: &str = ",";

fn pause_symbol(k: &PauseKind) -> &'static str {
    match k {
        PauseKind::Comma => PUNCT_COMMA,
        PauseKind::Period => ".",
        PauseKind::Question => "?",
        PauseKind::Exclamation => "!",
        PauseKind::Dash => "\u{2014}",
        PauseKind::Paragraph => ".",
    }
}

/// The segments as the string the models are fed: words separated by one space, each pause
/// written right after the word it follows.
pub fn to_model_symbols_it(segs: &[Seg]) -> String {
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
pub fn phonemes_it(sentence: &str) -> Result<String, String> {
    let segs = super::it::g2p_text(sentence)?;
    Ok(to_model_symbols_it(&segs))
}
