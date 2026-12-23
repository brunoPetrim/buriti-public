//! The phones of the Swedish front end written in the symbols of the target models.
//!
//! Kitten TTS 2 (and Kokoro) were trained on the output of espeak-ng (`sv`) in the misaki style,
//! with one shared phoneme vocabulary. The Swedish inventory of `ph_sv` is already written with the
//! vocabulary's symbols (IPA letters, the length mark U+02D0, the retroflex consonants), and the
//! stress mark already stands right before the stressed vowel, so this file only joins the phones,
//! separates the words with one space and writes the punctuation right after the word it follows.
//!
//! | internal phone                       | model symbol | note |
//! |--------------------------------------|--------------|------|
//! | a, \u{251} e \u{25b} \u{e6} i \u{26a} o \u{254} u \u{28a} \u{289} y \u{28f} \u{f8} \u{153} \u{259} \u{250} | the same | the nine vowels, long and short; the model has no \u{275} and uses \u{289} for the short u |
//! | p b t d k f v s h j m n l r          | the same     | |
//! | g                                    | \u{261}      | U+0261 (the vocabulary has no plain g) |
//! | \u{14b} \u{255} \u{283}              | the same     | ng; tj kj and soft k; the sj sound (the model has no \u{267}, \u{283} is the closest) |
//! | \u{288} \u{256} \u{273} \u{282}      | the same     | rt rd rn rs |
//! | length                               | \u{2d0}      | after a long vowel |
//! | stress                               | \u{2c8} \u{2cc} | before the vowel; the secondary one only inside number compounds |
//! | pauses                               | , . ? ! and the dash | the paragraph is written as "." |
//!
//! Not covered: the retroflex l (written as l, the model has no \u{26d}), the word accents (not required),
//! the consonant length of double letters (only the vowel length is written).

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
pub fn to_model_symbols_sv(segs: &[Seg]) -> String {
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
pub fn phonemes_sv(sentence: &str) -> Result<String, String> {
    let segs = super::sv::g2p_text(sentence)?;
    Ok(to_model_symbols_sv(&segs))
}
