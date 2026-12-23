//! The phones of the Russian front end written in the symbols of the target models.
//!
//! Kitten TTS 2 (and Kokoro) were trained on the output of espeak-ng (`ru`) folded by misaki's table, with one
//! shared vocabulary. The rules of `ru_rules` already write IPA, so this table is short:
//!
//! | internal phone            | model symbol(s)        | status |
//! |---------------------------|------------------------|--------|
//! | a e ɛ i o u ɨ ɐ ə ɪ j     | themselves             | UNSURE which reduced vowel espeak picks where |
//! | p b t d k f v s z x m n l r ʃ ʒ ɕ | themselves      | identity |
//! | g                         | ɡ (U+0261)             | misaki fold |
//! | palatalised consonant     | consonant + ʲ (U+02B2) | espeak writes ʲ; the vocabulary has it |
//! | ts (ц)                    | ʦ (U+02A6)             | UNSURE: espeak may write t͡s, or t and s; change `TS_SYM` |
//! | tɕ (ч)                    | ʨ (U+02A8)             | UNSURE: espeak may write tɕ; change `CH_SYM` |
//! | length ː, stress ˈ        | themselves             | the stress stands right before the vowel |
//! | pauses                    | , . ? ! and the dash   | paragraph is written as "." |
//!
//! Not covered: the secondary stress (ˌ) of compound words.

use super::{PauseKind, Phone, Seg};

/// The symbol that stands for the affricate ц (one symbol of the vocabulary).
pub(crate) const TS_SYM: &str = "\u{02A6}";
/// The symbol that stands for the affricate ч (one symbol of the vocabulary).
pub(crate) const CH_SYM: &str = "\u{02A8}";
const G_SYM: &str = "\u{0261}";

/// The model symbols of one phone.
pub(crate) fn symbols_of(p: Phone) -> String {
    match p {
        "ts" => TS_SYM.to_string(),
        "t\u{0255}" => CH_SYM.to_string(),
        "g" => G_SYM.to_string(),
        "g\u{02B2}" => format!("{}\u{02B2}", G_SYM),
        _ => p.to_string(),
    }
}

/// The symbols of the phones of one word, joined.
pub(crate) fn word_symbols_ru(phones: &[Phone]) -> String {
    let mut s = String::new();
    for p in phones {
        s.push_str(&symbols_of(p));
    }
    s
}

/// The segments as the string the models are fed with: words separated by one space, the punctuation mark of
/// a pause written right after the word it follows.
pub fn to_model_symbols_ru(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_ru(phones);
                if w.is_empty() {
                    continue;
                }
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&w);
            }
            Seg::Pause(k) => {
                if out.is_empty() {
                    continue;
                }
                out.push_str(match k {
                    PauseKind::Comma => ",",
                    PauseKind::Period => ".",
                    PauseKind::Question => "?",
                    PauseKind::Exclamation => "!",
                    PauseKind::Dash => "\u{2014}",
                    PauseKind::Paragraph => ".",
                });
            }
        }
    }
    out
}
