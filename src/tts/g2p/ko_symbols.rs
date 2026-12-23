//! The phones of the Korean front end written in the symbols of the target models (Kitten TTS 2,
//! Kokoro and Canora share one vocabulary: IPA characters, a stress mark written right before the vowel
//! of the stressed syllable, words separated by one space, punctuation right after the word).
//!
//! The inventory of `ko_rules::ph_ko` is already written with symbols of the vocabulary (ʌ ɯ ɡ ʨ ʥ ɕ ŋ ɾ
//! and the marks ʰ and ː), so the table is the identity; this file only moves the stress mark and joins
//! the pauses. Unsure (GUESS, to compare with the reference first): the stress on the first syllable,
//! ː for the tense stops, ɕ for ㅅ before i, ɾ for an initial ㄹ.
//!
//! | internal phone(s)                | model symbol(s) |
//! |----------------------------------|-----------------|
//! | a e o u i, ʌ ɯ                   | themselves      |
//! | j w                              | themselves      |
//! | k kʰ kː, t tʰ tː, p pʰ pː        | themselves      |
//! | ɡ d b (voiced lax stops)         | ɡ d b           |
//! | ʨ ʨʰ ʨː ʥ, s sː ɕ ɕː, h          | themselves      |
//! | m n ŋ ɾ l                        | themselves      |
//! | stress                           | ˈ just before the vowel |

use super::ko_rules::ph_ko;
use super::{PauseKind, Phone, Seg};

fn is_vowel_phone(p: Phone) -> bool {
    p == ph_ko::A || p == ph_ko::E || p == ph_ko::EO || p == ph_ko::O || p == ph_ko::U || p == ph_ko::EU || p == ph_ko::I
}

/// The symbols of ONE word as one string, the stress mark moved to the vowel of its syllable (after a
/// glide: ˈ stands between the glide and the vowel).
pub(crate) fn word_symbols_ko(p: &[Phone]) -> String {
    let mut res = String::new();
    let mut pending = false;
    for &ph in p {
        if ph == ph_ko::STRESS {
            pending = true;
            continue;
        }
        if pending && is_vowel_phone(ph) {
            res.push_str(ph_ko::STRESS);
            pending = false;
        }
        res.push_str(ph);
    }
    res
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it (paragraph is written `.`, dash `\u{2014}`).
pub fn to_model_symbols_ko(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_ko(phones);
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
