//! The phones of the Spanish front end written in the symbols of the target models.
//!
//! Kitten TTS 2 and Kokoro were trained on the output of espeak-ng (`es`, with ties) folded by
//! misaki's tie table, with one shared phoneme vocabulary (the same one the Portuguese front end
//! writes, see `pt_symbols.rs`). The front end keeps its own inventory (`ph_es`) and this file is the
//! only place that knows the models' conventions. Nothing here reads espeak-ng.
//!
//! | internal phone(s)                | model symbol(s)        | status |
//! |----------------------------------|------------------------|--------|
//! | a e i o u                        | a e i o u              | plain |
//! | j w (on-glides: hielo, huevo)    | j w                    | UNSURE (espeak may write them as i u without the glide mark) |
//! | a + ɪ, e + ɪ                     | I, A                   | as pt (misaki folds a^ɪ e^ɪ) |
//! | a + ʊ                            | W                      | as pt (a^ʊ) |
//! | o + ɪ, e + ʊ                     | o ɪ, e ʊ              | UNSURE: not folded by misaki (only ɔ^ɪ is) |
//! | o + ʊ                            | O                      | (o^ʊ) rare in Spanish |
//! | tʃ                               | ʧ                      | as pt |
//! | ɡ ɣ β ð θ x ʝ ʎ ɲ ŋ ɾ r         | themselves             | plain |
//! | stress mark                      | ˈ or ˌ moved to just before the vowel | as pt |
//! | pauses                           | , . ? ! and the dash   | as pt: paragraph is written as "." |
//!
//! Not covered: the secondary stress of long words that espeak may write, and the phrase-level
//! linking of the final consonant of a word with the vowel of the next.

use super::es_rules::ph_es;
use super::{PauseKind, Phone, Seg};

fn is_vowel_phone(p: Phone) -> bool {
    p == ph_es::A || p == ph_es::E || p == ph_es::I || p == ph_es::O || p == ph_es::U
}

fn is_mark(s: &str) -> bool {
    s == ph_es::STRESS || s == ph_es::STRESS2
}

/// The symbol of a phone that has no context rule.
fn plain(p: Phone) -> &'static str {
    if p == ph_es::TCH {
        "\u{02A7}" // ʧ
    } else {
        p
    }
}

/// The symbols of ONE word (the phones of a `Seg::Word`) as one string, the stress mark moved to the
/// vowel of its syllable.
pub(crate) fn word_symbols_es(p: &[Phone]) -> String {
    let mut items: Vec<(String, bool)> = Vec::new(); // (symbol, is a vowel symbol)
    let n = p.len();
    let mut i = 0;
    while i < n {
        let cur = p[i];
        if cur == ph_es::STRESS || cur == ph_es::STRESS2 {
            items.push((cur.to_string(), false));
            i += 1;
            continue;
        }
        if is_vowel_phone(cur) && i + 1 < n && (p[i + 1] == ph_es::OFF_I || p[i + 1] == ph_es::OFF_U) {
            let off_i = p[i + 1] == ph_es::OFF_I;
            if cur == ph_es::A && off_i {
                items.push(("I".to_string(), true));
            } else if cur == ph_es::E && off_i {
                items.push(("A".to_string(), true));
            } else if cur == ph_es::A && !off_i {
                items.push(("W".to_string(), true));
            } else if cur == ph_es::O && !off_i {
                items.push(("O".to_string(), true));
            } else {
                // o + ɪ, e + ʊ and the rest: the vowel and the off-glide as two symbols
                items.push((cur.to_string(), true));
                items.push((p[i + 1].to_string(), false));
            }
            i += 2;
            continue;
        }
        items.push((plain(cur).to_string(), is_vowel_phone(cur)));
        i += 1;
    }
    // a stress mark stands right before the vowel of its syllable, not before the onset
    let mut res: Vec<String> = Vec::new();
    let mut pending: Option<String> = None;
    for (s, v) in items {
        if is_mark(&s) {
            pending = Some(s);
        } else {
            if v {
                if let Some(m) = pending.take() {
                    res.push(m);
                }
            }
            res.push(s);
        }
    }
    res.concat()
}

/// The segments as the string the models take: words separated by one space, the punctuation mark of
/// each pause glued to the word before it.
pub fn to_model_symbols_es(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                let w = word_symbols_es(phones);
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
