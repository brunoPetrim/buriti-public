//! The public functions of the Italian front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long), plus the closed phone
//! inventory `ph_it` and its ASCII names (the notation of the lexicon tests).
//!
//! In `mod.rs` they are re-exported with the language suffix (`normalize_it`, `g2p_it`, ...), see
//! NOTES.md.

use super::it_norm;
use super::it_rules::{letter_name, letter_phones, word_phones};
use super::{PauseKind, Phone, Seg};

/// The closed phone inventory of the Italian front end (IPA, as the model's vocabulary writes it).
pub mod ph_it {
    use crate::tts::g2p::Phone;
    // vowels
    pub const A: Phone = "a";
    pub const E: Phone = "e";
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const O_OPEN: Phone = "\u{0254}"; // ɔ
    pub const U: Phone = "u";
    // glides
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    // consonants
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ (U+0261, the one of the vocabulary)
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ (n before k, g)
    pub const NH: Phone = "\u{0272}"; // ɲ
    pub const L: Phone = "l";
    pub const LH: Phone = "\u{028E}"; // ʎ
    pub const R: Phone = "r";
    pub const TS: Phone = "\u{02A6}"; // ʦ
    pub const DZ: Phone = "\u{02A3}"; // ʣ
    pub const TSH: Phone = "\u{02A7}"; // ʧ
    pub const DJ: Phone = "\u{02A4}"; // ʤ
    // prosody
    pub const LONG: Phone = "\u{02D0}"; // ː (a double consonant, a long stressed vowel)
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
}

use self::ph_it as ph;

/// (ASCII name, phone): the notation of the tests. A long sound is the name followed by the
/// separate name `:`.
const ASCII: &[(&str, Phone)] = &[
    ("a", ph::A),
    ("e", ph::E),
    ("E", ph::E_OPEN),
    ("i", ph::I),
    ("o", ph::O),
    ("O", ph::O_OPEN),
    ("u", ph::U),
    ("j", ph::J),
    ("w", ph::W),
    ("p", ph::P),
    ("b", ph::B),
    ("t", ph::T),
    ("d", ph::D),
    ("k", ph::K),
    ("g", ph::G),
    ("f", ph::F),
    ("v", ph::V),
    ("s", ph::S),
    ("z", ph::Z),
    ("S", ph::SH),
    ("m", ph::M),
    ("n", ph::N),
    ("N", ph::NG),
    ("J", ph::NH),
    ("l", ph::L),
    ("L", ph::LH),
    ("r", ph::R),
    ("ts", ph::TS),
    ("dz", ph::DZ),
    ("tS", ph::TSH),
    ("dZ", ph::DJ),
    (":", ph::LONG),
    ("'", ph::STRESS),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub fn from_ascii_it(name: &str) -> Option<Phone> {
    ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub fn ascii_name_it(p: Phone) -> &'static str {
    ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub fn ascii_string_it(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_it(p)).collect::<Vec<_>>().join(" ")
}

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = it_norm::clean(text)?;
    Ok(it_norm::normalize_chars(&chars))
}

/// Like `try_normalize`; an empty string when the text is refused (too long).
pub fn normalize(text: &str) -> String {
    try_normalize(text).unwrap_or_default()
}

fn pause_of(c: char) -> Option<PauseKind> {
    match c {
        ',' | ';' | ':' => Some(PauseKind::Comma),
        '.' => Some(PauseKind::Period),
        '?' => Some(PauseKind::Question),
        '!' => Some(PauseKind::Exclamation),
        '\u{2014}' => Some(PauseKind::Dash),
        '\n' => Some(PauseKind::Paragraph),
        _ => None,
    }
}

fn push_pause(segs: &mut Vec<Seg>, k: PauseKind) {
    if segs.is_empty() {
        return;
    }
    if let Some(Seg::Pause(last)) = segs.last() {
        if *last == k {
            return;
        }
    }
    segs.push(Seg::Pause(k));
}

fn has_vowel_letter(piece: &str) -> bool {
    piece.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | '\u{e0}' | '\u{e8}' | '\u{e9}' | '\u{ec}' | '\u{f2}' | '\u{f3}' | '\u{f9}'))
}

/// One piece of a word (no hyphen). A word without any vowel (cgil, rtl) is spelled by the names of
/// its letters; a word the rules cannot read at all gives no segment.
fn push_word(segs: &mut Vec<Seg>, piece: &str) {
    let piece = piece.trim_matches('\'');
    if piece.is_empty() {
        return;
    }
    let phones = word_phones(piece);
    if !phones.is_empty() && has_vowel_letter(piece) {
        segs.push(Seg::Word { text: piece.to_string(), phones });
        return;
    }
    let mut any = false;
    for c in piece.chars() {
        if let Some(name) = letter_name(c) {
            let lp = letter_phones(name);
            if !lp.is_empty() {
                segs.push(Seg::Word { text: name.to_string(), phones: lp });
                any = true;
            }
        }
    }
    if !any && !phones.is_empty() {
        segs.push(Seg::Word { text: piece.to_string(), phones });
    }
}

fn flush(segs: &mut Vec<Seg>, word: &mut String) {
    if word.is_empty() {
        return;
    }
    for piece in word.split('-') {
        push_word(segs, piece);
    }
    word.clear();
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text)?;
    let mut segs: Vec<Seg> = Vec::new();
    let mut word = String::new();
    for c in norm.chars() {
        if it_norm::is_letter(c) || c == '-' || c == '\'' {
            word.push(c);
        } else if let Some(k) = pause_of(c) {
            flush(&mut segs, &mut word);
            push_pause(&mut segs, k);
        } else {
            flush(&mut segs, &mut word);
        }
    }
    flush(&mut segs, &mut word);
    Ok(segs)
}

/// Like `g2p_text`; no segments when the text is refused.
pub fn g2p(text: &str) -> Vec<Seg> {
    g2p_text(text).unwrap_or_default()
}
