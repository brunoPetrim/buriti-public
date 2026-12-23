//! The public functions of the Danish front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long), plus the closed phone
//! inventory `ph_da` and its ASCII codes (the notation of the lexicon and of the tests).
//!
//! In `mod.rs` they are re-exported with the language suffix (`normalize_da`, `g2p_da`, ...), see
//! NOTES.md.
//!
//! The ASCII CODES (one character per phone) are used by the exceptions lexicon and by the tests:
//!   a=a  A=\u{251}  e=e  E=\u{25b}  i=i  o=o  O=\u{254}  u=u  y=y  2=\u{f8}  9=\u{153}  @=\u{259}  6=\u{250}
//!   I=\u{26a}  U=\u{28a}  p b t d k f v s h m n l j w z as themselves  g=\u{261}  S=\u{255}  C=\u{2a8}
//!   F=\u{283}  N=\u{14b}  R=\u{281}  D=\u{f0}  ?=\u{294}  :=\u{2d0}  '=\u{2c8}  ,=\u{2cc}

use super::da_norm;
use super::da_rules::{letter_pieces, word_phones};
use super::{PauseKind, Phone, Seg};

/// The closed phone inventory of the Danish front end (IPA, as the model's vocabulary writes it).
pub mod ph_da {
    use crate::tts::g2p::Phone;
    // vowels
    pub const A: Phone = "a";
    pub const A_BACK: Phone = "\u{0251}"; // \u{251}
    pub const E: Phone = "e";
    pub const E_OPEN: Phone = "\u{025B}"; // \u{25b}
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const O_OPEN: Phone = "\u{0254}"; // \u{254}
    pub const U: Phone = "u";
    pub const Y: Phone = "y";
    pub const OE: Phone = "\u{00F8}"; // \u{f8}
    pub const OE_OPEN: Phone = "\u{0153}"; // \u{153}
    pub const SCHWA: Phone = "\u{0259}"; // \u{259}
    pub const VOC_R: Phone = "\u{0250}"; // \u{250} (the vowel r, and the -er ending)
    pub const I_SHORT: Phone = "\u{026A}"; // \u{26a} (second part of a falling diphthong)
    pub const U_SHORT: Phone = "\u{028A}"; // \u{28a}
    // consonants
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // \u{261} (the one of the vocabulary)
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const SJ: Phone = "\u{0255}"; // \u{255} (sj, skj, ch)
    pub const TSJ: Phone = "\u{02A8}"; // \u{2a8} (tj)
    pub const SH: Phone = "\u{0283}"; // \u{283} (loanwords: show)
    pub const H: Phone = "h";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // \u{14b}
    pub const L: Phone = "l";
    pub const R: Phone = "\u{0281}"; // \u{281} (the Danish r before a vowel)
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    pub const Z: Phone = "z";
    pub const DH: Phone = "\u{00F0}"; // \u{f0} (the soft d)
    // prosody
    pub const STOD: Phone = "\u{0294}"; // \u{294} (the stod, only where the lexicon says so)
    pub const LONG: Phone = "\u{02D0}"; // \u{2d0}
    pub const STRESS: Phone = "\u{02C8}"; // \u{2c8}
    pub const SECONDARY: Phone = "\u{02CC}"; // \u{2cc}
}

use self::ph_da as ph;

/// (ASCII code, phone): the notation of the lexicon and of the tests. One character per phone.
const ASCII: &[(&str, Phone)] = &[
    ("a", ph::A),
    ("A", ph::A_BACK),
    ("e", ph::E),
    ("E", ph::E_OPEN),
    ("i", ph::I),
    ("o", ph::O),
    ("O", ph::O_OPEN),
    ("u", ph::U),
    ("y", ph::Y),
    ("2", ph::OE),
    ("9", ph::OE_OPEN),
    ("@", ph::SCHWA),
    ("6", ph::VOC_R),
    ("I", ph::I_SHORT),
    ("U", ph::U_SHORT),
    ("p", ph::P),
    ("b", ph::B),
    ("t", ph::T),
    ("d", ph::D),
    ("k", ph::K),
    ("g", ph::G),
    ("f", ph::F),
    ("v", ph::V),
    ("s", ph::S),
    ("S", ph::SJ),
    ("C", ph::TSJ),
    ("F", ph::SH),
    ("h", ph::H),
    ("m", ph::M),
    ("n", ph::N),
    ("N", ph::NG),
    ("l", ph::L),
    ("R", ph::R),
    ("j", ph::J),
    ("w", ph::W),
    ("z", ph::Z),
    ("D", ph::DH),
    ("?", ph::STOD),
    (":", ph::LONG),
    ("'", ph::STRESS),
    (",", ph::SECONDARY),
];

/// The phone with this ASCII code (`None` for an unknown code).
pub fn from_ascii_da(name: &str) -> Option<Phone> {
    ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII code of a phone (`"?"` is the code of the stod; a symbol outside the inventory gives `"#"`).
pub fn ascii_name_da(p: Phone) -> &'static str {
    ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("#")
}

/// The phones as their codes written one after the other (the notation of the tests).
pub fn ascii_string_da(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_da(p)).collect::<Vec<_>>().concat()
}

/// A string of ASCII codes (the lexicon notation) as phones; an unknown character is skipped.
pub fn phones_from_codes(spec: &str) -> Vec<Phone> {
    let mut out: Vec<Phone> = Vec::new();
    for c in spec.chars() {
        if let Some((_, p)) = ASCII.iter().find(|(n, _)| n.chars().next() == Some(c)) {
            out.push(*p);
        }
    }
    out
}

/// A plant of the tests (`BURITI_PLANT_A41_DA=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_DA").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = da_norm::clean(text)?;
    Ok(da_norm::normalize_chars(&chars))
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
    piece.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | '\u{e6}' | '\u{f8}' | '\u{e5}'))
}

/// One piece of a word (no hyphen). A word without any vowel (dk, tv) is spelled by the names of
/// its letters; a word the rules cannot read at all gives no segment.
fn push_word(segs: &mut Vec<Seg>, piece: &str) {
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
        for (name, codes) in letter_pieces(c) {
            let lp = phones_from_codes(codes);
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
        if da_norm::is_letter(c) || c == '-' {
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
