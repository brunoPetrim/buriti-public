//! The public functions of the Swedish front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long), plus the closed phone
//! inventory `ph_sv` and its ASCII names (the notation of the lexicon and of the tests).
//!
//! In `mod.rs` they are re-exported with the language suffix (`normalize_sv`, `g2p_sv`, ...), see
//! NOTES.md.

use super::sv_norm;
use super::sv_rules::{letter_phones, word_phones};
use super::{PauseKind, Phone, Seg};

/// The closed phone inventory of the Swedish front end (IPA, as the model's vocabulary writes it).
pub mod ph_sv {
    use crate::tts::g2p::Phone;
    // vowels
    pub const A: Phone = "a"; // short a
    pub const A_BACK: Phone = "\u{0251}"; // ɑ (the long a is this + length)
    pub const E: Phone = "e";
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ
    pub const AE: Phone = "\u{00E6}"; // æ (ä and short e before r)
    pub const I: Phone = "i";
    pub const I_SHORT: Phone = "\u{026A}"; // ɪ
    pub const O: Phone = "o"; // long å
    pub const O_OPEN: Phone = "\u{0254}"; // ɔ
    pub const U: Phone = "u"; // long o
    pub const U_SHORT: Phone = "\u{028A}"; // ʊ
    pub const U_CENTRAL: Phone = "\u{0289}"; // ʉ (u; the model has no ɵ, see NOTES.md)
    pub const Y: Phone = "y";
    pub const Y_SHORT: Phone = "\u{028F}"; // ʏ
    pub const OE_CLOSED: Phone = "\u{00F8}"; // ø (long ö)
    pub const OE: Phone = "\u{0153}"; // œ (short ö, long ö before r)
    pub const SCHWA: Phone = "\u{0259}"; // ə (unstressed e in an open syllable)
    pub const A_REDUCED: Phone = "\u{0250}"; // ɐ (unstressed a in an open syllable)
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
    pub const H: Phone = "h";
    pub const J: Phone = "j";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const L: Phone = "l";
    pub const R: Phone = "r";
    pub const C: Phone = "\u{0255}"; // ɕ (tj, kj, soft k)
    pub const SJ: Phone = "\u{0283}"; // ʃ (the Swedish sj sound; the model has no ɧ)
    pub const RT: Phone = "\u{0288}"; // ʈ
    pub const RD: Phone = "\u{0256}"; // ɖ
    pub const RN: Phone = "\u{0273}"; // ɳ
    pub const RS: Phone = "\u{0282}"; // ʂ
    // prosody
    pub const LONG: Phone = "\u{02D0}"; // ː
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const SECONDARY: Phone = "\u{02CC}"; // ˌ
}

use self::ph_sv as ph;

/// (ASCII name, phone): the notation of the lexicon and of the tests. A long sound is the name
/// followed by `:` (a separate phone `ː` in the list).
const ASCII: &[(&str, Phone)] = &[
    ("a", ph::A),
    ("A", ph::A_BACK),
    ("e", ph::E),
    ("E", ph::E_OPEN),
    ("&", ph::AE),
    ("i", ph::I),
    ("I", ph::I_SHORT),
    ("o", ph::O),
    ("O", ph::O_OPEN),
    ("u", ph::U),
    ("U", ph::U_SHORT),
    ("0", ph::U_CENTRAL),
    ("y", ph::Y),
    ("Y", ph::Y_SHORT),
    ("2", ph::OE_CLOSED),
    ("9", ph::OE),
    ("@", ph::SCHWA),
    ("6", ph::A_REDUCED),
    ("p", ph::P),
    ("b", ph::B),
    ("t", ph::T),
    ("d", ph::D),
    ("k", ph::K),
    ("g", ph::G),
    ("f", ph::F),
    ("v", ph::V),
    ("s", ph::S),
    ("h", ph::H),
    ("j", ph::J),
    ("m", ph::M),
    ("n", ph::N),
    ("N", ph::NG),
    ("l", ph::L),
    ("r", ph::R),
    ("C", ph::C),
    ("S", ph::SJ),
    ("Rt", ph::RT),
    ("Rd", ph::RD),
    ("Rn", ph::RN),
    ("Rs", ph::RS),
    (":", ph::LONG),
    ("'", ph::STRESS),
    (",", ph::SECONDARY),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub fn from_ascii_sv(name: &str) -> Option<Phone> {
    ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

#[allow(dead_code)]
/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub fn ascii_name_sv(p: Phone) -> &'static str {
    ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

#[allow(dead_code)]
/// The phones as space-separated ASCII names: the stress mark is glued before its vowel and the
/// length mark after it (`k 'A: p`), the notation of the lexicon and of the tests.
pub fn ascii_string_sv(phones: &[Phone]) -> String {
    let mut toks: Vec<String> = Vec::new();
    let mut pending = String::new();
    for &p in phones {
        let name = ascii_name_sv(p);
        if p == ph::STRESS || p == ph::SECONDARY {
            pending.push_str(name);
            continue;
        }
        if p == ph::LONG {
            match toks.last_mut() {
                Some(last) => last.push(':'),
                None => toks.push(":".to_string()),
            }
            continue;
        }
        toks.push(format!("{}{}", pending, name));
        pending.clear();
    }
    if !pending.is_empty() {
        toks.push(pending);
    }
    toks.join(" ")
}

/// A plant of the tests (`BURITI_PLANT_A41_SV=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_sv(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_SV").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_sv(_n: u32) -> bool {
    false
}

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = sv_norm::clean(text)?;
    Ok(sv_norm::normalize_chars(&chars))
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
    piece.chars().any(|c| {
        matches!(
            c,
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' | '\u{e5}' | '\u{e4}' | '\u{f6}' | '\u{e9}' | '\u{e8}' | '\u{ea}' | '\u{eb}' | '\u{fc}' | '\u{e1}' | '\u{e0}' | '\u{e2}' | '\u{f3}' | '\u{f2}' | '\u{f4}' | '\u{f8}' | '\u{e6}' | '\u{ef}' | '\u{ed}' | '\u{ee}' | '\u{fa}' | '\u{f9}' | '\u{fd}'
        )
    })
}

/// One piece of a word (no hyphen). A single letter is read by its name; a word without any vowel
/// (svt, tv) is spelled by the names of its letters; a word the rules cannot read at all gives no
/// segment.
fn push_word(segs: &mut Vec<Seg>, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let count = piece.chars().count();
    if count == 1 {
        if let Some(c) = piece.chars().next() {
            if let Some(lp) = letter_phones(c) {
                if !lp.is_empty() {
                    segs.push(Seg::Word { text: piece.to_string(), phones: lp });
                    return;
                }
            }
        }
    }
    let phones = word_phones(piece);
    if !phones.is_empty() && has_vowel_letter(piece) {
        segs.push(Seg::Word { text: piece.to_string(), phones });
        return;
    }
    let mut any = false;
    for c in piece.chars() {
        if let Some(lp) = letter_phones(c) {
            if !lp.is_empty() {
                segs.push(Seg::Word { text: c.to_string(), phones: lp });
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
        if sv_norm::is_letter(c) || c == '-' {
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
