//! Grapheme-to-phoneme front ends.
//!
//! The output of a front end is a list of `Seg`: words with their phones (a closed IPA inventory,
//! see `ph`) and pauses. The model-specific symbols (espeak/misaki style, see `pt_symbols`) are a
//! table over this inventory and never touch the rules.
//!
//! The ASCII names of the phones (`ascii_name`, `from_ascii`) are used by the exceptions lexicon
//! (`src/tts/data/pt_exceptions.txt`) and by the tests, so that no file depends on how a text
//! editor normalises combining accents.

mod pt;
mod pt_lex;
mod pt_norm;
mod pt_numbers;
mod pt_rules;
mod pt_symbols;

#[cfg(test)]
mod pt_cases_a;
#[cfg(test)]
mod pt_cases_b;
#[cfg(test)]
mod pt_tests;

pub use pt::{g2p, g2p_text, normalize, try_normalize};
pub use pt_symbols::to_model_symbols;

/// One phone of the closed inventory (IPA, see `ph`). The stress mark is a phone of its own and
/// stands right before the ONSET of the stressed syllable (standard IPA); `to_model_symbols`
/// moves it to the espeak position (right before the vowel).
pub type Phone = &'static str;

/// The texts above this many characters are refused (coded error), so a huge input cannot take
/// quadratic time or all the memory.
pub const MAX_TEXT_CHARS: usize = 200_000;

/// Coded errors (English; the screen translates by pattern when a route uses them).
pub const ERR_TEXT_TOO_LONG: &str = "err_tts_text_too_long";
pub const ERR_VARIANT_UNSUPPORTED: &str = "err_tts_variant_unsupported";

/// The Portuguese variants. Only `Br` is implemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtVariant {
    Br,
    Pt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseKind {
    Comma,
    Period,
    Question,
    Exclamation,
    Dash,
    Paragraph,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Seg {
    Word { text: String, phones: Vec<Phone> },
    Pause(PauseKind),
}

/// The closed phone inventory of the Portuguese front end (IPA).
pub mod ph {
    use super::Phone;
    // oral vowels
    pub const A: Phone = "a";
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ
    pub const E: Phone = "e";
    pub const I: Phone = "i";
    pub const O_OPEN: Phone = "\u{0254}"; // ɔ
    pub const O: Phone = "o";
    pub const U: Phone = "u";
    // reduced vowels of the unstressed syllables after the stress
    pub const A_REDUCED: Phone = "\u{0250}"; // ɐ (unstressed a after the stress)
    pub const I_REDUCED: Phone = "\u{026A}"; // ɪ (unstressed e after the stress)
    pub const U_REDUCED: Phone = "\u{028A}"; // ʊ (unstressed o after the stress)
    // nasal vowels
    pub const A_NASAL: Phone = "\u{0250}\u{0303}"; // ɐ̃ (the nasal a of Brazilian Portuguese)
    pub const E_NASAL: Phone = "\u{1EBD}"; // ẽ
    pub const I_NASAL: Phone = "\u{0129}"; // ĩ
    pub const O_NASAL: Phone = "\u{00F5}"; // õ
    pub const U_NASAL: Phone = "\u{0169}"; // ũ
    // semivowels
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    // consonants
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "g";
    pub const TCH: Phone = "t\u{0283}"; // tʃ
    pub const DJ: Phone = "d\u{0292}"; // dʒ
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const ZH: Phone = "\u{0292}"; // ʒ
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NH: Phone = "\u{0272}"; // ɲ
    pub const L: Phone = "l";
    pub const LH: Phone = "\u{028E}"; // ʎ
    pub const TAP: Phone = "\u{027E}"; // ɾ (r between vowels, in clusters and in the coda)
    pub const RHO: Phone = "\u{0281}"; // ʁ (initial r, rr, r after n, l, s)
    // prosody
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
const ASCII: &[(&str, Phone)] = &[
    ("a", ph::A),
    ("E", ph::E_OPEN),
    ("e", ph::E),
    ("i", ph::I),
    ("O", ph::O_OPEN),
    ("o", ph::O),
    ("u", ph::U),
    ("6", ph::A_REDUCED),
    ("I", ph::I_REDUCED),
    ("U", ph::U_REDUCED),
    ("6~", ph::A_NASAL),
    ("e~", ph::E_NASAL),
    ("i~", ph::I_NASAL),
    ("o~", ph::O_NASAL),
    ("u~", ph::U_NASAL),
    ("j", ph::J),
    ("w", ph::W),
    ("p", ph::P),
    ("b", ph::B),
    ("t", ph::T),
    ("d", ph::D),
    ("k", ph::K),
    ("g", ph::G),
    ("tS", ph::TCH),
    ("dZ", ph::DJ),
    ("f", ph::F),
    ("v", ph::V),
    ("s", ph::S),
    ("z", ph::Z),
    ("S", ph::SH),
    ("Z", ph::ZH),
    ("m", ph::M),
    ("n", ph::N),
    ("J", ph::NH),
    ("l", ph::L),
    ("L", ph::LH),
    ("r", ph::TAP),
    ("R", ph::RHO),
    ("'", ph::STRESS),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub fn from_ascii(name: &str) -> Option<Phone> {
    ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub fn ascii_name(p: Phone) -> &'static str {
    ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub fn ascii_string(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name(p)).collect::<Vec<_>>().join(" ")
}

/// The whole result as IPA text: the phones of a word are joined, the words are separated by a
/// space and a pause is its punctuation mark glued to the previous word.
pub fn ipa_string(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                if !out.is_empty() && !out.ends_with('\n') {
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
                PauseKind::Dash => " \u{2014}",
                PauseKind::Paragraph => "\n",
            }),
        }
    }
    out
}

/// A plant of the tests (`BURITI_PLANT_A40_G2P=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A40_G2P").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    false
}
