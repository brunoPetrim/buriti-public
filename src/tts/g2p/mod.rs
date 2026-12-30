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

// ---- languages of the Kitten TTS 2 voices (0.9.1): one front end per language, see NOTES of each in docs/studies-2026-12-23/
mod es;
mod es_lex;
mod es_norm;
mod es_numbers;
mod es_rules;
mod es_symbols;

#[cfg(test)]
mod es_cases;
#[cfg(test)]
mod es_tests;

pub use es::{g2p as g2p_es, g2p_text as g2p_text_es, normalize as normalize_es, try_normalize as try_normalize_es};
pub use es_symbols::to_model_symbols_es;
mod it;
mod it_lex;
mod it_norm;
mod it_numbers;
mod it_rules;
mod it_symbols;

#[cfg(test)]
mod it_cases;
#[cfg(test)]
mod it_tests;

pub use it::{g2p as g2p_it, g2p_text as g2p_text_it, normalize as normalize_it, try_normalize as try_normalize_it};
pub use it_symbols::{phonemes_it, to_model_symbols_it};
mod fr;
mod fr_lex;
mod fr_norm;
mod fr_numbers;
mod fr_rules;
mod fr_symbols;

#[cfg(test)]
mod fr_cases;
#[cfg(test)]
mod fr_tests;

pub use fr::{g2p as g2p_fr, g2p_text as g2p_text_fr, normalize as normalize_fr, try_normalize as try_normalize_fr};
pub use fr_symbols::{to_model_symbols_fr, to_model_symbols_fr_vec};
mod en;
mod en_dict;
mod en_lex;
mod en_norm;
mod en_numbers;
mod en_rules;
mod en_symbols;

#[cfg(test)]
mod en_cases;
#[cfg(test)]
mod en_real_tests;
#[cfg(test)]
mod en_tests;

pub use en::{g2p as g2p_en, g2p_text as g2p_text_en, normalize as normalize_en, try_normalize as try_normalize_en};
pub use en_dict::EnDict;
pub use en_symbols::to_model_symbols_en;
mod ru;
mod ru_lex;
mod ru_norm;
mod ru_numbers;
mod ru_rules;
mod ru_stress;
mod ru_symbols;

#[cfg(test)]
mod ru_cases;
#[cfg(test)]
mod ru_tests;

pub use ru::{g2p_ru, g2p_text_ru, normalize_ru, try_normalize_ru};
pub use ru_rules::ph_ru;
pub use ru_symbols::to_model_symbols_ru;
mod ja;
mod ja_kokoro; // the symbols of Kokoro (a71)
mod ja_lex;
mod ja_norm;
mod ja_numbers;
mod ja_rules;
mod ja_symbols;

#[cfg(test)]
mod ja_tests;

pub use ja::{g2p as g2p_ja, g2p_text as g2p_text_ja, normalize as normalize_ja, try_normalize as try_normalize_ja};
pub use ja_kokoro::to_model_symbols_ja_kokoro;
pub use ja_symbols::to_model_symbols_ja;
mod de;
mod de_lex;
mod de_norm;
mod de_numbers;
mod de_rules;
mod de_symbols;

#[cfg(test)]
mod de_cases;
#[cfg(test)]
mod de_tests;

pub use de::{g2p as g2p_de, g2p_text as g2p_text_de, normalize as normalize_de, try_normalize as try_normalize_de};
pub use de_symbols::to_model_symbols_de;
mod hi;
mod hi_lex;
mod hi_norm;
mod hi_numbers;
mod hi_rules;
mod hi_symbols;

#[cfg(test)]
mod hi_cases;
#[cfg(test)]
mod hi_tests;

pub use hi::{g2p as g2p_hi, g2p_text as g2p_text_hi, normalize as normalize_hi, try_normalize as try_normalize_hi};
pub use hi_symbols::to_model_symbols_hi;
mod nl;
mod nl_lex;
mod nl_norm;
mod nl_numbers;
mod nl_rules;
mod nl_symbols;

#[cfg(test)]
mod nl_cases;
#[cfg(test)]
mod nl_tests;

pub use nl::{g2p as g2p_nl, g2p_text as g2p_text_nl, normalize as normalize_nl, try_normalize as try_normalize_nl};
pub use nl_symbols::to_model_symbols_nl;
mod sv;
mod sv_lex;
mod sv_norm;
mod sv_numbers;
mod sv_rules;
mod sv_symbols;

#[cfg(test)]
mod sv_cases;
#[cfg(test)]
mod sv_tests;

pub use sv::{g2p as g2p_sv, g2p_text as g2p_text_sv, normalize as normalize_sv, try_normalize as try_normalize_sv};
pub use sv_symbols::{phonemes_sv, to_model_symbols_sv};
mod da;
mod da_lex;
mod da_norm;
mod da_numbers;
mod da_rules;
mod da_symbols;

#[cfg(test)]
mod da_cases;
#[cfg(test)]
mod da_tests;

pub use da::{g2p as g2p_da, g2p_text as g2p_text_da, normalize as normalize_da, try_normalize as try_normalize_da};
pub use da_symbols::{phonemes_da, to_model_symbols_da};
mod fi;
mod fi_lex;
mod fi_norm;
mod fi_numbers;
mod fi_rules;
mod fi_symbols;

#[cfg(test)]
mod fi_cases;
#[cfg(test)]
mod fi_tests;

pub use fi::{g2p as g2p_fi, g2p_text as g2p_text_fi, normalize as normalize_fi, try_normalize as try_normalize_fi};
pub use fi_symbols::to_model_symbols_fi;
mod tr;
mod tr_lex;
mod tr_norm;
mod tr_numbers;
mod tr_rules;
mod tr_symbols;

#[cfg(test)]
mod tr_cases;
#[cfg(test)]
mod tr_tests;

pub use tr::{g2p as g2p_tr, g2p_text as g2p_text_tr, normalize as normalize_tr, try_normalize as try_normalize_tr};
pub use tr_symbols::to_model_symbols_tr;
mod sw;
mod sw_lex;
mod sw_norm;
mod sw_numbers;
mod sw_rules;
mod sw_symbols;

#[cfg(test)]
mod sw_cases;
#[cfg(test)]
mod sw_tests;

pub use sw::{g2p as g2p_sw, g2p_text as g2p_text_sw, normalize as normalize_sw, try_normalize as try_normalize_sw};
pub use sw_symbols::to_model_symbols_sw;
mod ko;
mod ko_lex;
mod ko_norm;
mod ko_numbers;
mod ko_rules;
mod ko_symbols;

#[cfg(test)]
mod ko_cases;
#[cfg(test)]
mod ko_tests;

pub use ko::{g2p as g2p_ko, g2p_text as g2p_text_ko, normalize as normalize_ko, try_normalize as try_normalize_ko};
pub use ko_symbols::to_model_symbols_ko;

// Mandarin for Kokoro v1.1-zh (a72): it writes the symbols of the model itself, not `Seg`
mod zh;
mod zh_dict;
mod zh_norm;
mod zh_sandhi;
mod zh_symbols;

#[cfg(test)]
pub(crate) mod zh_tests; // the small dictionaries are used by the tests of the voice too

pub(crate) use zh::plant_kzh;
pub use zh::ZhFront;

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
