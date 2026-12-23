//! The phone inventory of the French front end (`ph_fr`), the ASCII notation used by the
//! exceptions lexicon and by the tests, and the lexicon itself.
//!
//! The French phones are already written as the model's symbols (IPA), because the model's own
//! inventory and the French one coincide: the stress mark stands right before the vowel.
//!
//! Lexicon format (`fr_exceptions.txt`): one entry per line, `word phones` (any whitespace between),
//! the phones in ASCII names separated by spaces (`from_ascii_fr`), the stress mark `'` right
//! before the stressed vowel; `#` starts a comment. A malformed line is skipped and counted
//! (`lex_errors`), never a panic. A word with an apostrophe at its end (`l'`) is a clitic that joins
//! the next word.

use super::Phone;
use std::collections::HashMap;
use std::sync::OnceLock;

/// The closed phone inventory of the French front end.
pub mod ph_fr {
    use super::Phone;
    pub const A: Phone = "a";
    pub const A_BACK: Phone = "\u{0251}"; // ɑ
    pub const E: Phone = "e";
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const O_OPEN: Phone = "\u{0254}"; // ɔ
    pub const U: Phone = "u";
    pub const Y: Phone = "y";
    pub const OE_CLOSED: Phone = "\u{00F8}"; // ø
    pub const OE_OPEN: Phone = "\u{0153}"; // œ
    pub const SCHWA: Phone = "\u{0259}"; // ə
    pub const A_NASAL: Phone = "\u{0251}\u{0303}"; // ɑ̃
    pub const E_NASAL: Phone = "\u{025B}\u{0303}"; // ɛ̃
    pub const O_NASAL: Phone = "\u{0254}\u{0303}"; // ɔ̃
    pub const OE_NASAL: Phone = "\u{0153}\u{0303}"; // œ̃
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    pub const H: Phone = "\u{0265}"; // ɥ
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ (the vocabulary has this one, not the ASCII g)
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const ZH: Phone = "\u{0292}"; // ʒ
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NY: Phone = "\u{0272}"; // ɲ
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const L: Phone = "l";
    pub const R: Phone = "\u{0281}"; // ʁ
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
}

use ph_fr as f;

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
const ASCII: &[(&str, Phone)] = &[
    ("a", f::A),
    ("A", f::A_BACK),
    ("e", f::E),
    ("E", f::E_OPEN),
    ("i", f::I),
    ("o", f::O),
    ("O", f::O_OPEN),
    ("u", f::U),
    ("y", f::Y),
    ("2", f::OE_CLOSED),
    ("9", f::OE_OPEN),
    ("@", f::SCHWA),
    ("A~", f::A_NASAL),
    ("E~", f::E_NASAL),
    ("O~", f::O_NASAL),
    ("9~", f::OE_NASAL),
    ("j", f::J),
    ("w", f::W),
    ("H", f::H),
    ("p", f::P),
    ("b", f::B),
    ("t", f::T),
    ("d", f::D),
    ("k", f::K),
    ("g", f::G),
    ("f", f::F),
    ("v", f::V),
    ("s", f::S),
    ("z", f::Z),
    ("S", f::SH),
    ("Z", f::ZH),
    ("m", f::M),
    ("n", f::N),
    ("N", f::NY),
    ("G", f::NG),
    ("l", f::L),
    ("R", f::R),
    ("'", f::STRESS),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub fn from_ascii_fr(name: &str) -> Option<Phone> {
    ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
#[allow(dead_code)]
pub fn ascii_name_fr(p: Phone) -> &'static str {
    ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
#[allow(dead_code)]
pub fn ascii_string_fr(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_fr(p)).collect::<Vec<_>>().join(" ")
}

/// A plant of the tests (`BURITI_PLANT_A41_FR=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_FR").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

const RAW: &str = include_str!("../data/fr_exceptions.txt");

#[allow(dead_code)]
struct Lex {
    map: HashMap<String, Vec<Phone>>,
    errors: Vec<String>,
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map = HashMap::new();
        let mut errors = Vec::new();
        for (n, line) in RAW.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            if line.trim().is_empty() {
                continue;
            }
            let (word, ph) = match line.trim_start().split_once(char::is_whitespace) {
                Some(x) => x,
                None => {
                    errors.push(format!("line {}: no phones", n + 1));
                    continue;
                }
            };
            let word = word.trim().to_string();
            let mut phones: Vec<Phone> = Vec::new();
            let mut ok = !word.is_empty();
            for tok in ph.split_whitespace() {
                match from_ascii_fr(tok) {
                    Some(p) => phones.push(p),
                    None => {
                        errors.push(format!("line {}: unknown phone {}", n + 1, tok));
                        ok = false;
                    }
                }
            }
            if ok && !phones.is_empty() {
                if map.insert(word.clone(), phones).is_some() {
                    errors.push(format!("line {}: duplicate word {}", n + 1, word));
                }
            } else if phones.is_empty() {
                errors.push(format!("line {}: no phones", n + 1));
            }
        }
        Lex { map, errors }
    })
}

/// The lexicon entry of a lowercase word.
pub(crate) fn lookup(word: &str) -> Option<&'static [Phone]> {
    lex().map.get(word).map(|v| v.as_slice())
}

/// The problems found while reading the file (empty when the file is well formed).
#[cfg(test)]
pub(crate) fn lex_errors() -> &'static [String] {
    &lex().errors
}

/// How many entries the lexicon has.
#[cfg(test)]
pub(crate) fn lex_len() -> usize {
    lex().map.len()
}
