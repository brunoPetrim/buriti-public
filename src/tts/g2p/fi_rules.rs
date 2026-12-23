//! The rules of the Finnish grapheme-to-phoneme conversion, one word at a time.
//!
//! Pipeline: lexicon of exceptions first (`fi_lex`); else `rules_phones`: `units_of` (letters to
//! vowel nuclei and consonant units: long vowels, diphthongs, long consonants, ng, nk, tš) and
//! `assemble` (the stress marks).
//!
//! HAND-WRITTEN from the author's knowledge of Finnish: no dictionary and no espeak-ng data or
//! rules. Finnish spelling is phonemic (one letter, one sound; a doubled letter is a long sound), so
//! the rules are short. The target is what espeak-ng writes for `fi` as far as the author remembers
//! it; the choices that are guesses are marked UNSURE here and listed in NOTES.md:
//! - the vowel of `a` is written `ɑ`, `ä` is `æ`, `ö` is `ø`, `v` is `ʋ`, `r` is the trill symbol `r`;
//! - a long vowel or consonant is the sound followed by `ː`; `ng` is `ŋː`, `nk` is `ŋk`;
//! - diphthongs are two symbols (vowel + `ɪ`, `ʊ` or `ʏ`), not folded to one capital letter;
//! - primary stress on the first syllable of every word, secondary stress on the third syllable of
//!   a word that has at least four syllables (UNSURE where espeak writes it exactly).
//! - the diphthongs that end in y (äy, öy, ey, iy) exist only in the first syllable: elsewhere the
//!   two letters belong to two words of a compound (`kymmentä|yksi`) and stay two vowels;
//!   `ie`, `uo` and `yö` are one nucleus only in the first syllable too.

#![allow(dead_code)]

use super::fi_lex;
use super::Phone;

/// A plant of the tests (`BURITI_PLANT_A41_FI=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_fi(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_FI").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_fi(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the Finnish front end (IPA).
pub mod ph_fi {
    use super::Phone;
    pub const A: Phone = "\u{0251}"; // ɑ (the letter a)
    pub const AE: Phone = "\u{00E6}"; // æ (the letter ä)
    pub const E: Phone = "e";
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const U: Phone = "u";
    pub const Y: Phone = "y";
    pub const OE: Phone = "\u{00F8}"; // ø (the letter ö)
    pub const LONG: Phone = "\u{02D0}"; // ː
    /// second element of a diphthong
    pub const OFF_I: Phone = "\u{026A}"; // ɪ
    pub const OFF_U: Phone = "\u{028A}"; // ʊ
    pub const OFF_Y: Phone = "\u{028F}"; // ʏ
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ
    pub const F: Phone = "f";
    pub const S: Phone = "s";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const ZH: Phone = "\u{0292}"; // ʒ
    pub const TCH: Phone = "t\u{0283}"; // tʃ
    pub const H: Phone = "h";
    pub const V: Phone = "\u{028B}"; // ʋ
    pub const V_PLAIN: Phone = "v"; // only used by a plant of the tests
    pub const J: Phone = "j";
    pub const L: Phone = "l";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const R: Phone = "r";
    /// stress marks: they stand right before the VOWEL of the syllable
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const STRESS2: Phone = "\u{02CC}"; // ˌ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
const FI_ASCII: &[(&str, Phone)] = &[
    ("a", ph_fi::A),
    ("A", ph_fi::AE),
    ("e", ph_fi::E),
    ("i", ph_fi::I),
    ("o", ph_fi::O),
    ("u", ph_fi::U),
    ("y", ph_fi::Y),
    ("O", ph_fi::OE),
    (":", ph_fi::LONG),
    ("I", ph_fi::OFF_I),
    ("U", ph_fi::OFF_U),
    ("Y", ph_fi::OFF_Y),
    ("p", ph_fi::P),
    ("b", ph_fi::B),
    ("t", ph_fi::T),
    ("d", ph_fi::D),
    ("k", ph_fi::K),
    ("g", ph_fi::G),
    ("f", ph_fi::F),
    ("s", ph_fi::S),
    ("S", ph_fi::SH),
    ("Z", ph_fi::ZH),
    ("tS", ph_fi::TCH),
    ("h", ph_fi::H),
    ("v", ph_fi::V),
    ("j", ph_fi::J),
    ("l", ph_fi::L),
    ("m", ph_fi::M),
    ("n", ph_fi::N),
    ("N", ph_fi::NG),
    ("r", ph_fi::R),
    ("'", ph_fi::STRESS),
    (",", ph_fi::STRESS2),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub(crate) fn from_ascii_fi(name: &str) -> Option<Phone> {
    FI_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub(crate) fn ascii_name_fi(p: Phone) -> &'static str {
    FI_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub(crate) fn ascii_string_fi(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_fi(p)).collect::<Vec<_>>().join(" ")
}

/// The name of a letter as a spoken word (`None` for a character that is not a letter).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' => "aa",
        'b' => "bee",
        'c' => "see",
        'd' => "dee",
        'e' | 'é' | 'è' => "ee",
        'f' => "\u{e4}f",
        'g' => "gee",
        'h' => "hoo",
        'i' => "ii",
        'j' => "jii",
        'k' => "koo",
        'l' => "\u{e4}l",
        'm' => "\u{e4}m",
        'n' => "\u{e4}n",
        'o' | 'å' => "oo",
        'p' => "pee",
        'q' => "kuu",
        'r' => "\u{e4}r",
        's' => "\u{e4}s",
        't' => "tee",
        'u' => "uu",
        'v' => "vee",
        'w' => "kaksoisvee",
        'x' => "\u{e4}ks",
        'y' | 'ü' => "yy",
        'z' => "tset",
        'ä' => "\u{e4}\u{e4}",
        'ö' => "\u{f6}\u{f6}",
        'š' => "\u{161}oo",
        'ž' => "\u{17e}ee",
        _ => return None,
    })
}

/// The phone of a vowel letter (`None` for a consonant).
fn vowel_phone(c: char) -> Option<Phone> {
    Some(match c {
        'a' => ph_fi::A,
        'ä' => {
            if plant_fi(6) {
                ph_fi::A
            } else {
                ph_fi::AE
            }
        }
        'e' => ph_fi::E,
        'i' => ph_fi::I,
        'o' | 'å' => ph_fi::O,
        'u' => ph_fi::U,
        'y' => ph_fi::Y,
        'ö' => {
            if plant_fi(9) {
                ph_fi::O
            } else {
                ph_fi::OE
            }
        }
        _ => return None,
    })
}

/// The off-glide of a diphthong made of the letters `c` `d`. The ones that end in y exist only in
/// the first syllable (`first`), see the module comment.
fn offglide(c: char, d: char, first: bool) -> Option<Phone> {
    match (c, d) {
        ('a', 'i') | ('e', 'i') | ('o', 'i') | ('u', 'i') | ('ä', 'i') | ('ö', 'i') | ('y', 'i') => Some(ph_fi::OFF_I),
        ('a', 'u') | ('e', 'u') | ('i', 'u') | ('o', 'u') => Some(ph_fi::OFF_U),
        ('ä', 'y') | ('e', 'y') | ('i', 'y') | ('ö', 'y') => {
            if first || plant_fi(7) {
                Some(ph_fi::OFF_Y)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// The phones of a consonant letter (empty for a letter the language does not have).
fn cons_phones(c: char, next: Option<char>) -> Vec<Phone> {
    match c {
        'b' => vec![ph_fi::B],
        'c' => {
            let soft = matches!(next, Some('e') | Some('i') | Some('y') | Some('ä') | Some('ö') | Some('é'));
            if soft && !plant_fi(11) {
                vec![ph_fi::S]
            } else {
                vec![ph_fi::K]
            }
        }
        'd' => vec![ph_fi::D],
        'f' => vec![ph_fi::F],
        'g' => vec![ph_fi::G],
        'h' => vec![ph_fi::H],
        'j' => vec![ph_fi::J],
        'k' | 'q' => vec![ph_fi::K],
        'l' => vec![ph_fi::L],
        'm' => vec![ph_fi::M],
        'n' => vec![ph_fi::N],
        'p' => vec![ph_fi::P],
        'r' => vec![ph_fi::R],
        's' => vec![ph_fi::S],
        't' => vec![ph_fi::T],
        'v' | 'w' => {
            if plant_fi(3) {
                vec![ph_fi::V_PLAIN]
            } else {
                vec![ph_fi::V]
            }
        }
        'x' => vec![ph_fi::K, ph_fi::S],
        'z' => vec![ph_fi::T, ph_fi::S],
        '\u{161}' => vec![ph_fi::SH],
        '\u{17e}' => vec![ph_fi::ZH],
        _ => Vec::new(),
    }
}

struct Unit {
    phones: Vec<Phone>,
    nucleus: bool,
}

fn canon(c: char) -> char {
    match c {
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'ü' => 'y',
        other => other,
    }
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'å' | 'ä' | 'ö' | 'š' | 'ž' | 'é' | 'è' | 'ê' | 'ë' | 'ü')
}

/// The units of a word: vowel nuclei (with their length or off-glide) and consonants.
fn units_of(ch: &[char]) -> Vec<Unit> {
    let n = ch.len();
    let mut units: Vec<Unit> = Vec::new();
    let mut nuclei = 0usize;
    let mut i = 0usize;
    while i < n {
        let c = ch[i];
        let next = if i + 1 < n { Some(ch[i + 1]) } else { None };
        if let Some(v) = vowel_phone(c) {
            let mut phones: Vec<Phone> = vec![v];
            let mut used = 1usize;
            if let Some(d) = next {
                let first = nuclei == 0;
                if d == c {
                    if !plant_fi(10) {
                        phones.push(ph_fi::LONG);
                    }
                    used = 2;
                } else if let Some(off) = offglide(c, d, first) {
                    phones.push(off);
                    used = 2;
                } else if first && ((c == 'i' && d == 'e') || (c == 'u' && d == 'o') || (c == 'y' && d == 'ö')) {
                    if let Some(w) = vowel_phone(d) {
                        phones.push(w);
                        used = 2;
                    }
                }
            }
            units.push(Unit { phones, nucleus: true });
            nuclei += 1;
            i += used;
            continue;
        }
        // consonants
        if c == 'n' && next == Some('g') {
            let mut phones = vec![ph_fi::NG];
            if !plant_fi(1) {
                phones.push(ph_fi::LONG);
            }
            units.push(Unit { phones, nucleus: false });
            i += 2;
            continue;
        }
        if c == 'n' && next == Some('k') {
            let p = if plant_fi(2) { ph_fi::N } else { ph_fi::NG };
            units.push(Unit { phones: vec![p], nucleus: false });
            i += 1;
            continue;
        }
        if c == 't' && next == Some('š') && !plant_fi(12) {
            units.push(Unit { phones: vec![ph_fi::TCH], nucleus: false });
            i += 2;
            continue;
        }
        if next == Some(c) {
            let base = cons_phones(c, None);
            if base.len() == 1 {
                let mut phones = base;
                if !plant_fi(4) {
                    phones.push(ph_fi::LONG);
                }
                units.push(Unit { phones, nucleus: false });
                i += 2;
                continue;
            }
        }
        let ph = cons_phones(c, next);
        if !ph.is_empty() {
            units.push(Unit { phones: ph, nucleus: false });
        }
        i += 1;
    }
    units
}

/// Put the stress marks: primary before the first nucleus, secondary before the third one when the
/// word has four or more.
fn assemble(units: Vec<Unit>) -> Vec<Phone> {
    let total = units.iter().filter(|u| u.nucleus).count();
    let mut out: Vec<Phone> = Vec::new();
    let mut k = 0usize;
    for u in units {
        if u.nucleus {
            if plant_fi(8) {
                if k == 1 {
                    out.push(ph_fi::STRESS);
                }
            } else if k == 0 {
                out.push(ph_fi::STRESS);
            }
            if k == 2 && total >= 4 && !plant_fi(5) {
                out.push(ph_fi::STRESS2);
            }
            k += 1;
        }
        for p in u.phones {
            out.push(p);
        }
    }
    out
}

/// The phones of a lowercase word by the rules (no lexicon).
pub(crate) fn rules_phones(word: &str) -> Vec<Phone> {
    let ch: Vec<char> = word.chars().filter(|c| is_word_char(*c)).map(canon).collect();
    if ch.is_empty() {
        return Vec::new();
    }
    assemble(units_of(&ch))
}

/// The phones of a lowercase word: the lexicon first, then the rules.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = fi_lex::lookup(word) {
        return p.to_vec();
    }
    rules_phones(word)
}
