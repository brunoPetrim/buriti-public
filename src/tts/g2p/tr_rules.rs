//! Word to phones for Turkish (standard, Istanbul): the letters are almost phonemic, so the rules
//! are: the vowels (a e i o u and the umlauts and the dotless i), the consonants with the palatal
//! allophones of k and g next to a front vowel, the velar nasal before k/g, the length written by
//! soft g and by a double consonant, and the stress (the last syllable unless the word is in the
//! lexicon or ends in a negative verb form).
//!
//! The inventory is the model's own symbols already (`ph_tr`): the velar l of espeak is not in the
//! vocabulary of the models, so l is always a plain l. The stress mark is written right before the
//! vowel of the stressed syllable (the position the models expect), so `tr_symbols` only has to
//! check it.
//!
//! Case: the normaliser lowercases by hand (I -> dotless i, dotted I -> i). The letters here are
//! folded the same way, so a word that still has capitals reads the same.

use super::tr_lex;
use super::Phone;

/// A plant of the tests (`BURITI_PLANT_A41_TR=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_tr(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_TR").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_tr(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the Turkish front end (the symbols of the models).
pub mod ph_tr {
    use super::Phone;
    pub const A: Phone = "a";
    pub const E: Phone = "\u{025B}"; // e as an open-mid vowel
    pub const IDOTLESS: Phone = "\u{026F}"; // the dotless i
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const OE: Phone = "\u{00F8}"; // o with umlaut
    pub const U: Phone = "u";
    pub const UE: Phone = "y"; // u with umlaut
    pub const B: Phone = "b";
    pub const DZH: Phone = "\u{02A4}"; // c
    pub const TSH: Phone = "\u{02A7}"; // c with cedilla
    pub const D: Phone = "d";
    pub const F: Phone = "f";
    pub const G: Phone = "\u{0261}"; // hard g
    pub const GJ: Phone = "\u{025F}"; // g before and after a front vowel
    pub const H: Phone = "h";
    pub const ZH: Phone = "\u{0292}"; // j
    pub const K: Phone = "k";
    pub const KJ: Phone = "c"; // k before and after a front vowel
    pub const L: Phone = "l";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // n before k and g
    pub const P: Phone = "p";
    pub const R: Phone = "\u{027E}"; // tap
    pub const S: Phone = "s";
    pub const SH: Phone = "\u{0283}"; // s with cedilla
    pub const T: Phone = "t";
    pub const V: Phone = "v";
    pub const J: Phone = "j"; // y, and the glide of a soft g between front vowels
    pub const Z: Phone = "z";
    pub const LONG: Phone = "\u{02D0}";
    pub const STRESS: Phone = "\u{02C8}";
}

/// (ASCII name, phone): the notation of `from_ascii_tr` (debugging and the tests of the tables).
#[allow(dead_code)]
const TR_ASCII: &[(&str, Phone)] = &[
    ("a", ph_tr::A),
    ("E", ph_tr::E),
    ("I", ph_tr::IDOTLESS),
    ("i", ph_tr::I),
    ("o", ph_tr::O),
    ("O", ph_tr::OE),
    ("u", ph_tr::U),
    ("y", ph_tr::UE),
    ("b", ph_tr::B),
    ("J", ph_tr::DZH),
    ("C", ph_tr::TSH),
    ("d", ph_tr::D),
    ("f", ph_tr::F),
    ("g", ph_tr::G),
    ("G", ph_tr::GJ),
    ("h", ph_tr::H),
    ("Z", ph_tr::ZH),
    ("k", ph_tr::K),
    ("c", ph_tr::KJ),
    ("l", ph_tr::L),
    ("m", ph_tr::M),
    ("n", ph_tr::N),
    ("N", ph_tr::NG),
    ("p", ph_tr::P),
    ("R", ph_tr::R),
    ("s", ph_tr::S),
    ("S", ph_tr::SH),
    ("t", ph_tr::T),
    ("v", ph_tr::V),
    ("j", ph_tr::J),
    ("z", ph_tr::Z),
    (":", ph_tr::LONG),
    ("'", ph_tr::STRESS),
];

/// The phone with this ASCII name (`None` for an unknown name).
#[allow(dead_code)]
pub fn from_ascii_tr(name: &str) -> Option<Phone> {
    TR_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
#[allow(dead_code)]
pub fn ascii_name_tr(p: Phone) -> &'static str {
    TR_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as concatenated ASCII names (the notation of the tables of the tests).
#[allow(dead_code)]
pub fn ascii_string_tr(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_tr(*p)).collect::<Vec<_>>().concat()
}

/// The name of a letter as it is said when a word is spelled (may be two words).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' | 'â' => "a",
        'b' => "be",
        'c' => "ce",
        'ç' => "çe",
        'd' => "de",
        'e' => "e",
        'f' => "fe",
        'g' => "ge",
        'ğ' => "yumuşak ge",
        'h' => "he",
        'ı' => "ı",
        'i' | 'î' => "i",
        'j' => "je",
        'k' => "ke",
        'l' => "le",
        'm' => "me",
        'n' => "ne",
        'o' => "o",
        'ö' => "ö",
        'p' => "pe",
        'q' => "kü",
        'r' => "re",
        's' => "se",
        'ş' => "şe",
        't' => "te",
        'u' | 'û' => "u",
        'ü' => "ü",
        'v' => "ve",
        'w' => "çift ve",
        'x' => "iks",
        'y' => "ye",
        'z' => "ze",
        _ => return None,
    })
}

/// Vowel letters inside the rules (the macron letters are the circumflex vowels: a and u that
/// make the neighbouring k, g and l front).
fn is_vowel_ch(c: char) -> bool {
    matches!(c, 'a' | 'e' | '\u{131}' | 'i' | 'o' | 'ö' | 'u' | 'ü' | '\u{101}' | '\u{16b}')
}

fn is_front(c: char) -> bool {
    matches!(c, 'e' | 'i' | 'ö' | 'ü' | '\u{101}' | '\u{16b}')
}

fn vowel_phone(c: char) -> Phone {
    match c {
        'a' | '\u{101}' => ph_tr::A,
        'e' => ph_tr::E,
        '\u{131}' => {
            if plant_tr(1) {
                ph_tr::I
            } else {
                ph_tr::IDOTLESS
            }
        }
        'i' => ph_tr::I,
        'o' => ph_tr::O,
        'ö' => ph_tr::OE,
        'u' | '\u{16b}' => ph_tr::U,
        _ => ph_tr::UE,
    }
}

/// Fold one input character into the letters of the rules.
fn push_letter(cs: &mut Vec<char>, c: char) {
    let c = match c {
        'I' => '\u{131}',
        '\u{130}' => 'i',
        _ => c,
    };
    for lc in c.to_lowercase() {
        match lc {
            'â' => cs.push('\u{101}'),
            'û' => cs.push('\u{16b}'),
            'î' => cs.push('i'),
            'w' => cs.push('v'),
            'q' => cs.push('k'),
            'a' | 'b' | 'c' | 'ç' | 'd' | 'e' | 'f' | 'g' | 'ğ' | 'h' | '\u{131}' | 'i' | 'j' | 'k' | 'l' | 'm' | 'n' | 'o' | 'ö' | 'p' | 'r' | 's' | 'ş' | 't' | 'u' | 'ü' | 'v' | 'y' | 'z' | 'x' => cs.push(lc),
            _ => {}
        }
    }
}

/// Is the consonant at `i` next to a front vowel (the vowel after it, or else the one before it)?
fn front_ctx(cs: &[char], i: usize) -> bool {
    if i + 1 < cs.len() && is_vowel_ch(cs[i + 1]) {
        return is_front(cs[i + 1]);
    }
    // otherwise the nearest vowel to the left, looking through a short consonant cluster only
    // (the bound keeps a long word without vowels linear)
    let lo = i.saturating_sub(4);
    let mut k = i;
    while k > lo {
        k -= 1;
        if is_vowel_ch(cs[k]) {
            return is_front(cs[k]);
        }
    }
    false
}

/// The person endings that can follow a tense suffix.
const PERS: &[&str] = &[
    "", "m", "n", "k", "sin", "s\u{131}n", "sun", "sün", "im", "\u{131}m", "um", "üm", "iz", "\u{131}z", "uz", "üz", "siniz", "s\u{131}n\u{131}z", "sunuz", "sünüz", "niz", "n\u{131}z", "nuz", "nüz", "ler", "lar",
];

/// The tense suffixes that can follow the negative marker me/ma.
const TENSES: &[&str] = &[
    "di", "d\u{131}", "du", "dü", "ti", "t\u{131}", "tu", "tü", "miş", "m\u{131}ş", "muş", "müş", "yecek", "yacak", "yeceğ", "yacağ", "z",
];

fn is_pers(s: &str) -> bool {
    PERS.iter().any(|p| *p == s)
}

/// Is `rest` a tense suffix plus a person ending (what can follow the negative me/ma)?
fn is_neg_rest(rest: &str) -> bool {
    for t in TENSES {
        if let Some(after) = rest.strip_prefix(t) {
            if is_pers(after) {
                return true;
            }
        }
    }
    false
}

/// Is `rest` the progressive ending after the vowel of mi/m\u{131}/mu/mü: yor plus a person ending?
fn is_yor_rest(rest: &str) -> bool {
    match rest.strip_prefix("yor") {
        Some(after) => is_pers(after),
        None => false,
    }
}

/// The stress of a negative verb form falls on the syllable before the negative marker
/// (gel-me-di: the stress is on gel). Returns the index of the vowel letter.
fn neg_stress(cs: &[char]) -> Option<usize> {
    if plant_tr(8) {
        return None;
    }
    let n = cs.len();
    if n < 5 {
        return None;
    }
    // the longest tail after the marker is about 15 letters, so only the end of the word is looked at (keeps a long word linear)
    let mut p = if n > 18 { n - 18 } else { 1 };
    while p + 1 < n {
        if cs[p] == 'm' {
            let v = cs[p + 1];
            let rest: String = cs[(p + 2).min(n)..].iter().collect();
            let hit = if v == 'e' || v == 'a' {
                !rest.is_empty() && is_neg_rest(&rest)
            } else if v == '\u{131}' || v == 'i' || v == 'u' || v == 'ü' {
                is_yor_rest(&rest)
            } else {
                false
            };
            if hit {
                // the last vowel before the marker
                let mut k = p;
                while k > 0 {
                    k -= 1;
                    if is_vowel_ch(cs[k]) {
                        return Some(k);
                    }
                }
            }
        }
        p += 1;
    }
    None
}

/// The default stress: the last syllable, or the syllable before a negative marker.
fn default_stress(cs: &[char]) -> Option<usize> {
    let vidx: Vec<usize> = (0..cs.len()).filter(|&i| is_vowel_ch(cs[i])).collect();
    if vidx.is_empty() {
        return None;
    }
    if plant_tr(5) {
        return Some(vidx[0]);
    }
    if let Some(i) = neg_stress(cs) {
        return Some(i);
    }
    Some(vidx[vidx.len() - 1])
}

fn push_consonant(cs: &[char], i: usize, ctx: usize, out: &mut Vec<Phone>) {
    let c = cs[i];
    let n = cs.len();
    match c {
        'b' => out.push(ph_tr::B),
        'c' => out.push(if plant_tr(4) { ph_tr::TSH } else { ph_tr::DZH }),
        'ç' => out.push(ph_tr::TSH),
        'd' => out.push(ph_tr::D),
        'f' => out.push(ph_tr::F),
        'g' => out.push(if front_ctx(cs, ctx) && !plant_tr(13) { ph_tr::GJ } else { ph_tr::G }),
        'h' => out.push(ph_tr::H),
        'j' => out.push(ph_tr::ZH),
        'k' => out.push(if front_ctx(cs, ctx) && !plant_tr(3) { ph_tr::KJ } else { ph_tr::K }),
        'l' => out.push(ph_tr::L),
        'm' => out.push(ph_tr::M),
        'n' => {
            if i + 1 < n && (cs[i + 1] == 'k' || cs[i + 1] == 'g') && !plant_tr(6) {
                out.push(ph_tr::NG);
            } else {
                out.push(ph_tr::N);
            }
        }
        'p' => out.push(ph_tr::P),
        'r' => out.push(ph_tr::R),
        's' => out.push(ph_tr::S),
        'ş' => out.push(ph_tr::SH),
        't' => out.push(ph_tr::T),
        'v' => out.push(ph_tr::V),
        'y' => out.push(ph_tr::J),
        'z' => out.push(ph_tr::Z),
        'x' => {
            out.push(ph_tr::K);
            out.push(ph_tr::S);
        }
        _ => {}
    }
}

/// The phones of the letters `cs`; `stress` is the index of the vowel letter that carries the stress.
fn convert(cs: &[char], stress: Option<usize>) -> Vec<Phone> {
    let n = cs.len();
    let mut out: Vec<Phone> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i];
        if is_vowel_ch(c) {
            if Some(i) == stress {
                out.push(ph_tr::STRESS);
            }
            out.push(vowel_phone(c));
            i += 1;
            continue;
        }
        if c == 'ğ' {
            let prev_v = i > 0 && is_vowel_ch(cs[i - 1]);
            let next_v = i + 1 < n && is_vowel_ch(cs[i + 1]);
            if plant_tr(2) {
                // soft g dropped
            } else if prev_v && next_v && is_front(cs[i - 1]) && is_front(cs[i + 1]) {
                out.push(ph_tr::J);
            } else if prev_v {
                out.push(ph_tr::LONG);
            }
            i += 1;
            continue;
        }
        // a doubled consonant is one long consonant
        if i + 1 < n && cs[i + 1] == c && c != 'x' {
            push_consonant(cs, i, i + 1, &mut out);
            if !plant_tr(7) {
                out.push(ph_tr::LONG);
            }
            i += 2;
            continue;
        }
        push_consonant(cs, i, i, &mut out);
        i += 1;
    }
    out
}

/// The phones of a word written in plain letters, with the default stress. No lexicon.
pub(crate) fn plain_phones(word: &str) -> Vec<Phone> {
    let mut cs: Vec<char> = Vec::new();
    for c in word.chars() {
        push_letter(&mut cs, c);
    }
    let st = default_stress(&cs);
    convert(&cs, st)
}

/// The phones of a lexicon respelling: Turkish letters, an apostrophe right before the stressed
/// vowel (a stress on a consonant moves to the next vowel), a leading hyphen for a word without
/// stress (a clitic). A respelling without either gets the default stress.
pub(crate) fn respell_phones(text: &str) -> Vec<Phone> {
    let mut no_stress = false;
    let mut explicit: Option<usize> = None;
    let mut cs: Vec<char> = Vec::new();
    for (k, c) in text.chars().enumerate() {
        if k == 0 && c == '-' {
            no_stress = true;
            continue;
        }
        if c == '\'' {
            explicit = Some(cs.len());
            continue;
        }
        push_letter(&mut cs, c);
    }
    let st = if no_stress {
        None
    } else if let Some(i) = explicit {
        (i..cs.len()).find(|&k| is_vowel_ch(cs[k]))
    } else {
        default_stress(&cs)
    };
    convert(&cs, st)
}

/// The phones of a lowercase word: the lexicon first, then the rules.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = tr_lex::lookup(word) {
        return p.to_vec();
    }
    plain_phones(word)
}
