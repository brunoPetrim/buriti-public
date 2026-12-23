//! The rules of the Swahili (standard, Tanzania and Kenya) grapheme-to-phoneme conversion, one word
//! at a time.
//!
//! Pipeline: lexicon of exceptions first (`sw_lex`); else `tokenize` (letters to tokens, with the
//! digraphs ch sh th dh gh kh ny and the prenasalised pairs mb nd nj ng nz), `resolve` (a plain m or n
//! becomes a syllabic nucleus, an onset or a coda), `syllabify` and the penultimate stress.
//!
//! HAND-WRITTEN from the author's knowledge of Swahili: no dictionary and no espeak-ng data or rules.
//! The target is what espeak-ng writes for `sw` as far as the author remembers it, so a few choices
//! are guesses (marked UNSURE here and listed in NOTES.md): e and o as plain close-mid vowels, `j` as
//! an affricate, `r` as a trill symbol, a syllabic nasal written as a plain m or n, prenasalised stops
//! written as two symbols (the superscript n and m of the IPA are not in the vocabulary).
//!
//! Orthography: five pure vowels a e i o u; EVERY vowel letter is its own syllable (maana = ma.a.na,
//! mvua = m.vu.a); ch sh th dh gh kh ny are single sounds; ng' (an apostrophe after ng) is the velar
//! nasal, which the normaliser writes as the letter `\u{14b}`; mb nd nj ng nz are prenasalised stops (one
//! onset); a nasal at the START of a word before another consonant is syllabic (mtu, mji, nchi, mmoja,
//! nne); inside a word a nasal before a consonant that is not prenasalised is the coda of the syllable
//! before (mwanamke = mwa.nam.ke); m before w, y or h is an onset (mwanga, mheshimiwa).
//! Stress: always the penultimate syllable (a word of one syllable stresses it).

#![allow(dead_code)]

use super::sw_lex;
use super::Phone;

/// A plant of the tests (`BURITI_PLANT_A41_SW=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_sw(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_SW").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_sw(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the Swahili front end (IPA).
pub mod ph_sw {
    use super::Phone;
    pub const A: Phone = "a";
    pub const E: Phone = "e";
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const U: Phone = "u";
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ
    pub const TCH: Phone = "t\u{0283}"; // tʃ
    pub const DZH: Phone = "d\u{0292}"; // dʒ
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const TH: Phone = "\u{03B8}"; // θ
    pub const DH: Phone = "\u{00F0}"; // ð
    pub const GH: Phone = "\u{0263}"; // ɣ
    pub const KH: Phone = "x";
    pub const H: Phone = "h";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NY: Phone = "\u{0272}"; // ɲ
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const L: Phone = "l";
    pub const R: Phone = "r";
    /// syllabic nasals (a nucleus of their own); written as a plain m or n in the model symbols
    pub const M_SYL: Phone = "m\u{0329}";
    pub const N_SYL: Phone = "n\u{0329}";
    /// the stress mark stands right before the ONSET of the syllable (`sw_symbols` moves it)
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
const SW_ASCII: &[(&str, Phone)] = &[
    ("a", ph_sw::A),
    ("e", ph_sw::E),
    ("i", ph_sw::I),
    ("o", ph_sw::O),
    ("u", ph_sw::U),
    ("j", ph_sw::J),
    ("w", ph_sw::W),
    ("p", ph_sw::P),
    ("b", ph_sw::B),
    ("t", ph_sw::T),
    ("d", ph_sw::D),
    ("k", ph_sw::K),
    ("g", ph_sw::G),
    ("tS", ph_sw::TCH),
    ("dZ", ph_sw::DZH),
    ("f", ph_sw::F),
    ("v", ph_sw::V),
    ("s", ph_sw::S),
    ("z", ph_sw::Z),
    ("S", ph_sw::SH),
    ("T", ph_sw::TH),
    ("D", ph_sw::DH),
    ("G", ph_sw::GH),
    ("x", ph_sw::KH),
    ("h", ph_sw::H),
    ("m", ph_sw::M),
    ("n", ph_sw::N),
    ("J", ph_sw::NY),
    ("N", ph_sw::NG),
    ("l", ph_sw::L),
    ("r", ph_sw::R),
    ("m=", ph_sw::M_SYL),
    ("n=", ph_sw::N_SYL),
    ("'", ph_sw::STRESS),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub(crate) fn from_ascii_sw(name: &str) -> Option<Phone> {
    SW_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub(crate) fn ascii_name_sw(p: Phone) -> &'static str {
    SW_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub(crate) fn ascii_string_sw(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_sw(p)).collect::<Vec<_>>().join(" ")
}

/// The name of a letter as a spoken word (`None` for a character that is not a letter of the
/// alphabet). A name with a space is two words. Swahili letter names are written as they sound.
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' => "a",
        'b' => "bi",
        'c' => "si",
        'd' => "di",
        'e' => "i",
        'f' => "efu",
        'g' => "ji",
        'h' => "eichi",
        'i' => "ai",
        'j' => "jei",
        'k' => "kei",
        'l' => "eli",
        'm' => "emu",
        'n' => "eni",
        'o' => "o",
        'p' => "pi",
        'q' => "kyu",
        'r' => "ar",
        's' => "esi",
        't' => "ti",
        'u' => "yu",
        'v' => "vi",
        'w' => "dabiliyu",
        'x' => "ekisi",
        'y' => "wai",
        'z' => "zedi",
        '\u{14b}' => "eni ji",
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tok {
    /// a vowel
    V(Phone),
    /// one consonant sound (also the digraphs)
    C(Phone),
    /// a prenasalised pair: nasal, stop (one onset)
    Pre(Phone, Phone),
    /// a plain m or n, not yet resolved
    Nas(Phone),
}

fn is_vowel_char(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn is_consonant_tok(t: &Tok) -> bool {
    matches!(t, Tok::C(_) | Tok::Pre(_, _) | Tok::Nas(_))
}

/// Letters to tokens. Characters that are not letters of the alphabet are skipped.
fn tokenize(ch: &[char]) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::new();
    let n = ch.len();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        let nx = if i + 1 < n { ch[i + 1] } else { '\0' };
        match c {
            'a' => out.push(Tok::V(ph_sw::A)),
            'e' => out.push(Tok::V(ph_sw::E)),
            'i' => out.push(Tok::V(ph_sw::I)),
            'o' => out.push(Tok::V(ph_sw::O)),
            'u' => out.push(Tok::V(ph_sw::U)),
            '\u{14b}' => out.push(Tok::C(ph_sw::NG)),
            'c' => {
                if nx == 'h' {
                    out.push(Tok::C(if plant_sw(2) { ph_sw::K } else { ph_sw::TCH }));
                    i += 1;
                } else if nx == 'e' || nx == 'i' {
                    out.push(Tok::C(ph_sw::S));
                } else {
                    out.push(Tok::C(ph_sw::K));
                }
            }
            's' => {
                if nx == 'h' {
                    out.push(Tok::C(ph_sw::SH));
                    i += 1;
                } else {
                    out.push(Tok::C(ph_sw::S));
                }
            }
            't' => {
                if nx == 'h' {
                    out.push(Tok::C(if plant_sw(6) { ph_sw::T } else { ph_sw::TH }));
                    i += 1;
                } else {
                    out.push(Tok::C(ph_sw::T));
                }
            }
            'd' => {
                if nx == 'h' {
                    out.push(Tok::C(if plant_sw(7) { ph_sw::D } else { ph_sw::DH }));
                    i += 1;
                } else {
                    out.push(Tok::C(ph_sw::D));
                }
            }
            'g' => {
                if nx == 'h' {
                    out.push(Tok::C(if plant_sw(8) { ph_sw::G } else { ph_sw::GH }));
                    i += 1;
                } else {
                    out.push(Tok::C(ph_sw::G));
                }
            }
            'k' => {
                if nx == 'h' {
                    out.push(Tok::C(if plant_sw(10) { ph_sw::K } else { ph_sw::KH }));
                    i += 1;
                } else {
                    out.push(Tok::C(ph_sw::K));
                }
            }
            'n' => {
                if nx == 'y' {
                    if plant_sw(4) {
                        out.push(Tok::Nas(ph_sw::N));
                    } else {
                        out.push(Tok::C(ph_sw::NY));
                        i += 1;
                    }
                } else if nx == 'g' {
                    if plant_sw(3) {
                        out.push(Tok::C(ph_sw::NG));
                    } else {
                        out.push(Tok::Pre(ph_sw::NG, ph_sw::G));
                    }
                    i += 1;
                } else if nx == 'd' {
                    out.push(Tok::Pre(ph_sw::N, ph_sw::D));
                    i += 1;
                } else if nx == 'j' {
                    out.push(Tok::Pre(ph_sw::N, ph_sw::DZH));
                    i += 1;
                } else if nx == 'z' {
                    out.push(Tok::Pre(ph_sw::N, ph_sw::Z));
                    i += 1;
                } else {
                    out.push(Tok::Nas(ph_sw::N));
                }
            }
            'm' => {
                if nx == 'b' {
                    out.push(Tok::Pre(ph_sw::M, ph_sw::B));
                    i += 1;
                } else {
                    out.push(Tok::Nas(ph_sw::M));
                }
            }
            'j' => out.push(Tok::C(if plant_sw(9) { ph_sw::TCH } else { ph_sw::DZH })),
            'y' => {
                // a y between consonants or after a consonant at the end of the word is the vowel i
                // (baby, gym); everywhere else it is the glide
                let prev_cons = out.last().map_or(false, is_consonant_tok);
                let next_cons = i + 1 >= n || !is_vowel_char(nx);
                if prev_cons && next_cons {
                    out.push(Tok::V(ph_sw::I));
                } else {
                    out.push(Tok::C(ph_sw::J));
                }
            }
            'w' => out.push(Tok::C(ph_sw::W)),
            'h' => out.push(Tok::C(ph_sw::H)),
            'r' => out.push(Tok::C(ph_sw::R)),
            'l' => out.push(Tok::C(ph_sw::L)),
            'f' => out.push(Tok::C(ph_sw::F)),
            'v' => out.push(Tok::C(ph_sw::V)),
            'z' => out.push(Tok::C(ph_sw::Z)),
            'p' => out.push(Tok::C(ph_sw::P)),
            'b' => out.push(Tok::C(ph_sw::B)),
            'q' => out.push(Tok::C(ph_sw::K)),
            'x' => {
                out.push(Tok::C(ph_sw::K));
                out.push(Tok::C(ph_sw::S));
            }
            _ => {}
        }
        i += 1;
    }
    // a doubled consonant letter is one sound (hassan, mama is not affected: vowels between)
    let mut res: Vec<Tok> = Vec::with_capacity(out.len());
    for t in out {
        if let (Some(Tok::C(a)), Tok::C(b)) = (res.last(), &t) {
            if a == b {
                continue;
            }
        }
        res.push(t);
    }
    res
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Nuc,
    Onset,
    Coda,
}

struct Unit {
    kind: Kind,
    phones: Vec<Phone>,
}

/// Tokens to units: every vowel and every syllabic nasal is a nucleus; a plain nasal is an onset
/// before a vowel, w, y or h (and at the end of a word it is a coda), a nucleus at the START of a word
/// before another consonant, and the coda of the vowel before it inside a word.
fn resolve(toks: &[Tok]) -> Vec<Unit> {
    let mut units: Vec<Unit> = Vec::with_capacity(toks.len());
    for (k, t) in toks.iter().enumerate() {
        match *t {
            Tok::V(p) => units.push(Unit { kind: Kind::Nuc, phones: vec![p] }),
            Tok::C(p) => units.push(Unit { kind: Kind::Onset, phones: vec![p] }),
            Tok::Pre(a, b) => units.push(Unit { kind: Kind::Onset, phones: vec![a, b] }),
            Tok::Nas(p) => {
                let next = toks.get(k + 1);
                let onset_next = match next {
                    Some(Tok::V(_)) => true,
                    Some(Tok::C(q)) => *q == ph_sw::W || *q == ph_sw::J || *q == ph_sw::H,
                    _ => false,
                };
                if next.is_none() {
                    units.push(Unit { kind: Kind::Coda, phones: vec![p] });
                } else if onset_next {
                    units.push(Unit { kind: Kind::Onset, phones: vec![p] });
                } else if k == 0 && !plant_sw(5) {
                    let syl = if p == ph_sw::M { ph_sw::M_SYL } else { ph_sw::N_SYL };
                    units.push(Unit { kind: Kind::Nuc, phones: vec![syl] });
                } else if units.last().map_or(false, |u| u.kind == Kind::Nuc) {
                    units.push(Unit { kind: Kind::Coda, phones: vec![p] });
                } else {
                    units.push(Unit { kind: Kind::Onset, phones: vec![p] });
                }
            }
        }
    }
    units
}

/// The phones of a word from the rules (no lexicon): the stress mark stands before the onset of the
/// penultimate syllable.
fn rules_phones(ch: &[char]) -> Vec<Phone> {
    let toks = tokenize(ch);
    let units = resolve(&toks);
    let nucs: Vec<usize> = units.iter().enumerate().filter(|(_, u)| u.kind == Kind::Nuc).map(|(i, _)| i).collect();
    let mut out: Vec<Phone> = Vec::with_capacity(units.len() + 2);
    if nucs.is_empty() {
        for u in &units {
            out.extend(u.phones.iter().copied());
        }
        return out;
    }
    // start of each syllable: the first syllable starts at 0; the others after the coda units that
    // follow the previous nucleus
    let mut starts: Vec<usize> = Vec::with_capacity(nucs.len());
    starts.push(0);
    for k in 1..nucs.len() {
        let mut s = nucs[k - 1] + 1;
        while s < nucs[k] && units[s].kind == Kind::Coda {
            s += 1;
        }
        starts.push(s);
    }
    let nsyl = nucs.len();
    let stressed = if plant_sw(1) {
        nsyl - 1
    } else if nsyl >= 2 {
        nsyl - 2
    } else {
        0
    };
    for (i, u) in units.iter().enumerate() {
        if i == starts[stressed] {
            out.push(ph_sw::STRESS);
        }
        out.extend(u.phones.iter().copied());
    }
    out
}

/// The phones of ONE lowercase word of letters (no hyphen): lexicon first, then the rules.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = sw_lex::lookup(word) {
        return p.to_vec();
    }
    let ch: Vec<char> = word.chars().filter(|c| c.is_ascii_lowercase() || *c == '\u{14b}').collect();
    if ch.is_empty() {
        return Vec::new();
    }
    rules_phones(&ch)
}
