//! The rules of the Hindi (Devanagari) grapheme-to-phoneme conversion, one word at a time.
//!
//! Pipeline: lexicon of exceptions first (`hi_lex`); else a word with Devanagari letters goes through
//! `parse_aksharas` (consonant clusters with their vowel sign, nasal marks and visarga), `schwa_keep`
//! (SCHWA DELETION: the inherent vowel is dropped at the end of the word and, going right to left, in the
//! middle of the word when the akshara before it has a vowel and the akshara after it keeps one), the phone
//! of every akshara (anusvara before a stop is the nasal of that stop's class, elsewhere and for the
//! chandrabindu it is a nasalised vowel), `merge_geminates` and `assign_stress` (weight based). A word
//! in Latin letters is read by `latin_phones` (a modest English-like reading).
//!
//! HAND-WRITTEN from the author's knowledge of Hindi: no dictionary and no espeak-ng data or rules. The
//! target is what espeak-ng writes for `hi` as far as the author remembers it, so several choices are
//! guesses (listed in NOTES.md): the schwa deletion exceptions, the stress rule, ʃ for ष, h for ɦ,
//! plain t d for the dental stops (the vocabulary has no dental mark).

#![allow(dead_code)]

use super::hi_lex;
use super::hi_norm;
use super::Phone;

/// A plant of the tests (`BURITI_PLANT_A41_HI=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_hi(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_HI").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_hi(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the Hindi front end (IPA, the symbols of the models' vocabulary).
pub mod ph_hi {
    use super::Phone;
    // oral vowels
    pub const V_A: Phone = "\u{0259}"; // ə (the inherent vowel)
    pub const V_AA: Phone = "\u{0251}\u{02D0}"; // ɑː
    pub const V_I: Phone = "\u{026A}"; // ɪ
    pub const V_II: Phone = "i\u{02D0}"; // iː
    pub const V_U: Phone = "\u{028A}"; // ʊ
    pub const V_UU: Phone = "u\u{02D0}"; // uː
    pub const V_E: Phone = "e\u{02D0}"; // eː
    pub const V_AI: Phone = "\u{025B}\u{02D0}"; // ɛː
    pub const V_O: Phone = "o\u{02D0}"; // oː
    pub const V_AU: Phone = "\u{0254}\u{02D0}"; // ɔː
    pub const V_OO: Phone = "\u{0254}"; // ɔ (short open o: डॉ, ऑ)
    pub const V_AE: Phone = "\u{00E6}"; // æ (ऍ, English a)
    pub const V_EH: Phone = "\u{025B}"; // ɛ (English e)
    // nasalised vowels (vowel + U+0303, then the length mark)
    pub const N_A: Phone = "\u{0259}\u{0303}";
    pub const N_AA: Phone = "\u{0251}\u{0303}\u{02D0}";
    pub const N_I: Phone = "\u{026A}\u{0303}";
    pub const N_II: Phone = "i\u{0303}\u{02D0}";
    pub const N_U: Phone = "\u{028A}\u{0303}";
    pub const N_UU: Phone = "u\u{0303}\u{02D0}";
    pub const N_E: Phone = "e\u{0303}\u{02D0}";
    pub const N_AI: Phone = "\u{025B}\u{0303}\u{02D0}";
    pub const N_O: Phone = "o\u{0303}\u{02D0}";
    pub const N_AU: Phone = "\u{0254}\u{0303}\u{02D0}";
    pub const N_OO: Phone = "\u{0254}\u{0303}";
    // consonants
    pub const K: Phone = "k";
    pub const KH: Phone = "k\u{02B0}";
    pub const G: Phone = "\u{0261}"; // ɡ
    pub const GH: Phone = "\u{0261}\u{02B0}";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const TCH: Phone = "\u{02A7}"; // ʧ
    pub const CH: Phone = "\u{02A7}\u{02B0}";
    pub const J: Phone = "\u{02A4}"; // ʤ
    pub const JH: Phone = "\u{02A4}\u{02B0}";
    pub const NY: Phone = "\u{0272}"; // ɲ
    pub const TT: Phone = "\u{0288}"; // ʈ
    pub const TTH: Phone = "\u{0288}\u{02B0}";
    pub const DD: Phone = "\u{0256}"; // ɖ
    pub const DDH: Phone = "\u{0256}\u{02B0}";
    pub const NN: Phone = "\u{0273}"; // ɳ
    pub const T: Phone = "t";
    pub const TH: Phone = "t\u{02B0}";
    pub const D: Phone = "d";
    pub const DH: Phone = "d\u{02B0}";
    pub const N: Phone = "n";
    pub const P: Phone = "p";
    pub const PH: Phone = "p\u{02B0}";
    pub const B: Phone = "b";
    pub const BH: Phone = "b\u{02B0}";
    pub const M: Phone = "m";
    pub const Y: Phone = "j";
    pub const R: Phone = "\u{027E}"; // ɾ
    pub const L: Phone = "l";
    pub const V: Phone = "\u{028B}"; // ʋ
    pub const SH: Phone = "\u{0283}"; // ʃ (श and ष)
    pub const S: Phone = "s";
    pub const H: Phone = "h";
    pub const Q: Phone = "q";
    pub const X: Phone = "x";
    pub const GAMMA: Phone = "\u{0263}"; // ɣ
    pub const Z: Phone = "z";
    pub const F: Phone = "f";
    pub const RR: Phone = "\u{027D}"; // ɽ
    pub const RRH: Phone = "\u{027D}\u{02B0}";
    // long (geminate) consonants
    pub const K2: Phone = "k\u{02D0}";
    pub const G2: Phone = "\u{0261}\u{02D0}";
    pub const TCH2: Phone = "\u{02A7}\u{02D0}";
    pub const J2: Phone = "\u{02A4}\u{02D0}";
    pub const TT2: Phone = "\u{0288}\u{02D0}";
    pub const DD2: Phone = "\u{0256}\u{02D0}";
    pub const NN2: Phone = "\u{0273}\u{02D0}";
    pub const T2: Phone = "t\u{02D0}";
    pub const D2: Phone = "d\u{02D0}";
    pub const N2: Phone = "n\u{02D0}";
    pub const P2: Phone = "p\u{02D0}";
    pub const B2: Phone = "b\u{02D0}";
    pub const M2: Phone = "m\u{02D0}";
    pub const L2: Phone = "l\u{02D0}";
    pub const S2: Phone = "s\u{02D0}";
    pub const V2: Phone = "\u{028B}\u{02D0}";
    pub const R2: Phone = "\u{027E}\u{02D0}";
    pub const Y2: Phone = "j\u{02D0}";
    // prosody
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const STRESS2: Phone = "\u{02CC}"; // ˌ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests. Vowels: a = ə, A = ɑː, i = ɪ,
/// I = iː, u = ʊ, U = uː, e = eː, E = ɛː, o = oː, O = ɔː, c = ɔ, ae = æ, eh = ɛ; `~` after a vowel
/// nasalises it; consonants: kh gh C(ʧ) Ch J(ʤ) Jh ny T(ʈ) Th D(ɖ) Dh n2(ɳ) bh ph dh th, N = ŋ,
/// r = ɾ, v = ʋ, S = ʃ, G = ɣ, R = ɽ, Rh = ɽʰ, j = j; a colon after a consonant doubles it.
pub(crate) const HI_ASCII: &[(&str, Phone)] = &[
    ("a", ph_hi::V_A),
    ("A", ph_hi::V_AA),
    ("i", ph_hi::V_I),
    ("I", ph_hi::V_II),
    ("u", ph_hi::V_U),
    ("U", ph_hi::V_UU),
    ("e", ph_hi::V_E),
    ("E", ph_hi::V_AI),
    ("o", ph_hi::V_O),
    ("O", ph_hi::V_AU),
    ("c", ph_hi::V_OO),
    ("ae", ph_hi::V_AE),
    ("eh", ph_hi::V_EH),
    ("a~", ph_hi::N_A),
    ("A~", ph_hi::N_AA),
    ("i~", ph_hi::N_I),
    ("I~", ph_hi::N_II),
    ("u~", ph_hi::N_U),
    ("U~", ph_hi::N_UU),
    ("e~", ph_hi::N_E),
    ("E~", ph_hi::N_AI),
    ("o~", ph_hi::N_O),
    ("O~", ph_hi::N_AU),
    ("c~", ph_hi::N_OO),
    ("k", ph_hi::K),
    ("kh", ph_hi::KH),
    ("g", ph_hi::G),
    ("gh", ph_hi::GH),
    ("N", ph_hi::NG),
    ("C", ph_hi::TCH),
    ("Ch", ph_hi::CH),
    ("J", ph_hi::J),
    ("Jh", ph_hi::JH),
    ("ny", ph_hi::NY),
    ("T", ph_hi::TT),
    ("Th", ph_hi::TTH),
    ("D", ph_hi::DD),
    ("Dh", ph_hi::DDH),
    ("n2", ph_hi::NN),
    ("t", ph_hi::T),
    ("th", ph_hi::TH),
    ("d", ph_hi::D),
    ("dh", ph_hi::DH),
    ("n", ph_hi::N),
    ("p", ph_hi::P),
    ("ph", ph_hi::PH),
    ("b", ph_hi::B),
    ("bh", ph_hi::BH),
    ("m", ph_hi::M),
    ("j", ph_hi::Y),
    ("r", ph_hi::R),
    ("l", ph_hi::L),
    ("v", ph_hi::V),
    ("S", ph_hi::SH),
    ("s", ph_hi::S),
    ("h", ph_hi::H),
    ("q", ph_hi::Q),
    ("x", ph_hi::X),
    ("G", ph_hi::GAMMA),
    ("z", ph_hi::Z),
    ("f", ph_hi::F),
    ("R", ph_hi::RR),
    ("Rh", ph_hi::RRH),
    ("k:", ph_hi::K2),
    ("g:", ph_hi::G2),
    ("C:", ph_hi::TCH2),
    ("J:", ph_hi::J2),
    ("T:", ph_hi::TT2),
    ("D:", ph_hi::DD2),
    ("n2:", ph_hi::NN2),
    ("t:", ph_hi::T2),
    ("d:", ph_hi::D2),
    ("n:", ph_hi::N2),
    ("p:", ph_hi::P2),
    ("b:", ph_hi::B2),
    ("m:", ph_hi::M2),
    ("l:", ph_hi::L2),
    ("s:", ph_hi::S2),
    ("v:", ph_hi::V2),
    ("r:", ph_hi::R2),
    ("j:", ph_hi::Y2),
    ("'", ph_hi::STRESS),
    (",", ph_hi::STRESS2),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub fn from_ascii_hi(name: &str) -> Option<Phone> {
    HI_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub fn ascii_name_hi(p: Phone) -> &'static str {
    HI_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub fn ascii_string_hi(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_hi(p)).collect::<Vec<_>>().join(" ")
}

const VOWELS: &[Phone] = &[
    ph_hi::V_A,
    ph_hi::V_AA,
    ph_hi::V_I,
    ph_hi::V_II,
    ph_hi::V_U,
    ph_hi::V_UU,
    ph_hi::V_E,
    ph_hi::V_AI,
    ph_hi::V_O,
    ph_hi::V_AU,
    ph_hi::V_OO,
    ph_hi::V_AE,
    ph_hi::V_EH,
    ph_hi::N_A,
    ph_hi::N_AA,
    ph_hi::N_I,
    ph_hi::N_II,
    ph_hi::N_U,
    ph_hi::N_UU,
    ph_hi::N_E,
    ph_hi::N_AI,
    ph_hi::N_O,
    ph_hi::N_AU,
    ph_hi::N_OO,
];

/// Is this phone a vowel (the nucleus of a syllable)?
pub(crate) fn is_vowel_phone(p: Phone) -> bool {
    VOWELS.iter().any(|v| *v == p)
}

/// The nasalised form of an oral vowel (the vowel itself when it has none).
fn nasalize(v: Phone) -> Phone {
    const PAIRS: &[(Phone, Phone)] = &[
        (ph_hi::V_A, ph_hi::N_A),
        (ph_hi::V_AA, ph_hi::N_AA),
        (ph_hi::V_I, ph_hi::N_I),
        (ph_hi::V_II, ph_hi::N_II),
        (ph_hi::V_U, ph_hi::N_U),
        (ph_hi::V_UU, ph_hi::N_UU),
        (ph_hi::V_E, ph_hi::N_E),
        (ph_hi::V_AI, ph_hi::N_AI),
        (ph_hi::V_O, ph_hi::N_O),
        (ph_hi::V_AU, ph_hi::N_AU),
        (ph_hi::V_OO, ph_hi::N_OO),
    ];
    PAIRS.iter().find(|(o, _)| *o == v).map(|(_, n)| *n).unwrap_or(v)
}

/// The long form of a consonant (`None` for the ones that never double).
fn geminate(p: Phone) -> Option<Phone> {
    const PAIRS: &[(Phone, Phone)] = &[
        (ph_hi::K, ph_hi::K2),
        (ph_hi::G, ph_hi::G2),
        (ph_hi::TCH, ph_hi::TCH2),
        (ph_hi::J, ph_hi::J2),
        (ph_hi::TT, ph_hi::TT2),
        (ph_hi::DD, ph_hi::DD2),
        (ph_hi::NN, ph_hi::NN2),
        (ph_hi::T, ph_hi::T2),
        (ph_hi::D, ph_hi::D2),
        (ph_hi::N, ph_hi::N2),
        (ph_hi::P, ph_hi::P2),
        (ph_hi::B, ph_hi::B2),
        (ph_hi::M, ph_hi::M2),
        (ph_hi::L, ph_hi::L2),
        (ph_hi::S, ph_hi::S2),
        (ph_hi::V, ph_hi::V2),
        (ph_hi::R, ph_hi::R2),
        (ph_hi::Y, ph_hi::Y2),
    ];
    PAIRS.iter().find(|(o, _)| *o == p).map(|(_, g)| *g)
}

/// The plain stop of an aspirated one (`None` when the phone is not aspirated).
fn unaspirated(p: Phone) -> Option<Phone> {
    const PAIRS: &[(Phone, Phone)] = &[
        (ph_hi::KH, ph_hi::K),
        (ph_hi::GH, ph_hi::G),
        (ph_hi::CH, ph_hi::TCH),
        (ph_hi::JH, ph_hi::J),
        (ph_hi::TTH, ph_hi::TT),
        (ph_hi::DDH, ph_hi::DD),
        (ph_hi::TH, ph_hi::T),
        (ph_hi::DH, ph_hi::D),
        (ph_hi::PH, ph_hi::P),
        (ph_hi::BH, ph_hi::B),
        (ph_hi::RRH, ph_hi::RR),
    ];
    PAIRS.iter().find(|(a, _)| *a == p).map(|(_, u)| *u)
}

/// The names of the Latin letters as a Hindi speaker says them (Devanagari).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c.to_ascii_lowercase() {
        'a' => "\u{090F}",
        'b' => "\u{092C}\u{0940}",
        'c' => "\u{0938}\u{0940}",
        'd' => "\u{0921}\u{0940}",
        'e' => "\u{0908}",
        'f' => "\u{090F}\u{092B}\u{093C}",
        'g' => "\u{091C}\u{0940}",
        'h' => "\u{090F}\u{091A}",
        'i' => "\u{0906}\u{0908}",
        'j' => "\u{091C}\u{0947}",
        'k' => "\u{0915}\u{0947}",
        'l' => "\u{090F}\u{0932}",
        'm' => "\u{090F}\u{092E}",
        'n' => "\u{090F}\u{0928}",
        'o' => "\u{0913}",
        'p' => "\u{092A}\u{0940}",
        'q' => "\u{0915}\u{094D}\u{092F}\u{0942}",
        'r' => "\u{0906}\u{0930}",
        's' => "\u{090F}\u{0938}",
        't' => "\u{091F}\u{0940}",
        'u' => "\u{092F}\u{0942}",
        'v' => "\u{0935}\u{0940}",
        'w' => "\u{0921}\u{092C}\u{094D}\u{0932}\u{094D}\u{092F}\u{0942}",
        'x' => "\u{090F}\u{0915}\u{094D}\u{0938}",
        'y' => "\u{0935}\u{093E}\u{0908}",
        'z' => "\u{091C}\u{093C}\u{0947}\u{0921}",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// Devanagari

pub(crate) fn is_devanagari(c: char) -> bool {
    ('\u{0900}'..='\u{097F}').contains(&c)
}

/// The phone of a consonant letter (the nukta letters are precomposed by `hi_norm`).
fn cons_phone(c: char) -> Option<Phone> {
    Some(match c {
        '\u{0915}' => ph_hi::K,
        '\u{0916}' => {
            if plant_hi(4) {
                ph_hi::K
            } else {
                ph_hi::KH
            }
        }
        '\u{0917}' => ph_hi::G,
        '\u{0918}' => ph_hi::GH,
        '\u{0919}' => ph_hi::NG,
        '\u{091A}' => ph_hi::TCH,
        '\u{091B}' => ph_hi::CH,
        '\u{091C}' => ph_hi::J,
        '\u{091D}' => ph_hi::JH,
        '\u{091E}' => ph_hi::NY,
        '\u{091F}' => {
            if plant_hi(11) {
                ph_hi::T
            } else {
                ph_hi::TT
            }
        }
        '\u{0920}' => ph_hi::TTH,
        '\u{0921}' => ph_hi::DD,
        '\u{0922}' => ph_hi::DDH,
        '\u{0923}' => ph_hi::NN,
        '\u{0924}' => ph_hi::T,
        '\u{0925}' => ph_hi::TH,
        '\u{0926}' => ph_hi::D,
        '\u{0927}' => ph_hi::DH,
        '\u{0928}' | '\u{0929}' => ph_hi::N,
        '\u{092A}' => ph_hi::P,
        '\u{092B}' => ph_hi::PH,
        '\u{092C}' => ph_hi::B,
        '\u{092D}' => ph_hi::BH,
        '\u{092E}' => ph_hi::M,
        '\u{092F}' => ph_hi::Y,
        '\u{0930}' | '\u{0931}' => ph_hi::R,
        '\u{0932}' | '\u{0933}' | '\u{0934}' => ph_hi::L,
        '\u{0935}' => ph_hi::V,
        '\u{0936}' | '\u{0937}' => ph_hi::SH,
        '\u{0938}' => ph_hi::S,
        '\u{0939}' => ph_hi::H,
        '\u{0958}' => {
            if plant_hi(5) {
                ph_hi::K
            } else {
                ph_hi::Q
            }
        }
        '\u{0959}' => ph_hi::X,
        '\u{095A}' => ph_hi::GAMMA,
        '\u{095B}' => ph_hi::Z,
        '\u{095C}' => ph_hi::RR,
        '\u{095D}' => ph_hi::RRH,
        '\u{095E}' => ph_hi::F,
        '\u{095F}' => ph_hi::Y,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Vow {
    /// the inherent vowel (kept or deleted by `schwa_keep`)
    Inh,
    /// a virama at the end of the word: no vowel at all
    Halant,
    /// an explicit vowel (a vowel sign or an independent vowel)
    Ex(Phone),
    /// the vowel ऋ / ृ: read as ɾ + ɪ
    Ri,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Nas {
    No,
    Anus,
    Cand,
}

/// One akshara: the consonants of a cluster, its vowel, a nasal mark and a visarga.
#[derive(Clone, Debug)]
struct Ak {
    cons: Vec<Phone>,
    vow: Vow,
    nas: Nas,
    vis: bool,
}

fn matra(c: char) -> Option<Vow> {
    Some(match c {
        '\u{093E}' => {
            if plant_hi(8) {
                Vow::Ex(ph_hi::V_A)
            } else {
                Vow::Ex(ph_hi::V_AA)
            }
        }
        '\u{093F}' => Vow::Ex(ph_hi::V_I),
        '\u{0940}' => Vow::Ex(ph_hi::V_II),
        '\u{0941}' => Vow::Ex(ph_hi::V_U),
        '\u{0942}' => Vow::Ex(ph_hi::V_UU),
        '\u{0943}' | '\u{0944}' => Vow::Ri,
        '\u{0945}' => Vow::Ex(ph_hi::V_AE),
        '\u{0946}' | '\u{0947}' => Vow::Ex(ph_hi::V_E),
        '\u{0948}' => Vow::Ex(ph_hi::V_AI),
        '\u{0949}' | '\u{094A}' => Vow::Ex(ph_hi::V_OO),
        '\u{094B}' => Vow::Ex(ph_hi::V_O),
        '\u{094C}' => Vow::Ex(ph_hi::V_AU),
        _ => return None,
    })
}

fn independent_vowel(c: char) -> Option<Vow> {
    Some(match c {
        '\u{0905}' => Vow::Ex(ph_hi::V_A),
        '\u{0906}' => Vow::Ex(ph_hi::V_AA),
        '\u{0907}' => Vow::Ex(ph_hi::V_I),
        '\u{0908}' => Vow::Ex(ph_hi::V_II),
        '\u{0909}' => Vow::Ex(ph_hi::V_U),
        '\u{090A}' => Vow::Ex(ph_hi::V_UU),
        '\u{090B}' | '\u{0960}' => Vow::Ri,
        '\u{090D}' => Vow::Ex(ph_hi::V_AE),
        '\u{090E}' | '\u{090F}' => Vow::Ex(ph_hi::V_E),
        '\u{0910}' => Vow::Ex(ph_hi::V_AI),
        '\u{0911}' | '\u{0912}' => Vow::Ex(ph_hi::V_OO),
        '\u{0913}' => Vow::Ex(ph_hi::V_O),
        '\u{0914}' => Vow::Ex(ph_hi::V_AU),
        _ => return None,
    })
}

/// Add a consonant to a cluster; the cluster ज्ञ is read ɡj.
fn push_cons(cons: &mut Vec<Phone>, p: Phone) {
    if p == ph_hi::NY && cons.last() == Some(&ph_hi::J) && !plant_hi(10) {
        cons.pop();
        cons.push(ph_hi::G);
        cons.push(ph_hi::Y);
        return;
    }
    cons.push(p);
}

fn parse_aksharas(chars: &[char]) -> Vec<Ak> {
    let mut aks: Vec<Ak> = Vec::new();
    let mut cur: Option<Ak> = None;
    for &c in chars {
        if let Some(p) = cons_phone(c) {
            let extend = matches!(&cur, Some(a) if a.vow == Vow::Halant);
            if extend {
                if let Some(a) = cur.as_mut() {
                    push_cons(&mut a.cons, p);
                    a.vow = Vow::Inh;
                }
            } else {
                if let Some(a) = cur.take() {
                    aks.push(a);
                }
                cur = Some(Ak { cons: vec![p], vow: Vow::Inh, nas: Nas::No, vis: false });
            }
            continue;
        }
        if c == '\u{094D}' {
            if let Some(a) = cur.as_mut() {
                if a.vow == Vow::Inh && !a.cons.is_empty() {
                    a.vow = Vow::Halant;
                }
            }
            continue;
        }
        if let Some(m) = matra(c) {
            if let Some(a) = cur.as_mut() {
                if a.vow == Vow::Inh && !a.cons.is_empty() {
                    a.vow = m;
                }
            }
            continue;
        }
        if c == '\u{0902}' {
            if let Some(a) = cur.as_mut() {
                a.nas = Nas::Anus;
            }
            continue;
        }
        if c == '\u{0901}' {
            if let Some(a) = cur.as_mut() {
                a.nas = Nas::Cand;
            }
            continue;
        }
        if c == '\u{0903}' {
            if let Some(a) = cur.as_mut() {
                if !plant_hi(6) {
                    a.vis = true;
                }
            }
            continue;
        }
        if let Some(v) = independent_vowel(c) {
            if let Some(a) = cur.take() {
                aks.push(a);
            }
            cur = Some(Ak { cons: Vec::new(), vow: v, nas: Nas::No, vis: false });
            continue;
        }
        // any other character ends the akshara
        if let Some(a) = cur.take() {
            aks.push(a);
        }
    }
    if let Some(a) = cur.take() {
        aks.push(a);
    }
    aks
}

/// For every akshara: is its vowel pronounced? (Only the inherent vowel can be dropped.)
///
/// The final inherent vowel of a word of two or more aksharas is dropped. Then, from right to left, the
/// inherent vowel of a middle akshara is dropped when: it is a single consonant without a nasal mark or
/// visarga; the akshara before it has a vowel (it is not a lone virama); the akshara after it keeps its vowel;
/// and the akshara after it is a single consonant (a conjunct or a vowel letter after it blocks the deletion:
/// उनहत्तर keeps the schwa of ह, मुंबई keeps the schwa of ब); it does not follow an anusvara that has turned
/// into a nasal consonant (इंतज़ार keeps the schwa of त, no three consonants in a row). The first akshara never
/// loses its vowel and a conjunct akshara keeps its own.
fn schwa_keep(aks: &[Ak]) -> Vec<bool> {
    let n = aks.len();
    let mut keep = vec![true; n];
    for i in 0..n {
        if aks[i].vow == Vow::Halant {
            keep[i] = false;
        }
    }
    let deletable = |a: &Ak| a.vow == Vow::Inh && a.nas == Nas::No && !a.vis && !a.cons.is_empty();
    if n >= 2 && deletable(&aks[n - 1]) && !plant_hi(1) {
        keep[n - 1] = false;
    }
    if n >= 3 && !plant_hi(2) {
        let mut i = n - 2;
        while i >= 1 {
            let a = &aks[i];
            let nasal_coda_before = aks[i - 1].nas == Nas::Anus && nasal_before(first_cons(aks, i)).is_some();
            if deletable(a) && a.cons.len() == 1 && aks[i - 1].vow != Vow::Halant && !nasal_coda_before && keep[i + 1] && aks[i + 1].cons.len() == 1 {
                keep[i] = false;
            }
            i -= 1;
        }
    }
    keep
}

/// The nasal consonant that an anusvara becomes before this consonant (`None`: the vowel is nasalised).
fn nasal_before(next: Option<Phone>) -> Option<Phone> {
    let p = next?;
    let velar = [ph_hi::K, ph_hi::KH, ph_hi::G, ph_hi::GH, ph_hi::NG];
    let palatal = [ph_hi::TCH, ph_hi::CH, ph_hi::J, ph_hi::JH, ph_hi::NY];
    let retroflex = [ph_hi::TT, ph_hi::TTH, ph_hi::DD, ph_hi::DDH, ph_hi::NN];
    let dental = [ph_hi::T, ph_hi::TH, ph_hi::D, ph_hi::DH, ph_hi::N];
    let labial = [ph_hi::P, ph_hi::PH, ph_hi::B, ph_hi::BH, ph_hi::M];
    if velar.contains(&p) {
        Some(ph_hi::NG)
    } else if palatal.contains(&p) {
        Some(ph_hi::NY)
    } else if retroflex.contains(&p) {
        Some(ph_hi::NN)
    } else if dental.contains(&p) {
        Some(ph_hi::N)
    } else if labial.contains(&p) {
        Some(ph_hi::M)
    } else {
        None
    }
}

fn first_cons(aks: &[Ak], j: usize) -> Option<Phone> {
    aks.get(j).and_then(|a| a.cons.first().copied())
}

/// Two equal consonants in a row become one long consonant; an aspirated one after its own plain
/// stop (ख्ख) keeps both (k kʰ).
fn merge_geminates(v: Vec<Phone>) -> Vec<Phone> {
    if plant_hi(9) {
        return v;
    }
    let mut out: Vec<Phone> = Vec::with_capacity(v.len());
    for p in v {
        if let Some(&last) = out.last() {
            if last == p && !is_vowel_phone(p) && p != ph_hi::STRESS && p != ph_hi::STRESS2 {
                if let Some(plain) = unaspirated(p) {
                    let l = out.len();
                    out[l - 1] = plain;
                    out.push(p);
                    continue;
                } else if let Some(g) = geminate(p) {
                    let l = out.len();
                    out[l - 1] = g;
                    continue;
                }
            }
        }
        out.push(p);
    }
    out
}

fn devanagari_phones(word: &str) -> Vec<Phone> {
    let chars = hi_norm::compose_chars(word);
    let aks = parse_aksharas(&chars);
    if aks.is_empty() {
        return Vec::new();
    }
    let keep = schwa_keep(&aks);
    let mut out: Vec<Phone> = Vec::new();
    for (i, a) in aks.iter().enumerate() {
        for &p in &a.cons {
            out.push(p);
        }
        let v: Option<Phone> = match a.vow {
            Vow::Inh => {
                if keep[i] {
                    Some(ph_hi::V_A)
                } else {
                    None
                }
            }
            Vow::Halant => None,
            Vow::Ex(p) => Some(p),
            Vow::Ri => {
                out.push(ph_hi::R);
                Some(ph_hi::V_I)
            }
        };
        if let Some(vp) = v {
            match a.nas {
                Nas::No => out.push(vp),
                Nas::Cand => out.push(nasalize(vp)),
                Nas::Anus => match nasal_before(first_cons(&aks, i + 1)) {
                    Some(nc) if !plant_hi(3) => {
                        out.push(vp);
                        out.push(nc);
                    }
                    _ => out.push(nasalize(vp)),
                },
            }
        }
        if a.vis {
            out.push(ph_hi::H);
        }
    }
    merge_geminates(out)
}

// ---------------------------------------------------------------------------------------------
// Latin letters (modest English-like reading)

fn is_latin_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn latin_phones(word: &str) -> Vec<Phone> {
    let w: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_lowercase()).collect();
    let n = w.len();
    let mut out: Vec<Phone> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = w[i];
        let nx = if i + 1 < n { w[i + 1] } else { '\0' };
        let nx2 = if i + 2 < n { w[i + 2] } else { '\0' };
        // digraphs
        let two: Option<Vec<Phone>> = match (c, nx) {
            ('c', 'h') => Some(vec![ph_hi::TCH]),
            ('s', 'h') => Some(vec![ph_hi::SH]),
            ('t', 'h') => Some(vec![ph_hi::TH]),
            ('p', 'h') => Some(vec![ph_hi::F]),
            ('c', 'k') => Some(vec![ph_hi::K]),
            ('q', 'u') => Some(vec![ph_hi::K, ph_hi::V]),
            ('w', 'h') => Some(vec![ph_hi::V]),
            ('e', 'e') | ('e', 'a') | ('i', 'e') => Some(vec![ph_hi::V_II]),
            ('o', 'o') => Some(vec![ph_hi::V_UU]),
            ('a', 'i') | ('a', 'y') => Some(vec![ph_hi::V_E]),
            ('o', 'a') => Some(vec![ph_hi::V_O]),
            ('o', 'u') | ('o', 'w') | ('a', 'u') | ('a', 'w') => Some(vec![ph_hi::V_AU]),
            ('o', 'i') | ('o', 'y') => Some(vec![ph_hi::V_OO, ph_hi::V_I]),
            ('n', 'g') => {
                if is_latin_vowel(nx2) {
                    Some(vec![ph_hi::NG, ph_hi::G])
                } else {
                    Some(vec![ph_hi::NG])
                }
            }
            ('k', 'n') if i == 0 => Some(vec![ph_hi::N]),
            ('w', 'r') if i == 0 => Some(vec![ph_hi::R]),
            _ => None,
        };
        if let Some(v) = two {
            // `kn` and `wr` drop their first letter only: they consume two letters but give one phone
            out.extend(v);
            i += 2;
            continue;
        }
        let soft = matches!(nx, 'e' | 'i' | 'y');
        match c {
            'a' => out.push(ph_hi::V_AE),
            'e' => {
                let silent_final = i + 1 == n && i >= 2 && !is_latin_vowel(w[i - 1]) && w[..i].iter().any(|x| is_latin_vowel(*x));
                if !silent_final {
                    out.push(ph_hi::V_EH);
                }
            }
            'i' => out.push(ph_hi::V_I),
            'o' => out.push(ph_hi::V_OO),
            'u' => out.push(ph_hi::V_A),
            'y' => {
                if i == 0 && is_latin_vowel(nx) {
                    out.push(ph_hi::Y);
                } else if i + 1 == n {
                    out.push(ph_hi::V_II);
                } else {
                    out.push(ph_hi::V_I);
                }
            }
            'b' => out.push(ph_hi::B),
            'c' => out.push(if soft { ph_hi::S } else { ph_hi::K }),
            'd' => out.push(ph_hi::D),
            'f' => out.push(ph_hi::F),
            'g' => out.push(if soft { ph_hi::J } else { ph_hi::G }),
            'h' => out.push(ph_hi::H),
            'j' => out.push(ph_hi::J),
            'k' | 'q' => out.push(ph_hi::K),
            'l' => out.push(ph_hi::L),
            'm' => out.push(ph_hi::M),
            'n' => out.push(ph_hi::N),
            'p' => out.push(ph_hi::P),
            'r' => out.push(ph_hi::R),
            's' => out.push(ph_hi::S),
            't' => out.push(ph_hi::T),
            'v' | 'w' => out.push(ph_hi::V),
            'x' => {
                if i == 0 {
                    out.push(ph_hi::Z);
                } else {
                    out.push(ph_hi::K);
                    out.push(ph_hi::S);
                }
            }
            'z' => out.push(ph_hi::Z),
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Stress

/// How much a phone between two vowels weighs in a syllable coda: a long consonant counts two.
fn cons_weight(p: Phone) -> usize {
    if p == ph_hi::STRESS || p == ph_hi::STRESS2 {
        0
    } else if p.ends_with('\u{02D0}') {
        2
    } else {
        1
    }
}

/// Is the syllable of the k-th nucleus heavy? A long vowel is heavy; so is a coda of two consonants
/// (one for the last syllable of the word).
fn is_heavy(ph: &[Phone], nuclei: &[usize], k: usize) -> bool {
    let idx = nuclei[k];
    if ph[idx].ends_with('\u{02D0}') {
        return true;
    }
    let end = if k + 1 < nuclei.len() { nuclei[k + 1] } else { ph.len() };
    let mut sum = 0usize;
    for p in &ph[idx + 1..end] {
        sum += cons_weight(*p);
    }
    if k + 1 < nuclei.len() {
        sum >= 2
    } else {
        sum >= 1
    }
}

/// Put the primary stress mark right before the onset of the stressed syllable. The syllable is: the
/// only one of a short word; else the last heavy syllable that is not the final one; else the final
/// syllable when it is heavy; else the first one. (UNSURE: the weight rule is the author's reading
/// of the usual description of Hindi stress.)
pub(crate) fn assign_stress(ph: &mut Vec<Phone>) {
    let mut nuclei: Vec<usize> = Vec::new();
    for (i, p) in ph.iter().enumerate() {
        if is_vowel_phone(*p) {
            nuclei.push(i);
        }
    }
    let n = nuclei.len();
    if n == 0 {
        return;
    }
    let mut chosen = 0usize;
    if n > 1 {
        let mut found: Option<usize> = None;
        let mut k = n - 1;
        while k > 0 {
            k -= 1;
            if is_heavy(ph, &nuclei, k) {
                found = Some(k);
                break;
            }
        }
        chosen = match found {
            Some(k) => k,
            None => {
                if is_heavy(ph, &nuclei, n - 1) {
                    n - 1
                } else {
                    0
                }
            }
        };
    }
    if plant_hi(7) {
        chosen = 0;
    }
    let pos = if chosen == 0 {
        0
    } else {
        let prev = nuclei[chosen - 1];
        let mut sum = 0usize;
        for p in &ph[prev + 1..nuclei[chosen]] {
            sum += cons_weight(*p);
        }
        if sum >= 2 {
            nuclei[chosen] - 1
        } else {
            prev + 1
        }
    };
    ph.insert(pos, ph_hi::STRESS);
}

/// The phones of ONE lowercase word (Devanagari letters or Latin letters); empty when nothing can be read.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    let canon = hi_norm::canon(word);
    if let Some(p) = hi_lex::lookup(&canon) {
        return p.to_vec();
    }
    let has_dev = canon.chars().any(is_devanagari);
    let mut ph = if has_dev { devanagari_phones(&canon) } else { latin_phones(&canon) };
    assign_stress(&mut ph);
    ph
}
