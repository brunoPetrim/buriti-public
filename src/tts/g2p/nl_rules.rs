//! The rules of the Dutch (Netherlands standard) grapheme-to-phoneme conversion, one word at a time.
//!
//! Pipeline: lexicon of exceptions first (`nl_lex`); else `rules_phones`: `tokenize` (letters to vowel and
//! consonant tokens, with the vowel digraphs aa ee oo uu ie oe eu ui ou au ei ij ... and the consonant
//! digraphs ch sch sj tj ng ck ph th qu), the nuclei (every vowel token is one), the syllable starts
//! (`onset_starts`), the stressed nucleus (`stress_nucleus`: written accent, ending table, unstressed
//! prefix, else the first syllable), the phone of each vowel with its context (`vowel_phone`: long in an
//! open syllable, short in a closed one, schwa in the unstressed syllables) and of each consonant
//! (`cons_phones`: final devoicing, doubled letters read once, ng and nk, tj, sj).
//!
//! HAND-WRITTEN from the author's knowledge of Dutch: no dictionary and no espeak-ng data or rules. The
//! target is what espeak-ng writes for `nl` as far as the author remembers it; the choices that are guesses
//! are marked UNSURE in the comments and listed in NOTES.md. Compounds are NOT split (a compound gets the
//! stress of its first syllable and no secondary stress), so long compounds and loanwords with a final
//! stress are the weak spot; the exceptions lexicon covers the commonest ones.

#![allow(dead_code)]

use super::nl_lex;
use super::Phone;

/// A plant of the tests (`BURITI_PLANT_A41_NL=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_nl(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_NL").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_nl(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the Dutch front end (IPA). A phone can be several characters
/// (a long vowel, a diphthong); the stress marks stand right before the ONSET of the syllable
/// (`nl_symbols` moves them before the vowel).
pub mod ph_nl {
    use super::Phone;
    pub const A: Phone = "\u{0251}"; // ɑ (kat)
    pub const AA: Phone = "a\u{02D0}"; // aː (maan)
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ (bed)
    pub const EE: Phone = "e\u{02D0}"; // eː (zee)
    pub const SCHWA: Phone = "\u{0259}"; // ə
    pub const I_SHORT: Phone = "\u{026A}"; // ɪ (kip)
    pub const I: Phone = "i"; // (vies)
    pub const O_OPEN: Phone = "\u{0254}"; // ɔ (bos)
    pub const OO: Phone = "o\u{02D0}"; // oː (boom)
    pub const Y_SHORT: Phone = "\u{028F}"; // ʏ (bus)
    pub const Y: Phone = "y"; // (nu)
    pub const UU: Phone = "y\u{02D0}"; // yː (muur)
    pub const U: Phone = "u"; // (boek)
    pub const EU: Phone = "\u{00F8}\u{02D0}"; // øː (deur)
    pub const EI: Phone = "\u{025B}i"; // ɛi (ei, ij)
    pub const UI: Phone = "\u{0153}y"; // œy (huis)
    pub const AU: Phone = "\u{0251}u"; // ɑu (oud, au)
    pub const AAI: Phone = "a\u{02D0}i"; // aːi (haai)
    pub const OOI: Phone = "o\u{02D0}i"; // oːi (mooi)
    pub const OEI: Phone = "ui"; // ui (boei)
    pub const EEU: Phone = "e\u{02D0}u"; // eːu (eeuw)
    pub const IEU: Phone = "iu"; // iu (nieuw)
    pub const AI: Phone = "ai"; // ai (loanwords)
    pub const OI: Phone = "\u{0254}i"; // ɔi (hoi)
    pub const YU: Phone = "yu"; // yu (uw, ruw)
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ (loanwords only, from the lexicon)
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const X: Phone = "x"; // g at the end, ch
    pub const GAMMA: Phone = "\u{0263}"; // ɣ (g)
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const ZH: Phone = "\u{0292}"; // ʒ
    pub const TSH: Phone = "t\u{0283}"; // tʃ (loanwords, lexicon)
    pub const DZH: Phone = "d\u{0292}"; // dʒ (loanwords, lexicon)
    pub const H: Phone = "h";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const NY: Phone = "\u{0272}"; // ɲ
    pub const L: Phone = "l";
    pub const R: Phone = "r";
    pub const J: Phone = "j";
    pub const W: Phone = "\u{028B}"; // ʋ (w)
    pub const C: Phone = "c"; // the palatal stop of -tje
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const STRESS2: Phone = "\u{02CC}"; // ˌ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
const NL_ASCII: &[(&str, Phone)] = &[
    ("A", ph_nl::A),
    ("a:", ph_nl::AA),
    ("E", ph_nl::E_OPEN),
    ("e:", ph_nl::EE),
    ("@", ph_nl::SCHWA),
    ("I", ph_nl::I_SHORT),
    ("i", ph_nl::I),
    ("O", ph_nl::O_OPEN),
    ("o:", ph_nl::OO),
    ("Y", ph_nl::Y_SHORT),
    ("y", ph_nl::Y),
    ("y:", ph_nl::UU),
    ("u", ph_nl::U),
    ("2:", ph_nl::EU),
    ("Ei", ph_nl::EI),
    ("9y", ph_nl::UI),
    ("Au", ph_nl::AU),
    ("a:i", ph_nl::AAI),
    ("o:i", ph_nl::OOI),
    ("ui", ph_nl::OEI),
    ("e:u", ph_nl::EEU),
    ("iu", ph_nl::IEU),
    ("ai", ph_nl::AI),
    ("Oi", ph_nl::OI),
    ("yu", ph_nl::YU),
    ("p", ph_nl::P),
    ("b", ph_nl::B),
    ("t", ph_nl::T),
    ("d", ph_nl::D),
    ("k", ph_nl::K),
    ("g", ph_nl::G),
    ("f", ph_nl::F),
    ("v", ph_nl::V),
    ("s", ph_nl::S),
    ("z", ph_nl::Z),
    ("x", ph_nl::X),
    ("G", ph_nl::GAMMA),
    ("S", ph_nl::SH),
    ("Z", ph_nl::ZH),
    ("tS", ph_nl::TSH),
    ("dZ", ph_nl::DZH),
    ("h", ph_nl::H),
    ("m", ph_nl::M),
    ("n", ph_nl::N),
    ("N", ph_nl::NG),
    ("J", ph_nl::NY),
    ("l", ph_nl::L),
    ("r", ph_nl::R),
    ("j", ph_nl::J),
    ("w", ph_nl::W),
    ("c", ph_nl::C),
    ("'", ph_nl::STRESS),
    (",", ph_nl::STRESS2),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub(crate) fn from_ascii_nl(name: &str) -> Option<Phone> {
    NL_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub(crate) fn ascii_name_nl(p: Phone) -> &'static str {
    NL_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub(crate) fn ascii_string_nl(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_nl(p)).collect::<Vec<_>>().join(" ")
}

/// Does this phone start with a vowel character (so it is a syllable peak)?
pub(crate) fn is_vowel_phone(p: Phone) -> bool {
    match p.chars().next() {
        Some(c) => matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | '\u{0251}' | '\u{025B}' | '\u{026A}' | '\u{0254}' | '\u{028F}' | '\u{00F8}' | '\u{0153}' | '\u{0259}'),
        None => false,
    }
}

/// The name of a letter as a spoken word (`None` for a character that is not a letter of the alphabet).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' | 'á' | 'à' | 'â' | 'ä' => "aa",
        'b' => "bee",
        'c' | 'ç' => "see",
        'd' => "dee",
        'e' | 'é' | 'è' | 'ê' | 'ë' => "ee",
        'f' => "ef",
        'g' => "gee",
        'h' => "haa",
        'i' | 'í' | 'ì' | 'î' | 'ï' => "ie",
        'j' => "jee",
        'k' => "kaa",
        'l' => "el",
        'm' => "em",
        'n' => "en",
        'o' | 'ó' | 'ò' | 'ô' | 'ö' => "oo",
        'p' => "pee",
        'q' => "kuu",
        'r' => "er",
        's' => "es",
        't' => "tee",
        'u' | 'ú' | 'ù' | 'û' | 'ü' => "uu",
        'v' => "vee",
        'w' => "wee",
        'x' => "iks",
        'y' => "ij",
        'z' => "zet",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------- tokens

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Vk {
    A,
    E,
    /// e with a grave or circumflex accent: always the open vowel
    Eopen,
    I,
    O,
    U,
    Y,
    Aa,
    Ee,
    Oo,
    Uu,
    Eu,
    Ie,
    Oe,
    Ui,
    Ou,
    Ei,
    Ai,
    Oi,
    Aai,
    Ooi,
    Oei,
    Eeu,
    Ieu,
    Uw,
}

/// A token: a vowel (kind, written acute accent) or a consonant. Consonant codes: the lowercase letters
/// are themselves (`x` is ks); `H` ch, `S` sch, `J` sj, `N` ng, `T` tj, `K` ck, `F` ph, `Q` qu.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tk {
    V(Vk, bool),
    C(char),
}

fn at(ch: &[char], k: usize) -> char {
    if k < ch.len() {
        ch[k]
    } else {
        '\0'
    }
}

fn is_vowel_letter(c: char) -> bool {
    matches!(
        c,
        'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'á' | 'à' | 'â' | 'ä' | 'é' | 'è' | 'ê' | 'ë' | 'í' | 'ì' | 'î' | 'ï' | 'ó' | 'ò' | 'ô' | 'ö' | 'ú' | 'ù' | 'û' | 'ü'
    )
}

fn soft_next(c: char) -> bool {
    matches!(c, 'e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'í' | 'ì' | 'î' | 'ï')
}

/// The tokens of a word and the character index where each starts.
fn tokenize(ch: &[char]) -> (Vec<Tk>, Vec<usize>) {
    let n = ch.len();
    let mut toks: Vec<Tk> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        let c1 = at(ch, i + 1);
        let c2 = at(ch, i + 2);
        let mut len = 1usize;
        let tk: Option<Tk> = match c {
            'a' => {
                if c1 == 'a' && c2 == 'i' {
                    len = 3;
                    Some(Tk::V(Vk::Aai, false))
                } else if c1 == 'a' {
                    len = 2;
                    Some(Tk::V(Vk::Aa, false))
                } else if c1 == 'u' {
                    // au, auw: the w is part of the vowel unless a vowel follows (blauwe)
                    len = if c2 == 'w' && !is_vowel_letter(at(ch, i + 3)) { 3 } else { 2 };
                    Some(Tk::V(Vk::Ou, false))
                } else if c1 == 'i' {
                    len = 2;
                    Some(Tk::V(Vk::Ai, false))
                } else {
                    Some(Tk::V(Vk::A, false))
                }
            }
            'e' => {
                if c1 == 'e' && c2 == 'u' {
                    len = if at(ch, i + 3) == 'w' && !is_vowel_letter(at(ch, i + 4)) { 4 } else { 3 };
                    Some(Tk::V(Vk::Eeu, false))
                } else if c1 == 'e' {
                    len = 2;
                    Some(Tk::V(Vk::Ee, false))
                } else if c1 == 'i' {
                    len = 2;
                    Some(Tk::V(Vk::Ei, false))
                } else if c1 == 'u' {
                    len = 2;
                    Some(Tk::V(Vk::Eu, false))
                } else {
                    Some(Tk::V(Vk::E, false))
                }
            }
            'i' => {
                if c1 == 'e' && c2 == 'u' {
                    len = if at(ch, i + 3) == 'w' && !is_vowel_letter(at(ch, i + 4)) { 4 } else { 3 };
                    Some(Tk::V(Vk::Ieu, false))
                } else if c1 == 'e' {
                    len = 2;
                    Some(Tk::V(Vk::Ie, false))
                } else if c1 == 'j' {
                    len = 2;
                    Some(Tk::V(Vk::Ei, false))
                } else {
                    Some(Tk::V(Vk::I, false))
                }
            }
            'o' => {
                if c1 == 'o' && c2 == 'i' {
                    len = 3;
                    Some(Tk::V(Vk::Ooi, false))
                } else if c1 == 'o' {
                    len = 2;
                    Some(Tk::V(Vk::Oo, false))
                } else if c1 == 'e' && c2 == 'i' {
                    len = 3;
                    Some(Tk::V(Vk::Oei, false))
                } else if c1 == 'e' {
                    len = 2;
                    Some(Tk::V(Vk::Oe, false))
                } else if c1 == 'u' {
                    len = if c2 == 'w' && !is_vowel_letter(at(ch, i + 3)) { 3 } else { 2 };
                    Some(Tk::V(Vk::Ou, false))
                } else if c1 == 'i' {
                    len = 2;
                    Some(Tk::V(Vk::Oi, false))
                } else {
                    Some(Tk::V(Vk::O, false))
                }
            }
            'u' => {
                if c1 == 'u' {
                    len = 2;
                    Some(Tk::V(Vk::Uu, false))
                } else if c1 == 'i' {
                    len = 2;
                    Some(Tk::V(Vk::Ui, false))
                } else if c1 == 'w' && !is_vowel_letter(c2) {
                    len = 2;
                    Some(Tk::V(Vk::Uw, false))
                } else {
                    Some(Tk::V(Vk::U, false))
                }
            }
            'y' => {
                if i == 0 && is_vowel_letter(c1) {
                    Some(Tk::C('j'))
                } else {
                    Some(Tk::V(Vk::Y, false))
                }
            }
            'á' => Some(Tk::V(Vk::A, true)),
            'à' | 'â' | 'ä' => Some(Tk::V(Vk::A, false)),
            'é' => Some(Tk::V(Vk::E, true)),
            'è' | 'ê' => Some(Tk::V(Vk::Eopen, false)),
            'ë' => Some(Tk::V(Vk::E, false)),
            'í' => Some(Tk::V(Vk::I, true)),
            'ì' | 'î' | 'ï' => Some(Tk::V(Vk::I, false)),
            'ó' => Some(Tk::V(Vk::O, true)),
            'ò' | 'ô' | 'ö' => Some(Tk::V(Vk::O, false)),
            'ú' => Some(Tk::V(Vk::U, true)),
            'ù' | 'û' | 'ü' => Some(Tk::V(Vk::U, false)),
            'c' => {
                if c1 == 'h' {
                    len = 2;
                    Some(Tk::C('H'))
                } else if c1 == 'k' {
                    len = 2;
                    Some(Tk::C('K'))
                } else if soft_next(c1) {
                    Some(Tk::C('s'))
                } else {
                    Some(Tk::C('k'))
                }
            }
            'ç' => Some(Tk::C('s')),
            'n' => {
                if c1 == 'g' {
                    len = 2;
                    Some(Tk::C('N'))
                } else {
                    Some(Tk::C('n'))
                }
            }
            'p' => {
                if c1 == 'h' {
                    len = 2;
                    Some(Tk::C('F'))
                } else {
                    Some(Tk::C('p'))
                }
            }
            'q' => {
                if c1 == 'u' {
                    len = 2;
                    Some(Tk::C('Q'))
                } else {
                    Some(Tk::C('k'))
                }
            }
            's' => {
                if c1 == 'c' && c2 == 'h' {
                    len = 3;
                    Some(Tk::C('S'))
                } else if c1 == 'j' {
                    len = 2;
                    Some(Tk::C('J'))
                } else {
                    Some(Tk::C('s'))
                }
            }
            't' => {
                if c1 == 'h' {
                    len = 2;
                    Some(Tk::C('t'))
                } else if c1 == 'j' {
                    len = 2;
                    Some(Tk::C('T'))
                } else {
                    Some(Tk::C('t'))
                }
            }
            'x' => Some(Tk::C('x')),
            'b' | 'd' | 'f' | 'g' | 'h' | 'j' | 'k' | 'l' | 'm' | 'r' | 'v' | 'w' | 'z' => Some(Tk::C(c)),
            _ => None,
        };
        if let Some(t) = tk {
            toks.push(t);
            starts.push(i);
        }
        i += len;
    }
    (toks, starts)
}

// ---------------------------------------------------------------------------------------------- syllables

/// Consonant tokens that always close the syllable before them (they keep the vowel short):
/// ng, ch, sch, ck, x.
fn coda_only(t: Tk) -> bool {
    matches!(t, Tk::C('N') | Tk::C('H') | Tk::C('S') | Tk::C('K') | Tk::C('x'))
}

/// Can `a` + `b` begin a syllable (pl, br, tr ...)? tl and dl split.
fn onset_cluster(a: Tk, b: Tk) -> bool {
    let first = matches!(a, Tk::C('b') | Tk::C('d') | Tk::C('f') | Tk::C('g') | Tk::C('k') | Tk::C('p') | Tk::C('t') | Tk::C('v'));
    match b {
        Tk::C('r') => first,
        Tk::C('l') => first && !matches!(a, Tk::C('t') | Tk::C('d') | Tk::C('v')),
        _ => false,
    }
}

/// The token index where each syllable starts (its onset). `vidx` are the vowel tokens, one per syllable.
fn onset_starts(toks: &[Tk], vidx: &[usize]) -> Vec<usize> {
    let mut v: Vec<usize> = vec![0];
    for k in 1..vidx.len() {
        let e = vidx[k];
        let s = vidx[k - 1] + 1;
        let m = e - s;
        let p = if m == 0 {
            e
        } else if coda_only(toks[e - 1]) {
            e
        } else if m >= 2 && onset_cluster(toks[e - 2], toks[e - 1]) {
            e - 2
        } else {
            e - 1
        };
        v.push(p);
    }
    v
}

/// Does the word start with an unstressed prefix (be- ge- ver- her- ont-)? `Some(phone of the vowel)`
/// when the vowel is fixed (schwa for be ge ver, open e for her), `Some("")` is not used; the prefix
/// count is always one syllable. `None` when there is no prefix or the rest of the word is too short
/// (beter, geven, verder, herder, geld, beer, geen).
fn prefix_of(toks: &[Tk]) -> Option<Option<Phone>> {
    let is_c = |k: usize, c: char| toks.get(k) == Some(&Tk::C(c));
    let is_e = |k: usize| toks.get(k) == Some(&Tk::V(Vk::E, false));
    let (len, vowel): (usize, Option<Phone>) = if is_c(0, 'b') && is_e(1) {
        (2, Some(ph_nl::SCHWA))
    } else if is_c(0, 'g') && is_e(1) {
        (2, Some(ph_nl::SCHWA))
    } else if is_c(0, 'v') && is_e(1) && is_c(2, 'r') {
        (3, Some(ph_nl::SCHWA))
    } else if is_c(0, 'h') && is_e(1) && is_c(2, 'r') {
        (3, Some(ph_nl::E_OPEN))
    } else if toks.first() == Some(&Tk::V(Vk::O, false)) && is_c(1, 'n') && is_c(2, 't') {
        (3, None)
    } else {
        return None;
    };
    if len < toks.len() && !matches!(toks[len], Tk::C(_)) && vowel.is_some() && len == 2 {
        return None;
    }
    let rest = &toks[len.min(toks.len())..];
    let rv = rest.iter().filter(|t| matches!(t, Tk::V(..))).count();
    if rv == 0 {
        return None;
    }
    if rv == 1 {
        let vi = rest.iter().position(|t| matches!(t, Tk::V(..)))?;
        if rest[vi] == Tk::V(Vk::E, false) {
            let after = &rest[vi + 1..];
            let ok = after.is_empty() || (after.len() == 1 && matches!(after[0], Tk::C('n') | Tk::C('l') | Tk::C('r') | Tk::C('s') | Tk::C('m') | Tk::C('t')));
            if ok {
                return None;
            }
        }
    }
    Some(vowel)
}

/// Endings (spelling, nucleus counted from the end: 0 last, 1 penultimate) that attract the stress, and
/// the least number of syllables the word must have.
const FINAL_STRESS: &[(&str, usize, usize)] = &[
    ("eur", 0, 2),
    ("eurs", 0, 2),
    ("ier", 0, 2),
    ("iers", 0, 2),
    ("iek", 0, 2),
    ("ief", 0, 2),
    ("aal", 0, 2),
    ("aat", 0, 2),
    ("oon", 0, 2),
    ("ist", 0, 2),
    ("isten", 0, 2),
    ("teit", 0, 2),
    ("logie", 0, 2),
    ("grafie", 0, 2),
    ("sofie", 0, 2),
    ("tie", 1, 2),
    ("ties", 1, 2),
    ("ade", 1, 3),
    ("age", 1, 3),
    ("ine", 1, 3),
];

/// Which nucleus carries the primary stress.
fn stress_nucleus(word: &str, toks: &[Tk], vidx: &[usize]) -> usize {
    let nv = vidx.len();
    // a written acute accent
    for (k, &i) in vidx.iter().enumerate() {
        if let Tk::V(_, true) = toks[i] {
            return k;
        }
    }
    if nv == 1 {
        return 0;
    }
    if !plant_nl(9) {
        for (suf, off, min) in FINAL_STRESS {
            if nv >= *min && word.ends_with(suf) && word.chars().count() > suf.chars().count() {
                if *off < nv {
                    return nv - 1 - *off;
                }
            }
        }
    }
    if !plant_nl(8) && prefix_of(toks).is_some() && nv >= 2 {
        return 1;
    }
    0
}

/// The nuclei whose vowel is reduced by a suffix: (the -ig nucleus, the -lijk nucleus).
fn suffix_nuclei(word: &str, toks: &[Tk], vidx: &[usize], starts: &[usize]) -> (Option<usize>, Option<usize>) {
    let len = word.chars().count();
    let mut ig: Option<usize> = None;
    let mut lijk: Option<usize> = None;
    for suf in ["ig", "ige", "igen", "iger", "igs"] {
        if word.ends_with(suf) {
            let st = len - suf.chars().count();
            for (k, &i) in vidx.iter().enumerate() {
                if starts[i] == st && toks[i] == Tk::V(Vk::I, false) {
                    ig = Some(k);
                }
            }
            break;
        }
    }
    for suf in ["lijk", "lijke", "lijken", "lijks", "lijker"] {
        if word.ends_with(suf) {
            let st = len - suf.chars().count() + 1;
            for (k, &i) in vidx.iter().enumerate() {
                if starts[i] == st && toks[i] == Tk::V(Vk::Ei, false) {
                    lijk = Some(k);
                }
            }
            break;
        }
    }
    (ig, lijk)
}

// ---------------------------------------------------------------------------------------------- phones

struct VCtx {
    stressed: bool,
    forced: bool,
    closed: bool,
    coda_n: usize,
    last_syll: bool,
    pretonic: bool,
    prefix_vowel: Option<Phone>,
    ig: bool,
    lijk: bool,
}

fn vowel_phone(vk: Vk, c: &VCtx) -> Phone {
    let st = c.stressed || c.forced;
    match vk {
        Vk::A => {
            if c.closed {
                ph_nl::A
            } else if st || c.last_syll {
                ph_nl::AA
            } else {
                ph_nl::A
            }
        }
        Vk::E => {
            if c.forced {
                ph_nl::EE
            } else if c.stressed {
                if c.closed && !plant_nl(5) {
                    ph_nl::E_OPEN
                } else {
                    ph_nl::EE
                }
            } else if let Some(p) = c.prefix_vowel {
                p
            } else if c.closed {
                if c.pretonic {
                    ph_nl::E_OPEN
                } else {
                    ph_nl::SCHWA
                }
            } else if c.last_syll {
                if plant_nl(7) {
                    ph_nl::EE
                } else {
                    ph_nl::SCHWA
                }
            } else if c.pretonic {
                ph_nl::EE
            } else {
                ph_nl::SCHWA
            }
        }
        Vk::Eopen => ph_nl::E_OPEN,
        Vk::I | Vk::Y => {
            if c.ig {
                ph_nl::SCHWA
            } else if c.closed {
                ph_nl::I_SHORT
            } else {
                ph_nl::I
            }
        }
        Vk::O => {
            if c.closed && !plant_nl(4) {
                ph_nl::O_OPEN
            } else {
                ph_nl::OO
            }
        }
        Vk::U => {
            if c.closed {
                ph_nl::Y_SHORT
            } else {
                ph_nl::Y
            }
        }
        Vk::Aa => ph_nl::AA,
        Vk::Ee => ph_nl::EE,
        Vk::Oo => ph_nl::OO,
        Vk::Uu => ph_nl::UU,
        Vk::Eu => ph_nl::EU,
        Vk::Ie => {
            if plant_nl(6) {
                ph_nl::I_SHORT
            } else {
                ph_nl::I
            }
        }
        Vk::Oe => ph_nl::U,
        Vk::Ui => ph_nl::UI,
        Vk::Ou => ph_nl::AU,
        Vk::Ei => {
            if c.lijk {
                ph_nl::SCHWA
            } else {
                ph_nl::EI
            }
        }
        Vk::Ai => ph_nl::AI,
        Vk::Oi => ph_nl::OI,
        Vk::Aai => ph_nl::AAI,
        Vk::Ooi => ph_nl::OOI,
        Vk::Oei => ph_nl::OEI,
        Vk::Eeu => ph_nl::EEU,
        Vk::Ieu => ph_nl::IEU,
        Vk::Uw => ph_nl::YU,
    }
}

/// The phones of a consonant token. `in_coda`: it closes its syllable (final devoicing applies);
/// `nv`: how many syllables the word has.
fn cons_phones(toks: &[Tk], i: usize, in_coda: bool, nv: usize) -> Vec<Phone> {
    let c = match toks[i] {
        Tk::C(c) => c,
        _ => return Vec::new(),
    };
    let prev = if i > 0 { Some(toks[i - 1]) } else { None };
    let next = toks.get(i + 1).copied();
    // a doubled letter is read once (the second one, which starts the next syllable)
    if next == Some(Tk::C(c)) && c != 'x' {
        return Vec::new();
    }
    let devoice = in_coda && !plant_nl(1);
    match c {
        'b' => vec![if devoice { ph_nl::P } else { ph_nl::B }],
        'd' => vec![if devoice { ph_nl::T } else { ph_nl::D }],
        'g' => vec![if devoice { ph_nl::X } else { ph_nl::GAMMA }],
        'v' => vec![if devoice { ph_nl::F } else { ph_nl::V }],
        'z' => vec![if devoice { ph_nl::S } else { ph_nl::Z }],
        'f' | 'F' => vec![ph_nl::F],
        'h' => {
            if matches!(next, Some(Tk::V(..))) {
                vec![ph_nl::H]
            } else {
                Vec::new()
            }
        }
        'j' => {
            // nj before a vowel is one sound (oranje), written on the n
            if prev == Some(Tk::C('n')) && matches!(next, Some(Tk::V(..))) {
                Vec::new()
            } else {
                vec![ph_nl::J]
            }
        }
        'k' | 'K' => vec![ph_nl::K],
        'l' => vec![ph_nl::L],
        'm' => vec![ph_nl::M],
        'n' => {
            if next == Some(Tk::C('k')) || next == Some(Tk::C('x')) {
                vec![if plant_nl(2) { ph_nl::N } else { ph_nl::NG }]
            } else if next == Some(Tk::C('j')) && matches!(toks.get(i + 2), Some(Tk::V(..))) {
                vec![ph_nl::NY]
            } else {
                vec![ph_nl::N]
            }
        }
        'p' => vec![ph_nl::P],
        'r' => vec![ph_nl::R],
        's' => vec![ph_nl::S],
        't' => {
            // -tie: a t before the final ie is ts (politie, informatie); after k only s (actie)
            if nv >= 2 && next == Some(Tk::V(Vk::Ie, false)) && (toks.get(i + 2).is_none() || toks.get(i + 2) == Some(&Tk::C('s'))) {
                if prev == Some(Tk::C('k')) {
                    vec![ph_nl::S]
                } else {
                    vec![ph_nl::T, ph_nl::S]
                }
            } else {
                vec![ph_nl::T]
            }
        }
        'w' => vec![ph_nl::W],
        'x' => vec![ph_nl::K, ph_nl::S],
        'H' => vec![ph_nl::X],
        'S' => {
            // -isch: a plain s (fysisch); else sx
            let after_i = matches!(prev, Some(Tk::V(Vk::I, _)));
            let end_or_e = next.is_none() || next == Some(Tk::V(Vk::E, false));
            if after_i && end_or_e {
                vec![ph_nl::S]
            } else {
                vec![ph_nl::S, ph_nl::X]
            }
        }
        'J' => vec![ph_nl::SH],
        'N' => vec![if plant_nl(3) { ph_nl::N } else { ph_nl::NG }],
        'T' => vec![ph_nl::C],
        'Q' => vec![ph_nl::K, ph_nl::W],
        _ => Vec::new(),
    }
}

/// The phones of a word by the rules alone (no lexicon). Empty when the word has no vowel.
pub(crate) fn rules_phones(word: &str) -> Vec<Phone> {
    let ch: Vec<char> = word.chars().collect();
    let (toks, starts) = tokenize(&ch);
    let n = toks.len();
    let vidx: Vec<usize> = (0..n).filter(|&i| matches!(toks[i], Tk::V(..))).collect();
    let nv = vidx.len();
    if nv == 0 {
        return Vec::new();
    }
    let ostart = onset_starts(&toks, &vidx);
    let sidx = stress_nucleus(word, &toks, &vidx);
    let (ig_k, lijk_k) = suffix_nuclei(word, &toks, &vidx, &starts);
    let prefix = if nv >= 2 { prefix_of(&toks) } else { None };
    // coda tokens: after a vowel, before the onset of the next syllable (or the end)
    let mut coda = vec![false; n];
    let mut coda_n = vec![0usize; nv];
    for k in 0..nv {
        let end = if k + 1 < nv { ostart[k + 1] } else { n };
        for i in (vidx[k] + 1)..end {
            coda[i] = true;
        }
        coda_n[k] = end - (vidx[k] + 1);
    }
    let mut out: Vec<Phone> = Vec::new();
    let mut k_of = vec![usize::MAX; n];
    for (k, &i) in vidx.iter().enumerate() {
        k_of[i] = k;
    }
    for i in 0..n {
        if i == ostart[sidx] {
            out.push(ph_nl::STRESS);
        }
        match toks[i] {
            Tk::V(vk, forced) => {
                let k = k_of[i];
                let ctx = VCtx {
                    stressed: k == sidx,
                    forced,
                    closed: coda_n[k] > 0,
                    coda_n: coda_n[k],
                    last_syll: k + 1 == nv,
                    pretonic: k < sidx,
                    prefix_vowel: if k == 0 { prefix.flatten() } else { None },
                    ig: ig_k == Some(k) && k >= 1 && k != sidx,
                    lijk: lijk_k == Some(k) && k >= 1 && k != sidx,
                };
                out.push(vowel_phone(vk, &ctx));
            }
            Tk::C(_) => out.extend(cons_phones(&toks, i, coda[i], nv)),
        }
    }
    // identical consonant phones in a row are one (wordt: d devoiced to t, then t)
    let mut res: Vec<Phone> = Vec::with_capacity(out.len());
    for p in out {
        if let Some(&last) = res.last() {
            if last == p && !is_vowel_phone(p) && p != ph_nl::STRESS {
                continue;
            }
        }
        res.push(p);
    }
    res
}

/// The phones of one word (lowercase, no hyphen): the lexicon, then the rules.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = nl_lex::lookup(word) {
        return p.to_vec();
    }
    rules_phones(word)
}
