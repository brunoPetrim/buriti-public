//! The rules of the Spanish (Spain, Castilian) grapheme-to-phoneme conversion, one word at a time.
//!
//! Pipeline: lexicon of exceptions first (`es_lex`); else `-mente` adverbs; else `rules_phones`:
//! `tokenize` (letters to vowel and consonant tokens, with the digraphs ch, ll, rr, qu, gu), `nuclei`
//! (diphthongs, triphthongs and hiatus), `roles` (glide, peak, off-glide), `syllable_starts`,
//! `stress_syllable` (written accent, then the ending of the word) and the phone of each token with its
//! context (`cons_phones`).
//!
//! HAND-WRITTEN from the author's knowledge of Castilian Spanish: no dictionary and no espeak-ng
//! data or rules. The target is what espeak-ng writes for `es` as far as the author remembers it, so a
//! few choices are guesses (marked UNSURE in the comments and listed in NOTES.md): the voicing of s
//! before a voiced consonant, ll as a lateral, the allophones b d g only inside the word, the stress
//! mark placement of the monosyllabic function words (the lexicon) and the diphthong symbols.
//!
//! Spirants (as espeak writes them): b/v is `b` at the start of a word and after m or n, else `β`;
//! d is `d` at the start, after l, n and m, else `ð`; g (hard) is `g` at the start and after n, else `ɣ`.
//! Seseo is NOT used: c before e or i and z are `θ`.

#![allow(dead_code)]

use super::es_lex;
use super::Phone;

/// A plant of the tests (`BURITI_PLANT_A41_ES=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_es(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_ES").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_es(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the Spanish front end (IPA).
pub mod ph_es {
    use super::Phone;
    pub const A: Phone = "a";
    pub const E: Phone = "e";
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const U: Phone = "u";
    /// on-glides (hielo, huevo)
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    /// off-glides (aire, auto): the second element of a falling diphthong
    pub const OFF_I: Phone = "\u{026A}"; // ɪ
    pub const OFF_U: Phone = "\u{028A}"; // ʊ
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const BETA: Phone = "\u{03B2}"; // β
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const ETH: Phone = "\u{00F0}"; // ð
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ
    pub const GAMMA: Phone = "\u{0263}"; // ɣ
    pub const F: Phone = "f";
    pub const THETA: Phone = "\u{03B8}"; // θ
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const X: Phone = "x";
    pub const TCH: Phone = "t\u{0283}"; // tʃ
    pub const YJ: Phone = "\u{029D}"; // ʝ (y, hi- is a glide)
    pub const LL: Phone = "\u{028E}"; // ʎ
    pub const NY: Phone = "\u{0272}"; // ɲ
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const L: Phone = "l";
    pub const TAP: Phone = "\u{027E}"; // ɾ
    pub const TRILL: Phone = "r";
    /// stress marks: they stand right before the ONSET of the syllable (`es_symbols` moves them)
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const STRESS2: Phone = "\u{02CC}"; // ˌ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
const ES_ASCII: &[(&str, Phone)] = &[
    ("a", ph_es::A),
    ("e", ph_es::E),
    ("i", ph_es::I),
    ("o", ph_es::O),
    ("u", ph_es::U),
    ("j", ph_es::J),
    ("w", ph_es::W),
    ("I", ph_es::OFF_I),
    ("U", ph_es::OFF_U),
    ("p", ph_es::P),
    ("b", ph_es::B),
    ("B", ph_es::BETA),
    ("t", ph_es::T),
    ("d", ph_es::D),
    ("D", ph_es::ETH),
    ("k", ph_es::K),
    ("g", ph_es::G),
    ("G", ph_es::GAMMA),
    ("f", ph_es::F),
    ("T", ph_es::THETA),
    ("s", ph_es::S),
    ("z", ph_es::Z),
    ("x", ph_es::X),
    ("tS", ph_es::TCH),
    ("Y", ph_es::YJ),
    ("L", ph_es::LL),
    ("J", ph_es::NY),
    ("m", ph_es::M),
    ("n", ph_es::N),
    ("N", ph_es::NG),
    ("l", ph_es::L),
    ("r", ph_es::TAP),
    ("R", ph_es::TRILL),
    ("'", ph_es::STRESS),
    (",", ph_es::STRESS2),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub(crate) fn from_ascii_es(name: &str) -> Option<Phone> {
    ES_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub(crate) fn ascii_name_es(p: Phone) -> &'static str {
    ES_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub(crate) fn ascii_string_es(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_es(p)).collect::<Vec<_>>().join(" ")
}

/// The name of a letter as a spoken word (`None` for a character that is not a letter of the alphabet).
/// A name with a space (`uve doble`) is two words.
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' | 'á' => "a",
        'b' => "be",
        'c' | 'ç' => "ce",
        'd' => "de",
        'e' | 'é' => "e",
        'f' => "efe",
        'g' => "ge",
        'h' => "hache",
        'i' | 'í' => "i",
        'j' => "jota",
        'k' => "ka",
        'l' => "ele",
        'm' => "eme",
        'n' => "ene",
        'ñ' => "eñe",
        'o' | 'ó' => "o",
        'p' => "pe",
        'q' => "cu",
        'r' => "erre",
        's' => "ese",
        't' => "te",
        'u' | 'ú' | 'ü' => "u",
        'v' => "uve",
        'w' => "uve doble",
        'x' => "equis",
        'y' => "i griega",
        'z' => "zeta",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------- tokens

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VClass {
    Strong,
    Weak,
    /// i or u with a written accent: never part of a diphthong
    Accented,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cg {
    B,
    V,
    C,
    Ch,
    D,
    F,
    G,
    /// the g of gue, gui (the u is silent): always hard
    GHard,
    H,
    J,
    K,
    L,
    Ll,
    M,
    N,
    Ny,
    P,
    Q,
    R,
    Rr,
    S,
    T,
    W,
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tk {
    /// (base vowel, class, written accent)
    V(char, VClass, bool),
    C(Cg),
}

fn tokenize(word: &str) -> Vec<Tk> {
    let ch: Vec<char> = word.chars().collect();
    let n = ch.len();
    let mut out: Vec<Tk> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        let nx = if i + 1 < n { Some(ch[i + 1]) } else { None };
        match c {
            'a' | 'e' | 'o' => out.push(Tk::V(c, VClass::Strong, false)),
            'á' => out.push(Tk::V('a', VClass::Strong, true)),
            'é' => out.push(Tk::V('e', VClass::Strong, true)),
            'ó' => out.push(Tk::V('o', VClass::Strong, true)),
            'í' => out.push(Tk::V('i', VClass::Accented, true)),
            'ú' => out.push(Tk::V('u', VClass::Accented, true)),
            'i' | 'u' => out.push(Tk::V(c, VClass::Weak, false)),
            'ü' => out.push(Tk::V('u', VClass::Weak, false)),
            // y: a vowel at the end of the word (muy, hoy, y), else the consonant of yo, ayer
            'y' => {
                if i + 1 == n {
                    out.push(Tk::V('i', VClass::Weak, false));
                } else {
                    out.push(Tk::C(Cg::Y));
                }
            }
            'b' => out.push(Tk::C(Cg::B)),
            'v' => out.push(Tk::C(Cg::V)),
            'c' => {
                if nx == Some('h') {
                    out.push(Tk::C(Cg::Ch));
                    i += 1;
                } else {
                    out.push(Tk::C(Cg::C));
                }
            }
            'ç' => out.push(Tk::C(Cg::S)),
            'd' => out.push(Tk::C(Cg::D)),
            'f' => out.push(Tk::C(Cg::F)),
            'g' => {
                let after = if i + 2 < n { Some(ch[i + 2]) } else { None };
                if nx == Some('u') && matches!(after, Some('e') | Some('i') | Some('é') | Some('í')) {
                    out.push(Tk::C(Cg::GHard));
                    i += 1;
                } else {
                    out.push(Tk::C(Cg::G));
                }
            }
            'h' => out.push(Tk::C(Cg::H)),
            'j' => out.push(Tk::C(Cg::J)),
            'k' => out.push(Tk::C(Cg::K)),
            'l' => {
                if nx == Some('l') {
                    out.push(Tk::C(Cg::Ll));
                    i += 1;
                } else {
                    out.push(Tk::C(Cg::L));
                }
            }
            'm' => out.push(Tk::C(Cg::M)),
            'n' => out.push(Tk::C(Cg::N)),
            'ñ' => out.push(Tk::C(Cg::Ny)),
            'p' => out.push(Tk::C(Cg::P)),
            'q' => {
                out.push(Tk::C(Cg::Q));
                if nx == Some('u') {
                    i += 1;
                }
            }
            'r' => {
                if nx == Some('r') {
                    out.push(Tk::C(Cg::Rr));
                    i += 1;
                } else {
                    out.push(Tk::C(Cg::R));
                }
            }
            's' => out.push(Tk::C(Cg::S)),
            't' => out.push(Tk::C(Cg::T)),
            'w' => out.push(Tk::C(Cg::W)),
            'x' => out.push(Tk::C(Cg::X)),
            'z' => out.push(Tk::C(Cg::Z)),
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------------------------- syllables

/// May two adjacent vowel tokens share a nucleus (diphthong, triphthong)?
fn compat(a: Tk, b: Tk) -> bool {
    if plant_es(8) {
        return false;
    }
    match (a, b) {
        (Tk::V(ab, ac, _), Tk::V(bb, bc, _)) => {
            // an accented i or u is a hiatus with a strong vowel (país, reír, baúl) but a diphthong with
            // the other weak vowel (veintiún, cuídate, construí): the accent only marks the stress there
            let a_strong = ac == VClass::Strong;
            let b_strong = bc == VClass::Strong;
            if (a_strong && b_strong) || (ac == VClass::Accented && (b_strong || bc == VClass::Accented)) || (bc == VClass::Accented && a_strong) {
                false
            } else if ac != VClass::Strong && bc != VClass::Strong {
                ab != bb
            } else {
                true
            }
        }
        _ => false,
    }
}

/// The nuclei as token ranges (start, end exclusive): one per syllable.
fn nuclei(toks: &[Tk]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if let Tk::V(_, c0, _) = toks[i] {
            let start = i;
            let mut strong = if c0 == VClass::Strong || c0 == VClass::Accented { 1 } else { 0 };
            let mut j = i + 1;
            while j < toks.len() && j - start < 3 && compat(toks[j - 1], toks[j]) {
                let is_strong = matches!(toks[j], Tk::V(_, VClass::Strong, _) | Tk::V(_, VClass::Accented, _));
                if is_strong && strong >= 1 {
                    break;
                }
                if is_strong {
                    strong += 1;
                }
                j += 1;
            }
            out.push((start, j));
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Cons,
    On,
    Peak,
    Off,
}

fn roles(toks: &[Tk], nuc: &[(usize, usize)]) -> Vec<Role> {
    let mut r = vec![Role::Cons; toks.len()];
    for &(s, e) in nuc {
        let mut peak = e - 1;
        for k in s..e {
            if let Tk::V(_, c, _) = toks[k] {
                if c != VClass::Weak {
                    peak = k;
                    break;
                }
            }
        }
        for k in s..e {
            r[k] = if k < peak {
                Role::On
            } else if k == peak {
                Role::Peak
            } else {
                Role::Off
            };
        }
    }
    r
}

/// Can `a` + `b` begin a syllable (pl, br, tr ...)? tl and dl split (at-las).
fn onset_cluster(a: Tk, b: Tk) -> bool {
    let first = matches!(
        a,
        Tk::C(Cg::B) | Tk::C(Cg::C) | Tk::C(Cg::D) | Tk::C(Cg::F) | Tk::C(Cg::G) | Tk::C(Cg::GHard) | Tk::C(Cg::K) | Tk::C(Cg::P) | Tk::C(Cg::T)
    );
    match b {
        Tk::C(Cg::R) => first,
        Tk::C(Cg::L) => first && !matches!(a, Tk::C(Cg::T) | Tk::C(Cg::D)),
        _ => false,
    }
}

/// The token index where each syllable starts (its onset).
fn syllable_starts(toks: &[Tk], nuc: &[(usize, usize)]) -> Vec<usize> {
    let mut v: Vec<usize> = vec![0];
    for k in 1..nuc.len() {
        let e = nuc[k].0;
        let s = nuc[k - 1].1;
        let m = e - s;
        let start = if m == 0 {
            e
        } else if m == 1 {
            s
        } else if onset_cluster(toks[e - 2], toks[e - 1]) {
            e - 2
        } else {
            e - 1
        };
        v.push(start);
    }
    v
}

/// Which syllable carries the stress: the first written accent, else the ending of the word.
fn stress_syllable(last_is_y: bool, toks: &[Tk], nuc: &[(usize, usize)]) -> usize {
    let n = nuc.len();
    for (k, &(s, e)) in nuc.iter().enumerate() {
        for t in s..e {
            if let Tk::V(_, _, true) = toks[t] {
                return k;
            }
        }
    }
    if n == 1 {
        return 0;
    }
    let penult = match toks[toks.len() - 1] {
        Tk::V(..) => !last_is_y,
        Tk::C(Cg::N) | Tk::C(Cg::S) => true,
        _ => false,
    };
    if plant_es(7) {
        return if penult { n - 1 } else { n - 2 };
    }
    if penult {
        n - 2
    } else {
        n - 1
    }
}

// ---------------------------------------------------------------------------------------------- phones

fn prev_idx(toks: &[Tk], i: usize) -> Option<usize> {
    let mut k = i;
    while k > 0 {
        k -= 1;
        if toks[k] != Tk::C(Cg::H) {
            return Some(k);
        }
    }
    None
}

fn next_idx(toks: &[Tk], i: usize) -> Option<usize> {
    let mut k = i + 1;
    while k < toks.len() {
        if toks[k] != Tk::C(Cg::H) {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn is_front_vowel(t: Option<Tk>) -> bool {
    matches!(t, Some(Tk::V('e', _, _)) | Some(Tk::V('i', _, _)))
}

fn tok_at(toks: &[Tk], k: Option<usize>) -> Option<Tk> {
    k.map(|x| toks[x])
}

/// Is the g token at `j` soft (before e or i), as in gente?
fn g_soft(toks: &[Tk], j: usize) -> bool {
    toks[j] == Tk::C(Cg::G) && is_front_vowel(tok_at(toks, next_idx(toks, j)))
}

/// Is the c token at `j` soft (before e or i), as in cena?
fn c_soft(toks: &[Tk], j: usize) -> bool {
    toks[j] == Tk::C(Cg::C) && is_front_vowel(tok_at(toks, next_idx(toks, j)))
}

fn cons_phones(toks: &[Tk], i: usize, cg: Cg) -> Vec<Phone> {
    let pi = prev_idx(toks, i);
    let ni = next_idx(toks, i);
    let prev = tok_at(toks, pi);
    let next = tok_at(toks, ni);
    let at_start = prev.is_none();
    let after_nasal = matches!(prev, Some(Tk::C(Cg::M)) | Some(Tk::C(Cg::N)));
    match cg {
        Cg::B | Cg::V => {
            if at_start || after_nasal || plant_es(3) {
                vec![ph_es::B]
            } else {
                vec![ph_es::BETA]
            }
        }
        Cg::D => {
            if at_start || after_nasal || matches!(prev, Some(Tk::C(Cg::L))) || plant_es(4) {
                vec![ph_es::D]
            } else {
                vec![ph_es::ETH]
            }
        }
        Cg::G | Cg::GHard => {
            let soft = cg == Cg::G && is_front_vowel(next);
            if soft && !plant_es(5) {
                vec![ph_es::X]
            } else if at_start || after_nasal {
                vec![ph_es::G]
            } else {
                vec![ph_es::GAMMA]
            }
        }
        Cg::C => {
            if is_front_vowel(next) {
                vec![if plant_es(1) { ph_es::S } else { ph_es::THETA }]
            } else {
                vec![ph_es::K]
            }
        }
        Cg::Ch => vec![ph_es::TCH],
        Cg::F => vec![ph_es::F],
        Cg::H => Vec::new(),
        Cg::J => vec![ph_es::X],
        Cg::K | Cg::Q => vec![ph_es::K],
        Cg::L => vec![ph_es::L],
        Cg::Ll => vec![if plant_es(6) { ph_es::YJ } else { ph_es::LL }],
        Cg::M => vec![ph_es::M],
        Cg::N => {
            let velar = match (next, ni) {
                (Some(Tk::C(Cg::K)), _) | (Some(Tk::C(Cg::Q)), _) | (Some(Tk::C(Cg::J)), _) | (Some(Tk::C(Cg::G)), _) | (Some(Tk::C(Cg::GHard)), _) => true,
                (Some(Tk::C(Cg::C)), Some(j)) => !c_soft(toks, j),
                _ => false,
            };
            let labial = matches!(next, Some(Tk::C(Cg::B)) | Some(Tk::C(Cg::V)) | Some(Tk::C(Cg::P)));
            if velar && !plant_es(10) {
                vec![ph_es::NG]
            } else if labial {
                vec![ph_es::M]
            } else {
                vec![ph_es::N]
            }
        }
        Cg::Ny => vec![ph_es::NY],
        Cg::P => vec![ph_es::P],
        Cg::R => {
            let trill = at_start || matches!(prev, Some(Tk::C(Cg::N)) | Some(Tk::C(Cg::L)) | Some(Tk::C(Cg::S)));
            if trill && !plant_es(12) {
                vec![ph_es::TRILL]
            } else {
                vec![ph_es::TAP]
            }
        }
        Cg::Rr => vec![ph_es::TRILL],
        Cg::S => {
            // UNSURE: s before a voiced consonant inside the word is z (mismo, desde, isla)
            let voiced = match (next, ni) {
                (Some(Tk::C(Cg::B)), _)
                | (Some(Tk::C(Cg::V)), _)
                | (Some(Tk::C(Cg::D)), _)
                | (Some(Tk::C(Cg::GHard)), _)
                | (Some(Tk::C(Cg::L)), _)
                | (Some(Tk::C(Cg::M)), _)
                | (Some(Tk::C(Cg::N)), _)
                | (Some(Tk::C(Cg::R)), _)
                | (Some(Tk::C(Cg::Rr)), _)
                | (Some(Tk::C(Cg::Y)), _)
                | (Some(Tk::C(Cg::Ll)), _)
                | (Some(Tk::C(Cg::Ny)), _) => true,
                (Some(Tk::C(Cg::G)), Some(j)) => !g_soft(toks, j),
                _ => false,
            };
            if voiced && !plant_es(11) {
                vec![ph_es::Z]
            } else {
                vec![ph_es::S]
            }
        }
        Cg::T => vec![ph_es::T],
        Cg::W => vec![ph_es::W],
        Cg::X => {
            if at_start && !plant_es(15) {
                vec![ph_es::S]
            } else {
                vec![ph_es::K, ph_es::S]
            }
        }
        Cg::Y => vec![ph_es::YJ],
        Cg::Z => vec![if plant_es(2) { ph_es::S } else { ph_es::THETA }],
    }
}

fn vowel_phone(base: char, role: Role) -> Phone {
    match role {
        Role::On => {
            if base == 'i' {
                ph_es::J
            } else {
                ph_es::W
            }
        }
        Role::Off => {
            if base == 'i' {
                ph_es::OFF_I
            } else {
                ph_es::OFF_U
            }
        }
        _ => match base {
            'a' => ph_es::A,
            'e' => ph_es::E,
            'i' => ph_es::I,
            'o' => ph_es::O,
            _ => ph_es::U,
        },
    }
}

/// The phones of a word by the rules alone (no lexicon). Empty when the word has no vowel.
pub(crate) fn rules_phones(word: &str) -> Vec<Phone> {
    let toks = tokenize(word);
    let nuc = nuclei(&toks);
    if nuc.is_empty() {
        return Vec::new();
    }
    let rl = roles(&toks, &nuc);
    let starts = syllable_starts(&toks, &nuc);
    let last_is_y = word.chars().last() == Some('y');
    let sidx = stress_syllable(last_is_y, &toks, &nuc);
    let stress_tok = starts[sidx.min(starts.len() - 1)];
    let mut out: Vec<Phone> = Vec::new();
    for i in 0..toks.len() {
        if i == stress_tok {
            out.push(ph_es::STRESS);
        }
        match toks[i] {
            Tk::V(b, _, _) => out.push(vowel_phone(b, rl[i])),
            Tk::C(cg) => out.extend(cons_phones(&toks, i, cg)),
        }
    }
    out
}

fn has_accent(s: &str) -> bool {
    s.chars().any(|c| matches!(c, 'á' | 'é' | 'í' | 'ó' | 'ú'))
}

/// The phones of one word (lowercase, no hyphen): the lexicon, then `-mente` adverbs, then the rules.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = es_lex::lookup(word) {
        return p.to_vec();
    }
    let count = word.chars().count();
    if count > 7 && word.ends_with("mente") {
        // adverbs in -mente carry the stress of the suffix; a written accent of the base is kept as secondary
        let base: String = word.chars().take(count - 5).collect();
        let keep = has_accent(&base);
        let mut out: Vec<Phone> = Vec::new();
        for p in rules_phones(&base) {
            if p == ph_es::STRESS {
                if keep {
                    out.push(ph_es::STRESS2);
                }
            } else {
                out.push(p);
            }
        }
        out.extend(rules_phones("mente"));
        return out;
    }
    rules_phones(word)
}
