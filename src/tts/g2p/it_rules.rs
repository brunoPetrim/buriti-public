//! The rules of the Italian grapheme-to-phoneme conversion (one word at a time).
//!
//! Pipeline: lexicon of exceptions first (a RESPELLING of the word, see `it_lex.rs`); else
//! `parse` (letters to units: vowels and consonants, with the digraphs gl, gn, sc, ch, gh, qu, gu,
//! the soft and hard c and g, the silent i of ci gi sci, the doubled consonants, the voicing of s
//! and the two sounds of z), `assign_roles` (nucleus, rising glide or falling glide of the weak
//! vowels i and u), `stress_pos` (written accent, then suffix rules, then the penultimate syllable),
//! `render` (vowel quality, length of the stressed vowel in an open syllable, ng assimilation).
//!
//! Output conventions (written from the author's knowledge of Italian, the models were trained on
//! espeak-ng): a double consonant is the consonant + `ph::LONG`; the stress mark stands right
//! BEFORE the stressed vowel; a stressed vowel of an open syllable that is not the last one gets
//! `ph::LONG` after it; `sh`, `gn`, `gli` and a `z` between vowels are long between vowels; `s`
//! between vowels is voiced; `n` before k or g is the velar nasal.
//!
//! HAND-WRITTEN: no dictionary, no espeak-ng rule data. The open or closed e and o are the weak
//! point (the spelling does not say it): a lexicon of the commonest words and a few suffix rules.

use super::it::ph_it as ph;
use super::it_lex;
use super::{plant, Phone};

const A_GR: char = '\u{e0}';
const E_GR: char = '\u{e8}';
const E_AC: char = '\u{e9}';
const I_GR: char = '\u{ec}';
const O_GR: char = '\u{f2}';
const O_AC: char = '\u{f3}';
const U_GR: char = '\u{f9}';

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Acc {
    No,
    Grave,
    Acute,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Nucleus,
    OnGlide,
    OffGlide,
    Other,
}

#[derive(Clone, Debug)]
struct Unit {
    vowel: bool,
    /// the vowel letter (a e i o u) or the first letter of a consonant
    letter: char,
    acc: Acc,
    /// a vowel written in capitals in a respelling (I, U): always a nucleus
    forced: bool,
    /// a glide decided by the parser (qu, gu)
    fixed_glide: bool,
    phs: Vec<Phone>,
    long: bool,
    role: Role,
    /// index of the letter in the character list
    pos: usize,
}

impl Unit {
    fn vowel(letter: char, acc: Acc, forced: bool, pos: usize) -> Unit {
        Unit { vowel: true, letter, acc, forced, fixed_glide: false, phs: Vec::new(), long: false, role: Role::Other, pos }
    }
    fn glide(p: Phone, letter: char, pos: usize) -> Unit {
        Unit { vowel: true, letter, acc: Acc::No, forced: false, fixed_glide: true, phs: vec![p], long: false, role: Role::OnGlide, pos }
    }
    fn cons(phs: &[Phone], long: bool, letter: char, pos: usize) -> Unit {
        Unit { vowel: false, letter, acc: Acc::No, forced: false, fixed_glide: false, phs: phs.to_vec(), long, role: Role::Other, pos }
    }
}

/// (base letter, accent, forced) of a vowel character.
fn vowel_info(c: char) -> Option<(char, Acc, bool)> {
    Some(match c {
        'a' => ('a', Acc::No, false),
        'e' => ('e', Acc::No, false),
        'i' | 'y' => ('i', Acc::No, false),
        'o' => ('o', Acc::No, false),
        'u' => ('u', Acc::No, false),
        A_GR | '\u{e1}' | '\u{e2}' => ('a', Acc::Grave, false),
        E_GR | '\u{ea}' => ('e', Acc::Grave, false),
        E_AC => ('e', Acc::Acute, false),
        I_GR | '\u{ed}' | '\u{ee}' => ('i', Acc::Grave, false),
        O_GR | '\u{f4}' => ('o', Acc::Grave, false),
        O_AC => ('o', Acc::Acute, false),
        U_GR | '\u{fa}' | '\u{fb}' => ('u', Acc::Grave, false),
        'I' => ('i', Acc::No, true),
        'U' => ('u', Acc::No, true),
        _ => return None,
    })
}

fn is_vowel(c: char) -> bool {
    vowel_info(c).is_some()
}

/// e or i (any accent): the letters that soften c and g.
fn is_front(c: char) -> bool {
    matches!(vowel_info(c), Some(('e', _, _)) | Some(('i', _, _)))
}

fn at(w: &[char], i: usize) -> char {
    if i < w.len() {
        w[i]
    } else {
        '\0'
    }
}

fn simple(c: char) -> Option<Phone> {
    Some(match c {
        'b' => ph::B,
        'd' => ph::D,
        'f' => ph::F,
        'k' => ph::K,
        'l' => ph::L,
        'm' => ph::M,
        'n' => ph::N,
        'p' => ph::P,
        'r' => ph::R,
        't' => ph::T,
        'v' => ph::V,
        'w' => ph::W,
        _ => return None,
    })
}

/// Letters to units.
fn parse(w: &[char], dz: bool) -> Vec<Unit> {
    let mut out: Vec<Unit> = Vec::new();
    let n = w.len();
    let mut i = 0;
    let mut pending_long = false;
    while i < n {
        let c = w[i];
        if let Some((l, acc, forced)) = vowel_info(c) {
            out.push(Unit::vowel(l, acc, forced, i));
            i += 1;
            continue;
        }
        let prev_vowel = out.last().map_or(false, |u| u.vowel);
        match c {
            'h' => {
                i += 1;
            }
            'C' => {
                out.push(Unit::cons(&[ph::TSH], false, 'c', i));
                i += 1;
            }
            'G' => {
                out.push(Unit::cons(&[ph::DJ], false, 'g', i));
                i += 1;
            }
            'S' => {
                let dbl = at(w, i + 1) == 'S';
                out.push(Unit::cons(&[ph::S], dbl, 's', i));
                i += if dbl { 2 } else { 1 };
            }
            'c' => {
                if at(w, i + 1) == 'q' {
                    pending_long = true;
                    i += 1;
                    continue;
                }
                let dbl = at(w, i + 1) == 'c';
                let j = if dbl { i + 2 } else { i + 1 };
                let nx = at(w, j);
                if nx == 'h' {
                    out.push(Unit::cons(&[ph::K], dbl, 'c', i));
                    i = j + 1;
                } else if is_front(nx) {
                    out.push(Unit::cons(&[ph::TSH], dbl, 'c', i));
                    // the i of ci + a, e, o, u only softens the c
                    if nx == 'i' && is_vowel(at(w, j + 1)) && !plant(108) {
                        i = j + 1;
                    } else {
                        i = j;
                    }
                } else {
                    out.push(Unit::cons(&[ph::K], dbl, 'c', i));
                    i = j;
                }
            }
            'g' => {
                let dbl = at(w, i + 1) == 'g';
                let j = if dbl { i + 2 } else { i + 1 };
                let nx = at(w, j);
                if nx == 'h' {
                    out.push(Unit::cons(&[ph::G], dbl, 'g', i));
                    i = j + 1;
                } else if is_front(nx) {
                    out.push(Unit::cons(&[ph::DJ], dbl, 'g', i));
                    if nx == 'i' && is_vowel(at(w, j + 1)) && !plant(108) {
                        i = j + 1;
                    } else {
                        i = j;
                    }
                } else if !dbl && nx == 'l' && at(w, j + 1) == 'i' {
                    // gli: the i is silent before a vowel (figlio), a vowel of its own before a consonant (gli)
                    out.push(Unit::cons(&[ph::LH], prev_vowel, 'g', i));
                    if is_vowel(at(w, j + 2)) {
                        i = j + 2;
                    } else {
                        i = j + 1;
                    }
                } else if !dbl && nx == 'n' {
                    out.push(Unit::cons(&[ph::NH], prev_vowel, 'g', i));
                    i = j + 1;
                } else if !dbl && nx == 'u' && is_vowel(at(w, j + 1)) && vowel_info(at(w, j + 1)).map_or(false, |v| v.0 != 'u') {
                    // gu + vowel: the u is a glide (guerra, lingua)
                    out.push(Unit::cons(&[ph::G], false, 'g', i));
                    out.push(Unit::glide(ph::W, 'u', j));
                    i = j + 1;
                } else {
                    out.push(Unit::cons(&[ph::G], dbl, 'g', i));
                    i = j;
                }
            }
            'q' => {
                let dbl = at(w, i + 1) == 'q';
                let j = if dbl { i + 2 } else { i + 1 };
                out.push(Unit::cons(&[ph::K], dbl || pending_long, 'q', i));
                pending_long = false;
                if at(w, j) == 'u' && is_vowel(at(w, j + 1)) {
                    out.push(Unit::glide(ph::W, 'u', j));
                    i = j + 1;
                } else {
                    i = j;
                }
            }
            's' => {
                let nx = at(w, i + 1);
                if nx == 'c' && is_front(at(w, i + 2)) {
                    // sc before e, i: one long sound between vowels
                    out.push(Unit::cons(&[ph::SH], prev_vowel, 's', i));
                    let t = at(w, i + 2);
                    if t == 'i' && is_vowel(at(w, i + 3)) {
                        i += 3;
                    } else {
                        i += 2;
                    }
                } else if nx == 'c' && at(w, i + 2) == 'h' {
                    out.push(Unit::cons(&[ph::S], false, 's', i));
                    out.push(Unit::cons(&[ph::K], false, 'c', i + 1));
                    i += 3;
                } else if nx == 's' {
                    out.push(Unit::cons(&[ph::S], true, 's', i));
                    i += 2;
                } else {
                    let voiced = (prev_vowel && is_vowel(nx)) || matches!(nx, 'b' | 'd' | 'g' | 'l' | 'm' | 'n' | 'r' | 'v');
                    let voiced = if plant(105) { false } else { voiced };
                    out.push(Unit::cons(&[if voiced { ph::Z } else { ph::S }], false, 's', i));
                    i += 1;
                }
            }
            'z' | 'Z' => {
                let dbl = at(w, i + 1) == c;
                let j = if dbl { i + 2 } else { i + 1 };
                let p = if c == 'Z' || dz { ph::DZ } else { ph::TS };
                let long = dbl || (prev_vowel && is_vowel(at(w, j)));
                out.push(Unit::cons(&[p], long, 'z', i));
                i = j;
            }
            'x' => {
                out.push(Unit::cons(&[ph::K, ph::S], false, 'x', i));
                i += 1;
            }
            'j' => {
                out.push(Unit::cons(&[ph::DJ], false, 'j', i));
                i += 1;
            }
            _ => {
                if let Some(p) = simple(c) {
                    let dbl = at(w, i + 1) == c;
                    out.push(Unit::cons(&[p], dbl, c, i));
                    i += if dbl { 2 } else { 1 };
                } else {
                    // the separator |, an apostrophe, a digit or an unknown letter: nothing is said
                    i += 1;
                }
            }
        }
    }
    out
}

fn is_strong(u: &Unit) -> bool {
    u.forced || u.acc != Acc::No || matches!(u.letter, 'a' | 'e' | 'o')
}

/// Which vowels are syllable nuclei and which are the glides of a diphthong.
fn assign_roles(units: &mut [Unit]) {
    let n = units.len();
    let mut i = 0;
    while i < n {
        if !units[i].vowel {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && units[i].vowel {
            i += 1;
        }
        let end = i;
        for p in start..end {
            if units[p].fixed_glide {
                units[p].role = Role::OnGlide;
                continue;
            }
            if is_strong(&units[p]) {
                units[p].role = Role::Nucleus;
                continue;
            }
            // a weak i or u
            let next_exists = p + 1 < end;
            let next_strong = next_exists && !units[p + 1].fixed_glide && is_strong(&units[p + 1]);
            let prev_strong = p > start && units[p - 1].role == Role::Nucleus && is_strong(&units[p - 1]);
            units[p].role = if next_strong {
                Role::OnGlide
            } else if prev_strong {
                Role::OffGlide
            } else if next_exists {
                Role::OnGlide
            } else {
                Role::Nucleus
            };
        }
    }
}

/// Endings whose stress is on the antepenultimate syllable.
const ANTE_SUFFIXES: &[&str] = &[
    "issimo", "issima", "issimi", "issime", "evole", "evoli", "abile", "abili", "ibile", "ibili", "ologo", "ologa", "ologi", "ologhe", "agine", "igine", "ugine",
    "agini", "igini", "undici", "dodici", "tredici", "ordici", "quindici", "sedici", "esimo", "esima", "esimi", "esime",
];

/// Words in -ico, -ica, -ici, -iche with the stress on the penultimate syllable.
const PAROX_ICO: &[&str] = &[
    "amico", "amica", "amici", "amiche", "antico", "antica", "antichi", "antiche", "nemico", "nemica", "nemici", "nemiche", "mendico", "pudico", "ortica", "ortiche",
    "formica", "formiche", "fatica", "fatiche", "federico", "enrico",
];

/// Stems of the second-conjugation verbs whose infinitive is stressed on the antepenultimate
/// syllable (prendere, scrivere, mettere).
const ERE_STEMS: &[&str] = &[
    "prend", "scriv", "mett", "chiud", "legg", "viv", "corr", "rispond", "perd", "spend", "decid", "accend", "nascond", "divid", "romp", "vinc", "cresc", "conosc", "ping",
    "sping", "vend", "scend", "rend", "tend", "mord", "rid", "chied", "ess", "cuoc", "pung", "giung", "strugg", "pend", "fond",
];

/// Endings with a stressed i that forms a hiatus with the next vowel (farmacia, pizzeria).
const HIATUS_I: &[&str] = &[
    "eria", "erie", "logia", "logie", "grafia", "grafie", "nomia", "nomie", "fonia", "fonie", "sofia", "scopia", "patia", "filia", "mania", "manie", "energia", "allergia",
    "malattia", "malattie", "poesia", "poesie", "fantasia", "fantasie", "compagnia", "compagnie", "farmacia", "farmacie", "bugia", "bugie", "magia", "magie", "follia",
    "follie", "melodia", "melodie", "armonia", "armonie", "ironia", "ironie", "nostalgia", "teoria", "teorie", "pazzia", "pazzie", "crazia", "cracia",
    "fobia", "fobie", "cortesia", "cortesie", "alchimia",
];

/// Stems that make every z of the word the voiced affricate dz.
const DZ_STEMS: &[&str] = &[
    "zero", "zon", "zain", "zanzar", "zebr", "zeta", "zucc", "zolf", "zodiac", "zoo", "zombi", "mezz", "azzurr", "pranz", "romanz", "bronz", "orz",
    "zefir", "zigzag", "zinco", "zibib", "zaffer",
];

const DZ_ENDINGS: &[&str] = &["izzare", "izzato", "izzata", "izzati", "izzate", "izzazione", "izzazioni", "izzante", "izzando"];

fn dz_word(plain: &str) -> bool {
    if DZ_STEMS.iter().any(|s| plain.starts_with(s)) {
        // "zucchero" is dz, but "zuppa", "zio", "zia", "zie" are not: the stems above are the full list
        return true;
    }
    DZ_ENDINGS.iter().any(|e| plain.ends_with(e) && plain.len() > e.len() + 1)
}

/// The word with the accent letters taken to the base letters (for the suffix tables).
fn plain_string(w: &[char]) -> String {
    w.iter()
        .map(|&c| match vowel_info(c) {
            Some((l, _, _)) => l,
            None => c.to_ascii_lowercase(),
        })
        .collect()
}

/// A stressed i of a hiatus that the spelling does not show: the i gets the grave accent.
fn mark_hiatus(chars: &mut [char], plain: &str) {
    let n = chars.len();
    if n < 4 {
        return;
    }
    for e in HIATUS_I {
        if plain.ends_with(e) && chars[n - 2] == 'i' && plain.len() > e.len() - 1 {
            chars[n - 2] = I_GR;
            return;
        }
    }
}

/// The index (into `nuclei`) of the stressed syllable.
fn stress_pos(units: &[Unit], nuclei: &[usize], plain: &str) -> Option<usize> {
    let n = nuclei.len();
    if n == 0 {
        return None;
    }
    for (p, &k) in nuclei.iter().enumerate() {
        if units[k].acc != Acc::No {
            return Some(p);
        }
    }
    // ventun, trentun, ...: the stress is on the last syllable
    if plain.ends_with("ntun") {
        return Some(n - 1);
    }
    // a word that ends in a falling diphthong (sei, noi, eroi, assai, ventisei) is stressed on it
    if let Some(last) = units.last() {
        if last.vowel && last.role == Role::OffGlide && n >= 1 {
            let before = units.len().saturating_sub(2);
            if units[before].vowel && units[before].role == Role::Nucleus {
                return Some(n - 1);
            }
        }
    }
    if n >= 3 {
        let mut ante = ANTE_SUFFIXES.iter().any(|s| plain.ends_with(s));
        if !ante && (plain.ends_with("ico") || plain.ends_with("ica") || plain.ends_with("ici") || plain.ends_with("iche")) {
            ante = !PAROX_ICO.iter().any(|e| plain.ends_with(e));
        }
        if !ante && plain.ends_with("ono") && !plain.ends_with("ione") {
            ante = true;
        }
        if !ante && plain.ends_with("ere") {
            ante = ERE_STEMS.iter().any(|s| plain.ends_with(&format!("{}ere", s)));
        }
        if plant(106) {
            ante = false;
        }
        if ante {
            return Some(n - 3);
        }
    }
    if n >= 2 {
        Some(n - 2)
    } else {
        Some(0)
    }
}

/// A consonant whose length is part of the sound between vowels (sc, gn, gli, z), not a written double.
fn inherent_long(u: &Unit) -> bool {
    u.phs.len() == 1 && (u.phs[0] == ph::SH || u.phs[0] == ph::NH || u.phs[0] == ph::LH || u.phs[0] == ph::TS || u.phs[0] == ph::DZ)
}

/// Is the stressed e or o of the unit `k` open (e, o) rather than closed? The spelling does not say.
fn open_quality(units: &[Unit], k: usize, chars: &[char], plain: &str) -> bool {
    let letter = units[k].letter;
    // ie and uo are always open (piede, buono); the o of -ione is closed
    if k > 0 && units[k - 1].vowel && units[k - 1].role == Role::OnGlide && !units[k - 1].fixed_glide {
        if letter == 'o' && (plain.ends_with("ione") || plain.ends_with("ioni")) {
            return false;
        }
        return true;
    }
    // a falling diphthong closes the syllable: sei, lei, noi, poi, eroi
    if units.get(k + 1).map_or(false, |u| u.vowel && u.role == Role::OffGlide) {
        return true;
    }
    if letter == 'o' && (plain.ends_with("nove") || plain.ends_with("ntotto")) {
        return true;
    }
    let start = units[k].pos + 1;
    let tail: String = if start <= chars.len() { chars[start..].iter().collect() } else { String::new() };
    let t = tail.as_str();
    if letter == 'e' {
        if matches!(t, "simo" | "sima" | "simi" | "sime") {
            return true;
        }
        if matches!(t, "re" | "zza" | "zze" | "se" | "si" | "ndo" | "gno" | "gni" | "") {
            return false;
        }
        let first2: String = tail.chars().take(2).collect();
        let f = first2.as_str();
        // a written double consonant (not the inherent length of sc, gn, gli, z), a nasal + consonant, r + consonant ...
        if tail.starts_with("zz") {
            return true;
        }
        if units.get(k + 1).map_or(false, |u| !u.vowel && u.long && !inherent_long(u)) {
            return true;
        }
        return matches!(f, "nt" | "nd" | "mp" | "mb" | "nc" | "ng" | "nz" | "rb" | "rc" | "rd" | "rf" | "rg" | "rl" | "rm" | "rn" | "rp" | "rs" | "rt" | "rv" | "rz" | "lf" | "lt" | "lv" | "lc" | "lp" | "lm" | "sp" | "st" | "ct" | "pt");
    }
    // o
    if matches!(t, "re" | "ne" | "ni" | "so" | "sa" | "si" | "se" | "") {
        return false;
    }
    if let Some(next) = units.get(k + 1) {
        if !next.vowel && next.long {
            let l = next.letter;
            return matches!(l, 'n' | 'p' | 'b' | 'r' | 'd' | 'f' | 'v');
        }
    }
    let first2: String = tail.chars().take(2).collect();
    matches!(first2.as_str(), "rt" | "rp" | "rn" | "rc" | "rd" | "rg" | "rm" | "rz" | "rb" | "rv" | "st" | "sp" | "sc" | "nz" | "mp")
}

/// Is the syllable of the stressed vowel `k` open and not the last one (the vowel is long)?
fn lengthen(units: &[Unit], k: usize) -> bool {
    if plant(109) {
        return false;
    }
    let rest = &units[k + 1..];
    if rest.is_empty() {
        return false;
    }
    let first = &rest[0];
    if first.vowel {
        // a hiatus or a glide that starts the next syllable: open; a falling glide closes the syllable
        return first.role != Role::OffGlide;
    }
    if first.long || first.phs.len() > 1 {
        return false;
    }
    match rest.get(1) {
        None => false,
        Some(second) => {
            if second.vowel {
                return true;
            }
            // a stop or f, v plus l or r: the cluster starts the next syllable (madre, sopra)
            let stop = matches!(first.phs.first().copied(), Some(p) if p == ph::P || p == ph::B || p == ph::T || p == ph::D || p == ph::K || p == ph::G || p == ph::F || p == ph::V);
            let liquid = matches!(second.phs.first().copied(), Some(p) if p == ph::L || p == ph::R);
            stop && liquid && !second.long && rest.get(2).map_or(false, |x| x.vowel)
        }
    }
}

fn vowel_phone(letter: char, acc: Acc, stressed: bool, open: bool) -> Phone {
    match letter {
        'a' => ph::A,
        'i' => ph::I,
        'u' => ph::U,
        'e' => match acc {
            Acc::Grave => ph::E_OPEN,
            Acc::Acute => ph::E,
            Acc::No => {
                if stressed && open {
                    ph::E_OPEN
                } else {
                    ph::E
                }
            }
        },
        _ => match acc {
            Acc::Grave => ph::O_OPEN,
            Acc::Acute => ph::O,
            Acc::No => {
                if stressed && open {
                    ph::O_OPEN
                } else {
                    ph::O
                }
            }
        },
    }
}

fn render(units: &[Unit], chars: &[char], plain: &str, stressless: bool) -> Vec<Phone> {
    let nuclei: Vec<usize> = (0..units.len()).filter(|&k| units[k].vowel && units[k].role == Role::Nucleus).collect();
    let sp = if stressless { None } else { stress_pos(units, &nuclei, plain) };
    let stress_unit = sp.map(|p| nuclei[p]);
    let mut out: Vec<Phone> = Vec::new();
    for (k, u) in units.iter().enumerate() {
        if u.vowel {
            match u.role {
                Role::Nucleus => {
                    let stressed = stress_unit == Some(k);
                    let open = stressed && (u.letter == 'e' || u.letter == 'o') && u.acc == Acc::No && open_quality(units, k, chars, plain);
                    if stressed {
                        out.push(ph::STRESS);
                    }
                    out.push(vowel_phone(u.letter, u.acc, stressed, open));
                    if stressed && lengthen(units, k) {
                        out.push(ph::LONG);
                    }
                }
                Role::OnGlide => {
                    if u.fixed_glide {
                        out.extend(u.phs.iter().copied());
                    } else if u.letter == 'i' {
                        out.push(ph::J);
                    } else {
                        out.push(ph::W);
                    }
                }
                Role::OffGlide => out.push(if u.letter == 'i' { ph::I } else { ph::U }),
                Role::Other => {}
            }
            continue;
        }
        // a consonant
        let next_first = units.get(k + 1).and_then(|x| if x.vowel { None } else { x.phs.first().copied() });
        if u.phs.len() == 1 && u.phs[0] == ph::N && !u.long && (next_first == Some(ph::K) || next_first == Some(ph::G)) && !plant(107) {
            out.push(ph::NG);
        } else {
            out.extend(u.phs.iter().copied());
        }
        if u.long {
            out.push(ph::LONG);
        }
    }
    out
}

/// Phones of ONE piece written as a respelling or as ordinary spelling (no apostrophe, no hyphen).
fn spelling_phones(w: &str, stressless: bool, from_lexicon: bool) -> Vec<Phone> {
    let mut chars: Vec<char> = w.chars().collect();
    if chars.is_empty() || chars.len() > 200 {
        return Vec::new();
    }
    let plain = plain_string(&chars);
    if !stressless && !from_lexicon {
        mark_hiatus(&mut chars, &plain);
    }
    // trentadue, centodue: the u of "due" is a syllable of its own
    let cn = chars.len();
    if !from_lexicon && cn >= 5 && plain.ends_with("due") && chars[cn - 2] == 'u' {
        chars[cn - 2] = 'U';
    }
    let dz = dz_word(&plain);
    let mut units = parse(&chars, dz);
    assign_roles(&mut units);
    render(&units, &chars, &plain, stressless)
}

fn lexicon_phones(w: &str) -> Option<Vec<Phone>> {
    let spec = it_lex::lookup(w)?;
    let (stressless, body) = match spec.strip_prefix('=') {
        Some(rest) => (true, rest),
        None => (false, spec),
    };
    Some(spelling_phones(body, stressless, true))
}

/// The phones of a word (lowercase, letters, apostrophes of elisions allowed). Empty when the
/// word has no letters the rules can read.
pub fn word_phones(word: &str) -> Vec<Phone> {
    if word.contains('\'') {
        let parts: Vec<&str> = word.split('\'').filter(|p| !p.is_empty()).collect();
        let mut out: Vec<Phone> = Vec::new();
        for (k, p) in parts.iter().enumerate() {
            let last = k + 1 == parts.len();
            let ph_part = match lexicon_phones(p) {
                Some(v) if !last => v.into_iter().filter(|x| *x != ph::STRESS).collect::<Vec<_>>(),
                Some(v) => v,
                None => spelling_phones(p, !last, false),
            };
            out.extend(ph_part);
        }
        return out;
    }
    if let Some(v) = lexicon_phones(word) {
        return v;
    }
    spelling_phones(word, false, false)
}

/// The phones of the name of a letter: always stressed (the lexicon entries without "=" are used).
pub fn letter_phones(name: &str) -> Vec<Phone> {
    if let Some(spec) = it_lex::lookup(name) {
        if !spec.starts_with('=') {
            return spelling_phones(spec, false, true);
        }
    }
    spelling_phones(name, false, false)
}

/// The Italian name of a letter (as one lowercase word).
pub fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' | '\u{e0}' => "a",
        'b' => "bi",
        'c' => "ci",
        'd' => "di",
        'e' | '\u{e8}' | '\u{e9}' => "e",
        'f' => "effe",
        'g' => "gi",
        'h' => "acca",
        'i' | '\u{ec}' => "i",
        'j' => "ilunga",
        'k' => "cappa",
        'l' => "elle",
        'm' => "emme",
        'n' => "enne",
        'o' | '\u{f2}' | '\u{f3}' => "o",
        'p' => "pi",
        'q' => "cu",
        'r' => "erre",
        's' => "esse",
        't' => "ti",
        'u' | '\u{f9}' => "u",
        'v' => "vu",
        'w' => "doppiavu",
        'x' => "ics",
        'y' => "ipsilon",
        'z' => "zeta",
        _ => return None,
    })
}

#[cfg(test)]
pub(crate) fn dz_word_for_tests(plain: &str) -> bool {
    dz_word(plain)
}
