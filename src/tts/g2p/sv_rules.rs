//! Word to phones for Swedish, written from the phonology and orthography of the language.
//!
//! The word is read left to right into UNITS (a vowel letter, or a consonant sound with its
//! number of "slots"); the slots decide the length of a stressed vowel (a vowel followed by two or
//! more consonant slots is short, otherwise long). Then the stressed syllable is chosen (first
//! syllable by default, the last one after a few suffixes, the second after the unstressed
//! prefixes be-, ge-, for-) and the vowels get their sounds. See NOTES.md for what is covered.
//!
//! The stress mark is written right BEFORE the vowel of the stressed syllable, the length mark
//! right AFTER a long vowel; so `sv_symbols` only joins the phones.

use super::sv::{ph_sv as ph, plant_sv};
use super::sv_lex;
use super::Phone;

/// Words longer than this many letters get no phones (the caller spells them).
const MAX_WORD_LETTERS: usize = 200;

#[derive(Clone, Debug)]
struct Unit {
    /// the vowel letter (a e i o u y å ä ö) or `'\0'` for a consonant sound
    v: char,
    ph: Vec<Phone>,
    /// how many consonants the sound counts for in the length rule
    slots: usize,
    /// r and the retroflex sounds made from r (they make the vowel before them open: ä -> æ)
    r_like: bool,
    force_stress: bool,
    force_long: bool,
}

fn cons(p: &[Phone], slots: usize) -> Unit {
    Unit { v: '\0', ph: p.to_vec(), slots, r_like: false, force_stress: false, force_long: false }
}

fn rcons(p: &[Phone], slots: usize) -> Unit {
    let mut u = cons(p, slots);
    u.r_like = true;
    u
}

fn vowel_unit(c: char) -> Unit {
    Unit { v: c, ph: Vec::new(), slots: 0, r_like: false, force_stress: false, force_long: false }
}

/// The letters of the word that the rules know: a-z, å, ä, ö; the other Latin letters are folded
/// to the nearest one, everything else is dropped.
pub(crate) fn fold(word: &str) -> Vec<char> {
    let mut out: Vec<char> = Vec::new();
    for c in word.chars() {
        let m: &str = match c {
            'a'..='z' | '\u{e5}' | '\u{e4}' | '\u{f6}' => {
                out.push(c);
                continue;
            }
            '\u{e9}' | '\u{e8}' | '\u{ea}' | '\u{eb}' => "e",
            '\u{e1}' | '\u{e0}' | '\u{e2}' => "a",
            '\u{fc}' | '\u{fd}' => "y",
            '\u{f3}' | '\u{f2}' | '\u{f4}' => "o",
            '\u{f8}' => "\u{f6}",
            '\u{e6}' => "\u{e4}",
            '\u{f1}' => "n",
            '\u{e7}' => "s",
            '\u{ef}' | '\u{ed}' | '\u{ee}' => "i",
            '\u{fa}' | '\u{f9}' => "u",
            '\u{df}' => "ss",
            _ => "",
        };
        out.extend(m.chars());
    }
    out
}

fn at(w: &[char], k: usize) -> char {
    if k < w.len() {
        w[k]
    } else {
        '\0'
    }
}

fn starts_at(w: &[char], i: usize, s: &str) -> bool {
    let mut k = i;
    for c in s.chars() {
        if at(w, k) != c {
            return false;
        }
        k += 1;
    }
    true
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | '\u{e5}' | '\u{e4}' | '\u{f6}')
}

/// The front vowels, after which k and g are soft.
fn is_front(c: char) -> bool {
    matches!(c, 'e' | 'i' | 'y' | '\u{e4}' | '\u{f6}')
}

fn plain(c: char) -> Option<Phone> {
    Some(match c {
        'b' => ph::B,
        'd' => ph::D,
        'f' => ph::F,
        'g' => ph::G,
        'h' => ph::H,
        'j' => ph::J,
        'k' | 'c' | 'q' => ph::K,
        'l' => ph::L,
        'm' => ph::M,
        'n' => ph::N,
        'p' => ph::P,
        'r' => ph::R,
        's' | 'z' => ph::S,
        't' => ph::T,
        'v' | 'w' => ph::V,
        _ => return None,
    })
}

/// `Some(k)` when `w[i..]` starts a -tion, -sion or -ssion that ends the word or is followed by an
/// ending (-er, -en, -s ...); `k` is the index of the `i` of `ion`.
fn ion_at(w: &[char], i: usize) -> Option<usize> {
    let k = if starts_at(w, i, "tion") || starts_at(w, i, "sion") {
        i + 1
    } else if starts_at(w, i, "ssion") {
        i + 2
    } else {
        return None;
    };
    let rest: String = w[k + 3..].iter().collect();
    if matches!(rest.as_str(), "" | "s" | "er" | "en" | "ens" | "erna" | "ernas" | "ers" | "al" | "ell" | "ella") {
        Some(k)
    } else {
        None
    }
}

fn units(w: &[char]) -> Vec<Unit> {
    let n = w.len();
    let mut out: Vec<Unit> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = w[i];
        let nx = at(w, i + 1);
        let nx2 = at(w, i + 2);
        let prev = if i > 0 { w[i - 1] } else { '\0' };
        let initial = i == 0;
        if is_vowel(c) {
            out.push(vowel_unit(c));
            i += 1;
            continue;
        }
        // -tion, -sion, -ssion: sh + stressed long o + n
        if (c == 't' || c == 's') && i > 0 && !plant_sv(9) {
            if let Some(k) = ion_at(w, i) {
                out.push(cons(&[ph::SJ], 1));
                let mut o = vowel_unit('o');
                o.force_stress = true;
                o.force_long = true;
                out.push(o);
                i = k + 2; // the n is read next
                continue;
            }
        }
        // a doubled consonant is one long sound that counts for two
        if nx == c && "bdfgklmnprstvz".contains(c) {
            if let Some(p) = plain(c) {
                let u = if c == 'r' {
                    rcons(&[p], 2)
                } else if c == 'n' && plant_sv(16) {
                    cons(&[p], 1)
                } else {
                    cons(&[p], 2)
                };
                out.push(u);
                i += 2;
                continue;
            }
        }
        let mut step = 1usize;
        match c {
            's' => {
                if starts_at(w, i, "sch") || starts_at(w, i, "stj") || starts_at(w, i, "skj") {
                    out.push(cons(&[ph::SJ], 1));
                    step = 3;
                } else if starts_at(w, i, "sj") && !plant_sv(3) {
                    out.push(cons(&[ph::SJ], 1));
                    step = 2;
                } else if nx == 'h' {
                    out.push(cons(&[ph::SJ], 1));
                    step = 2;
                } else if nx == 'k' && is_front(nx2) {
                    out.push(cons(&[ph::SJ], 1));
                    step = 2;
                } else if nx == 'c' && is_front(nx2) {
                    out.push(cons(&[ph::S], 1));
                    step = 2;
                } else {
                    out.push(cons(&[ph::S], 1));
                }
            }
            't' => {
                if nx == 'j' && !plant_sv(4) {
                    out.push(cons(&[ph::C], 1));
                    step = 2;
                } else if nx == 'h' {
                    out.push(cons(&[ph::T], 1));
                    step = 2;
                } else {
                    out.push(cons(&[ph::T], 1));
                }
            }
            'k' => {
                if nx == 'j' {
                    out.push(cons(&[ph::C], 1));
                    step = 2;
                } else if initial && is_front(nx) && !plant_sv(1) {
                    out.push(cons(&[ph::C], 1));
                } else {
                    out.push(cons(&[ph::K], 1));
                }
            }
            'c' => {
                if nx == 'h' {
                    out.push(cons(&[ph::SJ], 1));
                    step = 2;
                } else if nx == 'k' {
                    out.push(cons(&[ph::K], 2));
                    step = 2;
                } else if is_front(nx) {
                    out.push(cons(&[ph::S], 1));
                } else {
                    out.push(cons(&[ph::K], 1));
                }
            }
            'g' => {
                if nx == 'n' && i > 0 {
                    // regn, vagn: the g sounds as ng
                    out.push(cons(&[ph::NG], 1));
                } else if nx == 'j' {
                    out.push(cons(&[ph::J], 1));
                    step = 2;
                } else if prev == 'i'
                    && !plant_sv(7)
                    && (i + 1 == n || ((nx == 't' || nx == 's') && i + 2 == n) || starts_at(w, i + 1, "het"))
                {
                    // the g of -ig, -igt, -ighet is silent
                    step = 1;
                } else if (is_front(nx) && (initial || prev == 'l' || prev == 'r') && !plant_sv(2)) || ((prev == 'l' || prev == 'r') && (i + 1 == n || (nx == 's' && i + 2 == n))) {
                    out.push(cons(&[ph::J], 1));
                } else {
                    out.push(cons(&[ph::G], 1));
                }
            }
            'n' => {
                if nx == 'g' && !plant_sv(15) {
                    out.push(cons(&[ph::NG], 2));
                    step = 2;
                } else if nx == 'k' {
                    out.push(cons(&[ph::NG], 1));
                } else {
                    out.push(cons(&[ph::N], 1));
                }
            }
            'r' => {
                if nx == 't' && !plant_sv(6) {
                    out.push(rcons(&[ph::RT], 2));
                    step = 2;
                } else if nx == 'd' {
                    out.push(rcons(&[ph::RD], 1));
                    step = 2;
                } else if nx == 'n' {
                    out.push(rcons(&[ph::RN], 1));
                    step = 2;
                } else if nx == 'l' {
                    // the model has no retroflex l: it is written as l
                    out.push(rcons(&[ph::L], 1));
                    step = 2;
                } else if nx == 's' {
                    out.push(rcons(&[ph::RS], 2));
                    step = 2;
                } else {
                    out.push(rcons(&[ph::R], 1));
                }
            }
            'd' => {
                if initial && nx == 'j' {
                    out.push(cons(&[ph::J], 1));
                    step = 2;
                } else {
                    out.push(cons(&[ph::D], 1));
                }
            }
            'h' => {
                if initial && nx == 'j' && !plant_sv(14) {
                    out.push(cons(&[ph::J], 1));
                    step = 2;
                } else if initial && nx == 'v' {
                    out.push(cons(&[ph::V], 1));
                    step = 2;
                } else {
                    out.push(cons(&[ph::H], 1));
                }
            }
            'l' => {
                if initial && nx == 'j' {
                    out.push(cons(&[ph::J], 1));
                    step = 2;
                } else {
                    out.push(cons(&[ph::L], 1));
                }
            }
            'j' => {
                out.push(cons(&[ph::J], if is_vowel(prev) { 2 } else { 1 }));
            }
            'x' => out.push(cons(&[ph::K, ph::S], 2)),
            'q' => {
                if nx == 'u' {
                    out.push(cons(&[ph::K, ph::V], 2));
                    step = 2;
                } else {
                    out.push(cons(&[ph::K], 1));
                }
            }
            'p' => {
                if nx == 'h' {
                    out.push(cons(&[ph::F], 1));
                    step = 2;
                } else {
                    out.push(cons(&[ph::P], 1));
                }
            }
            _ => {
                if let Some(p) = plain(c) {
                    out.push(cons(&[p], 1));
                }
            }
        }
        i += step;
    }
    out
}

/// The index (among the vowels) of the stressed syllable.
fn stress_index(w: &[char], us: &[Unit], vs: &[usize]) -> usize {
    let nsyl = vs.len();
    if let Some(j) = vs.iter().rposition(|&k| us[k].force_stress) {
        return j;
    }
    let s: String = w.iter().collect();
    let last = nsyl - 1;
    if !plant_sv(18) && nsyl >= 3 && s.ends_with("eri") {
        return last;
    }
    if nsyl >= 3 && s.ends_with("itet") {
        return last;
    }
    if (s.ends_with("ism") || s.ends_with("ist")) && nsyl >= 2 {
        return last;
    }
    if nsyl >= 2 && s.ends_with("ik") {
        return last;
    }
    if nsyl >= 3 && (s.ends_with("ell") || s.ends_with("ant")) {
        return last;
    }
    if nsyl >= 2 && s.ends_with("\u{f6}s") {
        return last;
    }
    if nsyl >= 2 && ["gi", "fi", "mi", "ti", "si"].iter().any(|e| s.ends_with(*e)) {
        return last;
    }
    // the unstressed prefixes be-, ge-, för-
    if nsyl >= 3 && !plant_sv(8) {
        let c2 = at(w, 2);
        let c3 = at(w, 3);
        if (starts_at(w, 0, "be") || starts_at(w, 0, "ge")) && c2 != '\0' && !is_vowel(c2) {
            return 1;
        }
        if starts_at(w, 0, "f\u{f6}r") && c3 != '\0' && !is_vowel(c3) {
            return 1;
        }
    }
    0
}

/// The phones of one vowel letter.
fn vowel_phones(c: char, long: bool, before_r: bool, stressed: bool, open: bool) -> Vec<Phone> {
    if !stressed {
        let p = match c {
            'a' => {
                if open && !plant_sv(13) {
                    ph::A_REDUCED
                } else {
                    ph::A
                }
            }
            'e' => {
                if open {
                    ph::SCHWA
                } else {
                    ph::E_OPEN
                }
            }
            'i' => ph::I_SHORT,
            'o' | '\u{e5}' => ph::O_OPEN,
            'u' => ph::U_CENTRAL,
            'y' => ph::Y_SHORT,
            '\u{e4}' => ph::E_OPEN,
            _ => ph::OE,
        };
        return vec![p];
    }
    let (p, l): (Phone, bool) = match c {
        'a' => {
            if long {
                (ph::A_BACK, true)
            } else {
                (ph::A, false)
            }
        }
        'e' => {
            if long {
                (ph::E, true)
            } else if before_r {
                (ph::AE, false)
            } else {
                (ph::E_OPEN, false)
            }
        }
        'i' => {
            if long {
                (ph::I, true)
            } else {
                (ph::I_SHORT, false)
            }
        }
        'o' => {
            if long {
                (ph::U, true)
            } else {
                (ph::O_OPEN, false)
            }
        }
        'u' => (ph::U_CENTRAL, long),
        'y' => {
            if long {
                (ph::Y, true)
            } else {
                (ph::Y_SHORT, false)
            }
        }
        '\u{e5}' => {
            if long {
                (ph::O, true)
            } else {
                (ph::O_OPEN, false)
            }
        }
        '\u{e4}' => {
            if before_r {
                (ph::AE, long)
            } else {
                (ph::E_OPEN, long)
            }
        }
        _ => {
            if long {
                if before_r {
                    (ph::OE, true)
                } else {
                    (ph::OE_CLOSED, true)
                }
            } else {
                (ph::OE, false)
            }
        }
    };
    if l {
        vec![p, ph::LONG]
    } else {
        vec![p]
    }
}

fn is_stop(u: &Unit) -> bool {
    u.v == '\0'
        && u.slots == 1
        && u.ph.len() == 1
        && (u.ph[0] == ph::P || u.ph[0] == ph::B || u.ph[0] == ph::T || u.ph[0] == ph::D || u.ph[0] == ph::K || u.ph[0] == ph::G || u.ph[0] == ph::F || u.ph[0] == ph::V)
}

fn is_liquid(u: &Unit) -> bool {
    u.v == '\0' && u.slots == 1 && u.ph.len() == 1 && (u.ph[0] == ph::R || u.ph[0] == ph::L)
}

/// The phones of a word by the rules alone (no lexicon).
pub(crate) fn rule_phones(w: &[char]) -> Vec<Phone> {
    let us = units(w);
    let vs: Vec<usize> = us.iter().enumerate().filter(|(_, u)| u.v != '\0').map(|(k, _)| k).collect();
    if vs.is_empty() {
        return Vec::new();
    }
    let stress = stress_index(w, &us, &vs);
    let mut out: Vec<Phone> = Vec::new();
    let mut syl = 0usize;
    for k in 0..us.len() {
        let u = &us[k];
        if u.v == '\0' {
            out.extend_from_slice(&u.ph);
            continue;
        }
        let mut after = 0usize;
        let mut m = k + 1;
        while m < us.len() && us[m].v == '\0' {
            // a stop or f, v followed by r or l is one onset (zebra, idrott): it counts for one
            if !plant_sv(19) && is_stop(&us[m]) && m + 1 < us.len() && is_liquid(&us[m + 1]) {
                after += 1;
                m += 2;
                continue;
            }
            after += us[m].slots;
            m += 1;
        }
        let before_r = k + 1 < us.len() && us[k + 1].r_like;
        if syl == stress {
            let short_rule = if plant_sv(5) { after == 0 } else { after <= 1 };
            let long = u.force_long || short_rule;
            out.push(ph::STRESS);
            out.extend(vowel_phones(u.v, long, before_r, true, after == 0));
        } else {
            out.extend(vowel_phones(u.v, false, before_r, false, after == 0));
        }
        syl += 1;
    }
    out
}

/// The number words that a written-together number (tjugoett, nittonhundranittionio) is made of.
const NUMBER_WORDS: &[&str] = &[
    "noll", "ett", "en", "tv\u{e5}", "tre", "fyra", "fem", "sex", "sju", "\u{e5}tta", "nio", "tio", "elva", "tolv", "tretton", "fjorton", "femton", "sexton", "sjutton", "arton", "nitton",
    "tjugo", "trettio", "fyrtio", "femtio", "sextio", "sjuttio", "\u{e5}ttio", "nittio", "hundra", "tusen",
];

fn piece_phones(piece: &str) -> Vec<Phone> {
    if let Some(p) = sv_lex::lookup(piece) {
        return p.to_vec();
    }
    rule_phones(&fold(piece))
}

/// A word that is written as several number words (tjugoett, hundratjugotre): every part is read
/// on its own, the first keeps the main stress and the others get the secondary one.
fn number_compound(word: &str) -> Option<Vec<Phone>> {
    let ch: Vec<char> = word.chars().collect();
    let n = ch.len();
    if !(5..=80).contains(&n) {
        return None;
    }
    let mut ok = vec![false; n + 1];
    let mut start: Vec<usize> = vec![0; n + 1];
    ok[0] = true;
    for i in 0..n {
        if !ok[i] {
            continue;
        }
        for comp in NUMBER_WORDS {
            let cc: Vec<char> = comp.chars().collect();
            let e = i + cc.len();
            if e <= n && ch[i..e] == cc[..] && !ok[e] {
                ok[e] = true;
                start[e] = i;
            }
        }
    }
    if !ok[n] {
        return None;
    }
    let mut cuts: Vec<(usize, usize)> = Vec::new();
    let mut e = n;
    while e > 0 {
        let s = start[e];
        cuts.push((s, e));
        if s >= e {
            return None;
        }
        e = s;
    }
    if cuts.len() < 2 {
        return None;
    }
    cuts.reverse();
    let mut out: Vec<Phone> = Vec::new();
    for (idx, (s, e)) in cuts.iter().enumerate() {
        let piece: String = ch[*s..*e].iter().collect();
        for p in piece_phones(&piece) {
            if p == ph::STRESS && idx > 0 {
                out.push(ph::SECONDARY);
            } else {
                out.push(p);
            }
        }
    }
    Some(out)
}

/// The phones of a lowercase word: the lexicon first, then a number compound, then the rules.
/// Empty for a word with no vowel or above `MAX_WORD_LETTERS` letters (the caller spells those).
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = sv_lex::lookup(word) {
        return p.to_vec();
    }
    let w = fold(word);
    if w.is_empty() || w.len() > MAX_WORD_LETTERS {
        return Vec::new();
    }
    if let Some(p) = number_compound(word) {
        return p;
    }
    rule_phones(&w)
}

/// The phones of the name of a letter (be, se, de ...), `None` for a character that is not a letter.
pub(crate) fn letter_phones(c: char) -> Option<Vec<Phone>> {
    let f = fold(&c.to_string());
    let base = *f.first()?;
    let spec = match base {
        'a' => "'A:",
        'b' => "b 'e:",
        'c' => "s 'e:",
        'd' => "d 'e:",
        'e' => "'e:",
        'f' => "'E f",
        'g' => "g 'e:",
        'h' => "h 'o:",
        'i' => "'i:",
        'j' => "j 'i:",
        'k' => "k 'o:",
        'l' => "'E l",
        'm' => "'E m",
        'n' => "'E n",
        'o' => "'u:",
        'p' => "p 'e:",
        'q' => "k '0:",
        'r' => "'& r",
        's' => "'E s",
        't' => "t 'e:",
        'u' => "'0:",
        'v' => "v 'e:",
        'w' => "d '0 b E l v e:",
        'x' => "'E k s",
        'y' => "'y:",
        'z' => "s '&: t 6",
        '\u{e5}' => "'o:",
        '\u{e4}' => "'&:",
        '\u{f6}' => "'2:",
        _ => return None,
    };
    sv_lex::parse_spec(spec)
}
