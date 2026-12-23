//! The rules of the Brazilian Portuguese grapheme-to-phoneme conversion (one word at a time).
//!
//! Pipeline: lexicon of exceptions first; else `parse` (letters to units: vowels, glides and
//! consonants, with the digraphs, the nasal vowels and the context of c, g, q, r, s, x, l, m, n),
//! `decide_glides` (diphthong or hiatus), `nasalize_before_nasal` (a vowel before an onset m, n, nh
//! is nasal), `stress_index` (accents, then the ending of the word), `render` (vowel quality,
//! reductions after the stress, epenthesis, the stress mark, t/d before i).
//!
//! HAND-WRITTEN from the author's knowledge of Brazilian Portuguese: no dictionary, no espeak-ng
//! rule data. The choices are documented in `docs/studies-2026-12-22/pt-g2p.md`.

use super::pt_lex;
use super::{ph, plant, Phone};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mark {
    None,
    Acute,
    Circ,
    Tilde,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K {
    Vowel,
    Glide,
    Cons,
}

#[derive(Clone, Debug)]
struct Unit {
    k: K,
    /// the vowel letter (a e i o u) or the first letter of a consonant or glide
    letter: char,
    mark: Mark,
    nasal: bool,
    /// the phones of a consonant or a glide (a vowel gets its phone in `render`)
    phs: Vec<Phone>,
    /// a stop that takes an epenthetic i when it closes a syllable (pacto, ritmo, club)
    stop: bool,
    /// index of the letter in the word
    pos: usize,
}

fn vowel(letter: char, mark: Mark, nasal: bool, pos: usize) -> Unit {
    Unit { k: K::Vowel, letter, mark, nasal, phs: Vec::new(), stop: false, pos }
}

fn glide(p: Phone, letter: char, pos: usize) -> Unit {
    Unit { k: K::Glide, letter, mark: Mark::None, nasal: false, phs: vec![p], stop: false, pos }
}

fn cons(letter: char, phs: Vec<Phone>, stop: bool, pos: usize) -> Unit {
    Unit { k: K::Cons, letter, mark: Mark::None, nasal: false, phs, stop, pos }
}

fn vowel_info(c: char) -> Option<(char, Mark)> {
    Some(match c {
        'a' => ('a', Mark::None),
        'e' => ('e', Mark::None),
        'i' => ('i', Mark::None),
        'o' => ('o', Mark::None),
        'u' => ('u', Mark::None),
        'y' => ('i', Mark::None),
        'á' => ('a', Mark::Acute),
        'à' => ('a', Mark::None),
        'â' => ('a', Mark::Circ),
        'ã' => ('a', Mark::Tilde),
        'é' => ('e', Mark::Acute),
        'ê' => ('e', Mark::Circ),
        'í' => ('i', Mark::Acute),
        'ó' => ('o', Mark::Acute),
        'ô' => ('o', Mark::Circ),
        'õ' => ('o', Mark::Tilde),
        'ú' => ('u', Mark::Acute),
        'ü' => ('u', Mark::None),
        _ => return None,
    })
}

fn is_vowel_char(c: char) -> bool {
    vowel_info(c).is_some()
}

/// e, i, é, ê, í (the letters that soften c and g)
fn is_front(c: char) -> bool {
    matches!(c, 'e' | 'i' | 'é' | 'ê' | 'í' | 'y')
}

fn is_voiced_cons_letter(c: char) -> bool {
    matches!(c, 'b' | 'd' | 'g' | 'l' | 'm' | 'n' | 'r' | 'v' | 'z' | 'j')
}

fn parse(w: &[char]) -> Vec<Unit> {
    let n = w.len();
    let at = |k: usize| -> char {
        if k < n {
            w[k]
        } else {
            '\0'
        }
    };
    let mut u: Vec<Unit> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = w[i];
        // vowels
        if let Some((b, mk)) = vowel_info(c) {
            let nasal = mk == Mark::Tilde && !plant(14);
            if c == 'ã' && at(i + 1) == 'o' {
                u.push(vowel(b, mk, nasal, i));
                u.push(glide(ph::W, 'o', i + 1));
                i += 2;
                continue;
            }
            if (c == 'ã' || c == 'õ') && at(i + 1) == 'e' {
                u.push(vowel(b, mk, nasal, i));
                u.push(glide(ph::J, 'e', i + 1));
                i += 2;
                continue;
            }
            u.push(vowel(b, mk, nasal, i));
            i += 1;
            continue;
        }
        let nx = at(i + 1);
        match c {
            'c' => {
                if nx == 'h' {
                    u.push(cons('c', vec![if plant(11) { ph::K } else { ph::SH }], false, i));
                    i += 2;
                } else if is_front(nx) {
                    u.push(cons('c', vec![ph::S], false, i));
                    i += 1;
                } else {
                    u.push(cons('c', vec![ph::K], true, i));
                    i += 1;
                }
            }
            '\u{e7}' => {
                u.push(cons('c', vec![ph::S], false, i));
                i += 1;
            }
            'd' => {
                u.push(cons('d', vec![ph::D], true, i));
                i += 1;
            }
            'b' => {
                u.push(cons('b', vec![ph::B], true, i));
                i += 1;
            }
            'f' => {
                u.push(cons('f', vec![ph::F], false, i));
                i += 1;
            }
            'g' => {
                if nx == 'u' && is_front(at(i + 2)) {
                    // gue, gui: the u is silent
                    u.push(cons('g', vec![ph::G], true, i));
                    i += 2;
                } else if (nx == 'u' && is_vowel_char(at(i + 2))) || nx == 'ü' {
                    // gua, guo, güe: g + w
                    u.push(cons('g', vec![ph::G], false, i));
                    u.push(glide(ph::W, 'u', i + 1));
                    i += 2;
                } else if is_front(nx) {
                    u.push(cons('g', vec![ph::ZH], false, i));
                    i += 1;
                } else {
                    u.push(cons('g', vec![ph::G], true, i));
                    i += 1;
                }
            }
            'h' => {
                i += 1;
            }
            'j' => {
                u.push(cons('j', vec![ph::ZH], false, i));
                i += 1;
            }
            'k' => {
                u.push(cons('k', vec![ph::K], true, i));
                i += 1;
            }
            'l' => {
                if nx == 'h' {
                    u.push(cons('l', vec![if plant(13) { ph::L } else { ph::LH }], false, i));
                    i += 2;
                } else {
                    // l before a vowel is a consonant, l closing a syllable is w
                    let onset = is_vowel_char(nx);
                    u.push(cons('l', vec![if onset || plant(9) { ph::L } else { ph::W }], false, i));
                    i += 1;
                }
            }
            'm' | 'n' => {
                if c == 'n' && nx == 'h' {
                    if let Some(last) = u.last_mut() {
                        if last.k == K::Vowel {
                            last.nasal = true;
                        }
                    }
                    u.push(cons('n', vec![ph::NH], false, i));
                    i += 2;
                } else if is_vowel_char(nx) {
                    u.push(cons(c, vec![if c == 'm' { ph::M } else { ph::N }], false, i));
                    i += 1;
                } else if u.last().map_or(false, |x| x.k == K::Vowel) {
                    // m or n closing a syllable: it only nasalises the vowel before it
                    let end = i + 1 == n;
                    let end_s = i + 2 == n && nx == 's';
                    let last_letter = u.last().map_or('\0', |x| x.letter);
                    if !plant(6) {
                        if let Some(last) = u.last_mut() {
                            last.nasal = true;
                        }
                    }
                    if (end || end_s) && last_letter == 'e' {
                        u.push(glide(ph::J, 'e', i));
                    } else if end && c == 'm' && last_letter == 'a' {
                        u.push(glide(ph::W, 'a', i));
                    }
                    i += 1;
                } else {
                    u.push(cons(c, vec![if c == 'm' { ph::M } else { ph::N }], false, i));
                    i += 1;
                }
            }
            'p' => {
                if nx == 'h' {
                    u.push(cons('p', vec![ph::F], false, i));
                    i += 2;
                } else {
                    u.push(cons('p', vec![ph::P], true, i));
                    i += 1;
                }
            }
            'q' => {
                if nx == 'u' && is_front(at(i + 2)) {
                    // que, qui: the u is silent
                    if plant(15) {
                        u.push(cons('q', vec![ph::K], false, i));
                        u.push(glide(ph::W, 'u', i + 1));
                    } else {
                        u.push(cons('q', vec![ph::K], false, i));
                    }
                    i += 2;
                } else if (nx == 'u' && is_vowel_char(at(i + 2))) || nx == 'ü' {
                    u.push(cons('q', vec![ph::K], false, i));
                    u.push(glide(ph::W, 'u', i + 1));
                    i += 2;
                } else {
                    u.push(cons('q', vec![ph::K], false, i));
                    i += 1;
                }
            }
            'r' => {
                if nx == 'r' {
                    u.push(cons('r', vec![if plant(12) { ph::TAP } else { ph::RHO }], false, i));
                    i += 2;
                } else {
                    let strong = u.is_empty() || (i > 0 && matches!(w[i - 1], 'n' | 'l' | 's'));
                    u.push(cons('r', vec![if strong { ph::RHO } else { ph::TAP }], false, i));
                    i += 1;
                }
            }
            's' => {
                if nx == 's' || nx == '\u{e7}' || (nx == 'c' && is_front(at(i + 2))) {
                    // ss, sç, sc before e or i: one s
                    u.push(cons('s', vec![ph::S], false, i));
                    i += 2;
                } else {
                    let between = i > 0 && is_vowel_char(w[i - 1]) && is_vowel_char(nx);
                    let zed = (between && !plant(5)) || is_voiced_cons_letter(nx);
                    u.push(cons('s', vec![if zed { ph::Z } else { ph::S }], false, i));
                    i += 1;
                }
            }
            't' => {
                u.push(cons('t', vec![ph::T], true, i));
                i += 1;
            }
            'v' => {
                u.push(cons('v', vec![ph::V], false, i));
                i += 1;
            }
            'w' => {
                u.push(glide(ph::W, 'w', i));
                i += 1;
            }
            'x' => {
                if plant(4) {
                    u.push(cons('x', vec![ph::S], false, i));
                    i += 1;
                } else if nx == 'c' && is_front(at(i + 2)) {
                    // exceção: xc before e or i is one s
                    u.push(cons('x', vec![ph::S], false, i));
                    i += 2;
                } else if nx == '\0' && i > 0 {
                    // a final x (fax, tórax) is ks
                    u.push(cons('x', vec![ph::K, ph::S], false, i));
                    i += 1;
                } else {
                    let initial_e = i == 1 && matches!(w[0], 'e' | 'ê');
                    let p = if i == 0 {
                        ph::SH
                    } else if initial_e && is_vowel_char(nx) {
                        ph::Z
                    } else if initial_e || (nx != '\0' && !is_vowel_char(nx)) {
                        ph::S
                    } else {
                        ph::SH
                    };
                    u.push(cons('x', vec![p], false, i));
                    i += 1;
                }
            }
            'z' => {
                u.push(cons('z', vec![if i + 1 == n { ph::S } else { ph::Z }], false, i));
                i += 1;
            }
            _ => {
                // anything else is not read
                i += 1;
            }
        }
    }
    u
}

/// i and u next to another vowel: a glide (diphthong) or a vowel of its own (hiatus).
fn decide_glides(u: &mut [Unit]) {
    let n = u.len();
    let mut make: Vec<usize> = Vec::new();
    // flags and the first accent, so that a long word does not make this quadratic
    let mut is_make = vec![false; n];
    let first_accent: Option<usize> = (0..n).find(|&k| u[k].k == K::Vowel && matches!(u[k].mark, Mark::Acute | Mark::Circ));
    for i in 0..n {
        let x = &u[i];
        if x.k != K::Vowel || x.mark != Mark::None || x.nasal || (x.letter != 'i' && x.letter != 'u') {
            continue;
        }
        // falling diphthong: ai, ei, oi, ui, au, eu, ou, iu
        if i > 0 && u[i - 1].k == K::Vowel && !is_make[i - 1] {
            let p = u[i - 1].letter;
            let falls = if x.letter == 'i' { matches!(p, 'a' | 'e' | 'o' | 'u') } else { matches!(p, 'a' | 'e' | 'o' | 'i') };
            // rainha, moinho: i before nh is a vowel of its own
            let before_nh = i + 1 < n && u[i + 1].k == K::Cons && u[i + 1].phs.first() == Some(&ph::NH);
            if falls && !before_nh {
                make.push(i);
                is_make[i] = true;
                continue;
            }
        }
        // rising diphthong after a consonant and before a, e or o
        if i > 0 && u[i - 1].k == K::Cons && i + 1 < n && u[i + 1].k == K::Vowel && matches!(u[i + 1].letter, 'a' | 'e' | 'o') {
            let next_accented = matches!(u[i + 1].mark, Mark::Acute | Mark::Circ);
            let final_group = n - (i + 2) <= 1 && u[i + 2..].iter().all(|y| y.k == K::Cons && y.letter == 's');
            let accent_before = first_accent.map_or(false, |a| a < i);
            if next_accented || (final_group && accent_before) {
                make.push(i);
                is_make[i] = true;
            }
        }
    }
    for i in make {
        let p = if u[i].letter == 'i' { ph::J } else { ph::W };
        u[i].k = K::Glide;
        u[i].phs = vec![p];
        u[i].nasal = false;
    }
}

/// A vowel right before an onset m, n or nh is nasal in Brazilian Portuguese (cama, banana, ninho),
/// unless it carries an acute accent.
fn nasalize_before_nasal(u: &mut [Unit]) {
    if plant(6) {
        return;
    }
    for i in 0..u.len().saturating_sub(1) {
        if u[i].k == K::Vowel && !u[i].nasal && u[i].mark != Mark::Acute && u[i + 1].k == K::Cons {
            let first: Option<Phone> = u[i + 1].phs.first().copied();
            if let Some(p) = first {
                if p == ph::M || p == ph::N || p == ph::NH {
                    u[i].nasal = true;
                }
            }
        }
    }
}

fn ends_oxytone(s: &str) -> bool {
    let l = !plant(3);
    s.ends_with('r')
        || (l && s.ends_with('l'))
        || s.ends_with('z')
        || s.ends_with('x')
        || s.ends_with('i')
        || s.ends_with("is")
        || s.ends_with('u')
        || s.ends_with("us")
        || s.ends_with("im")
        || s.ends_with("ins")
        || s.ends_with("um")
        || s.ends_with("uns")
}

/// The stressed vowel: the first accent (acute or circumflex), else the last tilde, else by the ending.
fn stress_index(u: &[Unit], w: &[char]) -> Option<usize> {
    let nuclei: Vec<usize> = (0..u.len()).filter(|&i| u[i].k == K::Vowel).collect();
    if nuclei.is_empty() {
        return None;
    }
    if let Some(&i) = nuclei.iter().find(|&&i| matches!(u[i].mark, Mark::Acute | Mark::Circ)) {
        return Some(i);
    }
    if let Some(&i) = nuclei.iter().rev().find(|&&i| u[i].mark == Mark::Tilde) {
        return Some(i);
    }
    let s: String = w.iter().collect();
    let last = nuclei.len() - 1;
    if nuclei.len() == 1 || ends_oxytone(&s) {
        Some(nuclei[last])
    } else {
        Some(nuclei[last - 1])
    }
}

fn is_cluster(a: &Unit, b: &Unit) -> bool {
    if a.k != K::Cons || b.k != K::Cons || a.phs.len() != 1 || b.phs.len() != 1 {
        return false;
    }
    let first = [ph::P, ph::B, ph::T, ph::D, ph::K, ph::G, ph::F, ph::V];
    first.contains(&a.phs[0]) && (b.phs[0] == ph::L || b.phs[0] == ph::TAP)
}

fn ends_a_e(t: &str) -> bool {
    t.ends_with('a') || t.ends_with("as") || t.ends_with('e') || t.ends_with("es")
}

/// "br", "cr", "dr", "fr", "gr", "pr", "tr", "vr", "bl", "cl", "fl", "gl", "pl": what follows the cluster.
fn after_liquid_cluster(t: &str) -> Option<&str> {
    let mut it = t.chars();
    let a = it.next()?;
    let b = it.next()?;
    if matches!(a, 'b' | 'c' | 'd' | 'f' | 'g' | 'p' | 't' | 'v') && matches!(b, 'r' | 'l') {
        Some(&t[2..])
    } else {
        None
    }
}

/// Unmarked stressed e: open (ɛ) in the documented contexts, else closed.
fn open_e(t: &str) -> bool {
    if t.starts_with("rr") {
        return true;
    }
    if let Some(rest) = t.strip_prefix('r') {
        if rest.chars().next().map_or(false, |c| !is_vowel_char(c)) {
            return true;
        }
    }
    if matches!(t, "l" | "ls" | "la" | "las" | "ta" | "tas" | "te" | "tes") {
        return true;
    }
    if let Some(rest) = after_liquid_cluster(t) {
        if ends_a_e(rest) && rest.chars().count() <= 2 {
            return true;
        }
    }
    false
}

/// Unmarked stressed o: open (ɔ) in the documented contexts, else closed.
fn open_o(t: &str) -> bool {
    if let Some(rest) = t.strip_prefix('r') {
        if rest.chars().next().map_or(false, |c| !is_vowel_char(c)) && ends_a_e(t) {
            return true;
        }
    }
    if matches!(t, "l" | "ls" | "la" | "las" | "ta" | "tas" | "va" | "vas" | "ve" | "ves" | "ssa" | "ssas") {
        return true;
    }
    if let Some(rest) = after_liquid_cluster(t) {
        if ends_a_e(rest) && rest.chars().count() <= 2 {
            return true;
        }
    }
    false
}

fn vowel_phone(u: &[Unit], i: usize, stress: Option<usize>, w: &[char]) -> Phone {
    let x = &u[i];
    if x.nasal {
        return match x.letter {
            'a' => ph::A_NASAL,
            'e' => ph::E_NASAL,
            'i' => ph::I_NASAL,
            'o' => ph::O_NASAL,
            _ => ph::U_NASAL,
        };
    }
    // 0: the stressed vowel, -1: before it, 1: after it
    let rel: i8 = match stress {
        Some(s) if i == s => 0,
        Some(s) if i < s => -1,
        Some(_) => 1,
        None => -1,
    };
    let tail = || -> String { w[(x.pos + 1).min(w.len())..].iter().collect() };
    match (x.letter, rel) {
        ('a', 0) => {
            if x.mark == Mark::Circ {
                ph::A_REDUCED
            } else {
                ph::A
            }
        }
        ('a', 1) => ph::A_REDUCED,
        ('a', _) => ph::A,
        ('e', 0) => match x.mark {
            Mark::Acute => ph::E_OPEN,
            Mark::Circ => ph::E,
            _ => {
                if open_e(&tail()) {
                    ph::E_OPEN
                } else {
                    ph::E
                }
            }
        },
        ('e', 1) => {
            if plant(2) {
                ph::E
            } else {
                ph::I_REDUCED
            }
        }
        ('e', _) => {
            if x.mark == Mark::Acute {
                ph::E_OPEN
            } else {
                ph::E
            }
        }
        ('i', _) => ph::I,
        ('o', 0) => match x.mark {
            Mark::Acute => ph::O_OPEN,
            Mark::Circ => ph::O,
            _ => {
                if open_o(&tail()) {
                    ph::O_OPEN
                } else {
                    ph::O
                }
            }
        },
        ('o', 1) => {
            if plant(10) {
                ph::O
            } else {
                ph::U_REDUCED
            }
        }
        ('o', _) => {
            if x.mark == Mark::Acute {
                ph::O_OPEN
            } else {
                ph::O
            }
        }
        _ => ph::U,
    }
}

fn render(u: &[Unit], w: &[char]) -> Vec<Phone> {
    let stress = stress_index(u, w);
    // the first unit of the onset of the stressed syllable
    let mut mark_at: Option<usize> = None;
    if let Some(s) = stress {
        let mut j = s;
        while j > 0 && u[j - 1].k == K::Glide && (j == 1 || u[j - 2].k == K::Cons) {
            j -= 1;
        }
        if j > 0 && u[j - 1].k == K::Cons && u[j - 1].phs.first() != Some(&ph::W) {
            j -= 1;
            if j > 0 && is_cluster(&u[j - 1], &u[j]) {
                j -= 1;
            }
        }
        mark_at = Some(j);
    }
    let n = u.len();
    let mut out: Vec<Phone> = Vec::new();
    for i in 0..n {
        if mark_at == Some(i) {
            out.push(ph::STRESS);
        }
        let x = &u[i];
        match x.k {
            K::Vowel => out.push(vowel_phone(u, i, stress, w)),
            K::Glide => out.extend_from_slice(&x.phs),
            K::Cons => {
                out.extend_from_slice(&x.phs);
                if x.stop && !plant(17) {
                    let next_cons = if i + 1 < n { u[i + 1].k == K::Cons } else { true };
                    let cluster = i + 1 < n && is_cluster(x, &u[i + 1]);
                    if next_cons && !cluster {
                        out.push(ph::I);
                    }
                }
            }
        }
    }
    // t and d before i are affricates
    if !plant(1) {
        for k in 0..out.len().saturating_sub(1) {
            let nxt = out[k + 1];
            if nxt == ph::I || nxt == ph::I_NASAL || nxt == ph::I_REDUCED || nxt == ph::J {
                if out[k] == ph::T {
                    out[k] = ph::TCH;
                } else if out[k] == ph::D {
                    out[k] = ph::DJ;
                }
            }
        }
    }
    out
}

/// The phones of one lowercase word made of letters (no hyphen, no digit). Empty when the word has
/// no letter the rules read.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = pt_lex::lookup(word) {
        return p.to_vec();
    }
    let w: Vec<char> = word.chars().collect();
    let mut u = parse(&w);
    decide_glides(&mut u);
    nasalize_before_nasal(&mut u);
    render(&u, &w)
}

/// The names of the letters, for a word without a vowel (cpf, usp is not one: it has a u).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'a' => "a",
        'b' => "bê",
        'c' => "cê",
        'd' => "dê",
        'e' => "é",
        'f' => "éfe",
        'g' => "gê",
        'h' => "agá",
        'i' => "i",
        'j' => "jota",
        'k' => "cá",
        'l' => "éle",
        'm' => "ême",
        'n' => "êne",
        'o' => "ó",
        'p' => "pê",
        'q' => "quê",
        'r' => "érre",
        's' => "ésse",
        't' => "tê",
        'u' => "u",
        'v' => "vê",
        'w' => "dáblio",
        'x' => "xis",
        'y' => "ípsilon",
        'z' => "zê",
        _ => return None,
    })
}
