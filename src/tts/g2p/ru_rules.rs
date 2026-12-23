//! Russian orthography to phones: vowel reduction (akanye, ikanye), palatalisation (the soft series
//! я ю е ё и and the soft sign), voicing assimilation and final devoicing across a whole phonetic word
//! (a word with the unstressed prepositions and particles attached to it), the silent letters of the
//! consonant clusters (солнце, сердце, чувство, честный), the endings -ого/-его (в) and -ться/-тся (цa),
//! geminates, and the letters ч щ ц ж ш.
//!
//! The phones are IPA strings of a closed inventory (`ph_ru`). A palatalised consonant is one phone
//! (`pʲ`); the length mark of a geminate and of щ is a phone of its own (`ː`). The stress mark is a phone
//! of its own and stands right BEFORE THE STRESSED VOWEL (the espeak position; there is no onset
//! to move it over, so `ru_symbols` does not move it).
//!
//! Stress comes from `ru_stress` (lexicon and rules) or from an explicit mark in the text (`'` or U+0301
//! right after the vowel). Everything is WRITTEN FROM THE AUTHOR'S KNOWLEDGE of Russian phonology;
//! espeak-ng was not run: how it writes unstressed vowels and affricates is a guess (see NOTES.md).

use super::ru_lex;
use super::ru_stress;
use super::Phone;

/// The closed inventory of the Russian front end.
pub mod ph_ru {
    use super::Phone;
    // vowels
    pub const A: Phone = "a";
    pub const E: Phone = "e";
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ
    pub const I: Phone = "i";
    pub const O: Phone = "o";
    pub const U: Phone = "u";
    pub const Y: Phone = "\u{0268}"; // ɨ (ы)
    pub const A_REDUCED: Phone = "\u{0250}"; // ɐ (first pretonic a, o; initial a, o)
    pub const SCHWA: Phone = "\u{0259}"; // ə (other unstressed a, o; unstressed я)
    pub const I_REDUCED: Phone = "\u{026A}"; // ɪ (unstressed e, i, я after a soft consonant)
    pub const J: Phone = "j";
    // consonants, hard and soft
    pub const P: Phone = "p";
    pub const PJ: Phone = "p\u{02B2}";
    pub const B: Phone = "b";
    pub const BJ: Phone = "b\u{02B2}";
    pub const T: Phone = "t";
    pub const TJ: Phone = "t\u{02B2}";
    pub const D: Phone = "d";
    pub const DJ: Phone = "d\u{02B2}";
    pub const K: Phone = "k";
    pub const KJ: Phone = "k\u{02B2}";
    pub const G: Phone = "g"; // written \u{0261} in the model symbols
    pub const GJ: Phone = "g\u{02B2}";
    pub const F: Phone = "f";
    pub const FJ: Phone = "f\u{02B2}";
    pub const V: Phone = "v";
    pub const VJ: Phone = "v\u{02B2}";
    pub const S: Phone = "s";
    pub const SJ: Phone = "s\u{02B2}";
    pub const Z: Phone = "z";
    pub const ZJ: Phone = "z\u{02B2}";
    pub const X: Phone = "x";
    pub const XJ: Phone = "x\u{02B2}";
    pub const M: Phone = "m";
    pub const MJ: Phone = "m\u{02B2}";
    pub const N: Phone = "n";
    pub const NJ: Phone = "n\u{02B2}";
    pub const L: Phone = "l";
    pub const LJ: Phone = "l\u{02B2}";
    pub const R: Phone = "r";
    pub const RJ: Phone = "r\u{02B2}";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const ZH: Phone = "\u{0292}"; // ʒ
    pub const TS: Phone = "ts"; // ц, written \u{02A6} in the model symbols
    pub const CH: Phone = "t\u{0255}"; // ч (tɕ), written \u{02A8} in the model symbols
    pub const SHCH: Phone = "\u{0255}"; // ɕ (щ is SHCH + LONG)
    // prosody
    pub const LONG: Phone = "\u{02D0}"; // ː
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
}
use self::ph_ru as ph;

/// A plant of the tests (`BURITI_PLANT_A41_RU=<n>`): a rule is broken on purpose and at least one test must
/// fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_RU").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Words that end in -ого/-его where the g is a real g (not the "v" of the genitive ending).
const NO_V: &[&str] = &["много", "немного", "строго", "нестрого", "дорого", "недорого", "убого", "полого", "отлого", "намного", "премного", "бого"];

#[derive(Clone, Copy)]
struct Cell {
    c: char,
    ws: bool,
    st: bool,
    silent: bool,
    long: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Prev {
    None,
    Vowel,
    Hard,
    Soft,
    SoftSign,
    HardSign,
}

enum Item {
    C { l: char, soft: bool, long: bool },
    V { ph: Phone, st: bool },
    Raw(Phone),
}

pub(crate) fn is_ru_letter(c: char) -> bool {
    ('а'..='я').contains(&c) || c == 'ё'
}

fn is_cons(c: char) -> bool {
    matches!(c, 'б' | 'в' | 'г' | 'д' | 'ж' | 'з' | 'й' | 'к' | 'л' | 'м' | 'н' | 'п' | 'р' | 'с' | 'т' | 'ф' | 'х' | 'ц' | 'ч' | 'ш' | 'щ')
}

/// The letters of a word with its marks removed, and the index of the vowel an explicit mark follows.
pub(crate) fn parse_marked(w: &str) -> (Vec<char>, Option<usize>) {
    let mut letters: Vec<char> = Vec::new();
    let mut st: Option<usize> = None;
    for c in w.chars() {
        if c == '\'' || c == '\u{301}' {
            if let Some(&l) = letters.last() {
                if st.is_none() && ru_stress::is_vowel(l) {
                    st = Some(letters.len() - 1);
                }
            }
        } else if is_ru_letter(c) || c == 'ь' || c == 'ъ' {
            letters.push(c);
        }
    }
    (letters, st)
}

fn ends_with(l: &[char], s: &str) -> bool {
    let t: Vec<char> = s.chars().collect();
    l.len() >= t.len() && l[l.len() - t.len()..] == t[..]
}

/// -ться, -тся -> ца; -ого, -ево -> ...в..
fn tail_fixes(letters: &mut Vec<char>) {
    let n = letters.len();
    if n >= 5 && ends_with(letters, "ться") {
        letters.truncate(n - 4);
        letters.push('ц');
        letters.push('а');
    } else if n >= 4 && ends_with(letters, "тся") {
        letters.truncate(n - 3);
        letters.push('ц');
        letters.push('а');
    }
    let n = letters.len();
    if n >= 4 && !plant(7) && (ends_with(letters, "ого") || ends_with(letters, "его")) {
        let s: String = letters.iter().collect();
        if !NO_V.contains(&s.as_str()) {
            letters[n - 2] = 'в';
        }
    }
}

/// Marks the silent letters of the clusters and merges the letters that join (сч, зч, тч, дч, сш, зж ...).
fn mark_silent(cells: &mut [Cell]) {
    if plant(8) {
        return;
    }
    let n = cells.len();
    for i in 0..n {
        let c = cells[i].c;
        let prev = if i > 0 && !cells[i].ws { Some(cells[i - 1].c) } else { None };
        let next = if i + 1 < n && !cells[i + 1].ws { Some(cells[i + 1].c) } else { None };
        let next2 = if i + 2 < n && !cells[i + 1].ws && !cells[i + 2].ws { Some(cells[i + 2].c) } else { None };
        match (c, prev, next, next2) {
            ('т', Some('с'), Some('н'), _) | ('т', Some('с'), Some('л'), _) => cells[i].silent = true, // честный, счастливый
            ('д', Some('з'), Some('н'), _) => cells[i].silent = true,                                     // праздник, поздно
            ('т', Some('н'), Some('с'), Some('к')) => cells[i].silent = true,                             // гигантский
            ('л', _, Some('н'), Some('ц')) => cells[i].silent = true,                                      // солнце
            ('д', Some(_), Some('ц'), _) => cells[i].silent = true,                                        // сердце, двадцать
            ('в', Some(v), Some('с'), Some('т')) if ru_stress::is_vowel(v) => cells[i].silent = true,   // здравствуй, чувство
            ('с', _, Some('ч'), _) | ('з', _, Some('ч'), _) => {
                cells[i].silent = true;
                cells[i + 1].c = 'щ';
            }
            ('т', _, Some('ч'), _) | ('д', _, Some('ч'), _) => {
                cells[i].silent = true;
                cells[i + 1].long = true;
            }
            ('з', _, Some('ж'), _) => cells[i].c = 'ж',
            ('с', _, Some('ж'), _) => cells[i].c = 'ж',
            ('с', _, Some('ш'), _) | ('з', _, Some('ш'), _) => cells[i].c = 'ш',
            _ => {}
        }
    }
}

fn soft_before(cells: &[Cell], i: usize) -> bool {
    let mut j = i + 1;
    while j < cells.len() && cells[j].silent && !cells[j].ws {
        j += 1;
    }
    if j >= cells.len() || cells[j].ws {
        return false;
    }
    matches!(cells[j].c, 'я' | 'ю' | 'е' | 'ё' | 'и' | 'ь')
}

fn prev_index(cells: &[Cell], i: usize) -> Option<usize> {
    let mut p = i;
    while p > 0 {
        p -= 1;
        if !cells[p].silent {
            return Some(p);
        }
    }
    None
}

fn pair(l: char) -> Option<(char, char)> {
    match l {
        'б' | 'п' => Some(('б', 'п')),
        'в' | 'ф' => Some(('в', 'ф')),
        'г' | 'к' => Some(('г', 'к')),
        'д' | 'т' => Some(('д', 'т')),
        'ж' | 'ш' => Some(('ж', 'ш')),
        'з' | 'с' => Some(('з', 'с')),
        _ => None,
    }
}

fn is_voiced_obs(l: char) -> bool {
    matches!(l, 'б' | 'г' | 'д' | 'ж' | 'з')
}

fn is_voiceless_obs(l: char) -> bool {
    matches!(l, 'п' | 'ф' | 'к' | 'т' | 'ш' | 'с' | 'х' | 'ц' | 'ч' | 'щ')
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx {
    End,
    Voiced,
    Voiceless,
    Neutral,
}

fn cons_phone(l: char, soft: bool) -> Phone {
    match (l, soft) {
        ('б', false) => ph::B,
        ('б', true) => ph::BJ,
        ('в', false) => ph::V,
        ('в', true) => ph::VJ,
        ('г', false) => ph::G,
        ('г', true) => ph::GJ,
        ('д', false) => ph::D,
        ('д', true) => ph::DJ,
        ('ж', _) => ph::ZH,
        ('з', false) => ph::Z,
        ('з', true) => ph::ZJ,
        ('й', _) => ph::J,
        ('к', false) => ph::K,
        ('к', true) => ph::KJ,
        ('л', false) => ph::L,
        ('л', true) => ph::LJ,
        ('м', false) => ph::M,
        ('м', true) => ph::MJ,
        ('н', false) => ph::N,
        ('н', true) => ph::NJ,
        ('п', false) => ph::P,
        ('п', true) => ph::PJ,
        ('р', false) => ph::R,
        ('р', true) => ph::RJ,
        ('с', false) => ph::S,
        ('с', true) => ph::SJ,
        ('т', false) => ph::T,
        ('т', true) => ph::TJ,
        ('ф', false) => ph::F,
        ('ф', true) => ph::FJ,
        ('х', false) => ph::X,
        ('х', true) => ph::XJ,
        ('ц', _) => ph::TS,
        ('ч', _) => ph::CH,
        ('ш', _) => ph::SH,
        _ => ph::SHCH, // щ
    }
}

/// The phones of one phonetic word: `words` are the orthographic words (unstressed prepositions and particles
/// around one stressed word), `main` is the index of the word that carries the stress.
pub(crate) fn group_phones(words: &[String], main: usize) -> Vec<Phone> {
    let mut cells: Vec<Cell> = Vec::new();
    for (wi, w) in words.iter().enumerate() {
        let lower = w.to_lowercase();
        let (mut letters, mut explicit) = parse_marked(&lower);
        if explicit.is_none() {
            let plain: String = letters.iter().collect();
            if let Some(r) = ru_lex::respelling(&plain) {
                let (l2, e2) = parse_marked(r);
                letters = l2;
                explicit = e2;
            }
        }
        let stress = if wi == main { explicit.or_else(|| ru_stress::stress_index(&letters)) } else { None };
        tail_fixes(&mut letters);
        for (k, &c) in letters.iter().enumerate() {
            cells.push(Cell { c, ws: k == 0, st: stress == Some(k), silent: false, long: false });
        }
    }
    if cells.is_empty() {
        return Vec::new();
    }
    mark_silent(&mut cells);

    // vowel ordinals
    let mut ord: Vec<Option<usize>> = vec![None; cells.len()];
    let mut nv = 0usize;
    let mut sv: Option<usize> = None;
    for (i, cell) in cells.iter().enumerate() {
        if !cell.silent && ru_stress::is_vowel(cell.c) {
            ord[i] = Some(nv);
            if cell.st {
                sv = Some(nv);
            }
            nv += 1;
        }
    }
    let first_live = cells.iter().position(|c| !c.silent).unwrap_or(0);

    let mut items: Vec<Item> = Vec::new();
    let mut last_cons: Option<char> = None;
    for i in 0..cells.len() {
        let cell = cells[i];
        if cell.silent {
            continue;
        }
        let c = cell.c;
        if c == 'ь' || c == 'ъ' {
            last_cons = None;
            continue;
        }
        if is_cons(c) {
            let soft = if matches!(c, 'ж' | 'ш' | 'ц' | 'ч' | 'щ' | 'й') || plant(4) { false } else { soft_before(&cells, i) };
            if c != 'й' && last_cons == Some(c) && !plant(6) {
                if let Some(Item::C { soft: s, long, .. }) = items.last_mut() {
                    *long = true;
                    *s = *s || soft;
                    continue;
                }
            }
            items.push(Item::C { l: c, soft, long: cell.long });
            last_cons = Some(c);
            continue;
        }
        if !ru_stress::is_vowel(c) {
            continue;
        }
        last_cons = None;
        // the previous live letter
        let pidx = if cell.ws && i != first_live { prev_index(&cells, i) } else if cell.ws { None } else { prev_index(&cells, i) };
        let mut prev = Prev::None;
        let mut zhsh = false;
        let mut chsh = false;
        let mut hard_proclitic = false;
        if let Some(p) = pidx {
            let pc = cells[p].c;
            if !cell.ws {
                if ru_stress::is_vowel(pc) {
                    prev = Prev::Vowel;
                } else if pc == 'ь' {
                    prev = Prev::SoftSign;
                } else if pc == 'ъ' {
                    prev = Prev::HardSign;
                } else if matches!(pc, 'ж' | 'ш' | 'ц') {
                    prev = Prev::Hard;
                    zhsh = true;
                } else if matches!(pc, 'ч' | 'щ') {
                    prev = Prev::Soft;
                    chsh = true;
                } else if pc == 'й' {
                    prev = Prev::Soft;
                } else if soft_before(&cells, p) {
                    prev = Prev::Soft;
                } else {
                    prev = Prev::Hard;
                }
            } else if is_cons(pc) && !matches!(pc, 'й' | 'ч' | 'щ') && c == 'и' {
                // a preposition that ends in a hard consonant before a word that starts with и: и -> ы
                hard_proclitic = true;
            }
        }
        let stressed = cell.st;
        let vi = ord[i].unwrap_or(0);
        let pre: i32 = match sv {
            Some(s) => s as i32 - vi as i32,
            None => 0,
        };
        let first_pre = !stressed && sv.is_some() && !plant(1) && (pre == 1 || (i == first_live && pre >= 1));
        let post = !stressed && sv.is_some() && pre < 0;
        let iot = matches!(c, 'я' | 'ю' | 'е' | 'ё');
        if iot && matches!(prev, Prev::None | Prev::Vowel | Prev::SoftSign | Prev::HardSign) {
            items.push(Item::Raw(ph::J));
        }
        let p: Phone = match c {
            'а' => {
                if stressed {
                    ph::A
                } else if chsh {
                    if post {
                        ph::SCHWA
                    } else {
                        ph::I_REDUCED
                    }
                } else if first_pre {
                    ph::A_REDUCED
                } else {
                    ph::SCHWA
                }
            }
            'о' => {
                if stressed {
                    ph::O
                } else if first_pre {
                    ph::A_REDUCED
                } else {
                    ph::SCHWA
                }
            }
            'у' | 'ю' => ph::U,
            'э' => ph::E_OPEN,
            'ы' => ph::Y,
            'я' => {
                if stressed {
                    ph::A
                } else if post {
                    ph::SCHWA
                } else {
                    ph::I_REDUCED
                }
            }
            'е' => {
                if stressed {
                    if zhsh {
                        ph::E_OPEN
                    } else {
                        ph::E
                    }
                } else if zhsh {
                    ph::Y
                } else {
                    ph::I_REDUCED
                }
            }
            'ё' => {
                if plant(5) {
                    ph::E
                } else {
                    ph::O
                }
            }
            _ => {
                // и
                if zhsh || hard_proclitic {
                    ph::Y
                } else if stressed {
                    ph::I
                } else {
                    ph::I_REDUCED
                }
            }
        };
        items.push(Item::V { ph: p, st: stressed });
    }

    // voicing assimilation and final devoicing, from the right
    let mut ctx = Ctx::End;
    for item in items.iter_mut().rev() {
        match item {
            Item::C { l, .. } => {
                if let Some((v, u)) = pair(*l) {
                    match ctx {
                        Ctx::Voiced => {
                            if !plant(3) {
                                *l = v
                            }
                        }
                        Ctx::Voiceless => *l = if *l == 'г' { 'х' } else { u },
                        Ctx::End => {
                            if !plant(2) {
                                *l = u
                            }
                        }
                        Ctx::Neutral => {}
                    }
                }
                ctx = if *l == 'в' {
                    Ctx::Neutral
                } else if is_voiced_obs(*l) {
                    Ctx::Voiced
                } else if is_voiceless_obs(*l) {
                    Ctx::Voiceless
                } else {
                    Ctx::Neutral
                };
            }
            _ => ctx = Ctx::Neutral,
        }
    }

    let mut out: Vec<Phone> = Vec::new();
    for item in &items {
        match item {
            Item::C { l, soft, long } => {
                out.push(cons_phone(*l, *soft));
                if *l == 'щ' || *long {
                    out.push(ph::LONG);
                }
            }
            Item::V { ph: p, st } => {
                if *st {
                    out.push(ph::STRESS);
                }
                out.push(*p);
            }
            Item::Raw(p) => out.push(*p),
        }
    }
    out
}

/// The phones of one orthographic word (no clitics around it).
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    group_phones(&[word.to_string()], 0)
}

/// Does the word have a Russian vowel letter?
pub(crate) fn has_vowel(word: &str) -> bool {
    word.chars().any(ru_stress::is_vowel)
}

/// The name of a Russian letter, written so that the rules read it (stress marked), for acronyms and initials.
pub(crate) fn cyr_letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        'а' => "а'",
        'б' => "бэ'",
        'в' => "вэ'",
        'г' => "гэ'",
        'д' => "дэ'",
        'е' => "е'",
        'ё' => "ё",
        'ж' => "жэ'",
        'з' => "зэ'",
        'и' => "и'",
        'й' => "и' кра'ткое",
        'к' => "ка'",
        'л' => "э'ль",
        'м' => "э'м",
        'н' => "э'н",
        'о' => "о'",
        'п' => "пэ'",
        'р' => "э'р",
        'с' => "э'с",
        'т' => "тэ'",
        'у' => "у'",
        'ф' => "э'ф",
        'х' => "ха'",
        'ц' => "цэ'",
        'ч' => "че'",
        'ш' => "ша'",
        'щ' => "ща'",
        'ъ' => "твёрдый зна'к",
        'ы' => "ы'",
        'ь' => "мя'гкий зна'к",
        'э' => "э'",
        'ю' => "ю'",
        'я' => "я'",
        _ => return None,
    })
}
