//! Numbers as Russian words: cardinals with gender and case, ordinals, decimals, times, dates,
//! years and the agreement of a noun with a number (1 / 2-4 / 5+).
//!
//! The words carry the stress mark as an ASCII apostrophe right AFTER the stressed vowel
//! (`два'дцать`); `ru_norm` turns it into the combining acute accent (U+0301) that the rest of the
//! front end reads. One-syllable words carry no mark (the stress rules stress them anyway).
//!
//! Cases: nominative (also the accusative of inanimate nouns), genitive, dative, instrumental,
//! prepositional; `Case::Acc` equals the nominative except for the feminine "одну" and the
//! ordinals "-ую". Gender: M, F, N and P (plural, ordinals only).
//!
//! WRITTEN FROM THE AUTHOR'S KNOWLEDGE of Russian, no reference tool was run; needs a native read.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gender {
    M,
    F,
    N,
    P,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Case {
    Nom,
    Gen,
    Dat,
    Ins,
    Prep,
    Acc,
}

fn ci(c: Case) -> usize {
    match c {
        Case::Nom | Case::Acc => 0,
        Case::Gen => 1,
        Case::Dat => 2,
        Case::Ins => 3,
        Case::Prep => 4,
    }
}

// columns: nominative, genitive, dative, instrumental, prepositional
const UNITS: [[&str; 5]; 10] = [
    ["ноль", "нуля'", "нулю'", "нулём", "нуле'"],
    ["оди'н", "одного'", "одному'", "одни'м", "одно'м"],
    ["два", "двух", "двум", "двумя'", "двух"],
    ["три", "трёх", "трём", "тремя'", "трёх"],
    ["четы'ре", "четырёх", "четырём", "четырьмя'", "четырёх"],
    ["пять", "пяти'", "пяти'", "пятью'", "пяти'"],
    ["шесть", "шести'", "шести'", "шестью'", "шести'"],
    ["семь", "семи'", "семи'", "семью'", "семи'"],
    ["во'семь", "восьми'", "восьми'", "восемью'", "восьми'"],
    ["де'вять", "девяти'", "девяти'", "девятью'", "девяти'"],
];
const ONE_F: [&str; 5] = ["одна'", "одно'й", "одно'й", "одно'й", "одно'й"];
const ONE_N: [&str; 5] = ["одно'", "одного'", "одному'", "одни'м", "одно'м"];
const TWO_F: [&str; 5] = ["две", "двух", "двум", "двумя'", "двух"];

const TEENS: [[&str; 5]; 10] = [
    ["де'сять", "десяти'", "десяти'", "десятью'", "десяти'"],
    ["оди'ннадцать", "оди'ннадцати", "оди'ннадцати", "оди'ннадцатью", "оди'ннадцати"],
    ["двена'дцать", "двена'дцати", "двена'дцати", "двена'дцатью", "двена'дцати"],
    ["трина'дцать", "трина'дцати", "трина'дцати", "трина'дцатью", "трина'дцати"],
    ["четы'рнадцать", "четы'рнадцати", "четы'рнадцати", "четы'рнадцатью", "четы'рнадцати"],
    ["пятна'дцать", "пятна'дцати", "пятна'дцати", "пятна'дцатью", "пятна'дцати"],
    ["шестна'дцать", "шестна'дцати", "шестна'дцати", "шестна'дцатью", "шестна'дцати"],
    ["семна'дцать", "семна'дцати", "семна'дцати", "семна'дцатью", "семна'дцати"],
    ["восемна'дцать", "восемна'дцати", "восемна'дцати", "восемна'дцатью", "восемна'дцати"],
    ["девятна'дцать", "девятна'дцати", "девятна'дцати", "девятна'дцатью", "девятна'дцати"],
];

// 20, 30, ... 90
const TENS: [[&str; 5]; 8] = [
    ["два'дцать", "двадцати'", "двадцати'", "двадцатью'", "двадцати'"],
    ["три'дцать", "тридцати'", "тридцати'", "тридцатью'", "тридцати'"],
    ["со'рок", "сорока'", "сорока'", "сорока'", "сорока'"],
    ["пятьдеся'т", "пятидеся'ти", "пятидеся'ти", "пятьюдесятью'", "пятидеся'ти"],
    ["шестьдеся'т", "шестидеся'ти", "шестидеся'ти", "шестьюдесятью'", "шестидеся'ти"],
    ["се'мьдесят", "семидесяти'", "семидесяти'", "семьюдесятью'", "семидесяти'"],
    ["во'семьдесят", "восьмидесяти'", "восьмидесяти'", "восемьюдесятью'", "восьмидесяти'"],
    ["девяно'сто", "девяно'ста", "девяно'ста", "девяно'ста", "девяно'ста"],
];

// 100, 200, ... 900
const HUNDREDS: [[&str; 5]; 9] = [
    ["сто", "ста", "ста", "ста", "ста"],
    ["две'сти", "двухсо'т", "двумста'м", "двумяста'ми", "двухста'х"],
    ["три'ста", "трёхсо'т", "трёмста'м", "тремяста'ми", "трёхста'х"],
    ["четы'реста", "четырёхсо'т", "четырёмста'м", "четырьмяста'ми", "четырёхста'х"],
    ["пятьсо'т", "пятисо'т", "пятиста'м", "пятьюста'ми", "пятиста'х"],
    ["шестьсо'т", "шестисо'т", "шестиста'м", "шестьюста'ми", "шестиста'х"],
    ["семьсо'т", "семисо'т", "семиста'м", "семьюста'ми", "семиста'х"],
    ["восемьсо'т", "восьмисо'т", "восьмиста'м", "восемьюста'ми", "восьмиста'х"],
    ["девятьсо'т", "девятисо'т", "девятиста'м", "девятьюста'ми", "девятиста'х"],
];

// thousand (feminine) and the large scales (masculine); the stem keeps the stress
const SCALE_STEMS: [&str; 6] = ["ты'сяч", "миллио'н", "миллиа'рд", "триллио'н", "квадриллио'н", "квинтиллио'н"];

fn unit(u: usize, g: Gender, c: Case) -> String {
    let i = ci(c);
    let u = u.min(9);
    if u == 1 {
        match g {
            Gender::F => {
                if c == Case::Acc {
                    "одну'".to_string()
                } else {
                    ONE_F[i].to_string()
                }
            }
            Gender::N => ONE_N[i].to_string(),
            _ => UNITS[1][i].to_string(),
        }
    } else if u == 2 && g == Gender::F {
        TWO_F[i].to_string()
    } else {
        UNITS[u][i].to_string()
    }
}

/// 1..=999 as words in the given gender and case.
fn triplet(k: u32, g: Gender, c: Case, out: &mut Vec<String>) {
    let i = ci(c);
    let h = (k / 100) as usize;
    let r = (k % 100) as usize;
    if h > 0 && h <= 9 {
        out.push(HUNDREDS[h - 1][i].to_string());
    }
    if r == 0 {
        return;
    }
    if r < 10 {
        out.push(unit(r, g, c));
    } else if r < 20 {
        out.push(TEENS[r - 10][i].to_string());
    } else {
        let t = r / 10;
        let u = r % 10;
        out.push(TENS[t - 2][i].to_string());
        if u > 0 {
            out.push(unit(u, g, c));
        }
    }
}

/// Which noun form a count asks for: 0 = one (1, 21, ...), 1 = few (2-4, 22-24, ...), 2 = many.
pub(crate) fn plural_class(n: u64) -> usize {
    let l2 = n % 100;
    let l1 = n % 10;
    if l1 == 1 && l2 != 11 {
        0
    } else if (2..=4).contains(&l1) && !(12..=14).contains(&l2) {
        1
    } else {
        2
    }
}

/// The form of a noun after a number in the nominative: forms = [singular, genitive singular, genitive plural].
pub(crate) fn plural_form(n: u64, forms: [&str; 3]) -> String {
    forms[plural_class(n)].to_string()
}

fn scale_word(idx: usize, k: u32, c: Case) -> String {
    let stem = SCALE_STEMS[idx.clamp(1, 6) - 1];
    let cls = plural_class(k as u64);
    let i = ci(c);
    let nomacc = i == 0;
    let end: &str = if idx == 1 {
        const SG: [&str; 5] = ["а", "и", "е", "ей", "е"];
        const PL: [&str; 5] = ["и", "", "ам", "ами", "ах"];
        if cls == 0 {
            SG[i]
        } else if nomacc {
            if cls == 1 {
                "и"
            } else {
                ""
            }
        } else {
            PL[i]
        }
    } else {
        const SG: [&str; 5] = ["", "а", "у", "ом", "е"];
        const PL: [&str; 5] = ["ы", "ов", "ам", "ами", "ах"];
        if cls == 0 {
            SG[i]
        } else if nomacc {
            if cls == 1 {
                "а"
            } else {
                "ов"
            }
        } else {
            PL[i]
        }
    };
    format!("{}{}", stem, end)
}

/// A whole number as cardinal words (up to 18446744073709551615).
pub(crate) fn cardinal_words(n: u64, g: Gender, c: Case) -> String {
    if n == 0 {
        return UNITS[0][ci(c)].to_string();
    }
    let mut groups = [0u32; 7];
    let mut m = n;
    for slot in groups.iter_mut() {
        *slot = (m % 1000) as u32;
        m /= 1000;
    }
    let mut out: Vec<String> = Vec::new();
    for idx in (0..7).rev() {
        let k = groups[idx];
        if k == 0 {
            continue;
        }
        if idx == 0 {
            triplet(k, g, c, &mut out);
        } else {
            let gg = if idx == 1 { Gender::F } else { Gender::M };
            // "тысяча" alone, not "одна тысяча", in the nominative
            if !(idx == 1 && k == 1 && ci(c) == 0) {
                triplet(k, gg, c, &mut out);
            }
            out.push(scale_word(idx, k, c));
        }
    }
    out.join(" ")
}

/// The value of a string of ASCII digits (leading zeros allowed); `None` when empty, not digits or too big for u64.
pub(crate) fn parse_digits(s: &str) -> Option<u64> {
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let t = s.trim_start_matches('0');
    if t.is_empty() {
        return Some(0);
    }
    if t.len() > 19 {
        return None;
    }
    t.parse::<u64>().ok()
}

/// The digit string as a cardinal; `None` when it is not digits or too big (read it digit by digit then).
pub(crate) fn number_words(s: &str) -> Option<String> {
    parse_digits(s).map(|n| cardinal_words(n, Gender::M, Case::Nom))
}

/// Like `number_words` with a gender and a case.
pub(crate) fn number_words_gc(s: &str, g: Gender, c: Case) -> Option<String> {
    parse_digits(s).map(|n| cardinal_words(n, g, c))
}

/// Each digit as a word, nominative (phone numbers, long digit strings, leading zeros).
pub(crate) fn digits_words(s: &str) -> String {
    let mut v: Vec<String> = Vec::new();
    for ch in s.chars() {
        if let Some(d) = ch.to_digit(10) {
            v.push(UNITS[d as usize][0].to_string());
        }
    }
    v.join(" ")
}

// ------------------------------------------------------------------------------------ ordinals

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Hard,
    End,
    Soft,
}

const ORD_1_19: [(&str, Kind); 20] = [
    ("нулев", Kind::End),
    ("пе'рв", Kind::Hard),
    ("втор", Kind::End),
    ("тре'т", Kind::Soft),
    ("четвёрт", Kind::Hard),
    ("пя'т", Kind::Hard),
    ("шест", Kind::End),
    ("седьм", Kind::End),
    ("восьм", Kind::End),
    ("девя'т", Kind::Hard),
    ("деся'т", Kind::Hard),
    ("оди'ннадцат", Kind::Hard),
    ("двена'дцат", Kind::Hard),
    ("трина'дцат", Kind::Hard),
    ("четы'рнадцат", Kind::Hard),
    ("пятна'дцат", Kind::Hard),
    ("шестна'дцат", Kind::Hard),
    ("семна'дцат", Kind::Hard),
    ("восемна'дцат", Kind::Hard),
    ("девятна'дцат", Kind::Hard),
];

// index = tens digit (0 and 1 unused)
const ORD_TENS: [(&str, Kind); 10] = [
    ("", Kind::Hard),
    ("", Kind::Hard),
    ("двадца'т", Kind::Hard),
    ("тридца'т", Kind::Hard),
    ("сороков", Kind::End),
    ("пятидеся'т", Kind::Hard),
    ("шестидеся'т", Kind::Hard),
    ("семидеся'т", Kind::Hard),
    ("восьмидеся'т", Kind::Hard),
    ("девяно'ст", Kind::Hard),
];

// index = hundreds digit (0 unused)
const ORD_HUND: [(&str, Kind); 10] = [
    ("", Kind::Hard),
    ("со'т", Kind::Hard),
    ("двухсо'т", Kind::Hard),
    ("трёхсо'т", Kind::Hard),
    ("четырёхсо'т", Kind::Hard),
    ("пятисо'т", Kind::Hard),
    ("шестисо'т", Kind::Hard),
    ("семисо'т", Kind::Hard),
    ("восьмисо'т", Kind::Hard),
    ("девятисо'т", Kind::Hard),
];

// stems of the ordinal of a power of a thousand (the prefix of the count goes in front)
const SCALE_ORD: [&str; 6] = ["ты'сячн", "миллио'нн", "миллиа'рдн", "триллио'нн", "квадриллио'нн", "квинтиллио'нн"];

fn ord_suffix(kind: Kind, g: Gender, c: Case) -> String {
    let i = match c {
        Case::Nom => 0,
        Case::Gen => 1,
        Case::Dat => 2,
        Case::Ins => 3,
        Case::Prep => 4,
        Case::Acc => 5,
    };
    const HARD: [[&str; 6]; 4] = [
        ["ый", "ого", "ому", "ым", "ом", "ый"],
        ["ая", "ой", "ой", "ой", "ой", "ую"],
        ["ое", "ого", "ому", "ым", "ом", "ое"],
        ["ые", "ых", "ым", "ыми", "ых", "ые"],
    ];
    const SOFT: [[&str; 6]; 4] = [
        ["ий", "ьего", "ьему", "ьим", "ьем", "ий"],
        ["ья", "ьей", "ьей", "ьей", "ьей", "ью"],
        ["ье", "ьего", "ьему", "ьим", "ьем", "ье"],
        ["ьи", "ьих", "ьим", "ьими", "ьих", "ьи"],
    ];
    let gi = match g {
        Gender::M => 0,
        Gender::F => 1,
        Gender::N => 2,
        Gender::P => 3,
    };
    match kind {
        Kind::Hard => HARD[gi][i].to_string(),
        Kind::Soft => SOFT[gi][i].to_string(),
        Kind::End => {
            if gi == 0 && (i == 0 || i == 5) {
                return "о'й".to_string();
            }
            let s = HARD[gi][i];
            let mut it = s.chars();
            let f = it.next().unwrap_or('о');
            format!("{}'{}", f, it.as_str())
        }
    }
}

fn decl(stem: &str, kind: Kind, g: Gender, c: Case) -> String {
    format!("{}{}", stem, ord_suffix(kind, g, c))
}

/// The first part of a compound adjective ("пятилетний", "двухэтажный"): the genitive stem written as one word, no stress marks.
pub(crate) fn compound_prefix(n: u64) -> String {
    if n >= 1000 {
        return String::new();
    }
    if n == 0 {
        return "нуле".to_string();
    }
    if n == 1 {
        return "одно".to_string();
    }
    comp_prefix(n as u32)
}

fn comp_prefix(k: u32) -> String {
    match k {
        1 => String::new(),
        40 => "сорока".to_string(),
        90 => "девяносто".to_string(),
        100 => "сто".to_string(),
        _ => {
            let w = cardinal_words(k as u64, Gender::M, Case::Gen).replace('\'', "");
            w.split(' ').map(|x| if x == "одного" { "одно" } else { x }).collect::<Vec<_>>().concat()
        }
    }
}

/// The ordinal "n-th" as words: the parts before the last one stay cardinals in the nominative
/// ("две тысячи двадцать шестой"); only the last word agrees with `g` and `c`.
pub(crate) fn ordinal_words(n: u64, g: Gender, c: Case) -> String {
    let mut parts: Vec<String> = Vec::new();
    if n == 0 {
        return decl("нулев", Kind::End, g, c);
    }
    let low = (n % 1000) as u32;
    if low != 0 {
        let head = n - low as u64;
        if head > 0 {
            parts.push(cardinal_words(head, Gender::M, Case::Nom));
        }
        let h = (low / 100) as usize;
        let r = (low % 100) as usize;
        if r == 0 {
            let (s, k) = ORD_HUND[h.min(9)];
            parts.push(decl(s, k, g, c));
        } else {
            if h > 0 {
                parts.push(HUNDREDS[h.min(9) - 1][0].to_string());
            }
            if r < 20 {
                let (s, k) = ORD_1_19[r];
                parts.push(decl(s, k, g, c));
            } else {
                let t = r / 10;
                let u = r % 10;
                if u == 0 {
                    let (s, k) = ORD_TENS[t];
                    parts.push(decl(s, k, g, c));
                } else {
                    parts.push(TENS[t - 2][0].to_string());
                    let (s, k) = ORD_1_19[u];
                    parts.push(decl(s, k, g, c));
                }
            }
        }
    } else {
        // a multiple of a thousand: the lowest non-zero group makes the adjective
        let mut groups = [0u32; 7];
        let mut m = n;
        for slot in groups.iter_mut() {
            *slot = (m % 1000) as u32;
            m /= 1000;
        }
        let mut idx = 1;
        while idx < 6 && groups[idx] == 0 {
            idx += 1;
        }
        let k = groups[idx];
        let mut pow: u64 = 1;
        for _ in 0..(3 * idx) {
            pow = pow.saturating_mul(10);
        }
        let head = n.saturating_sub((k as u64).saturating_mul(pow));
        if head > 0 {
            parts.push(cardinal_words(head, Gender::M, Case::Nom));
        }
        let stem = format!("{}{}", comp_prefix(k), SCALE_ORD[idx - 1]);
        parts.push(decl(&stem, Kind::Hard, g, c));
    }
    parts.join(" ")
}

// ------------------------------------------------------------------------------------ years, dates, times

/// "year" in the case that follows an ordinal: год, года, году, годом.
fn year_noun(c: Case) -> &'static str {
    match c {
        Case::Nom | Case::Acc => "год",
        Case::Gen => "го'да",
        Case::Dat => "году'",
        Case::Ins => "го'дом",
        Case::Prep => "году'",
    }
}

/// "две тысячи двадцать шестой год" (the year as an ordinal with the noun "год" in the same case).
pub(crate) fn year_words(y: u64, c: Case) -> String {
    let cc = if c == Case::Acc { Case::Nom } else { c };
    format!("{} {}", ordinal_words(y, Gender::M, cc), year_noun(c))
}

const MONTHS: [&str; 12] = [
    "января'",
    "февраля'",
    "ма'рта",
    "апре'ля",
    "ма'я",
    "ию'ня",
    "ию'ля",
    "а'вгуста",
    "сентября'",
    "октября'",
    "ноября'",
    "декабря'",
];

/// The genitive of a month (1..=12).
pub(crate) fn month_gen(m: u64) -> Option<&'static str> {
    if (1..=12).contains(&m) {
        Some(MONTHS[(m - 1) as usize])
    } else {
        None
    }
}

/// The month number of a genitive month name written without stress marks (for "31 декабря").
pub(crate) fn month_from_word(w: &str) -> Option<u64> {
    let names = [
        "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря",
    ];
    names.iter().position(|n| *n == w).map(|p| p as u64 + 1)
}

/// A full date: the day as a neuter ordinal in `c` (nominative: "тридцать первое"), the month in the genitive and,
/// when a year is given, the year as a genitive ordinal with "года".
pub(crate) fn date_words(d: u64, m: u64, y: Option<u64>, c: Case) -> Option<String> {
    if !(1..=31).contains(&d) {
        return None;
    }
    let mw = month_gen(m)?;
    let mut s = format!("{} {}", ordinal_words(d, Gender::N, c), mw);
    if let Some(y) = y {
        s.push(' ');
        s.push_str(&ordinal_words(y, Gender::M, Case::Gen));
        s.push_str(" го'да");
    }
    Some(s)
}

/// "десять часов тридцать минут" (the minutes only when not zero; seconds when given).
pub(crate) fn time_words(h: u64, m: u64, s: Option<u64>) -> Option<String> {
    if h > 99 || m > 59 {
        return None;
    }
    let mut out = format!("{} {}", cardinal_words(h, Gender::M, Case::Nom), plural_form(h, ["ча'с", "часа'", "часо'в"]));
    let sec = s.unwrap_or(0);
    if m > 0 || sec > 0 {
        out.push_str(&format!(" {} {}", cardinal_words(m, Gender::F, Case::Nom), plural_form(m, ["мину'та", "мину'ты", "мину'т"])));
    }
    if let Some(sv) = s {
        if sv > 59 {
            return None;
        }
        if sv > 0 {
            out.push_str(&format!(" {} {}", cardinal_words(sv, Gender::F, Case::Nom), plural_form(sv, ["секу'нда", "секу'нды", "секу'нд"])));
        }
    }
    Some(out)
}

// ------------------------------------------------------------------------------------ decimals and fractions

const DENOMS: [(&str, &str); 6] = [
    ("деся'тая", "деся'тых"),
    ("со'тая", "со'тых"),
    ("ты'сячная", "ты'сячных"),
    ("десятиты'сячная", "десятиты'сячных"),
    ("стоты'сячная", "стоты'сячных"),
    ("миллио'нная", "миллио'нных"),
];

/// "три целых четырнадцать сотых" for 3,14. `None` when a part is not digits or the fraction has more than 6 digits.
pub(crate) fn decimal_words(int_part: &str, frac: &str) -> Option<String> {
    let ip = parse_digits(int_part)?;
    let fv = parse_digits(frac)?;
    let d = frac.len();
    if d == 0 || d > 6 {
        return None;
    }
    let iw = cardinal_words(ip, Gender::F, Case::Nom);
    let whole = if plural_class(ip) == 0 { "це'лая" } else { "це'лых" };
    let fw = cardinal_words(fv, Gender::F, Case::Nom);
    let den = if plural_class(fv) == 0 { DENOMS[d - 1].0 } else { DENOMS[d - 1].1 };
    Some(format!("{} {} {} {}", iw, whole, fw, den))
}

/// A simple fraction "3/4": "три четвёртых", "одна вторая".
pub(crate) fn fraction_words(num: u64, den: u64) -> Option<String> {
    if !(2..=99).contains(&den) || num > 999_999 {
        return None;
    }
    let nw = cardinal_words(num, Gender::F, Case::Nom);
    let dw = if plural_class(num) == 0 { ordinal_words(den, Gender::F, Case::Nom) } else { ordinal_words(den, Gender::P, Case::Gen) };
    Some(format!("{} {}", nw, dw))
}

// ------------------------------------------------------------------------------------ Roman numerals

/// The value of a Roman numeral written in capitals (I V X L C D M); `None` when it is not a well formed one up to 3999.
pub(crate) fn roman_value(s: &str) -> Option<u64> {
    if s.is_empty() || s.len() > 15 {
        return None;
    }
    let mut total: i64 = 0;
    let mut prev: i64 = 0;
    for ch in s.chars().rev() {
        let v: i64 = match ch {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'D' => 500,
            'M' => 1000,
            _ => return None,
        };
        if v < prev {
            total -= v;
        } else {
            total += v;
        }
        prev = v;
    }
    if !(1..=3999).contains(&total) {
        return None;
    }
    // a well formed numeral writes back to the same text
    if roman_text(total as u64) == s {
        Some(total as u64)
    } else {
        None
    }
}

fn roman_text(mut n: u64) -> String {
    let table: [(u64, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut s = String::new();
    for (v, t) in table.iter() {
        while n >= *v {
            s.push_str(t);
            n -= *v;
        }
    }
    s
}
