//! Text normalisation for Swedish: lowercase, NFC composition of the Latin letters of the language
//! (no crate), quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates,
//! units and abbreviations written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and the Swedish and a few other accented
//! letters), spaces, hyphens inside words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as
//! a token of its own and `\n` for a paragraph break. Everything else is dropped (documented:
//! letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a URL becomes the word "l\u{e4}nk" and an e-mail address "e-postadress";
//! - the decimal sign is the comma; a dot is a thousands separator when every group after it has
//!   exactly three digits (1.234), else a decimal point (3.14); `12 345` (a space and three digits)
//!   is one number;
//! - a four-digit number from 1100 to 1999 without separators is read in hundreds (a year);
//! - `en` (common gender) or `ett` (neuter) for the number one comes from the next word (a unit
//!   table and a short list of neuter nouns; anything else is common gender; a number with no
//!   word after it is neuter);
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - the period after an abbreviation is not a sentence end, except for a few that end sentences
//!   (osv, m.fl, etc);
//! - a unit is read only right after a number ("5 m" is "fem meter", a lone "m" stays "m").

use super::sv_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural, common gender) read after a number.
const UNITS: &[(&str, &str, &str, bool)] = &[
    ("kg", "kilogram", "kilogram", false),
    ("g", "gram", "gram", false),
    ("mg", "milligram", "milligram", false),
    ("km", "kilometer", "kilometer", true),
    ("m", "meter", "meter", true),
    ("cm", "centimeter", "centimeter", true),
    ("mm", "millimeter", "millimeter", true),
    ("l", "liter", "liter", true),
    ("dl", "deciliter", "deciliter", true),
    ("cl", "centiliter", "centiliter", true),
    ("ml", "milliliter", "milliliter", true),
    ("h", "timme", "timmar", true),
    ("tim", "timme", "timmar", true),
    ("min", "minut", "minuter", true),
    ("s", "sekund", "sekunder", true),
    ("kr", "krona", "kronor", true),
    ("sek", "krona", "kronor", true),
    ("eur", "euro", "euro", true),
    ("usd", "dollar", "dollar", true),
    ("gbp", "pund", "pund", false),
    ("\u{20ac}", "euro", "euro", true),
    ("$", "dollar", "dollar", true),
    ("\u{a3}", "pund", "pund", false),
    ("\u{f6}re", "\u{f6}re", "\u{f6}re", true),
    ("st", "styck", "stycken", false),
    ("%", "procent", "procent", true),
    ("km/h", "kilometer i timmen", "kilometer i timmen", true),
    ("m/s", "meter per sekund", "meter per sekund", true),
    ("\u{b0}c", "grad celsius", "grader celsius", true),
    ("\u{b0}", "grad", "grader", true),
    ("kw", "kilowatt", "kilowatt", true),
    ("hz", "hertz", "hertz", true),
    ("gb", "gigabyte", "gigabyte", true),
    ("mb", "megabyte", "megabyte", true),
    ("m2", "kvadratmeter", "kvadratmeter", true),
    ("m\u{b2}", "kvadratmeter", "kvadratmeter", true),
    ("ha", "hektar", "hektar", true),
];

const CURRENCY: &[&str] = &["kr", "sek", "eur", "usd", "gbp", "\u{20ac}", "$", "\u{a3}"];

/// Abbreviations read without a number (the final dot is dropped before the lookup).
const ABBR: &[(&str, &str)] = &[
    ("t.ex", "till exempel"),
    ("osv", "och s\u{e5} vidare"),
    ("o.s.v", "och s\u{e5} vidare"),
    ("bl.a", "bland annat"),
    ("m.fl", "med flera"),
    ("mfl", "med flera"),
    ("m.m", "med mera"),
    ("dvs", "det vill s\u{e4}ga"),
    ("d.v.s", "det vill s\u{e4}ga"),
    ("ca", "cirka"),
    ("c:a", "cirka"),
    ("kl", "klockan"),
    ("hr", "herr"),
    ("fr.o.m", "fr\u{e5}n och med"),
    ("t.o.m", "till och med"),
    ("resp", "respektive"),
    ("tel", "telefon"),
    ("nr", "nummer"),
    ("ev", "eventuellt"),
    ("inkl", "inklusive"),
    ("exkl", "exklusive"),
    ("jfr", "j\u{e4}mf\u{f6}r"),
    ("pga", "p\u{e5} grund av"),
    ("ang", "ang\u{e5}ende"),
    ("dr", "doktor"),
    ("prof", "professor"),
    ("sid", "sida"),
    ("f.d", "f\u{f6}re detta"),
    ("fd", "f\u{f6}re detta"),
    ("ex", "exempel"),
    ("m.a.o", "med andra ord"),
    ("s.k", "s\u{e5} kallad"),
    ("o.d", "och dylikt"),
    ("dyl", "dylikt"),
    ("etc", "etcetera"),
    ("kap", "kapitel"),
    ("f.kr", "f\u{f6}re kristus"),
    ("e.kr", "efter kristus"),
];

/// The abbreviations after which a dot may end the sentence: the dot is kept.
const END_ABBR: &[&str] = &["osv", "o.s.v", "m.fl", "mfl", "m.m", "etc", "dyl", "o.d"];

/// Neuter nouns (a number one before them is `ett`); every other noun is taken as common gender.
const NEUTER: &[&str] = &[
    "\u{e5}r", "barn", "hus", "ord", "\u{e4}gg", "\u{f6}ga", "\u{f6}ra", "\u{e4}pple", "tr\u{e4}d", "land", "rum", "f\u{f6}nster", "bord", "br\u{f6}d", "brev", "k\u{f6}k", "golv", "tak", "ljus", "hj\u{e4}rta", "namn", "svar", "hav", "berg", "djur", "t\u{e5}g",
    "flygplan", "paket", "m\u{f6}te", "glas", "papper", "exempel", "problem", "system", "jobb", "spel", "liv", "pris", "v\u{e4}rde", "datum", "kort", "kapitel", "stycke", "st\u{e4}lle", "\u{f6}gonblick", "s\u{e4}tt", "m\u{e5}l", "slag", "steg", "lag",
];

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{301}') => '\u{e1}',
        ('a', '\u{300}') => '\u{e0}',
        ('a', '\u{302}') => '\u{e2}',
        ('a', '\u{30a}') => '\u{e5}',
        ('a', '\u{308}') => '\u{e4}',
        ('o', '\u{308}') => '\u{f6}',
        ('o', '\u{301}') => '\u{f3}',
        ('o', '\u{302}') => '\u{f4}',
        ('e', '\u{301}') => '\u{e9}',
        ('e', '\u{300}') => '\u{e8}',
        ('e', '\u{302}') => '\u{ea}',
        ('e', '\u{308}') => '\u{eb}',
        ('u', '\u{308}') => '\u{fc}',
        ('u', '\u{301}') => '\u{fa}',
        ('i', '\u{308}') => '\u{ef}',
        ('i', '\u{301}') => '\u{ed}',
        ('y', '\u{301}') => '\u{fd}',
        ('n', '\u{303}') => '\u{f1}',
        ('c', '\u{327}') => '\u{e7}',
        _ => return None,
    })
}

fn push_composed(out: &mut Vec<char>, c: char) {
    if ('\u{300}'..='\u{36f}').contains(&c) {
        // a combining mark: merge it into the previous letter when the pair exists, else drop it
        if let Some(&b) = out.last() {
            if let Some(x) = compose(b, c) {
                let l = out.len();
                out[l - 1] = x;
            }
        }
        return;
    }
    out.push(c);
}

/// Lowercase and compose; refuses a text above `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        for lc in c.to_lowercase() {
            // the minus sign is a hyphen
            push_composed(&mut out, if lc == '\u{2212}' { '-' } else { lc });
        }
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase()
        || matches!(
            c,
            '\u{e5}' | '\u{e4}' | '\u{f6}' | '\u{e9}' | '\u{e8}' | '\u{ea}' | '\u{eb}' | '\u{fc}' | '\u{e1}' | '\u{e0}' | '\u{e2}' | '\u{f3}' | '\u{f2}' | '\u{f4}' | '\u{f8}' | '\u{e6}' | '\u{f1}' | '\u{e7}' | '\u{ef}' | '\u{ed}' | '\u{ee}' | '\u{fa}' | '\u{f9}' | '\u{fd}' | '\u{df}'
        )
}

fn finish_token(toks: &mut Vec<String>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    if cur.chars().all(|c| c == '-') {
        toks.push("\u{2014}".to_string());
        cur.clear();
    } else {
        toks.push(std::mem::take(cur));
    }
}

/// Whitespace-separated chunks; quotes vanish, brackets and dashes become tokens of their own,
/// two or more line breaks become the paragraph token "\n". An en dash between two digits is a
/// hyphen (a range).
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    let n = chars.len();
    for idx in 0..n {
        let c = chars[idx];
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '"' | '\'' | '`' | '\u{ab}' | '\u{bb}' => continue,
            '(' | ')' | '[' | ']' | '{' | '}' => {
                // a paragraph break right before this mark is kept (a second pass sees the dash or bracket the first pass produced)
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push(",".to_string());
                in_ws = false;
                continue;
            }
            '\u{2013}' | '\u{2014}' => {
                let prev_digit = cur.chars().last().map_or(false, |p| p.is_ascii_digit());
                let next_digit = idx + 1 < n && chars[idx + 1].is_ascii_digit();
                if c == '\u{2013}' && prev_digit && next_digit {
                    cur.push('-');
                    continue;
                }
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push("\u{2014}".to_string());
                in_ws = false;
                continue;
            }
            '\u{2026}' => {
                cur.push('.');
                continue;
            }
            _ => {}
        }
        if c.is_whitespace() {
            if !in_ws {
                finish_token(&mut toks, &mut cur);
                in_ws = true;
                nl = 0;
            }
            if c == '\n' {
                nl += 1;
            }
        } else {
            if in_ws {
                if nl >= 2 {
                    toks.push("\n".to_string());
                }
                in_ws = false;
            }
            if c.is_control() {
                finish_token(&mut toks, &mut cur);
                continue;
            }
            cur.push(c);
        }
    }
    finish_token(&mut toks, &mut cur);
    toks
}

fn is_pause_char(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '?' | '!' | '\u{2014}')
}

/// (core, trailing pause marks without repeats)
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() && matches!(ch[a], '-' | '*' | '#' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\' | '<' | '>' | '\u{bf}' | '\u{a1}') {
        a += 1;
    }
    let mut b = ch.len();
    while b > a && (is_pause_char(ch[b - 1]) || matches!(ch[b - 1], '-' | '*' | '#' | '_' | '~' | '^' | '|' | '\\')) {
        b -= 1;
    }
    let core: String = ch[a..b].iter().collect();
    let mut trail = String::new();
    // the leading marks of a token that is only marks count as its pauses
    let marks: Vec<char> = if a >= b { ch.iter().copied().filter(|c| is_pause_char(*c)).collect() } else { ch[b..].iter().copied().filter(|c| is_pause_char(*c)).collect() };
    for c in marks {
        if !trail.ends_with(c) {
            trail.push(c);
        }
    }
    (core, trail)
}

fn is_digit_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn is_month(w: &str) -> bool {
    num::MONTHS.iter().any(|m| *m == w)
}

/// The length of the numeric prefix (digits, dots, commas) that ends in a digit.
fn num_prefix(ch: &[char]) -> usize {
    let mut end = 0;
    let mut i = 0;
    while i < ch.len() && (ch[i].is_ascii_digit() || ch[i] == '.' || ch[i] == ',') {
        if ch[i].is_ascii_digit() {
            end = i + 1;
        }
        i += 1;
    }
    end
}

/// A written number as (integer digits, decimal digits, had a thousands dot or a decimal dot).
/// `1.234` is 1234; `3.14` is 3,14; `1.234,5` is 1234,5; `None` for anything else.
fn parse_number(s: &str) -> Option<(String, Option<String>, bool)> {
    let first = s.chars().next()?;
    let last = s.chars().last()?;
    if !first.is_ascii_digit() || !last.is_ascii_digit() {
        return None;
    }
    let (ipart, frac): (&str, Option<&str>) = match s.split_once(',') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    if let Some(f) = frac {
        if !is_digit_str(f) {
            return None;
        }
    }
    if ipart.contains('.') {
        let groups: Vec<&str> = ipart.split('.').collect();
        if !groups.iter().all(|g| g.chars().all(|c| c.is_ascii_digit())) {
            return None;
        }
        let thousands = groups.len() >= 2 && !groups[0].is_empty() && groups[0].len() <= 3 && groups[1..].iter().all(|g| g.len() == 3);
        if thousands {
            return Some((groups.concat(), frac.map(|f| f.to_string()), true));
        }
        if frac.is_none() && groups.len() == 2 && !groups[0].is_empty() && !groups[1].is_empty() {
            return Some((groups[0].to_string(), Some(groups[1].to_string()), true));
        }
        return None;
    }
    if !is_digit_str(ipart) {
        return None;
    }
    Some((ipart.to_string(), frac.map(|f| f.to_string()), false))
}

fn lookup_unit(key: &str) -> Option<&'static (&'static str, &'static str, &'static str, bool)> {
    UNITS.iter().find(|u| u.0 == key)
}

fn next_is_common(next: Option<&str>) -> bool {
    match next {
        None => false,
        Some(w) => {
            if let Some(u) = lookup_unit(w) {
                return u.3;
            }
            !NEUTER.iter().any(|n| *n == w)
        }
    }
}

/// An amount with its unit: "tolv kronor femtio \u{f6}re", "ett kilogram", "fem euro".
fn amount_with_unit(int: &str, frac: Option<&str>, u: &(&str, &str, &str, bool)) -> String {
    let (key, sg, pl, common) = *u;
    let is_money = CURRENCY.iter().any(|c| *c == key);
    // a decimal part of zeros after a currency is nothing
    let frac = match frac {
        Some(f) if is_money && f.chars().all(|c| c == '0') => None,
        f => f,
    };
    if (key == "kr" || key == "sek") && frac.map_or(false, |f| f.len() == 2) {
        let f = frac.unwrap_or("00");
        let ore = f.parse::<u64>().unwrap_or(0);
        let k = num::number_text(int, None, true, false);
        let kr_word = if int == "1" { sg } else { pl };
        return format!("{} {} {} \u{f6}re", k, kr_word, num::cardinal(ore, true).unwrap_or_default());
    }
    let one = int == "1" && frac.is_none();
    format!("{} {}", num::number_text(int, frac, common, false), if one { sg } else { pl })
}

fn parse_date(core: &str) -> Option<String> {
    for sep in ['/', '.', '-'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() != 3 || !parts.iter().all(|p| is_digit_str(p) && p.len() <= 4) {
            continue;
        }
        if parts[1].len() > 2 {
            continue;
        }
        let a: u64 = parts[0].parse().ok()?;
        let b: u64 = parts[1].parse().ok()?;
        let c: u64 = parts[2].parse().ok()?;
        let (d, m, y, yd) = if parts[0].len() == 4 && parts[2].len() <= 2 {
            (c, b, a, 4usize)
        } else if parts[0].len() <= 2 && (parts[2].len() == 2 || parts[2].len() == 4) {
            (a, b, c, parts[2].len())
        } else {
            continue;
        };
        if let Some(w) = num::date_words(d, m, y, yd) {
            return Some(w);
        }
    }
    None
}

fn parse_time(core: &str, prev: Option<&str>) -> Option<String> {
    let sep = if core.contains(':') {
        ':'
    } else if core.contains('.') && matches!(prev, Some("klockan") | Some("kl")) {
        '.'
    } else {
        return None;
    };
    let parts: Vec<&str> = core.split(sep).collect();
    if parts.len() < 2 || parts.len() > 3 || !parts.iter().all(|p| is_digit_str(p)) {
        return None;
    }
    if parts[0].len() > 2 || parts[1].len() != 2 || (parts.len() == 3 && parts[2].len() != 2) {
        return None;
    }
    let h: u64 = parts[0].parse().ok()?;
    let m: u64 = parts[1].parse().ok()?;
    let mut s = num::time_words(h, m)?;
    if parts.len() == 3 {
        let sec: u64 = parts[2].parse().ok()?;
        if sec > 59 {
            return None;
        }
        if sec > 0 {
            s.push_str(" och ");
            s.push_str(&num::cardinal(sec, true)?);
            s.push_str(if sec == 1 { " sekund" } else { " sekunder" });
        }
    }
    Some(s)
}

/// `3:e`, `1:a`, `21:a`: the ordinal.
fn parse_ordinal(core: &str) -> Option<String> {
    let (n, suf) = core.split_once(':')?;
    if !is_digit_str(n) || n.len() > 9 || !matches!(suf, "a" | "e" | "de" | "te" | "nde" | "dje") {
        return None;
    }
    num::ordinal(n.parse().ok()?)
}

fn add(res: &mut String, w: &str) {
    if w.is_empty() {
        return;
    }
    if !res.is_empty() && !res.ends_with(' ') {
        res.push(' ');
    }
    res.push_str(w);
}

fn punct(res: &mut String, c: char) {
    if res.is_empty() || res.ends_with(c) {
        return;
    }
    res.push(c);
}

/// A run of digits (with the dots and commas inside it) as words.
fn digit_run_words(d: &str) -> String {
    match parse_number(d) {
        Some((int, frac, _)) => num::number_text(&int, frac.as_deref(), false, false),
        None => {
            let digits: String = d.chars().filter(|c| c.is_ascii_digit()).collect();
            num::digits_words(&digits)
        }
    }
}

fn flush_word(res: &mut String, word: &mut String) {
    if !word.is_empty() {
        let w = word.trim_end_matches('-').to_string();
        // an abbreviation glued to other characters is read in full here too, so that a second pass finds nothing new (idempotence)
        let w = match ABBR.iter().find(|(ab, _)| *ab == w) {
            Some((_, full)) => full.to_string(),
            None => w,
        };
        add(res, &w);
        word.clear();
    }
}

fn flush_digits(res: &mut String, d: &mut String) {
    if !d.is_empty() {
        let w = digit_run_words(d);
        add(res, &w);
        d.clear();
    }
}

/// Anything else: letters stay, digit runs become words, a few symbols are read, the rest is dropped.
fn general(ch: &[char]) -> String {
    let mut res = String::new();
    let mut word = String::new();
    let mut digits = String::new();
    let n = ch.len();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        if is_letter(c) {
            flush_digits(&mut res, &mut digits);
            word.push(c);
        } else if c.is_ascii_digit() {
            flush_word(&mut res, &mut word);
            digits.push(c);
        } else if (c == '.' || c == ',') && !digits.is_empty() && i + 1 < n && ch[i + 1].is_ascii_digit() {
            digits.push(c);
        } else if c == '-' && !word.is_empty() && i + 1 < n && is_letter(ch[i + 1]) {
            if !word.ends_with('-') {
                word.push('-');
            }
        } else {
            flush_word(&mut res, &mut word);
            flush_digits(&mut res, &mut digits);
            match c {
                '&' => add(&mut res, "och"),
                '+' => add(&mut res, "plus"),
                '=' => add(&mut res, "lika med"),
                '%' => add(&mut res, "procent"),
                '@' => add(&mut res, "snabel a"),
                '/' => add(&mut res, "snedstreck"),
                '$' => add(&mut res, "dollar"),
                '\u{20ac}' => add(&mut res, "euro"),
                '\u{a3}' => add(&mut res, "pund"),
                '\u{b0}' => add(&mut res, "grader"),
                '<' => add(&mut res, "mindre \u{e4}n"),
                '>' => add(&mut res, "st\u{f6}rre \u{e4}n"),
                '#' => add(&mut res, "fyrkant"),
                '_' => add(&mut res, "understreck"),
                '\u{a7}' => add(&mut res, "paragraf"),
                c if is_pause_char(c) && c != '\u{2014}' => punct(&mut res, c),
                _ => {}
            }
        }
        i += 1;
    }
    flush_word(&mut res, &mut word);
    flush_digits(&mut res, &mut digits);
    res
}

/// One token (its core, without the marks around it) as words. `next` is the core of the next
/// token and `prev` the core of the previous one; the second value is how many following tokens
/// were used (0 or 1).
fn handle(core: &str, next: Option<&str>, prev: Option<&str>) -> (String, usize) {
    if core.is_empty() {
        return (String::new(), 0);
    }
    let ch: Vec<char> = core.chars().collect();
    if core.contains("://") || core.starts_with("www.") {
        return ("l\u{e4}nk".to_string(), 0);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return ("e-postadress".to_string(), 0);
        }
    }
    // a currency sign in front: euro 5, dollar 5
    if matches!(ch[0], '\u{20ac}' | '$' | '\u{a3}') && ch.len() > 1 {
        let rest: String = ch[1..].iter().collect();
        if let Some((int, frac, _)) = parse_number(&rest) {
            let key = match ch[0] {
                '\u{20ac}' => "eur",
                '$' => "usd",
                _ => "gbp",
            };
            if let Some(u) = lookup_unit(key) {
                return (amount_with_unit(&int, frac.as_deref(), u), 0);
            }
        }
    }
    if ch[0].is_ascii_digit() || ch[0] == '+' {
        if let Some(w) = parse_date(core) {
            return (w, 0);
        }
        if let Some(w) = parse_time(core, prev) {
            return (w, 0);
        }
        if let Some(w) = parse_ordinal(core) {
            return (w, 0);
        }
        // a phone number: a plus and digits, or a long run of digits, one by one
        if ch[0] == '+' && ch.len() > 6 && ch[1..].iter().all(|c| c.is_ascii_digit()) {
            let rest: String = ch[1..].iter().collect();
            return (format!("plus {}", num::digits_words(&rest)), 0);
        }
        if ch.iter().all(|c| c.is_ascii_digit()) && (ch.len() >= 9 || (ch[0] == '0' && ch.len() >= 5)) {
            return (num::digits_words(core), 0);
        }
    }
    // percent: 5%
    if let Some(p) = core.strip_suffix('%') {
        if let Some((int, frac, _)) = parse_number(p) {
            return (format!("{} procent", num::number_text(&int, frac.as_deref(), true, false)), 0);
        }
    }
    // a range: 10-20
    if ch[0].is_ascii_digit() {
        if let Some((l, r)) = core.split_once('-') {
            if let (Some((li, lf, _)), Some((ri, rf, _))) = (parse_number(l), parse_number(r)) {
                if !(li.len() > 1 && li.starts_with('0')) && !(ri.len() > 1 && ri.starts_with('0')) {
                    let lw = num::number_text(&li, lf.as_deref(), false, true);
                    let rw = num::number_text(&ri, rf.as_deref(), next_is_common(next), true);
                    return (format!("{} till {}", lw, rw), 0);
                }
            }
        }
    }
    // numbers, with a unit after them
    if ch[0].is_ascii_digit() {
        let k = num_prefix(&ch);
        let numeric: String = ch[..k].iter().collect();
        let suffix: String = ch[k..].iter().collect();
        if let Some((int, frac, sep)) = parse_number(&numeric) {
            let fr = frac.as_deref();
            let mut unit = None;
            let mut used = 0usize;
            if !suffix.is_empty() {
                unit = lookup_unit(&suffix);
            } else if let Some(nx) = next {
                unit = lookup_unit(nx);
                if unit.is_some() {
                    used = 1;
                }
            }
            if suffix.is_empty() || unit.is_some() {
                if let Some(u) = unit {
                    return (amount_with_unit(&int, fr, u), used);
                }
                // a day number before a month name is an ordinal: 1 maj
                if fr.is_none() && !sep {
                    if let (Some(nx), Ok(d)) = (next, int.parse::<u64>()) {
                        if (1..=31).contains(&d) && is_month(nx) {
                            if let Some(o) = num::ordinal(d) {
                                return (o, 0);
                            }
                        }
                    }
                }
                let year_ok = !sep && suffix.is_empty();
                return (num::number_text(&int, fr, next_is_common(next), year_ok), 0);
            }
        }
    }
    if let Some((_, full)) = ABBR.iter().find(|(a, _)| *a == core) {
        return (full.to_string(), 0);
    }
    (general(&ch), 0)
}

fn add_piece(out: &mut String, words: &str) {
    if words.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(words);
}

/// `-5` is a negative number: (true, "5"); anything else is (false, the token).
fn strip_minus(t: &str) -> (bool, String) {
    let mut it = t.chars();
    if it.next() == Some('-') {
        let rest: String = it.collect();
        if rest.chars().next().map_or(false, |c| c.is_ascii_digit()) {
            return (true, rest);
        }
    }
    (false, t.to_string())
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokens(chars);
    let mut out = String::new();
    let mut i = 0;
    let mut prev_core: Option<String> = None;
    while i < toks.len() {
        if toks[i] == "\n" {
            // two line breaks, so that a second pass sees a paragraph again (idempotence)
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            i += 1;
            continue;
        }
        let (neg, raw) = strip_minus(&toks[i]);
        let (core0, trail0) = split_token(&raw);
        let mut core = core0;
        // thousands written with spaces: 12 345 678
        let mut last = i;
        if is_digit_str(&core) && core.len() <= 3 && !core.starts_with('0') && trail0.is_empty() && !neg {
            let mut j = i + 1;
            let mut merged = core.clone();
            while j < toks.len() && toks[j] != "\n" && !toks[j].starts_with('-') {
                let (c2, tr2) = split_token(&toks[j]);
                if is_digit_str(&c2) && c2.len() == 3 && merged.len() < 12 {
                    merged.push_str(&c2);
                    last = j;
                    j += 1;
                    if !tr2.is_empty() {
                        break;
                    }
                } else {
                    break;
                }
            }
            if last > i {
                core = merged;
            }
        }
        let next_core = toks.get(last + 1).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0);
        let (mut words, used) = handle(&core, next_core.as_deref(), prev_core.as_deref());
        let end_idx = last + used;
        let (_, mut trail) = split_token(&toks[end_idx]);
        if neg && !words.is_empty() {
            words = format!("minus {}", words);
        }
        // the dot of an abbreviation is not a sentence end ("osv." keeps it)
        let is_abbr = ABBR.iter().any(|(a, _)| *a == core);
        let keeps_dot = END_ABBR.iter().any(|a| *a == core);
        if used == 0 && last == i && is_abbr && !keeps_dot && trail.starts_with('.') {
            trail.remove(0);
        }
        // a day number with a dot before a month name (5. maj): the dot belongs to the ordinal
        if used == 0 && is_digit_str(&core) && core.len() <= 2 && trail == "." && next_core.as_deref().map_or(false, is_month) {
            trail.clear();
        }
        if toks[end_idx] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
            }
            if !out.is_empty() {
                out.push('\u{2014}');
            }
            prev_core = Some(core);
            i = end_idx + 1;
            continue;
        }
        add_piece(&mut out, &words);
        for c in trail.chars() {
            if !words.is_empty() || !out.is_empty() {
                punct(&mut out, c);
            }
        }
        prev_core = Some(core);
        i = end_idx + 1;
    }
    out.trim().to_string()
}
