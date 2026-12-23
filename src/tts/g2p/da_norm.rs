//! Text normalisation for Danish: lowercase, composition of the Latin letters of the language (no
//! crate), quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates, units,
//! abbreviations and symbols written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and `\u{e6} \u{f8} \u{e5}`), spaces, hyphens
//! inside words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n`
//! for a paragraph break. Everything else is dropped (letters of other scripts and emoji are not
//! read). Apostrophes are dropped ("Lars's" is read as "larss").
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a URL is read piece by piece ("eksempel punktum dk"), "www" as "dobbelt-ve" three times; an
//!   e-mail address as "navn snabel-a eksempel punktum dk"; at most 40 pieces of one address;
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - the dot after a number before a month name or a word like "gang" or "plads" is an ordinal
//!   ("1. maj" is "f\u{f8}rste maj"); a four-digit number from 1100 to 1999 after "i", "fra", "til",
//!   "siden", "\u{e5}r" ... is a year ("nitten hundrede og nioghalvfems");
//! - "kl. 10.30" and "10:30" are "ti tredive" ("klokken" comes from "kl"); "100,-" is "hundrede kroner";
//! - the period after an abbreviation is not a sentence end, except for "osv", "etc", "m.m", "m.fl", "o.l", "mv";
//! - a unit is read only right after a number ("5 m" is "fem meter", a lone "m" stays "m");
//! - a number with a plus sign or a leading zero (and 9 or more digits) is read digit by digit
//!   (telephone numbers); a range "10-20" is "ti til tyve".

use super::da_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural, neuter) of the units read after a number.
const UNITS: &[(&str, &str, &str, bool)] = &[
    ("kg", "kilo", "kilo", true),
    ("g", "gram", "gram", true),
    ("mg", "milligram", "milligram", true),
    ("km", "kilometer", "kilometer", false),
    ("m", "meter", "meter", false),
    ("cm", "centimeter", "centimeter", false),
    ("mm", "millimeter", "millimeter", false),
    ("l", "liter", "liter", false),
    ("ml", "milliliter", "milliliter", false),
    ("dl", "deciliter", "deciliter", false),
    ("h", "time", "timer", false),
    ("min", "minut", "minutter", true),
    ("s", "sekund", "sekunder", true),
    ("km/t", "kilometer i timen", "kilometer i timen", false),
    ("km/h", "kilometer i timen", "kilometer i timen", false),
    ("m2", "kvadratmeter", "kvadratmeter", false),
    ("m\u{b2}", "kvadratmeter", "kvadratmeter", false),
    ("\u{b0}c", "grad celsius", "grader celsius", false),
    ("\u{ba}c", "grad celsius", "grader celsius", false),
    ("pct", "procent", "procent", false),
    ("stk", "styk", "styk", false),
    ("%", "procent", "procent", false),
];

/// Abbreviations read without a number (the dot is dropped before the lookup).
const ABBR: &[(&str, &str)] = &[
    ("f.eks", "for eksempel"),
    ("fx", "for eksempel"),
    ("osv", "og s\u{e5} videre"),
    ("bl.a", "blandt andet"),
    ("dvs", "det vil sige"),
    ("m.fl", "med flere"),
    ("m.m", "med mere"),
    ("mv", "med videre"),
    ("o.l", "og lignende"),
    ("ca", "cirka"),
    ("pga", "p\u{e5} grund af"),
    ("evt", "eventuelt"),
    ("jf", "j\u{e6}vnf\u{f8}r"),
    ("nr", "nummer"),
    ("tlf", "telefon"),
    ("ifm", "i forbindelse med"),
    ("mht", "med hensyn til"),
    ("kl", "klokken"),
    ("inkl", "inklusive"),
    ("ekskl", "eksklusive"),
    ("hr", "herr"),
    ("dr", "doktor"),
    ("prof", "professor"),
    ("mio", "millioner"),
    ("mia", "milliarder"),
    ("etc", "et cetera"),
    ("vs", "versus"),
    ("jr", "junior"),
    ("sr", "senior"),
    ("stk", "styk"),
    ("afd", "afdeling"),
    ("kap", "kapitel"),
    ("nb", "nota bene"),
    ("kr", "kroner"),
    ("dkk", "kroner"),
];

/// The abbreviations after which a period still ends the sentence.
const KEEP_PERIOD: &[&str] = &["osv", "etc", "m.m", "m.fl", "o.l", "mv"];

/// The words after "1." that make the dot an ordinal mark (besides the months).
const ORD_FOLLOW: &[&str] = &[
    "gang", "plads", "klasse", "sal", "verdenskrig", "r\u{e6}kke", "periode", "division", "kvartal", "halvleg", "etage", "omgang", "runde", "udgave", "oplag", "dag", "sektion", "kapitel",
];

/// The words after which a four-digit number is a year.
const YEAR_AFTER: &[&str] = &["\u{e5}r", "i", "fra", "til", "siden", "f\u{f8}r", "efter", "omkring", "indtil", "medio", "ultimo", "af", "ca", "cirka"];

/// A symbol token and its words.
const SYMBOLS: &[(char, &str)] = &[
    ('&', "og"),
    ('+', "plus"),
    ('=', "lig med"),
    ('%', "procent"),
    ('@', "snabel-a"),
    ('/', "skr\u{e5}streg"),
    ('\\', "omvendt skr\u{e5}streg"),
    ('$', "dollar"),
    ('\u{20ac}', "euro"),
    ('\u{a3}', "pund"),
    ('\u{a5}', "yen"),
    ('\u{b0}', "grader"),
    ('<', "mindre end"),
    ('>', "st\u{f8}rre end"),
    ('*', "stjerne"),
    ('#', "havel\u{e5}ge"),
    ('_', "understreg"),
    ('\u{a7}', "paragraf"),
    ('\u{a9}', "copyright"),
];

fn currency_of(sym: &str) -> Option<num::Currency> {
    match sym {
        "kr" | "dkk" => Some(("krone", "kroner", "\u{f8}re", "\u{f8}re", false)),
        "\u{20ac}" | "eur" | "euro" => Some(("euro", "euro", "cent", "cent", false)),
        "$" | "usd" => Some(("dollar", "dollar", "cent", "cent", false)),
        "\u{a3}" | "gbp" => Some(("pund", "pund", "penny", "pence", true)),
        _ => None,
    }
}

/// A combining mark put on the letter before it (a + ring = \u{e5}); the other marks are dropped.
fn compose(base: char, mark: char) -> Option<char> {
    match (base, mark) {
        ('a', '\u{30a}') => Some('\u{e5}'),
        ('a', '\u{308}') => Some('\u{e6}'),
        ('o', '\u{308}') => Some('\u{f8}'),
        ('u', '\u{308}') => Some('y'),
        _ => None,
    }
}

/// A precomposed letter of another language or an accent variant, folded to the Danish set.
fn fold(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{e9}' | '\u{e8}' | '\u{ea}' | '\u{eb}' => "e",
        '\u{e1}' | '\u{e0}' | '\u{e2}' | '\u{e3}' => "a",
        '\u{e4}' => "\u{e6}",
        '\u{f6}' | '\u{153}' => "\u{f8}",
        '\u{fc}' | '\u{ff}' | '\u{fd}' => "y",
        '\u{ef}' | '\u{ed}' | '\u{ec}' | '\u{ee}' => "i",
        '\u{f3}' | '\u{f2}' | '\u{f4}' | '\u{f5}' => "o",
        '\u{fa}' | '\u{f9}' | '\u{fb}' => "u",
        '\u{e7}' => "s",
        '\u{f1}' => "n",
        '\u{df}' => "ss",
        '\u{f0}' => "d",
        '\u{fe}' => "t",
        _ => return None,
    })
}

fn push_composed(out: &mut Vec<char>, c: char) {
    if ('\u{300}'..='\u{36f}').contains(&c) {
        if let Some(&b) = out.last() {
            if let Some(x) = compose(b, c) {
                let l = out.len();
                out[l - 1] = x;
            }
        }
        return;
    }
    if let Some(s) = fold(c) {
        out.extend(s.chars());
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
            push_composed(&mut out, lc);
        }
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, '\u{e6}' | '\u{f8}' | '\u{e5}')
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

/// Whitespace-separated chunks; quotes and apostrophes vanish, brackets and dashes become tokens of
/// their own, two or more line breaks become the paragraph token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for &c in chars.iter() {
        match c {
            '\'' | '\u{2019}' | '\u{2018}' | '"' | '`' | '\u{201c}' | '\u{201d}' | '\u{ab}' | '\u{bb}' | '\u{201e}' => continue,
            '(' | ')' | '[' | ']' | '{' | '}' => {
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push(",".to_string());
                in_ws = false;
                continue;
            }
            '\u{2013}' | '\u{2014}' => {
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
            '\u{2212}' => {
                cur.push('-');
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

/// (core, trailing pause marks without repeats). A trailing ",-" (as in "100,-") stays in the core.
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() && matches!(ch[a], '-' | '*' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\' | '<' | '>' | '\u{bf}' | '\u{a1}') {
        a += 1;
    }
    let mut b = ch.len();
    let keep_comma_dash = b >= a + 3 && ch[b - 1] == '-' && ch[b - 2] == ',' && ch[b - 3].is_ascii_digit();
    if !keep_comma_dash {
        while b > a && (is_pause_char(ch[b - 1]) || matches!(ch[b - 1], '-' | '*' | '_' | '~' | '^' | '|' | '\\')) {
            b -= 1;
        }
    }
    let core: String = ch[a..b].iter().collect();
    let mut trail = String::new();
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

/// `10:30` (or `10.30` after "kl"): (hour, minute).
fn parse_time(core: &str, dot_ok: bool) -> Option<(u64, u64)> {
    let ch: Vec<char> = core.chars().collect();
    let mut i = 0;
    while i < ch.len() && ch[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i > 2 || i >= ch.len() || !(ch[i] == ':' || (ch[i] == '.' && dot_ok)) {
        return None;
    }
    let h: u64 = ch[..i].iter().collect::<String>().parse().ok()?;
    let rest: String = ch[i + 1..].iter().collect();
    if rest.len() == 2 && is_digit_str(&rest) {
        return Some((h, rest.parse().ok()?));
    }
    None
}

fn unit_entry(abbr: &str) -> Option<&'static (&'static str, &'static str, &'static str, bool)> {
    UNITS.iter().find(|(a, _, _, _)| *a == abbr)
}

/// The number words followed by the unit ("et kilo", "to kilo", "en time", "tre timer").
fn with_unit(one: bool, words: &str, abbr: &str) -> Option<String> {
    let (_, s, p, neuter) = unit_entry(abbr)?;
    let w = if *neuter { num::with_gender(words, true) } else { words.to_string() };
    Some(format!("{} {}", w, if one { *s } else { *p }))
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

fn symbol_words(c: char) -> Option<&'static str> {
    SYMBOLS.iter().find(|(s, _)| *s == c).map(|(_, w)| *w)
}

fn number_or_digits(s: &str) -> String {
    num::number_words(s).unwrap_or_else(|| num::digits_words(s))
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
            if let Some(w) = symbol_words(c) {
                add(&mut res, w);
            } else if is_pause_char(c) && c != '\u{2014}' {
                punct(&mut res, c);
            }
        }
        i += 1;
    }
    flush_word(&mut res, &mut word);
    flush_digits(&mut res, &mut digits);
    res
}

fn flush_word(res: &mut String, word: &mut String) {
    if !word.is_empty() {
        let w = word.trim_end_matches('-').to_string();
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
        add(res, &number_or_digits(d));
        d.clear();
    }
}

fn flush_run(out: &mut Vec<String>, run: &mut String, kind: &mut u8) {
    if run.is_empty() {
        return;
    }
    if *kind == 2 {
        out.push(number_or_digits(run));
    } else if run.as_str() == "www" {
        out.push("dobbelt-ve dobbelt-ve dobbelt-ve".to_string());
    } else {
        out.push(run.clone());
    }
    run.clear();
    *kind = 0;
}

/// The pieces of an address (URL or e-mail) as words: letters and digits are read, the separators
/// are named. At most 40 pieces.
fn address_words(s: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut run = String::new();
    let mut kind = 0u8; // 1 letters, 2 digits
    for c in s.chars() {
        if out.len() >= 40 {
            break;
        }
        if is_letter(c) {
            if kind == 2 {
                flush_run(&mut out, &mut run, &mut kind);
            }
            run.push(c);
            kind = 1;
        } else if c.is_ascii_digit() {
            if kind == 1 {
                flush_run(&mut out, &mut run, &mut kind);
            }
            run.push(c);
            kind = 2;
        } else {
            flush_run(&mut out, &mut run, &mut kind);
            let w = match c {
                '.' => "punktum",
                '/' => "skr\u{e5}streg",
                '-' => "bindestreg",
                '_' => "understreg",
                '@' => "snabel-a",
                '?' => "sp\u{f8}rgsm\u{e5}lstegn",
                '=' => "lig med",
                '&' => "og",
                ':' => "kolon",
                '#' => "havel\u{e5}ge",
                '+' => "plus",
                _ => "",
            };
            if !w.is_empty() {
                out.push(w.to_string());
            }
        }
    }
    flush_run(&mut out, &mut run, &mut kind);
    out.join(" ")
}

fn date_parts(core: &str) -> Option<String> {
    for sep in ['/', '.', '-'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() != 3 || !parts.iter().all(|p| is_digit_str(p) && p.len() <= 4) {
            continue;
        }
        let v: Vec<u64> = parts.iter().map(|p| p.parse::<u64>().unwrap_or(0)).collect();
        if parts[0].len() == 4 && sep == '-' && parts[1].len() <= 2 && parts[2].len() <= 2 {
            if let Some(w) = num::date_words(v[2], v[1], v[0]) {
                return Some(w);
            }
            continue;
        }
        if parts[0].len() <= 2 && parts[1].len() <= 2 && (parts[2].len() == 2 || parts[2].len() == 4) {
            if let Some(w) = num::date_words(v[0], v[1], v[2]) {
                return Some(w);
            }
        }
    }
    // day and month only: 24/12
    if let Some((a, b)) = core.split_once('/') {
        if is_digit_str(a) && is_digit_str(b) && a.len() <= 2 && b.len() <= 2 {
            let d = a.parse::<u64>().unwrap_or(0);
            let m = b.parse::<u64>().unwrap_or(0);
            if let Some(w) = num::day_month_words(d, m) {
                return Some(w);
            }
        }
    }
    None
}

fn is_phone_like(core: &str) -> bool {
    let digits = core.chars().filter(|c| c.is_ascii_digit()).count();
    if digits < 8 || !core.chars().all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '/')) {
        return false;
    }
    core.starts_with('0') || core.starts_with('+') || (digits >= 8 && core.chars().all(|c| c.is_ascii_digit()))
}

fn currency_words_of(amount: &str, sym: &str) -> Option<String> {
    let cur = currency_of(sym)?;
    if !amount.chars().next().map_or(false, |c| c.is_ascii_digit()) {
        return None;
    }
    num::currency_words(amount, cur)
}

/// One token (its core, without the marks around it) as words. `prev` and `next` are the cores of
/// the neighbours; the second value is how many following tokens were used (0 or 1).
fn handle(core: &str, prev: &str, next: Option<&str>) -> (String, usize) {
    if core.is_empty() {
        return (String::new(), 0);
    }
    let ch: Vec<char> = core.chars().collect();
    if core.contains("://") {
        let rest = core.split_once("://").map(|x| x.1).unwrap_or("");
        return (address_words(rest), 0);
    }
    if core.starts_with("www.") {
        return (address_words(core), 0);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return (address_words(core), 0);
        }
    }
    // hashtag
    if ch.len() > 1 && ch[0] == '#' && ch[1..].iter().all(|c| is_letter(*c) || c.is_ascii_digit()) {
        let rest: Vec<char> = ch[1..].to_vec();
        return (format!("havel\u{e5}ge {}", general(&rest)), 0);
    }
    // an abbreviation ("kr. 100" is an amount)
    if !ch[0].is_ascii_digit() {
        if core == "kr" || core == "dkk" {
            if let Some(nx) = next {
                if let Some(w) = currency_words_of(nx, "kr") {
                    return (w, 1);
                }
            }
        }
        if let Some((_, full)) = ABBR.iter().find(|(a, _)| *a == core) {
            return (full.to_string(), 0);
        }
    }
    // money: a symbol before the amount ("\u{20ac}12,50", "$ 3")
    for sym in ["\u{20ac}", "$", "\u{a3}"] {
        if let Some(rest) = core.strip_prefix(sym) {
            if !rest.is_empty() {
                if let Some(w) = currency_words_of(rest, sym) {
                    return (w, 0);
                }
            } else if let Some(nx) = next {
                if let Some(w) = currency_words_of(nx, sym) {
                    return (w, 1);
                }
            }
        }
    }
    // "100,-" is an amount in kroner
    if let Some(amount) = core.strip_suffix(",-") {
        if let Some(w) = currency_words_of(amount, "kr") {
            return (w, 0);
        }
    }
    // dates 31/12/2026
    if let Some(w) = date_parts(core) {
        return (w, 0);
    }
    // phone-like digit strings
    if is_phone_like(core) {
        let w = num::digits_words(core);
        return (if core.starts_with('+') { format!("plus {}", w) } else { w }, 0);
    }
    if core.starts_with('+') && ch.len() > 1 && ch[1..].iter().all(|c| c.is_ascii_digit()) {
        let digits: String = ch[1..].iter().collect();
        let w = if digits.len() <= 3 && !digits.starts_with('0') { number_or_digits(&digits) } else { num::digits_words(&digits) };
        return (format!("plus {}", w), 0);
    }
    // times 10:30, kl. 10.30
    if let Some((h, m)) = parse_time(core, prev == "kl") {
        if let Some(w) = num::time_words(h, m) {
            return (w, 0);
        }
    }
    // percent
    if let Some(p) = core.strip_suffix('%') {
        if let Some(w) = num::number_words(p) {
            return (format!("{} procent", w), 0);
        }
    }
    // a degree sign: 20\u{b0}
    if let Some(p) = core.strip_suffix('\u{b0}') {
        if is_digit_str(p) {
            return (format!("{} grader", number_or_digits(p)), 0);
        }
    }
    // currency after the amount: 12,50\u{20ac}
    for sym in ["\u{20ac}", "$", "\u{a3}"] {
        if let Some(amount) = core.strip_suffix(sym) {
            if !amount.is_empty() && amount.chars().next().map_or(false, |c| c.is_ascii_digit()) {
                if let Some(w) = currency_words_of(amount, sym) {
                    return (w, 0);
                }
            }
        }
    }
    // a range 10-20
    if let Some((a, b)) = core.split_once('-') {
        if is_digit_str(a) && is_digit_str(b) {
            return (format!("{} til {}", number_or_digits(a), number_or_digits(b)), 0);
        }
    }
    // a year after a preposition
    if is_digit_str(core) && core.len() == 4 && YEAR_AFTER.contains(&prev) {
        if let Ok(y) = core.parse::<u64>() {
            if let Some(w) = num::year_words(y) {
                return (w, 0);
            }
        }
    }
    // numbers, with a unit or a currency after them
    if ch[0].is_ascii_digit() {
        let k = num_prefix(&ch);
        let numeric: String = ch[..k].iter().collect();
        let suffix: String = ch[k..].iter().collect();
        if let Some(w) = num::number_words(&numeric) {
            let one = num::whole_value(&numeric) == Some(1);
            if suffix.is_empty() {
                if let Some(nx) = next {
                    if currency_of(nx).is_some() {
                        if let Some(cw) = currency_words_of(&numeric, nx) {
                            return (cw, 1);
                        }
                    }
                    if unit_entry(nx).is_some() {
                        if let Some(r) = with_unit(one, &w, nx) {
                            return (r, 1);
                        }
                    }
                }
                return (w, 0);
            }
            if currency_of(&suffix).is_some() {
                if let Some(cw) = currency_words_of(&numeric, &suffix) {
                    return (cw, 0);
                }
            }
            if unit_entry(&suffix).is_some() {
                if let Some(r) = with_unit(one, &w, &suffix) {
                    return (r, 0);
                }
            }
        }
    }
    // a single symbol
    if ch.len() == 1 {
        if let Some(w) = symbol_words(ch[0]) {
            return (w.to_string(), 0);
        }
    }
    (general(&ch), 0)
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokens(chars);
    let mut out = String::new();
    let mut prev_core = String::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "\n" {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            prev_core.clear();
            i += 1;
            continue;
        }
        // a minus sign right before a number
        let mut tok: &str = &toks[i];
        let mut neg = false;
        if tok.starts_with('-') && tok.chars().nth(1).map_or(false, |c| c.is_ascii_digit()) {
            neg = true;
            tok = &tok[1..];
        }
        let (core, mut trail0) = split_token(tok);
        let next_core = toks.get(i + 1).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0);
        // "1. maj": the dot after a short number is an ordinal mark
        let mut ordinal_words: Option<String> = None;
        if is_digit_str(&core) && core.len() <= 3 && trail0.starts_with('.') && !neg {
            if let Some(nx) = next_core.as_deref() {
                if num::month_number(nx).is_some() || ORD_FOLLOW.contains(&nx) {
                    if let Ok(n) = core.parse::<u64>() {
                        if n >= 1 {
                            ordinal_words = num::ordinal(n);
                        }
                    }
                }
            }
        }
        let (mut words, used) = match ordinal_words {
            Some(w) => {
                trail0.remove(0);
                (w, 0)
            }
            None => handle(&core, &prev_core, next_core.as_deref()),
        };
        // a symbol that `split_token` trims away (* _ \ < >) is read when it stands alone
        if core.is_empty() && !neg && tok.chars().count() == 1 {
            if let Some(c) = tok.chars().next() {
                if let Some(w) = symbol_words(c) {
                    words = w.to_string();
                }
            }
        }
        if neg && !words.is_empty() {
            words = format!("minus {}", words);
        }
        let mut trail = if used == 0 { trail0 } else { split_token(&toks[i + used]).1 };
        if used == 0 && ABBR.iter().any(|(a, _)| *a == core) && !KEEP_PERIOD.contains(&core.as_str()) && trail.starts_with('.') {
            trail.remove(0);
        }
        if toks[i + used] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
            }
            if !out.is_empty() {
                out.push('\u{2014}');
            }
            i += 1 + used;
            continue;
        }
        add_piece(&mut out, &words);
        for c in trail.chars() {
            if !words.is_empty() || !out.is_empty() {
                punct(&mut out, c);
            }
        }
        prev_core = core;
        i += 1 + used;
    }
    out.trim().to_string()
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
