//! Text normalisation of the English front end: numbers, ordinals, years, currency, percentages,
//! times, dates (American order), phone numbers, abbreviations, symbols, acronyms, e-mail
//! addresses and web addresses are written out as words, so that the output holds only words
//! (letters, apostrophes, hyphens) and the pause marks `, ; : . ? ! -` and the newline.
//!
//! The words keep their case (an all-capital word is read letter by letter later, see `en.rs`);
//! numbers and symbols become lowercase words. The function is idempotent: normalising its own
//! output changes nothing.

use super::en_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

enum Item {
    W(String),
    P(char),
}

/// The letters of a word: ASCII letters and the accented Latin-1 letters.
pub fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || (('\u{00C0}'..='\u{00FF}').contains(&c) && c != '\u{00D7}' && c != '\u{00F7}')
}

fn is_alnum(c: char) -> bool {
    is_letter(c) || c.is_ascii_digit()
}

fn at(c: &[char], i: usize) -> char {
    if i < c.len() {
        c[i]
    } else {
        '\0'
    }
}

/// The end of the run of ASCII digits that starts at `i` (`i` itself when there is none).
fn digit_end(c: &[char], i: usize) -> usize {
    let mut e = i;
    while at(c, e).is_ascii_digit() {
        e += 1;
    }
    e
}

fn text_of(c: &[char], a: usize, b: usize) -> String {
    let a = a.min(c.len());
    let b = b.min(c.len()).max(a);
    c[a..b].iter().collect()
}

/// Checks the length and maps the characters of the text to the plain set the normaliser knows.
pub fn clean(text: &str) -> Result<Vec<char>, String> {
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(ERR_TEXT_TOO_LONG.to_string());
    }
    let src: Vec<char> = text.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(src.len());
    for (k, &ch) in src.iter().enumerate() {
        match ch {
            '\u{2018}' | '\u{2019}' | '\u{02BC}' | '`' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{00AB}' | '\u{00BB}' => out.push('"'),
            '\u{2013}' => {
                let p = if k > 0 { src[k - 1] } else { ' ' };
                let n = if k + 1 < src.len() { src[k + 1] } else { ' ' };
                if p.is_ascii_digit() && n.is_ascii_digit() {
                    out.push('-');
                } else {
                    out.push('\u{2014}');
                }
            }
            '\u{2212}' => out.push('-'),
            '\u{00A0}' | '\t' | '\u{3000}' => out.push(' '),
            '\u{2000}'..='\u{200A}' => out.push(' '),
            '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\r' => {}
            '\n' | '\u{2028}' | '\u{2029}' => out.push('\n'),
            _ => {
                if ch.is_control() {
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// the list of items

fn push_w(out: &mut Vec<Item>, s: &str) {
    for part in s.split(' ') {
        if part.is_empty() {
            continue;
        }
        if part == "," {
            push_p(out, ',');
        } else {
            out.push(Item::W(part.to_string()));
        }
    }
}

fn push_p(out: &mut Vec<Item>, ch: char) {
    if out.is_empty() {
        return;
    }
    let last: Option<char> = match out.last() {
        Some(Item::P(l)) => Some(*l),
        _ => None,
    };
    match last {
        None => out.push(Item::P(ch)),
        Some(l) => {
            if l == ch || ch == ',' || l == '\n' {
                return;
            }
            if ch == '\n' {
                out.push(Item::P(ch));
                return;
            }
            if l == ',' {
                out.pop();
                out.push(Item::P(ch));
            }
        }
    }
}

fn last_word(out: &[Item]) -> Option<String> {
    match out.last() {
        Some(Item::W(w)) => Some(w.to_lowercase()),
        _ => None,
    }
}

fn join(out: &[Item]) -> String {
    let mut s = String::new();
    for it in out {
        match it {
            Item::W(w) => {
                if !s.is_empty() && !s.ends_with('\n') {
                    s.push(' ');
                }
                s.push_str(w);
            }
            Item::P(ch) => {
                if s.is_empty() {
                    continue;
                }
                if *ch == '\n' {
                    if !s.ends_with('\n') {
                        s.push('\n');
                    }
                } else {
                    s.push(*ch);
                }
            }
        }
    }
    while s.ends_with(' ') || s.ends_with('\n') {
        s.pop();
    }
    s
}

// ---------------------------------------------------------------------------------------------
// numbers

/// The result of reading a number-like piece: the words (a "," token is a comma pause), the index
/// after it and whether a sentence-ending period has to follow.
struct R {
    words: String,
    end: usize,
    dot: bool,
}

const CURS: &[(char, &str, &str, &str, &str)] = &[
    ('$', "dollar", "dollars", "cent", "cents"),
    ('\u{00A3}', "pound", "pounds", "penny", "pence"),
    ('\u{20AC}', "euro", "euros", "cent", "cents"),
    ('\u{00A5}', "yen", "yen", "sen", "sen"),
    ('\u{20B9}', "rupee", "rupees", "paisa", "paise"),
];

/// Units written after a number: (abbreviation, singular, plural).
const UNITS: &[(&str, &str, &str)] = &[
    ("km", "kilometer", "kilometers"),
    ("kg", "kilogram", "kilograms"),
    ("g", "gram", "grams"),
    ("mg", "milligram", "milligrams"),
    ("m", "meter", "meters"),
    ("cm", "centimeter", "centimeters"),
    ("mm", "millimeter", "millimeters"),
    ("l", "liter", "liters"),
    ("ml", "milliliter", "milliliters"),
    ("km/h", "kilometer per hour", "kilometers per hour"),
    ("kph", "kilometer per hour", "kilometers per hour"),
    ("mph", "mile per hour", "miles per hour"),
    ("m/s", "meter per second", "meters per second"),
    ("mi", "mile", "miles"),
    ("ft", "foot", "feet"),
    ("yd", "yard", "yards"),
    ("lb", "pound", "pounds"),
    ("lbs", "pound", "pounds"),
    ("oz", "ounce", "ounces"),
    ("hr", "hour", "hours"),
    ("hrs", "hour", "hours"),
    ("min", "minute", "minutes"),
    ("mins", "minute", "minutes"),
    ("sec", "second", "seconds"),
    ("secs", "second", "seconds"),
    ("ms", "millisecond", "milliseconds"),
    ("kb", "kilobyte", "kilobytes"),
    ("mb", "megabyte", "megabytes"),
    ("gb", "gigabyte", "gigabytes"),
    ("tb", "terabyte", "terabytes"),
    ("hz", "hertz", "hertz"),
    ("khz", "kilohertz", "kilohertz"),
    ("mhz", "megahertz", "megahertz"),
    ("ghz", "gigahertz", "gigahertz"),
    ("kw", "kilowatt", "kilowatts"),
    ("kwh", "kilowatt hour", "kilowatt hours"),
    ("w", "watt", "watts"),
    ("v", "volt", "volts"),
    ("cal", "calorie", "calories"),
    ("kcal", "kilocalorie", "kilocalories"),
    ("sq", "square", "square"),
    ("sqft", "square foot", "square feet"),
    ("mpg", "mile per gallon", "miles per gallon"),
    ("rpm", "revolution per minute", "revolutions per minute"),
];

fn int_words(digits: &str, may_year: bool) -> String {
    if digits.len() > 1 && digits.starts_with('0') {
        return num::digits_words(digits, "zero");
    }
    if may_year && digits.len() == 4 {
        let v = num::small_value(digits);
        if (1100..=2099).contains(&v) {
            return num::year_words(v);
        }
    }
    match num::cardinal(digits) {
        Some(w) => w,
        None => num::digits_words(digits, "zero"),
    }
}

fn year_text(digits: &str) -> String {
    let v = num::small_value(digits);
    match digits.len() {
        4 => {
            if (1100..=2099).contains(&v) {
                num::year_words(v)
            } else {
                int_words(digits, false)
            }
        }
        2 => {
            if v <= 69 {
                num::year_words(2000 + v)
            } else {
                num::year_words(1900 + v)
            }
        }
        _ => int_words(digits, false),
    }
}

/// Is the character after position `i` (skipping spaces) the end of the text, a newline or a capital letter?
fn sentence_end_follows(c: &[char], i: usize) -> bool {
    let mut p = i;
    while at(c, p) == ' ' {
        p += 1;
    }
    let ch = at(c, p);
    ch == '\0' || ch == '\n' || ch.is_uppercase()
}

/// `a.m.`, `pm`, `P.M.` after a time or a number (one optional space before): (AM or PM, end, dot).
fn try_ampm(c: &[char], k: usize) -> Option<(&'static str, usize, bool)> {
    let mut p = k;
    if at(c, p) == ' ' {
        p += 1;
    }
    let a = at(c, p).to_ascii_lowercase();
    if a != 'a' && a != 'p' {
        return None;
    }
    let mut q = p + 1;
    if at(c, q) == '.' {
        q += 1;
    }
    if at(c, q).to_ascii_lowercase() != 'm' {
        return None;
    }
    q += 1;
    let mut dot = false;
    if at(c, q) == '.' {
        dot = true;
        q += 1;
    }
    if is_alnum(at(c, q)) {
        return None;
    }
    Some((if a == 'a' { "AM" } else { "PM" }, q, dot && sentence_end_follows(c, q)))
}

fn try_unit(c: &[char], e: usize) -> Option<(&'static str, &'static str, usize)> {
    let mut p = e;
    if at(c, p) == ' ' {
        p += 1;
    }
    let attached = p == e;
    let mut q = p;
    loop {
        let ch = at(c, q);
        if ch.is_ascii_alphabetic() || (ch == '/' && q > p && at(c, q + 1).is_ascii_alphabetic()) {
            q += 1;
        } else {
            break;
        }
    }
    if q == p || at(c, q).is_ascii_digit() || is_alnum(at(c, q)) {
        return None;
    }
    let orig = text_of(c, p, q);
    let low = orig.to_ascii_lowercase();
    for (u, s, pl) in UNITS.iter() {
        if *u == low {
            // one-letter units only when stuck to the number, and in lowercase
            if low.len() == 1 && (!attached || orig != low) {
                return None;
            }
            return Some((*s, *pl, q));
        }
    }
    None
}

/// Digits with thousands commas ("1,234,567") and an optional decimal part: (integer digits,
/// decimal digits, end, had commas).
fn parse_amount(c: &[char], j: usize) -> (String, Option<String>, usize, bool) {
    let e1 = digit_end(c, j);
    let mut digits = text_of(c, j, e1);
    let mut e = e1;
    let mut commas = false;
    if e1 - j <= 3 {
        loop {
            if at(c, e) == ',' && at(c, e + 1).is_ascii_digit() && at(c, e + 2).is_ascii_digit() && at(c, e + 3).is_ascii_digit() && !at(c, e + 4).is_ascii_digit() {
                digits.push_str(&text_of(c, e + 1, e + 4));
                e += 4;
                commas = true;
            } else {
                break;
            }
        }
    }
    let mut frac: Option<String> = None;
    if at(c, e) == '.' && at(c, e + 1).is_ascii_digit() {
        let fe = digit_end(c, e + 1);
        frac = Some(text_of(c, e + 1, fe));
        e = fe;
    }
    (digits, frac, e, commas)
}

fn try_date(c: &[char], j: usize) -> Option<R> {
    let e1 = digit_end(c, j);
    let l1 = e1 - j;
    if l1 == 0 || l1 > 4 {
        return None;
    }
    let sep = at(c, e1);
    if sep != '/' && sep != '-' {
        return None;
    }
    let e2 = digit_end(c, e1 + 1);
    let l2 = e2 - (e1 + 1);
    if l2 == 0 || l2 > 2 || at(c, e2) != sep {
        return None;
    }
    let e3 = digit_end(c, e2 + 1);
    let l3 = e3 - (e2 + 1);
    if at(c, e3).is_ascii_digit() || at(c, e3) == '/' {
        return None;
    }
    let a = num::small_value(&text_of(c, j, e1));
    let b = num::small_value(&text_of(c, e1 + 1, e2));
    let ytxt = text_of(c, e2 + 1, e3);
    let (month, day) = if sep == '/' && l1 <= 2 && (l3 == 2 || l3 == 4) {
        (a, b)
    } else if sep == '-' && l1 == 4 && l2 == 2 && l3 == 2 {
        (b, num::small_value(&ytxt))
    } else {
        return None;
    };
    let year = if sep == '-' { text_of(c, j, e1) } else { ytxt };
    let mname = num::month_name(month)?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let dword = num::ordinal(&day.to_string())?;
    Some(R { words: format!("{} {} {}", mname, dword, year_text(&year)), end: e3, dot: false })
}

fn try_time(c: &[char], j: usize) -> Option<R> {
    let e1 = digit_end(c, j);
    let l1 = e1 - j;
    if l1 == 0 || l1 > 2 || at(c, e1) != ':' {
        return None;
    }
    let e2 = digit_end(c, e1 + 1);
    if e2 - (e1 + 1) != 2 {
        return None;
    }
    let mut end = e2;
    let mut secs: Option<u32> = None;
    if at(c, e2) == ':' && at(c, e2 + 1).is_ascii_digit() && at(c, e2 + 2).is_ascii_digit() && !at(c, e2 + 3).is_ascii_digit() {
        secs = Some(num::small_value(&text_of(c, e2 + 1, e2 + 3)));
        end = e2 + 3;
    }
    if at(c, end).is_ascii_digit() {
        return None;
    }
    let hour = num::small_value(&text_of(c, j, e1));
    let min = num::small_value(&text_of(c, e1 + 1, e2));
    if hour > 23 || min > 59 {
        return None;
    }
    let ap = try_ampm(c, end);
    let mut words: Vec<String> = Vec::new();
    let h12 = if ap.is_some() && hour > 12 {
        hour - 12
    } else if ap.is_some() && hour == 0 {
        12
    } else {
        hour
    };
    words.push(num::two_digit(h12));
    if min == 0 && secs.is_none() {
        if ap.is_none() {
            if hour >= 13 || hour == 0 {
                words.push("hundred".to_string());
            } else {
                words.push("o'clock".to_string());
            }
        }
    } else if min < 10 {
        words.push(format!("oh {}", num::two_digit(min)));
    } else {
        words.push(num::two_digit(min));
    }
    if let Some(s) = secs {
        if s > 0 {
            words.push(format!("and {} seconds", num::two_digit(s)));
        }
    }
    let mut dot = false;
    if let Some((name, e, d)) = ap {
        words.push(name.to_string());
        end = e;
        dot = d;
    }
    Some(R { words: words.join(" "), end, dot })
}

fn try_phone(c: &[char], j: usize) -> Option<R> {
    let mut lens: Vec<usize> = Vec::new();
    let mut groups: Vec<String> = Vec::new();
    let mut p = j;
    loop {
        let e = digit_end(c, p);
        if e == p || lens.len() >= 4 {
            return None;
        }
        lens.push(e - p);
        groups.push(text_of(c, p, e));
        if at(c, e) == '-' && at(c, e + 1).is_ascii_digit() {
            p = e + 1;
        } else {
            p = e;
            break;
        }
    }
    let ok = lens == [3, 4] || lens == [3, 3, 4] || lens == [1, 3, 3, 4];
    if !ok || is_alnum(at(c, p)) {
        return None;
    }
    let words: Vec<String> = groups.iter().map(|g| num::digits_words(g, "oh")).collect();
    Some(R { words: words.join(" , "), end: p, dot: false })
}

fn frac_name(den: u32, plural: bool) -> String {
    let base = match den {
        2 => {
            return if plural { "halves".to_string() } else { "half".to_string() };
        }
        4 => "quarter".to_string(),
        _ => num::ordinalize_word(&num::cardinal(&den.to_string()).unwrap_or_default()),
    };
    if plural {
        format!("{}s", base)
    } else {
        base
    }
}

fn try_short(c: &[char], j: usize) -> Option<R> {
    let e1 = digit_end(c, j);
    if e1 == j || e1 - j > 3 || at(c, e1) != '/' {
        return None;
    }
    let e2 = digit_end(c, e1 + 1);
    if e2 == e1 + 1 || e2 - (e1 + 1) > 3 || at(c, e2) == '/' || is_alnum(at(c, e2)) {
        return None;
    }
    let a = num::small_value(&text_of(c, j, e1));
    let b = num::small_value(&text_of(c, e1 + 1, e2));
    let la = e1 - j;
    let lb = e2 - (e1 + 1);
    if a == 24 && b == 7 {
        return Some(R { words: "twenty four seven".to_string(), end: e2, dot: false });
    }
    if la == 1 && lb <= 2 && a >= 1 && a < b && (2..=10).contains(&b) {
        let words = format!("{} {}", int_words(&a.to_string(), false), frac_name(b, a > 1));
        return Some(R { words, end: e2, dot: false });
    }
    if let (Some(m), true) = (num::month_name(a), (1..=31).contains(&b)) {
        let d = num::ordinal(&b.to_string())?;
        return Some(R { words: format!("{} {}", m, d), end: e2, dot: false });
    }
    let l = int_words(&text_of(c, j, e1), false);
    let r = int_words(&text_of(c, e1 + 1, e2), false);
    Some(R { words: format!("{} slash {}", l, r), end: e2, dot: false })
}

fn try_range(c: &[char], j: usize) -> Option<R> {
    let e1 = digit_end(c, j);
    if e1 == j || at(c, e1) != '-' || !at(c, e1 + 1).is_ascii_digit() {
        return None;
    }
    let e2 = digit_end(c, e1 + 1);
    if is_alnum(at(c, e2)) || (at(c, e2) == '.' && at(c, e2 + 1).is_ascii_digit()) || (at(c, e2) == ',' && at(c, e2 + 1).is_ascii_digit()) || at(c, e2) == '-' && at(c, e2 + 1).is_ascii_digit() {
        return None;
    }
    let l = int_words(&text_of(c, j, e1), true);
    let r = int_words(&text_of(c, e1 + 1, e2), true);
    Some(R { words: format!("{} to {}", l, r), end: e2, dot: false })
}

/// The words of an integer plus an optional decimal part ("3.14" -> "three point one four").
fn amount_words(int: &str, frac: Option<&str>, may_year: bool) -> String {
    let i = int_words(int, may_year);
    match frac {
        Some(f) => format!("{} point {}", i, num::digits_words(f, "zero")),
        None => i,
    }
}

fn read_plain(c: &[char], j: usize, out: &mut Vec<Item>) -> usize {
    let (digits, frac, e, commas) = parse_amount(c, j);
    let integer = frac.is_none();
    let value = num::small_value(&digits);
    let four = digits.len() == 4 && !commas && integer;
    // decade: 1980s
    if four && at(c, e) == 's' && !is_alnum(at(c, e + 1)) && digits.ends_with('0') && (1100..=2099).contains(&value) {
        let w = num::pluralize_last(&num::year_words(value));
        push_w(out, &w);
        return e + 1;
    }
    // ordinal suffix
    if integer {
        let s1 = at(c, e).to_ascii_lowercase();
        let s2 = at(c, e + 1).to_ascii_lowercase();
        let suffix = (s1 == 's' && s2 == 't') || (s1 == 'n' && s2 == 'd') || (s1 == 'r' && s2 == 'd') || (s1 == 't' && s2 == 'h');
        if suffix && !is_alnum(at(c, e + 2)) {
            if let Some(w) = num::ordinal(&digits) {
                push_w(out, &w);
                return e + 2;
            }
        }
    }
    // percent
    if at(c, e) == '%' || (at(c, e) == ' ' && at(c, e + 1) == '%') {
        let after = if at(c, e) == '%' { e + 1 } else { e + 2 };
        push_w(out, &amount_words(&digits, frac.as_deref(), false));
        push_w(out, "percent");
        return after;
    }
    // degrees
    if at(c, e) == '\u{00B0}' || at(c, e) == '\u{00BA}' {
        let scale = at(c, e + 1);
        let (name, after) = if scale == 'C' && !is_alnum(at(c, e + 2)) {
            (" celsius", e + 2)
        } else if scale == 'F' && !is_alnum(at(c, e + 2)) {
            (" fahrenheit", e + 2)
        } else {
            ("", e + 1)
        };
        let one = digits == "1" && frac.is_none();
        push_w(out, &amount_words(&digits, frac.as_deref(), false));
        push_w(out, &format!("{}{}", if one { "degree" } else { "degrees" }, name));
        return after;
    }
    // am / pm
    if integer && digits.len() <= 2 {
        if let Some((name, end, dot)) = try_ampm(c, e) {
            push_w(out, &amount_words(&digits, None, false));
            push_w(out, name);
            if dot {
                push_p(out, '.');
            }
            return end;
        }
    }
    // unit
    if let Some((sing, plur, end)) = try_unit(c, e) {
        let one = digits == "1" && frac.is_none();
        push_w(out, &amount_words(&digits, frac.as_deref(), false));
        push_w(out, if one { sing } else { plur });
        return end;
    }
    // a day after a month name
    let after_month = last_word(out).map_or(false, |w| num::is_month(&w));
    if after_month && integer && !commas && (1..=31).contains(&value) && !digits.starts_with('0') {
        if let Some(w) = num::ordinal(&digits) {
            push_w(out, &w);
            return e;
        }
    }
    let may_year = four && !commas;
    push_w(out, &amount_words(&digits, frac.as_deref(), may_year));
    e
}

fn read_number_from(c: &[char], j: usize, out: &mut Vec<Item>) -> usize {
    let tries: [fn(&[char], usize) -> Option<R>; 5] = [try_date, try_time, try_phone, try_short, try_range];
    for t in tries.iter() {
        if let Some(r) = t(c, j) {
            push_w(out, &r.words);
            if r.dot {
                push_p(out, '.');
            }
            return r.end.max(j + 1);
        }
    }
    read_plain(c, j, out)
}

fn read_mult(c: &[char], e: usize) -> Option<(&'static str, usize)> {
    let mut p = e;
    if at(c, p) == ' ' {
        p += 1;
    }
    let attached = p == e;
    let mut q = p;
    while at(c, q).is_ascii_alphabetic() {
        q += 1;
    }
    if q == p || is_alnum(at(c, q)) {
        return None;
    }
    let t = text_of(c, p, q);
    let l = t.to_ascii_lowercase();
    let name = match l.as_str() {
        "million" => "million",
        "billion" => "billion",
        "trillion" => "trillion",
        "thousand" => "thousand",
        "hundred" => "hundred",
        "m" | "mm" if attached => "million",
        "bn" | "b" if attached => "billion",
        "k" if attached => "thousand",
        _ => return None,
    };
    Some((name, q))
}

fn read_currency(c: &[char], i: usize, cur: (char, &'static str, &'static str, &'static str, &'static str), out: &mut Vec<Item>) -> usize {
    let (_, major, majors, minor, minors) = cur;
    let (digits, frac, e, _commas) = parse_amount(c, i + 1);
    if let Some((m, end)) = read_mult(c, e) {
        push_w(out, &amount_words(&digits, frac.as_deref(), false));
        push_w(out, m);
        push_w(out, majors);
        return end;
    }
    let one = digits == "1" && frac.is_none();
    let int_part = int_words(&digits, false);
    match frac {
        None => {
            push_w(out, &int_part);
            push_w(out, if one { major } else { majors });
        }
        Some(f) => {
            if f.len() <= 2 && minor != "sen" {
                let padded = if f.len() == 1 { format!("{}0", f) } else { f.clone() };
                let cents = num::small_value(&padded);
                let int_zero = digits.chars().all(|ch| ch == '0');
                if int_zero && cents > 0 {
                    push_w(out, &num::two_digit(cents));
                    push_w(out, if cents == 1 { minor } else { minors });
                } else if cents == 0 {
                    push_w(out, &int_part);
                    push_w(out, if digits == "1" { major } else { majors });
                } else {
                    push_w(out, &int_part);
                    push_w(out, if digits == "1" { major } else { majors });
                    push_w(out, &num::two_digit(cents));
                    push_w(out, if cents == 1 { minor } else { minors });
                }
            } else {
                push_w(out, &amount_words(&digits, Some(f.as_str()), false));
                push_w(out, majors);
            }
        }
    }
    e
}

fn currency_of(ch: char) -> Option<(char, &'static str, &'static str, &'static str, &'static str)> {
    CURS.iter().find(|x| x.0 == ch).copied()
}

fn is_open_context(p: char) -> bool {
    p.is_whitespace() || matches!(p, '(' | '[' | '{' | '"' | '\'' | '=' | ':' | ',' | '\0')
}

/// A number-like piece at `i` (digits, a sign before digits, a currency symbol before digits).
fn try_number(c: &[char], i: usize, out: &mut Vec<Item>) -> Option<usize> {
    let ch = at(c, i);
    if ch.is_ascii_digit() {
        return Some(read_number_from(c, i, out));
    }
    if (ch == '-' || ch == '+') && at(c, i + 1).is_ascii_digit() && (i == 0 || is_open_context(c[i - 1])) {
        push_w(out, if ch == '-' { "minus" } else { "plus" });
        return Some(read_number_from(c, i + 1, out));
    }
    if let Some(cur) = currency_of(ch) {
        if at(c, i + 1).is_ascii_digit() {
            return Some(read_currency(c, i, cur, out));
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// e-mail and web addresses

const TLDS: &[&str] = &["com", "org", "net", "edu", "gov", "io", "ai", "dev", "app", "info", "biz", "uk", "br", "ru", "cn", "jp", "tv", "xyz", "fr", "de", "eu", "ly"];

fn chunk_core_end(c: &[char], i: usize) -> usize {
    let mut e = i;
    while e < c.len() && e - i < 256 && !c[e].is_whitespace() {
        e += 1;
    }
    while e > i && matches!(c[e - 1], '.' | ',' | ';' | ':' | '!' | '?' | ')' | '"' | '\'' | ']' | '}') {
        e -= 1;
    }
    e
}

fn is_email(core: &[char]) -> bool {
    let at_pos: Vec<usize> = core.iter().enumerate().filter(|(_, ch)| **ch == '@').map(|(k, _)| k).collect();
    if at_pos.len() != 1 {
        return false;
    }
    let a = at_pos[0];
    if a == 0 || a + 1 >= core.len() {
        return false;
    }
    let local_ok = core[..a].iter().all(|ch| ch.is_ascii_alphanumeric() || matches!(*ch, '.' | '_' | '%' | '+' | '-'));
    let dom: String = core[a + 1..].iter().collect();
    let dom_ok = dom.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '.' || ch == '-');
    if !local_ok || !dom_ok || dom.starts_with('.') || dom.ends_with('.') || dom.contains("..") {
        return false;
    }
    match dom.rsplit_once('.') {
        Some((_, tld)) => tld.len() >= 2 && tld.chars().all(|ch| ch.is_ascii_alphabetic()),
        None => false,
    }
}

fn is_url(core: &[char]) -> bool {
    let s: String = core.iter().collect();
    let low = s.to_ascii_lowercase();
    if low.starts_with("http://") {
        return low.len() > 7;
    }
    if low.starts_with("https://") {
        return low.len() > 8;
    }
    if low.starts_with("www.") {
        return low.len() > 4;
    }
    if !core.iter().all(|ch| ch.is_ascii_alphanumeric() || "-._~:/?#[]@!$&'()*+,;=%".contains(*ch)) {
        return false;
    }
    let host_end = low.find(|ch: char| ch == '/' || ch == '?' || ch == '#').unwrap_or(low.len());
    let host = &low[..host_end];
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 || labels.iter().any(|l| l.is_empty() || !l.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '-')) {
        return false;
    }
    let tld = labels[labels.len() - 1];
    // the text must really be written in lowercase around the dot ("end.Next" is not an address)
    let original_host: String = core.iter().take(host_end.min(core.len())).collect();
    TLDS.contains(&tld) && original_host == host.to_string()
}

fn speak_address(core: &[char], out: &mut Vec<Item>) {
    let mut k = 0;
    let s: String = core.iter().collect();
    let low = s.to_ascii_lowercase();
    if low.starts_with("https://") {
        k = 8;
    } else if low.starts_with("http://") {
        k = 7;
    }
    let n = core.len();
    while k < n {
        let ch = core[k];
        if ch.is_ascii_alphabetic() {
            let mut e = k;
            while e < n && core[e].is_ascii_alphabetic() {
                e += 1;
            }
            let run: String = core[k..e].iter().collect::<String>().to_ascii_lowercase();
            if run == "www" {
                out.push(Item::W("WWW".to_string()));
            } else {
                out.push(Item::W(run));
            }
            k = e;
        } else if ch.is_ascii_digit() {
            let e = digit_end(core, k);
            push_w(out, &num::digits_words(&text_of(core, k, e), "zero"));
            k = e;
        } else {
            let w = match ch {
                '.' => "dot",
                '/' => {
                    if k + 1 == n {
                        ""
                    } else {
                        "slash"
                    }
                }
                '-' => "dash",
                '_' => "underscore",
                '@' => "at",
                '?' => "question mark",
                '=' => "equals",
                '&' => "and",
                '#' => "hash",
                ':' => "colon",
                '~' => "tilde",
                '+' => "plus",
                '%' => "percent",
                _ => "",
            };
            push_w(out, w);
            k += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// words and abbreviations

const TITLES: &[(&str, &str)] = &[
    ("mr", "mister"),
    ("mrs", "missus"),
    ("ms", "miss"),
    ("prof", "professor"),
    ("sr", "senior"),
    ("jr", "junior"),
    ("gen", "general"),
    ("col", "colonel"),
    ("capt", "captain"),
    ("sgt", "sergeant"),
    ("lt", "lieutenant"),
    ("gov", "governor"),
    ("sen", "senator"),
];

const WITH_PERIOD: &[(&str, &str)] = &[
    ("rep", "representative"),
    ("rev", "reverend"),
    ("hon", "honorable"),
    ("mt", "mount"),
    ("ave", "avenue"),
    ("blvd", "boulevard"),
    ("rd", "road"),
    ("dept", "department"),
    ("approx", "approximately"),
    ("est", "established"),
    ("inc", "incorporated"),
    ("ltd", "limited"),
    ("co", "company"),
    ("corp", "corporation"),
    ("fig", "figure"),
    ("jan", "january"),
    ("feb", "february"),
    ("mar", "march"),
    ("apr", "april"),
    ("jun", "june"),
    ("jul", "july"),
    ("aug", "august"),
    ("sep", "september"),
    ("sept", "september"),
    ("oct", "october"),
    ("nov", "november"),
    ("dec", "december"),
];

/// Abbreviations after which a period may still end the sentence.
fn keeps_period(lower: &str) -> bool {
    matches!(lower, "etc" | "inc" | "ltd" | "co" | "corp" | "dept" | "approx" | "est" | "jr" | "sr")
}

/// The words an abbreviation stands for (`None` when the word is just a word).
fn abbreviation(lower: &str, has_dot: bool, cap: bool, next_upper: bool, next_digit: bool) -> Option<&'static str> {
    match lower {
        "etc" => return Some("et cetera"),
        "vs" => return Some("versus"),
        "dr" => {
            if next_upper && (has_dot || cap) {
                return Some("doctor");
            }
            if has_dot {
                return Some("drive");
            }
            return None;
        }
        "st" => {
            if !has_dot {
                return None;
            }
            return Some(if next_upper { "saint" } else { "street" });
        }
        "no" => {
            if has_dot && next_digit {
                return Some("number");
            }
            return None;
        }
        _ => {}
    }
    for (a, e) in TITLES.iter() {
        if *a == lower {
            if has_dot || (cap && next_upper) {
                return Some(*e);
            }
            return None;
        }
    }
    if has_dot {
        let month = matches!(lower, "jan" | "feb" | "mar" | "apr" | "jun" | "jul" | "aug" | "sep" | "sept" | "oct" | "nov" | "dec");
        let free = matches!(lower, "approx" | "inc" | "ltd" | "corp" | "dept" | "blvd" | "ave" | "rd");
        for (a, e) in WITH_PERIOD.iter() {
            if *a == lower {
                let ok = if month { cap && (next_digit || next_upper) } else { free || cap };
                if ok {
                    return Some(*e);
                }
                return None;
            }
        }
    }
    None
}

/// The first non-space character at or after `i` (not crossing a newline).
fn next_char(c: &[char], i: usize) -> char {
    let mut p = i;
    while at(c, p) == ' ' {
        p += 1;
    }
    at(c, p)
}

/// A word at `i`; returns the index after what was consumed.
fn word(c: &[char], i: usize, out: &mut Vec<Item>) -> usize {
    let n = c.len();
    // dotted acronyms: U.S.A.  a.m.  e.g.  i.e.
    if c[i].is_ascii_alphabetic() && at(c, i + 1) == '.' && at(c, i + 2).is_ascii_alphabetic() && (i == 0 || !is_alnum(c[i - 1])) {
        let mut letters = String::new();
        let mut k = i;
        while at(c, k).is_ascii_alphabetic() && at(c, k + 1) == '.' {
            letters.push(c[k]);
            k += 2;
        }
        if letters.len() >= 2 && !is_alnum(at(c, k)) {
            let low = letters.to_ascii_lowercase();
            match low.as_str() {
                "eg" => push_w(out, "for example"),
                "ie" => push_w(out, "that is"),
                _ => out.push(Item::W(letters.to_ascii_uppercase())),
            }
            let lowercase_next = at(c, k) == ' ' && next_char(c, k).is_lowercase();
            if !lowercase_next && low != "eg" && low != "ie" && sentence_end_follows(c, k) {
                push_p(out, '.');
            }
            return k;
        }
    }
    let mut j = i;
    while j < n {
        let ch = c[j];
        if is_letter(ch) {
            j += 1;
        } else if ch == '\'' && j > i && is_letter(at(c, j + 1)) {
            j += 1;
        } else if ch == '-' && j > i && is_letter(at(c, j + 1)) {
            j += 1;
        } else {
            break;
        }
    }
    if j == i {
        return i + 1;
    }
    let w = text_of(c, i, j);
    let lower = w.to_lowercase();
    let has_dot = at(c, j) == '.';
    let cap = w.chars().next().map_or(false, |ch| ch.is_uppercase());
    let after = if has_dot { j + 1 } else { j };
    let nc = next_char(c, after);
    let next_upper = nc.is_uppercase();
    let next_digit = nc.is_ascii_digit();
    if w.len() == 1 && cap && has_dot && at(c, j + 1) == ' ' && next_upper {
        // an initial: J. Smith
        out.push(Item::W(w));
        return j + 1;
    }
    if lower.chars().all(|ch| ch.is_ascii_lowercase()) {
        if let Some(exp) = abbreviation(&lower, has_dot, cap, next_upper, next_digit) {
            push_w(out, exp);
            if has_dot {
                if keeps_period(&lower) && (nc == '\0' || nc == '\n' || next_upper) {
                    push_p(out, '.');
                }
                return j + 1;
            }
            return j;
        }
    }
    out.push(Item::W(w));
    j
}

// ---------------------------------------------------------------------------------------------
// punctuation and symbols

fn punct(c: &[char], i: usize, out: &mut Vec<Item>) -> usize {
    let ch = c[i];
    match ch {
        ',' | ';' | ':' => {
            push_p(out, ch);
            i + 1
        }
        '.' => {
            let mut e = i;
            while at(c, e) == '.' {
                e += 1;
            }
            if e - i >= 2 {
                push_p(out, ',');
            } else {
                push_p(out, '.');
            }
            e
        }
        '\u{2026}' => {
            push_p(out, ',');
            i + 1
        }
        '?' | '!' => {
            push_p(out, ch);
            i + 1
        }
        '\u{2014}' => {
            push_p(out, '\u{2014}');
            i + 1
        }
        '-' => {
            let prev = if i > 0 { c[i - 1] } else { ' ' };
            let next = at(c, i + 1);
            if (prev.is_whitespace() || prev == '\0') && (next.is_whitespace() || next == '-' || next == '\0') {
                let mut e = i;
                while at(c, e) == '-' {
                    e += 1;
                }
                push_p(out, '\u{2014}');
                return e;
            }
            if next == '-' {
                let mut e = i;
                while at(c, e) == '-' {
                    e += 1;
                }
                push_p(out, '\u{2014}');
                return e;
            }
            i + 1
        }
        '(' | ')' | '[' | ']' | '{' | '}' => {
            push_p(out, ',');
            i + 1
        }
        '\n' => {
            push_p(out, '\n');
            i + 1
        }
        '&' => {
            push_w(out, "and");
            i + 1
        }
        '@' => {
            push_w(out, "at");
            i + 1
        }
        '#' => {
            push_w(out, if at(c, i + 1).is_ascii_digit() { "number" } else { "hashtag" });
            i + 1
        }
        '+' => {
            push_w(out, "plus");
            i + 1
        }
        '=' => {
            push_w(out, "equals");
            i + 1
        }
        '<' => {
            push_w(out, "less than");
            i + 1
        }
        '>' => {
            push_w(out, "greater than");
            i + 1
        }
        '%' => {
            push_w(out, "percent");
            i + 1
        }
        '/' => {
            push_w(out, "slash");
            i + 1
        }
        '*' => {
            push_w(out, "star");
            i + 1
        }
        '\u{00B0}' | '\u{00BA}' => {
            push_w(out, "degrees");
            i + 1
        }
        '\u{00D7}' => {
            push_w(out, "times");
            i + 1
        }
        '\u{00F7}' => {
            push_w(out, "divided by");
            i + 1
        }
        '\u{00B1}' => {
            push_w(out, "plus or minus");
            i + 1
        }
        '\u{2248}' => {
            push_w(out, "approximately");
            i + 1
        }
        '\u{2265}' => {
            push_w(out, "greater than or equal to");
            i + 1
        }
        '\u{2264}' => {
            push_w(out, "less than or equal to");
            i + 1
        }
        '~' => {
            if at(c, i + 1).is_ascii_digit() {
                push_w(out, "about");
            }
            i + 1
        }
        '$' => {
            push_w(out, "dollars");
            i + 1
        }
        '\u{00A3}' => {
            push_w(out, "pounds");
            i + 1
        }
        '\u{20AC}' => {
            push_w(out, "euros");
            i + 1
        }
        _ => i + 1,
    }
}

// ---------------------------------------------------------------------------------------------
// the whole text

/// The cleaned characters as normalised text.
pub fn normalize_chars(c: &[char]) -> String {
    let n = c.len();
    let mut out: Vec<Item> = Vec::new();
    let mut i = 0;
    while i < n {
        let ch = c[i];
        if ch == '\n' {
            push_p(&mut out, '\n');
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if let Some(e) = try_number(c, i, &mut out) {
            i = if e > i { e } else { i + 1 };
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '@' {
            let e = chunk_core_end(c, i);
            if e > i + 3 {
                let core = &c[i..e];
                if ch.is_ascii_alphabetic() && (is_email(core) || is_url(core)) {
                    speak_address(core, &mut out);
                    i = e;
                    continue;
                }
            }
        }
        if is_letter(ch) {
            let e = word(c, i, &mut out);
            i = if e > i { e } else { i + 1 };
            continue;
        }
        let e = punct(c, i, &mut out);
        i = if e > i { e } else { i + 1 };
    }
    join(&out)
}
