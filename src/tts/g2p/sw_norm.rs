//! Text normalisation for Swahili: lowercase, folding of the accented Latin letters to their base
//! letter (Swahili has no accents; they come from foreign names), `ng'` written as the single letter
//! `\u{14b}`, numbers, ordinals, percentages, money, clock times (Swahili hours), dates, units and
//! abbreviations written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and `\u{14b}`), spaces, hyphens inside words, the pause
//! marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n` for a paragraph break.
//! Everything else is dropped (documented: letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a unit comes BEFORE its number, as the noun does in Swahili: `5 km` is `kilomita tano`;
//!   money too: `$5` is `dola tano`, `TSh 1,500` is `shilingi elfu moja mia tano`;
//! - a URL or an e-mail address is READ (`www` as the letter names, `.` as `nukta`, `/` as `mkwaju`,
//!   `@` as `at`; the scheme is not read);
//! - a clock time such as `7:30` or `19:45` is read with the Swahili hour (`saa moja na nusu`); the
//!   word `saa` before a clock time is not repeated; a plain number after `saa` (`saa 7`) is already a
//!   Swahili hour and is read as it is (`saa saba`);
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy; the first of the month is `mosi`;
//! - `wa 1`, `ya 2` (an agreement prefix and 1 or 2) are ordinals (`wa kwanza`, `ya pili`);
//! - a digit string that starts with `+` or `0` (3 digits or more), or has 12 digits and starts with
//!   the country code 255 or 254, is a telephone-like number and is read digit by digit, with the
//!   following groups of 2 to 4 digits; a number of 16 digits or more is read digit by digit too;
//! - the period after an abbreviation is not a sentence end, except for `n.k.`.

use super::sw_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, word) read after a number; the word comes BEFORE the number.
const UNITS: &[(&str, &str)] = &[
    ("km/h", "kilomita kwa saa"),
    ("kwh", "kilowati saa"),
    ("km", "kilomita"),
    ("cm", "sentimita"),
    ("mm", "milimita"),
    ("kg", "kilo"),
    ("mg", "miligramu"),
    ("ml", "mililita"),
    ("ha", "hekta"),
    ("min", "dakika"),
    ("\u{b0}c", "nyuzi joto"),
    ("\u{ba}c", "nyuzi joto"),
    ("m", "mita"),
    ("g", "gramu"),
    ("l", "lita"),
    ("h", "saa"),
    ("s", "sekunde"),
    ("t", "tani"),
];

/// Abbreviations read without a number (the dots inside are kept for the lookup, the last dot is not).
const ABBR: &[(&str, &str)] = &[
    ("bw", "bwana"),
    ("bi", "bibi"),
    ("dkt", "daktari"),
    ("prof", "profesa"),
    ("mwl", "mwalimu"),
    ("mh", "mheshimiwa"),
    ("k.m", "kwa mfano"),
    ("n.k", "na kadhalika"),
    ("s.l.p", "sanduku la posta"),
    ("ltd", "limited"),
    ("jr", "junior"),
    ("mt", "mtakatifu"),
];

/// (symbol or code, word): money; the word comes before the number. Longer codes first.
const CUR: &[(&str, &str)] = &[
    ("tsh", "shilingi"),
    ("tzs", "shilingi"),
    ("ksh", "shilingi"),
    ("kes", "shilingi"),
    ("shs", "shilingi"),
    ("sh", "shilingi"),
    ("usd", "dola"),
    ("eur", "yuro"),
    ("gbp", "pauni"),
    ("$", "dola"),
    ("\u{20ac}", "yuro"),
    ("\u{a3}", "pauni"),
];

/// The agreement prefixes that stand before an ordinal number.
const ORD_PREFIX: &[&str] = &["wa", "ya", "la", "cha", "vya", "za", "pa"];

/// The last label of a domain name that makes a word with dots an address.
const TLDS: &[&str] = &["com", "org", "net", "info", "edu", "gov", "co", "ac", "go", "tz", "ke", "ug", "rw", "io", "invalid", "me", "tv"];

/// The base letters of the accented Latin letters (and a few digraph letters), for the folding.
fn fold(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{e0}' | '\u{e1}' | '\u{e2}' | '\u{e3}' | '\u{e4}' | '\u{e5}' | '\u{101}' => "a",
        '\u{e7}' | '\u{107}' | '\u{10d}' => "c",
        '\u{e8}' | '\u{e9}' | '\u{ea}' | '\u{eb}' | '\u{113}' => "e",
        '\u{ec}' | '\u{ed}' | '\u{ee}' | '\u{ef}' => "i",
        '\u{f1}' => "n",
        '\u{f2}' | '\u{f3}' | '\u{f4}' | '\u{f5}' | '\u{f6}' | '\u{f8}' => "o",
        '\u{f9}' | '\u{fa}' | '\u{fb}' | '\u{fc}' => "u",
        '\u{fd}' | '\u{ff}' => "y",
        '\u{df}' => "ss",
        '\u{e6}' => "ae",
        '\u{153}' => "oe",
        '\u{161}' => "sh",
        _ => return None,
    })
}

fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{2032}' | '`' | '\u{b4}')
}

/// Lowercase, fold the accents, write `ng'` as `\u{14b}`; refuses a text above `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut folded: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        for lc in c.to_lowercase() {
            if ('\u{300}'..='\u{36f}').contains(&lc) {
                continue;
            }
            if is_apostrophe(lc) {
                folded.push('\'');
            } else if let Some(s) = fold(lc) {
                folded.extend(s.chars());
            } else {
                folded.push(lc);
            }
        }
    }
    // ng' + a letter is the velar nasal, one letter of its own
    let mut out: Vec<char> = Vec::with_capacity(folded.len());
    let n = folded.len();
    for (idx, &c) in folded.iter().enumerate() {
        if c == '\'' && out.len() >= 2 && out[out.len() - 1] == 'g' && out[out.len() - 2] == 'n' && idx + 1 < n && folded[idx + 1].is_ascii_lowercase() {
            out.pop();
            out.pop();
            out.push('\u{14b}');
            continue;
        }
        out.push(c);
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || c == '\u{14b}'
}

fn finish_token(toks: &mut Vec<String>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    if cur.chars().all(|c| c == '-') {
        toks.push("\u{2014}".to_string());
    } else {
        toks.push(std::mem::take(cur));
    }
    cur.clear();
}

/// Whitespace-separated chunks; quotes vanish, brackets and dashes become tokens of their own,
/// two or more line breaks become the paragraph token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for &c in chars {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '"' | '\'' | '`' | '\u{ab}' | '\u{bb}' => continue,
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

fn unit_word(abbr: &str) -> Option<&'static str> {
    UNITS.iter().find(|(a, _)| *a == abbr).map(|(_, w)| *w)
}

fn cur_word(code: &str) -> Option<&'static str> {
    CUR.iter().find(|(a, _)| *a == code).map(|(_, w)| *w)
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

/// The number with its sign: `hasi` (minus) before the words of a negative number.
fn nw(numeric: &str, neg: bool) -> Option<String> {
    let w = num::number_words(numeric)?;
    Some(if neg { format!("hasi {}", w) } else { w })
}

/// Money: `shilingi elfu moja mia tano`, `dola tano na senti hamsini`.
fn money(cur: &str, numeric: &str, neg: bool) -> Option<String> {
    let (int, frac) = num::parse_number(numeric)?;
    let int_words = num::number_words(&int)?;
    let mut s = format!("{} {}{}", cur, if neg { "hasi " } else { "" }, int_words);
    if let Some(f) = frac {
        if f.len() == 2 {
            let c = f.parse::<u64>().ok()?;
            if c > 0 {
                s.push_str(" na senti ");
                s.push_str(&num::cardinal(c)?);
            }
        } else if !f.is_empty() {
            s.push_str(" nukta ");
            s.push_str(&num::digits_words(&f));
        }
    }
    Some(s)
}

fn parse_clock(core: &str) -> Option<(u64, u64, Option<u64>, Option<bool>)> {
    let ch: Vec<char> = core.chars().collect();
    let mut k = 0;
    while k < ch.len() && (ch[k].is_ascii_digit() || ch[k] == ':') {
        k += 1;
    }
    let body: String = ch[..k].iter().collect();
    let suffix: String = ch[k..].iter().collect();
    let ampm = match suffix.as_str() {
        "" => None,
        "am" | "a.m" => Some(false),
        "pm" | "p.m" => Some(true),
        _ => return None,
    };
    let parts: Vec<&str> = body.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    if !is_digit_str(parts[0]) || parts[0].len() > 2 {
        return None;
    }
    if !is_digit_str(parts[1]) || parts[1].len() != 2 {
        return None;
    }
    let h: u64 = parts[0].parse().ok()?;
    let m: u64 = parts[1].parse().ok()?;
    let s = if parts.len() == 3 {
        if !is_digit_str(parts[2]) || parts[2].len() != 2 {
            return None;
        }
        Some(parts[2].parse::<u64>().ok()?)
    } else {
        None
    };
    Some((h, m, s, ampm))
}

/// A date with day, month and year (or year first), or a day and month, or a fraction.
fn date_of(core: &str) -> Option<String> {
    for sep in ['/', '-', '.'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 3 && parts.iter().all(|p| is_digit_str(p) && p.len() <= 4) {
            let v: Vec<u64> = parts.iter().map(|p| p.parse::<u64>().unwrap_or(0)).collect();
            if parts[0].len() == 4 {
                return num::date_words(v[2], v[1], v[0]);
            }
            if parts[2].len() == 2 || parts[2].len() == 4 {
                let y = num::expand_year(v[2], parts[2].len());
                return num::date_words(v[0], v[1], y);
            }
            return None;
        }
        if sep == '/' && parts.len() == 2 && parts.iter().all(|p| is_digit_str(p) && p.len() <= 2) {
            let a: u64 = parts[0].parse().unwrap_or(0);
            let b: u64 = parts[1].parse().unwrap_or(0);
            return match (a, b) {
                (1, 2) => Some("nusu".to_string()),
                (1, 4) => Some("robo".to_string()),
                (3, 4) => Some("robo tatu".to_string()),
                _ => num::date_day_month(a, b),
            };
        }
    }
    None
}

/// Does the text look like a domain name (`exemplo.invalid`, `www.exemplo.co.tz/a`)?
fn is_domain(core: &str) -> bool {
    let host = core.split('/').next().unwrap_or("");
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() < 2 {
        return false;
    }
    if !parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')) {
        return false;
    }
    if !parts[0].chars().next().map_or(false, |c| c.is_ascii_lowercase()) {
        return false;
    }
    TLDS.contains(&parts[parts.len() - 1])
}

fn is_email(core: &str) -> bool {
    match core.find('@') {
        Some(at) if at > 0 => {
            let rest = &core[at + 1..];
            !rest.is_empty() && is_domain(rest)
        }
        _ => false,
    }
}

fn flush_url_word(res: &mut String, word: &mut String) {
    if word.is_empty() {
        return;
    }
    if word.as_str() == "www" {
        add(res, "dabiliyu dabiliyu dabiliyu");
    } else {
        add(res, word);
    }
    word.clear();
}

/// An address read aloud (see the module comment).
fn read_url(core: &str) -> String {
    let mut s: &str = core;
    for pre in ["https://", "http://", "ftp://"] {
        if let Some(r) = s.strip_prefix(pre) {
            s = r;
            break;
        }
    }
    let mut res = String::new();
    let mut word = String::new();
    for c in s.chars() {
        if is_letter(c) {
            word.push(c);
            continue;
        }
        flush_url_word(&mut res, &mut word);
        match c {
            '.' => add(&mut res, "nukta"),
            '/' => add(&mut res, "mkwaju"),
            '-' => add(&mut res, "kistari"),
            '_' => add(&mut res, "mstari chini"),
            '@' => add(&mut res, "at"),
            ':' => add(&mut res, "nukta mbili"),
            '?' => add(&mut res, "alama ya kuuliza"),
            '=' => add(&mut res, "ni sawa na"),
            '&' => add(&mut res, "na"),
            '#' => add(&mut res, "hashi"),
            d if d.is_ascii_digit() => add(&mut res, &num::digits_words(&d.to_string())),
            _ => {}
        }
    }
    flush_url_word(&mut res, &mut word);
    res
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
                '&' => add(&mut res, "na"),
                '+' => add(&mut res, "jumlisha"),
                '=' => add(&mut res, "ni sawa na"),
                '%' => add(&mut res, "asilimia"),
                '@' => add(&mut res, "at"),
                '/' => add(&mut res, "mkwaju"),
                '$' => add(&mut res, "dola"),
                '\u{20ac}' => add(&mut res, "yuro"),
                '\u{a3}' => add(&mut res, "pauni"),
                '\u{b0}' => add(&mut res, "nyuzi"),
                '<' => add(&mut res, "ndogo kuliko"),
                '>' => add(&mut res, "kubwa kuliko"),
                '*' => add(&mut res, "nyota"),
                '#' => add(&mut res, "hashi"),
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

fn flush_word(res: &mut String, word: &mut String) {
    if !word.is_empty() {
        let w = word.trim_end_matches('-').to_string();
        // a word that is an abbreviation is expanded here as well (a second pass would expand it: idempotence)
        let w = ABBR.iter().find(|(a, _)| *a == w.as_str()).map_or(w.clone(), |(_, full)| full.to_string());
        add(res, &w);
        word.clear();
    }
}

fn flush_digits(res: &mut String, d: &mut String) {
    if !d.is_empty() {
        let w = num::number_words(d).unwrap_or_else(|| num::digits_words(d));
        add(res, &w);
        d.clear();
    }
}

/// One token (its core, without the marks around it) as words. The second value is how many
/// following tokens were used.
fn handle(toks: &[String], i: usize) -> (String, usize) {
    let raw = &toks[i];
    let neg = {
        let mut cs = raw.chars();
        matches!(cs.next(), Some('-')) && matches!(cs.next(), Some(d) if d.is_ascii_digit())
    };
    let (core, _) = split_token(raw);
    if core.is_empty() {
        return (String::new(), 0);
    }
    let next_core: Option<String> = toks.get(i + 1).filter(|t| t.as_str() != "\n" && t.as_str() != "\u{2014}").map(|t| split_token(t).0);
    let next: Option<&str> = next_core.as_deref().filter(|s| !s.is_empty());
    let ch: Vec<char> = core.chars().collect();

    // addresses
    if core.contains("://") || core.starts_with("www.") || is_email(&core) || is_domain(&core) {
        return (read_url(&core), 0);
    }
    // money with the symbol or the code before the number
    for (sym, word) in CUR {
        if let Some(rest) = core.strip_prefix(*sym) {
            if rest.is_empty() {
                if let Some(nx) = next {
                    if num::parse_number(nx).is_some() {
                        if let Some(w) = money(word, nx, false) {
                            return (w, 1);
                        }
                    }
                }
            } else if num::parse_number(rest).is_some() {
                if let Some(w) = money(word, rest, neg) {
                    return (w, 0);
                }
            }
        }
    }
    // saa + a clock time
    if core == "saa" {
        if let Some(nx) = next {
            if let Some((h, m, s, ap)) = parse_clock(nx) {
                if let Some(w) = num::time_words(h, m, s, ap) {
                    return (w, 1);
                }
            }
        }
    }
    // dates and fractions
    if let Some(w) = date_of(&core) {
        return (w, 0);
    }
    // clock times
    if let Some((h, m, s, ap)) = parse_clock(&core) {
        let mut ap = ap;
        let mut used = 0;
        if ap.is_none() {
            match next {
                Some("am") | Some("a.m") => {
                    ap = Some(false);
                    used = 1;
                }
                Some("pm") | Some("p.m") => {
                    ap = Some(true);
                    used = 1;
                }
                _ => {}
            }
        }
        if let Some(w) = num::time_words(h, m, s, ap) {
            return (w, used);
        }
    }
    // an agreement prefix and 1 or 2
    if ORD_PREFIX.contains(&core.as_str()) {
        if let Some(nx) = next {
            if nx == "1" || nx == "2" {
                let n: u64 = if nx == "1" { 1 } else { 2 };
                if let Some(o) = num::ordinal(n) {
                    return (format!("{} {}", core, o), 1);
                }
            }
        }
    }
    // telephone-like numbers and long digit strings, digit by digit
    {
        let plus = ch[0] == '+';
        let body: String = if plus { ch[1..].iter().collect() } else { core.clone() };
        if is_digit_str(&body) {
            let phone = (plus && body.len() >= 2) || (body.len() >= 3 && body.starts_with('0')) || (body.len() == 12 && (body.starts_with("255") || body.starts_with("254")));
            if phone {
                let mut words = String::new();
                if plus {
                    words.push_str("jumlisha ");
                }
                words.push_str(&num::digits_words(&body));
                let mut used = 0;
                while used < 4 {
                    match toks.get(i + 1 + used) {
                        Some(t) if is_digit_str(t) && t.len() >= 2 && t.len() <= 4 => {
                            words.push(' ');
                            words.push_str(&num::digits_words(t));
                            used += 1;
                        }
                        _ => break,
                    }
                }
                return (words, used);
            }
        }
        // 0712-345-678
        let groups: Vec<&str> = core.split('-').collect();
        if groups.len() >= 3 && groups.iter().all(|g| is_digit_str(g)) && groups.iter().map(|g| g.len()).sum::<usize>() >= 7 {
            return (num::digits_words(&core), 0);
        }
    }
    // percent
    if let Some(p) = core.strip_suffix('%') {
        if let Some(w) = nw(p, neg) {
            return (format!("asilimia {}", w), 0);
        }
    }
    // ranges: 10-20, 10-20 km
    if let Some(p) = core.find('-') {
        if p > 0 {
            let a = &core[..p];
            let b = &core[p + 1..];
            if num::parse_number(a).is_some() && b.chars().next().map_or(false, |c| c.is_ascii_digit()) {
                let bch: Vec<char> = b.chars().collect();
                let k = num_prefix(&bch);
                let bn: String = bch[..k].iter().collect();
                let bs: String = bch[k..].iter().collect();
                if let (Some(wa), Some(wb)) = (num::number_words(a), num::number_words(&bn)) {
                    let (unit, used): (Option<&str>, usize) = if bs.is_empty() {
                        match next.and_then(unit_word) {
                            Some(u) => (Some(u), 1),
                            None => (None, 0),
                        }
                    } else {
                        (unit_word(&bs), 0)
                    };
                    if bs.is_empty() || unit.is_some() {
                        return match unit {
                            Some(u) => (format!("{} {} hadi {}", u, wa, wb), used),
                            None => (format!("{} hadi {}", wa, wb), 0),
                        };
                    }
                }
            }
        }
    }
    // numbers, with a unit, a percent sign or a currency after them
    if ch[0].is_ascii_digit() {
        let k = num_prefix(&ch);
        let numeric: String = ch[..k].iter().collect();
        let suffix: String = ch[k..].iter().collect();
        if let Some(w) = nw(&numeric, neg) {
            if suffix.is_empty() {
                if let Some(nx) = next {
                    if nx == "%" {
                        return (format!("asilimia {}", w), 1);
                    }
                    if let Some(u) = unit_word(nx) {
                        return (format!("{} {}", u, w), 1);
                    }
                    if let Some(c) = cur_word(nx) {
                        if let Some(m) = money(c, &numeric, neg) {
                            return (m, 1);
                        }
                    }
                }
                return (w, 0);
            }
            if let Some(u) = unit_word(&suffix) {
                return (format!("{} {}", u, w), 0);
            }
            if let Some(c) = cur_word(&suffix) {
                if let Some(m) = money(c, &numeric, neg) {
                    return (m, 0);
                }
            }
            // 5000/= and 5000/-: shillings
            if suffix == "/=" || suffix == "/" {
                if let Some(m) = money("shilingi", &numeric, neg) {
                    return (m, 0);
                }
            }
        }
    }
    if let Some((_, full)) = ABBR.iter().find(|(a, _)| *a == core.as_str()) {
        return (full.to_string(), 0);
    }
    (general(&ch), 0)
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokens(chars);
    let mut out = String::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "\n" {
            // two line breaks, so that a second pass sees a paragraph again (idempotence)
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            i += 1;
            continue;
        }
        let (words, used) = handle(&toks, i);
        let (_, mut trail) = split_token(&toks[i + used]);
        // the dot of an abbreviation is not a sentence end ("n.k." keeps it)
        if used == 0 {
            let (core, _) = split_token(&toks[i]);
            if ABBR.iter().any(|(a, _)| *a == core.as_str()) && core != "n.k" && trail.starts_with('.') {
                trail.remove(0);
            }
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
