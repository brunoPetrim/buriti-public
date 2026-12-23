//! Text normalisation for Italian: lowercase, NFC composition of the Latin letters of the language
//! (no crate), quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates,
//! units, abbreviations and symbols written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and `\u{e0} \u{e8} \u{e9} \u{ec} \u{f2} \u{f3}
//! \u{f9}`), the apostrophe of an elision BETWEEN letters (l'amico), spaces, hyphens inside words, the
//! pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n` for a paragraph
//! break. Everything else is dropped (letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a URL is read piece by piece ("esempio punto it"), "www" as "vu vu vu"; an e-mail address as
//!   "nome chiocciola esempio punto it"; at most 40 pieces are read of one address;
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - hours are "le dieci e trenta", "l'una", "mezzanotte"; the first of a month is "il primo";
//! - the period after an abbreviation is not a sentence end, except for "ecc.";
//! - a unit is read only right after a number ("5 m" is "cinque metri", a lone "m" stays "m");
//! - a number with a plus sign or a leading zero (and 9 or more digits) is read digit by digit
//!   (telephone numbers); a range "10-20" is "dieci a venti".

use super::it_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural, gender: 0 invariable, 1 masculine, 2 feminine) read after a number.
const UNITS: &[(&str, &str, &str, u8)] = &[
    ("kg", "chilogrammo", "chilogrammi", 1),
    ("km", "chilometro", "chilometri", 1),
    ("cm", "centimetro", "centimetri", 1),
    ("mm", "millimetro", "millimetri", 1),
    ("m", "metro", "metri", 1),
    ("mq", "metro quadrato", "metri quadrati", 1),
    ("g", "grammo", "grammi", 1),
    ("mg", "milligrammo", "milligrammi", 1),
    ("ml", "millilitro", "millilitri", 1),
    ("l", "litro", "litri", 1),
    ("h", "ora", "ore", 2),
    ("min", "minuto", "minuti", 1),
    ("s", "secondo", "secondi", 1),
    ("km/h", "chilometro orario", "chilometri orari", 1),
    ("\u{b0}c", "grado celsius", "gradi celsius", 1),
    ("\u{ba}c", "grado celsius", "gradi celsius", 1),
    ("euro", "euro", "euro", 1),
    ("%", "per cento", "per cento", 0),
    ("am", "del mattino", "del mattino", 0),
    ("a.m", "del mattino", "del mattino", 0),
    ("pm", "del pomeriggio", "del pomeriggio", 0),
    ("p.m", "del pomeriggio", "del pomeriggio", 0),
];

/// Abbreviations read without a number (the dot is dropped before the lookup).
const ABBR: &[(&str, &str)] = &[
    ("sig", "signor"),
    ("sig.ra", "signora"),
    ("sig.na", "signorina"),
    ("dott", "dottor"),
    ("dott.ssa", "dottoressa"),
    ("dr", "dottor"),
    ("prof", "professor"),
    ("prof.ssa", "professoressa"),
    ("ing", "ingegner"),
    ("avv", "avvocato"),
    ("geom", "geometra"),
    ("rag", "ragionier"),
    ("ecc", "eccetera"),
    ("es", "per esempio"),
    ("pag", "pagina"),
    ("pagg", "pagine"),
    ("tel", "telefono"),
    ("cfr", "confronta"),
    ("ca", "circa"),
    ("ns", "nostro"),
    ("vs", "vostro"),
    ("n\u{b0}", "numero"),
    ("n\u{ba}", "numero"),
    ("s.p.a", "societ\u{e0} per azioni"),
    ("s.r.l", "societ\u{e0} a responsabilit\u{e0} limitata"),
    ("p.es", "per esempio"),
    ("ad.es", "ad esempio"),
];

/// A symbol token and its words.
const SYMBOLS: &[(char, &str)] = &[
    ('&', "e"),
    ('+', "pi\u{f9}"),
    ('=', "uguale a"),
    ('%', "per cento"),
    ('@', "chiocciola"),
    ('/', "barra"),
    ('\\', "barra rovesciata"),
    ('$', "dollaro"),
    ('\u{20ac}', "euro"),
    ('\u{a3}', "sterline"),
    ('\u{a5}', "yen"),
    ('\u{b0}', "gradi"),
    ('<', "minore di"),
    ('>', "maggiore di"),
    ('*', "asterisco"),
    ('#', "cancelletto"),
    ('_', "trattino basso"),
    ('\u{a7}', "paragrafo"),
    ('\u{a9}', "copyright"),
];

/// (symbol, singular, plural) of the currencies written before or after an amount.
fn currency_of(sym: &str) -> Option<(&'static str, &'static str)> {
    match sym {
        "\u{20ac}" | "eur" | "euro" => Some(("euro", "euro")),
        "$" | "usd" => Some(("dollaro", "dollari")),
        "\u{a3}" | "gbp" => Some(("sterlina", "sterline")),
        "\u{a5}" => Some(("yen", "yen")),
        "r$" => Some(("real", "real")),
        _ => None,
    }
}

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{300}') | ('a', '\u{301}') | ('a', '\u{302}') => '\u{e0}',
        ('e', '\u{300}') => '\u{e8}',
        ('e', '\u{301}') => '\u{e9}',
        ('e', '\u{302}') => '\u{e8}',
        ('i', '\u{300}') | ('i', '\u{301}') | ('i', '\u{302}') => '\u{ec}',
        ('o', '\u{300}') => '\u{f2}',
        ('o', '\u{301}') => '\u{f3}',
        ('o', '\u{302}') => '\u{f2}',
        ('u', '\u{300}') | ('u', '\u{301}') | ('u', '\u{302}') => '\u{f9}',
        ('c', '\u{327}') => 'c',
        ('n', '\u{303}') => 'n',
        ('a', '\u{308}') => 'a',
        ('o', '\u{308}') => 'o',
        ('u', '\u{308}') => 'u',
        _ => return None,
    })
}

/// A precomposed letter of another language or an accent variant, folded to the Italian set.
fn fold(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{e1}' | '\u{e2}' => "\u{e0}",
        '\u{ea}' => "\u{e8}",
        '\u{ed}' | '\u{ee}' | '\u{ef}' => "\u{ec}",
        '\u{f4}' => "\u{f2}",
        '\u{fa}' | '\u{fb}' => "\u{f9}",
        '\u{e4}' | '\u{e3}' | '\u{e5}' => "a",
        '\u{eb}' => "e",
        '\u{f6}' | '\u{f5}' | '\u{f8}' => "o",
        '\u{fc}' => "u",
        '\u{e7}' => "c",
        '\u{f1}' => "n",
        '\u{df}' => "ss",
        '\u{e6}' => "ae",
        '\u{153}' => "oe",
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
    c.is_ascii_lowercase() || matches!(c, '\u{e0}' | '\u{e8}' | '\u{e9}' | '\u{ec}' | '\u{f2}' | '\u{f3}' | '\u{f9}')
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

/// Whitespace-separated chunks; quotes vanish (an apostrophe between two letters stays), brackets
/// and dashes become tokens of their own, two or more line breaks become the paragraph token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for (idx, &c) in chars.iter().enumerate() {
        match c {
            '\'' | '\u{2019}' | '\u{2018}' => {
                let prev_letter = idx > 0 && is_letter(chars[idx - 1]);
                let next_letter = idx + 1 < chars.len() && is_letter(chars[idx + 1]);
                if prev_letter && next_letter && !in_ws {
                    cur.push('\'');
                }
                continue;
            }
            '"' | '`' | '\u{201c}' | '\u{201d}' | '\u{ab}' | '\u{bb}' | '\u{201e}' => continue,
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
    while a < ch.len() && matches!(ch[a], '-' | '*' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\' | '<' | '>' | '\u{bf}' | '\u{a1}') {
        a += 1;
    }
    let mut b = ch.len();
    while b > a && (is_pause_char(ch[b - 1]) || matches!(ch[b - 1], '-' | '*' | '_' | '~' | '^' | '|' | '\\')) {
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

fn parse_time(core: &str) -> Option<(u64, u64)> {
    let ch: Vec<char> = core.chars().collect();
    let mut i = 0;
    while i < ch.len() && ch[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i > 2 || i >= ch.len() || (ch[i] != 'h' && ch[i] != ':') {
        return None;
    }
    let h: u64 = ch[..i].iter().collect::<String>().parse().ok()?;
    let rest: String = ch[i + 1..].iter().collect();
    if rest.is_empty() {
        return if ch[i] == 'h' { Some((h, 0)) } else { None };
    }
    if rest.len() == 2 && is_digit_str(&rest) {
        return Some((h, rest.parse().ok()?));
    }
    None
}

fn unit_entry(abbr: &str) -> Option<&'static (&'static str, &'static str, &'static str, u8)> {
    UNITS.iter().find(|(a, _, _, _)| *a == abbr)
}

/// The number words (numeric text already read) followed by the unit, with "un"/"una" for one.
fn with_unit(numeric: &str, words: &str, abbr: &str) -> Option<String> {
    let (_, s, p, g) = unit_entry(abbr)?;
    let one = numeric == "1";
    if one && abbr == "h" {
        return Some("un'ora".to_string());
    }
    let w = if *g == 0 { words.to_string() } else { num::with_gender(words, *g == 2) };
    let w = if one && *g == 0 { words.to_string() } else { w };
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
        } else if c == '\'' && !word.is_empty() && i + 1 < n && is_letter(ch[i + 1]) {
            word.push('\'');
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

/// The pieces of an address (URL or e-mail) as words: letters and digits are read, the separators
/// are named. At most 40 pieces.
fn address_words(s: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut run = String::new();
    let mut kind = 0u8; // 1 letters, 2 digits
    fn flush(out: &mut Vec<String>, run: &mut String, kind: &mut u8) {
        if run.is_empty() {
            return;
        }
        if *kind == 2 {
            out.push(number_or_digits(run));
        } else if run.as_str() == "www" {
            out.push("vu vu vu".to_string());
        } else if let Some((_, full)) = ABBR.iter().find(|(a, _)| *a == run.as_str()) {
            // an abbreviation is expanded here too, so that a second pass finds nothing left to expand
            out.push(full.to_string());
        } else {
            out.push(run.clone());
        }
        run.clear();
        *kind = 0;
    }
    for c in s.chars() {
        if out.len() >= 40 {
            break;
        }
        if is_letter(c) {
            if kind == 2 {
                flush(&mut out, &mut run, &mut kind);
            }
            run.push(c);
            kind = 1;
        } else if c.is_ascii_digit() {
            if kind == 1 {
                flush(&mut out, &mut run, &mut kind);
            }
            run.push(c);
            kind = 2;
        } else {
            flush(&mut out, &mut run, &mut kind);
            let w = match c {
                '.' => "punto",
                '/' => "barra",
                '-' => "trattino",
                '_' => "trattino basso",
                '@' => "chiocciola",
                '?' => "punto interrogativo",
                '=' => "uguale",
                '&' => "e commerciale",
                ':' => "due punti",
                '#' => "cancelletto",
                '+' => "pi\u{f9}",
                _ => "",
            };
            if !w.is_empty() {
                out.push(w.to_string());
            }
        }
    }
    flush(&mut out, &mut run, &mut kind);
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
            if sep == '/' {
                let ws: Vec<String> = parts.iter().map(|p| number_or_digits(p)).collect();
                return Some(ws.join(" barra "));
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
    core.starts_with('0') || core.starts_with('+') || (digits >= 9 && core.chars().all(|c| c.is_ascii_digit()))
}

/// One token (its core, without the marks around it) as words. `next` is the core of the next
/// token; the second value is how many following tokens were used (0 or 1).
fn handle(core: &str, next: Option<&str>) -> (String, usize) {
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
        let rest: String = ch[1..].iter().collect();
        return (format!("cancelletto {}", general(&rest.chars().collect::<Vec<char>>())), 0);
    }
    // money: a symbol before the amount ("12,50 euro" is below; here "\u{20ac}12,50", "$ 3", "r$ 12,50")
    for sym in ["r$", "\u{20ac}", "$", "\u{a3}", "\u{a5}"] {
        if let Some(rest) = core.strip_prefix(sym) {
            let (s1, p1) = currency_of(sym).unwrap_or(("euro", "euro"));
            if !rest.is_empty() {
                if let Some(w) = num::currency_words(rest, s1, p1) {
                    return (w, 0);
                }
            } else if let Some(nx) = next {
                if let Some(w) = num::currency_words(nx, s1, p1) {
                    return (w, 1);
                }
            }
        }
    }
    // dates 31/12/2026
    if let Some(w) = date_parts(core) {
        return (w, 0);
    }
    // phone-like digit strings
    if is_phone_like(core) {
        let w = num::digits_words(core);
        return (if core.starts_with('+') { format!("pi\u{f9} {}", w) } else { w }, 0);
    }
    if core.starts_with('+') && ch.len() > 1 && ch[1..].iter().all(|c| c.is_ascii_digit()) {
        let digits: String = ch[1..].iter().collect();
        let w = if digits.len() <= 3 && !digits.starts_with('0') { number_or_digits(&digits) } else { num::digits_words(&digits) };
        return (format!("pi\u{f9} {}", w), 0);
    }
    // times 10h30, 10:30, 10h
    if let Some((h, m)) = parse_time(core) {
        if let Some(mut w) = num::time_words(h, m) {
            let mut used = 0;
            if let Some(nx) = next {
                let part = match nx {
                    "am" | "a.m" => Some("del mattino"),
                    "pm" | "p.m" => Some("del pomeriggio"),
                    _ => None,
                };
                if let Some(p) = part {
                    w = format!("{} {}", w, p);
                    used = 1;
                }
            }
            return (w, used);
        }
    }
    // percent
    if let Some(p) = core.strip_suffix('%') {
        if let Some(w) = num::number_words(p) {
            return (format!("{} per cento", w), 0);
        }
    }
    // ordinals 1\u{ba} 2\u{aa} 3\u{b0}
    if let Some(&last) = ch.last() {
        if matches!(last, '\u{ba}' | '\u{aa}' | '\u{b0}') && ch.len() > 1 && ch[..ch.len() - 1].iter().all(|c| c.is_ascii_digit()) {
            let s: String = ch[..ch.len() - 1].iter().collect();
            if let Ok(n) = s.parse::<u64>() {
                let degrees = last == '\u{b0}' && n > 12;
                if !degrees {
                    let w = num::ordinal(n, last == '\u{aa}').or_else(|| num::cardinal(n)).unwrap_or_else(|| num::digits_words(&s));
                    return (w, 0);
                }
                let w = num::cardinal(n).unwrap_or_else(|| num::digits_words(&s));
                return (format!("{} gradi", w), 0);
            }
        }
    }
    // currency after the amount: 12,50\u{20ac}
    for sym in ["\u{20ac}", "$", "\u{a3}"] {
        if let Some(amount) = core.strip_suffix(sym) {
            if !amount.is_empty() && amount.chars().next().map_or(false, |c| c.is_ascii_digit()) {
                let (s1, p1) = currency_of(sym).unwrap_or(("euro", "euro"));
                if let Some(w) = num::currency_words(amount, s1, p1) {
                    return (w, 0);
                }
            }
        }
    }
    // a range 10-20
    if let Some((a, b)) = core.split_once('-') {
        if is_digit_str(a) && is_digit_str(b) {
            return (format!("{} a {}", number_or_digits(a), number_or_digits(b)), 0);
        }
    }
    // numbers, with a unit or a currency after them
    if ch[0].is_ascii_digit() {
        let k = num_prefix(&ch);
        let numeric: String = ch[..k].iter().collect();
        let suffix: String = ch[k..].iter().collect();
        if let Some(w) = num::number_words(&numeric) {
            // the amount of a currency symbol that follows as the next token
            if suffix.is_empty() {
                if let Some(nx) = next {
                    if let Some((s1, p1)) = currency_of(nx) {
                        if let Some(cw) = num::currency_words(&numeric, s1, p1) {
                            return (cw, 1);
                        }
                    }
                    if unit_entry(nx).is_some() {
                        let pure_int = num::whole_value(&numeric).is_some();
                        // a fraction is plural ("uno virgola cinque metri")
                        let numeric_one = if pure_int { numeric.as_str() } else { "x" };
                        if let Some(r) = with_unit(numeric_one, &w, nx) {
                            return (r, 1);
                        }
                    }
                }
                return (w, 0);
            }
            if unit_entry(&suffix).is_some() {
                let pure_int = num::whole_value(&numeric).is_some();
                let numeric_one = if pure_int { numeric.as_str() } else { "x" };
                if let Some(r) = with_unit(numeric_one, &w, &suffix) {
                    return (r, 0);
                }
            }
        }
    }
    if let Some((_, full)) = ABBR.iter().find(|(a, _)| *a == core) {
        return (full.to_string(), 0);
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
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "\n" {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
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
        let (core, _) = split_token(tok);
        let next_core = toks.get(i + 1).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0);
        let (mut words, used) = handle(&core, next_core.as_deref());
        // a symbol that `split_token` trims away (* _ \ < >) is read when it stands alone
        if core.is_empty() && !neg && tok.chars().count() == 1 {
            if let Some(c) = tok.chars().next() {
                if let Some(w) = symbol_words(c) {
                    words = w.to_string();
                }
            }
        }
        if neg && !words.is_empty() {
            words = format!("meno {}", words);
        }
        let (_, mut trail) = split_token(&toks[i + used]);
        if used == 0 && ABBR.iter().any(|(a, _)| *a == core) && core != "ecc" && trail.starts_with('.') {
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
