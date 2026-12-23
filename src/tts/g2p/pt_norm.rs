//! Text normalisation for Brazilian Portuguese: lowercase, NFC composition of the Latin letters of
//! the language (no crate), quotes and brackets, dashes, numbers, ordinals, percentages, money,
//! times, dates, units and abbreviations written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and the Portuguese accented set), spaces,
//! hyphens inside words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and
//! `\n` for a paragraph break. Everything else is dropped (documented: letters of other scripts
//! and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a URL becomes the word "link" and an e-mail address "endereço de e-mail" (reading them out
//!   character by character is worse for a listener);
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - feminine "uma"/"duas" only for hours; everything else is masculine ("duzentos" even before
//!   a feminine noun);
//! - the period after an abbreviation is not a sentence end, except for "etc.";
//! - a unit is read only right after a number ("5 m" is "cinco metros", a lone "m" stays "m").

use super::pt_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural) read after a number.
const UNITS: &[(&str, &str, &str)] = &[
    ("kg", "quilograma", "quilogramas"),
    ("km", "quilômetro", "quilômetros"),
    ("cm", "centímetro", "centímetros"),
    ("mm", "milímetro", "milímetros"),
    ("m", "metro", "metros"),
    ("g", "grama", "gramas"),
    ("mg", "miligrama", "miligramas"),
    ("ml", "mililitro", "mililitros"),
    ("l", "litro", "litros"),
    ("h", "hora", "horas"),
    ("min", "minuto", "minutos"),
    ("s", "segundo", "segundos"),
    ("km/h", "quilômetro por hora", "quilômetros por hora"),
    ("\u{ba}c", "grau celsius", "graus celsius"),
    ("\u{b0}c", "grau celsius", "graus celsius"),
];

/// Abbreviations read without a number (the dot is dropped before the lookup).
const ABBR: &[(&str, &str)] = &[
    ("sr", "senhor"),
    ("sra", "senhora"),
    ("srta", "senhorita"),
    ("dr", "doutor"),
    ("dra", "doutora"),
    ("prof", "professor"),
    ("profa", "professora"),
    ("av", "avenida"),
    ("etc", "etcétera"),
    ("obs", "observação"),
    ("tel", "telefone"),
    ("cia", "companhia"),
    ("ltda", "limitada"),
];

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{301}') => 'á',
        ('e', '\u{301}') => 'é',
        ('i', '\u{301}') => 'í',
        ('o', '\u{301}') => 'ó',
        ('u', '\u{301}') => 'ú',
        ('a', '\u{300}') => 'à',
        ('a', '\u{302}') => 'â',
        ('e', '\u{302}') => 'ê',
        ('o', '\u{302}') => 'ô',
        ('a', '\u{303}') => 'ã',
        ('o', '\u{303}') => 'õ',
        ('u', '\u{308}') => 'ü',
        ('c', '\u{327}') => 'ç',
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
            push_composed(&mut out, lc);
        }
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'á' | 'à' | 'â' | 'ã' | 'ç' | 'é' | 'ê' | 'í' | 'ó' | 'ô' | 'õ' | 'ú' | 'ü')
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
                // a paragraph break right before this mark is kept (a second pass sees the dash or bracket the first pass produced)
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

fn unit_words(abbr: &str, one: bool) -> Option<&'static str> {
    UNITS.iter().find(|(a, _, _)| *a == abbr).map(|(_, s, p)| if one { *s } else { *p })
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
                '&' => add(&mut res, "e"),
                '+' => add(&mut res, "mais"),
                '=' => add(&mut res, "igual a"),
                '%' => add(&mut res, "por cento"),
                '@' => add(&mut res, "arroba"),
                '/' => add(&mut res, "barra"),
                '$' => add(&mut res, "cifrão"),
                '\u{b0}' => add(&mut res, "graus"),
                '<' => add(&mut res, "menor que"),
                '>' => add(&mut res, "maior que"),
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
        // an abbreviation glued to other characters ("etc.R$") is read in full here too, so that a second pass finds nothing new (idempotence)
        let w = match ABBR.iter().find(|(ab, _)| *ab == w.to_lowercase()) {
            Some((_, full)) => full.to_string(),
            None => w,
        };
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

/// One token (its core, without the marks around it) as words. `next` is the core of the next
/// token; the second value is how many following tokens were used (0 or 1).
fn handle(core: &str, next: Option<&str>) -> (String, usize) {
    if core.is_empty() {
        return (String::new(), 0);
    }
    let ch: Vec<char> = core.chars().collect();
    if core.contains("://") || core.starts_with("www.") {
        return ("link".to_string(), 0);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return ("endereço de e-mail".to_string(), 0);
        }
    }
    // money: r$ 12,50
    if core.starts_with("r$") {
        let rest: String = ch[2..].iter().collect();
        if !rest.is_empty() {
            if let Some(w) = num::currency_words(&rest) {
                return (w, 0);
            }
        } else if let Some(nx) = next {
            if let Some(w) = num::currency_words(nx) {
                return (w, 1);
            }
        }
    }
    // dates 22/12/2026
    let parts: Vec<&str> = core.split('/').collect();
    if parts.len() == 3 && parts.iter().all(|p| is_digit_str(p) && p.len() <= 4) {
        let v: Vec<u64> = parts.iter().map(|p| p.parse::<u64>().unwrap_or(0)).collect();
        if let Some(w) = num::date_words(v[0], v[1], v[2]) {
            return (w, 0);
        }
        let ws: Vec<String> = parts.iter().map(|p| num::number_words(p).unwrap_or_else(|| num::digits_words(p))).collect();
        return (ws.join(" barra "), 0);
    }
    // times 10h30, 10:30, 10h
    if let Some((h, m)) = parse_time(core) {
        if let Some(w) = num::time_words(h, m) {
            return (w, 0);
        }
    }
    // percent
    if let Some(p) = core.strip_suffix('%') {
        if let Some(w) = num::number_words(p) {
            return (format!("{} por cento", w), 0);
        }
    }
    // ordinals 1º 2ª
    if let Some(&last) = ch.last() {
        if matches!(last, '\u{ba}' | '\u{aa}' | '\u{b0}') && ch.len() > 1 && ch[..ch.len() - 1].iter().all(|c| c.is_ascii_digit()) {
            let s: String = ch[..ch.len() - 1].iter().collect();
            if let Ok(n) = s.parse::<u64>() {
                let w = num::ordinal(n, last == '\u{aa}').or_else(|| num::cardinal(n)).unwrap_or_else(|| num::digits_words(&s));
                return (w, 0);
            }
        }
    }
    // numbers, with a unit after them
    if ch[0].is_ascii_digit() {
        let k = num_prefix(&ch);
        let numeric: String = ch[..k].iter().collect();
        let suffix: String = ch[k..].iter().collect();
        if let Some(w) = num::number_words(&numeric) {
            let one = numeric == "1";
            if suffix.is_empty() {
                if let Some(nx) = next {
                    if let Some(u) = unit_words(nx, one) {
                        // hours are feminine: uma hora, duas horas
                        let ww = if nx == "h" { numeric.parse::<u64>().ok().and_then(num::cardinal_fem).unwrap_or_else(|| w.clone()) } else { w.clone() };
                        return (format!("{} {}", ww, u), 1);
                    }
                }
                return (w, 0);
            }
            if let Some(u) = unit_words(&suffix, one) {
                return (format!("{} {}", w, u), 0);
            }
        }
    }
    if let Some((_, full)) = ABBR.iter().find(|(a, _)| *a == core) {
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
        let (core, _) = split_token(&toks[i]);
        let next_core = toks.get(i + 1).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0);
        let (words, used) = handle(&core, next_core.as_deref());
        let (_, mut trail) = split_token(&toks[i + used]);
        // the dot of an abbreviation is not a sentence end ("etc." keeps it)
        if used == 0 && ABBR.iter().any(|(a, _)| *a == core) && core != "etc" && trail.starts_with('.') {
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
