//! Text normalisation for Dutch (Netherlands): lowercase, NFC composition of the letters of the language
//! (no crate), quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates, units
//! and abbreviations written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and the accented set á à â ä é è ê ë í ì î ï ó ò ô ö ú ù û ü ç),
//! spaces, hyphens inside words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own
//! and `\n` for a paragraph break. Everything else is dropped (documented: letters of other scripts and
//! emoji are not read). Other Latin letters are folded to the nearest Dutch ones (å to a, ø to o, ß to ss,
//! ñ to nj).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a URL is read piece by piece (`wee wee wee punt exemplo punt invalid`), an e-mail address as
//!   `user apenstaartje exemplo punt invalid`; the scheme (`https://`) is not read;
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - `'s` at the start of a word (`'s ochtends`) is read `des`;
//! - a digit string that starts with 0 and has 9 or 10 digits (a Dutch telephone number, also in groups such
//!   as `06 12 34 56 78`, `020-1234567`), a `+` prefix with digits and a number that starts with 0 and has 4 or
//!   more digits are read digit by digit; any other run of digits is a number;
//! - the period after an abbreviation is not a sentence end, except for `etc.`;
//! - a unit is read only right after a number (`5 m` is `vijf meter`, a lone `m` stays `m`); the units are
//!   not pluralised (`vijf kilometer`), except minuten and seconden and graden;
//! - ordinals are written `1e`, `2de`, `3de`, `8ste`, `21ste`.

use super::nl_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural) read after a number.
const UNITS: &[(&str, &str, &str)] = &[
    ("km/h", "kilometer per uur", "kilometer per uur"),
    ("m/s", "meter per seconde", "meter per seconde"),
    ("km2", "vierkante kilometer", "vierkante kilometer"),
    ("km\u{b2}", "vierkante kilometer", "vierkante kilometer"),
    ("m2", "vierkante meter", "vierkante meter"),
    ("m\u{b2}", "vierkante meter", "vierkante meter"),
    ("m3", "kubieke meter", "kubieke meter"),
    ("m\u{b3}", "kubieke meter", "kubieke meter"),
    ("kg", "kilogram", "kilogram"),
    ("km", "kilometer", "kilometer"),
    ("cm", "centimeter", "centimeter"),
    ("mm", "millimeter", "millimeter"),
    ("m", "meter", "meter"),
    ("g", "gram", "gram"),
    ("mg", "milligram", "milligram"),
    ("ml", "milliliter", "milliliter"),
    ("cl", "centiliter", "centiliter"),
    ("dl", "deciliter", "deciliter"),
    ("l", "liter", "liter"),
    ("h", "uur", "uur"),
    ("min", "minuut", "minuten"),
    ("s", "seconde", "seconden"),
    ("ms", "milliseconde", "milliseconden"),
    ("kb", "kilobyte", "kilobyte"),
    ("mb", "megabyte", "megabyte"),
    ("gb", "gigabyte", "gigabyte"),
    ("tb", "terabyte", "terabyte"),
    ("hz", "hertz", "hertz"),
    ("khz", "kilohertz", "kilohertz"),
    ("mhz", "megahertz", "megahertz"),
    ("ghz", "gigahertz", "gigahertz"),
    ("kw", "kilowatt", "kilowatt"),
    ("\u{b0}c", "graad celsius", "graden celsius"),
    ("\u{ba}c", "graad celsius", "graden celsius"),
    ("\u{b0}f", "graad fahrenheit", "graden fahrenheit"),
    ("\u{ba}f", "graad fahrenheit", "graden fahrenheit"),
    ("\u{b0}", "graad", "graden"),
];

/// (abbreviation, full form, needs a dot after it). The ones that need a dot are read only when the
/// dot is there (`ing.` is `ingenieur`, a lone `ing` stays a word).
const ABBR: &[(&str, &str, bool)] = &[
    ("dhr", "de heer", false),
    ("hr", "de heer", true),
    ("mw", "mevrouw", false),
    ("mevr", "mevrouw", false),
    ("mr", "meester", false),
    ("dr", "doctor", false),
    ("drs", "doctorandus", false),
    ("ir", "ingenieur", false),
    ("ing", "ingenieur", true),
    ("prof", "professor", false),
    ("bijv", "bijvoorbeeld", false),
    ("enz", "enzovoort", false),
    ("etc", "et cetera", false),
    ("ca", "circa", true),
    ("nr", "nummer", false),
    ("blz", "bladzijde", false),
    ("tel", "telefoon", false),
    ("afd", "afdeling", false),
    ("str", "straat", true),
    ("vs", "versus", false),
    ("excl", "exclusief", false),
    ("incl", "inclusief", false),
    ("max", "maximaal", true),
    ("st", "sint", true),
    ("jr", "junior", false),
    ("zgn", "zogenaamd", false),
    ("vnl", "voornamelijk", false),
    ("evt", "eventueel", false),
    ("resp", "respectievelijk", false),
];

/// Tokens (without the marks around them) with dots or slashes inside that are read as fixed phrases.
const FIXED: &[(&str, &str)] = &[
    ("a.m", "in de ochtend"),
    ("p.m", "in de middag"),
    ("o.a", "onder andere"),
    ("d.w.z", "dat wil zeggen"),
    ("m.b.t", "met betrekking tot"),
    ("t.o.v", "ten opzichte van"),
    ("i.v.m", "in verband met"),
    ("a.u.b", "alstublieft"),
    ("t.a.v", "ten aanzien van"),
    ("n.a.v", "naar aanleiding van"),
    ("z.o.z", "zie ommezijde"),
    ("b.v", "bijvoorbeeld"),
    ("e.d", "en dergelijke"),
    ("e.a", "en anderen"),
    ("d.m.v", "door middel van"),
    ("n.b", "nota bene"),
    ("p.s", "post scriptum"),
    ("i.p.v", "in plaats van"),
    ("m.a.w", "met andere woorden"),
    ("s.v.p", "alstublieft"),
    ("n.v", "naamloze vennootschap"),
    ("n.\u{ba}", "nummer"),
    ("n\u{ba}", "nummer"),
];

/// Two tokens that are one abbreviation (`a. m.`): each one has its dot.
const PAIRS: &[(&str, &str, &str)] = &[("a", "m", "in de ochtend"), ("p", "m", "in de middag"), ("o", "a", "onder andere"), ("e", "d", "en dergelijke"), ("b", "v", "bijvoorbeeld")];

/// Acronyms with a vowel that are spelled (the ones without a vowel are spelled by the g2p anyway).
const ACRONYMS: &[(&str, &str)] = &[
    ("usb", "uu es bee"),
    ("dna", "dee en aa"),
    ("eu", "ee uu"),
    ("ov", "oo vee"),
    ("ai", "aa ie"),
    ("usa", "uu es aa"),
    ("aow", "aa oo wee"),
    ("adhd", "aa dee haa dee"),
    ("cda", "see dee aa"),
    ("vvd", "vee vee dee"),
    ("pvda", "pee vee dee aa"),
    ("ufo", "uu ef oo"),
];

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{301}') => 'á',
        ('e', '\u{301}') => 'é',
        ('i', '\u{301}') => 'í',
        ('o', '\u{301}') => 'ó',
        ('u', '\u{301}') => 'ú',
        ('a', '\u{300}') => 'à',
        ('e', '\u{300}') => 'è',
        ('i', '\u{300}') => 'ì',
        ('o', '\u{300}') => 'ò',
        ('u', '\u{300}') => 'ù',
        ('a', '\u{302}') => 'â',
        ('e', '\u{302}') => 'ê',
        ('i', '\u{302}') => 'î',
        ('o', '\u{302}') => 'ô',
        ('u', '\u{302}') => 'û',
        ('a', '\u{308}') => 'ä',
        ('e', '\u{308}') => 'ë',
        ('i', '\u{308}') => 'ï',
        ('o', '\u{308}') => 'ö',
        ('u', '\u{308}') => 'ü',
        ('c', '\u{327}') => 'ç',
        _ => return None,
    })
}

/// A letter that is not Dutch, folded to the nearest letters of the language.
fn fold_char(c: char) -> Option<&'static str> {
    Some(match c {
        'ã' | 'å' | 'ā' | 'ă' | 'ą' => "a",
        'ē' | 'ė' | 'ę' | 'ě' => "e",
        'ī' | 'į' | 'ı' => "i",
        'õ' | 'ø' | 'ō' | 'ő' => "o",
        'ū' | 'ů' | 'ű' | 'ų' => "u",
        'ý' | 'ÿ' => "y",
        'ñ' | 'ń' | 'ň' => "nj",
        'š' | 'ś' | 'ş' => "s",
        'ž' | 'ź' | 'ż' => "z",
        'č' | 'ć' => "c",
        'ł' => "l",
        'ď' | 'đ' => "d",
        'ř' => "r",
        'ť' => "t",
        'ğ' => "g",
        'ß' => "ss",
        'æ' => "ae",
        'œ' => "oe",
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
    if let Some(f) = fold_char(c) {
        for x in f.chars() {
            out.push(x);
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
    c.is_ascii_lowercase() || matches!(c, 'á' | 'à' | 'â' | 'ä' | 'é' | 'è' | 'ê' | 'ë' | 'í' | 'ì' | 'î' | 'ï' | 'ó' | 'ò' | 'ô' | 'ö' | 'ú' | 'ù' | 'û' | 'ü' | 'ç')
}

/// `'s` standing alone at the start of a word (`'s ochtends`) becomes `des`.
fn fix_apostrophe_s(chars: &[char]) -> Vec<char> {
    let n = chars.len();
    let mut out: Vec<char> = Vec::with_capacity(n + 8);
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if (c == '\'' || c == '\u{2019}' || c == '\u{2018}') && (i == 0 || chars[i - 1].is_whitespace()) && i + 1 < n && chars[i + 1] == 's' && (i + 2 >= n || chars[i + 2].is_whitespace()) {
            out.push('d');
            out.push('e');
            out.push('s');
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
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
/// two or more line breaks become the paragraph token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for &c in chars {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '\u{201e}' | '"' | '\'' | '`' | '\u{ab}' | '\u{bb}' | '\u{bf}' | '\u{a1}' => continue,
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

/// (core, trailing pause marks without repeats). A `-` right before a digit is a sign and stays.
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() {
        let c = ch[a];
        let skip = matches!(c, '*' | '#' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\') || (c == '-' && !(a + 1 < ch.len() && ch[a + 1].is_ascii_digit()));
        if !skip {
            break;
        }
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

fn expand_word(w: &str) -> Option<&'static str> {
    if let Some((_, full)) = ACRONYMS.iter().find(|(a, _)| *a == w) {
        return Some(*full);
    }
    ABBR.iter().find(|(a, _, nd)| *a == w && !*nd).map(|(_, full, _)| *full)
}

fn flush_word(res: &mut String, word: &mut String) {
    if !word.is_empty() {
        let w = word.trim_end_matches('-').to_string();
        match expand_word(&w) {
            Some(full) => add(res, full),
            None => add(res, &w),
        }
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
                '&' => add(&mut res, "en"),
                '+' => add(&mut res, "plus"),
                '=' => add(&mut res, "is gelijk aan"),
                '%' => add(&mut res, "procent"),
                '@' => add(&mut res, "apenstaartje"),
                '/' => add(&mut res, "schuine streep"),
                '\\' => add(&mut res, "backslash"),
                '$' => add(&mut res, "dollar"),
                '\u{20ac}' => add(&mut res, "euro"),
                '\u{a3}' => add(&mut res, "pond"),
                '\u{b0}' => add(&mut res, "graden"),
                '<' => add(&mut res, "kleiner dan"),
                '>' => add(&mut res, "groter dan"),
                '*' => add(&mut res, "sterretje"),
                '#' => add(&mut res, "hekje"),
                '_' => add(&mut res, "laag streepje"),
                '\u{d7}' => add(&mut res, "keer"),
                '\u{f7}' => add(&mut res, "gedeeld door"),
                '\u{b1}' => add(&mut res, "plus min"),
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

fn link_word(res: &mut String, word: &mut String) {
    if word.is_empty() {
        return;
    }
    if word.as_str() == "www" {
        add(res, "wee wee wee");
    } else {
        add(res, word);
    }
    word.clear();
}

/// A URL or an e-mail address read piece by piece (the scheme is not read).
fn read_link(ch: &[char]) -> String {
    let s: String = ch.iter().collect();
    let rest: &str = match s.find("://") {
        Some(p) => &s[p + 3..],
        None => s.as_str(),
    };
    let mut res = String::new();
    let mut word = String::new();
    for c in rest.chars() {
        if is_letter(c) {
            word.push(c);
            continue;
        }
        link_word(&mut res, &mut word);
        if c.is_ascii_digit() {
            add(&mut res, num::digits_words(&c.to_string()).as_str());
            continue;
        }
        let w = match c {
            '.' => "punt",
            '/' => "schuine streep",
            ':' => "dubbele punt",
            '-' => "streepje",
            '_' => "laag streepje",
            '@' => "apenstaartje",
            '?' => "vraagteken",
            '=' => "is gelijk aan",
            '&' => "en",
            '#' => "hekje",
            '%' => "procent",
            '+' => "plus",
            _ => "",
        };
        add(&mut res, w);
    }
    link_word(&mut res, &mut word);
    res
}

fn unit_of(abbr: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    UNITS.iter().find(|u| u.0 == abbr)
}

fn cur_of_word(w: &str) -> Option<num::Cur> {
    match w {
        "\u{20ac}" | "eur" | "euro" => Some(num::Cur::Euro),
        "$" | "usd" | "dollar" => Some(num::Cur::Dollar),
        "\u{a3}" | "gbp" | "pond" => Some(num::Cur::Pound),
        _ => None,
    }
}

fn unit_phrase(numeric: &str, u: &(&str, &str, &str), one: bool) -> Option<String> {
    let w = num::number_words(numeric)?;
    Some(format!("{} {}", w, if one { u.1 } else { u.2 }))
}

/// One number (no range) with what follows it: a unit, a currency or a percent sign.
/// The second value is how many following tokens were used (0 or 1).
fn numeric_single(body: &[char], next: Option<&str>) -> Option<(String, usize)> {
    if body.is_empty() || !body[0].is_ascii_digit() {
        return None;
    }
    let k = num_prefix(body);
    let numeric: String = body[..k].iter().collect();
    let suffix: String = body[k..].iter().collect();
    let (_, frac) = num::parse_amount(&numeric)?;
    let one = frac.is_none() && num::whole_value(&numeric) == Some(1);
    if suffix.is_empty() {
        if let Some(nx) = next {
            if let Some(cur) = cur_of_word(nx) {
                if let Some(w) = num::currency_words(&numeric, cur) {
                    return Some((w, 1));
                }
            }
            if nx == "%" {
                let w = num::number_words(&numeric)?;
                return Some((format!("{} procent", w), 1));
            }
            if let Some(u) = unit_of(nx) {
                return Some((unit_phrase(&numeric, u, one)?, 1));
            }
        }
        return Some((num::number_words(&numeric)?, 0));
    }
    if let Some(cur) = cur_of_word(&suffix) {
        return Some((num::currency_words(&numeric, cur)?, 0));
    }
    if suffix == "%" {
        let w = num::number_words(&numeric)?;
        return Some((format!("{} procent", w), 0));
    }
    if let Some(u) = unit_of(&suffix) {
        return Some((unit_phrase(&numeric, u, one)?, 0));
    }
    None
}

/// A number, or a range `10-20` (`tien tot twintig`).
fn numeric_core(body: &[char], next: Option<&str>) -> Option<(String, usize)> {
    if let Some(j) = body.iter().position(|&c| c == '-') {
        if j > 0 && j + 1 < body.len() && body[j + 1].is_ascii_digit() {
            let left: String = body[..j].iter().collect();
            let lw = num::number_words(&left)?;
            let (rw, used) = numeric_single(&body[j + 1..], next)?;
            return Some((format!("{} tot {}", lw, rw), used));
        }
    }
    numeric_single(body, next)
}

fn date_of(core: &str) -> Option<String> {
    for sep in ['/', '-', '.'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 3 && parts.iter().all(|s| is_digit_str(s)) && parts[0].len() <= 2 && parts[1].len() <= 2 && (parts[2].len() == 2 || parts[2].len() == 4) {
            let d = parts[0].parse::<u64>().ok()?;
            let m = parts[1].parse::<u64>().ok()?;
            let y = parts[2].parse::<u64>().ok()?;
            return num::date_words(d, m, y);
        }
    }
    None
}

fn time_of(core: &str) -> Option<String> {
    let parts: Vec<&str> = core.split(':').collect();
    if (parts.len() == 2 || parts.len() == 3) && parts.iter().all(|s| is_digit_str(s)) && parts[0].len() <= 2 && parts[1].len() == 2 && (parts.len() == 2 || parts[2].len() == 2) {
        let h = parts[0].parse::<u64>().ok()?;
        let m = parts[1].parse::<u64>().ok()?;
        let s = if parts.len() == 3 { Some(parts[2].parse::<u64>().ok()?) } else { None };
        return num::time_words(h, m, s);
    }
    for sep in ['u', 'h'] {
        if let Some(pos) = core.find(sep) {
            let a = &core[..pos];
            let b = &core[pos + 1..];
            if is_digit_str(a) && a.len() <= 2 && b.len() == 2 && is_digit_str(b) {
                let h = a.parse::<u64>().ok()?;
                let m = b.parse::<u64>().ok()?;
                return num::time_words(h, m, None);
            }
        }
    }
    None
}

/// `1e`, `2de`, `3de`, `8ste`, `21ste` as ordinal words.
fn ordinal_of(ch: &[char]) -> Option<String> {
    let mut k = 0;
    while k < ch.len() && ch[k].is_ascii_digit() {
        k += 1;
    }
    if k == 0 || k > 6 || k >= ch.len() {
        return None;
    }
    let digits: String = ch[..k].iter().collect();
    let rest: String = ch[k..].iter().collect();
    if !matches!(rest.as_str(), "e" | "de" | "ste") {
        return None;
    }
    let n: u64 = digits.parse().ok()?;
    num::ordinal(n)
}

/// Telephone-like digit strings, read digit by digit. The second value is how many following tokens were used.
fn phone_of(p: &[(String, String)], i: usize) -> Option<(String, usize)> {
    let core = p[i].0.as_str();
    if let Some(rest) = core.strip_prefix('+') {
        if !is_digit_str(rest) {
            return None;
        }
        let mut words = format!("plus {}", num::digits_words(rest));
        let mut total = rest.len();
        let mut j = i;
        while total < 11 && p[j].1.is_empty() && j + 1 < p.len() && is_digit_str(&p[j + 1].0) && p[j + 1].0.len() <= 10 {
            words.push(' ');
            words.push_str(&num::digits_words(&p[j + 1].0));
            total += p[j + 1].0.len();
            j += 1;
        }
        return Some((words, j - i));
    }
    if is_digit_str(core) {
        let len = core.len();
        if core.starts_with('0') && len >= 9 {
            return Some((num::digits_words(core), 0));
        }
        if core.starts_with('0') && (2..=4).contains(&len) {
            let mut total = len;
            let mut j = i;
            while total < 9 && p[j].1.is_empty() && j + 1 < p.len() && is_digit_str(&p[j + 1].0) && p[j + 1].0.len() <= 9 {
                total += p[j + 1].0.len();
                j += 1;
            }
            if (9..=10).contains(&total) && j > i {
                let mut words = String::new();
                for t in &p[i..=j] {
                    add(&mut words, &num::digits_words(&t.0));
                }
                return Some((words, j - i));
            }
        }
        if core.starts_with('0') && len >= 4 {
            return Some((num::digits_words(core), 0));
        }
        return None;
    }
    let groups: Vec<&str> = core.split('-').collect();
    if groups.len() >= 2 && groups.iter().all(|g| is_digit_str(g)) && groups[0].starts_with('0') {
        let total: usize = groups.iter().map(|g| g.len()).sum();
        if (9..=10).contains(&total) {
            return Some((num::digits_words(core), 0));
        }
    }
    None
}

/// One token (its core, without the marks around it) as words. Returns the words, how many following
/// tokens were used (0 or more) and whether the token was an abbreviation (its dot is dropped).
fn handle(p: &[(String, String)], i: usize) -> (String, usize, bool) {
    let core = p[i].0.as_str();
    if core.is_empty() {
        return (String::new(), 0, false);
    }
    let ch: Vec<char> = core.chars().collect();
    let dot = p[i].1.starts_with('.');
    // the next token can be used only when no pause mark stands between the two
    let next: Option<&str> = if p[i].1.is_empty() { p.get(i + 1).map(|t| t.0.as_str()).filter(|s| !s.is_empty() && *s != "\n") } else { None };
    if core.contains("://") || core.starts_with("www.") {
        return (read_link(&ch), 0, false);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return (read_link(&ch), 0, false);
        }
    }
    if let Some((_, full)) = FIXED.iter().find(|(a, _)| *a == core) {
        return (full.to_string(), 0, true);
    }
    if dot {
        if let Some(nt) = p.get(i + 1) {
            if nt.1.starts_with('.') {
                if let Some((_, _, full)) = PAIRS.iter().find(|(a, b, _)| *a == core && *b == nt.0) {
                    return (full.to_string(), 1, true);
                }
            }
        }
    }
    // money with the symbol first: $10, € 5
    if matches!(ch[0], '\u{20ac}' | '$' | '\u{a3}') {
        if let Some(cur) = cur_of_word(&ch[0].to_string()) {
            let rest: String = ch[1..].iter().collect();
            if !rest.is_empty() {
                if let Some(w) = num::currency_words(&rest, cur) {
                    return (w, 0, false);
                }
            } else if let Some(nx) = next {
                if let Some(w) = num::currency_words(nx, cur) {
                    return (w, 1, false);
                }
            }
        }
    }
    if ch[0].is_ascii_digit() {
        if let Some(w) = date_of(core) {
            return (w, 0, false);
        }
        if let Some(w) = time_of(core) {
            return (w, 0, false);
        }
    }
    if ch[0].is_ascii_digit() || ch[0] == '+' {
        if let Some((w, used)) = phone_of(p, i) {
            return (w, used, false);
        }
    }
    if ch[0].is_ascii_digit() {
        if let Some(w) = ordinal_of(&ch) {
            return (w, 0, false);
        }
    }
    let neg = ch.len() > 1 && ch[0] == '-' && ch[1].is_ascii_digit();
    let body: &[char] = if neg { &ch[1..] } else { &ch[..] };
    if body[0].is_ascii_digit() {
        if let Some((w, used)) = numeric_core(body, next) {
            return (if neg { format!("min {}", w) } else { w }, used, false);
        }
    }
    if let Some((_, full, _)) = ABBR.iter().find(|(a, _, nd)| *a == core && (!*nd || dot)) {
        return (full.to_string(), 0, true);
    }
    (general(&ch), 0, false)
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let fixed = fix_apostrophe_s(chars);
    let toks = tokens(&fixed);
    let parts: Vec<(String, String)> = toks.iter().map(|t| if t == "\n" { ("\n".to_string(), String::new()) } else { split_token(t) }).collect();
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
        let (words, used, abbr) = handle(&parts, i);
        let last = i + used;
        let mut trail = parts[last].1.clone();
        // the dot of an abbreviation is not a sentence end ("etc." keeps it)
        if abbr && parts[i].0 != "etc" && trail.starts_with('.') {
            trail.remove(0);
        }
        if toks[last] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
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
