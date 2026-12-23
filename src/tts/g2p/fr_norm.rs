//! Text normalisation for French: NFC composition of the Latin letters of the language (no crate),
//! quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates, telephone
//! numbers, units, abbreviations, acronyms, URLs and e-mail addresses written as words.
//!
//! The output uses only: lowercase letters (a-z and the French accented set, `œ`), spaces,
//! hyphens and apostrophes inside words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a
//! token of its own and `\n` for a paragraph break. Everything else is dropped (documented:
//! letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - an acronym in capitals of 2 to 5 letters is spelled letter by letter (SNCF, RATP), except
//!   the few that are said as words (ONU, OTAN); when the whole text is in capitals nothing is
//!   spelled (it is shouting, not acronyms);
//! - a telephone number of ten digits starting with 0, in pairs, is read pair by pair
//!   ("zéro six douze trente quatre ..."); a date is "trente et un décembre deux mille vint six";
//! - "1 000" (space, dot or no-break space) is one thousand; "3,5" and "3.14" are decimals;
//! - an abbreviation is read in full; "M." needs its dot, "Mme" does not;
//! - the period after an abbreviation is not a sentence end, except for "etc.";
//! - a unit is read only right after a number ("5 m" is "cinq mètres", a lone "m" stays "m");
//! - Roman numerals are read only with an ordinal ending (XXe, XIXème, Ier).

use super::fr_lex::plant;
use super::fr_numbers as num;
use super::fr_rules::letter_name;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural, feminine) read after a number.
const UNITS: &[(&str, &str, &str, bool)] = &[
    ("kg", "kilogramme", "kilogrammes", false),
    ("g", "gramme", "grammes", false),
    ("mg", "milligramme", "milligrammes", false),
    ("km", "kilomètre", "kilomètres", false),
    ("m", "mètre", "mètres", false),
    ("cm", "centimètre", "centimètres", false),
    ("mm", "millimètre", "millimètres", false),
    ("l", "litre", "litres", false),
    ("cl", "centilitre", "centilitres", false),
    ("ml", "millilitre", "millilitres", false),
    ("h", "heure", "heures", true),
    ("min", "minute", "minutes", true),
    ("s", "seconde", "secondes", true),
    ("km/h", "kilomètre par heure", "kilomètres par heure", false),
    ("m²", "mètre carré", "mètres carrés", false),
    ("km²", "kilomètre carré", "kilomètres carrés", false),
    ("°c", "degré celsius", "degrés celsius", false),
    ("°", "degré", "degrés", false),
    ("ha", "hectare", "hectares", false),
    ("ko", "kilooctet", "kilooctets", false),
    ("mo", "mégaoctet", "mégaoctets", false),
    ("go", "gigaoctet", "gigaoctets", false),
    ("to", "téraoctet", "téraoctets", false),
];

/// Abbreviations read in full with or without a dot.
const ABBR_ANY: &[(&str, &str)] = &[
    ("mme", "madame"),
    ("mmes", "mesdames"),
    ("mlle", "mademoiselle"),
    ("mlles", "mesdemoiselles"),
    ("dr", "docteur"),
    ("drs", "docteurs"),
    ("st", "saint"),
    ("ste", "sainte"),
    ("sts", "saints"),
    ("stes", "saintes"),
    ("bd", "boulevard"),
    ("etc", "et cetera"),
    ("tél", "téléphone"),
    ("qqch", "quelque chose"),
    ("qqn", "quelqu'un"),
    ("n°", "numéro"),
    ("nº", "numéro"),
    ("c.-à-d", "c'est à dire"),
    ("j.-c", "jésus christ"),
];

/// Abbreviations that need their dot (the letters are also words or letters).
const ABBR_DOT: &[(&str, &str)] = &[
    ("m", "monsieur"),
    ("mm", "messieurs"),
    ("pr", "professeur"),
    ("av", "avenue"),
    ("ex", "exemple"),
    ("env", "environ"),
    ("fig", "figure"),
    ("vol", "volume"),
    ("cf", "voir"),
    ("tel", "téléphone"),
    ("p", "page"),
    ("pp", "pages"),
    ("éd", "édition"),
    ("ed", "édition"),
];

/// Acronyms said as words, not spelled.
const WORD_ACRONYMS: &[&str] = &[
    "onu", "otan", "nasa", "unesco", "sida", "fifa", "ovni", "ong", "pacs", "capes", "unicef", "opep", "insee", "afnor", "smic", "tgv", "rer", "ok",
];

fn compose(base: char, mark: char) -> Option<char> {
    let lower = base.to_lowercase().next().unwrap_or(base);
    let r = match (lower, mark) {
        ('a', '\u{300}') => 'à',
        ('a', '\u{302}') => 'â',
        ('a', '\u{308}') => 'ä',
        ('e', '\u{301}') => 'é',
        ('e', '\u{300}') => 'è',
        ('e', '\u{302}') => 'ê',
        ('e', '\u{308}') => 'ë',
        ('i', '\u{302}') => 'î',
        ('i', '\u{308}') => 'ï',
        ('o', '\u{302}') => 'ô',
        ('o', '\u{308}') => 'ö',
        ('u', '\u{300}') => 'ù',
        ('u', '\u{302}') => 'û',
        ('u', '\u{308}') => 'ü',
        ('y', '\u{308}') => 'ÿ',
        ('c', '\u{327}') => 'ç',
        _ => return None,
    };
    if base.is_uppercase() {
        Some(r.to_uppercase().next().unwrap_or(r))
    } else {
        Some(r)
    }
}

fn push_composed(out: &mut Vec<char>, ch: char) {
    if ('\u{300}'..='\u{36f}').contains(&ch) {
        // a combining mark: merge it into the previous letter when the pair exists, else drop it
        if let Some(&b) = out.last() {
            if let Some(x) = compose(b, ch) {
                let l = out.len();
                out[l - 1] = x;
            }
        }
        return;
    }
    match ch {
        '\u{2019}' | '\u{2018}' | '\u{02bc}' => out.push('\''),
        '\u{00e6}' => out.push('é'),
        '\u{00c6}' => out.push('É'),
        '\u{0153}' | '\u{0152}' => out.push(ch),
        _ => out.push(ch),
    }
}

/// Compose; refuses a text above `MAX_TEXT_CHARS` characters. The case is kept (acronyms).
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for ch in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        push_composed(&mut out, ch);
    }
    Ok(out)
}

/// A letter of the output (lowercase French letters).
pub(crate) fn is_letter(ch: char) -> bool {
    ch.is_ascii_lowercase()
        || matches!(ch, 'à' | 'â' | 'ä' | 'ç' | 'é' | 'è' | 'ê' | 'ë' | 'î' | 'ï' | 'ô' | 'ö' | 'ù' | 'û' | 'ü' | 'ÿ' | 'œ')
}

fn is_letter_any_case(ch: char) -> bool {
    is_letter(ch) || ch.is_ascii_uppercase() || matches!(ch, 'À' | 'Â' | 'Ä' | 'Ç' | 'É' | 'È' | 'Ê' | 'Ë' | 'Î' | 'Ï' | 'Ô' | 'Ö' | 'Ù' | 'Û' | 'Ü' | 'Ÿ' | 'Œ')
}

fn finish_token(toks: &mut Vec<String>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    if cur.chars().all(|ch| ch == '-') {
        toks.push("\u{2014}".to_string());
        cur.clear();
    } else {
        toks.push(std::mem::take(cur));
    }
}

/// Whitespace-separated chunks; quotes vanish (an apostrophe between two letters stays),
/// brackets and dashes become tokens of their own, two or more line breaks become the paragraph
/// token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for (idx, &ch) in chars.iter().enumerate() {
        match ch {
            '\'' => {
                let before = cur.chars().last().map_or(false, |l| is_letter_any_case(l));
                let after = chars.get(idx + 1).map_or(false, |&l| is_letter_any_case(l));
                if before && after {
                    cur.push('\'');
                }
                continue;
            }
            '\u{201c}' | '\u{201d}' | '"' | '`' | '\u{ab}' | '\u{bb}' => continue,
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
        if ch.is_whitespace() {
            if !in_ws {
                finish_token(&mut toks, &mut cur);
                in_ws = true;
                nl = 0;
            }
            if ch == '\n' {
                nl += 1;
            }
        } else {
            if in_ws {
                if nl >= 2 {
                    toks.push("\n".to_string());
                }
                in_ws = false;
            }
            if ch.is_control() {
                finish_token(&mut toks, &mut cur);
                continue;
            }
            cur.push(ch);
        }
    }
    finish_token(&mut toks, &mut cur);
    toks
}

fn is_pause_char(ch: char) -> bool {
    matches!(ch, '.' | ',' | ';' | ':' | '?' | '!' | '\u{2014}')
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
    let marks: Vec<char> = if a >= b { ch.iter().copied().filter(|x| is_pause_char(*x)).collect() } else { ch[b..].iter().copied().filter(|x| is_pause_char(*x)).collect() };
    for m in marks {
        if !trail.ends_with(m) {
            trail.push(m);
        }
    }
    (core, trail)
}

fn is_digit_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|ch| ch.is_ascii_digit())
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
    if i == 0 || i > 2 || i >= ch.len() || (ch[i] != 'h' && ch[i] != 'H' && ch[i] != ':') {
        return None;
    }
    let h: u64 = ch[..i].iter().collect::<String>().parse().ok()?;
    let rest: String = ch[i + 1..].iter().collect();
    if rest.is_empty() {
        return if ch[i] != ':' { Some((h, 0)) } else { None };
    }
    if rest.len() == 2 && is_digit_str(&rest) {
        return Some((h, rest.parse().ok()?));
    }
    None
}

fn unit_of(abbr: &str) -> Option<&'static (&'static str, &'static str, &'static str, bool)> {
    UNITS.iter().find(|u| u.0 == abbr)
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

fn punct(res: &mut String, ch: char) {
    if res.is_empty() || res.ends_with(ch) {
        return;
    }
    res.push(ch);
}

/// The words of an alphanumeric URL or address (the symbols are named).
fn read_address(s: &str) -> String {
    let lower = s.to_lowercase();
    let mut rest: &str = &lower;
    for scheme in ["https://", "http://", "ftp://", "mailto:"] {
        if let Some(r) = rest.strip_prefix(scheme) {
            rest = r;
            break;
        }
    }
    let mut res = String::new();
    let mut word = String::new();
    let mut count = 0usize;
    let flush = |res: &mut String, word: &mut String| {
        if word.is_empty() {
            return;
        }
        if word.as_str() == "www" {
            add(res, "double vé double vé double vé");
        } else if word.chars().all(|ch| ch.is_ascii_digit()) {
            add(res, &num::digits_words(word));
        } else {
            let mut piece = String::new();
            let mut digits = String::new();
            for ch in word.chars() {
                if ch.is_ascii_digit() {
                    if !piece.is_empty() {
                        add(res, &piece);
                        piece.clear();
                    }
                    digits.push(ch);
                } else if is_letter(ch) {
                    if !digits.is_empty() {
                        add(res, &num::digits_words(&digits));
                        digits.clear();
                    }
                    piece.push(ch);
                }
            }
            add(res, &piece);
            add(res, &num::digits_words(&digits));
        }
        word.clear();
    };
    for ch in rest.chars() {
        count += 1;
        if count > 80 {
            break;
        }
        if ch.is_ascii_alphanumeric() || is_letter(ch) {
            word.push(ch);
        } else {
            flush(&mut res, &mut word);
            match ch {
                '.' => add(&mut res, "point"),
                '@' => add(&mut res, "arobase"),
                '/' => add(&mut res, "barre oblique"),
                ':' => add(&mut res, "deux points"),
                '-' => add(&mut res, "tiret"),
                '_' => add(&mut res, "tiret bas"),
                '=' => add(&mut res, "égale"),
                '&' => add(&mut res, "et"),
                '#' => add(&mut res, "dièse"),
                '?' => add(&mut res, "point d'interrogation"),
                _ => {}
            }
        }
    }
    flush(&mut res, &mut word);
    res
}

/// Anything else: letters stay (lowercase), digit runs become words, a few symbols are read, the
/// rest is dropped.
fn general(ch: &[char]) -> String {
    let mut res = String::new();
    let mut word = String::new();
    let mut digits = String::new();
    let n = ch.len();
    let mut i = 0;
    while i < n {
        let c0 = ch[i];
        if is_letter_any_case(c0) {
            flush_digits(&mut res, &mut digits);
            for l in c0.to_lowercase() {
                word.push(l);
            }
        } else if c0.is_ascii_digit() {
            flush_word(&mut res, &mut word);
            digits.push(c0);
        } else if (c0 == '.' || c0 == ',') && !digits.is_empty() && i + 1 < n && ch[i + 1].is_ascii_digit() {
            digits.push(c0);
        } else if (c0 == '-' || c0 == '\'') && !word.is_empty() && i + 1 < n && is_letter_any_case(ch[i + 1]) {
            if !word.ends_with('-') && !word.ends_with('\'') {
                word.push(c0);
            }
        } else {
            flush_word(&mut res, &mut word);
            flush_digits(&mut res, &mut digits);
            match c0 {
                '&' => add(&mut res, "et"),
                '+' => add(&mut res, "plus"),
                '=' => add(&mut res, "égale"),
                '%' => add(&mut res, "pour cent"),
                '@' => add(&mut res, "arobase"),
                '/' => add(&mut res, "barre oblique"),
                '$' => add(&mut res, "dollars"),
                '\u{20ac}' => add(&mut res, "euros"),
                '\u{a3}' => add(&mut res, "livres"),
                '\u{b0}' => add(&mut res, "degrés"),
                '<' => add(&mut res, "inférieur à"),
                '>' => add(&mut res, "supérieur à"),
                '\u{a7}' => add(&mut res, "paragraphe"),
                c1 if is_pause_char(c1) && c1 != '\u{2014}' => punct(&mut res, c1),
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
        let w = word.trim_end_matches(|x| x == '-' || x == '\'').to_string();
        // an abbreviation glued to other characters is read in full here too (idempotence)
        let w = match ABBR_ANY.iter().find(|(ab, _)| *ab == w) {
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

fn core_of(toks: &[String], j: usize) -> Option<String> {
    toks.get(j).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0)
}

/// The integer value of the number text (for the plural of a unit); 1000 for a thousands
/// group, 2 when it is too long to parse.
fn int_part(numeric: &str) -> u64 {
    let head = numeric.split(',').next().unwrap_or("");
    let groups: Vec<&str> = head.split('.').collect();
    if groups.len() > 1 && groups[1..].iter().all(|g| g.len() == 3) {
        return 1000;
    }
    let first = groups[0];
    if is_digit_str(first) && first.len() <= 12 {
        first.parse::<u64>().unwrap_or(0)
    } else {
        2
    }
}

fn currency_of(sym: &str) -> Option<&'static num::Currency> {
    match sym {
        "\u{20ac}" | "eur" => Some(&num::EURO),
        "$" | "usd" => Some(&num::DOLLAR),
        "\u{a3}" | "gbp" => Some(&num::POUND),
        "r$" => Some(&num::REAL),
        _ => None,
    }
}

fn digits_pairs(s: &str) -> String {
    let ch: Vec<char> = s.chars().collect();
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        let pair: String = ch[i..(i + 2).min(ch.len())].iter().collect();
        parts.push(pair_words(&pair));
        i += 2;
    }
    parts.join(" ")
}

fn pair_words(p: &str) -> String {
    if p.starts_with('0') && !plant(16) {
        let d = p.chars().nth(1).and_then(|x| x.to_digit(10)).unwrap_or(0);
        if p.len() == 1 {
            return "zéro".to_string();
        }
        return format!("zéro {}", num::cardinal(d as u64).unwrap_or_default());
    }
    p.parse::<u64>().ok().and_then(num::cardinal).unwrap_or_else(|| num::digits_words(p))
}

fn ordinal_suffix(s: &str) -> Option<(bool, bool)> {
    // (fem, second)
    match s {
        "er" | "ers" | "e" | "es" | "è" | "ème" | "eme" | "èmes" | "emes" => Some((false, false)),
        "re" | "ère" | "ere" | "res" | "ères" | "eres" => Some((true, false)),
        "nd" | "nds" => Some((false, true)),
        "nde" | "ndes" => Some((true, true)),
        _ => None,
    }
}

/// One token as words. Returns the words and how many FOLLOWING tokens were used.
fn handle_at(toks: &[String], i: usize, has_lower: bool) -> (String, usize) {
    let raw = &toks[i];
    // a sign glued to a number
    {
        let rc: Vec<char> = raw.chars().collect();
        if rc.len() > 1 && rc[1].is_ascii_digit() {
            let sign = match rc[0] {
                '-' | '\u{2212}' => Some("moins"),
                '+' => Some("plus"),
                _ => None,
            };
            if let Some(sg) = sign {
                let rest: String = rc[1..].iter().collect();
                let (w, used) = handle_core(toks, i, &rest, has_lower);
                return (format!("{} {}", sg, w), used);
            }
        }
    }
    handle_core(toks, i, raw, has_lower)
}

fn handle_core(toks: &[String], i: usize, first: &str, has_lower: bool) -> (String, usize) {
    let (core, trail) = split_token(first);
    if core.is_empty() {
        return (String::new(), 0);
    }
    let next = core_of(toks, i + 1);
    let ch: Vec<char> = core.chars().collect();
    let lower: String = core.to_lowercase();
    if lower.contains("://") || lower.starts_with("www.") {
        if ch.len() > 80 {
            return ("lien".to_string(), 0);
        }
        return (read_address(&core), 0);
    }
    if let Some(at) = ch.iter().position(|&x| x == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            if ch.len() > 80 {
                return ("adresse électronique".to_string(), 0);
            }
            return (read_address(&core), 0);
        }
    }
    // a currency symbol before the amount: €12,50  $5  £3
    if let Some(first) = ch.first() {
        let sym: String = if lower.starts_with("r$") { "r$".to_string() } else { first.to_string() };
        if let Some(cur) = currency_of(&sym) {
            let rest: String = ch[sym.chars().count()..].iter().collect();
            if !rest.is_empty() && rest.chars().next().map_or(false, |x| x.is_ascii_digit()) {
                if let Some(w) = num::currency_words(&rest, cur) {
                    return (w, 0);
                }
            } else if rest.is_empty() {
                if let Some(nx) = &next {
                    if nx.chars().next().map_or(false, |x| x.is_ascii_digit()) {
                        if let Some(w) = num::currency_words(nx, cur) {
                            return (w, 1);
                        }
                    }
                }
            }
        }
    }
    // dates 31/12/2026, 31.12.2026, 2026-12-31
    for sep in ['/', '.', '-'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 3 && parts.iter().all(|p| is_digit_str(p)) {
            let v: Vec<u64> = parts.iter().map(|p| p.parse::<u64>().unwrap_or(0)).collect();
            let (a, b, c3) = (parts[0].len(), parts[1].len(), parts[2].len());
            if sep == '-' {
                if a == 4 && b <= 2 && c3 <= 2 {
                    if let Some(w) = num::date_words(v[2], v[1], v[0]) {
                        return (w, 0);
                    }
                }
            } else if a <= 2 && b <= 2 && (c3 == 2 || c3 == 4) {
                if let Some(w) = num::date_words(v[0], v[1], v[2]) {
                    return (w, 0);
                }
            }
        }
    }
    // telephone numbers: 0612345678, 06.12.34.56.78, 06-12-34-56-78, 06 12 34 56 78
    if is_digit_str(&core) && core.len() == 10 && core.starts_with('0') {
        return (digits_pairs(&core), 0);
    }
    for sep in ['.', '-'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 5 && parts.iter().all(|p| is_digit_str(p) && p.len() == 2) && parts[0].starts_with('0') {
            return (parts.iter().map(|p| pair_words(p)).collect::<Vec<_>>().join(" "), 0);
        }
    }
    if is_digit_str(&core) && core.len() == 2 && core.starts_with('0') && trail.is_empty() {
        let mut ok = true;
        for k in 1..=4 {
            match core_of(toks, i + k) {
                Some(c2) if is_digit_str(&c2) && c2.len() == 2 => {
                    // the pairs must not carry a pause mark, except the last
                    if k < 4 && !split_token(&toks[i + k]).1.is_empty() {
                        ok = false;
                    }
                }
                _ => ok = false,
            }
        }
        if ok {
            let all: Vec<String> = (0..=4).map(|k| core_of(toks, i + k).unwrap_or_default()).collect();
            return (all.iter().map(|p| pair_words(p)).collect::<Vec<_>>().join(" "), 4);
        }
    }
    // times 10h30, 10:30, 10h
    if let Some((h, m)) = parse_time(&core) {
        if let Some(w) = num::time_words(h, m) {
            return (w, 0);
        }
    }
    // percent
    if let Some(p) = core.strip_suffix('%') {
        if let Some(w) = num::number_words(p) {
            return (format!("{} pour cent", w), 0);
        }
    }
    // ordinals: 1er 2e 3ème 2nd, XXe XIXème Ier
    {
        let k = ch.iter().position(|x| !x.is_ascii_digit()).unwrap_or(ch.len());
        if k > 0 && k < ch.len() {
            let suf: String = ch[k..].iter().collect::<String>().to_lowercase();
            if let Some((fem, second)) = ordinal_suffix(&suf) {
                let digits: String = ch[..k].iter().collect();
                if let Ok(n) = digits.parse::<u64>() {
                    if second && n == 2 {
                        return ((if fem { "seconde" } else { "second" }).to_string(), 0);
                    }
                    let w = num::ordinal(n, fem).or_else(|| num::cardinal(n)).unwrap_or_else(|| num::digits_words(&digits));
                    return (w, 0);
                }
            }
        }
        // Roman numerals with an ordinal ending
        let rk = ch.iter().position(|x| !matches!(x, 'I' | 'V' | 'X' | 'L' | 'C' | 'M')).unwrap_or(ch.len());
        if rk > 0 && rk < ch.len() && rk <= 10 {
            let suf: String = ch[rk..].iter().collect::<String>();
            if matches!(suf.as_str(), "e" | "ème" | "er" | "ère" | "re" | "eme" | "es") {
                let rs: String = ch[..rk].iter().collect();
                let ambiguous = rs.len() == 1 && matches!(rs.as_str(), "L" | "C" | "M");
                if let (false, Some(n)) = (ambiguous, num::roman_value(&rs)) {
                    let fem = matches!(suf.as_str(), "ère" | "re");
                    if let Some(w) = num::ordinal(n, fem) {
                        return (w, 0);
                    }
                }
            }
        }
    }
    // numbers: with a unit or a currency or a percent after them
    if ch[0].is_ascii_digit() {
        // groups of thousands written with spaces: 1 000 000
        let mut numeric_str: String = ch[..num_prefix(&ch)].iter().collect();
        let suffix_str: String = ch[num_prefix(&ch)..].iter().collect();
        let mut used = 0usize;
        if suffix_str.is_empty() && is_digit_str(&numeric_str) && numeric_str.len() <= 3 && trail.is_empty() {
            let mut j = i + 1;
            let mut merged = numeric_str.clone();
            let mut count = 0;
            while count < 4 {
                let g = match core_of(toks, j) {
                    Some(g) => g,
                    None => break,
                };
                let gd: String = g.chars().take_while(|x| x.is_ascii_digit()).collect();
                let after: String = g.chars().skip(gd.len()).collect();
                let comma_ok = after.is_empty() || (after.starts_with(',') && is_digit_str(&after[1..]));
                if gd.len() == 3 && comma_ok {
                    merged.push('.');
                    merged.push_str(&g);
                    j += 1;
                    count += 1;
                    if !after.is_empty() {
                        break;
                    }
                    // a pause mark ends the number
                    if !split_token(&toks[j - 1]).1.is_empty() {
                        break;
                    }
                } else {
                    break;
                }
            }
            if count > 0 && merged.matches(',').count() <= 1 {
                // merged groups are 3 digits each, so the dotted form is a plain thousands number
                numeric_str = merged;
                used = count;
            }
        }
        let numeric = numeric_str;
        let suffix = suffix_str;
        let last_tok = i + used;
        let next2 = core_of(toks, last_tok + 1);
        let next2_l = next2.as_ref().map(|s| s.to_lowercase());
        if let Some(w) = num::number_words(&numeric) {
            let pl = int_part(&numeric) >= 2;
            let integer = is_digit_str(&numeric) || numeric.chars().all(|x| x.is_ascii_digit() || x == '.') && !numeric.contains(',');
            if suffix.is_empty() {
                if let Some(nx) = &next2_l {
                    if nx == "%" {
                        return (format!("{} pour cent", w), used + 1);
                    }
                    if let Some(cur) = currency_of(nx) {
                        if let Some(cw) = num::currency_words(&numeric, cur) {
                            return (cw, used + 1);
                        }
                    }
                    if nx == "h" && integer {
                        if let Ok(hv) = numeric.replace('.', "").parse::<u64>() {
                            // 10 h 30
                            if let Some(m3) = core_of(toks, last_tok + 2) {
                                if m3.len() == 2 && is_digit_str(&m3) {
                                    if let Some(tw) = num::time_words(hv, m3.parse::<u64>().unwrap_or(0)) {
                                        return (tw, used + 2);
                                    }
                                }
                            }
                        }
                    }
                    if let Some((_, one, many, fem)) = unit_of(nx) {
                        let ww = if *fem && integer { numeric.replace('.', "").parse::<u64>().ok().and_then(num::cardinal_fem).unwrap_or_else(|| w.clone()) } else { w.clone() };
                        return (format!("{} {}", ww, if pl { many } else { one }), used + 1);
                    }
                }
                return (w, used);
            }
            let sl = suffix.to_lowercase();
            if sl == "%" {
                return (format!("{} pour cent", w), used);
            }
            if let Some(cur) = currency_of(&sl) {
                if let Some(cw) = num::currency_words(&numeric, cur) {
                    return (cw, used);
                }
            }
            if let Some((_, one, many, fem)) = unit_of(&sl) {
                let ww = if *fem && integer { numeric.replace('.', "").parse::<u64>().ok().and_then(num::cardinal_fem).unwrap_or_else(|| w.clone()) } else { w.clone() };
                return (format!("{} {}", ww, if pl { many } else { one }), used);
            }
        }
    }
    // ranges 10-20
    if let Some((a, b)) = core.split_once('-') {
        if is_digit_str(a) && is_digit_str(b) {
            if let (Some(x), Some(y)) = (num::number_words(a), num::number_words(b)) {
                return (format!("{} à {}", x, y), 0);
            }
        }
    }
    // dotted acronyms S.N.C.F.
    {
        let parts: Vec<&str> = core.split('.').collect();
        if parts.len() >= 2 && parts.iter().all(|p| p.chars().count() == 1 && p.chars().all(is_letter_any_case)) && !ABBR_ANY.iter().any(|(a, _)| *a == lower) {
            return (spell(&parts.concat().to_lowercase()), 0);
        }
    }
    // abbreviations
    if let Some((_, full)) = ABBR_ANY.iter().find(|(a, _)| *a == lower) {
        if lower == "j.-c" {
            return (full.to_string(), 0);
        }
        return (full.to_string(), 0);
    }
    if trail.starts_with('.') {
        if lower == "av" {
            if let Some(nx) = &next {
                if nx.to_lowercase() == "j.-c" {
                    return ("avant jésus christ".to_string(), 1);
                }
            }
        }
        if let Some((_, full)) = ABBR_DOT.iter().find(|(a, _)| *a == lower) {
            return (full.to_string(), 0);
        }
    }
    // acronyms in capitals
    if ch.len() >= 2 && ch.len() <= 5 && ch.iter().all(|x| x.is_ascii_uppercase()) && has_lower && !WORD_ACRONYMS.contains(&lower.as_str()) {
        return (spell(&lower), 0);
    }
    (general(&ch), 0)
}

/// The names of the letters of a lowercase string, separated by spaces.
fn spell(s: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for ch in s.chars() {
        if let Some(n) = letter_name(ch) {
            parts.push(n);
        }
    }
    parts.join(" ")
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokens(chars);
    let has_lower = chars.iter().any(|x| x.is_lowercase());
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
        let (core, _) = split_token(&toks[i]);
        let (words, used) = handle_at(&toks, i, has_lower);
        let (_, mut trail) = split_token(&toks[(i + used).min(toks.len() - 1)]);
        let core_l = core.to_lowercase();
        // the dot of an abbreviation is not a sentence end ("etc." keeps it)
        let is_abbr = used == 0 && (ABBR_ANY.iter().any(|(a, _)| *a == core_l) || ABBR_DOT.iter().any(|(a, _)| *a == core_l)) && core_l != "etc";
        if is_abbr && trail.starts_with('.') {
            trail.remove(0);
        }
        if toks[(i + used).min(toks.len() - 1)] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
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
        for x in trail.chars() {
            if !words.is_empty() || !out.is_empty() {
                punct(&mut out, x);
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
