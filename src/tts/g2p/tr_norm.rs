//! Text normalisation for Turkish: lowercase done by hand (dotted capital I is `i`, capital I is
//! the dotless `ı`; the Unicode default would give `i` and an extra dot), NFC composition of the
//! letters of the language (no crate), quotes, brackets and dashes, numbers, ordinals,
//! percentages, money (TL, lira, euro, dollar), times, dates, units and abbreviations written as
//! words.
//!
//! The output uses only: lowercase letters (a-z and ç ğ ı ö ş ü â î û), spaces, hyphens inside
//! words, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n` for a
//! paragraph break. Everything else is dropped (letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - an apostrophe between a name or number and its suffix (Ankara'da, 2026'da, 4'ü) disappears
//!   and the suffix is glued to the word (the suffix is written in harmony already); the number
//!   before it is read in full (2026'da is `iki bin yirmi altıda`, 4'ü is `dördü`);
//! - `5.` before a word is an ordinal (`beşinci`) unless the next word is a capitalised sentence
//!   starter (Bu, Ama ...) or a month (then it is the day, `beş ocak`);
//! - a dot between groups of three digits is a thousands mark (1.000 is `bin`), a comma is the
//!   decimal mark (`virgül`), and a dot in other positions (3.14) is read `nokta`;
//! - 10:30 is `on otuz`, 10:00 is `on`; `10-20` is `on ila yirmi`; 100 TL is `yüz lira`;
//! - a URL becomes its parts (`exemplo nokta invalid`), an e-mail address the same with `et` for @;
//! - a unit is read only right after a number ("5 m" is "beş metre", a lone "m" stays "m").

use super::tr_numbers as num;
use super::tr_rules::{letter_name, plant_tr};
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// Put in front of a word that started with a capital letter right after `digits.` (so that a
/// sentence that begins with a capital is not taken for the word an ordinal number counts).
const CAP_MARK: char = '\u{E000}';

/// (abbreviation, word) read after a number. Turkish units do not take the plural after a number.
const UNITS: &[(&str, &str)] = &[
    ("km/h", "kilometre bölü saat"),
    ("km/sa", "kilometre bölü saat"),
    ("km/s", "kilometre bölü saat"),
    ("m/s", "metre bölü saniye"),
    ("kg", "kilogram"),
    ("km", "kilometre"),
    ("cm", "santimetre"),
    ("mm", "milimetre"),
    ("m", "metre"),
    ("mg", "miligram"),
    ("g", "gram"),
    ("ml", "mililitre"),
    ("l", "litre"),
    ("lt", "litre"),
    ("h", "saat"),
    ("sa", "saat"),
    ("dk", "dakika"),
    ("dak", "dakika"),
    ("sn", "saniye"),
    ("sec", "saniye"),
    ("min", "dakika"),
    ("km2", "kilometrekare"),
    ("km\u{b2}", "kilometrekare"),
    ("m2", "metrekare"),
    ("m\u{b2}", "metrekare"),
    ("m3", "metreküp"),
    ("m\u{b3}", "metreküp"),
    ("kb", "kilobayt"),
    ("mb", "megabayt"),
    ("gb", "gigabayt"),
    ("tb", "terabayt"),
    ("w", "vat"),
    ("kw", "kilovat"),
    ("hz", "hertz"),
    ("khz", "kilohertz"),
    ("mhz", "megahertz"),
    ("ghz", "gigahertz"),
    ("\u{ba}c", "santigrat derece"),
    ("\u{b0}c", "santigrat derece"),
    ("\u{b0}f", "fahrenhayt derece"),
    ("\u{b0}", "derece"),
];

/// (abbreviation, words, needs a dot after it, keeps the dot when it ends the text).
const ABBR: &[(&str, &str, bool, bool)] = &[
    ("dr", "doktor", false, false),
    ("prof", "profesör", false, false),
    ("doç", "doçent", false, false),
    ("yrd", "yardımcı", false, false),
    ("müh", "mühendis", false, false),
    ("uzm", "uzman", false, false),
    ("bkz", "bakınız", false, false),
    ("vb", "ve benzeri", false, true),
    ("vs", "ve saire", false, true),
    ("vd", "ve diğerleri", false, true),
    ("örn", "örneğin", true, false),
    ("yak", "yaklaşık", true, false),
    ("sok", "sokak", true, false),
    ("cad", "cadde", true, false),
    ("mah", "mahalle", true, false),
    ("hz", "hazreti", true, false),
    ("sn", "sayın", true, false),
    ("tel", "telefon", true, false),
    ("ltd", "limited", true, false),
    ("şti", "şirketi", true, false),
    ("bşk", "başkanı", true, false),
    ("çev", "çeviren", true, false),
    ("sf", "sayfa", true, false),
    ("yy", "yüzyıl", true, false),
    ("no", "numara", true, false),
    ("md", "madde", true, false),
];

/// Abbreviations with dots between single letters.
const DOTTED: &[(&str, &str)] = &[("a.ş", "anonim şirketi"), ("t.c", "te ce"), ("m.ö", "milattan önce"), ("m.s", "milattan sonra"), ("b.m", "birleşmiş milletler")];

/// Acronyms with a vowel that are spelled (the ones without a vowel are spelled by the g2p).
const ACRONYMS: &[(&str, &str)] = &[("abd", "a be de"), ("ab", "a be"), ("dna", "de en a"), ("usb", "u es be"), ("ceo", "si i o"), ("fbi", "ef be i"), ("cia", "si ay ey")];

/// The suffixes that make a number an ordinal (written after the apostrophe).
const ORD_SUFFIXES: &[&str] = &["inci", "ıncı", "uncu", "üncü", "nci", "ncı", "ncu", "ncü"];

/// Capitalised words that start a sentence: `5. Bu` is the end of a sentence, not an ordinal.
const STARTERS: &[&str] = &[
    "bu", "şu", "o", "bir", "ben", "sen", "biz", "siz", "onlar", "ama", "ve", "ayrıca", "ancak", "fakat", "sonra", "ardından", "daha", "çok", "her", "bugün", "yarın", "dün", "şimdi", "eğer", "ne", "nasıl", "neden", "kim", "hangi", "lütfen", "evet", "hayır", "tamam", "bunun", "bunu", "buna",
];

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('c', '\u{327}') => 'ç',
        ('s', '\u{327}') => 'ş',
        ('g', '\u{306}') => 'ğ',
        ('o', '\u{308}') => 'ö',
        ('u', '\u{308}') => 'ü',
        ('a', '\u{302}') => 'â',
        ('i', '\u{302}') => 'î',
        ('u', '\u{302}') => 'û',
        ('i', '\u{307}') => 'i',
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

/// Mark a capital letter that follows `digits.` (and white space).
fn mark_capital(out: &mut Vec<char>) {
    let mut j = out.len();
    while j > 0 && out[j - 1].is_whitespace() {
        j -= 1;
    }
    if j >= 2 && out[j - 1] == '.' && out[j - 2].is_ascii_digit() {
        out.push(CAP_MARK);
    }
}

/// Lowercase (by hand for the two i letters) and compose; refuses a text above `MAX_TEXT_CHARS`.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        if c.is_uppercase() {
            mark_capital(&mut out);
        }
        match c {
            '\u{130}' => out.push('i'),
            'I' => out.push(if plant_tr(9) { 'i' } else { '\u{131}' }),
            _ => {
                for lc in c.to_lowercase() {
                    push_composed(&mut out, lc);
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'ç' | 'ğ' | 'ı' | 'ö' | 'ş' | 'ü' | 'â' | 'î' | 'û')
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
/// two or more line breaks become the paragraph token "\n". An apostrophe between two letters or
/// digits stays inside the token.
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    let n = chars.len();
    let mut k = 0usize;
    while k < n {
        let mut c = chars[k];
        k += 1;
        if c == '\u{2212}' {
            c = '-';
        }
        if c == '\u{2026}' {
            c = '.';
        }
        match c {
            '\u{2018}' | '\u{201c}' | '\u{201d}' | '"' | '`' | '\u{ab}' | '\u{bb}' => continue,
            '\'' | '\u{2019}' => {
                let prev_ok = cur.chars().next_back().map_or(false, |p| is_letter(p) || p.is_ascii_digit());
                let next_ok = k < n && (is_letter(chars[k]) || chars[k].is_ascii_digit());
                if prev_ok && next_ok {
                    cur.push('\'');
                }
                continue;
            }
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
                // an en dash between two digits is a hyphen (a range)
                let between = c == '\u{2013}' && cur.chars().next_back().map_or(false, |p| p.is_ascii_digit()) && k < n && chars[k].is_ascii_digit();
                if between {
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

fn is_lead_junk(ch: &[char], a: usize) -> bool {
    match ch[a] {
        '*' | '#' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\' | '<' | '>' | '\u{bf}' | '\u{a1}' => true,
        '-' => !(a + 1 < ch.len() && ch[a + 1].is_ascii_digit()),
        _ => false,
    }
}

/// (core, trailing pause marks without repeats)
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() && is_lead_junk(&ch, a) {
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

/// (major, minor) names of a currency written as a symbol or a code.
fn money_of(sym: &str) -> Option<(&'static str, &'static str)> {
    match sym {
        "tl" | "\u{20ba}" | "try" | "lira" => Some(("lira", "kuruş")),
        "\u{20ac}" | "eur" | "euro" | "avro" => Some(("avro", "sent")),
        "$" | "usd" | "dolar" => Some(("dolar", "sent")),
        "\u{a3}" | "gbp" | "sterlin" => Some(("sterlin", "peni")),
        _ => None,
    }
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

fn spelled(letters: &str) -> String {
    let mut res = String::new();
    for c in letters.chars() {
        if let Some(n) = letter_name(c) {
            add(&mut res, n);
        }
    }
    res
}

fn flush_word(res: &mut String, word: &mut String, dot_next: bool) {
    if word.is_empty() {
        return;
    }
    let w = word.trim_end_matches('-').to_string();
    word.clear();
    if let Some(&(_, full, need_dot, _)) = ABBR.iter().find(|a| a.0 == w) {
        if !need_dot || dot_next {
            add(res, full);
            return;
        }
    }
    if let Some(&(_, full)) = ACRONYMS.iter().find(|a| a.0 == w) {
        add(res, full);
        return;
    }
    add(res, &w);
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
            flush_word(&mut res, &mut word, false);
            digits.push(c);
        } else if (c == '.' || c == ',') && !digits.is_empty() && i + 1 < n && ch[i + 1].is_ascii_digit() {
            digits.push(c);
        } else if c == '\'' && !word.is_empty() && i + 1 < n && is_letter(ch[i + 1]) {
            // the apostrophe of a name and its suffix: the word goes on
        } else if c == '-' && !word.is_empty() && i + 1 < n && is_letter(ch[i + 1]) {
            if !word.ends_with('-') {
                word.push('-');
            }
        } else {
            flush_word(&mut res, &mut word, c == '.');
            flush_digits(&mut res, &mut digits);
            match c {
                '&' => add(&mut res, "ve"),
                '+' => add(&mut res, "artı"),
                '=' => add(&mut res, "eşittir"),
                '%' => add(&mut res, "yüzde"),
                '@' => add(&mut res, "et"),
                '/' => add(&mut res, "bölü"),
                '#' => add(&mut res, "diyez"),
                '*' => add(&mut res, "yıldız"),
                '_' => add(&mut res, "alt çizgi"),
                '\u{20ba}' => add(&mut res, "lira"),
                '\u{20ac}' => add(&mut res, "avro"),
                '$' => add(&mut res, "dolar"),
                '\u{a3}' => add(&mut res, "sterlin"),
                '\u{b0}' => add(&mut res, "derece"),
                '<' => add(&mut res, "küçüktür"),
                '>' => add(&mut res, "büyüktür"),
                c if is_pause_char(c) && c != '\u{2014}' => punct(&mut res, c),
                _ => {}
            }
        }
        i += 1;
    }
    flush_word(&mut res, &mut word, false);
    flush_digits(&mut res, &mut digits);
    res
}

/// A URL or an e-mail address as the words of its parts.
fn url_words(core: &str) -> String {
    let mut s = core.to_string();
    if let Some(p) = s.find("://") {
        let rest = s[p + 3..].to_string();
        s = rest;
    }
    let mut e = String::new();
    if s.starts_with("www.") {
        e.push_str("dabıl yu dabıl yu dabıl yu nokta ");
        let rest = s[4..].to_string();
        s = rest;
    }
    for c in s.chars() {
        match c {
            '@' => e.push_str(" et "),
            '.' => e.push_str(" nokta "),
            '/' => e.push_str(" bölü "),
            ':' => e.push(' '),
            '-' => e.push_str(" tire "),
            '_' => e.push_str(" alt çizgi "),
            '?' => e.push_str(" soru işareti "),
            '=' => e.push_str(" eşittir "),
            '&' => e.push_str(" ve "),
            '#' => e.push_str(" diyez "),
            '%' => e.push_str(" yüzde "),
            _ => e.push(c),
        }
    }
    let chars: Vec<char> = e.chars().collect();
    general(&chars)
}

/// `a.ş`, `t.c`, `m.ö` or any letters separated by dots (read by the names of the letters).
fn dotted_letters(core: &str) -> Option<String> {
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() < 2 || !parts.iter().all(|p| p.chars().count() == 1 && p.chars().all(is_letter)) {
        return None;
    }
    if let Some((_, w)) = DOTTED.iter().find(|(k, _)| *k == core) {
        return Some(w.to_string());
    }
    Some(spelled(&parts.concat()))
}

/// `31/12/2026`, `31.12.2026`, `31-12-2026`.
fn date_of(core: &str) -> Option<String> {
    for sep in ['/', '.', '-'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 3 && parts.iter().all(|p| is_digit_str(p)) && parts[0].len() <= 2 && parts[1].len() <= 2 && parts[2].len() == 4 {
            let d: u64 = parts[0].parse().ok()?;
            let m: u64 = parts[1].parse().ok()?;
            let y: u64 = parts[2].parse().ok()?;
            return num::date_words(d, m, y);
        }
    }
    None
}

/// `10:30`, also with a suffix after an apostrophe (`10:30'da`).
fn time_of(core: &str) -> Option<String> {
    let (h, rest) = core.split_once(':')?;
    let (m, suf) = match rest.split_once('\'') {
        Some((a, b)) => (a, Some(b)),
        None => (rest, None),
    };
    if !is_digit_str(h) || h.len() > 2 || !is_digit_str(m) || m.len() != 2 {
        return None;
    }
    let w = num::time_words(h.parse().ok()?, m.parse().ok()?)?;
    match suf {
        None => Some(w),
        Some(s) if !s.is_empty() && s.chars().count() <= 8 && s.chars().all(is_letter) => Some(num::glue_suffix(&w, s)),
        Some(_) => None,
    }
}

fn next_core<'a>(cores: &'a [String], toks: &[String], i: usize) -> Option<&'a str> {
    if i + 1 >= toks.len() || toks[i + 1] == "\n" || toks[i + 1] == "\u{2014}" || cores[i + 1].is_empty() {
        return None;
    }
    Some(cores[i + 1].as_str())
}

/// A number (with its sign, its percent mark, its currency or unit) as words. `next` is the
/// following token when it may be a unit; the second value is how many tokens were used (0 or 1).
fn numeric_token(core: &str, next: Option<&str>) -> Option<(String, usize)> {
    let ch: Vec<char> = core.chars().collect();
    if ch.is_empty() {
        return None;
    }
    if ch[0] == '-' && ch.len() > 1 && ch[1].is_ascii_digit() {
        let rest: String = ch[1..].iter().collect();
        let (w, u) = numeric_token(&rest, next)?;
        return Some((format!("eksi {}", w), u));
    }
    if ch[0] == '%' && ch.len() > 1 {
        let rest: String = ch[1..].iter().collect();
        return Some((format!("yüzde {}", num::number_words(&rest)?), 0));
    }
    if matches!(ch[0], '\u{20ba}' | '\u{20ac}' | '$' | '\u{a3}') && ch.len() > 1 {
        let (maj, min) = money_of(&ch[0].to_string())?;
        let rest: String = ch[1..].iter().collect();
        return Some((num::currency_words(&rest, maj, min)?, 0));
    }
    if !ch[0].is_ascii_digit() {
        return None;
    }
    if core.ends_with('%') {
        let n: String = ch[..ch.len() - 1].iter().collect();
        return Some((format!("yüzde {}", num::number_words(&n)?), 0));
    }
    if let Some((l, r)) = core.split_once('-') {
        if !r.contains('-') && r.chars().next().map_or(false, |c| c.is_ascii_digit()) && !l.is_empty() && l.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') {
            let lw = num::number_words(l)?;
            let (rw, u) = numeric_token(r, next)?;
            return Some((format!("{} ila {}", lw, rw), u));
        }
        return None;
    }
    let k = num_prefix(&ch);
    if k == 0 {
        return None;
    }
    let numeric: String = ch[..k].iter().collect();
    let suffix: String = ch[k..].iter().collect();
    let w = num::number_words(&numeric)?;
    if suffix.is_empty() {
        if let Some(nx) = next {
            if let Some(u) = unit_word(nx) {
                return Some((format!("{} {}", w, u), 1));
            }
            if let Some((maj, min)) = money_of(nx) {
                if let Some(m) = num::currency_words(&numeric, maj, min) {
                    return Some((m, 1));
                }
            }
        }
        return Some((w, 0));
    }
    if let Some(rest) = suffix.strip_prefix('\'') {
        if rest.is_empty() || rest.chars().count() > 8 || !rest.chars().all(is_letter) {
            return None;
        }
        if ORD_SUFFIXES.iter().any(|s| *s == rest) {
            if is_digit_str(&numeric) {
                return Some((num::ordinal_str(&numeric)?, 0));
            }
            return None;
        }
        return Some((num::glue_suffix(&w, rest), 0));
    }
    if let Some(u) = unit_word(&suffix) {
        return Some((format!("{} {}", w, u), 0));
    }
    if let Some((maj, min)) = money_of(&suffix) {
        return Some((num::currency_words(&numeric, maj, min)?, 0));
    }
    None
}

/// A phone number: `0532 123 45 67`, `+90 212 555 11 22`, `0212-123-45-67`, read digit by digit.
fn phone_of(cores: &[String], trails: &[String], toks: &[String], i: usize) -> Option<(String, usize)> {
    let core = cores[i].as_str();
    let (plus, body) = match core.strip_prefix('+') {
        Some(r) => (true, r),
        None => (false, core),
    };
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit() || c == '-') || !body.starts_with(|c: char| c.is_ascii_digit()) || body.ends_with('-') {
        return None;
    }
    let mut digits: String = body.chars().filter(|c| c.is_ascii_digit()).collect();
    let hyphens = body.contains('-');
    let start = (plus && digits.len() >= 2) || (digits.starts_with('0') && digits.len() >= 4);
    if !start || (hyphens && digits.len() < 7) {
        return None;
    }
    let mut used = 0usize;
    while used < 4 && trails[i + used].is_empty() {
        let k = i + used + 1;
        if k >= cores.len() || toks[k] == "\n" || toks[k] == "\u{2014}" {
            break;
        }
        let c = &cores[k];
        if (c.len() == 2 || c.len() == 3) && c.chars().all(|x| x.is_ascii_digit()) {
            digits.push_str(c);
            used += 1;
        } else {
            break;
        }
    }
    let mut w = num::digits_words(&digits);
    if plus {
        w = format!("artı {}", w);
    }
    Some((w, used))
}

/// One token as words: (words, how many following tokens were used, drop the dot after it).
fn handle(cores: &[String], trails: &[String], caps: &[bool], toks: &[String], i: usize) -> (String, usize, bool) {
    let core = cores[i].as_str();
    if core.is_empty() {
        return (String::new(), 0, false);
    }
    let trail = trails[i].as_str();
    let ch: Vec<char> = core.chars().collect();
    let nxt: Option<&str> = if trail.is_empty() { next_core(cores, toks, i) } else { None };
    if core.contains("://") || core.starts_with("www.") {
        return (url_words(core), 0, false);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return (url_words(core), 0, false);
        }
    }
    if core.contains('.') {
        if let Some(w) = dotted_letters(core) {
            return (w, 0, true);
        }
    }
    if let Some(w) = date_of(core) {
        return (w, 0, false);
    }
    if let Some((w, used)) = phone_of(cores, trails, toks, i) {
        return (w, used, false);
    }
    if let Some(w) = time_of(core) {
        return (w, 0, false);
    }
    // an ordinal: `5.` before a word
    if trail.starts_with('.') && is_digit_str(core) && i + 1 < toks.len() && toks[i + 1] != "\n" && toks[i + 1] != "\u{2014}" {
        let nc = cores[i + 1].as_str();
        if nc.chars().next().map_or(false, is_letter) {
            if num::month_index(nc).is_some() {
                if let Some(w) = num::cardinal_str(core) {
                    return (w, 0, true);
                }
            }
            let starter = caps[i + 1] && STARTERS.iter().any(|s| *s == nc);
            if !starter {
                if let Some(w) = num::ordinal_str(core) {
                    return (w, 0, true);
                }
            }
        }
    }
    if let Some((w, used)) = numeric_token(core, nxt) {
        return (w, used, false);
    }
    // a currency symbol and the amount after it
    if ch.len() == 1 {
        if let (Some((maj, min)), Some(nx)) = (money_of(core), nxt) {
            if let Some(w) = num::currency_words(nx, maj, min) {
                return (w, 1, false);
            }
        }
        if core == "%" {
            if let Some(nx) = nxt {
                if let Some(w) = num::number_words(nx) {
                    return (format!("yüzde {}", w), 1, false);
                }
            }
        }
    }
    if let Some(&(_, full, need_dot, keep)) = ABBR.iter().find(|a| a.0 == core) {
        if !need_dot || trail.starts_with('.') {
            let last = i + 1 >= toks.len();
            return (full.to_string(), 0, !(keep && last));
        }
    }
    (general(&ch), 0, false)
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

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let mut toks = tokens(chars);
    let mut caps: Vec<bool> = Vec::with_capacity(toks.len());
    for t in toks.iter_mut() {
        caps.push(t.starts_with(CAP_MARK));
        if t.contains(CAP_MARK) {
            let cleaned: String = t.chars().filter(|&c| c != CAP_MARK).collect();
            *t = cleaned;
        }
    }
    let mut cores: Vec<String> = Vec::with_capacity(toks.len());
    let mut trails: Vec<String> = Vec::with_capacity(toks.len());
    for t in &toks {
        if t.as_str() == "\n" || t.as_str() == "\u{2014}" {
            cores.push(String::new());
            trails.push(String::new());
        } else {
            let (c, tr) = split_token(t);
            cores.push(c);
            trails.push(tr);
        }
    }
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
        if toks[i] == "\u{2014}" {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
                out.push('\u{2014}');
            }
            i += 1;
            continue;
        }
        let (words, used, drop_dot) = handle(&cores, &trails, &caps, &toks, i);
        let mut trail = trails[i + used].clone();
        if drop_dot && trail.starts_with('.') {
            trail.remove(0);
        }
        if words.is_empty() && trail.contains('\u{2014}') {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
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
