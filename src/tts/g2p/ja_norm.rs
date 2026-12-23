//! Text normalisation of the Japanese front end.
//!
//! `clean` folds the characters (NFKC of the common cases with small tables: fullwidth ASCII,
//! halfwidth katakana, combining dakuten, circled digits, squared units, spaces). `normalize_chars`
//! then writes numbers (Arabic digits and kanji numerals, with the irregular readings of dates,
//! days, months and counters), money, times, phone-like digit groups, symbols, Latin words
//! (English-katakana style, acronyms spelled by letter names) and URLs/e-mails as kana, and keeps
//! kanji, kana and the pause marks `. , ! ? —` and the newline. Everything else becomes a space.
//! Kanji stay: the dictionary reads them in `ja_rules::segment_run`.

use super::ja_lex;
use super::ja_numbers::{self as num, Counter, KNum};
use super::ja_rules;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The halfwidth katakana U+FF66..=U+FF9D as fullwidth.
const HALF: &str = "ヲァィゥェォャュョッーアイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン";

fn mark_compose(prev: char, voiced: bool) -> Option<char> {
    let u = prev as u32;
    let (hira, kata) = if (0x3041..=0x3096).contains(&u) {
        (u, false)
    } else if (0x30A1..=0x30F6).contains(&u) {
        (u - 0x60, true)
    } else {
        return None;
    };
    let out_h: u32 = if voiced {
        match hira {
            0x304B | 0x304D | 0x304F | 0x3051 | 0x3053 | 0x3055 | 0x3057 | 0x3059 | 0x305B | 0x305D | 0x305F | 0x3061 | 0x3064 | 0x3066 | 0x3068 | 0x306F | 0x3072 | 0x3075 | 0x3078 | 0x307B => hira + 1,
            0x3046 => 0x3094,
            _ => return None,
        }
    } else {
        match hira {
            0x306F | 0x3072 | 0x3075 | 0x3078 | 0x307B => hira + 2,
            _ => return None,
        }
    };
    char::from_u32(if kata { out_h + 0x60 } else { out_h })
}

fn push_str_chars(out: &mut Vec<char>, s: &str) {
    for c in s.chars() {
        out.push(c);
    }
}

fn push_folded(out: &mut Vec<char>, c0: char) {
    let mut c = c0;
    let u = c as u32;
    if u == 0x3099 || u == 0x309A || u == 0xFF9E || u == 0xFF9F || u == 0x309B || u == 0x309C {
        let voiced = u == 0x3099 || u == 0xFF9E || u == 0x309B;
        if let Some(&p) = out.last() {
            if let Some(m) = mark_compose(p, voiced) {
                let l = out.len();
                out[l - 1] = m;
            }
        }
        return;
    }
    if (0xFF01..=0xFF5E).contains(&u) {
        c = char::from_u32(u - 0xFEE0).unwrap_or(' ');
    } else if (0xFF66..=0xFF9D).contains(&u) {
        c = HALF.chars().nth((u - 0xFF66) as usize).unwrap_or(' ');
    } else if u == 0xFFE5 {
        c = '\u{00A5}';
    }
    match c {
        '\u{3002}' | '\u{FF61}' => out.push('.'),
        '\u{3001}' | '\u{FF64}' => out.push(','),
        '\u{FF62}' => out.push('\u{300C}'),
        '\u{FF63}' => out.push('\u{300D}'),
        '\u{FF65}' | '\u{30FB}' => out.push(' '),
        '\u{3000}' | '\u{00A0}' | '\t' | '\u{202F}' | '\u{205F}' => out.push(' '),
        '\u{2000}'..='\u{200A}' => out.push(' '),
        '\r' => {}
        '\n' => out.push('\n'),
        '\u{200B}'..='\u{200D}' | '\u{FEFF}' | '\u{00AD}' | '\u{FE00}'..='\u{FE0F}' | '\u{2060}' => {}
        '\u{2460}'..='\u{2473}' => {
            let k = (c as u32) - 0x2460 + 1;
            push_str_chars(out, &k.to_string());
        }
        '\u{2212}' | '\u{2013}' | '\u{2010}' | '\u{2011}' => out.push('-'),
        '\u{2014}' | '\u{2015}' => out.push('\u{2014}'),
        '\u{301C}' => out.push('~'),
        '\u{338E}' => push_str_chars(out, "mg"),
        '\u{338F}' => push_str_chars(out, "kg"),
        '\u{339C}' => push_str_chars(out, "mm"),
        '\u{339D}' => push_str_chars(out, "cm"),
        '\u{339E}' => push_str_chars(out, "km"),
        '\u{3396}' => push_str_chars(out, "ml"),
        _ => {
            let cu = c as u32;
            if cu < 32 || (0x7F..=0x9F).contains(&cu) {
                out.push(' ');
            } else {
                out.push(c);
            }
        }
    }
}

/// The characters of the text, folded. Refuses a text of more than `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut n = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        n += 1;
        if n > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        push_folded(&mut out, c);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------ helpers

fn fold_latin(c: char) -> Option<char> {
    if c.is_ascii_alphabetic() {
        return Some(c.to_ascii_lowercase());
    }
    let r = match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'a',
        'ç' | 'Ç' => 'c',
        'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => 'i',
        'ñ' | 'Ñ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => 'u',
        'ý' | 'ÿ' | 'Ý' => 'y',
        'ß' => 's',
        _ => return None,
    };
    Some(r)
}

fn is_latin(c: char) -> bool {
    fold_latin(c).is_some()
}

fn dgs(chars: &[char], i: usize) -> usize {
    let mut j = i;
    while j < chars.len() && chars[j].is_ascii_digit() {
        j += 1;
    }
    j
}

fn parse_u32(chars: &[char]) -> u32 {
    let mut v: u32 = 0;
    for &c in chars {
        v = v.saturating_mul(10).saturating_add(c.to_digit(10).unwrap_or(0));
    }
    v
}

fn try_date(chars: &[char], i: usize, out: &mut String) -> Option<usize> {
    let n = chars.len();
    let j = dgs(chars, i);
    if j >= n {
        return None;
    }
    let sep = chars[j];
    if sep != '/' && sep != '-' {
        return None;
    }
    let k0 = j + 1;
    let k = dgs(chars, k0);
    if k == k0 || k >= n || chars[k] != sep {
        return None;
    }
    let m0 = k + 1;
    let m = dgs(chars, m0);
    if m == m0 {
        return None;
    }
    if m + 1 < n && chars[m] == sep && chars[m + 1].is_ascii_digit() {
        return None;
    }
    let (la, lb, lc) = (j - i, k - k0, m - m0);
    let a = parse_u32(&chars[i..j]);
    let b = parse_u32(&chars[k0..k]);
    let c = parse_u32(&chars[m0..m]);
    let y: u32;
    let mo: u32;
    let d: u32;
    if (3..=4).contains(&la) && lb <= 2 && lc <= 2 {
        y = a;
        mo = b;
        d = c;
    } else if la <= 2 && lb <= 2 && lc == 4 {
        if b <= 12 {
            d = a;
            mo = b;
        } else if a <= 12 {
            mo = a;
            d = b;
        } else {
            return None;
        }
        y = c;
    } else {
        return None;
    }
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) {
        return None;
    }
    out.push_str(&num::read_with_counter(y as u128, Counter::Nen));
    out.push_str(&num::read_with_counter(mo as u128, Counter::Gatsu));
    out.push_str(&num::read_with_counter(d as u128, Counter::Nichi));
    Some(m)
}

fn try_time(chars: &[char], i: usize, out: &mut String) -> Option<usize> {
    let n = chars.len();
    let j = dgs(chars, i);
    if j - i > 2 || j + 2 >= n || chars[j] != ':' {
        return None;
    }
    if !chars[j + 1].is_ascii_digit() || !chars[j + 2].is_ascii_digit() {
        return None;
    }
    if j + 3 < n && chars[j + 3].is_ascii_digit() {
        return None;
    }
    let h = parse_u32(&chars[i..j]);
    let mi = parse_u32(&chars[j + 1..j + 3]);
    if h > 24 || mi > 59 {
        return None;
    }
    out.push_str(&num::read_with_counter(h as u128, Counter::Ji));
    if mi != 0 {
        out.push_str(&num::read_with_counter(mi as u128, Counter::Fun));
    }
    let mut end = j + 3;
    if end + 2 < n && chars[end] == ':' && chars[end + 1].is_ascii_digit() && chars[end + 2].is_ascii_digit() && !(end + 3 < n && chars[end + 3].is_ascii_digit()) {
        let s = parse_u32(&chars[end + 1..end + 3]);
        if s <= 59 {
            if s != 0 {
                out.push_str(&num::read_with_counter(s as u128, Counter::Plain("びょう")));
            }
            end += 3;
        }
    }
    Some(end)
}

/// Three or more digit groups joined by hyphens (a phone number, an address): read group by group.
fn try_hyphen_groups(chars: &[char], i: usize, out: &mut String) -> Option<usize> {
    let n = chars.len();
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut s = i;
    let mut end = i;
    loop {
        let e = dgs(chars, s);
        if e == s {
            break;
        }
        groups.push((s, e));
        end = e;
        if groups.len() >= 12 {
            break;
        }
        if e + 1 < n && chars[e] == '-' && chars[e + 1].is_ascii_digit() {
            s = e + 1;
        } else {
            break;
        }
    }
    if groups.len() < 3 {
        return None;
    }
    let total: usize = groups.iter().map(|(a, b)| b - a).sum();
    let zero_led = groups.iter().any(|(a, b)| b - a > 1 && chars[*a] == '0');
    let digitwise = total >= 8 || zero_led;
    for (gi, (a, b)) in groups.iter().enumerate() {
        if gi > 0 {
            out.push_str("の");
        }
        let text: String = chars[*a..*b].iter().collect();
        if digitwise || text.len() > 16 {
            out.push_str(&num::digits_reading(&text));
        } else {
            out.push_str(&num::cardinal(text.parse::<u128>().unwrap_or(0), &num::PLAIN));
        }
    }
    Some(end)
}

fn number_at(chars: &[char], i: usize, out: &mut String, unit: &mut Option<&'static str>) -> usize {
    let n = chars.len();
    if let Some(e) = try_date(chars, i, out) {
        *unit = None;
        return e;
    }
    if let Some(e) = try_time(chars, i, out) {
        *unit = None;
        return e;
    }
    if let Some(e) = try_hyphen_groups(chars, i, out) {
        *unit = None;
        return e;
    }
    let j = dgs(chars, i);
    let mut e = j;
    let mut int_s: String = chars[i..j].iter().collect();
    let mut grouped = false;
    loop {
        if e + 3 < n
            && chars[e] == ','
            && chars[e + 1].is_ascii_digit()
            && chars[e + 2].is_ascii_digit()
            && chars[e + 3].is_ascii_digit()
            && (e + 4 >= n || !chars[e + 4].is_ascii_digit())
            && (grouped || int_s.len() <= 3)
        {
            for k in 1..=3 {
                int_s.push(chars[e + k]);
            }
            e += 4;
            grouped = true;
        } else {
            break;
        }
    }
    let mut frac = String::new();
    if e + 1 < n && chars[e] == '.' && chars[e + 1].is_ascii_digit() {
        let f = dgs(chars, e + 1);
        frac = chars[e + 1..f].iter().collect();
        e = f;
    }
    let mut ord = false;
    if frac.is_empty() && e + 1 < n {
        let a = chars[e].to_ascii_lowercase();
        let b = chars[e + 1].to_ascii_lowercase();
        let is_ord = matches!((a, b), ('s', 't') | ('n', 'd') | ('r', 'd') | ('t', 'h'));
        if is_ord && (e + 2 >= n || !chars[e + 2].is_ascii_alphabetic()) {
            ord = true;
            e += 2;
        }
    }
    let counter = if ord { None } else { num::match_counter(chars, e) };
    let too_long = int_s.len() > 16;
    let leading_zero = int_s.len() > 1 && int_s.starts_with('0') && frac.is_empty();
    let value: u128 = if int_s.len() <= 30 { int_s.parse::<u128>().unwrap_or(0) } else { 0 };
    let digitwise = too_long || (leading_zero && counter.is_none());
    let number_reading = if digitwise { num::digits_reading(&int_s) } else { num::cardinal(value, &num::PLAIN) };
    let mut end = e;
    let mut body = String::new();
    if let Some((ctr, len)) = counter {
        if frac.is_empty() && !too_long {
            body.push_str(&num::read_with_counter(value, ctr));
        } else {
            body.push_str(&number_reading);
            if !frac.is_empty() {
                body.push_str("てん");
                body.push_str(&num::digits_reading(&frac));
            }
            body.push_str(num::unit_base(ctr));
        }
        end = e + len;
        *unit = None;
    } else {
        if ord {
            body.push_str("だい");
        }
        body.push_str(&number_reading);
        if !frac.is_empty() {
            body.push_str("てん");
            body.push_str(&num::digits_reading(&frac));
        }
        if let Some(u) = unit.take() {
            body.push_str(u);
        }
    }
    out.push_str(&body);
    // a range: 10~20, 10-20
    if end + 1 < n && (chars[end] == '~' || chars[end] == '-') && chars[end + 1].is_ascii_digit() {
        out.push_str("から");
        end += 1;
    }
    end
}

fn kanji_number_at(chars: &[char], i: usize, out: &mut String) -> usize {
    let n = chars.len();
    let mut j = i;
    while j < n && num::is_kanji_numeral(chars[j]) && j - i < 40 {
        j += 1;
    }
    let run = &chars[i..j];
    let ctr = num::match_counter(chars, j);
    let clen = ctr.map(|(_, l)| l).unwrap_or(0);
    if let Some((l, _)) = ja_lex::longest(chars, i) {
        if l > (j - i) + clen {
            out.extend(run.iter());
            return j;
        }
    }
    let (value, positional): (u128, Option<String>) = match num::parse_kanji_number(run) {
        KNum::Value(v) => (v, None),
        KNum::Digits(s) => {
            let v = if s.len() <= 30 { s.parse::<u128>().unwrap_or(0) } else { 0 };
            (v, Some(s))
        }
    };
    let mut end = j;
    if let Some((c, len)) = ctr {
        let long_digits = positional.as_ref().map_or(false, |s| s.len() > 16);
        if long_digits {
            if let Some(s) = positional.as_ref() {
                out.push_str(&num::digits_reading(s));
            }
            out.push_str(num::unit_base(c));
        } else {
            out.push_str(&num::read_with_counter(value, c));
        }
        end = j + len;
    } else if let Some(s) = positional {
        out.push_str(&num::digits_reading(&s));
    } else {
        out.push_str(&num::cardinal(value, &num::PLAIN));
    }
    end
}

fn is_url_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '/' | ':' | '@' | '%' | '?' | '=' | '&' | '#' | '+' | '~')
}

fn looks_like_url(tok: &[char]) -> bool {
    let s: String = tok.iter().collect::<String>().to_ascii_lowercase();
    if s.contains("://") || s.starts_with("www.") {
        return true;
    }
    if let Some(p) = s.find('@') {
        if p > 0 && p + 1 < s.len() && s[p + 1..].contains('.') {
            return true;
        }
    }
    false
}

fn word_of(tok: &[char], k: usize) -> (String, usize) {
    let mut e = k;
    let mut w = String::new();
    while e < tok.len() && tok[e].is_ascii_alphabetic() {
        w.push(tok[e].to_ascii_lowercase());
        e += 1;
    }
    (w, e)
}

fn url_reading(tok: &[char]) -> String {
    let mut out = String::new();
    let mut k = 0usize;
    let s: String = tok.iter().collect();
    if let Some(p) = s.find("://") {
        // the scheme is spelled by the names of its letters
        out.push_str(&ja_rules::spell_letters(&s[..p]));
        out.push(' ');
        k = p + 3;
    }
    while k < tok.len() {
        let c = tok[k];
        if c.is_ascii_alphabetic() {
            let (w, e) = word_of(tok, k);
            out.push_str(&ja_rules::latin_reading(&w, false));
            out.push(' ');
            k = e;
            continue;
        }
        if c.is_ascii_digit() {
            let mut e = k;
            let mut d = String::new();
            while e < tok.len() && tok[e].is_ascii_digit() {
                d.push(tok[e]);
                e += 1;
            }
            out.push_str(&num::digits_reading(&d));
            out.push(' ');
            k = e;
            continue;
        }
        let r = match c {
            '.' => "どっと ",
            '@' => "あっと ",
            '/' => "すらっしゅ ",
            '-' => "はいふん ",
            '_' => "あんだーすこあ ",
            '=' => "いこーる ",
            '&' => "あんど ",
            '~' => "ちるだ ",
            _ => "",
        };
        out.push_str(r);
        k += 1;
    }
    out
}

fn latin_at(chars: &[char], i: usize, out: &mut String) -> usize {
    let n = chars.len();
    let mut e = i;
    while e < n && e - i < 512 && is_url_char(chars[e]) {
        e += 1;
    }
    let mut t = e;
    while t > i && matches!(chars[t - 1], '.' | ':' | '-' | '?' | '&' | '=' | '#' | '%' | '+' | '~') {
        t -= 1;
    }
    if t > i && looks_like_url(&chars[i..t]) {
        out.push_str(&url_reading(&chars[i..t]));
        return t;
    }
    let mut j = i;
    let mut word = String::new();
    let mut all_upper = true;
    while j < n {
        let c = chars[j];
        if let Some(l) = fold_latin(c) {
            word.push(l);
            if !c.is_ascii_uppercase() {
                all_upper = false;
            }
            j += 1;
        } else if c == '\'' && j > i && j + 1 < n && is_latin(chars[j + 1]) {
            j += 1;
        } else {
            break;
        }
    }
    if j == i {
        return i + 1;
    }
    out.push_str(&ja_rules::latin_reading(&word, all_upper));
    j
}

fn symbol_reading(c: char) -> Option<&'static str> {
    let r = match c {
        '&' => "あんど",
        '@' => "あっと",
        '#' => "しゃーぷ",
        '+' => "ぷらす",
        '=' => "いこーる",
        '%' => "ぱーせんと",
        '\u{00D7}' => "かける",
        '\u{00F7}' => "わる",
        '\u{2103}' => "ど",
        '\u{00B0}' => "ど",
        '$' => "どる",
        '\u{20AC}' => "ゆーろ",
        '\u{00A3}' => "ぽんど",
        '\u{00A5}' => "えん",
        '\u{3012}' => "ゆうびん",
        _ => return None,
    };
    Some(r)
}

fn currency_unit(c: char) -> Option<&'static str> {
    match c {
        '$' => Some("どる"),
        '\u{20AC}' => Some("ゆーろ"),
        '\u{00A3}' => Some("ぽんど"),
        '\u{00A5}' => Some("えん"),
        _ => None,
    }
}

fn finish(s: String) -> String {
    let mut o = String::with_capacity(s.len());
    let mut last_space = true;
    for c in s.chars() {
        if c == ' ' {
            if !last_space {
                o.push(' ');
                last_space = true;
            }
        } else {
            o.push(c);
            last_space = false;
        }
    }
    while o.ends_with(' ') {
        o.pop();
    }
    o
}

/// The folded characters as text: numbers, symbols, Latin words and URLs as kana; kanji and kana
/// kept; the pause marks `. , ! ? —` and the newline kept; everything else a space.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let n = chars.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    let mut unit: Option<&'static str> = None;
    while i < n {
        let c = chars[i];
        if c.is_ascii_digit() {
            i = number_at(chars, i, &mut out, &mut unit);
            continue;
        }
        if num::is_kanji_numeral(c) {
            i = kanji_number_at(chars, i, &mut out);
            continue;
        }
        if ja_rules::is_kanji(c) {
            if let Some((l, _)) = ja_lex::longest(chars, i) {
                if l >= 2 && chars[i..i + l].iter().any(|&x| num::is_kanji_numeral(x)) {
                    out.extend(chars[i..i + l].iter());
                    i += l;
                    continue;
                }
            }
            out.push(c);
            i += 1;
            continue;
        }
        if ja_rules::is_kana_like(c) {
            out.push(c);
            i += 1;
            continue;
        }
        if is_latin(c) {
            i = latin_at(chars, i, &mut out);
            continue;
        }
        if let Some(u) = currency_unit(c) {
            if i + 1 < n && chars[i + 1].is_ascii_digit() {
                unit = Some(u);
                i += 1;
                continue;
            }
        }
        match c {
            ' ' => out.push(' '),
            '\n' => out.push('\n'),
            '.' | ',' | '!' | '?' => out.push(c),
            ':' | ';' | '\u{2026}' => out.push(','),
            '\u{2014}' => out.push('\u{2014}'),
            '(' | ')' | '[' | ']' | '{' | '}' | '\u{300C}' | '\u{300D}' | '\u{300E}' | '\u{300F}' | '\u{3010}' | '\u{3011}' | '\u{3008}' | '\u{3009}' | '\u{300A}' | '\u{300B}' | '\u{3014}' | '\u{3015}' => out.push(','),
            '-' => {
                let next_digit = i + 1 < n && chars[i + 1].is_ascii_digit();
                let prev_word = i > 0 && chars[i - 1].is_alphanumeric();
                if next_digit && !prev_word {
                    out.push_str("まいなす");
                } else {
                    out.push(' ');
                }
            }
            _ => match symbol_reading(c) {
                Some(r) => out.push_str(r),
                None => out.push(' '),
            },
        }
        i += 1;
    }
    finish(out)
}
