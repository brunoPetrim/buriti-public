//! Text normalisation for Finnish: lowercase, NFC composition of the Latin letters of the language
//! (no crate), quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates,
//! units, abbreviations, links and phone numbers written as words.
//!
//! The output uses only: lowercase Latin letters (a-z, å ä ö š ž é ü), spaces, hyphens inside words,
//! the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n` for a paragraph
//! break. Everything else is dropped (documented: letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a number is read in the nominative, the unit after it in the partitive (`5 euroa`), except for
//!   the number 1 (`yksi euro`); the number itself is not inflected after a colon (`10:llä` is `kymmenen`);
//! - `31.12.2026` and `31/12/2026` are dates: ordinal day, month in the partitive, year as a cardinal
//!   (`kolmaskymmenesensimmäinen joulukuuta kaksituhatta kaksikymmentäkuusi`); two-digit years: up to
//!   50 is 20yy, above 50 is 19yy;
//! - `1.` followed by a word that starts with a letter is an ordinal (`ensimmäinen`); a number with a
//!   dot at the end of a sentence (digit, dot, space, capital letter) is not;
//! - `10:30` is `kymmenen kolmekymmentä`, `10:00` is `kymmenen`; `10.30` is a time only after `klo`;
//! - a space between groups of three digits (`1 000 000`) and a dot (`1.000`) are thousands separators;
//!   the comma is the decimal mark (`3,5` is `kolme pilkku viisi`, the decimals one by one);
//! - phone numbers (`+358 40 123 4567`, `040-1234567`, a number that starts with 0) are read digit by digit;
//! - a URL or an e-mail address is read by its parts (`piste`, `vinoviiva`, `ät`);
//! - the period after an abbreviation is not a sentence end, except for `jne.`, `ym.`, `yms.`, `tms.`, `jms.`;
//! - a unit is read right after a number (`5 m` is `viisi metriä`); the abbreviations `mm.` and `n.`
//!   need their period.

use super::fi_numbers as num;
use super::fi_rules::plant_fi;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// Marks a dot that follows a digit and ends a sentence (a capital letter comes next): it is not
/// the dot of an ordinal. It becomes `.` in the output.
const DOT_LEADER: char = '\u{2024}';

/// (abbreviation, singular, partitive) read after a number.
const UNITS: &[(&str, &str, &str)] = &[
    ("kg", "kilogramma", "kilogrammaa"),
    ("g", "gramma", "grammaa"),
    ("mg", "milligramma", "milligrammaa"),
    ("t", "tonni", "tonnia"),
    ("km", "kilometri", "kilometriä"),
    ("m", "metri", "metriä"),
    ("dm", "desimetri", "desimetriä"),
    ("cm", "senttimetri", "senttimetriä"),
    ("mm", "millimetri", "millimetriä"),
    ("l", "litra", "litraa"),
    ("dl", "desilitra", "desilitraa"),
    ("cl", "senttilitra", "senttilitraa"),
    ("ml", "millilitra", "millilitraa"),
    ("h", "tunti", "tuntia"),
    ("min", "minuutti", "minuuttia"),
    ("s", "sekunti", "sekuntia"),
    ("km/h", "kilometri tunnissa", "kilometriä tunnissa"),
    ("m/s", "metri sekunnissa", "metriä sekunnissa"),
    ("kpl", "kappale", "kappaletta"),
    ("°c", "aste celsius", "astetta celsius"),
    ("°f", "aste fahrenheit", "astetta fahrenheit"),
    ("°", "aste", "astetta"),
    ("m²", "neliömetri", "neliömetriä"),
    ("m2", "neliömetri", "neliömetriä"),
    ("km²", "neliökilometri", "neliökilometriä"),
    ("km2", "neliökilometri", "neliökilometriä"),
    ("m³", "kuutiometri", "kuutiometriä"),
    ("m3", "kuutiometri", "kuutiometriä"),
    ("ha", "hehtaari", "hehtaaria"),
    ("kb", "kilotavu", "kilotavua"),
    ("mb", "megatavu", "megatavua"),
    ("gb", "gigatavu", "gigatavua"),
    ("tb", "teratavu", "teratavua"),
    ("hz", "hertsi", "hertsiä"),
    ("khz", "kilohertsi", "kilohertsiä"),
    ("mhz", "megahertsi", "megahertsiä"),
    ("ghz", "gigahertsi", "gigahertsiä"),
    ("w", "watti", "wattia"),
    ("kw", "kilowatti", "kilowattia"),
    ("kwh", "kilowattitunti", "kilowattituntia"),
    ("v", "voltti", "volttia"),
    ("vrk", "vuorokausi", "vuorokautta"),
    ("kk", "kuukausi", "kuukautta"),
    ("vk", "viikko", "viikkoa"),
    ("snt", "sentti", "senttiä"),
];

/// (abbreviation, words, the period stays, the abbreviation is read only with its period).
const ABBR: &[(&str, &str, bool, bool)] = &[
    ("esim", "esimerkiksi", false, false),
    ("jne", "ja niin edelleen", true, false),
    ("mm", "muun muassa", false, true),
    ("ym", "ynnä muuta", true, true),
    ("yms", "ynnä muuta sellaista", true, false),
    ("tms", "tai muuta sellaista", true, false),
    ("jms", "ja muuta sellaista", true, false),
    ("ks", "katso", false, true),
    ("n", "noin", false, true),
    ("ns", "niin sanottu", false, true),
    ("ts", "toisin sanoen", false, true),
    ("vrt", "vertaa", false, true),
    ("nro", "numero", false, false),
    ("klo", "kello", false, false),
    ("tri", "tohtori", false, true),
    ("prof", "professori", false, false),
    ("dos", "dosentti", false, true),
    ("puh", "puhelin", false, false),
    ("huom", "huomaa", false, false),
    ("alk", "alkaen", false, true),
    ("mrd", "miljardia", false, true),
    ("milj", "miljoonaa", false, true),
    ("ekr", "ennen kristuksen syntymää", false, true),
    ("jkr", "jälkeen kristuksen syntymän", false, true),
    ("eaa", "ennen ajanlaskun alkua", false, true),
    ("kpl", "kappaletta", false, false),
    ("pj", "puheenjohtaja", false, true),
];

/// Compose a base letter and a combining mark when the language has the letter.
fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{308}') => 'ä',
        ('o', '\u{308}') => 'ö',
        ('u', '\u{308}') => 'ü',
        ('a', '\u{30a}') => 'å',
        ('s', '\u{30c}') => 'š',
        ('z', '\u{30c}') => 'ž',
        ('e', '\u{301}') => 'é',
        _ => return None,
    })
}

/// Letters of other languages folded to the nearest letter of Finnish.
fn fold_letter(c: char, out: &mut Vec<char>) {
    match c {
        'ø' => out.push('ö'),
        'æ' => out.push('ä'),
        'ß' => {
            out.push('s');
            out.push('s');
        }
        'ñ' => out.push('n'),
        'ç' => out.push('c'),
        'ð' => out.push('d'),
        'ł' => out.push('l'),
        'á' | 'à' | 'â' | 'ã' => out.push('a'),
        'í' | 'ì' | 'î' | 'ï' => out.push('i'),
        'ó' | 'ò' | 'ô' | 'õ' => out.push('o'),
        'ú' | 'ù' | 'û' => out.push('u'),
        'è' | 'ê' | 'ë' => out.push('e'),
        'ý' | 'ÿ' => out.push('y'),
        other => out.push(other),
    }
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
    fold_letter(c, out);
}

/// White space, then a capital letter, from `from` on.
fn sentence_end_after(src: &[char], from: usize) -> bool {
    let mut j = from;
    let mut saw_ws = false;
    while j < src.len() && src[j].is_whitespace() {
        saw_ws = true;
        j += 1;
    }
    saw_ws && j < src.len() && src[j].is_uppercase()
}

/// Lowercase and compose; refuses a text above `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut src: Vec<char> = Vec::new();
    for c in text.chars() {
        if src.len() >= MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        src.push(c);
    }
    let n = src.len();
    let mut out: Vec<char> = Vec::new();
    for i in 0..n {
        let c = src[i];
        if c == '.' && i > 0 && src[i - 1].is_ascii_digit() && sentence_end_after(&src, i + 1) {
            out.push(DOT_LEADER);
            continue;
        }
        if c == '\u{2212}' {
            out.push('-');
            continue;
        }
        if c == '\u{2013}' && i > 0 && i + 1 < n && src[i - 1].is_ascii_digit() && src[i + 1].is_ascii_digit() {
            out.push('-');
            continue;
        }
        for lc in c.to_lowercase() {
            push_composed(&mut out, lc);
        }
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'å' | 'ä' | 'ö' | 'š' | 'ž' | 'é' | 'ü')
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
    matches!(c, '.' | ',' | ';' | ':' | '?' | '!' | '\u{2014}' | DOT_LEADER)
}

/// (core, trailing pause marks without repeats; the sentence-end dot after a digit is a `.`)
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
        let c = if c == DOT_LEADER { '.' } else { c };
        if !trail.ends_with(c) {
            trail.push(c);
        }
    }
    (core, trail)
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn is_neg(raw: &str) -> bool {
    let mut it = raw.chars();
    match (it.next(), it.next()) {
        (Some('-'), Some(d)) => d.is_ascii_digit(),
        _ => false,
    }
}

// ----------------------------------------------------------------------------------------------- numbers

struct Num {
    int: String,
    frac: Option<String>,
}

/// `s` with its thousands dots removed, or `None` when the dots are not a thousands separator
/// (first group of 1 to 3 digits that does not start with 0, then groups of exactly 3).
fn strip_thousands(s: &str) -> Option<String> {
    if !s.contains('.') {
        return Some(s.to_string());
    }
    let groups: Vec<&str> = s.split('.').collect();
    if groups[0].is_empty() || groups[0].len() > 3 || groups[0].starts_with('0') {
        return None;
    }
    for g in &groups[1..] {
        if g.len() != 3 {
            return None;
        }
    }
    Some(groups.concat())
}

/// The numeric prefix of `ch` (digits, thousands dots, a decimal comma or dot) and its length.
fn parse_number(ch: &[char]) -> Option<(Num, usize)> {
    if ch.is_empty() || !ch[0].is_ascii_digit() {
        return None;
    }
    let mut end = 0usize;
    let mut i = 0usize;
    while i < ch.len() {
        if ch[i].is_ascii_digit() {
            end = i + 1;
            i += 1;
        } else if (ch[i] == '.' || ch[i] == ',') && i + 1 < ch.len() && ch[i + 1].is_ascii_digit() {
            i += 1;
        } else {
            break;
        }
    }
    let s: String = ch[..end].iter().collect();
    if let Some((a, b)) = s.split_once(',') {
        if b.contains('.') || b.contains(',') {
            return None;
        }
        let int = strip_thousands(a)?;
        return Some((Num { int, frac: Some(b.to_string()) }, end));
    }
    if s.contains('.') {
        if let Some(d) = strip_thousands(&s) {
            return Some((Num { int: d, frac: None }, end));
        }
        if s.matches('.').count() == 1 {
            let (a, b) = s.split_once('.')?;
            return Some((Num { int: a.to_string(), frac: Some(b.to_string()) }, end));
        }
        return None;
    }
    Some((Num { int: s, frac: None }, end))
}

/// An integer written as digits, as words (digit by digit when it starts with 0 or is huge).
fn say_int(s: &str) -> String {
    if (s.len() > 1 && s.starts_with('0')) || s.len() > 15 {
        return num::digits(s);
    }
    match s.parse::<u64>() {
        Ok(v) => num::cardinal(v).unwrap_or_else(|| num::digits(s)),
        Err(_) => num::digits(s),
    }
}

fn say_num(n: &Num, neg: bool) -> String {
    let mut w = String::new();
    if neg {
        w.push_str("miinus ");
    }
    w.push_str(&say_int(&n.int));
    if let Some(f) = &n.frac {
        w.push_str(" pilkku ");
        w.push_str(&num::digits(f));
    }
    w
}

fn is_one(n: &Num) -> bool {
    n.frac.is_none() && n.int == "1"
}

fn unit_words(abbr: &str, one: bool) -> Option<&'static str> {
    let one = one && !plant_fi(24);
    UNITS.iter().find(|(a, _, _)| *a == abbr).map(|(_, s, p)| if one { *s } else { *p })
}

fn is_currency(c: char) -> bool {
    matches!(c, '€' | '$' | '£')
}

fn money(n: &Num, neg: bool, sym: char) -> String {
    let (sg, pl, csg, cpl) = match sym {
        '€' => ("euro", "euroa", "sentti", "senttiä"),
        '$' => ("dollari", "dollaria", "sentti", "senttiä"),
        _ => ("punta", "puntaa", "penni", "penniä"),
    };
    if let Some(f) = &n.frac {
        if !f.is_empty() && f.len() <= 2 {
            let mut c = f.clone();
            if c.len() == 1 {
                c.push('0');
            }
            let cents: u64 = c.parse().unwrap_or(0);
            let mut out = String::new();
            if neg {
                out.push_str("miinus ");
            }
            out.push_str(&say_int(&n.int));
            out.push(' ');
            out.push_str(if n.int == "1" { sg } else { pl });
            if cents > 0 {
                out.push(' ');
                out.push_str(&num::cardinal(cents).unwrap_or_default());
                out.push(' ');
                out.push_str(if cents == 1 { csg } else { cpl });
            }
            return out;
        }
        return format!("{} {}", say_num(n, neg), pl);
    }
    format!("{} {}", say_num(n, neg), if is_one(n) { sg } else { pl })
}

fn percent(base: &str, one: bool) -> String {
    format!("{} {}", base, if one && !plant_fi(24) { "prosentti" } else { "prosenttia" })
}

/// The words for a number followed by the token `nx` (a unit, `%` or a currency sign), if it is one.
fn word_after(n: &Num, neg: bool, base: &str, nx: &str) -> Option<String> {
    let one = is_one(n);
    if nx == "%" {
        return Some(percent(base, one));
    }
    let mut it = nx.chars();
    if let (Some(c), None) = (it.next(), it.next()) {
        if is_currency(c) {
            return Some(money(n, neg, c));
        }
    }
    unit_words(nx, one).map(|u| format!("{} {}", base, u))
}

/// A number with what is glued to it (`5kg`, `50%`, `5-vuotias`) and the unit that follows it.
fn numeric(core: &str, neg: bool, next: Option<&str>) -> Option<(String, usize)> {
    let ch: Vec<char> = core.chars().collect();
    let (n, end) = parse_number(&ch)?;
    let rest: Vec<char> = ch[end..].to_vec();
    let base = say_num(&n, neg);
    if rest.is_empty() {
        if let Some(nx) = next {
            if let Some(w) = word_after(&n, neg, &base, nx) {
                return Some((w, 1));
            }
        }
        return Some((base, 0));
    }
    if rest[0] == ':' && rest.len() > 1 && is_letter(rest[1]) {
        // an inflection ending (10:llä): the number stays in the nominative
        return Some((base, 0));
    }
    if rest[0] == '-' && rest.len() > 1 && is_letter(rest[1]) {
        let tail = general(&rest[1..]);
        return Some((format!("{}{}", base, tail), 0));
    }
    let suffix: String = rest.iter().collect();
    if let Some(w) = word_after(&n, neg, &base, &suffix) {
        return Some((w, 0));
    }
    Some((format!("{} {}", base, general(&rest)), 0))
}

/// `12-14`, `040-1234567`: a range (`viiva` between the numbers) or a phone number (digit by digit).
fn hyphen_digits(ch: &[char], neg: bool, next: Option<&str>) -> Option<(String, usize)> {
    let mut p = 0usize;
    while p < ch.len() && ch[p].is_ascii_digit() {
        p += 1;
    }
    if p == 0 || p + 1 >= ch.len() || ch[p] != '-' || !ch[p + 1].is_ascii_digit() {
        return None;
    }
    let a: String = ch[..p].iter().collect();
    let rest: Vec<char> = ch[p + 1..].to_vec();
    let mut q = 0usize;
    while q < rest.len() && rest[q].is_ascii_digit() {
        q += 1;
    }
    let b: String = rest[..q].iter().collect();
    let phone = (a.len() > 1 && a.starts_with('0')) || (b.len() > 1 && b.starts_with('0')) || a.len() + b.len() >= 7;
    let rest_str: String = rest.iter().collect();
    if phone {
        return Some((format!("{} {}", num::digits(&a), num::digits(&rest_str)), 0));
    }
    let first = if neg { format!("miinus {}", say_int(&a)) } else { say_int(&a) };
    let (w2, used) = numeric(&rest_str, false, next)?;
    Some((format!("{} viiva {}", first, w2), used))
}

// ----------------------------------------------------------------------------------------------- dates and times

fn date_words(core: &str, dot_after: bool) -> Option<(String, bool)> {
    let sep = if core.contains('/') {
        '/'
    } else if core.contains('-') {
        '-'
    } else {
        '.'
    };
    let parts: Vec<&str> = core.split(sep).collect();
    if parts.iter().any(|p| !is_digits(p)) {
        return None;
    }
    if parts.len() == 3 {
        let (d, m, y) = if parts[0].len() == 4 { (parts[2], parts[1], parts[0]) } else { (parts[0], parts[1], parts[2]) };
        if d.len() > 2 || m.len() > 2 || !(y.len() == 2 || y.len() == 4) {
            return None;
        }
        let dn: u64 = d.parse().ok()?;
        let mn: u32 = m.parse().ok()?;
        let yn: u64 = y.parse().ok()?;
        if !(1..=31).contains(&dn) || !(1..=12).contains(&mn) {
            return None;
        }
        let year = if y.len() == 2 {
            if yn <= 50 {
                2000 + yn
            } else {
                1900 + yn
            }
        } else {
            yn
        };
        let w = format!("{} {} {}", num::ordinal(dn)?, num::month_name(mn)?, num::cardinal(year)?);
        return Some((w, false));
    }
    if parts.len() == 2 && sep == '.' && dot_after && parts[0].len() <= 2 && parts[1].len() <= 2 {
        let dn: u64 = parts[0].parse().ok()?;
        let mn: u32 = parts[1].parse().ok()?;
        if !(1..=31).contains(&dn) || !(1..=12).contains(&mn) {
            return None;
        }
        let w = format!("{} {}", num::ordinal(dn)?, num::month_name(mn)?);
        return Some((w, true));
    }
    None
}

fn minute_words(m: u64) -> String {
    if m < 10 {
        format!("nolla {}", num::digit_word(m as u32))
    } else {
        num::cardinal(m).unwrap_or_default()
    }
}

fn time_words(core: &str, after_klo: bool) -> Option<String> {
    let sep = if core.contains(':') {
        ':'
    } else if after_klo {
        '.'
    } else {
        return None;
    };
    let parts: Vec<&str> = core.split(sep).collect();
    if parts.len() < 2 || parts.len() > 3 || parts.iter().any(|p| !is_digits(p)) {
        return None;
    }
    if parts[0].len() > 2 || parts[1].len() != 2 || (parts.len() == 3 && parts[2].len() != 2) {
        return None;
    }
    let h: u64 = parts[0].parse().ok()?;
    let m: u64 = parts[1].parse().ok()?;
    let s: u64 = if parts.len() == 3 { parts[2].parse().ok()? } else { 0 };
    if h > 24 || m > 59 || s > 59 {
        return None;
    }
    let mut w = num::cardinal(h)?;
    if m > 0 {
        w.push(' ');
        w.push_str(&minute_words(m));
    }
    if s > 0 {
        w.push(' ');
        w.push_str(&minute_words(s));
    }
    Some(w)
}

// ----------------------------------------------------------------------------------------------- phones and links

/// The tokens of a phone number that starts at `i` (a `+` or a leading 0, then groups of digits).
fn phone_run(toks: &[String], i: usize) -> Option<(String, usize)> {
    let (core, trail) = split_token(&toks[i]);
    let ch: Vec<char> = core.chars().collect();
    let plus = ch.len() > 1 && ch[0] == '+' && ch[1].is_ascii_digit();
    let zero = ch.len() >= 2 && ch[0] == '0' && is_digits(&core);
    if !plus && !zero {
        return None;
    }
    let mut all: String = core.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut used = 0usize;
    let mut last_trail = trail;
    while used < 5 && last_trail.is_empty() && i + used + 1 < toks.len() {
        let (c2, t2) = split_token(&toks[i + used + 1]);
        if c2.len() >= 2 && c2.len() <= 10 && is_digits(&c2) {
            all.push_str(&c2);
            used += 1;
            last_trail = t2;
        } else {
            break;
        }
    }
    let words = num::digits(&all);
    if words.is_empty() {
        return None;
    }
    Some((if plus { format!("plus {}", words) } else { words }, used))
}

fn read_link(core: &str) -> Option<String> {
    let scheme_len = if core.starts_with("https://") {
        8
    } else if core.starts_with("http://") {
        7
    } else if core.starts_with("ftp://") {
        6
    } else {
        0
    };
    let is_www = core.starts_with("www.") && core.len() > 4;
    let is_mail = match core.find('@') {
        Some(p) => p > 0 && p + 1 < core.len() && core[p + 1..].contains('.'),
        None => false,
    };
    if scheme_len == 0 && !is_www && !is_mail {
        return None;
    }
    let body = core[scheme_len..].trim_end_matches('/');
    let mut res = String::new();
    let mut word = String::new();
    for c in body.chars() {
        if is_letter(c) {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            add(&mut res, &word);
            word.clear();
        }
        if let Some(d) = c.to_digit(10) {
            add(&mut res, num::digit_word(d));
            continue;
        }
        let w = match c {
            '.' => "piste",
            '/' => "vinoviiva",
            '@' => "ät",
            ':' => "kaksoispiste",
            '-' => "viiva",
            '_' => "alaviiva",
            '?' => "kysymysmerkki",
            '=' => "yhtä kuin",
            '&' => "ja",
            '#' => "risuaita",
            _ => "",
        };
        add(&mut res, w);
    }
    if !word.is_empty() {
        add(&mut res, &word);
    }
    Some(res)
}

// ----------------------------------------------------------------------------------------------- the rest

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

fn flush_word(res: &mut String, word: &mut String) {
    let w = word.trim_matches('-').to_string();
    add(res, &w);
    word.clear();
}

fn flush_digits(res: &mut String, digits: &mut String) {
    if digits.is_empty() {
        return;
    }
    let ch: Vec<char> = digits.chars().collect();
    let w = match parse_number(&ch) {
        Some((n, end)) if end == ch.len() => say_num(&n, false),
        _ => num::digits(digits.as_str()),
    };
    add(res, &w);
    digits.clear();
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
        } else if c == ':' && !word.is_empty() && i + 1 < n && is_letter(ch[i + 1]) {
            // the colon of an inflection ending (eu:n): the ending is glued to the word
        } else {
            flush_word(&mut res, &mut word);
            flush_digits(&mut res, &mut digits);
            match c {
                '&' => add(&mut res, "ja"),
                '+' => add(&mut res, "plus"),
                '=' => add(&mut res, "yhtä kuin"),
                '%' => add(&mut res, "prosenttia"),
                '@' => add(&mut res, "ät"),
                '#' => add(&mut res, "risuaita"),
                '€' => add(&mut res, "euroa"),
                '$' => add(&mut res, "dollaria"),
                '£' => add(&mut res, "puntaa"),
                '°' => add(&mut res, "astetta"),
                '/' => add(&mut res, "vinoviiva"),
                '\\' => add(&mut res, "kenoviiva"),
                '*' => add(&mut res, "tähti"),
                '_' => add(&mut res, "alaviiva"),
                '<' => add(&mut res, "pienempi kuin"),
                '>' => add(&mut res, "suurempi kuin"),
                '×' => add(&mut res, "kertaa"),
                '÷' => add(&mut res, "jaettuna"),
                '±' => add(&mut res, "plus miinus"),
                '~' => add(&mut res, "noin"),
                '.' | ',' | ';' | ':' | '?' | '!' => punct(&mut res, c),
                _ => {}
            }
        }
        i += 1;
    }
    flush_word(&mut res, &mut word);
    flush_digits(&mut res, &mut digits);
    res
}

struct Ctx {
    after_klo: bool,
    dot_after: bool,
    next_letter: bool,
}

struct Res {
    words: String,
    used: usize,
    eat_dot: bool,
}

fn plain(words: String) -> Res {
    Res { words, used: 0, eat_dot: false }
}

/// The words of one token (its core, without the pause marks around it). `used` is 1 when the next
/// token (a unit) was read with it; `eat_dot` when the dot after the token belongs to it.
fn handle(core: &str, neg: bool, next: Option<&str>, ctx: &Ctx) -> Res {
    let ch: Vec<char> = core.chars().collect();
    if ch.is_empty() {
        return plain(String::new());
    }
    if let Some(w) = read_link(core) {
        return plain(w);
    }
    if ch[0] == '+' && ch.len() > 1 && ch[1].is_ascii_digit() {
        let all: String = ch[1..].iter().filter(|c| c.is_ascii_digit()).collect();
        return plain(format!("plus {}", num::digits(&all)));
    }
    if is_currency(ch[0]) && ch.len() > 1 && ch[1].is_ascii_digit() {
        if let Some((n, end)) = parse_number(&ch[1..]) {
            if 1 + end == ch.len() {
                return plain(money(&n, neg, ch[0]));
            }
        }
    }
    if ch[0].is_ascii_digit() {
        if !neg && ctx.dot_after && ctx.next_letter && is_digits(core) && core.len() <= 6 {
            if let Some(w) = core.parse::<u64>().ok().and_then(num::ordinal) {
                return Res { words: w, used: 0, eat_dot: true };
            }
        }
        if let Some(w) = time_words(core, ctx.after_klo) {
            return plain(w);
        }
        if let Some((w, eat)) = date_words(core, ctx.dot_after) {
            return Res { words: w, used: 0, eat_dot: eat };
        }
        if let Some((w, used)) = hyphen_digits(&ch, neg, next) {
            return Res { words: w, used, eat_dot: false };
        }
        if let Some((w, used)) = numeric(core, neg, next) {
            return Res { words: w, used, eat_dot: false };
        }
    }
    if let Some((_, words, keep_dot, needs_dot)) = ABBR.iter().find(|(a, _, _, _)| *a == core) {
        if !*needs_dot || ctx.dot_after {
            return Res { words: words.to_string(), used: 0, eat_dot: !*keep_dot };
        }
    }
    plain(general(&ch))
}

/// A group of digits that can be followed by a group of three: `1`, `12`, `123`, `1.234`.
fn is_group_start(s: &str) -> bool {
    let groups: Vec<&str> = s.split('.').collect();
    if groups[0].is_empty() || groups[0].len() > 3 || groups[0].starts_with('0') || !is_digits(groups[0]) {
        return false;
    }
    groups[1..].iter().all(|g| g.len() == 3 && is_digits(g))
}

/// `1 000 000` is one token `1.000.000` (a space, or a no-break space, between groups of digits).
/// The groups of a phone number (`+358 40 123 4567`) are left alone.
fn merge_thousands(toks: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut in_phone = false;
    for t in toks {
        let (core, _) = split_token(&t);
        let digits_only = is_digits(&core);
        let plus = core.starts_with('+') && core.chars().nth(1).map_or(false, |c| c.is_ascii_digit());
        let mut merged = false;
        if !in_phone {
            if let Some(last) = out.last_mut() {
                if is_group_start(last.as_str()) && core.len() == 3 && digits_only && t.starts_with(core.as_str()) {
                    last.push('.');
                    last.push_str(&t);
                    merged = true;
                }
            }
        }
        if !merged {
            // a group of zeros that was just merged (`1 000`) is not the start of a phone number
            if plus || (digits_only && core.len() >= 2 && core.starts_with('0')) {
                in_phone = true;
            } else if !digits_only {
                in_phone = false;
            }
            out.push(t);
        }
    }
    out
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
    let toks = merge_thousands(tokens(chars));
    let mut out = String::new();
    let mut prev_core = String::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "\n" {
            // two line breaks, so that a second pass sees a paragraph again (idempotence)
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            prev_core.clear();
            i += 1;
            continue;
        }
        let raw = toks[i].clone();
        let (core, _) = split_token(&raw);
        let (words, used, eat_dot) = if let Some((w, u)) = phone_run(&toks, i) {
            (w, u, false)
        } else {
            let next_core = toks.get(i + 1).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0);
            let ctx = Ctx {
                after_klo: prev_core == "klo" || prev_core == "kello",
                dot_after: raw.ends_with('.'),
                next_letter: next_core.as_deref().map_or(false, |s| s.chars().next().map_or(false, is_letter)),
            };
            let r = handle(&core, is_neg(&raw), next_core.as_deref(), &ctx);
            (r.words, r.used, r.eat_dot)
        };
        let (_, mut trail) = split_token(&toks[i + used]);
        if eat_dot && trail.starts_with('.') {
            trail.remove(0);
        }
        if toks[i + used] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
            }
            if !out.is_empty() {
                out.push('\u{2014}');
            }
            prev_core.clear();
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
