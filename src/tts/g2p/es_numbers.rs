//! Spanish number words: cardinals up to 10^18 - 1 (long scale: mil millones, billón), ordinals,
//! decimals, currency, dates and times.
//!
//! HAND-WRITTEN from the author's knowledge of Spanish (Spain). Decisions (a native speaker must read them):
//! - `uno` before a noun is apocopated (`un`, `veintiún`, `treinta y un`) and feminine as `una`
//!   (`veintiuna`); the hundreds follow the gender (`doscientas`);
//! - `mil` is never preceded by `un`; `un millón`, `dos millones`, `mil millones`, `un billón` (10^12);
//! - a decimal comma and a decimal point are both read `coma`;
//! - a date is read `treinta y uno de diciembre de dos mil veintiséis`, the day `1` as `uno`;
//! - a time is read without the article (`diez y treinta`); the quarter and the half only up to 12 h.

const MAX_CARDINAL: u64 = 999_999_999_999_999_999;

const ONES: [&str; 30] = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
];

const TENS: [&str; 10] = ["", "", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"];

const HUNDREDS_M: [&str; 10] = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"];

const HUNDREDS_F: [&str; 10] = ["", "ciento", "doscientas", "trescientas", "cuatrocientas", "quinientas", "seiscientas", "setecientas", "ochocientas", "novecientas"];

pub(crate) const MONTHS: [&str; 12] = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"];

const ORD_1_19: [&str; 20] = [
    "",
    "primero",
    "segundo",
    "tercero",
    "cuarto",
    "quinto",
    "sexto",
    "séptimo",
    "octavo",
    "noveno",
    "décimo",
    "undécimo",
    "duodécimo",
    "decimotercero",
    "decimocuarto",
    "decimoquinto",
    "decimosexto",
    "decimoséptimo",
    "decimoctavo",
    "decimonoveno",
];

const ORD_TENS: [&str; 10] = ["", "", "vigésimo", "trigésimo", "cuadragésimo", "quincuagésimo", "sexagésimo", "septuagésimo", "octogésimo", "nonagésimo"];

fn one_form(fem: bool, apoc: bool) -> &'static str {
    if fem {
        "una"
    } else if apoc {
        "un"
    } else {
        "uno"
    }
}

/// 1..=99 (empty for 0).
fn below_100(n: u64, fem: bool, apoc: bool) -> String {
    if n == 0 {
        return String::new();
    }
    if n == 1 {
        return one_form(fem, apoc).to_string();
    }
    if n == 21 {
        let w = if fem {
            "veintiuna"
        } else if apoc {
            "veintiún"
        } else {
            "veintiuno"
        };
        return w.to_string();
    }
    if n < 30 {
        return ONES[n as usize].to_string();
    }
    let t = (n / 10) as usize;
    let u = n % 10;
    if u == 0 {
        TENS[t].to_string()
    } else if u == 1 {
        format!("{} y {}", TENS[t], one_form(fem, apoc))
    } else {
        format!("{} y {}", TENS[t], ONES[u as usize])
    }
}

/// 1..=999 (empty for 0).
fn below_1000(n: u64, fem: bool, apoc: bool) -> String {
    if n == 0 {
        return String::new();
    }
    let h = (n / 100) as usize;
    let r = n % 100;
    if h == 0 {
        return below_100(r, fem, apoc);
    }
    if r == 0 && h == 1 {
        return "cien".to_string();
    }
    let hw = if fem { HUNDREDS_F[h] } else { HUNDREDS_M[h] };
    if r == 0 {
        hw.to_string()
    } else {
        format!("{} {}", hw, below_100(r, fem, apoc))
    }
}

/// 1..=999_999 (empty for 0): the thousands, then the rest.
fn below_million(x: u64, fem: bool, apoc: bool) -> String {
    let th = x / 1000;
    let rest = x % 1000;
    let mut parts: Vec<String> = Vec::new();
    if th == 1 {
        parts.push("mil".to_string());
    } else if th > 1 {
        parts.push(format!("{} mil", below_1000(th, fem, true)));
    }
    if rest > 0 {
        parts.push(below_1000(rest, fem, apoc));
    }
    parts.join(" ")
}

/// The cardinal of `n` (`None` above 10^18 - 1). `fem`: feminine (una, doscientas); `apoc`: `uno` is
/// written `un` (before a masculine noun), `una` stays.
pub(crate) fn cardinal(n: u64, fem: bool, apoc: bool) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n == 0 {
        return Some("cero".to_string());
    }
    let hi = n / 1_000_000_000_000;
    let mid = (n / 1_000_000) % 1_000_000;
    let lo = n % 1_000_000;
    let mut parts: Vec<String> = Vec::new();
    if hi == 1 {
        parts.push("un billón".to_string());
    } else if hi > 1 {
        parts.push(format!("{} billones", below_million(hi, false, true)));
    }
    if mid == 1 {
        parts.push("un millón".to_string());
    } else if mid > 1 {
        parts.push(format!("{} millones", below_million(mid, false, true)));
    }
    if lo > 0 {
        parts.push(below_million(lo, fem, apoc));
    }
    Some(parts.join(" "))
}

/// The ordinal words 1..=100 (`None` above). `fem`: -a; `apoc`: primer, tercer (masculine before a noun).
pub(crate) fn ordinal(n: u64, fem: bool, apoc: bool) -> Option<String> {
    let base = if (1..=19).contains(&n) {
        ORD_1_19[n as usize].to_string()
    } else if (20..=99).contains(&n) {
        let t = (n / 10) as usize;
        let u = (n % 10) as usize;
        if u == 0 {
            ORD_TENS[t].to_string()
        } else {
            format!("{} {}", ORD_TENS[t], ORD_1_19[u])
        }
    } else if n == 100 {
        "centésimo".to_string()
    } else {
        return None;
    };
    if fem {
        let words: Vec<String> = base
            .split(' ')
            .map(|w| {
                let mut s = w.to_string();
                if s.ends_with('o') {
                    s.pop();
                    s.push('a');
                }
                s
            })
            .collect();
        return Some(words.join(" "));
    }
    if apoc && (base.ends_with("primero") || base.ends_with("tercero")) {
        let mut s = base;
        s.pop();
        return Some(s);
    }
    Some(base)
}

/// The digits of a string one by one (`cero uno dos`); other characters are skipped.
pub(crate) fn digits_words(s: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in s.chars() {
        if c.is_ascii_digit() {
            parts.push(ONES[(c as u8 - b'0') as usize]);
        }
    }
    parts.join(" ")
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// Is `s` a well-formed thousands grouping (1 to 3 digits, then groups of exactly 3) separated by `sep`?
fn grouped_thousands(s: &str, sep: char) -> bool {
    let mut first = true;
    for part in s.split(sep) {
        if !all_digits(part) {
            return false;
        }
        if first {
            if part.len() > 3 {
                return false;
            }
            first = false;
        } else if part.len() != 3 {
            return false;
        }
    }
    true
}

/// A written number as (integer digits, fractional digits). Spanish writes `1.234,56`; the English
/// `1,234.56` is accepted when both marks occur; one lone point followed by 3 digits (`1.000`) is a
/// thousands point, any other lone point (`3.5`) a decimal point; a lone comma is a decimal comma.
pub(crate) fn parse_amount(s: &str) -> Option<(String, Option<String>)> {
    if s.is_empty() || s.len() > 80 {
        return None;
    }
    let ch: Vec<char> = s.chars().collect();
    if !ch[0].is_ascii_digit() || !ch[ch.len() - 1].is_ascii_digit() {
        return None;
    }
    if !ch.iter().all(|c| c.is_ascii_digit() || *c == '.' || *c == ',') {
        return None;
    }
    for w in ch.windows(2) {
        if !w[0].is_ascii_digit() && !w[1].is_ascii_digit() {
            return None;
        }
    }
    let dots = ch.iter().filter(|c| **c == '.').count();
    let commas = ch.iter().filter(|c| **c == ',').count();
    if dots == 0 && commas == 0 {
        return Some((s.to_string(), None));
    }
    // which mark is the decimal one (None: none of them)
    let decimal: Option<char> = if dots > 0 && commas > 0 {
        let last = ch.iter().rposition(|c| *c == '.' || *c == ',')?;
        Some(ch[last])
    } else if commas > 0 {
        if commas == 1 {
            Some(',')
        } else {
            None
        }
    } else if dots == 1 {
        let p = ch.iter().position(|c| *c == '.')?;
        let before = p;
        let after = ch.len() - p - 1;
        if after == 3 && (1..=3).contains(&before) && ch[0] != '0' {
            None
        } else {
            Some('.')
        }
    } else {
        None
    };
    match decimal {
        None => {
            let sep = if dots > 0 { '.' } else { ',' };
            if !grouped_thousands(s, sep) {
                return None;
            }
            Some((s.replace(sep, ""), None))
        }
        Some(d) => {
            let p = ch.iter().rposition(|c| *c == d)?;
            let int_part: String = ch[..p].iter().collect();
            let frac_part: String = ch[p + 1..].iter().collect();
            if !all_digits(&frac_part) {
                return None;
            }
            let other = if d == '.' { ',' } else { '.' };
            if int_part.contains(d) {
                return None;
            }
            let int_digits = if int_part.contains(other) {
                if !grouped_thousands(&int_part, other) {
                    return None;
                }
                int_part.replace(other, "")
            } else {
                int_part
            };
            if !all_digits(&int_digits) {
                return None;
            }
            Some((int_digits, Some(frac_part)))
        }
    }
}

fn int_value(d: &str) -> Option<u64> {
    let t = d.trim_start_matches('0');
    if t.is_empty() {
        return Some(0);
    }
    if t.len() > 18 {
        return None;
    }
    t.parse::<u64>().ok()
}

fn frac_words(f: &str) -> String {
    let zeros = f.chars().take_while(|c| *c == '0').count();
    let rest = &f[zeros..];
    let mut parts: Vec<String> = Vec::new();
    for _ in 0..zeros {
        parts.push("cero".to_string());
    }
    if !rest.is_empty() {
        if rest.len() <= 3 {
            let v = rest.parse::<u64>().unwrap_or(0);
            parts.push(cardinal(v, false, false).unwrap_or_default());
        } else {
            parts.push(digits_words(rest));
        }
    }
    parts.join(" ")
}

/// A written number in words (`None` when it is not a well-formed number or it is too large).
pub(crate) fn number_words(s: &str, fem: bool, apoc: bool) -> Option<String> {
    let (int_s, frac) = parse_amount(s)?;
    let n = int_value(&int_s)?;
    match frac {
        None => cardinal(n, fem, apoc),
        Some(f) => {
            let head = cardinal(n, false, false)?;
            Some(format!("{} coma {}", head, frac_words(&f)))
        }
    }
}

/// The value of a whole written number (no fraction), `None` otherwise.
pub(crate) fn whole_value(s: &str) -> Option<u64> {
    match parse_amount(s)? {
        (i, None) => int_value(&i),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cur {
    Euro,
    Dollar,
    Pound,
}

/// (singular, plural, feminine, minor singular, minor plural)
fn cur_names(c: Cur) -> (&'static str, &'static str, bool, &'static str, &'static str) {
    match c {
        Cur::Euro => ("euro", "euros", false, "céntimo", "céntimos"),
        Cur::Dollar => ("dólar", "dólares", false, "centavo", "centavos"),
        Cur::Pound => ("libra", "libras", true, "penique", "peniques"),
    }
}

/// An amount of money in words: `1,50` and `Cur::Euro` give `un euro con cincuenta céntimos`.
pub(crate) fn currency_words(amount: &str, cur: Cur) -> Option<String> {
    let (int_s, frac) = parse_amount(amount)?;
    let n = int_value(&int_s)?;
    let (one, many, fem, minor_one, minor_many) = cur_names(cur);
    let cents: u64 = match &frac {
        None => 0,
        Some(f) => {
            if f.len() > 2 {
                return None;
            }
            let padded = if f.len() == 1 { format!("{}0", f) } else { f.clone() };
            padded.parse::<u64>().ok()?
        }
    };
    let mut out = String::new();
    if n > 0 || cents == 0 {
        let w = cardinal(n, fem, true)?;
        let name = if n == 1 { one } else { many };
        if n >= 1_000_000 && n % 1_000_000 == 0 {
            out.push_str(&format!("{} de {}", w, name));
        } else {
            out.push_str(&format!("{} {}", w, name));
        }
    }
    if cents > 0 {
        let w = cardinal(cents, false, true)?;
        let name = if cents == 1 { minor_one } else { minor_many };
        if !out.is_empty() {
            out.push_str(" con ");
        }
        out.push_str(&format!("{} {}", w, name));
    }
    Some(out)
}

fn full_year(y: u64) -> u64 {
    if y < 100 {
        if y <= 50 {
            2000 + y
        } else {
            1900 + y
        }
    } else {
        y
    }
}

/// `31/12/2026` as words (day, month, year; `None` for an impossible date).
pub(crate) fn date_words(d: u64, m: u64, y: u64) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    let yy = full_year(y);
    if yy == 0 {
        return None;
    }
    let dw = cardinal(d, false, false)?;
    let yw = cardinal(yy, false, false)?;
    Some(format!("{} de {} de {}", dw, MONTHS[(m - 1) as usize], yw))
}

/// A time of day: `10:30` is `diez y treinta` (`diez y media` up to 12 h), `10:00` is `diez en punto`.
pub(crate) fn time_words(h: u64, m: u64, s: Option<u64>) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    if let Some(sec) = s {
        if sec > 59 {
            return None;
        }
    }
    let hw = cardinal(h, true, false)?;
    let mut out = if m == 0 {
        format!("{} en punto", hw)
    } else if m == 15 && (1..=12).contains(&h) {
        format!("{} y cuarto", hw)
    } else if m == 30 && (1..=12).contains(&h) {
        format!("{} y media", hw)
    } else {
        format!("{} y {}", hw, cardinal(m, false, false)?)
    };
    if let Some(sec) = s {
        let sw = cardinal(sec, false, true)?;
        let name = if sec == 1 { "segundo" } else { "segundos" };
        out.push_str(&format!(" con {} {}", sw, name));
    }
    Some(out)
}
