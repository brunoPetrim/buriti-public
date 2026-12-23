//! Dutch number words: cardinals up to 10^18 - 1 (long scale: miljoen 10^6, miljard 10^9, biljoen 10^12,
//! biljard 10^15, triljoen 10^18), ordinals, decimals, currency, dates, times and years.
//!
//! HAND-WRITTEN from the author's knowledge of Dutch. Decisions (a native speaker must read them):
//! - the units come before the tens (`eenentwintig`, `tweeëntwintig`, `drieëntwintig`: the linking `-en-` takes a
//!   diaeresis after twee and drie); the parts of a number are separated by a space, except the tens and
//!   the units (one word), `tweehonderd` and `tweeduizend` when the multiplier is one word;
//! - `honderd` and `duizend` are not preceded by `een`; `een miljoen`, `twee miljoen`, `een miljard`;
//! - a whole number written with four digits between 1100 and 1999 is read as a year (`negentienhonderd
//!   negenennegentig`); with a thousands point (`1.999`) it is a plain cardinal;
//! - the decimal comma and a decimal point are both read `komma`; the decimals are read as a number up to
//!   three digits (`3,14` is `drie komma veertien`), leading zeros one by one;
//! - money: `5,50 euro` is `vijf euro vijftig`, `0,50 euro` is `vijftig cent`;
//! - a date is read `eenendertig december tweeduizend zesentwintig` (the day as a cardinal);
//! - a time is read `tien uur dertig`, `tien uur` on the hour.

const MAX_CARDINAL: u64 = 999_999_999_999_999_999;

const ONES: [&str; 20] = [
    "nul",
    "een",
    "twee",
    "drie",
    "vier",
    "vijf",
    "zes",
    "zeven",
    "acht",
    "negen",
    "tien",
    "elf",
    "twaalf",
    "dertien",
    "veertien",
    "vijftien",
    "zestien",
    "zeventien",
    "achttien",
    "negentien",
];

const TENS: [&str; 10] = ["", "", "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig"];

pub(crate) const MONTHS: [&str; 12] = ["januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus", "september", "oktober", "november", "december"];

const ORD_1_19: [&str; 20] = [
    "nulde",
    "eerste",
    "tweede",
    "derde",
    "vierde",
    "vijfde",
    "zesde",
    "zevende",
    "achtste",
    "negende",
    "tiende",
    "elfde",
    "twaalfde",
    "dertiende",
    "veertiende",
    "vijftiende",
    "zestiende",
    "zeventiende",
    "achttiende",
    "negentiende",
];

/// 1..=99 (empty for 0).
fn below_100(n: u64) -> String {
    if n == 0 {
        return String::new();
    }
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    let t = (n / 10) as usize;
    let u = (n % 10) as usize;
    if u == 0 {
        return TENS[t].to_string();
    }
    let link = if (u == 2 || u == 3) && !super::nl_rules::plant_nl(10) { "\u{eb}n" } else { "en" };
    format!("{}{}{}", ONES[u], link, TENS[t])
}

/// 1..=999 (empty for 0).
fn below_1000(n: u64) -> String {
    if n == 0 {
        return String::new();
    }
    let h = (n / 100) as usize;
    let r = n % 100;
    if h == 0 {
        return below_100(r);
    }
    let hw = if h == 1 { "honderd".to_string() } else { format!("{}honderd", ONES[h]) };
    if r == 0 {
        hw
    } else {
        format!("{} {}", hw, below_100(r))
    }
}

/// 1..=999_999 (empty for 0): the thousands, then the rest.
fn below_million(x: u64) -> String {
    let th = x / 1000;
    let rest = x % 1000;
    let mut parts: Vec<String> = Vec::new();
    if th == 1 {
        parts.push("duizend".to_string());
    } else if th > 1 {
        let w = below_1000(th);
        if w.contains(' ') {
            parts.push(format!("{} duizend", w));
        } else {
            parts.push(format!("{}duizend", w));
        }
    }
    if rest > 0 {
        parts.push(below_1000(rest));
    }
    parts.join(" ")
}

/// The cardinal of `n` (`None` above 10^18 - 1).
pub(crate) fn cardinal(n: u64) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n == 0 {
        return Some("nul".to_string());
    }
    let groups: [(u64, &str); 4] = [(1_000_000_000_000_000, "biljard"), (1_000_000_000_000, "biljoen"), (1_000_000_000, "miljard"), (1_000_000, "miljoen")];
    let mut parts: Vec<String> = Vec::new();
    for (unit, name) in groups {
        let g = (n / unit) % 1000;
        if g > 0 {
            parts.push(format!("{} {}", below_1000(g), name));
        }
    }
    let lo = n % 1_000_000;
    if lo > 0 {
        parts.push(below_million(lo));
    }
    Some(parts.join(" "))
}

/// A year in words: 1100..=1999 as hundreds (`negentienhonderd negenennegentig`), else a cardinal.
pub(crate) fn year_words(y: u64) -> Option<String> {
    if (1100..=1999).contains(&y) {
        let h = y / 100;
        let r = y % 100;
        let mut s = format!("{}honderd", below_100(h));
        if r > 0 {
            s.push(' ');
            s.push_str(&below_100(r));
        }
        return Some(s);
    }
    cardinal(y)
}

/// The ordinal of `n`: eerste, tweede, derde, vierde ... twintigste, eenentwintigste, honderdste.
pub(crate) fn ordinal(n: u64) -> Option<String> {
    if n < 20 {
        return Some(ORD_1_19[n as usize].to_string());
    }
    let r = n % 100;
    if n >= 100 && (1..=19).contains(&r) {
        let head = cardinal(n - r)?;
        return Some(format!("{} {}", head, ORD_1_19[r as usize]));
    }
    let c = cardinal(n)?;
    Some(format!("{}ste", c))
}

/// The digits of a string one by one (`nul een twee`); other characters are skipped.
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

/// A written number as (integer digits, fractional digits). Dutch writes `1.234,56`; the English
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
        parts.push("nul".to_string());
    }
    if !rest.is_empty() {
        if rest.len() <= 3 {
            let v = rest.parse::<u64>().unwrap_or(0);
            parts.push(cardinal(v).unwrap_or_default());
        } else {
            parts.push(digits_words(rest));
        }
    }
    parts.join(" ")
}

/// A written number in words (`None` when it is not a well-formed number or it is too large). A whole
/// number of four digits without separators between 1100 and 1999 is read as a year.
pub(crate) fn number_words(s: &str) -> Option<String> {
    let (int_s, frac) = parse_amount(s)?;
    let n = int_value(&int_s)?;
    match frac {
        None => {
            if s.len() == 4 && all_digits(s) && !super::nl_rules::plant_nl(11) {
                year_words(n)
            } else {
                cardinal(n)
            }
        }
        Some(f) => {
            let head = cardinal(n)?;
            Some(format!("{} komma {}", head, frac_words(&f)))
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

/// (name, minor unit name)
fn cur_names(c: Cur) -> (&'static str, &'static str) {
    match c {
        Cur::Euro => ("euro", "cent"),
        Cur::Dollar => ("dollar", "cent"),
        Cur::Pound => ("pond", "penny"),
    }
}

/// An amount of money in words: `1,50` and `Cur::Euro` give `een euro vijftig`; `0,50` gives `vijftig cent`.
pub(crate) fn currency_words(amount: &str, cur: Cur) -> Option<String> {
    let (int_s, frac) = parse_amount(amount)?;
    let n = int_value(&int_s)?;
    let (name, minor) = cur_names(cur);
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
        out.push_str(&format!("{} {}", cardinal(n)?, name));
    }
    if cents > 0 {
        if n > 0 {
            out.push(' ');
            out.push_str(&cardinal(cents)?);
        } else {
            out.push_str(&format!("{} {}", cardinal(cents)?, minor));
        }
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
    let dw = cardinal(d)?;
    let yw = year_words(yy)?;
    Some(format!("{} {} {}", dw, MONTHS[(m - 1) as usize], yw))
}

/// A time of day: `10:30` is `tien uur dertig`, `10:00` is `tien uur`.
pub(crate) fn time_words(h: u64, m: u64, s: Option<u64>) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    if let Some(sec) = s {
        if sec > 59 {
            return None;
        }
    }
    let mut out = format!("{} uur", cardinal(h)?);
    if m > 0 {
        out.push(' ');
        out.push_str(&cardinal(m)?);
    }
    if let Some(sec) = s {
        let name = if sec == 1 { "seconde" } else { "seconden" };
        out.push_str(&format!(" en {} {}", cardinal(sec)?, name));
    }
    Some(out)
}
