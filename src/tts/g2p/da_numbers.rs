//! Numbers, ordinals, dates, times and money as Danish words.
//! Hand-written from the grammar of the language (no dictionary, no external data).
//!
//! Conventions (a native speaker must read them):
//! - the units come BEFORE the tens ("enogtyve", "femoghalvfems"); the tens 50 to 90 are the
//!   vigesimal "halvtreds" (2.5 x 20), "treds", "halvfjerds", "firs", "halvfems";
//! - "og" stands before the last element of a number that has more than one ("hundrede og en",
//!   "et tusind og fem", "et tusind to hundrede og fireogtredive", "to tusind og seksogtyve");
//! - 100 is "hundrede", 1000 alone is "tusind", inside a longer number "et tusind"; "en million",
//!   "to millioner", "en milliard", "en billion" (10^12);
//! - the fraction after the decimal comma is read digit by digit ("tre komma en fire");
//! - a dot is a thousands separator when the groups after it have exactly three digits.

use super::da::plant;

const UNITS: [&str; 20] = [
    "nul", "en", "to", "tre", "fire", "fem", "seks", "syv", "otte", "ni", "ti", "elleve", "tolv", "tretten", "fjorten", "femten", "seksten", "sytten", "atten", "nitten",
];
const TENS: [&str; 10] = ["", "", "tyve", "tredive", "fyrre", "halvtreds", "treds", "halvfjerds", "firs", "halvfems"];
const TENS_ORD: [&str; 10] = [
    "", "", "tyvende", "tredivte", "fyrretyvende", "halvtredsindstyvende", "tresindstyvende", "halvfjerdsindstyvende", "firsindstyvende", "halvfemsindstyvende",
];
const ORD_SMALL: [&str; 20] = [
    "nulte", "f\u{f8}rste", "anden", "tredje", "fjerde", "femte", "sjette", "syvende", "ottende", "niende", "tiende", "ellevte", "tolvte", "trettende", "fjortende", "femtende", "sekstende", "syttende",
    "attende", "nittende",
];
const MONTHS: [&str; 12] = ["januar", "februar", "marts", "april", "maj", "juni", "juli", "august", "september", "oktober", "november", "december"];

/// The biggest number read as a cardinal (10^15 - 1).
pub const MAX_CARDINAL: u64 = 999_999_999_999_999;

/// The name of a month (1..=12).
pub fn month_name(m: u64) -> Option<&'static str> {
    if (1..=12).contains(&m) {
        Some(MONTHS[(m - 1) as usize])
    } else {
        None
    }
}

/// The number of a month name (`maj` -> 5).
pub fn month_number(name: &str) -> Option<u64> {
    MONTHS.iter().position(|m| *m == name).map(|p| p as u64 + 1)
}

/// 0..=99 as one word.
fn below_100(n: u64) -> String {
    if n < 20 {
        return UNITS[n as usize].to_string();
    }
    let t = TENS[(n / 10) as usize];
    let u = (n % 10) as usize;
    if u == 0 {
        return t.to_string();
    }
    if plant(7) {
        // planted: the tens word first, as in English
        return format!("{}{}", t, UNITS[u]);
    }
    format!("{}og{}", UNITS[u], t)
}

/// 1..=999 with the "og" inside the group ("to hundrede og fireogtredive").
fn below_1000(n: u64, lead_one: bool) -> String {
    let h = n / 100;
    let r = n % 100;
    let mut parts: Vec<String> = Vec::new();
    if h == 1 {
        parts.push(if lead_one { "et hundrede".to_string() } else { "hundrede".to_string() });
    } else if h > 1 {
        parts.push(format!("{} hundrede", UNITS[h as usize]));
    }
    if r > 0 {
        if h > 0 {
            parts.push("og".to_string());
        }
        parts.push(below_100(r));
    }
    parts.join(" ")
}

/// Does a group text end in a single element (no "og" inside)?
fn single_element(group: &str) -> bool {
    !group.contains(" og ")
}

/// A cardinal number up to 10^15 - 1 (`None` above).
pub fn cardinal(n: u64) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n < 100 {
        return Some(below_100(n));
    }
    if n < 1000 {
        return Some(below_1000(n, false));
    }
    if n == 1000 {
        return Some("tusind".to_string());
    }
    // the scales, biggest first: (value, singular, plural, uses "et" for one)
    const SCALES: [(u64, &str, &str, bool); 4] =
        [(1_000_000_000_000, "billion", "billioner", false), (1_000_000_000, "milliard", "milliarder", false), (1_000_000, "million", "millioner", false), (1000, "tusind", "tusind", true)];
    let mut rest = n;
    let mut elements: Vec<String> = Vec::new();
    for (value, sing, plur, neuter) in SCALES.iter() {
        let q = rest / value;
        rest %= value;
        if q == 0 {
            continue;
        }
        if q == 1 {
            elements.push(format!("{} {}", if *neuter { "et" } else { "en" }, sing));
        } else {
            let group = below_1000(q, false);
            let group = if *neuter { with_gender(&group, true) } else { group };
            elements.push(format!("{} {}", group, plur));
        }
    }
    if rest > 0 {
        let tail = below_1000(rest, true);
        let top_og = single_element(&tail);
        if top_og && !plant(8) {
            elements.push("og".to_string());
        }
        elements.push(tail);
    }
    Some(elements.join(" "))
}

/// The cardinal with "et" instead of a last "en" (before a neuter noun: "et hus").
pub fn cardinal_neuter(n: u64) -> Option<String> {
    let w = cardinal(n)?;
    if n % 100 == 1 {
        return Some(with_gender(&w, true));
    }
    Some(w)
}

/// "en" as the last word becomes "et" when `neuter` is set.
pub fn with_gender(words: &str, neuter: bool) -> String {
    if !neuter {
        return words.to_string();
    }
    if words == "en" {
        return "et".to_string();
    }
    if let Some(head) = words.strip_suffix(" en") {
        return format!("{} et", head);
    }
    words.to_string()
}

/// The digits one by one ("en to tre"); other characters are skipped.
pub fn digits_words(s: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            out.push(UNITS[d as usize]);
        }
    }
    out.join(" ")
}

/// The ordinal of 1..=999 999 999 999 999 ("f\u{f8}rste", "enogtyvende", "hundrede og femogtyvende").
pub fn ordinal(n: u64) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n < 20 {
        return Some(ORD_SMALL[n as usize].to_string());
    }
    let low = n % 100;
    if n < 100 {
        let t = (n / 10) as usize;
        if low % 10 == 0 {
            return Some(TENS_ORD[t].to_string());
        }
        return Some(format!("{}og{}", UNITS[(n % 10) as usize], TENS_ORD[t]));
    }
    if low != 0 {
        let head = cardinal(n - low)?;
        return Some(format!("{} og {}", head, ordinal(low)?));
    }
    // a round number: the cardinal with its last word turned into the ordinal
    let c = cardinal(n)?;
    let (head, last) = match c.rsplit_once(' ') {
        Some((h, l)) => (format!("{} ", h), l.to_string()),
        None => (String::new(), c.clone()),
    };
    let ord_last = match last.as_str() {
        "tusind" => "tusinde",
        "million" | "millioner" => "millionte",
        "milliard" | "milliarder" => "milliardte",
        "billion" | "billioner" => "billionte",
        _ => "hundrede",
    };
    Some(format!("{}{}", head, ord_last))
}

/// A number written with digits (`1.234,5`, `3.14`, `0,05`) as words; `None` when the text has no
/// sensible reading (the caller reads it digit by digit).
pub fn number_words(s: &str) -> Option<String> {
    let (int_part, frac) = split_decimal(s)?;
    let whole: u64 = int_part.parse().ok()?;
    if int_part.len() > 15 {
        return None;
    }
    let head = if int_part.len() > 1 && int_part.starts_with('0') { digits_words(&int_part) } else { cardinal(whole)? };
    match frac {
        None => Some(head),
        Some(f) => Some(format!("{} komma {}", head, digits_words(&f))),
    }
}

/// (the integer digits without separators, the fraction digits) of a number written with digits.
fn split_decimal(s: &str) -> Option<(String, Option<String>)> {
    if s.is_empty() || !s.chars().next().map_or(false, |c| c.is_ascii_digit()) || !s.chars().last().map_or(false, |c| c.is_ascii_digit()) {
        return None;
    }
    if let Some((a, b)) = s.split_once(',') {
        if b.is_empty() || !b.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let int = strip_groups(a)?;
        return Some((int, Some(b.to_string())));
    }
    if s.contains('.') {
        if let Some(int) = strip_groups(s) {
            return Some((int, None));
        }
        if let Some((a, b)) = s.split_once('.') {
            if !b.contains('.') && !a.is_empty() && a.chars().all(|c| c.is_ascii_digit()) && !b.is_empty() && b.chars().all(|c| c.is_ascii_digit()) {
                return Some((a.to_string(), Some(b.to_string())));
            }
        }
        return None;
    }
    if !s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((s.to_string(), None))
}

/// The digits of `1.234.567` (groups of three after the first); a plain digit string is accepted.
fn strip_groups(s: &str) -> Option<String> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() == 1 {
        return if !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()) { Some(s.to_string()) } else { None };
    }
    if parts[0].is_empty() || parts[0].len() > 3 || !parts[0].chars().all(|c| c.is_ascii_digit()) || parts[0].starts_with('0') {
        return None;
    }
    let mut out = parts[0].to_string();
    for p in &parts[1..] {
        if p.len() != 3 || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        out.push_str(p);
    }
    Some(out)
}

/// The whole value of an integer written with digits (and thousands dots), `None` for a fraction.
pub fn whole_value(s: &str) -> Option<u64> {
    match split_decimal(s)? {
        (int, None) => int.parse().ok(),
        _ => None,
    }
}

/// (singular, plural, minor singular, minor plural, neuter) of a currency.
pub type Currency = (&'static str, &'static str, &'static str, &'static str, bool);

/// An amount with its currency: "tolv kroner og halvtreds \u{f8}re"; "en krone".
pub fn currency_words(amount: &str, cur: Currency) -> Option<String> {
    let (int_part, frac) = split_decimal(amount)?;
    let whole: u64 = int_part.parse().ok()?;
    if int_part.len() > 15 {
        return None;
    }
    let (s1, p1, s2, p2, neuter) = cur;
    let mut out = String::new();
    let mut minor: u64 = 0;
    if let Some(f) = &frac {
        let mut digits: String = f.chars().take(2).collect();
        while digits.len() < 2 {
            digits.push('0');
        }
        minor = digits.parse().unwrap_or(0);
    }
    if whole > 0 || minor == 0 {
        let w = if neuter { cardinal_neuter(whole)? } else { cardinal(whole)? };
        out.push_str(&w);
        out.push(' ');
        out.push_str(if whole == 1 { s1 } else { p1 });
    }
    if minor > 0 {
        if !out.is_empty() {
            out.push_str(" og ");
        }
        out.push_str(&cardinal(minor)?);
        out.push(' ');
        out.push_str(if minor == 1 { s2 } else { p2 });
    }
    Some(out)
}

/// The time of day: "ti tredive", "fjorten", "et nul fem" (the caller adds "klokken").
pub fn time_words(h: u64, m: u64) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    let hw = if h == 1 { "et".to_string() } else { cardinal(h)? };
    if m == 0 {
        return Some(hw);
    }
    let mw = if m < 10 { format!("nul {}", UNITS[m as usize]) } else { cardinal(m)? };
    Some(format!("{} {}", hw, mw))
}

/// A year read the way it is said: 1100 to 1999 as hundreds ("nitten hundrede og nioghalvfems"),
/// the others as a cardinal ("to tusind og seksogtyve").
pub fn year_words(y: u64) -> Option<String> {
    if (1100..=1999).contains(&y) {
        let h = y / 100;
        let r = y % 100;
        let mut s = format!("{} hundrede", below_100(h));
        if r > 0 {
            s.push_str(" og ");
            s.push_str(&below_100(r));
        }
        return Some(s);
    }
    cardinal(y)
}

/// A date: "enogtredivte december to tusind og seksogtyve"; a two-digit year is 20yy up to 50,
/// 19yy above.
pub fn date_words(d: u64, m: u64, y: u64) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    let y = if y < 100 { if y <= 50 { 2000 + y } else { 1900 + y } } else { y };
    let ord = if plant(9) { cardinal(d)? } else { ordinal(d)? };
    Some(format!("{} {} {}", ord, MONTHS[(m - 1) as usize], year_words(y)?))
}

/// A day and a month without a year ("fireogtyvende december").
pub fn day_month_words(d: u64, m: u64) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    Some(format!("{} {}", ordinal(d)?, MONTHS[(m - 1) as usize]))
}
