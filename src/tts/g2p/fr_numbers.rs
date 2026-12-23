//! Numbers, ordinals, dates, times and money as French words.
//! Hand-written from the grammar of the language (no dictionary, no external data).
//!
//! Choices (a native speaker should read them):
//! - the compounds are written with SPACES, not hyphens ("quatre vingt dix sept"), so that each
//!   word is one unit for the rules;
//! - "vingt" inside 21..29 is written "vint" ("vint deux"): the t is pronounced there, the rules
//!   read "vint" as /vɛ̃t/; alone ("vingt") and in "quatre vingt" the t is silent;
//! - 70..79 are "soixante dix" ..., 90..99 "quatre vingt dix" ... (the France standard);
//! - "et un" in 21, 31, 41, 51, 61 and "et onze" in 71; no "et" in 81 and 91;
//! - "quatre vingts" and "cents" take the s only when nothing follows them or a "million" /
//!   "milliard" follows; before "mille" they do not.

use super::fr_lex::plant;

const UNITS: [&str; 20] = [
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
    "dix sept", "dix huit", "dix neuf",
];
const TENS: [&str; 7] = ["", "", "vingt", "trente", "quarante", "cinquante", "soixante"];
const MONTHS: [&str; 12] = [
    "janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre",
];

/// The biggest number read as a cardinal (999 999 999 999).
pub const MAX_CARDINAL: u64 = 999_999_999_999;

/// 0..=99. `s`: "quatre vingts" takes its s.
fn below_100(n: u64, s: bool) -> String {
    if n < 20 {
        return UNITS[n as usize].to_string();
    }
    if n < 70 {
        let t = (n / 10) as usize;
        let u = n % 10;
        if u == 0 {
            return TENS[t].to_string();
        }
        // the t of "vingt" is heard in 21..29: written "vint"
        let head = if t == 2 && !plant(14) { "vint" } else { TENS[t] };
        if u == 1 && !plant(13) {
            return format!("{} et un", head);
        }
        return format!("{} {}", head, UNITS[u as usize]);
    }
    if n < 80 {
        if n == 71 {
            return "soixante et onze".to_string();
        }
        return format!("soixante {}", UNITS[(n - 60) as usize]);
    }
    if n == 80 {
        return if s && !plant(11) { "quatre vingts".to_string() } else { "quatre vingt".to_string() };
    }
    format!("quatre vingt {}", UNITS[(n - 80) as usize])
}

/// 1..=999
fn below_1000(n: u64, s: bool) -> String {
    if n < 100 {
        return below_100(n, s);
    }
    let h = n / 100;
    let r = n % 100;
    let mut head = if h == 1 { "cent".to_string() } else { format!("{} cent", UNITS[h as usize]) };
    if r == 0 {
        if s && h > 1 {
            head.push('s');
        }
        return head;
    }
    format!("{} {}", head, below_100(r, s))
}

fn build(n: u64, fem: bool) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n == 0 {
        return Some("zéro".to_string());
    }
    let g3 = (n / 1_000_000_000) % 1000;
    let g2 = (n / 1_000_000) % 1000;
    let g1 = (n / 1000) % 1000;
    let g0 = n % 1000;
    let mut parts: Vec<String> = Vec::new();
    if g3 > 0 {
        parts.push(format!("{} {}", below_1000(g3, true), if g3 == 1 { "milliard" } else { "milliards" }));
    }
    if g2 > 0 {
        parts.push(format!("{} {}", below_1000(g2, true), if g2 == 1 { "million" } else { "millions" }));
    }
    if g1 > 0 {
        if g1 == 1 {
            parts.push("mille".to_string());
        } else {
            parts.push(format!("{} mille", below_1000(g1, false)));
        }
    }
    if g0 > 0 {
        let mut last = below_1000(g0, true);
        if fem && g0 % 10 == 1 {
            // the final "un" of the number becomes "une"
            if let Some(head) = last.strip_suffix(" un") {
                last = format!("{} une", head);
            } else if last == "un" {
                last = "une".to_string();
            }
        }
        parts.push(last);
    }
    Some(parts.join(" "))
}

/// The number in words (masculine). `None` above `MAX_CARDINAL`.
pub fn cardinal(n: u64) -> Option<String> {
    build(n, false)
}

/// Like `cardinal` with the final "un" made "une" ("vint et une", "une").
pub fn cardinal_fem(n: u64) -> Option<String> {
    build(n, true)
}

/// A string of digits read one by one ("zéro cinq").
pub fn digits_words(s: &str) -> String {
    let mut v: Vec<&str> = Vec::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            v.push(UNITS[d as usize]);
        }
    }
    v.join(" ")
}

/// The ordinal in words: "premier", "deuxième", "vint et unième", "centième". `fem` only changes
/// "premier" into "première". `None` for 0 and above `MAX_CARDINAL`.
pub fn ordinal(n: u64, fem: bool) -> Option<String> {
    if n == 0 || n > MAX_CARDINAL {
        return None;
    }
    if n == 1 {
        return Some(if fem { "première".to_string() } else { "premier".to_string() });
    }
    let mut s = build(n, false)?;
    // "deux cents millions" is "deux cent millionième"
    if s.ends_with("ions") || s.ends_with("ards") {
        s.pop();
    }
    if s.ends_with('e') {
        s.pop();
    } else if s.ends_with("cinq") {
        if !plant(15) {
            s.push('u');
        }
    } else if s.ends_with("neuf") {
        s.pop();
        s.push('v');
    } else if s.ends_with("vingts") || s.ends_with("cents") {
        s.pop();
    }
    s.push_str("ième");
    Some(s)
}

/// The value of a Roman numeral (I V X L C M, upper case), 1..=3999; `None` for anything else.
pub fn roman_value(s: &str) -> Option<u64> {
    if s.is_empty() || s.len() > 15 {
        return None;
    }
    let mut vals: Vec<u64> = Vec::new();
    for c in s.chars() {
        vals.push(match c {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'M' => 1000,
            _ => return None,
        });
    }
    roman_signed(&vals)
}

fn roman_signed(vals: &[u64]) -> Option<u64> {
    let mut total: i64 = 0;
    for i in 0..vals.len() {
        let v = vals[i] as i64;
        if i + 1 < vals.len() && vals[i] < vals[i + 1] {
            total -= v;
        } else {
            total += v;
        }
    }
    if (1..=3999).contains(&total) {
        Some(total as u64)
    } else {
        None
    }
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// The integer part with optional thousands dots ("1.234.567") as a number; `None` if it is not that.
fn int_value(s: &str) -> Option<u64> {
    if all_digits(s) {
        if s.len() > 12 {
            return None;
        }
        return s.parse::<u64>().ok();
    }
    let mut it = s.split('.');
    let first = it.next()?;
    if first.is_empty() || first.len() > 3 || !all_digits(first) {
        return None;
    }
    let mut digits = String::from(first);
    let mut n = 0;
    for g in it {
        if g.len() != 3 || !all_digits(g) {
            return None;
        }
        digits.push_str(g);
        n += 1;
    }
    if n == 0 || digits.len() > 12 {
        return None;
    }
    digits.parse::<u64>().ok()
}

/// The fractional digits: one or two digits without a leading zero are read as a number ("5" is
/// "cinq", "25" is "vint cinq"), anything else digit by digit.
fn fraction_words(frac: &str) -> String {
    if frac.len() <= 2 && !frac.starts_with('0') {
        if let Ok(n) = frac.parse::<u64>() {
            if let Some(w) = cardinal(n) {
                return w;
            }
        }
    }
    digits_words(frac)
}

/// Splits "3,5" / "3.14" / "1.234,56" into (integer text, optional fraction digits).
fn split_decimal(s: &str) -> Option<(String, Option<String>)> {
    if let Some((a, b)) = s.split_once(',') {
        if !all_digits(b) || b.contains(',') || a.contains(',') {
            return None;
        }
        return Some((a.to_string(), Some(b.to_string())));
    }
    if s.matches('.').count() == 1 {
        if let Some((a, b)) = s.split_once('.') {
            // "1.234" is a thousands group (3 digits after the dot, 1 to 3 before); anything else is a decimal point
            let thousands = b.len() == 3 && !a.is_empty() && a.len() <= 3 && all_digits(a) && all_digits(b);
            if !thousands && all_digits(a) && all_digits(b) {
                return Some((a.to_string(), Some(b.to_string())));
            }
        }
    }
    Some((s.to_string(), None))
}

/// "1234", "1.234", "3,5", "1.234,56", "007" as words. `None` when the text is not a number.
pub fn number_words(s: &str) -> Option<String> {
    let (int_s, frac) = split_decimal(s)?;
    let int_words = if all_digits(&int_s) && int_s.len() > 1 && int_s.starts_with('0') {
        digits_words(&int_s)
    } else if all_digits(&int_s) && int_s.len() > 12 {
        digits_words(&int_s)
    } else {
        cardinal(int_value(&int_s)?)?
    };
    Some(match frac {
        Some(f) => format!("{} virgule {}", int_words, fraction_words(&f)),
        None => int_words,
    })
}

/// How a currency is said.
pub struct Currency {
    pub one: &'static str,
    pub many: &'static str,
    pub cent_one: &'static str,
    pub cent_many: &'static str,
    /// "de" or "d'" before the name after a round number of millions ("deux millions d'euros")
    pub of: &'static str,
}

pub const EURO: Currency = Currency { one: "euro", many: "euros", cent_one: "centime", cent_many: "centimes", of: "d'" };
pub const DOLLAR: Currency = Currency { one: "dollar", many: "dollars", cent_one: "cent", cent_many: "cents", of: "de " };
pub const POUND: Currency = Currency { one: "livre", many: "livres", cent_one: "penny", cent_many: "pence", of: "de " };
pub const REAL: Currency = Currency { one: "real", many: "reais", cent_one: "centavo", cent_many: "centavos", of: "de " };

/// "12,50" -> "douze euros cinquante". `None` when the text is not an amount.
pub fn currency_words(s: &str, cur: &Currency) -> Option<String> {
    let (int_s, frac) = split_decimal(s)?;
    let major: u64 = if all_digits(&int_s) && int_s.len() <= 12 { int_s.parse::<u64>().ok()? } else { int_value(&int_s)? };
    let cents: u64 = match frac {
        None => 0,
        Some(f) => {
            if !all_digits(&f) || f.len() > 2 {
                return None;
            }
            let v = f.parse::<u64>().ok()?;
            if f.len() == 1 {
                v * 10
            } else {
                v
            }
        }
    };
    let name = if major >= 2 { cur.many } else { cur.one };
    let r = if major > 0 && major % 1_000_000 == 0 {
        format!("{} {}{}", cardinal(major)?, cur.of, cur.many).replace("  ", " ")
    } else {
        format!("{} {}", cardinal(major)?, name)
    };
    let c = format!("{} {}", cardinal(cents)?, if cents >= 2 { cur.cent_many } else { cur.cent_one });
    Some(match (major, cents) {
        (0, 0) => format!("zéro {}", cur.one),
        (0, _) => c,
        (_, 0) => r,
        _ => format!("{} {}", r, cardinal(cents)?),
    })
}

/// 10h30 -> "dix heures trente"; "une heure"; "zéro heure".
pub fn time_words(h: u64, m: u64) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    let hours = format!("{} {}", cardinal_fem(h)?, if h < 2 { "heure" } else { "heures" });
    if m == 0 {
        return Some(hours);
    }
    Some(format!("{} {}", hours, cardinal(m)?))
}

/// 31/12/2026 -> "trente et un décembre deux mille vint six"; the first of a month is "premier".
/// A two-digit year up to 50 is read as 20yy, above 50 as 19yy. `None` for an impossible date.
pub fn date_words(d: u64, m: u64, y: u64) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) || y > 9999 {
        return None;
    }
    let year = if y < 100 {
        if y <= 50 {
            2000 + y
        } else {
            1900 + y
        }
    } else {
        y
    };
    let day = if d == 1 && !plant(12) { "premier".to_string() } else { cardinal(d)? };
    Some(format!("{} {} {}", day, MONTHS[(m - 1) as usize], cardinal(year)?))
}
