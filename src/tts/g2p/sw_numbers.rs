//! Numbers as Swahili words: cardinals up to 10^15 - 1, ordinals, decimals (`nukta`), digit-by-digit
//! reading, times (the Swahili clock is 6 hours off the international one: 7:00 is `saa moja`) and
//! dates.
//!
//! The scheme: `moja mbili tatu nne tano sita saba nane tisa`, tens `kumi ishirini thelathini arobaini
//! hamsini sitini sabini themanini tisini`, `mia` (hundred), `elfu` (thousand), `milioni`, `bilioni`,
//! `trilioni`. The word `na` (and) stands before the LAST part of a number that has more than one
//! part (`ishirini na moja`, `mia mbili na tano`); between the thousands and the rest it stands only
//! when the rest is a single word (`elfu moja na moja`, `milioni mbili na elfu mia tano`), not before a rest that
//! has its own `na` (`elfu moja mia mbili thelathini na nne`). The agreement of 1 to 5 with the noun class is NOT implemented (the plain forms are used).
//!
//! HAND-WRITTEN: a native speaker has to read the tables below.

#![allow(dead_code)]

use super::sw_rules::plant_sw;

const ONES: [&str; 10] = ["sifuri", "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa"];
const TENS: [&str; 10] = ["", "kumi", "ishirini", "thelathini", "arobaini", "hamsini", "sitini", "sabini", "themanini", "tisini"];

/// The scales above the thousand, largest first: (value, word).
const SCALES: [(u64, &str); 4] = [(1_000_000_000_000, "trilioni"), (1_000_000_000, "bilioni"), (1_000_000, "milioni"), (1_000, "elfu")];

const MONTHS: [&str; 12] = ["januari", "februari", "machi", "aprili", "mei", "juni", "julai", "agosti", "septemba", "oktoba", "novemba", "desemba"];

/// The parts of a number from 1 to 999: `mia X`, the tens word, the ones word.
fn below_1000_parts(n: u64) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let h = (n / 100) as usize;
    let r = n % 100;
    let t = (r / 10) as usize;
    let u = (r % 10) as usize;
    if h > 0 {
        out.push(format!("mia {}", ONES[h]));
    }
    if t > 0 {
        out.push(TENS[t].to_string());
    }
    if u > 0 {
        out.push(ONES[u].to_string());
    }
    out
}

/// The parts joined by a space, with `na` before the last one when there is more than one part.
fn join_na(parts: &[String]) -> String {
    let n = parts.len();
    let mut s = String::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            s.push(' ');
            if i == n - 1 && !plant_sw(12) {
                s.push_str("na ");
            }
        }
        s.push_str(p);
    }
    s
}

/// A number from 1 to 999 as words.
fn below_1000(n: u64) -> String {
    join_na(&below_1000_parts(n))
}

/// The cardinal of `n` (0 is `sifuri`); `None` from 10^15 up.
pub(crate) fn cardinal(n: u64) -> Option<String> {
    if n >= 1_000_000_000_000_000 {
        return None;
    }
    if n == 0 {
        return Some(ONES[0].to_string());
    }
    // the groups (a scale word and its number, then the rest): `na` stands before the LAST group when
    // that group is a single word (elfu moja na moja, milioni mbili na elfu mia tano) and not when it
    // has its own `na` (elfu moja mia mbili thelathini na nne)
    let mut groups: Vec<(String, usize)> = Vec::new();
    for (scale, name) in SCALES.iter() {
        let q = (n / scale) % 1000;
        if q > 0 {
            let parts = below_1000_parts(q);
            groups.push((format!("{} {}", name, join_na(&parts)), parts.len()));
        }
    }
    let r = n % 1000;
    if r > 0 {
        let parts = below_1000_parts(r);
        groups.push((join_na(&parts), parts.len()));
    }
    let g = groups.len();
    let mut s = String::new();
    for (i, (text, atoms)) in groups.iter().enumerate() {
        if i > 0 {
            s.push(' ');
            if i == g - 1 && *atoms == 1 && !plant_sw(12) {
                s.push_str("na ");
            }
        }
        s.push_str(text);
    }
    Some(s)
}

/// The ordinal without the agreement prefix (`wa`, `ya`...): `kwanza`, `pili`, then the cardinal.
pub(crate) fn ordinal(n: u64) -> Option<String> {
    match n {
        1 => Some("kwanza".to_string()),
        2 => Some("pili".to_string()),
        _ => cardinal(n),
    }
}

/// Every digit of the text as its word, separated by spaces (other characters are skipped).
pub(crate) fn digits_words(s: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            out.push(ONES[d as usize]);
        }
    }
    out.join(" ")
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// The integer and the fraction of a written number. Point and comma are both thousands separators
/// (`1,234` `1.234` `1.234.567` `1,234,567.89`) or the decimal mark (`3,5` `3.5`): a separator that
/// is followed by exactly three digits, with one to three digits before it that do not start with
/// `0`, is a thousands separator when it is the only kind; when both kinds appear, the last one is
/// the decimal mark. `None` for anything else (`1..2`, `12,34.56,7`).
pub(crate) fn parse_number(s: &str) -> Option<(String, Option<String>)> {
    let ch: Vec<char> = s.chars().collect();
    if ch.is_empty() || !ch[0].is_ascii_digit() || !ch[ch.len() - 1].is_ascii_digit() {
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
    // thousands: the groups after the first are exactly three digits and the first has 1 to 3 and no leading zero
    let thousands = |parts: &[&str]| -> bool {
        if parts.len() < 2 {
            return false;
        }
        let first = parts[0];
        if first.is_empty() || first.len() > 3 || first.starts_with('0') {
            return false;
        }
        parts[1..].iter().all(|p| p.len() == 3 && all_digits(p))
    };
    if dots > 0 && commas > 0 {
        // the last separator is the decimal mark, the other kind is the thousands separator
        let last_sep = ch.iter().rev().find(|c| **c == '.' || **c == ',').copied().unwrap_or('.');
        let other = if last_sep == '.' { ',' } else { '.' };
        let same_count = if last_sep == '.' { dots } else { commas };
        if same_count != 1 {
            return None;
        }
        let pos = s.rfind(last_sep)?;
        let (int_part, frac) = (&s[..pos], &s[pos + 1..]);
        if frac.is_empty() || !all_digits(frac) {
            return None;
        }
        let parts: Vec<&str> = int_part.split(other).collect();
        if !thousands(&parts) {
            return None;
        }
        return Some((parts.concat(), Some(frac.to_string())));
    }
    let sep = if dots > 0 { '.' } else { ',' };
    let parts: Vec<&str> = s.split(sep).collect();
    if parts.len() == 2 {
        if thousands(&parts) && !plant_sw(13) {
            return Some((parts.concat(), None));
        }
        if all_digits(parts[0]) && all_digits(parts[1]) {
            return Some((parts[0].to_string(), Some(parts[1].to_string())));
        }
        return None;
    }
    if thousands(&parts) {
        return Some((parts.concat(), None));
    }
    None
}

/// A written number as words: the integer as a cardinal (digit by digit when it has a leading zero
/// and more than one digit, or 15 digits or more), the fraction digit by digit after `nukta`.
pub(crate) fn number_words(s: &str) -> Option<String> {
    let (int, frac) = parse_number(s)?;
    let mut out = if (int.len() > 1 && int.starts_with('0')) || int.len() > 15 {
        digits_words(&int)
    } else {
        cardinal(int.parse::<u64>().ok()?)?
    };
    if let Some(f) = frac {
        out.push_str(" nukta ");
        out.push_str(&digits_words(&f));
    }
    Some(out)
}

/// The Swahili hour (1 to 12) of an hour of the 24-hour clock: 7 is `1`, 12 is `6`, 18 is `12`.
pub(crate) fn sw_hour(h24: u64) -> u64 {
    if plant_sw(11) {
        let h = h24 % 12;
        return if h == 0 { 12 } else { h };
    }
    ((h24 % 24) + 5) % 12 + 1
}

/// A clock time as the Swahili phrase. `ampm` is `Some(true)` for pm, `Some(false)` for am. Hours
/// 0 to 24 on the 24-hour clock. `saa moja`, `saa moja na robo`, `saa moja na nusu`, `saa mbili
/// kasoro robo`, `saa moja na dakika ishirini`, `saa mbili kasoro dakika kumi`.
pub(crate) fn time_words(h: u64, m: u64, s: Option<u64>, ampm: Option<bool>) -> Option<String> {
    if m > 59 || s.map_or(false, |x| x > 59) {
        return None;
    }
    let h24 = match ampm {
        Some(pm) => {
            if h == 0 || h > 12 {
                return None;
            }
            (h % 12) + if pm { 12 } else { 0 }
        }
        None => {
            if h > 24 || (h == 24 && (m > 0 || s.map_or(false, |x| x > 0))) {
                return None;
            }
            h % 24
        }
    };
    let hw = |x: u64| cardinal(sw_hour(x)).unwrap_or_default();
    let mut out = match m {
        0 => format!("saa {}", hw(h24)),
        15 => format!("saa {} na robo", hw(h24)),
        30 => format!("saa {} na nusu", hw(h24)),
        45 => format!("saa {} kasoro robo", hw(h24 + 1)),
        1..=29 => format!("saa {} na dakika {}", hw(h24), cardinal(m)?),
        _ => format!("saa {} kasoro dakika {}", hw(h24 + 1), cardinal(60 - m)?),
    };
    if let Some(sec) = s {
        if sec > 0 {
            out.push_str(&format!(" na sekunde {}", cardinal(sec)?));
        }
    }
    Some(out)
}

/// A date: `tarehe thelathini na moja desemba elfu mbili ishirini na sita`. The first day of the
/// month is `mosi`. `None` for an impossible day or month.
pub(crate) fn date_words(d: u64, mo: u64, y: u64) -> Option<String> {
    let dm = date_day_month(d, mo)?;
    Some(format!("{} {}", dm, cardinal(y)?))
}

/// A date without the year: `tarehe kumi na tano agosti`.
pub(crate) fn date_day_month(d: u64, mo: u64) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&mo) {
        return None;
    }
    let day = if d == 1 { "mosi".to_string() } else { cardinal(d)? };
    Some(format!("tarehe {} {}", day, MONTHS[(mo - 1) as usize]))
}

/// A two-digit year: up to 50 is 20yy, above 50 is 19yy.
pub(crate) fn expand_year(y: u64, digits: usize) -> u64 {
    if digits <= 2 {
        if y <= 50 {
            2000 + y
        } else {
            1900 + y
        }
    } else {
        y
    }
}
