//! Numbers, ordinals, years, dates, times and decimals as Swedish words.
//! Hand-written from the grammar of the language (no dictionary, no external data).
//!
//! Decisions: the number words below a million are written together (hundratjugotre,
//! tjugoett, tvaatusen), the groups are separate words (`tvaatusen tjugosex`, `en miljon`);
//! `ett` (neuter) is the default, `en` (common gender) is used when the caller says so
//! (`common`); years from 1100 to 1999 are read in hundreds (nittonhundranittionio).

use super::sv::plant_sv;

const UNITS: [&str; 20] = [
    "noll", "ett", "tv\u{e5}", "tre", "fyra", "fem", "sex", "sju", "\u{e5}tta", "nio", "tio", "elva", "tolv", "tretton", "fjorton", "femton", "sexton", "sjutton", "arton", "nitton",
];
const TENS: [&str; 10] = ["", "", "tjugo", "trettio", "fyrtio", "femtio", "sextio", "sjuttio", "\u{e5}ttio", "nittio"];

/// The month names (index 0 is January).
pub const MONTHS: [&str; 12] = ["januari", "februari", "mars", "april", "maj", "juni", "juli", "augusti", "september", "oktober", "november", "december"];

/// The biggest number read as a cardinal (10^15 - 1).
pub const MAX_CARDINAL: u64 = 999_999_999_999_999;

fn unit_word(d: u64, common: bool) -> &'static str {
    let common = if plant_sv(10) { !common } else { common };
    if d == 1 && common {
        "en"
    } else {
        UNITS[(d % 20) as usize]
    }
}

/// 0..=99 (written together).
fn below_100(n: u64, common: bool) -> String {
    let n = n % 100;
    if n < 20 {
        unit_word(n, common).to_string()
    } else {
        let t = TENS[(n / 10) as usize];
        if n % 10 == 0 {
            t.to_string()
        } else {
            format!("{}{}", t, unit_word(n % 10, common))
        }
    }
}

/// 1..=999 (written together): hundratjugotre, tvahundra.
fn below_1000(n: u64, common: bool) -> String {
    let n = n % 1000;
    let h = n / 100;
    let r = n % 100;
    let mut s = String::new();
    match h {
        0 => {}
        1 => s.push_str("hundra"),
        _ => {
            s.push_str(UNITS[(h % 20) as usize]);
            s.push_str("hundra");
        }
    }
    if r > 0 || h == 0 {
        s.push_str(&below_100(r, common));
    }
    s
}

/// The number in words. `common` makes a final one `en` instead of `ett`. `None` above `MAX_CARDINAL`.
pub fn cardinal(n: u64, common: bool) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n == 0 {
        return Some("noll".to_string());
    }
    let g12 = n / 1_000_000_000_000;
    let g9 = (n / 1_000_000_000) % 1000;
    let g6 = (n / 1_000_000) % 1000;
    let g3 = (n / 1000) % 1000;
    let g0 = n % 1000;
    let mut parts: Vec<String> = Vec::new();
    for (g, one, many) in [(g12, "biljon", "biljoner"), (g9, "miljard", "miljarder"), (g6, "miljon", "miljoner")] {
        if g > 0 {
            parts.push(format!("{} {}", below_1000(g, true), if g == 1 { one } else { many }));
        }
    }
    if g3 == 1 {
        parts.push("tusen".to_string());
    } else if g3 > 1 {
        parts.push(format!("{}tusen", below_1000(g3, false)));
    }
    if g0 > 0 {
        parts.push(below_1000(g0, common));
    }
    Some(parts.join(" "))
}

/// A year: 1100 to 1999 in hundreds (nittonhundranittionio), the others as cardinals.
pub fn year(n: u64) -> Option<String> {
    if (1100..=1999).contains(&n) && !plant_sv(12) {
        let h = n / 100;
        let r = n % 100;
        let mut s = format!("{}hundra", below_100(h, false));
        if r > 0 {
            s.push_str(&below_100(r, false));
        }
        Some(s)
    } else {
        cardinal(n, false)
    }
}

/// The ending of the last number word and the ordinal that replaces it (the longest ones first).
const ORD_SUFFIX: &[(&str, &str)] = &[
    ("tjugo", "tjugonde"),
    ("trettio", "trettionde"),
    ("fyrtio", "fyrtionde"),
    ("femtio", "femtionde"),
    ("sextio", "sextionde"),
    ("sjuttio", "sjuttionde"),
    ("\u{e5}ttio", "\u{e5}ttionde"),
    ("nittio", "nittionde"),
    ("tretton", "trettonde"),
    ("fjorton", "fjortonde"),
    ("femton", "femtonde"),
    ("sexton", "sextonde"),
    ("sjutton", "sjuttonde"),
    ("arton", "artonde"),
    ("nitton", "nittonde"),
    ("elva", "elfte"),
    ("tolv", "tolfte"),
    ("tio", "tionde"),
    ("nio", "nionde"),
    ("\u{e5}tta", "\u{e5}ttonde"),
    ("sju", "sjunde"),
    ("sex", "sj\u{e4}tte"),
    ("fem", "femte"),
    ("fyra", "fj\u{e4}rde"),
    ("tre", "tredje"),
    ("tv\u{e5}", "andra"),
    ("ett", "f\u{f6}rsta"),
    ("hundra", "hundrade"),
    ("tusen", "tusende"),
    ("miljoner", "miljonte"),
    ("miljon", "miljonte"),
    ("miljarder", "miljardte"),
    ("miljard", "miljardte"),
    ("biljoner", "biljonte"),
    ("biljon", "biljonte"),
];

/// The ordinal in words (f\u{f6}rsta, andra, tredje, tjugof\u{f6}rsta ...). `None` above `MAX_CARDINAL`.
pub fn ordinal(n: u64) -> Option<String> {
    if n == 0 {
        return Some("nollte".to_string());
    }
    let c = cardinal(n, false)?;
    for (suf, rep) in ORD_SUFFIX {
        if let Some(head) = c.strip_suffix(*suf) {
            let r: &str = if plant_sv(11) && *rep == "andra" { "andre" } else { *rep };
            return Some(format!("{}{}", head, r));
        }
    }
    None
}

/// A string of digits read one by one ("noll sju noll").
pub fn digits_words(s: &str) -> String {
    let v: Vec<&str> = s.chars().filter_map(|c| c.to_digit(10)).map(|d| UNITS[d as usize]).collect();
    v.join(" ")
}

/// The integer part (a string of digits) in words: digit by digit when it has a leading zero or
/// more than 15 digits.
fn int_words(int: &str, common: bool, year_ok: bool) -> String {
    if int.is_empty() {
        return "noll".to_string();
    }
    if (int.len() > 1 && int.starts_with('0')) || int.len() > 15 {
        return digits_words(int);
    }
    match int.parse::<u64>() {
        Ok(n) => {
            let w = if year_ok && int.len() == 4 { year(n) } else { cardinal(n, common) };
            w.unwrap_or_else(|| digits_words(int))
        }
        Err(_) => digits_words(int),
    }
}

/// An integer part and an optional decimal part (digits) as words: `3,14` is "tre komma ett fyra".
pub fn number_text(int: &str, frac: Option<&str>, common: bool, year_ok: bool) -> String {
    let mut s = int_words(int, common, year_ok && frac.is_none());
    if let Some(f) = frac {
        s.push_str(if plant_sv(17) { " punkt " } else { " komma " });
        s.push_str(&digits_words(f));
    }
    s
}

/// A time of day: "tio trettio", "tio noll fem", "tio" for the full hour. `None` out of range.
pub fn time_words(h: u64, m: u64) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    let hw = cardinal(h, false)?;
    if m == 0 {
        Some(hw)
    } else if m < 10 {
        Some(format!("{} noll {}", hw, cardinal(m, false)?))
    } else {
        Some(format!("{} {}", hw, cardinal(m, false)?))
    }
}

/// A date: "trettioforsta december tvaatusen tjugosex". A two-digit year up to 50 is 20yy, above
/// 50 is 19yy. `None` for a day or month out of range.
pub fn date_words(d: u64, m: u64, y: u64, y_digits: usize) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    let yy = if y_digits <= 2 {
        if y <= 50 {
            2000 + y
        } else {
            1900 + y
        }
    } else {
        y
    };
    Some(format!("{} {} {}", ordinal(d)?, MONTHS[(m - 1) as usize], year(yy)?))
}
