//! Numbers in Hindi words: cardinals with the Indian units (सौ, हज़ार, लाख, करोड़, अरब, खरब, नील, पद्म, शंख),
//! the irregular words of 0 to 99, ordinals, decimals, money, dates and times.
//!
//! The words are written in Devanagari (some with the nukta as a separate character: `hi_norm::canon` puts
//! every output into the one canonical form, so the order of the combining character never matters).
//! Hand-written; the table of 0 to 99 was written out in full and has to be read by a native speaker.

use super::hi_rules::plant_hi;

/// The 100 irregular words, 0 to 99.
const BELOW_100: [&str; 100] = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सरसठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सतासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पंचानवे", "छियानवे", "सतानवे", "अट्ठानवे", "निन्यानवे",
];

/// The Indian units from the largest to the smallest.
const UNITS: [(u64, &str); 9] = [
    (100_000_000_000_000_000, "शंख"),
    (1_000_000_000_000_000, "पद्म"),
    (10_000_000_000_000, "नील"),
    (100_000_000_000, "खरब"),
    (1_000_000_000, "अरब"),
    (10_000_000, "करोड़"),
    (100_000, "लाख"),
    (1_000, "हज़ार"),
    (100, "सौ"),
];

/// The largest number `cardinal` reads (10^18 - 1).
pub(crate) const MAX_CARDINAL: u64 = 999_999_999_999_999_999;

/// The word of a number below 100 (the argument is taken modulo 100).
pub(crate) fn below_100(n: u64) -> &'static str {
    BELOW_100[(n % 100) as usize]
}

/// The cardinal in words with the Indian grouping (1,00,000 = एक लाख); `None` above `MAX_CARDINAL`.
pub(crate) fn cardinal(n: u64) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n < 100 {
        return Some(below_100(n).to_string());
    }
    let mut parts: Vec<&str> = Vec::new();
    let mut rest = n;
    for (u, name) in UNITS.iter() {
        if rest >= *u {
            let q = rest / *u;
            rest %= *u;
            parts.push(BELOW_100[(q % 100) as usize]);
            if plant_hi(12) && *u == 100_000 {
                parts.push("हज़ार");
            } else {
                parts.push(*name);
            }
        }
    }
    if rest > 0 {
        parts.push(BELOW_100[(rest % 100) as usize]);
    }
    Some(parts.join(" "))
}

/// A string of digits read one by one (0 is शून्य); other characters are skipped.
pub(crate) fn digits_words(s: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            parts.push(BELOW_100[d as usize]);
        }
    }
    parts.join(" ")
}

/// The ordinal: पहला दूसरा तीसरा चौथा पाँचवाँ छठा सातवाँ ..., feminine पहली ... पाँचवीं.
pub(crate) fn ordinal(n: u64, fem: bool) -> Option<String> {
    let special: Option<(&str, &str)> = if plant_hi(14) { None } else { match n {
        1 => Some(("पहला", "पहली")),
        2 => Some(("दूसरा", "दूसरी")),
        3 => Some(("तीसरा", "तीसरी")),
        4 => Some(("चौथा", "चौथी")),
        6 => Some(("छठा", "छठी")),
        _ => None,
    } };
    if let Some((m, f)) = special {
        return Some(if fem { f.to_string() } else { m.to_string() });
    }
    let mut w = cardinal(n)?;
    w.push_str(if fem { "वीं" } else { "वाँ" });
    if plant_hi(14) {
        return Some(w);
    }
    Some(w)
}

/// The ordinal written with a suffix after the digits (`1ला`, `5वाँ`, `3rd`, `6ठी`).
pub(crate) fn ordinal_suffix(n: u64, suffix: &str) -> Option<String> {
    match suffix {
        "ला" | "रा" | "था" | "ठा" | "वाँ" | "वां" | "वें" | "st" | "nd" | "rd" | "th" => ordinal(n, false),
        "ली" | "री" | "थी" | "ठी" | "वीं" => ordinal(n, true),
        _ => None,
    }
}

/// Only ASCII digits, at least one.
pub(crate) fn is_digit_str(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// The digits of an integer written with grouping commas: the first group has 1 to 3 digits, the middle
/// groups 2 or 3 and the last exactly 3 (1,00,000 and 1,234,567 are good; 1,23 is not). `None` when the
/// text is not a number.
pub(crate) fn clean_int(s: &str) -> Option<String> {
    if !s.contains(',') {
        return if is_digit_str(s) { Some(s.to_string()) } else { None };
    }
    let groups: Vec<&str> = s.split(',').collect();
    let last = groups.len() - 1;
    for (i, g) in groups.iter().enumerate() {
        if !is_digit_str(g) {
            return None;
        }
        if i == 0 {
            if g.len() > 3 {
                return None;
            }
        } else if i == last {
            if g.len() != 3 {
                return None;
            }
        } else if g.len() < 2 || g.len() > 3 {
            return None;
        }
    }
    Some(groups.concat())
}

/// The words of an integer given as digits: a cardinal, or digit by digit when it has leading zeros or
/// is longer than 18 digits.
fn int_words(digits: &str) -> String {
    if digits.len() > 18 || (digits.len() > 1 && digits.starts_with('0')) {
        return digits_words(digits);
    }
    match digits.parse::<u64>().ok().and_then(cardinal) {
        Some(w) => w,
        None => digits_words(digits),
    }
}

/// A number as written (`1,00,000`, `1,234.56`, `3.5`): the cardinal, the word दशमलव and the decimals digit
/// by digit. `None` when it is not a well-formed number.
pub(crate) fn number_words(s: &str) -> Option<String> {
    let (ip, fp) = match s.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let digits = clean_int(ip)?;
    let mut out = int_words(&digits);
    if let Some(f) = fp {
        if !is_digit_str(f) {
            return None;
        }
        out.push_str(" दशमलव ");
        out.push_str(&digits_words(f));
    }
    Some(out)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cur {
    Rupee,
    Dollar,
    Euro,
    Pound,
}

/// The name of the currency (plural form, which is also the form after any number but one).
pub(crate) fn cur_name(c: Cur) -> &'static str {
    match c {
        Cur::Rupee => "रुपये",
        Cur::Dollar => "डॉलर",
        Cur::Euro => "यूरो",
        Cur::Pound => "पाउंड",
    }
}

fn cur_major(c: Cur, one: bool) -> &'static str {
    match c {
        Cur::Rupee => {
            if one {
                "रुपया"
            } else {
                "रुपये"
            }
        }
        _ => cur_name(c),
    }
}

fn cur_minor(c: Cur, one: bool) -> &'static str {
    match c {
        Cur::Rupee => {
            if one {
                "पैसा"
            } else {
                "पैसे"
            }
        }
        _ => "सेंट",
    }
}

/// An amount of money (`500`, `1,00,000`, `10.50`): `पाँच सौ रुपये`, `दस रुपये पचास पैसे`. `None` when the text
/// is not a number, has more than two decimals or is too large.
pub(crate) fn money_words(c: Cur, s: &str) -> Option<String> {
    let (ip, fp) = match s.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let digits = clean_int(ip)?;
    if digits.len() > 18 {
        return None;
    }
    let major: u64 = digits.parse().ok()?;
    let minor: u64 = match fp {
        None => 0,
        Some(f) => {
            if !is_digit_str(f) || f.len() > 2 {
                return None;
            }
            let v: u64 = f.parse().ok()?;
            if f.len() == 1 {
                v * 10
            } else {
                v
            }
        }
    };
    let mut out = String::new();
    if major > 0 || minor == 0 {
        out.push_str(&cardinal(major)?);
        out.push(' ');
        out.push_str(cur_major(c, major == 1));
    }
    if minor > 0 {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&cardinal(minor)?);
        out.push(' ');
        out.push_str(cur_minor(c, minor == 1));
    }
    Some(out)
}

const MONTHS: [&str; 12] = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"];

/// A year in words: 1100 to 1999 as hundreds (उन्नीस सौ निन्यानवे), the others as a cardinal.
pub(crate) fn year_words(y: u64) -> Option<String> {
    if (1100..2000).contains(&y) {
        let mut out = String::new();
        out.push_str(below_100(y / 100));
        out.push_str(" सौ");
        if y % 100 != 0 {
            out.push(' ');
            out.push_str(below_100(y % 100));
        }
        return Some(out);
    }
    cardinal(y)
}

/// A date: day, month, year as written (`31/12/2026`); a year of two digits is 20yy up to 50, else 19yy.
/// `None` for a day or month out of range.
pub(crate) fn date_words(d: u64, m: u64, y: u64, year_digits: usize) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    let year = if year_digits <= 2 {
        if y <= 50 {
            2000 + y
        } else {
            1900 + y
        }
    } else {
        y
    };
    let month = MONTHS[(m - 1) as usize];
    let (first, second) = if plant_hi(15) { (month, below_100(d)) } else { (below_100(d), month) };
    Some(format!("{} {} {}", first, second, year_words(year)?))
}

/// A time: `10:00` is दस बजे, `10:30` is दस बजकर तीस मिनट, with seconds `... बीस सेकंड`. `None` when out of range.
pub(crate) fn time_words(h: u64, m: u64, s: Option<u64>) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    if let Some(sec) = s {
        if sec > 59 {
            return None;
        }
    }
    let mut out = cardinal(h)?;
    match (m, s) {
        (0, None) | (0, Some(0)) => out.push_str(" बजे"),
        _ => {
            out.push_str(" बजकर ");
            out.push_str(&cardinal(m)?);
            out.push_str(" मिनट");
            if let Some(sec) = s {
                if sec > 0 {
                    out.push(' ');
                    out.push_str(&cardinal(sec)?);
                    out.push_str(" सेकंड");
                }
            }
        }
    }
    Some(out)
}

/// The part of the day said before the hour with am/pm: सुबह, दोपहर, शाम, रात. `h` is the hour as written (1 to 12).
pub(crate) fn daypart(h: u64, pm: bool) -> &'static str {
    if !pm {
        if h == 12 {
            "रात"
        } else {
            "सुबह"
        }
    } else if h == 12 || h <= 3 {
        "दोपहर"
    } else if h <= 6 {
        "शाम"
    } else {
        "रात"
    }
}
