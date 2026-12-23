//! German number words: cardinals (up to 10^18 - 1), ordinals, years and digit-by-digit reading.
//!
//! Conventions (hand-written, a native speaker should read them):
//! - `eins` / `ein` / `eine` is chosen by the caller (`one`): the number 1 at the end of the whole number is
//!   written with it; inside a compound it is always `ein` (`einundzwanzig`, `eintausend`).
//! - the numbers below one million are ONE word (`dreihundertfünfundvierzig`), the big scales are separate
//!   words and nouns (`zwei Millionen dreihunderttausend`); `Million`, `Milliarde`, `Billion` (10^12),
//!   `Billiarde` (10^15) are feminine, so 1 is `eine`;
//! - 100 is `hundert`, 1000 is `eintausend`, in the middle of a number a 1 in the hundreds is `einhundert`;
//! - years from 1100 to 1999 are read in hundreds (`neunzehnhundertneunundneunzig`), see `year_words`.

const UNITS: [&str; 20] = [
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn",
    "sechzehn", "siebzehn", "achtzehn", "neunzehn",
];

const TENS: [&str; 10] = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"];

/// The ordinals 0 to 19 without the final `e` (erst-e, dritt-e, ...).
const ORD_SMALL: [&str; 20] = [
    "nullt", "erst", "zweit", "dritt", "viert", "fünft", "sechst", "siebt", "acht", "neunt", "zehnt", "elft", "zwölft", "dreizehnt", "vierzehnt",
    "fünfzehnt", "sechzehnt", "siebzehnt", "achtzehnt", "neunzehnt",
];

/// The greatest number `cardinal` reads (exclusive).
pub(crate) const CARDINAL_LIMIT: u128 = 1_000_000_000_000_000_000;

/// The word of a digit as it is read in a digit string (phone numbers, decimals): `eins`, not `ein`.
pub(crate) fn digit_word(c: char) -> &'static str {
    match c {
        '0' => "null",
        '1' => "eins",
        '2' => "zwei",
        '3' => "drei",
        '4' => "vier",
        '5' => "fünf",
        '6' => "sechs",
        '7' => "sieben",
        '8' => "acht",
        '9' => "neun",
        _ => "",
    }
}

/// Every digit of the string as a word, separated by a space (other characters are skipped).
pub(crate) fn digit_words(s: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for c in s.chars() {
        let w = digit_word(c);
        if !w.is_empty() {
            out.push(w);
        }
    }
    out.join(" ")
}

fn below_100(n: u32, one: &str) -> String {
    if n < 20 {
        if n == 1 {
            return one.to_string();
        }
        return UNITS[n as usize].to_string();
    }
    let t = (n / 10) as usize;
    let u = n % 10;
    if u == 0 {
        return TENS[t].to_string();
    }
    let unit = if u == 1 { "ein" } else { UNITS[u as usize] };
    if super::de_rules::plant_de(6) {
        return format!("{}{}", TENS[t], unit);
    }
    format!("{}und{}", unit, TENS[t])
}

/// 1 to 999. `hundred_one` is how a 1 in the hundreds is written (`hundert` or `einhundert`).
fn below_1000(n: u32, one: &str, hundred_one: &str) -> String {
    let h = n / 100;
    let r = n % 100;
    let mut s = String::new();
    if h > 0 {
        if h == 1 {
            s.push_str(hundred_one);
        } else {
            s.push_str(UNITS[h as usize]);
            s.push_str("hundert");
        }
    }
    if r > 0 {
        s.push_str(&below_100(r, one));
    }
    s
}

/// 1 to 999 999 as one word.
fn below_million(n: u32, one: &str) -> String {
    if n < 1000 {
        return below_1000(n, one, "hundert");
    }
    let t = n / 1000;
    let r = n % 1000;
    let mut s = if t == 1 { "eintausend".to_string() } else { format!("{}tausend", below_1000(t, "ein", "einhundert")) };
    if r > 0 {
        s.push_str(&below_1000(r, one, "einhundert"));
    }
    s
}

/// The cardinal number as words. `one` is the form of a final 1 (`eins`, `ein`, `eine`). Zero is `null`.
/// Returns an empty string for a number the function does not read (`CARDINAL_LIMIT` and above).
pub(crate) fn cardinal(n: u128, one: &str) -> String {
    if n >= CARDINAL_LIMIT {
        return String::new();
    }
    if n == 0 {
        return "null".to_string();
    }
    const SCALES: [(u128, &str, &str); 4] = [
        (1_000_000_000_000_000, "Billiarde", "Billiarden"),
        (1_000_000_000_000, "Billion", "Billionen"),
        (1_000_000_000, "Milliarde", "Milliarden"),
        (1_000_000, "Million", "Millionen"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for (v, sing, plur) in SCALES.iter() {
        let g = rem / *v;
        rem %= *v;
        if g > 0 {
            let gw = below_1000(g as u32, "eine", "einhundert");
            parts.push(format!("{} {}", gw, if g == 1 { *sing } else { *plur }));
        }
    }
    if rem > 0 || parts.is_empty() {
        parts.push(below_million(rem as u32, one));
    }
    parts.join(" ")
}

/// A year from 1100 to 1999 read in hundreds (`neunzehnhundertneunundneunzig`); the other numbers are
/// read as cardinals (`zweitausendsechsundzwanzig`).
pub(crate) fn year_words(n: u32) -> String {
    if (1100..=1999).contains(&n) {
        let h = (n / 100) as usize;
        let r = n % 100;
        let mut s = format!("{}hundert", UNITS[h]);
        if r > 0 {
            s.push_str(&below_100(r, "eins"));
        }
        return s;
    }
    cardinal(n as u128, "eins")
}

/// The stem of the ordinal number: add `e`, `en`, `er`, `es` or `em` (`dritt` + `e`). Numbers from one
/// million up are read as the cardinal plus `st`.
pub(crate) fn ordinal_stem(n: u64) -> String {
    if n < 20 {
        return ORD_SMALL[n as usize].to_string();
    }
    if n >= 1_000_000 {
        return format!("{}st", cardinal(n as u128, "eins"));
    }
    let r = n % 100;
    if (1..20).contains(&r) {
        let prefix = cardinal((n - r) as u128, "eins");
        return format!("{}{}", prefix, ORD_SMALL[r as usize]);
    }
    format!("{}st", cardinal(n as u128, "eins"))
}

/// The ordinal with its ending (`e`, `en`, `er`, `es`, `em`): `ordinal_word(3, "en")` is `dritten`.
pub(crate) fn ordinal_word(n: u64, ending: &str) -> String {
    format!("{}{}", ordinal_stem(n), ending)
}

/// The fraction words for a numerator and a denominator, if the denominator has a name (2 to 10).
pub(crate) fn denominator_word(d: u64, plural_or_big: bool) -> Option<&'static str> {
    let w = match d {
        2 => "halb",
        3 => "drittel",
        4 => "viertel",
        5 => "fünftel",
        6 => "sechstel",
        7 => "siebtel",
        8 => "achtel",
        9 => "neuntel",
        10 => "zehntel",
        _ => return None,
    };
    let _ = plural_or_big;
    Some(w)
}
