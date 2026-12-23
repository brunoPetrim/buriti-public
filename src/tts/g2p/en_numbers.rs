//! Numbers as English words (American usage): cardinals up to 10^36, ordinals, years, digit
//! strings and the plural of the last word. Everything works on strings of ASCII digits, so no
//! overflow is possible, and every function returns plain lowercase words separated by one space.

#![allow(dead_code)]

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES: [&str; 12] = [
    "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion", "sextillion", "septillion", "octillion", "nonillion", "decillion",
];

/// The most digits `cardinal` can name (twelve groups of three).
pub const MAX_CARDINAL_DIGITS: usize = 36;

/// 0..=99 as words ("twenty six").
pub fn two_digit(n: u32) -> String {
    let n = n % 100;
    if n < 20 {
        ONES[n as usize].to_string()
    } else {
        let t = TENS[(n / 10) as usize];
        let o = n % 10;
        if o == 0 {
            t.to_string()
        } else {
            format!("{} {}", t, ONES[o as usize])
        }
    }
}

/// 1..=999 appended to `out` ("one hundred twenty three").
fn below_thousand(n: u32, out: &mut Vec<String>) {
    let h = n / 100;
    let r = n % 100;
    if h > 0 {
        out.push(ONES[h as usize].to_string());
        out.push("hundred".to_string());
    }
    if r > 0 {
        out.push(two_digit(r));
    }
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// The cardinal of a string of ASCII digits (leading zeros ignored). `None` when the string is not
/// all digits or has more than 36 significant digits.
pub fn cardinal(digits: &str) -> Option<String> {
    if !all_digits(digits) {
        return None;
    }
    let t = digits.trim_start_matches('0');
    if t.is_empty() {
        return Some("zero".to_string());
    }
    if t.len() > MAX_CARDINAL_DIGITS {
        return None;
    }
    // groups of three from the right
    let b = t.as_bytes();
    let mut groups: Vec<u32> = Vec::new();
    let first = b.len() % 3;
    let mut pos = 0;
    if first > 0 {
        groups.push(group_value(&b[0..first]));
        pos = first;
    }
    while pos < b.len() {
        groups.push(group_value(&b[pos..pos + 3]));
        pos += 3;
    }
    let mut words: Vec<String> = Vec::new();
    let ng = groups.len();
    for (gi, g) in groups.iter().enumerate() {
        if *g == 0 {
            continue;
        }
        below_thousand(*g, &mut words);
        let scale = ng - 1 - gi;
        if scale > 0 {
            words.push(SCALES[scale].to_string());
        }
    }
    Some(words.join(" "))
}

fn group_value(b: &[u8]) -> u32 {
    let mut v: u32 = 0;
    for x in b {
        v = v * 10 + (*x - b'0') as u32;
    }
    v
}

/// The ordinal form of one cardinal word ("three" -> "third", "twenty" -> "twentieth").
pub fn ordinalize_word(w: &str) -> String {
    match w {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => {
            if super::plant(4103) {
                "fiveth".to_string()
            } else {
                "fifth".to_string()
            }
        }
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        _ => {
            if let Some(stem) = w.strip_suffix('y') {
                format!("{}ieth", stem)
            } else {
                format!("{}th", w)
            }
        }
    }
}

/// The ordinal of a string of digits ("21" -> "twenty first").
pub fn ordinal(digits: &str) -> Option<String> {
    let c = cardinal(digits)?;
    let mut parts: Vec<&str> = c.split(' ').collect();
    let last = parts.pop()?;
    let o = ordinalize_word(last);
    parts.push(&o);
    Some(parts.join(" "))
}

/// A year of four digits, 1000..=9999 ("1999" -> "nineteen ninety nine", "2005" -> "two thousand
/// five", "2026" -> "twenty twenty six", "1905" -> "nineteen oh five", "1900" -> "nineteen
/// hundred", "2000" -> "two thousand").
pub fn year_words(v: u32) -> String {
    if !(1000..=9999).contains(&v) {
        return cardinal(&v.to_string()).unwrap_or_default();
    }
    let hi = v / 100;
    let lo = v % 100;
    if v % 1000 == 0 {
        return format!("{} thousand", ONES[(v / 1000) as usize]);
    }
    if (2000..=2009).contains(&v) {
        return format!("two thousand {}", ONES[lo as usize]);
    }
    if lo == 0 {
        return format!("{} hundred", two_digit(hi));
    }
    if lo < 10 && !super::plant(4105) {
        return format!("{} oh {}", two_digit(hi), ONES[lo as usize]);
    }
    format!("{} {}", two_digit(hi), two_digit(lo))
}

/// Each digit as a word, `zero` standing for 0 ("oh" for phone numbers). Non-digits are skipped.
pub fn digits_words(digits: &str, zero: &str) -> String {
    let mut v: Vec<&str> = Vec::new();
    for b in digits.bytes() {
        if b == b'0' {
            v.push(zero);
        } else if b.is_ascii_digit() {
            v.push(ONES[(b - b'0') as usize]);
        }
    }
    v.join(" ")
}

/// The plural of an English noun made of lowercase letters (units, currencies, decades).
pub fn pluralize(w: &str) -> String {
    if w.is_empty() {
        return String::new();
    }
    if w.ends_with('y') && w.len() > 1 {
        let before = w.as_bytes()[w.len() - 2];
        if !matches!(before, b'a' | b'e' | b'i' | b'o' | b'u') {
            return format!("{}ies", &w[..w.len() - 1]);
        }
    }
    if w.ends_with('s') || w.ends_with('x') || w.ends_with("ch") || w.ends_with("sh") {
        return format!("{}es", w);
    }
    format!("{}s", w)
}

/// The plural of the LAST word of a phrase ("nineteen eighty" -> "nineteen eighties").
pub fn pluralize_last(phrase: &str) -> String {
    match phrase.rfind(' ') {
        Some(i) => format!("{} {}", &phrase[..i], pluralize(&phrase[i + 1..])),
        None => pluralize(phrase),
    }
}

/// The month name of 1..=12.
pub fn month_name(m: u32) -> Option<&'static str> {
    const M: [&str; 12] = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];
    if (1..=12).contains(&m) {
        Some(M[(m - 1) as usize])
    } else {
        None
    }
}

/// Is the (lowercase) word a month name?
pub fn is_month(w: &str) -> bool {
    (1..=12).any(|m| month_name(m) == Some(w))
}

/// The value of a short string of digits (0 when it is not a number or too long).
pub fn small_value(s: &str) -> u32 {
    if !all_digits(s) || s.len() > 9 {
        return 0;
    }
    group_value(s.as_bytes())
}
