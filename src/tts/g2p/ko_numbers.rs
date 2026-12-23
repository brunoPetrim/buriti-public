//! Numbers of the Korean front end, in both systems.
//!
//! Sino-Korean (일 이 삼 ... 십 백 천 만 억 조 경 해) is used for dates, money, minutes, phone numbers
//! and every counter that is not in the native list; native Korean (하나 둘 셋 ..., determiner
//! forms 한 두 세 네 스무) is used for hours and the common counters (개 명 마리 살 시 ...), and only
//! from 1 to 99 (a hundred and above falls back to Sino-Korean, as people do).
//!
//! A number is written as ONE word inside a group of four digits (`이천이십육`), the groups are
//! separated by a space (`삼만 오천`); the text normaliser puts a space between a number and its counter.
//! Everything works on strings of ASCII digits, so there is no overflow: above 24 digits the number is
//! read digit by digit.

const SINO_DIGITS: [&str; 10] = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"];
const GROUP_NAMES: [&str; 6] = ["", "만", "억", "조", "경", "해"];
const NATIVE_UNITS: [&str; 10] = ["", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉"];
const NATIVE_UNITS_DET: [&str; 10] = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"];
const NATIVE_TENS: [&str; 10] = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"];

/// The longest digit string read as a number; longer ones are read digit by digit.
pub(crate) const MAX_NUMBER_DIGITS: usize = 24;

fn digit_value(c: char) -> usize {
    match c {
        '0'..='9' => (c as u32 - '0' as u32) as usize,
        _ => 0,
    }
}

/// Four digits (thousands to units) as a word: `이천이십육`; a zero group gives "".
fn group_word(g: &[usize]) -> String {
    let places = ["천", "백", "십", ""];
    let mut s = String::new();
    for k in 0..g.len().min(4) {
        let d = g[k];
        if d == 0 {
            continue;
        }
        let place = places[4 - g.len().min(4) + k];
        if place.is_empty() {
            s.push_str(SINO_DIGITS[d]);
        } else {
            if d != 1 {
                s.push_str(SINO_DIGITS[d]);
            }
            s.push_str(place);
        }
    }
    s
}

/// Every digit as its own word, separated by a space; `zero` is the word of 0 (영 in numbers, 공 in
/// phone numbers). Characters that are not digits are skipped.
pub(crate) fn digit_words(digits: &str, zero: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in digits.chars() {
        if c.is_ascii_digit() {
            let d = digit_value(c);
            parts.push(if d == 0 { zero } else { SINO_DIGITS[d] });
        }
    }
    parts.join(" ")
}

/// The Sino-Korean reading of a string of ASCII digits (any leading zeros are ignored; 0 is 영).
/// The groups of four digits are separated by a space; 10000 is `만` (not 일만), 100000000 is `일억`.
pub(crate) fn sino(digits: &str) -> String {
    let d: Vec<usize> = digits.chars().filter(|c| c.is_ascii_digit()).map(digit_value).collect();
    let first = d.iter().position(|&x| x != 0);
    let d = match first {
        Some(p) => &d[p..],
        None => return SINO_DIGITS[0].to_string(),
    };
    if d.len() > MAX_NUMBER_DIGITS {
        let s: String = d.iter().map(|&x| char::from(b'0' + x as u8)).collect();
        return digit_words(&s, "영");
    }
    let n_groups = (d.len() + 3) / 4;
    let pad = n_groups * 4 - d.len();
    let mut padded: Vec<usize> = vec![0; pad];
    padded.extend_from_slice(d);
    let mut parts: Vec<String> = Vec::new();
    for gi in 0..n_groups {
        let g = &padded[gi * 4..gi * 4 + 4];
        if g.iter().all(|&x| x == 0) {
            continue;
        }
        let name = GROUP_NAMES[n_groups - 1 - gi];
        let mut w = group_word(g);
        if w == "일" && name == "만" {
            w.clear();
        }
        w.push_str(name);
        parts.push(w);
    }
    parts.join(" ")
}

/// The Sino-Korean reading of a machine integer.
#[cfg(test)]
pub(crate) fn sino_u64(n: u64) -> String {
    sino(&n.to_string())
}

/// The native Korean reading of 1..=99; `det` gives the form before a counter (한 두 세 네, 스무).
/// `None` for 0 and for 100 and above.
pub(crate) fn native(n: u64, det: bool) -> Option<String> {
    if n == 0 || n > 99 {
        return None;
    }
    let tens = (n / 10) as usize;
    let unit = (n % 10) as usize;
    let mut s = String::new();
    if tens > 0 {
        if det && tens == 2 && unit == 0 {
            s.push_str("스무");
        } else {
            s.push_str(NATIVE_TENS[tens]);
        }
    }
    if unit > 0 {
        s.push_str(if det { NATIVE_UNITS_DET[unit] } else { NATIVE_UNITS[unit] });
    }
    Some(s)
}

/// The number as a digit string before a native counter: native when it is 1..=99, else Sino-Korean.
pub(crate) fn counted(digits: &str, det: bool) -> String {
    let t = digits.trim_start_matches('0');
    if !t.is_empty() && t.len() <= 2 {
        let n: u64 = t.chars().fold(0u64, |a, c| a * 10 + digit_value(c) as u64);
        if let Some(w) = native(n, det) {
            return w;
        }
    }
    sino(digits)
}

/// The number before "번째": 첫 for 1, then the determiner forms (두 세 네 ...), Sino-Korean from 100.
pub(crate) fn ordinal(digits: &str) -> String {
    let t = digits.trim_start_matches('0');
    if t == "1" {
        return "첫".to_string();
    }
    counted(digits, true)
}

/// The hour of a clock time: 0 is 영, 1..=24 native in the determiner form (열두, 스물네).
pub(crate) fn hour_word(h: u32) -> String {
    if h == 0 {
        return SINO_DIGITS[0].to_string();
    }
    native(h as u64, true).unwrap_or_else(|| sino(&h.to_string()))
}

/// The month as the words that stand before "월" (6 and 10 are irregular and are one word with it).
/// Returns (words, includes_wol).
pub(crate) fn month_words(m: u32) -> (String, bool) {
    match m {
        6 => ("유월".to_string(), true),
        10 => ("시월".to_string(), true),
        _ => (sino(&m.to_string()), false),
    }
}
