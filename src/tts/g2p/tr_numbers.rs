//! Numbers as Turkish words: cardinals up to 10^21 - 1 (bin, milyon, milyar, trilyon, katrilyon,
//! kentilyon), ordinals with vowel harmony, decimals with `virgül` (comma) and `nokta` (point),
//! money (lira and kuruş, avro and sent, dolar and sent, sterlin and peni), dates and times.
//!
//! Turkish never says `bir` before `yüz` and `bin` (100 is `yüz`, 1000 is `bin`, but 1 000 000 is
//! `bir milyon` and 1 001 is `bin bir`). Numbers do not agree in gender or number with a noun.

use super::tr_rules::plant_tr;

const ONES: [&str; 10] = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"];
const TENS: [&str; 10] = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"];
const SCALES: [&str; 7] = ["", "bin", "milyon", "milyar", "trilyon", "katrilyon", "kentilyon"];

/// The months, January first.
pub(crate) const MONTHS: [&str; 12] = ["ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"];

/// The word of one digit (zero is `sıfır`).
pub(crate) fn digit_word(c: char) -> &'static str {
    match c {
        '0' => "sıfır",
        '1' => "bir",
        '2' => "iki",
        '3' => "üç",
        '4' => "dört",
        '5' => "beş",
        '6' => "altı",
        '7' => "yedi",
        '8' => "sekiz",
        '9' => "dokuz",
        _ => "",
    }
}

/// The digits one by one (phone numbers, very long numbers, codes).
pub(crate) fn digits_words(s: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in s.chars() {
        let w = digit_word(c);
        if !w.is_empty() {
            parts.push(w);
        }
    }
    parts.join(" ")
}

/// 1..=999 as words (no `bir` before `yüz`).
fn group_words(n: u32) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let h = (n / 100) as usize;
    let t = ((n / 10) % 10) as usize;
    let o = (n % 10) as usize;
    if h >= 1 {
        if h > 1 || plant_tr(11) {
            parts.push(ONES[h]);
        }
        parts.push("yüz");
    }
    if t > 0 {
        parts.push(TENS[t]);
    }
    if o > 0 {
        parts.push(ONES[o]);
    }
    parts.join(" ")
}

/// A cardinal number as words; `None` from 10^21 up.
pub(crate) fn cardinal_u128(n: u128) -> Option<String> {
    if n == 0 {
        return Some("sıfır".to_string());
    }
    if n >= 1_000_000_000_000_000_000_000u128 {
        return None;
    }
    let mut groups: Vec<u32> = Vec::new();
    let mut m = n;
    while m > 0 {
        groups.push((m % 1000) as u32);
        m /= 1000;
    }
    let mut parts: Vec<String> = Vec::new();
    for gi in (0..groups.len()).rev() {
        let g = groups[gi];
        if g == 0 {
            continue;
        }
        if gi == 1 && g == 1 && !plant_tr(12) {
            parts.push("bin".to_string());
            continue;
        }
        parts.push(group_words(g));
        if gi > 0 {
            parts.push(SCALES[gi].to_string());
        }
    }
    Some(parts.join(" "))
}

/// A cardinal number written with digits only (leading zeros are ignored); `None` for the empty
/// string, for anything but digits and from 10^21 up.
pub(crate) fn cardinal_str(s: &str) -> Option<String> {
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let t = s.trim_start_matches('0');
    if t.is_empty() {
        return Some("sıfır".to_string());
    }
    if t.len() > 21 {
        return None;
    }
    let v: u128 = t.parse().ok()?;
    cardinal_u128(v)
}

/// The ordinal of a cardinal word (the last word of a number takes the suffix).
pub(crate) fn ordinal_word(w: &str) -> String {
    if plant_tr(10) {
        return format!("{}inci", w);
    }
    let o = match w {
        "sıfır" => "sıfırıncı",
        "bir" => "birinci",
        "iki" => "ikinci",
        "üç" => "üçüncü",
        "dört" => "dördüncü",
        "beş" => "beşinci",
        "altı" => "altıncı",
        "yedi" => "yedinci",
        "sekiz" => "sekizinci",
        "dokuz" => "dokuzuncu",
        "on" => "onuncu",
        "yirmi" => "yirminci",
        "otuz" => "otuzuncu",
        "kırk" => "kırkıncı",
        "elli" => "ellinci",
        "altmış" => "altmışıncı",
        "yetmiş" => "yetmişinci",
        "seksen" => "sekseninci",
        "doksan" => "doksanıncı",
        "yüz" => "yüzüncü",
        "bin" => "bininci",
        "milyon" => "milyonuncu",
        "milyar" => "milyarıncı",
        "trilyon" => "trilyonuncu",
        "katrilyon" => "katrilyonuncu",
        "kentilyon" => "kentilyonuncu",
        _ => return w.to_string(),
    };
    o.to_string()
}

/// The ordinal of a number given in digits (`birinci`, `yirmi ikinci`, `yüzüncü`).
pub(crate) fn ordinal_str(s: &str) -> Option<String> {
    let card = cardinal_str(s)?;
    match card.rsplit_once(' ') {
        Some((head, last)) => Some(format!("{} {}", head, ordinal_word(last))),
        None => Some(ordinal_word(&card)),
    }
}

/// Is `s` a number written with `sep` between groups of three (1.000.000)?
fn is_grouped(s: &str, sep: char) -> bool {
    let parts: Vec<&str> = s.split(sep).collect();
    if parts.len() < 2 {
        return false;
    }
    for (k, p) in parts.iter().enumerate() {
        if !p.chars().all(|c| c.is_ascii_digit()) || p.is_empty() {
            return false;
        }
        if k == 0 {
            if p.len() > 3 {
                return false;
            }
        } else if p.len() != 3 {
            return false;
        }
    }
    true
}

/// An integer written with digits: a leading zero (007, 0532) or more than 21 digits is read digit by digit.
fn plain_int(d: &str) -> Option<String> {
    if d.is_empty() || !d.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if (d.len() > 1 && d.starts_with('0')) || d.len() > 21 {
        return Some(digits_words(d));
    }
    cardinal_str(d)
}

/// The digits after the decimal mark: leading zeros one by one, the rest as a number (up to 9 digits).
fn frac_words(b: &str) -> String {
    let rest = b.trim_start_matches('0');
    let zeros = b.len() - rest.len();
    let mut parts: Vec<String> = Vec::new();
    for _ in 0..zeros {
        parts.push("sıfır".to_string());
    }
    if !rest.is_empty() {
        if rest.len() <= 9 {
            if let Some(w) = cardinal_str(rest) {
                parts.push(w);
            }
        } else {
            return digits_words(b);
        }
    }
    parts.join(" ")
}

fn decimal(a: &str, b: &str, sep: &str) -> Option<String> {
    if a.is_empty() || b.is_empty() || !b.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let ia = plain_int(a)?;
    Some(format!("{} {} {}", ia, sep, frac_words(b)))
}

/// A number written with digits and the separators of Turkish (`1.234.567`, `3,14`, `1.234,5`;
/// also `3.14` and `1,234.5`): the words, or `None` when the text is not a number.
pub(crate) fn number_words(s: &str) -> Option<String> {
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') {
        return None;
    }
    if !s.chars().next().map_or(false, |c| c.is_ascii_digit()) || !s.ends_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let dots = s.matches('.').count();
    let commas = s.matches(',').count();
    if dots == 0 && commas == 0 {
        return plain_int(s);
    }
    if commas == 0 {
        if is_grouped(s, '.') {
            return plain_int(&s.replace('.', ""));
        }
        if dots == 1 {
            let (a, b) = s.split_once('.')?;
            return decimal(a, b, "nokta");
        }
        return None;
    }
    if dots == 0 {
        if commas >= 2 && is_grouped(s, ',') {
            return plain_int(&s.replace(',', ""));
        }
        if commas == 1 {
            let (a, b) = s.split_once(',')?;
            return decimal(a, b, "virgül");
        }
        return None;
    }
    if commas == 1 {
        let (a, b) = s.split_once(',')?;
        if is_grouped(a, '.') {
            return decimal(&a.replace('.', ""), b, "virgül");
        }
    }
    if dots == 1 {
        let (a, b) = s.split_once('.')?;
        if is_grouped(a, ',') {
            return decimal(&a.replace(',', ""), b, "nokta");
        }
    }
    None
}

/// An amount of money: `amount` in digits (`25,50`, `1.250`), `major` and `minor` are the names
/// of the currency (lira, kuruş). The minor part has at most two digits.
pub(crate) fn currency_words(amount: &str, major: &str, minor: &str) -> Option<String> {
    if amount.is_empty() || !amount.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') {
        return None;
    }
    let (mut ip, mut fp) = match amount.rsplit_once(',') {
        Some((a, b)) => (a, b),
        None => (amount, ""),
    };
    if fp.is_empty() && amount.matches('.').count() == 1 {
        if let Some((a, b)) = amount.split_once('.') {
            if b.len() == 1 || b.len() == 2 {
                ip = a;
                fp = b;
            }
        }
    }
    let int_digits: String = ip.chars().filter(|c| *c != '.').collect();
    if int_digits.is_empty() || !int_digits.chars().all(|c| c.is_ascii_digit()) || !fp.chars().all(|c| c.is_ascii_digit()) || fp.len() > 2 {
        return None;
    }
    let mut res = format!("{} {}", cardinal_str(&int_digits)?, major);
    let mut f = fp.to_string();
    while !f.is_empty() && f.len() < 2 {
        f.push('0');
    }
    if !f.is_empty() && f != "00" {
        res.push(' ');
        res.push_str(&cardinal_str(&f)?);
        res.push(' ');
        res.push_str(minor);
    }
    Some(res)
}

/// A date: `31 aralık 2026` as words (`otuz bir aralık iki bin yirmi altı`).
pub(crate) fn date_words(d: u64, m: u64, y: u64) -> Option<String> {
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    Some(format!("{} {} {}", cardinal_u128(d as u128)?, MONTHS[(m - 1) as usize], cardinal_u128(y as u128)?))
}

/// A time of the day: `10:30` is `on otuz`, `10:00` is `on`, `09:05` is `dokuz sıfır beş`.
pub(crate) fn time_words(h: u64, m: u64) -> Option<String> {
    if h > 23 || m > 59 {
        return None;
    }
    let mut res = cardinal_u128(h as u128)?;
    if m > 0 {
        res.push(' ');
        if m < 10 {
            res.push_str("sıfır ");
        }
        res.push_str(&cardinal_u128(m as u128)?);
    }
    Some(res)
}

/// A suffix written after the apostrophe of a number (`2026'da`, `4'ü`) glued to the last word.
/// Only the vowel-initial suffixes soften a final t (dört, dördü); the text of the suffix is
/// written already in harmony, so nothing else changes.
pub(crate) fn glue_suffix(words: &str, suffix: &str) -> String {
    let first_vowel = suffix.chars().next().map_or(false, |c| matches!(c, 'a' | 'e' | 'ı' | 'i' | 'o' | 'ö' | 'u' | 'ü'));
    let (head, last) = match words.rsplit_once(' ') {
        Some((h, l)) => (Some(h), l),
        None => (None, words),
    };
    let last2 = if first_vowel && last == "dört" { "dörd".to_string() } else { last.to_string() };
    match head {
        Some(h) => format!("{} {}{}", h, last2, suffix),
        None => format!("{}{}", last2, suffix),
    }
}

/// The index (1..=12) of a month name.
pub(crate) fn month_index(name: &str) -> Option<u64> {
    MONTHS.iter().position(|m| *m == name).map(|p| p as u64 + 1)
}
