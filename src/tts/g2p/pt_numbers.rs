//! Numbers, ordinals, dates, times and money as Brazilian Portuguese words.
//! Hand-written from the grammar of the language (no dictionary, no external data).
//!
//! Out of scope (documented): gender agreement of hundreds ("duzentas") and of numbers before a
//! feminine noun: only "um/uma" and "dois/duas" are made feminine, and only for hours.

use super::plant;

const UNITS: [&str; 20] = [
    "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze", "treze", "quatorze",
    "quinze", "dezesseis", "dezessete", "dezoito", "dezenove",
];
const TENS: [&str; 10] = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
const HUNDREDS: [&str; 10] = [
    "", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos",
];
const MONTHS: [&str; 12] = [
    "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
];
const ORD_UNITS: [&str; 10] = ["", "primeiro", "segundo", "terceiro", "quarto", "quinto", "sexto", "sétimo", "oitavo", "nono"];
const ORD_TENS: [&str; 10] = [
    "", "décimo", "vigésimo", "trigésimo", "quadragésimo", "quinquagésimo", "sexagésimo", "septuagésimo", "octogésimo", "nonagésimo",
];

/// The biggest number read as a cardinal (999 999 999 999).
pub const MAX_CARDINAL: u64 = 999_999_999_999;

/// 0..=99
fn below_100(n: u64) -> String {
    if n < 20 {
        UNITS[n as usize].to_string()
    } else {
        let t = TENS[(n / 10) as usize];
        if n % 10 == 0 {
            t.to_string()
        } else {
            format!("{} e {}", t, UNITS[(n % 10) as usize])
        }
    }
}

/// 1..=999
fn below_1000(n: u64) -> String {
    if n == 100 {
        return "cem".to_string();
    }
    if n < 100 {
        return below_100(n);
    }
    let h = HUNDREDS[(n / 100) as usize];
    let r = n % 100;
    if r == 0 {
        h.to_string()
    } else if plant(7) {
        format!("{} {}", h, below_100(r))
    } else {
        format!("{} e {}", h, below_100(r))
    }
}

/// The number in words (masculine). `None` above `MAX_CARDINAL`.
pub fn cardinal(n: u64) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n == 0 {
        return Some("zero".to_string());
    }
    let groups = [(n / 1_000_000_000) % 1000, (n / 1_000_000) % 1000, (n / 1000) % 1000, n % 1000];
    let mut parts: Vec<(u64, String)> = Vec::new();
    for (i, &g) in groups.iter().enumerate() {
        if g == 0 {
            continue;
        }
        let text = match 3 - i {
            3 => format!("{} {}", below_1000(g), if g == 1 { "bilhão" } else { "bilhões" }),
            2 => format!("{} {}", below_1000(g), if g == 1 { "milhão" } else { "milhões" }),
            1 => {
                if g == 1 && !plant(8) {
                    "mil".to_string()
                } else {
                    format!("{} mil", below_1000(g))
                }
            }
            _ => below_1000(g),
        };
        parts.push((g, text));
    }
    // "e" joins the last group only when it is below 100 or a multiple of 100
    let mut out = String::new();
    let last = parts.len() - 1;
    for (i, (g, t)) in parts.iter().enumerate() {
        if i > 0 {
            if i == last && (*g < 100 || *g % 100 == 0) {
                out.push_str(" e ");
            } else {
                out.push(' ');
            }
        }
        out.push_str(t);
    }
    Some(out)
}

/// Like `cardinal` with "um" and "dois" made feminine at the end ("vinte e uma", "duas").
pub fn cardinal_fem(n: u64) -> Option<String> {
    let s = cardinal(n)?;
    if s == "um" {
        return Some("uma".to_string());
    }
    if s == "dois" {
        return Some("duas".to_string());
    }
    if let Some(head) = s.strip_suffix(" um") {
        return Some(format!("{} uma", head));
    }
    if let Some(head) = s.strip_suffix(" dois") {
        return Some(format!("{} duas", head));
    }
    Some(s)
}

/// A string of digits read one by one ("zero cinco").
pub fn digits_words(s: &str) -> String {
    let mut v: Vec<&str> = Vec::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            v.push(UNITS[d as usize]);
        }
    }
    v.join(" ")
}

/// Ordinal 1..=100 ("primeiro", "décimo primeiro", "centésimo"); `None` outside. Feminine on demand.
pub fn ordinal(n: u64, fem: bool) -> Option<String> {
    let masc = match n {
        1..=9 => ORD_UNITS[n as usize].to_string(),
        10..=99 => {
            if n % 10 == 0 {
                ORD_TENS[(n / 10) as usize].to_string()
            } else {
                format!("{} {}", ORD_TENS[(n / 10) as usize], ORD_UNITS[(n % 10) as usize])
            }
        }
        100 => "centésimo".to_string(),
        _ => return None,
    };
    if !fem {
        return Some(masc);
    }
    let words: Vec<String> = masc
        .split(' ')
        .map(|w| match w.strip_suffix('o') {
            Some(stem) => format!("{}a", stem),
            None => w.to_string(),
        })
        .collect();
    Some(words.join(" "))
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
    // thousands separators: first group 1 to 3 digits, the rest exactly 3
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

/// The fractional digits after the comma: one or two digits without a leading zero are read as a
/// number ("5" -> cinco, "25" -> vinte e cinco), anything else digit by digit.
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

/// "1234", "1.234", "3,5", "1.234,56", "007" as words. `None` when the text is not a number.
pub fn number_words(s: &str) -> Option<String> {
    let (int_s, frac) = match s.split_once(',') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    if let Some(f) = frac {
        if !all_digits(f) {
            return None;
        }
    }
    let int_words = if all_digits(int_s) && int_s.len() > 1 && int_s.starts_with('0') {
        digits_words(int_s)
    } else if all_digits(int_s) && int_s.len() > 12 {
        digits_words(int_s)
    } else {
        cardinal(int_value(int_s)?)?
    };
    Some(match frac {
        Some(f) => format!("{} vírgula {}", int_words, fraction_words(f)),
        None => int_words,
    })
}

/// "12,50" -> "doze reais e cinquenta centavos". `None` when the text is not an amount.
pub fn currency_words(s: &str) -> Option<String> {
    let (int_s, frac) = match s.split_once(',') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let reais = if all_digits(int_s) && int_s.len() <= 12 { int_s.parse::<u64>().ok()? } else { int_value(int_s)? };
    let cents: u64 = match frac {
        None => 0,
        Some(f) => {
            if !all_digits(f) || f.len() > 2 {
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
    let r = if reais == 1 {
        "um real".to_string()
    } else if reais > 0 && reais % 1_000_000 == 0 {
        format!("{} de reais", cardinal(reais)?)
    } else {
        format!("{} reais", cardinal(reais)?)
    };
    let c = if cents == 1 { "um centavo".to_string() } else { format!("{} centavos", cardinal(cents)?) };
    Some(match (reais, cents) {
        (0, 0) => "zero reais".to_string(),
        (0, _) => c,
        (_, 0) => r,
        _ => format!("{} e {}", r, c),
    })
}

/// 10h30 -> "dez horas e trinta minutos"; hours are feminine ("uma hora", "duas horas").
pub fn time_words(h: u64, m: u64) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    let hours = format!("{} {}", cardinal_fem(h)?, if h == 1 { "hora" } else { "horas" });
    if m == 0 {
        return Some(hours);
    }
    let mins = format!("{} {}", cardinal(m)?, if m == 1 { "minuto" } else { "minutos" });
    Some(format!("{} e {}", hours, mins))
}

/// 22/12/2026 -> "vinte e dois de dezembro de dois mil e vinte e seis"; the first of a month is
/// "primeiro". A two-digit year up to 50 is read as 20yy, above 50 as 19yy. `None` for an
/// impossible date (the caller then reads the numbers separately).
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
    let day = if d == 1 && !plant(16) { "primeiro".to_string() } else { cardinal(d)? };
    Some(format!("{} de {} de {}", day, MONTHS[(m - 1) as usize], cardinal(year)?))
}
