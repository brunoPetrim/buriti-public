//! Numbers, ordinals, dates, times and money as Italian words.
//! Hand-written from the grammar of the language (no dictionary, no external data).
//!
//! Conventions (a native speaker must read them):
//! - thousands are separate words ("duemila trecentoventuno"), the hundreds, tens and units of a
//!   group are ONE word ("trecentoventuno", "centottanta"); a final "tre" after a tens word takes the
//!   accent ("ventitre" is written "ventitr\u{e9}"), inside "mila" it does not ("ventitremila");
//! - "uno" becomes "un" or "una" only where the caller asks for it (`with_gender`);
//! - the fraction after the decimal comma is read as a number when it has one or two digits and no
//!   leading zero, otherwise digit by digit ("zero virgola zero cinque", "uno quattro uno").

use super::plant;

const UNITS: [&str; 20] = [
    "zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "undici", "dodici", "tredici", "quattordici",
    "quindici", "sedici", "diciassette", "diciotto", "diciannove",
];
const TENS: [&str; 10] = ["", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"];
const MONTHS: [&str; 12] = [
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
];
const ORD_SMALL: [&str; 11] = ["", "primo", "secondo", "terzo", "quarto", "quinto", "sesto", "settimo", "ottavo", "nono", "decimo"];

/// The biggest number read as a cardinal (10^15 - 1).
pub const MAX_CARDINAL: u64 = 999_999_999_999_999;

const E_ACUTE: char = '\u{e9}';

/// 0..=99, no accent on "tre".
fn below_100(n: u64) -> String {
    if n < 20 {
        return UNITS[n as usize].to_string();
    }
    let t = TENS[(n / 10) as usize];
    let u = (n % 10) as usize;
    if u == 0 {
        return t.to_string();
    }
    // venti + uno = ventuno, venti + otto = ventotto: the vowel of the tens word falls
    let drop = (u == 1 || u == 8) && !plant(101);
    let mut s = String::new();
    if drop {
        let mut chars = t.chars();
        chars.next_back();
        s.push_str(chars.as_str());
    } else {
        s.push_str(t);
    }
    s.push_str(UNITS[u]);
    s
}

/// 1..=999 as one word, no accent on "tre".
fn group_compound(n: u64) -> String {
    let h = n / 100;
    let r = n % 100;
    let mut hs = String::new();
    if h == 1 {
        hs.push_str("cento");
    } else if h > 1 {
        hs.push_str(UNITS[h as usize]);
        hs.push_str("cento");
    }
    if r == 0 {
        return hs;
    }
    let rs = below_100(r);
    if hs.is_empty() {
        return rs;
    }
    // cento + ottanta = centottanta, cento + otto = centotto, cento + uno = centuno
    if rs.starts_with("ott") || rs.starts_with("un") {
        hs.pop();
    }
    hs.push_str(&rs);
    hs
}

/// "ventitre" -> "ventitr\u{e9}": the accent of a final "tre" that follows something.
fn acc_tre(s: &str) -> String {
    if s != "tre" && s.ends_with("tre") {
        let mut t = s[..s.len() - 1].to_string();
        t.push(E_ACUTE);
        t
    } else {
        s.to_string()
    }
}

/// The number as words ("milleduecentotrentaquattro" is "mille duecentotrentaquattro" here).
/// `None` above `MAX_CARDINAL`.
pub fn cardinal(n: u64) -> Option<String> {
    if n > MAX_CARDINAL {
        return None;
    }
    if n == 0 {
        return Some("zero".to_string());
    }
    let bil = n / 1_000_000_000;
    let mil = (n / 1_000_000) % 1000;
    let th = (n / 1000) % 1000;
    let un = n % 1000;
    let mut parts: Vec<String> = Vec::new();
    if bil > 0 {
        if bil == 1 {
            parts.push("un miliardo".to_string());
        } else {
            // bil < 10^6, so this call has no billions group of its own
            parts.push(format!("{} miliardi", cardinal(bil)?));
        }
    }
    if mil > 0 {
        if mil == 1 {
            parts.push("un milione".to_string());
        } else {
            parts.push(format!("{} milioni", acc_tre(&group_compound(mil))));
        }
    }
    if th > 0 {
        if th == 1 && !plant(102) {
            parts.push("mille".to_string());
        } else {
            parts.push(format!("{}mila", group_compound(th)));
        }
    }
    if un > 0 {
        parts.push(acc_tre(&group_compound(un)));
    }
    Some(parts.join(" "))
}

/// Below one million as ONE word without accents ("duemilatrecentoventuno"), the stem of the ordinals.
fn compound_plain(n: u64) -> Option<String> {
    if n == 0 || n >= 1_000_000 {
        return None;
    }
    let th = n / 1000;
    let un = n % 1000;
    let mut s = String::new();
    if th == 1 {
        s.push_str("mille");
    } else if th > 1 {
        s.push_str(&group_compound(th));
        s.push_str("mila");
    }
    if un > 0 {
        s.push_str(&group_compound(un));
    }
    Some(s)
}

/// "uno" at the end of the words becomes "un" (masculine) or "una" (feminine): "ventun", "una".
pub fn with_gender(words: &str, fem: bool) -> String {
    if words == "uno" {
        return if fem { "una".to_string() } else { "un".to_string() };
    }
    if let Some(head) = words.strip_suffix("uno") {
        // only a real "uno" (ventuno, centouno, "mille uno"), not the end of another word
        if head.ends_with(' ') || head.ends_with('t') || head.ends_with('a') || head.ends_with('o') || head.ends_with('i') {
            return format!("{}{}", head, if fem { "una" } else { "un" });
        }
    }
    words.to_string()
}

/// A string of digits read one by one ("zero cinque").
pub fn digits_words(s: &str) -> String {
    let mut v: Vec<&str> = Vec::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            v.push(UNITS[d as usize]);
        }
    }
    v.join(" ")
}

/// The ordinal ("primo", "undicesimo", "ventitreesimo", "duemillesimo"); feminine on demand. `None`
/// for 0 and from one million up (the caller then reads the cardinal).
pub fn ordinal(n: u64, fem: bool) -> Option<String> {
    if n == 0 {
        return None;
    }
    let masc = if n <= 10 {
        ORD_SMALL[n as usize].to_string()
    } else {
        let base = compound_plain(n)?;
        if base.ends_with("mila") {
            format!("{}millesimo", &base[..base.len() - 4])
        } else if base.ends_with("mille") {
            format!("{}millesimo", &base[..base.len() - 5])
        } else if base.ends_with("tre") || base.ends_with("sei") {
            format!("{}esimo", base)
        } else {
            let mut chars = base.chars();
            chars.next_back();
            format!("{}esimo", chars.as_str())
        }
    };
    if !fem {
        return Some(masc);
    }
    if plant(103) {
        return Some(masc);
    }
    match masc.strip_suffix('o') {
        Some(stem) => Some(format!("{}a", stem)),
        None => Some(masc),
    }
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// The integer part with optional thousands dots ("1.234.567"); `None` if it is not that.
fn int_value(s: &str) -> Option<u64> {
    if all_digits(s) {
        if s.len() > 15 {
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
    if n == 0 || digits.len() > 15 {
        return None;
    }
    digits.parse::<u64>().ok()
}

/// The fractional digits after the comma, see the header.
fn fraction_words(frac: &str) -> String {
    let zeros = frac.chars().take_while(|&c| c == '0').count();
    let rest = &frac[zeros..];
    if rest.is_empty() {
        return digits_words(frac);
    }
    let mut v: Vec<String> = Vec::new();
    for _ in 0..zeros {
        v.push("zero".to_string());
    }
    if rest.len() <= 2 {
        match rest.parse::<u64>().ok().and_then(cardinal) {
            Some(w) => v.push(w),
            None => v.push(digits_words(rest)),
        }
    } else {
        v.push(digits_words(rest));
    }
    v.join(" ")
}

/// Splits "1.234,56", "3,5", "3.14" and "1.234" into (integer text, fraction text).
fn split_decimal(s: &str) -> Option<(String, Option<String>)> {
    if let Some((a, b)) = s.split_once(',') {
        if !all_digits(b) || b.contains('.') {
            return None;
        }
        return Some((a.to_string(), Some(b.to_string())));
    }
    let dots = s.matches('.').count();
    if dots == 0 {
        return Some((s.to_string(), None));
    }
    // thousands separators when every group after the first has exactly three digits
    if int_value(s).is_some() {
        return Some((s.to_string(), None));
    }
    if dots == 1 {
        let (a, b) = s.split_once('.')?;
        if all_digits(a) && all_digits(b) {
            return Some((a.to_string(), Some(b.to_string())));
        }
    }
    None
}

/// "1234", "1.234", "3,5", "3.14", "1.234,56", "007" as words. `None` when the text is not a number.
pub fn number_words(s: &str) -> Option<String> {
    let (int_s, frac) = split_decimal(s)?;
    let int_words = if all_digits(&int_s) && int_s.len() > 1 && int_s.starts_with('0') {
        digits_words(&int_s)
    } else if all_digits(&int_s) && int_s.len() > 15 {
        digits_words(&int_s)
    } else {
        cardinal(int_value(&int_s)?)?
    };
    Some(match frac {
        Some(f) => format!("{} virgola {}", int_words, fraction_words(&f)),
        None => int_words,
    })
}

/// The value of a whole number text (digits with optional thousands dots); `None` otherwise.
pub fn whole_value(s: &str) -> Option<u64> {
    int_value(s)
}

/// "12,50" -> "dodici euro e cinquanta" (`sing`, `plur` are the currency words). `None` when the text
/// is not an amount.
pub fn currency_words(s: &str, sing: &str, plur: &str) -> Option<String> {
    let (int_s, frac) = match s.split_once(',') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let whole = int_value(int_s)?;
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
    let main = if whole == 1 {
        format!("un {}", sing)
    } else if whole > 0 && whole % 1_000_000 == 0 {
        format!("{} di {}", cardinal(whole)?, plur)
    } else {
        format!("{} {}", cardinal(whole)?, plur)
    };
    Some(match (whole, cents) {
        (0, 0) => format!("zero {}", plur),
        (0, c) => {
            if c == 1 {
                "un centesimo".to_string()
            } else {
                format!("{} centesimi", cardinal(c)?)
            }
        }
        (_, 0) => main,
        (_, c) => format!("{} e {}", main, cardinal(c)?),
    })
}

/// 10:30 -> "le dieci e trenta", 1:05 -> "l'una e cinque", 0:00 -> "mezzanotte". `None` for an
/// impossible time.
pub fn time_words(h: u64, m: u64) -> Option<String> {
    if h > 24 || m > 59 {
        return None;
    }
    let hour = match h {
        0 | 24 => "mezzanotte".to_string(),
        1 => "l'una".to_string(),
        _ => format!("le {}", cardinal(h)?),
    };
    if m == 0 {
        return Some(hour);
    }
    if m == 30 {
        return Some(format!("{} e mezza", hour));
    }
    Some(format!("{} e {}", hour, cardinal(m)?))
}

/// 31/12/2026 -> "il trentuno dicembre duemilaventisei"; the first of a month is "il primo", the
/// eighth and the eleventh "l'otto", "l'undici". A two-digit year up to 50 is 20yy, above 50 is
/// 19yy. `None` for an impossible date.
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
    let day = if d == 1 && !plant(104) {
        "il primo".to_string()
    } else if d == 8 || d == 11 {
        format!("l'{}", cardinal(d)?)
    } else {
        format!("il {}", cardinal(d)?)
    };
    let yw = compound_plain(year).or_else(|| cardinal(year))?;
    Some(format!("{} {} {}", day, MONTHS[(m - 1) as usize], yw))
}
