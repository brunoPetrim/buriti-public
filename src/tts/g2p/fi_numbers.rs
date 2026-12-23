//! Finnish number words: cardinals (nominative), ordinals, digit-by-digit reading and the month names.
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a number below 1000 is ONE word (`kaksisataakolmekymmentäneljä`); the thousands group is a word of
//!   its own (`kaksituhatta kaksikymmentäkuusi`), as are the groups of millions (`kaksi miljoonaa`);
//!   `JOIN_THOUSANDS` joins the thousands to the rest (the official spelling) instead;
//! - the nominative is used everywhere (`viisi euroa`: the unit is in the partitive, the number is not);
//! - ordinals are written in the nominative; every part of a compound is an ordinal
//!   (`kahdeskymmenesensimmäinen`).

use super::fi_rules::plant_fi;

/// Join the thousands group and the rest into one word (`kaksituhattakaksikymmentäkuusi`).
pub(crate) const JOIN_THOUSANDS: bool = false;

/// Numbers at or above this are not read as a cardinal (digit by digit instead).
pub(crate) const CARDINAL_LIMIT: u64 = 1_000_000_000_000_000;

const UNITS: [&str; 10] = ["nolla", "yksi", "kaksi", "kolme", "nelj\u{e4}", "viisi", "kuusi", "seitsem\u{e4}n", "kahdeksan", "yhdeks\u{e4}n"];

/// The ordinal in compound position: `yhdes`, `kahdes`, `kolmas` ...
const ORD_COMB: [&str; 10] = ["nollas", "yhdes", "kahdes", "kolmas", "nelj\u{e4}s", "viides", "kuudes", "seitsem\u{e4}s", "kahdeksas", "yhdeks\u{e4}s"];

const MONTHS: [&str; 12] = [
    "tammikuuta",
    "helmikuuta",
    "maaliskuuta",
    "huhtikuuta",
    "toukokuuta",
    "kes\u{e4}kuuta",
    "hein\u{e4}kuuta",
    "elokuuta",
    "syyskuuta",
    "lokakuuta",
    "marraskuuta",
    "joulukuuta",
];

/// The month name in the partitive (`joulukuuta`); `None` outside 1..=12.
pub(crate) fn month_name(m: u32) -> Option<&'static str> {
    if (1..=12).contains(&m) {
        Some(MONTHS[(m - 1) as usize])
    } else {
        None
    }
}

/// The word of one digit (`nolla` ... `yhdeks\u{e4}n`).
pub(crate) fn digit_word(d: u32) -> &'static str {
    UNITS[(d % 10) as usize]
}

/// Every digit of `s` read alone, separated by a space; other characters are skipped.
pub(crate) fn digits(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(UNITS[d as usize]);
        }
    }
    out
}

/// 1..=999 as one word (the empty string for 0).
pub(crate) fn below_thousand(n: u32) -> String {
    let n = n % 1000;
    let h = (n / 100) as usize;
    let r = n % 100;
    let mut s = String::new();
    if h == 1 {
        if plant_fi(21) {
            s.push_str("yksisataa");
        } else {
            s.push_str("sata");
        }
    } else if h > 1 {
        s.push_str(UNITS[h]);
        s.push_str("sataa");
    }
    match r {
        0 => {}
        1..=9 => s.push_str(UNITS[r as usize]),
        10 => s.push_str("kymmenen"),
        11..=19 => {
            s.push_str(UNITS[(r - 10) as usize]);
            s.push_str("toista");
        }
        _ => {
            let t = (r / 10) as usize;
            let u = (r % 10) as usize;
            s.push_str(UNITS[t]);
            s.push_str("kymmentä");
            if u > 0 {
                s.push_str(UNITS[u]);
            }
        }
    }
    s
}

fn big(parts: &mut Vec<String>, g: u32, one: &str, many: &str) {
    if g == 1 {
        parts.push(one.to_string());
    } else if g > 1 {
        parts.push(format!("{} {}", below_thousand(g), many));
    }
}

/// The cardinal in the nominative; `None` from 10^15 up.
pub(crate) fn cardinal(n: u64) -> Option<String> {
    if n >= CARDINAL_LIMIT {
        return None;
    }
    if n == 0 {
        return Some("nolla".to_string());
    }
    let g0 = (n % 1000) as u32;
    let g1 = ((n / 1000) % 1000) as u32;
    let g2 = ((n / 1_000_000) % 1000) as u32;
    let g3 = ((n / 1_000_000_000) % 1000) as u32;
    let g4 = ((n / 1_000_000_000_000) % 1000) as u32;
    let mut parts: Vec<String> = Vec::new();
    big(&mut parts, g4, "biljoona", "biljoonaa");
    big(&mut parts, g3, "miljardi", "miljardia");
    big(&mut parts, g2, "miljoona", "miljoonaa");
    let thou = if g1 == 1 {
        if plant_fi(22) {
            "yksituhatta".to_string()
        } else {
            "tuhat".to_string()
        }
    } else if g1 > 1 {
        format!("{}tuhatta", below_thousand(g1))
    } else {
        String::new()
    };
    let small = below_thousand(g0);
    if JOIN_THOUSANDS {
        let j = format!("{}{}", thou, small);
        if !j.is_empty() {
            parts.push(j);
        }
    } else {
        if !thou.is_empty() {
            parts.push(thou);
        }
        if !small.is_empty() {
            parts.push(small);
        }
    }
    Some(parts.join(" "))
}

/// An ordinal below 1000. `last` is true when the number ends here (1 is `ensimmäinen` and 2 is
/// `toinen` only then; inside a compound they are `yhdes` and `kahdes`).
fn ord_small(n: u32, last: bool) -> String {
    let n = n % 1000;
    let h = (n / 100) as usize;
    let r = n % 100;
    let mut s = String::new();
    if h > 0 {
        if h > 1 {
            s.push_str(ORD_COMB[h]);
        }
        s.push_str("sadas");
    }
    match r {
        0 => {}
        1..=9 => {
            if last && r == 1 {
                s.push_str("ensimm\u{e4}inen");
            } else if last && r == 2 {
                if plant_fi(23) {
                    s.push_str("kahdes");
                } else {
                    s.push_str("toinen");
                }
            } else {
                s.push_str(ORD_COMB[r as usize]);
            }
        }
        10 => s.push_str("kymmenes"),
        11..=19 => {
            s.push_str(ORD_COMB[(r - 10) as usize]);
            s.push_str("toista");
        }
        _ => {
            let t = (r / 10) as usize;
            let u = (r % 10) as usize;
            s.push_str(ORD_COMB[t]);
            s.push_str("kymmenes");
            if u == 1 && last {
                s.push_str("ensimm\u{e4}inen");
            } else if u == 2 && last {
                s.push_str("toinen");
            } else if u > 0 {
                s.push_str(ORD_COMB[u]);
            }
        }
    }
    s
}

/// The ordinal in the nominative (`kolmas`, `kahdeskymmenesensimmäinen`); `None` above 999 999.
pub(crate) fn ordinal(n: u64) -> Option<String> {
    if n == 0 {
        return Some("nollas".to_string());
    }
    if n > 999_999 {
        return None;
    }
    let t = (n / 1000) as u32;
    let r = (n % 1000) as u32;
    if t == 0 {
        return Some(ord_small(r, true));
    }
    let mut s = String::new();
    if t > 1 {
        s.push_str(&ord_small(t, false));
    }
    s.push_str("tuhannes");
    if r > 0 {
        s.push_str(&ord_small(r, true));
    }
    Some(s)
}
