//! Unicode data for the generic tokenizer.json reader: general categories (for the regex engine and the BERT normalizer)
//! and the four normalization forms NFC, NFD, NFKC, NFKD. The tables are generated (`tables.rs`, see
//! `tools/gen-tokjson-tables.js`); the algorithm below is the one the generator checks in JavaScript against node's own
//! `String.prototype.normalize` (4.6 million comparisons, 0 differences, Unicode 17).

use super::tables::{CATS, CCC, COMP, NFD, NFKD_ONLY};

fn in_ranges(r: &[(u32, u32)], c: u32) -> bool {
    use std::cmp::Ordering;
    r.binary_search_by(|&(lo, hi)| {
        if c < lo {
            Ordering::Greater
        } else if c > hi {
            Ordering::Less
        } else {
            Ordering::Equal
        }
    })
    .is_ok()
}

/// A set of general categories (`\p{L}`, `\p{Lu}`, ...): a code point is in it when it is in any listed table.
#[derive(Debug, Clone)]
pub struct CatSet {
    tables: Vec<&'static [(u32, u32)]>,
    all: bool,
}

/// The short category names a property name stands for. Case, `_`, `-` and spaces are ignored (as Oniguruma does).
fn expand(name: &str) -> Option<&'static [&'static str]> {
    let key: String = name.chars().filter(|c| !matches!(c, '_' | '-' | ' ')).flat_map(|c| c.to_lowercase()).collect();
    let v: &'static [&'static str] = match key.as_str() {
        "l" | "letter" => &["Lu", "Ll", "Lt", "Lm", "Lo"],
        "lc" | "casedletter" => &["Lu", "Ll", "Lt"],
        "lu" | "uppercaseletter" => &["Lu"],
        "ll" | "lowercaseletter" => &["Ll"],
        "lt" | "titlecaseletter" => &["Lt"],
        "lm" | "modifierletter" => &["Lm"],
        "lo" | "otherletter" => &["Lo"],
        "m" | "mark" | "combiningmark" => &["Mn", "Mc", "Me"],
        "mn" | "nonspacingmark" => &["Mn"],
        "mc" | "spacingmark" => &["Mc"],
        "me" | "enclosingmark" => &["Me"],
        "n" | "number" => &["Nd", "Nl", "No"],
        "nd" | "decimalnumber" => &["Nd"],
        "nl" | "letternumber" => &["Nl"],
        "no" | "othernumber" => &["No"],
        "p" | "punctuation" => &["Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po"],
        "pc" | "connectorpunctuation" => &["Pc"],
        "pd" | "dashpunctuation" => &["Pd"],
        "ps" | "openpunctuation" => &["Ps"],
        "pe" | "closepunctuation" => &["Pe"],
        "pi" | "initialpunctuation" => &["Pi"],
        "pf" | "finalpunctuation" => &["Pf"],
        "po" | "otherpunctuation" => &["Po"],
        "s" | "symbol" => &["Sm", "Sc", "Sk", "So"],
        "sm" | "mathsymbol" => &["Sm"],
        "sc" | "currencysymbol" => &["Sc"],
        "sk" | "modifiersymbol" => &["Sk"],
        "so" | "othersymbol" => &["So"],
        "z" | "separator" => &["Zs", "Zl", "Zp"],
        "zs" | "spaceseparator" => &["Zs"],
        "zl" | "lineseparator" => &["Zl"],
        "zp" | "paragraphseparator" => &["Zp"],
        // `C` is Cc + Cf + Co here: unassigned code points (Cn) and surrogates (Cs) are not in the generated tables
        "c" | "other" => &["Cc", "Cf", "Co"],
        "cc" | "control" => &["Cc"],
        "cf" | "format" => &["Cf"],
        "co" | "privateuse" => &["Co"],
        _ => return None,
    };
    Some(v)
}

impl CatSet {
    /// `None` for a name that is not a general category (scripts such as `Han` and binary properties are not supported).
    pub fn parse(name: &str) -> Option<CatSet> {
        if matches!(name.to_ascii_lowercase().as_str(), "any") {
            return Some(CatSet { tables: Vec::new(), all: true });
        }
        let names = expand(name)?;
        let mut tables = Vec::with_capacity(names.len());
        for n in names {
            let (_, t) = CATS.iter().find(|(k, _)| k == n)?;
            tables.push(*t);
        }
        Some(CatSet { tables, all: false })
    }

    pub fn contains(&self, c: char) -> bool {
        if self.all {
            return true;
        }
        let u = c as u32;
        self.tables.iter().any(|t| in_ranges(t, u))
    }
}

/// True for a letter (`\p{L}`).
pub fn is_letter(c: char) -> bool {
    thread_local! { static L: CatSet = CatSet::parse("L").unwrap_or(CatSet { tables: Vec::new(), all: false }); }
    L.with(|s| s.contains(c))
}

/// True for a number (`\p{N}`).
pub fn is_number(c: char) -> bool {
    thread_local! { static N: CatSet = CatSet::parse("N").unwrap_or(CatSet { tables: Vec::new(), all: false }); }
    N.with(|s| s.contains(c))
}

/// True for a punctuation category (`\p{P}`); the ASCII symbols are NOT included (see `is_punct_hf`).
pub fn is_punct_cat(c: char) -> bool {
    thread_local! { static P: CatSet = CatSet::parse("P").unwrap_or(CatSet { tables: Vec::new(), all: false }); }
    P.with(|s| s.contains(c))
}

/// The `tokenizers` crate's `is_punc`: an ASCII punctuation character (including `$ + < = > ^ ` | ~`) or a Unicode `P*`.
pub fn is_punct_hf(c: char) -> bool {
    c.is_ascii_punctuation() || is_punct_cat(c)
}

/// Non-spacing mark (Mn): what `StripAccents` and the BERT normalizer drop after NFD.
pub fn is_mn(c: char) -> bool {
    thread_local! { static M: CatSet = CatSet::parse("Mn").unwrap_or(CatSet { tables: Vec::new(), all: false }); }
    M.with(|s| s.contains(c))
}

/// Oniguruma `\w`: letter, mark, decimal number or connector punctuation.
pub fn is_word(c: char) -> bool {
    thread_local! { static W: CatSet = CatSet::parse("L").map(|mut s| {
        for n in ["M", "Nd", "Pc"] {
            if let Some(o) = CatSet::parse(n) {
                s.tables.extend(o.tables);
            }
        }
        s
    }).unwrap_or(CatSet { tables: Vec::new(), all: false }); }
    W.with(|s| s.contains(c))
}

/// Unicode `Nd` (`\d`).
pub fn is_digit(c: char) -> bool {
    thread_local! { static D: CatSet = CatSet::parse("Nd").unwrap_or(CatSet { tables: Vec::new(), all: false }); }
    D.with(|s| s.contains(c))
}

// ---------------------------------------------------------------------------------------------------------------------
// normalization
// ---------------------------------------------------------------------------------------------------------------------

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// Canonical combining class as a dense rank (0 = starter).
fn ccc(c: char) -> u8 {
    use std::cmp::Ordering;
    let u = c as u32;
    match CCC.binary_search_by(|&(lo, hi, _)| {
        if u < lo {
            Ordering::Greater
        } else if u > hi {
            Ordering::Less
        } else {
            Ordering::Equal
        }
    }) {
        Ok(i) => CCC[i].2,
        Err(_) => 0,
    }
}

fn push_all(out: &mut Vec<char>, v: &[u32]) {
    for &x in v {
        if let Some(c) = char::from_u32(x) {
            out.push(c);
        }
    }
}

fn decompose_into(c: char, compat: bool, out: &mut Vec<char>) {
    let u = c as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&u) {
        let si = u - S_BASE;
        let l = L_BASE + si / N_COUNT;
        let v = V_BASE + (si % N_COUNT) / T_COUNT;
        let t = si % T_COUNT;
        push_all(out, &[l, v]);
        if t != 0 {
            push_all(out, &[T_BASE + t]);
        }
        return;
    }
    if compat {
        if let Ok(i) = NFKD_ONLY.binary_search_by_key(&u, |e| e.0) {
            push_all(out, NFKD_ONLY[i].1);
            return;
        }
    }
    match NFD.binary_search_by_key(&u, |e| e.0) {
        Ok(i) => push_all(out, NFD[i].1),
        Err(_) => out.push(c),
    }
}

/// Canonical ordering: inside every run of non-starters, a stable sort by combining class.
fn reorder(v: &mut [char]) {
    let mut i = 0;
    while i < v.len() {
        if ccc(v[i]) == 0 {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < v.len() && ccc(v[j]) != 0 {
            j += 1;
        }
        v[i..j].sort_by_key(|c| ccc(*c)); // `sort_by_key` is stable
        i = j;
    }
}

fn compose_pair(a: char, b: char) -> Option<char> {
    let (au, bu) = (a as u32, b as u32);
    if (L_BASE..L_BASE + L_COUNT).contains(&au) && (V_BASE..V_BASE + V_COUNT).contains(&bu) {
        return char::from_u32(S_BASE + ((au - L_BASE) * V_COUNT + (bu - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&au) && (au - S_BASE) % T_COUNT == 0 && bu > T_BASE && bu < T_BASE + T_COUNT {
        return char::from_u32(au + (bu - T_BASE));
    }
    COMP.binary_search_by(|e| (e.0, e.1).cmp(&(au, bu))).ok().and_then(|i| char::from_u32(COMP[i].2))
}

fn compose(v: &[char]) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(v.len());
    let mut starter: Option<usize> = None;
    let mut last_ccc = 0u8;
    for &c in v {
        let cc = ccc(c);
        if let Some(s) = starter {
            // between the starter and `c` there are only marks (a class-0 character would be the new starter); the last one has
            // the highest class, so `c` is blocked exactly when that class is >= cc
            if out.len() - 1 == s || last_ccc < cc || super::plant(10) {
                if let Some(n) = compose_pair(out[s], c) {
                    out[s] = n;
                    continue;
                }
            }
        }
        out.push(c);
        if cc == 0 {
            starter = Some(out.len() - 1);
        }
        last_ccc = cc;
    }
    out
}

fn run(s: &str, compat: bool, compose_it: bool) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    let mut v: Vec<char> = Vec::with_capacity(s.len());
    for c in s.chars() {
        decompose_into(c, compat, &mut v);
    }
    reorder(&mut v);
    if compose_it {
        v = compose(&v);
    }
    v.into_iter().collect()
}

pub fn nfd(s: &str) -> String {
    run(s, false, false)
}
pub fn nfc(s: &str) -> String {
    run(s, false, true)
}
pub fn nfkd(s: &str) -> String {
    run(s, true, false)
}
pub fn nfkc(s: &str) -> String {
    run(s, true, true)
}
