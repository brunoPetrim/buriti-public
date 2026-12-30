//! Mandarin syllables (a72): a pinyin reading -> initial, final and tone -> the symbols of Kokoro v1.1-zh (one bopomofo letter or Chinese character
//! for each part, then the tone as a digit).
//!
//! The table is `ZH_MAP` of misaki (`misaki/zh_frontend.py`, revision fba1236595f2d2bf21d414ba6e57d25256afada3, Apache 2.0, adapted from
//! PaddleSpeech, Apache 2.0). The split into initial and final is the strict one of pypinyin (MIT, `style/_utils.py`, `contrib`/`standard.py`), rewritten.

use super::zh::plant_kzh;

/// What the maker writes for something without a symbol; it is not in the vocabulary, so the engine counts it as dropped.
pub(crate) const UNKNOWN: char = '❓';

/// One syllable. An empty initial and final: a character without a known reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Syl {
    pub ini: &'static str,
    /// The full final (`uei`, `iou`, `uen`; ü is `v`; `ii` after z c s, `iii` after zh ch sh r).
    pub fin: &'static str,
    /// 1 to 4; 5 is the neutral tone; 0 when there is no reading.
    pub tone: u8,
    /// The syllable ends in the r of 儿 (erhua).
    pub r: bool,
}

const INITIALS: &[(&str, char)] = &[
    ("zh", 'ㄓ'), ("ch", 'ㄔ'), ("sh", 'ㄕ'), ("b", 'ㄅ'), ("p", 'ㄆ'), ("m", 'ㄇ'), ("f", 'ㄈ'), ("d", 'ㄉ'), ("t", 'ㄊ'), ("n", 'ㄋ'), ("l", 'ㄌ'),
    ("g", 'ㄍ'), ("k", 'ㄎ'), ("h", 'ㄏ'), ("j", 'ㄐ'), ("q", 'ㄑ'), ("x", 'ㄒ'), ("r", 'ㄖ'), ("z", 'ㄗ'), ("c", 'ㄘ'), ("s", 'ㄙ'),
];

const FINALS: &[(&str, char)] = &[
    ("a", 'ㄚ'), ("o", 'ㄛ'), ("e", 'ㄜ'), ("ie", 'ㄝ'), ("ai", 'ㄞ'), ("ei", 'ㄟ'), ("ao", 'ㄠ'), ("ou", 'ㄡ'), ("an", 'ㄢ'), ("en", 'ㄣ'), ("ang", 'ㄤ'), ("eng", 'ㄥ'),
    ("er", 'ㄦ'), ("i", 'ㄧ'), ("u", 'ㄨ'), ("v", 'ㄩ'), ("ii", 'ㄭ'), ("iii", '十'), ("ve", '月'), ("ia", '压'), ("ian", '言'), ("iang", '阳'), ("iao", '要'), ("in", '阴'),
    ("ing", '应'), ("iong", '用'), ("iou", '又'), ("ong", '中'), ("ua", '穵'), ("uai", '外'), ("uan", '万'), ("uang", '王'), ("uei", '为'), ("uen", '文'), ("ueng", '瓮'),
    ("uo", '我'), ("van", '元'), ("vn", '云'),
    // syllables without a vowel (嗯 is `n` + `n` in the maker's front end)
    ("n", 'ㄋ'), ("m", 'ㄇ'),
];

fn symbol(table: &[(&str, char)], key: &str) -> char {
    table.iter().find(|(k, _)| *k == key).map_or(UNKNOWN, |(_, c)| *c)
}

/// A vowel with its tone mark -> the vowel and the tone.
fn unmark(c: char) -> Option<(char, u8)> {
    const MARKS: &[(char, &str)] = &[('a', "āáǎà"), ('e', "ēéěè"), ('i', "īíǐì"), ('o', "ōóǒò"), ('u', "ūúǔù"), ('v', "ǖǘǚǜ"), ('n', "\u{0}ńňǹ"), ('m', "\u{0}ḿ\u{0}\u{0}")];
    MARKS.iter().find_map(|(v, marked)| marked.chars().position(|m| m == c).map(|t| (*v, t as u8 + 1)))
}

/// Letters (ü as `v`, ê as `ê`) and tone of a reading written with tone marks.
fn letters(reading: &str) -> (String, u8) {
    let (mut s, mut tone) = (String::new(), 5u8);
    for c in reading.trim().chars() {
        match c {
            '\u{304}' => tone = 1,
            '\u{301}' => tone = 2,
            '\u{30c}' => tone = 3,
            '\u{300}' => tone = 4,
            'ü' => s.push('v'),
            'ế' => {
                s.push('ê');
                tone = 2;
            }
            'ề' => {
                s.push('ê');
                tone = 4;
            }
            c => match unmark(c) {
                Some((v, t)) => {
                    s.push(v);
                    tone = t;
                }
                None => s.push(c),
            },
        }
    }
    (s, tone)
}

/// `convert_finals` and `get_initials(strict)` of pypinyin on letters without tone: `(initial, final)`.
fn split(s: &str) -> (&'static str, String) {
    let zero = |f: String| ("", f);
    if let Some(rest) = s.strip_prefix('y') {
        return zero(match rest.chars().next() {
            Some('u') => format!("v{}", &rest[1..]),
            Some('i') => rest.to_string(),
            // yo (哟): pypinyin leaves "yo", which has no symbol; the nearest final is used
            Some('o') if rest == "o" => "iou".to_string(),
            _ => format!("i{rest}"),
        });
    }
    if let Some(rest) = s.strip_prefix('w') {
        return zero(if rest.starts_with('u') { rest.to_string() } else { format!("u{rest}") });
    }
    let Some(ini) = INITIALS.iter().map(|(k, _)| *k).find(|k| s.starts_with(*k) && s.len() > k.len()) else {
        return zero(s.to_string());
    };
    let f = &s[ini.len()..];
    let f = match (ini, f) {
        ("j" | "q" | "x", f) if f.starts_with('u') && !plant_kzh(6) => format!("v{}", &f[1..]), // planted: ju is read as written, with u
        (_, "iu") => "iou".to_string(),
        (_, "ui") => "uei".to_string(),
        (_, "un") => "uen".to_string(),
        ("z" | "c" | "s", "i") => "ii".to_string(),
        ("zh" | "ch" | "sh" | "r", "i") if !plant_kzh(7) => "iii".to_string(), // planted: the vowel of shi is the one of xi
        (_, f) => f.to_string(),
    };
    (ini, f)
}

/// The syllable of the character `c` with this reading (`zhōng`; an empty reading gives a syllable without symbols).
pub(crate) fn parse_pinyin(c: char, reading: &str) -> Syl {
    if c == '嗯' {
        return Syl { ini: "n", fin: "n", tone: 2, r: false }; // fixed by the maker's front end
    }
    let (s, tone) = letters(reading);
    if s.is_empty() {
        return Syl { ini: "", fin: "", tone: 0, r: false };
    }
    let (ini, fin) = match s.as_str() {
        "ê" => ("", "ie".to_string()), // the sound ㄝ was made for
        "r" => ("", "er".to_string()),
        "ng" | "n" | "hng" => ("", "n".to_string()),
        "m" | "hm" => ("", "m".to_string()),
        s => split(s),
    };
    match FINALS.iter().find(|(k, _)| *k == fin) {
        Some((k, _)) => Syl { ini, fin: k, tone, r: false },
        None => Syl { ini, fin: "", tone: 0, r: false },
    }
}

/// The symbols of a word: `ㄓ中1ㄍ我2` for zhong1 guo2.
pub(crate) fn symbols(syls: &[Syl]) -> String {
    let mut out = String::new();
    for s in syls {
        if s.fin.is_empty() {
            out.push(UNKNOWN);
            continue;
        }
        if !s.ini.is_empty() {
            out.push(symbol(INITIALS, s.ini));
        }
        if s.r && s.fin == "e" && !out.is_empty() {
            out.push('ㄦ'); // 歌儿: `_eR` becomes `_er`
        } else {
            out.push(symbol(FINALS, s.fin));
            if s.r {
                out.push('R');
            }
        }
        out.push(char::from(b'0' + s.tone.min(5)));
    }
    out
}
