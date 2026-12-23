//! The built-in dictionary of the Japanese front end: words and compounds written with kanji
//! (and the okurigana forms of the commonest verbs and adjectives) with their reading in kana,
//! plus the single-character fallback readings of the commonest kanji. The file is hand-written
//! (see `data/ja_exceptions.txt`).
//!
//! Format: one entry per line, `surface reading [tag]` (any whitespace between); `#` starts a
//! comment. The reading is kana (hiragana, katakana, the prolonged sound mark); `は`/`へ` inside a
//! reading are read literally (write `わ` / `え` for a particle reading inside a word, as in
//! こんにちわ). Tags expand a dictionary form into the stems the text can show:
//!   `v1`  ichidan verb (食べる -> 食べ, 食べる),
//!   `v5k v5g v5s v5t v5n v5b v5m v5r v5u` godan verbs by the final kana (the five stems and the
//!   sound-change stem: 書か 書き 書く 書け 書こ 書い),
//!   `v5ks` the verb 行く (sound-change stem 行っ),
//!   `adj` i-adjective (高い -> 高い, 高く, 高かっ, 高けれ, 高さ).
//! A malformed line is skipped and counted (`lex_errors`), never a panic.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const RAW: &str = include_str!("../data/ja_exceptions.txt");

struct Lex {
    map: HashMap<String, String>,
    first: HashSet<char>,
    max_len: usize,
    errors: Vec<String>,
    single_kanji: usize,
}

fn is_reading_char(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FA}' | '\u{30FC}')
}

/// (a, i, u, e, o stems, sound-change stem) of the godan tags.
fn godan_row(tag: &str) -> Option<([char; 5], char)> {
    let r = match tag {
        "v5k" => (['か', 'き', 'く', 'け', 'こ'], 'い'),
        "v5ks" => (['か', 'き', 'く', 'け', 'こ'], 'っ'),
        "v5g" => (['が', 'ぎ', 'ぐ', 'げ', 'ご'], 'い'),
        "v5s" => (['さ', 'し', 'す', 'せ', 'そ'], 'し'),
        "v5t" => (['た', 'ち', 'つ', 'て', 'と'], 'っ'),
        "v5n" => (['な', 'に', 'ぬ', 'ね', 'の'], 'ん'),
        "v5b" => (['ば', 'び', 'ぶ', 'べ', 'ぼ'], 'ん'),
        "v5m" => (['ま', 'み', 'む', 'め', 'も'], 'ん'),
        "v5r" => (['ら', 'り', 'る', 'れ', 'ろ'], 'っ'),
        "v5u" => (['わ', 'い', 'う', 'え', 'お'], 'っ'),
        _ => return None,
    };
    Some(r)
}

/// The entries a tagged line stands for (surface, reading); empty when the line does not fit the tag.
fn expand(surface: &str, reading: &str, tag: &str) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = Vec::new();
    let s: Vec<char> = surface.chars().collect();
    let r: Vec<char> = reading.chars().collect();
    if s.len() < 2 || r.len() < 2 {
        return v;
    }
    let ss: String = s.iter().collect();
    let rr: String = r.iter().collect();
    if tag == "v1" {
        if s[s.len() - 1] != 'る' || r[r.len() - 1] != 'る' {
            return v;
        }
        let sstem: String = s[..s.len() - 1].iter().collect();
        let rstem: String = r[..r.len() - 1].iter().collect();
        v.push((sstem, rstem));
        v.push((ss, rr));
        return v;
    }
    if tag == "adj" {
        if s[s.len() - 1] != 'い' || r[r.len() - 1] != 'い' {
            return v;
        }
        let sstem: String = s[..s.len() - 1].iter().collect();
        let rstem: String = r[..r.len() - 1].iter().collect();
        for end in ["い", "く", "かっ", "けれ", "さ"] {
            v.push((format!("{}{}", sstem, end), format!("{}{}", rstem, end)));
        }
        return v;
    }
    if let Some((row, onbin)) = godan_row(tag) {
        if s[s.len() - 1] != row[2] || r[r.len() - 1] != row[2] {
            return v;
        }
        let sstem: String = s[..s.len() - 1].iter().collect();
        let rstem: String = r[..r.len() - 1].iter().collect();
        for k in row.iter() {
            v.push((format!("{}{}", sstem, k), format!("{}{}", rstem, k)));
        }
        v.push((format!("{}{}", sstem, onbin), format!("{}{}", rstem, onbin)));
        return v;
    }
    v
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut map: HashMap<String, String> = HashMap::new();
        let mut explicit: HashSet<String> = HashSet::new();
        let mut errors: Vec<String> = Vec::new();
        for (n, line) in RAW.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            let mut parts = line.split_whitespace();
            let surface = match parts.next() {
                Some(x) => x,
                None => continue,
            };
            let reading = match parts.next() {
                Some(x) => x,
                None => {
                    errors.push(format!("line {}: no reading", n + 1));
                    continue;
                }
            };
            let tag = parts.next().unwrap_or("");
            if parts.next().is_some() {
                errors.push(format!("line {}: too many fields", n + 1));
                continue;
            }
            if !reading.chars().all(is_reading_char) {
                errors.push(format!("line {}: the reading of {} is not kana", n + 1, surface));
                continue;
            }
            if tag.is_empty() {
                if !explicit.insert(surface.to_string()) {
                    errors.push(format!("line {}: duplicate word {}", n + 1, surface));
                    continue;
                }
                map.insert(surface.to_string(), reading.to_string());
            } else {
                let list = expand(surface, reading, tag);
                if list.is_empty() {
                    errors.push(format!("line {}: the tag {} does not fit {}", n + 1, tag, surface));
                    continue;
                }
                for (s, r) in list {
                    // an explicit entry of the same surface wins over a generated one
                    if !explicit.contains(&s) {
                        map.entry(s).or_insert(r);
                    }
                }
            }
        }
        let mut first: HashSet<char> = HashSet::new();
        let mut max_len = 1usize;
        let mut single_kanji = 0usize;
        for k in map.keys() {
            let cs = k.chars().count();
            if cs > max_len {
                max_len = cs;
            }
            if let Some(c) = k.chars().next() {
                first.insert(c);
            }
            if cs == 1 {
                single_kanji += 1;
            }
        }
        Lex { map, first, max_len: max_len.min(12), errors, single_kanji }
    })
}

/// The reading of exactly this word.
#[allow(dead_code)]
pub(crate) fn lookup(word: &str) -> Option<&'static str> {
    lex().map.get(word).map(|s| s.as_str())
}

/// The longest dictionary entry that starts at `start` in `run`: (length in characters, reading).
pub(crate) fn longest(run: &[char], start: usize) -> Option<(usize, &'static str)> {
    let l = lex();
    if start >= run.len() || !l.first.contains(&run[start]) {
        return None;
    }
    let maxl = l.max_len.min(run.len() - start);
    let mut key = String::new();
    for len in (1..=maxl).rev() {
        key.clear();
        key.extend(run[start..start + len].iter());
        if let Some(v) = l.map.get(key.as_str()) {
            return Some((len, v.as_str()));
        }
    }
    None
}

/// The problems found while reading the file (empty when the file is well formed).
#[cfg(test)]
pub(crate) fn lex_errors() -> &'static [String] {
    &lex().errors
}

/// How many entries the dictionary has (after the expansion of the verb and adjective tags).
#[cfg(test)]
pub(crate) fn lex_len() -> usize {
    lex().map.len()
}

/// How many single-character entries (the fallback readings of single kanji) there are.
#[allow(dead_code)]
pub(crate) fn single_char_len() -> usize {
    lex().single_kanji
}
