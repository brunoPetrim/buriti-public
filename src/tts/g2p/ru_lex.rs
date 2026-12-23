//! The two hand-written lexicons of the Russian front end.
//!
//! 1. `ru_exceptions.txt` (respellings): `word respelling`, both in lowercase Cyrillic; the respelling is
//!    what the rules read instead of the word (`что што`, `его ево`, `кафе кафэ'`). A `'` right after a vowel
//!    marks the stress. A line that is not two fields is skipped and counted (`lex_errors`), never a panic.
//! 2. `ru_stress.txt` (the stress lexicon): whitespace separated tokens, `#` starts a comment.
//!    - `до'ма`      an exact form: the `'` follows the stressed vowel;
//!    - `кни'г*`     a stem with a FIXED stress: matches the stem followed by any common ending;
//!    - `молод-`     a stem whose stress is on the first vowel of the ending (молодой, молодая, молодого ...):
//!                   the ending must contain a vowel;
//!    A token without a mark is accepted only when it has a single vowel or ё; otherwise it is skipped.
//!
//! WRITTEN FROM THE AUTHOR'S KNOWLEDGE of Russian, no dictionary or espeak-ng data was used.

use std::collections::HashMap;
use std::sync::OnceLock;

const RAW_EXC: &str = include_str!("../data/ru_exceptions.txt");
const RAW_STRESS: &str = include_str!("../data/ru_stress.txt");

/// The endings a stem entry accepts (nouns, adjectives, verbs, participles); the empty ending is handled apart.
const ENDINGS: &[&str] = &[
    "а", "я", "у", "ю", "ы", "и", "е", "о", "ь", "ом", "ем", "ой", "ей", "ою", "ею", "ов", "ев", "ам", "ям", "ами", "ями", "ах", "ях", "ью", "ий", "ый", "ая", "яя", "ое", "ее", "ые", "ие", "ого", "его", "ому", "ему", "ым", "им", "ых", "их", "ую", "юю", "ыми", "ими", "ть", "ться", "л", "ла", "ло", "ли", "лся", "лась", "лось", "лись", "ет", "ёт", "ут", "ют", "ит", "ат", "ят", "ешь", "ёшь", "ишь", "ете", "ёте", "ите", "ется", "ются", "ится", "ятся", "атся", "ешься", "ишься", "ся", "сь", "ал", "ял", "ает", "яет", "ают", "яют", "ай", "яй", "айте", "ая", "ав", "яв", "ащий", "ящий", "ющий", "ший", "вший", "нный", "нная", "нное", "нные", "нного", "нной", "ный", "ная", "ное", "ные", "ного", "ной", "ному", "ным", "ных", "ными", "ном", "ость", "ости", "остью", "остей", "остям", "остях", "ка", "ки", "ке", "ку", "кой", "ик", "ика", "ику", "иком", "ике", "ики", "аю", "яю", "аешь", "яешь", "аем", "яем", "аете", "яете", "ать", "ять", "ала", "яла", "али", "яли", "ало", "яло", "ался", "ялся", "алась", "ялась", "ались", "ялись", "алось", "ялось", "аться", "яться", "ается", "яется", "аются", "яются", "ание", "ания", "анию", "ением", "ение", "ения", "енью", "ней", "нь", "ень", "ня", "ни", "не", "ню", "нем", "ням", "нями", "нях", "ами", "ею", "ую", "ечка", "очка", "ушка", "ок", "ка", "ек", "ец",
];

struct Lex {
    exc: HashMap<String, String>,
    exact: HashMap<String, usize>,
    fixed: HashMap<String, usize>,
    on_end: HashMap<String, ()>,
    errors: Vec<String>,
}

/// Index (in chars) of the apostrophe-marked vowel and the word without the mark.
fn split_mark(tok: &str) -> Option<(String, usize)> {
    let mut out = String::new();
    let mut idx: Option<usize> = None;
    let mut n = 0usize;
    for c in tok.chars() {
        if c == '\'' || c == '\u{301}' {
            if n == 0 || idx.is_some() {
                return None;
            }
            idx = Some(n - 1);
        } else {
            out.push(c);
            n += 1;
        }
    }
    idx.map(|i| (out, i))
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut exc = HashMap::new();
        let mut exact = HashMap::new();
        let mut fixed = HashMap::new();
        let mut on_end = HashMap::new();
        let mut errors = Vec::new();
        for (n, line) in RAW_EXC.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.is_empty() {
                continue;
            }
            if f.len() != 2 {
                errors.push(format!("exceptions line {}: want two fields", n + 1));
                continue;
            }
            exc.entry(f[0].to_string()).or_insert_with(|| f[1].to_string());
        }
        for (n, line) in RAW_STRESS.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            let line = match line.find('#') {
                Some(i) => &line[..i],
                None => line,
            };
            for tok in line.split_whitespace() {
                if let Some(stem) = tok.strip_suffix('*') {
                    match split_mark(stem) {
                        Some((w, i)) => {
                            fixed.entry(w).or_insert(i);
                        }
                        None => match stem.chars().position(|c| c == 'ё') {
                            // a stem with ё needs no mark
                            Some(k) if !stem.contains('\'') => {
                                fixed.entry(stem.to_string()).or_insert(k);
                            }
                            _ => errors.push(format!("stress line {}: bad stem {}", n + 1, tok)),
                        },
                    }
                } else if let Some(stem) = tok.strip_suffix('-') {
                    if stem.is_empty() || stem.contains('\'') {
                        errors.push(format!("stress line {}: bad stem {}", n + 1, tok));
                    } else {
                        on_end.entry(stem.to_string()).or_insert(());
                    }
                } else {
                    match split_mark(tok) {
                        Some((w, i)) => {
                            exact.entry(w).or_insert(i);
                        }
                        None => {
                            // no mark: fine for a word with ё or with a single vowel
                            let ch: Vec<char> = tok.chars().collect();
                            let vs: Vec<usize> = (0..ch.len()).filter(|&k| is_vowel(ch[k])).collect();
                            let yo = ch.iter().position(|&c| c == 'ё');
                            if let Some(k) = yo {
                                exact.entry(tok.to_string()).or_insert(k);
                            } else if vs.len() == 1 {
                                exact.entry(tok.to_string()).or_insert(vs[0]);
                            } else {
                                // an unmarked word of several vowels says nothing about the stress: skipped
                            }
                        }
                    }
                }
            }
        }
        Lex { exc, exact, fixed, on_end, errors }
    })
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я')
}

/// The respelling of a lowercase word (the word with its mark(s) as written in the file).
pub(crate) fn respelling(word: &str) -> Option<&'static str> {
    lex().exc.get(word).map(|s| s.as_str())
}

/// The char index of the stressed vowel of a lowercase word without marks, from the stress lexicon.
pub(crate) fn lookup_stress(word: &str) -> Option<usize> {
    let l = lex();
    if let Some(&i) = l.exact.get(word) {
        return Some(i);
    }
    let ch: Vec<char> = word.chars().collect();
    let n = ch.len();
    // the stem alone (a word that is its own stem)
    if let Some(&i) = l.fixed.get(word) {
        return Some(i);
    }
    let maxcut = 6.min(n.saturating_sub(1));
    for cut in 1..=maxcut {
        let p = n - cut;
        let ending: String = ch[p..].iter().collect();
        if !ENDINGS.contains(&ending.as_str()) {
            continue;
        }
        let stem: String = ch[..p].iter().collect();
        if let Some(&i) = l.fixed.get(&stem) {
            return Some(i);
        }
        if l.on_end.contains_key(&stem) {
            if let Some(k) = ending.chars().position(is_vowel) {
                return Some(p + k);
            }
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn lex_errors() -> &'static [String] {
    &lex().errors
}

#[cfg(test)]
pub(crate) fn lex_counts() -> (usize, usize, usize, usize) {
    let l = lex();
    (l.exc.len(), l.exact.len(), l.fixed.len(), l.on_end.len())
}
