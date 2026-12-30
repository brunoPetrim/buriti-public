//! The three data files of the Mandarin front end (a72) and what is read from them: words (segmentation and part of speech) and pinyin.
//!
//! The files are downloaded with the voice, not kept in the program (about 7.3 MB):
//! - `jieba_dict.txt`: `jieba/dict.txt` of jieba (MIT, Sun Junyi; the copy of jieba-rs, MIT), lines `word frequency tag`;
//! - `pinyin_phrases.txt`: `pinyin.txt` of phrase-pinyin-data (MIT, mozillazg), lines `phrase: pīn yīn`;
//! - `pinyin_chars.txt`: `pinyin.txt` of pinyin-data (MIT, mozillazg; from the Unihan database of Unicode), lines `U+4E2D: zhōng,zhòng  # 中`.
//!
//! The segmentation is the maximum-probability path of jieba (`Tokenizer.get_DAG`, `calc`, `__cut_DAG`; jieba 0.42.1). NOT ported: the hidden Markov
//! model it uses to guess words that are not in the dictionary (mostly names); here their characters stay separate words. The pinyin of a word is
//! the longest-phrase match of pypinyin (`seg/mmseg.py`), then the first reading of each character.
//!
//! The files are untrusted data: sizes, numbers of rows and the form of each row are checked, and nothing is indexed by a number from them.

use std::collections::HashMap;
use std::path::Path;

use super::zh::plant_kzh;
use super::zh_symbols::{parse_pinyin, Syl};

pub(crate) const WORDS_FILE: &str = "jieba_dict.txt";
pub(crate) const PHRASES_FILE: &str = "pinyin_phrases.txt";
pub(crate) const CHARS_FILE: &str = "pinyin_chars.txt";

const MAX_FILE_BYTES: u64 = 12 << 20;
const MAX_ROWS: usize = 700_000;
const MAX_KEY_BYTES: usize = 255;

struct Row {
    key: u32,
    val: u32,
    key_len: u16,
    val_len: u16,
}

/// A text of `key -> value` rows, sorted by key once; the strings stay in the text of the file.
struct Table {
    text: String,
    rows: Vec<Row>,
}

impl Table {
    /// `split` gives `(key, value)` as slices of the line, `None` for a line to skip.
    fn new(text: String, split: impl Fn(&str) -> Result<Option<(&str, &str)>, String>) -> Result<Table, String> {
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err("a Mandarin dictionary file is too large".to_string());
        }
        let base = text.as_ptr() as usize;
        let mut rows: Vec<Row> = Vec::new();
        for line in text.lines() {
            let Some((k, v)) = split(line)? else { continue };
            if k.is_empty() || k.len() > MAX_KEY_BYTES || v.len() > usize::from(u16::MAX) {
                continue;
            }
            if rows.len() >= MAX_ROWS {
                return Err("a Mandarin dictionary file has too many rows".to_string());
            }
            // both are slices of `text`, which is at most 12 MB
            rows.push(Row { key: (k.as_ptr() as usize - base) as u32, val: (v.as_ptr() as usize - base) as u32, key_len: k.len() as u16, val_len: v.len() as u16 });
        }
        if rows.is_empty() {
            return Err("a Mandarin dictionary file has no rows".to_string());
        }
        // stable: of two rows with the same key the first of the file stays the first
        rows.sort_by(|a, b| slice(&text, a.key, a.key_len).cmp(slice(&text, b.key, b.key_len)));
        Ok(Table { text, rows })
    }

    /// The first row not smaller than `key`: `(some key starts with it, the value of exactly this key)`.
    fn find(&self, key: &str) -> (bool, Option<&str>) {
        let i = self.rows.partition_point(|r| slice(&self.text, r.key, r.key_len) < key);
        match self.rows.get(i) {
            Some(r) => {
                let k = slice(&self.text, r.key, r.key_len);
                (k.starts_with(key), (k == key).then(|| slice(&self.text, r.val, r.val_len)))
            }
            None => (false, None),
        }
    }
}

fn slice(text: &str, at: u32, len: u16) -> &str {
    text.get(at as usize..at as usize + usize::from(len)).unwrap_or("")
}

/// `ZHFrontend.phrases_dict` of misaki, and 地 = de (`load_single_dict`).
const OVERRIDES: &[(&str, &str)] = &[
    ("开户行", "kāi hù háng"),
    ("发卡行", "fà kǎ háng"),
    ("放款行", "fàng kuǎn háng"),
    ("茧行", "jiǎn háng"),
    ("行号", "háng hào"),
    ("各地", "gè dì"),
    ("借还款", "jiè huán kuǎn"),
    ("时间为", "shí jiān wéi"),
    ("为准", "wéi zhǔn"),
    ("色差", "sè chā"),
    ("嗲", "diǎ"),
    ("呗", "bei"),
    ("不", "bù"),
    ("咗", "zuo"),
    ("嘞", "lei"),
    ("掺和", "chān huo"),
];

pub(crate) struct ZhDict {
    words: Table,
    log_total: f64,
    phrases: Table,
    chars: HashMap<char, Box<str>>,
}

fn read(dir: &Path, name: &str) -> Result<String, String> {
    let p = dir.join(name);
    let meta = std::fs::metadata(&p).map_err(|e| format!("cannot open {name}: {e}"))?;
    if !meta.is_file() || meta.len() > MAX_FILE_BYTES {
        return Err(format!("{name} is not a file of the Mandarin voices (or it is too large)"));
    }
    std::fs::read_to_string(&p).map_err(|e| format!("cannot read {name}: {e}"))
}

impl ZhDict {
    pub(crate) fn load(dir: &Path) -> Result<ZhDict, String> {
        ZhDict::from_texts(read(dir, WORDS_FILE)?, read(dir, PHRASES_FILE)?, &read(dir, CHARS_FILE)?)
    }

    pub(crate) fn from_texts(words: String, phrases: String, chars: &str) -> Result<ZhDict, String> {
        let words = Table::new(words, |l| {
            let l = l.trim_start_matches('\u{feff}').trim();
            if l.is_empty() {
                return Ok(None);
            }
            let (w, rest) = l.split_once(' ').ok_or("a row of jieba_dict.txt is not 'word frequency tag'")?;
            freq_of(rest).ok_or("a row of jieba_dict.txt has no frequency")?;
            Ok(Some((w, rest)))
        })?;
        let total: u64 = words.rows.iter().filter_map(|r| freq_of(slice(&words.text, r.val, r.val_len))).map(u64::from).sum();
        let phrases = Table::new(phrases, |l| {
            let l = l.trim_start_matches('\u{feff}').split('#').next().unwrap_or("").trim();
            let Some((k, v)) = l.split_once(':') else { return Ok(None) };
            let (k, v) = (k.trim(), v.trim());
            // a phrase with a comma inside has fewer readings than characters: it never matches inside a word
            Ok((k.chars().count() == v.split_whitespace().count()).then_some((k, v)))
        })?;
        let mut map: HashMap<char, Box<str>> = HashMap::new();
        if chars.len() as u64 > MAX_FILE_BYTES {
            return Err("pinyin_chars.txt is too large".to_string());
        }
        for l in chars.lines() {
            let l = l.trim_start_matches('\u{feff}').split('#').next().unwrap_or("").trim();
            let Some((code, readings)) = l.split_once(':') else { continue };
            let c = code.trim().strip_prefix("U+").and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32).ok_or("a row of pinyin_chars.txt does not start with a character code")?;
            let first = readings.split(',').next().unwrap_or("").trim();
            if !first.is_empty() && first.len() <= 16 {
                map.entry(c).or_insert_with(|| first.into());
            }
        }
        if map.is_empty() {
            return Err("pinyin_chars.txt has no rows".to_string());
        }
        if !plant_kzh(18) {
            // planted: 地 keeps the first reading of the file (di4)
            map.insert('地', "de".into());
        }
        Ok(ZhDict { words, log_total: (total.max(1) as f64).ln(), phrases, chars: map })
    }

    /// The frequency of a word; `None` when it is not one (or its frequency is 0, as jieba treats it).
    fn freq(&self, w: &str) -> Option<u32> {
        self.words.find(w).1.and_then(freq_of).filter(|&f| f > 0)
    }

    fn tag(&self, w: &str) -> &str {
        self.words.find(w).1.and_then(|v| v.split_whitespace().nth(1)).unwrap_or("x")
    }

    /// The words of a run of Chinese characters with their part of speech (`x` = not in the dictionary).
    pub(crate) fn cut(&self, run: &str) -> Vec<(String, String)> {
        self.cut_words(run).into_iter().map(|w| (w.to_string(), self.tag(w).to_string())).collect()
    }

    fn cut_words<'a>(&self, run: &'a str) -> Vec<&'a str> {
        // the byte where each character starts, and the end
        let at: Vec<usize> = run.char_indices().map(|(i, _)| i).chain(std::iter::once(run.len())).collect();
        let n = at.len() - 1;
        let mut route: Vec<(f64, usize)> = vec![(0.0, 0); n + 1];
        for k in (0..n).rev() {
            // `max` over the tuples (score, end): of equal scores the longest word
            let mut best: Option<(f64, usize)> = None;
            for end in k..n {
                let w = &run[at[k]..at[end + 1]];
                let (prefix, val) = self.words.find(w);
                if !prefix {
                    break;
                }
                if let Some(f) = val.and_then(freq_of).filter(|&f| f > 0) {
                    let score = f64::from(f).ln() - self.log_total + route[end + 1].0;
                    if best.map_or(true, |(s, _)| score >= s) && !(plant_kzh(11) && end > k) {
                        // planted: only words of one character
                        best = Some((score, end));
                    }
                }
            }
            route[k] = best.unwrap_or((-self.log_total + route[k + 1].0, k));
        }
        let mut out = Vec::new();
        let mut k = 0;
        while k < n {
            let end = route[k].1;
            out.push(&run[at[k]..at[end + 1]]);
            k = end + 1;
        }
        out
    }

    /// `ToneSandhi._split_word`: a word cut in two at its shortest part (`jieba.cut_for_search`). The second part may be empty. When the shortest part
    /// is not at the start, the source takes it off the END (`word[:-len(first)]`): kept as it is.
    pub(crate) fn split_word(&self, word: &str) -> (String, String) {
        let mut parts: Vec<String> = Vec::new();
        for w in self.cut_words(word) {
            let c: Vec<char> = w.chars().collect();
            for size in [2usize, 3] {
                if c.len() > size {
                    parts.extend(c.windows(size).map(|g| g.iter().collect::<String>()).filter(|g| self.freq(g).is_some()));
                }
            }
            parts.push(w.to_string());
        }
        parts.sort_by_key(|p| p.chars().count()); // stable
        let Some(first) = parts.first() else { return (word.to_string(), String::new()) };
        if let Some(rest) = word.strip_prefix(first.as_str()) {
            return (first.clone(), rest.to_string());
        }
        let c: Vec<char> = word.chars().collect();
        let keep = c.len() - first.chars().count();
        (c[..keep].iter().collect(), first.clone())
    }

    /// The syllables of a word, one for each character (`lazy_pinyin` with `INITIALS` and `FINALS_TONE3`).
    pub(crate) fn pinyin(&self, word: &str) -> Vec<Syl> {
        let mut out = Vec::new();
        let mut rest = word;
        while !rest.is_empty() {
            let mut hit: Option<(usize, &str)> = None;
            for (i, c) in rest.char_indices() {
                let end = i + c.len_utf8();
                let key = &rest[..end];
                let own = OVERRIDES.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
                let own_prefix = OVERRIDES.iter().any(|(k, _)| k.starts_with(key));
                let (prefix, val) = if plant_kzh(5) { (false, None) } else { self.phrases.find(key) }; // planted: no phrases, only characters
                if let Some(v) = own.or(val) {
                    hit = Some((end, v));
                }
                if !prefix && !own_prefix {
                    break;
                }
            }
            match hit {
                Some((end, readings)) => {
                    out.extend(rest[..end].chars().zip(readings.split_whitespace()).map(|(c, r)| parse_pinyin(c, r)));
                    rest = &rest[end..];
                }
                None => {
                    let c = rest.chars().next().unwrap_or(' ');
                    out.push(parse_pinyin(c, self.chars.get(&c).map_or("", |r| &**r)));
                    rest = &rest[c.len_utf8()..];
                }
            }
        }
        out
    }
}

fn freq_of(rest: &str) -> Option<u32> {
    rest.split_whitespace().next()?.parse().ok()
}
