//! The pronunciation dictionary of the English front end and the lookup with its fallbacks.
//!
//! The dictionary is the voice-model maker's own data (about 125,000 lowercase words written in
//! the model's symbols). It is NOT part of the repository: it is a downloaded file
//! (`cmu_misaki_us.json`, a JSON object `word -> symbols`) that sits in the voice-model folder
//! and is loaded at run time by `EnDict::load`. The file is untrusted data: its size, the number
//! of entries, the keys and the symbols are checked before anything is used.
//!
//! Lookup order for a word: exact entry; possessive 's; plural -s/-es/-ies; past -ed/-ied; -ing;
//! -ly and -ness; the parts of a hyphenated word; two dictionary words glued together; the
//! letter-to-sound rules of `en_rules`.

#![allow(dead_code)]

use super::en_rules;
use super::en_symbols::{all_in_vocab, intern_str};
use super::Phone;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// A dictionary file above this size is refused.
pub const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// A dictionary with more entries than this is refused.
pub const MAX_ENTRIES: usize = 200_000;
const MAX_KEY_CHARS: usize = 64;
const MAX_VALUE_CHARS: usize = 64;

pub struct EnDict {
    map: HashMap<String, String>,
    skipped: usize,
}

fn key_ok(k: &str) -> bool {
    !k.is_empty() && k.chars().count() <= MAX_KEY_CHARS && k.chars().all(|c| c.is_ascii_lowercase() || c == '\'' || c == '-')
}

fn demote(s: &str) -> String {
    s.replace('\u{02C8}', "\u{02CC}")
}

fn add_s(b: &str) -> String {
    let last = b.chars().last().unwrap_or('a');
    let suffix = if super::plant(4104) {
        "z"
    } else if "szʃʒʧʤ".contains(last) {
        "\u{1D7B}z"
    } else if "ptkfθ".contains(last) {
        "s"
    } else {
        "z"
    };
    format!("{}{}", b, suffix)
}

fn add_past(b: &str) -> String {
    let last = b.chars().last().unwrap_or('a');
    let suffix = if "td".contains(last) {
        "\u{1D7B}d"
    } else if "pkfsʃʧθ".contains(last) {
        "t"
    } else {
        "d"
    };
    format!("{}{}", b, suffix)
}

fn is_vowel_letter(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Is the base a consonant-vowel-consonant ending ("bak", "mak")? Then a final e was probably dropped.
fn cvc(b: &str) -> bool {
    let x = b.as_bytes();
    let n = x.len();
    n >= 3 && !is_vowel_letter(x[n - 1]) && is_vowel_letter(x[n - 2]) && !is_vowel_letter(x[n - 3]) && !matches!(x[n - 1], b'w' | b'x' | b'y')
}

fn doubled(b: &str) -> bool {
    let x = b.as_bytes();
    let n = x.len();
    n >= 3 && x[n - 1] == x[n - 2] && !is_vowel_letter(x[n - 1])
}

impl EnDict {
    /// An empty dictionary (every word then goes to the rules).
    pub fn empty() -> EnDict {
        EnDict { map: HashMap::new(), skipped: 0 }
    }

    /// A dictionary from (word, symbols) pairs; the pairs go through the same checks as the file.
    pub fn from_pairs(pairs: &[(&str, &str)]) -> Result<EnDict, String> {
        let mut map: HashMap<String, String> = HashMap::new();
        let mut skipped = 0;
        for (k, v) in pairs {
            if !key_ok(k) {
                return Err("the dictionary has a key that is not a lowercase word".to_string());
            }
            if v.is_empty() || v.chars().count() > MAX_VALUE_CHARS || !all_in_vocab(v) {
                skipped += 1;
                continue;
            }
            map.insert((*k).to_string(), (*v).to_string());
        }
        Ok(EnDict { map, skipped })
    }

    /// Reads the JSON text of the dictionary (an object `word -> symbols`).
    pub fn from_json(text: &str) -> Result<EnDict, String> {
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err("the dictionary file is too large".to_string());
        }
        let raw: HashMap<String, String> = serde_json::from_str(text).map_err(|_| "the dictionary is not a JSON object of words and symbols".to_string())?;
        if raw.len() > MAX_ENTRIES {
            return Err("the dictionary has too many entries".to_string());
        }
        let mut map: HashMap<String, String> = HashMap::with_capacity(raw.len());
        let mut skipped = 0;
        for (k, v) in raw {
            if !key_ok(&k) {
                return Err("the dictionary has a key that is not a lowercase word".to_string());
            }
            if v.is_empty() || v.chars().count() > MAX_VALUE_CHARS || !all_in_vocab(&v) {
                skipped += 1;
                continue;
            }
            map.insert(k, v);
        }
        Ok(EnDict { map, skipped })
    }

    /// Loads `cmu_misaki_us.json` (or any file of the same shape). The file is refused above 8 MB.
    pub fn load(path: &Path) -> Result<EnDict, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("cannot read the dictionary: {e}"))?;
        if !meta.is_file() {
            return Err("the dictionary is not a file".to_string());
        }
        if meta.len() > MAX_FILE_BYTES {
            return Err("the dictionary file is too large".to_string());
        }
        let f = std::fs::File::open(path).map_err(|e| format!("cannot read the dictionary: {e}"))?;
        let mut text = String::new();
        f.take(MAX_FILE_BYTES + 1).read_to_string(&mut text).map_err(|e| format!("cannot read the dictionary: {e}"))?;
        EnDict::from_json(&text)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// How many entries were dropped because their symbols are not in the model's vocabulary.
    pub fn skipped(&self) -> usize {
        self.skipped
    }

    /// The entry of exactly this word (lowercase), no fallback.
    pub fn get(&self, word: &str) -> Option<&str> {
        self.map.get(word).map(|s| s.as_str())
    }

    /// All the (word, symbols) entries (in no fixed order).
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.map.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    fn derive(&self, w: &str) -> Option<String> {
        let n = w.len();
        // possessive: john's, dogs'
        if let Some(base) = w.strip_suffix("'s") {
            if !base.is_empty() {
                if let Some(b) = self.get(base) {
                    return Some(add_s(b));
                }
            }
        }
        if let Some(base) = w.strip_suffix('\'') {
            if !base.is_empty() {
                if let Some(b) = self.get(base) {
                    return Some(b.to_string());
                }
            }
        }
        if w.contains('\'') {
            return None;
        }
        // plural and third person: -s, -es, -ies
        if n >= 3 && w.ends_with('s') && !w.ends_with("ss") {
            let mut cands: Vec<String> = Vec::new();
            if w.ends_with("ies") && n >= 5 {
                cands.push(format!("{}y", &w[..n - 3]));
            }
            if w.ends_with("es") && n >= 4 {
                let b2 = &w[..n - 2];
                let sib = b2.ends_with('s') || b2.ends_with('x') || b2.ends_with('z') || b2.ends_with("ch") || b2.ends_with("sh") || b2.ends_with('o');
                if sib {
                    cands.push(b2.to_string());
                    cands.push(w[..n - 1].to_string());
                } else {
                    cands.push(w[..n - 1].to_string());
                    cands.push(b2.to_string());
                }
            } else {
                cands.push(w[..n - 1].to_string());
            }
            for c in cands {
                if let Some(b) = self.get(&c) {
                    return Some(add_s(b));
                }
            }
        }
        // past: -ed, -ied
        if n >= 4 && w.ends_with("ed") {
            let b2 = &w[..n - 2];
            let mut cands: Vec<String> = Vec::new();
            if w.ends_with("ied") && n >= 5 {
                cands.push(format!("{}y", &w[..n - 3]));
            }
            if doubled(b2) {
                cands.push(b2[..b2.len() - 1].to_string());
            }
            if cvc(b2) {
                cands.push(w[..n - 1].to_string());
                cands.push(b2.to_string());
            } else {
                cands.push(b2.to_string());
                cands.push(w[..n - 1].to_string());
            }
            for c in cands {
                if let Some(b) = self.get(&c) {
                    return Some(add_past(b));
                }
            }
        }
        // -ing
        if n >= 5 && w.ends_with("ing") {
            let b = &w[..n - 3];
            let mut cands: Vec<String> = Vec::new();
            if w.ends_with("ying") && n >= 6 {
                cands.push(format!("{}ie", &w[..n - 4]));
            }
            if doubled(b) {
                cands.push(b[..b.len() - 1].to_string());
            }
            if cvc(b) {
                cands.push(format!("{}e", b));
                cands.push(b.to_string());
            } else {
                cands.push(b.to_string());
                cands.push(format!("{}e", b));
            }
            for c in cands {
                if let Some(base) = self.get(&c) {
                    return Some(format!("{}\u{026A}\u{014B}", base));
                }
            }
        }
        // -ly, -ily, -ness
        if n >= 5 && w.ends_with("ily") {
            if let Some(b) = self.get(&format!("{}y", &w[..n - 3])) {
                let mut s = b.to_string();
                if s.ends_with('i') {
                    s.pop();
                }
                return Some(format!("{}\u{026A}li", s));
            }
        }
        if n >= 5 && w.ends_with("ly") {
            if let Some(b) = self.get(&w[..n - 2]) {
                return Some(format!("{}li", b));
            }
        }
        if n >= 6 && w.ends_with("ness") {
            if let Some(b) = self.get(&w[..n - 4]) {
                return Some(format!("{}n\u{0259}s", b));
            }
        }
        None
    }

    /// Two dictionary words written together ("bookshelf"); only for long words.
    fn compound(&self, w: &str) -> Option<String> {
        let n = w.len();
        if n < 8 {
            return None;
        }
        for k in (3..=n - 3).rev() {
            if let (Some(a), Some(b)) = (self.get(&w[..k]), self.get(&w[k..])) {
                return Some(format!("{}{}", a, demote(b)));
            }
        }
        None
    }

    /// The symbols of a word from the dictionary and its derivations, or `None` when the word is
    /// not there (a hyphenated word needs every part to be found).
    pub fn lookup(&self, word: &str) -> Option<String> {
        let folded = en_rules::fold(word);
        if folded.is_empty() || folded.len() > MAX_KEY_CHARS {
            return None;
        }
        // a key may start or end with an apostrophe or a hyphen ("'til"): the exact word first
        if let Some(s) = self.get(&folded) {
            return Some(s.to_string());
        }
        let w = folded.trim_matches(|c: char| c == '\'' || c == '-');
        if w.is_empty() {
            return None;
        }
        if let Some(s) = self.get(w) {
            return Some(s.to_string());
        }
        if w.contains('-') {
            let mut out = String::new();
            let mut any = false;
            for part in w.split('-').filter(|p| !p.is_empty()) {
                let s = self.lookup(part)?;
                if any {
                    out.push_str(&demote(&s));
                } else {
                    out.push_str(&s);
                }
                any = true;
            }
            return if any { Some(out) } else { None };
        }
        if let Some(s) = self.derive(w) {
            return Some(s);
        }
        self.compound(w)
    }

    /// The symbols of a word: the dictionary with its fallbacks, then the letter-to-sound rules
    /// (per part for a hyphenated word). An empty string for a word without any letter.
    pub fn symbols(&self, word: &str) -> String {
        if let Some(s) = self.lookup(word) {
            return s;
        }
        let folded = en_rules::fold(word);
        let w = folded.trim_matches(|c: char| c == '\'' || c == '-');
        let mut out = String::new();
        let mut first = true;
        for part in w.split('-').filter(|p| !p.is_empty()) {
            // the fold keeps only ASCII, so cutting at a byte is safe
            let part = if part.len() > MAX_KEY_CHARS { &part[..MAX_KEY_CHARS] } else { part };
            let s = match self.lookup(part) {
                Some(s) => s,
                None => en_rules::letter_to_sound(part),
            };
            if first {
                out.push_str(&s);
            } else {
                out.push_str(&demote(&s));
            }
            first = false;
        }
        out
    }

    /// The phones (one model symbol each) of a word.
    pub fn phones(&self, word: &str) -> Vec<Phone> {
        intern_str(&self.symbols(word))
    }
}
