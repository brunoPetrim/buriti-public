//! The text side of Cohere Transcribe 2: the two tokenizers (the decoder's, and the one of the time head), the words a
//! transcript is timed by, and the joining of pieces. Rewritten from `processing_cohere_asr_v2.py` of Hugging Face
//! transformers (Apache 2.0; commit dd59f2d81565e947553c77d5ab2b17a4bfaf2068).
//!
//! The alignment tokenizer starts with three regular expressions that our reader refuses (lookbehind, class intersection).
//! They are written by hand here (`strip_unlabelled`) and removed from the JSON, only after checking that they are exactly the
//! ones expected: another file is refused, never guessed.

use serde_json::Value;

use super::{bad_file, plant};
use crate::hfmodel::tokjson::{normalizer::Normalizer, uni, Tokenizer};

/// The first member of every prompt, SentencePiece's word start, and the blank of the time head.
pub const WORD_START: &str = "\u{2581}";

const RULES: [(&str, &str); 3] = [
    (r"[\s\x{1C}-\x{1F}]+", " "),
    (r"(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])", "."),
    (r"[[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.", ""),
];

pub struct Aligner {
    tok: Tokenizer,
    pub blank: u32,
    digits: [uni::CatSet; 2],
    dropped: [uni::CatSet; 3],
}

pub struct Words {
    pub tok: Tokenizer,
    norm: Normalizer,
}

/// A word of the transcript and its labels in the time head (none for punctuation only).
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    /// written after a space
    pub space: bool,
    pub labels: Vec<u32>,
}

fn cat(name: &str) -> uni::CatSet {
    uni::CatSet::parse(name).expect("a general category")
}

impl Words {
    pub fn load(json: &str) -> Result<Words, String> {
        let v: Value = serde_json::from_str(json).map_err(|e| bad_file(&format!("tokenizer.json: {e}")))?;
        let norm = v.get("normalizer").filter(|n| !n.is_null()).ok_or_else(|| bad_file("tokenizer.json has no normalizer"))?;
        Ok(Words { norm: Normalizer::from_json(norm)?, tok: Tokenizer::from_json_str(json, None, None)? })
    }

    /// The text of the generated tokens, without the special ones.
    pub fn text(&self, ids: &[u32]) -> Result<String, String> {
        Ok(self.tok.decode(ids, true)?.trim().to_string())
    }

    /// `_split_words`: the words between spaces or, for text without spaces (Chinese, Japanese), its tokens, with the bytes of a
    /// character outside the vocabulary joined back into it.
    pub fn split(&self, text: &str, no_space: bool) -> Result<Vec<String>, String> {
        if !no_space {
            let norm = self.norm.apply(text)?;
            return Ok(norm.split(WORD_START).filter(|w| !w.is_empty()).map(str::to_string).collect());
        }
        let mut out = Vec::new();
        let mut bytes: Vec<u32> = Vec::new();
        for id in self.tok.encode(text, false, false)? {
            let piece = self.tok.decode(&[id], false)?;
            if piece == "\u{fffd}" {
                bytes.push(id);
                continue;
            }
            self.flush(&mut bytes, &mut out)?;
            out.push(piece);
        }
        self.flush(&mut bytes, &mut out)?;
        out.retain(|w| !w.is_empty());
        Ok(out)
    }

    fn flush(&self, bytes: &mut Vec<u32>, out: &mut Vec<String>) -> Result<(), String> {
        if !bytes.is_empty() {
            out.extend(self.tok.decode(bytes, false)?.chars().map(String::from));
            bytes.clear();
        }
        Ok(())
    }
}

impl Aligner {
    pub fn load(json: &str) -> Result<Aligner, String> {
        let mut v: Value = serde_json::from_str(json).map_err(|e| bad_file(&format!("alignment tokenizer: {e}")))?;
        let list = v.pointer_mut("/normalizer/normalizers").and_then(|l| l.as_array_mut()).ok_or_else(|| bad_file("the alignment tokenizer has no list of normalizers"))?;
        let rule = |n: &Value, (re, to): (&str, &str)| n["type"] == "Replace" && n["pattern"]["Regex"] == re && n["content"] == to;
        let known = list.len() >= 4 && RULES.iter().zip(list.iter()).all(|(r, n)| rule(n, *r)) && list[3]["type"] == "Strip" && list[3]["strip_left"] == true && list[3]["strip_right"] == true;
        if !known {
            return Err(bad_file("the alignment tokenizer has other text rules than the ones this version knows"));
        }
        list.drain(..4);
        let tok = Tokenizer::from_json_str(&v.to_string(), None, None)?;
        let blank = tok.token_to_id(WORD_START).ok_or_else(|| bad_file("the alignment tokenizer has no blank"))?;
        Ok(Aligner { tok, blank, digits: [cat("Nd"), cat("No")], dropped: [cat("C"), cat("P"), cat("S")] })
    }

    fn digit(&self, c: Option<&char>) -> bool {
        c.is_some_and(|c| self.digits.iter().any(|s| s.contains(*c)))
    }

    /// The four text rules of the file: spaces joined, the Arabic decimal sign between digits made a point, controls, punctuation
    /// and symbols dropped except a point between digits, ends trimmed.
    pub fn strip_unlabelled(&self, text: &str) -> String {
        let mut c: Vec<char> = Vec::new();
        for ch in text.chars() {
            if ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch) {
                if c.last() != Some(&' ') {
                    c.push(' ');
                }
            } else {
                c.push(ch);
            }
        }
        for i in 1..c.len() {
            if c[i] == '\u{66b}' && self.digit(c.get(i - 1)) && self.digit(c.get(i + 1)) {
                c[i] = '.';
            }
        }
        let keep = |i: usize| {
            if c[i] == '.' {
                return !plant(15) && i > 0 && self.digit(c.get(i - 1)) && self.digit(c.get(i + 1));
            }
            !self.dropped.iter().any(|s| s.contains(c[i]))
        };
        let out: String = (0..c.len()).filter(|i| keep(*i)).map(|i| c[i]).collect();
        out.trim().to_string()
    }

    /// The labels of one word: NFKC and case folding, then the tokenizer, without the blank.
    pub fn labels(&self, word: &str) -> Result<Vec<u32>, String> {
        let text = self.strip_unlabelled(&casefold(&uni::nfkc(word)));
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = self.tok.encode(&text, false, false)?;
        ids.retain(|i| *i != self.blank);
        Ok(ids)
    }
}

/// `str.casefold()` of Python for the scripts of the model's 14 languages: lower case, plus the characters whose full folding is
/// not their lower case (Unicode `CaseFolding.txt`, statuses C and F; the ligatures are already gone after NFKC).
pub fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ß' | 'ẞ' if !plant(14) => out.push_str("ss"),
            'ς' => out.push('σ'),
            'ΐ' => out.push_str("\u{3b9}\u{308}\u{301}"),
            'ΰ' => out.push_str("\u{3c5}\u{308}\u{301}"),
            'ǰ' => out.push_str("j\u{30c}"),
            'ẖ' => out.push_str("h\u{331}"),
            'ẗ' => out.push_str("t\u{308}"),
            'ẘ' => out.push_str("w\u{30a}"),
            'ẙ' => out.push_str("y\u{30a}"),
            '\u{345}' => out.push('ι'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// `_is_chinese_or_japanese_char`.
fn is_cj(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F | 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F)
}

/// Is this text written without spaces? Chinese and Japanese; with no language given, when most letters are of those scripts.
pub fn no_space(language: Option<&str>, text: &str) -> bool {
    match language {
        Some(l) => l == "zh" || l == "ja",
        None => {
            let (mut all, mut cj) = (0usize, 0usize);
            for c in text.chars().filter(|c| uni::is_letter(*c)) {
                all += 1;
                cj += usize::from(is_cj(c));
            }
            2 * cj > all
        }
    }
}
