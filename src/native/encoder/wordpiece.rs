//! WordPiece tokenizer of the BERT family (`tokenizer.ggml.model = "bert"`: bge-small-en-v1.5, all-MiniLM-L6-v2,
//! mxbai-embed-large-v1), written to give the ids of llama.cpp (`LLAMA_VOCAB_TYPE_WPM`, `llm_tokenizer_wpm` of
//! `src/llama-vocab.cpp`, tag b12606), which is the validation target.
//!
//! How the GGUF stores the vocabulary: the converter of llama.cpp (`BertModel.set_vocab`) rewrites every token of the original
//! `vocab.txt` so that **word-start pieces get a phantom space U+2581 in front** (`hello` -> `▁hello`), **continuation pieces lose
//! their `##`** (`##ing` -> `ing`) and the bracketed specials (`[CLS]`, `[SEP]`, `[UNK]`, `[PAD]`, `[MASK]`) stay as they are. So the
//! file holds no `##`; the matching below prepends U+2581 to each word, as llama.cpp does.
//!
//! Steps (the `BasicTokenizer` of BERT, then greedy longest match):
//! 1. whitespace splits words; NUL, U+FFFD, control and format characters are dropped;
//! 2. each character is lower-cased and decomposed (NFD) and the combining marks are dropped (`strip_accents`, see below);
//! 3. punctuation (ASCII symbols included) and CJK ideographs each become a word of their own;
//! 4. each word is matched greedily from the longest piece (bytes, up to the longest token of the vocabulary); if some part of the
//!    word has no piece, the WHOLE word becomes one `[UNK]`; a word longer than `max_word_chars` (100) is `[UNK]` directly.
//!
//! What is approximated (no Unicode tables in the program and no new crate): the decomposition covers Latin-1 and Latin Extended-A
//! (the combining marks U+0300..U+036F and a few other blocks are dropped wherever they appear, so text that arrives already
//! decomposed is exact); punctuation outside ASCII is a list of the common ranges (General Punctuation, CJK and fullwidth forms,
//! Latin-1 signs), not the whole `P*` category; letters of other scripts with accents (Vietnamese, Cyrillic breve, ...) keep their
//! precomposed form. Two choices of llama.cpp that could not be checked here are switches: `strip_accents` (HF BERT uncased strips
//! the accents; whether llama.cpp b12606 does must be read with `tools/compare-tokens.ps1` on an accented text) and
//! `max_word_chars` (HF has the limit of 100 characters; llama.cpp has none; 0 = off).
//!
//! Text is never parsed for special tokens: `[CLS]` in the input is plain text (`[`, `cls`, `]`), the Buriti rule for user text.

use std::collections::HashMap;

use crate::native::gguf::{Gguf, Value};

const PHANTOM: &str = "\u{2581}";
/// The limit of the reference implementation (`max_input_chars_per_word` of HF `WordpieceTokenizer`).
pub const MAX_WORD_CHARS: usize = 100;

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A21_WPM").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// Everything the tokenizer needs, independent of where it was read from (the GGUF or a test).
pub struct WordPieceData {
    pub tokens: Vec<String>,
    pub unk: u32,
    pub bos: Option<u32>,
    pub sep: Option<u32>,
    pub add_bos: bool,
    pub add_sep: bool,
    pub strip_accents: bool,
    pub max_word_chars: usize,
}

pub struct WordPiece {
    tokens: Vec<String>,
    map: HashMap<String, u32>,
    max_token_bytes: usize,
    pub unk: u32,
    pub bos: Option<u32>,
    pub sep: Option<u32>,
    pub add_bos: bool,
    pub add_sep: bool,
    strip_accents: bool,
    max_word_chars: usize,
}

// ------------------------------------------------------------------ character classes

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

fn is_punct(c: char) -> bool {
    let u = c as u32;
    // the ASCII ranges of BERT (every ASCII symbol counts as punctuation) and the common non-ASCII ones
    matches!(u, 33..=47 | 58..=64 | 91..=96 | 123..=126
        | 0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF
        | 0x2010..=0x2027 | 0x2030..=0x205E
        | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301F
        | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
}

/// Combining marks (Mn) of the blocks that matter.
fn is_mark(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// Control and format characters that BERT drops (NUL, U+FFFD, Cc, Cf); whitespace is tested before this.
fn is_dropped(c: char) -> bool {
    let u = c as u32;
    u == 0 || u == 0xFFFD || c.is_control() || matches!(u, 0xAD | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0xFEFF)
}

/// NFD of one LOWER-case letter: (base, combining mark) for Latin-1 and Latin Extended-A.
fn decompose(c: char) -> Option<(char, char)> {
    let m = |x: u32| char::from_u32(x).unwrap();
    let (base, mark) = match c as u32 {
        0xE0 => ('a', 0x300), 0xE1 => ('a', 0x301), 0xE2 => ('a', 0x302), 0xE3 => ('a', 0x303), 0xE4 => ('a', 0x308), 0xE5 => ('a', 0x30A),
        0xE7 => ('c', 0x327),
        0xE8 => ('e', 0x300), 0xE9 => ('e', 0x301), 0xEA => ('e', 0x302), 0xEB => ('e', 0x308),
        0xEC => ('i', 0x300), 0xED => ('i', 0x301), 0xEE => ('i', 0x302), 0xEF => ('i', 0x308),
        0xF1 => ('n', 0x303),
        0xF2 => ('o', 0x300), 0xF3 => ('o', 0x301), 0xF4 => ('o', 0x302), 0xF5 => ('o', 0x303), 0xF6 => ('o', 0x308),
        0xF9 => ('u', 0x300), 0xFA => ('u', 0x301), 0xFB => ('u', 0x302), 0xFC => ('u', 0x308),
        0xFD => ('y', 0x301), 0xFF => ('y', 0x308),
        0x101 => ('a', 0x304), 0x103 => ('a', 0x306), 0x105 => ('a', 0x328),
        0x107 => ('c', 0x301), 0x109 => ('c', 0x302), 0x10B => ('c', 0x307), 0x10D => ('c', 0x30C),
        0x10F => ('d', 0x30C),
        0x113 => ('e', 0x304), 0x115 => ('e', 0x306), 0x117 => ('e', 0x307), 0x119 => ('e', 0x328), 0x11B => ('e', 0x30C),
        0x11D => ('g', 0x302), 0x11F => ('g', 0x306), 0x121 => ('g', 0x307), 0x123 => ('g', 0x327),
        0x125 => ('h', 0x302),
        0x129 => ('i', 0x303), 0x12B => ('i', 0x304), 0x12D => ('i', 0x306), 0x12F => ('i', 0x328),
        0x135 => ('j', 0x302), 0x137 => ('k', 0x327),
        0x13A => ('l', 0x301), 0x13C => ('l', 0x327), 0x13E => ('l', 0x30C),
        0x144 => ('n', 0x301), 0x146 => ('n', 0x327), 0x148 => ('n', 0x30C),
        0x14D => ('o', 0x304), 0x14F => ('o', 0x306), 0x151 => ('o', 0x30B),
        0x155 => ('r', 0x301), 0x157 => ('r', 0x327), 0x159 => ('r', 0x30C),
        0x15B => ('s', 0x301), 0x15D => ('s', 0x302), 0x15F => ('s', 0x327), 0x161 => ('s', 0x30C),
        0x163 => ('t', 0x327), 0x165 => ('t', 0x30C),
        0x169 => ('u', 0x303), 0x16B => ('u', 0x304), 0x16D => ('u', 0x306), 0x16F => ('u', 0x30A), 0x171 => ('u', 0x30B), 0x173 => ('u', 0x328),
        0x175 => ('w', 0x302), 0x177 => ('y', 0x302),
        0x17A => ('z', 0x301), 0x17C => ('z', 0x307), 0x17E => ('z', 0x30C),
        _ => return None,
    };
    Some((base, m(mark)))
}

impl WordPiece {
    pub fn new(d: WordPieceData) -> Result<WordPiece, String> {
        let n = d.tokens.len();
        if n == 0 {
            return Err("tokenizer.ggml.tokens is empty".into());
        }
        if d.unk as usize >= n || d.bos.is_some_and(|b| b as usize >= n) || d.sep.is_some_and(|s| s as usize >= n) {
            return Err("a special token id of the tokenizer is outside the vocabulary".into());
        }
        if !d.tokens.iter().any(|t| t.starts_with(PHANTOM)) {
            return Err("the WordPiece vocabulary has no word-start piece with the U+2581 prefix; the file was not made by the llama.cpp converter".into());
        }
        let mut map = HashMap::with_capacity(n);
        let mut max_token_bytes = 0usize;
        for (id, t) in d.tokens.iter().enumerate() {
            max_token_bytes = max_token_bytes.max(t.len());
            map.insert(t.clone(), id as u32);
        }
        Ok(WordPiece {
            tokens: d.tokens,
            map,
            max_token_bytes,
            unk: d.unk,
            bos: d.bos,
            sep: d.sep,
            add_bos: d.add_bos,
            add_sep: d.add_sep,
            strip_accents: d.strip_accents,
            max_word_chars: d.max_word_chars,
        })
    }

    /// Reads the tokenizer of a `tokenizer.ggml.model = "bert"` file. Special ids: the keys of the file, else the bracketed token
    /// by its text, else the BERT defaults of llama.cpp (CLS 101, SEP 102, UNK 100). BOS (= CLS) and SEP are added by default.
    pub fn from_gguf(g: &Gguf) -> Result<WordPiece, String> {
        let model = g.meta.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model != "bert" {
            return Err(format!("tokenizer '{model}' is not a WordPiece model (bert)"));
        }
        let arr = g.meta.get("tokenizer.ggml.tokens").and_then(Value::as_arr).ok_or("GGUF without tokenizer.ggml.tokens")?;
        let tokens: Vec<String> = arr.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect();
        let n = tokens.len() as u64;
        let id = |k: &str| g.meta.get(k).and_then(Value::as_u64);
        let by_text = |s: &str| tokens.iter().position(|t| t == s).map(|p| p as u64);
        let pick = |keys: &[&str], text: &str, default: u64| -> Option<u32> {
            let v = keys.iter().find_map(|k| id(k)).or_else(|| by_text(text)).unwrap_or(default);
            (v < n).then_some(v as u32)
        };
        let flag = |k: &str, default: bool| g.meta.get(k).and_then(Value::as_bool).unwrap_or(default);
        let unk = pick(&["tokenizer.ggml.unknown_token_id"], "[UNK]", 100).ok_or("the unknown token id is outside the vocabulary")?;
        let bos = pick(&["tokenizer.ggml.bos_token_id", "tokenizer.ggml.cls_token_id"], "[CLS]", 101);
        // the key is spelled "seperator" in the gguf writer and in llama.cpp
        let sep = pick(&["tokenizer.ggml.seperator_token_id", "tokenizer.ggml.sep_token_id"], "[SEP]", 102);
        WordPiece::new(WordPieceData {
            tokens,
            unk,
            bos,
            sep,
            add_bos: flag("tokenizer.ggml.add_bos_token", true),
            add_sep: flag("tokenizer.ggml.add_sep_token", true),
            strip_accents: true,
            max_word_chars: MAX_WORD_CHARS,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// BasicTokenizer: the words of a text (lower-cased, accents handled, punctuation and CJK alone).
    pub fn words(&self, text: &str) -> Vec<String> {
        let mut words: Vec<String> = vec![String::new()];
        for c in text.chars() {
            if c.is_whitespace() {
                if !words.last().unwrap().is_empty() {
                    words.push(String::new());
                }
                continue;
            }
            if is_dropped(c) {
                continue;
            }
            let lowered: Vec<char> = if plant(2) { vec![c] } else { c.to_lowercase().collect() };
            for lc in lowered {
                let mut parts = [Some(lc), None];
                if let Some((base, mark)) = decompose(lc) {
                    parts = [Some(base), Some(mark)];
                }
                for p in parts.into_iter().flatten() {
                    if is_mark(p) && self.strip_accents && !plant(3) {
                        continue;
                    }
                    let alone = (is_punct(p) && !plant(7)) || (is_cjk(p) && !plant(6));
                    if alone {
                        if !words.last().unwrap().is_empty() {
                            words.push(String::new());
                        }
                        words.last_mut().unwrap().push(p);
                        words.push(String::new());
                    } else {
                        words.last_mut().unwrap().push(p);
                    }
                }
            }
        }
        if words.last().is_some_and(String::is_empty) {
            words.pop();
        }
        words
    }

    /// The pieces of one word; an unmatched part discards the whole word into one `[UNK]`.
    fn word_ids(&self, word: &str, out: &mut Vec<u32>) {
        let limit = if plant(4) { self.max_word_chars + 1 } else { self.max_word_chars };
        if limit > 0 && word.chars().count() > limit {
            out.push(self.unk);
            return;
        }
        let word1 = if plant(1) { word.to_string() } else { format!("{PHANTOM}{word}") };
        let n = word1.len();
        let start = out.len();
        let mut i = 0;
        while i < n {
            let top = n.min(i + self.max_token_bytes + 1);
            let mut found = None;
            if plant(8) {
                // defect: the SHORTEST piece instead of the longest
                for j in (i + 1)..=top {
                    if word1.is_char_boundary(j) {
                        if let Some(&id) = self.map.get(&word1[i..j]) {
                            found = Some((id, j));
                            break;
                        }
                    }
                }
            } else {
                for j in ((i + 1)..=top).rev() {
                    if word1.is_char_boundary(j) {
                        if let Some(&id) = self.map.get(&word1[i..j]) {
                            found = Some((id, j));
                            break;
                        }
                    }
                }
            }
            match found {
                Some((id, j)) => {
                    out.push(id);
                    i = j;
                }
                None => {
                    if !plant(5) {
                        out.truncate(start);
                    }
                    break;
                }
            }
        }
        if out.len() == start {
            out.push(self.unk);
        }
    }

    /// The ids of a text without the special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for w in self.words(text) {
            if !w.is_empty() {
                self.word_ids(&w, &mut out);
            }
        }
        out
    }

    /// `[CLS] text [SEP]` as `llama_tokenize(add_special = true)` does for this vocabulary.
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            ids.extend(self.bos);
        }
        ids.extend(self.encode(text));
        if self.add_sep && !plant(9) {
            ids.extend(self.sep);
        }
        ids
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The vocabulary of the tests, as the llama.cpp converter writes it (phantom space on word starts, no `##`).
    pub fn vocab() -> Vec<&'static str> {
        vec![
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", // 0..4
            "\u{2581}hello", "\u{2581}world", "\u{2581}un", "aff", "able", // 5..9
            "\u{2581}!", "\u{2581},", "\u{2581}cafe", "\u{2581}the", "\u{2581}\u{4e2d}", "\u{2581}\u{56fd}", // 10..15
            "\u{2581}a", "a", "\u{2581}u", "n", // 16..19
        ]
    }

    pub fn toy_with(strip: bool, max_word: usize) -> WordPiece {
        WordPiece::new(WordPieceData {
            tokens: vocab().iter().map(|s| s.to_string()).collect(),
            unk: 1,
            bos: Some(2),
            sep: Some(3),
            add_bos: true,
            add_sep: true,
            strip_accents: strip,
            max_word_chars: max_word,
        })
        .unwrap()
    }

    pub fn toy() -> WordPiece {
        toy_with(true, MAX_WORD_CHARS)
    }

    /// Every check of the tokenizer in one function so that each planted defect can be caught by it (hand-computed ids).
    pub fn check_all() {
        let t = toy();
        // punctuation splits and the case is folded: [CLS] hello , world ! [SEP]
        assert_eq!(t.encode_with_specials("Hello, world!"), vec![2, 5, 11, 6, 10, 3]);
        // greedy longest match: un + aff + able (not u + n + ...)
        assert_eq!(t.encode_with_specials("unaffable"), vec![2, 7, 8, 9, 3]);
        // an unmatched tail discards the whole word into one [UNK]
        assert_eq!(t.encode_with_specials("unaffablex"), vec![2, 1, 3]);
        // accents: the precomposed e-acute and the decomposed one both give cafe
        assert_eq!(t.encode_with_specials("Caf\u{e9}"), vec![2, 12, 3]);
        assert_eq!(t.encode_with_specials("cafe\u{301}"), vec![2, 12, 3]);
        // without the stripping the mark stays in the word and no piece has it
        assert_eq!(toy_with(false, MAX_WORD_CHARS).encode_with_specials("Caf\u{e9}"), vec![2, 1, 3]);
        // CJK characters are words of their own, also when stuck to a Latin word
        assert_eq!(t.encode_with_specials("\u{4e2d}\u{56fd}"), vec![2, 14, 15, 3]);
        assert_eq!(t.encode_with_specials("the\u{4e2d}\u{56fd}"), vec![2, 13, 14, 15, 3]);
        // whitespace runs, control characters and NUL vanish
        assert_eq!(t.encode_with_specials("  hello \t\n world\u{0}\u{200b}"), vec![2, 5, 6, 3]);
        // nothing: only the specials
        assert_eq!(t.encode_with_specials(""), vec![2, 3]);
        assert_eq!(t.encode_with_specials("   "), vec![2, 3]);
        // special-token text is plain text: [, cls, ] are three words and none is in the vocabulary
        assert_eq!(t.encode_with_specials("[CLS]"), vec![2, 1, 1, 1, 3]);
        // the word-length limit: 100 characters are matched (a + 99 x "a"), 101 are one [UNK]
        let a100 = "a".repeat(100);
        let mut want = vec![2, 16];
        want.extend(std::iter::repeat(17).take(99));
        want.push(3);
        assert_eq!(t.encode_with_specials(&a100), want);
        assert_eq!(t.encode_with_specials(&"a".repeat(101)), vec![2, 1, 3]);
        // the limit can be turned off (0)
        assert_eq!(toy_with(true, 0).encode_with_specials(&"a".repeat(101)).len(), 103);
        // the flags of the file decide the specials
        let mut u = toy();
        u.add_bos = false;
        u.add_sep = false;
        assert_eq!(u.encode_with_specials("hello"), vec![5]);
    }

    #[test]
    fn wordpiece_ids_by_hand() {
        check_all();
    }

    #[test]
    fn a_vocabulary_without_the_phantom_space_is_refused() {
        let r = WordPiece::new(WordPieceData {
            tokens: vec!["[UNK]".into(), "hello".into(), "##ing".into()],
            unk: 0,
            bos: None,
            sep: None,
            add_bos: true,
            add_sep: true,
            strip_accents: true,
            max_word_chars: MAX_WORD_CHARS,
        });
        assert!(r.is_err());
    }

    /// Defects planted through the environment (read only under `cfg(test)`): `check_all` must reject each one. The variable is
    /// process-wide, so the test sets it, runs the check and clears it; run with `--test-threads=1` or on its own when planting.
    #[test]
    fn planted_wordpiece_defects_are_caught() {
        // only runs when the lead asks for it: it mutates the process environment
        if std::env::var("BURITI_RUN_A21_WPM_PLANTS").is_err() {
            return;
        }
        for n in 1..=9 {
            std::env::set_var("BURITI_PLANT_A21_WPM", n.to_string());
            let r = std::panic::catch_unwind(check_all);
            std::env::remove_var("BURITI_PLANT_A21_WPM");
            assert!(r.is_err(), "planted defect {n} was NOT caught");
        }
    }
}
