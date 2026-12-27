//! SentencePiece UNIGRAM tokenizer (XLM-RoBERTa: bge-m3, bge-reranker-v2-m3), written to give the same ids as llama.cpp
//! (`LLAMA_VOCAB_TYPE_UGM`, `llm_tokenizer_ugm` of `src/llama-vocab.cpp`, tag b12606), which is the validation target.
//!
//! Three steps, like llama.cpp:
//! 1. **Normalisation** with the `tokenizer.ggml.precompiled_charsmap` of the file: a compact double array (the Darts format of
//!    SentencePiece, "XCDA") maps the longest matching byte prefix to a replacement string (NFKC-like rules); whitespace runs are
//!    merged, a dummy prefix space is added and every space becomes U+2581. User-defined tokens pass through unchanged.
//! 2. **Viterbi** over the normalised text: the best sum of token scores (f64), a tie keeps the candidate visited first, a character with
//!    no token becomes the unknown token (score = lowest score - 10), consecutive unknowns are merged.
//! 3. **Specials** are added by the caller from the flags of the file (`add_bos`, `add_eos`, `add_sep`).
//!
//! Text is never parsed for special tokens: `<s>` in the input is plain text (the Buriti rule for texts of users); control tokens
//! are not in the matching trie, as in llama.cpp.

use std::collections::HashMap;

use crate::native::gguf::{Gguf, Value};

const ESCAPED_SPACE: &str = "\u{2581}";
const UNKNOWN_PENALTY: f64 = 10.0;

/// Token types of the GGUF (`tokenizer.ggml.token_type`).
const T_NORMAL: u8 = 1;
const T_UNKNOWN: u8 = 2;
const T_USER: u8 = 4;
const T_UNUSED: u8 = 5;

/// The compact double array of the charsmap (read-only view over the 32-bit units of the file).
struct Xcda {
    units: Vec<u32>,
}

impl Xcda {
    #[inline]
    fn unit(&self, i: usize) -> Option<u32> {
        self.units.get(i).copied()
    }
    // field layout of Darts-clone, as in SentencePiece and llama.cpp
    #[inline]
    fn base(u: u32) -> usize {
        ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize
    }
    #[inline]
    fn lcheck(u: u32) -> u32 {
        u & ((1 << 31) | 0xff)
    }
    #[inline]
    fn leaf(u: u32) -> bool {
        (u >> 8) & 1 == 1
    }
    #[inline]
    fn value(u: u32) -> usize {
        (u & ((1 << 31) - 1)) as usize
    }
}

/// Everything the tokenizer needs, independent of where it was read from (the GGUF or a test).
pub struct UnigramData {
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub types: Vec<u8>,
    /// the raw `precompiled_charsmap` (4-byte size of the double array, the array, the replacement strings); empty = none
    pub charsmap: Vec<u8>,
    pub unk: u32,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub sep: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub add_sep: bool,
    pub add_space_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub treat_whitespace_as_suffix: bool,
}

impl UnigramData {
    /// The tokenizer keys of a `tokenizer.ggml.model = "t5"` file.
    pub fn from_gguf(g: &Gguf) -> Result<UnigramData, String> {
        let model = g.meta.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model != "t5" {
            return Err(format!("tokenizer '{model}' is not a SentencePiece unigram model (t5)"));
        }
        let arr = |k: &str| g.meta.get(k).and_then(Value::as_arr).ok_or_else(|| format!("GGUF without {k}"));
        let tokens: Vec<String> = arr("tokenizer.ggml.tokens")?.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect();
        let scores: Vec<f32> = g.meta.get("tokenizer.ggml.scores").and_then(|v| v.map_arr(|x| x.as_f64().unwrap_or(0.0) as f32)).ok_or("GGUF without tokenizer.ggml.scores")?;
        let types: Vec<u8> = match g.meta.get("tokenizer.ggml.token_type").and_then(|v| v.map_arr(|x| x.as_u64().unwrap_or(1) as u8)) {
            Some(t) => t,
            None => vec![T_NORMAL; tokens.len()],
        };
        let charsmap: Vec<u8> = match g.meta.get("tokenizer.ggml.precompiled_charsmap").and_then(|v| v.map_arr(|x| x.as_u64().unwrap_or(0) as u8)) {
            Some(a) => a,
            None => Vec::new(),
        };
        let id = |k: &str| g.meta.get(k).and_then(Value::as_u64).map(|x| x as u32);
        let flag = |k: &str, default: bool| g.meta.get(k).and_then(Value::as_bool).unwrap_or(default);
        // llama.cpp defaults of the UGM family: BOS no, EOS yes, no SEP; the file overrides them
        Ok(UnigramData {
            tokens,
            scores,
            types,
            charsmap,
            unk: id("tokenizer.ggml.unknown_token_id").unwrap_or(2),
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            // the key is spelled "seperator" in the gguf writer and in llama.cpp
            sep: id("tokenizer.ggml.seperator_token_id"),
            add_bos: flag("tokenizer.ggml.add_bos_token", false),
            add_eos: flag("tokenizer.ggml.add_eos_token", true),
            add_sep: flag("tokenizer.ggml.add_sep_token", false),
            add_space_prefix: flag("tokenizer.ggml.add_space_prefix", true),
            remove_extra_whitespaces: flag("tokenizer.ggml.remove_extra_whitespaces", false),
            treat_whitespace_as_suffix: flag("tokenizer.ggml.treat_whitespace_as_suffix", false),
        })
    }
}

pub struct Unigram {
    tokens: Vec<String>,
    scores: Vec<f64>,
    types: Vec<u8>,
    /// text -> id (the later id wins on a duplicate text, like the trie insert of llama.cpp)
    trie: HashMap<String, u32>,
    user: HashMap<String, u32>,
    max_token_bytes: usize,
    max_user_bytes: usize,
    xcda: Option<Xcda>,
    pool: Vec<u8>,
    unk: u32,
    unk_score: f64,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub sep: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub add_sep: bool,
    add_space_prefix: bool,
    remove_extra_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
}

/// Bytes of the UTF-8 sequence that starts with `b` (1 for a continuation byte, like llama.cpp's `unicode_len_utf8`).
fn utf8_len(b: u8) -> usize {
    const LOOKUP: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LOOKUP[(b >> 4) as usize]
}

impl Unigram {
    pub fn new(d: UnigramData) -> Result<Unigram, String> {
        let n = d.tokens.len();
        if n == 0 || d.scores.len() != n || d.types.len() != n {
            return Err("tokenizer.ggml.tokens, scores and token_type must have the same non-zero size".into());
        }
        if d.unk as usize >= n {
            return Err("the unknown token id is outside the vocabulary".into());
        }
        let mut trie = HashMap::with_capacity(n);
        let mut user = HashMap::new();
        let (mut min_score, mut max_token_bytes, mut max_user_bytes) = (f64::INFINITY, 0usize, 0usize);
        for (id, t) in d.tokens.iter().enumerate() {
            let ty = d.types[id];
            if ty == T_NORMAL {
                min_score = min_score.min(f64::from(d.scores[id]));
            }
            if (ty == T_NORMAL || ty == T_USER || ty == T_UNUSED) && !t.is_empty() {
                trie.insert(t.clone(), id as u32);
                max_token_bytes = max_token_bytes.max(t.len());
            }
            if ty == T_USER && !t.is_empty() {
                user.insert(t.clone(), id as u32);
                max_user_bytes = max_user_bytes.max(t.len());
            }
        }
        if !min_score.is_finite() {
            min_score = 0.0;
        }
        let (xcda, pool) = if d.charsmap.is_empty() {
            (None, Vec::new())
        } else {
            if d.charsmap.len() < 4 {
                return Err("precompiled_charsmap too small for the header".into());
            }
            let size = u32::from_le_bytes([d.charsmap[0], d.charsmap[1], d.charsmap[2], d.charsmap[3]]) as usize;
            if size % 4 != 0 || size.checked_add(4).is_none_or(|e| e >= d.charsmap.len()) {
                return Err("precompiled_charsmap is corrupted (the size of its array does not fit)".into());
            }
            let units = d.charsmap[4..4 + size].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            (Some(Xcda { units }), d.charsmap[4 + size..].to_vec())
        };
        Ok(Unigram {
            scores: d.scores.iter().map(|s| f64::from(*s)).collect(),
            tokens: d.tokens,
            types: d.types,
            trie,
            user,
            max_token_bytes,
            max_user_bytes,
            xcda,
            pool,
            unk: d.unk,
            unk_score: min_score - UNKNOWN_PENALTY,
            bos: d.bos,
            eos: d.eos,
            sep: d.sep,
            add_bos: d.add_bos,
            add_eos: d.add_eos,
            add_sep: d.add_sep,
            add_space_prefix: d.add_space_prefix,
            remove_extra_whitespaces: d.remove_extra_whitespaces,
            treat_whitespace_as_suffix: d.treat_whitespace_as_suffix,
        })
    }

    /// Reads the tokenizer of a `tokenizer.ggml.model = "t5"` (UGM) file.
    pub fn from_gguf(g: &Gguf) -> Result<Unigram, String> {
        Unigram::new(UnigramData::from_gguf(g)?)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Longest user-defined token that is a prefix of `s` (byte length), 0 if none.
    fn user_prefix(&self, s: &[u8]) -> usize {
        if self.user.is_empty() {
            return 0;
        }
        let max = self.max_user_bytes.min(s.len());
        (1..=max).rev().find(|&l| std::str::from_utf8(&s[..l]).is_ok_and(|t| self.user.contains_key(t))).unwrap_or(0)
    }

    /// The normalisation of the prefix of `input[off..]`: (replacement bytes, input bytes consumed).
    fn normalize_prefix(&self, input: &[u8], off: usize) -> (Vec<u8>, usize) {
        let rest = &input[off..];
        let u = self.user_prefix(rest);
        if u > 0 {
            return (rest[..u].to_vec(), u);
        }
        let (mut best_len, mut best_off) = (0usize, 0usize);
        if let Some(x) = &self.xcda {
            if let Some(root) = x.unit(0) {
                let mut node = Xcda::base(root);
                for (i, &c) in rest.iter().enumerate() {
                    if c == 0 {
                        break;
                    }
                    node ^= c as usize;
                    let Some(u) = x.unit(node) else { break };
                    if Xcda::lcheck(u) != c as u32 {
                        break;
                    }
                    let leaf = Xcda::leaf(u);
                    node ^= Xcda::base(u);
                    if leaf {
                        let Some(v) = x.unit(node) else { break };
                        best_len = i + 1;
                        best_off = Xcda::value(v);
                    }
                }
            }
        }
        if best_len > 0 {
            if best_off < self.pool.len() {
                let end = self.pool[best_off..].iter().position(|&b| b == 0).map_or(self.pool.len(), |p| best_off + p);
                return (self.pool[best_off..end].to_vec(), best_len);
            }
            // a replacement outside the pool means a corrupted file: keep the input as it is
        }
        // the input is a `&str` (valid UTF-8): one character passes through unchanged
        let l = utf8_len(rest[0]).min(rest.len());
        (rest[..l].to_vec(), l)
    }

    /// The text as the Viterbi step sees it (charsmap applied, spaces merged and escaped).
    pub fn normalize(&self, text: &str) -> String {
        let input = text.as_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(input.len() * 3);
        let prepend = !self.treat_whitespace_as_suffix && self.add_space_prefix;
        let append = self.treat_whitespace_as_suffix && self.add_space_prefix;
        let merge = self.remove_extra_whitespaces;
        let (mut prepended, mut non_ws) = (false, false);
        let mut off = 0;
        while off < input.len() {
            let (rep, used) = self.normalize_prefix(input, off);
            for &c in &rep {
                if c != b' ' {
                    if !non_ws {
                        non_ws = true;
                        if (prepend && !prepended) || merge {
                            out.extend_from_slice(ESCAPED_SPACE.as_bytes());
                            prepended = true;
                        }
                    }
                    out.push(c);
                } else {
                    non_ws = false;
                    if !merge {
                        out.extend_from_slice(ESCAPED_SPACE.as_bytes());
                    }
                }
            }
            off += used.max(1);
        }
        if append {
            out.extend_from_slice(ESCAPED_SPACE.as_bytes());
        }
        // replacements come from the file; lossy keeps a corrupted pool from panicking
        String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }

    /// Ids of `text` without special tokens (llama.cpp `session.tokenize`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, None)
    }

    /// `encode` with the byte fallback of SentencePiece (`byte_fallback` of the trainer; `SentencePieceProcessor::PopulateSentencePieceText`):
    /// with `bytes` (the id of each byte value) a character without token becomes the tokens of its UTF-8 bytes, not the unknown token.
    pub fn encode_with(&self, text: &str, bytes: Option<&[u32; 256]>) -> Vec<u32> {
        let norm = self.normalize(text);
        // llama.cpp (the copy of the source read here, D:uriti-mlxs-datasrcllama-vocab.cpp): `if (input_len == 0) return;` after the
        // normalisation, so empty and spaces-only texts give no ids. An older version pushed the unknown token; the comparison set has both.
        if norm.is_empty() {
            return Vec::new();
        }
        let b = norm.as_bytes();
        let len = b.len();
        // best[i] = (token, start of that token, score sum) for a tokenization of norm[..i]
        let mut best: Vec<(u32, usize, f64)> = vec![(self.unk, 0, f64::NEG_INFINITY); len + 1];
        best[0] = (self.unk, 0, 0.0);
        let mut off = 0;
        while off < len {
            let n_cp = utf8_len(b[off]).min(len - off);
            let cur = best[off].2;
            let mut single = false;
            let max = self.max_token_bytes.min(len - off);
            for l in 1..=max {
                if !norm.is_char_boundary(off + l) {
                    continue;
                }
                let Some(&id) = self.trie.get(&norm[off..off + l]) else { continue };
                if l == n_cp {
                    single = true;
                }
                // user-defined tokens are scored 0 so they are preferred (normal scores are log probabilities)
                let s = if self.types[id as usize] == T_USER { 0.0 } else { self.scores[id as usize] };
                let challenger = cur + s;
                if challenger > best[off + l].2 {
                    best[off + l] = (id, off, challenger);
                }
            }
            if !single {
                let challenger = cur + self.unk_score;
                if challenger > best[off + n_cp].2 {
                    best[off + n_cp] = (self.unk, off, challenger);
                }
            }
            off += n_cp;
        }
        let mut out = Vec::new();
        let mut prev_unknown = false;
        let mut cur = len;
        loop {
            let (id, start, _) = best[cur];
            let unknown = id == self.unk;
            if let (true, Some(t)) = (unknown, bytes) {
                out.extend(b[start..cur].iter().rev().map(|&x| t[x as usize])); // the whole list is reversed below
            } else if !(prev_unknown && unknown) {
                out.push(id);
            }
            if start == 0 {
                break;
            }
            prev_unknown = unknown;
            cur = start;
        }
        out.reverse();
        out
    }

    /// `[BOS] text [EOS]` as `llama_tokenize(add_special = true)` does for this vocabulary (SEP is not added here).
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            ids.extend(self.bos);
        }
        ids.extend(self.encode(text));
        if self.add_eos {
            ids.extend(self.eos);
        }
        ids
    }

    /// The pair of a cross-encoder as the llama.cpp server builds it (`format_prompt_rerank`, no rerank template in the file):
    /// BOS, query, EOS, SEP, document, EOS, each one only if the file asks for it. With `add_sep` and `sep = </s>` this is the
    /// XLM-RoBERTa pair `<s> q </s></s> d </s>`.
    pub fn encode_pair(&self, query: &str, doc: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            ids.extend(self.bos);
        }
        ids.extend(self.encode(query));
        if self.add_eos {
            ids.extend(self.eos.or(self.sep));
        }
        if self.add_sep {
            ids.extend(self.sep);
        }
        ids.extend(self.encode(doc));
        if self.add_eos {
            ids.extend(self.eos.or(self.sep));
        }
        ids
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn toy(tokens: &[(&str, f32, u8)], charsmap: Vec<u8>) -> Unigram {
        Unigram::new(UnigramData {
            tokens: tokens.iter().map(|t| t.0.to_string()).collect(),
            scores: tokens.iter().map(|t| t.1).collect(),
            types: tokens.iter().map(|t| t.2).collect(),
            charsmap,
            unk: 3,
            bos: Some(0),
            eos: Some(2),
            sep: Some(2),
            add_bos: true,
            add_eos: true,
            add_sep: true,
            add_space_prefix: true,
            remove_extra_whitespaces: true,
            treat_whitespace_as_suffix: false,
        })
        .unwrap()
    }

    fn vocab() -> Vec<(&'static str, f32, u8)> {
        vec![
            ("<s>", 0.0, 3), ("<pad>", 0.0, 3), ("</s>", 0.0, 3), ("<unk>", 0.0, 2),
            ("\u{2581}", -2.0, 1), ("a", -3.0, 1), ("b", -3.0, 1), ("ab", -5.0, 1), ("\u{2581}a", -2.5, 1), ("\u{2581}ab", -4.0, 1),
            ("c", -4.0, 1), ("\u{2581}b", -2.0, 1),
        ]
    }

    /// A charsmap with one rule: the bytes "ab" are replaced by "X" (the double array is built by hand, see the layout above).
    pub fn charsmap_ab_to_x() -> Vec<u8> {
        let mut units = vec![0u32; 256];
        let (b0, b1, b2) = (0x10usize, 0x20usize, 0x40usize);
        units[0] = (b0 as u32) << 10;
        let n1 = b0 ^ 0x61;
        units[n1] = ((b1 as u32) << 10) | 0x61;
        let n2 = (n1 ^ b1) ^ 0x62;
        units[n2] = ((b2 as u32) << 10) | 0x62 | (1 << 8);
        let val = n2 ^ b2;
        units[val] = 0; // offset 0 of the pool
        let mut out = ((units.len() * 4) as u32).to_le_bytes().to_vec();
        for u in &units {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out.extend_from_slice(b"X\0");
        out
    }

    #[test]
    fn viterbi_picks_the_best_score_and_merges_unknowns() {
        let u = toy(&vocab(), vec![]);
        // "ab": ▁ab (-4) beats ▁a + b (-5.5) and ▁ + ab (-7)
        assert_eq!(u.encode("ab"), vec![9]);
        // "a b": ▁a (-2.5) + ▁b (-2)
        assert_eq!(u.encode("a b"), vec![8, 11]);
        // "  a   b  " : whitespace merged, same result
        assert_eq!(u.encode("  a   b  "), vec![8, 11]);
        // unknown characters: two in a row become one <unk>; the space prefix is still a token
        assert_eq!(u.encode("zz"), vec![4, 3]);
        assert_eq!(u.encode("azz"), vec![8, 3]);
        // control tokens are plain text here: "<s>" has no token in the trie and is split into unknowns/pieces
        assert!(!u.encode("<s>").contains(&0));
        assert_eq!(u.encode_with_specials("ab"), vec![0, 9, 2]);
        assert_eq!(u.encode(""), Vec::<u32>::new());
        assert_eq!(u.encode("   "), Vec::<u32>::new(), "only spaces: nothing is left after the normalisation");
    }

    #[test]
    fn equal_scores_keep_the_earlier_start() {
        // two paths tie at -6: [▁a(-3), b(-3)] and [▁(-3), ab(-3)]
        let t = vec![("<s>", 0.0, 3), ("<pad>", 0.0, 3), ("</s>", 0.0, 3), ("<unk>", 0.0, 2), ("\u{2581}", -3.0, 1), ("\u{2581}a", -3.0, 1), ("b", -3.0, 1), ("ab", -3.0, 1)];
        let u = toy(&t, vec![]);
        // a champion is replaced only by a strictly better score, and the position of "ab" (start 3) is visited before the one of
        // "b" (start 4): the path through "▁" + "ab" keeps the tie, like llama.cpp
        assert_eq!(u.encode("ab"), vec![4, 7]);
    }

    #[test]
    fn pair_has_the_xlmr_layout() {
        let u = toy(&vocab(), vec![]);
        assert_eq!(u.encode_pair("a", "b"), vec![0, 8, 2, 2, 11, 2]);
    }

    #[test]
    fn charsmap_replaces_the_longest_prefix() {
        let u = toy(&vocab(), charsmap_ab_to_x());
        assert_eq!(u.normalize("ab"), "\u{2581}X");
        assert_eq!(u.normalize("abab"), "\u{2581}XX");
        assert_eq!(u.normalize("a"), "\u{2581}a");
        assert_eq!(u.normalize("abc"), "\u{2581}Xc");
        assert_eq!(u.normalize("xab y"), "\u{2581}xX\u{2581}y");
    }

    #[test]
    fn normalization_follows_the_whitespace_flags() {
        let mut d = UnigramData {
            tokens: vocab().iter().map(|t| t.0.to_string()).collect(),
            scores: vocab().iter().map(|t| t.1).collect(),
            types: vocab().iter().map(|t| t.2).collect(),
            charsmap: vec![],
            unk: 3,
            bos: Some(0),
            eos: Some(2),
            sep: None,
            add_bos: false,
            add_eos: true,
            add_sep: false,
            add_space_prefix: true,
            remove_extra_whitespaces: false,
            treat_whitespace_as_suffix: false,
        };
        let no_merge = Unigram::new(UnigramData { tokens: d.tokens.clone(), scores: d.scores.clone(), types: d.types.clone(), ..d }).unwrap();
        // spaces are kept (escaped) and the prefix is added once
        assert_eq!(no_merge.normalize("a  b"), "\u{2581}a\u{2581}\u{2581}b");
        assert_eq!(no_merge.normalize(" a"), "\u{2581}\u{2581}a");
        d = UnigramData { tokens: vocab().iter().map(|t| t.0.to_string()).collect(), scores: vocab().iter().map(|t| t.1).collect(), types: vocab().iter().map(|t| t.2).collect(), charsmap: vec![], unk: 3, bos: None, eos: None, sep: None, add_bos: false, add_eos: false, add_sep: false, add_space_prefix: false, remove_extra_whitespaces: true, treat_whitespace_as_suffix: false };
        let u = Unigram::new(d).unwrap();
        // no dummy prefix flag, but merging still puts the mark in front of each word
        assert_eq!(u.normalize("a  b "), "\u{2581}a\u{2581}b");
    }

    #[test]
    fn corrupted_charsmaps_are_refused_not_followed() {
        let d = |cm: Vec<u8>| Unigram::new(UnigramData { tokens: vec!["<unk>".into(), "a".into()], scores: vec![0.0, -1.0], types: vec![2, 1], charsmap: cm, unk: 0, bos: None, eos: None, sep: None, add_bos: false, add_eos: false, add_sep: false, add_space_prefix: false, remove_extra_whitespaces: false, treat_whitespace_as_suffix: false });
        assert!(d(vec![1, 2]).is_err());
        assert!(d(vec![0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0]).is_err());
        // a structurally valid but empty array must not panic on lookups
        let u = d(vec![4, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(u.normalize("a"), "a");
    }
}
