//! The byte-level BPE vocabulary of the tiny trainer: trainer, encode, decode, hash, file and the GGUF tokenizer keys.
//!
//! **The rules of the trainer** (all of them deterministic; none depends on the order of a hash table):
//! 1. The text is cut into pre-tokens by the "deepseek-llm" expressions of the engine (`native/deepseek2/pretok.rs`); a pair is only
//!    counted INSIDE a pre-token. A pre-token made only of numbers (expression 6, `\p{N}+`) is counted one character at a time, so no
//!    merge is learnt between two digits (llama.cpp and the own engine cut numbers in runs, the Hugging Face `tokenizer.json` of
//!    DeepSeek cuts them one by one: with no digit-digit merge the ids are the same for ASCII digits either way).
//! 2. Each step merges the pair with the highest count (occurrences weighted by how often the pre-token was seen).
//!    **Tie rule: among pairs with the same count the one with the smallest left id wins, then the smallest right id.**
//! 3. A pair whose joined bytes already are a token is never merged (it is dropped from the candidates), so every merge makes a NEW
//!    token, merge `i` makes the id `256 + i`, and no two tokens have the same text.
//! 4. The training stops at the asked size or when no pair is seen at least `min_count` times.
//!
//! **Encoding** is the greedy rule of GPT-2: inside a pre-token, merge the pair with the lowest rank until no pair has one. The own
//! engine (`Tokenizer::bpe`, `native/tokenizer.rs`) and llama.cpp (`llm_tokenizer_bpe_session::tokenize`, `src/llama-vocab.cpp`, read at
//! tag b6000: a queue ordered by rank, then by position) merge ONE occurrence at a time; merging every occurrence of the lowest rank
//! from left to right, as here, gives the same symbols because of rule 3 (a new symbol only forms pairs of a HIGHER rank than the one
//! that made it). The test `a72_td_engine_tokenizer_agrees` holds this against the engine's own tokenizer.

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use super::td_plant;
use crate::native::gguf::Value;

/// `tokenizer.ggml.pre` of the exported file.
pub(crate) const PRE_TOKENIZER: &str = "deepseek-llm";
/// The texts of the two control tokens, the ones of the DeepSeek-V2 vocabulary (the engine also finds them by these texts).
pub(crate) const BOS_TEXT: &str = "<｜begin▁of▁sentence｜>";
pub(crate) const EOS_TEXT: &str = "<｜end▁of▁sentence｜>";
/// The smallest vocabulary: the 256 bytes and the two control tokens.
pub(crate) const MIN_VOCAB: usize = 258;
pub(crate) const MAX_VOCAB: usize = 1 << 20;

const VOCAB_MAGIC: &[u8; 8] = b"BTDVOC01";
/// The encoder remembers the ids of at most this many distinct pre-tokens (then it starts again), none longer than `CACHE_PIECE`.
const CACHE_ENTRIES: usize = 200_000;
const CACHE_PIECE: usize = 64;

/// The GPT-2 byte to character table, the same as `Tokenizer::from_gguf_with` builds (`native/tokenizer.rs`, "tabela byte <-> unicode
/// do GPT-2"): a printable byte is its own code point, the others are 256, 257, ... in byte order.
fn byte_table() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        t[b as usize] = if printable {
            char::from_u32(b).unwrap_or('\0')
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap_or('\0')
        };
    }
    t
}

/// Calls `f` with every pre-token of `bytes`, in order; the pieces cover `bytes` exactly. Valid UTF-8 goes through the pre-tokenizer of
/// the engine; a byte that is not part of valid UTF-8 is a piece by itself (the engine never sees such a byte: its input is a string).
pub(crate) fn for_each_piece(bytes: &[u8], f: &mut dyn FnMut(&[u8])) {
    let mut rest = bytes;
    let mut chars: Vec<char> = Vec::new();
    while !rest.is_empty() {
        let (valid_len, bad_len) = match std::str::from_utf8(rest) {
            Ok(_) => (rest.len(), 0),
            Err(e) => {
                let k = e.valid_up_to();
                (k, e.error_len().unwrap_or(rest.len() - k))
            }
        };
        if let Ok(text) = std::str::from_utf8(&rest[..valid_len]) {
            text_pieces(text, &mut chars, f);
        }
        let bad = &rest[valid_len..valid_len + bad_len];
        // planted defect 4: the bytes that are not UTF-8 are dropped
        if !td_plant(4) {
            for b in bad {
                f(std::slice::from_ref(b));
            }
        }
        rest = &rest[valid_len + bad_len..];
    }
}

/// The pre-tokens of a text. Expression 1 of the pre-tokenizer cuts at every `\r` and `\n` before any other expression looks at the
/// text, and the other five work inside the pieces it leaves, so pre-tokenizing line by line gives the pieces of the whole text (test
/// `a72_td_pieces_line_by_line_equal_the_whole_text`) and the memory used is one line, not one document.
fn text_pieces(text: &str, chars: &mut Vec<char>, f: &mut dyn FnMut(&[u8])) {
    for line in text.split_inclusive(|c: char| c == '\n' || c == '\r') {
        let ends = line.ends_with('\n') || line.ends_with('\r');
        let (body, end) = line.split_at(line.len() - usize::from(ends));
        if !body.is_empty() {
            chars.clear();
            chars.extend(body.chars());
            let mut at = 0usize;
            for (a, b) in crate::native::ds2_pretok_split(&chars[..]) {
                let n: usize = chars[a..b].iter().map(|c| c.len_utf8()).sum();
                f(&body.as_bytes()[at..at + n]);
                at += n;
            }
        }
        if !end.is_empty() {
            f(end.as_bytes());
        }
    }
}

/// A pre-token made only of numbers (what expression 6 of the pre-tokenizer cuts out; `char::is_numeric` is the class the engine uses).
fn is_number_piece(p: &[u8]) -> bool {
    match std::str::from_utf8(p) {
        Ok(s) => !s.is_empty() && s.chars().all(|c| c.is_numeric()),
        Err(_) => false,
    }
}

fn count_word(words: &mut HashMap<Vec<u8>, u64>, p: &[u8]) {
    match words.get_mut(p) {
        Some(n) => *n += 1,
        None => {
            words.insert(p.to_vec(), 1);
        }
    }
}

/// A trained vocabulary. Ids: `0..=255` the bytes, `256 + i` the token of merge `i`, then BOS and EOS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Vocab {
    merges: Vec<(u32, u32)>,
    /// the bytes of every token but the two control tokens
    tokens: Vec<Vec<u8>>,
    rank: HashMap<(u32, u32), u32>,
}

impl Vocab {
    /// The vocabulary of a list of merges (in rank order). A merge that names a token made later, or that repeats a token, is refused.
    pub(crate) fn from_merges(merges: Vec<(u32, u32)>) -> Result<Vocab, String> {
        if merges.len() > MAX_VOCAB - MIN_VOCAB {
            return Err("tokenizer vocabulary: too many merges".into());
        }
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut seen: HashSet<Vec<u8>> = tokens.iter().cloned().collect();
        let mut rank = HashMap::with_capacity(merges.len());
        for (i, &(a, b)) in merges.iter().enumerate() {
            let n = tokens.len() as u32;
            if a >= n || b >= n {
                return Err(format!("tokenizer vocabulary: merge {i} names a token that does not exist yet"));
            }
            let mut t = tokens[a as usize].clone();
            t.extend_from_slice(&tokens[b as usize]);
            if !seen.insert(t.clone()) {
                return Err(format!("tokenizer vocabulary: merge {i} repeats an existing token"));
            }
            rank.insert((a, b), i as u32);
            tokens.push(t);
        }
        Ok(Vocab { merges, tokens, rank })
    }

    /// Every token, the two control tokens included (`<type>.vocab_size` of the exported model).
    pub(crate) fn len(&self) -> usize {
        self.tokens.len() + 2
    }
    /// The beginning-of-text token: the first id after the merges.
    pub(crate) fn bos(&self) -> u32 {
        self.tokens.len() as u32
    }
    /// The end-of-text token: the last id.
    pub(crate) fn eos(&self) -> u32 {
        self.tokens.len() as u32 + 1
    }
    pub(crate) fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }
    /// The bytes of a token; nothing for BOS, EOS and an id outside the vocabulary.
    pub(crate) fn token_bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map(|t| &t[..]).unwrap_or(&[])
    }

    /// The bytes of a list of ids (BOS and EOS write nothing).
    pub(crate) fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id));
        }
        out
    }

    /// The ids of ONE pre-token, appended to `out`: the pair of the lowest rank is merged (every occurrence, left to right) until no
    /// neighbouring pair has a rank.
    pub(crate) fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        let start = out.len();
        out.extend(piece.iter().map(|&b| b as u32));
        loop {
            let mut best: Option<u32> = None;
            for w in out[start..].windows(2) {
                if let Some(&r) = self.rank.get(&(w[0], w[1])) {
                    let better = match best {
                        None => true,
                        // planted defect 3: the HIGHEST rank first
                        Some(b) => {
                            if td_plant(3) {
                                r > b
                            } else {
                                r < b
                            }
                        }
                    };
                    if better {
                        best = Some(r);
                    }
                }
            }
            let Some(r) = best else { break };
            let (a, b) = self.merges[r as usize];
            let new = 256 + r;
            let (mut w, mut i) = (start, start);
            while i < out.len() {
                if i + 1 < out.len() && out[i] == a && out[i + 1] == b {
                    out[w] = new;
                    i += 2;
                } else {
                    out[w] = out[i];
                    i += 1;
                }
                w += 1;
            }
            out.truncate(w);
        }
    }

    /// The ids of a text given as bytes, with no BOS and no EOS. `decode(encode(x)) == x` for ANY bytes.
    pub(crate) fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len() / 2 + 1);
        for_each_piece(bytes, &mut |p: &[u8]| self.encode_piece(p, &mut out));
        out
    }

    /// The name of this vocabulary: SHA-256 of the pre-tokenizer and of the merges in order (the tokens and the ids follow from them).
    /// The token file stores it, and a token file made with another vocabulary is refused.
    pub(crate) fn hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"buriti tinydata vocabulary v1\n");
        h.update(PRE_TOKENIZER.as_bytes());
        h.update([0u8]);
        h.update((self.merges.len() as u64).to_le_bytes());
        // planted defect 11: only the NUMBER of merges is hashed
        if !td_plant(11) {
            for &(a, b) in &self.merges {
                h.update(a.to_le_bytes());
                h.update(b.to_le_bytes());
            }
        }
        let d = h.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&d);
        out
    }

    /// The vocabulary file: `BTDVOC01`, the number of merges (u32), the pairs (two u32 each, little endian) and the SHA-256 of all of
    /// that. A file that was cut or changed does not load.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + 8 * self.merges.len() + 32);
        out.extend_from_slice(VOCAB_MAGIC);
        out.extend_from_slice(&(self.merges.len() as u32).to_le_bytes());
        for &(a, b) in &self.merges {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
        }
        let d = Sha256::digest(&out);
        out.extend_from_slice(&d);
        out
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Vocab, String> {
        let bad = || "the vocabulary file is damaged or cut short".to_string();
        if bytes.len() < 12 + 32 || &bytes[..8] != VOCAB_MAGIC {
            return Err(bad());
        }
        let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if n > MAX_VOCAB - MIN_VOCAB || bytes.len() != 12 + 8 * n + 32 {
            return Err(bad());
        }
        let body = &bytes[..12 + 8 * n];
        let d = Sha256::digest(body);
        if d[..] != bytes[12 + 8 * n..] {
            return Err(bad());
        }
        let word = |at: usize| u32::from_le_bytes([body[at], body[at + 1], body[at + 2], body[at + 3]]);
        let merges: Vec<(u32, u32)> = (0..n).map(|i| (word(12 + 8 * i), word(16 + 8 * i))).collect();
        Vocab::from_merges(merges)
    }

    pub(crate) fn save(&self, path: &std::path::Path) -> Result<(), String> {
        std::fs::write(path, self.to_bytes()).map_err(|e| format!("cannot write the vocabulary file: {e}"))
    }

    pub(crate) fn load(path: &std::path::Path) -> Result<Vocab, String> {
        let len = std::fs::metadata(path).map_err(|e| format!("cannot open the vocabulary file: {e}"))?.len();
        if len > (12 + 8 * (MAX_VOCAB - MIN_VOCAB) + 32) as u64 {
            return Err("the vocabulary file is damaged or cut short".into());
        }
        Vocab::from_bytes(&std::fs::read(path).map_err(|e| format!("cannot read the vocabulary file: {e}"))?)
    }

    /// The text a GGUF stores for a token (`tokenizer.ggml.tokens`): the bytes through the GPT-2 table, or the control text.
    pub(crate) fn token_text(&self, id: u32) -> String {
        if id == self.bos() {
            return BOS_TEXT.to_string();
        }
        if id == self.eos() {
            return EOS_TEXT.to_string();
        }
        let table = byte_table();
        self.token_bytes(id).iter().map(|&b| table[b as usize]).collect()
    }

    /// The tokenizer keys the export (DS-8d) writes into the GGUF, with their values. On disk `tokens` and `merges` are arrays of
    /// strings, `token_type` an array of INT32 (1 = normal, 3 = control), the two ids UINT32 and the two flags BOOL. No
    /// `tokenizer.chat_template` is written: the engine accepts a `deepseek2` file without one (`check_template`), and a model
    /// trained on stories has no chat format.
    pub(crate) fn gguf_tokenizer_meta(&self) -> Vec<(String, Value)> {
        let table = byte_table();
        let text = |t: &[u8]| -> String { t.iter().map(|&b| table[b as usize]).collect() };
        let mut tokens: Vec<Value> = self.tokens.iter().map(|t| Value::S(text(t))).collect();
        tokens.push(Value::S(BOS_TEXT.to_string()));
        tokens.push(Value::S(EOS_TEXT.to_string()));
        let mut types: Vec<Value> = vec![Value::I(1); self.tokens.len()];
        types.push(Value::I(3));
        types.push(Value::I(3));
        // the byte table has no character for a plain space (byte 32 is not "printable" there), so the one space of a merge line is
        // the separator, which is how the engine and llama.cpp (`word.find(' ', 1)`) cut it
        let merges: Vec<Value> = self.merges.iter().map(|&(a, b)| Value::S(format!("{} {}", text(&self.tokens[a as usize]), text(&self.tokens[b as usize])))).collect();
        vec![
            ("tokenizer.ggml.model".to_string(), Value::S("gpt2".to_string())),
            ("tokenizer.ggml.pre".to_string(), Value::S(PRE_TOKENIZER.to_string())),
            ("tokenizer.ggml.tokens".to_string(), Value::A(tokens)),
            ("tokenizer.ggml.token_type".to_string(), Value::A(types)),
            ("tokenizer.ggml.merges".to_string(), Value::A(merges)),
            ("tokenizer.ggml.bos_token_id".to_string(), Value::U(self.bos() as u64)),
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U(self.eos() as u64)),
            ("tokenizer.ggml.add_bos_token".to_string(), Value::B(true)),
            ("tokenizer.ggml.add_eos_token".to_string(), Value::B(false)),
        ]
    }
}

/// Counts the pre-tokens of the training text; `finish` learns the merges. The memory used is one entry per DISTINCT pre-token.
pub(crate) struct Trainer {
    words: HashMap<Vec<u8>, u64>,
}

impl Trainer {
    pub(crate) fn new() -> Trainer {
        Trainer { words: HashMap::new() }
    }

    /// Adds a piece of text that ends where a line ends (a document, a paragraph, a line).
    pub(crate) fn feed(&mut self, text: &[u8]) {
        // planted defect 9: the text is not cut into pre-tokens
        if td_plant(9) {
            count_word(&mut self.words, text);
            return;
        }
        let words = &mut self.words;
        for_each_piece(text, &mut |p: &[u8]| {
            // planted defect 12: a run of digits is one word
            if is_number_piece(p) && !td_plant(12) {
                if let Ok(s) = std::str::from_utf8(p) {
                    let mut buf = [0u8; 4];
                    for c in s.chars() {
                        count_word(words, c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            } else {
                count_word(words, p);
            }
        });
    }

    /// How many distinct pre-tokens were seen.
    pub(crate) fn distinct(&self) -> usize {
        self.words.len()
    }

    /// Learns the merges (the rules are at the top of this file). `vocab_size` counts the 256 bytes and the two control tokens.
    pub(crate) fn finish(self, vocab_size: usize, min_count: u64) -> Result<Vocab, String> {
        if !(MIN_VOCAB..=MAX_VOCAB).contains(&vocab_size) {
            return Err(format!("the vocabulary size must be between {MIN_VOCAB} and {MAX_VOCAB}"));
        }
        let min_count = min_count.max(1);
        let want = vocab_size - MIN_VOCAB;
        // a fixed order of the words (the counts below do not depend on it; it only makes a run easy to follow)
        let mut list: Vec<(Vec<u8>, u64)> = self.words.into_iter().collect();
        list.sort();
        let mut syms: Vec<Vec<u32>> = list.iter().map(|(w, _)| w.iter().map(|&b| b as u32).collect()).collect();
        // planted defect 2: every distinct word counts once
        let counts: Vec<u64> = list.iter().map(|(_, n)| if td_plant(2) { 1 } else { *n }).collect();
        drop(list);
        // how often each pair occurs, and the words where it may occur (a superset: a word stays listed after the pair left it)
        let mut pair_count: HashMap<(u32, u32), u64> = HashMap::new();
        let mut pair_words: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (wi, s) in syms.iter().enumerate() {
            for w in s.windows(2) {
                let p = (w[0], w[1]);
                *pair_count.entry(p).or_insert(0) += counts[wi];
                let v = pair_words.entry(p).or_default();
                if v.last() != Some(&(wi as u32)) {
                    v.push(wi as u32);
                }
            }
        }
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut seen: HashSet<Vec<u8>> = tokens.iter().cloned().collect();
        let mut merges: Vec<(u32, u32)> = Vec::with_capacity(want);
        while merges.len() < want {
            let mut best: Option<((u32, u32), u64)> = None;
            for (&p, &n) in &pair_count {
                if n < min_count {
                    continue;
                }
                let better = match best {
                    None => true,
                    // the tie rule: the smallest pair of ids. Planted defect 1: the largest
                    Some((bp, bn)) => n > bn || (n == bn && if td_plant(1) { p > bp } else { p < bp }),
                };
                if better {
                    best = Some((p, n));
                }
            }
            let Some(((a, b), _)) = best else { break };
            pair_count.remove(&(a, b));
            let places = pair_words.remove(&(a, b)).unwrap_or_default();
            let mut t = tokens[a as usize].clone();
            t.extend_from_slice(&tokens[b as usize]);
            if !seen.insert(t.clone()) {
                // rule 3: these bytes already are a token; the pair stays two tokens for ever
                continue;
            }
            let new = tokens.len() as u32;
            tokens.push(t);
            merges.push((a, b));
            for wi in places {
                let wi = wi as usize;
                if !syms[wi].windows(2).any(|w| w[0] == a && w[1] == b) {
                    continue; // listed twice, or the pair left this word in an earlier merge
                }
                let old = std::mem::take(&mut syms[wi]);
                let mut neu: Vec<u32> = Vec::with_capacity(old.len());
                let mut i = 0;
                while i < old.len() {
                    if i + 1 < old.len() && old[i] == a && old[i + 1] == b {
                        neu.push(new);
                        i += 2;
                    } else {
                        neu.push(old[i]);
                        i += 1;
                    }
                }
                let n = counts[wi];
                for w in old.windows(2) {
                    let p = (w[0], w[1]);
                    let gone = match pair_count.get_mut(&p) {
                        Some(c) => {
                            *c = c.saturating_sub(n);
                            *c == 0
                        }
                        None => false,
                    };
                    if gone {
                        pair_count.remove(&p);
                    }
                }
                for w in neu.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_count.entry(p).or_insert(0) += n;
                    let v = pair_words.entry(p).or_default();
                    if v.last() != Some(&(wi as u32)) {
                        v.push(wi as u32);
                    }
                }
                syms[wi] = neu;
            }
        }
        Vocab::from_merges(merges)
    }
}

/// Encodes whole texts with a memory of the pre-tokens already seen (a story text repeats the same few thousand words).
pub(crate) struct Encoder<'a> {
    vocab: &'a Vocab,
    cache: HashMap<Vec<u8>, Vec<u32>>,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(vocab: &'a Vocab) -> Encoder<'a> {
        Encoder { vocab, cache: HashMap::new() }
    }

    /// The ids of `bytes` appended to `out` (no BOS, no EOS); the same ids as `Vocab::encode`.
    pub(crate) fn encode_into(&mut self, bytes: &[u8], out: &mut Vec<u32>) {
        let vocab = self.vocab;
        let cache = &mut self.cache;
        for_each_piece(bytes, &mut |p: &[u8]| {
            if p.len() > CACHE_PIECE {
                vocab.encode_piece(p, out);
                return;
            }
            if let Some(ids) = cache.get(p) {
                out.extend_from_slice(ids);
                return;
            }
            let start = out.len();
            vocab.encode_piece(p, out);
            if cache.len() >= CACHE_ENTRIES {
                cache.clear();
            }
            cache.insert(p.to_vec(), out[start..].to_vec());
        });
    }
}
