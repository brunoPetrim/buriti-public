//! The `model` of a `tokenizer.json`: `BPE` (with `byte_fallback`, `ignore_merges`, `fuse_unk`, `continuing_subword_prefix`,
//! `end_of_word_suffix`; `dropout` is ignored, as at inference), `Unigram` (Viterbi over the scores, `unk_id`, `byte_fallback`),
//! `WordPiece` and `WordLevel`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use serde_json::Value as Json;

use super::{plant, unsupported, TjResult, MAX_VOCAB};

#[derive(Debug, Clone)]
pub enum Model {
    Bpe(Bpe),
    Unigram(Unigram),
    WordPiece(WordPiece),
    WordLevel(WordLevel),
}

/// id -> token text, sparse ids allowed.
#[derive(Debug, Clone, Default)]
struct Rev(Vec<Option<String>>);

impl Rev {
    fn build(map: &HashMap<String, u32>) -> TjResult<Rev> {
        let max = map.values().copied().max().map_or(0, |m| m as usize + 1);
        if max > MAX_VOCAB {
            return Err(unsupported(&format!("vocabulary id {max} is out of range")));
        }
        let mut v: Vec<Option<String>> = vec![None; max];
        for (t, id) in map {
            v[*id as usize] = Some(t.clone());
        }
        Ok(Rev(v))
    }
    fn get(&self, id: u32) -> Option<&str> {
        self.0.get(id as usize).and_then(|o| o.as_deref())
    }
}

fn vocab_map(model: &Json) -> TjResult<HashMap<String, u32>> {
    let obj = model.get("vocab").and_then(|v| v.as_object()).ok_or_else(|| unsupported("model without a vocab object"))?;
    if obj.len() > MAX_VOCAB {
        return Err(unsupported("vocabulary too large"));
    }
    let mut map = HashMap::with_capacity(obj.len());
    for (t, id) in obj {
        let id = id.as_u64().filter(|i| *i < MAX_VOCAB as u64).ok_or_else(|| unsupported("a vocabulary id is not a small number"))?;
        map.insert(t.clone(), id as u32);
    }
    Ok(map)
}

fn opt_str(model: &Json, key: &str) -> Option<String> {
    model.get(key).and_then(|s| s.as_str()).map(str::to_string)
}

fn byte_token(b: u8) -> String {
    format!("<0x{b:02X}>")
}

impl Model {
    pub fn from_json(model: &Json) -> TjResult<Model> {
        let ty = model.get("type").and_then(|t| t.as_str()).unwrap_or(if model.get("merges").is_some() { "BPE" } else { "" });
        match ty {
            "BPE" => Bpe::from_json(model).map(Model::Bpe),
            "Unigram" => Unigram::from_json(model).map(Model::Unigram),
            "WordPiece" => WordPiece::from_json(model).map(Model::WordPiece),
            "WordLevel" => WordLevel::from_json(model).map(Model::WordLevel),
            other => Err(unsupported(&format!("model type {other:?}"))),
        }
    }

    /// Forbids vocabulary pieces (Unigram only; the other models cannot reach an added token through their rules).
    pub fn ban_pieces(&mut self, ids: &[u32]) {
        if let Model::Unigram(m) = self {
            m.banned.extend(ids.iter().copied());
        }
    }

    /// Token ids of one pre-tokenized piece.
    pub fn encode(&self, piece: &str) -> TjResult<Vec<u32>> {
        match self {
            Model::Bpe(m) => Ok(m.encode(piece)),
            Model::Unigram(m) => m.encode(piece),
            Model::WordPiece(m) => m.encode(piece),
            Model::WordLevel(m) => m.encode(piece),
        }
    }

    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        match self {
            Model::Bpe(m) => m.vocab.get(t).copied(),
            Model::Unigram(m) => m.map.get(t).copied(),
            Model::WordPiece(m) => m.vocab.get(t).copied(),
            Model::WordLevel(m) => m.vocab.get(t).copied(),
        }
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        match self {
            Model::Bpe(m) => m.rev.get(id),
            Model::Unigram(m) => m.pieces.get(id as usize).map(|p| p.0.as_str()),
            Model::WordPiece(m) => m.rev.get(id),
            Model::WordLevel(m) => m.rev.get(id),
        }
    }

    /// One past the largest id of the model's own vocabulary (holes included; `vocab_size` counts only the tokens).
    pub fn id_bound(&self) -> usize {
        match self {
            Model::Bpe(m) => m.rev.0.len(),
            Model::Unigram(m) => m.pieces.len(),
            Model::WordPiece(m) => m.rev.0.len(),
            Model::WordLevel(m) => m.rev.0.len(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Model::Bpe(m) => m.vocab.len(),
            Model::Unigram(m) => m.pieces.len(),
            Model::WordPiece(m) => m.vocab.len(),
            Model::WordLevel(m) => m.vocab.len(),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// BPE
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Bpe {
    vocab: HashMap<String, u32>,
    rev: Rev,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    unk: Option<u32>,
    prefix: Option<String>,
    suffix: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    ignore_merges: bool,
}

impl Bpe {
    fn from_json(model: &Json) -> TjResult<Bpe> {
        let vocab = vocab_map(model)?;
        let rev = Rev::build(&vocab)?;
        let prefix = opt_str(model, "continuing_subword_prefix").filter(|s| !s.is_empty());
        let suffix = opt_str(model, "end_of_word_suffix").filter(|s| !s.is_empty());
        let unk = match opt_str(model, "unk_token") {
            Some(t) => Some(*vocab.get(&t).ok_or_else(|| unsupported(&format!("unk_token {t:?} is not in the vocabulary")))?),
            None => None,
        };
        let list = match model.get("merges") {
            Some(Json::Array(m)) => m.as_slice(),
            None => &[],
            _ => return Err(unsupported("merges is not a list")),
        };
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(list.len());
        let plen = prefix.as_ref().map_or(0, |p| p.len());
        for (i, m) in list.iter().enumerate() {
            let (a, b) = match m {
                Json::String(s) => match s.split_once(' ') {
                    Some((a, b)) if !b.contains(' ') => (a.to_string(), b.to_string()),
                    _ => return Err(unsupported("a merge is not two tokens separated by one space")),
                },
                Json::Array(p) if p.len() == 2 => match (p[0].as_str(), p[1].as_str()) {
                    (Some(a), Some(b)) => (a.to_string(), b.to_string()),
                    _ => return Err(unsupported("a merge pair is not made of two strings")),
                },
                _ => return Err(unsupported("a merge entry is neither a string nor a pair")),
            };
            let a_id = *vocab.get(&a).ok_or_else(|| unsupported(&format!("merge {i}: token {a:?} is not in the vocabulary")))?;
            let b_id = *vocab.get(&b).ok_or_else(|| unsupported(&format!("merge {i}: token {b:?} is not in the vocabulary")))?;
            let tail = if plen > 0 && b.starts_with(prefix.as_deref().unwrap_or("")) { &b[plen..] } else { &b[..] };
            let new_tok = format!("{a}{tail}");
            let new_id = *vocab.get(&new_tok).ok_or_else(|| unsupported(&format!("merge {i}: result {new_tok:?} is not in the vocabulary")))?;
            let rank = if plant(1) { (list.len() - i) as u32 } else { i as u32 };
            merges.insert((a_id, b_id), (rank, new_id));
        }
        Ok(Bpe {
            vocab,
            rev,
            merges,
            unk,
            prefix,
            suffix,
            fuse_unk: model.get("fuse_unk").and_then(|b| b.as_bool()).unwrap_or(false),
            byte_fallback: model.get("byte_fallback").and_then(|b| b.as_bool()).unwrap_or(false),
            ignore_merges: model.get("ignore_merges").and_then(|b| b.as_bool()).unwrap_or(false),
        })
    }

    fn encode(&self, word: &str) -> Vec<u32> {
        if word.is_empty() {
            return Vec::new();
        }
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(word) {
                return vec![id];
            }
        }
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut syms: Vec<u32> = Vec::with_capacity(n);
        // a run of unknown characters not written yet (`fuse_unk` extends it, otherwise it is flushed at the next character)
        let mut pending_unk: Option<u32> = None;
        for (i, &c) in chars.iter().enumerate() {
            let mut tok = String::new();
            if i > 0 {
                if let Some(p) = &self.prefix {
                    tok.push_str(p);
                }
            }
            tok.push(c);
            if i + 1 == n {
                if let Some(s) = &self.suffix {
                    tok.push_str(s);
                }
            }
            if let Some(&id) = self.vocab.get(&tok) {
                if let Some(u) = pending_unk.take() {
                    syms.push(u);
                }
                syms.push(id);
                continue;
            }
            if self.byte_fallback && !plant(2) {
                let ids: Option<Vec<u32>> = tok.bytes().map(|b| self.vocab.get(&byte_token(b)).copied()).collect();
                if let Some(ids) = ids {
                    // as in the `tokenizers` crate, a pending unknown is NOT written before the byte tokens
                    syms.extend(ids);
                    continue;
                }
            }
            if let Some(unk) = self.unk {
                match (pending_unk, self.fuse_unk) {
                    (Some(_), true) => {}
                    (Some(prev), false) => {
                        syms.push(prev);
                        pending_unk = Some(unk);
                    }
                    (None, _) => pending_unk = Some(unk),
                }
            }
        }
        if let Some(u) = pending_unk.take() {
            syms.push(u);
        }
        self.merge_all(syms)
    }

    /// Merge by rank, lowest first, ties to the leftmost pair (the `tokenizers` algorithm: a doubly linked list of symbols and a
    /// heap with lazy invalidation).
    fn merge_all(&self, ids: Vec<u32>) -> Vec<u32> {
        if ids.len() < 2 || self.merges.is_empty() {
            return ids;
        }
        #[derive(Clone, Copy)]
        struct Sym {
            id: u32,
            prev: isize,
            next: isize,
            alive: bool,
        }
        let n = ids.len();
        let mut syms: Vec<Sym> = ids.iter().enumerate().map(|(i, &id)| Sym { id, prev: i as isize - 1, next: if i + 1 == n { -1 } else { i as isize + 1 }, alive: true }).collect();
        // (rank, position, merged id, left id, right id)
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&(rank, new)) = self.merges.get(&(syms[i].id, syms[i + 1].id)) {
                heap.push(Reverse((rank, i, new)));
            }
        }
        while let Some(Reverse((_rank, pos, new_id))) = heap.pop() {
            if !syms[pos].alive || syms[pos].next < 0 {
                continue;
            }
            let right = syms[pos].next as usize;
            // a stale entry: the pair at `pos` is no longer the one that was queued
            match self.merges.get(&(syms[pos].id, syms[right].id)) {
                Some(&(_, nid)) if nid == new_id => {}
                _ => continue,
            }
            syms[pos].id = new_id;
            syms[pos].next = syms[right].next;
            syms[right].alive = false;
            if syms[right].next >= 0 {
                let nn = syms[right].next as usize;
                syms[nn].prev = pos as isize;
            }
            // new pairs around the merged symbol
            if syms[pos].prev >= 0 {
                let p = syms[pos].prev as usize;
                if let Some(&(rank, nid)) = self.merges.get(&(syms[p].id, syms[pos].id)) {
                    heap.push(Reverse((rank, p, nid)));
                }
            }
            if syms[pos].next >= 0 {
                let nx = syms[pos].next as usize;
                if let Some(&(rank, nid)) = self.merges.get(&(syms[pos].id, syms[nx].id)) {
                    heap.push(Reverse((rank, pos, nid)));
                }
            }
        }
        syms.iter().filter(|s| s.alive).map(|s| s.id).collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Unigram
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Unigram {
    pieces: Vec<(String, f64)>,
    map: HashMap<String, u32>,
    unk_id: Option<u32>,
    byte_fallback: bool,
    max_chars: usize,
    unk_score: f64,
    /// Ids that the best-path search must never use: the added tokens. They are reached only through the added-token split (which
    /// honours `parse_special`); as plain vocabulary pieces they would let typed text such as `<|im_end|>` become the special token.
    banned: std::collections::HashSet<u32>,
}

impl Unigram {
    fn from_json(model: &Json) -> TjResult<Unigram> {
        let list = model.get("vocab").and_then(|v| v.as_array()).ok_or_else(|| unsupported("Unigram model without a vocab list"))?;
        if list.len() > MAX_VOCAB {
            return Err(unsupported("vocabulary too large"));
        }
        let mut pieces = Vec::with_capacity(list.len());
        let mut map = HashMap::with_capacity(list.len());
        let mut max_chars = 1;
        let mut min_score = f64::INFINITY;
        for (i, e) in list.iter().enumerate() {
            let (t, s) = match e.as_array().map(|a| a.as_slice()) {
                Some([t, s]) => (t.as_str(), s.as_f64()),
                _ => return Err(unsupported("a Unigram vocab entry is not [piece, score]")),
            };
            let (t, s) = match (t, s) {
                (Some(t), Some(s)) => (t, s),
                _ => return Err(unsupported("a Unigram vocab entry is not [text, number]")),
            };
            max_chars = max_chars.max(t.chars().count());
            min_score = min_score.min(s);
            pieces.push((t.to_string(), s));
            map.entry(t.to_string()).or_insert(i as u32);
        }
        let unk_id = match model.get("unk_id") {
            None | Some(Json::Null) => None,
            Some(v) => {
                let id = v.as_u64().filter(|i| (*i as usize) < pieces.len()).ok_or_else(|| unsupported("unk_id is not a vocabulary index"))?;
                Some(id as u32)
            }
        };
        if !min_score.is_finite() {
            min_score = 0.0;
        }
        Ok(Unigram { pieces, map, unk_id, byte_fallback: model.get("byte_fallback").and_then(|b| b.as_bool()).unwrap_or(false), max_chars, unk_score: min_score - 10.0, banned: std::collections::HashSet::new() })
    }

    fn encode(&self, text: &str) -> TjResult<Vec<u32>> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        // best path ending at each position: (score, start, id); `None` = unreachable
        let mut best: Vec<Option<(f64, usize, u32)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, 0));
        for start in 0..n {
            let base = match best[start] {
                Some((s, _, _)) => s,
                None => continue,
            };
            let mut has_single = false;
            let mut piece = String::new();
            for len in 1..=self.max_chars.min(n - start) {
                piece.push(chars[start + len - 1]);
                if let Some(&id) = self.map.get(&piece).filter(|id| !self.banned.contains(id)) {
                    if len == 1 {
                        has_single = true;
                    }
                    let cand = base + self.pieces[id as usize].1;
                    let better = match best[start + len] {
                        None => true,
                        Some((s, _, _)) => !plant(4) && cand > s, // planted bug 4: the first path that reaches a position always wins
                    };
                    if better {
                        best[start + len] = Some((cand, start, id));
                    }
                }
            }
            if !has_single {
                if let Some(unk) = self.unk_id {
                    let cand = base + self.unk_score;
                    let better = match best[start + 1] {
                        None => true,
                        Some((s, _, _)) => cand > s,
                    };
                    if better {
                        best[start + 1] = Some((cand, start, unk));
                    }
                }
            }
        }
        if best[n].is_none() {
            return Err(unsupported("a Unigram piece cannot be segmented and the model has no unk_id"));
        }
        let mut path: Vec<(usize, usize, u32)> = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, start, id) = best[end].ok_or_else(|| unsupported("broken Unigram path"))?;
            path.push((start, end, id));
            end = start;
        }
        path.reverse();
        let mut out: Vec<u32> = Vec::with_capacity(path.len());
        let mut last_was_unk = false;
        for (start, end, id) in path {
            if Some(id) == self.unk_id {
                if self.byte_fallback {
                    let s: String = chars[start..end].iter().collect();
                    let ids: Option<Vec<u32>> = s.bytes().map(|b| self.map.get(&byte_token(b)).copied()).collect();
                    if let Some(ids) = ids {
                        out.extend(ids);
                        last_was_unk = false;
                        continue;
                    }
                }
                if last_was_unk {
                    continue; // fuse_unk
                }
                last_was_unk = true;
            } else {
                last_was_unk = false;
            }
            out.push(id);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// WordPiece and WordLevel
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WordPiece {
    vocab: HashMap<String, u32>,
    rev: Rev,
    unk: String,
    prefix: String,
    max_chars: usize,
}

impl WordPiece {
    fn from_json(model: &Json) -> TjResult<WordPiece> {
        let vocab = vocab_map(model)?;
        let rev = Rev::build(&vocab)?;
        Ok(WordPiece {
            vocab,
            rev,
            unk: opt_str(model, "unk_token").unwrap_or_else(|| "[UNK]".into()),
            prefix: opt_str(model, "continuing_subword_prefix").unwrap_or_else(|| "##".into()),
            max_chars: model.get("max_input_chars_per_word").and_then(|n| n.as_u64()).unwrap_or(100).min(1_000_000) as usize,
        })
    }

    fn unk_id(&self) -> TjResult<u32> {
        self.vocab.get(&self.unk).copied().ok_or_else(|| unsupported(&format!("WordPiece unk_token {:?} is not in the vocabulary", self.unk)))
    }

    fn encode(&self, word: &str) -> TjResult<Vec<u32>> {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > self.max_chars {
            return Ok(vec![self.unk_id()?]);
        }
        let mut out = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found: Option<u32> = None;
            while start < end {
                let mut sub: String = chars[start..end].iter().collect();
                if start > 0 {
                    sub = format!("{}{sub}", self.prefix);
                }
                if let Some(&id) = self.vocab.get(&sub) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    out.push(id);
                    start = end;
                }
                None => return Ok(vec![self.unk_id()?]), // the whole word is unknown
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct WordLevel {
    vocab: HashMap<String, u32>,
    rev: Rev,
    unk: String,
}

impl WordLevel {
    fn from_json(model: &Json) -> TjResult<WordLevel> {
        let vocab = vocab_map(model)?;
        let rev = Rev::build(&vocab)?;
        Ok(WordLevel { vocab, rev, unk: opt_str(model, "unk_token").unwrap_or_else(|| "<unk>".into()) })
    }

    fn encode(&self, word: &str) -> TjResult<Vec<u32>> {
        if let Some(&id) = self.vocab.get(word) {
            return Ok(vec![id]);
        }
        self.vocab.get(&self.unk).map(|&id| vec![id]).ok_or_else(|| unsupported(&format!("WordLevel unk_token {:?} is not in the vocabulary", self.unk)))
    }
}
