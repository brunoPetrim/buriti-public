//! A generic tokenizer built from the model's own `tokenizer.json` (+ `tokenizer_config.json`, `special_tokens_map.json`):
//! the Hugging Face pipeline `added tokens -> normalizer -> pre-tokenizer -> model -> post-processor` for encoding and
//! `decoder` for decoding, written from the public format description (round a33, ROADMAP item 123).
//!
//! Where `super::tokenizer` converts the few byte-level / SentencePiece-style files it knows into GGUF tokenizer metadata and
//! refuses the rest, this module reads the file as it is: BPE (byte-level or not, `byte_fallback`, `ignore_merges`, prefix and
//! suffix markers), Unigram, WordPiece and WordLevel models; the normalizers `Sequence NFC NFD NFKC NFKD Lowercase StripAccents
//! Strip Prepend Append Replace BertNormalizer Nmt Precompiled`; the pre-tokenizers `Sequence ByteLevel Whitespace
//! WhitespaceSplit Punctuation Digits Metaspace CharDelimiterSplit Split BertPreTokenizer`; the post-processors
//! `TemplateProcessing RobertaProcessing BertProcessing ByteLevel Sequence`; the decoders `Sequence ByteLevel Metaspace
//! WordPiece Replace ByteFallback Fuse Strip`; `added_tokens` with `special normalized lstrip rstrip single_word`.
//!
//! Still refused (coded error `err_hf_tokjson`, never guessed): the `UnicodeScripts` pre-tokenizer, the `CTC` decoder, a regular
//! expression feature outside the engine's subset (see `regex.rs`), a Unicode property that is not a general category in a
//! pattern, and a model type other than the four above.
//!
//! USER TEXT NEVER BECOMES A SPECIAL TOKEN: `encode` takes `parse_special`; with `false`, added tokens marked `special` are not
//! looked for in the text (only the caller's template parts pass `true`).
//!
//! Not covered (also in the decision draft): offsets, truncation, padding, dropout (ignored at inference), grapheme clusters in
//! the `Precompiled` normalizer, the Unicode "unassigned" category in `BertNormalizer.clean_text`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::Value as Json;

use crate::errcode::coded;

pub mod decoder;
pub mod model;
pub mod normalizer;
pub mod post;
pub mod precompiled;
pub mod pretok;
pub mod regex;
pub mod tables;
pub mod uni;
pub mod wire;

#[cfg(test)]
mod tests;

use decoder::Decoder;
use model::Model;
use normalizer::Normalizer;
use post::{Encoding, Post};
use pretok::{PreTok, Split};

pub type TjResult<T> = Result<T, String>;

/// Largest vocabulary or id accepted.
pub(crate) const MAX_VOCAB: usize = 4_000_000;

/// The coded error for a `tokenizer.json` feature this reader does not support or a malformed value.
pub(crate) fn unsupported(what: &str) -> String {
    coded("err_hf_tokjson", &[what], format!("unsupported or malformed tokenizer.json feature: {what}"))
}

/// Planted bugs of round a33 (`BURITI_PLANT_A33_TOKJSON=<n>`, test builds only; read once per process).
/// 1 merge ranks reversed, 2 `byte_fallback` ignored, 3 `lstrip` ignored, 4 Unigram: the first path wins instead of the best,
/// 5 a normalizer `Sequence` runs backwards, 6 the post-processor is skipped, 7 a special token is parsed out of user text,
/// 8 off-by-one in the `Metaspace` `first` scheme, 9 `Precompiled` takes the shortest key instead of the longest,
/// 10 NFC composes across a blocking mark, 11 `single_word` ignored.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A33_TOKJSON").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ---------------------------------------------------------------------------------------------------------------------
// added tokens
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct AddedTok {
    id: u32,
    content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    special: bool,
    /// the text looked for: the content, normalized by the normalizer for a `normalized` token
    needle: String,
}

/// Added tokens matched on one kind of text (raw or normalized): first character -> candidates, longest first.
#[derive(Debug, Clone, Default)]
struct Matcher {
    by_first: HashMap<char, Vec<usize>>,
}

#[derive(Debug, Clone, Default)]
struct Added {
    toks: Vec<AddedTok>,
    raw: Matcher,
    norm: Matcher,
    by_content: HashMap<String, u32>,
    by_id: HashMap<u32, usize>,
    special_texts: HashSet<String>,
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

impl Added {
    fn from_json(list: &[Json], normalizer: Option<&Normalizer>) -> TjResult<Added> {
        let mut a = Added::default();
        let mut raw_idx = Vec::new();
        let mut norm_idx = Vec::new();
        for e in list {
            let id = e.get("id").and_then(|i| i.as_u64()).filter(|i| *i < MAX_VOCAB as u64).ok_or_else(|| unsupported("an added token without a usable id"))? as u32;
            let content = e.get("content").and_then(|c| c.as_str()).ok_or_else(|| unsupported("an added token without content"))?.to_string();
            if content.is_empty() {
                continue;
            }
            let b = |k: &str, d: bool| e.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
            let special = b("special", false);
            let normalized = b("normalized", !special);
            let needle = match (normalized, normalizer) {
                (true, Some(n)) => n.apply(&content)?,
                _ => content.clone(),
            };
            let idx = a.toks.len();
            a.toks.push(AddedTok { id, content: content.clone(), single_word: b("single_word", false) && !plant(11), lstrip: b("lstrip", false) && !plant(3), rstrip: b("rstrip", false), special, needle });
            a.by_content.insert(content.clone(), id);
            a.by_id.insert(id, idx);
            if special {
                a.special_texts.insert(content);
            }
            if normalized {
                norm_idx.push(idx);
            } else {
                raw_idx.push(idx);
            }
        }
        a.raw = a.matcher(&raw_idx);
        a.norm = a.matcher(&norm_idx);
        Ok(a)
    }

    fn matcher(&self, idxs: &[usize]) -> Matcher {
        let mut by_first: HashMap<char, Vec<usize>> = HashMap::new();
        for &i in idxs {
            if let Some(c) = self.toks[i].needle.chars().next() {
                by_first.entry(c).or_default().push(i);
            }
        }
        for v in by_first.values_mut() {
            v.sort_by(|x, y| self.toks[*y].needle.len().cmp(&self.toks[*x].needle.len()).then(x.cmp(y)));
        }
        Matcher { by_first }
    }

    /// Leftmost-longest match at or after byte `pos`.
    fn find(&self, m: &Matcher, text: &str, pos: usize, parse_special: bool) -> Option<(usize, usize, usize)> {
        for (off, c) in text[pos..].char_indices() {
            if let Some(list) = m.by_first.get(&c) {
                let at = pos + off;
                for &ti in list {
                    let t = &self.toks[ti];
                    if t.special && !parse_special {
                        continue;
                    }
                    if text[at..].starts_with(t.needle.as_str()) {
                        return Some((at, at + t.needle.len(), ti));
                    }
                }
            }
        }
        None
    }

    fn split(&self, m: &Matcher, splits: Vec<Split>, parse_special: bool) -> Vec<Split> {
        if m.by_first.is_empty() {
            return splits;
        }
        let mut out = Vec::with_capacity(splits.len() + 4);
        for sp in splits {
            if sp.token.is_some() {
                out.push(sp);
                continue;
            }
            let text = sp.text.as_str();
            let mut start_offset = 0usize;
            let mut pos = 0usize;
            while pos < text.len() {
                let (mut start, mut stop, ti) = match self.find(m, text, pos, parse_special) {
                    Some(f) => f,
                    None => break,
                };
                pos = stop;
                let tok = &self.toks[ti];
                if tok.single_word {
                    let start_ok = start == 0 || !text[..start].chars().next_back().is_some_and(is_word_char);
                    let stop_ok = stop == text.len() || !text[stop..].chars().next().is_some_and(is_word_char);
                    if !start_ok || !stop_ok {
                        continue;
                    }
                }
                if tok.lstrip {
                    while start > start_offset {
                        match text[..start].chars().next_back() {
                            Some(c) if c.is_whitespace() => start -= c.len_utf8(),
                            _ => break,
                        }
                    }
                }
                if tok.rstrip {
                    while stop < text.len() {
                        match text[stop..].chars().next() {
                            Some(c) if c.is_whitespace() => stop += c.len_utf8(),
                            _ => break,
                        }
                    }
                }
                if start_offset < start {
                    out.push(Split { text: text[start_offset..start].to_string(), token: None });
                }
                out.push(Split { text: text[start..stop].to_string(), token: Some(tok.id) });
                start_offset = stop;
                pos = pos.max(stop);
            }
            if start_offset < text.len() {
                out.push(Split { text: text[start_offset..].to_string(), token: None });
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the tokenizer
// ---------------------------------------------------------------------------------------------------------------------

/// Ids of the special tokens named by `tokenizer_config.json` / `special_tokens_map.json` (by text, looked up in the vocabulary).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecialIds {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
    pub pad: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    normalizer: Option<Normalizer>,
    pre: Option<PreTok>,
    model: Model,
    post: Option<Post>,
    decoder: Option<Decoder>,
    added: Added,
    pub special: SpecialIds,
    /// `add_bos_token` / `add_eos_token` of `tokenizer_config.json` (information for the caller: the post-processor of the file is
    /// what `encode` applies)
    pub add_bos: Option<bool>,
    pub add_eos: Option<bool>,
}

fn null_to_none(v: Option<&Json>) -> Option<&Json> {
    v.filter(|x| !x.is_null())
}

fn token_text(v: &Json) -> Option<String> {
    v.as_str().or_else(|| v.get("content").and_then(|c| c.as_str())).map(str::to_string)
}

impl Tokenizer {
    /// Builds the tokenizer from the text of `tokenizer.json` and the optional config files.
    pub fn from_json_str(tokenizer_json: &str, config: Option<&str>, special_map: Option<&str>) -> TjResult<Tokenizer> {
        let tj: Json = serde_json::from_str(tokenizer_json).map_err(|e| tokenizer::file_err("tokenizer.json", &format!("invalid JSON: {e}")))?;
        if !tj.is_object() {
            return Err(tokenizer::file_err("tokenizer.json", "not a JSON object"));
        }
        let tc: Option<Json> = match config {
            Some(c) => Some(serde_json::from_str(c).map_err(|e| tokenizer::file_err("tokenizer_config.json", &format!("invalid JSON: {e}")))?),
            None => None,
        };
        let sm: Option<Json> = match special_map {
            Some(c) => Some(serde_json::from_str(c).map_err(|e| tokenizer::file_err("special_tokens_map.json", &format!("invalid JSON: {e}")))?),
            None => None,
        };
        let normalizer = null_to_none(tj.get("normalizer")).map(Normalizer::from_json).transpose()?;
        let pre = null_to_none(tj.get("pre_tokenizer")).map(PreTok::from_json).transpose()?;
        let post = null_to_none(tj.get("post_processor")).map(Post::from_json).transpose()?;
        let decoder = null_to_none(tj.get("decoder")).map(Decoder::from_json).transpose()?;
        let model = Model::from_json(tj.get("model").filter(|m| m.is_object()).ok_or_else(|| tokenizer::file_err("tokenizer.json", "no \"model\" object"))?)?;
        let list: &[Json] = match tj.get("added_tokens") {
            Some(Json::Array(a)) => a.as_slice(),
            None | Some(Json::Null) => &[],
            _ => return Err(tokenizer::file_err("tokenizer.json", "added_tokens is not a list")),
        };
        let added = Added::from_json(list, normalizer.as_ref())?;
        let mut t = Tokenizer { normalizer, pre, model, post, decoder, added, special: SpecialIds::default(), add_bos: None, add_eos: None };
        // an added token is reached through the added-token split only, never as a plain piece of a Unigram vocabulary
        let added_ids: Vec<u32> = t.added.toks.iter().map(|x| x.id).collect();
        t.model.ban_pieces(&added_ids);
        let look = |key: &str| -> Option<u32> {
            for src in [tc.as_ref(), sm.as_ref()].into_iter().flatten() {
                if let Some(text) = src.get(key).and_then(token_text) {
                    if let Some(id) = t.token_to_id(&text) {
                        return Some(id);
                    }
                }
            }
            None
        };
        let special = SpecialIds { bos: look("bos_token"), eos: look("eos_token"), unk: look("unk_token"), pad: look("pad_token") };
        t.special = special;
        t.add_bos = tc.as_ref().and_then(|c| c.get("add_bos_token")).and_then(|b| b.as_bool());
        t.add_eos = tc.as_ref().and_then(|c| c.get("add_eos_token")).and_then(|b| b.as_bool());
        Ok(t)
    }

    pub fn token_to_id(&self, text: &str) -> Option<u32> {
        self.added.by_content.get(text).copied().or_else(|| self.model.token_to_id(text))
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        match self.added.by_id.get(&id) {
            Some(&i) => Some(self.added.toks[i].content.as_str()),
            None => self.model.id_to_token(id),
        }
    }

    /// Vocabulary size including the added tokens that are not already in the model.
    pub fn vocab_size(&self) -> usize {
        self.model.vocab_size() + self.added.toks.iter().filter(|t| self.model.token_to_id(&t.content).is_none()).count()
    }

    /// Is this id one of the added tokens marked `special`?
    pub fn is_special_id(&self, id: u32) -> bool {
        self.added.by_id.get(&id).is_some_and(|&i| self.added.toks[i].special)
    }

    /// The ids of one text, before the post-processor.
    fn encode_raw(&self, text: &str, parse_special: bool) -> TjResult<Vec<u32>> {
        let parse_special = parse_special || plant(7);
        let mut splits: Vec<Split> = if text.is_empty() { Vec::new() } else { vec![Split { text: text.to_string(), token: None }] };
        splits = self.added.split(&self.added.raw, splits, parse_special);
        if let Some(n) = &self.normalizer {
            for sp in splits.iter_mut() {
                if sp.token.is_none() {
                    sp.text = n.apply(&sp.text)?;
                }
            }
        }
        splits = self.added.split(&self.added.norm, splits, parse_special);
        splits.retain(|s| s.token.is_some() || !s.text.is_empty());
        if let Some(p) = &self.pre {
            splits = p.apply(splits)?;
        }
        let mut ids = Vec::with_capacity(splits.len() + 4);
        for sp in splits {
            match sp.token {
                Some(id) => ids.push(id),
                None => ids.extend(self.model.encode(&sp.text)?),
            }
        }
        Ok(ids)
    }

    /// Token ids of `text`. `add_special`: let the post-processor add BOS/EOS/CLS/SEP. `parse_special`: look for the added tokens
    /// marked `special` inside `text` (only for text written by the program, never for user text).
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> TjResult<Vec<u32>> {
        Ok(self.encode_pair(text, None, add_special, parse_special)?.ids)
    }

    /// Like `encode`, for one text or a pair, with the segment ids.
    pub fn encode_pair(&self, a: &str, b: Option<&str>, add_special: bool, parse_special: bool) -> TjResult<Encoding> {
        let mut encs = vec![Encoding::new(self.encode_raw(a, parse_special)?, 0)];
        if let Some(b) = b {
            encs.push(Encoding::new(self.encode_raw(b, parse_special)?, 1));
        }
        let done = match (&self.post, plant(6)) {
            (Some(p), false) => p.process(encs, add_special)?,
            _ => encs,
        };
        let mut it = done.into_iter();
        let mut out = it.next().unwrap_or_default();
        for e in it {
            out.ids.extend(e.ids);
            out.type_ids.extend(e.type_ids);
        }
        Ok(out)
    }

    /// The text of `ids`. Unknown ids are skipped (as the library does); `skip_special` drops the added tokens marked special.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> TjResult<String> {
        let mut tokens: Vec<String> = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(t) = self.id_to_token(id) {
                if skip_special && self.added.special_texts.contains(t) {
                    continue;
                }
                tokens.push(t.to_string());
            }
        }
        match &self.decoder {
            Some(d) => Ok(d.chain(tokens)?.concat()),
            None => Ok(tokens.join(" ")),
        }
    }
}

use super::tokenizer;

/// Builds the tokenizer of a model folder (`<dir>/tokenizer.json`, plus `tokenizer_config.json` and `special_tokens_map.json`
/// when present) or of a single `tokenizer.json` file (the two config files are then looked for next to it).
pub fn tokenizer_from_json(path: &Path) -> TjResult<Tokenizer> {
    let (file, dir) = if path.is_dir() {
        (path.join("tokenizer.json"), path.to_path_buf())
    } else {
        (path.to_path_buf(), path.parent().map(Path::to_path_buf).unwrap_or_default())
    };
    let read = |p: &Path, label: &str, max: u64, required: bool| tokenizer::read_text(p, label, max, required);
    let tj = read(&file, "tokenizer.json", tokenizer::MAX_TOKENIZER_BYTES, true)?.ok_or_else(|| tokenizer::file_err("tokenizer.json", "missing"))?;
    let tc = read(&dir.join("tokenizer_config.json"), "tokenizer_config.json", tokenizer::MAX_SMALL_BYTES, false)?;
    let sm = read(&dir.join("special_tokens_map.json"), "special_tokens_map.json", tokenizer::MAX_SMALL_BYTES, false)?;
    Tokenizer::from_json_str(&tj, tc.as_deref(), sm.as_deref())
}
