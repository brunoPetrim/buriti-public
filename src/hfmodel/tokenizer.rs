//! `tokenizer.json` (+ `tokenizer_config.json`, `config.json`) -> the `tokenizer.*` metadata of a GGUF (task T4).
//! The engine's `Tokenizer::from_gguf` then builds everything; this file emits the same keys a converted GGUF has.
//!
//! Scope (DESIGN 3.2): byte-level BPE only (`byte_fallback` false). The pre-tokenizer is compared EXACTLY against a
//! whitelist (the Qwen2/Qwen3 and Llama 3.x regexes, the o200k one and the two-step one of MiniCPM5); anything else is refused with `err_hf_pretok`. Never guessed.
//! Since round a34 the loader (`arch.rs`) asks `tokwire::tokenizer_meta_or_json`: this converter first and unchanged, and only for
//! its two refusals (`err_hf_tokenizer_kind`, `err_hf_pretok`) the generic reader (`tokjson`). `convert.rs` still calls this file alone.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value as Json;

use crate::errcode::coded;
use crate::native::gguf::Value;

/// The generic reader of any `tokenizer.json` (round a33): see `tokjson`.
pub use super::tokjson::{tokenizer_from_json, Tokenizer as JsonTokenizer};

/// Largest `tokenizer.json` read (real ones: Qwen 11 MB, Llama 3 17 MB, Gemma 33 MB).
pub(crate) const MAX_TOKENIZER_BYTES: u64 = 256 * 1024 * 1024;
/// Largest vocabulary accepted (checked before allocating).
const MAX_VOCAB: usize = 4_000_000;
/// Largest `tokenizer_config.json` / `config.json` / `chat_template.jinja`.
pub(crate) const MAX_SMALL_BYTES: u64 = 8 * 1024 * 1024;

/// Qwen2 / Qwen3 pre-tokenizer regex (digits one by one).
pub const REGEX_QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Llama 3.x pre-tokenizer regex (digits in groups of up to 3).
pub const REGEX_LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The o200k-style regex of Phi-4-mini (`gpt-4o` pre-tokenizer). Its `tokenizer.json` splits with `invert` + `Removed`
/// (keep the matches), not `Isolated` like the two above.
pub const REGEX_O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5 splits TWICE before the byte level: first the digits in groups of up to 3, then this expression on every piece (the Llama 3 one with
/// `\p{N}+`). llama.cpp: `LLAMA_VOCAB_PRE_TYPE_MINICPM5` (`src/llama-vocab.cpp` at b13683), pre-tokenizer name `minicpm5`.
pub const REGEX_MINICPM5_DIGITS: &str = r"\p{N}{1,3}";
pub const REGEX_MINICPM5_REST: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen3.5 (a71): the Qwen2 regex with `\p{M}` next to `\p{L}` (`qwen35` pre-tokenizer).
pub const REGEX_QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Ministral 3 (a71): Mistral's tekken regex (`tekken` pre-tokenizer).
pub const REGEX_TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// GGUF token types
const T_NORMAL: i64 = 1;
const T_CONTROL: i64 = 3;
const T_USER: i64 = 4;
const T_UNUSED: i64 = 5;

/// `tokenizer.ggml.{model,pre,tokens,token_type,merges,bos_token_id,eos_token_id,add_bos_token}` + `tokenizer.chat_template`
/// (DESIGN 3.2). Errors: `err_hf_tokenizer_file`, `err_hf_tokenizer_kind` (not byte-level BPE), `err_hf_pretok` (regex not in
/// the whitelist). `cfg_vocab_size` is `config.json` `vocab_size` (0 = take the tokenizer's own size).
pub fn tokenizer_meta(dir: &Path, arch: &str, cfg_vocab_size: usize) -> Result<Vec<(String, Value)>, String> {
    tokenizer_meta_with(dir, arch, cfg_vocab_size, MAX_TOKENIZER_BYTES)
}

/// `tokenizer_meta` with an explicit `tokenizer.json` size limit (tests).
pub(crate) fn tokenizer_meta_with(dir: &Path, arch: &str, cfg_vocab_size: usize, max_bytes: u64) -> Result<Vec<(String, Value)>, String> {
    let tj = read_json(&dir.join("tokenizer.json"), "tokenizer.json", max_bytes, true)?.ok_or_else(|| file_err("tokenizer.json", "missing"))?;
    let tc = read_json(&dir.join("tokenizer_config.json"), "tokenizer_config.json", MAX_SMALL_BYTES, false)?;
    // config.json is T3's to validate; a bad one here only means "no BOS/EOS fallback"
    let cfg = read_json(&dir.join("config.json"), "config.json", MAX_SMALL_BYTES, false).ok().flatten();

    // 1. kind: byte-level BPE only
    let model = tj.get("model").filter(|m| m.is_object()).ok_or_else(|| file_err("tokenizer.json", "no \"model\" object"))?;
    let ty = model.get("type").and_then(|t| t.as_str()).unwrap_or("BPE");
    if ty != "BPE" {
        return Err(kind_err(&format!("model type {ty}")));
    }
    let byte_fallback = model.get("byte_fallback").and_then(|b| b.as_bool()).unwrap_or(false);
    for k in ["continuing_subword_prefix", "end_of_word_suffix"] {
        if model.get(k).and_then(|s| s.as_str()).is_some_and(|s| !s.is_empty()) {
            return Err(kind_err(k));
        }
    }

    // 1b. SentencePiece-style BPE (byte fallback, "\u{2581}" for spaces): Mistral v0.3, Gemma 3, Phi-3 (D154)
    if byte_fallback {
        return spm_meta(&tj, tc.as_ref(), cfg.as_ref(), model, dir, arch, cfg_vocab_size);
    }

    // 2. pre-tokenizer and normalizer against the whitelist
    let pre = pre_of(&tj, arch)?;

    // 3. vocabulary, added tokens, holes
    let vocab = model.get("vocab").and_then(|v| v.as_object()).ok_or_else(|| file_err("tokenizer.json", "no model.vocab object"))?;
    let added = tj.get("added_tokens").and_then(|a| a.as_array());
    let mut ids: Vec<usize> = Vec::with_capacity(vocab.len());
    for (_, id) in vocab.iter() {
        ids.push(id.as_u64().ok_or_else(|| file_err("tokenizer.json", "a vocab id is not a number"))? as usize);
    }
    let mut added_ids: Vec<usize> = Vec::new();
    for t in added.map(|a| a.as_slice()).unwrap_or(&[]) {
        added_ids.push(t.get("id").and_then(|i| i.as_u64()).ok_or_else(|| file_err("tokenizer.json", "an added token has no id"))? as usize);
    }
    let max_id = ids.iter().chain(added_ids.iter()).copied().max();
    let n = if cfg_vocab_size > 0 { cfg_vocab_size } else { max_id.map_or(0, |m| m + 1) };
    if n == 0 || n > MAX_VOCAB {
        return Err(file_err("tokenizer.json", &format!("vocabulary size {n} out of range")));
    }
    if let Some(m) = max_id {
        if m >= n {
            return Err(file_err("tokenizer.json", &format!("token id {m} is not below vocab_size {n}")));
        }
    }
    let mut tokens: Vec<Option<String>> = vec![None; n];
    let mut types: Vec<i64> = vec![T_NORMAL; n];
    for ((text, _), id) in vocab.iter().zip(&ids) {
        if tokens[*id].is_some() {
            return Err(file_err("tokenizer.json", &format!("two tokens share id {id}")));
        }
        tokens[*id] = Some(text.clone());
    }
    for (t, id) in added.map(|a| a.as_slice()).unwrap_or(&[]).iter().zip(&added_ids) {
        let content = t.get("content").and_then(|c| c.as_str()).ok_or_else(|| file_err("tokenizer.json", "an added token has no content"))?;
        let special = t.get("special").and_then(|s| s.as_bool()).unwrap_or(false);
        tokens[*id] = Some(content.to_string());
        types[*id] = if special || looks_special(content) { T_CONTROL } else { T_USER };
    }
    let tokens: Vec<String> = tokens
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            t.unwrap_or_else(|| {
                types[i] = T_UNUSED;
                format!("[PAD{i}]")
            })
        })
        .collect();

    // 4. merges, both shapes, emitted as "a b"
    let merges = match model.get("merges") {
        Some(Json::Array(m)) => m,
        _ => return Err(file_err("tokenizer.json", "no model.merges array")),
    };
    let mut merge_vals = Vec::with_capacity(merges.len());
    for m in merges {
        let s = match m {
            Json::String(s) if s.split(' ').count() == 2 => s.clone(),
            Json::Array(p) if p.len() == 2 => match (p[0].as_str(), p[1].as_str()) {
                (Some(a), Some(b)) => format!("{a} {b}"),
                _ => return Err(file_err("tokenizer.json", "a merge pair is not made of two strings")),
            },
            _ => return Err(file_err("tokenizer.json", "malformed merge entry")),
        };
        merge_vals.push(Value::S(s));
    }

    // 5. BOS / EOS: tokenizer_config.json (by token text), then config.json (id; a list takes its first element)
    let by_text: HashMap<&str, usize> = tokens.iter().enumerate().filter(|(i, _)| types[*i] != T_UNUSED).map(|(i, t)| (t.as_str(), i)).collect();
    let id_of_tc = |key: &str| -> Option<usize> {
        let t = tc.as_ref()?.get(key)?;
        let name = t.as_str().or_else(|| t.get("content").and_then(|c| c.as_str()))?;
        by_text.get(name).copied()
    };
    let id_of_cfg = |key: &str| -> Option<usize> {
        let v = cfg.as_ref()?.get(key)?;
        let id = v.as_u64().or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()))? as usize;
        (id < n).then_some(id)
    };
    let bos = id_of_tc("bos_token").or_else(|| id_of_cfg("bos_token_id"));
    let eos = id_of_tc("eos_token").or_else(|| id_of_cfg("eos_token_id"));

    // 6. add_bos_token is ALWAYS written (`from_gguf` would default to true, which is wrong for Qwen)
    let add_bos = match tc.as_ref().and_then(|c| c.get("add_bos_token")).and_then(|b| b.as_bool()) {
        Some(b) => b,
        // llama.cpp starts every tekken text with BOS whatever the file says (`llama-vocab.cpp` b13683 lines 2957 to 2962)
        None => (pre == "tekken" && !super::arch::qwen35_dir::plant(12)) || tj.get("post_processor").is_some_and(template_adds_special),
    };

    // 7. chat template
    let template = chat_template(dir, tc.as_ref());

    let mut out: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::S(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens.into_iter().map(Value::S).collect())),
        ("tokenizer.ggml.token_type".into(), Value::A(types.into_iter().map(Value::I).collect())),
        ("tokenizer.ggml.merges".into(), Value::A(merge_vals)),
    ];
    if let Some(b) = bos {
        out.push(("tokenizer.ggml.bos_token_id".into(), Value::U(b as u64)));
    }
    if let Some(e) = eos {
        out.push(("tokenizer.ggml.eos_token_id".into(), Value::U(e as u64)));
    }
    out.push(("tokenizer.ggml.add_bos_token".into(), Value::B(add_bos)));
    if let Some(t) = template {
        out.push(("tokenizer.chat_template".into(), Value::S(t)));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
// SentencePiece-style tokenizers (D154): `tokenizer.ggml.model = "llama"`, scores derived from the merge order
// ---------------------------------------------------------------------------------------------------------------------

const T_BYTE: i64 = 6;

/// The three shapes of `normalizer` + `pre_tokenizer` that are SentencePiece with `add_dummy_prefix` true or false, as
/// `(add_space_prefix, family)`; anything else is `err_hf_pretok` (never guessed). Families: "mistral" (Metaspace pre-tokenizer),
/// "gemma" (spaces replaced, split on spaces, no prefix), "llama2" (Prepend + Replace; Phi-3 and Llama 2).
fn spm_shape(tj: &Json) -> Result<(bool, &'static str), String> {
    let norm = tj.get("normalizer").filter(|n| !n.is_null());
    let pre = tj.get("pre_tokenizer").filter(|n| !n.is_null());
    let ty = |v: &Json| v.get("type").and_then(|t| t.as_str()).map(str::to_string);
    let replace_space = |v: &Json| {
        ty(v).as_deref() == Some("Replace") && v.pointer("/pattern/String").and_then(|x| x.as_str()) == Some(" ") && v.get("content").and_then(|x| x.as_str()) == Some("\u{2581}")
    };
    let err = || pretok_err(&format!("normalizer:{} pre_tokenizer:{}", norm.map_or("null".into(), |n| n.to_string()), pre.map_or("null".into(), |n| n.to_string())));
    match (norm, pre) {
        // Mistral v0.3: no normalizer, Metaspace pre-tokenizer
        (None, Some(p)) if ty(p).as_deref() == Some("Metaspace") => {
            let repl_ok = p.get("replacement").and_then(|x| x.as_str()) == Some("\u{2581}");
            let split = p.get("split").and_then(|x| x.as_bool()).unwrap_or(false);
            let prefix = match (p.get("prepend_scheme").and_then(|x| x.as_str()), p.get("add_prefix_space").and_then(|x| x.as_bool())) {
                (Some("first" | "always"), _) | (None, Some(true)) => true,
                (Some("never"), _) | (None, Some(false)) => false,
                _ => return Err(err()),
            };
            if repl_ok && !split {
                Ok((prefix, "mistral"))
            } else {
                Err(err())
            }
        }
        // Gemma: spaces become the marker, the text is split after every space, no prefix
        (Some(n), Some(p))
            if replace_space(n)
                && ty(p).as_deref() == Some("Split")
                && p.pointer("/pattern/String").and_then(|x| x.as_str()) == Some(" ")
                && p.get("behavior").and_then(|x| x.as_str()) == Some("MergedWithPrevious")
                && p.get("invert").and_then(|x| x.as_bool()) == Some(false) =>
        {
            Ok((false, "gemma"))
        }
        // Llama 2 / Phi-3: a prefix marker, then spaces replaced
        (Some(n), None) if ty(n).as_deref() == Some("Sequence") => {
            let list = n.get("normalizers").and_then(|a| a.as_array());
            match list.map(|a| a.as_slice()) {
                Some([a, b]) if ty(a).as_deref() == Some("Prepend") && a.get("prepend").and_then(|x| x.as_str()) == Some("\u{2581}") && replace_space(b) => Ok((true, "llama2")),
                _ => Err(err()),
            }
        }
        _ => Err(err()),
    }
}

/// `tokenizer.*` metadata of a SentencePiece-style BPE `tokenizer.json` (the engine's `"llama"` tokenizer). The HF file has no
/// SentencePiece scores; llama.cpp's bigram merging picks the highest score, and for the BPE-type SentencePiece models the score
/// order is the merge order, so a token's score is minus the rank of the first merge that produces it. A vocabulary token that
/// has more than one character, is not a byte or special token and is produced by no merge would be reachable by SentencePiece
/// but not by BPE: refused (`err_hf_tokenizer_kind`), never approximated. What this proves is checked against real GGUF files
/// by comparing token ids (see D154), not assumed.
fn spm_meta(tj: &Json, tc: Option<&Json>, cfg: Option<&Json>, model: &Json, dir: &Path, arch: &str, cfg_vocab_size: usize) -> Result<Vec<(String, Value)>, String> {
    let (add_prefix, family) = spm_shape(tj)?;
    let consistent = match arch {
        "gemma3" => family == "gemma",
        "llama" => family == "mistral" || family == "llama2",
        "phi3" => family == "llama2",
        _ => false,
    };
    if !consistent {
        return Err(pretok_err(&format!("arch:{arch}+spm:{family}")));
    }
    let vocab = model.get("vocab").and_then(|v| v.as_object()).ok_or_else(|| file_err("tokenizer.json", "no model.vocab object"))?;
    let added = tj.get("added_tokens").and_then(|a| a.as_array()).map(|a| a.as_slice()).unwrap_or(&[]);
    let mut max_id = 0usize;
    let mut by_id: Vec<(usize, &str)> = Vec::with_capacity(vocab.len());
    for (text, id) in vocab {
        let id = id.as_u64().ok_or_else(|| file_err("tokenizer.json", "a vocab id is not a number"))? as usize;
        max_id = max_id.max(id);
        by_id.push((id, text));
    }
    struct Added<'a> {
        id: usize,
        content: &'a str,
        special: bool,
    }
    let mut adds: Vec<Added> = Vec::with_capacity(added.len());
    for t in added {
        let id = t.get("id").and_then(|i| i.as_u64()).ok_or_else(|| file_err("tokenizer.json", "an added token has no id"))? as usize;
        let content = t.get("content").and_then(|c| c.as_str()).ok_or_else(|| file_err("tokenizer.json", "an added token has no content"))?;
        let special = t.get("special").and_then(|s| s.as_bool()).unwrap_or(false);
        adds.push(Added { id, content, special });
    }
    // Gemma 3 has one added token past the embedding (`<image_soft_token>`, vision only): not part of the text model
    let n_probe = if cfg_vocab_size > 0 { cfg_vocab_size } else { usize::MAX };
    adds.retain(|a| !(arch == "gemma3" && a.content == "<image_soft_token>" && a.id >= n_probe));
    for a in &adds {
        max_id = max_id.max(a.id);
    }
    if vocab.is_empty() && adds.is_empty() {
        return Err(file_err("tokenizer.json", "empty vocabulary"));
    }
    let n = if cfg_vocab_size > 0 { cfg_vocab_size } else { max_id + 1 };
    if n == 0 || n > MAX_VOCAB || max_id >= n {
        return Err(file_err("tokenizer.json", &format!("vocabulary size {n} out of range")));
    }
    let mut tokens: Vec<Option<String>> = vec![None; n];
    let mut types: Vec<i64> = vec![T_NORMAL; n];
    for (id, text) in &by_id {
        if tokens[*id].is_some() {
            return Err(file_err("tokenizer.json", &format!("two tokens share id {id}")));
        }
        tokens[*id] = Some((*text).to_string());
    }
    for a in &adds {
        let t = if a.special || looks_special(a.content) { T_CONTROL } else { T_USER };
        // a user-defined token is matched in the raw text: the marker of a run of spaces is a space there (Gemma)
        tokens[a.id] = Some(if t == T_USER { a.content.replace('\u{2581}', " ") } else { a.content.to_string() });
        types[a.id] = t;
    }
    // the 256 byte tokens `<0xXX>`
    let mut bytes_found = 0;
    for b in 0..=255u32 {
        let name = format!("<0x{b:02X}>");
        if let Some(i) = tokens.iter().position(|t| t.as_deref() == Some(name.as_str())) {
            types[i] = T_BYTE;
            bytes_found += 1;
        }
    }
    if bytes_found != 256 {
        return Err(kind_err("byte_fallback without the 256 byte tokens"));
    }
    let tokens: Vec<String> = tokens
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            t.unwrap_or_else(|| {
                types[i] = T_UNUSED;
                format!("[PAD{i}]")
            })
        })
        .collect();
    // rank of the first merge that produces each token
    let merges = match model.get("merges") {
        Some(Json::Array(m)) => m,
        _ => return Err(file_err("tokenizer.json", "no model.merges array")),
    };
    let ids: HashMap<&str, usize> = tokens.iter().enumerate().map(|(i, t)| (t.as_str(), i)).collect();
    let mut first_rank: Vec<Option<usize>> = vec![None; n];
    for (rank, m) in merges.iter().enumerate() {
        let (a, b) = match m {
            Json::String(s) => match s.split_once(' ') {
                Some((a, b)) if !b.contains(' ') => (a.to_string(), b.to_string()),
                _ => return Err(file_err("tokenizer.json", "malformed merge entry")),
            },
            Json::Array(p) if p.len() == 2 => match (p[0].as_str(), p[1].as_str()) {
                (Some(a), Some(b)) => (a.to_string(), b.to_string()),
                _ => return Err(file_err("tokenizer.json", "a merge pair is not made of two strings")),
            },
            _ => return Err(file_err("tokenizer.json", "malformed merge entry")),
        };
        if let Some(&id) = ids.get(format!("{a}{b}").as_str()) {
            if first_rank[id].is_none() {
                first_rank[id] = Some(rank);
            }
        }
    }
    let floor = -((merges.len() + 1) as f64);
    let mut scores: Vec<Value> = Vec::with_capacity(n);
    for i in 0..n {
        let v = match types[i] {
            T_NORMAL => match first_rank[i] {
                Some(r) => if super::arch::fault(12) { r as f64 } else { -(r as f64) },
                None if tokens[i].chars().count() == 1 => floor, // a single character: never the result of a merge
                None => return Err(kind_err(&format!("token {i} is produced by no merge"))),
            },
            T_BYTE => 0.0,
            _ => -1000.0,
        };
        scores.push(Value::F(v));
    }

    // BOS / EOS / unknown / padding: tokenizer_config.json (by token text), then config.json (id)
    let by_text: HashMap<&str, usize> = tokens.iter().enumerate().filter(|(i, _)| types[*i] != T_UNUSED).map(|(i, t)| (t.as_str(), i)).collect();
    let id_of_tc = |key: &str| -> Option<usize> {
        let t = tc?.get(key)?;
        let name = t.as_str().or_else(|| t.get("content").and_then(|c| c.as_str()))?;
        by_text.get(name).copied()
    };
    let id_of_cfg = |key: &str| -> Option<usize> {
        let v = cfg?.get(key)?;
        let id = v.as_u64().or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()))? as usize;
        (id < n).then_some(id)
    };
    // config.json first (Phi-3.5: tokenizer_config says <|end|>, config.json and the converted GGUF say <|endoftext|>)
    let bos = id_of_cfg("bos_token_id").or_else(|| id_of_tc("bos_token"));
    let eos = id_of_cfg("eos_token_id").or_else(|| id_of_tc("eos_token"));
    let unk = model.get("unk_token").and_then(|u| u.as_str()).and_then(|u| by_text.get(u).copied()).or_else(|| id_of_tc("unk_token"));
    let pad = id_of_cfg("pad_token_id").or_else(|| id_of_tc("pad_token"));
    // the Mistral SentencePiece model marks <unk> as UNKNOWN (2); Gemma and Phi files call it a control token
    if let (true, Some(u)) = (family == "mistral", unk) {
        if types[u] == T_CONTROL {
            types[u] = 2;
        }
    }
    let add_bos = match tc.and_then(|c| c.get("add_bos_token")).and_then(|b| b.as_bool()) {
        Some(b) => b,
        None => tj.get("post_processor").is_some_and(template_adds_special),
    };
    let template = chat_template(dir, tc);

    let mut out: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::S("llama".into())),
        ("tokenizer.ggml.pre".into(), Value::S("default".into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens.into_iter().map(Value::S).collect())),
        ("tokenizer.ggml.scores".into(), Value::A(scores)),
        ("tokenizer.ggml.token_type".into(), Value::A(types.into_iter().map(Value::I).collect())),
    ];
    for (key, id) in [("bos_token_id", bos), ("eos_token_id", eos), ("unknown_token_id", unk), ("padding_token_id", pad)] {
        if let Some(i) = id {
            out.push((format!("tokenizer.ggml.{key}"), Value::U(i as u64)));
        }
    }
    out.push(("tokenizer.ggml.add_bos_token".into(), Value::B(add_bos)));
    out.push(("tokenizer.ggml.add_eos_token".into(), Value::B(false)));
    out.push(("tokenizer.ggml.add_space_prefix".into(), Value::B(add_prefix)));
    if let Some(t) = template {
        out.push(("tokenizer.chat_template".into(), Value::S(t)));
    }
    Ok(out)
}

pub(crate) fn file_err(file: &str, why: &str) -> String {
    coded("err_hf_tokenizer_file", &[file, why], format!("cannot use {file}: {why}"))
}

fn kind_err(what: &str) -> String {
    coded("err_hf_tokenizer_kind", &[what], format!("unsupported tokenizer kind ({what}): only byte-level BPE and SentencePiece-style BPE are supported"))
}

fn pretok_err(desc: &str) -> String {
    let h = short_hash(desc);
    coded("err_hf_pretok", &[&h], format!("unsupported pre-tokenizer or normalizer (hash {h}); only the Qwen2/Qwen3, Qwen3.5, Llama 3, MiniCPM5, tekken (Ministral 3) and the SentencePiece-style (Mistral, Gemma 3, Phi-3) ones are supported"))
}

/// FNV-1a 64 of the text, 8 hex digits (names an unknown pre-tokenizer in the message without quoting a long regex).
fn short_hash(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{:08x}", h >> 32)
}

/// Reads a UTF-8 text file (BOM removed) with the size limit, without parsing it. `Ok(None)` when absent and not `required`
/// (the generic reader in `tokjson` parses once, itself).
pub(crate) fn read_text(path: &Path, label: &str, max_bytes: u64, required: bool) -> Result<Option<String>, String> {
    let meta = match std::fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        _ if !required => return Ok(None),
        _ => return Err(file_err(label, "missing")),
    };
    if meta.len() > max_bytes {
        return Err(file_err(label, &format!("larger than {max_bytes} bytes")));
    }
    let bytes = std::fs::read(path).map_err(|e| file_err(label, &format!("read error: {e}")))?;
    String::from_utf8(super::folder::strip_bom(&bytes).to_vec()).map(Some).map_err(|_| file_err(label, "not UTF-8"))
}

/// Reads and parses a JSON file. `Ok(None)` when absent and not `required`.
fn read_json(path: &Path, label: &str, max_bytes: u64, required: bool) -> Result<Option<Json>, String> {
    let meta = match std::fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        _ if !required => return Ok(None),
        _ => return Err(file_err(label, "missing")),
    };
    if meta.len() > max_bytes {
        return Err(file_err(label, &format!("larger than {max_bytes} bytes")));
    }
    let bytes = std::fs::read(path).map_err(|e| file_err(label, &format!("read error: {e}")))?;
    serde_json::from_slice(super::folder::strip_bom(&bytes)).map(Some).map_err(|e| file_err(label, &format!("invalid JSON: {e}")))
}

/// Which `tokenizer.ggml.pre` this tokenizer.json is, by EXACT comparison; errors otherwise.
fn pre_of(tj: &Json, arch: &str) -> Result<&'static str, String> {
    // normalizer: absent, null or NFC only (llama.cpp does not normalize; ids differ from HF only for non-NFC input)
    match tj.get("normalizer") {
        None | Some(Json::Null) => {}
        Some(n) if n.get("type").and_then(|t| t.as_str()) == Some("NFC") => {}
        Some(n) => return Err(pretok_err(&format!("normalizer:{n}"))),
    }
    let p = match tj.get("pre_tokenizer") {
        Some(p) if !p.is_null() => p,
        _ => return Err(pretok_err("pre_tokenizer:null")),
    };
    let shape_err = || pretok_err(&format!("pre_tokenizer:{p}"));
    let parts = match (p.get("type").and_then(|t| t.as_str()), p.get("pretokenizers").and_then(|a| a.as_array())) {
        (Some("Sequence"), Some(a)) if a.len() == 2 => a,
        (Some("Sequence"), Some(a)) if a.len() == 3 && arch == "llama" && is_minicpm5(a) => return Ok(if super::arch::plant71(6) { "llama-bpe" } else { "minicpm5" }),
        _ => return Err(shape_err()),
    };
    let (split, bytelevel) = (&parts[0], &parts[1]);
    let regex = match (
        split.get("type").and_then(|t| t.as_str()),
        split.get("pattern").and_then(|p| p.get("Regex")).and_then(|r| r.as_str()),
        split.get("behavior").and_then(|b| b.as_str()),
        split.get("invert").and_then(|i| i.as_bool()),
    ) {
        (Some("Split"), Some(r), Some("Isolated"), Some(false)) if r != REGEX_O200K => r,
        (Some("Split"), Some(r), Some("Removed"), Some(true)) if r == REGEX_O200K => r,
        _ => return Err(shape_err()),
    };
    if !plain_byte_level(bytelevel) {
        return Err(shape_err());
    }
    let pre = if regex == REGEX_QWEN2 {
        "qwen2"
    } else if regex == REGEX_LLAMA3 && arch == "smollm3" && !super::arch::plant71(5) {
        "smaug-bpe" // the name llama.cpp gives to the same expression in the SmolLM3 files, and the one the engine asks for
    } else if regex == REGEX_LLAMA3 {
        "llama-bpe"
    } else if regex == REGEX_O200K {
        "gpt-4o"
    } else if regex == REGEX_QWEN35 {
        if super::arch::qwen35_dir::plant(11) { "qwen2" } else { "qwen35" }
    } else if regex == REGEX_TEKKEN {
        "tekken"
    } else {
        return Err(pretok_err(&format!("regex:{regex}")));
    };
    // the engine picks the chat format by architecture: a mismatch would silently mis-tokenize
    let consistent = match arch {
        "qwen2" | "qwen3" | "qwen3moe" => pre == "qwen2",
        "llama" => pre == "llama-bpe",
        "smollm3" => regex == REGEX_LLAMA3,
        "qwen35" => regex == REGEX_QWEN35,
        "mistral3" => pre == "tekken",
        "phi3" => !matches!(pre, "qwen35" | "tekken"),
        _ => !matches!(pre, "gpt-4o" | "qwen35" | "tekken"),
    };
    if !consistent {
        return Err(pretok_err(&format!("arch:{arch}+regex:{regex}")));
    }
    Ok(pre)
}

/// `ByteLevel` that only maps bytes to characters (no expression of its own, no space in front).
fn plain_byte_level(p: &Json) -> bool {
    p.get("type").and_then(|t| t.as_str()) == Some("ByteLevel")
        && p.get("use_regex").and_then(|b| b.as_bool()) == Some(false)
        && p.get("add_prefix_space").and_then(|b| b.as_bool()) == Some(false)
}

/// The exact three steps of the MiniCPM5 `tokenizer.json`: digits in groups of 3, the second expression, the byte level.
fn is_minicpm5(parts: &[Json]) -> bool {
    let split = |p: &Json, regex: &str| {
        p.get("type").and_then(|t| t.as_str()) == Some("Split")
            && p.pointer("/pattern/Regex").and_then(|r| r.as_str()) == Some(regex)
            && p.get("behavior").and_then(|b| b.as_str()) == Some("Isolated")
            && p.get("invert").and_then(|i| i.as_bool()) == Some(false)
    };
    match parts {
        [a, b, c] => split(a, REGEX_MINICPM5_DIGITS) && (split(b, REGEX_MINICPM5_REST) || super::arch::plant71(7)) && plain_byte_level(c),
        _ => false,
    }
}

/// llama.cpp `does_token_look_special` (convert_hf_to_gguf.py).
fn looks_special(t: &str) -> bool {
    if matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]") {
        return true;
    }
    if (t.starts_with("<|") && t.ends_with("|>")) || (t.starts_with("<\u{ff5c}") && t.ends_with("\u{ff5c}>")) {
        return true;
    }
    t.strip_prefix("<unused").and_then(|r| r.strip_suffix('>')).is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// True when the post-processor (possibly a `Sequence`) has a `TemplateProcessing` whose `single` template has a special token.
fn template_adds_special(pp: &Json) -> bool {
    match pp.get("type").and_then(|t| t.as_str()) {
        Some("TemplateProcessing") => pp.get("single").and_then(|s| s.as_array()).is_some_and(|a| a.iter().any(|e| e.get("SpecialToken").is_some())),
        Some("Sequence") => pp.get("processors").and_then(|p| p.as_array()).is_some_and(|a| a.iter().any(template_adds_special)),
        _ => false,
    }
}

/// `tokenizer_config.json` `chat_template` (string, or a list of `{name, template}` with `default`), else `chat_template.jinja`.
pub(crate) fn chat_template(dir: &Path, tc: Option<&Json>) -> Option<String> {
    if let Some(t) = tc.and_then(|c| c.get("chat_template")) {
        match t {
            Json::String(s) if !s.is_empty() => return Some(s.clone()),
            Json::Array(a) => {
                let d = a.iter().find(|e| e.get("name").and_then(|n| n.as_str()) == Some("default"));
                if let Some(s) = d.and_then(|e| e.get("template")).and_then(|s| s.as_str()) {
                    return Some(s.to_string());
                }
            }
            _ => {}
        }
    }
    let p = dir.join("chat_template.jinja");
    let m = std::fs::metadata(&p).ok()?;
    if !m.is_file() || m.len() > MAX_SMALL_BYTES {
        return None;
    }
    let s = String::from_utf8(std::fs::read(&p).ok()?).ok()?;
    (!s.is_empty()).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errcode::{english, parse};
    use crate::hfmodel::testkit::{tmp_dir, write_text, TmpDir};
    use crate::hfmodel::testkit_tok::{toy_tokenizer_json, toy_tokenizer_json_with, ToyOpts};

    const QWEN_ADDED: [(&str, bool); 4] = [("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true), ("<think>", false)];
    const LLAMA_ADDED: [(&str, bool); 5] =
        [("<|begin_of_text|>", true), ("<|end_of_text|>", true), ("<|start_header_id|>", true), ("<|end_header_id|>", true), ("<|eot_id|>", true)];
    const QWEN_TC: &str = r#"{"bos_token": null, "eos_token": "<|im_end|>", "add_bos_token": false,
        "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"}"#;
    const LLAMA_TC: &str = r#"{"bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>",
        "chat_template": "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}"}"#;

    fn dir_with(tj: &str, tc: Option<&str>, cfg: Option<&str>) -> TmpDir {
        let d = tmp_dir("tok");
        write_text(&d.path, "tokenizer.json", tj);
        if let Some(t) = tc {
            write_text(&d.path, "tokenizer_config.json", t);
        }
        if let Some(c) = cfg {
            write_text(&d.path, "config.json", c);
        }
        d
    }

    fn get<'a>(m: &'a [(String, Value)], k: &str) -> Option<&'a Value> {
        m.iter().find(|(key, _)| key == k).map(|(_, v)| v)
    }
    fn strs(v: &Value) -> Vec<String> {
        v.as_arr().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
    }
    fn code_of(e: &str) -> String {
        parse(e).map(|(c, _, _)| c).unwrap_or_else(|| format!("(not coded) {e}"))
    }

    #[test]
    fn qwen_toy_emits_every_key() {
        // 300 tokens = 256 bytes + 44 merges; 4 added tokens; vocab_size 306 leaves two holes
        let d = dir_with(&toy_tokenizer_json(44, &QWEN_ADDED), Some(QWEN_TC), Some(r#"{"bos_token_id": 300, "eos_token_id": [301, 302]}"#));
        let m = tokenizer_meta(&d.path, "qwen2", 306).unwrap();
        assert_eq!(get(&m, "tokenizer.ggml.model").unwrap().as_str(), Some("gpt2"));
        assert_eq!(get(&m, "tokenizer.ggml.pre").unwrap().as_str(), Some("qwen2"));
        let tokens = strs(get(&m, "tokenizer.ggml.tokens").unwrap());
        assert_eq!(tokens.len(), 306);
        assert_eq!(tokens[0], "\u{100}");
        assert_eq!(tokens[b' ' as usize], "\u{120}");
        assert_eq!(tokens[256], "aa");
        assert_eq!(&tokens[300..304], &["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"]);
        assert_eq!(&tokens[304..], &["[PAD304]", "[PAD305]"], "holes");
        let types: Vec<u64> = get(&m, "tokenizer.ggml.token_type").unwrap().as_arr().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert!(types[..300].iter().all(|t| *t == 1));
        assert_eq!(&types[300..], &[3, 3, 3, 4, 5, 5], "special -> 3, looks-special -> 3, plain added -> 4, hole -> 5");
        let merges = strs(get(&m, "tokenizer.ggml.merges").unwrap());
        assert_eq!(merges.len(), 44);
        assert_eq!(merges[0], "a a");
        assert_eq!(merges[1], "b a");
        // tokenizer_config says bos null: config.json supplies 300; eos from tokenizer_config by text (<|im_end|> = 302)
        assert_eq!(get(&m, "tokenizer.ggml.bos_token_id").unwrap().as_u64(), Some(300));
        assert_eq!(get(&m, "tokenizer.ggml.eos_token_id").unwrap().as_u64(), Some(302));
        assert_eq!(get(&m, "tokenizer.ggml.add_bos_token").unwrap().as_bool(), Some(false));
        assert!(get(&m, "tokenizer.chat_template").unwrap().as_str().unwrap().contains("<|im_start|>"));
    }

    #[test]
    fn both_merge_shapes_give_identical_output() {
        let a = dir_with(&toy_tokenizer_json_with(44, &QWEN_ADDED, ToyOpts { merge_pairs: false, ..Default::default() }), Some(QWEN_TC), None);
        let b = dir_with(&toy_tokenizer_json_with(44, &QWEN_ADDED, ToyOpts { merge_pairs: true, ..Default::default() }), Some(QWEN_TC), None);
        let (ma, mb) = (tokenizer_meta(&a.path, "qwen3", 304).unwrap(), tokenizer_meta(&b.path, "qwen3", 304).unwrap());
        assert_eq!(strs(get(&ma, "tokenizer.ggml.merges").unwrap()), strs(get(&mb, "tokenizer.ggml.merges").unwrap()));
        assert_eq!(strs(get(&ma, "tokenizer.ggml.tokens").unwrap()), strs(get(&mb, "tokenizer.ggml.tokens").unwrap()));
    }

    #[test]
    fn llama3_toy_whitelist_bos_and_template() {
        let tj = toy_tokenizer_json_with(44, &LLAMA_ADDED, ToyOpts { llama_regex: true, bos_template: true, nfc: false, merge_pairs: true });
        let d = dir_with(&tj, Some(LLAMA_TC), Some(r#"{"bos_token_id": 300, "eos_token_id": [301, 304]}"#));
        let m = tokenizer_meta(&d.path, "llama", 0).unwrap(); // 0: the tokenizer's own size
        assert_eq!(get(&m, "tokenizer.ggml.pre").unwrap().as_str(), Some("llama-bpe"));
        assert_eq!(strs(get(&m, "tokenizer.ggml.tokens").unwrap()).len(), 305);
        assert_eq!(get(&m, "tokenizer.ggml.bos_token_id").unwrap().as_u64(), Some(300));
        assert_eq!(get(&m, "tokenizer.ggml.eos_token_id").unwrap().as_u64(), Some(304), "<|eot_id|> from tokenizer_config wins over the config list");
        assert_eq!(get(&m, "tokenizer.ggml.add_bos_token").unwrap().as_bool(), Some(true), "TemplateProcessing with a BOS");
    }

    #[test]
    fn whitelist_miss_and_shapes() {
        let ok = toy_tokenizer_json(44, &QWEN_ADDED);
        // one regex character changed
        let bad = ok.replace(r"\\p{N}|", r"\\p{N}+|");
        assert_ne!(bad, ok, "the replacement hit");
        let d = dir_with(&bad, Some(QWEN_TC), None);
        let e = tokenizer_meta(&d.path, "qwen2", 304).unwrap_err();
        assert_eq!(code_of(&e), "err_hf_pretok");
        let (_, args, _) = parse(&e).unwrap();
        assert_eq!(args[0].len(), 8, "a short hash is quoted: {args:?}");
        // a Llama regex on a Qwen architecture and the reverse
        let l = dir_with(&toy_tokenizer_json_with(44, &QWEN_ADDED, ToyOpts { llama_regex: true, ..Default::default() }), None, None);
        assert_eq!(code_of(&tokenizer_meta(&l.path, "qwen2", 304).unwrap_err()), "err_hf_pretok");
        assert_eq!(code_of(&tokenizer_meta(&d.path, "llama", 304).unwrap_err()), "err_hf_pretok");
        // other normalizer, null pre-tokenizer, Metaspace, no Split, wrong behavior, invert, byte level with a prefix space
        let mut v: Json = serde_json::from_str(&ok).unwrap();
        let mut cases: Vec<Json> = Vec::new();
        let mut c = v.clone();
        c["normalizer"] = serde_json::json!({"type": "Prepend", "prepend": "x"});
        cases.push(c);
        let mut c = v.clone();
        c["pre_tokenizer"] = Json::Null;
        cases.push(c);
        let mut c = v.clone();
        c["pre_tokenizer"] = serde_json::json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first"});
        cases.push(c);
        let mut c = v.clone();
        c["pre_tokenizer"]["pretokenizers"][0]["behavior"] = "Removed".into();
        cases.push(c);
        let mut c = v.clone();
        c["pre_tokenizer"]["pretokenizers"][0]["invert"] = true.into();
        cases.push(c);
        let mut c = v.clone();
        c["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = true.into();
        cases.push(c);
        v["pre_tokenizer"]["pretokenizers"] = serde_json::json!([v["pre_tokenizer"]["pretokenizers"][1].clone()]);
        cases.push(v);
        for (i, c) in cases.iter().enumerate() {
            let d = dir_with(&c.to_string(), None, None);
            assert_eq!(code_of(&tokenizer_meta(&d.path, "qwen2", 304).unwrap_err()), "err_hf_pretok", "case {i}");
        }
    }

    #[test]
    fn not_byte_level_bpe_is_a_kind_error() {
        let ok: Json = serde_json::from_str(&toy_tokenizer_json(44, &[])).unwrap();
        let mut a = ok.clone();
        a["model"]["byte_fallback"] = true.into();
        let mut b = ok.clone();
        b["model"]["type"] = "Unigram".into();
        let mut c = ok.clone();
        c["model"]["continuing_subword_prefix"] = "##".into();
        for (i, j) in [b, c].iter().enumerate() {
            let d = dir_with(&j.to_string(), None, None);
            assert_eq!(code_of(&tokenizer_meta(&d.path, "qwen2", 300).unwrap_err()), "err_hf_tokenizer_kind", "case {i}");
        }
        // byte fallback is the SentencePiece path (D154): the byte-level pre-tokenizer of a Qwen folder is not one of its shapes
        let d = dir_with(&a.to_string(), None, None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "qwen2", 300).unwrap_err()), "err_hf_pretok");
    }

    #[test]
    fn file_errors_are_coded_and_never_panic() {
        let empty = tmp_dir("tok-empty");
        assert_eq!(code_of(&tokenizer_meta(&empty.path, "qwen2", 300).unwrap_err()), "err_hf_tokenizer_file");
        assert_eq!(code_of(&tokenizer_meta(&empty.path.join("nope"), "qwen2", 300).unwrap_err()), "err_hf_tokenizer_file");
        let ok = toy_tokenizer_json(44, &[]);
        for bad in ["", "{", "[]", "null", "{\"model\": 3}", "\u{0}\u{0}", "{\"model\":{\"vocab\":[]}}"] {
            let d = dir_with(bad, None, None);
            let e = tokenizer_meta(&d.path, "qwen2", 300).unwrap_err();
            assert!(matches!(code_of(&e).as_str(), "err_hf_tokenizer_file" | "err_hf_pretok"), "{bad:?}: {e}");
        }
        // malformed tokenizer_config.json
        let d = dir_with(&ok, Some("{not json"), None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "qwen2", 300).unwrap_err()), "err_hf_tokenizer_file");
        // structural damage inside an otherwise valid file
        let mut base: Json = serde_json::from_str(&ok).unwrap();
        let mut cases: Vec<Json> = Vec::new();
        let mut c = base.clone();
        c["model"]["merges"][0] = 5.into();
        cases.push(c);
        let mut c = base.clone();
        c["model"]["merges"][0] = serde_json::json!(["a"]);
        cases.push(c);
        let mut c = base.clone();
        c["model"]["merges"][0] = "nospace".into();
        cases.push(c);
        let mut c = base.clone();
        c["model"]["vocab"]["a"] = "x".into();
        cases.push(c);
        let mut c = base.clone();
        c["model"]["vocab"]["a"] = 1.into(); // shares id 1 with another token
        cases.push(c);
        let mut c = base.clone();
        c["added_tokens"] = serde_json::json!([{"id": 999999, "content": "<|x|>", "special": true}]);
        cases.push(c); // id beyond vocab_size
        let mut c = base.clone();
        c["added_tokens"] = serde_json::json!([{"id": 301, "special": true}]);
        cases.push(c);
        base["model"].as_object_mut().unwrap().remove("merges");
        cases.push(base);
        for (i, c) in cases.iter().enumerate() {
            let d = dir_with(&c.to_string(), None, None);
            assert_eq!(code_of(&tokenizer_meta(&d.path, "qwen2", 300).unwrap_err()), "err_hf_tokenizer_file", "case {i}");
        }
    }

    #[test]
    fn size_limit_is_enforced() {
        let tj = toy_tokenizer_json(44, &[]);
        let d = dir_with(&tj, None, None);
        assert!(tokenizer_meta_with(&d.path, "qwen2", 300, tj.len() as u64).is_ok());
        let e = tokenizer_meta_with(&d.path, "qwen2", 300, tj.len() as u64 - 1).unwrap_err();
        assert_eq!(code_of(&e), "err_hf_tokenizer_file");
        assert!(english(&e).contains("larger than"), "{e}");
        // a huge declared vocabulary is refused before any allocation
        assert_eq!(code_of(&tokenizer_meta(&d.path, "qwen2", 5_000_000).unwrap_err()), "err_hf_tokenizer_file");
    }

    #[test]
    fn chat_template_sources_and_add_bos_default() {
        let tj = toy_tokenizer_json(44, &QWEN_ADDED);
        // list form with `default`
        let tc = r#"{"chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D <|im_start|>"}]}"#;
        let d = dir_with(&tj, Some(tc), None);
        let m = tokenizer_meta(&d.path, "qwen2", 304).unwrap();
        assert_eq!(get(&m, "tokenizer.chat_template").unwrap().as_str(), Some("D <|im_start|>"));
        // no add_bos_token in the config and no TemplateProcessing: false, and the key is written
        assert_eq!(get(&m, "tokenizer.ggml.add_bos_token").unwrap().as_bool(), Some(false));
        // chat_template.jinja next to it (Qwen3-2507 style)
        let d = dir_with(&tj, Some(r#"{"eos_token": "<|im_end|>"}"#), None);
        write_text(&d.path, "chat_template.jinja", "J <|im_start|>");
        let m = tokenizer_meta(&d.path, "qwen2", 304).unwrap();
        assert_eq!(get(&m, "tokenizer.chat_template").unwrap().as_str(), Some("J <|im_start|>"));
        // none at all: key absent, like a base GGUF
        let d = dir_with(&tj, None, None);
        let m = tokenizer_meta(&d.path, "qwen2", 304).unwrap();
        assert!(get(&m, "tokenizer.chat_template").is_none());
        assert!(get(&m, "tokenizer.ggml.bos_token_id").is_none());
        assert!(get(&m, "tokenizer.ggml.eos_token_id").is_none());
        // object-form token in tokenizer_config
        let d = dir_with(&tj, Some(r#"{"eos_token": {"content": "<|im_end|>"}}"#), None);
        let m = tokenizer_meta(&d.path, "qwen2", 304).unwrap();
        assert_eq!(get(&m, "tokenizer.ggml.eos_token_id").unwrap().as_u64(), Some(302));
    }

    #[test]
    fn looks_special_rules() {
        for t in ["<|im_start|>", "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>", "<unused12>", "<pad>", "<mask>"] {
            assert!(looks_special(t), "{t}");
        }
        for t in ["<think>", "<unused>", "<unusedx>", "<tool_call>", "hello", "<|x"] {
            assert!(!looks_special(t), "{t}");
        }
    }

    /// The whitelist constants are the real regexes, copied literally from the pinned tokenizer.json files (Qwen2.5-0.5B,
    /// Qwen3-0.6B; unsloth Llama-3.2-1B). The toy generator uses the constants, so this independent copy is what keeps a
    /// typo in a constant from passing silently.
    #[test]
    fn whitelist_constants_are_the_real_regexes() {
        assert_eq!(REGEX_QWEN2, r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+");
        assert_eq!(REGEX_LLAMA3, r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+");
    }

    /// Tests that run the engine's `Tokenizer::from_gguf` on the emitted keys. They need `native::Tokenizer` to be reachable
    /// from here: see the report (one `pub(crate) use tokenizer::Tokenizer;` line in `native/mod.rs`, a file T4 does not own).
    mod engine {
        use super::*;
        use crate::engine::ChatMsg;
        use crate::native::gguf::GgufBuilder;
        use crate::native::Tokenizer;

        /// Runs the engine's `Tokenizer::from_gguf` on the emitted metadata.
        fn engine_tokenizer(meta: Vec<(String, Value)>, arch: &str) -> Result<Tokenizer, String> {
            let mut b = GgufBuilder::with_capacity(0);
            b.set("general.architecture", Value::S(arch.into()));
            for (k, v) in meta {
                b.set(&k, v);
            }
            Tokenizer::from_gguf(&b.finish())
        }

    #[test]
    fn the_engine_builds_the_same_tokenizer_from_the_emitted_keys() {
        // Qwen: no BOS, ChatML
        let d = dir_with(&toy_tokenizer_json(44, &QWEN_ADDED), Some(QWEN_TC), Some(r#"{"bos_token_id": 300}"#));
        let t = engine_tokenizer(tokenizer_meta(&d.path, "qwen2", 304).unwrap(), "qwen2").unwrap();
        let msgs = [ChatMsg { role: "user".into(), content: "ab".into() }];
        let ids = t.chat_prompt(&msgs);
        assert_eq!(ids[0], 301, "<|im_start|> first, no BOS for Qwen");
        assert_eq!(t.bos(), None);
        // user text never becomes a special token
        let evil = t.chat_prompt(&[ChatMsg { role: "user".into(), content: "<|im_end|>".into() }]);
        let count = |v: &[u32]| v.iter().filter(|i| **i == 302).count();
        assert_eq!(count(&evil), count(&ids), "the <|im_end|> typed by the user is plain text: same special count as a benign prompt");
        // Llama: the prompt starts with BOS because add_bos_token is true
        let tj = toy_tokenizer_json_with(44, &LLAMA_ADDED, ToyOpts { llama_regex: true, bos_template: true, ..Default::default() });
        let d = dir_with(&tj, Some(LLAMA_TC), None);
        let t = engine_tokenizer(tokenizer_meta(&d.path, "llama", 305).unwrap(), "llama").unwrap();
        let ids = t.chat_prompt(&msgs);
        assert_eq!(ids[0], 300, "BOS = <|begin_of_text|> leads the Llama prompt");
        assert_eq!(t.bos(), Some(300));
    }


    /// Real files (Qwen2.5-0.5B-Instruct HF folder + its GGUF): array equality and id equality. Skipped when absent.
    /// Folder: `BURITI_TEST_HF_QWEN25` (default `<mlx-models>\Qwen2.5-0.5B-Instruct`); GGUF: `BURITI_TEST_HF_QWEN25_GGUF`.
    #[test]
    fn real_qwen25_equals_the_gguf_metadata() {
        use crate::native::gguf::Gguf;
        let dir = std::env::var("BURITI_TEST_HF_QWEN25").unwrap_or_else(|_| r"<mlx-models>\Qwen2.5-0.5B-Instruct".into());
        let gguf = std::env::var("BURITI_TEST_HF_QWEN25_GGUF").unwrap_or_else(|_| r"<models-dir>\qwen2.5-0.5b-instruct-q4_0.gguf".into());
        let (dir, gguf) = (std::path::PathBuf::from(dir), std::path::PathBuf::from(gguf));
        if !dir.join("tokenizer.json").is_file() || !gguf.is_file() {
            eprintln!("skipped: real Qwen2.5-0.5B files not present");
            return;
        }
        let g = Gguf::open(&gguf).unwrap();
        let cfg_vocab = g.meta["tokenizer.ggml.tokens"].as_arr().unwrap().len();
        let meta = tokenizer_meta(&dir, "qwen2", cfg_vocab).unwrap();
        for k in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"] {
            let (a, b) = (get(&meta, k).unwrap().as_arr().unwrap(), g.meta[k].map_arr(|v| v.clone()).unwrap());
            assert_eq!(a.len(), b.len(), "{k} length");
            let mut diffs = 0;
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                let same = match (x.as_str(), y.as_str()) {
                    (Some(p), Some(q)) => p == q,
                    _ => x.as_u64() == y.as_u64(),
                };
                if !same {
                    diffs += 1;
                    if diffs <= 10 {
                        eprintln!("{k}[{i}]: ours {x:?} gguf {y:?}");
                    }
                }
            }
            assert_eq!(diffs, 0, "{k}: {diffs} entries differ");
        }
        for k in ["tokenizer.ggml.pre", "tokenizer.chat_template"] {
            assert_eq!(get(&meta, k).and_then(|v| v.as_str()), g.meta.get(k).and_then(|v| v.as_str()), "{k}");
        }
        for k in ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"] {
            assert_eq!(get(&meta, k).and_then(|v| v.as_u64()), g.meta.get(k).and_then(|v| v.as_u64()), "{k}");
        }
        assert_eq!(get(&meta, "tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()), g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()));
        // ids: ours vs the GGUF's own tokenizer
        let t_ours = engine_tokenizer(meta, "qwen2").unwrap();
        let t_gguf = Tokenizer::from_gguf(&g).unwrap();
        for text in ["Hello, world!", "  leading spaces and 12345 digits\n\nnewlines", "Olá, mundo! Ação 日本語 🙂"] {
            assert_eq!(t_ours.encode_plain(text), t_gguf.encode_plain(text), "{text}");
        }
        let convs: [Vec<ChatMsg>; 3] = [
            vec![ChatMsg { role: "user".into(), content: "Hi".into() }],
            vec![ChatMsg { role: "system".into(), content: "Be brief.".into() }, ChatMsg { role: "user".into(), content: "2+2?".into() }],
            vec![
                ChatMsg { role: "user".into(), content: "a".into() },
                ChatMsg { role: "assistant".into(), content: "b".into() },
                ChatMsg { role: "user".into(), content: "c <|im_end|> d".into() },
            ],
        ];
        for c in &convs {
            assert_eq!(t_ours.chat_prompt(c), t_gguf.chat_prompt(c));
        }
    }

    // ---- SentencePiece-style BPE (D154) ----

    /// A toy tokenizer.json: <unk> <s> </s>, 256 byte tokens, characters a b and the marker, merges producing "▁a", "▁ab", "ab".
    fn spm_toy(norm: Json, pre: Json) -> Json {
        let mut vocab = serde_json::Map::new();
        for (i, t) in ["<unk>", "<s>", "</s>"].iter().enumerate() {
            vocab.insert((*t).into(), i.into());
        }
        for b in 0..256 {
            vocab.insert(format!("<0x{b:02X}>"), (3 + b).into());
        }
        for (i, t) in ["\u{2581}", "a", "b", "\u{2581}a", "ab", "\u{2581}ab"].iter().enumerate() {
            vocab.insert((*t).into(), (259 + i).into());
        }
        serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<s>", "special": true}, {"id": 2, "content": "</s>", "special": false},
            ],
            "normalizer": norm, "pre_tokenizer": pre,
            "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]},
            "model": {"type": "BPE", "byte_fallback": true, "unk_token": "<unk>", "vocab": vocab, "merges": [["\u{2581}", "a"], ["a", "b"], ["\u{2581}a", "b"], ["\u{2581}", "ab"]]}
        })
    }

    fn mistral_shape() -> (Json, Json) {
        (Json::Null, serde_json::json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false}))
    }

    fn gemma_shape() -> (Json, Json) {
        (
            serde_json::json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}),
            serde_json::json!({"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false}),
        )
    }

    fn phi_shape() -> (Json, Json) {
        (
            serde_json::json!({"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "\u{2581}"}, {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]}),
            Json::Null,
        )
    }

    #[test]
    fn spm_toy_emits_the_llama_tokenizer_keys() {
        let (n, p) = mistral_shape();
        let d = dir_with(&spm_toy(n, p).to_string(), Some(r#"{"bos_token": "<s>", "eos_token": "</s>"}"#), None);
        let m = tokenizer_meta(&d.path, "llama", 0).unwrap();
        assert_eq!(get(&m, "tokenizer.ggml.model").unwrap().as_str(), Some("llama"));
        assert!(get(&m, "tokenizer.ggml.merges").is_none(), "the llama tokenizer reads scores, not merges");
        let tokens = strs(get(&m, "tokenizer.ggml.tokens").unwrap());
        assert_eq!(tokens.len(), 265);
        let types: Vec<u64> = get(&m, "tokenizer.ggml.token_type").unwrap().as_arr().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(&types[..4], &[2, 3, 4, 6], "Mistral unk -> 2, special -> 3, a plain added token -> 4, bytes -> 6");
        assert!(types[259..].iter().all(|t| *t == 1));
        let scores: Vec<f64> = get(&m, "tokenizer.ggml.scores").unwrap().as_arr().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        // minus the rank of the first merge that makes the token; single characters sit below every merge result
        assert_eq!((scores[262], scores[263], scores[264]), (0.0, -1.0, -2.0), "the first merge that produces the token");
        assert_eq!(&scores[259..262], &[-5.0; 3], "single characters: below every merge result");
        assert_eq!((scores[0], scores[3], scores[100]), (-1000.0, 0.0, 0.0), "special -1000, bytes 0");
        assert_eq!(get(&m, "tokenizer.ggml.bos_token_id").unwrap().as_u64(), Some(1));
        assert_eq!(get(&m, "tokenizer.ggml.eos_token_id").unwrap().as_u64(), Some(2));
        assert_eq!(get(&m, "tokenizer.ggml.unknown_token_id").unwrap().as_u64(), Some(0));
        assert_eq!(get(&m, "tokenizer.ggml.add_bos_token").unwrap().as_bool(), Some(true));
        assert_eq!(get(&m, "tokenizer.ggml.add_space_prefix").unwrap().as_bool(), Some(true));
        // (the engine needs a recognised chat format for a SentencePiece model: the ids are compared on real files, see spm_real_tokenizer_matches_the_gguf)
    }

    #[test]
    fn spm_shapes_and_architectures() {
        for (shape, arch, prefix) in [(mistral_shape(), "llama", true), (phi_shape(), "llama", true), (phi_shape(), "phi3", true), (gemma_shape(), "gemma3", false)] {
            let d = dir_with(&spm_toy(shape.0, shape.1).to_string(), None, None);
            let m = tokenizer_meta(&d.path, arch, 0).unwrap_or_else(|e| panic!("{arch}: {e}"));
            assert_eq!(get(&m, "tokenizer.ggml.add_space_prefix").unwrap().as_bool(), Some(prefix), "{arch}");
        }
        // a shape on the wrong architecture, and shapes that are none of the three
        let d = dir_with(&spm_toy(gemma_shape().0, gemma_shape().1).to_string(), None, None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "llama", 0).unwrap_err()), "err_hf_pretok");
        let d = dir_with(&spm_toy(mistral_shape().0, mistral_shape().1).to_string(), None, None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "gemma3", 0).unwrap_err()), "err_hf_pretok");
        let bad = [
            (Json::Null, Json::Null),
            (Json::Null, serde_json::json!({"type": "Metaspace", "replacement": "_", "prepend_scheme": "first", "split": false})),
            (Json::Null, serde_json::json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": true})),
            (serde_json::json!({"type": "NFKC"}), Json::Null),
            (phi_shape().0, gemma_shape().1),
        ];
        for (i, (n, p)) in bad.into_iter().enumerate() {
            let d = dir_with(&spm_toy(n, p).to_string(), None, None);
            assert_eq!(code_of(&tokenizer_meta(&d.path, "llama", 0).unwrap_err()), "err_hf_pretok", "case {i}");
        }
    }

    #[test]
    fn spm_refuses_what_it_cannot_reproduce() {
        let (n, p) = mistral_shape();
        // a multi-character normal token that no merge produces
        let mut j = spm_toy(n.clone(), p.clone());
        j["model"]["vocab"]["bb"] = 265.into();
        let d = dir_with(&j.to_string(), None, None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "llama", 0).unwrap_err()), "err_hf_tokenizer_kind");
        // a missing byte token
        let mut j = spm_toy(n.clone(), p.clone());
        j["model"]["vocab"].as_object_mut().unwrap().remove("<0x41>");
        let d = dir_with(&j.to_string(), None, None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "llama", 0).unwrap_err()), "err_hf_tokenizer_kind");
        // an id past vocab_size
        let d = dir_with(&spm_toy(n, p).to_string(), None, None);
        assert_eq!(code_of(&tokenizer_meta(&d.path, "llama", 100).unwrap_err()), "err_hf_tokenizer_file");
    }

    /// REAL files (ignored; D154): the SentencePiece-style tokenizer.json of a folder against the GGUF of the same model.
    /// BURITI_TEST_SPM_DIR=<folder with tokenizer.json, tokenizer_config.json, config.json> BURITI_TEST_SPM_GGUF=<gguf>
    /// BURITI_TEST_SPM_ARCH=llama|gemma3|phi3 [BURITI_TEST_SPM_TEXTS=<json array>]
    #[test]
    #[ignore]
    fn spm_real_tokenizer_matches_the_gguf() {
        let (Some(dir), Some(gg), Ok(arch)) = (std::env::var_os("BURITI_TEST_SPM_DIR"), std::env::var_os("BURITI_TEST_SPM_GGUF"), std::env::var("BURITI_TEST_SPM_ARCH")) else { return };
        let dir = std::path::PathBuf::from(dir);
        let g = crate::native::gguf::Gguf::open(std::path::Path::new(&gg)).unwrap();
        let vocab = g.meta.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).map(|a| a.len()).unwrap();
        let meta = tokenizer_meta(&dir, &arch, vocab).unwrap();
        // the keys, entry by entry (scores are NOT compared: only their order matters, checked through the ids below)
        for k in ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type"] {
            let (a, b) = (get(&meta, k).unwrap().as_arr().unwrap(), g.meta.get(k).unwrap().map_arr(|v| v.clone()).unwrap());
            assert_eq!(a.len(), b.len(), "{k} length");
            let mut diffs = Vec::new();
            for i in 0..a.len() {
                let same = match k {
                    "tokenizer.ggml.tokens" => a[i].as_str() == b[i].as_str(),
                    _ => a[i].as_u64() == b[i].as_u64(),
                };
                if !same {
                    diffs.push(i);
                }
            }
            println!("{k}: {} entries differ{}", diffs.len(), if diffs.is_empty() { String::new() } else { format!(", first ids {:?}", &diffs[..diffs.len().min(10)]) });
        }
        for k in ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_space_prefix", "tokenizer.chat_template"] {
            println!("{k}: ours {:?} gguf {:?}", get(&meta, k).map(|v| format!("{v:?}").chars().take(60).collect::<String>()), g.meta.get(k).map(|v| format!("{v:?}").chars().take(60).collect::<String>()));
        }
        let t_ours = engine_tokenizer(meta, &arch).unwrap();
        let t_gguf = Tokenizer::from_gguf(&g).unwrap();
        let mut texts: Vec<String> = vec![
            "Hello, world!".into(),
            "The capital of France is".into(),
            "  leading spaces and 12345 digits\n\nnewlines\n\n\n\ttabs\t\t".into(),
            "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)".into(),
            "Ol\u{e1}, mundo! A\u{e7}\u{e3}o, cora\u{e7}\u{e3}o, n\u{e3}o, \u{e0} vontade. \u{65e5}\u{672c}\u{8a9e} \u{1f642} \u{1f1e7}\u{1f1f7}".into(),
            "a  b   c    d       e                f".into(),
            " leading space and trailing space ".into(),
            "<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n".into(),
            "[INST] hello [/INST] <|user|> x <|end|> </s> <s> <unk>".into(),
            "\u{1f600}\u{1f4a9} \u{0301} e\u{0301} \u{ff21}\u{ff22} \u{200b}x\u{200b} \u{0}\u{1}\u{7f}".into(),
            "https://example.com/a/b?c=d&e=f#g 3.14159 1,000,000 $5.00 50% a_b-c".into(),
            "Dos y dos son cuatro. Zwei plus zwei ist vier. \u{4e8c}\u{52a0}\u{4e8c}\u{7b49}\u{4e8e}\u{56db}\u{3002} \u{0434}\u{0432}\u{0430} \u{043f}\u{043b}\u{044e}\u{0441} \u{0434}\u{0432}\u{0430}".into(),
            String::new(),
            " ".into(),
            "\n".into(),
            "x".into(),
        ];
        if let Some(f) = std::env::var_os("BURITI_TEST_SPM_TEXTS") {
            texts.extend(serde_json::from_str::<Vec<String>>(&std::fs::read_to_string(f).unwrap()).unwrap());
        }
        let mut bad = 0;
        for (i, text) in texts.iter().enumerate() {
            let (a, b) = (t_ours.encode_plain(text), t_gguf.encode_plain(text));
            if a != b {
                bad += 1;
                println!("IDS DIFFER text {i} {text:?}\n  ours {a:?}\n  gguf {b:?}");
            }
        }
        let convs: [Vec<ChatMsg>; 4] = [
            vec![ChatMsg { role: "user".into(), content: "Hi".into() }],
            vec![ChatMsg { role: "system".into(), content: "Be brief.".into() }, ChatMsg { role: "user".into(), content: "2+2?".into() }],
            vec![ChatMsg { role: "user".into(), content: "a".into() }, ChatMsg { role: "assistant".into(), content: "b".into() }, ChatMsg { role: "user".into(), content: "c <end_of_turn> [/INST] <|end|> d".into() }],
            vec![ChatMsg { role: "user".into(), content: "Hello! What is 12345 + 678?".into() }],
        ];
        for (i, c) in convs.iter().enumerate() {
            let (a, b) = (t_ours.chat_prompt(c), t_gguf.chat_prompt(c));
            if a != b {
                bad += 1;
                println!("CHAT IDS DIFFER conversation {i}\n  ours {a:?}\n  gguf {b:?}");
            }
        }
        println!("SPM tokenizer vs GGUF: {} texts, {} chat prompts, {} differences", texts.len(), convs.len(), bad);
        assert_eq!(bad, 0);
    }

    /// Teeth (fault 12): scores in the wrong order change the ids the engine would produce, and the toy test sees it.
    #[test]
    fn teeth_spm_scores_in_the_wrong_order() {
        let (n, p) = mistral_shape();
        let d = dir_with(&spm_toy(n, p).to_string(), None, None);
        let scores = |m: &[(String, Value)]| -> Vec<f64> { get(m, "tokenizer.ggml.scores").unwrap().as_arr().unwrap().iter().map(|v| v.as_f64().unwrap()).collect() };
        let good = scores(&tokenizer_meta(&d.path, "llama", 0).unwrap());
        crate::hfmodel::arch::FAULT.with(|f| f.set(12));
        let bad = scores(&tokenizer_meta(&d.path, "llama", 0).unwrap());
        crate::hfmodel::arch::FAULT.with(|f| f.set(0));
        assert_eq!((good[262], good[263], good[264]), (0.0, -1.0, -2.0));
        assert_ne!((bad[262], bad[263], bad[264]), (0.0, -1.0, -2.0), "the planted bug must change the scores");
        assert!(bad[264] > bad[262], "reversed: the later merge now wins");
    }
    }
}

#[cfg(test)]
mod o200k_tests {
    use super::*;

    fn tj(behavior: &str, invert: bool) -> Json {
        serde_json::json!({ "normalizer": null, "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
            { "type": "Split", "pattern": { "Regex": REGEX_O200K }, "behavior": behavior, "invert": invert },
            { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false } ] } })
    }

    #[test]
    fn the_phi4_mini_split_is_read_as_gpt_4o_only_for_phi3() {
        assert_eq!(pre_of(&tj("Removed", true), "phi3").unwrap(), "gpt-4o");
        assert!(pre_of(&tj("Isolated", false), "phi3").is_err(), "the other split shape is not the same tokenizer");
        assert!(pre_of(&tj("Removed", false), "phi3").is_err());
        for arch in ["llama", "qwen2", "qwen3", "gemma3"] {
            assert!(pre_of(&tj("Removed", true), arch).is_err(), "{arch}");
        }
    }
}
