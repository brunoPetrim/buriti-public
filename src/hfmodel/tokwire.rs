//! The loader side of the generic tokenizer (round a34, ROADMAP item 142).
//!
//! `tokenizer::tokenizer_meta` turns the few `tokenizer.json` files it knows (byte-level BPE with the Qwen / Llama 3 / o200k
//! regexes, three SentencePiece-style shapes) into the `tokenizer.*` keys of a GGUF and REFUSES the rest (`err_hf_tokenizer_kind`,
//! `err_hf_pretok`). `tokenizer_meta_or_json` keeps that converter first and byte for byte the same; ONLY when it refuses for one
//! of those two reasons does it read the file with `tokjson` (any BPE, Unigram, WordPiece or WordLevel with the normalizers,
//! pre-tokenizers, post-processors and decoders of that module) and emit a different GGUF tokenizer: `tokenizer.ggml.model =
//! "buriti-json"`, with the text of `tokenizer.json` (and the two small config files) inside the metadata. The engine
//! (`native::tokenizer::json`) then encodes, decodes and streams with `tokjson` instead of its own BPE.
//!
//! The chat prompt of such a folder always comes from the template of the folder (`tokenizer_config.json` `chat_template` or
//! `chat_template.jinja`) through the generic Jinja path of `native::chat_generic`; there is no hand-written chat format and no
//! tool calling for it. Not reachable from the GGUF-to-GGUF path nor from `convert.rs` (the folder-to-GGUF file converter still
//! refuses these folders: a GGUF file cannot carry this tokenizer for llama.cpp).
//!
//! Planted bugs (tests only, `BURITI_PLANT_A34_TOKWIRE=<n>`): 1 the fallback also takes a folder the converter accepts, 2 the end
//! ids of `generation_config.json` are ignored, 3 a hole in the vocabulary is written as a normal token, 4 `add_bos_token` is
//! always written true, 5 the special added tokens are typed normal (type 1), 6 a refusal of the new reader is replaced by the
//! converter's error (`err_hf_tokjson` lost), 7 user text is parsed for special tokens (`native/tokenizer/json.rs`), 8 the streaming
//! bytes are computed after the template's delimiters are marked special (a `<think>` the model writes disappears), 9 the delimiters
//! the template writes are not marked special (user text can become `<think>`).

use std::path::Path;

use serde_json::Value as Json;

use super::tokenizer::{chat_template, file_err, read_text, tokenizer_meta, MAX_SMALL_BYTES, MAX_TOKENIZER_BYTES};
use super::tokjson::{Tokenizer as Tj, MAX_VOCAB};
use crate::native::gguf::Value;

/// `tokenizer.ggml.model` of a folder read through `tokjson`.
pub const MODEL: &str = "buriti-json";
/// The text of `tokenizer.json`.
pub const KEY_JSON: &str = "tokenizer.buriti.json";
/// The text of `tokenizer_config.json` (absent when the folder has none).
pub const KEY_CONFIG: &str = "tokenizer.buriti.config";
/// The text of `special_tokens_map.json` (absent when the folder has none).
pub const KEY_SPECIAL_MAP: &str = "tokenizer.buriti.special_map";
/// Every end-of-generation id (tokenizer_config, config.json, generation_config.json), the first one first.
pub const KEY_EOS_IDS: &str = "tokenizer.buriti.eos_ids";

/// Planted bugs of round a34 (see the module text); read once per process.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A34_TOKWIRE").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// `BURITI_NO_TOKJSON=1` (diagnostic, environment only, never from the web) switches the fallback off: the refusals of the converter
/// are reported as before this round.
fn disabled() -> bool {
    std::env::var_os("BURITI_NO_TOKJSON").is_some()
}

fn refused_by_the_converter(e: &str) -> bool {
    matches!(crate::errcode::code_of(e).as_deref(), Some("err_hf_tokenizer_kind") | Some("err_hf_pretok"))
}

/// The tokenizer keys of a model folder: the converter's, and for a folder it refuses the `tokjson` ones. When the new reader fails
/// too, ITS error is returned (it names what is unsupported or missing: `err_hf_tokjson`, `err_hf_tokenizer_file`); with
/// `BURITI_NO_TOKJSON=1` the converter's refusal comes back as before this round.
pub fn tokenizer_meta_or_json(dir: &Path, arch: &str, cfg_vocab: usize) -> Result<Vec<(String, Value)>, String> {
    let first = tokenizer_meta(dir, arch, cfg_vocab);
    let forced = plant(1) && first.is_ok() && !disabled();
    match first {
        Ok(m) if !forced => Ok(m),
        Err(e) if !disabled() && refused_by_the_converter(&e) => match json_meta(dir, cfg_vocab) {
            Ok(m) => Ok(m),
            Err(_) if plant(6) => Err(e),
            Err(e2) => Err(e2),
        },
        Ok(_) => json_meta(dir, cfg_vocab),
        Err(e) => Err(e),
    }
}

fn read_json(dir: &Path, name: &str) -> Option<Json> {
    let t = read_text(&dir.join(name), name, MAX_SMALL_BYTES, false).ok().flatten()?;
    serde_json::from_str(&t).ok()
}

/// The ids named by `key` (a number or a list of numbers) of a config file.
fn ids_of(j: Option<&Json>, key: &str) -> Vec<u32> {
    let Some(v) = j.and_then(|j| j.get(key)) else { return Vec::new() };
    match v {
        Json::Array(a) => a.iter().filter_map(|x| x.as_u64()).filter(|x| *x <= u32::MAX as u64).map(|x| x as u32).collect(),
        other => other.as_u64().filter(|x| *x <= u32::MAX as u64).map(|x| vec![x as u32]).unwrap_or_default(),
    }
}

/// The `tokenizer.*` keys of a folder read through `tokjson` (see the module text). `cfg_vocab` is `config.json` `vocab_size`
/// (0 = unknown); the token arrays have one entry per id up to the largest id of the file (`arch::pad_vocab` pads them to the
/// embedding size). Errors: `err_hf_tokjson` (the file uses something the reader refuses), `err_hf_tokenizer_file` (unreadable,
/// empty, ids beyond `vocab_size`, no end-of-generation token).
pub fn json_meta(dir: &Path, cfg_vocab: usize) -> Result<Vec<(String, Value)>, String> {
    let json_text = read_text(&dir.join("tokenizer.json"), "tokenizer.json", MAX_TOKENIZER_BYTES, true)?.ok_or_else(|| file_err("tokenizer.json", "missing"))?;
    let config_text = read_text(&dir.join("tokenizer_config.json"), "tokenizer_config.json", MAX_SMALL_BYTES, false)?;
    let map_text = read_text(&dir.join("special_tokens_map.json"), "special_tokens_map.json", MAX_SMALL_BYTES, false)?;
    let tok = Tj::from_json_str(&json_text, config_text.as_deref(), map_text.as_deref())?;

    let n = tok.id_bound();
    if n == 0 {
        return Err(file_err("tokenizer.json", "empty vocabulary"));
    }
    if n > MAX_VOCAB {
        return Err(file_err("tokenizer.json", &format!("vocabulary size {n} out of range")));
    }
    if cfg_vocab > 0 && n > cfg_vocab {
        return Err(file_err("tokenizer.json", &format!("token id {} is not below vocab_size {cfg_vocab}", n - 1)));
    }
    let mut tokens: Vec<Value> = Vec::with_capacity(n);
    let mut types: Vec<Value> = Vec::with_capacity(n);
    for id in 0..n as u32 {
        match tok.id_to_token(id) {
            Some(t) => {
                tokens.push(Value::S(t.to_string()));
                // the same numbers a converted GGUF has: 1 normal, 3 control (an added token marked special), 4 user defined (any other added)
                types.push(Value::I(if tok.is_special_id(id) && !plant(5) {
                    3
                } else if tok.is_added_id(id) {
                    4
                } else {
                    1
                }));
            }
            None => {
                tokens.push(Value::S(format!("[PAD{id}]")));
                types.push(Value::I(if plant(3) { 1 } else { 5 }));
            }
        }
    }

    // BOS and the end-of-generation ids: tokenizer_config (by text), then config.json and generation_config.json (ids; a list is all taken)
    let cfg = read_json(dir, "config.json");
    let gen = read_json(dir, "generation_config.json");
    let in_vocab = |i: &u32| (*i as usize) < n && tok.id_to_token(*i).is_some();
    let bos = tok.special.bos.or_else(|| ids_of(cfg.as_ref(), "bos_token_id").into_iter().find(in_vocab));
    let mut eos_ids: Vec<u32> = Vec::new();
    let mut push_eos = |ids: Vec<u32>| {
        for i in ids {
            if in_vocab(&i) && !eos_ids.contains(&i) {
                eos_ids.push(i);
            }
        }
    };
    push_eos(tok.special.eos.into_iter().collect());
    push_eos(ids_of(cfg.as_ref(), "eos_token_id"));
    if !plant(2) {
        push_eos(ids_of(gen.as_ref(), "eos_token_id"));
    }
    if eos_ids.is_empty() {
        // an encoder (BERT, WordPiece) has no end-of-generation token: the separator the files name ends a text there
        let sep = [config_text.as_deref(), map_text.as_deref()].into_iter().flatten().find_map(|t| {
            let j: Json = serde_json::from_str(t).ok()?;
            let v = j.get("sep_token")?;
            let text = v.as_str().or_else(|| v.get("content").and_then(|c| c.as_str()))?;
            tok.token_to_id(text)
        });
        eos_ids.extend(sep.filter(in_vocab));
    }
    if eos_ids.is_empty() {
        return Err(file_err("tokenizer_config.json", "no end-of-generation token (eos_token of tokenizer_config.json or eos_token_id of config.json)"));
    }

    let tc_json: Option<Json> = config_text.as_deref().and_then(|t| serde_json::from_str(t).ok());
    let add_bos = if plant(4) { true } else { tok.add_bos.unwrap_or_else(|| tok.post_adds_special()) };
    let template = chat_template(dir, tc_json.as_ref());

    let mut out: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::S(MODEL.into())),
        ("tokenizer.ggml.pre".into(), Value::S(MODEL.into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens)),
        ("tokenizer.ggml.token_type".into(), Value::A(types)),
        (KEY_JSON.into(), Value::S(json_text)),
    ];
    if let Some(c) = config_text {
        out.push((KEY_CONFIG.into(), Value::S(c)));
    }
    if let Some(m) = map_text {
        out.push((KEY_SPECIAL_MAP.into(), Value::S(m)));
    }
    if let Some(b) = bos {
        out.push(("tokenizer.ggml.bos_token_id".into(), Value::U(b as u64)));
    }
    out.push(("tokenizer.ggml.eos_token_id".into(), Value::U(eos_ids[0] as u64)));
    out.push((KEY_EOS_IDS.into(), Value::A(eos_ids.iter().map(|i| Value::U(*i as u64)).collect())));
    out.push(("tokenizer.ggml.add_bos_token".into(), Value::B(add_bos)));
    if let Some(t) = template {
        out.push(("tokenizer.chat_template".into(), Value::S(t)));
    }
    Ok(out)
}
