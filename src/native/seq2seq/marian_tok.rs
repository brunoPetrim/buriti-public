//! The tokenizer of a Marian (Opus-MT) model: the SentencePiece unigram of the source language, whose pieces are then looked up in the
//! SHARED vocabulary of the model (`vocab.json`), which has another order.
//!
//! Source followed: Hugging Face transformers v4.57.1 `tokenization_marian.py` (`remove_language_code`, `_tokenize`,
//! `_convert_token_to_id`, `build_inputs_with_special_tokens`, `convert_tokens_to_string`). Read there: the pieces of `source.spm`, one id
//! per piece with `<unk>` for a piece the vocabulary lacks, the language token `>>xxx<<` in front, `</s>` at the end. The Moses
//! punctuation normaliser is only offered as `normalize()`; the encoding itself does not call it, so it is not applied here either.
//!
//! A text that contains `>>por<<` is plain text here: only the language chosen in the window becomes a language token.

use std::collections::HashMap;

use super::{
    opus_plant,
    tok::{byte_of, Detok, Piece, Pieces},
};
use crate::native::{
    gguf::{Gguf, Value},
    model::encoder::unigram::{Unigram, UnigramData},
};

const T_UNKNOWN: u8 = 2;
const T_BYTE: u8 = 6;

#[derive(Clone, Copy)]
enum Out {
    Text,
    Byte(u8),
    Nothing,
}

pub struct MarianTok {
    uni: Unigram,
    /// piece of the source tokenizer -> id of the model
    ids: Vec<u32>,
    /// piece index of each byte value, when the tokenizer falls back to bytes
    bytes: Option<Box<[u32; 256]>>,
    /// the shared vocabulary, by id
    vocab: Vec<String>,
    out: Vec<Out>,
    /// language code of the window -> its language token (`None`: the model has one target language and takes no token)
    targets: HashMap<String, Option<u32>>,
    pub eos: u32,
    pub pad: u32,
}

/// `>>por<<`
pub fn is_language_token(t: &str) -> bool {
    t.strip_prefix(">>").and_then(|r| r.strip_suffix("<<")).is_some_and(|n| !n.is_empty() && !n.contains(char::is_whitespace))
}

impl MarianTok {
    pub fn from_gguf(g: &Gguf) -> Result<MarianTok, String> {
        let miss = |k: &str| format!("missing metadata: marian.{k}");
        let texts = |k: &str| g.meta.get(&format!("marian.{k}")).and_then(Value::as_arr).map(|a| a.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect::<Vec<_>>()).ok_or_else(|| miss(k));
        let nums = |k: &str| g.meta.get(&format!("marian.{k}")).and_then(|v| v.map_arr(|x| x.as_u64().unwrap_or(u64::MAX))).ok_or_else(|| miss(k));
        let id = |k: &str| g.meta.get(&format!("marian.{k}")).and_then(Value::as_u64).ok_or_else(|| miss(k));
        let flag = |k: &str| g.meta.get(&format!("marian.{k}")).and_then(Value::as_u64) == Some(1);
        let vocab = texts("tokens")?;
        let inside = |v: u64, what: &str| if (v as usize) < vocab.len() && v < u64::from(u32::MAX) { Ok(v as u32) } else { Err(format!("the {what} is outside the vocabulary")) };
        let eos = inside(id("eos_token_id")?, "end token")?;
        let unk = inside(id("unknown_token_id")?, "unknown token")?;
        let pad = inside(id("padding_token_id")?, "padding token")?;

        let pieces = texts("source.pieces")?;
        let scores: Vec<f32> = g.meta.get("marian.source.scores").and_then(|v| v.map_arr(|x| x.as_f64().unwrap_or(0.0) as f32)).ok_or_else(|| miss("source.scores"))?;
        let types: Vec<u8> = nums("source.types")?.iter().map(|t| u8::try_from(*t).unwrap_or(0)).collect();
        let charsmap: Vec<u8> = match g.meta.get("marian.source.charsmap").and_then(|v| v.map_arr(|x| x.as_u64().unwrap_or(0) as u8)) {
            Some(c) => c,
            None => Vec::new(),
        };
        if pieces.len() != types.len() {
            return Err("the source tokenizer is inconsistent".to_string());
        }
        let by_text: HashMap<&str, u32> = vocab.iter().enumerate().map(|(i, t)| (t.as_str(), i as u32)).collect();
        // planted 1: the index of the source tokenizer is taken as the id of the model
        let ids: Vec<u32> = pieces.iter().enumerate().map(|(i, p)| if opus_plant(1) { i as u32 } else { by_text.get(p.as_str()).copied().unwrap_or(unk) }).collect();
        let first_unknown = types.iter().position(|&t| t == T_UNKNOWN).ok_or("the source tokenizer has no unknown piece")? as u32;
        let mut table = [u32::MAX; 256];
        if flag("source.byte_fallback") {
            for (i, p) in pieces.iter().enumerate() {
                if let (T_BYTE, Some(b)) = (types[i], byte_of(p)) {
                    table[b as usize] = i as u32;
                }
            }
        }
        let bytes = table.iter().all(|&i| i != u32::MAX).then(|| Box::new(table));
        let out = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| match byte_of(t) {
                Some(b) => Out::Byte(b),
                None if [eos, unk, pad].contains(&(i as u32)) || t == "<s>" || is_language_token(t) => Out::Nothing,
                None => Out::Text,
            })
            .collect();
        let mut targets = HashMap::new();
        for t in texts("targets")? {
            // "pt-BR=>>pob<<", or "es=" for a model with one target language
            let (code, token) = t.split_once('=').ok_or("invalid list of target languages")?;
            let id = match token {
                "" => None,
                k => Some(*by_text.get(k).filter(|_| is_language_token(k)).ok_or_else(|| format!("the vocabulary has no language token {k}"))?),
            };
            targets.insert(code.to_string(), id);
        }
        let uni = Unigram::new(UnigramData {
            tokens: pieces,
            scores,
            types,
            charsmap,
            unk: first_unknown,
            bos: None,
            eos: None,
            sep: None,
            add_bos: false,
            add_eos: false,
            add_sep: false,
            add_space_prefix: flag("source.add_dummy_prefix"),
            remove_extra_whitespaces: flag("source.remove_extra_whitespaces"),
            treat_whitespace_as_suffix: flag("source.whitespace_as_suffix"),
        })?;
        Ok(MarianTok { uni, ids, bytes, vocab, out, targets, eos, pad })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The language token for a code of the window; `None` when the model does not write that language.
    pub fn target(&self, code: &str) -> Option<Option<u32>> {
        self.targets.get(code).copied()
    }

    /// The ids of a piece of text, without language token and without end token.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let table = if opus_plant(2) { None } else { self.bytes.as_deref() }; // planted 2: unknown characters are lost
        self.uni.encode_with(text, table).into_iter().map(|p| self.ids[p as usize]).collect()
    }

    /// What the encoder reads: `[language token] text </s>`.
    pub fn source_ids(&self, tag: Option<u32>, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = tag.into_iter().collect();
        ids.extend(self.encode(text));
        if opus_plant(3) {
            return ids; // planted 3: no end token
        }
        ids.push(self.eos);
        ids
    }

    pub fn detok(&self) -> Detok<'_> {
        Detok::new(self)
    }
}

impl Pieces for MarianTok {
    fn piece(&self, id: u32) -> Piece<'_> {
        match self.out.get(id as usize) {
            Some(Out::Text) => Piece::Text(&self.vocab[id as usize]),
            Some(Out::Byte(b)) => Piece::Byte(*b),
            _ => Piece::Nothing,
        }
    }
}
