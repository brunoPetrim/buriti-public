//! The tokenizer of a T5 translation model: the SentencePiece unigram of `encoder/unigram.rs` plus what a translator needs.
//!
//! - **Language tags.** `<2pt>`, `<2ja>`... are user-defined pieces in the original `spiece.model`, but the GGUF converter types them as
//!   normal tokens, so a text with `<2ja>` inside would switch the language. Here every tag and every other marker of the model (`<mask>`,
//!   `<ctrlN>`, `<2translate>`...) becomes a control token: only this module emits them, never the text of a user.
//! - **Unknown characters** become the tokens of their UTF-8 bytes (`byte_fallback` of the original model), when the file has the 256.
//! - **Unknown token id**: the files read have no `tokenizer.ggml.unknown_token_id`; the token typed UNKNOWN is used, not the default 2 of
//!   the format, which is `</s>` in this family.

use std::collections::HashMap;

use super::plant;
use crate::native::{
    model::encoder::unigram::{Unigram, UnigramData},
    gguf::{Gguf, Value},
};

const SPACE: char = '\u{2581}';
const T_NORMAL: u8 = 1;
const T_UNKNOWN: u8 = 2;
const T_CONTROL: u8 = 3;
const T_USER: u8 = 4;
const T_BYTE: u8 = 6;

/// What a token contributes to the text.
#[derive(Clone, Copy, PartialEq)]
enum Out {
    Text,
    Byte(u8),
    Nothing,
}

pub struct MtTok {
    uni: Unigram,
    /// tag name without `<2` and `>` -> id
    tags: HashMap<String, u32>,
    bytes: Option<Box<[u32; 256]>>,
    out: Vec<Out>,
    space: u32,
    pub eos: u32,
}

/// `<2pt>` -> `pt`; `<0x41>` -> no.
fn tag_name(t: &str) -> Option<&str> {
    let n = t.strip_prefix("<2")?.strip_suffix('>')?;
    (!n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(n)
}

/// A marker of the model that a text must never produce.
fn is_marker(t: &str) -> bool {
    tag_name(t).is_some() || t == "<2>" || t == "<mask>" || t.strip_prefix("<ctrl").and_then(|r| r.strip_suffix('>')).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn byte_of(t: &str) -> Option<u8> {
    let h = t.strip_prefix("<0x")?.strip_suffix('>')?;
    (h.len() == 2).then(|| u8::from_str_radix(h, 16).ok()).flatten()
}

impl MtTok {
    pub fn from_gguf(g: &Gguf) -> Result<MtTok, String> {
        let mut d = UnigramData::from_gguf(g)?;
        if g.meta.get("tokenizer.ggml.unknown_token_id").and_then(Value::as_u64).is_none() {
            if let Some(i) = d.types.iter().position(|&t| t == T_UNKNOWN) {
                d.unk = i as u32;
            }
        }
        MtTok::new(d)
    }

    pub fn new(mut d: UnigramData) -> Result<MtTok, String> {
        if d.types.len() != d.tokens.len() {
            return Err("tokenizer.ggml.tokens, scores and token_type must have the same non-zero size".to_string());
        }
        let eos = d.eos.filter(|&e| (e as usize) < d.tokens.len()).ok_or("the tokenizer has no end token")?;
        let mut tags = HashMap::new();
        let mut table = [u32::MAX; 256];
        let mut out = Vec::with_capacity(d.tokens.len());
        for (id, t) in d.tokens.iter().enumerate() {
            if let Some(n) = tag_name(t) {
                tags.insert(n.to_string(), id as u32);
            }
            if is_marker(t) && !plant(9) {
                d.types[id] = T_CONTROL; // planted 9: a tag written in the text is obeyed
            }
            out.push(match d.types[id] {
                T_BYTE => match byte_of(t) {
                    Some(b) => {
                        table[b as usize] = id as u32;
                        Out::Byte(b)
                    }
                    None => Out::Nothing,
                },
                T_NORMAL | T_USER | 5 => Out::Text,
                _ => Out::Nothing,
            });
        }
        let bytes = table.iter().all(|&i| i != u32::MAX).then(|| Box::new(table));
        let space = d.tokens.iter().position(|t| t.chars().eq([SPACE])).ok_or("the tokenizer has no space token")? as u32;
        Ok(MtTok { uni: Unigram::new(d)?, tags, bytes, out, space, eos })
    }

    pub fn vocab_size(&self) -> usize {
        self.uni.vocab_size()
    }

    /// The id of the tag of a language (`pt` for `<2pt>`), when the model has it.
    pub fn tag(&self, name: &str) -> Option<u32> {
        self.tags.get(name).copied()
    }

    /// The tokens of a piece of text, without tag and without end token. Runs of spaces count as one.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let clean = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let table = if plant(8) { None } else { self.bytes.as_deref() }; // planted 8: unknown characters are lost
        self.uni.encode_with(&clean, table)
    }

    /// What the encoder reads: `<2xx> text </s>`. The space token in front is what SentencePiece makes of `"<2xx> text"` (the prefix space
    /// stands before the tag, and the one after the tag belongs to the first word).
    pub fn source_ids(&self, tag: u32, text: &str) -> Vec<u32> {
        let mut ids = vec![self.space, tag];
        ids.extend(self.encode(text));
        ids.push(self.eos);
        ids
    }

    pub fn detok(&self) -> Detok<'_> {
        Detok::new(self)
    }

    /// The text of a whole list of tokens.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut d = self.detok();
        let mut s: String = ids.iter().map(|&i| d.push(i)).collect();
        s.push_str(&d.finish());
        s
    }
}

impl Pieces for MtTok {
    fn piece(&self, id: u32) -> Piece<'_> {
        match self.out.get(id as usize) {
            Some(Out::Text) => Piece::Text(self.uni.token_text(id).unwrap_or("")),
            Some(Out::Byte(b)) => Piece::Byte(*b),
            _ => Piece::Nothing,
        }
    }
}

/// What a token adds to the text (U+2581 stands for a space).
pub enum Piece<'a> {
    Text(&'a str),
    Byte(u8),
    Nothing,
}

/// The output side of a tokenizer (T5 or Marian).
pub trait Pieces {
    fn piece(&self, id: u32) -> Piece<'_>;
}

/// Tokens to text one at a time: bytes wait until they make a whole character.
pub struct Detok<'a> {
    tok: &'a dyn Pieces,
    pending: Vec<u8>,
    started: bool,
}

impl<'a> Detok<'a> {
    pub fn new(tok: &'a dyn Pieces) -> Detok<'a> {
        Detok { tok, pending: Vec::new(), started: false }
    }

    /// The text that became certain with this token (often empty).
    pub fn push(&mut self, id: u32) -> String {
        let tok = self.tok;
        match tok.piece(id) {
            Piece::Byte(b) => {
                self.pending.push(b);
                self.take_whole()
            }
            Piece::Text(t) => {
                let mut s = self.finish();
                s.push_str(&t.replace(SPACE, " "));
                self.trim(s)
            }
            Piece::Nothing => String::new(),
        }
    }

    /// What is left at the end: an incomplete character becomes U+FFFD.
    pub fn finish(&mut self) -> String {
        let p = std::mem::take(&mut self.pending);
        if p.is_empty() {
            return String::new();
        }
        self.trim(String::from_utf8_lossy(&p).into_owned())
    }

    fn take_whole(&mut self) -> String {
        let ready = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // cut in the middle of a character: wait for the rest; invalid bytes come out as U+FFFD at once
            Err(e) => match e.error_len() {
                None => e.valid_up_to(),
                Some(bad) => e.valid_up_to() + bad,
            },
        };
        let rest = self.pending.split_off(ready);
        let whole = std::mem::replace(&mut self.pending, rest);
        self.trim(String::from_utf8_lossy(&whole).into_owned())
    }

    /// The space in front of the first word is not part of the text.
    fn trim(&mut self, s: String) -> String {
        if self.started {
            return s;
        }
        let t = s.trim_start_matches(' ');
        self.started = !t.is_empty();
        t.to_string()
    }
}
