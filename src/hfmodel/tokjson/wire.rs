//! What the folder loader and the engine need from the generic tokenizer beyond `encode`/`decode` (round a34, ROADMAP item 142):
//! the id bound, the added-token list, the "never a special token from user text" marking, and the bytes of ONE token for
//! streaming (a decoder works on a whole list of tokens; the engine prints one token at a time and must keep the raw bytes of a
//! character that is split over several tokens).
//!
//! Streaming bytes follow the decoder chain of the file one token at a time: `Replace`, `Metaspace`, `WordPiece` (the prefix),
//! `ByteLevel`, `ByteFallback` and a `Strip` that is not behind a `Fuse`. What needs the whole list is NOT done per token and is
//! reported by `strips_first_space` instead (the engine removes one leading space of the first piece of an answer): the first-token
//! cut of `Metaspace`, the `Strip` behind a `Fuse` (the Llama 2 decoder) and the first-token rule of `WordPiece`. The `WordPiece`
//! `cleanup` (" ." to ".") and a `Fuse` itself are not applied (not covered).

use super::decoder::Decoder;
use super::normalizer::replace_all;
use super::pretok::{char_byte, Scheme};
use super::Tokenizer;

/// The decoders of a chain in order, `Sequence` flattened.
fn flatten<'a>(d: &'a Decoder, out: &mut Vec<&'a Decoder>) {
    match d {
        Decoder::Sequence(v) => {
            for x in v {
                flatten(x, out);
            }
        }
        other => out.push(other),
    }
}

/// `<0xAB>` -> the byte.
fn byte_token(t: &str) -> Option<u8> {
    let h = t.strip_prefix("<0x")?.strip_suffix('>')?;
    if h.len() != 2 {
        return None;
    }
    u8::from_str_radix(h, 16).ok()
}

/// The `Strip` decoder on one token (the same rule as `Decoder::chain`).
fn strip_chars(t: &str, content: char, start: usize, stop: usize) -> String {
    let chars: Vec<char> = t.chars().collect();
    let mut start_cut = 0;
    for (i, c) in chars.iter().enumerate().take(start) {
        if *c == content {
            start_cut = i + 1;
        } else {
            break;
        }
    }
    let mut stop_cut = chars.len();
    for i in 0..stop {
        if i >= chars.len() {
            break;
        }
        let index = chars.len() - i - 1;
        if chars[index] == content {
            stop_cut = index;
        } else {
            break;
        }
    }
    if start_cut >= stop_cut {
        String::new()
    } else {
        chars[start_cut..stop_cut].iter().collect()
    }
}

/// A token while it goes through the chain: still text, or already raw bytes.
enum Stage {
    Text(String),
    Bytes(Vec<u8>),
}

impl Tokenizer {
    /// One past the largest id of the model and of the added tokens (holes included).
    pub fn id_bound(&self) -> usize {
        let added = self.added.toks.iter().map(|t| t.id as usize + 1).max().unwrap_or(0);
        self.model.id_bound().max(added)
    }

    /// Is this id one of the added tokens (special or not)?
    pub fn is_added_id(&self, id: u32) -> bool {
        self.added.by_id.contains_key(&id)
    }

    /// Every added token as `(content, id, special)`, in the order of the file.
    pub fn added_tokens(&self) -> Vec<(String, u32, bool)> {
        self.added.toks.iter().map(|t| (t.content.clone(), t.id, t.special)).collect()
    }

    /// Marks added tokens as special: from now on `encode(.., parse_special = false)` never looks for them in the text. The loader does
    /// it for the tokens the chat template writes itself (`<think>`, `<tool_call>`, ...) so that text typed by the user can never
    /// become one of them. It does not change `piece_bytes` of tokens computed before (compute those first).
    pub fn mark_special(&mut self, ids: &[u32]) {
        for id in ids {
            if let Some(&i) = self.added.by_id.get(id) {
                if !self.added.toks[i].special {
                    self.added.toks[i].special = true;
                    let c = self.added.toks[i].content.clone();
                    self.added.special_texts.insert(c);
                }
            }
        }
    }

    /// Does the post-processor of the file add a BOS (or CLS) to a single sequence?
    pub fn post_adds_special(&self) -> bool {
        self.post.as_ref().is_some_and(|p| p.adds_special())
    }

    /// The first piece of an answer loses one leading space (the whole-list rules of the decoder: see the module text).
    pub fn strips_first_space(&self) -> bool {
        let Some(d) = &self.decoder else { return false };
        let mut stages = Vec::new();
        flatten(d, &mut stages);
        let mut fused = false;
        for s in stages {
            match s {
                Decoder::Fuse => fused = true,
                Decoder::Metaspace { scheme, .. } if *scheme != Scheme::Never => return true,
                Decoder::Strip { start, .. } if fused && *start > 0 => return true,
                Decoder::WordPiece { .. } => return true,
                _ => {}
            }
        }
        false
    }

    /// The UTF-8 bytes this token adds to the text of an answer; empty for an added token marked special and for an id without a token.
    /// A byte-fallback token (`<0xAB>`) gives its single byte, so a character split over several tokens is rebuilt by the caller.
    pub fn piece_bytes(&self, id: u32) -> Vec<u8> {
        let Some(text) = self.id_to_token(id) else { return Vec::new() };
        if self.is_special_id(id) {
            return Vec::new();
        }
        let Some(d) = &self.decoder else { return text.as_bytes().to_vec() };
        let mut stages = Vec::new();
        flatten(d, &mut stages);
        let mut cur = Stage::Text(text.to_string());
        let mut fused = false;
        for s in stages {
            cur = match (s, cur) {
                (Decoder::Fuse, c) => {
                    fused = true;
                    c
                }
                (Decoder::ByteLevel, Stage::Text(t)) => {
                    let mapped: Option<Vec<u8>> = t.chars().map(char_byte).collect();
                    Stage::Bytes(mapped.unwrap_or_else(|| t.into_bytes()))
                }
                (Decoder::ByteFallback, Stage::Text(t)) => match byte_token(&t) {
                    Some(b) => Stage::Bytes(vec![b]),
                    None => Stage::Text(t),
                },
                (Decoder::Metaspace { rep, .. }, Stage::Text(t)) => Stage::Text(t.chars().map(|c| if c == *rep { ' ' } else { c }).collect()),
                (Decoder::Replace { pat, content }, Stage::Text(t)) => match replace_all(pat, &t, content) {
                    Ok(r) => Stage::Text(r),
                    Err(_) => Stage::Text(t),
                },
                (Decoder::WordPiece { prefix, .. }, Stage::Text(t)) => Stage::Text(match t.strip_prefix(prefix.as_str()) {
                    Some(rest) => rest.to_string(),
                    None => format!(" {t}"),
                }),
                (Decoder::Strip { content, start, stop }, Stage::Text(t)) if !fused => Stage::Text(strip_chars(&t, *content, *start, *stop)),
                (_, c) => c,
            };
        }
        match cur {
            Stage::Text(t) => t.into_bytes(),
            Stage::Bytes(b) => b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::pretok::byte_char;
    use super::*;
    use serde_json::json;

    fn tok(doc: serde_json::Value) -> Tokenizer {
        Tokenizer::from_json_str(&doc.to_string(), None, None).unwrap_or_else(|e| panic!("document refused: {e}"))
    }

    /// The Llama 2 shape: Metaspace, byte fallback, and a decoder `Replace`, `ByteFallback`, `Fuse`, `Strip`.
    fn llama_like() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, t) in ["<unk>", "<s>", "</s>", "<0xC3>", "<0xA9>", "a", "\u{2581}", "\u{2581}a"].iter().enumerate() {
            vocab.insert(t.to_string(), json!(i));
        }
        tok(json!({
            "added_tokens": [{"id": 1, "content": "<s>", "special": true}, {"id": 2, "content": "</s>", "special": true}],
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false},
            "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                               "pair": [], "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}},
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
            "model": {"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "vocab": vocab, "merges": [["\u{2581}", "a"]]}
        }))
    }

    #[test]
    fn streaming_bytes_of_a_byte_fallback_tokenizer() {
        let t = llama_like();
        assert_eq!(t.piece_bytes(3), vec![0xC3]);
        assert_eq!(t.piece_bytes(4), vec![0xA9]);
        assert_eq!(t.piece_bytes(7), b" a".to_vec(), "the marker is a space; the Strip behind the Fuse is not a per-token rule");
        assert_eq!(t.piece_bytes(5), b"a".to_vec());
        assert!(t.piece_bytes(1).is_empty(), "a special token writes nothing");
        assert!(t.piece_bytes(999).is_empty(), "an id without a token writes nothing");
        assert!(t.strips_first_space(), "the Strip behind the Fuse cuts the first space of the answer");
        // the pieces together, minus the first space, are what the library's decoder gives
        let ids = [7u32, 3, 4];
        let all: Vec<u8> = ids.iter().flat_map(|i| t.piece_bytes(*i)).collect();
        assert_eq!(String::from_utf8(all).unwrap().strip_prefix(' ').unwrap(), t.decode(&ids, true).unwrap());
        assert!(t.post_adds_special());
    }

    #[test]
    fn streaming_bytes_of_a_byte_level_tokenizer() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("a".into(), json!(0));
        vocab.insert("\u{120}w".into(), json!(1));
        vocab.insert(byte_char(0xC3).to_string(), json!(2));
        vocab.insert(byte_char(0x0A).to_string(), json!(3));
        let t = tok(json!({
            "added_tokens": [{"id": 4, "content": "<think>", "special": false, "normalized": false}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        }));
        assert_eq!(t.piece_bytes(1), b" w".to_vec());
        assert_eq!(t.piece_bytes(2), vec![0xC3], "half of a character stays a raw byte for the caller to rebuild");
        assert_eq!(t.piece_bytes(3), b"\n".to_vec());
        assert_eq!(t.piece_bytes(4), b"<think>".to_vec(), "an added token that is not special is text");
        assert!(!t.strips_first_space());
        assert!(!t.post_adds_special());
        assert_eq!(t.id_bound(), 5);
    }

    #[test]
    fn streaming_bytes_of_a_wordpiece_tokenizer_and_the_id_bound() {
        let t = tok(json!({
            "added_tokens": [{"id": 0, "content": "[UNK]", "special": true}],
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                      "vocab": {"[UNK]": 0, "un": 1, "##aff": 4}}
        }));
        assert_eq!(t.piece_bytes(1), b" un".to_vec());
        assert_eq!(t.piece_bytes(4), b"aff".to_vec(), "the continuation prefix is dropped");
        assert!(t.piece_bytes(2).is_empty(), "a hole");
        assert!(t.strips_first_space());
        assert_eq!(t.id_bound(), 5, "ids 2 and 3 are holes inside the bound");
        assert_eq!(t.added_tokens(), vec![("[UNK]".to_string(), 0, true)]);
        assert!(t.is_added_id(0) && !t.is_added_id(1));
    }

    #[test]
    fn marking_an_added_token_special_takes_it_out_of_typed_text() {
        let doc = json!({
            "added_tokens": [{"id": 3, "content": "<think>", "special": false, "normalized": false}],
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"a": 0, "b": 1, "<unk>": 2}, "merges": []}
        });
        let mut t = tok(doc);
        assert_eq!(t.encode("a<think>b", false, false).unwrap(), vec![0, 3, 1], "before: found in typed text");
        t.mark_special(&[3, 77]);
        assert!(t.is_special_id(3));
        assert!(!t.encode("a<think>b", false, false).unwrap().contains(&3), "after: typed text never becomes the token");
        assert_eq!(t.encode("a<think>b", false, true).unwrap(), vec![0, 3, 1], "the template's own text still can");
    }
}
