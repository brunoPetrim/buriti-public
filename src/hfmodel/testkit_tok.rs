//! Tokenizer fixtures (owner: T4; T3 reuses `toy_tokenizer_json`, see docs/MLX-CONTRACTS.md).

use serde_json::{json, Value};

use super::tokenizer::{REGEX_LLAMA3, REGEX_QWEN2};

/// The GPT-2 `bytes_to_unicode` table: the visible character that stands for byte `b` in a byte-level BPE vocabulary
/// (written here independently of the engine's own table).
pub fn byte_char(b: u8) -> char {
    let keep = |x: u32| (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x);
    let b = b as u32;
    if keep(b) {
        return char::from_u32(b).unwrap_or('?');
    }
    // the non-printable bytes, in increasing order, take 256, 257, ...
    let rank = (0..b).filter(|x| !keep(*x)).count() as u32;
    char::from_u32(256 + rank).unwrap_or('?')
}

/// The byte-level token text of `s` (each byte through `byte_char`).
pub fn bytes_text(s: &str) -> String {
    s.bytes().map(byte_char).collect()
}

/// Options of `toy_tokenizer_json_with`.
#[derive(Clone, Copy)]
pub struct ToyOpts {
    /// merges as `["a","b"]` pairs (tokenizers >= 0.20) instead of `"a b"` strings
    pub merge_pairs: bool,
    /// the Llama 3 regex (`\p{N}{1,3}`) instead of the Qwen2 one
    pub llama_regex: bool,
    /// a Llama-style post-processor (`TemplateProcessing` with a BOS special token) instead of a plain `ByteLevel`
    pub bos_template: bool,
    /// the Qwen-style `NFC` normalizer (else `null`)
    pub nfc: bool,
}

impl Default for ToyOpts {
    fn default() -> Self {
        ToyOpts { merge_pairs: false, llama_regex: false, bos_template: false, nfc: true }
    }
}

/// The `i`-th toy merge: `(left, right)` in byte-level spelling. For `i < 676` it joins two lowercase letters; later merges
/// extend an earlier merged token by `a`. All results are distinct and both halves exist when the merge is applied.
fn toy_merge(i: usize) -> (String, String) {
    if i < 26 * 26 {
        let l = (b'a' + (i % 26) as u8) as char;
        let r = (b'a' + (i / 26) as u8) as char;
        (l.to_string(), r.to_string())
    } else {
        let (l, r) = toy_merge(i - 26 * 26);
        (format!("{l}{r}"), "a".to_string())
    }
}

/// A toy byte-level BPE `tokenizer.json` (the 256 GPT-2 byte tokens, `n_merges` merges written as `"a b"` strings, the given
/// added tokens `(content, special)`, the Qwen2 pre-tokenizer regex, NFC normalizer, ByteLevel decoder).
///
/// Ids: bytes `0..256`, merged tokens `256..256+n_merges`, then the added tokens in order (NOT repeated in `vocab`, like
/// Qwen's). So the natural `vocab_size` is `256 + n_merges + added.len()`.
pub fn toy_tokenizer_json(n_merges: usize, added: &[(&str, bool)]) -> String {
    toy_tokenizer_json_with(n_merges, added, ToyOpts::default())
}

pub fn toy_tokenizer_json_with(n_merges: usize, added: &[(&str, bool)], o: ToyOpts) -> String {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_char(b).to_string(), json!(b as u64));
    }
    let mut merges: Vec<Value> = Vec::new();
    for i in 0..n_merges {
        let (l, r) = toy_merge(i);
        vocab.insert(format!("{l}{r}"), json!((256 + i) as u64));
        merges.push(if o.merge_pairs { json!([l, r]) } else { json!(format!("{l} {r}")) });
    }
    let added_tokens: Vec<Value> = added
        .iter()
        .enumerate()
        .map(|(k, (c, s))| json!({"id": 256 + n_merges + k, "content": c, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": s}))
        .collect();
    let regex = if o.llama_regex { REGEX_LLAMA3 } else { REGEX_QWEN2 };
    let post = if o.bos_template {
        json!({"type": "Sequence", "processors": [
            {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
            {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
             "pair": [], "special_tokens": {}}
        ]})
    } else {
        json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false})
    };
    let doc = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added_tokens,
        "normalizer": if o.nfc { json!({"type": "NFC"}) } else { Value::Null },
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]},
        "post_processor": post,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges}
    });
    doc.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_matches_gpt2() {
        assert_eq!(byte_char(b' '), '\u{120}'); // "Ġ"
        assert_eq!(byte_char(b'\n'), '\u{10a}'); // "Ċ"
        assert_eq!(byte_char(b'a'), 'a');
        assert_eq!(byte_char(0), '\u{100}');
        assert_eq!(byte_char(127), '\u{121}');
        assert_eq!(byte_char(173), '\u{143}'); // the soft hyphen is the last remapped byte
    }

    #[test]
    fn toy_merges_are_distinct_and_in_vocab() {
        let j: Value = serde_json::from_str(&toy_tokenizer_json(800, &[])).unwrap();
        let vocab = j["model"]["vocab"].as_object().unwrap();
        assert_eq!(vocab.len(), 256 + 800, "every merged token is a new vocab entry");
        let merges = j["model"]["merges"].as_array().unwrap();
        for m in merges {
            let s = m.as_str().unwrap();
            let (l, r) = s.split_once(' ').unwrap();
            assert!(vocab.contains_key(l) && vocab.contains_key(r), "{s}: both halves exist");
        }
    }
}
