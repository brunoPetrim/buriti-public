//! Tests of the fill-in-the-middle markers (a73): the ids a GGUF names in its metadata and the spellings of the other model families, as
//! llama.cpp b13683 finds them (`llama-vocab.cpp`). Pure functions only; the prompt of a real file of each family against `/infill` of
//! llama-server is a separate run. Plants: `BURITI_PLANT_A73_FIM` 1..4.

use super::{fim_meta_ids, fim_triple, split_markers, Seg, CODE_MARKERS, FIM_TRIPLES};
use std::collections::HashMap;

fn vocab(tokens: &[&str]) -> HashMap<String, u32> {
    tokens.iter().enumerate().map(|(i, t)| (t.to_string(), 100 + i as u32)).collect()
}

fn meta(pairs: &[(&str, u32)]) -> impl Fn(&str) -> Option<u32> {
    let m: HashMap<String, u32> = pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    move |k: &str| m.get(k).copied()
}

#[test]
fn a73_fim_every_family_is_found_by_its_three_markers() {
    for (p, s, m) in FIM_TRIPLES {
        // the vocabulary lists them in another order than (prefix, suffix, middle): the ids must follow the names
        let v = vocab(&["x", m, "y", p, s]);
        assert_eq!(fim_triple(None, |t| v.get(t).copied()), Some((103, 104, 101)), "{p}");
        // two of three are not enough
        for missing in [p, s, m] {
            let v2: HashMap<String, u32> = v.iter().filter(|(k, _)| k.as_str() != missing).map(|(k, i)| (k.clone(), *i)).collect();
            assert_eq!(fim_triple(None, |t| v2.get(t).copied()), None, "{p} without {missing}");
        }
    }
    assert_eq!(fim_triple(None, |_| None), None);
    // the nine families are nine different spellings
    let all: std::collections::HashSet<&str> = FIM_TRIPLES.iter().flat_map(|(p, s, m)| [*p, *s, *m]).collect();
    assert_eq!(all.len(), 27);
}

#[test]
fn a73_fim_markers_of_two_families_are_never_mixed() {
    // prefix of one family, suffix and middle of another: no family is complete
    let v = vocab(&["<|fim_prefix|>", "<fim_suffix>", "<fim_middle>"]);
    assert_eq!(fim_triple(None, |t| v.get(t).copied()), None);
}

#[test]
fn a73_fim_the_ids_of_the_file_win_over_the_text() {
    let v = vocab(&["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]);
    assert_eq!(fim_triple(Some((7, 9, 8)), |t| v.get(t).copied()), Some((7, 9, 8)));
    assert_eq!(fim_triple(Some((7, 9, 8)), |_| None), Some((7, 9, 8)));
}

#[test]
fn a73_fim_metadata_ids_new_keys_old_keys_and_refusals() {
    let new = meta(&[("tokenizer.ggml.fim_pre_token_id", 11), ("tokenizer.ggml.fim_suf_token_id", 13), ("tokenizer.ggml.fim_mid_token_id", 12)]);
    assert_eq!(fim_meta_ids(&new, 20), Some((11, 13, 12)));
    let old = meta(&[("tokenizer.ggml.prefix_token_id", 1), ("tokenizer.ggml.suffix_token_id", 3), ("tokenizer.ggml.middle_token_id", 2)]);
    assert_eq!(fim_meta_ids(&old, 20), Some((1, 3, 2)));
    // a new key wins over the old one of the same marker; the others still come from the old keys
    let both = meta(&[("tokenizer.ggml.fim_pre_token_id", 5), ("tokenizer.ggml.prefix_token_id", 1), ("tokenizer.ggml.suffix_token_id", 3), ("tokenizer.ggml.middle_token_id", 2)]);
    assert_eq!(fim_meta_ids(&both, 20), Some((5, 3, 2)));
    // two of three: nothing
    let two = meta(&[("tokenizer.ggml.fim_pre_token_id", 11), ("tokenizer.ggml.fim_suf_token_id", 13)]);
    assert_eq!(fim_meta_ids(&two, 20), None);
    // an id outside the vocabulary, or the same id twice: nothing (a malformed file never gives a prompt with a token that does not exist)
    assert_eq!(fim_meta_ids(&new, 13), None);
    assert_eq!(fim_meta_ids(&new, 14), Some((11, 13, 12)));
    let twice = meta(&[("tokenizer.ggml.fim_pre_token_id", 11), ("tokenizer.ggml.fim_suf_token_id", 11), ("tokenizer.ggml.fim_mid_token_id", 12)]);
    assert_eq!(fim_meta_ids(&twice, 20), None);
    assert_eq!(fim_meta_ids(meta(&[]), 20), None);
}

/// The markers read out of a completion text: every prefix, suffix and middle of an unambiguous family is one, and the generic spellings
/// (`<PRE>`, `<|prefix|>`), which can be ordinary code, are not.
#[test]
fn a73_fim_code_markers_cover_the_unambiguous_families_only() {
    let generic = ["<PRE>", "<SUF>", "<MID>", "▁<PRE>", "▁<SUF>", "▁<MID>", "<|prefix|>", "<|suffix|>", "<|middle|>"];
    for g in generic {
        assert!(!CODE_MARKERS.contains(&g), "{g} can be ordinary text");
    }
    for (p, s, m) in FIM_TRIPLES {
        if generic.contains(&p) || p.starts_with("<|plamo") {
            continue;
        }
        for t in [p, s, m] {
            assert!(CODE_MARKERS.contains(&t), "{t}");
        }
    }
    let unique: std::collections::HashSet<&str> = CODE_MARKERS.iter().copied().collect();
    assert_eq!(unique.len(), CODE_MARKERS.len());
    // an HTML tag stays text for a vocabulary that has `<PRE>` as a token; a DeepSeek marker in the same text becomes its token
    let marks: Vec<(&str, u32)> = vec![("<｜fim▁hole｜>", 9)];
    let segs = split_markers("<PRE>a</PRE><｜fim▁hole｜>b", &marks);
    assert_eq!(segs.len(), 3);
    assert!(matches!(&segs[0], Seg::Text(t) if t == "<PRE>a</PRE>"));
    assert!(matches!(&segs[1], Seg::Special(9)));
    assert!(matches!(&segs[2], Seg::Text(t) if t == "b"));
}
