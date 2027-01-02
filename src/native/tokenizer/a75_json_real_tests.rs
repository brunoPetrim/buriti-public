//! Round a75 (ROADMAP item 20, part c): the tokenizer built from a REAL `tokenizer.json` (`hfmodel::tokwire::json_meta` and the engine
//! side `tokenizer/json.rs`) against the tokenizer of the GGUF of the same model, by token ids. Written without a compiler and never
//! run by its author: the first run is the workflow `compare-tokjson` (tools/ci-tokjson.js), on files downloaded as data.
//!
//! ```text
//! BURITI_TEST_TOKJSON_DIR=<folder with tokenizer.json, and tokenizer_config.json / special_tokens_map.json when the model has them>
//! BURITI_TEST_TOKJSON_GGUF=<the GGUF of the same model>
//! [BURITI_TEST_FILE=<a JSON list of more texts>]
//! cargo test --bin buriti native::tokenizer::a75_json_real_tests::a75_tokjson_real_folder_matches_gguf -- --ignored --exact --nocapture
//! ```
//! The GGUF side follows the file: `tokenizer.ggml.model = "bert"` is read by the WordPiece tokenizer of the encoders
//! (`encoder::wordpiece`, ids without `[CLS]`/`[SEP]`), anything else by `Tokenizer::from_gguf` (`encode_plain`). The folder side is
//! always the generic reader, forced (`json_meta`), through `Tokenizer::from_gguf` of a virtual GGUF, as the loader does for a folder
//! the hand-written converter refuses. One line `TOKJSON-RESULT {json}` is printed for the driver; every differing text prints its
//! first difference. The chat prompt is NOT compared here (a difference there may be the generic Jinja path, not the tokenizer).
//!
//! Planted bugs `BURITI_PLANT_A75_TOKJSON` (read once): 1 = a list that is a prefix of the other counts as equal, 2 = the comparison
//! stops at the first text, 3 = the wrapping special tokens are stripped before the STRICT comparison, 4 = every difference counts as the known NFC one. Caught by
//! `a75_tokjson_comparison_has_teeth` (name filter `a75_tokjson`).

use super::*;
use crate::errcode::english;
use crate::hfmodel::tokwire::json_meta;
use crate::native::model::encoder::wordpiece::WordPiece;
use crate::native::gguf::{Gguf, GgufBuilder, Value};

fn a75_tokjson_plant() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A75_TOKJSON").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0))
}

/// The eleven texts of the project's token comparisons (`TOKEN_TEXTS` of tools/ci-compare-run.js, the list `compare-tokens.ps1` sends
/// to `/tokenize`): plain English, contractions, numbers, code, accents, emoji and three scripts, runs of spaces, line breaks, a URL,
/// special-token texts typed by a user, a tab and a no-break space.
const TEXTS: [&str; 11] = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! It's a test: don't, can't, we'll, I'M, THEY'RE.",
    "Numbers: 12345 and 6789012, 3.14159, 1,000,000 and 007.",
    "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\n",
    "Ol\u{e1}, tudo bem? A\u{e7}\u{e3}o, cora\u{e7}\u{e3}o, \u{f1}and\u{fa}, \u{fc}ber, na\u{ef}ve caf\u{e9}.",
    "Emoji \u{1f600}\u{1f389} and \u{4e2d}\u{6587}\u{5b57}\u{7b26} and \u{440}\u{443}\u{441}\u{441}\u{43a}\u{438}\u{439} \u{442}\u{435}\u{43a}\u{441}\u{442} and \u{627}\u{644}\u{639}\u{631}\u{628}\u{64a}\u{629}.",
    "  leading spaces,   multiple    spaces   and trailing   ",
    "line1\nline2\r\n\r\nline4\n\n\n  indented\n",
    "x=1;y=22;z=333;w=4444;url=https://example.com/a?b=1&c=2#d",
    "<|begin_of_text|> <|eot_id|> <|im_end|> <start_of_turn> [INST] not special when typed by a user",
    "tab\tseparated\tvalues\tand \u{a0} nbsp",
];

/// The first place two id lists differ (`None` = equal). A list that is a prefix of the other differs at the length of the shorter one.
fn first_difference(a: &[u32], b: &[u32]) -> Option<usize> {
    let n = a.len().min(b.len());
    if let Some(i) = (0..n).find(|&i| a[i] != b[i]) {
        return Some(i);
    }
    if a.len() != b.len() && a75_tokjson_plant() != 1 {
        return Some(n);
    }
    None
}

/// `ids` without a leading id of `lead` and a trailing id of `tail` (the wrapping special tokens one side may add: BOS, `[CLS]`, `[SEP]`, EOS).
fn unwrapped<'a>(ids: &'a [u32], lead: &[u32], tail: &[u32]) -> &'a [u32] {
    let mut s = ids;
    if let Some(f) = s.first() {
        if lead.contains(f) {
            s = &s[1..];
        }
    }
    if let Some(l) = s.last() {
        if tail.contains(l) {
            s = &s[..s.len() - 1];
        }
    }
    s
}

struct Outcome {
    texts: usize,
    /// texts whose two id lists are equal as they are
    equal: usize,
    /// texts equal once a wrapping special token that only one side added is set aside (always at least `equal`)
    equal_unwrapped: usize,
    /// (text index, first differing position, ids of the folder side, ids of the GGUF side)
    differences: Vec<(usize, usize, Vec<u32>, Vec<u32>)>,
}

/// Every text through both encoders. `lead` and `tail` = the ids that count as wrapping special tokens.
fn compare_all(texts: &[String], json_side: &dyn Fn(&str) -> Vec<u32>, gguf_side: &dyn Fn(&str) -> Vec<u32>, lead: &[u32], tail: &[u32]) -> Outcome {
    let mut o = Outcome { texts: texts.len(), equal: 0, equal_unwrapped: 0, differences: Vec::new() };
    for (i, t) in texts.iter().enumerate() {
        let (a, b) = (json_side(t), gguf_side(t));
        let (ua, ub) = (unwrapped(&a, lead, tail), unwrapped(&b, lead, tail));
        let strict = if a75_tokjson_plant() == 3 { first_difference(ua, ub) } else { first_difference(&a, &b) };
        if first_difference(ua, ub).is_none() {
            o.equal_unwrapped += 1;
        }
        match strict {
            None => o.equal += 1,
            Some(at) => o.differences.push((i, at, a, b)),
        }
        if a75_tokjson_plant() == 2 {
            o.texts = 1;
            break;
        }
    }
    o
}

/// A difference that is only the `NFC` normalizer of the file: llama.cpp (the GGUF side) does not normalize, the Hugging Face
/// pipeline (the folder side) does. True when the text is not in NFC and the GGUF side, given the NORMALIZED text, gives exactly
/// the ids the folder side gave for the text as typed. Reported apart (`KNOWN NFC DIFFERENCE`), never counted as equal.
fn nfc_explains(text: &str, json_ids: &[u32], gguf_side: &dyn Fn(&str) -> Vec<u32>) -> bool {
    if a75_tokjson_plant() == 4 {
        return true;
    }
    let n = crate::hfmodel::tokjson::uni::nfc(text);
    n != text && gguf_side(&n) == json_ids
}

#[test]
fn a75_tokjson_comparison_has_teeth() {
    // the known NFC difference (plant 4): only a text that is not in NFC, and only when the normalized text gives the same ids
    let raw = |t: &str| -> Vec<u32> { t.chars().map(|c| c as u32).collect() };
    assert!(nfc_explains("Cafe\u{301}", &raw("Caf\u{e9}"), &raw));
    assert!(!nfc_explains("Caf\u{e9}", &[1, 2, 3], &raw), "a text already in NFC is a real difference");
    assert!(!nfc_explains("Cafe\u{301}", &[1, 2, 3], &raw), "other ids than the normalized text gives are a real difference");
    let texts: Vec<String> = ["ab", "abc", "x", ""].iter().map(|s| s.to_string()).collect();
    let bytes = |t: &str| t.bytes().map(u32::from).collect::<Vec<u32>>();
    // equal sides
    let o = compare_all(&texts, &bytes, &bytes, &[], &[]);
    assert_eq!((o.texts, o.equal, o.equal_unwrapped, o.differences.len()), (4, 4, 4, 0));
    // one side drops the last id of "abc": a prefix is a difference, at the length of the shorter list (plant 1)
    let short = |t: &str| if t == "abc" { vec![97, 98] } else { t.bytes().map(u32::from).collect() };
    let o = compare_all(&texts, &short, &bytes, &[], &[]);
    assert_eq!((o.equal, o.differences.len()), (3, 1));
    assert_eq!((o.differences[0].0, o.differences[0].1), (1, 2));
    // a difference in the LAST text is still seen (plant 2), with its position
    let last = |t: &str| if t.is_empty() { vec![7] } else { t.bytes().map(u32::from).collect() };
    let o = compare_all(&texts, &bytes, &last, &[], &[]);
    assert_eq!((o.texts, o.equal), (4, 3));
    assert_eq!((o.differences[0].0, o.differences[0].1), (3, 0));
    // one side wraps every text in a BOS (1) and an EOS (2): STRICTLY different (plant 3), equal once unwrapped
    let wrapped = |t: &str| {
        let mut v = vec![1u32];
        v.extend(t.bytes().map(u32::from));
        v.push(2);
        v
    };
    let o = compare_all(&texts, &wrapped, &bytes, &[1], &[2]);
    assert_eq!((o.equal, o.equal_unwrapped, o.differences.len()), (0, 4, 4));
    assert_eq!(o.differences[0].1, 0);
    // the helpers themselves
    assert_eq!(first_difference(&[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(first_difference(&[1, 2, 3], &[1, 9, 3]), Some(1));
    assert_eq!(first_difference(&[], &[5]), Some(0));
    assert_eq!(unwrapped(&[1, 5, 6, 2], &[1], &[2]), &[5, 6]);
    assert_eq!(unwrapped(&[5, 6], &[1], &[2]), &[5, 6]);
    assert_eq!(unwrapped(&[1], &[1], &[1]), &[] as &[u32]);
    // the fixed list is the eleven texts, none empty, and the special-token text is in it
    assert_eq!(TEXTS.len(), 11);
    assert!(TEXTS.iter().all(|t| !t.is_empty()) && TEXTS[9].contains("<|im_end|>") && TEXTS[10].contains('\u{a0}'));
}

/// The id of a metadata key that holds one token id.
fn meta_id(g: &Gguf, key: &str) -> Option<u32> {
    g.meta.get(key).and_then(|v| v.as_u64()).and_then(|v| u32::try_from(v).ok())
}

#[test]
#[ignore]
fn a75_tokjson_real_folder_matches_gguf() {
    let (Some(dir), Some(gg)) = (std::env::var_os("BURITI_TEST_TOKJSON_DIR"), std::env::var_os("BURITI_TEST_TOKJSON_GGUF")) else {
        println!("TOKJSON-SKIPPED set BURITI_TEST_TOKJSON_DIR and BURITI_TEST_TOKJSON_GGUF");
        return;
    };
    let g = Gguf::open(std::path::Path::new(&gg)).unwrap_or_else(|e| panic!("the GGUF could not be opened: {}", english(&e)));
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("llama").to_string();
    let gguf_kind = g.meta.get("tokenizer.ggml.model").and_then(|v| v.as_str()).unwrap_or("").to_string();

    // the folder side: the generic reader, forced, through the engine tokenizer
    let meta = json_meta(std::path::Path::new(&dir), 0).unwrap_or_else(|e| panic!("tokenizer.json was refused: {}", english(&e)));
    let mut b = GgufBuilder::with_capacity(0);
    b.set("general.architecture", Value::S(arch.clone()));
    for (k, v) in meta {
        b.set(&k, v);
    }
    let ours = Tokenizer::from_gguf(&b.finish()).unwrap_or_else(|e| panic!("the engine refused the folder tokenizer: {}", english(&e)));
    assert!(ours.uses_tokjson(), "the folder side is not the tokenizer.json reader");

    let mut texts: Vec<String> = TEXTS.iter().map(|s| s.to_string()).collect();
    if let Some(f) = std::env::var_os("BURITI_TEST_FILE") {
        let more: Vec<String> = serde_json::from_str(&std::fs::read_to_string(&f).expect("BURITI_TEST_FILE is unreadable")).expect("BURITI_TEST_FILE is not a JSON list of texts");
        texts.extend(more);
    }

    // the wrapping special tokens the GGUF names (a side that adds one is reported apart from a real difference)
    let lead: Vec<u32> = ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.cls_token_id"].iter().filter_map(|k| meta_id(&g, k)).collect();
    let tail: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.seperator_token_id"].iter().filter_map(|k| meta_id(&g, k)).collect();

    let json_side = |t: &str| ours.encode_plain(t);
    // `known` = the texts whose only difference is the NFC normalizer of the file (never for WordPiece: both sides normalize there)
    let (o, known): (Outcome, Vec<usize>) = if gguf_kind == "bert" {
        let wp = WordPiece::from_gguf(&g).unwrap_or_else(|e| panic!("the WordPiece tokenizer of the GGUF could not be built: {}", english(&e)));
        (compare_all(&texts, &json_side, &|t: &str| wp.encode(t), &lead, &tail), Vec::new())
    } else {
        let theirs = Tokenizer::from_gguf(&g).unwrap_or_else(|e| panic!("the tokenizer of the GGUF could not be built: {}", english(&e)));
        assert!(!theirs.uses_tokjson());
        let gguf_side = |t: &str| theirs.encode_plain(t);
        let o = compare_all(&texts, &json_side, &gguf_side, &lead, &tail);
        let known = o.differences.iter().filter(|d| nfc_explains(&texts[d.0], &d.2, &gguf_side)).map(|d| d.0).collect();
        (o, known)
    };
    for i in &known {
        println!("KNOWN NFC DIFFERENCE text {i}: the file normalizes to NFC, llama.cpp does not; the GGUF side gives the same ids for the normalized text");
    }

    for (i, at, a, c) in &o.differences {
        let show = |v: &[u32]| {
            let from = at.saturating_sub(3);
            let to = (at + 6).min(v.len());
            format!("{} ids, around the difference [{}..{}]: {:?}", v.len(), from, to, &v[from.min(v.len())..to])
        };
        println!("IDS DIFFER text {i} at position {at}: {:?}\n  tokenizer.json: {}\n  gguf:           {}", texts[*i].chars().take(60).collect::<String>(), show(a), show(c));
    }
    let first: Vec<serde_json::Value> = o.differences.iter().take(12).map(|(i, at, a, c)| serde_json::json!({ "text": i, "at": at, "json_len": a.len(), "gguf_len": c.len() })).collect();
    println!(
        "TOKJSON-RESULT {}",
        serde_json::json!({ "arch": arch, "gguf_tokenizer": gguf_kind, "texts": o.texts, "equal": o.equal, "equal_unwrapped": o.equal_unwrapped, "different": o.differences.len(), "known_nfc": known.len(), "first": first })
    );
    assert_eq!(o.texts, texts.len());
    let real = o.differences.len() - known.len();
    assert!(real == 0, "{real} of {} texts give other ids from tokenizer.json than from the GGUF ({} are equal apart from a wrapping special token, {} more are the known NFC difference)", o.texts, o.equal_unwrapped - o.equal, known.len());
}
