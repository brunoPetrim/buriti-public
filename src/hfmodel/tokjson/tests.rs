//! Tests of the generic tokenizer.json reader. Every document is built here, small and synthetic, and every expected id was worked
//! out by hand (the comments show the working). Planted bugs: `BURITI_PLANT_A33_TOKJSON=1..11` (list in `mod.rs`), each caught.

use super::normalizer::Normalizer;
use super::precompiled::{base64_decode, Precompiled};
use super::pretok::{byte_char, char_byte, Behavior, PreTok, Split};
use super::regex::Regex;
use super::*;
use crate::errcode::parse;
use serde_json::json;

fn code_of(e: &str) -> String {
    parse(e).map(|(c, _, _)| c).unwrap_or_else(|| format!("(not coded) {e}"))
}

fn tok(doc: Json) -> Tokenizer {
    Tokenizer::from_json_str(&doc.to_string(), None, None).unwrap_or_else(|e| panic!("document refused: {e}"))
}

fn err_of(doc: Json) -> String {
    match Tokenizer::from_json_str(&doc.to_string(), None, None) {
        Ok(_) => panic!("the document was accepted"),
        Err(e) => e,
    }
}

fn pieces_of(pat: &str, text: &str) -> Vec<String> {
    let re = Regex::new(pat).unwrap_or_else(|e| panic!("{pat}: {e}"));
    let chars: Vec<char> = text.chars().collect();
    re.find_all(&chars).unwrap().into_iter().map(|(a, b)| chars[a..b].iter().collect()).collect()
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// Unicode: categories and normalization forms (expected values from node's own `normalize`, see tools/gen-tokjson-tables.js)
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn normalization_forms_match_the_standard() {
    assert_eq!(uni::nfc("e\u{301}"), "\u{e9}");
    assert_eq!(uni::nfd("\u{e9}"), "e\u{301}");
    assert_eq!(uni::nfc("\u{212b}"), "\u{c5}", "a singleton maps to its canonical equivalent");
    assert_eq!(uni::nfd("\u{c5}"), "A\u{30a}");
    assert_eq!(uni::nfkc("\u{fb01}"), "fi");
    assert_eq!(uni::nfkc("\u{ff21}\u{ff22}"), "AB");
    assert_eq!(uni::nfkd("\u{2460}"), "1");
    assert_eq!(uni::nfkc("\u{1e9b}\u{323}"), "\u{1e69}");
    assert_eq!(uni::nfc("\u{1e9b}\u{323}"), "\u{1e9b}\u{323}");
    assert_eq!(uni::nfd("\u{1e9b}\u{323}"), "\u{17f}\u{323}\u{307}");
    // Hangul is computed, not tabulated
    assert_eq!(uni::nfd("\u{ac01}"), "\u{1100}\u{1161}\u{11a8}");
    assert_eq!(uni::nfc("\u{1100}\u{1161}\u{11a8}"), "\u{ac01}");
    // canonical ordering: the marks are sorted by combining class
    assert_eq!(uni::nfd("a\u{301}\u{323}"), "a\u{323}\u{301}");
    assert_eq!(uni::nfc("a\u{301}\u{323}"), "\u{1ea1}\u{301}");
    // ASCII and the empty string are fixed points
    for f in [uni::nfc, uni::nfd, uni::nfkc, uni::nfkd] {
        assert_eq!(f(""), "");
        assert_eq!(f("plain ASCII 123"), "plain ASCII 123");
    }
}

#[test]
fn composition_is_blocked_by_a_mark_of_the_same_class() {
    // U+0316 and U+0323 both have class 220: after U+0316, U+0323 is blocked from the starter, so nothing composes
    assert_eq!(uni::nfc("a\u{316}\u{323}"), "a\u{316}\u{323}");
}

#[test]
fn categories() {
    let set = |n: &str| uni::CatSet::parse(n).unwrap_or_else(|| panic!("{n}"));
    assert!(set("L").contains('\u{e9}') && set("L").contains('\u{65e5}') && !set("L").contains('1'));
    assert!(set("Lu").contains('A') && !set("Lu").contains('a') && set("Ll").contains('a'));
    assert!(set("N").contains('\u{663}') && set("Nd").contains('7') && !set("Nd").contains('\u{b2}') && set("No").contains('\u{b2}'));
    assert!(set("P").contains('!') && !set("P").contains('$') && set("Sc").contains('$'));
    assert!(uni::is_punct_hf('$') && uni::is_punct_hf('~') && !uni::is_punct_cat('~'), "the tokenizers crate counts ASCII symbols as punctuation");
    assert!(set("Mn").contains('\u{301}') && set("M").contains('\u{301}') && !set("Mn").contains('a'));
    assert!(set("Zs").contains(' ') && set("Cc").contains('\u{7}') && set("Cf").contains('\u{200b}'));
    assert!(uni::CatSet::parse("lowercase_letter").is_some(), "long names, any case");
    assert!(uni::CatSet::parse("Han").is_none(), "scripts are not general categories");
    assert!(uni::is_word('_') && uni::is_word('\u{301}') && !uni::is_word('-'));
    assert!(!tables::UNICODE_VERSION.is_empty());
}

// ---------------------------------------------------------------------------------------------------------------------
// the regular expression engine
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn regex_basics() {
    assert_eq!(pieces_of(r"\p{L}+", "ab1cd"), strs(&["ab", "cd"]));
    assert_eq!(pieces_of(r"\d{2,3}", "12345"), strs(&["123", "45"]));
    assert_eq!(pieces_of(r"a|ab", "ab"), strs(&["a"]), "the first alternative that lets the match succeed wins");
    assert_eq!(pieces_of(r"a+?", "aaa"), strs(&["a", "a", "a"]), "lazy");
    assert_eq!(pieces_of(r"[a-c]+", "abxcab"), strs(&["ab", "cab"]));
    assert_eq!(pieces_of(r"[^a-c\s]+", "abxy c-z"), strs(&["xy", "-z"]));
    assert_eq!(pieces_of(r"(?i:'s)", "it'S its 's"), strs(&["'S", "'s"]));
    assert_eq!(pieces_of(r"(?i)hello", "HeLLo hello"), strs(&["HeLLo", "hello"]));
    assert_eq!(pieces_of(r"\s+(?!\S)", "a   b"), strs(&["  "]), "lookahead: all but the last space");
    assert_eq!(pieces_of(r"(?=a)\w", "ba"), strs(&["a"]));
    assert_eq!(pieces_of(r"\bcat\b", "cat concat cat."), strs(&["cat", "cat"]));
    assert_eq!(pieces_of(r"^\w+", "ab\ncd"), strs(&["ab", "cd"]), "line anchors, as Oniguruma");
    assert_eq!(pieces_of(r"x{,2}y", "xxxy"), strs(&["xxy"]));
    assert_eq!(pieces_of(r"a{", "a{"), strs(&["a{"]), "a brace that is no quantifier is a literal");
    assert_eq!(pieces_of(r"\x41\u0042\x{43}", "ABC"), strs(&["ABC"]));
    assert_eq!(pieces_of(r"[\p{Lu}\d]+", "aB3cD"), strs(&["B3", "D"]));
    assert_eq!(pieces_of(r"(?:ab)+", "ababab ab"), strs(&["ababab", "ab"]));
    assert_eq!(pieces_of(r"(a|b)*c", "abac"), strs(&["abac"]));
    assert_eq!(pieces_of(r"\P{L}+", "ab12cd"), strs(&["12"]));
    assert_eq!(pieces_of(r"\p{^L}+", "ab12cd"), strs(&["12"]));
    assert_eq!(pieces_of(r".+", "ab\ncd"), strs(&["ab", "cd"]), "the dot does not match a newline");
    assert_eq!(pieces_of(r"(?m:.+)", "ab\ncd"), strs(&["ab\ncd"]), "Ruby's m flag: the dot matches a newline");
}

#[test]
fn regex_gpt2_and_qwen_patterns() {
    // GPT-2: "Hello" " world" "'s" " 123" "!!"
    assert_eq!(pieces_of(pretok::GPT2_REGEX, "Hello world's 123!!"), strs(&["Hello", " world", "'s", " 123", "!!"]));
    // Qwen2: digits one by one; "," alone; " world"; "!"; then a space that is followed by a digit stays alone
    assert_eq!(pieces_of(super::super::tokenizer::REGEX_QWEN2, "Hello, world! 12"), strs(&["Hello", ",", " world", "!", " ", "1", "2"]));
    // Llama 3: digits in groups of up to three
    assert_eq!(pieces_of(super::super::tokenizer::REGEX_LLAMA3, "a 12345"), strs(&["a", " ", "123", "45"]));
    // a run of newlines then text
    assert_eq!(pieces_of(super::super::tokenizer::REGEX_QWEN2, "a\n\nb"), strs(&["a", "\n\n", "b"]));
}

#[test]
fn regex_refusals_and_limits() {
    for bad in [r"(?<=a)b", r"a++", r"\1", r"[[:alpha:]]", r"\p{Han}", r"(abc", r"abc)", r"[a-", r"*a", r"[b-a]", r"\p{L", r"(?<n>a)", r"[a&&b]"] {
        assert!(Regex::new(bad).is_err(), "{bad} must be refused");
    }
    // catastrophic backtracking is cut by the step budget instead of hanging
    let re = Regex::new(r"(?:a|a)+b").unwrap();
    let text: Vec<char> = "a".repeat(60).chars().collect();
    let e = re.find_at(&text, 0).unwrap_err();
    assert!(e.contains("too expensive"), "{e}");
    // the budget is for the text, not for each match: here each match costs some 2^17 steps, so one passes and 400 are too many
    let slow = Regex::new(r"(?:a|a)+b|a{16}c").unwrap();
    let block = format!("{}c", "a".repeat(16));
    let one: Vec<char> = block.chars().collect();
    assert_eq!(slow.find_all(&one).unwrap(), vec![(0, 17)]);
    let many: Vec<char> = block.repeat(400).chars().collect();
    assert!(slow.find_all(&many).is_err(), "a slow expression must be cut on the whole text");
    // a very long run does not recurse
    let long: Vec<char> = "a".repeat(300_000).chars().collect();
    assert_eq!(Regex::new(r"\p{L}+").unwrap().find_all(&long).unwrap(), vec![(0, 300_000)]);
    assert_eq!(Regex::new(r"\s+(?!\S)").unwrap().find_all(&"x".repeat(1000).chars().collect::<Vec<_>>()).unwrap(), vec![]);
}

// ---------------------------------------------------------------------------------------------------------------------
// pre-tokenizers
// ---------------------------------------------------------------------------------------------------------------------

fn pre(doc: Json, text: &str) -> Vec<String> {
    let p = PreTok::from_json(&doc).unwrap_or_else(|e| panic!("{e}"));
    p.apply(vec![Split { text: text.to_string(), token: None }]).unwrap().into_iter().map(|s| s.text).collect()
}

#[test]
fn split_behaviors_follow_the_library() {
    let split = |b: &str, invert: bool| json!({"type": "Split", "pattern": {"String": "-"}, "behavior": b, "invert": invert});
    let t = "the-final--countdown";
    assert_eq!(pre(split("Removed", false), t), strs(&["the", "final", "countdown"]));
    assert_eq!(pre(split("Isolated", false), t), strs(&["the", "-", "final", "-", "-", "countdown"]));
    assert_eq!(pre(split("MergedWithPrevious", false), t), strs(&["the-", "final-", "-", "countdown"]));
    assert_eq!(pre(split("MergedWithNext", false), t), strs(&["the", "-final", "-", "-countdown"]));
    assert_eq!(pre(split("Contiguous", false), t), strs(&["the", "-", "final", "--", "countdown"]));
    // invert + Removed keeps the matches only
    let words = json!({"type": "Split", "pattern": {"Regex": r"\w+"}, "behavior": "Removed", "invert": true});
    assert_eq!(pre(words, "ab, cd!"), strs(&["ab", "cd"]));
}

#[test]
fn simple_pre_tokenizers() {
    assert_eq!(pre(json!({"type": "Digits", "individual_digits": true}), "a12b"), strs(&["a", "1", "2", "b"]));
    assert_eq!(pre(json!({"type": "Digits", "individual_digits": false}), "a12b"), strs(&["a", "12", "b"]));
    assert_eq!(pre(json!({"type": "Punctuation"}), "a,b.c"), strs(&["a", ",", "b", ".", "c"]));
    assert_eq!(pre(json!({"type": "Punctuation"}), "$x"), strs(&["$", "x"]));
    assert_eq!(pre(json!({"type": "WhitespaceSplit"}), "a  b\tc"), strs(&["a", "b", "c"]));
    assert_eq!(pre(json!({"type": "CharDelimiterSplit", "delimiter": "_"}), "a_b__c"), strs(&["a", "b", "c"]));
    assert_eq!(pre(json!({"type": "Whitespace"}), "Hello, world!!"), strs(&["Hello", ",", "world", "!!"]));
    assert_eq!(pre(json!({"type": "BertPreTokenizer"}), "a,b c"), strs(&["a", ",", "b", "c"]));
    // Sequence: whitespace first, then digits one by one
    let seq = json!({"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, {"type": "Digits", "individual_digits": true}]});
    assert_eq!(pre(seq, "ab 12"), strs(&["ab", "1", "2"]));
}

#[test]
fn byte_level_pre_tokenizer_and_its_table() {
    assert_eq!(byte_char(b' '), '\u{120}');
    assert_eq!(byte_char(b'\n'), '\u{10a}');
    assert_eq!(byte_char(173), '\u{143}');
    assert_eq!(char_byte('\u{120}'), Some(b' '));
    for b in 0..=255u8 {
        assert_eq!(char_byte(byte_char(b)), Some(b));
    }
    let bl = |prefix: bool, regex: bool| json!({"type": "ByteLevel", "add_prefix_space": prefix, "use_regex": regex});
    assert_eq!(pre(bl(true, false), "hi there"), strs(&["\u{120}hi\u{120}there"]));
    assert_eq!(pre(bl(false, true), "hi there"), strs(&["hi", "\u{120}there"]));
    assert_eq!(pre(bl(true, true), " hi"), strs(&["\u{120}hi"]), "no second prefix space");
    assert_eq!(pre(bl(false, false), "\u{e9}"), strs(&["\u{c3}\u{a9}"]), "the two UTF-8 bytes of e-acute, each as its visible character");
}

#[test]
fn metaspace_pre_tokenizer_and_the_first_scheme() {
    let ms = |scheme: &str, split: bool| json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": scheme, "split": split});
    assert_eq!(pre(ms("always", true), "hello world"), strs(&["\u{2581}hello", "\u{2581}world"]));
    assert_eq!(pre(ms("always", false), "hello world"), strs(&["\u{2581}hello\u{2581}world"]));
    assert_eq!(pre(ms("never", true), "hello world"), strs(&["hello", "\u{2581}world"]));
    // legacy flag
    assert_eq!(pre(json!({"type": "Metaspace", "add_prefix_space": false}), "a b"), strs(&["a", "\u{2581}b"]));
    // `first`: only the piece at position 0 of the whole list gets the marker; the piece after an added token does not
    let p = PreTok::from_json(&ms("first", true)).unwrap();
    let out = p.apply(vec![Split { text: "<s>".into(), token: Some(1) }, Split { text: "hello".into(), token: None }]).unwrap();
    assert_eq!(out, vec![Split { text: "<s>".into(), token: Some(1) }, Split { text: "hello".into(), token: None }]);
    let out = p.apply(vec![Split { text: "hello".into(), token: None }, Split { text: "world".into(), token: None }]).unwrap();
    assert_eq!(out.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(), vec!["\u{2581}hello", "world"]);
}

#[test]
fn unsupported_pre_tokenizers_are_coded() {
    for doc in [
        json!({"type": "UnicodeScripts"}),
        json!({"type": "Nope"}),
        json!({"type": "Split", "pattern": {"Regex": "(?<=a)b"}, "behavior": "Isolated", "invert": false}),
        json!({"type": "Split", "pattern": {"Regex": r"\p{Han}+"}, "behavior": "Isolated", "invert": false}),
        json!({"type": "Split", "pattern": {"String": ""}, "behavior": "Isolated", "invert": false}),
        json!({"type": "Split", "pattern": {"Regex": "a"}, "behavior": "Sideways", "invert": false}),
        json!({"type": "Metaspace", "replacement": "ab"}),
        json!({"type": "Sequence"}),
    ] {
        let e = PreTok::from_json(&doc).unwrap_err();
        assert_eq!(code_of(&e), "err_hf_tokjson", "{doc}: {e}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// normalizers
// ---------------------------------------------------------------------------------------------------------------------

fn norm(doc: Json, text: &str) -> String {
    Normalizer::from_json(&doc).unwrap_or_else(|e| panic!("{e}")).apply(text).unwrap()
}

#[test]
fn each_normalizer() {
    assert_eq!(norm(json!({"type": "NFC"}), "e\u{301}"), "\u{e9}");
    assert_eq!(norm(json!({"type": "NFD"}), "\u{e9}"), "e\u{301}");
    assert_eq!(norm(json!({"type": "NFKC"}), "\u{fb01}"), "fi");
    assert_eq!(norm(json!({"type": "NFKD"}), "\u{2460}"), "1");
    assert_eq!(norm(json!({"type": "Lowercase"}), "\u{c0}BC"), "\u{e0}bc");
    assert_eq!(norm(json!({"type": "StripAccents"}), "Cr\u{e8}me Br\u{fb}l\u{e9}e"), "Creme Brulee");
    assert_eq!(norm(json!({"type": "Strip", "strip_left": true, "strip_right": false}), "  a b  "), "a b  ");
    assert_eq!(norm(json!({"type": "Strip", "strip_left": true, "strip_right": true}), "  a b  "), "a b");
    assert_eq!(norm(json!({"type": "Prepend", "prepend": "\u{2581}"}), "x"), "\u{2581}x");
    assert_eq!(norm(json!({"type": "Prepend", "prepend": "\u{2581}"}), ""), "", "nothing to prepend to");
    assert_eq!(norm(json!({"type": "Append", "append": "!"}), "x"), "x!");
    assert_eq!(norm(json!({"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "}), "a \t b"), "a b");
    assert_eq!(norm(json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}), "a b  c"), "a\u{2581}b\u{2581}\u{2581}c");
    assert_eq!(norm(json!({"type": "Nmt"}), "a\u{1}b\tc\u{200b}d\u{7f}"), "ab c d");
}

#[test]
fn bert_normalizer() {
    let bert = |lower: bool, strip: Json| json!({"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": strip, "lowercase": lower});
    // clean_text drops NUL and controls, maps whitespace to a space; Chinese characters get spaces around them
    assert_eq!(norm(bert(false, Json::Null), "a\u{0}b\u{7}c\td\u{4f60}e"), "abc d \u{4f60} e");
    // lowercase implies strip_accents when it is null
    assert_eq!(norm(bert(true, Json::Null), "H\u{e9}LLO"), "hello");
    assert_eq!(norm(bert(true, json!(false)), "H\u{e9}LLO"), "h\u{e9}llo");
    // the input has a LOWERCASE e acute: stripping the accent gives a lowercase e, and `lowercase: false` leaves the capitals
    assert_eq!(norm(bert(false, json!(true)), "H\u{e9}LLO"), "HeLLO");
}

#[test]
fn a_normalizer_sequence_runs_in_order() {
    let seq = json!({"type": "Sequence", "normalizers": [
        {"type": "Replace", "pattern": {"String": "a"}, "content": "b"},
        {"type": "Replace", "pattern": {"String": "b"}, "content": "c"}]});
    assert_eq!(norm(seq, "a"), "c", "a -> b -> c, not b -> c first");
}

/// A darts-clone double array holding `pairs` (key -> replacement), written independently of the reader, as the
/// `precompiled_charsmap` bytes: trie size, trie units, replacement pool.
fn build_charsmap(pairs: &[(&str, &str)]) -> Vec<u8> {
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct N {
        kids: BTreeMap<u8, usize>,
        leaf: Option<u32>,
    }
    let mut pool: Vec<u8> = Vec::new();
    let mut nodes = vec![N::default()];
    for (k, v) in pairs {
        let off = pool.len() as u32;
        pool.extend_from_slice(v.as_bytes());
        pool.push(0);
        let mut cur = 0;
        for b in k.bytes() {
            cur = match nodes[cur].kids.get(&b) {
                Some(&n) => n,
                None => {
                    nodes.push(N::default());
                    let n = nodes.len() - 1;
                    nodes[cur].kids.insert(b, n);
                    n
                }
            };
        }
        nodes[cur].leaf = Some(off);
    }
    let size = 4096usize;
    let mut units = vec![0u32; size];
    // the second half marks the offsets that are taken: darts-clone never gives two nodes the same offset
    let mut used = vec![false; size * 2];
    used[0] = true;
    fn place(nodes: &[N], ni: usize, p: usize, units: &mut Vec<u32>, used: &mut Vec<bool>) {
        let mut labels: Vec<usize> = Vec::new();
        if nodes[ni].leaf.is_some() {
            labels.push(0);
        }
        labels.extend(nodes[ni].kids.keys().map(|b| *b as usize));
        let mut base = 1usize;
        loop {
            if labels.iter().all(|l| !used[base ^ l]) && !used[4096 + base] {
                break;
            }
            base += 1;
        }
        for l in &labels {
            used[base ^ l] = true;
        }
        used[4096 + base] = true;
        units[p] |= ((p ^ base) as u32) << 10;
        if let Some(v) = nodes[ni].leaf {
            units[p] |= 1 << 8;
            units[base] = v | (1 << 31);
        }
        let kids: Vec<(u8, usize)> = nodes[ni].kids.iter().map(|(b, n)| (*b, *n)).collect();
        for (b, n) in &kids {
            units[base ^ *b as usize] = *b as u32;
        }
        for (b, n) in kids {
            place(nodes, n, base ^ b as usize, units, used);
        }
    }
    place(&nodes, 0, 0, &mut units, &mut used);
    let last = used[..size].iter().rposition(|u| *u).unwrap_or(0);
    let units = &units[..=last];
    let mut out = Vec::new();
    out.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
    for u in units {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out.extend_from_slice(&pool);
    out
}

fn b64(bytes: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for ch in bytes.chunks(3) {
        let n = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        s.push(A[(n >> 18) as usize & 63] as char);
        s.push(A[(n >> 12) as usize & 63] as char);
        s.push(if ch.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if ch.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    s
}

#[test]
fn base64_round_trip() {
    for n in 0..20usize {
        let v: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        assert_eq!(base64_decode(&b64(&v)).unwrap(), v, "{n} bytes");
    }
    assert!(base64_decode("not base64!").is_none());
    assert_eq!(base64_decode("aGk=\n").unwrap(), b"hi");
}

#[test]
fn precompiled_charsmap_takes_the_longest_key() {
    let map = build_charsmap(&[("\u{fb01}", "fi"), ("A", "x"), ("AB", "y"), ("\u{ff41}", "a")]);
    let n = Normalizer::from_json(&json!({"type": "Precompiled", "precompiled_charsmap": b64(&map)})).unwrap();
    assert_eq!(n.apply("\u{fb01}nd AB A! \u{ff41}\u{3b1}").unwrap(), "find y x! a\u{3b1}");
    assert_eq!(n.apply("B").unwrap(), "B", "a character with no key is kept");
    assert_eq!(n.apply("").unwrap(), "");
    // damaged maps are refused, not trusted
    for bad in [vec![], vec![1, 0, 0], vec![8, 0, 0, 0, 1, 2, 3, 4], vec![0, 0, 0, 0], vec![255, 255, 255, 255, 1, 2]] {
        assert!(Precompiled::from_bytes(&bad).is_err(), "{bad:?}");
    }
    // a trie whose units point outside the array never panics the lookup
    let wild = Precompiled::from_bytes(&[8, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 0xff]).unwrap();
    assert_eq!(wild.normalize("A\u{fb01}AB"), "A\u{fb01}AB");
    let e = Normalizer::from_json(&json!({"type": "Precompiled", "precompiled_charsmap": "***"})).unwrap_err();
    assert_eq!(code_of(&e), "err_hf_tokjson");
}

// ---------------------------------------------------------------------------------------------------------------------
// BPE: a tiny non-byte-level model, hand worked
// ---------------------------------------------------------------------------------------------------------------------

fn mini_bpe(extra: Json) -> Json {
    let mut doc = json!({
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "BPE", "unk_token": "<unk>", "fuse_unk": false,
                  "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4, "bc": 5, "<unk>": 6},
                  "merges": ["a b", "ab c", "b c"]}
    });
    if let Json::Object(m) = extra {
        for (k, v) in m {
            doc["model"][k] = v;
        }
    }
    doc
}

#[test]
fn bpe_merges_by_rank() {
    let t = tok(mini_bpe(json!({})));
    // a b c: (a,b) rank 0 and (b,c) rank 2 are both there; rank 0 first -> [ab, c]; (ab,c) rank 1 -> abc
    assert_eq!(t.encode("abc", false, false).unwrap(), vec![4]);
    // "bc": (b,c) -> bc; "a": itself
    assert_eq!(t.encode("bc a", false, false).unwrap(), vec![5, 0]);
    // d is unknown: [a b c unk] -> [abc, unk]
    assert_eq!(t.encode("abcd", false, false).unwrap(), vec![4, 6]);
    assert_eq!(t.encode("", false, false).unwrap(), Vec::<u32>::new());
    assert_eq!(t.encode("   ", false, false).unwrap(), Vec::<u32>::new());
    // the pair form of merges gives the same tokenizer
    let pairs = mini_bpe(json!({"merges": [["a", "b"], ["ab", "c"], ["b", "c"]]}));
    assert_eq!(tok(pairs).encode("abc", false, false).unwrap(), vec![4]);
}

#[test]
fn bpe_unknown_characters_and_fuse_unk() {
    let fused = tok(mini_bpe(json!({"fuse_unk": true})));
    assert_eq!(fused.encode("xyz", false, false).unwrap(), vec![6]);
    assert_eq!(fused.encode("axyb", false, false).unwrap(), vec![0, 6, 1]);
    let plain = tok(mini_bpe(json!({"fuse_unk": false})));
    assert_eq!(plain.encode("xyz", false, false).unwrap(), vec![6, 6, 6]);
    // no unk_token at all: unknown characters are dropped
    let none = tok(mini_bpe(json!({"unk_token": null})));
    assert_eq!(none.encode("axb", false, false).unwrap(), vec![3], "x is dropped, then a b merge to ab");
    assert_eq!(none.encode("xyz", false, false).unwrap(), Vec::<u32>::new());
}

#[test]
fn bpe_prefix_suffix_and_ignore_merges() {
    // continuing_subword_prefix "##": merges join with the prefix of the right part removed
    let doc = json!({
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "BPE", "continuing_subword_prefix": "##", "vocab": {"a": 0, "##b": 1, "##c": 2, "ab": 3, "##bc": 4, "abc": 5}, "merges": ["a ##b", "ab ##c"]}
    });
    let t = tok(doc);
    // a ##b ##c -> (a,##b) -> ab ; (ab,##c) -> abc
    assert_eq!(t.encode("abc", false, false).unwrap(), vec![5]);
    // end_of_word_suffix: the last character is looked up with the suffix
    let doc = json!({
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "BPE", "end_of_word_suffix": "</w>", "vocab": {"a": 0, "b</w>": 1, "ab</w>": 2}, "merges": ["a b</w>"]}
    });
    assert_eq!(tok(doc).encode("ab", false, false).unwrap(), vec![2]);
    // ignore_merges: a whole word in the vocabulary is one token even if the merges would not build it
    let ign = tok(mini_bpe(json!({"ignore_merges": true, "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4, "bc": 5, "<unk>": 6, "cba": 7}})));
    assert_eq!(ign.encode("cba", false, false).unwrap(), vec![7]);
    let noign = tok(mini_bpe(json!({"vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4, "bc": 5, "<unk>": 6, "cba": 7}})));
    assert_eq!(noign.encode("cba", false, false).unwrap(), vec![2, 1, 0]);
}

/// Llama-style: a Metaspace pre-tokenizer, a model with `byte_fallback`, a decoder that undoes all of it.
fn llama_like() -> Json {
    let mut vocab = serde_json::Map::new();
    for (i, t) in ["<unk>", "<s>", "</s>", "<0xC3>", "<0xA9>", "a", "\u{2581}", "\u{2581}a"].iter().enumerate() {
        vocab.insert(t.to_string(), json!(i));
    }
    json!({
        "added_tokens": [{"id": 1, "content": "<s>", "special": true}, {"id": 2, "content": "</s>", "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false},
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        "model": {"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "vocab": vocab, "merges": [["\u{2581}", "a"]]}
    })
}

#[test]
fn byte_fallback_bpe_and_its_decoder() {
    let t = tok(llama_like());
    // "▁a\u00e9": chars ▁ a e-acute; the accent is not in the vocabulary -> its two UTF-8 bytes; (▁,a) merges to ▁a (id 7)
    assert_eq!(t.encode("a\u{e9}", false, false).unwrap(), vec![7, 3, 4]);
    assert_eq!(t.decode(&[7, 3, 4], false).unwrap(), "a\u{e9}");
    // a broken byte sequence decodes to one replacement character per byte
    assert_eq!(t.decode(&[7, 3], false).unwrap(), "a\u{fffd}");
    // special tokens are dropped on request
    assert_eq!(t.decode(&[1, 7, 2], true).unwrap(), "a");
    // the piece after an added token gets no marker with the `first` scheme (the token is piece 0)
    assert_eq!(t.encode("<s>a", false, true).unwrap(), vec![1, 5]);
    assert_eq!(t.encode("a", false, false).unwrap(), vec![7]);
}

// ---------------------------------------------------------------------------------------------------------------------
// byte-level BPE
// ---------------------------------------------------------------------------------------------------------------------

/// All 256 byte tokens (id = byte), then he=256 ll=257 hell=258 hello=259 Ġw=260; merges "h e", "l l", "he ll", "hell o", "Ġ w".
fn bl_doc(added: Vec<Json>, normalizer: Json) -> Json {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_char(b).to_string(), json!(b as u64));
    }
    for (i, m) in ["he", "ll", "hell", "hello", "\u{120}w"].iter().enumerate() {
        vocab.insert(m.to_string(), json!(256 + i));
    }
    json!({
        "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", "l l", "he ll", "hell o", "\u{120} w"]}
    })
}

fn bl() -> Tokenizer {
    tok(bl_doc(
        vec![
            json!({"id": 261, "content": "<|im_end|>", "special": true, "normalized": false}),
            json!({"id": 262, "content": "<think>", "special": false}),
        ],
        Json::Null,
    ))
}

#[test]
fn byte_level_bpe_hand_worked_ids() {
    let t = bl();
    // "hello": h e l l o -> he, ll, hell, hello = 259. " world": Ġw (260) then o r l d are single bytes
    assert_eq!(t.encode("hello", false, false).unwrap(), vec![259]);
    assert_eq!(t.encode("hello world", false, false).unwrap(), vec![259, 260, 111, 114, 108, 100]);
    assert_eq!(t.decode(&[259, 260, 111, 114, 108, 100], false).unwrap(), "hello world");
}

#[test]
fn byte_level_round_trip() {
    let t = bl();
    let long_word = "supercalifragilistic".repeat(8);
    let texts: Vec<String> = vec![
        "".into(),
        " ".into(),
        "a".into(),
        "  x".into(),
        "x          y".into(),
        format!("x{}y", " ".repeat(120)),
        "a\n\nb\r\n c\t".into(),
        "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}".into(),
        "\u{1f642}\u{1f1e7}\u{1f1f7} emoji".into(),
        "e\u{301} A\u{30a} \u{200b}x\u{200b} \u{0}\u{1}\u{7f}".into(),
        "Hello, world! It's 12345 o'clock.".into(),
        long_word,
        "hello ".repeat(100),
    ];
    for text in &texts {
        let ids = t.encode(text, false, false).unwrap();
        assert_eq!(&t.decode(&ids, false).unwrap(), text, "{text:?}");
    }
    assert_eq!(t.encode("", false, false).unwrap(), Vec::<u32>::new());
}

#[test]
fn user_text_never_becomes_a_special_token() {
    let t = bl();
    // asked to parse: the template part becomes the token
    assert_eq!(t.encode("a<|im_end|>b", false, true).unwrap(), vec![97, 261, 98]);
    assert_eq!(t.encode("<|im_end|><|im_end|>", false, true).unwrap(), vec![261, 261], "only specials");
    // user text: ordinary characters, byte for byte (no merge applies to these letters)
    let ids = t.encode("a<|im_end|>b", false, false).unwrap();
    let bytes: Vec<u32> = "a<|im_end|>b".bytes().map(|b| b as u32).collect();
    assert_eq!(ids, bytes);
    assert!(!ids.contains(&261));
    assert_eq!(t.decode(&ids, false).unwrap(), "a<|im_end|>b");
    // a token that is NOT marked special is an ordinary added token: matched either way
    assert_eq!(t.encode("<think>", false, false).unwrap(), vec![262]);
    // decode drops the special one on request, never the ordinary one
    assert_eq!(t.decode(&[97, 261, 262], true).unwrap(), "a<think>");
    assert!(t.is_special_id(261) && !t.is_special_id(262) && !t.is_special_id(5));
}

#[test]
fn added_token_flags() {
    // lstrip eats the whitespace before the token, rstrip after it
    let t = tok(bl_doc(
        vec![
            json!({"id": 263, "content": "<mask>", "special": true, "normalized": false, "lstrip": true}),
            json!({"id": 264, "content": "<r>", "special": true, "normalized": false, "rstrip": true}),
            json!({"id": 265, "content": "ab", "special": false, "normalized": false, "single_word": true}),
        ],
        Json::Null,
    ));
    // "hello" then the token (the space before it is stripped), then " x" = Ġx -> bytes 32, 120
    assert_eq!(t.encode("hello <mask> x", false, true).unwrap(), vec![259, 263, 32, 120]);
    // rstrip: the space after <r> is eaten, so "x" has no leading space
    assert_eq!(t.encode("<r> x", false, true).unwrap(), vec![264, 120]);
    // single_word: "ab" inside "cab" is not a word, the second one is
    assert_eq!(t.encode("cab ab", false, false).unwrap(), vec![99, 97, 98, 32, 265]);
}

#[test]
fn normalized_added_tokens_are_matched_after_the_normalizer() {
    let t = tok(bl_doc(vec![json!({"id": 266, "content": "<MASK>", "special": false, "normalized": true})], json!({"type": "Lowercase"})));
    // the content is normalized as well: "<mask>"; the text "X <MASK>" becomes "x <mask>" before matching
    assert_eq!(t.encode("X <MASK>", false, false).unwrap(), vec![120, 32, 266]);
}

#[test]
fn generic_reader_agrees_with_the_engine_on_the_qwen_toy() {
    use crate::hfmodel::testkit_tok::toy_tokenizer_json;
    use crate::native::gguf::GgufBuilder;
    let added = [("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true), ("<think>", false)];
    let tj = toy_tokenizer_json(44, &added);
    let ours = Tokenizer::from_json_str(&tj, None, None).unwrap();
    let dir = crate::hfmodel::testkit::tmp_dir("tokjson-qwen");
    crate::hfmodel::testkit::write_text(&dir.path, "tokenizer.json", &tj);
    let meta = crate::hfmodel::tokenizer::tokenizer_meta(&dir.path, "qwen2", 304).unwrap();
    let mut b = GgufBuilder::with_capacity(0);
    b.set("general.architecture", crate::native::gguf::Value::S("qwen2".into()));
    for (k, v) in meta {
        b.set(&k, v);
    }
    let engine = crate::native::Tokenizer::from_gguf(&b.finish()).unwrap();
    for text in ["aab", "Hello world", "ab ab  ab\n\n", "12345 digits", "caf\u{e9} na\u{ef}ve", "  leading", "it's a b's", "x\u{301}"] {
        assert_eq!(ours.encode(text, false, false).unwrap(), engine.encode_plain(text), "{text:?}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Unigram
// ---------------------------------------------------------------------------------------------------------------------

fn unigram_doc(vocab: Json) -> Json {
    json!({
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true},
        "post_processor": null,
        "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true},
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}
    })
}

fn uni_vocab() -> Json {
    json!([["<unk>", 0.0], ["\u{2581}", -2.0], ["a", -1.0], ["b", -1.5], ["ab", -2.0], ["\u{2581}a", -1.2], ["\u{2581}ab", -3.0]])
}

#[test]
fn unigram_viterbi_picks_the_best_path() {
    let t = tok(unigram_doc(uni_vocab()));
    // "▁ab": ▁ab = -3.0; ▁a + b = -1.2 - 1.5 = -2.7 (best); ▁ + ab = -4.0; ▁ + a + b = -4.5
    assert_eq!(t.encode("ab", false, false).unwrap(), vec![5, 3]);
    // "▁ba": only ▁ + b + a is possible
    assert_eq!(t.encode("ba", false, false).unwrap(), vec![1, 3, 2]);
    assert_eq!(t.decode(&[5, 3], false).unwrap(), "ab");
    assert_eq!(t.encode("", false, false).unwrap(), Vec::<u32>::new());
}

#[test]
fn unigram_unknown_characters_and_ties() {
    let t = tok(unigram_doc(uni_vocab()));
    // "▁ac": ▁a (-1.2) then c is unknown (unk score = min score - 10 = -13)
    assert_eq!(t.encode("ac", false, false).unwrap(), vec![5, 0]);
    // two unknown characters in a row are fused into one unk
    assert_eq!(t.encode("cc", false, false).unwrap(), vec![1, 0]);
    // a tie keeps the first path found: "ab" as one piece (-2) beats a + b (-1 + -1 = -2) because it was reached first
    let tie = json!({"normalizer": null, "pre_tokenizer": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["a", -1.0], ["b", -1.0], ["ab", -2.0]]}});
    assert_eq!(tok(tie).encode("ab", false, false).unwrap(), vec![3]);
    // byte_fallback: an unknown character becomes its byte tokens when they exist
    let bf = json!({"model": {"type": "Unigram", "unk_id": 0, "byte_fallback": true, "vocab": [["<unk>", 0.0], ["a", -1.0], ["<0xC3>", -5.0], ["<0xA9>", -5.0]]}});
    assert_eq!(tok(bf.clone()).encode("a\u{e9}", false, false).unwrap(), vec![1, 2, 3]);
    assert_eq!(tok(bf).encode("a\u{e8}", false, false).unwrap(), vec![1, 0], "the byte 0xA8 has no token: the unk stays");
    // no unk_id and an unsegmentable piece is an error, not a panic
    let nounk = json!({"model": {"type": "Unigram", "unk_id": null, "vocab": [["a", -1.0]]}});
    assert_eq!(code_of(&tok(nounk).encode("b", false, false).unwrap_err()), "err_hf_tokjson");
}

// ---------------------------------------------------------------------------------------------------------------------
// WordPiece, WordLevel and the post-processors
// ---------------------------------------------------------------------------------------------------------------------

fn bert_doc() -> Json {
    json!({
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true}, {"id": 1, "content": "[UNK]", "special": true},
            {"id": 2, "content": "[CLS]", "special": true}, {"id": 3, "content": "[SEP]", "special": true}],
        "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]},
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                  "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5, "un": 6, "##aff": 7, "##able": 8,
                            ",": 9, ".": 10, "##s": 11}}
    })
}

#[test]
fn wordpiece_with_the_bert_pipeline() {
    let t = tok(bert_doc());
    // "Hello, WORLD." -> hello , world . ; BertProcessing adds [CLS] ... [SEP]
    assert_eq!(t.encode("Hello, WORLD.", true, false).unwrap(), vec![2, 4, 9, 5, 10, 3]);
    assert_eq!(t.encode("Hello, WORLD.", false, false).unwrap(), vec![4, 9, 5, 10]);
    // greedy longest match: un ##aff ##able ##s
    assert_eq!(t.encode("unaffables", false, false).unwrap(), vec![6, 7, 8, 11]);
    // an unknown word is one [UNK]; two Chinese characters are two words
    assert_eq!(t.encode("xyz", false, false).unwrap(), vec![1]);
    assert_eq!(t.encode("\u{4f60}\u{597d}", false, false).unwrap(), vec![1, 1]);
    // accents are stripped (lowercase implies it)
    assert_eq!(t.encode("H\u{e9}llo", false, false).unwrap(), vec![4]);
    // a word longer than max_input_chars_per_word is [UNK]
    assert_eq!(t.encode(&"a".repeat(101), false, false).unwrap(), vec![1]);
    // the decoder: join with spaces, "##" glued, punctuation cleaned up
    assert_eq!(t.decode(&[2, 4, 9, 5, 10, 3], true).unwrap(), "hello, world.");
    assert_eq!(t.decode(&[6, 7, 8], true).unwrap(), "unaffable");
}

#[test]
fn a_sentence_pair_gets_segment_ids_and_separators() {
    let t = tok(bert_doc());
    let e = t.encode_pair("hello", Some("world"), true, false).unwrap();
    assert_eq!(e.ids, vec![2, 4, 3, 5, 3]);
    assert_eq!(e.type_ids, vec![0, 0, 0, 1, 1]);
    let e = t.encode_pair("hello", Some("world"), false, false).unwrap();
    assert_eq!(e.ids, vec![4, 5], "no special tokens when not asked");
}

fn wordlevel_doc(post: Json) -> Json {
    json!({
        "added_tokens": [], "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "decoder": null,
        "post_processor": post,
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<s>": 0, "</s>": 1, "hi": 2, "there": 3, "<unk>": 4}}
    })
}

#[test]
fn template_processing_single_and_pair() {
    let specials = json!({"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}, "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}});
    let sp = |n: &str, t: u32| json!({"SpecialToken": {"id": n, "type_id": t}});
    let sq = |n: &str, t: u32| json!({"Sequence": {"id": n, "type_id": t}});
    let post = json!({"type": "TemplateProcessing",
        "single": [sp("<s>", 0), sq("A", 0), sp("</s>", 0)],
        "pair": [sp("<s>", 0), sq("A", 0), sp("</s>", 0), sq("B", 1), sp("</s>", 1)],
        "special_tokens": specials});
    let t = tok(wordlevel_doc(post));
    assert_eq!(t.encode("hi there", true, false).unwrap(), vec![0, 2, 3, 1]);
    assert_eq!(t.encode("hi there", false, false).unwrap(), vec![2, 3]);
    assert_eq!(t.encode("hi zzz", true, false).unwrap(), vec![0, 2, 4, 1], "unknown word -> <unk>");
    let e = t.encode_pair("hi", Some("there"), true, false).unwrap();
    assert_eq!(e.ids, vec![0, 2, 1, 3, 1]);
    assert_eq!(e.type_ids, vec![0, 0, 0, 1, 1]);
    // a Sequence of processors: ByteLevel (no change of ids) then the template
    let post2 = json!({"type": "Sequence", "processors": [{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
        {"type": "TemplateProcessing", "single": [sp("<s>", 0), sq("A", 0)], "pair": null, "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}}}]});
    let t2 = tok(wordlevel_doc(post2));
    assert_eq!(t2.encode("hi", true, false).unwrap(), vec![0, 2]);
    assert_eq!(code_of(&t2.encode_pair("hi", Some("there"), true, false).unwrap_err()), "err_hf_tokjson", "no pair form");
}

#[test]
fn roberta_processing() {
    let t = tok(wordlevel_doc(json!({"type": "RobertaProcessing", "sep": ["</s>", 1], "cls": ["<s>", 0], "trim_offsets": true, "add_prefix_space": true})));
    assert_eq!(t.encode("hi", true, false).unwrap(), vec![0, 2, 1]);
    assert_eq!(t.encode_pair("hi", Some("there"), true, false).unwrap().ids, vec![0, 2, 1, 1, 3, 1], "two separators between the sequences");
    assert_eq!(t.encode("hi", false, false).unwrap(), vec![2]);
}

// ---------------------------------------------------------------------------------------------------------------------
// decoders
// ---------------------------------------------------------------------------------------------------------------------

fn dec(doc: Json, tokens: &[&str]) -> Vec<String> {
    Decoder::from_json(&doc).unwrap_or_else(|e| panic!("{e}")).chain(strs(tokens)).unwrap()
}

#[test]
fn each_decoder() {
    // ByteLevel: bytes of all tokens joined, one lossy decode (a character split across tokens survives)
    let two_tokens = [byte_char(0xC3).to_string(), byte_char(0xA9).to_string()];
    let refs: Vec<&str> = two_tokens.iter().map(|s| s.as_str()).collect();
    assert_eq!(dec(json!({"type": "ByteLevel"}), &refs), strs(&["\u{e9}"]));
    let c3 = byte_char(0xC3).to_string();
    assert_eq!(dec(json!({"type": "ByteLevel"}), &[c3.as_str()]), strs(&["\u{fffd}"]));
    // a character outside the table keeps its own bytes
    assert_eq!(dec(json!({"type": "ByteLevel"}), &["\u{4e2d}"]), strs(&["\u{4e2d}"]));
    assert_eq!(dec(json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always"}), &["\u{2581}a", "\u{2581}b"]), strs(&["a", " b"]));
    assert_eq!(dec(json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "never"}), &["\u{2581}a"]), strs(&[" a"]));
    assert_eq!(dec(json!({"type": "WordPiece", "prefix": "##", "cleanup": false}), &["un", "##do", "x"]), strs(&["un", "do", " x"]));
    assert_eq!(dec(json!({"type": "WordPiece", "prefix": "##", "cleanup": true}), &["a", ".", "b", "n't"]), strs(&["a", ".", " b", "n't"]));
    assert_eq!(dec(json!({"type": "Fuse"}), &["a", "b", "c"]), strs(&["abc"]));
    assert_eq!(dec(json!({"type": "Replace", "pattern": {"Regex": "[aeiou]"}, "content": "_"}), &["hello", "world"]), strs(&["h_ll_", "w_rld"]));
    assert_eq!(dec(json!({"type": "Strip", "content": "x", "start": 2, "stop": 1}), &["xxxabcx", "xx", "abc"]), strs(&["xabc", "", "abc"]));
    assert_eq!(dec(json!({"type": "ByteFallback"}), &["a", "<0xE4>", "<0xB8>", "<0xAD>", "b", "<0xFF>"]), strs(&["a", "\u{4e2d}", "b", "\u{fffd}"]));
    // no decoder: tokens joined with spaces
    let t = tok(wordlevel_doc(Json::Null));
    assert_eq!(t.decode(&[2, 3], false).unwrap(), "hi there");
    assert_eq!(t.decode(&[2, 9999, 3], false).unwrap(), "hi there", "an unknown id is skipped");
}

#[test]
fn unsupported_decoders_are_coded() {
    for doc in [json!({"type": "CTC"}), json!({"type": "Metaspace", "prepend_scheme": "sometimes"}), json!({"type": "Replace", "content": "x"})] {
        assert_eq!(code_of(&Decoder::from_json(&doc).unwrap_err()), "err_hf_tokjson", "{doc}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// refusals, malformed documents, files
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn malformed_and_unsupported_documents_give_coded_errors() {
    for bad in ["", "{", "[]", "null", "3", "\u{0}\u{0}"] {
        let e = Tokenizer::from_json_str(bad, None, None).unwrap_err();
        assert_eq!(code_of(&e), "err_hf_tokenizer_file", "{bad:?}");
    }
    let base = mini_bpe(json!({}));
    let mut cases: Vec<(&str, Json)> = Vec::new();
    let with = |f: &dyn Fn(&mut Json)| {
        let mut d = base.clone();
        f(&mut d);
        d
    };
    cases.push(("no model", with(&|d| {
        d.as_object_mut().unwrap().remove("model");
    })));
    cases.push(("model type", with(&|d| d["model"]["type"] = "Foo".into())));
    cases.push(("no vocab", with(&|d| {
        d["model"].as_object_mut().unwrap().remove("vocab");
    })));
    cases.push(("vocab id not a number", with(&|d| d["model"]["vocab"]["a"] = "x".into())));
    cases.push(("merge without a space", with(&|d| d["model"]["merges"][0] = "ab".into())));
    cases.push(("merge with three parts", with(&|d| d["model"]["merges"][0] = "a b c".into())));
    cases.push(("merge of an unknown token", with(&|d| d["model"]["merges"][0] = "a zz".into())));
    cases.push(("merge result not in the vocabulary", with(&|d| d["model"]["merges"][0] = "c a".into())));
    cases.push(("merges not a list", with(&|d| d["model"]["merges"] = 3.into())));
    cases.push(("unk_token not in the vocabulary", with(&|d| d["model"]["unk_token"] = "<nope>".into())));
    cases.push(("unknown normalizer", with(&|d| d["normalizer"] = json!({"type": "Weird"}))));
    cases.push(("normalizer without type", with(&|d| d["normalizer"] = json!({}))));
    cases.push(("bad replace regex", with(&|d| d["normalizer"] = json!({"type": "Replace", "pattern": {"Regex": "(?<=a)b"}, "content": ""}))));
    cases.push(("unicode scripts", with(&|d| d["pre_tokenizer"] = json!({"type": "UnicodeScripts"}))));
    cases.push(("unknown post-processor", with(&|d| d["post_processor"] = json!({"type": "Quux"}))));
    cases.push(("template with an unknown special token", with(&|d| {
        d["post_processor"] = json!({"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}], "pair": null, "special_tokens": {}});
    })));
    cases.push(("CTC decoder", with(&|d| d["decoder"] = json!({"type": "CTC"}))));
    cases.push(("added token without an id", with(&|d| d["added_tokens"] = json!([{"content": "<x>"}]))));
    cases.push(("added token with a huge id", with(&|d| d["added_tokens"] = json!([{"id": 99999999999u64, "content": "<x>"}]))));
    for (name, doc) in cases {
        let e = err_of(doc);
        assert!(matches!(code_of(&e).as_str(), "err_hf_tokjson" | "err_hf_tokenizer_file"), "{name}: {e}");
    }
    // the added_tokens list must be a list
    let mut d = base.clone();
    d["added_tokens"] = json!({"id": 1});
    assert_eq!(code_of(&err_of(d)), "err_hf_tokenizer_file");
    // Unigram entries
    let u = json!({"model": {"type": "Unigram", "unk_id": 9, "vocab": [["a", -1.0]]}});
    assert_eq!(code_of(&err_of(u)), "err_hf_tokjson");
    let u = json!({"model": {"type": "Unigram", "unk_id": 0, "vocab": [["a"]]}});
    assert_eq!(code_of(&err_of(u)), "err_hf_tokjson");
    // WordPiece without its unk token in the vocabulary fails when it is needed, with a coded error
    let w = tok(json!({"pre_tokenizer": {"type": "WhitespaceSplit"}, "model": {"type": "WordPiece", "vocab": {"a": 0}}}));
    assert_eq!(code_of(&w.encode("zzz", false, false).unwrap_err()), "err_hf_tokjson");
    assert_eq!(w.encode("a", false, false).unwrap(), vec![0]);
}

#[test]
fn files_special_ids_and_the_message_text() {
    use crate::hfmodel::testkit::{tmp_dir, write_text};
    let d = tmp_dir("tokjson-files");
    write_text(&d.path, "tokenizer.json", &llama_like().to_string());
    write_text(&d.path, "tokenizer_config.json", r#"{"bos_token": "<s>", "eos_token": {"content": "</s>"}, "add_bos_token": true, "add_eos_token": false}"#);
    write_text(&d.path, "special_tokens_map.json", r#"{"unk_token": "<unk>", "pad_token": "</s>"}"#);
    for p in [d.path.clone(), d.path.join("tokenizer.json")] {
        let t = tokenizer_from_json(&p).unwrap();
        assert_eq!(t.special, SpecialIds { bos: Some(1), eos: Some(2), unk: Some(0), pad: Some(2) });
        assert_eq!((t.add_bos, t.add_eos), (Some(true), Some(false)));
        assert_eq!(t.token_to_id("<s>"), Some(1));
        assert_eq!(t.id_to_token(7), Some("\u{2581}a"));
        assert_eq!(t.vocab_size(), 8);
    }
    // the re-export next to the metadata converter
    assert!(crate::hfmodel::tokenizer::tokenizer_from_json(&d.path).is_ok());
    // missing and broken files
    let empty = tmp_dir("tokjson-empty");
    assert_eq!(code_of(&tokenizer_from_json(&empty.path).unwrap_err()), "err_hf_tokenizer_file");
    write_text(&empty.path, "tokenizer.json", "{not json");
    assert_eq!(code_of(&tokenizer_from_json(&empty.path).unwrap_err()), "err_hf_tokenizer_file");
    write_text(&empty.path, "tokenizer.json", &mini_bpe(json!({})).to_string());
    write_text(&empty.path, "tokenizer_config.json", "{broken");
    assert_eq!(code_of(&tokenizer_from_json(&empty.path).unwrap_err()), "err_hf_tokenizer_file");
    // the English text of the coded error says what is unsupported
    let e = Normalizer::from_json(&json!({"type": "Weird"})).unwrap_err();
    assert!(crate::errcode::english(&e).contains("normalizer Weird"), "{e}");
}

// ---------------------------------------------------------------------------------------------------------------------
// real folders (ignored; the lead runs them, see tools/compare-tokenizer-json.md)
// ---------------------------------------------------------------------------------------------------------------------

const REAL_TEXTS: [&str; 12] = [
    "Hello, world!",
    "The capital of France is",
    "  leading spaces and 12345 digits\n\nnewlines\n\n\n\ttabs\t\t",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    "Ol\u{e1}, mundo! A\u{e7}\u{e3}o, cora\u{e7}\u{e3}o, n\u{e3}o. \u{65e5}\u{672c}\u{8a9e} \u{1f642}",
    "a  b   c    d       e                f",
    " leading space and trailing space ",
    "https://example.com/a/b?c=d&e=f#g 3.14159 1,000,000 $5.00 50% a_b-c",
    "e\u{301} \u{ff21}\u{ff22} \u{200b}x\u{200b} \u{0}\u{1}\u{7f}",
    "x",
    " ",
    "\n",
];

/// Prints `TOK <i> <ids>` for the texts of `BURITI_TEST_FILE` (a JSON array of strings; built-in texts when unset), like the
/// `dump_tokens` test of the GGUF side, so the two outputs can be compared with a plain diff.
/// `BURITI_TEST_TJ_DIR=<model folder or tokenizer.json> [BURITI_TEST_FILE=<texts.json>] [BURITI_TEST_TJ_SPECIAL=1]
///  cargo test dump_tokens_json -- --ignored --nocapture`
#[test]
#[ignore]
fn dump_tokens_json() {
    let Some(dir) = std::env::var_os("BURITI_TEST_TJ_DIR") else { return };
    let t = tokenizer_from_json(Path::new(&dir)).unwrap_or_else(|e| panic!("{e}"));
    let texts: Vec<String> = match std::env::var_os("BURITI_TEST_FILE") {
        Some(f) => serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap(),
        None => REAL_TEXTS.iter().map(|s| s.to_string()).collect(),
    };
    let add_special = std::env::var("BURITI_TEST_TJ_SPECIAL").is_ok_and(|v| v == "1");
    for (i, text) in texts.iter().enumerate() {
        match t.encode(text, add_special, false) {
            Ok(ids) => println!("TOK {i} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
            Err(e) => println!("TOK {i} ERROR {e}"),
        }
    }
}

/// The folder's `tokenizer.json` against the GGUF of the same model: ids of every text, and decode(encode(x)) = x where the
/// tokenizer is lossless. `BURITI_TEST_TJ_DIR=<folder> BURITI_TEST_TJ_GGUF=<file.gguf> [BURITI_TEST_FILE=<texts.json>]
/// cargo test tokjson_real_matches_gguf -- --ignored --nocapture`. Prints every difference, fails on any.
#[test]
#[ignore]
fn tokjson_real_matches_gguf() {
    let (Some(dir), Some(gg)) = (std::env::var_os("BURITI_TEST_TJ_DIR"), std::env::var_os("BURITI_TEST_TJ_GGUF")) else { return };
    let ours = tokenizer_from_json(Path::new(&dir)).unwrap_or_else(|e| panic!("{e}"));
    let g = crate::native::gguf::Gguf::open(Path::new(&gg)).unwrap();
    let theirs = crate::native::Tokenizer::from_gguf(&g).unwrap();
    let mut texts: Vec<String> = REAL_TEXTS.iter().map(|s| s.to_string()).collect();
    if let Some(f) = std::env::var_os("BURITI_TEST_FILE") {
        texts.extend(serde_json::from_str::<Vec<String>>(&std::fs::read_to_string(f).unwrap()).unwrap());
    }
    let mut bad = 0;
    for (i, text) in texts.iter().enumerate() {
        let a = ours.encode(text, false, false).unwrap_or_else(|e| panic!("{e}"));
        let b = theirs.encode_plain(text);
        if a != b {
            bad += 1;
            println!("IDS DIFFER text {i} {text:?}\n  json {a:?}\n  gguf {b:?}");
        }
    }
    println!("tokenizer.json vs GGUF: {} texts, {} differences, vocabulary {} (json) vs {} (gguf)", texts.len(), bad, ours.vocab_size(), theirs.vocab_size());
    assert_eq!(bad, 0);
}
