//! Round a74 (ROADMAP item 166): the tokenizer of three base code models the own engine refused: DeepSeek-Coder 1.3B (a BPE file of the
//! `llama` architecture that names no pre-tokenizer), Granite Code 3B (`refact`) and CodeGemma 2B (architecture `gemma`, SentencePiece).
//! Synthetic vocabularies whose MERGES make the pre-tokenizer visible in the ids: a merge that crosses a boundary the pre-tokenizer must
//! cut can only happen when the boundary is missing. The real files against `/tokenize` of llama-server are a separate run of the lead.
//! Plants `BURITI_PLANT_A74_CODE3`: 1..6 in `code_pretok.rs`, 7 the old BOS default, 8 `refact` with the Qwen split, 9 the file separator
//! of CodeGemma is not a code marker (10..16 are in `model.rs`).

use super::*;
use crate::native::gguf::{Gguf, Value};
use std::collections::HashMap;

/// The 256 byte tokens of a GPT-2 vocabulary (id = byte value), as the GGUF stores them.
fn byte_tokens() -> Vec<String> {
    let mut vocab: Vec<String> = Vec::new();
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        vocab.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
    }
    let mut n = 0u32;
    for b in 0..=255usize {
        if vocab[b].is_empty() {
            vocab[b] = char::from_u32(256 + n).unwrap().to_string();
            n += 1;
        }
    }
    vocab
}

/// Merges in rank order; the merged tokens follow the special tokens in the same order.
const MERGES: [(&str, &str); 9] = [("\u{120}", "("), ("1", "2"), ("12", "3"), ("123", "4"), ("\u{120}", "1"), ("(", "x"), ("\u{10A}", "y"), ("1", "0"), ("\u{120}", "<")];

struct Bpe<'a> {
    arch: &'a str,
    /// `None` = the file has no `tokenizer.ggml.pre` key
    pre: Option<&'a str>,
    tmpl: &'a str,
    add_bos: Option<bool>,
    /// (text, GGUF type) from id 256 on; the first is the BOS and the second the EOS
    specials: &'a [(&'a str, u64)],
}

fn bpe(b: &Bpe) -> Result<Tokenizer, String> {
    let mut vocab = byte_tokens();
    let mut types: Vec<Value> = vec![Value::U(1); 256];
    for (t, ty) in b.specials {
        vocab.push(t.to_string());
        types.push(Value::U(*ty));
    }
    for (l, r) in MERGES {
        vocab.push(format!("{l}{r}"));
        types.push(Value::U(1));
    }
    let mut meta = HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S(b.arch.into()));
    meta.insert("tokenizer.ggml.model".to_string(), Value::S("gpt2".into()));
    if let Some(p) = b.pre {
        meta.insert("tokenizer.ggml.pre".to_string(), Value::S(p.into()));
    }
    meta.insert("tokenizer.ggml.tokens".to_string(), Value::A(vocab.into_iter().map(Value::S).collect()));
    meta.insert("tokenizer.ggml.token_type".to_string(), Value::A(types));
    meta.insert("tokenizer.ggml.merges".to_string(), Value::A(MERGES.iter().map(|(l, r)| Value::S(format!("{l} {r}"))).collect()));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), Value::U(256));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U(257));
    if let Some(a) = b.add_bos {
        meta.insert("tokenizer.ggml.add_bos_token".to_string(), Value::B(a));
    }
    if !b.tmpl.is_empty() {
        meta.insert("tokenizer.chat_template".to_string(), Value::S(b.tmpl.into()));
    }
    Tokenizer::from_gguf(&Gguf::from_parts(meta, HashMap::new(), Vec::new()))
}

/// DeepSeek-Coder: the two sentence marks are control tokens and the three FIM marks are NORMAL tokens (type 1), as in the real file.
const DS: [(&str, u64); 5] = [("<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>", 3), ("<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>", 3), ("<\u{FF5C}fim\u{2581}hole\u{FF5C}>", 1), ("<\u{FF5C}fim\u{2581}begin\u{FF5C}>", 1), ("<\u{FF5C}fim\u{2581}end\u{FF5C}>", 1)];
/// Granite Code: `<|endoftext|>` is BOS and EOS in the real file; here two tokens so that the ids 256 and 257 differ.
const GR: [(&str, u64); 6] = [("<|endoftext|>", 3), ("<|eos|>", 3), ("<fim_prefix>", 3), ("<fim_middle>", 3), ("<fim_suffix>", 3), ("<fim_pad>", 3)];
/// ids of the merged tokens after `n` special tokens
fn merged(n: usize, i: usize) -> u32 {
    (256 + n + i) as u32
}
/// the id of an ASCII character in the byte vocabulary
fn ch(x: char) -> u32 {
    x as u32
}

#[test]
fn a74_code3_a_bpe_llama_file_without_a_pretokenizer_gets_the_default_of_llama_cpp() {
    let t = bpe(&Bpe { arch: "llama", pre: None, tmpl: "", add_bos: None, specials: &DS }).expect("the file must load");
    assert_eq!(t.code_pre, code_pretok::DEFAULT);
    assert!(!t.starcoder && !t.gpt2plain && t.spm.is_none());
    let m = |i| merged(DS.len(), i);
    // a space never joins the bracket after it (first expression): the merge `space + (` cannot happen
    assert_eq!(t.encode_plain("a (b"), [ch('a'), ch(' '), ch('('), ch('b')]);
    // nor the comparison sign (it is one of the extra symbols of the first class)
    assert_eq!(t.encode_plain("a <b"), [ch('a'), ch(' '), ch('<'), ch('b')]);
    // a space is cut from the number after it (third expression)
    assert_eq!(t.encode_plain("x 1"), [ch('x'), ch(' '), ch('1')]);
    // digits in groups of three from the left (fourth expression): `1234` is `123` + `4`, never the token `1234`
    assert_eq!(t.encode_plain("1234"), [m(2), ch('4')]);
    assert_eq!(t.encode_plain("12"), [m(1)]);
    // the same vocabulary under a name that selects the plain cascades gives other ids: the texts above do tell them apart
    let dsc = bpe(&Bpe { arch: "llama", pre: Some("deepseek-coder"), tmpl: "", add_bos: None, specials: &DS }).unwrap();
    assert_eq!(dsc.encode_plain("1234"), [ch('1'), ch('2'), ch('3'), ch('4')]);
    // the empty string and the word `default` are the same thing
    for pre in ["", "default"] {
        let u = bpe(&Bpe { arch: "llama", pre: Some(pre), tmpl: "", add_bos: None, specials: &DS }).unwrap();
        assert_eq!(u.code_pre, code_pretok::DEFAULT, "{pre:?}");
        assert_eq!(u.encode_plain("a (b 1234"), t.encode_plain("a (b 1234"));
    }
}

#[test]
fn a74_code3_bos_of_a_bpe_code_file_follows_the_file_and_is_off_without_the_key() {
    // llama.cpp b13683: `add_bos` is false for a BPE vocabulary unless the file says otherwise
    let none = bpe(&Bpe { arch: "llama", pre: None, tmpl: "", add_bos: None, specials: &DS }).unwrap();
    assert_eq!(none.bos(), None);
    assert_eq!(none.raw_prompt("ab"), [ch('a'), ch('b')]);
    let yes = bpe(&Bpe { arch: "llama", pre: None, tmpl: "", add_bos: Some(true), specials: &DS }).unwrap();
    assert_eq!(yes.bos(), Some(256));
    assert_eq!(yes.raw_prompt("ab"), [256, ch('a'), ch('b')]);
    let no = bpe(&Bpe { arch: "llama", pre: None, tmpl: "", add_bos: Some(false), specials: &DS }).unwrap();
    assert_eq!(no.bos(), None);
    // the end of the text is the EOS of the file
    assert!(none.eos.contains(&257));
}

#[test]
fn a74_code3_deepseek_coder_fim_markers_are_found_although_they_are_normal_tokens() {
    let t = bpe(&Bpe { arch: "llama", pre: None, tmpl: "", add_bos: None, specials: &DS }).unwrap();
    assert!(t.has_fim());
    // <fim begin> prefix <fim hole> suffix <fim end>: ids 259, 258, 260 in this vocabulary
    assert_eq!(t.fim_prompt("a (b", "x 1"), Some(vec![259, ch('a'), ch(' '), ch('('), ch('b'), 258, ch('x'), ch(' '), ch('1'), 260]));
    let with_bos = bpe(&Bpe { arch: "llama", pre: None, tmpl: "", add_bos: Some(true), specials: &DS }).unwrap();
    assert_eq!(with_bos.fim_prompt("a", "b"), Some(vec![256, 259, ch('a'), 258, ch('b'), 260]));
    // a generated FIM marker ends the completion
    let stops = t.code_stop_ids();
    for id in [258, 259, 260] {
        assert!(stops.contains(&id), "{id}");
    }
    // the markers written in a completion text become their tokens
    assert_eq!(t.raw_prompt("a<\u{FF5C}fim\u{2581}hole\u{FF5C}>b"), [ch('a'), 258, ch('b')]);
}

#[test]
fn a74_code3_deepseek_coder_named_pretokenizer() {
    let t = bpe(&Bpe { arch: "llama", pre: Some("deepseek-coder"), tmpl: "", add_bos: Some(true), specials: &DS }).unwrap();
    assert_eq!(t.code_pre, code_pretok::DS_CODER);
    let m = |i| merged(DS.len(), i);
    // a newline is always alone: the merge `newline + y` cannot happen
    assert_eq!(t.encode_plain("x\ny"), [ch('x'), ch('\n'), ch('y')]);
    // every digit alone: the merge `1 0` cannot happen
    assert_eq!(t.encode_plain("10"), [ch('1'), ch('0')]);
    // a space joins the punctuation after it here (unlike the default cascade)
    assert_eq!(t.encode_plain("a (b"), [ch('a'), m(0), ch('b')]);
    assert_eq!(t.bos(), Some(256));
}

#[test]
fn a74_code3_granite_code_refact_is_the_starcoder_split_without_bos() {
    let t = bpe(&Bpe { arch: "llama", pre: Some("refact"), tmpl: "", add_bos: None, specials: &GR }).expect("the file must load");
    assert!(t.starcoder && !t.gpt2plain && t.code_pre == 0);
    let m = |i| merged(GR.len(), i);
    // every digit alone, then the GPT-2 expression: no merge between digits, a bracket never joins the word after it
    assert_eq!(t.encode_plain("12"), [ch('1'), ch('2')]);
    assert_eq!(t.encode_plain("f(x"), [ch('f'), ch('('), ch('x')]);
    // the GPT-2 expression keeps the space with the bracket (unlike the default cascade)
    assert_eq!(t.encode_plain("a (b"), [ch('a'), m(0), ch('b')]);
    // no BOS unless the file asks for one (the real file says false)
    assert_eq!(t.bos(), None);
    let with = bpe(&Bpe { arch: "llama", pre: Some("refact"), tmpl: "", add_bos: Some(true), specials: &GR }).unwrap();
    assert_eq!(with.bos(), Some(256));
    // <fim_prefix> 258, <fim_middle> 259, <fim_suffix> 260, <fim_pad> 261
    assert_eq!(t.fim_prompt("f(x", "12"), Some(vec![258, ch('f'), ch('('), ch('x'), 260, ch('1'), ch('2'), 259]));
    let stops = t.code_stop_ids();
    for id in [258, 259, 260, 261] {
        assert!(stops.contains(&id), "{id}");
    }
}

#[test]
fn a74_code3_what_was_refused_before_is_still_refused() {
    fn refused(b: Bpe) -> bool {
        bpe(&b).is_err()
    }
    // a chat template: these branches are for base models only
    for pre in [None, Some("refact"), Some("deepseek-coder"), Some("default")] {
        assert!(refused(Bpe { arch: "llama", pre, tmpl: "### Instruction:\n{{ x }}", add_bos: None, specials: &DS }), "{pre:?} with a template");
    }
    // an unknown pre-tokenizer name
    for pre in ["bogus", "deepseek-llm", "falcon", "gpt-2"] {
        assert!(refused(Bpe { arch: "llama", pre: Some(pre), tmpl: "", add_bos: None, specials: &DS }), "{pre}");
    }
    // another architecture with the same vocabulary
    for arch in ["qwen2", "qwen3", "granite", "mistral3", "minicpm5_moe"] {
        for pre in [None, Some("refact")] {
            assert!(refused(Bpe { arch, pre, tmpl: "", add_bos: None, specials: &DS }), "{arch} {pre:?}");
        }
    }
    // the error of a refused pre-tokenizer still names it
    let e = bpe(&Bpe { arch: "llama", pre: Some("bogus"), tmpl: "", add_bos: None, specials: &DS }).err().unwrap();
    assert!(e.contains("bogus"), "{e}");
}

// ---- CodeGemma: architecture `gemma`, SentencePiece, the Qwen spelling of the FIM markers as NORMAL tokens

fn codegemma() -> Tokenizer {
    let mut tokens: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>"].map(String::from).to_vec();
    let mut types = vec![Value::U(3), Value::U(3), Value::U(3), Value::U(2)];
    for s in ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|file_separator|>", "<start_of_turn>", "<end_of_turn>", "\u{2581}"] {
        tokens.push(s.to_string());
        types.push(Value::U(1));
    }
    for c in 'a'..='z' {
        tokens.push(c.to_string());
        types.push(Value::U(1));
    }
    for b in 0..256 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(Value::U(6));
    }
    let n = tokens.len();
    let mut meta = HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S("gemma".into()));
    meta.insert("tokenizer.ggml.model".to_string(), Value::S("llama".into()));
    meta.insert("tokenizer.ggml.tokens".to_string(), Value::A(tokens.into_iter().map(Value::S).collect()));
    meta.insert("tokenizer.ggml.scores".to_string(), Value::A(vec![Value::F(0.0); n]));
    meta.insert("tokenizer.ggml.token_type".to_string(), Value::A(types));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), Value::U(2));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U(1));
    meta.insert("tokenizer.ggml.add_bos_token".to_string(), Value::B(true));
    meta.insert("tokenizer.ggml.add_space_prefix".to_string(), Value::B(false));
    Tokenizer::from_gguf(&Gguf::from_parts(meta, HashMap::new(), Vec::new())).expect("the CodeGemma vocabulary must load")
}

#[test]
fn a74_code3_codegemma_fim_prompt_and_file_separator() {
    let t = codegemma();
    let (pre, mid, suf, sep) = (4u32, 5u32, 6u32, 7u32);
    let a = |c: char| 11 + (c as u32 - 'a' as u32);
    assert!(t.has_fim() && t.spm.is_some());
    // <bos><|fim_prefix|> prefix <|fim_suffix|> suffix <|fim_middle|>, as the model card writes it
    assert_eq!(t.fim_prompt("ab", "c"), Some(vec![2, pre, a('a'), a('b'), suf, a('c'), mid]));
    // the model writes the file separator when the hole is filled: it ends the completion, with the three markers
    let stops = t.code_stop_ids();
    for id in [pre, mid, suf, sep] {
        assert!(stops.contains(&id), "{id}");
    }
    // and between two files of a completion prompt it is its token
    assert_eq!(t.raw_prompt("a<|file_separator|>b"), [2, a('a'), sep, a('b')]);
    // the end of the text and the end of a turn stop the generation
    assert!(t.eos.contains(&1) && t.eos.contains(&9));
    // the first Gemma refuses a system message in its template, like Gemma 2: it is joined to the next message
    assert!(t.gemma2);
}
