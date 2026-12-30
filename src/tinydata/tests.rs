//! Tests of `tinydata` (a72, DS-8c). Planted defects: `BURITI_PLANT_A72_TD=<n>`, 1 to 12; the test that catches each one is named
//! in its comment. The hand-computed examples were worked out on paper from the rules at the top of `bpe.rs`, not by running the code.

use std::collections::BTreeSet;

use super::{
    batches::epoch_order,
    bpe::for_each_piece,
    text::{is_held_out, MAX_LINE},
    tokfile::HEADER_LEN,
    *,
};
use crate::hfmodel::testkit::tmp_dir;
use crate::native::gguf::{GgufBuilder, Value};

const CORPUS: &str = "Once upon a time there was a little cat. The cat liked to play in the sun.\n\
One day the cat saw a big dog. The dog was not bad, the dog was sad.\n\
\"Why are you sad?\" said the cat. \"I lost my ball,\" said the dog.\n\
The cat and the dog looked for the ball all day. They looked under the tree and in the pond.\n\
At last the little cat found the ball. The dog was happy and the cat was happy too.\n\
They played with the ball in the sun, and they were the best of friends.\n";

fn trained(text: &str, size: usize) -> Vocab {
    let mut t = Trainer::new();
    t.feed(text.as_bytes());
    t.finish(size, 2).unwrap()
}

fn story(i: usize) -> String {
    format!("Story number {i} is about a cat named C{i}.\nThe cat sat on mat {}. The end.", i * 7 % 13)
}

/// Stories in the layout of the TinyStories text files: the line `<|endoftext|>` between two stories, none after the last.
fn stories_text(ids: std::ops::Range<usize>) -> String {
    ids.map(story).collect::<Vec<_>>().join("\n<|endoftext|>\n")
}

fn stories_vocab() -> Vocab {
    trained(&stories_text(0..50), 330)
}

/// Every token of a part of a token file.
fn part(path: &std::path::Path, vocab: &Vocab, split: Split) -> Vec<u32> {
    let mut f = TokenFile::open(path, vocab).unwrap();
    let mut all = Vec::new();
    let n = f.len(split) as usize;
    f.read(split, 0, n, &mut all).unwrap();
    all
}

/// The documents of a part, as text: the stream must be BOS, tokens, EOS, BOS, ...
fn part_docs(path: &std::path::Path, vocab: &Vocab, split: Split) -> Vec<Vec<u8>> {
    let all = part(path, vocab, split);
    let mut docs = Vec::new();
    let mut i = 0;
    while i < all.len() {
        assert_eq!(all[i], vocab.bos(), "a document starts with BOS");
        let end = i + all[i..].iter().position(|&t| t == vocab.eos()).expect("a document ends with EOS");
        assert!(all[i + 1..end].iter().all(|&t| t < vocab.bos()), "no control token inside a document");
        docs.push(vocab.decode(&all[i + 1..end]));
        i = end + 1;
    }
    docs
}

// ------------------------------------------------------------------------------------------------ the trainer

/// The text "ab ab ab bc bc abc" is the pre-tokens "ab" (1), " ab" (2), " bc" (2), " abc" (1). By hand:
///   pairs: (a,b) 4, (' ',a) 3, (b,c) 3, (' ',b) 2                      -> merge 0 = (97,98)  = 256 "ab"
///   pairs: (' ',256) 3, (' ',b) 2, (b,c) 2, (256,c) 1                  -> merge 1 = (32,256) = 257 " ab"
///   pairs: (' ',b) 2, (b,c) 2, (257,c) 1; a tie, the smaller pair wins -> merge 2 = (32,98)  = 258 " b"
///   pairs: (258,c) 2, (257,c) 1                                        -> merge 3 = (258,99) = 259 " bc"
///   pairs: (257,c) 1, below the minimum of 2                           -> stop
/// Catches plants 1 (the tie goes to the larger pair: merge 2 becomes (98,99)) and 2 (words counted once: it stops after 2 merges).
#[test]
fn a72_td_merges_equal_the_hand_computed_example() {
    let v = trained("ab ab ab bc bc abc", 300);
    assert_eq!(v.merges(), &[(97u32, 98u32), (32, 256), (32, 98), (258, 99)]);
    assert_eq!(v.token_bytes(256), b"ab");
    assert_eq!(v.token_bytes(257), b" ab");
    assert_eq!(v.token_bytes(258), b" b");
    assert_eq!(v.token_bytes(259), b" bc");
    assert_eq!((v.len(), v.bos(), v.eos()), (262, 260, 261));
    assert_eq!(v.token_bytes(v.bos()), b"");
    assert_eq!(v.token_bytes(v.eos()), b"");
    // the asked size cuts the list: 258 + 2 merges
    assert_eq!(trained("ab ab ab bc bc abc", 260).merges(), &[(97u32, 98u32), (32, 256)]);
    assert!(trained("ab ab ab bc bc abc", 258).merges().is_empty());
    // "ab", " ab", " abc", " bc", " b" with those merges
    let ids = v.encode(b"ab ab abc bc b");
    assert_eq!(ids, [256, 257, 257, 99, 259, 258]);
    assert_eq!(v.decode(&ids), b"ab ab abc bc b");
    // sizes that make no sense are refused
    assert!(Trainer::new().finish(257, 2).is_err());
    assert!(Trainer::new().finish(usize::MAX, 2).is_err());
    assert!(Trainer::new().finish(258, 2).unwrap().merges().is_empty());
}

/// "xy xy zw zw" is "xy" (1), " xy" (1), " zw" (2). By hand:
///   pairs: (x,y) 2, (' ',z) 2, (z,w) 2, (' ',x) 1; three-way tie: (32,122) is the smallest -> merge 0 = (32,122) = 256 " z"
///   pairs: (x,y) 2, (256,w) 2, (' ',x) 1; tie: (120,121) < (256,119)                      -> merge 1 = (120,121) = 257 "xy"
///   pairs: (256,w) 2, (' ',257) 1                                                         -> merge 2 = (256,119) = 258 " zw"
///   pairs: (' ',257) 1                                                                    -> stop
/// Catches plant 1.
#[test]
fn a72_td_tie_goes_to_the_smallest_pair() {
    let v = trained("xy xy zw zw", 300);
    assert_eq!(v.merges(), &[(32u32, 122u32), (120, 121), (256, 119)]);
    // the same text fed in two halves, and in another order, gives the same vocabulary: nothing depends on the order of arrival
    let mut t = Trainer::new();
    t.feed(b"zw zw");
    t.feed(b"\n");
    t.feed(b"xy xy");
    // here "zw" and "xy" start a line, so the words are "zw", " zw", "xy", " xy", "\n": (x,y) 2, (z,w) 2, others 1
    assert_eq!(t.finish(300, 2).unwrap().merges(), &[(120u32, 121u32), (122, 119)]);
}

/// "ab ab ab ab" is "ab" (1) and " ab" (3): (a,b) 4 then (' ',256) 3, and nothing else is seen twice. Without the pre-tokens the
/// line would also give (257,257). Catches plant 9.
#[test]
fn a72_td_no_merge_crosses_a_pre_token() {
    let v = trained("ab ab ab ab", 300);
    assert_eq!(v.merges(), &[(97u32, 98u32), (32, 256)]);
    // a line end is a pre-token by itself, so nothing is learnt across it either
    assert!(trained("a\na\na\na\n", 300).merges().is_empty());
}

/// "12 12 12 12 7" is "12", " ", "12", ...: a run of digits is counted digit by digit, so there is no pair at all. Catches plant 12.
#[test]
fn a72_td_digits_are_never_merged_with_digits() {
    assert!(trained("12 12 12 12 7", 300).merges().is_empty());
    let v = trained("In 2024 and 2024 and 2024 and 1999 and 1999.", 300);
    for id in 256..v.bos() {
        let t = v.token_bytes(id);
        assert!(t.iter().filter(|b| b.is_ascii_digit()).count() <= 1, "token {id} holds two digits: {t:?}");
    }
    assert!(!v.merges().is_empty(), "the words around the numbers are still learnt");
}

/// The pair with the LOWEST rank is merged first, and a pair that overlaps itself is merged from the left. Catches plant 3.
#[test]
fn a72_td_encode_merges_the_lowest_rank_first() {
    // merge 0 = "bc", merge 1 = "ab": "abc" is a + bc, never ab + c
    let v = Vocab::from_merges(vec![(98, 99), (97, 98)]).unwrap();
    assert_eq!(v.encode(b"abc"), [97, 256]);
    assert_eq!(v.encode(b"ab"), [257]);
    let v = Vocab::from_merges(vec![(97, 97)]).unwrap();
    assert_eq!(v.encode(b"aaaa"), [256, 256]);
    assert_eq!(v.encode(b"aaa"), [256, 97]);
    assert_eq!(v.encode(b""), Vec::<u32>::new());
    // a list of merges that could not come from a training is refused
    assert!(Vocab::from_merges(vec![(97, 300)]).is_err(), "a token that does not exist yet");
    assert!(Vocab::from_merges(vec![(97, 98), (97, 98)]).is_err(), "the same token twice");
    assert!(Vocab::from_merges(vec![(97, 97), (256, 97), (97, 256)]).is_err(), "aaa twice, from two different pairs");
}

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state >> 33
}

/// `decode(encode(x)) == x` for any bytes, valid UTF-8 or not, and the encoder with a memory gives the same ids. (The other
/// direction, `encode(decode(ids)) == ids`, holds only for ids that an encoding produced: checked at the end.) Catches plant 4.
#[test]
fn a72_td_round_trip_on_arbitrary_bytes() {
    let v = trained(CORPUS, 420);
    assert!(v.merges().len() > 40, "the corpus teaches merges: {}", v.merges().len());
    let mut cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0xFF],
        vec![0xC3],
        b"a\xC3".to_vec(),
        vec![0xE2, 0x82],
        b"\x80\x80abc\xF0\x9F\x98".to_vec(),
        b"the cat \xFF\xFE the dog".to_vec(),
        "h\u{e9}llo w\u{f6}rld \u{f1} \u{4f60}\u{597d} \u{1f600} 12 345\r\n\ttab  ".as_bytes().to_vec(),
        (0..=255u8).collect(),
        (0..=255u8).rev().collect(),
        CORPUS.as_bytes().to_vec(),
        b"   \n\n  \r\n".to_vec(),
        vec![b'a'; 5000],
    ];
    let chunks: [&[u8]; 8] = [b"the ", b"cat", b" dog", "\u{e9}".as_bytes(), "\u{4f60}".as_bytes(), "\u{1f600}".as_bytes(), b"\n", b"42"];
    let mut s = 7u64;
    for i in 0..300 {
        let n = (lcg(&mut s) % 120) as usize;
        let mut x = Vec::with_capacity(n + 8);
        while x.len() < n {
            match i % 3 {
                0 => x.push(lcg(&mut s) as u8),
                1 => x.push(b" abcdefghij.,!\n"[(lcg(&mut s) % 15) as usize]),
                _ => {
                    if lcg(&mut s) % 4 == 0 {
                        x.push(lcg(&mut s) as u8);
                    } else {
                        x.extend_from_slice(chunks[(lcg(&mut s) % 8) as usize]);
                    }
                }
            }
        }
        cases.push(x);
    }
    let mut enc = Encoder::new(&v);
    for x in &cases {
        let ids = v.encode(x);
        assert_eq!(&v.decode(&ids), x, "round trip of {x:?}");
        assert!(ids.iter().all(|&t| t < v.bos()), "a text never gives a control token");
        for _ in 0..2 {
            let mut again = Vec::new();
            enc.encode_into(x, &mut again);
            assert_eq!(again, ids, "the encoder with a memory, {x:?}");
        }
        // the pieces cover the bytes exactly
        let mut joined = Vec::new();
        for_each_piece(x, &mut |p: &[u8]| joined.extend_from_slice(p));
        assert_eq!(&joined, x);
        assert_eq!(v.encode(&v.decode(&ids)), ids);
    }
    // the text of a control token typed in a text is ordinary bytes
    let ids = v.encode(bpe::BOS_TEXT.as_bytes());
    assert!(ids.len() > 1 && !ids.contains(&v.bos()));
}

fn whole_text_pieces(text: &str) -> Vec<Vec<u8>> {
    let chars: Vec<char> = text.chars().collect();
    crate::native::ds2_pretok_split(&chars).into_iter().map(|(a, b)| chars[a..b].iter().collect::<String>().into_bytes()).collect()
}

/// The trainer and the encoder pre-tokenize line by line; the engine pre-tokenizes the whole text. The pieces are the same.
#[test]
fn a72_td_pieces_line_by_line_equal_the_whole_text() {
    let texts = [
        "one line",
        "a\nb",
        "end  \nnext",
        "a\n  b",
        "\n\n",
        " \n ",
        "word\nword\r\nword\rword",
        "x \r\n y",
        "Hi!\n?\n",
        "\u{4f60}\u{597d}\n\u{4e16}\u{754c} ok",
        "12\n34 5",
        "trailing space \n",
        "\n leading",
        "tab\t\n\tsep",
        CORPUS,
    ];
    for t in texts {
        let mut mine: Vec<Vec<u8>> = Vec::new();
        for_each_piece(t.as_bytes(), &mut |p: &[u8]| mine.push(p.to_vec()));
        assert_eq!(mine, whole_text_pieces(t), "text {t:?}");
    }
}

// ------------------------------------------------------------------------------------------------ against the engine

fn engine_tokenizer(v: &Vocab) -> crate::native::Tokenizer {
    let mut b = GgufBuilder::with_capacity(0);
    b.set("general.architecture", Value::S("deepseek2".to_string()));
    for (k, val) in v.gguf_tokenizer_meta() {
        b.set(&k, val);
    }
    let g = b.finish();
    match crate::native::Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => panic!("the engine refuses the exported tokenizer keys: {e}"),
    }
}

fn assert_engine_agrees(v: &Vocab, texts: &[&str]) {
    let tok = engine_tokenizer(v);
    for id in 0..v.bos() {
        assert_eq!(tok.token_bytes(id), v.token_bytes(id), "the bytes of token {id}");
    }
    for t in texts {
        assert_eq!(tok.encode_plain(t), v.encode(t.as_bytes()), "text {t:?}");
    }
}

/// The keys of `gguf_tokenizer_meta` are loaded by the tokenizer of the OWN ENGINE as a `deepseek2` file, and it gives the same ids
/// as `Vocab::encode` on words of the training, on words never seen, on digits, punctuation, other scripts and line ends. This is
/// the engine half of "both tokenize the same way"; the llama.cpp half needs a real exported file (REPORT.md). Catches plant 3.
#[test]
fn a72_td_engine_tokenizer_agrees() {
    let v = trained(CORPUS, 420);
    let texts = [
        "The cat and the dog played with the ball.",
        "the cat",
        " the cat",
        "cats, dogs and a zebra!",
        "Unseenword and anotherunseenword.",
        "numbers 12 345 6789 and 3.14",
        "line one\nline two\r\n\r\nline four",
        "  two spaces  and trailing   ",
        "\"Why are you sad?\" said the cat.",
        "h\u{e9}llo w\u{f6}rld, \u{f1}and\u{fa}",
        "\u{4f60}\u{597d} world \u{65e5}\u{672c}\u{8a9e}",
        "emoji \u{1f600}\u{1f600} end",
        "x = y + 2; // comment",
        "",
        " ",
        "\n",
        CORPUS,
    ];
    assert_engine_agrees(&v, &texts);
    // the hand example too: its merges start with a space, which is where the byte table matters
    assert_engine_agrees(&trained("ab ab ab bc bc abc", 300), &["ab ab abc bc b", "abc", " b", "ab  ab"]);
    assert_engine_agrees(&Vocab::from_merges(vec![(98, 99), (97, 98)]).unwrap(), &["abc", "ab", "abcabc bc"]);
}

/// The exact keys and the shape of their values (what DS-8d writes).
#[test]
fn a72_td_gguf_keys_are_the_deepseek_v2_layout() {
    let v = trained("ab ab ab bc bc abc", 300);
    let meta = v.gguf_tokenizer_meta();
    let get = |k: &str| meta.iter().find(|(n, _)| n == k).map(|(_, x)| x.clone()).unwrap_or_else(|| panic!("key {k} is missing"));
    assert_eq!(get("tokenizer.ggml.model").as_str(), Some("gpt2"));
    assert_eq!(get("tokenizer.ggml.pre").as_str(), Some("deepseek-llm"));
    assert_eq!(get("tokenizer.ggml.bos_token_id").as_u64(), Some(260));
    assert_eq!(get("tokenizer.ggml.eos_token_id").as_u64(), Some(261));
    assert_eq!(get("tokenizer.ggml.add_bos_token").as_bool(), Some(true));
    assert_eq!(get("tokenizer.ggml.add_eos_token").as_bool(), Some(false));
    let tokens: Vec<String> = get("tokenizer.ggml.tokens").as_arr().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect();
    assert_eq!(tokens.len(), 262);
    assert_eq!(tokens[97], "a");
    assert_eq!(tokens[32], "\u{120}", "a space is written as U+0120, as in every GPT-2 vocabulary");
    assert_eq!(tokens[10], "\u{10a}", "a line feed is U+010A");
    assert_eq!(tokens[257], "\u{120}ab");
    assert_eq!(tokens[260], "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>");
    assert_eq!(tokens[261], "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>");
    assert_eq!(tokens.iter().collect::<BTreeSet<_>>().len(), tokens.len(), "no two tokens have the same text");
    let types: Vec<u64> = get("tokenizer.ggml.token_type").as_arr().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
    assert_eq!(types.len(), 262);
    assert!(types[..260].iter().all(|&t| t == 1) && types[260..] == [3, 3]);
    let merges: Vec<String> = get("tokenizer.ggml.merges").as_arr().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect();
    assert_eq!(merges, ["a b", "\u{120} ab", "\u{120} b", "\u{120}b c"]);
    for id in 0..262u32 {
        assert_eq!(v.token_text(id), tokens[id as usize]);
    }
}

// ------------------------------------------------------------------------------------------------ the vocabulary file and its name

/// The vocabulary file loads back equal; cut anywhere, changed anywhere or longer, it is an error (never a panic).
#[test]
fn a72_td_vocabulary_file_round_trip_and_damage() {
    let v = trained(CORPUS, 420);
    let bytes = v.to_bytes();
    assert_eq!(Vocab::from_bytes(&bytes).unwrap(), v);
    for cut in 0..bytes.len() {
        assert!(Vocab::from_bytes(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    for at in 0..bytes.len() {
        let mut b = bytes.clone();
        b[at] ^= 0x10;
        assert!(Vocab::from_bytes(&b).is_err(), "byte {at} changed");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(Vocab::from_bytes(&longer).is_err());
    let dir = tmp_dir("a72-td-vocab");
    let path = dir.path.join("vocab.bin");
    v.save(&path).unwrap();
    assert_eq!(Vocab::load(&path).unwrap(), v);
    assert!(Vocab::load(&dir.path.join("missing.bin")).is_err());
}

/// The hash names the merges and their order, not only how many there are. Catches plant 11.
#[test]
fn a72_td_hash_names_the_merges() {
    let a = Vocab::from_merges(vec![(97, 98)]).unwrap();
    let b = Vocab::from_merges(vec![(98, 97)]).unwrap();
    assert_ne!(a.hash(), b.hash());
    assert_eq!(a.hash(), a.clone().hash());
    let c = Vocab::from_merges(vec![(97, 98), (99, 100)]).unwrap();
    let d = Vocab::from_merges(vec![(99, 100), (97, 98)]).unwrap();
    assert_ne!(c.hash(), d.hash(), "the order of the merges is the ids of the tokens");
    assert_ne!(a.hash(), c.hash());
    assert_ne!(Vocab::from_merges(Vec::new()).unwrap().hash(), a.hash());
}

// ------------------------------------------------------------------------------------------------ the loader

fn docs_of(bytes: &[u8], layout: Layout) -> (Vec<String>, u64) {
    let mut r = DocReader::new(std::io::Cursor::new(bytes.to_vec()), layout);
    let mut out = Vec::new();
    let mut d = Vec::new();
    while r.next_doc(&mut d).unwrap() {
        out.push(String::from_utf8_lossy(&d).into_owned());
    }
    // asking again after the end is still the end
    assert!(!r.next_doc(&mut d).unwrap());
    (out, r.bytes_read())
}

/// The two layouts, on a text shaped like the first bytes of the TinyStories files (separator lines, empty lines after a separator
/// in the V2 files, no separator after the last story) and on paragraphs.
#[test]
fn a72_td_reader_cuts_the_documents() {
    let sample = b"One day.\nSecond line.\n<|endoftext|>\nOnce upon a time.\n<|endoftext|>\n\n\nTom and Lily.\n\"Hi\" said Tom.\n<|endoftext|>\n<|endoftext|>\nLast story, no separator after it.";
    assert_eq!(Layout::detect(sample), Layout::tinystories());
    let (docs, read) = docs_of(sample, Layout::tinystories());
    assert_eq!(docs, ["One day.\nSecond line.", "Once upon a time.", "Tom and Lily.\n\"Hi\" said Tom.", "Last story, no separator after it."]);
    assert_eq!(read, sample.len() as u64);
    let plain = b"Para one\nline two\n\n\n  \nPara two\r\n\r\nPara three";
    assert_eq!(Layout::detect(plain), Layout::BlankLine);
    assert_eq!(docs_of(plain, Layout::BlankLine).0, ["Para one\nline two", "Para two", "Para three"]);
    // a separator inside a line is text, not a boundary
    assert_eq!(docs_of(b"a <|endoftext|> b\n", Layout::tinystories()).0, ["a <|endoftext|> b"]);
    assert_eq!(Layout::detect(b"a <|endoftext|> b\n"), Layout::BlankLine);
    let empties: [&[u8]; 4] = [b"", b"\n\n\n", b"<|endoftext|>\n<|endoftext|>", b"   "];
    for empty in empties {
        assert!(docs_of(empty, Layout::tinystories()).0.is_empty());
        assert!(docs_of(empty, Layout::detect(empty)).0.is_empty());
    }
    // a line longer than the limit is read in parts and nothing is lost
    let mut long = vec![b'x'; MAX_LINE * 2 + 5];
    long.extend_from_slice(b"\n\nend");
    let (docs, read) = docs_of(&long, Layout::BlankLine);
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].len(), MAX_LINE * 2 + 5);
    assert_eq!(docs[1], "end");
    assert_eq!(read, long.len() as u64);
}

/// The held-out choice depends only on the text of the document: a file that grew at the front and at the back keeps every old
/// document on its side. Catches plant 5.
#[test]
fn a72_td_split_is_stable_when_the_file_grows() {
    let dir = tmp_dir("a72-td-split");
    let vocab = stories_vocab();
    let a_text = stories_text(0..200);
    let b_text = format!("A brand new story at the front.\n<|endoftext|>\n{a_text}\n<|endoftext|>\nAnother new story at the back.");
    let (a_txt, b_txt, a_tok, b_tok) = (dir.path.join("a.txt"), dir.path.join("b.txt"), dir.path.join("a.tok"), dir.path.join("b.tok"));
    std::fs::write(&a_txt, &a_text).unwrap();
    std::fs::write(&b_txt, &b_text).unwrap();
    let ha = tokenize_file(&a_txt, &Layout::tinystories(), &vocab, &a_tok, 2000, &mut |_| {}).unwrap();
    let hb = tokenize_file(&b_txt, &detect_layout(&b_txt).unwrap(), &vocab, &b_tok, 2000, &mut |_| {}).unwrap();
    assert_eq!(ha.train_docs + ha.held_docs, 200);
    assert_eq!(hb.train_docs + hb.held_docs, 202);
    assert_eq!(ha.source_bytes, a_text.len() as u64);
    // 20% of 200: far from 0 and from 200 (the exact number is whatever the hashes say)
    assert!((10..=80).contains(&ha.held_docs), "held-out documents: {}", ha.held_docs);
    let set = |path: &std::path::Path, split: Split| part_docs(path, &vocab, split).into_iter().collect::<BTreeSet<Vec<u8>>>();
    let (held_a, held_b, train_a, train_b) = (set(&a_tok, Split::HeldOut), set(&b_tok, Split::HeldOut), set(&a_tok, Split::Train), set(&b_tok, Split::Train));
    assert_eq!(held_a.len() + train_a.len(), 200, "the 200 stories are different texts");
    assert!(held_a.is_subset(&held_b), "a held-out story left the held-out part when the file grew");
    assert!(train_a.is_subset(&train_b), "a training story left the training part when the file grew");
    assert!(held_a.is_disjoint(&train_a));
    // every story is in the file, byte for byte
    for i in 0..200 {
        let s = story(i).into_bytes();
        assert!(held_a.contains(&s) || train_a.contains(&s), "story {i} is missing");
        assert_eq!(held_a.contains(&s), is_held_out(&s, 2000), "story {i} is on the side its hash says");
    }
    // the rule itself: nothing at 0, everything at 10 000, and a larger share only ADDS documents
    for i in 0..200 {
        let s = story(i).into_bytes();
        assert!(!is_held_out(&s, 0) && is_held_out(&s, 10_000));
        assert!(!is_held_out(&s, 500) || is_held_out(&s, 2000));
    }
    // the vocabulary trainer never sees a held-out document: with everything held out it learns nothing
    let o = VocabOptions { vocab_size: 280, min_count: 2, max_bytes: 0, heldout_per_10k: 10_000 };
    assert!(train_vocab(&a_txt, &Layout::tinystories(), &o, &mut |_| {}).unwrap().merges().is_empty());
    let o = VocabOptions { heldout_per_10k: 0, ..o };
    assert_eq!(train_vocab(&a_txt, &Layout::tinystories(), &o, &mut |_| {}).unwrap().merges().len(), 280 - 258);
}

// ------------------------------------------------------------------------------------------------ the token file

fn small_token_file(dir: &std::path::Path, name: &str, vocab: &Vocab, stories: usize, per_10k: u32) -> std::path::PathBuf {
    let txt = dir.join(format!("{name}.txt"));
    let tok = dir.join(format!("{name}.tok"));
    std::fs::write(&txt, stories_text(0..stories)).unwrap();
    tokenize_file(&txt, &Layout::tinystories(), vocab, &tok, per_10k, &mut |_| {}).unwrap();
    assert!(!dir.join(format!("{name}.tok.held.tmp")).exists(), "the second file of the writer is removed");
    tok
}

/// A token file opens only with the vocabulary that made it. Catches plant 6 (and plant 11, through the hash).
#[test]
fn a72_td_token_file_refuses_another_vocabulary() {
    let dir = tmp_dir("a72-td-refuse");
    let v1 = Vocab::from_merges(vec![(97, 98)]).unwrap();
    let v2 = Vocab::from_merges(vec![(98, 97)]).unwrap(); // the same size, other tokens
    let v3 = stories_vocab(); // another size
    let tok = small_token_file(&dir.path, "s", &v1, 12, 1000);
    assert!(TokenFile::open(&tok, &v1).is_ok());
    for other in [&v2, &v3] {
        match TokenFile::open(&tok, other) {
            Ok(_) => panic!("a token file opened with another vocabulary"),
            Err(e) => assert!(e.contains("another vocabulary"), "{e}"),
        }
    }
    // the writer refuses an id the vocabulary does not have, and a share above the whole
    let mut w = TokenFileWriter::create(&dir.path.join("w.tok"), &v1, 0).unwrap();
    assert!(w.push_doc(&[5, 256], false).is_ok());
    assert!(w.push_doc(&[9999], false).is_err());
    assert!(TokenFileWriter::create(&dir.path.join("x.tok"), &v1, 10_001).is_err());
    // a file whose writer never finished has an empty header: it does not open
    drop(w);
    assert!(TokenFile::open(&dir.path.join("w.tok"), &v1).is_err());
}

/// A token file that was cut, that is longer, or whose header lies is an error at `open`, never a panic; a changed token is found by
/// `verify`. Catches plant 7.
#[test]
fn a72_td_truncated_token_file_is_an_error_never_a_panic() {
    let dir = tmp_dir("a72-td-trunc");
    let v = Vocab::from_merges(vec![(97, 98)]).unwrap();
    let tok = small_token_file(&dir.path, "s", &v, 12, 2500);
    let bytes = std::fs::read(&tok).unwrap();
    let mut whole = TokenFile::open(&tok, &v).unwrap();
    let head = whole.header().clone();
    assert_eq!(head.width, 2);
    assert_eq!(bytes.len() as u64, HEADER_LEN as u64 + 2 * (head.train_tokens + head.held_tokens));
    assert!(head.train_tokens > 100, "the test needs some data: {}", head.train_tokens);
    whole.verify().unwrap();
    drop(whole);
    let probe = dir.path.join("probe.tok");
    let open_of = |b: &[u8]| {
        std::fs::write(&probe, b).unwrap();
        TokenFile::open(&probe, &v)
    };
    assert!(open_of(&bytes).is_ok());
    for cut in [0, 1, 7, 8, 64, HEADER_LEN - 1, HEADER_LEN, HEADER_LEN + 1, bytes.len() / 2, bytes.len() - 2, bytes.len() - 1] {
        assert!(open_of(&bytes[..cut]).is_err(), "a file cut at {cut} opened");
    }
    let mut longer = bytes.clone();
    longer.extend_from_slice(&[0, 0]);
    assert!(open_of(&longer).is_err(), "a longer file opened");
    // headers that lie: a count that overflows, a count one too large, a token width that does not exist, another magic
    let with = |at: usize, new: &[u8]| {
        let mut b = bytes.clone();
        b[at..at + new.len()].copy_from_slice(new);
        b
    };
    assert!(open_of(&with(56, &u64::MAX.to_le_bytes())).is_err());
    assert!(open_of(&with(64, &u64::MAX.to_le_bytes())).is_err());
    assert!(open_of(&with(56, &(head.train_tokens + 1).to_le_bytes())).is_err());
    assert!(open_of(&with(12, &3u32.to_le_bytes())).is_err());
    assert!(open_of(&with(0, b"BTDTOK99")).is_err());
    assert!(open_of(&with(20, &10_001u32.to_le_bytes())).is_err());
    // one token changed (the first BOS, 257, becomes 256): the file opens, `verify` says it is damaged
    assert_eq!((bytes[HEADER_LEN], bytes[HEADER_LEN + 1]), (1, 1), "the first token is BOS = 257");
    let mut changed = open_of(&with(HEADER_LEN, &[0])).unwrap();
    assert!(changed.verify().is_err());
    drop(changed);
    // a token outside the vocabulary (0xFFFF) is an error when it is read
    let mut wild = open_of(&with(HEADER_LEN, &[0xFF, 0xFF])).unwrap();
    let mut out = Vec::new();
    assert!(wild.read(Split::Train, 0, 4, &mut out).is_err());
    drop(wild);
    // reads outside a part are errors
    let mut f = open_of(&bytes).unwrap();
    assert!(f.read(Split::Train, head.train_tokens, 1, &mut out).is_err());
    assert!(f.read(Split::HeldOut, 0, head.held_tokens as usize + 1, &mut out).is_err());
    assert!(f.read(Split::Train, u64::MAX, 2, &mut out).is_err());
    out.clear();
    f.read(Split::Train, head.train_tokens - 1, 1, &mut out).unwrap();
    assert_eq!(out, [v.eos()], "the training part ends with the EOS of its last document");
}

/// The stream of a part is BOS, document, EOS, ...; the counts of the header are the counts of the file.
#[test]
fn a72_td_token_stream_marks_the_documents() {
    let dir = tmp_dir("a72-td-stream");
    let v = stories_vocab();
    let tok = small_token_file(&dir.path, "s", &v, 40, 2500);
    let mut f = TokenFile::open(&tok, &v).unwrap();
    f.verify().unwrap();
    let head = f.header().clone();
    let (train, held) = (part_docs(&tok, &v, Split::Train), part_docs(&tok, &v, Split::HeldOut));
    assert_eq!((train.len() as u64, held.len() as u64), (head.train_docs, head.held_docs));
    assert_eq!(head.train_docs + head.held_docs, 40);
    assert!(head.held_docs > 0 && head.train_docs > 0, "both parts have stories: {} and {}", head.train_docs, head.held_docs);
    assert_eq!(head.vocab_size as usize, v.len());
    assert_eq!(head.vocab_hash, v.hash());
    assert_eq!(head.heldout_per_10k, 2500);
    // the stories of each part, in the order of the file
    let mut want_train = Vec::new();
    let mut want_held = Vec::new();
    for i in 0..40 {
        let s = story(i).into_bytes();
        if is_held_out(&s, 2500) {
            want_held.push(s);
        } else {
            want_train.push(s);
        }
    }
    assert_eq!(train, want_train);
    assert_eq!(held, want_held);
}

// ------------------------------------------------------------------------------------------------ the batches

/// Window `k` is the tokens `k*seq ..= k*seq + seq`: inputs the first `seq`, targets the same moved by one. Catches plant 10.
#[test]
fn a72_td_batches_pack_and_shift() {
    let dir = tmp_dir("a72-td-pack");
    let v = stories_vocab();
    let tok = small_token_file(&dir.path, "s", &v, 30, 0);
    let all = part(&tok, &v, Split::Train);
    let (seq, batch) = (7usize, 4usize);
    let windows = (all.len() - 1) / seq;
    assert!(windows > 20, "the test wants more than a few windows: {windows}");
    let mut b = Batches::in_order(TokenFile::open(&tok, &v).unwrap(), Split::Train, seq, batch).unwrap();
    assert_eq!(b.windows(), windows as u64);
    assert_eq!(b.batches_per_epoch(), windows.div_ceil(batch) as u64);
    let mut k = 0usize;
    let mut n_batches = 0;
    while let Some(x) = b.next_batch().unwrap() {
        n_batches += 1;
        assert_eq!(x.seq, seq);
        assert_eq!(x.rows, batch.min(windows - k));
        assert_eq!((x.inputs.len(), x.targets.len()), (x.rows * seq, x.rows * seq));
        for r in 0..x.rows {
            assert_eq!(&x.inputs[r * seq..(r + 1) * seq], &all[k * seq..k * seq + seq], "inputs of window {k}");
            assert_eq!(&x.targets[r * seq..(r + 1) * seq], &all[k * seq + 1..k * seq + seq + 1], "targets of window {k}");
            k += 1;
        }
    }
    assert_eq!(k, windows);
    assert_eq!(n_batches, windows.div_ceil(batch));
    assert!(b.next_batch().unwrap().is_none(), "after the end it stays at the end");
    // the same through the Iterator
    let rows: usize = Batches::in_order(TokenFile::open(&tok, &v).unwrap(), Split::Train, seq, batch).unwrap().map(|x| x.unwrap().rows).sum();
    assert_eq!(rows, windows);
    // sizes that make no sense, and a part with no whole window
    assert!(Batches::in_order(TokenFile::open(&tok, &v).unwrap(), Split::Train, 0, 4).is_err());
    assert!(Batches::in_order(TokenFile::open(&tok, &v).unwrap(), Split::Train, 4, 0).is_err());
    assert!(Batches::in_order(TokenFile::open(&tok, &v).unwrap(), Split::HeldOut, 4, 1).is_err(), "nothing was held out");
    assert!(Batches::in_order(TokenFile::open(&tok, &v).unwrap(), Split::Train, all.len(), 1).is_err());
    assert!(Batches::shuffled(TokenFile::open(&tok, &v).unwrap(), Split::Train, seq, windows + 1, 1).is_err());
}

/// The order of an epoch is a permutation drawn from the seed and the epoch; the batches follow it; a saved position continues with
/// the same batches. Catches plant 8.
#[test]
fn a72_td_shuffled_batches_follow_the_seed() {
    // the order itself
    let n = 50u64;
    let o = epoch_order(n, 42, 0);
    let mut sorted = o.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n as u32).collect::<Vec<_>>(), "every window once");
    assert_ne!(o, sorted, "the order is shuffled");
    assert_eq!(o, epoch_order(n, 42, 0), "the same seed, the same order");
    assert_ne!(o, epoch_order(n, 43, 0), "another seed, another order");
    assert_ne!(o, epoch_order(n, 42, 1), "another epoch, another order");
    assert_eq!(epoch_order(1, 9, 0), [0]);

    let dir = tmp_dir("a72-td-shuffle");
    let v = stories_vocab();
    let tok = small_token_file(&dir.path, "s", &v, 30, 0);
    let all = part(&tok, &v, Split::Train);
    let (seq, batch) = (5usize, 3usize);
    let windows = (all.len() - 1) / seq;
    let per_epoch = windows / batch;
    let open = |seed: u64| Batches::shuffled(TokenFile::open(&tok, &v).unwrap(), Split::Train, seq, batch, seed).unwrap();
    let take = |b: &mut Batches, n: usize| (0..n).map(|_| b.next_batch().unwrap().expect("shuffled batches never end")).collect::<Vec<Batch>>();
    let total = 2 * per_epoch + 3;
    let mut a = open(42);
    assert_eq!(a.batches_per_epoch(), per_epoch as u64);
    let got = take(&mut a, total);
    assert_eq!(a.position(), (2, 3 * batch as u64), "two whole epochs and three batches");
    // every batch is the windows the order of its epoch names
    for (i, x) in got.iter().enumerate() {
        let order = epoch_order(windows as u64, 42, (i / per_epoch) as u64);
        for r in 0..batch {
            let w = order[(i % per_epoch) * batch + r] as usize;
            assert_eq!(&x.inputs[r * seq..(r + 1) * seq], &all[w * seq..w * seq + seq], "batch {i} row {r}");
            assert_eq!(&x.targets[r * seq..(r + 1) * seq], &all[w * seq + 1..w * seq + seq + 1], "batch {i} row {r}");
        }
    }
    assert_eq!(take(&mut open(42), total), got, "the same seed gives the same batches");
    assert_ne!(take(&mut open(43), total), got, "another seed gives other batches");
    // resume: a new reader set to a saved position continues with the same batches
    for stop in [0, 1, per_epoch - 1, per_epoch, per_epoch + 2] {
        let mut first = open(42);
        take(&mut first, stop);
        let (epoch, cursor) = first.position();
        let mut second = open(42);
        second.set_position(epoch, cursor).unwrap();
        assert_eq!(take(&mut second, 5), got[stop..stop + 5], "resumed after {stop} batches");
    }
    assert!(open(42).set_position(0, windows as u64 + 1).is_err());
}

// ------------------------------------------------------------------------------------------------ a real file

/// The whole path on a real text (never part of the normal run). Environment:
///   BURITI_TD_TEXT   the text file (for example TinyStories-valid.txt)
///   BURITI_TD_OUT    a folder for the vocabulary and the token file (they are left there)
///   BURITI_TD_VOCAB  the vocabulary size (default 4096)
///   BURITI_TD_MAX_MB read at most this many MiB for the vocabulary (default 16; 0 = all)
/// It prints the numbers and checks: the round trip and the agreement with the engine's tokenizer on the first 300 documents, the
/// checksum of the token file, the vocabulary file, and one batch.
#[test]
#[ignore]
fn a72_td_real_text_file() {
    let Ok(text) = std::env::var("BURITI_TD_TEXT") else {
        println!("set BURITI_TD_TEXT (and BURITI_TD_OUT) to run this test");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("BURITI_TD_OUT").expect("set BURITI_TD_OUT to a folder"));
    std::fs::create_dir_all(&out).unwrap();
    let size: usize = std::env::var("BURITI_TD_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let max_mb: u64 = std::env::var("BURITI_TD_MAX_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let text = std::path::PathBuf::from(text);
    let layout = detect_layout(&text).unwrap();
    println!("layout: {layout:?}");
    let t0 = std::time::Instant::now();
    let o = VocabOptions { vocab_size: size, min_count: 2, max_bytes: max_mb << 20, heldout_per_10k: 100 };
    let vocab = train_vocab(&text, &layout, &o, &mut |_| {}).unwrap();
    println!("vocabulary: {} tokens ({} merges) in {:.1} s", vocab.len(), vocab.merges().len(), t0.elapsed().as_secs_f64());
    for (i, &(a, b)) in vocab.merges().iter().take(20).enumerate() {
        println!("  merge {i}: {:?} + {:?}", String::from_utf8_lossy(vocab.token_bytes(a)), String::from_utf8_lossy(vocab.token_bytes(b)));
    }
    let vocab_path = out.join("tiny-vocab.bin");
    vocab.save(&vocab_path).unwrap();
    assert_eq!(Vocab::load(&vocab_path).unwrap(), vocab);
    let hash: String = vocab.hash().iter().map(|b| format!("{b:02x}")).collect();
    println!("vocabulary hash: {hash}");

    let t1 = std::time::Instant::now();
    let tok_path = out.join("tiny-tokens.bin");
    let head = tokenize_file(&text, &layout, &vocab, &tok_path, 100, &mut |_| {}).unwrap();
    let secs = t1.elapsed().as_secs_f64();
    let tokens = head.train_tokens + head.held_tokens;
    println!("token file: {} bytes of text, {} + {} documents, {} + {} tokens, {:.2} bytes per token, {:.1} s ({:.1} MiB/s)", head.source_bytes, head.train_docs, head.held_docs, head.train_tokens, head.held_tokens, head.source_bytes as f64 / tokens.max(1) as f64, secs, head.source_bytes as f64 / (1 << 20) as f64 / secs.max(1e-9));
    let mut f = TokenFile::open(&tok_path, &vocab).unwrap();
    f.verify().unwrap();
    assert!(TokenFile::open(&tok_path, &Vocab::from_merges(Vec::new()).unwrap()).is_err());

    // the first documents: round trip, and the same ids as the tokenizer of the engine reading the exported keys
    let tok = engine_tokenizer(&vocab);
    let mut docs = DocReader::new(std::io::BufReader::new(std::fs::File::open(&text).unwrap()), layout.clone());
    let mut doc = Vec::new();
    let mut checked = 0;
    while checked < 300 && docs.next_doc(&mut doc).unwrap() {
        let ids = vocab.encode(&doc);
        assert_eq!(vocab.decode(&ids), doc, "round trip of document {checked}");
        if let Ok(s) = std::str::from_utf8(&doc) {
            assert_eq!(tok.encode_plain(s), ids, "the engine tokenizes document {checked} differently");
        }
        checked += 1;
    }
    println!("{checked} documents: round trip and engine tokenizer agree");

    let mut b = Batches::shuffled(TokenFile::open(&tok_path, &vocab).unwrap(), Split::Train, 128, 8, 1).unwrap();
    let x = b.next_batch().unwrap().unwrap();
    println!("{} windows of 128 tokens; first row: {:?}", b.windows(), String::from_utf8_lossy(&vocab.decode(&x.inputs[..128])));
    if head.held_tokens > 129 {
        let n = Batches::in_order(TokenFile::open(&tok_path, &vocab).unwrap(), Split::HeldOut, 128, 8).unwrap().count();
        println!("{n} held-out batches");
    }
}
