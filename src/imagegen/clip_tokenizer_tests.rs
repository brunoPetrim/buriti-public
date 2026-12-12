//! Tests of the CLIP tokenizer: a synthetic vocabulary (always runs), the real SD-Turbo files (runs when
//! the folder exists; `BURITI_TEST_CLIP_DIR` overrides the default), a slow independent merge loop, and
//! malformed input. Planted bugs (`BURITI_PLANT=merge_order|no_endw|pad|trunc76`) must fail them.

use super::*;
use std::path::PathBuf;

/// A tiny but structurally real vocabulary: 256 byte characters, the same with `</w>`, the merged
/// pieces, then BOS and EOS. `merges` are in rank order.
fn synthetic(merges: &[(&str, &str)], pad: u32) -> ClipTokenizer {
    let enc = bytes_to_unicode();
    let mut names: Vec<String> = Vec::new();
    for c in &enc {
        names.push(c.to_string());
    }
    for c in &enc {
        names.push(format!("{c}</w>"));
    }
    let mut merge_text = String::from("#version: 0.2\n");
    for (a, b) in merges {
        names.push(format!("{a}{b}"));
        merge_text.push_str(&format!("{a} {b}\n"));
    }
    names.push("<|startoftext|>".into());
    names.push("<|endoftext|>".into());
    // ids are positions, but the specials must be 49406/49407: build the JSON by hand
    let mut json = String::from("{");
    for (i, n) in names.iter().enumerate() {
        let id = if n == "<|startoftext|>" {
            BOS_ID as usize
        } else if n == "<|endoftext|>" {
            EOS_ID as usize
        } else {
            i
        };
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!("{}:{}", serde_json::to_string(n).unwrap(), id));
    }
    json.push('}');
    ClipTokenizer::from_strings(&json, &merge_text, pad).unwrap()
}

fn id_of(t: &ClipTokenizer, piece: &str) -> u32 {
    t.vocab[piece]
}

#[test]
fn synthetic_bpe_follows_rank_and_end_of_word() {
    // "cat": a t</w> (rank 0) first, then c at</w> (rank 1); a different order would give c a + t</w>
    let t = synthetic(&[("a", "t</w>"), ("c", "at</w>"), ("c", "a")], 0);
    assert_eq!(t.tokenize("cat"), vec![id_of(&t, "cat</w>")]);
    // "ca" alone: the end-of-word marker lives on the LAST character, so c a</w> has no merge
    assert_eq!(t.tokenize("ca"), vec![id_of(&t, "c"), id_of(&t, "a</w>")]);
    // inside a longer word the a has no marker, so only (c,a) applies
    assert_eq!(t.tokenize("cab"), vec![id_of(&t, "ca"), id_of(&t, "b</w>")]);
    // lower rank wins when two merges compete: with (c,a) first, "cat" becomes ca + t</w>
    let u = synthetic(&[("c", "a"), ("a", "t</w>")], 0);
    assert_eq!(u.tokenize("cat"), vec![id_of(&u, "ca"), id_of(&u, "t</w>")]);
}

#[test]
fn synthetic_encode_layout_pad_and_truncation() {
    let t = synthetic(&[("a", "t</w>")], 0);
    let e = t.encode("");
    assert_eq!(e.len(), CONTEXT);
    assert_eq!((e[0], e[1], e[2]), (BOS_ID, EOS_ID, 0));
    assert!(e[2..].iter().all(|&i| i == 0), "pad id of SD 2.x is 0");
    let e1 = synthetic(&[], 49407).encode("");
    assert!(e1[2..].iter().all(|&i| i == 49407), "pad id of SD 1.x is the EOS id");
    // 200 one-token words: BOS + 75 + EOS, no padding, the cut keeps the EOS at index 76
    let long = "b ".repeat(200);
    let e = t.encode(&long);
    assert_eq!(e.len(), CONTEXT);
    assert_eq!(e[0], BOS_ID);
    assert_eq!(e[CONTEXT - 1], EOS_ID);
    assert!(e[1..CONTEXT - 1].iter().all(|&i| i == id_of(&t, "b</w>")));
    // exactly 75 tokens fit without cut
    let e = t.encode(&"b ".repeat(75));
    assert_eq!(e[75], id_of(&t, "b</w>"));
    assert_eq!(e[76], EOS_ID);
    // 76 tokens lose the last one
    let e = t.encode(&"b ".repeat(76));
    assert_eq!(e[76], EOS_ID);
    assert_eq!(ClipTokenizer::eos_index(&e), 76);
}

#[test]
fn splitting_follows_the_clip_pattern() {
    let w = |s: &str| split_words(&clean_text(s));
    assert_eq!(w("Don't stop"), vec!["don", "'t", "stop"]);
    assert_eq!(w("it's a dog's life"), vec!["it", "'s", "a", "dog", "'s", "life"]);
    assert_eq!(w("we'll see, they've left"), vec!["we", "'ll", "see", ",", "they", "'ve", "left"]);
    // digits are one token each; punctuation runs stay together
    assert_eq!(w("year 2024!!"), vec!["year", "2", "0", "2", "4", "!!"]);
    // a quote after punctuation is part of the punctuation run (greedy class), as in the regex
    assert_eq!(w("hi!'s"), vec!["hi", "!'", "s"]);
    // whitespace and entities
    assert_eq!(w("  a \t\n b  "), vec!["a", "b"]);
    assert_eq!(w("tom &amp; jerry"), vec!["tom", "&", "jerry"]);
    assert_eq!(w("&amp;lt;"), vec!["<"], "unescaped twice, as basic_clean does");
    assert_eq!(w("a&b"), vec!["a", "&", "b"]);
    // the special-token strings are NOT recognised: they split like any text
    assert_eq!(w("<|endoftext|>"), vec!["<|", "endoftext", "|>"]);
    assert_eq!(w("<|startoftext|>x"), vec!["<|", "startoftext", "|>", "x"]);
}

#[test]
fn user_text_never_becomes_a_special_token() {
    let t = synthetic(&[], 0);
    let e = t.encode("<|startoftext|> hi <|endoftext|> there");
    assert_eq!(e.iter().filter(|&&i| i == BOS_ID).count(), 1);
    assert_eq!(e.iter().filter(|&&i| i == EOS_ID).count(), 1);
    assert_eq!(e[0], BOS_ID);
}

#[test]
fn malformed_files_are_errors_not_panics() {
    let good_vocab = {
        let t = synthetic(&[("a", "b")], 0);
        let mut m: Vec<(&String, &u32)> = t.vocab.iter().collect();
        m.sort();
        serde_json::to_string(&t.vocab).unwrap()
    };
    let merges = "#version: 0.2\na b\n";
    assert!(ClipTokenizer::from_strings(&good_vocab, merges, 0).is_ok());
    assert!(ClipTokenizer::from_strings("not json", merges, 0).is_err());
    assert!(ClipTokenizer::from_strings("{}", merges, 0).is_err());
    assert!(ClipTokenizer::from_strings("[1,2]", merges, 0).is_err());
    assert!(ClipTokenizer::from_strings(&good_vocab, "", 0).is_err());
    assert!(ClipTokenizer::from_strings(&good_vocab, "#version: 0.2\n", 0).is_err(), "too few merges");
    assert!(ClipTokenizer::from_strings(&good_vocab, "#version: 0.2\na b c\n", 0).is_err());
    assert!(ClipTokenizer::from_strings(&good_vocab, "#version: 0.2\nab\n", 0).is_err());
    // an id out of range
    let bad = good_vocab.replacen(":49406", ":4940600", 1);
    assert!(ClipTokenizer::from_strings(&bad, merges, 0).is_err());
    assert!(ClipTokenizer::from_files(Path::new("/no/such/vocab.json"), Path::new("/no/such/merges.txt"), 0).is_err());
}

/// Independent slow reference: apply the merges in rank order, each one to the whole word until no
/// occurrence is left. Shares no code with `bpe` (no pair search, no rank lookup).
fn naive_bpe(merges: &[(String, String)], enc: &[char], word: &str) -> Vec<String> {
    let mut s: Vec<String> = word.bytes().map(|b| enc[b as usize].to_string()).collect();
    let n = s.len();
    s[n - 1] = format!("{}</w>", s[n - 1]);
    for (a, b) in merges {
        loop {
            let pos = (0..s.len().saturating_sub(1)).find(|&i| &s[i] == a && &s[i + 1] == b);
            match pos {
                Some(i) => {
                    let joined = format!("{}{}", s[i], s[i + 1]);
                    s[i] = joined;
                    s.remove(i + 1);
                }
                None => break,
            }
        }
    }
    s
}

#[test]
fn synthetic_matches_the_naive_reference() {
    let pairs = [("a", "t</w>"), ("c", "at</w>"), ("c", "a"), ("o", "o"), ("oo", "o"), ("b", "oo")];
    let t = synthetic(&pairs, 0);
    let owned: Vec<(String, String)> = pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    let enc = bytes_to_unicode();
    for w in ["cat", "cab", "ooo", "oooo", "boo", "booo", "boooo", "atc", "cacat", "a", "cc"] {
        assert_eq!(t.bpe(w), naive_bpe(&owned, &enc, w), "word {w}");
    }
}

fn real_dir() -> Option<PathBuf> {
    let d = std::env::var("BURITI_TEST_CLIP_DIR").unwrap_or_else(|_| "sd-turbo-tokenizer".into());
    let p = PathBuf::from(d);
    (p.join("vocab.json").exists() && p.join("merges.txt").exists()).then_some(p)
}

fn real(pad: u32) -> Option<(ClipTokenizer, Vec<(String, String)>)> {
    let d = real_dir()?;
    let t = ClipTokenizer::from_files(&d.join("vocab.json"), &d.join("merges.txt"), pad).unwrap();
    let text = std::fs::read_to_string(d.join("merges.txt")).unwrap();
    let merges = text
        .lines()
        .skip(1)
        .take(t.vocab.len() - 514)
        .map(|l| {
            let (a, b) = l.split_once(' ').unwrap();
            (a.to_string(), b.to_string())
        })
        .collect();
    Some((t, merges))
}

fn padded(ids: &[u32], pad: u32) -> Vec<u32> {
    let mut v = ids.to_vec();
    v.resize(CONTEXT, pad);
    v
}

#[test]
fn real_vocab_known_prompts() {
    let Some((t, _)) = real(0) else {
        eprintln!("skipped: the SD-Turbo tokenizer files are not present");
        return;
    };
    // Expected ids: the published CLIP ids of these words (the vocabulary entry of each whole word is
    // `word</w>`; 320 = "a</w>", 1125 = "photo</w>", 539 = "of</w>", 2368 = "cat</w>"). Derivation of
    // the merges that build "cat", from merges.txt (rank in brackets): c a t</w> -> [24] a t</w> ->
    // c at</w> -> [1856] c at</w> -> cat</w>; "hello": h e l l o</w> -> [32] e l -> [314] el l ->
    // [2000] ell o</w> -> [2794] h ello</w> -> hello</w>; "photo": [19] t o</w>, [94] h o, [304] p ho,
    // [613] pho to</w>; "world": [11] o r, [129] w or, [218] l d</w>, [490] wor ld</w>.
    assert_eq!(t.encode("a photo of a cat"), padded(&[49406, 320, 1125, 539, 320, 2368, 49407], 0));
    assert_eq!(t.encode("hello world"), padded(&[49406, 3306, 1002, 49407], 0));
    assert_eq!(t.encode("Hello   WORLD"), t.encode("hello world"), "case and spaces are normalised");
    assert_eq!(t.encode(""), padded(&[49406, 49407], 0));
    assert_eq!(
        t.encode("a photo of an astronaut riding a horse on mars"),
        padded(&[49406, 320, 1125, 539, 550, 18376, 6765, 320, 4558, 525, 7496, 49407], 0)
    );
    // contraction and punctuation: don | 't</w> ; the "!" is the single-character token (id 0 as "!</w>" differs)
    assert_eq!(t.tokenize("don't"), vec![847, 713]);
    assert_eq!(t.tokenize("2024"), vec![t.vocab["2</w>"], t.vocab["0</w>"], t.vocab["2</w>"], t.vocab["4</w>"]]);
    // the pad id of SD 1.x
    assert_eq!(real(49407).unwrap().0.encode("")[2], 49407);
}

#[test]
fn real_vocab_pieces_exist_for_every_byte() {
    let Some((t, _)) = real(0) else { return };
    for b in 0..=255u8 {
        let c = t.byte_enc[b as usize].to_string();
        assert!(t.vocab.contains_key(&c), "byte {b}");
        assert!(t.vocab.contains_key(&format!("{c}</w>")), "byte {b} with </w>");
    }
}

#[test]
fn real_vocab_special_text_stays_text_and_long_prompts_truncate() {
    let Some((t, _)) = real(0) else { return };
    let e = t.encode("<|endoftext|> a <|startoftext|>");
    assert_eq!(e.iter().filter(|&&i| i == EOS_ID).count(), 1, "only the final EOS");
    assert_eq!(e.iter().filter(|&&i| i == BOS_ID).count(), 1);
    assert!(t.tokenize("<|endoftext|>").len() > 1);
    let long = "a photo of a cat ".repeat(40);
    let e = t.encode(&long);
    assert_eq!(e.len(), 77);
    assert_eq!(e[0], BOS_ID);
    assert_eq!(e[76], EOS_ID);
    assert_eq!(e[75], 2368, "token 75 is the 15th \"cat\" of the repeated phrase");
}

#[test]
fn real_vocab_matches_the_naive_reference_on_a_corpus() {
    let Some((t, merges)) = real(0) else { return };
    let enc = bytes_to_unicode();
    let text = "the quick brown fox jumps over the lazy dog antidisestablishmentarianism pneumonoultramicroscopic \
        a beautiful oil painting of a lighthouse at sunset, highly detailed, 8k, trending on artstation \
        cafe café naïve résumé über straße ñandú 日本語のテキスト 你好世界 привет мир مرحبا שלום \
        emoji 😀🎨 mixed🚀text don't can't won't we'll they've it's i'm she'd \
        UPPERCASE MiXeD cAsE aaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbbb !!!!!!!!!!!!!!!! ?!?!?! (((())))) \
        http://example.com/path?x=1&y=2 user-at-example.org 3.14159 1,000,000 -42 #hashtag @mention \
        supercalifragilisticexpialidocious floccinaucinihilipilification zzzzzzzzzzzzzzzzzzzzzzzzz \
        astronaut riding a horse on mars cinematic photograph portrait of an old fisherman \
        cyberpunk city neon rain reflections wet street night photography";
    let mut words = 0;
    for w in split_words(&clean_text(text)) {
        assert_eq!(t.bpe(&w), naive_bpe(&merges, &enc, &w), "word {w:?}");
        words += 1;
    }
    assert!(words > 100);
    // pseudo-random byte soup: still equal, and every piece found in the vocabulary
    let mut x = 12345u64;
    for _ in 0..300 {
        let mut s = String::new();
        for _ in 0..(3 + (x % 12)) {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let c = char::from_u32(0x61 + ((x >> 33) % 26) as u32).unwrap();
            s.push(c);
        }
        assert_eq!(t.bpe(&s), naive_bpe(&merges, &enc, &s), "word {s:?}");
        for p in t.bpe(&s) {
            assert!(t.vocab.contains_key(&p));
        }
    }
}
