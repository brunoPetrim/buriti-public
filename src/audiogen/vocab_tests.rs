//! Tests of the phoneme vocabulary (`vocab.json`) and the way a phoneme string becomes the ids of the graph.

use super::vocab::{Vocab, END_ID, PAD_ID};

/// A vocabulary shaped like the real one: the letters of the Latin alphabet (a = 43 ... z = 68), the space (16), the
/// punctuation the front end writes (`; : , . ! ? …`, with the ellipsis on id 10 as in the real file), and a few IPA letters.
pub(super) fn test_vocab() -> Vocab {
    let mut m = serde_json::Map::new();
    for (i, c) in ('a'..='z').enumerate() {
        m.insert(c.to_string(), serde_json::json!(43 + i as i64));
    }
    for (c, id) in [(" ", 16), (";", 1), (":", 2), (",", 3), (".", 4), ("!", 5), ("?", 6), ("…", 10), ("ˈ", 156), ("ʃ", 131), ("æ", 72), ("ʊ", 135), ("ɾ", 125), ("(", 12), (")", 13)] {
        m.insert(c.to_string(), serde_json::json!(id));
    }
    Vocab::from_json(&serde_json::Value::Object(m).to_string()).unwrap()
}

/// Same vocabulary without the two brackets (the real Kitten one has them; the rule `( ) -> ,` is for files that do not).
fn vocab_without_brackets() -> Vocab {
    let mut m = serde_json::Map::new();
    for (c, id) in [("a", 43), ("b", 44), (",", 3), (" ", 16)] {
        m.insert(c.to_string(), serde_json::json!(id));
    }
    Vocab::from_json(&serde_json::Value::Object(m).to_string()).unwrap()
}

/// The graph input is `[0] + ids + [10] + [0]` (plant 10 leaves the padding out).
pub(super) fn check_token_padding() {
    let v = test_vocab();
    let e = v.encode("ab");
    assert_eq!(e.ids, vec![PAD_ID, 43, 44, END_ID, PAD_ID]);
    assert_eq!(e.ids.len(), 2 + 3);
    let empty = v.encode("");
    assert_eq!(empty.ids, vec![0, 10, 0], "an empty phoneme string still has the three padding ids");
}

#[test]
fn a40_tts_the_input_ids_are_padded_like_the_vendor_does() {
    check_token_padding();
}

/// Characters that the vocabulary does not know are dropped AND counted (plant 2: dropped without a count).
pub(super) fn check_dropped_counted() {
    let v = test_vocab();
    let e = v.encode("a\u{436}b \u{436}\u{436}");
    assert_eq!(e.ids, vec![0, 43, 44, 16, 10, 0], "the unknown character is removed");
    assert_eq!(e.dropped_count, 3, "three characters were dropped");
    assert_eq!(e.dropped, vec!['\u{436}'], "and the distinct one is listed once");
    let (kept, d) = v.filter("x\u{436}y");
    assert_eq!(kept, "xy");
    assert_eq!(d.count, 1);
}

#[test]
fn a40_tts_unknown_symbols_are_dropped_and_counted_never_an_error() {
    check_dropped_counted();
}

#[test]
fn a40_tts_brackets_stay_when_the_vocabulary_has_them_and_become_a_comma_when_it_does_not() {
    let with = test_vocab();
    assert_eq!(with.encode("(a)").ids, vec![0, 12, 43, 13, 10, 0]);
    let without = vocab_without_brackets();
    assert_eq!(without.encode("(a)").ids, vec![0, 3, 43, 3, 10, 0]);
    assert_eq!(without.filter("(a)").0, ",a,");
    assert_eq!(without.encode("(a)").dropped_count, 0, "a bracket mapped to a comma is not a dropped symbol");
}

#[test]
fn a40_tts_multi_code_point_text_is_read_one_character_at_a_time() {
    let v = test_vocab();
    // 'ʃ' and 'æ' are one character each; a combining accent that is not in the vocabulary is dropped
    let e = v.encode("\u{2c8}\u{283}a\u{303}");
    assert_eq!(e.ids, vec![0, 156, 131, 43, 10, 0]);
    assert_eq!(e.dropped, vec!['\u{303}']);
}

#[test]
fn a40_tts_the_vocabulary_file_is_validated() {
    assert!(Vocab::from_json("[]").is_err(), "not an object");
    assert!(Vocab::from_json("{}").is_err(), "empty");
    assert!(Vocab::from_json("{\"ab\": 1}").is_err(), "a symbol of two characters");
    assert!(Vocab::from_json("{\"\": 1}").is_err(), "an empty symbol");
    assert!(Vocab::from_json("{\"a\": -1}").is_err(), "a negative id");
    assert!(Vocab::from_json("{\"a\": 70000}").is_err(), "a huge id");
    assert!(Vocab::from_json("{\"a\": \"1\"}").is_err(), "an id that is text");
    assert!(Vocab::from_json("{\"a\": 1.5}").is_err(), "an id that is not whole");
    assert!(Vocab::from_json("not json").is_err());
    let ok = Vocab::from_json("{\"a\": 1, \"b\": 2}").unwrap();
    assert_eq!((ok.len(), ok.id('b'), ok.id('z')), (2, Some(2), None));
}

#[test]
fn a40_tts_the_vocabulary_is_read_from_a_file() {
    let dir = super::npy_tests::tmp_dir("vocab");
    std::fs::write(dir.join("vocab.json"), "{\"a\": 43, \" \": 16}").unwrap();
    let v = Vocab::load(&dir.join("vocab.json")).unwrap();
    assert_eq!(v.id('a'), Some(43));
    assert!(Vocab::load(&dir.join("nope.json")).is_err());
    // a file over 1 MiB is refused before it is read
    std::fs::write(dir.join("big.json"), vec![b' '; (1 << 20) + 1]).unwrap();
    assert!(Vocab::load(&dir.join("big.json")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The real vocabulary of a Kitten model: `BURITI_TEST_TTS_DIR=<folder that holds kitten2nano/vocab.json>`.
#[test]
#[ignore = "needs the real Kitten vocab.json: set BURITI_TEST_TTS_DIR to the folder that holds kitten2nano/vocab.json"]
fn a40_tts_real_vocabulary_has_the_documented_ids() {
    let Ok(dir) = std::env::var("BURITI_TEST_TTS_DIR") else {
        return;
    };
    let v = Vocab::load(&std::path::Path::new(&dir).join("kitten2nano").join("vocab.json")).unwrap();
    assert_eq!(v.len(), 119, "the Nano vocabulary has 119 symbols (the study)");
    assert_eq!(v.id('…'), Some(END_ID), "the end symbol is the ellipsis");
    assert_eq!(v.id(' '), Some(16));
    assert_eq!(v.id('\u{2c8}'), Some(156));
    assert_eq!(v.id('a'), Some(43));
}
