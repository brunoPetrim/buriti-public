//! Tests of the American English front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of English and of the rules
//! documented in `en_rules.rs`, plus the style of the model maker's dictionary (read as data).
//! The real dictionary is NOT in the repository, so these tests use a small fake dictionary
//! (`fake_dict`) whose entries are copied from the style of the real file; the tests against the
//! real file are in `en_real_tests.rs` (ignored, they need `BURITI_TEST_EN_DICT`).
//! These tests were written WITHOUT being run (the project compiles once per round): a failure
//! may be a wrong expectation as well as a wrong rule, so read the case before fixing the code.
//! Every plant (`BURITI_PLANT_A40_G2P=4101..4105`) is caught by at least one test here:
//!   4101 plural after a sibilant in the rules (`rules_cases`), 4102 flap (`rules_cases`),
//!   4103 "fifth" (`ordinals`), 4104 plural in the dictionary (`dict_derivations`),
//!   4105 "oh" in years (`years`).

use super::en::{g2p, g2p_text, normalize, try_normalize};
use super::en_cases::{NORM_CASES, RULE_CASES, STRESS_WORDS};
use super::en_dict::{EnDict, MAX_ENTRIES, MAX_FILE_BYTES};
use super::en_lex::{heteronym, lex_errors, lex_len, lookup as lex_lookup};
use super::en_numbers as num;
use super::en_rules::{fold, letter_name, letter_to_sound, spell};
use super::en_symbols::{all_in_vocab, intern, intern_str, to_model_symbols_en, VOCAB};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The vocabulary list of the model (without the space and the combining tilde), an independent copy.
const VOCAB_COPY: &str = ";:,.!?\u{2014}\u{2026}\"()\u{201C}\u{201D}ʣʥʦʨᵝꭧAIOQSTWYᵊabcdefhijklmnopqrstuvwxyzɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗↘ᵻʕħˤʑʏʉ";

/// The symbols a stress mark may stand before.
const VOWELS: &str = "AIOWYaeiouɑɐɒæɔəɚɛɜɪʊʌᵻ";

const FAKE: &[(&str, &str)] = &[
    ("hello", "həlˈO"),
    ("the", "ðə"),
    ("i", "ˈI"),
    ("you", "jˈu"),
    ("to", "tˈu"),
    ("of", "ˈʌv"),
    ("and", "ʌnd"),
    ("was", "wˈɑz"),
    ("are", "ˈɑɹ"),
    ("is", "ˈɪz"),
    ("project", "pɹˈɑʤɛkt"),
    ("zebra", "zˈibɹə"),
    ("water", "wˈɔTəɹ"),
    ("city", "sˈɪTi"),
    ("better", "bˈɛTəɹ"),
    ("button", "bˈʌtən"),
    ("bottle", "bˈɑTᵊl"),
    ("little", "lˈɪTᵊl"),
    ("bird", "bˈɜɹd"),
    ("her", "hˈɜɹ"),
    ("church", "ʧˈɜɹʧ"),
    ("cat", "kˈæt"),
    ("about", "əbˈWt"),
    ("thing", "θˈɪŋ"),
    ("judge", "ʤˈʌʤ"),
    ("yes", "jˈɛs"),
    ("measure", "mˈɛʒəɹ"),
    ("which", "wˈɪʧ"),
    ("photo", "fˈOtˌO"),
    ("fire", "fˈIəɹ"),
    ("fear", "fˈɪɹ"),
    ("hair", "hˈɛɹ"),
    ("car", "kˈɑɹ"),
    ("more", "mˈɔɹ"),
    ("door", "dˈɔɹ"),
    ("poor", "pˈuɹ"),
    ("sure", "ʃˈʊɹ"),
    ("letter", "lˈɛTəɹ"),
    ("pretty", "pɹˈɪTi"),
    ("going", "ɡˈOɪŋ"),
    ("play", "plˈA"),
    ("dog", "dˈɔɡ"),
    ("box", "bˈɑks"),
    ("walk", "wˈɔk"),
    ("make", "mˈAk"),
    ("bake", "bˈAk"),
    ("hope", "hˈOp"),
    ("stop", "stˈɑp"),
    ("run", "ɹˈʌn"),
    ("try", "tɹˈI"),
    ("happy", "hˈæpi"),
    ("quick", "kwˈɪk"),
    ("kind", "kˈInd"),
    ("book", "bˈʊk"),
    ("shelf", "ʃˈɛlf"),
    ("want", "wˈɔnt"),
    ("john", "ʤˈɑn"),
    ("mary", "mˈɛɹi"),
    ("ladder", "lˈædəɹ"),
    ("body", "bˈɑdi"),
    ("dollar", "dˈɑləɹ"),
    ("cents", "sˈɛnts"),
    ("doctor", "dˈɑktəɹ"),
    ("mister", "mˈɪstəɹ"),
    ("usa", "jˌuˌɛsˈA"),
    ("nasa", "nˈæsə"),
    ("hotel", "hOtˈɛl"),
    ("new", "nˈu"),
    ("york", "jˈɔɹk"),
    ("one", "wˈʌn"),
    ("two", "tˈu"),
    ("three", "θɹˈi"),
    ("four", "fˈɔɹ"),
    ("five", "fˈIv"),
    ("ten", "tˈɛn"),
    ("twenty", "twˈɛnti"),
    ("twenty-one", "twˈɛntiwˌɔn"),
    ("hundred", "hˈʌndɹəd"),
    ("thousand", "θˈWzᵊnd"),
    ("percent", "pəɹsˈɛnt"),
    ("ok", "ˈOkˈA"),
    ("don't", "dˈOnt"),
    ("e-mail", "ˈimˌAl"),
    ("hour", "ˈWəɹ"),
    ("apple", "ˈæpᵊl"),
];

fn fake_dict() -> EnDict {
    EnDict::from_pairs(FAKE).expect("the fake dictionary is well formed")
}

fn say(d: &EnDict, text: &str) -> String {
    to_model_symbols_en(&g2p(d, text))
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn run_pairs(name: &str, cases: &[(&str, &str)], f: &dyn Fn(&str) -> String) {
    let mut fails: Vec<String> = Vec::new();
    for (input, want) in cases {
        let got = f(input);
        if got != *want {
            fails.push(format!("{:?}: want {:?}, got {:?}", input, want, got));
        }
    }
    assert!(fails.is_empty(), "{}: {} of {} cases failed:\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// symbols and the vocabulary

#[test]
fn a41_en_vocab_copy_matches_the_symbol_table() {
    assert_eq!(VOCAB, VOCAB_COPY);
}

#[test]
fn a41_en_intern_one_symbol_per_char() {
    for c in VOCAB.chars() {
        let p = intern(c).expect("a vocabulary char interns");
        assert_eq!(p.chars().count(), 1);
        assert_eq!(p.chars().next(), Some(c));
    }
    assert_eq!(intern(' '), None);
    assert_eq!(intern('g'), None, "the plain g is not a model symbol, the model writes the script g");
    assert_eq!(intern('\u{0261}'), Some("\u{0261}"));
    assert_eq!(intern('Z'), None);
    assert_eq!(intern_str("a b").len(), 2);
    assert!(all_in_vocab("həlˈO"));
    assert!(!all_in_vocab("hello world"));
}

#[test]
fn a41_en_to_model_symbols_joins_words_and_pauses() {
    let d = fake_dict();
    assert_eq!(say(&d, "hello"), "həlˈO");
    assert_eq!(say(&d, "Hello, hello."), "həlˈO, həlˈO.");
    assert_eq!(say(&d, "hello!!"), "həlˈO!");
    assert_eq!(say(&d, ", hello"), "həlˈO");
    assert_eq!(say(&d, "hello\nhello"), "həlˈO. həlˈO");
    assert_eq!(say(&d, "hello.\nhello"), "həlˈO. həlˈO");
    assert_eq!(say(&d, "hello - hello"), "həlˈO\u{2014} həlˈO");
    assert_eq!(say(&d, ""), "");
    assert_eq!(say(&d, "..."), "");
}

#[test]
fn a41_en_pause_kinds() {
    let d = fake_dict();
    let segs = g2p(&d, "hello, hello? hello!");
    let kinds: Vec<Option<PauseKind>> = segs
        .iter()
        .map(|s| match s {
            Seg::Pause(k) => Some(*k),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, vec![None, Some(PauseKind::Comma), None, Some(PauseKind::Question), None, Some(PauseKind::Exclamation)]);
    let par = g2p(&d, "hello\n\nhello");
    assert_eq!(par.iter().filter(|s| matches!(s, Seg::Pause(PauseKind::Paragraph))).count(), 1);
}

// ---------------------------------------------------------------------------------------------
// numbers

#[test]
fn a41_en_cardinals() {
    let cases: &[(&str, &str)] = &[
        ("0", "zero"),
        ("5", "five"),
        ("13", "thirteen"),
        ("21", "twenty one"),
        ("40", "forty"),
        ("100", "one hundred"),
        ("101", "one hundred one"),
        ("999", "nine hundred ninety nine"),
        ("1000", "one thousand"),
        ("1001", "one thousand one"),
        ("1234", "one thousand two hundred thirty four"),
        ("10000", "ten thousand"),
        ("1000000", "one million"),
        ("1001000", "one million one thousand"),
        ("1000000000", "one billion"),
        ("1000000000000", "one trillion"),
        ("000123", "one hundred twenty three"),
    ];
    for (d, want) in cases {
        assert_eq!(num::cardinal(d).as_deref(), Some(*want), "{}", d);
    }
    assert_eq!(num::cardinal(&format!("1{}", "0".repeat(35))).as_deref(), Some("one hundred decillion"));
    assert_eq!(num::cardinal(&format!("1{}", "0".repeat(36))), None);
    assert_eq!(num::cardinal("12a"), None);
    assert_eq!(num::cardinal(""), None);
    assert_eq!(num::two_digit(0), "zero");
    assert_eq!(num::two_digit(7), "seven");
    assert_eq!(num::two_digit(40), "forty");
    assert_eq!(num::two_digit(99), "ninety nine");
}

#[test]
fn a41_en_ordinals() {
    let cases: &[(&str, &str)] = &[
        ("1", "first"),
        ("2", "second"),
        ("3", "third"),
        ("4", "fourth"),
        ("5", "fifth"),
        ("8", "eighth"),
        ("9", "ninth"),
        ("11", "eleventh"),
        ("12", "twelfth"),
        ("13", "thirteenth"),
        ("20", "twentieth"),
        ("21", "twenty first"),
        ("30", "thirtieth"),
        ("100", "one hundredth"),
        ("101", "one hundred first"),
        ("1000", "one thousandth"),
    ];
    for (d, want) in cases {
        assert_eq!(num::ordinal(d).as_deref(), Some(*want), "{}", d);
    }
    assert_eq!(num::ordinal("x"), None);
}

#[test]
fn a41_en_years() {
    let cases: &[(u32, &str)] = &[
        (1999, "nineteen ninety nine"),
        (2005, "two thousand five"),
        (2000, "two thousand"),
        (1905, "nineteen oh five"),
        (1900, "nineteen hundred"),
        (2026, "twenty twenty six"),
        (2010, "twenty ten"),
        (1100, "eleven hundred"),
        (1000, "one thousand"),
        (2100, "twenty one hundred"),
        (1066, "ten sixty six"),
    ];
    for (v, want) in cases {
        assert_eq!(num::year_words(*v), *want, "{}", v);
    }
}

#[test]
fn a41_en_digits_and_plurals() {
    assert_eq!(num::digits_words("007", "oh"), "oh oh seven");
    assert_eq!(num::digits_words("1", "zero"), "one");
    assert_eq!(num::digits_words("a9", "zero"), "nine");
    assert_eq!(num::pluralize("day"), "days");
    assert_eq!(num::pluralize("city"), "cities");
    assert_eq!(num::pluralize("box"), "boxes");
    assert_eq!(num::pluralize("bus"), "buses");
    assert_eq!(num::pluralize("church"), "churches");
    assert_eq!(num::pluralize_last("nineteen eighty"), "nineteen eighties");
    assert_eq!(num::month_name(1), Some("january"));
    assert_eq!(num::month_name(12), Some("december"));
    assert_eq!(num::month_name(13), None);
    assert!(num::is_month("may"));
    assert!(!num::is_month("mayor"));
    assert_eq!(num::small_value("0042"), 42);
    assert_eq!(num::small_value("12345678901"), 0);
}

// ---------------------------------------------------------------------------------------------
// normalisation

#[test]
fn a41_en_norm_cases() {
    run_pairs("norm cases", NORM_CASES, &|s| norm(s));
}

#[test]
fn a41_en_norm_is_idempotent() {
    let mut fails: Vec<String> = Vec::new();
    for (input, _) in NORM_CASES {
        let once = norm(input);
        let twice = norm(&once);
        if once != twice {
            fails.push(format!("{:?}: {:?} then {:?}", input, once, twice));
        }
    }
    assert!(fails.is_empty(), "not idempotent:\n{}", fails.join("\n"));
}

#[test]
fn a41_en_norm_en_dash_between_numbers_is_a_range() {
    assert_eq!(norm("5\u{2013}7"), "five to seven");
    assert_eq!(norm("a\u{2013}b"), "a\u{2014} b");
    assert_eq!(norm("a\u{2014}b"), "a\u{2014} b");
    assert_eq!(norm("\u{2018}hi\u{2019}"), "hi");
    assert_eq!(norm("it\u{2019}s"), "it's");
}

#[test]
fn a41_en_norm_limits() {
    let long = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&long), "");
    assert_eq!(g2p_text(&fake_dict(), &long).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    assert!(g2p(&fake_dict(), &long).is_empty());
    let ok = "a ".repeat(MAX_TEXT_CHARS / 2);
    assert!(try_normalize(&ok).is_ok());
}

fn nasty_inputs() -> Vec<String> {
    let mut v: Vec<String> = vec![
        "", " ", "\n", "\r\n", "\t", "...", "!!!", "???", "\u{2014}", "\u{0}", "$", "$$$", "-", "- -", "--", "---", "1/", "/1", "1:", ":1", "12:61", "25:00", "99/99/9999", "1,2,3", "1.", ".1", "1e5", "-.5", "+", "+-5",
        "\u{663}\u{664}\u{665}", "\u{65e5}\u{672c}\u{8a9e}", "\u{1F600}\u{1F600}", "a.b.c.d.", "@", "@@@", "a@b", "a@b.", "@a.b", "http://", "https://", "www.", "www.a", "http://a", "1-", "-1-", "3-4-5-6-7-8", "1/2/3/4",
        "0.0.0.0", "1,,2", "1,23", "1,2345", "100%%", "%1", "5th5th", "1st2nd3rd", "St.", "Dr.", "Mr.Mr.Mr.", "e.g.", "i.e.", "U.S.A.U.S.A.", "a.m.", "12 a.m. a.m.", "$.5", "$5.", "$5.5.5", "$$5", "\u{a3}", "\u{20ac}\u{20ac}1",
        "(((", ")))", "[[]]", "{}", "'''", "\"\"\"", "``", "--- --- ---", "a-", "-a", "a--b", "a'", "'a", "a''b", "\u{300}", "e\u{301}", "\u{e9}\u{e9}\u{e9}", "\u{df}", "ǅ", "ﬁ", "\u{ad}",
    ]
    .into_iter()
    .map(|s| s.to_string())
    .collect();
    v.push("9".repeat(40));
    v.push("9".repeat(5000));
    v.push("0".repeat(100));
    v.push("1,".repeat(3000));
    v.push("a.".repeat(3000));
    v.push("1/".repeat(3000));
    v.push("x ".repeat(5000));
    v.push("a@".repeat(2000));
    v.push("-".repeat(5000));
    v.push("1-".repeat(2000));
    v.push(format!("{}.com", "a".repeat(3000)));
    v.push(format!("{}", "word ".repeat(2000)));
    v.push("\n".repeat(3000));
    v.push("\u{65e5}".repeat(3000));
    v
}

#[test]
fn a41_en_no_panic_on_nasty_inputs() {
    let fake = fake_dict();
    let empty = EnDict::empty();
    for s in nasty_inputs() {
        let n = normalize(&s);
        // the output of the normaliser has no digits and no characters outside the plain set
        assert!(!n.chars().any(|c| c.is_ascii_digit()), "digits left in {:?}", n);
        for d in [&fake, &empty] {
            let segs = g2p(d, &s);
            let out = to_model_symbols_en(&segs);
            assert!(out.chars().all(|c| c == ' ' || intern(c).is_some()), "bad symbol in the output for {:?}", s.chars().take(20).collect::<String>());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// rules

#[test]
fn a41_en_rules_cases() {
    run_pairs("rule cases", RULE_CASES, &|s| letter_to_sound(s));
}

#[test]
fn a41_en_rules_stress_and_vocab() {
    for w in STRESS_WORDS {
        let s = letter_to_sound(w);
        assert!(!s.is_empty(), "{} has no sound", w);
        assert!(all_in_vocab(&s), "{}: symbol outside the vocabulary in {:?}", w, s);
        let marks = s.chars().filter(|c| *c == '\u{02C8}').count();
        assert!(marks <= 1, "{}: {} primary marks in {:?}", w, marks, s);
        assert!(marks == 1, "{}: no primary mark in {:?}", w, s);
        let cs: Vec<char> = s.chars().collect();
        for (k, c) in cs.iter().enumerate() {
            if *c == '\u{02C8}' || *c == '\u{02CC}' {
                let next = cs.get(k + 1).copied().unwrap_or('x');
                assert!(VOWELS.contains(next), "{}: the mark of {:?} is not before a vowel", w, s);
            }
        }
    }
}

#[test]
fn a41_en_rules_never_empty_for_a_word_with_a_letter() {
    for w in ["a", "b", "i", "xx", "qq", "ng", "ssss", "bcd", "aeiou", "yyyy", "rhythm", "strengths", "AAA", "ZzZ", "x-y"] {
        assert!(!letter_to_sound(w).is_empty(), "{}", w);
    }
    assert_eq!(letter_to_sound(""), "");
    assert_eq!(letter_to_sound("123"), "");
    assert_eq!(letter_to_sound("'-'"), "");
    // a very long word is cut, not slow
    let s = letter_to_sound(&"ab".repeat(50_000));
    assert!(!s.is_empty());
    assert!(all_in_vocab(&s));
}

#[test]
fn a41_en_letter_names_and_spelling() {
    assert_eq!(letter_name('a'), Some("\u{02C8}A"));
    assert_eq!(letter_name('Z'), Some("z\u{02C8}i"));
    assert_eq!(letter_name('1'), None);
    for c in 'a'..='z' {
        let n = letter_name(c).expect("every letter has a name");
        assert!(all_in_vocab(n), "{}", c);
        assert_eq!(n.chars().filter(|x| *x == '\u{02C8}').count(), 1, "{}", c);
    }
    assert_eq!(spell("usa"), "jˌuˌɛsˈA");
    assert_eq!(spell("fbi"), "ˌɛfbˌiˈI");
    assert_eq!(spell("a"), "ˈA");
    assert_eq!(spell("USA"), "jˌuˌɛsˈA");
    assert_eq!(spell(""), "");
    assert_eq!(spell("1"), "");
    assert_eq!(fold("Caf\u{e9}-Bar's"), "cafe-bar's");
    assert_eq!(fold("Stra\u{df}e"), "strasse");
    assert_eq!(fold("\u{65e5}x"), "x");
}

// ---------------------------------------------------------------------------------------------
// the dictionary

#[test]
fn a41_en_fake_dictionary_is_clean() {
    let d = fake_dict();
    assert!(d.len() >= 60, "{}", d.len());
    assert_eq!(d.skipped(), 0, "some fake entries have symbols outside the vocabulary");
    assert!(!d.is_empty());
    assert_eq!(d.get("hello"), Some("həlˈO"));
    assert_eq!(d.get("zzz"), None);
    assert_eq!(d.iter().count(), d.len());
}

#[test]
fn a41_en_dict_exact_lookups() {
    let d = fake_dict();
    for (w, s) in FAKE {
        assert_eq!(d.lookup(w).as_deref(), Some(*s), "{}", w);
        assert_eq!(d.symbols(w), *s, "{}", w);
        assert_eq!(d.phones(w), intern_str(s), "{}", w);
    }
    assert_eq!(d.lookup("HELLO").as_deref(), Some("həlˈO"));
    assert_eq!(d.lookup("Hello").as_deref(), Some("həlˈO"));
    assert_eq!(d.lookup("'hello'").as_deref(), Some("həlˈO"));
    assert_eq!(d.lookup(""), None);
    assert_eq!(d.lookup("1234"), None);
    assert_eq!(d.lookup("qzxv"), None);
    assert_eq!(d.lookup(&"a".repeat(100)), None);
}

#[test]
fn a41_en_dict_derivations() {
    let d = fake_dict();
    let cases: &[(&str, &str)] = &[
        ("dogs", "dˈɔɡz"),
        ("cats", "kˈæts"),
        ("boxes", "bˈɑksᵻz"),
        ("john's", "ʤˈɑnz"),
        ("mary's", "mˈɛɹiz"),
        ("cat's", "kˈæts"),
        ("tries", "tɹˈIz"),
        ("walked", "wˈɔkt"),
        ("baked", "bˈAkt"),
        ("stopped", "stˈɑpt"),
        ("played", "plˈAd"),
        ("hoped", "hˈOpt"),
        ("wanted", "wˈɔntᵻd"),
        ("running", "ɹˈʌnɪŋ"),
        ("making", "mˈAkɪŋ"),
        ("playing", "plˈAɪŋ"),
        ("walking", "wˈɔkɪŋ"),
        ("happily", "hˈæpɪli"),
        ("quickly", "kwˈɪkli"),
        ("kindness", "kˈIndnəs"),
        ("book-shelf", "bˈʊkʃˌɛlf"),
        ("bookshelf", "bˈʊkʃˌɛlf"),
    ];
    for (w, want) in cases {
        assert_eq!(d.lookup(w).as_deref(), Some(*want), "{}", w);
    }
}

#[test]
fn a41_en_dict_unknown_words_fall_back_to_the_rules() {
    let d = fake_dict();
    // the dictionary has no "stripe": the rules are used, and they are the same as without a dictionary
    let e = EnDict::empty();
    for w in ["stripe", "glorp", "xylon", "brandname", "zorblax"] {
        assert_eq!(d.lookup(w), None, "{}", w);
        assert_eq!(d.symbols(w), letter_to_sound(w), "{}", w);
        assert_eq!(e.symbols(w), letter_to_sound(w), "{}", w);
        assert!(!d.phones(w).is_empty(), "{}", w);
    }
    // a hyphenated word with an unknown part: the known part from the dictionary, the other from the rules
    let s = d.symbols("cat-zorblax");
    assert!(s.starts_with("kˈæt"), "{}", s);
    assert!(s.contains('\u{02CC}'), "the second part gets the secondary stress: {}", s);
    assert_eq!(s.chars().filter(|c| *c == '\u{02C8}').count(), 1);
}

#[test]
fn a41_en_dict_from_json() {
    let d = EnDict::from_json("{\"cat\": \"kˈæt\", \"dog's\": \"dˈɔɡz\", \"e-mail\": \"ˈimˌAl\"}").expect("a good file");
    assert_eq!(d.len(), 3);
    assert_eq!(d.get("dog's"), Some("dˈɔɡz"));
    // a value outside the vocabulary or with a space is skipped and counted
    let d2 = EnDict::from_json("{\"a\": \"ə\", \"b\": \"Z\", \"c\": \"a b\", \"d\": \"\"}").expect("a file with bad values");
    assert_eq!(d2.len(), 1);
    assert_eq!(d2.skipped(), 3);
    // a key that is not a plain lowercase word refuses the whole file
    assert!(EnDict::from_json("{\"Cat\": \"kˈæt\"}").is_err());
    assert!(EnDict::from_json("{\"c at\": \"kˈæt\"}").is_err());
    assert!(EnDict::from_json("{\"caf\u{e9}\": \"kˈæt\"}").is_err());
    assert!(EnDict::from_json("{\"c4t\": \"kˈæt\"}").is_err());
    assert!(EnDict::from_json("{\"\": \"kˈæt\"}").is_err());
    assert!(EnDict::from_json(&format!("{{\"{}\": \"a\"}}", "a".repeat(65))).is_err());
    // not an object of strings
    assert!(EnDict::from_json("[]").is_err());
    assert!(EnDict::from_json("{\"a\": 1}").is_err());
    assert!(EnDict::from_json("").is_err());
    assert!(EnDict::from_json("{\"a\": \"b\"").is_err());
    assert!(EnDict::from_pairs(&[("Bad", "a")]).is_err());
}

#[test]
fn a41_en_dict_limits() {
    // too many entries
    let mut text = String::from("{");
    for k in 0..(MAX_ENTRIES + 1) {
        if k > 0 {
            text.push(',');
        }
        text.push('"');
        // a unique lowercase key from the number
        let mut n = k;
        let mut key = String::new();
        loop {
            key.push((b'a' + (n % 26) as u8) as char);
            n /= 26;
            if n == 0 {
                break;
            }
        }
        text.push_str(&key);
        text.push_str("\":\"a\"");
    }
    text.push('}');
    assert!((text.len() as u64) < MAX_FILE_BYTES, "the test file must pass the size check to reach the count check");
    assert!(EnDict::from_json(&text).is_err());
    // too large
    let big = format!("{{\"a\": \"{}\"}}", "b".repeat(MAX_FILE_BYTES as usize + 1));
    assert!(EnDict::from_json(&big).is_err());
    // a value that is too long is skipped
    let long_value = format!("{{\"a\": \"{}\"}}", "a".repeat(65));
    let d = EnDict::from_json(&long_value).expect("parses");
    assert_eq!(d.len(), 0);
    assert_eq!(d.skipped(), 1);
}

#[test]
fn a41_en_dict_load_from_a_file() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("buriti-en-dict-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temporary folder");
    let good = dir.join("good.json");
    std::fs::File::create(&good).and_then(|mut f| f.write_all("{\"cat\": \"kˈæt\"}".as_bytes())).expect("write");
    let d = EnDict::load(&good).expect("loads");
    assert_eq!(d.get("cat"), Some("kˈæt"));
    let bad = dir.join("bad.json");
    std::fs::File::create(&bad).and_then(|mut f| f.write_all(b"not json")).expect("write");
    assert!(EnDict::load(&bad).is_err());
    let notutf8 = dir.join("notutf8.json");
    std::fs::File::create(&notutf8).and_then(|mut f| f.write_all(&[0xff, 0xfe, 0x00])).expect("write");
    assert!(EnDict::load(&notutf8).is_err());
    assert!(EnDict::load(&dir.join("missing.json")).is_err());
    assert!(EnDict::load(&dir).is_err(), "a folder is not a dictionary");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// the list of exceptions and the heteronyms

#[test]
fn a41_en_lex_file_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 50, "{}", lex_len());
    assert_eq!(lex_lookup("buriti"), Some("bʊɹˈiTi"));
    assert_eq!(lex_lookup("a"), Some("ə"));
    assert_eq!(lex_lookup("o'clock"), Some("əklˈɑk"));
    assert_eq!(lex_lookup("zzzzzz"), None);
}

#[test]
fn a41_en_heteronyms() {
    assert_eq!(heteronym("read", Some("had"), None).as_deref(), Some("ɹˈɛd"));
    assert_eq!(heteronym("read", Some("to"), None).as_deref(), Some("ɹˈid"));
    assert_eq!(heteronym("read", None, None).as_deref(), Some("ɹˈid"));
    assert_eq!(heteronym("the", None, Some("hour")).as_deref(), Some("ði"));
    assert_eq!(heteronym("the", None, Some("apple")).as_deref(), Some("ði"));
    assert_eq!(heteronym("the", None, Some("cat")), None);
    assert_eq!(heteronym("the", None, Some("university")), None);
    assert_eq!(heteronym("the", None, None), None);
    assert_eq!(heteronym("use", Some("the"), None).as_deref(), Some("jˈus"));
    assert_eq!(heteronym("use", Some("to"), None).as_deref(), Some("jˈuz"));
    assert_eq!(heteronym("record", Some("to"), None).as_deref(), Some("ɹəkˈɔɹd"));
    assert_eq!(heteronym("record", Some("the"), None).as_deref(), Some("ɹˈɛkəɹd"));
    assert_eq!(heteronym("project", None, None).as_deref(), Some("pɹˈɑʤɛkt"));
    assert_eq!(heteronym("live", Some("a"), None).as_deref(), Some("lˈIv"));
    assert_eq!(heteronym("live", Some("to"), None).as_deref(), Some("lˈɪv"));
    assert_eq!(heteronym("close", Some("very"), None).as_deref(), Some("klˈOs"));
    assert_eq!(heteronym("close", Some("to"), None).as_deref(), Some("klˈOz"));
    assert_eq!(heteronym("wind", Some("to"), None).as_deref(), Some("wˈInd"));
    assert_eq!(heteronym("wind", Some("the"), None).as_deref(), Some("wˈɪnd"));
    assert_eq!(heteronym("lead", None, None).as_deref(), Some("lˈid"));
    assert_eq!(heteronym("table", Some("the"), None), None);
}

// ---------------------------------------------------------------------------------------------
// sentences

#[test]
fn a41_en_sentences_with_the_fake_dictionary() {
    let d = fake_dict();
    let cases: &[(&str, &str)] = &[
        ("hello", "həlˈO"),
        ("the cat", "ðə kˈæt"),
        ("the hour", "ði ˈWəɹ"),
        ("I read", "ˈI ɹˈid"),
        ("3 cats", "θɹˈi kˈæts"),
        ("21 dogs", "twˈɛnti wˈʌn dˈɔɡz"),
        ("$5", "fˈIv dˈɑləɹz"),
        ("Mr. John", "mˈɪstəɹ ʤˈɑn"),
        ("don't", "dˈOnt"),
        ("e-mail", "ˈimˌAl"),
        ("twenty-one", "twˈɛntiwˌɔn"),
        ("USA", "jˌuˌɛsˈA"),
        ("NASA", "nˈæsə"),
        ("FBI", "ˌɛfbˌiˈI"),
        ("OK", "ˈOkˈA"),
        ("ok", "ˈOkˈA"),
        ("B", "bˈi"),
        ("A", "ə"),
        ("a", "ə"),
        ("x", "ˈɛks"),
        ("The Zebra", "ðə zˈibɹə"),
        ("water, water.", "wˈɔTəɹ, wˈɔTəɹ."),
        ("Hello world's", "həlˈO"),
    ];
    for (input, want) in cases {
        let got = say(&d, input);
        if *input == "Hello world's" {
            // "world's" is not in the fake dictionary: only check the first word and that the rest is speakable
            assert!(got.starts_with(*want), "{:?}: {:?}", input, got);
            assert!(got.len() > want.len(), "{:?}: {:?}", input, got);
            continue;
        }
        assert_eq!(got, *want, "{:?}", input);
    }
}

#[test]
fn a41_en_word_segments_keep_the_written_word() {
    let d = fake_dict();
    let segs = g2p(&d, "Hello WORLD-wide");
    let texts: Vec<String> = segs
        .iter()
        .filter_map(|s| match s {
            Seg::Word { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["Hello".to_string(), "WORLD-wide".to_string()]);
}

#[test]
fn a41_en_every_output_symbol_is_in_the_vocabulary() {
    let d = fake_dict();
    let e = EnDict::empty();
    let mut texts: Vec<String> = NORM_CASES.iter().map(|(t, _)| t.to_string()).collect();
    for w in STRESS_WORDS {
        texts.push(w.to_string());
        texts.push(w.to_uppercase());
    }
    for (w, _) in RULE_CASES {
        texts.push(w.to_string());
    }
    texts.push("The quick brown fox jumps over the lazy dog, 12 times! Is it 3:30 p.m. or 4 a.m.? Mr. Smith owes $5.25 (about 10%).".to_string());
    for t in texts {
        for dict in [&d, &e] {
            let out = to_model_symbols_en(&g2p(dict, &t));
            for c in out.chars() {
                assert!(c == ' ' || intern(c).is_some(), "{:?} gives the symbol {:?} outside the vocabulary", t, c);
            }
            assert!(!out.contains("  "), "two spaces in {:?}", out);
            assert!(!out.starts_with(' ') && !out.ends_with(' '), "{:?}", out);
        }
    }
}

#[test]
fn a41_en_acronym_spelling_marks() {
    let d = fake_dict();
    let tv = say(&d, "TV");
    assert_eq!(tv, "tˌivˈi");
    let cpu = say(&d, "CPU");
    assert_eq!(cpu, "sˌipˌijˈu");
    // a plural of an acronym is not all capitals: it goes through the rules without panicking
    assert!(!say(&d, "CDs").is_empty());
}

#[test]
fn a41_en_stress_marks_of_dictionary_words_are_kept() {
    let d = fake_dict();
    for (w, s) in FAKE {
        if w.contains('-') || *w == "e-mail" {
            continue;
        }
        let out = say(&d, w);
        if heteronym(w, None, None).is_some() || lex_lookup(w).is_some() {
            continue;
        }
        assert_eq!(out, *s, "{}", w);
    }
}
