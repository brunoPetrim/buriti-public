//! Tests against the REAL dictionary of the voice-model maker (`cmu_misaki_us.json`). They are all
//! ignored: the file is not in the repository. Point `BURITI_TEST_EN_DICT` at it and run, for
//! example, `cargo test en_real -- --ignored --nocapture`.
//!
//! Nothing here executes anything from the file: it is read as data.

use super::en::{g2p, normalize};
use super::en_dict::EnDict;
use super::en_lex::{heteronym, lookup as lex_lookup};
use super::en_rules::letter_to_sound;
use super::en_symbols::{all_in_vocab, intern, to_model_symbols_en};

/// The vocabulary list of the model (without the space and the combining tilde), an independent copy.
const VOCAB_COPY: &str = ";:,.!?\u{2014}\u{2026}\"()\u{201C}\u{201D}ʣʥʦʨᵝꭧAIOQSTWYᵊabcdefhijklmnopqrstuvwxyzɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗↘ᵻʕħˤʑʏʉ";

const VOWELS: &str = "AIOWYaeiouɑɐɒæɔəɚɛɜɪʊʌᵻ";

fn real_dict() -> EnDict {
    let path = std::env::var("BURITI_TEST_EN_DICT").expect("set BURITI_TEST_EN_DICT to the path of cmu_misaki_us.json");
    EnDict::load(std::path::Path::new(&path)).expect("the real dictionary loads")
}

fn say(d: &EnDict, text: &str) -> String {
    to_model_symbols_en(&g2p(d, text))
}

#[test]
#[ignore]
fn a41_en_real_dictionary_loads_and_is_clean() {
    let d = real_dict();
    println!("entries: {}, skipped: {}", d.len(), d.skipped());
    assert!(d.len() > 100_000, "{}", d.len());
    assert_eq!(d.skipped(), 0, "entries with symbols outside the model vocabulary");
    for (w, s) in d.iter() {
        assert!(!s.is_empty(), "{}", w);
        assert!(s.chars().all(|c| VOCAB_COPY.contains(c)), "{} -> {:?}", w, s);
    }
}

#[test]
#[ignore]
fn a41_en_real_every_word_looks_up_to_its_entry() {
    let d = real_dict();
    let mut bad: Vec<String> = Vec::new();
    for (w, s) in d.iter() {
        let got = d.lookup(w);
        if got.as_deref() != Some(s) {
            bad.push(format!("{} -> {:?} (entry {:?})", w, got, s));
            if bad.len() > 20 {
                break;
            }
        }
        let ph = d.phones(w);
        if ph.len() != s.chars().count() {
            bad.push(format!("{}: {} phones for {} symbols", w, ph.len(), s.chars().count()));
            if bad.len() > 20 {
                break;
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore]
fn a41_en_real_words_through_the_whole_pipeline() {
    let d = real_dict();
    // common words: the pipeline gives exactly the dictionary entry, unless an exception or a
    // context rule decides (those are skipped here and checked by the unit tests)
    let words: &[&str] = &[
        "hello", "water", "city", "better", "button", "bottle", "little", "bird", "church", "cat", "about", "thing", "judge", "yes", "measure", "which", "photo", "fire", "fear", "hair", "car", "more",
        "door", "poor", "sure", "tour", "pure", "hurt", "letter", "butter", "pretty", "today", "going", "fishing", "running", "walked", "wanted", "played", "dogs", "boxes", "cities", "goes", "does", "says",
        "said", "have", "has", "had", "be", "he", "she", "we", "they", "me", "my", "your", "their", "there", "here", "where", "what", "who", "one", "two", "three", "four", "five", "ten", "twelve",
        "twenty", "hundred", "thousand", "million", "percent", "dollar", "cents", "january", "monday", "mister", "doctor", "versus", "hotel", "idea", "area", "california", "school", "bear", "dear",
        "very", "every", "family", "different", "interest", "people", "were", "been", "being", "do", "zebra", "ladder", "body", "mary", "tomato", "cafe", "resume", "naive", "email", "okay",
    ];
    assert!(words.len() >= 100, "{}", words.len());
    let mut bad: Vec<String> = Vec::new();
    for w in words {
        if heteronym(w, None, None).is_some() || lex_lookup(w).is_some() {
            continue;
        }
        let want = match d.get(w) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let got = say(&d, w);
        if got != want {
            bad.push(format!("{}: want {:?}, got {:?}", w, want, got));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore]
fn a41_en_real_sentences() {
    let d = real_dict();
    let sentences: &[&str] = &[
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "How are you today?",
        "I read the book yesterday.",
        "She has read every page.",
        "Please close the door.",
        "The store is very close.",
        "We live in a small city.",
        "The concert is live tonight.",
        "I will use the new tool.",
        "That was a good use of time.",
        "Dr. Smith lives on Main St. near the U.S. border.",
        "Mr. and Mrs. Jones paid $5.25 for 3 apples.",
        "It costs \u{a3}10 or \u{20ac}12, about 15% more than last year.",
        "The meeting is at 10:30 a.m. on 12/31/2026.",
        "Call 555-1234 before 5 pm.",
        "In 1999 and again in 2005, the 1980s came back.",
        "She finished 1st, he finished 2nd, and I finished 21st.",
        "The file is 3.5 GB and the trip is 120 km.",
        "It was -5\u{b0}C outside, or 23\u{b0}F.",
        "Visit example.com or write to user\u{40}example.invalid.",
        "NASA and the FBI work with the CIA, but HTML is not a language.",
        "Rock 'n' roll, e.g. Elvis, etc.",
        "Wait... what? Really?!",
        "A well-known, twenty-one-year-old author wrote it.",
        "The record shows a record number of visitors.",
        "They present the present to the president.",
        "He objected to the object in the project.",
        "Don't stop; it's almost done.",
        "Zzyzx is a place in California.",
        "The thought of the thorough bough made me cough.",
        "Colonel Quixote's quixotic quest for a queue.",
    ];
    assert!(sentences.len() >= 30);
    for s in sentences {
        let n = normalize(s);
        assert!(!n.chars().any(|c| c.is_ascii_digit()), "{:?} -> {:?}", s, n);
        let out = say(&d, s);
        assert!(!out.is_empty(), "{:?}", s);
        for c in out.chars() {
            assert!(c == ' ' || intern(c).is_some(), "{:?} -> the symbol {:?} is outside the vocabulary", s, c);
        }
        assert!(!out.contains("  "), "{:?}", s);
        println!("{}\n  {}", s, out);
    }
    // a few exact checks that follow from the dictionary entries
    assert_eq!(say(&d, "hello"), d.get("hello").unwrap_or("?"));
    assert_eq!(say(&d, "The cat"), format!("{} {}", d.get("the").unwrap_or("?"), d.get("cat").unwrap_or("?")));
    assert_eq!(say(&d, "USA"), d.get("usa").unwrap_or("?"));
}

#[test]
#[ignore]
fn a41_en_real_rules_agreement_report() {
    // How close the letter-to-sound rules are to the dictionary: printed, not asserted (the rules
    // are a fallback, not a replacement). What IS asserted: they never fail, stay in the vocabulary
    // and write at most one primary stress mark before a vowel.
    let d = real_dict();
    let mut total = 0usize;
    let mut exact = 0usize;
    let mut same_stress_vowel = 0usize;
    let mut shown = 0usize;
    for (w, s) in d.iter() {
        if w.len() < 3 || !w.chars().all(|c| c.is_ascii_lowercase()) {
            continue;
        }
        total += 1;
        if total > 20_000 {
            break;
        }
        let r = letter_to_sound(w);
        assert!(!r.is_empty(), "{}", w);
        assert!(all_in_vocab(&r), "{}: {:?}", w, r);
        let marks = r.chars().filter(|c| *c == '\u{02C8}').count();
        assert!(marks <= 1, "{}: {:?}", w, r);
        let cs: Vec<char> = r.chars().collect();
        for (k, c) in cs.iter().enumerate() {
            if *c == '\u{02C8}' || *c == '\u{02CC}' {
                let next = cs.get(k + 1).copied().unwrap_or('x');
                assert!(VOWELS.contains(next), "{}: {:?}", w, r);
            }
        }
        if r == s {
            exact += 1;
        } else if shown < 40 && total % 500 == 0 {
            println!("{}: rules {:?}  dictionary {:?}", w, r, s);
            shown += 1;
        }
        let sv = |x: &str| -> Option<char> { x.chars().skip_while(|c| *c != '\u{02C8}').nth(1) };
        if sv(&r) == sv(s) {
            same_stress_vowel += 1;
        }
    }
    println!("words: {}  exact: {} ({:.1}%)  same stressed vowel: {} ({:.1}%)", total, exact, 100.0 * exact as f64 / total.max(1) as f64, same_stress_vowel, 100.0 * same_stress_vowel as f64 / total.max(1) as f64);
}
