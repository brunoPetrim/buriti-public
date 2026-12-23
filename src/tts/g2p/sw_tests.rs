//! Tests of the Swahili front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Swahili and of the rules
//! documented in `sw_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or run,
//! and these tests were written WITHOUT being run (the project compiles once per round). A native
//! speaker must read the tables in `sw_cases.rs` and the sentences below; a failure may be a wrong
//! expectation as well as a wrong rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_SW=<n>`, read once per process): a rule is broken on purpose and at least
//! one test below must fail.
//!   1 stress on the last syllable      -> groups stress_penult, hiatus_and_monosyllables
//!   2 ch is k                          -> group digraphs_and_consonants
//!   3 ng is only the velar nasal       -> group prenasal_stops
//!   4 ny is n + y                      -> groups prenasal_stops, syllabic_and_coda_nasals
//!   5 no syllabic nasal at the start   -> group syllabic_and_coda_nasals
//!   6 th is t                          -> groups stress_penult, digraphs_and_consonants
//!   7 dh is d                          -> groups stress_penult, digraphs_and_consonants
//!   8 gh is g                          -> group digraphs_and_consonants
//!   9 j is the affricate ch            -> groups stress_penult, digraphs_and_consonants
//!  10 kh is k                          -> group digraphs_and_consonants
//!  11 the clock is not shifted by 6 hours -> a41_sw_swahili_hour_is_six_hours_off, a41_sw_times
//!  12 no `na` before the last part of a number -> a41_sw_cardinals_small and the others
//!  13 `1.000` is a decimal             -> a41_sw_parse_number_thousands_and_decimals

use super::sw::{g2p, g2p_text, normalize, try_normalize};
use super::sw_cases::GROUPS;
use super::sw_lex::{lex_entries, lex_errors, lex_len};
use super::sw_numbers as num;
use super::sw_rules::{ascii_name_sw, ascii_string_sw, from_ascii_sw, letter_name, ph_sw, word_phones};
use super::sw_symbols::{to_model_symbols_sw, word_symbols_sw};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

/// Decode the notation of the tables (see `sw_cases.rs`) into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            'g' => '\u{0261}',
            'C' => '\u{02A7}',
            'J' => '\u{02A4}',
            'S' => '\u{0283}',
            'T' => '\u{03B8}',
            'D' => '\u{00F0}',
            'G' => '\u{0263}',
            'N' => '\u{014B}',
            'Y' => '\u{0272}',
            other => other,
        })
        .collect()
}

fn sym(word: &str) -> String {
    word_symbols_sw(&word_phones(word))
}

/// The symbols of phones given by ASCII names.
fn syms(names: &str) -> String {
    let phones: Vec<_> = names.split_whitespace().map(|n| from_ascii_sw(n).expect("known phone")).collect();
    word_symbols_sw(&phones)
}

fn speak(text: &str) -> String {
    to_model_symbols_sw(&g2p(text))
}

fn group(name: &str) -> &'static [(&'static str, &'static str)] {
    GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name)).1
}

fn check_group(name: &str) {
    let cases = group(name);
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in cases {
        let got = sym(w);
        if got != d(want) {
            fails.push(format!("{}: got [{}] want [{}]", w, got, d(want)));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

fn all_chars_in_vocab(s: &str) -> bool {
    s.chars().all(|c| VOCAB.contains(c))
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_sw_there_are_at_least_150_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_sw_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 30, "{} entries", lex_len());
    for (w, ph) in lex_entries() {
        let stresses = ph.iter().copied().filter(|p| *p == ph_sw::STRESS).count();
        assert!(stresses <= 1, "{} has {} stress marks", w, stresses);
        assert!(ph.len() <= 14, "{} is suspiciously long", w);
        assert!(w.chars().all(|c| c.is_ascii_lowercase()), "{} is not lowercase ASCII", w);
    }
}

#[test]
fn a41_sw_group_stress_penult() {
    check_group("stress_penult");
}

#[test]
fn a41_sw_group_hiatus_and_monosyllables() {
    check_group("hiatus_and_monosyllables");
}

#[test]
fn a41_sw_group_prenasal_stops() {
    check_group("prenasal_stops");
}

#[test]
fn a41_sw_group_syllabic_and_coda_nasals() {
    check_group("syllabic_and_coda_nasals");
}

#[test]
fn a41_sw_group_digraphs_and_consonants() {
    check_group("digraphs_and_consonants");
}

#[test]
fn a41_sw_group_loanwords_and_foreign_letters() {
    check_group("loanwords_and_foreign_letters");
}

#[test]
fn a41_sw_group_lexicon() {
    check_group("lexicon");
}

#[test]
fn a41_sw_every_content_word_has_exactly_one_primary_stress() {
    for (name, cases) in GROUPS {
        if *name == "lexicon" {
            continue;
        }
        for (w, want) in cases.iter() {
            let n = d(want).chars().filter(|c| *c == '\u{02C8}').count();
            assert_eq!(n, 1, "{} in {}: expected symbols {} have {} primary stress marks", w, name, want, n);
            let got = sym(w);
            assert_eq!(got.chars().filter(|c| *c == '\u{02C8}').count(), 1, "{}: {}", w, got);
        }
    }
}

#[test]
fn a41_sw_function_words_carry_no_stress_mark() {
    for w in ["na", "ya", "wa", "la", "za", "kwa", "ni", "si", "cha", "vya", "pa", "ku", "mu", "ki", "vi", "hu", "ma"] {
        let s = sym(w);
        assert!(!s.contains('\u{02C8}'), "{} has a stress mark: {}", w, s);
    }
}

#[test]
fn a41_sw_stress_mark_stands_right_before_a_vowel_or_a_syllabic_nasal() {
    for (name, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let s = sym(w);
            let cs: Vec<char> = s.chars().collect();
            for (i, c) in cs.iter().enumerate() {
                if *c == '\u{02C8}' {
                    let nx = cs.get(i + 1).copied().unwrap_or(' ');
                    assert!("aeioumn".contains(nx), "{} ({}): mark before {:?} in {}", w, name, nx, s);
                    // a mark before m or n is only right at a syllabic nasal: a consonant or the end follows it
                    if nx == 'm' || nx == 'n' {
                        let after = cs.get(i + 2).copied().unwrap_or(' ');
                        assert!(!"aeiou".contains(after), "{} ({}): mark before an onset nasal in {}", w, name, s);
                    }
                }
            }
        }
    }
}

#[test]
fn a41_sw_the_penultimate_vowel_is_stressed_whatever_the_length() {
    assert_eq!(sym("baba"), d("b'aba"));
    assert_eq!(sym("habari"), d("hab'ari"));
    assert_eq!(sym("nitakuja"), d("nitak'uJa"));
    assert_eq!(sym("mwanafunzi"), d("mwanaf'unzi"));
    assert_eq!(sym("kilomita"), d("kilom'ita"));
    assert_eq!(sym("tunapendana"), d("tunapend'ana"));
}

#[test]
fn a41_sw_a_word_of_one_syllable_stresses_it() {
    assert_eq!(sym("mbwa"), d("mbw'a"));
    assert_eq!(sym("ok"), d("'ok"));
    assert_eq!(sym("dar"), d("d'ar"));
}

#[test]
fn a41_sw_the_syllabic_nasal_counts_as_a_syllable_for_the_stress() {
    // two syllables: the stress is on the syllabic m
    assert_eq!(sym("mtu"), d("'mtu"));
    // three syllables: the stress moves to the second
    assert_eq!(sym("mtoto"), d("mt'oto"));
    // a coda nasal inside a word is not a syllable
    assert_eq!(sym("mwanamke"), d("mwan'amke"));
    assert_eq!(sym("asante"), d("as'ante"));
}

#[test]
fn a41_sw_a_doubled_consonant_letter_is_one_sound() {
    assert_eq!(sym("hassan"), d("h'asan"));
    assert_eq!(sym("hello"), d("h'elo"));
    // but a doubled vowel is two syllables
    assert_eq!(sym("maana"), d("ma'ana"));
    assert_eq!(sym("saa"), d("s'aa"));
}

#[test]
fn a41_sw_y_is_a_glide_but_a_vowel_between_consonants_or_at_the_end_after_one() {
    assert_eq!(sym("yeye"), d("j'eje"));
    assert_eq!(sym("mayai"), d("maj'ai"));
    assert_eq!(sym("baby"), d("b'abi"));
    assert_eq!(sym("gym"), d("g'im"));
    assert_eq!(sym("kompyuta"), d("kompj'uta"));
}

// ----------------------------------------------------------------------------------------------- symbols

#[test]
fn a41_sw_symbols_plain_vowels_and_consonants() {
    assert_eq!(syms("a e i o u"), "aeiou");
    assert_eq!(syms("j w h f v s z t d k p b l m n r"), "jwhfvsztdkpblmnr");
    assert_eq!(syms("g"), "\u{0261}");
}

#[test]
fn a41_sw_symbols_affricates_and_special_consonants() {
    assert_eq!(syms("tS dZ"), "\u{02A7}\u{02A4}");
    assert_eq!(syms("S T D G x J N"), "\u{0283}\u{03B8}\u{00F0}\u{0263}x\u{0272}\u{014B}");
}

#[test]
fn a41_sw_symbols_syllabic_nasals_are_written_plain() {
    assert_eq!(syms("m= t u"), "mtu");
    assert_eq!(syms("n= t a"), "nta");
    assert!(!syms("m= t u").contains('\u{0329}'));
}

#[test]
fn a41_sw_symbols_prenasal_stops_are_two_symbols() {
    assert_eq!(syms("m b a"), "mba");
    assert_eq!(syms("n d a"), "nda");
    assert_eq!(syms("n dZ a"), "n\u{02A4}a");
    assert_eq!(syms("N g a"), "\u{014B}\u{0261}a");
    assert_eq!(syms("n z a"), "nza");
}

#[test]
fn a41_sw_symbols_stress_moves_before_the_vowel() {
    assert_eq!(syms("' k a s a"), d("k'asa"));
    assert_eq!(syms("k a ' s a"), d("kas'a"));
    assert_eq!(syms("' m= t u"), d("'mtu"));
    assert_eq!(syms("m= ' t o t o"), d("mt'oto"));
    assert_eq!(syms("' k w a"), d("kw'a"));
}

#[test]
fn a41_sw_symbols_a_mark_without_a_vowel_is_dropped() {
    assert_eq!(syms("' k"), "k");
    assert_eq!(syms("'"), "");
}

#[test]
fn a41_sw_symbols_every_inventory_phone_is_in_the_vocabulary() {
    let all = "a e i o u j w p b t d k g tS dZ f v s z S T D G x h m n J N l r m= n= '";
    for n in all.split_whitespace() {
        let s = syms(&format!("a {} a", n));
        assert!(all_chars_in_vocab(&s), "{} -> {}", n, s);
    }
}

#[test]
fn a41_sw_ascii_names_round_trip() {
    for n in "a e i o u j w p b t d k g tS dZ f v s z S T D G x h m n J N l r m= n= '".split_whitespace() {
        let p = from_ascii_sw(n).expect(n);
        assert_eq!(ascii_name_sw(p), n);
    }
    assert!(from_ascii_sw("zz").is_none());
    assert_eq!(ascii_name_sw("?!"), "?");
    assert_eq!(ascii_string_sw(&word_phones("na")), "n a");
}

#[test]
fn a41_sw_letter_names() {
    for c in "abcdefghijklmnopqrstuvwxyz\u{14b}".chars() {
        let name = letter_name(c).unwrap_or_else(|| panic!("no name for {}", c));
        for w in name.split(' ') {
            assert!(all_chars_in_vocab(&word_symbols_sw(&word_phones(w))), "{} -> {}", c, w);
        }
    }
    assert!(letter_name('1').is_none());
    assert!(letter_name('-').is_none());
    assert_eq!(letter_name('w'), Some("dabiliyu"));
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_sw_cardinals_small() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(0), "sifuri");
    assert_eq!(c(1), "moja");
    assert_eq!(c(2), "mbili");
    assert_eq!(c(3), "tatu");
    assert_eq!(c(4), "nne");
    assert_eq!(c(5), "tano");
    assert_eq!(c(6), "sita");
    assert_eq!(c(7), "saba");
    assert_eq!(c(8), "nane");
    assert_eq!(c(9), "tisa");
    assert_eq!(c(10), "kumi");
    assert_eq!(c(11), "kumi na moja");
    assert_eq!(c(12), "kumi na mbili");
    assert_eq!(c(19), "kumi na tisa");
    assert_eq!(c(20), "ishirini");
    assert_eq!(c(21), "ishirini na moja");
    assert_eq!(c(30), "thelathini");
    assert_eq!(c(40), "arobaini");
    assert_eq!(c(50), "hamsini");
    assert_eq!(c(60), "sitini");
    assert_eq!(c(70), "sabini");
    assert_eq!(c(80), "themanini");
    assert_eq!(c(90), "tisini");
    assert_eq!(c(99), "tisini na tisa");
}

#[test]
fn a41_sw_cardinals_hundreds_and_thousands() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(100), "mia moja");
    assert_eq!(c(101), "mia moja na moja");
    assert_eq!(c(110), "mia moja na kumi");
    assert_eq!(c(111), "mia moja kumi na moja");
    assert_eq!(c(200), "mia mbili");
    assert_eq!(c(205), "mia mbili na tano");
    assert_eq!(c(999), "mia tisa tisini na tisa");
    assert_eq!(c(1000), "elfu moja");
    assert_eq!(c(1001), "elfu moja na moja");
    assert_eq!(c(1234), "elfu moja mia mbili thelathini na nne");
    assert_eq!(c(2000), "elfu mbili");
    assert_eq!(c(10_000), "elfu kumi");
    assert_eq!(c(100_000), "elfu mia moja");
    assert_eq!(c(1999), "elfu moja mia tisa tisini na tisa");
    assert_eq!(c(2026), "elfu mbili ishirini na sita");
}

#[test]
fn a41_sw_cardinals_millions_and_up() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(1_000_000), "milioni moja");
    assert_eq!(c(2_500_000), "milioni mbili na elfu mia tano");
    assert_eq!(c(1_000_001), "milioni moja na moja");
    assert_eq!(c(20_000_000), "milioni ishirini");
    assert_eq!(c(1_000_000_000), "bilioni moja");
    assert_eq!(c(1_000_000_000_000), "trilioni moja");
    assert_eq!(c(1_234_567), "milioni moja elfu mia mbili thelathini na nne mia tano sitini na saba");
    assert!(num::cardinal(999_999_999_999_999).is_some());
    assert!(num::cardinal(1_000_000_000_000_000).is_none());
}

#[test]
fn a41_sw_ordinals() {
    assert_eq!(num::ordinal(1).unwrap(), "kwanza");
    assert_eq!(num::ordinal(2).unwrap(), "pili");
    assert_eq!(num::ordinal(3).unwrap(), "tatu");
    assert_eq!(num::ordinal(21).unwrap(), "ishirini na moja");
}

#[test]
fn a41_sw_digit_by_digit() {
    assert_eq!(num::digits_words("0712"), "sifuri saba moja mbili");
    assert_eq!(num::digits_words("9a8"), "tisa nane");
    assert_eq!(num::digits_words(""), "");
}

#[test]
fn a41_sw_parse_number_thousands_and_decimals() {
    let p = |s: &str| num::parse_number(s);
    assert_eq!(p("12"), Some(("12".to_string(), None)));
    assert_eq!(p("1,234"), Some(("1234".to_string(), None)));
    assert_eq!(p("1.234"), Some(("1234".to_string(), None)));
    assert_eq!(p("1.000"), Some(("1000".to_string(), None)));
    assert_eq!(p("3,5"), Some(("3".to_string(), Some("5".to_string()))));
    assert_eq!(p("3.5"), Some(("3".to_string(), Some("5".to_string()))));
    assert_eq!(p("3.50"), Some(("3".to_string(), Some("50".to_string()))));
    assert_eq!(p("0.500"), Some(("0".to_string(), Some("500".to_string()))));
    assert_eq!(p("1.234.567"), Some(("1234567".to_string(), None)));
    assert_eq!(p("1.234,56"), Some(("1234".to_string(), Some("56".to_string()))));
    assert_eq!(p("1,234.56"), Some(("1234".to_string(), Some("56".to_string()))));
    assert_eq!(p("1,234,567.89"), Some(("1234567".to_string(), Some("89".to_string()))));
    assert_eq!(p("1.2.3"), None);
    assert_eq!(p("12,34.56,7"), None);
    assert_eq!(p("1..2"), None);
    assert_eq!(p("a1"), None);
    assert_eq!(p(""), None);
}

#[test]
fn a41_sw_number_words_decimals_and_leading_zeros() {
    assert_eq!(num::number_words("3,5").unwrap(), "tatu nukta tano");
    assert_eq!(num::number_words("3.14").unwrap(), "tatu nukta moja nne");
    assert_eq!(num::number_words("0,05").unwrap(), "sifuri nukta sifuri tano");
    assert_eq!(num::number_words("1.000").unwrap(), "elfu moja");
    assert_eq!(num::number_words("007").unwrap(), "sifuri sifuri saba");
    assert_eq!(num::number_words("0").unwrap(), "sifuri");
    assert!(num::number_words("x").is_none());
}

#[test]
fn a41_sw_a_very_long_number_is_read_digit_by_digit() {
    let w = num::number_words("1234567890123456").unwrap();
    assert!(w.starts_with("moja mbili tatu"), "{}", w);
    assert_eq!(w.split(' ').count(), 16);
}

#[test]
fn a41_sw_swahili_hour_is_six_hours_off() {
    assert_eq!(num::sw_hour(7), 1);
    assert_eq!(num::sw_hour(6), 12);
    assert_eq!(num::sw_hour(12), 6);
    assert_eq!(num::sw_hour(13), 7);
    assert_eq!(num::sw_hour(18), 12);
    assert_eq!(num::sw_hour(19), 1);
    assert_eq!(num::sw_hour(0), 6);
    assert_eq!(num::sw_hour(24), 6);
}

#[test]
fn a41_sw_times() {
    let t = |h: u64, m: u64| num::time_words(h, m, None, None).unwrap();
    assert_eq!(t(7, 0), "saa moja");
    assert_eq!(t(12, 0), "saa sita");
    assert_eq!(t(18, 0), "saa kumi na mbili");
    assert_eq!(t(0, 0), "saa sita");
    assert_eq!(t(13, 0), "saa saba");
    assert_eq!(t(6, 0), "saa kumi na mbili");
    assert_eq!(t(19, 0), "saa moja");
    assert_eq!(t(7, 30), "saa moja na nusu");
    assert_eq!(t(7, 15), "saa moja na robo");
    assert_eq!(t(7, 45), "saa mbili kasoro robo");
    assert_eq!(t(7, 20), "saa moja na dakika ishirini");
    assert_eq!(t(7, 50), "saa mbili kasoro dakika kumi");
    assert_eq!(t(23, 45), "saa sita kasoro robo");
    assert_eq!(t(10, 30), "saa nne na nusu");
    assert_eq!(num::time_words(7, 0, Some(5), None).unwrap(), "saa moja na sekunde tano");
    assert_eq!(num::time_words(7, 0, None, Some(true)).unwrap(), "saa moja");
    assert_eq!(num::time_words(12, 0, None, Some(false)).unwrap(), "saa sita");
    assert!(num::time_words(25, 0, None, None).is_none());
    assert!(num::time_words(7, 60, None, None).is_none());
    assert!(num::time_words(13, 0, None, Some(true)).is_none());
    assert!(num::time_words(24, 1, None, None).is_none());
}

#[test]
fn a41_sw_dates() {
    assert_eq!(num::date_words(31, 12, 2026).unwrap(), "tarehe thelathini na moja desemba elfu mbili ishirini na sita");
    assert_eq!(num::date_words(1, 1, 2027).unwrap(), "tarehe mosi januari elfu mbili ishirini na saba");
    assert_eq!(num::date_words(15, 8, 1963).unwrap(), "tarehe kumi na tano agosti elfu moja mia tisa sitini na tatu");
    assert!(num::date_words(0, 1, 2000).is_none());
    assert!(num::date_words(1, 13, 2000).is_none());
    assert!(num::date_words(32, 1, 2000).is_none());
    assert_eq!(num::expand_year(26, 2), 2026);
    assert_eq!(num::expand_year(99, 2), 1999);
    assert_eq!(num::expand_year(2026, 4), 2026);
}

// ----------------------------------------------------------------------------------------------- normalisation

const NORM: &[(&str, &str)] = &[
    ("Habari yako?", "habari yako?"),
    ("5 km", "kilomita tano"),
    ("25\u{b0}C", "nyuzi joto ishirini na tano"),
    ("10 km/h", "kilomita kwa saa kumi"),
    ("5 h", "saa tano"),
    ("7:00", "saa moja"),
    ("Saa 7:30", "saa moja na nusu"),
    ("Saa 7", "saa saba"),
    ("19:45", "saa mbili kasoro robo"),
    ("10:30", "saa nne na nusu"),
    ("7:30 pm", "saa moja na nusu"),
    ("31/12/2026", "tarehe thelathini na moja desemba elfu mbili ishirini na sita"),
    ("1/1/27", "tarehe mosi januari elfu mbili ishirini na saba"),
    ("2026-12-31", "tarehe thelathini na moja desemba elfu mbili ishirini na sita"),
    ("9 Machi 2026", "tisa machi elfu mbili ishirini na sita"),
    ("1/2", "nusu"),
    ("3/4", "robo tatu"),
    ("50%", "asilimia hamsini"),
    ("2,5%", "asilimia mbili nukta tano"),
    ("50 %", "asilimia hamsini"),
    ("3.5", "tatu nukta tano"),
    ("1.000", "elfu moja"),
    ("1,234,567.89", "milioni moja elfu mia mbili thelathini na nne mia tano sitini na saba nukta nane tisa"),
    ("-5", "hasi tano"),
    ("100", "mia moja"),
    ("1999", "elfu moja mia tisa tisini na tisa"),
    ("TSh 5,000", "shilingi elfu tano"),
    ("$5.50", "dola tano na senti hamsini"),
    ("\u{20ac}10", "yuro kumi"),
    ("5000/=", "shilingi elfu tano"),
    ("5000 tsh", "shilingi elfu tano"),
    ("0712 345 678", "sifuri saba moja mbili tatu nne tano sita saba nane"),
    ("+255 712 345 678", "jumlisha mbili tano tano saba moja mbili tatu nne tano sita saba nane"),
    ("10-20", "kumi hadi ishirini"),
    ("Bw. Juma", "bwana juma"),
    ("Bi. Amina", "bibi amina"),
    ("Dkt. Amina", "daktari amina"),
    ("k.m. mbwa", "kwa mfano mbwa"),
    ("n.k.", "na kadhalika."),
    ("wa 1", "wa kwanza"),
    ("ya 2", "ya pili"),
    ("www.exemplo.invalid", "dabiliyu dabiliyu dabiliyu nukta exemplo nukta invalid"),
    ("user\u{40}exemplo.invalid", "user at exemplo nukta invalid"),
    ("ng'ombe", "\u{14b}ombe"),
    ("NG\u{2019}OMBE", "\u{14b}ombe"),
    ("Hello, world!", "hello, world!"),
    ("A & B", "a na b"),
    ("", ""),
    ("   ", ""),
    ("Zo\u{e9} Caf\u{e9}", "zoe cafe"),
    ("hello\u{2014}world", "hello \u{2014} world"),
    ("a\n\nb", "a\n\nb"),
    ("(habari)", "habari,"),
    ("Nina miaka 5.", "nina miaka tano."),
];

#[test]
fn a41_sw_normalisation_table() {
    let mut fails: Vec<String> = Vec::new();
    for (input, want) in NORM {
        let got = normalize(input);
        if got != *want {
            fails.push(format!("{:?}: got {:?} want {:?}", input, got, want));
        }
    }
    assert!(fails.is_empty(), "{} of {} wrong:\n{}", fails.len(), NORM.len(), fails.join("\n"));
}

#[test]
fn a41_sw_normalisation_has_at_least_50_cases() {
    assert!(NORM.len() >= 50);
}

#[test]
fn a41_sw_normalise_is_idempotent() {
    for (input, _) in NORM {
        let once = normalize(input);
        let twice = normalize(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", input);
    }
    for extra in ["Karibu Tanzania!\n\nAsante sana.", "1 2 3 4 5", "Bw. Bi. Dkt. Prof.", "http://exemplo.invalid/a/b?x=1", "saa 7:30 asubuhi", "+255 7"] {
        let once = normalize(extra);
        assert_eq!(once, normalize(&once), "not idempotent for {:?}", extra);
    }
}

#[test]
fn a41_sw_normalised_text_has_only_the_allowed_characters() {
    for (input, _) in NORM {
        for c in normalize(input).chars() {
            let ok = c.is_ascii_lowercase() || c == '\u{14b}' || c == ' ' || c == '-' || c == '\n' || ",;:.?!\u{2014}".contains(c);
            assert!(ok, "{:?}: {:?} in the output", input, c);
        }
    }
}

#[test]
fn a41_sw_ng_with_an_apostrophe_is_one_letter_only_before_a_letter() {
    assert_eq!(normalize("ng'ang'ania"), "\u{14b}a\u{14b}ania");
    // an apostrophe that is not after ng, or one at the end of a quotation, is just dropped
    assert_eq!(normalize("don't"), "dont");
    assert_eq!(normalize("'king'"), "king");
}

// ----------------------------------------------------------------------------------------------- sentences and pauses

#[test]
fn a41_sw_sentences() {
    let cases: &[(&str, &str)] = &[
        ("Habari yako?", "hab'ari j'ako?"),
        ("Mimi ni mwalimu.", "m'imi ni mwal'imu."),
        ("Asante sana, rafiki yangu.", "as'ante s'ana, raf'iki j'aNgu."),
        ("Tanzania ni nchi nzuri.", "tanzan'ia ni 'nCi nz'uri."),
        ("Saa 7:30 asubuhi", "s'aa m'oJa na n'usu asub'uhi"),
        ("Nina 21 vitabu.", "n'ina iSir'ini na m'oJa vit'abu."),
        ("5 km", "kilom'ita t'ano"),
        ("ng'ombe wawili", "N'ombe waw'ili"),
        ("Bw. Juma", "bw'ana J'uma"),
    ];
    for (text, want) in cases {
        assert_eq!(speak(text), d(want), "{}", text);
    }
}

#[test]
fn a41_sw_pauses_from_punctuation() {
    let segs = g2p("habari, sana. je? ndio! mimi \u{2014} wewe");
    let kinds: Vec<PauseKind> = segs
        .iter()
        .filter_map(|s| match s {
            Seg::Pause(k) => Some(*k),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, vec![PauseKind::Comma, PauseKind::Period, PauseKind::Question, PauseKind::Exclamation, PauseKind::Dash]);
}

#[test]
fn a41_sw_a_repeated_pause_and_a_leading_pause_are_dropped() {
    let segs = g2p("...habari!!!");
    assert_eq!(segs.len(), 2);
    assert!(matches!(segs[0], Seg::Word { .. }));
    assert_eq!(segs[1], Seg::Pause(PauseKind::Exclamation));
}

#[test]
fn a41_sw_paragraph_break_is_a_pause() {
    let segs = g2p("habari\n\nsana");
    assert!(segs.iter().any(|s| matches!(s, Seg::Pause(PauseKind::Paragraph))));
    assert_eq!(speak("habari\n\nsana"), d("hab'ari. s'ana"));
}

#[test]
fn a41_sw_a_hyphenated_word_is_two_words() {
    let segs = g2p("kiswahili-kingereza");
    let words = segs.iter().filter(|s| matches!(s, Seg::Word { .. })).count();
    assert_eq!(words, 2);
}

#[test]
fn a41_sw_a_word_without_a_vowel_is_spelled_by_letter_names() {
    // ccm: si si emu (a spelled letter is always stressed)
    assert_eq!(speak("CCM"), d("s'i s'i 'emu"));
    assert_eq!(speak("tv"), d("t'i v'i"));
}

#[test]
fn a41_sw_words_keep_the_text_in_the_segment() {
    let segs = g2p("Habari");
    match &segs[0] {
        Seg::Word { text, phones } => {
            assert_eq!(text, "habari");
            assert!(!phones.is_empty());
        }
        _ => panic!("not a word"),
    }
}

// ----------------------------------------------------------------------------------------------- robustness

#[test]
fn a41_sw_every_symbol_of_the_outputs_is_in_the_vocabulary() {
    for (name, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let s = sym(w);
            assert!(all_chars_in_vocab(&s), "{} ({}): {}", w, name, s);
        }
    }
    for (input, _) in NORM {
        let s = speak(input);
        assert!(all_chars_in_vocab(&s), "{:?}: {}", input, s);
    }
}

#[test]
fn a41_sw_nasty_inputs_do_not_panic() {
    let long_digits = "9".repeat(5000);
    let long_word = "a".repeat(20_000);
    let dots = "1.".repeat(1000);
    let mut nasty: Vec<String> = vec![
        "", " ", "...", "?!", "\u{2014}", "\n\n\n", "0", "-", "+", "%", "$", "1/0/0", "0/0/0", "99:99", "31/02/2026", "http://", "www.", "\u{40}", "a\u{40}b", "1:2:3:4", "::", "\u{663}\u{664}", "\u{301}", "ng'", "'ng'", "ng'ng'ng'", "\0", "\u{14b}", "mm", "nnn", "mbmbmb", "ny", "y", "yy", "TSh", "$ ", "-$5", "5 5 5 %", "+0", "0000000000000", "12:345", "1,2,3", "saa", "saa 99:99", "wa 1 2", "1-", "-1-2", "10-20-30",
    ]
    .into_iter()
    .map(|s| s.to_string())
    .collect();
    nasty.push(long_digits);
    nasty.push(long_word);
    nasty.push(dots);
    nasty.push("\u{1F600} \u{202E} \u{200B}habari".to_string());
    let mut soup = String::new();
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyz mnngychsw'.-,:/0123456789%$\u{14b}".chars().collect();
    let mut x: u64 = 12345;
    for _ in 0..4000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        soup.push(alphabet[((x >> 33) as usize) % alphabet.len()]);
    }
    nasty.push(soup);
    // every code point below U+0250
    let all: String = (1u32..0x250).filter_map(char::from_u32).collect();
    nasty.push(all);
    for t in &nasty {
        let n = normalize(t);
        let segs = g2p(t);
        let s = to_model_symbols_sw(&segs);
        assert!(all_chars_in_vocab(&s), "symbols outside the vocabulary for an input of {} chars: {:?}", t.chars().count(), s.chars().filter(|c| !VOCAB.contains(*c)).collect::<String>());
        assert_eq!(n, normalize(&n), "not idempotent for an input of {} chars", t.chars().count());
    }
}

#[test]
fn a41_sw_a_text_above_the_limit_is_refused_with_the_coded_error() {
    let big = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
}

#[test]
fn a41_sw_empty_and_blank_texts_give_nothing() {
    assert!(g2p("").is_empty());
    assert!(g2p("   \n ").is_empty());
    assert_eq!(speak("..."), "");
}

#[test]
fn a41_sw_huge_numbers_do_not_overflow() {
    let s = normalize("99999999999999999999999999999999");
    assert!(!s.is_empty());
    let t = normalize("18446744073709551616");
    assert!(!t.is_empty());
    assert_eq!(normalize("999999999999999"), num::cardinal(999_999_999_999_999).unwrap());
}

#[test]
fn a41_sw_the_ascii_phone_string_of_a_word() {
    assert_eq!(ascii_string_sw(&word_phones("mtu")), "' m= t u");
    assert_eq!(ascii_string_sw(&word_phones("nyumba")), "' J u m b a");
    assert_eq!(ascii_string_sw(&word_phones("chai")), "' tS a i");
}
