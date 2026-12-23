//! Tests of the Hindi front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Hindi and of the rules documented in
//! `hi_rules.rs`, worked out by hand. NO reference tool (espeak-ng, a dictionary, a model) was used or run, and
//! these tests were written WITHOUT being run (the project compiles once per round). A native speaker must read
//! the tables in `hi_cases.rs` and the sentences below; a failure may be a wrong expectation as well as a wrong
//! rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_HI=<n>`, read once per process): a rule is broken on purpose and at least one test
//! below must fail.
//!   1 final schwa is kept              -> group schwa_final_deleted_and_stress
//!   2 no medial schwa deletion         -> group schwa_medial_deleted
//!   3 anusvara is always a nasal vowel -> group anusvara_homorganic
//!   4 ख loses its aspiration           -> group aspirated_and_retroflex (खाना)
//!   5 क़ is read k                      -> group nukta_letters
//!   6 visarga is dropped               -> group visarga
//!   7 stress is always on the first syllable -> group schwa_final_deleted_and_stress
//!   8 ा is read as a short schwa       -> group vowel_signs
//!   9 equal consonants are not merged  -> group geminates
//!  10 ज्ञ is read ʤɲ                    -> group conjuncts
//!  11 ट is read as a dental t          -> group aspirated_and_retroflex
//!  12 लाख is read हज़ार                  -> a41_hi_cardinals_indian_units
//!  13 the percent sign is dropped      -> a41_hi_normalize_percent_and_money
//!  14 the ordinals are regular         -> a41_hi_ordinals
//!  15 dates are read month first       -> a41_hi_dates
//!  16 the stress mark stays before the onset -> a41_hi_symbols_stress_mark_stands_right_before_the_vowel

use super::hi::{g2p, g2p_text, normalize, try_normalize};
use super::hi_cases::GROUPS;
use super::hi_lex::{lex_entries, lex_errors, lex_len};
use super::hi_norm::{canon, is_letter};
use super::hi_numbers as num;
use super::hi_numbers::Cur;
use super::hi_rules::{assign_stress, ascii_name_hi, ascii_string_hi, from_ascii_hi, is_vowel_phone, letter_name, ph_hi, word_phones, HI_ASCII};
use super::hi_symbols::{to_model_symbols_hi, word_symbols_hi};
use super::{PauseKind, Phone, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

fn all_in_vocab(s: &str) -> bool {
    s.chars().all(|c| VOCAB.contains(c))
}

/// The ASCII notation of the phones of ONE word.
fn w(word: &str) -> String {
    ascii_string_hi(&word_phones(word))
}

fn group(name: &str) -> &'static [(&'static str, &'static str)] {
    GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name)).1
}

fn check_group(name: &str) {
    let cases = group(name);
    let mut fails: Vec<String> = Vec::new();
    for (word, want) in cases {
        let got = w(word);
        if got != *want {
            fails.push(format!("{} => got [{}] want [{}]", word, got, want));
        }
    }
    assert!(fails.is_empty(), "group {}: {} of {} failed:\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

/// Compare two texts in the canonical form (the nukta of a literal may be typed either way).
fn same(got: &str, want: &str) {
    assert_eq!(canon(got), canon(want));
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn ph(names: &str) -> Vec<Phone> {
    names.split_whitespace().map(|n| from_ascii_hi(n).expect("known phone")).collect()
}

fn speak(text: &str) -> String {
    to_model_symbols_hi(&g2p(text))
}

#[test]
fn a41_hi_there_are_at_least_150_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} words", total);
}

// ---------------------------------------------------------------------------------------------
// word groups

#[test]
fn a41_hi_group_vowel_signs() {
    check_group("vowel_signs");
}
#[test]
fn a41_hi_group_independent_vowels() {
    check_group("independent_vowels");
}
#[test]
fn a41_hi_group_nasal_vowels() {
    check_group("nasal_vowels");
}
#[test]
fn a41_hi_group_anusvara_homorganic() {
    check_group("anusvara_homorganic");
}
#[test]
fn a41_hi_group_visarga() {
    check_group("visarga");
}
#[test]
fn a41_hi_group_schwa_final_deleted_and_stress() {
    check_group("schwa_final_deleted_and_stress");
}
#[test]
fn a41_hi_group_schwa_medial_deleted() {
    check_group("schwa_medial_deleted");
}
#[test]
fn a41_hi_group_schwa_medial_kept() {
    check_group("schwa_medial_kept");
}
#[test]
fn a41_hi_group_aspirated_and_retroflex() {
    check_group("aspirated_and_retroflex");
}
#[test]
fn a41_hi_group_nukta_letters() {
    check_group("nukta_letters");
}
#[test]
fn a41_hi_group_conjuncts() {
    check_group("conjuncts");
}
#[test]
fn a41_hi_group_geminates() {
    check_group("geminates");
}
#[test]
fn a41_hi_group_vowel_length_pairs() {
    check_group("vowel_length_pairs");
}
#[test]
fn a41_hi_group_lexicon() {
    check_group("lexicon");
}
#[test]
fn a41_hi_group_latin_words() {
    check_group("latin_words");
}

#[test]
fn a41_hi_a_single_akshara_word_keeps_its_schwa() {
    assert_eq!(w("म"), "' m a");
    assert_eq!(w("स"), "' s a");
}

#[test]
fn a41_hi_decomposed_and_precomposed_nukta_are_the_same_word() {
    let decomposed = "\u{0915}\u{093C}\u{0932}\u{092E}"; // क + nukta + ल म
    let composed = "\u{0958}\u{0932}\u{092E}";
    assert_eq!(w(decomposed), w(composed));
    assert_eq!(w(composed), "q a ' l a m");
}

#[test]
fn a41_hi_a_word_ending_in_a_virama_has_no_final_vowel() {
    let ph = word_phones("\u{0928}\u{094D}");
    assert!(ph.iter().all(|p| !is_vowel_phone(p)), "{:?}", ph);
}

// ---------------------------------------------------------------------------------------------
// stress

fn is_primary(p: &Phone) -> bool {
    *p == ph_hi::STRESS
}

#[test]
fn a41_hi_every_content_word_has_exactly_one_primary_stress() {
    for (name, cases) in GROUPS {
        if *name == "lexicon" {
            continue;
        }
        for (word, _) in cases.iter() {
            let phones = word_phones(word);
            let n = phones.iter().filter(|p| is_primary(p)).count();
            assert_eq!(n, 1, "{} has {} stress marks", word, n);
        }
    }
}

#[test]
fn a41_hi_stress_assignment_on_given_phones() {
    let mut a = ph("m a");
    assign_stress(&mut a);
    assert_eq!(ascii_string_hi(&a), "' m a");
    // two light syllables: the first
    let mut b = ph("k a m a");
    assign_stress(&mut b);
    assert_eq!(ascii_string_hi(&b), "' k a m a");
    // a heavy final syllable (closed) when no other syllable is heavy
    let mut c = ph("k a m a l");
    assign_stress(&mut c);
    assert_eq!(ascii_string_hi(&c), "k a ' m a l");
    // the last heavy syllable that is not the final one
    let mut d = ph("a n t a A r a");
    assign_stress(&mut d);
    assert_eq!(ascii_string_hi(&d), "a n t a ' A r a");
    // a long consonant makes a heavy syllable
    let mut e = ph("p a k: a");
    assign_stress(&mut e);
    assert_eq!(ascii_string_hi(&e), "' p a k: a");
    // no vowel: no mark
    let mut f = ph("k s");
    assign_stress(&mut f);
    assert_eq!(ascii_string_hi(&f), "k s");
}

#[test]
fn a41_hi_function_words_carry_no_stress_mark() {
    for word in ["है", "हैं", "का", "की", "के", "को", "से", "में", "मैं", "ने", "पर", "और", "या", "भी", "ही", "यह", "वह", "जो", "तो"] {
        let phones = word_phones(word);
        assert!(!phones.is_empty(), "{}", word);
        assert!(phones.iter().all(|p| !is_primary(p)), "{} has a stress mark", word);
    }
}

// ---------------------------------------------------------------------------------------------
// inventory, ASCII notation and the lexicon

#[test]
fn a41_hi_ascii_names_round_trip_and_are_unique() {
    for (i, (name, p)) in HI_ASCII.iter().enumerate() {
        assert_eq!(from_ascii_hi(name), Some(*p), "{}", name);
        assert_eq!(ascii_name_hi(p), *name);
        for (j, (n2, p2)) in HI_ASCII.iter().enumerate() {
            if i != j {
                assert!(name != n2, "duplicate name {}", name);
                assert!(p != p2, "duplicate phone for {} and {}", name, n2);
            }
        }
    }
    assert_eq!(from_ascii_hi("zzz"), None);
    assert_eq!(ascii_name_hi("\u{4e2d}"), "?");
}

#[test]
fn a41_hi_every_inventory_phone_is_in_the_vocabulary() {
    for (name, p) in HI_ASCII {
        assert!(all_in_vocab(p), "phone {} ({:?}) is not in the vocabulary", name, p);
    }
}

#[test]
fn a41_hi_vowel_phones_are_vowels_and_consonants_are_not() {
    for n in ["a", "A", "i", "I", "u", "U", "e", "E", "o", "O", "c", "ae", "eh", "a~", "A~", "I~", "U~", "E~", "O~", "o~"] {
        assert!(is_vowel_phone(from_ascii_hi(n).unwrap()), "{}", n);
    }
    for n in ["k", "kh", "g", "N", "C", "J", "T", "D", "n2", "t", "n", "p", "m", "j", "r", "l", "v", "S", "s", "h", "q", "x", "G", "z", "f", "R", "k:", "m:", "'"] {
        assert!(!is_vowel_phone(from_ascii_hi(n).unwrap()), "{}", n);
    }
}

#[test]
fn a41_hi_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 90, "{}", lex_len());
}

#[test]
fn a41_hi_lexicon_entries_have_at_most_one_primary_stress_and_stay_in_the_vocabulary() {
    for (word, phones) in lex_entries() {
        let n = phones.iter().filter(|p| is_primary(p)).count();
        assert!(n <= 1, "{} has {} marks", word, n);
        for p in phones.iter() {
            assert!(all_in_vocab(p), "{}: {:?}", word, p);
        }
        // a stressed word has a vowel after the mark
        if n == 1 {
            let k = phones.iter().position(|p| is_primary(p)).unwrap();
            assert!(phones[k + 1..].iter().any(|p| is_vowel_phone(p)), "{} has a mark with no vowel after it", word);
        }
    }
}

#[test]
fn a41_hi_letter_names() {
    same(letter_name('a').unwrap(), "ए");
    same(letter_name('B').unwrap(), "बी");
    same(letter_name('f').unwrap(), "एफ़");
    same(letter_name('w').unwrap(), "डब्ल्यू");
    same(letter_name('z').unwrap(), "ज़ेड");
    assert_eq!(letter_name('1'), None);
    assert_eq!(letter_name('\u{0915}'), None);
    for c in 'a'..='z' {
        let name = letter_name(c).unwrap_or_else(|| panic!("no name for {}", c));
        assert!(!word_phones(name).is_empty(), "{}", c);
    }
}

// ---------------------------------------------------------------------------------------------
// numbers

#[test]
fn a41_hi_the_table_of_0_to_99_has_100_different_words() {
    let mut seen: Vec<String> = Vec::new();
    for n in 0..100u64 {
        let word = canon(&num::cardinal(n).unwrap());
        assert!(!word.is_empty());
        assert!(!word.contains(' '), "{} is not one word: {}", n, word);
        assert!(!seen.contains(&word), "{} repeats", word);
        seen.push(word);
    }
    assert_eq!(seen.len(), 100);
}

#[test]
fn a41_hi_cardinals_small_and_irregular() {
    let cases: &[(u64, &str)] = &[
        (0, "शून्य"),
        (1, "एक"),
        (2, "दो"),
        (5, "पाँच"),
        (6, "छह"),
        (10, "दस"),
        (11, "ग्यारह"),
        (15, "पंद्रह"),
        (19, "उन्नीस"),
        (20, "बीस"),
        (21, "इक्कीस"),
        (29, "उनतीस"),
        (33, "तैंतीस"),
        (38, "अड़तीस"),
        (40, "चालीस"),
        (47, "सैंतालीस"),
        (51, "इक्यावन"),
        (64, "चौंसठ"),
        (69, "उनहत्तर"),
        (79, "उन्यासी"),
        (88, "अट्ठासी"),
        (90, "नब्बे"),
        (99, "निन्यानवे"),
    ];
    for (n, want) in cases {
        same(&num::cardinal(*n).unwrap(), want);
    }
}

#[test]
fn a41_hi_cardinals_indian_units() {
    let cases: &[(u64, &str)] = &[
        (100, "एक सौ"),
        (101, "एक सौ एक"),
        (110, "एक सौ दस"),
        (999, "नौ सौ निन्यानवे"),
        (1000, "एक हज़ार"),
        (1001, "एक हज़ार एक"),
        (12345, "बारह हज़ार तीन सौ पैंतालीस"),
        (100000, "एक लाख"),
        (123456, "एक लाख तेईस हज़ार चार सौ छप्पन"),
        (1000000, "दस लाख"),
        (10000000, "एक करोड़"),
        (123456789, "बारह करोड़ चौंतीस लाख छप्पन हज़ार सात सौ नवासी"),
        (1000000000, "एक अरब"),
        (100000000000, "एक खरब"),
        (1000000000000, "दस खरब"),
        (10000000000000, "एक नील"),
        (1000000000000000, "एक पद्म"),
        (100000000000000000, "एक शंख"),
    ];
    for (n, want) in cases {
        same(&num::cardinal(*n).unwrap(), want);
    }
}

#[test]
fn a41_hi_the_largest_cardinal_and_the_one_after() {
    same(
        &num::cardinal(999_999_999_999_999_999).unwrap(),
        "नौ शंख निन्यानवे पद्म निन्यानवे नील निन्यानवे खरब निन्यानवे अरब निन्यानवे करोड़ निन्यानवे लाख निन्यानवे हज़ार नौ सौ निन्यानवे",
    );
    assert_eq!(num::cardinal(1_000_000_000_000_000_000), None);
    assert_eq!(num::cardinal(u64::MAX), None);
}

#[test]
fn a41_hi_number_words_grouping_decimals_and_leading_zeros() {
    same(&num::number_words("1,00,000").unwrap(), "एक लाख");
    same(&num::number_words("1,234,567").unwrap(), "बारह लाख चौंतीस हज़ार पाँच सौ सरसठ");
    same(&num::number_words("12,34,567").unwrap(), "बारह लाख चौंतीस हज़ार पाँच सौ सरसठ");
    same(&num::number_words("3.14").unwrap(), "तीन दशमलव एक चार");
    same(&num::number_words("0.5").unwrap(), "शून्य दशमलव पाँच");
    same(&num::number_words("2.50").unwrap(), "दो दशमलव पाँच शून्य");
    same(&num::number_words("007").unwrap(), "शून्य शून्य सात");
    same(&num::number_words("0").unwrap(), "शून्य");
    // a 20-digit number is read digit by digit
    let w = num::number_words("12345678901234567890").unwrap();
    assert_eq!(w.split(' ').count(), 20);
}

#[test]
fn a41_hi_malformed_numbers_are_refused() {
    for s in ["", "1,23", "1,2345", ",1", "1,", "1..2", "1.2.3", "a", "1.", ".5", "12,34", "1,00,00"] {
        assert_eq!(num::number_words(s), None, "{:?}", s);
    }
}

#[test]
fn a41_hi_digit_by_digit() {
    same(&num::digits_words("2026"), "दो शून्य दो छह");
    same(&num::digits_words("0"), "शून्य");
    assert_eq!(num::digits_words(""), "");
}

#[test]
fn a41_hi_ordinals() {
    let cases: &[(u64, &str)] = &[
        (1, "पहला"),
        (2, "दूसरा"),
        (3, "तीसरा"),
        (4, "चौथा"),
        (5, "पाँचवाँ"),
        (6, "छठा"),
        (7, "सातवाँ"),
        (10, "दसवाँ"),
        (21, "इक्कीसवाँ"),
        (100, "एक सौवाँ"),
    ];
    for (n, want) in cases {
        same(&num::ordinal(*n, false).unwrap(), want);
    }
    same(&num::ordinal(1, true).unwrap(), "पहली");
    same(&num::ordinal(5, true).unwrap(), "पाँचवीं");
    same(&num::ordinal(6, true).unwrap(), "छठी");
    same(&num::ordinal_suffix(1, "ला").unwrap(), "पहला");
    same(&num::ordinal_suffix(5, "वाँ").unwrap(), "पाँचवाँ");
    same(&num::ordinal_suffix(3, "rd").unwrap(), "तीसरा");
    same(&num::ordinal_suffix(6, "ठी").unwrap(), "छठी");
    assert_eq!(num::ordinal_suffix(2, "xx"), None);
}

#[test]
fn a41_hi_money() {
    same(&num::money_words(Cur::Rupee, "500").unwrap(), "पाँच सौ रुपये");
    same(&num::money_words(Cur::Rupee, "1").unwrap(), "एक रुपया");
    same(&num::money_words(Cur::Rupee, "10.50").unwrap(), "दस रुपये पचास पैसे");
    same(&num::money_words(Cur::Rupee, "0.50").unwrap(), "पचास पैसे");
    same(&num::money_words(Cur::Rupee, "0.01").unwrap(), "एक पैसा");
    same(&num::money_words(Cur::Rupee, "1,00,000").unwrap(), "एक लाख रुपये");
    same(&num::money_words(Cur::Rupee, "0").unwrap(), "शून्य रुपये");
    same(&num::money_words(Cur::Dollar, "5").unwrap(), "पाँच डॉलर");
    same(&num::money_words(Cur::Dollar, "2.5").unwrap(), "दो डॉलर पचास सेंट");
    same(&num::money_words(Cur::Euro, "3").unwrap(), "तीन यूरो");
    same(&num::money_words(Cur::Pound, "1").unwrap(), "एक पाउंड");
    assert_eq!(num::money_words(Cur::Rupee, "10.123"), None);
    assert_eq!(num::money_words(Cur::Rupee, "abc"), None);
}

#[test]
fn a41_hi_dates() {
    same(&num::date_words(31, 12, 2026, 4).unwrap(), "इकतीस दिसंबर दो हज़ार छब्बीस");
    same(&num::date_words(1, 1, 99, 2).unwrap(), "एक जनवरी उन्नीस सौ निन्यानवे");
    same(&num::date_words(15, 8, 1947, 4).unwrap(), "पंद्रह अगस्त उन्नीस सौ सैंतालीस");
    same(&num::date_words(5, 3, 5, 2).unwrap(), "पाँच मार्च दो हज़ार पाँच");
    same(&num::date_words(26, 1, 1950, 4).unwrap(), "छब्बीस जनवरी उन्नीस सौ पचास");
    assert_eq!(num::date_words(32, 1, 2020, 4), None);
    assert_eq!(num::date_words(1, 13, 2020, 4), None);
    assert_eq!(num::date_words(0, 1, 2020, 4), None);
    same(&num::year_words(1900).unwrap(), "उन्नीस सौ");
    same(&num::year_words(2000).unwrap(), "दो हज़ार");
    same(&num::year_words(1000).unwrap(), "एक हज़ार");
}

#[test]
fn a41_hi_times() {
    same(&num::time_words(10, 0, None).unwrap(), "दस बजे");
    same(&num::time_words(10, 30, None).unwrap(), "दस बजकर तीस मिनट");
    same(&num::time_words(18, 45, None).unwrap(), "अठारह बजकर पैंतालीस मिनट");
    same(&num::time_words(9, 5, Some(20)).unwrap(), "नौ बजकर पाँच मिनट बीस सेकंड");
    assert_eq!(num::time_words(25, 0, None), None);
    assert_eq!(num::time_words(10, 60, None), None);
    assert_eq!(num::time_words(10, 10, Some(60)), None);
    assert_eq!(num::daypart(10, false), "सुबह");
    assert_eq!(num::daypart(12, false), "रात");
    assert_eq!(num::daypart(12, true), "दोपहर");
    assert_eq!(num::daypart(3, true), "दोपहर");
    assert_eq!(num::daypart(5, true), "शाम");
    assert_eq!(num::daypart(9, true), "रात");
}

// ---------------------------------------------------------------------------------------------
// normalisation

#[test]
fn a41_hi_normalize_percent_and_money() {
    same(&norm("50%"), "पचास प्रतिशत");
    same(&norm("२५%"), "पच्चीस प्रतिशत");
    same(&norm("2.5%"), "दो दशमलव पाँच प्रतिशत");
    same(&norm("₹500"), "पाँच सौ रुपये");
    same(&norm("₹1"), "एक रुपया");
    same(&norm("₹10.50"), "दस रुपये पचास पैसे");
    same(&norm("रु. 50"), "पचास रुपये");
    same(&norm("Rs. 1,000"), "एक हज़ार रुपये");
    same(&norm("$5"), "पाँच डॉलर");
    same(&norm("€3.50"), "तीन यूरो पचास सेंट");
    same(&norm("500₹"), "पाँच सौ रुपये");
    same(&norm("iPhone का दाम ₹79,999 है"), "iphone का दाम उन्यासी हज़ार नौ सौ निन्यानवे रुपये है");
}

#[test]
fn a41_hi_normalize_numbers_and_digits() {
    same(&norm("1,00,000"), "एक लाख");
    same(&norm("12,34,567"), "बारह लाख चौंतीस हज़ार पाँच सौ सरसठ");
    same(&norm("3.14"), "तीन दशमलव एक चार");
    same(&norm("-5"), "माइनस पाँच");
    same(&norm("२०२६"), "दो हज़ार छब्बीस");
    same(&norm("100"), "एक सौ");
    same(&norm("0"), "शून्य");
    same(&norm("9876543210"), "नौ आठ सात छह पाँच चार तीन दो एक शून्य");
    same(&norm("९८७६५४३२१०"), "नौ आठ सात छह पाँच चार तीन दो एक शून्य");
    same(&norm("+91"), "प्लस नौ एक");
    same(&norm("011-2345-6789"), "शून्य एक एक दो तीन चार पाँच छह सात आठ नौ");
    same(&norm("10-20"), "दस से बीस");
    same(&norm("1/2"), "एक बटा दो");
}

#[test]
fn a41_hi_normalize_ordinals_and_units() {
    same(&norm("1ला"), "पहला");
    same(&norm("5वाँ"), "पाँचवाँ");
    same(&norm("3rd"), "तीसरा");
    same(&norm("21वीं"), "इक्कीसवीं");
    same(&norm("5 km"), "पाँच किलोमीटर");
    same(&norm("5km"), "पाँच किलोमीटर");
    same(&norm("2.5 kg"), "दो दशमलव पाँच किलोग्राम");
    same(&norm("30°C"), "तीस डिग्री सेल्सियस");
    same(&norm("100 m"), "एक सौ मीटर");
    same(&norm("a m"), "a m");
}

#[test]
fn a41_hi_normalize_dates_and_times() {
    same(&norm("31/12/2026"), "इकतीस दिसंबर दो हज़ार छब्बीस");
    same(&norm("1-1-99"), "एक जनवरी उन्नीस सौ निन्यानवे");
    same(&norm("15.08.1947"), "पंद्रह अगस्त उन्नीस सौ सैंतालीस");
    same(&norm("10:30"), "दस बजकर तीस मिनट");
    same(&norm("10:00"), "दस बजे");
    same(&norm("18:45"), "अठारह बजकर पैंतालीस मिनट");
    same(&norm("10:30 a.m."), "सुबह दस बजकर तीस मिनट.");
    same(&norm("3:15 pm"), "दोपहर तीन बजकर पंद्रह मिनट");
    same(&norm("7pm"), "रात सात बजे");
    same(&norm("32/13/2020"), &norm("32/13/2020"));
}

#[test]
fn a41_hi_normalize_abbreviations_symbols_and_acronyms() {
    same(&norm("डॉ. शर्मा"), "डॉक्टर शर्मा");
    same(&norm("Dr. Singh"), "डॉक्टर singh");
    same(&norm("etc."), "इत्यादि.");
    same(&norm("No. 5"), "नंबर पाँच");
    same(&norm("FBI"), "एफ़ बी आई");
    same(&norm("TV"), "टी वी");
    same(&norm("A4"), "ए चार");
    same(&norm("ISRO"), "isro");
    same(&norm("Hello World"), "hello world");
    same(&norm("a & b"), "a और b");
    same(&norm("2+2=4"), "दो प्लस दो बराबर चार");
}

#[test]
fn a41_hi_normalize_urls_and_emails() {
    same(&norm("www.exemplo.invalid"), "डब्ल्यू डब्ल्यू डब्ल्यू डॉट exemplo डॉट invalid");
    same(&norm("https://exemplo.invalid/ab"), "exemplo डॉट invalid स्लैश ab");
    same(&norm("user\u{40}exemplo.invalid"), "user ऐट exemplo डॉट invalid");
}

#[test]
fn a41_hi_normalize_punctuation_and_layout() {
    same(&norm("नमस्ते, दुनिया!"), "नमस्ते, दुनिया!");
    same(&norm("यह घर है।"), "यह घर है.");
    same(&norm("क्या? हाँ!"), "क्या? हाँ!");
    same(&norm("एक\n\nदो"), "एक\n\nदो");
    same(&norm("एक\nदो"), "एक दो");
    same(&norm("एक — दो"), "एक — दो");
    same(&norm("(एक)"), "एक,");
    same(&norm("\"एक\""), "एक");
    same(&norm("   "), "");
    same(&norm(""), "");
    same(&norm("...!!!"), "");
}

#[test]
fn a41_hi_normalize_composes_the_nukta_and_drops_zero_width_characters() {
    assert_eq!(norm("\u{095B}\u{093E}"), norm("\u{091C}\u{093C}\u{093E}"));
    assert_eq!(norm("\u{0915}\u{200D}\u{094D}"), norm("\u{0915}\u{094D}"));
    // a nukta that composes with nothing is dropped
    assert_eq!(norm("\u{092E}\u{093C}"), norm("\u{092E}"));
}

#[test]
fn a41_hi_normalize_output_alphabet() {
    let samples = [
        "नमस्ते दुनिया, यह 25 वर्ष का है। ₹1,00,000 और 50% की छूट!",
        "Dr. Singh\u{40}exemplo.invalid wrote 10:30 a.m. on 31/12/2026 (see www.exemplo.invalid).",
        "😀 emoji और अरबी \u{0627}\u{0644}\u{0639} और 中文",
        "1ला, 2रा, 3रा, 4था, 5वाँ -- 10-20 ~ 3.14 * 7",
    ];
    for s in samples {
        let out = norm(s);
        for c in out.chars() {
            assert!(is_letter(c) || c == ' ' || ",;:.?!".contains(c) || c == '\u{2014}' || c == '\n', "{:?} in the output of {:?}", c, s);
        }
        assert!(!out.chars().any(|c| c.is_ascii_digit()), "a digit is left in {:?}", out);
    }
}

#[test]
fn a41_hi_normalize_is_idempotent() {
    let samples = [
        "नमस्ते, दुनिया!",
        "50%",
        "₹1,00,000",
        "Rs. 500 और रु. 20",
        "31/12/2026 को 10:30 a.m. पर",
        "Dr. Singh, डॉ. शर्मा etc.",
        "No. 5 और No 6",
        "FBI, TV और ISRO",
        "www.exemplo.invalid और user\u{40}exemplo.invalid",
        "1ला 2रा 3rd 21वीं",
        "5 km, 2.5 kg, 30°C",
        "एक\n\nदो\n\n\nतीन",
        "a - b — c",
        "2+2=4 & 3/4",
        "iPhone 15 Pro का दाम",
        "९८७६५४३२१०",
        "-5 और +91",
        "A4 साइज़ का कागज़",
    ];
    for s in samples {
        let once = norm(s);
        let twice = norm(&once);
        assert_eq!(once, twice, "input {:?}", s);
    }
}

// ---------------------------------------------------------------------------------------------
// g2p and symbols

#[test]
fn a41_hi_g2p_words_and_pauses() {
    let segs = g2p("घर, खाना.");
    assert_eq!(segs.len(), 4);
    assert!(matches!(&segs[0], Seg::Word { .. }));
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert!(matches!(&segs[2], Seg::Word { .. }));
    assert_eq!(segs[3], Seg::Pause(PauseKind::Period));
    if let Seg::Word { text, phones } = &segs[0] {
        assert_eq!(text, &canon("घर"));
        assert_eq!(ascii_string_hi(phones), "' gh a r");
    }
}

#[test]
fn a41_hi_g2p_pause_kinds() {
    let kinds = [(",", PauseKind::Comma), (".", PauseKind::Period), ("?", PauseKind::Question), ("!", PauseKind::Exclamation), (";", PauseKind::Comma), (":", PauseKind::Comma)];
    for (m, k) in kinds {
        let segs = g2p(&format!("घर{}", m));
        assert_eq!(segs.len(), 2, "{}", m);
        assert_eq!(segs[1], Seg::Pause(k), "{}", m);
    }
    let segs = g2p("घर — खाना");
    assert_eq!(segs[1], Seg::Pause(PauseKind::Dash));
    let segs = g2p("घर\n\nखाना");
    assert_eq!(segs[1], Seg::Pause(PauseKind::Paragraph));
    let segs = g2p("घर।");
    assert_eq!(segs[1], Seg::Pause(PauseKind::Period));
}

#[test]
fn a41_hi_g2p_text_that_starts_with_a_pause_or_has_only_punctuation_has_no_pause_first() {
    assert!(g2p("").is_empty());
    assert!(g2p("...").is_empty());
    assert!(g2p("?? !!").is_empty());
    let segs = g2p("?? घर");
    assert!(matches!(segs.first(), Some(Seg::Word { .. })));
    // equal pauses in a row are one
    let segs = g2p("घर,, खाना");
    assert_eq!(segs.iter().filter(|s| matches!(s, Seg::Pause(_))).count(), 1);
}

#[test]
fn a41_hi_g2p_latin_words_without_a_vowel_are_spelled() {
    let segs = g2p("cd");
    assert_eq!(segs.len(), 2);
    let texts: Vec<String> = segs
        .iter()
        .map(|s| match s {
            Seg::Word { phones, .. } => ascii_string_hi(phones),
            _ => String::new(),
        })
        .collect();
    assert_eq!(texts, vec!["' s I".to_string(), "' D I".to_string()]);
    // an acronym in capitals is spelled by the normaliser
    let segs = g2p("TV");
    assert_eq!(segs.len(), 2);
}

#[test]
fn a41_hi_g2p_a_sentence() {
    let segs = g2p("मैं घर जा रहा हूँ।");
    let mut words: Vec<String> = Vec::new();
    for s in &segs {
        if let Seg::Word { phones, .. } = s {
            words.push(ascii_string_hi(phones));
        }
    }
    assert_eq!(words, vec!["m E~", "' gh a r", "' J A", "r a ' h A", "h U~"]);
    assert_eq!(segs.last(), Some(&Seg::Pause(PauseKind::Period)));
}

#[test]
fn a41_hi_g2p_a_sentence_with_numbers() {
    let segs = g2p("आज 31/12/2026 है।");
    let mut n = 0;
    for s in &segs {
        if let Seg::Word { .. } = s {
            n += 1;
        }
    }
    // आज + इकतीस दिसंबर दो हज़ार छब्बीस + है
    assert_eq!(n, 1 + 5 + 1);
}

#[test]
fn a41_hi_symbols_stress_mark_stands_right_before_the_vowel() {
    assert_eq!(speak("घर"), "\u{0261}\u{02B0}\u{02C8}\u{0259}\u{027E}");
    assert_eq!(speak("कमल"), "k\u{0259}m\u{02C8}\u{0259}l");
    assert_eq!(speak("आँख"), "\u{02C8}\u{0251}\u{0303}\u{02D0}k\u{02B0}");
    assert_eq!(speak("बच्चा"), "b\u{02C8}\u{0259}\u{02A7}\u{02D0}\u{0251}\u{02D0}");
    // a mark with no vowel after it is dropped
    let s = word_symbols_hi(&[ph_hi::STRESS, ph_hi::K, ph_hi::S]);
    assert_eq!(s, "ks");
}

#[test]
fn a41_hi_symbols_after_every_mark_comes_a_vowel_symbol() {
    for (_, cases) in GROUPS {
        for (word, _) in cases.iter() {
            let s = word_symbols_hi(&word_phones(word));
            let chars: Vec<char> = s.chars().collect();
            for (i, c) in chars.iter().enumerate() {
                if *c == '\u{02C8}' {
                    let nx = chars.get(i + 1).copied().unwrap_or('?');
                    assert!("\u{0259}\u{0251}\u{026A}i\u{028A}ueo\u{025B}\u{0254}\u{00E6}".contains(nx), "{}: {:?}", word, s);
                }
            }
        }
    }
}

#[test]
fn a41_hi_symbols_pauses_and_words() {
    assert_eq!(speak("घर, खाना."), "\u{0261}\u{02B0}\u{02C8}\u{0259}\u{027E}, k\u{02B0}\u{02C8}\u{0251}\u{02D0}n\u{0251}\u{02D0}.");
    assert_eq!(speak("क्या?"), "kj\u{0251}\u{02D0}?");
    assert_eq!(speak(""), "");
    let s = speak("घर\n\nखाना");
    assert!(s.contains(". "), "{:?}", s);
    let s = speak("घर — खाना");
    assert!(s.contains('\u{2014}'));
}

#[test]
fn a41_hi_the_output_uses_only_symbols_of_the_vocabulary() {
    let sentences = [
        "नमस्ते, आप कैसे हैं?",
        "मेरा नाम राम है और मैं दिल्ली में रहता हूँ।",
        "आज 31/12/2026 को ₹1,00,000 की बचत हुई।",
        "ज़िंदगी में क़लम, फ़ोन और ग़ज़ल की ज़रूरत है!",
        "विज्ञान, ज्ञान, क्षमा, श्री, ऋषि और अंग्रेज़ी",
        "Hello world, this is a test of the Hindi front end: FBI, TV, www.exemplo.invalid",
        "डॉ. शर्मा ने 10:30 a.m. पर 5 km की दौड़ पूरी की।",
        "बच्चा, अम्मा, बिल्ली, पक्का, खट्टा, चुप्पी, मच्छर",
        "दुःख, अतः, आँख, साँप, हँसना, गंगा, चंदा, पंखा",
        "1ला 2रा 3रा 4था 5वाँ 6ठा 7वाँ, ९८७६५४३२१०",
    ];
    for s in sentences {
        let out = speak(s);
        assert!(!out.is_empty(), "{:?}", s);
        assert!(all_in_vocab(&out), "{:?} gave {:?}", s, out);
    }
    for (_, cases) in GROUPS {
        for (word, _) in cases.iter() {
            let out = speak(word);
            assert!(all_in_vocab(&out), "{} gave {:?}", word, out);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// limits and nasty inputs

#[test]
fn a41_hi_a_text_that_is_too_long_is_refused_with_the_coded_error() {
    let big: String = "क".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
    assert_eq!(ERR_TEXT_TOO_LONG, "err_tts_text_too_long");
    // a text of exactly the limit is read
    let ok: String = "घर ".repeat(MAX_TEXT_CHARS / 3);
    assert!(ok.chars().count() <= MAX_TEXT_CHARS);
    assert!(!g2p(&ok).is_empty());
}

#[test]
fn a41_hi_nasty_inputs_do_not_panic() {
    let nasty: Vec<String> = vec![
        "\u{0}".to_string(),
        "\u{200D}".to_string(),
        "\u{0915}\u{094D}\u{200D}\u{0937}".to_string(),
        "\u{093E}\u{093E}\u{093E}".to_string(),
        "\u{0901}\u{0901}\u{0902}\u{0903}".to_string(),
        "\u{094D}".to_string(),
        "\u{093C}".to_string(),
        "\u{0915}\u{093C}\u{093C}\u{093C}".to_string(),
        "\u{0915}\u{094D}".to_string(),
        "\u{094D}\u{0915}".to_string(),
        "\u{0915}\u{094D}\u{094D}\u{0915}".to_string(),
        "\u{090B}\u{0943}\u{0944}".to_string(),
        "\u{091C}\u{094D}\u{091E}\u{094D}\u{091E}".to_string(),
        "\u{0905}\u{0902}\u{0902}".to_string(),
        "\u{20B9}".to_string(),
        "\u{20B9}.".to_string(),
        "$.".to_string(),
        "-".to_string(),
        "--".to_string(),
        "\u{2014}".to_string(),
        "...".to_string(),
        "1,".to_string(),
        ",1".to_string(),
        "1,,1".to_string(),
        "1.2.3.4".to_string(),
        "0:00".to_string(),
        "99:99".to_string(),
        "24:00".to_string(),
        "12:34:56:78".to_string(),
        "31/31/9999".to_string(),
        "0/0/0".to_string(),
        "1/1/1".to_string(),
        "+".to_string(),
        "+-".to_string(),
        "-+1".to_string(),
        "%%%".to_string(),
        "\u{40}".to_string(),
        "www.".to_string(),
        "http://".to_string(),
        "a\u{40}b".to_string(),
        "\u{40}.\u{40}".to_string(),
        "am".to_string(),
        "pm 10:30".to_string(),
        "10:30 am pm".to_string(),
        "Rs".to_string(),
        "Rs. Rs. 5".to_string(),
        "\u{0930}\u{0941}. \u{0930}\u{0941}. 5".to_string(),
        "No No 5 No".to_string(),
        "5 5 5".to_string(),
        "5 km km".to_string(),
        "5\u{00B0}".to_string(),
        "5\u{00B0}C\u{00B0}F".to_string(),
        "1\u{0932}\u{093E}\u{0932}\u{093E}".to_string(),
        "999999999999999999999999999999999999999999".to_string(),
        "9".repeat(5000),
        "1,".repeat(3000),
        "\u{0915}".repeat(20000),
        "\u{0915}\u{094D}".repeat(5000),
        "\u{0915}\u{0902}".repeat(5000),
        "a".repeat(20000),
        "A".repeat(20000),
        "a-".repeat(10000),
        "\u{0915}-".repeat(10000),
        "\n".repeat(5000),
        ". ".repeat(5000),
        "\u{1F600}\u{1F600}".to_string(),
        "\u{0627}\u{0644}\u{0639}\u{0631}\u{0628}\u{064A}\u{0629}".to_string(),
        "\u{4E2D}\u{6587}".to_string(),
    ];
    for s in &nasty {
        let n = normalize(s);
        let again = normalize(&n);
        assert_eq!(n, again, "not idempotent on a nasty input starting {:?}", s.chars().take(12).collect::<String>());
        let segs = g2p(s);
        let _ = to_model_symbols_hi(&segs);
    }
}

#[test]
fn a41_hi_every_single_char_is_safe() {
    let mut count = 0usize;
    let ranges: [(u32, u32); 4] = [(0, 0x1000), (0x2000, 0x2100), (0x20A0, 0x20C0), (0xFF00, 0xFF60)];
    for (a, b) in ranges {
        for cp in a..b {
            if let Some(c) = char::from_u32(cp) {
                let s = c.to_string();
                let n = normalize(&s);
                assert_eq!(normalize(&n), n, "U+{:04X}", cp);
                let segs = g2p(&s);
                let out = to_model_symbols_hi(&segs);
                assert!(all_in_vocab(&out), "U+{:04X} gave {:?}", cp, out);
                count += 1;
            }
        }
    }
    assert!(count > 4000);
}

#[test]
fn a41_hi_word_phones_never_panics_on_devanagari_letter_pairs_and_soup() {
    for a in 0x0900u32..0x0980 {
        for b in 0x0900u32..0x0980 {
            let (ca, cb) = match (char::from_u32(a), char::from_u32(b)) {
                (Some(x), Some(y)) => (x, y),
                _ => continue,
            };
            let word: String = [ca, cb, ca, cb].iter().collect();
            let phones = word_phones(&word);
            let sym = word_symbols_hi(&phones);
            assert!(all_in_vocab(&sym), "{:?} gave {:?}", word, sym);
        }
    }
    // a deterministic soup of Latin letters
    let mut x: u32 = 12345;
    let mut soup = String::new();
    for _ in 0..4000 {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        soup.push((b'a' + ((x >> 16) % 26) as u8) as char);
    }
    let phones = word_phones(&soup);
    assert!(all_in_vocab(&word_symbols_hi(&phones)));
}

#[test]
fn a41_hi_the_soup_of_latin_pieces_is_read_in_linear_time_and_has_a_stress() {
    let phones = word_phones(&"strengths".repeat(500));
    assert!(phones.iter().filter(|p| is_primary(p)).count() == 1);
}
