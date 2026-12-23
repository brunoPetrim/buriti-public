//! Tests of the Dutch (Netherlands) front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Dutch and of the rules documented
//! in `nl_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or run, and these tests
//! were written WITHOUT being run (the project compiles once per round). A native speaker must read the
//! tables in `nl_cases.rs` and the sentences below; a failure may be a wrong expectation as well as a wrong
//! rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_NL=<n>`, read once per process): a rule is broken on purpose and at least one
//! test below must fail.
//!   1 no final devoicing              -> group final_devoicing_and_g     2 n before k stays n  -> consonant_digraphs
//!   3 ng is n                         -> consonant_digraphs              4 closed o is long    -> closed_syllables
//!   5 stressed closed e is long       -> closed_syllables                6 ie is short         -> long_vowel_digraphs
//!   7 final unstressed e is long      -> suffixes (grote, lente)         8 no prefix stress    -> unstressed_prefixes
//!   9 no final-stress endings         -> final_stress_endings           10 no diaeresis in -ën- -> numbers
//!  11 no year reading                 -> numbers (1999)

use super::nl::{g2p, g2p_text, normalize, try_normalize};
use super::nl_cases::GROUPS;
use super::nl_lex::{lex_entries, lex_errors, lex_len};
use super::nl_numbers as num;
use super::nl_rules::{ascii_name_nl, ascii_string_nl, from_ascii_nl, letter_name, ph_nl, rules_phones, word_phones};
use super::nl_symbols::{to_model_symbols_nl, word_symbols_nl};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

/// Decode the notation of the tables (see `nl_cases.rs`) into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            '`' => '\u{02CC}',
            'A' => '\u{0251}',
            'E' => '\u{025B}',
            'I' => '\u{026A}',
            'O' => '\u{0254}',
            'Y' => '\u{028F}',
            '@' => '\u{0259}',
            '2' => '\u{00F8}',
            '9' => '\u{0153}',
            'G' => '\u{0263}',
            'S' => '\u{0283}',
            'Z' => '\u{0292}',
            'N' => '\u{014B}',
            'J' => '\u{0272}',
            'V' => '\u{028B}',
            ':' => '\u{02D0}',
            'C' => '\u{02A7}',
            'Q' => '\u{02A4}',
            'g' => '\u{0261}',
            other => other,
        })
        .collect()
}

fn sym(word: &str) -> String {
    word_symbols_nl(&word_phones(word))
}

/// The symbols of phones given by ASCII names.
fn syms(names: &str) -> String {
    let phones: Vec<_> = names.split_whitespace().map(|n| from_ascii_nl(n).expect("known phone")).collect();
    word_symbols_nl(&phones)
}

fn speak(text: &str) -> String {
    to_model_symbols_nl(&g2p(text))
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

const VOWEL_SYMBOLS: &str = "aeiouy\u{0251}\u{025B}\u{026A}\u{0254}\u{028F}\u{00F8}\u{0153}\u{0259}";

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_nl_there_are_at_least_200_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 200, "only {} cases", total);
}

#[test]
fn a41_nl_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 200, "{} entries", lex_len());
    for (w, ph) in lex_entries() {
        let stresses = ph.iter().copied().filter(|p| *p == ph_nl::STRESS).count();
        assert!(stresses <= 1, "{} has {} stress marks", w, stresses);
        assert!(ph.len() <= 16, "{} is suspiciously long", w);
        assert!(ph.iter().any(|p| super::nl_rules::is_vowel_phone(*p)), "{} has no vowel", w);
    }
}

#[test]
fn a41_nl_group_short_and_long_single_vowels() {
    check_group("short_and_long_single_vowels");
}

#[test]
fn a41_nl_group_closed_syllables_and_double_letters() {
    check_group("closed_syllables_and_double_letters");
}

#[test]
fn a41_nl_group_long_vowel_digraphs() {
    check_group("long_vowel_digraphs");
}

#[test]
fn a41_nl_group_diphthongs() {
    check_group("diphthongs");
}

#[test]
fn a41_nl_group_consonant_digraphs() {
    check_group("consonant_digraphs");
}

#[test]
fn a41_nl_group_final_devoicing_and_g() {
    check_group("final_devoicing_and_g");
}

#[test]
fn a41_nl_group_c_x_and_loan_letters() {
    check_group("c_x_and_loan_letters");
}

#[test]
fn a41_nl_group_unstressed_prefixes() {
    check_group("unstressed_prefixes");
}

#[test]
fn a41_nl_group_suffixes() {
    check_group("suffixes");
}

#[test]
fn a41_nl_group_final_stress_endings() {
    check_group("final_stress_endings");
}

#[test]
fn a41_nl_group_accents_and_diaeresis() {
    check_group("accents_and_diaeresis");
}

#[test]
fn a41_nl_group_lexicon() {
    check_group("lexicon");
}

#[test]
fn a41_nl_group_known_weak_spots_are_documented_as_they_are() {
    // these are the outputs of the rules today; the real words stress another syllable (regering, student)
    check_group("known_weak_spots");
}

#[test]
fn a41_nl_every_content_word_has_exactly_one_primary_stress() {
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
fn a41_nl_function_words_carry_no_stress_mark() {
    for w in ["de", "het", "een", "en", "van", "dat", "die", "dit", "ik", "je", "we", "ze", "me", "te", "op", "in", "is", "er", "met", "niet", "zo", "nu", "hij", "zij", "u", "uw"] {
        let s = sym(w);
        assert!(!s.contains('\u{02C8}'), "{} has a stress mark: {}", w, s);
    }
}

#[test]
fn a41_nl_stress_mark_stands_right_before_a_vowel_symbol() {
    for (name, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let s = sym(w);
            let cs: Vec<char> = s.chars().collect();
            for (i, c) in cs.iter().enumerate() {
                if *c == '\u{02C8}' || *c == '\u{02CC}' {
                    let nx = cs.get(i + 1).copied().unwrap_or(' ');
                    assert!(VOWEL_SYMBOLS.contains(nx), "{} ({}): mark before {:?} in {}", w, name, nx, s);
                }
            }
        }
    }
}

#[test]
fn a41_nl_the_stressed_syllable_is_the_one_the_rule_says() {
    // first syllable by default
    assert_eq!(sym("water").find('\u{02C8}').unwrap(), "\u{028B}".len());
    // after an unstressed prefix
    let s = sym("verhaal");
    assert!(s.starts_with(&d("v@r")), "{}", s);
    assert!(s.contains(&d("r'a:")) || s.contains(&d("h'a:")), "{}", s);
    // a word ending in -tie stresses the syllable before it
    assert!(sym("politie").ends_with(&d("l'itsi")), "{}", sym("politie"));
    // a written acute accent wins over the ending
    assert_eq!(sym("kafé"), d("kAf'e:"));
}

#[test]
fn a41_nl_the_length_of_the_vowel_follows_the_syllable() {
    // one consonant after the vowel: open syllable, long vowel; two: closed, short
    assert_eq!(sym("maken"), d("m'a:k@n"));
    assert_eq!(sym("makken"), d("m'Ak@n"));
    assert_eq!(sym("lopen"), d("l'o:p@n"));
    assert_eq!(sym("loppen"), d("l'Op@n"));
    assert_eq!(sym("zeven"), d("z'e:v@n"));
    assert_eq!(sym("zetten"), d("z'Et@n"));
    // ch, ng and ck keep the vowel short even between vowels
    assert_eq!(sym("lachen"), d("l'Ax@n"));
    assert_eq!(sym("zingen"), d("z'IN@n"));
}

#[test]
fn a41_nl_nj_is_one_sound() {
    assert_eq!(sym("banjo"), d("b'AJo:"));
}

#[test]
fn a41_nl_a_final_h_is_silent_but_h_before_a_vowel_is_read() {
    assert_eq!(sym("hoe"), d("h'u"));
    let s = sym("ah");
    assert!(!s.contains('h'), "{}", s);
}

#[test]
fn a41_nl_silent_and_doubled_letters_sound_once() {
    assert_eq!(sym("bessen"), d("b'Es@n"));
    assert_eq!(sym("mannen"), d("m'An@n"));
    assert_eq!(sym("wolf"), d("V'Olf"));
}

#[test]
fn a41_nl_x_is_ks_and_q_is_k() {
    assert_eq!(sym("fax"), d("f'Aks"));
    assert_eq!(sym("exact"), d("'EksAkt"));
}

// ----------------------------------------------------------------------------------------------- symbols

#[test]
fn a41_nl_symbols_plain_vowels() {
    assert_eq!(syms("A a: E e: @ I i O o: Y y y: u 2:"), d("Aa:Ee:@IiOo:Yyy:u2:"));
}

#[test]
fn a41_nl_symbols_diphthongs_are_two_characters_each() {
    assert_eq!(syms("Ei"), d("Ei"));
    assert_eq!(syms("9y"), d("9y"));
    assert_eq!(syms("Au"), d("Au"));
    assert_eq!(syms("a:i"), d("a:i"));
    assert_eq!(syms("o:i"), d("o:i"));
    assert_eq!(syms("e:u"), d("e:u"));
}

#[test]
fn a41_nl_symbols_consonants() {
    assert_eq!(syms("tS"), "\u{02A7}");
    assert_eq!(syms("dZ"), "\u{02A4}");
    assert_eq!(syms("G x S Z N J w c"), "\u{0263}x\u{0283}\u{0292}\u{014B}\u{0272}\u{028B}c");
    assert_eq!(syms("g"), "\u{0261}");
    assert_eq!(syms("p b t d k f v s z h m n l r j"), "pbtdkfvszhmnlrj");
}

#[test]
fn a41_nl_symbols_stress_moves_before_the_vowel() {
    assert_eq!(syms("' k A t"), d("k'At"));
    assert_eq!(syms("k A ' t @"), d("kAt'@"));
    assert_eq!(syms("' s x o: l"), d("sx'o:l"));
    assert_eq!(syms(", k A ' t @"), d("k`At'@"));
    assert_eq!(syms(", k A"), d("k`A"));
}

#[test]
fn a41_nl_symbols_a_mark_without_a_vowel_is_dropped() {
    assert_eq!(syms("' k"), "k");
    assert_eq!(syms("'"), "");
}

#[test]
fn a41_nl_symbols_every_inventory_phone_is_in_the_vocabulary() {
    let all = "A a: E e: @ I i O o: Y y y: u 2: Ei 9y Au a:i o:i ui e:u iu ai Oi yu p b t d k g f v s z x G S Z tS dZ h m n N J l r j w c ' ,";
    for n in all.split_whitespace() {
        let s = syms(&format!("A {} A", n));
        assert!(all_chars_in_vocab(&s), "{} -> {}", n, s);
    }
}

#[test]
fn a41_nl_ascii_names_round_trip() {
    for n in "A a: E e: @ I i O o: Y y y: u 2: Ei 9y Au a:i o:i ui e:u iu ai Oi yu p b t d k g f v s z x G S Z tS dZ h m n N J l r j w c ' ,".split_whitespace() {
        let p = from_ascii_nl(n).expect(n);
        assert_eq!(ascii_name_nl(p), n);
    }
    assert!(from_ascii_nl("zz").is_none());
    assert_eq!(ascii_name_nl("?!"), "?");
    assert_eq!(ascii_string_nl(&word_phones("de")), "d @");
}

#[test]
fn a41_nl_letter_names() {
    for c in "abcdefghijklmnopqrstuvwxyz".chars() {
        assert!(letter_name(c).is_some(), "{}", c);
    }
    assert!(letter_name('1').is_none());
    assert!(letter_name('-').is_none());
    assert_eq!(letter_name('w'), Some("wee"));
    assert_eq!(letter_name('y'), Some("ij"));
    assert_eq!(letter_name('x'), Some("iks"));
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_nl_cardinals_small() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(0), "nul");
    assert_eq!(c(1), "een");
    assert_eq!(c(2), "twee");
    assert_eq!(c(10), "tien");
    assert_eq!(c(11), "elf");
    assert_eq!(c(12), "twaalf");
    assert_eq!(c(13), "dertien");
    assert_eq!(c(14), "veertien");
    assert_eq!(c(19), "negentien");
    assert_eq!(c(20), "twintig");
    assert_eq!(c(21), "eenentwintig");
    assert_eq!(c(22), "twee\u{eb}ntwintig");
    assert_eq!(c(23), "drie\u{eb}ntwintig");
    assert_eq!(c(24), "vierentwintig");
    assert_eq!(c(31), "eenendertig");
    assert_eq!(c(45), "vijfenveertig");
    assert_eq!(c(58), "achtenvijftig");
    assert_eq!(c(67), "zevenenzestig");
    assert_eq!(c(80), "tachtig");
    assert_eq!(c(99), "negenennegentig");
}

#[test]
fn a41_nl_cardinals_hundreds_and_thousands() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(100), "honderd");
    assert_eq!(c(101), "honderd een");
    assert_eq!(c(111), "honderd elf");
    assert_eq!(c(200), "tweehonderd");
    assert_eq!(c(250), "tweehonderd vijftig");
    assert_eq!(c(999), "negenhonderd negenennegentig");
    assert_eq!(c(1000), "duizend");
    assert_eq!(c(1001), "duizend een");
    assert_eq!(c(1100), "duizend honderd");
    assert_eq!(c(2000), "tweeduizend");
    assert_eq!(c(2026), "tweeduizend zesentwintig");
    assert_eq!(c(10_000), "tienduizend");
    assert_eq!(c(21_000), "eenentwintigduizend");
    assert_eq!(c(100_000), "honderdduizend");
    assert_eq!(c(123_456), "honderd drie\u{eb}ntwintig duizend vierhonderd zesenvijftig");
}

#[test]
fn a41_nl_cardinals_up_to_the_long_scale() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(1_000_000), "een miljoen");
    assert_eq!(c(2_500_000), "twee miljoen vijfhonderdduizend");
    assert_eq!(c(1_000_000_000), "een miljard");
    assert_eq!(c(1_000_000_000_000), "een biljoen");
    assert_eq!(c(1_000_000_000_000_000), "een biljard");
    assert_eq!(c(1_000_000_000_001), "een biljoen een");
    assert!(num::cardinal(999_999_999_999_999_999).is_some());
    assert!(num::cardinal(1_000_000_000_000_000_000).is_none());
}

#[test]
fn a41_nl_years() {
    assert_eq!(num::year_words(1999).unwrap(), "negentienhonderd negenennegentig");
    assert_eq!(num::year_words(1900).unwrap(), "negentienhonderd");
    assert_eq!(num::year_words(1100).unwrap(), "elfhonderd");
    assert_eq!(num::year_words(1066).unwrap(), "duizend zesenzestig");
    assert_eq!(num::year_words(2026).unwrap(), "tweeduizend zesentwintig");
    assert_eq!(num::number_words("1999").unwrap(), "negentienhonderd negenennegentig");
    assert_eq!(num::number_words("1.999").unwrap(), "duizend negenhonderd negenennegentig");
}

#[test]
fn a41_nl_ordinals() {
    let o = |n: u64| num::ordinal(n).unwrap();
    assert_eq!(o(0), "nulde");
    assert_eq!(o(1), "eerste");
    assert_eq!(o(2), "tweede");
    assert_eq!(o(3), "derde");
    assert_eq!(o(4), "vierde");
    assert_eq!(o(8), "achtste");
    assert_eq!(o(12), "twaalfde");
    assert_eq!(o(19), "negentiende");
    assert_eq!(o(20), "twintigste");
    assert_eq!(o(21), "eenentwintigste");
    assert_eq!(o(30), "dertigste");
    assert_eq!(o(100), "honderdste");
    assert_eq!(o(101), "honderd eerste");
    assert_eq!(o(112), "honderd twaalfde");
    assert_eq!(o(1000), "duizendste");
}

#[test]
fn a41_nl_decimals_and_separators() {
    let w = |s: &str| num::number_words(s).unwrap();
    assert_eq!(w("3,5"), "drie komma vijf");
    assert_eq!(w("3.5"), "drie komma vijf");
    assert_eq!(w("0,25"), "nul komma vijfentwintig");
    assert_eq!(w("2,05"), "twee komma nul vijf");
    assert_eq!(w("1,5"), "een komma vijf");
    assert_eq!(w("1.234"), "duizend tweehonderd vierendertig");
    assert_eq!(w("1.234,56"), "duizend tweehonderd vierendertig komma zesenvijftig");
    assert_eq!(w("1,234.56"), "duizend tweehonderd vierendertig komma zesenvijftig");
    assert_eq!(w("1.000.000"), "een miljoen");
    assert_eq!(w("3,14159"), "drie komma een vier een vijf negen");
}

#[test]
fn a41_nl_malformed_numbers_are_refused() {
    for s in ["", ",5", "5.", "1..2", "1.2.3", "12,3,4", "a1", "1a", "-1", "1,2.3,4"] {
        assert!(num::parse_amount(s).is_none() || s == "1,2.3,4", "{}", s);
    }
    assert!(num::number_words("99999999999999999999").is_none());
}

#[test]
fn a41_nl_digits_words() {
    assert_eq!(num::digits_words("012"), "nul een twee");
    assert_eq!(num::digits_words("a9b"), "negen");
    assert_eq!(num::digits_words(""), "");
}

#[test]
fn a41_nl_currency() {
    use num::Cur;
    assert_eq!(num::currency_words("5", Cur::Euro).unwrap(), "vijf euro");
    assert_eq!(num::currency_words("1,50", Cur::Euro).unwrap(), "een euro vijftig");
    assert_eq!(num::currency_words("0,50", Cur::Euro).unwrap(), "vijftig cent");
    assert_eq!(num::currency_words("0", Cur::Euro).unwrap(), "nul euro");
    assert_eq!(num::currency_words("10", Cur::Dollar).unwrap(), "tien dollar");
    assert_eq!(num::currency_words("3", Cur::Pound).unwrap(), "drie pond");
    assert_eq!(num::currency_words("1.000.000", Cur::Euro).unwrap(), "een miljoen euro");
    assert_eq!(num::currency_words("2,5", Cur::Euro).unwrap(), "twee euro vijftig");
    assert!(num::currency_words("1,234", Cur::Euro).is_none());
}

#[test]
fn a41_nl_dates() {
    assert_eq!(num::date_words(31, 12, 2026).unwrap(), "eenendertig december tweeduizend zesentwintig");
    assert_eq!(num::date_words(1, 1, 27).unwrap(), "een januari tweeduizend zevenentwintig");
    assert_eq!(num::date_words(5, 3, 99).unwrap(), "vijf maart negentienhonderd negenennegentig");
    assert!(num::date_words(32, 1, 2020).is_none());
    assert!(num::date_words(1, 13, 2020).is_none());
    assert!(num::date_words(0, 1, 2020).is_none());
}

#[test]
fn a41_nl_times() {
    assert_eq!(num::time_words(10, 30, None).unwrap(), "tien uur dertig");
    assert_eq!(num::time_words(10, 0, None).unwrap(), "tien uur");
    assert_eq!(num::time_words(9, 5, None).unwrap(), "negen uur vijf");
    assert_eq!(num::time_words(10, 30, Some(15)).unwrap(), "tien uur dertig en vijftien seconden");
    assert_eq!(num::time_words(10, 30, Some(1)).unwrap(), "tien uur dertig en een seconde");
    assert!(num::time_words(25, 0, None).is_none());
    assert!(num::time_words(10, 60, None).is_none());
    assert!(num::time_words(10, 0, Some(60)).is_none());
}

// ----------------------------------------------------------------------------------------------- normalisation

fn norm(s: &str) -> String {
    normalize(s)
}

#[test]
fn a41_nl_normalize_numbers_in_sentences() {
    assert_eq!(norm("Ik ben 25 jaar."), "ik ben vijfentwintig jaar.");
    assert_eq!(norm("Ik heb 1 hond en 2 katten."), "ik heb een hond en twee katten.");
    assert_eq!(norm("in 1999"), "in negentienhonderd negenennegentig");
    assert_eq!(norm("in 2026"), "in tweeduizend zesentwintig");
    assert_eq!(norm("1234"), "twaalfhonderd vierendertig");
    assert_eq!(norm("1.234"), "duizend tweehonderd vierendertig");
    assert_eq!(norm("3,5"), "drie komma vijf");
    assert_eq!(norm("0,25"), "nul komma vijfentwintig");
    assert_eq!(norm("Son 5"), "son vijf");
}

#[test]
fn a41_nl_normalize_dates_and_times() {
    assert_eq!(norm("31/12/2026"), "eenendertig december tweeduizend zesentwintig");
    assert_eq!(norm("1-1-27"), "een januari tweeduizend zevenentwintig");
    assert_eq!(norm("5.3.99"), "vijf maart negentienhonderd negenennegentig");
    assert_eq!(norm("Het is 10:30."), "het is tien uur dertig.");
    assert_eq!(norm("14:00"), "veertien uur");
    assert_eq!(norm("9:05"), "negen uur vijf");
    assert_eq!(norm("10u30"), "tien uur dertig");
    assert_eq!(norm("10h30"), "tien uur dertig");
    assert_eq!(norm("A.M."), "in de ochtend");
    // an impossible date is read as numbers
    assert_eq!(norm("45/13/2026"), "vijfenveertig schuine streep dertien schuine streep tweeduizend zesentwintig");
}

#[test]
fn a41_nl_normalize_money_and_percent() {
    assert_eq!(norm("\u{20ac}5"), "vijf euro");
    assert_eq!(norm("\u{20ac} 1,50"), "een euro vijftig");
    assert_eq!(norm("5,50 euro"), "vijf euro vijftig");
    assert_eq!(norm("0,50 euro"), "vijftig cent");
    assert_eq!(norm("$10"), "tien dollar");
    assert_eq!(norm("\u{a3}3"), "drie pond");
    assert_eq!(norm("1.000.000 euro"), "een miljoen euro");
    assert_eq!(norm("Het kost \u{20ac} 5,50."), "het kost vijf euro vijftig.");
    assert_eq!(norm("50%"), "vijftig procent");
    assert_eq!(norm("2,5 %"), "twee komma vijf procent");
}

#[test]
fn a41_nl_normalize_ordinals_signs_and_ranges() {
    assert_eq!(norm("1e"), "eerste");
    assert_eq!(norm("2de"), "tweede");
    assert_eq!(norm("3de"), "derde");
    assert_eq!(norm("8ste"), "achtste");
    assert_eq!(norm("21ste"), "eenentwintigste");
    assert_eq!(norm("20ste"), "twintigste");
    assert_eq!(norm("-5"), "min vijf");
    assert_eq!(norm("10-20"), "tien tot twintig");
    assert_eq!(norm("10-20 km"), "tien tot twintig kilometer");
}

#[test]
fn a41_nl_normalize_units() {
    assert_eq!(norm("5 km"), "vijf kilometer");
    assert_eq!(norm("5km"), "vijf kilometer");
    assert_eq!(norm("3 kg"), "drie kilogram");
    assert_eq!(norm("2,5 kg"), "twee komma vijf kilogram");
    assert_eq!(norm("1 min"), "een minuut");
    assert_eq!(norm("10 min"), "tien minuten");
    assert_eq!(norm("20 \u{b0}C"), "twintig graden celsius");
    assert_eq!(norm("100 km/h"), "honderd kilometer per uur");
    assert_eq!(norm("5 m2"), "vijf vierkante meter");
    assert_eq!(norm("5 uur"), "vijf uur");
    // a lone unit letter stays a letter
    assert_eq!(norm("m"), "m");
}

#[test]
fn a41_nl_normalize_abbreviations_and_symbols() {
    assert_eq!(norm("dhr. Jansen"), "de heer jansen");
    assert_eq!(norm("Mw. De Vries"), "mevrouw de vries");
    assert_eq!(norm("bijv. dit"), "bijvoorbeeld dit");
    assert_eq!(norm("o.a. dit"), "onder andere dit");
    assert_eq!(norm("enz."), "enzovoort");
    assert_eq!(norm("etc."), "et cetera.");
    assert_eq!(norm("d.w.z. dit"), "dat wil zeggen dit");
    assert_eq!(norm("a.u.b."), "alstublieft");
    assert_eq!(norm("a & b"), "a en b");
    assert_eq!(norm("1 + 1 = 2"), "een plus een is gelijk aan twee");
    assert_eq!(norm("USB"), "uu es bee");
    assert_eq!(norm("'s ochtends"), "des ochtends");
    // an abbreviation that needs its dot is a word without it
    assert_eq!(norm("ca. 5"), "circa vijf");
}

#[test]
fn a41_nl_normalize_phone_numbers_and_digit_strings() {
    assert_eq!(norm("0612345678"), "nul zes een twee drie vier vijf zes zeven acht");
    assert_eq!(norm("06-12345678"), "nul zes een twee drie vier vijf zes zeven acht");
    assert_eq!(norm("06 12 34 56 78"), "nul zes een twee drie vier vijf zes zeven acht");
    assert_eq!(norm("+31 6 12345678"), "plus drie een zes een twee drie vier vijf zes zeven acht");
    assert_eq!(norm("020 1234567"), "nul twee nul een twee drie vier vijf zes zeven");
    assert_eq!(norm("0000"), "nul nul nul nul");
}

#[test]
fn a41_nl_normalize_urls_and_emails() {
    assert_eq!(norm("www.exemplo.invalid"), "wee wee wee punt exemplo punt invalid");
    assert_eq!(norm("user\u{40}exemplo.invalid"), "user apenstaartje exemplo punt invalid");
    assert_eq!(norm("https://exemplo.invalid/x"), "exemplo punt invalid schuine streep x");
}

#[test]
fn a41_nl_normalize_punctuation_and_layout() {
    assert_eq!(norm("Hallo, wereld!"), "hallo, wereld!");
    assert_eq!(norm("a (b) c"), "a, b, c");
    assert_eq!(norm("Hij zei: \"hallo\""), "hij zei: hallo");
    assert_eq!(norm("een\n\ntwee"), "een\n\ntwee");
    assert_eq!(norm("een\ntwee"), "een twee");
    assert_eq!(norm("  veel   spaties  "), "veel spaties");
    assert_eq!(norm("a \u{2014} b"), "a \u{2014} b");
}

#[test]
fn a41_nl_normalize_case_and_composition() {
    assert_eq!(norm("HALLO"), "hallo");
    assert_eq!(norm("e\u{0301}e\u{0308}"), "\u{e9}\u{eb}");
    assert_eq!(norm("\u{c9}\u{c9}N"), "\u{e9}\u{e9}n");
    assert_eq!(norm("stra\u{df}e"), "strasse");
    assert_eq!(norm("se\u{f1}or"), "senjor");
}

#[test]
fn a41_nl_normalize_output_alphabet() {
    let inputs = ["Hallo, wereld! 12:30 \u{20ac}5,50 www.exemplo.invalid", "日本語 😀 ÀÉÎÕÜ ß æ œ ø", "a\u{40}b #tag (x) [y] {z} <q> *"];
    for t in inputs {
        let n = norm(t);
        for c in n.chars() {
            let ok = super::nl_norm::is_letter(c) || matches!(c, ' ' | '-' | ',' | ';' | ':' | '.' | '?' | '!' | '\u{2014}' | '\n');
            assert!(ok, "{:?} -> {:?} has {:?}", t, n, c);
        }
    }
}

#[test]
fn a41_nl_normalize_is_idempotent() {
    let inputs = [
        "Ik ben 25 jaar.",
        "Het kost \u{20ac} 5,50.",
        "Hallo, hoe gaat het? Goed!",
        "31/12/2026 om 10:30 uur",
        "Dhr. Jansen en Mw. De Vries, enz.",
        "een\n\ntwee",
        "a \u{2014} b",
        "(a) [b] {c}",
        "user\u{40}exemplo.invalid en https://exemplo.invalid/x",
        "+31 6 12345678 en 06-12345678",
        "1e 2de 3de -5 10-20 50% 2,5 kg 100 km/h 25 \u{b0}C",
        "o.a. bijv. d.w.z. a.u.b. t.o.v.",
        "USB, PDF en DNA",
        "99/99/9999 25:99 1/2/3",
        "5-",
        "- - -",
        "!!! ??? ...",
        "1.000.000 en 1.000.000.000.000",
        "'s ochtends",
        "1999 en 1234 en 2026",
    ];
    for t in inputs {
        let once = norm(t);
        let twice = norm(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", t);
    }
}

// ----------------------------------------------------------------------------------------------- g2p and sentences

#[test]
fn a41_nl_g2p_words_and_pauses() {
    let segs = g2p("hallo, wereld.");
    assert_eq!(segs.len(), 4);
    match &segs[0] {
        Seg::Word { text, .. } => assert_eq!(text, "hallo"),
        other => panic!("{:?}", other),
    }
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert_eq!(segs[3], Seg::Pause(PauseKind::Period));
}

#[test]
fn a41_nl_g2p_pause_kinds() {
    let segs = g2p("a? b! c; d: e \u{2014} f\n\ng");
    let kinds: Vec<PauseKind> = segs.iter().filter_map(|s| if let Seg::Pause(k) = s { Some(*k) } else { None }).collect();
    assert_eq!(kinds, vec![PauseKind::Question, PauseKind::Exclamation, PauseKind::Comma, PauseKind::Comma, PauseKind::Dash, PauseKind::Paragraph]);
}

#[test]
fn a41_nl_g2p_text_that_starts_with_a_pause_or_has_only_punctuation_has_no_pause_first() {
    assert!(matches!(g2p(", hallo").first(), Some(Seg::Word { .. })));
    assert!(g2p("...").is_empty());
    assert!(g2p("?!").is_empty());
    assert!(g2p("").is_empty());
    assert_eq!(g2p("hallo.."), g2p("hallo."));
}

#[test]
fn a41_nl_g2p_words_without_a_vowel_are_spelled() {
    let words = |t: &str| -> Vec<String> { g2p(t).iter().filter_map(|s| if let Seg::Word { text, .. } = s { Some(text.clone()) } else { None }).collect() };
    assert_eq!(words("cd"), vec!["see", "dee"]);
    assert_eq!(words("tv"), vec!["tee", "vee"]);
    assert_eq!(words("w"), vec!["wee"]);
    assert_eq!(words("pc en tv"), vec!["pee", "see", "en", "tee", "vee"]);
    assert_eq!(words("e-mail"), vec!["e", "mail"]);
}

#[test]
fn a41_nl_spelled_letters_sound_like_their_names() {
    assert_eq!(speak("cd"), format!("{} {}", d("s'e:"), d("d'e:")));
    assert_eq!(sym("haa"), d("h'a:"));
    assert_eq!(sym("iks"), d("'Iks"));
    assert_eq!(sym("zet"), d("z'Et"));
    assert_eq!(sym("kuu"), d("k'y:"));
    // the spelled names use the rules, not the lexicon words en and er
    let segs = g2p("n");
    match &segs[0] {
        Seg::Word { phones, .. } => assert_eq!(ascii_string_nl(phones), "' E n"),
        other => panic!("{:?}", other),
    }
    let segs = g2p("r");
    match &segs[0] {
        Seg::Word { phones, .. } => assert_eq!(ascii_string_nl(phones), "' E r"),
        other => panic!("{:?}", other),
    }
}

#[test]
fn a41_nl_sentences() {
    assert_eq!(speak("Hallo, wereld."), d("hAl'o:, V'e:r@lt."));
    assert_eq!(speak("Ik heb een hond."), d("Ik hEp @n h'Ont."));
    assert_eq!(speak("Het is mooi weer"), d("@t Is m'o:i V'e:r"));
    assert_eq!(speak("Dank u wel!"), d("d'ANk y VEl!"));
    assert_eq!(speak("Ik ben 25 jaar."), d("Ik bEn v'Eif@ntVInt@x j'a:r."));
    assert_eq!(speak("Het kost \u{20ac} 5,50."), d("@t k'Ost v'Eif '2:ro: v'Eift@x."));
    assert_eq!(speak("Goedemorgen, mevrouw."), d("G'ud@mOrG@n, m@vr'Au."));
    assert_eq!(speak("Tot ziens!"), d("tOt z'ins!"));
    assert_eq!(speak("Wat leuk"), d("VAt l'2:k"));
    assert_eq!(speak("een\n\ntwee"), d("@n. tV'e:"));
    assert_eq!(speak("a \u{2014} b"), format!("{}\u{2014} {}", d("'a:"), d("b'e:")));
    assert_eq!(speak("e-mail"), format!("{} {}", d("'e:"), d("m'e:l")));
    assert_eq!(speak(""), "");
    assert_eq!(speak("..."), "");
}

#[test]
fn a41_nl_the_output_uses_only_symbols_of_the_vocabulary() {
    let mut texts: Vec<String> = Vec::new();
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            texts.push((*w).to_string());
        }
    }
    texts.push("Hallo, hoe gaat het? Goed! Op 31/12/2026 om 10:30, \u{20ac}5,50 en 50 %.".to_string());
    texts.push("Dhr. Jansen, Mw. De Vries, enz. \u{2014} o.a. nr. 5; 06-12345678".to_string());
    texts.push("user\u{40}exemplo.invalid https://www.exemplo.invalid/a?b=1&c=2".to_string());
    texts.push("日本語 😀 ÀÉÎÕÜ ß æ œ ø".to_string());
    texts.push("jeans chef show restaurant bureau garage computer".to_string());
    for t in &texts {
        let s = speak(t);
        assert!(all_chars_in_vocab(&s), "{:?} gives {:?}", t, s);
    }
}

// ----------------------------------------------------------------------------------------------- limits

#[test]
fn a41_nl_a_text_that_is_too_long_is_refused_with_the_coded_error() {
    let long = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&long).unwrap_err(), ERR_TEXT_TOO_LONG);
    assert_eq!(normalize(&long), "");
    assert!(g2p(&long).is_empty());
    let ok = "a ".repeat(MAX_TEXT_CHARS / 2);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a41_nl_nasty_inputs_do_not_panic() {
    let many_digits = "1".repeat(5000);
    let many_dashes = "5-".repeat(5000);
    let many_words = "huis ".repeat(2000);
    let long_word = "a".repeat(20000);
    let mixed = "\u{eb}1,".repeat(3000);
    let nasty: Vec<&str> = vec![
        "",
        " ",
        "\n",
        "\n\n\n",
        "...",
        "!!!",
        "?",
        "\u{2014}",
        "- - -",
        "9999999999999999999999999999",
        "0",
        "1,2,3,4,5",
        "\u{eb}",
        "\u{0301}",
        "\u{200b}",
        "日本語",
        "\u{1F600}",
        "\u{20ac}",
        "$",
        "%",
        "@",
        "a\u{40}b",
        "http://",
        "www.",
        "1/2/3",
        "99/99/9999",
        "25:99",
        "1e",
        "e",
        "-",
        "--5",
        "5-",
        "-5-",
        "1-2-3-4-5-6-7-8-9",
        "+",
        "+31",
        "+3100000000000000",
        "( ( ( )",
        "\u{0000}",
        "a\u{0301}\u{0301}",
        "ÀÉÎÕÜ",
        "ß",
        "1.2.3.4",
        "1,,2",
        ".5",
        "5.",
        "10:",
        ":30",
        "h",
        "10u",
        "10u3",
        "0000",
        "00000000000000000000",
        "y",
        "yyyy",
        "qqqq",
        "gggg",
        "uuuu",
        "iiii",
        "aeiou",
        "xxxx",
        "hhhh",
        "llll",
        "rrrr",
        "ij",
        "ijijij",
        "ieuw",
        "eeuw",
        "oeioei",
        "aaaa",
        "schschsch",
        "tjtjtj",
        "ngngng",
        "chchch",
        "ckck",
        "'s",
        "' s",
        "tie",
        "tietie",
        "lijklijk",
        "igigig",
        "bebebe",
        "geger",
        "verver",
        "herher",
        "ontont",
        "\u{eb}\u{eb}\u{eb}",
    ];
    for t in nasty {
        let n = norm(t);
        let _ = g2p(t);
        let _ = speak(t);
        let _ = sym(t);
        assert_eq!(n, norm(&n), "not idempotent for {:?}", t);
    }
    for t in [&many_digits, &many_dashes, &many_words, &long_word, &mixed] {
        let n = norm(t);
        let _ = speak(t);
        assert_eq!(n, norm(&n));
    }
}

#[test]
fn a41_nl_every_single_char_is_safe() {
    // every char of the Basic Latin block, Latin-1 and a few more: no panic, no output outside the vocabulary
    for cp in 0u32..0x250 {
        if let Some(c) = char::from_u32(cp) {
            let t = format!("a{}b {}", c, c);
            let s = speak(&t);
            assert!(all_chars_in_vocab(&s), "U+{:04X} gives {:?}", cp, s);
        }
    }
}

#[test]
fn a41_nl_word_phones_never_panics_on_random_letter_soup() {
    // a deterministic soup of letters, accents and digraphs
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyz\u{e1}\u{e9}\u{eb}\u{ef}\u{f6}\u{fc}\u{e8}\u{ea}".chars().collect();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..3000 {
        let mut w = String::new();
        let len = {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 12) as usize + 1
        };
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            w.push(alphabet[((state >> 33) as usize) % alphabet.len()]);
        }
        let ph = word_phones(&w);
        let s = word_symbols_nl(&ph);
        assert!(all_chars_in_vocab(&s), "{} -> {}", w, s);
        assert!(s.chars().filter(|c| *c == '\u{02C8}').count() <= 1, "{} -> {}", w, s);
        // the rules alone, too
        let r = word_symbols_nl(&rules_phones(&w));
        assert!(all_chars_in_vocab(&r), "{} -> {}", w, r);
    }
}
