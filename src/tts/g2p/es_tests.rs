//! Tests of the Spanish (Spain) front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Castilian Spanish and of the rules
//! documented in `es_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or run,
//! and these tests were written WITHOUT being run (the project compiles once per round). A native
//! speaker must read the tables in `es_cases.rs` and the sentences below; a failure may be a wrong
//! expectation as well as a wrong rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_ES=<n>`, read once per process): a rule is broken on purpose and at least one
//! test below must fail.
//!   1 c before e/i is s (seseo)        -> group c_z_and_theta            2 z is s            -> c_z_and_theta
//!   3 b/v never a spirant              -> group b_v_spirants             4 d never a spirant -> d_spirants
//!   5 soft g stays hard                -> k_qu_gu_and_g_j                6 ll is y           -> ll_n_ny_ch_y_h
//!   7 stress rule swapped              -> stress_by_ending               8 no diphthongs     -> diphthongs
//!  10 n before k/g is plain n          -> n_assimilation                11 s never voiced    -> s_voicing
//!  12 initial r is a tap               -> r_rr                          15 initial x is ks   -> x_words

use super::es::{g2p, g2p_text, normalize, try_normalize};
use super::es_cases::GROUPS;
use super::es_lex::{lex_entries, lex_errors, lex_len};
use super::es_numbers as num;
use super::es_rules::{ascii_name_es, ascii_string_es, from_ascii_es, letter_name, word_phones};
use super::es_symbols::{to_model_symbols_es, word_symbols_es};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

/// Decode the notation of the tables (see `es_cases.rs`) into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            '`' => '\u{02CC}',
            'g' => '\u{0261}',
            'G' => '\u{0263}',
            'B' => '\u{03B2}',
            'D' => '\u{00F0}',
            'T' => '\u{03B8}',
            'C' => '\u{02A7}',
            'J' => '\u{0272}',
            'N' => '\u{014B}',
            'L' => '\u{028E}',
            'Y' => '\u{029D}',
            'R' => '\u{027E}',
            '1' => '\u{026A}',
            '2' => '\u{028A}',
            other => other,
        })
        .collect()
}

fn sym(word: &str) -> String {
    word_symbols_es(&word_phones(word))
}

/// The symbols of phones given by ASCII names.
fn syms(names: &str) -> String {
    let phones: Vec<_> = names.split_whitespace().map(|n| from_ascii_es(n).expect("known phone")).collect();
    word_symbols_es(&phones)
}

fn speak(text: &str) -> String {
    to_model_symbols_es(&g2p(text))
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
fn a41_es_there_are_at_least_250_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 250, "only {} cases", total);
}

#[test]
fn a41_es_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 55, "{} entries", lex_len());
    for (w, ph) in lex_entries() {
        let stresses = ph.iter().copied().filter(|p| *p == super::es_rules::ph_es::STRESS).count();
        assert!(stresses <= 1, "{} has {} stress marks", w, stresses);
        assert!(ph.len() <= 14, "{} is suspiciously long", w);
    }
}

#[test]
fn a41_es_group_stress_by_ending() {
    check_group("stress_by_ending");
}

#[test]
fn a41_es_group_written_accents() {
    check_group("written_accents");
}

#[test]
fn a41_es_group_c_z_and_theta() {
    check_group("c_z_and_theta");
}

#[test]
fn a41_es_group_k_qu_gu_and_g_j() {
    check_group("k_qu_gu_and_g_j");
}

#[test]
fn a41_es_group_b_v_spirants() {
    check_group("b_v_spirants");
}

#[test]
fn a41_es_group_d_spirants() {
    check_group("d_spirants");
}

#[test]
fn a41_es_group_ll_n_ny_ch_y_h() {
    check_group("ll_n_ny_ch_y_h");
}

#[test]
fn a41_es_group_r_rr() {
    check_group("r_rr");
}

#[test]
fn a41_es_group_s_voicing() {
    check_group("s_voicing");
}

#[test]
fn a41_es_group_n_assimilation() {
    check_group("n_assimilation");
}

#[test]
fn a41_es_group_x_words() {
    check_group("x_words");
}

#[test]
fn a41_es_group_diphthongs_and_triphthongs() {
    check_group("diphthongs_and_triphthongs");
}

#[test]
fn a41_es_group_hiatus() {
    check_group("hiatus");
}

#[test]
fn a41_es_group_syllable_splits() {
    check_group("syllable_splits");
}

#[test]
fn a41_es_group_lexicon() {
    check_group("lexicon");
}

#[test]
fn a41_es_group_mente_adverbs() {
    check_group("mente_adverbs");
}

#[test]
fn a41_es_group_misc() {
    check_group("misc");
}

#[test]
fn a41_es_every_content_word_has_exactly_one_primary_stress() {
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
fn a41_es_function_words_carry_no_stress_mark() {
    for w in ["el", "la", "los", "las", "de", "del", "que", "y", "en", "con", "por", "un", "al", "se", "me", "mi", "su", "si"] {
        let s = sym(w);
        assert!(!s.contains('\u{02C8}'), "{} has a stress mark: {}", w, s);
    }
}

#[test]
fn a41_es_stress_mark_stands_right_before_the_vowel_never_before_a_consonant_or_glide() {
    // the mark is followed by a vowel symbol (a e i o u or the folded diphthongs I A W O)
    for (name, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let s = sym(w);
            let cs: Vec<char> = s.chars().collect();
            for (i, c) in cs.iter().enumerate() {
                if *c == '\u{02C8}' || *c == '\u{02CC}' {
                    let nx = cs.get(i + 1).copied().unwrap_or(' ');
                    assert!("aeiouIAWO".contains(nx), "{} ({}): mark before {:?} in {}", w, name, nx, s);
                }
            }
        }
    }
}

#[test]
fn a41_es_a_stressed_diphthong_puts_the_mark_after_the_glide() {
    assert_eq!(sym("bien"), d("bj'en"));
    assert_eq!(sym("nuevo"), d("nw'eBo"));
    assert_eq!(sym("huevo"), d("w'eBo"));
}

#[test]
fn a41_es_the_stress_marks_of_a_mente_word() {
    let s = sym("rápidamente");
    assert_eq!(s.chars().filter(|c| *c == '\u{02C8}').count(), 1);
    assert_eq!(s.chars().filter(|c| *c == '\u{02CC}').count(), 1);
    assert!(s.find('\u{02CC}').unwrap() < s.find('\u{02C8}').unwrap());
}

// ----------------------------------------------------------------------------------------------- symbols

#[test]
fn a41_es_symbols_plain_vowels() {
    assert_eq!(syms("a e i o u"), "aeiou");
    assert_eq!(syms("j w"), "jw");
}

#[test]
fn a41_es_symbols_folded_diphthongs() {
    assert_eq!(syms("a I"), "I");
    assert_eq!(syms("e I"), "A");
    assert_eq!(syms("a U"), "W");
    assert_eq!(syms("o U"), "O");
    // not folded by the misaki table: the two symbols stay
    assert_eq!(syms("o I"), "o\u{026A}");
    assert_eq!(syms("e U"), "e\u{028A}");
}

#[test]
fn a41_es_symbols_consonants() {
    assert_eq!(syms("tS"), "\u{02A7}");
    assert_eq!(syms("g G B D T"), "\u{0261}\u{0263}\u{03B2}\u{00F0}\u{03B8}");
    assert_eq!(syms("Y L J N r R x"), "\u{029D}\u{028E}\u{0272}\u{014B}\u{027E}rx");
    assert_eq!(syms("p b t d k f s z m n l"), "pbtdkfszmnl");
}

#[test]
fn a41_es_symbols_stress_moves_before_the_vowel() {
    assert_eq!(syms("' k a s a"), d("k'asa"));
    assert_eq!(syms("k a ' s a"), d("kas'a"));
    assert_eq!(syms("' n w e"), d("nw'e"));
    assert_eq!(syms("' b j e n"), d("bj'en"));
    assert_eq!(syms(", R a"), "r\u{02CC}a");
    assert_eq!(syms("' R a"), "r\u{02C8}a");
}

#[test]
fn a41_es_symbols_a_mark_without_a_vowel_is_dropped() {
    assert_eq!(syms("' k"), "k");
    assert_eq!(syms("'"), "");
}

#[test]
fn a41_es_symbols_every_inventory_phone_is_in_the_vocabulary() {
    let all = "a e i o u j w I U p b B t d D k g G f T s z x tS Y L J m n N l r R ' ,";
    for n in all.split_whitespace() {
        let s = syms(&format!("a {} a", n));
        assert!(all_chars_in_vocab(&s), "{} -> {}", n, s);
    }
}

#[test]
fn a41_es_ascii_names_round_trip() {
    for n in "a e i o u j w I U p b B t d D k g G f T s z x tS Y L J m n N l r R ' ,".split_whitespace() {
        let p = from_ascii_es(n).expect(n);
        assert_eq!(ascii_name_es(p), n);
    }
    assert!(from_ascii_es("zz").is_none());
    assert_eq!(ascii_name_es("?!"), "?");
    assert_eq!(ascii_string_es(&word_phones("el")), "e l");
}

#[test]
fn a41_es_letter_names() {
    for c in "abcdefghijklmnopqrstuvwxyz\u{f1}".chars() {
        assert!(letter_name(c).is_some(), "{}", c);
    }
    assert!(letter_name('1').is_none());
    assert!(letter_name('-').is_none());
    assert_eq!(letter_name('w'), Some("uve doble"));
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_es_cardinals_small() {
    let c = |n: u64| num::cardinal(n, false, false).unwrap();
    assert_eq!(c(0), "cero");
    assert_eq!(c(1), "uno");
    assert_eq!(c(10), "diez");
    assert_eq!(c(15), "quince");
    assert_eq!(c(16), "dieciséis");
    assert_eq!(c(20), "veinte");
    assert_eq!(c(21), "veintiuno");
    assert_eq!(c(22), "veintidós");
    assert_eq!(c(23), "veintitrés");
    assert_eq!(c(26), "veintiséis");
    assert_eq!(c(30), "treinta");
    assert_eq!(c(31), "treinta y uno");
    assert_eq!(c(45), "cuarenta y cinco");
    assert_eq!(c(99), "noventa y nueve");
    assert_eq!(c(100), "cien");
    assert_eq!(c(101), "ciento uno");
    assert_eq!(c(121), "ciento veintiuno");
    assert_eq!(c(200), "doscientos");
    assert_eq!(c(500), "quinientos");
    assert_eq!(c(999), "novecientos noventa y nueve");
}

#[test]
fn a41_es_cardinals_thousands_and_millions() {
    let c = |n: u64| num::cardinal(n, false, false).unwrap();
    assert_eq!(c(1000), "mil");
    assert_eq!(c(1001), "mil uno");
    assert_eq!(c(2000), "dos mil");
    assert_eq!(c(2026), "dos mil veintiséis");
    assert_eq!(c(21_000), "veintiún mil");
    assert_eq!(c(100_000), "cien mil");
    assert_eq!(c(101_000), "ciento un mil");
    assert_eq!(c(1_000_000), "un millón");
    assert_eq!(c(1_000_001), "un millón uno");
    assert_eq!(c(2_000_000), "dos millones");
    assert_eq!(c(21_000_000), "veintiún millones");
    assert_eq!(c(1_000_000_000), "mil millones");
    assert_eq!(c(2_500_000_000), "dos mil quinientos millones");
    assert_eq!(c(123_456_789), "ciento veintitrés millones cuatrocientos cincuenta y seis mil setecientos ochenta y nueve");
}

#[test]
fn a41_es_cardinals_up_to_the_long_scale() {
    let c = |n: u64| num::cardinal(n, false, false).unwrap();
    assert_eq!(c(1_000_000_000_000), "un billón");
    assert_eq!(c(1_000_000_000_001), "un billón uno");
    assert_eq!(c(2_000_000_000_000), "dos billones");
    assert_eq!(
        c(999_999_999_999_999_999),
        "novecientos noventa y nueve mil novecientos noventa y nueve billones novecientos noventa y nueve mil novecientos noventa y nueve millones novecientos noventa y nueve mil novecientos noventa y nueve"
    );
    assert!(num::cardinal(1_000_000_000_000_000_000, false, false).is_none());
    assert!(num::cardinal(u64::MAX, false, false).is_none());
}

#[test]
fn a41_es_cardinals_gender_and_apocope() {
    assert_eq!(num::cardinal(1, false, true).unwrap(), "un");
    assert_eq!(num::cardinal(1, true, false).unwrap(), "una");
    assert_eq!(num::cardinal(21, false, true).unwrap(), "veintiún");
    assert_eq!(num::cardinal(21, true, true).unwrap(), "veintiuna");
    assert_eq!(num::cardinal(31, false, true).unwrap(), "treinta y un");
    assert_eq!(num::cardinal(200, true, false).unwrap(), "doscientas");
    assert_eq!(num::cardinal(500, true, false).unwrap(), "quinientas");
    assert_eq!(num::cardinal(700, true, false).unwrap(), "setecientas");
    assert_eq!(num::cardinal(101, true, true).unwrap(), "ciento una");
    assert_eq!(num::cardinal(200_000, true, true).unwrap(), "doscientas mil");
    // the millions are masculine whatever the noun is
    assert_eq!(num::cardinal(200_000_000, true, true).unwrap(), "doscientos millones");
    assert_eq!(num::cardinal(1_000_021, true, true).unwrap(), "un millón veintiuna");
}

#[test]
fn a41_es_ordinals() {
    assert_eq!(num::ordinal(1, false, false).unwrap(), "primero");
    assert_eq!(num::ordinal(1, false, true).unwrap(), "primer");
    assert_eq!(num::ordinal(1, true, false).unwrap(), "primera");
    assert_eq!(num::ordinal(2, false, false).unwrap(), "segundo");
    assert_eq!(num::ordinal(3, false, true).unwrap(), "tercer");
    assert_eq!(num::ordinal(10, false, false).unwrap(), "décimo");
    assert_eq!(num::ordinal(11, false, false).unwrap(), "undécimo");
    assert_eq!(num::ordinal(12, false, false).unwrap(), "duodécimo");
    assert_eq!(num::ordinal(13, false, false).unwrap(), "decimotercero");
    assert_eq!(num::ordinal(20, false, false).unwrap(), "vigésimo");
    assert_eq!(num::ordinal(21, false, false).unwrap(), "vigésimo primero");
    assert_eq!(num::ordinal(21, false, true).unwrap(), "vigésimo primer");
    assert_eq!(num::ordinal(21, true, false).unwrap(), "vigésima primera");
    assert_eq!(num::ordinal(35, false, false).unwrap(), "trigésimo quinto");
    assert_eq!(num::ordinal(100, false, false).unwrap(), "centésimo");
    assert!(num::ordinal(101, false, false).is_none());
    assert!(num::ordinal(0, false, false).is_none());
}

#[test]
fn a41_es_decimals_and_separators() {
    let w = |s: &str| num::number_words(s, false, false);
    assert_eq!(w("3,5").unwrap(), "tres coma cinco");
    assert_eq!(w("0,75").unwrap(), "cero coma setenta y cinco");
    assert_eq!(w("3.14").unwrap(), "tres coma catorce");
    assert_eq!(w("0,05").unwrap(), "cero coma cero cinco");
    assert_eq!(w("2,50").unwrap(), "dos coma cincuenta");
    assert_eq!(w("3,14159").unwrap(), "tres coma uno cuatro uno cinco nueve");
    assert_eq!(w("1.000").unwrap(), "mil");
    assert_eq!(w("12.345").unwrap(), "doce mil trescientos cuarenta y cinco");
    assert_eq!(w("1.234.567").unwrap(), "un millón doscientos treinta y cuatro mil quinientos sesenta y siete");
    assert_eq!(w("1.234,56").unwrap(), "mil doscientos treinta y cuatro coma cincuenta y seis");
    assert_eq!(w("1,234.56").unwrap(), "mil doscientos treinta y cuatro coma cincuenta y seis");
    assert_eq!(w("1.5").unwrap(), "uno coma cinco");
    assert_eq!(w("0.123").unwrap(), "cero coma ciento veintitrés");
    assert_eq!(w("007").unwrap(), "siete");
    assert_eq!(w("1.000.000.000.000").unwrap(), "un billón");
}

#[test]
fn a41_es_malformed_numbers_are_refused() {
    for s in ["", ".", ",", "1..2", "1,,2", ",5", "5,", "1.2.3", "1,2,3", "12.34.567", "abc", "1.0000.000", "9999999999999999999999"] {
        assert!(num::number_words(s, false, false).is_none(), "{:?}", s);
    }
}

#[test]
fn a41_es_digits_words() {
    assert_eq!(num::digits_words("0123"), "cero uno dos tres");
    assert_eq!(num::digits_words(""), "");
    assert_eq!(num::digits_words("9"), "nueve");
    assert_eq!(num::digits_words("1-2"), "uno dos");
}

#[test]
fn a41_es_currency() {
    let e = |s: &str| num::currency_words(s, num::Cur::Euro);
    assert_eq!(e("1").unwrap(), "un euro");
    assert_eq!(e("5").unwrap(), "cinco euros");
    assert_eq!(e("0").unwrap(), "cero euros");
    assert_eq!(e("21").unwrap(), "veintiún euros");
    assert_eq!(e("1,50").unwrap(), "un euro con cincuenta céntimos");
    assert_eq!(e("5,5").unwrap(), "cinco euros con cincuenta céntimos");
    assert_eq!(e("0,99").unwrap(), "noventa y nueve céntimos");
    assert_eq!(e("0,01").unwrap(), "un céntimo");
    assert_eq!(e("2.000.000").unwrap(), "dos millones de euros");
    assert_eq!(e("1.500.000").unwrap(), "un millón quinientos mil euros");
    assert!(e("2,005").is_none());
    assert_eq!(num::currency_words("10", num::Cur::Dollar).unwrap(), "diez dólares");
    assert_eq!(num::currency_words("1", num::Cur::Pound).unwrap(), "una libra");
    assert_eq!(num::currency_words("21", num::Cur::Pound).unwrap(), "veintiuna libras");
    assert_eq!(num::currency_words("200", num::Cur::Pound).unwrap(), "doscientas libras");
}

#[test]
fn a41_es_dates() {
    assert_eq!(num::date_words(31, 12, 2026).unwrap(), "treinta y uno de diciembre de dos mil veintiséis");
    assert_eq!(num::date_words(1, 1, 2027).unwrap(), "uno de enero de dos mil veintisiete");
    assert_eq!(num::date_words(5, 3, 99).unwrap(), "cinco de marzo de mil novecientos noventa y nueve");
    assert_eq!(num::date_words(1, 5, 26).unwrap(), "uno de mayo de dos mil veintiséis");
    assert_eq!(num::date_words(15, 8, 1999).unwrap(), "quince de agosto de mil novecientos noventa y nueve");
    assert!(num::date_words(32, 1, 2020).is_none());
    assert!(num::date_words(15, 13, 2020).is_none());
    assert!(num::date_words(0, 1, 2020).is_none());
}

#[test]
fn a41_es_times() {
    assert_eq!(num::time_words(10, 30, None).unwrap(), "diez y media");
    assert_eq!(num::time_words(10, 0, None).unwrap(), "diez en punto");
    assert_eq!(num::time_words(1, 15, None).unwrap(), "una y cuarto");
    assert_eq!(num::time_words(13, 30, None).unwrap(), "trece y treinta");
    assert_eq!(num::time_words(21, 5, None).unwrap(), "veintiuna y cinco");
    assert_eq!(num::time_words(0, 0, None).unwrap(), "cero en punto");
    assert_eq!(num::time_words(10, 30, Some(15)).unwrap(), "diez y media con quince segundos");
    assert_eq!(num::time_words(10, 30, Some(1)).unwrap(), "diez y media con un segundo");
    assert!(num::time_words(25, 0, None).is_none());
    assert!(num::time_words(10, 60, None).is_none());
    assert!(num::time_words(10, 0, Some(60)).is_none());
}

// ----------------------------------------------------------------------------------------------- normalisation

fn norm(s: &str) -> String {
    normalize(s)
}

#[test]
fn a41_es_normalize_numbers_with_nouns() {
    assert_eq!(norm("Tengo 21 años."), "tengo veintiún años.");
    assert_eq!(norm("Hay 1 casa."), "hay una casa.");
    assert_eq!(norm("Compré 2 libros y 3 casas."), "compré dos libros y tres casas.");
    assert_eq!(norm("Tiene 200 casas"), "tiene doscientas casas");
    assert_eq!(norm("Tiene 21 casas"), "tiene veintiuna casas");
    assert_eq!(norm("21 de mayo"), "veintiuno de mayo");
    assert_eq!(norm("Hay 31 días"), "hay treinta y un días");
    assert_eq!(norm("1 acción"), "una acción");
    assert_eq!(norm("Año 2026"), "año dos mil veintiséis");
    assert_eq!(norm("Son 5"), "son cinco");
}

#[test]
fn a41_es_normalize_dates_and_times() {
    assert_eq!(norm("31/12/2026"), "treinta y uno de diciembre de dos mil veintiséis");
    assert_eq!(norm("1-1-27"), "uno de enero de dos mil veintisiete");
    assert_eq!(norm("15.08.1999"), "quince de agosto de mil novecientos noventa y nueve");
    assert_eq!(norm("Son las 10:30."), "son las diez y media.");
    assert_eq!(norm("A las 10:00 a. m."), "a las diez en punto de la mañana");
    assert_eq!(norm("A las 18:45"), "a las dieciocho y cuarenta y cinco");
    assert_eq!(norm("10h30"), "diez y media");
    assert_eq!(norm("10 h"), "diez horas");
    // an impossible date is read as numbers and slashes
    assert_eq!(norm("45/13/2026"), "cuarenta y cinco barra trece barra dos mil veintiséis");
}

#[test]
fn a41_es_normalize_money_and_percent() {
    assert_eq!(norm("Cuesta 5,50 €."), "cuesta cinco euros con cincuenta céntimos.");
    assert_eq!(norm("10€"), "diez euros");
    assert_eq!(norm("$10"), "diez dólares");
    assert_eq!(norm("€5"), "cinco euros");
    assert_eq!(norm("1 €"), "un euro");
    assert_eq!(norm("2.000.000 €"), "dos millones de euros");
    assert_eq!(norm("50%"), "cincuenta por ciento");
    assert_eq!(norm("2,5 %"), "dos coma cinco por ciento");
    assert_eq!(norm("100 %"), "cien por ciento");
}

#[test]
fn a41_es_normalize_ordinals_signs_and_ranges() {
    assert_eq!(norm("1.º"), "primero");
    assert_eq!(norm("2.ª"), "segunda");
    assert_eq!(norm("3.er piso"), "tercer piso");
    assert_eq!(norm("21.º"), "vigésimo primero");
    assert_eq!(norm("-5"), "menos cinco");
    assert_eq!(norm("-3,5"), "menos tres coma cinco");
    assert_eq!(norm("10-20"), "diez a veinte");
    assert_eq!(norm("10-20 km"), "diez a veinte kilómetros");
    assert_eq!(norm("1999-2005"), "mil novecientos noventa y nueve a dos mil cinco");
}

#[test]
fn a41_es_normalize_units() {
    assert_eq!(norm("5 km"), "cinco kilómetros");
    assert_eq!(norm("1 km"), "un kilómetro");
    assert_eq!(norm("1 h"), "una hora");
    assert_eq!(norm("2 h"), "dos horas");
    assert_eq!(norm("21 h"), "veintiuna horas");
    assert_eq!(norm("100 km/h"), "cien kilómetros por hora");
    assert_eq!(norm("25 °C"), "veinticinco grados celsius");
    assert_eq!(norm("20°C"), "veinte grados celsius");
    assert_eq!(norm("3 m²"), "tres metros cuadrados");
    assert_eq!(norm("500 g"), "quinientos gramos");
    assert_eq!(norm("2,5 kg"), "dos coma cinco kilogramos");
    assert_eq!(norm("8 GB"), "ocho gigabytes");
    // a lone unit abbreviation without a number is not read as a unit
    assert_eq!(norm("la m"), "la m");
}

#[test]
fn a41_es_normalize_abbreviations_and_symbols() {
    assert_eq!(norm("Sr. García"), "señor garcía");
    assert_eq!(norm("Dr. Pérez"), "doctor pérez");
    assert_eq!(norm("Sra. López y Sres. Ruiz"), "señora lópez y señores ruiz");
    assert_eq!(norm("manzanas, peras, etc."), "manzanas, peras, etcétera.");
    assert_eq!(norm("en EE. UU."), "en estados unidos");
    assert_eq!(norm("p. ej. esto"), "por ejemplo esto");
    assert_eq!(norm("Vive en C/ Mayor"), "vive en calle mayor");
    assert_eq!(norm("n.º 5"), "número cinco");
    assert_eq!(norm("Nº 7"), "número siete");
    assert_eq!(norm("D. Quijote"), "don quijote");
    assert_eq!(norm("ONU"), "onu");
    assert_eq!(norm("DNI"), "de ene i");
    assert_eq!(norm("PDF"), "pe de efe");
    assert_eq!(norm("a & b"), "a y b");
    assert_eq!(norm("2+2=4"), "dos más dos igual a cuatro");
    assert_eq!(norm("a @ b"), "a arroba b");
    assert_eq!(norm("x < y"), "x menor que y");
    assert_eq!(norm("¿Qué?"), "qué?");
}

#[test]
fn a41_es_normalize_phone_numbers_and_digit_strings() {
    assert_eq!(norm("Teléfono: 600123456"), "teléfono: seis cero cero uno dos tres cuatro cinco seis");
    assert_eq!(norm("600 123 456"), "seis cero cero uno dos tres cuatro cinco seis");
    assert_eq!(norm("+34 600 123 456"), "más tres cuatro seis cero cero uno dos tres cuatro cinco seis");
    assert_eq!(norm("600-123-456"), "seis cero cero uno dos tres cuatro cinco seis");
    assert_eq!(norm("0034"), "cero cero tres cuatro");
    // a short number is a number
    assert_eq!(norm("007"), "siete");
    assert_eq!(norm("1.000.000"), "un millón");
}

#[test]
fn a41_es_normalize_urls_and_emails() {
    assert_eq!(norm("user\u{40}exemplo.invalid"), "user arroba exemplo punto invalid");
    assert_eq!(norm("https://www.exemplo.invalid/a"), "uve doble uve doble uve doble punto exemplo punto invalid barra a");
    assert_eq!(norm("www.exemplo.invalid"), "uve doble uve doble uve doble punto exemplo punto invalid");
    assert_eq!(norm("http://exemplo.invalid/ruta-1"), "exemplo punto invalid barra ruta guion uno");
}

#[test]
fn a41_es_normalize_punctuation_and_layout() {
    assert_eq!(norm("Hola, ¿qué tal?"), "hola, qué tal?");
    assert_eq!(norm("Hola, mundo. ¿Qué tal? ¡Bien!"), "hola, mundo. qué tal? bien!");
    assert_eq!(norm("uno\n\ndos"), "uno\n\ndos");
    assert_eq!(norm("uno\ndos"), "uno dos");
    assert_eq!(norm("hola — mundo"), "hola — mundo");
    assert_eq!(norm("hola - mundo"), "hola — mundo");
    assert_eq!(norm("a (b) c"), "a, b, c");
    assert_eq!(norm("«hola» \"mundo\""), "hola mundo");
    assert_eq!(norm("espera... ya"), "espera. ya");
    assert_eq!(norm("hola;adiós:fin"), "hola; adiós: fin");
    assert_eq!(norm("bien-estar"), "bien-estar");
}

#[test]
fn a41_es_normalize_case_and_composition() {
    assert_eq!(norm("CANCIÓN"), "canción");
    assert_eq!(norm("Ñandú"), "ñandú");
    assert_eq!(norm("cafe\u{301}"), "café");
    assert_eq!(norm("man\u{303}ana"), "mañana");
    assert_eq!(norm("pingu\u{308}ino"), "pingüino");
    assert_eq!(norm("Straße"), "strasse");
    assert_eq!(norm("crème"), "creme");
    assert_eq!(norm("façade"), "fasade");
}

#[test]
fn a41_es_normalize_output_alphabet() {
    let inputs = ["Hola, ¿qué tal? 3,5 % y 21 años — 31/12/2026 @ user\u{40}exemplo.invalid", "日本語 😀 mixed ÀÉ 12:30 5 km", "a\u{0301}\u{0301} ñ ü ß æ"];
    for t in inputs {
        let n = norm(t);
        for c in n.chars() {
            let ok = c.is_ascii_lowercase() || "áéíóúüñ ,;:.?!\u{2014}\n-".contains(c);
            assert!(ok, "{:?} in the output of {:?}: {:?}", c, t, n);
        }
    }
}

#[test]
fn a41_es_normalize_is_idempotent() {
    let inputs = [
        "Tengo 21 años.",
        "Cuesta 5,50 €.",
        "Hola, ¿qué tal? ¡Bien!",
        "31/12/2026 a las 10:30 a. m.",
        "Sr. García y Dr. Pérez, etc.",
        "uno\n\ndos",
        "a — b",
        "(a) [b] {c}",
        "user\u{40}exemplo.invalid y https://exemplo.invalid/x",
        "+34 600 123 456 y 600-123-456",
        "1.º 2.ª 3.er -5 10-20 50% 2,5 kg 100 km/h 25 °C",
        "EE. UU. p. ej. C/ Mayor n.º 5",
        "DNI, PDF y ONU",
        "99/99/9999 25:99 1/2/3",
        "5-",
        "- - -",
        "!!! ??? ...",
        "1 000 000 y 1.000.000.000.000",
    ];
    for t in inputs {
        let once = norm(t);
        let twice = norm(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", t);
    }
}

// ----------------------------------------------------------------------------------------------- g2p and sentences

#[test]
fn a41_es_g2p_words_and_pauses() {
    let segs = g2p("hola, mundo.");
    assert_eq!(segs.len(), 4);
    match &segs[0] {
        Seg::Word { text, .. } => assert_eq!(text, "hola"),
        other => panic!("{:?}", other),
    }
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert_eq!(segs[3], Seg::Pause(PauseKind::Period));
}

#[test]
fn a41_es_g2p_pause_kinds() {
    let segs = g2p("a? b! c; d: e — f\n\ng");
    let kinds: Vec<PauseKind> = segs.iter().filter_map(|s| if let Seg::Pause(k) = s { Some(*k) } else { None }).collect();
    assert_eq!(kinds, vec![PauseKind::Question, PauseKind::Exclamation, PauseKind::Comma, PauseKind::Comma, PauseKind::Dash, PauseKind::Paragraph]);
}

#[test]
fn a41_es_g2p_text_that_starts_with_a_pause_or_has_only_punctuation_has_no_pause_first() {
    assert!(matches!(g2p(", hola").first(), Some(Seg::Word { .. })));
    assert!(g2p("...").is_empty());
    assert!(g2p("?!").is_empty());
    assert!(g2p("").is_empty());
    assert_eq!(g2p("hola.."), g2p("hola."));
}

#[test]
fn a41_es_g2p_words_without_a_vowel_are_spelled() {
    let words = |t: &str| -> Vec<String> { g2p(t).iter().filter_map(|s| if let Seg::Word { text, .. } = s { Some(text.clone()) } else { None }).collect() };
    assert_eq!(words("cd"), vec!["ce", "de"]);
    assert_eq!(words("tv"), vec!["te", "uve"]);
    assert_eq!(words("w"), vec!["uve", "doble"]);
    assert_eq!(words("ñ"), vec!["eñe"]);
    assert_eq!(words("pc y tv"), vec!["pe", "ce", "y", "te", "uve"]);
    assert_eq!(words("bien-estar"), vec!["bien", "estar"]);
}

#[test]
fn a41_es_spelled_letters_sound_like_their_names() {
    assert_eq!(speak("cd"), format!("{} {}", d("T'e"), d("d'e")));
    assert_eq!(sym("hache"), d("'aCe"));
    assert_eq!(sym("jota"), d("x'ota"));
    assert_eq!(sym("equis"), d("'ekis"));
    assert_eq!(sym("zeta"), d("T'eta"));
    assert_eq!(sym("erre"), d("'ere"));
    assert_eq!(sym("uve"), d("'uBe"));
}

#[test]
fn a41_es_sentences() {
    assert_eq!(speak("Hola, ¿qué tal?"), d("'ola, k'e t'al?"));
    assert_eq!(speak("Buenos días."), d("bw'enos d'ias."));
    assert_eq!(speak("El gato come pescado."), d("el g'ato k'ome pesk'aDo."));
    assert_eq!(speak("Tengo 21 años."), d("t'eNgo bAntj'un 'aJos."));
    assert_eq!(speak("Son las 10:30."), d("s'on las dj'eT i m'eDja."));
    assert_eq!(speak("Cuesta 5,50 €."), d("kw'esta T'iNko 'e2Ros kon TiNkw'enta T'entimos."));
    assert_eq!(speak("¡Qué bien!"), d("k'e bj'en!"));
    assert_eq!(speak("uno\n\ndos"), d("'uno. d'os"));
    assert_eq!(speak("a — b"), format!("a\u{2014} {}", d("b'e")));
    assert_eq!(speak(""), "");
    assert_eq!(speak("..."), "");
}

#[test]
fn a41_es_the_output_uses_only_symbols_of_the_vocabulary() {
    let mut texts: Vec<String> = Vec::new();
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            texts.push((*w).to_string());
        }
    }
    texts.push("Hola, ¿qué tal? ¡Bien! El 31/12/2026 a las 10:30, 5,50 € y 50 %.".to_string());
    texts.push("Sr. García, Dr. Pérez, etc. — EE. UU. p. ej. n.º 5; DNI: 12345678".to_string());
    texts.push("user\u{40}exemplo.invalid https://www.exemplo.invalid/a?b=1&c=2".to_string());
    texts.push("日本語 😀 ÀÉÎÕÜ ß æ œ ø".to_string());
    for t in &texts {
        let s = speak(t);
        assert!(all_chars_in_vocab(&s), "{:?} gives {:?}", t, s);
    }
}

// ----------------------------------------------------------------------------------------------- limits

#[test]
fn a41_es_a_text_that_is_too_long_is_refused_with_the_coded_error() {
    let long = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&long).unwrap_err(), ERR_TEXT_TOO_LONG);
    assert_eq!(normalize(&long), "");
    assert!(g2p(&long).is_empty());
    let ok = "a ".repeat(MAX_TEXT_CHARS / 2);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a41_es_nasty_inputs_do_not_panic() {
    let many_digits = "1".repeat(5000);
    let many_dashes = "5-".repeat(5000);
    let many_words = "casa ".repeat(2000);
    let long_word = "a".repeat(20000);
    let mixed = "ñ1,".repeat(3000);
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
        "ñ",
        "\u{0301}",
        "\u{200b}",
        "日本語",
        "\u{1F600}",
        "€",
        "$",
        "%",
        "@",
        "a\u{40}b",
        "http://",
        "www.",
        "1/2/3",
        "99/99/9999",
        "25:99",
        "1.º",
        "º",
        "-",
        "--5",
        "5-",
        "-5-",
        "1-2-3-4-5-6-7-8-9",
        "+",
        "+34",
        "+3400000000000000",
        "( ( ( )",
        "\u{0000}",
        "a\u{0301}\u{0301}",
        "ÀÉÎÕÜ",
        "ß",
        "ǆ",
        "1.2.3.4",
        "1,,2",
        ".5",
        "5.",
        "10:",
        ":30",
        "h",
        "10h",
        "10h3",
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
        "chchch",
        "güe güi gue gui",
        "mente",
        "mentemente",
        "ymente",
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
fn a41_es_every_single_char_is_safe() {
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
fn a41_es_word_phones_never_panics_on_random_letter_soup() {
    // a deterministic soup of letters, accents and digraphs
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyzáéíóúüñ".chars().collect();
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
        let s = word_symbols_es(&ph);
        assert!(all_chars_in_vocab(&s), "{} -> {}", w, s);
        // at most one primary stress mark in a word that is not a -mente adverb
        assert!(s.chars().filter(|c| *c == '\u{02C8}').count() <= 1, "{} -> {}", w, s);
    }
}
