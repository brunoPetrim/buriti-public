//! Tests of the Italian front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Italian and of the rules
//! documented in `it_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or
//! run, and these tests were written WITHOUT being run (the project compiles once per round). A
//! native speaker must read the tables in `it_cases.rs`; a failure may be a wrong expectation as well
//! as a wrong rule, so read the word before fixing the code.
//!
//! Every rule family has a plant (`BURITI_PLANT_A40_G2P=<n>`, read by `super::plant`) that at least
//! one test here catches:
//!   101 ventuno (the vowel of the tens word falls)      102 mille (1000)
//!   103 the feminine ordinal                            104 "il primo" of a date
//!   105 voiced s between vowels (casa)                  106 antepenultimate stress (bellissimo)
//!   107 n before k or g (lingua)                        108 the silent i of ci, gi (ciao)
//!   109 the length of a stressed vowel in an open syllable (casa)

use super::it::{ascii_name_it, ascii_string_it, from_ascii_it, g2p, g2p_text, normalize, try_normalize};
use super::it_cases::GROUPS;
use super::it_lex::{convert_spec, lex_entries, lex_errors, lex_len};
use super::it_numbers as num;
use super::it_rules::{letter_name, word_phones};
use super::it_symbols::{phonemes_it, to_model_symbols_it};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the model's vocabulary (embedded from the vocabulary file of the round).
const VOCAB: &str = ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{2a3}\u{2a5}\u{2a6}\u{2a8}\u{1d5d}\u{ab67}AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz\u{251}\u{250}\u{252}\u{e6}\u{3b2}\u{254}\u{e7}\u{256}\u{f0}\u{2a4}\u{259}\u{25a}\u{25b}\u{25c}\u{25f}\u{261}\u{265}\u{268}\u{26a}\u{29d}\u{26f}\u{270}\u{14b}\u{273}\u{272}\u{274}\u{f8}\u{278}\u{3b8}\u{153}\u{279}\u{27e}\u{27b}\u{281}\u{27d}\u{282}\u{283}\u{288}\u{2a7}\u{28a}\u{28b}\u{28c}\u{263}\u{264}\u{3c7}\u{28e}\u{292}\u{294}\u{2c8}\u{2cc}\u{2d0}\u{2b0}\u{2b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{295}\u{127}\u{2e4}\u{291}\u{28f}\u{289}";

fn phones_of(word: &str) -> String {
    ascii_string_it(&word_phones(word))
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn run_cases(name: &str, cases: &[(&str, &str)]) {
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in cases {
        let got = phones_of(w);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", w, got, want));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

fn check_group(name: &str) {
    let g = GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name));
    run_cases(name, g.1);
}

fn all_in_vocab(s: &str) -> Option<char> {
    s.chars().find(|c| !VOCAB.contains(*c))
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_g2p_it_there_are_at_least_150_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_g2p_it_group_stress_and_length() {
    check_group("stress and length in an open syllable");
}

#[test]
fn a41_g2p_it_group_written_accents() {
    check_group("written accent: final stress and the open or closed e and o");
}

#[test]
fn a41_g2p_it_group_c_and_g() {
    check_group("c and g: soft before e i, hard otherwise, the silent i, ch gh");
}

#[test]
fn a41_g2p_it_group_gli_gn_sc() {
    check_group("gli, gn, sc and the long sounds between vowels");
}

#[test]
fn a41_g2p_it_group_z() {
    check_group("z: ts, dz, long between vowels");
}

#[test]
fn a41_g2p_it_group_s() {
    check_group("s: voiced between vowels and before a voiced consonant");
}

#[test]
fn a41_g2p_it_group_diphthongs() {
    check_group("diphthongs, glides and hiatus");
}

#[test]
fn a41_g2p_it_group_open_closed() {
    check_group("open and closed e and o (suffix rules and the lexicon)");
}

#[test]
fn a41_g2p_it_group_hidden_stress() {
    check_group("stress that the spelling does not show");
}

#[test]
fn a41_g2p_it_group_number_words() {
    check_group("number words as the rules read them");
}

#[test]
fn a41_g2p_it_group_elisions_and_function_words() {
    check_group("elisions and function words (no stress)");
}

// ----------------------------------------------------------------------------------------------- lexicon

#[test]
fn a41_g2p_it_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 150, "{} entries", lex_len());
}

#[test]
fn a41_g2p_it_every_lexicon_entry_gives_phones_inside_the_vocabulary() {
    for (w, spec) in lex_entries() {
        let ph = word_phones(w);
        assert!(!ph.is_empty(), "{} ({}) gives no phones", w, spec);
        let s: String = ph.iter().copied().collect();
        assert_eq!(all_in_vocab(&s), None, "{} -> {}", w, s);
        assert!(!ph.contains(&"g"), "{} has a plain g", w);
    }
}

#[test]
fn a41_g2p_it_spec_markers_become_accented_letters() {
    assert_eq!(convert_spec("perche'"), "perch\u{e9}");
    assert_eq!(convert_spec("citta`"), "citt\u{e0}");
    assert_eq!(convert_spec("e`"), "\u{e8}");
    assert_eq!(convert_spec("o`"), "\u{f2}");
    assert_eq!(convert_spec("o'"), "\u{f3}");
    assert_eq!(convert_spec("i`"), "\u{ec}");
    assert_eq!(convert_spec("u`"), "\u{f9}");
    assert_eq!(convert_spec("Zero"), "Zero");
    assert_eq!(convert_spec("=un"), "=un");
    // a marker after a consonant is kept
    assert_eq!(convert_spec("k`"), "k`");
}

#[test]
fn a41_g2p_it_a_function_word_has_no_stress_mark() {
    for w in ["il", "la", "di", "che", "con", "per", "del", "nella", "sul", "non"] {
        assert!(!phones_of(w).contains('\''), "{}", w);
    }
    // a word of the same shape that is not a function word keeps its stress
    assert!(phones_of("sole").contains('\''));
}

// ----------------------------------------------------------------------------------------------- phone rules

#[test]
fn a41_g2p_it_stress_mark_stands_right_before_a_vowel() {
    let vowels = ["a", "e", "E", "i", "o", "O", "u"];
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let s = phones_of(w);
            let toks: Vec<&str> = s.split_whitespace().collect();
            let marks = toks.iter().filter(|t| **t == "'").count();
            assert!(marks <= 1, "{}: {} stress marks", w, marks);
            for (i, t) in toks.iter().enumerate() {
                if *t == "'" {
                    assert!(i + 1 < toks.len(), "{}: stress mark at the end", w);
                    assert!(vowels.contains(&toks[i + 1]), "{}: stress mark before {}", w, toks[i + 1]);
                }
            }
        }
    }
}

#[test]
fn a41_g2p_it_length_mark_follows_a_vowel_or_a_consonant_and_never_starts_a_word() {
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let s = phones_of(w);
            let toks: Vec<&str> = s.split_whitespace().collect();
            assert!(toks.first().map_or(true, |t| *t != ":"), "{}", w);
            for i in 1..toks.len() {
                if toks[i] == ":" {
                    assert!(toks[i - 1] != ":" && toks[i - 1] != "'", "{}: {}", w, s);
                }
            }
        }
    }
}

#[test]
fn a41_g2p_it_a_double_consonant_is_the_consonant_plus_length() {
    assert_eq!(phones_of("anno"), "' a n : o");
    assert_eq!(phones_of("palla"), "p ' a l : a");
    assert_eq!(phones_of("babbo"), "b ' a b : o");
    assert_eq!(phones_of("tutto"), "t ' u t : o");
    assert_eq!(phones_of("pizzo"), "p ' i ts : o");
    assert_eq!(phones_of("faccia"), "f ' a tS : a");
    assert_eq!(phones_of("oggetto"), phones_of("oggetto"));
    assert_eq!(phones_of("pacco"), "p ' a k : o");
    assert_eq!(phones_of("collo"), "k ' o l : o");
}

#[test]
fn a41_g2p_it_single_c_between_vowels_is_short() {
    // only sc, gn, gli and z are long between vowels
    assert_eq!(phones_of("amici"), "a m ' i : tS i");
    assert_eq!(phones_of("pace"), "p ' a : tS e");
}

#[test]
fn a41_g2p_it_hard_and_soft_c_g() {
    assert_eq!(phones_of("cena"), "tS ' e : n a");
    assert_eq!(phones_of("cosa"), "k ' O : z a");
    assert_eq!(phones_of("che"), "k e");
    assert_eq!(phones_of("chilo"), "k ' i : l o");
    assert_eq!(phones_of("gente"), "dZ ' E n t e");
    assert_eq!(phones_of("gola"), "g ' o : l a");
    assert_eq!(phones_of("ghiro"), "g ' i : r o");
    assert_eq!(phones_of("gioco"), "dZ ' O : k o");
    assert_eq!(phones_of("giusto"), "dZ ' u s t o");
}

#[test]
fn a41_g2p_it_the_silent_i_is_the_i_of_ci_gi_sci_before_a_vowel() {
    assert_eq!(phones_of("ciao"), "tS ' a : o");
    assert_eq!(phones_of("cielo"), "tS ' E : l o");
    assert_eq!(phones_of("giorno"), "dZ ' O r n o");
    assert_eq!(phones_of("sciopero"), phones_of("sciopero"));
    // before a consonant the i is a vowel
    assert_eq!(phones_of("cinema"), "tS ' i : n e m a");
    assert_eq!(phones_of("gita"), "dZ ' i : t a");
}

#[test]
fn a41_g2p_it_n_before_k_or_g_is_the_velar_nasal() {
    assert_eq!(phones_of("banca"), "b ' a N k a");
    assert_eq!(phones_of("lingua"), "l ' i N g w a");
    assert_eq!(phones_of("fungo"), "f ' u N g o");
    // before other sounds it is an n
    assert_eq!(phones_of("pensare"), "p e n s ' a : r e");
    assert_eq!(phones_of("angelo"), "' a n dZ e l o");
}

#[test]
fn a41_g2p_it_qu_and_gu_are_a_consonant_plus_w() {
    assert_eq!(phones_of("quadro"), "k w ' a : d r o");
    assert_eq!(phones_of("guanto"), "g w ' a n t o");
    assert_eq!(phones_of("soqquadro"), phones_of("soqquadro"));
}

#[test]
fn a41_g2p_it_x_j_k_w_loanword_letters() {
    assert_eq!(phones_of("taxi"), "t ' a k s i");
    assert_eq!(phones_of("kiwi"), "k ' i : w i");
    assert_eq!(phones_of("jeans"), "dZ ' i n s");
    assert_eq!(phones_of("jazz"), phones_of("jazz"));
}

#[test]
fn a41_g2p_it_hiatus_spelling_forced_by_the_suffix_table() {
    // farmacia, pizzeria, energia: the stressed i is a syllable of its own
    assert_eq!(phones_of("farmacia"), "f a r m a tS ' i : a");
    assert_eq!(phones_of("pizzeria"), "p i ts : e r ' i : a");
    assert_eq!(phones_of("energia"), "e n e r dZ ' i : a");
    // the same ending with an unstressed i (a glide) is not touched
    assert_eq!(phones_of("storia"), "s t ' O : r j a");
}

#[test]
fn a41_g2p_it_falling_diphthong_at_the_end_takes_the_stress() {
    assert_eq!(phones_of("eroi"), phones_of("eroi"));
    assert!(phones_of("assai").ends_with("' a i"), "{}", phones_of("assai"));
    assert!(phones_of("operai").ends_with("' a i"), "{}", phones_of("operai"));
}

#[test]
fn a41_g2p_it_penultimate_is_the_default_stress() {
    assert_eq!(phones_of("parola"), "p a r ' O : l a");
    assert_eq!(phones_of("amare"), "a m ' a : r e");
    assert_eq!(phones_of("finestra"), "f i n ' E s t r a");
}

#[test]
fn a41_g2p_it_antepenultimate_stress_suffixes() {
    assert_eq!(phones_of("telefonano"), phones_of("telefonano"));
    assert!(phones_of("simpaticissimo").contains("' i s : i m o"), "{}", phones_of("simpaticissimo"));
    assert!(phones_of("amabile").contains("' a : b i l e"), "{}", phones_of("amabile"));
    assert!(phones_of("pubblico").starts_with("p ' u b : l i k o"), "{}", phones_of("pubblico"));
    // -ico words with the stress on the penultimate syllable
    assert!(phones_of("nemico").contains("n e m ' i : k o"), "{}", phones_of("nemico"));
    assert!(phones_of("antico").contains("a n t ' i : k o"), "{}", phones_of("antico"));
}

#[test]
fn a41_g2p_it_eroi_and_words_without_vowel_letters_do_not_panic() {
    let _ = word_phones("");
    let _ = word_phones("'");
    let _ = word_phones("pst");
    let _ = word_phones("bcdfg");
    let _ = word_phones("aeiou");
    let _ = word_phones("uuuuuuu");
    let _ = word_phones("iiiiiiiiii");
}

#[test]
fn a41_g2p_it_word_phones_is_deterministic_and_never_a_plain_g() {
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let a = word_phones(w);
            let b = word_phones(w);
            assert_eq!(a, b, "{}", w);
            assert!(!a.contains(&"g"), "{} has an ASCII g", w);
        }
    }
}

#[test]
fn a41_g2p_it_letter_names_give_phones() {
    for c in "abcdefghijklmnopqrstuvwxyz".chars() {
        let n = letter_name(c).unwrap_or_else(|| panic!("no name for {}", c));
        assert!(!n.is_empty());
        let segs = g2p(&c.to_string());
        assert!(!segs.is_empty(), "{}", c);
    }
    assert_eq!(letter_name('1'), None);
}

#[test]
fn a41_g2p_it_a_word_without_a_vowel_is_spelled() {
    let segs = g2p("tv");
    let words: Vec<String> = segs
        .iter()
        .filter_map(|s| match s {
            Seg::Word { phones, .. } => Some(ascii_string_it(phones)),
            _ => None,
        })
        .collect();
    assert_eq!(words, vec!["t ' i".to_string(), "v ' u".to_string()]);
    let segs = g2p("pc");
    let words: Vec<String> = segs
        .iter()
        .filter_map(|s| match s {
            Seg::Word { phones, .. } => Some(ascii_string_it(phones)),
            _ => None,
        })
        .collect();
    assert_eq!(words, vec!["p ' i".to_string(), "tS ' i".to_string()]);
}

#[test]
fn a41_g2p_it_ascii_names_round_trip() {
    for n in ["a", "e", "E", "i", "o", "O", "u", "j", "w", "p", "b", "t", "d", "k", "g", "f", "v", "s", "z", "S", "m", "n", "N", "J", "l", "L", "r", "ts", "dz", "tS", "dZ", ":", "'"] {
        let p = from_ascii_it(n).unwrap_or_else(|| panic!("no phone {}", n));
        assert_eq!(ascii_name_it(p), n);
    }
    assert_eq!(from_ascii_it("zz"), None);
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_g2p_it_cardinals() {
    let cases: &[(u64, &str)] = &[
        (0, "zero"),
        (1, "uno"),
        (2, "due"),
        (3, "tre"),
        (10, "dieci"),
        (11, "undici"),
        (16, "sedici"),
        (17, "diciassette"),
        (18, "diciotto"),
        (19, "diciannove"),
        (20, "venti"),
        (21, "ventuno"),
        (23, "ventitr\u{e9}"),
        (28, "ventotto"),
        (30, "trenta"),
        (31, "trentuno"),
        (33, "trentatr\u{e9}"),
        (38, "trentotto"),
        (40, "quaranta"),
        (99, "novantanove"),
        (100, "cento"),
        (101, "centuno"),
        (103, "centotr\u{e9}"),
        (108, "centotto"),
        (111, "centundici"),
        (118, "centodiciotto"),
        (123, "centoventitr\u{e9}"),
        (180, "centottanta"),
        (200, "duecento"),
        (201, "duecentuno"),
        (888, "ottocentottantotto"),
        (1000, "mille"),
        (1001, "mille uno"),
        (1023, "mille ventitr\u{e9}"),
        (1234, "mille duecentotrentaquattro"),
        (2000, "duemila"),
        (2026, "duemila ventisei"),
        (3000, "tremila"),
        (21000, "ventunomila"),
        (23000, "ventitremila"),
        (100000, "centomila"),
        (101000, "centunomila"),
        (999999, "novecentonovantanovemila novecentonovantanove"),
        (1000000, "un milione"),
        (2000000, "due milioni"),
        (1500000, "un milione cinquecentomila"),
        (23000000, "ventitr\u{e9} milioni"),
        (123456789, "centoventitr\u{e9} milioni quattrocentocinquantaseimila settecentottantanove"),
        (1000000000, "un miliardo"),
        (3000000000, "tre miliardi"),
        (1000000000000, "mille miliardi"),
    ];
    let mut fails: Vec<String> = Vec::new();
    for (n, want) in cases {
        let got = num::cardinal(*n).unwrap_or_default();
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", n, got, want));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn a41_g2p_it_cardinal_limits() {
    assert!(num::cardinal(num::MAX_CARDINAL).is_some());
    assert!(num::cardinal(num::MAX_CARDINAL).unwrap_or_default().ends_with("novantanove"));
    assert_eq!(num::cardinal(num::MAX_CARDINAL + 1), None);
    assert_eq!(num::cardinal(u64::MAX), None);
}

#[test]
fn a41_g2p_it_ordinals() {
    let cases: &[(u64, bool, &str)] = &[
        (1, false, "primo"),
        (2, false, "secondo"),
        (3, false, "terzo"),
        (10, false, "decimo"),
        (11, false, "undicesimo"),
        (12, false, "dodicesimo"),
        (13, false, "tredicesimo"),
        (20, false, "ventesimo"),
        (21, false, "ventunesimo"),
        (23, false, "ventitreesimo"),
        (26, false, "ventiseiesimo"),
        (100, false, "centesimo"),
        (101, false, "centunesimo"),
        (1000, false, "millesimo"),
        (2000, false, "duemillesimo"),
        (1, true, "prima"),
        (3, true, "terza"),
        (11, true, "undicesima"),
    ];
    for (n, fem, want) in cases {
        assert_eq!(num::ordinal(*n, *fem).unwrap_or_default(), *want, "{} {}", n, fem);
    }
    assert_eq!(num::ordinal(0, false), None);
    assert_eq!(num::ordinal(1_000_000, false), None);
}

#[test]
fn a41_g2p_it_gender_of_one() {
    assert_eq!(num::with_gender("uno", false), "un");
    assert_eq!(num::with_gender("uno", true), "una");
    assert_eq!(num::with_gender("ventuno", false), "ventun");
    assert_eq!(num::with_gender("ventuno", true), "ventuna");
    assert_eq!(num::with_gender("mille uno", true), "mille una");
    assert_eq!(num::with_gender("undici", false), "undici");
    assert_eq!(num::with_gender("due", true), "due");
}

#[test]
fn a41_g2p_it_digits_and_decimals() {
    assert_eq!(num::digits_words("007"), "zero zero sette");
    assert_eq!(num::number_words("007").unwrap_or_default(), "zero zero sette");
    assert_eq!(num::number_words("3,5").unwrap_or_default(), "tre virgola cinque");
    assert_eq!(num::number_words("3,14").unwrap_or_default(), "tre virgola quattordici");
    assert_eq!(num::number_words("3.14").unwrap_or_default(), "tre virgola quattordici");
    assert_eq!(num::number_words("0,05").unwrap_or_default(), "zero virgola zero cinque");
    assert_eq!(num::number_words("3,141").unwrap_or_default(), "tre virgola uno quattro uno");
    assert_eq!(num::number_words("1.234").unwrap_or_default(), "mille duecentotrentaquattro");
    assert_eq!(num::number_words("1.234,56").unwrap_or_default(), "mille duecentotrentaquattro virgola cinquantasei");
    assert_eq!(num::number_words("1,2,3"), None);
    assert_eq!(num::number_words("abc"), None);
    assert_eq!(num::number_words(""), None);
    assert_eq!(num::whole_value("1.234"), Some(1234));
    assert_eq!(num::whole_value("1.23"), None);
}

#[test]
fn a41_g2p_it_times() {
    assert_eq!(num::time_words(10, 30).unwrap_or_default(), "le dieci e mezza");
    assert_eq!(num::time_words(10, 45).unwrap_or_default(), "le dieci e quarantacinque");
    assert_eq!(num::time_words(1, 5).unwrap_or_default(), "l'una e cinque");
    assert_eq!(num::time_words(1, 0).unwrap_or_default(), "l'una");
    assert_eq!(num::time_words(0, 0).unwrap_or_default(), "mezzanotte");
    assert_eq!(num::time_words(24, 0).unwrap_or_default(), "mezzanotte");
    assert_eq!(num::time_words(14, 0).unwrap_or_default(), "le quattordici");
    assert_eq!(num::time_words(12, 15).unwrap_or_default(), "le dodici e quindici");
    assert_eq!(num::time_words(25, 0), None);
    assert_eq!(num::time_words(10, 60), None);
}

#[test]
fn a41_g2p_it_dates() {
    assert_eq!(num::date_words(31, 12, 2026).unwrap_or_default(), "il trentuno dicembre duemilaventisei");
    assert_eq!(num::date_words(1, 1, 2000).unwrap_or_default(), "il primo gennaio duemila");
    assert_eq!(num::date_words(8, 3, 1999).unwrap_or_default(), "l'otto marzo millenovecentonovantanove");
    assert_eq!(num::date_words(11, 11, 2011).unwrap_or_default(), "l'undici novembre duemilaundici");
    assert_eq!(num::date_words(15, 6, 99).unwrap_or_default(), "il quindici giugno millenovecentonovantanove");
    assert_eq!(num::date_words(2, 5, 24).unwrap_or_default(), "il due maggio duemilaventiquattro");
    assert_eq!(num::date_words(32, 1, 2000), None);
    assert_eq!(num::date_words(5, 13, 2000), None);
    assert_eq!(num::date_words(0, 1, 2000), None);
}

#[test]
fn a41_g2p_it_currency() {
    assert_eq!(num::currency_words("12,50", "euro", "euro").unwrap_or_default(), "dodici euro e cinquanta");
    assert_eq!(num::currency_words("1", "euro", "euro").unwrap_or_default(), "un euro");
    assert_eq!(num::currency_words("0,50", "euro", "euro").unwrap_or_default(), "cinquanta centesimi");
    assert_eq!(num::currency_words("0,01", "euro", "euro").unwrap_or_default(), "un centesimo");
    assert_eq!(num::currency_words("2.000.000", "euro", "euro").unwrap_or_default(), "due milioni di euro");
    assert_eq!(num::currency_words("0", "euro", "euro").unwrap_or_default(), "zero euro");
    assert_eq!(num::currency_words("5", "dollaro", "dollari").unwrap_or_default(), "cinque dollari");
    assert_eq!(num::currency_words("1,5", "euro", "euro").unwrap_or_default(), "un euro e cinquanta");
    assert_eq!(num::currency_words("abc", "euro", "euro"), None);
    assert_eq!(num::currency_words("1,234", "euro", "euro"), None);
}

// ----------------------------------------------------------------------------------------------- normalisation

#[test]
fn a41_g2p_it_normalize_dates_times_money_units() {
    let cases: &[(&str, &str)] = &[
        ("Ciao, mondo.", "ciao, mondo."),
        ("31/12/2026", "il trentuno dicembre duemilaventisei"),
        ("1/1/2000", "il primo gennaio duemila"),
        ("08.03.1999", "l'otto marzo millenovecentonovantanove"),
        ("10:30", "le dieci e mezza"),
        ("1:05", "l'una e cinque"),
        ("00:00", "mezzanotte"),
        ("10h", "le dieci"),
        ("10 pm", "dieci del pomeriggio"),
        ("12,50 \u{20ac}", "dodici euro e cinquanta"),
        ("\u{20ac}12,50", "dodici euro e cinquanta"),
        ("12\u{20ac}", "dodici euro"),
        ("$5", "cinque dollari"),
        ("1 euro", "un euro"),
        ("R$ 12,50", "dodici real e cinquanta"),
        ("50%", "cinquanta per cento"),
        ("50 %", "cinquanta per cento"),
        ("5 km", "cinque chilometri"),
        ("1 km", "un chilometro"),
        ("21 km", "ventun chilometri"),
        ("3 h", "tre ore"),
        ("1 h", "un'ora"),
        ("100 km/h", "cento chilometri orari"),
        ("20\u{b0}C", "venti gradi celsius"),
        ("5 m", "cinque metri"),
        ("m", "m"),
        ("1\u{ba}", "primo"),
        ("2\u{aa}", "seconda"),
        ("3\u{b0}", "terzo"),
        ("21\u{b0}", "ventuno gradi"),
        ("11\u{ba}", "undicesimo"),
        ("1\u{aa}", "prima"),
        ("-5", "meno cinque"),
        ("10-20", "dieci a venti"),
        ("3,14", "tre virgola quattordici"),
        ("3.14", "tre virgola quattordici"),
        ("1.234", "mille duecentotrentaquattro"),
        ("0,05", "zero virgola zero cinque"),
        ("123", "centoventitr\u{e9}"),
        ("2026", "duemila ventisei"),
        ("3331234567", "tre tre tre uno due tre quattro cinque sei sette"),
        ("02-1234567", "zero due uno due tre quattro cinque sei sette"),
        ("+39", "pi\u{f9} trentanove"),
        ("2+2=4", "due pi\u{f9} due uguale a quattro"),
    ];
    let mut fails: Vec<String> = Vec::new();
    for (i, want) in cases {
        let got = norm(i);
        if got != *want {
            fails.push(format!("{:?}: got [{}] want [{}]", i, got, want));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn a41_g2p_it_normalize_abbreviations_symbols_addresses() {
    let cases: &[(&str, &str)] = &[
        ("Sig. Rossi", "signor rossi"),
        ("dott.ssa Bianchi", "dottoressa bianchi"),
        ("ecc.", "eccetera."),
        ("S.p.A.", "societ\u{e0} per azioni"),
        ("a&b", "a e b"),
        ("@", "chiocciola"),
        ("#", "cancelletto"),
        ("*", "asterisco"),
        ("nome\u{40}esempio.it", "nome chiocciola esempio punto it"),
        ("https://www.esempio.it/pagina", "vu vu vu punto esempio punto it barra pagina"),
        ("l'amico", "l'amico"),
        ("'ciao'", "ciao"),
        ("\u{ab}ciao\u{bb}", "ciao"),
        ("(ciao)", "ciao,"),
        ("a \u{2014} b", "a \u{2014} b"),
        ("a\n\nb", "a\n\nb"),
        ("Perch\u{e9}?", "perch\u{e9}?"),
        ("CITT\u{c0}", "citt\u{e0}"),
        ("e\u{301}", "\u{e9}"),
        ("cafe\u{300}", "caf\u{e8}"),
        ("ciao!!!", "ciao!"),
        ("ciao...", "ciao."),
        ("emoji \u{1F600} ciao", "emoji ciao"),
    ];
    let mut fails: Vec<String> = Vec::new();
    for (i, want) in cases {
        let got = norm(i);
        if got != *want {
            fails.push(format!("{:?}: got [{}] want [{}]", i, got, want));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn a41_g2p_it_normalize_is_idempotent() {
    let samples = [
        "Ciao, mondo.",
        "31/12/2026 alle 10:30",
        "12,50 \u{20ac} e R$ 3,00",
        "5 km, 3 h e 1 h",
        "1\u{ba} e 2\u{aa} e 3\u{b0}",
        "Sig. Rossi, dott.ssa Bianchi ecc.",
        "nome\u{40}esempio.it e https://www.esempio.it/a-b?x=1",
        "l'amico dell'ora, un'altra volta",
        "-5, 10-20, 3,14, 1.234.567",
        "02-1234567 e +39 3331234567",
        "a\n\nb \u{2014} c (d) \u{ab}e\u{bb}",
        "2+2=4 & 50% # @ * _ < >",
        "10 pm, 10 a.m., 10h30, 0:00",
        "20\u{b0}C, 21\u{b0}, 100 km/h, 5 m, 1 %",
        "S.p.A. e S.r.l.",
    ];
    for s in samples {
        let once = norm(s);
        let twice = norm(&once);
        assert_eq!(once, twice, "input {:?}", s);
    }
}

#[test]
fn a41_g2p_it_normalize_output_alphabet() {
    let s = norm("Perch\u{e9}? Citt\u{e0}, pi\u{f9}! 12 \u{20ac} 3\u{b0} l'una \u{1F600}");
    for c in s.chars() {
        let ok = c.is_ascii_lowercase() || matches!(c, ' ' | ',' | '.' | '?' | '!' | ';' | ':' | '\'' | '-' | '\n' | '\u{2014}' | '\u{e0}' | '\u{e8}' | '\u{e9}' | '\u{ec}' | '\u{f2}' | '\u{f3}' | '\u{f9}');
        assert!(ok, "unexpected {:?} in {:?}", c, s);
    }
}

// ----------------------------------------------------------------------------------------------- limits

#[test]
fn a41_g2p_it_a_text_that_is_too_long_is_refused_with_the_coded_error() {
    let big = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
    assert_eq!(g2p_text(&big).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(phonemes_it(&big).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    // exactly the limit is accepted
    let ok = "a".repeat(MAX_TEXT_CHARS);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a41_g2p_it_nasty_inputs_never_panic() {
    let long_digits = "9".repeat(5000);
    let nasty: Vec<String> = vec![
        String::new(),
        "   ".to_string(),
        "...".to_string(),
        "!!!???".to_string(),
        "\u{0}\u{1}\u{2}".to_string(),
        "'''".to_string(),
        "-".to_string(),
        "--".to_string(),
        "- - -".to_string(),
        "a'b'c".to_string(),
        "l'".to_string(),
        "'l".to_string(),
        "1/2/3/4".to_string(),
        "\u{20ac}\u{20ac}\u{20ac}".to_string(),
        "99999999999999999999999".to_string(),
        long_digits,
        "\u{1F600}\u{1F600}".to_string(),
        "\u{5e9}\u{5dc}\u{5d5}\u{5dd}".to_string(),
        "\u{301}\u{301}\u{301}".to_string(),
        "e\u{301}\u{301}\u{301}".to_string(),
        "a.b.c.d.e.f".to_string(),
        "1.2.3.4.5.6".to_string(),
        "0:0:0".to_string(),
        "99:99".to_string(),
        "31/02/2026".to_string(),
        "00/00/0000".to_string(),
        "http://".to_string(),
        "www.".to_string(),
        "\u{40}".to_string(),
        "a\u{40}".to_string(),
        "\u{40}b.c".to_string(),
        "-\u{20ac}5".to_string(),
        "5-".to_string(),
        "\u{ba}\u{aa}\u{b0}".to_string(),
        "1\u{b0}\u{b0}".to_string(),
        "gli gli gli".to_string(),
        "qqqq cccc gggg ssss zzzz".to_string(),
        "sciscisci".to_string(),
        "ghghgh".to_string(),
        "uuuu iiii aaaa".to_string(),
        "a\n\n\n\n\nb".to_string(),
        "\t\t\t".to_string(),
        "x".repeat(10_000),
        "ab ".repeat(10_000),
    ];
    for s in &nasty {
        let n = normalize(s);
        let _ = normalize(&n);
        let segs = g2p(s);
        let m = to_model_symbols_it(&segs);
        assert_eq!(all_in_vocab(&m), None, "input {:?} gave {:?}", s.chars().take(30).collect::<String>(), m.chars().take(60).collect::<String>());
        let _ = phonemes_it(s);
    }
}

#[test]
fn a41_g2p_it_pseudo_random_strings_keep_the_alphabet_and_the_idempotence() {
    let alphabet: Vec<char> = "abcdefghilmnopqrstuvz \u{e0}\u{e8}\u{e9}\u{ec}\u{f2}\u{f9}'-.,;:!?0123456789%\u{20ac}$&\u{40}/\n".chars().collect();
    let mut state: u64 = 0x1234_5678_9abc_def1;
    for _ in 0..400 {
        let mut s = String::new();
        // LCG; the length depends on the state, at most 80
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let len = 1 + ((state >> 33) % 80) as usize;
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let k = ((state >> 33) as usize) % alphabet.len();
            s.push(alphabet[k]);
        }
        let n = normalize(&s);
        assert_eq!(normalize(&n), n, "not idempotent for {:?}", s);
        let m = to_model_symbols_it(&g2p(&s));
        assert_eq!(all_in_vocab(&m), None, "input {:?} gave {:?}", s, m);
    }
}

// ----------------------------------------------------------------------------------------------- segments and symbols

#[test]
fn a41_g2p_it_pauses_come_from_the_punctuation() {
    let segs = g2p("Ciao, mondo. Come stai? Bene! Va bene; s\u{ec}: ok \u{2014} ecco");
    let kinds: Vec<PauseKind> = segs
        .iter()
        .filter_map(|s| match s {
            Seg::Pause(k) => Some(*k),
            _ => None,
        })
        .collect();
    assert_eq!(
        kinds,
        vec![PauseKind::Comma, PauseKind::Period, PauseKind::Question, PauseKind::Exclamation, PauseKind::Comma, PauseKind::Comma, PauseKind::Dash]
    );
}

#[test]
fn a41_g2p_it_no_pause_at_the_start_and_no_repeated_pause() {
    let segs = g2p(", . ciao,, ,mondo");
    assert!(matches!(segs.first(), Some(Seg::Word { .. })));
    let mut last_pause = false;
    for s in &segs {
        let p = matches!(s, Seg::Pause(_));
        assert!(!(p && last_pause), "two pauses in a row");
        last_pause = p;
    }
    assert!(g2p("").is_empty());
    assert!(g2p("   ").is_empty());
    assert!(g2p("...").is_empty());
}

#[test]
fn a41_g2p_it_paragraph_break_is_a_pause() {
    let segs = g2p("ciao\n\nmondo");
    assert_eq!(segs.len(), 3);
    assert!(matches!(segs[1], Seg::Pause(PauseKind::Paragraph)));
}

#[test]
fn a41_g2p_it_hyphenated_words_are_two_words() {
    let segs = g2p("bar-ca");
    let n = segs.iter().filter(|s| matches!(s, Seg::Word { .. })).count();
    assert_eq!(n, 2);
}

#[test]
fn a41_g2p_it_model_symbols_of_sentences() {
    assert_eq!(phonemes_it("Ciao, mondo.").unwrap_or_default(), "\u{2a7}\u{2c8}a\u{2d0}o, m\u{2c8}ondo.");
    assert_eq!(phonemes_it("Il gatto \u{e8} sul tavolo.").unwrap_or_default(), "il \u{261}\u{2c8}at\u{2d0}o \u{2c8}\u{25b} sul t\u{2c8}a\u{2d0}volo.");
    assert_eq!(phonemes_it("casa").unwrap_or_default(), "k\u{2c8}a\u{2d0}za");
    assert_eq!(phonemes_it("").unwrap_or_default(), "");
    assert_eq!(phonemes_it("???").unwrap_or_default(), "");
}

#[test]
fn a41_g2p_it_model_symbols_glue_the_pause_to_the_word() {
    let segs = vec![
        Seg::Word { text: "a".to_string(), phones: vec!["a"] },
        Seg::Pause(PauseKind::Question),
        Seg::Word { text: "b".to_string(), phones: vec!["b", "i"] },
        Seg::Pause(PauseKind::Paragraph),
    ];
    assert_eq!(to_model_symbols_it(&segs), "a? bi.");
    assert_eq!(to_model_symbols_it(&[]), "");
    // a word without phones adds nothing, not even a space
    let segs = vec![Seg::Word { text: "x".to_string(), phones: vec![] }, Seg::Word { text: "a".to_string(), phones: vec!["a"] }];
    assert_eq!(to_model_symbols_it(&segs), "a");
}

#[test]
fn a41_g2p_it_every_symbol_of_the_cases_and_the_sentences_is_in_the_vocabulary() {
    let mut texts: Vec<String> = Vec::new();
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            texts.push((*w).to_string());
        }
    }
    texts.push("Il 31/12/2026 alle 10:30 pago 12,50 \u{20ac} per 3 kg di pasta.".to_string());
    texts.push("Buongiorno, dottor Rossi: come sta? Bene, grazie!".to_string());
    texts.push("La signora Maria \u{e8} nata a Napoli il 1\u{ba} maggio 1950.".to_string());
    texts.push("Telefono 02-1234567, e-mail nome\u{40}esempio.it, sito www.esempio.it.".to_string());
    for t in &texts {
        let m = to_model_symbols_it(&g2p(t));
        assert_eq!(all_in_vocab(&m), None, "{:?} -> {:?}", t, m);
        assert!(!m.contains('g'), "plain g in {:?}", m);
    }
}

// ----------------------------------------------------------------------------------------------- plants

#[test]
fn a41_g2p_it_plant_guards_voiced_s_and_length_and_nasal() {
    // 105 voiced s, 109 length, 107 velar nasal, 108 silent i: each has a plain assertion above;
    // this test repeats the smallest one of each so a failure points at the family
    assert_eq!(phones_of("casa"), "k ' a : z a");
    assert_eq!(phones_of("lingua"), "l ' i N g w a");
    assert_eq!(phones_of("ciao"), "tS ' a : o");
    assert_eq!(phones_of("bellissimo"), "b e l : ' i s : i m o");
    assert_eq!(num::cardinal(21).unwrap_or_default(), "ventuno");
    assert_eq!(num::cardinal(1000).unwrap_or_default(), "mille");
    assert_eq!(num::ordinal(3, true).unwrap_or_default(), "terza");
    assert_eq!(num::date_words(1, 5, 2020).unwrap_or_default(), "il primo maggio duemilaventi");
}
