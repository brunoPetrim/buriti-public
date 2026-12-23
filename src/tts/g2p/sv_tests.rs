//! Tests of the Swedish front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Swedish and of the rules
//! documented in `sv_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or
//! run, and these tests were written WITHOUT being run (the project compiles once per round). A
//! native speaker must read the tables in `sv_cases.rs`; a failure may be a wrong expectation as
//! well as a wrong rule, so read the word before fixing the code.
//!
//! Every rule family has a plant (`BURITI_PLANT_A41_SV=1..19`, see `plant_sv` in `sv.rs`) that at
//! least one test here catches; the tests named `a41_sv_plant_*` point at the case of each one.

use super::sv::{ascii_string_sv, from_ascii_sv, g2p, g2p_text, normalize, ph_sv, try_normalize};
use super::sv_cases::GROUPS;
use super::sv_lex::{lex_entries, lex_errors, lex_len};
use super::sv_numbers as num;
use super::sv_rules::word_phones;
use super::sv_symbols::{phonemes_sv, to_model_symbols_sv};
use super::{PauseKind, Phone, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the models' vocabulary (every symbol the front end may write, plus the
/// punctuation and the space).
const VOCAB: &str = ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{303}\u{2a3}\u{2a5}\u{2a6}\u{2a8}\u{1d5d}\u{ab67}AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz\u{251}\u{250}\u{252}\u{e6}\u{3b2}\u{254}\u{255}\u{e7}\u{256}\u{f0}\u{2a4}\u{259}\u{25a}\u{25b}\u{25c}\u{25f}\u{261}\u{265}\u{268}\u{26a}\u{29d}\u{26f}\u{270}\u{14b}\u{273}\u{272}\u{274}\u{f8}\u{278}\u{3b8}\u{153}\u{279}\u{27e}\u{27b}\u{281}\u{27d}\u{282}\u{283}\u{288}\u{2a7}\u{28a}\u{28b}\u{28c}\u{263}\u{264}\u{3c7}\u{294}\u{2c8}\u{2cc}\u{2d0}\u{2b0}\u{2b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{295}\u{127}\u{2e4}\u{291}\u{28f}\u{289}";

fn ph_of(word: &str) -> String {
    ascii_string_sv(&word_phones(word))
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn model(text: &str) -> String {
    phonemes_sv(text).unwrap_or_default()
}

fn in_vocab(s: &str) -> bool {
    s.chars().all(|c| VOCAB.contains(c))
}

fn is_vowel_phone(p: Phone) -> bool {
    [
        ph_sv::A,
        ph_sv::A_BACK,
        ph_sv::E,
        ph_sv::E_OPEN,
        ph_sv::AE,
        ph_sv::I,
        ph_sv::I_SHORT,
        ph_sv::O,
        ph_sv::O_OPEN,
        ph_sv::U,
        ph_sv::U_SHORT,
        ph_sv::U_CENTRAL,
        ph_sv::Y,
        ph_sv::Y_SHORT,
        ph_sv::OE_CLOSED,
        ph_sv::OE,
        ph_sv::SCHWA,
        ph_sv::A_REDUCED,
    ]
    .contains(&p)
}

fn check_group(name: &str) {
    let g = GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name));
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in g.1 {
        let got = ph_of(w);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", w, got, want));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), g.1.len(), fails.join("\n"));
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_sv_there_are_at_least_150_word_cases() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_sv_group_long_vowels() {
    check_group("long vowels in an open or single-consonant syllable");
}

#[test]
fn a41_sv_group_short_vowels() {
    check_group("short vowels before two consonants");
}

#[test]
fn a41_sv_group_soft_and_hard_k_g() {
    check_group("soft and hard k and g");
}

#[test]
fn a41_sv_group_sj_tj() {
    check_group("sj, tj and the sh sounds");
}

#[test]
fn a41_sv_group_retroflex() {
    check_group("retroflex sounds from r + consonant");
}

#[test]
fn a41_sv_group_silent_letters() {
    check_group("silent letters and ng, gn");
}

#[test]
fn a41_sv_group_stress() {
    check_group("stress: suffixes, prefixes, -tion");
}

#[test]
fn a41_sv_group_lexicon() {
    check_group("the exceptions lexicon");
}

#[test]
fn a41_sv_group_number_compounds() {
    check_group("number compounds");
}

#[test]
fn a41_sv_group_unstressed_vowels() {
    check_group("unstressed vowels");
}

#[test]
fn a41_sv_group_misc() {
    check_group("misc");
}

// ----------------------------------------------------------------------------------------------- lexicon

#[test]
fn a41_sv_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 100, "{} entries", lex_len());
}

#[test]
fn a41_sv_lexicon_entries_have_at_most_one_main_stress_and_it_is_before_a_vowel() {
    for (w, phones) in lex_entries() {
        let mains = phones.iter().filter(|p| **p == ph_sv::STRESS).count();
        assert!(mains <= 1, "{}: {} main stress marks", w, mains);
        for (i, p) in phones.iter().enumerate() {
            if *p == ph_sv::STRESS || *p == ph_sv::SECONDARY {
                let nx = phones.get(i + 1).copied();
                assert!(nx.map_or(false, is_vowel_phone), "{}: a stress mark that is not before a vowel", w);
            }
            // a length mark follows a vowel
            if *p == ph_sv::LONG {
                assert!(i > 0 && is_vowel_phone(phones[i - 1]), "{}: a length mark that is not after a vowel", w);
            }
        }
        for p in phones.iter() {
            assert!(in_vocab(p), "{}: {} is not in the vocabulary", w, p);
        }
    }
}

#[test]
fn a41_sv_lexicon_content_words_have_a_stress() {
    // every entry with a vowel, except the few function words, has exactly one main stress
    let unstressed = ["och", "att"];
    for (w, phones) in lex_entries() {
        let mains = phones.iter().filter(|p| **p == ph_sv::STRESS).count();
        let has_vowel = phones.iter().any(|p| is_vowel_phone(*p));
        if has_vowel && !unstressed.contains(&w.as_str()) {
            assert_eq!(mains, 1, "{}", w);
        }
    }
}

// ----------------------------------------------------------------------------------------------- the rules, one by one

#[test]
fn a41_sv_every_rule_word_has_exactly_one_main_stress() {
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let phones = word_phones(w);
            let mains = phones.iter().filter(|p| **p == ph_sv::STRESS).count();
            let secs = phones.iter().filter(|p| **p == ph_sv::SECONDARY).count();
            if *w == "och" || *w == "att" {
                assert_eq!(mains, 0, "{}", w);
            } else if secs == 0 {
                assert_eq!(mains, 1, "{}", w);
            } else {
                assert_eq!(mains, 1, "{} (compound)", w);
            }
        }
    }
}

#[test]
fn a41_sv_stress_mark_stands_right_before_a_vowel() {
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let phones = word_phones(w);
            for (i, p) in phones.iter().enumerate() {
                if *p == ph_sv::STRESS || *p == ph_sv::SECONDARY {
                    assert!(phones.get(i + 1).copied().map_or(false, is_vowel_phone), "{}: stress mark not before a vowel", w);
                }
            }
        }
    }
}

#[test]
fn a41_sv_length_mark_follows_only_a_stressed_vowel() {
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            let phones = word_phones(w);
            for (i, p) in phones.iter().enumerate() {
                if *p == ph_sv::LONG {
                    assert!(i >= 2 && (phones[i - 2] == ph_sv::STRESS || phones[i - 2] == ph_sv::SECONDARY), "{}: a long vowel that is not stressed", w);
                }
            }
        }
    }
}

#[test]
fn a41_sv_vowel_length_by_the_consonants_after_it() {
    // one consonant: long; two: short
    assert_eq!(ph_of("tak"), "t 'A: k");
    assert_eq!(ph_of("tack"), "t 'a k");
    assert_eq!(ph_of("mat"), "m 'A: t");
    assert_eq!(ph_of("matt"), "m 'a t");
    assert_eq!(ph_of("vis"), "v 'i: s");
    assert_eq!(ph_of("viss"), "v 'I s");
    assert_eq!(ph_of("sur"), "s '0: r");
    assert_eq!(ph_of("surr"), "s '0 r");
}

#[test]
fn a41_sv_onset_clusters_with_r_and_l_do_not_shorten_the_vowel() {
    assert_eq!(ph_of("zebra"), "s 'e: b r 6");
    assert_eq!(ph_of("idrott"), "'i: d r O t");
}

#[test]
fn a41_sv_the_nine_vowels_long_and_short() {
    assert_eq!(ph_of("ata"), "'A: t 6");
    assert_eq!(ph_of("atta"), "'a t 6");
    assert_eq!(ph_of("ete"), "'e: t @");
    assert_eq!(ph_of("ätt"), "'E t");
    assert_eq!(ph_of("ita"), "'i: t 6");
    assert_eq!(ph_of("itta"), "'I t 6");
    assert_eq!(ph_of("oma"), "'u: m 6");
    assert_eq!(ph_of("omma"), "'O m 6");
    assert_eq!(ph_of("uta"), "'0: t 6");
    assert_eq!(ph_of("yta"), "'y: t 6");
    assert_eq!(ph_of("ytta"), "'Y t 6");
    assert_eq!(ph_of("åta"), "'o: t 6");
    assert_eq!(ph_of("åtta"), "'O t 6");
    assert_eq!(ph_of("äta"), "'E: t 6");
    assert_eq!(ph_of("ötä"), "'2: t E");
    assert_eq!(ph_of("ötta"), "'9 t 6");
}

#[test]
fn a41_sv_vowels_before_r_are_open() {
    // short e and both ä and ö before r
    assert_eq!(ph_of("berg"), "b '& r j");
    assert_eq!(ph_of("här"), "h '&: r");
    assert_eq!(ph_of("gör"), "j '9: r");
    assert_eq!(ph_of("lek"), "l 'e: k");
}

#[test]
fn a41_sv_hard_g_between_vowels_and_soft_g_after_l_r() {
    assert_eq!(ph_of("dagen"), "d 'A: g E n");
    assert_eq!(ph_of("berget"), "b '& r j E t");
    assert_eq!(ph_of("helgen"), "h 'E l j E n");
}

#[test]
fn a41_sv_x_z_w_q_c_letters() {
    assert_eq!(ph_of("tax"), "t 'a k s");
    assert_eq!(ph_of("zon"), "s 'u: n");
    assert_eq!(ph_of("wiki"), "v 'i: k I");
    assert_eq!(ph_of("quiz"), "k v 'i: s");
    assert_eq!(ph_of("cell"), "s 'E l");
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_sv_cardinals() {
    let c = |n: u64| num::cardinal(n, false).unwrap_or_default();
    assert_eq!(c(0), "noll");
    assert_eq!(c(1), "ett");
    assert_eq!(c(2), "två");
    assert_eq!(c(10), "tio");
    assert_eq!(c(11), "elva");
    assert_eq!(c(12), "tolv");
    assert_eq!(c(13), "tretton");
    assert_eq!(c(19), "nitton");
    assert_eq!(c(20), "tjugo");
    assert_eq!(c(21), "tjugoett");
    assert_eq!(c(22), "tjugotvå");
    assert_eq!(c(30), "trettio");
    assert_eq!(c(40), "fyrtio");
    assert_eq!(c(80), "åttio");
    assert_eq!(c(99), "nittionio");
    assert_eq!(c(100), "hundra");
    assert_eq!(c(101), "hundraett");
    assert_eq!(c(110), "hundratio");
    assert_eq!(c(123), "hundratjugotre");
    assert_eq!(c(200), "tvåhundra");
    assert_eq!(c(999), "niohundranittionio");
    assert_eq!(c(1000), "tusen");
    assert_eq!(c(1001), "tusen ett");
    assert_eq!(c(1100), "tusen hundra");
    assert_eq!(c(2000), "tvåtusen");
    assert_eq!(c(2026), "tvåtusen tjugosex");
    assert_eq!(c(12345), "tolvtusen trehundrafyrtiofem");
    assert_eq!(c(100_000), "hundratusen");
    assert_eq!(c(999_999), "niohundranittioniotusen niohundranittionio");
    assert_eq!(c(1_000_000), "en miljon");
    assert_eq!(c(2_000_000), "två miljoner");
    assert_eq!(c(1_000_001), "en miljon ett");
    assert_eq!(c(1_000_000_000), "en miljard");
    assert_eq!(c(3_500_000_000), "tre miljarder femhundra miljoner");
    assert_eq!(c(1_000_000_000_000), "en biljon");
    assert!(num::cardinal(num::MAX_CARDINAL, false).is_some());
    assert!(num::cardinal(num::MAX_CARDINAL + 1, false).is_none());
}

#[test]
fn a41_sv_en_and_ett() {
    assert_eq!(num::cardinal(1, true).unwrap_or_default(), "en");
    assert_eq!(num::cardinal(1, false).unwrap_or_default(), "ett");
    assert_eq!(num::cardinal(21, true).unwrap_or_default(), "tjugoen");
    assert_eq!(num::cardinal(21, false).unwrap_or_default(), "tjugoett");
    assert_eq!(num::cardinal(101, true).unwrap_or_default(), "hundraen");
    assert_eq!(num::cardinal(1_000_001, true).unwrap_or_default(), "en miljon en");
    // before "tusen" the number is neuter
    assert_eq!(num::cardinal(21_000, true).unwrap_or_default(), "tjugoetttusen");
}

#[test]
fn a41_sv_years() {
    assert_eq!(num::year(1999).unwrap_or_default(), "nittonhundranittionio");
    assert_eq!(num::year(1100).unwrap_or_default(), "elvahundra");
    assert_eq!(num::year(1905).unwrap_or_default(), "nittonhundrafem");
    assert_eq!(num::year(1066).unwrap_or_default(), "tusen sextiosex");
    assert_eq!(num::year(2000).unwrap_or_default(), "tvåtusen");
    assert_eq!(num::year(2026).unwrap_or_default(), "tvåtusen tjugosex");
}

#[test]
fn a41_sv_ordinals() {
    let o = |n: u64| num::ordinal(n).unwrap_or_default();
    assert_eq!(o(1), "första");
    assert_eq!(o(2), "andra");
    assert_eq!(o(3), "tredje");
    assert_eq!(o(4), "fjärde");
    assert_eq!(o(5), "femte");
    assert_eq!(o(6), "sjätte");
    assert_eq!(o(7), "sjunde");
    assert_eq!(o(8), "åttonde");
    assert_eq!(o(9), "nionde");
    assert_eq!(o(10), "tionde");
    assert_eq!(o(11), "elfte");
    assert_eq!(o(12), "tolfte");
    assert_eq!(o(13), "trettonde");
    assert_eq!(o(19), "nittonde");
    assert_eq!(o(20), "tjugonde");
    assert_eq!(o(21), "tjugoförsta");
    assert_eq!(o(22), "tjugoandra");
    assert_eq!(o(30), "trettionde");
    assert_eq!(o(100), "hundrade");
    assert_eq!(o(101), "hundraförsta");
    assert_eq!(o(1000), "tusende");
    assert_eq!(o(2026), "tvåtusen tjugosjätte");
    assert_eq!(o(1_000_000), "en miljonte");
    assert_eq!(o(0), "nollte");
}

#[test]
fn a41_sv_digits_and_decimals() {
    assert_eq!(num::digits_words("070"), "noll sju noll");
    assert_eq!(num::digits_words("1"), "ett");
    assert_eq!(num::number_text("3", Some("14"), false, false), "tre komma ett fyra");
    assert_eq!(num::number_text("0", Some("5"), false, false), "noll komma fem");
    assert_eq!(num::number_text("007", None, false, false), "noll noll sju");
    assert_eq!(num::number_text("1234", None, false, true), "tolvhundratrettiofyra");
    assert_eq!(num::number_text("1234", None, false, false), "tusen tvåhundratrettiofyra");
    // more than 15 digits: one by one
    assert_eq!(num::number_text("1234567890123456", None, false, false).split(' ').count(), 16);
}

#[test]
fn a41_sv_times_and_dates() {
    assert_eq!(num::time_words(10, 30).unwrap_or_default(), "tio trettio");
    assert_eq!(num::time_words(10, 0).unwrap_or_default(), "tio");
    assert_eq!(num::time_words(10, 5).unwrap_or_default(), "tio noll fem");
    assert_eq!(num::time_words(0, 0).unwrap_or_default(), "noll");
    assert!(num::time_words(25, 0).is_none());
    assert!(num::time_words(10, 60).is_none());
    assert_eq!(num::date_words(31, 12, 2026, 4).unwrap_or_default(), "trettioförsta december tvåtusen tjugosex");
    assert_eq!(num::date_words(1, 5, 99, 2).unwrap_or_default(), "första maj nittonhundranittionio");
    assert_eq!(num::date_words(2, 3, 5, 2).unwrap_or_default(), "andra mars tvåtusen fem");
    assert!(num::date_words(32, 1, 2020, 4).is_none());
    assert!(num::date_words(1, 13, 2020, 4).is_none());
}

// ----------------------------------------------------------------------------------------------- normalisation

fn check_norm(cases: &[(&str, &str)]) {
    let mut fails: Vec<String> = Vec::new();
    for (input, want) in cases {
        let got = norm(input);
        if got != *want {
            fails.push(format!("{:?}: got {:?} want {:?}", input, got, want));
        }
    }
    assert!(fails.is_empty(), "{} wrong:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn a41_sv_norm_numbers() {
    check_norm(&[
        ("Jag har 3 äpplen.", "jag har tre äpplen."),
        ("1 bil", "en bil"),
        ("1 hus", "ett hus"),
        ("1 äpple", "ett äpple"),
        ("21 år", "tjugoett år"),
        ("21 bilar", "tjugoen bilar"),
        ("1", "ett"),
        ("0", "noll"),
        ("100", "hundra"),
        ("101", "hundraett"),
        ("1000", "tusen"),
        ("1999", "nittonhundranittionio"),
        ("2026", "tvåtusen tjugosex"),
        ("12 345", "tolvtusen trehundrafyrtiofem"),
        ("1 000 000", "en miljon"),
        ("3,14", "tre komma ett fyra"),
        ("0,5", "noll komma fem"),
        ("1.234", "tusen tvåhundratrettiofyra"),
        ("1234", "tolvhundratrettiofyra"),
        ("-5", "minus fem"),
        ("50%", "femtio procent"),
        ("5 %", "fem procent"),
        ("1%", "en procent"),
        ("10-20", "tio till tjugo"),
        ("1990-1995", "nittonhundranittio till nittonhundranittiofem"),
        ("007", "noll noll sju"),
    ]);
}

#[test]
fn a41_sv_norm_ordinals_and_dates() {
    check_norm(&[
        ("1:a", "första"),
        ("2:a", "andra"),
        ("3:e", "tredje"),
        ("4:e", "fjärde"),
        ("21:a", "tjugoförsta"),
        ("1 maj", "första maj"),
        ("5. maj", "femte maj"),
        ("31/12/2026", "trettioförsta december tvåtusen tjugosex"),
        ("2026-12-31", "trettioförsta december tvåtusen tjugosex"),
        ("1/5/99", "första maj nittonhundranittionio"),
        ("31.12.2026", "trettioförsta december tvåtusen tjugosex"),
        ("5 maj 2026", "femte maj tvåtusen tjugosex"),
    ]);
}

#[test]
fn a41_sv_norm_times() {
    check_norm(&[("kl. 10:30", "klockan tio trettio"), ("14:00", "fjorton"), ("10:05", "tio noll fem"), ("9:15", "nio femton"), ("kl 8.45", "klockan åtta fyrtiofem"), ("12:30:15", "tolv trettio och femton sekunder")]);
}

#[test]
fn a41_sv_norm_money_and_units() {
    check_norm(&[
        ("100 kr", "hundra kronor"),
        ("1 kr", "en krona"),
        ("12,50 kr", "tolv kronor femtio öre"),
        ("99,90 kr", "nittionio kronor nittio öre"),
        ("100,00 kr", "hundra kronor"),
        ("\u{20ac}5", "fem euro"),
        ("5 \u{20ac}", "fem euro"),
        ("5\u{20ac}", "fem euro"),
        ("$1", "en dollar"),
        ("5 kg", "fem kilogram"),
        ("1 kg", "ett kilogram"),
        ("1 m", "en meter"),
        ("3 h", "tre timmar"),
        ("1 h", "en timme"),
        ("20 \u{b0}C", "tjugo grader celsius"),
        ("20\u{b0}C", "tjugo grader celsius"),
        ("5 km/h", "fem kilometer i timmen"),
        ("10 st", "tio stycken"),
        ("1,5 kg", "ett komma fem kilogram"),
        ("5 m och m", "fem meter och m"),
    ]);
}

#[test]
fn a41_sv_norm_abbreviations_and_symbols() {
    check_norm(&[
        ("t.ex. hund", "till exempel hund"),
        ("osv.", "och så vidare."),
        ("bl.a. katter", "bland annat katter"),
        ("Hr Svensson", "herr svensson"),
        ("ca 5 meter", "cirka fem meter"),
        ("dvs. det", "det vill säga det"),
        ("Fru Berg", "fru berg"),
        ("& ", "och"),
        ("a & b", "a och b"),
        ("a+b", "a plus b"),
        ("2+2=4", "två plus två lika med fyra"),
        ("info\u{40}exemplo.invalid", "e-postadress"),
        ("www.exemplo.invalid", "länk"),
        ("https://exemplo.invalid/x", "länk"),
        ("070 123 45 67", "noll sju noll hundratjugotre fyrtiofem sextiosju"),
        ("+46701234567", "plus fyra sex sju noll ett två tre fyra fem sex sju"),
        ("5-årig", "fem årig"),
    ]);
}

#[test]
fn a41_sv_norm_text_and_pauses() {
    check_norm(&[
        ("Hej, världen!", "hej, världen!"),
        ("  spaced   text ", "spaced text"),
        ("\u{201c}citat\u{201d}", "citat"),
        ("Han sa (kanske) ja", "han sa, kanske, ja"),
        ("ett \u{2014} två", "ett \u{2014} två"),
        ("Vad?! Nej...", "vad?! nej."),
        ("ÅÄÖ", "åäö"),
        ("a\nb", "a b"),
        ("a\n\nb", "a\n\nb"),
        ("", ""),
        ("   ", ""),
        ("...", ""),
    ]);
}

#[test]
fn a41_sv_norm_combining_marks_are_composed() {
    // a + ring above, a + diaeresis, o + diaeresis written as separate code points
    assert_eq!(norm("a\u{30a}a\u{308}o\u{308}"), "åäö");
    assert_eq!(norm("A\u{30a}R"), "år");
}

#[test]
fn a41_sv_norm_is_idempotent() {
    let samples = [
        "Jag har 3 äpplen.",
        "kl. 10:30 den 31/12/2026",
        "12,50 kr och 5 kg, t.ex. osv.",
        "1 000 000 och 1.234 och 3,14",
        "(parentes) \u{2014} tankstreck",
        "a\n\nb",
        "070 123 45 67 +46701234567",
        "info\u{40}exemplo.invalid www.exemplo.invalid",
        "5 maj 2026 och 1:a, 3:e",
        "50% av 20 \u{b0}C",
        "1990-1995 och 10-20",
        "Hr Fru Dr Prof. m.m.",
    ];
    for s in samples {
        let once = norm(s);
        let twice = norm(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", s);
    }
}

#[test]
fn a41_sv_norm_output_has_only_letters_spaces_hyphens_and_pauses() {
    let samples = ["Jag har 3 äpplen, 12,50 kr och 5 kg.", "kl. 10:30 \u{20ac}5 $3 50%", "www.exemplo.invalid info\u{40}exemplo.invalid", "2+2=4 & x"];
    for s in samples {
        let n = norm(s);
        for c in n.chars() {
            let ok = c.is_ascii_lowercase() || "åäöéüè -,.;:?!\u{2014}\n".contains(c);
            assert!(ok, "unexpected {:?} in {:?}", c, n);
        }
    }
}

// ----------------------------------------------------------------------------------------------- g2p and symbols

#[test]
fn a41_sv_g2p_words_and_pauses() {
    let segs = g2p("Hej, hur mår du?");
    let kinds: Vec<String> = segs
        .iter()
        .map(|s| match s {
            Seg::Word { text, .. } => text.clone(),
            Seg::Pause(PauseKind::Comma) => ",".to_string(),
            Seg::Pause(PauseKind::Question) => "?".to_string(),
            Seg::Pause(_) => "other".to_string(),
        })
        .collect();
    assert_eq!(kinds, vec!["hej", ",", "hur", "mår", "du", "?"]);
}

#[test]
fn a41_sv_g2p_paragraph_and_dash() {
    let segs = g2p("hej\n\nhej \u{2014} hej");
    assert!(segs.iter().any(|s| matches!(s, Seg::Pause(PauseKind::Paragraph))));
    assert!(segs.iter().any(|s| matches!(s, Seg::Pause(PauseKind::Dash))));
}

#[test]
fn a41_sv_g2p_never_starts_with_a_pause() {
    for s in [",hej", "...hej", "\u{2014}hej", "?!hej"] {
        let segs = g2p(s);
        assert!(matches!(segs.first(), Some(Seg::Word { .. })), "{:?}", s);
    }
}

#[test]
fn a41_sv_model_symbols_for_sentences() {
    assert_eq!(model("Hej!"), "h\u{2c8}\u{25b}j!");
    assert_eq!(model("hus"), "h\u{2c8}\u{289}\u{2d0}s");
    assert_eq!(model("tack"), "t\u{2c8}ak");
    assert_eq!(model("Hej, hur mår du?"), "h\u{2c8}\u{25b}j, h\u{2c8}\u{289}\u{2d0}r m\u{2c8}o\u{2d0}r d\u{2c8}\u{289}\u{2d0}?");
    assert_eq!(model("Jag heter Anna."), "j\u{2c8}\u{251}\u{2d0} h\u{2c8}e\u{2d0}t\u{25b}r \u{2c8}an\u{250}.");
}

#[test]
fn a41_sv_model_symbols_use_the_u0261_g_and_the_sj_symbol() {
    let s = model("dag");
    assert!(s.contains('\u{261}'), "{}", s);
    assert!(!s.contains('g'), "{}", s);
    // the sj sound is the closest symbol of the model
    assert_eq!(model("sjö"), "\u{283}\u{2c8}\u{f8}\u{2d0}");
}

#[test]
fn a41_sv_spelled_words_and_single_letters() {
    // no vowel: spelled by the names of the letters
    assert_eq!(model("svt"), "\u{2c8}\u{25b}s v\u{2c8}e\u{2d0} t\u{2c8}e\u{2d0}");
    assert_eq!(model("e"), "\u{2c8}e\u{2d0}");
    assert_eq!(model("tv"), "t\u{2c8}e\u{2d0} v\u{2c8}e\u{2d0}");
}

#[test]
fn a41_sv_every_output_symbol_is_in_the_vocabulary() {
    let texts = [
        "Jag heter Anna och jag bor i Sverige.",
        "Vi ses kl. 10:30 den 31/12/2026, t.ex. på tisdag.",
        "Det kostar 12,50 kr och väger 5 kg.",
        "Kärlek, sjukhus, tjej, stjärna, skön, kyrka, hjärta, barn, gård, kort, först.",
        "Station, television, universitet, musik, bageri, energi, kemi.",
        "1999 2026 1 000 000 3,14 -5 50% 1:a 3:e 21:a",
        "Måndag, tisdag, onsdag, torsdag, fredag, lördag, söndag.",
        "januari februari mars april maj juni juli augusti september oktober november december",
        "info\u{40}exemplo.invalid www.exemplo.invalid SVT TV CV",
        "Ack Värmeland, du sköna, du härliga land!",
        "Zebra, xylofon, whisky, quiz, cykel, centrum, show, jobb, yoga.",
        "tjugoett hundratjugotre nittonhundranittionio",
        "café idé fiancé über naïve",
    ];
    for t in texts {
        let s = model(t);
        assert!(!s.is_empty(), "{}", t);
        for c in s.chars() {
            assert!(VOCAB.contains(c), "symbol {:?} (U+{:04X}) of {:?} is not in the vocabulary: {}", c, c as u32, t, s);
        }
    }
}

#[test]
fn a41_sv_every_ascii_phone_is_in_the_vocabulary() {
    for name in [
        "a", "A", "e", "E", "&", "i", "I", "o", "O", "u", "U", "0", "y", "Y", "2", "9", "@", "6", "p", "b", "t", "d", "k", "g", "f", "v", "s", "h", "j", "m", "n", "N", "l", "r", "C", "S", "Rt", "Rd", "Rn", "Rs", ":", "'", ",",
    ] {
        let p = from_ascii_sv(name);
        assert!(p.is_some(), "{} has no phone", name);
        assert!(in_vocab(p.unwrap_or("")), "{} is not in the vocabulary", name);
    }
    assert!(from_ascii_sv("zz").is_none());
}

// ----------------------------------------------------------------------------------------------- limits

#[test]
fn a41_sv_a_text_above_the_limit_is_refused_with_the_coded_error() {
    let big = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(phonemes_sv(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
    // exactly the limit is accepted
    assert!(try_normalize(&"a ".repeat(MAX_TEXT_CHARS / 2)).is_ok());
}

#[test]
fn a41_sv_nasty_inputs_never_panic() {
    let mut inputs: Vec<String> = vec![
        "".to_string(),
        " ".to_string(),
        "\n".to_string(),
        "\u{0}".to_string(),
        "....".to_string(),
        "\u{2014}".to_string(),
        "-".to_string(),
        "--".to_string(),
        "-5".to_string(),
        "- 5".to_string(),
        "5-".to_string(),
        "%".to_string(),
        "$".to_string(),
        "\u{20ac}".to_string(),
        "\u{20ac}\u{20ac}5".to_string(),
        "1,".to_string(),
        ",1".to_string(),
        "1.,2".to_string(),
        "1..2".to_string(),
        "1,2,3".to_string(),
        "1.2.3.4.5".to_string(),
        "::".to_string(),
        "10:".to_string(),
        ":30".to_string(),
        "99:99".to_string(),
        "1:".to_string(),
        "0:a".to_string(),
        "//".to_string(),
        "1//2".to_string(),
        "31/02/2020".to_string(),
        "0/0/0".to_string(),
        "99999999999999999999".to_string(),
        "1 000 000 000 000 000 000 000".to_string(),
        "+".to_string(),
        "+++".to_string(),
        "+46".to_string(),
        "\u{65e5}\u{672c}\u{8a9e}".to_string(),
        "\u{1f600}".to_string(),
        "\u{ff}\u{200d}\u{fe0f}".to_string(),
        "\u{300}\u{301}\u{302}".to_string(),
        "a\u{301}\u{301}\u{301}".to_string(),
        "\u{1c5}".to_string(),
        "tion".to_string(),
        "sion".to_string(),
        "ssion".to_string(),
        "ig".to_string(),
        "sch".to_string(),
        "stj".to_string(),
        "hj".to_string(),
        "ck".to_string(),
        "rl".to_string(),
        "rrr".to_string(),
        "tvåhundratvåhundratvåhundra".to_string(),
        "ettett".to_string(),
        "en".to_string(),
        "a-".to_string(),
        "-a".to_string(),
        "a--b".to_string(),
        "x-y-z".to_string(),
    ];
    inputs.push("9".repeat(5000));
    inputs.push("1.".repeat(2000));
    inputs.push("\u{e4}".repeat(5000));
    inputs.push("a-".repeat(3000));
    inputs.push(" ".repeat(10_000));
    inputs.push("\n".repeat(2000));
    inputs.push("\u{2014}".repeat(500));
    inputs.push("\u{301}".repeat(1000));
    inputs.push("tjugo".repeat(100));
    inputs.push("1 ".repeat(3000));
    inputs.push("123 ".repeat(3000));
    for s in &inputs {
        let n = normalize(s);
        let _ = g2p(s);
        let _ = phonemes_sv(s);
        // and the normaliser still is idempotent on them
        assert_eq!(normalize(&n), n, "not idempotent for an input of {} chars", s.chars().count());
    }
}

#[test]
fn a41_sv_a_very_long_word_is_spelled_not_read() {
    let w = "a".repeat(500);
    assert!(word_phones(&w).is_empty());
    let segs = g2p(&w);
    assert_eq!(segs.len(), 500);
}

#[test]
fn a41_sv_word_phones_of_empty_and_odd_words_are_empty() {
    assert!(word_phones("").is_empty());
    assert!(word_phones("123").is_empty());
    assert!(word_phones("svt").is_empty());
    assert!(word_phones("\u{4e2d}").is_empty());
}

#[test]
fn a41_sv_is_fast_on_a_big_text() {
    // O(n): a 150 000 character text must not take long (a quadratic step would take minutes)
    let text = "Jag heter Anna och jag bor i Sverige, kl. 10:30 den 31/12/2026. ".repeat(2300);
    let t = std::time::Instant::now();
    let segs = g2p(&text);
    assert!(!segs.is_empty());
    assert!(t.elapsed().as_secs() < 30, "took {:?}", t.elapsed());
}

// ----------------------------------------------------------------------------------------------- plants: a case aimed at each
// BURITI_PLANT_A41_SV=n breaks one rule; the case named here must then fail.

#[test]
fn a41_sv_plant_1_soft_k_before_a_front_vowel() {
    assert_eq!(ph_of("kär"), "C '&: r");
    assert_eq!(ph_of("kök"), "C '2: k");
}

#[test]
fn a41_sv_plant_2_soft_g_before_a_front_vowel() {
    assert_eq!(ph_of("göra"), "j '9: r 6");
    assert_eq!(ph_of("gift"), "j 'I f t");
}

#[test]
fn a41_sv_plant_3_sj_is_one_sound() {
    assert_eq!(ph_of("sjuk"), "S '0: k");
}

#[test]
fn a41_sv_plant_4_tj_is_one_sound() {
    assert_eq!(ph_of("tjej"), "C 'E j");
}

#[test]
fn a41_sv_plant_5_one_consonant_makes_the_vowel_long() {
    assert_eq!(ph_of("hus"), "h '0: s");
    assert_eq!(ph_of("bil"), "b 'i: l");
}

#[test]
fn a41_sv_plant_6_rt_is_retroflex() {
    assert_eq!(ph_of("kort"), "k 'O Rt");
}

#[test]
fn a41_sv_plant_7_the_g_of_ig_is_silent() {
    assert_eq!(ph_of("ledig"), "l 'e: d I");
    assert_eq!(ph_of("ledigt"), "l 'e: d I t");
}

#[test]
fn a41_sv_plant_8_be_is_an_unstressed_prefix() {
    assert_eq!(ph_of("betala"), "b E t 'A: l 6");
}

#[test]
fn a41_sv_plant_9_tion_has_the_stress_and_the_sh_sound() {
    assert_eq!(ph_of("station"), "s t a S 'u: n");
}

#[test]
fn a41_sv_plant_10_en_and_ett() {
    assert_eq!(num::cardinal(1, true).unwrap_or_default(), "en");
    assert_eq!(num::cardinal(1, false).unwrap_or_default(), "ett");
}

#[test]
fn a41_sv_plant_11_andra() {
    assert_eq!(num::ordinal(2).unwrap_or_default(), "andra");
}

#[test]
fn a41_sv_plant_12_years_in_hundreds() {
    assert_eq!(norm("1999"), "nittonhundranittionio");
}

#[test]
fn a41_sv_plant_13_unstressed_a_in_an_open_syllable() {
    assert_eq!(ph_of("mamma"), "m 'a m 6");
}

#[test]
fn a41_sv_plant_14_hj_is_j() {
    assert_eq!(ph_of("hjul"), "j '0: l");
}

#[test]
fn a41_sv_plant_15_ng_is_one_sound() {
    assert_eq!(ph_of("ring"), "r 'I N");
}

#[test]
fn a41_sv_plant_16_double_n_counts_for_two() {
    assert_eq!(ph_of("kvinna"), "k v 'I n 6");
}

#[test]
fn a41_sv_plant_17_decimal_comma_is_komma() {
    assert_eq!(norm("3,14"), "tre komma ett fyra");
}

#[test]
fn a41_sv_plant_18_eri_is_stressed() {
    assert_eq!(ph_of("bageri"), "b a g E r 'i:");
}

#[test]
fn a41_sv_plant_19_stop_plus_r_is_an_onset() {
    assert_eq!(ph_of("zebra"), "s 'e: b r 6");
}

#[test]
fn a41_sv_model_symbols_of_pauses() {
    let segs = g2p("hus, hus. hus? hus! hus \u{2014} hus\n\nhus");
    let s = to_model_symbols_sv(&segs);
    let w = "h\u{2c8}\u{289}\u{2d0}s";
    assert_eq!(s, format!("{w}, {w}. {w}? {w}! {w}\u{2014} {w}. {w}"));
}
