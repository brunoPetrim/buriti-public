//! Tests of the Danish front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Danish and of the rules
//! documented in `da_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or
//! run, and these tests were written WITHOUT being run (the project compiles once per round). A
//! native speaker must read the tables in `da_cases.rs`; a failure may be a wrong expectation as well
//! as a wrong rule, so read the word before fixing the code.
//!
//! Every rule family has a plant (`BURITI_PLANT_A41_DA=<n>`, read by `super::da::plant`) that at least
//! one test here catches:
//!   1 the soft d after a vowel (mad)            2 the silent d after n (hund)
//!   3 the vowel r (her, bord)                    4 the length of a stressed vowel (bil)
//!   5 v after a vowel (lov)                      6 g after a vowel (bog)
//!   7 units before tens (enogtyve)               8 the "og" of 1001
//!   9 the ordinal of a date (1. maj)             10 the unstressed prefix be- (bestille)
//!   11 the stressed ending -tion (station)

use super::da::{ascii_name_da, ascii_string_da, from_ascii_da, g2p, g2p_text, normalize, phones_from_codes, try_normalize};
use super::da_cases::GROUPS;
use super::da_lex::{fix_stress, lex_duplicates, lex_entries, lex_errors, lex_len, lookup};
use super::da_numbers as num;
use super::da_rules::{letter_pieces, rule_codes, word_codes, word_phones};
use super::da_symbols::{phonemes_da, to_model_symbols_da};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the model's vocabulary (embedded from the vocabulary file of the round).
const VOCAB: &str = ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{2a3}\u{2a5}\u{2a6}\u{2a8}\u{1d5d}\u{ab67}AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz\u{251}\u{250}\u{252}\u{e6}\u{3b2}\u{254}\u{255}\u{e7}\u{256}\u{f0}\u{2a4}\u{259}\u{25a}\u{25b}\u{25c}\u{25f}\u{261}\u{265}\u{268}\u{26a}\u{29d}\u{26f}\u{270}\u{14b}\u{273}\u{272}\u{274}\u{f8}\u{278}\u{3b8}\u{153}\u{279}\u{27e}\u{27b}\u{281}\u{27d}\u{282}\u{283}\u{288}\u{2a7}\u{28a}\u{28b}\u{28c}\u{263}\u{264}\u{3c7}\u{28e}\u{292}\u{294}\u{2c8}\u{2cc}\u{2d0}\u{2b0}\u{2b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{295}\u{127}\u{2e4}\u{291}\u{28f}\u{289}";

/// The symbols that are vowels of the model string (a stress mark stands right before one).
const VOWEL_SYMBOLS: &str = "aeiouy\u{251}\u{25b}\u{254}\u{f8}\u{153}\u{259}\u{250}\u{26a}\u{28a}";

fn codes_of(word: &str) -> String {
    ascii_string_da(&word_phones(word))
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn run_cases(name: &str, cases: &[(&str, &str)]) {
    let rules_only = name.starts_with("rules:");
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in cases {
        let got = if rules_only { rule_codes(w) } else { codes_of(w) };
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
fn a41_g2p_da_there_are_at_least_120_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 120, "only {} word cases", total);
}

#[test]
fn a41_g2p_da_group_long_and_short_vowels() {
    check_group("rules: long and short vowels");
}

#[test]
fn a41_g2p_da_group_soft_d() {
    check_group("rules: the soft d and the silent d");
}

#[test]
fn a41_g2p_da_group_vowel_r() {
    check_group("rules: the vowel r");
}

#[test]
fn a41_g2p_da_group_g_v_j() {
    check_group("rules: g, v and j after a vowel");
}

#[test]
fn a41_g2p_da_group_sj_tj_ch() {
    check_group("rules: sj, tj, ch, hj, hv, ph, qu");
}

#[test]
fn a41_g2p_da_group_prefixes_and_endings() {
    check_group("rules: prefixes and stressed endings");
}

#[test]
fn a41_g2p_da_group_lexicon() {
    check_group("lexicon: function words and frequent words");
}

#[test]
fn a41_g2p_da_group_inflection_and_compounds() {
    check_group("inflection, compounds and the stress of a compound");
}

// ----------------------------------------------------------------------------------------------- phone mapping

#[test]
fn a41_g2p_da_the_ascii_codes_round_trip() {
    for code in ["a", "A", "e", "E", "i", "o", "O", "u", "y", "2", "9", "@", "6", "I", "U", "p", "b", "t", "d", "k", "g", "f", "v", "s", "S", "C", "F", "h", "m", "n", "N", "l", "R", "j", "w", "z", "D", "?", ":", "'", ","] {
        let p = from_ascii_da(code).unwrap_or_else(|| panic!("no phone for {}", code));
        assert_eq!(ascii_name_da(p), code);
        assert!(all_in_vocab(p).is_none(), "{} is not in the vocabulary", code);
    }
    assert_eq!(from_ascii_da("x"), None);
    assert_eq!(ascii_name_da("q"), "#");
}

#[test]
fn a41_g2p_da_the_g_is_the_vocabulary_g() {
    let p = phones_from_codes("g");
    assert_eq!(p, vec!["\u{261}"]);
    assert_ne!(p[0], "g");
}

#[test]
fn a41_g2p_da_key_symbols_are_the_expected_characters() {
    assert_eq!(phones_from_codes("D"), vec!["\u{f0}"]);
    assert_eq!(phones_from_codes("6"), vec!["\u{250}"]);
    assert_eq!(phones_from_codes("R"), vec!["\u{281}"]);
    assert_eq!(phones_from_codes("@"), vec!["\u{259}"]);
    assert_eq!(phones_from_codes("S"), vec!["\u{255}"]);
    assert_eq!(phones_from_codes("C"), vec!["\u{2a8}"]);
    assert_eq!(phones_from_codes("N"), vec!["\u{14b}"]);
    assert_eq!(phones_from_codes("?"), vec!["\u{294}"]);
    assert_eq!(phones_from_codes("A"), vec!["\u{251}"]);
    assert_eq!(phones_from_codes("2"), vec!["\u{f8}"]);
    assert_eq!(phones_from_codes("9"), vec!["\u{153}"]);
    assert_eq!(phones_from_codes("'"), vec!["\u{2c8}"]);
    assert_eq!(phones_from_codes(","), vec!["\u{2cc}"]);
    assert_eq!(phones_from_codes(":"), vec!["\u{2d0}"]);
    assert_eq!(phones_from_codes("zz?"), vec!["z", "z", "\u{294}"]);
    assert!(phones_from_codes("#\u{e6}").is_empty());
}

// ----------------------------------------------------------------------------------------------- lexicon

#[test]
fn a41_g2p_da_the_lexicon_file_is_well_formed() {
    assert!(lex_errors().is_empty(), "malformed lines: {:?}", lex_errors());
    assert!(lex_len() >= 2500, "only {} entries", lex_len());
}

#[test]
fn a41_g2p_da_the_lexicon_has_few_duplicates() {
    // the FIRST entry of a word wins; a handful of repeats is harmless, hundreds mean a slip
    assert!(lex_duplicates().len() < 400, "{} repeated words", lex_duplicates().len());
}

#[test]
fn a41_g2p_da_every_lexicon_entry_is_a_lowercase_word_with_vowels_marked_right() {
    let mut bad: Vec<String> = Vec::new();
    for (w, spec) in lex_entries() {
        let letters_ok = w.chars().all(|c| c.is_ascii_lowercase() || matches!(c, '\u{e6}' | '\u{f8}' | '\u{e5}' | '-'));
        if !letters_ok {
            bad.push(format!("word {}", w));
        }
        let phones = phones_from_codes(spec);
        if phones.is_empty() || phones.len() != spec.chars().count() {
            bad.push(format!("codes {} {}", w, spec));
        }
        let chars: Vec<char> = spec.chars().collect();
        for (i, c) in chars.iter().enumerate() {
            if *c == '\'' || *c == ',' {
                let next = chars.get(i + 1).copied().unwrap_or('#');
                if !"aAeEioOuy29@6IU".contains(next) {
                    bad.push(format!("stress mark before a consonant {} {}", w, spec));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} bad entries, first: {:?}", bad.len(), bad.iter().take(10).collect::<Vec<_>>());
}

#[test]
fn a41_g2p_da_fix_stress_moves_a_mark_to_the_vowel() {
    assert_eq!(fix_stress("b'RO:?6"), "bR'O:?6");
    assert_eq!(fix_stress("'a"), "'a");
    assert_eq!(fix_stress("ab'"), "ab");
    assert_eq!(fix_stress("s,tR'a"), "stR,a");
    assert_eq!(fix_stress("tR'E:?"), "tR'E:?");
}

#[test]
fn a41_g2p_da_lookup_gives_the_entry() {
    assert_eq!(lookup("hej"), Some("h'aI"));
    assert_eq!(lookup("zzzzqq"), None);
}

#[test]
fn a41_g2p_da_numbers_to_ninety_nine_are_in_the_lexicon() {
    // the number words of the normaliser must not depend on the rules
    for n in 20..100u64 {
        let w = num::cardinal(n).unwrap_or_default();
        assert!(lookup(&w).is_some(), "{} ({}) is not in the lexicon", w, n);
    }
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_g2p_da_cardinals() {
    let cases: &[(u64, &str)] = &[
        (0, "nul"),
        (1, "en"),
        (2, "to"),
        (7, "syv"),
        (11, "elleve"),
        (12, "tolv"),
        (13, "tretten"),
        (19, "nitten"),
        (20, "tyve"),
        (21, "enogtyve"),
        (22, "toogtyve"),
        (30, "tredive"),
        (40, "fyrre"),
        (50, "halvtreds"),
        (51, "enoghalvtreds"),
        (60, "treds"),
        (70, "halvfjerds"),
        (80, "firs"),
        (90, "halvfems"),
        (99, "nioghalvfems"),
        (100, "hundrede"),
        (101, "hundrede og en"),
        (111, "hundrede og elleve"),
        (200, "to hundrede"),
        (250, "to hundrede og halvtreds"),
        (999, "ni hundrede og nioghalvfems"),
        (1000, "tusind"),
        (1001, "et tusind og en"),
        (1234, "et tusind to hundrede og fireogtredive"),
        (2000, "to tusind"),
        (2026, "to tusind og seksogtyve"),
        (10000, "ti tusind"),
        (100000, "hundrede tusind"),
        (101000, "hundrede og et tusind"),
        (1_000_000, "en million"),
        (1_000_001, "en million og en"),
        (2_000_000, "to millioner"),
        (3_500_000, "tre millioner fem hundrede tusind"),
        (1_000_000_000, "en milliard"),
        (5_000_000_000, "fem milliarder"),
        (1_000_000_000_000, "en billion"),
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
fn a41_g2p_da_cardinal_limits() {
    assert!(num::cardinal(num::MAX_CARDINAL).is_some());
    assert!(num::cardinal(num::MAX_CARDINAL + 1).is_none());
    assert!(num::cardinal(u64::MAX).is_none());
}

#[test]
fn a41_g2p_da_the_neuter_one() {
    assert_eq!(num::cardinal_neuter(1).unwrap_or_default(), "et");
    assert_eq!(num::cardinal_neuter(21).unwrap_or_default(), "enogtyve");
    assert_eq!(num::cardinal_neuter(101).unwrap_or_default(), "hundrede og et");
    assert_eq!(num::cardinal_neuter(2).unwrap_or_default(), "to");
    assert_eq!(num::with_gender("tre", true), "tre");
}

#[test]
fn a41_g2p_da_ordinals() {
    let cases: &[(u64, &str)] = &[
        (1, "f\u{f8}rste"),
        (2, "anden"),
        (3, "tredje"),
        (4, "fjerde"),
        (5, "femte"),
        (6, "sjette"),
        (7, "syvende"),
        (11, "ellevte"),
        (12, "tolvte"),
        (19, "nittende"),
        (20, "tyvende"),
        (21, "enogtyvende"),
        (30, "tredivte"),
        (31, "enogtredivte"),
        (40, "fyrretyvende"),
        (50, "halvtredsindstyvende"),
        (100, "hundrede"),
        (101, "hundrede og f\u{f8}rste"),
        (125, "hundrede og femogtyvende"),
        (1000, "tusinde"),
        (2000, "to tusinde"),
        (1_000_000, "en millionte"),
    ];
    let mut fails: Vec<String> = Vec::new();
    for (n, want) in cases {
        let got = num::ordinal(*n).unwrap_or_default();
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", n, got, want));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
    assert!(num::ordinal(num::MAX_CARDINAL + 1).is_none());
}

#[test]
fn a41_g2p_da_numbers_written_with_digits() {
    assert_eq!(num::number_words("3,14").unwrap_or_default(), "tre komma en fire");
    assert_eq!(num::number_words("3.14").unwrap_or_default(), "tre komma en fire");
    assert_eq!(num::number_words("1.234").unwrap_or_default(), "et tusind to hundrede og fireogtredive");
    assert_eq!(num::number_words("1.234,5").unwrap_or_default(), "et tusind to hundrede og fireogtredive komma fem");
    assert_eq!(num::number_words("0,05").unwrap_or_default(), "nul komma nul fem");
    assert_eq!(num::number_words("007").unwrap_or_default(), "nul nul syv");
    assert_eq!(num::number_words("12.50").unwrap_or_default(), "tolv komma fem nul");
    assert_eq!(num::number_words("1.000.000").unwrap_or_default(), "en million");
    assert!(num::number_words("").is_none());
    assert!(num::number_words("1,").is_none());
    assert!(num::number_words("1234567890123456789012").is_none());
}

#[test]
fn a41_g2p_da_whole_value() {
    assert_eq!(num::whole_value("1.500"), Some(1500));
    assert_eq!(num::whole_value("7"), Some(7));
    assert_eq!(num::whole_value("3,5"), None);
}

#[test]
fn a41_g2p_da_digits_one_by_one() {
    assert_eq!(num::digits_words("2046"), "to nul fire seks");
    assert_eq!(num::digits_words("a1b"), "en");
}

#[test]
fn a41_g2p_da_currency() {
    let kr = ("krone", "kroner", "\u{f8}re", "\u{f8}re", false);
    assert_eq!(num::currency_words("12,50", kr).unwrap_or_default(), "tolv kroner og halvtreds \u{f8}re");
    assert_eq!(num::currency_words("1", kr).unwrap_or_default(), "en krone");
    assert_eq!(num::currency_words("0,50", kr).unwrap_or_default(), "halvtreds \u{f8}re");
    assert_eq!(num::currency_words("0,01", kr).unwrap_or_default(), "en \u{f8}re");
    assert_eq!(num::currency_words("100", kr).unwrap_or_default(), "hundrede kroner");
    let pund = ("pund", "pund", "penny", "pence", true);
    assert_eq!(num::currency_words("1", pund).unwrap_or_default(), "et pund");
    assert!(num::currency_words("abc", kr).is_none());
}

#[test]
fn a41_g2p_da_times() {
    assert_eq!(num::time_words(10, 30).unwrap_or_default(), "ti tredive");
    assert_eq!(num::time_words(14, 0).unwrap_or_default(), "fjorten");
    assert_eq!(num::time_words(1, 5).unwrap_or_default(), "et nul fem");
    assert_eq!(num::time_words(9, 5).unwrap_or_default(), "ni nul fem");
    assert!(num::time_words(25, 0).is_none());
    assert!(num::time_words(10, 60).is_none());
}

#[test]
fn a41_g2p_da_years_and_dates() {
    assert_eq!(num::year_words(1999).unwrap_or_default(), "nitten hundrede og nioghalvfems");
    assert_eq!(num::year_words(1900).unwrap_or_default(), "nitten hundrede");
    assert_eq!(num::year_words(1100).unwrap_or_default(), "elleve hundrede");
    assert_eq!(num::year_words(2026).unwrap_or_default(), "to tusind og seksogtyve");
    assert_eq!(num::date_words(31, 12, 2026).unwrap_or_default(), "enogtredivte december to tusind og seksogtyve");
    assert_eq!(num::date_words(1, 5, 1999).unwrap_or_default(), "f\u{f8}rste maj nitten hundrede og nioghalvfems");
    assert_eq!(num::date_words(1, 1, 99).unwrap_or_default(), "f\u{f8}rste januar nitten hundrede og nioghalvfems");
    assert_eq!(num::date_words(1, 1, 5).unwrap_or_default(), "f\u{f8}rste januar to tusind og fem");
    assert!(num::date_words(32, 1, 2000).is_none());
    assert!(num::date_words(1, 13, 2000).is_none());
    assert_eq!(num::day_month_words(24, 12).unwrap_or_default(), "fireogtyvende december");
    assert_eq!(num::month_name(3), Some("marts"));
    assert_eq!(num::month_number("juli"), Some(7));
    assert_eq!(num::month_number("xyz"), None);
}

// ----------------------------------------------------------------------------------------------- normalisation

#[test]
fn a41_g2p_da_normalize_simple_sentences() {
    assert_eq!(norm("Jeg har 3 b\u{f8}ger."), "jeg har tre b\u{f8}ger.");
    assert_eq!(norm("Hej, verden!"), "hej, verden!");
    assert_eq!(norm("  Hvad   hedder du?  "), "hvad hedder du?");
    assert_eq!(norm(""), "");
    assert_eq!(norm("..."), "");
}

#[test]
fn a41_g2p_da_normalize_money() {
    assert_eq!(norm("Det koster 12,50 kr."), "det koster tolv kroner og halvtreds \u{f8}re.");
    assert_eq!(norm("100,-"), "hundrede kroner");
    assert_eq!(norm("kr. 25"), "femogtyve kroner");
    assert_eq!(norm("1 kr"), "en krone");
    assert_eq!(norm("5 euro"), "fem euro");
    assert_eq!(norm("\u{20ac}12,50"), "tolv euro og halvtreds cent");
    assert_eq!(norm("3\u{20ac}"), "tre euro");
    assert_eq!(norm("$1"), "en dollar");
}

#[test]
fn a41_g2p_da_normalize_times_and_dates() {
    assert_eq!(norm("kl. 10.30"), "klokken ti tredive");
    assert_eq!(norm("10:30"), "ti tredive");
    assert_eq!(norm("kl. 14:00"), "klokken fjorten");
    assert_eq!(norm("31/12/2026"), "enogtredivte december to tusind og seksogtyve");
    assert_eq!(norm("24.12.2025"), "fireogtyvende december to tusind og femogtyve");
    assert_eq!(norm("2026-12-31"), "enogtredivte december to tusind og seksogtyve");
    assert_eq!(norm("24/12"), "fireogtyvende december");
    assert_eq!(norm("den 1. maj"), "den f\u{f8}rste maj");
    assert_eq!(norm("3. gang"), "tredje gang");
    assert_eq!(norm("Det var i 1999."), "det var i nitten hundrede og nioghalvfems.");
    assert_eq!(norm("Det var i 2026."), "det var i to tusind og seksogtyve.");
}

#[test]
fn a41_g2p_da_the_dot_after_a_number_is_a_sentence_end_when_no_month_follows() {
    assert_eq!(norm("Jeg er 5. Du er 6."), "jeg er fem. du er seks.");
}

#[test]
fn a41_g2p_da_normalize_units_and_percent() {
    assert_eq!(norm("5 kg"), "fem kilo");
    assert_eq!(norm("1 kg"), "et kilo");
    assert_eq!(norm("3,5 kg"), "tre komma fem kilo");
    assert_eq!(norm("3 h"), "tre timer");
    assert_eq!(norm("1 h"), "en time");
    assert_eq!(norm("10 km"), "ti kilometer");
    assert_eq!(norm("25 \u{b0}C"), "femogtyve grader celsius");
    assert_eq!(norm("5%"), "fem procent");
    assert_eq!(norm("5 %"), "fem procent");
    assert_eq!(norm("12,5%"), "tolv komma fem procent");
    assert_eq!(norm("m"), "m");
    assert_eq!(norm("20\u{b0}"), "tyve grader");
}

#[test]
fn a41_g2p_da_normalize_abbreviations() {
    assert_eq!(norm("f.eks. en bil"), "for eksempel en bil");
    assert_eq!(norm("osv."), "og s\u{e5} videre.");
    assert_eq!(norm("bl.a. dette"), "blandt andet dette");
    assert_eq!(norm("dvs. at"), "det vil sige at");
    assert_eq!(norm("dr. Hansen"), "doktor hansen");
    assert_eq!(norm("hr. Jensen og fru Nielsen"), "herr jensen og fru nielsen");
    assert_eq!(norm("pga. regn"), "p\u{e5} grund af regn");
    assert_eq!(norm("m.fl."), "med flere.");
    assert_eq!(norm("ca. 5"), "cirka fem");
    assert_eq!(norm("nr. 7"), "nummer syv");
}

#[test]
fn a41_g2p_da_normalize_symbols_and_addresses() {
    assert_eq!(norm("A&B"), "a og b");
    assert_eq!(norm("1+1=2"), "en plus en lig med to");
    assert_eq!(norm("www.eksempel.dk"), "dobbelt-ve dobbelt-ve dobbelt-ve punktum eksempel punktum dk");
    assert_eq!(norm("navn\u{40}eksempel.dk"), "navn snabel-a eksempel punktum dk");
    assert_eq!(norm("#sommer"), "havel\u{e5}ge sommer");
    assert_eq!(norm("a/b"), "a skr\u{e5}streg b");
}

#[test]
fn a41_g2p_da_normalize_phone_numbers_and_ranges_and_negatives() {
    assert_eq!(norm("+45"), "plus femogfyrre");
    assert_eq!(norm("12345678"), "en to tre fire fem seks syv otte");
    assert_eq!(norm("10-20"), "ti til tyve");
    assert_eq!(norm("-5"), "minus fem");
    assert_eq!(norm("007"), "nul nul syv");
}

#[test]
fn a41_g2p_da_normalize_folds_foreign_letters() {
    assert_eq!(norm("Caf\u{e9}"), "cafe");
    assert_eq!(norm("M\u{fc}ller"), "myller");
    assert_eq!(norm("Stra\u{df}e"), "strasse");
    assert_eq!(norm("A\u{30a}rhus"), "\u{e5}rhus");
    assert_eq!(norm("\u{c6}BLE"), "\u{e6}ble");
    assert_eq!(norm("\u{d8}L"), "\u{f8}l");
    assert_eq!(norm("\u{c5}"), "\u{e5}");
}

#[test]
fn a41_g2p_da_normalize_quotes_brackets_and_dashes() {
    assert_eq!(norm("\"Hej\" sagde han."), "hej sagde han.");
    assert_eq!(norm("Lars's bil"), "larss bil");
    assert_eq!(norm("En bil (r\u{f8}d) k\u{f8}rer."), "en bil, r\u{f8}d, k\u{f8}rer.");
    assert_eq!(norm("Ja \u{2014} nej"), "ja \u{2014} nej");
}

#[test]
fn a41_g2p_da_normalize_is_idempotent() {
    let inputs = [
        "Det koster 12,50 kr. i dag, kl. 10.30!",
        "Den 1. maj 2026 klokken 10:30 m\u{f8}dtes vi p\u{e5} www.eksempel.dk.",
        "f.eks. 5 kg, 3 h, 25 \u{b0}C og 5% osv.",
        "+45 12 34 56 78 eller 12345678",
        "-5 og 10-20 og 3,14 og 1.234.567",
        "A&B + C = D \u{40} # _ \u{a7}",
        "\u{c5}rhus, K\u{f8}benhavn og Aalborg.",
        "100,- kr. \u{20ac}3 $4 \u{a3}5",
        "Hej\n\nverden\n\n\ndet er mig.",
        "dr. Hansen siger: ja \u{2014} nej; m\u{e5}ske?",
        "",
        "   ",
        "...!!!???",
    ];
    for t in inputs {
        let once = norm(t);
        let twice = norm(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", t);
    }
}

#[test]
fn a41_g2p_da_normalize_output_alphabet() {
    let inputs = ["Hej 12,5 kr. \u{e6}\u{f8}\u{e5} #1 \u{40}x www.a.dk \u{4e2d}\u{6587} \u{1f600}", "Test 3\u{b0}C 5\u{b2}"];
    for t in inputs {
        let n = norm(t);
        for c in n.chars() {
            let ok = c.is_ascii_lowercase() || matches!(c, '\u{e6}' | '\u{f8}' | '\u{e5}' | ' ' | '-' | ',' | ';' | ':' | '.' | '?' | '!' | '\n' | '\u{2014}');
            assert!(ok, "unexpected {:?} in {:?}", c, n);
        }
    }
}

// ----------------------------------------------------------------------------------------------- limits

#[test]
fn a41_g2p_da_a_text_that_is_too_long_is_refused() {
    let t = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&t), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&t).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&t), "");
    assert!(g2p(&t).is_empty());
    assert_eq!(phonemes_da(&t).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    let ok = "a".repeat(MAX_TEXT_CHARS);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a41_g2p_da_nasty_inputs_do_not_panic() {
    let mut nasty: Vec<String> = vec![
        "".to_string(),
        " ".to_string(),
        "\0".to_string(),
        "\u{feff}".to_string(),
        "???".to_string(),
        "---".to_string(),
        "-".to_string(),
        "-0".to_string(),
        "+".to_string(),
        "++++".to_string(),
        ",-".to_string(),
        "100,-,-".to_string(),
        "1.".to_string(),
        "1. 1. 1.".to_string(),
        "99999999999999999999999999999".to_string(),
        "1,2,3,4,5".to_string(),
        "1.2.3.4.5".to_string(),
        "12:99 25:00 99:99".to_string(),
        "31/02/2000 99/99/9999 00/00/00".to_string(),
        "\u{1f600}\u{1f600}".to_string(),
        "\u{202e}abc\u{200b}".to_string(),
        "e\u{301}\u{301}\u{301}".to_string(),
        "\u{30a}".to_string(),
        "\u{e5}\u{e5}\u{e5}\u{e5}".to_string(),
        "aa aaa aaaa".to_string(),
        "xx qq zz ww".to_string(),
        "tion sion ere eri \u{f8}r be for ge".to_string(),
        "ng nk gn kn".to_string(),
        "\u{4e2d}\u{6587} \u{440}\u{443}\u{441}\u{441}\u{43a}\u{438}\u{439}".to_string(),
        "kr. kr kr. kr".to_string(),
        "1 kr 2 kr. 3 \u{20ac} \u{20ac} \u{20ac}".to_string(),
        "\u{20ac}".to_string(),
        "$ $ $".to_string(),
        "www. www.. .www @ @@ a@ @a a@b".to_string(),
        "http://".to_string(),
        "#".to_string(),
        "##a".to_string(),
        "\n\n\n\n".to_string(),
        "a\n\n\n\nb".to_string(),
        "(((((".to_string(),
    ];
    nasty.push("x".repeat(5000));
    nasty.push("ab ".repeat(3000));
    nasty.push("9".repeat(500));
    nasty.push("a-".repeat(2000));
    nasty.push("\u{e6}".repeat(3000));
    for t in &nasty {
        let n = norm(t);
        let _ = norm(&n);
        let segs = g2p(t);
        let s = to_model_symbols_da(&segs);
        assert_eq!(all_in_vocab(&s), None, "symbol outside the vocabulary for {:?}", t.chars().take(30).collect::<String>());
    }
}

#[test]
fn a41_g2p_da_a_very_long_word_gives_no_phones_and_does_not_hang() {
    let w = "a".repeat(1000);
    assert!(word_phones(&w).is_empty());
    let w2 = "b\u{e6}".repeat(150);
    assert!(word_phones(&w2).is_empty());
}

#[test]
fn a41_g2p_da_a_word_without_a_vowel_is_spelled() {
    let segs = g2p("tv");
    let words: Vec<String> = segs.iter().filter_map(|s| if let Seg::Word { text, .. } = s { Some(text.clone()) } else { None }).collect();
    assert_eq!(words, vec!["te".to_string(), "ve".to_string()]);
    assert_eq!(phonemes_da("tv").unwrap_or_default(), "t\u{2c8}e\u{2d0} v\u{2c8}e\u{2d0}");
    assert_eq!(phonemes_da("dk").unwrap_or_default(), "d\u{2c8}e\u{2d0} k\u{2c8}\u{254}\u{2d0}");
}

#[test]
fn a41_g2p_da_letter_names_are_defined_for_every_letter() {
    for c in "abcdefghijklmnopqrstuvwxyz\u{e6}\u{f8}\u{e5}".chars() {
        let pieces = letter_pieces(c);
        assert!(!pieces.is_empty(), "no name for {}", c);
        for (_, codes) in pieces {
            assert!(!phones_from_codes(codes).is_empty());
        }
    }
    assert!(letter_pieces('1').is_empty());
    assert_eq!(letter_pieces('w').len(), 2);
}

// ----------------------------------------------------------------------------------------------- sentences and pauses

#[test]
fn a41_g2p_da_pauses_follow_the_punctuation() {
    let segs = g2p("Hej, du! Hvad? Ja.");
    let kinds: Vec<PauseKind> = segs.iter().filter_map(|s| if let Seg::Pause(k) = s { Some(*k) } else { None }).collect();
    assert_eq!(kinds, vec![PauseKind::Comma, PauseKind::Exclamation, PauseKind::Question, PauseKind::Period]);
}

#[test]
fn a41_g2p_da_no_pause_before_the_first_word_and_no_repeats() {
    let segs = g2p("... hej !!! du");
    assert!(matches!(segs.first(), Some(Seg::Word { .. })));
    let n = segs.iter().filter(|s| matches!(s, Seg::Pause(PauseKind::Exclamation))).count();
    assert_eq!(n, 1);
}

#[test]
fn a41_g2p_da_paragraph_break_is_a_pause() {
    let segs = g2p("hej\n\nverden");
    assert_eq!(segs.len(), 3);
    assert!(matches!(segs[1], Seg::Pause(PauseKind::Paragraph)));
}

#[test]
fn a41_g2p_da_hyphenated_words_are_two_words() {
    let segs = g2p("e-mail");
    let n = segs.iter().filter(|s| matches!(s, Seg::Word { .. })).count();
    assert_eq!(n, 2);
}

#[test]
fn a41_g2p_da_model_symbols_of_sentences() {
    assert_eq!(phonemes_da("Hej, verden!").unwrap_or_default(), "h\u{2c8}a\u{26a}, v\u{2c8}\u{25b}\u{250}d\u{259}n!");
    assert_eq!(phonemes_da("").unwrap_or_default(), "");
    assert_eq!(phonemes_da("???").unwrap_or_default(), "");
    assert_eq!(phonemes_da("mad").unwrap_or_default(), "m\u{2c8}\u{25b}\u{2d0}\u{294}\u{f0}");
    assert_eq!(phonemes_da("bare").unwrap_or_default(), "b\u{2c8}\u{251}\u{2d0}\u{250}");
    assert_eq!(phonemes_da("TV").unwrap_or_default(), "t\u{2c8}e\u{2d0} v\u{2c8}e\u{2d0}");
}

#[test]
fn a41_g2p_da_model_symbols_glue_the_pause_to_the_word() {
    let segs = vec![
        Seg::Word { text: "a".to_string(), phones: vec!["a"] },
        Seg::Pause(PauseKind::Question),
        Seg::Word { text: "b".to_string(), phones: vec!["b", "i"] },
        Seg::Pause(PauseKind::Paragraph),
    ];
    assert_eq!(to_model_symbols_da(&segs), "a? bi.");
    assert_eq!(to_model_symbols_da(&[]), "");
    let segs = vec![Seg::Word { text: "x".to_string(), phones: vec![] }, Seg::Word { text: "a".to_string(), phones: vec!["a"] }];
    assert_eq!(to_model_symbols_da(&segs), "a");
}

#[test]
fn a41_g2p_da_every_symbol_of_the_cases_and_the_sentences_is_in_the_vocabulary() {
    let mut texts: Vec<String> = Vec::new();
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            texts.push((*w).to_string());
        }
    }
    texts.push("Den 31/12/2026 klokken 10.30 betaler jeg 12,50 kr. for 3 kg kaffe.".to_string());
    texts.push("Godmorgen, hr. Hansen: hvordan har De det? Tak, godt!".to_string());
    texts.push("Fru Nielsen er f\u{f8}dt i K\u{f8}benhavn den 1. maj 1950.".to_string());
    texts.push("Telefon 12 34 56 78, mail navn\u{40}eksempel.dk, side www.eksempel.dk.".to_string());
    texts.push("Han k\u{f8}rte hjem fra arbejde i sin nye bil.".to_string());
    for t in &texts {
        let m = to_model_symbols_da(&g2p(t));
        assert_eq!(all_in_vocab(&m), None, "{:?} -> {:?}", t, m);
        assert!(!m.contains('g'), "plain g in {:?}", m);
    }
}

#[test]
fn a41_g2p_da_every_symbol_of_the_whole_lexicon_is_in_the_vocabulary() {
    for (w, _) in lex_entries() {
        let m = to_model_symbols_da(&g2p(w));
        assert_eq!(all_in_vocab(&m), None, "{:?} -> {:?}", w, m);
        assert!(!m.contains('g'), "plain g for {}", w);
    }
}

#[test]
fn a41_g2p_da_the_stress_mark_stands_right_before_a_vowel() {
    let texts = [
        "Hej, verden!",
        "Jeg bor i K\u{f8}benhavn og arbejder p\u{e5} et kontor.",
        "Studenterne studerer information og station.",
        "Bilen k\u{f8}rer hurtigt over broen til byen.",
        "Der er mange b\u{f8}ger p\u{e5} bordet i k\u{f8}kkenet.",
        "Hun spiser frugt, gr\u{f8}ntsager og br\u{f8}d.",
    ];
    for t in texts {
        let m = to_model_symbols_da(&g2p(t));
        let chars: Vec<char> = m.chars().collect();
        let mut marks = 0;
        for (i, c) in chars.iter().enumerate() {
            if *c == '\u{2c8}' || *c == '\u{2cc}' {
                marks += 1;
                let next = chars.get(i + 1).copied().unwrap_or(' ');
                assert!(VOWEL_SYMBOLS.contains(next), "stress mark before {:?} in {:?}", next, m);
            }
        }
        assert!(marks > 0, "no stress at all in {:?}", m);
    }
}

#[test]
fn a41_g2p_da_every_content_word_has_exactly_one_primary_stress() {
    for w in ["hund", "kvinde", "gade", "bruger", "station", "bestille", "forklare", "telefon", "elev", "arbejde"] {
        let c = rule_codes(w);
        assert_eq!(c.matches('\'').count(), 1, "{} -> {}", w, c);
    }
}

#[test]
fn a41_g2p_da_the_stod_only_comes_from_the_lexicon() {
    // the rules never write a stod; the lexicon does
    for w in ["hund", "mand", "bil", "hus", "mad", "dag", "tre", "ni", "sagt", "k\u{e6}rlighed"] {
        assert!(!rule_codes(w).contains('?'), "{}", w);
    }
    assert!(word_codes("bil").contains('?'));
    assert!(word_codes("hund").contains('?'));
}

#[test]
fn a41_g2p_da_the_same_word_gives_the_same_phones_in_any_case() {
    assert_eq!(ascii_string_da(&g2p_phones("HUND")), ascii_string_da(&g2p_phones("hund")));
    assert_eq!(ascii_string_da(&g2p_phones("\u{c5}rhus")), ascii_string_da(&g2p_phones("\u{e5}rhus")));
}

fn g2p_phones(text: &str) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for s in g2p(text) {
        if let Seg::Word { phones, .. } = s {
            out.extend(phones);
        }
    }
    out
}

// ----------------------------------------------------------------------------------------------- plants

#[test]
fn a41_g2p_da_plant_guards_the_soft_d_and_the_silent_d() {
    assert_eq!(rule_codes("mad"), "m'E:D");
    assert_eq!(rule_codes("hund"), "h'On");
    assert_eq!(rule_codes("sidde"), "s'iD@");
}

#[test]
fn a41_g2p_da_plant_guards_the_vowel_r() {
    assert_eq!(rule_codes("her"), "h'e:6");
    assert_eq!(rule_codes("bord"), "b'o:6");
    assert_eq!(rule_codes("tiger"), "t'i:6");
}

#[test]
fn a41_g2p_da_plant_guards_the_length_of_the_vowel() {
    assert_eq!(rule_codes("bil"), "b'i:l");
    assert_eq!(rule_codes("hund"), "h'On");
}

#[test]
fn a41_g2p_da_plant_guards_v_and_g_after_a_vowel() {
    assert_eq!(rule_codes("lov"), "l'OU");
    assert_eq!(rule_codes("bog"), "b'OU");
    assert_eq!(rule_codes("tegne"), "t'aIn@");
}

#[test]
fn a41_g2p_da_plant_guards_the_number_order_and_the_og() {
    assert_eq!(num::cardinal(21).unwrap_or_default(), "enogtyve");
    assert_eq!(num::cardinal(1001).unwrap_or_default(), "et tusind og en");
    assert_eq!(num::date_words(1, 5, 1999).unwrap_or_default(), "f\u{f8}rste maj nitten hundrede og nioghalvfems");
}

#[test]
fn a41_g2p_da_plant_guards_the_prefix_and_the_stressed_ending() {
    assert_eq!(rule_codes("bestille"), "b@st'il@");
    assert_eq!(rule_codes("station"), "staS'o:n");
}
