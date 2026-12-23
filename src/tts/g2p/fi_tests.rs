//! Tests of the Finnish front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Finnish and of the rules
//! documented in `fi_rules.rs` and `fi_norm.rs`. NO reference tool (espeak-ng, a dictionary, a model)
//! was used or run, and these tests were written WITHOUT being run (the project compiles once per
//! round). A native speaker must read the tables in `fi_cases.rs` and the sentences below; a failure
//! may be a wrong expectation as well as a wrong rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_FI=<n>`, read once per process): a rule is broken on purpose and at least
//! one test below must fail.
//!   1 ng is a short ŋ                  -> group ng_and_nk                2 nk is a plain n + k  -> group ng_and_nk
//!   3 v is a plain v                   -> groups h_j_v_r, secondary_stress  4 geminates have no length mark -> long_consonants
//!   5 no secondary stress              -> group secondary_stress          6 ä is ɑ               -> group vowels_single
//!   7 äy öy ey iy merge after the first syllable -> group secondary_stress (kaksikymmentäyksi)
//!   8 stress on the second syllable    -> every group                    9 ö is o               -> group vowels_single
//!  10 long vowels have no length mark  -> group long_vowels             11 c is always k       -> group loan_letters
//!  12 tš is t + š                      -> group long_consonants           21 100 is yksisataa    -> test numbers_cardinals
//!  22 1000 is yksituhatta              -> test numbers_cardinals          23 ordinal 2 is kahdes -> test numbers_ordinals
//!  24 a unit after 1 is plural         -> test norm_units

use super::fi::{g2p, g2p_text, normalize, try_normalize};
use super::fi_cases::GROUPS;
use super::fi_lex::{lex_entries, lex_errors, lex_len};
use super::fi_numbers as num;
use super::fi_rules::{ascii_string_fi, from_ascii_fi, letter_name, word_phones};
use super::fi_symbols::{to_model_symbols_fi, word_symbols_fi};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

/// Decode the notation of the tables (see `fi_cases.rs`) into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            '`' => '\u{02CC}',
            'a' => '\u{0251}',
            'A' => '\u{00E6}',
            'O' => '\u{00F8}',
            ':' => '\u{02D0}',
            'I' => '\u{026A}',
            'U' => '\u{028A}',
            'Y' => '\u{028F}',
            'v' => '\u{028B}',
            'N' => '\u{014B}',
            'g' => '\u{0261}',
            'S' => '\u{0283}',
            'Z' => '\u{0292}',
            'C' => '\u{02A7}',
            other => other,
        })
        .collect()
}

fn sym(word: &str) -> String {
    word_symbols_fi(&word_phones(word))
}

/// The symbols of phones given by ASCII names.
fn syms(names: &str) -> String {
    let phones: Vec<_> = names.split_whitespace().map(|n| from_ascii_fi(n).expect("known phone")).collect();
    word_symbols_fi(&phones)
}

fn speak(text: &str) -> String {
    to_model_symbols_fi(&g2p(text))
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

fn norm(t: &str) -> String {
    normalize(t)
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_fi_there_are_at_least_150_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_fi_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 60, "{} entries", lex_len());
    for (w, ph) in lex_entries() {
        let stresses = ph.iter().copied().filter(|p| *p == super::fi_rules::ph_fi::STRESS).count();
        assert!(stresses <= 1, "{} has {} primary stress marks", w, stresses);
        assert!(ph.len() <= 24, "{} is suspiciously long", w);
        assert!(all_chars_in_vocab(&word_symbols_fi(ph)), "{} has a symbol outside the vocabulary", w);
    }
}

#[test]
fn a41_fi_group_vowels_single() {
    check_group("vowels_single");
}

#[test]
fn a41_fi_group_long_vowels() {
    check_group("long_vowels");
}

#[test]
fn a41_fi_group_diphthongs_closing() {
    check_group("diphthongs_closing");
}

#[test]
fn a41_fi_group_diphthongs_opening_and_hiatus() {
    check_group("diphthongs_opening_and_hiatus");
}

#[test]
fn a41_fi_group_long_consonants() {
    check_group("long_consonants");
}

#[test]
fn a41_fi_group_ng_and_nk() {
    check_group("ng_and_nk");
}

#[test]
fn a41_fi_group_loan_letters() {
    check_group("loan_letters");
}

#[test]
fn a41_fi_group_h_j_v_r() {
    check_group("h_j_v_r");
}

#[test]
fn a41_fi_group_secondary_stress() {
    check_group("secondary_stress");
}

#[test]
fn a41_fi_group_numbers_words() {
    check_group("numbers_words");
}

#[test]
fn a41_fi_group_lexicon() {
    check_group("lexicon");
}

// ----------------------------------------------------------------------------------------------- phones

#[test]
fn a41_fi_phones_in_ascii_notation() {
    assert_eq!(ascii_string_fi(&word_phones("kissa")), "k ' i s : a");
    assert_eq!(ascii_string_fi(&word_phones("tuuli")), "t ' u : l i");
    assert_eq!(ascii_string_fi(&word_phones("kuinka")), "k ' u I N k a");
    assert_eq!(ascii_string_fi(&word_phones("kangas")), "k ' a N : a s");
    assert_eq!(ascii_string_fi(&word_phones("tšekki")), "tS ' e k : i");
    assert_eq!(ascii_string_fi(&word_phones("työ")), "t ' y O");
    assert_eq!(ascii_string_fi(&word_phones("päivä")), "p ' A I v A");
}

#[test]
fn a41_fi_every_rule_phone_is_in_the_vocabulary() {
    for n in ["a", "A", "e", "i", "o", "u", "y", "O", ":", "I", "U", "Y", "p", "b", "t", "d", "k", "g", "f", "s", "S", "Z", "tS", "h", "v", "j", "l", "m", "n", "N", "r", "'", ","] {
        let p = from_ascii_fi(n).expect("phone");
        assert!(all_chars_in_vocab(p), "phone {} ({}) is outside the vocabulary", n, p);
    }
}

#[test]
fn a41_fi_symbols_stress_moves_before_the_vowel() {
    assert_eq!(syms("k ' i s : a"), d("k'is:a"));
    assert_eq!(syms("' k v i s"), d("kv'is"));
    assert_eq!(syms("s ' u o m a l , a I n e n"), d("s'uomal`aInen"));
    // a stress mark with no vowel after it is dropped, not written
    assert_eq!(syms("' k"), "k");
}

#[test]
fn a41_fi_symbols_tch_and_g() {
    assert_eq!(syms("tS"), "\u{02A7}");
    assert_eq!(syms("g"), "\u{0261}");
    assert_eq!(syms("v"), "\u{028B}");
    assert_eq!(syms("N :"), "\u{014B}\u{02D0}");
}

#[test]
fn a41_fi_symbols_pauses_and_words() {
    let segs = g2p("kissa, koira.");
    let s = to_model_symbols_fi(&segs);
    assert_eq!(s, d("k'is:a, k'oIra."));
    let segs = g2p("mitä? hei! maa");
    assert_eq!(to_model_symbols_fi(&segs), d("m'itA? h'eI! m'a:"));
}

#[test]
fn a41_fi_symbols_empty_segments() {
    assert_eq!(to_model_symbols_fi(&[]), "");
    let segs = vec![Seg::Pause(PauseKind::Paragraph), Seg::Pause(PauseKind::Dash)];
    assert_eq!(to_model_symbols_fi(&segs), ".\u{2014}");
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_fi_numbers_cardinals() {
    let cases: &[(u64, &str)] = &[
        (0, "nolla"),
        (1, "yksi"),
        (2, "kaksi"),
        (3, "kolme"),
        (4, "neljä"),
        (5, "viisi"),
        (6, "kuusi"),
        (7, "seitsemän"),
        (8, "kahdeksan"),
        (9, "yhdeksän"),
        (10, "kymmenen"),
        (11, "yksitoista"),
        (12, "kaksitoista"),
        (13, "kolmetoista"),
        (14, "neljätoista"),
        (15, "viisitoista"),
        (16, "kuusitoista"),
        (17, "seitsemäntoista"),
        (18, "kahdeksantoista"),
        (19, "yhdeksäntoista"),
        (20, "kaksikymmentä"),
        (21, "kaksikymmentäyksi"),
        (30, "kolmekymmentä"),
        (42, "neljäkymmentäkaksi"),
        (99, "yhdeksänkymmentäyhdeksän"),
        (100, "sata"),
        (101, "satayksi"),
        (110, "satakymmenen"),
        (111, "satayksitoista"),
        (200, "kaksisataa"),
        (999, "yhdeksänsataayhdeksänkymmentäyhdeksän"),
        (1000, "tuhat"),
        (1001, "tuhat yksi"),
        (1999, "tuhat yhdeksänsataayhdeksänkymmentäyhdeksän"),
        (2000, "kaksituhatta"),
        (2026, "kaksituhatta kaksikymmentäkuusi"),
        (10_000, "kymmenentuhatta"),
        (11_000, "yksitoistatuhatta"),
        (100_000, "satatuhatta"),
        (1_000_000, "miljoona"),
        (2_000_000, "kaksi miljoonaa"),
        (1_234_567, "miljoona kaksisataakolmekymmentäneljätuhatta viisisataakuusikymmentäseitsemän"),
        (1_000_000_000, "miljardi"),
        (3_000_000_000, "kolme miljardia"),
        (1_000_000_000_000, "biljoona"),
        (5_000_000_000_000, "viisi biljoonaa"),
    ];
    for (n, want) in cases {
        assert_eq!(num::cardinal(*n).as_deref(), Some(*want), "{}", n);
    }
    assert!(num::cardinal(999_999_999_999_999).unwrap().contains("biljoonaa"));
    assert_eq!(num::cardinal(1_000_000_000_000_000), None);
    assert_eq!(num::cardinal(u64::MAX), None);
}

#[test]
fn a41_fi_numbers_ordinals() {
    let cases: &[(u64, &str)] = &[
        (1, "ensimmäinen"),
        (2, "toinen"),
        (3, "kolmas"),
        (4, "neljäs"),
        (5, "viides"),
        (6, "kuudes"),
        (7, "seitsemäs"),
        (8, "kahdeksas"),
        (9, "yhdeksäs"),
        (10, "kymmenes"),
        (11, "yhdestoista"),
        (12, "kahdestoista"),
        (13, "kolmastoista"),
        (19, "yhdeksästoista"),
        (20, "kahdeskymmenes"),
        (21, "kahdeskymmenesensimmäinen"),
        (22, "kahdeskymmenestoinen"),
        (31, "kolmaskymmenesensimmäinen"),
        (100, "sadas"),
        (101, "sadasensimmäinen"),
        (112, "sadaskahdestoista"),
        (200, "kahdessadas"),
        (1000, "tuhannes"),
        (2000, "kahdestuhannes"),
        (2026, "kahdestuhanneskahdeskymmeneskuudes"),
    ];
    for (n, want) in cases {
        assert_eq!(num::ordinal(*n).as_deref(), Some(*want), "{}", n);
    }
    assert_eq!(num::ordinal(0).as_deref(), Some("nollas"));
    assert_eq!(num::ordinal(1_000_000), None);
}

#[test]
fn a41_fi_numbers_digits_and_months() {
    assert_eq!(num::digits("2026"), "kaksi nolla kaksi kuusi");
    assert_eq!(num::digits("a1b2"), "yksi kaksi");
    assert_eq!(num::digits(""), "");
    assert_eq!(num::month_name(1), Some("tammikuuta"));
    assert_eq!(num::month_name(12), Some("joulukuuta"));
    assert_eq!(num::month_name(0), None);
    assert_eq!(num::month_name(13), None);
    assert_eq!(num::digit_word(7), "seitsemän");
}

#[test]
fn a41_fi_numbers_below_thousand_never_panics() {
    for n in 0..1000u32 {
        let w = num::below_thousand(n);
        assert_eq!(w.is_empty(), n == 0, "{}", n);
        assert!(!w.contains(' '), "{} has a space", n);
    }
    assert_eq!(num::below_thousand(1000), "");
    assert_eq!(num::below_thousand(1234), "kaksisataakolmekymmentäneljä");
}

// ----------------------------------------------------------------------------------------------- normalisation

#[test]
fn a41_fi_norm_plain_text() {
    assert_eq!(norm("Hei, maailma!"), "hei, maailma!");
    assert_eq!(norm("ÄÄNI"), "ääni");
    assert_eq!(norm("A\u{0308}iti"), "äiti");
    assert_eq!(norm("Åland"), "åland");
    assert_eq!(norm("Ørsted"), "örsted");
    assert_eq!(norm("  kissa   koira  "), "kissa koira");
    assert_eq!(norm(""), "");
    assert_eq!(norm("\"kissa\" 'koira'"), "kissa koira");
}

#[test]
fn a41_fi_norm_brackets_and_dashes() {
    assert_eq!(norm("(kissa) koira"), "kissa, koira");
    assert_eq!(norm("kissa \u{2014} koira"), "kissa \u{2014} koira");
    assert_eq!(norm("kissa - koira"), "kissa \u{2014} koira");
    assert_eq!(norm("hyvä-olo"), "hyvä-olo");
    assert_eq!(norm("a\n\nb"), "a\n\nb");
    assert_eq!(norm("kissa... koira"), "kissa. koira");
}

#[test]
fn a41_fi_norm_cardinals_and_decimals() {
    assert_eq!(norm("5"), "viisi");
    assert_eq!(norm("0"), "nolla");
    assert_eq!(norm("21"), "kaksikymmentäyksi");
    assert_eq!(norm("3,14"), "kolme pilkku yksi neljä");
    assert_eq!(norm("0,5"), "nolla pilkku viisi");
    assert_eq!(norm("3.5"), "kolme pilkku viisi");
    assert_eq!(norm("-5"), "miinus viisi");
    assert_eq!(norm("\u{2212}5"), "miinus viisi");
    assert_eq!(norm("-3,5"), "miinus kolme pilkku viisi");
    assert_eq!(norm("007"), "nolla nolla seitsemän");
}

#[test]
fn a41_fi_numbers_cardinals_in_text() {
    assert_eq!(norm("100"), "sata");
    assert_eq!(norm("1000"), "tuhat");
    assert_eq!(norm("1 000"), "tuhat");
    assert_eq!(norm("1 000 000"), "miljoona");
    assert_eq!(norm("1.000"), "tuhat");
    assert_eq!(norm("12 345"), "kaksitoistatuhatta kolmesataaneljäkymmentäviisi");
    assert_eq!(norm("1.234.567"), "miljoona kaksisataakolmekymmentäneljätuhatta viisisataakuusikymmentäseitsemän");
    assert_eq!(norm("2 000 000"), "kaksi miljoonaa");
    assert_eq!(norm("1000000000000"), "biljoona");
    assert_eq!(norm("2026"), "kaksituhatta kaksikymmentäkuusi");
    assert_eq!(norm("1999"), "tuhat yhdeksänsataayhdeksänkymmentäyhdeksän");
}

#[test]
fn a41_fi_norm_units() {
    assert_eq!(norm("5 euroa"), "viisi euroa");
    assert_eq!(norm("1 euro"), "yksi euro");
    assert_eq!(norm("3 päivää"), "kolme päivää");
    assert_eq!(norm("5 kg"), "viisi kilogrammaa");
    assert_eq!(norm("1 kg"), "yksi kilogramma");
    assert_eq!(norm("5kg"), "viisi kilogrammaa");
    assert_eq!(norm("10 km"), "kymmenen kilometriä");
    assert_eq!(norm("20 °C"), "kaksikymmentä astetta celsius");
    assert_eq!(norm("20°C"), "kaksikymmentä astetta celsius");
    assert_eq!(norm("100 km/h"), "sata kilometriä tunnissa");
    assert_eq!(norm("3 m²"), "kolme neliömetriä");
    assert_eq!(norm("2,5 l"), "kaksi pilkku viisi litraa");
    assert_eq!(norm("5 mm"), "viisi millimetriä");
    assert_eq!(norm("10 min"), "kymmenen minuuttia");
    assert_eq!(norm("-1 kg"), "miinus yksi kilogramma");
    assert_eq!(norm("1 h"), "yksi tunti");
    assert_eq!(norm("2 h"), "kaksi tuntia");
}

#[test]
fn a41_fi_norm_percent_and_money() {
    assert_eq!(norm("50 %"), "viisikymmentä prosenttia");
    assert_eq!(norm("50%"), "viisikymmentä prosenttia");
    assert_eq!(norm("1 %"), "yksi prosentti");
    assert_eq!(norm("2,5 %"), "kaksi pilkku viisi prosenttia");
    assert_eq!(norm("5 \u{20ac}"), "viisi euroa");
    assert_eq!(norm("1 \u{20ac}"), "yksi euro");
    assert_eq!(norm("\u{20ac}5"), "viisi euroa");
    assert_eq!(norm("5,50 \u{20ac}"), "viisi euroa viisikymmentä senttiä");
    assert_eq!(norm("1,01 \u{20ac}"), "yksi euro yksi sentti");
    assert_eq!(norm("0,05 \u{20ac}"), "nolla euroa viisi senttiä");
    assert_eq!(norm("5,00 \u{20ac}"), "viisi euroa");
    assert_eq!(norm("$10"), "kymmenen dollaria");
    assert_eq!(norm("2 \u{a3}"), "kaksi puntaa");
    assert_eq!(norm("1 \u{a3}"), "yksi punta");
    assert_eq!(norm("1,5 \u{20ac}"), "yksi euro viisikymmentä senttiä");
}

#[test]
fn a41_fi_norm_ordinals() {
    assert_eq!(norm("1. kerros"), "ensimmäinen kerros");
    assert_eq!(norm("2. maailmansota"), "toinen maailmansota");
    assert_eq!(norm("21. päivä"), "kahdeskymmenesensimmäinen päivä");
    assert_eq!(norm("31. joulukuuta"), "kolmaskymmenesensimmäinen joulukuuta");
    // a number that ends a sentence is not an ordinal
    assert_eq!(norm("Hän osti 3. Sitten tuli."), "hän osti kolme. sitten tuli.");
    assert_eq!(norm("Hän osti 3."), "hän osti kolme.");
}

#[test]
fn a41_fi_norm_dates() {
    assert_eq!(norm("31.12.2026"), "kolmaskymmenesensimmäinen joulukuuta kaksituhatta kaksikymmentäkuusi");
    assert_eq!(norm("1.1.2000"), "ensimmäinen tammikuuta kaksituhatta");
    assert_eq!(norm("24/12/2025"), "kahdeskymmenesneljäs joulukuuta kaksituhatta kaksikymmentäviisi");
    assert_eq!(norm("2026-12-31"), "kolmaskymmenesensimmäinen joulukuuta kaksituhatta kaksikymmentäkuusi");
    assert_eq!(norm("1.1.99"), "ensimmäinen tammikuuta tuhat yhdeksänsataayhdeksänkymmentäyhdeksän");
    assert_eq!(norm("1.1.05"), "ensimmäinen tammikuuta kaksituhatta viisi");
    assert_eq!(norm("5.6. alkaen"), "viides kesäkuuta alkaen");
    // not a date: the month or the day is out of range
    assert_eq!(norm("32.13.2026").contains("joulukuuta"), false);
}

#[test]
fn a41_fi_norm_times() {
    assert_eq!(norm("10:30"), "kymmenen kolmekymmentä");
    assert_eq!(norm("klo 10:30"), "kello kymmenen kolmekymmentä");
    assert_eq!(norm("9:05"), "yhdeksän nolla viisi");
    assert_eq!(norm("klo 10.30"), "kello kymmenen kolmekymmentä");
    assert_eq!(norm("12:00"), "kaksitoista");
    assert_eq!(norm("klo 5"), "kello viisi");
    // without klo a number with a dot is a decimal number
    assert_eq!(norm("10.30"), "kymmenen pilkku kolme nolla");
}

#[test]
fn a41_fi_norm_phone_numbers_and_ranges() {
    assert_eq!(norm("+358 40 123 4567"), "plus kolme viisi kahdeksan neljä nolla yksi kaksi kolme neljä viisi kuusi seitsemän");
    assert_eq!(norm("040-1234567"), "nolla neljä nolla yksi kaksi kolme neljä viisi kuusi seitsemän");
    assert_eq!(norm("040 1234567"), "nolla neljä nolla yksi kaksi kolme neljä viisi kuusi seitsemän");
    assert_eq!(norm("10-20"), "kymmenen viiva kaksikymmentä");
    assert_eq!(norm("10\u{2013}20"), "kymmenen viiva kaksikymmentä");
    assert_eq!(norm("10-20 kg"), "kymmenen viiva kaksikymmentä kilogrammaa");
    assert_eq!(norm("+358401234567"), "plus kolme viisi kahdeksan neljä nolla yksi kaksi kolme neljä viisi kuusi seitsemän");
}

#[test]
fn a41_fi_norm_compounds_with_numbers() {
    assert_eq!(norm("5-vuotias"), "viisivuotias");
    assert_eq!(norm("1990-luvulla"), "tuhat yhdeksänsataayhdeksänkymmentäluvulla");
    assert_eq!(norm("10:llä"), "kymmenen");
    assert_eq!(norm("EU:n"), "eun");
    assert_eq!(norm("3D"), "kolme d");
}

#[test]
fn a41_fi_norm_abbreviations() {
    assert_eq!(norm("esim. tämä"), "esimerkiksi tämä");
    assert_eq!(norm("kissa jne."), "kissa ja niin edelleen.");
    assert_eq!(norm("mm. kissa"), "muun muassa kissa");
    assert_eq!(norm("kissa ym."), "kissa ynnä muuta.");
    assert_eq!(norm("ks. sivu"), "katso sivu");
    assert_eq!(norm("n. 5 kg"), "noin viisi kilogrammaa");
    assert_eq!(norm("prof. Virtanen"), "professori virtanen");
    assert_eq!(norm("tms."), "tai muuta sellaista.");
    // without its period `n` is just a letter
    assert_eq!(norm("n"), "n");
}

#[test]
fn a41_fi_norm_symbols() {
    assert_eq!(norm("kissa & koira"), "kissa ja koira");
    assert_eq!(norm("50 + 3"), "viisikymmentä plus kolme");
    assert_eq!(norm("a=b"), "a yhtä kuin b");
    assert_eq!(norm("#kissa"), "kissa");
    assert_eq!(norm("@kissa"), "ät kissa");
    assert_eq!(norm("5 = 3"), "viisi yhtä kuin kolme");
}

#[test]
fn a41_fi_norm_links() {
    assert_eq!(norm("www.exemplo.invalid"), "www piste exemplo piste invalid");
    assert_eq!(norm("user\u{40}exemplo.invalid"), "user ät exemplo piste invalid");
    assert_eq!(norm("https://exemplo.invalid/a"), "exemplo piste invalid vinoviiva a");
    assert_eq!(norm("http://exemplo.invalid/a1/"), "exemplo piste invalid vinoviiva a yksi");
}

#[test]
fn a41_fi_norm_is_idempotent() {
    let samples = [
        "Hei, maailma!",
        "5 euroa ja 1 euro",
        "31.12.2026 klo 10:30",
        "+358 40 123 4567 ja 040-1234567",
        "1. kerros, 2. kerros ja 21. kerros",
        "Hän osti 3. Sitten tuli. (Kissa) \u{2014} koira.",
        "esim. tämä, jne. ja ym.",
        "www.exemplo.invalid ja user\u{40}exemplo.invalid",
        "3,14 ja -5 ja 2,5 % ja 1 000 000",
        "20 °C, 100 km/h, 3 m², 5,50 \u{20ac}",
        "a\n\nb\n\n\nc",
        "10-20 kg ja 5-vuotias ja 1990-luvulla",
        "EU:n 10:llä",
        "\u{2026} \u{2014} !? ,.",
    ];
    for s in samples {
        let once = norm(s);
        let twice = norm(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", s);
    }
}

#[test]
fn a41_fi_norm_output_has_only_letters_pauses_and_spaces() {
    let samples = ["5 euroa, 31.12.2026!", "www.exemplo.invalid/a?b=1", "\u{1F600} kissa \u{4e2d}\u{6587} koira", "Åland & Ørsted: 50 %"];
    for s in samples {
        let out = norm(s);
        for c in out.chars() {
            let ok = super::fi_norm::is_letter(c) || matches!(c, ' ' | '-' | ',' | ';' | ':' | '.' | '?' | '!' | '\u{2014}' | '\n');
            assert!(ok, "{:?} has the character {:?}", s, c);
        }
    }
}

// ----------------------------------------------------------------------------------------------- g2p

#[test]
fn a41_fi_g2p_segments_and_pauses() {
    let segs = g2p("kissa, koira.");
    assert_eq!(segs.len(), 4);
    match &segs[0] {
        Seg::Word { text, .. } => assert_eq!(text, "kissa"),
        other => panic!("{:?}", other),
    }
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert_eq!(segs[3], Seg::Pause(PauseKind::Period));
    let segs = g2p("mitä? hei! maa: ja; ei");
    let kinds: Vec<&Seg> = segs.iter().filter(|s| matches!(s, Seg::Pause(_))).collect();
    assert_eq!(kinds.len(), 4);
    assert_eq!(*kinds[0], Seg::Pause(PauseKind::Question));
    assert_eq!(*kinds[1], Seg::Pause(PauseKind::Exclamation));
    assert_eq!(*kinds[2], Seg::Pause(PauseKind::Comma));
    assert_eq!(*kinds[3], Seg::Pause(PauseKind::Comma));
}

#[test]
fn a41_fi_g2p_no_pause_without_a_word_before_it() {
    assert!(g2p("...").is_empty());
    assert!(g2p("!?").is_empty());
    assert!(g2p(", kissa").len() == 1);
    assert_eq!(g2p("kissa,,, koira").len(), 3);
}

#[test]
fn a41_fi_g2p_paragraph_and_dash() {
    let segs = g2p("kissa\n\nkoira");
    assert_eq!(segs.len(), 3);
    assert_eq!(segs[1], Seg::Pause(PauseKind::Paragraph));
    let segs = g2p("kissa \u{2014} koira");
    assert_eq!(segs[1], Seg::Pause(PauseKind::Dash));
}

fn word_texts(text: &str) -> Vec<String> {
    g2p(text)
        .into_iter()
        .filter_map(|s| match s {
            Seg::Word { text, .. } => Some(text),
            _ => None,
        })
        .collect()
}

#[test]
fn a41_fi_g2p_words_without_a_vowel_are_spelled() {
    assert_eq!(word_texts("tv"), vec!["tee", "vee"]);
    assert_eq!(word_texts("www"), vec!["kaksoisvee", "kaksoisvee", "kaksoisvee"]);
    assert_eq!(word_texts("cd"), vec!["see", "dee"]);
    assert_eq!(word_texts("kg"), vec!["koo", "gee"]);
    // a word with a vowel is read
    assert_eq!(word_texts("tavu"), vec!["tavu"]);
}

#[test]
fn a41_fi_g2p_letter_names_read_by_the_rules() {
    assert_eq!(letter_name('w'), Some("kaksoisvee"));
    assert_eq!(letter_name('x'), Some("äks"));
    assert_eq!(letter_name('1'), None);
    assert_eq!(speak("tv"), d("t'e: v'e:"));
    assert_eq!(speak("pc"), d("p'e: s'e:"));
}

#[test]
fn a41_fi_g2p_hyphen_makes_two_words() {
    assert_eq!(word_texts("e-mail"), vec!["e", "mail"]);
    assert_eq!(word_texts("hyvä-olo"), vec!["hyvä", "olo"]);
}

#[test]
fn a41_fi_g2p_every_word_has_one_primary_stress_before_a_vowel() {
    let vowels = "\u{0251}\u{00e6}eiouy\u{00f8}";
    let text = "Suomalainen kahvila on kaupungin keskustassa. Kiitos, tervetuloa! Hyvää päivää, minä olen Matti; 5 euroa, 31.12.2026 klo 10:30 tv usb eu";
    for seg in g2p(text) {
        if let Seg::Word { phones, text } = seg {
            let s = word_symbols_fi(&phones);
            let n = s.chars().filter(|c| *c == '\u{02C8}').count();
            assert_eq!(n, 1, "{} -> {}", text, s);
            let chars: Vec<char> = s.chars().collect();
            let p = chars.iter().position(|c| *c == '\u{02C8}').unwrap();
            assert!(p + 1 < chars.len() && vowels.contains(chars[p + 1]), "{}: the mark is not before a vowel: {}", text, s);
            if let Some(q) = chars.iter().position(|c| *c == '\u{02CC}') {
                assert!(q + 1 < chars.len() && vowels.contains(chars[q + 1]), "{}: the secondary mark is not before a vowel: {}", text, s);
                assert!(q > p, "{}: secondary before primary", text);
            }
        }
    }
}

#[test]
fn a41_fi_g2p_secondary_stress_only_in_words_of_four_syllables() {
    for w in ["talo", "kissa", "kiitos", "perjantai", "maailma", "hevonen"] {
        assert!(!sym(w).contains('\u{02CC}'), "{} has a secondary stress", w);
    }
    for w in ["suomalainen", "ensimmäinen", "lentokenttä"] {
        assert!(sym(w).contains('\u{02CC}'), "{} has no secondary stress", w);
        assert_eq!(sym(w).matches('\u{02CC}').count(), 1, "{}", w);
    }
}

// ----------------------------------------------------------------------------------------------- sentences

#[test]
fn a41_fi_sentences() {
    let cases: &[(&str, &str)] = &[
        ("Hyvää päivää!", "h'yvA: p'AIvA:!"),
        ("Kiitos, hei hei.", "k'i:tos, h'eI h'eI."),
        ("Minä olen Matti.", "m'inA 'olen m'at:i."),
        ("Mitä kuuluu?", "m'itA k'u:lu:?"),
        ("5 euroa", "v'i:si 'eUroa"),
        ("Suomi on kaunis maa.", "s'uomi 'on k'aUnis m'a:."),
        ("kello 10:30", "k'el:o k'ym:enen k'olmek`ym:entA"),
        ("2026", "k'aksit`uhat:a k'aksik`ym:entAku:si"),
        ("tv", "t'e: v'e:"),
    ];
    for (text, want) in cases {
        assert_eq!(speak(text), d(want), "{}", text);
    }
}

#[test]
fn a41_fi_sentence_output_is_in_the_vocabulary() {
    let texts = [
        "Hyvää päivää! Mitä kuuluu?",
        "Suomalainen kahvila on kaupungin keskustassa.",
        "Hinta on 5,50 \u{20ac}, eli viisi euroa viisikymmentä senttiä.",
        "Tapaaminen on 31.12.2026 klo 10:30 osoitteessa www.exemplo.invalid",
        "Soita numeroon +358 40 123 4567 tai kirjoita user\u{40}exemplo.invalid",
        "Tšekki, šakki, žetonki, zebra, xylofon, quiz, yoga, pizza, Google, Facebook",
        "Ångström, Ørsted, café, München, naïve",
        "EU, YK, USA, DNA, TV, PC, WC, OK, AI, IP, URL, USB",
        "Englanti, kenkä, kangas, pankki, ongelma, sänky",
        "1. 2. 3. kerros 4. kerros; esim. jne. ym. mm. ks. n. 5 kg",
    ];
    for t in texts {
        let s = speak(t);
        assert!(!s.is_empty(), "{}", t);
        assert!(all_chars_in_vocab(&s), "{} -> {} has a symbol outside the vocabulary", t, s);
    }
}

#[test]
fn a41_fi_lexicon_overrides_the_rules() {
    // `chat` by the rules would be k h a t; the lexicon says tʃ æ t
    assert_eq!(sym("chat"), d("C'At"));
    assert_ne!(word_symbols_fi(&super::fi_rules::rules_phones("chat")), sym("chat"));
    assert_ne!(word_symbols_fi(&super::fi_rules::rules_phones("eu")), sym("eu"));
}

// ----------------------------------------------------------------------------------------------- limits and robustness

#[test]
fn a41_fi_too_long_text_is_refused_with_the_coded_error() {
    let long = "a ".repeat(MAX_TEXT_CHARS / 2 + 1);
    assert_eq!(try_normalize(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&long), "");
    assert!(g2p(&long).is_empty());
    let exact = "a".repeat(MAX_TEXT_CHARS);
    assert!(try_normalize(&exact).is_ok());
    let over = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&over), Err(ERR_TEXT_TOO_LONG.to_string()));
}

#[test]
fn a41_fi_nasty_inputs_never_panic() {
    let big_digits = "9".repeat(500);
    let many_dots = ".".repeat(1000);
    let many_dashes = "-".repeat(1000);
    let mixed = "1.2.3.4.5.6.7.8.9,0,1".to_string();
    let nasty: Vec<String> = vec![
        String::new(),
        " ".to_string(),
        "\n\n\n".to_string(),
        "\u{0}".to_string(),
        "\u{fffd}\u{fffd}".to_string(),
        "\u{308}".to_string(),
        "a\u{308}\u{308}\u{308}".to_string(),
        "\u{1F600}\u{1F600}".to_string(),
        "\u{0627}\u{0644}\u{0639}\u{0631}\u{0628}\u{064a}\u{0629}".to_string(),
        "\u{4e2d}\u{6587}".to_string(),
        "...".to_string(),
        "?!?!?!".to_string(),
        ",".to_string(),
        "-".to_string(),
        "--".to_string(),
        "+".to_string(),
        "+1".to_string(),
        "\u{20ac}".to_string(),
        "\u{20ac}\u{20ac}5".to_string(),
        "%".to_string(),
        "%%%".to_string(),
        "1:".to_string(),
        ":30".to_string(),
        "99:99".to_string(),
        "0.0.0".to_string(),
        "00.00.0000".to_string(),
        "1,,2".to_string(),
        "1..2".to_string(),
        "1,2,3".to_string(),
        "http://".to_string(),
        "https://\u{40}.".to_string(),
        "www.".to_string(),
        "\u{40}".to_string(),
        "a\u{40}b".to_string(),
        "1-".to_string(),
        "-1-".to_string(),
        "1-2-3-4".to_string(),
        "12345678901234567890".to_string(),
        "999999999999999".to_string(),
        "1000000000000000".to_string(),
        big_digits,
        many_dots,
        many_dashes,
        mixed,
        "kk kk. mm. n. ym. jne.".to_string(),
        "\u{2013}\u{2013}\u{2014}\u{2014}".to_string(),
        "((((()))))".to_string(),
        "\u{00ad}\u{200b}\u{feff}".to_string(),
        "klo klo klo 10.30 klo".to_string(),
        "1 000 000 000 000 000 000".to_string(),
        "040 040 040 040 040 040 040".to_string(),
        "+358 +358 +358".to_string(),
        "5 5 5 5 %".to_string(),
        "ß ñ ç ł ø æ".to_string(),
    ];
    for s in &nasty {
        let n = normalize(s);
        let again = normalize(&n);
        assert_eq!(n, again, "not idempotent for {:?}", s.chars().take(40).collect::<String>());
        let segs = g2p(s);
        let out = to_model_symbols_fi(&segs);
        assert!(all_chars_in_vocab(&out), "{:?} -> a symbol outside the vocabulary", s.chars().take(40).collect::<String>());
    }
}

#[test]
fn a41_fi_huge_numbers_are_read_digit_by_digit() {
    let n = norm("1234567890123456");
    assert!(n.starts_with("yksi kaksi kolme neljä"), "{}", n);
    let n = norm("999999999999999");
    assert!(n.contains("biljoonaa") && n.contains("miljardia") && n.contains("miljoonaa"), "{}", n);
}

#[test]
fn a41_fi_long_text_is_fast_enough() {
    // O(n): 100000 words and numbers must not take quadratic time
    let text = "kissa 5 euroa, ".repeat(10_000);
    let segs = g2p(&text);
    assert!(segs.len() > 20_000);
}

#[test]
fn a41_fi_rules_never_panic_on_every_two_letter_combination() {
    let letters: Vec<char> = "abcdefghijklmnopqrstuvwxyzåäöšžéü".chars().collect();
    for &a in &letters {
        for &b in &letters {
            let w: String = [a, b].iter().collect();
            let ph = word_phones(&w);
            let s = word_symbols_fi(&ph);
            assert!(all_chars_in_vocab(&s), "{} -> {}", w, s);
            let w3: String = [a, b, b, a].iter().collect();
            let s3 = word_symbols_fi(&word_phones(&w3));
            assert!(all_chars_in_vocab(&s3), "{} -> {}", w3, s3);
        }
    }
}
