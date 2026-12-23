//! Tests of the German front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of German and of the rules documented in
//! `de_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or run, and these tests were
//! written WITHOUT being run (the project compiles once per round). A native speaker must read the tables in
//! `de_cases.rs` and the sentences below; a failure may be a wrong expectation as well as a wrong rule, so
//! read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_DE=<n>`, read once per process): a rule is broken on purpose and at least one
//! test below must fail.
//!   1 b/d/g never devoiced at the end of a syllable      -> group_devoicing, group_length (hund, kind)
//!   2 a single consonant does not lengthen the vowel      -> group_length (hase, tag, vater)
//!   3 ch is always the ich-Laut                           -> group_ch (nacht, buch, doch)
//!   4 initial sp/st is s+p/s+t, not ʃp/ʃt                 -> group_sch_sp_st (stein, stadt, sprechen)
//!   5 unstressed e + r is not fused into ɐ                -> group_length (wetter, vater), group_foreign_letters (wasser)
//!   6 tens before units (zwanzigundein)                   -> numbers_cardinals, normalize_table
//!   7 the ending of a date ordinal is always -e           -> normalize_table (vom 1.5.2026)

use super::de::{g2p, g2p_text, normalize, try_normalize};
use super::de_cases::*;
use super::de_lex::{lex_entries, lex_errors, lex_len};
use super::de_numbers as num;
use super::de_rules::{ascii_name_de, ascii_string_de, from_ascii_de, is_vowel_phone, ph_de, spell, word_phones, DE_ASCII};
use super::de_symbols::{to_model_symbols_de, word_symbols_de};
use super::{PauseKind, Phone, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

/// Decode the notation of the tables (see `de_cases.rs`) into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            '`' => '\u{02CC}',
            ':' => '\u{02D0}',
            'g' => '\u{0261}',
            'E' => '\u{025B}',
            'O' => '\u{0254}',
            'U' => '\u{028A}',
            '@' => '\u{0259}',
            '6' => '\u{0250}',
            'R' => '\u{0281}',
            'C' => '\u{00E7}',
            'S' => '\u{0283}',
            'Z' => '\u{0292}',
            'N' => '\u{014B}',
            'T' => '\u{02A6}',
            'H' => '\u{02A7}',
            'J' => '\u{02A4}',
            '2' => '\u{00F8}',
            '9' => '\u{0153}',
            '1' => '\u{026A}',
            '&' => '\u{028F}',
            other => other,
        })
        .collect()
}

/// The symbols of one word.
fn sym(word: &str) -> String {
    word_symbols_de(&word_phones(word))
}

fn run_group(name: &str, cases: &[Case]) {
    let mut bad: Vec<String> = Vec::new();
    for (w, e) in cases {
        let got = sym(w);
        if got != d(e) {
            bad.push(format!("  {}: got {:?}, expected {:?}", w, got, d(e)));
        }
    }
    assert!(bad.is_empty(), "group {}: {} of {} words differ:\n{}", name, bad.len(), cases.len(), bad.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// words
// ---------------------------------------------------------------------------------------------

#[test]
fn a41_de_group_ch() {
    run_group("ch", CH);
}

#[test]
fn a41_de_group_sch_sp_st() {
    run_group("sch_sp_st", SCH_SP_ST);
}

#[test]
fn a41_de_group_length() {
    run_group("length", LENGTH);
}

#[test]
fn a41_de_group_devoicing() {
    run_group("devoicing", DEVOICING);
}

#[test]
fn a41_de_group_s_z() {
    run_group("s_z", S_Z);
}

#[test]
fn a41_de_group_foreign_letters() {
    run_group("foreign_letters", FOREIGN_LETTERS);
}

#[test]
fn a41_de_group_prefix_suffix_compound() {
    run_group("prefix_suffix_compound", PREFIX_SUFFIX_COMPOUND);
}

#[test]
fn a41_de_group_lexicon() {
    run_group("lexicon", LEXICON);
}

#[test]
fn a41_de_total_number_of_word_cases() {
    let all: [&[Case]; 8] = [CH, SCH_SP_ST, LENGTH, DEVOICING, S_Z, FOREIGN_LETTERS, PREFIX_SUFFIX_COMPOUND, LEXICON];
    let n: usize = all.iter().map(|g| g.len()).sum();
    assert!(n >= 150, "only {} word cases", n);
}

#[test]
fn a41_de_function_words_have_no_stress_mark() {
    for w in ["der", "die", "das", "und", "ist", "nicht", "ich", "du", "mit", "von", "zu", "in", "im", "auf", "aus", "oder", "aber", "dass", "mir", "dir", "sich"] {
        let s = sym(w);
        assert!(!s.contains('\u{02C8}') && !s.contains('\u{02CC}'), "{} has a mark: {}", w, s);
    }
}

#[test]
fn a41_de_marks_stand_right_before_a_vowel() {
    let vowels = "aeiouy\u{00F8}\u{025B}\u{0254}\u{026A}\u{028A}\u{028F}\u{0153}\u{0259}\u{0250}IWY";
    let all: [&[Case]; 8] = [CH, SCH_SP_ST, LENGTH, DEVOICING, S_Z, FOREIGN_LETTERS, PREFIX_SUFFIX_COMPOUND, LEXICON];
    for g in all {
        for (w, _) in g {
            let s: Vec<char> = sym(w).chars().collect();
            let primaries = s.iter().filter(|&&c| c == '\u{02C8}').count();
            assert!(primaries <= 1, "{}: more than one primary mark", w);
            for (k, &c) in s.iter().enumerate() {
                if c == '\u{02C8}' || c == '\u{02CC}' {
                    assert!(k + 1 < s.len() && vowels.contains(s[k + 1]), "{}: mark not before a vowel: {:?}", w, s);
                }
            }
        }
    }
}

#[test]
fn a41_de_every_content_word_has_a_primary_mark() {
    // every word of the tables that is not a function word of the lexicon has exactly one primary mark
    let all: [&[Case]; 7] = [CH, SCH_SP_ST, LENGTH, DEVOICING, S_Z, FOREIGN_LETTERS, PREFIX_SUFFIX_COMPOUND];
    let unmarked = ["ist", "euch", "ich"];
    for g in all {
        for (w, _) in g {
            if unmarked.contains(w) {
                continue;
            }
            assert!(sym(w).contains('\u{02C8}'), "{} has no primary mark", w);
        }
    }
}

#[test]
fn a41_de_the_stress_is_on_the_first_syllable_by_default() {
    for (w, e) in [("kinder", "k'1nd6"), ("lehrer", "l'e:R6"), ("fenster", "f'Enst6"), ("zimmer", "T'1m6"), ("tafel", "t'a:f@l"), ("mutter", "m'Ut6")] {
        assert_eq!(sym(w), d(e), "{}", w);
    }
}

#[test]
fn a41_de_compound_second_part_has_a_secondary_mark() {
    let s = sym("hauptstadt");
    assert!(s.contains('\u{02C8}') && s.contains('\u{02CC}'), "{}", s);
    let first = s.find('\u{02C8}').unwrap();
    let second = s.find('\u{02CC}').unwrap();
    assert!(first < second);
}

#[test]
fn a41_de_pretonic_vowel_of_a_suffix_word_is_short() {
    // na-tion: the a before the stressed suffix has no length mark
    assert_eq!(sym("nation"), d("naTj'o:n"));
    assert!(!sym("natur").contains("a\u{02D0}"));
}

#[test]
fn a41_de_ending_voicing_before_a_vowel_suffix() {
    // stud-ieren keeps the d voiced, hund keeps it devoiced
    assert!(sym("studieren").contains('d'));
    assert!(sym("hund").ends_with('t'));
    assert!(sym("entscheidung").contains('d'));
}

#[test]
fn a41_de_vocalised_r() {
    assert!(sym("tür").ends_with('\u{0250}'));
    assert!(sym("rot").starts_with('\u{0281}'));
    assert!(sym("ware").contains('\u{0281}'));
    assert!(sym("wort").contains('\u{0250}'));
}

#[test]
fn a41_de_ich_and_ach() {
    assert!(sym("licht").contains('\u{00E7}'));
    assert!(sym("nacht").contains('x'));
    assert!(sym("buch").contains('x'));
    assert!(sym("mich").contains('\u{00E7}'));
    assert!(sym("auch").contains('x'));
    assert!(sym("euch").contains('\u{00E7}'));
}

#[test]
fn a41_de_ig_ending() {
    assert!(sym("könig").ends_with("\u{026A}\u{00E7}"));
    assert!(sym("ewig").ends_with("\u{026A}\u{00E7}"));
    // before a vowel it is g
    assert!(sym("wichtigen").contains('\u{0261}'));
}

#[test]
fn a41_de_umlaut_vowels() {
    assert!(sym("schön").contains("\u{00F8}\u{02D0}"));
    assert!(sym("hölle").contains('\u{0153}'));
    assert!(sym("müde").contains("y\u{02D0}"));
    assert!(sym("fünf").contains('\u{028F}'));
    assert!(sym("käse").contains("\u{025B}\u{02D0}"));
    assert!(sym("bäcker").contains('\u{025B}'));
}

#[test]
fn a41_de_diphthongs_are_folded() {
    assert!(sym("zeit").contains('I'));
    assert!(sym("haus").contains('W'));
    assert!(sym("neun").contains('Y'));
    assert!(sym("häuser").contains('Y'));
    assert!(sym("mai").contains('I'));
}

#[test]
fn a41_de_affricates() {
    assert!(sym("zahl").starts_with('\u{02A6}'));
    assert!(sym("katze").contains('\u{02A6}'));
    assert!(sym("deutsch").ends_with('\u{02A7}'));
    assert!(sym("pferd").starts_with("pf"));
}

#[test]
fn a41_de_umlaut_composition_forms_are_equal() {
    // a + combining diaeresis equals the composed letter
    let a = normalize("scho\u{0308}n");
    let b = normalize("schön");
    assert_eq!(a, b);
    assert_eq!(a, "schön");
}

#[test]
fn a41_de_uppercase_input_is_lowercased() {
    assert_eq!(normalize("DAS HAUS"), "das haus");
    assert_eq!(normalize("GROSS"), "gross");
}

// ---------------------------------------------------------------------------------------------
// numbers
// ---------------------------------------------------------------------------------------------

#[test]
fn a41_de_numbers_cardinals() {
    let cases: &[(u128, &str)] = &[
        (0, "null"),
        (1, "eins"),
        (2, "zwei"),
        (11, "elf"),
        (12, "zwölf"),
        (13, "dreizehn"),
        (16, "sechzehn"),
        (17, "siebzehn"),
        (20, "zwanzig"),
        (21, "einundzwanzig"),
        (30, "dreißig"),
        (99, "neunundneunzig"),
        (100, "hundert"),
        (101, "hunderteins"),
        (110, "hundertzehn"),
        (200, "zweihundert"),
        (999, "neunhundertneunundneunzig"),
        (1000, "eintausend"),
        (1001, "eintausendeins"),
        (1100, "eintausendeinhundert"),
        (2000, "zweitausend"),
        (12345, "zwölftausenddreihundertfünfundvierzig"),
        (100000, "einhunderttausend"),
        (999999, "neunhundertneunundneunzigtausendneunhundertneunundneunzig"),
        (1_000_000, "eine Million"),
        (2_000_000, "zwei Millionen"),
        (1_000_001, "eine Million eins"),
        (21_000_000, "einundzwanzig Millionen"),
        (1_000_000_000, "eine Milliarde"),
        (1_000_000_000_000, "eine Billion"),
        (1_000_000_000_000_000, "eine Billiarde"),
        (123_456_789, "einhundertdreiundzwanzig Millionen vierhundertsechsundfünfzigtausendsiebenhundertneunundachtzig"),
    ];
    for (n, want) in cases {
        assert_eq!(num::cardinal(*n, "eins"), *want, "{}", n);
    }
}

#[test]
fn a41_de_numbers_one_forms() {
    assert_eq!(num::cardinal(1, "ein"), "ein");
    assert_eq!(num::cardinal(1, "eine"), "eine");
    assert_eq!(num::cardinal(101, "eine"), "hunderteine");
    assert_eq!(num::cardinal(21, "eine"), "einundzwanzig");
}

#[test]
fn a41_de_numbers_limit() {
    assert_eq!(num::cardinal(num::CARDINAL_LIMIT, "eins"), "");
    assert_eq!(num::cardinal(u128::MAX, "eins"), "");
    assert!(!num::cardinal(num::CARDINAL_LIMIT - 1, "eins").is_empty());
}

#[test]
fn a41_de_numbers_years() {
    assert_eq!(num::year_words(1999), "neunzehnhundertneunundneunzig");
    assert_eq!(num::year_words(1900), "neunzehnhundert");
    assert_eq!(num::year_words(1100), "elfhundert");
    assert_eq!(num::year_words(2026), "zweitausendsechsundzwanzig");
    assert_eq!(num::year_words(1066), "eintausendsechsundsechzig");
}

#[test]
fn a41_de_numbers_ordinals() {
    assert_eq!(num::ordinal_word(1, "e"), "erste");
    assert_eq!(num::ordinal_word(2, "e"), "zweite");
    assert_eq!(num::ordinal_word(3, "e"), "dritte");
    assert_eq!(num::ordinal_word(7, "e"), "siebte");
    assert_eq!(num::ordinal_word(8, "e"), "achte");
    assert_eq!(num::ordinal_word(19, "e"), "neunzehnte");
    assert_eq!(num::ordinal_word(20, "e"), "zwanzigste");
    assert_eq!(num::ordinal_word(21, "e"), "einundzwanzigste");
    assert_eq!(num::ordinal_word(100, "e"), "hundertste");
    assert_eq!(num::ordinal_word(101, "e"), "hunderterste");
    assert_eq!(num::ordinal_word(1000, "e"), "eintausendste");
    assert_eq!(num::ordinal_word(3, "en"), "dritten");
    assert_eq!(num::ordinal_word(3, "er"), "dritter");
}

#[test]
fn a41_de_numbers_digits() {
    assert_eq!(num::digit_words("0815"), "null acht eins fünf");
    assert_eq!(num::digit_words(""), "");
    assert_eq!(num::digit_words("a1b"), "eins");
}

#[test]
fn a41_de_numbers_fractions() {
    assert_eq!(num::denominator_word(2, false), Some("halb"));
    assert_eq!(num::denominator_word(4, false), Some("viertel"));
    assert_eq!(num::denominator_word(11, false), None);
}

// ---------------------------------------------------------------------------------------------
// normalisation
// ---------------------------------------------------------------------------------------------

const NORM_TABLE: &[(&str, &str)] = &[
    ("0", "null"),
    ("1", "eins"),
    ("2", "zwei"),
    ("12", "zwölf"),
    ("21", "einundzwanzig"),
    ("100", "hundert"),
    ("101", "hunderteins"),
    ("123", "hundertdreiundzwanzig"),
    ("1000", "eintausend"),
    ("1001", "eintausendeins"),
    ("2026", "zweitausendsechsundzwanzig"),
    ("12345", "zwölftausenddreihundertfünfundvierzig"),
    ("1.000.000", "eine million"),
    ("2.000.000", "zwei millionen"),
    ("1000000000000", "eine billion"),
    ("-5", "minus fünf"),
    ("3,5", "drei komma fünf"),
    ("0,25", "null komma zwei fünf"),
    ("1.234", "eintausendzweihundertvierunddreißig"),
    ("1.234,56", "eintausendzweihundertvierunddreißig komma fünf sechs"),
    ("3.5", "drei komma fünf"),
    ("10 %", "zehn prozent"),
    ("50%", "fünfzig prozent"),
    ("1%", "ein prozent"),
    ("2,5 %", "zwei komma fünf prozent"),
    ("5 €", "fünf euro"),
    ("5,50 €", "fünf euro fünfzig"),
    ("0,99 €", "neunundneunzig cent"),
    ("1 €", "ein euro"),
    ("€5", "fünf euro"),
    ("12,00 €", "zwölf euro"),
    ("$10", "zehn dollar"),
    ("10:30", "zehn uhr dreißig"),
    ("10:00", "zehn uhr"),
    ("10:30 Uhr", "zehn uhr dreißig"),
    ("1:05", "ein uhr fünf"),
    ("3:2", "drei zu zwei"),
    ("31.12.2026", "einunddreißigste dezember zweitausendsechsundzwanzig"),
    ("am 3. Mai", "am dritten mai"),
    ("der 1. Platz", "der erste platz"),
    ("3. Mai 1999", "dritte mai neunzehnhundertneunundneunzig"),
    ("1.5.2026", "erste mai zweitausendsechsundzwanzig"),
    ("vom 1.5.2026", "vom ersten mai zweitausendsechsundzwanzig"),
    ("1999", "eintausendneunhundertneunundneunzig"),
    ("im Jahr 1999", "im jahr neunzehnhundertneunundneunzig"),
    ("Tel. 030 123456", "telefon null drei null eins zwei drei vier fünf sechs"),
    ("+49 30 123456", "plus vier neun drei null eins zwei drei vier fünf sechs"),
    ("0176 1234567", "null eins sieben sechs eins zwei drei vier fünf sechs sieben"),
    ("10-20", "zehn bis zwanzig"),
    ("1/2", "ein halb"),
    ("3/4", "drei viertel"),
    ("5 km", "fünf kilometer"),
    ("1 km", "ein kilometer"),
    ("1 h", "eine stunde"),
    ("2 h", "zwei stunden"),
    ("100 km/h", "hundert kilometer pro stunde"),
    ("20 °C", "zwanzig grad celsius"),
    ("5 m²", "fünf quadratmeter"),
    ("-5 °C", "minus fünf grad celsius"),
    ("1 Katze", "eine katze"),
    ("1 Hund", "ein hund"),
    ("1 und 2", "eins und zwei"),
    ("21 Jahre", "einundzwanzig jahre"),
    ("Seite 5.", "seite fünf."),
    ("Das ist z. B. gut.", "das ist zum beispiel gut."),
    ("Äpfel, Birnen usw.", "äpfel, birnen und so weiter."),
    ("Dr. Müller", "doktor müller"),
    ("ca. 5 kg", "zirka fünf kilogramm"),
    ("bzw. und", "beziehungsweise und"),
    ("USA", "u ess a"),
    ("BMW", "be emm we"),
    ("NATO", "nato"),
    ("www.exemplo.invalid", "we we we punkt exemplo punkt invalid"),
    ("user\u{40}exemplo.invalid", "user ät exemplo punkt invalid"),
    ("https://www.exemplo.invalid/pfad", "we we we punkt exemplo punkt invalid schrägstrich pfad"),
    ("e-mail", "email"),
    ("Rhein-Main", "rhein main"),
    ("geht's", "geht es"),
    ("Hallo, Welt!", "hallo, welt!"),
    ("\u{201e}Hallo\u{201c}", "hallo"),
    ("a\nb", "a\nb"),
    ("Straße", "straße"),
    ("Das kostet 5,50 €.", "das kostet fünf euro fünfzig."),
    ("(Test)", ", test,"),
    ("a & b", "a und b"),
    ("50 % + 5", "fünfzig prozent plus fünf"),
];

#[test]
fn a41_de_normalize_table() {
    let mut bad: Vec<String> = Vec::new();
    for (inp, want) in NORM_TABLE {
        let got = normalize(inp);
        if got != *want {
            bad.push(format!("  {:?}: got {:?}, expected {:?}", inp, got, want));
        }
    }
    assert!(bad.is_empty(), "{} of {} differ:\n{}", bad.len(), NORM_TABLE.len(), bad.join("\n"));
}

#[test]
fn a41_de_normalize_is_idempotent() {
    for (inp, _) in NORM_TABLE {
        let once = normalize(inp);
        let twice = normalize(&once);
        assert_eq!(once, twice, "{:?}", inp);
    }
}

#[test]
fn a41_de_normalize_output_alphabet() {
    for (inp, _) in NORM_TABLE {
        for c in normalize(inp).chars() {
            let ok = super::de_norm::is_letter(c) || matches!(c, ' ' | ',' | ';' | ':' | '.' | '?' | '!' | '\n' | '\u{2014}');
            assert!(ok, "{:?}: character {:?} in the output", inp, c);
        }
    }
}

#[test]
fn a41_de_normalize_dashes_and_pauses() {
    assert_eq!(normalize("a - b"), "a \u{2014} b");
    assert_eq!(normalize("a \u{2013} b"), "a \u{2014} b");
    assert_eq!(normalize("Was? Nein!"), "was? nein!");
    assert_eq!(normalize("a;b"), "a; b");
    assert_eq!(normalize("Ende..."), "ende.");
}

#[test]
fn a41_de_normalize_decades() {
    assert_eq!(normalize("die 90er"), "die neunziger");
    assert_eq!(normalize("die 1990er"), "die neunzehnhundertneunziger");
}

#[test]
fn a41_de_normalize_big_numbers_do_not_panic() {
    let long = "9".repeat(60);
    let _ = normalize(&long);
    let _ = normalize("99999999999999999999999999");
    let _ = normalize("1.000.000.000.000.000.000.000");
    let _ = normalize("123456789012345678901234567890,5");
    assert!(!normalize("999999999999999999").is_empty());
}

#[test]
fn a41_de_normalize_leading_zeros_are_read_digit_by_digit() {
    assert_eq!(normalize("007"), "null null sieben");
    assert_eq!(normalize("0815"), "null acht eins fünf");
}

// ---------------------------------------------------------------------------------------------
// sentences, pauses
// ---------------------------------------------------------------------------------------------

fn sentence(text: &str) -> String {
    to_model_symbols_de(&g2p(text))
}

#[test]
fn a41_de_sentences() {
    let cases: &[(&str, &str)] = &[
        ("Das ist ein Haus.", "das 1st 'In h'Ws."),
        ("Guten Morgen!", "g'u:t@n m'O6g@n!"),
        ("Wie geht es dir?", "v'i: g'e:t Es di:6?"),
        ("Ich liebe dich.", "1C l'i:b@ d1C."),
        ("Der Hund ist groß, aber nicht alt.", "dE6 h'Unt 1st gR'o:s, a:b6 n1Ct 'alt."),
        ("Um 10:30 Uhr", "Um T'e:n 'u:6 dR'Is1C"),
        ("Heute ist der 3. Mai.", "h'Yt@ 1st dE6 dR'1t@ m'I."),
        ("Ich habe 21 Katzen.", "1C h'a:b@ 'InUntTv`anT1C k'aT@n."),
    ];
    for (text, want) in cases {
        assert_eq!(sentence(text), d(want), "{}", text);
    }
}

#[test]
fn a41_de_pauses() {
    let segs = g2p("Ja, nein. Wirklich? Ja! Gut\nOk");
    let kinds: Vec<PauseKind> = segs.iter().filter_map(|s| if let Seg::Pause(k) = s { Some(*k) } else { None }).collect();
    assert_eq!(kinds, vec![PauseKind::Comma, PauseKind::Period, PauseKind::Question, PauseKind::Exclamation, PauseKind::Paragraph]);
}

#[test]
fn a41_de_no_pause_before_the_first_word_and_no_double_pause() {
    let segs = g2p(", , Hallo,, Welt");
    assert!(matches!(segs.first(), Some(Seg::Word { .. })));
    let pauses = segs.iter().filter(|s| matches!(s, Seg::Pause(_))).count();
    assert_eq!(pauses, 1);
}

#[test]
fn a41_de_dash_is_a_pause() {
    let segs = g2p("eins \u{2014} zwei");
    assert!(segs.iter().any(|s| matches!(s, Seg::Pause(PauseKind::Dash))));
    assert!(to_model_symbols_de(&segs).contains('\u{2014}'));
}

#[test]
fn a41_de_words_are_separated_by_one_space() {
    let s = sentence("das   ist\t\tgut");
    assert!(!s.contains("  "));
    assert_eq!(s.split(' ').count(), 3);
}

#[test]
fn a41_de_hyphen_splits_words() {
    let segs = g2p("Baden-Württemberg");
    let words = segs.iter().filter(|s| matches!(s, Seg::Word { .. })).count();
    assert_eq!(words, 2);
}

#[test]
fn a41_de_spelled_words() {
    // a word without a vowel is spelled by the names of its letters (one word)
    assert_eq!(sentence("bmw"), d("b`e:`Emv'e:"));
    let segs = g2p("pkw");
    assert_eq!(segs.len(), 1);
    assert_eq!(spell("pkw").len(), word_phones_len_of_spelled("pkw"));
    // lone letters of a word
    assert_eq!(sentence("USA"), sentence("u ess a"));
}

fn word_phones_len_of_spelled(s: &str) -> usize {
    spell(s).len()
}

#[test]
fn a41_de_segments_carry_the_word_text() {
    let segs = g2p("Hallo Welt");
    match &segs[0] {
        Seg::Word { text, phones } => {
            assert_eq!(text, "hallo");
            assert!(!phones.is_empty());
        }
        _ => panic!("not a word"),
    }
}

// ---------------------------------------------------------------------------------------------
// limits, robustness
// ---------------------------------------------------------------------------------------------

#[test]
fn a41_de_text_too_long_is_refused() {
    let text = "a ".repeat(MAX_TEXT_CHARS / 2 + 1);
    assert!(text.chars().count() > MAX_TEXT_CHARS);
    assert_eq!(try_normalize(&text), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&text).err(), Some(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&text), "");
    assert!(g2p(&text).is_empty());
}

#[test]
fn a41_de_nasty_inputs_do_not_panic() {
    let mut inputs: Vec<String> = vec![
        String::new(),
        " ".to_string(),
        "\n\n\n".to_string(),
        "...".to_string(),
        ",,,;;;:::".to_string(),
        "?!?!".to_string(),
        "-".to_string(),
        "+".to_string(),
        "--".to_string(),
        "\u{2014}".to_string(),
        "1-".to_string(),
        "-1".to_string(),
        "1,".to_string(),
        ",1".to_string(),
        "1,2,3,4".to_string(),
        "1.2.3.4.5.6".to_string(),
        "1/0".to_string(),
        "0/0".to_string(),
        "00:00:00".to_string(),
        "99:99".to_string(),
        "0:0".to_string(),
        ":".to_string(),
        "99.99.99".to_string(),
        "32.13.2026".to_string(),
        "0.0.0".to_string(),
        "1. ".to_string(),
        "1.".to_string(),
        "http://".to_string(),
        "www.".to_string(),
        "@".to_string(),
        "a\u{40}b.c".to_string(),
        "\u{40}\u{40}\u{40}".to_string(),
        "12345678901234567890 €".to_string(),
        " €".to_string(),
        "€ €".to_string(),
        "€".to_string(),
        "%".to_string(),
        "° ° °".to_string(),
        "m² m³".to_string(),
        "5 m".to_string(),
        "5 km/".to_string(),
        "5 km/x".to_string(),
        "z. B.".to_string(),
        "z.".to_string(),
        "u.s.w.u.s.w.u.s.w.".to_string(),
        "'s".to_string(),
        "a's's".to_string(),
        "ß".to_string(),
        "ßßßß".to_string(),
        "ä".to_string(),
        "\u{0308}".to_string(),
        "e\u{0301}\u{0301}".to_string(),
        "😀 emoji 😀".to_string(),
        "中文 日本語 русский العربية".to_string(),
        "ǅ ǈ ǋ".to_string(),
        "a".repeat(20_000),
        "ab ".repeat(5_000),
        "1".repeat(5_000),
        "1.".repeat(3_000),
        "1,".repeat(3_000),
        "1:".repeat(3_000),
        "1/".repeat(3_000),
        "1-".repeat(3_000),
        "+1 ".repeat(3_000),
        "a.".repeat(5_000),
        "z. B. ".repeat(2_000),
        "(".repeat(5_000),
        "-1 ".repeat(5_000),
        "straßenbahnhaltestellenhausmeisterwohnungsschlüssel".to_string(),
        "aufgabenhausaufgabenhausaufgabenhausaufgabenhausaufgaben".to_string(),
    ];
    // every code point below U+0300 once, and a deterministic soup of letters and signs
    let mut all = String::new();
    for cp in 0u32..0x300 {
        if let Some(c) = char::from_u32(cp) {
            all.push(c);
        }
    }
    inputs.push(all);
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyzäöüß ABCXYZÄÖÜ0123456789.,;:!?-+/%€$°²\n ".chars().collect();
    let mut state: u64 = 0x1234_5678_9abc_def1;
    let mut soup = String::new();
    for _ in 0..20_000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        soup.push(alphabet[((state >> 33) as usize) % alphabet.len()]);
    }
    inputs.push(soup);
    for t in &inputs {
        let n = normalize(t);
        let segs = g2p(t);
        let s = to_model_symbols_de(&segs);
        let _ = (n, s);
    }
}

#[test]
fn a41_de_empty_and_punctuation_only() {
    assert_eq!(normalize(""), "");
    assert!(g2p("").is_empty());
    assert!(g2p("   ").is_empty());
    assert!(g2p("...").is_empty());
    assert_eq!(to_model_symbols_de(&[]), "");
}

#[test]
fn a41_de_processing_time_is_linear_enough() {
    // 150 000 characters of words and numbers must not take quadratic time (a quadratic one would not finish)
    let text = "Das ist ein Haus mit 12 Fenstern, 3,5 Metern und 1.234 € Miete. ".repeat(2_300);
    assert!(text.chars().count() < MAX_TEXT_CHARS);
    let segs = g2p(&text);
    assert!(segs.len() > 10_000);
}

// ---------------------------------------------------------------------------------------------
// the vocabulary, the lexicon, the tables
// ---------------------------------------------------------------------------------------------

#[test]
fn a41_de_every_output_symbol_is_in_the_vocabulary() {
    let mut texts: Vec<String> = Vec::new();
    let all: [&[Case]; 8] = [CH, SCH_SP_ST, LENGTH, DEVOICING, S_Z, FOREIGN_LETTERS, PREFIX_SUFFIX_COMPOUND, LEXICON];
    for g in all {
        for (w, _) in g {
            texts.push((*w).to_string());
        }
    }
    for (inp, _) in NORM_TABLE {
        texts.push((*inp).to_string());
    }
    for (w, _) in lex_entries() {
        texts.push(w.clone());
    }
    for t in texts {
        for c in sentence(&t).chars() {
            assert!(VOCAB.contains(c), "{:?}: symbol {:?} (U+{:04X}) is not in the vocabulary", t, c, c as u32);
        }
    }
}

#[test]
fn a41_de_every_phone_of_the_inventory_maps_into_the_vocabulary() {
    for (name, p) in DE_ASCII {
        let s = word_symbols_de(&[*p]);
        for c in s.chars() {
            assert!(VOCAB.contains(c), "phone {} -> {:?}: symbol U+{:04X} not in the vocabulary", name, s, c as u32);
        }
    }
}

#[test]
fn a41_de_ascii_table_is_a_bijection() {
    for (i, (n, p)) in DE_ASCII.iter().enumerate() {
        assert_eq!(from_ascii_de(n), Some(*p));
        assert_eq!(ascii_name_de(*p), *n);
        for (m, q) in DE_ASCII.iter().skip(i + 1) {
            assert_ne!(n, m, "duplicate name");
            assert_ne!(p, q, "duplicate phone {}", n);
        }
    }
    assert_eq!(from_ascii_de("nonsense"), None);
    assert_eq!(ascii_string_de(&[ph_de::A, ph_de::STRESS, ph_de::SH]), "a ' S");
}

#[test]
fn a41_de_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 150, "only {} entries", lex_len());
}

#[test]
fn a41_de_lexicon_marks_are_before_vowels_and_at_most_one_primary() {
    for (w, phones) in lex_entries() {
        let primaries = phones.iter().filter(|&&p| p == ph_de::STRESS).count();
        assert!(primaries <= 1, "{}: {} primary marks", w, primaries);
        for (k, &p) in phones.iter().enumerate() {
            if p == ph_de::STRESS || p == ph_de::STRESS2 {
                assert!(k + 1 < phones.len() && is_vowel_phone(phones[k + 1]), "{}: a mark that is not before a vowel", w);
            }
        }
        assert!(w.chars().all(|c| c.is_ascii_lowercase() || matches!(c, 'ä' | 'ö' | 'ü' | 'ß')), "{}: not lowercase letters", w);
    }
}

#[test]
fn a41_de_lexicon_wins_over_the_rules() {
    // `der` by the rules would carry a stress mark and a long vowel
    let by_lex = word_phones("der");
    assert!(!by_lex.contains(&ph_de::STRESS));
    assert_eq!(word_phones("hoch").iter().filter(|&&p| p == ph_de::OO).count(), 1);
}

#[test]
fn a41_de_unknown_letters_give_no_phones() {
    assert!(word_phones("").is_empty());
    assert!(word_phones("123").is_empty());
    assert!(word_phones("-").is_empty());
}

#[test]
fn a41_de_symbols_fold_diphthongs_and_move_marks() {
    let ph = |s: &str| -> Vec<Phone> { super::de_rules::ascii_phones(s) };
    assert_eq!(word_symbols_de(&ph("k aI")), "kI");
    assert_eq!(word_symbols_de(&ph("h aU s")), "hWs");
    assert_eq!(word_symbols_de(&ph("n OI n")), "nYn");
    // a mark before the onset moves to the vowel
    assert_eq!(word_symbols_de(&ph("' h aU s")), "h\u{02C8}Ws");
    assert_eq!(word_symbols_de(&ph("b , a: m")), "b\u{02CC}a\u{02D0}m");
    // a mark with no vowel after it disappears
    assert_eq!(word_symbols_de(&ph("p f '")), "pf");
}

#[test]
fn a41_de_symbols_for_the_affricates_and_vocalised_r() {
    let ph = |s: &str| -> Vec<Phone> { super::de_rules::ascii_phones(s) };
    assert_eq!(word_symbols_de(&ph("ts a: l")), "\u{02A6}a\u{02D0}l");
    assert_eq!(word_symbols_de(&ph("d OI tS")), "dY\u{02A7}");
    assert_eq!(word_symbols_de(&ph("g u: t")), "\u{0261}u\u{02D0}t");
    assert_eq!(word_symbols_de(&ph("v a: 6")), "va\u{02D0}\u{0250}");
    assert_eq!(word_symbols_de(&ph("R o: t")), "\u{0281}o\u{02D0}t");
}

#[test]
fn a41_de_model_symbols_of_pauses() {
    let segs = vec![
        Seg::Word { text: "a".to_string(), phones: vec![ph_de::A] },
        Seg::Pause(PauseKind::Comma),
        Seg::Word { text: "b".to_string(), phones: vec![ph_de::B] },
        Seg::Pause(PauseKind::Paragraph),
        Seg::Pause(PauseKind::Dash),
    ];
    assert_eq!(to_model_symbols_de(&segs), "a, b.\u{2014}");
}

#[test]
fn a41_de_front_end_example_matches_the_pipeline() {
    // the FrontEnd of de_front.rs does exactly this: try_normalize, g2p_text, to_model_symbols_de
    let norm = try_normalize("Das Haus kostet 1 Million Euro.").unwrap();
    let segs = g2p_text(&norm).unwrap();
    let out = to_model_symbols_de(&segs);
    assert!(out.ends_with('.'));
    assert!(out.contains(' '));
    assert_eq!(norm, "das haus kostet eine million euro.");
}
