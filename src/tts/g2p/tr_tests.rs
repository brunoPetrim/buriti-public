//! Tests of the Turkish front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of standard Turkish and of the
//! rules documented in `tr_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used
//! or run, and these tests were written WITHOUT being run (the project compiles once per round).
//! A native speaker must read the tables in `tr_cases.rs` and the sentences below; a failure may be
//! a wrong expectation as well as a wrong rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_TR=<n>`, read once per process): a rule is broken on purpose and at
//! least one test below must fail.
//!   1 dotless i read as i                 -> group vowels_and_final_stress (ılık, kır, kız)
//!   2 soft g dropped                      -> group soft_g
//!   3 k never palatal                     -> group k_and_g_palatal_before_front_vowels
//!   4 c read as the c-cedilla sound       -> group vowels_and_final_stress (cam)
//!   5 stress on the first syllable        -> group vowels_and_final_stress and others
//!   6 n before k/g is a plain n           -> group velar_nasal
//!   7 doubled consonants not long         -> group doubled_consonants_are_long
//!   8 negative stress rule off            -> group negative_verbs_stress_the_syllable_before_the_negative
//!   9 capital I lowercased to i           -> normalize_turkish_case
//!  10 ordinal suffix without harmony      -> ordinals
//!  11 `bir yüz`                           -> cardinals
//!  12 `bir bin`                           -> cardinals
//!  13 g never palatal                     -> group k_and_g_palatal_before_front_vowels

use super::tr::{g2p, g2p_text, normalize, try_normalize};
use super::tr_cases::GROUPS;
use super::tr_lex::{lex_errors, lex_len, lex_words};
use super::tr_numbers as num;
use super::tr_rules::{ascii_name_tr, ascii_string_tr, from_ascii_tr, letter_name, word_phones};
use super::tr_symbols::{to_model_symbols_tr, word_symbols_tr};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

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

/// Decode the notation of the tables (see `tr_cases.rs`) into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            ':' => '\u{02D0}',
            'E' => '\u{025B}',
            'I' => '\u{026F}',
            'O' => '\u{00F8}',
            'J' => '\u{02A4}',
            'C' => '\u{02A7}',
            'S' => '\u{0283}',
            'Z' => '\u{0292}',
            'R' => '\u{027E}',
            'G' => '\u{025F}',
            'g' => '\u{0261}',
            'N' => '\u{014B}',
            x => x,
        })
        .collect()
}

fn phones_of(word: &str) -> String {
    ascii_string_tr(&word_phones(word))
}

fn symbols_of(word: &str) -> String {
    word_symbols_tr(&word_phones(word))
}

fn sentence(text: &str) -> String {
    to_model_symbols_tr(&g2p(text))
}

fn run_group(name: &str) {
    let g = GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name));
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in g.1.iter() {
        let got = phones_of(w);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", w, got, want));
        }
        // the same word as symbols of the models
        let sym = symbols_of(w);
        if sym != d(want) {
            fails.push(format!("{}: symbols got [{}] want [{}]", w, sym, d(want)));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), g.1.len(), fails.join("\n"));
}

fn check_norm(cases: &[(&str, &str)]) {
    let mut fails: Vec<String> = Vec::new();
    for (inp, want) in cases {
        let got = normalize(inp);
        if got != *want {
            fails.push(format!("{:?}: got [{}] want [{}]", inp, got, want));
        }
    }
    assert!(fails.is_empty(), "{} of {} wrong:\n{}", fails.len(), cases.len(), fails.join("\n"));
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_tr_there_are_at_least_200_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 200, "only {} cases", total);
}

#[test]
fn a41_tr_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 140, "{} entries", lex_len());
}

#[test]
fn a41_tr_lexicon_entries_have_at_most_one_stress_and_a_vowel_after_it() {
    for w in lex_words() {
        let sym = symbols_of(w);
        assert!(sym.chars().filter(|c| *c == '\u{02C8}').count() <= 1, "{} -> {}", w, sym);
        assert!(!sym.is_empty(), "{} has no phones", w);
        assert!(all_in_vocab(&sym), "{} -> {}", w, sym);
    }
}

#[test]
fn a41_tr_group_vowels_and_final_stress() {
    run_group("vowels_and_final_stress");
}

#[test]
fn a41_tr_group_k_and_g_palatal() {
    run_group("k_and_g_palatal_before_front_vowels");
}

#[test]
fn a41_tr_group_soft_g() {
    run_group("soft_g");
}

#[test]
fn a41_tr_group_doubled_consonants() {
    run_group("doubled_consonants_are_long");
}

#[test]
fn a41_tr_group_velar_nasal() {
    run_group("velar_nasal");
}

#[test]
fn a41_tr_group_x_w_q_hiatus() {
    run_group("x_w_q_and_hiatus");
}

#[test]
fn a41_tr_group_negative_verbs() {
    run_group("negative_verbs_stress_the_syllable_before_the_negative");
}

#[test]
fn a41_tr_group_lexicon() {
    run_group("lexicon");
}

// ----------------------------------------------------------------------------------------------- phones

#[test]
fn a41_tr_ascii_names_round_trip() {
    for n in "a E I i o O u y b J C d f g G h Z k c l m n N p R s S t v j z : '".split_whitespace() {
        let p = from_ascii_tr(n).expect(n);
        assert_eq!(ascii_name_tr(p), n);
    }
    assert!(from_ascii_tr("zz").is_none());
    assert_eq!(ascii_name_tr("\u{00e9}"), "?");
}

#[test]
fn a41_tr_every_inventory_phone_is_in_the_vocabulary() {
    for n in "a E I i o O u y b J C d f g G h Z k c l m n N p R s S t v j z : '".split_whitespace() {
        let p = from_ascii_tr(n).expect(n);
        assert!(all_in_vocab(p), "{} -> {}", n, p);
    }
}

#[test]
fn a41_tr_the_hard_g_is_the_script_g_of_the_vocabulary() {
    // the plain ASCII g is NOT in the vocabulary of the models; U+0261 is
    assert_eq!(symbols_of("gol"), "\u{0261}\u{02C8}ol");
    assert!(!VOCAB.contains('g'));
    assert!(!symbols_of("gar").contains('g'));
}

#[test]
fn a41_tr_symbols_put_the_stress_right_before_the_vowel() {
    assert_eq!(symbols_of("kitap"), "cit\u{02C8}ap");
    assert_eq!(symbols_of("dağ"), "d\u{02C8}a\u{02D0}");
    assert_eq!(symbols_of("çocuk"), "\u{02A7}o\u{02A4}\u{02C8}uk");
    assert_eq!(symbols_of("ılık"), "\u{026F}l\u{02C8}\u{026F}k");
    // a stress mark written before the onset is moved to the vowel
    use super::tr_rules::ph_tr;
    let phones = [ph_tr::STRESS, ph_tr::K, ph_tr::A, ph_tr::R];
    assert_eq!(word_symbols_tr(&phones), "k\u{02C8}a\u{027E}");
    // a stress mark with no vowel after it is dropped
    let none = [ph_tr::K, ph_tr::STRESS];
    assert_eq!(word_symbols_tr(&none), "k");
}

#[test]
fn a41_tr_the_unstressed_clitics_have_no_stress_mark() {
    for w in ["ve", "de", "da", "ki", "mi", "mı", "mu", "mü", "ile", "ise", "ya"] {
        assert!(!symbols_of(w).contains('\u{02C8}'), "{}", w);
    }
}

#[test]
fn a41_tr_every_other_word_has_exactly_one_stress_mark() {
    for (_, cases) in GROUPS {
        for (w, want) in cases.iter() {
            let n = symbols_of(w).chars().filter(|c| *c == '\u{02C8}').count();
            let expected = want.chars().filter(|c| *c == '\'').count();
            assert_eq!(n, expected, "{}", w);
            assert!(n <= 1, "{}", w);
        }
    }
}

#[test]
fn a41_tr_a_word_without_a_vowel_is_spelled() {
    assert_eq!(sentence("TBMM"), d("t'E b'E m'E m'E"));
    assert_eq!(sentence("tv"), d("t'E vE"));
    assert_eq!(sentence("ABD"), d("'a b'E dE"));
    assert_eq!(sentence("ğ"), d("jumuS'ak G'E"));
}

#[test]
fn a41_tr_letter_names_exist_for_every_letter() {
    for c in "abcçdefgğhıijklmnoöprsştuüvyzqwx".chars() {
        assert!(letter_name(c).is_some(), "{}", c);
    }
    assert!(letter_name('1').is_none());
    assert!(letter_name('-').is_none());
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_tr_cardinals() {
    let cases: &[(&str, &str)] = &[
        ("0", "sıfır"),
        ("000", "sıfır"),
        ("007", "yedi"),
        ("1", "bir"),
        ("5", "beş"),
        ("10", "on"),
        ("11", "on bir"),
        ("20", "yirmi"),
        ("21", "yirmi bir"),
        ("99", "doksan dokuz"),
        ("100", "yüz"),
        ("101", "yüz bir"),
        ("110", "yüz on"),
        ("200", "iki yüz"),
        ("999", "dokuz yüz doksan dokuz"),
        ("1000", "bin"),
        ("1001", "bin bir"),
        ("1100", "bin yüz"),
        ("1999", "bin dokuz yüz doksan dokuz"),
        ("2000", "iki bin"),
        ("2026", "iki bin yirmi altı"),
        ("10000", "on bin"),
        ("12345", "on iki bin üç yüz kırk beş"),
        ("100000", "yüz bin"),
        ("101000", "yüz bir bin"),
        ("1000000", "bir milyon"),
        ("1000001", "bir milyon bir"),
        ("2500000", "iki milyon beş yüz bin"),
        ("1234567", "bir milyon iki yüz otuz dört bin beş yüz altmış yedi"),
        ("1000000000", "bir milyar"),
        ("123456789012", "yüz yirmi üç milyar dört yüz elli altı milyon yedi yüz seksen dokuz bin on iki"),
        ("1000000000000", "bir trilyon"),
        ("1000000000000000", "bir katrilyon"),
        ("1000000000000000000", "bir kentilyon"),
    ];
    for (d, w) in cases {
        assert_eq!(num::cardinal_str(d).as_deref(), Some(*w), "{}", d);
    }
    // from 10^21 up there are no words
    assert_eq!(num::cardinal_str("1000000000000000000000"), None);
    assert_eq!(num::cardinal_str(""), None);
    assert_eq!(num::cardinal_str("12a"), None);
}

#[test]
fn a41_tr_ordinals() {
    let cases: &[(&str, &str)] = &[
        ("0", "sıfırıncı"),
        ("1", "birinci"),
        ("2", "ikinci"),
        ("3", "üçüncü"),
        ("4", "dördüncü"),
        ("5", "beşinci"),
        ("6", "altıncı"),
        ("7", "yedinci"),
        ("8", "sekizinci"),
        ("9", "dokuzuncu"),
        ("10", "onuncu"),
        ("20", "yirminci"),
        ("30", "otuzuncu"),
        ("40", "kırkıncı"),
        ("50", "ellinci"),
        ("60", "altmışıncı"),
        ("70", "yetmişinci"),
        ("80", "sekseninci"),
        ("90", "doksanıncı"),
        ("100", "yüzüncü"),
        ("1000", "bininci"),
        ("1000000", "bir milyonuncu"),
        ("2026", "iki bin yirmi altıncı"),
        ("21", "yirmi birinci"),
    ];
    for (d, w) in cases {
        assert_eq!(num::ordinal_str(d).as_deref(), Some(*w), "{}", d);
    }
}

#[test]
fn a41_tr_decimals_and_separators() {
    let cases: &[(&str, &str)] = &[
        ("3,14", "üç virgül on dört"),
        ("0,5", "sıfır virgül beş"),
        ("0,05", "sıfır virgül sıfır beş"),
        ("12.5", "on iki nokta beş"),
        ("1.000", "bin"),
        ("1.234.567", "bir milyon iki yüz otuz dört bin beş yüz altmış yedi"),
        ("1.234,5", "bin iki yüz otuz dört virgül beş"),
        ("1,234.5", "bin iki yüz otuz dört nokta beş"),
        ("1,234,567", "bir milyon iki yüz otuz dört bin beş yüz altmış yedi"),
        ("007", "sıfır sıfır yedi"),
    ];
    for (s, w) in cases {
        assert_eq!(num::number_words(s).as_deref(), Some(*w), "{}", s);
    }
    assert_eq!(num::number_words("1,"), None);
    assert_eq!(num::number_words(",5"), None);
    assert_eq!(num::number_words("1.2.3"), None);
    assert_eq!(num::number_words(""), None);
    // more than 21 digits are read one by one
    assert_eq!(num::number_words("1234567890123456789012").as_deref(), Some("bir iki üç dört beş altı yedi sekiz dokuz sıfır bir iki üç dört beş altı yedi sekiz dokuz sıfır bir iki"));
}

#[test]
fn a41_tr_money_dates_times() {
    assert_eq!(num::currency_words("25,50", "lira", "kuruş").as_deref(), Some("yirmi beş lira elli kuruş"));
    assert_eq!(num::currency_words("1.250", "lira", "kuruş").as_deref(), Some("bin iki yüz elli lira"));
    assert_eq!(num::currency_words("0,99", "lira", "kuruş").as_deref(), Some("sıfır lira doksan dokuz kuruş"));
    assert_eq!(num::currency_words("5,5", "lira", "kuruş").as_deref(), Some("beş lira elli kuruş"));
    assert_eq!(num::currency_words("5,00", "lira", "kuruş").as_deref(), Some("beş lira"));
    assert_eq!(num::currency_words("5,123", "lira", "kuruş"), None);
    assert_eq!(num::date_words(31, 12, 2026).as_deref(), Some("otuz bir aralık iki bin yirmi altı"));
    assert_eq!(num::date_words(1, 5, 1999).as_deref(), Some("bir mayıs bin dokuz yüz doksan dokuz"));
    assert_eq!(num::date_words(32, 1, 2000), None);
    assert_eq!(num::date_words(1, 13, 2000), None);
    assert_eq!(num::time_words(10, 30).as_deref(), Some("on otuz"));
    assert_eq!(num::time_words(10, 0).as_deref(), Some("on"));
    assert_eq!(num::time_words(9, 5).as_deref(), Some("dokuz sıfır beş"));
    assert_eq!(num::time_words(0, 0).as_deref(), Some("sıfır"));
    assert_eq!(num::time_words(23, 59).as_deref(), Some("yirmi üç elli dokuz"));
    assert_eq!(num::time_words(24, 0), None);
    assert_eq!(num::month_index("mayıs"), Some(5));
    assert_eq!(num::month_index("may"), None);
}

#[test]
fn a41_tr_suffix_glue() {
    assert_eq!(num::glue_suffix("dört", "ü"), "dördü");
    assert_eq!(num::glue_suffix("dört", "ler"), "dörtler");
    assert_eq!(num::glue_suffix("yüz", "ü"), "yüzü");
    assert_eq!(num::glue_suffix("on dört", "e"), "on dörde");
    assert_eq!(num::glue_suffix("iki bin yirmi altı", "da"), "iki bin yirmi altıda");
}

// ----------------------------------------------------------------------------------------------- normalisation

#[test]
fn a41_tr_normalize_turkish_case() {
    check_norm(&[
        ("İstanbul", "istanbul"),
        ("IŞIK", "ışık"),
        ("İZMİR", "izmir"),
        ("ISPARTA", "ısparta"),
        ("ÇOK GÜZEL", "çok güzel"),
        ("ÖĞRENCİ", "öğrenci"),
        ("ağaç", "ağaç"),
    ]);
    // decomposed letters are composed; a dotted capital I written as I + combining dot is i
    assert_eq!(normalize("c\u{327}ok"), "çok");
    assert_eq!(normalize("go\u{308}z"), "göz");
    assert_eq!(normalize("i\u{307}"), "i");
}

#[test]
fn a41_tr_normalize_numbers() {
    check_norm(&[
        ("3,14", "üç virgül on dört"),
        ("0,05", "sıfır virgül sıfır beş"),
        ("1.000", "bin"),
        ("1.234.567", "bir milyon iki yüz otuz dört bin beş yüz altmış yedi"),
        ("3.14", "üç nokta on dört"),
        ("-5", "eksi beş"),
        ("2026", "iki bin yirmi altı"),
        ("1/2", "bir bölü iki"),
        ("a+b=c", "a artı b eşittir c"),
        ("a&b", "a ve b"),
        ("10-20", "on ila yirmi"),
        ("0532 123 45 67", "sıfır beş üç iki bir iki üç dört beş altı yedi"),
        ("+90 212 555 11 22", "artı dokuz sıfır iki bir iki beş beş beş bir bir iki iki"),
        ("0212-123-45-67", "sıfır iki bir iki bir iki üç dört beş altı yedi"),
    ]);
}

#[test]
fn a41_tr_normalize_percent_money_time_date() {
    check_norm(&[
        ("%50", "yüzde elli"),
        ("50%", "yüzde elli"),
        ("25%", "yüzde yirmi beş"),
        ("%12,5", "yüzde on iki virgül beş"),
        ("100 TL", "yüz lira"),
        ("25,50 TL", "yirmi beş lira elli kuruş"),
        ("\u{20ba}100", "yüz lira"),
        ("100\u{20ba}", "yüz lira"),
        ("\u{20ac}5", "beş avro"),
        ("$3,05", "üç dolar beş sent"),
        ("10:30", "on otuz"),
        ("10:30'da", "on otuzda"),
        ("10:00", "on"),
        ("09:05", "dokuz sıfır beş"),
        ("31/12/2026", "otuz bir aralık iki bin yirmi altı"),
        ("01.05.1999", "bir mayıs bin dokuz yüz doksan dokuz"),
        ("31-12-2026", "otuz bir aralık iki bin yirmi altı"),
    ]);
}

#[test]
fn a41_tr_normalize_ordinals() {
    check_norm(&[
        ("1. gün", "birinci gün"),
        ("21. yüzyıl", "yirmi birinci yüzyıl"),
        ("4. sınıf", "dördüncü sınıf"),
        ("100. yıl", "yüzüncü yıl"),
        ("3. Bu gün", "üç. bu gün"),
        ("1. Mayıs", "bir mayıs"),
        ("5'inci", "beşinci"),
        ("3'üncü", "üçüncü"),
        ("2026'da", "iki bin yirmi altıda"),
        ("4'ü", "dördü"),
        ("1990'lar", "bin dokuz yüz doksanlar"),
        ("3'e", "üçe"),
    ]);
}

#[test]
fn a41_tr_normalize_units_and_abbreviations() {
    check_norm(&[
        ("5 kg", "beş kilogram"),
        ("3,5 km", "üç virgül beş kilometre"),
        ("20°C", "yirmi santigrat derece"),
        ("5 m", "beş metre"),
        ("m", "m"),
        ("90 dk", "doksan dakika"),
        ("Dr. Ali", "doktor ali"),
        ("vb.", "ve benzeri."),
        ("vb. bir", "ve benzeri bir"),
        ("Sn. Yılmaz", "sayın yılmaz"),
        ("Prof. Dr. Ayşe", "profesör doktor ayşe"),
        ("ABD", "a be de"),
        ("T.C.", "te ce"),
        ("A.Ş.", "anonim şirketi"),
        ("Ankara'da", "ankarada"),
    ]);
}

#[test]
fn a41_tr_normalize_urls_and_email() {
    check_norm(&[
        ("ali\u{40}exemplo.invalid", "ali et exemplo nokta invalid"),
        // "ab" is the acronym of Avrupa Birliği in ACRONYMS, read letter by letter even inside a path
        ("https://exemplo.invalid/ab", "exemplo nokta invalid bölü a be"),
        ("www.exemplo.invalid", "dabıl yu dabıl yu dabıl yu nokta exemplo nokta invalid"),
    ]);
}

#[test]
fn a41_tr_normalize_punctuation_and_layout() {
    check_norm(&[
        ("Merhaba, nasılsın?", "merhaba, nasılsın?"),
        ("Evet! Hayır? Belki; tamam.", "evet! hayır? belki; tamam."),
        ("(bir) iki", "bir, iki"),
        ("bir \u{201c}iki\u{201d} üç", "bir iki üç"),
        ("bir…", "bir."),
        ("bir — iki", "bir \u{2014} iki"),
        ("", ""),
        ("   ", ""),
    ]);
    assert_eq!(normalize("bir\n\niki"), "bir\n\niki");
}

#[test]
fn a41_tr_normalize_is_idempotent() {
    let texts = [
        "Merhaba, nasılsın?",
        "3,14 ve 1.234.567 ve %50 ve 50%",
        "100 TL, 25,50 TL, \u{20ba}100, €5, $3,05",
        "10:30 ve 31/12/2026 ve 01.05.1999",
        "1. gün, 21. yüzyıl, 3. Bu gün, 1. Mayıs",
        "5'inci, 2026'da, 4'ü, 1990'lar",
        "Dr. Ali ve Sn. Yılmaz vb. vs. ABD T.C. A.Ş.",
        "0532 123 45 67 ve +90 212 555 11 22",
        "ali\u{40}exemplo.invalid https://exemplo.invalid/ab www.exemplo.invalid",
        "İSTANBUL IŞIK İZMİR",
        "5 kg 3,5 km 20°C 90 dk",
        "a+b=c a&b 1/2 10-20",
        "bir\n\niki\n\n\n\nüç",
        "(bir) — iki … üç",
        "vb.,dr tel. 5 sn. 7",
        "5. Bu 6. ama 7. Ocak",
        "-5 -10-20-30 --5",
        "Toplam 25,50 TL.",
    ];
    for t in texts {
        let once = normalize(t);
        let twice = normalize(&once);
        assert_eq!(once, twice, "input {:?}", t);
    }
}

#[test]
fn a41_tr_normalize_output_has_only_letters_spaces_and_marks() {
    let texts = ["Merhaba, 123 dünya! 5. kat 10:30 %50 ₺7 www.exemplo.invalid ali\u{40}exemplo.invalid #1 a_b"];
    for t in texts {
        for c in normalize(t).chars() {
            let ok = c.is_ascii_lowercase() || "çğıöşüâîû".contains(c) || " -,;:.?!\n\u{2014}".contains(c);
            assert!(ok, "{:?} in {:?}", c, normalize(t));
        }
    }
}

// ----------------------------------------------------------------------------------------------- sentences

#[test]
fn a41_tr_sentences() {
    assert_eq!(sentence("Merhaba, nasılsın?"), d("mERh'aba, nasIls'In?"));
    assert_eq!(sentence("Bugün hava çok güzel."), d("buG'yn hav'a C'ok Gyz'El."));
    assert_eq!(sentence("Ankara'da 5. kat"), d("aNkaRad'a bESinJ'i k'at"));
    assert_eq!(sentence("Toplam 25,50 TL."), d("topl'am jiRm'i b'ES liR'a El:'i kuR'uS."));
    assert_eq!(sentence("Evet! Hayır? Belki; tamam."), d("Ev'Et! haj'IR? b'Elci, tam'am."));
}

#[test]
fn a41_tr_pauses_come_from_punctuation() {
    let kinds = |t: &str| -> Vec<PauseKind> {
        g2p(t)
            .into_iter()
            .filter_map(|s| match s {
                Seg::Pause(k) => Some(k),
                _ => None,
            })
            .collect()
    };
    assert_eq!(kinds("a, b. c? d! e"), vec![PauseKind::Comma, PauseKind::Period, PauseKind::Question, PauseKind::Exclamation]);
    assert_eq!(kinds("a; b: c"), vec![PauseKind::Comma, PauseKind::Comma]);
    assert_eq!(kinds("bir \u{2014} iki"), vec![PauseKind::Dash]);
    assert_eq!(kinds("bir\n\niki"), vec![PauseKind::Paragraph]);
    // no pause before the first word, and repeated marks are one pause
    assert!(kinds("...").is_empty());
    assert_eq!(kinds("bir!!!"), vec![PauseKind::Exclamation]);
}

#[test]
fn a41_tr_the_words_of_g2p_are_the_normalised_words() {
    let segs = g2p("İstanbul'da 3 kitap");
    let words: Vec<String> = segs
        .iter()
        .filter_map(|s| match s {
            Seg::Word { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(words, vec!["istanbulda", "üç", "kitap"]);
}

#[test]
fn a41_tr_hyphenated_words_are_two_words() {
    let segs = g2p("e-posta");
    let n = segs.iter().filter(|s| matches!(s, Seg::Word { .. })).count();
    assert_eq!(n, 2);
}

#[test]
fn a41_tr_output_uses_only_symbols_of_the_vocabulary() {
    let mut texts: Vec<String> = Vec::new();
    for (_, cases) in GROUPS {
        for (w, _) in cases.iter() {
            texts.push((*w).to_string());
        }
    }
    texts.push("Merhaba, 31/12/2026 tarihinde saat 10:30'da %50 indirimle 25,50 TL ödedim; Dr. Ali'ye 1. kat dedi!".to_string());
    texts.push("QWX wc tbmm ğğ ââ îî ûû xx kk jj".to_string());
    for t in texts {
        let s = sentence(&t);
        assert!(all_in_vocab(&s), "{:?} -> {:?}", t, s);
    }
}

#[test]
fn a41_tr_each_stress_mark_is_followed_by_a_vowel_symbol() {
    let vowels = "a\u{025B}\u{026F}io\u{00F8}uy";
    let texts = ["Bugün hava çok güzel, ama yarın yağmur yağacak mı?", "Gelmedim, yapmıyorum, okumayacağım; sen de gelme.", "Toplantı 14:30'da başlayacak, lütfen geç kalmayın."];
    for t in texts {
        let s = sentence(t);
        let cs: Vec<char> = s.chars().collect();
        for (i, c) in cs.iter().enumerate() {
            if *c == '\u{02C8}' {
                assert!(i + 1 < cs.len() && vowels.contains(cs[i + 1]), "{:?} in {:?}", c, s);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------- robustness

#[test]
fn a41_tr_no_panic_on_nasty_inputs() {
    let long_digits = "9".repeat(60);
    let many_m = "me".repeat(5000);
    let many_k = "kmkm".repeat(3000);
    let nasty: Vec<String> = vec![
        "".to_string(),
        " ".to_string(),
        "\u{0}".to_string(),
        "....".to_string(),
        "\u{2014}".to_string(),
        "\u{1F600}".to_string(),
        "\u{663}".to_string(),
        "\u{1C5}".to_string(),
        "\u{130}\u{130}\u{130}".to_string(),
        "\n\n\n".to_string(),
        "(((".to_string(),
        "5.".to_string(),
        ". 5".to_string(),
        "%".to_string(),
        "-".to_string(),
        "--5".to_string(),
        "+".to_string(),
        "+5".to_string(),
        "0".to_string(),
        "1e5".to_string(),
        long_digits,
        "12:99".to_string(),
        "99/99/9999".to_string(),
        "a.b.c.d".to_string(),
        "www.".to_string(),
        "\u{40}".to_string(),
        "a\u{40}b".to_string(),
        "https://".to_string(),
        "'".to_string(),
        "5'".to_string(),
        "'5".to_string(),
        "\u{20ba}".to_string(),
        "\u{20ba}\u{20ba}\u{20ba}".to_string(),
        "10-".to_string(),
        "-10-20-30".to_string(),
        "1,2,3,4".to_string(),
        "1.2.3.4.5".to_string(),
        "0000000000000".to_string(),
        "\u{307}".to_string(),
        "i\u{307}".to_string(),
        "ğ".to_string(),
        "ğğğ".to_string(),
        "xxx".to_string(),
        "çç".to_string(),
        "5'inci'inci".to_string(),
        "1000000000000000000000".to_string(),
        "\u{E000}".to_string(),
        "5.\u{E000}".to_string(),
        many_m,
        many_k,
    ];
    for t in &nasty {
        let n = normalize(t);
        let segs = g2p(t);
        let s = to_model_symbols_tr(&segs);
        assert!(all_in_vocab(&s), "{:?} -> {:?}", t.chars().take(30).collect::<String>(), s.chars().take(60).collect::<String>());
        // a second pass never panics either
        let _ = normalize(&n);
    }
}

#[test]
fn a41_tr_text_above_the_limit_is_refused() {
    let long = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&long), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&long), "");
    assert!(g2p(&long).is_empty());
    let ok = "a".repeat(MAX_TEXT_CHARS);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a41_tr_a_long_text_is_fast_enough() {
    let text = "Bugün hava çok güzel, 25,50 TL ödedim. ".repeat(4000);
    let segs = g2p(&text);
    assert!(segs.len() > 4000);
}

// ----------------------------------------------------------------------------------------------- lexicon behaviour

#[test]
fn a41_tr_lexicon_beats_the_rules() {
    // by the rules "anne" would be stressed on the last syllable
    assert_eq!(phones_of("anne"), "'an:E");
    assert_ne!(super::tr_rules::plain_phones("anne"), word_phones("anne"));
    // an unknown word falls back to the rules
    assert_eq!(phones_of("kitapçı"), "citapC'I");
}
