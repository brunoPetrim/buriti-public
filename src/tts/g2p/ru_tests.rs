//! Tests of the Russian front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Russian and the rules documented in
//! `ru_rules.rs`, `ru_stress.rs` and `ru_numbers.rs`, worked out by hand. NO reference tool (espeak-ng, a dictionary, a
//! model) was used or run, and these tests were written WITHOUT being run (the project compiles once per round). A
//! native speaker must read the tables in `ru_cases.rs`; a failure may be a wrong expectation as well as a wrong rule,
//! so read the word before fixing the code.
//!
//! Plants (`BURITI_PLANT_A41_RU=<n>`, see `ru_rules.rs`): 1 first pretonic a/o reduction off (молоко, вода), 2 final
//! devoicing off (друг), 3 voicing assimilation off (сдать), 4 softening off (привет), 5 ё as e (ёлка), 6 geminates
//! off (ванна), 7 the -ого ending off (того), 8 silent clusters off (честный, сердце). Each makes at least one test of
//! `a41_g2p_ru_words_table` fail.

use super::ru::{g2p_ru, g2p_text_ru, normalize_ru, try_normalize_ru};
use super::ru_cases::{CARDINALS, NORM, ORDINALS, STRESS, WORDS};
use super::ru_lex::{lex_counts, lex_errors};
use super::ru_numbers as num;
use super::ru_numbers::{Case, Gender};
use super::ru_rules::{group_phones, word_phones};
use super::ru_stress::stress_index;
use super::ru_symbols::{symbols_of, to_model_symbols_ru, word_symbols_ru};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the model (copied from the model's vocabulary file).
const VOCAB: &str = ";:,.!?—…\"()“” \u{0303}ʣʥʦʨᵝꭧAIOQSTWᵊabcdefhijklmnopqrstuvwxyzɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɲɴøɸθœɹɾʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗↘ᵻʕħˤʑʏʉ";

/// The phones of a word, joined (internal notation: g, ts, tɕ).
fn w(word: &str) -> String {
    word_phones(word).concat()
}

/// The model symbols of a whole text.
fn s(text: &str) -> String {
    to_model_symbols_ru(&g2p_ru(text))
}

/// The normalised text with a ' for each stress mark.
fn n(text: &str) -> String {
    normalize_ru(text).replace('\u{301}', "'")
}

fn gender(c: char) -> Gender {
    match c {
        'F' => Gender::F,
        'N' => Gender::N,
        'P' => Gender::P,
        _ => Gender::M,
    }
}

fn case(c: char) -> Case {
    match c {
        'G' => Case::Gen,
        'D' => Case::Dat,
        'I' => Case::Ins,
        'P' => Case::Prep,
        'A' => Case::Acc,
        _ => Case::Nom,
    }
}

/// The word with a ' after its stressed vowel.
fn marked(word: &str) -> String {
    let ch: Vec<char> = word.chars().collect();
    match stress_index(&ch) {
        Some(i) => {
            let mut out = String::new();
            for (k, c) in ch.iter().enumerate() {
                out.push(*c);
                if k == i {
                    out.push('\'');
                }
            }
            out
        }
        None => word.to_string(),
    }
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_g2p_ru_there_are_at_least_150_cases() {
    let total = WORDS.len() + STRESS.len() + CARDINALS.len() + ORDINALS.len() + NORM.len();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_g2p_ru_words_table() {
    let mut fails: Vec<String> = Vec::new();
    for (word, want) in WORDS {
        let got = w(word);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", word, got, want));
        }
    }
    assert!(fails.is_empty(), "{} of {} words wrong:\n{}", fails.len(), WORDS.len(), fails.join("\n"));
}

#[test]
fn a41_g2p_ru_stress_table() {
    let mut fails: Vec<String> = Vec::new();
    for (word, want) in STRESS {
        let got = marked(word);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", word, got, want));
        }
    }
    assert!(fails.is_empty(), "{} of {} stresses wrong:\n{}", fails.len(), STRESS.len(), fails.join("\n"));
}

#[test]
fn a41_g2p_ru_cardinals_table() {
    let mut fails: Vec<String> = Vec::new();
    for (v, g, c, want) in CARDINALS {
        let got = num::cardinal_words(*v, gender(*g), case(*c));
        if got != *want {
            fails.push(format!("{} {}{}: got [{}] want [{}]", v, g, c, got, want));
        }
    }
    assert!(fails.is_empty(), "{} cardinals wrong:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn a41_g2p_ru_ordinals_table() {
    let mut fails: Vec<String> = Vec::new();
    for (v, g, c, want) in ORDINALS {
        let got = num::ordinal_words(*v, gender(*g), case(*c));
        if got != *want {
            fails.push(format!("{} {}{}: got [{}] want [{}]", v, g, c, got, want));
        }
    }
    assert!(fails.is_empty(), "{} ordinals wrong:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn a41_g2p_ru_normalisation_table() {
    let mut fails: Vec<String> = Vec::new();
    for (text, want) in NORM {
        let got = n(text);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", text, got, want));
        }
    }
    assert!(fails.is_empty(), "{} of {} normalisations wrong:\n{}", fails.len(), NORM.len(), fails.join("\n"));
}

// ----------------------------------------------------------------------------------------------- lexicons

#[test]
fn a41_g2p_ru_lexicons_are_well_formed_and_big_enough() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    let (exc, exact, fixed, on_end) = lex_counts();
    assert!(exc >= 120, "{} respellings", exc);
    assert!(exact + fixed + on_end >= 2500, "{} stress entries", exact + fixed + on_end);
}

#[test]
fn a41_g2p_ru_exceptions_win_over_the_rules() {
    // the rules alone would read что as чт and его with a g
    assert_eq!(w("что"), "ʃtˈo");
    assert_eq!(w("его"), "jɪvˈo");
    // an explicit stress mark in the text wins over the lexicon
    assert_eq!(w("до'ма"), "dˈomə");
    assert_eq!(w("дома'"), "dɐmˈa");
}

#[test]
fn a41_g2p_ru_stem_entries_cover_the_forms() {
    // fixed stress: any ending
    for form in ["книга", "книги", "книге", "книгу", "книгой", "книг"] {
        let ch: Vec<char> = form.chars().collect();
        assert_eq!(stress_index(&ch), Some(2), "{}", form);
    }
    // stress on the ending
    for (form, idx) in [("молодой", 5), ("молодая", 5), ("молодого", 5), ("большой", 5)] {
        let ch: Vec<char> = form.chars().collect();
        assert_eq!(stress_index(&ch), Some(idx), "{}", form);
    }
}

// ----------------------------------------------------------------------------------------------- groups and sentences

#[test]
fn a41_g2p_ru_prepositions_lean_on_the_next_word() {
    assert_eq!(s("в доме"), "vdˈomʲɪ");
    assert_eq!(s("к дому"), "\u{0261}dɐmˈu");
    assert_eq!(s("с другом"), "zdrˈu\u{0261}əm");
    assert_eq!(s("из дома"), "ɪzdˈomə");
    assert_eq!(s("в школе"), "fʃkˈolʲɪ");
    assert_eq!(s("на столе"), "nəstɐlʲˈe");
    assert_eq!(s("и он"), "ɪˈon");
    assert_eq!(s("не знаю"), "nʲɪznˈaju");
}

#[test]
fn a41_g2p_ru_particles_lean_on_the_word_before() {
    assert_eq!(s("я бы"), "jˈabɨ");
    assert_eq!(s("что-то"), "ʃtˈotə");
    assert_eq!(s("кто-нибудь"), "ktˈonʲɪbutʲ");
}

#[test]
fn a41_g2p_ru_a_group_is_one_word() {
    let segs = g2p_ru("в доме");
    assert_eq!(segs.len(), 1);
    match &segs[0] {
        Seg::Word { text, phones } => {
            assert_eq!(text, "в доме");
            assert!(!phones.is_empty());
        }
        other => panic!("{:?}", other),
    }
}

#[test]
fn a41_g2p_ru_pauses() {
    assert_eq!(s("Да, нет."), "dˈa, nʲˈet.");
    assert_eq!(s("Кто там?"), "ktˈo tˈam?");
    assert_eq!(s("Привет!"), "prʲɪvʲˈet!");
    let segs = g2p_ru("Да, нет.");
    assert_eq!(segs.len(), 4);
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert_eq!(segs[3], Seg::Pause(PauseKind::Period));
    // a pause with no word before it is dropped
    assert!(g2p_ru("...").is_empty());
    assert!(g2p_ru("").is_empty());
    assert!(g2p_ru("  \n ").is_empty());
}

#[test]
fn a41_g2p_ru_dash_and_paragraph() {
    assert_eq!(s("Он \u{2014} врач."), "ˈon\u{2014} vrˈa\u{02A8}.");
    let segs = g2p_ru("Дом.\n\nМир.");
    assert!(segs.iter().any(|x| *x == Seg::Pause(PauseKind::Paragraph)), "{:?}", segs);
}

#[test]
fn a41_g2p_ru_a_word_without_a_vowel_is_spelled() {
    let segs = g2p_ru("ммм");
    assert_eq!(segs.len(), 3);
    assert_eq!(s("ммм"), "ˈɛm ˈɛm ˈɛm");
}

// ----------------------------------------------------------------------------------------------- symbols

#[test]
fn a41_g2p_ru_model_symbols_table() {
    assert_eq!(symbols_of("g"), "\u{0261}");
    assert_eq!(symbols_of("gʲ"), "\u{0261}\u{02B2}");
    assert_eq!(symbols_of("ts"), "\u{02A6}");
    assert_eq!(symbols_of("t\u{0255}"), "\u{02A8}");
    assert_eq!(symbols_of("a"), "a");
    assert_eq!(symbols_of("pʲ"), "p\u{02B2}");
    assert_eq!(symbols_of("\u{0255}"), "\u{0255}");
    assert_eq!(word_symbols_ru(&word_phones("ночь")), "nˈo\u{02A8}");
    assert_eq!(word_symbols_ru(&word_phones("двадцать")), "dvˈa\u{02A6}ətʲ");
    assert_eq!(word_symbols_ru(&word_phones("город")), "\u{0261}ˈorət");
}

#[test]
fn a41_g2p_ru_every_output_symbol_is_in_the_vocabulary() {
    let texts = [
        "Съешь ещё этих мягких французских булок, да выпей чаю.",
        "Широкая электрификация южных губерний даст мощный толчок подъёму сельского хозяйства.",
        "В 2026 году на 5 километров дороги потратили 12,50 рубля; т.е. почти ничего.",
        "Цена: $5, €10, 100 ₽ или 3 кг (50%).",
        "Позвоните +7 (495) 123-45-67 или напишите на ana\u{40}exemplo.invalid, сайт www.exemplo.invalid.",
        "Google, iPhone и HTML работают в e-mail; XXI век, ООН, США, МГУ.",
        "Щи да каша, пища наша. Шесть цапель, чашка чаю, жизнь, ёж, юла, яблоко.",
    ];
    for t in texts {
        let out = s(t);
        assert!(!out.is_empty(), "{}", t);
        for c in out.chars() {
            assert!(VOCAB.contains(c), "symbol {:?} (U+{:04X}) of [{}] is not in the vocabulary", c, c as u32, t);
        }
    }
}

#[test]
fn a41_g2p_ru_every_word_has_at_most_one_stress_mark_before_a_vowel() {
    let vowels = "aeɛioɨuɐəɪ";
    let texts = [
        "Съешь ещё этих мягких французских булок, да выпей чаю.",
        "Я не знаю, что он хочет сказать о вашем предложении.",
        "Сегодня 31 декабря, и мы идём в магазин за молоком и хлебом.",
        "Организация объединённых наций занимается международными вопросами.",
    ];
    for t in texts {
        let out = s(t);
        for word in out.split(' ') {
            let marks = word.chars().filter(|c| *c == '\u{02C8}').count();
            assert!(marks <= 1, "[{}] in [{}]", word, t);
            let chars: Vec<char> = word.chars().collect();
            for (k, c) in chars.iter().enumerate() {
                if *c == '\u{02C8}' {
                    assert!(k + 1 < chars.len() && vowels.contains(chars[k + 1]), "the mark of [{}] is not before a vowel", word);
                }
            }
        }
    }
}

#[test]
fn a41_g2p_ru_every_word_with_a_vowel_gets_a_stress_mark() {
    for word in ["дом", "вода", "привет", "организация", "неизвестно", "программирование", "телефон", "абракадабра"] {
        assert!(w(word).contains('\u{02C8}'), "{}", word);
    }
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_g2p_ru_plural_forms() {
    let f = ["рубль", "рубля", "рублей"];
    assert_eq!(num::plural_form(1, f), "рубль");
    assert_eq!(num::plural_form(21, f), "рубль");
    assert_eq!(num::plural_form(2, f), "рубля");
    assert_eq!(num::plural_form(24, f), "рубля");
    assert_eq!(num::plural_form(5, f), "рублей");
    assert_eq!(num::plural_form(11, f), "рублей");
    assert_eq!(num::plural_form(12, f), "рублей");
    assert_eq!(num::plural_form(14, f), "рублей");
    assert_eq!(num::plural_form(100, f), "рублей");
    assert_eq!(num::plural_form(101, f), "рубль");
    assert_eq!(num::plural_form(0, f), "рублей");
}

#[test]
fn a41_g2p_ru_the_largest_numbers_do_not_panic() {
    let big = num::cardinal_words(u64::MAX, Gender::M, Case::Nom);
    assert!(big.contains("квинтиллио'н"), "{}", big);
    let ord = num::ordinal_words(u64::MAX, Gender::M, Case::Nom);
    assert!(!ord.is_empty());
    for k in 0..7u32 {
        let v = 10u64.pow(3 * k);
        assert!(!num::cardinal_words(v, Gender::M, Case::Gen).is_empty());
        assert!(!num::ordinal_words(v, Gender::F, Case::Prep).is_empty());
    }
    assert_eq!(num::parse_digits("00"), Some(0));
    assert_eq!(num::parse_digits("18446744073709551616"), None);
    assert_eq!(num::parse_digits(""), None);
    assert_eq!(num::parse_digits("12a"), None);
}

#[test]
fn a41_g2p_ru_decimals_fractions_times_dates() {
    assert_eq!(num::decimal_words("3", "14").as_deref(), Some("три це'лых четы'рнадцать со'тых"));
    assert_eq!(num::decimal_words("21", "1").as_deref(), Some("два'дцать одна' це'лая одна' деся'тая"));
    assert_eq!(num::decimal_words("2", "5").as_deref(), Some("две це'лых пять деся'тых"));
    assert_eq!(num::decimal_words("1", "0000001"), None);
    assert_eq!(num::fraction_words(3, 4).as_deref(), Some("три четвёртых"));
    assert_eq!(num::fraction_words(1, 2).as_deref(), Some("одна' втора'я"));
    assert_eq!(num::fraction_words(1, 1), None);
    assert_eq!(num::time_words(10, 30, None).as_deref(), Some("де'сять часо'в три'дцать мину'т"));
    assert_eq!(num::time_words(2, 0, None).as_deref(), Some("два часа'"));
    assert_eq!(num::time_words(25, 0, None).as_deref(), Some("два'дцать пять часо'в"));
    assert_eq!(num::time_words(10, 60, None), None);
    assert_eq!(num::date_words(1, 1, None, Case::Gen).as_deref(), Some("пе'рвого января'"));
    assert_eq!(num::date_words(8, 3, Some(2026), Case::Nom).as_deref(), Some("восьмо'е ма'рта две ты'сячи два'дцать шесто'го го'да"));
    assert_eq!(num::date_words(32, 1, None, Case::Nom), None);
    assert_eq!(num::date_words(1, 13, None, Case::Nom), None);
    assert_eq!(num::year_words(1999, Case::Gen), "ты'сяча девятьсо'т девяно'сто девя'того го'да");
    assert_eq!(num::year_words(2000, Case::Prep), "двухты'сячном году'");
}

#[test]
fn a41_g2p_ru_roman_numerals() {
    assert_eq!(num::roman_value("XXI"), Some(21));
    assert_eq!(num::roman_value("IV"), Some(4));
    assert_eq!(num::roman_value("MCMXC"), Some(1990));
    assert_eq!(num::roman_value("IIII"), None);
    assert_eq!(num::roman_value("VX"), None);
    assert_eq!(num::roman_value(""), None);
    assert_eq!(num::roman_value("ABC"), None);
    assert_eq!(num::compound_prefix(5), "пяти");
    assert_eq!(num::compound_prefix(2), "двух");
    assert_eq!(num::compound_prefix(100), "сто");
    assert_eq!(num::compound_prefix(1), "одно");
}

#[test]
fn a41_g2p_ru_digits_one_by_one() {
    assert_eq!(num::digits_words("0123"), "ноль оди'н два три");
    assert_eq!(n("+74951234567"), "плюс семь четы'ре де'вять пять оди'н два три четы'ре пять шесть семь");
    assert_eq!(n("007"), "ноль ноль семь");
    let long = "1".repeat(30);
    assert_eq!(n(&long).split(' ').count(), 30);
}

// ----------------------------------------------------------------------------------------------- normalisation

#[test]
fn a41_g2p_ru_normalisation_keeps_pauses_and_lowercases() {
    assert_eq!(n("ПРИВЕТ, Мир! Как дела?"), "привет, мир! как дела?");
    assert_eq!(n("Ёжик в тумане"), "ёжик в тумане");
    assert_eq!(n("«Кавычки» и (скобки)"), "кавычки и, скобки,");
    assert_eq!(n("а\n\nб"), "а\n\nб");
}

#[test]
fn a41_g2p_ru_normalisation_stress_marks_in_the_text() {
    // an apostrophe after a vowel and before a letter is a stress mark; so is the combining acute accent
    assert_eq!(n("до'ма"), "до'ма");
    assert_eq!(n("до\u{301}ма"), "до'ма");
    assert_eq!(w("до\u{301}ма"), "dˈomə");
    // other combining marks are dropped, and й and ё are composed
    assert_eq!(n("и\u{306}"), "й");
    assert_eq!(n("е\u{308}лка"), "ёлка");
}

#[test]
fn a41_g2p_ru_normalisation_urls_and_addresses() {
    let m = n("ana\u{40}exemplo.invalid");
    assert!(m.contains("соба'ка"), "{}", m);
    assert!(m.contains("то'чка"), "{}", m);
    let u = n("https://www.exemplo.invalid/a-b_c");
    assert!(u.contains("то'чка"), "{}", u);
    assert!(u.contains("слэш"), "{}", u);
    assert!(u.contains("дефи'с"), "{}", u);
    assert!(u.contains("ни'жнее подчёркивание"), "{}", u);
    assert!(!u.contains("http"), "{}", u);
}

#[test]
fn a41_g2p_ru_normalisation_latin_words_and_letters() {
    assert_eq!(n("A"), "э'й");
    assert_eq!(n("PC"), "пи' си'");
    assert_eq!(n("NASA"), "на'са");
    assert_eq!(n("OK"), "окэ'й");
    assert_eq!(n("5G"), "пять джи'");
    assert!(n("python").starts_with("па'йтон"));
    // a Latin word with a vowel is respelled, with at most one stress mark
    let w1 = n("table");
    assert_eq!(w1.matches('\'').count(), 1, "{}", w1);
    assert!(!w1.chars().any(|c| c.is_ascii_alphabetic()), "{}", w1);
    // no Latin letter survives
    for t in ["Hello, world!", "xyz", "bcdfg", "Q", "mp3", "5G", "iOS 17"] {
        let m = n(t);
        assert!(!m.chars().any(|c| c.is_ascii_alphabetic()), "{} -> {}", t, m);
    }
}

#[test]
fn a41_g2p_ru_normalisation_case_after_a_preposition() {
    assert_eq!(n("от 5 до 10"), "от пяти' до десяти'");
    assert_eq!(n("к 5"), "к пяти'");
    assert_eq!(n("о 1"), "о одно'м");
    assert_eq!(n("1 января"), "пе'рвого января'");
    assert_eq!(n("Сегодня 1 января"), "сегодня пе'рвое января'");
    assert_eq!(n("к 1 января"), "к пе'рвому января'");
}

#[test]
fn a41_g2p_ru_normalisation_money_and_scales() {
    assert_eq!(n("1 ₽"), "оди'н рубль'");
    assert_eq!(n("2,5 млн"), "две це'лых пять деся'тых миллио'на");
    assert_eq!(n("3 тыс. руб."), "три ты'сячи рубле'й.");
    assert_eq!(n("0,99 $"), "ноль до'лларов девяно'сто де'вять це'нтов");
}

#[test]
fn a41_g2p_ru_normalisation_abbreviations() {
    assert_eq!(n("напр. так"), "наприме'р так");
    assert_eq!(n("ул. Ленина, д. 5"), "у'лица ленина, дом пять");
    assert_eq!(n("г. Москва"), "го'род москва");
    assert_eq!(n("т.к. дождь"), "так как дождь");
    assert_eq!(n("и пр."), "и про'чее.");
}

// ----------------------------------------------------------------------------------------------- invariants

const NASTY: &[&str] = &[
    "",
    " ",
    "\n",
    "\n\n\n",
    "\t",
    "\u{0}",
    "!",
    "...",
    "\u{2014}",
    "-",
    "--",
    "+",
    "$",
    "\u{2116}",
    "\u{2116}\u{2116}\u{2116}5",
    "\u{20ac}\u{20ac}\u{20ac}",
    "1/0",
    "0/0",
    "99:99",
    "31.02.2026",
    "00.00.0000",
    "1-",
    "-1",
    "+1",
    "1e5",
    "3,",
    ",3",
    "3..14",
    "1,2,3",
    "1.2.3.4",
    "12-12-12",
    "1-2-3-4-5-6-7-8-9",
    "ь",
    "ъ",
    "ьь",
    "ъяь",
    "ё",
    "й",
    "ы",
    "ъезд",
    "а́а́а́",
    "\u{301}",
    "\u{301}\u{301}д\u{301}",
    "'",
    "''''",
    "а'",
    "'а",
    "ꙮ",
    "\u{1F600}",
    "日本語",
    "العربية",
    "http://",
    "www.",
    "@",
    "a@b",
    "@@@",
    "a@b.c",
    ".ru",
    "x.ru",
    "I",
    "IIII",
    "MMMM",
    "XIV век",
    "в.",
    "т.",
    "т. д. п.",
    "А. Б. В. Г.",
    "Д.",
    "ТТТТТТТТТТ",
    "АААААА",
    "ррррррррррррррррр",
    "ыыыыыыыыыыыыы",
    "подъезд съезд объём",
    "1 000 000 000 000 000 000 000",
    "18446744073709551615",
    "18446744073709551616",
    "99999999999999999999999999999999999999",
    "0.0000001",
    "0,0000001",
    "12345678901234567890,12345678901234567890",
    "5-летний 6-этажный 100-летие 1000-летний",
    "5-й 5-я 5-е 5-го 5-му 5-м 5-ом 5-ую 5-х 5-ых 5-ыми 5-qq",
];

#[test]
fn a41_g2p_ru_nasty_inputs_never_panic() {
    for t in NASTY {
        let _ = normalize_ru(t);
        let _ = try_normalize_ru(t);
        let segs = g2p_ru(t);
        let _ = to_model_symbols_ru(&segs);
        let _ = g2p_text_ru(t);
    }
    let long_word = "а".repeat(5000);
    let _ = s(&long_word);
    let long_latin = "a".repeat(5000);
    let _ = s(&long_latin);
    let long_digits = "7".repeat(5000);
    let _ = s(&long_digits);
    let long_pauses = ",".repeat(5000);
    assert!(g2p_ru(&long_pauses).is_empty());
    let many = "в ".repeat(2000);
    let _ = s(&many);
}

#[test]
fn a41_g2p_ru_nasty_inputs_only_give_vocabulary_symbols() {
    for t in NASTY {
        for c in s(t).chars() {
            assert!(VOCAB.contains(c), "symbol {:?} of {:?}", c, t);
        }
    }
}

#[test]
fn a41_g2p_ru_normalisation_is_idempotent() {
    let texts = [
        "Привет, мир! Как дела?",
        "В 2026 году 5 км и 50% от 1 000 000 рублей.",
        "Сегодня 31.12.2026, 10:30.",
        "т.е. и т.д. США РФ МГУ HTML e-mail",
        "А. С. Пушкин родился 6 июня 1799 года.",
        "XXI век, 5-й, 21-го, 5-летний, 3/4, 3,14.",
        "Позвоните +7 (495) 123-45-67 или напишите ana\u{40}exemplo.invalid.",
        "Он \u{2014} врач.\n\nОна \u{2014} учитель.",
        "$5, €10, 12,50 ₽, 5 млн руб.",
        "до'ма, кто-то, что-нибудь, из-за",
    ];
    for t in texts {
        let once = normalize_ru(t);
        let twice = normalize_ru(&once);
        assert_eq!(once, twice, "not idempotent for [{}]", t);
    }
    for t in NASTY {
        let once = normalize_ru(t);
        let twice = normalize_ru(&once);
        assert_eq!(once, twice, "not idempotent for {:?}", t);
    }
}

#[test]
fn a41_g2p_ru_text_above_the_limit_is_refused() {
    let big = "а".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize_ru(&big).unwrap_err(), ERR_TEXT_TOO_LONG);
    assert_eq!(g2p_text_ru(&big).unwrap_err(), ERR_TEXT_TOO_LONG);
    assert!(normalize_ru(&big).is_empty());
    assert!(g2p_ru(&big).is_empty());
    let ok = "а ".repeat(MAX_TEXT_CHARS / 2);
    assert!(try_normalize_ru(&ok).is_ok());
}

#[test]
fn a41_g2p_ru_the_output_is_deterministic() {
    let t = "Привет, мир! В 2026 году 5 км.";
    assert_eq!(s(t), s(t));
    assert_eq!(g2p_ru(t), g2p_ru(t));
}

#[test]
fn a41_g2p_ru_group_phones_of_no_words_is_empty() {
    assert!(group_phones(&[], 0).is_empty());
    assert!(group_phones(&["".to_string()], 0).is_empty());
    assert!(group_phones(&["123".to_string()], 0).is_empty());
}
