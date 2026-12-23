//! Tests of the Brazilian Portuguese front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of Brazilian Portuguese and of
//! the rules documented in `pt_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was
//! used or run, and these tests were written WITHOUT being run (the project compiles once per round).
//! A native speaker must read the tables in `pt_cases_a.rs` and `pt_cases_b.rs`; a failure may be
//! a wrong expectation as well as a wrong rule, so read the word before fixing the code.
//!
//! `pt_cases_a.rs` is generated (pseudo-words, plain phonology, written independently of the Rust
//! rules); `pt_cases_b.rs` is hand-written and grouped by rule. Every rule family has a plant
//! (`BURITI_PLANT_A40_G2P=1..17`) that at least one test here catches.

use super::pt_cases_a::{FAMILY_E, FAMILY_P};
use super::pt_cases_b::GROUPS_B;
use super::pt_lex::{lex_errors, lex_len};
use super::pt_numbers as num;
use super::pt_rules::word_phones;
use super::{ascii_name, ascii_string, from_ascii, g2p, g2p_text, ipa_string, normalize, try_normalize, PauseKind, PtVariant, Seg, ERR_TEXT_TOO_LONG, ERR_VARIANT_UNSUPPORTED, MAX_TEXT_CHARS};

fn phones_of(word: &str) -> String {
    ascii_string(&word_phones(word))
}

fn norm(s: &str) -> String {
    normalize(s, PtVariant::Br)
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
    let g = GROUPS_B.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name));
    run_cases(name, g.1);
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a40_g2p_pt_there_are_at_least_400_hand_checked_words() {
    let total: usize = FAMILY_P.len() + FAMILY_E.len() + GROUPS_B.iter().map(|(_, c)| c.len()).sum::<usize>();
    assert!(total >= 400, "only {} cases", total);
}

#[test]
fn a40_g2p_pt_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 150, "{} entries", lex_len());
}

#[test]
fn a40_g2p_pt_family_p_stressed_a_i_u() {
    run_cases("family P", FAMILY_P);
}

#[test]
fn a40_g2p_pt_family_e_stressed_e_o_default_closed() {
    run_cases("family E", FAMILY_E);
}

#[test]
fn a40_g2p_pt_group_nasal_coda() {
    check_group("nasal_coda");
}
#[test]
fn a40_g2p_pt_group_nasal_tilde() {
    check_group("nasal_tilde");
}
#[test]
fn a40_g2p_pt_group_nasal_before_an_onset_nasal() {
    check_group("nasal_before_an_onset_nasal");
}
#[test]
fn a40_g2p_pt_group_x() {
    check_group("x");
}
#[test]
fn a40_g2p_pt_group_s_and_z() {
    check_group("s_and_z");
}
#[test]
fn a40_g2p_pt_group_r() {
    check_group("r");
}
#[test]
fn a40_g2p_pt_group_g_c_q() {
    check_group("g_c_q");
}
#[test]
fn a40_g2p_pt_group_ch_lh_nh() {
    check_group("ch_lh_nh");
}
#[test]
fn a40_g2p_pt_group_l_in_the_coda() {
    check_group("l_in_the_coda");
}
#[test]
fn a40_g2p_pt_group_diphthongs_and_hiatus() {
    check_group("diphthongs_and_hiatus");
}
#[test]
fn a40_g2p_pt_group_epenthesis() {
    check_group("epenthesis");
}
#[test]
fn a40_g2p_pt_group_stress_and_accents() {
    check_group("stress_and_accents");
}
#[test]
fn a40_g2p_pt_group_lexicon() {
    check_group("lexicon");
}

#[test]
fn a40_g2p_pt_every_expected_phone_is_in_the_inventory() {
    let mut all: Vec<&str> = Vec::new();
    for (_, e) in FAMILY_P.iter().chain(FAMILY_E.iter()) {
        all.push(e);
    }
    for (_, cases) in GROUPS_B {
        for (_, e) in *cases {
            all.push(e);
        }
    }
    for e in all {
        for tok in e.split_whitespace() {
            assert!(from_ascii(tok).is_some(), "unknown phone {} in [{}]", tok, e);
        }
    }
}

#[test]
fn a40_g2p_pt_every_produced_phone_is_in_the_inventory_and_each_word_has_one_stress_at_most() {
    let mut words: Vec<&str> = Vec::new();
    for (w, _) in FAMILY_P.iter().chain(FAMILY_E.iter()) {
        words.push(w);
    }
    for (_, cases) in GROUPS_B {
        for (w, _) in *cases {
            words.push(w);
        }
    }
    for w in words {
        let p = word_phones(w);
        assert!(!p.is_empty(), "{} has no phone", w);
        for ph in &p {
            assert_ne!(ascii_name(*ph), "?", "{}: a phone outside the inventory", w);
        }
        assert!(p.iter().filter(|x| **x == super::ph::STRESS).count() <= 1, "{}: two stress marks", w);
    }
}

// ----------------------------------------------------------------------------------------------- numbers

const CARDINALS: &[(u64, &str)] = &[
    (0, "zero"),
    (1, "um"),
    (2, "dois"),
    (3, "três"),
    (9, "nove"),
    (10, "dez"),
    (11, "onze"),
    (12, "doze"),
    (13, "treze"),
    (14, "quatorze"),
    (15, "quinze"),
    (16, "dezesseis"),
    (17, "dezessete"),
    (18, "dezoito"),
    (19, "dezenove"),
    (20, "vinte"),
    (21, "vinte e um"),
    (22, "vinte e dois"),
    (30, "trinta"),
    (31, "trinta e um"),
    (42, "quarenta e dois"),
    (55, "cinquenta e cinco"),
    (68, "sessenta e oito"),
    (77, "setenta e sete"),
    (80, "oitenta"),
    (99, "noventa e nove"),
    (100, "cem"),
    (101, "cento e um"),
    (110, "cento e dez"),
    (115, "cento e quinze"),
    (120, "cento e vinte"),
    (199, "cento e noventa e nove"),
    (200, "duzentos"),
    (201, "duzentos e um"),
    (300, "trezentos"),
    (400, "quatrocentos"),
    (444, "quatrocentos e quarenta e quatro"),
    (500, "quinhentos"),
    (600, "seiscentos"),
    (700, "setecentos"),
    (800, "oitocentos"),
    (900, "novecentos"),
    (999, "novecentos e noventa e nove"),
    (1000, "mil"),
    (1001, "mil e um"),
    (1010, "mil e dez"),
    (1100, "mil e cem"),
    (1101, "mil cento e um"),
    (1200, "mil e duzentos"),
    (1999, "mil novecentos e noventa e nove"),
    (2000, "dois mil"),
    (2001, "dois mil e um"),
    (2020, "dois mil e vinte"),
    (2026, "dois mil e vinte e seis"),
    (2100, "dois mil e cem"),
    (2500, "dois mil e quinhentos"),
    (3456, "três mil quatrocentos e cinquenta e seis"),
    (10000, "dez mil"),
    (10001, "dez mil e um"),
    (11000, "onze mil"),
    (20000, "vinte mil"),
    (21000, "vinte e um mil"),
    (100000, "cem mil"),
    (100001, "cem mil e um"),
    (101000, "cento e um mil"),
    (110000, "cento e dez mil"),
    (200000, "duzentos mil"),
    (999999, "novecentos e noventa e nove mil novecentos e noventa e nove"),
    (1000000, "um milhão"),
    (1000001, "um milhão e um"),
    (1001000, "um milhão e mil"),
    (1100000, "um milhão e cem mil"),
    (1200000, "um milhão e duzentos mil"),
    (2000000, "dois milhões"),
    (2500000, "dois milhões e quinhentos mil"),
    (1234567, "um milhão duzentos e trinta e quatro mil quinhentos e sessenta e sete"),
    (1000000000, "um bilhão"),
    (2000000000, "dois bilhões"),
];

#[test]
fn a40_g2p_pt_cardinals_of_well_known_values() {
    for (n, want) in CARDINALS {
        assert_eq!(num::cardinal(*n).as_deref(), Some(*want), "{}", n);
    }
}

#[test]
fn a40_g2p_pt_cardinal_e_between_hundreds_and_tens() {
    assert_eq!(num::cardinal(101).unwrap(), "cento e um");
    assert_eq!(num::cardinal(250).unwrap(), "duzentos e cinquenta");
}

#[test]
fn a40_g2p_pt_cardinal_mil_is_not_um_mil() {
    assert_eq!(num::cardinal(1000).unwrap(), "mil");
    assert_eq!(num::cardinal(1500).unwrap(), "mil e quinhentos");
    assert!(!num::cardinal(1_000_000_000).unwrap().contains("um mil"));
}

#[test]
fn a40_g2p_pt_cardinal_above_the_limit_is_refused() {
    assert!(num::cardinal(num::MAX_CARDINAL).is_some());
    assert!(num::cardinal(num::MAX_CARDINAL + 1).is_none());
    assert!(num::cardinal(num::MAX_CARDINAL).unwrap().starts_with("novecentos e noventa e nove bilhões"));
}

#[test]
fn a40_g2p_pt_feminine_one_and_two() {
    assert_eq!(num::cardinal_fem(1).unwrap(), "uma");
    assert_eq!(num::cardinal_fem(2).unwrap(), "duas");
    assert_eq!(num::cardinal_fem(21).unwrap(), "vinte e uma");
    assert_eq!(num::cardinal_fem(22).unwrap(), "vinte e duas");
    assert_eq!(num::cardinal_fem(1001).unwrap(), "mil e uma");
    assert_eq!(num::cardinal_fem(3).unwrap(), "três");
    assert_eq!(num::cardinal_fem(11).unwrap(), "onze");
}

/// An independent reader of the words (a different structure than the writer).
fn words_to_number(s: &str) -> Option<u64> {
    let mut total = 0u64;
    let mut cur = 0u64;
    for t in s.split_whitespace() {
        let v = match t {
            "e" => continue,
            "zero" => 0,
            "um" => 1,
            "dois" => 2,
            "três" => 3,
            "quatro" => 4,
            "cinco" => 5,
            "seis" => 6,
            "sete" => 7,
            "oito" => 8,
            "nove" => 9,
            "dez" => 10,
            "onze" => 11,
            "doze" => 12,
            "treze" => 13,
            "quatorze" => 14,
            "quinze" => 15,
            "dezesseis" => 16,
            "dezessete" => 17,
            "dezoito" => 18,
            "dezenove" => 19,
            "vinte" => 20,
            "trinta" => 30,
            "quarenta" => 40,
            "cinquenta" => 50,
            "sessenta" => 60,
            "setenta" => 70,
            "oitenta" => 80,
            "noventa" => 90,
            "cem" => 100,
            "cento" => 100,
            "duzentos" => 200,
            "trezentos" => 300,
            "quatrocentos" => 400,
            "quinhentos" => 500,
            "seiscentos" => 600,
            "setecentos" => 700,
            "oitocentos" => 800,
            "novecentos" => 900,
            "mil" => {
                total += (if cur == 0 { 1 } else { cur }) * 1000;
                cur = 0;
                continue;
            }
            "milhão" | "milhões" => {
                total += (if cur == 0 { 1 } else { cur }) * 1_000_000;
                cur = 0;
                continue;
            }
            "bilhão" | "bilhões" => {
                total += (if cur == 0 { 1 } else { cur }) * 1_000_000_000;
                cur = 0;
                continue;
            }
            _ => return None,
        };
        cur += v;
    }
    Some(total + cur)
}

#[test]
fn a40_g2p_pt_cardinals_round_trip_and_have_a_clean_shape() {
    let mut seen = std::collections::HashSet::new();
    for n in 0..=1_000_000u64 {
        let w = num::cardinal(n).unwrap();
        assert!(!w.is_empty() && !w.starts_with(' ') && !w.ends_with(' ') && !w.contains("  "), "{}: [{}]", n, w);
        assert!(!w.chars().any(|c| c.is_ascii_digit()), "{}: digits in [{}]", n, w);
        if n < 200_000 {
            assert!(seen.insert(w.clone()), "{}: the words [{}] are not unique", n, w);
        }
        if n < 20_000 || n % 7 == 0 {
            assert_eq!(words_to_number(&w), Some(n), "{}: [{}]", n, w);
        }
        // structure: "mil" and "milhão" appear exactly when the size says so
        let has_mil = w.split_whitespace().any(|t| t == "mil");
        assert_eq!(has_mil, (n / 1000) % 1000 != 0, "{}: [{}]", n, w);
        let has_milhao = w.split_whitespace().any(|t| t == "milhão" || t == "milhões");
        assert_eq!(has_milhao, n >= 1_000_000, "{}: [{}]", n, w);
        assert!(!w.starts_with("e ") && !w.ends_with(" e") && !w.contains(" e e "), "{}: [{}]", n, w);
    }
}

#[test]
fn a40_g2p_pt_ordinals() {
    let masc: &[(u64, &str)] = &[
        (1, "primeiro"),
        (2, "segundo"),
        (3, "terceiro"),
        (4, "quarto"),
        (5, "quinto"),
        (6, "sexto"),
        (7, "sétimo"),
        (8, "oitavo"),
        (9, "nono"),
        (10, "décimo"),
        (11, "décimo primeiro"),
        (12, "décimo segundo"),
        (19, "décimo nono"),
        (20, "vigésimo"),
        (21, "vigésimo primeiro"),
        (30, "trigésimo"),
        (40, "quadragésimo"),
        (50, "quinquagésimo"),
        (60, "sexagésimo"),
        (70, "septuagésimo"),
        (80, "octogésimo"),
        (90, "nonagésimo"),
        (99, "nonagésimo nono"),
        (100, "centésimo"),
    ];
    for (n, w) in masc {
        assert_eq!(num::ordinal(*n, false).as_deref(), Some(*w), "{}", n);
    }
    let fem: &[(u64, &str)] = &[(1, "primeira"), (2, "segunda"), (11, "décima primeira"), (21, "vigésima primeira"), (100, "centésima")];
    for (n, w) in fem {
        assert_eq!(num::ordinal(*n, true).as_deref(), Some(*w), "{}", n);
    }
    assert!(num::ordinal(0, false).is_none());
    assert!(num::ordinal(101, false).is_none());
}

#[test]
fn a40_g2p_pt_decimals_thousands_separators_and_zeros() {
    let cases: &[(&str, &str)] = &[
        ("3,5", "três vírgula cinco"),
        ("0,25", "zero vírgula vinte e cinco"),
        ("1.234", "mil duzentos e trinta e quatro"),
        ("1.234,56", "mil duzentos e trinta e quatro vírgula cinquenta e seis"),
        ("3,05", "três vírgula zero cinco"),
        ("2,345", "dois vírgula três quatro cinco"),
        ("007", "zero zero sete"),
        ("0", "zero"),
        ("12", "doze"),
    ];
    for (s, want) in cases {
        assert_eq!(num::number_words(s).as_deref(), Some(*want), "{}", s);
    }
    assert!(num::number_words("1.2.3").is_none());
    assert!(num::number_words("abc").is_none());
    assert!(num::number_words(",5").is_none());
    // more than 12 digits are read one by one
    assert_eq!(num::number_words("1234567890123").as_deref(), Some("um dois três quatro cinco seis sete oito nove zero um dois três"));
}

#[test]
fn a40_g2p_pt_money() {
    let cases: &[(&str, &str)] = &[
        ("12,50", "doze reais e cinquenta centavos"),
        ("1", "um real"),
        ("0,50", "cinquenta centavos"),
        ("1.200,00", "mil e duzentos reais"),
        ("2.000.000", "dois milhões de reais"),
        ("0,01", "um centavo"),
        ("12,5", "doze reais e cinquenta centavos"),
        ("3,99", "três reais e noventa e nove centavos"),
        ("1.000.000", "um milhão de reais"),
        ("0", "zero reais"),
        ("2", "dois reais"),
        ("1,01", "um real e um centavo"),
    ];
    for (s, want) in cases {
        assert_eq!(num::currency_words(s).as_deref(), Some(*want), "{}", s);
    }
    assert!(num::currency_words("12,505").is_none());
    assert!(num::currency_words("x").is_none());
}

#[test]
fn a40_g2p_pt_times() {
    assert_eq!(num::time_words(10, 30).unwrap(), "dez horas e trinta minutos");
    assert_eq!(num::time_words(1, 0).unwrap(), "uma hora");
    assert_eq!(num::time_words(2, 15).unwrap(), "duas horas e quinze minutos");
    assert_eq!(num::time_words(21, 0).unwrap(), "vinte e uma horas");
    assert_eq!(num::time_words(0, 5).unwrap(), "zero horas e cinco minutos");
    assert_eq!(num::time_words(13, 1).unwrap(), "treze horas e um minuto");
    assert!(num::time_words(25, 0).is_none());
    assert!(num::time_words(10, 60).is_none());
}

#[test]
fn a40_g2p_pt_dates_and_the_first_of_a_month() {
    assert_eq!(num::date_words(22, 12, 2026).unwrap(), "vinte e dois de dezembro de dois mil e vinte e seis");
    assert_eq!(num::date_words(1, 1, 2000).unwrap(), "primeiro de janeiro de dois mil");
    assert_eq!(num::date_words(1, 5, 1999).unwrap(), "primeiro de maio de mil novecentos e noventa e nove");
    assert_eq!(num::date_words(31, 12, 99).unwrap(), "trinta e um de dezembro de mil novecentos e noventa e nove");
    assert_eq!(num::date_words(15, 8, 26).unwrap(), "quinze de agosto de dois mil e vinte e seis");
    assert_eq!(num::date_words(2, 3, 2024).unwrap(), "dois de março de dois mil e vinte e quatro");
    assert!(num::date_words(32, 1, 2000).is_none());
    assert!(num::date_words(1, 13, 2000).is_none());
    assert!(num::date_words(0, 1, 2000).is_none());
}

// ----------------------------------------------------------------------------------------------- normalize

const SENTENCES: &[(&str, &str)] = &[
    ("Olá, mundo!", "olá, mundo!"),
    ("  muitos   espaços  ", "muitos espaços"),
    ("Comprei 3 maçãs por R$ 12,50.", "comprei três maçãs por doze reais e cinquenta centavos."),
    ("Hoje é 22/12/2026.", "hoje é vinte e dois de dezembro de dois mil e vinte e seis."),
    ("A reunião é às 10h30.", "a reunião é às dez horas e trinta minutos."),
    ("Temos 50% de desconto", "temos cinquenta por cento de desconto"),
    ("O Sr. Silva chegou.", "o senhor silva chegou."),
    ("Dr. Souza e Dra. Lima", "doutor souza e doutora lima"),
    ("Preço: R$ 1,00", "preço: um real"),
    ("Pesa 2,5 kg", "pesa dois vírgula cinco quilogramas"),
    ("Correu 10 km hoje", "correu dez quilômetros hoje"),
    ("São 1.234 pessoas", "são mil duzentos e trinta e quatro pessoas"),
    ("Ele é o 1º colocado", "ele é o primeiro colocado"),
    ("Ela foi a 2ª", "ela foi a segunda"),
    ("Veja www.exemplo.com agora", "veja link agora"),
    ("Escreva para joao\u{40}exemplo.com.br", "escreva para endereço de e-mail"),
    ("Olá — tudo bem?", "olá — tudo bem?"),
    ("guarda-chuva", "guarda-chuva"),
    ("“Aspas” e 'outras'", "aspas e outras"),
    ("(entre parênteses)", "entre parênteses,"),
    ("Linha um\n\nLinha dois", "linha um\n\nlinha dois"),
    ("Comprou 2 livros", "comprou dois livros"),
    ("Às 21h chegou", "às vinte e uma horas chegou"),
    ("A temperatura é de 25ºC", "a temperatura é de vinte e cinco graus celsius"),
    ("Nasceu em 1/1/2000", "nasceu em primeiro de janeiro de dois mil"),
    ("Data: 31/12/99", "data: trinta e um de dezembro de mil novecentos e noventa e nove"),
    ("Custa R$ 2.000.000", "custa dois milhões de reais"),
    ("R$ 0,50", "cinquenta centavos"),
    ("Total: 3,99%", "total: três vírgula noventa e nove por cento"),
    ("Temos 0,25 de sobra", "temos zero vírgula vinte e cinco de sobra"),
    ("As 2h15 saímos", "as duas horas e quinze minutos saímos"),
    ("Pi vale 3,14159", "pi vale três vírgula um quatro um cinco nove"),
    ("Rodou 100 s", "rodou cem segundos"),
    ("Beba 1 l de água", "beba um litro de água"),
    ("etc.", "etcétera."),
    ("Prof. Ana e Profa. Rita", "professor ana e professora rita"),
    ("Av. Brasil, 100", "avenida brasil, cem"),
    ("e/ou", "e barra ou"),
    ("Fim.", "fim."),
    ("Nada!!!", "nada!"),
    ("1,5 m", "um vírgula cinco metros"),
    ("10:30", "dez horas e trinta minutos"),
    ("0h05", "zero horas e cinco minutos"),
    ("13:01", "treze horas e um minuto"),
];

#[test]
fn a40_g2p_pt_normalize_sentences() {
    assert!(SENTENCES.len() >= 40);
    let mut fails: Vec<String> = Vec::new();
    for (inp, want) in SENTENCES {
        let got = norm(inp);
        if got != *want {
            fails.push(format!("[{}]: got [{}] want [{}]", inp, got, want));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn a40_g2p_pt_normalize_dates_money_times_and_units_in_a_sentence() {
    assert_eq!(norm("R$ 3,99"), "três reais e noventa e nove centavos");
    assert_eq!(norm("R$12,5"), "doze reais e cinquenta centavos");
    assert_eq!(norm("R$ 0,01"), "um centavo");
    assert_eq!(norm("R$ 1.200,00"), "mil e duzentos reais");
    assert_eq!(norm("R$ 0"), "zero reais");
    assert_eq!(norm("32/13/2000"), "trinta e dois barra treze barra dois mil");
    assert_eq!(norm("5 h"), "cinco horas");
    assert_eq!(norm("1 h"), "uma hora");
}

#[test]
fn a40_g2p_pt_normalize_composes_accents_and_lowercases() {
    assert_eq!(norm("CAFE\u{301}"), "café");
    assert_eq!(norm("a\u{303}o"), "ão");
    assert_eq!(norm("c\u{327}"), "ç");
    assert_eq!(norm("ÁÉÍÓÚ ÂÊÔ ÃÕ Ç"), "áéíóú âêô ãõ ç");
    assert_eq!(norm("E\u{301}"), "é");
    // a lone combining mark is dropped
    assert_eq!(norm("\u{301}a"), "a");
}

#[test]
fn a40_g2p_pt_normalize_drops_what_it_cannot_read_and_never_emits_digits() {
    let inputs = ["😀😀 oi 😀", "مرحبا بالعالم", "привет мир", "你好 世界", "a\u{0}b\u{7}c", "x²y³", "٣٤٥", "tab\there", "ñandú"];
    for s in inputs {
        let n = norm(s);
        assert!(!n.chars().any(|c| c.is_ascii_digit()), "{} -> {}", s, n);
        assert!(n.chars().all(|c| super::pt_norm::is_letter(c) || " ,;:.?!\u{2014}-\n".contains(c)), "{} -> [{}]", s, n);
    }
    assert_eq!(norm("😀😀 oi 😀"), "oi");
    assert_eq!(norm("a\u{0}b"), "a b");
}

#[test]
fn a40_g2p_pt_normalize_pause_marks_and_paragraphs() {
    assert_eq!(norm("sim; não: talvez"), "sim; não: talvez");
    assert_eq!(norm("a,,b"), "a, b");
    assert_eq!(norm("?a"), "a");
    assert_eq!(norm("a ... b"), "a. b");
    assert_eq!(norm("a – b"), "a \u{2014} b");
    assert_eq!(norm("- a"), "a");
    assert_eq!(norm("a\nb"), "a b");
    assert_eq!(norm("a\n\n\n\nb"), "a\n\nb");
    assert_eq!(norm("\n\na"), "a");
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn a40_g2p_pt_normalize_is_idempotent_on_the_sentences_and_on_random_text() {
    for (inp, _) in SENTENCES {
        let once = norm(inp);
        assert_eq!(norm(&once), once, "[{}]", inp);
    }
    let pieces = [
        "a", "casa", "ç", "ã", "é", "1", "2", "0", "10", "1,5", "3.000", ",", ".", "-", " ", "  ", "\n", "\n\n", "r$", "R$ 5,00", "%", "/", ":", "h", "10h30", "º", "ª", "m", "kg", "!", "?", "(", ")", "e", "—", "–", "www.x.com", "a@b.c", "dr.", "etc.", "22/12/2026", "1º", "😀", "\"", "'", "_", "*", "+", "=", "e-mail", "-a", "a-", "--",
    ];
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..3000 {
        let n = 1 + (xorshift(&mut st) % 14) as usize;
        let mut s = String::new();
        for _ in 0..n {
            s.push_str(pieces[(xorshift(&mut st) % pieces.len() as u64) as usize]);
            if xorshift(&mut st) % 3 == 0 {
                s.push(' ');
            }
        }
        let once = norm(&s);
        assert!(!once.chars().any(|c| c.is_ascii_digit()), "[{}] -> [{}]", s, once);
        assert_eq!(norm(&once), once, "[{}] -> [{}]", s, once);
    }
}

// ----------------------------------------------------------------------------------------------- g2p

fn words_of(segs: &[Seg]) -> Vec<(String, String)> {
    segs.iter()
        .filter_map(|s| match s {
            Seg::Word { text, phones } => Some((text.clone(), ascii_string(phones))),
            _ => None,
        })
        .collect()
}

fn pauses_of(segs: &[Seg]) -> Vec<PauseKind> {
    segs.iter()
        .filter_map(|s| match s {
            Seg::Pause(k) => Some(*k),
            _ => None,
        })
        .collect()
}

#[test]
fn a40_g2p_pt_ipa_string_of_a_phrase() {
    let segs = g2p("casa, mesa.", PtVariant::Br);
    assert_eq!(ipa_string(&segs), "\u{02C8}kaz\u{0250}, \u{02C8}mez\u{0250}.");
}

#[test]
fn a40_g2p_pt_pauses_and_their_order() {
    let segs = g2p("Oi? Sim! Claro. Talvez, quem sabe", PtVariant::Br);
    assert_eq!(pauses_of(&segs), vec![PauseKind::Question, PauseKind::Exclamation, PauseKind::Period, PauseKind::Comma]);
    assert_eq!(words_of(&segs).len(), 6);
}

#[test]
fn a40_g2p_pt_paragraph_and_dash_pauses() {
    assert_eq!(pauses_of(&g2p("a\n\nb", PtVariant::Br)), vec![PauseKind::Paragraph]);
    let segs = g2p("sim — não", PtVariant::Br);
    assert!(matches!(segs.as_slice(), [Seg::Word { .. }, Seg::Pause(PauseKind::Dash), Seg::Word { .. }]));
}

#[test]
fn a40_g2p_pt_no_words_no_segments_and_no_leading_or_repeated_pause() {
    assert!(g2p("", PtVariant::Br).is_empty());
    assert!(g2p("   ", PtVariant::Br).is_empty());
    assert!(g2p("...", PtVariant::Br).is_empty());
    assert!(g2p("?!", PtVariant::Br).is_empty());
    let segs = g2p("oi... tchau", PtVariant::Br);
    assert_eq!(pauses_of(&segs), vec![PauseKind::Period]);
}

#[test]
fn a40_g2p_pt_hyphen_compounds_are_separate_words_with_their_own_stress() {
    let segs = g2p("guarda-chuva", PtVariant::Br);
    let w = words_of(&segs);
    assert_eq!(w.len(), 2);
    assert_eq!(w[0], ("guarda".to_string(), "' g w a r d 6".to_string()));
    assert_eq!(w[1], ("chuva".to_string(), "' S u v 6".to_string()));
    assert!(pauses_of(&segs).is_empty());
}

#[test]
fn a40_g2p_pt_a_word_without_a_vowel_is_spelled() {
    let segs = g2p("cpf", PtVariant::Br);
    let w = words_of(&segs);
    assert_eq!(w.len(), 3);
    assert_eq!(w[0], ("cê".to_string(), "' s e".to_string()));
    assert_eq!(w[1], ("pê".to_string(), "' p e".to_string()));
    assert_eq!(w[2], ("éfe".to_string(), "' E f I".to_string()));
    // an h alone has a name too
    assert_eq!(words_of(&g2p("h", PtVariant::Br)).len(), 1);
}

#[test]
fn a40_g2p_pt_numbers_in_a_sentence_reach_the_phones() {
    let segs = g2p("Tenho 2 gatos.", PtVariant::Br);
    let w = words_of(&segs);
    assert_eq!(w.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(), vec!["tenho", "dois", "gatos"]);
    assert_eq!(w[1].1, "' d o j s");
}

#[test]
fn a40_g2p_pt_every_word_of_the_sentences_has_phones() {
    for (inp, _) in SENTENCES {
        for (t, p) in words_of(&g2p(inp, PtVariant::Br)) {
            assert!(!p.is_empty(), "[{}]: the word [{}] has no phone", inp, t);
            assert!(!p.contains('?'), "[{}]: [{}] has a phone outside the inventory", inp, t);
        }
    }
}

#[test]
fn a40_g2p_pt_arbitrary_text_never_panics_and_every_word_has_a_phone() {
    let inputs = [
        "😀😀😀",
        "\u{202E}abc\u{202C} مرحبا",
        "\u{0}\u{1}\u{2}\u{7}\u{1b}[31m",
        "ñ ü ö ä ß œ æ",
        "\u{301}\u{301}\u{301}",
        "a\u{301}\u{302}\u{303}\u{308}\u{327}b",
        "ǅǆǈ",
        "İstanbul",
        "ﬁ ﬂ",
        "r$ r$ r$",
        "-- - --- -",
        "1/2/3/4/5",
        "99999999999999999999999999",
        "h h h h",
        "xyz qwk",
        "ç ç ç",
        "ão ãe õe",
        "gü qü",
    ];
    for s in inputs {
        let segs = g2p(s, PtVariant::Br);
        for (t, p) in words_of(&segs) {
            assert!(!p.is_empty(), "[{}]: the word [{}] has no phone", s, t);
        }
    }
    // pseudo-random letter soup
    let alphabet: Vec<char> = "abcdefghijklmnopqrstuvwxyzáàâãçéêíóôõúü -".chars().collect();
    let mut st = 0x1234_5678_9ABC_DEF1u64;
    for _ in 0..2000 {
        let n = 1 + (xorshift(&mut st) % 12) as usize;
        let s: String = (0..n).map(|_| alphabet[(xorshift(&mut st) % alphabet.len() as u64) as usize]).collect();
        for (t, p) in words_of(&g2p(&s, PtVariant::Br)) {
            assert!(!p.is_empty(), "[{}]: the word [{}] has no phone", s, t);
            assert!(!p.contains('?'), "[{}]: [{}] has a phone outside the inventory", s, t);
        }
    }
}

#[test]
fn a40_g2p_pt_the_text_size_cap() {
    let big = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big, PtVariant::Br), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big, PtVariant::Br), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert!(g2p(&big, PtVariant::Br).is_empty());
    assert!(normalize(&big, PtVariant::Br).is_empty());
    // one megabyte is refused without being processed
    let mega = "casa ".repeat(200_000);
    assert!(mega.len() >= 1_000_000);
    let t = std::time::Instant::now();
    assert_eq!(try_normalize(&mega, PtVariant::Br), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert!(t.elapsed().as_secs() < 5);
    // exactly at the cap it works, in bounded time
    let exact: String = "casa ".repeat(MAX_TEXT_CHARS / 5);
    assert_eq!(exact.chars().count(), MAX_TEXT_CHARS);
    let t = std::time::Instant::now();
    let segs = g2p_text(&exact, PtVariant::Br).unwrap();
    assert_eq!(words_of(&segs).len(), MAX_TEXT_CHARS / 5);
    assert!(t.elapsed().as_secs() < 30, "took {:?}", t.elapsed());
    // a single enormous word does not blow up either
    let word = "a".repeat(MAX_TEXT_CHARS);
    let t = std::time::Instant::now();
    let segs = g2p_text(&word, PtVariant::Br).unwrap();
    assert_eq!(words_of(&segs).len(), 1);
    assert!(t.elapsed().as_secs() < 30, "took {:?}", t.elapsed());
}

#[test]
fn a40_g2p_pt_the_european_variant_is_refused_with_a_coded_error() {
    assert_eq!(try_normalize("casa", PtVariant::Pt), Err(ERR_VARIANT_UNSUPPORTED.to_string()));
    assert_eq!(g2p_text("casa", PtVariant::Pt), Err(ERR_VARIANT_UNSUPPORTED.to_string()));
    assert!(g2p("casa", PtVariant::Pt).is_empty());
    assert!(normalize("casa", PtVariant::Pt).is_empty());
}

// ----------------------------------------------------------------------------------------------- plants: a test aimed at each

#[test]
fn a40_g2p_pt_plant_palatalization_t_d_before_i() {
    assert_eq!(phones_of("tipo"), "' tS i p U");
    assert_eq!(phones_of("dia"), "' dZ i 6");
    assert_eq!(phones_of("leite"), "' l e j tS I");
}

#[test]
fn a40_g2p_pt_plant_final_e_and_o_are_reduced_after_the_stress() {
    assert_eq!(phones_of("parte"), "' p a r tS I");
    assert_eq!(phones_of("gato"), "' g a t U");
    assert_eq!(phones_of("casa"), "' k a z 6");
}

#[test]
fn a40_g2p_pt_plant_oxytone_endings() {
    assert_eq!(phones_of("animal"), "6~ n i~ ' m a w");
    assert_eq!(phones_of("jornal"), "Z o r ' n a w");
    assert_eq!(phones_of("falar"), "f a ' l a r");
}

#[test]
fn a40_g2p_pt_plant_x_between_vowels_is_sh() {
    assert_eq!(phones_of("caixa"), "' k a j S 6");
    assert_eq!(phones_of("roxo"), "' R o S U");
}

#[test]
fn a40_g2p_pt_plant_s_between_vowels_is_z() {
    assert_eq!(phones_of("casa"), "' k a z 6");
    assert_eq!(phones_of("asa"), "' a z 6");
    assert_eq!(phones_of("pasta"), "' p a s t 6");
}

#[test]
fn a40_g2p_pt_plant_nasal_vowels() {
    assert_eq!(phones_of("campo"), "' k 6~ p U");
    assert_eq!(phones_of("cama"), "' k 6~ m 6");
    assert_eq!(phones_of("bem"), "' b e~ j");
}

#[test]
fn a40_g2p_pt_plant_coda_l_is_w() {
    assert_eq!(phones_of("alto"), "' a w t U");
    assert_eq!(phones_of("calça"), "' k a w s 6");
}

#[test]
fn a40_g2p_pt_plant_digraphs_ch_rr_lh() {
    assert_eq!(phones_of("chave"), "' S a v I");
    assert_eq!(phones_of("carro"), "' k a R U");
    assert_eq!(phones_of("filho"), "' f i L U");
}

#[test]
fn a40_g2p_pt_plant_tilde_ao_is_nasal() {
    assert_eq!(phones_of("pão"), "' p 6~ w");
    assert_eq!(phones_of("limão"), "l i~ ' m 6~ w");
}

#[test]
fn a40_g2p_pt_plant_silent_u_in_que_qui_gue_gui() {
    assert_eq!(phones_of("queijo"), "' k e j Z U");
    assert_eq!(phones_of("quilo"), "' k i l U");
    assert_eq!(phones_of("quando"), "' k w 6~ d U");
}

#[test]
fn a40_g2p_pt_plant_epenthetic_i() {
    assert_eq!(phones_of("pacto"), "' p a k i t U");
    assert_eq!(phones_of("club"), "' k l u b i");
}

#[test]
fn a40_g2p_pt_plant_number_grammar() {
    // "e" between hundreds and tens, "mil" without "um", the first of the month
    assert_eq!(num::cardinal(101).unwrap(), "cento e um");
    assert_eq!(num::cardinal(1000).unwrap(), "mil");
    assert_eq!(num::date_words(1, 6, 2020).unwrap(), "primeiro de junho de dois mil e vinte");
}
