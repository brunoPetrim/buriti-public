//! Tests of the sentence splitter on hard Portuguese text: abbreviations, decimals, addresses, ellipses, quotes, lists,
//! paragraphs, text without punctuation, very long paragraphs, empty text and text that is only punctuation or emoji.

use super::split::{split_sentences, MAX_SENTENCE_CHARS};

fn texts(t: &str) -> Vec<String> {
    split_sentences(t).into_iter().map(|s| s.text).collect()
}

fn same(got: Vec<String>, want: &[&str]) {
    let want: Vec<String> = want.iter().map(|s| s.to_string()).collect();
    assert_eq!(got, want);
}

/// A dot after an abbreviation or an initial does not end the sentence (plant 13: "Sr." does).
pub(super) fn check_splitter_abbreviations() {
    same(texts("O Sr. Silva chegou. Ele sentou."), &["O Sr. Silva chegou.", "Ele sentou."]);
    same(texts("A Dra. Ana e o Dr. Jo\u{e3}o sa\u{ed}ram! Ser\u{e1}? Sim."), &["A Dra. Ana e o Dr. Jo\u{e3}o sa\u{ed}ram!", "Ser\u{e1}?", "Sim."]);
    same(texts("J. Silva chegou. M. Costa saiu."), &["J. Silva chegou.", "M. Costa saiu."]);
    same(texts("Veja a p\u{e1}g. 12 do livro. Fim."), &["Veja a p\u{e1}g. 12 do livro.", "Fim."]);
    same(texts("A Acme S.A. contratou. Fim."), &["A Acme S.A. contratou.", "Fim."]);
    // a weak abbreviation ends a sentence only when a capital letter follows
    same(texts("Comprei p\u{e3}o, leite, etc. e voltei. Depois comi."), &["Comprei p\u{e3}o, leite, etc. e voltei.", "Depois comi."]);
    same(texts("Comprei p\u{e3}o, leite, etc. Depois comi."), &["Comprei p\u{e3}o, leite, etc.", "Depois comi."]);
}

#[test]
fn a40_tts_abbreviations_do_not_end_a_sentence() {
    check_splitter_abbreviations();
}

/// A dot with no space after it is inside a number or an address (plant 14: it ends the sentence).
pub(super) fn check_splitter_dots_inside_tokens() {
    same(texts("O valor \u{e9} 3.5 reais e 1.000 unidades. Fim."), &["O valor \u{e9} 3.5 reais e 1.000 unidades.", "Fim."]);
    same(texts("O valor \u{e9} 3,5 reais. Fim."), &["O valor \u{e9} 3,5 reais.", "Fim."]);
    same(texts("Visite www.exemplo.com.br agora. Depois, ligue."), &["Visite www.exemplo.com.br agora.", "Depois, ligue."]);
    same(texts("Veja http://a.b/c?d=1.2 hoje. Pronto!"), &["Veja http://a.b/c?d=1.2 hoje.", "Pronto!"]);
    same(texts("Escreva para ana.silva\u{40}exemplo.com.br. Obrigada."), &["Escreva para ana.silva\u{40}exemplo.com.br.", "Obrigada."]);
}

#[test]
fn a40_tts_dots_inside_numbers_and_addresses_do_not_end_a_sentence() {
    check_splitter_dots_inside_tokens();
}

#[test]
fn a40_tts_question_and_exclamation_marks_always_end_a_sentence() {
    same(texts("S\u{e9}rio?! Sim!!! Ok."), &["S\u{e9}rio?!", "Sim!!!", "Ok."]);
    same(texts("Quem? eu? n\u{e3}o."), &["Quem?", "eu?", "n\u{e3}o."]);
}

#[test]
fn a40_tts_an_ellipsis_ends_a_sentence_only_before_a_capital_letter() {
    same(texts("Bem... n\u{e3}o sei. Talvez\u{2026} sim."), &["Bem... n\u{e3}o sei.", "Talvez\u{2026} sim."]);
    same(texts("Espere... Ele chegou."), &["Espere...", "Ele chegou."]);
    same(texts("Espere\u{2026}"), &["Espere\u{2026}"]);
}

#[test]
fn a40_tts_closing_quotes_and_brackets_stay_with_their_sentence() {
    same(texts("Ele disse: \"Vamos embora.\" Depois saiu."), &["Ele disse: \"Vamos embora.\"", "Depois saiu."]);
    same(texts("Foi assim (veja acima.) Fim."), &["Foi assim (veja acima.)", "Fim."]);
}

#[test]
fn a40_tts_a_number_that_opens_a_line_is_a_list_marker_not_a_sentence() {
    same(texts("1. Introdu\u{e7}\u{e3}o ao tema. 2. Desenvolvimento."), &["1. Introdu\u{e7}\u{e3}o ao tema.", "2. Desenvolvimento."]);
    // a number that ends a sentence is a sentence end
    same(texts("Eu tenho 12. Voc\u{ea} tem 15."), &["Eu tenho 12.", "Voc\u{ea} tem 15."]);
}

#[test]
fn a40_tts_text_without_any_punctuation_is_one_sentence() {
    same(texts("sem pontua\u{e7}\u{e3}o nenhuma aqui"), &["sem pontua\u{e7}\u{e3}o nenhuma aqui"]);
    same(texts("  espa\u{e7}os   demais\t no   texto  "), &["espa\u{e7}os demais no texto"]);
}

#[test]
fn a40_tts_nothing_to_say_gives_no_sentence() {
    for t in ["", "   ", "\n\n\n", "...", "?!", "\u{2026}", "\u{1F600}\u{1F600}", "\u{2014} \u{2014} \u{2014}", "( ) [ ] \" \"", ". . .", "!!!"] {
        assert!(split_sentences(t).is_empty(), "{t:?} has nothing to say");
    }
}

#[test]
fn a40_tts_an_emoji_goes_with_the_words_next_to_it_and_alone_it_is_dropped() {
    same(texts("Ol\u{e1}! \u{1F600} Tudo bem? \u{1F44D}"), &["Ol\u{e1}!", "\u{1F600} Tudo bem?"]);
}

#[test]
fn a40_tts_paragraphs_end_sentences_and_a_single_line_break_is_a_space() {
    let s = split_sentences("Primeiro par\u{e1}grafo. Segundo.\n\nTerceiro.\nContinua.\r\n\r\n\r\nQuarto");
    let t: Vec<&str> = s.iter().map(|x| x.text.as_str()).collect();
    assert_eq!(t, vec!["Primeiro par\u{e1}grafo.", "Segundo.", "Terceiro.", "Continua.", "Quarto"]);
    let flags: Vec<bool> = s.iter().map(|x| x.paragraph_after).collect();
    assert_eq!(flags, vec![false, true, false, true, false], "only the last sentence of a paragraph, and never the last of the text");
    // a paragraph that is a single line of text joined across two lines
    same(texts("uma frase que\ncontinua na linha de baixo."), &["uma frase que continua na linha de baixo."]);
}

#[test]
fn a40_tts_a_very_long_paragraph_is_cut_at_commas_and_loses_no_word() {
    let mut t = String::new();
    for i in 0..700 {
        t.push_str("palavra");
        if i % 12 == 11 {
            t.push(',');
        }
        t.push(' ');
    }
    assert!(t.chars().count() > 5000);
    let s = texts(&t);
    assert!(s.len() >= 10, "{} sentences", s.len());
    for (i, x) in s.iter().enumerate() {
        assert!(x.chars().count() <= MAX_SENTENCE_CHARS, "sentence {i} has {} characters", x.chars().count());
        if i + 1 < s.len() {
            assert!(x.ends_with(','), "sentence {i} is cut at a comma: {:?}", &x[x.len().saturating_sub(12)..]);
        }
    }
    let words_in: usize = t.split_whitespace().count();
    let words_out: usize = s.iter().map(|x| x.split_whitespace().count()).sum();
    assert_eq!(words_in, words_out, "no word is lost");
}

#[test]
fn a40_tts_a_text_with_no_space_and_no_punctuation_is_cut_at_the_limit() {
    let t = "a".repeat(1200);
    let s = texts(&t);
    assert_eq!(s.iter().map(|x| x.chars().count()).collect::<Vec<_>>(), vec![500, 500, 200]);
    // a long run of spaces separated words is cut at a space, not inside a word
    let words = "supercalifragilistico ".repeat(60);
    for x in texts(&words) {
        assert!(x.chars().count() <= MAX_SENTENCE_CHARS);
        assert!(x.split_whitespace().all(|w| w == "supercalifragilistico"), "no word is broken: {x:?}");
    }
}

#[test]
fn a40_tts_the_splitter_never_panics_on_odd_text() {
    let odd = ["\u{0}", "\u{200f}\u{202e}abc.def", ".", "..", ".a", "a.", "a. .b", "\"", "\"\"\"", "((((", ")))).", "\u{2026}\u{2026}\u{2026}x", "1.", "1. ", "x \u{0301}.\u{0301} y"];
    for t in odd {
        let _ = split_sentences(t);
    }
    let big = "Ol\u{e1}. ".repeat(20000);
    let s = split_sentences(&big);
    assert_eq!(s.len(), 20000);
}
