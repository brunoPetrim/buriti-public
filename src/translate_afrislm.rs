//! TranslatePsy-AfriSLM in the Translate window (a74): a chat model made for translation between English and 19 African languages (a full
//! fine-tune of Qwen3.5-2B by Tether AI Research, shared by QVAC), asked with the "strict translation prompt" of its card
//! (qvac/TranslatePsy-AfriSLM-2B-Q4-GGUF, read on 2026-12-30): a system message AND a user message, both languages by their full English name,
//! temperature 0. The table is the language list of the card. The card evaluates English to and from each of the 19 languages, both directions,
//! and nothing else, so only pairs with English on one side are accepted here.
//!
//! The prompt has a place for the SOURCE language, so "detect" cannot be passed on: with an African target the source is taken as English (the
//! only pair the model has for that target); with an English target the request is refused, because the source could be any of the 19.
//!
//! The card says the fine-tuning left out reasoning data and the model does not think: the request turns the thinking of the Qwen3.5 template off
//! (`sampling`).
//!
//! Planted bugs (`BURITI_PLANT_A74_AFRI=n`): 1 the code instead of the name in the prompt, 2 no system message, 3 a pair without English is accepted,
//! 4 "detect" into English is accepted, 5 the file of another model is taken as this family, 6 the full stop after the text is dropped, 7 the
//! `Translation:` ending is dropped, 8 the space that ends the system message is dropped, 9 the thinking is left on, 10 the two languages change
//! places in the prompt.

use crate::{
    engine::{ChatMsg, SamplingOpts},
    errcode::coded,
};

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A74_AFRI").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[cfg(not(test))]
fn plant(_: u32) -> bool {
    false
}

/// (code of the window, name the prompt uses). The names are the ones of the card.
pub const LANGS: &[(&str, &str)] = &[
    ("en", "English"), ("en-GB", "English"), ("af", "Afrikaans"), ("am", "Amharic"), ("ha", "Hausa"), ("ig", "Igbo"), ("rw", "Kinyarwanda"),
    ("ln", "Lingala"), ("lg", "Luganda"), ("mg", "Malagasy"), ("ny", "Nyanja"), ("om", "Oromo"), ("sn", "Shona"), ("so", "Somali"),
    ("st", "Southern Sotho"), ("sw", "Swahili"), ("tn", "Tswana"), ("wo", "Wolof"), ("xh", "Xhosa"), ("yo", "Yoruba"), ("zu", "Zulu"),
];

/// The codes of the window that are English, the language one side of every pair must be.
pub const ENGLISH: &[&str] = &["en", "en-GB"];

pub const ID: &str = "afrislm-2b";

pub fn is_id(id: &str) -> bool {
    id == ID
}

/// Other sizes and quantizations of the family (`TranslatePsy-AfriSLM-0.8B-Q4_K_M-imat.gguf`, `TranslatePsy-AfriSLM-4B-Q8_0.gguf`).
pub fn is_file(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.ends_with(".gguf") && !l.contains("mmproj") && (l.contains("translatepsy-afrislm") || (plant(5) && l.contains("translate")))
}

fn name_of(code: &str) -> Option<&'static str> {
    LANGS.iter().find(|l| l.0 == code).map(|l| l.1)
}

fn is_english(code: &str) -> bool {
    ENGLISH.contains(&code)
}

/// Both codes are one language for this model.
pub fn same(a: &str, b: &str) -> bool {
    match (name_of(a), name_of(b)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

/// The thinking of the base model's template is turned off: the model was trained without reasoning data.
pub fn sampling() -> SamplingOpts {
    SamplingOpts { enable_thinking: if plant(9) { None } else { Some(false) }, ..Default::default() }
}

/// The system and the user message of the card. `source` may be `auto` only when the target is not English (the source is then English).
pub fn messages(source: &str, target: &str, text: &str) -> Result<Vec<ChatMsg>, String> {
    if text.trim().is_empty() || text.chars().count() > crate::translate::MAX_CHARS || same(source, target) {
        return Err(coded("err_tr_bad_request", &[], "The translation request is invalid (a model, a target language and a text are required; the text has at most 20,000 characters)."));
    }
    let missing = |code: &str| coded("err_tr_lang_model", &[code], format!("This translation model does not have the language '{code}'."));
    let t = name_of(target).ok_or_else(|| missing(target))?;
    let s = if source == "auto" {
        // the model cannot detect: into English the source could be any of the 19 languages
        if is_english(target) && !plant(4) {
            return Err(missing(source));
        }
        "English"
    } else {
        name_of(source).ok_or_else(|| missing(source))?
    };
    if !(is_english(target) || source == "auto" || is_english(source) || plant(3)) {
        // only English to and from the 19 languages was trained and evaluated
        let pair = format!("{source} > {target}");
        return Err(missing(&pair));
    }
    let (s, t) = if plant(1) {
        (if source == "auto" { "en" } else { source }, target)
    } else if plant(10) {
        (t, s)
    } else {
        (s, t)
    };
    let system = format!(
        "You are a professional {s} to {t} translator. Your goal is to accurately convey the meaning and nuances of the original {s} text while adhering to {t} grammar, vocabulary, and cultural sensitivities. Produce only the {t} translation, without any additional explanations or commentary.{}",
        if plant(8) { "" } else { " " }
    );
    let user = format!("Please translate the following {s} text into {t}: {}{}{}", text.trim(), if plant(6) { "" } else { "." }, if plant(7) { "" } else { "\n\nTranslation:" });
    let mut out = vec![];
    if !plant(2) {
        out.push(ChatMsg { role: "system".into(), content: system });
    }
    out.push(ChatMsg { role: "user".into(), content: user });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(s: &str, t: &str, x: &str) -> String {
        crate::errcode::parse(&messages(s, t, x).expect_err("refused")).expect("a coded error").0
    }

    fn pair(s: &str, t: &str, x: &str) -> Vec<(String, String)> {
        messages(s, t, x).expect("accepted").into_iter().map(|m| (m.role, m.content)).collect()
    }

    /// The two messages written out in full, the way the card builds them for English to Swahili.
    #[test]
    fn a74_afri_the_two_messages_are_the_ones_of_the_card() {
        let system = "You are a professional English to Swahili translator. Your goal is to accurately convey the meaning and nuances of the original English text while adhering to Swahili grammar, vocabulary, and cultural sensitivities. Produce only the Swahili translation, without any additional explanations or commentary. ";
        let user = "Please translate the following English text into Swahili: How are you today?.\n\nTranslation:";
        let want = vec![("system".to_string(), system.to_string()), ("user".to_string(), user.to_string())];
        assert_eq!(pair("en", "sw", "  How are you today?\n"), want);
        assert_eq!(pair("auto", "sw", "How are you today?"), want, "detect with an African target means English");
        assert_eq!(pair("en-GB", "sw", "How are you today?"), want, "one name for both English codes");
    }

    #[test]
    fn a74_afri_the_other_direction_names_both_languages_in_their_places() {
        let m = pair("st", "en", "Lumela");
        assert_eq!(m.len(), 2);
        assert!(m[0].0 == "system" && m[0].1.starts_with("You are a professional Southern Sotho to English translator. ") && m[0].1.contains("the original Southern Sotho text while adhering to English grammar"), "{}", m[0].1);
        assert!(m[0].1.ends_with("Produce only the English translation, without any additional explanations or commentary. "), "{:?}", m[0].1);
        assert_eq!(m[1], ("user".to_string(), "Please translate the following Southern Sotho text into English: Lumela.\n\nTranslation:".to_string()));
        // every language of the table goes by its name, never by its code, on both sides
        for (c, n) in LANGS.iter().filter(|l| !ENGLISH.contains(&l.0)) {
            let to = pair("en", c, "x");
            assert!(to[0].1.contains(&format!("English to {n} translator")) && to[1].1.starts_with(&format!("Please translate the following English text into {n}: x.")), "{c}");
            let from = pair(c, "en", "x");
            assert!(from[0].1.contains(&format!("professional {n} to English translator")) && from[1].1.starts_with(&format!("Please translate the following {n} text into English: x.")), "{c}");
        }
    }

    #[test]
    fn a74_afri_only_pairs_with_english_are_accepted() {
        // neither side is English
        assert_eq!(code("sw", "yo", "x"), "err_tr_lang_model");
        assert_eq!(code("zu", "xh", "x"), "err_tr_lang_model");
        let e = messages("sw", "yo", "x").unwrap_err();
        assert!(crate::errcode::parse(&e).unwrap().1.iter().any(|a| a == "sw > yo"), "the refusal names the pair: {e}");
        // languages the card does not list, in the window or not
        for l in ["pt-BR", "fr", "ar", "pap", "ht", "klingon"] {
            assert_eq!(code("en", l, "x"), "err_tr_lang_model", "{l}");
            assert_eq!(code(l, "en", "x"), "err_tr_lang_model", "{l}");
        }
        assert_eq!(code("en", "auto", "x"), "err_tr_lang_model");
        assert_eq!(code("en", "en-GB", "Hi"), "err_tr_bad_request", "one language");
        assert_eq!(code("sw", "sw", "Hi"), "err_tr_bad_request");
        assert_eq!(code("en", "sw", "  "), "err_tr_bad_request");
        assert_eq!(code("en", "sw", &"x".repeat(crate::translate::MAX_CHARS + 1)), "err_tr_bad_request");
        assert!(same("en", "en-GB") && !same("en", "sw") && !same("pt-BR", "pt-BR"));
    }

    #[test]
    fn a74_afri_detect_into_english_is_refused() {
        for t in ENGLISH {
            let e = messages("auto", t, "Habari").unwrap_err();
            let (c, args, _) = crate::errcode::parse(&e).expect("a coded error");
            assert_eq!((c.as_str(), args[0].as_str()), ("err_tr_lang_model", "auto"), "{t}");
        }
        assert!(messages("sw", "en", "Habari").is_ok() && messages("auto", "zu", "Hello").is_ok());
    }

    #[test]
    fn a74_afri_the_table_is_english_and_the_19_languages_of_the_card() {
        let names: std::collections::BTreeSet<&str> = LANGS.iter().map(|l| l.1).collect();
        let codes: std::collections::BTreeSet<&str> = LANGS.iter().map(|l| l.0).collect();
        assert_eq!((names.len(), codes.len()), (20, LANGS.len()));
        let card = ["af", "am", "ha", "ig", "rw", "ln", "lg", "mg", "ny", "om", "sn", "so", "st", "sw", "tn", "wo", "xh", "yo", "zu"];
        assert_eq!(LANGS.iter().map(|l| l.0).filter(|c| !ENGLISH.contains(c)).collect::<Vec<_>>(), card);
        assert!(ENGLISH.iter().all(|c| name_of(c) == Some("English")) && LANGS.iter().all(|l| l.1.starts_with(|c: char| c.is_ascii_uppercase())));
        // the eight interface languages the description of the catalog names
        for (c, n) in [("am", "Amharic"), ("ha", "Hausa"), ("ig", "Igbo"), ("om", "Oromo"), ("sn", "Shona"), ("sw", "Swahili"), ("yo", "Yoruba"), ("zu", "Zulu")] {
            assert_eq!(name_of(c), Some(n));
        }
    }

    #[test]
    fn a74_afri_files_of_the_family_are_known_by_name() {
        assert!(is_file("TranslatePsy-AfriSLM-2B-Q4_K_M-imat.gguf") && is_file("translatepsy-afrislm-0.8b-q8_0.gguf") && is_file("TranslatePsy-AfriSLM-4B-Q8_0.gguf"));
        assert!(!is_file("translategemma-4b-it-Q4_K_M.gguf") && !is_file("madlad400-3b-mt-q4_k_m.gguf") && !is_file("Hy-MT3-1.8B-Q4_K_M.gguf"));
        assert!(!is_file("TranslatePsy-AfriSLM-2B.txt") && !is_file("mmproj-TranslatePsy-AfriSLM-2B.gguf") && !is_file("Qwen3.5-2B-Q4_K_M.gguf"));
        assert!(!crate::translate_hymt::is_file("TranslatePsy-AfriSLM-2B-Q4_K_M-imat.gguf"), "and the other families do not take it");
        assert!(crate::catalog::find(ID).is_some_and(|e| e.translation && is_file(e.file)), "the id is the one of the catalog");
    }

    #[test]
    fn a74_afri_the_request_turns_the_thinking_off() {
        let s = sampling();
        assert_eq!(s.enable_thinking, Some(false));
        assert!(s.top_p.is_none() && s.top_k.is_none() && s.seed.is_none() && s.think_limit.is_none(), "nothing else is set");
    }
}
