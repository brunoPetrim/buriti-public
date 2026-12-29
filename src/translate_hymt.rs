//! Hy-MT3 in the Translate window (a70, ROADMAP 147): a chat model made for translation, asked with the "Default Translation" prompt of its card
//! (tencent/Hy-MT3-1.8B, read on 2026-12-28; no system message, the target language by its full English name, the source language not told). The
//! table is the "Supported Languages" list of the card: 102 languages. What it does NOT have and the interface has: Yoruba, Oromo, Hausa, Zulu, Igbo,
//! Shona and Papiamento. It has one name for each of English, Portuguese, Spanish and French, so the regional codes of the window mean the same.
//!
//! Planted bugs (`BURITI_PLANT_A70_HYMT=n`): 1 the code instead of the name in the prompt, 2 regional codes count as two languages, 3 traditional Chinese asked
//! as plain Chinese, 4 an unknown source is accepted, 5 the file of another model is taken as Hy-MT3.

use crate::errcode::coded;

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A70_HYMT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[cfg(not(test))]
fn plant(_: u32) -> bool {
    false
}

/// (code of the window, name the prompt uses, abbreviation of the card).
pub const LANGS: &[(&str, &str, &str)] = &[
    ("zh-Hans", "Chinese", "zh"), ("it", "Italian", "it"), ("km", "Khmer", "km"), ("en", "English", "en"), ("en-GB", "English", "en"),
    ("de", "German", "de"), ("my", "Burmese", "my"), ("fr", "French", "fr"), ("fr-CA", "French", "fr"), ("vi", "Vietnamese", "vi"),
    ("fa", "Persian", "fa"), ("pt-BR", "Portuguese", "pt"), ("pt-PT", "Portuguese", "pt"), ("ms", "Malay", "ms"), ("gu", "Gujarati", "gu"),
    ("es", "Spanish", "es"), ("es-MX", "Spanish", "es"), ("id", "Indonesian", "id"), ("ur", "Urdu", "ur"), ("ja", "Japanese", "ja"),
    ("fil-PH", "Filipino", "tl"), ("te", "Telugu", "te"), ("tr", "Turkish", "tr"), ("hi", "Hindi", "hi"), ("mr", "Marathi", "mr"),
    ("ru", "Russian", "ru"), ("zh-Hant", "Traditional Chinese", "zh-TR"), ("he", "Hebrew", "he"), ("ar", "Arabic", "ar"), ("pl", "Polish", "pl"),
    ("bn", "Bengali", "bn"), ("ko", "Korean", "ko"), ("cs", "Czech", "cs"), ("ta", "Tamil", "ta"), ("th", "Thai", "th"), ("nl", "Dutch", "nl"),
    ("uk", "Ukrainian", "uk"), ("bo", "Tibetan", "bo"), ("mn-Mong", "Traditional Mongolian", "mn"), ("yue", "Cantonese", "yue"),
    ("kk-Arab", "Arabic Kazakh", "kk"), ("ug", "Uyghur", "ug"), ("el", "Greek", "el"), ("cy", "Welsh", "cy"), ("si", "Sinhala", "si"),
    ("ro", "Romanian", "ro"), ("ca", "Catalan", "ca"), ("pa", "Punjabi", "pa"), ("hu", "Hungarian", "hu"), ("gl", "Galician", "gl"),
    ("sd", "Sindhi", "sd"), ("bg", "Bulgarian", "bg"), ("eu", "Basque", "eu"), ("as", "Assamese", "as"), ("sr", "Serbian", "sr"),
    ("af", "Afrikaans", "af"), ("or", "Odia", "or"), ("hr", "Croatian", "hr"), ("lb", "Luxembourgish", "lb"), ("kn", "Kannada", "kn"),
    ("sk", "Slovak", "sk"), ("mt", "Maltese", "mt"), ("ml", "Malayalam", "ml"), ("sl", "Slovenian", "sl"), ("eo", "Esperanto", "eo"),
    ("sa", "Sanskrit", "sa"), ("sq", "Albanian", "sq"), ("yi", "Yiddish", "yi"), ("lo", "Lao", "lo"), ("mk", "Macedonian", "mk"),
    ("hy", "Armenian", "hy"), ("jv", "Javanese", "jv"), ("be", "Belarusian", "be"), ("ka", "Georgian", "ka"), ("su", "Sundanese", "su"),
    ("lt", "Lithuanian", "lt"), ("az", "Azerbaijani", "az"), ("ceb", "Cebuano", "ceb"), ("lv", "Latvian", "lv"), ("uz", "Uzbek", "uz"),
    ("war", "Waray", "war"), ("et", "Estonian", "et"), ("ky", "Kyrgyz", "ky"), ("sw", "Swahili", "sw"), ("fi", "Finnish", "fi"),
    ("tk", "Turkmen", "tk"), ("am", "Amharic", "am"), ("sv", "Swedish", "sv"), ("tg", "Tajik", "tg"), ("so", "Somali", "so"), ("da", "Danish", "da"),
    ("tt", "Tatar", "tt"), ("mg", "Malagasy", "mg"), ("nb", "Norwegian", "nb"), ("ba", "Bashkir", "ba"), ("ht", "Haitian Creole", "ht"),
    ("nn", "Norwegian Nynorsk", "nn"), ("ku", "Kurdish", "ku"), ("kk-Cyrl", "Cyrillic Kazakh", "kk-Cyrl"), ("is", "Icelandic", "is"),
    ("ckb", "Central Kurdish", "ckb"), ("mn-Cyrl", "Cyrillic Mongolian", "mn-Cyrl"), ("ga", "Irish", "ga"), ("ps", "Pashto", "ps"),
    ("gd", "Scottish Gaelic", "gd"), ("ne", "Nepali", "ne"),
];

pub const ID: &str = "hy-mt3-1.8b";

pub fn is_id(id: &str) -> bool {
    id == ID
}

/// Other sizes and quantizations of the family (`Hy-MT3-1.8B-Q8_0.gguf`, `Hy-MT3-7B-...`).
pub fn is_file(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.ends_with(".gguf") && (l.contains("hy-mt3") || (plant(5) && l.contains("-mt")))
}

/// The row of a code; the abbreviation of the card is accepted too, for a program that calls the route (`pt`, `zh`).
fn row(code: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    LANGS.iter().find(|l| l.0 == code).or_else(|| LANGS.iter().find(|l| l.2 == code))
}

/// Both codes are one language for this model.
pub fn same(a: &str, b: &str) -> bool {
    match (row(a), row(b)) {
        (Some(x), Some(y)) => x.2 == y.2 && (!plant(2) || a == b),
        _ => false,
    }
}

/// The user message. `source` is only checked (`auto` = not given): the prompt of the card has no place for it.
pub fn prompt(source: &str, target: &str, text: &str) -> Result<String, String> {
    if text.trim().is_empty() || text.chars().count() > crate::translate::MAX_CHARS || same(source, target) {
        return Err(coded("err_tr_bad_request", &[], "The translation request is invalid (a model, a target language and a text are required; the text has at most 20,000 characters)."));
    }
    let missing = |code: &str| coded("err_tr_lang_model", &[code], format!("This translation model does not have the language '{code}'."));
    let t = row(target).ok_or_else(|| missing(target))?;
    if source != "auto" && row(source).is_none() && !plant(4) {
        return Err(missing(source));
    }
    let name = if plant(1) {
        t.0
    } else if plant(3) && t.2 == "zh-TR" {
        "Chinese"
    } else {
        t.1
    };
    Ok(format!("Translate the following text into {name}. Note that you should only output the translated result without any additional explanation:\n\n{}", text.trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(s: &str, t: &str, x: &str) -> String {
        crate::errcode::parse(&prompt(s, t, x).expect_err("refused")).expect("a coded error").0
    }

    #[test]
    fn a70_hymt_the_prompt_is_the_one_of_the_card() {
        let want = |l: &str| format!("Translate the following text into {l}. Note that you should only output the translated result without any additional explanation:\n\nHi. You?");
        assert_eq!(prompt("auto", "pt-BR", "  Hi. You?\n").unwrap(), want("Portuguese"));
        assert_eq!(prompt("en", "zh-Hant", "Hi. You?").unwrap(), want("Traditional Chinese"));
        assert_eq!(prompt("en", "zh", "Hi. You?").unwrap(), want("Chinese"), "the abbreviation of the card");
        assert_eq!(prompt("en", "ht", "Hi. You?").unwrap(), want("Haitian Creole"), "the name of the card, not the one of the page");
    }

    #[test]
    fn a70_hymt_what_the_model_does_not_have_is_refused() {
        for l in ["yo", "om", "ha", "zu", "ig", "sn", "pap", "klingon", "auto"] {
            assert_eq!(code("en", l, "x"), "err_tr_lang_model", "{l}");
        }
        assert_eq!(code("yo", "en", "x"), "err_tr_lang_model");
        assert_eq!(code("pt-PT", "pt-BR", "Oi"), "err_tr_bad_request", "one name for both");
        assert_eq!(code("en", "pt-BR", "  "), "err_tr_bad_request");
        assert_eq!(code("en", "pt-BR", &"x".repeat(crate::translate::MAX_CHARS + 1)), "err_tr_bad_request");
        assert!(!same("zh-Hans", "zh-Hant") && same("en", "en-GB") && !same("yo", "yo"));
    }

    #[test]
    fn a70_hymt_the_table_has_the_102_languages_of_the_card() {
        let cards: std::collections::BTreeSet<&str> = LANGS.iter().map(|l| l.2).collect();
        let codes: std::collections::BTreeSet<&str> = LANGS.iter().map(|l| l.0).collect();
        assert_eq!((cards.len(), codes.len()), (102, LANGS.len()));
        assert!(LANGS.iter().all(|l| l.1.starts_with(|c: char| c.is_ascii_uppercase())));
    }

    #[test]
    fn a70_hymt_files_of_the_family_are_known_by_name() {
        assert!(is_file("Hy-MT3-1.8B-Q8_0.gguf") && is_file("hy-mt3-7b-q4_k_m.gguf"));
        assert!(!is_file("madlad400-3b-mt-q4_k_m.gguf") && !is_file("Hy-MT3-1.8B.txt") && !is_file("translategemma-4b-it-Q4_K_M.gguf"));
        assert!(crate::catalog::find(ID).is_some_and(|e| e.translation && is_file(e.file)), "the id is the one of the catalog");
    }
}
