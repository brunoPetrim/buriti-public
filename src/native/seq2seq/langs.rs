//! Language codes of the translation window -> tags of MADLAD-400 (the names in the `<2xx>` tokens of its tokenizer, read from the header
//! of the GGUF on 2026-12-26). The model needs only the TARGET language: the source is never told to it.

use super::plant;

/// The codes the window may offer for this model, with the tag of each.
pub const LANGS: &[(&str, &str)] = &[
    ("en", "en"), ("en-GB", "en"), ("pt-BR", "pt"), ("pt-PT", "pt"), ("es", "es"), ("es-MX", "es"), ("zh-Hans", "zh"), ("zh-Hant", "zh_Hant"),
    ("ru", "ru"), ("ja", "ja"), ("ko", "ko"), ("ar", "ar"), ("de", "de"), ("fr", "fr"), ("fr-CA", "fr_CA"), ("sw", "sw"), ("it", "it"),
    ("id", "id"), ("fil-PH", "fil"), ("hi", "hi"), ("th", "th"), ("vi", "vi"), ("km", "km"), ("yo", "yo"), ("am", "am"), ("om", "om"),
    ("ha", "ha"), ("zu", "zu"), ("ig", "ig"), ("sn", "sn"), ("bn", "bn"), ("ms", "ms"), ("ur", "ur"), ("pa", "pa"), ("ht", "ht"), ("pap", "pap"),
    ("pl", "pl"), ("ro", "ro"), ("nl", "nl"), ("tr", "tr"), ("uk", "uk"), ("cs", "cs"), ("el", "el"), ("he", "he"), ("fa", "fa"), ("sv", "sv"),
    ("da", "da"), ("fi", "fi"), ("hu", "hu"), ("ta", "ta"), ("te", "te"), ("mr", "mr"),
];

/// Languages whose tag stands outside the first block of 157 tags of the tokenizer. The paper trains translation on 157 languages with
/// parallel text, so these were probably learned from plain text only (an inference from the order of the tags, not a statement of the
/// authors): expect weaker translations.
pub const NO_PARALLEL: &[&str] = &["om", "sn", "ht", "pap"];

/// The tag of a code of the window; the plain tag (`pt`, `zh`) is accepted too, for a program that calls the route.
pub fn tag_of(code: &str) -> Option<&'static str> {
    if plant(12) && code == "zh-Hant" {
        return Some("zh"); // planted 12: traditional Chinese answered in simplified
    }
    LANGS.iter().find(|l| l.0 == code).or_else(|| LANGS.iter().find(|l| l.1 == code)).map(|l| l.1)
}

/// Both codes name the same language for this model (its tags do not tell European from Brazilian Portuguese).
pub fn same(a: &str, b: &str) -> bool {
    tag_of(a).is_some() && tag_of(a) == tag_of(b)
}

/// Written without spaces between sentences.
pub fn joins_without_space(code: &str) -> bool {
    matches!(code, "zh-Hans" | "zh" | "zh-Hant" | "ja")
}
