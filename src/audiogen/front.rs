//! The text front end of the audio models: one sentence of text -> the string of model symbols the graph is fed with.
//!
//! The only place that talks to the Portuguese front end of `src/tts/` (written by another hand): everything else in
//! `audiogen` works with this small trait, so the engine is tested with a fake front end and a mismatch with `src/tts/`
//! shows up in ONE file.
//!
//! JOIN POINTS (the lead checks them at the first compile): the names used below are
//! `crate::tts::g2p::pt::{PtVariant, Seg, normalize, g2p}` (with `PtVariant::Br`, `Seg::Word { .. }`, `Seg::Pause(kind)`) and
//! `crate::tts::g2p::pt_symbols::to_model_symbols(&[Seg])`. The three functions may return the plain value or a `Result`
//! (the helper traits below accept both), and the kind of a pause is matched by the NAME of its variant (`{kind:?}`), so a
//! rename of a variant does not break the build, it changes the punctuation (a test of `src/tts/` would not see that: look
//! at `pause_symbol` if the speech has odd pauses).

use std::fmt::Display;

use crate::tts::g2p::{self as pt, to_model_symbols, PtVariant, Seg};

/// A front end for one or more languages.
pub(crate) trait FrontEnd: Send + Sync {
    /// The language codes this front end speaks; the first one is the canonical code shown to people.
    fn langs(&self) -> &'static [&'static str];
    /// The model symbols of ONE sentence: words separated by one space, punctuation written right after the word it follows
    /// (`ola, mundo.`), no characters that are not phonemes or punctuation. An empty string means "nothing to say".
    fn phonemes(&self, sentence: &str, lang: &str) -> Result<String, String>;
    /// The most phonemes of one run of the graph (a model that hurries through long texts asks for less).
    fn max_phonemes(&self) -> usize {
        super::engine::MAX_PHON
    }
}

/// Brazilian Portuguese, from the own rules of `src/tts/g2p/pt.rs` and the mapping to the models' symbols.
pub(crate) struct PtFrontEnd;

const PT_LANGS: &[&str] = &["pt-BR", "pt"];

trait IntoText {
    fn into_text(self) -> Result<String, String>;
}
impl IntoText for String {
    fn into_text(self) -> Result<String, String> {
        Ok(self)
    }
}
impl<E: Display> IntoText for Result<String, E> {
    fn into_text(self) -> Result<String, String> {
        self.map_err(|e| e.to_string())
    }
}

trait IntoSegs {
    fn into_segs(self) -> Result<Vec<Seg>, String>;
}
impl IntoSegs for Vec<Seg> {
    fn into_segs(self) -> Result<Vec<Seg>, String> {
        Ok(self)
    }
}
impl<E: Display> IntoSegs for Result<Vec<Seg>, E> {
    fn into_segs(self) -> Result<Vec<Seg>, String> {
        self.map_err(|e| e.to_string())
    }
}

trait IntoStrings {
    fn into_strings(self) -> Result<Vec<String>, String>;
}
impl IntoStrings for Vec<String> {
    fn into_strings(self) -> Result<Vec<String>, String> {
        Ok(self)
    }
}
impl<E: Display> IntoStrings for Result<Vec<String>, E> {
    fn into_strings(self) -> Result<Vec<String>, String> {
        self.map_err(|e| e.to_string())
    }
}

/// The punctuation symbol of a pause, from the name of the variant of the front end (`Comma`, `Period`, `Question`, ...).
fn pause_symbol(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    if n.contains("semi") {
        ";"
    } else if n.contains("colon") {
        ":"
    } else if n.contains("question") {
        "?"
    } else if n.contains("excl") {
        "!"
    } else if n.contains("ellip") {
        "…"
    } else if n.contains("dash") {
        "—"
    } else if n.contains("period") || n.contains("stop") || n.contains("full") || n.contains("paragraph") || n.contains("newline") {
        "."
    } else {
        "," // a comma and anything unknown: the shortest pause
    }
}

impl FrontEnd for PtFrontEnd {
    fn langs(&self) -> &'static [&'static str] {
        PT_LANGS
    }

    fn phonemes(&self, sentence: &str, lang: &str) -> Result<String, String> {
        let l = lang.trim().to_ascii_lowercase().replace('_', "-");
        if l != "pt" && l != "pt-br" {
            return Err(crate::errcode::coded("err_tts_lang_unsupported", &[lang], format!("the language '{lang}' is not supported by this voice")));
        }
        let norm = pt::normalize(sentence, PtVariant::Br).into_text()?;
        let segs = pt::g2p(&norm, PtVariant::Br).into_segs()?;
        let mut out = String::new();
        for seg in &segs {
            match seg {
                Seg::Word { .. } => {
                    let syms = to_model_symbols(std::slice::from_ref(seg)).into_strings()?;
                    let word: String = syms.concat();
                    if word.is_empty() {
                        continue;
                    }
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(&word);
                }
                Seg::Pause(kind) => out.push_str(pause_symbol(&format!("{kind:?}"))),
                #[allow(unreachable_patterns)]
                _ => {}
            }
        }
        Ok(out)
    }
}
