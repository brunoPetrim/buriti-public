//! The words around the audio: the languages of Qwen3-ASR and the reading of what the model writes.
//!
//! Reference, read as text and rewritten here: `SUPPORTED_LANGUAGES`, `detect_and_fix_repetitions` and `parse_asr_output` of
//! `qwen_asr/inference/utils.py` (QwenLM/Qwen3-ASR, Apache 2.0, commit 7c6daf77a2421100f5fb066495372c00129d39ff). The codes come
//! from the model card.

use super::plant;

/// Code and the name the model reads and writes.
pub const LANGUAGES: [(&str, &str); 30] = [
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
];

pub const TAG: &str = "<asr_text>";
/// More equal characters in a row than this become one; the same for a group of up to `GROUP` characters.
const REPEATS: usize = 20;
const GROUP: usize = 20;

/// The name of a language code. `tl` is the two-letter code of Filipino.
pub fn name_of(code: &str) -> Option<&'static str> {
    let code = if code == "tl" { "fil" } else { code };
    LANGUAGES.iter().find(|l| l.0 == code).map(|l| l.1)
}

fn code_of(name: &str) -> Option<&'static str> {
    LANGUAGES.iter().find(|l| l.1.eq_ignore_ascii_case(name.trim())).map(|l| l.0)
}

/// Is this text written without spaces between words?
pub fn no_space(language: Option<&str>, text: &str) -> bool {
    crate::native::cohere_asr::no_space(language.map(|l| if l == "yue" { "zh" } else { l }), text)
}

/// The language the model named (`None`: it named none we know) and the transcript. With the language `forced` in the prompt, all
/// the model writes is transcript.
pub fn parse(raw: &str, forced: bool) -> (Option<&'static str>, String) {
    let s = if plant(14) { raw.trim().to_string() } else { collapse(raw.trim()) };
    let tag = if forced || plant(13) { None } else { s.split_once(TAG) };
    let Some((meta, text)) = tag else { return (None, s.trim().to_string()) };
    // "language None", without a transcript, is what the model writes when it hears no speech
    let line = meta.lines().map(str::trim).find_map(|l| l.get(..9).filter(|p| p.eq_ignore_ascii_case("language ")).map(|_| &l[9..]));
    (line.and_then(code_of), text.trim().to_string())
}

/// A model that loops writes the same thing without end: long runs of one character, then of one group, become a single copy.
fn collapse(s: &str) -> String {
    let mut c: Vec<char> = Vec::new();
    let all: Vec<char> = s.chars().collect();
    for run in all.chunk_by(|a, b| a == b) {
        c.extend(if run.len() > REPEATS { &run[..1] } else { run });
    }
    let mut out = String::new();
    let mut i = 0;
    while i < c.len() {
        let rest = &c[i..];
        // fewer than 40 characters left: taken as they are
        let group = if rest.len() < 2 * REPEATS { None } else { (1..=GROUP).take_while(|k| k * REPEATS <= rest.len()).find(|k| rest[*k..k * REPEATS].iter().zip(rest).all(|(a, b)| a == b)) };
        match group {
            Some(k) => {
                out.extend(&rest[..k]);
                i += k * rest.chunks_exact(k).take_while(|g| *g == &rest[..k]).count();
            }
            None => {
                out.push(rest[0]);
                i += 1;
            }
        }
    }
    out
}
