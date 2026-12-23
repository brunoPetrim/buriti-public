//! Supertonic 3 (Supertone, 31 languages, BigScience OpenRAIL-M) in the own engine: text -> characters -> four float32 ONNX graphs -> 44.1 kHz audio.
//!
//! Everything about the text and the audio follows the maker's reference code (`py/helper.py` and `rust/src/helper.rs` of the public repository,
//! read as TEXT, never run). The table says where each rule comes from, so that a wrong sound can be traced to a rule:
//!
//! | step | rule | source |
//! |---|---|---|
//! | text | NFKD, emoji out, dashes and quotes unified, `[ ] | / # -> <-` to a space, `_` to a space, a few symbols out, `@` to " at ", spaces before punctuation removed, doubled quotes collapsed, spaces collapsed, a final `.` when the text does not end in punctuation | `_preprocess_text` |
//! | language | the text is wrapped as `<xx>text</xx>`; `xx` must be one of the 31 codes | `_preprocess_text` |
//! | ids | one id per character from `unicode_indexer.json` (an array of 65536 numbers, `-1` = unknown: the graph reads it as the LAST row of its embedding, ONNX Gather) | `UnicodeProcessor` |
//! | chunks | paragraphs (two newlines), then sentences (a blank after `.`, `!` or `?`, not after a known abbreviation), packed up to 300 characters (120 for Korean and Japanese) | `chunk_text` |
//! | duration | graph 1 (`duration_predictor`) gives seconds; they are divided by the speed | `_infer` |
//! | text encoding | graph 2 (`text_encoder`) | `_infer` |
//! | noise | a normal-noise latent of `24 * 6 = 144` channels and `ceil(samples / 3072)` frames (the maker's NumPy noise is unseeded: this port seeds it from the text, so a request always gives the same audio) | `sample_noisy_latent` |
//! | flow | graph 3 (`vector_estimator`) runs `total_step` times (8), each time with the step number | `_infer` |
//! | audio | graph 4 (`vocoder`) turns the latent into 44.1 kHz samples; each chunk is cut to `int(44100 * duration)` samples | `_infer`, `call` of the Rust reference |
//! | gap | 0.3 s of silence between chunks | `__call__` |
//!
//! What this port chooses itself: a character above U+FFFF is read as unknown (the reference cannot hold it in 16 bits), a sentence longer than 4 times
//! the chunk length is cut at spaces, and an error in a graph is an English error, never a panic.
//!
//! NOT PROVEN until it runs on the real files: see the table of what was and was not checked in `docs/DECISIONS.md`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use super::types::{Audio, SpeakRequest};
use crate::onnx::types::{Tensor, TensorData};

/// The 31 language codes of the model.
pub(crate) const LANGS: [&str; 31] = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
];
/// The ten preset voices (the maker's open-weight package has no others).
pub(crate) const VOICE_IDS: [&str; 10] = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"];
/// Denoising steps of the flow (the maker's default).
pub(crate) const DEFAULT_STEPS: usize = 8;
/// Silence between two chunks, seconds.
pub(crate) const GAP_SECONDS: f32 = 0.3;
/// Characters of a chunk (Korean and Japanese: fewer, their sentences are denser).
pub(crate) const CHUNK_CHARS: usize = 300;
pub(crate) const CHUNK_CHARS_CJK: usize = 120;
/// The longest audio of one chunk the port accepts, seconds (a graph that says more is wrong).
const MAX_CHUNK_SECONDS: f32 = 120.0;

const F_DP: &str = "duration_predictor.onnx";
const F_TE: &str = "text_encoder.onnx";
const F_VE: &str = "vector_estimator.onnx";
const F_VOC: &str = "vocoder.onnx";
const F_CFG: &str = "tts.json";
const F_IDX: &str = "unicode_indexer.json";

fn err(code: &str, en: impl AsRef<str>) -> String {
    crate::errcode::coded(code, &[], en)
}

/// True when the planted defect `n` is on: `BURITI_PLANT_A43_SUPER=<n>` (read once per process; tests only, ids 1 to 24).
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A43_SUPER").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the text

fn is_emoji(c: char) -> bool {
    matches!(c as u32,
        0x1F600..=0x1F64F | 0x1F300..=0x1F5FF | 0x1F680..=0x1F6FF | 0x1F700..=0x1F77F | 0x1F780..=0x1F7FF | 0x1F800..=0x1F8FF | 0x1F900..=0x1F9FF
        | 0x1FA00..=0x1FA6F | 0x1FA70..=0x1FAFF | 0x2600..=0x26FF | 0x2700..=0x27BF | 0x1F1E6..=0x1F1FF)
}

/// Python's `str.isspace` (and so `\s` of its regular expressions): Unicode whitespace plus the four information separators.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_space = false;
    for c in s.chars() {
        if is_space(c) {
            in_space = true;
        } else {
            if in_space && !out.is_empty() {
                out.push(' ');
            }
            in_space = false;
            out.push(c);
        }
    }
    out
}

/// The characters after which the maker does not add a final period.
fn ends_with_punctuation(s: &str) -> bool {
    match s.chars().last() {
        Some(c) => ".!?;:,'\")]}…。」』】〉》›»".contains(c),
        None => false,
    }
}

/// The text of a chunk as the model reads it, `<xx>...</xx>` included.
pub(crate) fn preprocess(text: &str, lang: &str) -> Result<String, String> {
    if !LANGS.contains(&lang) {
        return Err(err("err_tts_lang_unsupported", format!("'{lang}' is not one of the languages of this model")));
    }
    let mut t = if plant(1) { text.to_string() } else { crate::hfmodel::tokjson::uni::nfkd(text) };
    t = t.chars().filter(|&c| !is_emoji(c)).collect();
    let mut mapped = String::with_capacity(t.len());
    for c in t.chars() {
        match c {
            '–' | '‑' | '—' => mapped.push('-'),
            '_' | '[' | ']' | '|' | '/' | '#' | '→' | '←' => mapped.push(' '),
            '\u{201c}' | '\u{201d}' => mapped.push('"'),
            '\u{2018}' | '\u{2019}' | '´' | '`' => mapped.push('\''),
            '♥' | '☆' | '♡' | '©' | '\\' => {}
            _ => mapped.push(c),
        }
    }
    t = mapped;
    t = t.replace('@', " at ").replace("e.g.,", "for example, ").replace("i.e.,", "that is, ");
    for (a, b) in [(" ,", ","), (" .", "."), (" !", "!"), (" ?", "?"), (" ;", ";"), (" :", ":"), (" '", "'")] {
        t = t.replace(a, b);
    }
    for (a, b) in [("\"\"", "\""), ("''", "'"), ("``", "`")] {
        while t.contains(a) {
            t = t.replace(a, b);
        }
    }
    t = collapse_spaces(&t);
    if !ends_with_punctuation(&t) && !plant(2) {
        t.push('.');
    }
    Ok(format!("<{lang}>{t}</{lang}>"))
}

/// The abbreviations after which a blank is not the end of a sentence (the lookbehinds of the maker's regular expression).
const ABBREVIATIONS: [&str; 18] = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Ph.D.", "etc.", "e.g.", "i.e.", "vs.", "Inc.", "Ltd.", "Co.", "Corp.", "St.", "Ave."];

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// True when a blank at char index `at` (a run of whitespace starts there) ends a sentence: the character before is `.`, `!` or `?`, the text
/// before does not end in an abbreviation, and it is not a lone capital letter with a period ("F.").
fn ends_sentence(chars: &[char], at: usize) -> bool {
    if at == 0 {
        return false;
    }
    if !matches!(chars[at - 1], '.' | '!' | '?') {
        return false;
    }
    // the longest abbreviation is 5 characters: the last 6 are enough (and a long paragraph does not cost a copy of itself at every blank)
    let before: String = chars[at.saturating_sub(6)..at].iter().collect();
    if ABBREVIATIONS.iter().chain(["Blvd."].iter()).any(|a| before.ends_with(a)) {
        return false;
    }
    // (?<!\b[A-Z]\.): a capital letter, a period, and no word character before the letter
    if at >= 2 && chars[at - 1] == '.' && chars[at - 2].is_ascii_uppercase() && (at < 3 || !is_word(chars[at - 3])) {
        return false;
    }
    true
}

fn split_sentences(paragraph: &str) -> Vec<String> {
    let chars: Vec<char> = paragraph.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        if is_space(chars[i]) {
            let run_start = i;
            while i < chars.len() && is_space(chars[i]) {
                i += 1;
            }
            if ends_sentence(&chars, run_start) {
                out.push(chars[start..run_start].iter().collect());
                start = i;
            }
        } else {
            i += 1;
        }
    }
    if start < chars.len() {
        out.push(chars[start..].iter().collect());
    }
    out
}

/// A sentence longer than `limit` characters cut at spaces into pieces of at most `limit` (a word longer than `limit` is cut hard).
fn cut_long(s: &str, limit: usize) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= limit {
        return vec![s.to_string()];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = (start + limit).min(chars.len());
        if end < chars.len() {
            if let Some(p) = chars[start..end].iter().rposition(|c| is_space(*c)) {
                if p > 0 {
                    end = start + p;
                }
            }
        }
        let piece: String = chars[start..end].iter().collect();
        let piece = piece.trim().to_string();
        if !piece.is_empty() {
            out.push(piece);
        }
        start = end;
        while start < chars.len() && is_space(chars[start]) {
            start += 1;
        }
    }
    out
}

/// Paragraphs, then sentences, packed into chunks of at most `max_len` characters (the maker's `chunk_text`). A sentence longer than 4 times
/// `max_len` is cut at spaces first (this port's safeguard: the maker's code would send it whole).
pub(crate) fn chunk_text(text: &str, max_len: usize) -> Vec<String> {
    let t = text.trim();
    // paragraphs: two or more line breaks with only blanks between
    let mut paragraphs: Vec<String> = Vec::new();
    let mut cur = String::new();
    let lines: Vec<&str> = t.split('\n').collect();
    let mut blank_run = 0usize;
    for line in lines {
        if line.trim().is_empty() {
            blank_run += 1;
            continue;
        }
        if blank_run >= 1 && !cur.is_empty() {
            paragraphs.push(std::mem::take(&mut cur));
        } else if !cur.is_empty() {
            cur.push('\n');
        }
        blank_run = 0;
        cur.push_str(line);
    }
    if !cur.is_empty() {
        paragraphs.push(cur);
    }
    let mut chunks: Vec<String> = Vec::new();
    for para in paragraphs {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let mut current = String::new();
        let mut sentences: Vec<String> = Vec::new();
        for s in split_sentences(para) {
            sentences.extend(cut_long(&s, max_len.saturating_mul(4).max(1)));
        }
        for sentence in sentences {
            let add = if current.is_empty() { 0 } else { 1 };
            if current.chars().count() + sentence.chars().count() + 1 <= max_len || plant(3) {
                if add == 1 {
                    current.push(' ');
                }
                current.push_str(&sentence);
            } else {
                if !current.is_empty() {
                    chunks.push(current.trim().to_string());
                }
                current = sentence;
            }
        }
        if !current.is_empty() {
            chunks.push(current.trim().to_string());
        }
    }
    chunks
}

/// The ids of a text: one per character, `-1` for a character the model does not know (or above U+FFFF).
pub(crate) fn text_ids(indexer: &[i64], s: &str) -> Vec<i64> {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if cp > 0xFFFF {
                -1
            } else {
                indexer.get(cp as usize).copied().unwrap_or(-1)
            }
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ files

/// The settings the port needs from `tts.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cfg {
    pub sample_rate: u32,
    pub base_chunk_size: usize,
    pub chunk_compress_factor: usize,
    pub latent_dim: usize,
}

impl Cfg {
    pub(crate) fn parse(text: &str) -> Result<Cfg, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("tts.json is not valid JSON: {e}"))?;
        let get = |path: &[&str]| -> Result<u64, String> {
            let mut cur = &v;
            for k in path {
                cur = cur.get(*k).ok_or_else(|| format!("tts.json has no {}", path.join(".")))?;
            }
            cur.as_u64().ok_or_else(|| format!("tts.json: {} is not a whole number", path.join(".")))
        };
        let sample_rate = get(&["ae", "sample_rate"])?;
        let base_chunk_size = get(&["ae", "base_chunk_size"])?;
        let chunk_compress_factor = get(&["ttl", "chunk_compress_factor"])?;
        let latent_dim = get(&["ttl", "latent_dim"])?;
        if !(8000..=96000).contains(&sample_rate) || !(1..=65536).contains(&base_chunk_size) || !(1..=64).contains(&chunk_compress_factor) || !(1..=1024).contains(&latent_dim) {
            return Err("tts.json has numbers outside the sensible ranges".to_string());
        }
        Ok(Cfg { sample_rate: sample_rate as u32, base_chunk_size: base_chunk_size as usize, chunk_compress_factor: chunk_compress_factor as usize, latent_dim: latent_dim as usize })
    }
    fn chunk_size(&self) -> usize {
        self.base_chunk_size * self.chunk_compress_factor
    }
    fn latent_channels(&self) -> usize {
        self.latent_dim * self.chunk_compress_factor
    }
}

/// One preset voice: the style of the flow `[1, 50, 256]` and the style of the duration graph `[1, 8, 16]`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Style {
    pub ttl_dims: Vec<usize>,
    pub ttl: Vec<f32>,
    pub dp_dims: Vec<usize>,
    pub dp: Vec<f32>,
}

fn flatten(v: &serde_json::Value, out: &mut Vec<f32>, depth: usize) -> Result<(), String> {
    if depth > 4 {
        return Err("the voice file nests its numbers too deep".to_string());
    }
    match v {
        serde_json::Value::Array(a) => {
            for x in a {
                flatten(x, out, depth + 1)?;
            }
            Ok(())
        }
        serde_json::Value::Number(n) => {
            let f = n.as_f64().ok_or("a number of the voice file is out of range")? as f32;
            if !f.is_finite() {
                return Err("a number of the voice file is not finite".to_string());
            }
            out.push(f);
            Ok(())
        }
        _ => Err("the voice file holds something that is not a number".to_string()),
    }
}

fn style_part(v: &serde_json::Value, key: &str, max_values: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
    let o = v.get(key).ok_or_else(|| format!("the voice file has no '{key}'"))?;
    let dims: Vec<usize> = o
        .get("dims")
        .and_then(|d| d.as_array())
        .ok_or_else(|| format!("'{key}' has no dims"))?
        .iter()
        .map(|x| x.as_u64().map(|n| n as usize).ok_or_else(|| format!("'{key}': a dim is not a whole number")))
        .collect::<Result<_, _>>()?;
    let mut data = Vec::new();
    flatten(o.get("data").ok_or_else(|| format!("'{key}' has no data"))?, &mut data, 0)?;
    let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or("the dims of a voice are too large")?;
    if dims.len() != 3 || dims[0] != 1 || n != data.len() || data.len() > max_values {
        return Err(format!("'{key}': the dims {dims:?} do not match the {} numbers", data.len()));
    }
    Ok((dims, data))
}

impl Style {
    pub(crate) fn parse(text: &str) -> Result<Style, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("a voice file is not valid JSON: {e}"))?;
        let (ttl_dims, ttl) = style_part(&v, "style_ttl", 1 << 20)?;
        let (dp_dims, dp) = style_part(&v, "style_dp", 1 << 16)?;
        Ok(Style { ttl_dims, ttl, dp_dims, dp })
    }
}

// ------------------------------------------------------------------------------------------------ the four graphs

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Graph {
    Duration,
    TextEncoder,
    VectorEstimator,
    Vocoder,
}

/// Runs one of the four graphs: the pure Rust interpreter in the product, a fake in the tests.
pub(crate) trait Graphs: Send + Sync {
    fn run(&self, g: Graph, inputs: &[(&str, Tensor)], seed: u64, cancel: &AtomicBool) -> Result<Vec<(String, Tensor)>, String>;
}

struct OnnxGraphs {
    dp: crate::onnx::Session,
    te: crate::onnx::Session,
    ve: crate::onnx::Session,
    voc: crate::onnx::Session,
}

fn need_io(s: &crate::onnx::Session, file: &str, ins: &[&str], outs: &[&str]) -> Result<(), String> {
    for n in ins {
        if !s.inputs().iter().any(|x| x.name == *n) {
            return Err(format!("{file} has no input '{n}': it is not a Supertonic 3 graph"));
        }
    }
    for n in outs {
        if !s.outputs().iter().any(|x| x.name == *n) {
            return Err(format!("{file} has no output '{n}': it is not a Supertonic 3 graph"));
        }
    }
    Ok(())
}

impl OnnxGraphs {
    fn load(dir: &Path) -> Result<OnnxGraphs, String> {
        let dp = crate::onnx::Session::load(&dir.join(F_DP))?;
        let te = crate::onnx::Session::load(&dir.join(F_TE))?;
        let ve = crate::onnx::Session::load(&dir.join(F_VE))?;
        let voc = crate::onnx::Session::load(&dir.join(F_VOC))?;
        need_io(&dp, F_DP, &["text_ids", "style_dp", "text_mask"], &["duration"])?;
        need_io(&te, F_TE, &["text_ids", "style_ttl", "text_mask"], &["text_emb"])?;
        need_io(&ve, F_VE, &["noisy_latent", "text_emb", "style_ttl", "text_mask", "latent_mask", "current_step", "total_step"], &["denoised_latent"])?;
        need_io(&voc, F_VOC, &["latent"], &["wav_tts"])?;
        Ok(OnnxGraphs { dp, te, ve, voc })
    }
}

impl Graphs for OnnxGraphs {
    fn run(&self, g: Graph, inputs: &[(&str, Tensor)], seed: u64, cancel: &AtomicBool) -> Result<Vec<(String, Tensor)>, String> {
        let s = match g {
            Graph::Duration => &self.dp,
            Graph::TextEncoder => &self.te,
            Graph::VectorEstimator => &self.ve,
            Graph::Vocoder => &self.voc,
        };
        s.run(inputs, seed, cancel)
    }
}

fn take(outs: Vec<(String, Tensor)>, name: &str) -> Result<Tensor, String> {
    outs.into_iter().find(|(n, _)| n == name).map(|(_, t)| t).ok_or_else(|| format!("the graph returned no '{name}' output"))
}

// ------------------------------------------------------------------------------------------------ the noise

/// A normal random number from two uniform ones (Box-Muller), from a splitmix64 stream: the same seed always gives the same latent.
pub(crate) fn normal_noise(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    let mut next_unit = || ((crate::onnx::ops_basic::splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let (u1, u2) = (next_unit(), next_unit());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = std::f64::consts::TAU * u2;
        out.push((r * a.cos()) as f32);
        if out.len() < n {
            out.push((r * a.sin()) as f32);
        }
    }
    out
}

fn fnv64(parts: &[&[u8]]) -> u64 {
    super::engine::fnv64(parts)
}

// ------------------------------------------------------------------------------------------------ the model

pub(crate) struct Supertonic {
    graphs: Box<dyn Graphs>,
    indexer: Vec<i64>,
    cfg: Cfg,
    voices: Vec<(String, Style)>,
}

fn cancelled(cancel: &AtomicBool) -> bool {
    !plant(10) && cancel.load(Ordering::Relaxed)
}

fn secs_to_samples(secs: f32, rate: u32) -> usize {
    if secs.is_finite() && secs > 0.0 {
        (secs * rate as f32) as usize
    } else {
        0
    }
}

impl Supertonic {
    /// True when the folder holds the files of a Supertonic 3 model.
    pub(crate) fn is_folder(dir: &Path) -> bool {
        dir.join(F_DP).is_file() && dir.join(F_VE).is_file() && dir.join(F_IDX).is_file()
    }

    /// Loads the model from its (flat) folder: four graphs, `tts.json`, `unicode_indexer.json` and the voice files `F1.json` ... `M5.json`.
    pub(crate) fn load(dir: &Path) -> Result<Supertonic, String> {
        let graphs = OnnxGraphs::load(dir)?;
        Supertonic::from_dir_with(dir, Box::new(graphs))
    }

    /// The same with the graphs given (the tests use a fake).
    pub(crate) fn from_dir_with(dir: &Path, graphs: Box<dyn Graphs>) -> Result<Supertonic, String> {
        let read = |name: &str, max: u64| -> Result<String, String> {
            let p = dir.join(name);
            let meta = std::fs::metadata(&p).map_err(|e| format!("cannot open {name}: {e}"))?;
            if meta.len() > max {
                return Err(format!("{name} is larger than {max} bytes"));
            }
            std::fs::read_to_string(&p).map_err(|e| format!("cannot read {name}: {e}"))
        };
        let cfg = Cfg::parse(&read(F_CFG, 1 << 20)?)?;
        let indexer: Vec<i64> = serde_json::from_str(&read(F_IDX, 4 << 20)?).map_err(|e| format!("unicode_indexer.json is not a list of numbers: {e}"))?;
        if indexer.len() != 65536 {
            return Err(format!("unicode_indexer.json has {} entries, 65536 were expected", indexer.len()));
        }
        let mut voices = Vec::new();
        for id in VOICE_IDS {
            let p = dir.join(format!("{id}.json"));
            if !p.is_file() {
                continue;
            }
            voices.push((id.to_string(), Style::parse(&read(&format!("{id}.json"), 4 << 20)?)?));
        }
        if voices.is_empty() {
            return Err("the model folder has no voice file (F1.json ... M5.json)".to_string());
        }
        Ok(Supertonic { graphs, indexer, cfg, voices })
    }

    pub(crate) fn voice_ids(&self) -> Vec<String> {
        self.voices.iter().map(|(id, _)| id.clone()).collect()
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    fn pick_voice(&self, want: &str) -> Result<&Style, String> {
        let want = want.trim();
        if want.is_empty() {
            return Ok(&self.voices[0].1);
        }
        match self.voices.iter().find(|(id, _)| id.eq_ignore_ascii_case(want)) {
            Some((_, s)) => Ok(s),
            None if plant(8) => Ok(&self.voices[0].1),
            None => Err(err("err_tts_voice_unknown", format!("the voice '{want}' does not exist in this model"))),
        }
    }

    /// One chunk: duration, text encoding, `steps` flow steps, vocoder, cut to the duration.
    fn run_chunk(&self, wrapped: &str, style: &Style, speed: f32, steps: usize, seed: u64, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let ids = text_ids(&self.indexer, wrapped);
        let t = ids.len();
        if t == 0 {
            return Err(err("err_tts_empty_text", "there is nothing to say"));
        }
        let text_ids_t = Tensor::of_i64(vec![1, t], ids);
        let mask = Tensor::of_f32(vec![1, 1, t], vec![1.0; t]);
        let style_dp = Tensor::of_f32(style.dp_dims.clone(), style.dp.clone());
        let style_ttl = Tensor::of_f32(style.ttl_dims.clone(), style.ttl.clone());

        let dur_out = self.graphs.run(Graph::Duration, &[("text_ids", text_ids_t.clone()), ("style_dp", style_dp), ("text_mask", mask.clone())], seed, cancel)?;
        let dur_t = take(dur_out, "duration")?;
        let dur_raw = *dur_t.f32s()?.first().ok_or("the duration graph returned nothing")?;
        if !dur_raw.is_finite() || dur_raw <= 0.0 {
            return Err(err("err_tts_duration_mismatch", "the duration graph gave a duration that is not a positive number"));
        }
        let dur = if plant(4) { dur_raw * speed } else { dur_raw / speed };
        if dur > MAX_CHUNK_SECONDS {
            return Err(err("err_tts_duration_mismatch", format!("the duration graph asked for {dur:.0} seconds of audio for one chunk")));
        }
        if cancelled(cancel) {
            return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
        }
        let enc_out = self.graphs.run(Graph::TextEncoder, &[("text_ids", text_ids_t), ("style_ttl", style_ttl.clone()), ("text_mask", mask.clone())], seed, cancel)?;
        let text_emb = take(enc_out, "text_emb")?;

        let wav_len = secs_to_samples(dur, self.cfg.sample_rate);
        let chunk = self.cfg.chunk_size();
        let frames = wav_len.div_ceil(chunk).max(1);
        let channels = self.cfg.latent_channels();
        let mut latent = Tensor::of_f32(vec![1, channels, frames], normal_noise(channels * frames, seed));
        let latent_mask = Tensor::of_f32(vec![1, 1, frames], vec![1.0; frames]);
        let total = Tensor::of_f32(vec![1], vec![steps as f32]);
        for step in 0..steps {
            if cancelled(cancel) {
                return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
            }
            let cur = if plant(5) { 0.0 } else { step as f32 };
            let out = self.graphs.run(
                Graph::VectorEstimator,
                &[
                    ("noisy_latent", latent),
                    ("text_emb", text_emb.clone()),
                    ("style_ttl", style_ttl.clone()),
                    ("text_mask", mask.clone()),
                    ("latent_mask", latent_mask.clone()),
                    ("current_step", Tensor::of_f32(vec![1], vec![cur])),
                    ("total_step", total.clone()),
                ],
                seed,
                cancel,
            )?;
            latent = take(out, "denoised_latent")?;
        }
        let voc = self.graphs.run(Graph::Vocoder, &[("latent", latent)], seed, cancel)?;
        let wav_t = take(voc, "wav_tts")?;
        let mut wav: Vec<f32> = match wav_t.data {
            TensorData::F32(v) => v,
            _ => return Err("the vocoder returned audio that is not float32".to_string()),
        };
        if wav.iter().any(|v| !v.is_finite()) {
            return Err(err("err_tts_bad_audio", "the graph produced audio with values that are not numbers"));
        }
        if !plant(6) {
            wav.truncate(wav_len.min(wav.len()));
        }
        Ok(wav)
    }

    /// The whole audio of a request. `progress(done, total)` counts chunks.
    pub(crate) fn synthesize(&self, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
        if req.text.chars().count() > super::engine::MAX_TEXT_CHARS {
            return Err(err("err_tts_text_too_long", format!("the text has more than {} characters", super::engine::MAX_TEXT_CHARS)));
        }
        if !req.speed.is_finite() || req.speed < super::engine::MIN_SPEED || req.speed > super::engine::MAX_SPEED {
            return Err(err("err_tts_speed_range", format!("the speed must be a number from {} to {}", super::engine::MIN_SPEED, super::engine::MAX_SPEED)));
        }
        let code = req.lang.trim().to_ascii_lowercase().replace('_', "-");
        let code = code.split('-').next().unwrap_or("").to_string();
        if !LANGS.contains(&code.as_str()) {
            return Err(err("err_tts_lang_unsupported", format!("the language '{}' is not supported by this model (supported: {})", req.lang, LANGS.join(", "))));
        }
        let style = self.pick_voice(&req.voice)?;
        let max_len = if (code == "ko" || code == "ja") && !plant(9) { CHUNK_CHARS_CJK } else { CHUNK_CHARS };
        let chunks = chunk_text(&req.text, max_len);
        let usable: Vec<&String> = chunks.iter().filter(|c| c.chars().any(|ch| ch.is_alphanumeric())).collect();
        if usable.is_empty() {
            return Err(err("err_tts_empty_text", "there is nothing to say: the text has no letter or digit"));
        }
        let total = usable.len();
        progress(0, total);
        let mut samples: Vec<f32> = Vec::new();
        for (i, c) in usable.iter().enumerate() {
            if cancelled(cancel) {
                return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
            }
            let wrapped = preprocess(c, &code)?;
            let seed = if plant(11) { 0 } else { fnv64(&[req.text.as_bytes(), req.voice.as_bytes(), &(i as u64).to_le_bytes()]) };
            let wav = self.run_chunk(&wrapped, style, req.speed, DEFAULT_STEPS, seed, cancel)?;
            if i > 0 && !plant(7) {
                samples.extend(std::iter::repeat(0.0f32).take(secs_to_samples(GAP_SECONDS, self.cfg.sample_rate)));
            }
            samples.extend_from_slice(&wav);
            progress(i + 1, total);
        }
        Ok(Audio { samples, sample_rate: self.cfg.sample_rate })
    }
}

/// The engine entry for a model folder: load it, speak, free it (the same contract as `AudioModel` for the routes).
pub(crate) fn speak(dir: &Path, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
    let m = Supertonic::load(dir)?;
    m.synthesize(req, cancel, progress)
}
