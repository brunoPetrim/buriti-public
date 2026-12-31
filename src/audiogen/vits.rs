//! Single-language VITS voices in the own engine (a74): Hausa, Igbo, Yoruba and Bengali (the OpenVoiceOS exports of Coqui-trained
//! models, one `model.onnx` plus a `config.json` in the phoonnx layout) and Khmer (the maker's own export, one graph plus `tts_meta.json`).
//! The text goes in as CHARACTERS: there is no text-to-phoneme step and numbers are NOT spelled out (a digit the voice was never
//! trained on is left out).
//!
//! Everything about the text follows the files of the repositories and the code that made the models, read as TEXT and never run. The
//! table says where each rule comes from, so that a wrong sound can be traced to a rule:
//!
//! | step | rule | source |
//! |---|---|---|
//! | text | lower case, runs of white space become one blank, trimmed | Coqui `basic_cleaners` (lower case + white space), named by the training configs of the Igbo and the Khmer model |
//! | marks | a letter and the mark after it are read in their composed form (NFC) when the voice knows it; a character NFC would take apart (the three dotted Bengali letters) is read as written | the vocabularies of the Hausa, Yoruba and Igbo voices hold exactly what composed text holds; the Bengali one holds the dotted letters whole; this port's reading, not a file |
//! | ids | one id per symbol of `phoneme_id_map` (phoonnx) or the position in `vocab` (Khmer); a key of two or more characters is matched first, longest first | phoonnx `TTSTokenizer._encode` (`fold_compounds`), the Khmer model card |
//! | not in the vocabulary | the character is taken apart (NFD) and the parts the voice knows are kept (the letter without its tone mark); nothing known = left out and counted | phoonnx takes a character apart only when ALL parts are known; keeping the base letter is this port's choice |
//! | blank | the blank id before, between and after the ids (`add_blank_char` / `add_blank`, `blank_at_start`, `blank_at_end`) | phoonnx `_intersperse`, Coqui `intersperse`, the Khmer card |
//! | graph | `input` int64 `[1, T]`, `input_lengths` int64 `[1]`, `scales` float32 `[3]` = noise, length, noise of the durations; one float32 output, the samples | read from the graphs (the Khmer graph takes `x`, `x_lengths` and has its scales inside) |
//! | speed | the length scale is divided by the speed; a graph without `scales` has one speed only | the meaning of `length_scale` in VITS |
//! | chunks | sentences (`. ! ? ...` before a blank, and the Khmer and Bengali full stops) packed up to 200 characters, 0.15 s of silence between chunks, 0.35 s at a paragraph | this port's choice (the models were trained on single verses and sentences) |
//!
//! What this port chooses itself besides: the noise of the graph (`RandomNormalLike`) gets a seed made from the text, so a request
//! always gives the same audio; the names of special symbols (`<PAD>`, `<BLNK>`, `<unk>`) typed in a text are never read as those symbols;
//! `BURITI_VITS_CLEANER=multilingual` (environment only, diagnostic) applies the other Coqui cleaner (`;` and `:` to a comma, a hyphen
//! that is not between two letters to a blank, `< > ( ) [ ] "` removed) to hear which one a voice was trained with.
//!
//! NOT PROVEN (read before trusting it): nothing here has run on a real graph. The pieces are tested with a fake graph and synthetic
//! configs; the real files are read by the `#[ignore]` test of `vits_tests.rs`. Planted defects: `BURITI_PLANT_A74_VOICES` 10 to 25.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use super::types::{Audio, SpeakRequest};
use crate::onnx::ops_vits::vplant;
use crate::onnx::types::{Tensor, TensorData};

const F_PHOONNX: &str = "config.json";
const F_META: &str = "tts_meta.json";
/// Characters of one chunk.
pub(crate) const MAX_CHUNK_CHARS: usize = 200;
/// Silence between two chunks and after a chunk that ends a paragraph, seconds.
pub(crate) const GAP_SECONDS: f32 = 0.15;
pub(crate) const PARAGRAPH_GAP_SECONDS: f32 = 0.35;
/// The longest audio of one chunk the port accepts, seconds (a graph that gives more is wrong).
const MAX_CHUNK_SECONDS: usize = 120;
/// The scales of the VITS inference when a config does not give them (the values every phoonnx config of these voices carries).
const DEFAULT_SCALES: [f32; 3] = [0.667, 1.0, 0.8];

fn err(code: &str, en: impl AsRef<str>) -> String {
    crate::errcode::coded(code, &[], en)
}

fn cancelled(cancel: &AtomicBool) -> bool {
    cancel.load(Ordering::Relaxed)
}

// ------------------------------------------------------------------------------------------------ the config

/// The two Coqui text cleaners these models may have been trained with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cleaner {
    /// lower case and white space
    Basic,
    /// the same plus `;` and `:` to a comma, a hyphen outside a word to a blank, and `< > ( ) [ ] "` removed
    Multilingual,
}

/// What a voice folder says about its text and its graph.
#[derive(Clone, Debug)]
pub(crate) struct Cfg {
    /// the language code of the voice (`ha`, `km`, ...), lower case; empty when the files do not say
    pub lang: String,
    pub sample_rate: u32,
    /// symbol (one or more characters) -> id; the names of special symbols are not in it
    symbols: HashMap<String, i64>,
    /// the length, in characters, of the longest symbol
    longest: usize,
    blank: Option<i64>,
    blank_at_start: bool,
    blank_at_end: bool,
    /// `[noise, length, noise of the durations]`; `None` = the config gives none (the Khmer export has them inside the graph)
    pub scales: Option<[f32; 3]>,
    pub cleaner: Cleaner,
}

fn is_special_name(k: &str) -> bool {
    k.chars().count() > 2 && k.starts_with('<') && k.ends_with('>')
}

fn id_of(v: &serde_json::Value) -> Option<i64> {
    match v {
        serde_json::Value::Number(n) => n.as_i64(),
        // the Piper layout writes one id as a list of one number
        serde_json::Value::Array(a) if a.len() == 1 => a[0].as_i64(),
        _ => None,
    }
}

fn sample_rate_of(v: Option<&serde_json::Value>) -> Result<u32, String> {
    match v.and_then(|x| x.as_u64()) {
        Some(r) if (8000..=96000).contains(&r) => Ok(r as u32),
        _ => Err("the voice config has no usable sample rate".to_string()),
    }
}

impl Cfg {
    #[allow(clippy::too_many_arguments)]
    fn finish(lang: String, sample_rate: u32, all: Vec<(String, i64)>, blank_name: Option<&str>, add_blank: bool, at_start: bool, at_end: bool, scales: Option<[f32; 3]>) -> Result<Cfg, String> {
        if all.is_empty() {
            return Err("the voice config has no symbol".to_string());
        }
        if all.len() > 100_000 || all.iter().any(|(_, id)| *id < 0 || *id > 1_000_000) {
            return Err("the voice config has a symbol table that is not usable".to_string());
        }
        let blank = match (add_blank, blank_name) {
            (false, _) => None,
            (true, Some(name)) => Some(all.iter().find(|(k, _)| k == name).map(|(_, id)| *id).ok_or_else(|| format!("the blank symbol '{name}' is not in the symbol table of the voice"))?),
            (true, None) => return Err("the voice config asks for blanks between the symbols and names no blank symbol".to_string()),
        };
        let mut symbols = HashMap::new();
        let mut longest = 1usize;
        for (k, id) in all {
            // planted 24: the name of a special symbol typed in a text is read as that symbol
            if k.is_empty() || (is_special_name(&k) && !vplant(24)) {
                continue;
            }
            longest = longest.max(k.chars().count());
            symbols.insert(k, id);
        }
        if longest > 16 {
            return Err("the voice config has a symbol longer than 16 characters".to_string());
        }
        Ok(Cfg { lang, sample_rate, symbols, longest, blank, blank_at_start: at_start, blank_at_end: at_end, scales, cleaner: Cleaner::Basic })
    }

    /// The `config.json` of an OpenVoiceOS export (the phoonnx layout).
    pub(crate) fn parse_phoonnx(text: &str) -> Result<Cfg, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("config.json is not valid JSON: {e}"))?;
        let kind = v.get("phoneme_type").and_then(|x| x.as_str()).unwrap_or("");
        if kind != "graphemes" {
            return Err(format!("this voice reads '{kind}', not the characters of the text: it needs a text-to-phoneme step Buriti does not have"));
        }
        let count = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(1);
        if count("num_speakers") > 1 || count("num_langs") > 1 {
            return Err("this voice has several speakers or languages: only voices of one speaker and one language are supported".to_string());
        }
        let flag = |k: &str, default: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(default);
        if flag("add_blank_word", false) || flag("use_eos_bos", false) {
            return Err("this voice asks for word blanks or start and end symbols, which are not supported".to_string());
        }
        let map = v.get("phoneme_id_map").and_then(|x| x.as_object()).ok_or("config.json has no phoneme_id_map")?;
        let mut all: Vec<(String, i64)> = Vec::with_capacity(map.len());
        for (k, idv) in map {
            let id = id_of(idv).ok_or_else(|| format!("the symbol '{k}' of config.json has no single id"))?;
            all.push((k.clone(), id));
        }
        let sample_rate = sample_rate_of(v.get("audio").and_then(|a| a.get("sample_rate")))?;
        let inf = v.get("inference");
        let num = |k: &str, d: f32| inf.and_then(|i| i.get(k)).and_then(|x| x.as_f64()).map(|x| x as f32).filter(|x| x.is_finite() && *x >= 0.0 && *x <= 10.0).unwrap_or(d);
        let scales = [num("noise_scale", DEFAULT_SCALES[0]), num("length_scale", DEFAULT_SCALES[1]), num("noise_w", DEFAULT_SCALES[2])];
        if scales[1] <= 0.0 {
            return Err("config.json has a length scale that is not positive".to_string());
        }
        let lang = v.get("lang_code").and_then(|x| x.as_str()).unwrap_or("").trim().to_ascii_lowercase();
        let blank_name = v.get("blank").and_then(|x| x.as_str());
        Cfg::finish(lang, sample_rate, all, blank_name, flag("add_blank_char", true), flag("blank_at_start", true), flag("blank_at_end", true), Some(scales))
    }

    /// The `tts_meta.json` of the Khmer voice: the id of a character is its position in `vocab`.
    pub(crate) fn parse_meta(text: &str) -> Result<Cfg, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("tts_meta.json is not valid JSON: {e}"))?;
        let vocab = v.get("vocab").and_then(|x| x.as_array()).ok_or("tts_meta.json has no vocab")?;
        let mut all: Vec<(String, i64)> = Vec::with_capacity(vocab.len());
        for (i, s) in vocab.iter().enumerate() {
            let s = s.as_str().ok_or("tts_meta.json: an entry of vocab is not text")?;
            all.push((s.to_string(), i as i64));
        }
        let sample_rate = sample_rate_of(v.get("sample_rate"))?;
        let add_blank = v.get("add_blank").and_then(|x| x.as_bool()).unwrap_or(false);
        let blank_name = v.get("blank").and_then(|x| x.as_str());
        // the pad, start, end and blank symbols of this layout are single characters (`_ ~ ^ @`): typed in a text they are not read as symbols
        let special: Vec<String> = ["pad", "bos", "eos", "blank"].iter().filter_map(|k| v.get(*k).and_then(|x| x.as_str()).map(str::to_string)).collect();
        let mut c = Cfg::finish("km".to_string(), sample_rate, all, blank_name, add_blank, true, true, None)?;
        if !vplant(24) {
            for s in &special {
                c.symbols.remove(s);
            }
        }
        Ok(c)
    }

    /// Coqui's cleaners (`TTS/tts/utils/text/cleaners.py`, read as text): `basic_cleaners` is lower case plus white space;
    /// `multilingual_cleaners` also replaces and removes a few marks.
    pub(crate) fn clean(&self, text: &str) -> String {
        // planted 12: the text keeps its capital letters (the vocabularies hold none, or ids that were never trained)
        let t = if vplant(12) { text.to_string() } else { text.to_lowercase() };
        let chars: Vec<char> = t.chars().collect();
        let mut out = String::with_capacity(t.len());
        let mut space = false;
        for (i, &c) in chars.iter().enumerate() {
            let c = if self.cleaner == Cleaner::Multilingual {
                match c {
                    ';' | ':' => ',',
                    '-' if !(i > 0 && i + 1 < chars.len() && chars[i - 1].is_alphabetic() && chars[i + 1].is_alphabetic()) => ' ',
                    '<' | '>' | '(' | ')' | '[' | ']' | '"' => continue,
                    other => other,
                }
            } else {
                c
            };
            if c.is_whitespace() {
                space = true;
            } else {
                if space && !out.is_empty() {
                    out.push(' ');
                }
                space = false;
                out.push(c);
            }
        }
        out
    }

    /// The ids of a cleaned text, blanks included, and the characters the voice does not know (with repeats).
    pub(crate) fn encode(&self, cleaned: &str) -> (Vec<i64>, Vec<char>) {
        let chars: Vec<char> = cleaned.chars().collect();
        let mut ids: Vec<i64> = Vec::with_capacity(chars.len());
        let mut dropped: Vec<char> = Vec::new();
        let mut i = 0usize;
        // the last symbol of ONE character that was read, and where its id is: a mark that follows may join it
        let mut last: Option<(usize, char)> = None;
        'next: while i < chars.len() {
            // a symbol of several characters first, the longest first (planted 23: never)
            let top = if vplant(23) { 1 } else { self.longest.min(chars.len() - i) };
            for n in (2..=top).rev() {
                let joined: String = chars[i..i + n].iter().collect();
                if let Some(&id) = self.symbols.get(&joined) {
                    ids.push(id);
                    i += n;
                    last = None;
                    continue 'next;
                }
            }
            let c = chars[i];
            i += 1;
            let mut buf = [0u8; 4];
            // a mark after a letter: the two in their composed form (NFC) when the voice knows every character of it, as in the composed
            // text these voices were trained on; a pair that NFC leaves alone (two letters, a Bengali letter and its dot) is not touched
            // (planted 25: never)
            if let Some((at, prev)) = last.filter(|_| !vplant(25)) {
                let pair: String = [prev, c].iter().collect();
                let joined = crate::hfmodel::tokjson::uni::nfc(&pair);
                // the composed form is one character (i + dot below), or two when the letter already carried a mark (o with a grave + dot
                // below is o with a dot below + grave): taken when the voice knows every character of it
                let got: Vec<(char, i64)> = joined.chars().filter_map(|ch| self.symbols.get(ch.to_string().as_str()).map(|&id| (ch, id))).collect();
                // never longer than the pair: NFC takes a dotted Bengali letter apart, and the voice knows that letter whole
                let n = joined.chars().count();
                if joined != pair && n <= 2 && !got.is_empty() && got.len() == n {
                    ids[at] = got[0].1;
                    let mut end = (at, got[0].0);
                    for &(ch, id) in &got[1..] {
                        end = (ids.len(), ch);
                        ids.push(id);
                    }
                    last = Some(end);
                    continue;
                }
            }
            if let Some(&id) = self.symbols.get(c.encode_utf8(&mut buf) as &str) {
                last = Some((ids.len(), c));
                ids.push(id);
                continue;
            }
            last = None;
            // not known as written: the parts of its canonical decomposition that the voice knows (the base letter without a tone mark)
            let mut any = false;
            if !vplant(13) {
                let parts = crate::hfmodel::tokjson::uni::nfd(c.encode_utf8(&mut buf));
                if parts.chars().count() > 1 {
                    for p in parts.chars() {
                        let mut b2 = [0u8; 4];
                        if let Some(&id) = self.symbols.get(p.encode_utf8(&mut b2) as &str) {
                            ids.push(id);
                            any = true;
                        }
                    }
                }
            }
            if !any {
                // planted 17: an unknown character is read as the id 0 (the padding) instead of being left out
                if vplant(17) {
                    ids.push(0);
                }
                dropped.push(c);
            }
        }
        (self.with_blanks(ids), dropped)
    }

    fn with_blanks(&self, ids: Vec<i64>) -> Vec<i64> {
        // planted 10: no blank at all
        let Some(b) = self.blank.filter(|_| !vplant(10)) else { return ids };
        let mut out: Vec<i64> = Vec::with_capacity(ids.len() * 2 + 1);
        // planted 11: the blank only between the ids
        if self.blank_at_start && !vplant(11) {
            out.push(b);
        }
        let n = ids.len();
        for (k, id) in ids.into_iter().enumerate() {
            out.push(id);
            if k + 1 < n || (self.blank_at_end && !vplant(11)) {
                out.push(b);
            }
        }
        out
    }
}

// ------------------------------------------------------------------------------------------------ chunks

/// True after a mark that ends a sentence wherever it stands (the Khmer and the Bengali / Devanagari full stops).
fn hard_stop(c: char) -> bool {
    matches!(c, '\u{17d4}' | '\u{17d5}' | '\u{0964}' | '\u{0965}')
}

fn soft_stop(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '\u{2026}')
}

/// The sentences of one paragraph: a cut after `. ! ?` or an ellipsis when white space (or the end) follows, and after a Khmer or
/// Bengali full stop wherever it stands. The mark stays with its sentence.
fn sentences(par: &str) -> Vec<String> {
    let chars: Vec<char> = par.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let next_space = chars.get(i + 1).map_or(true, |n| n.is_whitespace());
        if hard_stop(c) || (soft_stop(c) && next_space) {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

/// A piece longer than `limit` characters cut at its last white space before the limit (or at the limit).
fn cut_long(s: &str, limit: usize) -> Vec<String> {
    let mut chars: Vec<char> = s.trim().chars().collect();
    let mut out = Vec::new();
    while chars.len() > limit {
        let cut = chars[..limit].iter().rposition(|c| c.is_whitespace()).filter(|&p| p > 0).unwrap_or(limit);
        out.push(chars[..cut].iter().collect::<String>().trim().to_string());
        let rest: String = chars[cut..].iter().collect();
        chars = rest.trim().chars().collect();
    }
    if !chars.is_empty() {
        out.push(chars.iter().collect());
    }
    out
}

/// The text as chunks of at most `limit` characters: `(text, ends a paragraph)`. A paragraph is closed by an empty line.
pub(crate) fn chunk_text(text: &str, limit: usize) -> Vec<(String, bool)> {
    // planted 18: the limit is not applied
    let limit = if vplant(18) { usize::MAX / 4 } else { limit.max(1) };
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut par = String::new();
    let mut pars: Vec<String> = Vec::new();
    for line in norm.split('\n') {
        if line.trim().is_empty() {
            if !par.trim().is_empty() {
                pars.push(std::mem::take(&mut par));
            }
            par.clear();
        } else {
            if !par.is_empty() {
                par.push(' ');
            }
            par.push_str(line.trim());
        }
    }
    if !par.trim().is_empty() {
        pars.push(par);
    }
    for p in &pars {
        let mut cur = String::new();
        for s in sentences(p) {
            for piece in cut_long(&s, limit) {
                let (a, b) = (cur.chars().count(), piece.chars().count());
                if !cur.is_empty() && a + 1 + b > limit {
                    out.push((std::mem::take(&mut cur), false));
                    cur = piece;
                } else {
                    if !cur.is_empty() {
                        cur.push(' ');
                    }
                    cur.push_str(&piece);
                }
            }
        }
        if !cur.is_empty() {
            out.push((cur, true));
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------ the graph

/// Runs the graph for one chunk: the ids (blanks included) and, when the graph takes them, the three scales. Returns the samples.
pub(crate) trait Graph: Send + Sync {
    /// True when the graph has a `scales` input (false: its speed is fixed inside it).
    fn takes_scales(&self) -> bool;
    fn run(&self, ids: &[i64], scales: [f32; 3], seed: u64, cancel: &AtomicBool) -> Result<Vec<f32>, String>;
}

/// The product graph: the pure Rust ONNX interpreter.
struct OnnxGraph {
    session: crate::onnx::Session,
    in_ids: String,
    in_len: String,
    in_scales: Option<String>,
}

impl OnnxGraph {
    /// Loads the graph and finds its inputs by their types: int64 `[batch, time]` (the ids), int64 `[batch]` (the length) and, optional,
    /// float32 (the scales). Any other input (a speaker id, a language id) is refused: the voice would need what the folder does not give.
    fn load(path: &Path) -> Result<OnnxGraph, String> {
        let session = crate::onnx::Session::load(path)?;
        let (mut ids, mut len, mut scales) = (None, None, None);
        for s in session.inputs() {
            match (s.elem_type, s.dims.len()) {
                (7, 2) if ids.is_none() => ids = Some(s.name.clone()),
                (7, 1) if len.is_none() => len = Some(s.name.clone()),
                (1, 1) if scales.is_none() => scales = Some(s.name.clone()),
                _ => return Err(format!("this graph has an input '{}' that a voice of one speaker does not have: it is not supported", s.name)),
            }
        }
        let in_ids = ids.ok_or("this graph has no int64 input [batch, time] for the ids of the text: it is not a VITS voice graph")?;
        let in_len = len.ok_or("this graph has no int64 input [batch] for the length of the text: it is not a VITS voice graph")?;
        if session.outputs().is_empty() {
            return Err("this graph has no output".to_string());
        }
        Ok(OnnxGraph { session, in_ids, in_len, in_scales: scales })
    }
}

impl Graph for OnnxGraph {
    fn takes_scales(&self) -> bool {
        self.in_scales.is_some()
    }

    fn run(&self, ids: &[i64], scales: [f32; 3], seed: u64, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let mut inputs: Vec<(&str, Tensor)> = vec![
            (self.in_ids.as_str(), Tensor { shape: vec![1, ids.len()], data: TensorData::I64(ids.to_vec()) }),
            (self.in_len.as_str(), Tensor { shape: vec![1], data: TensorData::I64(vec![ids.len() as i64]) }),
        ];
        if let Some(name) = &self.in_scales {
            inputs.push((name.as_str(), Tensor { shape: vec![3], data: TensorData::F32(scales.to_vec()) }));
        }
        let outs = self.session.run(&inputs, seed, cancel)?;
        for (_, t) in outs {
            if let TensorData::F32(v) = t.data {
                return Ok(v);
            }
        }
        Err("the graph returned no float32 audio".to_string())
    }
}

// ------------------------------------------------------------------------------------------------ the voice

/// What a synthesis did besides the audio.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Report {
    pub chunks: usize,
    /// characters the voice does not know (left out), with repeats
    pub dropped_count: usize,
    /// the distinct characters left out, in order of first appearance, at most 32
    pub dropped: Vec<char>,
}

pub(crate) struct Vits {
    cfg: Cfg,
    graph: Box<dyn Graph>,
}

/// `BURITI_VITS_CLEANER=multilingual|basic` (environment only, diagnostic, read once per process).
fn cleaner_override() -> Option<Cleaner> {
    static V: std::sync::OnceLock<Option<Cleaner>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("BURITI_VITS_CLEANER").ok().as_deref().map(str::trim) {
        Some("multilingual") => Some(Cleaner::Multilingual),
        Some("basic") => Some(Cleaner::Basic),
        _ => None,
    })
}

fn read_small(dir: &Path, name: &str) -> Result<String, String> {
    let p = dir.join(name);
    let meta = std::fs::metadata(&p).map_err(|e| format!("cannot open {name}: {e}"))?;
    if meta.len() > (4 << 20) {
        return Err(format!("{name} is larger than 4 MiB"));
    }
    std::fs::read_to_string(&p).map_err(|e| format!("cannot read {name}: {e}"))
}

fn base_lang(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace('_', "-").split('-').next().unwrap_or("").to_string()
}

fn fade(w: &mut [f32]) {
    // about 5 ms at each end, linear, so that two chunks do not click where they meet
    let f = (w.len() / 8).min(120);
    for k in 0..f {
        let up = if f == 1 { 0.0 } else { k as f32 / (f - 1) as f32 };
        w[k] *= up;
        let idx = w.len() - f + k;
        w[idx] *= 1.0 - up;
    }
}

impl Vits {
    /// True when the folder holds a voice of this kind: `tts_meta.json`, or a `config.json` in the phoonnx layout.
    pub(crate) fn is_folder(dir: &Path) -> bool {
        if dir.join(F_META).is_file() {
            return true;
        }
        match read_small(dir, F_PHOONNX) {
            Ok(t) => t.contains("\"phoonnx_version\"") && t.contains("\"phoneme_id_map\""),
            Err(_) => false,
        }
    }

    /// The config of a voice folder.
    pub(crate) fn config_of(dir: &Path) -> Result<Cfg, String> {
        let mut cfg = if dir.join(F_META).is_file() { Cfg::parse_meta(&read_small(dir, F_META)?)? } else { Cfg::parse_phoonnx(&read_small(dir, F_PHOONNX)?)? };
        if let Some(c) = cleaner_override() {
            cfg.cleaner = c;
        }
        Ok(cfg)
    }

    /// Loads the voice from its (flat) folder: exactly one `.onnx` graph and its config.
    pub(crate) fn load(dir: &Path) -> Result<Vits, String> {
        let cfg = Vits::config_of(dir)?;
        let onnx = super::engine::find_onnx(dir)?;
        let graph = OnnxGraph::load(&dir.join(onnx))?;
        Ok(Vits::from_parts(cfg, Box::new(graph)))
    }

    /// The pieces put together (the tests use a fake graph).
    pub(crate) fn from_parts(cfg: Cfg, graph: Box<dyn Graph>) -> Vits {
        Vits { cfg, graph }
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    pub(crate) fn lang(&self) -> &str {
        &self.cfg.lang
    }

    fn check(&self, req: &SpeakRequest) -> Result<(), String> {
        if req.text.chars().count() > super::engine::MAX_TEXT_CHARS {
            return Err(err("err_tts_text_too_long", format!("the text has more than {} characters", super::engine::MAX_TEXT_CHARS)));
        }
        if !req.speed.is_finite() || req.speed < super::engine::MIN_SPEED || req.speed > super::engine::MAX_SPEED {
            return Err(err("err_tts_speed_range", format!("the speed must be a number from {} to {}", super::engine::MIN_SPEED, super::engine::MAX_SPEED)));
        }
        // planted 21: a request in another language is accepted
        if !self.cfg.lang.is_empty() && base_lang(&req.lang) != self.cfg.lang && !vplant(21) {
            return Err(err("err_tts_lang_unsupported", format!("the language '{}' is not supported by this model (supported: {})", req.lang, self.cfg.lang)));
        }
        // planted 20: a speed the graph cannot follow is accepted and ignored
        if !self.graph.takes_scales() && (req.speed - 1.0).abs() > 0.001 && !vplant(20) {
            return Err(err("err_tts_speed_fixed", "this voice has one speed only, fixed by its maker: set the speed to 1"));
        }
        Ok(())
    }

    /// The three scales of a request: the length scale divided by the speed.
    fn scales(&self, speed: f32) -> [f32; 3] {
        let s = self.cfg.scales.unwrap_or(DEFAULT_SCALES);
        // planted 15: a higher speed makes the speech longer
        let length = if vplant(15) { s[1] * speed } else { s[1] / speed };
        // planted 14: the two noise scales trade places with the length
        if vplant(14) {
            [length, s[0], s[2]]
        } else {
            [s[0], length, s[2]]
        }
    }

    /// The whole audio of a request and what was left out. `progress(done, total)` counts chunks.
    pub(crate) fn synthesize_report(&self, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<(Audio, Report), String> {
        self.check(req)?;
        let mut report = Report::default();
        // (ids, ends a paragraph)
        let mut work: Vec<(Vec<i64>, bool)> = Vec::new();
        for (chunk, para) in chunk_text(&req.text, MAX_CHUNK_CHARS) {
            let cleaned = self.cfg.clean(&chunk);
            let (ids, dropped) = self.cfg.encode(&cleaned);
            report.dropped_count += dropped.len();
            for c in dropped {
                if !report.dropped.contains(&c) && report.dropped.len() < 32 {
                    report.dropped.push(c);
                }
            }
            // a chunk is spoken when a letter of it reached the graph
            let known_letter = cleaned.chars().any(|c| {
                let mut buf = [0u8; 4];
                c.is_alphabetic() && (self.cfg.symbols.contains_key(c.encode_utf8(&mut buf) as &str) || crate::hfmodel::tokjson::uni::nfd(c.encode_utf8(&mut buf)).chars().any(|p| p.is_alphabetic() && self.cfg.symbols.contains_key(p.to_string().as_str())))
            });
            if known_letter && !ids.is_empty() {
                work.push((ids, para));
            } else if let Some(last) = work.last_mut() {
                last.1 = last.1 || para;
            }
        }
        if work.is_empty() {
            return Err(err("err_tts_empty_text", "there is nothing to say: the text has no letter this voice knows"));
        }
        let total = work.len();
        report.chunks = total;
        progress(0, total);
        let scales = self.scales(req.speed);
        let rate = self.cfg.sample_rate;
        let mut samples: Vec<f32> = Vec::new();
        for (i, (ids, para)) in work.iter().enumerate() {
            if cancelled(cancel) {
                return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
            }
            // planted 19: every chunk gets the same noise
            let k = if vplant(19) { 0u64 } else { i as u64 };
            let seed = super::engine::fnv64(&[req.text.as_bytes(), req.voice.as_bytes(), &k.to_le_bytes()]);
            let mut wav = self.graph.run(ids, scales, seed, cancel)?;
            if cancelled(cancel) {
                return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
            }
            if wav.is_empty() {
                return Err(err("err_tts_bad_audio", "the graph produced no audio for a piece of the text"));
            }
            // planted 22: audio that is not numbers is passed on
            if wav.iter().any(|v| !v.is_finite()) && !vplant(22) {
                return Err(err("err_tts_bad_audio", "the graph produced audio with values that are not numbers"));
            }
            if wav.len() > MAX_CHUNK_SECONDS * rate as usize {
                return Err(err("err_tts_duration_mismatch", format!("the graph gave {} seconds of audio for one piece of the text", wav.len() / rate as usize)));
            }
            for v in wav.iter_mut() {
                *v = v.clamp(-1.0, 1.0);
            }
            fade(&mut wav);
            samples.extend_from_slice(&wav);
            // planted 16: no silence between the chunks
            if i + 1 < total && !vplant(16) {
                let gap = if *para { PARAGRAPH_GAP_SECONDS } else { GAP_SECONDS };
                samples.extend(std::iter::repeat(0.0f32).take((gap * rate as f32).round() as usize));
            }
            progress(i + 1, total);
        }
        Ok((Audio { samples, sample_rate: rate }, report))
    }

    pub(crate) fn synthesize(&self, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
        let (audio, report) = self.synthesize_report(req, cancel, progress)?;
        if report.dropped_count > 0 {
            // the characters only, never the text
            let list: String = report.dropped.iter().map(|c| format!("U+{:04X}", *c as u32)).collect::<Vec<_>>().join(" ");
            eprintln!("[audiogen] this voice does not know {} character(s) of the text and left them out: {list}", report.dropped_count);
        }
        Ok(audio)
    }
}

/// The engine entry for a voice folder: load it, speak, free it (the same contract as the other engines of the routes).
pub(crate) fn speak(dir: &Path, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
    let m = Vits::load(dir)?;
    m.synthesize(req, cancel, progress)
}
