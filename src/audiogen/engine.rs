//! The Kitten TTS 2 synthesis: sentences -> phonemes -> chunks -> graph runs -> trimmed, faded and joined audio.
//!
//! Everything about the audio itself follows the vendor's `model.py` (read as text, never run), see the table:
//!
//! | step | rule | source |
//! |---|---|---|
//! | input ids | `[0] + ids + [10] + [0]`, characters outside the vocabulary dropped | `_tokens` |
//! | style | row `min(len(ids) - 1, rows - 1)` of the voice, shape `[1, 256]` | `_chunk` |
//! | speed | a `[1]` float input of the graph (durations are divided by it inside the graph) | `_run` |
//! | outputs | `waveform` float32 and `durations` int64, one duration per input id | `_run` |
//! | length | `len(waveform) == 600 * sum(durations)` (24 kHz, 25 ms per frame) | study, README |
//! | clip, trim | clip to [-1, 1]; cut `(durations[0] - 1)` frames at the start (not in the first chunk) and `(durations[-1] - 1)` frames at the end | `_chunk` |
//! | fades | `min(120, len / 8)` samples, linear, at both ends | `_chunk` |
//! | gap | 0.15 s of silence BETWEEN chunks (not after the last) | `generate` |
//! | chunks | at most 350 phonemes: sentences packed greedily, a longer one cut at spaces | `front_end`, `_wrap` |
//!
//! What this port chooses itself: a paragraph break always ends a chunk and its gap is 0.35 s; the noise of the vocoder
//! (`RandomNormalLike`, unseeded upstream) gets a seed made from the text, so the same request gives the same audio.
//!
//! The graph runs behind the `Runner` trait: `OnnxRunner` (the pure Rust interpreter of `src/onnx/`) in the product, a fake
//! in the tests. NOT PROVEN on a real graph: see `mod.rs`.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

#[allow(unused_imports)]
use super::front::{FrontEnd, PtFrontEnd};
use super::split::split_sentences;
use super::types::{Audio, SpeakRequest, VoiceInfo};
use super::vocab::Vocab;
use super::voices::{Voice, VoiceSet};

/// Samples per duration frame (24 kHz x 25 ms).
pub(crate) const SAMPLES_PER_FRAME: usize = 600;
/// Phonemes of one chunk (the vendor's `MAX_PHON`, the 90th percentile of the training lists).
pub(crate) const MAX_PHON: usize = 350;
/// Silence between two chunks, seconds.
pub(crate) const GAP_SECONDS: f64 = 0.15;
/// Silence after a chunk that ends a paragraph, seconds (this port's choice).
pub(crate) const PARAGRAPH_GAP_SECONDS: f64 = 0.35;
/// Longest text taken, in characters (the routes cap it lower).
pub(crate) const MAX_TEXT_CHARS: usize = 50_000;
pub(crate) const MIN_SPEED: f32 = 0.5;
pub(crate) const MAX_SPEED: f32 = 2.0;
/// Fade length at each end of a chunk, samples (about 5 ms).
const FADE_SAMPLES: usize = 120;

/// An error with a stable code for the screen (`err_tts_*`); the English text is for logs and the API.
fn err(code: &str, en: impl AsRef<str>) -> String {
    crate::errcode::coded(code, &[], en)
}

fn cancelled(cancel: &AtomicBool) -> bool {
    !super::plant(19) && cancel.load(Ordering::Relaxed)
}

/// What the graph returned for one chunk.
pub(crate) struct RunOut {
    pub wave: Vec<f32>,
    pub durations: Vec<i64>,
}

/// Runs the graph: `input_ids [1, T]`, `style [1, 256]`, `speed [1]` -> `waveform`, `durations`.
pub(crate) trait Runner: Send + Sync {
    fn run(&self, ids: &[i64], style: &[f32], speed: f32, seed: u64, cancel: &AtomicBool) -> Result<RunOut, String>;
}

/// The product runner: the pure Rust ONNX interpreter.
pub(crate) struct OnnxRunner {
    session: crate::onnx::Session,
}

impl OnnxRunner {
    /// Loads a graph and checks that it has the Kitten signature.
    pub(crate) fn load(path: &Path) -> Result<OnnxRunner, String> {
        let session = crate::onnx::Session::load(path)?;
        for need in ["input_ids", "style", "speed"] {
            if !session.inputs().iter().any(|s| s.name == need) {
                return Err(format!("this graph has no input '{need}': it is not a Kitten TTS 2 graph"));
            }
        }
        for need in ["waveform", "durations"] {
            if !session.outputs().iter().any(|s| s.name == need) {
                return Err(format!("this graph has no output '{need}': it is not a Kitten TTS 2 graph"));
            }
        }
        Ok(OnnxRunner { session })
    }
}

impl Runner for OnnxRunner {
    fn run(&self, ids: &[i64], style: &[f32], speed: f32, seed: u64, cancel: &AtomicBool) -> Result<RunOut, String> {
        use crate::onnx::types::{Tensor, TensorData};
        let inputs = [
            ("input_ids", Tensor { shape: vec![1, ids.len()], data: TensorData::I64(ids.to_vec()) }),
            ("style", Tensor { shape: vec![1, style.len()], data: TensorData::F32(style.to_vec()) }),
            ("speed", Tensor { shape: vec![1], data: TensorData::F32(vec![speed]) }),
        ];
        let outs = self.session.run(&inputs, seed, cancel)?;
        let mut wave = None;
        let mut durations = None;
        for (name, t) in outs {
            match (name.as_str(), t.data) {
                ("waveform", TensorData::F32(v)) => wave = Some(v),
                ("durations", TensorData::I64(v)) => durations = Some(v),
                ("durations", TensorData::I32(v)) => durations = Some(v.into_iter().map(i64::from).collect()),
                _ => {}
            }
        }
        let wave = wave.ok_or("the graph returned no float 'waveform' output")?;
        let durations = durations.ok_or("the graph returned no integer 'durations' output")?;
        Ok(RunOut { wave, durations })
    }
}

/// One piece of the result, handed to the sink as soon as its chunk is done. The pieces joined in order are the whole audio.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StreamPiece {
    /// The chunk's audio, followed by its gap of silence (not for the last chunk).
    pub audio: Audio,
    pub index: usize,
    pub total: usize,
}

/// What the sink of a synthesis hears: first the plan, then each finished chunk.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StreamEvent {
    /// The number of chunks the text became (sent once, before the first chunk is run).
    Planned { total: usize },
    Piece(StreamPiece),
}

/// What a synthesis did besides the audio.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Report {
    pub sentences: usize,
    pub chunks: usize,
    /// Phoneme characters the vocabulary does not know (dropped), with repeats.
    pub dropped_count: usize,
    /// The distinct dropped characters.
    pub dropped: Vec<char>,
}

/// A loaded audio model: the graph, its vocabulary and voices, and the front end of the language.
pub(crate) struct AudioModel {
    name: String,
    runner: Box<dyn Runner>,
    vocab: Vocab,
    voices: VoiceSet,
    infos: Vec<VoiceInfo>,
    front: Box<dyn FrontEnd>,
    sample_rate: u32,
    /// Canora (a Kokoro fine-tune) and Kokoro: the style row is chosen by the number of phonemes, the audio is not trimmed
    canora: bool,
}

/// A plain file name (no folder, no drive): the files of a model are looked up inside its own folder only.
pub(crate) fn plain_name(n: &str) -> bool {
    !n.is_empty() && n != "." && n != ".." && !n.contains('/') && !n.contains('\\') && !n.contains(':')
}

pub(crate) fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// "female" or "male" when the model's own description says so, else "".
pub(crate) fn gender_of(description: &str) -> String {
    let d = description.to_lowercase();
    if d.contains("female") {
        "female".into()
    } else if d.contains("male") {
        "male".into()
    } else {
        String::new()
    }
}

/// FNV-1a 64 bit over the pieces (the seed of the vocoder noise).
pub(crate) fn fnv64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in parts {
        for b in *p {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn secs_to_samples(secs: f64, rate: u32) -> usize {
    (secs * rate as f64).round() as usize
}

/// The vendor's `_wrap`: a phoneme string longer than `max` characters is cut at its last space before `max` (or at `max`). Mandarin has a space only
/// after a punctuation mark: without one the cut is at the `/` between two words.
pub(crate) fn wrap_phonemes(ps: &str, max: usize) -> Vec<String> {
    let mut chars: Vec<char> = ps.trim().chars().collect();
    let mut out = Vec::new();
    while chars.len() > max {
        let cut = chars[..max].iter().rposition(|c| *c == ' ').filter(|&p| p > 0).or_else(|| chars[..max].iter().rposition(|c| *c == '/').filter(|&p| p > 0)).unwrap_or(max);
        out.push(chars[..cut].iter().collect::<String>());
        let rest: String = chars[cut..].iter().collect();
        chars = rest.trim().trim_start_matches('/').chars().collect();
    }
    if !chars.is_empty() {
        out.push(chars.iter().collect());
    }
    out
}

/// Packs the phoneme strings of the sentences into chunks of at most `MAX_PHON` characters. Each unit is
/// `(phonemes, ends_a_paragraph)`; a paragraph end closes the chunk. Returns `(phonemes, gap_after_seconds)`.
pub(crate) fn pack_chunks(units: &[(String, bool)]) -> Vec<(String, f64)> {
    pack_chunks_max(units, MAX_PHON)
}

/// `pack_chunks` with another limit (`FrontEnd::max_phonemes`).
pub(crate) fn pack_chunks_max(units: &[(String, bool)], limit: usize) -> Vec<(String, f64)> {
    // planted defect: chunks 50 characters over the limit
    let max = if super::plant(15) { limit + 50 } else { limit };
    let mut out: Vec<(String, f64)> = Vec::new();
    let mut cur = String::new();
    for (ps, para) in units {
        for piece in wrap_phonemes(ps, max) {
            let cur_len = cur.chars().count();
            let len = piece.chars().count();
            if !cur.is_empty() && cur_len + 1 + len > max {
                out.push((std::mem::take(&mut cur), GAP_SECONDS));
                cur = piece;
            } else {
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(&piece);
            }
        }
        // planted defect: a paragraph end does not close the chunk
        if *para && !cur.is_empty() && !super::plant(16) {
            out.push((std::mem::take(&mut cur), PARAGRAPH_GAP_SECONDS));
        }
    }
    if !cur.is_empty() {
        out.push((cur, GAP_SECONDS));
    }
    out
}

/// The vendor's trimming and fades for one chunk of audio. `keep_start`: the first chunk keeps its start pause.
pub(crate) fn finish_chunk(w: Vec<f32>, durations: &[i64], keep_start: bool) -> Vec<f32> {
    finish_chunk_with(w, durations, keep_start, true)
}

/// `trim = false`: the audio is only clipped and faded (Canora: the vendor does not cut the pauses of its graph).
pub(crate) fn finish_chunk_with(mut w: Vec<f32>, durations: &[i64], keep_start: bool, trim: bool) -> Vec<f32> {
    let spf = SAMPLES_PER_FRAME;
    for v in w.iter_mut() {
        *v = v.clamp(-1.0, 1.0);
    }
    let keep_start = keep_start && !super::plant(11);
    let first = durations.first().copied().unwrap_or(1);
    let last = durations.last().copied().unwrap_or(1);
    let lead = if keep_start || !trim { 0 } else { (first - 1).max(0) as usize * spf };
    let trail = if trim { (last - 1).max(0) as usize * spf } else { 0 };
    if lead + trail + spf < w.len() {
        let end = w.len() - trail;
        w = w[lead..end].to_vec();
    }
    // about 5 ms fades, linear, as `np.linspace(0, 1, f)` and `np.linspace(1, 0, f)`
    let f = if super::plant(12) { 0 } else { (w.len() / 8).min(FADE_SAMPLES) };
    for k in 0..f {
        let up = if f == 1 { 0.0 } else { k as f32 / (f - 1) as f32 };
        let down = if f == 1 { 1.0 } else { 1.0 - k as f32 / (f - 1) as f32 };
        w[k] *= up;
        let idx = w.len() - f + k;
        w[idx] *= down;
    }
    w
}

impl AudioModel {
    /// Loads a model from its folder (the flat folder of the download: exactly one `*.onnx` graph, one `voices_<lang>.npz`,
    /// `vocab.json` and, optional, `config.json`). More than one graph or voices file in the folder is an error: the
    /// catalog downloads one of each.
    pub(crate) fn load(dir: &Path) -> Result<AudioModel, String> {
        if AudioModel::is_canora_folder(dir) {
            return AudioModel::load_canora(dir);
        }
        if super::kokoro::is_folder(dir) {
            return super::kokoro::load(dir, "");
        }
        let (onnx, lang) = find_files(dir)?;
        AudioModel::load_files(dir, &onnx, &lang)
    }

    /// Loads the model for ONE language of a request (`pt-BR`, `es-ES`, `en` ...): the graph of the folder and the voices file of that
    /// language (`voices_<code>.npz`, the code is the part before the dash). A folder may hold the voices of several languages.
    pub(crate) fn load_lang(dir: &Path, lang: &str) -> Result<AudioModel, String> {
        if AudioModel::is_canora_folder(dir) {
            return AudioModel::load_canora(dir);
        }
        if super::kokoro::is_folder(dir) {
            return super::kokoro::load(dir, lang);
        }
        let code: String = lang.split(['-', '_']).next().unwrap_or("").trim().to_ascii_lowercase();
        let onnx = find_onnx(dir)?;
        AudioModel::load_files(dir, &onnx, &code)
    }

    /// Loads a Kitten TTS 2 model from a folder: the graph `onnx_file`, `vocab.json`, `voices_<lang>.npz` and (optional)
    /// `config.json`, which gives the sample rate, the name and the labels of the voices. `voices_lang` is the language code
    /// of the voice file (`pt`). The file names are looked up inside `dir` only. Only Portuguese has a front end so far.
    pub(crate) fn load_files(dir: &Path, onnx_file: &str, voices_lang: &str) -> Result<AudioModel, String> {
        if !plain_name(onnx_file) {
            return Err(format!("'{onnx_file}' is not a plain file name"));
        }
        let lang = voices_lang.trim().to_ascii_lowercase();
        if lang.is_empty() || lang.len() > 8 || !lang.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(format!("'{voices_lang}' is not a language code of a voices file"));
        }
        // the text front end of the language (Portuguese, Spanish, ... ; English reads its dictionary from the model folder)
        let front = super::front_langs::front_for(&lang, dir)?;
        let runner = OnnxRunner::load(&dir.join(onnx_file))?;
        let vocab = Vocab::load(&dir.join("vocab.json"))?;
        let voices = VoiceSet::load(&dir.join(format!("voices_{lang}.npz")))?;
        let cfg = read_config(&dir.join("config.json"))?;
        let name = cfg.as_ref().and_then(|c| c.get("name")).and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| onnx_file.trim_end_matches(".onnx").to_string());
        let sample_rate = cfg
            .as_ref()
            .and_then(|c| c.get("sample_rate"))
            .and_then(|v| v.as_u64())
            .filter(|r| (8000..=96000).contains(r))
            .map(|r| r as u32)
            .unwrap_or(24000);
        let listed = cfg.as_ref().and_then(|c| c.get("voices")).and_then(|v| v.get(lang.as_str())).and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let infos = voice_infos(&voices, &listed);
        Ok(AudioModel::from_parts(name, Box::new(runner), vocab, voices, infos, front, sample_rate))
    }

    /// The pieces put together (the tests build a model from fakes this way).
    pub(crate) fn from_parts(name: String, runner: Box<dyn Runner>, vocab: Vocab, voices: VoiceSet, infos: Vec<VoiceInfo>, front: Box<dyn FrontEnd>, sample_rate: u32) -> AudioModel {
        let infos = if infos.is_empty() { voice_infos(&voices, &[]) } else { infos };
        AudioModel { name, runner, vocab, voices, infos, front, sample_rate, canora: false }
    }

    /// The rules of Kokoro and Canora: the style row by the number of phonemes, the pauses of the graph kept.
    pub(crate) fn with_kokoro_rules(mut self) -> AudioModel {
        self.canora = true;
        self
    }

    /// Loads Canora Portuguese from its folder: `model_fp16.onnx`, `config.json` (it carries the vocabulary), `beatriz.bin` and `rafael.bin` (the voices as raw
    /// float32 rows). The text front end is the Portuguese one: Canora was trained on the same espeak-style phonemes as Kitten.
    pub(crate) fn load_canora(dir: &Path) -> Result<AudioModel, String> {
        // computed in float32: in float16 a sentence of more than a few seconds overflowed the phase of the sine source and came out as NaN (found 2026-12-27)
        let mut runner = OnnxRunner::load(&dir.join("model_fp16.onnx"))?;
        runner.session = runner.session.compute_in_f32();
        let cfg_text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("cannot read config.json: {e}"))?;
        let vocab = Vocab::from_config_json(&cfg_text)?;
        let mut list = Vec::new();
        for key in ["beatriz", "rafael"] {
            let p = dir.join(format!("{key}.bin"));
            let meta = std::fs::metadata(&p).map_err(|e| format!("cannot open the voice {key}: {e}"))?;
            if meta.len() > (4 << 20) {
                return Err(format!("the voice {key} is larger than 4 MiB"));
            }
            let bytes = std::fs::read(&p).map_err(|e| format!("cannot read the voice {key}: {e}"))?;
            list.push(Voice::from_raw_f32_le(key, &bytes)?);
        }
        let voices = VoiceSet::from_voices(list);
        let infos = voice_infos(&voices, &[]);
        let mut m = AudioModel::from_parts("Canora Portuguese".to_string(), Box::new(runner), vocab, voices, infos, Box::new(PtFrontEnd), 24000);
        m.canora = true;
        Ok(m)
    }

    /// True when the folder is a Canora folder.
    pub(crate) fn is_canora_folder(dir: &Path) -> bool {
        dir.join("model_fp16.onnx").is_file() && dir.join("beatriz.bin").is_file()
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// The voices of this model, in the order of its own list.
    pub(crate) fn voices(&self) -> &[VoiceInfo] {
        &self.infos
    }

    /// The language codes this model can speak; the first is the canonical one.
    pub(crate) fn supported_langs(&self) -> &'static [&'static str] {
        self.front.langs()
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn lang_ok(&self, lang: &str) -> bool {
        let l = lang.trim().to_ascii_lowercase().replace('_', "-");
        self.front.langs().iter().any(|s| s.eq_ignore_ascii_case(&l))
    }

    /// The first voice of the model's own list.
    fn first_voice(&self) -> Result<&Voice, String> {
        let id = self.infos.first().map(|i| i.id.as_str()).ok_or_else(|| "the model has no voice".to_string())?;
        self.voices.get(id).ok_or_else(|| "the model has no voice".to_string())
    }

    /// The voice asked for: its id or its label in any letter case; empty means the first of the list.
    fn pick_voice(&self, want: &str) -> Result<&Voice, String> {
        let want = want.trim();
        if want.is_empty() {
            return self.first_voice();
        }
        for info in &self.infos {
            if info.id.eq_ignore_ascii_case(want) || info.label.eq_ignore_ascii_case(want) {
                if let Some(v) = self.voices.get(&info.id) {
                    return Ok(v);
                }
            }
        }
        // planted defect: an unknown voice silently becomes the first one
        if super::plant(18) {
            return self.first_voice();
        }
        Err(err("err_tts_voice_unknown", format!("the voice '{want}' does not exist in this model")))
    }

    fn check_request(&self, req: &SpeakRequest) -> Result<(), String> {
        if req.text.chars().count() > MAX_TEXT_CHARS {
            return Err(err("err_tts_text_too_long", format!("the text has more than {MAX_TEXT_CHARS} characters")));
        }
        if !req.speed.is_finite() || req.speed < MIN_SPEED || req.speed > MAX_SPEED {
            return Err(err("err_tts_speed_range", format!("the speed must be a number from {MIN_SPEED} to {MAX_SPEED}")));
        }
        if !self.lang_ok(&req.lang) {
            return Err(err("err_tts_lang_unsupported", format!("the language '{}' is not supported by this model (supported: {})", req.lang, self.front.langs().join(", "))));
        }
        Ok(())
    }

    /// Runs the graph for one chunk of phonemes and returns the trimmed, faded audio.
    fn run_chunk(&self, phonemes: &str, voice: &Voice, speed: f32, seed: u64, first: bool, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let ids = self.vocab.encode(phonemes).ids;
        // Canora picks the row by the number of phonemes (`voice[len(phonemes) - 1]`), the ids hold the two paddings besides
        let style = voice.style_row(if self.canora { ids.len().saturating_sub(2) } else { ids.len() });
        // planted defect: the speed is applied twice
        let spd = if super::plant(7) { speed * speed } else { speed };
        let out = self.runner.run(&ids, style, spd, seed, cancel)?;
        if cancelled(cancel) {
            return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
        }
        if out.durations.len() != ids.len() {
            return Err(err("err_tts_duration_mismatch", format!("the graph gave {} durations for {} input ids", out.durations.len(), ids.len())));
        }
        if out.durations.iter().any(|d| *d < 0) {
            return Err(err("err_tts_duration_mismatch", "the graph gave a negative duration"));
        }
        let total = out.durations.iter().fold(0usize, |a, d| a.saturating_add(*d as usize));
        // the invariant of the model: one duration frame is 600 samples
        if !super::plant(8) && out.wave.len() != total.saturating_mul(SAMPLES_PER_FRAME) {
            return Err(err(
                "err_tts_duration_mismatch",
                format!("the graph gave {} samples for {} duration frames (expected {} samples per frame, {} in all)", out.wave.len(), total, SAMPLES_PER_FRAME, total.saturating_mul(SAMPLES_PER_FRAME)),
            ));
        }
        if out.wave.iter().any(|v| !v.is_finite()) {
            return Err(err("err_tts_bad_audio", "the graph produced audio with values that are not numbers"));
        }
        Ok(finish_chunk_with(out.wave, &out.durations, first, !self.canora))
    }

    /// Synthesizes the text sentence by sentence and hands each chunk to `sink` as it is finished (the chunk's audio is
    /// followed by its gap of silence, except for the last one). `seed` fixes the vocoder noise; `None` derives it from the
    /// text, so the same request gives the same audio. Stops with `err_tts_cancelled` when `cancel` is set.
    pub(crate) fn synthesize_stream(&self, req: &SpeakRequest, seed: Option<u64>, cancel: &AtomicBool, sink: &mut dyn FnMut(StreamEvent)) -> Result<Report, String> {
        self.check_request(req)?;
        let voice = self.pick_voice(&req.voice)?;
        let sentences = split_sentences(&req.text);
        if sentences.is_empty() {
            // planted defect: an empty text is accepted and gives an empty result
            if super::plant(20) {
                return Ok(Report::default());
            }
            return Err(err("err_tts_empty_text", "there is nothing to say: the text has no letter or digit"));
        }
        let mut report = Report { sentences: sentences.len(), ..Report::default() };
        let mut dropped_set: BTreeSet<char> = BTreeSet::new();
        let mut units: Vec<(String, bool)> = Vec::new();
        for s in &sentences {
            if cancelled(cancel) {
                return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
            }
            let ph = self.front.phonemes(&s.text, &req.lang)?;
            let (kept, dropped) = self.vocab.filter(&ph);
            report.dropped_count += dropped.count;
            dropped_set.extend(dropped.chars);
            if kept.chars().any(|c| c.is_alphabetic()) {
                units.push((kept, s.paragraph_after));
            }
        }
        report.dropped = dropped_set.into_iter().collect();
        if units.is_empty() {
            return Err(err("err_tts_empty_text", "there is nothing to say: the front end gave no sound for this text"));
        }
        // planted (a72): the long chunks of the other languages for Mandarin too
        let limit = if crate::tts::g2p::plant_kzh(17) { MAX_PHON } else { self.front.max_phonemes().clamp(1, MAX_PHON) };
        let chunks = pack_chunks_max(&units, limit);
        let total = chunks.len();
        report.chunks = total;
        sink(StreamEvent::Planned { total });
        let alt = self.voices.other_than(voice.key());
        for (i, (ph, gap)) in chunks.iter().enumerate() {
            if cancelled(cancel) {
                return Err(err("err_tts_cancelled", "the synthesis was cancelled"));
            }
            // planted defect: every second chunk is spoken with another voice
            let v = if super::plant(9) && i % 2 == 1 { alt.unwrap_or(voice) } else { voice };
            let chunk_seed = match seed {
                Some(s) => s.wrapping_add(i as u64),
                None => fnv64(&[req.text.as_bytes(), voice.key().as_bytes(), &(i as u64).to_le_bytes()]),
            };
            let samples = self.run_chunk(ph, v, req.speed, chunk_seed, i == 0, cancel)?;
            let last = i + 1 == total;
            // planted defect: a gap after the last chunk too
            let gap_n = if !last || super::plant(6) { secs_to_samples(*gap, self.sample_rate) } else { 0 };
            let mut audio = samples;
            audio.extend(std::iter::repeat(0.0f32).take(gap_n));
            sink(StreamEvent::Piece(StreamPiece { audio: Audio { samples: audio, sample_rate: self.sample_rate }, index: i, total }));
        }
        Ok(report)
    }

    /// The whole audio of a request. `progress(done, total)` counts CHUNKS (a chunk holds one or more sentences, at most 350
    /// phonemes): `(0, total)` when the work is planned, then `(i + 1, total)` after each chunk.
    pub(crate) fn synthesize(&self, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
        let mut samples: Vec<f32> = Vec::new();
        self.synthesize_stream(req, None, cancel, &mut |ev| match ev {
            StreamEvent::Planned { total } => progress(0, total),
            StreamEvent::Piece(p) => {
                samples.extend_from_slice(&p.audio.samples);
                progress(p.index + 1, p.total);
            }
        })?;
        Ok(Audio { samples, sample_rate: self.sample_rate })
    }
}

/// The graph and the voices file of a model folder: `(onnx file name, language code of voices_<lang>.npz)`.
/// The ONE `.onnx` graph of a model folder.
pub(crate) fn find_onnx(dir: &Path) -> Result<String, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("cannot open the model folder: {e}"))?;
    let mut onnx: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.to_ascii_lowercase().ends_with(".onnx")).collect();
    onnx.sort();
    if onnx.len() != 1 {
        return Err(format!("the model folder must hold exactly one .onnx graph, it holds {}", onnx.len()));
    }
    Ok(onnx.remove(0))
}

pub(crate) fn find_files(dir: &Path) -> Result<(String, String), String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("cannot open the model folder: {e}"))?;
    let mut onnx: Vec<String> = Vec::new();
    let mut voices: Vec<String> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".onnx") {
            onnx.push(name);
        } else if lower.starts_with("voices_") && lower.ends_with(".npz") {
            voices.push(name);
        }
    }
    onnx.sort();
    voices.sort();
    if onnx.len() != 1 {
        return Err(format!("the model folder must hold exactly one .onnx graph, it holds {}", onnx.len()));
    }
    if voices.len() != 1 {
        return Err(format!("the model folder must hold exactly one voices_<language>.npz file, it holds {}", voices.len()));
    }
    let v = voices.remove(0);
    let lang = v["voices_".len()..v.len() - ".npz".len()].to_ascii_lowercase();
    Ok((onnx.remove(0), lang))
}

/// Reads `config.json` when it exists (at most 4 MiB); an unreadable one is an error, a missing one is `None`.
fn read_config(path: &Path) -> Result<Option<serde_json::Value>, String> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };
    if meta.len() > (4 << 20) {
        return Err("config.json is larger than 4 MiB".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read config.json: {e}"))?;
    serde_json::from_str(&text).map(Some).map_err(|e| format!("config.json is not valid JSON: {e}"))
}

/// The voice list: the entries of the config that exist in the voice file, in the config's order, then the voices of the
/// file that the config does not list (labelled by their key). The gender comes from the model's own description only.
pub(crate) fn voice_infos(voices: &VoiceSet, listed: &[serde_json::Value]) -> Vec<VoiceInfo> {
    let mut out: Vec<VoiceInfo> = Vec::new();
    for e in listed {
        let key = e.get("key").and_then(|v| v.as_str()).unwrap_or("");
        if key.is_empty() || voices.get(key).is_none() || out.iter().any(|i| i.id.eq_ignore_ascii_case(key)) {
            continue;
        }
        let label = e.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| capitalize(key));
        let gender = gender_of(e.get("description").and_then(|v| v.as_str()).unwrap_or(""));
        out.push(VoiceInfo { id: key.to_string(), label, gender });
    }
    for key in voices.keys() {
        if !out.iter().any(|i| i.id.eq_ignore_ascii_case(key)) {
            out.push(VoiceInfo { id: key.to_string(), label: capitalize(key), gender: String::new() });
        }
    }
    out
}
