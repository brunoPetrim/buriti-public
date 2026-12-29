//! Qwen3-ASR 0.6B and 1.7B in the own engine: `Qwen/Qwen3-ASR-0.6B` and `-1.7B`, Apache 2.0, speech to text in 30 languages.
//! EXPERIMENTAL.
//!
//! The files are the GGUF pair of `ggml-org`: a text model of the architecture `qwen3vl` that the engine already runs, and an
//! `mmproj` with the audio encoder (`encoder.rs`). The references are llama.cpp b13683 (`tools/mtmd`, MIT) and QwenLM/Qwen3-ASR
//! (Apache 2.0, commit 7c6daf77a2421100f5fb066495372c00129d39ff); each file says what it follows.
//!
//! The prompt is the chat template of the model: a system turn with free text that helps it (names, terms), a user turn with the
//! audio alone, and the start of the answer. The model writes `language Portuguese<asr_text>...`; to force a language those first
//! words are given to it. The audio takes plain positions (`Qwen3ASRThinkerTextModel` counts the three axes alike), so nothing of the
//! 3D positions of Qwen3-VL is used.
//!
//! What it does not do, and refuses: translation, beam search, times of words (they need another model, Qwen3-ForcedAligner).

use std::path::Path;

use crate::errcode::coded;

use super::{
    cohere_asr::pick,
    model::{Model, Session},
    whisper::{decode::Segment, rng::Mt19937, Transcript, MAX_SAMPLES},
};

mod encoder;
mod mel;
mod text;

pub use text::{no_space, LANGUAGES};

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

/// Our names of the two files in the folder of the model.
pub const DECODER: &str = "decoder.gguf";
pub const PROJECTOR: &str = "mmproj.gguf";
const RATE: usize = super::audio::mel::SAMPLE_RATE;
/// Length of the pieces whose start and end become the times of a subtitle.
const TIMED_PIECE: usize = 30 * RATE;
/// `max_new_tokens` of the vLLM backend of the reference. A shorter clip gets a smaller limit of our own, far above fast speech, so
/// that a model that loops stops early: 100 tokens and 16 for each second.
const MAX_NEW: usize = 4096;

/// Planted defects (`BURITI_PLANT_A71_ASR=<n>`, test builds only, read once per process): 1 the end of the clip is not mirrored,
/// 2 the last frame is kept, 3 the floor of the spectrogram follows each frame, 4 band and time of the kernels are swapped, 5 the
/// channels and bands of a time step are in the wrong order, 6 the positions go on from chunk to chunk, 7 the steps of the
/// completion are kept, 8 the whole clip attends to itself, 9 the GELU is the tanh form, 10 no final norm, 11 the audio is not
/// given to the text model, 12 the forced language is not in the prompt, 13 the language the model names stays in the text, 14 repetitions stay,
/// 15 the helping text is left out, 16 all pieces start at 0, 17 the cut is at the loudest point, 18 a short clip is not completed,
/// 19 an unknown language is accepted, 20 the pieces are joined without a space.
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A71_ASR").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == _n
    }
    #[cfg(not(test))]
    {
        false
    }
}

pub(crate) fn cancelled() -> String {
    super::whisper::cancelled()
}

/// What the caller asks of one transcription.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// a code of `LANGUAGES`; `None` = the model decides and says which it heard
    pub language: Option<String>,
    /// free text that helps the model: names, terms, the subject
    pub context: Option<String>,
    /// cut the clip in pieces of about 30 s and give the times of each
    pub times: bool,
    /// 0 = always the most likely token
    pub temperature: f32,
}

/// The tokens the prompt is made of.
struct Marks {
    turn: u32,
    end: u32,
    audio_start: u32,
    audio_end: u32,
    pad: u32,
    text: u32,
}

/// A loaded model.
pub struct Qwen3Asr {
    model: Model,
    proj: encoder::Projector,
    marks: Marks,
    stop: [u32; 2],
}

pub fn is_language(code: &str) -> bool {
    text::name_of(code).is_some() || plant(19)
}

pub fn language_error(code: &str) -> String {
    let known = LANGUAGES.map(|l| l.0).join(", ");
    coded("err_qasr_language", &[code], format!("Qwen3-ASR does not know the language \"{code}\". It works with: {known}."))
}

impl Qwen3Asr {
    /// Opens the folder with `DECODER` and `PROJECTOR`.
    pub fn load(dir: &Path) -> Result<Qwen3Asr, String> {
        Self::from_parts(Model::load(&dir.join(DECODER))?, encoder::Projector::open(&dir.join(PROJECTOR))?)
    }

    fn from_parts(model: Model, proj: encoder::Projector) -> Result<Qwen3Asr, String> {
        if !model.is_mrope() || model.image_input_dim() != model.cfg.n_embd {
            return Err("this is not the text model of Qwen3-ASR".into());
        }
        if proj.hp.out != model.cfg.n_embd {
            return Err(format!("the audio projector gives vectors of {} values and the text model takes {}: the two files are not of the same model", proj.hp.out, model.cfg.n_embd));
        }
        let id = |name: &str| model.tok.token_named(name).ok_or_else(|| format!("the text model has no token {name}: it is not Qwen3-ASR"));
        let marks = Marks { turn: id("<|im_start|>")?, end: id("<|im_end|>")?, audio_start: id("<|audio_start|>")?, audio_end: id("<|audio_end|>")?, pad: id("<|audio_pad|>")?, text: id(text::TAG)? };
        // `generation_config.json` of the reference stops at both
        let stop = [marks.end, id("<|endoftext|>")?];
        Ok(Qwen3Asr { model, proj, marks, stop })
    }

    /// The tokens before the answer, and the place of the first of the `audio` vectors in them.
    fn prompt(&self, audio: usize, opt: &Options) -> (Vec<u32>, usize) {
        let m = &self.marks;
        let plain = |s: &str| self.model.tok.encode_plain(s);
        let context = opt.context.as_deref().filter(|_| !plant(15)).unwrap_or("");
        let mut p = vec![m.turn];
        // the text of a person never becomes a special token: `<asr_text>` typed there would
        p.extend(plain(&format!("system\n{context}")).into_iter().filter(|t| self.model.tok.token_types().get(*t as usize).is_none_or(|ty| !matches!(ty, 3 | 4))));
        p.push(m.end);
        p.extend(plain("\n"));
        p.push(m.turn);
        p.extend(plain("user\n"));
        p.push(m.audio_start);
        let slot = p.len();
        p.resize(slot + audio, m.pad);
        p.extend([m.audio_end, m.end]);
        p.extend(plain("\n"));
        p.push(m.turn);
        match opt.language.as_deref().and_then(text::name_of).filter(|_| !plant(12)) {
            Some(name) => {
                p.extend(plain(&format!("assistant\nlanguage {name}")));
                p.push(m.text);
            }
            None => p.extend(plain("assistant\n")),
        }
        (p, slot)
    }

    /// The prompt through the text model, with the vectors of the audio in the places from `slot` on.
    fn read(&self, s: &mut Session, prompt: &[u32], slot: usize, vectors: &[f32], cancel: &dyn Fn() -> bool) -> Result<(), String> {
        let d = self.proj.hp.out;
        let step = super::prefill_batch();
        for from in (0..prompt.len()).step_by(step) {
            if cancel() {
                return Err(cancelled());
            }
            let to = (from + step).min(prompt.len());
            let own = if plant(11) { 0..0 } else { from.max(slot)..to.min(slot + vectors.len() / d) };
            let embds: Vec<(usize, &[f32])> = own.map(|i| (i - from, &vectors[(i - slot) * d..][..d])).collect();
            self.model.forward_batch_embd(s, &prompt[from..to], &embds, from, to == prompt.len());
        }
        Ok(())
    }

    /// What the model writes for one piece of audio, up to its end or the longest answer.
    fn write(&self, samples: &[f32], opt: &Options, rng: &mut Mt19937, cancel: &dyn Fn() -> bool) -> Result<String, String> {
        let mut padded = Vec::new();
        let x = if samples.len() < mel::MIN_SAMPLES && !plant(18) {
            padded.extend_from_slice(samples);
            padded.resize(mel::MIN_SAMPLES, 0.0);
            &padded[..]
        } else {
            samples
        };
        let vectors = self.proj.encode(&mel::log_mel(x, self.proj.hp.n_mel)?, cancel)?;
        let (prompt, slot) = self.prompt(vectors.len() / self.proj.hp.out, opt);
        let room = self.model.cfg.n_ctx_train.saturating_sub(prompt.len());
        if room == 0 {
            return Err("the audio is longer than the context of the model".into());
        }
        let max_new = (100 + 16 * x.len().div_ceil(RATE)).min(MAX_NEW).min(room);
        let mut s = self.model.new_session(prompt.len() + max_new);
        self.read(&mut s, &prompt, slot, &vectors, cancel)?;
        let mut bytes = Vec::new();
        for i in 0..max_new {
            if cancel() {
                return Err(cancelled());
            }
            let next = pick(&mut s.logits, opt.temperature, rng);
            if self.stop.contains(&next) {
                break;
            }
            // a control token has no text; `<asr_text>` is not one
            if self.model.tok.token_types().get(next as usize) != Some(&3) {
                bytes.extend(self.model.tok.token_bytes(next));
            }
            if i + 1 < max_new {
                self.model.forward_batch(&mut s, &[next], prompt.len() + i, true);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Transcribes a clip of 16 kHz mono samples. `cancel` is looked at between blocks and tokens.
    pub fn transcribe(&self, samples: &[f32], opt: &Options, cancel: &dyn Fn() -> bool) -> Result<Transcript, String> {
        if let Some(l) = opt.language.as_deref().filter(|l| !is_language(l)) {
            return Err(language_error(l));
        }
        if samples.len() > MAX_SAMPLES {
            let min = (crate::audio::MAX_SECONDS / 60).to_string();
            return Err(coded("err_audio_long", &[&min], format!("The audio is too long (limit of {min} minutes).")));
        }
        if samples.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
            return Err("the audio has invalid sample values".into());
        }
        if samples.is_empty() {
            return Ok(Transcript { text: String::new(), language: opt.language.clone(), segments: Vec::new() });
        }
        let mut rng = Mt19937::new(0);
        let mut language = opt.language.clone();
        let mut segments = Vec::new();
        for (from, to) in mel::split(samples, if opt.times { TIMED_PIECE } else { MAX_SAMPLES }) {
            let (heard, text) = text::parse(&self.write(&samples[from..to], opt, &mut rng, cancel)?, opt.language.is_some());
            if text.is_empty() {
                continue;
            }
            language = language.or(heard.map(String::from));
            let from = if plant(16) { 0 } else { from };
            segments.push(Segment { start_s: from as f32 / RATE as f32, end_s: to as f32 / RATE as f32, text, ..Default::default() });
        }
        let all: String = segments.iter().map(|s| s.text.as_str()).collect();
        let sep = if no_space(language.as_deref(), &all) || plant(20) { "" } else { " " };
        let text = segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(sep);
        Ok(Transcript { text, language, segments })
    }
}
