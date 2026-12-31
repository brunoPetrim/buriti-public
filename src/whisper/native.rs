//! The built-in Whisper engine as the `Whisper` front sees it (ROADMAP item 34): which engine serves a request, the trait that
//! stands for a loaded model (so the tests need none), the conversion of its answer, and the pieces of cancellation.
//!
//! The model itself, its window loop and its decoding rules are in `native::whisper`. Nothing here starts a process or opens a
//! port: with the built-in engine no whisper-server is downloaded, started or contacted.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use crate::{
    errcode::coded,
    native::whisper::{decode::DecodeOptions, plant_glue, tokens::plant26, NativeWhisper, Transcript as NativeTranscript, MAX_WINDOW_TOKENS},
};

use super::{strip_blank, Job, Transcript};

/// The values of the `whisper_engine` setting.
pub const MODES: [&str; 3] = ["auto", "native", "server"];

/// The setting as stored: lower case, one of `MODES`, anything else is `auto`.
pub fn clean_mode(raw: &str) -> String {
    let m = raw.trim().to_ascii_lowercase();
    if MODES.contains(&m.as_str()) {
        m
    } else {
        "auto".to_string()
    }
}

/// What a loaded model can do for the front: transcribe a clip of 16 kHz mono samples. `cancel` turns true when the request
/// is gone; the model looks at it between windows and inside the decoder.
pub trait SpeechBackend: Send + Sync {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String>;

    /// `transcribe` with what only Cohere Transcribe takes (`cohere.rs`); another model has no such choice.
    fn transcribe_styled(&self, samples: &[f32], opt: &DecodeOptions, _style: super::cohere::Style, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        self.transcribe(samples, opt, cancel)
    }
}

impl SpeechBackend for NativeWhisper {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        NativeWhisper::transcribe(self, samples, opt, cancel)
    }
}

/// Opens the model file of a Whisper model, or the folder of Cohere Transcribe or Qwen3-ASR; the real one reads the files of each, the
/// tests give a fake.
pub type Loader = Arc<dyn Fn(&Path) -> Result<Arc<dyn SpeechBackend>, String> + Send + Sync>;

pub fn real_loader() -> Loader {
    Arc::new(|p: &Path| {
        if p.join(crate::native::tinyasr::FILE).is_file() {
            return crate::native::tinyasr::TinyAsr::load(p).map(|m| Arc::new(m) as Arc<dyn SpeechBackend>);
        }
        if p.join(crate::native::qwen3_asr::DECODER).is_file() {
            return crate::native::qwen3_asr::Qwen3Asr::load(p).map(|m| Arc::new(m) as Arc<dyn SpeechBackend>);
        }
        if p.is_dir() {
            return crate::native::cohere_asr::CohereAsr::load(p).map(|m| Arc::new(m) as Arc<dyn SpeechBackend>);
        }
        NativeWhisper::load(p).map(|w| Arc::new(w) as Arc<dyn SpeechBackend>)
    })
}

/// Which engine answers one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pick {
    Native,
    Server,
}

/// The choice, from the setting and two facts: the model file loaded in the built-in engine (`native_ok`), a whisper-server is
/// installed or running (`server_ready`).
/// `server` and `native` are what they say. `auto` = the built-in engine when the model file loads; the server only as the
/// fallback when the user already has it. With neither, `Native` (its own error says why).
pub fn choose_engine(mode: &str, native_ok: bool, server_ready: bool) -> Pick {
    match mode {
        "server" => Pick::Server,
        "native" => Pick::Native,
        _ => {
            if plant_glue(29) && server_ready {
                Pick::Server
            } else if native_ok {
                Pick::Native
            } else if server_ready {
                Pick::Server
            } else {
                Pick::Native
            }
        }
    }
}

/// The decoding options of a job. Timestamps are always on: the window loop needs the last timestamp to know where to continue
/// (the server is told `no_timestamps=false` for the same reason).
pub fn options_for(job: &Job) -> DecodeOptions {
    DecodeOptions {
        language: job.language.clone(),
        translate: job.translate && !plant26(16),
        timestamps: true,
        temperature: job.temperature,
        prompt: job.prompt.clone().filter(|_| !plant26(15)),
        max_tokens: MAX_WINDOW_TOKENS,
        word_timestamps: job.words,
        beam_size: if plant26(17) { 0 } else { job.beam_size },
    }
}

fn centi(t: f32) -> f64 {
    (f64::from(t) * 100.0).round() / 100.0
}

/// The answer in the shape the route already knows: silence tags removed, empty segments dropped, times to 10 ms.
/// Word times (when the decoder gave them) are those of the segments kept.
pub fn to_transcript(nt: NativeTranscript) -> Transcript {
    let mut segments = Vec::with_capacity(nt.segments.len());
    let mut words = Vec::new();
    for s in nt.segments {
        let text = if plant_glue(27) { s.text.trim().to_string() } else { strip_blank(&s.text) };
        if !text.is_empty() {
            segments.push((centi(s.start_s), centi(s.end_s), text));
            for w in s.words.iter().filter(|_| !plant26(18)) {
                let t = strip_blank(&w.text);
                if !t.is_empty() {
                    words.push((centi(w.start_s), centi(w.end_s), t));
                }
            }
        }
    }
    let text = segments.iter().map(|s| s.2.as_str()).collect::<Vec<_>>().join(" ");
    Transcript { text, language: nt.language, segments, words, note: None }
}

/// Sets the flag when it is dropped: a request whose client went away is dropped by the server, and the worker thread stops.
pub struct CancelOnDrop(pub Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !plant_glue(28) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

pub fn load_error(why: &str) -> String {
    coded("err_whisper_native_load", &[why], format!("The built-in Whisper engine could not load the model file: {why}. Download the model again in Settings."))
}

pub fn failed_error(why: &str) -> String {
    coded("err_whisper_native", &[why], format!("The built-in Whisper engine failed: {why}"))
}
