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
    native::whisper::{decode::DecodeOptions, plant_glue, NativeWhisper, Transcript as NativeTranscript, MAX_WINDOW_TOKENS},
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
}

impl SpeechBackend for NativeWhisper {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        NativeWhisper::transcribe(self, samples, opt, cancel)
    }
}

/// Opens the model file of a Whisper model; the real one reads the ggml `.bin`, the tests give a fake.
pub type Loader = Arc<dyn Fn(&Path) -> Result<Arc<dyn SpeechBackend>, String> + Send + Sync>;

pub fn real_loader() -> Loader {
    Arc::new(|p: &Path| NativeWhisper::load(p).map(|w| Arc::new(w) as Arc<dyn SpeechBackend>))
}

/// Which engine answers one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pick {
    Native,
    Server,
}

/// The choice, from the setting and three facts: the model file loaded in the built-in engine (`native_ok`), a whisper-server is
/// installed or running (`server_ready`), the request wants word times (`words`, which only the server gives).
/// `server` and `native` are what they say. `auto` = the built-in engine when the model file loads; the server only as the
/// fallback when the user already has it, and for word times when the user has it. With neither, `Native` (its own error says why).
pub fn choose_engine(mode: &str, native_ok: bool, server_ready: bool, words: bool) -> Pick {
    match mode {
        "server" => Pick::Server,
        "native" => Pick::Native,
        _ => {
            if plant_glue(29) && server_ready {
                Pick::Server
            } else if words && server_ready {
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
    DecodeOptions { language: job.language.clone(), translate: false, timestamps: true, temperature: job.temperature, prompt: None, max_tokens: MAX_WINDOW_TOKENS }
}

fn centi(t: f32) -> f64 {
    (f64::from(t) * 100.0).round() / 100.0
}

/// The answer in the shape the route already knows: silence tags removed, empty segments dropped, times to 10 ms.
/// No word times (`words` stays empty).
pub fn to_transcript(nt: NativeTranscript) -> Transcript {
    let mut segments = Vec::with_capacity(nt.segments.len());
    for s in nt.segments {
        let text = if plant_glue(27) { s.text.trim().to_string() } else { strip_blank(&s.text) };
        if !text.is_empty() {
            segments.push((centi(s.start_s), centi(s.end_s), text));
        }
    }
    let text = segments.iter().map(|s| s.2.as_str()).collect::<Vec<_>>().join(" ");
    Transcript { text, language: nt.language, segments, words: vec![] }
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

pub fn words_error() -> String {
    coded("err_whisper_native_words", &[], "Word timestamps are not available with the built-in Whisper engine yet. Ask for segment timestamps, or choose the whisper.cpp server engine in Settings.")
}

pub fn load_error(why: &str) -> String {
    coded("err_whisper_native_load", &[why], format!("The built-in Whisper engine could not load the model file: {why}. Download the model again in Settings."))
}

pub fn failed_error(why: &str) -> String {
    coded("err_whisper_native", &[why], format!("The built-in Whisper engine failed: {why}"))
}
