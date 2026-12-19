//! Whisper speech-to-text in the own Rust engine (ROADMAP item 34), part 3: the glue.
//!
//! The pieces (each in its own file, written against the contract in `docs/specs/Whisper-in-Rust.md`):
//! - `reader`: the whisper.cpp ggml `.bin` container and its quantised matrices;
//! - `encoder`: the audio encoder (80 or 128 mel bands, 30 s window, 1500 x d output);
//! - `decoder`: the text decoder with cross-attention and the KV cache;
//! - `decode` and `tokens`: the decoding rules (timestamps, suppression, fallback, language detection) and the vocabulary;
//! - this file: `NativeWhisper` (load a model, transcribe a whole clip) and the window loop (`drive`): the whole-clip log-mel
//!   (the `max - 8` floor is taken over the whole clip, never per window), 30 s windows at an arbitrary 10 ms offset
//!   (`seek`), the language detected once on the first window, the previous window's text as the prompt of the next
//!   (history conditioning), the window advanced to the end of its last segment, and the segments joined in one `Transcript`.
//!
//! What is NOT covered here: word timestamps (the product refuses them for this engine), beam search, the `translate` task
//! through the route (the route does not offer it), the whisper.cpp single-timestamp-ending rule (the contract returns
//! segments, not the decoder's `seek_delta`: the window advances to the end of the last segment, or by a full window when the
//! window gave no timestamped segment). Nothing here was run against whisper.cpp yet (`tools/compare-whisper.ps1`).
#![allow(dead_code, unused_imports)]

pub mod decode;
pub mod decoder;
pub mod encoder;
pub mod reader;
pub mod tokens;

#[cfg(test)]
mod glue_tests;

use std::path::Path;

use decode::{decode_window, detect_language, DecodeOptions, Segment};
use decoder::WhisperDecoder;
use encoder::WhisperEncoder;
use reader::WhisperBin;

use super::audio::mel::{log_mel, MelBug, CHUNK_FRAMES, HOP};

/// Mel frames of one encoder window (30 s).
pub const WINDOW: usize = CHUNK_FRAMES;
/// A window shorter than this (10 frames = 100 ms) is not decoded; the loop stops.
pub const DELTA_MIN: usize = 10;
/// The longest clip accepted (the product's own cap, `audio::MAX_SECONDS`: 5 minutes).
pub const MAX_SAMPLES: usize = crate::audio::MAX_SAMPLES;
/// Samples of the 30 s of zero padding after the clip (whisper.cpp and OpenAI both pad the clip with 30 s).
const PAD_SAMPLES: usize = 30 * 16_000;
/// The previous window's text is the prompt of the next one only when more than this many frames (5 s) are left.
const HISTORY_TAIL_FRAMES: usize = 500;
/// The decoder is asked for at most this many tokens per window (`n_text_ctx / 2 - 4` of whisper.cpp for a 448 context).
pub const MAX_WINDOW_TOKENS: usize = 220;

/// Planted defects of the glue (tests only; always false in the program). `BURITI_PLANT_A25_WHISPER`, range 20 to 29:
/// 20 = segment times are not shifted by the window offset, 21 = the language is detected on every window,
/// 22 = the frames after the clip are zeros instead of the silence padding, 23 = the window ignores `seek`,
/// 24 = the window always advances by 30 s, 25 = no history prompt, 26 = cancel is not looked at between windows,
/// 27 = silence tags are not removed from the text, 28 = a dropped request does not cancel the work,
/// 29 = `auto` prefers the whisper-server when it is installed.
#[cfg(test)]
pub(crate) fn plant_glue(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A25_WHISPER").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant_glue(_n: u32) -> bool {
    false
}

/// What a transcription of a whole clip gives.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// the segments' text joined and trimmed
    pub text: String,
    /// the two-letter code that was given or detected on the first window
    pub language: Option<String>,
    /// segments with their time in seconds from the START OF THE CLIP
    pub segments: Vec<Segment>,
}

/// The cancelled error (a client that went away, or a stop of the engine).
pub fn cancelled() -> String {
    crate::errcode::coded("err_whisper_cancelled", &[], "The transcription was cancelled.")
}

/// Frames of the clip that count (`n_len_org` of whisper.cpp): `1 + (n + 200 - 400) / 160`. The loop stops when fewer than
/// `DELTA_MIN` of them are left.
pub fn clip_frames(n_samples: usize) -> usize {
    (n_samples + 200).saturating_sub(400) / HOP + 1
}

/// Frames of the padded signal (`n_len` of whisper.cpp): the clip (at least 201 samples) plus 30 s, framed with a hop of 160.
/// Window positions at or after this are zero, not silence.
pub fn padded_frames(n_samples: usize) -> usize {
    (n_samples.max(201) + PAD_SAMPLES) / HOP
}

/// The log-mel of a whole clip as ONE array (band-major), sliceable at any 10 ms offset.
pub struct WholeMel {
    pub n_mel: usize,
    /// frames stored per band (a multiple of 3000)
    pub n_frames: usize,
    /// `n_mel x n_frames`: value of band `m` at frame `t` in `m * n_frames + t`
    data: Vec<f32>,
    /// frames of the clip itself (`clip_frames`)
    pub n_org: usize,
    /// frames of the padded signal (`padded_frames`)
    n_len: usize,
    /// the value of a silent frame after the `max - 8` floor and the `(v + 4) / 4` scaling
    silence: f32,
}

/// Builds the whole-clip mel from the validated mel code (`audio::mel`, which already applies the whole-clip floor).
pub fn whole_mel(samples: &[f32], n_mel: usize, bug: MelBug) -> Result<WholeMel, String> {
    let mel = log_mel(samples, n_mel, bug)?;
    let n_frames = mel.chunks.len() * CHUNK_FRAMES;
    let mut data = vec![0f32; n_mel * n_frames];
    for (c, chunk) in mel.chunks.iter().enumerate() {
        for m in 0..n_mel {
            data[m * n_frames + c * CHUNK_FRAMES..m * n_frames + (c + 1) * CHUNK_FRAMES].copy_from_slice(&chunk[m * CHUNK_FRAMES..(m + 1) * CHUNK_FRAMES]);
        }
    }
    // a silent frame is log10(1e-10) = -10 before the floor: after it, `max(-10, gmax - 8)`, and `(v + 4) / 4`; the largest stored
    // value is `(gmax + 4) / 4`, so the floor is two units below it (8 / 4)
    let top = data.iter().copied().fold(f32::MIN, f32::max);
    let silence = (top - 2.0).max(-1.5);
    let n = samples.len();
    Ok(WholeMel { n_mel, n_frames, data, n_org: clip_frames(n), n_len: padded_frames(n), silence })
}

impl WholeMel {
    /// The `n_mel x 3000` window that starts at frame `seek`: real frames, then the silence of the padding up to the end of
    /// the padded signal, then zeros (the `memset 0` of whisper.cpp).
    pub fn window(&self, seek: usize) -> Vec<f32> {
        let seek = if plant_glue(23) { 0 } else { seek };
        let real_end = self.n_frames.min(self.n_len);
        let pad_end = self.n_len;
        let mut out = vec![0f32; self.n_mel * WINDOW];
        for m in 0..self.n_mel {
            let row = &mut out[m * WINDOW..(m + 1) * WINDOW];
            for (t, v) in row.iter_mut().enumerate() {
                let f = seek + t;
                *v = if f < real_end {
                    self.data[m * self.n_frames + f]
                } else if f < pad_end && !plant_glue(22) {
                    self.silence
                } else {
                    0.0
                };
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn raw(&self, m: usize, t: usize) -> f32 {
        self.data[m * self.n_frames + t]
    }
    #[cfg(test)]
    pub(crate) fn silence_value(&self) -> f32 {
        self.silence
    }
}

/// How far the next window starts: the end of the last segment of this one (the model stopped there), at least 100 ms, at
/// most a whole window; a window with no segment (silence) or decoded without timestamps advances by a whole window.
pub fn advance_frames(last_segment_end_s: Option<f32>, timestamps: bool) -> usize {
    if plant_glue(24) || !timestamps {
        return WINDOW;
    }
    match last_segment_end_s {
        Some(e) if e.is_finite() && e > 0.0 => ((e * 100.0).round() as usize).clamp(DELTA_MIN, WINDOW),
        _ => WINDOW,
    }
}

/// The three things the window loop needs from a model; `NativeWhisper` is the real one, the tests use a fake.
pub(crate) trait WindowEngine {
    /// the encoder output (`n_audio_ctx x n_audio_state`) of one `n_mel x 3000` window
    fn encode(&self, mel_window: &[f32]) -> Vec<f32>;
    /// the language code with the largest probability, from the encoder output of the first window
    fn detect(&self, enc_out: &[f32]) -> String;
    /// the segments of one window; times in seconds from the start of THE WINDOW
    fn decode(&self, enc_out: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<Vec<Segment>, String>;
}

/// The window loop over a whole clip.
pub(crate) fn drive(eng: &dyn WindowEngine, mel: &WholeMel, opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<Transcript, String> {
    let mut language = opt.language.clone().filter(|l| !l.is_empty() && l != "auto");
    let mut seek = 0usize;
    let mut segments: Vec<Segment> = Vec::new();
    let mut prev_text = String::new();
    while mel.n_org.saturating_sub(seek) >= DELTA_MIN {
        if !plant_glue(26) && cancel() {
            return Err(cancelled());
        }
        let window = mel.window(seek);
        let enc = eng.encode(&window);
        if language.is_none() || plant_glue(21) {
            language = Some(eng.detect(&enc));
        }
        // the history of the previous window is the prompt of this one while the temperature is low and more than 5 s remain
        let history = !prev_text.is_empty() && opt.temperature < 0.5 && seek + HISTORY_TAIL_FRAMES < mel.n_org && !plant_glue(25);
        let prompt = if history {
            Some(prev_text.clone())
        } else if seek == 0 {
            opt.prompt.clone()
        } else {
            None
        };
        let o = DecodeOptions { language: language.clone(), translate: opt.translate, timestamps: opt.timestamps, temperature: opt.temperature, prompt, max_tokens: opt.max_tokens };
        let window_segments = eng.decode(&enc, &o, cancel)?;
        let offset = seek as f32 / 100.0;
        let mut last_end: Option<f32> = None;
        let mut text = String::new();
        for mut s in window_segments {
            last_end = Some(last_end.map_or(s.end_s, |e| e.max(s.end_s)));
            if !plant_glue(20) {
                s.start_s += offset;
                s.end_s += offset;
            }
            text.push_str(&s.text);
            segments.push(s);
        }
        prev_text = text.trim().to_string();
        seek += advance_frames(last_end, opt.timestamps);
    }
    let text = segments.iter().map(|s| s.text.as_str()).collect::<String>().trim().to_string();
    Ok(Transcript { text, language, segments })
}

/// A loaded Whisper model: the container, the encoder and the decoder. Read-only after `load`; one transcription at a time is
/// the caller's business (`whisper::Whisper` serialises them).
pub struct NativeWhisper {
    bin: WhisperBin,
    enc: WhisperEncoder,
    dec: WhisperDecoder,
}

impl NativeWhisper {
    /// Opens a whisper.cpp `.bin` file. A malformed file is an error, never a panic.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bin = WhisperBin::open(path)?;
        let enc = WhisperEncoder::new(&bin)?;
        let dec = WhisperDecoder::new(&bin)?;
        Ok(Self { bin, enc, dec })
    }

    /// The model's hyperparameters (the mel bands, the vocabulary size) for diagnostics.
    pub fn hparams(&self) -> &reader::Hparams {
        &self.bin.hp
    }

    /// Transcribes a whole clip (16 kHz mono, -1..1). `cancel` is looked at between windows and passed to the decoder.
    pub fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<Transcript, String> {
        if samples.is_empty() {
            return Err("the audio is empty".into());
        }
        if samples.len() > MAX_SAMPLES {
            let min = (crate::audio::MAX_SECONDS / 60).to_string();
            return Err(crate::errcode::coded("err_audio_long", &[&min], format!("The audio is too long (limit of {min} minutes).")));
        }
        let mel = whole_mel(samples, self.bin.hp.n_mels, MelBug::None)?;
        drive(self, &mel, opt, cancel)
    }

    /// Encoder, then decoder prompt and single steps, timed (the micro-benchmark of the lead; prints nothing itself).
    pub fn bench_window(&self, mel_window: &[f32], steps: usize) -> (std::time::Duration, std::time::Duration) {
        let t = std::time::Instant::now();
        let enc = self.enc.encode(mel_window);
        let enc_time = t.elapsed();
        let t = std::time::Instant::now();
        let mut session = self.dec.new_session(&enc);
        let vocab = self.bin.hp.n_vocab as u32;
        let first = [50258u32.min(vocab - 1), 50259u32.min(vocab - 1), 50359u32.min(vocab - 1)];
        let mut logits = session.step(&first);
        for _ in 0..steps {
            let best = logits.iter().enumerate().fold((0usize, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as u32;
            logits = session.step(&[best]);
        }
        (enc_time, t.elapsed())
    }
}

impl WindowEngine for NativeWhisper {
    fn encode(&self, mel_window: &[f32]) -> Vec<f32> {
        self.enc.encode(mel_window)
    }
    fn detect(&self, enc_out: &[f32]) -> String {
        detect_language(&self.dec, enc_out, &self.bin).0
    }
    fn decode(&self, enc_out: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<Vec<Segment>, String> {
        decode_window(&self.dec, &self.bin, enc_out, opt, cancel)
    }
}
