//! Whisper speech-to-text in the own Rust engine (ROADMAP item 34), part 3: the glue.
//!
//! The pieces (each in its own file, written against the contract in `docs/specs/Whisper-in-Rust.md`):
//! - `reader`: the whisper.cpp ggml `.bin` container and its quantised matrices;
//! - `encoder`: the audio encoder (80 or 128 mel bands, 30 s window, 1500 x d output);
//! - `decoder`: the text decoder with cross-attention and the KV cache;
//! - `decode` and `tokens`: the decoding rules (timestamps, suppression, fallback, language detection) and the vocabulary;
//! - this file: `NativeWhisper` (load a model, transcribe a whole clip) and the window loop (`drive`): the whole-clip log-mel
//!   (the `max - 8` floor is taken over the whole clip, never per window), 30 s windows at an arbitrary 10 ms offset
//!   (`seek`), the language detected once on the first window, a rolling history of token ids (timestamps included)
//!   as the prompt of the next window (history conditioning, whisper.cpp's `prompt_past1`), the window advanced to the end of its last segment, and the segments joined in one `Transcript`.
//!
//! The decoder says how far the next window starts (`decode.rs`, whisper.cpp's rules); the mel filters are the ones
//! stored in the model file. Word times (`align.rs`) and beam search (`beam.rs`) are optional.
//! Nothing here was run against whisper.cpp yet (`tools/compare-whisper.ps1`).
#![allow(dead_code, unused_imports)]

pub mod align;
pub mod beam;
pub mod decode;
pub mod decoder;
pub mod encoder;
pub mod reader;
pub mod rng;
pub mod tokens;

#[cfg(test)]
mod glue_tests;

use std::path::Path;

use decode::{decode_window_ex, detect_language, DecodeOptions, Segment, WindowParams};
use decoder::WhisperDecoder;
use encoder::WhisperEncoder;
use reader::WhisperBin;
use rng::Samplers;

#[cfg(test)]
use super::audio::mel::log_mel;
use super::audio::mel::{log_mel_with, MelBug, CHUNK_FRAMES, HOP};
use tokens::{encode_prompt, plant26, plant27, plant28, Specials};

/// Mel frames of one encoder window (30 s).
pub const WINDOW: usize = CHUNK_FRAMES;
/// The loop stops when this many frames (10 = 100 ms) or fewer are left (whisper.cpp: `seek + 10 >= seek_end`).
pub const DELTA_MIN: usize = 10;
/// The longest clip accepted (the product's own cap, `audio::MAX_SECONDS`: 5 minutes).
pub const MAX_SAMPLES: usize = crate::audio::MAX_SAMPLES;
/// Samples of the 30 s of zero padding after the clip (whisper.cpp and OpenAI both pad the clip with 30 s).
const PAD_SAMPLES: usize = 30 * 16_000;
/// The history is cleared before a window (other than the first) that has at most this many frames (5 s) left.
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

/// Frames of the clip that count (`n_len_org` of whisper.cpp): `1 + (n + 200 - 400) / 160`. The loop stops when
/// `DELTA_MIN` of them or fewer are left.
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
    /// length of the clip in 10 ms units, rounded down (whisper.cpp `audio_len`): no segment ends after it
    audio_len: usize,
    /// the value of a silent frame after the `max - 8` floor and the `(v + 4) / 4` scaling
    silence: f32,
}

/// Builds the whole-clip mel from the validated mel code (`audio::mel`, which already applies the whole-clip floor).
pub fn whole_mel(samples: &[f32], n_mel: usize, bug: MelBug) -> Result<WholeMel, String> {
    whole_mel_filters(samples, n_mel, None, bug)
}

/// The mel of a clip with the filter bank stored in the model file (what whisper.cpp uses).
pub(crate) fn model_mel(bin: &WhisperBin, samples: &[f32]) -> Result<WholeMel, String> {
    let file = (!plant26(13)).then_some(&bin.mel_filters[..]);
    whole_mel_filters(samples, bin.hp.n_mels, file, MelBug::None)
}

pub(crate) fn whole_mel_filters(samples: &[f32], n_mel: usize, filters: Option<&[f32]>, bug: MelBug) -> Result<WholeMel, String> {
    let mel = log_mel_with(samples, n_mel, filters, bug)?;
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
    Ok(WholeMel { n_mel, n_frames, data, n_org: clip_frames(n), n_len: padded_frames(n), audio_len: n / HOP, silence })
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

/// The three things the window loop needs from a model; `NativeWhisper` is the real one, the tests use a fake.
pub(crate) trait WindowEngine {
    /// called once before the first window of a clip
    fn start_clip(&self) {}
    /// the encoder output (`n_audio_ctx x n_audio_state`) of one `n_mel x 3000` window
    fn encode(&self, mel_window: &[f32]) -> Vec<f32>;
    /// the language code with the largest probability, from the encoder output of the first window
    fn detect(&self, enc_out: &[f32]) -> String;
    /// the token ids of the user's initial prompt
    fn tokenize(&self, text: &str) -> Vec<u32>;
    /// one window; `past` is the history of token ids, `audio_frames` the audio left in the clip from the start of the window
    fn decode(&self, enc_out: &[f32], opt: &DecodeOptions, past: &[u32], audio_frames: usize, cancel: &dyn Fn() -> bool) -> Result<WindowOutput, String>;
}

/// What the window loop takes from the decoding of one window.
pub(crate) struct WindowOutput {
    /// times in seconds from the start of THE WINDOW
    pub segments: Vec<Segment>,
    /// how many 10 ms frames later the next window starts
    pub advance: usize,
    /// the history for the next window
    pub history: Vec<u32>,
}

/// The window loop over a whole clip.
pub(crate) fn drive(eng: &dyn WindowEngine, mel: &WholeMel, opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<Transcript, String> {
    let mut language = opt.language.clone().filter(|l| !l.is_empty() && l != "auto");
    eng.start_clip();
    let mut seek = 0usize;
    let mut segments: Vec<Segment> = Vec::new();
    // whisper.cpp's `prompt_past1`: it starts as the user's prompt
    let mut history: Vec<u32> = match opt.prompt.as_deref() {
        Some(p) if !p.trim().is_empty() => eng.tokenize(p),
        _ => Vec::new(),
    };
    while mel.n_org.saturating_sub(seek) > DELTA_MIN || (plant27(13) && mel.n_org.saturating_sub(seek) == DELTA_MIN) {
        if !plant_glue(26) && cancel() {
            return Err(cancelled());
        }
        let window = mel.window(seek);
        let enc = eng.encode(&window);
        if language.is_none() || plant_glue(21) {
            language = Some(eng.detect(&enc));
        }
        // with 5 s or less left the history confuses the decoder: dropped (not before the first window)
        if (seek > 0 || plant27(6)) && seek + HISTORY_TAIL_FRAMES >= mel.n_org && !plant27(5) {
            history.clear();
        }
        let o = DecodeOptions {
            language: language.clone(),
            translate: opt.translate,
            timestamps: opt.timestamps,
            temperature: opt.temperature,
            prompt: None,
            max_tokens: opt.max_tokens,
            word_timestamps: opt.word_timestamps,
            beam_size: opt.beam_size,
        };
        let audio_frames = if plant27(9) { (mel.n_org - seek).min(WINDOW) } else { mel.n_org - seek };
        let past: &[u32] = if plant_glue(25) { &[] } else { &history };
        let WindowOutput { segments: window_segments, advance, history: next_history } = eng.decode(&enc, &o, past, audio_frames, cancel)?;
        history = next_history;
        let offset = seek as f32 / 100.0;
        let clip_end = mel.audio_len as f32 / 100.0;
        let mut last_end: Option<f32> = None;
        for mut s in window_segments {
            last_end = Some(last_end.map_or(s.end_s, |e| e.max(s.end_s)));
            if !plant_glue(20) {
                s.start_s += offset;
                s.end_s += offset;
                if !plant28(1) {
                    s.end_s = s.end_s.min(clip_end);
                }
                for w in s.words.iter_mut() {
                    w.start_s += offset;
                    w.end_s += offset;
                }
            }
            segments.push(s);
        }
        seek += if plant_glue(24) {
            WINDOW
        } else if plant26(12) {
            last_end.map_or(WINDOW, |e| ((e * 100.0).round() as usize).clamp(DELTA_MIN, WINDOW))
        } else {
            advance.clamp(DELTA_MIN, WINDOW)
        };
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
    /// the generators of the clip being transcribed
    samplers: std::sync::Mutex<Samplers>,
}

impl NativeWhisper {
    /// Opens a whisper.cpp `.bin` file. A malformed file is an error, never a panic.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bin = WhisperBin::open(path)?;
        let enc = WhisperEncoder::new(&bin)?;
        let dec = WhisperDecoder::new(&bin)?;
        Ok(Self { bin, enc, dec, samplers: Default::default() })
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
        let mel = model_mel(&self.bin, samples)?;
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
    fn start_clip(&self) {
        *self.samplers.lock().unwrap_or_else(|e| e.into_inner()) = Samplers::default();
    }
    fn encode(&self, mel_window: &[f32]) -> Vec<f32> {
        self.enc.encode(mel_window)
    }
    fn detect(&self, enc_out: &[f32]) -> String {
        detect_language(&self.dec, enc_out, &self.bin).0
    }
    fn tokenize(&self, text: &str) -> Vec<u32> {
        Specials::new(self.bin.hp.n_vocab).map(|sp| encode_prompt(&self.bin.vocab, &sp, text)).unwrap_or_default()
    }
    fn decode(&self, enc_out: &[f32], opt: &DecodeOptions, past: &[u32], audio_frames: usize, cancel: &dyn Fn() -> bool) -> Result<WindowOutput, String> {
        let samplers = self.samplers.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let wp = WindowParams { audio_frames, past: past.to_vec(), samplers };
        let r = decode_window_ex(&self.dec, &self.bin, enc_out, opt, &wp, cancel)?;
        Ok(WindowOutput { segments: r.segments, advance: r.advance_frames, history: r.history })
    }
}
