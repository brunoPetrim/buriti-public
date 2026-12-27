//! Voice activity detection before the built-in Whisper (ROADMAP item 93, first half; draft A63-VAD-1).
//!
//! With the setting `whisper_vad` (off by default) or the form field `vad_filter`, the clip is looked at first: long stretches without
//! speech are cut out, Whisper hears only the rest, and every time of the answer is moved back to the clock of the original clip. A clip
//! with no speech at all is answered with an empty text and a note, without running Whisper.
//!
//! Two detectors, one set of rules:
//! - `silero`: the Silero VAD network (MIT) from the ggml file published for whisper.cpp, downloaded in Settings with its SHA-256;
//! - `energy`: no model at all (levels against the clip's own noise floor, plus periodicity); used when the file is not installed or
//!   cannot be read. It is made to keep: whatever is not clearly background stays.
//!
//! The rules prefer to keep: only a silence of seconds is cut, a margin is left on both sides of the speech, and when little would be
//! saved the clip is passed on untouched.

pub mod energy;
pub mod silero;

#[cfg(test)]
mod silero_tests;
#[cfg(test)]
mod tests;

use std::path::Path;

use crate::{
    native::whisper::{cancelled, Transcript},
    whisper::models::WhisperModel,
};

/// Samples (16 kHz) of one decision: 32 ms, the window of the Silero network; the energy detector uses the same.
pub const FRAME: usize = 512;
const RATE: usize = 16_000;
/// With less than this to cut (1 s) the clip goes to Whisper untouched.
const MIN_CUT: usize = RATE;

/// What the answer says when no speech was found.
pub const NO_SPEECH_NOTE: &str = "No speech was found in this audio, so nothing was transcribed (voice activity detection is on).";

/// The Silero file: not in `models::MODELS` (it is not a Whisper model), but downloaded, checked and stored the same way.
/// Size and SHA-256 are those of the Hugging Face tree listing (LFS oid) of `ggml-org/whisper-vad` on 2026-12-26; licence: MIT.
pub static MODEL: WhisperModel = WhisperModel {
    id: "vad",
    file: "ggml-silero-v6.2.0.bin",
    url: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
    size: 885_098,
    sha256: "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
};

/// Planted defects (tests only; always false in the program), `BURITI_PLANT_A63_VAD`. Network: 1 = the reflection repeats the last sample,
/// 2 = the 64 samples of context are not carried, 3 = the LSTM state is lost at every window, 4 = input and forget gates swapped,
/// 5 = power instead of magnitude, 6 = the output layer without its ReLU, 7 = bytes after the last tensor are accepted. Rules: 10 = no
/// margin around the speech, 11 = any silent frame ends a piece, 12 = a small saving is cut too, 13 = the end of the clip is lost.
/// Times: 20 = not moved back, 21 = not snapped at a joint, 22 = word times not moved, 23 = a sliver at a joint is kept. Energy: 25 = periodicity is not looked at,
/// 26 = the noise floor is a fixed level. Product: 30 = the filter runs with the option off, 31 = no note, 32 = the form field does not
/// win over the setting, 33 = `vad_filter` with the whisper.cpp server is ignored instead of refused.
#[cfg(test)]
pub(crate) fn plant_vad(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A63_VAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant_vad(_n: u32) -> bool {
    false
}

/// How scores become pieces (all lengths in samples).
#[derive(Debug, Clone, Copy)]
pub struct Params {
    /// a frame at or above this starts speech
    pub on: f32,
    /// speech goes on while frames stay at or above this
    pub off: f32,
    /// shorter speech than this is dropped (0 = never)
    pub min_speech: usize,
    /// only a silence of at least this is cut
    pub min_silence: usize,
    /// what is kept before and after the speech
    pub pad: usize,
}

/// Below the detector's own defaults (0.5 and 0.35) and with a long silence and a wide margin: a cut word costs more than a kept pause.
pub const SILERO_PARAMS: Params = Params { on: 0.4, off: 0.25, min_speech: 2 * FRAME, min_silence: 2 * RATE, pad: 2 * RATE / 5 };
/// The detector without a model is trusted less: a longer silence, a wider margin, nothing dropped for being short.
pub const ENERGY_PARAMS: Params = Params { on: 0.5, off: 0.5, min_speech: 0, min_silence: 3 * RATE, pad: 3 * RATE / 5 };

/// One stretch of the clip that is kept, in samples of the original clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// what goes to Whisper: the speech and its margins
    pub start: usize,
    pub end: usize,
    /// the speech itself
    pub speech_start: usize,
    pub speech_end: usize,
}

/// The pieces of a clip of `n` samples, from one score per `FRAME` samples. In order and never touching.
pub fn pieces_of(scores: &[f32], n: usize, p: &Params) -> Vec<Piece> {
    let quiet = if plant_vad(11) { 1 } else { p.min_silence.div_ceil(FRAME).max(1) };
    let mut runs: Vec<(usize, usize)> = Vec::new(); // frames, end exclusive
    let mut cur: Option<(usize, usize)> = None;
    // first frame of the current stretch at or above `off` (it belongs to the speech that starts in it)
    let mut lead: Option<usize> = None;
    for (i, &s) in scores.iter().enumerate() {
        // a score that is not a number is a doubt: kept
        let s = if s.is_nan() { 1.0 } else { s };
        if s < p.off {
            lead = None;
            if let Some((a, b)) = cur {
                if i + 1 - b >= quiet {
                    runs.push((a, b));
                    cur = None;
                }
            }
            continue;
        }
        let from = *lead.get_or_insert(i);
        if let Some(r) = cur.as_mut() {
            r.1 = i + 1;
        } else if s >= p.on {
            cur = Some((from, i + 1));
        }
    }
    if !plant_vad(13) {
        runs.extend(cur);
    }
    let pad = if plant_vad(10) { 0 } else { p.pad };
    let mut out: Vec<Piece> = Vec::new();
    for (a, b) in runs {
        let (speech_start, speech_end) = (a * FRAME, (b * FRAME).min(n));
        if (b - a) * FRAME < p.min_speech || speech_start >= speech_end {
            continue;
        }
        let piece = Piece { start: speech_start.saturating_sub(pad), end: (speech_end + pad).min(n), speech_start, speech_end };
        match out.last_mut() {
            Some(l) if piece.start <= l.end => {
                l.end = piece.end;
                l.speech_end = piece.speech_end;
            }
            _ => out.push(piece),
        }
    }
    out
}

/// What to do with a clip.
#[derive(Debug, Clone, PartialEq)]
pub enum Plan {
    /// nothing worth cutting
    Whole,
    /// no speech at all
    Silent,
    Cut(TimeMap),
}

pub fn plan(pieces: Vec<Piece>, n: usize) -> Plan {
    if pieces.is_empty() {
        return Plan::Silent;
    }
    let kept: usize = pieces.iter().map(|p| p.end - p.start).sum();
    let cut = n.saturating_sub(kept);
    if cut == 0 || (cut < MIN_CUT && !plant_vad(12)) {
        return Plan::Whole;
    }
    Plan::Cut(TimeMap::new(pieces))
}

/// The pieces laid one after the other, and the way back from their clock to the one of the original clip.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeMap {
    pieces: Vec<Piece>,
    /// where each piece starts in the joined audio (samples)
    offsets: Vec<usize>,
    total: usize,
}

impl TimeMap {
    /// `pieces`: at least one, in order, not overlapping.
    pub fn new(pieces: Vec<Piece>) -> Self {
        let mut total = 0;
        let offsets = pieces
            .iter()
            .map(|p| {
                let at = total;
                total += p.end - p.start;
                at
            })
            .collect();
        TimeMap { pieces, offsets, total }
    }

    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// The audio for Whisper. The margins (background of the recording itself) separate the pieces; nothing is inserted.
    pub fn join(&self, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.total);
        for p in &self.pieces {
            out.extend_from_slice(&samples[p.start..p.end]);
        }
        out
    }

    /// The piece that holds a time of the joined audio (seconds), and the same moment in the original clip (samples).
    fn raw(&self, t: f64) -> (usize, f64) {
        let s = (t * RATE as f64).clamp(0.0, self.total as f64);
        let i = self.offsets.partition_point(|&o| o as f64 <= s).max(1) - 1;
        (i, self.pieces[i].start as f64 + (s - self.offsets[i] as f64))
    }

    /// A stretch of the joined audio (seconds) in the original clip (seconds). Near a joint the times are snapped: something that starts in
    /// the margin after the speech of one piece starts with the next piece, and something that ends in the margin before the speech of a
    /// piece ended with the previous one; without this a subtitle would hang over the silence that was cut.
    /// Stretches in order stay in order. One that covers speech on both sides of a joint also covers the silence between them.
    pub fn range(&self, start: f64, end: f64) -> (f64, f64) {
        let ((i, a), (j, z)) = (self.raw(start), self.raw(end.max(start)));
        let rate = RATE as f64;
        if plant_vad(21) {
            return (a / rate, z / rate);
        }
        // Whisper's times are not exact: a stretch that crosses a joint and has only a sliver (0.2 s) of speech on one side belongs to the other
        // (seen on a real recording: the second sentence began 0.09 s before the end of the first piece, 20 s too early)
        let sliver = if j > i && !plant_vad(23) { 0.2 * rate } else { 0.0 };
        let from = match self.pieces.get(i + 1) {
            Some(next) if a >= self.pieces[i].speech_end as f64 - sliver => next.start as f64,
            _ => a,
        };
        let to = if j > 0 && z <= self.pieces[j].speech_start as f64 + sliver { self.pieces[j - 1].end as f64 } else { z };
        if to >= from {
            return (from / rate, to / rate);
        }
        // it lies in the margins only: it stays in the piece where it starts
        let to = if j > i { self.pieces[i].end as f64 } else { z };
        (a / rate, to.max(a) / rate)
    }

    /// Moves every time of a transcript of the joined audio to the clock of the original clip of `n` samples.
    pub fn remap(&self, t: &mut Transcript, n: usize) {
        if plant_vad(20) {
            return;
        }
        // whisper.cpp's clip length in 10 ms units: no time goes past it
        let clip_end = (n / 160) as f64 / 100.0;
        for s in t.segments.iter_mut() {
            let (a, z) = self.range(f64::from(s.start_s), f64::from(s.end_s));
            let (a, z) = (a.min(clip_end), z.min(clip_end));
            (s.start_s, s.end_s) = (a as f32, z as f32);
            if plant_vad(22) {
                continue;
            }
            for w in s.words.iter_mut() {
                let (b, y) = self.range(f64::from(w.start_s), f64::from(w.end_s));
                // a word stays inside its segment
                (w.start_s, w.end_s) = (b.clamp(a, z) as f32, y.clamp(a, z) as f32);
            }
        }
    }
}

/// Which detector looks at a clip.
pub enum Detector {
    Silero(Box<silero::Vad>),
    Energy,
}

impl Detector {
    /// The network when its file is there and readable, else the detector without a model.
    pub fn open(path: &Path) -> Detector {
        if !path.is_file() {
            return Detector::Energy;
        }
        match silero::Vad::open(path) {
            Ok(v) => Detector::Silero(Box::new(v)),
            Err(e) => {
                eprintln!("[whisper] the voice detection file cannot be used ({e}); using the detector without a model");
                Detector::Energy
            }
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Detector::Silero(_) => "silero",
            Detector::Energy => "energy",
        }
    }

    pub fn params(&self) -> Params {
        match self {
            Detector::Silero(_) => SILERO_PARAMS,
            Detector::Energy => ENERGY_PARAMS,
        }
    }

    /// One score per `FRAME` samples; `None` = cancelled.
    pub fn scores(&self, samples: &[f32], cancel: &dyn Fn() -> bool) -> Option<Vec<f32>> {
        match self {
            Detector::Silero(v) => v.scores(samples, cancel),
            Detector::Energy => energy::scores(samples, cancel),
        }
    }

    pub fn plan(&self, samples: &[f32], cancel: &dyn Fn() -> bool) -> Result<Plan, String> {
        let scores = self.scores(samples, cancel).ok_or_else(cancelled)?;
        Ok(plan(pieces_of(&scores, samples.len(), &self.params()), samples.len()))
    }
}

/// Runs `run` (the transcription) on the clip, or on its speech when `file` is given (the place of the Silero file, installed or not).
/// The second value is true when no speech was found and `run` was never called.
pub fn transcribe_with(samples: &[f32], file: Option<&Path>, cancel: &dyn Fn() -> bool, run: &dyn Fn(&[f32]) -> Result<Transcript, String>) -> Result<(Transcript, bool), String> {
    let Some(file) = file else { return run(samples).map(|t| (t, false)) };
    let detector = Detector::open(file);
    let seconds = |n: usize| n as f64 / RATE as f64;
    match detector.plan(samples, cancel)? {
        Plan::Whole => run(samples).map(|t| (t, false)),
        Plan::Silent => {
            eprintln!("[whisper] voice detection ({}): no speech in {:.1} s", detector.name(), seconds(samples.len()));
            Ok((Transcript { text: String::new(), language: None, segments: Vec::new() }, true))
        }
        Plan::Cut(map) => {
            eprintln!("[whisper] voice detection ({}): {} pieces, {:.1} of {:.1} s kept", detector.name(), map.pieces().len(), seconds(map.total), seconds(samples.len()));
            let mut t = run(&map.join(samples))?;
            map.remap(&mut t, samples.len());
            Ok((t, false))
        }
    }
}
