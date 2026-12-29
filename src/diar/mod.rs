//! Who spoke when (a70, ROADMAP item 150), in the own engine: no other program, no new crate. Two small ONNX files run by `src/onnx/`.
//!
//! 1. **Segmentation** (`segment.rs`): `pyannote-segmentation-3.0` looks at windows of 10 s, one every second, and says for each frame of about
//!    17 ms which of at most three local speakers talk (seven classes: nobody, one, or two of them).
//! 2. **Speaker vectors** (`fbank.rs`, `embed.rs`): the WeSpeaker ResNet34 turns the frames where ONE local speaker talks alone into 256 numbers.
//! 3. **Clustering** (`cluster.rs`): vectors that are close belong to the same person (complete linkage on the cosine distance), so the local
//!    speakers of all the windows get one name for the whole file.
//! 4. **Turns** (`turns.rs`): the windows vote frame by frame, and runs of frames become turns with a start and an end.
//! 5. **Join** (`join.rs`): every piece of the Whisper transcript gets the speaker who talks most during it.
//!
//! References (read as text, nothing of them was run): pyannote.audio 3.3.2 (MIT, copyright (c) 2020 CNRS), sherpa-onnx commit
//! 0a88e2ea9507638ce4b13adcd73ba5a8857a8201 (Apache 2.0), torchaudio v2.5.1 `compliance/kaldi.py` (BSD 2-Clause), WeSpeaker (Apache 2.0). The
//! clustering rule and its numbers (complete linkage, distance 0.5) are those of sherpa-onnx, NOT the tuned pipeline of pyannote.
//!
//! One deliberate difference: the references run the whole ResNet once per window, that is about ten times over the same audio. The default
//! here (`Mode::Shared`) runs its trunk once over the file in blocks with a margin and pools the frames each speaker needs. `Mode::Exact` does it
//! the way of the references and exists to measure the difference on a real file (`real_tests.rs`).
//!
//! WHAT WAS NOT PROVEN when this was written: nothing here ran on the real files. The pieces are tested against hand values and direct
//! references, and the whole path with fake networks.
//!
//! Planted defects (tests only, `BURITI_PLANT_A70_DIAR=<n>`):
//!   1 LogSoftmax without the maximum      2 Flatten at the wrong axis            3 MaxPool skips a cell
//!   4 the overlap classes are misread     5 overlapped speech enters the vectors  6 the pooling ignores who speaks
//!   7 the deviation divides by n          8 no pre-emphasis in the features       9 average instead of complete linkage
//!  10 the distance limit is ignored      11 the number of speakers is rounded up 12 a transcript piece is never split
//!  13 speakers keep their internal order 14 the wanted number of people is ignored 15 the margin of a block is not skipped
//!  16 the diarized answer starts without the models

pub(crate) mod api;
pub(crate) mod catalog;
pub(crate) mod cluster;
pub(crate) mod embed;
pub(crate) mod fbank;
pub(crate) mod join;
pub(crate) mod nets;
pub(crate) mod segment;
pub(crate) mod turns;

#[cfg(test)]
mod api_tests;
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod unit_tests;

use std::sync::atomic::{AtomicBool, Ordering};

use nets::{EmbNet, SegNet};
pub(crate) use turns::Turn;

/// Samples per second of everything here.
pub(crate) const RATE: usize = 16_000;
/// The most people told apart (also the largest `num_speakers`).
pub(crate) const MAX_SPEAKERS: usize = 20;
/// The largest cosine distance inside one speaker (sherpa-onnx `fast-clustering-config.h`).
pub(crate) const THRESHOLD: f32 = 0.5;
/// A vector made of less than this part of a window of clean speech does not take part in the clustering, it is assigned afterwards
/// (sherpa-onnx `kMinActiveRatio`).
pub(crate) const MIN_ACTIVE_RATIO: f32 = 0.2;
/// A local speaker with fewer clean frames than this in a window gets no vector (sherpa-onnx skips the same).
pub(crate) const MIN_CLEAN_FRAMES: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// the ResNet trunk once over the file
    Shared,
    /// the trunk once per window, as the references do (about ten times slower); only the real-file test uses it
    #[cfg_attr(not(test), allow(dead_code))]
    Exact,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Options {
    /// how many people talk, when the person knows it
    pub speakers: Option<usize>,
    pub mode: Mode,
    pub threshold: f32,
}

impl Default for Options {
    fn default() -> Self {
        Options { speakers: None, mode: Mode::Shared, threshold: THRESHOLD }
    }
}

/// `cancelled` as the error of a run that was told to stop.
pub(crate) fn check(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::errcode::coded("err_cancelled", &[], "Cancelled."));
    }
    Ok(())
}

/// The turns of a recording (16 kHz mono), in order of their start; speakers are numbered by who talks first. Blocking and heavy.
pub(crate) fn diarize(seg: &dyn SegNet, emb: &dyn EmbNet, audio: &[i16], opt: &Options, cancel: &AtomicBool) -> Result<Vec<Turn>, String> {
    let want = opt.speakers.filter(|_| !plant(14)).map(|n| n.clamp(1, MAX_SPEAKERS));
    let windows = segment::run(seg, audio, cancel)?;
    if windows.iter().all(|w| w.iter().all(|&m| m == 0)) {
        return Ok(Vec::new());
    }
    let labels: Vec<[Option<usize>; 3]> = if want == Some(1) {
        // one person: nothing to tell apart
        vec![[Some(0); 3]; windows.len()]
    } else if windows.len() == 1 && want.is_none() {
        // one window: the segmentation network already told the people apart
        vec![[Some(0), Some(1), Some(2)]]
    } else {
        let vectors = embed::speaker_vectors(emb, audio, &windows, opt.mode, cancel)?;
        check(cancel)?;
        assign(&vectors, windows.len(), want, opt.threshold)
    };
    Ok(turns::build(&windows, &labels, audio.len()))
}

/// One name for the whole file for every (window, local speaker) that has a vector.
fn assign(vectors: &[embed::SpeakerVector], windows: usize, want: Option<usize>, threshold: f32) -> Vec<[Option<usize>; 3]> {
    let mut out = vec![[None; 3]; windows];
    if vectors.is_empty() {
        // everybody spoke too little for a vector: one voice is the only honest answer
        return vec![[Some(0); 3]; windows];
    }
    let long = |v: &embed::SpeakerVector| v.clean as f32 >= MIN_ACTIVE_RATIO * segment::FRAMES as f32;
    let mut kept: Vec<usize> = (0..vectors.len()).filter(|&i| long(&vectors[i])).collect();
    if kept.len() <= want.unwrap_or(0).max(2) {
        kept = (0..vectors.len()).collect();
    }
    let sub: Vec<&[f32]> = kept.iter().map(|&i| vectors[i].v.as_slice()).collect();
    let names = cluster::cluster(&sub, threshold, want, MAX_SPEAKERS);
    let k = names.iter().copied().max().unwrap_or(0) + 1;
    let centres = cluster::centroids(&sub, &names, k);
    let mut of = vec![usize::MAX; vectors.len()];
    for (&i, &n) in kept.iter().zip(&names) {
        of[i] = n;
    }
    for (i, v) in vectors.iter().enumerate() {
        let name = if of[i] == usize::MAX { cluster::nearest(&v.v, &centres) } else { of[i] };
        out[v.window][v.local] = Some(name);
    }
    out
}

/// True when the planted defect `n` is on (read once per process). Always false outside the tests.
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A70_DIAR").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}
