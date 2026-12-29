//! Who talks in each window of 10 s: `pyannote-segmentation-3.0` over overlapping windows.
//!
//! Numbers from the reference sources: windows of 160000 samples; one every second (pyannote's `segmentation_step` 0.1 of the window); output
//! frames 270 samples apart, each seeing 991 samples (`SincNet` and `PyanNet.receptive_field` of pyannote.audio 3.3.2); classes in the
//! order nobody, 1, 2, 3, 1+2, 1+3, 2+3 (`utils/powerset.py`: all the sets of at most two of three speakers, by size).

use std::sync::atomic::AtomicBool;

use rayon::prelude::*;

use super::{check, nets::SegNet, plant};

/// Samples of a window.
pub(crate) const WINDOW: usize = 160_000;
/// Samples between the starts of two windows.
pub(crate) const STEP: usize = 16_000;
/// Frames of a window.
pub(crate) const FRAMES: usize = 589;
/// Samples between two frames.
pub(crate) const FRAME_STEP: usize = 270;
/// Samples from the start of a window to the centre of its first frame (half of the 991 a frame sees).
pub(crate) const FRAME_CENTRE: f64 = 495.5;
/// Classes of the network.
pub(crate) const CLASSES: usize = 7;

/// How many windows cover `len` samples: every whole one, and one more, filled with silence, for what is left.
pub(crate) fn window_count(len: usize) -> usize {
    if len <= WINDOW {
        return 1;
    }
    let rest = len - WINDOW;
    rest / STEP + 1 + usize::from(rest % STEP != 0)
}

/// The local speakers of each frame as bits (1, 2 and 4) from the class scores (`FRAMES` rows of `CLASSES`).
pub(crate) fn masks(scores: &[f32]) -> Vec<u8> {
    let bits: [u8; CLASSES] = if plant(4) { [0, 1, 2, 4, 6, 5, 3] } else { [0, 1, 2, 4, 3, 5, 6] };
    scores
        .chunks_exact(CLASSES)
        .map(|row| {
            let mut best = 0;
            for (i, v) in row.iter().enumerate() {
                if *v > row[best] {
                    best = i;
                }
            }
            bits[best]
        })
        .collect()
}

/// The masks of every window of the recording.
pub(crate) fn run(net: &dyn SegNet, audio: &[i16], cancel: &AtomicBool) -> Result<Vec<Vec<u8>>, String> {
    (0..window_count(audio.len()))
        .into_par_iter()
        .map(|w| {
            check(cancel)?;
            let part = audio.get(w * STEP..).unwrap_or(&[]);
            let mut x = vec![0f32; WINDOW];
            for (o, &s) in x.iter_mut().zip(part) {
                *o = f32::from(s) / 32768.0;
            }
            let scores = net.scores(x, cancel)?;
            if scores.len() != FRAMES * CLASSES {
                return Err(format!("the segmentation model gave {} values for a window, not {}", scores.len(), FRAMES * CLASSES));
            }
            Ok(masks(&scores))
        })
        .collect()
}
