//! Voice activity without a model: what is NOT clearly background is kept.
//!
//! A frame counts as background only when its level is within `MARGIN_DB` of the clip's own noise floor AND nothing periodic (a voiced
//! sound) is heard in it, or when it is practically digital silence. The floor is the 10th percentile of the levels of the clip, so it
//! follows each recording; a clip whose noise rises half way keeps the noisy half (more to transcribe, nothing lost). Music, hum and
//! tones are periodic and are kept too: this detector finds silence, it does not tell speech from other sounds.

use super::{plant_vad, FRAME};

/// At or below this level (dB of full scale; about 2 steps of 16-bit audio) there is nothing to hear.
const NOTHING_DB: f32 = -84.0;
/// How far above the floor a frame may be and still count as background.
const MARGIN_DB: f32 = 6.0;
/// Normalised autocorrelation from which a frame is taken as voiced (white noise stays near 0.15).
const VOICED: f32 = 0.4;
/// The periodicity is looked for in two frames (64 ms: several periods of a low voice).
const LOOK: usize = 2 * FRAME;

/// One pole high-pass near 150 Hz: rumble and offset do not count as level.
fn high_pass(x: &[f32]) -> Vec<f32> {
    const A: f32 = 0.944;
    let (mut px, mut py) = (x.first().copied().unwrap_or(0.0), 0f32);
    x.iter()
        .map(|&v| {
            py = A * (py + v - px);
            px = v;
            py
        })
        .collect()
}

fn level_db(x: &[f32]) -> f32 {
    let power = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    10.0 * power.max(1e-12).log10()
}

/// The largest normalised autocorrelation for periods of 80 to 400 Hz (at half the rate).
fn periodicity(x: &[f32]) -> f32 {
    let d: Vec<f32> = x.chunks_exact(2).map(|p| (p[0] + p[1]) * 0.5).collect();
    let mut best = 0f32;
    for lag in 20..=100 {
        if d.len() < lag + 100 {
            break;
        }
        let (a, b) = (&d[..d.len() - lag], &d[lag..]);
        let (mut ab, mut aa, mut bb) = (0f32, 0f32, 0f32);
        for (p, q) in a.iter().zip(b) {
            ab += p * q;
            aa += p * p;
            bb += q * q;
        }
        let e = (aa * bb).sqrt();
        if e > 0.0 {
            best = best.max(ab / e);
        }
    }
    best
}

/// 1 = keep, 0 = background, one per `FRAME` samples; `None` = cancelled.
pub fn scores(samples: &[f32], cancel: &dyn Fn() -> bool) -> Option<Vec<f32>> {
    let x = high_pass(samples);
    let levels: Vec<f32> = x.chunks(FRAME).map(level_db).collect();
    let mut heard: Vec<f32> = levels.iter().copied().filter(|&l| l > NOTHING_DB).collect();
    heard.sort_by(f32::total_cmp);
    let floor = if plant_vad(26) { -50.0 } else { heard.get(heard.len() / 10).copied().unwrap_or(NOTHING_DB) };
    let mut out = Vec::with_capacity(levels.len());
    for (i, &l) in levels.iter().enumerate() {
        if i % 64 == 0 && cancel() {
            return None;
        }
        let keep = if l <= NOTHING_DB {
            false
        } else if l > floor + MARGIN_DB {
            true
        } else {
            let from = (i * FRAME).min(x.len().saturating_sub(LOOK));
            !plant_vad(25) && periodicity(&x[from..(from + LOOK).min(x.len())]) >= VOICED
        };
        out.push(if keep { 1.0 } else { 0.0 });
    }
    Some(out)
}
