//! The vectors and the whole path with fake networks: no model file is read.

use std::sync::atomic::AtomicBool;

use super::embed::{block_span, speaker_vectors};
use super::fbank::{fbank, frame_count};
use super::nets::{EmbNet, SegNet, MELS};
use super::segment::{window_count, CLASSES, FRAMES, WINDOW};
use super::unit_tests::noise;
use super::{assign, diarize, embed::SpeakerVector, Mode, Options};

// ------------------------------------------------------------------------------------------------ pooling

/// A trunk with two values per column that do not depend on the mean over time: how much two bands change from the first to the second of the eight
/// frames of the column. The last layer passes the statistics on, with a one behind them so that the length of the vector matters.
struct Steps;

const BANDS: [usize; 2] = [10, 40];

fn step(feats: &[f32], frame: usize, frames: usize, band: usize) -> f32 {
    if frame + 1 < frames {
        feats[(frame + 1) * MELS + band] - feats[frame * MELS + band]
    } else {
        0.0
    }
}

impl EmbNet for Steps {
    fn trunk(&self, feats: Vec<f32>, frames: usize, _: &AtomicBool) -> Result<(usize, usize, Vec<f32>), String> {
        let cols = frames.div_ceil(8);
        Ok((2, cols, BANDS.iter().flat_map(|&b| (0..cols).map(move |c| (b, c))).map(|(b, c)| step(&feats, c * 8, frames, b)).collect()))
    }
    fn project(&self, stats: &[f32]) -> Result<Vec<f32>, String> {
        Ok(stats.iter().copied().chain([1.0]).collect())
    }
}

/// The unit vector the module should give for the local speaker of window `w` whose clean frames are `clean`, computed from the definition.
fn expected(feats: &[f32], frames: usize, w: usize, clean: &dyn Fn(usize) -> bool) -> Vec<f32> {
    let mut vals: [Vec<f64>; 2] = [vec![], vec![]];
    for j in 0..frames.div_ceil(8) {
        // the middle of the feature frame, in samples from the start of the window
        let t = (j * 8 * 160 + 200) as f64 - (w * 16_000) as f64;
        let near = (0..FRAMES).min_by(|&a, &b| (a as f64 * 270.0 + 495.5 - t).abs().total_cmp(&(b as f64 * 270.0 + 495.5 - t).abs())).unwrap();
        if (near as f64 * 270.0 + 495.5 - t).abs() <= 135.0 && t >= 0.0 && clean(near) {
            for (v, &b) in vals.iter_mut().zip(&BANDS) {
                v.push(f64::from(step(feats, j * 8, frames, b)));
            }
        }
    }
    let n = vals[0].len() as f64;
    let mean: Vec<f64> = vals.iter().map(|v| v.iter().sum::<f64>() / n).collect();
    let dev: Vec<f64> = vals.iter().zip(&mean).map(|(v, m)| (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0) + 1e-8).sqrt()).collect();
    let all: Vec<f64> = mean.into_iter().chain(dev).chain([1.0]).collect();
    let len = all.iter().map(|v| v * v).sum::<f64>().sqrt();
    all.iter().map(|v| (v / len) as f32).collect()
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < tol, "{what}: {a:?} instead of {b:?}");
    }
}

#[test]
fn a70_diar_vectors_pool_only_the_frames_where_one_person_talks() {
    // 12.5 s of noise whose loudness changes all the time, so that every column of the trunk is different
    let mut r = noise(9);
    let mut loud = 1000.0;
    let audio: Vec<i16> = (0..200_000)
        .map(|i| {
            if i % 700 == 0 {
                loud = 1500.0 + 1400.0 * r();
            }
            (r() * loud) as i16
        })
        .collect();
    assert_eq!(window_count(audio.len()), 4);
    // the first speaker alone in the frames 0 to 99, both in 100 to 199, the second alone in 200 to 399, and five frames of a third
    let mut w = vec![0u8; FRAMES];
    w[..100].fill(1);
    w[100..200].fill(3);
    w[200..400].fill(2);
    w[500..505].fill(4);
    // the last two windows cross the border of the blocks at 10 s
    let mut late = vec![0u8; FRAMES];
    late[420..560].fill(1);
    let windows = vec![w, vec![0u8; FRAMES], late.clone(), late];
    let (feats, frames) = (fbank(&audio), frame_count(audio.len()));
    let cancel = AtomicBool::new(false);
    let got = speaker_vectors(&Steps, &audio, &windows, Mode::Shared, &cancel).unwrap();
    assert_eq!(got.iter().map(|v| (v.window, v.local, v.clean)).collect::<Vec<_>>(), vec![(0, 0, 100), (0, 1, 200), (2, 0, 140), (3, 0, 140)]);
    close(&got[0].v, &expected(&feats, frames, 0, &|f| f < 100), 2e-3, "first speaker");
    close(&got[1].v, &expected(&feats, frames, 0, &|f| (200..400).contains(&f)), 2e-3, "second speaker");
    close(&got[2].v, &expected(&feats, frames, 2, &|f| (420..560).contains(&f)), 2e-3, "across the blocks, window 2");
    close(&got[3].v, &expected(&feats, frames, 3, &|f| (420..560).contains(&f)), 2e-3, "across the blocks, window 3");
    // the way of the references: in the first window both look at the same columns
    let exact = speaker_vectors(&Steps, &audio, &windows, Mode::Exact, &cancel).unwrap();
    assert_eq!(exact.len(), 4);
    close(&exact[0].v, &got[0].v, 1e-4, "exact, first speaker");
    close(&exact[1].v, &got[1].v, 1e-4, "exact, second speaker");
    // told to stop
    cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    let e = speaker_vectors(&Steps, &audio, &windows, Mode::Shared, &cancel).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_cancelled"));
}

#[test]
fn a70_diar_blocks_have_margins_and_a_short_last_one_borrows() {
    assert_eq!(block_span(0, 3000), (0, 1064));
    assert_eq!(block_span(1, 3000), (936, 2064));
    assert_eq!(block_span(2, 3000), (1936, 3000));
    assert_eq!(block_span(2, 2010), (1008, 2010), "starts on a column and has about a whole block");
    assert_eq!(block_span(0, 300), (0, 300));
    for total in [1usize, 7, 998, 1001, 2345, 9999] {
        for b in 0..total.div_ceil(1000) {
            let (s, e) = block_span(b, total);
            assert!(s % 8 == 0 && s <= b * 1000 && e >= ((b + 1) * 1000).min(total) && e <= total, "{total} {b}");
        }
    }
}

// ------------------------------------------------------------------------------------------------ the whole path

/// Hears two voices by their loudness: under 0.3 is one, above is the other. The local number is the order in the window.
pub(super) struct Loudness;

impl SegNet for Loudness {
    fn scores(&self, window: Vec<f32>, _: &AtomicBool) -> Result<Vec<f32>, String> {
        assert_eq!(window.len(), WINDOW);
        let mut out = vec![-9.0f32; FRAMES * CLASSES];
        let mut order: Vec<bool> = Vec::new();
        for f in 0..FRAMES {
            let c = f * 270 + 495;
            let top = window[c - 100..c + 100].iter().fold(0f32, |a, v| a.max(v.abs()));
            let class = if top < 0.05 {
                0
            } else {
                let loud = top > 0.3;
                let k = order.iter().position(|&o| o == loud).unwrap_or_else(|| {
                    order.push(loud);
                    order.len() - 1
                });
                k + 1
            };
            out[f * CLASSES + class] = -0.01;
        }
        Ok(out)
    }
}

/// Tells the voices apart by their pitch: which of two bands is stronger than usual.
pub(super) struct Pitch {
    bands: [usize; 2],
}

const LOW: f64 = 300.0;
const HIGH: f64 = 3000.0;

impl Pitch {
    pub(super) fn new() -> Pitch {
        let top = |hz: f64| {
            let f = fbank(&tone(400, hz, 0.3));
            (0..MELS).max_by(|&a, &b| f[a].total_cmp(&f[b])).unwrap()
        };
        let bands = [top(LOW), top(HIGH)];
        assert_ne!(bands[0], bands[1]);
        Pitch { bands }
    }
}

impl EmbNet for Pitch {
    fn trunk(&self, feats: Vec<f32>, frames: usize, _: &AtomicBool) -> Result<(usize, usize, Vec<f32>), String> {
        let cols = frames.div_ceil(8);
        let d: Vec<f32> = (0..cols).map(|c| feats[c * 8 * MELS + self.bands[0]] - feats[c * 8 * MELS + self.bands[1]]).collect();
        Ok((2, cols, d.iter().map(|v| v.max(0.0)).chain(d.iter().map(|v| (-v).max(0.0))).collect()))
    }
    fn project(&self, stats: &[f32]) -> Result<Vec<f32>, String> {
        Ok(stats.to_vec())
    }
}

fn tone(n: usize, hz: f64, level: f64) -> Vec<i16> {
    (0..n).map(|i| ((std::f64::consts::TAU * hz * i as f64 / 16_000.0).sin() * level * 32767.0) as i16).collect()
}

/// 18 s: the low voice 0 to 4 and 8.5 to 13, the high one 4.5 to 8 and 13.5 to 18.
pub(super) fn talk() -> Vec<i16> {
    let mut a = Vec::new();
    for (start, end, hz, level) in [(0.0, 4.0, LOW, 0.2), (4.5, 8.0, HIGH, 0.5), (8.5, 13.0, LOW, 0.2), (13.5, 18.0, HIGH, 0.5)] {
        a.resize((start * 16_000.0) as usize, 0);
        a.extend(tone(((end - start) * 16_000.0) as usize, hz, level));
    }
    a
}

#[test]
fn a70_diar_two_voices_keep_their_names_over_the_whole_file() {
    let cancel = AtomicBool::new(false);
    for mode in [Mode::Shared, Mode::Exact] {
        let t = diarize(&Loudness, &Pitch::new(), &talk(), &Options { mode, ..Options::default() }, &cancel).unwrap();
        assert_eq!(t.iter().map(|t| t.speaker).collect::<Vec<_>>(), vec![0, 1, 0, 1], "{mode:?}: {t:?}");
        for (t, (a, z)) in t.iter().zip([(0.0, 4.0), (4.5, 8.0), (8.5, 13.0), (13.5, 18.0)]) {
            assert!((t.start - a).abs() < 0.06 && (t.end - z).abs() < 0.06, "{mode:?}: {t:?} should be {a} to {z}");
        }
    }
}

#[test]
fn a70_diar_the_number_of_people_can_be_given() {
    let cancel = AtomicBool::new(false);
    let ask = |n: usize| diarize(&Loudness, &Pitch::new(), &talk(), &Options { speakers: Some(n), ..Options::default() }, &cancel).unwrap();
    assert!(ask(1).iter().all(|t| t.speaker == 0));
    assert_eq!(ask(2).iter().map(|t| t.speaker).max(), Some(1));
}

#[test]
fn a70_diar_silence_and_one_window() {
    let cancel = AtomicBool::new(false);
    let run = |a: &[i16]| diarize(&Loudness, &Pitch::new(), a, &Options::default(), &cancel).unwrap();
    assert!(run(&[]).is_empty());
    assert!(run(&[0; 48_000]).is_empty());
    // one window: the segmentation alone tells the two apart
    assert_eq!(run(&talk()[..9 * 16_000]).iter().map(|t| t.speaker).collect::<Vec<_>>(), vec![0, 1, 0]);
}

#[test]
fn a70_diar_a_short_utterance_is_assigned_after_the_clustering() {
    let v = |window: usize, local: usize, clean: usize, deg: f64| SpeakerVector { window, local, clean, v: vec![deg.to_radians().cos() as f32, deg.to_radians().sin() as f32] };
    // three long ones in two groups; the short one at 50 degrees would be a third person by itself (0.36 from 0, 0.23 from 90)
    let all = [v(0, 0, 300, 0.0), v(0, 1, 250, 90.0), v(1, 0, 300, 5.0), v(1, 2, 20, 50.0)];
    let got = assign(&all, 3, None, 0.2);
    assert_eq!(got, vec![[Some(0), Some(1), None], [Some(0), None, Some(1)], [None; 3]]);
    assert_eq!(assign(&[], 2, None, 0.5), vec![[Some(0); 3]; 2], "nobody spoke long enough for a vector: one voice");
}
