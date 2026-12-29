//! From the masks of the windows and the names of their local speakers to turns with times.
//!
//! The steps are those of sherpa-onnx (`offline-speaker-diarization-pyannote-impl.h`, commit 0a88e2ea, Apache 2.0): the number of people talking at a
//! frame is the rounded mean over the windows that see it; the speakers with the most windows on their side win; then gaps of up to 0.5 s
//! inside one speaker are closed and turns of 0.3 s or less are dropped.

use super::plant;
use super::segment::{FRAMES, FRAME_CENTRE, FRAME_STEP, STEP, WINDOW};

/// Gaps up to this many seconds inside one speaker are closed.
pub(crate) const MIN_OFF: f64 = 0.5;
/// Turns must be longer than this many seconds.
pub(crate) const MIN_ON: f64 = 0.3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Turn {
    /// seconds
    pub start: f64,
    pub end: f64,
    /// 0 = the one who talks first
    pub speaker: usize,
}

pub(crate) fn frame_time(f: usize) -> f64 {
    ((f * FRAME_STEP) as f64 + FRAME_CENTRE) / super::RATE as f64
}

/// The first frame of window `w` on the grid of the whole recording.
pub(crate) fn window_frame(w: usize) -> usize {
    ((w * STEP) as f64 / FRAME_STEP as f64).round() as usize
}

pub(crate) fn build(windows: &[Vec<u8>], labels: &[[Option<usize>; 3]], samples: usize) -> Vec<Turn> {
    let people = labels.iter().flatten().flatten().copied().max().map_or(0, |m| m + 1);
    if windows.is_empty() || people == 0 {
        return Vec::new();
    }
    let duration = samples as f64 / super::RATE as f64;
    let total = ((WINDOW + (windows.len() - 1) * STEP) / FRAME_STEP + 1).max(window_frame(windows.len() - 1) + FRAMES);
    // for each frame: how many windows see it, how many local speakers they hear, and the windows on the side of each person
    let (mut seen, mut heard) = (vec![0u16; total], vec![0u16; total]);
    let mut votes = vec![0u16; total * people];
    for (w, (mask, names)) in windows.iter().zip(labels).enumerate() {
        let first = window_frame(w);
        for (f, &m) in mask.iter().enumerate() {
            let g = first + f;
            seen[g] += 1;
            heard[g] += m.count_ones() as u16;
            let mut said = [usize::MAX; 3];
            for k in 0..3 {
                if let Some(p) = names[k].filter(|_| m & (1 << k) != 0) {
                    // two local speakers of one window that are the same person count once
                    if !said.contains(&p) {
                        said[k] = p;
                        votes[g * people + p] += 1;
                    }
                }
            }
        }
    }
    let mut on = vec![false; total * people];
    for g in 0..total {
        if seen[g] == 0 || frame_time(g) >= duration {
            continue;
        }
        let mean = f64::from(heard[g]) / f64::from(seen[g]);
        let n = if plant(11) { mean.ceil() } else { (mean + 0.5).floor() };
        let row = &votes[g * people..(g + 1) * people];
        let mut order: Vec<usize> = (0..people).filter(|&p| row[p] > 0).collect();
        order.sort_by_key(|&p| std::cmp::Reverse(row[p])); // stable: a tie keeps the lower number
        for &p in order.iter().take(n as usize) {
            on[g * people + p] = true;
        }
    }
    let mut out: Vec<Turn> = Vec::new();
    for p in 0..people {
        let mut mine: Vec<Turn> = Vec::new();
        let mut open: Option<usize> = None;
        for g in 0..=total {
            let active = g < total && on[g * people + p];
            match (open, active) {
                (None, true) => open = Some(g),
                (Some(a), false) => {
                    let t = Turn { start: frame_time(a), end: frame_time(g).min(duration), speaker: p };
                    match mine.last_mut() {
                        Some(l) if l.end + MIN_OFF >= t.start => l.end = t.end,
                        _ => mine.push(t),
                    }
                    open = None;
                }
                _ => {}
            }
        }
        out.extend(mine.into_iter().filter(|t| t.end - t.start > MIN_ON));
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.speaker.cmp(&b.speaker)));
    renumber(&mut out);
    out
}

/// The one who talks first is 0, the next new one 1, ...
fn renumber(turns: &mut [Turn]) {
    if plant(13) {
        return;
    }
    let mut seen: Vec<usize> = Vec::new();
    for t in turns.iter_mut() {
        t.speaker = seen.iter().position(|&s| s == t.speaker).unwrap_or_else(|| {
            seen.push(t.speaker);
            seen.len() - 1
        });
    }
}
