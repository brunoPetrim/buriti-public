//! Word times of Cohere Transcribe 2: the two heads that read the encoder (a CTC head that says which label sounds in each
//! 80 ms frame, and a head that marks where words start and end in each 10 ms frame), the forced alignment of the text and
//! the placement of the word limits.
//!
//! Rewritten from `modeling_cohere_asr_v2.py` and `processing_cohere_asr_v2.py` of Hugging Face transformers (Apache 2.0;
//! commit dd59f2d81565e947553c77d5ab2b17a4bfaf2068) and, for the alignment, from `forced_align_impl` and `merge_tokens` of
//! torchaudio v2.5.1 (BSD 2-Clause), read as text.

use rayon::prelude::*;

use super::{
    plant,
    weights::{Mat, Store},
    AlignConfig, EncoderConfig,
};
use crate::native::audio::encoder::gelu_erf;

/// `eps` of `nn.GroupNorm`.
const GROUP_NORM_EPS: f64 = 1e-5;

struct Block {
    scale: Vec<f32>,
    shift: Vec<f32>,
    conv: Mat,
    dilation: usize,
    pw: Mat,
}

pub struct Heads {
    cfg: AlignConfig,
    factor: usize,
    ctc: Mat,
    enc: Mat,
    sub: Vec<f32>,
    mel: Mat,
    n_mel: usize,
    blocks: Vec<Block>,
    out: Mat,
}

/// `n` rows of `d` values through a 1-D convolution with the output as long as the input.
fn conv1d(m: &Mat, x: &[f32], n: usize, d: usize, dilation: usize) -> Vec<f32> {
    let k = m.cols / d;
    let mut columns = vec![0f32; n * m.cols];
    columns.par_chunks_mut(m.cols).enumerate().for_each(|(t, col)| {
        for j in 0..k {
            if let Some(s) = (t + j * dilation).checked_sub(k / 2 * dilation).filter(|s| *s < n) {
                for (c, v) in x[s * d..(s + 1) * d].iter().enumerate() {
                    col[c * k + j] = *v;
                }
            }
        }
    });
    m.wide(&columns, n)
}

impl Heads {
    pub fn load(s: &Store, cfg: &AlignConfig, enc: &EncoderConfig) -> Result<Heads, String> {
        let (h, b) = (cfg.hidden, "aux_ctc.boundary_head");
        let mut blocks = Vec::new();
        for (i, &dilation) in cfg.dilations.iter().enumerate() {
            blocks.push(Block {
                scale: s.vec(&format!("{b}.blocks.{i}.norm.weight"), h)?,
                shift: s.vec(&format!("{b}.blocks.{i}.norm.bias"), h)?,
                conv: s.mat(&format!("{b}.blocks.{i}.conv"), h, h * cfg.kernel, true, false)?,
                dilation,
                pw: s.mat(&format!("{b}.blocks.{i}.pw"), h, h, true, false)?,
            });
        }
        Ok(Heads {
            ctc: s.mat(&format!("aux_ctc.heads.{}.net.1", cfg.ctc_layer), cfg.vocab, enc.hidden, true, false)?,
            enc: s.mat(&format!("{b}.enc_proj"), h, enc.hidden, true, false)?,
            sub: s.vec(&format!("{b}.sub"), enc.factor * h)?,
            mel: s.mat(&format!("{b}.mel_proj"), h, enc.n_mel * 5, true, false)?,
            n_mel: enc.n_mel,
            factor: enc.factor,
            out: s.mat(&format!("{b}.out"), 2, h, true, false)?,
            blocks,
            cfg: cfg.clone(),
        })
    }

    /// The label scores (before the log-softmax) of `n` encoder frames.
    pub fn labels(&self, tap: &[f32], n: usize) -> Vec<f32> {
        self.ctc.wide(tap, n)
    }

    /// The scores of a word starting and ending at each of the `frames` 10 ms frames, `frames x 2`.
    pub fn limits(&self, tap: &[f32], n: usize, mel: &[f32], frames: usize) -> Vec<f32> {
        let h = self.cfg.hidden;
        let coarse = self.enc.wide(tap, n);
        let mut x = conv1d(&self.mel, mel, frames, self.n_mel, 1);
        x.par_chunks_mut(h).enumerate().for_each(|(t, row)| {
            let (at, part) = (t / self.factor, t % self.factor);
            if at < n {
                let part = if plant(20) { self.factor - 1 - part } else { part };
                for (i, v) in row.iter_mut().enumerate() {
                    *v += coarse[at * h + i] + self.sub[part * h + i];
                }
            }
        });
        for b in &self.blocks {
            // one group: the mean and the variance are over every channel and frame
            let count = x.len() as f64;
            let mean = x.iter().map(|v| f64::from(*v)).sum::<f64>() / count;
            let var = x.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / count;
            let (mean, inv) = (mean as f32, (1.0 / (var + GROUP_NORM_EPS).sqrt()) as f32);
            let mut y = vec![0f32; x.len()];
            y.par_chunks_mut(h).zip(x.par_chunks(h)).for_each(|(y, x)| {
                for (i, (y, x)) in y.iter_mut().zip(x).enumerate() {
                    *y = (x - mean) * inv * b.scale[i] + b.shift[i];
                }
            });
            let mut y = conv1d(&b.conv, &y, frames, h, b.dilation);
            y.par_chunks_mut(4096).for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
            let y = b.pw.wide(&y, frames);
            x.iter_mut().zip(&y).for_each(|(x, y)| *x += y);
        }
        self.out.wide(&x, frames)
    }
}

/// How many labels equal the one before them (each needs a blank frame between).
pub fn repeats(labels: &[u32]) -> usize {
    labels.windows(2).filter(|w| w[0] == w[1]).count()
}

/// The CTC forced alignment: the frames `[start, end)` of each label, in frames of `n * split`. `scores`: `n x vocab`, before
/// the log-softmax. `None` when the frames cannot hold the labels.
pub fn force_align(scores: &[f32], vocab: usize, labels: &[u32], blank: u32, split: usize) -> Option<Vec<(usize, usize)>> {
    let n = scores.len() / vocab;
    let frames = n * split;
    let states = 2 * labels.len() + 1;
    if labels.is_empty() || frames < labels.len() + repeats(labels) || labels.iter().any(|l| *l as usize >= vocab) {
        return None;
    }
    // log-softmax, only for the classes the text needs (per frame: blank, then the labels in order)
    let width = labels.len() + 1;
    let mut logp = vec![0f64; n * width];
    logp.par_chunks_mut(width).zip(scores.par_chunks(vocab)).for_each(|(o, row)| {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let norm = f64::from(top) + row.iter().map(|v| f64::from(v - top).exp()).sum::<f64>().ln();
        o[0] = f64::from(row[blank as usize]) - norm;
        for (o, l) in o[1..].iter_mut().zip(labels) {
            *o = f64::from(row[*l as usize]) - norm;
        }
    });
    // state 2i is the blank before label i, state 2i+1 is label i
    let class = |s: usize| if s % 2 == 0 { 0 } else { s / 2 + 1 };
    let mut prev = vec![f64::NEG_INFINITY; states];
    prev[0] = logp[0];
    prev[1] = logp[1];
    let mut back = vec![0u8; frames * states];
    for t in 1..frames {
        let row = &logp[t / split * width..(t / split + 1) * width];
        let mut now = vec![f64::NEG_INFINITY; states];
        for s in 0..states {
            let stay = prev[s];
            let step = if s > 0 { prev[s - 1] } else { f64::NEG_INFINITY };
            // over the blank, unless the two labels are the same
            let skip = if s % 2 == 1 && s > 1 && (labels[s / 2] != labels[s / 2 - 1] || plant(12)) { prev[s - 2] } else { f64::NEG_INFINITY };
            let (best, from) = if skip > step && skip > stay {
                (skip, 2)
            } else if step > stay && step > skip {
                (step, 1)
            } else {
                (stay, 0)
            };
            now[s] = best + row[class(s)];
            back[t * states + s] = from;
        }
        prev = now;
    }
    let mut s = if prev[states - 1] > prev[states - 2] { states - 1 } else { states - 2 };
    if prev[s] == f64::NEG_INFINITY {
        return None;
    }
    let mut spans = vec![(usize::MAX, 0usize); labels.len()];
    for t in (0..frames).rev() {
        if s % 2 == 1 {
            let span = &mut spans[s / 2];
            span.0 = t;
            span.1 = span.1.max(t + 1);
        }
        s -= back[t * states + s] as usize;
    }
    spans.iter().all(|s| s.0 < s.1).then_some(spans)
}

/// `_place_word_boundaries`: the start and the end of every word, in order, each within `window` frames of its anchor and each
/// word at least `min_len` frames long, with the highest sum of scores minus `penalty` per frame moved. `None`: no placement.
pub fn place(starts: &[f64], ends: &[f64], anchors: &[(usize, usize)], window: usize, penalty: f64, min_len: usize) -> Option<Vec<(usize, usize)>> {
    const UNREACHABLE: f64 = -1e18;
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let last = starts.len().checked_sub(1)?;
    // for each limit: its first position, and for each position where the limit before it was
    let mut trail: Vec<(usize, Vec<usize>)> = Vec::with_capacity(2 * anchors.len());
    // the limit before: its first position, and up to each position the best sum and (the latest) place of it
    let mut before: Option<(usize, Vec<(f64, usize)>)> = None;
    for b in 0..2 * anchors.len() {
        let is_end = b % 2 == 1;
        let anchor = if is_end { anchors[b / 2].1 } else { anchors[b / 2].0 };
        let (low, high) = (anchor.saturating_sub(window), (anchor + window).min(last));
        if low > high {
            return None;
        }
        let gap = if is_end && !plant(13) { min_len } else { 0 };
        let scores = if is_end { ends } else { starts };
        let mut from = vec![0usize; high - low + 1];
        let mut running: Vec<(f64, usize)> = Vec::with_capacity(from.len());
        for p in low..=high {
            let own = scores[p] - penalty * p.abs_diff(anchor) as f64;
            let value = match &before {
                None => own,
                Some((first, best)) => match p.checked_sub(gap).and_then(|q| q.checked_sub(*first)) {
                    Some(at) => {
                        let (sum, place) = best[at.min(best.len() - 1)];
                        from[p - low] = place;
                        if sum > UNREACHABLE / 2.0 {
                            own + sum
                        } else {
                            UNREACHABLE
                        }
                    }
                    None => UNREACHABLE,
                },
            };
            // among equal sums, the latest position
            match running.last() {
                Some(&(sum, place)) if sum > value => running.push((sum, place)),
                _ => running.push((value, p)),
            }
        }
        if running.last().is_none_or(|r| r.0 < UNREACHABLE / 2.0) {
            return None;
        }
        trail.push((low, from));
        before = Some((low, running));
    }
    // the last limit: the FIRST position with the highest value (`argmax`)
    let (_, running) = before?;
    let top = running.last()?.0;
    let mut p = running.iter().find(|r| r.0 == top)?.1;
    let mut path = vec![p];
    for (low, from) in trail.iter().skip(1).rev() {
        p = from[p - low];
        path.push(p);
    }
    path.reverse();
    Some(path.chunks_exact(2).map(|w| (w[0], w[1])).collect())
}

/// `ln(sigmoid(x))`.
pub fn log_sigmoid(x: f32) -> f64 {
    let x = f64::from(x);
    if x < 0.0 {
        x - x.exp().ln_1p()
    } else {
        -(-x).exp().ln_1p()
    }
}
