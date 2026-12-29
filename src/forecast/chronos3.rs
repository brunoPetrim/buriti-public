//! Chronos-3 for ONE series without text, other columns or known future values.
//!
//! Ported from `amazon-science/chronos-forecasting`, commit 4d9f563ed54305dd3e9398bfbe543be57f05f5ca (Apache License 2.0, Copyright Amazon.com, Inc. or its
//! affiliates): `src/chronos/chronos3/layers.py` (InstanceNorm, RMSNorm, turn, TimeRoPE, MHA, GroupSelfAttention, MLP, ResidualBlock, query_logn), `model.py`
//! (`_prepare_patched_context`, `_embed`, `_prepend_text_tokens`, `Chronos3Encoder.forward`, `_monotone_quantiles`, `decode`) and `text_layers.py`
//! (FrameToken, context_scale_features). Changed: rewritten in Rust, one row, no training, no text.
//!
//! The row `[no-text][no-text][frame] [patches of 16 past steps] [REG] [patches of 16 future steps]` goes through the encoder. With one series the
//! attention between series has a single key, its own value (`attention_mask is None` in `GroupSelfAttention.forward`), so only its `v` and `o` are read.
//! The weights are 16-bit floats and everything is computed in 32 bits (the makers round to 16 bits inside the blocks): results differ by rounding.
//!
//! The numbers that are not shapes of the file come from `config.json` of `amazon/chronos-3-mini` (commit beab35ff) and are the same in `chronos-3-tiny`.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
};

use rayon::prelude::*;

use super::{plant, predict::Forecaster, MAX_CONTEXT};
use crate::{
    errcode::coded,
    hfmodel::safetensors::{StDir, StDtype},
    native::quant::{dot_f32, f16_to_f32},
    onnx::mm_fast::mm_blocked,
};

/// Steps in one token (`input_patch_size`, `output_patch_size`).
pub(crate) const PATCH: usize = 16;
/// Tokens of the forecast in one pass (`max_output_patches`).
pub(crate) const MAX_PATCHES: usize = 64;
/// `time_encoding_scale`
const TIME_SCALE: f64 = 8192.0;
/// `logn_ref_time`
const LOGN_REF: f64 = 129.0;
/// `rope_theta`
const THETA: f64 = 10000.0;
/// `layer_norm_epsilon`
const EPS: f32 = 1e-6;
/// The tokens before the series: no-text, no-text, frame.
const PREFIX: usize = 3;
/// Inputs of the frame token.
const FRAME: usize = 11;

/// The levels of the forecast (`quantiles`): 0.001, 0.005, 0.01 to 0.99, 0.995, 0.999.
pub(crate) const LEVELS: usize = 103;
/// Where 0.1, 0.5 and 0.9 are in `levels()`.
pub(crate) const LOW: usize = 11;
pub(crate) const MEDIAN: usize = 51;
pub(crate) const HIGH: usize = 91;

pub(crate) fn levels() -> Vec<f64> {
    let mut v = vec![0.001, 0.005];
    v.extend((1..100).map(|i| i as f64 / 100.0));
    v.extend([0.995, 0.999]);
    v
}

/// The value below which a standard normal variable falls with probability `p`: the distribution function is `1/2 + density * (z + z^3/3 + z^5/15 + ...)`, and
/// Newton's method inverts it. Exact to rounding for the levels used here (|z| < 3.2).
pub(crate) fn normal_quantile(p: f64) -> f64 {
    let mut z = 0.0f64;
    for _ in 0..100 {
        let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let (mut term, mut sum, mut k) = (z, z, 1.0);
        while term.abs() > 1e-18 {
            k += 2.0;
            term *= z * z / k;
            sum += term;
        }
        let step = (0.5 + density * sum - p) / density;
        z -= step.clamp(-0.5, 0.5);
        if step.abs() < 1e-15 {
            break;
        }
    }
    z
}

/// `quantile_increment_scale`: how far a level lies from its neighbour towards the median on a normal curve, over ln 2 (0 at the median).
fn gaps() -> &'static [f64] {
    static G: OnceLock<Vec<f64>> = OnceLock::new();
    G.get_or_init(|| {
        let z: Vec<f64> = levels().into_iter().map(normal_quantile).collect();
        (0..LEVELS)
            .map(|q| match q.cmp(&MEDIAN) {
                _ if plant(7) => 0.05,
                std::cmp::Ordering::Less => (z[q + 1] - z[q]) / std::f64::consts::LN_2,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => (z[q] - z[q - 1]) / std::f64::consts::LN_2,
            })
            .collect()
    })
}

// ------------------------------------------------------------------------------------------------ the pieces

/// `y = W x + b`; the matrix is kept as `inputs x outputs` for `mm_blocked`.
struct Linear {
    inp: usize,
    out: usize,
    wt: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.inp;
        let mut y = vec![0f32; n * self.out];
        mm_blocked(x, &self.wt, &mut y, n, self.inp, self.out);
        if !self.bias.is_empty() {
            for row in y.chunks_exact_mut(self.out) {
                row.iter_mut().zip(&self.bias).for_each(|(a, b)| *a += b);
            }
        }
        y
    }
}

/// `output(silu(hidden(x))) + residual(x)`
struct Residual {
    hidden: Linear,
    output: Linear,
    residual: Linear,
}

impl Residual {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut h = self.hidden.run(x);
        silu(&mut h);
        let mut y = self.output.run(&h);
        add(&mut y, &self.residual.run(x));
        y
    }
}

struct Layer {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gain: Vec<f32>,
    norm2: Vec<f32>,
    group_v: Linear,
    group_o: Linear,
    norm3: Vec<f32>,
    wi: Linear,
    wo: Linear,
}

fn silu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
}

fn add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

/// RMS norm of every row of `w.len()` values, in place.
fn rms(x: &mut [f32], w: &[f32]) {
    for row in x.chunks_exact_mut(w.len()) {
        let s = 1.0 / (dot_f32(row, row) / w.len() as f32 + EPS).sqrt();
        row.iter_mut().zip(w).for_each(|(v, g)| *v = *v * s * g);
    }
}

fn normed(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    rms(&mut y, w);
    y
}

/// The level and the spread of the known values. A constant series gets the spread 1e-5, as in the makers' code.
pub(crate) fn loc_scale(ctx: &[f64]) -> (f64, f64) {
    let known: Vec<f64> = ctx.iter().copied().filter(|v| v.is_finite()).collect();
    if known.is_empty() {
        return (0.0, 1.0);
    }
    if known.iter().all(|v| *v == known[0]) {
        return (known[0], 1e-5);
    }
    let n = known.len() as f64;
    let loc = known.iter().sum::<f64>() / n;
    let scale = (known.iter().map(|v| (v - loc).powi(2)).sum::<f64>() / n).sqrt();
    (loc, if scale == 0.0 { 1e-5 } else { scale })
}

/// What the frame token says about the series: its level, its spread, and the spread of its last whole, half, quarter and eighth.
pub(crate) fn frame_features(ctx: &[f64], loc: f64, raw_scale: f64) -> [f32; FRAME] {
    let scale = raw_scale.max(1e-3);
    let mut out = [0f64; FRAME];
    out[0] = (loc / scale).asinh();
    out[1] = if loc == 0.0 { 0.0 } else { loc.signum() * loc.abs().ln_1p() };
    out[2] = scale.ln();
    out[3] = if raw_scale < 1e-3 { 1.0 } else { 0.0 };
    let first = ctx.iter().position(|v| v.is_finite()).unwrap_or(ctx.len());
    let n = ctx.len() - first;
    let mut at = 4;
    for (i, part) in [1usize, 2, 4, 8].into_iter().enumerate() {
        let mut w: Vec<f64> = ctx[ctx.len() - n / part..].iter().copied().filter(|v| v.is_finite()).collect();
        let (mut std, mut iqr) = (0.0, 0.0);
        if w.len() >= 2 {
            let mean = w.iter().sum::<f64>() / w.len() as f64;
            std = (w.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / w.len() as f64).sqrt();
            w.sort_by(f64::total_cmp);
            let quantile = |p: f64| {
                let pos = p * (w.len() - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = (lo + 1).min(w.len() - 1);
                w[lo] + (w[hi] - w[lo]) * (pos - lo as f64)
            };
            iqr = quantile(0.75) - quantile(0.25);
        }
        // the spread of the whole series is the scale itself: only its quartiles are told
        if i > 0 {
            out[at] = std;
            at += 1;
        }
        out[at] = iqr;
        at += 1;
    }
    if plant(15) {
        out.swap(5, 6);
    }
    for v in &mut out[4..] {
        *v = (*v / scale).max(1e-3).ln();
    }
    out.map(|v| v as f32)
}

// ------------------------------------------------------------------------------------------------ the network

pub(crate) struct Chronos3 {
    d: usize,
    heads: usize,
    dk: usize,
    /// the [REG] row of `shared.weight`
    reg: Vec<f32>,
    no_text: Vec<f32>,
    patch_in: Residual,
    frame: Residual,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    patch_out: Residual,
}

/// Reads tensors by name and checks their shape.
struct Reader<'a>(&'a StDir);

impl Reader<'_> {
    fn shape(&self, name: &str) -> Result<&[usize], String> {
        self.0.get(name).map(|t| t.shape.as_slice()).ok_or_else(|| format!("the file has no tensor {name}"))
    }

    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let t = self.0.get(name).ok_or_else(|| format!("the file has no tensor {name}"))?;
        if t.shape != shape {
            return Err(format!("{name} has the shape {:?}, expected {shape:?}", t.shape));
        }
        let b = self.0.bytes(t);
        match t.dtype {
            StDtype::F16 => Ok(b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
            StDtype::F32 => Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            _ => Err(format!("{name} is not made of 16 or 32-bit floats")),
        }
    }

    /// `<name>.weight` is `outputs x inputs`.
    fn linear(&self, name: &str, inp: usize, out: usize, bias: bool) -> Result<Linear, String> {
        let w = self.floats(&format!("{name}.weight"), &[out, inp])?;
        let mut wt = vec![0f32; w.len()];
        for (o, row) in w.chunks_exact(inp).enumerate() {
            for (i, v) in row.iter().enumerate() {
                wt[i * out + o] = *v;
            }
        }
        let bias = if bias { self.floats(&format!("{name}.bias"), &[out])? } else { Vec::new() };
        Ok(Linear { inp, out, wt, bias })
    }

    fn residual(&self, name: &str, inp: usize, ff: usize, out: usize) -> Result<Residual, String> {
        Ok(Residual {
            hidden: self.linear(&format!("{name}.hidden_layer"), inp, ff, true)?,
            output: self.linear(&format!("{name}.output_layer"), ff, out, true)?,
            residual: self.linear(&format!("{name}.residual_layer"), inp, out, true)?,
        })
    }
}

impl Chronos3 {
    /// Reads the folder with `model.safetensors`. The sizes come from the shapes of the file.
    pub(crate) fn load(dir: &Path) -> Result<Chronos3, String> {
        let st = StDir::open(dir)?;
        let r = Reader(&st);
        let two = |name: &str| -> Result<(usize, usize), String> {
            match r.shape(name)? {
                [a, b] if *a > 0 && *b > 0 => Ok((*a, *b)),
                s => Err(format!("{name} has the shape {s:?}")),
            }
        };
        let one = |name: &str| -> Result<usize, String> {
            match r.shape(name)? {
                [a] if *a > 0 => Ok(*a),
                s => Err(format!("{name} has the shape {s:?}")),
            }
        };
        let (_, d) = two("shared.weight")?;
        let (ff, _) = two("input_patch_embedding.hidden_layer.weight")?;
        let heads = one("encoder.block.0.layer.0.self_attention.logn_gain")?;
        let dk = one("encoder.block.0.layer.0.self_attention.q_norm.weight")?;
        if dk % 2 != 0 {
            return Err(format!("an attention head of {dk} values"));
        }
        let inner = heads * dk;
        let mut layers = Vec::new();
        while st.get(&format!("encoder.block.{}.layer.0.layer_norm.weight", layers.len())).is_some() {
            let b = format!("encoder.block.{}.layer", layers.len());
            layers.push(Layer {
                norm1: r.floats(&format!("{b}.0.layer_norm.weight"), &[d])?,
                q: r.linear(&format!("{b}.0.self_attention.q"), d, inner, false)?,
                k: r.linear(&format!("{b}.0.self_attention.k"), d, inner, false)?,
                v: r.linear(&format!("{b}.0.self_attention.v"), d, inner, false)?,
                o: r.linear(&format!("{b}.0.self_attention.o"), inner, d, false)?,
                q_norm: r.floats(&format!("{b}.0.self_attention.q_norm.weight"), &[dk])?,
                k_norm: r.floats(&format!("{b}.0.self_attention.k_norm.weight"), &[dk])?,
                gain: r.floats(&format!("{b}.0.self_attention.logn_gain"), &[heads])?,
                norm2: r.floats(&format!("{b}.1.layer_norm.weight"), &[d])?,
                group_v: r.linear(&format!("{b}.1.self_attention.v"), d, inner, false)?,
                group_o: r.linear(&format!("{b}.1.self_attention.o"), inner, d, false)?,
                norm3: r.floats(&format!("{b}.2.layer_norm.weight"), &[d])?,
                wi: r.linear(&format!("{b}.2.mlp.wi"), d, ff, false)?,
                wo: r.linear(&format!("{b}.2.mlp.wo"), ff, d, false)?,
            });
        }
        Ok(Chronos3 {
            d,
            heads,
            dk,
            reg: r.floats("shared.weight", &[2, d])?.split_off(d),
            no_text: r.floats("text.sentinel.weight", &[1, d])?,
            patch_in: r.residual("input_patch_embedding", 3 * PATCH, ff, d)?,
            frame: r.residual("frame.mlp", FRAME, ff, d)?,
            layers,
            final_norm: r.floats("encoder.final_layer_norm.weight", &[d])?,
            patch_out: r.residual("output_patch_embedding", d, ff, LEVELS * PATCH)?,
        })
    }

    /// The time attention: queries at the rows `q0..`, keys at the rows in `kept`. `x` is already normed.
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, l: &Layer, x: &[f32], q0: usize, kept: &[usize], cos: &[f32], sin: &[f32], length: f32) -> Vec<f32> {
        let (dk, heads, half) = (self.dk, self.heads, self.dk / 2);
        let inner = heads * dk;
        let mut q = l.q.run(&x[q0 * self.d..]);
        let mut k = l.k.run(x);
        let v = l.v.run(x);
        rms(&mut q, &l.q_norm);
        rms(&mut k, &l.k_norm);
        // turns the pair (i, i + half) of a head by the angle of the row
        let turn = |m: &mut [f32], first_row: usize| {
            for (r, row) in m.chunks_exact_mut(inner).enumerate() {
                let at = (first_row + r) * half;
                let (c, s) = (&cos[at..at + half], &sin[at..at + half]);
                for head in row.chunks_exact_mut(dk) {
                    let (a, b) = head.split_at_mut(half);
                    for i in 0..half {
                        let (x1, x2) = (a[i], b[i]);
                        a[i] = x1 * c[i] - x2 * s[i];
                        b[i] = x2 * c[i] + x1 * s[i];
                    }
                }
            }
        };
        for row in q.chunks_exact_mut(inner) {
            for (head, g) in row.chunks_exact_mut(dk).zip(&l.gain) {
                head.iter_mut().for_each(|a| *a *= g * length);
            }
        }
        turn(&mut q, q0);
        turn(&mut k, 0);
        let mut ctx = vec![0f32; q.len()];
        ctx.par_chunks_mut(inner).zip(q.par_chunks(inner)).for_each(|(out, qr)| {
            let mut sc = vec![0f32; kept.len()];
            for h in 0..heads {
                let span = h * dk..(h + 1) * dk;
                let qh = &qr[span.clone()];
                let mut max = f32::NEG_INFINITY;
                for (s, &j) in sc.iter_mut().zip(kept) {
                    *s = dot_f32(qh, &k[j * inner..][span.clone()]);
                    max = max.max(*s);
                }
                let mut sum = 0f64;
                for s in &mut sc {
                    *s = (*s - max).exp();
                    sum += f64::from(*s);
                }
                let inv = (1.0 / sum) as f32;
                let o = &mut out[span.clone()];
                for (s, &j) in sc.iter().zip(kept) {
                    let p = s * inv;
                    o.iter_mut().zip(&v[j * inner..][span.clone()]).for_each(|(a, b)| *a += p * b);
                }
            }
        });
        l.o.run(&ctx)
    }

    /// The forecast of the next `patches * PATCH` steps, level by level (`LEVELS x steps`), in the units of the series. A missing value is NaN.
    pub(crate) fn forward(&self, ctx: &[f64], patches: usize, cancel: &AtomicBool) -> Result<Vec<f64>, String> {
        if patches == 0 || patches > MAX_PATCHES {
            return Err(format!("a forecast of {patches} patches"));
        }
        let d = self.d;
        let ctx = &ctx[ctx.len().saturating_sub(MAX_CONTEXT)..];
        let (loc, scale) = loc_scale(ctx);
        let past = ctx.len().div_ceil(PATCH);
        let pad = past * PATCH - ctx.len();
        // time, values, "this value is known" for every patch; the future has only the time
        let mut feats = vec![0f32; (past + patches) * 3 * PATCH];
        let mut seen = vec![false; past];
        for (p, f) in feats.chunks_exact_mut(3 * PATCH).enumerate() {
            for i in 0..PATCH {
                let at = p * PATCH + i;
                f[i] = ((at as f64 - (past * PATCH) as f64) / TIME_SCALE) as f32;
                if p < past && at >= pad {
                    let v = ctx[at - pad];
                    if v.is_finite() {
                        f[PATCH + i] = ((v - loc) / scale).asinh() as f32;
                        f[2 * PATCH + i] = 1.0;
                        seen[p] = true;
                    } else if plant(4) {
                        f[2 * PATCH + i] = 1.0;
                        seen[p] = true;
                    }
                }
            }
        }
        let first = seen.iter().position(|s| *s).ok_or("the series has no value")?;
        let emb = self.patch_in.run(&feats);
        let rows = PREFIX + past + 1 + patches;
        let mut x = Vec::with_capacity(rows * d);
        x.extend_from_slice(&self.no_text);
        x.extend_from_slice(&self.no_text);
        x.extend(self.frame.run(&frame_features(ctx, loc, scale)));
        x.extend_from_slice(&emb[..past * d]);
        x.extend_from_slice(&self.reg);
        x.extend_from_slice(&emb[past * d..]);

        let kept: Vec<usize> = (0..rows).filter(|&r| r < PREFIX || r >= PREFIX + past || seen[r - PREFIX]).collect();
        // the prefix sits one position before the first known patch
        let anchor = if plant(3) { 0.0 } else { first as f64 - 1.0 };
        let half = self.dk / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(rows * half), Vec::with_capacity(rows * half));
        for r in 0..rows {
            let pos = if r < PREFIX { anchor } else { (r - PREFIX) as f64 };
            for i in 0..half {
                // only the even pairs turn with the time (the odd ones belong to the attention between series)
                let speed = if i % 2 == 0 || plant(2) { THETA.powf(-((2 * i) as f64) / self.dk as f64) } else { 0.0 };
                cos.push((pos * speed).cos() as f32);
                sin.push((pos * speed).sin() as f32);
            }
        }
        // the forecast tokens do not count as length
        let counted = kept.iter().filter(|&&r| r < rows - patches).count().max(1);
        let length = if plant(1) { 1.0 } else { (1.0 + (counted as f64 / LOGN_REF).ln() / LOGN_REF.ln()) as f32 };

        for (i, l) in self.layers.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(coded("err_cancelled", &[], "Cancelled."));
            }
            // the last layer is needed only at the forecast tokens
            let q0 = if i + 1 == self.layers.len() { rows - patches } else { 0 };
            let a = self.attend(l, &normed(&x, &l.norm1), q0, &kept, &cos, &sin, length);
            x.drain(..q0 * d);
            add(&mut x, &a);
            let g = l.group_o.run(&l.group_v.run(&normed(&x, &l.norm2)));
            add(&mut x, &g);
            let mut h = l.wi.run(&normed(&x, &l.norm3));
            silu(&mut h);
            add(&mut x, &l.wo.run(&h));
        }
        rms(&mut x, &self.final_norm);
        let raw = self.patch_out.run(&x);

        let (steps, gaps) = (patches * PATCH, gaps());
        let mut out = vec![0f64; LEVELS * steps];
        for s in 0..steps {
            let (n, p) = (s / PATCH, s % PATCH);
            let cell = |q: usize| f64::from(raw[n * LEVELS * PATCH + q * PATCH + p]);
            let grow = |q: usize| {
                let v = cell(q);
                (if v > 20.0 { v } else { v.exp().ln_1p() }) * gaps[q]
            };
            let mut z = [0f64; LEVELS];
            z[MEDIAN] = cell(MEDIAN);
            for q in MEDIAN + 1..LEVELS {
                z[q] = z[q - 1] + grow(q);
            }
            for q in (0..MEDIAN).rev() {
                z[q] = z[q + 1] - grow(q);
            }
            let mut floor = f64::NEG_INFINITY;
            for (q, v) in z.into_iter().enumerate() {
                floor = floor.max(v.sinh() * scale + loc);
                out[q * steps + s] = floor;
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("the model gave a number that is too large".to_string());
        }
        Ok(out)
    }
}

impl Forecaster for Chronos3 {
    fn quantiles(&self, ctx: &[f64], steps: usize, cancel: &AtomicBool) -> Result<Vec<f64>, String> {
        let patches = steps.div_ceil(PATCH);
        let full = patches * PATCH;
        let v = self.forward(ctx, patches, cancel)?;
        Ok(v.chunks_exact(full).flat_map(|row| &row[..steps]).copied().collect())
    }
}
