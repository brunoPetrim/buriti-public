//! The encoder of TinyASR: the convolutional front (`encoder_embed`) and the Zipformer2 stacks, for a whole piece of audio at once
//! (every frame sees the whole piece: no chunks, no caches, no mask).
//!
//! Written from the library's `src/model.rs` (dkaraush/tinyasr, Apache 2.0, commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84), which
//! follows the Zipformer2 of icefall (`zipformer.py`, `scaling.py`, `subsampling.py`; Apache 2.0). Activations are rows of channels,
//! `t x channels`; an image is `time x frequency x channels`. Weights are f32 (`tzf.rs` expands them) and every product is
//! `quant::dot_f32` or a plain loop: no kernel chosen at run time, nothing specific to one processor.

use rayon::prelude::*;

use crate::native::quant::dot_f32;

use super::{fbank::BINS, plant, tzf::Tzf};

/// Fewer feature frames than this give no output (the library's own limit).
pub(super) const MIN_FRAMES: usize = 16;
/// Width in frequency after the three convolutions of the front: 80 bands -> 80 -> 39 -> 19.
const FW: usize = 19;

/// `y = W x + b` for rows of `k` values; `W` is `n x k` as PyTorch stores a Linear.
pub(super) struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

impl Linear {
    /// `name.weight` (`n` rows when given, any number otherwise, by `k`) and, with `bias`, `name.bias`.
    pub fn load(f: &mut Tzf, name: &str, bias: bool, n: Option<usize>, k: usize) -> Result<Linear, String> {
        let (n, w) = f.rows(&format!("{name}.weight"), n, k)?;
        let b = if bias { f.vec(&format!("{name}.bias"), n)? } else { Vec::new() };
        Ok(Linear { w, b, n, k })
    }

    #[inline]
    fn one(&self, x: &[f32], j: usize) -> f32 {
        dot_f32(&self.w[j * self.k..(j + 1) * self.k], x) + self.b.get(j).copied().unwrap_or(0.0)
    }

    /// One row, on the calling thread.
    pub fn row(&self, x: &[f32], out: &mut [f32]) {
        debug_assert!(x.len() == self.k && out.len() == self.n);
        out.iter_mut().enumerate().for_each(|(j, o)| *o = self.one(x, j));
    }

    /// `m` rows.
    pub fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        let (n, k) = (self.n, self.k);
        assert_eq!(x.len(), m * k, "a linear layer was given rows of the wrong width");
        let mut out = vec![0f32; m * n];
        if m < 4 {
            // few rows (the search): the outputs are the work to share
            for (o, xr) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
                o.par_chunks_mut(64).enumerate().for_each(|(blk, o)| o.iter_mut().enumerate().for_each(|(j, o)| *o = self.one(xr, blk * 64 + j)));
            }
        } else {
            out.par_chunks_mut(n).zip(x.par_chunks(k)).for_each(|(o, xr)| self.row(xr, o));
        }
        out
    }
}

/// log(1 + e^x) without overflow.
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn swoosh(x: &mut [f32], shift: f32, c: f32) {
    x.iter_mut().for_each(|v| *v = softplus(*v - shift) - 0.08 * *v - c);
}

/// SwooshL: log(1 + e^(x - 4)) - 0.08 x - 0.035.
pub(super) fn swoosh_l(x: &mut [f32]) {
    if plant(10) {
        swoosh(x, 1.0, 0.313_261_7)
    } else {
        swoosh(x, 4.0, 0.035)
    }
}

/// SwooshR: log(1 + e^(x - 1)) - 0.08 x - 0.313261687.
pub(super) fn swoosh_r(x: &mut [f32]) {
    if plant(10) {
        swoosh(x, 4.0, 0.035)
    } else {
        swoosh(x, 1.0, 0.313_261_7)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// y += w * x, value by value.
fn axpy(y: &mut [f32], w: &[f32], x: &[f32]) {
    for ((y, w), x) in y.iter_mut().zip(w).zip(x) {
        *y += w * x;
    }
}

/// `rows x cols` into `cols x rows`.
fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = x[r * cols + c];
        }
    }
    t
}

pub(super) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// BiasNorm: every row times `exp(log_scale) / rms(row - bias)`.
pub(super) struct BiasNorm {
    bias: Vec<f32>,
    scale: f32,
}

impl BiasNorm {
    pub fn load(f: &mut Tzf, name: &str, dim: usize) -> Result<BiasNorm, String> {
        Ok(BiasNorm { bias: f.vec(&format!("{name}.bias"), dim)?, scale: f.scalar(&format!("{name}.log_scale"))?.exp() })
    }

    pub fn apply(&self, x: &mut [f32]) {
        let d = self.bias.len();
        for row in x.chunks_exact_mut(d) {
            let ms = row.iter().zip(&self.bias).map(|(v, b)| (v - b) * (v - b)).sum::<f32>() / d as f32;
            let s = self.scale / ms.sqrt();
            if plant(11) {
                row.iter_mut().zip(&self.bias).for_each(|(v, b)| *v = (*v - b) * s);
            } else {
                row.iter_mut().for_each(|v| *v *= s);
            }
        }
    }
}

/// The bypass of a layer or of a stack: `orig + (x - orig) * scale` for every channel, into `x`.
pub(super) fn bypass(orig: &[f32], x: &mut [f32], scale: &[f32]) {
    let d = scale.len();
    let wrong = plant(12);
    for (xr, or) in x.chunks_exact_mut(d).zip(orig.chunks_exact(d)) {
        for ((v, o), s) in xr.iter_mut().zip(or).zip(scale) {
            *v = if wrong { *v + (o - *v) * s } else { o + (*v - o) * s };
        }
    }
}

/// The encoding of the relative position `v` (CompactRelPositionalEncoding of icefall): the position is squeezed by a logarithm
/// and an arc tangent into an angle, whose first `dim / 2` multiples give a cosine and a sine each; the last value is 1.
pub(super) fn rel_pe(v: f32, dim: usize, out: &mut [f32]) {
    let cl = (dim as f32).sqrt();
    let squeezed = cl * v.signum() * ((v.abs() + cl).ln() - cl.ln());
    let angle = (squeezed / (dim as f32 / (2.0 * std::f32::consts::PI))).atan();
    for f in 0..dim / 2 {
        let (s, c) = (angle * (f + 1) as f32).sin_cos();
        out[2 * f] = c;
        out[2 * f + 1] = s;
    }
    out[dim - 1] = 1.0;
}

/// The encodings of the relative positions `-(t - 1) ..= t - 1`, one row of `dim` each.
pub(super) fn rel_table(t: usize, dim: usize) -> Vec<f32> {
    let mut pe = vec![0f32; (2 * t - 1) * dim];
    for (n, row) in pe.chunks_exact_mut(dim).enumerate() {
        rel_pe(n as f32 - (t - 1) as f32, dim, row);
    }
    pe
}

pub(super) struct FeedForward {
    inp: Linear,
    out: Linear,
}

impl FeedForward {
    pub fn load(f: &mut Tzf, name: &str, dim: usize) -> Result<FeedForward, String> {
        let inp = Linear::load(f, &format!("{name}.in_proj"), true, None, dim)?;
        let out = Linear::load(f, &format!("{name}.out_proj"), true, Some(dim), inp.n)?;
        Ok(FeedForward { inp, out })
    }

    /// x += out(SwooshL(in(x))).
    pub fn add_to(&self, x: &mut [f32], t: usize) {
        let mut h = self.inp.apply(x, t);
        swoosh_l(&mut h);
        add(x, &self.out.apply(&h, t));
    }
}

/// The attention weights of a layer, computed once and used by its two self-attentions and (the first head) by its nonlinear
/// attention.
pub(super) struct AttnWeights {
    in_proj: Linear,
    pos: Linear,
    pub heads: usize,
    qd: usize,
    pd: usize,
}

impl AttnWeights {
    pub fn load(f: &mut Tzf, name: &str, s: Sizes) -> Result<AttnWeights, String> {
        Ok(AttnWeights {
            in_proj: Linear::load(f, &format!("{name}.in_proj"), true, Some(2 * s.heads * s.qd + s.heads * s.pd), s.dim)?,
            pos: Linear::load(f, &format!("{name}.linear_pos"), false, Some(s.heads * s.pd), s.pos_dim)?,
            heads: s.heads,
            qd: s.qd,
            pd: s.pd,
        })
    }

    /// `heads x t x t`: for head h, query i and key j, the softmax over j of `q_i . k_j + p_i . pos(j - i)`. `pe`: `rel_table(t, ..)`.
    pub fn apply(&self, x: &[f32], t: usize, pe: &[f32]) -> Vec<f32> {
        let (h, qd, pd) = (self.heads, self.qd, self.pd);
        let y = self.in_proj.apply(x, t);
        let w = self.in_proj.n;
        let qdim = h * qd;
        // the projected encodings: row n is the relative position n - (t - 1)
        let p = self.pos.apply(pe, 2 * t - 1);
        let mut out = vec![0f32; h * t * t];
        let flipped = plant(13);
        out.par_chunks_mut(t).enumerate().for_each(|(at, row)| {
            let (hh, i) = (at / t, at % t);
            let q = &y[i * w + hh * qd..][..qd];
            let pq = &y[i * w + 2 * qdim + hh * pd..][..pd];
            for (j, r) in row.iter_mut().enumerate() {
                let n = if flipped { t - 1 + i - j } else { t - 1 + j - i };
                *r = dot_f32(q, &y[j * w + qdim + hh * qd..][..qd]) + pq.iter().zip(&p[n * h * pd + hh * pd..][..pd]).map(|(a, b)| a * b).sum::<f32>();
            }
            softmax(row);
        });
        out
    }
}

/// out (`t x heads * d`): for each head, the weights (`t x t`) times that head's part of the values (`t x heads * d`).
fn weighted(wts: &[f32], heads: usize, t: usize, v: &[f32], d: usize) -> Vec<f32> {
    let width = heads * d;
    let mut out = vec![0f32; t * width];
    out.par_chunks_mut(width).enumerate().for_each(|(i, o)| {
        for hh in 0..heads {
            let acc = &mut o[hh * d..(hh + 1) * d];
            for (j, &a) in wts[(hh * t + i) * t..][..t].iter().enumerate() {
                let src = &v[j * width + hh * d..][..d];
                acc.iter_mut().zip(src).for_each(|(o, s)| *o += a * s);
            }
        }
    });
    out
}

pub(super) struct SelfAttn {
    inp: Linear,
    out: Linear,
    heads: usize,
}

impl SelfAttn {
    pub fn load(f: &mut Tzf, name: &str, dim: usize, heads: usize) -> Result<SelfAttn, String> {
        let inp = Linear::load(f, &format!("{name}.in_proj"), true, None, dim)?;
        if inp.n % heads != 0 {
            return Err(format!("{name}: {} values do not divide into {heads} heads", inp.n));
        }
        let out = Linear::load(f, &format!("{name}.out_proj"), true, Some(dim), inp.n)?;
        Ok(SelfAttn { inp, out, heads })
    }

    /// x += out(weights . in(x)).
    pub fn add_to(&self, x: &mut [f32], t: usize, wts: &[f32]) {
        let v = self.inp.apply(x, t);
        let o = weighted(wts, self.heads, t, &v, self.inp.n / self.heads);
        add(x, &self.out.apply(&o, t));
    }
}

pub(super) struct NonlinAttn {
    inp: Linear,
    out: Linear,
    hid: usize,
}

impl NonlinAttn {
    pub fn load(f: &mut Tzf, name: &str, dim: usize) -> Result<NonlinAttn, String> {
        let hid = 3 * dim / 4;
        Ok(NonlinAttn { inp: Linear::load(f, &format!("{name}.in_proj"), true, Some(3 * hid), dim)?, out: Linear::load(f, &format!("{name}.out_proj"), true, Some(dim), hid)?, hid })
    }

    /// x += out((weights of head 0 . (b * tanh(a))) * c), where in(x) = a | b | c.
    pub fn add_to(&self, x: &mut [f32], t: usize, wts: &[f32], heads: usize) {
        let hid = self.hid;
        let z = self.inp.apply(x, t);
        let mut gated = vec![0f32; t * hid];
        for (row, z) in gated.chunks_exact_mut(hid).zip(z.chunks_exact(3 * hid)) {
            for c in 0..hid {
                row[c] = z[hid + c] * z[c].tanh();
            }
        }
        let head = if plant(14) { heads - 1 } else { 0 };
        let mut o = weighted(&wts[head * t * t..(head + 1) * t * t], 1, t, &gated, hid);
        for (row, z) in o.chunks_exact_mut(hid).zip(z.chunks_exact(3 * hid)) {
            row.iter_mut().zip(&z[2 * hid..]).for_each(|(v, z)| *v *= z);
        }
        add(x, &self.out.apply(&o, t));
    }
}

/// The convolution module: a gate, a depthwise convolution in two parts and a projection. The causal part reads the frame and
/// the `kernel / 2` before it; the other part is centred and, at both ends of the piece, scaled by learned edge factors.
pub(super) struct Conv {
    inp: Linear,
    /// tap major (`tap x dim`): the inner loops run over the channels
    causal_w: Vec<f32>,
    causal_b: Vec<f32>,
    centred_w: Vec<f32>,
    centred_b: Vec<f32>,
    /// `2 x kernel x dim`: the factors of the left edge, then of the right edge
    edge: Vec<f32>,
    out: Linear,
    dim: usize,
    kernel: usize,
}

impl Conv {
    pub fn load(f: &mut Tzf, name: &str, dim: usize, kernel: usize) -> Result<Conv, String> {
        let half = kernel / 2 + 1;
        let q = |x: &str| format!("{name}.{x}");
        let sc = f.vec(&q("depthwise_conv.chunkwise_conv_scale"), 2 * dim * kernel)?;
        let (left, right) = sc.split_at(dim * kernel);
        let mut edge = transpose(left, dim, kernel);
        edge.extend(transpose(right, dim, kernel));
        Ok(Conv {
            inp: Linear::load(f, &q("in_proj"), true, Some(2 * dim), dim)?,
            causal_w: transpose(&f.vec(&q("depthwise_conv.causal_conv.weight"), dim * half)?, dim, half),
            causal_b: f.vec(&q("depthwise_conv.causal_conv.bias"), dim)?,
            centred_w: transpose(&f.vec(&q("depthwise_conv.chunkwise_conv.weight"), dim * kernel)?, dim, kernel),
            centred_b: f.vec(&q("depthwise_conv.chunkwise_conv.bias"), dim)?,
            edge,
            out: Linear::load(f, &q("out_proj"), true, Some(dim), dim)?,
            dim,
            kernel,
        })
    }

    /// x += out(SwooshR(depthwise(gate(in(x))))).
    pub fn add_to(&self, x: &mut [f32], t: usize) {
        let (d, k) = (self.dim, self.kernel);
        let lp = k / 2;
        let z = self.inp.apply(x, t);
        let mut g = vec![0f32; t * d];
        for (row, z) in g.chunks_exact_mut(d).zip(z.chunks_exact(2 * d)) {
            for c in 0..d {
                row[c] = z[c] * sigmoid(z[d + c]);
            }
        }
        let (future, swapped) = (plant(16), plant(15));
        let mut y = vec![0f32; t * d];
        y.par_chunks_mut(d).enumerate().for_each(|(i, a)| {
            // the causal part: tap u reads frame i + u - lp (nothing before the start)
            a.copy_from_slice(&self.causal_b);
            for u in 0..=lp {
                let src = if future { Some(i + lp - u).filter(|&s| s < t) } else { (i + u).checked_sub(lp) };
                if let Some(s) = src {
                    axpy(a, &self.causal_w[u * d..(u + 1) * d], &g[s * d..(s + 1) * d]);
                }
            }
            // the centred part: tap u reads frame i + u - lp (nothing outside the piece)
            let mut b = self.centred_b.clone();
            for u in 0..k {
                if let Some(s) = (i + u).checked_sub(lp).filter(|&s| s < t) {
                    axpy(&mut b, &self.centred_w[u * d..(u + 1) * d], &g[s * d..(s + 1) * d]);
                }
            }
            // its edge factors: the first `kernel` frames have a left one, the last `kernel` frames a right one (a piece
            // shorter than the kernel uses the first and the last columns of the two tables)
            let (l, r) = if t < k { (Some(i), Some(k - t + i)) } else { ((i < k).then_some(i), (i + k >= t).then(|| i + k - t)) };
            let (l, r) = if swapped { (l.map(|j| k + j), r) } else { (l, r.map(|j| k + j)) };
            for c in 0..d {
                let mut e = 1.0;
                if let Some(j) = l {
                    e += self.edge[j * d + c];
                }
                if let Some(j) = r {
                    e += self.edge[j * d + c];
                }
                a[c] += b[c] * e;
            }
        });
        swoosh_r(&mut y);
        add(x, &self.out.apply(&y, t));
    }
}

pub(super) struct Layer {
    attn: AttnWeights,
    ff1: FeedForward,
    ff2: FeedForward,
    ff3: FeedForward,
    nonlin: NonlinAttn,
    sa1: SelfAttn,
    sa2: SelfAttn,
    conv1: Conv,
    conv2: Conv,
    norm: BiasNorm,
    bypass: Vec<f32>,
    bypass_mid: Vec<f32>,
}

/// The sizes of the layers of one stack.
#[derive(Clone, Copy)]
pub(super) struct Sizes {
    pub dim: usize,
    pub heads: usize,
    pub qd: usize,
    pub pd: usize,
    pub kernel: usize,
    pub pos_dim: usize,
}

impl Layer {
    pub fn load(f: &mut Tzf, p: &str, s: Sizes) -> Result<Layer, String> {
        let Sizes { dim, heads, kernel, .. } = s;
        let q = |x: &str| format!("{p}.{x}");
        Ok(Layer {
            attn: AttnWeights::load(f, &q("self_attn_weights"), s)?,
            ff1: FeedForward::load(f, &q("feed_forward1"), dim)?,
            ff2: FeedForward::load(f, &q("feed_forward2"), dim)?,
            ff3: FeedForward::load(f, &q("feed_forward3"), dim)?,
            nonlin: NonlinAttn::load(f, &q("nonlin_attention"), dim)?,
            sa1: SelfAttn::load(f, &q("self_attn1"), dim, heads)?,
            sa2: SelfAttn::load(f, &q("self_attn2"), dim, heads)?,
            conv1: Conv::load(f, &q("conv_module1"), dim, kernel)?,
            conv2: Conv::load(f, &q("conv_module2"), dim, kernel)?,
            norm: BiasNorm::load(f, &q("norm"), dim)?,
            bypass: f.vec(&q("bypass.bypass_scale"), dim)?,
            bypass_mid: f.vec(&q("bypass_mid.bypass_scale"), dim)?,
        })
    }

    /// One layer over `t` rows; `pe`: `rel_table(t, pos_dim)`.
    pub fn forward(&self, x: &mut Vec<f32>, t: usize, pe: &[f32]) {
        let orig = x.clone();
        let w = self.attn.apply(x, t, pe);
        self.ff1.add_to(x, t);
        self.nonlin.add_to(x, t, &w, self.attn.heads);
        self.sa1.add_to(x, t, &w);
        self.conv1.add_to(x, t);
        self.ff2.add_to(x, t);
        bypass(&orig, x, &self.bypass_mid);
        self.sa2.add_to(x, t, &w);
        self.conv2.add_to(x, t);
        self.ff3.add_to(x, t);
        self.norm.apply(x);
        bypass(&orig, x, &self.bypass);
    }
}

/// SimpleDownsample: every `w.len()` rows become their weighted sum; past the end the last row is repeated.
pub(super) fn downsample(x: &[f32], t: usize, d: usize, w: &[f32]) -> (Vec<f32>, usize) {
    let ds = w.len();
    let dt = t.div_ceil(ds);
    let mut out = vec![0f32; dt * d];
    for i in 0..dt {
        for (k, wk) in w.iter().enumerate() {
            let s = i * ds + k;
            if s >= t && plant(17) {
                continue;
            }
            let s = s.min(t - 1);
            out[i * d..(i + 1) * d].iter_mut().zip(&x[s * d..(s + 1) * d]).for_each(|(o, v)| *o += wk * v);
        }
    }
    (out, dt)
}

/// Each row repeated `ds` times, the first `t` rows kept.
pub(super) fn upsample(y: &[f32], dt: usize, d: usize, ds: usize, t: usize) -> Vec<f32> {
    let mut up = vec![0f32; t * d];
    for i in 0..t {
        let s = if plant(18) { ((i + 1) / ds).min(dt - 1) } else { i / ds };
        up[i * d..(i + 1) * d].copy_from_slice(&y[s * d..(s + 1) * d]);
    }
    up
}

pub(super) struct Stack {
    layers: Vec<Layer>,
    pub dim: usize,
    ds: usize,
    /// softmax of the bias of the downsampling (empty when the stack runs at the full rate)
    down: Vec<f32>,
    combine: Vec<f32>,
}

impl Stack {
    /// x: `t x dim`, at 50 frames a second.
    pub fn forward(&self, x: &mut Vec<f32>, t: usize, pos_dim: usize) {
        if self.ds == 1 {
            let pe = rel_table(t, pos_dim);
            self.layers.iter().for_each(|l| l.forward(x, t, &pe));
            return;
        }
        let (mut y, dt) = downsample(x, t, self.dim, &self.down);
        let pe = rel_table(dt, pos_dim);
        self.layers.iter().for_each(|l| l.forward(&mut y, dt, &pe));
        let mut up = upsample(&y, dt, self.dim, self.ds, t);
        bypass(x, &mut up, &self.combine);
        *x = up;
    }
}

/// The front: three 3 x 3 convolutions, a ConvNeXt block, a projection to the width of the first stack and a BiasNorm.
struct Embed {
    conv: [(Vec<f32>, Vec<f32>); 3],
    /// channels after each convolution
    ch: [usize; 3],
    /// `49 x channels`, tap major
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pw1: Linear,
    pw2: Linear,
    out: Linear,
    norm: BiasNorm,
}

/// A 3 x 3 convolution of an image (`t x f x cin`, channels last) followed by SwooshR: no padding in time, `pf` in frequency, the
/// strides `st` and `sf`. `w`: `cout x cin x 3 x 3` as PyTorch stores it (the first 3 is time).
#[allow(clippy::too_many_arguments)]
fn conv3(x: &[f32], t: usize, f: usize, cin: usize, w: &[f32], b: &[f32], st: usize, sf: usize, pf: usize) -> (Vec<f32>, usize, usize) {
    let cout = b.len();
    let (to, fo) = ((t - 3) / st + 1, (f + 2 * pf - 3) / sf + 1);
    let mut y = vec![0f32; to * fo * cout];
    y.par_chunks_mut(fo * cout).enumerate().for_each(|(i, row)| {
        let mut col = vec![0f32; cin * 9];
        for j in 0..fo {
            for a in 0..3 {
                for bb in 0..3 {
                    let tt = i * st + a;
                    let ff = (j * sf + bb).checked_sub(pf).filter(|&v| v < f);
                    for ci in 0..cin {
                        col[ci * 9 + a * 3 + bb] = ff.map_or(0.0, |ff| x[(tt * f + ff) * cin + ci]);
                    }
                }
            }
            for (o, out) in row[j * cout..(j + 1) * cout].iter_mut().enumerate() {
                *out = dot_f32(&w[o * cin * 9..(o + 1) * cin * 9], &col) + b[o];
            }
        }
    });
    swoosh_r(&mut y);
    (y, to, fo)
}

impl Embed {
    fn load(f: &mut Tzf, d0: usize) -> Result<Embed, String> {
        let mut conv = |name: &str, cin: usize| -> Result<(Vec<f32>, Vec<f32>), String> {
            let (n, w) = f.rows(&format!("{name}.weight"), None, cin * 9)?;
            Ok((w, f.vec(&format!("{name}.bias"), n)?))
        };
        let c0 = conv("encoder_embed.conv.0", 1)?;
        let c1 = conv("encoder_embed.conv.4", c0.1.len())?;
        let c2 = conv("encoder_embed.conv.7", c1.1.len())?;
        let ch = [c0.1.len(), c1.1.len(), c2.1.len()];
        let c = ch[2];
        let pw1 = Linear::load(f, "encoder_embed.convnext.pointwise_conv1", true, None, c)?;
        Ok(Embed {
            conv: [c0, c1, c2],
            ch,
            dw_w: transpose(&f.vec("encoder_embed.convnext.depthwise_conv.weight", c * 49)?, c, 49),
            dw_b: f.vec("encoder_embed.convnext.depthwise_conv.bias", c)?,
            pw2: Linear::load(f, "encoder_embed.convnext.pointwise_conv2", true, Some(c), pw1.n)?,
            pw1,
            out: Linear::load(f, "encoder_embed.out", true, Some(d0), c * FW)?,
            norm: BiasNorm::load(f, "encoder_embed.out_norm", d0)?,
        })
    }

    /// Features (`t x 80`) to `t' x d0`, with `t' = (t - 7) / 2`.
    fn forward(&self, feats: &[f32], t: usize) -> (Vec<f32>, usize) {
        let c = self.ch[2];
        let (x, t, f) = conv3(feats, t, BINS, 1, &self.conv[0].0, &self.conv[0].1, 1, 1, 1);
        let (x, t, f) = conv3(&x, t, f, self.ch[0], &self.conv[1].0, &self.conv[1].1, 2, 2, 0);
        let (x, t, f) = conv3(&x, t, f, self.ch[1], &self.conv[2].0, &self.conv[2].1, 1, 2, 0);
        assert_eq!(f, FW, "the front of the encoder did not end with {FW} bands");
        // ConvNeXt: a 7 x 7 depthwise convolution (zeros around the image), two pointwise layers with SwooshL between them, and
        // the image itself added back; then the projection, which reads each frame as PyTorch flattens it (channel, band)
        let mut e = vec![0f32; t * self.out.n];
        let swapped = plant(28);
        e.par_chunks_mut(self.out.n).enumerate().for_each(|(i, er)| {
            let mut flat = vec![0f32; c * FW];
            let (mut acc, mut h, mut z) = (vec![0f32; c], vec![0f32; self.pw1.n], vec![0f32; c]);
            for band in 0..FW {
                acc.copy_from_slice(&self.dw_b);
                for dt in 0..7 {
                    let Some(tt) = (i + dt).checked_sub(3).filter(|&v| v < t) else { continue };
                    for df in 0..7 {
                        let Some(ff) = (band + df).checked_sub(3).filter(|&v| v < FW) else { continue };
                        axpy(&mut acc, &self.dw_w[(dt * 7 + df) * c..][..c], &x[(tt * FW + ff) * c..][..c]);
                    }
                }
                self.pw1.row(&acc, &mut h);
                swoosh_l(&mut h);
                self.pw2.row(&h, &mut z);
                add(&mut z, &x[(i * FW + band) * c..][..c]);
                for (ci, v) in z.iter().enumerate() {
                    flat[if swapped { band * c + ci } else { ci * FW + band }] = *v;
                }
            }
            self.out.row(&flat, er);
        });
        self.norm.apply(&mut e);
        (e, t)
    }
}

pub(super) struct Encoder {
    embed: Embed,
    stacks: Vec<Stack>,
    /// softmax of the bias of the last downsampling (to 25 frames a second)
    out_down: Vec<f32>,
    pos_dim: usize,
    /// one vector for each language, added to every frame after the front
    lang: Vec<Vec<f32>>,
    /// the width of the output: that of the widest stack
    pub dim: usize,
}

impl Encoder {
    pub fn load(f: &mut Tzf, n_langs: usize) -> Result<Encoder, String> {
        let ns = f.setting("n_stacks", 1, 16)?;
        let pos_dim = f.setting("pos_dim", 2, 1024)?;
        let mut stacks = Vec::new();
        for s in 0..ns {
            let g = |f: &Tzf, k: &str, lo: usize, hi: usize| f.setting(&format!("{k}.{s}"), lo, hi);
            let dim = g(f, "encoder_dim", 4, 4096)?;
            let layers = g(f, "num_encoder_layers", 1, 64)?;
            let ds = g(f, "downsampling_factor", 1, 64)?;
            let sizes = Sizes { dim, heads: g(f, "num_heads", 1, 64)?, qd: g(f, "query_head_dim", 1, 1024)?, pd: g(f, "pos_head_dim", 1, 1024)?, kernel: g(f, "cnn_module_kernel", 1, 255)?, pos_dim };
            if sizes.kernel % 2 == 0 {
                return Err(format!("the convolution kernel of stack {s} is even ({})", sizes.kernel));
            }
            let base = format!("encoder.encoders.{s}{}", if ds == 1 { "" } else { ".encoder" });
            let layers = (0..layers).map(|l| Layer::load(f, &format!("{base}.layers.{l}"), sizes)).collect::<Result<Vec<_>, _>>()?;
            let (down, combine) = if ds == 1 {
                (Vec::new(), Vec::new())
            } else {
                let mut down = f.vec(&format!("encoder.encoders.{s}.downsample.bias"), ds)?;
                softmax(&mut down);
                (down, f.vec(&format!("encoder.encoders.{s}.out_combiner.bypass_scale"), dim)?)
            };
            stacks.push(Stack { layers, dim, ds, down, combine });
        }
        let d0 = stacks[0].dim;
        let dim = stacks.iter().map(|s| s.dim).max().unwrap_or(d0);
        let mut out_down = f.take("encoder.downsample_output.bias")?.data;
        if out_down.is_empty() || out_down.len() > 64 {
            return Err("the last downsampling of the encoder has an unexpected size".to_string());
        }
        softmax(&mut out_down);
        let embed = Embed::load(f, d0)?;
        let (rows, le) = f.rows("lang_embed.weight", None, d0)?;
        if rows < n_langs {
            return Err(format!("the model file names {n_langs} languages and has vectors for {rows}"));
        }
        let lang = (0..n_langs).map(|k| le[k * d0..(k + 1) * d0].to_vec()).collect();
        Ok(Encoder { embed, stacks, out_down, pos_dim, lang, dim })
    }

    pub fn stacks(&self) -> usize {
        self.stacks.len()
    }

    /// The front and the vector of the language: features (`t x 80`, `t >= MIN_FRAMES`) to rows of the first stack's width.
    pub fn embed(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {
        assert!(t >= MIN_FRAMES && feats.len() == t * BINS && lang < self.lang.len());
        let (mut e, t) = self.embed.forward(feats, t);
        if !plant(29) {
            let lv = &self.lang[lang];
            e.chunks_exact_mut(lv.len()).for_each(|r| add(r, lv));
        }
        (e, t)
    }

    /// Stack `s` on the output of the stack before it (`x`, `t` rows of `width` values): the channels are cut or completed with
    /// zeros to the width of this stack first. Returns its output.
    pub fn stack(&self, s: usize, x: &[f32], width: usize, t: usize) -> Vec<f32> {
        let st = &self.stacks[s];
        let mut y = vec![0f32; t * st.dim];
        let m = st.dim.min(width);
        for i in 0..t {
            y[i * st.dim..i * st.dim + m].copy_from_slice(&x[i * width..i * width + m]);
        }
        st.forward(&mut y, t, self.pos_dim);
        y
    }

    /// The output of the encoder from the outputs of all stacks: the last one, completed with the channels that earlier, wider
    /// stacks have beyond it, at half the frame rate. Returns the rows (`dim` wide) and their number.
    pub fn combine(&self, outs: &[Vec<f32>], t: usize) -> (Vec<f32>, usize) {
        let last = self.stacks.len() - 1;
        let mut parts = vec![(last, 0, self.stacks[last].dim)];
        let mut have = self.stacks[last].dim;
        for i in (0..last).rev() {
            let d = self.stacks[i].dim;
            if d > have {
                parts.push((i, have, d));
                have = d;
            }
        }
        if plant(19) {
            parts.truncate(1);
        }
        let mut full = vec![0f32; t * have];
        for i in 0..t {
            let mut o = 0;
            for &(s, a, b) in &parts {
                let sd = self.stacks[s].dim;
                full[i * have + o..i * have + o + b - a].copy_from_slice(&outs[s][i * sd + a..i * sd + b]);
                o += b - a;
            }
        }
        downsample(&full, t, have, &self.out_down)
    }

    /// The whole encoder. `mark` is told the name of every phase before it starts (the real-file test writes them to disk);
    /// `cancel` is looked at between phases.
    pub fn run(&self, feats: &[f32], t: usize, lang: usize, mark: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool) -> Result<(Vec<f32>, usize), String> {
        mark("embed");
        let (mut x, t) = self.embed(feats, t, lang);
        let mut width = self.stacks[0].dim;
        let mut outs = Vec::with_capacity(self.stacks.len());
        for s in 0..self.stacks.len() {
            if cancel() {
                return Err(super::cancelled());
            }
            mark(&format!("stack {s}"));
            x = self.stack(s, &x, width, t);
            width = self.stacks[s].dim;
            outs.push(x.clone());
        }
        mark("combine");
        Ok(self.combine(&outs, t))
    }
}
