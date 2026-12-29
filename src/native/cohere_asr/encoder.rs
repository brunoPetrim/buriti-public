//! The FastConformer encoder of Cohere Transcribe 2: a convolutional subsampling by 8, macaron Conformer blocks with rotary
//! positions, RMS norms on Q and K before the rotation and SwiGLU feed-forwards. Rewritten from `modeling_cohere_asr_v2.py`
//! of Hugging Face transformers (Apache 2.0; commit dd59f2d81565e947553c77d5ab2b17a4bfaf2068). One clip at a time, so there
//! is no padding and no mask.

use rayon::prelude::*;

use super::{
    plant,
    weights::{Mat, Store},
    EncoderConfig,
};
use crate::native::{model, vision::gemm, vmath};

/// `eps` of `nn.BatchNorm1d`.
const BATCH_NORM_EPS: f64 = 1e-5;

/// A SwiGLU feed-forward: `down(silu(gate x) * up x)`.
pub(super) struct Ffn {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

/// A depthwise convolution over time: the weights by kernel position (`kernel x channels`), so that a frame is a sum of
/// whole rows. `bias` and `scale` hold the convolution's bias and, in the Conformer blocks, the batch norm behind it.
struct Depthwise {
    w: Vec<f32>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}

struct Layer {
    norm1: Vec<f32>,
    ff1: Ffn,
    norm_att: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    norm_conv: Vec<f32>,
    pw1: Mat,
    dw: Depthwise,
    pw2: Mat,
    norm2: Vec<f32>,
    ff2: Ffn,
}

pub struct Encoder {
    cfg: EncoderConfig,
    conv: Mat,
    down: Vec<(Depthwise, Mat)>,
    out: Mat,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    inv_freq: Vec<f32>,
}

/// What a pass gives: the states for the decoder and, when asked, the outputs of the two blocks the time heads read.
pub struct Encoded {
    pub n: usize,
    pub states: Vec<f32>,
    pub taps: Vec<Vec<f32>>,
}

/// `x = silu(x)`.
pub(super) fn silu(x: &mut [f32]) {
    const ONES: [f32; 256] = [1.0; 256];
    x.par_chunks_mut(256 * 64).for_each(|c| c.chunks_mut(256).for_each(|b| vmath::silu_mul(b, &ONES[..b.len()])));
}

/// The RMS norm of each row of `x`.
pub(super) fn norm_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let d = w.len();
    out.par_chunks_mut(d * 16).zip(x.par_chunks(d * 16)).for_each(|(o, x)| {
        for (o, x) in o.chunks_mut(d).zip(x.chunks(d)) {
            model::rmsnorm(o, x, w, eps);
        }
    });
    out
}

/// `rope_type` "default": `1 / base^(2i/d)`.
pub(super) fn inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32)).collect()
}

/// The norm of one head's vector and, for a position, its rotation (the two halves of the vector are the pairs).
pub(super) fn norm_and_rotate(v: &mut [f32], w: &[f32], eps: f32, pos: Option<(usize, &[f32])>) {
    let rotate = |v: &mut [f32]| {
        if let Some((p, f)) = pos {
            model::rope(v, p, f, false, 1.0);
        }
    };
    if plant(4) {
        rotate(v); // planted: the rotation before the norm (its weights then hit the rotated values)
    }
    let mean = v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    for (x, w) in v.iter_mut().zip(w) {
        *x *= inv * w;
    }
    if !plant(4) {
        rotate(v);
    }
}

fn add(x: &mut [f32], y: &[f32], by: f32) {
    x.par_chunks_mut(1 << 14).zip(y.par_chunks(1 << 14)).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(x, y)| *x += by * y));
}

impl Ffn {
    pub fn load(s: &Store, base: &str, d: usize, ff: usize, bias: bool) -> Result<Ffn, String> {
        Ok(Ffn {
            gate: s.mat(&format!("{base}.gate_proj"), ff, d, bias, true)?,
            up: s.mat(&format!("{base}.up_proj"), ff, d, bias, true)?,
            down: s.mat(&format!("{base}.down_proj"), d, ff, bias, true)?,
        })
    }

    fn wide(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut g = self.gate.wide(x, n);
        let u = self.up.wide(x, n);
        g.par_chunks_mut(1 << 13).zip(u.par_chunks(1 << 13)).for_each(|(g, u)| vmath::silu_mul(g, u));
        self.down.wide(&g, n)
    }
}

/// `[channels, 1, ...kernel]` of the file as `kernel x channels`.
fn by_position(w: &[f32], channels: usize) -> Vec<f32> {
    let k = w.len() / channels;
    let mut out = vec![0f32; w.len()];
    for c in 0..channels {
        for j in 0..k {
            out[j * channels + c] = w[c * k + j];
        }
    }
    out
}

fn axpy(acc: &mut [f32], w: &[f32], x: &[f32]) {
    for ((a, w), x) in acc.iter_mut().zip(w).zip(x) {
        *a += w * x;
    }
}

impl Encoder {
    pub fn load(s: &Store, cfg: &EncoderConfig) -> Result<Encoder, String> {
        let (d, c, k) = (cfg.hidden, cfg.sub_channels, cfg.conv_kernel);
        let pre = "encoder.pre_encode";
        let mut down = Vec::new();
        // `conv` is a list with the activations counted: 0, (2 depthwise, 3 pointwise), (5, 6), ...
        for i in 1..cfg.sub_layers() {
            let (dw, pw) = (3 * i - 1, 3 * i);
            down.push((
                Depthwise { w: by_position(&s.vec(&format!("{pre}.conv.{dw}.weight"), c * 9)?, c), scale: Vec::new(), bias: s.vec(&format!("{pre}.conv.{dw}.bias"), c)? },
                s.mat(&format!("{pre}.conv.{pw}"), c, c, true, false)?,
            ));
        }
        let hd = cfg.head_dim();
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let b = format!("encoder.layers.{l}");
            let bn = format!("{b}.conv.batch_norm");
            let (w, shift) = (s.vec(&format!("{bn}.weight"), d)?, s.vec(&format!("{bn}.bias"), d)?);
            let (mean, var) = (s.vec(&format!("{bn}.running_mean"), d)?, s.vec(&format!("{bn}.running_var"), d)?);
            let conv_bias = s.vec(&format!("{b}.conv.depthwise_conv.bias"), d)?;
            // the batch norm of a trained model is a scale and a shift per channel: folded into the convolution
            let scale: Vec<f64> = (0..d).map(|i| f64::from(w[i]) / (f64::from(var[i]) + BATCH_NORM_EPS).sqrt()).collect();
            let mean = |i: usize| if plant(6) { 0.0 } else { f64::from(mean[i]) };
            let bias = (0..d).map(|i| ((f64::from(conv_bias[i]) - mean(i)) * scale[i] + f64::from(shift[i])) as f32).collect();
            layers.push(Layer {
                norm1: s.vec(&format!("{b}.norm_feed_forward1.weight"), d)?,
                ff1: Ffn::load(s, &format!("{b}.feed_forward1"), d, cfg.ff, true)?,
                norm_att: s.vec(&format!("{b}.norm_self_att.weight"), d)?,
                q: s.mat(&format!("{b}.self_attn.linear_q"), d, d, false, true)?,
                k: s.mat(&format!("{b}.self_attn.linear_k"), d, d, false, true)?,
                v: s.mat(&format!("{b}.self_attn.linear_v"), d, d, false, true)?,
                o: s.mat(&format!("{b}.self_attn.linear_out"), d, d, true, true)?,
                q_norm: s.vec(&format!("{b}.self_attn.q_norm.weight"), hd)?,
                k_norm: s.vec(&format!("{b}.self_attn.k_norm.weight"), hd)?,
                norm_conv: s.vec(&format!("{b}.norm_conv.weight"), d)?,
                pw1: s.mat(&format!("{b}.conv.pointwise_conv1"), 2 * d, d, true, true)?,
                dw: Depthwise { w: by_position(&s.vec(&format!("{b}.conv.depthwise_conv.weight"), d * k)?, d), scale: scale.iter().map(|v| *v as f32).collect(), bias },
                pw2: s.mat(&format!("{b}.conv.pointwise_conv2"), d, d, true, true)?,
                norm2: s.vec(&format!("{b}.norm_feed_forward2.weight"), d)?,
                ff2: Ffn::load(s, &format!("{b}.feed_forward2"), d, cfg.ff, true)?,
            });
        }
        Ok(Encoder {
            conv: s.mat(&format!("{pre}.conv.0"), c, 9, true, false)?,
            down,
            out: s.mat(&format!("{pre}.out"), d, c * cfg.sub_bands(), true, true)?,
            layers,
            norm: s.vec("encoder.final_norm.weight", d)?,
            inv_freq: inv_freq(hd, cfg.theta),
            cfg: cfg.clone(),
        })
    }

    /// The subsampling: 3x3 convolutions with stride 2 over time and mel band. Images are kept as `time x band x channel`.
    fn subsample(&self, mel: &[f32], frames: usize) -> (Vec<f32>, usize) {
        let c = self.cfg.sub_channels;
        let (mut t, mut f) = (frames, self.cfg.n_mel);
        // the input cell of kernel position `j` for the output cell `(ot, of)`, if it is inside
        let cell = |ot: usize, of: usize, j: usize, t: usize, f: usize| -> Option<usize> {
            let (y, x) = ((2 * ot + j / 3).checked_sub(1)?, (2 * of + j % 3).checked_sub(1)?);
            (y < t && x < f).then_some(y * f + x)
        };
        let (t2, f2) = (t.div_ceil(2), f.div_ceil(2));
        let mut gather = vec![0f32; t2 * f2 * 9];
        gather.par_chunks_mut(f2 * 9).enumerate().for_each(|(ot, row)| {
            for (i, v) in row.iter_mut().enumerate() {
                if let Some(at) = cell(ot, i / 9, i % 9, t, f) {
                    *v = mel[at];
                }
            }
        });
        let mut x = self.conv.wide(&gather, t2 * f2);
        silu(&mut x);
        (t, f) = (t2, f2);
        for (dw, pw) in &self.down {
            let (t2, f2) = (t.div_ceil(2), f.div_ceil(2));
            let mut y = vec![0f32; t2 * f2 * c];
            y.par_chunks_mut(f2 * c).enumerate().for_each(|(ot, row)| {
                for (of, acc) in row.chunks_mut(c).enumerate() {
                    acc.copy_from_slice(&dw.bias);
                    for j in 0..9 {
                        if let Some(at) = cell(ot, of, j, t, f) {
                            axpy(acc, &dw.w[j * c..(j + 1) * c], &x[at * c..(at + 1) * c]);
                        }
                    }
                }
            });
            x = pw.wide(&y, t2 * f2);
            silu(&mut x);
            (t, f) = (t2, f2);
        }
        // `transpose(1, 2).reshape`: the bands of the first channel, then of the second, ...
        let mut flat = vec![0f32; t * c * f];
        flat.par_chunks_mut(c * f).zip(x.par_chunks(c * f)).for_each(|(o, x)| {
            for b in 0..f {
                for ch in 0..c {
                    o[ch * f + b] = x[b * c + ch];
                }
            }
        });
        (self.out.wide(&flat, t), t)
    }

    fn attention(&self, l: &Layer, x: &[f32], n: usize) -> Vec<f32> {
        let (heads, hd, eps) = (self.cfg.heads, self.cfg.head_dim(), self.cfg.eps);
        let (mut q, mut k, v) = (l.q.wide(x, n), l.k.wide(x, n), l.v.wide(x, n));
        for (m, w) in [(&mut q, &l.q_norm), (&mut k, &l.k_norm)] {
            m.par_chunks_mut(heads * hd).enumerate().for_each(|(t, row)| {
                for h in row.chunks_mut(hd) {
                    norm_and_rotate(h, w, eps, Some((t, &self.inv_freq)));
                }
            });
        }
        let mut out = vec![0f32; n * heads * hd];
        gemm::attention(&q, &k, &v, n, heads, hd, 1.0 / (hd as f32).sqrt(), &mut out);
        l.o.wide(&out, n)
    }

    fn convolution(&self, l: &Layer, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.cfg.hidden;
        let mut g = l.pw1.wide(x, n);
        // GLU: the first half times the sigmoid of the second, written over the first
        g.par_chunks_mut(2 * d).for_each(|row| {
            let (a, b) = row.split_at_mut(d);
            for (a, b) in a.iter_mut().zip(b.iter()) {
                *a = if plant(5) { b / (1.0 + (-*a).exp()) } else { *a / (1.0 + (-b).exp()) };
            }
        });
        let pad = self.cfg.conv_kernel / 2;
        let mut y = vec![0f32; n * d];
        y.par_chunks_mut(d).enumerate().for_each(|(t, acc)| {
            for (j, w) in l.dw.w.chunks(d).enumerate() {
                if let Some(s) = (t + j).checked_sub(pad).filter(|s| *s < n) {
                    axpy(acc, w, &g[s * 2 * d..s * 2 * d + d]);
                }
            }
            for ((a, s), b) in acc.iter_mut().zip(&l.dw.scale).zip(&l.dw.bias) {
                *a = *a * s + b;
            }
        });
        silu(&mut y);
        l.pw2.wide(&y, n)
    }

    /// Runs the encoder over `frames` rows of log-mel. `taps`: the blocks (from 0) whose output is kept.
    pub fn encode(&self, mel: &[f32], frames: usize, taps: &[usize], cancel: &dyn Fn() -> bool) -> Result<Encoded, String> {
        assert_eq!(mel.len(), frames * self.cfg.n_mel);
        let (mut x, n) = self.subsample(mel, frames);
        let eps = self.cfg.eps;
        let half = if plant(3) { 1.0 } else { 0.5 };
        let mut kept: Vec<Vec<f32>> = vec![Vec::new(); taps.len()];
        for (i, l) in self.layers.iter().enumerate() {
            if cancel() {
                return Err(super::cancelled());
            }
            if plant(7) {
                taps.iter().zip(&mut kept).filter(|(t, _)| **t == i).for_each(|(_, k)| *k = x.clone()); // planted: the input of the block
            }
            let y = l.ff1.wide(&norm_rows(&x, &l.norm1, eps), n);
            add(&mut x, &y, half);
            let y = self.attention(l, &norm_rows(&x, &l.norm_att, eps), n);
            add(&mut x, &y, 1.0);
            let y = self.convolution(l, &norm_rows(&x, &l.norm_conv, eps), n);
            add(&mut x, &y, 1.0);
            let y = l.ff2.wide(&norm_rows(&x, &l.norm2, eps), n);
            add(&mut x, &y, half);
            if !plant(7) {
                taps.iter().zip(&mut kept).filter(|(t, _)| **t == i).for_each(|(_, k)| *k = x.clone());
            }
        }
        Ok(Encoded { n, states: norm_rows(&x, &self.norm, eps), taps: kept })
    }
}
