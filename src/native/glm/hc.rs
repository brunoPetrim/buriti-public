//! "mHC" hyper-connections of `glm5-next` (GLM-5.3-Flash), from llama.cpp b12606 `src/models/glm5-next.cpp`
//! (`build_hc_pre`, `build_hc_sinkhorn`, `build_hc_post`, `build_hc_mean`; the fused ggml ops compute the same thing).
//!
//! The residual is not one vector but `HC = 4` streams of `e` values (`x[s * e + i]`). Every sub-layer (attention or FFN):
//!
//! 1. `pre`: the 4 streams are flattened (`4 * e` values), RMS-normalised WITHOUT a weight, and projected by `hc_fn`
//!    (`(2 + HC) * HC = 24` rows) into 24 numbers `mixes`;
//!    * `pre[h]  = sigmoid(mixes[h] * scale[0] + base[h]) + eps`                       (4 values)
//!    * `post[h] = 2 * sigmoid(mixes[4 + h] * scale[1] + base[4 + h])`                  (4 values)
//!    * `comb`   = `mixes[8..24] * scale[2] + base[8..24]`, read as a 4 x 4 matrix `comb(dst, src)` stored at `dst + 4 * src`, then
//!      a Sinkhorn normalisation (below);
//!    * the sub-layer input is `cur = sum_h pre[h] * stream_h` (one vector of `e` values) which then goes through the sub-layer's own
//!      RMS norm (`attn_norm` / `ffn_norm`, done by the caller);
//! 2. the sub-layer runs on `cur` and gives `y`;
//! 3. `post`: the new streams are `out[dst] = post[dst] * y + sum_src comb(dst, src) * residual[src]` (`residual` = the streams BEFORE
//!    step 1);
//! 4. after the last layer the 4 streams are averaged (`head_mean`) and the output norm follows.
//!
//! Sinkhorn (`comb` as `(dst, src)`): softmax over `dst` for each `src`; `+ eps` on every element; then one "normalise over `src` for
//! each `dst`" (sum + eps) pass, and `iters - 1` more rounds of ("normalise over `dst` for each `src`", "normalise over `src` for each
//! `dst`"). `eps` is `hyper_connection.epsilon` (1e-6 in the tiny model); `iters` is `hyper_connection.sinkhorn_iterations` (20).
//!
//! Only `HC = 4` exists in the file format of b12606 (an assert in llama.cpp). Everything here is per token, so a batch is a loop and
//! the batch result equals the token-by-token result by construction.

use super::planted;
use crate::native::quant::dot_f32;

pub(crate) const HC: usize = 4;
pub(crate) const MIX: usize = (2 + HC) * HC;

#[derive(Clone, Copy, Debug)]
pub(crate) struct HcDims {
    /// model width `n_embd`
    pub e: usize,
    /// `hyper_connection.epsilon`
    pub eps: f32,
    /// `attention.layer_norm_rms_epsilon` (the epsilon of the flat RMS norm)
    pub rms_eps: f32,
    /// `hyper_connection.sinkhorn_iterations`
    pub iters: usize,
}

/// The three tensors of one sub-layer (`hc_attn_*` or `hc_ffn_*`), dequantised: `fn_` is `MIX` rows of `HC * e`, `base` has `MIX`
/// values and `scale` three.
pub(crate) struct HcW<'a> {
    pub fn_: &'a [f32],
    pub base: &'a [f32],
    pub scale: &'a [f32],
}

pub(crate) struct HcMix {
    /// the sub-layer input, `e` values
    pub cur: Vec<f32>,
    pub post: [f32; HC],
    /// `comb[dst + HC * src]`
    pub comb: [f32; HC * HC],
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Step 1 for one token. `x`: `HC * e` values (stream-major).
pub(crate) fn pre(d: &HcDims, w: &HcW, x: &[f32]) -> HcMix {
    let hd = HC * d.e;
    assert_eq!(x.len(), hd, "hc pre: the residual has {} streams of {} values", HC, d.e);
    assert!(w.fn_.len() == MIX * hd && w.base.len() == MIX && w.scale.len() == 3, "hc pre: tensor shapes");
    // ggml_rms_norm: the mean of squares is accumulated in double
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / hd as f64;
    // planted 5: the flat RMS normalisation is skipped
    let inv = if planted(5) { 1.0 } else { 1.0 / (ms as f32 + d.rms_eps).sqrt() };
    let xn: Vec<f32> = x.iter().map(|&v| v * inv).collect();
    let mut mixes = [0f32; MIX];
    for (j, m) in mixes.iter_mut().enumerate() {
        *m = dot_f32(&w.fn_[j * hd..(j + 1) * hd], &xn);
    }
    let mut p = [0f32; HC];
    let mut post = [0f32; HC];
    for h in 0..HC {
        let z = mixes[h] * w.scale[0] + w.base[h];
        // planted 4: no sigmoid on the pre weights
        p[h] = if planted(4) { z } else { sigmoid(z) } + d.eps;
        let z = mixes[HC + h] * w.scale[1] + w.base[HC + h];
        // planted 1: the post weights lack the factor 2
        post[h] = sigmoid(z) * if planted(1) { 1.0 } else { 2.0 };
    }
    let mut comb = [0f32; HC * HC];
    for f in 0..HC * HC {
        comb[f] = mixes[2 * HC + f] * w.scale[2] + w.base[2 * HC + f];
    }
    sinkhorn(&mut comb, d.eps, if planted(3) { 1 } else { d.iters });
    // cur = sum_h pre[h] * stream_h, accumulated stream by stream as llama.cpp does
    let mut cur = vec![0f32; d.e];
    for h in 0..HC {
        let s = &x[h * d.e..(h + 1) * d.e];
        for (c, &v) in cur.iter_mut().zip(s) {
            if h == 0 {
                *c = v * p[0];
            } else {
                *c += v * p[h];
            }
        }
    }
    HcMix { cur, post, comb }
}

/// The Sinkhorn normalisation described in the header, in place on `comb[dst + HC * src]`.
pub(crate) fn sinkhorn(comb: &mut [f32; HC * HC], eps: f32, iters: usize) {
    // softmax over dst for each src
    for src in 0..HC {
        let col = &mut comb[src * HC..(src + 1) * HC];
        let mx = col.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for v in col.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for v in col.iter_mut() {
            *v /= sum;
        }
    }
    for v in comb.iter_mut() {
        *v += eps;
    }
    // "norm_cols": divide by the sum over src of each dst
    let norm_over_src = |c: &mut [f32; HC * HC]| {
        for dst in 0..HC {
            let s: f32 = (0..HC).map(|src| c[dst + HC * src]).sum::<f32>() + eps;
            for src in 0..HC {
                c[dst + HC * src] /= s;
            }
        }
    };
    // "norm_rows": divide by the sum over dst of each src
    let norm_over_dst = |c: &mut [f32; HC * HC]| {
        for src in 0..HC {
            let s: f32 = (0..HC).map(|dst| c[dst + HC * src]).sum::<f32>() + eps;
            for dst in 0..HC {
                c[dst + HC * src] /= s;
            }
        }
    };
    norm_over_src(comb);
    for _ in 1..iters {
        norm_over_dst(comb);
        norm_over_src(comb);
    }
}

/// Step 3: the new streams from the sub-layer output `y` (`e` values), the streams before the sub-layer (`residual`) and `pre`'s
/// `post`/`comb`. `out`: `HC * e`.
pub(crate) fn post(d: &HcDims, y: &[f32], residual: &[f32], post: &[f32; HC], comb: &[f32; HC * HC], out: &mut [f32]) {
    assert!(y.len() == d.e && residual.len() == HC * d.e && out.len() == HC * d.e, "hc post: sizes");
    for dst in 0..HC {
        let o = &mut out[dst * d.e..(dst + 1) * d.e];
        for (i, v) in o.iter_mut().enumerate() {
            *v = y[i] * post[dst];
        }
        for src in 0..HC {
            // planted 2: the mixing matrix is read transposed
            let c = if planted(2) { comb[src + HC * dst] } else { comb[dst + HC * src] };
            let r = &residual[src * d.e..(src + 1) * d.e];
            for (v, &rv) in o.iter_mut().zip(r) {
                *v += rv * c;
            }
        }
    }
}

/// Step 4: the mean of the streams (`(s0 + s1 + s2 + s3) / 4`), `out`: `e` values.
pub(crate) fn head_mean(d: &HcDims, x: &[f32], out: &mut [f32]) {
    assert!(x.len() == HC * d.e && out.len() == d.e);
    for i in 0..d.e {
        let mut acc = x[i];
        for s in 1..HC {
            acc += x[s * d.e + i];
        }
        out[i] = acc * (1.0 / HC as f32);
    }
}

/// The first residual: the embedding repeated in every stream.
pub(crate) fn init_streams(emb: &[f32], out: &mut [f32]) {
    assert_eq!(out.len(), HC * emb.len());
    for s in 0..HC {
        out[s * emb.len()..(s + 1) * emb.len()].copy_from_slice(emb);
    }
}
