//! Kimi Delta Attention (KDA) as a whole MIXER LAYER, on plain f32 weights: the part of a Kimi-Linear-type layer around the
//! `kda_head` recurrence (projections, short convolutions, per-channel decay gate, output gate, gated norm, output
//! projection). SYNTHETIC ONLY (D206): the layout below is written from the public description of the Kimi Linear model
//! (Hugging Face `modeling_kimi`: `q/k/v_proj`, depthwise `q/k/v_conv1d` of width 4 + SiLU, decay `g = -exp(A_log) *
//! softplus(f_b(f_a(x)) + dt_bias)` per key channel, `beta = sigmoid(b_proj(x))`, L2-normalised q/k, output gate
//! `g_b(g_a(x))`, `o_norm` with a sigmoid gate, `o_proj`), NOT from a model file or from its GGUF converter: the tensor names
//! and shapes of a real GGUF, the gate nonlinearity of the output norm and the conv details are unverified. No loader
//! uses this, no architecture is registered and nothing is `native: true`. What the tests prove: the code does what its own
//! comments say (f64 reference written independently), batch == token by token bit for bit, AVX2 == generic.

#![allow(dead_code)]

use super::*;

/// Weights of one KDA layer (`h` heads of `s` channels; matrices row-major `[out][in]`).
pub(super) struct KdaLayer {
    pub e: usize,
    pub h: usize,
    pub s: usize,
    pub conv_k: usize,
    pub rank: usize,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    /// depthwise conv taps per channel, `[h * s][conv_k]`, tap `conv_k - 1` multiplies the newest input
    pub conv_q: Vec<f32>,
    pub conv_k_w: Vec<f32>,
    pub conv_v: Vec<f32>,
    /// decay gate: `[rank][e]` then `[h * s][rank]`
    pub f_a: Vec<f32>,
    pub f_b: Vec<f32>,
    /// `A_log` per head and `dt_bias` per channel
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `beta = sigmoid(wbeta x)`, `[h][e]`
    pub wbeta: Vec<f32>,
    /// output gate: `[rank][e]` then `[h * s][rank]`
    pub g_a: Vec<f32>,
    pub g_b: Vec<f32>,
    pub o_norm: Vec<f32>,
    /// `[e][h * s]`
    pub wo: Vec<f32>,
}

/// The recurrent state of one KDA layer: `h` blocks of `s x s` (`M[j * s + i]`, `j` = value index) and the three conv histories
/// (per channel the last `conv_k - 1` inputs, oldest first).
#[derive(Clone)]
pub(super) struct KdaState {
    pub m: Vec<f32>,
    pub conv: [Vec<f32>; 3],
}

impl KdaLayer {
    pub fn new_state(&self) -> KdaState {
        let c = self.h * self.s * (self.conv_k - 1);
        KdaState { m: vec![0.0; self.h * self.s * self.s], conv: [vec![0.0; c], vec![0.0; c], vec![0.0; c]] }
    }

    /// State bytes of one copy (what the checkpoint ring of the session would hold per KDA layer).
    pub fn state_bytes(&self) -> usize {
        (self.h * self.s * self.s + 3 * self.h * self.s * (self.conv_k - 1)) * 4
    }
}

/// `out[t][r] = dot(w[r], x[t])` for `n` rows of `x` (`e` wide); the same `dot8` order for one row or many.
pub(super) fn project(w: &[f32], rows: usize, x: &[f32], e: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * rows];
    for t in 0..n {
        for r in 0..rows {
            out[t * rows + r] = dot8(&w[r * e..(r + 1) * e], &x[t * e..(t + 1) * e]);
        }
    }
    out
}

/// Causal depthwise convolution + SiLU over `n` tokens of `ch` channels; updates the history in `hist`.
pub(super) fn conv_silu(x: &[f32], n: usize, ch: usize, taps: &[f32], k: usize, hist: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; n * ch];
    let mut new_hist = vec![0f32; ch * (k - 1)];
    for c in 0..ch {
        // inputs of this channel: the history then the new ones
        let inp = |i: usize| if i < k - 1 { hist[c * (k - 1) + i] } else { x[(i - (k - 1)) * ch + c] };
        for t in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                acc += taps[c * k + j] * inp(t + j);
            }
            out[t * ch + c] = silu(acc);
        }
        for j in 0..k - 1 {
            new_hist[c * (k - 1) + j] = inp(n + j);
        }
    }
    if !planted(62) {
        // planted 62: the conv history is not carried to the next call (a batch boundary then changes the result)
        hist.copy_from_slice(&new_hist);
    }
    out
}

/// The mixer for `n` tokens (`x`: `n * e` normalised inputs); returns `n * e` (without the residual).
pub(super) fn kda_mixer(l: &KdaLayer, st: &mut KdaState, x: &[f32], n: usize) -> Vec<f32> {
    let (e, h, s) = (l.e, l.h, l.s);
    let hs = h * s;
    let mut q = conv_silu(&project(&l.wq, hs, x, e, n), n, hs, &l.conv_q, l.conv_k, &mut st.conv[0]);
    let mut k = conv_silu(&project(&l.wk, hs, x, e, n), n, hs, &l.conv_k_w, l.conv_k, &mut st.conv[1]);
    let v = conv_silu(&project(&l.wv, hs, x, e, n), n, hs, &l.conv_v, l.conv_k, &mut st.conv[2]);
    for t in 0..n {
        for hh in 0..h {
            l2_norm_head(&mut q[t * hs + hh * s..t * hs + (hh + 1) * s], 1e-6);
            l2_norm_head(&mut k[t * hs + hh * s..t * hs + (hh + 1) * s], 1e-6);
        }
    }
    // decay gate (a log-decay <= 0 per key channel) and beta
    let fa = project(&l.f_a, l.rank, x, e, n);
    let mut g = project(&l.f_b, hs, &fa, l.rank, n);
    for t in 0..n {
        for c in 0..hs {
            let a = -l.a_log[c / s].exp();
            let z = g[t * hs + c] + l.dt_bias[c];
            // planted 63: no softplus (the gate would not be <= 0 and the state could blow up)
            g[t * hs + c] = a * if planted(63) { z } else { softplus(z) };
        }
    }
    let beta: Vec<f32> = project(&l.wbeta, h, x, e, n).into_iter().map(sigmoid).collect();
    // the recurrence, one head at a time
    let mut o = vec![0f32; n * hs];
    for hh in 0..h {
        let beta_h: Vec<f32> = (0..n).map(|t| beta[t * h + hh]).collect();
        let mut out_h = vec![0f32; n * s];
        super::kda_head(s, n, &mut st.m[hh * s * s..(hh + 1) * s * s], &q[hh * s..], hs, &k[hh * s..], hs, &v[hh * s..], hs, &g[hh * s..], hs, &beta_h, &mut out_h);
        for t in 0..n {
            o[t * hs + hh * s..t * hs + (hh + 1) * s].copy_from_slice(&out_h[t * s..(t + 1) * s]);
        }
    }
    // output gate, gated RMS norm per head, output projection
    let ga = project(&l.g_a, l.rank, x, e, n);
    let og = project(&l.g_b, hs, &ga, l.rank, n);
    for t in 0..n {
        for hh in 0..h {
            let r = &mut o[t * hs + hh * s..t * hs + (hh + 1) * s];
            let inv = 1.0 / (dot8(r, r) / s as f32 + 1e-6).sqrt();
            for (i, v) in r.iter_mut().enumerate() {
                *v = *v * inv * l.o_norm[i] * sigmoid(og[t * hs + hh * s + i]);
            }
        }
    }
    project(&l.wo, e, &o, hs, n)
}

/// GLM-5.3-Flash (`glm5-next`) variant of the mixer (gate with a lower bound, direct `ssm_a`, norm epsilon from the file): gl2, 2026-12-12.
#[path = "glm/kda.rs"]
pub(super) mod glm_kda;
