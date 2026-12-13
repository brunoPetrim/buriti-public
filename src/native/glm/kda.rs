//! The KDA (Kimi Delta Attention) layer of `glm5-next` (GLM-5.3-Flash), from llama.cpp b12606 `glm5-next.cpp` `build_kda_layer` /
//! `build_kda_conv1d` and `delta-net-base.cpp`. It is the mixer of `qwen35_kda.rs` (D206, which was written from the public Kimi Linear
//! description and had no model behind it) with four checked differences:
//!
//! * the decay gate. `ssm_a` holds `-exp(A_log)` ALREADY (one value per head, `<= 0`; the D206 code took `A_log` and exponentiated).
//!   With `kda.gate_lower_bound` (`lb`, -5.0 in the tiny model) in the file the log-decay of channel `c` of head `h` is
//!   `lb * sigmoid(-((f_b(f_a x) + dt_bias)[c] * a[h]))` (always in `(lb, 0)`); without it, `a[h] * softplus(f_b(f_a x)[c] + dt_bias[c])`;
//! * the epsilon of the output RMS norm is the file's `layer_norm_rms_epsilon` (the D206 code used 1e-6);
//! * the weights are the tensors `ssm_q/k/v_conv` (`d_conv` taps per channel), `attn_q/k/v` (the q/k/v projections), `ssm_f_a/f_b`,
//!   `ssm_beta`, `ssm_a`, `ssm_dt` (bias), `ssm_g_a/g_b`, `ssm_norm` (`head_dim` values), `attn_output`; `KdaLayer.a_log` carries `ssm_a`;
//! * `n_head` here is the model's `attention.head_count` (64 in the tiny model) and the head size `kda.head_dim` (128).
//!
//! The recurrence itself (`kda_head`) is the one the Qwen3.5 gated delta net already uses with a per-channel decay; llama.cpp runs both
//! through the same `ggml_gated_delta_net` op. The recurrent state per layer is `n_head * head_dim^2` floats plus three conv histories
//! of `(d_conv - 1) * d_inner` (the checkpoint ring of the session code must hold both: NOT wired here, there is no session).
//!
//! The vision tower of GLM-5.3-Flash is not needed and not implemented (text only).

use super::*;
use crate::native::glm::planted;

/// What the file adds to the layer weights.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GlmKdaCfg {
    /// `kda.gate_lower_bound` (`None` when the key is absent)
    pub lower_bound: Option<f32>,
    /// `attention.layer_norm_rms_epsilon`
    pub rms_eps: f32,
}

/// A fresh recurrent state for a new sequence (zeros).
pub(crate) fn fresh_state(l: &KdaLayer) -> KdaState {
    let mut st = l.new_state();
    // planted 31: the state of a new sequence is not zero (it was "not reset")
    if planted(31) {
        st.m.iter_mut().for_each(|x| *x = 0.01);
    }
    st
}

/// The mixer for `n` tokens (`x`: `n * e` values, already normalised by `attn_norm`); `n * e` out, without the residual.
pub(crate) fn glm_kda_mixer(l: &KdaLayer, cfg: &GlmKdaCfg, st: &mut KdaState, x: &[f32], n: usize) -> Vec<f32> {
    let (e, h, s) = (l.e, l.h, l.s);
    let hs = h * s;
    // planted 34: the conv histories are not carried from the previous call; planted 35: the recurrent state is not carried
    if planted(34) {
        st.conv.iter_mut().for_each(|c| c.fill(0.0));
    }
    if planted(35) {
        st.m.fill(0.0);
    }
    let mut q = conv_silu(&project(&l.wq, hs, x, e, n), n, hs, &l.conv_q, l.conv_k, &mut st.conv[0]);
    let mut k = conv_silu(&project(&l.wk, hs, x, e, n), n, hs, &l.conv_k_w, l.conv_k, &mut st.conv[1]);
    let v = conv_silu(&project(&l.wv, hs, x, e, n), n, hs, &l.conv_v, l.conv_k, &mut st.conv[2]);
    for t in 0..n {
        for hh in 0..h {
            l2_norm_head(&mut q[t * hs + hh * s..t * hs + (hh + 1) * s], 1e-6);
            l2_norm_head(&mut k[t * hs + hh * s..t * hs + (hh + 1) * s], 1e-6);
        }
    }
    // decay gate (log-decay per key channel) and beta
    let fa = project(&l.f_a, l.rank, x, e, n);
    let mut g = project(&l.f_b, hs, &fa, l.rank, n);
    for t in 0..n {
        for c in 0..hs {
            let a = l.a_log[c / s]; // ssm_a: already -exp(A_log)
            let z = g[t * hs + c] + l.dt_bias[c];
            g[t * hs + c] = match cfg.lower_bound {
                // planted 30: the lower-bound form is ignored (the softplus form runs); planted 32: the sigmoid has the wrong sign
                Some(lb) if !planted(30) => {
                    let arg = z * a;
                    lb * sigmoid(if planted(32) { arg } else { -arg })
                }
                _ => a * softplus(z),
            };
        }
    }
    let beta: Vec<f32> = project(&l.wbeta, h, x, e, n).into_iter().map(sigmoid).collect();
    let mut o = vec![0f32; n * hs];
    for hh in 0..h {
        let beta_h: Vec<f32> = (0..n).map(|t| beta[t * h + hh]).collect();
        let mut out_h = vec![0f32; n * s];
        kda_head(s, n, &mut st.m[hh * s * s..(hh + 1) * s * s], &q[hh * s..], hs, &k[hh * s..], hs, &v[hh * s..], hs, &g[hh * s..], hs, &beta_h, &mut out_h);
        for t in 0..n {
            o[t * hs + hh * s..t * hs + (hh + 1) * s].copy_from_slice(&out_h[t * s..(t + 1) * s]);
        }
    }
    // output gate: RMSNorm(o) * weight * sigmoid(g_b(g_a(x)))
    let ga = project(&l.g_a, l.rank, x, e, n);
    let og = project(&l.g_b, hs, &ga, l.rank, n);
    for t in 0..n {
        for hh in 0..h {
            let r = &mut o[t * hs + hh * s..t * hs + (hh + 1) * s];
            let inv = 1.0 / (dot8(r, r) / s as f32 + cfg.rms_eps).sqrt();
            for (i, val) in r.iter_mut().enumerate() {
                let gate = if planted(33) { 1.0 } else { sigmoid(og[t * hs + hh * s + i]) };
                *val = *val * inv * l.o_norm[i] * gate;
            }
        }
    }
    project(&l.wo, e, &o, hs, n)
}

#[cfg(test)]
#[path = "kda_tests.rs"]
mod tests;
