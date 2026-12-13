//! The sigmoid expert router of the "DeepSeek-V3 family" of mixture-of-experts models, as a reusable piece (la1, 2026-12-12).
//!
//! Who uses it: Laguna (this directory), and the models that follow the same recipe (GLM-5.3, Qwen3.8-Flash-Next): every one of
//! them feeds `route` the router logits of a token and gets back the experts to run and their weights. Nothing here is specific
//! to Laguna: the numbers (256 experts, 8 or 10 used, scale 2.5) come from the file.
//!
//! The recipe, from llama.cpp b12606 `llm_graph_context::build_moe_ffn` (src/llama-graph.cpp, MIT) with
//! `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID` and an `exp_probs_b` (the tensor `blk.N.exp_probs_b.bias`):
//!
//! 1. `probs[e] = sigmoid(logits[e])` for ALL experts (`logits = ffn_gate_inp . x`, F32 router, no router bias);
//! 2. the SELECTION score is `probs[e] + bias[e]` (the correction bias only decides WHO is picked): the `k` largest;
//! 3. the WEIGHTS are `probs[e]` of the picked experts, WITHOUT the bias;
//! 4. `norm` (`expert_weights_norm`): divided by their sum, the sum clamped from below at 6.103515625e-5 (the smallest F16);
//! 5. multiplied by `scale` (`expert_weights_scale`) unless it is 0 or 1;
//! 6. the MoE output is the sum of `weight * expert(x)`; a shared expert, when the model has one, is a plain SwiGLU FFN of the
//!    same input whose output is ADDED to that sum, unscaled (Laguna: `ggml_add(moe_out, ffn_shexp)`).
//!
//! The picked experts come back in INCREASING expert index (the order in which the engine sums them, equal in the one-token and
//! the batch path); the normalising sum, as in ggml, is taken in selection order (largest score first).
//! (llama.cpp also multiplies the experts' down-projection input by a power of two to dodge F16 overflow in its GPU kernels
//! (`build_amax_src1_f16`); that is arithmetically a no-op and is not reproduced.)

/// What the file says about the router.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Route {
    /// experts used per token (`expert_used_count`)
    pub k: usize,
    /// `expert_weights_norm`
    pub norm: bool,
    /// `expert_weights_scale` (0 and 1 both mean "no scaling", like llama.cpp)
    pub scale: f32,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Experts and weights of one token. `logits.len()` is the number of experts, `bias` (the correction bias) the same length.
/// Ties in the selection score go to the lower index. Returned sorted by expert index.
pub(crate) fn route(logits: &[f32], bias: Option<&[f32]>, r: &Route) -> Vec<(usize, f32)> {
    assert!(r.k >= 1 && r.k <= logits.len(), "route: k = {} of {} experts", r.k, logits.len());
    if let Some(b) = bias {
        assert_eq!(b.len(), logits.len(), "route: the correction bias has one value per expert");
    }
    let probs: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
    // defect 1: no correction bias in the selection; defect 2: the bias also goes into the weights
    let bias_sel = if super::planted(1) { None } else { bias };
    let sel: Vec<f32> = match bias_sel {
        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
        None => probs.clone(),
    };
    let mut order: Vec<usize> = (0..sel.len()).collect();
    order.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then(a.cmp(&b)));
    order.truncate(r.k);
    let mut w: Vec<f32> = order.iter().map(|&e| if super::planted(2) { sel[e] } else { probs[e] }).collect();
    if r.norm && !super::planted(3) {
        let sum: f32 = w.iter().sum::<f32>().max(6.103515625e-5);
        w.iter_mut().for_each(|x| *x /= sum);
    }
    if r.scale != 0.0 && r.scale != 1.0 && !super::planted(4) {
        w.iter_mut().for_each(|x| *x *= r.scale);
    }
    let mut out: Vec<(usize, f32)> = order.into_iter().zip(w).collect();
    out.sort_by_key(|p| p.0);
    out
}

/// The same recipe in f64, written independently and plainly (a test reference, not the engine's path).
#[cfg(test)]
pub(crate) fn route_f64(logits: &[f64], bias: Option<&[f64]>, k: usize, norm: bool, scale: f64) -> Vec<(usize, f64)> {
    let probs: Vec<f64> = logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    let key = |e: usize| probs[e] + bias.map_or(0.0, |b| b[e]);
    idx.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    let mut w: Vec<f64> = idx.iter().map(|&e| probs[e]).collect();
    if norm {
        let s: f64 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= s);
    }
    if scale != 0.0 && scale != 1.0 {
        w.iter_mut().for_each(|x| *x *= scale);
    }
    let mut out: Vec<(usize, f64)> = idx.into_iter().zip(w).collect();
    out.sort_by_key(|p| p.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::laguna::{planted, LOCK, PLANT};
    use std::sync::atomic::Ordering::Relaxed;

    fn rng(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
    }

    fn case(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut s = seed;
        let logits: Vec<f32> = (0..n).map(|_| (rng(&mut s) * 3.0) as f32).collect();
        let bias: Vec<f32> = (0..n).map(|_| (rng(&mut s) * 0.4) as f32).collect();
        (logits, bias)
    }

    fn close(a: &[(usize, f32)], b: &[(usize, f64)]) {
        assert_eq!(a.iter().map(|p| p.0).collect::<Vec<_>>(), b.iter().map(|p| p.0).collect::<Vec<_>>(), "different experts");
        for (x, y) in a.iter().zip(b) {
            assert!((x.1 as f64 - y.1).abs() <= 2e-6 * y.1.abs().max(1.0), "weight {} vs {}", x.1, y.1);
        }
    }

    #[test]
    fn hand_values() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 3 experts, logits 0 -> probs 0.5 each; bias (0, 0.3, 0.1) picks experts 1 and 2 (k = 2) but the weights are the unbiased 0.5, 0.5
        let r = route(&[0.0, 0.0, 0.0], Some(&[0.0, 0.3, 0.1]), &Route { k: 2, norm: false, scale: 0.0 });
        assert_eq!(r, vec![(1, 0.5), (2, 0.5)]);
        // normalised: 0.5 / 1.0 each, scaled by 2.5
        let r = route(&[0.0, 0.0, 0.0], Some(&[0.0, 0.3, 0.1]), &Route { k: 2, norm: true, scale: 2.5 });
        assert_eq!(r, vec![(1, 1.25), (2, 1.25)]);
        // sigmoid(ln 3) = 0.75 and sigmoid(0) = 0.5: normalised 0.6 and 0.4
        let r = route(&[3f32.ln(), 0.0, -9.0], None, &Route { k: 2, norm: true, scale: 1.0 });
        assert!((r[0].1 - 0.6).abs() < 1e-6 && (r[1].1 - 0.4).abs() < 1e-6 && r[0].0 == 0 && r[1].0 == 1, "{r:?}");
        // ties go to the lower index; k = 1
        assert_eq!(route(&[0.0; 4], None, &Route { k: 1, norm: false, scale: 0.0 }), vec![(0, 0.5)]);
    }

    #[test]
    fn matches_the_f64_reference() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!planted(1) && !planted(2) && !planted(3) && !planted(4));
        for seed in 0..40u64 {
            for &(n, k) in &[(8usize, 3usize), (16, 4), (256, 8), (256, 10)] {
                let (l, b) = case(seed * 7 + n as u64, n);
                for (norm, scale) in [(true, 2.5f32), (false, 1.0), (true, 0.0), (false, 0.5)] {
                    let got = route(&l, Some(&b), &Route { k, norm, scale });
                    let want = route_f64(&l.iter().map(|&x| x as f64).collect::<Vec<_>>(), Some(&b.iter().map(|&x| x as f64).collect::<Vec<_>>()), k, norm, scale as f64);
                    close(&got, &want);
                    // without a bias too
                    let got = route(&l, None, &Route { k, norm, scale });
                    let want = route_f64(&l.iter().map(|&x| x as f64).collect::<Vec<_>>(), None, k, norm, scale as f64);
                    close(&got, &want);
                }
            }
        }
    }

    /// Teeth: each planted defect changes the answer on data where it matters.
    #[test]
    fn every_planted_defect_is_caught() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (l, b) = case(5, 64);
        let cfg = Route { k: 6, norm: true, scale: 2.5 };
        let want = route_f64(&l.iter().map(|&x| x as f64).collect::<Vec<_>>(), Some(&b.iter().map(|&x| x as f64).collect::<Vec<_>>()), 6, true, 2.5);
        PLANT.store(0, Relaxed);
        close(&route(&l, Some(&b), &cfg), &want);
        for id in 1..=4 {
            PLANT.store(id, Relaxed);
            let got = route(&l, Some(&b), &cfg);
            let same = got.iter().map(|p| p.0).eq(want.iter().map(|p| p.0)) && got.iter().zip(&want).all(|(x, y)| (x.1 as f64 - y.1).abs() <= 2e-6 * y.1.abs().max(1.0));
            PLANT.store(0, Relaxed);
            assert!(!same, "planted defect {id} was not caught");
        }
    }
}
