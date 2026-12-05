//! gpt-oss mixture of experts, f32 reference: router, clamped SwiGLU, expert FFN with biases.
//!
//! Source: llama.cpp b12606 `build_moe_ffn` (src/llama-graph.cpp) called from `models/openai-moe.cpp` with
//! `LLM_FFN_SWIGLU_OAI_MOE`, `norm_w = false`, `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT`, no expert selection bias,
//! no scale; `ggml_compute_forward_swiglu_oai_f32` (ggml-cpu/ops.cpp). 32 experts (120B: 128), 4 used per token.

pub(crate) const SWIGLU_ALPHA: f32 = 1.702;
pub(crate) const SWIGLU_LIMIT: f32 = 7.0;

/// The experts' activation. `gate` is clamped from above only, `up` on both sides:
/// `x = min(gate, limit)`, `y = clamp(up, -limit, limit)`, result `x * sigmoid(alpha * x) * (y + 1)`.
/// (The `+ 1` is part of the model: an `up` of exactly -1 gives exactly 0.)
pub(crate) fn swiglu_oai(gate: f32, up: f32) -> f32 {
    let x = gate.min(SWIGLU_LIMIT);
    let y = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
    x / (1.0 + (SWIGLU_ALPHA * -x).exp()) * (y + 1.0)
}

/// Router: `logits[e] + bias[e]`, the `k` largest (ties: the lower index), softmax over THOSE `k` values (not over all
/// experts). Returned in descending order of the biased logit, which is the order llama.cpp sums the experts in; the own
/// engine's `moe_select` sorts by expert index instead (a different float summation order, not a different result).
pub(crate) fn router_top_k(logits: &[f32], bias: &[f32], k: usize) -> Vec<(usize, f32)> {
    assert!(logits.len() == bias.len() && k >= 1 && k <= logits.len(), "router_top_k: bad shapes");
    let mut b: Vec<(usize, f32)> = logits.iter().zip(bias).map(|(l, bb)| l + bb).enumerate().collect();
    b.sort_by(|a, c| c.1.total_cmp(&a.1).then(a.0.cmp(&c.0)));
    b.truncate(k);
    let m = b[0].1;
    let ex: Vec<f32> = b.iter().map(|p| (p.1 - m).exp()).collect();
    let s: f32 = ex.iter().sum();
    b.iter().zip(&ex).map(|(p, e)| (p.0, e / s)).collect()
}

/// One expert for one token. Weights are row-major `[rows][cols]` as the GGUF stores them (`ffn_gate_exps` is
/// `[n_embd -> n_ff]`: `n_ff` rows of `n_embd`; `ffn_down_exps`: `n_embd` rows of `n_ff`).
pub(crate) struct ExpertRef<'a> {
    pub gate: &'a [f32],
    pub gate_b: &'a [f32],
    pub up: &'a [f32],
    pub up_b: &'a [f32],
    pub down: &'a [f32],
    pub down_b: &'a [f32],
}

fn matvec(w: &[f32], x: &[f32], out_len: usize) -> Vec<f32> {
    assert_eq!(w.len(), out_len * x.len(), "matvec: bad weight size");
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// `down(swiglu_oai(gate x + gate_b, up x + up_b)) + down_b`.
pub(crate) fn expert_ffn_ref(x: &[f32], e: &ExpertRef, n_ff: usize) -> Vec<f32> {
    let g: Vec<f32> = matvec(e.gate, x, n_ff).iter().zip(e.gate_b).map(|(a, b)| a + b).collect();
    let u: Vec<f32> = matvec(e.up, x, n_ff).iter().zip(e.up_b).map(|(a, b)| a + b).collect();
    let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| swiglu_oai(a, b)).collect();
    matvec(e.down, &act, x.len()).iter().zip(e.down_b).map(|(a, b)| a + b).collect()
}

/// The whole block for one token: the router (`router_w` = `n_expert` rows of `n_embd`, plus `router_b`), the chosen
/// experts weighted by the softmax and summed. The residual and the norms around it are the caller's.
pub(crate) fn moe_block_ref(x: &[f32], router_w: &[f32], router_b: &[f32], k: usize, experts: &[ExpertRef], n_ff: usize) -> Vec<f32> {
    let logits = matvec(router_w, x, experts.len());
    let mut out = vec![0.0f32; x.len()];
    for (e, w) in router_top_k(&logits, router_b, k) {
        for (o, v) in out.iter_mut().zip(expert_ffn_ref(x, &experts[e], n_ff)) {
            *o += w * v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f64) {
        assert!(((a as f64) - b).abs() <= 2e-5 * b.abs().max(1.0), "got {a}, expected {b}");
    }

    #[test]
    fn swiglu_hand_values() {
        assert_eq!(swiglu_oai(0.0, 5.0), 0.0); // x = 0
        assert_eq!(swiglu_oai(3.0, -1.0), 0.0); // (up + 1) = 0, exactly
        close(swiglu_oai(1.0, 0.0), 1.0 / (1.0 + (-1.702f64).exp())); // 0.8457957659328212 = sigmoid(1.702)
        close(swiglu_oai(1.0, 1.0), 1.6915915318656425); // twice that
        close(swiglu_oai(-1.0, 0.5), -0.23130635110076805);
        // clamps: gate 100 -> 7, up 100 -> 7 (factor 8); up -100 -> -7 (factor -6)
        close(swiglu_oai(100.0, 100.0), 55.99962502642654);
        close(swiglu_oai(2.0, -100.0), -11.61395173886525);
        // gate is NOT clamped from below: a large negative gate gives ~0 (exp overflows to inf in f32, x / inf = -0)
        let v = swiglu_oai(-100.0, 0.0);
        assert!(v.is_finite() && v.abs() < 1e-9, "{v}");
    }

    /// Teeth: the two clamps are different, and a symmetric clamp of the gate (the obvious mistake) would change this.
    #[test]
    fn gate_clamp_is_one_sided() {
        let wrong_symmetric = |g: f32, u: f32| {
            let x = g.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
            x / (1.0 + (SWIGLU_ALPHA * -x).exp()) * (u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) + 1.0)
        };
        // for gate -7.5 the right value is -7.5 * sigmoid(-12.77) = -2.1e-5, the symmetric clamp gives -7 * sigmoid(-11.9) = -4.8e-5
        assert!((swiglu_oai(-7.5, 0.0) - wrong_symmetric(-7.5, 0.0)).abs() > 1e-5);
    }

    #[test]
    fn router_picks_and_weights() {
        // logits 1,1,1 + bias 0,2,0 -> biased 1,3,1: top 2 = index 1 then (tie 0 vs 2) index 0; softmax over (3, 1)
        let r = router_top_k(&[1.0, 1.0, 1.0], &[0.0, 2.0, 0.0], 2);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 0]);
        let e2 = 2f64.exp();
        close(r[0].1, e2 / (e2 + 1.0)); // 0.8807970779778823
        close(r[1].1, 1.0 / (e2 + 1.0));
        // ties: the lowest indices; equal weights
        let t = router_top_k(&[0.0; 4], &[0.0; 4], 2);
        assert_eq!(t, vec![(0, 0.5), (1, 0.5)]);
        // k = 1 always has weight 1, whatever the logit
        assert_eq!(router_top_k(&[5.0, -3.0], &[0.0, 0.0], 1), vec![(0, 1.0)]);
    }

    #[test]
    fn softmax_is_over_the_chosen_only() {
        // 4 experts, k = 2, biased logits 0, 0, 10, 10: experts 2 and 3 get 0.5 each (a softmax over all four gives the same
        // renormalised value, but the weights must sum to 1)
        let r = router_top_k(&[0.0, 0.0, 10.0, 10.0], &[0.0; 4], 2);
        assert_eq!(r, vec![(2, 0.5), (3, 0.5)]);
        let s: f32 = router_top_k(&[0.3, -1.2, 2.2, 0.9, 1.1], &[0.1, 0.0, -0.4, 0.2, 0.0], 3).iter().map(|p| p.1).sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn expert_with_biases() {
        // n_embd 2, n_ff 1. x = (1, 2). gate row (1, 0), no bias -> 1; up row (0, 0) + bias 0 -> 0; act = swiglu(1, 0) = 0.8457957659
        // down rows (1) and (2) with biases 0.5 and -0.5 -> (0.8458 + 0.5, 1.6916 - 0.5)
        let e = ExpertRef { gate: &[1.0, 0.0], gate_b: &[0.0], up: &[0.0, 0.0], up_b: &[0.0], down: &[1.0, 2.0], down_b: &[0.5, -0.5] };
        let o = expert_ffn_ref(&[1.0, 2.0], &e, 1);
        close(o[0], 0.8457957659328212 + 0.5);
        close(o[1], 1.6915915318656425 - 0.5);
        // the up bias matters: up_b = -1 makes the activation exactly 0, so only the down bias is left
        let e2 = ExpertRef { up_b: &[-1.0], ..e };
        assert_eq!(expert_ffn_ref(&[1.0, 2.0], &e2, 1), vec![0.5, -0.5]);
    }

    #[test]
    fn block_mixes_two_experts_by_router_weight() {
        // two experts, router rows zero + equal biases -> weights 0.5 / 0.5; expert 0 outputs (0.5, -0.5), expert 1 outputs
        // (0.8458 + 0.5, 1.6916 - 0.5): the block is their average
        let e0 = ExpertRef { gate: &[1.0, 0.0], gate_b: &[0.0], up: &[0.0, 0.0], up_b: &[-1.0], down: &[1.0, 2.0], down_b: &[0.5, -0.5] };
        let e1 = ExpertRef { gate: &[1.0, 0.0], gate_b: &[0.0], up: &[0.0, 0.0], up_b: &[0.0], down: &[1.0, 2.0], down_b: &[0.5, -0.5] };
        let o = moe_block_ref(&[1.0, 2.0], &[0.0; 4], &[0.0, 0.0], 2, &[e0, e1], 1);
        close(o[0], 0.5 * (0.5 + 0.8457957659328212 + 0.5));
        close(o[1], 0.5 * (-0.5 + 1.6915915318656425 - 0.5));
        // k = 1 with a bias favouring expert 1 uses expert 1 alone
        let e0 = ExpertRef { gate: &[1.0, 0.0], gate_b: &[0.0], up: &[0.0, 0.0], up_b: &[-1.0], down: &[1.0, 2.0], down_b: &[0.5, -0.5] };
        let e1 = ExpertRef { gate: &[1.0, 0.0], gate_b: &[0.0], up: &[0.0, 0.0], up_b: &[0.0], down: &[1.0, 2.0], down_b: &[0.5, -0.5] };
        let o1 = moe_block_ref(&[1.0, 2.0], &[0.0; 4], &[0.0, 1.0], 1, &[e0, e1], 1);
        close(o1[0], 0.8457957659328212 + 0.5);
    }
}
