//! The MoE feed-forward of the DeepSeek-V2 family, forward and backward: a softmax router over all the experts, the `k` largest
//! chosen, plus the shared expert that every token uses (`moe_batch_ds2`, `src/native/deepseek2/ds2.rs:340-392`).
//!
//! `out = sum over the chosen e of (w_e * scale) * expert_e(x) + shared(x)`, with `w_e` the router probability of expert `e` (softmax
//! over ALL the experts; divided by the sum over the chosen ones only when the model says `expert_weights_norm`).
//!
//! The gradient: the choice itself (which experts) has no derivative, everything else has.
//! - every chosen expert gets the gradient of its output times `w_e * scale`;
//! - the router gets the gradient of the weights. With `a_e = dOut . expert_e(x)`:
//!   without the renormalisation `dL/dlogit_j = scale * ([j chosen] a_j p_j - p_j * sum over the chosen e of a_e p_e)`: the first term
//!   touches the chosen experts only, the second one touches EVERY router row, because the softmax normaliser has every logit in it;
//!   with the renormalisation the weights are a softmax over the chosen logits alone and only those rows get a gradient:
//!   `dL/dlogit_j = scale * w_j * (a_j - sum over the chosen e of a_e w_e)`;
//! - the shared expert is a plain SwiGLU.
//! No load-balance loss here (item DS-6 of the roadmap): it would be one more term on the router logits.

use super::blocks::{linear_bwd, linear_fwd, swiglu_bwd, swiglu_fwd, SwigluTape};
use super::{axpy, tt_plant, Real, Span};

/// The parameters of the MoE feed-forward of one layer.
#[derive(Clone, Debug)]
pub(crate) struct MoeIx {
    /// `ffn_gate_inp`: `n_expert` rows of `n_embd`
    pub gate_inp: Span,
    /// `ffn_gate_exps`, `ffn_up_exps`: expert after expert, each `n_ff_exp` rows of `n_embd`
    pub gate: Span,
    pub up: Span,
    /// `ffn_down_exps`: expert after expert, each `n_embd` rows of `n_ff_exp`
    pub down: Span,
    /// the shared expert: `ffn_gate_shexp`, `ffn_up_shexp` (`n_ff_sh` rows of `n_embd`), `ffn_down_shexp` (`n_embd` rows of `n_ff_sh`)
    pub sh_gate: Span,
    pub sh_up: Span,
    pub sh_down: Span,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeShape {
    pub e: usize,
    pub ne: usize,
    /// experts used by a token
    pub k: usize,
    pub nf: usize,
    /// width of the shared expert (`n_ff_exp * n_shared`)
    pub nfs: usize,
    /// `expert_weights_norm`
    pub norm: bool,
}

/// The router decision of one token, the engine's `moe_select` (`src/native/model.rs:312`) in any float type: softmax over ALL the
/// logits, the `k` largest (a tie goes to the lower index), divided by their sum when `norm`. Returns the probabilities of all the
/// experts and the chosen `(expert, weight)` in index order (the order of the sum).
pub(crate) fn select<T: Real>(logits: &[T], k: usize, norm: bool) -> (Vec<T>, Vec<(usize, T)>) {
    assert!(!logits.is_empty() && k >= 1 && k <= logits.len(), "tinytrain: router shapes");
    let mut max = logits[0];
    for &x in logits {
        if x > max {
            max = x;
        }
    }
    let mut probs: Vec<T> = logits.iter().map(|&x| (x - max).exp()).collect();
    let mut sum = T::ZERO;
    for &v in &probs {
        sum += v;
    }
    for v in probs.iter_mut() {
        *v = *v / sum;
    }
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    order.truncate(k);
    let mut picks: Vec<(usize, T)> = order.iter().map(|&i| (i, probs[i])).collect();
    if norm {
        let mut s = T::ZERO;
        for &(_, v) in &picks {
            s += v;
        }
        for pk in picks.iter_mut() {
            pk.1 = pk.1 / s;
        }
    }
    picks.sort_by_key(|pk| pk.0);
    (probs, picks)
}

/// What the backward needs from the forward.
pub(crate) struct MoeTape<T> {
    /// `[token][expert]`: the router probabilities of all the experts
    pub(crate) probs: Vec<T>,
    /// per token: the chosen `(expert, weight)` in index order; the weight is the router's, before `scale`
    pub(crate) picks: Vec<Vec<(usize, T)>>,
    /// per token and chosen expert: the tape and the output of the expert
    outs: Vec<Vec<(SwigluTape<T>, Vec<T>)>>,
    sh: SwigluTape<T>,
    /// the renormalisation the forward really applied
    norm: bool,
}

/// The feed-forward of `xn.len() / e` tokens; `xn` is the layer state already normalised by `ffn_norm`; `y` is overwritten.
pub(crate) fn moe_fwd<T: Real>(s: &MoeShape, ix: &MoeIx, p: &[T], scale: T, xn: &[T], y: &mut [T]) -> MoeTape<T> {
    let (e, ne, nf, nfs) = (s.e, s.ne, s.nf, s.nfs);
    assert!(e > 0 && xn.len() % e == 0 && y.len() == xn.len(), "tinytrain: MoE shapes");
    assert!(ix.gate_inp.len() == ne * e && ix.gate.len() == ne * nf * e && ix.up.len() == ne * nf * e && ix.down.len() == ne * e * nf, "tinytrain: MoE shapes");
    let t = xn.len() / e;
    let norm = s.norm != tt_plant(31);
    for x in y.iter_mut() {
        *x = T::ZERO;
    }
    let gi = &p[ix.gate_inp.r()];
    let mut logits = vec![T::ZERO; ne];
    let mut probs = Vec::with_capacity(t * ne);
    let mut picks_all = Vec::with_capacity(t);
    let mut outs_all = Vec::with_capacity(t);
    for i in 0..t {
        let xr = &xn[i * e..(i + 1) * e];
        linear_fwd(gi, ne, e, xr, &mut logits);
        let (pr, picks) = select(&logits, s.k, norm);
        let yr = &mut y[i * e..(i + 1) * e];
        let mut outs = Vec::with_capacity(picks.len());
        for &(x, w) in &picks {
            let (og, ou, od) = (ix.gate.off + x * nf * e, ix.up.off + x * nf * e, ix.down.off + x * e * nf);
            let mut f = vec![T::ZERO; e];
            let tape = swiglu_fwd(&p[og..og + nf * e], &p[ou..ou + nf * e], &p[od..od + e * nf], nf, e, xr, &mut f);
            axpy(w * scale, &f, yr);
            outs.push((tape, f));
        }
        probs.extend_from_slice(&pr);
        picks_all.push(picks);
        outs_all.push(outs);
    }
    // the shared expert: a dense SwiGLU on every token, added to the routed sum
    let mut sh_out = vec![T::ZERO; t * e];
    let sh = swiglu_fwd(&p[ix.sh_gate.r()], &p[ix.sh_up.r()], &p[ix.sh_down.r()], nfs, e, xn, &mut sh_out);
    for (a, b) in y.iter_mut().zip(&sh_out) {
        *a += *b;
    }
    MoeTape { probs, picks: picks_all, outs: outs_all, sh, norm }
}

/// Backward of `moe_fwd`: `dy` is the gradient of its output; weight gradients are ADDED to `g`, the gradient of the input to `dxn`.
pub(crate) fn moe_bwd<T: Real>(s: &MoeShape, ix: &MoeIx, p: &[T], scale: T, xn: &[T], tp: &MoeTape<T>, dy: &[T], g: &mut [T], dxn: &mut [T]) {
    let (e, ne, nf, nfs) = (s.e, s.ne, s.nf, s.nfs);
    assert!(e > 0 && xn.len() % e == 0 && dy.len() == xn.len() && dxn.len() == xn.len() && g.len() == p.len(), "tinytrain: MoE shapes");
    let t = xn.len() / e;
    assert!(tp.picks.len() == t && tp.probs.len() == t * ne, "tinytrain: the tape does not belong to this input");
    let (no_router, no_normaliser, no_shared, no_weight) = (tt_plant(13), tt_plant(14), tt_plant(15), tt_plant(16));
    let gi = &p[ix.gate_inp.r()];
    let mut dlog = vec![T::ZERO; ne];
    for i in 0..t {
        let xr = &xn[i * e..(i + 1) * e];
        let dyr = &dy[i * e..(i + 1) * e];
        let pr = &tp.probs[i * ne..(i + 1) * ne];
        let picks = &tp.picks[i];
        let outs = &tp.outs[i];
        // a_e = dOut . expert_e(x), and its mean under the weights
        let a: Vec<T> = outs.iter().map(|(_, f)| T::dot(dyr, f)).collect();
        let mut mean = T::ZERO;
        for (j, &(_, w)) in picks.iter().enumerate() {
            mean += a[j] * w;
        }
        if no_normaliser {
            mean = T::ZERO;
        }
        if tp.norm {
            for d in dlog.iter_mut() {
                *d = T::ZERO;
            }
            for (j, &(x, w)) in picks.iter().enumerate() {
                dlog[x] = scale * w * (a[j] - mean);
            }
        } else {
            for (d, &pj) in dlog.iter_mut().zip(pr) {
                *d = -(scale * pj * mean);
            }
            for (j, &(x, w)) in picks.iter().enumerate() {
                dlog[x] += scale * w * a[j];
            }
        }
        if !no_router {
            linear_bwd(gi, ne, e, xr, &dlog, &mut g[ix.gate_inp.r()], Some(&mut dxn[i * e..(i + 1) * e]));
        }
        for (j, &(x, w)) in picks.iter().enumerate() {
            let ws = if no_weight { T::ONE } else { w * scale };
            let df: Vec<T> = dyr.iter().map(|d| *d * ws).collect();
            let (og, ou, od) = (ix.gate.off + x * nf * e, ix.up.off + x * nf * e, ix.down.off + x * e * nf);
            swiglu_bwd(&p[og..og + nf * e], &p[ou..ou + nf * e], &p[od..od + e * nf], nf, e, xr, &outs[j].0, &df, g, og, ou, od, &mut dxn[i * e..(i + 1) * e]);
        }
    }
    if !no_shared {
        swiglu_bwd(&p[ix.sh_gate.r()], &p[ix.sh_up.r()], &p[ix.sh_down.r()], nfs, e, xn, &tp.sh, dy, g, ix.sh_gate.off, ix.sh_up.off, ix.sh_down.off, dxn);
    }
}
