//! MLA (multi-head latent attention), forward and backward: the attention of the DeepSeek-V2 family.
//!
//! The function is the one of the engine (`src/native/deepseek2/ds2.rs:430-466` and `src/native/mla.rs:156-207`), for a sequence that
//! starts at position 0:
//! - the query: `q = attn_q xn`, or `attn_q_b(rmsnorm(attn_q_a xn))` for a model with a low-rank query; per head `[nope | rope]`;
//! - `kv = attn_kv_a_mqa xn` = `[latent (rank) | k_pe (rope)]`; the latent is RMS-normalised (`attn_kv_a_norm`); the `rope` part of
//!   every head's query and the ONE `k_pe` of the token (shared by all heads: the decoupled RoPE) are rotated on adjacent pairs;
//! - the key of head `h` is `[W_k_h c | k_pe]` and its value is `W_v_h c` (`c` = the normalised latent); the softmax scale is
//!   `1 / sqrt(nope + rope)`; the output projection is `attn_output`.
//!
//! The engine never builds the keys and values (it applies `W_k_h` to the query and `W_v_h` to the context: the absorbed form). Here
//! they are built, token by token, and the plain attention block does the rest: the same function, a simpler backward. The stored
//! layout of the two up-projections is the one of the split tensors of a GGUF file (`MlaUp::from_split`, `src/native/mla.rs:102`):
//! `attn_k_b` row `h * rank + c` holds the `nope` weights of latent dimension `c` for head `h`; `attn_v_b` row `h * v_head + r` holds
//! `rank` values.

use super::blocks::{attn_bwd, attn_fwd, linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd, rope_bwd, rope_fwd};
use super::{axpy, tt_plant, Real, Span};

/// Where the query projection lives in the parameter vector.
#[derive(Clone, Debug)]
pub(crate) enum QIx {
    /// `attn_q`: `n_head * q_head` rows of `n_embd`
    Plain(Span),
    /// `attn_q_a` (`q_rank x n_embd`), `attn_q_a_norm` (`q_rank`), `attn_q_b` (`n_head * q_head x q_rank`)
    Lora { a: Span, norm: Span, b: Span },
}

/// The parameters of the attention of one layer.
#[derive(Clone, Debug)]
pub(crate) struct AttnIx {
    pub q: QIx,
    /// `attn_kv_a_mqa`: `rank + rope` rows of `n_embd`
    pub kv_a: Span,
    /// `attn_kv_a_norm`: `rank`
    pub kv_norm: Span,
    /// `attn_k_b`: `n_head * rank` rows of `nope`
    pub k_b: Span,
    /// `attn_v_b`: `n_head * v_head` rows of `rank`
    pub v_b: Span,
    /// `attn_output`: `n_embd` rows of `n_head * v_head`
    pub wo: Span,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MlaShape {
    pub e: usize,
    pub nh: usize,
    pub nope: usize,
    pub rope: usize,
    pub vh: usize,
    pub rank: usize,
}

/// What the backward needs from the forward.
pub(crate) struct MlaTape<T> {
    /// low-rank query only: the projection before its norm, the factor of the norm, the normalised projection
    qa: Vec<T>,
    rstd_q: Vec<T>,
    qn: Vec<T>,
    /// `[token][head][nope | rope]`, the rope part rotated
    q: Vec<T>,
    /// the latent before its norm, the factor of the norm, the normalised latent
    lat: Vec<T>,
    rstd_c: Vec<T>,
    c: Vec<T>,
    /// the expanded keys `[token][head][nope | rope]` and values `[token][head][v_head]`
    k: Vec<T>,
    v: Vec<T>,
    /// `[token][head][token]`
    pub(crate) probs: Vec<T>,
    att: Vec<T>,
}

/// The attention of `xn.len() / e` tokens at positions `0..`. `xn` is the layer input already normalised by `attn_norm`; `cs` holds the
/// `(sin, cos)` of every rotary pair, position after position; `y` (`[token][n_embd]`) is overwritten with the output of `attn_output`.
pub(crate) fn mla_fwd<T: Real>(s: &MlaShape, ix: &AttnIx, p: &[T], xn: &[T], cs: &[(T, T)], scale: T, eps: T, y: &mut [T]) -> MlaTape<T> {
    let (e, nh, nope, rope, vh, rank) = (s.e, s.nh, s.nope, s.rope, s.vh, s.rank);
    let (qh, cd, half) = (nope + rope, rank + rope, rope / 2);
    assert!(e > 0 && xn.len() % e == 0 && y.len() == xn.len(), "tinytrain: MLA shapes");
    let t = xn.len() / e;
    assert!(cs.len() >= t * half, "tinytrain: the rotary table is shorter than the sequence");

    let (mut qa, mut rstd_q, mut qn) = (Vec::new(), Vec::new(), Vec::new());
    let mut q = vec![T::ZERO; t * nh * qh];
    match &ix.q {
        QIx::Plain(w) => linear_fwd(&p[w.r()], nh * qh, e, xn, &mut q),
        QIx::Lora { a, norm, b } => {
            let ql = a.rows;
            qa = vec![T::ZERO; t * ql];
            linear_fwd(&p[a.r()], ql, e, xn, &mut qa);
            qn = vec![T::ZERO; t * ql];
            rstd_q = vec![T::ZERO; t];
            rmsnorm_fwd(&qa, &p[norm.r()], eps, &mut qn, &mut rstd_q);
            linear_fwd(&p[b.r()], nh * qh, ql, &qn, &mut q);
        }
    }

    let mut kv = vec![T::ZERO; t * cd];
    linear_fwd(&p[ix.kv_a.r()], cd, e, xn, &mut kv);
    let mut lat = vec![T::ZERO; t * rank];
    let mut kpe = vec![T::ZERO; t * rope];
    for i in 0..t {
        lat[i * rank..(i + 1) * rank].copy_from_slice(&kv[i * cd..i * cd + rank]);
        kpe[i * rope..(i + 1) * rope].copy_from_slice(&kv[i * cd + rank..(i + 1) * cd]);
        let cs_i = &cs[i * half..(i + 1) * half];
        rope_fwd(&mut kpe[i * rope..(i + 1) * rope], cs_i);
        for h in 0..nh {
            rope_fwd(&mut q[(i * nh + h) * qh + nope..(i * nh + h + 1) * qh], cs_i);
        }
    }
    let mut c = vec![T::ZERO; t * rank];
    let mut rstd_c = vec![T::ZERO; t];
    rmsnorm_fwd(&lat, &p[ix.kv_norm.r()], eps, &mut c, &mut rstd_c);

    // the keys and the values of every head, from the latent
    let (kb, vb) = (&p[ix.k_b.r()], &p[ix.v_b.r()]);
    assert!(kb.len() == nh * rank * nope && vb.len() == nh * vh * rank, "tinytrain: MLA up-projection shapes");
    let mut k = vec![T::ZERO; t * nh * qh];
    let mut v = vec![T::ZERO; t * nh * vh];
    for i in 0..t {
        let ci = &c[i * rank..(i + 1) * rank];
        for h in 0..nh {
            let kr = &mut k[(i * nh + h) * qh..(i * nh + h + 1) * qh];
            let (kn, kp) = kr.split_at_mut(nope);
            for cc in 0..rank {
                axpy(ci[cc], &kb[(h * rank + cc) * nope..(h * rank + cc + 1) * nope], kn);
            }
            kp.copy_from_slice(&kpe[i * rope..(i + 1) * rope]);
            linear_fwd(&vb[h * vh * rank..(h + 1) * vh * rank], vh, rank, ci, &mut v[(i * nh + h) * vh..(i * nh + h + 1) * vh]);
        }
    }

    let mut att = vec![T::ZERO; t * nh * vh];
    let mut probs = vec![T::ZERO; t * nh * t];
    attn_fwd(t, nh, qh, vh, scale, &q, &k, &v, &mut att, &mut probs);
    linear_fwd(&p[ix.wo.r()], e, nh * vh, &att, y);
    MlaTape { qa, rstd_q, qn, q, lat, rstd_c, c, k, v, probs, att }
}

/// Backward of `mla_fwd`: `dy` is the gradient of its output; the gradients of the weights are ADDED to the flat gradient vector `g`
/// (same layout as `p`) and the gradient of the input to `dxn`.
pub(crate) fn mla_bwd<T: Real>(s: &MlaShape, ix: &AttnIx, p: &[T], xn: &[T], cs: &[(T, T)], scale: T, tp: &MlaTape<T>, dy: &[T], g: &mut [T], dxn: &mut [T]) {
    let (e, nh, nope, rope, vh, rank) = (s.e, s.nh, s.nope, s.rope, s.vh, s.rank);
    let (qh, cd, half) = (nope + rope, rank + rope, rope / 2);
    assert!(e > 0 && xn.len() % e == 0 && dy.len() == xn.len() && dxn.len() == xn.len() && g.len() == p.len(), "tinytrain: MLA shapes");
    let t = xn.len() / e;

    let mut datt = vec![T::ZERO; t * nh * vh];
    linear_bwd(&p[ix.wo.r()], e, nh * vh, &tp.att, dy, &mut g[ix.wo.r()], Some(&mut datt));
    let (mut dq, mut dk, mut dv) = (vec![T::ZERO; t * nh * qh], vec![T::ZERO; t * nh * qh], vec![T::ZERO; t * nh * vh]);
    attn_bwd(t, nh, qh, vh, scale, &tp.q, &tp.k, &tp.v, &tp.probs, &datt, &mut dq, &mut dk, &mut dv);

    // back through the expansion: every head's key and value came from the ONE latent and the ONE rotary key of the token
    let (first_head_only, no_value_path) = (tt_plant(8), tt_plant(9));
    let (kb, vb) = (&p[ix.k_b.r()], &p[ix.v_b.r()]);
    let mut dc = vec![T::ZERO; t * rank];
    let mut dkpe = vec![T::ZERO; t * rope];
    for i in 0..t {
        let ci = &tp.c[i * rank..(i + 1) * rank];
        let cs_i = &cs[i * half..(i + 1) * half];
        for h in 0..nh {
            let dkr = &dk[(i * nh + h) * qh..(i * nh + h + 1) * qh];
            let (dkn, dkp) = dkr.split_at(nope);
            for cc in 0..rank {
                let row = (h * rank + cc) * nope;
                axpy(ci[cc], dkn, &mut g[ix.k_b.off + row..ix.k_b.off + row + nope]);
                dc[i * rank + cc] += T::dot(&kb[row..row + nope], dkn);
            }
            if !(first_head_only && h > 0) {
                for (a, b) in dkpe[i * rope..(i + 1) * rope].iter_mut().zip(dkp) {
                    *a += *b;
                }
            }
            let dvr = &dv[(i * nh + h) * vh..(i * nh + h + 1) * vh];
            let gv = &mut g[ix.v_b.off + h * vh * rank..ix.v_b.off + (h + 1) * vh * rank];
            let dci = if no_value_path { None } else { Some(&mut dc[i * rank..(i + 1) * rank]) };
            linear_bwd(&vb[h * vh * rank..(h + 1) * vh * rank], vh, rank, ci, dvr, gv, dci);
        }
        rope_bwd(&mut dkpe[i * rope..(i + 1) * rope], cs_i);
        for h in 0..nh {
            rope_bwd(&mut dq[(i * nh + h) * qh + nope..(i * nh + h + 1) * qh], cs_i);
        }
    }

    // the latent norm, then the one projection that made `[latent | k_pe]`
    let mut dlat = vec![T::ZERO; t * rank];
    rmsnorm_bwd(&tp.lat, &p[ix.kv_norm.r()], &tp.rstd_c, &dc, &mut g[ix.kv_norm.r()], &mut dlat);
    let mut dkv = vec![T::ZERO; t * cd];
    for i in 0..t {
        dkv[i * cd..i * cd + rank].copy_from_slice(&dlat[i * rank..(i + 1) * rank]);
        dkv[i * cd + rank..(i + 1) * cd].copy_from_slice(&dkpe[i * rope..(i + 1) * rope]);
    }
    linear_bwd(&p[ix.kv_a.r()], cd, e, xn, &dkv, &mut g[ix.kv_a.r()], Some(&mut *dxn));

    // the query
    match &ix.q {
        QIx::Plain(w) => linear_bwd(&p[w.r()], nh * qh, e, xn, &dq, &mut g[w.r()], Some(dxn)),
        QIx::Lora { a, norm, b } => {
            let ql = a.rows;
            let mut dqn = vec![T::ZERO; t * ql];
            linear_bwd(&p[b.r()], nh * qh, ql, &tp.qn, &dq, &mut g[b.r()], Some(&mut dqn));
            let mut dqa = vec![T::ZERO; t * ql];
            if tt_plant(10) {
                dqa.copy_from_slice(&dqn);
            } else {
                rmsnorm_bwd(&tp.qa, &p[norm.r()], &tp.rstd_q, &dqn, &mut g[norm.r()], &mut dqa);
            }
            linear_bwd(&p[a.r()], ql, e, xn, &dqa, &mut g[a.r()], Some(dxn));
        }
    }
}
