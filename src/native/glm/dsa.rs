//! DSA (DeepSeek sparse attention) pieces for the two GLM-5.3 architectures: the "lightning indexer" that scores the cached keys, the
//! top-k selection, the k-pool variant of `glm5-next`, and MLA attention restricted to a selection of positions.
//!
//! Source: llama.cpp b12606 `src/models/glm-dsa.cpp`, `src/models/glm5-next.cpp` (`build_kpool_select`), `ggml_lightning_indexer`
//! (`ggml/src/ggml-cpu/ops.cpp`) and `src/llama-memory-hybrid-idx.cpp` (`set_input_kpool`: which pools and tail cells a token sees).
//!
//! The score of a cached key `k_t` for a query token with indexer queries `q_h` (one per indexer head) and per-head weights `w_h`:
//! `score_t = sum_h max(q_h . k_t, 0) * (w_h / sqrt(dim * n_head))`, heads added in order. The caller supplies `q` already rotated
//! (`glm-dsa`: RoPE of type "NORM" on the first `n_rot` of the `[rope | nope]` head layout) and `k` already layer-normalised (and
//! rotated). llama.cpp also multiplies BOTH `q` and `k` by one orthonormal Hadamard matrix before scoring (`self_k_rot_lid`, only
//! to make the cached keys easier to quantise): `(Hq) . (Hk) = q . k`, so it is the identity on the scores in exact arithmetic and it
//! is NOT reproduced (a difference can only come from the f16 rounding of llama.cpp's rotated cache). The `glm5-next` indexer has no
//! rotation and no Hadamard at all.
//!
//! `glm-dsa` selection: for the token at position `p`, the `top_k` highest scores among positions `0..=p`; with `p + 1 <= top_k` EVERY
//! position is kept, so up to a context of `top_k` (2048 for GLM-5.3) the sparse attention is the dense attention, exactly, and this
//! file does not even compute the scores then. Ties (equal scores) go to the lower position (`ggml_top_k` leaves the order of ties
//! unspecified; random weights never tie, real ones practically never do).
//!
//! `glm5-next` selection (`indexer.kpool` = 4 in the tiny model): the sequence is cut into pools of `kpool` consecutive tokens; a pool
//! is "complete" when its last token exists. The pooled key of a pool is, per channel `d`, `sum_j softmax_j(gate[j][d] + ape[j][d]) *
//! key[j][d]` (`gate` = `indexer_kpool_gate . x`, `key` = layer-normalised `indexer_attn_k . x`, `ape` = `indexer_kpool_ape`).
//! The token of rank `r` sees the pools whose last token has rank `<= r` (`(r + 1) / kpool` of them), scores them like above, keeps
//! the best `top_k / kpool`, and attends to every token of those pools PLUS (`indexer_kpool_select_tail`) the tokens of its own
//! incomplete pool (`(r + 1) % kpool` of them, itself included).

use super::planted;
use crate::native::{
    mla::{MlaDims, MlaUp},
    quant::dot_f32,
    vmath::softmax,
};
use rayon::prelude::*;

/// Scores of `n` keys (`keys`: `n * dim`) for one query: `q` is `n_head * dim` (head after head), `w` the `n_head` raw outputs of
/// `indexer_proj . x`. Appended to `out` (cleared first).
pub(crate) fn indexer_scores(n_head: usize, dim: usize, q: &[f32], w: &[f32], keys: &[f32], n: usize, out: &mut Vec<f32>) {
    assert!(q.len() == n_head * dim && w.len() == n_head && keys.len() >= n * dim, "indexer_scores: sizes");
    // planted 12: the weights are not pre-scaled; planted 13: only by 1/sqrt(dim) (the head count is forgotten)
    let pre = if planted(12) {
        1.0
    } else if planted(13) {
        1.0 / (dim as f32).sqrt()
    } else {
        1.0 / ((dim * n_head) as f32).sqrt()
    };
    out.clear();
    for t in 0..n {
        let k = &keys[t * dim..(t + 1) * dim];
        let mut score = 0f32;
        for h in 0..n_head {
            let qk = dot_f32(&q[h * dim..(h + 1) * dim], k);
            // planted 11: no ReLU on the per-head dot products
            let qk = if planted(11) { qk } else { qk.max(0.0) };
            score += qk * (w[h] * pre);
        }
        out.push(score);
    }
}

/// The `k` best positions by score (ties: lower position first), returned in increasing position order.
fn best(scores: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(k);
    order.sort_unstable();
    order
}

/// `glm-dsa`: the positions the token at position `n_vis - 1` attends to, among `0..n_vis` (increasing). `keys` holds at least
/// `n_vis` rows of `dim`.
pub(crate) fn dsa_select(n_head: usize, dim: usize, top_k: usize, q: &[f32], w: &[f32], keys: &[f32], n_vis: usize) -> Vec<usize> {
    if n_vis <= top_k {
        return (0..n_vis).collect();
    }
    let mut sc = Vec::new();
    indexer_scores(n_head, dim, q, w, keys, n_vis, &mut sc);
    // planted 10: one position too few is kept
    best(&sc, if planted(10) { top_k - 1 } else { top_k })
}

/// The pooled key of one complete pool: `keys`, `gates`, `ape` are `kpool * dim` (row `j` = member `j`), result `dim` values.
pub(crate) fn pool_key(kpool: usize, dim: usize, keys: &[f32], gates: &[f32], ape: &[f32], out: &mut [f32]) {
    assert!(keys.len() == kpool * dim && gates.len() == kpool * dim && ape.len() == kpool * dim && out.len() == dim, "pool_key: sizes");
    let mut p = vec![0f32; kpool];
    for d in 0..dim {
        for j in 0..kpool {
            // planted 16: the positional bias `ape` is not added to the gate
            p[j] = gates[j * dim + d] + if planted(16) { 0.0 } else { ape[j * dim + d] };
        }
        softmax(&mut p);
        if planted(15) {
            // planted 15: a plain mean instead of the softmax weights
            p.iter_mut().for_each(|x| *x = 1.0 / kpool as f32);
        }
        let mut acc = 0f32;
        for j in 0..kpool {
            acc += p[j] * keys[j * dim + d];
        }
        out[d] = acc;
    }
}

/// What `glm5-next` keeps for the token of rank `r` (increasing positions, ranks = positions in a sequence that starts at 0).
/// `pooled`: the pooled keys of the complete pools, `dim` values each (at least `(r + 1) / kpool` rows are read).
pub(crate) fn pool_select(n_head: usize, dim: usize, kpool: usize, top_k: usize, select_tail: bool, q: &[f32], w: &[f32], pooled: &[f32], r: usize) -> Vec<usize> {
    // planted 18: the pool that ends exactly at the token is treated as not yet visible
    let nv = if planted(18) { r / kpool } else { (r + 1) / kpool };
    let n_top = (top_k / kpool).max(1);
    let mut pools: Vec<usize> = if nv <= n_top {
        (0..nv).collect()
    } else {
        let mut sc = Vec::new();
        indexer_scores(n_head, dim, q, w, pooled, nv, &mut sc);
        best(&sc, n_top)
    };
    pools.sort_unstable();
    let mut out: Vec<usize> = pools.iter().flat_map(|&p| p * kpool..(p + 1) * kpool).collect();
    // planted 17: the incomplete tail pool is left out
    if select_tail && !planted(17) {
        let n_tail = (r + 1) % kpool;
        out.extend(r + 1 - n_tail..=r); // empty when the token completes its pool
    }
    out
}

/// Attention of `n` consecutive tokens (positions `start..start + n`) over the positions in `sel[i]` (increasing, each `<= start + i`),
/// every head: the same arithmetic, in the same order, as `mla::attend` restricted to those positions, so with `sel[i] = 0..=start + i`
/// the result is bit-for-bit the dense one. `q`, `cache`, `out` are laid out as in `mla::attend`.
pub(crate) fn attend_selected(d: &MlaDims, up: &MlaUp, q: &[f32], cache: &[f32], start: usize, n: usize, sel: &[Vec<usize>], out: &mut [f32]) {
    let (nh, nope, vh, rank) = (d.n_head, d.qk_nope, d.v_head, d.rank);
    let (qh, cd) = (d.q_head(), d.cache_dim());
    assert!(q.len() == n * nh * qh && out.len() == n * nh * vh && cache.len() >= (start + n) * cd && sel.len() == n, "attend_selected: sizes");
    out.par_chunks_mut(vh).enumerate().for_each_init(
        || (vec![0.0f32; rank], vec![0.0f32; rank], Vec::<f32>::new()),
        |(qa, ctx, sc), (idx, o)| {
            let (i, h) = (idx / nh, idx % nh);
            let pos = start + i;
            let mut positions: &[usize] = &sel[i];
            // planted 14: the last selected position is dropped
            if planted(14) && positions.len() > 1 {
                positions = &positions[..positions.len() - 1];
            }
            debug_assert!(positions.iter().all(|&t| t <= pos) && positions.windows(2).all(|w| w[0] < w[1]));
            let qrow = &q[(i * nh + h) * qh..(i * nh + h + 1) * qh];
            let (q_nope, q_pe) = (&qrow[..nope], &qrow[nope..]);
            let kt = &up.k_t[h * rank * nope..(h + 1) * rank * nope];
            for (c, a) in qa.iter_mut().enumerate() {
                *a = dot_f32(&kt[c * nope..(c + 1) * nope], q_nope);
            }
            sc.clear();
            sc.resize(positions.len(), 0.0);
            for (s, &t) in sc.iter_mut().zip(positions) {
                let row = &cache[t * cd..(t + 1) * cd];
                *s = (dot_f32(qa, &row[..rank]) + dot_f32(q_pe, &row[rank..])) * d.scale;
            }
            softmax(sc);
            ctx.fill(0.0);
            for (&p, &t) in sc.iter().zip(positions) {
                let lat = &cache[t * cd..t * cd + rank];
                for (a, b) in ctx.iter_mut().zip(lat) {
                    *a += p * b;
                }
            }
            let vm = &up.v[h * vh * rank..(h + 1) * vh * rank];
            for (r, x) in o.iter_mut().enumerate() {
                *x = dot_f32(&vm[r * rank..(r + 1) * rank], ctx);
            }
        },
    );
}
