//! MLA (multi-head latent attention) for the own engine: the attention of DeepSeek-V2/V3 and of the GLM-5 family, as a reusable
//! unit. `deepseek2/ds2.rs` is the first user (DeepSeek-V2-Lite); `glm-dsa` (agent gl2) reuses it with another head layout and an
//! indexer in front of it.
//!
//! What MLA is, in the form this file computes (mathematically the same as llama.cpp b12606 `deepseek2.cpp` with or without the
//! absorption of the up-projections; the file format only decides which one llama.cpp runs):
//! - Every token produces ONE latent vector `c` of `kv_lora_rank` values (RMS-normalised) and ONE small rotary key `k_pe` of `qk_rope`
//!   values (RoPE applied), shared by all heads. That pair `[c | k_pe]` is the whole KV cache of the layer: `kv_lora_rank + qk_rope`
//!   f16 values per position (576 for DeepSeek-V2-Lite) instead of `n_head * (qk_nope + qk_rope + v_head)` (5120): 8.9 times less.
//! - The key of head `h` is `[W_k_h c | k_pe]` and its value is `W_v_h c` (`W_k_h`: qk_nope x rank, `W_v_h`: v_head x rank).
//! - Absorbed form (what runs here): the score of head `h` against position `t` is `scale * ((W_k_h^T q_nope_h) . c_t + q_pe_h . k_pe_t)`,
//!   the softmax runs over `t`, the context is `sum_t p_t c_t` (rank values) and the head output is `W_v_h` applied to that context.
//!   So the cache is never expanded: the per-head up-projections are applied to the query and to the context, once per token.
//!
//! The up-projections are kept as dense f32 matrices (`MlaUp`), dequantised once at load from whatever the file stores (the combined
//! `attn_kv_b` of older conversions or the split `attn_k_b` / `attn_v_b` of newer ones). Their products are plain `dot_f32` calls in
//! a fixed order, one (token, head-group) task each, so the result for a token does not depend on how a batch is cut.
//!
//! Scale: `scale` is the full softmax scale, `mscale^2 / sqrt(qk_nope + qk_rope)`, see `yarn_for_deepseek`.

use rayon::prelude::*;

use super::{gptoss::yarn::Yarn, quant::dot_f32, quant::f16_to_f32, vmath::softmax};

/// Test-only planted defects (CLAUDE.md principle 3); always false outside the tests.
#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
#[inline(always)]
pub(crate) fn planted(id: u32) -> bool {
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}

/// Shape of the attention of one model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MlaDims {
    pub n_head: usize,
    /// dimensions of each head's query/key that carry no rotation
    pub qk_nope: usize,
    /// rotated dimensions of each head's query and of the shared key
    pub qk_rope: usize,
    pub v_head: usize,
    /// width of the latent (`kv_lora_rank`)
    pub rank: usize,
    /// softmax scale: `mscale^2 / sqrt(qk_nope + qk_rope)`
    pub scale: f32,
}

impl MlaDims {
    /// Width of one head's query row: `[nope | rope]`.
    pub fn q_head(&self) -> usize {
        self.qk_nope + self.qk_rope
    }
    /// Values of one cache row: `[latent | k_pe]`.
    pub fn cache_dim(&self) -> usize {
        self.rank + self.qk_rope
    }
    /// Width of the attention output before the output projection: `n_head * v_head`.
    pub fn out_dim(&self) -> usize {
        self.n_head * self.v_head
    }
}

/// The per-head up-projections in the absorbed layout, f32.
pub(crate) struct MlaUp {
    /// `[head][c in 0..rank][j in 0..qk_nope]`: row `c` holds the weights that turn a query `nope` vector into its component on latent dim `c`
    pub k_t: Vec<f32>,
    /// `[head][r in 0..v_head][c in 0..rank]`: the value up-projection
    pub v: Vec<f32>,
}

impl MlaUp {
    /// From the combined `attn_kv_b` of older conversions: `rows(r)` gives the dequantised row `r` (`rank` values) of the
    /// `n_head * (qk_nope + v_head)` rows, per head `qk_nope` key rows then `v_head` value rows (llama.cpp `wkv_b`).
    pub fn from_combined(d: &MlaDims, mut row: impl FnMut(usize, &mut [f32])) -> MlaUp {
        let (nope, vh, rank) = (d.qk_nope, d.v_head, d.rank);
        let mut k_t = vec![0.0f32; d.n_head * rank * nope];
        let mut v = vec![0.0f32; d.n_head * vh * rank];
        let mut buf = vec![0.0f32; rank];
        for h in 0..d.n_head {
            for j in 0..nope {
                row(h * (nope + vh) + j, &mut buf);
                for c in 0..rank {
                    k_t[(h * rank + c) * nope + j] = buf[c];
                }
            }
            for r in 0..vh {
                row(h * (nope + vh) + nope + r, &mut buf);
                v[(h * vh + r) * rank..(h * vh + r + 1) * rank].copy_from_slice(&buf);
            }
        }
        MlaUp { k_t, v }
    }

    /// From the split tensors of newer conversions. `k_b`: `n_head * rank` rows of `qk_nope` values (row `h * rank + c` = the weights of
    /// latent dim `c` for head `h`, already the absorbed layout); `v_b`: `n_head * v_head` rows of `rank` values.
    pub fn from_split(d: &MlaDims, mut k_row: impl FnMut(usize, &mut [f32]), mut v_row: impl FnMut(usize, &mut [f32])) -> MlaUp {
        let mut k_t = vec![0.0f32; d.n_head * d.rank * d.qk_nope];
        for r in 0..d.n_head * d.rank {
            k_row(r, &mut k_t[r * d.qk_nope..(r + 1) * d.qk_nope]);
        }
        let mut v = vec![0.0f32; d.n_head * d.v_head * d.rank];
        for r in 0..d.n_head * d.v_head {
            v_row(r, &mut v[r * d.rank..(r + 1) * d.rank]);
        }
        MlaUp { k_t, v }
    }

    pub fn bytes(&self) -> usize {
        (self.k_t.len() + self.v.len()) * 4
    }
}

/// Splits the output of the `attn_kv_a_mqa` projection (`rank + qk_rope` values) into the latent and the rotary key, normalises the
/// latent with `norm` (RMS) and writes `[latent | k_pe]` (k_pe already rotated by `rotate`) as one f16 cache row.
/// `rotate(&mut k_pe)` is the caller's RoPE; `rms` is the engine's `rmsnorm`.
pub(crate) fn cache_row(d: &MlaDims, kv: &[f32], norm: &[f32], eps: f32, rotate: impl FnOnce(&mut [f32]), rms: impl Fn(&mut [f32], &[f32], &[f32], f32), row: &mut [u16]) {
    debug_assert!(kv.len() == d.cache_dim() && row.len() == d.cache_dim());
    let mut tmp = vec![0.0f32; d.cache_dim()];
    // planted defect 1: the rotary part is read from the START of the projection (the latent's first values) instead of after the latent
    let rope_at = if planted(1) { 0 } else { d.rank };
    let (lat, pe) = tmp.split_at_mut(d.rank);
    // planted defect 2: the latent is stored without the RMS normalisation
    if planted(2) {
        lat.copy_from_slice(&kv[..d.rank]);
    } else {
        rms(lat, &kv[..d.rank], norm, eps);
    }
    pe.copy_from_slice(&kv[rope_at..rope_at + d.qk_rope]);
    rotate(pe);
    super::f16::store_f16(&tmp, row);
}

/// The f32 copy of the first `n_pos` cache rows of a layer (the attention reads every position of the context for every head, so the
/// f16 -> f32 conversion is done once per layer and call, in parallel, not once per head).
pub(crate) fn cache_to_f32(rows: &[u16], n_pos: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_pos * dim];
    out.par_chunks_mut(dim).zip(rows[..n_pos * dim].par_chunks(dim)).for_each(|(o, r)| {
        for (a, b) in o.iter_mut().zip(r) {
            *a = f16_to_f32(*b);
        }
    });
    out
}

/// Attention of `n` consecutive tokens (positions `start..start + n`) for every head.
/// - `q`: `n * n_head * q_head`, per head `[nope | rope]`, the rope part already rotated;
/// - `cache`: f32 rows of `cache_dim` for positions `0..start + n` (`cache_to_f32`), the rows of the batch already written;
/// - `out`: `n * n_head * v_head`.
/// Token `i` sees positions `0..=start + i` (causal), so writing the whole batch's rows first changes nothing.
pub(crate) fn attend(d: &MlaDims, up: &MlaUp, q: &[f32], cache: &[f32], start: usize, n: usize, out: &mut [f32]) {
    let (nh, nope, rope, vh, rank) = (d.n_head, d.qk_nope, d.qk_rope, d.v_head, d.rank);
    let (qh, cd) = (d.q_head(), d.cache_dim());
    assert!(q.len() == n * nh * qh && out.len() == n * nh * vh && cache.len() >= (start + n) * cd, "mla: buffer sizes");
    // one task per (token, head): small enough to balance, and the arithmetic of a head never depends on the task layout
    out.par_chunks_mut(vh).enumerate().for_each_init(
        || (vec![0.0f32; rank], vec![0.0f32; rank], Vec::<f32>::new()),
        |(qa, ctx, sc), (idx, o)| {
            let (i, h) = (idx / nh, idx % nh);
            let pos = start + i;
            let np = pos + 1;
            let qrow = &q[(i * nh + h) * qh..(i * nh + h + 1) * qh];
            let (q_nope, q_pe) = (&qrow[..nope], &qrow[nope..]);
            // the query projected onto the latent space: qa[c] = sum_j k_t[h][c][j] q_nope[j]
            let kt = &up.k_t[h * rank * nope..(h + 1) * rank * nope];
            for (c, a) in qa.iter_mut().enumerate() {
                *a = dot_f32(&kt[c * nope..(c + 1) * nope], q_nope);
            }
            sc.clear();
            sc.resize(np, 0.0);
            for (t, s) in sc.iter_mut().enumerate() {
                let row = &cache[t * cd..(t + 1) * cd];
                let mut v = dot_f32(qa, &row[..rank]) + dot_f32(q_pe, &row[rank..]);
                // planted defect 3: the softmax scale without the YaRN mscale term is applied by the caller (see `scale`); here: no scale at all
                if !planted(3) {
                    v *= d.scale;
                }
                *s = v;
            }
            softmax(sc);
            ctx.fill(0.0);
            for (t, &p) in sc.iter().enumerate() {
                let lat = &cache[t * cd..t * cd + rank];
                for (a, b) in ctx.iter_mut().zip(lat) {
                    *a += p * b;
                }
            }
            let vm = &up.v[h * vh * rank..(h + 1) * vh * rank];
            for (r, x) in o.iter_mut().enumerate() {
                *x = dot_f32(&vm[r * rank..(r + 1) * rank], ctx);
            }
            let _ = rope;
            #[cfg(test)]
            {
                // planted bug of thread_tests (BURITI_PLANT_A20_THREADS=5): MLA attention differs when the pool has more than one thread
                if idx == 0 && crate::native::model::a20_plant("THREADS") == 5 && rayon::current_num_threads() > 1 {
                    o[0] += 1e-2;
                }
            }
        },
    );
}

/// YaRN parameters of a DeepSeek-V2 style file and the attention scale, from llama.cpp b12606 (`llama-context.cpp` and
/// `deepseek2.cpp`; the numbers of DeepSeek-V2-Lite are in the tests).
///
/// Inputs: the rotary width `n_rot`, `rope.freq_base`, `rope.scaling.factor`, `rope.scaling.original_context_length`, the two beta keys,
/// `rope.scaling.yarn_log_multiplier` as stored in the file (the converter writes `0.1 * mscale_all_dim`; llama.cpp divides it by 0.1
/// again, 0 = absent) and `rope.scaling.attn_factor` (1 when absent).
///
/// Returns the rotation tables' generator and the full softmax scale for a head of `q_head` dimensions:
/// - with a log multiplier (DeepSeek-V2): the rotation keeps magnitude 1 (llama.cpp cancels the factor ggml would apply) and the logits get
///   `mscale = attn_factor * (1 + 0.1 * log_mul * ln(factor))` twice, in `scale = mscale^2 / sqrt(q_head)`;
/// - without one: ggml's own magnitude `1 + 0.1 ln(factor)` stays on the rotation and `mscale` is that same value.
/// A model with no YaRN (`factor <= 1` or another scaling type) gets plain RoPE and `scale = attn_factor^2 / sqrt(q_head)`.
pub(crate) fn yarn_for_deepseek(n_rot: usize, base: f32, factor: f32, n_ctx_orig: usize, beta_fast: f32, beta_slow: f32, log_mul_file: f32, attn_factor: f32, yarn_type: bool, q_head: usize) -> (Yarn, f32) {
    if !yarn_type || !(factor > 1.0) || !factor.is_finite() {
        let y = Yarn { n_dims: n_rot, n_ctx_orig: n_ctx_orig.max(1), base, freq_scale: 1.0, ext_factor: 0.0, attn_factor, beta_fast, beta_slow, truncate: true };
        return (y, attn_factor * attn_factor / (q_head as f32).sqrt());
    }
    let ln_f = factor.ln();
    let log_mul = log_mul_file / 0.1;
    let cancel = 1.0 / (1.0 + 0.1 * ln_f);
    // the factor handed to ggml (`yarn_attn_factor`); with a log multiplier the two get_mscale terms of llama.cpp are equal and cancel
    let param = if log_mul != 0.0 { cancel } else { 1.0 } * attn_factor;
    // planted defect 4: the log multiplier is ignored (the logits get ggml's magnitude only)
    let log_mul_eff = if planted(4) { 0.0 } else { log_mul };
    let mscale = param * (1.0 + 0.1 * ln_f) * (1.0 + 0.1 * log_mul_eff * ln_f);
    let y = Yarn { n_dims: n_rot, n_ctx_orig: n_ctx_orig.max(1), base, freq_scale: 1.0 / factor, ext_factor: 1.0, attn_factor: param, beta_fast, beta_slow, truncate: true };
    (y, mscale * mscale / (q_head as f32).sqrt())
}
