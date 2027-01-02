//! Inkling 2 (`general.architecture` = `inkling2` or `inkling2_loop`, Thinking Machines) in the own engine: loader, forward pass and session
//! state. Child module of `model.rs` (it sees the private `Tensor`, `Session`, `Expert`...). Round a46, stage 1 of
//! the study file of the development folder (not published). EXPERIMENTAL: written from the llama.cpp b13683 sources read as text and from the header of a real file,
//! checked against a naive f64 reference on synthetic models, NEVER run on real weights and never compared with llama.cpp.
//!
//! STAGE 1 = the NON-loop graph. STAGE 2 (round a47) = the loop of `inkling2_loop` (`loop.count` passes over the core layers `[loop.start,
//! loop.end)`, weights shared, every visit with its OWN KV cache and convolution state, the `bank` mix and the `control` gates), written from
//! `src/models/inkling2-loop.cpp` and `build_layer` / `control` of `inkling2.cpp` (b13683): see `forward_batch_ink`, `ink_control` and the
//! `Ink::slot_of` / `Ink::phys` maps. STAGE 3 = the tokenizer arm and the chat format (`chat.rs`, written from
//! `thinkingmachines-Inkling-2-Small.jinja` and `common/parsers/inkling.cpp`). The loop and the chat format are WRITTEN, TESTED ONLY ON
//! SYNTHETIC DATA: no real Inkling 2 file was ever run and nothing was compared with llama.cpp. The coded error `err_inkling2_loop` is no longer
//! produced (every loop configuration of the file format runs); `loop.varying` is ignored like llama.cpp does (a fixed `loop.count` passes).
//!
//! Formulas, each with the llama.cpp file and function it was read from (the local copy of the llama.cpp sources, MIT):
//! - GGUF key prefix: the architecture string itself (`inkling2.` or `inkling2_loop.`), `llama-arch.cpp` key table (`%s.`).
//! - Layer order, depth mix, block start, attention, conv, FFN, output: `src_models_inkling2.cpp` (`graph::build_layer`, `build_output`, `mix`,
//!   `convolve`, `clip`).
//! - SITU: `src_llama-graph.cpp` `build_moe_ffn`, case `LLM_FFN_SITU`: `situ(g, u) = beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb)`
//!   (`beta = situ_beta`, `lb = situ_linear_beta`; the `lb` factor is skipped when `lb <= 0`; the code multiplies by `1/beta` and `1/lb`).
//! - Which half of `ffn_gate_up_exps` is the gate: the same function, "merged gate_up path": the FIRST `n_ff` rows of an expert are the gate (the
//!   `cur` view at offset 0), the NEXT `n_ff` rows the up (offset `n_ff`). The converter de-interleaves the checkpoint `w13` (`conversion_inkling2.py`,
//!   `reshape(E, inter, 2, hidden).transpose(1, 2)`), so half 0 of each pair comes first.
//! - Relative distance to bias row: `llama-kv-cache.cpp` `set_input_relative_pos` (b13683, fetched as text): `distance = pos_query - pos_key`
//!   (-1 for an empty cell); the index is `distance` when `0 <= distance < extent`, else `extent`, which is the padded ZERO row
//!   (`ggml_pad(attn_rel_bias, 0, 1, 0, 0)` in `build_layer`). `extent` = `sliding_window` for SWA layers, `relative_extent` for full ones.
//! - The bias against the scale: `ggml-cpu/ops.cpp` flash-attention kernel: `s = (q . k) * scale; s += mask + bias[bin]`. The bias is added AFTER
//!   the `1/sqrt(hd)` scale. The bias has the sink logit subtracted (`bias = bias - sinks`, per head and per token) and the softmax gets a ZERO
//!   sink logit (`zero_sinks`): `p_j = exp(s_j) / (1 + sum exp(s_i))` with the folded `s`.
//! - `bias[d, head, token] = sum_r attn_rel_bias[r, d] * R[r, head, token]` (`ggml_mul_mat(pad(attn_rel_bias), Rcur)`).
//! - Conv tap orientation: `ops.cpp` `ggml_compute_forward_ssm_conv_t`: `out[t] = sum_k x_padded[t + k] * w[k]` with the history first, so tap
//!   `n_conv - 1` multiplies the CURRENT token (the converter's `flip(0).T` is already in the file). Dynamic taps (`build_layer.convolve`): tap
//!   `lag` of head `h` is `proj[h * n_conv + lag]` and multiplies the input `lag` tokens back (lag 0 = current). Result
//!   `(x + static + dynamic) / sqrt((dynamic ? 2 : 1) * n_conv + 1)`.
//! - Clip: `clip()` in `inkling2.cpp` + `ops.cpp` `l2_norm`: `t * x' / max(|x'|, t)` with `x' = x * per_channel_scale` (the norm is summed in f64).
//! - tau: `build_inputs`: `1 + alpha * ln(max(1, (pos + 1) / floor))`, multiplies Q and R of the FULL layers after the clip.
//! - Router: `build_moe_ffn`: sigmoid of the f32 logits; the selection score is `p + exp_probs_b`; the weights are the unbiased `p` of the picked
//!   experts divided by `(sum + 1e-20)` (`expert_weights_norm_eps`, an ADDED epsilon, not Laguna's clamp), then times `expert_weights_scale`.
//! - Depth mix: `mix()`: states `[rms(b_last), ..., rms(b_0), rms(cur)]` (plain RMS, eps 1e-6 fixed), `softmax(state . query / sqrt(n_embd))`, the
//!   weighted sum of the NORMALISED states.
//! - Final logits: `build_output`: mix with `output_res_query`, `output_norm`, `output` (F32 accumulation), then `cap * tanh(x / cap)` if the cap is
//!   not zero, then only the unpadded vocabulary is kept.
//! - Loop (`inkling2-loop.cpp`, `models.h`): `LOOP_CTRL_Q, K, V, FFN = 0, 1, 2, 3` index the four rows of `loop_msg_query` and the four
//!   `loop_<c>_ctrl_{down,gain,forget}` tensors (F32, `down` is `{2 n_embd, rank}`, `gain` and `forget` are `{rank, n_embd}`). Cache slot of core
//!   layer `ip` in pass `p > 0`: `n_phys + (p - 1) (end - start) + (ip - start)`. Pass `p > 0` restarts from the prelude output and the prelude
//!   blocks; `bank = blocks[prelude_blocks + 1 ..]` and `bank_out = cur` of the PREVIOUS pass; `messages = mix(bank, bank_out, loop_msg_query[ip])`
//!   (the same depth softmax as `mix`, 4 queries, `bank` empty when the core is one block, then `[norm(bank_out)]` alone). In `build_layer`, with
//!   messages: each attention input `j` (after the depth mix) becomes `control(input_j, message_j)` BEFORE its norm (a sliding layer then norms the
//!   three inputs one by one), and the FFN input `control(x, message_ffn)` before `ffn_norm`. `control(cur, msg) = (cur - tanh(forget g) cur) +
//!   tanh(gain g) msg` with `g = down . [rms(cur); rms(msg)]` (plain RMS, eps 1e-6, no weight). The prelude and the epilogue run once, the epilogue
//!   continues from the LAST pass (`cur` and `blocks`). `loop.varying` is not read by the graph.
//! - The NVFP4 expert tensors (round a47, `nvfp4.rs`): the converter (`conversion_inkling2.py`) writes `blk.N.ffn_gate_up_exps.weight` and
//!   `blk.N.ffn_down_exps.weight` as NVFP4 plus an F32 `.scale` tensor per weight tensor (`outer_scale = amax / outer_scale_denominator`, one value
//!   per expert); `build_lora_mm_id` hands it to `ggml_mul_mat_id_ext`, whose CPU kernel multiplies the matrix product of the selected expert by it
//!   (`OuterScale::apply`, called in `ink_moe`: gate and up halves before SITU, the down projection before the routing weight). An NVFP4 weight
//!   without its `.scale` tensor, an NVFP4 tensor outside the experts and a (guessed name) `.input_scale` tensor are refused with `err_inkling2_config`.
//!   Q2_0 and other types without a kernel are still refused by `load_tensor` with the coded error `err_quant`. Written, tested only on synthetic data.
//!
//! Memory note (stage 1): every layer keeps K and V for the whole context, also the sliding ones (no ring); the window is a mask. Attention is
//! plain scalar f32 code over the f16 cache (correctness first); the projections and the experts use the engine's `matmat`.
//! Not covered: loop, tool calls, chat template, GPU, 8-bit KV cache, LoRA, embeddings, speculative decoding, the pipeline split, vision, MTP.

use super::qwen35::{new_rec_with, sigmoid, Rec, RecSlot};
use super::*;

/// The chat format and the output splitter (stage 3).
#[path = "chat.rs"]
pub(crate) mod chat;

/// Test-only planted defects (CLAUDE.md principle 3): `BURITI_PLANT_A46_INK=<id>` or `PLANT`; always false outside the tests.
#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The tests of the `inkling2` tree that run the engine or the chat format take turns (the planted defect is one global).
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
pub(crate) fn planted(id: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A46_INK").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    env == id || PLANT.load(std::sync::atomic::Ordering::Relaxed) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}

/// Fixed epsilon of the depth-mix norms (NOT `attention.layer_norm_rms_epsilon`): `ggml_rms_norm(..., 1e-6f)` in `mix_stack`.
const MIX_EPS: f32 = 1e-6;

/// `inkling2_loop.loop.*`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LoopCfg {
    pub count: usize,
    pub start: usize,
    pub end: usize,
    pub gate_rank: usize,
    pub varying: bool,
}

/// The loop tensors of one core layer (all F32 in the file): the four message queries and, for each of Q, K, V and FFN, the control gates.
pub(super) struct LoopLayer {
    /// `[4][n_embd]`
    msg_query: Vec<f32>,
    /// per control: `[rank][2 n_embd]`
    down: [Vec<f32>; 4],
    /// per control: `[n_embd][rank]`
    gain: [Vec<f32>; 4],
    /// per control: `[n_embd][rank]`
    forget: [Vec<f32>; 4],
}

/// The weights and the shape of one physical layer.
pub(super) struct InkLayer {
    pub(super) swa: bool,
    pub(super) n_head: usize,
    pub(super) n_kv: usize,
    pub(super) hd: usize,
    /// number of relative distances of this layer (`sliding_window` for SWA, `relative_extent` for full layers)
    pub(super) n_ext: usize,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    gate: Tensor,
    sink: Tensor,
    rel: Tensor,
    /// full layers only: input-dependent conv taps `n_conv * n_kv` rows
    k_proj: Option<Tensor>,
    v_proj: Option<Tensor>,
    /// `[head][hd]`
    q_clip: Vec<f32>,
    /// `[n_ext + 1][n_rel]`, the last row is the padded zero row
    rel_bias: Vec<f32>,
    /// `[head][n_rel]`
    rel_clip: Vec<f32>,
    /// `[channel][n_conv]`, tap `n_conv - 1` = the current token
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    post_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    /// SWA layers: one norm; full layers: q, k, v norms
    attn_norm: Vec<f32>,
    inp_norm: [Vec<f32>; 3],
    /// `n_query * n_embd` (empty for layer 0)
    res_q: Vec<f32>,
    ffn_res_q: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// `[expert][n_embd]`, f32
    router: Vec<f32>,
    /// empty when the file has no `exp_probs_b.bias`
    router_bias: Vec<f32>,
    experts: Vec<Expert>,
    /// the `.scale` tensors of the stacked expert weights (`OuterScale::One` when the file has none, which is only valid for weights that are not
    /// NVFP4): multiplies the matrix product of the fused gate/up tensor and of the down tensor, per selected expert
    gate_up_scale: crate::native::nvfp4::OuterScale,
    down_scale: crate::native::nvfp4::OuterScale,
    used: usize,
}

pub(crate) struct Ink {
    pub(super) layers: Vec<InkLayer>,
    pub(super) n_embd: usize,
    pub(super) n_vocab: usize,
    pub(super) eps: f32,
    pub(super) qk_clip: f32,
    pub(super) rel_clip: f32,
    pub(super) n_rel: usize,
    pub(super) n_swa: usize,
    pub(super) log_floor: f32,
    pub(super) log_alpha: f32,
    pub(super) block: usize,
    pub(super) n_conv: usize,
    pub(super) situ_beta: f32,
    pub(super) situ_lin: f32,
    /// 0 = the file has none (no scaling)
    pub(super) wscale: f32,
    /// 0 = off
    pub(super) softcap: f32,
    tok_norm: Vec<f32>,
    out_res_q: Vec<f32>,
    pub(crate) lp: LoopCfg,
    /// loop tensors of the core layers `[lp.start, lp.end)`; empty unless `lp.count > 1`
    loops: Vec<LoopLayer>,
}

impl Ink {
    /// Physical layers of the file (`block_count`).
    pub(super) fn n_phys(&self) -> usize {
        self.layers.len()
    }

    /// The file loops its core region (`loop.count > 1`).
    pub(super) fn looped(&self) -> bool {
        self.lp.count > 1
    }

    /// Cache slots: one per layer VISIT, `n_phys + (count - 1) (end - start)` (`inkling2-loop.cpp`, `load_arch_hparams`).
    pub(crate) fn n_slots(&self) -> usize {
        if self.looped() {
            self.n_phys() + (self.lp.count - 1) * (self.lp.end - self.lp.start)
        } else {
            self.n_phys()
        }
    }

    /// The physical layer (weights, shapes) of cache slot `slot` (`layer_phys`).
    pub(super) fn phys(&self, slot: usize) -> usize {
        if slot < self.n_phys() {
            slot
        } else {
            self.lp.start + (slot - self.n_phys()) % (self.lp.end - self.lp.start)
        }
    }

    /// The cache slot of core layer `ip` in pass `pass`: the physical slot in pass 0, else `n_phys + (pass - 1) (end - start) + (ip - start)`.
    /// Planted 48: every visit shares the slot of its physical layer (KV and convolution state).
    pub(super) fn slot_of(&self, pass: usize, ip: usize) -> usize {
        if pass == 0 || planted(48) {
            ip
        } else {
            self.n_phys() + (pass - 1) * (self.lp.end - self.lp.start) + (ip - self.lp.start)
        }
    }

    /// f16 values of the K (or V) cache of slot `i` for a context of `ctx` positions.
    pub(super) fn kv_len(&self, i: usize, ctx: usize) -> usize {
        let l = &self.layers[self.phys(i)];
        ctx * l.n_kv * l.hd
    }

    /// Channels of the recurrent (convolution) state of slot `i`: K, V, the attention output and the FFN output.
    fn conv_channels(&self, i: usize) -> usize {
        let l = &self.layers[self.phys(i)];
        2 * l.n_kv * l.hd + 2 * self.n_embd
    }

    /// Bytes of recurrent state one copy of a session keeps (every visit has its own).
    pub(crate) fn state_bytes(&self) -> usize {
        (0..self.n_slots()).map(|i| self.conv_channels(i) * (self.n_conv - 1) * 4).sum()
    }
}

/// A fresh recurrent slot: the convolution histories (zeros) of every cache slot; the checkpoint ring is planned like Qwen3.5's.
pub(super) fn new_rec(ik: &Ink, ctx: usize) -> RecSlot {
    let cur = Rec {
        st: (0..ik.n_slots()).map(|_| Vec::new()).collect(),
        conv: (0..ik.n_slots()).map(|i| vec![0.0; ik.conv_channels(i) * (ik.n_conv - 1)]).collect(),
        aux: Vec::new(),
        len: 0,
    };
    new_rec_with(cur, ik.state_bytes(), ctx)
}

// ------------------------------------------------------------------ small pieces (each one is also tested by hand)

/// Index of the relative-bias row of a key `dist` positions back (`llama-kv-cache.cpp` `set_input_relative_pos`).
pub(crate) fn rel_index(dist: i64, extent: usize) -> usize {
    // planted 5: the distance is read one too large
    let dist = if planted(5) { dist + 1 } else { dist };
    if dist >= 0 && (dist as usize) < extent {
        dist as usize
    } else if planted(37) {
        // planted 37: a distance out of range reuses the last real row instead of the padded zero row
        extent.saturating_sub(1)
    } else {
        extent
    }
}

/// `1 + alpha * ln(max(1, (pos + 1) / floor))`, in f32 like the graph (`ggml_scale_bias`, `ggml_clamp`, `ggml_log`).
pub(crate) fn tau(pos: usize, floor: f32, alpha: f32) -> f32 {
    let x = (pos as f32 + 1.0) * (1.0 / floor);
    1.0 + alpha * x.max(1.0).ln()
}

/// `t * x' / max(|x'|, t)` in place, `x' = x * scale` (`inkling2.cpp` `clip`; the norm is summed in f64 like `ggml_compute_forward_l2_norm_f32`).
pub(crate) fn clip(v: &mut [f32], scale: Option<&[f32]>, t: f32) {
    if let Some(sc) = scale {
        for (a, b) in v.iter_mut().zip(sc) {
            *a *= b;
        }
    }
    let mut sum = 0f64;
    for &x in v.iter() {
        sum += (x * x) as f64;
    }
    let s = 1.0f32 / (sum as f32).sqrt().max(t);
    for x in v.iter_mut() {
        *x = (*x * s) * t;
    }
}

/// RMS norm without weight, in place.
fn rms_plain(v: &mut [f32], eps: f32) {
    let ss = dot_f32(v, v) / v.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// `n` rows of `w.len()` values, each RMS-normalised with the weight `w`.
fn norm_rows(x: &[f32], n: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let e = w.len();
    let mut out = vec![0f32; n * e];
    for t in 0..n {
        rmsnorm(&mut out[t * e..(t + 1) * e], &x[t * e..(t + 1) * e], w, eps);
    }
    out
}

/// SITU on one expert hidden vector: `g` (gate) becomes `situ(g, u)`.
pub(crate) fn situ(g: &mut [f32], u: &[f32], beta: f32, lb: f32) {
    let (ib, il) = (1.0 / beta, 1.0 / lb);
    for (a, b) in g.iter_mut().zip(u) {
        // planted 32: no sigmoid factor
        let sg = if planted(32) { 1.0 } else { sigmoid(*a) };
        let act = ((*a * ib).tanh() * beta) * sg;
        // planted 18: the up branch is not soft-capped
        let up = if lb > 0.0 && !planted(18) { ((*b * il).tanh()) * lb } else { *b };
        *a = act * up;
    }
}

/// The experts of one token and their weights (`build_moe_ffn`, sigmoid gating), in expert-index order (the order of the sum).
pub(crate) fn route(logits: &[f32], bias: &[f32], k: usize, wscale: f32) -> Vec<(usize, f32)> {
    let p: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
    let mut sel: Vec<(usize, f32)> = p.iter().enumerate().map(|(i, &v)| (i, if bias.is_empty() { v } else { v + bias[i] })).collect();
    sel.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    sel.truncate(k);
    // planted 22: the weights come from the biased scores
    let mut w: Vec<(usize, f32)> = sel.iter().map(|&(i, s)| (i, if planted(22) { s } else { p[i] })).collect();
    // planted 20: no normalisation
    if !planted(20) {
        let sum: f32 = w.iter().map(|x| x.1).sum::<f32>() + 1e-20;
        w.iter_mut().for_each(|x| x.1 /= sum);
    }
    // planted 21: the expert weight scale is ignored
    if wscale != 0.0 && wscale != 1.0 && !planted(21) {
        w.iter_mut().for_each(|x| x.1 *= wscale);
    }
    w.sort_by_key(|x| x.0);
    w
}

/// Causal short convolution with a residual (`graph::convolve`). `x`: `n` tokens of `ch` channels; `hist`: `ch * (k - 1)` past inputs, oldest first
/// (updated); `taps`: `[channel][k]`; `dynamic`: `(values, heads)` with `n * heads * k` values `[token][head][lag]`.
pub(crate) fn convolve(x: &[f32], n: usize, ch: usize, taps: &[f32], k: usize, hist: &mut [f32], dynamic: Option<(&[f32], usize)>) -> Vec<f32> {
    let mut out = vec![0f32; n * ch];
    let mut new_hist = vec![0f32; ch * (k - 1)];
    let denom = if dynamic.is_some() && !planted(13) { 2 * k + 1 } else { k + 1 };
    let scale = 1.0f32 / (denom as f32).sqrt();
    for c in 0..ch {
        let inp = |i: usize| if i < k - 1 { hist[c * (k - 1) + i] } else { x[(i - (k - 1)) * ch + c] };
        for t in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                // planted 10: the static taps are applied in the reverse order
                let tap = if planted(10) { taps[c * k + (k - 1 - j)] } else { taps[c * k + j] };
                acc += tap * inp(t + j);
            }
            if let Some((dy, heads)) = dynamic {
                // planted 36: the head of a channel is read as `channel % heads`
                let head = if planted(36) { c % heads } else { c / (ch / heads) };
                for lag in 0..k {
                    // planted 12: the lag order of the dynamic taps is reversed
                    let l = if planted(12) { k - 1 - lag } else { lag };
                    acc += dy[(t * heads + head) * k + l] * inp(t + k - 1 - lag);
                }
            }
            out[t * ch + c] = (x[t * ch + c] + acc) * scale;
        }
        for j in 0..k - 1 {
            new_hist[c * (k - 1) + j] = inp(n + j);
        }
    }
    // planted 11: the convolution history is not carried to the next call
    if !planted(11) {
        hist.copy_from_slice(&new_hist);
    }
    out
}

/// Depth mix of one token: `nq` mixed vectors of `n_embd` values (`graph::mix`). `blocks[b]` holds the NORMALISED block-start states of `n` tokens,
/// `ncur` the normalised current states.
fn depth_mix(ik: &Ink, blocks: &[Vec<f32>], t: usize, ncur: &[f32], queries: &[f32], nq: usize) -> Vec<Vec<f32>> {
    let e = ik.n_embd;
    let mut states: Vec<&[f32]> = blocks.iter().rev().map(|b| &b[t * e..(t + 1) * e]).collect();
    states.push(&ncur[t * e..(t + 1) * e]);
    // planted 1: the softmax scale is 1 instead of 1/sqrt(n_embd)
    let scale = if planted(1) { 1.0 } else { 1.0f32 / (e as f32).sqrt() };
    (0..nq)
        .map(|q| {
            let qv = &queries[q * e..(q + 1) * e];
            let mut w: Vec<f32> = states.iter().map(|st| dot_f32(st, qv) * scale).collect();
            let m = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0f32;
            for x in w.iter_mut() {
                *x = (*x - m).exp();
                z += *x;
            }
            let mut out = vec![0f32; e];
            for (wi, st) in w.iter().zip(&states) {
                let wi = wi / z;
                for (o, x) in out.iter_mut().zip(st.iter()) {
                    *o += wi * x;
                }
            }
            out
        })
        .collect()
}

/// Plain-RMS-normalised copy of `n` rows (the states of the depth mix).
fn norm_states(x: &[f32], n: usize, e: usize, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    for t in 0..n {
        rms_plain(&mut out[t * e..(t + 1) * e], eps);
    }
    out
}

// ------------------------------------------------------------------ the loader

/// All the values of a tensor as f32 (small vectors and the convolution taps: any stored type whose block fits a row).
fn all_values(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = load_tensor(g, name)?;
    let mm = &g.mmap[..];
    let mut out = vec![0f32; t.rows * t.cols];
    for (r, o) in out.chunks_mut(t.cols).enumerate() {
        dequant_row(t.dtype, t.row(mm, r), o);
    }
    Ok(out)
}

/// A key that is one value for every layer or one value per layer.
fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Vec<usize>, String> {
    match g.meta.get(key) {
        Some(Value::A(a)) if a.len() == n => a.iter().map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| format!("metadata {key}: not a number"))).collect(),
        Some(Value::A(a)) => Err(format!("metadata {key}: {} values for {n} layers", a.len())),
        Some(v) => v.as_u64().map(|x| vec![x as usize; n]).ok_or_else(|| format!("metadata {key}: not a number")),
        None => Err(format!("missing metadata: {key}")),
    }
}

pub(super) fn load(g: Gguf, repack: bool, arch: &str) -> Result<Model, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| crate::errcode::coded("err_inkling2_config", &[what], format!("inconsistent hyperparameters in the Inkling 2 model ({what})"));
    let fl = |k: &str| -> Result<f32, String> { g.f64(&key(k)).map(|v| v as f32).ok_or_else(|| format!("missing metadata: {}", key(k))) };
    let n_layer = g.u64(&key("block_count"))? as usize;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let n_expert = g.u64(&key("expert_count"))? as usize;
    let eps = fl("attention.layer_norm_rms_epsilon")?;
    let qk_clip = fl("attention.qk_clip")?;
    let rel_clip = fl("attention.relative_clip")?;
    let n_rel = g.u64(&key("attention.relative_length"))? as usize;
    let rel_extent = g.u64(&key("attention.relative_extent"))? as usize;
    let log_floor = fl("attention.log_scale_floor")?;
    let log_alpha = fl("attention.log_scale_alpha")?;
    let n_swa = g.u64(&key("attention.sliding_window"))? as usize;
    let block = g.u64(&key("attn_res.block_size"))? as usize;
    let n_conv = g.u64(&key("shortconv.l_cache"))? as usize;
    let n_vocab_padded = g.u64(&key("vocab_size"))? as usize;
    let n_vocab = g.u64(&key("vocab_size_unpadded"))? as usize;
    let situ_beta = fl("activation.situ_beta")?;
    let situ_lin = fl("activation.situ_linear_beta")?;
    let wscale = g.f64(&key("expert_weights_scale")).unwrap_or(0.0) as f32;
    let softcap = g.f64(&key("final_logit_softcapping")).unwrap_or(0.0) as f32;
    if n_layer == 0 || n_layer > 512 || n_embd == 0 || n_embd > 65536 || n_expert == 0 || n_expert > 4096 {
        return Err(bad("sizes"));
    }
    let pattern: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")) {
        Some(Value::A(a)) if a.len() == n_layer => a.iter().map(|v| v.as_bool().or_else(|| v.as_u64().map(|x| x != 0)).unwrap_or(false)).collect(),
        _ => return Err(bad("attention.sliding_window_pattern")),
    };
    if n_rel == 0 || rel_extent == 0 || n_swa == 0 || block == 0 || !log_floor.is_finite() || log_floor <= 0.0 || !(2..=64).contains(&n_conv) || n_vocab == 0 || n_vocab > n_vocab_padded {
        return Err(bad("dimensions, vocabulary or layer pattern"));
    }
    for v in [eps, qk_clip, rel_clip, situ_beta, situ_lin] {
        if !v.is_finite() || v <= 0.0 {
            return Err(bad("normalization, clipping and scaling parameters must be finite and positive"));
        }
    }
    if !log_alpha.is_finite() || log_alpha < 0.0 || !softcap.is_finite() || softcap < 0.0 {
        return Err(bad("logarithmic scale or soft cap"));
    }
    let n_head = per_layer(&g, &key("attention.head_count"), n_layer)?;
    let n_kv = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    let n_ff = per_layer(&g, &key("expert_feed_forward_length"), n_layer)?;
    let used = per_layer(&g, &key("expert_used_count"), n_layer)?;
    let hd_full = g.u64(&key("attention.key_length"))? as usize;
    let hd_swa = g.u64(&key("attention.key_length_swa")).map(|x| x as usize).unwrap_or(hd_full);
    let vd_full = g.u64(&key("attention.value_length")).map(|x| x as usize).unwrap_or(hd_full);
    let vd_swa = g.u64(&key("attention.value_length_swa")).map(|x| x as usize).unwrap_or(hd_swa);
    if hd_full != vd_full || hd_swa != vd_swa || hd_full == 0 || hd_swa == 0 {
        return Err(bad("the key and value head sizes must be equal"));
    }
    for i in 0..n_layer {
        if n_kv[i] == 0 || n_head[i] == 0 || n_head[i] % n_kv[i] != 0 || used[i] == 0 || used[i] > n_expert || n_ff[i] == 0 {
            return Err(bad("attention or expert dimensions"));
        }
    }
    // the loop keys (inkling2_loop); the same checks as `llama_model_inkling2_loop::load_arch_hparams` (llama.cpp accepts one pass only for a
    // `varying` loop; this loader also accepts a plain count of 1, which is the ordinary graph)
    let lp = if arch == "inkling2_loop" {
        let lp = LoopCfg {
            count: g.u64(&key("loop.count"))? as usize,
            start: g.u64(&key("loop.start"))? as usize,
            end: g.u64(&key("loop.end"))? as usize,
            gate_rank: g.u64(&key("loop.gate_rank"))? as usize,
            varying: g.meta.get(&key("loop.varying")).and_then(Value::as_bool).unwrap_or(false),
        };
        if lp.count == 0 || lp.gate_rank == 0 || lp.start == 0 || lp.start >= lp.end || lp.end > n_layer || lp.start % block != 0 || lp.end % block != 0 || lp.gate_rank > 65536 || lp.count > 1024 {
            return Err(bad("loop core, passes or gate rank"));
        }
        // one cache slot per visit; the memory of a session grows with the count, so an absurd count is refused instead of allocated
        if n_layer + (lp.count - 1) * (lp.end - lp.start) > 1024 {
            return Err(bad("too many layer visits (loop.count)"));
        }
        lp
    } else {
        LoopCfg { count: 1, ..LoopCfg::default() }
    };

    let tok = Tokenizer::from_gguf(&g)?;
    if tok.vocab_size() != n_vocab {
        return Err(bad("the tokenizer size must equal vocab_size_unpadded"));
    }
    let t = |name: &str| load_tensor(&g, name);
    let embd = t("token_embd.weight")?;
    let output = t("output.weight")?;
    if embd.cols != n_embd || embd.rows != n_vocab_padded || output.cols != n_embd || output.rows != n_vocab_padded {
        return Err("unexpected shape of token_embd/output".into());
    }
    let vec_of = |name: &str, len: usize| -> Result<Vec<f32>, String> {
        let x = all_values(&g, name)?;
        if x.len() != len {
            return Err(format!("unexpected shape of {name}"));
        }
        Ok(x)
    };
    let tok_norm = vec_of("token_embd_norm.weight", n_embd)?;
    let out_norm = vec_of("output_norm.weight", n_embd)?;
    let out_res_q = vec_of("output_res_query.weight", n_embd)?;

    let mut layers: Vec<InkLayer> = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let swa = pattern[i];
        let (nh, nkv, hd, nff, nused) = (n_head[i], n_kv[i], if swa { hd_swa } else { hd_full }, n_ff[i], used[i]);
        let n_ext = if swa { n_swa } else { rel_extent };
        let (qd, kvd) = (nh * hd, nkv * hd);
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let mat = |name: &str, cols: usize, rows: usize| -> Result<Tensor, String> {
            let t = load_tensor(&g, &p(name))?;
            if t.cols != cols || t.rows != rows {
                return Err(err());
            }
            // an NVFP4 weight needs its `.scale` tensor (llama.cpp asserts it); only the expert tensors have the code for it
            if t.dtype == Dtype::NVFP4 && !name.contains("_exps") {
                return Err(bad("an NVFP4 tensor outside the expert tensors"));
            }
            Ok(t)
        };
        // the `.scale` tensor of a stacked expert weight: required when the weight is NVFP4, optional (1.0) otherwise
        let outer = |wname: &str, rows: usize, w: &Tensor| -> Result<crate::native::nvfp4::OuterScale, String> {
            let sname = p(&wname.replace(".weight", ".scale"));
            if g.tensors.contains_key(&p(&wname.replace(".weight", ".input_scale"))) {
                return Err(bad("an expert input scale tensor"));
            }
            if g.tensors.contains_key(&sname) {
                let v = all_values(&g, &sname)?;
                crate::native::nvfp4::OuterScale::from_values(v, rows, n_expert).map_err(|_| bad("the shape of an expert scale tensor"))
            } else if w.dtype == Dtype::NVFP4 {
                Err(bad("an NVFP4 expert tensor without its .scale tensor"))
            } else {
                Ok(crate::native::nvfp4::OuterScale::One)
            }
        };
        let vo = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let x = all_values(&g, &p(name))?;
            if x.len() != len {
                return Err(err());
            }
            Ok(x)
        };
        let nq = if i == 0 { 0 } else if swa { 1 } else { 3 };
        let (k_proj, v_proj) = if swa { (None, None) } else { (Some(mat("attn_k_conv_proj.weight", n_embd, n_conv * nkv)?), Some(mat("attn_v_conv_proj.weight", n_embd, n_conv * nkv)?)) };
        let (attn_norm, inp_norm) = if swa {
            (vo("attn_norm.weight", n_embd)?, [Vec::new(), Vec::new(), Vec::new()])
        } else {
            (Vec::new(), [vo("attn_q_inp_norm.weight", n_embd)?, vo("attn_k_inp_norm.weight", n_embd)?, vo("attn_v_inp_norm.weight", n_embd)?])
        };
        let mut rel_bias = vo("attn_rel_bias.weight", n_rel * n_ext)?;
        rel_bias.extend(std::iter::repeat(0.0f32).take(n_rel));
        let gate_up = mat("ffn_gate_up_exps.weight", n_embd, 2 * nff * n_expert)?;
        let down = mat("ffn_down_exps.weight", nff, n_embd * n_expert)?;
        let gate_up_scale = outer("ffn_gate_up_exps.weight", 2 * nff, &gate_up)?;
        let down_scale = outer("ffn_down_exps.weight", n_embd, &down)?;
        let experts: Vec<Expert> = (0..n_expert).map(|e| Expert { gate: gate_up.slice_rows(e * 2 * nff, nff), up: gate_up.slice_rows(e * 2 * nff + nff, nff), down: down.slice_rows(e * n_embd, n_embd) }).collect();
        let router_bias = match all_values(&g, &p("exp_probs_b.bias")) {
            Ok(b) if b.len() == n_expert => b,
            Ok(_) => return Err(err()),
            Err(_) if !g.tensors.contains_key(&p("exp_probs_b.bias")) => Vec::new(),
            Err(e) => return Err(e),
        };
        layers.push(InkLayer {
            swa,
            n_head: nh,
            n_kv: nkv,
            hd,
            n_ext,
            wq: mat("attn_q.weight", n_embd, qd)?,
            wk: mat("attn_k.weight", n_embd, kvd)?,
            wv: mat("attn_v.weight", n_embd, kvd)?,
            wo: mat("attn_output.weight", qd, n_embd)?,
            gate: mat("attn_gate.weight", n_embd, qd)?,
            sink: mat("attn_sink_proj.weight", n_embd, nh)?,
            rel: mat("attn_rel.weight", n_embd, n_rel * nh)?,
            k_proj,
            v_proj,
            q_clip: vo("attn_q_clip.weight", qd)?,
            rel_bias,
            rel_clip: vo("attn_rel_clip.weight", n_rel * nh)?,
            k_conv: vo("attn_k_conv.weight", n_conv * kvd)?,
            v_conv: vo("attn_v_conv.weight", n_conv * kvd)?,
            post_conv: vo("attn_post_conv.weight", n_conv * n_embd)?,
            ffn_conv: vo("ffn_post_conv.weight", n_conv * n_embd)?,
            attn_norm,
            inp_norm,
            res_q: if nq == 0 { Vec::new() } else { vo("attn_res_query.weight", nq * n_embd)? },
            ffn_res_q: vo("ffn_res_query.weight", n_embd)?,
            ffn_norm: vo("ffn_norm.weight", n_embd)?,
            router: vo("ffn_gate_inp.weight", n_expert * n_embd)?,
            router_bias,
            experts,
            gate_up_scale,
            down_scale,
            used: nused,
        });
    }

    // the loop tensors of the core layers (F32 in the file; any stored type is read as f32 values). Only a looping file reads them.
    let mut loops: Vec<LoopLayer> = Vec::new();
    if lp.count > 1 {
        let rank = lp.gate_rank;
        for ip in lp.start..lp.end {
            let v = |name: &str, len: usize| vec_of(&format!("blk.{ip}.{name}"), len);
            let mut ll = LoopLayer { msg_query: v("loop_msg_query.weight", 4 * n_embd)?, down: Default::default(), gain: Default::default(), forget: Default::default() };
            for (c, nm) in ["q", "k", "v", "ffn"].iter().enumerate() {
                ll.down[c] = v(&format!("loop_{nm}_ctrl_down.weight"), rank * 2 * n_embd)?;
                ll.gain[c] = v(&format!("loop_{nm}_ctrl_gain.weight"), n_embd * rank)?;
                ll.forget[c] = v(&format!("loop_{nm}_ctrl_forget.weight"), n_embd * rank)?;
            }
            loops.push(ll);
        }
    }

    // the same repacking as the other families: layer matrices only, never the embedding or the output (`repack` is false for a file larger than
    // half the RAM, decided by the caller). The small router, rel, sink and conv-projection tensors stay as they are.
    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = vec![&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.gate];
            for e in l.experts.iter_mut() {
                ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let max_head = n_head.iter().copied().max().unwrap_or(1);
    let max_used = used.iter().copied().max().unwrap_or(1);
    let ink = Ink {
        layers,
        n_embd,
        n_vocab,
        eps,
        qk_clip,
        rel_clip,
        n_rel,
        n_swa,
        log_floor,
        log_alpha,
        block,
        n_conv,
        situ_beta,
        situ_lin,
        wscale,
        softcap,
        tok_norm,
        out_res_q,
        lp,
        loops,
    };
    Ok(Model {
        cfg: Config {
            n_layer,
            n_embd,
            n_ff: 0,
            n_head: max_head,
            n_kv: 1,
            head_dim: if pattern[0] { hd_swa } else { hd_full },
            eps,
            n_ctx_train,
            n_vocab,
            rope_norm: false,
            embed_scale: 1.0,
            gelu: false,
            window: 0,
            n_rot: 0,
            rope_mscale: 1.0,
            n_expert,
            n_expert_used: max_used,
            moe_norm: true,
            att_scale: 0.0,
            residual_scale: 1.0,
            logit_scale: 0.0,
            att_softcap: 0.0,
            final_softcap: 0.0,
        },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq: Vec::new(),
        inv_freq_local: Vec::new(),
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: None,
        mrope: None,
        lora: None,
        oss: None,
        ds2: None,
        lag: None,
        g4: None,
        attn_temp: None,
        q4x: None,
        glm: None,
        ds41: None,
        nh: None,
        nc: None,
        qk: None,
        bl3: None,
        ink: Some(ink),
        kv_q8: std::sync::atomic::AtomicBool::new(false),
        kv_q4: std::sync::atomic::AtomicBool::new(false),
    })
}

// ------------------------------------------------------------------ the forward pass

impl Model {
    pub(super) fn forward_ink(&self, ik: &Ink, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_ink(ik, s, &[token], pos, want_logits)
    }

    /// The MoE FFN of `n` tokens (normalised `xn`): routed experts grouped by expert, SITU on the fused gate/up output.
    fn ink_moe(&self, ik: &Ink, l: &InkLayer, xn: &[f32], n: usize, out: &mut [f32]) {
        let e = ik.n_embd;
        let nf = l.experts[0].gate.rows;
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); l.experts.len()];
        for i in 0..n {
            let logits = moe_logits(&l.router, &xn[i * e..(i + 1) * e]);
            // the router defects are the planted 20, 21 and 22 in `route`
            for (x, w) in route(&logits, &l.router_bias, l.used, ik.wscale) {
                users[x].push((i, w));
            }
        }
        self.moe_hint_users(&l.experts, &users);
        out.fill(0.0);
        for (x, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let m = list.len();
            let ex = self.moe_expert(&l.experts[x]);
            let h: Vec<f32> = list.iter().flat_map(|&(i, _)| xn[i * e..(i + 1) * e].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * nf], vec![0.0f32; m * nf], vec![0.0f32; m * e]);
            // the first `nf` rows of the fused tensor are the gate, the next `nf` the up (planted 19: swapped)
            if planted(19) {
                self.matmat(&ex.up, &h, m, nf, &mut gate);
                self.matmat(&ex.gate, &h, m, nf, &mut up);
            } else {
                self.matmat(&ex.gate, &h, m, nf, &mut gate);
                self.matmat(&ex.up, &h, m, nf, &mut up);
            }
            // the `.scale` tensors (NVFP4 weights; `OuterScale::One` otherwise): the output of the fused gate/up product is multiplied per selected
            // expert BEFORE the activation (`ggml_mul_mat_id_ext` scales its result), the first `nf` rows are the gate and the next `nf` the up
            // (planted 18 of the family A47_NVFP4: the up half is left unscaled)
            l.gate_up_scale.apply(x, 0, &mut gate, m, nf);
            if !crate::native::nvfp4::plant(18) {
                l.gate_up_scale.apply(x, nf, &mut up, m, nf);
            }
            for (g, u) in gate.chunks_mut(nf).zip(up.chunks(nf)) {
                situ(g, u, ik.situ_beta, ik.situ_lin);
            }
            self.matmat(&ex.down, &gate, m, e, &mut down);
            // planted 17 of the family A47_NVFP4: the down projection is left unscaled
            if !crate::native::nvfp4::plant(17) {
                l.down_scale.apply(x, 0, &mut down, m, e);
            }
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, dv) in out[i * e..(i + 1) * e].iter_mut().zip(&down[j * e..(j + 1) * e]) {
                    *o += w * dv;
                }
            }
        }
    }

    /// `control(cur, message)` of a looped layer for `n` tokens (`inkling2.cpp` `graph::control`): `g = down_c . [rms(cur); rms(msg)]` (plain RMS, eps 1e-6),
    /// `gain = tanh(gain_c g)`, `forget = tanh(forget_c g)`, result `(cur - forget cur) + gain msg`. `c` = 0 Q, 1 K, 2 V, 3 FFN.
    fn ink_control(&self, ik: &Ink, ll: &LoopLayer, c: usize, cur: &[f32], msg: &[f32], n: usize) -> Vec<f32> {
        let e = ik.n_embd;
        let rank = ik.lp.gate_rank;
        // planted 38: the model epsilon instead of the fixed 1e-6; planted 55: every input uses the controller of Q
        let eps = if planted(38) { ik.eps } else { MIX_EPS };
        let c = if planted(55) { 0 } else { c };
        // planted 41: the gain and the forget tensors are swapped
        let (gain_w, forget_w) = if planted(41) { (&ll.forget[c], &ll.gain[c]) } else { (&ll.gain[c], &ll.forget[c]) };
        let down = &ll.down[c];
        let mut out = vec![0f32; n * e];
        for t in 0..n {
            let mut cat = vec![0f32; 2 * e];
            cat[..e].copy_from_slice(&cur[t * e..(t + 1) * e]);
            // planted 51: the message half is a second copy of the state
            if planted(51) {
                cat[e..].copy_from_slice(&cur[t * e..(t + 1) * e]);
            } else {
                cat[e..].copy_from_slice(&msg[t * e..(t + 1) * e]);
            }
            rms_plain(&mut cat[..e], eps);
            rms_plain(&mut cat[e..], eps);
            let g: Vec<f32> = (0..rank).map(|r| dot_f32(&down[r * 2 * e..(r + 1) * 2 * e], &cat)).collect();
            for d in 0..e {
                let ga = dot_f32(&gain_w[d * rank..(d + 1) * rank], &g);
                let fo = dot_f32(&forget_w[d * rank..(d + 1) * rank], &g);
                // planted 39: the gain is not squashed by tanh
                let gv = if planted(39) { ga } else { ga.tanh() };
                let fv = fo.tanh();
                let (c0, m0) = (cur[t * e + d], msg[t * e + d]);
                // planted 40: the forget gate is ignored
                out[t * e + d] = if planted(40) { c0 + gv * m0 } else { (c0 - fv * c0) + gv * m0 };
            }
        }
        out
    }

    /// One layer for `n` tokens at positions `start..start + n`; `x` holds the `n` current states and the new states are returned. `li` is the physical
    /// layer (weights, block rule), `slot` the cache slot of this VISIT (its KV and convolution state), `msgs` the four cross-pass messages of a looped
    /// visit (pass > 0) in the order Q, K, V, FFN.
    #[allow(clippy::too_many_arguments)]
    fn ink_layer(&self, ik: &Ink, li: usize, slot: usize, s: &mut Session, rec: &mut RecSlot, blocks: &mut Vec<Vec<f32>>, x: Vec<f32>, start: usize, n: usize, msgs: Option<&[Vec<f32>; 4]>) -> Vec<f32> {
        let l = &ik.layers[li];
        // planted 49: the convolution state of a visit is shared with its physical layer (the KV stays per visit)
        let cslot = if planted(49) { li } else { slot };
        let e = ik.n_embd;
        let eps = ik.eps;
        let mix_eps = if planted(2) { eps } else { MIX_EPS };
        let (nh, nkv, hd) = (l.n_head, l.n_kv, l.hd);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let (kc, n_rel) = (ik.n_conv, ik.n_rel);
        let hl = kc - 1;

        // 1. the attention inputs: the depth mix of the earlier blocks and the current state (layer 0 reads the state itself)
        let ncur = norm_states(&x, n, e, mix_eps);
        let mut inputs: [Vec<f32>; 3] = [x.clone(), x.clone(), x.clone()];
        if li > 0 {
            let nq = if l.swa { 1 } else { 3 };
            let mut mixed: Vec<Vec<f32>> = vec![vec![0f32; n * e]; nq];
            for t in 0..n {
                for (q, m) in depth_mix(ik, blocks, t, &ncur, &l.res_q, nq).into_iter().enumerate() {
                    mixed[q][t * e..(t + 1) * e].copy_from_slice(&m);
                }
            }
            if l.swa {
                inputs = [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()];
            } else {
                // planted 31: the K input is the Q mix
                let km = if planted(31) { 0 } else { 1 };
                inputs = [mixed[0].clone(), mixed[km].clone(), mixed[2].clone()];
            }
        }
        // the loop: each attention input takes its cross-pass message (before the norms; `build_layer`, `messages`)
        let looped_visit = msgs.is_some() && !ik.loops.is_empty();
        if let (Some(m), true) = (msgs, looped_visit) {
            let ll = &ik.loops[li - ik.lp.start];
            for j in 0..3 {
                // planted 42: the Q and K messages are swapped
                let mj = if planted(42) { [1, 0, 2][j] } else { j };
                inputs[j] = self.ink_control(ik, ll, j, &inputs[j], &m[mj], n);
            }
        }
        if l.swa {
            if looped_visit && !planted(54) {
                // the messages make the three inputs of a sliding layer differ: the norm is applied to each one
                for j in 0..3 {
                    inputs[j] = norm_rows(&inputs[j], n, &l.attn_norm, eps);
                }
            } else {
                let a = norm_rows(&inputs[0], n, &l.attn_norm, eps);
                inputs = [a.clone(), a.clone(), a];
            }
        } else {
            for j in 0..3 {
                inputs[j] = norm_rows(&inputs[j], n, &l.inp_norm[j], eps);
            }
        }

        // 2. projections
        let mut q = vec![0f32; n * qd];
        self.matmat(&l.wq, &inputs[0], n, qd, &mut q);
        let mut k0 = vec![0f32; n * kvd];
        self.matmat(&l.wk, &inputs[1], n, kvd, &mut k0);
        let mut v0 = vec![0f32; n * kvd];
        self.matmat(&l.wv, &inputs[2], n, kvd, &mut v0);
        let mut r = vec![0f32; n * n_rel * nh];
        self.matmat(&l.rel, &inputs[0], n, n_rel * nh, &mut r);
        let mut sink = vec![0f32; n * nh];
        self.matmat(&l.sink, &inputs[0], n, nh, &mut sink);
        let mut gate = vec![0f32; n * qd];
        self.matmat(&l.gate, &inputs[0], n, qd, &mut gate);
        let dyn_taps = match (&l.k_proj, &l.v_proj) {
            (Some(kp), Some(vp)) => {
                let (mut kt, mut vt) = (vec![0f32; n * kc * nkv], vec![0f32; n * kc * nkv]);
                self.matmat(kp, &inputs[1], n, kc * nkv, &mut kt);
                self.matmat(vp, &inputs[2], n, kc * nkv, &mut vt);
                Some((kt, vt))
            }
            _ => None,
        };

        // 3. the K and V convolutions (state channels: K at 0, V at kv_dim, attention output at 2 kv_dim, FFN output at 2 kv_dim + n_embd)
        let k1 = {
            let h = &mut rec.cur.conv[cslot][0..kvd * hl];
            convolve(&k0, n, kvd, &l.k_conv, kc, h, dyn_taps.as_ref().map(|d| (&d.0[..], nkv)))
        };
        let v1 = {
            let h = &mut rec.cur.conv[cslot][kvd * hl..2 * kvd * hl];
            convolve(&v0, n, kvd, &l.v_conv, kc, h, dyn_taps.as_ref().map(|d| (&d.1[..], nkv)))
        };
        let (mut k1, mut v1) = (k1, v1);

        // 4. clip, V norm, tau, then the f16 cache
        for t in 0..n {
            let pos = start + t;
            for h in 0..nh {
                // planted 16: the per-channel scale of Q is ignored
                let sc = if planted(16) { None } else { Some(&l.q_clip[h * hd..(h + 1) * hd]) };
                clip(&mut q[t * qd + h * hd..t * qd + (h + 1) * hd], sc, ik.qk_clip);
                // planted 17: the relative vector is not clipped
                if !planted(17) {
                    clip(&mut r[(t * nh + h) * n_rel..(t * nh + h + 1) * n_rel], Some(&l.rel_clip[h * n_rel..(h + 1) * n_rel]), ik.rel_clip);
                }
            }
            for g in 0..nkv {
                // planted 15: the keys are not clipped
                if !planted(15) {
                    clip(&mut k1[t * kvd + g * hd..t * kvd + (g + 1) * hd], None, ik.qk_clip);
                }
                // planted 14: the values are not normalised
                if !planted(14) {
                    rms_plain(&mut v1[t * kvd + g * hd..t * kvd + (g + 1) * hd], eps);
                }
            }
            // planted 8: no tau in the full layers; planted 9: tau in the sliding layers too
            if (!l.swa && !planted(8)) || (l.swa && planted(9)) {
                let ta = tau(pos, ik.log_floor, ik.log_alpha);
                q[t * qd..(t + 1) * qd].iter_mut().for_each(|v| *v *= ta);
                r[t * nh * n_rel..(t + 1) * nh * n_rel].iter_mut().for_each(|v| *v *= ta);
            }
            store_f16(&k1[t * kvd..(t + 1) * kvd], &mut s.k[slot][pos * kvd..(pos + 1) * kvd]);
            store_f16(&v1[t * kvd..(t + 1) * kvd], &mut s.v[slot][pos * kvd..(pos + 1) * kvd]);
        }

        // 5. attention with the relative bias and the per-token sink
        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        // the sliding window: a key is visible when `pos - key < n_swa` (`LLAMA_SWA_TYPE_STANDARD`); planted 29: one key too many
        let window = if planted(29) { ik.n_swa + 1 } else { ik.n_swa };
        // planted 35: the full layers read their relative table with the sliding extent
        let ext = if planted(35) && !l.swa { ik.n_swa } else { l.n_ext };
        let mut att = vec![0f32; n * qd];
        let (kcache, vcache) = (&s.k[slot], &s.v[slot]);
        for t in 0..n {
            let pos = start + t;
            let lo = if l.swa { (pos + 1).saturating_sub(window) } else { 0 };
            for h in 0..nh {
                let g = if planted(30) { h % nkv } else { h / group };
                let rv = &r[(t * nh + h) * n_rel..(t * nh + h + 1) * n_rel];
                // `bias[d] = sum_r attn_rel_bias[d][r] * R[r]`, for the extent rows and the padded zero row
                let biasv: Vec<f32> = (0..=l.n_ext).map(|d| l.rel_bias[d * n_rel..(d + 1) * n_rel].iter().zip(rv).map(|(a, b)| a * b).sum::<f32>()).collect();
                // planted 6: the sink logit is not subtracted; planted 33: it is added
                let st = if planted(6) { 0.0 } else if planted(33) { -sink[t * nh + h] } else { sink[t * nh + h] };
                let qv = &q[t * qd + h * hd..t * qd + (h + 1) * hd];
                let mut sc: Vec<f32> = Vec::with_capacity(pos + 1 - lo);
                for j in lo..=pos {
                    let kr = &kcache[j * kvd + g * hd..j * kvd + (g + 1) * hd];
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += qv[d] * f16_to_f32(kr[d]);
                    }
                    let b = biasv[rel_index((pos - j) as i64, ext).min(l.n_ext)];
                    // the bias is added AFTER the scale; planted 7: before it
                    sc.push(if planted(7) { (dot + b - st) * scale } else { dot * scale + (b - st) });
                }
                // softmax with a zero sink logit
                let m = sc.iter().copied().fold(0.0f32, f32::max);
                let mut z = (0.0f32 - m).exp();
                for v in sc.iter_mut() {
                    *v = (*v - m).exp();
                    z += *v;
                }
                let o = &mut att[t * qd + h * hd..t * qd + (h + 1) * hd];
                for (jj, p) in sc.iter().enumerate() {
                    let j = lo + jj;
                    let vr = &vcache[j * kvd + g * hd..j * kvd + (g + 1) * hd];
                    let w = p / z;
                    for d in 0..hd {
                        o[d] += w * f16_to_f32(vr[d]);
                    }
                }
            }
        }
        // 6. the output gate, `attn_output`, the post convolution
        if !planted(26) {
            for (a, gt) in att.iter_mut().zip(&gate) {
                *a *= sigmoid(*gt);
            }
        }
        let mut y = vec![0f32; n * e];
        self.matmat(&l.wo, &att, n, e, &mut y);
        let attn_out = {
            let h = &mut rec.cur.conv[cslot][2 * kvd * hl..(2 * kvd + e) * hl];
            convolve(&y, n, e, &l.post_conv, kc, h, None)
        };
        let attn_out = if planted(28) { y } else { attn_out };

        // 7. block start: the first layer of a block starts a new residual stream; the earlier one joins the mixed blocks (planted 4: the
        //    rule is `ip % block == 1`; planted 3: the stream is never restarted)
        let starts = if planted(4) { li % ik.block == 1 % ik.block } else { li % ik.block == 0 };
        let cur: Vec<f32> = if starts && !planted(3) {
            blocks.push(ncur);
            attn_out
        } else {
            if starts {
                blocks.push(ncur);
            }
            x.iter().zip(&attn_out).map(|(a, b)| a + b).collect()
        };

        // 8. the FFN input: a one-query depth mix, the norm, the experts, the post convolution
        let ncur2 = norm_states(&cur, n, e, mix_eps);
        let mut fin = vec![0f32; n * e];
        for t in 0..n {
            let m = depth_mix(ik, blocks, t, &ncur2, &l.ffn_res_q, 1).remove(0);
            fin[t * e..(t + 1) * e].copy_from_slice(&m);
        }
        // the loop: the FFN input takes the FFN message before its norm (planted 43: not at all)
        if let (Some(m), true, false) = (msgs, looped_visit, planted(43)) {
            fin = self.ink_control(ik, &ik.loops[li - ik.lp.start], 3, &fin, &m[3], n);
        }
        let xn = norm_rows(&fin, n, &l.ffn_norm, eps);
        let mut moe = vec![0f32; n * e];
        self.ink_moe(ik, l, &xn, n, &mut moe);
        let ffn_out = {
            let h = &mut rec.cur.conv[cslot][(2 * kvd + e) * hl..(2 * kvd + 2 * e) * hl];
            convolve(&moe, n, e, &l.ffn_conv, kc, h, None)
        };
        let ffn_out = if planted(27) { moe } else { ffn_out };
        cur.iter().zip(&ffn_out).map(|(a, b)| a + b).collect()
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_ink(&self, ik: &Ink, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let e = ik.n_embd;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab && (t as usize) < ik.n_vocab), "inkling2: position or token out of range");
        let mut rec = s.rec.take().expect("an Inkling 2 session carries its convolution state");
        // the convolution state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "convolution state is at position {} but the call starts at {start}", rec.cur.len);

        // the embedding of a token id, then its norm (the norm is for token ids only, not for injected embeddings)
        let mut x = vec![0.0f32; n * e];
        for (i, &tok) in tokens.iter().enumerate() {
            let row = &mut x[i * e..(i + 1) * e];
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), row);
            // planted 25: no norm after the embedding
            if !planted(25) {
                let raw = row.to_vec();
                rmsnorm(row, &raw, &ik.tok_norm, ik.eps);
            }
        }
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let n_phys = ik.n_phys();
        // the prelude (all layers of a plain file), the passes over the core, the epilogue (`inkling2-loop.cpp`, `graph::graph`)
        let (cs, ce) = if ik.looped() { (ik.lp.start, ik.lp.end) } else { (n_phys, n_phys) };
        for li in 0..cs {
            x = self.ink_layer(ik, li, li, s, &mut rec, &mut blocks, x, start, n, None);
        }
        if ik.looped() {
            // every pass starts from the prelude output and the prelude blocks
            let prelude = x.clone();
            let prelude_blocks = blocks.clone();
            let mix_eps = if planted(2) { ik.eps } else { MIX_EPS };
            // planted 52: one pass too few
            let passes = if planted(52) { ik.lp.count - 1 } else { ik.lp.count };
            let mut first_pass_out: Option<Vec<f32>> = None;
            for pass in 0..passes {
                // the bank of the previous pass: its blocks after the first core block, and its output
                let mut bank: Vec<Vec<f32>> = Vec::new();
                let mut nbo: Vec<f32> = Vec::new();
                if pass > 0 {
                    // planted 44: the first core block is part of the bank
                    let from = (prelude_blocks.len() + if planted(44) { 0 } else { 1 }).min(blocks.len());
                    bank = blocks[from..].to_vec();
                    // planted 45: the bank output is the prelude instead of the output of the previous pass
                    nbo = norm_states(if planted(45) { &prelude } else { &x }, n, e, mix_eps);
                    // planted 46: the pass continues from the previous output instead of restarting from the prelude; planted 47: the blocks are not reset
                    if !planted(46) {
                        x = prelude.clone();
                    }
                    if !planted(47) {
                        blocks = prelude_blocks.clone();
                    }
                }
                for ip in cs..ce {
                    let slot = ik.slot_of(pass, ip);
                    let msgs: Option<[Vec<f32>; 4]> = if pass == 0 {
                        None
                    } else {
                        // messages = the depth softmax of (bank, bank output) with the four queries of this core layer
                        let q = &ik.loops[ip - cs].msg_query;
                        let mut m: [Vec<f32>; 4] = Default::default();
                        for t in 0..n {
                            for (j, v) in depth_mix(ik, &bank, t, &nbo, q, 4).into_iter().enumerate() {
                                // planted 50: the four queries are read in the reverse order
                                m[if planted(50) { 3 - j } else { j }].extend(v);
                            }
                        }
                        Some(m)
                    };
                    x = self.ink_layer(ik, ip, slot, s, &mut rec, &mut blocks, x, start, n, msgs.as_ref());
                }
                if pass == 0 {
                    first_pass_out = Some(x.clone());
                }
            }
            // planted 53: the epilogue continues from the output of the first pass
            if planted(53) {
                if let Some(f) = first_pass_out {
                    x = f;
                }
            }
        }
        for li in ce..n_phys {
            x = self.ink_layer(ik, li, li, s, &mut rec, &mut blocks, x, start, n, None);
        }
        rec.cur.len = start + n;
        s.rec = Some(rec);

        if want_logits {
            let last = &x[(n - 1) * e..n * e];
            let ncur = norm_states(last, 1, e, if planted(2) { ik.eps } else { MIX_EPS });
            // planted 24: the final depth mix is skipped
            let mixed = if planted(24) { norm_states(last, 1, e, MIX_EPS) } else { depth_mix(ik, &blocks.iter().map(|b| b[(n - 1) * e..n * e].to_vec()).collect::<Vec<_>>(), 0, &ncur, &ik.out_res_q, 1).remove(0) };
            rmsnorm(&mut s.xn, &mixed, &self.out_norm, ik.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
            // planted 23: no final soft cap
            if ik.softcap != 0.0 && !planted(23) {
                let cap = ik.softcap;
                for v in s.logits.iter_mut() {
                    *v = ((*v * (1.0 / cap)).tanh()) * cap;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
