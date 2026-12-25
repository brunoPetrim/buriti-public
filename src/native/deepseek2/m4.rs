//! Mistral Small 4 (`general.architecture = "mistral4"`, 119B, Apache 2.0) as a variant of the DeepSeek-V2 family (`ds2.rs`).
//! EXPERIMENTAL and never run on real weights (round a54, agent m4; the smallest published GGUF is 32 GB).
//!
//! What the variant adds to `ds2.rs` (read from the header of unsloth/Mistral-Small-4-119B-2603-GGUF and from llama.cpp b13683 as remembered, see
//! the DECISION-DRAFT for every formula that was NOT confirmed):
//! - the keys are read under the prefix `mistral4.`; every layer is a MoE layer (`leading_dense_block_count` 0); 128 routed experts, 4 used, one shared
//!   expert of the same width; MLA with a query low-rank (`attn_q_a`/`attn_q_b`) and the split up-projections (`attn_k_b`/`attn_v_b`);
//! - the routed experts are FUSED: `ffn_gate_up_exps` holds, for every expert, `n_ff_exp` gate rows and then `n_ff_exp` up rows (the layout of
//!   `ggml_swiglu` on one tensor: the first half is the gate), `ffn_down_exps` is unchanged;
//! - YaRN with the log multiplier is the DeepSeek one already in `mla::yarn_for_deepseek` (the file stores `0.1 * mscale_all_dim`);
//! - an optional Llama-4 style attention temperature (`attention.temperature_scale`, floor `attention.temperature_length` or the original YaRN
//!   context): Q of the token at position `p` is multiplied by `ln(floor(p / floor) + 1) * scale + 1`, exactly 1.0 below the floor. Off when the key
//!   is absent (every `deepseek2` file).
//!
//! Test-only planted defects: `BURITI_PLANT_A54_M4=<n>` (read once per process; the planted value is the only one active):
//!   1 the gate and up halves of the fused tensor are swapped   2 the attention temperature is not applied   3 the gating function of the file is ignored
//!   (softmax)   4 `expert_weights_norm` is ignored   5 the temperature floor ignores `attention.temperature_length`.

use super::*;

/// Test-only planted defects of this variant (CLAUDE.md principle 3). Outside the tests it is always false and the call disappears.
#[cfg(test)]
pub(super) fn plant(id: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A54_M4").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant(_id: u32) -> bool {
    false
}

/// Parameters of the attention temperature: `(scale, floor)`.
pub(crate) type Temp = (f32, usize);

/// The attention temperature of the file (`None` = off). `n_ctx_orig` is the original YaRN context, the floor when the file gives none.
pub(super) fn attn_temp(g: &Gguf, arch: &str, n_ctx_orig: usize) -> Result<Option<Temp>, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let scale = g.f64(&key("attention.temperature_scale")).unwrap_or(0.0) as f32;
    if scale == 0.0 || !scale.is_finite() {
        return Ok(None);
    }
    let floor = if plant(5) { n_ctx_orig } else { g.u64(&key("attention.temperature_length")).map(|x| x as usize).unwrap_or(n_ctx_orig) };
    if floor == 0 {
        return Err("invalid original context length for the attention temperature scaling".into());
    }
    Ok(Some((scale, floor)))
}

/// The factor Q is multiplied by at position `pos` (1.0 below the floor, exactly): `ln(floor(pos / floor) + 1) * scale + 1`, the same arithmetic as
/// `mistral3::q_factor` (float position and floor, the logarithm in double).
#[inline]
pub(crate) fn q_factor(t: Option<Temp>, pos: usize) -> f32 {
    match t {
        None => 1.0,
        Some((scale, floor)) => {
            if plant(2) {
                return 1.0;
            }
            (((pos as f32 / floor as f32).floor() as f64 + 1.0).ln() * scale as f64 + 1.0) as f32
        }
    }
}

/// Multiplies the query of one token (all heads, nope and rope parts, after RoPE) by the factor of its position.
#[inline]
pub(crate) fn scale_q(q: &mut [f32], t: Option<Temp>, pos: usize) {
    let f = q_factor(t, pos);
    if f != 1.0 {
        q.iter_mut().for_each(|v| *v *= f);
    }
}

/// The routed experts of one layer from the fused tensors: `gate_up` is `[n_embd, 2 * n_ff_exp, n_expert]` (for each expert `n_ff_exp` gate rows, then
/// `n_ff_exp` up rows), `down` is `[n_ff_exp, n_embd, n_expert]`. The experts are views on the mapped file (no copy).
pub(super) fn fused_experts(g: &Gguf, gate_up_name: &str, down_name: &str, n_embd: usize, n_ff_exp: usize, n_expert: usize) -> Result<Vec<Expert>, String> {
    let gate_up = load_tensor(g, gate_up_name)?;
    let down = load_tensor(g, down_name)?;
    if gate_up.cols != n_embd || gate_up.rows != n_expert * 2 * n_ff_exp || down.cols != n_ff_exp || down.rows != n_expert * n_embd {
        return Err("unexpected fused expert shapes (ffn_gate_up_exps / ffn_down_exps)".into());
    }
    // planted defect 1: gate and up halves swapped
    let (gate_at, up_at) = if plant(1) { (n_ff_exp, 0) } else { (0, n_ff_exp) };
    Ok((0..n_expert)
        .map(|e| Expert { gate: gate_up.slice_rows(e * 2 * n_ff_exp + gate_at, n_ff_exp), up: gate_up.slice_rows(e * 2 * n_ff_exp + up_at, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) })
        .collect())
}
