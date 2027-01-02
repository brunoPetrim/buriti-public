//! Maple preview 20B-A1B (`general.architecture = "maple"`, deepgrove, MIT, a PREVIEW): what the main path of `model.rs` needs to know.
//!
//! Read from llama.cpp b13683 (MIT): `src/models/maple.cpp` (the whole file), `src/llama-graph.cpp` `build_moe_ffn` (the `LLM_FFN_SILU` case: for
//! this architecture a positive `swiglu_clamp_exp[il]` selects `ggml_swiglu_clamp`), `ggml/src/ggml-cpu/ops.cpp`
//! `ggml_compute_forward_swiglu_clamp_f32` (`gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`, `out = gate / (1 + exp(-gate)) * up`: the
//! gate is clamped BEFORE the SiLU and only from above), `llama_model::get_rope_params` and `llama_hparams::has_rope` / `n_rot` (a layer whose
//! `rope_pattern` entry is 0 gets `n_rot = 0`, that is no rotation at all; a sliding layer rotates `n_rot_swa` dimensions with
//! `rope_freq_base_train_swa`), `llama_model_rope_type` (NeoX pairs), `ggml_compute_forward_rope` (NeoX with fewer rotated dimensions than the
//! head: component `i` turns with component `i + n_rot / 2`, frequencies `base^(-2i / n_rot)`, the rest of the head passes through),
//! `llama-hparams.cpp` `is_masked_swa` (a sliding layer sees the last `n_swa` positions, the current one included), and from the header of
//! `maple-preview-TQ1_0-head-Q4_K.gguf` of `deepgrove/maple-preview-GGUF` (read by range requests by the survey of round a76; no weight was
//! downloaded, nothing was run).
//!
//! The layer is the Qwen3-MoE one (RMS norms, a learned RMS norm per head on Q and on K before the rotation, softmax router over all experts,
//! the 8 best of 256, weights of the chosen experts divided by their sum, no shared expert, no router bias, untied output head). What is new:
//! - two kinds of layer, one bool per layer (`attention.sliding_window_pattern`: three sliding, one full): a SLIDING layer sees the last 512
//!   positions and rotates Q and K; a FULL layer sees the whole context and has NO position encoding at all (`hparams.rope_pattern =
//!   is_swa_impl`; what Muse Glimmer does here with `Layer::nope`);
//! - partial rotation: 64 of the 128 dimensions of a head (`rope.dimension_count`), base 10000 (`rope.freq_base_swa` when the file has it);
//! - a clamped SwiGLU in the experts, one limit per layer (`swiglu_clamp_exp`, 7 in the published file): see `clamp_gate_up`;
//! - the published files keep the experts and the attention matrices in the ternary formats TQ1_0 or TQ2_0 (`lowbit.rs`) and the output head
//!   in Q4_K or F16. A 3-D expert tensor `[cols, rows, n_expert]` is read as ONE matrix of `rows * n_expert` rows of `cols` values (the GGUF
//!   order: the first dimension runs fastest); expert `e` owns the rows `e * rows .. (e + 1) * rows` (`Tensor::slice_rows`). A TQ block holds
//!   256 weights, a row holds `cols / 256` whole blocks (2048 / 256 = 8 for gate and up, 512 / 256 = 2 for down), so a row never shares a block
//!   with its neighbour and the slice of an expert starts on a block boundary. The formats are never repacked.
//!
//! The KV cache keeps the whole context for every layer, also for the sliding ones (as Gemma 3, Mellum and Aion do here).
//!
//! The chat is rendered from the Jinja of the file by the generic path (`chat_generic.rs`): ChatML whose generation prompt ALWAYS opens a
//! `<think>` block (there is no `enable_thinking` switch) and whose history keeps the reasoning of every earlier answer; the hand-written
//! ChatML path would add the default system text of Qwen and would not open the block. Pre-tokenizer `qwen2`.
//!
//! What llama.cpp hard-codes for this architecture and a file could contradict (softmax router, renormalised weights, scale 1) is refused
//! here when the file says otherwise, instead of being ignored as llama.cpp does: such a file is inconsistent.
//!
//! Planted bugs (`BURITI_PLANT_A76_MAPLE=n`, tests only): 1 the full layers rotate too, 2 the sliding layers see the whole context, 3 `up` is
//! clamped only from above, 4 no clamp at all, 5 `up` is not clamped, 6 the gate is clamped from below too, 7 the window is one position too
//! wide, 8 `rope.freq_base_swa` is ignored, 9 every layer uses the limit of layer 0, 10 a file with a sigmoid router is accepted, 11 a file
//! that turns the renormalisation of the expert weights off is accepted, 12 a BOS is put before the prompt, 13 another pre-tokenizer is
//! accepted, 14 a limit of zero clamps (llama.cpp: no clamp at or below 1e-6), 15 the batch path does not clamp, 16 a file whose sliding
//! layers rotate another number of dimensions is accepted.

use crate::native::gguf::{Gguf, Value};

pub(crate) const ARCH: &str = "maple";
/// the pre-tokenizer name of the published files (`LLAMA_VOCAB_PRE_TYPE_QWEN2`, llama-vocab.cpp b13683)
pub(crate) const PRE: &str = "qwen2";
/// the metadata key of the limits: one number, or one number per layer
const CLAMP_KEY: &str = "maple.swiglu_clamp_exp";
/// llama.cpp `build_moe_ffn`: `if (limit > eps)` with `eps = 1e-6f`; at or below it the plain SwiGLU runs
const CLAMP_EPS: f32 = 1e-6;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A76_MAPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_: u32) -> bool {
    false
}

/// The kinds of the layers, the window and the RoPE base of the sliding ones.
pub(crate) struct Plan {
    sliding: Vec<bool>,
    window: usize,
    base_swa: Option<f32>,
}

impl Plan {
    /// `(sliding window, no rotation)` of layer `i`: a sliding layer rotates, a full layer has no position encoding.
    pub(crate) fn kind(&self, i: usize) -> (bool, bool) {
        let s = self.sliding[i];
        (s && !plant(2), !s && !plant(1))
    }

    /// Positions a sliding layer sees, the current one included.
    pub(crate) fn window(&self) -> usize {
        if plant(7) {
            self.window + 1
        } else {
            self.window
        }
    }

    /// The RoPE base of the layers that rotate (the sliding ones): `rope.freq_base_swa` when the file has it, else `theta` (`rope.freq_base`),
    /// as `load_arch_hparams` of llama.cpp sets `rope_freq_base_train_swa`.
    pub(crate) fn rope_base(&self, theta: f32) -> f32 {
        match self.base_swa {
            Some(b) if !plant(8) => b,
            _ => theta,
        }
    }
}

/// One number of the metadata that may be written as an integer or as a float.
fn number(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// The limits of the file: `None` when the key is missing or is not a number or a list of numbers; one entry for a scalar.
fn clamp_list(g: &Gguf) -> Option<Vec<f64>> {
    let v = g.meta.get(CLAMP_KEY)?;
    match v.map_arr(number) {
        Some(list) => list.into_iter().collect(),
        None => number(v).map(|x| vec![x]),
    }
}

/// Reads the layer kinds and refuses every variant this engine would compute differently from llama.cpp.
pub(crate) fn plan(g: &Gguf, n_layer: usize) -> Result<Plan, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    // llama.cpp reads both without a default (`get_key`, `get_arr`): a positive window and one flag per layer
    let window = g.u64(&key("attention.sliding_window")).unwrap_or(0);
    let sliding: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")).and_then(|v| v.map_arr(|x| x.as_bool().or_else(|| x.as_u64().map(|n| n != 0)))) {
        Some(list) if list.len() == n_layer && window > 0 && window <= i32::MAX as u64 && list.iter().all(Option::is_some) => list.into_iter().flatten().collect(),
        _ => return Err(format!("inconsistent hyperparameters in the model ({ARCH}.attention.sliding_window / sliding_window_pattern)")),
    };
    // hard-coded in llama.cpp for this architecture: softmax router (1), chosen weights divided by their sum, scale 1
    let gating = g.u64(&key("expert_gating_func")).unwrap_or(1);
    if gating != 1 && !plant(10) {
        return Err(format!("{ARCH}.expert_gating_func = {gating} is not supported by the own engine (only the softmax router)"));
    }
    if g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool) == Some(false) && !plant(11) {
        return Err(format!("{ARCH}.expert_weights_norm = false is not supported by the own engine (llama.cpp always renormalises the expert weights of this architecture)"));
    }
    if g.f64(&key("expert_weights_scale")).is_some_and(|s| (s - 1.0).abs() > 1e-6) {
        return Err(format!("{ARCH}.expert_weights_scale is not supported by the own engine (only 1)"));
    }
    // llama.cpp takes one number or one per layer; the loader of `model.rs` reads one number for every layer
    if g.meta.contains_key(&key("expert_feed_forward_length")) && g.u64(&key("expert_feed_forward_length")).is_err() {
        return Err(format!("{ARCH}.expert_feed_forward_length with one value per layer is not supported by the own engine (only one number)"));
    }
    if g.u64(&key("expert_shared_count")).unwrap_or(0) > 0 {
        return Err(format!("{ARCH}.expert_shared_count is not supported by the own engine (this architecture has no shared expert)"));
    }
    // required by llama.cpp (`get_key_or_arr` without a default): one limit, or one per layer; never negative
    match clamp_list(g) {
        Some(list) if (list.len() == 1 || list.len() == n_layer) && list.iter().all(|x| x.is_finite() && *x >= 0.0) => {}
        Some(_) => return Err(format!("inconsistent hyperparameters in the model ({CLAMP_KEY})")),
        None => return Err(format!("{CLAMP_KEY} is missing from the model file")),
    }
    // the sliding layers are the ones that rotate: their own head size or rotation size would need a second table
    let head = g.u64(&key("attention.key_length")).ok();
    let rot = g.u64(&key("rope.dimension_count")).ok().or(head);
    let differs = |k: &str, full: Option<u64>| g.u64(&key(k)).is_ok_and(|x| full != Some(x));
    if (differs("rope.dimension_count_swa", rot) || differs("attention.key_length_swa", head) || differs("attention.value_length_swa", head)) && !plant(16) {
        return Err(format!("{ARCH}: sliding layers with their own head size or rotation size are not supported by the own engine"));
    }
    // no scaled rotation: the file has none, and the full layers do not rotate at all
    if g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str).is_some_and(|t| t != "none") {
        return Err(format!("{ARCH}.rope.scaling.type is not supported by the own engine (only plain RoPE)"));
    }
    if g.f64(&key("rope.scaling.attn_factor")).is_some_and(|f| (f - 1.0).abs() > 1e-6) {
        return Err(format!("{ARCH}.rope.scaling.attn_factor is not supported by the own engine (only 1)"));
    }
    let base_swa = match g.f64(&key("rope.freq_base_swa")) {
        Some(v) if v.is_finite() && v > 1.0 => Some(v as f32),
        Some(_) => return Err(format!("inconsistent hyperparameters in the model ({ARCH}.rope.freq_base_swa)")),
        None => None,
    };
    Ok(Plan { sliding, window: window as usize, base_swa })
}

/// The limit of the clamped SwiGLU of the experts of layer `li`; 0 = no clamp (every other architecture, a layer index that is not a real
/// layer, a limit at or below 1e-6). Read from the metadata at every call: two hash lookups per layer and token, nothing next to the products
/// (what could later move to a field of `Moe` in the shared code).
pub(crate) fn layer_clamp(g: &Gguf, li: usize) -> f32 {
    if g.meta.get("general.architecture").and_then(Value::as_str) != Some(ARCH) || plant(4) {
        return 0.0;
    }
    let li = if plant(9) { 0 } else { li };
    let limit = match g.meta.get(CLAMP_KEY) {
        Some(Value::A(a)) => a.get(li).and_then(number),
        Some(v @ Value::N(_)) => v.map_arr(number).and_then(|a| a.get(li).copied().flatten()),
        Some(v) => number(v),
        None => None,
    };
    let limit = limit.unwrap_or(0.0) as f32;
    if plant(14) && limit <= CLAMP_EPS {
        // the planted bug: "no limit" read as a limit of zero
        return f32::MIN_POSITIVE;
    }
    limit
}

/// The clamp of `ggml_swiglu_clamp`, applied to the two products BEFORE the engine's `silu_mul` (`silu(gate) * up`): the gate only from
/// above, `up` on both sides. Element by element, so one token and a batch of tokens get the same bits. `limit` at or below 1e-6: nothing.
#[inline]
pub(crate) fn clamp_gate_up(limit: f32, gate: &mut [f32], up: &mut [f32]) {
    if !(limit > CLAMP_EPS) && !(plant(14) && limit > 0.0) {
        return;
    }
    let limit = if plant(14) && limit <= CLAMP_EPS { 0.0 } else { limit };
    if plant(6) {
        gate.iter_mut().for_each(|g| *g = g.clamp(-limit, limit));
    } else {
        gate.iter_mut().for_each(|g| *g = g.min(limit));
    }
    if plant(5) {
        return;
    }
    if plant(3) {
        up.iter_mut().for_each(|u| *u = u.min(limit));
    } else {
        up.iter_mut().for_each(|u| *u = u.clamp(-limit, limit));
    }
}

/// `clamp_gate_up` for the rows of a batch (the same function; planted bug 15 forgets it there).
#[inline]
pub(crate) fn clamp_gate_up_rows(limit: f32, gate: &mut [f32], up: &mut [f32]) {
    if plant(15) {
        return;
    }
    clamp_gate_up(limit, gate, up)
}
