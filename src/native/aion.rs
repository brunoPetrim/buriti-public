//! Aion 1.0 Instruct 2.3B (`general.architecture = "aion"`, Microsoft, MIT): what the main path of `model.rs` needs to know.
//!
//! Read from llama.cpp b13683 (MIT): `src/models/aion.cpp` (the whole file: `load_arch_hparams` and `get_rope_params`; the class derives from
//! `llama_model_qwen3`, so the tensors and the graph are those of `src/models/qwen3.cpp`), `llama_model_rope_type` (NeoX pairs),
//! `llama-hparams.h` (`is_masked_swa`: a sliding layer sees the last `n_swa` positions, the current one included; `rope_freq_scale_train_swa`
//! is 1), `llama-context.cpp` (the YaRN magnitude is computed, not read) and from the header of `Aion-1.0-Instruct-2.3B-Q4_K_M.gguf` of
//! `Xylolabs/Aion-1.0-Instruct-2.3B-GGUF` (read by range requests on 2026-12-30; no weight was downloaded).
//!
//! The layer is the dense Qwen3 one (RMS norms, a learned RMS norm per head on Q and on K before the rotation, SwiGLU, tied embeddings). What
//! is new is that the layers are of two kinds, one bool per layer (`attention.sliding_window_pattern`, an irregular list: 21 sliding, 7 full):
//! - sliding: the last 2048 positions, plain RoPE with `rope.freq_base_swa`, magnitude 1;
//! - full: the whole context, YaRN (factor 16 over 2048 positions, beta 32 and 1) with magnitude `1 + 0.1 ln 16`.
//!
//! That is the plan Mellum 2.1 already has (`mellum.rs`), on a dense layer instead of a mixture of experts. The KV cache keeps the whole
//! context for every layer, also for the sliding ones (as Gemma 3 and Mellum do here): more memory than strictly needed.
//!
//! The chat is rendered from the Jinja of the file by the generic path (`chat_generic.rs`): the hand-written path has no format for it. The
//! files carry no `tokenizer.ggml.add_bos_token`, and llama.cpp adds no BOS to a BPE vocabulary without that key.
//!
//! Planted bugs (`BURITI_PLANT_A74_H2=n`, tests only): 1 sliding and full layers swapped, 2 the YaRN magnitude also in the sliding layers,
//! 3 YaRN frequencies in the sliding layers, 4 the sliding layers rotate with the base of the full ones, 5 a file without `rope.freq_base_swa`
//! is accepted, 6 YaRN beta values other than 32 and 1 are accepted, 7 a BOS is put before the prompt, 8 `<|endoftext|>` does not end an
//! answer, 9 the window is one position too wide, 10 the pass that serves several conversations at once (`multi.rs`) gives the sliding layers
//! the YaRN magnitude (what that pass did for every model before this round; Gemma 3 has one magnitude, so nothing showed).

use crate::native::gguf::{Gguf, Value};

pub(crate) const ARCH: &str = "aion";

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A74_H2").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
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
    base_swa: f32,
}

impl Plan {
    /// `(sliding window, local RoPE)` of layer `i`: the two always go together.
    pub(crate) fn kind(&self, i: usize) -> (bool, bool) {
        let s = self.sliding[i] != plant(1);
        (s, s)
    }

    /// Positions a sliding layer sees, the current one included.
    pub(crate) fn window(&self) -> usize {
        if plant(9) {
            self.window + 1
        } else {
            self.window
        }
    }

    /// The pair frequencies of the sliding layers: plain RoPE with their own base (`theta` is the base of the full layers).
    pub(crate) fn local_freqs(&self, n_rot: usize, theta: f32) -> Vec<f32> {
        let base = if plant(4) { theta } else { self.base_swa };
        let scale = if plant(3) { 1.0 / 16.0 } else { 1.0 };
        (0..n_rot / 2).map(|i| base.powf(-(2.0 * i as f32) / n_rot as f32) * scale).collect()
    }
}

/// Reads the layer kinds and refuses every variant this engine would compute differently from llama.cpp.
pub(crate) fn plan(g: &Gguf, n_layer: usize) -> Result<Plan, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    // llama.cpp: "Aion requires a positive sliding window and one attention flag per layer"
    let window = g.u64(&key("attention.sliding_window")).unwrap_or(0);
    let sliding: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")) {
        Some(Value::A(a)) if a.len() == n_layer && window > 0 && window <= i32::MAX as u64 => a.iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect(),
        _ => return Err(format!("inconsistent hyperparameters in the model ({ARCH}.attention.sliding_window / sliding_window_pattern)")),
    };
    // required by llama.cpp too (`get_key` without a default)
    let base_swa = match g.f64(&key("rope.freq_base_swa")) {
        Some(v) if v.is_finite() && v > 1.0 => v as f32,
        Some(_) => return Err(format!("inconsistent hyperparameters in the model ({ARCH}.rope.freq_base_swa)")),
        None if plant(5) => 10000.0,
        None => return Err(format!("{ARCH}.rope.freq_base_swa is missing from the model file")),
    };
    if g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str).is_some_and(|t| t != "yarn" && t != "none") {
        return Err(format!("{ARCH}.rope.scaling.type is not supported by the own engine (only yarn)"));
    }
    // `Yarn::dense_pair_freqs` has the two defaults built in, and the extrapolation factor 1 of a YaRN file
    let near = |k: &str, want: f64| g.f64(&key(k)).is_none_or(|v| (v - want).abs() < 1e-3);
    if (!near("rope.scaling.yarn_beta_fast", 32.0) || !near("rope.scaling.yarn_beta_slow", 1.0) || !near("rope.scaling.yarn_ext_factor", 1.0)) && !plant(6) {
        return Err(format!("{ARCH}: the YaRN beta values of the file are not supported by the own engine (only 32 and 1)"));
    }
    Ok(Plan { sliding, window: window as usize, base_swa })
}
