//! Mellum 2.1 12B-A2.5B Thinking (`general.architecture = "mellum"`, JetBrains, Apache 2.0): what the main path of `model.rs` needs to know.
//!
//! Read from llama.cpp b13683 (MIT), `src/models/mellum.cpp` (the whole file: `load_arch_hparams`, `load_arch_tensors` and the graph),
//! `llama_model_rope_type` (NeoX pairs), `llama-hparams.cpp` (`is_masked_swa`: a sliding layer sees the last `n_swa` positions, the current one
//! included), `llama-context.cpp` (the YaRN magnitude is computed, the `yarn_attn_factor` of the file is ignored) and from the header of
//! `JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF` Q4_K_M.
//!
//! The layer is the Qwen3-MoE one (RMS norms, Q/K norm per head before the rotation, softmax router, weights of the chosen experts divided by
//! their sum, no shared expert). What is new is that the layers are of two kinds, one bool per layer (`attention.sliding_window_pattern`):
//! - sliding (3 of every 4): the last 1024 positions, plain RoPE with `rope.freq_base_swa`, magnitude 1;
//! - full (every 4th): the whole context, YaRN (factor 16 over 8192 positions) with magnitude `1 + 0.1 ln 16`.
//!
//! The KV cache keeps the whole context for every layer, also for the sliding ones (as Gemma 3 does here): more memory than strictly needed.
//!
//! Planted bugs (`BURITI_PLANT_A71_MELLUM=n`, tests only): 1 sliding and full layers swapped, 2 the YaRN magnitude also in the sliding layers,
//! 3 YaRN frequencies in the sliding layers, 4 a file with a sigmoid router is accepted, 5 thinking off does not close an empty block,
//! 6 the reasoning of the answers after the last question is dropped, 7 the digits are not split one by one.

use crate::native::gguf::{Gguf, Value};

pub(crate) const ARCH: &str = "mellum";
/// the pre-tokenizer name of the file: every digit alone, then the GPT-2 expression (`LLAMA_VOCAB_PRE_TYPE_MELLUM2`, llama-vocab.cpp b13683)
pub(crate) const PRE: &str = "mellum2";

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A71_MELLUM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_: u32) -> bool {
    false
}

/// The kinds of the layers and the RoPE base of the sliding ones.
pub(crate) struct Plan {
    sliding: Vec<bool>,
    base_swa: Option<f32>,
}

impl Plan {
    /// `(sliding window, local RoPE)` of layer `i`: the two always go together.
    pub(crate) fn kind(&self, i: usize) -> (bool, bool) {
        let s = self.sliding[i] != plant(1);
        (s, s)
    }

    /// The pair frequencies of the sliding layers (`theta`: the base of the full ones, used when the file has no other).
    pub(crate) fn local_freqs(&self, n_rot: usize, theta: f32) -> Vec<f32> {
        let base = self.base_swa.unwrap_or(theta);
        let scale = if plant(3) { 1.0 / 16.0 } else { 1.0 };
        (0..n_rot / 2).map(|i| base.powf(-(2.0 * i as f32) / n_rot as f32) * scale).collect()
    }
}

/// Reads the layer kinds and refuses every variant this engine would compute differently from llama.cpp.
pub(crate) fn plan(g: &Gguf, n_layer: usize) -> Result<Plan, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let window = g.u64(&key("attention.sliding_window")).unwrap_or(0);
    let sliding: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")) {
        _ if window == 0 => vec![false; n_layer],
        Some(Value::A(a)) if a.len() >= n_layer => a.iter().take(n_layer).map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect(),
        Some(Value::A(_)) => return Err(format!("inconsistent hyperparameters in the model ({ARCH}.attention.sliding_window_pattern)")),
        // one number p: every p-th layer is full
        other => {
            let p = other.and_then(Value::as_u64).unwrap_or(4) as usize;
            (0..n_layer).map(|i| p > 0 && i % p < p - 1).collect()
        }
    };
    // 1 = softmax (the default of llama.cpp for this architecture); the file does not carry the key
    let gating = g.u64(&key("expert_gating_func")).unwrap_or(1);
    if gating > 1 && !plant(4) {
        return Err(format!("{ARCH}.expert_gating_func = {gating} is not supported by the own engine (only the softmax router)"));
    }
    if g.u64(&key("nextn_predict_layers")).unwrap_or(0) > 0 {
        return Err("this Mellum file carries a multi-token-prediction block, which the own engine does not read: use the file without it".into());
    }
    if g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str).is_some_and(|t| t != "yarn" && t != "none") {
        return Err(format!("{ARCH}.rope.scaling.type is not supported by the own engine (only yarn)"));
    }
    // `Yarn::dense_pair_freqs` has the two defaults built in
    let near = |k: &str, want: f64| g.f64(&key(k)).is_none_or(|v| (v - want).abs() < 1e-3);
    if !near("rope.scaling.yarn_beta_fast", 32.0) || !near("rope.scaling.yarn_beta_slow", 1.0) {
        return Err(format!("{ARCH}: the YaRN beta values of the file are not supported by the own engine (only 32 and 1)"));
    }
    Ok(Plan { sliding, base_swa: g.f64(&key("rope.freq_base_swa")).map(|v| v as f32) })
}

// ------------------------------------------------------------------------------------------------------------- chat

/// Is this the chat template of the published file (ChatML, Hermes JSON calls, `enable_thinking`, reasoning kept only after the last question)?
pub(crate) fn is_known_template(tmpl: &str) -> bool {
    ["<|im_start|>", "enable_thinking is false", "loop.index0 > ns.last_query_index", "<tools>", "<tool_call>", "{%- if reasoning_content %}"].iter().all(|m| tmpl.contains(m))
}

/// What follows `<|im_start|>` at the end of the prompt. With thinking on the model opens the block by itself; off, the template closes an empty one.
pub(crate) fn generation_prompt(thinking: bool) -> &'static str {
    if thinking || plant(5) {
        "assistant\n"
    } else {
        "assistant\n<think>\n\n</think>\n\n"
    }
}

/// An answer that comes after the last question (the turns of a tool call): the template writes its reasoning back. `None` when it has none; the
/// caller then writes the plain content.
pub(crate) fn history_with_reasoning(content: &str) -> Option<String> {
    let first = content.split("</think>").next().filter(|f| f.len() < content.len())?;
    let reasoning = first.trim_end_matches('\n').rsplit("<think>").next().unwrap_or("").trim_matches('\n');
    if reasoning.is_empty() || plant(6) {
        return None;
    }
    let answer = content.rsplit("</think>").next().unwrap_or("").trim_start_matches('\n');
    Some(format!("<think>\n{reasoning}\n</think>\n\n{answer}"))
}
