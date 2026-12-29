//! Tencent Hunyuan dense (`hunyuan-dense`: Hy-MT3 1.8B, round a70). The graph is the Llama one (RMS norms, SiLU gate, no bias, NeoX RoPE) with ONE
//! difference: the per-head RMS norm of Q and K comes AFTER the rotation, not before it as in Qwen3 and Gemma 3. The rotation keeps the length of a
//! head, so the RMS itself is the same number; what changes is which rotated component each learned weight multiplies, so the order matters.
//!
//! Read from llama.cpp b13683 (MIT): `src/models/hunyuan-dense.cpp` (uses the graph of `src/models/hunyuan-vl.cpp`: `ggml_rope_ext`, then `attn_k_norm`
//! and `attn_q_norm`), `llama_model_rope_type` (`LLAMA_ROPE_TYPE_NEOX`), `src/llama-vocab.cpp` (pre-tokenizer `hunyuan-dense`: the three expressions of
//! `joyai-llm`, which `dsv41/prompt.rs::pieces` implements). The chat goes through the Jinja of the file (`chat_generic.rs`): no hand-written format.
//!
//! Planted bugs (`BURITI_PLANT_A70_HY=n`): 1 the norm before the rotation, 2 adjacent-pair rotation, 3 only the batch path norms first, 4 only the path of
//! several conversations norms first, 5 the plain Llama splitter instead of the pre-tokenizer of the file, 6 `rope.scaling.alpha` ignored.

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A70_HY").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_: u32) -> bool {
    false
}

pub(crate) const ARCH: &str = "hunyuan-dense";

/// The RoPE base of the file. The converter writes a base that already holds the factor; a file that keeps `rope.scaling.alpha` instead gets
/// `base * alpha^(dim / (dim - 2))` (llama.cpp `src/models/hunyuan-vl.cpp`, `load_arch_hparams`).
pub(crate) fn theta(base: f32, alpha: Option<f64>, dim: usize) -> f32 {
    match alpha {
        Some(a) if a > 0.0 && a.is_finite() && dim > 2 && !plant(6) => base * (a as f32).powf(dim as f32 / (dim - 2) as f32),
        _ => base,
    }
}
