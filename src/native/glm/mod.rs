//! Building blocks for the two GLM-5.3 architectures of llama.cpp b12606 (agent gl2, 2026-12-12), written and tested alone, before
//! (and without) a model loader:
//!
//! * `glm-dsa` (GLM-5.3, 753B): MLA (`mla.rs`) + the DSA "lightning indexer" (`dsa.rs`, `indexer_scores` / `dsa_select`) + the sigmoid
//!   router (`laguna/router.rs`).
//! * `glm5-next` (GLM-5.3-Flash, 321B): hyper-connections with 4 residual streams (`hc.rs`), KDA linear-attention layers (`kda.rs`, a
//!   child of `qwen35_kda.rs`), nope-only MLA with an indexer over POOLED keys (`dsa.rs`, `pool_key` / `pool_select`), SwiGLU with a
//!   clamp (`swiglu_clamp` below).
//!
//! WHAT THIS IS NOT: there is no GGUF loader, no session, no tokenizer/template work and no registered architecture. Nothing here makes a
//! model runnable; it is the exact math of the new layers, checked against independent f64 references (see `glm_tests.rs`).
//!
//! Test-only planted defects (CLAUDE.md principle 3): `PLANT` holds the id of ONE defect (0 = none); `planted(id)` is `false` outside
//! the tests. `BURITI_GLM_PLANT=<id>` plants one for a whole run of the built test executable. Ids: 1-5 `hc.rs`, 10-18 `dsa.rs`,
//! 30-33 `kda.rs`, 40 here, 50-54 `glm_dsa.rs`, 61-70 `glm_next.rs` (gl3: 61 expert limit, 62-63 KDA gate, 64-65 KDA conv, 66 KDA state, 67 KDA output gate,
//! 68 pool gate, 69 top_k, 70 pool members of earlier batches).
#![allow(dead_code)]

pub(crate) mod dsa;
pub(crate) mod hc;

#[cfg(test)]
#[path = "glm_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The tests that touch `PLANT` (or run code that reads it) take turns on this lock.
#[cfg(test)]
pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[inline(always)]
pub(crate) fn planted(id: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_GLM_PLANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}

/// `ggml_swiglu_clamp` (b12606 ops.cpp), what `build_moe_ffn` and `build_ffn` use for `glm5-next` when the file gives a limit
/// (`swiglu_clamp_exp` / `swiglu_clamp_shexp`, per layer; a limit of at most 1e-6 means "no clamp" and the ordinary SwiGLU runs):
/// `gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`, result `silu(gate) * up`, written into `gate`.
pub(crate) fn swiglu_clamp(gate: &mut [f32], up: &[f32], limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    for (g, &u) in gate.iter_mut().zip(up) {
        // planted 40: the up projection is not clamped
        let u = if planted(40) { u } else { u.clamp(-limit, limit) };
        let x = g.min(limit);
        *g = x / (1.0 + (-x).exp()) * u;
    }
}

/// `true` when layer `il` of a `glm-dsa` model has its own ("full") indexer, `false` when it reuses the selection of the previous full
/// layer. `types` is the file's `attention.indexer.types` array when present; otherwise llama.cpp's defaults: every layer is full for
/// a context length below 1,048,576 (GLM-5 and 5.1), and for GLM-5.2/5.3 layers 0, 1 and then every fourth layer from 2 (2, 6, 10, ...).
pub(crate) fn indexer_is_full(il: usize, types: Option<&[u32]>, n_ctx_train: u64) -> bool {
    if let Some(t) = types {
        if il < t.len() {
            return t[il] != 0;
        }
    }
    if n_ctx_train < 1_048_576 {
        return true;
    }
    il < 2 || (il - 2) % 4 == 0
}
