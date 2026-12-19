//! A25-LORAGPU: the memory plan and the eligibility rules of the GPU trainer (pure functions, tested without a GPU).
//!
//! The memory plan of the first version, for a small dense model (Qwen2 0.5B class) on a 4 GB card:
//! - the frozen weights are held in VRAM as f32 (dequantized once; 60 MB per layer for the 0.5B, 1.4 GB in all); a model whose weights do not fit is
//!   REFUSED (the CPU trainer runs instead). Streaming the layers from the CPU for every example is not implemented;
//! - the embedding, the output norm and the output head stay on the CPU (the head is the vocabulary-tiled int8 head that already exists), so the
//!   vocabulary (136 M floats for the 0.5B) never goes to the GPU; only `[t, d]` activations cross the bus (twice per example);
//! - activation checkpointing per layer: the input of every layer is kept (`xs`), the tape of ONE layer is recomputed in the backward;
//! - the sequence capacity `t_cap` is limited by the budget; an example longer than the capacity makes the plan fail with a clear message.

#![allow(dead_code)]

use super::ops::{Dims, Layout};

/// Default budget in MB of video memory for the trainer (a 4 GB card keeps some for the desktop); `BURITI_LORA_GPU_MB` overrides it.
pub const DEFAULT_BUDGET_MB: u64 = 3000;
/// Longest sequence the first version accepts (a submission that runs too long hits the operating system's GPU watchdog, about 2 s on Windows).
pub const MAX_T: usize = 1024;
/// Most bytes of one storage binding the plan assumes when the adapter does not say (the WebGPU default).
pub const DEFAULT_MAX_BINDING: u64 = 128 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub t_cap: usize,
    /// bytes of every buffer of the layout
    pub bytes: u64,
    pub persist_bytes: u64,
    pub scratch_bytes: u64,
    pub max_buffer_bytes: u64,
}

/// Rounds a sequence length up to a multiple of 32 (so a growing batch does not reallocate the scratch every time).
pub fn round_t(t: usize) -> usize {
    t.div_ceil(32).max(1) * 32
}

/// Can the GPU path handle this shape at all (independent of memory)?
pub fn eligible(d: &Dims) -> Result<(), String> {
    if d.nkv == 0 || d.nh % d.nkv != 0 {
        return Err(format!("the number of attention heads ({}) is not a multiple of the key/value heads ({})", d.nh, d.nkv));
    }
    if d.hd % 2 != 0 {
        return Err(format!("the head size {} is odd (RoPE needs pairs)", d.hd));
    }
    if d.r == 0 {
        return Err("the LoRA rank is 0".to_string());
    }
    Ok(())
}

/// The plan for `nl` layers and sequences up to `t_need` tokens, within `budget` bytes and a `max_binding` bytes per buffer.
pub fn plan(d: &Dims, nl: usize, t_need: usize, budget: u64, max_binding: u64) -> Result<Plan, String> {
    eligible(d)?;
    if t_need == 0 {
        return Err("there is no sequence to train on".to_string());
    }
    if t_need > MAX_T {
        return Err(format!("a sequence of {t_need} tokens is longer than the {MAX_T} that the GPU trainer accepts; use a shorter context"));
    }
    let t_cap = round_t(t_need).min(MAX_T);
    let lay = Layout::new(d, nl, t_cap);
    let (pf, sf) = lay.floats();
    let (persist_bytes, scratch_bytes) = (pf as u64 * 4, sf as u64 * 4);
    let max_buffer_bytes = lay.max_buffer() as u64 * 4;
    if max_buffer_bytes > max_binding {
        return Err(format!("the largest buffer needs {} MB but the adapter allows {} MB per binding", max_buffer_bytes >> 20, max_binding >> 20));
    }
    // the small parameter buffers of a run (one per op) and the driver's own use are not counted exactly: keep a margin of 5 percent
    let bytes = persist_bytes + scratch_bytes;
    if bytes + bytes / 20 > budget {
        return Err(format!(
            "the adapter and the model need about {} MB of video memory ({} MB of weights and adapters, {} MB for a sequence of {t_cap} tokens) but the budget is {} MB",
            (bytes + bytes / 20) >> 20,
            persist_bytes >> 20,
            scratch_bytes >> 20,
            budget >> 20
        ));
    }
    Ok(Plan { t_cap, bytes, persist_bytes, scratch_bytes, max_buffer_bytes })
}

/// The budget in bytes: `BURITI_LORA_GPU_MB` when set (a plain number of MB), else the default.
pub fn budget_bytes() -> u64 {
    std::env::var("BURITI_LORA_GPU_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb >= 64).unwrap_or(DEFAULT_BUDGET_MB) << 20
}
