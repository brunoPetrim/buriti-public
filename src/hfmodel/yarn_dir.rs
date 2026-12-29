//! YaRN of a safetensors folder (a71): Qwen2 / Qwen3 (DeepSeek-R1-0528-Qwen3-8B) and Ministral 3 (`ministral3`), written as the `rope.scaling.*` keys of a
//! converted GGUF. The keys and their sources are those of llama.cpp b13683: `conversion/base.py` lines 2050 to 2064 (type, factor, original context,
//! `attention_factor` else `attn_factor`, the two betas) and `conversion/mistral3.py` lines 24 to 33 (`yarn_log_multiplier = mscale_all_dim`,
//! `attention.temperature_scale = llama_4_scaling_beta`). The engine computes the frequencies (`gptoss::yarn`, `mistral3::load_rope`).
//!
//! The engine's dense path has fixed betas (32 and 1), a truncated correction zone and an extrapolation factor of 1: a config that asks for
//! something else is refused (`err_hf_rope`), never rounded to what we have. Planted bugs: `qwen35_dir::plant` 8, 9, 16 and 17.

use super::qwen35_dir::plant;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Yarn {
    factor: f64,
    orig: usize,
    attn: Option<f64>,
    beta_fast: Option<f64>,
    beta_slow: Option<f64>,
    /// Ministral 3 only: `(mscale_all_dim, llama_4_scaling_beta)`
    ministral: Option<(f64, f64)>,
}

/// The architectures whose YaRN the engine computes.
pub(super) fn reads(arch: &str) -> bool {
    matches!(arch, "qwen2" | "qwen3" | "mistral3")
}

/// The YaRN keys of `o` (`rope_parameters` or `rope_scaling`).
pub(super) fn parse(o: &J, arch: &str) -> Result<Yarn, String> {
    let f = |k: &str| opt_float(o, k).map_err(|_| bad_rope(&format!("yarn {k} is not a number")));
    let factor = f("factor")?.ok_or_else(|| bad_rope("yarn without a factor"))?;
    if factor <= 1.0 || factor > 1e6 {
        return Err(bad_rope("the yarn factor must be above 1"));
    }
    let orig = o.get("original_max_position_embeddings").and_then(as_count).filter(|c| *c > 0 && *c <= 1 << 24).ok_or_else(|| bad_rope("yarn without original_max_position_embeddings"))?;
    let attn = match f("attention_factor")? {
        Some(a) => Some(a),
        None => f("attn_factor")?,
    };
    if attn.is_some_and(|a| a <= 0.0) {
        return Err(bad_rope("the yarn attention factor must be positive"));
    }
    let (beta_fast, beta_slow) = (f("beta_fast")?, f("beta_slow")?);
    if beta_fast.is_some_and(|b| b <= 0.0) || beta_slow.is_some_and(|b| b <= 0.0) {
        return Err(bad_rope("the yarn betas must be positive"));
    }
    if o.get("truncate").and_then(J::as_bool) == Some(false) {
        return Err(bad_rope("yarn with truncate = false"));
    }
    if f("extrapolation_factor")?.is_some_and(|e| e != 1.0) {
        return Err(bad_rope("yarn with an extrapolation_factor other than 1"));
    }
    let ministral = if arch == "mistral3" {
        // llama.cpp reads only `mscale_all_dim` and takes `mscale` as 1
        if f("mscale")?.is_some_and(|m| m != 1.0) {
            return Err(bad_rope("yarn with an mscale other than 1"));
        }
        let lm = f("mscale_all_dim")?.ok_or_else(|| bad_rope("ministral3 without mscale_all_dim"))?;
        let beta = f("llama_4_scaling_beta")?.ok_or_else(|| bad_rope("ministral3 without llama_4_scaling_beta"))?;
        if lm < 0.0 || beta < 0.0 {
            return Err(bad_rope("the ministral3 scales must not be negative"));
        }
        Some((lm, beta))
    } else {
        // the dense path of the engine has the betas of llama.cpp's default written in
        if (beta_fast.is_some_and(|b| b != 32.0) && !plant(17)) || beta_slow.is_some_and(|b| b != 1.0) {
            return Err(bad_rope("yarn betas other than 32 and 1"));
        }
        None
    };
    Ok(Yarn { factor, orig, attn, beta_fast, beta_slow, ministral })
}

/// What only a `ministral3` text config can say and the engine's path does not do.
pub(super) fn check_ministral(cfg: &J, rope: Rope) -> Result<(), String> {
    if !matches!(rope, Rope::Yarn(_)) {
        // the converter asserts it
        return Err(bad_rope("ministral3 must have yarn rope_parameters"));
    }
    if cfg.get("is_causal").and_then(J::as_bool) == Some(false) {
        return Err(bad_cfg("an embedding model (is_causal = false) is not supported for ministral3"));
    }
    if !matches!(cfg.get("hidden_act").and_then(J::as_str), Some("silu") | None) {
        return Err(bad_cfg("hidden_act must be silu for ministral3"));
    }
    if opt_count(cfg, "sliding_window")?.is_some_and(|w| w > 0) {
        return Err(bad_cfg("sliding_window is not supported for ministral3"));
    }
    if cfg.get("head_dim").and_then(as_count).is_none() {
        return Err(bad_cfg("head_dim is missing"));
    }
    Ok(())
}

pub(super) fn set_meta(b: &mut GgufBuilder, arch: &str, y: &Yarn) {
    let k = |s: &str| format!("{arch}.{s}");
    b.set(&k("rope.scaling.type"), Value::S("yarn".into()));
    b.set(&k("rope.scaling.factor"), f32_value(y.factor));
    b.set(&k("rope.scaling.original_context_length"), Value::U(y.orig as u64));
    if let Some(a) = y.attn.filter(|_| !plant(8)) {
        b.set(&k("rope.scaling.attn_factor"), f32_value(a));
    }
    if let Some(v) = y.beta_fast {
        b.set(&k("rope.scaling.yarn_beta_fast"), f32_value(v));
    }
    if let Some(v) = y.beta_slow {
        b.set(&k("rope.scaling.yarn_beta_slow"), f32_value(v));
    }
    if let Some((lm, beta)) = y.ministral {
        if !plant(9) {
            b.set(&k("rope.scaling.yarn_log_multiplier"), f32_value(lm));
        }
        if !plant(16) {
            b.set(&k("attention.temperature_scale"), f32_value(beta));
        }
    }
}
