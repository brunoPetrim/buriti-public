//! `mistral3` text decoder (Ministral 3 3B/8B/14B, Devstral Small 2): the plain Llama graph (GQA, SwiGLU, no biases, RoPE on
//! adjacent pairs, tied or separate output matrix) with three differences, all read from llama.cpp b12606
//! (`src/models/mistral3.cpp`, `src/llama-context.cpp` lines 259 to 300, `src/llama-graph.cpp` `llm_graph_input_attn_temp`):
//!
//! 1. `head_dim` comes from `attention.key_length` (128) and is NOT `n_embd / n_head` (3072 / 32 = 96 in the 3B). The common loader
//!    already takes the key; this file only documents it and tests it.
//! 2. YaRN RoPE (`rope.scaling.type = yarn`, factor 16 or 48, `original_context_length` 16384 or 8192, `yarn_beta_fast` 32, `yarn_beta_slow` 1).
//!    The frequencies are the usual YaRN blend. The MAGNITUDE factor is not the one of the Qwen3 R1 files: with `yarn_log_multiplier`
//!    = 1 llama.cpp sets the context's `yarn_attn_factor = gm(f, 1) / gm(f, lm) * 1 / (1 + 0.1 ln f)` (`gm(f, m) = 1 + 0.1 m ln f`) and
//!    ggml then multiplies cos and sin by `1 + 0.1 ln f` again, so the net factor is `gm(f, 1) / gm(f, lm)`, which is exactly 1 for
//!    `lm` = 1. Without the key (`lm` = 0) it is `1 + 0.1 ln f` (what the dense path of `model.rs` already does).
//! 3. Attention temperature (`attention.temperature_scale` = 0.1, the Llama 4 trick): after RoPE, Q of the token at position `p` is
//!    multiplied by `ln(floor(p / n_ctx_orig) + 1) * scale + 1`. It is exactly 1.0 for every position below `n_ctx_orig` (16384 in
//!    the 3B, 8192 in Devstral), so it only matters in long contexts. `n_ctx_orig` is the YaRN original context length
//!    (`hparams.n_attn_temp_floor_scale = n_ctx_orig_yarn`), the offset is 0 and the power form is off.
//!
//! The vision tower (`v.*`) and the projector live in a separate mmproj file and are not read. Voxtral-realtime's ada-norm tensors and the
//! MoE branch that the llama.cpp loader also accepts under this name are refused here (not implemented).

use crate::native::gguf::{Gguf, Value};
use crate::native::gptoss::yarn::Yarn;

/// Test-only planted defects (CLAUDE.md principle 3), chosen by the environment variable `BURITI_PLANT_MI3` of the test process.
/// Outside the tests `planted` is always false and the call disappears.
#[cfg(test)]
pub(crate) fn planted(id: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_MI3").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}

/// Parameters of the attention temperature: `(scale, floor)`.
pub(super) type AttnTemp = (f32, usize);

/// What the loader needs from the file besides the common keys.
pub(super) struct Rope {
    pub inv_freq: Vec<f32>,
    /// magnitude factor applied to cos and sin (net, see the module comment)
    pub mscale: f32,
    pub temp: Option<AttnTemp>,
}

/// Net factor on cos and sin of a YaRN file read by llama.cpp b12606 (`llama-context.cpp`, then ggml's own `1 + 0.1 ln(1/freq_scale)`).
/// `attn_factor_file` is `rope.scaling.attn_factor` (1 if absent), `log_mul` is `rope.scaling.yarn_log_multiplier` (0 if absent).
pub(super) fn yarn_mscale(factor: f32, attn_factor_file: f32, log_mul: f32) -> f32 {
    let gm = |f: f32, m: f32| if f <= 1.0 { 1.0 } else { 0.1 * m * f.ln() + 1.0 };
    let ctx_factor = if log_mul != 0.0 { gm(factor, 1.0) / gm(factor, log_mul) } else { gm(factor, 1.0) };
    // the context cancels ggml's factor, ggml multiplies it back
    let net = ctx_factor * (1.0 / (1.0 + 0.1 * factor.ln())) * (1.0 + 0.1 * factor.ln());
    net * attn_factor_file
}

/// A "not supported by the own engine" error the experimental fallback understands (it moves the model to llama.cpp).
fn unsupported(what: &str) -> String {
    crate::errcode::coded("err_arch", &[what], format!("Architecture '{what}' is not supported by the own engine yet. Use the llama.cpp engine."))
}

/// Refuses what this loader does not implement and returns the RoPE tables (`n_rot`, `theta` as read by the caller).
pub(super) fn load_rope(g: &Gguf, key: &dyn Fn(&str) -> String, n_rot: usize, theta: f32, n_ctx_orig: usize) -> Result<Rope, String> {
    if !g.tensors.contains_key("blk.0.attn_q.weight") {
        return Err("mistral3 file without the text tensors (blk.0.attn_q.weight): a vision projector file cannot be loaded as a model".into());
    }
    if g.u64(&key("expert_count")).unwrap_or(0) > 0 {
        return Err(unsupported("mistral3 with experts"));
    }
    if g.tensors.contains_key("blk.0.ffn_norm_ada_down.weight") {
        return Err(unsupported("mistral3 with an adaptive RMS norm (Voxtral realtime)"));
    }
    let typ = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str).unwrap_or("");
    let attn_factor_file = g.f64(&key("rope.scaling.attn_factor")).unwrap_or(1.0) as f32;
    let (mut inv_freq, mut mscale) = ((0..n_rot / 2).map(|i| theta.powf(-(2.0 * i as f32) / n_rot as f32)).collect::<Vec<f32>>(), attn_factor_file);
    if typ == "yarn" {
        let factor = g.f64(&key("rope.scaling.factor")).ok_or("rope.scaling.type is yarn but rope.scaling.factor is missing")? as f32;
        if factor > 1.0 && factor.is_finite() && !planted(5) {
            let beta_fast = g.f64(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f32;
            let beta_slow = g.f64(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f32;
            let log_mul = g.f64(&key("rope.scaling.yarn_log_multiplier")).unwrap_or(0.0) as f32;
            let y = Yarn { n_dims: n_rot, n_ctx_orig, base: theta, freq_scale: 1.0 / factor, ext_factor: 1.0, attn_factor: 1.0, beta_fast, beta_slow, truncate: true };
            let corr = y.corr_dims();
            inv_freq = (0..n_rot / 2)
                .map(|k| {
                    let mix = Yarn::ramp(corr[0], corr[1], 2 * k) * y.ext_factor;
                    theta.powf(-(2.0 * k as f32) / n_rot as f32) * (y.freq_scale * (1.0 - mix) + mix)
                })
                .collect();
            mscale = yarn_mscale(factor, attn_factor_file, log_mul);
            if planted(1) {
                // a plausible mistake: the Qwen3 R1 rule (1 + 0.1 ln f) used although the file carries yarn_log_multiplier
                mscale = attn_factor_file * (1.0 + 0.1 * factor.ln());
            }
        }
    } else if !typ.is_empty() && typ != "none" {
        return Err(unsupported(&format!("mistral3 with rope scaling '{typ}'")));
    }
    let scale = g.f64(&key("attention.temperature_scale")).unwrap_or(0.0) as f32;
    let temp = if scale != 0.0 {
        if n_ctx_orig == 0 {
            return Err("invalid original context length for the attention temperature scaling".into());
        }
        Some((scale, n_ctx_orig))
    } else {
        None
    };
    Ok(Rope { inv_freq, mscale, temp })
}

/// The factor Q is multiplied by after RoPE at position `pos` (1.0 below `floor`, exactly).
#[inline]
pub(super) fn q_factor(temp: Option<AttnTemp>, pos: usize) -> f32 {
    match temp {
        None => 1.0,
        Some((scale, floor)) => {
            if planted(2) {
                return 1.0;
            }
            // llama.cpp: float pos, float floor-scale; `std::log(floor(pos / floor) + 1.0) * scale + 1.0` in double, stored as f32
            (((pos as f32 / floor as f32).floor() as f64 + 1.0).ln() * scale as f64 + 1.0) as f32
        }
    }
}

/// Multiplies the query vectors (`n_head` heads of `hd` values) of one token by the temperature factor of its position.
#[inline]
pub(super) fn scale_q(q: &mut [f32], temp: Option<AttnTemp>, pos: usize) {
    let f = q_factor(temp, pos);
    if f != 1.0 {
        q.iter_mut().for_each(|v| *v *= f);
    }
}

/// The `default_system_message` of a Mistral template, when the template defines it as one literal Jinja string and does nothing else with it
/// (no `strftime_now`, no `.replace(`: Mistral Small 3.2 substitutes the date, which the engine could not reproduce).
/// `Some(Ok(text))`: the text exactly as llama.cpp renders it (the placeholders `{today}` and `{yesterday}` stay as typed, because
/// nothing replaces them); `Some(Err)`: defined but not understood; `None`: the template has no such variable.
pub(crate) fn default_system_message(tmpl: &str) -> Option<Result<String, ()>> {
    const NAME: &str = "default_system_message";
    let at = tmpl.find(NAME)?;
    let rest = &tmpl[at + NAME.len()..];
    let rest = rest.trim_start();
    let Some(rest) = rest.strip_prefix('=') else { return Some(Err(())) };
    if !tmpl[..at].trim_end().ends_with("set") || tmpl.contains("strftime_now") || tmpl.contains(".replace(") || tmpl.contains("| replace") {
        return Some(Err(()));
    }
    let rest = rest.trim_start();
    let Some(body) = rest.strip_prefix('\'') else { return Some(Err(())) };
    let mut out = String::new();
    let mut it = body.chars();
    loop {
        match it.next() {
            None => return Some(Err(())),
            Some('\'') => break,
            Some('\\') => match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(c @ ('\'' | '"' | '\\')) => out.push(c),
                _ => return Some(Err(())),
            },
            Some(c) => out.push(c),
        }
    }
    // the rest of the statement must close it; the variable must not be used in a way other than `if default_system_message != ''` and the render
    let tail = it.as_str().trim_start();
    if !(tail.starts_with("%}") || tail.starts_with("-%}")) {
        return Some(Err(()));
    }
    // and the template must use it only the way the three known Mistral templates do
    if !tmpl.contains("default_system_message != ''") || !tmpl.contains("'[SYSTEM_PROMPT]' + default_system_message + '[/SYSTEM_PROMPT]'") {
        return Some(Err(()));
    }
    Some(Ok(out))
}
