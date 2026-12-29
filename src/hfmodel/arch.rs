//! `config.json` + safetensors -> the virtual GGUF the engine loads (task T3): architecture mapping, tensor names, Q/K row
//! permutation for llama/mistral, `rope_freqs`, bf16/f16 policy, MLX repack, `meta_only`.
//!
//! The result is a `Gguf` held in memory (`Backing::Owned`) that carries exactly the metadata keys and tensors a converted
//! GGUF has, so `Model::from_gguf` and `Tokenizer::from_gguf` need no change. The rules are llama.cpp's converter
//! (`conversion/llama.py`, `conversion/qwen.py`, `conversion/base.py` at tag b12606); see DESIGN sections 2 and 4.
//!
//! Every problem with external data is a coded error (`err_hf_*`, `err_mlx_*`, `err_st_*`): no panic, no unchecked index.

use std::path::Path;

use serde_json::Value as J;

use super::mlx;
use super::safetensors::{StDir, StDtype, StTensor};
use crate::errcode::coded;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};

#[path = "convert.rs"]
pub mod convert; // float folder -> GGUF file (D151)

#[cfg(test)]
#[path = "phi_gemma_tests.rs"]
mod phi_gemma_tests; // a21: Phi-3 and Gemma 3 4B+ folders

#[cfg(test)]
#[path = "smollm3_minicpm_tests.rs"]
mod smollm3_minicpm_tests; // a71: SmolLM3 folders and the MiniCPM5 pre-tokenizer

#[path = "moe.rs"]
mod moe; // a39: Qwen3-MoE folders (`qwen3_moe`, MLX stacked experts) -> the `qwen3moe` GGUF layout

#[cfg(test)]
#[path = "moe_tests.rs"]
mod moe_tests;

#[path = "qwen35_dir.rs"]
pub(super) mod qwen35_dir; // a71: Qwen3.5 folders (text part) -> the `qwen35` GGUF layout

#[path = "yarn_dir.rs"]
mod yarn_dir; // a71: YaRN of Qwen2/Qwen3 and Ministral 3 folders

#[cfg(test)]
#[path = "a71_dir_tests.rs"]
mod a71_dir_tests;

#[cfg(test)]
#[path = "a71_q35_ref_tests.rs"]
mod a71_q35_ref_tests;

#[derive(Default)]
pub struct BuildOpts {
    /// Test/export only: force float weights to this dtype (F16 reproduces what llama.cpp's converter writes). `None` keeps
    /// BF16 as BF16 (lossless; the 1-D tensors are always F32).
    pub float_as: Option<Dtype>,
    /// Build only the metadata (config + tokenizer arrays skipped), reading NO weights: for `fit.rs`.
    pub meta_only: bool,
    /// Refuse folders whose weights exceed this many bytes (the virtual GGUF is an OWNED copy).
    pub max_bytes: Option<u64>,
    /// Test hook added by S0: `tokenizer.*` metadata to use instead of `tokenizer::tokenizer_meta` (lets T3 test the model
    /// path before T4's adapter exists, and lets the equivalence tests give both sides identical tokenizer keys).
    pub tokenizer_meta: Option<Vec<(String, Value)>>,
}

// ---------------------------------------------------------------------------------------------------------------------
// test-only fault injection (CLAUDE.md rule 3: tests with teeth). Thread-local, so parallel tests never see each other's.
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
thread_local! {
    pub(crate) static FAULT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Round a21 planted bugs (`BURITI_PLANT_A21_<NAME>=1`, read only under `cfg(test)`; always false in the program).
#[cfg(test)]
pub(crate) fn plant(name: &str) -> bool {
    std::env::var(format!("BURITI_PLANT_A21_{name}")).is_ok_and(|v| v == "1")
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_name: &str) -> bool {
    false
}

/// Round a24 planted bugs (`BURITI_PLANT_A24_<NAME>=1`, read only under `cfg(test)`; always false in the program).
#[cfg(test)]
pub(crate) fn plant24(name: &str) -> bool {
    std::env::var(format!("BURITI_PLANT_A24_{name}")).is_ok_and(|v| v == "1")
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant24(_name: &str) -> bool {
    false
}

/// Round a71 planted bugs (`BURITI_PLANT_A71_HFARCH=<n>`, read only under `cfg(test)`; always false in the program): 1 the Q and K rows of
/// SmolLM3 are not permuted, 2 any `no_rope_layers` is accepted, 3 any `layer_types` is accepted for SmolLM3, 4 `rope.dimension_count` is not
/// written for SmolLM3, 5 the SmolLM3 tokenizer is called `llama-bpe`, 6 the MiniCPM5 cascade is called `llama-bpe`, 7 the second expression of
/// the MiniCPM5 cascade is not compared, 8 a RoPE scaling is accepted for SmolLM3.
#[cfg(test)]
pub(crate) fn plant71(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A71_HFARCH").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant71(_n: u32) -> bool {
    false
}

/// Fault numbers: 1 inverse Q/K permutation, 2 untied head dropped, 3 tied head written, 4 no vocab padding,
/// 5 wrong `rope_freqs` smooth band, 6 forgotten bias permutation, 10 8-bit bias dropped (D154), 11 Gemma norm without +1,
/// 12 SentencePiece scores in the wrong order, 13 MLX 5-bit fifth bit dropped, 14 MLX unaligned bit stream read without the next byte. 16 vision/MoE check of `check_config` off, 17 bit-width check off, 18 tokenizer-file check of `inspect` off.
#[cfg(test)]
pub(crate) fn fault(n: u8) -> bool {
    FAULT.with(|f| f.get() == n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn fault(_n: u8) -> bool {
    false
}

// ---------------------------------------------------------------------------------------------------------------------
// error helpers
// ---------------------------------------------------------------------------------------------------------------------

fn bad_cfg(what: &str) -> String {
    coded("err_hf_config", &[what], format!("invalid model configuration: {what}"))
}

fn missing(name: &str) -> String {
    coded("err_hf_config", &[name], format!("the model folder lacks the tensor {name}"))
}

fn bad_rope(what: &str) -> String {
    coded("err_hf_rope", &[what], format!("unsupported RoPE scaling: {what} (the own engine supports default, linear, llama3, for Phi-3 longrope and, for Qwen2, Qwen3 and Ministral 3, yarn)"))
}

// ---------------------------------------------------------------------------------------------------------------------
// architecture and hyper-parameters
// ---------------------------------------------------------------------------------------------------------------------

/// `general.architecture` of a `config.json`: qwen2 | qwen3 | qwen3moe | llama (Mistral is llama) | gemma3 | phi3 | smollm3; anything else is `err_hf_arch`.
/// `model_type` and `architectures[0]` must both be recognised when present, and agree.
pub fn gguf_arch_of_config(cfg: &J) -> Result<&'static str, String> {
    let view = text_view(cfg);
    let cfg = &*view;
    let by_type = cfg.get("model_type").and_then(J::as_str);
    let by_arch = cfg.get("architectures").and_then(J::as_array).and_then(|a| a.first()).and_then(J::as_str);
    let from_type = |t: &str| match t {
        "qwen2" => Some("qwen2"),
        "qwen3" => Some("qwen3"),
        "llama" | "mistral" => Some("llama"),
        "gemma3_text" => Some("gemma3"),
        "phi3" => Some("phi3"),
        "smollm3" => Some("smollm3"),
        "qwen3_moe" => Some("qwen3moe"),
        "qwen3_5_text" => Some("qwen35"),
        "ministral3" => Some("mistral3"),
        _ => None,
    };
    let from_arch = |n: &str| match n {
        "Qwen2ForCausalLM" => Some("qwen2"),
        "Qwen3ForCausalLM" => Some("qwen3"),
        "LlamaForCausalLM" | "MistralForCausalLM" => Some("llama"),
        "Gemma3ForCausalLM" => Some("gemma3"),
        "Phi3ForCausalLM" => Some("phi3"),
        "SmolLM3ForCausalLM" => Some("smollm3"),
        "Qwen3MoeForCausalLM" => Some("qwen3moe"),
        "Qwen3_5ForCausalLM" => Some("qwen35"),
        "Ministral3ForCausalLM" => Some("mistral3"),
        _ => None,
    };
    let refuse = |name: &str| coded("err_hf_arch", &[name], format!("architecture '{name}' is not supported (qwen2, qwen3, qwen3_moe, qwen3_5, llama, mistral, ministral3, phi3, gemma3 and smollm3 are)"));
    match (by_type, by_arch) {
        (None, None) => Err(refuse("?")),
        (Some(t), None) => from_type(t).ok_or_else(|| refuse(t)),
        (None, Some(n)) => from_arch(n).ok_or_else(|| refuse(n)),
        (Some(t), Some(n)) => {
            let a = from_type(t).ok_or_else(|| refuse(t))?;
            let b = from_arch(n).ok_or_else(|| refuse(n))?;
            if a == b {
                Ok(a)
            } else {
                Err(refuse(&format!("{t}/{n}")))
            }
        }
    }
}

/// Gemma 3 4B and larger ship as `Gemma3ForConditionalGeneration`: `model_type = "gemma3"` with the language model in a nested
/// `text_config` (the vision tower is ignored: text only, as the GGUF route does). The view is that `text_config` as a
/// `gemma3_text` config, with the keys that live at the top level (quantization, token ids, tied head) copied in. Every
/// other config is returned unchanged, so a `gemma3` config without `text_config` stays an unknown architecture.
/// Since a71 the same holds for Qwen3.5 (`qwen3_5`, text model `qwen3_5_text`) and Ministral 3 (`mistral3`, text model `ministral3` only: the
/// other text models a `mistral3` config can hold are not read here and keep their refusal).
fn text_view(cfg: &J) -> std::borrow::Cow<'_, J> {
    let ty = cfg.get("model_type").and_then(J::as_str);
    let arch = cfg.get("architectures").and_then(J::as_array).and_then(|a| a.first()).and_then(J::as_str);
    let nested = cfg.get("text_config").filter(|t| t.is_object());
    // (outer type, outer class, text type the nested config must name (None = not checked), type and class of the view)
    let kinds = [
        ("gemma3", "Gemma3ForConditionalGeneration", None, "gemma3_text", "Gemma3ForCausalLM"),
        ("qwen3_5", "Qwen3_5ForConditionalGeneration", Some("qwen3_5_text"), "qwen3_5_text", "Qwen3_5ForCausalLM"),
        ("mistral3", "Mistral3ForConditionalGeneration", Some("ministral3"), "ministral3", "Ministral3ForCausalLM"),
    ];
    let kind = kinds.iter().find(|k| ty == Some(k.0) && arch.is_none_or(|a| a == k.1));
    let (Some((_, _, text_type, view_type, view_class)), Some(t)) = (kind, nested) else {
        return std::borrow::Cow::Borrowed(cfg);
    };
    if text_type.is_some() && t.get("model_type").and_then(J::as_str) != *text_type {
        return std::borrow::Cow::Borrowed(cfg);
    }
    let mut v = t.clone();
    if let Some(o) = v.as_object_mut() {
        o.insert("model_type".into(), J::String((*view_type).into()));
        o.insert("architectures".into(), J::Array(vec![J::String((*view_class).into())]));
        for k in ["quantization", "quantization_config", "tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id"] {
            if !o.contains_key(k) {
                if let Some(x) = cfg.get(k) {
                    o.insert(k.into(), x.clone());
                }
            }
        }
    }
    std::borrow::Cow::Owned(v)
}

/// The values `Gemma3TextConfig` assumes when a key is absent (the 4B `text_config` carries only the hidden size, the layer
/// count, the feed-forward width, the RoPE scaling and the window). The width, depth and feed-forward size have no default here.
fn with_gemma_defaults(cfg: &J) -> J {
    let mut v = cfg.clone();
    let has_theta = rope_object(cfg).is_some_and(|o| o.get("rope_theta").is_some_and(|t| !t.is_null()));
    if let Some(o) = v.as_object_mut() {
        let mut put = |k: &str, d: J| {
            if !o.contains_key(k) {
                o.insert(k.into(), d);
            }
        };
        put("vocab_size", J::from(262208u64));
        put("num_attention_heads", J::from(8u64));
        put("num_key_value_heads", J::from(4u64));
        put("head_dim", J::from(if plant("GEMMA_DEFAULTS") { 128u64 } else { 256u64 }));
        put("max_position_embeddings", J::from(131072u64));
        put("rms_norm_eps", J::from(1e-6));
        put("sliding_window", J::from(4096u64));
        put("query_pre_attn_scalar", J::from(256u64));
        if !has_theta {
            put("rope_theta", J::from(1_000_000.0));
        }
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rope {
    None,
    /// `rope.scaling.type = "linear"` + `rope.scaling.factor` (the engine divides every frequency by the factor)
    Linear(f64),
    /// `rope_freqs.weight` (converter: `LlamaModel.generate_extra_tensors`)
    Llama3 { factor: f64, low: f64, high: f64, old_ctx: f64 },
    /// Phi-3 `su` / `longrope`: the factor lists and the attention factor are in `Hp::phi`
    LongRope,
    /// Qwen2, Qwen3 and Ministral 3 (a71, `yarn_dir.rs`)
    Yarn(yarn_dir::Yarn),
}

/// Phi-3 / Phi-3.5 / Phi-4-mini (the converter's `Phi3MiniModel`).
struct PhiHp {
    window: Option<usize>,
    orig_ctx: Option<usize>,
    /// `rope.dimension_count`: `int(partial_rotary_factor * hidden) / heads` (all of the head when the key is absent)
    rot_dims: usize,
    longrope: Option<LongRope>,
}

struct LongRope {
    short: Vec<f32>,
    long: Vec<f32>,
    /// `sqrt(1 + ln(max_pos / orig) / ln(orig))` above 1x, else 1
    attn: f64,
}

struct Hp {
    arch: &'static str,
    layers: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    /// `head_dim` of the config when present (written as key/value length)
    head_dim_cfg: Option<usize>,
    ctx: usize,
    eps: f64,
    theta: f64,
    vocab: usize,
    tie: Option<bool>,
    rope: Rope,
    /// Gemma 3 only (D154): sliding window, every `pattern`-th layer is global, theta of the local layers
    gemma: Option<GemmaHp>,
    /// Phi-3 only
    phi: Option<PhiHp>,
    /// Qwen3-MoE only (a39): the experts of every layer
    moe: Option<moe::MoeHp>,
    /// Qwen3.5 only (a71): the linear attention of three layers in four
    q35: Option<qwen35_dir::Q35Hp>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GemmaHp {
    window: usize,
    pattern: usize,
    theta_local: f64,
    /// `query_pre_attn_scalar` when it differs from head_dim (Gemma 3 27B: 168 against 128); the attention scale is then
    /// `1/sqrt(scalar)`, written as `gemma3.attention.scale` (round a24). `None` = the default `1/sqrt(head_dim)`.
    scalar: Option<f64>,
}

impl Hp {
    fn head_dim(&self) -> usize {
        self.head_dim_cfg.unwrap_or(self.n_embd / self.n_head)
    }
}

/// A JSON number that is a non-negative whole number (`1e6` counts).
fn as_count(v: &J) -> Option<usize> {
    if let Some(u) = v.as_u64() {
        return usize::try_from(u).ok();
    }
    let f = v.as_f64()?;
    (f >= 0.0 && f.fract() == 0.0 && f < 1e15).then_some(f as usize)
}

/// `Ok(None)` when the key is absent or null; an error when it is present with another kind of value.
fn opt_count(cfg: &J, key: &str) -> Result<Option<usize>, String> {
    match cfg.get(key) {
        None | Some(J::Null) => Ok(None),
        Some(v) => as_count(v).map(Some).ok_or_else(|| bad_cfg(&format!("{key} must be a whole number"))),
    }
}

fn req_count(cfg: &J, key: &str) -> Result<usize, String> {
    opt_count(cfg, key)?.ok_or_else(|| bad_cfg(&format!("{key} is missing")))
}

fn opt_float(cfg: &J, key: &str) -> Result<Option<f64>, String> {
    match cfg.get(key) {
        None | Some(J::Null) => Ok(None),
        Some(v) => v.as_f64().filter(|f| f.is_finite()).map(Some).ok_or_else(|| bad_cfg(&format!("{key} must be a number"))),
    }
}

/// The object that carries the RoPE parameters: transformers 5 `rope_parameters`, else `rope_scaling`; the
/// `full_attention` entry when the layout nests them by attention kind.
fn rope_object(cfg: &J) -> Option<&J> {
    let o = ["rope_parameters", "rope_scaling"].iter().filter_map(|k| cfg.get(*k)).find(|v| v.is_object())?;
    Some(o.get("full_attention").filter(|v| v.is_object()).unwrap_or(o))
}

fn parse_rope(cfg: &J, arch: &str) -> Result<(f64, Rope), String> {
    let obj = rope_object(cfg);
    let theta = match obj.map(|o| opt_float(o, "rope_theta")).transpose()?.flatten() {
        Some(t) => t,
        None => opt_float(cfg, "rope_theta")?.unwrap_or(10000.0),
    };
    if theta <= 0.0 {
        return Err(bad_cfg("rope_theta must be positive"));
    }
    let Some(o) = obj else { return Ok((theta, Rope::None)) };
    let kind = match (o.get("rope_type"), o.get("type")) {
        (Some(J::String(s)), _) | (None | Some(J::Null), Some(J::String(s))) => Some(s.to_ascii_lowercase()),
        (None | Some(J::Null), None | Some(J::Null)) => None,
        _ => return Err(bad_rope("rope_type is not a string")),
    };
    let f = |k: &str, d: Option<f64>| -> Result<f64, String> { opt_float(o, k)?.or(d).ok_or_else(|| bad_rope(&format!("{k} is missing"))) };
    let rope = match kind.as_deref() {
        // a nested object that only carries the theta (transformers 5 layout)
        None => {
            if o.get("factor").is_some_and(|v| !v.is_null()) {
                return Err(bad_rope("a factor without a rope_type"));
            }
            Rope::None
        }
        Some("default") => Rope::None,
        Some("linear") => {
            let factor = f("factor", None)?;
            if factor <= 0.0 {
                return Err(bad_rope("linear factor must be positive"));
            }
            Rope::Linear(factor)
        }
        Some("su" | "longrope") if arch == "phi3" => Rope::LongRope,
        Some("yarn") if yarn_dir::reads(arch) => Rope::Yarn(yarn_dir::parse(o, arch)?),
        Some("llama3") if arch == "llama" => {
            let (factor, low, high, old_ctx) = (f("factor", Some(8.0))?, f("low_freq_factor", Some(1.0))?, f("high_freq_factor", Some(4.0))?, f("original_max_position_embeddings", Some(8192.0))?);
            if factor <= 0.0 || low <= 0.0 || high <= low || old_ctx <= 0.0 {
                return Err(bad_rope("llama3 parameters out of range"));
            }
            Rope::Llama3 { factor, low, high, old_ctx }
        }
        Some(other) => return Err(bad_rope(other)),
    };
    Ok((theta, rope))
}

fn parse_hp(cfg: &J) -> Result<Hp, String> {
    if !cfg.is_object() {
        return Err(bad_cfg("config.json is not an object"));
    }
    let view = text_view(cfg);
    let arch = gguf_arch_of_config(&view)?;
    let defaulted;
    let cfg = if arch == "gemma3" {
        defaulted = with_gemma_defaults(&view);
        &defaulted
    } else {
        &*view
    };
    let layers = req_count(cfg, "num_hidden_layers")?;
    let n_embd = req_count(cfg, "hidden_size")?;
    // a Qwen3-MoE config may leave out the dense width (`intermediate_size`): every layer is a mixture of experts then
    let n_ff = match (arch, opt_count(cfg, "intermediate_size")?) {
        ("qwen3moe", None) => req_count(cfg, "moe_intermediate_size")?,
        _ => req_count(cfg, "intermediate_size")?,
    };
    let n_head = req_count(cfg, "num_attention_heads")?;
    let n_kv = opt_count(cfg, "num_key_value_heads")?.unwrap_or(n_head);
    let head_dim_cfg = opt_count(cfg, "head_dim")?;
    let vocab = req_count(cfg, "vocab_size")?;
    let ctx = opt_count(cfg, "max_position_embeddings")?.unwrap_or(4096);
    let eps = opt_float(cfg, "rms_norm_eps")?.unwrap_or(1e-6);
    let (theta, rope) = parse_rope(cfg, arch)?;
    let gemma = if arch == "gemma3" { Some(parse_gemma(cfg, head_dim_cfg, rope, layers)?) } else { None };
    let tie = cfg.get("tie_word_embeddings").and_then(J::as_bool);
    const MAX: usize = 1 << 24;
    if layers == 0 || layers > 1024 || n_embd == 0 || n_ff == 0 || n_head == 0 || n_kv == 0 || vocab == 0 || [n_embd, n_ff, n_head, n_kv, vocab, ctx].iter().any(|v| *v > MAX) {
        return Err(bad_cfg("a size is zero or out of range"));
    }
    if n_head % n_kv != 0 {
        return Err(bad_cfg("num_attention_heads is not a multiple of num_key_value_heads"));
    }
    let hd = match head_dim_cfg {
        Some(h) => h,
        None if n_embd % n_head == 0 => n_embd / n_head,
        None => return Err(bad_cfg("hidden_size is not a multiple of num_attention_heads")),
    };
    if hd == 0 || hd % 2 != 0 || hd > MAX {
        return Err(bad_cfg("head_dim must be even and positive"));
    }
    if n_head.checked_mul(hd).is_none_or(|q| q > MAX) {
        return Err(bad_cfg("attention width out of range"));
    }
    let phi = if arch == "phi3" { Some(parse_phi(cfg, n_embd, n_head, ctx, rope)?) } else { None };
    let moe = if arch == "qwen3moe" { Some(moe::parse_moe(cfg, layers)?) } else { None };
    if arch == "smollm3" {
        check_smollm3(cfg, layers, rope)?;
    }
    let q35 = if arch == "qwen35" { Some(qwen35_dir::parse(cfg, layers, hd, rope)?) } else { None };
    if arch == "mistral3" {
        yarn_dir::check_ministral(cfg, rope)?;
    }
    Ok(Hp { arch, layers, n_embd, n_ff, n_head, n_kv, head_dim_cfg, ctx, eps, theta, vocab, tie, rope, gemma, phi, moe, q35 })
}

/// What the own engine's SmolLM3 path implements: the Llama graph where every 4th layer has no RoPE (`model.rs`, `nope`; llama.cpp fixes the same
/// step, `n_no_rope_layer_step = 4`), every layer with full attention, no biases, no RoPE scaling. The config states the layers twice:
/// `no_rope_layers` (one number per layer, 0 = no RoPE; it wins when present) and `no_rope_layer_interval` (4 when absent).
fn check_smollm3(cfg: &J, layers: usize, rope: Rope) -> Result<(), String> {
    const STEP: usize = 4;
    if !matches!(cfg.get("hidden_act").and_then(J::as_str), Some("silu") | None) {
        return Err(bad_cfg("hidden_act must be silu for smollm3"));
    }
    for k in ["attention_bias", "mlp_bias", "use_sliding_window"] {
        if cfg.get(k).and_then(J::as_bool) == Some(true) {
            return Err(bad_cfg(&format!("{k} is not supported for smollm3")));
        }
    }
    if rope != Rope::None && !plant71(8) {
        return Err(bad_rope("smollm3 is supported without RoPE scaling only"));
    }
    if let Some(v) = cfg.get("no_rope_layers").filter(|v| !v.is_null()) {
        let a = v.as_array().filter(|a| a.len() == layers).ok_or_else(|| bad_cfg("no_rope_layers does not list every layer"))?;
        let ok = a.iter().enumerate().all(|(i, x)| as_count(x) == Some(usize::from((i + 1) % STEP != 0)));
        if !ok && !plant71(2) {
            return Err(bad_cfg("no_rope_layers must switch the RoPE off in every 4th layer and nowhere else"));
        }
    } else if opt_count(cfg, "no_rope_layer_interval")?.unwrap_or(STEP) != STEP {
        return Err(bad_cfg("no_rope_layer_interval must be 4"));
    }
    if let Some(v) = cfg.get("layer_types").filter(|v| !v.is_null()) {
        let ok = v.as_array().is_some_and(|a| a.len() == layers && a.iter().all(|t| t.as_str() == Some("full_attention")));
        if !ok && !plant71(3) {
            return Err(bad_cfg("layer_types must be full_attention for every layer of smollm3"));
        }
    }
    Ok(())
}

/// What the own engine's Phi-3 path implements (the fused `qkv_proj` and `gate_up_proj` are kept fused, as llama.cpp's GGUF
/// keeps them): SiLU, no attention bias, a sliding window, partial rotary dimensions, and the `longrope` / `su` factor lists
/// with the attention factor of the converter (`Phi3MiniModel.generate_extra_tensors`).
fn parse_phi(cfg: &J, n_embd: usize, n_head: usize, ctx: usize, rope: Rope) -> Result<PhiHp, String> {
    if !matches!(cfg.get("hidden_act").and_then(J::as_str), Some("silu") | None) {
        return Err(bad_cfg("hidden_act must be silu for phi3"));
    }
    if cfg.get("attention_bias").and_then(J::as_bool) == Some(true) {
        return Err(bad_cfg("attention_bias is not supported for phi3"));
    }
    let window = opt_count(cfg, "sliding_window")?.filter(|w| *w > 0);
    let partial = opt_float(cfg, "partial_rotary_factor")?.unwrap_or(1.0);
    if partial <= 0.0 || partial > 1.0 {
        return Err(bad_cfg("partial_rotary_factor must be in (0, 1]"));
    }
    // the converter: rope_dims = int(partial_rotary_factor * n_embd) // n_head
    let rot_dims = (partial * n_embd as f64) as usize / n_head;
    if rot_dims == 0 || rot_dims % 2 != 0 || rot_dims > n_embd / n_head {
        return Err(bad_cfg("the rotary dimension count of phi3 is not valid"));
    }
    let obj = rope_object(cfg);
    let orig_ctx = match opt_count(cfg, "original_max_position_embeddings")? {
        Some(o) => Some(o),
        None => obj.map(|o| opt_count(o, "original_max_position_embeddings")).transpose()?.flatten(),
    };
    let longrope = if rope == Rope::LongRope {
        let o = obj.ok_or_else(|| bad_rope("longrope without its parameters"))?;
        let orig = orig_ctx.filter(|o| *o > 1).ok_or_else(|| bad_rope("longrope needs original_max_position_embeddings"))?;
        if cfg.get("max_position_embeddings").is_none_or(J::is_null) {
            return Err(bad_rope("longrope needs max_position_embeddings"));
        }
        let list = |k: &str| -> Result<Vec<f32>, String> {
            let a = o.get(k).and_then(J::as_array).ok_or_else(|| bad_rope(&format!("{k} is missing")))?;
            if a.len() != rot_dims / 2 {
                return Err(bad_rope(&format!("{k} has {} values; expected {}", a.len(), rot_dims / 2)));
            }
            a.iter().map(|v| v.as_f64().filter(|f| f.is_finite() && *f > 0.0).map(|f| f as f32).ok_or_else(|| bad_rope(&format!("{k} holds a value that is not a positive number")))).collect()
        };
        let (short, long) = (list("short_factor")?, list("long_factor")?);
        let scale = ctx as f64 / orig as f64;
        let attn = if scale > 1.0 && !plant("LONGROPE_ATTN") { (1.0 + scale.ln() / (orig as f64).ln()).sqrt() } else { 1.0 };
        if let Some(a) = opt_float(o, "attention_factor")? {
            if (a - attn).abs() > 1e-6 {
                return Err(bad_rope("attention_factor differs from the one the converter computes"));
            }
        }
        Some(LongRope { short, long, attn })
    } else {
        None
    };
    Ok(PhiHp { window, orig_ctx, rot_dims: if plant("PHI_PARTIAL") { n_embd / n_head } else { rot_dims }, longrope })
}

/// What the own engine's Gemma 3 path implements, checked here so that anything else is refused instead of run wrongly:
/// GeGLU with the tanh GELU, no soft-capping, no RoPE scaling (the 4B and larger use linear scaling on the global layers),
/// attention scale `1/sqrt(query_pre_attn_scalar)` (the 27B differs from head_dim: the `gemma3.attention.scale` key carries it),
/// a sliding window with a local/global pattern.
fn parse_gemma(cfg: &J, head_dim: Option<usize>, rope: Rope, layers: usize) -> Result<GemmaHp, String> {
    let hd = head_dim.ok_or_else(|| bad_cfg("head_dim is missing"))?;
    if !matches!(cfg.get("hidden_activation").and_then(J::as_str), Some("gelu_pytorch_tanh") | None) {
        return Err(bad_cfg("hidden_activation must be gelu_pytorch_tanh"));
    }
    for k in ["attn_logit_softcapping", "final_logit_softcapping"] {
        if cfg.get(k).is_some_and(|v| !v.is_null()) {
            return Err(bad_cfg(&format!("{k} is not supported for gemma3")));
        }
    }
    // the 4B and larger scale the RoPE of the GLOBAL layers linearly (`rope_scaling {rope_type: linear, factor}`); the engine
    // applies `rope.scaling.*` to the global frequencies only and gives the local layers their own base
    if !matches!(rope, Rope::None | Rope::Linear(_)) {
        return Err(bad_rope("gemma3 supports only linear RoPE scaling"));
    }
    // Hugging Face's default is 256 when the key is absent
    let q = opt_float(cfg, "query_pre_attn_scalar")?.unwrap_or(256.0);
    if q <= 0.0 || q > 1e9 {
        return Err(bad_cfg("query_pre_attn_scalar must be positive"));
    }
    let scalar = (q != hd as f64).then_some(q);
    let window = req_count(cfg, "sliding_window")?;
    let pattern = opt_count(cfg, "sliding_window_pattern")?.unwrap_or(6);
    if window == 0 || pattern == 0 || window > 1 << 24 || pattern > 1024 {
        return Err(bad_cfg("sliding_window out of range"));
    }
    // transformers 5 nests it as `rope_parameters.sliding_attention.rope_theta`
    let nested_local = cfg.get("rope_parameters").and_then(|p| p.get("sliding_attention")).filter(|v| v.is_object()).map(|o| opt_float(o, "rope_theta")).transpose()?.flatten();
    let theta_local = opt_float(cfg, "rope_local_base_freq")?.or(nested_local).unwrap_or(10000.0);
    if theta_local <= 0.0 {
        return Err(bad_cfg("rope_local_base_freq must be positive"));
    }
    // `layer_types` (newer configs) must say what the pattern says: every `pattern`-th layer is global, the rest are local
    if let Some(types) = cfg.get("layer_types").filter(|v| !v.is_null()) {
        let a = types.as_array().filter(|a| a.len() == layers).ok_or_else(|| bad_cfg("layer_types does not list every layer"))?;
        let ok = a.iter().enumerate().all(|(i, t)| t.as_str() == Some(if i % pattern < pattern - 1 { "sliding_attention" } else { "full_attention" }));
        if !ok && !plant("GEMMA_LAYERTYPES") {
            return Err(bad_cfg("layer_types does not follow the local/global pattern of sliding_window_pattern"));
        }
    }
    Ok(GemmaHp { window, pattern, theta_local, scalar })
}

/// The global quantization of `config.json` (`quantization`, or the copy newer mlx-lm writes as `quantization_config`).
/// Foreign quantization methods are refused; only `affine` exists (`err_mlx_mode`).
fn quant_default(cfg: &J) -> Result<Option<mlx::QuantSpec>, String> {
    let Some(q) = ["quantization", "quantization_config"].iter().filter_map(|k| cfg.get(*k)).find(|v| v.is_object()) else {
        return Ok(None);
    };
    if let Some(m) = q.get("quant_method").and_then(J::as_str) {
        return Err(bad_cfg(&format!("quantization method {m} is not supported")));
    }
    if let Some(mode) = q.get("mode").and_then(J::as_str) {
        if mode != "affine" {
            return Err(coded("err_mlx_mode", &[mode], format!("MLX quantization mode '{mode}' is not supported (only affine)")));
        }
    }
    let bits = q.get("bits").and_then(as_count);
    let group = q.get("group_size").and_then(as_count);
    Ok(match (bits, group) {
        (Some(b), Some(g)) => Some(mlx::QuantSpec { bits: u32::try_from(b).map_err(|_| bad_cfg("quantization.bits"))?, group: g }),
        _ => None,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// the Q/K permutation and rope_freqs
// ---------------------------------------------------------------------------------------------------------------------

/// Row permutation of llama.cpp's converter (`LlamaModel.permute`, DESIGN 2.2): `perm[r_out] = r_in`, where
/// `new_row[h][i][j] = old_row[h][j][i]`. `heads` is `n_head` for Q and `n_head_kv` for K (llama.py: when the two differ the
/// kv count is used). Callers must check `len == rows`: an impossible shape (zero heads, rows not a multiple of two per
/// head) gives an EMPTY vector, so a caller that forgets the check fails loudly.
#[must_use]
pub fn permute_rows(rows: usize, n_head: usize, n_head_kv_or_head: usize) -> Vec<u32> {
    let heads = if n_head_kv_or_head != 0 && n_head != n_head_kv_or_head { n_head_kv_or_head } else { n_head };
    if heads == 0 || rows == 0 || rows % heads != 0 || (rows / heads) % 2 != 0 || rows > u32::MAX as usize {
        return Vec::new();
    }
    let per_head = rows / heads;
    let half = per_head / 2;
    let mut perm = vec![0u32; rows];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let (new, old) = (h * per_head + i * 2 + j, h * per_head + j * half + i);
                if fault(1) {
                    perm[old] = new as u32; // the planted bug: i and j swapped = the inverse permutation
                } else {
                    perm[new] = old as u32;
                }
            }
        }
    }
    perm
}

/// `rope_freqs.weight` of a Llama 3.x model (converter `generate_extra_tensors`), `dim / 2` values. The converter computes in
/// torch float32 and writes `x / tensor` as `reciprocal(tensor) * x`; the same operations in the same order are used here.
#[must_use]
pub fn llama3_rope_freqs(theta: f64, dim: usize, factor: f64, low: f64, high: f64, old_ctx: f64) -> Vec<f32> {
    let (factor32, low32, high32, old32) = (factor as f32, low as f32, high as f32, old_ctx as f32);
    let low_wavelen = (old_ctx / low) as f32;
    let high_wavelen = (old_ctx / high) as f32;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let span = (high - low) as f32;
    (0..dim / 2)
        .map(|i| {
            let freq = 1.0f32 / (theta as f32).powf((2 * i) as f32 / dim as f32);
            let wavelen = (1.0f32 / freq) * two_pi;
            if wavelen < high_wavelen {
                1.0
            } else if wavelen > low_wavelen {
                factor32
            } else {
                // fault 5: the ramp is anchored at the wrong end
                let anchor = if fault(5) { high32 } else { low32 };
                let smooth = ((1.0f32 / wavelen) * old32 - anchor) / span;
                1.0f32 / ((1.0f32 - smooth) / factor32 + smooth)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// float conversion
// ---------------------------------------------------------------------------------------------------------------------

fn st_of(d: Dtype) -> Option<StDtype> {
    match d {
        Dtype::F32 => Some(StDtype::F32),
        Dtype::F16 => Some(StDtype::F16),
        Dtype::BF16 => Some(StDtype::BF16),
        _ => None,
    }
}

fn dtype_of(s: StDtype) -> Option<Dtype> {
    match s {
        StDtype::F32 => Some(Dtype::F32),
        StDtype::F16 => Some(Dtype::F16),
        StDtype::BF16 => Some(Dtype::BF16),
        _ => None,
    }
}

/// One element; `c` is exactly `sdt.size()` bytes (callers use `chunks_exact`).
fn rd(sdt: StDtype, c: &[u8]) -> f32 {
    match (sdt, c) {
        (StDtype::F32, [a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]),
        (StDtype::F16, [a, b]) => crate::native::quant::f16_to_f32(u16::from_le_bytes([*a, *b])),
        (StDtype::BF16, [a, b]) => f32::from_bits((u16::from_le_bytes([*a, *b]) as u32) << 16),
        _ => 0.0,
    }
}

/// Copies `rows x cols` floats from `src` (dtype `sdt`) into `out` (dtype `odt`), row `r` of the output taken from row
/// `perm[r]` of the input. Converting to F16 refuses values that do not fit (the converter would write an infinity).
fn fill_rows(src: &[u8], sdt: StDtype, rows: usize, cols: usize, perm: Option<&[u32]>, odt: Dtype, out: &mut [u8]) -> Result<(), String> {
    let (se, oe) = (sdt.size().ok_or_else(|| bad_cfg("unreadable dtype"))?, odt.block().1);
    let expect = |n: usize, e: usize| rows.checked_mul(cols).and_then(|c| c.checked_mul(e)) == Some(n);
    if !expect(src.len(), se) || !expect(out.len(), oe) {
        return Err(bad_cfg("tensor size does not match its shape"));
    }
    let same = st_of(odt) == Some(sdt);
    for r in 0..rows {
        let sr = match perm {
            Some(p) => *p.get(r).ok_or_else(|| bad_cfg("permutation is too short"))? as usize,
            None => r,
        };
        if sr >= rows {
            return Err(bad_cfg("permutation index out of range"));
        }
        let s = &src[sr * cols * se..(sr + 1) * cols * se];
        let o = &mut out[r * cols * oe..(r + 1) * cols * oe];
        if same {
            o.copy_from_slice(s);
            continue;
        }
        for (sc, oc) in s.chunks_exact(se).zip(o.chunks_exact_mut(oe)) {
            let v = rd(sdt, sc);
            match odt {
                Dtype::F32 => oc.copy_from_slice(&v.to_le_bytes()),
                Dtype::F16 => {
                    if !v.is_finite() || v.abs() > 65504.0 {
                        return Err(coded("err_hf_config", &["f16 range"], "a weight does not fit in F16"));
                    }
                    oc.copy_from_slice(&crate::native::f16::f32_to_f16(v).to_le_bytes());
                }
                Dtype::BF16 => {
                    if !v.is_finite() {
                        return Err(coded("err_hf_config", &["bf16 range"], "a weight is not finite"));
                    }
                    let b = v.to_bits();
                    oc.copy_from_slice(&((b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes());
                }
                _ => return Err(bad_cfg("unsupported float target dtype")),
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// the plan: every tensor validated (names, shapes, dtypes) before a single weight byte is read
// ---------------------------------------------------------------------------------------------------------------------

enum Kind {
    /// 2-D or 1-D float tensor copied (and converted) row by row; `perm` reorders rows
    Float { t: StTensor, rows: usize, cols: usize, perm: Option<Vec<u32>> },
    /// MLX affine triple: 2/3/4-bit repacked into Q4_1 and 5-bit into Q5_1 (exact), 6/8-bit requantized into Q8_0 (`mlx::target_dtype`)
    Quant { w: StTensor, s: StTensor, b: StTensor, rows: usize, cols: usize, bits: u32, group: usize, perm: Option<Vec<u32>> },
    /// computed here (`rope_freqs.weight`)
    Gen(Vec<f32>),
    /// MLX affine triple written as F32 (the router of a mixture-of-experts layer: the engine reads it as a float vector)
    Deq { w: StTensor, s: StTensor, b: StTensor, rows: usize, cols: usize, bits: u32, group: usize },
    /// a `Float` or `Quant` matrix whose equal column blocks are taken in `order` (`order[new] = old`; `qwen35_dir.rs`, a71)
    Cols { inner: Box<Kind>, order: Vec<u32> },
}

struct Item {
    name: String,
    /// GGUF order: `dims[0]` = columns
    dims: Vec<usize>,
    dtype: Dtype,
    kind: Kind,
}

impl Item {
    fn bytes(&self) -> Result<usize, String> {
        let (be, bb) = self.dtype.block();
        let mut n = self.dims.first().copied().unwrap_or(0) / be * bb;
        for d in self.dims.iter().skip(1) {
            n = n.checked_mul(*d).ok_or_else(|| bad_cfg("tensor too large"))?;
        }
        Ok(n)
    }
}

struct Planner<'a> {
    st: &'a StDir,
    qdef: Option<mlx::QuantSpec>,
    float_as: Option<Dtype>,
    items: Vec<Item>,
}

impl Planner<'_> {
    fn tensor(&self, name: &str) -> Result<&StTensor, String> {
        self.st.get(name).ok_or_else(|| missing(name))
    }

    fn float_out(&self, src: StDtype, two_d: bool) -> Result<Dtype, String> {
        let native = dtype_of(src).ok_or_else(|| coded("err_st_dtype", &[&format!("{src:?}")], format!("tensor dtype {src:?} is not supported for weights")))?;
        if !two_d {
            return Ok(Dtype::F32);
        }
        match self.float_as {
            None => Ok(native),
            Some(d @ (Dtype::F32 | Dtype::F16 | Dtype::BF16)) => Ok(d),
            Some(_) => Err(bad_cfg("float_as must be F32, F16 or BF16")),
        }
    }

    /// A linear module `prefix` (`<prefix>.weight`, with `.scales`/`.biases` when MLX-quantized): `rows x cols` as `gname`.
    fn linear(&mut self, prefix: &str, gname: &str, rows: usize, cols: usize, perm: Option<&[u32]>) -> Result<(), String> {
        let wname = format!("{prefix}.weight");
        let w = self.tensor(&wname)?.clone();
        if let Some(s) = self.st.get(&format!("{prefix}.scales")) {
            let b = self.tensor(&format!("{prefix}.biases"))?;
            if w.dtype != StDtype::U32 {
                return Err(coded("err_st_dtype", &[&wname], format!("{wname} is quantized but is not U32")));
            }
            if !matches!(s.dtype, StDtype::F16 | StDtype::BF16) || s.dtype != b.dtype {
                return Err(coded("err_mlx_mode", &[prefix], format!("{prefix}: scales and biases must be f16 or bf16 (affine mode)")));
            }
            if w.shape.len() != 2 || s.shape.len() != 2 || b.shape != s.shape || w.shape[0] != rows || s.shape[0] != rows {
                return Err(bad_cfg(&format!("{prefix}: quantized shapes do not match [{rows}, {cols}]")));
            }
            // the shapes alone are ambiguous (4-bit g128, 8-bit g64 and 2-bit g32 share them): `cols` is known here, so bits and
            // group follow from it exactly and the config default is only a cross-check (it never decides)
            let _ = self.qdef;
            let spec = mlx::spec_with_cols(&w.shape, &s.shape, cols)?;
            if spec.group == 0 || s.shape[1].checked_mul(spec.group) != Some(cols) || w.shape[1].checked_mul(32) != cols.checked_mul(spec.bits as usize) {
                return Err(bad_cfg(&format!("{prefix}: quantization does not match the {cols} input columns")));
            }
            self.items.push(Item {
                name: gname.to_string(),
                dims: vec![cols, rows],
                dtype: mlx::target_dtype(spec.bits)?,
                kind: Kind::Quant { w, s: s.clone(), b: b.clone(), rows, cols, bits: spec.bits, group: spec.group, perm: perm.map(<[u32]>::to_vec) },
            });
            return Ok(());
        }
        if w.shape != [rows, cols] {
            return Err(bad_cfg(&format!("{wname}: shape {:?}, expected [{rows}, {cols}]", w.shape)));
        }
        let dtype = self.float_out(w.dtype, true)?;
        self.items.push(Item { name: gname.to_string(), dims: vec![cols, rows], dtype, kind: Kind::Float { t: w, rows, cols, perm: perm.map(<[u32]>::to_vec) } });
        Ok(())
    }

    /// A Gemma norm weight: the converter stores `w + 1` (the model computes `x * (1 + w)`), computed in the dtype of the file
    /// (bf16 arithmetic rounds to bf16, as torch does) and written as F32.
    fn norm_plus_one(&mut self, hf: &str, gname: &str, len: usize) -> Result<(), String> {
        let t = self.tensor(hf)?.clone();
        if t.shape != [len] {
            return Err(bad_cfg(&format!("{hf}: shape {:?}, expected [{len}]", t.shape)));
        }
        self.float_out(t.dtype, false)?;
        let bytes = self.st.bytes(&t);
        let se = t.dtype.size().ok_or_else(|| bad_cfg("unreadable dtype"))?;
        if bytes.len() != len * se {
            return Err(bad_cfg("tensor size does not match its shape"));
        }
        let v: Vec<f32> = bytes
            .chunks_exact(se)
            .map(|c| {
                let x = rd(t.dtype, c) + if fault(11) { 0.0 } else { 1.0 };
                match t.dtype {
                    StDtype::BF16 => f32::from_bits(((x.to_bits().wrapping_add(0x7FFF + ((x.to_bits() >> 16) & 1))) >> 16) << 16),
                    StDtype::F16 => crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(x)),
                    _ => x,
                }
            })
            .collect();
        if v.iter().any(|x| !x.is_finite()) {
            return Err(bad_cfg(&format!("{hf} holds a value that is not finite")));
        }
        self.items.push(Item { name: gname.to_string(), dims: vec![len], dtype: Dtype::F32, kind: Kind::Gen(v) });
        Ok(())
    }

    /// A 1-D tensor (norm weight or bias), stored as F32; `perm` reorders its elements (Llama Q/K biases).
    fn vector(&mut self, hf: &str, gname: &str, len: usize, perm: Option<&[u32]>) -> Result<(), String> {
        let t = self.tensor(hf)?.clone();
        if t.shape != [len] {
            return Err(bad_cfg(&format!("{hf}: shape {:?}, expected [{len}]", t.shape)));
        }
        self.float_out(t.dtype, false)?;
        self.items.push(Item { name: gname.to_string(), dims: vec![len], dtype: Dtype::F32, kind: Kind::Float { t, rows: len, cols: 1, perm: perm.map(<[u32]>::to_vec) } });
        Ok(())
    }
}

fn plan(hp: &Hp, st: &StDir, qdef: Option<mlx::QuantSpec>, float_as: Option<Dtype>) -> Result<Vec<Item>, String> {
    let mut p = Planner { st, qdef, float_as, items: Vec::new() };
    if let Some(q) = &hp.q35 {
        qwen35_dir::plan(&mut p, hp, q)?;
        return Ok(p.items);
    }
    let (e, hd) = (hp.n_embd, hp.head_dim());
    let (q_rows, kv_rows) = (hp.n_head * hd, hp.n_kv * hd);
    // SmolLM3: its converter class is the Llama one (`SmolLM3Model(LlamaModel)`, conversion/llama.py at b13683), so the rows are permuted too.
    // Ministral 3 is converted by a subclass of llama.cpp's LlamaModel: the same row order
    let (perm_q, perm_k) = if hp.arch == "llama" || (hp.arch == "smollm3" && !plant71(1)) || (hp.arch == "mistral3" && !qwen35_dir::plant(10)) {
        let (pq, pk) = (permute_rows(q_rows, hp.n_head, hp.n_head), permute_rows(kv_rows, hp.n_head, hp.n_kv));
        if pq.len() != q_rows || pk.len() != kv_rows {
            return Err(bad_cfg("head_dim cannot be permuted for RoPE"));
        }
        (Some(pq), Some(pk))
    } else {
        (None, None)
    };

    // where the language model lives: `model` (text-only), or `language_model.model` / `model.language_model` in the Gemma 3
    // 4B and larger (the folder also holds a vision tower and a projector, which are never read)
    let root = if (hp.arch == "gemma3" && !plant("GEMMA_PREFIX")) || hp.arch == "mistral3" {
        ["model", "language_model.model", "model.language_model"].into_iter().find(|r| st.get(&format!("{r}.embed_tokens.weight")).is_some()).unwrap_or("model")
    } else {
        "model"
    };
    let head = ["lm_head", "language_model.lm_head"].into_iter().find(|h| st.get(&format!("{h}.weight")).is_some());
    p.linear(&format!("{root}.embed_tokens"), "token_embd.weight", hp.vocab, e, None)?;
    // tied head: no `output.weight` (the engine falls back to `token_embd.weight`, model.rs). A missing flag means "by presence".
    let tied = hp.tie.unwrap_or(head.is_none());
    if tied {
        if fault(3) {
            p.linear(&format!("{root}.embed_tokens"), "output.weight", hp.vocab, e, None)?; // the planted bug: written although tied
        }
    } else if !fault(2) {
        p.linear(head.unwrap_or("lm_head"), "output.weight", hp.vocab, e, None)?;
    }
    if hp.arch == "gemma3" {
        p.norm_plus_one(&format!("{root}.norm.weight"), "output_norm.weight", e)?;
    } else {
        p.vector(&format!("{root}.norm.weight"), "output_norm.weight", e, None)?;
    }

    for i in 0..hp.layers {
        let l = |s: &str| format!("{root}.layers.{i}.{s}");
        let g = |s: &str| format!("blk.{i}.{s}");
        if hp.arch == "gemma3" {
            // four norms per layer; the names of the converter (`Gemma3Model`): pre-attention, post-attention, pre-MLP, post-MLP
            p.norm_plus_one(&l("input_layernorm.weight"), &g("attn_norm.weight"), e)?;
            p.norm_plus_one(&l("post_attention_layernorm.weight"), &g("post_attention_norm.weight"), e)?;
            p.norm_plus_one(&l("pre_feedforward_layernorm.weight"), &g("ffn_norm.weight"), e)?;
            p.norm_plus_one(&l("post_feedforward_layernorm.weight"), &g("post_ffw_norm.weight"), e)?;
        } else {
            p.vector(&l("input_layernorm.weight"), &g("attn_norm.weight"), e, None)?;
            p.vector(&l("post_attention_layernorm.weight"), &g("ffn_norm.weight"), e, None)?;
        }
        if hp.arch == "phi3" {
            // Phi-3 keeps Q, K and V fused (`qkv_proj`, rows [Q | K | V]) and gate and up fused (`gate_up_proj`, rows [gate | up]),
            // exactly as llama.cpp's GGUF does (`attn_qkv`, and `ffn_up` with 2 * n_ff rows); the engine slices them (model.rs).
            // No Q/K permutation: Phi-3 uses the NeoX RoPE pairing the HF weights already have.
            let swap_kv: Vec<u32>;
            let qkv_perm = if plant("PHI_ROWS") {
                // the planted bug: the K and V blocks trade places
                swap_kv = (0..q_rows + 2 * kv_rows).map(|r| (if r < q_rows { r } else if r < q_rows + kv_rows { r + kv_rows } else { r - kv_rows }) as u32).collect();
                Some(swap_kv.as_slice())
            } else {
                None
            };
            p.linear(&l("self_attn.qkv_proj"), &g("attn_qkv.weight"), q_rows + 2 * kv_rows, e, qkv_perm)?;
            p.linear(&l("self_attn.o_proj"), &g("attn_output.weight"), e, q_rows, None)?;
            p.linear(&l("mlp.gate_up_proj"), &g("ffn_up.weight"), 2 * hp.n_ff, e, None)?;
            p.linear(&l("mlp.down_proj"), &g("ffn_down.weight"), e, hp.n_ff, None)?;
        } else {
            p.linear(&l("self_attn.q_proj"), &g("attn_q.weight"), q_rows, e, perm_q.as_deref())?;
            p.linear(&l("self_attn.k_proj"), &g("attn_k.weight"), kv_rows, e, perm_k.as_deref())?;
            p.linear(&l("self_attn.v_proj"), &g("attn_v.weight"), kv_rows, e, None)?;
            p.linear(&l("self_attn.o_proj"), &g("attn_output.weight"), e, q_rows, None)?;
            if let Some(m) = &hp.moe {
                // Qwen3-MoE: the router and the three stacked expert tensors of the layer (`moe.rs`)
                moe::plan_layer(&mut p, &l("mlp"), i, e, m)?;
            } else {
                p.linear(&l("mlp.gate_proj"), &g("ffn_gate.weight"), hp.n_ff, e, None)?;
                p.linear(&l("mlp.up_proj"), &g("ffn_up.weight"), hp.n_ff, e, None)?;
                p.linear(&l("mlp.down_proj"), &g("ffn_down.weight"), e, hp.n_ff, None)?;
            }
        }
        // q/k/v biases (Qwen2) are optional; the engine has no bias for the output projection or the MLP
        for (hf, gn, rows, perm) in [("q_proj", "attn_q.bias", q_rows, perm_q.as_deref()), ("k_proj", "attn_k.bias", kv_rows, perm_k.as_deref()), ("v_proj", "attn_v.bias", kv_rows, None)] {
            let name = l(&format!("self_attn.{hf}.bias"));
            if st.get(&name).is_some() {
                // fault 6: the bias is not permuted together with its rows
                p.vector(&name, &g(gn), rows, if fault(6) { None } else { perm })?;
            }
        }
        for unsupported in ["self_attn.o_proj.bias", "self_attn.qkv_proj.bias", "mlp.gate_proj.bias", "mlp.up_proj.bias", "mlp.gate_up_proj.bias", "mlp.down_proj.bias"] {
            if st.get(&l(unsupported)).is_some() {
                return Err(bad_cfg(&format!("{} exists: biases on the output projection or the MLP are not supported", l(unsupported))));
            }
        }
        if hp.arch == "qwen3" || (hp.arch == "qwen3moe" && !moe::a39_moe_plant(7)) {
            p.vector(&l("self_attn.q_norm.weight"), &g("attn_q_norm.weight"), hd, None)?;
            p.vector(&l("self_attn.k_norm.weight"), &g("attn_k_norm.weight"), hd, None)?;
        } else if hp.arch == "gemma3" {
            p.norm_plus_one(&l("self_attn.q_norm.weight"), &g("attn_q_norm.weight"), hd)?;
            p.norm_plus_one(&l("self_attn.k_norm.weight"), &g("attn_k_norm.weight"), hd)?;
        }
    }
    if let Rope::Llama3 { factor, low, high, old_ctx } = hp.rope {
        let v = llama3_rope_freqs(hp.theta, hd, factor, low, high, old_ctx);
        p.items.push(Item { name: "rope_freqs.weight".into(), dims: vec![v.len()], dtype: Dtype::F32, kind: Kind::Gen(v) });
    }
    // Phi-3 longrope: the two factor tensors the converter writes (`rope_factors_long.weight`, `rope_factors_short.weight`, F32)
    if let Some(lr) = hp.phi.as_ref().and_then(|ph| ph.longrope.as_ref()) {
        let (long, short) = if plant("LONGROPE_SWAP") { (lr.short.clone(), lr.long.clone()) } else { (lr.long.clone(), lr.short.clone()) };
        for (name, v) in [("rope_factors_long.weight", long), ("rope_factors_short.weight", short)] {
            p.items.push(Item { name: name.into(), dims: vec![v.len()], dtype: Dtype::F32, kind: Kind::Gen(v) });
        }
    }
    Ok(p.items)
}

// ---------------------------------------------------------------------------------------------------------------------
// the build
// ---------------------------------------------------------------------------------------------------------------------

fn read_config(dir: &Path) -> Result<J, String> {
    let p = dir.join("config.json");
    let incomplete = |why: &str| coded("err_mlx_incomplete", &[&dir.display().to_string()], format!("the model folder has no readable config.json ({why})"));
    let len = std::fs::metadata(&p).map_err(|e| incomplete(&e.to_string()))?.len();
    if len > 16 << 20 {
        return Err(bad_cfg("config.json is larger than 16 MB"));
    }
    let bytes = std::fs::read(&p).map_err(|e| incomplete(&e.to_string()))?;
    serde_json::from_slice(super::folder::strip_bom(&bytes)).map_err(|e| bad_cfg(&format!("config.json is not valid JSON: {e}")))
}

fn f32_value(v: f64) -> Value {
    // a converted GGUF stores float32: round the same way so both sides read identical values
    Value::F(v as f32 as f64)
}

/// The metadata of a converted GGUF for `hp` (no `tokenizer.*`, no `vocab_size`: nothing reads them from here).
fn set_meta(b: &mut GgufBuilder, hp: &Hp) {
    let a = hp.arch;
    let k = |s: &str| format!("{a}.{s}");
    let u = |v: usize| Value::U(v as u64);
    b.set("general.architecture", Value::S(a.to_string()));
    b.set(&k("block_count"), u(hp.layers));
    b.set(&k("context_length"), u(hp.ctx));
    b.set(&k("embedding_length"), u(hp.n_embd));
    b.set(&k("feed_forward_length"), u(hp.n_ff));
    b.set(&k("attention.head_count"), u(hp.n_head));
    b.set(&k("attention.head_count_kv"), u(hp.n_kv));
    b.set(&k("attention.layer_norm_rms_epsilon"), f32_value(hp.eps));
    b.set(&k("rope.freq_base"), f32_value(hp.theta));
    if let Some(h) = hp.head_dim_cfg {
        b.set(&k("attention.key_length"), u(h));
        b.set(&k("attention.value_length"), u(h));
    }
    if a == "llama" || (a == "smollm3" && !plant71(4)) || a == "mistral3" {
        b.set(&k("rope.dimension_count"), u(hp.head_dim()));
    }
    if let Some(q) = &hp.q35 {
        qwen35_dir::set_meta(b, hp, q);
    }
    if let Rope::Yarn(y) = &hp.rope {
        yarn_dir::set_meta(b, a, y);
    }
    if let Some(m) = &hp.moe {
        b.set(&k("expert_count"), u(m.n_expert));
        b.set(&k("expert_used_count"), u(if moe::a39_moe_plant(8) { m.n_expert } else { m.n_used }));
        b.set(&k("expert_feed_forward_length"), u(m.n_ff_exp));
    }
    if let Some(ph) = &hp.phi {
        b.set(&k("rope.dimension_count"), u(ph.rot_dims));
        if let Some(w) = ph.window {
            b.set(&k("attention.sliding_window"), u(w));
        }
        if let Some(o) = ph.orig_ctx {
            b.set(&k("rope.scaling.original_context_length"), u(o));
        }
        if let Some(lr) = &ph.longrope {
            b.set(&k("rope.scaling.attn_factor"), f32_value(lr.attn));
        }
    }
    if let Some(g) = hp.gemma {
        b.set(&k("attention.sliding_window"), u(g.window));
        b.set(&k("attention.sliding_window_pattern"), u(g.pattern));
        b.set(&k("rope.freq_base_swa"), f32_value(if plant("GEMMA_LOCAL_THETA") { hp.theta } else { g.theta_local }));
        // the 27B: the attention scale from `query_pre_attn_scalar`, computed in f32 like llama.cpp (`1.0f / sqrtf(x)`)
        if let (Some(q), false) = (g.scalar, plant24("SCALAR_DROPPED")) {
            let s = if plant24("SCALAR_WRONG") { 1.0 / q as f32 } else { 1.0f32 / (q as f32).sqrt() };
            b.set(&k("attention.scale"), f32_value(s as f64));
        }
    }
    if let (Rope::Linear(f), false) = (hp.rope, a == "gemma3" && plant("GEMMA_FACTOR")) {
        b.set(&k("rope.scaling.type"), Value::S("linear".into()));
        b.set(&k("rope.scaling.factor"), f32_value(f));
    }
}

/// Pads the token arrays to `vocab` entries (`[PAD<id>]`, type 5 UNUSED), as the converter does (`base.py` `get_vocab_base`).
/// More tokens than `vocab` is an error: a token id outside the embedding would index past it.
fn pad_vocab(tk: &mut [(String, Value)], vocab: usize) -> Result<(), String> {
    let n = match tk.iter().find(|(k, _)| k == "tokenizer.ggml.tokens").map(|(_, v)| v) {
        Some(Value::A(a)) => a.len(),
        Some(_) => return Err(bad_cfg("tokenizer.ggml.tokens is not an array")),
        None => return Ok(()),
    };
    if n > vocab {
        return Err(bad_cfg(&format!("the tokenizer has {n} tokens but vocab_size is {vocab}")));
    }
    if n == vocab || fault(4) {
        return Ok(());
    }
    for (k, v) in tk.iter_mut() {
        match (k.as_str(), v) {
            ("tokenizer.ggml.tokens", Value::A(a)) => a.extend((n..vocab).map(|i| Value::S(format!("[PAD{i}]")))),
            ("tokenizer.ggml.token_type", Value::A(a)) if a.len() == n => a.extend((n..vocab).map(|_| Value::I(5))),
            _ => {}
        }
    }
    Ok(())
}

/// Builds the virtual GGUF of a model folder (`config.json`, `*.safetensors`, tokenizer files).
pub fn build_virtual_gguf(dir: &Path, opts: &BuildOpts) -> Result<Gguf, String> {
    let cfg = read_config(dir)?;
    let hp = parse_hp(&cfg)?;
    let qdef = quant_default(&cfg)?;
    if opts.float_as.is_some_and(|d| st_of(d).is_none()) {
        return Err(bad_cfg("float_as must be F32, F16 or BF16"));
    }
    if opts.meta_only {
        let mut b = GgufBuilder::with_capacity(0);
        set_meta(&mut b, &hp);
        return Ok(b.finish());
    }

    let st = StDir::open(dir)?;
    let items = plan(&hp, &st, qdef, opts.float_as)?;
    let mut total = 0u64;
    for it in &items {
        total = total.saturating_add(it.bytes()? as u64 + 32);
    }
    if let Some(max) = opts.max_bytes {
        if total > max {
            return Err(coded("err_hf_config", &[&total.to_string(), &max.to_string()], format!("the model needs {total} bytes in memory, more than the {max} allowed")));
        }
    }

    let mut tk = match &opts.tokenizer_meta {
        Some(v) => v.clone(),
        None => super::tokwire::tokenizer_meta_or_json(dir, hp.arch, hp.vocab)?,
    };
    pad_vocab(&mut tk, hp.vocab)?;

    let cap = usize::try_from(total).map_err(|_| bad_cfg("model too large for this system"))?;
    let mut b = GgufBuilder::with_capacity(cap);
    set_meta(&mut b, &hp);
    for (k, v) in tk {
        b.set(&k, v);
    }
    for it in &items {
        match &it.kind {
            Kind::Float { t, rows, cols, perm } => {
                let src = st.bytes(t);
                b.add_tensor_with(&it.name, &it.dims, it.dtype, &mut |out| fill_rows(src, t.dtype, *rows, *cols, perm.as_deref(), it.dtype, out))?;
            }
            Kind::Quant { w, s, b: bias, rows, cols, bits, group, perm } => {
                let (wb, sb, bb) = (st.bytes(w), st.bytes(s), st.bytes(bias));
                b.add_tensor_with(&it.name, &it.dims, it.dtype, &mut |out| mlx::convert_tensor(*bits, wb, sb, s.dtype, bb, bias.dtype, *rows, *cols, *group, perm.as_deref(), out).map(|_| ()))?;
            }
            Kind::Gen(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                b.add_tensor(&it.name, &it.dims, Dtype::F32, &bytes)?;
            }
            Kind::Deq { w, s, b: bias, rows, cols, bits, group } => {
                let (wb, sb, bb) = (st.bytes(w), st.bytes(s), st.bytes(bias));
                b.add_tensor_with(&it.name, &it.dims, Dtype::F32, &mut |out| moe::dequant_f32(*bits, wb, sb, s.dtype, bb, bias.dtype, *rows, *cols, *group, out))?;
            }
            Kind::Cols { inner, order } => {
                b.add_tensor_with(&it.name, &it.dims, it.dtype, &mut |out| qwen35_dir::fill_cols(&st, inner, order, it.dtype, out))?;
            }
        }
    }
    Ok(b.finish())
}

// ---------------------------------------------------------------------------------------------------------------------
// inspection: "can the engine run this folder?", answered WITHOUT reading a weight (MLX import, local folder and HF address)
// ---------------------------------------------------------------------------------------------------------------------

/// What the checks of `config.json` alone established (the repository of a Hugging Face address is judged on this before any
/// large file is downloaded).
#[derive(Debug, Clone)]
pub struct ConfigFacts {
    pub arch: &'static str,
    pub layers: usize,
    pub ctx: usize,
    /// The bit width the config declares (`None` = float weights, or a config that does not say).
    pub bits: Option<u32>,
    /// The config has a `quantization` section (the weights are MLX-quantized).
    pub quantized: bool,
}

/// What a whole folder turned out to hold.
#[derive(Debug, Clone)]
pub struct Facts {
    pub arch: &'static str,
    pub layers: usize,
    pub ctx: usize,
    /// number of 2-D weight matrices per kind (4-bit, 8-bit, float); the 1-D vectors are not counted
    pub q4: usize,
    pub q8: usize,
    pub float: usize,
    /// bytes the engine holds in memory for this model (the virtual GGUF), and the bytes of the safetensors files
    pub engine_bytes: u64,
    pub shard_bytes: u64,
}

impl Facts {
    /// `"4bit"`, `"8bit"`, `"float"` or `"mixed"`.
    pub fn quant(&self) -> &'static str {
        match (self.q4 > 0, self.q8 > 0, self.float > 0) {
            (true, false, _) => "4bit",
            (false, true, _) => "8bit",
            (false, false, _) => "float",
            _ => "mixed",
        }
    }
}

fn contains_any(s: &str, words: &[&str]) -> bool {
    words.iter().any(|w| s.contains(w))
}

/// Vision, audio and mixture-of-experts models have their own coded refusals, so the user is told the REAL reason instead of
/// "architecture not supported". The check reads names and keys only.
fn refuse_unsupported_kind(cfg: &J) -> Result<(), String> {
    let ty = cfg.get("model_type").and_then(J::as_str).unwrap_or("");
    let arch = cfg.get("architectures").and_then(J::as_array).and_then(|a| a.first()).and_then(J::as_str).unwrap_or("");
    let name = if arch.is_empty() { if ty.is_empty() { "?" } else { ty } } else { arch };
    let (tl, al) = (ty.to_ascii_lowercase(), arch.to_ascii_lowercase());
    let present = |k: &str| cfg.get(k).is_some_and(|v| !v.is_null());
    if present("vision_config") || present("audio_config") || present("visual") || contains_any(&tl, &["_vl", "vision", "omni", "audio"]) || contains_any(&al, &["vl", "vision", "omni"]) {
        return Err(coded("err_mlx_vision", &[name], format!("{name} reads images or audio; Buriti runs only the text-only MLX models")));
    }
    // Qwen3-MoE (stacked experts, no shared expert) is the one mixture-of-experts type read since a39; its own checks are `moe::parse_moe`
    let qwen3_moe = tl == "qwen3_moe" && (arch.is_empty() || arch == "Qwen3MoeForCausalLM") && !moe::a39_moe_plant(11);
    let foreign_moe = ["num_local_experts", "n_routed_experts", "n_shared_experts", "shared_expert_intermediate_size"].iter().any(|k| present(k)) && !moe::a39_moe_plant(12);
    let other_moe = ["num_experts", "num_local_experts", "n_routed_experts", "moe_intermediate_size"].iter().any(|k| present(k)) || contains_any(&tl, &["moe"]) || contains_any(&al, &["moe"]);
    let refused = if qwen3_moe { foreign_moe } else { other_moe };
    if refused {
        return Err(coded("err_mlx_moe", &[name], format!("{name} is a mixture-of-experts model; MLX folders of that kind are not supported")));
    }
    Ok(())
}

/// Checks `config.json` alone: vision/MoE, the architecture and its hyper-parameters, RoPE scaling, the quantization `mode`,
/// and the declared bit width and group size (also in the per-layer overrides that newer mlx-lm writes). Coded errors.
pub fn check_config(cfg: &J) -> Result<ConfigFacts, String> {
    if !cfg.is_object() {
        return Err(bad_cfg("config.json is not an object"));
    }
    if !fault(16) {
        // the language model of a multimodal Gemma 3 is judged on its own `text_config` (the vision tower is not loaded)
        refuse_unsupported_kind(&text_view(cfg))?;
    }
    let hp = parse_hp(cfg)?;
    quant_default(cfg)?;
    let q = ["quantization", "quantization_config"].iter().filter_map(|k| cfg.get(*k)).find(|v| v.is_object());
    let mut bits = None;
    if let Some(q) = q.and_then(J::as_object) {
        let group_ok = |g: usize| matches!(g, 32 | 64 | 128);
        for (k, v) in q {
            // the top level (`bits`, `group_size`) and the per-layer overrides (`"model.layers.0.mlp": {"bits": 8, ...}`)
            let o = if k == "bits" || k == "group_size" { Some(q) } else { v.as_object() };
            let Some(o) = o else { continue };
            if let Some(b) = o.get("bits").and_then(as_count) {
                if !fault(17) {
                    mlx::check_bits(u32::try_from(b).unwrap_or(u32::MAX))?;
                }
                bits.get_or_insert(b as u32);
            }
            if let Some(g) = o.get("group_size").and_then(as_count) {
                if !group_ok(g) {
                    return Err(coded("err_mlx_group", &[], "MLX weight and scales shapes are inconsistent or the group size is not 32, 64 or 128"));
                }
            }
        }
    }
    Ok(ConfigFacts { arch: hp.arch, layers: hp.layers, ctx: hp.ctx, bits, quantized: q.is_some() })
}

/// The `err_mlx_no_tokenizer` of a folder (or repository) `what` without `tokenizer.json`.
pub fn no_tokenizer(what: &str) -> String {
    coded("err_mlx_no_tokenizer", &[what], format!("{what} has no tokenizer.json, which Buriti needs to read the text"))
}

/// Everything a load needs, validated up front without reading a weight: `config.json`, the tokenizer file (read and checked
/// like the loader does), every tensor name, shape and data type of every shard (headers only; the files are memory-mapped
/// and no weight byte is touched). Nothing in the folder is executed. Coded errors, never a panic.
pub fn inspect(dir: &Path) -> Result<Facts, String> {
    let cfg = read_config(dir)?;
    let facts = check_config(&cfg)?;
    if !dir.join("tokenizer.json").is_file() && !fault(18) {
        return Err(no_tokenizer(&dir.display().to_string()));
    }
    let hp = parse_hp(&cfg)?;
    let qdef = quant_default(&cfg)?;
    let st = StDir::open(dir)?;
    let items = plan(&hp, &st, qdef, None)?;
    let (mut q4, mut q8, mut float, mut engine_bytes) = (0usize, 0usize, 0usize, 0u64);
    for it in &items {
        engine_bytes = engine_bytes.saturating_add(it.bytes()? as u64 + 32);
        if it.dims.len() >= 2 {
            match it.dtype {
                Dtype::Q4_1 => q4 += 1,
                Dtype::Q8_0 => q8 += 1,
                _ => float += 1,
            }
        }
    }
    let mut tk = super::tokwire::tokenizer_meta_or_json(dir, hp.arch, hp.vocab)?;
    pad_vocab(&mut tk, hp.vocab)?;
    Ok(Facts { arch: facts.arch, layers: facts.layers, ctx: facts.ctx, q4, q8, float, engine_bytes, shard_bytes: st.total_bytes() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn code(e: &str) -> String {
        crate::errcode::code_of(e).unwrap_or_else(|| format!("(uncoded) {e}"))
    }

    #[test]
    fn permute_rows_matches_the_hand_derived_orders() {
        // 2 heads of 4 rows: inside a head new[i][j] = old[j][i] with i in 0..2, j in 0..2 -> rows 0,2,1,3
        assert_eq!(permute_rows(8, 2, 2), vec![0, 2, 1, 3, 4, 6, 5, 7]);
        // 1 head of 8 rows (half = 4): new = [old0, old4, old1, old5, old2, old6, old3, old7]
        assert_eq!(permute_rows(8, 1, 1), vec![0, 4, 1, 5, 2, 6, 3, 7]);
        // K with fewer heads: the kv count is used (2 heads of 8 rows here)
        let k = permute_rows(16, 4, 2);
        assert_eq!(&k[..8], &[0, 4, 1, 5, 2, 6, 3, 7]);
        assert_eq!(&k[8..], &[8, 12, 9, 13, 10, 14, 11, 15]);
        // a permutation: every row exactly once
        let mut s = permute_rows(64, 4, 4);
        s.sort_unstable();
        assert_eq!(s, (0..64).collect::<Vec<u32>>());
        // impossible shapes give an empty vector, never a panic
        assert!(permute_rows(7, 1, 1).is_empty());
        assert!(permute_rows(8, 0, 0).is_empty());
        assert!(permute_rows(0, 2, 2).is_empty());
        assert!(permute_rows(6, 3, 3).len() == 6, "3 heads of 2 rows is fine (half = 1)");
        assert!(permute_rows(9, 3, 3).is_empty(), "3 rows per head cannot be paired");
    }

    #[test]
    fn permutation_fault_is_visible_in_the_unit_test() {
        FAULT.with(|f| f.set(1));
        let p = permute_rows(8, 1, 1);
        FAULT.with(|f| f.set(0));
        assert_ne!(p, vec![0, 4, 1, 5, 2, 6, 3, 7], "the planted bug (inverse permutation) must change the result");
    }

    /// The converter formula, in f64, written separately from `llama3_rope_freqs`.
    fn llama3_ref(theta: f64, dim: usize, factor: f64, low: f64, high: f64, old: f64) -> Vec<f64> {
        (0..dim / 2)
            .map(|i| {
                let freq = 1.0 / theta.powf(2.0 * i as f64 / dim as f64);
                let wl = 2.0 * std::f64::consts::PI / freq;
                if wl < old / high {
                    1.0
                } else if wl > old / low {
                    factor
                } else {
                    let smooth = (old / wl - low) / (high - low);
                    1.0 / ((1.0 - smooth) / factor + smooth)
                }
            })
            .collect()
    }

    #[test]
    fn rope_freqs_follow_the_converter_formula_on_the_llama_3_2_numbers() {
        // Llama-3.2-1B-Instruct: theta 500000, head_dim 64, factor 32, low 1, high 4, original context 8192
        let v = llama3_rope_freqs(500000.0, 64, 32.0, 1.0, 4.0, 8192.0);
        let r = llama3_ref(500000.0, 64, 32.0, 1.0, 4.0, 8192.0);
        assert_eq!(v.len(), 32);
        let (mut ones, mut factors, mut smooth) = (0, 0, 0);
        for (i, (a, b)) in v.iter().zip(&r).enumerate() {
            assert!((*a as f64 - b).abs() <= 2e-5 * b.abs(), "i={i}: {a} vs {b}");
            if *b == 1.0 {
                assert_eq!(*a, 1.0);
                ones += 1;
            } else if *b == 32.0 {
                assert_eq!(*a, 32.0);
                factors += 1;
            } else {
                smooth += 1;
            }
        }
        // the three bands all occur with these numbers (high frequencies untouched, low ones scaled by 32, a smooth ramp)
        assert!(ones > 0 && factors > 0 && smooth > 0, "{ones} {factors} {smooth}");
        assert!(v.windows(2).all(|w| w[0] <= w[1]), "the factors never decrease with the index");
        // the converter defaults (factor 8, low 1, high 4, context 8192) on a Llama 3.1 head of 128
        let v31 = llama3_rope_freqs(500000.0, 128, 8.0, 1.0, 4.0, 8192.0);
        let r31 = llama3_ref(500000.0, 128, 8.0, 1.0, 4.0, 8192.0);
        assert!(v31.iter().zip(&r31).all(|(a, b)| (*a as f64 - b).abs() <= 2e-5 * b.abs()));
    }

    #[test]
    fn rope_freqs_smooth_band_fault_is_visible() {
        FAULT.with(|f| f.set(5));
        let v = llama3_rope_freqs(500000.0, 64, 32.0, 1.0, 4.0, 8192.0);
        FAULT.with(|f| f.set(0));
        let r = llama3_ref(500000.0, 64, 32.0, 1.0, 4.0, 8192.0);
        assert!(v.iter().zip(&r).any(|(a, b)| (*a as f64 - b).abs() > 1e-3 * b.abs()), "the planted bug must change the smooth band");
    }

    /// Optional: the real converted file on this machine carries `rope_freqs.weight`; ours must match it (read-only use).
    #[test]
    fn rope_freqs_equal_the_tensor_of_a_real_llama_3_2_gguf() {
        let p = std::path::Path::new(r"<models-dir>\Llama-3.2-1B-Instruct-Q4_K_M.gguf");
        let Ok(g) = Gguf::open(p) else {
            eprintln!("skipped: {} not present", p.display());
            return;
        };
        let Some(t) = g.tensors.get("rope_freqs.weight") else {
            eprintln!("skipped: no rope_freqs.weight in that file");
            return;
        };
        let Some(bytes) = g.mmap.get(t.offset..t.offset + 32 * 4) else {
            panic!("rope_freqs.weight lies outside the file")
        };
        let file: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let ours = llama3_rope_freqs(500000.0, 64, 32.0, 1.0, 4.0, 8192.0);
        let diff = ours.iter().zip(&file).map(|(a, b)| (a - b).abs() / b.abs()).fold(0f32, f32::max);
        eprintln!("rope_freqs vs the converted GGUF: max relative difference {diff:e}, bit-identical: {}", ours == file);
        assert!(diff < 1e-6, "{diff}");
    }

    #[test]
    fn arch_of_config_table() {
        let a = |v: J| gguf_arch_of_config(&v);
        assert_eq!(a(json!({"model_type":"qwen2"})), Ok("qwen2"));
        assert_eq!(a(json!({"model_type":"qwen2","architectures":["Qwen2ForCausalLM"]})), Ok("qwen2"));
        assert_eq!(a(json!({"architectures":["Qwen3ForCausalLM"]})), Ok("qwen3"));
        assert_eq!(a(json!({"model_type":"mistral","architectures":["MistralForCausalLM"]})), Ok("llama"));
        assert_eq!(a(json!({"model_type":"llama"})), Ok("llama"));
        assert_eq!(a(json!({"model_type":"qwen3_moe","architectures":["Qwen3MoeForCausalLM"]})), Ok("qwen3moe"));
        assert_eq!(a(json!({"model_type":"qwen3_moe"})), Ok("qwen3moe"));
        assert_eq!(a(json!({"model_type":"smollm3","architectures":["SmolLM3ForCausalLM"]})), Ok("smollm3"));
        for bad in [
            json!({"model_type":"smollm3","architectures":["LlamaForCausalLM"]}),
            json!({}),
            json!({"model_type":"gemma3"}),
            json!({"model_type":"qwen2_moe","architectures":["Qwen2MoeForCausalLM"]}),
            json!({"model_type":"qwen3_moe","architectures":["Qwen3ForCausalLM"]}),
            json!({"model_type":"qwen3","architectures":["Qwen3MoeForCausalLM"]}),
            json!({"model_type":"qwen2","architectures":["Qwen2ForSequenceClassification"]}),
            json!({"model_type":"qwen2","architectures":["Qwen3ForCausalLM"]}),
            json!({"model_type":7}),
            json!({"architectures":[]}),
        ] {
            assert_eq!(code(&a(bad.clone()).unwrap_err()), "err_hf_arch", "{bad}");
        }
    }

    fn base_cfg(model_type: &str) -> J {
        json!({"model_type":model_type,"num_hidden_layers":2,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"vocab_size":300})
    }

    #[test]
    fn rope_parsing() {
        let hp = |extra: J| {
            let mut c = base_cfg("llama");
            for (k, v) in extra.as_object().unwrap() {
                c[k] = v.clone();
            }
            parse_hp(&c)
        };
        assert_eq!(hp(json!({})).unwrap().rope, Rope::None);
        assert_eq!(hp(json!({})).unwrap().theta, 10000.0);
        assert_eq!(hp(json!({"rope_theta": 500000.0, "rope_scaling": null})).unwrap().theta, 500000.0);
        assert_eq!(hp(json!({"rope_scaling": {"rope_type":"default"}})).unwrap().rope, Rope::None);
        assert_eq!(hp(json!({"rope_scaling": {"type":"linear","factor":4.0}})).unwrap().rope, Rope::Linear(4.0));
        let l3 = hp(json!({"rope_scaling": {"rope_type":"llama3","factor":32.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}})).unwrap();
        assert_eq!(l3.rope, Rope::Llama3 { factor: 32.0, low: 1.0, high: 4.0, old_ctx: 8192.0 });
        // transformers 5 layout: the theta lives inside rope_parameters
        let t5 = hp(json!({"rope_parameters": {"rope_type":"default","rope_theta": 1000000.0}})).unwrap();
        assert_eq!((t5.theta, t5.rope), (1000000.0, Rope::None));
        // the same nested by attention kind
        let nested = hp(json!({"rope_parameters": {"full_attention": {"rope_type":"linear","factor":2.0,"rope_theta": 5.0e5}}})).unwrap();
        assert_eq!((nested.theta, nested.rope), (5.0e5, Rope::Linear(2.0)));
        for bad in [
            json!({"rope_scaling": {"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":4096}}),
            json!({"rope_scaling": {"type":"su","long_factor":[1.0],"short_factor":[1.0]}}),
            json!({"rope_scaling": {"rope_type":"longrope"}}),
            json!({"rope_scaling": {"rope_type":"dynamic","factor":2.0}}),
            json!({"rope_scaling": {"rope_type":"surprise"}}),
            json!({"rope_scaling": {"factor":2.0}}),
            json!({"rope_scaling": {"rope_type":"linear"}}),
            json!({"rope_scaling": {"rope_type":"linear","factor":0.0}}),
            json!({"rope_scaling": {"rope_type":"llama3","factor":8.0,"low_freq_factor":4.0,"high_freq_factor":4.0}}),
            json!({"rope_scaling": {"rope_type":5}}),
        ] {
            assert_eq!(code(&hp(bad.clone()).err().map(|e| e).unwrap_or_else(|| format!("accepted {bad}"))), "err_hf_rope", "{bad}");
        }
        // llama3 scaling is a Llama-only rule (the converter only writes rope_freqs there)
        let mut q = base_cfg("qwen2");
        q["rope_scaling"] = json!({"rope_type":"llama3","factor":8.0});
        assert_eq!(code(&parse_hp(&q).err().unwrap_or_else(|| "accepted".into())), "err_hf_rope");
    }

    #[test]
    fn malformed_configs_are_coded_errors() {
        let mut ok = base_cfg("qwen2");
        ok["num_key_value_heads"] = json!(2);
        assert!(parse_hp(&ok).is_ok());
        let with = |k: &str, v: J| {
            let mut c = ok.clone();
            if let Some(name) = k.strip_prefix('-') {
                c.as_object_mut().unwrap().remove(name);
            } else {
                c[k] = v;
            }
            parse_hp(&c)
        };
        for (k, v) in [
            ("-num_hidden_layers", J::Null),
            ("-hidden_size", J::Null),
            ("-intermediate_size", J::Null),
            ("-num_attention_heads", J::Null),
            ("-vocab_size", J::Null),
            ("num_hidden_layers", json!(0)),
            ("num_hidden_layers", json!("two")),
            ("num_hidden_layers", json!(-3)),
            ("num_hidden_layers", json!(2.5)),
            ("hidden_size", json!(0)),
            ("hidden_size", json!(65)),
            ("num_attention_heads", json!(0)),
            ("num_key_value_heads", json!(3)),
            ("num_key_value_heads", json!(0)),
            ("vocab_size", json!(0)),
            ("vocab_size", json!(1u64 << 40)),
            ("head_dim", json!(7)),
            ("head_dim", json!(0)),
            ("rms_norm_eps", json!("tiny")),
            ("rope_theta", json!(-1.0)),
            ("rope_theta", json!("x")),
        ] {
            assert_eq!(code(&with(k, v.clone()).err().unwrap_or_else(|| format!("accepted {k}={v}"))), "err_hf_config", "{k}={v}");
        }
        assert_eq!(code(&parse_hp(&json!([1, 2])).err().unwrap_or_default()), "err_hf_config");
        // a whole number written as a float is fine (1e6 style)
        assert!(with("vocab_size", json!(300.0)).is_ok());
    }

    #[test]
    fn quantization_block_rules() {
        assert_eq!(quant_default(&json!({})), Ok(None));
        assert_eq!(quant_default(&json!({"quantization":{"group_size":64,"bits":4}})), Ok(Some(mlx::QuantSpec { bits: 4, group: 64 })));
        assert_eq!(quant_default(&json!({"quantization_config":{"group_size":32,"bits":8}})), Ok(Some(mlx::QuantSpec { bits: 8, group: 32 })));
        assert_eq!(quant_default(&json!({"quantization":{"group_size":64,"bits":4,"mode":"affine"}})), Ok(Some(mlx::QuantSpec { bits: 4, group: 64 })));
        assert_eq!(code(&quant_default(&json!({"quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}})).unwrap_err()), "err_mlx_mode");
        assert_eq!(code(&quant_default(&json!({"quantization_config":{"quant_method":"gptq","bits":4}})).unwrap_err()), "err_hf_config");
    }

    #[test]
    fn vocab_padding_fills_the_ids_the_tokenizer_does_not_have() {
        let toks = |n: usize| Value::A((0..n).map(|i| Value::S(format!("t{i}"))).collect());
        let types = |n: usize| Value::A((0..n).map(|_| Value::I(1)).collect());
        let mut tk = vec![("tokenizer.ggml.tokens".to_string(), toks(3)), ("tokenizer.ggml.token_type".to_string(), types(3)), ("tokenizer.ggml.model".to_string(), Value::S("gpt2".into()))];
        pad_vocab(&mut tk, 5).unwrap();
        let a = tk[0].1.as_arr().unwrap();
        assert_eq!(a.len(), 5);
        assert_eq!(a[3].as_str(), Some("[PAD3]"));
        assert_eq!(a[4].as_str(), Some("[PAD4]"));
        let t = tk[1].1.as_arr().unwrap();
        assert_eq!(t.len(), 5);
        assert_eq!((t[2].as_u64(), t[3].as_u64()), (Some(1), Some(5)));
        // more tokens than the embedding has rows
        let mut over = vec![("tokenizer.ggml.tokens".to_string(), toks(6))];
        assert_eq!(code(&pad_vocab(&mut over, 5).unwrap_err()), "err_hf_config");
        // planted bug: no padding -> the arrays keep their length
        FAULT.with(|f| f.set(4));
        let mut tk2 = vec![("tokenizer.ggml.tokens".to_string(), toks(3))];
        pad_vocab(&mut tk2, 5).unwrap();
        FAULT.with(|f| f.set(0));
        assert_eq!(tk2[0].1.as_arr().unwrap().len(), 3);
    }

    #[test]
    fn float_conversion_rounds_like_the_converter_and_refuses_overflow() {
        let bf = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
        let vals = [1.0f32, -2.5, 0.1, 60000.0, 3.0e-5];
        let src: Vec<u8> = vals.iter().flat_map(|v| bf(*v).to_le_bytes()).collect();
        let mut f16 = vec![0u8; 10];
        fill_rows(&src, StDtype::BF16, 1, 5, None, Dtype::F16, &mut f16).unwrap();
        let want: Vec<u8> = vals.iter().flat_map(|v| crate::native::f16::f32_to_f16(f32::from_bits((bf(*v) as u32) << 16)).to_le_bytes()).collect();
        assert_eq!(f16, want);
        // rows are moved by the permutation
        let rows: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0u8; 24];
        fill_rows(&rows, StDtype::F32, 3, 2, Some(&[2, 0, 1]), Dtype::F32, &mut out).unwrap();
        let got: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(got, vec![5.0, 6.0, 1.0, 2.0, 3.0, 4.0]);
        // out of F16 range, a bad permutation, a size mismatch
        let big: Vec<u8> = 70000.0f32.to_le_bytes().to_vec();
        let mut o2 = vec![0u8; 2];
        assert_eq!(code(&fill_rows(&big, StDtype::F32, 1, 1, None, Dtype::F16, &mut o2).unwrap_err()), "err_hf_config");
        assert!(fill_rows(&rows, StDtype::F32, 3, 2, Some(&[2, 0, 9]), Dtype::F32, &mut out).is_err());
        assert!(fill_rows(&rows, StDtype::F32, 3, 2, Some(&[2, 0]), Dtype::F32, &mut out).is_err());
        assert!(fill_rows(&rows[..20], StDtype::F32, 3, 2, None, Dtype::F32, &mut out).is_err());
    }

    // ---- Gemma 3 (D154) ----

    fn gemma_cfg(extra: J) -> J {
        let mut c = json!({"model_type":"gemma3_text","architectures":["Gemma3ForCausalLM"],"num_hidden_layers":2,"hidden_size":64,"intermediate_size":128,
            "num_attention_heads":4,"num_key_value_heads":1,"head_dim":32,"vocab_size":300,"query_pre_attn_scalar":32,"sliding_window":16,"sliding_window_pattern":6,
            "rope_theta":1000000.0,"rope_local_base_freq":10000.0,"rope_scaling":null,"hidden_activation":"gelu_pytorch_tanh"});
        for (k, v) in extra.as_object().unwrap() {
            c[k] = v.clone();
        }
        c
    }

    #[test]
    fn gemma3_config_is_parsed_and_the_rest_is_refused() {
        assert_eq!(gguf_arch_of_config(&gemma_cfg(json!({}))), Ok("gemma3"));
        let hp = parse_hp(&gemma_cfg(json!({}))).unwrap();
        assert_eq!(hp.gemma, Some(GemmaHp { window: 16, pattern: 6, theta_local: 10000.0, scalar: None }));
        assert_eq!(hp.theta, 1000000.0);
        assert_eq!(parse_hp(&gemma_cfg(json!({"sliding_window_pattern": null, "rope_local_base_freq": 5000.0}))).unwrap().gemma, Some(GemmaHp { window: 16, pattern: 6, theta_local: 5000.0, scalar: None }));
        for (extra, want) in [
            (json!({"rope_scaling": {"rope_type":"yarn","factor":8.0,"original_max_position_embeddings":4096}}), "err_hf_rope"),
            (json!({"rope_scaling": {"rope_type":"longrope","long_factor":[1.0],"short_factor":[1.0]}}), "err_hf_rope"),
            (json!({"attn_logit_softcapping": 50.0}), "err_hf_config"),
            (json!({"final_logit_softcapping": 30.0}), "err_hf_config"),
            (json!({"query_pre_attn_scalar": 0}), "err_hf_config"),
            (json!({"query_pre_attn_scalar": "168"}), "err_hf_config"),
            (json!({"hidden_activation": "silu"}), "err_hf_config"),
            (json!({"sliding_window": null}), "err_hf_config"),
            (json!({"sliding_window": 0}), "err_hf_config"),
            (json!({"rope_local_base_freq": 0.0}), "err_hf_config"),
        ] {
            assert_eq!(code(&parse_hp(&gemma_cfg(extra.clone())).err().unwrap_or_default()), want, "{extra}");
        }
        // gemma and gemma2 are other architectures
        assert!(gguf_arch_of_config(&json!({"model_type":"gemma2"})).is_err());
        assert!(gguf_arch_of_config(&json!({"model_type":"gemma3"})).is_err(), "the multimodal gemma3 config is not the text model");
    }

    /// The converter stores `w + 1` for every Gemma norm, rounded in the dtype of the file.
    #[test]
    fn gemma_norms_are_plus_one_in_the_dtype_of_the_file() {
        use super::super::safetensors::write_safetensors;
        use crate::hfmodel::testkit::{bf16_bytes, f16_bytes, tmp_dir};
        for (sdt, bytes) in [(StDtype::BF16, bf16_bytes(&[0.0, -0.5, 0.123456, 3.1415927, -1.0, 100.5])), (StDtype::F16, f16_bytes(&[0.0, -0.5, 0.123456, 3.1415927, -1.0, 100.5]))] {
            let d = tmp_dir("gemma-norm");
            write_safetensors(&d.path.join("model.safetensors"), &[("n.weight", sdt, &[6], &bytes)], None);
            let st = StDir::open(&d.path).unwrap();
            let mut p = Planner { st: &st, qdef: None, float_as: None, items: Vec::new() };
            p.norm_plus_one("n.weight", "x", 6).unwrap();
            let Kind::Gen(v) = &p.items[0].kind else { panic!("not generated") };
            let src: Vec<f32> = bytes.chunks_exact(2).map(|c| rd(sdt, c)).collect();
            for (got, w) in v.iter().zip(&src) {
                let exact = w + 1.0;
                let want = match sdt {
                    StDtype::BF16 => f32::from_bits(((exact.to_bits().wrapping_add(0x7FFF + ((exact.to_bits() >> 16) & 1))) >> 16) << 16),
                    _ => crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(exact)),
                };
                assert_eq!(*got, want, "{sdt:?} {w}");
            }
            assert_eq!((v[0], v[4]), (1.0, 0.0), "zero stays one and minus one becomes zero");
            // a wrong length is refused
            assert!(p.norm_plus_one("n.weight", "x", 5).is_err());
            assert!(p.norm_plus_one("missing", "x", 6).is_err());
        }
    }

    /// Teeth (fault 11): a Gemma norm written without the +1 is visible.
    #[test]
    fn teeth_gemma_norm_without_plus_one() {
        use super::super::safetensors::write_safetensors;
        use crate::hfmodel::testkit::{bf16_bytes, tmp_dir};
        let d = tmp_dir("gemma-norm-teeth");
        write_safetensors(&d.path.join("model.safetensors"), &[("n.weight", StDtype::BF16, &[2], &bf16_bytes(&[0.5, 2.0]))], None);
        let st = StDir::open(&d.path).unwrap();
        let run = || {
            let mut p = Planner { st: &st, qdef: None, float_as: None, items: Vec::new() };
            p.norm_plus_one("n.weight", "x", 2).unwrap();
            match &p.items[0].kind {
                Kind::Gen(v) => v.clone(),
                _ => panic!("not generated"),
            }
        };
        assert_eq!(run(), vec![1.5, 3.0]);
        FAULT.with(|f| f.set(11));
        let bad = run();
        FAULT.with(|f| f.set(0));
        assert_ne!(bad, vec![1.5, 3.0], "the planted bug (no +1) must change the result");
    }
}
