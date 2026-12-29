//! PEFT LoRA adapters for the own engine (D507): `adapter_model.safetensors` + `adapter_config.json` as the Hugging Face `peft`
//! library writes them, read in Rust (no Python) into the same `Adapter` the GGUF files of `lora.rs` give.
//!
//! What is read: the matrices `lora_A` (`[r, in]`) and `lora_B` (`[out, r]`) of the modules `self_attn.{q,k,v,o}_proj`,
//! `self_attn.qkv_proj` and `mlp.gate_up_proj` (Phi-3, fused), `mlp.{gate,up,down}_proj`, and for a mixture-of-experts model the
//! router `mlp.gate` and every expert `mlp.experts.<E>.{gate,up,down}_proj` (OLMoE, Qwen3-MoE: one module per expert).
//! The scale of a module is `alpha / r` (`alpha / sqrt(r)` with `use_rslora`); `alpha_pattern` is honoured, the rank is the one
//! of the matrices. The branch is added to the output of the base matrix, exactly as for a GGUF adapter (`Mat::apply`).
//!
//! The converters of llama.cpp permute the rows of Q and K of `llama` models (RoPE layout): the GGUF base has the permuted
//! rows, so the rows of B of `q_proj` and `k_proj` get the same permutation (`hfmodel::arch::permute_rows`). The other supported
//! architectures (Qwen2, Qwen3, Qwen3-MoE, OLMoE, Gemma 3, Phi-3) are not permuted.
//!
//! Refused with a coded error (never guessed): DoRA, `lora_bias`, bias training, `fan_in_fan_out`, `modules_to_save`, fused
//! expert parameters (`target_parameters`, the form of PEFT 0.19 that batches the experts in one 3D tensor: its tensor names were
//! not seen in a real file), embedding or head adapters, shared experts, an architecture whose row layout is not handled, and the
//! llama.cpp engine (it reads GGUF adapters only).

use std::{collections::HashMap, path::Path};

use memmap2::Mmap;
use serde_json::Value as Json;

use super::{Adapter, Info, Kind, Mat, MoeLayer, Warn, DOWN, GATE, K, MAX_FILE_BYTES, MAX_LAYERS, MAX_MEMORY_BYTES, MAX_RANK, O, Q, UP, V};
use crate::{
    errcode::coded,
    hfmodel::{
        arch::permute_rows,
        safetensors::{parse_header, StDtype, StTensor},
    },
    native::{
        gguf::{Gguf, Value},
        quant::f16_to_f32,
    },
};

/// Architectures (the `general.architecture` of the base GGUF) whose HF layout is handled.
const PEFT_ARCHS: [&str; 7] = ["qwen2", "qwen3", "qwen3moe", "olmoe", "gemma3", "phi3", "llama"];

/// Test only: `BURITI_PLANT_A44_PEFT=<n>` plants bugs that the tests of `lora_peft_tests.rs` must catch. Read once per process.
#[cfg(test)]
pub(super) fn plant() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A44_PEFT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant() -> u32 {
    0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tgt {
    /// q, k, v, o, gate, up, down of a dense layer
    Plain(Kind),
    /// `qkv_proj`: rows `[q; k; v]`
    FusedQkv,
    /// `gate_up_proj`: rows `[gate; up]`
    FusedGateUp,
    /// `mlp.experts.<e>.<gate|up|down>_proj`
    Expert { e: usize, which: usize },
    /// `mlp.gate`: the scores of the experts
    Router,
}

struct Entry {
    layer: usize,
    tgt: Tgt,
    /// the module path (without `base_model.model.`), for `alpha_pattern`
    module: String,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    a: StTensor,
    b: StTensor,
}

struct Cfg {
    alpha: f64,
    rslora: bool,
    alpha_pattern: Vec<(String, f64)>,
    base_name: String,
}

struct Parsed {
    map: Mmap,
    cfg: Cfg,
    entries: Vec<Entry>,
    file_bytes: u64,
    memory: u64,
}

pub(super) fn is_peft(path: &Path) -> bool {
    path.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
}

fn unsupported(what: &str) -> String {
    coded("err_lora_peft_unsupported", &[what], format!("This PEFT adapter uses something the own engine does not support: {what}."))
}

fn shape_err(name: &str) -> String {
    coded("err_lora_shape", &[name], format!("The adapter tensor {name} has an inconsistent shape for this model."))
}

fn cfg_err(why: &str) -> String {
    coded("err_lora_peft_config", &[why], format!("The PEFT adapter has no usable adapter_config.json next to the safetensors file: {why}."))
}

fn read_cfg(file: &Path) -> Result<Cfg, String> {
    let p = file.with_file_name("adapter_config.json");
    let meta = std::fs::metadata(&p).map_err(|_| cfg_err("not found"))?;
    if !meta.is_file() || meta.len() > 4 << 20 {
        return Err(cfg_err("not a file or too large"));
    }
    let text = std::fs::read_to_string(&p).map_err(|_| cfg_err("not readable"))?;
    let j: Json = serde_json::from_str(&text).map_err(|_| cfg_err("not valid JSON"))?;
    let o = j.as_object().ok_or_else(|| cfg_err("not an object"))?;
    let truthy = |k: &str| o.get(k).is_some_and(|v| v.as_bool().unwrap_or(false));
    let ptype = o.get("peft_type").and_then(Json::as_str).unwrap_or("LORA");
    if !ptype.eq_ignore_ascii_case("lora") {
        return Err(unsupported(&format!("peft_type {ptype}")));
    }
    for (k, what) in [("use_dora", "DoRA"), ("lora_bias", "lora_bias"), ("fan_in_fan_out", "fan_in_fan_out"), ("use_qalora", "QALoRA")] {
        if truthy(k) {
            return Err(unsupported(what));
        }
    }
    if o.get("alora_invocation_tokens").is_some_and(|v| !v.is_null()) {
        return Err(unsupported("activated LoRA (aLoRA)"));
    }
    if o.get("bias").and_then(Json::as_str).is_some_and(|b| b != "none") {
        return Err(unsupported("bias"));
    }
    if o.get("modules_to_save").is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
        return Err(unsupported("modules_to_save"));
    }
    if o.get("target_parameters").is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
        return Err(coded(
            "err_lora_peft_fused",
            &[],
            "This adapter changes the experts as fused 3D parameters (target_parameters), a layout the own engine does not read yet. Use a version converted to one module per expert.",
        ));
    }
    let alpha = o.get("lora_alpha").and_then(Json::as_f64).filter(|a| a.is_finite() && *a > 0.0 && *a <= 1e7).ok_or_else(|| cfg_err("lora_alpha is missing or not a positive number"))?;
    let mut alpha_pattern = Vec::new();
    if let Some(m) = o.get("alpha_pattern").and_then(Json::as_object) {
        for (k, v) in m {
            let a = v.as_f64().filter(|a| a.is_finite() && *a > 0.0 && *a <= 1e7).ok_or_else(|| cfg_err("alpha_pattern holds a value that is not a positive number"))?;
            alpha_pattern.push((k.clone(), a));
        }
    }
    let base_name = o.get("base_model_name_or_path").and_then(Json::as_str).unwrap_or("").chars().take(120).collect();
    Ok(Cfg { alpha, rslora: truthy("use_rslora"), alpha_pattern, base_name })
}

/// `3.mlp.experts.4.gate_proj` (what follows `layers.`) -> (layer, target)
fn parse_module(module: &str) -> Option<(usize, Tgt)> {
    let at = if module.starts_with("layers.") { 0 } else { module.find(".layers.")? + 1 };
    let rest = &module[at + "layers.".len()..];
    let (num, tail) = rest.split_once('.')?;
    let layer: usize = num.parse().ok().filter(|l| *l < MAX_LAYERS)?;
    let t = match tail {
        "self_attn.q_proj" => Tgt::Plain(Q),
        "self_attn.k_proj" => Tgt::Plain(K),
        "self_attn.v_proj" => Tgt::Plain(V),
        "self_attn.o_proj" => Tgt::Plain(O),
        "self_attn.qkv_proj" => Tgt::FusedQkv,
        "mlp.gate_proj" => Tgt::Plain(GATE),
        "mlp.up_proj" => Tgt::Plain(UP),
        "mlp.down_proj" => Tgt::Plain(DOWN),
        "mlp.gate_up_proj" => Tgt::FusedGateUp,
        "mlp.gate" => Tgt::Router,
        _ => {
            let r = tail.strip_prefix("mlp.experts.")?;
            let (e, which) = r.split_once('.')?;
            let e: usize = e.parse().ok().filter(|e| *e < 1 << 16)?;
            let which = match which {
                "gate_proj" => 0,
                "up_proj" => 1,
                "down_proj" => 2,
                _ => return None,
            };
            Tgt::Expert { e, which }
        }
    };
    Some((layer, t))
}

fn alpha_of(cfg: &Cfg, module: &str) -> f64 {
    // PEFT: the key matches the module name when it is the whole name or its tail after a dot; the longest key wins
    cfg.alpha_pattern
        .iter()
        .filter(|(k, _)| module == k || module.ends_with(&format!(".{k}")))
        .max_by_key(|(k, _)| k.len())
        .map_or(cfg.alpha, |(_, a)| *a)
}

fn parse(path: &Path) -> Result<Parsed, String> {
    let meta = std::fs::metadata(path).map_err(|e| coded("err_lora_unreadable", &[&e.to_string()], format!("Could not read the adapter file: {e}")))?;
    if !meta.is_file() {
        return Err(coded("err_lora_unreadable", &["not a file"], "Could not read the adapter file: not a file"));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(coded("err_lora_too_big", &[&(MAX_FILE_BYTES >> 20).to_string()], format!("The adapter is too large (limit: {} MB).", MAX_FILE_BYTES >> 20)));
    }
    let cfg = read_cfg(path)?;
    let file = std::fs::File::open(path).map_err(|e| coded("err_lora_unreadable", &[&e.to_string()], format!("Could not read the adapter file: {e}")))?;
    // SAFETY: the map is read-only and dropped before `load` returns; a file truncated meanwhile is the usual mmap risk of every model file
    let map = unsafe { Mmap::map(&file) }.map_err(|e| coded("err_lora_unreadable", &[&e.to_string()], format!("Could not read the adapter file: {e}")))?;
    let tensors = parse_header(&map, 0).map_err(|e| if crate::errcode::parse(&e).is_some() { e } else { coded("err_lora_truncated", &[], "The adapter file is truncated or corrupt.") })?;
    let mut pairs: HashMap<String, (Option<StTensor>, Option<StTensor>)> = HashMap::new();
    for t in tensors {
        let Some(rest) = t.name.strip_prefix("base_model.model.") else {
            return Err(coded("err_lora_peft_tensor", &[&t.name], format!("Unexpected tensor in the adapter: {}.", t.name)));
        };
        let (module, hit): (&str, Option<(&str, bool)>) = if let Some((m, tail)) = rest.split_once(".lora_A.") {
            (m, Some((tail, true)))
        } else if let Some((m, tail)) = rest.split_once(".lora_B.") {
            (m, Some((tail, false)))
        } else {
            (rest, None)
        };
        let Some((tail, a)) = hit else {
            return Err(coded("err_lora_peft_tensor", &[&t.name], format!("Unexpected tensor in the adapter: {}.", t.name)));
        };
        if tail != "weight" && tail != "default.weight" {
            return Err(coded("err_lora_peft_tensor", &[&t.name], format!("Unexpected tensor in the adapter: {}.", t.name)));
        }
        let slot = pairs.entry(module.to_string()).or_default();
        let place = if a { &mut slot.0 } else { &mut slot.1 };
        if place.is_some() {
            return Err(coded("err_lora_peft_tensor", &[&t.name], format!("Unexpected tensor in the adapter: {}.", t.name)));
        }
        *place = Some(t);
    }
    let mut entries = Vec::with_capacity(pairs.len());
    let mut memory = 0u64;
    let mut names: Vec<&String> = pairs.keys().collect();
    names.sort();
    for module in names {
        let (a, b) = &pairs[module];
        let (Some(a), Some(b)) = (a, b) else {
            return Err(coded("err_lora_unpaired", &[module], format!("The adapter tensor {module} has no matching A/B pair.")));
        };
        for t in [a, b] {
            if !matches!(t.dtype, StDtype::F32 | StDtype::F16 | StDtype::BF16) {
                let ty = dtype_name(t.dtype);
                return Err(coded("err_lora_dtype", &[&t.name, ty], format!("The adapter tensor {} has type {ty}; only F32, F16 and BF16 are supported.", t.name)));
            }
        }
        if a.shape.len() != 2 || b.shape.len() != 2 || a.shape[0] != b.shape[1] {
            return Err(shape_err(module));
        }
        let (rank, in_dim, out_dim) = (a.shape[0], a.shape[1], b.shape[0]);
        if rank == 0 || rank > MAX_RANK {
            return Err(coded("err_lora_rank", &[&rank.to_string(), &MAX_RANK.to_string()], format!("The adapter has rank {rank}; the supported range is 1 to {MAX_RANK}.")));
        }
        if in_dim == 0 || out_dim == 0 || in_dim > 1 << 20 || out_dim > 1 << 20 {
            return Err(shape_err(module));
        }
        memory = memory.saturating_add(((rank * in_dim + out_dim * rank) as u64) * 4);
        if memory > MAX_MEMORY_BYTES {
            return Err(coded("err_lora_too_big", &[&(MAX_MEMORY_BYTES >> 20).to_string()], format!("The adapter is too large (limit: {} MB).", MAX_MEMORY_BYTES >> 20)));
        }
        let Some((layer, tgt)) = parse_module(module) else {
            return Err(coded("err_lora_peft_target", &[module], format!("The adapter changes {module}, which the own engine does not support (the attention and feed-forward matrices of the layers, the router and the experts).")));
        };
        entries.push(Entry { layer, tgt, module: module.clone(), rank, in_dim, out_dim, a: a.clone(), b: b.clone() });
    }
    if entries.is_empty() {
        return Err(coded("err_lora_empty", &[], "The adapter has no tensors to apply."));
    }
    Ok(Parsed { map, cfg, entries, file_bytes: meta.len(), memory })
}

fn dtype_name(d: StDtype) -> &'static str {
    match d {
        StDtype::F32 => "F32",
        StDtype::F16 => "F16",
        StDtype::BF16 => "BF16",
        StDtype::U32 => "U32",
        StDtype::I64 => "I64",
        StDtype::U8 => "U8",
        StDtype::Other => "other",
    }
}

fn kind_name(k: Kind) -> &'static str {
    ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"][k]
}

/// What the entry changes in the base model, resolved against the GGUF: the base tensor names and the way B is cut.
enum Plan {
    Plain { layer: usize, kind: Kind, permute_heads: Option<(usize, usize)> },
    Qkv { layer: usize, qd: usize, kvd: usize },
    GateUp { layer: usize },
    Expert { layer: usize, e: usize, which: usize },
    Router { layer: usize },
}

fn u(base: &Gguf, arch: &str, k: &str) -> Option<usize> {
    base.meta.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|x| x as usize)
}

fn plan(p: &Parsed, base: &Gguf, own: bool) -> Result<Vec<Plan>, String> {
    let arch = base.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_string();
    if !own {
        return Err(coded("err_lora_peft_engine", &[], "A PEFT adapter (safetensors) works with the own engine only: llama.cpp reads GGUF adapters."));
    }
    if !PEFT_ARCHS.contains(&arch.as_str()) {
        return Err(coded(
            "err_lora_peft_arch",
            &[&arch],
            format!("PEFT adapters are read for qwen2, qwen3, qwen3moe, olmoe, gemma3, phi3 and llama models; this model is \"{arch}\"."),
        ));
    }
    let n_layer = u(base, &arch, "block_count").unwrap_or(0);
    let n_expert = u(base, &arch, "expert_count").unwrap_or(0);
    let n_head = u(base, &arch, "attention.head_count").unwrap_or(0);
    let n_kv = u(base, &arch, "attention.head_count_kv").unwrap_or(n_head);
    let dims = |name: &str| base.tensors.get(name).map(|t| t.dims.clone());
    let mut out = Vec::with_capacity(p.entries.len());
    for en in &p.entries {
        let missing = |n: &str| coded("err_lora_missing_tensor", &[n], format!("The model has no tensor {n}, which the adapter changes."));
        if en.layer >= n_layer {
            return Err(missing(&format!("blk.{}", en.layer)));
        }
        let l = en.layer;
        let want = |name: &str, i: usize, o: usize| -> Result<(), String> {
            match dims(name) {
                None => Err(missing(name)),
                Some(d) if d.len() == 2 && d[0] == i && d[1] == o => Ok(()),
                Some(_) => Err(shape_err(name)),
            }
        };
        match en.tgt {
            Tgt::Plain(kind) => {
                want(&format!("blk.{l}.{}.weight", kind_name(kind)), en.in_dim, en.out_dim)?;
                let heads = match kind {
                    Q if arch == "llama" && plant() != 5 => Some((n_head, n_head)),
                    K if arch == "llama" && plant() != 5 => Some((n_head, n_kv)),
                    _ => None,
                };
                out.push(Plan::Plain { layer: l, kind, permute_heads: heads });
            }
            Tgt::FusedQkv => {
                let name = format!("blk.{l}.attn_qkv.weight");
                let (nh, nkv) = (n_head, n_kv);
                let hd = u(base, &arch, "attention.key_length").or_else(|| u(base, &arch, "embedding_length").map(|d| d / nh.max(1))).unwrap_or(0);
                let (qd, kvd) = (nh * hd, nkv * hd);
                if qd == 0 {
                    return Err(shape_err(&name));
                }
                want(&name, en.in_dim, qd + 2 * kvd)?;
                if en.out_dim != qd + 2 * kvd {
                    return Err(shape_err(&name));
                }
                out.push(Plan::Qkv { layer: l, qd, kvd });
            }
            Tgt::FusedGateUp => {
                if dims(&format!("blk.{l}.ffn_gate.weight")).is_some() || en.out_dim % 2 != 0 {
                    return Err(shape_err(&format!("blk.{l}.ffn_up.weight")));
                }
                want(&format!("blk.{l}.ffn_up.weight"), en.in_dim, en.out_dim)?;
                out.push(Plan::GateUp { layer: l });
            }
            Tgt::Expert { e, which } => {
                let name = format!("blk.{l}.ffn_{}_exps.weight", ["gate", "up", "down"][which]);
                match dims(&name) {
                    None => return Err(missing(&name)),
                    Some(d) if d.len() == 3 && d[0] == en.in_dim && d[1] == en.out_dim && e < d[2] => {}
                    Some(_) => return Err(shape_err(&name)),
                }
                if e >= n_expert {
                    return Err(shape_err(&name));
                }
                out.push(Plan::Expert { layer: l, e, which });
            }
            Tgt::Router => {
                let name = format!("blk.{l}.ffn_gate_inp.weight");
                want(&name, en.in_dim, en.out_dim)?;
                out.push(Plan::Router { layer: l });
            }
        }
    }
    Ok(out)
}

fn info_of(p: &Parsed, arch: &str, n_layer: Option<usize>) -> Info {
    let mut kinds = [false; 7];
    let (mut qkv, mut gate_up, mut experts, mut router) = (false, false, false, false);
    let mut layers = std::collections::BTreeSet::new();
    for en in &p.entries {
        layers.insert(en.layer);
        match en.tgt {
            Tgt::Plain(k) => kinds[k] = true,
            Tgt::FusedQkv => qkv = true,
            Tgt::FusedGateUp => gate_up = true,
            Tgt::Expert { .. } => experts = true,
            Tgt::Router => router = true,
        }
    }
    let mut targets: Vec<String> = (0..7).filter(|k| kinds[*k]).map(|k| kind_name(k).to_string()).collect();
    if qkv {
        targets.push("attn_qkv".into());
    }
    if gate_up {
        targets.push("ffn_up".into());
    }
    if experts {
        targets.push("ffn_exps".into());
    }
    if router {
        targets.push("ffn_gate_inp".into());
    }
    let (rank_min, rank_max) = (p.entries.iter().map(|e| e.rank).min().unwrap_or(0), p.entries.iter().map(|e| e.rank).max().unwrap_or(0));
    let mut warnings = Vec::new();
    if let Some(n) = n_layer.filter(|n| *n > 0 && layers.len() < *n) {
        warnings.push(Warn { code: "lora_w_partial", args: vec![layers.len().to_string(), n.to_string()] });
    }
    if rank_max > 128 {
        warnings.push(Warn { code: "lora_w_rank", args: vec![rank_max.to_string()] });
    }
    let arch = if arch.is_empty() { if p.cfg.base_name.is_empty() { "peft".to_string() } else { p.cfg.base_name.clone() } } else { arch.to_string() };
    Info { arch, alpha: p.cfg.alpha as f32, rank_min, rank_max, tensors: p.entries.len(), layers: layers.len(), targets, file_bytes: p.file_bytes, memory_bytes: p.memory, warnings }
}

pub(super) fn inspect(path: &Path, base: Option<&Gguf>, own: bool) -> Result<Info, String> {
    let p = parse(path)?;
    match base {
        None => Ok(info_of(&p, "", None)),
        Some(b) => {
            plan(&p, b, own)?;
            let arch = b.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("");
            let n = u(b, arch, "block_count");
            Ok(info_of(&p, arch, n))
        }
    }
}

fn values(p: &Parsed, t: &StTensor) -> Result<Vec<f32>, String> {
    let raw = p.map.get(t.begin..t.end).ok_or_else(|| coded("err_lora_truncated", &[], "The adapter file is truncated or corrupt."))?;
    let v: Vec<f32> = match t.dtype {
        StDtype::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        StDtype::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        StDtype::BF16 => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        _ => unreachable!("checked in parse"),
    };
    if v.iter().any(|x| !x.is_finite()) {
        return Err(coded("err_lora_nonfinite", &[], "The adapter contains values that are not finite numbers."));
    }
    Ok(v)
}

/// Rows of `b` (`rows x r`) reordered as llama.cpp's converter reorders the rows of the base matrix.
fn permute_b(b: &[f32], rows: usize, r: usize, heads: (usize, usize), name: &str) -> Result<Vec<f32>, String> {
    let perm = permute_rows(rows, heads.0, heads.1);
    if perm.len() != rows {
        return Err(shape_err(name));
    }
    let mut out = vec![0.0f32; b.len()];
    for (new, &old) in perm.iter().enumerate() {
        out[new * r..(new + 1) * r].copy_from_slice(&b[old as usize * r..(old as usize + 1) * r]);
    }
    Ok(out)
}

pub(super) fn load(path: &Path, base: &Gguf, user_scale: f32) -> Result<Adapter, String> {
    let p = parse(path)?;
    let plans = plan(&p, base, true)?;
    let arch = base.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_string();
    let n_layer = u(base, &arch, "block_count").unwrap_or(0);
    let n_expert = u(base, &arch, "expert_count").unwrap_or(0);
    let info = info_of(&p, &arch, Some(n_layer));
    let mut layers: Vec<[Option<Mat>; 7]> = (0..n_layer).map(|_| Default::default()).collect();
    let mut moe: Vec<MoeLayer> = (0..n_layer).map(|_| MoeLayer::default()).collect();
    for (en, pl) in p.entries.iter().zip(&plans) {
        let a = values(&p, &en.a)?;
        let mut b = values(&p, &en.b)?;
        let r = en.rank;
        let alpha = alpha_of(&p.cfg, &en.module);
        let alpha = if plant() == 4 { p.cfg.alpha } else { alpha };
        let denom = if p.cfg.rslora && plant() != 3 { (r as f32).sqrt() } else { r as f32 };
        // the same expression as the GGUF loader (`user * alpha / rank`), so equal adapters give equal bits
        let scale = user_scale * alpha as f32 / denom;
        let mat = |a: Vec<f32>, b: Vec<f32>, out_dim: usize| Mat { rank: r, in_dim: en.in_dim, out_dim, a, b, scale };
        match pl {
            Plan::Plain { layer, kind, permute_heads } => {
                if let Some(h) = permute_heads {
                    b = permute_b(&b, en.out_dim, r, *h, &en.module)?;
                }
                layers[*layer][*kind] = Some(mat(a, b, en.out_dim));
            }
            Plan::Qkv { layer, qd, kvd } => {
                let parts = if plant() == 6 { [(Q, 0, *qd), (K, qd + kvd, *kvd), (V, *qd, *kvd)] } else { [(Q, 0, *qd), (K, *qd, *kvd), (V, qd + kvd, *kvd)] };
                for (slot, r0, n) in parts {
                    layers[*layer][slot] = Some(mat(a.clone(), b[r0 * r..(r0 + n) * r].to_vec(), n));
                }
            }
            Plan::GateUp { layer } => {
                let ff = en.out_dim / 2;
                layers[*layer][GATE] = Some(mat(a.clone(), b[..ff * r].to_vec(), ff));
                layers[*layer][UP] = Some(mat(a, b[ff * r..].to_vec(), ff));
            }
            Plan::Expert { layer, e, which } => {
                let m = &mut moe[*layer];
                if m.experts.is_empty() {
                    m.experts = (0..n_expert).map(|_| Default::default()).collect();
                }
                let (e, which) = match plant() {
                    1 => ((e + 1) % n_expert, *which),
                    2 => (*e, [1, 0, 2][*which]),
                    _ => (*e, *which),
                };
                m.experts[e][which] = Some(mat(a, b, en.out_dim));
            }
            Plan::Router { layer } => {
                if plant() != 7 {
                    moe[*layer].router = Some(mat(a, b, en.out_dim));
                }
            }
        }
    }
    Ok(Adapter { path: path.to_path_buf(), stamp: None, user_scale, info, layers, moe })
}

