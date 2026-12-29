//! LoRA adapters for the own engine (D127). No training: a small GGUF file written by llama.cpp's
//! `convert_lora_to_gguf.py` is applied on top of a model at run time.
//!
//! Format (llama.cpp b12606, `src/llama-adapter.cpp`, `convert_lora_to_gguf.py`): `general.type = "adapter"`,
//! `adapter.type = "lora"`, `adapter.lora.alpha` (f32), `general.architecture` equal to the model's; for every adapted
//! matrix `<name>.weight` two tensors `<name>.weight.lora_a` (dims `[in, r]`, so `r` rows of `in` values) and
//! `<name>.weight.lora_b` (dims `[r, out]`, so `out` rows of `r` values). Types F32, F16 or BF16.
//!
//! Application: `y = W x + s * B (A x)` with `s = user_scale * alpha / r` (`alpha == 0` means `s = user_scale`, as in
//! `build_lora_mm_id` of llama.cpp). The branch is computed in float on the same activation the layer's matrix
//! receives and ADDED to the output of the base multiplication: the base weights are never dequantized, merged or
//! requantized, and the repacked layouts (D81 to D84) are not involved. Several adapters add their branches in order.
//!
//! Every element of the branch is one `dot_f32` of fixed length followed by one multiply-add, whatever the number of
//! activations processed together, so a token gets the same bits in a batch, in a group of 4 or 8, or alone.
//!
//! The adapter file is read through the bounds-checked GGUF reader, converted to f32 matrices owned by the process and
//! unmapped before `load` returns: nothing stays mapped.
//!
//! Scope: dense text models of the architectures `qwen2`, `qwen3` and `llama`, matrices `attn_q`, `attn_k`, `attn_v`,
//! `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` of the layers. Everything else is refused with a coded error.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{
    gguf::{Dtype, Gguf, TensorInfo, Value},
    quant::{dot_f32, f16_to_f32},
};
use crate::errcode::coded;

/// PEFT (Hugging Face) adapters: `adapter_model.safetensors` + `adapter_config.json`, read into the same `Adapter` (D507).
#[path = "lora_peft.rs"]
mod peft;

/// Largest adapter file accepted.
pub const MAX_FILE_BYTES: u64 = 512 << 20;
/// Most memory the float matrices of ONE adapter may take.
pub const MAX_MEMORY_BYTES: u64 = 1 << 30;
pub const MAX_RANK: usize = 512;
pub const MAX_ADAPTERS: usize = 8;
pub const SCALE_MAX: f32 = 2.0;
/// Architectures where the own engine applies adapters.
/// A25-LORAARCH: also Gemma 3, Phi-3 (and Phi-4-mini), Granite 4.2 (dense) and SmolLM3. Mistral v0.3 is stored as `llama`. The adapter is
/// applied at the same points of the same forward pass; no engine code differs per architecture.
pub const OWN_ARCHS: [&str; 9] = ["qwen2", "qwen3", "llama", "gemma3", "phi3", "granite", "smollm3", "qwen3moe", "olmoe"];
/// Phi-3 keeps q, k and v in ONE matrix `attn_qkv` (rows `[q; k; v]`) and gate and up in ONE `ffn_up` (rows `[gate; up]`). A LoRA pair on
/// such a matrix is cut at load time: every part gets the same A and its own rows of B, which is the same sum as the fused product.
const FUSED_QKV: Kind = 7;
const ALL_KINDS: [&str; 8] = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_qkv"];
const MAX_LAYERS: usize = 4096;

/// Index of an adapted matrix in a layer: q, k, v, output, gate, up, down.
pub type Kind = usize;
pub const Q: Kind = 0;
pub const K: Kind = 1;
pub const V: Kind = 2;
pub const O: Kind = 3;
pub const GATE: Kind = 4;
pub const UP: Kind = 5;
pub const DOWN: Kind = 6;

/// One adapted matrix: `a` is `rank x in`, `b` is `out x rank`, `scale` already holds `user * alpha / rank`.
pub struct Mat {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub scale: f32,
}

impl Mat {
    /// `out[i] += scale * B (A xs[i])` for `n` activations (`xs`: n x in, `out`: n x out).
    #[cfg(test)]
    pub fn apply(&self, xs: &[f32], n: usize, out: &mut [f32]) {
        self.apply_gain(1.0, xs, n, out)
    }

    /// `out[i] += (gain * scale) * B (A xs[i])`: one loaded adapter serves every scale (a70).
    pub fn apply_gain(&self, gain: f32, xs: &[f32], n: usize, out: &mut [f32]) {
        let scale = gain * self.scale;
        let (r, din, dout) = (self.rank, self.in_dim, self.out_dim);
        assert!(xs.len() == n * din && out.len() == n * dout, "LoRA: wrong activation or output size");
        // test only: a bug planted on purpose (the batch path sums A x in another order) that the strict tests must catch
        #[cfg(test)]
        let plant = PLANT_BATCH_ORDER.with(|c| c.get());
        #[cfg(not(test))]
        let plant = false;
        let one = |x: &[f32], o: &mut [f32], t: &mut Vec<f32>| {
            t.clear();
            if plant {
                t.extend((0..r).map(|j| self.a[j * din..(j + 1) * din].iter().zip(x).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>() as f32));
            } else {
                t.extend((0..r).map(|j| dot_f32(&self.a[j * din..(j + 1) * din], x)));
            }
            for (row, v) in o.iter_mut().enumerate() {
                *v += scale * dot_f32(&self.b[row * r..(row + 1) * r], t);
            }
        };
        if n == 1 {
            // one token: the rows of B are shared between the threads (the same operations per element as below)
            let mut t = Vec::with_capacity(r);
            t.extend((0..r).map(|j| dot_f32(&self.a[j * din..(j + 1) * din], xs)));
            if dout * r < 1 << 16 {
                for (row, v) in out.iter_mut().enumerate() {
                    *v += scale * dot_f32(&self.b[row * r..(row + 1) * r], &t);
                }
            } else {
                out.par_chunks_mut(256).enumerate().for_each(|(ci, ch)| {
                    for (k, v) in ch.iter_mut().enumerate() {
                        let row = ci * 256 + k;
                        *v += scale * dot_f32(&self.b[row * r..(row + 1) * r], &t);
                    }
                });
            }
        } else {
            out.par_chunks_mut(dout).zip(xs.par_chunks(din)).for_each_init(Vec::new, |t, (o, x)| one(x, o, t));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Only for the tests with teeth: makes the batch path (several activations) compute `A x` in another order.
    pub static PLANT_BATCH_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A warning about an adapter that is not an error. `code` is a `lora_w_*` key of the web translations.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Warn {
    pub code: &'static str,
    pub args: Vec<String>,
}

/// What `inspect` and `load` report about an adapter file.
#[derive(Serialize, Clone, Debug)]
pub struct Info {
    pub arch: String,
    pub alpha: f32,
    pub rank_min: usize,
    pub rank_max: usize,
    /// adapted matrices (A and B pairs)
    pub tensors: usize,
    /// layers that have at least one adapted matrix
    pub layers: usize,
    /// kinds of matrices adapted, in a fixed order (`attn_q`, ...); names of other tensors when the file has any
    pub targets: Vec<String>,
    pub file_bytes: u64,
    /// memory the float matrices take once loaded
    pub memory_bytes: u64,
    pub warnings: Vec<Warn>,
}

/// One loaded adapter file.
#[allow(dead_code)] // `user_scale` is kept for diagnostics and the tests
pub struct Adapter {
    pub path: PathBuf,
    /// size and modification time of the file when it was read (`stamp`)
    pub stamp: Option<Stamp>,
    pub user_scale: f32,
    pub info: Info,
    layers: Vec<[Option<Mat>; 7]>,
    /// mixture-of-experts parts (PEFT adapters only): one entry per layer, empty for a GGUF adapter
    moe: Vec<MoeLayer>,
}

/// Size and modification time of a file: enough to see that an adapter was trained again.
pub type Stamp = (u64, std::time::SystemTime);

pub fn stamp(path: &Path) -> Option<Stamp> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.len(), m.modified().ok()?))
}

/// The adapted parts of one MoE layer: the router and, per expert, gate, up and down (index 0, 1, 2).
#[derive(Default)]
pub struct MoeLayer {
    pub router: Option<Mat>,
    pub experts: Vec<[Option<Mat>; 3]>,
}

impl Adapter {
    pub fn mat(&self, layer: usize, kind: Kind) -> Option<&Mat> {
        self.layers.get(layer).and_then(|l| l[kind].as_ref())
    }
    pub fn router(&self, layer: usize) -> Option<&Mat> {
        self.moe.get(layer)?.router.as_ref()
    }
    /// `which`: 0 gate, 1 up, 2 down
    pub fn expert(&self, layer: usize, e: usize, which: usize) -> Option<&Mat> {
        self.moe.get(layer)?.experts.get(e)?[which].as_ref()
    }

    /// SHA-256 of everything that changes the result: which matrices, their shapes, scales and values. The path is not part of it.
    fn digest(&self) -> [u8; 32] {
        let mut mats: Vec<([usize; 3], &Mat)> = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            mats.extend(l.iter().enumerate().filter_map(|(k, m)| Some(([li, 0, k], m.as_ref()?))));
        }
        for (li, l) in self.moe.iter().enumerate() {
            mats.extend(l.router.as_ref().map(|m| ([li, 1, 0], m)));
            for (e, x) in l.experts.iter().enumerate() {
                mats.extend(x.iter().enumerate().filter_map(|(w, m)| Some(([li, 2 + w, e], m.as_ref()?))));
            }
        }
        let parts: Vec<[u8; 32]> = mats
            .par_iter()
            .map(|(at, m)| {
                let mut h = Sha256::new();
                for v in at.iter().chain([&m.rank, &m.in_dim, &m.out_dim]) {
                    h.update((*v as u64).to_le_bytes());
                }
                h.update(m.scale.to_bits().to_le_bytes());
                let mut buf = Vec::with_capacity(16384);
                if !plant70(1) {
                    for part in m.a.chunks(4096).chain(m.b.chunks(4096)) {
                        buf.clear();
                        buf.extend(part.iter().flat_map(|v| v.to_bits().to_le_bytes()));
                        h.update(&buf);
                    }
                }
                h.finalize().into()
            })
            .collect();
        let mut h = Sha256::new();
        parts.iter().for_each(|p| h.update(p));
        h.finalize().into()
    }

    /// Every matrix of the adapter with the tensor of the base FILE it changes and the first row it changes there (`quantize::join`). The
    /// engine keeps the parts of a fused matrix apart (Phi-3: q, k, v; gate, up) and numbers the experts; the file has them in one tensor.
    pub fn parts(&self, base: &Gguf) -> Result<Vec<Part<'_>>, String> {
        let rows = |name: &str| base.tensors.get(name).and_then(|t| t.dims.get(1)).copied();
        let missing = |name: &str| coded("err_lora_missing_tensor", &[name], format!("The model has no tensor {name}, which the adapter changes."));
        let shape = |name: &str| coded("err_lora_shape", &[name], format!("The adapter tensor {name} has an inconsistent shape for this model."));
        let mut out = Vec::new();
        for (l, kinds) in self.layers.iter().enumerate() {
            for (kind, mat) in kinds.iter().enumerate() {
                let Some(mat) = mat else { continue };
                let plain = format!("blk.{l}.{}.weight", ALL_KINDS[kind]);
                let fused_qkv = format!("blk.{l}.attn_qkv.weight");
                let fused_up = format!("blk.{l}.ffn_up.weight");
                let (tensor, first_row) = if kind <= V && !base.tensors.contains_key(&plain) && base.tensors.contains_key(&fused_qkv) {
                    let (qd, kvd) = qkv_split(base, &base_arch(base)).ok_or_else(|| shape(&fused_qkv))?;
                    let (k, v) = if crate::quantize::join::a70_join_plant(2) { (V, K) } else { (K, V) };
                    let first = if kind == k { qd } else if kind == v { qd + kvd } else { 0 };
                    if mat.out_dim != if kind == Q { qd } else { kvd } {
                        return Err(shape(&fused_qkv));
                    }
                    (fused_qkv, first)
                } else if (kind == GATE || kind == UP && rows(&fused_up) != Some(mat.out_dim)) && !base.tensors.contains_key(&format!("blk.{l}.ffn_gate.weight")) {
                    // `[gate; up]`: the gate is the first half of the rows (a model with no gate at all has a plain `ffn_up`)
                    let all = rows(&fused_up).ok_or_else(|| missing(&fused_up))?;
                    if all != 2 * mat.out_dim {
                        return Err(shape(&fused_up));
                    }
                    (fused_up, if kind == GATE { 0 } else { mat.out_dim })
                } else {
                    (plain, 0)
                };
                out.push(Part { tensor, first_row, mat });
            }
        }
        for (l, m) in self.moe.iter().enumerate() {
            if let Some(mat) = &m.router {
                out.push(Part { tensor: format!("blk.{l}.ffn_gate_inp.weight"), first_row: 0, mat });
            }
            for (e, three) in m.experts.iter().enumerate() {
                for (name, mat) in ["gate", "up", "down"].iter().zip(three) {
                    if let Some(mat) = mat {
                        out.push(Part { tensor: format!("blk.{l}.ffn_{name}_exps.weight"), first_row: e * mat.out_dim, mat });
                    }
                }
            }
        }
        match out.iter().find(|p| !base.tensors.contains_key(&p.tensor)) {
            Some(p) => Err(missing(&p.tensor)),
            None => Ok(out),
        }
    }
}

/// One matrix of an adapter in the terms of the base file: the rows of `tensor` from `first_row` on get `scale * B A` (see `Adapter::parts`).
pub struct Part<'a> {
    pub tensor: String,
    pub first_row: usize,
    pub mat: &'a Mat,
}

/// The adapters applied together, in order, each with its own scale. `key` identifies the set (0 = none): a session whose cache was
/// filled under another key cannot reuse it. The key comes from the CONTENT of the adapters and the scales (a70), because it also goes
/// into the files that outlive the program (`prefix_cache.rs`, `crate::convstate`): a counter gave the first adapter of every run the
/// same number.
pub struct LoraSet {
    parts: Vec<Member>,
    pub key: u64,
}

struct Member {
    adapter: Arc<Adapter>,
    gain: f32,
    digest: [u8; 32],
}

/// An adapter in memory, loaded at scale 1, with its content hash: what a set is made of.
#[derive(Clone)]
pub struct Shared {
    pub adapter: Arc<Adapter>,
    digest: [u8; 32],
}

impl Shared {
    /// `a` must have been loaded with the user scale 1.
    pub fn new(a: Adapter) -> Shared {
        let digest = a.digest();
        Shared { adapter: Arc::new(a), digest }
    }
}

impl LoraSet {
    pub fn new(adapters: Vec<(Shared, f32)>) -> LoraSet {
        let parts: Vec<Member> = adapters.into_iter().map(|(s, gain)| Member { adapter: s.adapter, gain, digest: s.digest }).collect();
        let mut h = Sha256::new();
        for p in &parts {
            h.update(p.digest);
            if !plant70(2) {
                h.update(p.gain.to_bits().to_le_bytes());
            }
        }
        let d: [u8; 32] = h.finalize().into();
        let key = u64::from_le_bytes(d[..8].try_into().expect("8 bytes")).max(1);
        LoraSet { parts, key }
    }

    /// The adapter of `path`, when this set has it (the pool shares it instead of loading it twice).
    pub fn find(&self, path: &Path) -> Option<Shared> {
        self.parts.iter().find(|p| p.adapter.path == path).map(|p| Shared { adapter: p.adapter.clone(), digest: p.digest })
    }

    /// Adds the branches of every adapter that touches `(layer, kind)` to `out`.
    #[inline]
    pub fn apply(&self, layer: usize, kind: Kind, xs: &[f32], n: usize, out: &mut [f32]) {
        for p in &self.parts {
            if let Some(m) = p.adapter.mat(layer, kind) {
                m.apply_gain(p.gain, xs, n, out);
            }
        }
    }

    /// Adds the branch of expert `e` (`which`: 0 gate, 1 up, 2 down) of every adapter that adapts it.
    #[inline]
    pub fn apply_expert(&self, layer: usize, e: usize, which: usize, xs: &[f32], n: usize, out: &mut [f32]) {
        for p in &self.parts {
            if let Some(m) = p.adapter.expert(layer, e, which) {
                m.apply_gain(p.gain, xs, n, out);
            }
        }
    }

    /// Adds the branch of the router of `layer` (the scores of the experts) of every adapter that adapts it.
    #[inline]
    pub fn apply_router(&self, layer: usize, xs: &[f32], n: usize, out: &mut [f32]) {
        for p in &self.parts {
            if let Some(m) = p.adapter.router(layer) {
                m.apply_gain(p.gain, xs, n, out);
            }
        }
    }

    pub fn memory_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.adapter.info.memory_bytes).sum()
    }
}

/// Planted bugs of the adapters chosen by the request: `BURITI_PLANT_A70_ADAPTERS=<n>`. 1 the key ignores the values of the adapter;
/// 2 the key ignores the scale; 3 the choice of a request stays for the next one; 4 the slot is chosen without looking at the adapters;
/// 5 the start shared between requests and 6 the saved conversation use the key of the settings; 7 the warm-up goes on over rows of
/// another set; 8 a row of a shared pass gets the adapters of the first row; 9 an unknown name is ignored; 10 a path is accepted as a
/// name; 11 a changed file is not read again; 12 llama-server is not told about the adapters that are off; 13 the copy of the other
/// conversation is taken back under the wrong set.
pub(crate) fn plant70(n: u32) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A70_ADAPTERS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

// ------------------------------------------------------------------ reading

struct Pair {
    base: String,
    a: TensorInfo,
    b: TensorInfo,
    ty_a: Dtype,
    ty_b: Dtype,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
}

struct Header {
    g: Gguf,
    arch: String,
    alpha: f32,
    pairs: Vec<Pair>,
    norms: usize,
    file_bytes: u64,
    memory_bytes: u64,
}

fn open(path: &Path) -> Result<(Gguf, u64), String> {
    let meta = std::fs::metadata(path).map_err(|e| coded("err_lora_unreadable", &[&e.to_string()], format!("Could not read the adapter file: {e}")))?;
    if !meta.is_file() {
        return Err(coded("err_lora_unreadable", &["not a file"], "Could not read the adapter file: not a file"));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(coded("err_lora_too_big", &[&(MAX_FILE_BYTES >> 20).to_string()], format!("The adapter is too large (limit: {} MB).", MAX_FILE_BYTES >> 20)));
    }
    let g = Gguf::open(path).map_err(|e| if crate::errcode::parse(&e).is_some() { e } else { coded("err_lora_truncated", &[], "The adapter file is truncated or corrupt.") })?;
    Ok((g, meta.len()))
}

fn dtype_name(t: &TensorInfo) -> String {
    match Gguf::dtype_of(t) {
        Some(d) => Dtype::NAMES[d as usize].to_string(),
        None => format!("type {}", t.ggml_type),
    }
}

/// `blk.<i>.<kind>.weight` -> (layer, kind)
fn parse_target(base: &str) -> Option<(usize, Kind)> {
    let rest = base.strip_prefix("blk.")?;
    let (i, rest) = rest.split_once('.')?;
    let layer: usize = i.parse().ok().filter(|l| *l < MAX_LAYERS)?;
    let kind = rest.strip_suffix(".weight")?;
    Some((layer, ALL_KINDS.iter().position(|k| *k == kind)?))
}

/// The checks that need only the adapter file.
fn read_header(path: &Path) -> Result<Header, String> {
    let (g, file_bytes) = open(path)?;
    let text = |k: &str| g.meta.get(k).and_then(Value::as_str).map(str::to_string);
    if text("general.type").as_deref() != Some("adapter") {
        return Err(coded("err_lora_not_adapter", &[], "This GGUF file is not a LoRA adapter (general.type is not \"adapter\")."));
    }
    let atype = text("adapter.type").unwrap_or_default();
    if atype != "lora" {
        return Err(coded("err_lora_not_lora", &[&atype], format!("This adapter is not of type LoRA (found: \"{atype}\"); only LoRA is supported.")));
    }
    if g.meta.contains_key("adapter.alora.invocation_tokens") {
        return Err(coded("err_lora_alora", &[], "Activated LoRA (aLoRA) adapters are not supported."));
    }
    let alpha = g.meta.get("adapter.lora.alpha").and_then(Value::as_f64).filter(|a| a.is_finite() && (0.0..=1e7).contains(a));
    let Some(alpha) = alpha else {
        return Err(coded("err_lora_no_alpha", &[], "The adapter has no valid LoRA alpha (adapter.lora.alpha)."));
    };
    let arch = text("general.architecture").unwrap_or_default();

    let mut names: Vec<&String> = g.tensors.keys().collect();
    names.sort();
    let mut norms = 0;
    let mut pairs: Vec<Pair> = Vec::new();
    let mut memory: u64 = 0;
    for name in names {
        if let Some(base) = name.strip_suffix(".lora_a") {
            let Some(b) = g.tensors.get(&format!("{base}.lora_b")) else {
                return Err(coded("err_lora_unpaired", &[name], format!("The adapter tensor {name} has no matching A/B pair.")));
            };
            let a = &g.tensors[name];
            let (ty_a, ty_b) = (Gguf::dtype_of(a), Gguf::dtype_of(b));
            for (t, nm, ty) in [(a, name.as_str(), ty_a), (b, &format!("{base}.lora_b"), ty_b)] {
                if !matches!(ty, Some(Dtype::F32 | Dtype::F16 | Dtype::BF16)) {
                    return Err(coded("err_lora_dtype", &[nm, &dtype_name(t)], format!("The adapter tensor {nm} has type {}; only F32, F16 and BF16 are supported.", dtype_name(t))));
                }
            }
            // A: dims [in, r]; B: dims [r, out]; the rank is shared
            let bad = || coded("err_lora_shape", &[base], format!("The adapter tensor {base} has an inconsistent shape for this model."));
            if a.dims.len() != 2 || b.dims.len() != 2 || a.dims[1] != b.dims[0] {
                return Err(bad());
            }
            let (in_dim, rank, out_dim) = (a.dims[0], a.dims[1], b.dims[1]);
            if rank == 0 || rank > MAX_RANK {
                return Err(coded("err_lora_rank", &[&rank.to_string(), &MAX_RANK.to_string()], format!("The adapter has rank {rank}; the supported range is 1 to {MAX_RANK}.")));
            }
            if in_dim == 0 || out_dim == 0 || in_dim > 1 << 20 || out_dim > 1 << 20 {
                return Err(bad());
            }
            memory = memory.saturating_add(((rank * in_dim + out_dim * rank) as u64) * 4);
            if memory > MAX_MEMORY_BYTES {
                return Err(coded("err_lora_too_big", &[&(MAX_MEMORY_BYTES >> 20).to_string()], format!("The adapter is too large (limit: {} MB).", MAX_MEMORY_BYTES >> 20)));
            }
            // the data must lie inside the file
            for (t, ty) in [(a, ty_a.unwrap()), (b, ty_b.unwrap())] {
                let n = t.dims.iter().try_fold(1usize, |p, d| p.checked_mul(*d));
                let end = n.and_then(|n| n.checked_mul(ty.block().1)).and_then(|n| n.checked_add(t.offset));
                if end.is_none_or(|e| e > g.mmap.len()) {
                    return Err(coded("err_lora_truncated", &[], "The adapter file is truncated or corrupt."));
                }
            }
            pairs.push(Pair { base: base.to_string(), a: a.clone(), b: b.clone(), ty_a: ty_a.unwrap(), ty_b: ty_b.unwrap(), rank, in_dim, out_dim });
        } else if name.ends_with(".lora_b") {
            let base = &name[..name.len() - 7];
            if !g.tensors.contains_key(&format!("{base}.lora_a")) {
                return Err(coded("err_lora_unpaired", &[name], format!("The adapter tensor {name} has no matching A/B pair.")));
            }
        } else if name.ends_with("_norm.weight") {
            norms += 1; // llama.cpp skips these too
        } else {
            return Err(coded("err_lora_tensor_name", &[name], format!("Unexpected tensor in the adapter: {name}.")));
        }
    }
    if pairs.is_empty() {
        return Err(coded("err_lora_empty", &[], "The adapter has no tensors to apply."));
    }
    Ok(Header { g, arch, alpha: alpha as f32, pairs, norms, file_bytes, memory_bytes: memory })
}

fn base_arch(base: &Gguf) -> String {
    base.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_string()
}

/// Checks against the base model. `own`: the checks of the own engine (supported architecture and matrices, shapes);
/// otherwise (llama.cpp applies it) only the architecture and the existence of the tensors.
fn check_base(h: &Header, base: &Gguf, own: bool) -> Result<usize, String> {
    let barch = base_arch(base);
    if barch != h.arch {
        return Err(coded("err_lora_arch", &[&h.arch, &barch], format!("The adapter is for the architecture \"{}\" but the model is \"{barch}\".", h.arch)));
    }
    if own && !OWN_ARCHS.contains(&barch.as_str()) {
        return Err(coded("err_lora_base_arch", &[&barch], format!("The own engine does not apply adapters to the architecture \"{barch}\" yet (supported: qwen2, qwen3, qwen3moe, olmoe, llama, gemma3, phi3, granite, smollm3). Use the llama.cpp engine.")));
    }
    let n_layer = base.meta.get(&format!("{barch}.block_count")).and_then(Value::as_u64).unwrap_or(0) as usize;
    for p in &h.pairs {
        let name = &p.base;
        let Some(t) = base.tensors.get(name) else {
            return Err(coded("err_lora_missing_tensor", &[name], format!("The model has no tensor {name}, which the adapter changes.")));
        };
        if !own {
            continue;
        }
        let Some((layer, _)) = parse_target(name) else {
            return Err(coded("err_lora_target", &[name], format!("The adapter changes {name}, which the own engine does not support (only the attention and feed-forward matrices of the layers).")));
        };
        if layer >= n_layer {
            return Err(coded("err_lora_missing_tensor", &[name], format!("The model has no tensor {name}, which the adapter changes.")));
        }
        if t.dims.len() != 2 || t.dims[0] != p.in_dim || t.dims[1] != p.out_dim {
            return Err(coded("err_lora_shape", &[name], format!("The adapter tensor {name} has an inconsistent shape for this model.")));
        }
    }
    Ok(n_layer)
}

fn info_of(h: &Header, n_layer: Option<usize>) -> Info {
    let mut kinds = [false; 8];
    let mut layers = std::collections::BTreeSet::new();
    let mut other: Vec<String> = Vec::new();
    for p in &h.pairs {
        match parse_target(&p.base) {
            Some((l, k)) => {
                kinds[k] = true;
                layers.insert(l);
            }
            None => other.push(p.base.clone()),
        }
    }
    let mut targets: Vec<String> = ALL_KINDS.iter().zip(kinds).filter(|(_, on)| *on).map(|(k, _)| k.to_string()).collect();
    targets.extend(other.into_iter().take(4));
    let (rank_min, rank_max) = (h.pairs.iter().map(|p| p.rank).min().unwrap_or(0), h.pairs.iter().map(|p| p.rank).max().unwrap_or(0));
    let mut warnings = Vec::new();
    if h.norms > 0 {
        warnings.push(Warn { code: "lora_w_norm", args: vec![h.norms.to_string()] });
    }
    if let Some(n) = n_layer.filter(|n| *n > 0 && layers.len() < *n) {
        warnings.push(Warn { code: "lora_w_partial", args: vec![layers.len().to_string(), n.to_string()] });
    }
    if rank_max > 128 {
        warnings.push(Warn { code: "lora_w_rank", args: vec![rank_max.to_string()] });
    }
    Info { arch: h.arch.clone(), alpha: h.alpha, rank_min, rank_max, tensors: h.pairs.len(), layers: layers.len(), targets, file_bytes: h.file_bytes, memory_bytes: h.memory_bytes, warnings }
}

/// Reads and checks an adapter file without a model: header, type, alpha, tensor names, types, shapes and size.
/// (What the llama.cpp engine needs; for it the architecture string is compared with `check_arch`.)
pub fn inspect(path: &Path) -> Result<Info, String> {
    if peft::is_peft(path) {
        return peft::inspect(path, None, true);
    }
    let h = read_header(path)?;
    Ok(info_of(&h, None))
}

/// `inspect` plus the comparison with a base model file. `own` selects the own engine's rules.
pub fn inspect_against(path: &Path, base: &Gguf, own: bool) -> Result<Info, String> {
    if peft::is_peft(path) {
        return peft::inspect(path, Some(base), own);
    }
    let h = read_header(path)?;
    let n = check_base(&h, base, own)?;
    Ok(info_of(&h, Some(n)))
}

fn read_values(g: &Gguf, t: &TensorInfo, ty: Dtype) -> Result<Vec<f32>, String> {
    let n: usize = t.dims.iter().product();
    let sz = ty.block().1;
    let raw = g.mmap.get(t.offset..t.offset + n * sz).ok_or_else(|| coded("err_lora_truncated", &[], "The adapter file is truncated or corrupt."))?;
    let v: Vec<f32> = match ty {
        Dtype::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Dtype::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        Dtype::BF16 => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        _ => unreachable!("checked in read_header"),
    };
    if v.iter().any(|x| !x.is_finite()) {
        return Err(coded("err_lora_nonfinite", &[], "The adapter contains values that are not finite numbers."));
    }
    Ok(v)
}

/// Loads an adapter for the own engine and checks it against `base` (the model's GGUF). `user_scale` is the user's scale.
/// The file is unmapped when this returns.
pub fn load(path: &Path, base: &Gguf, user_scale: f32) -> Result<Adapter, String> {
    let stamp = stamp(path); // before the read: a file that changes meanwhile is read again
    if peft::is_peft(path) {
        return peft::load(path, base, user_scale).map(|a| Adapter { stamp, ..a });
    }
    let h = read_header(path)?;
    let n_layer = check_base(&h, base, true)?;
    let info = info_of(&h, Some(n_layer));
    let mut layers: Vec<[Option<Mat>; 7]> = (0..n_layer).map(|_| Default::default()).collect();
    for p in &h.pairs {
        let (layer, kind) = parse_target(&p.base).expect("checked in check_base");
        let a = read_values(&h.g, &p.a, p.ty_a)?;
        let b = read_values(&h.g, &p.b, p.ty_b)?;
        // llama.cpp: scale = alpha ? user * alpha / rank : user
        let scale = if h.alpha != 0.0 { user_scale * h.alpha / p.rank as f32 } else { user_scale };
        let r = p.rank;
        // the parts of a fused matrix: (slot, first row of B, rows); the parts share A
        let parts: Vec<(Kind, usize, usize)> = if kind == FUSED_QKV {
            let (qd, kvd) = qkv_split(base, &h.arch).ok_or_else(|| coded("err_lora_shape", &[&p.base], format!("The adapter tensor {} has an inconsistent shape for this model.", p.base)))?;
            if p.out_dim != qd + 2 * kvd {
                return Err(coded("err_lora_shape", &[&p.base], format!("The adapter tensor {} has an inconsistent shape for this model.", p.base)));
            }
            #[cfg(test)]
            let swap = plant_a25() == 112;
            #[cfg(not(test))]
            let swap = false;
            if swap { vec![(Q, 0, qd), (K, qd + kvd, kvd), (V, qd, kvd)] } else { vec![(Q, 0, qd), (K, qd, kvd), (V, qd + kvd, kvd)] }
        } else if kind == UP && !base.tensors.contains_key(&format!("blk.{layer}.ffn_gate.weight")) {
            // a fused `[gate; up]` matrix (Phi-3): gate is the first half of the rows
            if p.out_dim % 2 != 0 {
                return Err(coded("err_lora_shape", &[&p.base], format!("The adapter tensor {} has an inconsistent shape for this model.", p.base)));
            }
            let ff = p.out_dim / 2;
            vec![(GATE, 0, ff), (UP, ff, ff)]
        } else {
            vec![(kind, 0, p.out_dim)]
        };
        for (slot, r0, n) in parts {
            layers[layer][slot] = Some(Mat { rank: r, in_dim: p.in_dim, out_dim: n, a: a.clone(), b: b[r0 * r..(r0 + n) * r].to_vec(), scale });
        }
    }
    Ok(Adapter { path: path.to_path_buf(), stamp, user_scale, info, layers, moe: Vec::new() })
}

/// Rows of the fused `attn_qkv` of a base model: (q rows, k or v rows), from its own metadata.
fn qkv_split(base: &Gguf, arch: &str) -> Option<(usize, usize)> {
    let get = |k: &str| base.meta.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|x| x as usize);
    let (nh, nkv) = (get("attention.head_count")?, get("attention.head_count_kv")?);
    let hd = get("attention.key_length").or_else(|| get("embedding_length").map(|d| d / nh.max(1)))?;
    Some((nh * hd, nkv * hd))
}

/// Test only: `BURITI_PLANT_A25_LORAARCH=<n>` plants bugs that the tests of `lora_arch_tests.rs` must catch (112: the loader cuts the
/// fused k and v parts the wrong way round).
#[cfg(test)]
fn plant_a25() -> u32 {
    std::env::var("BURITI_PLANT_A25_LORAARCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Opens a model file for the header-only checks of the routes (no tensor data is read).
pub fn open_base(path: &Path) -> Result<Gguf, String> {
    Gguf::open(path)
}

// ------------------------------------------------------------------ what the running engine applied

/// What the engine did with the adapters of the settings at its last start (for the card in the interface).
#[derive(Clone, Debug, Default)]
pub struct Live {
    /// "native" or "llama"
    pub engine: &'static str,
    /// the paths applied
    pub applied: Vec<String>,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

pub fn set_live(l: Option<Live>) {
    *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = l;
}

pub fn live() -> Option<Live> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Test only: the plant of the PEFT tests (`BURITI_PLANT_A44_PEFT`); the engine reads it where a bug can be planted in the MoE paths.
#[cfg(test)]
pub(crate) fn a44_plant() -> u32 {
    peft::plant()
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a44_plant() -> u32 {
    0
}

/// Valid path of an adapter setting: absolute, `.gguf` (llama.cpp format) or `.safetensors` (PEFT, own engine only), no NUL.
pub fn valid_path(p: &str) -> bool {
    !p.is_empty() && !p.contains('\0') && Path::new(p).is_absolute() && !crate::fsafe::is_non_local_spelling(p) && (p.to_ascii_lowercase().ends_with(".gguf") || p.to_ascii_lowercase().ends_with(".safetensors"))
}

/// Clamps a user scale to `0..=SCALE_MAX` (NaN becomes 1).
pub fn clamp_scale(s: f32) -> f32 {
    if s.is_nan() { 1.0 } else { s.clamp(0.0, SCALE_MAX) }
}
