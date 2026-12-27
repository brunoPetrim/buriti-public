//! Tiny-model fixtures and the equivalence tests of DESIGN 7(c) (owner: T3).
//!
//! One random tiny model (Hugging Face naming, values already rounded to what the file stores) is written two ways:
//! (1) as a Hugging Face / MLX folder (`config.json` + `model.safetensors`), which `arch::build_virtual_gguf` turns into
//! the virtual GGUF, and (2) as a REAL GGUF file by a writer of this file that uses GGUF names, its own permutation and
//! its own metadata list, written from the spec and not through `arch.rs`. The engine must then give BIT-IDENTICAL
//! logits and KV bytes for both, batch and token by token. Test code only.

use std::path::{Path, PathBuf};

use serde_json::{json, Value as J};

use super::safetensors::{write_safetensors, StDtype};
use super::testkit::{bf16_bytes, f16_bytes, f32_bytes, rand_f32, tmp_dir, TmpDir};
use super::testkit_mlx::{quantize_ref, QuantizedRef};
use crate::native::gguf::Value;

#[derive(Clone, Copy, Debug)]
pub struct TinySpec {
    pub arch: &'static str,
    pub layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub tie: bool,
    pub qk_norm: bool,
    pub qkv_bias: bool,
}

/// Qwen2-style: q/k/v biases, `head_dim = n_embd / n_head` (no `head_dim` key in the config), tied head.
pub fn spec_qwen2() -> TinySpec {
    TinySpec { arch: "qwen2", layers: 2, n_embd: 64, n_head: 4, n_kv: 2, head_dim: 16, n_ff: 128, vocab: 259, tie: true, qk_norm: false, qkv_bias: true }
}

/// Qwen3-style: q/k norm, explicit `head_dim` (32, not 64 / 4), tied head.
pub fn spec_qwen3() -> TinySpec {
    TinySpec { arch: "qwen3", layers: 2, n_embd: 64, n_head: 4, n_kv: 2, head_dim: 32, n_ff: 128, vocab: 259, tie: true, qk_norm: true, qkv_bias: false }
}

/// Llama-style: the Q/K row permutation applies; untied head.
pub fn spec_llama() -> TinySpec {
    TinySpec { arch: "llama", layers: 2, n_embd: 64, n_head: 4, n_kv: 2, head_dim: 16, n_ff: 128, vocab: 260, tie: false, qk_norm: false, qkv_bias: false }
}

/// Mistral: `model_type = "mistral"`, GGUF architecture `llama`.
pub fn spec_mistral() -> TinySpec {
    TinySpec { arch: "mistral", ..spec_llama() }
}

/// Options of a fixture that the contract's `TinySpec` does not carry.
#[derive(Clone, Debug)]
pub struct Extra {
    /// the dtype of the weights, norms and biases in the Hugging Face file (values are rounded to it)
    pub dtype: StDtype,
    pub rope: TinyRope,
    pub theta: f64,
    /// MLX: dtype of scales and biases
    pub sdt: StDtype,
    /// MLX: Hugging Face prefixes of linear modules that stay float (a module without `.scales`)
    pub float_linears: Vec<String>,
    /// MLX: bits of the quantized modules (2, 3, 4, 5, 6 or 8)
    pub bits: u32,
    /// MLX: modules (Hugging Face prefix, without `.weight`) quantized with another width than `bits` (a mixed folder)
    pub alt_bits: Vec<(String, u32)>,
}

/// The width of the module whose weight is `hf`.
fn bits_of(x: &Extra, hf: &str) -> u32 {
    let p = hf.trim_end_matches(".weight");
    x.alt_bits.iter().find(|(s, _)| s == p).map_or(x.bits, |a| a.1)
}

#[derive(Clone, Copy, Debug)]
pub enum TinyRope {
    None,
    Linear(f64),
    Llama3 { factor: f64, low: f64, high: f64, old_ctx: f64 },
}

impl Default for Extra {
    fn default() -> Self {
        Extra { dtype: StDtype::BF16, rope: TinyRope::None, theta: 10000.0, sdt: StDtype::F16, float_linears: Vec::new(), bits: 4, alt_bits: Vec::new() }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the weights
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Role {
    Plain,
    Q,
    K,
}

#[derive(Clone)]
struct T {
    hf: String,
    gguf: String,
    shape: Vec<usize>,
    vals: Vec<f32>,
    role: Role,
}

impl T {
    fn lin(&self) -> bool {
        self.shape.len() == 2
    }
}

pub fn round_to(dt: StDtype, v: f32) -> f32 {
    match dt {
        StDtype::BF16 => f32::from_bits(((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) << 16),
        StDtype::F16 => crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v)),
        _ => v,
    }
}

struct Gen {
    seed: u64,
    n: u64,
    vdt: StDtype,
    out: Vec<T>,
}

impl Gen {
    fn values(&mut self, n: usize, amp: f32, offset: f32) -> Vec<f32> {
        self.n += 1;
        let s = self.seed.wrapping_mul(7919).wrapping_add(self.n * 104729 + 1);
        rand_f32(s, n, amp).into_iter().map(|x| round_to(self.vdt, x + offset)).collect()
    }
    fn mat(&mut self, hf: String, gguf: &str, rows: usize, cols: usize, role: Role) {
        let vals = self.values(rows * cols, 1.5 / (cols as f32).sqrt() * 1.7, 0.0);
        self.out.push(T { hf, gguf: gguf.to_string(), shape: vec![rows, cols], vals, role });
    }
    fn norm(&mut self, hf: String, gguf: &str, len: usize) {
        let vals = self.values(len, 0.3, 1.0);
        self.out.push(T { hf, gguf: gguf.to_string(), shape: vec![len], vals, role: Role::Plain });
    }
    fn bias(&mut self, hf: String, gguf: &str, len: usize, role: Role) {
        let vals = self.values(len, 0.2, 0.0);
        self.out.push(T { hf, gguf: gguf.to_string(), shape: vec![len], vals, role });
    }
}

fn tensors(spec: &TinySpec, seed: u64, vdt: StDtype) -> Vec<T> {
    let mut g = Gen { seed, n: 0, vdt, out: Vec::new() };
    let (e, hd) = (spec.n_embd, spec.head_dim);
    let (qr, kr) = (spec.n_head * hd, spec.n_kv * hd);
    g.mat("model.embed_tokens.weight".into(), "token_embd.weight", spec.vocab, e, Role::Plain);
    for i in 0..spec.layers {
        let l = |s: &str| format!("model.layers.{i}.{s}");
        g.norm(l("input_layernorm.weight"), &format!("blk.{i}.attn_norm.weight"), e);
        g.norm(l("post_attention_layernorm.weight"), &format!("blk.{i}.ffn_norm.weight"), e);
        g.mat(l("self_attn.q_proj.weight"), &format!("blk.{i}.attn_q.weight"), qr, e, Role::Q);
        g.mat(l("self_attn.k_proj.weight"), &format!("blk.{i}.attn_k.weight"), kr, e, Role::K);
        g.mat(l("self_attn.v_proj.weight"), &format!("blk.{i}.attn_v.weight"), kr, e, Role::Plain);
        g.mat(l("self_attn.o_proj.weight"), &format!("blk.{i}.attn_output.weight"), e, qr, Role::Plain);
        g.mat(l("mlp.gate_proj.weight"), &format!("blk.{i}.ffn_gate.weight"), spec.n_ff, e, Role::Plain);
        g.mat(l("mlp.up_proj.weight"), &format!("blk.{i}.ffn_up.weight"), spec.n_ff, e, Role::Plain);
        g.mat(l("mlp.down_proj.weight"), &format!("blk.{i}.ffn_down.weight"), e, spec.n_ff, Role::Plain);
        if spec.qkv_bias {
            g.bias(l("self_attn.q_proj.bias"), &format!("blk.{i}.attn_q.bias"), qr, Role::Q);
            g.bias(l("self_attn.k_proj.bias"), &format!("blk.{i}.attn_k.bias"), kr, Role::K);
            g.bias(l("self_attn.v_proj.bias"), &format!("blk.{i}.attn_v.bias"), kr, Role::Plain);
        }
        if spec.qk_norm {
            g.norm(l("self_attn.q_norm.weight"), &format!("blk.{i}.attn_q_norm.weight"), hd);
            g.norm(l("self_attn.k_norm.weight"), &format!("blk.{i}.attn_k_norm.weight"), hd);
        }
    }
    g.norm("model.norm.weight".into(), "output_norm.weight", e);
    if !spec.tie {
        g.mat("lm_head.weight".into(), "output.weight", spec.vocab, e, Role::Plain);
    }
    g.out
}

fn gguf_arch(spec: &TinySpec) -> &'static str {
    match spec.arch {
        "mistral" | "llama" => "llama",
        "qwen3" => "qwen3",
        _ => "qwen2",
    }
}

fn llamaish(spec: &TinySpec) -> bool {
    gguf_arch(spec) == "llama"
}

fn head_dim_in_config(spec: &TinySpec) -> bool {
    gguf_arch(spec) != "qwen2"
}

// ---------------------------------------------------------------------------------------------------------------------
// the Hugging Face / MLX folder
// ---------------------------------------------------------------------------------------------------------------------

pub fn config_json(spec: &TinySpec, x: &Extra) -> J {
    let arch_name = match gguf_arch(spec) {
        "llama" if spec.arch == "mistral" => "MistralForCausalLM",
        "llama" => "LlamaForCausalLM",
        "qwen3" => "Qwen3ForCausalLM",
        _ => "Qwen2ForCausalLM",
    };
    let mut c = json!({
        "architectures": [arch_name], "model_type": spec.arch, "hidden_size": spec.n_embd, "intermediate_size": spec.n_ff,
        "num_hidden_layers": spec.layers, "num_attention_heads": spec.n_head, "num_key_value_heads": spec.n_kv,
        "vocab_size": spec.vocab, "rms_norm_eps": 1e-6, "rope_theta": x.theta, "max_position_embeddings": 512,
        "tie_word_embeddings": spec.tie,
    });
    if head_dim_in_config(spec) {
        c["head_dim"] = json!(spec.head_dim);
    }
    match x.rope {
        TinyRope::None => {}
        TinyRope::Linear(f) => c["rope_scaling"] = json!({"type": "linear", "factor": f}),
        TinyRope::Llama3 { factor, low, high, old_ctx } => {
            c["rope_scaling"] = json!({"rope_type": "llama3", "factor": factor, "low_freq_factor": low, "high_freq_factor": high, "original_max_position_embeddings": old_ctx})
        }
    }
    c
}

fn enc(dt: StDtype, vals: &[f32]) -> Vec<u8> {
    match dt {
        StDtype::BF16 => bf16_bytes(vals),
        StDtype::F16 => f16_bytes(vals),
        _ => f32_bytes(vals),
    }
}

/// A tensor as it is written to the safetensors file (the negative tests edit a list of these).
#[derive(Clone)]
pub struct RawT {
    pub name: String,
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

fn write_dir(dir: &Path, cfg: &J, raws: &[RawT], mlx: bool) {
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = raws.iter().map(|r| (r.name.as_str(), r.dtype, r.shape.as_slice(), r.data.as_slice())).collect();
    write_safetensors(&dir.join("model.safetensors"), &list, Some(if mlx { "mlx" } else { "pt" }));
}

fn float_raws(spec: &TinySpec, seed: u64, x: &Extra) -> Vec<RawT> {
    tensors(spec, seed, x.dtype).into_iter().map(|t| RawT { data: enc(x.dtype, &t.vals), name: t.hf, dtype: x.dtype, shape: t.shape }).collect()
}

/// A float folder in a temporary directory (removed when the guard drops), edited by the closures (negative tests).
pub fn float_dir_with(spec: &TinySpec, seed: u64, x: &Extra, edit_cfg: &dyn Fn(&mut J), edit_raws: &dyn Fn(&mut Vec<RawT>)) -> TmpDir {
    let d = tmp_dir("tiny-float");
    let mut cfg = config_json(spec, x);
    edit_cfg(&mut cfg);
    let mut raws = float_raws(spec, seed, x);
    edit_raws(&mut raws);
    write_dir(&d.path, &cfg, &raws, false);
    d
}

pub fn float_dir(spec: &TinySpec, seed: u64, x: &Extra) -> TmpDir {
    float_dir_with(spec, seed, x, &|_| {}, &|_| {})
}

/// The quantization of every linear module of the model, with the same inputs for the folder and for the GGUF twin.
struct QuantSet {
    group: usize,
    bits: u32,
    /// by hf name of the `.weight`
    q: Vec<(String, QuantizedRef)>,
}

fn quantize_all(ts: &[T], group: usize, x: &Extra) -> Result<QuantSet, String> {
    let mut q = Vec::new();
    for t in ts.iter().filter(|t| t.lin()) {
        let prefix = t.hf.trim_end_matches(".weight");
        if x.float_linears.iter().any(|f| f == prefix) {
            continue;
        }
        q.push((t.hf.clone(), quantize_ref(&t.vals, t.shape[0], t.shape[1], bits_of(x, &t.hf), group, x.sdt)?));
    }
    Ok(QuantSet { group, bits: x.bits, q })
}

fn mlx_cfg(spec: &TinySpec, x: &Extra, group: usize) -> J {
    let mut c = config_json(spec, x);
    c["quantization"] = json!({"group_size": group, "bits": x.bits});
    c
}

fn mlx_raws(spec: &TinySpec, seed: u64, x: &Extra, qs: &QuantSet) -> Vec<RawT> {
    let ts = tensors(spec, seed, x.sdt);
    let mut raws = Vec::new();
    for t in &ts {
        if let Some((_, q)) = qs.q.iter().find(|(n, _)| *n == t.hf) {
            let p = t.hf.trim_end_matches(".weight");
            let (rows, cols) = (t.shape[0], t.shape[1]);
            raws.push(RawT { name: t.hf.clone(), dtype: StDtype::U32, shape: vec![rows, cols * bits_of(x, &t.hf) as usize / 32], data: q.packed.clone() });
            raws.push(RawT { name: format!("{p}.scales"), dtype: x.sdt, shape: vec![rows, cols / qs.group], data: q.scales.clone() });
            raws.push(RawT { name: format!("{p}.biases"), dtype: x.sdt, shape: vec![rows, cols / qs.group], data: q.biases.clone() });
        } else {
            raws.push(RawT { name: t.hf.clone(), dtype: x.sdt, shape: t.shape.clone(), data: enc(x.sdt, &t.vals) });
        }
    }
    raws
}

pub fn mlx_dir_with(spec: &TinySpec, seed: u64, group: usize, x: &Extra, edit_cfg: &dyn Fn(&mut J), edit_raws: &dyn Fn(&mut Vec<RawT>)) -> Result<TmpDir, String> {
    let ts = tensors(spec, seed, x.sdt);
    let qs = quantize_all(&ts, group, x)?;
    let d = tmp_dir("tiny-mlx");
    let mut cfg = mlx_cfg(spec, x, group);
    edit_cfg(&mut cfg);
    let mut raws = mlx_raws(spec, seed, x, &qs);
    edit_raws(&mut raws);
    write_dir(&d.path, &cfg, &raws, true);
    Ok(d)
}

// ---------------------------------------------------------------------------------------------------------------------
// the real GGUF twin
// ---------------------------------------------------------------------------------------------------------------------

/// Permutation of the converter written from the OLD layout `[head][a in 0..2][b in 0..half]` to the new one
/// `[head][b][a]` (numpy `reshape(h, 2, half, ...).swapaxes(1, 2)`): `perm[new] = old`.
fn ref_perm(rows: usize, heads: usize) -> Vec<usize> {
    let per_head = rows / heads;
    let half = per_head / 2;
    let mut perm = vec![usize::MAX; rows];
    for h in 0..heads {
        for a in 0..2 {
            for b in 0..half {
                perm[h * per_head + b * 2 + a] = h * per_head + a * half + b;
            }
        }
    }
    assert!(perm.iter().all(|p| *p != usize::MAX));
    perm
}

fn role_perm(spec: &TinySpec, t: &T) -> Option<Vec<usize>> {
    if !llamaish(spec) {
        return None;
    }
    match t.role {
        Role::Q => Some(ref_perm(t.shape[0], spec.n_head)),
        Role::K => Some(ref_perm(t.shape[0], spec.n_kv)),
        Role::Plain => None,
    }
}

fn permute_vals(vals: &[f32], rows: usize, perm: &[usize]) -> Vec<f32> {
    let cols = vals.len() / rows;
    perm.iter().flat_map(|r| vals[r * cols..(r + 1) * cols].to_vec()).collect()
}

fn ggml_encode(ty: u32, vals: &[f32]) -> Vec<u8> {
    match ty {
        0 => f32_bytes(vals),
        1 => f16_bytes(vals),
        30 => bf16_bytes(vals),
        _ => panic!("twin type {ty}"),
    }
}

/// The metadata of the twin, listed by hand from the spec.
fn twin_meta(spec: &TinySpec, x: &Extra) -> Vec<(String, Value)> {
    let a = gguf_arch(spec);
    let k = |s: &str| format!("{a}.{s}");
    let u = |v: usize| Value::U(v as u64);
    let mut m = vec![
        ("general.architecture".to_string(), Value::S(a.to_string())),
        (k("block_count"), u(spec.layers)),
        (k("context_length"), u(512)),
        (k("embedding_length"), u(spec.n_embd)),
        (k("feed_forward_length"), u(spec.n_ff)),
        (k("attention.head_count"), u(spec.n_head)),
        (k("attention.head_count_kv"), u(spec.n_kv)),
        (k("attention.layer_norm_rms_epsilon"), Value::F(1e-6f32 as f64)),
        (k("rope.freq_base"), Value::F(x.theta as f32 as f64)),
    ];
    if head_dim_in_config(spec) {
        m.push((k("attention.key_length"), u(spec.head_dim)));
        m.push((k("attention.value_length"), u(spec.head_dim)));
    }
    if a == "llama" {
        m.push((k("rope.dimension_count"), u(spec.head_dim)));
    }
    if let TinyRope::Linear(f) = x.rope {
        m.push((k("rope.scaling.type"), Value::S("linear".into())));
        m.push((k("rope.scaling.factor"), Value::F(f as f32 as f64)));
    }
    m
}

type TwinTensor = (String, Vec<usize>, u32, Vec<u8>);

fn gguf_ty(v: &Value) -> u32 {
    match v {
        Value::U(x) if *x > u32::MAX as u64 => 10,
        Value::U(_) => 4,
        Value::I(_) => 5,
        Value::F(_) => 6,
        Value::B(_) => 7,
        Value::S(_) => 8,
        Value::A(_) | Value::N(_) => 9,
    }
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

fn put_val(b: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U(x) if *x > u32::MAX as u64 => b.extend(x.to_le_bytes()),
        Value::U(x) => b.extend((*x as u32).to_le_bytes()),
        Value::I(x) => b.extend((*x as i32).to_le_bytes()),
        Value::F(x) => b.extend((*x as f32).to_le_bytes()),
        Value::B(x) => b.push(*x as u8),
        Value::S(s) => put_str(b, s),
        Value::A(a) => {
            b.extend(a.first().map_or(8, gguf_ty).to_le_bytes());
            b.extend((a.len() as u64).to_le_bytes());
            a.iter().for_each(|e| put_val(b, e));
        }
        Value::N(n) => put_val(b, &Value::A(n.iter().collect())),
    }
}

/// A GGUF v3 file: metadata, tensor table, data aligned to 32 bytes.
pub fn write_gguf_file(path: &Path, meta: &[(String, Value)], tensors: &[TwinTensor]) {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        put_str(&mut b, k);
        b.extend(gguf_ty(v).to_le_bytes());
        put_val(&mut b, v);
    }
    let mut off = 0u64;
    for (name, dims, ty, data) in tensors {
        put_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend((*d as u64).to_le_bytes()));
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (data.len() as u64).div_ceil(32) * 32;
    }
    b.resize(b.len().div_ceil(32) * 32, 0);
    for (_, _, _, data) in tensors {
        b.extend(data);
        b.resize(b.len().div_ceil(32) * 32, 0);
    }
    std::fs::write(path, b).unwrap();
}

fn rope_freqs_tensor(spec: &TinySpec, x: &Extra) -> Option<TwinTensor> {
    match x.rope {
        // the formula itself is checked in `arch.rs` against an f64 reference and against a real converted GGUF; here the
        // point is the plumbing (name, dims, F32), so the twin uses the same function
        TinyRope::Llama3 { factor, low, high, old_ctx } if llamaish(spec) => {
            let v = super::arch::llama3_rope_freqs(x.theta, spec.head_dim, factor, low, high, old_ctx);
            Some(("rope_freqs.weight".into(), vec![v.len()], 0, f32_bytes(&v)))
        }
        _ => None,
    }
}

/// The twin of a float folder: weights in `ty` (0 F32, 1 F16, 30 BF16), everything 1-D in F32, no `output.weight` when tied.
/// `tok` is the `tokenizer.*` metadata (the same list the virtual side receives through `BuildOpts`).
pub fn write_float_twin(spec: &TinySpec, seed: u64, ty: u32, path: &Path, x: &Extra, tok: &[(String, Value)]) {
    let mut ts: Vec<TwinTensor> = Vec::new();
    for t in tensors(spec, seed, x.dtype) {
        let perm = role_perm(spec, &t);
        let vals = perm.as_ref().map_or_else(|| t.vals.clone(), |p| permute_vals(&t.vals, t.shape[0], p));
        if t.lin() {
            ts.push((t.gguf, vec![t.shape[1], t.shape[0]], ty, ggml_encode(ty, &vals)));
        } else {
            ts.push((t.gguf, vec![t.shape[0]], 0, f32_bytes(&vals)));
        }
    }
    ts.extend(rope_freqs_tensor(spec, x));
    let mut meta = twin_meta(spec, x);
    meta.extend(tok.iter().cloned());
    write_gguf_file(path, &meta, &ts);
}

/// Q4_1 bytes (`d f16 | m f16 | 16 bytes`, low nibble = element j, high nibble = element j + 16) from the SAME codes, scales
/// and biases the folder stores; `perm[r_out] = r_in` moves rows.
pub(crate) fn q4_1_twin(q: &QuantizedRef, rows: usize, cols: usize, group: usize, sdt: StDtype, perm: Option<&[usize]>) -> Vec<u8> {
    let gcols = cols / group;
    let half = |bytes: &[u8], i: usize| -> u16 {
        let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        match sdt {
            StDtype::F16 => raw,
            _ => crate::native::f16::f32_to_f16(f32::from_bits((raw as u32) << 16)),
        }
    };
    let mut out = Vec::new();
    for r_out in 0..rows {
        let r = perm.map_or(r_out, |p| p[r_out]);
        for blk in 0..cols / 32 {
            let gi = blk * 32 / group;
            out.extend(half(&q.scales, r * gcols + gi).to_le_bytes());
            out.extend(half(&q.biases, r * gcols + gi).to_le_bytes());
            for j in 0..16 {
                out.push(q.q[r * cols + blk * 32 + j] | (q.q[r * cols + blk * 32 + 16 + j] << 4));
            }
        }
    }
    out
}

/// Q5_1 bytes (`d f16 | m f16 | qh u32 | 16 bytes`) from the SAME codes, scales and biases: element e (0..32) has its fifth bit at
/// bit e of `qh`; its low four bits sit in the low nibble of byte e (e < 16) or the high nibble of byte e - 16.
fn q5_1_twin(q: &QuantizedRef, rows: usize, cols: usize, group: usize, sdt: StDtype, perm: Option<&[usize]>) -> Vec<u8> {
    let gcols = cols / group;
    let half = |bytes: &[u8], i: usize| -> u16 {
        let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        match sdt {
            StDtype::F16 => raw,
            _ => crate::native::f16::f32_to_f16(f32::from_bits((raw as u32) << 16)),
        }
    };
    let mut out = Vec::new();
    for r_out in 0..rows {
        let r = perm.map_or(r_out, |p| p[r_out]);
        for blk in 0..cols / 32 {
            let gi = blk * 32 / group;
            out.extend(half(&q.scales, r * gcols + gi).to_le_bytes());
            out.extend(half(&q.biases, r * gcols + gi).to_le_bytes());
            let code = |e: usize| q.q[r * cols + blk * 32 + e];
            let qh: u32 = (0..32).map(|e| (((code(e) >> 4) & 1) as u32) << e).sum();
            out.extend(qh.to_le_bytes());
            for byte in 0..16 {
                out.push((code(byte) & 15) | ((code(byte + 16) & 15) << 4));
            }
        }
    }
    out
}

/// Q8_0 bytes (`d f16 | 32 x i8`) of the dequantized values `scale * q + bias` (f64 product, cast to f32), written plainly and
/// independent of `mlx::requantize_q8_0`: amax / 127, `round(x / d)`; `perm[r_out] = r_in` moves rows.
pub(crate) fn q8_0_twin(q: &QuantizedRef, rows: usize, cols: usize, group: usize, sdt: StDtype, perm: Option<&[usize]>) -> Vec<u8> {
    let gcols = cols / group;
    let val = |bytes: &[u8], i: usize| -> f64 {
        let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        match sdt {
            StDtype::F16 => crate::native::quant::f16_to_f32(raw) as f64,
            _ => f32::from_bits((raw as u32) << 16) as f64,
        }
    };
    let mut out = Vec::new();
    for r_out in 0..rows {
        let r = perm.map_or(r_out, |p| p[r_out]);
        for blk in 0..cols / 32 {
            let gi = blk * 32 / group;
            let (sc, bi) = (val(&q.scales, r * gcols + gi), val(&q.biases, r * gcols + gi));
            let v: Vec<f32> = (0..32).map(|j| (sc * q.q[r * cols + blk * 32 + j] as f64 + bi) as f32).collect();
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend(crate::native::f16::f32_to_f16(d).to_le_bytes());
            out.extend(v.iter().map(|x| (x * id).round() as i8 as u8));
        }
    }
    out
}

/// The twin of an MLX folder: the quantized modules as Q4_1 (4-bit) or Q8_0 (8-bit) from the same `q/d/m`, the rest as the file stores them.
pub fn write_mlx_twin(spec: &TinySpec, seed: u64, group: usize, path: &Path, x: &Extra, tok: &[(String, Value)]) -> Result<(), String> {
    let ts = tensors(spec, seed, x.sdt);
    let qs = quantize_all(&ts, group, x)?;
    let float_ty = if x.sdt == StDtype::F16 { 1 } else { 30 };
    let mut out: Vec<TwinTensor> = Vec::new();
    for t in &ts {
        let perm = role_perm(spec, t);
        if let Some((_, q)) = qs.q.iter().find(|(n, _)| *n == t.hf) {
            let (ty, bytes) = match bits_of(x, &t.hf) {
                6 | 8 => (8, q8_0_twin(q, t.shape[0], t.shape[1], qs.group, x.sdt, perm.as_deref())),
                5 => (7, q5_1_twin(q, t.shape[0], t.shape[1], qs.group, x.sdt, perm.as_deref())),
                _ => (3, q4_1_twin(q, t.shape[0], t.shape[1], qs.group, x.sdt, perm.as_deref())),
            };
            out.push((t.gguf.clone(), vec![t.shape[1], t.shape[0]], ty, bytes));
            continue;
        }
        let vals = perm.as_ref().map_or_else(|| t.vals.clone(), |p| permute_vals(&t.vals, t.shape[0], p));
        if t.lin() {
            out.push((t.gguf.clone(), vec![t.shape[1], t.shape[0]], float_ty, ggml_encode(float_ty, &vals)));
        } else {
            out.push((t.gguf.clone(), vec![t.shape[0]], 0, f32_bytes(&vals)));
        }
    }
    out.extend(rope_freqs_tensor(spec, x));
    let mut meta = twin_meta(spec, x);
    meta.extend(tok.iter().cloned());
    write_gguf_file(path, &meta, &out);
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// the contract's three fixture functions
// ---------------------------------------------------------------------------------------------------------------------

/// A bf16 HF folder (config.json, model.safetensors) with random weights. The folder lives in the OS temp directory and is
/// NOT removed (it is a few hundred kB); the tests of this file use the guard-returning `float_dir` instead. No
/// `tokenizer.json`: pass `toy_tokenizer_meta` through `BuildOpts::tokenizer_meta`.
pub fn tiny_float_dir(spec: &TinySpec, seed: u64) -> PathBuf {
    let d = float_dir(spec, seed, &Extra::default());
    let p = d.path.clone();
    std::mem::forget(d);
    p
}

/// The same model as an MLX folder (4-bit, `group`), through `testkit_mlx::quantize_ref` (panics while T2's reference
/// quantizer is not merged).
pub fn tiny_mlx_dir(spec: &TinySpec, seed: u64, group: usize) -> PathBuf {
    let d = mlx_dir_with(spec, seed, group, &Extra::default(), &|_| {}, &|_| {}).expect("quantize_ref");
    let p = d.path.clone();
    std::mem::forget(d);
    p
}

/// The REAL-GGUF twin of `tiny_float_dir` (`ty` 0, 1 or 30) or, for `ty == 3`, of `tiny_mlx_dir(spec, seed, 32)`, written
/// by this file's own GGUF writer. Tokenizer metadata is `toy_tokenizer_meta(spec)`.
pub fn same_model_as_gguf(spec: &TinySpec, seed: u64, ty: u32, path: &Path) {
    let tok = toy_tokenizer_meta(spec);
    if ty == 3 {
        write_mlx_twin(spec, seed, 32, path, &Extra::default(), &tok).expect("quantize_ref");
    } else {
        write_float_twin(spec, seed, ty, path, &Extra::default(), &tok);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the toy tokenizer metadata (what `tokenizer::tokenizer_meta` would deliver), for both sides
// ---------------------------------------------------------------------------------------------------------------------

fn ctrl_tokens(spec: &TinySpec) -> &'static [&'static str] {
    if llamaish(spec) {
        &["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
    } else {
        &["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    }
}

/// `n` tokens (`256 + control tokens <= n <= spec.vocab`): the 256 byte tokens, the control tokens, then plain extras.
pub fn toy_meta_n(spec: &TinySpec, n: usize) -> Vec<(String, Value)> {
    let ctrl = ctrl_tokens(spec);
    assert!(n >= 256 + ctrl.len(), "a toy vocabulary needs the 256 bytes and the control tokens");
    let mut tokens = Vec::new();
    let mut extra = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap() } else { extra += 1; char::from_u32(255 + extra).unwrap() }.to_string());
    }
    let mut types = vec![1i64; 256];
    for c in ctrl {
        tokens.push(c.to_string());
        types.push(3);
    }
    while tokens.len() < n {
        tokens.push(format!("extra{}", tokens.len()));
        types.push(1);
    }
    let llama = llamaish(spec);
    vec![
        ("tokenizer.ggml.model".into(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::S(if llama { "llama-bpe" } else { "qwen2" }.into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens.into_iter().map(Value::S).collect())),
        ("tokenizer.ggml.merges".into(), Value::A(vec![Value::S("z z".into())])),
        ("tokenizer.ggml.token_type".into(), Value::A(types.into_iter().map(Value::I).collect())),
        ("tokenizer.ggml.bos_token_id".into(), Value::U(256)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U(if llama { 259 } else { 257 })),
        ("tokenizer.ggml.add_bos_token".into(), Value::B(llama)),
    ]
}

pub fn toy_tokenizer_meta(spec: &TinySpec) -> Vec<(String, Value)> {
    toy_meta_n(spec, spec.vocab)
}

/// What the converter writes for a vocabulary shorter than `vocab_size`: `[PAD<id>]` entries of type 5 (written here by hand).
pub fn padded_meta(mut meta: Vec<(String, Value)>, vocab: usize) -> Vec<(String, Value)> {
    for (k, v) in meta.iter_mut() {
        if let Value::A(a) = v {
            let n = a.len();
            if k == "tokenizer.ggml.tokens" {
                a.extend((n..vocab).map(|i| Value::S(format!("[PAD{i}]"))));
            } else if k == "tokenizer.ggml.token_type" {
                a.extend((n..vocab).map(|_| Value::I(5)));
            }
        }
    }
    meta
}

// ---------------------------------------------------------------------------------------------------------------------
// running and comparing
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod run {
    use crate::native::gguf::Gguf;
    use crate::native::model::Model;

    pub struct Out {
        pub logits: Vec<u32>,
        pub kv: Vec<u16>,
    }

    pub fn prompt() -> Vec<u32> {
        (0..37u32).map(|i| 4 + (i * 7 + 3) % 250).collect()
    }

    fn collect(m: &Model, s: &crate::native::model::Session, n: usize) -> Out {
        let (k, v) = s.kv();
        let w = n * m.cfg.n_kv * m.cfg.head_dim;
        let mut kv = Vec::new();
        for l in 0..m.cfg.n_layer {
            kv.extend_from_slice(&k[l][..w]);
            kv.extend_from_slice(&v[l][..w]);
        }
        Out { logits: s.logits.iter().map(|x| x.to_bits()).collect(), kv }
    }

    pub fn batch(m: &Model, toks: &[u32]) -> Out {
        let mut s = m.new_session(128);
        m.forward_batch(&mut s, toks, 0, true);
        collect(m, &s, toks.len())
    }

    pub fn each(m: &Model, toks: &[u32]) -> Out {
        let mut s = m.new_session(128);
        for (i, t) in toks.iter().enumerate() {
            m.forward(&mut s, *t, i, i + 1 == toks.len());
        }
        collect(m, &s, toks.len())
    }

    pub fn same(a: &Out, b: &Out, what: &str) -> Result<(), String> {
        if a.logits.len() != b.logits.len() || a.kv.len() != b.kv.len() {
            return Err(format!("{what}: different sizes"));
        }
        if let Some(i) = a.logits.iter().zip(&b.logits).position(|(x, y)| x != y) {
            return Err(format!("{what}: logits differ at {i}: {} vs {}", f32::from_bits(a.logits[i]), f32::from_bits(b.logits[i])));
        }
        if let Some(i) = a.kv.iter().zip(&b.kv).position(|(x, y)| x != y) {
            return Err(format!("{what}: KV bytes differ at {i}"));
        }
        Ok(())
    }

    fn tensor_len(g: &Gguf, name: &str) -> Option<usize> {
        let t = g.tensors.get(name)?;
        let (be, bb) = Gguf::dtype_of(t)?.block();
        Some(t.dims[0] / be * bb * t.dims[1..].iter().product::<usize>())
    }

    /// Same metadata keys with equal values, same tensors (dims, type, BYTES).
    pub fn same_gguf(a: &Gguf, b: &Gguf) -> Result<(), String> {
        for (x, y, side) in [(a, b, "virtual"), (b, a, "twin")] {
            for (k, v) in &x.meta {
                match y.meta.get(k) {
                    None => return Err(format!("meta key {k} only in the {side}")),
                    Some(w) if format!("{v:?}") != format!("{w:?}") => return Err(format!("meta {k} differs: {v:?} vs {w:?}")),
                    _ => {}
                }
            }
            for name in x.tensors.keys() {
                if !y.tensors.contains_key(name) {
                    return Err(format!("tensor {name} only in the {side}"));
                }
            }
        }
        for (name, ta) in &a.tensors {
            let tb = &b.tensors[name];
            if ta.dims != tb.dims || ta.ggml_type != tb.ggml_type {
                return Err(format!("tensor {name}: {:?}/{} vs {:?}/{}", ta.dims, ta.ggml_type, tb.dims, tb.ggml_type));
            }
            let n = tensor_len(a, name).ok_or_else(|| format!("{name}: unknown type"))?;
            let (xa, xb) = (a.mmap.get(ta.offset..ta.offset + n), b.mmap.get(tb.offset..tb.offset + n));
            if xa.is_none() || xa != xb {
                return Err(format!("tensor {name}: bytes differ"));
            }
        }
        Ok(())
    }

    pub fn model_of(g: Gguf, repack: bool) -> Result<Model, String> {
        Model::from_gguf(g, repack)
    }
}

#[cfg(test)]
mod tests {
    use super::run::{batch, each, model_of, prompt, same, same_gguf};
    use super::*;
    use crate::errcode::code_of;
    use crate::hfmodel::arch::{build_virtual_gguf, BuildOpts, FAULT};
    use crate::native::gguf::{Dtype, Gguf};
    use crate::native::model::Model;

    fn code(e: &str) -> String {
        code_of(e).unwrap_or_else(|| format!("(uncoded) {e}"))
    }

    fn with_fault<R>(n: u8, f: impl FnOnce() -> R) -> R {
        FAULT.with(|c| c.set(n));
        let r = f();
        FAULT.with(|c| c.set(0));
        r
    }

    /// A temporary folder (removed when the guard drops) and the path of the twin file inside it.
    fn twin_path(tag: &str) -> (TmpDir, PathBuf) {
        let d = tmp_dir(tag);
        let p = d.path.join("twin.gguf");
        (d, p)
    }

    fn opts(spec: &TinySpec, float_as: Option<Dtype>) -> BuildOpts {
        BuildOpts { float_as, tokenizer_meta: Some(toy_tokenizer_meta(spec)), ..Default::default() }
    }

    /// Folder vs twin: same GGUF content first, then the same engine output (batch and token by token).
    fn check_float(spec: &TinySpec, x: &Extra, float_as: Option<Dtype>, twin_ty: u32) -> Result<(), String> {
        let dir = float_dir(spec, 11, x);
        let virt = build_virtual_gguf(&dir.path, &opts(spec, float_as))?;
        let (_guard, path) = twin_path("twin-float");
        write_float_twin(spec, 11, twin_ty, &path, x, &toy_tokenizer_meta(spec));
        let real = Gguf::open(&path)?;
        same_gguf(&virt, &real)?;
        let (mv, mr) = (model_of(virt, false)?, Model::load_with(&path, false)?);
        let toks = prompt();
        same(&batch(&mv, &toks), &batch(&mr, &toks), "batch")?;
        same(&each(&mv, &toks), &each(&mr, &toks), "token by token")?;
        // the strict principle of the engine on the virtual model itself
        same(&batch(&mv, &toks), &each(&mv, &toks), "virtual batch vs token by token")?;
        Ok(())
    }

    fn all_specs() -> Vec<TinySpec> {
        let mut v = Vec::new();
        for s in [spec_qwen2(), spec_qwen3(), spec_llama(), spec_mistral()] {
            v.push(TinySpec { tie: true, ..s });
            v.push(TinySpec { tie: false, ..s });
        }
        v
    }

    #[test]
    fn float_folders_equal_their_gguf_twin_bit_for_bit() {
        for spec in all_specs() {
            check_float(&spec, &Extra::default(), None, 30).unwrap_or_else(|e| panic!("{spec:?}: {e}"));
        }
        // f16 and f32 files keep their type
        for (dt, ty) in [(StDtype::F16, 1), (StDtype::F32, 0)] {
            for spec in [spec_qwen3(), spec_llama()] {
                check_float(&spec, &Extra { dtype: dt, ..Extra::default() }, None, ty).unwrap_or_else(|e| panic!("{dt:?} {spec:?}: {e}"));
            }
        }
    }

    #[test]
    fn float_as_f16_gives_what_the_converter_writes_for_f16() {
        // a bf16 folder converted to F16 by `float_as` equals the F16 twin of the same (bf16-representable) values
        for spec in [spec_qwen2(), spec_qwen3(), spec_llama()] {
            check_float(&spec, &Extra::default(), Some(Dtype::F16), 1).unwrap_or_else(|e| panic!("{spec:?}: {e}"));
            check_float(&spec, &Extra::default(), Some(Dtype::F32), 0).unwrap_or_else(|e| panic!("f32 {spec:?}: {e}"));
        }
    }

    #[test]
    fn biases_on_a_llama_are_permuted_with_their_rows() {
        let spec = TinySpec { qkv_bias: true, ..spec_llama() };
        check_float(&spec, &Extra::default(), None, 30).unwrap();
    }

    #[test]
    fn rope_scaling_reaches_the_engine() {
        let l3 = TinyRope::Llama3 { factor: 8.0, low: 1.0, high: 4.0, old_ctx: 8192.0 };
        for spec in [spec_llama(), spec_mistral()] {
            let x = Extra { rope: l3, ..Extra::default() };
            check_float(&spec, &x, None, 30).unwrap_or_else(|e| panic!("llama3 {spec:?}: {e}"));
            // the tensor is there, with the right shape
            let dir = float_dir(&spec, 11, &x);
            let g = build_virtual_gguf(&dir.path, &opts(&spec, None)).unwrap();
            let t = &g.tensors["rope_freqs.weight"];
            assert_eq!((t.dims.clone(), t.ggml_type), (vec![spec.head_dim / 2], 0));
        }
        for spec in [spec_qwen2(), spec_llama()] {
            let x = Extra { rope: TinyRope::Linear(4.0), ..Extra::default() };
            check_float(&spec, &x, None, 30).unwrap_or_else(|e| panic!("linear {spec:?}: {e}"));
        }
        // and the scaling changes the model (so the equality above is not vacuous)
        let spec = spec_llama();
        let plain = {
            let d = float_dir(&spec, 11, &Extra::default());
            model_of(build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap(), false).unwrap()
        };
        let scaled = {
            let d = float_dir(&spec, 11, &Extra { rope: l3, ..Extra::default() });
            model_of(build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap(), false).unwrap()
        };
        assert!(same(&batch(&plain, &prompt()), &batch(&scaled, &prompt()), "x").is_err());
    }

    #[test]
    fn a_tied_head_writes_no_output_weight_and_an_untied_one_does() {
        for spec in all_specs() {
            let d = float_dir(&spec, 3, &Extra::default());
            let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
            assert_eq!(g.tensors.contains_key("output.weight"), !spec.tie, "{spec:?}");
            assert!(g.tensors.contains_key("token_embd.weight"));
            // bf16 stays bf16, the 1-D tensors are F32
            assert_eq!(g.tensors["blk.0.attn_q.weight"].ggml_type, Dtype::BF16.ggml_id());
            assert_eq!(g.tensors["blk.0.attn_norm.weight"].ggml_type, Dtype::F32.ggml_id());
            assert_eq!(g.tensors["output_norm.weight"].dims, vec![spec.n_embd]);
            assert_eq!(g.tensors["blk.1.ffn_down.weight"].dims, vec![spec.n_ff, spec.n_embd]);
            assert_eq!(g.tensors["blk.0.attn_k.weight"].dims, vec![spec.n_embd, spec.n_kv * spec.head_dim]);
        }
        // a config without the flag decides by the presence of lm_head.weight
        for tie in [true, false] {
            let spec = TinySpec { tie, ..spec_llama() };
            let d = float_dir_with(&spec, 3, &Extra::default(), &|c| { c.as_object_mut().unwrap().remove("tie_word_embeddings"); }, &|_| {});
            let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
            assert_eq!(g.tensors.contains_key("output.weight"), !tie);
        }
        // a tied config wins over a leftover lm_head.weight
        let spec = TinySpec { tie: false, ..spec_llama() };
        let d = float_dir_with(&spec, 3, &Extra::default(), &|c| c["tie_word_embeddings"] = json!(true), &|_| {});
        let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
        assert!(!g.tensors.contains_key("output.weight"));
    }

    // ---- teeth: a planted bug must make the equivalence checks fail ------------------------------------------------

    #[test]
    fn teeth_inverse_permutation() {
        for spec in [spec_llama(), spec_mistral()] {
            assert!(check_float(&spec, &Extra::default(), None, 30).is_ok());
            let e = with_fault(1, || check_float(&spec, &Extra::default(), None, 30)).expect_err("the inverse permutation must be caught");
            assert!(e.contains("differ") || e.contains("bytes"), "{e}");
        }
        // qwen is not permuted: the same bug changes nothing there
        assert!(with_fault(1, || check_float(&spec_qwen3(), &Extra::default(), None, 30)).is_ok());
    }

    #[test]
    fn teeth_untied_head_dropped_and_tied_head_written() {
        let untied = TinySpec { tie: false, ..spec_qwen3() };
        let e = with_fault(2, || check_float(&untied, &Extra::default(), None, 30)).expect_err("a dropped output.weight must be caught");
        assert!(e.contains("output.weight"), "{e}");
        let tied = TinySpec { tie: true, ..spec_qwen3() };
        let e = with_fault(3, || check_float(&tied, &Extra::default(), None, 30)).expect_err("an output.weight written for a tied head must be caught");
        assert!(e.contains("output.weight"), "{e}");
    }

    #[test]
    fn teeth_forgotten_bias_permutation() {
        let spec = TinySpec { qkv_bias: true, ..spec_llama() };
        let e = with_fault(6, || check_float(&spec, &Extra::default(), None, 30)).expect_err("an unpermuted bias must be caught");
        assert!(e.contains("differ") || e.contains("bytes"), "{e}");
    }

    #[test]
    fn teeth_rope_freqs_smooth_band() {
        let spec = spec_llama();
        let x = Extra { rope: TinyRope::Llama3 { factor: 8.0, low: 1.0, high: 4.0, old_ctx: 8192.0 }, ..Extra::default() };
        // with theta 10000 and a head of 16 the eight frequencies fall in all three bands (6 plain, 1 smooth, 1 scaled): the
        // twin uses the same function, so a wrong band is caught by the TENSOR written to the folder's model only through a
        // reference; here the check is that the fault changes the engine output against an unfaulted build
        let good = {
            let d = float_dir(&spec, 11, &x);
            model_of(build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap(), false).unwrap()
        };
        let bad = with_fault(5, || {
            let d = float_dir(&spec, 11, &x);
            model_of(build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap(), false).unwrap()
        });
        assert!(same(&batch(&good, &prompt()), &batch(&bad, &prompt()), "rope").is_err(), "the smooth band is visible in the engine output");
    }

    #[test]
    fn teeth_vocab_padding() {
        let spec = TinySpec { vocab: 270, ..spec_llama() };
        let short = spec.vocab - 3;
        let x = Extra::default();
        let run = || -> Result<(), String> {
            let dir = float_dir(&spec, 11, &x);
            let hook = toy_meta_n(&spec, short);
            let virt = build_virtual_gguf(&dir.path, &BuildOpts { tokenizer_meta: Some(hook.clone()), ..Default::default() })?;
            let (_guard, path) = twin_path("twin-pad");
            write_float_twin(&spec, 11, 30, &path, &x, &padded_meta(hook, spec.vocab));
            let real = Gguf::open(&path)?;
            same_gguf(&virt, &real)?;
            let (mv, mr) = (model_of(virt, false)?, Model::load_with(&path, false)?);
            assert_eq!(mv.cfg.n_vocab, spec.vocab);
            same(&batch(&mv, &prompt()), &batch(&mr, &prompt()), "padded vocab")
        };
        run().unwrap();
        let e = with_fault(4, run).expect_err("a missing padding must be caught");
        assert!(e.contains("tokenizer.ggml.tokens") || e.contains("differ"), "{e}");
        // more tokens than the embedding rows is refused
        let dir = float_dir(&spec, 11, &x);
        let over = toy_meta_n(&TinySpec { vocab: spec.vocab + 5, ..spec }, spec.vocab + 5);
        let e = build_virtual_gguf(&dir.path, &BuildOpts { tokenizer_meta: Some(over), ..Default::default() }).err().unwrap();
        assert_eq!(code(&e), "err_hf_config");
    }

    // ---- budgets, meta_only, refusals ---------------------------------------------------------------------------------

    #[test]
    fn meta_only_reads_no_weights_and_max_bytes_refuses() {
        let spec = spec_qwen3();
        let d = float_dir(&spec, 5, &Extra::default());
        let full = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
        let meta = build_virtual_gguf(&d.path, &BuildOpts { meta_only: true, ..Default::default() }).unwrap();
        assert!(meta.tensors.is_empty() && meta.mmap.is_empty());
        for k in ["qwen3.block_count", "qwen3.attention.head_count_kv", "qwen3.attention.key_length", "general.architecture", "qwen3.context_length"] {
            assert_eq!(format!("{:?}", meta.meta[k]), format!("{:?}", full.meta[k]), "{k}");
        }
        assert!(!meta.meta.keys().any(|k| k.starts_with("tokenizer.")));
        // a folder with a config and NO weights still answers (fit.rs asks before anything is downloaded)
        let only_cfg = tmp_dir("cfg-only");
        std::fs::write(only_cfg.path.join("config.json"), serde_json::to_vec(&config_json(&spec, &Extra::default())).unwrap()).unwrap();
        assert!(build_virtual_gguf(&only_cfg.path, &BuildOpts { meta_only: true, ..Default::default() }).is_ok());
        assert_eq!(code(&build_virtual_gguf(&only_cfg.path, &opts(&spec, None)).err().unwrap()), "err_mlx_incomplete");
        // the memory budget
        let total: u64 = full.mmap.len() as u64;
        let ok = build_virtual_gguf(&d.path, &BuildOpts { max_bytes: Some(total + 4096), tokenizer_meta: Some(toy_tokenizer_meta(&spec)), ..Default::default() });
        assert!(ok.is_ok());
        let e = build_virtual_gguf(&d.path, &BuildOpts { max_bytes: Some(total / 2), tokenizer_meta: Some(toy_tokenizer_meta(&spec)), ..Default::default() }).err().unwrap();
        assert_eq!(code(&e), "err_hf_config");
        // an impossible float_as
        let e = build_virtual_gguf(&d.path, &BuildOpts { float_as: Some(Dtype::Q4_0), tokenizer_meta: Some(toy_tokenizer_meta(&spec)), ..Default::default() }).err().unwrap();
        assert_eq!(code(&e), "err_hf_config");
    }

    fn expect_err(spec: &TinySpec, cfg: &dyn Fn(&mut J), raws: &dyn Fn(&mut Vec<RawT>), want: &str, what: &str) {
        let d = float_dir_with(spec, 5, &Extra::default(), cfg, raws);
        match build_virtual_gguf(&d.path, &opts(spec, None)) {
            Ok(_) => panic!("{what}: accepted"),
            Err(e) => assert_eq!(code(&e), want, "{what}: {e}"),
        }
    }

    fn drop_tensor(name: &'static str) -> impl Fn(&mut Vec<RawT>) {
        move |r: &mut Vec<RawT>| r.retain(|t| t.name != name)
    }

    #[test]
    fn every_refusal_gives_its_code() {
        let none: &dyn Fn(&mut J) = &|_| {};
        let nr: &dyn Fn(&mut Vec<RawT>) = &|_| {};
        let q3 = spec_qwen3();
        let ll = spec_llama();
        // missing tensors
        for (spec, name) in [
            (q3, "model.layers.1.mlp.up_proj.weight"),
            (q3, "model.norm.weight"),
            (q3, "model.embed_tokens.weight"),
            (q3, "model.layers.0.self_attn.q_norm.weight"),
            (q3, "model.layers.0.input_layernorm.weight"),
            (ll, "lm_head.weight"),
            (ll, "model.layers.0.self_attn.k_proj.weight"),
        ] {
            expect_err(&spec, none, &drop_tensor(name), "err_hf_config", name);
        }
        // wrong shapes (the byte count is kept so the safetensors reader itself accepts the file)
        let reshape = |name: &'static str, shape: Vec<usize>| move |r: &mut Vec<RawT>| r.iter_mut().filter(|t| t.name == name).for_each(|t| t.shape = shape.clone());
        expect_err(&q3, none, &reshape("model.layers.0.self_attn.q_proj.weight", vec![64, 128]), "err_hf_config", "transposed q_proj");
        expect_err(&q3, none, &reshape("model.layers.0.input_layernorm.weight", vec![8, 8]), "err_hf_config", "2-D norm");
        expect_err(&q3, none, &reshape("model.embed_tokens.weight", vec![64, 259]), "err_hf_config", "transposed embedding");
        // dtype the engine cannot read as weights
        let retype = |name: &'static str, dt: StDtype| move |r: &mut Vec<RawT>| r.iter_mut().filter(|t| t.name == name).for_each(|t| t.dtype = dt);
        expect_err(&q3, none, &retype("model.layers.0.mlp.up_proj.weight", StDtype::Other), "err_st_dtype", "an fp8-like weight");
        expect_err(&q3, none, &retype("model.layers.0.input_layernorm.weight", StDtype::Other), "err_st_dtype", "an fp8-like norm");
        // biases the engine has no slot for
        let add = |name: &'static str, len: usize| move |r: &mut Vec<RawT>| r.push(RawT { name: name.into(), dtype: StDtype::BF16, shape: vec![len], data: vec![0; len * 2] });
        expect_err(&q3, none, &add("model.layers.0.self_attn.o_proj.bias", 64), "err_hf_config", "o_proj bias");
        expect_err(&q3, none, &add("model.layers.1.mlp.down_proj.bias", 64), "err_hf_config", "mlp bias");
        // config problems
        expect_err(&q3, &|c| c["model_type"] = json!("gemma3"), nr, "err_hf_arch", "gemma");
        expect_err(&q3, &|c| c["architectures"] = json!(["Qwen3MoeForCausalLM"]), nr, "err_hf_arch", "moe");
        expect_err(&ll, &|c| c["rope_scaling"] = json!({"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":4096}), nr, "err_hf_rope", "yarn");
        expect_err(&ll, &|c| c["rope_scaling"] = json!({"type":"longrope"}), nr, "err_hf_rope", "longrope");
        expect_err(&ll, &|c| c["rope_scaling"] = json!({"rope_type":"dynamic","factor":2.0}), nr, "err_hf_rope", "dynamic");
        expect_err(&ll, &|c| c["rope_scaling"] = json!({"rope_type":"su"}), nr, "err_hf_rope", "su");
        expect_err(&ll, &|c| c["rope_scaling"] = json!({"rope_type":"???"}), nr, "err_hf_rope", "unknown");
        expect_err(&q3, &|c| c["num_hidden_layers"] = json!(3), nr, "err_hf_config", "more layers than tensors");
        expect_err(&q3, &|c| c["vocab_size"] = json!(300), nr, "err_hf_config", "vocab_size larger than the embedding");
        expect_err(&q3, &|c| c["hidden_size"] = json!(0), nr, "err_hf_config", "zero width");
        expect_err(&q3, &|c| { c.as_object_mut().unwrap().remove("num_attention_heads"); }, nr, "err_hf_config", "no heads");
        expect_err(&q3, &|c| c["quantization_config"] = json!({"quant_method":"gptq","bits":4}), nr, "err_hf_config", "gptq");
        expect_err(&q3, &|c| c["quantization"] = json!({"mode":"mxfp4","group_size":32,"bits":4}), nr, "err_mlx_mode", "mxfp4");
        // a head that cannot be permuted for the adjacent-pair RoPE (3 rows per head)
        expect_err(&ll, &|c| c["head_dim"] = json!(6), nr, "err_hf_config", "head_dim of 6 does not match the tensors");
    }

    #[test]
    fn unreadable_folders_are_coded() {
        let d = tmp_dir("empty");
        assert_eq!(code(&build_virtual_gguf(&d.path, &BuildOpts::default()).err().unwrap()), "err_mlx_incomplete");
        std::fs::write(d.path.join("config.json"), b"{ not json").unwrap();
        assert_eq!(code(&build_virtual_gguf(&d.path, &BuildOpts::default()).err().unwrap()), "err_hf_config");
        std::fs::write(d.path.join("config.json"), b"[1,2,3]").unwrap();
        assert_eq!(code(&build_virtual_gguf(&d.path, &BuildOpts::default()).err().unwrap()), "err_hf_config");
        std::fs::write(d.path.join("config.json"), serde_json::to_vec(&config_json(&spec_qwen3(), &Extra::default())).unwrap()).unwrap();
        assert_eq!(code(&build_virtual_gguf(&d.path, &BuildOpts::default()).err().unwrap()), "err_mlx_incomplete", "config but no safetensors");
        assert_eq!(code(&build_virtual_gguf(&d.path.join("nope"), &BuildOpts::default()).err().unwrap()), "err_mlx_incomplete");
    }

    #[test]
    fn corrupted_configs_never_panic() {
        let spec = spec_llama();
        let good = serde_json::to_vec_pretty(&config_json(&spec, &Extra { rope: TinyRope::Llama3 { factor: 8.0, low: 1.0, high: 4.0, old_ctx: 8192.0 }, ..Extra::default() })).unwrap();
        let d = tmp_dir("cfg-fuzz");
        let try_bytes = |b: &[u8]| {
            std::fs::write(d.path.join("config.json"), b).unwrap();
            // metadata only: no weights are needed to exercise every parse path
            let _ = build_virtual_gguf(&d.path, &BuildOpts { meta_only: true, ..Default::default() });
        };
        for cut in 0..good.len() {
            try_bytes(&good[..cut]);
        }
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..1500 {
            let mut b = good.clone();
            for _ in 0..1 + (s >> 61) as usize {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let i = (s >> 33) as usize % b.len();
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b[i] = (s >> 40) as u8;
            }
            try_bytes(&b);
        }
        // numbers pushed to the extremes
        for v in ["0", "-1", "1e300", "4294967296", "18446744073709551615", "null", "\"x\"", "[]", "{}", "true", "0.5"] {
            for key in ["hidden_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "head_dim", "num_hidden_layers", "rope_theta", "intermediate_size", "rms_norm_eps"] {
                let mut c: J = serde_json::from_slice(&good).unwrap();
                c[key] = serde_json::from_str(v).unwrap();
                try_bytes(&serde_json::to_vec(&c).unwrap());
            }
        }
    }

    // ---- MLX 4-bit folders (need T2's quantizer and repack; skipped until they are merged) ---------------------------

    fn mlx_ready() -> bool {
        fn missing<T>(r: &Result<T, String>) -> bool {
            matches!(r, Err(e) if code_of(e).as_deref() == Some("err_not_implemented"))
        }
        let q = quantize_ref(&[0.0; 64], 1, 64, 4, 64, StDtype::F16);
        let s = super::super::mlx::spec_of(&[2, 8], &[2, 1], Some(super::super::mlx::QuantSpec { bits: 4, group: 64 }));
        if missing(&q) || missing(&s) {
            eprintln!("skipped: T2's MLX repack / reference quantizer are not merged yet");
            return false;
        }
        true
    }

    fn check_mlx(spec: &TinySpec, group: usize, x: &Extra, repack: bool) -> Result<(), String> {
        let dir = mlx_dir_with(spec, 17, group, x, &|_| {}, &|_| {})?;
        let virt = build_virtual_gguf(&dir.path, &opts(spec, None))?;
        let (_guard, path) = twin_path("twin-mlx");
        write_mlx_twin(spec, 17, group, &path, x, &toy_tokenizer_meta(spec))?;
        let real = Gguf::open(&path)?;
        same_gguf(&virt, &real)?; // the Q4_1 payloads are asserted equal BEFORE the engine runs
        let (mv, mr) = (model_of(virt, repack)?, Model::load_with(&path, repack)?);
        let toks = prompt();
        same(&batch(&mv, &toks), &batch(&mr, &toks), "mlx batch")?;
        same(&each(&mv, &toks), &each(&mr, &toks), "mlx token by token")?;
        same(&batch(&mv, &toks), &each(&mv, &toks), "mlx virtual batch vs token by token")?;
        Ok(())
    }

    #[test]
    fn mlx_4bit_folders_equal_a_q4_1_gguf_written_from_the_same_codes() {
        if !mlx_ready() {
            return;
        }
        for spec in all_specs() {
            for group in [32usize, 64] {
                for sdt in [StDtype::F16, StDtype::BF16] {
                    let x = Extra { sdt, ..Extra::default() };
                    check_mlx(&spec, group, &x, false).unwrap_or_else(|e| panic!("{spec:?} g{group} {sdt:?}: {e}"));
                }
            }
        }
        // repack on (the engine may reorder Q4_1 later: the result must not move)
        check_mlx(&spec_llama(), 64, &Extra::default(), true).unwrap();
        // a model with one float linear module (a module without .scales stays float) and Llama 3 RoPE scaling
        let x = Extra { float_linears: vec!["model.layers.1.mlp.down_proj".into()], rope: TinyRope::Llama3 { factor: 8.0, low: 1.0, high: 4.0, old_ctx: 8192.0 }, ..Extra::default() };
        check_mlx(&spec_llama(), 32, &x, false).unwrap();
    }

    /// Round a24: group 128 (the third MLX group size; the tests above stop at 64) on a wider tiny model, 4-bit and 8-bit:
    /// the folder equals the twin written from the same codes, byte by byte, and the engine gives identical logits and KV.
    /// Every linear of this spec has 128 input columns, so a group of 128 divides them all.
    #[test]
    fn mlx_group_128_folders_equal_their_twin() {
        if !mlx_ready() {
            return;
        }
        for base in [spec_llama(), spec_qwen3()] {
            let spec = TinySpec { n_embd: 128, n_ff: 128, head_dim: 32, ..base };
            for bits in [4u32, 8] {
                let x = Extra { bits, ..Extra::default() };
                check_mlx(&spec, 128, &x, false).unwrap_or_else(|e| panic!("{spec:?} g128 {bits}-bit: {e}"));
            }
        }
    }

    /// D154: an 8-bit folder loads as Q8_0 and equals a GGUF written by the twin (dequantize `scale * q + bias`, Q8_0 quantize),
    /// byte by byte, and the engine gives identical logits and KV bytes for both, batch and token by token.
    #[test]
    fn mlx_8bit_folders_equal_a_q8_0_gguf_written_from_the_same_codes() {
        for spec in all_specs() {
            for group in [32usize, 64] {
                for sdt in [StDtype::F16, StDtype::BF16] {
                    let x = Extra { sdt, bits: 8, ..Extra::default() };
                    check_mlx(&spec, group, &x, false).unwrap_or_else(|e| panic!("8-bit {spec:?} g{group} {sdt:?}: {e}"));
                }
            }
        }
        check_mlx(&spec_llama(), 64, &Extra { bits: 8, ..Extra::default() }, true).unwrap();
        let x = Extra { bits: 8, float_linears: vec!["model.layers.1.mlp.down_proj".into()], ..Extra::default() };
        check_mlx(&spec_llama(), 32, &x, false).unwrap();
    }

    /// Teeth (fault 10): an 8-bit load that drops the bias is caught by the twin comparison.
    #[test]
    fn teeth_8bit_bias_dropped_is_caught() {
        let x = Extra { bits: 8, ..Extra::default() };
        check_mlx(&spec_qwen2(), 64, &x, false).expect("the unplanted run passes");
        crate::hfmodel::arch::FAULT.with(|f| f.set(10));
        let r = check_mlx(&spec_qwen2(), 64, &x, false);
        crate::hfmodel::arch::FAULT.with(|f| f.set(0));
        assert!(r.is_err(), "the planted bug (bias dropped) must make the twin comparison fail");
    }

    #[test]
    fn mlx_8bit_tensor_types() {
        let spec = spec_qwen2();
        let x = Extra { bits: 8, ..Extra::default() };
        let d = mlx_dir_with(&spec, 17, 64, &x, &|_| {}, &|_| {}).unwrap();
        let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
        assert_eq!(g.tensors["token_embd.weight"].ggml_type, Dtype::Q8_0.ggml_id(), "the embedding is requantized too");
        assert_eq!(g.tensors["blk.0.attn_q.weight"].ggml_type, Dtype::Q8_0.ggml_id());
        assert_eq!(g.tensors["blk.0.attn_q.bias"].ggml_type, Dtype::F32.ggml_id());
    }

    #[test]
    fn mlx_tensor_types_and_the_quantized_embedding() {
        if !mlx_ready() {
            return;
        }
        let spec = spec_qwen2();
        let d = mlx_dir_with(&spec, 17, 64, &Extra::default(), &|_| {}, &|_| {}).unwrap();
        let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
        assert_eq!(g.tensors["token_embd.weight"].ggml_type, Dtype::Q4_1.ggml_id(), "the embedding is quantized too");
        assert!(!g.tensors.contains_key("output.weight"), "tied");
        assert_eq!(g.tensors["blk.0.attn_q.weight"].ggml_type, Dtype::Q4_1.ggml_id());
        assert_eq!(g.tensors["blk.0.attn_q.bias"].ggml_type, Dtype::F32.ggml_id());
        assert_eq!(g.tensors["blk.0.attn_norm.weight"].ggml_type, Dtype::F32.ggml_id());
        let spec = spec_llama();
        let d = mlx_dir_with(&spec, 17, 64, &Extra::default(), &|_| {}, &|_| {}).unwrap();
        let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
        assert_eq!(g.tensors["output.weight"].ggml_type, Dtype::Q4_1.ggml_id(), "an untied head is quantized");
    }

    #[test]
    fn mlx_refusals_give_their_codes() {
        if !mlx_ready() {
            return;
        }
        let spec = spec_qwen3();
        let none: &dyn Fn(&mut J) = &|_| {};
        let nr: &dyn Fn(&mut Vec<RawT>) = &|_| {};
        let build = |cfg: &dyn Fn(&mut J), raws: &dyn Fn(&mut Vec<RawT>)| {
            let d = mlx_dir_with(&spec, 17, 64, &Extra::default(), cfg, raws).unwrap();
            build_virtual_gguf(&d.path, &opts(&spec, None)).err().map(|e| code(&e))
        };
        assert_eq!(build(none, nr), None, "the valid folder builds");
        // mode other than affine
        assert_eq!(build(&|c| c["quantization"] = json!({"group_size":64,"bits":4,"mode":"nvfp4"}), nr).as_deref(), Some("err_mlx_mode"));
        // a missing biases tensor
        assert_eq!(build(none, &|r| r.retain(|t| t.name != "model.layers.0.mlp.up_proj.biases")).as_deref(), Some("err_hf_config"));
        // the weight is not U32
        assert_eq!(build(none, &|r| r.iter_mut().filter(|t| t.name == "model.layers.0.mlp.up_proj.weight").for_each(|t| t.dtype = StDtype::F32)).as_deref(), Some("err_st_dtype"));
        // 7-bit tensors (packed width 7/4 of the 4-bit one: [rows, cols * 7 / 32]) are refused, not misread; so is 1 bit (w / 4)
        for (num, den, what) in [(7usize, 4usize, "7-bit"), (1, 4, "1-bit")] {
            assert_eq!(
                build(none, &|r| r.iter_mut().filter(|t| t.name == "model.layers.0.mlp.up_proj.weight").for_each(|t| {
                    let (rows, w) = (t.shape[0], t.shape[1]);
                    assert_eq!(w % den, 0, "the fixture width has to allow {what}");
                    t.shape = vec![rows, w * num / den];
                    t.data = vec![0; rows * (w * num / den) * 4];
                }))
                .as_deref(),
                Some("err_mlx_bits"),
                "{what}"
            );
        }
        // scales and biases with twice the groups: the width is decided by the shapes (4-bit with group 32 here), not by the
        // config default (group 64), so a tensor with another group than the default is read as what it is
        let c = build(none, &|r| {
            r.iter_mut().filter(|t| t.name == "model.layers.0.mlp.up_proj.scales" || t.name == "model.layers.0.mlp.up_proj.biases").for_each(|t| {
                let rows = t.shape[0];
                t.shape = vec![rows, t.shape[1] * 2];
                t.data = vec![0; t.data.len() * 2];
            })
        });
        assert_eq!(c, None, "a 4-bit group-32 tensor in a group-64 folder is valid");
        // a group count that fits no group size (3x the groups: group 21.33...) is refused
        let c = build(none, &|r| {
            r.iter_mut().filter(|t| t.name == "model.layers.0.mlp.up_proj.scales" || t.name == "model.layers.0.mlp.up_proj.biases").for_each(|t| {
                let rows = t.shape[0];
                t.shape = vec![rows, t.shape[1] * 3];
                t.data = vec![0; t.data.len() * 3];
            })
        });
        assert!(matches!(c.as_deref(), Some("err_hf_config") | Some("err_mlx_group")), "{c:?}");
    }

    /// 2, 3, 5 and 6 bits: a folder equals a GGUF written by the twin (Q4_1 for 2 and 3, Q5_1 for 5, Q8_0 for 6) from the same
    /// codes, byte by byte, and the engine gives identical logits and KV bytes for both, batch and token by token.
    #[test]
    fn mlx_wide_bit_folders_equal_their_twin() {
        for bits in [2u32, 3, 5, 6] {
            for spec in all_specs() {
                for group in [32usize, 64] {
                    let x = Extra { sdt: StDtype::F16, bits, ..Extra::default() };
                    check_mlx(&spec, group, &x, false).unwrap_or_else(|e| panic!("{bits}-bit {spec:?} g{group}: {e}"));
                }
            }
            let x = Extra { sdt: StDtype::BF16, bits, ..Extra::default() };
            check_mlx(&spec_llama(), 64, &x, true).unwrap_or_else(|e| panic!("{bits}-bit bf16 repack: {e}"));
            check_mlx(&spec_qwen2(), 32, &x, false).unwrap_or_else(|e| panic!("{bits}-bit bf16: {e}"));
        }
    }

    /// A mixed folder (4-bit default with a 2-, a 3-, a 5-, a 6- and an 8-bit module, the way mlx-lm's mixed recipes look): the
    /// width of each tensor comes from its own shapes.
    #[test]
    fn mlx_mixed_widths_in_one_folder() {
        let alt: Vec<(String, u32)> = [
            ("model.layers.0.mlp.up_proj", 2),
            ("model.layers.0.mlp.down_proj", 3),
            ("model.layers.1.mlp.up_proj", 5),
            ("model.layers.1.self_attn.q_proj", 6),
            ("model.layers.1.mlp.down_proj", 8),
        ]
        .iter()
        .map(|(n, b)| (n.to_string(), *b))
        .collect();
        for spec in [spec_qwen2(), spec_llama()] {
            let x = Extra { alt_bits: alt.clone(), ..Extra::default() };
            check_mlx(&spec, 64, &x, false).unwrap_or_else(|e| panic!("mixed {spec:?}: {e}"));
            let d = mlx_dir_with(&spec, 17, 64, &x, &|_| {}, &|_| {}).unwrap();
            let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
            let ty = |n: &str| g.tensors[n].ggml_type;
            assert_eq!(ty("blk.0.ffn_up.weight"), Dtype::Q4_1.ggml_id());
            assert_eq!(ty("blk.1.ffn_up.weight"), Dtype::Q5_1.ggml_id());
            assert_eq!(ty("blk.1.attn_q.weight"), Dtype::Q8_0.ggml_id());
            assert_eq!(ty("blk.1.ffn_down.weight"), Dtype::Q8_0.ggml_id());
            assert_eq!(ty("blk.0.attn_q.weight"), Dtype::Q4_1.ggml_id());
        }
    }

    #[test]
    fn mlx_wide_bit_tensor_types() {
        let spec = spec_qwen2();
        for (bits, want) in [(2u32, Dtype::Q4_1), (3, Dtype::Q4_1), (5, Dtype::Q5_1), (6, Dtype::Q8_0)] {
            let x = Extra { bits, ..Extra::default() };
            let d = mlx_dir_with(&spec, 17, 64, &x, &|_| {}, &|_| {}).unwrap();
            let g = build_virtual_gguf(&d.path, &opts(&spec, None)).unwrap();
            assert_eq!(g.tensors["token_embd.weight"].ggml_type, want.ggml_id(), "{bits}-bit embedding");
            assert_eq!(g.tensors["blk.0.attn_q.weight"].ggml_type, want.ggml_id(), "{bits}-bit attn_q");
            assert_eq!(g.tensors["blk.0.attn_q.bias"].ggml_type, Dtype::F32.ggml_id());
        }
    }

    /// Teeth (faults 13 and 14): a 5-bit load that drops the fifth bit and a load that does not read the byte after a code
    /// that straddles two bytes are both caught by the twin comparison.
    #[test]
    fn teeth_wide_bits_faults_are_caught() {
        let run = |bits: u32| check_mlx(&spec_qwen2(), 64, &Extra { bits, ..Extra::default() }, false);
        for (fault, bits) in [(13u8, 5u32), (14, 3), (14, 5), (14, 6)] {
            run(bits).unwrap_or_else(|e| panic!("the unplanted {bits}-bit run passes: {e}"));
            crate::hfmodel::arch::FAULT.with(|f| f.set(fault));
            let r = run(bits);
            crate::hfmodel::arch::FAULT.with(|f| f.set(0));
            assert!(r.is_err(), "planted fault {fault} on {bits} bits must make the twin comparison fail");
        }
    }

    #[test]
    fn mlx_permutation_fault_is_caught() {
        if !mlx_ready() {
            return;
        }
        let spec = spec_llama();
        let e = with_fault(1, || check_mlx(&spec, 32, &Extra::default(), false)).expect_err("the inverse permutation of the quantized rows must be caught");
        assert!(e.contains("differ") || e.contains("bytes"), "{e}");
        assert!(check_mlx(&spec, 32, &Extra::default(), false).is_ok());
    }

    // ---- the whole product path with T4's adapter (skipped until it is merged) ----------------------------------------

    #[test]
    fn the_default_tokenizer_path_is_wired() {
        let spec = spec_qwen2();
        let d = float_dir(&spec, 5, &Extra::default());
        match build_virtual_gguf(&d.path, &BuildOpts::default()) {
            Err(e) if code(&e) == "err_not_implemented" => eprintln!("skipped: T4's tokenizer adapter is not merged yet"),
            // without a tokenizer.json the adapter must say so with a coded error, never panic
            Err(e) => assert!(code(&e).starts_with("err_hf_tokenizer") || code(&e) == "err_mlx_incomplete", "{e}"),
            Ok(_) => panic!("a folder without tokenizer files was accepted"),
        }
    }
}
