//! The trained tiny model written as ONE GGUF file of the `deepseek2` layout (ROADMAP-DEEPSEEK DS-8d, round a72): the weights of
//! `TinyModel` and the vocabulary of `tinydata`, with every metadata key the own engine reads AND every key llama.cpp needs to load
//! a `deepseek2` file.
//!
//! **What llama.cpp asks, key by key** (read at the pinned tag b13683; `get_key(.., false)` = optional there):
//! - `src/llama-model.cpp`, `llama_model_base::load_hparams`: `<arch>.context_length` (line 1641, required), `.embedding_length`
//!   (1643, required), `.block_count` (1655, required); optional: `general.name` (1633), `.expert_count` (1659),
//!   `.expert_used_count` (1661), `.feed_forward_length` (1725), `.attention.head_count` (1726), `.attention.head_count_kv` (1734),
//!   `.rope.freq_base` (1745, default 10000), `.rope.scaling.type` (1748, default "linear"), `.attention.key_length` (1781),
//!   `.attention.value_length` (1784), `.rope.dimension_count` (1789).
//! - `src/models/deepseek2.cpp`, `load_arch_hparams`: `.attention.layer_norm_rms_epsilon` (line 22, required),
//!   `.attention.q_lora_rank` (25, REQUIRED unless the file has 26 or 27 layers, or 48 layers and 128256 tokens: the "lite" shapes;
//!   so it is always written here, 0 for a plain `attn_q`, and a model of those layer counts with a low-rank query is refused by
//!   `llama_cpp_loadable`), `.attention.kv_lora_rank` (27, required), `.expert_feed_forward_length` (30, required),
//!   `.expert_shared_count` (31, required); optional: `.vocab_size` (17), `.leading_dense_block_count` (23),
//!   `.attention.key_length_mla` and `.attention.value_length_mla` (28, 29: BOTH present = the split `attn_k_b` / `attn_v_b` tensors
//!   are read, lines 121-123; absent = the legacy combined `attn_kv_b`, line 125), `.expert_weights_scale` (32),
//!   `.expert_weights_norm` (33), `.expert_gating_func` (34; absent = softmax, line 42; written as 1 = softmax,
//!   `src/llama-hparams.h` line 18).
//! - The converter (`conversion/deepseek.py`, `DeepseekV2Model.set_gguf_parameters`, lines 326-393) writes for an MLA file:
//!   `head_count_kv = 1` (line 333), `key_length = kv_lora_rank + qk_rope` (357), `value_length = kv_lora_rank` (358),
//!   `key_length_mla = qk_nope + qk_rope` (359), `value_length_mla = v_head` (360). The same values are written here: llama.cpp runs
//!   the absorbed form, whose cache is one head of `rank + rope` values. The own engine reads `key_length_mla` first
//!   (`src/native/deepseek2/ds2.rs:107`), so both read the same file.
//! - The tensors (`deepseek2.cpp` lines 90-154) have the names and the shapes of `Layout::slots`: `attn_k_b` is
//!   `{qk_nope, kv_lora_rank, n_head}` and `attn_v_b` `{kv_lora_rank, v_head, n_head}` (lines 122-123).
//! - The vocabulary (`src/llama-vocab.cpp`): `tokenizer.ggml.model` (2615, required), `.pre` (2616; "deepseek-llm" is known, line
//!   2820), `.merges` as an array of STRINGS (2586-2606: required for "gpt2", an empty array must still be a string array),
//!   `.tokens` (3152, required), `.token_type` (3186, INT32 array), the ids (3292-3293), `add_bos_token` / `add_eos_token`
//!   (3339-3342).
//! **Not confirmed** (the functions that check them were not in the files read): that `get_key` refuses a UINT64 where it expects a
//! UINT32 (every count is written as UINT32, which is what the converter writes), and how the tensor data must be aligned (32 bytes
//! are used, the default of the format). No llama.cpp ever opened a file written by this code.
//!
//! **No chat template is written.** The tiny model continues text; it was never shown a conversation. The own engine accepts a
//! `deepseek2` file without `tokenizer.chat_template` (`check_template`, `src/native/tokenizer.rs:484`: an empty template passes)
//! and still wraps a chat request in the `User:` / `Assistant:` format of DeepSeek-V2 (`Chat::DsV2`), which this model has never
//! seen: the text it writes then is noise. The route for it is the plain completion (`POST /v1/completions`), where the prompt
//! is continued as it is.

use std::{
    io::Write,
    path::{Path, PathBuf},
};

use super::model::{TinyConfig, TinyModel};
use super::tx_plant;
use crate::native::gguf::{Dtype, Value};
use crate::tinydata::Vocab;

/// Every tensor starts on a multiple of this in the data area (the default alignment of the format).
pub(crate) const ALIGN: usize = 32;
/// The largest value an F16 holds.
const F16_MAX: f32 = 65504.0;

/// The float type of the matrices of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FloatKind {
    F32,
    /// matrices in F16; the norm vectors and the router (`ffn_gate_inp`) stay F32, as in the converter's files
    F16,
}

#[derive(Clone, Debug)]
pub(crate) struct ExportOpts {
    pub float: FloatKind,
    /// `general.name`
    pub name: String,
}

impl Default for ExportOpts {
    fn default() -> Self {
        ExportOpts { float: FloatKind::F32, name: "tiny-deepseek".to_string() }
    }
}

/// What was written.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExportReport {
    pub bytes: u64,
    pub tensors: usize,
    pub params: usize,
}

/// One metadata value with its exact type on disk.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
}

fn bad_meta(key: &str) -> String {
    format!("the model cannot be written as a GGUF file (metadata {key} has a value this writer does not know)")
}

/// The on-disk form of an in-memory metadata value: counts as UINT32, floats as FLOAT32, token types as INT32.
fn kv_of(key: &str, v: &Value) -> Result<Kv, String> {
    Ok(match v {
        Value::U(u) => Kv::U32(u32::try_from(*u).map_err(|_| bad_meta(key))?),
        Value::F(f) => Kv::F32(*f as f32),
        Value::B(b) => Kv::Bool(*b),
        Value::S(s) => Kv::Str(s.clone()),
        Value::A(a) => {
            // an empty array has no element to tell its type: the two integer arrays of a vocabulary are named here, the rest are texts
            if key.ends_with("token_type") || a.first().is_some_and(|x| matches!(x, Value::I(_))) {
                let mut out = Vec::with_capacity(a.len());
                for x in a {
                    match x {
                        Value::I(i) => out.push(i32::try_from(*i).map_err(|_| bad_meta(key))?),
                        _ => return Err(bad_meta(key)),
                    }
                }
                Kv::I32Arr(out)
            } else {
                let mut out = Vec::with_capacity(a.len());
                for x in a {
                    match x {
                        Value::S(s) => out.push(s.clone()),
                        _ => return Err(bad_meta(key)),
                    }
                }
                Kv::StrArr(out)
            }
        }
        Value::I(_) | Value::N(_) => return Err(bad_meta(key)),
    })
}

fn set(meta: &mut Vec<(String, Kv)>, key: &str, v: Kv) {
    match meta.iter_mut().find(|(k, _)| k == key) {
        Some(slot) => slot.1 = v,
        None => meta.push((key.to_string(), v)),
    }
}

/// What llama.cpp b13683 asks of the SHAPE on top of the own engine (`engine_loadable`): see the top of this file.
pub(crate) fn llama_cpp_loadable(c: &TinyConfig) -> Result<(), String> {
    // `is_lite`, src/models/deepseek2.cpp line 20: for these shapes the q_lora_rank key is not read and a plain `attn_q` is expected
    let lite = c.n_layer == 26 || c.n_layer == 27 || (c.n_layer == 48 && c.n_vocab == 128_256);
    if lite && c.q_rank > 0 {
        return Err(format!("llama.cpp reads a deepseek2 file of {} layers as a model without the low-rank query; use another number of layers", c.n_layer));
    }
    // LLAMA_MAX_LAYERS and LLAMA_MAX_EXPERTS, src/llama-hparams.h lines 11-12
    if c.n_layer > 512 || c.n_expert > 1024 {
        return Err("llama.cpp reads at most 512 layers and 1024 experts".to_string());
    }
    Ok(())
}

/// Every metadata key of the file, in the order it is written (`general.architecture` first).
pub(crate) fn metadata(c: &TinyConfig, vocab: &Vocab, o: &ExportOpts) -> Result<Vec<(String, Kv)>, String> {
    if vocab.len() != c.n_vocab {
        return Err(format!("the model was trained for {} tokens and the vocabulary has {}", c.n_vocab, vocab.len()));
    }
    let mut meta: Vec<(String, Kv)> = Vec::new();
    for (k, v) in c.gguf_hparams() {
        let kv = kv_of(&k, &v)?;
        set(&mut meta, &k, kv);
    }
    set(&mut meta, "general.name", Kv::Str(o.name.clone()));
    // LLAMA_FTYPE_ALL_F32 = 0, LLAMA_FTYPE_MOSTLY_F16 = 1
    set(&mut meta, "general.file_type", Kv::U32(if o.float == FloatKind::F16 { 1 } else { 0 }));
    let u = |x: usize| -> Result<Kv, String> { Ok(Kv::U32(u32::try_from(x).map_err(|_| bad_meta("a size"))?)) };
    set(&mut meta, "deepseek2.vocab_size", u(c.n_vocab)?);
    // always present: llama.cpp requires the key for every shape that is not "lite"; 0 = one plain attn_q in both engines
    set(&mut meta, "deepseek2.attention.q_lora_rank", u(c.q_rank)?);
    // the converter's values for an MLA file with the split up-projections (see the top of this file)
    set(&mut meta, "deepseek2.attention.head_count_kv", Kv::U32(1));
    set(&mut meta, "deepseek2.attention.key_length", u(c.kv_rank + c.qk_rope)?);
    set(&mut meta, "deepseek2.attention.value_length", u(c.kv_rank)?);
    if !tx_plant(2) {
        set(&mut meta, "deepseek2.attention.key_length_mla", u(c.q_head())?);
        set(&mut meta, "deepseek2.attention.value_length_mla", u(c.v_head)?);
    }
    // required by llama.cpp even when every layer is dense
    set(&mut meta, "deepseek2.expert_feed_forward_length", u(c.n_ff_exp)?);
    set(&mut meta, "deepseek2.expert_shared_count", u(c.n_shared)?);
    if c.n_dense < c.n_layer {
        set(&mut meta, "deepseek2.expert_gating_func", Kv::U32(1)); // softmax
    }
    for (k, v) in vocab.gguf_tokenizer_meta() {
        let mut kv = kv_of(&k, &v)?;
        if tx_plant(3) && k == "tokenizer.ggml.merges" {
            if let Kv::StrArr(a) = &mut kv {
                a.reverse();
            }
        }
        if tx_plant(4) && (k == "tokenizer.ggml.bos_token_id" || k == "tokenizer.ggml.eos_token_id") {
            kv = Kv::U32(if k.ends_with("bos_token_id") { vocab.eos() } else { vocab.bos() });
        }
        set(&mut meta, &k, kv);
    }
    // `general.architecture` first, the rest in the order above
    if let Some(i) = meta.iter().position(|(k, _)| k == "general.architecture") {
        let a = meta.remove(i);
        meta.insert(0, a);
    }
    Ok(meta)
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// One metadata entry: key, value type, value. The type numbers of the format: UINT32 4, INT32 5, FLOAT32 6, BOOL 7, STRING 8, ARRAY 9.
fn put_kv(out: &mut Vec<u8>, key: &str, v: &Kv) {
    put_str(out, key);
    match v {
        Kv::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Kv::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Kv::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(*x as u8);
        }
        Kv::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, s);
        }
        Kv::StrArr(a) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for s in a {
                put_str(out, s);
            }
        }
        Kv::I32Arr(a) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

fn pad_to(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// The type a tensor is written in.
pub(crate) fn dtype_of(name: &str, dims: &[usize], float: FloatKind) -> Dtype {
    if float == FloatKind::F16 && dims.len() >= 2 && !name.ends_with("ffn_gate_inp.weight") {
        Dtype::F16
    } else {
        Dtype::F32
    }
}

/// The whole file in memory: header (magic, version 3, counts, metadata, tensor table), padding, then the data of every tensor of
/// `Layout::slots` in order, each one starting on a multiple of `ALIGN`.
pub(crate) fn gguf_bytes(m: &TinyModel<f32>, vocab: &Vocab, o: &ExportOpts) -> Result<Vec<u8>, String> {
    m.cfg.engine_loadable()?;
    llama_cpp_loadable(&m.cfg)?;
    let meta = metadata(&m.cfg, vocab, o)?;
    if let Some(x) = m.p.iter().find(|x| !x.is_finite()) {
        return Err(format!("the model has a weight that is not a number ({x}); it cannot be exported"));
    }
    let slots = &m.lay.slots;
    let mut sizes = Vec::with_capacity(slots.len());
    for s in slots {
        let dt = dtype_of(&s.name, &s.dims, o.float);
        let per = if dt == Dtype::F16 { 2 } else { 4 };
        if dt == Dtype::F16 && m.p[s.span.r()].iter().any(|x| x.abs() > F16_MAX) {
            return Err(format!("tensor {} has a weight too large for F16; export the model as F32", s.name));
        }
        sizes.push((dt, s.span.len() * per));
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(slots.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        put_kv(&mut out, k, v);
    }
    let mut off = 0usize;
    for (s, (dt, bytes)) in slots.iter().zip(&sizes) {
        put_str(&mut out, &s.name);
        out.extend_from_slice(&(s.dims.len() as u32).to_le_bytes());
        for d in &s.dims {
            out.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        out.extend_from_slice(&dt.ggml_id().to_le_bytes());
        out.extend_from_slice(&(off as u64).to_le_bytes());
        // planted defect 1: the table forgets the padding that the data has
        off += if tx_plant(1) { *bytes } else { pad_to(*bytes) };
    }
    out.resize(pad_to(out.len()), 0);
    for (s, (dt, bytes)) in slots.iter().zip(&sizes) {
        let start = out.len();
        let src = &m.p[s.span.r()];
        if *dt == Dtype::F16 {
            for x in src {
                let h = crate::native::f16::f32_to_f16(*x);
                // planted defect 5: the mantissa is dropped
                let h = if tx_plant(5) { h & 0xFC00 } else { h };
                out.extend_from_slice(&h.to_le_bytes());
            }
        } else {
            for x in src {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        debug_assert_eq!(out.len() - start, *bytes);
        out.resize(start + pad_to(*bytes), 0);
    }
    Ok(out)
}

/// `<path>.part`: the file is written there and renamed at the end, so a crash never leaves half a model under the final name.
pub(crate) fn part_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Writes the model and the vocabulary as the GGUF file `path`. An existing file is replaced only at the very end (rename).
pub(crate) fn export(m: &TinyModel<f32>, vocab: &Vocab, path: &Path, o: &ExportOpts) -> Result<ExportReport, String> {
    let bytes = gguf_bytes(m, vocab, o)?;
    let part = part_path(path);
    let err = |e: std::io::Error| format!("could not write the model file: {e}");
    {
        let mut f = std::fs::File::create(&part).map_err(err)?;
        f.write_all(&bytes).map_err(err)?;
        f.sync_all().map_err(err)?;
    }
    if let Err(e) = std::fs::rename(&part, path) {
        let _ = std::fs::remove_file(&part);
        return Err(format!("could not finish the model file: {e}"));
    }
    Ok(ExportReport { bytes: bytes.len() as u64, tensors: m.lay.slots.len(), params: m.p.len() })
}

/// True when the project's own quantizer (and llama-quantize) can write every matrix of this shape as Q8_0 without falling back to
/// a float type: Q8_0 packs 32 values of a row, so the row length (the first GGUF dimension) of every matrix that is quantized must
/// be a multiple of 32. The norm vectors and the router are never quantized (`src/quantize/rules.rs`, `allows_quantization`).
pub(crate) fn q8_ready(c: &TinyConfig) -> bool {
    let lay = super::model::Layout::new(c);
    lay.slots.iter().filter(|s| s.dims.len() >= 2 && !s.name.contains("_norm.weight") && !s.name.ends_with("ffn_gate_inp.weight")).all(|s| s.dims[0] % 32 == 0)
}
