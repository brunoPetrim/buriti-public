//! Round a71: Qwen3.5, Ministral 3 and YaRN Qwen3 in safetensors folders. The folders are written by the tests (tiny random weights, the tensor names,
//! shapes and config keys read from the published `mlx-community` files); the expected GGUF is written by this file, tensor by tensor, from the SAME
//! quantized codes, scales and biases, with the head order worked out here on its own. The two must hold the same bytes and the engine must
//! give BIT-IDENTICAL logits, KV and recurrent state for both, in one batch and token by token. Nothing here reads a real model, except the
//! two `#[ignore]` tests at the end.
//!
//! Planted bugs: `BURITI_PLANT_A71_MLXQ=<n>` (see `qwen35_dir.rs`): 1, 2, 5, 6, 7, 14 and 15 are caught by `qwen35_folders_equal_their_gguf_twin`, 3 and
//! 4 by `the_original_layout_equals_the_mlx_one`, 13 and 17 by the config checks, 8, 9, 10 and 16 by the YaRN twins, 11 and 12 by the tokenizer tests.

use std::path::{Path, PathBuf};

use serde_json::{json, Value as J};

use super::{build_virtual_gguf, check_config, convert, inspect, qwen35_dir, BuildOpts};
use crate::errcode::code_of;
use crate::hfmodel::safetensors::{write_safetensors, StDtype};
use crate::hfmodel::testkit::{bf16_bytes, f32_bytes, rand_f32, tmp_dir, write_text, TmpDir};
use crate::hfmodel::testkit_mlx::{quantize_ref, QuantizedRef};
use crate::hfmodel::testkit_model::run::{prompt, same_gguf};
use crate::hfmodel::testkit_model::{q4_1_twin, q8_0_twin, round_to, spec_qwen3, toy_tokenizer_meta, write_gguf_file, TinySpec};
use crate::hfmodel::testkit_tok::toy_tokenizer_json;
use crate::hfmodel::tokenizer::{tokenizer_meta, REGEX_QWEN2, REGEX_QWEN35, REGEX_TEKKEN};
use crate::native::gguf::{Gguf, Value};
use crate::native::model::qwen35::tests::LOCK;
use crate::native::model::{Model, Session};

type Tw = (String, Vec<usize>, u32, Vec<u8>);

pub(super) const E: usize = 64;
pub(super) const NH: usize = 2;
pub(super) const NKV: usize = 1;
pub(super) const HD: usize = 32;
pub(super) const FF: usize = 96;
pub(super) const V: usize = 320;
pub(super) const S: usize = 32;
pub(super) const CONV_K: usize = 4;
pub(super) const THETA: f64 = 10_000_000.0;
const GROUP: usize = 32;

const Q35_TEMPLATE: &str = "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content|trim }}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{%- endif %}";
const MINISTRAL_TEMPLATE: &str = include_str!("../native/mistral3_template.txt");

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(uncoded) {e}"))
}

fn code_of_check(c: &J) -> String {
    match check_config(c) {
        Ok(_) => "accepted".into(),
        Err(e) => code(&e),
    }
}

/// The other tests of the Qwen3.5 engine plant bugs through a global of the process: engine runs here take their lock.
pub(super) fn engine_lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------------------------------------------------
// one tiny model in the naming of the folder
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, PartialEq, Debug)]
pub(super) enum Role {
    /// a matrix; the rows of the GGUF are the rows `perm[out] = in` of the folder (empty = as they are)
    Lin(Vec<usize>),
    /// `out_proj`: the columns are taken in this order of the folder's columns
    Cols(Vec<usize>),
    /// a norm the original layout stores as an offset from one (the values here are the effective ones, `1 + w`)
    Norm,
    /// a norm stored as it is in both layouts
    Plain,
    /// one row per channel, the taps in the columns
    Conv(Vec<usize>),
    /// `A_log`: the GGUF holds `-exp` of it
    ALog(Vec<usize>),
    Vector(Vec<usize>),
}

#[derive(Clone)]
pub(super) struct Ten {
    pub(super) hf: String,
    pub(super) gg: String,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) vals: Vec<f32>,
    pub(super) role: Role,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Fx {
    pub(super) h_k: usize,
    pub(super) h_v: usize,
    pub(super) layers: usize,
    /// 4 or 8 = MLX affine, 0 = float
    pub(super) bits: u32,
    /// dtype of the float tensors
    pub(super) dt: StDtype,
    pub(super) tied: bool,
    pub(super) seed: u64,
}

pub(super) fn fx(h_k: usize, h_v: usize) -> Fx {
    Fx { h_k, h_v, layers: 5, bits: 4, dt: StDtype::BF16, tied: true, seed: 7 }
}

struct Gen {
    seed: u64,
    k: u64,
    dt: StDtype,
    out: Vec<Ten>,
}

impl Gen {
    fn push(&mut self, hf: String, gg: String, rows: usize, cols: usize, amp: f32, off: f32, role: Role) {
        self.k += 1;
        let s = self.seed.wrapping_mul(7919).wrapping_add(self.k * 104_729 + 1);
        let fine = matches!(role, Role::Norm);
        // the offsets from one are multiples of 1/64, so `1 + w` is exact in bf16 and the two layouts describe the same numbers
        let vals = rand_f32(s, rows * cols, amp).into_iter().map(|x| if fine { off + (x * 64.0).round() / 64.0 } else { round_to(self.dt, x + off) }).collect();
        self.out.push(Ten { hf, gg, rows, cols, vals, role });
    }
    fn lin(&mut self, hf: String, gg: String, rows: usize, cols: usize, role: Role) {
        self.push(hf, gg, rows, cols, 2.55 / (cols as f32).sqrt(), 0.0, role);
    }
    fn norm(&mut self, hf: String, gg: String, n: usize) {
        self.push(hf, gg, 1, n, 0.3, 1.0, Role::Norm);
    }
}

/// The folder's value head that the engine wants at place `h`: the engine pairs value head `h` with key head `h % K`, the original code
/// pairs value heads `k*r .. k*r + r` with key head `k`. Written apart from `qwen35_dir::tiled_order`.
fn old_head(h: usize, h_k: usize, h_v: usize) -> usize {
    let r = h_v / h_k;
    (h % h_k) * r + h / h_k
}

fn heads(fx: &Fx) -> Vec<usize> {
    (0..fx.h_v).map(|h| old_head(h, fx.h_k, fx.h_v)).collect()
}

/// Rows (or columns) of `S` per value head after `keep` that stay.
fn spread(fx: &Fx, keep: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..keep).collect();
    for h in heads(fx) {
        for i in 0..S {
            v.push(keep + h * S + i);
        }
    }
    v
}

/// The model without a name prefix (`layers.0...`, `embed_tokens`, `norm`, `lm_head`), in the head order of the folder.
pub(super) fn tensors(fx: &Fx) -> Vec<Ten> {
    let mut g = Gen { seed: fx.seed, k: 0, dt: fx.dt, out: Vec::new() };
    let (key_dim, value_dim) = (S * fx.h_k, S * fx.h_v);
    let conv_dim = 2 * key_dim + value_dim;
    let plain = || Role::Lin(Vec::new());
    g.lin("embed_tokens.weight".into(), "token_embd.weight".into(), V, E, plain());
    for i in 0..fx.layers {
        let l = |s: &str| format!("layers.{i}.{s}");
        let b = |s: &str| format!("blk.{i}.{s}");
        g.norm(l("input_layernorm.weight"), b("attn_norm.weight"), E);
        g.norm(l("post_attention_layernorm.weight"), b("post_attention_norm.weight"), E);
        if i % 4 == 3 {
            g.lin(l("self_attn.q_proj.weight"), b("attn_q.weight"), 2 * NH * HD, E, plain());
            g.lin(l("self_attn.k_proj.weight"), b("attn_k.weight"), NKV * HD, E, plain());
            g.lin(l("self_attn.v_proj.weight"), b("attn_v.weight"), NKV * HD, E, plain());
            g.lin(l("self_attn.o_proj.weight"), b("attn_output.weight"), E, NH * HD, plain());
            g.norm(l("self_attn.q_norm.weight"), b("attn_q_norm.weight"), HD);
            g.norm(l("self_attn.k_norm.weight"), b("attn_k_norm.weight"), HD);
        } else {
            g.lin(l("linear_attn.in_proj_qkv.weight"), b("attn_qkv.weight"), conv_dim, E, Role::Lin(spread(fx, 2 * key_dim)));
            g.lin(l("linear_attn.in_proj_z.weight"), b("attn_gate.weight"), value_dim, E, Role::Lin(spread(fx, 0)));
            g.lin(l("linear_attn.in_proj_b.weight"), b("ssm_beta.weight"), fx.h_v, E, Role::Lin(heads(fx)));
            g.lin(l("linear_attn.in_proj_a.weight"), b("ssm_alpha.weight"), fx.h_v, E, Role::Lin(heads(fx)));
            g.push(l("linear_attn.conv1d.weight"), b("ssm_conv1d.weight"), conv_dim, CONV_K, 0.7, 0.0, Role::Conv(spread(fx, 2 * key_dim)));
            g.push(l("linear_attn.A_log"), b("ssm_a"), 1, fx.h_v, 1.0, 0.0, Role::ALog(heads(fx)));
            g.push(l("linear_attn.dt_bias"), b("ssm_dt.bias"), 1, fx.h_v, 1.0, 0.0, Role::Vector(heads(fx)));
            g.push(l("linear_attn.norm.weight"), b("ssm_norm.weight"), 1, S, 0.3, 1.0, Role::Plain);
            g.lin(l("linear_attn.out_proj.weight"), b("ssm_out.weight"), E, value_dim, Role::Cols(spread(fx, 0)));
        }
        g.lin(l("mlp.gate_proj.weight"), b("ffn_gate.weight"), FF, E, plain());
        g.lin(l("mlp.up_proj.weight"), b("ffn_up.weight"), FF, E, plain());
        g.lin(l("mlp.down_proj.weight"), b("ffn_down.weight"), E, FF, plain());
    }
    g.norm("norm.weight".into(), "output_norm.weight".into(), E);
    if !fx.tied {
        g.lin("lm_head.weight".into(), "output.weight".into(), V, E, plain());
    }
    g.out
}

// ---------------------------------------------------------------------------------------------------------------------
// the folder
// ---------------------------------------------------------------------------------------------------------------------

/// Which files the folder imitates.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Layout {
    /// mlx-vlm: `language_model.model.*`, `[C, K, 1]`, the norms already `1 + w`, a vision tower
    Mlx,
    /// the original multimodal repository: `model.language_model.*`, `[C, 1, K]`, offsets, a vision tower and an MTP block
    Original,
    /// a text-only export of the original: `model.*`, `qwen3_5_text`
    OriginalText,
}

fn folder_name(layout: Layout, hf: &str) -> String {
    let (root, head) = match layout {
        Layout::Mlx => ("language_model.model", "language_model.lm_head"),
        Layout::Original => ("model.language_model", "lm_head"),
        Layout::OriginalText => ("model", "lm_head"),
    };
    match hf.strip_prefix("lm_head") {
        Some(rest) => format!("{head}{rest}"),
        None => format!("{root}.{hf}"),
    }
}

fn text_config(fx: &Fx) -> J {
    let types: Vec<&str> = (0..fx.layers).map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" }).collect();
    json!({
        "model_type": "qwen3_5_text", "attention_bias": false, "attn_output_gate": true, "eos_token_id": 257, "full_attention_interval": 4, "head_dim": HD,
        "hidden_act": "silu", "hidden_size": E, "intermediate_size": FF, "layer_types": types, "linear_conv_kernel_dim": CONV_K,
        "linear_key_head_dim": S, "linear_num_key_heads": fx.h_k, "linear_num_value_heads": fx.h_v, "linear_value_head_dim": S,
        "max_position_embeddings": 512, "mlp_only_layers": [], "mtp_num_hidden_layers": 1, "num_attention_heads": NH, "num_hidden_layers": fx.layers,
        "num_key_value_heads": NKV, "rms_norm_eps": 1e-6, "tie_word_embeddings": fx.tied, "vocab_size": V,
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [2, 1, 1], "rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25},
    })
}

fn config(fx: &Fx, layout: Layout) -> J {
    let mut c = if layout == Layout::OriginalText {
        let mut t = text_config(fx);
        t["architectures"] = json!(["Qwen3_5ForCausalLM"]);
        t
    } else {
        json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "image_token_id": 300, "text_config": text_config(fx),
            "tie_word_embeddings": fx.tied, "vision_config": {"depth": 2, "hidden_size": 16},
        })
    };
    if fx.bits > 0 {
        c["quantization"] = json!({"group_size": GROUP, "bits": fx.bits, "mode": "affine"});
        c["quantization_config"] = c["quantization"].clone();
    }
    c
}

fn enc(dt: StDtype, v: &[f32]) -> Vec<u8> {
    match dt {
        StDtype::F32 => f32_bytes(v),
        _ => bf16_bytes(v),
    }
}

fn quantized(fx_bits: u32, t: &Ten) -> Option<QuantizedRef> {
    (fx_bits > 0 && matches!(t.role, Role::Lin(_) | Role::Cols(_))).then(|| quantize_ref(&t.vals, t.rows, t.cols, fx_bits, GROUP, StDtype::BF16).unwrap())
}

struct Raw(String, StDtype, Vec<usize>, Vec<u8>);

/// `sibling(".weight" name, other)`: the scales and biases next to a weight.
fn sibling(name: &str, what: &str) -> String {
    format!("{}.{what}", name.trim_end_matches(".weight"))
}

fn raws(fx: &Fx, layout: Layout, ts: &[Ten]) -> Vec<Raw> {
    let mut out = Vec::new();
    for t in ts {
        let name = folder_name(layout, &t.hf);
        if let Some(q) = quantized(fx.bits, t) {
            out.push(Raw(name.clone(), StDtype::U32, vec![t.rows, t.cols * fx.bits as usize / 32], q.packed));
            out.push(Raw(sibling(&name, "scales"), StDtype::BF16, vec![t.rows, t.cols / GROUP], q.scales));
            out.push(Raw(sibling(&name, "biases"), StDtype::BF16, vec![t.rows, t.cols / GROUP], q.biases));
            continue;
        }
        let original = layout != Layout::Mlx;
        let (shape, vals) = match &t.role {
            Role::Lin(_) | Role::Cols(_) => (vec![t.rows, t.cols], t.vals.clone()),
            Role::Conv(_) if original => (vec![t.rows, 1, t.cols], t.vals.clone()),
            Role::Conv(_) => (vec![t.rows, t.cols, 1], t.vals.clone()),
            Role::Norm if original => (vec![t.cols], t.vals.iter().map(|x| x - 1.0).collect()),
            _ => (vec![t.cols], t.vals.clone()),
        };
        // the published folders keep `A_log` in F32
        let dt = if matches!(t.role, Role::ALog(_)) { StDtype::F32 } else { fx.dt };
        out.push(Raw(name, dt, shape, enc(dt, &vals)));
    }
    // what the loader must leave alone: the vision tower, and the multi-token-prediction block of the original files
    if layout != Layout::OriginalText {
        let v = if layout == Layout::Mlx { "vision_tower.patch_embed.proj.weight" } else { "model.visual.patch_embed.proj.weight" };
        out.push(Raw(v.into(), StDtype::BF16, vec![2, 3], bf16_bytes(&[1.0; 6])));
    }
    if layout != Layout::Mlx {
        out.push(Raw("mtp.norm.weight".into(), StDtype::BF16, vec![E], bf16_bytes(&[0.5; E])));
    }
    out
}

fn write_folder_with(cfg: &J, raws: &[Raw], mlx: bool) -> TmpDir {
    let d = tmp_dir("a71-dir");
    std::fs::write(d.path.join("config.json"), serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = raws.iter().map(|r| (r.0.as_str(), r.1, r.2.as_slice(), r.3.as_slice())).collect();
    write_safetensors(&d.path.join("model.safetensors"), &list, Some(if mlx { "mlx" } else { "pt" }));
    d
}

pub(super) fn write_folder(fx: &Fx, layout: Layout, ts: &[Ten]) -> TmpDir {
    write_folder_with(&config(fx, layout), &raws(fx, layout, ts), layout == Layout::Mlx)
}

// ---------------------------------------------------------------------------------------------------------------------
// the expected GGUF
// ---------------------------------------------------------------------------------------------------------------------

/// The matrix with its columns taken in `order`: the codes one by one, the scale and the bias of a group with its codes.
fn cols_moved(q: &QuantizedRef, rows: usize, cols: usize, order: &[usize]) -> QuantizedRef {
    let (mut codes, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
    let per_row = cols / GROUP;
    for r in 0..rows {
        for c in 0..cols {
            codes.push(q.q[r * cols + order[c]]);
        }
        for g in 0..per_row {
            let from = r * per_row + order[g * GROUP] / GROUP;
            scales.extend(&q.scales[2 * from..2 * from + 2]);
            biases.extend(&q.biases[2 * from..2 * from + 2]);
        }
    }
    QuantizedRef { packed: Vec::new(), scales, biases, q: codes }
}

fn picked(v: &[f32], rows: usize, cols: usize, by_row: &[usize], by_col: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(v.len());
    for r in 0..rows {
        let r = if by_row.is_empty() { r } else { by_row[r] };
        for c in 0..cols {
            out.push(v[r * cols + if by_col.is_empty() { c } else { by_col[c] }]);
        }
    }
    out
}

fn twin_tensors(bits: u32, dt: StDtype, ts: &[Ten]) -> Vec<Tw> {
    let ty = if dt == StDtype::F32 { 0 } else { 30 };
    let quant = |q: &QuantizedRef, t: &Ten, perm: Option<&[usize]>| match bits {
        4 => (3u32, q4_1_twin(q, t.rows, t.cols, GROUP, StDtype::BF16, perm)),
        8 => (8u32, q8_0_twin(q, t.rows, t.cols, GROUP, StDtype::BF16, perm)),
        b => panic!("no twin for {b} bits"),
    };
    ts.iter()
        .map(|t| {
            let flat = |v: Vec<f32>| (t.gg.clone(), vec![t.cols], 0u32, f32_bytes(&v));
            match &t.role {
                Role::Lin(p) => match quantized(bits, t) {
                    Some(q) => {
                        let (ty, b) = quant(&q, t, (!p.is_empty()).then_some(p.as_slice()));
                        (t.gg.clone(), vec![t.cols, t.rows], ty, b)
                    }
                    None => (t.gg.clone(), vec![t.cols, t.rows], ty, enc(dt, &picked(&t.vals, t.rows, t.cols, p, &[]))),
                },
                Role::Cols(o) => match quantized(bits, t) {
                    Some(q) => {
                        let (ty, b) = quant(&cols_moved(&q, t.rows, t.cols, o), t, None);
                        (t.gg.clone(), vec![t.cols, t.rows], ty, b)
                    }
                    None => (t.gg.clone(), vec![t.cols, t.rows], ty, enc(dt, &picked(&t.vals, t.rows, t.cols, &[], o))),
                },
                Role::Conv(p) => (t.gg.clone(), vec![t.cols, t.rows], 0, f32_bytes(&picked(&t.vals, t.rows, t.cols, p, &[]))),
                Role::Norm | Role::Plain => flat(t.vals.clone()),
                Role::Vector(p) => flat(p.iter().map(|i| t.vals[*i]).collect()),
                Role::ALog(p) => flat(p.iter().map(|i| -((t.vals[*i] as f64).exp()) as f32).collect()),
            }
        })
        .collect()
}

fn u(v: usize) -> Value {
    Value::U(v as u64)
}

fn f(v: f64) -> Value {
    Value::F(v as f32 as f64)
}

/// The keys llama.cpp's converter writes for this config (`conversion/qwen.py` b13683), those the loader does not read left out.
fn q35_meta(fx: &Fx) -> Vec<(String, Value)> {
    let k = |s: &str| format!("qwen35.{s}");
    let mut m = vec![
        ("general.architecture".to_string(), Value::S("qwen35".into())),
        (k("block_count"), u(fx.layers)),
        (k("context_length"), u(512)),
        (k("embedding_length"), u(E)),
        (k("feed_forward_length"), u(FF)),
        (k("attention.head_count"), u(NH)),
        (k("attention.head_count_kv"), u(NKV)),
        (k("attention.layer_norm_rms_epsilon"), f(1e-6)),
        (k("attention.key_length"), u(HD)),
        (k("attention.value_length"), u(HD)),
        (k("rope.freq_base"), f(THETA)),
        (k("rope.dimension_count"), u(8)),
        (k("rope.dimension_sections"), Value::A([2, 1, 1, 0].into_iter().map(Value::I).collect())),
        (k("ssm.conv_kernel"), u(CONV_K)),
        (k("ssm.state_size"), u(S)),
        (k("ssm.group_count"), u(fx.h_k)),
        (k("ssm.time_step_rank"), u(fx.h_v)),
        (k("ssm.inner_size"), u(S * fx.h_v)),
        (k("full_attention_interval"), u(4)),
    ];
    m.extend(q35_tok());
    m
}

/// The toy ChatML vocabulary with the pre-tokenizer of the family.
fn q35_tok() -> Vec<(String, Value)> {
    let mut m = toy_tokenizer_meta(&TinySpec { vocab: V, ..spec_qwen3() });
    for (k, v) in m.iter_mut() {
        if k == "tokenizer.ggml.pre" {
            *v = Value::S("qwen35".into());
        }
    }
    m.push(("tokenizer.chat_template".into(), Value::S(Q35_TEMPLATE.into())));
    m
}

pub(super) fn q35_opts() -> BuildOpts {
    BuildOpts { tokenizer_meta: Some(q35_tok()), ..Default::default() }
}

fn write_twin(meta: &[(String, Value)], ts: &[Tw]) -> (TmpDir, PathBuf) {
    let d = tmp_dir("a71-twin");
    let p = d.path.join("twin.gguf");
    write_gguf_file(&p, meta, ts);
    (d, p)
}

// ---------------------------------------------------------------------------------------------------------------------
// running and comparing
// ---------------------------------------------------------------------------------------------------------------------

/// What a session holds after `n` tokens: the logits, the KV rows of the layers that have some, the recurrent state.
#[derive(PartialEq)]
struct Out {
    logits: Vec<u32>,
    kv: Vec<u16>,
    rec: Vec<u8>,
}

fn collect(m: &Model, s: &Session, n: usize) -> Out {
    let (k, v) = s.kv();
    let w = n * m.cfg.n_kv * m.cfg.head_dim;
    let kv = k.iter().zip(v).filter(|(k, v)| k.len() >= w && v.len() >= w).flat_map(|(k, v)| k[..w].iter().chain(&v[..w]).copied()).collect();
    Out { logits: s.logits.iter().map(|x| x.to_bits()).collect(), kv, rec: s.rec.as_ref().map(|r| r.bytes()).unwrap_or_default() }
}

fn run(m: &Model, toks: &[u32], batch: bool) -> Out {
    let mut s = m.new_session(128);
    if batch {
        m.forward_batch(&mut s, toks, 0, true);
    } else {
        for (i, t) in toks.iter().enumerate() {
            m.forward(&mut s, *t, i, i + 1 == toks.len());
        }
    }
    collect(m, &s, toks.len())
}

fn same_out(a: &Out, b: &Out, what: &str) -> Result<(), String> {
    if a.logits.is_empty() || a.logits.iter().any(|x| !f32::from_bits(*x).is_finite()) {
        return Err(format!("{what}: no finite logits"));
    }
    if a.logits != b.logits {
        return Err(format!("{what}: the logits differ"));
    }
    if a.kv != b.kv {
        return Err(format!("{what}: the KV bytes differ"));
    }
    if a.rec != b.rec {
        return Err(format!("{what}: the recurrent state differs"));
    }
    Ok(())
}

/// The folder and the twin as models: batch and token by token, with and without the repacked kernels.
fn same_engine(dir: &Path, opts: &dyn Fn() -> BuildOpts, twin: &Path) -> Result<(), String> {
    let _g = engine_lock();
    let toks = prompt();
    for repack in [false, true] {
        let a = Model::from_gguf(build_virtual_gguf(dir, &opts())?, repack)?;
        let b = Model::load_with(twin, repack)?;
        for batch in [true, false] {
            same_out(&run(&a, &toks, batch), &run(&b, &toks, batch), &format!("repack {repack}, batch {batch}"))?;
        }
    }
    Ok(())
}

fn check_q35(fx: &Fx, layout: Layout) -> Result<(), String> {
    let ts = tensors(fx);
    let dir = write_folder(fx, layout, &ts);
    let virt = build_virtual_gguf(&dir.path, &q35_opts())?;
    let (_g, twin) = write_twin(&q35_meta(fx), &twin_tensors(fx.bits, fx.dt, &ts));
    same_gguf(&virt, &Gguf::open(&twin)?)?;
    same_engine(&dir.path, &q35_opts, &twin)
}

// ---------------------------------------------------------------------------------------------------------------------
// Qwen3.5
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn qwen35_folders_equal_their_gguf_twin() {
    let cases = [
        ("4-bit, one value head per key head (the 0.8B)", fx(2, 2)),
        ("4-bit, three value heads per key head", fx(2, 6)),
        ("4-bit, two value heads per key head (the 4B and the 9B), untied", Fx { tied: false, ..fx(4, 8) }),
        ("8-bit, two value heads per key head", Fx { bits: 8, ..fx(4, 8) }),
        ("float", Fx { bits: 0, ..fx(2, 6) }),
        ("8 layers", Fx { layers: 8, ..fx(2, 4) }),
    ];
    for (name, x) in cases {
        check_q35(&x, Layout::Mlx).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The original repository (offset norms, the other axis order of the convolution, other prefixes, an MTP block) and the MLX conversion of the same
/// weights become the same GGUF, byte for byte; so does the text-only export.
#[test]
fn the_original_layout_equals_the_mlx_one() {
    for h_v in [2usize, 6] {
        let x = Fx { bits: 0, tied: false, ..fx(2, h_v) };
        let ts = tensors(&x);
        let mlx = build_virtual_gguf(&write_folder(&x, Layout::Mlx, &ts).path, &q35_opts()).unwrap();
        for layout in [Layout::Original, Layout::OriginalText] {
            let other = build_virtual_gguf(&write_folder(&x, layout, &ts).path, &q35_opts()).unwrap();
            same_gguf(&mlx, &other).unwrap_or_else(|e| panic!("{layout:?}, {h_v} value heads: {e}"));
        }
        check_q35(&x, Layout::Original).unwrap();
    }
}

#[test]
fn the_head_order_is_the_one_the_engine_pairs() {
    assert_eq!(qwen35_dir::tiled_order(16, 16), None);
    assert_eq!(qwen35_dir::tiled_order(2, 6), Some(vec![0, 3, 1, 4, 2, 5]));
    // the 4B and the 9B: key head 0 owns the folder's value heads 0 and 1, which the engine wants at 0 and 16
    let o = qwen35_dir::tiled_order(16, 32).unwrap();
    assert_eq!((o[0], o[16], o[1], o[17], o[15], o[31]), (0, 1, 2, 3, 30, 31));
}

#[test]
fn qwen35_config_checks() {
    for layout in [Layout::Mlx, Layout::Original, Layout::OriginalText] {
        let facts = check_config(&config(&fx(4, 8), layout)).unwrap();
        assert_eq!((facts.arch, facts.layers, facts.ctx, facts.bits), ("qwen35", 5, 512, Some(4)), "{layout:?}");
    }
    let with = |edit: &dyn Fn(&mut J)| {
        let mut c = config(&fx(4, 8), Layout::Mlx);
        edit(&mut c["text_config"]);
        code_of_check(&c)
    };
    // either way of saying where the full-attention layers are is enough
    assert_eq!(with(&|t| { t.as_object_mut().unwrap().remove("layer_types"); }), "accepted");
    assert_eq!(with(&|t| { t.as_object_mut().unwrap().remove("full_attention_interval"); }), "accepted");
    assert_eq!(with(&|t| { t["rope_parameters"].as_object_mut().unwrap().remove("mrope_section"); }), "accepted");
    for (key, value) in [
        ("layer_types", json!(["linear_attention", "full_attention", "linear_attention", "full_attention", "linear_attention"])),
        ("layer_types", json!(["linear_attention"])),
        ("full_attention_interval", json!(0)),
        ("full_attention_interval", json!(3)),
        ("attention_bias", json!(true)),
        ("attn_output_gate", json!(false)),
        ("hidden_act", json!("gelu")),
        ("linear_value_head_dim", json!(16)),
        ("linear_num_value_heads", json!(6)),
        ("linear_num_key_heads", json!(0)),
        ("linear_key_head_dim", json!(null)),
        ("linear_conv_kernel_dim", json!(1)),
        ("rope_parameters", json!({"rope_type": "default", "partial_rotary_factor": 0.25})),
        ("rope_parameters", json!({"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 1.5})),
        ("rope_parameters", json!({"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]})),
    ] {
        assert_eq!(with(&|t| t[key] = value.clone()), "err_hf_config", "{key} = {value}");
    }
    assert_eq!(with(&|t| t["num_experts"] = json!(8)), "err_mlx_moe");
    assert_eq!(with(&|t| t["rope_parameters"] = json!({"rope_type": "yarn", "rope_theta": 1e7, "factor": 4.0, "original_max_position_embeddings": 64})), "err_hf_rope");
    // the outer config decides nothing on its own: another text model, or none, keeps the refusal it had
    assert_eq!(with(&|t| t["model_type"] = json!("qwen3")), "err_mlx_vision");
    let mut c = config(&fx(4, 8), Layout::Mlx);
    c.as_object_mut().unwrap().remove("text_config");
    assert_eq!(code_of_check(&c), "err_mlx_vision");
}

#[test]
fn a_broken_qwen35_folder_is_refused() {
    let x = fx(2, 6);
    let ts = tensors(&x);
    let build = |edit: &dyn Fn(&mut Vec<Raw>)| {
        let mut r = raws(&x, Layout::Mlx, &ts);
        edit(&mut r);
        let d = write_folder_with(&config(&x, Layout::Mlx), &r, true);
        build_virtual_gguf(&d.path, &q35_opts()).map(|_| "built".to_string()).unwrap_or_else(|e| code(&e))
    };
    let at = |r: &mut Vec<Raw>, end: &str| r.iter().position(|t| t.0.ends_with(end)).unwrap();
    assert_eq!(build(&|_| {}), "built");
    assert_eq!(build(&|r| { let i = at(r, "layers.1.linear_attn.A_log"); r.remove(i); }), "err_hf_config");
    assert_eq!(build(&|r| { let i = at(r, "layers.3.self_attn.q_norm.weight"); r.remove(i); }), "err_hf_config");
    // one convolution in the other layout, and one in no known layout
    assert_eq!(build(&|r| { let i = at(r, "layers.1.linear_attn.conv1d.weight"); r[i].2.swap(1, 2); }), "err_hf_config");
    assert_eq!(build(&|r| { let i = at(r, "layers.0.linear_attn.conv1d.weight"); let n = r[i].2[0]; r[i].2 = vec![n * 2, 2, 1]; }), "err_hf_config");
}

/// A float folder also becomes a GGUF FILE (`convert.rs`), with the same tensors as the loader's.
#[test]
fn a_float_qwen35_folder_converts_to_a_gguf_file() {
    let x = Fx { bits: 0, ..fx(2, 6) };
    let ts = tensors(&x);
    let dir = write_folder(&x, Layout::Original, &ts);
    let out = tmp_dir("a71-conv");
    let path = out.path.join("m.gguf");
    let opts = convert::ConvertOpts { tokenizer_meta: Some(q35_tok()), ..Default::default() };
    convert::convert(&dir.path, &path, &opts).unwrap();
    let (file, virt) = (Gguf::open(&path).unwrap(), build_virtual_gguf(&dir.path, &q35_opts()).unwrap());
    // the convolution is F32 in every conversion: it does not make the file a mix of types
    assert_eq!(file.u64("general.file_type"), Ok(32));
    assert_eq!(file.tensors.len(), virt.tensors.len());
    for (name, a) in &virt.tensors {
        let b = &file.tensors[name];
        assert_eq!((&a.dims, a.ggml_type), (&b.dims, b.ggml_type), "{name}");
        let size = if a.ggml_type == 0 { 4 } else { 2 };
        let n = a.dims.iter().product::<usize>() * size;
        assert_eq!(virt.mmap.get(a.offset..a.offset + n), file.mmap.get(b.offset..b.offset + n), "{name}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// YaRN: Ministral 3 and Qwen3 (DeepSeek-R1-0528-Qwen3-8B)
// ---------------------------------------------------------------------------------------------------------------------

/// Heads of the dense models below: `head_dim` is not `hidden_size / heads`.
const DH: usize = 4;
const DKV: usize = 2;

/// llama.cpp's Q/K row order for one tensor (`LlamaModel.permute`), written as the two nested loops of its reshape.
fn llama_rows(rows: usize, heads: usize) -> Vec<usize> {
    let per = rows / heads;
    let mut v = Vec::new();
    for h in 0..heads {
        for pair in 0..per / 2 {
            v.push(h * per + pair);
            v.push(h * per + per / 2 + pair);
        }
    }
    v
}

fn dense_tensors(ministral: bool, seed: u64) -> Vec<Ten> {
    let mut g = Gen { seed, k: 0, dt: StDtype::BF16, out: Vec::new() };
    let plain = || Role::Lin(Vec::new());
    let (q, k) = (DH * HD, DKV * HD);
    let (pq, pk) = if ministral { (llama_rows(q, DH), llama_rows(k, DKV)) } else { (Vec::new(), Vec::new()) };
    g.lin("embed_tokens.weight".into(), "token_embd.weight".into(), V, E, plain());
    for i in 0..2 {
        let l = |s: &str| format!("layers.{i}.{s}");
        let b = |s: &str| format!("blk.{i}.{s}");
        g.push(l("input_layernorm.weight"), b("attn_norm.weight"), 1, E, 0.3, 1.0, Role::Plain);
        g.push(l("post_attention_layernorm.weight"), b("ffn_norm.weight"), 1, E, 0.3, 1.0, Role::Plain);
        g.lin(l("self_attn.q_proj.weight"), b("attn_q.weight"), q, E, Role::Lin(pq.clone()));
        g.lin(l("self_attn.k_proj.weight"), b("attn_k.weight"), k, E, Role::Lin(pk.clone()));
        g.lin(l("self_attn.v_proj.weight"), b("attn_v.weight"), k, E, plain());
        g.lin(l("self_attn.o_proj.weight"), b("attn_output.weight"), E, q, plain());
        g.lin(l("mlp.gate_proj.weight"), b("ffn_gate.weight"), FF, E, plain());
        g.lin(l("mlp.up_proj.weight"), b("ffn_up.weight"), FF, E, plain());
        g.lin(l("mlp.down_proj.weight"), b("ffn_down.weight"), E, FF, plain());
        if !ministral {
            g.push(l("self_attn.q_norm.weight"), b("attn_q_norm.weight"), 1, HD, 0.3, 1.0, Role::Plain);
            g.push(l("self_attn.k_norm.weight"), b("attn_k_norm.weight"), 1, HD, 0.3, 1.0, Role::Plain);
        }
    }
    g.push("norm.weight".into(), "output_norm.weight".into(), 1, E, 0.3, 1.0, Role::Plain);
    if !ministral {
        g.lin("lm_head.weight".into(), "output.weight".into(), V, E, plain());
    }
    g.out
}

/// The original context is 8 so that the prompt of the tests (37 tokens) reaches the positions where the attention temperature is not 1.
fn ministral_cfg() -> J {
    json!({
        "architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3", "vision_config": {"model_type": "pixtral"},
        "quantization": {"group_size": GROUP, "bits": 4, "mode": "affine"},
        "text_config": {
            "head_dim": HD, "hidden_act": "silu", "hidden_size": E, "intermediate_size": FF, "max_position_embeddings": 512, "model_type": "ministral3",
            "num_attention_heads": DH, "num_hidden_layers": 2, "num_key_value_heads": DKV, "rms_norm_eps": 1e-5, "sliding_window": null,
            "tie_word_embeddings": true, "vocab_size": V,
            "rope_parameters": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 8, "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn"},
        },
    })
}

/// The config of the DeepSeek distill: `attn_factor`, not the `attention_factor` of transformers, and no betas.
fn yarn_qwen3_cfg() -> J {
    json!({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "head_dim": HD, "hidden_act": "silu", "hidden_size": E, "intermediate_size": FF,
        "max_position_embeddings": 512, "num_attention_heads": DH, "num_hidden_layers": 2, "num_key_value_heads": DKV, "rms_norm_eps": 1e-6,
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128, "attn_factor": 0.8782488562869419}, "rope_theta": 1000000.0,
        "tie_word_embeddings": false, "vocab_size": V, "quantization": {"group_size": GROUP, "bits": 4},
    })
}

fn dense_meta(arch: &str, eps: f64) -> Vec<(String, Value)> {
    let k = |s: &str| format!("{arch}.{s}");
    let mut m = vec![
        ("general.architecture".to_string(), Value::S(arch.into())),
        (k("block_count"), u(2)),
        (k("context_length"), u(512)),
        (k("embedding_length"), u(E)),
        (k("feed_forward_length"), u(FF)),
        (k("attention.head_count"), u(DH)),
        (k("attention.head_count_kv"), u(DKV)),
        (k("attention.layer_norm_rms_epsilon"), f(eps)),
        (k("attention.key_length"), u(HD)),
        (k("attention.value_length"), u(HD)),
        (k("rope.freq_base"), f(1e6)),
        (k("rope.scaling.type"), Value::S("yarn".into())),
    ];
    if arch == "mistral3" {
        m.extend([
            (k("rope.dimension_count"), u(HD)),
            (k("rope.scaling.factor"), f(16.0)),
            (k("rope.scaling.original_context_length"), u(8)),
            (k("rope.scaling.yarn_beta_fast"), f(32.0)),
            (k("rope.scaling.yarn_beta_slow"), f(1.0)),
            (k("rope.scaling.yarn_log_multiplier"), f(1.0)),
            (k("attention.temperature_scale"), f(0.1)),
        ]);
    } else {
        m.extend([(k("rope.scaling.factor"), f(4.0)), (k("rope.scaling.original_context_length"), u(128)), (k("rope.scaling.attn_factor"), f(0.8782488562869419))]);
    }
    m
}

/// 256 bytes, the control tokens of the tekken format, plain extras.
fn tekken_tok() -> Vec<(String, Value)> {
    let base = toy_tokenizer_meta(&TinySpec { vocab: V, ..spec_qwen3() });
    let Some((_, Value::A(all))) = base.iter().find(|(k, _)| k == "tokenizer.ggml.tokens") else { panic!("no tokens") };
    let mut tokens: Vec<Value> = all[..256].to_vec();
    let mut types = vec![Value::I(1); 256];
    for s in ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"] {
        tokens.push(Value::S(s.into()));
        types.push(Value::I(3));
    }
    while tokens.len() < V {
        tokens.push(Value::S(format!("extra{}", tokens.len())));
        types.push(Value::I(1));
    }
    vec![
        ("tokenizer.ggml.model".into(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::S("tekken".into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens)),
        ("tokenizer.ggml.merges".into(), Value::A(vec![Value::S("z z".into())])),
        ("tokenizer.ggml.token_type".into(), Value::A(types)),
        ("tokenizer.ggml.bos_token_id".into(), u(256)),
        ("tokenizer.ggml.eos_token_id".into(), u(257)),
        ("tokenizer.ggml.add_bos_token".into(), Value::B(true)),
        ("tokenizer.chat_template".into(), Value::S(MINISTRAL_TEMPLATE.into())),
    ]
}

fn check_dense(ministral: bool) -> Result<(), String> {
    let ts = dense_tensors(ministral, 11);
    let x = Fx { bits: 4, ..fx(2, 2) };
    let layout = if ministral { Layout::Mlx } else { Layout::OriginalText };
    let mut rs = raws(&x, layout, &ts);
    if ministral {
        rs.push(Raw("multi_modal_projector.norm.weight".into(), StDtype::BF16, vec![4], bf16_bytes(&[1.0; 4])));
    }
    let cfg = if ministral { ministral_cfg() } else { yarn_qwen3_cfg() };
    let dir = write_folder_with(&cfg, &rs, true);
    let tok = if ministral { tekken_tok() } else { toy_tokenizer_meta(&TinySpec { vocab: V, ..spec_qwen3() }) };
    let opts = || BuildOpts { tokenizer_meta: Some(tok.clone()), ..Default::default() };
    let mut meta = if ministral { dense_meta("mistral3", 1e-5) } else { dense_meta("qwen3", 1e-6) };
    meta.extend(tok.clone());
    let (_g, twin) = write_twin(&meta, &twin_tensors(4, StDtype::BF16, &ts));
    same_gguf(&build_virtual_gguf(&dir.path, &opts())?, &Gguf::open(&twin)?)?;
    same_engine(&dir.path, &opts, &twin)
}

#[test]
fn a_ministral_folder_equals_its_gguf_twin() {
    check_dense(true).unwrap();
}

#[test]
fn a_yarn_qwen3_folder_equals_its_gguf_twin() {
    check_dense(false).unwrap();
}

#[test]
fn yarn_config_checks() {
    let facts = check_config(&ministral_cfg()).unwrap();
    assert_eq!((facts.arch, facts.layers, facts.bits), ("mistral3", 2, Some(4)));
    assert_eq!(check_config(&yarn_qwen3_cfg()).unwrap().arch, "qwen3");
    let min = |key: &str, v: J| {
        let mut c = ministral_cfg();
        c["text_config"]["rope_parameters"][key] = v;
        code_of_check(&c)
    };
    // the engine reads other betas for Ministral 3 (it takes them from the file)
    assert_eq!(min("beta_fast", json!(16.0)), "accepted");
    for (k, v) in [
        ("factor", json!(null)),
        ("factor", json!(1.0)),
        ("factor", json!("16")),
        ("original_max_position_embeddings", json!(null)),
        ("mscale", json!(0.5)),
        ("mscale_all_dim", json!(null)),
        ("llama_4_scaling_beta", json!(null)),
        ("truncate", json!(false)),
        ("extrapolation_factor", json!(2.0)),
        ("rope_type", json!("default")),
        ("rope_type", json!("linear")),
    ] {
        assert_eq!(min(k, v.clone()), "err_hf_rope", "{k} = {v}");
    }
    let dense = |key: &str, v: J| {
        let mut c = yarn_qwen3_cfg();
        c["rope_scaling"][key] = v;
        code_of_check(&c)
    };
    assert_eq!(dense("beta_fast", json!(32)), "accepted");
    assert_eq!(dense("beta_fast", json!(16)), "err_hf_rope", "the dense path has the beta written in");
    assert_eq!(dense("beta_slow", json!(2)), "err_hf_rope");
    assert_eq!(dense("attention_factor", json!(-1.0)), "err_hf_rope");
    // a Llama with yarn is still refused, and so is every other text model of a `mistral3` config
    let mut c = yarn_qwen3_cfg();
    (c["model_type"], c["architectures"]) = (json!("llama"), json!(["LlamaForCausalLM"]));
    assert_eq!(code_of_check(&c), "err_hf_rope");
    for other in ["mistral", "mistral4"] {
        let mut c = ministral_cfg();
        c["text_config"]["model_type"] = json!(other);
        assert_eq!(code_of_check(&c), "err_mlx_vision", "{other}");
    }
    for (k, v) in [("is_causal", json!(false)), ("sliding_window", json!(64)), ("head_dim", json!(null)), ("hidden_act", json!("gelu"))] {
        let mut c = ministral_cfg();
        c["text_config"][k] = v.clone();
        assert_eq!(code_of_check(&c), "err_hf_config", "{k} = {v}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the tokenizer files
// ---------------------------------------------------------------------------------------------------------------------

/// A toy `tokenizer.json` with the pre-tokenizer of one of the families (the normalizer of the published file).
fn tok_json(regex: &str, nfc: bool, added: &[(&str, bool)]) -> String {
    let mut j: J = serde_json::from_str(&toy_tokenizer_json(8, added)).unwrap();
    j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(regex);
    if !nfc {
        j["normalizer"] = J::Null;
    }
    j.to_string()
}

const CHATML: [(&str, bool); 3] = [("<|im_start|>", true), ("<|im_end|>", true), ("<|endoftext|>", true)];
const TEKKEN: [(&str, bool); 6] = [("<s>", true), ("</s>", true), ("[INST]", true), ("[/INST]", true), ("[SYSTEM_PROMPT]", true), ("[/SYSTEM_PROMPT]", true)];

fn meta_of(regex: &str, arch: &str) -> Result<Vec<(String, Value)>, String> {
    let d = tmp_dir("a71-tok");
    let tekken = arch == "mistral3";
    write_text(&d.path, "tokenizer.json", &if tekken { tok_json(regex, false, &TEKKEN) } else { tok_json(regex, true, &CHATML) });
    write_text(&d.path, "tokenizer_config.json", &if tekken { json!({"bos_token": "<s>", "eos_token": "</s>"}) } else { json!({"eos_token": "<|im_end|>"}) }.to_string());
    tokenizer_meta(&d.path, arch, 0)
}

fn get<'a>(m: &'a [(String, Value)], k: &str) -> Option<&'a Value> {
    m.iter().find(|(n, _)| n == k).map(|(_, v)| v)
}

#[test]
fn the_pretokenizer_follows_the_family() {
    let m = meta_of(REGEX_QWEN35, "qwen35").unwrap();
    assert_eq!(get(&m, "tokenizer.ggml.pre").and_then(Value::as_str), Some("qwen35"));
    assert!(matches!(get(&m, "tokenizer.ggml.add_bos_token"), Some(Value::B(false))));
    let m = meta_of(REGEX_TEKKEN, "mistral3").unwrap();
    assert_eq!(get(&m, "tokenizer.ggml.pre").and_then(Value::as_str), Some("tekken"));
    // neither file nor config of the published folder says it; llama.cpp adds the BOS for every tekken vocabulary
    assert!(matches!(get(&m, "tokenizer.ggml.add_bos_token"), Some(Value::B(true))));
    // a regex under the wrong architecture is refused, never relabelled
    for (regex, arch) in [(REGEX_QWEN2, "qwen35"), (REGEX_QWEN35, "qwen3"), (REGEX_QWEN35, "llama"), (REGEX_QWEN35, "phi3"), (REGEX_TEKKEN, "llama"), (REGEX_TEKKEN, "phi3"), (REGEX_TEKKEN, "gemma3"), (REGEX_QWEN2, "mistral3")] {
        assert_eq!(code(&meta_of(regex, arch).err().unwrap_or_default()), "err_hf_pretok", "{arch}: {regex}");
    }
}

/// The regexes themselves, copied a second time from the published `tokenizer.json` files (Qwen3.5-0.8B-4bit and Ministral-3-3B-Instruct-2512-4bit).
#[test]
fn the_two_regexes_are_the_published_ones() {
    assert_eq!(REGEX_QWEN35, concat!("(?i:'s|'t|'re|'ve|'m|'ll|'d)", r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+", r"|\p{N}", r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*", r"|\s*[\r\n]+", r"|\s+(?!\S)", r"|\s+"));
    assert_eq!(
        REGEX_TEKKEN,
        concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
            r"|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
            r"|\s*[\r\n]+",
            r"|\s+(?!\S)",
            r"|\s+"
        )
    );
}

/// A whole folder with its tokenizer files: `inspect` describes it, the model loads through the public door and encodes text.
#[test]
fn a_whole_folder_loads_with_its_own_tokenizer() {
    let _g = engine_lock();
    let x = fx(2, 6);
    let dir = write_folder(&x, Layout::Mlx, &tensors(&x));
    write_text(&dir.path, "tokenizer.json", &tok_json(REGEX_QWEN35, true, &CHATML));
    write_text(&dir.path, "tokenizer_config.json", &json!({"eos_token": "<|im_end|>"}).to_string());
    write_text(&dir.path, "chat_template.jinja", Q35_TEMPLATE);
    let facts = inspect(&dir.path).unwrap();
    assert_eq!((facts.arch, facts.quant(), facts.layers), ("qwen35", "4bit", 5));
    let m = Model::load_with(&dir.path, false).unwrap();
    assert_eq!(m.cfg.n_vocab, V, "the vocabulary is padded to the embedding");
    // the vocabulary of the toy file: `h`, `i` are bytes and no merge joins them
    assert_eq!(m.tok.encode_plain("hi"), vec![b'h' as u32, b'i' as u32]);

    let ts = dense_tensors(true, 11);
    let dir = write_folder_with(&ministral_cfg(), &raws(&x, Layout::Mlx, &ts), true);
    write_text(&dir.path, "tokenizer.json", &tok_json(REGEX_TEKKEN, false, &TEKKEN));
    write_text(&dir.path, "tokenizer_config.json", &json!({"bos_token": "<s>", "eos_token": "</s>"}).to_string());
    write_text(&dir.path, "chat_template.jinja", MINISTRAL_TEMPLATE);
    assert_eq!(inspect(&dir.path).unwrap().arch, "mistral3");
    assert_eq!(Model::load_with(&dir.path, false).unwrap().cfg.head_dim, HD);
}

// ---------------------------------------------------------------------------------------------------------------------
// real folders (ignored)
// ---------------------------------------------------------------------------------------------------------------------

/// `BURITI_TEST_A71_DIR=<folder>`: loads a downloaded folder and prints the ids and a greedy answer. The checks are weak on purpose (finite numbers, the
/// right capital in the answer): the comparison with llama.cpp is a separate step.
#[test]
#[ignore]
fn a71_real_folder_answers() {
    let Ok(dir) = std::env::var("BURITI_TEST_A71_DIR") else { panic!("set BURITI_TEST_A71_DIR") };
    let dir = PathBuf::from(dir);
    let facts = inspect(&dir).unwrap();
    println!("arch {} layers {} quant {} engine bytes {}", facts.arch, facts.layers, facts.quant(), facts.engine_bytes);
    let t0 = std::time::Instant::now();
    let m = Model::load(&dir).unwrap();
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    for text in ["Hello, world!", "S\u{e3}o Paulo \u{e9} uma cidade; 12345 caf\u{e9}s.", "\u{939}\u{93f}\u{902}\u{926}\u{940} \u{4f60}\u{597d}"] {
        println!("IDS {text:?} {:?}", m.tok.encode_plain(text));
    }
    let mut toks = m.tok.encode_plain("The capital of France is");
    assert!(!toks.is_empty());
    // the beginning-of-text token, as every chat prompt has it: the Gemma 3 4B folder answers " is is is" without it and " Paris" (85%) with it (a72)
    if let Some(b) = m.tok.bos() {
        toks.insert(0, b);
    }
    let n = toks.len();
    let mut s = m.new_session(n + 16);
    m.forward_batch(&mut s, &toks, 0, true);
    for i in 0..12 {
        assert!(s.logits.iter().all(|x| x.is_finite()));
        let best = s.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        toks.push(best);
        m.forward(&mut s, best, n + i, true);
    }
    let text = String::from_utf8_lossy(&toks[n..].iter().flat_map(|t| m.tok.token_bytes(*t)).collect::<Vec<u8>>()).into_owned();
    println!("GREEDY {text:?}");
    assert!(text.contains("Paris"), "{text}");
}

/// `BURITI_TEST_A71_DIR=<Qwen3.5 folder>`: the published norms are the effective ones (mean near 1), so the loader must not add one. No model is loaded.
#[test]
#[ignore]
fn a71_real_qwen35_norms_are_effective() {
    let Ok(dir) = std::env::var("BURITI_TEST_A71_DIR") else { panic!("set BURITI_TEST_A71_DIR") };
    let g = build_virtual_gguf(Path::new(&dir), &BuildOpts::default()).unwrap();
    let t = &g.tensors["output_norm.weight"];
    let n = t.dims[0];
    let v: Vec<f32> = g.mmap[t.offset..t.offset + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mean = v.iter().map(|x| x.abs() as f64).sum::<f64>() / n as f64;
    println!("mean of |output_norm| {mean}");
    assert!(mean > 0.3 && v.iter().all(|x| x.is_finite()));
}
