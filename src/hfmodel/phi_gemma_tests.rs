//! Round a21 (ROADMAP item 13): Phi-3 / Phi-3.5 / Phi-4-mini and Gemma 3 4B+ in float and MLX folders. The folders are written
//! by the tests (tiny random weights, Hugging Face naming) and turned into the virtual GGUF; the expected GGUF is written by
//! this file from the llama.cpp conventions (names, fused tensors, metadata keys, the `w + 1` of the Gemma norms) with the
//! repo's own GGUF writer, and the engine must give BIT-IDENTICAL logits and KV bytes for both, batch and token by token.
//! Nothing here reads a real model: the real files (Phi-3.5-mini 7.6 GB bf16, Gemma 3 4B bf16 8.6 GB) are not on this machine.
//!
//! Planted bugs (`BURITI_PLANT_A21_<NAME>=1`, see `plant` in arch.rs): PHI_ROWS, LONGROPE_SWAP, LONGROPE_ATTN, PHI_PARTIAL,
//! GEMMA_PREFIX, GEMMA_FACTOR, GEMMA_LOCAL_THETA, GEMMA_LAYERTYPES, GEMMA_DEFAULTS. Round a28: `BURITI_PLANT_A28_PHIWIN=1|2|3`
//! (`native/model.rs`).

use std::path::Path;

use serde_json::{json, Value as J};

use super::{build_virtual_gguf, check_config, gguf_arch_of_config, parse_hp, BuildOpts, GemmaHp, Rope};
use crate::errcode::code_of;
use crate::hfmodel::safetensors::{write_safetensors, StDtype};
use crate::hfmodel::testkit::{bf16_bytes, f16_bytes, f32_bytes, rand_f32, tmp_dir, TmpDir};
use crate::hfmodel::testkit_mlx::quantize_ref;
use crate::hfmodel::testkit_model::run::{batch, each, model_of, prompt, same, same_gguf, Out};
use crate::hfmodel::testkit_model::{q4_1_twin, round_to, write_gguf_file};
use crate::native::gguf::{Gguf, Value};
use crate::native::model::Model;

type Hf = Vec<(String, Vec<usize>, Vec<f32>)>;
type Tw = (String, Vec<usize>, u32, Vec<u8>);

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(uncoded) {e}"))
}

// ---------------------------------------------------------------------------------------------------------------------
// the tiny models
// ---------------------------------------------------------------------------------------------------------------------

const E: usize = 64;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 16;
const FF: usize = 96;
const V: usize = 300;

struct Gen {
    seed: u64,
    k: u64,
    dt: StDtype,
    out: Hf,
}

impl Gen {
    fn new(seed: u64, dt: StDtype) -> Gen {
        Gen { seed, k: 0, dt, out: Vec::new() }
    }
    fn vals(&mut self, n: usize, amp: f32, off: f32) -> Vec<f32> {
        self.k += 1;
        let s = self.seed.wrapping_mul(7919).wrapping_add(self.k * 104729 + 1);
        let dt = self.dt;
        rand_f32(s, n, amp).into_iter().map(|x| round_to(dt, x + off)).collect()
    }
    fn mat(&mut self, name: String, rows: usize, cols: usize) {
        let v = self.vals(rows * cols, 1.5 / (cols as f32).sqrt() * 1.7, 0.0);
        self.out.push((name, vec![rows, cols], v));
    }
    fn norm(&mut self, name: String, len: usize, off: f32) {
        let v = self.vals(len, 0.3, off);
        self.out.push((name, vec![len], v));
    }
}

/// Phi-3 in Hugging Face naming: fused `qkv_proj` (rows [Q | K | V]) and `gate_up_proj` (rows [gate | up]), untied head.
fn phi_hf(seed: u64, dt: StDtype) -> Hf {
    let mut g = Gen::new(seed, dt);
    let (qr, kr) = (NH * HD, NKV * HD);
    g.mat("model.embed_tokens.weight".into(), V, E);
    for i in 0..2 {
        let l = |s: &str| format!("model.layers.{i}.{s}");
        g.norm(l("input_layernorm.weight"), E, 1.0);
        g.norm(l("post_attention_layernorm.weight"), E, 1.0);
        g.mat(l("self_attn.qkv_proj.weight"), qr + 2 * kr, E);
        g.mat(l("self_attn.o_proj.weight"), E, qr);
        g.mat(l("mlp.gate_up_proj.weight"), 2 * FF, E);
        g.mat(l("mlp.down_proj.weight"), E, FF);
    }
    g.norm("model.norm.weight".into(), E, 1.0);
    g.mat("lm_head.weight".into(), V, E);
    g.out
}

const GL: usize = 3;

/// Gemma 3 in Hugging Face naming under `root` (`model` for the text-only layout, `language_model.model` for the 4B and larger).
fn gemma_hf(seed: u64, dt: StDtype, root: &str) -> Hf {
    let mut g = Gen::new(seed, dt);
    let (qr, kr) = (NH * HD, NKV * HD);
    g.mat(format!("{root}.embed_tokens.weight"), V, E);
    for i in 0..GL {
        let l = |s: &str| format!("{root}.layers.{i}.{s}");
        for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            g.norm(l(&format!("{n}.weight")), E, 0.0);
        }
        g.mat(l("self_attn.q_proj.weight"), qr, E);
        g.mat(l("self_attn.k_proj.weight"), kr, E);
        g.mat(l("self_attn.v_proj.weight"), kr, E);
        g.mat(l("self_attn.o_proj.weight"), E, qr);
        g.norm(l("self_attn.q_norm.weight"), HD, 0.0);
        g.norm(l("self_attn.k_norm.weight"), HD, 0.0);
        g.mat(l("mlp.gate_proj.weight"), FF, E);
        g.mat(l("mlp.up_proj.weight"), FF, E);
        g.mat(l("mlp.down_proj.weight"), E, FF);
    }
    g.norm(format!("{root}.norm.weight"), E, 0.0);
    g.out
}

fn vision_tensors() -> Hf {
    vec![
        ("vision_tower.vision_model.embeddings.patch_embedding.weight".into(), vec![4, 3], rand_f32(5, 12, 1.0)),
        ("multi_modal_projector.mm_input_projection_weight".into(), vec![8, E], rand_f32(6, 8 * E, 1.0)),
    ]
}

// ---------------------------------------------------------------------------------------------------------------------
// folders
// ---------------------------------------------------------------------------------------------------------------------

fn write_float_folder(cfg: &J, hf: &Hf) -> TmpDir {
    let d = tmp_dir("a21-float");
    std::fs::write(d.path.join("config.json"), serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
    let raws: Vec<(String, Vec<usize>, Vec<u8>)> = hf.iter().map(|(n, s, v)| (n.clone(), s.clone(), bf16_bytes(v))).collect();
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = raws.iter().map(|(n, s, b)| (n.as_str(), StDtype::BF16, s.as_slice(), b.as_slice())).collect();
    write_safetensors(&d.path.join("model.safetensors"), &list, Some("pt"));
    d
}

/// An MLX 4-bit folder (group 32): every 2-D tensor quantized, the 1-D tensors in f16.
fn write_mlx_folder(cfg: &J, hf: &Hf) -> TmpDir {
    let d = tmp_dir("a21-mlx");
    let mut c = cfg.clone();
    c["quantization"] = json!({"group_size": 32, "bits": 4});
    std::fs::write(d.path.join("config.json"), serde_json::to_vec_pretty(&c).unwrap()).unwrap();
    let mut raws: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (n, s, v) in hf {
        if s.len() == 2 {
            let q = quantize_ref(v, s[0], s[1], 4, 32, StDtype::F16).unwrap();
            let p = n.trim_end_matches(".weight");
            raws.push((n.clone(), StDtype::U32, vec![s[0], s[1] * 4 / 32], q.packed));
            raws.push((format!("{p}.scales"), StDtype::F16, vec![s[0], s[1] / 32], q.scales));
            raws.push((format!("{p}.biases"), StDtype::F16, vec![s[0], s[1] / 32], q.biases));
        } else {
            raws.push((n.clone(), StDtype::F16, s.clone(), f16_bytes(v)));
        }
    }
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = raws.iter().map(|(n, t, s, b)| (n.as_str(), *t, s.as_slice(), b.as_slice())).collect();
    write_safetensors(&d.path.join("model.safetensors"), &list, Some("mlx"));
    d
}

// ---------------------------------------------------------------------------------------------------------------------
// the expected GGUF, written from the converter's conventions
// ---------------------------------------------------------------------------------------------------------------------

type Enc = dyn Fn(usize, usize, &[f32]) -> (u32, Vec<u8>);

fn bf16_enc(_r: usize, _c: usize, v: &[f32]) -> (u32, Vec<u8>) {
    (30, bf16_bytes(v))
}

fn q4_enc(r: usize, c: usize, v: &[f32]) -> (u32, Vec<u8>) {
    let q = quantize_ref(v, r, c, 4, 32, StDtype::F16).unwrap();
    (3, q4_1_twin(&q, r, c, 32, StDtype::F16, None))
}

fn push2(out: &mut Vec<Tw>, enc: &Enc, name: &str, rows: usize, cols: usize, vals: &[f32]) {
    let (ty, bytes) = enc(rows, cols, vals);
    out.push((name.to_string(), vec![cols, rows], ty, bytes));
}

/// `split` writes the unfused tensors (`attn_q/k/v`, `ffn_gate`, `ffn_up`) the engine also reads: the rows of the fused HF
/// tensors are cut as Q, K, V and gate, up.
fn phi_twin(hf: &Hf, split: bool, swap_gate_up: bool, enc: &Enc) -> Vec<Tw> {
    let mut out: Vec<Tw> = Vec::new();
    for (name, shape, vals) in hf {
        let (blk, rest) = match name.strip_prefix("model.layers.").and_then(|r| r.split_once('.')) {
            Some((i, rest)) => (format!("blk.{i}."), rest),
            None => (String::new(), name.as_str()),
        };
        if shape.len() == 1 {
            let g = match rest {
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => "ffn_norm.weight",
                "model.norm.weight" => "output_norm.weight",
                other => panic!("unmapped 1-D tensor {other}"),
            };
            out.push((format!("{blk}{g}"), vec![shape[0]], 0, f32_bytes(vals)));
            continue;
        }
        let (rows, cols) = (shape[0], shape[1]);
        let (qr, kr) = (NH * HD, NKV * HD);
        match rest {
            "model.embed_tokens.weight" => push2(&mut out, enc, "token_embd.weight", rows, cols, vals),
            "lm_head.weight" => push2(&mut out, enc, "output.weight", rows, cols, vals),
            "self_attn.qkv_proj.weight" if !split => push2(&mut out, enc, &format!("{blk}attn_qkv.weight"), rows, cols, vals),
            "self_attn.qkv_proj.weight" => {
                for (n, from, len) in [("attn_q", 0, qr), ("attn_k", qr, kr), ("attn_v", qr + kr, kr)] {
                    push2(&mut out, enc, &format!("{blk}{n}.weight"), len, cols, &vals[from * cols..(from + len) * cols]);
                }
            }
            "self_attn.o_proj.weight" => push2(&mut out, enc, &format!("{blk}attn_output.weight"), rows, cols, vals),
            "mlp.gate_up_proj.weight" if !split => push2(&mut out, enc, &format!("{blk}ffn_up.weight"), rows, cols, vals),
            "mlp.gate_up_proj.weight" => {
                let (first, second) = (&vals[..FF * cols], &vals[FF * cols..]);
                let (gate, up) = if swap_gate_up { (second, first) } else { (first, second) };
                push2(&mut out, enc, &format!("{blk}ffn_gate.weight"), FF, cols, gate);
                push2(&mut out, enc, &format!("{blk}ffn_up.weight"), FF, cols, up);
            }
            "mlp.down_proj.weight" => push2(&mut out, enc, &format!("{blk}ffn_down.weight"), rows, cols, vals),
            other => panic!("unmapped 2-D tensor {other}"),
        }
    }
    out
}

/// Gemma 3: every 1-D tensor is a norm and is stored as `w + 1`, rounded to the dtype of the file, as F32.
fn gemma_twin(hf: &Hf, root: &str, dt: StDtype) -> Vec<Tw> {
    let mut out: Vec<Tw> = Vec::new();
    for (name, shape, vals) in hf {
        let (blk, rest) = match name.strip_prefix(&format!("{root}.layers.")).and_then(|r| r.split_once('.')) {
            Some((i, rest)) => (format!("blk.{i}."), rest.to_string()),
            None => (String::new(), name.strip_prefix(&format!("{root}.")).unwrap().to_string()),
        };
        if shape.len() == 1 {
            let g = match rest.as_str() {
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => "post_attention_norm.weight",
                "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
                "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
                "self_attn.q_norm.weight" => "attn_q_norm.weight",
                "self_attn.k_norm.weight" => "attn_k_norm.weight",
                "norm.weight" => "output_norm.weight",
                other => panic!("unmapped 1-D tensor {other}"),
            };
            let plus: Vec<f32> = vals.iter().map(|v| round_to(dt, v + 1.0)).collect();
            out.push((format!("{blk}{g}"), vec![shape[0]], 0, f32_bytes(&plus)));
            continue;
        }
        let g = match rest.as_str() {
            "embed_tokens.weight" => "token_embd.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            other => panic!("unmapped 2-D tensor {other}"),
        };
        push2(&mut out, &bf16_enc, &format!("{blk}{g}"), shape[0], shape[1], vals);
    }
    out
}

/// A toy SentencePiece vocabulary (what `Tokenizer::from_gguf` needs for the `llama` model) with the control tokens of the chat format.
fn spm_meta(ctrl: &[&str], bos: &str) -> Vec<(String, Value)> {
    let mut tokens: Vec<String> = vec!["<unk>".into(), bos.into(), "</s>".into()];
    let mut types: Vec<i64> = vec![2, 3, 3];
    for b in 0..256 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    for c in ctrl {
        tokens.push(c.to_string());
        types.push(3);
    }
    while tokens.len() < V {
        tokens.push(format!("tok{}", tokens.len()));
        types.push(1);
    }
    let n = tokens.len();
    vec![
        ("tokenizer.ggml.model".into(), Value::S("llama".into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens.into_iter().map(Value::S).collect())),
        ("tokenizer.ggml.scores".into(), Value::A((0..n).map(|i| Value::F(-(i as f64))).collect())),
        ("tokenizer.ggml.token_type".into(), Value::A(types.into_iter().map(Value::I).collect())),
        ("tokenizer.ggml.bos_token_id".into(), Value::U(1)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U(2)),
        ("tokenizer.ggml.add_bos_token".into(), Value::B(true)),
        ("tokenizer.ggml.add_space_prefix".into(), Value::B(true)),
    ]
}

fn phi_tok() -> Vec<(String, Value)> {
    spm_meta(&["<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"], "<s>")
}

fn gemma_tok() -> Vec<(String, Value)> {
    spm_meta(&["<start_of_turn>", "<end_of_turn>"], "<bos>")
}

fn opts(tok: &[(String, Value)]) -> BuildOpts {
    BuildOpts { tokenizer_meta: Some(tok.to_vec()), ..Default::default() }
}

fn u(v: usize) -> Value {
    Value::U(v as u64)
}

fn f(v: f64) -> Value {
    Value::F(v as f32 as f64)
}

// ---------------------------------------------------------------------------------------------------------------------
// Phi-3
// ---------------------------------------------------------------------------------------------------------------------

const SHORT: [f64; 8] = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7];
const LONG: [f64; 8] = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5];

fn phi_cfg(edit: &dyn Fn(&mut J)) -> J {
    let mut c = json!({"model_type":"phi3","architectures":["Phi3ForCausalLM"],"hidden_size":E,"intermediate_size":FF,"num_hidden_layers":2,
        "num_attention_heads":NH,"num_key_value_heads":NKV,"vocab_size":V,"rms_norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":256,
        "original_max_position_embeddings":64,"sliding_window":24,"hidden_act":"silu","tie_word_embeddings":false,"rope_scaling":null});
    edit(&mut c);
    c
}

fn longrope(ty: &str, short: &[f64], long: &[f64]) -> J {
    json!({"type": ty, "short_factor": short, "long_factor": long})
}

/// The converter's attention factor for max 256 over original 64: `sqrt(1 + ln(4) / ln(64))`.
fn attn_factor() -> f64 {
    (1.0f64 + (256.0f64 / 64.0).ln() / 64.0f64.ln()).sqrt()
}

struct PhiExpect {
    rot: usize,
    orig: Option<usize>,
    attn: Option<f64>,
    factors: Option<(Vec<f64>, Vec<f64>)>,
}

fn phi_meta(x: &PhiExpect) -> Vec<(String, Value)> {
    let k = |s: &str| format!("phi3.{s}");
    let mut m = vec![
        ("general.architecture".to_string(), Value::S("phi3".into())),
        (k("block_count"), u(2)),
        (k("context_length"), u(256)),
        (k("embedding_length"), u(E)),
        (k("feed_forward_length"), u(FF)),
        (k("attention.head_count"), u(NH)),
        (k("attention.head_count_kv"), u(NKV)),
        (k("attention.layer_norm_rms_epsilon"), f(1e-5)),
        (k("rope.freq_base"), f(10000.0)),
        (k("rope.dimension_count"), u(x.rot)),
        (k("attention.sliding_window"), u(24)),
    ];
    if let Some(o) = x.orig {
        m.push((k("rope.scaling.original_context_length"), u(o)));
    }
    if let Some(a) = x.attn {
        m.push((k("rope.scaling.attn_factor"), f(a)));
    }
    m
}

fn factor_tensors(short: &[f64], long: &[f64]) -> Vec<Tw> {
    let t = |n: &str, v: &[f64]| (n.to_string(), vec![v.len()], 0u32, f32_bytes(&v.iter().map(|x| *x as f32).collect::<Vec<f32>>()));
    vec![t("rope_factors_long.weight", long), t("rope_factors_short.weight", short)]
}

fn write_twin(tag: &str, meta: &[(String, Value)], tok: &[(String, Value)], tensors: &[Tw]) -> (TmpDir, std::path::PathBuf) {
    let d = tmp_dir(tag);
    let p = d.path.join("twin.gguf");
    let mut m = meta.to_vec();
    m.extend(tok.iter().cloned());
    write_gguf_file(&p, &m, tensors);
    (d, p)
}

fn same_engine(virt: Gguf, twin: &Path) -> Result<(), String> {
    let (mv, mr) = (model_of(virt, false)?, Model::load_with(twin, false)?);
    let toks = prompt();
    same(&batch(&mv, &toks), &batch(&mr, &toks), "batch")?;
    same(&each(&mv, &toks), &each(&mr, &toks), "token by token")
}

/// Folder -> virtual GGUF against the twin written from the conventions: same content, then the same engine output.
fn check_phi(cfg: &J, x: &PhiExpect) -> Result<(), String> {
    let hf = phi_hf(3, StDtype::BF16);
    let dir = write_float_folder(cfg, &hf);
    let virt = build_virtual_gguf(&dir.path, &opts(&phi_tok()))?;
    let mut tensors = phi_twin(&hf, false, false, &bf16_enc);
    if let Some((s, l)) = &x.factors {
        tensors.extend(factor_tensors(s, l));
    }
    let (_g, path) = write_twin("a21-phi-twin", &phi_meta(x), &phi_tok(), &tensors);
    let real = Gguf::open(&path)?;
    same_gguf(&virt, &real)?;
    same_engine(virt, &path)
}

fn phi_cases() -> Vec<(&'static str, J, PhiExpect)> {
    let (rope_long, rope_su) = (longrope("longrope", &SHORT, &LONG), longrope("su", &SHORT, &LONG));
    let factors = Some((SHORT.to_vec(), LONG.to_vec()));
    vec![
        // Phi-3-mini-4k: no scaling
        ("plain", phi_cfg(&|c| { c.as_object_mut().unwrap().remove("original_max_position_embeddings"); }), PhiExpect { rot: HD, orig: None, attn: None, factors: None }),
        // Phi-3.5-mini: longrope
        ("longrope", phi_cfg(&|c| c["rope_scaling"] = rope_long.clone()), PhiExpect { rot: HD, orig: Some(64), attn: Some(attn_factor()), factors: factors.clone() }),
        // Phi-3-mini-128k wrote `su`
        ("su", phi_cfg(&|c| c["rope_scaling"] = rope_su.clone()), PhiExpect { rot: HD, orig: Some(64), attn: Some(attn_factor()), factors: factors.clone() }),
        // Phi-4-mini: partial rotary factor, the factor lists have rot / 2 values
        (
            "partial",
            phi_cfg(&|c| {
                c["partial_rotary_factor"] = json!(0.5);
                c["rope_scaling"] = longrope("longrope", &SHORT[..4], &LONG[..4]);
            }),
            PhiExpect { rot: 8, orig: Some(64), attn: Some(attn_factor()), factors: Some((SHORT[..4].to_vec(), LONG[..4].to_vec())) },
        ),
    ]
}

#[test]
fn phi3_folders_equal_their_gguf_twin_bit_for_bit() {
    for (name, cfg, x) in phi_cases() {
        check_phi(&cfg, &x).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The fused tensors are cut exactly as the engine cuts the unfused GGUF ones: rows Q, K, V and gate, up (HF order). A twin with the
/// halves of `gate_up` swapped must NOT match (so the test cannot pass by accident).
#[test]
fn phi3_fused_rows_read_as_q_k_v_and_gate_up_like_the_unfused_gguf() {
    let cfg = phi_cfg(&|c| c["rope_scaling"] = longrope("longrope", &SHORT, &LONG));
    let hf = phi_hf(3, StDtype::BF16);
    let dir = write_float_folder(&cfg, &hf);
    let x = PhiExpect { rot: HD, orig: Some(64), attn: Some(attn_factor()), factors: Some((SHORT.to_vec(), LONG.to_vec())) };
    let run = |swap: bool| -> Result<(), String> {
        let virt = build_virtual_gguf(&dir.path, &opts(&phi_tok()))?;
        let mut tensors = phi_twin(&hf, true, swap, &bf16_enc);
        tensors.extend(factor_tensors(&SHORT, &LONG));
        let (_g, path) = write_twin("a21-phi-split", &phi_meta(&x), &phi_tok(), &tensors);
        same_engine(virt, &path)
    };
    run(false).unwrap();
    assert!(run(true).is_err(), "swapping gate and up must change the logits");
}

fn base_freq(i: usize, n_rot: usize) -> f32 {
    10000.0f32.powf(-(2.0 * i as f32) / n_rot as f32)
}

/// Short factors up to the original context, long factors above it, and the attention factor on the rotation.
#[test]
fn phi3_longrope_factor_choice_by_context_and_attention_factor() {
    let hf = phi_hf(3, StDtype::BF16);
    let cfg = phi_cfg(&|c| c["rope_scaling"] = longrope("longrope", &SHORT, &LONG));
    let dir = write_float_folder(&cfg, &hf);
    let m = model_of(build_virtual_gguf(&dir.path, &opts(&phi_tok())).unwrap(), false).unwrap();
    let want = |fac: &[f64]| -> Vec<f32> { (0..8).map(|i| base_freq(i, 16) / (fac[i] as f32)).collect() };
    assert_eq!(m.rope_freqs(64, false), want(&SHORT).as_slice(), "up to the original context: the short set");
    assert_eq!(m.rope_freqs(65, false), want(&LONG).as_slice(), "above it: the long set");
    assert_eq!(m.cfg.rope_mscale, attn_factor() as f32);
    // no longrope: one set, no attention factor
    let plain = write_float_folder(&phi_cfg(&|_| {}), &hf);
    let m = model_of(build_virtual_gguf(&plain.path, &opts(&phi_tok())).unwrap(), false).unwrap();
    let base: Vec<f32> = (0..8).map(|i| base_freq(i, 16)).collect();
    assert_eq!((m.rope_freqs(10, false), m.rope_freqs(1000, false)), (base.as_slice(), base.as_slice()));
    assert_eq!(m.cfg.rope_mscale, 1.0);
}

#[test]
fn phi3_mlx_4bit_folder_equals_its_gguf_twin() {
    let cfg = phi_cfg(&|c| c["rope_scaling"] = longrope("longrope", &SHORT, &LONG));
    let hf = phi_hf(4, StDtype::F16);
    let dir = write_mlx_folder(&cfg, &hf);
    let virt = build_virtual_gguf(&dir.path, &opts(&phi_tok())).unwrap();
    // the fused tensors stay fused and quantized as a whole (rows are independent in a group-wise format)
    assert_eq!(virt.tensors["blk.0.attn_qkv.weight"].dims, vec![E, NH * HD + 2 * NKV * HD]);
    assert_eq!(virt.tensors["blk.1.ffn_up.weight"].dims, vec![E, 2 * FF]);
    assert_eq!(virt.tensors["blk.0.attn_qkv.weight"].ggml_type, 3);
    let mut tensors = phi_twin(&hf, false, false, &q4_enc);
    tensors.extend(factor_tensors(&SHORT, &LONG));
    let x = PhiExpect { rot: HD, orig: Some(64), attn: Some(attn_factor()), factors: None };
    let (_g, path) = write_twin("a21-phi-mlx", &phi_meta(&x), &phi_tok(), &tensors);
    let real = Gguf::open(&path).unwrap();
    same_gguf(&virt, &real).unwrap();
    same_engine(virt, &path).unwrap();
}

#[test]
fn phi3_refusals_are_coded() {
    fn nop() -> Box<dyn Fn(&mut Hf)> {
        Box::new(|_: &mut Hf| {})
    }
    fn hf_edit(f: impl Fn(&mut Hf) + 'static) -> Box<dyn Fn(&mut Hf)> {
        Box::new(f)
    }
    let hf = phi_hf(3, StDtype::BF16);
    let lr = |edit: &dyn Fn(&mut J)| phi_cfg(&|c| {
        c["rope_scaling"] = longrope("longrope", &SHORT, &LONG);
        edit(c);
    });
    let cases: Vec<(&str, J, Box<dyn Fn(&mut Hf)>, &str)> = vec![
        ("longrope without factors", phi_cfg(&|c| c["rope_scaling"] = json!({"type": "longrope"})), nop(), "err_hf_rope"),
        ("factor list of the wrong length", phi_cfg(&|c| c["rope_scaling"] = longrope("longrope", &SHORT[..3], &LONG)), nop(), "err_hf_rope"),
        ("a non-positive factor", phi_cfg(&|c| c["rope_scaling"] = longrope("longrope", &[0.0; 8], &LONG)), nop(), "err_hf_rope"),
        ("no original context", lr(&|c| { c.as_object_mut().unwrap().remove("original_max_position_embeddings"); }), nop(), "err_hf_rope"),
        ("yarn", phi_cfg(&|c| c["rope_scaling"] = json!({"type": "yarn", "factor": 4.0})), nop(), "err_hf_rope"),
        ("an attention factor that is not the converter's", lr(&|c| c["rope_scaling"]["attention_factor"] = json!(1.0)), nop(), "err_hf_rope"),
        ("gelu", phi_cfg(&|c| c["hidden_act"] = json!("gelu")), nop(), "err_hf_config"),
        ("attention bias", phi_cfg(&|c| c["attention_bias"] = json!(true)), nop(), "err_hf_config"),
        ("partial rotary factor 0", phi_cfg(&|c| c["partial_rotary_factor"] = json!(0.0)), nop(), "err_hf_config"),
        ("partial rotary factor above 1", phi_cfg(&|c| c["partial_rotary_factor"] = json!(1.5)), nop(), "err_hf_config"),
        ("missing qkv_proj", phi_cfg(&|_| {}), hf_edit(|h: &mut Hf| h.retain(|t| t.0 != "model.layers.1.self_attn.qkv_proj.weight")), "err_hf_config"),
        (
            "split projections instead of qkv_proj",
            phi_cfg(&|_| {}),
            hf_edit(|h: &mut Hf| {
                h.retain(|t| t.0 != "model.layers.0.self_attn.qkv_proj.weight");
                h.push(("model.layers.0.self_attn.q_proj.weight".into(), vec![NH * HD, E], vec![0.0; NH * HD * E]));
            }),
            "err_hf_config",
        ),
        (
            "qkv_proj of the wrong height",
            phi_cfg(&|_| {}),
            hf_edit(|h: &mut Hf| h.iter_mut().filter(|t| t.0 == "model.layers.0.self_attn.qkv_proj.weight").for_each(|t| { t.1 = vec![64, E]; t.2 = vec![0.0; 64 * E]; })),
            "err_hf_config",
        ),
        ("a bias on qkv_proj", phi_cfg(&|_| {}), hf_edit(|h: &mut Hf| h.push(("model.layers.0.self_attn.qkv_proj.bias".into(), vec![128], vec![0.0; 128]))), "err_hf_config"),
        ("a bias on gate_up_proj", phi_cfg(&|_| {}), hf_edit(|h: &mut Hf| h.push(("model.layers.0.mlp.gate_up_proj.bias".into(), vec![2 * FF], vec![0.0; 2 * FF]))), "err_hf_config"),
    ];
    for (name, cfg, edit, want) in cases {
        let mut h = hf.clone();
        edit(&mut h);
        let dir = write_float_folder(&cfg, &h);
        let got = build_virtual_gguf(&dir.path, &opts(&phi_tok())).err().unwrap_or_else(|| "accepted".into());
        assert_eq!(code(&got), want, "{name}: {got}");
    }
    // the same longrope config on a Llama is still refused (the factors are a Phi-3 rule)
    let mut llama = json!({"model_type":"llama","num_hidden_layers":2,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"vocab_size":300});
    llama["rope_scaling"] = longrope("longrope", &SHORT, &LONG);
    assert_eq!(code(&parse_hp(&llama).err().unwrap_or_else(|| "accepted".into())), "err_hf_rope");
    // Phi-3 is recognised by type and by class, and the two must agree
    assert_eq!(gguf_arch_of_config(&phi_cfg(&|_| {})), Ok("phi3"));
    assert!(gguf_arch_of_config(&phi_cfg(&|c| c["architectures"] = json!(["LlamaForCausalLM"]))).is_err());
    assert_eq!(check_config(&phi_cfg(&|_| {})).unwrap().arch, "phi3");
}

/// The sliding window is the Transformers one (`q - window < k <= q`): a query reads exactly `window` keys, itself included,
/// in every layer. With 2 layers the last position `p` therefore depends on the tokens `p - 2 * (window - 1) ..= p` and on no
/// other, which is checked bit for bit on both sides of that edge, batch and token by token (plants `A28_PHIWIN=1|2|3`).
#[test]
fn phi3_sliding_window_reads_exactly_the_window_of_keys_in_every_layer() {
    const W: usize = 5;
    let dir = write_float_folder(&phi_cfg(&|c| c["sliding_window"] = json!(W)), &phi_hf(3, StDtype::BF16));
    let m = model_of(build_virtual_gguf(&dir.path, &opts(&phi_tok())).unwrap(), false).unwrap();
    let base = prompt();
    let edge = base.len() - 1 - 2 * (W - 1);
    let changed = |j: usize| {
        let mut t = base.clone();
        t[j] = 4 + (t[j] - 4 + 101) % 250;
        t
    };
    for (name, run) in [("batch", batch as fn(&Model, &[u32]) -> Out), ("token by token", each)] {
        let want = run(&m, &base).logits;
        assert!(run(&m, &changed(edge - 1)).logits == want, "{name}: a token just outside the window changed the logits");
        assert!(run(&m, &changed(0)).logits == want, "{name}: the first token is far outside the window");
        assert!(run(&m, &changed(edge)).logits != want, "{name}: the farthest token inside the window has no effect");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Gemma 3
// ---------------------------------------------------------------------------------------------------------------------

/// The text model of a Gemma 3 4B-like config: 3 layers, every 2nd global (layer 1), linear scaling 8 on the global layers.
fn gemma_text(edit: &dyn Fn(&mut J)) -> J {
    let mut c = json!({"model_type":"gemma3_text","architectures":["Gemma3ForCausalLM"],"num_hidden_layers":GL,"hidden_size":E,"intermediate_size":FF,
        "num_attention_heads":NH,"num_key_value_heads":NKV,"head_dim":HD,"vocab_size":V,"query_pre_attn_scalar":HD,"sliding_window":16,
        "sliding_window_pattern":2,"layer_types":["sliding_attention","full_attention","sliding_attention"],"rope_theta":1000000.0,
        "rope_local_base_freq":10000.0,"rope_scaling":{"rope_type":"linear","factor":8.0},"hidden_activation":"gelu_pytorch_tanh",
        "max_position_embeddings":512,"rms_norm_eps":1e-6});
    edit(&mut c);
    c
}

/// The multimodal wrapper of the 4B and larger: the text model nested in `text_config`, a vision tower beside it.
fn gemma_multimodal(edit: &dyn Fn(&mut J)) -> J {
    json!({"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],"vision_config":{"hidden_size":8},"mm_tokens_per_image":256,"text_config":gemma_text(edit)})
}

fn gemma_meta(scaled: bool) -> Vec<(String, Value)> {
    let k = |s: &str| format!("gemma3.{s}");
    let mut m = vec![
        ("general.architecture".to_string(), Value::S("gemma3".into())),
        (k("block_count"), u(GL)),
        (k("context_length"), u(512)),
        (k("embedding_length"), u(E)),
        (k("feed_forward_length"), u(FF)),
        (k("attention.head_count"), u(NH)),
        (k("attention.head_count_kv"), u(NKV)),
        (k("attention.layer_norm_rms_epsilon"), f(1e-6)),
        (k("rope.freq_base"), f(1_000_000.0)),
        (k("attention.key_length"), u(HD)),
        (k("attention.value_length"), u(HD)),
        (k("attention.sliding_window"), u(16)),
        (k("attention.sliding_window_pattern"), u(2)),
        (k("rope.freq_base_swa"), f(10000.0)),
    ];
    if scaled {
        m.push((k("rope.scaling.type"), Value::S("linear".into())));
        m.push((k("rope.scaling.factor"), f(8.0)));
    }
    m
}

fn gemma_twin_file(tag: &str, scaled: bool) -> (TmpDir, std::path::PathBuf) {
    let tensors = gemma_twin(&gemma_hf(7, StDtype::BF16, "model"), "model", StDtype::BF16);
    write_twin(tag, &gemma_meta(scaled), &gemma_tok(), &tensors)
}

#[test]
fn gemma3_text_folder_with_linear_scaling_equals_its_gguf_twin() {
    let dir = write_float_folder(&gemma_text(&|_| {}), &gemma_hf(7, StDtype::BF16, "model"));
    let virt = build_virtual_gguf(&dir.path, &opts(&gemma_tok())).unwrap();
    let (_g, path) = gemma_twin_file("a21-gemma-twin", true);
    same_gguf(&virt, &Gguf::open(&path).unwrap()).unwrap();
    same_engine(virt, &path).unwrap();
}

/// The 4B and larger: `Gemma3ForConditionalGeneration`, weights under `language_model.model.*`, a vision tower and a projector
/// that are never read. The result is the SAME model as the text-only layout.
#[test]
fn gemma3_multimodal_folder_loads_the_language_model_only() {
    let mut hf = gemma_hf(7, StDtype::BF16, "language_model.model");
    hf.extend(vision_tensors());
    let dir = write_float_folder(&gemma_multimodal(&|_| {}), &hf);
    let virt = build_virtual_gguf(&dir.path, &opts(&gemma_tok())).unwrap();
    let plain_dir = write_float_folder(&gemma_text(&|_| {}), &gemma_hf(7, StDtype::BF16, "model"));
    let plain = build_virtual_gguf(&plain_dir.path, &opts(&gemma_tok())).unwrap();
    same_gguf(&virt, &plain).unwrap();
    assert!(virt.tensors.keys().all(|n| !n.contains("vision") && !n.contains("projector")));
    let (_g, path) = gemma_twin_file("a21-gemma-mm", true);
    same_engine(virt, &path).unwrap();
    // the transformers 5 layout (`model.language_model.*`) is the same model again
    let hf5 = gemma_hf(7, StDtype::BF16, "model.language_model");
    let dir5 = write_float_folder(&gemma_multimodal(&|_| {}), &hf5);
    same_gguf(&build_virtual_gguf(&dir5.path, &opts(&gemma_tok())).unwrap(), &plain).unwrap();
    // the config check accepts the wrapper although it has a vision config
    assert_eq!(check_config(&gemma_multimodal(&|_| {})).unwrap().arch, "gemma3");
}

/// The linear factor divides the frequencies of the GLOBAL layers only; the local layers keep their own base and no factor.
#[test]
fn gemma3_linear_scaling_applies_to_the_global_frequencies_only() {
    let dir = write_float_folder(&gemma_text(&|_| {}), &gemma_hf(7, StDtype::BF16, "model"));
    let m = model_of(build_virtual_gguf(&dir.path, &opts(&gemma_tok())).unwrap(), false).unwrap();
    let global: Vec<f32> = (0..8).map(|i| 1_000_000.0f32.powf(-(2.0 * i as f32) / 16.0) / 8.0).collect();
    let local: Vec<f32> = (0..8).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / 16.0)).collect();
    assert_eq!(m.rope_freqs(512, false), global.as_slice());
    assert_eq!(m.rope_freqs(512, true), local.as_slice());
    // and the scaling matters: the model without it computes something else
    let unscaled_dir = write_float_folder(&gemma_text(&|c| c["rope_scaling"] = J::Null), &gemma_hf(7, StDtype::BF16, "model"));
    let unscaled = model_of(build_virtual_gguf(&unscaled_dir.path, &opts(&gemma_tok())).unwrap(), false).unwrap();
    assert!(same(&batch(&m, &prompt()), &batch(&unscaled, &prompt()), "x").is_err());
}

#[test]
fn gemma3_4b_text_config_defaults_and_the_rope_parameters_layout() {
    // the real 4B `text_config` carries only these keys; the rest are the `Gemma3TextConfig` defaults
    let cfg = json!({"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],"vision_config":{"hidden_size":1152},"text_config":{
        "hidden_size":2560,"intermediate_size":10240,"model_type":"gemma3_text","num_hidden_layers":34,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"sliding_window":1024}});
    let hp = parse_hp(&cfg).unwrap();
    assert_eq!((hp.arch, hp.layers, hp.n_embd, hp.n_ff, hp.n_head, hp.n_kv, hp.head_dim(), hp.vocab, hp.ctx), ("gemma3", 34, 2560, 10240, 8, 4, 256, 262208, 131072));
    assert_eq!((hp.theta, hp.rope), (1_000_000.0, Rope::Linear(8.0)));
    assert_eq!(hp.gemma, Some(GemmaHp { window: 1024, pattern: 6, theta_local: 10000.0, scalar: None }));
    assert_eq!(check_config(&cfg).unwrap().layers, 34);
    // transformers 5 nests both bases and the scaling by attention kind
    let t5 = gemma_multimodal(&|c| {
        let o = c.as_object_mut().unwrap();
        o.remove("rope_scaling");
        o.remove("rope_theta");
        o.remove("rope_local_base_freq");
        o.insert("rope_parameters".into(), json!({"full_attention":{"rope_type":"linear","factor":4.0,"rope_theta":500000.0},"sliding_attention":{"rope_type":"default","rope_theta":5000.0}}));
    });
    let hp = parse_hp(&t5).unwrap();
    assert_eq!((hp.theta, hp.rope), (500_000.0, Rope::Linear(4.0)));
    assert_eq!(hp.gemma.map(|g| g.theta_local), Some(5000.0));
}

#[test]
fn gemma3_refusals_are_coded() {
    let hp = |c: J| parse_hp(&c).err().map(|e| code(&e)).unwrap_or_else(|| "accepted".into());
    // the scalar must be a positive number (the 27B value 168 is accepted since a24)
    assert_eq!(hp(gemma_multimodal(&|c| c["query_pre_attn_scalar"] = json!(0))), "err_hf_config");
    assert_eq!(hp(gemma_multimodal(&|c| c["query_pre_attn_scalar"] = json!(-4))), "err_hf_config");
    assert_eq!(hp(gemma_multimodal(&|c| c["query_pre_attn_scalar"] = json!(168))), "accepted");
    // layer types that disagree with the pattern (the engine's rule: every 2nd layer is global here)
    assert_eq!(hp(gemma_text(&|c| c["layer_types"] = json!(["full_attention", "sliding_attention", "sliding_attention"]))), "err_hf_config");
    assert_eq!(hp(gemma_text(&|c| c["layer_types"] = json!(["sliding_attention", "full_attention"]))), "err_hf_config");
    assert_eq!(hp(gemma_text(&|c| { c.as_object_mut().unwrap().remove("layer_types"); })), "accepted", "no layer_types: the pattern decides");
    for extra in [json!({"attn_logit_softcapping": 50.0}), json!({"final_logit_softcapping": 30.0}), json!({"hidden_activation": "silu"})] {
        assert_eq!(hp(gemma_multimodal(&|c| c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone()))), "err_hf_config", "{extra}");
    }
    for rope in [json!({"rope_type":"yarn","factor":8.0,"original_max_position_embeddings":4096}), json!({"rope_type":"longrope","long_factor":[1.0],"short_factor":[1.0]})] {
        assert_eq!(hp(gemma_multimodal(&|c| c["rope_scaling"] = rope.clone())), "err_hf_rope", "{rope}");
    }
    // `gemma3` without a `text_config` is not a text model; another class name does not unwrap
    let mut bare = gemma_multimodal(&|_| {});
    bare.as_object_mut().unwrap().remove("text_config");
    assert_eq!(hp(bare), "err_hf_arch");
    let mut other = gemma_multimodal(&|_| {});
    other["architectures"] = json!(["SomethingElse"]);
    assert_eq!(hp(other), "err_hf_arch");
    // a folder with only the vision tower lacks the language model
    let dir = write_float_folder(&gemma_multimodal(&|_| {}), &vision_tensors());
    let e = build_virtual_gguf(&dir.path, &opts(&gemma_tok())).err().unwrap_or_else(|| "accepted".into());
    assert_eq!(code(&e), "err_hf_config", "{e}");
}

// ---------------------------------------------------------------------------------------------------------------------
// round a24 (ROADMAP item 13): the attention scale of the 27B, the layer pattern, the tied head
// Planted bugs (`BURITI_PLANT_A24_<NAME>=1`, see `plant24` in arch.rs): SCALAR_DROPPED (the key is not written), SCALAR_WRONG
// (1/q instead of 1/sqrt(q)); the engine side (`gemma3_att_scale`, GSCALE=1|2|3) is in `native/gemma3_scale_tests.rs`.
// ---------------------------------------------------------------------------------------------------------------------

fn gemma_virtual(cfg: &J, hf: &Hf) -> Gguf {
    let dir = write_float_folder(cfg, hf);
    build_virtual_gguf(&dir.path, &opts(&gemma_tok())).unwrap()
}

fn scale_key(g: &Gguf) -> Option<f64> {
    match g.meta.get("gemma3.attention.scale") {
        None => None,
        Some(Value::F(x)) => Some(*x),
        Some(other) => panic!("gemma3.attention.scale is {other:?}"),
    }
}

/// `query_pre_attn_scalar` different from head_dim (the 27B: 168 against 128) becomes the key `gemma3.attention.scale`
/// = `1/sqrt(scalar)` in float32 (llama.cpp computes `1.0f / sqrtf(x)`); equal to head_dim it writes nothing; absent it is 256
/// (the Hugging Face default). The folder equals a GGUF written with the key bit for bit, and the scalar changes the logits.
#[test]
fn gemma3_query_pre_attn_scalar_becomes_the_attention_scale_key() {
    let hf = gemma_hf(7, StDtype::BF16, "model");
    let with = |s: J| gemma_virtual(&gemma_text(&|c| c["query_pre_attn_scalar"] = s.clone()), &hf);
    // the scalar equals head_dim: the engine default, no key
    assert_eq!(scale_key(&with(json!(HD))), None);
    // a scalar that differs
    let virt = with(json!(8));
    let k = 1.0f32 / 8f32.sqrt();
    assert_eq!(scale_key(&virt), Some(k as f64));
    let mut meta = gemma_meta(true);
    meta.push(("gemma3.attention.scale".to_string(), f(k as f64)));
    let (_g, path) = write_twin("a24-gemma-scale", &meta, &gemma_tok(), &gemma_twin(&hf, "model", StDtype::BF16));
    same_gguf(&virt, &Gguf::open(&path).unwrap()).unwrap();
    same_engine(virt, &path).unwrap();
    let loaded = model_of(with(json!(8)), false).unwrap();
    assert_eq!(loaded.cfg.att_scale.to_bits(), k.to_bits());
    // the value of the scalar matters: 8 against head_dim gives other logits (the default model reads 1/sqrt(16))
    let plain = model_of(with(json!(HD)), false).unwrap();
    assert_eq!(plain.cfg.att_scale, 0.0);
    assert!(same(&batch(&loaded, &prompt()), &batch(&plain, &prompt()), "x").is_err(), "the scale did not change the logits");
    // a float written as 8.0 is the same number
    assert_eq!(scale_key(&with(json!(8.0))), Some(k as f64));
    // absent: the Hugging Face default 256 (not head_dim): 1/16, exactly representable
    let absent = gemma_virtual(&gemma_text(&|c| { c.as_object_mut().unwrap().remove("query_pre_attn_scalar"); }), &hf);
    assert_eq!(scale_key(&absent), Some(0.0625));
    // the real 27B number: 168 with a 128 head
    assert_eq!(scale_key(&with(json!(168))), Some((1.0f32 / 168f32.sqrt()) as f64));
}

/// The 27B config shape (62 layers, hidden 5376, 32 heads, head_dim 128, scalar 168) is read and accepted; the 4B and the 1B
/// keep the default (no scalar recorded).
#[test]
fn gemma3_27b_config_is_accepted_and_the_smaller_sizes_keep_the_default() {
    let cfg27 = json!({"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],"vision_config":{"hidden_size":1152},"text_config":{
        "hidden_size":5376,"intermediate_size":21504,"model_type":"gemma3_text","num_hidden_layers":62,"num_attention_heads":32,"num_key_value_heads":16,
        "head_dim":128,"query_pre_attn_scalar":168,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"sliding_window":1024}});
    let hp = parse_hp(&cfg27).unwrap();
    assert_eq!((hp.arch, hp.layers, hp.n_embd, hp.n_head, hp.head_dim()), ("gemma3", 62, 5376, 32, 128));
    assert_eq!(hp.gemma.and_then(|g| g.scalar), Some(168.0));
    assert_eq!(check_config(&cfg27).unwrap().layers, 62);
    // the 4B (scalar 256 = head_dim 256) and a 1B-style text config (scalar 256, head_dim 256): the default
    let cfg4 = json!({"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],"vision_config":{"hidden_size":1152},"text_config":{
        "hidden_size":2560,"intermediate_size":10240,"model_type":"gemma3_text","num_hidden_layers":34,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"sliding_window":1024}});
    assert_eq!(parse_hp(&cfg4).unwrap().gemma.and_then(|g| g.scalar), None);
    let cfg1 = json!({"model_type":"gemma3_text","architectures":["Gemma3ForCausalLM"],"num_hidden_layers":26,"hidden_size":1152,"intermediate_size":6912,
        "num_attention_heads":4,"num_key_value_heads":1,"head_dim":256,"vocab_size":262144,"query_pre_attn_scalar":256,"sliding_window":512,"rope_theta":1000000.0});
    assert_eq!(parse_hp(&cfg1).unwrap().gemma.and_then(|g| g.scalar), None);
}

/// `sliding_window_pattern` decides which layers are local (every `pattern`-th is global); the folder writes it and the
/// engine follows: a pattern of 3 against the twin bit for bit, and another logits than the pattern of 2 on the same weights.
#[test]
fn gemma3_sliding_window_pattern_reaches_the_engine() {
    let hf = gemma_hf(7, StDtype::BF16, "model");
    let p3 = gemma_text(&|c| {
        c["sliding_window_pattern"] = json!(3);
        c["layer_types"] = json!(["sliding_attention", "sliding_attention", "full_attention"]);
    });
    let virt = gemma_virtual(&p3, &hf);
    assert!(matches!(virt.meta.get("gemma3.attention.sliding_window_pattern"), Some(Value::U(3))), "pattern in the metadata");
    let mut meta = gemma_meta(true);
    for (k, v) in meta.iter_mut() {
        if k == "gemma3.attention.sliding_window_pattern" {
            *v = u(3);
        }
    }
    let (_g, path) = write_twin("a24-gemma-pattern", &meta, &gemma_tok(), &gemma_twin(&hf, "model", StDtype::BF16));
    same_gguf(&virt, &Gguf::open(&path).unwrap()).unwrap();
    same_engine(virt, &path).unwrap();
    let m3 = model_of(gemma_virtual(&p3, &hf), false).unwrap();
    let m2 = model_of(gemma_virtual(&gemma_text(&|_| {}), &hf), false).unwrap();
    assert!(same(&batch(&m3, &prompt()), &batch(&m2, &prompt()), "x").is_err(), "another pattern must give other logits");
    // the default pattern is 6 when the key is absent, and `layer_types` of a 34-layer 4B follows it
    let cfg = |wrong: bool| {
        let types: Vec<&str> = (0..34).map(|i| if (i % 6 == 5) != (wrong && i == 5) { "full_attention" } else { "sliding_attention" }).collect();
        json!({"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],"vision_config":{"hidden_size":1152},"text_config":{
            "hidden_size":2560,"intermediate_size":10240,"model_type":"gemma3_text","num_hidden_layers":34,"rope_scaling":{"factor":8.0,"rope_type":"linear"},
            "sliding_window":1024,"layer_types":types}})
    };
    assert_eq!(parse_hp(&cfg(false)).unwrap().gemma.map(|g| g.pattern), Some(6));
    assert_eq!(parse_hp(&cfg(true)).err().map(|e| code(&e)), Some("err_hf_config".to_string()));
}

/// Gemma 3 ties the head to the embeddings: a head tensor in the folder is ignored when the config says tied and written when
/// it says untied; without the flag the rule is "by presence" (a head tensor present means untied). The 4B and larger carry the
/// flag at the top level and the head under `language_model.lm_head`.
#[test]
fn gemma3_tied_head_follows_the_flag() {
    let hf = gemma_hf(7, StDtype::BF16, "model");
    let mut with_head = hf.clone();
    with_head.push(("lm_head.weight".into(), vec![V, E], rand_f32(9, V * E, 0.1)));
    let has_out = |cfg: &J, h: &Hf| gemma_virtual(cfg, h).tensors.contains_key("output.weight");
    assert!(!has_out(&gemma_text(&|_| {}), &hf), "no head tensor, no flag: tied");
    assert!(!has_out(&gemma_text(&|c| c["tie_word_embeddings"] = json!(true)), &with_head), "flag true: the head tensor is ignored");
    assert!(has_out(&gemma_text(&|c| c["tie_word_embeddings"] = json!(false)), &with_head), "flag false: the head is written");
    assert!(has_out(&gemma_text(&|_| {}), &with_head), "no flag, head present: by presence");
    // the wrapper of the 4B and larger carries the flag at the top level and the head under `language_model.lm_head`
    let mut mm = gemma_hf(7, StDtype::BF16, "language_model.model");
    mm.push(("language_model.lm_head.weight".into(), vec![V, E], rand_f32(9, V * E, 0.1)));
    let mut cfg = gemma_multimodal(&|_| {});
    cfg["tie_word_embeddings"] = json!(true);
    assert!(!has_out(&cfg, &mm), "wrapper, tied");
    cfg["tie_word_embeddings"] = json!(false);
    assert!(has_out(&cfg, &mm), "wrapper, untied");
}

// ---------------------------------------------------------------------------------------------------------------------
// round a26: the published config.json files, and the layout of the MLX Gemma 3 4B repository
// ---------------------------------------------------------------------------------------------------------------------

/// The hyper-parameters of the published `config.json` files of Phi-3-mini-4k, Phi-3.5-mini and Phi-4-mini (Microsoft) and of
/// `mlx-community/gemma-3-4b-it-4bit`, read on 2026-12-19 (the factor lists are replaced by lists of the same length).
#[test]
fn published_phi_and_mlx_gemma_configs_are_accepted() {
    let phi = |heads: usize, kv: usize, vocab: usize, edit: &dyn Fn(&mut J)| {
        let mut c = json!({"model_type":"phi3","architectures":["Phi3ForCausalLM"],"hidden_act":"silu","hidden_size":3072,"intermediate_size":8192,
            "num_hidden_layers":32,"num_attention_heads":heads,"num_key_value_heads":kv,"vocab_size":vocab,"attention_bias":false,
            "rms_norm_eps":1e-05,"rope_theta":10000.0});
        edit(&mut c);
        c
    };
    let long = |c: &mut J| {
        c["max_position_embeddings"] = json!(131072);
        c["original_max_position_embeddings"] = json!(4096);
        c["sliding_window"] = json!(262144);
        c["rope_scaling"] = json!({"type":"longrope","short_factor":vec![1.0f64; 48],"long_factor":vec![2.0f64; 48]});
    };
    let attn = (1.0 + 32f64.ln() / 4096f64.ln()).sqrt();
    let mini4k = parse_hp(&phi(32, 32, 32064, &|c| { c["max_position_embeddings"] = json!(4096); c["sliding_window"] = json!(2047); c["rope_scaling"] = J::Null; c["tie_word_embeddings"] = json!(false); })).unwrap();
    let p = mini4k.phi.as_ref().unwrap();
    assert_eq!((mini4k.head_dim(), p.rot_dims, p.window, p.longrope.is_none(), mini4k.tie), (96, 96, Some(2047), true, Some(false)));
    let p35 = parse_hp(&phi(32, 32, 32064, &long)).unwrap();
    let p = p35.phi.as_ref().unwrap();
    assert_eq!((p35.head_dim(), p.rot_dims, p.orig_ctx), (96, 96, Some(4096)));
    assert!((p.longrope.as_ref().unwrap().attn - attn).abs() < 1e-12);
    let p4 = parse_hp(&phi(24, 8, 200064, &|c| { long(c); c["partial_rotary_factor"] = json!(0.75); c["lm_head_bias"] = json!(false); c["mlp_bias"] = json!(false); c["tie_word_embeddings"] = json!(true); })).unwrap();
    let p = p4.phi.as_ref().unwrap();
    assert_eq!((p4.head_dim(), p.rot_dims, p4.n_kv, p4.tie), (128, 96, 8, Some(true)));

    let gemma = json!({"architectures":["Gemma3ForConditionalGeneration"],"model_type":"gemma3","eos_token_id":[1,106],"quantization":{"group_size":64,"bits":4},
        "text_config":{"hidden_size":2560,"intermediate_size":10240,"model_type":"gemma3_text","num_hidden_layers":34,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"sliding_window":1024},
        "vision_config":{"hidden_size":1152,"model_type":"siglip_vision_model","skip_vision":true}});
    let facts = check_config(&gemma).unwrap();
    assert_eq!((facts.arch, facts.layers, facts.bits, facts.quantized), ("gemma3", 34, Some(4), true));
    let hp = parse_hp(&gemma).unwrap();
    assert_eq!((hp.vocab, hp.head_dim(), hp.n_head, hp.n_kv, hp.rope), (262208, 256, 8, 4, Rope::Linear(8.0)));
}

/// The MLX 4-bit layout of the 4B and larger: quantized `language_model.model.*` beside the vision tower, in one
/// `model.safetensors` with the stale index of the float original beside it. It builds the same GGUF as the text-only folder.
#[test]
fn gemma3_mlx_multimodal_folder_with_a_stale_index_builds_the_text_model() {
    let mut hf = gemma_hf(7, StDtype::F16, "language_model.model");
    hf.push(("vision_tower.vision_model.post_layernorm.weight".into(), vec![E], rand_f32(5, E, 1.0)));
    let dir = write_mlx_folder(&gemma_multimodal(&|_| {}), &hf);
    std::fs::write(
        dir.path.join("model.safetensors.index.json"),
        br#"{"weight_map":{"language_model.model.norm.weight":"model-00001-of-00002.safetensors","vision_tower.x":"model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();
    let virt = build_virtual_gguf(&dir.path, &opts(&gemma_tok())).unwrap();
    let plain_dir = write_mlx_folder(&gemma_text(&|_| {}), &gemma_hf(7, StDtype::F16, "model"));
    let plain = build_virtual_gguf(&plain_dir.path, &opts(&gemma_tok())).unwrap();
    same_gguf(&virt, &plain).unwrap();
    assert_eq!(virt.tensors["blk.0.attn_q.weight"].ggml_type, 3);
}
