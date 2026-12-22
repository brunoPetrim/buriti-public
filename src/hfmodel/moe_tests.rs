//! Round a39: Qwen3-MoE (`qwen3_moe`) in MLX folders. The folders are written by the tests (tiny random weights, the real tensor names of
//! mlx-lm: `mlp.gate` for the router and `mlp.switch_mlp.{gate,up,down}_proj` with a LEADING expert dimension, 4-bit and 8-bit,
//! the router in 8 bits as in the real 4-bit models); the expected GGUF is written by this file from the `qwen3moe` layout of the
//! engine (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) with the repo's GGUF writer from the SAME quantized
//! codes, scales and biases, and the engine must give BIT-IDENTICAL logits and KV bytes for both, batch and token by token.
//! Nothing here reads a real model.
//!
//! Planted bugs: `BURITI_PLANT_A39_MOE=<n>` (read once; see `moe.rs`): 1 and 2 and 7 and 8 are caught by
//! `mlx_folders_equal_their_gguf_twin_bit_for_bit`, 9 by `a_folder_split_across_shards_equals_the_single_file_one`, 3 to 6 and 10 to
//! 12 by `config_checks`.

use std::path::{Path, PathBuf};

use serde_json::{json, Value as J};

use super::{build_virtual_gguf, check_config, inspect, BuildOpts};
use crate::errcode::code_of;
use crate::hfmodel::safetensors::{write_safetensors, StDtype};
use crate::hfmodel::testkit::{bf16_bytes, f16_bytes, f32_bytes, rand_f32, tmp_dir, write_text, TmpDir};
use crate::hfmodel::testkit_mlx::{quantize_ref, QuantizedRef};
use crate::hfmodel::testkit_model::run::{batch, each, model_of, prompt, same, same_gguf};
use crate::hfmodel::testkit_model::{q4_1_twin, q8_0_twin, round_to, spec_qwen3, toy_tokenizer_meta, write_gguf_file, RawT, TinySpec};
use crate::hfmodel::testkit_tok::toy_tokenizer_json;
use crate::native::gguf::{Gguf, Value};
use crate::native::model::Model;

type Tw = (String, Vec<usize>, u32, Vec<u8>);

const E: usize = 64;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 16;
const V: usize = 320;
const DENSE_FF: usize = 96;

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(uncoded) {e}"))
}

fn spec() -> TinySpec {
    TinySpec { vocab: V, ..spec_qwen3() }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Router {
    /// kept float in the folder (F16)
    Float,
    /// quantized with this many bits (8 in the real 4-bit models)
    Bits(u32),
}

/// One tiny model: `float` = a BF16 folder without a `quantization` block, else every matrix is quantized with `bits`.
#[derive(Clone, Copy, Debug)]
struct Fx {
    n_exp: usize,
    used: usize,
    ff: usize,
    group: usize,
    bits: u32,
    router: Router,
    float: bool,
    layers: usize,
}

fn fx4() -> Fx {
    Fx { n_exp: 4, used: 2, ff: 32, group: 32, bits: 4, router: Router::Bits(8), float: false, layers: 2 }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Role {
    Lin,
    Stack,
    Router,
    Norm,
}

#[derive(Clone)]
struct Ten {
    hf: String,
    gg: String,
    shape: Vec<usize>,
    vals: Vec<f32>,
    role: Role,
}

struct Gen {
    seed: u64,
    k: u64,
    dt: StDtype,
    out: Vec<Ten>,
}

impl Gen {
    fn vals(&mut self, n: usize, amp: f32, off: f32) -> Vec<f32> {
        self.k += 1;
        let s = self.seed.wrapping_mul(7919).wrapping_add(self.k * 104729 + 1);
        let dt = self.dt;
        rand_f32(s, n, amp).into_iter().map(|x| round_to(dt, x + off)).collect()
    }
    fn push(&mut self, hf: &str, gg: &str, shape: Vec<usize>, amp: f32, off: f32, role: Role) {
        let n: usize = shape.iter().product();
        let vals = self.vals(n, amp, off);
        self.out.push(Ten { hf: hf.to_string(), gg: gg.to_string(), shape, vals, role });
    }
    fn lin(&mut self, hf: &str, gg: &str, rows: usize, cols: usize) {
        self.push(hf, gg, vec![rows, cols], 1.5 / (cols as f32).sqrt() * 1.7, 0.0, Role::Lin);
    }
    fn norm(&mut self, hf: &str, gg: &str, len: usize) {
        self.push(hf, gg, vec![len], 0.3, 1.0, Role::Norm);
    }
}

/// The model in Hugging Face naming (mlx-lm's `qwen3_moe` after `sanitize`: stacked experts under `switch_mlp`).
fn tensors(fx: &Fx, seed: u64) -> Vec<Ten> {
    let mut g = Gen { seed, k: 0, dt: if fx.float { StDtype::BF16 } else { StDtype::F16 }, out: Vec::new() };
    let (qr, kr) = (NH * HD, NKV * HD);
    g.lin("model.embed_tokens.weight", "token_embd.weight", V, E);
    for i in 0..fx.layers {
        let l = |s: &str| format!("model.layers.{i}.{s}");
        let b = |s: &str| format!("blk.{i}.{s}");
        g.norm(&l("input_layernorm.weight"), &b("attn_norm.weight"), E);
        g.norm(&l("post_attention_layernorm.weight"), &b("ffn_norm.weight"), E);
        g.lin(&l("self_attn.q_proj.weight"), &b("attn_q.weight"), qr, E);
        g.lin(&l("self_attn.k_proj.weight"), &b("attn_k.weight"), kr, E);
        g.lin(&l("self_attn.v_proj.weight"), &b("attn_v.weight"), kr, E);
        g.lin(&l("self_attn.o_proj.weight"), &b("attn_output.weight"), E, qr);
        g.norm(&l("self_attn.q_norm.weight"), &b("attn_q_norm.weight"), HD);
        g.norm(&l("self_attn.k_norm.weight"), &b("attn_k_norm.weight"), HD);
        // the router needs a spread so the chosen experts are well separated
        g.push(&l("mlp.gate.weight"), &b("ffn_gate_inp.weight"), vec![fx.n_exp, E], 2.0 * 3f32.sqrt() / (E as f32).sqrt(), 0.0, Role::Router);
        let amp = |cols: usize| 1.5 / (cols as f32).sqrt() * 1.7;
        g.push(&l("mlp.switch_mlp.gate_proj.weight"), &b("ffn_gate_exps.weight"), vec![fx.n_exp, fx.ff, E], amp(E), 0.0, Role::Stack);
        g.push(&l("mlp.switch_mlp.up_proj.weight"), &b("ffn_up_exps.weight"), vec![fx.n_exp, fx.ff, E], amp(E), 0.0, Role::Stack);
        g.push(&l("mlp.switch_mlp.down_proj.weight"), &b("ffn_down_exps.weight"), vec![fx.n_exp, E, fx.ff], amp(fx.ff), 0.0, Role::Stack);
    }
    g.norm("model.norm.weight", "output_norm.weight", E);
    g.lin("lm_head.weight", "output.weight", V, E);
    g.out
}

/// What the reference quantizer made of one tensor (one entry per expert for a stack).
struct Qd {
    bits: u32,
    n: usize,
    rows: usize,
    cols: usize,
    qs: Vec<QuantizedRef>,
}

fn quant_of(fx: &Fx, t: &Ten) -> Option<Qd> {
    if fx.float || t.role == Role::Norm {
        return None;
    }
    let bits = match (t.role, fx.router) {
        (Role::Router, Router::Float) => return None,
        (Role::Router, Router::Bits(b)) => b,
        _ => fx.bits,
    };
    let (n, rows, cols) = if t.shape.len() == 3 { (t.shape[0], t.shape[1], t.shape[2]) } else { (1, t.shape[0], t.shape[1]) };
    let qs = (0..n).map(|e| quantize_ref(&t.vals[e * rows * cols..(e + 1) * rows * cols], rows, cols, bits, fx.group, StDtype::F16).unwrap()).collect();
    Some(Qd { bits, n, rows, cols, qs })
}

fn cfg(fx: &Fx, edit: &dyn Fn(&mut J)) -> J {
    let mut c = json!({
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": E, "intermediate_size": DENSE_FF, "moe_intermediate_size": fx.ff,
        "num_hidden_layers": fx.layers, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "vocab_size": V,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 512, "tie_word_embeddings": false,
        "num_experts": fx.n_exp, "num_experts_per_tok": fx.used, "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [],
    });
    if !fx.float {
        let mut q = json!({"group_size": fx.group, "bits": fx.bits});
        // the router of a 4-bit mlx-lm model is quantized with 8 bits: the config lists it as an override per layer
        if let Router::Bits(b) = fx.router {
            for i in 0..fx.layers {
                q[format!("model.layers.{i}.mlp.gate")] = json!({"group_size": fx.group, "bits": b});
            }
        }
        c["quantization"] = q.clone();
        c["quantization_config"] = q;
    }
    edit(&mut c);
    c
}

/// The safetensors tensors of the folder: the quantized triples with the expert dimension in front (`[n_expert, out, packed]`).
fn raws(fx: &Fx, ts: &[Ten]) -> Vec<RawT> {
    let mut out = Vec::new();
    for t in ts {
        match quant_of(fx, t) {
            Some(q) => {
                let p = t.hf.trim_end_matches(".weight");
                let (packed, scales, biases) = (q.qs.iter().flat_map(|x| x.packed.clone()).collect::<Vec<u8>>(), q.qs.iter().flat_map(|x| x.scales.clone()).collect::<Vec<u8>>(), q.qs.iter().flat_map(|x| x.biases.clone()).collect::<Vec<u8>>());
                let lead: Vec<usize> = if t.shape.len() == 3 { vec![q.n, q.rows] } else { vec![q.rows] };
                let sh = |last: usize| lead.iter().copied().chain([last]).collect::<Vec<usize>>();
                out.push(RawT { name: t.hf.clone(), dtype: StDtype::U32, shape: sh(q.cols * q.bits as usize / 32), data: packed });
                out.push(RawT { name: format!("{p}.scales"), dtype: StDtype::F16, shape: sh(q.cols / fx.group), data: scales });
                out.push(RawT { name: format!("{p}.biases"), dtype: StDtype::F16, shape: sh(q.cols / fx.group), data: biases });
            }
            None if fx.float => out.push(RawT { name: t.hf.clone(), dtype: StDtype::BF16, shape: t.shape.clone(), data: bf16_bytes(&t.vals) }),
            None => out.push(RawT { name: t.hf.clone(), dtype: StDtype::F16, shape: t.shape.clone(), data: f16_bytes(&t.vals) }),
        }
    }
    out
}

/// Writes the folder: one `model.safetensors`, or `shards` files with a `model.safetensors.index.json` (the tensors in order, cut into
/// equal runs, so a quantized triple can be split across two shards).
fn write_folder(fx: &Fx, ts: &[Ten], shards: usize, edit_cfg: &dyn Fn(&mut J), edit_raws: &dyn Fn(&mut Vec<RawT>)) -> TmpDir {
    let d = tmp_dir("a39-moe");
    std::fs::write(d.path.join("config.json"), serde_json::to_vec_pretty(&cfg(fx, edit_cfg)).unwrap()).unwrap();
    let mut rs = raws(fx, ts);
    edit_raws(&mut rs);
    let put = |path: &Path, part: &[RawT]| {
        let list: Vec<(&str, StDtype, &[usize], &[u8])> = part.iter().map(|r| (r.name.as_str(), r.dtype, r.shape.as_slice(), r.data.as_slice())).collect();
        write_safetensors(path, &list, Some("mlx"));
    };
    if shards <= 1 {
        put(&d.path.join("model.safetensors"), &rs);
        return d;
    }
    let per = rs.len().div_ceil(shards);
    let mut map = serde_json::Map::new();
    for (i, part) in rs.chunks(per).enumerate() {
        let name = format!("model-{:05}-of-{:05}.safetensors", i + 1, shards);
        put(&d.path.join(&name), part);
        for r in part {
            map.insert(r.name.clone(), J::String(name.clone()));
        }
    }
    std::fs::write(d.path.join("model.safetensors.index.json"), serde_json::to_vec(&json!({"metadata": {"total_size": 0}, "weight_map": map})).unwrap()).unwrap();
    d
}

/// The router as the engine reads it: F32 of `scale * q + bias` (f64 product, rounded to f32), written plainly from the codes.
fn router_twin(q: &Qd) -> Vec<u8> {
    let (rows, cols, group) = (q.rows, q.cols, q.cols / (q.qs[0].scales.len() / 2 / q.rows));
    let h = |b: &[u8], i: usize| crate::native::quant::f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])) as f64;
    let mut out = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let gi = r * (cols / group) + c / group;
            let v = (h(&q.qs[0].scales, gi) * q.qs[0].q[r * cols + c] as f64 + h(&q.qs[0].biases, gi)) as f32;
            out.extend(v.to_le_bytes());
        }
    }
    out
}

fn twin_tensors(fx: &Fx, ts: &[Ten]) -> Vec<Tw> {
    let mut out: Vec<Tw> = Vec::new();
    for t in ts {
        let dims: Vec<usize> = t.shape.iter().rev().copied().collect(); // GGUF order: the columns first, the expert count last
        match quant_of(fx, t) {
            Some(q) if t.role == Role::Router => out.push((t.gg.clone(), dims, 0, router_twin(&q))),
            Some(q) => {
                let (ty, bytes): (u32, Vec<u8>) = match q.bits {
                    4 => (3, q.qs.iter().flat_map(|x| q4_1_twin(x, q.rows, q.cols, fx.group, StDtype::F16, None)).collect()),
                    8 => (8, q.qs.iter().flat_map(|x| q8_0_twin(x, q.rows, q.cols, fx.group, StDtype::F16, None)).collect()),
                    b => panic!("no twin for {b} bits"),
                };
                out.push((t.gg.clone(), dims, ty, bytes));
            }
            None if t.role == Role::Norm || t.role == Role::Router => out.push((t.gg.clone(), dims, 0, f32_bytes(&t.vals))),
            None if fx.float => out.push((t.gg.clone(), dims, 30, bf16_bytes(&t.vals))),
            None => panic!("a quantized folder has no float matrix"),
        }
    }
    out
}

fn u(v: usize) -> Value {
    Value::U(v as u64)
}

fn twin_meta(fx: &Fx, used: usize) -> Vec<(String, Value)> {
    let k = |s: &str| format!("qwen3moe.{s}");
    vec![
        ("general.architecture".to_string(), Value::S("qwen3moe".into())),
        (k("block_count"), u(fx.layers)),
        (k("context_length"), u(512)),
        (k("embedding_length"), u(E)),
        (k("feed_forward_length"), u(DENSE_FF)),
        (k("attention.head_count"), u(NH)),
        (k("attention.head_count_kv"), u(NKV)),
        (k("attention.layer_norm_rms_epsilon"), Value::F(1e-6f32 as f64)),
        (k("rope.freq_base"), Value::F(10000.0f32 as f64)),
        (k("attention.key_length"), u(HD)),
        (k("attention.value_length"), u(HD)),
        (k("expert_count"), u(fx.n_exp)),
        (k("expert_used_count"), u(used)),
        (k("expert_feed_forward_length"), u(fx.ff)),
    ]
}

fn write_twin(fx: &Fx, ts: &[Ten], used: usize) -> (TmpDir, PathBuf) {
    let d = tmp_dir("a39-moe-twin");
    let p = d.path.join("twin.gguf");
    let mut meta = twin_meta(fx, used);
    meta.extend(toy_tokenizer_meta(&spec()));
    write_gguf_file(&p, &meta, &twin_tensors(fx, ts));
    (d, p)
}

fn opts() -> BuildOpts {
    BuildOpts { tokenizer_meta: Some(toy_tokenizer_meta(&spec())), ..Default::default() }
}

fn same_engine(virt: Gguf, twin: &Path) -> Result<(), String> {
    let (mv, mr) = (model_of(virt, false)?, Model::load_with(twin, false)?);
    let toks = prompt();
    same(&batch(&mv, &toks), &batch(&mr, &toks), "batch")?;
    same(&each(&mv, &toks), &each(&mr, &toks), "token by token")
}

/// Folder -> virtual GGUF against the twin: the same content (names, dims, types, BYTES, metadata), then the same engine output.
fn check(fx: &Fx, shards: usize) -> Result<(), String> {
    let ts = tensors(fx, 7);
    let dir = write_folder(fx, &ts, shards, &|_| {}, &|_| {});
    let virt = build_virtual_gguf(&dir.path, &opts())?;
    let (_g, path) = write_twin(fx, &ts, fx.used);
    let real = Gguf::open(&path)?;
    same_gguf(&virt, &real)?;
    same_engine(virt, &path)
}

#[test]
fn mlx_folders_equal_their_gguf_twin_bit_for_bit() {
    let cases = [
        ("4-bit, group 32, router 8-bit", fx4()),
        ("4-bit, group 64, router 8-bit", Fx { group: 64, ff: 64, ..fx4() }),
        ("4-bit, router 4-bit", Fx { router: Router::Bits(4), ..fx4() }),
        ("4-bit, float router", Fx { router: Router::Float, ..fx4() }),
        ("8-bit experts, router 8-bit", Fx { bits: 8, ..fx4() }),
        ("8 experts, 3 used, 3 layers", Fx { n_exp: 8, used: 3, layers: 3, ..fx4() }),
        ("one expert used", Fx { used: 1, ..fx4() }),
        ("all experts used", Fx { used: 4, ..fx4() }),
        ("float (BF16) folder", Fx { float: true, router: Router::Float, ..fx4() }),
    ];
    for (name, fx) in cases {
        check(&fx, 1).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The equality above must be able to fail: a twin that routes to another number of experts is a different model, and the engine
/// output must show it (so the test cannot pass because the router never matters).
#[test]
fn the_comparison_sees_the_routing() {
    let fx = fx4();
    let ts = tensors(&fx, 7);
    let dir = write_folder(&fx, &ts, 1, &|_| {}, &|_| {});
    let virt = build_virtual_gguf(&dir.path, &opts()).unwrap();
    let (_g, path) = write_twin(&fx, &ts, 1);
    assert!(same_engine(virt, &path).is_err(), "one expert instead of two must change the logits");
}

#[test]
fn a_folder_split_across_shards_equals_the_single_file_one() {
    let fx = fx4();
    // three shards: the triples of one tensor and the experts of one layer are spread over the files
    check(&fx, 3).unwrap();
    let ts = tensors(&fx, 7);
    let dir = write_folder(&fx, &ts, 3, &|_| {}, &|_| {});
    let n = std::fs::read_dir(&dir.path).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "safetensors")).count();
    assert_eq!(n, 3);
    assert!(dir.path.join("model.safetensors.index.json").is_file());
    // the single-file build of the same tensors is byte-identical to the sharded one
    let one = write_folder(&fx, &ts, 1, &|_| {}, &|_| {});
    same_gguf(&build_virtual_gguf(&dir.path, &opts()).unwrap(), &build_virtual_gguf(&one.path, &opts()).unwrap()).unwrap();
}

fn valid(edit: &dyn Fn(&mut J)) -> J {
    cfg(&fx4(), edit)
}

#[test]
fn config_checks() {
    let facts = check_config(&valid(&|_| {})).unwrap();
    assert_eq!((facts.arch, facts.layers, facts.bits), ("qwen3moe", 2, Some(4)));
    // without the dense width the expert width stands in for it
    assert!(check_config(&valid(&|c| { c.as_object_mut().unwrap().remove("intermediate_size"); })).is_ok());
    // decoder_sparse_step 1 and a list that only names layers the model does not have: every layer is sparse
    assert!(check_config(&valid(&|c| c["mlp_only_layers"] = json!([5, 9]))).is_ok());
    assert!(check_config(&valid(&|c| { c.as_object_mut().unwrap().remove("mlp_only_layers"); c.as_object_mut().unwrap().remove("decoder_sparse_step"); })).is_ok());
    let want = |edit: &dyn Fn(&mut J), expect: &str, why: &str| {
        let got = match check_config(&valid(edit)) {
            Ok(_) => "accepted".to_string(),
            Err(e) => code(&e),
        };
        assert_eq!(got, expect, "{why}");
    };
    let rm = |k: &'static str| move |c: &mut J| { c.as_object_mut().unwrap().remove(k); };
    // a missing key, one by one
    for k in ["num_experts", "num_experts_per_tok", "moe_intermediate_size", "norm_topk_prob"] {
        want(&rm(k), "err_hf_config", k);
    }
    want(&|c| c["num_experts"] = json!("many"), "err_hf_config", "num_experts is not a number");
    want(&|c| c["norm_topk_prob"] = json!(false), "err_hf_config", "the engine always renormalizes");
    want(&|c| c["norm_topk_prob"] = json!("true"), "err_hf_config", "not a bool");
    want(&|c| c["num_experts_per_tok"] = json!(5), "err_hf_config", "more experts per token than experts");
    want(&|c| c["num_experts_per_tok"] = json!(0), "err_hf_config", "no expert per token");
    want(&|c| c["num_experts"] = json!(0), "err_hf_config", "no experts");
    want(&|c| c["moe_intermediate_size"] = json!(33), "err_hf_config", "an expert width that is not a multiple of 32");
    want(&|c| c["mlp_only_layers"] = json!([1]), "err_hf_config", "a dense layer");
    want(&|c| c["mlp_only_layers"] = json!("0"), "err_hf_config", "mlp_only_layers is not a list");
    want(&|c| c["decoder_sparse_step"] = json!(2), "err_hf_config", "every second layer is dense");
    want(&|c| c["decoder_sparse_step"] = json!(0), "err_hf_config", "a zero step");
    // the quantization block: widths and groups the loader does not read
    want(&|c| c["quantization"] = json!({"group_size": 64, "bits": 7}), "err_mlx_bits", "7 bits");
    want(&|c| c["quantization"] = json!({"group_size": 16, "bits": 4}), "err_mlx_group", "group 16");
    want(&|c| c["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "mxfp4"}), "err_mlx_mode", "mxfp4");
    want(&|c| c["quantization"] = json!({"group_size": 64, "bits": 4, "model.layers.0.mlp.gate": {"group_size": 64, "bits": 7}}), "err_mlx_bits", "a 7-bit router override");
    // every other mixture of experts keeps its refusal
    want(&|c| { c["model_type"] = json!("qwen2_moe"); c["architectures"] = json!(["Qwen2MoeForCausalLM"]); }, "err_mlx_moe", "qwen2_moe");
    want(&|c| { c["model_type"] = json!("mixtral"); c["architectures"] = json!(["MixtralForCausalLM"]); c["num_local_experts"] = json!(8); }, "err_mlx_moe", "mixtral");
    want(&|c| c["shared_expert_intermediate_size"] = json!(64), "err_mlx_moe", "a shared expert");
    want(&|c| c["n_routed_experts"] = json!(8), "err_mlx_moe", "deepseek style experts");
    // the type and the class must agree
    want(&|c| c["architectures"] = json!(["Qwen3ForCausalLM"]), "err_mlx_moe", "qwen3_moe with a dense class is not the family the loader reads");
}

#[test]
fn the_expert_keys_reach_the_metadata() {
    let d = tmp_dir("a39-moe-meta");
    std::fs::write(d.path.join("config.json"), serde_json::to_vec(&valid(&|c| c["num_experts_per_tok"] = json!(3))).unwrap()).unwrap();
    let g = build_virtual_gguf(&d.path, &BuildOpts { meta_only: true, ..Default::default() }).unwrap();
    let get = |k: &str| g.meta.get(k).and_then(|v| v.as_u64());
    assert_eq!(g.meta.get("general.architecture").and_then(|v| v.as_str()), Some("qwen3moe"));
    assert_eq!((get("qwen3moe.expert_count"), get("qwen3moe.expert_used_count"), get("qwen3moe.expert_feed_forward_length")), (Some(4), Some(3), Some(32)));
}

/// Problems inside the tensors are coded errors, not panics.
#[test]
fn tensor_problems_are_coded_errors() {
    let fx = fx4();
    let ts = tensors(&fx, 7);
    let err = |edit_cfg: &dyn Fn(&mut J), edit_raws: &dyn Fn(&mut Vec<RawT>)| {
        let d = write_folder(&fx, &ts, 1, edit_cfg, edit_raws);
        match build_virtual_gguf(&d.path, &opts()) {
            Ok(_) => "accepted".to_string(),
            Err(e) => code(&e),
        }
    };
    let hit = |name: &'static str| move |r: &mut Vec<RawT>| r.retain(|t| !t.name.contains(name));
    assert_eq!(err(&|_| {}, &|_| {}), "accepted");
    // a missing expert projection and a missing router
    assert_eq!(err(&|_| {}, &hit("layers.1.mlp.switch_mlp.up_proj")), "err_hf_config");
    assert_eq!(err(&|_| {}, &hit("layers.0.mlp.gate.")), "err_hf_config");
    // the per-expert layout of an unstacked checkpoint has no `switch_mlp`
    assert_eq!(err(&|_| {}, &|r| r.iter_mut().filter(|t| t.name.contains("switch_mlp.gate_proj")).for_each(|t| t.name = t.name.replace("switch_mlp.gate_proj", "experts.0.gate_proj"))), "err_hf_config");
    // the config says 8 experts, the tensors hold 4
    assert_eq!(err(&|c| c["num_experts"] = json!(8), &|_| {}), "err_hf_config");
    // an expert width that is not the one of the config
    assert_eq!(err(&|c| c["moe_intermediate_size"] = json!(64), &|_| {}), "err_hf_config");
    // a 7-bit stack (14 packed words per 64 columns) and a group of 16 (4 scales per row)
    let reshape = |name: &'static str, last: usize, bytes_per: usize| {
        move |r: &mut Vec<RawT>| {
            for t in r.iter_mut().filter(|t| t.name == name) {
                let n: usize = t.shape[..2].iter().product();
                t.shape[2] = last;
                t.data = vec![0u8; n * last * bytes_per];
            }
        }
    };
    assert_eq!(err(&|_| {}, &reshape("model.layers.0.mlp.switch_mlp.gate_proj.weight", 14, 4)), "err_mlx_bits");
    let both = |r: &mut Vec<RawT>| {
        reshape("model.layers.0.mlp.switch_mlp.gate_proj.scales", 4, 2)(r);
        reshape("model.layers.0.mlp.switch_mlp.gate_proj.biases", 4, 2)(r);
    };
    assert_eq!(err(&|_| {}, &both), "err_mlx_group");
    // a quantized weight that is not U32
    assert_eq!(err(&|_| {}, &|r| r.iter_mut().filter(|t| t.name == "model.layers.0.mlp.switch_mlp.up_proj.weight").for_each(|t| { t.dtype = StDtype::F32; t.shape = vec![fx.n_exp, fx.ff, E / 8]; t.data = vec![0u8; fx.n_exp * fx.ff * E / 8 * 4]; })), "err_st_dtype");
}

#[test]
fn inspect_reads_the_folder_without_a_weight() {
    for (fx, quant) in [(fx4(), "4bit"), (Fx { bits: 8, ..fx4() }, "8bit"), (Fx { float: true, router: Router::Float, ..fx4() }, "float")] {
        let ts = tensors(&fx, 7);
        let d = write_folder(&fx, &ts, 2, &|_| {}, &|_| {});
        write_text(&d.path, "tokenizer.json", &toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)]));
        let f = inspect(&d.path).unwrap_or_else(|e| panic!("{quant}: {e}"));
        assert_eq!((f.arch, f.layers, f.quant()), ("qwen3moe", 2, quant));
        let built = build_virtual_gguf(&d.path, &opts()).unwrap();
        let bytes: usize = built.tensors.keys().map(|n| { let t = &built.tensors[n]; let (be, bb) = Gguf::dtype_of(t).unwrap().block(); t.dims[0] / be * bb * t.dims[1..].iter().product::<usize>() }).sum();
        // the size the loader will hold in memory is what the inspection promised (32 bytes of alignment slack per tensor at most)
        assert!(f.engine_bytes as usize >= bytes && f.engine_bytes as usize <= bytes + 32 * built.tensors.len(), "{quant}: {} vs {bytes}", f.engine_bytes);
        // other mixtures of experts are still refused before any weight is read
        std::fs::write(d.path.join("config.json"), serde_json::to_vec(&cfg(&fx, &|c| { c["model_type"] = json!("qwen2_moe"); c["architectures"] = json!(["Qwen2MoeForCausalLM"]); })).unwrap()).unwrap();
        assert_eq!(inspect(&d.path).map(|_| ()).map_err(|e| code(&e)), Err("err_mlx_moe".to_string()));
    }
}
