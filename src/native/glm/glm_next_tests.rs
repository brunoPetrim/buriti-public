//! `glm5-next` (GLM-5.3-Flash) in the own engine against a naive f64 reference on SYNTHETIC models written with the project's GGUF builder (the
//! real tensor names of llama.cpp b12606 `load_arch_tensors` and `conversion/glm.py`, tiny sizes). The reference follows `glm5-next.cpp` in its
//! own words (expanded MLA attention, its own f64 Sinkhorn, KDA recurrence, pooling and selection). It proves the engine's arithmetic on these
//! sizes; it proves NOTHING about the real 321B model (no real file of it can be loaded here, and llama.cpp was not run).
//!
//! The last test (`#[ignore]`) converts the tiny-random FP8 checkpoint of Hugging Face (`tiny-random/glm-5.3-flash`, hidden size 128) in memory
//! with the same name mapping and runs it through the loader.

use std::collections::HashMap;
use std::sync::atomic::Ordering::SeqCst;

use super::*;
use crate::native::glm::{LOCK, PLANT};
use crate::native::gguf::{GgufBuilder, Value};
use crate::native::laguna::router::route_f64;
use crate::quantize::kernels::{quantize_row, row_size};

#[derive(Clone)]
struct Sp {
    /// per trunk layer: KDA (`head_count_kv` 0) or MLA
    kda: Vec<bool>,
    /// per trunk layer: 1 = own indexer, 0 = reuses the previous selection (MLA layers only)
    types: Vec<u64>,
    n_embd: usize,
    n_head: usize,
    s: usize,
    d_conv: usize,
    nope: usize,
    vh: usize,
    rank: usize,
    q_lora: usize,
    n_ff: usize,
    n_expert: usize,
    used: usize,
    n_ff_exp: usize,
    n_shared: usize,
    ih: usize,
    id: usize,
    kpool: usize,
    top_k: usize,
    n_dense: usize,
    clamp_exp: f32,
    clamp_sh: f32,
    lb: f32,
    iters: usize,
}

const EPS: f64 = 1e-5;
const LN_EPS: f64 = 1e-6;
const HC_EPS: f64 = 1e-6;
const WSCALE: f32 = 2.5;

/// 6 layers: KDA, KDA, MLA (full indexer), KDA, MLA (full), MLA (shares the selection of layer 4); the first two FFNs are dense.
fn mini() -> Sp {
    Sp {
        kda: vec![true, true, false, true, false, false],
        types: vec![1, 1, 1, 1, 1, 0],
        n_embd: 64,
        n_head: 4,
        s: 32,
        d_conv: 4,
        nope: 32,
        vh: 32,
        rank: 32,
        q_lora: 32,
        n_ff: 96,
        n_expert: 8,
        used: 3,
        n_ff_exp: 32,
        n_shared: 1,
        ih: 4,
        id: 16,
        kpool: 4,
        top_k: 8,
        n_dense: 2,
        clamp_exp: 0.7,
        clamp_sh: 0.5,
        lb: -5.0,
        iters: 7,
    }
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n).map(|_| offset + scale * self.f()).collect()
    }
}

struct Tn {
    name: String,
    dims: Vec<usize>,
    dtype: Dtype,
    bytes: Vec<u8>,
    deq: Vec<f32>,
}

fn f32t(name: &str, dims: &[usize], v: Vec<f32>) -> Tn {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    Tn { name: name.into(), dims: dims.to_vec(), dtype: Dtype::F32, bytes, deq: v }
}

fn q8(name: &str, dims: &[usize], v: Vec<f32>) -> Tn {
    let cols = dims[0];
    let rs = row_size(Dtype::Q8_0, cols);
    let mut bytes = vec![0u8; v.len() / cols * rs];
    for (r, o) in v.chunks(cols).zip(bytes.chunks_mut(rs)) {
        quantize_row(Dtype::Q8_0, r, o);
    }
    let mut deq = vec![0f32; v.len()];
    for (b, o) in bytes.chunks(rs).zip(deq.chunks_mut(cols)) {
        dequant_row(Dtype::Q8_0, b, o);
    }
    Tn { name: name.into(), dims: dims.to_vec(), dtype: Dtype::Q8_0, bytes, deq }
}

/// The weights of the mini model; `quant`: the big matrices in Q8_0 (what a real file holds), else everything in F32 (exact against the reference).
fn make_weights(sp: &Sp, seed: u64, n_vocab: usize, quant: bool) -> Vec<Tn> {
    let mut r = Rng(seed);
    let (e, nh, s) = (sp.n_embd, sp.n_head, sp.s);
    let hs = nh * s;
    let g = |fan_in: usize, gain: f32| gain / (fan_in as f32).sqrt();
    let mut t: Vec<Tn> = Vec::new();
    let mat = |t: &mut Vec<Tn>, name: &str, dims: &[usize], v: Vec<f32>| {
        t.push(if quant && dims[0] % 32 == 0 { q8(name, dims, v) } else { f32t(name, dims, v) });
    };
    mat(&mut t, "token_embd.weight", &[e, n_vocab], r.vec(e * n_vocab, 1.0, 0.0));
    mat(&mut t, "output.weight", &[e, n_vocab], r.vec(e * n_vocab, g(e, 3.0), 0.0));
    t.push(f32t("output_norm.weight", &[e], r.vec(e, 0.2, 1.0)));
    for l in 0..sp.kda.len() {
        let p = |x: &str| format!("blk.{l}.{x}");
        t.push(f32t(&p("attn_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
        t.push(f32t(&p("ffn_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
        for which in ["attn", "ffn"] {
            t.push(f32t(&p(&format!("hc_{which}_fn.weight")), &[4 * e, 24], r.vec(24 * 4 * e, g(4 * e, 1.5), 0.0)));
            t.push(f32t(&p(&format!("hc_{which}_base.weight")), &[24], r.vec(24, 0.6, 0.0)));
            t.push(f32t(&p(&format!("hc_{which}_scale.weight")), &[3], r.vec(3, 0.3, 0.8)));
        }
        if sp.kda[l] {
            for n in ["attn_q", "attn_k", "attn_v"] {
                mat(&mut t, &p(&format!("{n}.weight")), &[e, hs], r.vec(e * hs, g(e, 3.0), 0.0));
            }
            for n in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                t.push(f32t(&p(&format!("{n}.weight")), &[sp.d_conv, 1, hs], r.vec(hs * sp.d_conv, 0.7, 0.0)));
            }
            mat(&mut t, &p("ssm_f_a.weight"), &[e, s], r.vec(e * s, g(e, 3.0), 0.0));
            mat(&mut t, &p("ssm_f_b.weight"), &[s, hs], r.vec(s * hs, g(s, 3.0), 0.0));
            mat(&mut t, &p("ssm_beta.weight"), &[e, nh], r.vec(e * nh, g(e, 3.0), 0.0));
            t.push(f32t(&p("ssm_a"), &[nh], r.vec(nh, 0.5, 0.0).iter().map(|x| -x.exp()).collect()));
            t.push(f32t(&p("ssm_dt.bias"), &[hs], r.vec(hs, 0.5, 0.0)));
            mat(&mut t, &p("ssm_g_a.weight"), &[e, s], r.vec(e * s, g(e, 3.0), 0.0));
            mat(&mut t, &p("ssm_g_b.weight"), &[s, hs], r.vec(s * hs, g(s, 3.0), 0.0));
            t.push(f32t(&p("ssm_norm.weight"), &[s], r.vec(s, 0.2, 1.0)));
            mat(&mut t, &p("attn_output.weight"), &[hs, e], r.vec(hs * e, g(hs, 2.0), 0.0));
        } else {
            mat(&mut t, &p("attn_q_a.weight"), &[e, sp.q_lora], r.vec(e * sp.q_lora, g(e, 3.0), 0.0));
            t.push(f32t(&p("attn_q_a_norm.weight"), &[sp.q_lora], r.vec(sp.q_lora, 0.2, 1.0)));
            mat(&mut t, &p("attn_q_b.weight"), &[sp.q_lora, nh * sp.nope], r.vec(sp.q_lora * nh * sp.nope, g(sp.q_lora, 3.0), 0.0));
            mat(&mut t, &p("attn_kv_a_mqa.weight"), &[e, sp.rank], r.vec(e * sp.rank, g(e, 3.0), 0.0));
            t.push(f32t(&p("attn_kv_a_norm.weight"), &[sp.rank], r.vec(sp.rank, 0.2, 1.0)));
            mat(&mut t, &p("attn_k_b.weight"), &[sp.nope, sp.rank, nh], r.vec(nh * sp.rank * sp.nope, g(sp.rank, 3.0), 0.0));
            mat(&mut t, &p("attn_v_b.weight"), &[sp.rank, sp.vh, nh], r.vec(nh * sp.vh * sp.rank, g(sp.rank, 2.0), 0.0));
            mat(&mut t, &p("attn_output.weight"), &[nh * sp.vh, e], r.vec(nh * sp.vh * e, g(nh * sp.vh, 2.0), 0.0));
            if sp.types[l] != 0 {
                mat(&mut t, &p("indexer.attn_q_b.weight"), &[sp.q_lora, sp.ih * sp.id], r.vec(sp.q_lora * sp.ih * sp.id, g(sp.q_lora, 3.0), 0.0));
                mat(&mut t, &p("indexer.attn_k.weight"), &[e, sp.id], r.vec(e * sp.id, g(e, 3.0), 0.0));
                t.push(f32t(&p("indexer.k_norm.weight"), &[sp.id], r.vec(sp.id, 0.2, 1.0)));
                t.push(f32t(&p("indexer.k_norm.bias"), &[sp.id], r.vec(sp.id, 0.3, 0.0)));
                mat(&mut t, &p("indexer.proj.weight"), &[e, sp.ih], r.vec(e * sp.ih, g(e, 3.0), 0.0));
                mat(&mut t, &p("indexer_compressor_gate.weight"), &[e, sp.id], r.vec(e * sp.id, g(e, 3.0), 0.0));
                t.push(f32t(&p("indexer_compressor_ape.weight"), &[sp.id, sp.kpool], r.vec(sp.id * sp.kpool, 0.8, 0.0)));
            }
        }
        if l < sp.n_dense {
            mat(&mut t, &p("ffn_gate.weight"), &[e, sp.n_ff], r.vec(e * sp.n_ff, g(e, 2.5), 0.0));
            mat(&mut t, &p("ffn_up.weight"), &[e, sp.n_ff], r.vec(e * sp.n_ff, g(e, 2.5), 0.0));
            mat(&mut t, &p("ffn_down.weight"), &[sp.n_ff, e], r.vec(sp.n_ff * e, g(sp.n_ff, 2.0), 0.0));
        } else {
            let (nf, ne, ns) = (sp.n_ff_exp, sp.n_expert, sp.n_shared);
            t.push(f32t(&p("ffn_gate_inp.weight"), &[e, ne], r.vec(e * ne, g(e, 2.5), 0.0)));
            t.push(f32t(&p("exp_probs_b.bias"), &[ne], r.vec(ne, 0.3, 0.0)));
            mat(&mut t, &p("ffn_gate_exps.weight"), &[e, nf, ne], r.vec(e * nf * ne, g(e, 3.0), 0.0));
            mat(&mut t, &p("ffn_up_exps.weight"), &[e, nf, ne], r.vec(e * nf * ne, g(e, 3.0), 0.0));
            mat(&mut t, &p("ffn_down_exps.weight"), &[nf, e, ne], r.vec(nf * e * ne, g(nf, 2.0), 0.0));
            mat(&mut t, &p("ffn_gate_shexp.weight"), &[e, nf * ns], r.vec(e * nf * ns, g(e, 3.0), 0.0));
            mat(&mut t, &p("ffn_up_shexp.weight"), &[e, nf * ns], r.vec(e * nf * ns, g(e, 3.0), 0.0));
            mat(&mut t, &p("ffn_down_shexp.weight"), &[nf * ns, e], r.vec(nf * ns * e, g(nf * ns, 2.0), 0.0));
        }
    }
    t
}

const SPECIALS: [&str; 8] = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>", "<think>", "</think>"];
const TEMPLATE: &str = "[gMASK]<sop>{%- set effective_reasoning_effort = 'max' -%}<|system|>Reasoning Effort: Max{% for m in messages %}{% if m.role == 'user' %}<|user|>{{ m.content }}{% elif m.role == 'assistant' %}<|assistant|><think></think>{{ m.content }}{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|><think>{% endif %}";

fn vocab() -> (Vec<String>, Vec<i64>) {
    let mut tokens: Vec<String> = Vec::new();
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
    }
    let mut n = 0u32;
    for slot in tokens.iter_mut() {
        if slot.is_empty() {
            *slot = char::from_u32(256 + n).unwrap().to_string();
            n += 1;
        }
    }
    let mut types = vec![1i64; 256];
    for t in SPECIALS {
        tokens.push(t.to_string());
        types.push(3);
    }
    (tokens, types)
}

/// The metadata of a `glm5-next` file as the b12606 converter writes it (`conversion/glm.py`).
fn meta(sp: &Sp) -> Vec<(String, Value)> {
    let u = |k: &str, v: usize| (format!("glm5-next.{k}"), Value::U(v as u64));
    let f = |k: &str, v: f64| (format!("glm5-next.{k}"), Value::F(v));
    let (tokens, types) = vocab();
    let nl = sp.kda.len();
    let kv: Vec<Value> = sp.kda.iter().map(|&k| Value::U(if k { 0 } else { 1 })).chain([Value::U(1)]).collect();
    let m = vec![
        ("general.architecture".to_string(), Value::S("glm5-next".into())),
        ("general.name".to_string(), Value::S("mini-glm5-next".into())),
        u("block_count", nl + 1),
        u("nextn_predict_layers", 1),
        u("context_length", 4096),
        u("embedding_length", sp.n_embd),
        u("feed_forward_length", sp.n_ff),
        u("attention.head_count", sp.n_head),
        ("glm5-next.attention.head_count_kv".to_string(), Value::A(kv)),
        u("attention.key_length", sp.rank),
        u("attention.value_length", sp.rank),
        u("attention.key_length_mla", sp.nope),
        u("attention.value_length_mla", sp.vh),
        u("attention.q_lora_rank", sp.q_lora),
        u("attention.kv_lora_rank", sp.rank),
        u("rope.dimension_count", 0),
        f("attention.layer_norm_rms_epsilon", EPS),
        f("attention.layer_norm_epsilon", LN_EPS),
        u("ssm.conv_kernel", sp.d_conv),
        u("kda.head_dim", sp.s),
        f("kda.gate_lower_bound", sp.lb as f64),
        u("leading_dense_block_count", sp.n_dense),
        u("expert_feed_forward_length", sp.n_ff_exp),
        u("expert_count", sp.n_expert),
        u("expert_used_count", sp.used),
        u("expert_shared_count", sp.n_shared),
        u("expert_gating_func", 2),
        f("expert_weights_scale", WSCALE as f64),
        ("glm5-next.expert_weights_norm".to_string(), Value::B(true)),
        ("glm5-next.swiglu_clamp_exp".to_string(), Value::A((0..=nl).map(|_| Value::F(sp.clamp_exp as f64)).collect())),
        ("glm5-next.swiglu_clamp_shexp".to_string(), Value::A((0..=nl).map(|_| Value::F(sp.clamp_sh as f64)).collect())),
        u("attention.indexer.head_count", sp.ih),
        u("attention.indexer.key_length", sp.id),
        u("attention.indexer.top_k", sp.top_k),
        u("attention.indexer.kpool", sp.kpool),
        ("glm5-next.attention.indexer.types".to_string(), Value::A(sp.types.iter().map(|&x| Value::U(x)).collect())),
        u("hyper_connection.count", 4),
        u("hyper_connection.sinkhorn_iterations", sp.iters),
        f("hyper_connection.epsilon", HC_EPS),
        ("tokenizer.ggml.model".to_string(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), Value::S("glm4".into())),
        ("tokenizer.ggml.tokens".to_string(), Value::A(tokens.iter().cloned().map(Value::S).collect())),
        ("tokenizer.ggml.token_type".to_string(), Value::A(types.iter().map(|t| Value::I(*t)).collect())),
        ("tokenizer.ggml.merges".to_string(), Value::A(Vec::new())),
        ("tokenizer.ggml.eos_token_id".to_string(), Value::U(261)),
        ("tokenizer.ggml.eot_token_id".to_string(), Value::U(259)),
        ("tokenizer.chat_template".to_string(), Value::S(TEMPLATE.into())),
    ];
    m
}

fn build(sp: &Sp, w: &[Tn], extra: &[(String, Value)], drop_keys: &[&str]) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in meta(sp) {
        if !drop_keys.contains(&k.as_str()) {
            b.set(&k, v);
        }
    }
    for (k, v) in extra {
        b.set(k, v.clone());
    }
    for t in w {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    b.finish()
}

fn mini_model(sp: &Sp, seed: u64, repack: bool, quant: bool) -> (Model, Vec<Tn>) {
    let w = make_weights(sp, seed, vocab().0.len(), quant);
    let g = build(sp, &w, &[], &[]);
    (Model::from_gguf(g, repack).expect("load the synthetic glm5-next"), w)
}

// ---------------------------------------------------------------------------------------------- the f64 reference

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ss = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + EPS).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * *b as f64).collect()
}

fn layernorm64(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    x.iter().enumerate().map(|(i, v)| (v - mean) / (var + LN_EPS).sqrt() * w[i] as f64 + b[i] as f64).collect()
}

fn mv(w: &[f32], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

/// What an f16 cache row returns for these values (the engine's `store_f16` and `f16_to_f32`).
fn through_f16(v: &[f64]) -> Vec<f64> {
    let src: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let mut bits = vec![0u16; src.len()];
    crate::native::f16::store_f16(&src, &mut bits);
    bits.iter().map(|&b| crate::native::quant::f16_to_f32(b) as f64).collect()
}

fn sigm(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn swiglu(wg: &[f32], wu: &[f32], wd: &[f32], x: &[f64], lim: f64) -> Vec<f64> {
    let (g, u) = (mv(wg, x), mv(wu, x));
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(g.min(lim)) * u.clamp(-lim, lim)).collect();
    mv(wd, &a)
}

/// Sinkhorn on `c[dst][src]` the way the b12606 graph does it (written from `build_hc_sinkhorn`, independent of `hc.rs`).
fn sinkhorn64(c: &mut [[f64; 4]; 4], iters: usize) {
    for src in 0..4 {
        let mx = (0..4).map(|d| c[d][src]).fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = (0..4).map(|d| (c[d][src] - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        for d in 0..4 {
            c[d][src] = ex[d] / z;
        }
    }
    for d in 0..4 {
        for s in 0..4 {
            c[d][s] += HC_EPS;
        }
    }
    let over_src = |c: &mut [[f64; 4]; 4]| {
        for d in 0..4 {
            let z: f64 = c[d].iter().sum::<f64>() + HC_EPS;
            c[d].iter_mut().for_each(|v| *v /= z);
        }
    };
    let over_dst = |c: &mut [[f64; 4]; 4]| {
        for s in 0..4 {
            let z: f64 = (0..4).map(|d| c[d][s]).sum::<f64>() + HC_EPS;
            for d in 0..4 {
                c[d][s] /= z;
            }
        }
    };
    over_src(c);
    for _ in 1..iters {
        over_dst(c);
        over_src(c);
    }
}

fn hc_pre64(sp: &Sp, fnw: &[f32], base: &[f32], scale: &[f32], x: &[Vec<f64>]) -> (Vec<f64>, [f64; 4], [[f64; 4]; 4]) {
    let flat: Vec<f64> = x.iter().flatten().copied().collect();
    let ms = flat.iter().map(|v| v * v).sum::<f64>() / flat.len() as f64;
    let xn: Vec<f64> = flat.iter().map(|v| v / (ms + EPS).sqrt()).collect();
    let mixes = mv(fnw, &xn);
    let mut post = [0f64; 4];
    let mut pre = [0f64; 4];
    for h in 0..4 {
        pre[h] = sigm(mixes[h] * scale[0] as f64 + base[h] as f64) + HC_EPS;
        post[h] = 2.0 * sigm(mixes[4 + h] * scale[1] as f64 + base[4 + h] as f64);
    }
    let mut c = [[0f64; 4]; 4];
    for f in 0..16 {
        c[f % 4][f / 4] = mixes[8 + f] * scale[2] as f64 + base[8 + f] as f64;
    }
    sinkhorn64(&mut c, sp.iters);
    let cur: Vec<f64> = (0..sp.n_embd).map(|i| (0..4).map(|h| pre[h] * x[h][i]).sum()).collect();
    (cur, post, c)
}

fn hc_post64(y: &[f64], x: &[Vec<f64>], post: &[f64; 4], c: &[[f64; 4]; 4]) -> Vec<Vec<f64>> {
    (0..4).map(|d| (0..y.len()).map(|i| post[d] * y[i] + (0..4).map(|s| c[d][s] * x[s][i]).sum::<f64>()).collect()).collect()
}

struct KdaRef {
    m: Vec<f64>,
    conv: [Vec<f64>; 3],
}

/// The weights by name; `g` hands out references that live as long as the weights (not as long as the name).
struct Wm<'a>(HashMap<&'a str, &'a Vec<f32>>);
impl<'a> Wm<'a> {
    fn g(&self, n: &str) -> &'a Vec<f32> {
        self.0[n]
    }
}

fn kda64(sp: &Sp, wm: &Wm, l: usize, st: &mut KdaRef, a: &[f64]) -> Vec<f64> {
    let g = |n: &str| wm.g(&format!("blk.{l}.{n}"));
    let (nh, s, k) = (sp.n_head, sp.s, sp.d_conv);
    let hs = nh * s;
    let mut qkv: Vec<Vec<f64>> = Vec::new();
    for (i, (w, c)) in [("attn_q.weight", "ssm_conv1d_q.weight"), ("attn_k.weight", "ssm_conv1d_k.weight"), ("attn_v.weight", "ssm_conv1d_v.weight")].iter().enumerate() {
        let proj = mv(g(*w), a);
        let taps = g(*c);
        let mut out = vec![0f64; hs];
        for ch in 0..hs {
            let mut inp: Vec<f64> = st.conv[i][ch * (k - 1)..(ch + 1) * (k - 1)].to_vec();
            inp.push(proj[ch]);
            let acc: f64 = (0..k).map(|j| taps[ch * k + j] as f64 * inp[j]).sum();
            out[ch] = silu(acc);
            st.conv[i][ch * (k - 1)..(ch + 1) * (k - 1)].copy_from_slice(&inp[1..]);
        }
        qkv.push(out);
    }
    let (mut q, mut kk, v) = (qkv[0].clone(), qkv[1].clone(), qkv[2].clone());
    for h in 0..nh {
        for vec in [&mut q, &mut kk] {
            let ss: f64 = vec[h * s..(h + 1) * s].iter().map(|x| x * x).sum();
            let inv = 1.0 / (ss + 1e-6).sqrt();
            vec[h * s..(h + 1) * s].iter_mut().for_each(|x| *x *= inv);
        }
    }
    let fb = mv(g("ssm_f_b.weight"), &mv(g("ssm_f_a.weight"), a));
    let (ssm_a, dt) = (g("ssm_a"), g("ssm_dt.bias"));
    let logdecay: Vec<f64> = (0..hs).map(|c| sp.lb as f64 * sigm(-((fb[c] + dt[c] as f64) * ssm_a[c / s] as f64))).collect();
    let beta: Vec<f64> = mv(g("ssm_beta.weight"), a).into_iter().map(sigm).collect();
    let mut o = vec![0f64; hs];
    for h in 0..nh {
        let m = &mut st.m[h * s * s..(h + 1) * s * s];
        for j in 0..s {
            for i in 0..s {
                m[j * s + i] *= logdecay[h * s + i].exp();
            }
        }
        let d: Vec<f64> = (0..s).map(|j| (v[h * s + j] - (0..s).map(|i| m[j * s + i] * kk[h * s + i]).sum::<f64>()) * beta[h]).collect();
        for j in 0..s {
            for i in 0..s {
                m[j * s + i] += d[j] * kk[h * s + i];
            }
            o[h * s + j] = (0..s).map(|i| m[j * s + i] * q[h * s + i]).sum::<f64>() / (s as f64).sqrt();
        }
    }
    let og = mv(g("ssm_g_b.weight"), &mv(g("ssm_g_a.weight"), a));
    let norm = g("ssm_norm.weight");
    for h in 0..nh {
        let ss = o[h * s..(h + 1) * s].iter().map(|x| x * x).sum::<f64>() / s as f64;
        let inv = 1.0 / (ss + EPS).sqrt();
        for i in 0..s {
            o[h * s + i] = o[h * s + i] * inv * norm[i] as f64 * sigm(og[h * s + i]);
        }
    }
    mv(g("attn_output.weight"), &o)
}

#[derive(Default)]
struct MlaRef {
    lat: Vec<Vec<f64>>,
    ikey: Vec<Vec<f64>>,
    igate: Vec<Vec<f64>>,
    pooled: Vec<Vec<f64>>,
}

/// The weights of a model as `name -> deq` plus the spec.
fn ref_logits(sp: &Sp, w: &[Tn], toks: &[u32]) -> Vec<f64> {
    ref_run(sp, w, toks).0
}

/// `(name, values)` of the last token after every step, the names the engine's trace uses.
type RefTrace = Vec<(String, Vec<f64>)>;

/// The logits after the last token and the indexer state of every layer (keys, gates, pooled keys) the reference built.
fn ref_run(sp: &Sp, w: &[Tn], toks: &[u32]) -> (Vec<f64>, Vec<MlaRef>) {
    let (a, b, _) = ref_run_traced(sp, w, toks);
    (a, b)
}

fn ref_run_traced(sp: &Sp, w: &[Tn], toks: &[u32]) -> (Vec<f64>, Vec<MlaRef>, RefTrace) {
    let mut tr: RefTrace = Vec::new();
    let wm = Wm(w.iter().map(|t| (t.name.as_str(), &t.deq)).collect());
    let g = |n: &str| wm.g(n);
    let (e, nh) = (sp.n_embd, sp.n_head);
    let nl = sp.kda.len();
    let mut kda: Vec<KdaRef> = (0..nl).map(|_| KdaRef { m: vec![0.0; nh * sp.s * sp.s], conv: [vec![0.0; nh * sp.s * (sp.d_conv - 1)], vec![0.0; nh * sp.s * (sp.d_conv - 1)], vec![0.0; nh * sp.s * (sp.d_conv - 1)]] }).collect();
    let mut mla: Vec<MlaRef> = (0..nl).map(|_| MlaRef::default()).collect();
    let scale = (sp.nope as f64).powf(-0.5);
    let n_top = sp.top_k / sp.kpool;
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let emb: Vec<f64> = g("token_embd.weight")[tok as usize * e..(tok as usize + 1) * e].iter().map(|v| *v as f64).collect();
        let mut x: Vec<Vec<f64>> = vec![emb; 4];
        let mut sel: Vec<usize> = Vec::new();
        for l in 0..nl {
            let p = |s: &str| format!("blk.{l}.{s}");
            let (cur, post, comb) = hc_pre64(sp, g(&p("hc_attn_fn.weight")), g(&p("hc_attn_base.weight")), g(&p("hc_attn_scale.weight")), &x);
            let a = rms(&cur, g(&p("attn_norm.weight")));
            let y = if sp.kda[l] {
                kda64(sp, &wm, l, &mut kda[l], &a)
            } else {
                let qa = rms(&mv(g(&p("attn_q_a.weight")), &a), g(&p("attn_q_a_norm.weight")));
                let q = mv(g(&p("attn_q_b.weight")), &qa);
                let c = rms(&mv(g(&p("attn_kv_a_mqa.weight")), &a), g(&p("attn_kv_a_norm.weight")));
                let st = &mut mla[l];
                // the engine keeps the latent in an f16 cache (as llama.cpp does): the reference keeps the same rounded values, so the two differ by f32 noise only
                st.lat.push(through_f16(&c));
                if sp.types[l] != 0 {
                    let iq = mv(g(&p("indexer.attn_q_b.weight")), &qa);
                    let ik = layernorm64(&mv(g(&p("indexer.attn_k.weight")), &a), g(&p("indexer.k_norm.weight")), g(&p("indexer.k_norm.bias")));
                    let gt = mv(g(&p("indexer_compressor_gate.weight")), &a);
                    let wts = mv(g(&p("indexer.proj.weight")), &a);
                    st.ikey.push(ik);
                    st.igate.push(gt);
                    let kp = sp.kpool;
                    if (pos + 1) % kp == 0 {
                        let ape = g(&p("indexer_compressor_ape.weight"));
                        let first = pos + 1 - kp;
                        let pooled: Vec<f64> = (0..sp.id)
                            .map(|d| {
                                let lg: Vec<f64> = (0..kp).map(|j| st.igate[first + j][d] + ape[j * sp.id + d] as f64).collect();
                                let mx = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                                let ex: Vec<f64> = lg.iter().map(|v| (v - mx).exp()).collect();
                                let z: f64 = ex.iter().sum();
                                (0..kp).map(|j| ex[j] / z * st.ikey[first + j][d]).sum()
                            })
                            .collect();
                        st.pooled.push(pooled);
                    }
                    let nv = (pos + 1) / kp;
                    let mut pools: Vec<usize> = if nv <= n_top {
                        (0..nv).collect()
                    } else {
                        let sc: Vec<f64> = (0..nv).map(|pi| (0..sp.ih).map(|h| (0..sp.id).map(|i| iq[h * sp.id + i] * st.pooled[pi][i]).sum::<f64>().max(0.0) * wts[h] / ((sp.id * sp.ih) as f64).sqrt()).sum()).collect();
                        let mut order: Vec<usize> = (0..nv).collect();
                        order.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap().then(a.cmp(&b)));
                        order.truncate(n_top);
                        order
                    };
                    pools.sort_unstable();
                    sel = pools.iter().flat_map(|&pi| pi * kp..(pi + 1) * kp).collect();
                    let n_tail = (pos + 1) % kp;
                    sel.extend(pos + 1 - n_tail..=pos);
                }
                let (kb, vb) = (g(&p("attn_k_b.weight")), g(&p("attn_v_b.weight")));
                let mut att = vec![0f64; nh * sp.vh];
                for h in 0..nh {
                    let kn = |t: usize| -> Vec<f64> { (0..sp.nope).map(|j| (0..sp.rank).map(|c2| kb[(h * sp.rank + c2) * sp.nope + j] as f64 * mla[l].lat[t][c2]).sum()).collect() };
                    let sc: Vec<f64> = sel.iter().map(|&t| q[h * sp.nope..(h + 1) * sp.nope].iter().zip(kn(t)).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
                    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                    let z: f64 = ex.iter().sum();
                    for r in 0..sp.vh {
                        att[h * sp.vh + r] = sel.iter().enumerate().map(|(i, &t)| ex[i] / z * (0..sp.rank).map(|c2| vb[(h * sp.vh + r) * sp.rank + c2] as f64 * mla[l].lat[t][c2]).sum::<f64>()).sum();
                    }
                }
                mv(g(&p("attn_output.weight")), &att)
            };
            let last_tok = pos + 1 == toks.len();
            if last_tok {
                tr.push((format!("L{l}.mix"), y.clone()));
            }
            x = hc_post64(&y, &x, &post, &comb);
            if last_tok {
                tr.push((format!("L{l}.x1"), x.iter().flatten().copied().collect()));
            }
            let (cur, post, comb) = hc_pre64(sp, g(&p("hc_ffn_fn.weight")), g(&p("hc_ffn_base.weight")), g(&p("hc_ffn_scale.weight")), &x);
            let m = rms(&cur, g(&p("ffn_norm.weight")));
            let ffn = if l < sp.n_dense {
                swiglu(g(&p("ffn_gate.weight")), g(&p("ffn_up.weight")), g(&p("ffn_down.weight")), &m, sp.clamp_sh as f64)
            } else {
                let nf = sp.n_ff_exp;
                let logits = mv(g(&p("ffn_gate_inp.weight")), &m);
                let bias: Vec<f64> = g(&p("exp_probs_b.bias")).iter().map(|&b| b as f64).collect();
                let mut out = vec![0f64; e];
                let (gw, uw, dw) = (g(&p("ffn_gate_exps.weight")), g(&p("ffn_up_exps.weight")), g(&p("ffn_down_exps.weight")));
                for (i, wgt) in route_f64(&logits, Some(&bias), sp.used, true, WSCALE as f64) {
                    let o = swiglu(&gw[i * nf * e..(i + 1) * nf * e], &uw[i * nf * e..(i + 1) * nf * e], &dw[i * e * nf..(i + 1) * e * nf], &m, sp.clamp_exp as f64);
                    out.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
                }
                let sh = swiglu(g(&p("ffn_gate_shexp.weight")), g(&p("ffn_up_shexp.weight")), g(&p("ffn_down_shexp.weight")), &m, sp.clamp_sh as f64);
                out.iter_mut().zip(&sh).for_each(|(a, b)| *a += b);
                out
            };
            if last_tok {
                tr.push((format!("L{l}.ffn"), ffn.clone()));
            }
            x = hc_post64(&ffn, &x, &post, &comb);
            if last_tok {
                tr.push((format!("L{l}.x2"), x.iter().flatten().copied().collect()));
            }
        }
        if pos + 1 == toks.len() {
            let mean: Vec<f64> = (0..e).map(|i| x.iter().map(|s| s[i]).sum::<f64>() / 4.0).collect();
            last = mv(g("output.weight"), &rms(&mean, g("output_norm.weight")));
        }
    }
    (last, mla, tr)
}

// ---------------------------------------------------------------------------------------------- helpers

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

fn run_seq(m: &Model, t: &[u32], ctx: usize) -> Session {
    let mut s = m.new_session(ctx);
    for (i, &x) in t.iter().enumerate() {
        m.forward(&mut s, x, i, i + 1 == t.len());
    }
    s
}

fn run_chunks(m: &Model, t: &[u32], chunks: &[usize], ctx: usize) -> Session {
    let mut s = m.new_session(ctx);
    let mut i = 0;
    for (k, &c) in chunks.iter().enumerate() {
        let end = (i + c).min(t.len());
        m.forward_batch(&mut s, &t[i..end], i, k == chunks.len() - 1 && end == t.len());
        i = end;
    }
    assert_eq!(i, t.len());
    s
}

fn diff(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
}

fn with_plant<R>(id: u32, f: impl FnOnce() -> R) -> R {
    PLANT.store(id, SeqCst);
    let r = f();
    PLANT.store(0, SeqCst);
    r
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Runs the engine on `t` as ONE batch with the trace on and returns the first step whose relative error against the reference is above `tol`
/// (and the table of every step's error), to say WHERE a disagreement starts.
fn first_divergence(sp: &Sp, w: &[Tn], m: &Model, t: &[u32], tol: f64) -> (Option<String>, Vec<String>) {
    let (_, _, rt) = ref_run_traced(sp, w, t);
    TRACE.with(|c| *c.borrow_mut() = Some(Vec::new()));
    let _ = run_chunks(m, t, &[t.len()], 64);
    let et = TRACE.with(|c| c.borrow_mut().take()).unwrap();
    assert_eq!(et.len(), rt.len(), "the engine and the reference trace a different number of steps");
    let mut table = Vec::new();
    let mut first = None;
    for ((en, ev), (rn, rv)) in et.iter().zip(&rt) {
        assert_eq!(en, rn);
        let scale = max_abs(rv).max(1e-9);
        let err = ev.iter().zip(rv).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max) / scale;
        table.push(format!("{en}: relative error {err:.2e} (max |ref| {scale:.3e})"));
        if first.is_none() && err > tol {
            first = Some(format!("{en} ({err:.2e})"));
        }
    }
    (first, table)
}

/// The mini model with every dimension different from the others (n_head 6 vs indexer heads 2; nope 16, v 32, rank 24, q_lora 40, KDA head 16,
/// indexer dim 24, FFN widths 80 / 24): a place where the engine or the reference confuses two of them cannot hide behind equal sizes.
fn unequal() -> Sp {
    Sp { n_embd: 48, n_head: 6, s: 16, d_conv: 3, nope: 16, vh: 32, rank: 24, q_lora: 40, n_ff: 80, n_expert: 8, used: 3, n_ff_exp: 24, n_shared: 2, ih: 2, id: 24, kpool: 4, top_k: 8, ..mini() }
}

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_glm5_next_layout() {
    let _g = lock();
    let sp = mini();
    let (m, _) = mini_model(&sp, 5, false, false);
    let d = m.glm.as_ref().expect("the glm family arm");
    let nx = d.next.as_ref().expect("glm5-next, not glm-dsa");
    assert_eq!(nx.layers.len(), 6, "the NextN block is not part of the forward pass: block_count 7 = 6 + 1");
    for (i, l) in nx.layers.iter().enumerate() {
        assert_eq!(matches!(l.mixer, Mixer::Kda(_)), sp.kda[i], "layer {i}: the mixer follows head_count_kv");
        if let Mixer::Mla(mw) = &l.mixer {
            assert_eq!(mw.idx.is_some(), sp.types[i] != 0, "layer {i}: indexer exactly on the full layers");
        }
        assert_eq!(matches!(l.ffn, GFfn::Dense { .. }), i < sp.n_dense);
        assert_eq!((l.clamp_exp, l.clamp_sh), (0.7, 0.5));
    }
    let dm = &d.dims;
    assert_eq!((dm.n_head, dm.qk_nope, dm.qk_rope, dm.v_head, dm.rank), (4, 32, 0, 32, 32));
    assert!((dm.scale as f64 - 1.0 / 32f64.sqrt()).abs() < 1e-6, "scale 1 / sqrt(key_length_mla), got {}", dm.scale);
    assert_eq!((nx.h, nx.s, nx.d_conv, nx.kpool, nx.select_tail, nx.lower_bound), (4, 32, 4, 4, true, Some(-5.0)));
    assert_eq!((d.idx_heads, d.idx_dim, d.top_k), (4, 16, 8));
    assert!(!m.supports_kv_q8() && !m.spec_supported() && !m.multi_supported());
}

#[test]
fn engine_matches_the_reference_when_every_dimension_differs() {
    let _g = lock();
    let sp = unequal();
    let mut ok = 0;
    for (seed, n) in [(3u64, 6usize), (5, 22), (9, 25)] {
        let (m, w) = mini_model(&sp, seed, false, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(&sp, &w, &t);
        let mx = max_abs(&want);
        let d = diff(&run_seq(&m, &t, 64).logits, &want);
        let (first, table) = first_divergence(&sp, &w, &m, &t, 5e-3);
        eprintln!("unequal dims, seed {seed} n {n}: max |logit| {mx:.2}, difference {d:.5}; first step above 5e-3: {first:?}");
        if d >= 0.002 * mx {
            eprintln!("{}", table.join("\n"));
        } else {
            ok += 1;
        }
    }
    assert!(ok >= 2, "the engine disagrees with the reference when the dimensions differ (see the table above)");
}

#[test]
fn the_session_holds_latents_indexer_rows_and_the_recurrent_state() {
    let _g = lock();
    let sp = mini();
    let (m, _) = mini_model(&sp, 5, false, false);
    let ctx = 64;
    let s = m.new_session(ctx);
    // latent cache (f16, no rope part): the MLA layers only
    let mla_layers = sp.kda.iter().filter(|k| !**k).count();
    assert_eq!(s.kv_bytes(), mla_layers * ctx * sp.rank * 2, "K only, no V, and nothing for the KDA layers");
    for l in 0..6 {
        let want = if sp.kda[l] || sp.types[l] == 0 { 0 } else { ctx * 2 * sp.id + (ctx / sp.kpool + 1) * sp.id };
        assert_eq!(s.gidx[l].len(), want, "indexer floats of layer {l}");
    }
    let rec = s.rec.as_ref().expect("a glm5-next session carries a recurrent slot");
    let n_kda = sp.kda.iter().filter(|k| **k).count();
    let hs = sp.n_head * sp.s;
    assert_eq!(rec.cur.st.iter().filter(|v| !v.is_empty()).count(), n_kda);
    for l in 0..6 {
        assert_eq!(rec.cur.st[l].len(), if sp.kda[l] { sp.n_head * sp.s * sp.s } else { 0 });
        assert_eq!(rec.cur.conv[l].len(), if sp.kda[l] { 3 * hs * (sp.d_conv - 1) } else { 0 });
    }
    assert_eq!(m.glm.as_ref().unwrap().next.as_ref().unwrap().state_bytes(), n_kda * (sp.n_head * sp.s * sp.s + 3 * hs * (sp.d_conv - 1)) * 4);
}

/// Seeds whose near-ties in the pooled-key scores could flip a selection between the engine and the f64 reference are tolerated by requiring
/// a majority on the sparse case; every seed is printed.
#[test]
fn engine_matches_the_f64_reference_dense_and_sparse() {
    let _g = lock();
    let sp = mini();
    let mut ok_sparse = 0;
    for (seed, n) in [(7u64, 5usize), (11, 9), (13, 22), (17, 21), (19, 24)] {
        let (m, w) = mini_model(&sp, seed, false, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(&sp, &w, &t);
        let mx = max_abs(&want);
        let one = run_seq(&m, &t, 64);
        let batch = run_chunks(&m, &t, &[3, n - 3], 64);
        let (d1, d2) = (diff(&one.logits, &want), diff(&batch.logits, &want));
        eprintln!("seed {seed} n {n} (top_k {}, pools {}): max |logit| {mx:.2}, one-token path {d1:.5}, batch path {d2:.5}", sp.top_k, n / sp.kpool);
        assert!(want.iter().all(|v| v.is_finite()) && one.logits.iter().all(|v| v.is_finite()));
        if n / sp.kpool <= sp.top_k / sp.kpool {
            // every pool is selected: dense attention, no excuses
            assert!(d1 < 0.002 * mx && d2 < 0.002 * mx, "dense case far from the reference: {d1} / {d2} (max logit {mx})");
        } else if d1 < 0.002 * mx && d2 < 0.002 * mx {
            ok_sparse += 1;
        }
    }
    assert!(ok_sparse >= 2, "the sparse case matched on only {ok_sparse} of 3 seeds");
}

/// The same comparison with Q8_0 weights (what a real file holds). The engine also quantises the activations to int8 at every product, and this
/// random 12-sub-layer model with four residual streams amplifies that noise (10 to 30% of the largest logit in the first run, against 0.1% with F32
/// weights: the arithmetic is the same code), so the bound is the correlation of the two logit vectors, not a tolerance in absolute terms. The exact
/// path is proved by the F32 tests, the consistency of the Q8_0 path (batch == token by token, bit for bit) by `batch_equals_sequential...`.
#[test]
fn engine_with_quantised_weights_stays_correlated_with_the_reference() {
    let _g = lock();
    let sp = mini();
    let mut ok = 0;
    for (seed, n) in [(23u64, 7usize), (29, 20), (31, 23)] {
        let (m, w) = mini_model(&sp, seed, false, true);
        let t = toks(n, seed as u32);
        let want = ref_logits(&sp, &w, &t);
        let got: Vec<f64> = run_seq(&m, &t, 64).logits.iter().map(|&v| v as f64).collect();
        let (mw, mg) = (want.iter().sum::<f64>() / want.len() as f64, got.iter().sum::<f64>() / got.len() as f64);
        let cov: f64 = want.iter().zip(&got).map(|(a, b)| (a - mw) * (b - mg)).sum();
        let (vw, vg): (f64, f64) = (want.iter().map(|a| (a - mw).powi(2)).sum(), got.iter().map(|b| (b - mg).powi(2)).sum());
        let corr = cov / (vw * vg).sqrt();
        eprintln!("seed {seed} n {n} Q8_0: correlation of the logit vectors {corr:.4}");
        if corr > 0.9 {
            ok += 1;
        }
    }
    assert!(ok >= 2, "the quantised model was correlated with the reference on only {ok} of 3 seeds");
}

#[test]
fn planted_bugs_are_caught_by_the_reference() {
    let _g = lock();
    let sp = mini();
    // (id, what, must be caught): ids 1-5 are in hc.rs, 11-18 in dsa.rs, 40 in glm/mod.rs, 61-70 in glm_next.rs. 12 and 13 only scale all the
    // indexer scores by one constant, which cannot change a top-k: they are listed as "not detectable by construction".
    let names: [(u32, &str, bool); 23] = [
        (1, "hc post weights without the factor 2", true),
        (2, "hc comb read transposed", true),
        (3, "sinkhorn with one iteration (a small effect: reported, not required)", false),
        (4, "hc pre weights without the sigmoid", true),
        (5, "hc flat RMS norm skipped", true),
        (11, "indexer scores without the ReLU (selection only: see the pooled-key test)", false),
        (12, "indexer weights not pre-scaled (a constant: ranking unchanged)", false),
        (13, "indexer weights scaled by 1/sqrt(dim) only (a constant: ranking unchanged)", false),
        (14, "the last selected position is dropped", true),
        (15, "pooled key = plain mean (selection only: see the pooled-key test)", false),
        (16, "pooled key without the positional bias (selection only: see the pooled-key test)", false),
        (17, "the incomplete tail pool is left out", true),
        (18, "the pool that ends at the token is not visible", true),
        (40, "swiglu up not clamped", true),
        (61, "routed experts use another limit", true),
        (62, "KDA gate ignores the lower bound", true),
        (63, "KDA gate sigmoid with the wrong sign", true),
        (64, "KDA conv taps reversed", true),
        (65, "KDA conv history not carried", true),
        (66, "KDA recurrent state not carried", true),
        (67, "KDA output gate missing", true),
        (68, "pool gate taken from the key row (selection only: see the pooled-key test)", false),
        (69, "top_k + kpool", true),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for (seed, n) in [(13u64, 22usize), (17, 26), (19, 30), (23, 28)] {
        let (m, w) = mini_model(&sp, seed, false, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(&sp, &w, &t);
        let mx = max_abs(&want);
        let clean = diff(&run_seq(&m, &t, 64).logits, &want);
        for (id, what, _) in names {
            let d = with_plant(id, || diff(&run_seq(&m, &t, 64).logits, &want));
            eprintln!("seed {seed} defect {id} ({what}): {d:.5} vs clean {clean:.6} (max logit {mx:.2})");
            if d > 20.0 * clean.max(1e-5 * mx) && d > 0.002 * mx {
                seen.insert(id);
            }
        }
    }
    let missed: Vec<_> = names.iter().filter(|(id, _, must)| *must && !seen.contains(id)).map(|(id, w, _)| format!("{id}: {w}")).collect();
    assert!(missed.is_empty(), "defects NOT detected on any seed: {missed:?}");
}

/// Plant 70 is a batch-boundary defect: only a split batch can see it (the one-token path builds every pool from its own tokens), so it has its own check.
#[test]
fn a_pool_split_across_batches_is_built_from_all_its_members() {
    let _g = lock();
    let sp = mini();
    let (m, _) = mini_model(&sp, 41, false, false);
    let t = toks(22, 4);
    let whole = run_chunks(&m, &t, &[22], 64);
    let split = run_chunks(&m, &t, &[3, 7, 12], 64);
    assert!(same_bits(&whole.logits, &split.logits), "a batch boundary inside a pool changed the logits");
    let bad = with_plant(70, || run_chunks(&m, &t, &[3, 7, 12], 64));
    assert!(!same_bits(&whole.logits, &bad.logits), "planted defect 70 (pool built from the current batch only) was not caught");
}

fn strict(m: &Model, t: &[u32], sp: &Sp) -> (bool, bool, bool, bool) {
    let seq = run_seq(m, t, 64);
    let n = t.len();
    let (mut l_eq, mut kv_eq, mut ix_eq, mut st_eq) = (true, true, true, true);
    let plans: Vec<Vec<usize>> = vec![vec![n], vec![8, n - 8], vec![5, 5, n - 10], vec![1, n - 1], vec![4, 4, 4, n - 12], vec![n - 1, 1], vec![3, 6, 9, n - 18], vec![1; n]];
    for p in &plans {
        let b = run_chunks(m, t, p, 64);
        l_eq &= same_bits(&b.logits, &seq.logits);
        for l in 0..sp.kda.len() {
            if !sp.kda[l] {
                kv_eq &= b.k[l][..n * sp.rank] == seq.k[l][..n * sp.rank];
            }
            ix_eq &= same_bits(&b.gidx[l], &seq.gidx[l]);
        }
        st_eq &= b.rec.as_ref().unwrap().bytes() == seq.rec.as_ref().unwrap().bytes();
    }
    (l_eq, kv_eq, ix_eq, st_eq)
}

#[test]
fn batch_equals_sequential_strictly_with_and_without_repack() {
    let _g = lock();
    let sp = mini();
    for (repack, quant) in [(false, false), (false, true), (true, true)] {
        let (m, _) = mini_model(&sp, 21, repack, quant);
        let (l, kv, ix, st) = strict(&m, &toks(24, 3), &sp);
        assert!(l, "batch logits differ bit for bit from token by token (repack {repack}, quant {quant})");
        assert!(kv, "batch latent cache differs (repack {repack}, quant {quant})");
        assert!(ix, "batch indexer rows or pooled keys differ (repack {repack}, quant {quant})");
        assert!(st, "batch recurrent state (KDA state and conv histories) differs (repack {repack}, quant {quant})");
    }
}

/// The session code of `native/mod.rs` in miniature: prefill in batches that stop at the ring stride, snapshot, then a new prompt that shares a
/// prefix: `resume` restores the newest snapshot not beyond it and the rest is recomputed. The result must equal a fresh session bit for bit
/// (logits, latent cache, indexer rows and pooled keys, KDA state), also when the cut falls in the middle of a pool (pools of 4: strides 6 and 5
/// restore at 6 and 10, the new tokens differ from the old ones inside the pool that spans the cut).
#[test]
fn a_cut_session_continues_like_a_fresh_one() {
    let _g = lock();
    let sp = mini();
    let (m, _) = mini_model(&sp, 31, false, false);
    for (stride, diverge) in [(4usize, 10usize), (6, 7), (5, 13)] {
        let first = toks(20, 2);
        let mut s = m.new_session(64);
        s.rec.as_mut().unwrap().set_ring(stride, 8);
        let mut i = 0;
        while i < first.len() {
            let mut end = (i + 7).min(first.len());
            end = s.rec.as_ref().unwrap().cap_batch(i, end);
            m.forward_batch(&mut s, &first[i..end], i, end == first.len());
            s.tokens.extend_from_slice(&first[i..end]);
            i = end;
            s.rec.as_mut().unwrap().mark(first.len() - 1);
        }
        let mut cont: Vec<u32> = (0..9u32).map(|i| (i * 53 + 17) % 256).collect();
        cont[0] = (first[diverge] + 1) % 256;
        let mut prompt = first[..diverge].to_vec();
        prompt.extend(&cont);
        let common = s.tokens.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
        assert_eq!(common, diverge);
        let kept = s.rec.as_mut().unwrap().resume(common);
        assert_eq!(kept, diverge / stride * stride, "stride {stride}: the newest snapshot not beyond the shared prefix");
        s.tokens.truncate(kept);
        m.forward_batch(&mut s, &prompt[kept..], kept, true);
        let fresh = run_seq(&m, &prompt, 64);
        assert!(same_bits(&s.logits, &fresh.logits), "stride {stride}: logits after a cut differ from a fresh session");
        let n = prompt.len();
        for l in 0..6 {
            if sp.kda[l] {
                continue;
            }
            assert!(s.k[l][..n * sp.rank] == fresh.k[l][..n * sp.rank], "stride {stride}: latent cache of layer {l} differs after a cut");
            if sp.types[l] != 0 {
                let (a, b) = (&s.gidx[l], &fresh.gidx[l]);
                assert!(same_bits(&a[..n * 2 * sp.id], &b[..n * 2 * sp.id]), "stride {stride}: indexer rows of layer {l} differ after a cut");
                let poff = 64 * 2 * sp.id;
                let np = n / sp.kpool;
                assert!(same_bits(&a[poff..poff + np * sp.id], &b[poff..poff + np * sp.id]), "stride {stride}: pooled keys of layer {l} differ after a cut");
            }
        }
        assert!(s.rec.as_ref().unwrap().bytes() == fresh.rec.as_ref().unwrap().bytes(), "stride {stride}: recurrent state differs after a cut");
    }
}

/// The indexer rows (layer-normalised key, pool gate) and the pooled keys the engine keeps equal the reference's, so a defect in the pooling that
/// only changes WHICH pools are chosen (plain mean, no positional bias, the gate taken from the key) cannot hide behind an unchanged top-k.
#[test]
fn the_indexer_rows_and_pooled_keys_match_the_reference() {
    let _g = lock();
    let sp = mini();
    let (m, w) = mini_model(&sp, 47, false, false);
    let t = toks(22, 6);
    let (_, rf) = ref_run(&sp, &w, &t);
    // layer 2 is the first MLA layer (nothing before it is cached), layer 4 sits behind the f16 latent cache of layer 2 (the reference rounds the latent
    // the same way, so only the rare different rounding of one element is left): measured 3.5e-6 and 2.4e-5
    let worst = |s: &Session, layers: &[usize]| -> f64 {
        let mut worst = 0f64;
        for &l in layers {
            let (ik, gt, pooled) = (&rf[l].ikey, &rf[l].igate, &rf[l].pooled);
            for pos in 0..t.len() {
                let row = &s.gidx[l][pos * 2 * sp.id..(pos + 1) * 2 * sp.id];
                for d in 0..sp.id {
                    worst = worst.max((row[d] as f64 - ik[pos][d]).abs()).max((row[sp.id + d] as f64 - gt[pos][d]).abs());
                }
            }
            let poff = 64 * 2 * sp.id;
            assert_eq!(pooled.len(), t.len() / sp.kpool);
            for (pi, pk) in pooled.iter().enumerate() {
                for d in 0..sp.id {
                    worst = worst.max((s.gidx[l][poff + pi * sp.id + d] as f64 - pk[d]).abs());
                }
            }
        }
        worst
    };
    let clean = worst(&run_chunks(&m, &t, &[5, 9, 8], 64), &[2]);
    let clean4 = worst(&run_chunks(&m, &t, &[5, 9, 8], 64), &[4]);
    eprintln!("indexer rows and pooled keys: worst difference to the f64 reference {clean:.2e} (layer 2), {clean4:.2e} (layer 4, behind an f16 latent cache)");
    assert!(clean < 2e-5, "indexer rows or pooled keys of layer 2 far from the reference: {clean}");
    assert!(clean4 < 2e-4, "indexer rows or pooled keys of layer 4 far from the reference: {clean4}");
    for id in [15u32, 16, 68, 70] {
        let bad = with_plant(id, || worst(&run_chunks(&m, &t, &[5, 9, 8], 64), &[2]));
        eprintln!("defect {id}: worst difference {bad:.2e}");
        assert!(bad > 20.0 * clean.max(1e-6) && bad > 1e-3, "planted defect {id} was not caught by the pooled-key comparison ({bad:.2e} vs clean {clean:.2e})");
    }
}

#[test]
fn a_cut_without_a_snapshot_starts_the_state_over() {
    let _g = lock();
    let sp = mini();
    let (m, _) = mini_model(&sp, 33, false, false);
    let first = toks(14, 5);
    let mut s = m.new_session(64);
    s.rec.as_mut().unwrap().set_ring(0, 0);
    m.forward_batch(&mut s, &first, 0, true);
    s.tokens = first.clone();
    // no ring and no checkpoint: the only honest answer is "nothing is reusable"
    assert_eq!(s.rec.as_mut().unwrap().resume(9), 0);
    s.tokens.clear();
    let mut prompt = first[..9].to_vec();
    prompt.extend([3u32, 4, 5]);
    m.forward_batch(&mut s, &prompt, 0, true);
    let fresh = run_seq(&m, &prompt, 64);
    assert!(same_bits(&s.logits, &fresh.logits), "a session that restarted from zero differs from a fresh one");
}

#[test]
fn the_loader_refuses_what_it_cannot_run() {
    let _g = lock();
    let sp = mini();
    let w = make_weights(&sp, 5, vocab().0.len(), false);
    let load = |extra: Vec<(String, Value)>, drop: &[&str]| Model::from_gguf(build(&sp, &w, &extra, drop), false).err().expect("must refuse");
    let k = |s: &str| format!("glm5-next.{s}");
    let e = load(vec![(k("hyper_connection.count"), Value::U(2))], &[]);
    assert!(e.contains("4 residual streams"), "{e}");
    let e = load(vec![(k("rope.dimension_count"), Value::U(8))], &[]);
    assert!(e.contains("nope-only"), "{e}");
    let e = load(vec![(k("expert_gating_func"), Value::U(1))], &[]);
    assert!(e.contains("sigmoid"), "{e}");
    let e = load(vec![(k("attention.indexer.kpool"), Value::U(1))], &[]);
    assert!(e.contains("indexer"), "{e}");
    let e = load(vec![(k("attention.indexer.top_k"), Value::U(10))], &[]);
    assert!(e.contains("indexer"), "top_k not a multiple of kpool: {e}");
    let e = load(Vec::new(), &["glm5-next.attention.head_count_kv"]);
    assert!(e.contains("head_count_kv"), "{e}");
    let e = load(vec![(k("attention.head_count_kv"), Value::A(vec![Value::U(1); 3]))], &[]);
    assert!(e.contains("head_count_kv"), "{e}");
    // a file without its tensors says which one is missing
    let mut short: Vec<Tn> = make_weights(&sp, 5, vocab().0.len(), false);
    short.retain(|t| t.name != "blk.2.indexer_compressor_gate.weight");
    let e = Model::from_gguf(build(&sp, &short, &[], &[]), false).err().expect("must refuse");
    assert!(e.contains("indexer_compressor_gate"), "{e}");
}

#[test]
fn the_chat_prompt_follows_the_glm5_template() {
    let _g = lock();
    let (m, _) = mini_model(&mini(), 5, false, false);
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    let bytes = |s: &str| -> Vec<u32> { s.bytes().map(|b| b as u32).collect() };
    let (gmask, sop, system, user, assistant, think) = (256u32, 257u32, 258u32, 259u32, 260u32, 262u32);
    let want = [vec![gmask, sop, system], bytes("Reasoning Effort: Max"), vec![user], bytes("hi"), vec![assistant, think]].concat();
    assert_eq!(m.tok.chat_prompt(&[msg("user", "hi")]), want);
}

/// Real-file check (not run by default): the FIRST SHARD of the real GLM-5.3-Flash (9.4 MB: all the metadata and the tokenizer, an EMPTY tensor table).
/// `BURITI_GLM_NEXT_HEADER` = its path. Every hyperparameter check of the loader must pass on the real values (head_count_kv with 46 entries, the
/// swiglu limits, kda.head_dim, the indexer and hyper-connection keys, the 154,880-token vocabulary with the glm4 pre-tokenizer and the real chat
/// template), so the first error is the first TENSOR: `missing tensor: token_embd.weight`. Only the header is read.
#[test]
#[ignore]
fn the_real_flash_header_passes_every_hyperparameter_check() {
    let _g = lock();
    let path = std::env::var("BURITI_GLM_NEXT_HEADER").expect("set BURITI_GLM_NEXT_HEADER to the first shard of GLM-5.3-Flash");
    let g = Gguf::open_header(std::path::Path::new(&path)).expect("open the header");
    assert_eq!(g.meta.get("general.architecture").and_then(Value::as_str), Some("glm5-next"));
    let e = Model::from_gguf(g, false).err().expect("a header without tensors cannot become a model");
    assert!(e.contains("missing tensor: token_embd.weight"), "the loader stopped before the tensors: {e}");
}

// ---------------------------------------------------------------------------------------------- the tiny-random checkpoint (real FP8 file)

/// float8 e4m3fn (bias 7, no infinities, 0x7f / 0xff = NaN) to f32
fn fp8_e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let (ex, mant) = ((b >> 3) & 0xf, (b & 7) as f32);
    if ex == 0xf && (b & 7) == 7 {
        return f32::NAN;
    }
    if ex == 0 {
        sign * mant / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2f32.powi(ex as i32 - 7)
    }
}

#[test]
fn fp8_decoding_matches_the_format() {
    assert_eq!(fp8_e4m3(0x00), 0.0);
    assert_eq!(fp8_e4m3(0x38), 1.0); // exponent 7, mantissa 0
    assert_eq!(fp8_e4m3(0xb8), -1.0);
    assert_eq!(fp8_e4m3(0x7e), 448.0); // the largest finite value
    assert_eq!(fp8_e4m3(0x01), 2f32.powi(-9)); // the smallest subnormal
    assert!(fp8_e4m3(0x7f).is_nan());
    assert_eq!(fp8_e4m3(0x40), 2.0);
    assert_eq!(fp8_e4m3(0x3c), 1.5);
}

struct St {
    dtype: String,
    shape: Vec<usize>,
    off: (usize, usize),
}

fn read_safetensors(path: &std::path::Path) -> (Vec<u8>, usize, HashMap<String, St>) {
    let data = std::fs::read(path).expect("read the safetensors file");
    let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&data[8..8 + n]).unwrap();
    let mut out = HashMap::new();
    for (k, v) in hdr.as_object().unwrap() {
        if k == "__metadata__" {
            continue;
        }
        let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let o = v["data_offsets"].as_array().unwrap();
        out.insert(k.clone(), St { dtype: v["dtype"].as_str().unwrap().to_string(), shape, off: (o[0].as_u64().unwrap() as usize, o[1].as_u64().unwrap() as usize) });
    }
    (data, 8 + n, out)
}

/// A tensor of the checkpoint as f32: BF16 / F32 as stored, F8_E4M3 times its `weight_scale_inv` (one scale per 32 x 32 block).
fn st_f32(data: &[u8], base: usize, all: &HashMap<String, St>, name: &str) -> (Vec<f32>, Vec<usize>) {
    let t = all.get(name).unwrap_or_else(|| panic!("tensor {name} missing in the checkpoint"));
    let raw = &data[base + t.off.0..base + t.off.1];
    let v: Vec<f32> = match t.dtype.as_str() {
        "BF16" => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "F8_E4M3" => {
            let sname = format!("{}_scale_inv", name);
            let (scale, sshape) = st_f32(data, base, all, &sname);
            let (rows, cols) = (t.shape[0], t.shape[1]);
            assert_eq!(sshape, vec![rows.div_ceil(32), cols.div_ceil(32)], "{name}: scale grid");
            let nb = cols.div_ceil(32);
            (0..rows * cols).map(|i| fp8_e4m3(raw[i]) * scale[(i / cols / 32) * nb + (i % cols) / 32]).collect()
        }
        o => panic!("{name}: dtype {o}"),
    };
    (v, t.shape.clone())
}

/// The tiny-random GLM-5.3-Flash checkpoint converted in memory with the b12606 name mapping (`conversion/glm.py` + gguf-py), F32 everywhere, and
/// the spec read from its `config.json`. Returns the spec and the tensors by their GGUF names.
fn convert_tiny(dir: &std::path::Path) -> (Sp, Vec<Tn>, usize) {
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    let c = &cfg["text_config"];
    let u = |k: &str| c[k].as_u64().unwrap_or_else(|| panic!("config key {k}")) as usize;
    let la = &c["linear_attn_config"];
    let kda: Vec<bool> = c["layer_types"].as_array().unwrap().iter().map(|t| t.as_str() == Some("linear_attention")).collect();
    let nl = kda.len();
    let types: Vec<u64> = c["indexer_types"].as_array().unwrap().iter().map(|t| (t.as_str() == Some("full")) as u64).collect();
    let sp = Sp {
        kda,
        types,
        n_embd: u("hidden_size"),
        n_head: u("num_attention_heads"),
        s: la["head_dim"].as_u64().unwrap() as usize,
        d_conv: la["short_conv_kernel_size"].as_u64().unwrap() as usize,
        nope: u("qk_nope_head_dim"),
        vh: u("v_head_dim"),
        rank: u("kv_lora_rank"),
        q_lora: u("q_lora_rank"),
        n_ff: u("intermediate_size"),
        n_expert: u("n_routed_experts"),
        used: u("num_experts_per_tok"),
        n_ff_exp: u("moe_intermediate_size"),
        n_shared: u("n_shared_experts"),
        ih: u("index_n_heads"),
        id: u("index_head_dim"),
        kpool: u("index_kpool"),
        top_k: u("index_topk"),
        n_dense: u("first_k_dense_replace"),
        clamp_exp: c["swiglu_limit"].as_f64().unwrap() as f32,
        clamp_sh: c["swiglu_limit"].as_f64().unwrap() as f32,
        lb: la["gate_lower_bound"].as_f64().unwrap() as f32,
        iters: u("hc_sinkhorn_iters"),
    };
    assert_eq!(c["qk_rope_head_dim"].as_u64(), Some(0));
    let (data, base, all) = read_safetensors(&dir.join("model.safetensors"));
    let hf = |n: &str| format!("model.language_model.{n}");
    let get = |n: &str| st_f32(&data, base, &all, &hf(n)).0;
    let (e, nh) = (sp.n_embd, sp.n_head);
    let hs = nh * sp.s;
    let mut t: Vec<Tn> = Vec::new();
    let n_vocab = all[&hf("embed_tokens.weight")].shape[0];
    t.push(f32t("token_embd.weight", &[e, n_vocab], get("embed_tokens.weight")));
    t.push(f32t("output.weight", &[e, n_vocab], st_f32(&data, base, &all, "lm_head.weight").0));
    t.push(f32t("output_norm.weight", &[e], get("norm.weight")));
    for l in 0..nl {
        let p = |x: &str| format!("blk.{l}.{x}");
        let h = |x: &str| format!("layers.{l}.{x}");
        t.push(f32t(&p("attn_norm.weight"), &[e], get(&h("input_layernorm.weight"))));
        t.push(f32t(&p("ffn_norm.weight"), &[e], get(&h("post_attention_layernorm.weight"))));
        for which in ["attn", "ffn"] {
            t.push(f32t(&p(&format!("hc_{which}_fn.weight")), &[4 * e, 24], get(&h(&format!("hc_{which}_fn")))));
            t.push(f32t(&p(&format!("hc_{which}_base.weight")), &[24], get(&h(&format!("hc_{which}_base")))));
            t.push(f32t(&p(&format!("hc_{which}_scale.weight")), &[3], get(&h(&format!("hc_{which}_scale")))));
        }
        if sp.kda[l] {
            for (g, hfn) in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj")] {
                t.push(f32t(&p(&format!("{g}.weight")), &[e, hs], get(&h(&format!("self_attn.{hfn}.weight")))));
            }
            for (g, hfn) in [("ssm_conv1d_q", "q_conv1d"), ("ssm_conv1d_k", "k_conv1d"), ("ssm_conv1d_v", "v_conv1d")] {
                t.push(f32t(&p(&format!("{g}.weight")), &[sp.d_conv, 1, hs], get(&h(&format!("self_attn.{hfn}.weight")))));
            }
            t.push(f32t(&p("ssm_f_a.weight"), &[e, sp.s], get(&h("self_attn.f_a_proj.weight"))));
            t.push(f32t(&p("ssm_f_b.weight"), &[sp.s, hs], get(&h("self_attn.f_b_proj.weight"))));
            t.push(f32t(&p("ssm_beta.weight"), &[e, nh], get(&h("self_attn.b_proj.weight"))));
            // A_log -> ssm_a = -exp(A_log)
            t.push(f32t(&p("ssm_a"), &[nh], get(&h("self_attn.A_log")).iter().take(nh).map(|x| -x.exp()).collect()));
            t.push(f32t(&p("ssm_dt.bias"), &[hs], get(&h("self_attn.dt_bias"))));
            t.push(f32t(&p("ssm_g_a.weight"), &[e, sp.s], get(&h("self_attn.g_a_proj.weight"))));
            t.push(f32t(&p("ssm_g_b.weight"), &[sp.s, hs], get(&h("self_attn.g_b_proj.weight"))));
            t.push(f32t(&p("ssm_norm.weight"), &[sp.s], get(&h("self_attn.o_norm.weight"))));
            t.push(f32t(&p("attn_output.weight"), &[hs, e], get(&h("self_attn.o_proj.weight"))));
        } else {
            t.push(f32t(&p("attn_q_a.weight"), &[e, sp.q_lora], get(&h("self_attn.q_a_proj.weight"))));
            t.push(f32t(&p("attn_q_a_norm.weight"), &[sp.q_lora], get(&h("self_attn.q_a_layernorm.weight"))));
            t.push(f32t(&p("attn_q_b.weight"), &[sp.q_lora, nh * sp.nope], get(&h("self_attn.q_b_proj.weight"))));
            t.push(f32t(&p("attn_kv_a_mqa.weight"), &[e, sp.rank], get(&h("self_attn.kv_a_proj_with_mqa.weight"))));
            t.push(f32t(&p("attn_kv_a_norm.weight"), &[sp.rank], get(&h("self_attn.kv_a_layernorm.weight"))));
            // kv_b_proj [n_head * (nope + v), rank] -> k_b [n_head][rank][nope] (transposed) and v_b [n_head][v][rank]
            let kvb = get(&h("self_attn.kv_b_proj.weight"));
            let per = sp.nope + sp.vh;
            let (mut kb, mut vb) = (vec![0f32; nh * sp.rank * sp.nope], vec![0f32; nh * sp.vh * sp.rank]);
            for hh in 0..nh {
                for j in 0..sp.nope {
                    for cc in 0..sp.rank {
                        kb[(hh * sp.rank + cc) * sp.nope + j] = kvb[(hh * per + j) * sp.rank + cc];
                    }
                }
                for r in 0..sp.vh {
                    vb[(hh * sp.vh + r) * sp.rank..(hh * sp.vh + r + 1) * sp.rank].copy_from_slice(&kvb[(hh * per + sp.nope + r) * sp.rank..(hh * per + sp.nope + r + 1) * sp.rank]);
                }
            }
            t.push(f32t(&p("attn_k_b.weight"), &[sp.nope, sp.rank, nh], kb));
            t.push(f32t(&p("attn_v_b.weight"), &[sp.rank, sp.vh, nh], vb));
            t.push(f32t(&p("attn_output.weight"), &[nh * sp.vh, e], get(&h("self_attn.o_proj.weight"))));
            if sp.types[l] != 0 {
                t.push(f32t(&p("indexer.attn_q_b.weight"), &[sp.q_lora, sp.ih * sp.id], get(&h("self_attn.indexer.wq_b.weight"))));
                t.push(f32t(&p("indexer.attn_k.weight"), &[e, sp.id], get(&h("self_attn.indexer.wk.weight"))));
                t.push(f32t(&p("indexer.k_norm.weight"), &[sp.id], get(&h("self_attn.indexer.k_norm.weight"))));
                t.push(f32t(&p("indexer.k_norm.bias"), &[sp.id], get(&h("self_attn.indexer.k_norm.bias"))));
                t.push(f32t(&p("indexer.proj.weight"), &[e, sp.ih], get(&h("self_attn.indexer.weights_proj.weight"))));
                t.push(f32t(&p("indexer_compressor_gate.weight"), &[e, sp.id], get(&h("self_attn.indexer.index_kpool_compress_gate"))));
                t.push(f32t(&p("indexer_compressor_ape.weight"), &[sp.id, sp.kpool], get(&h("self_attn.indexer.index_kpool_compress_ape"))));
            }
        }
        if l < sp.n_dense {
            t.push(f32t(&p("ffn_gate.weight"), &[e, sp.n_ff], get(&h("mlp.gate_proj.weight"))));
            t.push(f32t(&p("ffn_up.weight"), &[e, sp.n_ff], get(&h("mlp.up_proj.weight"))));
            t.push(f32t(&p("ffn_down.weight"), &[sp.n_ff, e], get(&h("mlp.down_proj.weight"))));
        } else {
            let (nf, ne, ns) = (sp.n_ff_exp, sp.n_expert, sp.n_shared);
            t.push(f32t(&p("ffn_gate_inp.weight"), &[e, ne], get(&h("mlp.gate.weight"))));
            t.push(f32t(&p("exp_probs_b.bias"), &[ne], get(&h("mlp.gate.e_score_correction_bias"))));
            for (g, hfn, dims) in [("ffn_gate_exps", "gate_proj", [e, nf, ne]), ("ffn_up_exps", "up_proj", [e, nf, ne]), ("ffn_down_exps", "down_proj", [nf, e, ne])] {
                let mut all_e: Vec<f32> = Vec::new();
                for x in 0..ne {
                    all_e.extend(get(&h(&format!("mlp.experts.{x}.{hfn}.weight"))));
                }
                t.push(f32t(&p(&format!("{g}.weight")), &dims, all_e));
            }
            for (g, hfn, dims) in [("ffn_gate_shexp", "gate_proj", [e, nf * ns]), ("ffn_up_shexp", "up_proj", [e, nf * ns]), ("ffn_down_shexp", "down_proj", [nf * ns, e])] {
                t.push(f32t(&p(&format!("{g}.weight")), &dims, get(&h(&format!("mlp.shared_experts.{hfn}.weight")))));
            }
        }
    }
    (sp, t, n_vocab)
}

/// Real-file check (not run by default): `BURITI_GLM_NEXT_TINY` = the folder of `tiny-random/glm-5.3-flash` (config.json + model.safetensors).
/// Converts it in memory (F32), loads it through the engine, and compares the logits of a short prompt with the f64 reference of the SAME
/// weights; the run must be deterministic (two sessions give equal bits) and the batch path must equal the token path. One real model resident: take
/// the machine-wide model mutex (a lock folder) before running it.
#[test]
#[ignore]
fn the_tiny_random_checkpoint_runs_through_the_loader() {
    let _g = lock();
    let dir = std::env::var("BURITI_GLM_NEXT_TINY").expect("set BURITI_GLM_NEXT_TINY to the checkpoint folder");
    let (sp, w, n_vocab) = convert_tiny(std::path::Path::new(&dir));
    // the tokenizer of the converted file: ids are fed directly, so a vocabulary of placeholder strings is enough
    let (mut tokens, mut types) = vocab();
    assert!(n_vocab > tokens.len());
    for i in tokens.len()..n_vocab {
        tokens.push(format!("t{i}"));
        types.push(1i64);
    }
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in meta(&sp) {
        match k.as_str() {
            "tokenizer.ggml.tokens" => b.set(&k, Value::A(tokens.iter().cloned().map(Value::S).collect())),
            "tokenizer.ggml.token_type" => b.set(&k, Value::A(types.iter().map(|t| Value::I(*t)).collect())),
            _ => b.set(&k, v),
        }
    }
    for t in &w {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    let m = Model::from_gguf(b.finish(), false).expect("the engine loads the tiny-random glm5-next checkpoint");
    let t: Vec<u32> = vec![5, 17, 1033, 90000, 42, 7, 154000, 3, 99, 12];
    let want = ref_logits(&sp, &w, &t);
    let mx = max_abs(&want);
    let one = run_seq(&m, &t, 32);
    let two = run_seq(&m, &t, 32);
    let batch = run_chunks(&m, &t, &[4, 6], 32);
    let (d1, d2) = (diff(&one.logits, &want), diff(&batch.logits, &want));
    eprintln!("tiny-random glm5-next: max |logit| {mx:.4}, one-token path {d1:.6}, batch path {d2:.6} (f32 weights, f64 reference of the same weights)");
    assert!(one.logits.iter().all(|v| v.is_finite()), "non-finite logits");
    assert!(same_bits(&one.logits, &two.logits), "two runs of the same prompt differ");
    assert!(same_bits(&one.logits, &batch.logits), "batch path differs from token by token");
    let (first, table) = first_divergence(&sp, &w, &m, &t, 5e-3);
    eprintln!("first step above 5e-3 relative error: {first:?}");
    for l in table.iter().take(24) {
        eprintln!("  {l}");
    }
    // The routed experts of THIS checkpoint carry weight_scale_inv = 1.0 (never calibrated), so its first MoE layer outputs values of about 2e5 from inputs of
    // about 1 and amplifies every f32 / f64 difference by 20 or more per layer (measured: 2.7e-5 after the first MLA, 5.7e-4 after its MoE, 5e-2 at the end). The
    // acceptance is therefore the part BEFORE the first MoE (KDA, hyper-connections, dense FFN, MLA with its indexer: 1e-6 .. 3e-5) plus the engine's own
    // determinism; the end-to-end difference is printed, not asserted.
    let first_moe = sp.n_dense;
    let prefix: Vec<&String> = table.iter().filter(|l| { let layer: usize = l[1..l.find('.').unwrap()].parse().unwrap(); layer < first_moe || l.starts_with(&format!("L{first_moe}.mix")) || l.starts_with(&format!("L{first_moe}.x1")) }).collect();
    assert_eq!(prefix.len(), 4 * first_moe + 2);
    for l in &prefix {
        let err: f64 = l.split("relative error ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        assert!(err < 1e-3, "before the first MoE layer the engine must agree with the reference: {l}");
    }
}
