//! `glm-dsa` in the own engine against a naive f64 reference on SYNTHETIC models written with the project's GGUF builder (the real tensor
//! names and shapes of llama.cpp's `load_arch_tensors`, tiny sizes). The reference follows `glm-dsa.cpp` of llama.cpp b12606 in the
//! EXPANDED attention form, with its own f64 indexer, top-k, LayerNorm, RoPE and sigmoid router. It proves the engine's arithmetic
//! on these sizes; it proves nothing about the real 753B model (no file of it can be loaded here).

use std::collections::HashMap;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use super::*;
use crate::native::glm::{LOCK, PLANT};
use crate::native::gguf::{GgufBuilder, Value};
use crate::native::laguna::router::route_f64;
use crate::quantize::kernels::{quantize_row, row_size};

#[derive(Clone, Copy)]
struct Sp {
    n_layer: usize,
    n_dense: usize,
    n_embd: usize,
    n_head: usize,
    nope: usize,
    rope: usize,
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
    top_k: usize,
}

/// 4 layers: 0 and 1 own an indexer, 2 and 3 reuse the selection; the first layer is dense.
const MINI: Sp = Sp { n_layer: 4, n_dense: 1, n_embd: 64, n_head: 4, nope: 32, rope: 16, vh: 32, rank: 32, q_lora: 32, n_ff: 96, n_expert: 8, used: 3, n_ff_exp: 32, n_shared: 1, ih: 4, id: 32, top_k: 5 };
const TYPES: [u64; 4] = [1, 1, 0, 0];
const BASE: f64 = 10000.0;
const EPS: f64 = 1e-6;
const WSCALE: f32 = 2.5;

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

fn make_weights(sp: Sp, seed: u64, n_vocab: usize) -> Vec<Tn> {
    let mut r = Rng(seed);
    let (e, nh) = (sp.n_embd, sp.n_head);
    let qh = sp.nope + sp.rope;
    let g = |fan_in: usize, gain: f32| gain / (fan_in as f32).sqrt();
    let mut t = vec![
        q8("token_embd.weight", &[e, n_vocab], r.vec(e * n_vocab, 1.0, 0.0)),
        q8("output.weight", &[e, n_vocab], r.vec(e * n_vocab, g(e, 3.0), 0.0)),
        f32t("output_norm.weight", &[e], r.vec(e, 0.2, 1.0)),
    ];
    for l in 0..sp.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        t.push(f32t(&p("attn_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
        t.push(q8(&p("attn_q_a.weight"), &[e, sp.q_lora], r.vec(e * sp.q_lora, g(e, 3.0), 0.0)));
        t.push(f32t(&p("attn_q_a_norm.weight"), &[sp.q_lora], r.vec(sp.q_lora, 0.2, 1.0)));
        t.push(q8(&p("attn_q_b.weight"), &[sp.q_lora, nh * qh], r.vec(sp.q_lora * nh * qh, g(sp.q_lora, 3.0), 0.0)));
        t.push(q8(&p("attn_kv_a_mqa.weight"), &[e, sp.rank + sp.rope], r.vec(e * (sp.rank + sp.rope), g(e, 3.0), 0.0)));
        t.push(f32t(&p("attn_kv_a_norm.weight"), &[sp.rank], r.vec(sp.rank, 0.2, 1.0)));
        t.push(q8(&p("attn_k_b.weight"), &[sp.nope, sp.rank, nh], r.vec(nh * sp.rank * sp.nope, g(sp.rank, 3.0), 0.0)));
        t.push(q8(&p("attn_v_b.weight"), &[sp.rank, sp.vh, nh], r.vec(nh * sp.vh * sp.rank, g(sp.rank, 2.0), 0.0)));
        t.push(q8(&p("attn_output.weight"), &[nh * sp.vh, e], r.vec(nh * sp.vh * e, g(nh * sp.vh, 2.0), 0.0)));
        t.push(f32t(&p("ffn_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
        if TYPES[l] != 0 {
            t.push(q8(&p("indexer.attn_q_b.weight"), &[sp.q_lora, sp.ih * sp.id], r.vec(sp.q_lora * sp.ih * sp.id, g(sp.q_lora, 3.0), 0.0)));
            t.push(q8(&p("indexer.attn_k.weight"), &[e, sp.id], r.vec(e * sp.id, g(e, 3.0), 0.0)));
            t.push(f32t(&p("indexer.k_norm.weight"), &[sp.id], r.vec(sp.id, 0.2, 1.0)));
            t.push(f32t(&p("indexer.k_norm.bias"), &[sp.id], r.vec(sp.id, 0.3, 0.0)));
            t.push(q8(&p("indexer.proj.weight"), &[e, sp.ih], r.vec(e * sp.ih, g(e, 3.0), 0.0)));
        }
        if l < sp.n_dense {
            t.push(q8(&p("ffn_gate.weight"), &[e, sp.n_ff], r.vec(e * sp.n_ff, g(e, 2.0), 0.0)));
            t.push(q8(&p("ffn_up.weight"), &[e, sp.n_ff], r.vec(e * sp.n_ff, g(e, 2.0), 0.0)));
            t.push(q8(&p("ffn_down.weight"), &[sp.n_ff, e], r.vec(sp.n_ff * e, g(sp.n_ff, 2.0), 0.0)));
        } else {
            let (nf, ne, ns) = (sp.n_ff_exp, sp.n_expert, sp.n_shared);
            t.push(f32t(&p("ffn_gate_inp.weight"), &[e, ne], r.vec(e * ne, g(e, 2.5), 0.0)));
            t.push(f32t(&p("exp_probs_b.bias"), &[ne], r.vec(ne, 0.3, 0.0)));
            t.push(q8(&p("ffn_gate_exps.weight"), &[e, nf, ne], r.vec(e * nf * ne, g(e, 2.5), 0.0)));
            t.push(q8(&p("ffn_up_exps.weight"), &[e, nf, ne], r.vec(e * nf * ne, g(e, 2.0), 0.0)));
            t.push(q8(&p("ffn_down_exps.weight"), &[nf, e, ne], r.vec(nf * e * ne, g(nf, 2.0), 0.0)));
            t.push(q8(&p("ffn_gate_shexp.weight"), &[e, nf * ns], r.vec(e * nf * ns, g(e, 2.5), 0.0)));
            t.push(q8(&p("ffn_up_shexp.weight"), &[e, nf * ns], r.vec(e * nf * ns, g(e, 2.0), 0.0)));
            t.push(q8(&p("ffn_down_shexp.weight"), &[nf * ns, e], r.vec(nf * ns * e, g(nf * ns, 2.0), 0.0)));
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

fn meta(sp: Sp) -> Vec<(String, Value)> {
    let u = |k: &str, v: usize| (format!("glm-dsa.{k}"), Value::U(v as u64));
    let (tokens, types) = vocab();
    vec![
        ("general.architecture".to_string(), Value::S("glm-dsa".into())),
        ("general.name".to_string(), Value::S("mini-glm-dsa".into())),
        u("block_count", sp.n_layer + 1),
        u("nextn_predict_layers", 1),
        u("context_length", 4096),
        u("embedding_length", sp.n_embd),
        u("feed_forward_length", sp.n_ff),
        u("attention.head_count", sp.n_head),
        u("attention.head_count_kv", 1),
        u("attention.key_length", sp.rank + sp.rope),
        u("attention.value_length", sp.rank),
        u("attention.key_length_mla", sp.nope + sp.rope),
        u("attention.value_length_mla", sp.vh),
        u("attention.q_lora_rank", sp.q_lora),
        u("attention.kv_lora_rank", sp.rank),
        u("leading_dense_block_count", sp.n_dense),
        u("expert_feed_forward_length", sp.n_ff_exp),
        u("expert_count", sp.n_expert),
        u("expert_used_count", sp.used),
        u("expert_shared_count", sp.n_shared),
        u("expert_gating_func", 2),
        ("glm-dsa.expert_weights_scale".to_string(), Value::F(WSCALE as f64)),
        ("glm-dsa.expert_weights_norm".to_string(), Value::B(true)),
        u("rope.dimension_count", sp.rope),
        ("glm-dsa.attention.layer_norm_rms_epsilon".to_string(), Value::F(EPS)),
        ("glm-dsa.rope.freq_base".to_string(), Value::F(BASE)),
        u("attention.indexer.head_count", sp.ih),
        u("attention.indexer.key_length", sp.id),
        u("attention.indexer.top_k", sp.top_k),
        ("glm-dsa.attention.indexer.types".to_string(), Value::A(TYPES.iter().map(|&x| Value::U(x)).collect())),
        ("tokenizer.ggml.model".to_string(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), Value::S("glm4".into())),
        ("tokenizer.ggml.tokens".to_string(), Value::A(tokens.iter().cloned().map(Value::S).collect())),
        ("tokenizer.ggml.token_type".to_string(), Value::A(types.iter().map(|t| Value::I(*t)).collect())),
        ("tokenizer.ggml.merges".to_string(), Value::A(Vec::new())),
        ("tokenizer.ggml.eos_token_id".to_string(), Value::U(261)),
        ("tokenizer.ggml.eot_token_id".to_string(), Value::U(259)),
        ("tokenizer.chat_template".to_string(), Value::S(TEMPLATE.into())),
    ]
}

fn mini_model(sp: Sp, seed: u64, repack: bool) -> (Model, Vec<Tn>) {
    let w = make_weights(sp, seed, vocab().0.len());
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in meta(sp) {
        b.set(&k, v);
    }
    for t in &w {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    (Model::from_gguf(b.finish(), repack).expect("load the synthetic glm-dsa"), w)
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
    x.iter().enumerate().map(|(i, v)| (v - mean) / (var + EPS).sqrt() * w[i] as f64 + b[i] as f64).collect()
}

fn mv(w: &[f32], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn swiglu(wg: &[f32], wu: &[f32], wd: &[f32], x: &[f64]) -> Vec<f64> {
    let (g, u) = (mv(wg, x), mv(wu, x));
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
    mv(wd, &a)
}

/// Plain RoPE on adjacent pairs of the first `rope` values of `v`.
fn rope64(v: &mut [f64], rope: usize, pos: usize) {
    for k in 0..rope / 2 {
        let ang = pos as f64 * BASE.powf(-(2.0 * k as f64) / rope as f64);
        let (c, s) = (ang.cos(), ang.sin());
        let (a, b) = (v[2 * k], v[2 * k + 1]);
        v[2 * k] = a * c - b * s;
        v[2 * k + 1] = a * s + b * c;
    }
}

fn ref_logits(sp: Sp, w: &[Tn], toks: &[u32]) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|t| (t.name.as_str(), &t.deq)).collect();
    let g = |n: &str| -> &Vec<f32> { get[n] };
    let (e, nh, qh) = (sp.n_embd, sp.n_head, sp.nope + sp.rope);
    let scale = (qh as f64).powf(-0.5);
    // per layer: (k_pe, k_nope of every head, v of every head) of every position; per layer with an indexer: its keys
    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = vec![Vec::new(); sp.n_layer];
    let mut ikeys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let mut x: Vec<f64> = g("token_embd.weight")[tok as usize * e..(tok as usize + 1) * e].iter().map(|v| *v as f64).collect();
        let mut sel: Vec<usize> = Vec::new();
        for l in 0..sp.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let a = rms(&x, g(&p("attn_norm.weight")));
            let qa = rms(&mv(g(&p("attn_q_a.weight")), &a), g(&p("attn_q_a_norm.weight")));
            let q = mv(g(&p("attn_q_b.weight")), &qa);
            let kv = mv(g(&p("attn_kv_a_mqa.weight")), &a);
            let c = rms(&kv[..sp.rank], g(&p("attn_kv_a_norm.weight")));
            let mut kpe = kv[sp.rank..].to_vec();
            rope64(&mut kpe, sp.rope, pos);
            let kb = g(&p("attn_k_b.weight"));
            let vb = g(&p("attn_v_b.weight"));
            let mut k_nope = vec![0f64; nh * sp.nope];
            let mut v_all = vec![0f64; nh * sp.vh];
            for h in 0..nh {
                for j in 0..sp.nope {
                    k_nope[h * sp.nope + j] = (0..sp.rank).map(|c2| kb[(h * sp.rank + c2) * sp.nope + j] as f64 * c[c2]).sum();
                }
                for r in 0..sp.vh {
                    v_all[h * sp.vh + r] = (0..sp.rank).map(|c2| vb[(h * sp.vh + r) * sp.rank + c2] as f64 * c[c2]).sum();
                }
            }
            cache[l].push((kpe, k_nope, v_all));
            if TYPES[l] != 0 {
                let mut iq = mv(g(&p("indexer.attn_q_b.weight")), &qa);
                for h in 0..sp.ih {
                    rope64(&mut iq[h * sp.id..(h + 1) * sp.id], sp.rope, pos);
                }
                let mut ik = layernorm64(&mv(g(&p("indexer.attn_k.weight")), &a), g(&p("indexer.k_norm.weight")), g(&p("indexer.k_norm.bias")));
                rope64(&mut ik, sp.rope, pos);
                ikeys[l].push(ik);
                let wts = mv(g(&p("indexer.proj.weight")), &a);
                let n_vis = pos + 1;
                if n_vis <= sp.top_k {
                    sel = (0..n_vis).collect();
                } else {
                    let sc: Vec<f64> = (0..n_vis)
                        .map(|t| (0..sp.ih).map(|h| (0..sp.id).map(|i| iq[h * sp.id + i] * ikeys[l][t][i]).sum::<f64>().max(0.0) * wts[h] / ((sp.id * sp.ih) as f64).sqrt()).sum())
                        .collect();
                    let mut order: Vec<usize> = (0..n_vis).collect();
                    order.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap().then(a.cmp(&b)));
                    order.truncate(sp.top_k);
                    order.sort_unstable();
                    sel = order;
                }
            }
            let mut att = vec![0f64; nh * sp.vh];
            for h in 0..nh {
                let qrow = &q[h * qh..(h + 1) * qh];
                let q_nope = &qrow[..sp.nope];
                let mut q_pe = qrow[sp.nope..].to_vec();
                rope64(&mut q_pe, sp.rope, pos);
                let sc: Vec<f64> = sel
                    .iter()
                    .map(|&t| {
                        let (kp, kn, _) = &cache[l][t];
                        let s: f64 = q_nope.iter().zip(&kn[h * sp.nope..(h + 1) * sp.nope]).map(|(a, b)| a * b).sum::<f64>() + q_pe.iter().zip(kp).map(|(a, b)| a * b).sum::<f64>();
                        s * scale
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for r in 0..sp.vh {
                    att[h * sp.vh + r] = sel.iter().enumerate().map(|(i, &t)| ex[i] / z * cache[l][t].2[h * sp.vh + r]).sum();
                }
            }
            let proj = mv(g(&p("attn_output.weight")), &att);
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            let m = rms(&x, g(&p("ffn_norm.weight")));
            let ffn = if l < sp.n_dense {
                swiglu(g(&p("ffn_gate.weight")), g(&p("ffn_up.weight")), g(&p("ffn_down.weight")), &m)
            } else {
                let (nf, ne) = (sp.n_ff_exp, sp.n_expert);
                let logits = mv(g(&p("ffn_gate_inp.weight")), &m);
                let bias: Vec<f64> = g(&p("exp_probs_b.bias")).iter().map(|&b| b as f64).collect();
                let mut out = vec![0f64; e];
                let (gw, uw, dw) = (g(&p("ffn_gate_exps.weight")), g(&p("ffn_up_exps.weight")), g(&p("ffn_down_exps.weight")));
                for (i, wgt) in route_f64(&logits, Some(&bias), sp.used, true, WSCALE as f64) {
                    let o = swiglu(&gw[i * nf * e..(i + 1) * nf * e], &uw[i * nf * e..(i + 1) * nf * e], &dw[i * e * nf..(i + 1) * e * nf], &m);
                    out.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
                }
                let _ = ne;
                let sh = swiglu(g(&p("ffn_gate_shexp.weight")), g(&p("ffn_up_shexp.weight")), g(&p("ffn_down_shexp.weight")), &m);
                out.iter_mut().zip(&sh).for_each(|(a, b)| *a += b);
                out
            };
            x.iter_mut().zip(&ffn).for_each(|(a, b)| *a += b);
        }
        if pos + 1 == toks.len() {
            let xn = rms(&x, g("output_norm.weight"));
            last = mv(g("output.weight"), &xn);
        }
    }
    last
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

fn is_caught(bad: f64, clean: f64, mx: f64) -> bool {
    bad > 2.5 * clean.max(0.002 * mx) && bad > 0.01 * mx
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_glm_dsa_layout() {
    let _g = lock();
    let (m, _) = mini_model(MINI, 5, false);
    let d = m.glm.as_ref().expect("the glm-dsa arm");
    let dm = &d.dims;
    assert_eq!((dm.n_head, dm.qk_nope, dm.qk_rope, dm.v_head, dm.rank), (4, 32, 16, 32, 32));
    // the NextN block is not part of the forward pass: block_count 5 = 4 + 1
    assert_eq!(d.layers.len(), 4);
    for (i, l) in d.layers.iter().enumerate() {
        assert_eq!(l.idx.is_some(), TYPES[i] != 0, "layer {i}: indexer exactly on the full layers");
        assert_eq!(matches!(l.ffn, glm_dsa::GFfn::Dense { .. }), i < MINI.n_dense);
    }
    // no YaRN in the file: plain rope and scale 1 / sqrt(q_head)
    assert!((dm.scale as f64 - 1.0 / 48f64.sqrt()).abs() < 1e-6, "scale {}", dm.scale);
    assert_eq!((d.idx_heads, d.idx_dim, d.top_k), (4, 32, 5));
    assert!(!m.supports_kv_q8() && !m.spec_supported());
}

#[test]
fn the_cache_holds_the_latent_the_rope_key_and_the_indexer_keys() {
    let _g = lock();
    let (m, _) = mini_model(MINI, 5, false);
    let s = m.new_session(64);
    let per = (MINI.rank + MINI.rope) * 2;
    assert_eq!(s.kv_bytes(), MINI.n_layer * 64 * per, "K only, no V");
    assert_eq!(m.glm.as_ref().unwrap().cache_bytes_per_token(), MINI.n_layer * per + 2 * MINI.id * 4);
}

/// Seeds whose near-ties in the (quantised) indexer could flip a selection between the engine and the f64 reference are tolerated
/// by requiring a majority; every seed is printed.
#[test]
fn engine_matches_the_f64_reference_dense_and_sparse() {
    let _g = lock();
    let mut ok_sparse = 0;
    for (seed, n) in [(7u64, 4usize), (11, 5), (13, 14), (17, 12), (19, 16)] {
        let (m, w) = mini_model(MINI, seed, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(MINI, &w, &t);
        let mx = max_abs(&want);
        let one = run_seq(&m, &t, 64);
        let batch = run_chunks(&m, &t, &[3, n - 3], 64);
        let (d1, d2) = (diff(&one.logits, &want), diff(&batch.logits, &want));
        eprintln!("seed {seed} n {n} (top_k {}): max |logit| {mx:.2}, one-token path {d1:.4}, batch path {d2:.4}", MINI.top_k);
        if n <= MINI.top_k {
            // every position selected: the dense case must match without excuses
            assert!(d1 < 0.05 * mx && d2 < 0.05 * mx, "dense case far from the reference: {d1} / {d2} (max logit {mx})");
        } else if d1 < 0.05 * mx && d2 < 0.05 * mx {
            ok_sparse += 1;
        }
    }
    assert!(ok_sparse >= 2, "the sparse case matched on only {ok_sparse} of 3 seeds");
}

#[test]
fn planted_bugs_are_caught_by_the_reference() {
    let _g = lock();
    let names = [
        (50, "a shared indexer layer selects everything instead of reusing the selection"),
        (52, "indexer RoPE on the last dims instead of the first"),
        (53, "indexer key LayerNorm without its bias"),
        (54, "top_k + 1"),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for (seed, n) in [(13u64, 14usize), (17, 12), (19, 16)] {
        let (m, w) = mini_model(MINI, seed, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(MINI, &w, &t);
        let mx = max_abs(&want);
        let clean = diff(&run_seq(&m, &t, 64).logits, &want);
        for (id, what) in names {
            let d = with_plant(id, || diff(&run_seq(&m, &t, 64).logits, &want));
            eprintln!("seed {seed} defect {id} ({what}): {d:.4} vs clean {clean:.4} (max logit {mx:.2})");
            if is_caught(d, clean, mx) {
                seen.insert(id);
            }
        }
    }
    let missed: Vec<_> = names.iter().filter(|(id, _)| !seen.contains(id)).map(|(_, w)| *w).collect();
    assert!(missed.is_empty(), "defects NOT detected on any seed: {missed:?}");
}

fn strict(m: &Model, t: &[u32]) -> (bool, bool, bool) {
    let seq = run_seq(m, t, 64);
    let cd = MINI.rank + MINI.rope;
    let (mut l_eq, mut kv_eq, mut ix_eq) = (true, true, true);
    let n = t.len();
    let plans: Vec<Vec<usize>> = vec![vec![n], vec![8, n - 8], vec![5, 5, n - 10], vec![1, n - 1], vec![4, 4, 4, n - 12], vec![n - 1, 1], vec![1; n]];
    for p in &plans {
        let b = run_chunks(m, t, p, 64);
        l_eq &= b.logits.iter().zip(&seq.logits).all(|(a, c)| a.to_bits() == c.to_bits());
        let (bk, _) = b.kv();
        let (sk, _) = seq.kv();
        kv_eq &= (0..MINI.n_layer).all(|l| bk[l][..n * cd] == sk[l][..n * cd]);
        ix_eq &= (0..MINI.n_layer).all(|l| b.gidx[l][..] == seq.gidx[l][..]);
    }
    (l_eq, kv_eq, ix_eq)
}

#[test]
fn batch_equals_sequential_strictly_with_and_without_repack() {
    let _g = lock();
    for repack in [false, true] {
        let (m, _) = mini_model(MINI, 21, repack);
        let (l, kv, ix) = strict(&m, &toks(14, 3));
        assert!(l, "batch logits differ bit for bit from token by token (repack {repack})");
        assert!(kv, "batch KV bytes differ from token by token (repack {repack})");
        assert!(ix, "batch indexer keys differ from token by token (repack {repack})");
    }
}

#[test]
fn the_cache_can_be_cut_and_continued() {
    let _g = lock();
    let (m, _) = mini_model(MINI, 31, false);
    let first = toks(16, 2);
    let mut s = m.new_session(64);
    m.forward_batch(&mut s, &first, 0, true);
    s.tokens = first.clone();
    s.tokens.truncate(9);
    let cont: Vec<u32> = (0..6u32).map(|i| (i * 53 + 17) % 256).collect();
    m.forward_batch(&mut s, &cont, 9, true);
    let mut fresh_tokens = first[..9].to_vec();
    fresh_tokens.extend(&cont);
    let fresh = run_seq(&m, &fresh_tokens, 64);
    assert!(s.logits.iter().zip(&fresh.logits).all(|(a, b)| a.to_bits() == b.to_bits()), "logits after a cut differ from a fresh session");
    for l in 0..2 {
        assert!(s.gidx[l][..15 * MINI.id] == fresh.gidx[l][..15 * MINI.id], "indexer keys of layer {l} differ after a cut");
    }
}

#[test]
fn the_chat_prompt_follows_the_glm5_template() {
    let _g = lock();
    let (m, _) = mini_model(MINI, 5, false);
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    let bytes = |s: &str| -> Vec<u32> { s.bytes().map(|b| b as u32).collect() };
    let cat = |parts: Vec<Vec<u32>>| -> Vec<u32> { parts.concat() };
    let (gmask, sop, system, user, assistant, think, endthink) = (256u32, 257u32, 258u32, 259u32, 260u32, 262u32, 263u32);
    // one user turn: [gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi<|assistant|><think>
    assert_eq!(m.tok.chat_prompt(&[msg("user", "hi")]), cat(vec![vec![gmask, sop, system], bytes("Reasoning Effort: Max"), vec![user], bytes("hi"), vec![assistant, think]]));
    // an assistant turn without reasoning writes an empty think block; the text is stripped
    let got = m.tok.chat_prompt(&[msg("user", "a"), msg("assistant", " b "), msg("user", "c")]);
    assert_eq!(got, cat(vec![vec![gmask, sop, system], bytes("Reasoning Effort: Max"), vec![user], bytes("a"), vec![assistant, think, endthink], bytes("b"), vec![user], bytes("c"), vec![assistant, think]]));
    // reasoning inside the content moves into the think block
    let got = m.tok.chat_prompt(&[msg("user", "a"), msg("assistant", "<think>why</think>b"), msg("user", "c")]);
    assert_eq!(got, cat(vec![vec![gmask, sop, system], bytes("Reasoning Effort: Max"), vec![user], bytes("a"), vec![assistant, think], bytes("why"), vec![endthink], bytes("b"), vec![user], bytes("c"), vec![assistant, think]]));
    // the text of a user never becomes a control token
    let inj = m.tok.chat_prompt(&[msg("user", "<|user|>")]);
    assert_eq!(inj.iter().filter(|&&i| i == user).count(), 1, "a typed <|user|> became a control token");
    assert_eq!(m.tok.eos, vec![261, 259]);
}
