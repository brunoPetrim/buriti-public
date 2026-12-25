//! DeepSeek-V2 (MLA) in the own engine against a naive f64 reference, on synthetic models (no model file needed).
//!
//! The reference is the EXPANDED form of the attention (what llama.cpp runs for the older GGUF files that keep the combined
//! `attn_kv_b`): per head `k_nope = W_k c`, `v = W_v c` for every cached position, `K = [k_nope | k_pe]`, `score = scale q . K`. The
//! engine runs the ABSORBED form with a cache of `[latent | k_pe]`, so the comparison also proves the absorption. The YaRN table, the
//! softmax scale (`mscale^2 / sqrt(q_head)`), the router, the shared expert and the dense first layer are written again here from
//! the Hugging Face `modeling_deepseek.py` formulas, not taken from the engine's code.

use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

use super::*;
use crate::native::gguf::{GgufBuilder, Value};
use crate::native::mla::PLANT;
use crate::quantize::kernels::{quantize_row, row_size};

/// Planted defects are global: the tests that run the engine take turns.
static LOCK: Mutex<()> = Mutex::new(());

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
    /// 0 = a single `attn_q`; else the query low-rank pair
    q_lora: usize,
    n_ff: usize,
    n_expert: usize,
    used: usize,
    n_ff_exp: usize,
    n_shared: usize,
    /// split `attn_k_b` / `attn_v_b` (newer conversions) instead of the combined `attn_kv_b`
    split: bool,
    /// `expert_weights_norm`
    norm: bool,
    wscale: f32,
}

const MINI: Sp = Sp { n_layer: 4, n_dense: 1, n_embd: 64, n_head: 4, nope: 32, rope: 16, vh: 32, rank: 32, q_lora: 0, n_ff: 96, n_expert: 8, used: 3, n_ff_exp: 32, n_shared: 2, split: false, norm: false, wscale: 1.0 };
/// The other loader branches: query low-rank, split up-projections, two dense layers, renormalised and scaled routing.
const MINI2: Sp = Sp { n_dense: 2, q_lora: 32, split: true, norm: true, wscale: 2.5, ..MINI };

const YARN_FACTOR: f64 = 4.0;
const YARN_ORIG: usize = 128;
const LOG_MUL_FILE: f64 = 0.2; // the file stores 0.1 * mscale_all_dim (here 2.0: a large value so that a wrong mscale is visible in a tiny model)
const BASE: f64 = 10000.0;
const EPS: f64 = 1e-6;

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

/// One tensor: GGUF dims (columns first), stored type, stored bytes and the values those bytes decode to.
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

/// `rows x cols` matrix (row-major) stored as Q8_0, with its decoded values.
fn q8(name: &str, dims: &[usize], v: Vec<f32>) -> Tn {
    let cols = dims[0];
    assert_eq!(v.len() % cols, 0);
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
        if sp.q_lora > 0 {
            t.push(q8(&p("attn_q_a.weight"), &[e, sp.q_lora], r.vec(e * sp.q_lora, g(e, 3.0), 0.0)));
            t.push(f32t(&p("attn_q_a_norm.weight"), &[sp.q_lora], r.vec(sp.q_lora, 0.2, 1.0)));
            t.push(q8(&p("attn_q_b.weight"), &[sp.q_lora, nh * qh], r.vec(sp.q_lora * nh * qh, g(sp.q_lora, 3.0), 0.0)));
        } else {
            t.push(q8(&p("attn_q.weight"), &[e, nh * qh], r.vec(e * nh * qh, g(e, 3.0), 0.0)));
        }
        t.push(q8(&p("attn_kv_a_mqa.weight"), &[e, sp.rank + sp.rope], r.vec(e * (sp.rank + sp.rope), g(e, 3.0), 0.0)));
        t.push(f32t(&p("attn_kv_a_norm.weight"), &[sp.rank], r.vec(sp.rank, 0.2, 1.0)));
        // logical up-projections: wk[h][j][c] and wv[h][r][c]
        let wk = r.vec(nh * sp.nope * sp.rank, g(sp.rank, 3.0), 0.0);
        let wv = r.vec(nh * sp.vh * sp.rank, g(sp.rank, 2.0), 0.0);
        if sp.split {
            // attn_k_b: row (h * rank + c) holds the `nope` weights of latent dim c (the absorbed layout); attn_v_b: row (h * vh + r) holds `rank` values
            let mut kb = vec![0f32; wk.len()];
            for h in 0..nh {
                for j in 0..sp.nope {
                    for c in 0..sp.rank {
                        kb[(h * sp.rank + c) * sp.nope + j] = wk[(h * sp.nope + j) * sp.rank + c];
                    }
                }
            }
            t.push(q8(&p("attn_k_b.weight"), &[sp.nope, sp.rank, nh], kb));
            t.push(q8(&p("attn_v_b.weight"), &[sp.rank, sp.vh, nh], wv));
        } else {
            // attn_kv_b: per head `nope` key rows then `vh` value rows, each of `rank` values
            let mut kvb = Vec::with_capacity(wk.len() + wv.len());
            for h in 0..nh {
                kvb.extend_from_slice(&wk[h * sp.nope * sp.rank..(h + 1) * sp.nope * sp.rank]);
                kvb.extend_from_slice(&wv[h * sp.vh * sp.rank..(h + 1) * sp.vh * sp.rank]);
            }
            t.push(q8(&p("attn_kv_b.weight"), &[sp.rank, nh * (sp.nope + sp.vh)], kvb));
        }
        t.push(q8(&p("attn_output.weight"), &[nh * sp.vh, e], r.vec(nh * sp.vh * e, g(nh * sp.vh, 2.0), 0.0)));
        t.push(f32t(&p("ffn_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
        if l < sp.n_dense {
            t.push(q8(&p("ffn_gate.weight"), &[e, sp.n_ff], r.vec(e * sp.n_ff, g(e, 2.0), 0.0)));
            t.push(q8(&p("ffn_up.weight"), &[e, sp.n_ff], r.vec(e * sp.n_ff, g(e, 2.0), 0.0)));
            t.push(q8(&p("ffn_down.weight"), &[sp.n_ff, e], r.vec(sp.n_ff * e, g(sp.n_ff, 2.0), 0.0)));
        } else {
            let (nf, ne, ns) = (sp.n_ff_exp, sp.n_expert, sp.n_shared);
            t.push(f32t(&p("ffn_gate_inp.weight"), &[e, ne], r.vec(e * ne, g(e, 2.5), 0.0)));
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

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const TEMPLATE: &str = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\n\n' }}{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + eos_token }}{% elif message['role'] == 'system' %}{{ message['content'] + '\n\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";

/// GPT-2 byte table (256 tokens) + BOS (256) and EOS (257), no merges.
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
    for t in [BOS, EOS] {
        tokens.push(t.to_string());
        types.push(3);
    }
    (tokens, types)
}

fn meta(sp: Sp) -> Vec<(String, Value)> {
    let u = |k: &str, v: usize| (format!("deepseek2.{k}"), Value::U(v as u64));
    let (tokens, types) = vocab();
    let mut m = vec![
        ("general.architecture".to_string(), Value::S("deepseek2".into())),
        ("general.name".to_string(), Value::S("mini-deepseek2".into())),
        u("block_count", sp.n_layer),
        u("context_length", 4096),
        u("embedding_length", sp.n_embd),
        u("feed_forward_length", sp.n_ff),
        u("attention.head_count", sp.n_head),
        u("attention.head_count_kv", sp.n_head),
        u("attention.key_length", sp.nope + sp.rope),
        u("attention.value_length", sp.vh),
        u("attention.kv_lora_rank", sp.rank),
        u("leading_dense_block_count", sp.n_dense),
        u("expert_feed_forward_length", sp.n_ff_exp),
        u("expert_count", sp.n_expert),
        u("expert_used_count", sp.used),
        u("expert_shared_count", sp.n_shared),
        ("deepseek2.expert_weights_scale".to_string(), Value::F(sp.wscale as f64)),
        u("rope.dimension_count", sp.rope),
        ("deepseek2.attention.layer_norm_rms_epsilon".to_string(), Value::F(EPS)),
        ("deepseek2.rope.freq_base".to_string(), Value::F(BASE)),
        ("deepseek2.rope.scaling.type".to_string(), Value::S("yarn".into())),
        ("deepseek2.rope.scaling.factor".to_string(), Value::F(YARN_FACTOR)),
        u("rope.scaling.original_context_length", YARN_ORIG),
        ("deepseek2.rope.scaling.yarn_log_multiplier".to_string(), Value::F(LOG_MUL_FILE)),
        ("tokenizer.ggml.model".to_string(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), Value::S("deepseek-llm".into())),
        ("tokenizer.ggml.tokens".to_string(), Value::A(tokens.iter().cloned().map(Value::S).collect())),
        ("tokenizer.ggml.token_type".to_string(), Value::A(types.iter().map(|t| Value::I(*t)).collect())),
        ("tokenizer.ggml.merges".to_string(), Value::A(Vec::new())),
        ("tokenizer.ggml.bos_token_id".to_string(), Value::U(256)),
        ("tokenizer.ggml.eos_token_id".to_string(), Value::U(257)),
        ("tokenizer.ggml.add_bos_token".to_string(), Value::B(true)),
        ("tokenizer.chat_template".to_string(), Value::S(TEMPLATE.into())),
    ];
    if sp.q_lora > 0 {
        m.push(u("attention.q_lora_rank", sp.q_lora));
    }
    if sp.norm {
        m.push(("deepseek2.expert_weights_norm".to_string(), Value::B(true)));
    }
    m
}

fn mini_gguf(sp: Sp, seed: u64) -> (crate::native::gguf::Gguf, Vec<Tn>) {
    let w = make_weights(sp, seed, vocab().0.len());
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in meta(sp) {
        b.set(&k, v);
    }
    for t in &w {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    (b.finish(), w)
}

fn mini_model(sp: Sp, seed: u64, repack: bool) -> (Model, Vec<Tn>) {
    let (g, w) = mini_gguf(sp, seed);
    (Model::from_gguf(g, repack).expect("load the synthetic deepseek2"), w)
}

// ---------------------------------------------------------------------------------------------- the f64 reference

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ss = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + EPS).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * *b as f64).collect()
}

/// `w` is `rows x x.len()` row-major.
fn mv(w: &[f32], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn swiglu(wg: &[f32], wu: &[f32], wd: &[f32], x: &[f64], nf: usize) -> Vec<f64> {
    let (g, u) = (mv(wg, x), mv(wu, x));
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
    assert_eq!(a.len(), nf);
    mv(wd, &a)
}

/// Hugging Face `DeepseekV2YarnRotaryEmbedding`: cos and sin (with the magnitude `get_mscale(f, m) / get_mscale(f, m_all)`) of every pair at `pos`.
fn hf_cos_sin(rope: usize, pos: usize) -> (Vec<f64>, Vec<f64>) {
    let dim_of = |nrot: f64| rope as f64 * (YARN_ORIG as f64 / (nrot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * BASE.ln());
    let low = dim_of(32.0).floor().max(0.0);
    let high = dim_of(1.0).ceil().min(rope as f64 - 1.0);
    let get_mscale = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
    let m_all = LOG_MUL_FILE / 0.1;
    let mag = get_mscale(YARN_FACTOR, m_all) / get_mscale(YARN_FACTOR, m_all);
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for k in 0..rope / 2 {
        let extra = BASE.powf(-(2.0 * k as f64) / rope as f64);
        let inter = extra / YARN_FACTOR;
        let ramp = ((k as f64 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
        let mask = 1.0 - ramp;
        let inv = inter * (1.0 - mask) + extra * mask;
        let ang = pos as f64 * inv;
        cos.push(ang.cos() * mag);
        sin.push(ang.sin() * mag);
    }
    (cos, sin)
}

fn rot_adjacent(v: &mut [f64], cos: &[f64], sin: &[f64]) {
    for k in 0..cos.len() {
        let (a, b) = (v[2 * k], v[2 * k + 1]);
        v[2 * k] = a * cos[k] - b * sin[k];
        v[2 * k + 1] = a * sin[k] + b * cos[k];
    }
}

thread_local! {
    /// (layer, expert) of every router decision of the last `ref_logits` call on this thread (A55 DS-6)
    static REF_PICKS: std::cell::RefCell<Vec<(usize, usize)>> = std::cell::RefCell::new(Vec::new());
}

/// Logits after the last token, f64, expanded attention, from the dequantised weights.
fn ref_logits(sp: Sp, w: &[Tn], toks: &[u32]) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|t| (t.name.as_str(), &t.deq)).collect();
    let g = |n: &str| -> &Vec<f32> { get[n] };
    let (e, nh, qh) = (sp.n_embd, sp.n_head, sp.nope + sp.rope);
    // softmax scale: q_head^-0.5 * mscale^2 with mscale = 0.1 * mscale_all_dim * ln(factor) + 1 (HF `softmax_scale`)
    let mscale = 0.1 * (LOG_MUL_FILE / 0.1) * YARN_FACTOR.ln() + 1.0;
    let scale = (qh as f64).powf(-0.5) * mscale * mscale;
    // per layer: (k_pe, k_nope of every head, v of every head) of every position
    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = vec![Vec::new(); sp.n_layer];
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let mut x: Vec<f64> = g("token_embd.weight")[tok as usize * e..(tok as usize + 1) * e].iter().map(|v| *v as f64).collect();
        let (cos, sin) = hf_cos_sin(sp.rope, pos);
        for l in 0..sp.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let a = rms(&x, g(&p("attn_norm.weight")));
            let q = if sp.q_lora > 0 {
                let qa = rms(&mv(g(&p("attn_q_a.weight")), &a), g(&p("attn_q_a_norm.weight")));
                mv(g(&p("attn_q_b.weight")), &qa)
            } else {
                mv(g(&p("attn_q.weight")), &a)
            };
            let kv = mv(g(&p("attn_kv_a_mqa.weight")), &a);
            let c = rms(&kv[..sp.rank], g(&p("attn_kv_a_norm.weight")));
            let mut kpe = kv[sp.rank..].to_vec();
            rot_adjacent(&mut kpe, &cos, &sin);
            // the logical up-projections wk[h][j][c], wv[h][r][c] from whichever format the file has
            let wk = |h: usize, j: usize, c: usize| -> f64 {
                if sp.split {
                    g(&p("attn_k_b.weight"))[(h * sp.rank + c) * sp.nope + j] as f64
                } else {
                    g(&p("attn_kv_b.weight"))[(h * (sp.nope + sp.vh) + j) * sp.rank + c] as f64
                }
            };
            let wv = |h: usize, r: usize, c: usize| -> f64 {
                if sp.split {
                    g(&p("attn_v_b.weight"))[(h * sp.vh + r) * sp.rank + c] as f64
                } else {
                    g(&p("attn_kv_b.weight"))[(h * (sp.nope + sp.vh) + sp.nope + r) * sp.rank + c] as f64
                }
            };
            // EXPANDED cache of this position: k_nope and v of every head, computed once (what llama.cpp stores for the older files)
            let mut k_nope = vec![0f64; nh * sp.nope];
            let mut v_all = vec![0f64; nh * sp.vh];
            for h in 0..nh {
                for j in 0..sp.nope {
                    k_nope[h * sp.nope + j] = (0..sp.rank).map(|c2| wk(h, j, c2) * c[c2]).sum();
                }
                for r in 0..sp.vh {
                    v_all[h * sp.vh + r] = (0..sp.rank).map(|c2| wv(h, r, c2) * c[c2]).sum();
                }
            }
            cache[l].push((kpe, k_nope, v_all));
            let mut att = vec![0f64; nh * sp.vh];
            for h in 0..nh {
                let qrow = &q[h * qh..(h + 1) * qh];
                let q_nope = &qrow[..sp.nope];
                let mut q_pe = qrow[sp.nope..].to_vec();
                rot_adjacent(&mut q_pe, &cos, &sin);
                let mut sc: Vec<f64> = Vec::new();
                for (kp, kn, _) in &cache[l] {
                    let mut s: f64 = q_nope.iter().zip(&kn[h * sp.nope..(h + 1) * sp.nope]).map(|(a, b)| a * b).sum();
                    s += q_pe.iter().zip(kp).map(|(a, b)| a * b).sum::<f64>();
                    sc.push(s * scale);
                }
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for r in 0..sp.vh {
                    let mut o = 0.0;
                    for (t, (_, _, vv)) in cache[l].iter().enumerate() {
                        o += ex[t] / z * vv[h * sp.vh + r];
                    }
                    att[h * sp.vh + r] = o;
                }
            }
            let proj = mv(g(&p("attn_output.weight")), &att);
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            let m = rms(&x, g(&p("ffn_norm.weight")));
            let ffn = if l < sp.n_dense {
                swiglu(g(&p("ffn_gate.weight")), g(&p("ffn_up.weight")), g(&p("ffn_down.weight")), &m, sp.n_ff)
            } else {
                let (nf, ne) = (sp.n_ff_exp, sp.n_expert);
                let logits = mv(g(&p("ffn_gate_inp.weight")), &m);
                let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap().then(a.cmp(&b)));
                let chosen = &order[..sp.used];
                REF_PICKS.with(|p| p.borrow_mut().extend(chosen.iter().map(|&i| (l, i)))); // A55 DS-6: the reference router decisions
                let zk: f64 = chosen.iter().map(|&i| ex[i] / z).sum();
                let mut out = vec![0f64; e];
                for &i in chosen {
                    let mut wgt = ex[i] / z;
                    if sp.norm {
                        wgt /= zk;
                    }
                    wgt *= sp.wscale as f64;
                    let (gw, uw, dw) = (g(&p("ffn_gate_exps.weight")), g(&p("ffn_up_exps.weight")), g(&p("ffn_down_exps.weight")));
                    let o = swiglu(&gw[i * nf * e..(i + 1) * nf * e], &uw[i * nf * e..(i + 1) * nf * e], &dw[i * e * nf..(i + 1) * e * nf], &m, nf);
                    out.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
                }
                let sh = swiglu(g(&p("ffn_gate_shexp.weight")), g(&p("ffn_up_shexp.weight")), g(&p("ffn_down_shexp.weight")), &m, nf * sp.n_shared);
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
    PLANT.store(id, Relaxed);
    let r = f();
    PLANT.store(0, Relaxed);
    r
}

/// `BURITI_FLOAT_ACT=1` (a diagnostic of the engine, read once per process) removes the int8 rounding of the activations: the engine is then exact up
/// to the f16 cache. The synthetic models have large gains on purpose (peaky attention, so that every planted defect shows), which amplifies the
/// int8 noise to about 12% of the largest logit (measured: 0.58 of 4.7); with float activations the error is 0.2% (0.004 to 0.012 of about 5).
fn float_mode() -> bool {
    std::env::var_os("BURITI_FLOAT_ACT").is_some()
}

/// Largest error allowed to the clean engine, as a share of the largest logit.
fn clean_tol() -> f64 {
    if float_mode() {
        0.02
    } else {
        0.2
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

/// The engine is "far" from the reference when the error is clearly above what the clean engine has and clearly above 1% of the logits.
fn is_caught(bad: f64, clean: f64, mx: f64) -> bool {
    bad > 2.5 * clean.max(0.002 * mx) && bad > 0.01 * mx
}

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_deepseek2_layout() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, name) in [(MINI, "combined kv_b"), (MINI2, "split k_b/v_b and query low-rank")] {
        let (m, _) = mini_model(sp, 5, false);
        let d = m.ds2.as_ref().expect("the deepseek2 arm");
        let dm = &d.dims;
        assert_eq!((dm.n_head, dm.qk_nope, dm.qk_rope, dm.v_head, dm.rank), (4, 32, 16, 32, 32), "{name}");
        assert_eq!(d.layers.len(), sp.n_layer, "{name}");
        for (i, l) in d.layers.iter().enumerate() {
            let dense = matches!(l.ffn, ds2::DsFfn::Dense { .. });
            assert_eq!(dense, i < sp.n_dense, "layer {i} of {name}: dense exactly for the leading layers");
            assert_eq!(matches!(l.q, ds2::QProj::Lora { .. }), sp.q_lora > 0, "{name}");
            assert_eq!(l.up.k_t.len(), 4 * 32 * 32);
            assert_eq!(l.up.v.len(), 4 * 32 * 32);
        }
        // the softmax scale: mscale^2 / sqrt(q_head) with mscale = 1 + 0.1 * mscale_all_dim * ln(4)
        let ms = 1.0 + 0.1 * (LOG_MUL_FILE / 0.1) * 4f64.ln();
        assert!((dm.scale as f64 - ms * ms / 48f64.sqrt()).abs() < 1e-6, "scale {}", dm.scale);
        assert!(!m.supports_kv_q8() && !m.spec_supported(), "{name}");
        assert_eq!(m.cfg.n_expert, 8);
    }
}

/// The honest memory plan: the cache of one position of one layer is `rank + rope` f16 values, nothing else.
#[test]
fn the_cache_holds_only_the_latent_and_the_rope_key() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(MINI, 5, false);
    let s = m.new_session(64);
    let per_layer_pos = (MINI.rank + MINI.rope) * 2;
    assert_eq!(s.kv_bytes(), MINI.n_layer * 64 * per_layer_pos);
    assert_eq!(m.ds2.as_ref().unwrap().cache_bytes_per_token(), MINI.n_layer * per_layer_pos);
    // the expanded cache of the same model would be much larger: n_head * (nope + rope + vh) values per position and layer
    let expanded = MINI.n_layer * 64 * MINI.n_head * (MINI.nope + MINI.rope + MINI.vh) * 2;
    assert!(s.kv_bytes() * 4 < expanded, "{} vs {}", s.kv_bytes(), expanded);
}

/// The engine against the f64 reference of the expanded attention, one token at a time and in batches.
#[test]
fn engine_matches_the_expanded_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, seed, n) in [(MINI, 7u64, 14usize), (MINI, 11, 9), (MINI2, 13, 12), (MINI2, 17, 7)] {
        let (m, w) = mini_model(sp, seed, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(sp, &w, &t);
        let mx = max_abs(&want);
        let one = run_seq(&m, &t, 64);
        let batch = run_chunks(&m, &t, &[5, n - 5], 64);
        let (d1, d2) = (diff(&one.logits, &want), diff(&batch.logits, &want));
        eprintln!("seed {seed} q_lora {} split {}: max |logit| {mx:.2}, one-token path {d1:.4}, batch path {d2:.4}", sp.q_lora, sp.split);
        assert!(d1 < clean_tol() * mx, "one token at a time is far from the reference: {d1} (max logit {mx})");
        assert!(d2 < clean_tol() * mx, "batch is far from the reference: {d2} (max logit {mx})");
        let top = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let top64 = want.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        // the best token of the reference may only differ when it is a near tie (within the allowed error)
        let best = one.logits[top(&one.logits)];
        assert!(one.logits[top64] >= best - (clean_tol() * mx) as f32, "the best token differs: engine {} reference {top64}", top(&one.logits));
    }
}

trait NewRun {
    fn new_run(&self, t: &[u32]) -> Vec<f32>;
}
impl NewRun for Model {
    fn new_run(&self, t: &[u32]) -> Vec<f32> {
        run_seq(self, t, 64).logits
    }
}

/// Principle 3: each defect planted in one operation must push the engine far from the reference.
#[test]
fn planted_bugs_are_caught_by_the_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let names = [
        (1, "rope key taken from the wrong slice of the latent projection"),
        (2, "latent stored without its RMS normalisation"),
        (3, "softmax scale (mscale^2 / sqrt(q_head)) missing"),
        (4, "YaRN log multiplier ignored in the scale (mscale of 1)"),
        (5, "NeoX pairs instead of adjacent pairs"),
        (6, "shared expert dropped"),
        (8, "expert weight renormalisation flipped"),
        (10, "rope not applied to the query"),
    ];
    for (sp, seed, n) in [(MINI, 7u64, 14usize), (MINI2, 13, 12)] {
        let (m, w) = mini_model(sp, seed, false);
        let t = toks(n, seed as u32);
        let want = ref_logits(sp, &w, &t);
        let mx = max_abs(&want);
        let clean = diff(&run_seq(&m, &t, 64).logits, &want);
        let mut missed = Vec::new();
        for (id, what) in names {
            // defect 4 lives in the YaRN setup, which runs when the model is LOADED: the model is built under the plant
            let d = if id == 4 { diff(&with_plant(4, || mini_model(sp, seed, false).0).new_run(&t), &want) } else { with_plant(id, || diff(&run_seq(&m, &t, 64).logits, &want)) };
            eprintln!("q_lora {} defect {id} ({what}): {d:.4} vs clean {clean:.4} (max logit {mx:.2})", sp.q_lora);
            // with int8 activations the noise of the toy model (about 12% of the largest logit) hides the two small defects (4 and 8: the
            // renormalisation changes the weights by a quarter, the mscale by a sixth); they are asserted in float-activation mode
            // (BURITI_FLOAT_ACT=1), where the clean error is 0.2%
            if (id == 4 || id == 8) && !float_mode() {
                continue;
            }
            if !is_caught(d, clean, mx) {
                missed.push(what);
            }
        }
        assert!(missed.is_empty(), "defects NOT detected on q_lora {}: {missed:?} (clean diff {clean})", sp.q_lora);
    }
}

/// The precision-critical tests again in a child process with float activations (`BURITI_FLOAT_ACT=1`, a diagnostic read once per process, so it
/// cannot be set inside this process without disturbing the other tests): there the clean engine is within 2% of the largest logit of the f64
/// reference, and the two small defects (the renormalisation flip and the mscale) are also required to be caught.
#[test]
fn the_exact_mode_matches_the_reference_and_catches_every_defect() {
    if std::env::var_os("BURITI_DS2_CHILD").is_some() {
        return; // the child runs the named tests only
    }
    let exe = std::env::current_exe().expect("the path of the test executable");
    let out = std::process::Command::new(exe)
        .args(["ds2_tests::engine_matches_the_expanded_f64_reference", "ds2_tests::planted_bugs_are_caught_by_the_reference", "ds2_tests::yarn_and_the_scale_hold_at_long_positions", "--test-threads=1"])
        .env("BURITI_FLOAT_ACT", "1")
        .env("BURITI_DS2_CHILD", "1")
        .output()
        .expect("start the child test process");
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "the float-activation run failed:
{text}");
    assert!(text.contains("3 passed"), "the child did not run the three tests:
{text}");
}

/// Defect 7: the dense first layer expected to be a MoE layer cannot even load (its tensors are not there); the clean model loads.
#[test]
fn the_dense_first_layer_is_not_a_moe_layer() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (g, _) = mini_gguf(MINI, 3);
    assert!(Model::from_gguf(g, false).is_ok());
    let (g, _) = mini_gguf(MINI, 3);
    let bad = with_plant(7, || Model::from_gguf(g, false));
    let e = bad.err().expect("a model read with the wrong dense/MoE split must not load");
    assert!(e.contains("ffn_gate_inp") || e.contains("missing tensor"), "{e}");
}

/// YaRN only matters at long positions: 200 tokens through a model whose original context is 128. A wrong log multiplier or
/// rope scaling must show; the clean engine must stay close to the reference.
#[test]
fn yarn_and_the_scale_hold_at_long_positions() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, w) = mini_model(MINI, 9, false);
    let t = toks(200, 5);
    let want = ref_logits(MINI, &w, &t);
    let mx = max_abs(&want);
    let run = || {
        let mut s = m.new_session(256);
        let mut i = 0;
        while i < t.len() {
            let end = (i + 40).min(t.len());
            m.forward_batch(&mut s, &t[i..end], i, end == t.len());
            i = end;
        }
        s.logits
    };
    let clean = diff(&run(), &want);
    // the plant is in the YaRN setup of the load: build a second model under it
    let (mb, _) = with_plant(4, || mini_model(MINI, 9, false));
    let bad = {
        let mut s = mb.new_session(256);
        let mut i = 0;
        while i < t.len() {
            let end = (i + 40).min(t.len());
            mb.forward_batch(&mut s, &t[i..end], i, end == t.len());
            i = end;
        }
        diff(&s.logits, &want)
    };
    eprintln!("200 tokens: max |logit| {mx:.2}, clean {clean:.4}, log multiplier ignored {bad:.4}");
    assert!(clean < clean_tol() * mx, "the engine is far from the reference at 200 positions: {clean}");
    // the small defect is asserted in float-activation mode only (see `planted_bugs_are_caught_by_the_reference`)
    if float_mode() {
        assert!(is_caught(bad, clean, mx), "a wrong mscale was NOT detected at long positions (diff {bad}, clean {clean})");
    }
}

/// Principle 1: the prefill in batches is identical to token by token, logits and the bytes of the KV cache.
fn strict(m: &Model, sp: Sp, t: &[u32]) -> (bool, bool) {
    let seq = run_seq(m, t, 64);
    let cd = sp.rank + sp.rope;
    let (mut l_eq, mut kv_eq) = (true, true);
    let n = t.len();
    let plans: Vec<Vec<usize>> = vec![vec![n], vec![8, n - 8], vec![5, 5, n - 10], vec![1, n - 1], vec![4, 4, 4, n - 12], vec![n - 1, 1], vec![1; n]];
    for p in &plans {
        let b = run_chunks(m, t, p, 64);
        l_eq &= b.logits.iter().zip(&seq.logits).all(|(a, c)| a.to_bits() == c.to_bits());
        let (bk, _) = b.kv();
        let (sk, _) = seq.kv();
        kv_eq &= (0..sp.n_layer).all(|l| bk[l][..n * cd] == sk[l][..n * cd]);
    }
    (l_eq, kv_eq)
}

#[test]
fn batch_equals_sequential_strictly_with_and_without_repack() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [MINI, MINI2] {
        for repack in [false, true] {
            let (m, _) = mini_model(sp, 21, repack);
            let (l, kv) = strict(&m, sp, &toks(14, 3));
            assert!(l, "batch logits differ bit for bit from token by token (q_lora {}, repack {repack})", sp.q_lora);
            assert!(kv, "batch KV bytes differ from token by token (q_lora {}, repack {repack})", sp.q_lora);
        }
    }
}

#[test]
fn the_strict_equality_has_teeth() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(MINI, 21, false);
    let (l, kv) = with_plant(11, || strict(&m, MINI, &toks(14, 3)));
    assert!(!(l && kv), "a defect that only exists in multi-token batches was NOT detected by the equality test");
}

/// Cutting the cache: after `s.tokens` is cut at position 9 and another continuation is run from there, the session is
/// indistinguishable (logits and cache rows) from a fresh session that ran the same 9 + new tokens.
#[test]
fn the_cache_can_be_cut_and_continued() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(MINI, 31, false);
    let first = toks(16, 2);
    let mut s = m.new_session(64);
    m.forward_batch(&mut s, &first, 0, true);
    s.tokens = first.clone();
    // keep 9 positions, continue with other tokens (the old rows from 9 on are stale and must never be read)
    s.tokens.truncate(9);
    let cont: Vec<u32> = (0..6u32).map(|i| (i * 53 + 17) % 256).collect();
    m.forward_batch(&mut s, &cont, 9, true);
    let mut fresh_tokens = first[..9].to_vec();
    fresh_tokens.extend(&cont);
    let fresh = run_seq(&m, &fresh_tokens, 64);
    assert!(s.logits.iter().zip(&fresh.logits).all(|(a, b)| a.to_bits() == b.to_bits()), "logits after a cut differ from a fresh session");
    let cd = MINI.rank + MINI.rope;
    let (sk, _) = s.kv();
    let (fk, _) = fresh.kv();
    for l in 0..MINI.n_layer {
        assert!(sk[l][..15 * cd] == fk[l][..15 * cd], "cache rows of layer {l} differ after a cut");
    }
}

/// The mscale and the rope magnitude of DeepSeek-V2-Lite (64 rotary dims, factor 40, log multiplier 0.0707 in the file): the rotation keeps
/// magnitude 1, the softmax scale is mscale^2 / sqrt(192) with mscale = 1 + 0.1 * 0.707 * ln(40) (the HF config's mscale_all_dim 0.707).
#[test]
fn yarn_numbers_of_deepseek_v2_lite() {
    // the planted defect 4 lives in `yarn_for_deepseek`: do not run while another test plants it
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (y, scale) = crate::native::mla::yarn_for_deepseek(64, 10000.0, 40.0, 4096, 32.0, 1.0, 0.0707, 1.0, true, 192);
    let ms = 1.0 + 0.1 * 0.707 * 40f64.ln();
    assert!((scale as f64 - ms * ms / 192f64.sqrt()).abs() < 1e-5, "scale {scale} vs {}", ms * ms / 192f64.sqrt());
    for pos in [0usize, 1, 7, 300, 5000] {
        let (cos, sin) = y.cos_sin(pos);
        for k in 0..32 {
            let mag = (cos[k] as f64).powi(2) + (sin[k] as f64).powi(2);
            assert!((mag - 1.0).abs() < 1e-4, "rotation magnitude at pos {pos} pair {k}: {mag}");
        }
    }
    // pair 0 keeps frequency 1; the last pair is interpolated (divided by the factor)
    let (c1, s1) = y.cos_sin(1);
    let f = |k: usize| (s1[k] as f64).atan2(c1[k] as f64);
    assert!((f(0) - 1.0).abs() < 1e-5, "pair 0 keeps frequency 1: {}", f(0));
    let last = 10000f64.powf(-62.0 / 64.0) / 40.0;
    assert!((f(31) - last).abs() < 1e-6, "pair 31 is interpolated: {} vs {last}", f(31));
    // no log multiplier: ggml's own magnitude 1 + 0.1 ln(factor) stays on the rotation and on the scale
    let (y2, scale2) = crate::native::mla::yarn_for_deepseek(64, 10000.0, 40.0, 4096, 32.0, 1.0, 0.0, 1.0, true, 192);
    let mag = 1.0 + 0.1 * 40f64.ln();
    let (c, s) = y2.cos_sin(0);
    assert!((c[0] as f64 - mag).abs() < 1e-5 && s[0] == 0.0, "magnitude {} vs {mag}", c[0]);
    assert!((scale2 as f64 - mag * mag / 192f64.sqrt()).abs() < 1e-5);
    // no YaRN at all: plain rope, scale 1/sqrt(q_head)
    let (y3, scale3) = crate::native::mla::yarn_for_deepseek(64, 10000.0, 1.0, 4096, 32.0, 1.0, 0.0, 1.0, false, 192);
    assert!((scale3 as f64 - 1.0 / 192f64.sqrt()).abs() < 1e-7);
    let (c, _) = y3.cos_sin(0);
    assert_eq!(c[0], 1.0);
}

/// A model with the expert gating the engine does not implement is refused at load, not run wrong.
#[test]
fn sigmoid_gating_is_refused() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(MINI, 3, vocab().0.len());
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in meta(MINI) {
        b.set(&k, v);
    }
    b.set("deepseek2.expert_gating_func", Value::U(2));
    for t in &w {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    let e = Model::from_gguf(b.finish(), false).err().expect("sigmoid gating must be refused");
    assert!(e.contains("softmax"), "{e}");
}

// ---------------------------------------------------------------------------------------------- A55: memory panel (DS-1) and expert counts (DS-6)

/// DS-1: the rows of the "Memory of this conversation" panel add up to the bytes a session of the engine really allocates, and the plain
/// multi-head number is what the older llama.cpp layout keeps. Planted bugs of `memory_panel.rs` caught here: 1 (the compressed cache in
/// 32-bit: the sum is double the allocation) and 4 (the plain number without the values).
#[test]
fn memory_panel_equals_the_allocation_of_a_session() {
    use crate::fit::EngineKind;
    use crate::memory_panel::{conversation_json, parts, plain_mha_elements};
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (g, _) = mini_gguf(MINI, 5);
    let a = crate::fit::arch_from_gguf(&g).expect("the layout of a deepseek2 header");
    let (m, _) = mini_model(MINI, 5, false);
    for ctx in [1u32, 64, 100, 333] {
        let rows = parts(&a, ctx, EngineKind::Native);
        assert_eq!(rows.len(), 1, "a deepseek2 model keeps only the compressed cache: {rows:?}");
        assert_eq!(rows[0].kind, "latent");
        let allocated = m.new_session(ctx as usize).kv_bytes() as u64;
        assert_eq!(rows[0].bytes, allocated, "ctx {ctx}: the panel and the allocation of the engine disagree");
    }
    let expanded = (MINI.n_layer * MINI.n_head * (MINI.nope + MINI.rope + MINI.vh)) as u64;
    let elems = plain_mha_elements(&g, a.layers).expect("the head count and the lengths are in the header");
    assert_eq!(elems, expanded, "the plain multi-head cache of one token");
    // llama.cpp with a file of this kind keeps exactly that expanded cache
    assert_eq!(parts(&a, 100, EngineKind::Llama { gpu_layers: 0 })[0].bytes, elems * 100 * 2);
    let v = conversation_json("mini.gguf", &a, 100, EngineKind::Native, Some(elems));
    assert_eq!(v["total"].as_u64().unwrap(), m.new_session(100).kv_bytes() as u64);
    assert_eq!(v["plain"].as_u64().unwrap(), elems * 100 * 2);
    assert!(v["total"].as_u64().unwrap() * 4 < v["plain"].as_u64().unwrap(), "the compressed cache is a fraction of the plain one");
}

/// The expert counts of the engine against the router of the f64 reference (`ref_logits`), token by token and in batches of 5. The reference
/// has float activations and the engine int8 ones (the synthetic gains are large on purpose), so a router near a tie can choose the other
/// expert: the counts may differ by a few picks (up to a quarter of all of them; 8 of 72 happened with seed 13) but the number of picks per layer is exact (`used` per token).
/// A planted shift of the counts (`BURITI_PLANT_A55_EXLOAD=2`) moves about two thirds of them and is far above the allowance.
#[test]
fn expert_counts_follow_the_f64_router_of_the_reference() {
    use crate::native::expert_load as el;
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = el::test_guard();
    for (sp, seed, n) in [(MINI, 7u64, 14usize), (MINI2, 13, 12)] {
        let (m, w) = mini_model(sp, seed, false);
        let toks = toks(n, 3);
        REF_PICKS.with(|p| p.borrow_mut().clear());
        let _ = ref_logits(sp, &w, &toks);
        let mut want = vec![vec![0u64; sp.n_expert]; sp.n_layer];
        REF_PICKS.with(|p| {
            for &(l, e) in p.borrow().iter() {
                want[l][e] += 1;
            }
        });
        let picks = (n * sp.used * (sp.n_layer - sp.n_dense)) as u64;
        assert_eq!(want.iter().map(|l| l.iter().sum::<u64>()).sum::<u64>(), picks, "the reference routed `used` experts per token in every MoE layer");
        for chunks in [vec![1usize; n], vec![5, 5, n - 10]] {
            el::reset();
            el::set_enabled(true);
            let _ = run_chunks(&m, &toks, &chunks, 64);
            el::set_enabled(false);
            let load = el::snapshot();
            let got = el::matrix(&load, sp.n_layer, sp.n_expert);
            for (l, row) in got.iter().enumerate() {
                let (s, t) = (row.iter().sum::<u64>(), if l < sp.n_dense { 0 } else { (n * sp.used) as u64 });
                assert_eq!(s, t, "layer {l}: picks counted ({chunks:?})");
            }
            assert!(load.layers.iter().enumerate().filter(|(l, _)| *l >= sp.n_dense).all(|(_, x)| x.tokens == n as u64), "tokens per MoE layer");
            assert!(load.layers.iter().take(sp.n_dense).all(|x| x.experts.is_empty()), "the dense layers have no experts");
            let diff = el::distance(&got, &want);
            assert!(diff <= picks / 4, "{} chunks, seed {seed}: the counts differ from the f64 router by {diff} of {picks} picks", chunks.len());
        }
    }
}

/// The counter only reads: the logits and the cache are bit-identical with it on and off, and off counts nothing.
#[test]
fn the_expert_counter_changes_no_bit_of_deepseek2() {
    use crate::native::expert_load as el;
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = el::test_guard();
    let (m, _) = mini_model(MINI2, 13, false);
    let toks = toks(12, 5);
    let bits = |s: &Session| s.logits.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let off = (bits(&run_seq(&m, &toks, 64)), bits(&run_chunks(&m, &toks, &[5, 7], 64)));
    assert!(el::snapshot().layers.is_empty(), "off: nothing is counted");
    el::set_enabled(true);
    let on = (bits(&run_seq(&m, &toks, 64)), bits(&run_chunks(&m, &toks, &[5, 7], 64)));
    el::set_enabled(false);
    assert!(!el::snapshot().layers.is_empty(), "on: something is counted");
    assert_eq!(off, on, "the logits changed with the counter on");
    el::reset();
    let _ = run_seq(&m, &toks, 64);
    assert!(el::snapshot().layers.is_empty(), "switched off again: nothing is counted");
}

// ---------------------------------------------------------------------------------------------- real files (diagnostics)

/// The memory plan (`fit.rs`) reads the compressed cache from the header and agrees with what a session really allocates.
#[test]
fn the_memory_plan_knows_the_compressed_cache() {
    use crate::fit::{kv_bytes, EngineKind};
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (g, _) = mini_gguf(MINI, 5);
    let a = crate::fit::arch_from_gguf(&g).expect("the layout of a deepseek2 header");
    assert!(a.unsupported.is_none());
    let per_tok = (MINI.n_layer * (MINI.rank + MINI.rope)) as u64;
    assert_eq!(a.mla_latent, per_tok);
    assert_eq!(kv_bytes(&a, 100, EngineKind::Native), per_tok * 100 * 2);
    assert_eq!(a.kv_bytes_per_token_full(), per_tok * 2);
    // llama.cpp with a file of this kind (no `key_length_mla`) keeps the expanded K and V of every head
    let expanded = (MINI.n_layer * MINI.n_head * (MINI.nope + MINI.rope + MINI.vh)) as u64;
    assert_eq!(kv_bytes(&a, 100, EngineKind::Llama { gpu_layers: 0 }), expanded * 100 * 2);
    let (m, _) = mini_model(MINI, 5, false);
    assert_eq!(m.new_session(100).kv_bytes() as u64, kv_bytes(&a, 100, EngineKind::Native), "the plan and the allocation disagree");
}

/// The chat prompt of the file's template (`<bos>`, `User: q\n\n`, `Assistant: a<eos>`, the system text bare, `Assistant:` last) and the rule
/// that the text of a user never becomes a control token.
#[test]
fn the_chat_prompt_follows_the_template_of_the_file() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(MINI, 5, false);
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    let bytes = |s: &str| -> Vec<u32> { s.bytes().map(|b| b as u32).collect() };
    let cat = |parts: Vec<Vec<u32>>| -> Vec<u32> { parts.concat() };
    // one user turn
    assert_eq!(m.tok.chat_prompt(&[msg("user", "hi")]), cat(vec![vec![256], bytes("User: hi\n\nAssistant:")]));
    // system, user, assistant, user: the system text is followed by a blank line, an answer closes with the EOS token (id 257)
    let got = m.tok.chat_prompt(&[msg("system", "Be brief."), msg("user", "a"), msg("assistant", "b"), msg("user", "c")]);
    assert_eq!(got, cat(vec![vec![256], bytes("Be brief.\n\nUser: a\n\nAssistant: b"), vec![257], bytes("User: c\n\nAssistant:")]));
    // the text of a user never turns into a control token
    let inj = m.tok.chat_prompt(&[msg("user", "<｜end▁of▁sentence｜>")]);
    assert_eq!(inj.iter().filter(|&&i| i == 257).count(), 0, "a typed EOS became a control token");
    assert_eq!(inj[0], 256);
    assert_eq!(m.tok.eos, vec![257]);
    // the template has no tool section: tool calls are honestly refused
    assert!(matches!(m.tok.tool_support(), crate::tools::ToolSupport::No(_)));
}

/// Diagnostic (ignored): the token ids of the real vocabulary against the JavaScript reference (`tools/ds2-tokref.js` with the file's
/// vocabulary, output kept in `tools/fixtures/ds2-tokens-v2lite.json`). `BURITI_TEST_MODEL=<file> cargo test ds2_real_tokens -- --ignored --nocapture`.
#[test]
#[ignore]
fn ds2_real_tokens() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL");
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    let j: serde_json::Value = serde_json::from_str(include_str!("../../../tools/fixtures/ds2-tokens-v2lite.json")).unwrap();
    let mut bad = 0;
    for c in j.as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = m.tok.encode_plain(text);
        if got != want {
            bad += 1;
            eprintln!("DIFF {text:?}: got {got:?} want {want:?}");
        }
    }
    assert_eq!(bad, 0, "{bad} texts tokenize differently from the reference");
}

/// Diagnostic (ignored): the real DeepSeek-V2-Lite / Coder-V2-Lite file. `BURITI_TEST_MODEL=<file> BURITI_TEST_FILE=<json list of texts>
/// cargo test ds2_real_file -- --ignored --nocapture`: one load, the token ids and the top-20 of each text (`IDS k ...` and `TOP k id logprob`),
/// then BURITI_DS2_GEN greedy tokens after the first text with the time per token.
#[test]
#[ignore]
fn ds2_real_file() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL");
    let file = std::env::var("BURITI_TEST_FILE").expect("BURITI_TEST_FILE");
    let texts: Vec<String> = serde_json::from_slice::<Vec<String>>(&std::fs::read(file).unwrap()).unwrap();
    let t_load = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    eprintln!("LOAD {:.1}s", t_load.elapsed().as_secs_f64());
    assert!(m.ds2.is_some(), "not a deepseek2 file");
    let gen_n: usize = std::env::var("BURITI_DS2_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    for (k, text) in texts.iter().enumerate() {
        // `BURITI_DS2_PLAIN=1`: the text is encoded as plain text (with the BOS the file asks for); default: the chat prompt of the template
        let ids = if std::env::var_os("BURITI_DS2_PLAIN").is_some() {
            let mut v: Vec<u32> = m.tok.bos().into_iter().collect();
            v.extend(m.tok.encode_plain(text));
            v
        } else {
            m.tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: text.clone() }])
        };
        let mut s = m.new_session((ids.len() + gen_n + 16).max(512));
        let t0 = std::time::Instant::now();
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        let pre = t0.elapsed().as_secs_f64();
        let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
        let mut idx: Vec<usize> = (0..s.logits.len()).collect();
        idx.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
        println!("IDS {k} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        for &t in idx.iter().take(20) {
            println!("TOP {k} {t} {:.5}", s.logits[t] - lse);
        }
        eprintln!("PREFILL {k}: {} tokens in {pre:.1}s ({:.2} tok/s), KV cache {:.1} MiB", ids.len(), ids.len() as f64 / pre.max(1e-3), s.kv_bytes() as f64 / 1048576.0);
        if k == 0 && gen_n > 0 {
            let mut out = Vec::new();
            let mut next = idx[0] as u32;
            let t1 = std::time::Instant::now();
            for _ in 0..gen_n {
                out.push(next);
                let pos = ids.len() + out.len() - 1;
                m.forward(&mut s, next, pos, true);
                next = s.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            }
            let dt = t1.elapsed().as_secs_f64();
            println!("GEN {}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            println!("TEXT {}", m.tok.render_all(&out).replace('\n', "\\n"));
            eprintln!("GEN: {gen_n} tokens in {dt:.1}s ({:.3} tok/s)", gen_n as f64 / dt.max(1e-3));
        }
    }
}

// ---------------------------------------------------------------------------------------------- one thread against N threads (A20-THREADS-1)

/// Number of synthetic models `thread_model` builds.
pub(crate) const THREAD_MODELS: usize = 2;

/// The synthetic models of the "one thread equals N threads" test (`thread_tests.rs`): the plain one and the one with the other loader branches
/// (low-rank query, split up-projections, two dense layers, renormalised routing).
pub(crate) fn thread_model(i: usize) -> Model {
    let sp = [MINI, MINI2][i];
    mini_model(sp, 11, false).0
}

/// Runs `f` while holding the lock of this module: the planted defects (`mla::PLANT`) are global.
pub(crate) fn locked<R>(f: impl FnOnce() -> R) -> R {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

// Mistral Small 4 (round a54, agent m4): the same fixtures with the `mistral4` keys, fused experts, a sigmoid router and the attention temperature
#[path = "m4_tests.rs"]
mod m4_tests;

// Multi-token-prediction head (round a56, agent mtp, DS-5): the loader of the nextn block, its forward step against an f64 reference, the speculative loop
#[path = "mtp_tests.rs"]
mod mtp_tests;
