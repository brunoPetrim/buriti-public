//! Test kit of round a71: a small mixture-of-experts model held in memory for the architectures `mellum` and `minicpm5_moe`, and one naive f64
//! reference of both, written from the llama.cpp sources at b13683 (MIT) and not from the engine:
//! - `src/models/mellum.cpp` and `src/models/minicpm5-moe.cpp`: the order of the operations, the Q/K norm (Mellum only), the sigmoid gate of the
//!   attention output (MiniCPM5 only), dense first layers, the shared expert added unscaled;
//! - `src/llama-graph.cpp` `build_moe_ffn`: softmax or sigmoid probabilities, the bias takes part in the choice only, weights divided by the sum of the
//!   chosen ones and then multiplied by `expert_weights_scale`;
//! - `ggml/src/ggml-cpu/ops.cpp` `ggml_rope_cache_init`, `ggml_rope_yarn_corr_dims`, `rope_yarn_ramp`: the frequencies and the magnitude of YaRN;
//! - `src/llama-hparams.cpp` `is_masked_swa` (standard window): position p0 is hidden from p1 when `p1 - p0 >= n_swa`.
//!
//! The weights of the comparison are F32, so the only differences allowed are f32 arithmetic (the f16 rounding of the KV cache is in the reference).

use std::collections::HashMap;

use super::{Model, Session};
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::f16_to_f32;
use crate::quantize::kernels::{quantize_row, row_size};

const EPS: f64 = 1e-6;

pub(crate) struct Spec {
    pub arch: &'static str,
    pub pre: &'static str,
    pub template: &'static str,
    /// text and type of the tokens after the 256 bytes; the first is the BOS, `eos` the index of the EOS
    pub specials: &'static [(&'static str, u64)],
    pub eos: usize,
    pub n_layer: usize,
    pub embd: usize,
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub ff_dense: usize,
    pub ff_exp: usize,
    /// shared experts (0 = the architecture has none)
    pub shared: usize,
    pub n_expert: usize,
    pub used: usize,
    pub dense_lead: usize,
    /// sliding layers and their window
    pub sliding: &'static [bool],
    pub window: usize,
    pub base: f64,
    pub base_swa: f64,
    /// YaRN of the full layers: factor, original context
    pub yarn: Option<(f64, usize)>,
    pub qk_norm: bool,
    pub gate: bool,
    pub sigmoid_router: bool,
    pub scale: f64,
}

/// Name -> values and GGUF dims (columns first).
pub(crate) type Weights = HashMap<String, (Vec<f32>, Vec<usize>)>;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn byte_tokens() -> Vec<String> {
    let mut n = 0u32;
    (0..=255u32)
        .map(|b| {
            if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                char::from_u32(b).unwrap().to_string()
            } else {
                n += 1;
                char::from_u32(255 + n).unwrap().to_string()
            }
        })
        .collect()
}

pub(crate) fn weights(sp: &Spec, seed: u64) -> Weights {
    let mut rng = Rng(seed);
    let mut w: Weights = HashMap::new();
    let nv = 256 + sp.specials.len() + 1;
    let (e, qd, kd) = (sp.embd, sp.heads * sp.hd, sp.kv * sp.hd);
    let mut put = |name: String, dims: Vec<usize>, scale: f32, offset: f32| {
        let n = dims.iter().product::<usize>();
        w.insert(name, ((0..n).map(|_| offset + scale * rng.next()).collect(), dims));
    };
    // rows of random values with a spread that keeps every product near 1
    let s = |cols: usize| 1.7 / (cols as f32).sqrt();
    put("token_embd.weight".into(), vec![e, nv], 1.0, 0.0);
    put("output.weight".into(), vec![e, nv], 3.0 * s(e), 0.0);
    put("output_norm.weight".into(), vec![e], 0.2, 1.0);
    for i in 0..sp.n_layer {
        let p = |t: &str| format!("blk.{i}.{t}.weight");
        put(p("attn_norm"), vec![e], 0.2, 1.0);
        put(p("ffn_norm"), vec![e], 0.2, 1.0);
        put(p("attn_q"), vec![e, qd], s(e), 0.0);
        put(p("attn_k"), vec![e, kd], s(e), 0.0);
        put(p("attn_v"), vec![e, kd], s(e), 0.0);
        put(p("attn_output"), vec![qd, e], s(qd), 0.0);
        if sp.qk_norm {
            put(p("attn_q_norm"), vec![sp.hd], 0.4, 1.0);
            put(p("attn_k_norm"), vec![sp.hd], 0.4, 1.0);
        }
        if sp.gate {
            put(p("attn_gate"), vec![e, qd], 2.5 * s(e), 0.0);
        }
        if i < sp.dense_lead {
            put(p("ffn_gate"), vec![e, sp.ff_dense], s(e), 0.0);
            put(p("ffn_up"), vec![e, sp.ff_dense], s(e), 0.0);
            put(p("ffn_down"), vec![sp.ff_dense, e], s(sp.ff_dense), 0.0);
            continue;
        }
        put(p("ffn_gate_inp"), vec![e, sp.n_expert], 2.0 * s(e), 0.0);
        if sp.sigmoid_router {
            put(format!("blk.{i}.exp_probs_b.bias"), vec![sp.n_expert], 0.35, 0.0);
        }
        put(p("ffn_gate_exps"), vec![e, sp.ff_exp, sp.n_expert], s(e), 0.0);
        put(p("ffn_up_exps"), vec![e, sp.ff_exp, sp.n_expert], s(e), 0.0);
        put(p("ffn_down_exps"), vec![sp.ff_exp, e, sp.n_expert], s(sp.ff_exp), 0.0);
        if sp.shared > 0 {
            let ns = sp.ff_exp * sp.shared;
            put(p("ffn_gate_shexp"), vec![e, ns], s(e), 0.0);
            put(p("ffn_up_shexp"), vec![e, ns], s(e), 0.0);
            put(p("ffn_down_shexp"), vec![ns, e], s(ns), 0.0);
        }
    }
    w
}

/// The file. `quant`: Q4_0 and Q8_0 matrices instead of F32 (for the bit equality of the paths). `extra` replaces or adds `<arch>.` keys.
pub(crate) fn gguf(sp: &Spec, w: &Weights, quant: bool, extra: &[(&str, Value)]) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    let u = |x: usize| Value::U(x as u64);
    let mut kv: Vec<(String, Value)> = vec![
        ("block_count".into(), u(sp.n_layer)),
        ("context_length".into(), u(4096)),
        ("embedding_length".into(), u(sp.embd)),
        ("feed_forward_length".into(), u(sp.ff_dense)),
        ("attention.head_count".into(), u(sp.heads)),
        ("attention.head_count_kv".into(), u(sp.kv)),
        ("attention.key_length".into(), u(sp.hd)),
        ("attention.value_length".into(), u(sp.hd)),
        ("attention.layer_norm_rms_epsilon".into(), Value::F(EPS)),
        ("rope.freq_base".into(), Value::F(sp.base)),
        ("rope.dimension_count".into(), u(sp.hd)),
        ("expert_count".into(), u(sp.n_expert)),
        ("expert_used_count".into(), u(sp.used)),
        ("expert_feed_forward_length".into(), u(sp.ff_exp)),
    ];
    if sp.window > 0 {
        kv.push(("rope.freq_base_swa".into(), Value::F(sp.base_swa)));
        kv.push(("attention.sliding_window".into(), u(sp.window)));
        kv.push(("attention.sliding_window_pattern".into(), Value::A(sp.sliding.iter().map(|x| Value::B(*x)).collect())));
    }
    if let Some((f, orig)) = sp.yarn {
        kv.push(("rope.scaling.type".into(), s("yarn")));
        kv.push(("rope.scaling.factor".into(), Value::F(f)));
        kv.push(("rope.scaling.original_context_length".into(), u(orig)));
        kv.push(("rope.scaling.yarn_beta_fast".into(), Value::F(32.0)));
        kv.push(("rope.scaling.yarn_beta_slow".into(), Value::F(1.0)));
        // llama.cpp computes the magnitude itself: a wrong value here must change nothing
        kv.push(("rope.scaling.yarn_attn_factor".into(), Value::F(0.5)));
    }
    if sp.sigmoid_router {
        kv.push(("expert_gating_func".into(), u(2)));
        kv.push(("expert_weights_norm".into(), Value::B(true)));
        kv.push(("expert_weights_scale".into(), Value::F(sp.scale)));
        kv.push(("expert_shared_count".into(), u(sp.shared)));
        kv.push(("leading_dense_block_count".into(), u(sp.dense_lead)));
    }
    for (k, v) in extra {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    b.set("general.architecture", s(sp.arch));
    for (k, v) in kv {
        b.set(&format!("{}.{k}", sp.arch), v);
    }
    let mut tokens = byte_tokens();
    let mut types: Vec<Value> = (0..256).map(|_| Value::U(1)).collect();
    for (t, ty) in sp.specials {
        tokens.push(t.to_string());
        types.push(Value::U(*ty));
    }
    // the token of the only merge: it appears when two digits stay in one piece
    tokens.push("12".into());
    types.push(Value::U(1));
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s(sp.pre));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("1 2")]));
    b.set("tokenizer.ggml.bos_token_id", u(256));
    b.set("tokenizer.ggml.eos_token_id", u(256 + sp.eos));
    b.set("tokenizer.ggml.add_bos_token", Value::B(sp.arch == "minicpm5_moe"));
    b.set("tokenizer.chat_template", s(sp.template));
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    for name in names {
        let (v, dims) = &w[name];
        let dtype = if !quant || dims.len() == 1 || name.contains("ffn_gate_inp") {
            Dtype::F32
        } else if name.contains("_exps") && !name.contains("down") {
            Dtype::Q4_0
        } else {
            Dtype::Q8_0
        };
        let bytes: Vec<u8> = if dtype == Dtype::F32 {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        } else {
            let rs = row_size(dtype, dims[0]);
            let mut out = vec![0u8; v.len() / dims[0] * rs];
            v.chunks(dims[0]).zip(out.chunks_mut(rs)).for_each(|(r, o)| quantize_row(dtype, r, o));
            out
        };
        b.add_tensor(name, dims, dtype, &bytes).expect("tensor");
    }
    b.finish()
}

pub(crate) fn load(sp: &Spec, w: &Weights) -> Model {
    Model::from_gguf(gguf(sp, w, false, &[]), false).unwrap_or_else(|e| panic!("the synthetic {} model: {e}", sp.arch))
}

// ---------------------------------------------------------------------------------------------------------------- f64 reference

fn mul(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn rms(g: &[f32], x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(g).map(|(a, g)| a / (ms + EPS).sqrt() * *g as f64).collect()
}

fn swiglu(gate: &[f32], up: &[f32], down: &[f32], x: &[f64]) -> Vec<f64> {
    let act: Vec<f64> = mul(gate, x).iter().zip(mul(up, x)).map(|(&g, u)| g / (1.0 + (-g).exp()) * u).collect();
    mul(down, &act)
}

/// NeoX pairs of one head: component i turns with component i + n / 2.
fn rotate(h: &mut [f64], pos: usize, base: f64, yarn: Option<(f64, usize)>) {
    let n = h.len();
    for i in 0..n / 2 {
        let full = pos as f64 * base.powf(-(2.0 * i as f64) / n as f64);
        let (theta, mag) = match yarn {
            None => (full, 1.0),
            Some((factor, orig)) => {
                let corr = |beta: f64| n as f64 * (orig as f64 / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
                let (lo, hi) = (corr(32.0).floor().max(0.0), corr(1.0).ceil().min(n as f64 - 1.0));
                let mix = 1.0 - ((i as f64 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
                (full / factor * (1.0 - mix) + full * mix, 1.0 + 0.1 * factor.ln())
            }
        };
        let (sn, cs) = theta.sin_cos();
        let (a, b) = (h[i], h[i + n / 2]);
        h[i] = (a * cs - b * sn) * mag;
        h[i + n / 2] = (a * sn + b * cs) * mag;
    }
}

fn moe(sp: &Spec, w: &Weights, i: usize, x: &[f64]) -> Vec<f64> {
    let get = |t: &str| &w[&format!("blk.{i}.{t}.weight")].0[..];
    let scores = mul(get("ffn_gate_inp"), x);
    let probs: Vec<f64> = if sp.sigmoid_router {
        scores.iter().map(|s| 1.0 / (1.0 + (-s).exp())).collect()
    } else {
        let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        e.iter().map(|v| v / z).collect()
    };
    let bias = w.get(&format!("blk.{i}.exp_probs_b.bias")).map(|b| &b.0);
    let key = |e: usize| probs[e] + bias.map_or(0.0, |b| b[e] as f64);
    let mut order: Vec<usize> = (0..sp.n_expert).collect();
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
    order.truncate(sp.used);
    let sum: f64 = order.iter().map(|&e| probs[e]).sum();
    let mut out = vec![0f64; sp.embd];
    let n = sp.embd * sp.ff_exp;
    for &e in &order {
        let part = |t: &str| &get(t)[e * n..(e + 1) * n];
        let y = swiglu(part("ffn_gate_exps"), part("ffn_up_exps"), part("ffn_down_exps"), x);
        out.iter_mut().zip(y).for_each(|(o, v)| *o += probs[e] / sum * sp.scale * v);
    }
    if sp.shared > 0 {
        out.iter_mut().zip(swiglu(get("ffn_gate_shexp"), get("ffn_up_shexp"), get("ffn_down_shexp"), x)).for_each(|(o, v)| *o += v);
    }
    out
}

/// Logits after the last token.
pub(crate) fn reference(sp: &Spec, w: &Weights, tokens: &[u32]) -> Vec<f64> {
    let f16r = |v: &f64| f16_to_f32(f32_to_f16(*v as f32)) as f64;
    let group = sp.heads / sp.kv;
    let (e, hd) = (sp.embd, sp.hd);
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut vs = ks.clone();
    let mut x: Vec<f64> = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        x = w["token_embd.weight"].0[t as usize * e..(t as usize + 1) * e].iter().map(|&v| v as f64).collect();
        for li in 0..sp.n_layer {
            let get = |t: &str| &w[&format!("blk.{li}.{t}.weight")].0[..];
            let slide = sp.window > 0 && sp.sliding[li];
            let xn = rms(get("attn_norm"), &x);
            let (mut q, mut k, v) = (mul(get("attn_q"), &xn), mul(get("attn_k"), &xn), mul(get("attn_v"), &xn));
            for (vec, name) in [(&mut q, "attn_q_norm"), (&mut k, "attn_k_norm")] {
                for h in vec.chunks_mut(hd) {
                    if sp.qk_norm {
                        let y = rms(get(name), h);
                        h.copy_from_slice(&y);
                    }
                    rotate(h, pos, if slide { sp.base_swa } else { sp.base }, if slide { None } else { sp.yarn });
                }
            }
            ks[li].push(k.iter().map(f16r).collect());
            vs[li].push(v.iter().map(f16r).collect());
            let first = if slide { (pos + 1).saturating_sub(sp.window) } else { 0 };
            let mut att = vec![0f64; sp.heads * hd];
            for h in 0..sp.heads {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() / (hd as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for d in 0..hd {
                    att[h * hd + d] = (first..=pos).map(|t| ex[t - first] / z * vs[li][t][g * hd + d]).sum();
                }
            }
            if sp.gate {
                att.iter_mut().zip(mul(get("attn_gate"), &xn)).for_each(|(a, g)| *a *= 1.0 / (1.0 + (-g).exp()));
            }
            x.iter_mut().zip(mul(get("attn_output"), &att)).for_each(|(a, b)| *a += b);
            let xn = rms(get("ffn_norm"), &x);
            let y = if li < sp.dense_lead { swiglu(get("ffn_gate"), get("ffn_up"), get("ffn_down"), &xn) } else { moe(sp, w, li, &xn) };
            x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        }
    }
    mul(&w["output.weight"].0, &rms(&w["output_norm.weight"].0, &x))
}

// ---------------------------------------------------------------------------------------------------------------- runs and checks

pub(crate) fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

/// Feeds `tokens` in pieces of the given sizes (the last size repeats); a piece of one token goes through the one-token path.
pub(crate) fn run(m: &Model, tokens: &[u32], sizes: &[usize]) -> Session {
    let mut s = m.new_session(64);
    let (mut i, mut k) = (0, 0);
    while i < tokens.len() {
        let end = (i + sizes[k.min(sizes.len() - 1)]).min(tokens.len());
        if end - i == 1 {
            m.forward(&mut s, tokens[i], i, end == tokens.len());
        } else {
            m.forward_batch(&mut s, &tokens[i..end], i, end == tokens.len());
        }
        (i, k) = (end, k + 1);
    }
    s
}

pub(crate) fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "logits length");
    got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

/// The engine (one token at a time and in batches) against the reference, on two sets of weights and a text longer than the window.
pub(crate) fn check_reference(sp: &Spec) {
    for seed in [7u64, 11] {
        let w = weights(sp, seed);
        let m = load(sp, &w);
        let t = toks(26, seed as u32);
        let want = reference(sp, &w, &t);
        let tol = 3e-3 * want.iter().fold(1f64, |s, v| s.max(v.abs()));
        for sizes in [&[1usize][..], &[26], &[9, 5]] {
            let d = worst(&run(&m, &t, sizes).logits, &want);
            assert!(d < tol, "{} seed {seed}, pieces {sizes:?}: {d} from the reference (tolerance {tol})", sp.arch);
        }
    }
}

/// Every way to cut the prompt gives the same logits and the same KV bytes, bit for bit, with quantized weights, repacked or not.
pub(crate) fn check_batch_is_sequential(sp: &Spec) {
    let w = weights(sp, 21);
    for repack in [false, true] {
        let m = Model::from_gguf(gguf(sp, &w, true, &[]), repack).expect("the quantized synthetic model");
        let t = toks(19, 3);
        let one = run(&m, &t, &[1]);
        for sizes in [&[19usize][..], &[8, 11], &[5, 1, 7], &[1, 18], &[18, 1]] {
            let b = run(&m, &t, sizes);
            assert!(one.k == b.k && one.v == b.v, "{} pieces {sizes:?} repack {repack}: KV bytes differ", sp.arch);
            assert!(one.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "{} pieces {sizes:?} repack {repack}: logits differ", sp.arch);
        }
    }
}
