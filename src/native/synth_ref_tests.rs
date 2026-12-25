//! A small f64 reference for the dense-graph fixtures of `tools/gguf-synth.js` (round a26, ROADMAP item 11): qwen3, phi3, olmoe, granite
//! and mistral3, and (round a27) the Q8_0 ones llama, qwen2, qwen3moe and gemma2. The weights are read back from the fixture (dequantised
//! F16 / F32 / Q8_0) and the graph is written here from the rules of each architecture, not from the engine: only K and V go through f16,
//! as the engine's cache does. For a Q8_0 matrix the activation is quantised first as the engine (and ggml) does it: blocks of 32 values,
//! scale `amax / 127`, ties to even; so the reference is not a float reference there, it is the int8 product written again.
//!
//! qwen35, deepseek2, lfm2, lfm3 and gpt-oss are referenced in `synth_ref2_tests.rs`. Not referenced anywhere: the gemma3 and gemma4 fixtures.
//! (Run without `BURITI_FLOAT_ACT`: with it the engine has no int8 activations and the Q8_0 comparisons are skipped.)
//!
//! Planted bugs (`BURITI_PLANT_A26_SYNTH=n`, test builds): each one breaks the reference, so the comparison must fail. 1 the residual
//! scale is forgotten (granite), 2 the RoPE pairing of the adjacent-pair models is NeoX (granite, mistral3), 3 the sliding window is
//! ignored (phi3), 4 the expert weights are renormalised (olmoe).
//! `BURITI_PLANT_A27_SYNTHQ=n`: 1 the Q/K/V biases are forgotten (qwen2), 2 the soft cap of the attention scores is skipped (gemma2),
//! 3 the expert weights are not renormalised (qwen3moe).

use std::collections::HashMap;

use super::super::{load_tensor, Model};
use super::{batched, bits, fixture, sequential, PROMPT};
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf};
use crate::native::quant::{dequant_row, f16_to_f32};

/// The rules of one architecture, written by hand (the values of `tools/gguf-arch-table.json`).
#[derive(Clone, Copy)]
struct Rules {
    /// RoPE on adjacent pairs (else pairs `i`, `i + head_dim / 2`)
    adjacent: bool,
    embed_scale: f64,
    /// factor of the attention scores (0 = `1 / sqrt(head_dim)`)
    att_scale: f64,
    residual: f64,
    logit_scale: f64,
    /// sliding window of every layer (0 = none)
    window: usize,
    /// experts used per token and whether their weights are renormalised
    used: usize,
    moe_norm: bool,
    qk_norm: bool,
    /// YaRN `(factor, original context)`
    yarn: Option<(f64, f64)>,
    /// attention temperature (mistral3): `(scale, floor)`
    temp: Option<(f64, usize)>,
    /// the Q/K/V biases of the file are added
    bias: bool,
    /// the sliding window covers only the even layers (gemma2), not all of them
    window_even: bool,
    /// GeGLU (gemma2) instead of SwiGLU
    gelu: bool,
    /// the post-attention and post-FFN norms are applied (gemma2)
    post: bool,
    /// soft cap of the attention scores and of the final logits (0 = none)
    cap: f64,
    final_cap: f64,
}

const PLAIN: Rules = Rules { adjacent: false, embed_scale: 1.0, att_scale: 0.0, residual: 1.0, logit_scale: 1.0, window: 0, used: 2, moe_norm: false, qk_norm: true, yarn: None, temp: None, bias: true, window_even: false, gelu: false, post: true, cap: 0.0, final_cap: 0.0 };

fn rules() -> [(&'static str, Rules); 9] {
    [
        ("llama", Rules { adjacent: true, ..PLAIN }),
        ("qwen2", PLAIN),
        ("qwen3moe", Rules { moe_norm: true, ..PLAIN }),
        ("gemma2", Rules { embed_scale: 32f64.sqrt(), window: 5, window_even: true, gelu: true, cap: 50.0, final_cap: 30.0, ..PLAIN }),
        ("qwen3", PLAIN),
        ("phi3", Rules { window: 5, ..PLAIN }),
        ("olmoe", PLAIN),
        ("granite", Rules { adjacent: true, embed_scale: 2.0, att_scale: 0.125, residual: 0.5, logit_scale: 4.0, ..PLAIN }),
        ("mistral3", Rules { adjacent: true, yarn: Some((4.0, 6.0)), temp: Some((0.5, 6)), ..PLAIN }),
    ]
}

/// The activation a Q8_0 matrix sees: blocks of 32, `d = amax / 127`, `round_ties_even(x * 127 / amax)` (f32, like the engine).
pub(super) fn q8_activation(x: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for block in x.chunks(32) {
        let amax = block.iter().fold(0f32, |m, &v| m.max((v as f32).abs()));
        let (d, id) = (amax / 127.0, if amax > 0.0 { 127.0 / amax } else { 0.0 });
        out.extend(block.iter().map(|&v| (v as f32 * id).round_ties_even().clamp(-127.0, 127.0) as f64 * d as f64));
    }
    out
}

/// True when the engine runs without int8 activations (diagnostic switch): the Q8_0 references do not apply.
pub(super) fn float_act() -> bool {
    std::env::var_os("BURITI_FLOAT_ACT").is_some()
}

/// Every tensor of a fixture as f32 with its number of columns and whether it is Q8_0.
pub(super) struct Weights(HashMap<String, (Vec<f32>, usize, bool)>);

impl Weights {
    pub(super) fn read(arch: &str) -> Weights {
        let g = Gguf::open(&fixture(arch)).unwrap_or_else(|e| panic!("{arch}: {e}"));
        let mut out = HashMap::new();
        for name in g.tensors.keys() {
            let t = load_tensor(&g, name).unwrap_or_else(|e| panic!("{arch}: {e}"));
            let mut data = vec![0f32; t.rows * t.cols];
            for r in 0..t.rows {
                dequant_row(t.dtype, t.row(&g.mmap, r), &mut data[r * t.cols..(r + 1) * t.cols]);
            }
            out.insert(name.clone(), (data, t.cols, t.dtype == Dtype::Q8_0));
        }
        Weights(out)
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    pub(super) fn get(&self, name: &str) -> &[f32] {
        &self.0.get(name).unwrap_or_else(|| panic!("missing {name}")).0
    }

    /// `rows` rows from row `from` of a matrix, times `x`.
    pub(super) fn mul(&self, name: &str, x: &[f64], from: usize, rows: usize) -> Vec<f64> {
        let (w, cols, q8) = self.0.get(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(*cols, x.len(), "{name}: columns");
        let quantised;
        let x = if *q8 {
            quantised = q8_activation(x);
            &quantised[..]
        } else {
            x
        };
        (from..from + rows).map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
    }

    pub(super) fn lin(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let (w, cols, _) = self.0.get(name).unwrap_or_else(|| panic!("missing {name}"));
        self.mul(name, x, 0, w.len() / cols)
    }
}

thread_local! {
    /// (layer, expert) of every router decision of the last `reference` call on this thread (A55 DS-6).
    static REF_PICKS: std::cell::RefCell<Vec<(usize, usize)>> = std::cell::RefCell::new(Vec::new());
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(a, w)| a / (ms + 1e-6).sqrt() * *w as f64).collect()
}

pub(super) fn round_f16(v: f64) -> f64 {
    f16_to_f32(f32_to_f16(v as f32)) as f64
}

pub(super) fn silu_mul(g: &[f64], u: &[f64]) -> Vec<f64> {
    g.iter().zip(u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect()
}

/// GeGLU with the tanh approximation of GELU.
fn gelu_mul(g: &[f64], u: &[f64]) -> Vec<f64> {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    g.iter().zip(u).map(|(&g, &u)| 0.5 * g * (1.0 + (c * (g + 0.044715 * g * g * g)).tanh()) * u).collect()
}

/// Logits of the last token of `tokens`.
fn reference(r: Rules, w: &Weights, tokens: &[u32], n_embd: usize, n_head: usize, n_kv: usize, hd: usize, n_layer: usize) -> Vec<f64> {
    let (q_dim, kv_dim, group) = (n_head * hd, n_kv * hd, n_head / n_kv);
    let theta = 10000f64;
    let mut freqs: Vec<f64> = (0..hd / 2).map(|k| theta.powf(-(2.0 * k as f64) / hd as f64)).collect();
    let mut mscale = 1.0;
    if let Some((factor, orig)) = r.yarn {
        // ggml `rope_yarn_corr_dims` with beta_fast 32 and beta_slow 1, floored and ceiled
        let corr = |beta: f64| hd as f64 * (orig / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
        let (lo, hi) = (corr(32.0).floor().max(0.0), corr(1.0).ceil().min(hd as f64 - 1.0));
        for (k, f) in freqs.iter_mut().enumerate() {
            let mix = 1.0 - ((k as f64 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
            *f *= (1.0 - mix) / factor + mix;
        }
        mscale = 1.0 + 0.1 * factor.ln();
    }
    let att_scale = if r.att_scale > 0.0 { r.att_scale } else { 1.0 / (hd as f64).sqrt() };
    let embd = w.get("token_embd.weight");
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs = ks.clone();
    let mut x = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        x = embd[tk as usize * n_embd..(tk as usize + 1) * n_embd].iter().map(|&v| v as f64 * r.embed_scale).collect::<Vec<f64>>();
        for li in 0..n_layer {
            let p = |s: &str| format!("blk.{li}.{s}");
            let xn = rms(&x, w.get(&p("attn_norm.weight")));
            let (mut q, mut k, mut v) = if w.has(&p("attn_qkv.weight")) {
                let a = w.lin(&p("attn_qkv.weight"), &xn);
                (a[..q_dim].to_vec(), a[q_dim..q_dim + kv_dim].to_vec(), a[q_dim + kv_dim..].to_vec())
            } else {
                (w.lin(&p("attn_q.weight"), &xn), w.lin(&p("attn_k.weight"), &xn), w.lin(&p("attn_v.weight"), &xn))
            };
            for (vec, name) in [(&mut q, "attn_q.bias"), (&mut k, "attn_k.bias"), (&mut v, "attn_v.bias")] {
                if r.bias && w.has(&p(name)) {
                    vec.iter_mut().zip(w.get(&p(name))).for_each(|(a, b)| *a += *b as f64);
                }
            }
            // the norms of Q and K cover one head (Qwen3) or the whole vector (OLMoE)
            for (vec, name) in [(&mut q, "attn_q_norm.weight"), (&mut k, "attn_k_norm.weight")] {
                if r.qk_norm && w.has(&p(name)) {
                    let nw = w.get(&p(name));
                    for part in vec.chunks_mut(nw.len()) {
                        let out = rms(part, nw);
                        part.copy_from_slice(&out);
                    }
                }
            }
            for (vec, heads) in [(&mut q, n_head), (&mut k, n_kv)] {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let (sn, cs) = (pos as f64 * freqs[i]).sin_cos();
                        let (sn, cs) = (sn * mscale, cs * mscale);
                        let (ia, ib) = if r.adjacent { (h * hd + 2 * i, h * hd + 2 * i + 1) } else { (h * hd + i, h * hd + i + hd / 2) };
                        let (a, b) = (vec[ia], vec[ib]);
                        vec[ia] = a * cs - b * sn;
                        vec[ib] = a * sn + b * cs;
                    }
                }
            }
            if let Some((scale, floor)) = r.temp {
                let f = ((pos / floor) as f64 + 1.0).ln() * scale + 1.0;
                q.iter_mut().for_each(|a| *a *= f);
            }
            ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
            vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
            let slides = r.window > 0 && (!r.window_even || li % 2 == 0);
            let t0 = if slides { (pos + 1).saturating_sub(r.window) } else { 0 };
            let mut att = vec![0f64; q_dim];
            for h in 0..n_head {
                let g = h / group;
                let mut sc: Vec<f64> = (t0..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() * att_scale).collect();
                if r.cap > 0.0 {
                    sc.iter_mut().for_each(|s| *s = r.cap * (*s / r.cap).tanh());
                }
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd {
                    att[h * hd + d] = (t0..=pos).map(|t| e[t - t0] / z * vs[li][t][g * hd + d]).sum();
                }
            }
            let mut o = w.lin(&p("attn_output.weight"), &att);
            if r.post && w.has(&p("post_attention_norm.weight")) {
                o = rms(&o, w.get(&p("post_attention_norm.weight")));
            }
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += r.residual * b);

            let xn = rms(&x, w.get(&p("ffn_norm.weight")));
            let mut ff = if w.has(&p("ffn_gate_inp.weight")) {
                // softmax over every expert, the `used` largest (ties: the lower index), summed in index order
                let lg = w.lin(&p("ffn_gate_inp.weight"), &xn);
                let mx = lg.iter().cloned().fold(f64::MIN, f64::max);
                let mut pr: Vec<(usize, f64)> = lg.iter().map(|v| (v - mx).exp()).enumerate().collect();
                let z: f64 = pr.iter().map(|e| e.1).sum();
                pr.iter_mut().for_each(|e| e.1 /= z);
                let n_expert = pr.len();
                pr.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                pr.truncate(r.used);
                if r.moe_norm {
                    let s: f64 = pr.iter().map(|e| e.1).sum();
                    pr.iter_mut().for_each(|e| e.1 /= s);
                }
                pr.sort_by_key(|e| e.0);
                REF_PICKS.with(|p| p.borrow_mut().extend(pr.iter().map(|e| (li, e.0)))); // A55 DS-6: the router decisions, for the expert-count test
                let gates =w.get(&p("ffn_gate_exps.weight")).len() / n_embd;
                let ef = gates / n_expert;
                let mut sum = vec![0f64; n_embd];
                for (e, weight) in pr {
                    let gate = w.mul(&p("ffn_gate_exps.weight"), &xn, e * ef, ef);
                    let up = w.mul(&p("ffn_up_exps.weight"), &xn, e * ef, ef);
                    let down = w.mul(&p("ffn_down_exps.weight"), &silu_mul(&gate, &up), e * n_embd, n_embd);
                    sum.iter_mut().zip(&down).for_each(|(a, b)| *a += weight * b);
                }
                sum
            } else if w.has(&p("ffn_gate.weight")) {
                let gate = w.lin(&p("ffn_gate.weight"), &xn);
                let up = w.lin(&p("ffn_up.weight"), &xn);
                let act = if r.gelu { gelu_mul(&gate, &up) } else { silu_mul(&gate, &up) };
                w.lin(&p("ffn_down.weight"), &act)
            } else {
                // Phi-3: `ffn_up` holds [gate | up]
                let gu = w.lin(&p("ffn_up.weight"), &xn);
                let half = gu.len() / 2;
                w.lin(&p("ffn_down.weight"), &silu_mul(&gu[..half], &gu[half..]))
            };
            if r.post && w.has(&p("post_ffw_norm.weight")) {
                ff = rms(&ff, w.get(&p("post_ffw_norm.weight")));
            }
            x.iter_mut().zip(&ff).for_each(|(a, b)| *a += r.residual * b);
        }
    }
    let xn = rms(&x, w.get("output_norm.weight"));
    let out = if w.has("output.weight") { "output.weight" } else { "token_embd.weight" };
    let logits = w.lin(out, &xn).into_iter().map(|v| v / r.logit_scale);
    if r.final_cap > 0.0 {
        logits.map(|v| r.final_cap * (v / r.final_cap).tanh()).collect()
    } else {
        logits.collect()
    }
}

/// The largest difference of the engine (token by token, and in one batch) from the reference, and the tolerance.
fn compare(arch: &str, r: Rules) -> (f64, f64) {
    let m = Model::load_with(&fixture(arch), false).unwrap_or_else(|e| panic!("{arch}: {e}"));
    let w = Weights::read(arch);
    let c = &m.cfg;
    let mut want = reference(r, &w, &PROMPT, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_layer);
    want.truncate(c.n_vocab);
    let scale = want.iter().fold(0f64, |s, v| s.max(v.abs()));
    let diff = |l: &[f32]| {
        assert_eq!(l.len(), want.len(), "{arch}: logits length");
        l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
    };
    let d = diff(&sequential(&m, &PROMPT)).max(diff(&batched(&m, &PROMPT)));
    (d, 3e-3 * scale.max(1.0))
}

fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A26_SYNTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn plant_q() -> u32 {
    std::env::var("BURITI_PLANT_A27_SYNTHQ").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// The fixtures whose matrices are Q8_0.
const Q8_ARCHS: [&str; 4] = ["llama", "qwen2", "qwen3moe", "gemma2"];

#[test]
fn the_dense_fixtures_match_the_f64_reference() {
    for (arch, mut r) in rules() {
        match plant() {
            1 => r.residual = 1.0,
            2 => r.adjacent = false,
            3 => r.window = 0,
            4 => r.moe_norm = true,
            _ => {}
        }
        match (plant_q(), arch) {
            (1, "qwen2") => r.bias = false,
            (2, "gemma2") => r.cap = 0.0,
            (3, "qwen3moe") => r.moe_norm = false,
            _ => {}
        }
        if float_act() && Q8_ARCHS.contains(&arch) {
            continue;
        }
        let (d, tol) = compare(arch, r);
        eprintln!("synthetic {arch}: diff from the f64 reference {d:.2e} (tol {tol:.1e})");
        assert!(d < tol, "{arch}: the engine is far from the reference: {d} (tol {tol})");
    }
}

/// Each rule of the reference has to matter: a reference without it must be far from the engine (at least 3 times the tolerance).
#[test]
fn a_wrong_rule_in_the_reference_is_visible() {
    let all = rules();
    let get = |a: &str| all.iter().find(|x| x.0 == a).unwrap().1;
    let (qwen3, phi3, olmoe, granite, mistral3) = (get("qwen3"), get("phi3"), get("olmoe"), get("granite"), get("mistral3"));
    let (llama, qwen2, qwen3moe, gemma2) = (get("llama"), get("qwen2"), get("qwen3moe"), get("gemma2"));
    let wrong_q8: [(&str, &str, Rules); 8] = [
        ("llama", "NeoX RoPE pairs", Rules { adjacent: false, ..llama }),
        ("qwen2", "no Q/K/V bias", Rules { bias: false, ..qwen2 }),
        ("qwen3moe", "experts not renormalised", Rules { moe_norm: false, ..qwen3moe }),
        ("qwen3moe", "no Q/K norm", Rules { qk_norm: false, ..qwen3moe }),
        ("gemma2", "no post norms", Rules { post: false, ..gemma2 }),
        ("gemma2", "SwiGLU instead of GeGLU", Rules { gelu: false, ..gemma2 }),
        ("gemma2", "no embedding scale", Rules { embed_scale: 1.0, ..gemma2 }),
        ("gemma2", "no final soft cap", Rules { final_cap: 0.0, ..gemma2 }),
    ];
    if !float_act() {
        for (arch, what, r) in wrong_q8 {
            let (d, tol) = compare(arch, r);
            assert!(d > 3.0 * tol, "{arch}: the reference with '{what}' is not told apart (diff {d}, tol {tol})");
        }
    }
    let wrong: [(&str, &str, Rules); 12] = [
        ("qwen3", "no Q/K norm", Rules { qk_norm: false, ..qwen3 }),
        ("phi3", "no sliding window", Rules { window: 0, ..phi3 }),
        ("phi3", "adjacent RoPE pairs", Rules { adjacent: true, ..phi3 }),
        ("olmoe", "renormalised experts", Rules { moe_norm: true, ..olmoe }),
        ("olmoe", "no Q/K norm", Rules { qk_norm: false, ..olmoe }),
        ("granite", "no residual scale", Rules { residual: 1.0, ..granite }),
        ("granite", "no logit scale", Rules { logit_scale: 1.0, ..granite }),
        ("granite", "default attention scale", Rules { att_scale: 0.0, ..granite }),
        ("granite", "no embedding scale", Rules { embed_scale: 1.0, ..granite }),
        ("mistral3", "NeoX RoPE pairs", Rules { adjacent: false, ..mistral3 }),
        ("mistral3", "no attention temperature", Rules { temp: None, ..mistral3 }),
        ("mistral3", "no YaRN", Rules { yarn: None, ..mistral3 }),
    ];
    for (arch, what, r) in wrong {
        let (d, tol) = compare(arch, r);
        assert!(d > 3.0 * tol, "{arch}: the reference with '{what}' is not told apart (diff {d}, tol {tol})");
    }
}

// ---------------------------------------------------------------------------------------------- A55 DS-6: the expert-load counter
//
// The counter (`native/expert_load.rs`) must (1) equal the router decisions of the f64 reference on the MoE fixtures, token by token
// (`record_token`) and in one batch (`record_batch`), (2) never change a result (the logits are bit-identical with the counter on and
// off), (3) count nothing when it is off. Planted bugs (`BURITI_PLANT_A55_EXLOAD=n`): 1 only the first pick of a token is counted
// (caught by the counts of the token-by-token run), 2 the batch counts every expert on its neighbour (counts of the batch run),
// 3 the counter changes a token's result (bit comparison), 4 the switch does not switch off (the "off counts nothing" check).

/// The reference's router decisions over `PROMPT` as a `n_layer x n_expert` matrix.
fn reference_counts(arch: &str, m: &Model, last_token_only: bool) -> Vec<Vec<u64>> {
    let r = rules().into_iter().find(|x| x.0 == arch).unwrap().1;
    let w = Weights::read(arch);
    let c = &m.cfg;
    REF_PICKS.with(|p| p.borrow_mut().clear());
    let _ = reference(r, &w, &PROMPT, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_layer);
    let mut out = vec![vec![0u64; c.n_expert]; c.n_layer];
    REF_PICKS.with(|p| {
        let p = p.borrow();
        // The prefill in one batch computes the LAST layer only for the last token (the other rows are never read), so the engine routes, and the
        // counter counts, just that token there: its `n_expert_used` picks are the last ones the reference made in that layer.
        let skip_from = if last_token_only { p.iter().filter(|x| x.0 == c.n_layer - 1).count().saturating_sub(c.n_expert_used) } else { 0 };
        let mut seen_last = 0usize;
        for &(l, e) in p.iter() {
            if last_token_only && l == c.n_layer - 1 {
                seen_last += 1;
                if seen_last <= skip_from {
                    continue;
                }
            }
            out[l][e] += 1;
        }
    });
    out
}

fn counted(m: &Model, batch: bool) -> (Vec<Vec<u64>>, crate::native::expert_load::Load) {
    use crate::native::expert_load as el;
    el::reset();
    el::set_enabled(true);
    let _ = if batch { batched(m, &PROMPT) } else { sequential(m, &PROMPT) };
    el::set_enabled(false);
    let load = el::snapshot();
    (el::matrix(&load, m.cfg.n_layer, m.cfg.n_expert), load)
}

#[test]
fn the_expert_counts_equal_the_router_of_the_f64_reference() {
    if float_act() {
        return; // the Q8_0 reference does not apply without int8 activations
    }
    let _g = crate::native::expert_load::test_guard();
    for arch in ["qwen3moe", "olmoe"] {
        let m = Model::load_with(&fixture(arch), false).unwrap();
        let want = reference_counts(arch, &m, false);
        let want_batch = reference_counts(arch, &m, true);
        let used: u64 = want.iter().map(|l| l.iter().sum::<u64>()).sum();
        assert!(used > 0, "{arch}: the reference routed nothing (no MoE layer?)");
        for batch in [false, true] {
            let (got, load) = counted(&m, batch);
            assert_eq!(got, if batch { &want_batch } else { &want }.clone(), "{arch} (batch = {batch}): the counts differ from the f64 router decisions");
            for (i, l) in load.layers.iter().enumerate().filter(|(_, l)| !l.experts.is_empty()) {
                let expect = if batch && i == m.cfg.n_layer - 1 { 1 } else { PROMPT.len() as u64 };
                assert_eq!(l.tokens, expect, "{arch} layer {i}: tokens that went through the router");
            }
        }
    }
}

#[test]
fn the_counter_changes_no_bit_and_off_counts_nothing() {
    use crate::native::expert_load as el;
    let _g = el::test_guard();
    for arch in ["qwen3moe", "olmoe"] {
        let m = Model::load_with(&fixture(arch), false).unwrap();
        // counter off: the plain run
        let (off_seq, off_bat) = (sequential(&m, &PROMPT), batched(&m, &PROMPT));
        assert!(el::snapshot().layers.is_empty(), "{arch}: the counter was off and something was counted");
        el::reset();
        el::set_enabled(true);
        let (on_seq, on_bat) = (sequential(&m, &PROMPT), batched(&m, &PROMPT));
        el::set_enabled(false);
        assert!(!el::snapshot().layers.is_empty(), "{arch}: the counter was on and nothing was counted");
        assert_eq!(bits(&off_seq), bits(&on_seq), "{arch}: the logits of the token-by-token run changed with the counter on");
        assert_eq!(bits(&off_bat), bits(&on_bat), "{arch}: the logits of the batch run changed with the counter on");
        // off again: nothing more is counted
        el::reset();
        let _ = (sequential(&m, &PROMPT), batched(&m, &PROMPT));
        assert!(el::snapshot().layers.is_empty(), "{arch}: switched off, and the engine still counted");
    }
}
