//! MLA, the MoE and the whole model: the backward against finite differences in f64, and the forward against two references that do
//! not share its code: a naive per-token f64 forward written from the formulas of the family, and the ENGINE itself (the tiny model
//! written as a `deepseek2` GGUF in memory and run by `Model::forward`). Planted defects 7 to 10, 13 to 16, 18, 19, 31 and 32 of
//! `BURITI_PLANT_A72_TT` fail here. The bound of the finite-difference checks is explained in `tests_blocks.rs`.

use super::blocks::IGNORE;
use super::mla::{mla_bwd, mla_fwd};
use super::model::{batch_grad, count_targets, Example, Init, TinyConfig, TinyModel};
use super::moe::{moe_bwd, moe_fwd, select};
use super::tests_blocks::{check, dotv, fd_grad_at, rand64};
use super::Rng;
use crate::native::gguf::{Dtype, GgufBuilder, Value};

/// A shape small enough for finite differences over every parameter: 2 layers (the first dense, the second MoE), hidden 8, 2 heads,
/// 3 experts of which 2 are used, 1 shared.
pub(super) fn grad_cfg(q_rank: usize, tied: bool, moe_norm: bool) -> TinyConfig {
    TinyConfig {
        n_vocab: 11,
        n_ctx: 8,
        n_layer: 2,
        n_dense: 1,
        n_embd: 8,
        n_head: 2,
        qk_nope: 2,
        qk_rope: 4,
        v_head: 3,
        kv_rank: 4,
        q_rank,
        n_ff: 6,
        n_expert: 3,
        n_expert_used: 2,
        n_shared: 1,
        n_ff_exp: 5,
        moe_norm,
        moe_scale: 1.5,
        tied,
        eps: 1e-6,
        rope_base: 10000.0,
    }
}

/// A shape the engine's loader accepts (multiples of 8 where it asks for them): 3 layers, hidden 32, a low-rank query or a plain one.
fn engine_cfg(q_rank: usize, tied: bool, moe_norm: bool, moe_scale: f32) -> TinyConfig {
    TinyConfig {
        n_vocab: 258,
        n_ctx: 32,
        n_layer: 3,
        n_dense: 1,
        n_embd: 32,
        n_head: 2,
        qk_nope: 8,
        qk_rope: 8,
        v_head: 8,
        kv_rank: 8,
        q_rank,
        n_ff: 48,
        n_expert: 4,
        n_expert_used: 2,
        n_shared: 2,
        n_ff_exp: 16,
        moe_norm,
        moe_scale,
        tied,
        eps: 1e-6,
        rope_base: 10000.0,
    }
}

/// Weights far from the careful start of a training run: norm weights around 1, everything else with a gain of 2, so that every
/// path carries a gradient that a missing term would visibly change.
fn rand_model(cfg: TinyConfig, seed: u64) -> TinyModel<f64> {
    let lay = super::model::Layout::new(&cfg);
    let mut rng = Rng::new(seed);
    let mut p = vec![0f64; lay.n_params];
    for s in &lay.slots {
        for x in p[s.span.r()].iter_mut() {
            let u = rng.f() as f64;
            *x = match s.init {
                Init::One => 1.0 + 0.2 * u,
                Init::Embed => u,
                Init::Uniform(_) => 2.0 / (s.span.cols as f64).sqrt() * u,
            };
        }
    }
    TinyModel::from_params(cfg, p).expect("a valid test configuration")
}

fn tensor<'a>(m: &'a TinyModel<f64>, name: &str) -> &'a [f64] {
    m.tensor(name).unwrap_or_else(|| panic!("the model has no tensor {name}"))
}

// ---------------------------------------------------------------------------------------------------------------------
// The naive reference: one token at a time, f64, written from the formulas of the family (the Hugging Face `modeling_deepseek.py`
// as the engine's own reference `ref_logits` of `src/native/deepseek2/ds2_tests.rs:311-427` reads them), with the plain RoPE
// `angle = position * base^(-2k / rope)`. It reads the tensors by NAME and keeps a cache of expanded keys and values.
// ---------------------------------------------------------------------------------------------------------------------

fn n_rms(eps: f64, x: &[f64], w: &[f64]) -> Vec<f64> {
    let ss = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
}

/// `w` is `rows x x.len()`, row-major.
fn n_mv(w: &[f64], x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len() % x.len(), 0);
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()).collect()
}

fn n_swiglu(wg: &[f64], wu: &[f64], wd: &[f64], x: &[f64]) -> Vec<f64> {
    let (g, u) = (n_mv(wg, x), n_mv(wu, x));
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
    n_mv(wd, &a)
}

/// The logits of every position, `[position][n_vocab]`.
fn naive_logits(m: &TinyModel<f64>, toks: &[u32]) -> Vec<f64> {
    let c = &m.cfg;
    let (e, nh, nope, rope, vh, rank) = (c.n_embd, c.n_head, c.qk_nope, c.qk_rope, c.v_head, c.kv_rank);
    let qh = nope + rope;
    let eps = c.eps as f64;
    let scale = 1.0 / (qh as f64).sqrt();
    let (mv, swiglu) = (n_mv, n_swiglu);
    // per layer and position: (k_pe, k_nope of every head, v of every head)
    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = vec![Vec::new(); c.n_layer];
    let mut all = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let at = tok as usize * e;
        let mut x: Vec<f64> = tensor(m, "token_embd.weight")[at..at + e].to_vec();
        let ang: Vec<f64> = (0..rope / 2).map(|k| pos as f64 * (c.rope_base as f64).powf(-(2.0 * k as f64) / rope as f64)).collect();
        let rot = |v: &mut [f64]| {
            for (k, a) in ang.iter().enumerate() {
                let (p0, p1) = (v[2 * k], v[2 * k + 1]);
                v[2 * k] = p0 * a.cos() - p1 * a.sin();
                v[2 * k + 1] = p0 * a.sin() + p1 * a.cos();
            }
        };
        for l in 0..c.n_layer {
            let name = |s: &str| format!("blk.{l}.{s}.weight");
            let a = n_rms(eps, &x, tensor(m, &name("attn_norm")));
            let q = if c.q_rank > 0 {
                let qa = n_rms(eps, &mv(tensor(m, &name("attn_q_a")), &a), tensor(m, &name("attn_q_a_norm")));
                mv(tensor(m, &name("attn_q_b")), &qa)
            } else {
                mv(tensor(m, &name("attn_q")), &a)
            };
            let kv = mv(tensor(m, &name("attn_kv_a_mqa")), &a);
            let lat = n_rms(eps, &kv[..rank], tensor(m, &name("attn_kv_a_norm")));
            let mut kpe = kv[rank..].to_vec();
            rot(&mut kpe[..]);
            // attn_k_b: row (h * rank + c) holds the `nope` weights of latent dim c; attn_v_b: row (h * vh + r) holds `rank` values
            let (kb, vb) = (tensor(m, &name("attn_k_b")), tensor(m, &name("attn_v_b")));
            let mut k_nope = vec![0f64; nh * nope];
            let mut v_all = vec![0f64; nh * vh];
            for h in 0..nh {
                for j in 0..nope {
                    k_nope[h * nope + j] = (0..rank).map(|cc| kb[(h * rank + cc) * nope + j] * lat[cc]).sum();
                }
                for r in 0..vh {
                    v_all[h * vh + r] = (0..rank).map(|cc| vb[(h * vh + r) * rank + cc] * lat[cc]).sum();
                }
            }
            cache[l].push((kpe, k_nope, v_all));
            let mut att = vec![0f64; nh * vh];
            for h in 0..nh {
                let qrow = &q[h * qh..(h + 1) * qh];
                let q_nope = &qrow[..nope];
                let mut q_pe = qrow[nope..].to_vec();
                rot(&mut q_pe[..]);
                let sc: Vec<f64> = cache[l].iter().map(|(kp, kn, _)| (dotv(q_nope, &kn[h * nope..(h + 1) * nope]) + dotv(&q_pe, kp)) * scale).collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for r in 0..vh {
                    att[h * vh + r] = cache[l].iter().zip(&ex).map(|((_, _, vv), p)| p / z * vv[h * vh + r]).sum();
                }
            }
            let proj = mv(tensor(m, &name("attn_output")), &att);
            for (xv, b) in x.iter_mut().zip(&proj) {
                *xv += b;
            }
            let mn = n_rms(eps, &x, tensor(m, &name("ffn_norm")));
            let ffn = if l < c.n_dense {
                swiglu(tensor(m, &name("ffn_gate")), tensor(m, &name("ffn_up")), tensor(m, &name("ffn_down")), &mn)
            } else {
                let (nf, ne) = (c.n_ff_exp, c.n_expert);
                let logits = mv(tensor(m, &name("ffn_gate_inp")), &mn);
                let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&i1, &i2| ex[i2].partial_cmp(&ex[i1]).unwrap().then(i1.cmp(&i2)));
                let chosen = &order[..c.n_expert_used];
                let zk: f64 = chosen.iter().map(|&i| ex[i] / z).sum();
                let (gw, uw, dw) = (tensor(m, &name("ffn_gate_exps")), tensor(m, &name("ffn_up_exps")), tensor(m, &name("ffn_down_exps")));
                let mut out = vec![0f64; e];
                for &i in chosen {
                    let mut wgt = ex[i] / z;
                    if c.moe_norm {
                        wgt /= zk;
                    }
                    wgt *= c.moe_scale as f64;
                    let o = swiglu(&gw[i * nf * e..(i + 1) * nf * e], &uw[i * nf * e..(i + 1) * nf * e], &dw[i * e * nf..(i + 1) * e * nf], &mn);
                    for (ov, b) in out.iter_mut().zip(&o) {
                        *ov += wgt * b;
                    }
                }
                let sh = swiglu(tensor(m, &name("ffn_gate_shexp")), tensor(m, &name("ffn_up_shexp")), tensor(m, &name("ffn_down_shexp")), &mn);
                for (ov, b) in out.iter_mut().zip(&sh) {
                    *ov += b;
                }
                out
            };
            for (xv, b) in x.iter_mut().zip(&ffn) {
                *xv += b;
            }
        }
        let xn = n_rms(eps, &x, tensor(m, "output_norm.weight"));
        let head = if c.tied { "token_embd.weight" } else { "output.weight" };
        all.extend(mv(tensor(m, head), &xn));
    }
    all
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0f64, |a, b| a.max(b.abs()))
}

fn toks(n: usize, vocab: u32, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % vocab).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// The router
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn a72_tt_the_router_choice_equals_the_engine() {
    let mut rng = Rng::new(31);
    for case in 0..40usize {
        let ne = 2 + case % 7;
        let k = 1 + case % ne;
        let norm = case % 2 == 1;
        let mut logits: Vec<f32> = (0..ne).map(|_| 3.0 * rng.f()).collect();
        if case % 5 == 0 && ne > 2 {
            logits[1] = logits[0]; // a tie: the lower index wins
        }
        let (probs, picks) = select(&logits, k, norm);
        let engine = crate::native::model::moe_select(&logits, k, norm);
        assert_eq!(picks.len(), engine.len(), "case {case}");
        for (a, b) in picks.iter().zip(&engine) {
            assert!(a.0 == b.0 && a.1.to_bits() == b.1.to_bits(), "case {case}: {picks:?} against the engine's {engine:?}");
        }
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "case {case}: the router probabilities sum to {sum}");
        // the f64 instance chooses the same experts
        let l64: Vec<f64> = logits.iter().map(|x| *x as f64).collect();
        let (_, p64) = select(&l64, k, norm);
        assert_eq!(p64.iter().map(|x| x.0).collect::<Vec<_>>(), picks.iter().map(|x| x.0).collect::<Vec<_>>(), "case {case}");
    }
    // by hand: logits ln 1, ln 2, ln 5 give probabilities 1/8, 2/8, 5/8; the two largest are experts 1 and 2
    let (p, picks) = select(&[0.0f64, 2f64.ln(), 5f64.ln()], 2, false);
    assert!((p[0] - 0.125).abs() < 1e-12 && (p[1] - 0.25).abs() < 1e-12 && (p[2] - 0.625).abs() < 1e-12, "{p:?}");
    assert!(picks.len() == 2 && picks[0].0 == 1 && picks[1].0 == 2 && (picks[0].1 - 0.25).abs() < 1e-12 && (picks[1].1 - 0.625).abs() < 1e-12, "{picks:?}");
    let (_, picks) = select(&[0.0f64, 2f64.ln(), 5f64.ln()], 2, true);
    assert!((picks[0].1 - 2.0 / 7.0).abs() < 1e-12 && (picks[1].1 - 5.0 / 7.0).abs() < 1e-12, "renormalised: {picks:?}");
}

// ---------------------------------------------------------------------------------------------------------------------
// Gradient checks
// ---------------------------------------------------------------------------------------------------------------------

fn mla_case(q_rank: usize) {
    let m = rand_model(grad_cfg(q_rank, true, false), 21);
    let (t, e) = (5usize, m.cfg.n_embd);
    let np = m.p.len();
    let sh = m.mla_shape();
    let ix = m.lay.layers[0].attn.clone();
    let cs = m.cs[..t * (m.cfg.qk_rope / 2)].to_vec();
    let (scale, eps) = (m.scale, m.eps);
    let mut rng = Rng::new(22);
    let mut z = m.p.clone();
    z.extend(rand64(&mut rng, t * e, 1.0));
    let r = rand64(&mut rng, t * e, 1.0);
    let loss = |z: &[f64]| -> f64 {
        let (p, xn) = z.split_at(np);
        let mut y = vec![0.0; t * e];
        mla_fwd(&sh, &ix, p, xn, &cs, scale, eps, &mut y);
        dotv(&y, &r)
    };
    let (g, dxn) = {
        let (p, xn) = z.split_at(np);
        let mut y = vec![0.0; t * e];
        let tape = mla_fwd(&sh, &ix, p, xn, &cs, scale, eps, &mut y);
        let (mut g, mut dxn) = (vec![0.0; np], vec![0.0; t * e]);
        mla_bwd(&sh, &ix, p, xn, &cs, scale, &tape, &r, &mut g, &mut dxn);
        // every row of attention probabilities is a distribution over the past
        for row in tape.probs.chunks_exact(t) {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "attention probabilities sum to {sum}");
        }
        (g, dxn)
    };
    let mut checked = 0;
    for s in &m.lay.slots {
        let mine = s.name.starts_with("blk.0.attn_") && !s.name.contains("attn_norm");
        if !mine {
            assert!(g[s.span.r()].iter().all(|&x| x == 0.0), "{} is not a tensor of this attention but got a gradient", s.name);
            continue;
        }
        let idx: Vec<usize> = s.span.r().collect();
        let num = fd_grad_at(&mut z, &idx, &loss);
        check(&format!("MLA (q_rank {q_rank}) {}", s.name), &g[s.span.r()], &num);
        checked += 1;
    }
    assert_eq!(checked, if q_rank > 0 { 8 } else { 6 }, "the attention tensors of layer 0");
    let idx: Vec<usize> = (np..np + t * e).collect();
    let num = fd_grad_at(&mut z, &idx, &loss);
    check(&format!("MLA (q_rank {q_rank}) input"), &dxn, &num);
}

#[test]
fn a72_tt_mla_backward_matches_finite_differences() {
    mla_case(3);
    mla_case(0);
}

fn moe_case(norm: bool) {
    let m = rand_model(grad_cfg(0, true, norm), 23);
    let (t, e) = (5usize, m.cfg.n_embd);
    let np = m.p.len();
    let ms = m.moe_shape();
    let ix = match &m.lay.layers[1].ffn {
        super::model::FfnIx::Moe(ix) => ix.clone(),
        super::model::FfnIx::Dense { .. } => panic!("layer 1 of the test shape is a MoE layer"),
    };
    let scale = m.moe_scale;
    let mut rng = Rng::new(24);
    let mut z = m.p.clone();
    z.extend(rand64(&mut rng, t * e, 1.0));
    let r = rand64(&mut rng, t * e, 1.0);
    let loss = |z: &[f64]| -> f64 {
        let (p, xn) = z.split_at(np);
        let mut y = vec![0.0; t * e];
        moe_fwd(&ms, &ix, p, scale, xn, &mut y);
        dotv(&y, &r)
    };
    let (g, dxn) = {
        let (p, xn) = z.split_at(np);
        let mut y = vec![0.0; t * e];
        let tape = moe_fwd(&ms, &ix, p, scale, xn, &mut y);
        for pk in &tape.picks {
            assert_eq!(pk.len(), 2, "two experts per token");
        }
        let (mut g, mut dxn) = (vec![0.0; np], vec![0.0; t * e]);
        moe_bwd(&ms, &ix, p, scale, xn, &tape, &r, &mut g, &mut dxn);
        (g, dxn)
    };
    let mut checked = 0;
    for s in &m.lay.slots {
        let mine = s.name.starts_with("blk.1.ffn_") && !s.name.contains("ffn_norm");
        if !mine {
            assert!(g[s.span.r()].iter().all(|&x| x == 0.0), "{} is not a tensor of this MoE but got a gradient", s.name);
            continue;
        }
        let idx: Vec<usize> = s.span.r().collect();
        let num = fd_grad_at(&mut z, &idx, &loss);
        check(&format!("MoE (norm {norm}) {}", s.name), &g[s.span.r()], &num);
        checked += 1;
    }
    assert_eq!(checked, 7, "the MoE tensors of layer 1");
    let idx: Vec<usize> = (np..np + t * e).collect();
    let num = fd_grad_at(&mut z, &idx, &loss);
    check(&format!("MoE (norm {norm}) input"), &dxn, &num);
}

#[test]
fn a72_tt_moe_backward_matches_finite_differences() {
    moe_case(false);
    moe_case(true);
}

fn model_case(label: &str, cfg: TinyConfig, seed: u64) {
    let mut m = rand_model(cfg, seed);
    let ex = Example { tokens: vec![3, 7, 1, 7, 10], targets: vec![7, 1, IGNORE, 10, 2] };
    let w = 1.0 / ex.counted() as f64;
    let mut g = vec![0.0; m.p.len()];
    let l0 = m.loss_grad(&ex, w, Some(&mut g));
    let l1 = m.loss_grad(&ex, w, None);
    assert!(l0 == l1 && l0.is_finite() && l0 > 0.0, "{label}: the loss with and without the gradient: {l0} and {l1}");
    let slots = m.lay.slots.clone();
    for s in &slots {
        let mut num = Vec::with_capacity(s.span.len());
        for j in s.span.r() {
            let old = m.p[j];
            let h = 1e-5 * old.abs().max(1.0);
            m.p[j] = old + h;
            let lp = m.loss_grad(&ex, w, None);
            m.p[j] = old - h;
            let lm = m.loss_grad(&ex, w, None);
            m.p[j] = old;
            num.push((lp - lm) / (2.0 * h));
        }
        check(&format!("{label} {}", s.name), &g[s.span.r()], &num);
    }
}

#[test]
fn a72_tt_whole_model_backward_matches_finite_differences() {
    model_case("tied, low-rank query", grad_cfg(3, true, false), 25);
    model_case("untied, plain query, renormalised routing", grad_cfg(0, false, true), 26);
}

// ---------------------------------------------------------------------------------------------------------------------
// The forward against the references
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn a72_tt_forward_matches_the_naive_reference() {
    for (cfg, seed) in [(grad_cfg(3, true, false), 27u64), (grad_cfg(0, false, true), 28), (engine_cfg(16, false, false, 1.0), 29)] {
        let m = rand_model(cfg, seed);
        let t = m.cfg.n_ctx.min(7);
        let tk = toks(t, m.cfg.n_vocab as u32, seed as u32);
        let mine = m.forward(&tk).logits;
        let naive = naive_logits(&m, &tk);
        assert_eq!(mine.len(), naive.len());
        let (big, mut worst) = (max_abs(&naive), 0f64);
        for (a, b) in mine.iter().zip(&naive) {
            worst = worst.max((a - b).abs());
        }
        eprintln!("  seed {seed}: largest difference {worst:.3e}, largest logit {big:.3}");
        // the two differ only by the rotary table (f32 in the model, as the engine builds it; f64 in the reference) and the f32 scale
        assert!(big > 0.1 && worst <= 1e-4 * big.max(1.0), "seed {seed}: the forward differs from the naive reference by {worst:e} (largest logit {big})");
    }
}

#[test]
fn a72_tt_batch_gradient_f32_agrees_with_the_f64_twin() {
    let m32: TinyModel<f32> = rand_model(grad_cfg(3, true, false), 41).cast();
    let m64: TinyModel<f64> = m32.cast(); // exactly the f32 weights
    let batch = vec![Example::next_token(&[1, 4, 2, 9, 3]), Example::next_token(&[5, 5, 0, 8]), Example { tokens: vec![2, 6, 6], targets: vec![IGNORE, 3, 1] }];
    let n = count_targets(&batch);
    assert_eq!(n, 9);
    let (loss, g, counted) = batch_grad(&m32, &batch, 2, false);
    assert_eq!(counted, n);
    let w = 1.0 / n as f64;
    let mut g64 = vec![0.0; m64.p.len()];
    let l64: f64 = batch.iter().map(|ex| m64.loss_grad(ex, w, Some(&mut g64))).sum();
    assert!((loss - l64).abs() <= 1e-4 * l64.abs().max(1.0), "the f32 loss {loss} against the f64 one {l64}");
    let (mut d2, mut n2) = (0f64, 0f64);
    for (a, b) in g.iter().zip(&g64) {
        d2 += (*a as f64 - b) * (*a as f64 - b);
        n2 += b * b;
    }
    assert!(n2.sqrt() > 1e-3 && d2.sqrt() <= 1e-3 * n2.sqrt(), "the f32 gradient is {:e} away from the f64 one (norm {:e})", d2.sqrt(), n2.sqrt());
    // the same bits on the pool, and the mean loss without a gradient is the same number
    let (lp, gp, _) = batch_grad(&m32, &batch, 2, true);
    assert!(lp.to_bits() == loss.to_bits() && g.iter().zip(&gp).all(|(a, b)| a.to_bits() == b.to_bits()), "the batch gradient changes with the pool");
    let ml = m32.mean_loss(&batch);
    assert!((ml - loss).abs() <= 1e-5 * loss.abs().max(1.0), "mean_loss {ml} against the loss of batch_grad {loss}");
    // the logits of the two precisions
    let tk = [3u32, 7, 1, 7, 10, 0];
    let (a, b) = (m32.forward(&tk).logits, m64.forward(&tk).logits);
    let big = max_abs(&b);
    for (x, y) in a.iter().zip(&b) {
        assert!((*x as f64 - y).abs() <= 1e-3 * big.max(1.0), "f32 logit {x} against f64 {y}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The engine: the tiny model as a deepseek2 GGUF in memory
// ---------------------------------------------------------------------------------------------------------------------

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const TEMPLATE: &str = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\n\n' }}{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + eos_token }}{% elif message['role'] == 'system' %}{{ message['content'] + '\n\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";

/// The byte vocabulary of the engine's own synthetic deepseek2 (`vocab` of `src/native/deepseek2/ds2_tests.rs:166`): the GPT-2 byte
/// table (256 tokens), then the two text marks (256, 257); no merges.
fn byte_vocab() -> (Vec<String>, Vec<i64>) {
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

/// The model as the file a later round will write: the hyperparameters of `gguf_hparams`, the tokenizer keys of the engine's own
/// synthetic model (`meta` of `ds2_tests.rs:188-233`) and every tensor of the layout as F32.
fn to_gguf(m: &TinyModel<f32>) -> crate::native::gguf::Gguf {
    assert_eq!(m.cfg.n_vocab, 258, "the test vocabulary has 258 tokens");
    m.cfg.engine_loadable().expect("a shape the engine reads");
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in m.cfg.gguf_hparams() {
        b.set(&k, v);
    }
    let (tokens, types) = byte_vocab();
    b.set("general.name", Value::S("tiny-deepseek2".into()));
    b.set("tokenizer.ggml.model", Value::S("gpt2".into()));
    b.set("tokenizer.ggml.pre", Value::S("deepseek-llm".into()));
    b.set("tokenizer.ggml.tokens", Value::A(tokens.iter().cloned().map(Value::S).collect()));
    b.set("tokenizer.ggml.token_type", Value::A(types.iter().map(|t| Value::I(*t)).collect()));
    b.set("tokenizer.ggml.merges", Value::A(Vec::new()));
    b.set("tokenizer.ggml.bos_token_id", Value::U(256));
    b.set("tokenizer.ggml.eos_token_id", Value::U(257));
    b.set("tokenizer.ggml.add_bos_token", Value::B(true));
    b.set("tokenizer.chat_template", Value::S(TEMPLATE.into()));
    for s in &m.lay.slots {
        let bytes: Vec<u8> = m.p[s.span.r()].iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(&s.name, &s.dims, Dtype::F32, &bytes).unwrap_or_else(|e| panic!("{}: {e}", s.name));
    }
    b.finish()
}

/// The logits after every token, from the engine (one token at a time, its real KV cache in f16).
fn engine_logits(m: &TinyModel<f32>, tk: &[u32]) -> Vec<Vec<f32>> {
    // the planted defects of the engine's own deepseek2 tests are global: take their lock while the engine computes
    crate::native::model::ds2_tests::locked(|| {
        let em = crate::native::model::Model::from_gguf(to_gguf(m), false).expect("the engine loads the tiny model as a deepseek2 file");
        let mut s = em.new_session(m.cfg.n_ctx);
        let mut out = Vec::with_capacity(tk.len());
        for (i, &t) in tk.iter().enumerate() {
            em.forward(&mut s, t, i, true);
            out.push(s.logits.clone());
        }
        out
    })
}

fn engine_case(label: &str, cfg: TinyConfig, seed: u64) {
    let m: TinyModel<f32> = rand_model(cfg, seed).cast();
    // a sequence whose every router decision is clear: the engine keeps its cache in f16, so its router sees inputs that differ in the
    // fourth digit, and a decision that close to a tie could fall the other way without any defect
    let tk = (0..200u32)
        .map(|k| toks(12, 256, seed as u32 + k))
        .find(|tk| m.forward(tk).router_gaps().iter().all(|&g| g >= 0.01))
        .expect("none of 200 test sequences has clear router decisions everywhere");
    let mine = m.forward(&tk).logits;
    let engine = engine_logits(&m, &tk);
    let v = m.cfg.n_vocab;
    let mut worst_share = 0f64;
    for (i, row) in engine.iter().enumerate() {
        assert_eq!(row.len(), v, "{label}: the engine's vocabulary");
        let big = row.iter().fold(0f32, |a, b| a.max(b.abs())) as f64;
        let mut worst = 0f64;
        for (a, b) in mine[i * v..(i + 1) * v].iter().zip(row) {
            worst = worst.max((*a as f64 - *b as f64).abs());
        }
        assert!(big > 0.1, "{label}: the engine's logits at position {i} are all near zero");
        worst_share = worst_share.max(worst / big);
        // the engine keeps the latent and the rotary key in f16 and uses its own vectorised softmax and SiLU: its own tests allow 2% of the
        // largest logit against their f64 reference in the exact mode (`clean_tol` of ds2_tests.rs:474)
        assert!(worst <= 0.02 * big, "{label}: position {i}: the trainer's forward differs from the engine by {worst:e} (largest logit {big})");
    }
    eprintln!("  {label}: largest difference to the engine, as a share of the largest logit: {worst_share:.2e}");
}

#[test]
fn a72_tt_forward_matches_the_engine_on_a_deepseek2_file() {
    engine_case("low-rank query, own output matrix", engine_cfg(16, false, false, 1.0), 51);
    engine_case("plain query, tied, renormalised and scaled routing", engine_cfg(0, true, true, 2.5), 52);
}

#[test]
fn a72_tt_the_configuration_is_checked() {
    assert!(TinyConfig::tiny().check().is_ok() && TinyConfig::tiny().engine_loadable().is_ok());
    assert!(grad_cfg(3, true, false).check().is_ok() && grad_cfg(3, true, false).engine_loadable().is_err(), "the gradient-check shape trains but is not a file the engine reads");
    let bad = [
        TinyConfig { qk_rope: 3, ..TinyConfig::tiny() },
        TinyConfig { n_expert_used: 5, ..TinyConfig::tiny() },
        TinyConfig { n_dense: 5, ..TinyConfig::tiny() },
        TinyConfig { n_shared: 0, ..TinyConfig::tiny() },
        TinyConfig { n_vocab: 1, ..TinyConfig::tiny() },
    ];
    for c in &bad {
        assert!(c.check().is_err() && TinyModel::init(c.clone(), 1).is_err(), "{c:?} must be refused");
    }
    // the layout: every tensor once, back to back, with the shapes the loader reads
    let m = TinyModel::init(TinyConfig::tiny(), 7).unwrap();
    let mut at = 0;
    for s in &m.lay.slots {
        assert_eq!(s.span.off, at, "{} does not start where the previous tensor ends", s.name);
        assert_eq!(s.dims.iter().product::<usize>(), s.span.len(), "{}", s.name);
        assert_eq!(s.dims[0], s.span.cols, "{}", s.name);
        at += s.span.len();
    }
    assert_eq!(at, m.p.len());
    let names: std::collections::HashSet<&str> = m.lay.slots.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names.len(), m.lay.slots.len(), "a tensor name is used twice");
    assert!(m.tensor("output.weight").is_none() && m.tensor("blk.0.ffn_gate.weight").is_some() && m.tensor("blk.1.ffn_gate_exps.weight").is_some() && m.tensor("blk.3.attn_q_a_norm.weight").is_some());
    eprintln!("  TinyConfig::tiny(): {} parameters in {} tensors", m.p.len(), m.lay.slots.len());
    // norms start at 1, and neither they nor the embedding decay
    for s in &m.lay.slots {
        let one_d = s.dims.len() == 1;
        assert_eq!(s.decay, !(one_d || s.name == "token_embd.weight"), "{}", s.name);
        if one_d {
            assert!(m.p[s.span.r()].iter().all(|&x| x == 1.0), "{} must start at 1", s.name);
        }
    }
    // the same seed gives the same weights, another seed does not
    let (a, b) = (TinyModel::init(TinyConfig::tiny(), 7).unwrap(), TinyModel::init(TinyConfig::tiny(), 8).unwrap());
    assert!(a.p == m.p && b.p != m.p);
}
