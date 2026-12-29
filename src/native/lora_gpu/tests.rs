//! A25-LORAGPU tests. Three kinds:
//! 1. NORMAL tests (CPU only, in the suite): every kernel MIRROR against an f64 reference or against the CPU trainer's own functions (`lora_p0`), the whole
//!    layer program (`ops::layer_fwd` / `ops::layer_bwd` run by the mirror executor) against the CPU layer forward and backward on the three shapes (Qwen3-like, Qwen2-like,
//!    Llama-like), and the whole batch flow (`batch_flow` on the mirror backend) against `batch_grad` on a tiny two-layer model. These prove the math and the
//!    dataflow of the program, NOT the WGSL.
//! 2. PLANTED bugs: `mirror::set_plant(1..=10)` (a thread-local) must make `chk_all` fail; `BURITI_PLANT_A25_LORAGPU=<n>` does the same for every normal test when it is
//!    run from the compiled test executable (the normal tests read it).
//! 3. `#[ignore]` GPU tests: the real WGSL kernels against the mirrors (`a25_loragpu_gpu_*`), the whole batch on the GPU against the CPU trainer, and a
//!    short run on a real model file. The lead runs them once, under the GPU lock, with a hard time limit, outside the normal suite:
//!    `cargo test a25_loragpu_gpu -- --ignored --nocapture --test-threads=1`.

use super::*;
use super::mirror;
use super::ops::{self, Dims, Layout, Op};

fn env_plant() -> u32 {
    std::env::var("BURITI_PLANT_A25_LORAGPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Relative L2 distance (0 when both are zero).
fn rel_norm(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length");
    let (mut d2, mut n2) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return f64::INFINITY;
        }
        d2 += (*x as f64 - *y as f64).powi(2);
        n2 += (*x as f64).powi(2) + (*y as f64).powi(2);
    }
    if n2 == 0.0 {
        return 0.0;
    }
    (d2 / n2).sqrt()
}

fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.f() * scale).collect()
}

fn dims_of_cfg(c: &Cfg, r: usize, scale: f32) -> Dims {
    Dims { d: c.d, nh: c.nh, nkv: c.nkv, hd: c.hd, ff: c.ff, eps: c.eps, rope_norm: c.rope_norm, qk_norm: c.qk_norm, bias: c.bias, r, scale }
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. The kernel mirrors against references
// ---------------------------------------------------------------------------------------------------------------------

/// The three product modes, odd sizes (more than one 16 x 16 tile in every direction), `alpha` and `acc`, against an f64 product.
fn chk_mm() -> Result<(), String> {
    let mut rng = Rng(0xA25_0001);
    let (m, n, k) = (19usize, 21usize, 37usize);
    for mode in 0..3u32 {
        let a = rand_vec(&mut rng, m * k, 1.0);
        let b = rand_vec(&mut rng, k * n, 1.0);
        let c0 = rand_vec(&mut rng, m * n, 1.0);
        for acc in [false, true] {
            let mut c = c0.clone();
            mirror::mm(mode, &a, &b, &mut c, m, n, k, 0.75, acc);
            let mut want = vec![0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut s = 0f64;
                    for kk in 0..k {
                        let (av, bv) = match mode {
                            0 => (a[row * k + kk], b[col * k + kk]),
                            1 => (a[row * k + kk], b[kk * n + col]),
                            _ => (a[kk * m + row], b[kk * n + col]),
                        };
                        s += av as f64 * bv as f64;
                    }
                    let base = if acc { c0[row * n + col] as f64 } else { 0.0 };
                    want[row * n + col] = (base + 0.75 * s) as f32;
                }
            }
            let e = rel_norm(&c, &want);
            if !(e < 1e-5) {
                return Err(format!("mm mode {mode} acc {acc}: relative error {e}"));
            }
        }
    }
    Ok(())
}

/// RMSNorm forward and backward on rows longer than one lane sweep (n = 16, 300, 600), against f64 formulas.
fn chk_norms() -> Result<(), String> {
    let mut rng = Rng(0xA25_0002);
    for &n in &[16usize, 300, 600] {
        let rows = 3usize;
        let eps = 1e-5f32;
        let x = rand_vec(&mut rng, rows * n, 2.0);
        let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.3 * rng.f()).collect();
        let dy = rand_vec(&mut rng, rows * n, 1.0);
        let mut y = vec![0f32; rows * n];
        let mut rstd = vec![0f32; rows];
        mirror::rms_fwd(&x, &w, &mut y, &mut rstd, n, rows, eps);
        let mut dx = rand_vec(&mut rng, rows * n, 0.5);
        let dx0 = dx.clone();
        mirror::rms_bwd(&x, &w, &rstd, &dy, &mut dx, n, rows);
        let (mut yw, mut dxw) = (vec![0f32; rows * n], dx0.clone());
        for r in 0..rows {
            let xr = &x[r * n..(r + 1) * n];
            let ss: f64 = xr.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / n as f64;
            let inv = 1.0 / (ss + eps as f64).sqrt();
            let s: f64 = (0..n).map(|i| dy[r * n + i] as f64 * w[i] as f64 * xr[i] as f64).sum();
            let c = inv * inv * inv * s / n as f64;
            for i in 0..n {
                yw[r * n + i] = (xr[i] as f64 * inv * w[i] as f64) as f32;
                dxw[r * n + i] = (dx0[r * n + i] as f64 + inv * dy[r * n + i] as f64 * w[i] as f64 - xr[i] as f64 * c) as f32;
            }
        }
        let (e1, e2) = (rel_norm(&y, &yw), rel_norm(&dx, &dxw));
        if !(e1 < 1e-5) || !(e2 < 1e-4) {
            return Err(format!("rmsnorm n={n}: forward {e1}, backward {e2}"));
        }
    }
    Ok(())
}

/// The attention mirrors on a GQA shape (4 heads, 2 groups) with scores of several tens (a softmax without the maximum subtraction overflows),
/// against an f64 forward and the CPU trainer's own `attn_bwd`.
fn chk_attn() -> Result<(), String> {
    let c = Cfg { d: 16, nh: 4, nkv: 2, hd: 8, ff: 24, eps: 1e-5, theta: 10000.0, rope_norm: false, qk_norm: false, bias: false, x: Default::default() };
    let (t, nh, nkv, hd) = (12usize, c.nh, c.nkv, c.hd);
    let (qd, kvd) = (nh * hd, nkv * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut rng = Rng(0xA25_0003);
    let q = rand_vec(&mut rng, t * qd, 14.0);
    let k = rand_vec(&mut rng, t * kvd, 14.0);
    let v = rand_vec(&mut rng, t * kvd, 1.0);
    let dctx = rand_vec(&mut rng, t * qd, 1.0);
    // the test must really reach the overflow range of exp
    let mut top = 0f32;
    for ti in 0..t {
        for h in 0..nh {
            for j in 0..=ti {
                let g = h / (nh / nkv);
                let s: f32 = (0..hd).map(|d| q[ti * qd + h * hd + d] * k[j * kvd + g * hd + d]).sum::<f32>() * scale;
                top = top.max(s);
            }
        }
    }
    if top < 90.0 {
        return Err(format!("the attention test data is too tame (largest score {top}, need more than 88)"));
    }
    let mut ctx = vec![0f32; t * qd];
    let mut mld = vec![0f32; t * nh * 3];
    mirror::attn_fwd(&q, &k, &v, &mut ctx, &mut mld, t, nh, nkv, hd, scale);
    let mut want = vec![0f32; t * qd];
    for ti in 0..t {
        for h in 0..nh {
            let g = h / (nh / nkv);
            let sc: Vec<f64> = (0..=ti).map(|j| (0..hd).map(|d| q[ti * qd + h * hd + d] as f64 * k[j * kvd + g * hd + d] as f64).sum::<f64>() * scale as f64).collect();
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let sum: f64 = ex.iter().sum();
            for d in 0..hd {
                want[ti * qd + h * hd + d] = (0..=ti).map(|j| ex[j] / sum * v[j * kvd + g * hd + d] as f64).sum::<f64>() as f32;
            }
        }
    }
    let e = rel_norm(&ctx, &want);
    if !(e < 1e-4) {
        return Err(format!("attention forward: relative error {e}"));
    }
    let mut dq = vec![0f32; t * qd];
    let mut dk = vec![0f32; t * kvd];
    let mut dv = vec![0f32; t * kvd];
    mirror::attn_d(&dctx, &ctx, &mut mld, t * nh, hd);
    mirror::attn_bwd_q(&q, &k, &v, &dctx, &mld, &mut dq, t, nh, nkv, hd, scale);
    mirror::attn_bwd_kv(&q, &k, &v, &dctx, &mld, &mut dk, &mut dv, t, nh, nkv, hd, scale);
    let (cq, ck, cv) = attn_bwd(Cx { par: false }, &c, t, &q, &k, &v, &dctx, 0, 0);
    let (e1, e2, e3) = (rel_norm(&dq, &cq), rel_norm(&dk, &ck), rel_norm(&dv, &cv));
    if !(e1 < 2e-3) || !(e2 < 2e-3) || !(e3 < 2e-3) {
        return Err(format!("attention backward against the CPU trainer: dq {e1}, dk {e2}, dv {e3}"));
    }
    Ok(())
}

/// Cross-entropy with the answer mask: logits of +-120 (overflow without the maximum), 700 columns (more than the 256 lanes), masked positions.
fn chk_ce() -> Result<(), String> {
    let mut rng = Rng(0xA25_0004);
    let (np, v) = (5usize, 700usize);
    let logits = rand_vec(&mut rng, np * v, 120.0);
    let tg: Vec<u32> = vec![3, 650, 12, 699, 0];
    let mask: Vec<u32> = vec![1, 0, 1, 1, 0];
    let nc = 3u32;
    let mut loss = vec![9f32; np];
    let mut dl = vec![9f32; np * v];
    mirror::ce_masked(&logits, &tg, &mask, &mut loss, &mut dl, np, v, nc);
    for row in 0..np {
        let l = &logits[row * v..(row + 1) * v];
        if mask[row] == 0 {
            if loss[row] != 0.0 || dl[row * v..(row + 1) * v].iter().any(|x| *x != 0.0) {
                return Err(format!("position {row} is masked out but has a loss or a gradient"));
            }
            continue;
        }
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = l.iter().map(|x| (*x as f64 - mx).exp()).sum();
        let want_loss = sum.ln() + mx - l[tg[row] as usize] as f64;
        if !((loss[row] as f64 - want_loss).abs() < 2e-3) {
            return Err(format!("position {row}: loss {} instead of {want_loss}", loss[row]));
        }
        for i in 0..v {
            let oh = if i == tg[row] as usize { 1.0 } else { 0.0 };
            let want = ((l[i] as f64 - mx).exp() / sum - oh) / nc as f64;
            if !((dl[row * v + i] as f64 - want).abs() < 1e-5) {
                return Err(format!("position {row}, class {i}: gradient {} instead of {want}", dl[row * v + i]));
            }
        }
    }
    Ok(())
}

/// AdamW: the mirror is BIT-identical to the CPU trainer's `adamw_update` over three steps, with and without a clipping factor.
fn chk_adam() -> Result<(), String> {
    let mut rng = Rng(0xA25_0005);
    let n = 1000usize;
    let hp = AdamHp { b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.01 };
    for &gscale in &[1.0f32, 0.37] {
        let mut p0 = rand_vec(&mut rng, n, 1.0);
        let (mut m0, mut v0) = (vec![0f32; n], vec![0f32; n]);
        let mut p1 = p0.clone();
        let (mut m1, mut v1) = (vec![0f32; n], vec![0f32; n]);
        for step in 1..=3u64 {
            let g = rand_vec(&mut rng, n, 0.5);
            let gc: Vec<f32> = g.iter().map(|x| *x * gscale).collect();
            adamw_update(Cx { par: false }, &mut p0, &gc, &mut m0, &mut v0, &hp, step, 3e-3, 0);
            let ap = mirror::AdamP::for_step(3e-3, hp.b1, hp.b2, hp.eps, hp.wd, step, gscale);
            mirror::adam(&mut p1, &g, &mut m1, &mut v1, n, &ap);
            if !(bits_equal(&p0, &p1) && bits_equal(&m0, &m1) && bits_equal(&v0, &v1)) {
                return Err(format!("AdamW step {step} (clip factor {gscale}) differs from the CPU trainer"));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. The program against the CPU trainer
// ---------------------------------------------------------------------------------------------------------------------

/// A one-layer program (forward then backward) run by the mirror executor against `layer_fwd` / `layer_bwd` of the CPU trainer, in the three shapes.
/// Sequence 9 (so the 16 x 16 tiling of the GPU would have a partial tile as well), rank 3.
fn chk_layer() -> Result<(), String> {
    for (name, c) in tiny_cfgs() {
        let (t, r) = (9usize, 3usize);
        let s = synth(&c, t, r, 0xA25_0100);
        let dims = dims_of_cfg(&c, r, s.scale);
        let lay = Layout::new(&dims, 1, t);
        let mut be = MirrorBackend::new(&lay.sizes);
        upload_layer(&mut be, &lay, 0, &s.w)?;
        upload_layer_lora(&mut be, &lay, 0, &s.lo)?;
        be.upload(lay.s.cs, &cs_flat(&c, t))?;
        be.upload(lay.s.xs[0], &s.x0)?;
        let (y_cpu, tp) = layer_fwd(Cx { par: false }, &c, &s.w, Some(&s.lo), s.scale, &s.x0, t, &s.cs);
        be.run(&ops::layer_fwd(&lay, 0, lay.s.xs[0], lay.s.xs[1], t))?;
        let y = be.read(lay.s.xs[1], t * c.d)?;
        let e = rel_norm(&y, &y_cpu);
        if !(e < 2e-4) {
            return Err(format!("{name}: layer forward differs from the CPU trainer by {e}"));
        }
        be.run(&ops::zero_grads(&lay))?;
        be.upload(lay.s.dya, &s.dy)?;
        be.run(&ops::layer_bwd(&lay, 0, lay.s.xs[0], lay.s.dya, lay.s.dyb, t))?;
        let dx = be.read(lay.s.dyb, t * c.d)?;
        let mut gr = s.lo.zeros_like();
        let dx_cpu = layer_bwd(Cx { par: false }, &c, &s.w, Some(&s.lo), s.scale, &tp, &s.dy, t, &s.cs, &mut gr, 0);
        let e = rel_norm(&dx, &dx_cpu);
        if !(e < 5e-4) {
            return Err(format!("{name}: the gradient of the layer input differs from the CPU trainer by {e}"));
        }
        for i in 0..7 {
            let lo = s.lo.m[i].as_ref().ok_or("pair")?;
            let g = gr.g[i].as_ref().ok_or("gradient")?;
            let ga = be.read(lay.layers[0].ga[i], lo.a.len())?;
            let gb = be.read(lay.layers[0].gbt[i], lo.bt.len())?;
            let (e1, e2) = (rel_norm(&ga, &g.da), rel_norm(&gb, &g.dbt));
            if !(e1 < 5e-4) || !(e2 < 5e-4) {
                return Err(format!("{name}: LoRA gradient of {}: dA {e1}, dB {e2}", MAT_NAMES[i]));
            }
        }
    }
    Ok(())
}

fn flow_model() -> TModel<'static> {
    let c = tiny(true, false, false);
    let mut m = tmodel_from_tiny(tiny_model(&c, 2, 40, 4, 0xA25_0200));
    let mut rng = Rng(0xA25_0201);
    for ll in m.lora.iter_mut() {
        for lo in ll.m.iter_mut().flatten() {
            for v in lo.bt.iter_mut() {
                *v = rng.f() * 0.3;
            }
        }
    }
    m
}

fn flow_examples() -> Vec<Example> {
    let mk = chatml_markers();
    let chats: Vec<Vec<u32>> = vec![TOK.to_vec(), vec![30, 33, 15, 16, 32, 34, 30, 31, 17, 18, 19, 32, 34, 30, 31], vec![30, 33, 20, 32, 34, 30, 31, 21, 22, 32, 34], vec![30, 31, 8, 9, 10, 32]];
    chats.iter().filter_map(|s| make_example(s, &mk, 64, 40, 0).expect("tokens inside the vocabulary")).collect()
}

/// The whole batch flow on the mirror backend (embedding, the layers, the CPU head, the backward with recomputation, the weighted gradient) against
/// `batch_grad` of the CPU trainer on a two-layer model.
fn chk_flow() -> Result<(), String> {
    let m = flow_model();
    let ex = flow_examples();
    if ex.len() < 3 {
        return Err("the flow fixtures have too few examples".to_string());
    }
    let refs: Vec<&Example> = ex.iter().collect();
    let cfg = TrainCfg::basic(4, 8.0, head_cfg_model());
    let cancel = AtomicBool::new(false);
    let cx = Cx { par: false };
    let want = batch_grad(cx, &m, &refs, &cfg, &cancel).ok_or("the CPU batch was cancelled")?;
    let dims = dims_of(&m);
    let t_need = ex.iter().map(|e| e.plan.t_run).max().unwrap_or(1);
    let lay = Layout::new(&dims, m.layers.len(), plan::round_t(t_need));
    let mut be = MirrorBackend::new(&lay.sizes);
    upload_static(&mut be, &lay, &m)?;
    let got = match batch_flow(&mut be, &lay, &m, &refs, &cfg.head, cx, &cancel)? {
        Outcome::Done(o) => o,
        _ => return Err("the flow did not finish".to_string()),
    };
    if got.counted != want.counted || got.examples != want.examples {
        return Err("the counts of the batch differ".to_string());
    }
    if !((got.loss - want.loss).abs() <= 1e-4 * want.loss.abs().max(1e-6)) {
        return Err(format!("the batch loss is {} instead of {}", got.loss, want.loss));
    }
    let e = rel_norm(&got.grad, &want.grad);
    if !(e < 1e-3) {
        return Err(format!("the batch gradient differs from the CPU trainer by {e}"));
    }
    // a second call with the cancel flag set keeps nothing
    cancel.store(true, Ordering::Relaxed);
    match batch_flow(&mut be, &lay, &m, &refs, &cfg.head, cx, &cancel)? {
        Outcome::Cancelled => {}
        _ => return Err("the cancel flag was not honoured".to_string()),
    }
    Ok(())
}

fn chk_all() -> Result<(), String> {
    chk_mm()?;
    chk_norms()?;
    chk_attn()?;
    chk_ce()?;
    chk_adam()?;
    chk_layer()?;
    chk_flow()
}

fn run_normal(f: fn() -> Result<(), String>) {
    mirror::set_plant(env_plant());
    if let Err(e) = f() {
        panic!("{e} (plant {})", env_plant());
    }
}

#[test]
fn a25_loragpu_mm_matches_f64() {
    run_normal(chk_mm);
}

#[test]
fn a25_loragpu_rmsnorm_matches_f64() {
    run_normal(chk_norms);
}

#[test]
fn a25_loragpu_attention_matches_f64_and_the_cpu_backward() {
    run_normal(chk_attn);
}

#[test]
fn a25_loragpu_cross_entropy_with_mask_matches_f64() {
    run_normal(chk_ce);
}

#[test]
fn a25_loragpu_adam_is_bit_identical_to_the_cpu_trainer() {
    run_normal(chk_adam);
}

#[test]
fn a25_loragpu_layer_program_matches_the_cpu_layer() {
    run_normal(chk_layer);
}

#[test]
fn a25_loragpu_batch_flow_matches_batch_grad() {
    run_normal(chk_flow);
}

/// The memory plan: a small model fits, an oversized one is refused with a message, a sequence over the cap is refused, the numbers add up.
#[test]
fn a25_loragpu_plan_refuses_what_does_not_fit() {
    let q05 = Dims { d: 896, nh: 14, nkv: 2, hd: 64, ff: 4864, eps: 1e-6, rope_norm: false, qk_norm: false, bias: true, r: 8, scale: 2.0 };
    let ok = plan::plan(&q05, 24, 300, 3000 << 20, 1 << 30).expect("the 0.5B class model fits 3000 MB at 300 tokens");
    assert_eq!(ok.t_cap, 320);
    assert!(ok.persist_bytes > (1 << 30) && ok.persist_bytes < (2 << 30), "weights of the 0.5B class in f32: {}", ok.persist_bytes);
    assert_eq!(ok.bytes, ok.persist_bytes + ok.scratch_bytes);
    let e = plan::plan(&q05, 24, 300, 1000 << 20, 1 << 30).unwrap_err();
    assert!(e.contains("budget"), "{e}");
    let e = plan::plan(&q05, 24, 5000, 3000 << 20, 1 << 30).unwrap_err();
    assert!(e.contains("longer than"), "{e}");
    let e = plan::plan(&q05, 24, 300, 3000 << 20, 4 << 20).unwrap_err();
    assert!(e.contains("per binding"), "{e}");
    let bad = Dims { nkv: 3, ..q05.clone() };
    assert!(plan::eligible(&bad).is_err());
    assert_eq!(plan::round_t(1), 32);
    assert_eq!(plan::round_t(33), 64);
    // the layout agrees with itself: scratch grows with t, the persistent part does not
    let (p1, s1) = Layout::new(&q05, 2, 64).floats();
    let (p2, s2) = Layout::new(&q05, 2, 128).floats();
    assert_eq!(p1, p2);
    assert!(s2 > s1);
}

/// Without the request nothing changes: the hook answers `NotUsed` and the CPU path is the one that runs (also with a planted bug in the config).
#[test]
fn a25_loragpu_is_off_unless_requested() {
    let m = flow_model();
    let ex = flow_examples();
    let refs: Vec<&Example> = ex.iter().collect();
    let cfg = TrainCfg::basic(4, 8.0, head_cfg_model());
    let cancel = AtomicBool::new(false);
    if std::env::var("BURITI_LORA_GPU").map(|v| v.trim() == "1").unwrap_or(false) {
        return; // the lead asked for the GPU in this process: the switch cannot be tested off
    }
    assert!(!requested());
    assert!(matches!(try_batch_grad(Cx { par: false }, &m, &refs, &cfg, &cancel), Outcome::NotUsed));
}

#[test]
fn a25_loragpu_planted_bugs_are_caught() {
    mirror::set_plant(0);
    chk_all().expect("the checks pass without a planted bug");
    let mut missed = Vec::new();
    for p in 1..=10u32 {
        mirror::set_plant(p);
        if chk_all().is_ok() {
            missed.push(p);
        }
    }
    mirror::set_plant(0);
    assert!(missed.is_empty(), "planted bugs NOT caught: {missed:?}");
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. The GPU tests (ignored: they need an adapter; the lead runs them once, one at a time, under the GPU lock)
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use crate::native::lora_p0::lora_p1::lora_train::lora_gpu::gpu_exec::{GpuCtx, GpuStore};

    fn open() -> Option<GpuCtx> {
        let sel = std::env::var("BURITI_TEST_ADAPTER").unwrap_or_else(|_| "best".to_string());
        match GpuCtx::open(&sel) {
            Ok(c) => {
                println!("GPU: {}", c.dev.name());
                Some(c)
            }
            Err(e) => {
                println!("no GPU adapter, test skipped: {e}");
                None
            }
        }
    }

    /// Runs `progs` on the mirror store and on the GPU store (same initial contents) and compares EVERY buffer.
    fn compare(ctx: &GpuCtx, sizes: &[usize], n_persist: usize, init: &[Vec<f32>], progs: &[Vec<Op>], tol: f64, label: &str) -> Result<(), String> {
        let mut mir = init.to_vec();
        for p in progs {
            ops::exec_mirror(p, &mut mir);
        }
        let store: GpuStore = ctx.new_store(sizes, n_persist)?;
        for (i, d) in init.iter().enumerate() {
            ctx.upload(&store, i, d)?;
        }
        for p in progs {
            ctx.run_ops(p, &store)?;
        }
        for i in 0..sizes.len() {
            let g = ctx.read(&store, i, sizes[i])?;
            let e = rel_norm(&g, &mir[i]);
            if !(e <= tol) {
                return Err(format!("{label}: buffer {i} ({} floats) differs from the mirror by {e}", sizes[i]));
            }
        }
        println!("{label}: all {} buffers within {tol}", sizes.len());
        Ok(())
    }

    fn random_init(sizes: &[usize], seed: u64, scale: f32) -> Vec<Vec<f32>> {
        let mut rng = Rng(seed | 1);
        sizes.iter().map(|&n| rand_vec(&mut rng, n, scale)).collect()
    }

    /// The matrix products in the three modes with odd sizes, `acc` on and off.
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_mm_matches_the_mirror() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(ctx) = open() else { return };
        let (m, n, k) = (37usize, 53usize, 71usize);
        for mode in 0..3u32 {
            let sizes = [m * k, k * n, m * n];
            let init = random_init(&sizes, 100 + mode as u64, 1.0);
            let progs = vec![vec![
                Op::Mm { mode, a: 0, b: 1, c: 2, m, n, k, alpha: 0.5, acc: false },
                Op::Mm { mode, a: 0, b: 1, c: 2, m, n, k, alpha: 1.25, acc: true },
            ]];
            compare(&ctx, &sizes, 0, &init, &progs, 1e-5, &format!("mm mode {mode}")).unwrap();
        }
    }

    /// The row reductions (RMSNorm forward and backward, n beyond one lane sweep), RoPE both ways and both pairings, bias, SwiGLU, the elementwise ops.
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_pointwise_and_reductions_match_the_mirror() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(ctx) = open() else { return };
        let (n, rows) = (600usize, 5usize);
        // x, w, y, rstd, dy, dx
        let sizes = [rows * n, n, rows * n, rows, rows * n, rows * n];
        let mut init = random_init(&sizes, 200, 1.0);
        for v in init[1].iter_mut() {
            *v = 1.0 + 0.2 * *v;
        }
        let progs = vec![vec![
            Op::RmsFwd { x: 0, w: 1, y: 2, rstd: 3, n, rows, eps: 1e-5 },
            Op::RmsBwd { x: 0, w: 1, rstd: 3, dy: 4, dx: 5, n, rows },
        ]];
        compare(&ctx, &sizes, 0, &init, &progs, 2e-5, "rmsnorm").unwrap();
        for &norm in &[false, true] {
            let (t, nheads, hd) = (7usize, 3usize, 16usize);
            let sizes = [t * nheads * hd, t * (hd / 2) * 2];
            let mut init = random_init(&sizes, 300, 1.0);
            let c = Cfg { d: 16, nh: nheads, nkv: 1, hd, ff: 8, eps: 1e-5, theta: 10000.0, rope_norm: norm, qk_norm: false, bias: false, x: Default::default() };
            init[1] = cs_flat(&c, t);
            let progs = vec![vec![Op::Rope { x: 0, cs: 1, t, nheads, hd, norm, inverse: false }, Op::Rope { x: 0, cs: 1, t, nheads, hd, norm, inverse: true }]];
            compare(&ctx, &sizes, 0, &init, &progs, 1e-5, &format!("rope norm={norm}")).unwrap();
        }
        let nn = 1000usize;
        let sizes = [nn, nn, nn, nn, nn, 40, nn];
        let init = random_init(&sizes, 400, 2.0);
        let progs = vec![vec![
            Op::SwigluFwd { g: 0, u: 1, a: 2, n: nn },
            Op::SwigluBwd { g: 0, u: 1, da: 4, dg: 3, du: 6, n: nn },
            Op::Bias { bias: 5, y: 2, n: 40, total: nn },
            Op::Ew { op: 2, a: 1, c: 4, n: nn, alpha: 0.0 },
            Op::Ew { op: 3, a: 0, c: 6, n: nn, alpha: 0.5 },
            Op::Ew { op: 1, a: 3, c: 1, n: nn, alpha: 0.0 },
            Op::Ew { op: 0, a: ops::DUMMY, c: 3, n: nn, alpha: 0.0 },
        ]];
        compare(&ctx, &sizes, 0, &init, &progs, 1e-4, "swiglu, bias, ew").unwrap();
    }

    /// Causal GQA attention forward and backward (the four kernels) with large scores.
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_attention_matches_the_mirror() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(ctx) = open() else { return };
        let (t, nh, nkv, hd) = (40usize, 4usize, 2usize, 16usize);
        let (qd, kvd) = (nh * hd, nkv * hd);
        // q, k, v, ctx, mld, dctx, dq, dk, dv
        let sizes = [t * qd, t * kvd, t * kvd, t * qd, t * nh * 3, t * qd, t * qd, t * kvd, t * kvd];
        let mut init = random_init(&sizes, 500, 1.0);
        for i in 0..2 {
            for v in init[i].iter_mut() {
                *v *= 9.0;
            }
        }
        let progs = vec![vec![
            Op::AttnFwd { q: 0, k: 1, v: 2, ctx: 3, mld: 4, t, nh, nkv, hd },
            Op::AttnD { dctx: 5, ctx: 3, mld: 4, t, nh, hd },
            Op::AttnBwdQ { q: 0, k: 1, v: 2, dctx: 5, mld: 4, dq: 6, t, nh, nkv, hd },
            Op::AttnBwdKv { q: 0, k: 1, v: 2, dctx: 5, mld: 4, dk: 7, dv: 8, t, nh, nkv, hd },
        ]];
        compare(&ctx, &sizes, 0, &init, &progs, 2e-3, "attention").unwrap();
    }

    /// The cross-entropy with the mask and AdamW (the kernels the training loop does not call yet).
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_cross_entropy_and_adam_match_the_mirror() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(ctx) = open() else { return };
        let (np, v) = (6usize, 700usize);
        let sizes = [np * v, np, np, np, np * v];
        let mut init = random_init(&sizes, 600, 60.0);
        let tg = [3u32, 650, 12, 699, 0, 5];
        let mask = [1u32, 0, 1, 1, 0, 1];
        init[1] = tg.iter().map(|x| f32::from_bits(*x)).collect();
        init[2] = mask.iter().map(|x| f32::from_bits(*x)).collect();
        let progs = vec![vec![Op::Ce { logits: 0, tg: 1, mask: 2, loss: 3, dl: 4, np, v, n_counted: 4 }]];
        compare(&ctx, &sizes, 0, &init, &progs, 1e-4, "cross-entropy").unwrap();
        let n = 5000usize;
        let sizes = [n, n, n, n];
        let mut init = random_init(&sizes, 700, 0.5);
        for x in init[3].iter_mut() {
            *x = x.abs();
        }
        let hp = mirror::AdamP::for_step(3e-3, 0.9, 0.999, 1e-8, 0.01, 2, 0.8);
        let progs = vec![vec![Op::Adam { w: 0, g: 1, m: 2, v: 3, n, hp }]];
        compare(&ctx, &sizes, 0, &init, &progs, 1e-5, "adamw").unwrap();
    }

    /// The whole layer program (forward, then backward) in the three shapes: every buffer of the layout against the mirror.
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_layer_program_matches_the_mirror() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(ctx) = open() else { return };
        for (name, c) in tiny_cfgs() {
            let (t, r) = (21usize, 3usize);
            let s = synth(&c, t, r, 0xA25_0300);
            let dims = dims_of_cfg(&c, r, s.scale);
            let lay = Layout::new(&dims, 1, t);
            let mut be = MirrorBackend::new(&lay.sizes);
            upload_layer(&mut be, &lay, 0, &s.w).unwrap();
            upload_layer_lora(&mut be, &lay, 0, &s.lo).unwrap();
            be.upload(lay.s.cs, &cs_flat(&c, t)).unwrap();
            be.upload(lay.s.xs[0], &s.x0).unwrap();
            be.upload(lay.s.dya, &s.dy).unwrap();
            let init = be.st.clone();
            let progs = vec![
                ops::layer_fwd(&lay, 0, lay.s.xs[0], lay.s.xs[1], t),
                ops::zero_grads(&lay),
                ops::layer_bwd(&lay, 0, lay.s.xs[0], lay.s.dya, lay.s.dyb, t),
            ];
            compare(&ctx, &lay.sizes, lay.n_persist, &init, &progs, 2e-3, &format!("layer program {name}")).unwrap();
        }
    }

    /// The whole batch on the GPU (`GpuBackend`) against `batch_grad` of the CPU trainer on the tiny two-layer model.
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_batch_matches_the_cpu_trainer() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(ctx) = open() else { return };
        let m = flow_model();
        let ex = flow_examples();
        let refs: Vec<&Example> = ex.iter().collect();
        let cfg = TrainCfg::basic(4, 8.0, head_cfg_model());
        let cancel = AtomicBool::new(false);
        let cx = Cx { par: false };
        let want = batch_grad(cx, &m, &refs, &cfg, &cancel).unwrap();
        let dims = dims_of(&m);
        let t_need = ex.iter().map(|e| e.plan.t_run).max().unwrap_or(1);
        let lay = Layout::new(&dims, m.layers.len(), plan::round_t(t_need));
        let store = ctx.new_store(&lay.sizes, lay.n_persist).unwrap();
        let mut be = GpuBackend::new(ctx, store, false);
        upload_static(&mut be, &lay, &m).unwrap();
        let got = match batch_flow(&mut be, &lay, &m, &refs, &cfg.head, cx, &cancel).unwrap() {
            Outcome::Done(o) => o,
            _ => panic!("the GPU batch did not finish"),
        };
        let e = rel_norm(&got.grad, &want.grad);
        println!("GPU batch: loss {} (CPU {}), gradient relative difference {e}", got.loss, want.loss);
        assert!((got.loss - want.loss).abs() <= 1e-3 * want.loss.abs().max(1e-6));
        assert!(e < 5e-3, "the GPU batch gradient differs from the CPU trainer by {e}");
    }

    /// A short run on a real model file (`BURITI_TEST_MODEL`, a dense Qwen2/Qwen3/Llama GGUF of at most a few hundred MB for a first try, such as the Qwen 2.5 0.5B Q4_0):
    /// one batch of two examples of 48 and 64 tokens (token ids made up from the vocabulary; the answer is the last half), GPU against CPU: gradient distance and times.
    /// Then the same batch by each path of `BURITI_TEST_LORA_MODES` (default `old,new`; also `kernels` and `steps`, the halves of the new path, see `clock.rs`) with
    /// the time breakdown: a first call (upload and kernels), a second one without timers on the card (the number to compare) and a third one with a
    /// timer on every step (the shares; the old path has one timer per layer).
    /// Hard rules of this machine: the file at most 5 GB, no other heavy job, the GPU lock, `night/safe-run.ps1`.
    #[test]
    #[ignore]
    fn a25_loragpu_gpu_real_model_batch_against_the_cpu() {
        let _g = crate::gpu::device::test_gpu_lock();
        let Some(path) = std::env::var("BURITI_TEST_MODEL").ok() else {
            println!("BURITI_TEST_MODEL is not set, test skipped");
            return;
        };
        let g = Gguf::open(std::path::Path::new(&path)).expect("the model opens");
        let m = tmodel_from_gguf(&g, 8, 16.0, 7).expect("the model loads as a trainer model");
        // make the adapter non-trivial so that the gradient of A is not zero
        let mut m = m;
        let mut rng = Rng(0xA25_0400);
        for ll in m.lora.iter_mut() {
            for lo in ll.m.iter_mut().flatten() {
                for v in lo.bt.iter_mut() {
                    *v = rng.f() * 0.02;
                }
            }
        }
        let mut exs: Vec<Example> = Vec::new();
        for &len in &[48usize, 64] {
            let tokens: Vec<u32> = (0..len).map(|i| ((i * 37 + 11) % 5000) as u32).collect();
            let targets: Vec<usize> = (len / 2..len).collect();
            let plan = loss_plan(&tokens, &targets, 0);
            exs.push(Example { tokens, counted: targets.len(), plan, unterminated: false });
        }
        let refs: Vec<&Example> = exs.iter().collect();
        let cfg = TrainCfg::basic(8, 16.0, HeadCfg::standard(m.c.d));
        let cancel = AtomicBool::new(false);
        let cx = Cx { par: true };
        let t0 = Instant::now();
        let want = batch_grad(cx, &m, &refs, &cfg, &cancel).unwrap();
        let t_cpu = t0.elapsed().as_secs_f64();
        println!("CPU batch: {t_cpu:.2} s, loss {}", want.loss);
        set_requested(true);
        let modes = std::env::var("BURITI_TEST_LORA_MODES").unwrap_or_else(|_| "old,new".to_string());
        let mut worst = 0f64;
        for name in modes.split(',').map(str::trim) {
            let env = match name {
                "old" => Some("1"),
                "new" => None,
                other => Some(other),
            };
            let mode = clock::parse_mode(env);
            assert!(name == "new" || mode != clock::NEW, "unknown path '{name}'");
            clock::force_mode(Some(mode));
            for (call, level) in [("first call (upload, kernels)", 0u8), ("second call", 0), ("timed call", 2)] {
                clock::set_level(level);
                let t = Instant::now();
                let got = match try_batch_grad(cx, &m, &refs, &cfg, &cancel) {
                    Outcome::Done(o) => o,
                    _ => panic!("{name}: the GPU path was not used: {}", last_reason()),
                };
                let secs = t.elapsed().as_secs_f64();
                let e = rel_norm(&got.grad, &want.grad);
                worst = worst.max(e);
                println!("[{name}] {call}: {secs:.2} s ({:.2} times the CPU's speed); loss {}; gradient relative difference {e:.2e}", t_cpu / secs, got.loss);
                for l in clock::last().lines() {
                    println!("[{name}]   {l}");
                }
            }
            // the weights of the next path need the video memory of this one
            release();
            crate::gpu::device::flush_shared();
        }
        clock::set_level(255);
        clock::force_mode(None);
        set_requested(false);
        assert!(worst < 5e-3, "the GPU gradient differs from the CPU trainer by {worst}");
    }
}
