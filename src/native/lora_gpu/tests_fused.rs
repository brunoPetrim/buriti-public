//! A70-GPUTRAIN tests of the fused program, the submissions, the choice of the kernels and the time record.
//! 1. NORMAL: the new mirrors against f64, the fused layer and batch against the CPU trainer with the same tolerances as the plain program, the counts of the
//!    study, the pure rules, every shader through naga, and the real shaders on the software adapter when the machine has one.
//! 2. PLANTED: `BURITI_PLANT_A70_GPUTRAIN=1..11` (`fused.rs`), all of them in one test as well.
//! 3. `#[ignore]`, for a real card under the GPU lock: `cargo test a70_gputrain_gpu -- --ignored --nocapture --test-threads=1`, and the measurement
//!    `a25_loragpu_gpu_real_model_batch_against_the_cpu` of `tests.rs`.

use super::fused::{self, chunks, decide, plant70, set_plant70};
use super::ops::{self, Dims, Layout, Op};
use super::*;

fn env70() -> u32 {
    std::env::var("BURITI_PLANT_A70_GPUTRAIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn dist(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length");
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return f64::INFINITY;
        }
        d += (*x as f64 - *y as f64).powi(2);
        n += (*x as f64).powi(2) + (*y as f64).powi(2);
    }
    if n == 0.0 {
        0.0
    } else {
        (d / n).sqrt()
    }
}

fn rnd(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.f()).collect()
}

fn dims70(c: &Cfg, r: usize, scale: f32) -> Dims {
    Dims { d: c.d, nh: c.nh, nkv: c.nkv, hd: c.hd, ff: c.ff, eps: c.eps, rope_norm: c.rope_norm, qk_norm: c.qk_norm, bias: c.bias, r, scale }
}

/// `alpha * A B` in f64 with `A [m, k]` and `B [k, n]` given by functions, added to `base`.
fn product(m: usize, n: usize, k: usize, a: impl Fn(usize, usize) -> f32, b: impl Fn(usize, usize) -> f32, alpha: f64, base: &mut [f64]) {
    for i in 0..m {
        for j in 0..n {
            base[i * n + j] += alpha * (0..k).map(|q| a(i, q) as f64 * b(q, j) as f64).sum::<f64>();
        }
    }
}

fn to32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|x| *x as f32).collect()
}

/// The three new mirrors against f64. More than 64 groups of four for `rank`, so a lane adds twice.
fn chk_mirrors() -> Result<(), String> {
    let mut rng = Rng(0xA70_0001);
    let (t, n, k, r) = (7usize, 20usize, 300usize, 8usize);
    let (x, w, h, bt, bias) = (rnd(&mut rng, t * k), rnd(&mut rng, n * k), rnd(&mut rng, t * r), rnd(&mut rng, r * n), rnd(&mut rng, n));
    for has_bias in [false, true] {
        let mut y = vec![9f32; t * n];
        mirror::proj(&x, &w, &h, &bt, has_bias.then_some(&bias[..]), &mut y, t, n, k, r, 0.75);
        let mut want: Vec<f64> = (0..t * n).map(|i| if has_bias { bias[i % n] as f64 } else { 0.0 }).collect();
        product(t, n, k, |i, q| x[i * k + q], |q, j| w[j * k + q], 1.0, &mut want);
        product(t, n, r, |i, q| h[i * r + q], |q, j| bt[q * n + j], 0.75, &mut want);
        let e = dist(&y, &to32(&want));
        if !(e < 1e-5) {
            return Err(format!("proj (bias {has_bias}): {e}"));
        }
    }
    // backwards: dy [t, n], w [n, k], dx [t, k]
    let (dy, a) = (rnd(&mut rng, t * n), rnd(&mut rng, r * k));
    let dx0 = rnd(&mut rng, t * k);
    for acc in [false, true] {
        let mut dx = dx0.clone();
        mirror::back(&dy, &w, &h, &a, &mut dx, t, k, n, r, acc);
        let mut want: Vec<f64> = dx0.iter().map(|v| if acc { *v as f64 } else { 0.0 }).collect();
        product(t, k, n, |i, q| dy[i * n + q], |q, j| w[q * k + j], 1.0, &mut want);
        product(t, k, r, |i, q| h[i * r + q], |q, j| a[q * k + j], 1.0, &mut want);
        let e = dist(&dx, &to32(&want));
        if !(e < 1e-5) {
            return Err(format!("back (acc {acc}): {e}"));
        }
    }
    let mut hh = vec![9f32; t * r];
    mirror::rank(&x, &a, &mut hh, t, r, k, 0.5);
    let mut want = vec![0f64; t * r];
    product(t, r, k, |i, q| x[i * k + q], |q, j| a[j * k + q], 0.5, &mut want);
    let e = dist(&hh, &to32(&want));
    if !(e < 1e-5) {
        return Err(format!("rank: {e}"));
    }
    Ok(())
}

/// One layer, forward then backward, against the CPU trainer in the three shapes (the tolerances of the plain program). The short second forward has to
/// leave the same tape, and leaving out the gradient of the input must not change the gradients of the adapter.
fn chk_layer70() -> Result<(), String> {
    for (name, c) in tiny_cfgs() {
        let (t, r) = (9usize, 4usize);
        let s = synth(&c, t, r, 0xA70_0100);
        let lay = Layout::with_program(&dims70(&c, r, s.scale), 1, t, true);
        let mut be = MirrorBackend::new(&lay.sizes);
        upload_layer(&mut be, &lay, 0, &s.w)?;
        upload_layer_lora(&mut be, &lay, 0, &s.lo)?;
        be.upload(lay.s.cs, &cs_flat(&c, t))?;
        be.upload(lay.s.xs[0], &s.x0)?;
        let (y_cpu, tp) = super::layer_fwd(Cx { par: false }, &c, &s.w, Some(&s.lo), s.scale, &s.x0, t, &s.cs);
        be.run(&fused::layer_fwd(&lay, 0, lay.s.xs[0], Some(lay.s.xs[1]), t))?;
        let e = dist(&be.read(lay.s.xs[1], t * c.d)?, &y_cpu);
        if !(e < 2e-4) {
            return Err(format!("{name}: the forward differs from the CPU trainer by {e}"));
        }
        // the second forward: no output, the same tape
        be.upload(lay.s.a, &vec![7f32; t * c.ff])?;
        be.upload(lay.s.hs[6], &vec![7f32; t * r])?;
        be.run(&fused::layer_fwd(&lay, 0, lay.s.xs[0], None, t))?;
        be.clear(&lay.grads())?;
        be.upload(lay.s.dya, &s.dy)?;
        be.run(&fused::layer_bwd(&lay, 0, lay.s.xs[0], lay.s.dya, Some(lay.s.dyb), t))?;
        let mut gr = s.lo.zeros_like();
        let dx_cpu = super::layer_bwd(Cx { par: false }, &c, &s.w, Some(&s.lo), s.scale, &tp, &s.dy, t, &s.cs, &mut gr, 0);
        let e = dist(&be.read(lay.s.dyb, t * c.d)?, &dx_cpu);
        if !(e < 5e-4) {
            return Err(format!("{name}: the gradient of the layer input differs from the CPU trainer by {e}"));
        }
        let with_dx = be.read_many(&lay.grads())?;
        let mut want: Vec<f32> = Vec::new();
        for i in 0..7 {
            let g = gr.g[i].as_ref().ok_or("gradient")?;
            want.extend(&g.da);
            want.extend(&g.dbt);
        }
        let mut at = 0;
        for (k, (_, n)) in lay.grads().into_iter().enumerate() {
            let e = dist(&with_dx[at..at + n], &want[at..at + n]);
            if !(e < 5e-4) {
                return Err(format!("{name}: LoRA gradient {k} differs by {e}"));
            }
            at += n;
        }
        be.clear(&lay.grads())?;
        be.run(&fused::layer_bwd(&lay, 0, lay.s.xs[0], lay.s.dya, None, t))?;
        if be.read_many(&lay.grads())? != with_dx {
            return Err(format!("{name}: the gradients change when the gradient of the input is left out"));
        }
    }
    Ok(())
}

/// A model of `nl` layers with a biased Qwen2 shape and an adapter that is not zero.
fn model70(nl: usize) -> TModel<'static> {
    let c = tiny(false, true, false);
    let mut m = tmodel_from_tiny(tiny_model(&c, nl, 40, 4, 0xA70_0200));
    let mut rng = Rng(0xA70_0201);
    for lo in m.lora.iter_mut().flat_map(|l| l.m.iter_mut().flatten()) {
        lo.bt.iter_mut().for_each(|v| *v = rng.f() * 0.3);
    }
    m
}

fn examples70() -> Vec<Example> {
    [TOK.to_vec(), vec![30, 33, 15, 16, 32, 34, 30, 31, 17, 18, 19, 32, 34, 30, 31], vec![30, 33, 20, 32, 34, 30, 31, 21, 22, 32, 34]]
        .iter()
        .filter_map(|s| make_example(s, &chatml_markers(), 64, 40, 0).expect("tokens inside the vocabulary"))
        .collect()
}

/// The whole batch of three examples on three layers (a last, a middle and a first one) against `batch_grad`.
fn chk_flow70() -> Result<(), String> {
    let m = model70(3);
    let ex = examples70();
    if ex.len() < 2 {
        return Err("too few examples".into());
    }
    let refs: Vec<&Example> = ex.iter().collect();
    let cfg = TrainCfg::basic(4, 8.0, head_cfg_model());
    let cancel = AtomicBool::new(false);
    let cx = Cx { par: false };
    let want = batch_grad(cx, &m, &refs, &cfg, &cancel).ok_or("the CPU batch was cancelled")?;
    let t_need = ex.iter().map(|e| e.plan.t_run).max().unwrap_or(1);
    let lay = Layout::with_program(&dims_of(&m), m.layers.len(), plan::round_t(t_need), true);
    let mut be = MirrorBackend::new(&lay.sizes);
    upload_static(&mut be, &lay, &m)?;
    // twice: what the first batch leaves in the buffers must not matter
    for round in 0..2 {
        let got = match batch_flow(&mut be, &lay, &m, &refs, &cfg.head, cx, &cancel)? {
            Outcome::Done(o) => o,
            _ => return Err("the flow did not finish".into()),
        };
        if !((got.loss - want.loss).abs() <= 1e-4 * want.loss.abs().max(1e-6)) {
            return Err(format!("round {round}: the loss is {} instead of {}", got.loss, want.loss));
        }
        let e = dist(&got.grad, &want.grad);
        if !(e < 1e-3) {
            return Err(format!("round {round}: the gradient differs from the CPU trainer by {e}"));
        }
    }
    Ok(())
}

/// The Qwen 2.5 0.5B shape as the study counted it.
fn q05() -> Dims {
    Dims { d: 896, nh: 14, nkv: 2, hd: 64, ff: 4864, eps: 1e-6, rope_norm: false, qk_norm: false, bias: true, r: 8, scale: 2.0 }
}

/// The counts of the study (124 steps per layer before) and the counts that `fused.rs` promises.
fn chk_counts() -> Result<(), String> {
    let nl = 4;
    let old = Layout::new(&q05(), nl, 64);
    let new = Layout::with_program(&q05(), nl, 64, true);
    let count = |lay: &Layout| -> (usize, usize) { (ops::forward_program(lay, 64).concat().len(), ops::backward_program(lay, 64).concat().len()) };
    let (f0, b0) = count(&old);
    if (f0, b0) != (nl * 34, nl * 90) {
        return Err(format!("the plain program has {f0} + {b0} steps"));
    }
    let (f1, b1) = count(&new);
    // the last layer has no second forward (20), the first one no gradient of its input (5)
    if (f1, b1) != (nl * 22, nl * 58 - 20 - 5) {
        return Err(format!("the fused program has {f1} + {b1} steps"));
    }
    let macs = |lay: &Layout| -> u64 { ops::forward_program(lay, 64).concat().iter().chain(&ops::backward_program(lay, 64).concat()).map(Op::cost).sum() };
    if macs(&new) >= macs(&old) {
        return Err("the fused program does not save work".into());
    }
    Ok(())
}

/// Submissions: every step once and in order, inside the limit unless alone, and many layers together when they are cheap.
fn chk_chunks() -> Result<(), String> {
    let lay = Layout::with_program(&q05(), 24, 1024, true);
    for t in [64usize, 1024] {
        let all = ops::backward_program(&lay, t).concat();
        let limit = fused::MAX_COST;
        let parts = chunks(&all, limit);
        let mut next = 0;
        for p in &parts {
            if p.start != next || p.end <= p.start {
                return Err(format!("t {t}: a gap or an empty part at {next}"));
            }
            next = p.end;
            let cost: u64 = all[p.clone()].iter().map(Op::cost).sum();
            if cost > limit && p.len() > 1 {
                return Err(format!("t {t}: a submission of {} steps costs {cost}", p.len()));
            }
        }
        if next != all.len() {
            return Err(format!("t {t}: {} of {} steps", next, all.len()));
        }
        if t == 64 && parts.len() > 24 {
            return Err(format!("{} submissions for a short pass", parts.len()));
        }
    }
    let many = vec![Op::Add3 { a: 0, b: 1, c: 2, n: 1 }; 2 * fused::MAX_STEPS + 1];
    if chunks(&many, u64::MAX).len() != 3 || !chunks(&[], 1).is_empty() {
        return Err("the limit of steps".into());
    }
    Ok(())
}

fn chk_rules() -> Result<(), String> {
    let ok = |c: bool, what: &str| if c { Ok(()) } else { Err(what.to_string()) };
    let plain = [6.0, 7.0];
    ok(decide(plain, &[Some([2.0, 3.0]), Some([1.0, 4.0])], 0.03) == Some([1, 0]), "the fastest of each direction")?;
    ok(decide(plain, &[None, Some([1.0, 1.0])], 0.03) == Some([1, 1]), "a refused variant is skipped")?;
    ok(decide(plain, &[Some([6.0, 6.9])], 0.03).is_none(), "one percent is noise")?;
    ok(decide(plain, &[Some([9.0, 9.0])], 0.03).is_none(), "a slower program never wins")?;
    ok(decide(plain, &[None, None], 0.03).is_none() && decide(plain, &[], 0.03).is_none(), "nothing to choose from")?;
    ok(decide([0.0, 7.0], &[Some([1.0, 1.0])], 0.03).is_none() && decide(plain, &[Some([f64::NAN, 1.0])], 0.03).is_none(), "a time that is no time")?;
    // sizes
    ok(fused::fusable(&q05()).is_ok(), "the 0.5B shape")?;
    ok(fused::fusable(&Dims { r: 6, ..q05() }).is_err_and(|e| e.contains("rank")), "a rank of 6")?;
    ok(fused::fusable(&Dims { ff: 4866, ..q05() }).is_err(), "an odd width")?;
    // kept bind groups
    let lay = Layout::with_program(&q05(), 2, 64, true);
    let sig = |li: usize, t: usize| fused::signature(&fused::layer_fwd(&lay, li, lay.s.xs[li], None, t));
    ok(fused::same_program(&sig(0, 64), &sig(0, 33)), "another length keeps the bind groups")?;
    ok(!fused::same_program(&sig(0, 64), &sig(1, 64)), "another layer has other buffers")?;
    // architectures the program does not compute
    let base = tiny(false, false, true);
    ok(covered(&base).is_ok(), "a plain llama")?;
    for x in [
        ArchX { gelu: true, ..Default::default() },
        ArchX { post_norms: true, ..Default::default() },
        ArchX { embed_scale: 4.0, ..Default::default() },
        ArchX { residual_scale: 0.22, ..Default::default() },
        ArchX { logit_scale: 3.0, ..Default::default() },
        ArchX { att_scale: 0.1, ..Default::default() },
        ArchX { window: 5, swa_all: true, ..Default::default() },
        ArchX { nope_every: 4, ..Default::default() },
        ArchX { n_rot: 4, ..Default::default() },
        ArchX { fused_qkv: true, ..Default::default() },
    ] {
        let c = Cfg { x, ..base.clone() };
        ok(covered(&c).is_err(), &format!("accepted: {:?}", c.x))?;
    }
    Ok(())
}

fn chk_all70() -> Result<(), String> {
    chk_mirrors()?;
    chk_layer70()?;
    chk_flow70()?;
    chk_counts()?;
    chk_chunks()?;
    chk_rules()
}

fn run70(f: fn() -> Result<(), String>) {
    set_plant70(env70());
    let r = f();
    set_plant70(0);
    if let Err(e) = r {
        panic!("{e} (plant {})", env70());
    }
}

#[test]
fn a70_gputrain_mirrors_match_f64() {
    run70(chk_mirrors);
}

#[test]
fn a70_gputrain_layer_matches_the_cpu_layer() {
    run70(chk_layer70);
}

#[test]
fn a70_gputrain_batch_matches_batch_grad() {
    run70(chk_flow70);
}

#[test]
fn a70_gputrain_counts_are_the_ones_of_the_study() {
    run70(chk_counts);
}

#[test]
fn a70_gputrain_submissions_are_bounded() {
    run70(chk_chunks);
}

#[test]
fn a70_gputrain_rules() {
    run70(chk_rules);
}

#[test]
fn a70_gputrain_planted_bugs_are_caught() {
    set_plant70(0);
    assert!(!plant70(1));
    chk_all70().expect("the checks pass without a planted bug");
    let missed: Vec<u32> = (1..=11u32)
        .filter(|&p| {
            set_plant70(p);
            chk_all70().is_ok()
        })
        .collect();
    set_plant70(0);
    assert!(missed.is_empty(), "planted bugs NOT caught: {missed:?}");
}

#[test]
fn a70_gputrain_modes_and_time_lines() {
    use super::clock::{parse_mode, Mode, Times, NEW, OLD};
    assert_eq!((parse_mode(None), parse_mode(Some("0")), parse_mode(Some(" 1 "))), (NEW, NEW, OLD));
    assert_eq!(parse_mode(Some("kernels")), Mode { fused: false, queued: true });
    assert_eq!(parse_mode(Some("steps")), Mode { fused: true, queued: false });
    let mut t = Times { total: 10.0, upload: 1.0, encode: 0.5, wait: 5.0, head: 2.0, gpu: 4.0, ..Default::default() };
    t.kernels.insert("proj", (1.0, 7));
    t.kernels.insert("back", (3.0, 6));
    let l = t.lines();
    assert!(l[0].contains("head on the CPU 2.00") && l[0].contains("other 1.50"), "{l:?}");
    assert!(l[2].contains("back") && l[2].contains("75.0%") && l[3].contains("proj") && l[3].contains("7 steps"), "{l:?}");
    assert!(Times::default().lines()[1].contains("not timed"));
}

/// The rule of D517 for the shaders of this folder: a vector in shared memory is only written whole.
#[test]
fn a70_gputrain_shared_vectors_are_written_whole() {
    for v in fused::VARIANTS {
        for (name, src) in [("proj", fused::proj_wgsl(v)), ("back", fused::back_wgsl(v)), ("rank", include_str!("shaders/rank.wgsl").to_string())] {
            assert!(!src.contains('\r') && !src.contains("@STEP@"), "{name} {v}");
            let shared: Vec<&str> = src.lines().filter_map(|l| l.strip_prefix("var<workgroup> ")?.split(':').next()).collect();
            assert!(!shared.is_empty(), "{name}");
            for l in src.lines().map(str::trim) {
                let Some((left, _)) = l.split_once(" = ") else { continue };
                if shared.iter().any(|s| left.starts_with(&format!("{s}["))) {
                    assert!(left.ends_with(']') && !left.contains("]["), "{name} {v}: {l}");
                }
            }
        }
    }
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use crate::gpu::device::{test_gpu_lock, GpuDevice};
    use crate::gpu::select::AdapterSelector;
    use crate::native::lora_p0::lora_p1::lora_train::lora_gpu::gpu_exec::{GpuCtx, FUSED_SHADERS, SHADERS};
    use crate::native::lora_p0::lora_p1::lora_train::lora_gpu::pick;
    use std::sync::Arc;

    fn validate(what: &str, src: &str) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src)));
        // the pipeline layout is made from the bindings the shader uses, so each declared one has to be used
        let ep = info.get_entry_point(0);
        for (h, var) in module.global_variables.iter() {
            assert!(var.binding.is_none() || !ep[h].is_empty(), "{what}: a binding is declared and never used");
        }
    }

    /// Every shader of the trainer, old and new, through the compiler inside wgpu.
    #[test]
    fn a70_gputrain_every_shader_is_valid() {
        for (name, src) in SHADERS.iter().chain(&FUSED_SHADERS) {
            validate(name, src);
        }
        for v in fused::VARIANTS {
            validate(&format!("proj {v}"), &fused::proj_wgsl(v));
            validate(&format!("back {v}"), &fused::back_wgsl(v));
        }
    }

    fn software() -> Option<Arc<GpuDevice>> {
        match GpuDevice::open(&AdapterSelector::Software) {
            Ok(d) => Some(Arc::new(d)),
            Err(e) => {
                println!("SKIP: no software adapter: {e}");
                None
            }
        }
    }

    /// The real shaders against the mirrors on the software adapter (WARP or lavapipe), both variants.
    #[test]
    fn a70_gputrain_software_adapter_proves_the_kernels() {
        let _g = test_gpu_lock();
        let Some(dev) = software() else { return };
        let mut ctx = GpuCtx::with_device(dev).expect("the plain kernels compile");
        for v in fused::VARIANTS {
            ctx.set_fused(v, v).unwrap();
            pick::prove(&ctx).unwrap_or_else(|e| panic!("{v}: {e}"));
        }
    }

    fn real() -> Option<GpuCtx> {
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

    /// On a real card: the proof of both variants, then the same proof with one defect in a shader at a time, which it has to refuse.
    #[test]
    #[ignore]
    fn a70_gputrain_gpu_proof_and_planted_shader_bugs() {
        let _g = test_gpu_lock();
        let Some(mut ctx) = real() else { return };
        for v in fused::VARIANTS {
            ctx.set_fused(v, v).unwrap();
            pick::prove(&ctx).unwrap_or_else(|e| panic!("{v}: {e}"));
            println!("{v}: proved");
        }
        let rank = include_str!("shaders/rank.wgsl").to_string();
        let grad = include_str!("shaders/grad.wgsl").to_string();
        let (proj, back) = (fused::proj_wgsl("flat"), fused::back_wgsl("flat"));
        let bugs: [(&'static str, &String, &str, &str); 10] = [
            ("proj", &proj, "k0 < kk; k0 = k0 + 16u", "k0 + 16u < kk; k0 = k0 + 16u"),
            ("proj", &proj, "xt[kg * 64u + sr] = xv;", "xt[kg * 64u + (sr ^ 1u)] = xv;"),
            ("proj", &proj, "v = v + bias[oq];", "v = v + bias[lid.y];"),
            ("proj", &proj, "v = v + scale * low[j];", "v = v + low[j];"),
            ("back", &back, "k0 < kk; k0 = k0 + 16u", "k0 + 16u < kk; k0 = k0 + 16u"),
            ("back", &back, "a3 = a3 + dk.w * wk;\n        }\n        workgroupBarrier();", "a3 = a3 + dk.z * wk;\n        }\n        workgroupBarrier();"),
            ("back", &back, "dx[i] = dx[i] + acc[j];", "dx[i] = acc[j];"),
            ("rank", &rank, "var s = 32u;", "var s = 16u;"),
            ("rank", &rank, "if (lid.x < 4u &&", "if (lid.x < 3u &&"),
            ("grad", &grad, "s2 = s2 + hv.z * dv;", "s2 = s2 + hv.y * dv;"),
        ];
        for (i, (name, src, from, to)) in bugs.into_iter().enumerate() {
            assert_eq!(src.matches(from).count(), 1, "bug {i}: the text to replace");
            ctx.set_fused("flat", "flat").unwrap();
            ctx.set_kernel(name, &format!("bug{i}"), &src.replace(from, to)).unwrap();
            let e = pick::prove(&ctx).expect_err(&format!("the shader bug {i} ({name}: {to}) was not noticed"));
            println!("shader bug {i} ({name}): {e}");
        }
    }

    /// The whole batch on the card with the new path (fused program, submissions without waits) against the CPU trainer, twice, with the timers on, and
    /// then with the plain program through the same queue.
    #[test]
    #[ignore]
    fn a70_gputrain_gpu_batch_matches_the_cpu_trainer() {
        let _g = test_gpu_lock();
        let m = model70(3);
        let ex = examples70();
        let refs: Vec<&Example> = ex.iter().collect();
        let cfg = TrainCfg::basic(4, 8.0, head_cfg_model());
        let cancel = AtomicBool::new(false);
        let cx = Cx { par: false };
        let want = batch_grad(cx, &m, &refs, &cfg, &cancel).unwrap();
        let t_need = ex.iter().map(|e| e.plan.t_run).max().unwrap_or(1);
        for (fused, level) in [(true, 0u8), (true, 2), (false, 1)] {
            let Some(mut ctx) = real() else { return };
            ctx.set_fused("tile", "flat").unwrap();
            let lay = Layout::with_program(&dims_of(&m), m.layers.len(), plan::round_t(t_need), fused);
            let store = ctx.new_store(&lay.sizes, lay.n_persist).unwrap();
            let mut be = GpuBackend::new(ctx, store, true);
            upload_static(&mut be, &lay, &m).unwrap();
            clock::set_level(level);
            for round in 0..2 {
                let got = match batch_flow(&mut be, &lay, &m, &refs, &cfg.head, cx, &cancel).unwrap() {
                    Outcome::Done(o) => o,
                    _ => panic!("the GPU batch did not finish"),
                };
                let e = dist(&got.grad, &want.grad);
                println!("fused {fused}, timers {level}, round {round}: loss {} (CPU {}), gradient difference {e}", got.loss, want.loss);
                assert!((got.loss - want.loss).abs() <= 1e-3 * want.loss.abs().max(1e-6));
                assert!(e < 5e-3, "the gradient differs from the CPU trainer by {e}");
            }
            clock::set_level(255);
        }
    }
}
