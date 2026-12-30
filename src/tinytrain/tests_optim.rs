//! The optimizer and the state of a run: AdamW against a step computed by hand and an f64 reference, the decay mask, the schedule,
//! the clip, gradient accumulation and the checkpoint (bit-identical continuation, damage, truncation). Planted defects 20 to 30 of
//! `BURITI_PLANT_A72_TT` fail here.

use super::model::{batch_grad, Example, Init, Slot, TinyConfig, TinyModel};
use super::optim::*;
use super::tests_model::grad_cfg;
use super::Span;

fn slot(name: &str, off: usize, len: usize, decay: bool) -> Slot {
    Slot { name: name.to_string(), dims: vec![len], span: Span { off, rows: 1, cols: len }, decay, init: Init::One }
}

fn hp(total: u64) -> TrainCfg {
    TrainCfg { lr: 0.1, min_lr_ratio: 0.1, warmup_steps: 4, total_steps: total, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.1, clip_norm: 1.0, accum: 1, grad_slots: 2, par: false }
}

#[test]
fn a72_tt_adamw_matches_a_step_by_hand_and_an_f64_reference() {
    let c = hp(100);
    // two tensors: the first decays, the second (a norm) does not
    let slots = [slot("matrix", 0, 2, true), slot("norm", 2, 2, false)];
    let mut p = vec![2.0f32, -1.0, 0.5, 3.0];
    let g = [0.5f32, -0.25, 0.0, 1.0];
    let mut st = Adam::new(4);
    adamw_step(&mut p, &g, &mut st, &slots, &c, 0.1);
    // step 1: m_hat = g and v_hat = g^2, so the update is lr * (sign(g) + wd * p) where the tensor decays, lr * sign(g) where it does not
    let expect = [2.0 - 0.1 * (1.0 + 0.1 * 2.0), -1.0 - 0.1 * (-1.0 + 0.1 * -1.0), 0.5, 3.0 - 0.1];
    for i in 0..4 {
        assert!((p[i] as f64 - expect[i]).abs() < 1e-6, "parameter {i} after one step: {} expected {}", p[i], expect[i]);
    }
    assert!(p[2] == 0.5, "a norm weight with a zero gradient must not move (no decay there): {}", p[2]);
    assert_eq!(st.step, 1);

    // six steps against the textbook recurrences in f64
    let mut p32 = vec![2.0f32, -1.0, 0.5, 3.0];
    let mut p64 = [2.0f64, -1.0, 0.5, 3.0];
    let (mut m64, mut v64) = ([0f64; 4], [0f64; 4]);
    let mut st = Adam::new(4);
    let (b1, b2) = (c.beta1 as f64, c.beta2 as f64);
    for t in 1..=6i32 {
        let g: Vec<f32> = (0..4).map(|i| ((i as f32 + 1.0) * 0.3 * t as f32).sin()).collect();
        let lr = 0.05f32 / t as f32;
        adamw_step(&mut p32, &g, &mut st, &slots, &c, lr);
        for i in 0..4 {
            let gi = g[i] as f64;
            m64[i] = b1 * m64[i] + (1.0 - b1) * gi;
            v64[i] = b2 * v64[i] + (1.0 - b2) * gi * gi;
            let (mh, vh) = (m64[i] / (1.0 - b1.powi(t)), v64[i] / (1.0 - b2.powi(t)));
            let wd = if i < 2 { c.weight_decay as f64 } else { 0.0 };
            p64[i] -= lr as f64 * (mh / (vh.sqrt() + c.eps as f64) + wd * p64[i]);
        }
        for i in 0..4 {
            assert!((p32[i] as f64 - p64[i]).abs() < 1e-5, "step {t}, parameter {i}: {} against the f64 reference {}", p32[i], p64[i]);
        }
    }
    assert_eq!(st.step, 6);
}

#[test]
fn a72_tt_schedule_warms_up_then_follows_the_cosine() {
    let c = hp(12);
    let near = |got: f32, want: f64, what: &str| assert!((got as f64 - want).abs() < 1e-7, "learning rate {what}: {got}, expected {want}");
    near(lr_at(&c, 0), 0.025, "at step 0 (a quarter of the warm-up)");
    near(lr_at(&c, 1), 0.05, "at step 1");
    near(lr_at(&c, 3), 0.1, "at the last warm-up step");
    near(lr_at(&c, 4), 0.1, "at the first step of the cosine");
    near(lr_at(&c, 7), 0.01 + 0.09 * 0.5 * (1.0 + (std::f64::consts::PI * 3.0 / 7.0).cos()), "at step 7");
    near(lr_at(&c, 11), 0.01, "at the last step");
    near(lr_at(&c, 50), 0.01, "after the end");
    for s in 4..11 {
        assert!(lr_at(&c, s + 1) < lr_at(&c, s), "the cosine does not fall at step {s}");
    }
    let no_warmup = TrainCfg { warmup_steps: 0, ..hp(12) };
    near(lr_at(&no_warmup, 0), 0.1, "at step 0 without warm-up");
    near(lr_at(&no_warmup, 11), 0.01, "at the last step without warm-up");
}

#[test]
fn a72_tt_clip_scales_to_the_global_norm() {
    let mut g = vec![3.0f32, 4.0];
    let before = clip_global_norm(&mut g, 1.0);
    assert!((before - 5.0).abs() < 1e-12, "the norm before the clip is {before}, expected 5");
    let after = ((g[0] as f64).powi(2) + (g[1] as f64).powi(2)).sqrt();
    assert!((after - 1.0).abs() < 1e-5, "after a clip to 1.0 the norm is {after}");
    assert!((g[0] / g[1] - 0.75).abs() < 1e-6, "the clip must keep the direction");
    let mut small = vec![0.3f32, -0.4];
    assert!((clip_global_norm(&mut small, 1.0) - 0.5).abs() < 1e-7 && small == vec![0.3f32, -0.4], "a gradient under the limit must not change");
    let mut off = vec![3.0f32, 4.0];
    clip_global_norm(&mut off, 0.0);
    assert_eq!(off, vec![3.0f32, 4.0], "a limit of 0 only measures");
}

fn data() -> Vec<Vec<Example>> {
    vec![
        vec![Example::next_token(&[1, 4, 2, 9, 3]), Example::next_token(&[5, 5, 0, 8]), Example::next_token(&[2, 6, 6, 1, 0, 7])],
        vec![Example::next_token(&[10, 3, 3, 4]), Example::next_token(&[0, 1, 2, 3, 4, 5, 6])],
        vec![Example::next_token(&[7, 7, 8]), Example::next_token(&[9, 1, 9, 1, 9]), Example::next_token(&[4, 0, 4, 2])],
    ]
}

fn small_model(seed: u64) -> TinyModel<f32> {
    TinyModel::init(grad_cfg(3, true, false), seed).expect("the test shape is valid")
}

fn run_cfg(total: u64, accum: usize) -> TrainCfg {
    TrainCfg { lr: 0.01, min_lr_ratio: 0.1, warmup_steps: 2, total_steps: total, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.05, clip_norm: 0.5, accum, grad_slots: 2, par: false }
}

fn bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn same_state(a: &Trainer, b: &Trainer) -> bool {
    a.adam.step == b.adam.step && a.data_cursor == b.data_cursor && bits(&a.model.p, &b.model.p) && bits(&a.adam.m, &b.adam.m) && bits(&a.adam.v, &b.adam.v)
}

#[test]
fn a72_tt_accumulated_gradients_are_averaged() {
    let d = data();
    // the same micro-batch twice with accum 2 is the same step as that batch once with accum 1
    let mut one = Trainer::new(small_model(5), run_cfg(4, 1)).unwrap();
    let log1 = one.micro_step(&d[0]).unwrap().expect("accum 1 steps at once");
    let mut two = Trainer::new(small_model(5), run_cfg(4, 2)).unwrap();
    assert!(two.micro_step(&d[0]).unwrap().is_none(), "the first of two micro-batches must not step");
    assert_eq!(two.pending(), 1);
    assert!(two.checkpoint_bytes().is_err(), "no checkpoint in the middle of an accumulation");
    let log2 = two.micro_step(&d[0]).unwrap().expect("the second micro-batch steps");
    assert_eq!(two.pending(), 0);
    assert!(log1.grad_norm > 0.0 && log2.grad_norm.to_bits() == log1.grad_norm.to_bits(), "the mean of twice the same gradient is that gradient: norms {} and {}", log2.grad_norm, log1.grad_norm);
    assert!(log2.loss.to_bits() == log1.loss.to_bits() && log2.tokens == 2 * log1.tokens && log2.step == 1 && log1.step == 1);
    assert!(bits(&one.model.p, &two.model.p), "accum 2 over the same batch must give the weights of accum 1");

    // two different micro-batches: the step uses the mean of the two gradients
    let m = small_model(6);
    let (l_a, g_a, _) = batch_grad(&m, &d[0], 2, false);
    let (l_b, g_b, _) = batch_grad(&m, &d[1], 2, false);
    let mut mean: Vec<f32> = g_a.clone();
    for (x, y) in mean.iter_mut().zip(&g_b) {
        *x += *y;
    }
    for x in mean.iter_mut() {
        *x *= 0.5;
    }
    let norm = clip_global_norm(&mut mean, 0.0);
    let mut tr = Trainer::new(m, run_cfg(4, 2)).unwrap();
    assert!(tr.micro_step(&d[0]).unwrap().is_none());
    let log = tr.micro_step(&d[1]).unwrap().unwrap();
    assert!(log.grad_norm.to_bits() == norm.to_bits(), "the norm of the step {} is not the norm of the mean gradient {norm}", log.grad_norm);
    assert!((log.loss - (l_a + l_b) / 2.0).abs() < 1e-12, "the loss of the step is the mean of the two");
}

#[test]
fn a72_tt_a_step_changes_what_it_must() {
    let d = data();
    let mut tr = Trainer::new(small_model(9), run_cfg(3, 1)).unwrap();
    let before = tr.model.p.clone();
    let l0 = tr.model.mean_loss(&d[0]);
    let log = tr.micro_step(&d[0]).unwrap().unwrap();
    assert!((log.loss - l0).abs() < 1e-5 && log.step == 1 && log.tokens == 12 && (log.lr as f64 - 0.005).abs() < 1e-9, "the log of the first step: {log:?} (loss before {l0})");
    assert!(tr.model.p.iter().zip(&before).any(|(a, b)| a != b), "the weights did not move");
    // bad batches are refused and leave the run as it was
    let state = (tr.model.p.clone(), tr.adam.clone());
    let too_long = Example::next_token(&[1; 10]);
    let bad_token = Example::next_token(&[1, 11, 2]);
    let no_target = Example { tokens: vec![1, 2], targets: vec![super::blocks::IGNORE, super::blocks::IGNORE] };
    let uneven = Example { tokens: vec![1, 2], targets: vec![3] };
    for (what, batch) in [("empty", vec![]), ("too long", vec![too_long]), ("token outside the vocabulary", vec![bad_token]), ("no counted target", vec![no_target]), ("uneven", vec![uneven])] {
        assert!(tr.micro_step(&batch).is_err(), "a batch that is {what} must be refused");
        assert!(bits(&tr.model.p, &state.0) && tr.adam == state.1 && tr.pending() == 0, "a refused batch ({what}) changed the run");
    }
    // the run ends after its last step
    tr.micro_step(&d[1]).unwrap().unwrap();
    assert!(!tr.done());
    tr.micro_step(&d[2]).unwrap().unwrap();
    assert!(tr.done() && tr.micro_step(&d[0]).is_err(), "a finished run must refuse another step");
    assert!(TrainCfg { accum: 0, ..run_cfg(3, 1) }.check().is_err() && TrainCfg { lr: 0.0, ..run_cfg(3, 1) }.check().is_err() && Trainer::new(small_model(9), TrainCfg { total_steps: 0, ..run_cfg(3, 1) }).is_err());
}

fn train(tr: &mut Trainer, d: &[Vec<Example>], steps: usize) -> Vec<StepLog> {
    let mut logs = Vec::new();
    for _ in 0..steps {
        let batch = &d[tr.data_cursor as usize % d.len()];
        logs.push(tr.micro_step(batch).unwrap().expect("accum 1"));
        tr.data_cursor += 1;
    }
    logs
}

#[test]
fn a72_tt_checkpoint_continues_with_the_same_bits() {
    let d = data();
    let (model_cfg, cfg) = (grad_cfg(3, true, false), run_cfg(8, 1));
    // 8 steps in one go
    let mut straight = Trainer::new(small_model(3), cfg.clone()).unwrap();
    let logs = train(&mut straight, &d, 8);
    // 3 steps, a checkpoint, a new run from its bytes, 5 more steps
    let mut first = Trainer::new(small_model(3), cfg.clone()).unwrap();
    train(&mut first, &d, 3);
    let bytes = first.checkpoint_bytes().unwrap();
    let mut second = Trainer::restore(model_cfg.clone(), cfg.clone(), &bytes).unwrap();
    assert!(same_state(&first, &second), "a restored run is not the run that was saved");
    assert_eq!((second.adam.step, second.data_cursor), (3, 3));
    let logs2 = train(&mut second, &d, 5);
    assert!(same_state(&straight, &second), "8 steps in one go and 3 + checkpoint + 5 ended in different bits");
    assert_eq!(&logs[3..], &logs2[..], "the logs of the steps after the checkpoint differ");
    assert!(second.done() && logs.iter().all(|l| l.loss.is_finite() && l.grad_norm > 0.0));

    // through a file, with the temporary file gone afterwards
    let path = std::env::temp_dir().join(format!("buriti-a72-tinytrain-{}.ckpt", std::process::id()));
    let saved = first.save(&path);
    let loaded = Trainer::load(model_cfg.clone(), cfg.clone(), &path);
    let _ = std::fs::remove_file(&path);
    saved.unwrap();
    assert!(same_state(&first, &loaded.unwrap()), "the checkpoint read from a file is not the one written");

    // damage: one flipped bit in the weights
    let mut bad = bytes.clone();
    bad[60] ^= 0x10;
    assert!(Trainer::restore(model_cfg.clone(), cfg.clone(), &bad).is_err(), "a damaged checkpoint was accepted");
    // truncated at every interesting length, and one byte too long: an error, never a panic
    for cut in [0usize, 7, 8, 39, 40, 47, 48, bytes.len() / 2, bytes.len() - 1] {
        assert!(Trainer::restore(model_cfg.clone(), cfg.clone(), &bytes[..cut]).is_err(), "a checkpoint cut at {cut} bytes was accepted");
    }
    let mut long = bytes.clone();
    long.push(0);
    assert!(Trainer::restore(model_cfg.clone(), cfg.clone(), &long).is_err());
    // a parameter count that cannot be true
    let mut huge = bytes.clone();
    huge[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(Trainer::restore(model_cfg.clone(), cfg.clone(), &huge).is_err());
    // not a checkpoint, another run, another model
    let mut magic = bytes.clone();
    magic[0] = b'X';
    assert!(Trainer::restore(model_cfg.clone(), cfg.clone(), &magic).is_err());
    assert!(Trainer::restore(model_cfg.clone(), TrainCfg { lr: 0.02, ..cfg.clone() }, &bytes).is_err(), "a checkpoint of other settings was accepted");
    assert!(Trainer::restore(grad_cfg(3, false, false), cfg.clone(), &bytes).is_err(), "a checkpoint of another model was accepted");
    assert!(Trainer::restore(TinyConfig { moe_scale: 1.25, ..model_cfg.clone() }, cfg.clone(), &bytes).is_err(), "a checkpoint of a model with another routing scale was accepted");
    // `par` is not part of the run's identity: the same bits either way
    assert!(Trainer::restore(model_cfg, TrainCfg { par: true, ..cfg }, &bytes).is_ok());
}
