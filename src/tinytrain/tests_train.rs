//! The run as a whole: a tiny model must learn 20 short sentences by heart (the overfit test of the roadmap), and the same seed
//! must give the same bits with rayon or without, on any number of threads. No planted defect is tied to this file (it is the slow
//! one; the plant runner uses `tests_blocks`, `tests_model` and `tests_optim`).

use super::model::{Example, TinyConfig, TinyModel};
use super::optim::{StepLog, TrainCfg, Trainer};
use super::tests_model::grad_cfg;

/// Twenty short sentences. Every one starts with a different letter, so after its first byte the rest of a sentence is determined:
/// the smallest possible loss is zero.
const SENTENCES: [&str; 20] = [
    "a cat sat.",
    "big dogs run.",
    "cold wind.",
    "do not wait.",
    "every day.",
    "fish swim.",
    "go home now.",
    "he reads.",
    "it rains.",
    "just one.",
    "keep it.",
    "little by.",
    "my tea.",
    "no one knows.",
    "open doors.",
    "please sit.",
    "quiet night.",
    "red sky.",
    "she sings.",
    "time goes.",
];

/// The model of the overfit test: 2 layers (one dense, one MoE with 4 routed experts, 2 used, and 1 shared), hidden 48, 4 heads,
/// the 128 ASCII codes as vocabulary. About 70 thousand parameters.
fn overfit_cfg() -> TinyConfig {
    TinyConfig {
        n_vocab: 128,
        n_ctx: 16,
        n_layer: 2,
        n_dense: 1,
        n_embd: 48,
        n_head: 4,
        qk_nope: 8,
        qk_rope: 8,
        v_head: 12,
        kv_rank: 16,
        q_rank: 0,
        n_ff: 96,
        n_expert: 4,
        n_expert_used: 2,
        n_shared: 1,
        n_ff_exp: 48,
        moe_norm: false,
        moe_scale: 1.0,
        tied: true,
        eps: 1e-6,
        rope_base: 10000.0,
    }
}

fn env_num<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The overfit test. The bound: the mean loss per byte must fall under 0.1 nat (it starts near ln 128 = 4.85) within 800 steps of
/// the whole set as one batch.
///
/// Cost, by arithmetic (NOT measured: this test was written without being run). One token costs about 58 thousand multiply-adds
/// forward (two attentions of about 8 thousand each, the dense FFN 14 thousand, the MoE 21 thousand, the output matrix 6 thousand)
/// and about twice that backward: close to 0.2 million per token and step. The 20 sentences have 184 targets: about 35 million
/// multiply-adds per step. At 1 GFLOP/s per core, a careful figure for rows this short, a step takes about 0.07 s on one core
/// and the 800 steps just under a minute; with the 4 gradient slots on 2 cores about half of that. The test stops as soon as the loss of a step is under half the bound.
///
/// If it fails for lack of steps and not for a defect (the printed curve still falls), `BURITI_TT_OVERFIT_STEPS` and
/// `BURITI_TT_OVERFIT_LR` change the two numbers from the built test executable, with no new build.
#[test]
fn a72_tt_overfit_learns_twenty_sentences_by_heart() {
    const BOUND: f64 = 0.1;
    let steps: u64 = env_num("BURITI_TT_OVERFIT_STEPS", 800);
    let lr: f32 = env_num("BURITI_TT_OVERFIT_LR", 5e-3);
    let data: Vec<Example> = SENTENCES.iter().map(|s| Example::next_token(&s.bytes().map(|b| b as u32).collect::<Vec<u32>>())).collect();
    let firsts: std::collections::HashSet<u8> = SENTENCES.iter().map(|s| s.as_bytes()[0]).collect();
    assert_eq!(firsts.len(), 20, "every sentence must start with a different byte");
    let cfg = TrainCfg { lr, min_lr_ratio: 0.1, warmup_steps: 20, total_steps: steps, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, clip_norm: 1.0, accum: 1, grad_slots: 4, par: true };
    let model = TinyModel::init(overfit_cfg(), 0xA72).unwrap();
    eprintln!("  overfit: {} parameters, {} targets per step", model.p.len(), data.iter().map(Example::counted).sum::<usize>());
    let mut tr = Trainer::new(model, cfg).unwrap();
    let t0 = std::time::Instant::now();
    let mut first: Option<StepLog> = None;
    let mut last: Option<StepLog> = None;
    while !tr.done() {
        let log = tr.micro_step(&data).unwrap().expect("accum 1");
        if log.step == 1 || log.step % 25 == 0 {
            eprintln!("  step {:4}  loss {:.4}  grad norm {:.3}  lr {:.5}  {:.1} s", log.step, log.loss, log.grad_norm, log.lr, t0.elapsed().as_secs_f64());
        }
        if first.is_none() {
            first = Some(log.clone());
        }
        // stop at half the bound: the loss printed by a step is the one BEFORE its update, and one more update may move it a little
        let under = log.loss < 0.5 * BOUND;
        last = Some(log);
        if under {
            break;
        }
    }
    let (first, last) = (first.unwrap(), last.unwrap());
    let end = tr.model.mean_loss(&data);
    eprintln!("  overfit: loss {:.4} at step 1, {:.4} after {} steps ({:.1} s)", first.loss, end, last.step, t0.elapsed().as_secs_f64());
    // a new model knows nothing: its loss is near ln(128) = 4.85
    assert!(first.loss > 4.0 && first.loss < 6.0, "the loss of a new model is {}, expected about 4.85", first.loss);
    assert!(end < BOUND, "after {} steps the loss is {end}, the bound is {BOUND}", last.step);
    // the loss and the forward agree: a byte whose most likely prediction is wrong costs at least ln 2 = 0.69 nat, so a mean under 0.1
    // over 184 bytes leaves room for 26 such bytes at the very most (in practice none)
    let mut wrong = 0;
    for ex in &data {
        let tape = tr.model.forward(&ex.tokens);
        for (i, &tg) in ex.targets.iter().enumerate() {
            let row = &tape.logits[i * 128..(i + 1) * 128];
            let best = (0..128).fold(0usize, |b, j| if row[j] > row[b] { j } else { b });
            wrong += (best != tg as usize) as usize;
        }
    }
    eprintln!("  overfit: {wrong} of 184 bytes are not the most likely prediction");
    assert!(wrong <= 26, "{wrong} bytes are predicted wrong, which a mean loss under {BOUND} does not allow");
}

fn sentences_batch() -> Vec<Example> {
    vec![
        Example::next_token(&[1, 4, 2, 9, 3]),
        Example::next_token(&[5, 5, 0, 8]),
        Example::next_token(&[2, 6, 6, 1, 0, 7]),
        Example::next_token(&[10, 3, 3, 4]),
        Example::next_token(&[0, 1, 2, 3, 4, 5, 6]),
    ]
}

/// Six steps of a small run; everything that must be equal between two runs.
fn short_run(seed: u64, par: bool, slots: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<StepLog>) {
    let cfg = TrainCfg { lr: 0.01, min_lr_ratio: 0.1, warmup_steps: 2, total_steps: 6, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.05, clip_norm: 0.5, accum: 1, grad_slots: slots, par };
    let mut tr = Trainer::new(TinyModel::init(grad_cfg(3, true, false), seed).unwrap(), cfg).unwrap();
    let batch = sentences_batch();
    let mut logs = Vec::new();
    while !tr.done() {
        logs.push(tr.micro_step(&batch).unwrap().expect("accum 1"));
    }
    fn b(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
    (b(&tr.model.p), b(&tr.adam.m), b(&tr.adam.v), logs)
}

#[test]
fn a72_tt_same_seed_same_bits_with_rayon_or_without() {
    let plain = short_run(11, false, 4);
    assert_eq!(plain.3.len(), 6);
    assert!(plain == short_run(11, false, 4), "two runs of the same seed differ");
    assert!(plain == short_run(11, true, 4), "the run on the rayon pool differs from the run without it");
    for threads in [1usize, 2, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a local rayon pool");
        let on_pool = pool.install(|| short_run(11, true, 4));
        assert!(plain == on_pool, "the run on a pool of {threads} thread(s) differs");
    }
    assert!(plain.0 != short_run(12, false, 4).0, "another seed must give other weights");
    // another number of gradient slots is another order of the same sum: the same run up to rounding, not the same bits
    let one_slot = short_run(11, false, 1);
    for (a, b) in plain.3.iter().zip(&one_slot.3) {
        assert!((a.loss - b.loss).abs() < 1e-3, "the loss with 4 slots {} and with 1 slot {} are not the same run", a.loss, b.loss);
    }
}
