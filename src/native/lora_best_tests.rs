//! A70-TRAIN (ROADMAP 136): the adapter that is exported is the one of the epoch with the lowest validation loss. Child module of `lora_train`.
//! No model file is needed. Planted bugs: `BURITI_PLANT_A70_TRAIN=<1..5>` (list at `crate::lora_data::a70_plant`; 6 and 7 are caught by the
//! tests of the child process and of the job).

use super::*;
use crate::lora_data::{Example as DataExample, Msg};
use crate::native::model::lora_tests as lt;
use product::{Kept, Params, RunEnd, RunSpec, Update};

/// `n` questions with one answer for all of them. The training set teaches `a...`; the validation set asks the same questions and expects another
/// answer, so what is learned by heart makes the validation loss worse: a run made to overfit.
fn chats(from: usize, n: usize, answer: &str) -> Vec<DataExample> {
    (from..from + n)
        .map(|i| DataExample {
            msgs: vec![
                Msg { role: "system".into(), content: "Be brief.".into() },
                Msg { role: "user".into(), content: format!("Say {i}") },
                Msg { role: "assistant".into(), content: answer.into() },
            ],
        })
        .collect()
}

fn params(epochs: usize, early_stop: usize) -> Params {
    Params { rank: 4, alpha: 8.0, lr: 2e-2, epochs, ctx: 96, batch: 2, seed: 3, early_stop }
}

fn spec(base: &Path, f: &lt::Files, tag: &str, epochs: usize, early_stop: usize) -> RunSpec {
    RunSpec {
        model_path: base.to_path_buf(),
        train: chats(0, 6, "aaaaaaaa"),
        valid: chats(0, 2, "zzzzzzzz"),
        params: params(epochs, early_stop),
        ckpt_path: f.path(&format!("{tag}.ckpt")),
        ckpt_every: 2,
        ckpt_layers: false,
        out_dir: f.path(tag),
    }
}

fn base(f: &lt::Files) -> std::path::PathBuf {
    let p = f.path("base.gguf");
    lt::write_base(&lt::base_weights("qwen2", 11), lt::F32, "qwen2", &p);
    p
}

/// (epoch, validation loss) of every validation that was reported.
fn valid_curve(ups: &[Update]) -> Vec<(u64, f64)> {
    ups.iter().filter(|u| u.valid_fresh).filter_map(|u| Some((u.epoch, u.loss_valid?))).collect()
}

fn done(end: RunEnd) -> (u64, Option<f64>, Kept) {
    match end {
        RunEnd::Done { steps, loss_valid, kept, .. } => (steps, loss_valid, kept),
        other => panic!("the run did not finish: {other:?}"),
    }
}

#[test]
fn a70_the_rule_keeps_the_lowest_loss_and_stops_after_n_epochs_without_a_gain() {
    let mut best: Option<Best> = None;
    let losses = [3.0, 2.0, 2.5, f64::NAN, 2.0, 2.6];
    let mut gains = Vec::new();
    let mut stops = Vec::new();
    for (i, l) in losses.iter().enumerate() {
        let epoch = i as u64 + 1;
        gains.push(note_valid(&mut best, epoch, *l, &[epoch as f32]));
        stops.push(stop_early(&best, epoch, 3));
    }
    assert_eq!(gains, [true, true, false, false, false, false], "a higher loss, a tie and a loss that is not a number are no gain");
    let b = best.as_ref().unwrap();
    assert_eq!((b.epoch, b.loss, b.p.as_slice()), (2, 2.0, &[2.0f32][..]), "the parameters of the best epoch are kept, not later ones");
    assert_eq!(stops, [false, false, false, false, true, true], "three epochs after epoch 2 without a gain: stop at the end of epoch 5");
    assert!(!stop_early(&best, 100, 0), "0 switches the early stop off");
    assert!(!stop_early(&None, 100, 1), "without validation examples there is nothing to judge by");
}

#[test]
fn a70_an_overfitted_run_exports_the_best_epoch_and_not_the_last() {
    let f = lt::Files::new("a70best");
    let base = base(&f);
    let never = AtomicBool::new(false);
    let s = spec(&base, &f, "over", 8, 0);
    let mut ups: Vec<Update> = Vec::new();
    let (steps, loss_valid, kept) = done(product::run(&s, &never, &mut |u| ups.push(u.clone())).expect("run"));
    let curve = valid_curve(&ups);
    println!("a70 overfit: validation losses {curve:?}, kept {kept:?}");
    assert_eq!((steps, curve.len()), (24, 8), "the early stop is off: every epoch runs");
    let min = curve.iter().fold((0u64, f64::INFINITY), |a, b| if b.1 < a.1 { *b } else { a });
    assert!(min.0 < 8, "the run was made to overfit, its last epoch cannot be the best: {curve:?}");
    assert_eq!((kept.epoch, loss_valid), (min.0, Some(min.1)), "the report names the epoch with the lowest loss");
    assert_eq!((kept.epochs_run, kept.loss_last, kept.stopped_early), (8, Some(curve[7].1), false));
    let last = ups.last().unwrap();
    assert_eq!((last.phase, last.best_epoch, last.best_loss), ("saving", min.0, Some(min.1)));
    // the FILE holds that epoch: its loss on the validation examples is the best one, far from the last one
    let file = s.out_dir.join("adapter.gguf");
    let l = product::loss_of_adapter(&base, &file, &s.valid, &s.params).expect("loss of the exported adapter");
    assert!((l - min.1).abs() < 1e-5, "the exported adapter has loss {l}, the best epoch had {}", min.1);
    assert!((l - curve[7].1).abs() > 1e-3, "the exported adapter is the last state: {l} against {}", curve[7].1);
    // and it says so
    let g = Gguf::open(&file).unwrap();
    assert_eq!((g.u64("buriti.lora.kept_epoch").ok(), g.u64("buriti.lora.epochs_run").ok(), g.u64("buriti.lora.stopped_early").ok()), (Some(min.0), Some(8), Some(0)));
}

#[test]
fn a70_the_early_stop_ends_the_run_with_the_same_adapter() {
    let f = lt::Files::new("a70stop");
    let base = base(&f);
    let never = AtomicBool::new(false);
    let full = spec(&base, &f, "full", 8, 0);
    let mut ups: Vec<Update> = Vec::new();
    let (_, _, k_full) = done(product::run(&full, &never, &mut |u| ups.push(u.clone())).unwrap());
    let curve = valid_curve(&ups);
    // where the rule says the run must stop, from the losses of the complete run (the losses are the same: the schedule does not change)
    let (mut best, mut at) = ((0u64, f64::INFINITY), 8u64);
    for (e, l) in &curve {
        if *l < best.1 {
            best = (*e, *l);
        } else if *e >= best.0 + 2 {
            at = *e;
            break;
        }
    }
    assert!(at < 8, "this run should overfit early: {curve:?}");
    let short = spec(&base, &f, "short", 8, 2);
    let (steps, loss, k) = done(product::run(&short, &never, &mut |_| {}).unwrap());
    assert_eq!((k.epochs_run, k.stopped_early, k.epoch, steps), (at, true, best.0, at * 3), "{curve:?}");
    assert_eq!(loss, Some(best.1));
    if k_full.epoch == k.epoch {
        let a = product::loss_of_adapter(&base, &full.out_dir.join("adapter.gguf"), &full.valid, &full.params).unwrap();
        let b = product::loss_of_adapter(&base, &short.out_dir.join("adapter.gguf"), &full.valid, &full.params).unwrap();
        assert_eq!(a.to_bits(), b.to_bits(), "stopping early changes only the waiting, not the adapter");
    }
}

#[test]
fn a70_the_best_epoch_survives_a_pause_even_one_that_falls_on_an_epoch_end() {
    let f = lt::Files::new("a70pause");
    let base = base(&f);
    let never = AtomicBool::new(false);
    let a = spec(&base, &f, "a", 6, 0);
    let mut ups: Vec<Update> = Vec::new();
    let (_, loss_a, kept_a) = done(product::run(&a, &never, &mut |u| ups.push(u.clone())).unwrap());
    let bytes_a = std::fs::read(a.out_dir.join("adapter.gguf")).unwrap();
    let best = kept_a.epoch;
    assert!(best < 6);
    // paused (1) right at the end of the best epoch, before its validation, and (2) in the middle of the epoch after it
    for (tag, stop_at) in [("edge", best * 3), ("mid", best * 3 + 1)] {
        let b = spec(&base, &f, tag, 6, 0);
        let cancel = AtomicBool::new(false);
        let end = product::run(&b, &cancel, &mut |u| {
            if u.phase == "training" && !u.checkpoint && u.step >= stop_at {
                cancel.store(true, Ordering::SeqCst);
            }
        })
        .unwrap();
        assert!(matches!(end, RunEnd::Interrupted { step } if step == stop_at), "{tag}: {end:?}");
        let mut ups_b: Vec<Update> = Vec::new();
        let (_, loss_b, kept_b) = done(product::run(&b, &never, &mut |u| ups_b.push(u.clone())).unwrap());
        assert_eq!((&kept_b, loss_b), (&kept_a, loss_a), "{tag}: the resumed run keeps the same epoch");
        assert_eq!(std::fs::read(b.out_dir.join("adapter.gguf")).unwrap(), bytes_a, "{tag}: and writes the same file, bit for bit");
        if tag == "edge" {
            let first = valid_curve(&ups_b)[0];
            assert_eq!(first.0, best, "the validation the pause skipped is done first");
        }
    }
}

#[test]
fn a70_the_checkpoint_carries_the_best_epoch() {
    let f = lt::Files::new("a70ckpt");
    let mut st = TrainState::fresh(vec![1.0, -2.0, 3.5]);
    st.step = 9;
    st.epoch = 3;
    st.evaluated = 3;
    st.last_valid = Some(1.75);
    st.best = Some(Best { epoch: 2, loss: 1.5, p: vec![0.5, 0.25, -8.0] });
    let path = f.path("x.ckpt");
    save_checkpoint(&path, &st, 77, 0).unwrap();
    let r = load_checkpoint(&path, 77, 3, 10, 0).unwrap();
    let b = r.best.as_ref().expect("the best epoch is in the file");
    assert_eq!((b.epoch, b.loss, b.p.clone()), (2, 1.5, vec![0.5, 0.25, -8.0]));
    assert_eq!((r.evaluated, r.last_valid, r.step, r.p), (3, Some(1.75), 9, st.p.clone()));
    // a file that lost the parameters of the best epoch is refused
    let good = std::fs::read(&path).unwrap();
    assert!(parse_checkpoint(&good[..good.len() - 12], 77, 3, 10, 0).is_err());
    // and one without a best epoch reads as "none"
    st.best = None;
    st.last_valid = None;
    save_checkpoint(&path, &st, 77, 0).unwrap();
    let r = load_checkpoint(&path, 77, 3, 10, 0).unwrap();
    assert!(r.best.is_none() && r.last_valid.is_none());
}

#[test]
fn a70_without_validation_examples_the_last_state_is_exported_as_before() {
    let f = lt::Files::new("a70none");
    let base = base(&f);
    let never = AtomicBool::new(false);
    let mut s = spec(&base, &f, "none", 5, 1);
    s.valid.clear();
    let mut last = 0;
    let (steps, loss_valid, kept) = done(product::run(&s, &never, &mut |u| last = u.best_epoch).unwrap());
    assert_eq!((steps, loss_valid, last), (15, None, 0), "no validation examples: every epoch runs, whatever the early stop says");
    assert_eq!(kept, Kept { epoch: 0, epochs_run: 5, loss_last: None, stopped_early: false });
    let g = Gguf::open(&s.out_dir.join("adapter.gguf")).unwrap();
    assert_eq!(g.u64("buriti.lora.kept_epoch").ok(), Some(0));
    // the last state is what the file holds: a run of one epoch less gives another adapter
    let ck = std::fs::read(&s.ckpt_path).unwrap();
    assert_eq!(rd_u64(&ck, 16), 15);
    let n = rd_u64(&ck, 40) as usize;
    let last_p = rd_f32s(&ck, CKPT_HEADER, n);
    let (c, n_layer, _) = real_cfg(&Gguf::open(&base).unwrap()).unwrap();
    let ad = lora_io::load(&s.out_dir.join("adapter.gguf"), &Gguf::open(&base).unwrap(), 1.0).unwrap();
    let (layers, _) = lora_from_adapter(&ad, &c, n_layer).unwrap();
    assert!(bits_equal(&flatten_params(&layers), &last_p));
}
