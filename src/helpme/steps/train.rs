//! Step "train": six steps of "Customize" (LoRA) on a small tested model, first on the processor and then asking for the GPU. It answers what only
//! another computer can: how long one training step takes there, whether the GPU trainer is faster, and whether both give the same error.
//!
//! The four examples are written here, nothing of the user is read, and the adapter goes to the scratch folder of the battery.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use super::{memory::plant, model::ModelRef, Ctx};
use crate::{
    helpme::report::Status,
    lora_child::ChildTrainer,
    lora_data::{Example, Msg},
    lora_job::{Params, RunEnd, RunSpec, Trainer},
};

/// Four examples in one batch, so every step sees the same text and the error has to go down.
const STEPS: usize = 6;
/// One run; the trainer is then asked to stop.
const LIMIT: Duration = Duration::from_secs(6 * 60);

const PAIRS: [(&str, &str); 4] = [
    ("What does the shop called Three Rivers sell?", "Three Rivers sells tea, honey and small wooden boats."),
    ("When does Three Rivers open?", "Three Rivers opens at half past nine, except on Mondays."),
    ("Who works at Three Rivers?", "Three Rivers has two people: one makes the boats and one keeps the bees."),
    ("Where is Three Rivers?", "Three Rivers is next to the old bridge, behind the bakery."),
];

fn examples() -> Vec<Example> {
    let m = |role: &str, content: &str| Msg { role: role.into(), content: content.into() };
    PAIRS.iter().map(|(q, a)| Example { msgs: vec![m("user", q), m("assistant", a)] }).collect()
}

/// What one run gave: seconds of each step (the first one includes the load of the model) and the error at each step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Run {
    pub steps: Vec<f64>,
    pub loss: Vec<f64>,
}

impl Run {
    /// The middle step without the first one.
    fn typical(&self) -> f64 {
        let mut v: Vec<f64> = self.steps.iter().skip(1).copied().collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    }
}

/// The error must be a number and go down; the text always carries the figures.
pub fn judge(r: &Run) -> (Status, String) {
    let list = r.loss.iter().map(|l| format!("{l:.3}")).collect::<Vec<_>>().join(", ");
    let text = format!("{:.2} s per step after the first ({:.1} s with the load); error at each step: {list}", r.typical(), r.steps.first().copied().unwrap_or(f64::NAN));
    let (Some(first), Some(last)) = (r.loss.first(), r.loss.last()) else { return (Status::Fail, "the training reported no step".into()) };
    if r.loss.iter().any(|l| !l.is_finite()) {
        return (Status::Fail, format!("the error is not a number: {text}"));
    }
    if r.loss.len() > 1 && last >= first && !plant(8) {
        return (Status::Finding, format!("the error did NOT go down: {text}"));
    }
    (Status::Pass, text)
}

/// The two runs do the same arithmetic, so the errors must be close (2%).
pub fn same_error(a: &Run, b: &Run) -> bool {
    a.loss.len() == b.loss.len() && a.loss.iter().zip(&b.loss).all(|(x, y)| (x - y).abs() <= 0.02 * x.abs().max(0.1))
}

/// The line that compares the two runs. `times` = the speed of the run that asked for the GPU as a multiple of the processor's. The training child
/// keeps what it knows to itself: its reason ("the GPU trainer is not used: ...") goes to its error output, which the parent does not read, and the
/// lines of its protocol carry no word about the GPU. So the battery cannot SAY which one the trainer used; it says what the speed suggests. A real
/// Apple M5 read "1.01 times" and nothing else (report of 2026-12-30).
pub fn gpu_line(times: f64) -> String {
    let head = "The battery cannot see whether the trainer really used the GPU (the training process does not pass that on)";
    if !times.is_finite() || times <= 0.0 {
        return format!("{head}, and the two runs had too few steps to compare their speed.");
    }
    let same = (0.87..=1.15).contains(&times) && !plant(16);
    let guess = if same {
        "about 1.00 means the trainer most likely ran on the processor both times: it goes back to the processor by itself when the GPU cannot be used"
    } else if times > 1.0 {
        "a step this much faster means the trainer most likely used the GPU"
    } else {
        "a step this much slower means the trainer most likely used the GPU, and the GPU is slower than the processor for this training on this computer"
    };
    format!("The step with the GPU asked for ran at {times:.2} times the speed of the processor's. {head}: {guess}.")
}

fn train(model: &std::path::Path, dir: &std::path::Path, gpu: bool, cancel: &AtomicBool) -> Result<Run, String> {
    let _ = std::fs::remove_dir_all(dir); // the scratch folder of the battery: a checkpoint left there would be resumed
    std::fs::create_dir_all(dir).map_err(|e| format!("could not create the scratch folder: {e}"))?;
    let spec = RunSpec {
        model_path: model.to_path_buf(),
        train: examples(),
        valid: vec![],
        params: Params { rank: 8, alpha: 16.0, lr: 1e-3, epochs: STEPS, ctx: 128, batch: PAIRS.len(), seed: 1, early_stop: 0 },
        ckpt_path: dir.join("train.ckpt"),
        ckpt_every: 1000,
        ckpt_layers: false,
        out_dir: dir.to_path_buf(),
    };
    let mut t = ChildTrainer::production();
    t.start = Duration::from_secs(180);
    t.silence = Duration::from_secs(180);
    t.grace = Duration::from_secs(30);
    t.env.push(("BURITI_LORA_GPU".into(), if gpu { "1" } else { "0" }.into()));
    let mut out = Run::default();
    let mut at = Instant::now();
    let mut seen = 0;
    let end = t.run(&spec, cancel, &mut |u| {
        if u.step > seen {
            seen = u.step;
            out.steps.push(at.elapsed().as_secs_f64());
            at = Instant::now();
            out.loss.push(u.loss_train.unwrap_or(f64::NAN));
        }
    })?;
    match end {
        RunEnd::Done { .. } if dir.join("adapter.gguf").is_file() => Ok(out),
        RunEnd::Done { .. } => Err("the training ended without an adapter file".into()),
        RunEnd::Interrupted { step } => Err(format!("stopped after {step} of {STEPS} steps (limit {} minutes)", LIMIT.as_secs() / 60)),
    }
}

pub async fn run(ctx: &Ctx, done: &[&ModelRef]) {
    let j = &ctx.job;
    j.step("train", "Teach a small model (six steps)");
    j.touch("train");
    let mut v: Vec<&ModelRef> = done.to_vec();
    v.sort_by_key(|m| m.size);
    let Some(m) = v.into_iter().find(|m| crate::lora_job::RealTrainer.supports(&m.path).is_ok()) else {
        j.item("train", Status::Skipped, "training", "no tested model can be taught (Customize reads dense GGUF models)", None);
        return;
    };
    ctx.stop_engine().await;
    let need = 2 * m.size / 1_048_576 + 2048;
    let free = super::machine::basic(&ctx.st).ram_free_mb;
    if free < need {
        j.item("train", Status::Skipped, "training", &format!("only {free} MB of memory are free and {need} MB are needed"), Some(&m.name));
        return;
    }
    let mut cpu = None;
    for gpu in [false, true] {
        if j.stopped() {
            return;
        }
        let what = if gpu { "training, GPU asked for" } else { "training on the processor" };
        j.step("train", what);
        let cancel = Arc::new(AtomicBool::new(false));
        let (path, dir, c) = (m.path.clone(), ctx.tmp.join(if gpu { "train-gpu" } else { "train-cpu" }), cancel.clone());
        let mut task = tokio::task::spawn_blocking(move || train(&path, &dir, gpu, &c));
        let t0 = Instant::now();
        let res = loop {
            tokio::select! {
                r = &mut task => break r.unwrap_or_else(|e| Err(format!("the step ended early: {e}"))),
                _ = tokio::time::sleep(Duration::from_millis(300)) => {
                    if j.stopped() || t0.elapsed() > LIMIT {
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
            }
        };
        if j.stopped() {
            return;
        }
        match res {
            Ok(r) => {
                let (st, d) = judge(&r);
                j.item("train", st, what, &d, Some(&m.name));
                match &cpu {
                    None => cpu = Some(r),
                    Some(c) => {
                        j.line("train", &gpu_line(c.typical() / r.typical()));
                        if !same_error(c, &r) {
                            j.item("train", Status::Finding, "training, GPU against processor", "the errors of the two runs differ by more than 2%", Some(&m.name));
                        }
                    }
                }
            }
            Err(e) => j.item("train", if gpu { Status::Finding } else { Status::Fail }, what, &super::clip(&crate::errcode::english(&e), 300), Some(&m.name)),
        }
        j.tick();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(loss: &[f64]) -> Run {
        Run { steps: vec![9.0, 1.0, 3.0, 2.0], loss: loss.to_vec() }
    }

    #[test]
    fn a68_train_the_error_must_go_down() {
        let (st, d) = judge(&r(&[3.0, 2.5, 2.0, 1.5]));
        assert_eq!(st, Status::Pass);
        assert!(d.contains("2.00 s per step") && d.contains("9.0 s with the load") && d.contains("3.000, 2.500"), "{d}");
        assert_eq!(judge(&r(&[3.0, 3.1])).0, Status::Finding);
        assert_eq!(judge(&r(&[3.0, f64::NAN])).0, Status::Fail);
        assert_eq!(judge(&r(&[])).0, Status::Fail);
    }

    #[test]
    fn a68_train_two_runs_are_compared_step_by_step() {
        assert!(same_error(&r(&[3.0, 2.0]), &r(&[3.01, 2.01])));
        assert!(!same_error(&r(&[3.0, 2.0]), &r(&[3.0, 2.2])));
        assert!(!same_error(&r(&[3.0, 2.0]), &r(&[3.0])));
    }

    /// Fails with `BURITI_PLANT_A68_CHECKS=16`.
    #[test]
    fn a73_train_a_gpu_step_as_fast_as_the_processor_is_said_to_be_the_processor() {
        let l = gpu_line(1.01);
        assert!(l.contains("1.01 times") && l.contains("most likely ran on the processor") && l.contains("cannot see"), "{l}");
        assert!(gpu_line(0.93).contains("most likely ran on the processor"));
        let l = gpu_line(2.4);
        assert!(l.contains("2.40 times") && l.contains("faster") && l.contains("most likely used the GPU"), "{l}");
        let l = gpu_line(0.7);
        assert!(l.contains("slower") && l.contains("most likely used the GPU"), "{l}");
        assert!(gpu_line(f64::NAN).contains("too few steps"));
    }

    #[test]
    fn a68_train_the_examples_fill_one_batch() {
        let e = examples();
        assert_eq!(e.len(), PAIRS.len());
        assert!(e.iter().all(|x| x.msgs.len() == 2 && x.msgs[1].role == "assistant"));
    }

    /// `BURITI_TEST_MODEL=<gguf>`: the real trainer through the child process needs the program, not the test executable, so this runs in place.
    #[test]
    #[ignore = "real model"]
    fn a68_train_real() {
        let m = std::path::PathBuf::from(std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL"));
        let dir = std::env::temp_dir().join(format!("buriti-a68-train-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spec = RunSpec { model_path: m, train: examples(), valid: vec![], params: Params { rank: 8, alpha: 16.0, lr: 1e-3, epochs: STEPS, ctx: 128, batch: PAIRS.len(), seed: 1, early_stop: 0 }, ckpt_path: dir.join("c"), ckpt_every: 1000, ckpt_layers: false, out_dir: dir.clone() };
        let mut out = Run::default();
        let mut at = Instant::now();
        let end = crate::lora_job::RealTrainer.run(&spec, &AtomicBool::new(false), &mut |u| {
            if u.step as usize > out.steps.len() {
                out.steps.push(at.elapsed().as_secs_f64());
                at = Instant::now();
                out.loss.push(u.loss_train.unwrap_or(f64::NAN));
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
        println!("{end:?} {out:?}");
        assert_eq!(judge(&out).0, Status::Pass);
    }
}
