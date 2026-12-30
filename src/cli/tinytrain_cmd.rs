//! `buriti tinytrain <text file> ...`: trains a tiny DeepSeek-style model from zero on a text file and writes it as a GGUF file
//! (ROADMAP-DEEPSEEK DS-8d, round a72). Unlike the other commands this one talks to no instance: it starts the driver
//! (`tinytrain/run.rs`) in a child process of its own (`tinytrain/child.rs`), prints its progress and passes Ctrl+C on as a
//! request to stop with a checkpoint.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use serde_json::json;

use super::args::Args;
use super::common::human;
use super::ctx::{CliError, CliResult, Ctx, EXIT_INTERRUPT};
use super::sigint;
use crate::tinytrain::child::ChildRunner;
use crate::tinytrain::run::{estimate_memory, estimate_seconds, Plan, RunEnd, Spec, Update};

pub const USAGE: &str = "buriti tinytrain <text file> [--size tiny|small] [--steps <n>] [--out <file.gguf>] [--resume] [--f16] [--seed <n>] [--max-minutes <n>] [--yes]";

/// A run longer than this (by the estimate) asks before it starts.
const ASK_ABOVE_SECONDS: f64 = 3600.0;

fn absolute(p: &str, cwd: &Path) -> PathBuf {
    let path = PathBuf::from(p.trim().trim_matches('"'));
    if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    }
}

/// The folder of a run: beside the output file, with its name and `.tinytrain` after it.
pub(crate) fn work_folder(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_os_string();
    s.push(".tinytrain");
    PathBuf::from(s)
}

/// The job the words of the command ask for. Nothing is read from the disk here except whether the text file exists.
pub(crate) fn spec_from_args(a: &Args, cwd: &Path) -> Result<Spec, CliError> {
    a.needs(1, "the text file", USAGE)?;
    a.max(1, USAGE)?;
    let text = absolute(&a.pos[0], cwd);
    if !text.is_file() {
        return Err(CliError::not_found(format!("no such file: {}", text.display())));
    }
    let size = a.get("size").unwrap_or("tiny");
    let plan = Plan::by_name(size).ok_or_else(|| CliError::usage(format!("--size: \"{size}\" is not a size; use tiny or small")))?;
    let steps = a.num::<u64>("steps")?;
    if steps.is_some_and(|n| !(1..=10_000_000).contains(&n)) {
        return Err(CliError::usage("--steps: use a number from 1 to 10000000"));
    }
    let minutes = a.num::<u64>("max-minutes")?;
    if minutes.is_some_and(|n| !(1..=100_000).contains(&n)) {
        return Err(CliError::usage("--max-minutes: use a number from 1 to 100000"));
    }
    let out = match a.get("out") {
        Some(o) => absolute(o, cwd),
        None => {
            let stem = text.file_stem().map(|s| s.to_string_lossy().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "model".to_string());
            text.with_file_name(format!("{stem}-{size}.gguf"))
        }
    };
    if !out.to_string_lossy().to_ascii_lowercase().ends_with(".gguf") {
        return Err(CliError::usage("--out: the file name must end with .gguf"));
    }
    let mut spec = Spec::new(&text, &work_folder(&out), &out, plan);
    spec.steps = steps.unwrap_or(0);
    spec.seed = a.num::<u64>("seed")?.unwrap_or(1);
    spec.resume = a.has("resume");
    spec.f16 = a.has("f16");
    spec.max_seconds = minutes.unwrap_or(0) * 60;
    Ok(spec)
}

/// Seconds as a person reads them.
pub(crate) fn span(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "an unknown time".to_string();
    }
    let s = seconds.round() as u64;
    if s < 90 {
        format!("{s} s")
    } else if s < 5400 {
        format!("{} min", (s + 30) / 60)
    } else if s < 48 * 3600 {
        format!("{} h {} min", s / 3600, (s % 3600) / 60)
    } else {
        format!("{} days", (s + 43_200) / 86_400)
    }
}

/// One line of text for a sample: line ends are shown as `\n`.
fn one_line(s: &str) -> String {
    s.replace('\r', "").replace('\n', "\\n")
}

struct Shown {
    last_step_line: Instant,
    last_phase: &'static str,
    any_step: bool,
}

fn show(ctx: &Ctx, u: &Update, st: &mut Shown) {
    match u {
        Update::Phase { phase, done, total } => {
            if ctx.json {
                ctx.say_json(&json!({ "status": phase, "done": done, "total": total }));
            } else if *phase != st.last_phase {
                st.last_phase = *phase;
                ctx.note(match *phase {
                    "vocabulary" => "Learning the vocabulary from the text...",
                    "tokenizing" => "Writing the text as tokens...",
                    "exporting" => "Writing the model file...",
                    _ => "Training...",
                });
            }
        }
        Update::Step(s) => {
            if ctx.json {
                ctx.say_json(&json!({ "status": "training", "step": s.step, "steps": s.total, "loss": s.loss, "heldout": s.heldout, "lr": s.lr, "tokens_per_s": s.tokens_per_s, "eta_s": s.eta_s }));
                return;
            }
            // one line every two seconds at most, and always the first and the last step
            if st.any_step && s.step != s.total && st.last_step_line.elapsed() < Duration::from_secs(2) {
                return;
            }
            st.any_step = true;
            st.last_step_line = Instant::now();
            let held = match s.heldout {
                Some(h) => format!("{h:.4}"),
                None => "-".to_string(),
            };
            ctx.say(&format!("step {}/{}  loss {:.4}  held-out {}  {:.0} tokens/s  {} left", s.step, s.total, s.loss, held, s.tokens_per_s, span(s.eta_s)));
        }
        Update::Sample { step, greedy, sampled } => {
            if ctx.json {
                ctx.say_json(&json!({ "status": "sample", "step": step, "greedy": greedy, "sampled": sampled }));
            } else {
                ctx.say(&format!("sample at step {step}, most likely: {}", one_line(greedy)));
                ctx.say(&format!("sample at step {step}, drawn:       {}", one_line(sampled)));
            }
        }
    }
}

/// `buriti tinytrain <text file> [...]`.
pub async fn tinytrain(ctx: &mut Ctx, a: Args) -> CliResult {
    let cwd = std::env::current_dir().map_err(|e| CliError::fail(format!("cannot read the current folder: {e}")))?;
    let spec = spec_from_args(&a, &cwd)?;
    let steps = if spec.steps != 0 { spec.steps } else { spec.plan.steps };
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let seconds = estimate_seconds(&spec.plan, steps, cores);
    let memory = estimate_memory(&spec.plan.model, spec.plan.grad_slots);
    if !ctx.json {
        let params = crate::tinytrain::model::Layout::new(&spec.plan.model).n_params;
        ctx.say(&format!(
            "Size {}: about {:.1} million parameters with a vocabulary of up to {} tokens; {} steps of {} sequences of {} tokens.",
            spec.plan.name,
            params as f64 / 1e6,
            spec.plan.vocab_size,
            steps,
            spec.plan.batch,
            spec.plan.seq()
        ));
        ctx.say(&format!("ESTIMATE (arithmetic, never measured on this computer): about {} of training, about {} of memory.", span(seconds), human(memory)));
        ctx.say(&format!("Work folder (vocabulary, tokens, checkpoint): {}", spec.work.display()));
    }
    if !spec.resume && seconds > ASK_ABOVE_SECONDS && !ctx.confirm(&format!("The estimate is {}. Start?", span(seconds)), a.has("yes")).await? {
        return Err(CliError::fail("not started"));
    }

    let runner = ChildRunner::production();
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Update>();
    let (cancel2, spec2) = (cancel.clone(), spec.clone());
    let handle = tokio::task::spawn_blocking(move || {
        runner.run(&spec2, &cancel2, &mut |u: &Update| {
            let _ = tx.send(u.clone());
        })
    });
    // Ctrl+C asks the run to stop with a checkpoint instead of killing this program (with no guard the system acts as before)
    let guard = if ctx.tty { sigint::Guard::install() } else { None };
    let mut st = Shown { last_step_line: Instant::now(), last_phase: "", any_step: false };
    loop {
        match tokio::time::timeout(Duration::from_millis(200), rx.recv()).await {
            Ok(Some(u)) => show(ctx, &u, &mut st),
            Ok(None) => break, // the run ended: its side of the channel is gone
            Err(_) => {}
        }
        if guard.is_some() && sigint::requested() && !cancel.swap(true, Ordering::SeqCst) {
            ctx.note("Stopping: the run writes a checkpoint first...");
        }
    }
    drop(guard);
    let end = handle.await.map_err(|e| CliError::fail(format!("the training task failed: {e}")))?.map_err(|e| CliError::fail(e))?;
    match end {
        RunEnd::Done(d) => {
            if ctx.json {
                ctx.say_json(&json!({ "status": "done", "output": d.out.to_string_lossy(), "steps": d.steps, "loss": d.loss, "heldout": d.heldout, "params": d.params, "bytes": d.bytes, "vocab": d.vocab }));
            } else {
                let held = match d.heldout {
                    Some(h) => format!("{h:.4}"),
                    None => "not measured (the text has no held-out part long enough)".to_string(),
                };
                ctx.say(&format!("Done: {} ({}, {} parameters, {} tokens in the vocabulary). Last loss {:.4}, held-out loss {}.", d.out.display(), human(d.bytes), d.params, d.vocab, d.loss, held));
                ctx.say("The file is a deepseek2 GGUF that continues text; it has no chat format (use it through the plain completion route, not the chat).");
            }
            Ok(())
        }
        RunEnd::Interrupted { step, reason } => {
            let msg = format!("stopped at step {step} ({reason}); a checkpoint was saved: run the same command with --resume to continue");
            Err(if reason == "cancelled" { CliError::new(EXIT_INTERRUPT, msg) } else { CliError::fail(msg) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{args::parse, registry};

    fn words(w: &[&str]) -> Vec<String> {
        w.iter().map(|x| x.to_string()).collect()
    }

    /// A folder of this test only, removed when the value is dropped (nothing is left in the temporary folder of the system).
    struct Tmp(PathBuf);
    impl Tmp {
        fn new(tag: &str) -> Tmp {
            let d = std::env::temp_dir().join(format!("buriti-a72-tx-cli-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).expect("a temporary folder");
            Tmp(d)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a72_tx_cli_words_become_the_job() {
        let tmp = Tmp::new("words");
        std::fs::write(tmp.0.join("story.txt"), "once upon a time").unwrap();
        let cmd = registry::find("tinytrain").expect("tinytrain is in the registry");
        let a = parse(cmd, &words(&["story.txt"])).unwrap();
        let s = spec_from_args(&a, &tmp.0).unwrap();
        assert_eq!(s.plan.name, "tiny");
        assert_eq!(s.text, tmp.0.join("story.txt"));
        assert_eq!(s.out, tmp.0.join("story-tiny.gguf"));
        assert_eq!(s.work, PathBuf::from(format!("{}.tinytrain", tmp.0.join("story-tiny.gguf").display())));
        assert_eq!((s.steps, s.seed, s.resume, s.f16, s.max_seconds), (0, 1, false, false, 0));

        let a = parse(cmd, &words(&["story.txt", "--size", "small", "--steps", "40", "--out", "m.gguf", "--resume", "--f16", "--seed", "7", "--max-minutes", "3"])).unwrap();
        let s = spec_from_args(&a, &tmp.0).unwrap();
        assert_eq!(s.plan.name, "small");
        assert_eq!(s.out, tmp.0.join("m.gguf"));
        assert_eq!((s.steps, s.seed, s.resume, s.f16, s.max_seconds), (40, 7, true, true, 180));
    }

    #[test]
    fn a72_tx_cli_bad_words_are_refused() {
        let tmp = Tmp::new("bad");
        std::fs::write(tmp.0.join("story.txt"), "once upon a time").unwrap();
        let cmd = registry::find("tinytrain").unwrap();
        let code = |w: &[&str]| spec_from_args(&parse(cmd, &words(w)).unwrap(), &tmp.0).unwrap_err().code;
        assert_eq!(code(&[]), 2, "no text file");
        assert_eq!(code(&["story.txt", "extra"]), 2, "two files");
        assert_eq!(code(&["missing.txt"]), 4, "a file that does not exist");
        assert_eq!(code(&["story.txt", "--size", "huge"]), 2);
        assert_eq!(code(&["story.txt", "--steps", "0"]), 2);
        assert_eq!(code(&["story.txt", "--out", "model.bin"]), 2);
        assert_eq!(code(&["story.txt", "--max-minutes", "0"]), 2);
    }

    #[test]
    fn a72_tx_cli_time_is_written_for_people() {
        assert_eq!(span(42.0), "42 s");
        assert_eq!(span(150.0), "3 min");
        assert_eq!(span(2.0 * 3600.0 + 120.0), "2 h 2 min");
        assert_eq!(span(3.0 * 86_400.0), "3 days");
        assert_eq!(span(f64::NAN), "an unknown time");
    }
}
