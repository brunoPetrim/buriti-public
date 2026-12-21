//! The importance-matrix job in the downloads list (A33-IMATRIX): progress id `imatrix:<output name>`, kind `imatrix`,
//! `detail = { output, seq, chunk, chunks, phase, tokens }`, `done` = blocks finished, `total` = blocks planned.
//!
//! This file belongs to `src/imatrix/` but is loaded as a child module of `download` (`#[path]` in `download.rs`) because it needs the
//! private job table of `Downloads`. Rules (as for the conversion): only one job at a time, and none while a conversion or a quantization
//! runs; the client never gives an output path (the matrix goes to `<data>/imatrix/<model stem>[-<n>].imatrix.gguf`); the work runs
//! through a [`Runner`] (the child process in production); a panic in the job thread ends the job as an error, never "running" for ever;
//! `cancel_imatrix` asks the runner to stop and the partial file is removed.

use serde_json::json;

use super::*;
use crate::{
    errcode::{coded, coded_owned},
    imatrix::{
        child::Runner,
        run::{RunEnd, Spec, Update},
    },
};

/// What the route has checked and decided before the background job starts.
#[derive(Clone, Debug)]
pub struct ImPrepared {
    /// the output file name (`<stem>.imatrix.gguf`), unique in the folder
    pub name: String,
    pub model_path: PathBuf,
    pub model_name: String,
    pub text_path: Option<PathBuf>,
    pub chunks: u32,
    pub ctx: u32,
    pub threads: usize,
    pub out_path: PathBuf,
}

/// The progress id of an output name.
pub fn job_id(name: &str) -> String {
    format!("imatrix:{name}")
}

fn is_heavy_conversion(kind: &str) -> bool {
    kind == "quantize" || kind == "convert"
}

impl Downloads {
    /// Is an importance matrix being made?
    pub fn imatrix_running(&self) -> bool {
        self.items.lock().unwrap().values().any(|(p, _)| p.kind == "imatrix" && p.state == "running")
    }

    /// Is a conversion, a quantization or an importance matrix running (so another heavy job must wait)?
    pub fn imatrix_blocked(&self) -> bool {
        self.items.lock().unwrap().values().any(|(p, _)| (p.kind == "imatrix" || is_heavy_conversion(p.kind)) && p.state == "running")
    }

    /// Starts the job in the background (a blocking thread). Returns the progress id and the number of this job.
    pub fn start_imatrix(self: &Arc<Self>, p: ImPrepared, runner: Arc<dyn Runner>) -> Result<(String, u64), String> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = job_id(&p.name);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let cancel = {
            let mut m = self.items.lock().unwrap();
            if m.values().any(|(x, _)| (x.kind == "imatrix" || is_heavy_conversion(x.kind)) && x.state == "running") && !crate::imatrix::plant(14) {
                return Err(coded("err_imatrix_busy", &[], "Another heavy job is running (a conversion, a quantization, a training, a picture, a video, a comparison, a chat answer or another importance matrix). Wait until it ends, then try again."));
            }
            let flag = Arc::new(AtomicBool::new(false));
            m.insert(
                id.clone(),
                (
                    Progress { id: id.clone(), kind: "imatrix", state: "running", done: 0, total: p.chunks as u64, message: None, detail: Some(json!({ "output": p.name, "seq": seq, "chunk": 0, "chunks": p.chunks, "phase": "loading" })) },
                    flag.clone(),
                ),
            );
            flag
        };
        let this = self.clone();
        let job = id.clone();
        tokio::task::spawn_blocking(move || {
            let spec = Spec { model_path: p.model_path.clone(), text_path: p.text_path.clone(), chunks: p.chunks, ctx: p.ctx, out_path: p.out_path.clone(), model_name: p.model_name.clone(), threads: p.threads };
            let t0 = std::time::Instant::now();
            let (t2, id2, out) = (this.clone(), job.clone(), p.name.clone());
            let mut on = move |u: &Update| {
                t2.update(&id2, |x| {
                    x.done = u.chunk as u64;
                    if u.chunks > 0 {
                        x.total = u.chunks as u64;
                    }
                    x.detail = Some(json!({ "output": out, "seq": seq, "chunk": u.chunk, "chunks": u.chunks, "phase": u.phase, "tokens": u.tokens }));
                });
            };
            // a panic must not leave the job "running" for ever
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.run(&spec, &cancel, &mut on)))
                .unwrap_or_else(|_| Err(coded("err_imatrix_io", &["internal failure"], "Could not read or write the importance matrix file: internal failure")));
            match res {
                Ok(RunEnd::Done { chunks, tokens, tensors }) => {
                    this.update(&job, |x| {
                        x.done = chunks as u64;
                        x.total = chunks as u64;
                        x.detail = Some(json!({ "output": p.name, "seq": seq, "chunk": chunks, "chunks": chunks, "phase": "done", "tokens": tokens, "tensors": tensors, "elapsed_ms": t0.elapsed().as_millis() as u64 }));
                    });
                    this.finish(&job, Ok(()));
                }
                Ok(RunEnd::Interrupted) => {
                    let _ = std::fs::remove_file(&p.out_path);
                    let _ = std::fs::remove_file(format!("{}.part", p.out_path.display()));
                    this.finish(&job, Err(coded("err_imatrix_cancelled", &[], "The importance matrix was stopped before it finished.")));
                }
                Err(e) => {
                    let _ = std::fs::remove_file(format!("{}.part", p.out_path.display()));
                    let e = if crate::errcode::code_of(&e).is_some() { e } else { coded_owned("err_imatrix_io", vec![e.clone()], format!("Could not read or write the importance matrix file: {e}")) };
                    this.finish(&job, Err(e));
                }
            }
        });
        Ok((id, seq))
    }

    /// Asks the running job (if any) to stop; the partial file is removed.
    pub fn cancel_imatrix(&self) {
        for (p, flag) in self.items.lock().unwrap().values() {
            if p.kind == "imatrix" && p.state == "running" && !crate::imatrix::plant(15) {
                flag.store(true, Ordering::Relaxed);
            }
        }
    }

    /// At shutdown: cancel and wait (up to `max`) until the job has ended.
    pub async fn stop_imatrix(&self, max: Duration) {
        self.cancel_imatrix();
        let t0 = std::time::Instant::now();
        while t0.elapsed() < max && self.imatrix_running() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

#[cfg(test)]
mod tests {
    //! Planted bugs (`BURITI_PLANT_A33_IMATRIX=<n>`) and the test that must fail:
    //!   14 two jobs may run together / a quantization does not block it   -> only_one_heavy_job_at_a_time
    //!   15 the cancel flag is never raised                                -> a_cancel_stops_the_job_and_removes_the_partial_file

    use std::sync::Mutex;

    use super::*;

    struct Fake {
        mode: &'static str,
        seen: Mutex<Vec<Spec>>,
    }

    impl Fake {
        fn new(mode: &'static str) -> Arc<Fake> {
            Arc::new(Fake { mode, seen: Mutex::new(Vec::new()) })
        }
    }

    impl Runner for Fake {
        fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
            self.seen.lock().unwrap().push(spec.clone());
            match self.mode {
                "done" => {
                    on(&Update { phase: "loading", chunk: 0, chunks: 0, tokens: 0 });
                    for c in 1..=spec.chunks {
                        on(&Update { phase: "running", chunk: c, chunks: spec.chunks, tokens: c as u64 * spec.ctx as u64 });
                    }
                    std::fs::write(&spec.out_path, b"matrix").unwrap();
                    Ok(RunEnd::Done { chunks: spec.chunks, tokens: spec.chunks as u64 * spec.ctx as u64, tensors: 15 })
                }
                "wait" => {
                    on(&Update { phase: "running", chunk: 0, chunks: spec.chunks, tokens: 0 });
                    // a time limit: a planted defect that never raises the flag must fail the test, not hang the runtime at its end
                    let t0 = std::time::Instant::now();
                    while !cancel.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(20) {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    let _ = std::fs::write(format!("{}.part", spec.out_path.display()), b"half");
                    let _ = std::fs::write(&spec.out_path, b"half");
                    Ok(RunEnd::Interrupted)
                }
                "crash" => Err(coded("err_imatrix_child_crashed", &["exit code 7"], "The importance matrix process stopped unexpectedly (exit code 7).")),
                "plain" => Err("something plain".into()),
                _ => panic!("boom"),
            }
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let mut id = [0u8; 8];
        let _ = getrandom::fill(&mut id);
        let d = std::env::temp_dir().join(format!("buriti-imjob-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn prepared(dir: &Path, name: &str, chunks: u32) -> ImPrepared {
        ImPrepared { name: name.into(), model_path: dir.join("m.gguf"), model_name: "m.gguf".into(), text_path: None, chunks, ctx: 64, threads: 2, out_path: dir.join(name) }
    }

    async fn wait_state(d: &Arc<Downloads>, id: &str, want: &str) -> Progress {
        for _ in 0..1500 {
            if let Some(p) = d.list().into_iter().find(|p| p.id == id && p.state == want) {
                return p;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{id} never reached {want}: {:?}", d.list().iter().map(|p| (p.id.clone(), p.state)).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn a_finished_job_reports_its_progress_and_ends_done() {
        let dir = scratch("done");
        let d = Downloads::new();
        let fake = Fake::new("done");
        let (id, seq) = d.start_imatrix(prepared(&dir, "m.imatrix.gguf", 4), fake.clone()).unwrap();
        assert_eq!(id, "imatrix:m.imatrix.gguf");
        let p = wait_state(&d, &id, "done").await;
        assert_eq!((p.kind, p.done, p.total), ("imatrix", 4, 4));
        let det = p.detail.unwrap();
        assert_eq!((det["output"].as_str(), det["seq"].as_u64(), det["chunk"].as_u64(), det["chunks"].as_u64(), det["phase"].as_str(), det["tokens"].as_u64(), det["tensors"].as_u64()), (Some("m.imatrix.gguf"), Some(seq), Some(4), Some(4), Some("done"), Some(256), Some(15)));
        assert!(p.message.is_none());
        let spec = fake.seen.lock().unwrap()[0].clone();
        assert_eq!((spec.chunks, spec.ctx, spec.threads, spec.model_name.as_str()), (4, 64, 2, "m.gguf"));
        assert_eq!(spec.out_path, dir.join("m.imatrix.gguf"));
        assert!(!d.imatrix_running() && !d.imatrix_blocked());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn only_one_heavy_job_at_a_time() {
        let dir = scratch("busy");
        let d = Downloads::new();
        let (id, _) = d.start_imatrix(prepared(&dir, "a.imatrix.gguf", 3), Fake::new("wait")).unwrap();
        assert!(d.imatrix_running() && d.imatrix_blocked());
        let e = d.start_imatrix(prepared(&dir, "b.imatrix.gguf", 3), Fake::new("done")).expect_err("a second matrix");
        assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_imatrix_busy"), "{e}");
        d.cancel_imatrix();
        wait_state(&d, &id, "error").await;
        assert!(!d.imatrix_blocked());
        // a quantization or a conversion in progress blocks it too
        for kind in ["quantize", "convert"] {
            let qid = format!("{kind}:x.gguf");
            d.begin(&qid, if kind == "quantize" { "quantize" } else { "convert" }, 10).unwrap();
            assert!(d.imatrix_blocked(), "{kind}");
            let e = d.start_imatrix(prepared(&dir, "c.imatrix.gguf", 2), Fake::new("done")).expect_err(kind);
            assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_imatrix_busy"), "{kind}: {e}");
            d.cancel_imatrix();
            d.finish(&qid, Ok(()));
        }
        assert!(!d.imatrix_blocked());
        let (id2, _) = d.start_imatrix(prepared(&dir, "c.imatrix.gguf", 2), Fake::new("done")).unwrap();
        wait_state(&d, &id2, "done").await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_cancel_stops_the_job_and_removes_the_partial_file() {
        let dir = scratch("cancel");
        let d = Downloads::new();
        let out = dir.join("k.imatrix.gguf");
        let (id, _) = d.start_imatrix(prepared(&dir, "k.imatrix.gguf", 3), Fake::new("wait")).unwrap();
        // a cancel of the quantizer must not stop this job
        d.cancel_quantize();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(d.imatrix_running(), "only cancel_imatrix stops it");
        d.cancel_imatrix();
        let p = wait_state(&d, &id, "error").await;
        assert_eq!(crate::errcode::code_of(p.message.as_deref().unwrap()).as_deref(), Some("err_imatrix_cancelled"));
        assert!(!out.exists() && !dir.join("k.imatrix.gguf.part").exists(), "the partial files are gone");
        // at shutdown the same cancel is used
        let (id2, _) = d.start_imatrix(prepared(&dir, "k2.imatrix.gguf", 3), Fake::new("wait")).unwrap();
        d.stop_imatrix(Duration::from_secs(10)).await;
        assert!(!d.imatrix_running());
        wait_state(&d, &id2, "error").await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn errors_keep_their_code_and_a_panic_does_not_leave_the_job_running() {
        let dir = scratch("errors");
        let d = Downloads::new();
        for (mode, want, name) in [("crash", "err_imatrix_child_crashed", "e1.imatrix.gguf"), ("plain", "err_imatrix_io", "e2.imatrix.gguf"), ("panic", "err_imatrix_io", "e3.imatrix.gguf")] {
            let (id, _) = d.start_imatrix(prepared(&dir, name, 2), Fake::new(mode)).unwrap();
            let p = wait_state(&d, &id, "error").await;
            assert_eq!(crate::errcode::code_of(p.message.as_deref().unwrap()).as_deref(), Some(want), "{mode}: {:?}", p.message);
            assert!(!d.imatrix_running(), "{mode}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
