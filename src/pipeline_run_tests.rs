//! The orchestrator without a network (round a23, item 77): stages of a synthetic model run by `Pipeline` must give the BITS of the whole
//! model (logits after the prefill and after every decoded token), reuse the common prefix of the previous prompt correctly, and a stage
//! that fails must clear the memory of what was computed and name the machine.
//!
//! Planted bugs (`BURITI_PLANT_A23_PIPERUN=n`): 1 the old tokens are trusted without being compared with the new prompt
//! (`the_common_prefix_is_reused_only_where_the_tokens_are_the_same`).

use super::*;
use crate::native::model::{lora_tests::prompt, stage_tests::{fx, CTX}, Model};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

fn pipe_of(path: &std::path::Path, cuts: &[usize], n_layer: usize) -> Pipeline {
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(n_layer);
    let stages: Vec<Box<dyn StageRun>> = bounds
        .windows(2)
        .enumerate()
        .map(|(i, b)| {
            let st = Arc::new(Stage::load(path, b[0], b[1], true).unwrap());
            Box::new(LocalRun::new(&format!("stage {i}"), st, CTX, false)) as Box<dyn StageRun>
        })
        .collect();
    Pipeline::new(stages, CTX)
}

/// The whole model, chunked as the pipeline chunks the prompt.
fn whole_prefill(m: &Model, toks: &[u32]) -> (crate::native::model::Session, Vec<f32>) {
    let mut s = m.new_session_kv(CTX, false);
    let mut i = 0;
    while i < toks.len() {
        let end = (i + CHUNK).min(toks.len());
        m.forward_batch(&mut s, &toks[i..end], i, end == toks.len());
        i = end;
    }
    let l = s.logits.clone();
    (s, l)
}

#[test]
fn stages_through_the_pipeline_equal_the_whole_model_bit_for_bit() {
    for arch in ["llama", "qwen2", "qwen3"] {
        let f = fx(arch, 0xa23_0001 + arch.len() as u64);
        let m = Model::load_with(&f.full, true).unwrap();
        for cuts in [&[][..], &[2], &[1, 3], &[1, 2, 3, 4]] {
            let toks = prompt();
            let (mut ws, wl) = whole_prefill(&m, &toks);
            let mut p = pipe_of(&f.full, cuts, 5);
            let pl = p.prefill(&toks).unwrap_or_else(|e| panic!("{arch} {cuts:?}: {e}"));
            assert_eq!(bits(&wl), bits(&pl), "{arch} cuts={cuts:?}: logits after the prefill");
            assert_eq!(p.committed, toks);
            // greedy decoding: the same tokens, and the same logits at every step
            let (mut wl, mut pl) = (wl, pl);
            for step in 0..12 {
                let (a, b) = (argmax(&wl), argmax(&pl));
                assert_eq!(a, b, "{arch} cuts={cuts:?}: token {step} differs");
                let pos = toks.len() + step;
                m.forward_batch(&mut ws, &[a], pos, true);
                wl = ws.logits.clone();
                pl = p.decode(b).unwrap();
                assert_eq!(bits(&wl), bits(&pl), "{arch} cuts={cuts:?}: logits after token {step}");
            }
            assert_eq!(p.committed.len(), toks.len() + 12);
        }
    }
}

/// Records the `start` of every call and passes it on.
struct Spy {
    inner: LocalRun,
    starts: Arc<Mutex<Vec<usize>>>,
}

impl StageRun for Spy {
    fn name(&self) -> String {
        self.inner.name()
    }
    fn forward(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr> {
        self.starts.lock().unwrap().push(start);
        self.inner.forward(input, start, want_logits)
    }
}

#[test]
fn the_common_prefix_is_reused_only_where_the_tokens_are_the_same() {
    let f = fx("qwen2", 0xa23_0002);
    let m = Model::load_with(&f.full, true).unwrap();
    let first = prompt();
    let starts = Arc::new(Mutex::new(Vec::new()));
    let st0 = Arc::new(Stage::load(&f.full, 0, 2, true).unwrap());
    let st1 = Arc::new(Stage::load(&f.full, 2, 5, true).unwrap());
    let mut p = Pipeline::new(vec![Box::new(Spy { inner: LocalRun::new("a", st0, CTX, false), starts: starts.clone() }), Box::new(LocalRun::new("b", st1, CTX, false))], CTX);
    p.prefill(&first).unwrap();
    starts.lock().unwrap().clear();
    // a second prompt that shares 20 tokens with the first and then differs: the KV of positions 20.. must be recomputed
    let mut second: Vec<u32> = first[..20].to_vec();
    second.extend((0..9u32).map(|i| 5 + (i * 11 + 1) % 240));
    let got = p.prefill(&second).unwrap();
    assert_eq!(starts.lock().unwrap().first().copied(), Some(20), "the shared 20 tokens are not computed again");
    let (_, want) = whole_prefill(&m, &second);
    assert_eq!(bits(&got), bits(&want), "the answer after a reused prefix is the answer from scratch");
    assert_eq!(p.committed, second);
    // the same prompt again: only the last token is computed (there must be logits)
    starts.lock().unwrap().clear();
    let again = p.prefill(&second).unwrap();
    assert_eq!(starts.lock().unwrap().first().copied(), Some(second.len() - 1));
    assert_eq!(bits(&again), bits(&want));
    // a prompt that is not shorter than the context is refused with an error, not a panic
    let long: Vec<u32> = (0..CTX as u32).map(|i| 4 + i % 200).collect();
    assert!(matches!(p.prefill(&long), Err(StageErr::Local(_))));
}

/// A stage that works for `ok_calls` calls and then says that the machine is gone.
struct Dying {
    inner: LocalRun,
    ok_calls: usize,
}

impl StageRun for Dying {
    fn name(&self) -> String {
        "the helper".into()
    }
    fn forward(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr> {
        if self.ok_calls == 0 {
            return Err(StageErr::Machine { name: "the helper".into(), why: "connection refused".into() });
        }
        self.ok_calls -= 1;
        self.inner.forward(input, start, want_logits)
    }
}

#[test]
fn a_stage_that_leaves_ends_the_work_names_the_machine_and_clears_the_memory() {
    let f = fx("llama", 0xa23_0003);
    let st0 = Arc::new(Stage::load(&f.full, 0, 3, true).unwrap());
    let st1 = Arc::new(Stage::load(&f.full, 3, 5, true).unwrap());
    // the prompt takes 2 calls (32 + 5 tokens), then 3 decoded tokens work and the 4th finds the helper gone
    let mut p = Pipeline::new(vec![Box::new(LocalRun::new("this", st0, CTX, false)), Box::new(Dying { inner: LocalRun::new("h", st1, CTX, false), ok_calls: 5 })], CTX);
    let toks = prompt();
    let mut l = p.prefill(&toks).unwrap();
    let mut done = 0;
    let err = loop {
        match p.decode(argmax(&l)) {
            Ok(x) => {
                l = x;
                done += 1;
            }
            Err(e) => break e,
        }
    };
    assert_eq!(done, 3);
    assert_eq!(err.machine(), Some("the helper"));
    let msg = crate::errcode::english(&err.message());
    assert!(msg.contains("the helper") && msg.contains("stopped answering"), "{msg}");
    assert_eq!(crate::errcode::code_of(&err.message()).as_deref(), Some("err_stage_lost"));
    assert!(p.committed.is_empty(), "after a failure nothing is trusted: the next prompt starts from position 0");
}

#[test]
fn a_plan_that_is_not_a_chain_from_this_computer_is_refused_before_anything_loads() {
    let t = |lo, hi, remote: bool| Target {
        device_id: "d".into(),
        name: "n".into(),
        lo,
        hi,
        remote: remote.then(|| RemoteSpec { name: "n".into(), base: "http://127.0.0.1:1".into(), token: "t".into() }),
    };
    let args = |targets: Vec<Target>| BuildArgs { model_path: PathBuf::from("none.gguf"), model_id: "x".into(), sha256: "0".repeat(64), ctx: 64, q8: false, targets, open_timeout: Duration::from_secs(1), call_timeout: Duration::from_secs(1) };
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for (why, targets) in [("empty", vec![]), ("first is remote", vec![t(0, 2, true), t(2, 4, true)]), ("does not start at 0", vec![t(1, 2, false)]), ("gap", vec![t(0, 2, false), t(3, 5, true)]), ("later stage is local", vec![t(0, 2, false), t(2, 5, false)])] {
        let r = rt.block_on(build(args(targets)));
        assert!(matches!(r, Err(StageErr::Local(_))), "{why}: {:?}", r.err());
    }
}
