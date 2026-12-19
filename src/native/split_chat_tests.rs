//! Chat through a split (round a23, item 77): the answer of `split_chat::generate` over stages must be what the engine's own `generate`
//! gives for the whole model (same text, same finish, same usage), with the greedy and with the seeded sampler and a strong repetition
//! penalty; a stage that fails ends the chat with an error chunk that names the computer, and the split stays broken; a stopped split
//! answers nothing more; an unsupported request is refused before anything starts.
//!
//! Planted bugs (`BURITI_PLANT_A23_SPLITCHAT=n`): 1 the stop of the split is not looked at (`stop_ends_the_answer`), 2 the penalties see no
//! recent tokens (`the_chat_equals_the_engine_with_the_greedy_and_the_seeded_sampler`, with `repeat_penalty` 2).

use std::sync::{atomic::AtomicBool, Mutex};

use super::*;
use crate::{
    engine::SamplingOpts,
    native::model::{stage::{Stage, StageIn, StageOut}, stage_tests::fx, Model},
    pipeline_run::{LocalRun, Pipeline, StageInfo, StageRun, Stats},
    stage_client::StageErr,
};

const CTX: usize = 256;

fn request(temperature: f32, seed: Option<u64>, penalty: Option<f32>) -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMsg { role: "user".into(), content: "tell me a short story about a palm tree".into() }],
        temperature: Some(temperature),
        max_tokens: Some(20),
        stop: vec![],
        sampling: SamplingOpts { seed, repeat_penalty: penalty, ..Default::default() },
        images: vec![],
        audios: vec![],
        constraint: None,
    }
}

fn split_of(stages: Vec<Box<dyn StageRun>>, first: Arc<Stage>) -> Split {
    Split {
        pipe: Mutex::new(Pipeline::new(stages, CTX)),
        first,
        model: "synthetic".into(),
        ctx: CTX,
        stages: Vec::<StageInfo>::new(),
        plan: serde_json::Value::Null,
        tps_estimate: 1.0,
        stats: Mutex::new(Stats::default()),
        broken: Mutex::new(None),
        cancel: AtomicBool::new(false),
    }
}

fn two_stages(path: &std::path::Path) -> (Vec<Box<dyn StageRun>>, Arc<Stage>) {
    let a = Arc::new(Stage::load(path, 0, 2, true).unwrap());
    let b = Arc::new(Stage::load(path, 2, 5, true).unwrap());
    (vec![Box::new(LocalRun::new("this computer", a.clone(), CTX, false)), Box::new(LocalRun::new("second", b, CTX, false))], a)
}

/// Everything the chunks said: the text, the finish reason, the usage and the error code (if any).
#[derive(Debug, PartialEq)]
struct Said {
    text: String,
    finish: Option<String>,
    usage: Option<(u64, u64)>,
    error: Option<(String, Vec<String>)>,
}

fn drain(rx: &mut mpsc::Receiver<Bytes>) -> Said {
    let mut said = Said { text: String::new(), finish: None, usage: None, error: None };
    while let Ok(b) = rx.try_recv() {
        let s = String::from_utf8_lossy(&b).to_string();
        let Some(j) = s.trim().strip_prefix("data: ") else { continue };
        if j == "[DONE]" {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(j).unwrap();
        if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
            said.text.push_str(t);
        }
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
            said.finish = Some(f.to_string());
        }
        if v["usage"].is_object() {
            said.usage = Some((v["usage"]["prompt_tokens"].as_u64().unwrap(), v["usage"]["completion_tokens"].as_u64().unwrap()));
        }
        if let Some(e) = v.get("buriti_error") {
            said.error = Some((e["code"].as_str().unwrap_or("").to_string(), e["args"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()));
        }
    }
    said
}

#[test]
fn the_chat_equals_the_engine_with_the_greedy_and_the_seeded_sampler() {
    for arch in ["qwen2", "llama"] {
        let f = fx(arch, 0xa23_c4a7);
        let m = Model::load_with(&f.full, true).unwrap();
        for (name, temperature, seed, penalty) in [("greedy", 0.0, None, None), ("seeded", 0.9, Some(7u64), None), ("strong penalty", 0.0, None, Some(2.0f32))] {
            let req = request(temperature, seed, penalty);
            // the engine's own loop over the whole model
            let (tx, mut rx) = mpsc::channel::<Bytes>(4096);
            let mut sess = m.new_session(CTX);
            super::super::generate(&m, None, None, &mut sess, &req, &tx, None);
            let want = drain(&mut rx);
            // the split: two stages in this process
            let (stages, first) = two_stages(&f.full);
            let split = split_of(stages, first);
            let (tx, mut rx) = mpsc::channel::<Bytes>(4096);
            generate(&split, &req, &tx);
            let got = drain(&mut rx);
            assert!(want.usage.is_some() && want.usage.unwrap().1 >= 1, "{arch} {name}: the reference answer is empty: {want:?}");
            assert_eq!(got, want, "{arch} {name}");
            assert!(split.broken().is_none());
            assert_eq!(split.stats.lock().unwrap().answers, 1);
            // the same conversation again: the stages keep their KV and only the new tokens are computed, with the same answer
            let (tx, mut rx) = mpsc::channel::<Bytes>(4096);
            generate(&split, &req, &tx);
            assert_eq!(drain(&mut rx), want, "{arch} {name}: the second answer after reusing the prefix");
        }
    }
}

/// A second stage that is gone from the first call.
struct Gone {
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl StageRun for Gone {
    fn name(&self) -> String {
        "Laptop B".into()
    }
    fn forward(&mut self, _input: StageIn<'_>, _start: usize, _want: bool) -> Result<StageOut, StageErr> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(StageErr::Machine { name: "Laptop B".into(), why: "connection refused".into() })
    }
}

#[test]
fn a_helper_that_is_gone_ends_the_chat_with_an_error_that_names_it() {
    let f = fx("qwen2", 0xa23_c4a8);
    let a = Arc::new(Stage::load(&f.full, 0, 2, true).unwrap());
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let split = split_of(vec![Box::new(LocalRun::new("this computer", a.clone(), CTX, false)), Box::new(Gone { calls: calls.clone() })], a);
    let (tx, mut rx) = mpsc::channel::<Bytes>(64);
    generate(&split, &request(0.0, None, None), &tx);
    let said = drain(&mut rx);
    let (code, args) = said.error.clone().expect("the chunk carries the error");
    assert_eq!((code.as_str(), args.first().map(String::as_str)), ("err_stage_lost", Some("Laptop B")), "{said:?}");
    assert!(said.text.contains("Laptop B") && said.finish.as_deref() == Some("stop"), "{said:?}");
    assert!(split.broken().is_some(), "the split is marked broken");
    // the next question does not try the dead machine again: the same error at once
    let before = calls.load(std::sync::atomic::Ordering::SeqCst);
    let (tx, mut rx) = mpsc::channel::<Bytes>(64);
    generate(&split, &request(0.0, None, None), &tx);
    let again = drain(&mut rx);
    assert_eq!(again.error.map(|e| e.0).as_deref(), Some("err_stage_lost"));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), before, "a broken split does not call its stages");
}

#[test]
fn stop_ends_the_answer() {
    let f = fx("qwen2", 0xa23_c4a9);
    let (stages, first) = two_stages(&f.full);
    let split = split_of(stages, first);
    split.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    let (tx, mut rx) = mpsc::channel::<Bytes>(64);
    generate(&split, &request(0.0, None, None), &tx);
    let said = drain(&mut rx);
    assert_eq!(said.finish, None, "a cancelled answer sends no finish block: {said:?}");
    assert!(said.text.is_empty() && said.usage.is_none(), "{said:?}");
}

#[test]
fn what_a_split_cannot_do_is_refused_before_anything_starts() {
    let f = fx("qwen2", 0xa23_c4aa);
    let (stages, first) = two_stages(&f.full);
    let split = Arc::new(split_of(stages, first));
    let mut req = request(0.0, None, None);
    req.sampling.logprobs = Some(3);
    let err = answer(split.clone(), req).err().expect("log-probabilities are not supported across computers");
    assert_eq!(crate::errcode::code_of(&err).as_deref(), Some("err_split_unsupported"));
    assert_eq!(split.stats.lock().unwrap().answers, 0);
}
