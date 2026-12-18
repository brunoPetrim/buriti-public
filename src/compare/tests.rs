//! Unit tests of the comparison with a FAKE backend (no model). Every rule has a planted bug (`BURITI_PLANT_A19_COMPARE=<n>`, test
//! builds only) that at least one test below must catch:
//!   1 the two models run at the same moment       -> one_model_at_a_time_in_order
//!   2 no time limit on an answer                  -> a_model_that_hangs_is_stopped
//!   3 the cancel flag is not looked at between the models -> cancel_stops_before_the_second_model
//!   4 the model loaded before is not put back     -> the_previous_model_is_put_back
//!   5 a put-back is tried when nothing was loaded -> nothing_loaded_before_nothing_to_put_back
//!   6 the speed counts the wait for the first token -> speed_leaves_out_the_first_token
//!   7 a failure of the first model stops the second -> a_failed_model_does_not_stop_the_other
//!   8 the owner check lets a network request through -> owner_only_refuses_the_network
//!   9 an answer is kept whole, whatever its size   -> long_answers_are_cut
//!  10 the same model may be chosen twice          -> the_request_is_checked

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::{api::owner_only, *};

#[derive(Default)]
struct Fake {
    loaded: Option<String>,
    calls: Mutex<Vec<String>>,
    restored: Mutex<Vec<String>>,
    inflight: AtomicUsize,
    max_inflight: AtomicUsize,
    /// the model (name) whose answer fails with "boom"
    fail: Option<String>,
    /// the model whose answer hangs for 2 s (an answer that never ends, as far as the test is concerned)
    hang: Option<String>,
    /// sets this flag while the first model answers, then answers normally
    flag_in_first: Option<Arc<AtomicBool>>,
    /// obeys the cancel flag while it waits
    obey_cancel: bool,
    sleep_ms: u64,
    text_len: usize,
    restore_fails: bool,
}

struct Dec<'a>(&'a AtomicUsize);
impl Drop for Dec<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl Backend for Fake {
    async fn loaded(&self) -> Option<String> {
        self.loaded.clone()
    }
    async fn answer(&self, model: &str, _p: &Params, cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String> {
        let n = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_inflight.fetch_max(n, Ordering::SeqCst);
        let _d = Dec(&self.inflight);
        let first = {
            let mut c = self.calls.lock().unwrap();
            c.push(model.to_string());
            c.len() == 1
        };
        on_loaded(7);
        if first {
            if let Some(f) = &self.flag_in_first {
                f.store(true, Ordering::SeqCst);
            }
        }
        if self.hang.as_deref() == Some(model) {
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        let mut waited = 0;
        while waited < self.sleep_ms {
            if self.obey_cancel && cancel.load(Ordering::SeqCst) {
                return Err(CANCELLED.to_string());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
            waited += 10;
        }
        if self.fail.as_deref() == Some(model) {
            return Err("boom".to_string());
        }
        let text = if self.text_len > 0 { "x".repeat(self.text_len) } else { format!("answer of {model}") };
        Ok(Answer { text, tokens: 11, first_token_ms: Some(1000), total_ms: 3000 })
    }
    async fn restore(&self, model: &str) -> Result<(), String> {
        self.restored.lock().unwrap().push(model.to_string());
        if self.restore_fails {
            Err("no memory".to_string())
        } else {
            Ok(())
        }
    }
}

fn params() -> Params {
    Params { models: ["a.gguf".into(), "b.gguf".into()], prompt: "hi".into(), system: String::new(), temperature: 0.0, max_tokens: 512, answer_timeout: Duration::from_millis(300), load_timeout: Duration::from_millis(100) }
}

async fn go(f: Fake, p: Params, cancel: Arc<AtomicBool>) -> (Fake, View) {
    let r = Runner::new(p, cancel);
    r.run(&f).await;
    let v = r.view_handle().lock().unwrap().clone();
    (f, v)
}

#[tokio::test]
async fn one_model_at_a_time_in_order() {
    let f = Fake { loaded: Some("c.gguf".into()), sleep_ms: 60, ..Default::default() };
    let (f, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(*f.calls.lock().unwrap(), vec!["a.gguf", "b.gguf"], "A first, then B");
    assert_eq!(f.max_inflight.load(Ordering::SeqCst), 1, "never two model requests at once");
    assert_eq!(v.status, "done");
    assert_eq!(v.sides[0].text, "answer of a.gguf");
    assert_eq!(v.sides[1].text, "answer of b.gguf");
    assert_eq!(v.sides[0].load_ms, Some(7));
    assert_eq!((v.sides[0].tokens, v.sides[0].first_token_ms, v.sides[0].total_ms), (11, Some(1000), Some(3000)));
}

#[test]
fn speed_leaves_out_the_first_token() {
    // 11 tokens, the first after 1 s, all of it in 3 s: 10 more tokens in 2 s = 5 per second
    assert_eq!(tokens_per_sec(11, Some(1000), 3000), Some(5.0));
    assert_eq!(tokens_per_sec(1, Some(10), 3000), None, "one token tells nothing about the speed");
    assert_eq!(tokens_per_sec(50, None, 3000), None, "no first token, no speed");
    assert_eq!(tokens_per_sec(50, Some(3000), 3000), None, "no time between the tokens");
    assert_eq!(tokens_per_sec(101, Some(0), 1000), Some(100.0));
}

#[tokio::test]
async fn the_speed_is_in_the_view() {
    let (_, v) = go(Fake::default(), params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(v.sides[0].tok_s, Some(5.0));
    assert_eq!(v.sides[1].tok_s, Some(5.0));
}

#[tokio::test]
async fn the_previous_model_is_put_back() {
    let f = Fake { loaded: Some("c.gguf".into()), ..Default::default() };
    let (f, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"]);
    assert_eq!(v.restore, "restored");
    assert_eq!(v.loaded_before.as_deref(), Some("c.gguf"));
    // also after a failure of a model
    let f = Fake { loaded: Some("c.gguf".into()), fail: Some("b.gguf".into()), ..Default::default() };
    let (f, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"]);
    assert_eq!(v.status, "failed");
    // a put-back that fails is said, not hidden
    let f = Fake { loaded: Some("c.gguf".into()), restore_fails: true, ..Default::default() };
    let (_, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(v.restore, "failed");
    assert_eq!(v.restore_error.as_deref(), Some("no memory"));
    assert_eq!(v.status, "done", "the answers are still valid");
}

#[tokio::test]
async fn nothing_loaded_before_nothing_to_put_back() {
    let (f, v) = go(Fake::default(), params(), Arc::new(AtomicBool::new(false))).await;
    assert!(f.restored.lock().unwrap().is_empty());
    assert_eq!(v.restore, "none");
    assert_eq!(v.loaded_before, None);
}

#[tokio::test]
async fn cancel_stops_before_the_second_model() {
    let flag = Arc::new(AtomicBool::new(false));
    let f = Fake { loaded: Some("c.gguf".into()), flag_in_first: Some(flag.clone()), ..Default::default() };
    let (f, v) = go(f, params(), flag).await;
    assert_eq!(*f.calls.lock().unwrap(), vec!["a.gguf"], "B never started");
    assert_eq!(v.status, "cancelled");
    assert_eq!(v.sides[1].status, "cancelled");
    assert_eq!(*f.restored.lock().unwrap(), vec!["c.gguf"], "the previous model is put back after a cancel too");
}

#[tokio::test]
async fn cancel_during_an_answer() {
    let flag = Arc::new(AtomicBool::new(false));
    let f = Fake { sleep_ms: 5000, obey_cancel: true, ..Default::default() };
    let mut p = params();
    p.answer_timeout = Duration::from_secs(60);
    let r = Runner::new(p, flag.clone());
    let t0 = std::time::Instant::now();
    let setter = async {
        tokio::time::sleep(Duration::from_millis(80)).await;
        flag.store(true, Ordering::SeqCst);
    };
    tokio::join!(r.run(&f), setter);
    assert!(t0.elapsed() < Duration::from_secs(3), "the answer in progress was stopped");
    let v = r.view_handle().lock().unwrap().clone();
    assert_eq!(v.sides[0].status, "cancelled");
    assert_eq!(v.sides[1].status, "cancelled");
    assert_eq!(v.status, "cancelled");
}

#[tokio::test]
async fn a_model_that_hangs_is_stopped() {
    let f = Fake { hang: Some("a.gguf".into()), ..Default::default() };
    let (_, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(v.sides[0].status, "failed");
    assert_eq!(crate::errcode::code_of(v.sides[0].error.as_deref().unwrap()).as_deref(), Some("err_cmp_timeout"));
    assert_eq!(v.sides[1].status, "done", "the other model still answers");
}

#[tokio::test]
async fn a_failed_model_does_not_stop_the_other() {
    let f = Fake { fail: Some("a.gguf".into()), ..Default::default() };
    let (f, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(*f.calls.lock().unwrap(), vec!["a.gguf", "b.gguf"]);
    assert_eq!((v.sides[0].status, v.sides[1].status), ("failed", "done"));
    assert_eq!(v.sides[0].error.as_deref(), Some("boom"));
    assert_eq!(v.status, "failed");
    assert_eq!(v.sides[0].tok_s, None);
}

#[tokio::test]
async fn long_answers_are_cut() {
    let f = Fake { text_len: MAX_ANSWER_CHARS + 500, ..Default::default() };
    let (_, v) = go(f, params(), Arc::new(AtomicBool::new(false))).await;
    assert_eq!(v.sides[0].text.chars().count(), MAX_ANSWER_CHARS);
    assert_eq!(v.sides[0].text_chars, MAX_ANSWER_CHARS + 500);
    assert!(v.sides[0].cut);
}

#[tokio::test]
async fn reaching_the_token_limit_is_said() {
    let mut p = params();
    p.max_tokens = 11; // the fake answers with 11 pieces
    let (_, v) = go(Fake::default(), p, Arc::new(AtomicBool::new(false))).await;
    assert!(v.sides[0].cut);
    let (_, v) = go(Fake::default(), params(), Arc::new(AtomicBool::new(false))).await;
    assert!(!v.sides[0].cut);
}

#[test]
fn the_request_is_checked() {
    let inst: Vec<String> = vec!["a.gguf".into(), "b.gguf".into()];
    let code = |r: Result<(), String>| crate::errcode::code_of(&r.unwrap_err()).unwrap_or_default();
    assert!(validate("a.gguf", "b.gguf", "hello", "", &inst).is_ok());
    assert!(validate(" a.gguf ", "b.gguf", "hello", "be brief", &inst).is_ok());
    assert_eq!(code(validate("a.gguf", "a.gguf", "hello", "", &inst)), "err_cmp_same");
    assert_eq!(code(validate("", "b.gguf", "hello", "", &inst)), "err_cmp_pick");
    assert_eq!(code(validate("a.gguf", "", "hello", "", &inst)), "err_cmp_pick");
    assert_eq!(code(validate("a.gguf", "zzz.gguf", "hello", "", &inst)), "err_cmp_model");
    assert_eq!(code(validate("../a.gguf", "b.gguf", "hello", "", &inst)), "err_cmp_model", "only the listed names, never a path");
    assert_eq!(code(validate("a.gguf", "b.gguf", "  \n", "", &inst)), "err_cmp_prompt");
    assert_eq!(code(validate("a.gguf", "b.gguf", &"x".repeat(MAX_PROMPT_CHARS + 1), "", &inst)), "err_cmp_long");
    assert_eq!(code(validate("a.gguf", "b.gguf", "hello", &"x".repeat(MAX_SYSTEM_CHARS + 1), &inst)), "err_cmp_long_system");
    assert!(validate("a.gguf", "b.gguf", &"x".repeat(MAX_PROMPT_CHARS), "", &inst).is_ok());
}

#[test]
fn owner_only_refuses_the_network() {
    let mut h = axum::http::HeaderMap::new();
    assert!(owner_only(&h).is_ok());
    h.insert("x-buriti-remote", "1".parse().unwrap());
    let e = owner_only(&h).unwrap_err();
    assert_eq!(e.0, axum::http::StatusCode::FORBIDDEN);
    assert_eq!(crate::errcode::code_of(&e.1).as_deref(), Some("err_cmp_owner"));
}
