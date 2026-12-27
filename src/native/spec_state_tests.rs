//! A68: speculative decoding with a scripted drafter (`spec::test_script`) that is right, wrong or half right at EVERY step, against plain decoding.
//! `identical` is shared by the tests of the architectures (`qwen35_mtp_tests.rs`, `lfm_spec_tests.rs`, gpt-oss below): the text, the tokens, the
//! logits, the KV bytes and the recurrent state must be the same, and so must the next request in the same session.

use super::model::{Model, Session};
use super::{run, spec, Bytes, Kind, Sampling, Stops};
use tokio::sync::mpsc;

pub(crate) fn greedy() -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
}

/// One request with speculative decoding on or off; what the client got, with the reuse counter set to 0.
pub(crate) fn ask(m: &Model, sess: &mut Session, prompt: &[u32], max_new: usize, on: bool) -> String {
    spec::test_force(Some(on));
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    run(m, sess, prompt.to_vec(), max_new, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    spec::test_force(None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    super::norm_cached(out)
}

/// Same tokens, logits, recurrent state and KV rows of the committed positions (layers with a row for every position of the context; a sliding
/// buffer may keep its rows elsewhere, its content is proved by the logits of what follows).
pub(crate) fn same_session(a: &Session, b: &Session, what: &str) {
    assert_eq!(a.tokens, b.tokens, "{what}: tokens differ");
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: logits differ");
    match (&a.rec, &b.rec) {
        (Some(x), Some(y)) => {
            assert_eq!(x.len(), y.len(), "{what}: the recurrent state is at another position");
            assert!(x.bytes() == y.bytes(), "{what}: recurrent state differs");
        }
        (None, None) => {}
        _ => panic!("{what}: one session has a recurrent state"),
    }
    let ((ka, va), (kb, vb)) = (a.kv(), b.kv());
    let full = ka.iter().map(Vec::len).max().unwrap_or(0);
    for l in 0..ka.len() {
        if ka[l].len() < full || full == 0 {
            continue;
        }
        let n = full / a.ctx() * a.tokens.len();
        assert!(ka[l][..n] == kb[l][..n] && va[l][..n] == vb[l][..n], "{what}: KV of layer {l} differs");
    }
}

/// Plain decoding against the scripted drafter, for every prompt; panics at the first difference. Returns (proposed, accepted) per mode.
pub(crate) fn identical(m: &Model, name: &str, ctx: usize, prompts: &[Vec<u32>], max_new: usize) -> [(usize, usize); 3] {
    let mut sum = [(0usize, 0usize); 3];
    for (pi, prompt) in prompts.iter().enumerate() {
        let mut off = m.new_session(ctx);
        let want = ask(m, &mut off, prompt, max_new, false);
        let truth = off.tokens.clone();
        let mut on: Vec<Session> = Vec::new();
        for mode in 0..3u32 {
            let what = format!("{name}, prompt {pi}, drafter {}", ["right", "wrong", "half right"][mode as usize]);
            let mut s = m.new_session(ctx);
            spec::test_script(Some((truth.clone(), mode)));
            let got = ask(m, &mut s, prompt, max_new, true);
            spec::test_script(None);
            let st = spec::last_stats();
            sum[mode as usize].0 += st.proposed;
            sum[mode as usize].1 += st.accepted;
            assert_eq!(got, want, "{what}: the text sent differs");
            same_session(&off, &s, &what);
            on.push(s);
        }
        // the next request continues from the state the speculative one left
        let mut next = truth.clone();
        next.extend(prompt.iter().take(5));
        if next.len() + 4 >= ctx {
            continue;
        }
        let want = ask(m, &mut off, &next, 4, false);
        for (mode, s) in on.iter_mut().enumerate() {
            let what = format!("{name}, prompt {pi}, the request after mode {mode}");
            assert_eq!(ask(m, s, &next, 4, false), want, "{what}: the text sent differs");
            same_session(&off, s, &what);
        }
    }
    eprintln!("{name}: (proposed, accepted) right {:?}, wrong {:?}, half right {:?}", sum[0], sum[1], sum[2]);
    assert!(sum[0].0 > 0 && sum[0].0 == sum[0].1, "{name}: a right drafter is always accepted: {sum:?}");
    assert!(sum[1].0 > 0 && sum[1].1 == 0, "{name}: a wrong drafter never is: {sum:?}");
    assert!(sum[2].1 > 0 && sum[2].1 < sum[2].0, "{name}: a half right drafter is accepted in part: {sum:?}");
    sum
}

pub(crate) fn prompts() -> Vec<Vec<u32>> {
    (0..4u32).map(|p| (0..14 + p * 3).map(|i| (i * 37 + p * 53 + 5) % 250 + 1).collect()).collect()
}

/// gpt-oss (sliding and full attention, routed experts): its batch pass gives the hidden row of every token.
#[test]
fn a68_gpt_oss_speculation_is_identical() {
    use super::model::oss::tests::{mini_model, toks, LOCK, MINI};
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for repack in [false, true] {
        let (m, _) = mini_model(MINI, 5, repack);
        assert!(m.spec_supported() && !m.cut_supported(), "it can chat with drafts, and is still not offered as a draft model");
        let ps: Vec<Vec<u32>> = (0..4).map(|s| toks(12 + s as usize * 3, s + 2)).collect();
        identical(&m, "gpt-oss", 96, &ps, 40);
    }
}

/// The report the "Help us" battery reads: the three sources together, who proposed, and why it stopped.
#[test]
fn a68_report_adds_the_sources() {
    let g = |mut g: spec::Governor, n: usize, p: usize, a: usize| {
        (0..n).for_each(|_| g.outcome(p, a));
        g
    };
    let none = || spec::Governor::default();
    let r = spec::report(&none(), &spec::Governor::for_head(), &spec::Governor::for_draft_model(), false, true, 2.0, 30);
    assert_eq!((r.drafts, r.proposed, r.accepted, r.generated, r.source, r.stopped, r.supported), (0, 0, 0, 30, "none", "", true));
    assert_eq!(r.acceptance(), 0.0);
    let r = spec::report(&none(), &g(spec::Governor::for_head(), 2, 3, 2), &spec::Governor::for_draft_model(), false, true, 2.0, 30);
    assert_eq!((r.drafts, r.proposed, r.accepted, r.source), (2, 6, 4, "mtp"));
    let r = spec::report(&g(none(), 1, 4, 1), &g(spec::Governor::for_head(), 2, 3, 2), &spec::Governor::for_draft_model(), false, true, 2.0, 30);
    assert_eq!((r.drafts, r.proposed, r.accepted, r.source), (3, 10, 5, "mixed"));
    assert_eq!(r.acceptance(), 0.5);
    let r = spec::report(&g(none(), 4, 8, 1), &spec::Governor::for_head(), &spec::Governor::for_draft_model(), false, true, 2.0, 30);
    assert_eq!((r.source, r.stopped), ("lookup", "misses"));
    let r = spec::report(&none(), &spec::Governor::for_head(), &g(spec::Governor::for_draft_model(), 1, 3, 3), true, true, 2.0, 30);
    assert_eq!(r.source, "mtp", "the Gemma 4 assistant is a multi-token-prediction source");
    spec::publish(r);
    assert!(spec::last_report().is_some(), "any finished request leaves a report");
}
