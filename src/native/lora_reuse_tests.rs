//! D127: the KV cache of a conversation (prefix reuse, D76) must never be reused under another set of LoRA adapters: the cached
//! keys and values were computed with the other adapters' branches. Sessions are created by a model and kept; when the model
//! (and with it the adapter set) changes, `run` starts from nothing. Synthetic models and adapters, no files needed.

use super::model::lora_tests::*;
use super::*;

fn greedy() -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
}

fn go(model: &Model, sess: &mut Session, prompt: &[u32], max_new: usize) -> String {
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(model, sess, prompt.to_vec(), max_new, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    crate::native::norm_cached(out)
}

/// What the second request sees, run on a session that the first model filled, against a fresh session of the second model.
/// Returns whether the two are identical in output, tokens, logits and KV bytes.
fn reuse_matches_fresh(first: &Model, second: &Model, p1: &[u32], p2: &[u32]) -> bool {
    let mut fresh = second.new_session(128);
    let want = go(second, &mut fresh, p2, 4);
    let mut s = first.new_session(128);
    go(first, &mut s, p1, 4);
    let got = go(second, &mut s, p2, 4);
    let (rk, rv) = s.kv();
    let (fk, fv) = fresh.kv();
    let n = fresh.tokens.len() * 32;
    let kv_same = (0..rk.len()).all(|l| rk[l][..n] == fk[l][..n] && rv[l][..n] == fv[l][..n]);
    got == want && s.tokens == fresh.tokens && s.logits == fresh.logits && kv_same
}

#[test]
fn a_cache_from_another_adapter_set_is_not_reused() {
    for arch in ["qwen2", "llama"] {
        let f = Files::new("lora-reuse");
        let pq = f.path("q8.gguf");
        write_base(&base_weights(arch, 101), Q8_0, arch, &pq);
        let (px, py) = (f.path("x.gguf"), f.path("y.gguf"));
        write_adapter(&make_adapter(4, 8.0, 102, 0.5, &[F32], false), arch, &px);
        write_adapter(&make_adapter(4, 8.0, 103, 0.5, &[F32], false), arch, &py);
        let load = |ads: &[(std::path::PathBuf, f32)]| {
            let mut m = Model::load_with(&pq, false).unwrap();
            assert!(m.attach_lora(ads).is_empty());
            m
        };
        let (none, mx, my, mx_half) = (load(&[]), load(&[(px.clone(), 1.0)]), load(&[(py.clone(), 1.0)]), load(&[(px.clone(), 0.5)]));
        // a long shared prefix: without the check, 30 of the 37 tokens would be reused
        let p1 = prompt();
        let mut p2 = p1[..30].to_vec();
        p2.extend([7, 8, 9, 10, 11, 12, 13, 14]);
        let cases: [(&str, &Model, &Model); 5] = [("x -> y", &mx, &my), ("x -> none", &mx, &none), ("none -> x", &none, &mx), ("x -> x at another scale", &mx, &mx_half), ("x -> x (same set)", &mx, &mx)];
        for (name, a, b) in cases {
            assert!(reuse_matches_fresh(a, b, &p1, &p2), "{arch}: {name}: a session moved to another adapter set gave a result different from a fresh one");
        }
        // the same set keeps its cache: the second request reuses the shared prefix (what D76 is for)
        let mut s = mx.new_session(128);
        go(&mx, &mut s, &p1, 4);
        let before = s.tokens.len();
        assert!(before >= 37);
        reusable_prefix_is_kept(&mx, &mut s, &p1);

        // teeth: with the check turned off (planted bug) the reuse is WRONG for the cases that changed the set
        PLANT_SKIP_LORA_KEY.with(|c| c.set(true));
        let wrong_xy = !reuse_matches_fresh(&mx, &my, &p1, &p2);
        let wrong_none = !reuse_matches_fresh(&mx, &none, &p1, &p2);
        let wrong_scale = !reuse_matches_fresh(&mx, &mx_half, &p1, &p2);
        PLANT_SKIP_LORA_KEY.with(|c| c.set(false));
        assert!(wrong_xy && wrong_none && wrong_scale, "{arch}: without the check the stale cache should give a wrong answer (x->y {wrong_xy}, x->none {wrong_none}, scale {wrong_scale}): the test would not see the bug");
    }
}

/// A second request on the same model and session still reuses the prefix.
fn reusable_prefix_is_kept(m: &Model, s: &mut Session, p1: &[u32]) {
    let mut p = p1.to_vec();
    p.extend([20, 21, 22]);
    assert_eq!(s.lora_key, m.lora_key());
    // the cache holds the prompt plus what was generated; the common prefix with the new prompt is the whole old prompt
    let common = s.tokens.iter().zip(&p).take_while(|(a, b)| a == b).count();
    assert!(common >= p1.len(), "the setup has no shared prefix");
    let kept = reusable_prefix(s, &p, false, None);
    assert_eq!(kept, common.min(p.len() - 1), "the same adapter set must keep its cache");
}
