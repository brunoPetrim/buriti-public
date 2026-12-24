//! A44: the long-prompt-with-a-changed-tail scenario on a hybrid (Gated DeltaNet) model, whose recurrent state cannot be cut and
//! is restored from the checkpoint ring. A child of `qwen35_tests` (it uses its synthetic model builder). The reuse must reach at
//! least `first_difference - stride`, exactly the newest snapshot not beyond the edit, with logits and state bytes identical to a
//! fresh session. See `a44_reuse_tests.rs` for the plants (10 to 12).

use super::*;
use crate::native::a44_reuse_tests::usage_of;

#[test]
fn a44_reuse_hybrid_ring_scenario() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "a44-reuse");
    let (stride, slots, ctx) = (16usize, 24usize, 512usize);
    let a = toks(300, 5);
    // the last 4 tokens, the last token only, half way, and a position just after a mark
    for (name, d) in [("tail-4", 296usize), ("tail-1", 299), ("half", 150), ("after-mark", 161)] {
        let b = edited(&a, d, a.len(), 40 + d as u32);
        assert_eq!(lcp(&a, &b), d, "{name}: the test needs the first difference at {d}");
        let common = d.min(b.len() - 1);
        let want = expected_kept(a.len(), common, stride, slots);
        assert!(want + stride >= d, "{name}: the ring must be able to reach first_difference - stride ({want} vs {d})");

        let mut fresh = m.new_session(ctx);
        fresh.rec.as_mut().unwrap().set_ring(1, 0);
        let fresh_out = go_raw(&m, &mut fresh, &b, 4);
        assert_eq!(usage_of(&fresh_out).1, 0, "{name}: a fresh session reuses nothing");

        let mut s = m.new_session(ctx);
        s.rec.as_mut().unwrap().set_ring(stride, slots);
        go_raw(&m, &mut s, &a, 4);
        let out = go_raw(&m, &mut s, &b, 4);
        let (prompt_tokens, cached) = usage_of(&out);
        assert_eq!(prompt_tokens, b.len() as u64, "{name}");
        assert!(cached as usize + stride >= d, "{name}: reused {cached}, expected at least {} (first difference {d}, stride {stride})", d - stride);
        assert!(cached as usize <= d && cached <= prompt_tokens, "{name}: reused {cached} past the first difference {d}");
        assert_eq!(cached as usize, want, "{name}: the newest snapshot not beyond the edit is at {want}");
        assert_eq!(s.tokens, fresh.tokens, "{name}: tokens differ");
        assert_eq!(s.logits, fresh.logits, "{name}: logits differ from a fresh session (strict equality)");
        assert_eq!(s.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "{name}: recurrent state differs");
    }
    // a different first token: nothing is reused (no snapshot exists at or before position 0) and the answer is a fresh one
    let mut c0 = a.clone();
    c0[0] = a[0] % 200 + 3;
    assert_ne!(c0[0], a[0]);
    let mut fresh = m.new_session(ctx);
    fresh.rec.as_mut().unwrap().set_ring(1, 0);
    go_raw(&m, &mut fresh, &c0, 4);
    let mut s = m.new_session(ctx);
    s.rec.as_mut().unwrap().set_ring(stride, slots);
    go_raw(&m, &mut s, &a, 4);
    let (_, cached) = usage_of(&go_raw(&m, &mut s, &c0, 4));
    assert_eq!(cached, 0, "a prompt that differs at token 0 reuses nothing");
    assert_eq!(s.tokens, fresh.tokens);
    assert_eq!(s.logits, fresh.logits, "token 0 differs: logits");
    assert_eq!(s.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "token 0 differs: recurrent state");
    drop(m);
    let _ = std::fs::remove_file(&path);
}
