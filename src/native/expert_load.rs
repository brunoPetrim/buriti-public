//! DS-6 (A55): how many tokens each expert of each mixture-of-experts layer received in the last answer.
//!
//! The counter is OFF by default and costs one relaxed atomic load per MoE layer when it is off (the callers test `enabled()` once
//! per layer and then call `record_token` or `record_batch`). It only READS the router decisions the engine already made (the `picks` of
//! `moe_select` / the `users` lists of the batch path); it never changes a value the engine computes, so the logits are bit-identical
//! with the counter on and off (a test of `synth_ref_tests.rs` and `ds2_tests.rs` compares the bits).
//!
//! The counts live in a side structure, one global per process (the own engine holds one model that answers at a time). A new answer
//! of the chat starts them again (`begin_answer`, called by `NativeEngine::chat`); the owner's page reads them with
//! `GET /api/memory/experts` and switches the counter with `POST /api/memory/experts` (`src/memory_panel.rs`).
//!
//! Scope: the layers whose caller knows its layer index: the generic MoE path (Qwen3-MoE, OLMoE, Granite-MoE, ...: `moe_token_l` and
//! `moe_batch_l` of `model.rs`) and DeepSeek-V2/V3 (`moe_batch_ds2`). The other MoE families (Qwen3.5 MoE, Qwen4, gpt-oss, GLM, Laguna,
//! LFM2-MoE, Gemma 4) are not counted yet.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;

static ON: AtomicBool = AtomicBool::new(false);
static LOAD: Mutex<Load> = Mutex::new(Load { layers: Vec::new() });

/// What one layer received: the tokens that went through its router and, per expert, how many of them picked it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub tokens: u64,
    pub experts: Vec<u64>,
}

/// The counts of every layer, indexed by the layer number of the model (a layer that has no experts stays empty).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Load {
    pub layers: Vec<Layer>,
}

/// Planted bugs (test builds only): `BURITI_PLANT_A55_EXLOAD=n`. 1 only the first pick of a token is counted; 2 the batch path
/// counts every expert on its neighbour; 3 the counter changes the result of a token (the logits differ); 4 switching it off does not
/// stop the counting.
#[cfg(test)]
pub(crate) fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A55_EXLOAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant() -> u32 {
    0
}

/// One relaxed load: the hook of a MoE layer calls this first and does nothing more when it is false.
#[inline]
pub fn enabled() -> bool {
    ON.load(Relaxed)
}

pub fn set_enabled(on: bool) {
    if !on && plant() == 4 {
        return; // planted: the switch does not switch off
    }
    ON.store(on, Relaxed);
}

pub fn reset() {
    LOAD.lock().unwrap_or_else(|e| e.into_inner()).layers.clear();
}

/// A new answer begins: with the counter on, the counts of the previous answer are dropped.
pub fn begin_answer() {
    if enabled() {
        reset();
    }
}

pub fn snapshot() -> Load {
    LOAD.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn add(layer: usize, n_expert: usize, tokens: u64, fill: impl FnOnce(&mut [u64])) {
    #[cfg(test)]
    {
        if !test_mine() {
            return;
        }
    }
    if layer > 4096 || n_expert > 65536 {
        return; // a corrupt layout must not make the side structure grow without bound
    }
    let mut g = LOAD.lock().unwrap_or_else(|e| e.into_inner());
    if g.layers.len() <= layer {
        g.layers.resize(layer + 1, Layer::default());
    }
    let l = &mut g.layers[layer];
    if l.experts.len() < n_expert {
        l.experts.resize(n_expert, 0);
    }
    l.tokens += tokens;
    fill(&mut l.experts);
}

/// One token of `layer` went to `picks` (expert index, weight).
pub fn record_token(layer: usize, n_expert: usize, picks: &[(usize, f32)]) {
    let take = if plant() == 1 { 1 } else { picks.len() };
    add(layer, n_expert, 1, |c| {
        for (e, _) in picks.iter().take(take) {
            if let Some(x) = c.get_mut(*e) {
                *x += 1;
            }
        }
    });
}

/// `n_tokens` tokens of `layer` were routed at once: `users[e]` lists the (token, weight) pairs sent to expert `e`.
pub fn record_batch(layer: usize, n_tokens: usize, n_expert: usize, users: &[Vec<(usize, f32)>]) {
    add(layer, n_expert, n_tokens as u64, |c| {
        let n = c.len();
        for (e, list) in users.iter().enumerate() {
            let at = if plant() == 2 && n > 0 { (e + 1) % n } else { e };
            if let Some(x) = c.get_mut(at) {
                *x += list.len() as u64;
            }
        }
    });
}

// ------------------------------------------------------------------------------------------------ test isolation

/// While a test holds a `TestGuard`, only ITS thread feeds the counters (the other tests of the process run MoE forwards in parallel and
/// the counter is a global); the guard switches the counter on, empty, and off again on drop.
#[cfg(test)]
static OWNER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);
#[cfg(test)]
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
fn test_mine() -> bool {
    match *OWNER.lock().unwrap_or_else(|e| e.into_inner()) {
        None => true,
        Some(id) => id == std::thread::current().id(),
    }
}

#[cfg(test)]
pub(crate) struct TestGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

/// Takes the test lock, claims the counters for this thread, empties them and leaves the counter OFF (the test switches it on).
#[cfg(test)]
pub(crate) fn test_guard() -> TestGuard {
    let g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    *OWNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::thread::current().id());
    ON.store(false, Relaxed);
    reset();
    TestGuard(g)
}

/// The counts as a `n_layer x n_expert` matrix (a layer the counter never saw is all zeros), for the tests that compare them with a reference.
#[cfg(test)]
pub(crate) fn matrix(load: &Load, n_layer: usize, n_expert: usize) -> Vec<Vec<u64>> {
    (0..n_layer).map(|l| load.layers.get(l).filter(|x| !x.experts.is_empty()).map(|x| x.experts.clone()).unwrap_or_else(|| vec![0; n_expert])).collect()
}

/// Sum of the absolute differences of two count matrices.
#[cfg(test)]
pub(crate) fn distance(a: &[Vec<u64>], b: &[Vec<u64>]) -> u64 {
    a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p.abs_diff(*q)).sum::<u64>()).sum()
}

#[cfg(test)]
impl Drop for TestGuard {
    fn drop(&mut self) {
        ON.store(false, Relaxed);
        reset();
        *OWNER.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_picks_and_tokens_per_layer() {
        let _g = test_guard();
        set_enabled(true);
        record_token(2, 4, &[(1, 0.6), (3, 0.4)]);
        record_token(2, 4, &[(1, 0.5), (0, 0.5)]);
        let users = vec![vec![(0, 1.0), (1, 1.0)], vec![], vec![(1, 1.0)], vec![]];
        record_batch(5, 2, 4, &users);
        let s = snapshot();
        assert_eq!(s.layers.len(), 6);
        assert_eq!(s.layers[2], Layer { tokens: 2, experts: vec![1, 2, 0, 1] });
        assert_eq!(s.layers[5], Layer { tokens: 2, experts: vec![2, 0, 1, 0] });
        assert!(s.layers[0].experts.is_empty() && s.layers[0].tokens == 0, "a layer that was never routed stays empty");
        reset();
        assert!(snapshot().layers.is_empty());
    }

    #[test]
    fn begin_answer_clears_only_when_on_and_off_means_not_counting() {
        let _g = test_guard();
        record_token(0, 2, &[(0, 1.0)]);
        // the hooks of the engine test `enabled()` first; a caller that skips the test and records anyway is what `begin_answer` must not mask
        begin_answer();
        assert_eq!(snapshot().layers.len(), 1, "off: begin_answer leaves the counts alone");
        set_enabled(true);
        begin_answer();
        assert!(snapshot().layers.is_empty(), "on: a new answer starts from zero");
        set_enabled(false);
        assert!(!enabled(), "switching off must switch off");
    }

    #[test]
    fn a_wild_layout_does_not_grow_the_structure() {
        let _g = test_guard();
        record_token(1_000_000, 4, &[(0, 1.0)]);
        record_token(0, 10_000_000, &[(0, 1.0)]);
        assert!(snapshot().layers.is_empty());
    }
}
