//! One thread against N threads (A19-THREADS-1): the own engine must give EXACTLY the same logits and the same KV bytes whatever the
//! size of the rayon pool (project principle 1: strict equality, no tolerance). Prerequisite of any per-machine thread tuning
//! (`docs/studies-2026-12-17/AUTOTUNE.md`). Synthetic models only (no files): prefill in batch (cut in two pieces, so the 8/4/1
//! activation variants all run) and several decode steps, in pools of 1, 2, 3, 4 and 7 threads (3 and 7 do not divide the rows).
//!
//! Round a20 (A20-THREADS-1) extends it to the forward paths the first version did not touch: Qwen3.5 (the recurrent Gated DeltaNet layers, dense, MoE and
//! Qwen3-Next), the MoE FFN of the `qwen3moe` kind (`moe_token` for one token, `moe_batch` for a batch), MLA (deepseek2) and the Gemma 4 text forward
//! (sliding window with the compacting ring buffer). Compared bit by bit: logits, the whole KV cache, the recurrent state bytes, the ring base.
//! The GPU path is NOT covered (its tests are slow and serialized).
//!
//! Planted bugs (read from the environment, test builds only; the lead runs them from the compiled test executable):
//! `BURITI_PLANT_A19_THREADS=1` (batch attention differs when the pool has more than one thread), `=2` (only with exactly 3 threads),
//! `=3` (decode matvec differs with exactly 3 threads). Each one must make `one_thread_equals_many_threads` fail.
//! `BURITI_PLANT_A20_THREADS`: `=1` (delta rule of the recurrent layers, more than one thread), `=2` (Qwen3.5 attention, exactly 3 threads), `=3` (`moe_batch`, 3 threads),
//! `=4` (`moe_token`, 7 threads), `=5` (MLA attention, more than one thread), `=6` (Gemma 4 attention, exactly 2 threads). `=1`/`=2` must fail
//! `qwen35_family_equals_across_threads`, `=3`/`=4` `moe_equals_across_threads`, `=5` `mla_equals_across_threads`, `=6` `gemma4_equals_across_threads`.

use super::model::golden_tests::{write_model, Gt};
use super::model::gpu_moe_kit::{tmp_path, write_moe, MoeSpec, QkNorm};
use super::model::lora_tests::base_weights;
use super::Model;

const CTX: usize = 128;
const THREADS: [usize; 5] = [1, 2, 3, 4, 7];

fn synth(arch: &str, ty: Gt, qe: bool, repack: bool, seed: u64) -> Model {
    let w = base_weights(arch, seed);
    let path = tmp_path("threads");
    write_model(&w, ty, qe, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

struct Run {
    /// logits after the prefill and after each decode step
    logits: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    kv: Vec<u16>,
    /// recurrent state bytes (Qwen3.5 family; empty for every other model)
    state: Vec<u8>,
    /// first row held by the sliding layers of a Gemma 4 session (0 elsewhere)
    g4_base: usize,
}

/// The same work inside a pool of `threads` threads: a 45-token prompt in two batches (23 + 22), then `steps` greedy decode steps.
fn run_in_pool(m: &Model, threads: usize, steps: usize) -> Run {
    run_in_pool_ctx(m, threads, steps, CTX, false)
}

/// Like `run_in_pool` with the session size; `whole_kv` compares every row of every layer's cache (MLA latent rows, sliding buffers) instead of
/// the first `n * n_kv * head_dim` elements.
fn run_in_pool_ctx(m: &Model, threads: usize, steps: usize, ctx: usize, whole_kv: bool) -> Run {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        assert_eq!(rayon::current_num_threads(), threads);
        let span = 250u32.min(m.cfg.n_vocab as u32 - 5); // 250 for every vocabulary of 255 tokens or more
        let toks: Vec<u32> = (0..45u32).map(|i| 4 + (i * 37 + 11 + (i * i) % 13) % span).collect();
        let mut s = m.new_session(ctx);
        m.forward_batch(&mut s, &toks[..23], 0, false);
        m.forward_batch(&mut s, &toks[23..], 23, true);
        let mut logits = vec![s.logits.clone()];
        let mut tokens = toks.clone();
        for _ in 0..steps {
            let next = s.logits.iter().enumerate().fold((0usize, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
            let pos = tokens.len();
            tokens.push(next);
            m.forward(&mut s, next, pos, true);
            logits.push(s.logits.clone());
        }
        let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
        let n = tokens.len();
        let (k, v) = s.kv();
        let mut kv = Vec::new();
        for l in 0..k.len() {
            if whole_kv {
                kv.extend_from_slice(&k[l]);
                kv.extend_from_slice(&v[l]);
            } else {
                kv.extend_from_slice(&k[l][..(n * kv_dim).min(k[l].len())]);
                kv.extend_from_slice(&v[l][..(n * kv_dim).min(v[l].len())]);
            }
        }
        let state = s.rec.as_ref().map(|r| r.bytes()).unwrap_or_default();
        Run { logits, tokens, kv, state, g4_base: s.g4_base }
    })
}

/// `Err` names the first difference between two runs.
fn same(a: &Run, b: &Run) -> Result<(), String> {
    if a.tokens != b.tokens {
        return Err("the greedy tokens differ".into());
    }
    for (i, (x, y)) in a.logits.iter().zip(&b.logits).enumerate() {
        if x != y {
            let at = x.iter().zip(y).position(|(p, q)| p.to_bits() != q.to_bits()).unwrap_or(0);
            return Err(format!("logits differ at step {i}, index {at}: {} against {}", x[at], y[at]));
        }
    }
    if a.kv != b.kv {
        let at = a.kv.iter().zip(&b.kv).position(|(p, q)| p != q).unwrap_or(0);
        return Err(format!("KV bytes differ at element {at}"));
    }
    if a.state != b.state {
        let at = a.state.iter().zip(&b.state).position(|(p, q)| p != q).unwrap_or(0);
        return Err(format!("recurrent state bytes differ at byte {at}"));
    }
    if a.g4_base != b.g4_base {
        return Err(format!("sliding buffer base differs: {} against {}", a.g4_base, b.g4_base));
    }
    Ok(())
}

#[test]
fn one_thread_equals_many_threads() {
    // (arch, weight type, quantized embedding, repack): the float path, the int8 activation paths and a repacked one
    let cases: [(&str, Gt, bool, bool); 4] = [("llama", Gt::Q8_0, false, true), ("qwen2", Gt::F32, false, false), ("llama", Gt::Q4_0, false, true), ("qwen2", Gt::Q4_1, true, false)];
    let mut failures = Vec::new();
    for (arch, ty, qe, repack) in cases {
        let m = synth(arch, ty, qe, repack, 0x1234_5678);
        let base = run_in_pool(&m, 1, 6);
        assert!(base.logits.iter().all(|l| l.iter().all(|v| v.is_finite())), "{arch} {ty:?}: non-finite logits");
        // the logits must actually move between steps, or the comparison proves nothing
        assert!(base.logits[0] != base.logits[1], "{arch} {ty:?}: the decode step did not change the logits");
        for &n in &THREADS[1..] {
            let r = run_in_pool(&m, n, 6);
            if let Err(e) = same(&base, &r) {
                failures.push(format!("{arch} {ty:?} repack={repack}: 1 thread against {n}: {e}"));
            }
        }
    }
    assert!(failures.is_empty(), "the result depends on the thread count:\n{}", failures.join("\n"));
}

/// The comparison itself has teeth: one flipped bit in the logits or one changed KV element is reported.
#[test]
fn the_comparison_notices_a_single_difference() {
    let m = synth("llama", Gt::Q8_0, false, true, 0x9e37_79b9);
    let a = run_in_pool(&m, 1, 2);
    let b = run_in_pool(&m, 1, 2);
    assert!(same(&a, &b).is_ok(), "two runs with the same pool must be identical");
    let mut c = run_in_pool(&m, 1, 2);
    c.logits[1][3] = f32::from_bits(c.logits[1][3].to_bits() ^ 1);
    assert!(same(&a, &c).unwrap_err().contains("logits"));
    let mut d = run_in_pool(&m, 1, 2);
    d.kv[5] ^= 1;
    assert!(same(&a, &d).unwrap_err().contains("KV"));
}

// ---------------------------------------------------------------- A20-THREADS-1: the other forward paths

/// The 1-thread run of `m` against the runs in 2, 3, 4 and 7 threads; the failures name the first difference. Returns the 1-thread run too.
fn compare_pools(label: &str, m: &Model, ctx: usize, whole_kv: bool) -> (Run, Vec<String>) {
    let base = run_in_pool_ctx(m, 1, 6, ctx, whole_kv);
    assert!(base.logits.iter().all(|l| l.iter().all(|v| v.is_finite())), "{label}: non-finite logits");
    // the logits must move between steps, or the comparison proves nothing
    assert!(base.logits[0] != base.logits[1], "{label}: the decode step did not change the logits");
    let mut failures = Vec::new();
    for &n in &THREADS[1..] {
        let r = run_in_pool_ctx(m, n, 6, ctx, whole_kv);
        if let Err(e) = same(&base, &r) {
            failures.push(format!("{label}: 1 thread against {n}: {e}"));
        }
    }
    (base, failures)
}

/// Qwen3.5: the recurrent Gated DeltaNet layers (conv state and delta state bytes included), dense, MoE and Qwen3-Next.
#[test]
fn qwen35_family_equals_across_threads() {
    use super::model::qwen35::tests::{thread_model, LOCK, THREAD_MODELS};
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    for i in 0..THREAD_MODELS {
        let (name, m) = thread_model(i);
        let (base, f) = compare_pools(name, &m, CTX, true);
        assert!(!base.state.is_empty() && base.state.iter().any(|&b| b != 0), "{name}: the recurrent state is empty, the test would prove nothing");
        failures.extend(f);
    }
    assert!(failures.is_empty(), "the result depends on the thread count:\n{}", failures.join("\n"));
}

/// The MoE FFN of the `qwen3moe` kind: `moe_batch` in the prefill, `moe_token` in the decode; several expert types, with and without the
/// renormalisation of the routing weights (the OLMoE and Granite-MoE switch).
#[test]
fn moe_equals_across_threads() {
    let cases: [(&str, MoeSpec, bool); 3] = [
        ("qwen3moe Q8_0/Q8_0/Q4_0", MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q4_0, QkNorm::PerHead), true),
        ("olmoe shape, no renormalisation", MoeSpec::small(Gt::F32, Gt::Q8_0, Gt::Q8_0, QkNorm::Full), false),
        ("top-1 routing, Q8_0", MoeSpec { ne: 5, nu: 1, ..MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q8_0, QkNorm::Off) }, true),
    ];
    let mut failures = Vec::new();
    for (name, sp, norm) in cases {
        let path = tmp_path("threads-moe");
        write_moe(&sp, &path);
        let mut m = Model::load_with(&path, false).unwrap();
        std::fs::remove_file(&path).ok();
        m.cfg.moe_norm = norm;
        assert!(m.cfg.n_expert > 0 && m.cfg.n_expert_used > 0, "{name}: not a MoE model");
        failures.extend(compare_pools(name, &m, CTX, true).1);
    }
    assert!(failures.is_empty(), "the result depends on the thread count:\n{}", failures.join("\n"));
}

/// MLA (deepseek2): the latent cache, the up-projections folded into the query, the shared and routed experts, with both loader branches.
#[test]
fn mla_equals_across_threads() {
    use super::model::ds2_tests::{locked, thread_model, THREAD_MODELS};
    let failures: Vec<String> = locked(|| {
        let mut failures = Vec::new();
        for i in 0..THREAD_MODELS {
            let m = thread_model(i);
            failures.extend(compare_pools(&format!("deepseek2 model {i}"), &m, CTX, true).1);
        }
        failures
    });
    assert!(failures.is_empty(), "the result depends on the thread count:\n{}", failures.join("\n"));
}

/// Gemma 4 text: sliding window layers on the compacting ring buffer (the buffer must have moved in the run), KV sharing, per-layer embeddings.
#[test]
fn gemma4_equals_across_threads() {
    use super::model::gemma4_tests::{thread_model, THREAD_CTX};
    let mut failures = Vec::new();
    for i in 0..2 {
        let m = thread_model(i);
        let (base, f) = compare_pools(&format!("gemma4 model {i}"), &m, THREAD_CTX, true);
        assert!(base.g4_base > 0, "gemma4 model {i}: the sliding buffer never compacted, the ring path is not exercised");
        failures.extend(f);
    }
    assert!(failures.is_empty(), "the result depends on the thread count:\n{}", failures.join("\n"));
}

/// The new parts of the comparison have teeth too: a changed state byte or ring base is reported.
#[test]
fn the_comparison_notices_a_state_or_ring_difference() {
    let m = synth("llama", Gt::Q8_0, false, true, 0x2545_f491);
    let a = run_in_pool(&m, 1, 1);
    let mut b = run_in_pool(&m, 1, 1);
    b.state = vec![1, 2, 3];
    assert!(same(&a, &b).unwrap_err().contains("state"));
    let mut c = run_in_pool(&m, 1, 1);
    c.g4_base = 9;
    assert!(same(&a, &c).unwrap_err().contains("base"));
}
