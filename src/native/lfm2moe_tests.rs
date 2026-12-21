//! Tests of the MoE variant `lfm2moe` (Liquid LFM2-8B-A1B and kin) on tiny synthetic models (F32 weights): the first layers are dense, the others route over
//! experts with a SIGMOID router and a correction bias (`exp_probs_b`), normalised weights, SiLU experts, no shared expert. The reference (`moe_ffn_ref` in
//! `lfm2_tests.rs`) is written in f64 from the rule, not from the engine. NOTHING here was compared with llama.cpp or run on a real LFM2-MoE file (round a21,
//! s29: no compile, no model); the router rule is the one `laguna/router.rs` documents for llama.cpp's `build_moe_ffn` with sigmoid gating.
//!
//! Planted defects (ids of `PLANT`, from the test executable also `BURITI_PLANT_A21_LFM2=<id>`): 108 selection without the bias, 109 the bias also added to
//! the weights, 110 weights not normalised, 111 gate and up projections of the experts swapped, 112 weights scaled in the batch path only; A35 (from the test
//! executable `BURITI_PLANT_A35_LFMMOE=<id>`): 350 one expert too many (top-k + 1), 351 the down projection of the neighbouring expert.

use super::*;

const N_EXP: usize = 4;
const N_FF_EXP: usize = 24;

fn lock() -> std::sync::MutexGuard<'static, ()> {
    super::super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The weights of the dense model, then the layers from `n_dense` on get a router, its bias and the stacked experts instead of the dense FFN.
pub(super) fn make_weights_moe(sp: Spec, n_dense: usize, seed: u64) -> Vec<T> {
    fn gen(n: usize, scale: f32, s: &mut u64) -> Vec<f32> {
        (0..n).map(|_| lcg(s) * scale).collect()
    }
    let mut w = make_weights(sp, seed);
    let e = sp.n_embd;
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let k = 1.5 / (e as f32).sqrt();
    let kd = 1.5 / (N_FF_EXP as f32).sqrt();
    for i in n_dense..sp.kv.len() {
        w.retain(|t| ![format!("blk.{i}.ffn_gate.weight"), format!("blk.{i}.ffn_up.weight"), format!("blk.{i}.ffn_down.weight")].contains(&t.name));
        w.push(T { name: format!("blk.{i}.ffn_gate_inp.weight"), dims: vec![e, N_EXP], data: gen(N_EXP * e, k * 2.5, &mut s) });
        w.push(T { name: format!("blk.{i}.exp_probs_b.bias"), dims: vec![N_EXP], data: gen(N_EXP, 0.4, &mut s) });
        w.push(T { name: format!("blk.{i}.ffn_gate_exps.weight"), dims: vec![e, N_FF_EXP, N_EXP], data: gen(N_EXP * N_FF_EXP * e, k * 1.7, &mut s) });
        w.push(T { name: format!("blk.{i}.ffn_up_exps.weight"), dims: vec![e, N_FF_EXP, N_EXP], data: gen(N_EXP * N_FF_EXP * e, k * 1.7, &mut s) });
        w.push(T { name: format!("blk.{i}.ffn_down_exps.weight"), dims: vec![N_FF_EXP, e, N_EXP], data: gen(N_EXP * e * N_FF_EXP, kd * 1.7, &mut s) });
    }
    w
}

pub(super) fn moe_opts(sp: Spec, n_dense: usize) -> Opts {
    Opts {
        arch: "lfm2moe",
        extra: vec![("expert_count", N_EXP as u32), ("expert_used_count", MOE_USED as u32), ("expert_feed_forward_length", N_FF_EXP as u32), ("leading_dense_block_count", n_dense as u32), ("expert_gating_func", 2)],
        ..opts_of(sp)
    }
}

fn load_moe(sp: Spec, n_dense: usize, seed: u64, tag: &str) -> (Model, Vec<T>, std::path::PathBuf) {
    let w = make_weights_moe(sp, n_dense, seed);
    let path = tmp_path(tag);
    write_gguf(sp, &w, &path, &moe_opts(sp, n_dense));
    let m = Model::load_with(&path, false).expect("load the synthetic LFM2-MoE GGUF");
    (m, w, path)
}

/// Largest difference between the engine's logits (token by token AND in batches) and the f64 reference.
fn moe_vs_ref(sp: Spec, n_dense: usize, seed: u64, ntok: usize, plant: u32) -> (f64, f64, f64) {
    let (m, w, path) = load_moe(sp, n_dense, seed, "ref");
    let tk = toks(ntok, seed as u32);
    let want = ref_logits(sp, &w, &tk);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    PLANT.store(plant, Relaxed);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [5usize, 4, ntok - 9] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    PLANT.store(0, Relaxed);
    let diff = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    let r = (diff(&a.logits), diff(&b.logits), scale);
    drop(m);
    let _ = std::fs::remove_file(&path);
    r
}

#[test]
fn lfm2moe_matches_naive_f64_reference() {
    let _g = lock();
    // (spec, dense leading layers): conv conv | ATTN conv ATTN routed; ATTN | conv conv ATTN routed
    for (sp, nd, seed) in [(SMALL, 2usize, 7u64), (OTHER, 1, 9)] {
        let (d1, d2, scale) = moe_vs_ref(sp, nd, seed, 14, 0);
        eprintln!("lfm2moe layers={} dense={nd}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2})", sp.kv.len());
        assert!(d1 < tol(scale), "token by token is far from the reference: {d1} (tol {})", tol(scale));
        assert!(d2 < tol(scale), "batch is far from the reference: {d2}");
    }
}

/// A defect planted in each piece of the router and the experts: the test above must fail (principle 3).
#[test]
fn lfm2moe_planted_bugs_are_caught() {
    let _g = lock();
    let names = [
        (108, "the correction bias left out of the expert selection"),
        (109, "the bias also added to the weights"),
        (110, "weights not normalised"),
        (111, "gate and up projections of the experts swapped"),
        (350, "one expert too many (top-k plus one)"),
        (351, "the down projection of the neighbouring expert"),
    ];
    for (sp, nd, seed) in [(SMALL, 2usize, 7u64), (OTHER, 1, 9)] {
        for (id, what) in names {
            let (d1, _d2, scale) = moe_vs_ref(sp, nd, seed, 14, id);
            eprintln!("lfm2moe defect {id} ({what}): diff {d1:.3e} (tol {:.1e})", tol(scale));
            assert!(d1 > 3.0 * tol(scale), "the defect '{what}' was NOT detected (diff {d1})");
        }
    }
}

/// Principle 1 for the routed layers: batch prefill identical to token by token (logits, KV bytes, state bytes).
fn moe_strict(sp: Spec, nd: usize, ntok: usize) -> (bool, bool, bool) {
    let (m, _w, path) = load_moe(sp, nd, 21, "batch");
    let tk = toks(ntok, 3);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [8usize, 3, ntok - 11] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    let logits_eq = a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits());
    let kv = sp.n_kv * sp.hd();
    let kv_eq = (0..sp.kv.len()).all(|l| a.k[l].len() == b.k[l].len() && (a.k[l].is_empty() || (a.k[l][..ntok * kv] == b.k[l][..ntok * kv] && a.v[l][..ntok * kv] == b.v[l][..ntok * kv])));
    let state_eq = a.rec.as_ref().unwrap().bytes() == b.rec.as_ref().unwrap().bytes();
    drop(m);
    let _ = std::fs::remove_file(&path);
    (logits_eq, kv_eq, state_eq)
}

#[test]
fn lfm2moe_batch_equals_sequential_strict() {
    let _g = lock();
    for (sp, nd) in [(SMALL, 2usize), (OTHER, 1)] {
        let (l, kv, st) = moe_strict(sp, nd, 21);
        assert!(l, "batch logits differ (bit by bit) from token by token");
        assert!(kv, "batch KV bytes differ from token by token");
        assert!(st, "batch state bytes differ from token by token");
    }
}

#[test]
fn lfm2moe_batch_only_defect_is_caught() {
    let _g = lock();
    PLANT.store(112, Relaxed);
    let (l, kv, st) = moe_strict(SMALL, 2, 21);
    PLANT.store(0, Relaxed);
    eprintln!("lfm2moe defect 112 (weights scaled in the batch path only): logits equal={l}, KV equal={kv}, state equal={st}");
    assert!(!(l && kv && st), "a batch-only change of the expert weights was NOT detected by the strict equality");
}

/// The loader: which layers are dense and which routed, the config the engine keeps, and every refusal.
#[test]
fn lfm2moe_loader_layout_and_refusals() {
    let _g = lock();
    let (m, _w, path) = load_moe(SMALL, 2, 3, "layout");
    let q = m.q35.as_ref().unwrap();
    assert!(q.lfm);
    let kinds: Vec<bool> = q.layers.iter().map(|l| matches!(l.ffn, Ffn::MoeSig(_))).collect();
    assert_eq!(kinds, vec![false, false, true, true, true], "the first two layers are dense, the rest routed");
    assert_eq!((m.cfg.n_expert, m.cfg.n_expert_used, m.cfg.moe_norm), (N_EXP, MOE_USED, MOE_NORM));
    assert_eq!(m.cfg.n_ff, 96, "the dense width comes from the dense layers");
    assert_eq!(q.state_bytes(), 3 * 64 * 2 * 4, "three convolution layers; the experts add no state");
    if let Ffn::MoeSig(s) = &q.layers[2].ffn {
        assert_eq!((s.moe.experts.len(), s.n_ff, s.bias.len(), s.route.k), (N_EXP, N_FF_EXP, N_EXP, MOE_USED));
    }
    drop(m);
    let _ = std::fs::remove_file(&path);

    let p = tmp_path("bad");
    let refuse = |w: &[T], o: &Opts, what: &str| {
        write_gguf(SMALL, w, &p, o);
        assert!(Model::load_with(&p, false).is_err(), "{what} must be an error");
    };
    let good = || make_weights_moe(SMALL, 2, 3);
    let mo = || moe_opts(SMALL, 2);
    let with = |extra: Vec<(&'static str, u32)>| Opts { extra, ..mo() };
    refuse(&good(), &with(vec![("expert_count", 0), ("expert_used_count", 2), ("expert_feed_forward_length", N_FF_EXP as u32)]), "no experts");
    refuse(&good(), &with(vec![("expert_count", N_EXP as u32), ("expert_used_count", N_EXP as u32 + 1), ("expert_feed_forward_length", N_FF_EXP as u32)]), "more experts used than exist");
    refuse(&good(), &with(vec![("expert_count", N_EXP as u32), ("expert_used_count", 2)]), "a missing expert width");
    refuse(&good(), &with(vec![("expert_count", N_EXP as u32), ("expert_used_count", 2), ("expert_feed_forward_length", N_FF_EXP as u32), ("expert_gating_func", 1)]), "the softmax router");
    let mut w = good();
    w.retain(|t| t.name != "blk.3.exp_probs_b.bias");
    refuse(&w, &mo(), "a routed layer without the correction bias");
    let mut w = good();
    w.retain(|t| t.name != "blk.2.ffn_down_exps.weight");
    refuse(&w, &mo(), "a routed layer without the down experts");
    let mut w = good();
    w.retain(|t| t.name != "blk.0.ffn_up.weight");
    refuse(&w, &mo(), "a dense layer without its FFN tensors");
    let mut w = good();
    {
        let t = w.iter_mut().find(|t| t.name == "blk.4.ffn_gate_exps.weight").unwrap();
        t.dims = vec![64, N_FF_EXP + 8, N_EXP];
        t.data = vec![0.0; 64 * (N_FF_EXP + 8) * N_EXP];
    }
    refuse(&w, &mo(), "experts of another width than the header says");
    let mut w = good();
    {
        let t = w.iter_mut().find(|t| t.name == "blk.2.exp_probs_b.bias").unwrap();
        t.dims = vec![N_EXP - 1];
        t.data.truncate(N_EXP - 1);
    }
    refuse(&w, &mo(), "a correction bias with one value too few");
    let _ = std::fs::remove_file(&p);
}

/// A35: the ring of checkpoints snapshots the convolution state of a MoE file too (the routed layers add no state): a prompt edited at any position restarts
/// from the newest snapshot and gives the same text, logits and state bytes as a clean run.
#[test]
fn lfm2moe_ring_restores_the_convolution_state() {
    let _g = lock();
    let (m, _w, path) = load_moe(SMALL, 2, 11, "moe-ring");
    let a = toks(60, 5);
    for (edit_at, expect) in [(10usize, 0usize), (25, 16), (41, 32), (58, 48)] {
        let mut b = a.clone();
        b[edit_at] = (b[edit_at] + 7) % 250 + 1;
        let mut fresh = m.new_session(128);
        fresh.rec.as_mut().unwrap().set_ring(1, 0);
        let want = go(&m, &mut fresh, &b, 3);
        let mut s = m.new_session(128);
        s.rec.as_mut().unwrap().set_ring(16, 4);
        go(&m, &mut s, &a, 3);
        let kept = reusable_prefix(&mut s, &b, false, None);
        assert_eq!(kept, expect, "edit at {edit_at}: the ring must give the newest snapshot not beyond the edit");
        let got = go(&m, &mut s, &b, 3);
        assert_eq!(got, want, "edit at {edit_at}: text differs after a restore from the ring");
        assert_eq!(s.logits, fresh.logits, "edit at {edit_at}: logits differ after a restore from the ring");
        assert_eq!(s.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "edit at {edit_at}: state differs after a restore from the ring");
    }
    drop(m);
    let _ = std::fs::remove_file(&path);
}
