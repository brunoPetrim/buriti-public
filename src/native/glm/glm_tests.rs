//! Tests of the GLM-5.3 building blocks against independent f64 references written from the llama.cpp b12606 graphs, each with
//! planted defects that the comparison must catch (CLAUDE.md principles 1 and 3). Synthetic data only: nothing here proves a real model.

use super::{dsa, hc, indexer_is_full, planted, swiglu_clamp, LOCK, PLANT};
use crate::native::mla::{self, MlaDims, MlaUp};
use std::sync::atomic::Ordering::SeqCst;

pub(crate) struct Rng(pub u64);
impl Rng {
    pub fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn v(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        PLANT.store(0, SeqCst);
    }
}

/// Runs `f` with defect `plant` active (0 = none), under the lock.
pub(crate) fn guard<F: FnOnce() -> Result<(), String>>(plant: u32, f: F) -> Result<(), String> {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _r = Reset;
    PLANT.store(plant, SeqCst);
    f()
}

/// `f` must pass with no defect and fail with each of `plants`.
pub(crate) fn clean_and_teeth(plants: &[u32], f: impl Fn() -> Result<(), String>) {
    if let Err(e) = guard(0, &f) {
        panic!("clean run failed: {e}");
    }
    for &p in plants {
        assert!(guard(p, &f).is_err(), "planted defect {p} was NOT caught");
    }
}

pub(crate) fn close(what: &str, got: &[f32], want: &[f64], tol: f64) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: length {} vs {}", got.len(), want.len()));
    }
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || (g as f64 - w).abs() > tol * (1.0 + w.abs()) {
            return Err(format!("{what}[{i}]: {g} vs {w}"));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ hyper-connections

struct HcData {
    d: hc::HcDims,
    fn_: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
    x: Vec<f32>,
}

fn hc_data(seed: u64) -> HcData {
    let mut r = Rng(seed);
    let e = 16;
    HcData {
        d: hc::HcDims { e, eps: 1e-6, rms_eps: 1e-5, iters: 20 },
        fn_: r.v(hc::MIX * hc::HC * e, 0.4),
        base: r.v(hc::MIX, 1.5),
        scale: vec![0.9, 0.7, 1.3],
        x: r.v(hc::HC * e, 3.0),
    }
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// f64 reference: returns (cur, post, comb[dst][src]).
fn hc_pre_ref(h: &HcData) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let (e, hcn) = (h.d.e, 4usize);
    let x: Vec<f64> = h.x.iter().map(|&v| v as f64).collect();
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + h.d.rms_eps as f64).sqrt();
    let mixes: Vec<f64> = (0..24).map(|j| (0..hcn * e).map(|i| h.fn_[j * hcn * e + i] as f64 * x[i] * inv).sum()).collect();
    let (s0, s1, s2) = (h.scale[0] as f64, h.scale[1] as f64, h.scale[2] as f64);
    let pre: Vec<f64> = (0..4).map(|i| sig(mixes[i] * s0 + h.base[i] as f64) + h.d.eps as f64).collect();
    let post: Vec<f64> = (0..4).map(|i| 2.0 * sig(mixes[4 + i] * s1 + h.base[4 + i] as f64)).collect();
    // comb[dst][src] = flat[dst + 4 * src]
    let mut c = vec![vec![0f64; 4]; 4];
    for dst in 0..4 {
        for src in 0..4 {
            c[dst][src] = mixes[8 + dst + 4 * src] * s2 + h.base[8 + dst + 4 * src] as f64;
        }
    }
    let eps = h.d.eps as f64;
    for src in 0..4 {
        let mx = (0..4).map(|d| c[d][src]).fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = (0..4).map(|d| (c[d][src] - mx).exp()).sum();
        for d in 0..4 {
            c[d][src] = (c[d][src] - mx).exp() / z;
        }
    }
    for d in 0..4 {
        for s in 0..4 {
            c[d][s] += eps;
        }
    }
    let over_src = |c: &mut Vec<Vec<f64>>| {
        for d in 0..4 {
            let z: f64 = c[d].iter().sum::<f64>() + eps;
            c[d].iter_mut().for_each(|v| *v /= z);
        }
    };
    let over_dst = |c: &mut Vec<Vec<f64>>| {
        for s in 0..4 {
            let z: f64 = (0..4).map(|d| c[d][s]).sum::<f64>() + eps;
            (0..4).for_each(|d| c[d][s] /= z);
        }
    };
    over_src(&mut c);
    for _ in 1..h.d.iters {
        over_dst(&mut c);
        over_src(&mut c);
    }
    let cur: Vec<f64> = (0..e).map(|i| (0..4).map(|s| x[s * e + i] * pre[s]).sum()).collect();
    (cur, post, c)
}

fn hc_pre_check() -> Result<(), String> {
    let h = hc_data(11);
    let got = hc::pre(&h.d, &hc::HcW { fn_: &h.fn_, base: &h.base, scale: &h.scale }, &h.x);
    let (cur, post, comb) = hc_pre_ref(&h);
    close("cur", &got.cur, &cur, 2e-5)?;
    close("post", &got.post, &post, 2e-5)?;
    let flat: Vec<f64> = (0..16).map(|f| comb[f % 4][f / 4]).collect();
    close("comb", &got.comb, &flat, 2e-5)
}

#[test]
fn hc_pre_matches_f64_reference() {
    clean_and_teeth(&[1, 3, 4, 5], hc_pre_check);
}

fn hc_post_check() -> Result<(), String> {
    let mut r = Rng(5);
    let d = hc::HcDims { e: 16, eps: 1e-6, rms_eps: 1e-5, iters: 20 };
    let y = r.v(16, 1.0);
    let res = r.v(64, 1.0);
    let post = [0.3f32, 1.1, 0.7, 1.9];
    let comb: [f32; 16] = std::array::from_fn(|_| r.f().abs() * 0.5);
    let mut out = vec![0f32; 64];
    hc::post(&d, &y, &res, &post, &comb, &mut out);
    let want: Vec<f64> = (0..64)
        .map(|f| {
            let (dst, i) = (f / 16, f % 16);
            post[dst] as f64 * y[i] as f64 + (0..4).map(|s| comb[dst + 4 * s] as f64 * res[s * 16 + i] as f64).sum::<f64>()
        })
        .collect();
    close("post", &out, &want, 1e-5)
}

#[test]
fn hc_post_matches_f64_reference() {
    clean_and_teeth(&[2], hc_post_check);
}

#[test]
fn hc_sinkhorn_gives_a_nearly_doubly_stochastic_matrix() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let h = hc_data(23);
    let got = hc::pre(&h.d, &hc::HcW { fn_: &h.fn_, base: &h.base, scale: &h.scale }, &h.x);
    for dst in 0..4 {
        let s: f32 = (0..4).map(|src| got.comb[dst + 4 * src]).sum();
        assert!((s - 1.0).abs() < 2e-3, "row {dst} sums to {s}");
    }
    for src in 0..4 {
        let s: f32 = (0..4).map(|dst| got.comb[dst + 4 * src]).sum();
        assert!((s - 1.0).abs() < 2e-3, "column {src} sums to {s}");
    }
}

#[test]
fn hc_mean_and_init() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d = hc::HcDims { e: 8, eps: 0.0, rms_eps: 1e-5, iters: 1 };
    let emb: Vec<f32> = (0..8).map(|i| i as f32 - 3.0).collect();
    let mut st = vec![0f32; 32];
    hc::init_streams(&emb, &mut st);
    for v in &mut st[8..16] {
        *v += 4.0; // stream 1 differs
    }
    let mut m = vec![0f32; 8];
    hc::head_mean(&d, &st, &mut m);
    for i in 0..8 {
        assert!((m[i] - (emb[i] + 1.0)).abs() < 1e-6);
    }
}

// ------------------------------------------------------------------ indexer

const NH: usize = 4;
const DIM: usize = 8;

fn scores_ref(q: &[f32], w: &[f32], keys: &[f32], n: usize) -> Vec<f64> {
    (0..n)
        .map(|t| {
            (0..NH)
                .map(|h| {
                    let qk: f64 = (0..DIM).map(|i| q[h * DIM + i] as f64 * keys[t * DIM + i] as f64).sum();
                    qk.max(0.0) * w[h] as f64 / ((DIM * NH) as f64).sqrt()
                })
                .sum()
        })
        .collect()
}

fn scores_check() -> Result<(), String> {
    let mut r = Rng(31);
    let (q, w, k) = (r.v(NH * DIM, 1.0), r.v(NH, 2.0), r.v(20 * DIM, 1.0));
    let mut got = Vec::new();
    dsa::indexer_scores(NH, DIM, &q, &w, &k, 20, &mut got);
    close("scores", &got, &scores_ref(&q, &w, &k, 20), 1e-5)
}

#[test]
fn indexer_scores_match_f64_reference() {
    clean_and_teeth(&[11, 12, 13], scores_check);
}

fn top_ref(sc: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..sc.len()).collect();
    idx.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

fn select_check() -> Result<(), String> {
    let mut r = Rng(77);
    let (q, w, k) = (r.v(NH * DIM, 1.0), r.v(NH, 2.0), r.v(40 * DIM, 1.0));
    let got = dsa::dsa_select(NH, DIM, 8, &q, &w, &k, 33);
    let want = top_ref(&scores_ref(&q, &w, &k, 33), 8);
    if got != want {
        return Err(format!("selection {got:?} vs {want:?}"));
    }
    // a context that fits in top_k keeps every position (no scoring at all)
    let all = dsa::dsa_select(NH, DIM, 8, &q, &w, &k, 8);
    if all != (0..8).collect::<Vec<_>>() {
        return Err(format!("short context: {all:?}"));
    }
    Ok(())
}

#[test]
fn dsa_selection_matches_the_f64_ranking() {
    clean_and_teeth(&[10], select_check);
}

fn mla_case(rope: usize, seed: u64) -> (MlaDims, MlaUp, Vec<f32>, Vec<f32>) {
    let d = MlaDims { n_head: 3, qk_nope: 6, qk_rope: rope, v_head: 5, rank: 8, scale: 0.31 };
    let mut r = Rng(seed);
    let kb = r.v(d.n_head * d.rank * d.qk_nope, 0.5);
    let vb = r.v(d.n_head * d.v_head * d.rank, 0.5);
    let up = MlaUp::from_split(
        &d,
        |i, o| o.copy_from_slice(&kb[i * d.qk_nope..(i + 1) * d.qk_nope]),
        |i, o| o.copy_from_slice(&vb[i * d.rank..(i + 1) * d.rank]),
    );
    let cache = r.v(12 * d.cache_dim(), 1.0);
    let q = r.v(4 * d.n_head * d.q_head(), 1.0);
    (d, up, cache, q)
}

/// With every position selected the sparse attention is the dense one, bit for bit.
fn dense_equal_check(rope: usize) -> Result<(), String> {
    let (d, up, cache, q) = mla_case(rope, 9 + rope as u64);
    let (start, n) = (8usize, 4usize);
    let mut dense = vec![0f32; n * d.out_dim()];
    mla::attend(&d, &up, &q, &cache, start, n, &mut dense);
    let sel: Vec<Vec<usize>> = (0..n).map(|i| dsa::dsa_select(NH, DIM, 16, &[0.0; NH * DIM], &[0.0; NH], &[], start + i + 1)).collect();
    let mut sparse = vec![0f32; n * d.out_dim()];
    dsa::attend_selected(&d, &up, &q, &cache, start, n, &sel, &mut sparse);
    for (i, (a, b)) in dense.iter().zip(&sparse).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(format!("rope {rope}: element {i}: {a} vs {b}"));
        }
    }
    Ok(())
}

#[test]
fn sparse_attention_with_everything_selected_equals_dense_mla_bitwise() {
    // planted 14 drops a position, which the equality sees
    clean_and_teeth(&[14], || dense_equal_check(4).and_then(|_| dense_equal_check(0)));
}

/// The subset case against an EXPANDED f64 formulation (full per-head keys and values, no absorption).
fn subset_check() -> Result<(), String> {
    let (d, up, cache, q) = mla_case(4, 41);
    let (start, n) = (8usize, 4usize);
    let sel: Vec<Vec<usize>> = vec![vec![0, 3, 8], vec![1, 2, 5, 9], vec![9], vec![0, 4, 7, 10, 11]];
    let mut got = vec![0f32; n * d.out_dim()];
    dsa::attend_selected(&d, &up, &q, &cache, start, n, &sel, &mut got);
    let cd = d.cache_dim();
    let mut want = vec![0f64; n * d.out_dim()];
    for i in 0..n {
        for h in 0..d.n_head {
            let qrow = &q[(i * d.n_head + h) * d.q_head()..(i * d.n_head + h + 1) * d.q_head()];
            let mut sc = Vec::new();
            let mut vals = Vec::new();
            for &t in &sel[i] {
                let row = &cache[t * cd..(t + 1) * cd];
                // key = [W_k c | k_pe]
                let knope: Vec<f64> = (0..d.qk_nope).map(|j| (0..d.rank).map(|c| up.k_t[(h * d.rank + c) * d.qk_nope + j] as f64 * row[c] as f64).sum()).collect();
                let s: f64 = (0..d.qk_nope).map(|j| qrow[j] as f64 * knope[j]).sum::<f64>() + (0..d.qk_rope).map(|j| qrow[d.qk_nope + j] as f64 * row[d.rank + j] as f64).sum::<f64>();
                sc.push(s * d.scale as f64);
                vals.push((0..d.v_head).map(|r| (0..d.rank).map(|c| up.v[(h * d.v_head + r) * d.rank + c] as f64 * row[c] as f64).sum::<f64>()).collect::<Vec<f64>>());
            }
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = sc.iter().map(|s| (s - mx).exp()).sum();
            for r in 0..d.v_head {
                want[(i * d.n_head + h) * d.v_head + r] = sc.iter().zip(&vals).map(|(s, v)| (s - mx).exp() / z * v[r]).sum();
            }
        }
    }
    close("attend_selected", &got, &want, 2e-4)
}

#[test]
fn sparse_attention_on_a_subset_matches_the_expanded_f64_formulation() {
    clean_and_teeth(&[14], subset_check);
}

#[test]
fn sparse_attention_batch_equals_token_by_token_bitwise() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (d, up, cache, q) = mla_case(4, 55);
    let (start, n) = (8usize, 4usize);
    let sel: Vec<Vec<usize>> = vec![vec![0, 3, 8], vec![1, 2, 5, 9], vec![9], vec![0, 4, 7, 10, 11]];
    let mut whole = vec![0f32; n * d.out_dim()];
    dsa::attend_selected(&d, &up, &q, &cache, start, n, &sel, &mut whole);
    for i in 0..n {
        let mut one = vec![0f32; d.out_dim()];
        let qi = &q[i * d.n_head * d.q_head()..(i + 1) * d.n_head * d.q_head()];
        dsa::attend_selected(&d, &up, qi, &cache, start + i, 1, &sel[i..i + 1], &mut one);
        for (a, b) in one.iter().zip(&whole[i * d.out_dim()..(i + 1) * d.out_dim()]) {
            assert_eq!(a.to_bits(), b.to_bits(), "token {i}");
        }
    }
}

// ------------------------------------------------------------------ k-pool indexer (glm5-next)

const KP: usize = 4;

fn pool_key_check() -> Result<(), String> {
    let mut r = Rng(88);
    let (keys, gates, ape) = (r.v(KP * DIM, 1.0), r.v(KP * DIM, 2.0), r.v(KP * DIM, 1.0));
    let mut got = vec![0f32; DIM];
    dsa::pool_key(KP, DIM, &keys, &gates, &ape, &mut got);
    let want: Vec<f64> = (0..DIM)
        .map(|d| {
            let l: Vec<f64> = (0..KP).map(|j| gates[j * DIM + d] as f64 + ape[j * DIM + d] as f64).collect();
            let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = l.iter().map(|x| (x - mx).exp()).sum();
            (0..KP).map(|j| (l[j] - mx).exp() / z * keys[j * DIM + d] as f64).sum()
        })
        .collect();
    close("pooled key", &got, &want, 2e-5)
}

#[test]
fn pooled_key_matches_f64_reference() {
    clean_and_teeth(&[15, 16], pool_key_check);
}

fn pool_select_check() -> Result<(), String> {
    let mut r = Rng(99);
    let n_tok = 27usize;
    let n_pool = n_tok / KP;
    let (q, w, pooled) = (r.v(NH * DIM, 1.0), r.v(NH, 2.0), r.v(n_pool * DIM, 1.0));
    let top_k = 8usize; // two pools
    for rank in [3usize, 6, 7, 11, 12, 20, 26] {
        let got = dsa::pool_select(NH, DIM, KP, top_k, true, &q, &w, &pooled, rank);
        // reference
        let nv = (rank + 1) / KP;
        let sc = scores_ref(&q, &w, &pooled, nv);
        let pools = if nv <= top_k / KP { (0..nv).collect::<Vec<_>>() } else { top_ref(&sc, top_k / KP) };
        let mut want: Vec<usize> = pools.iter().flat_map(|&p| p * KP..(p + 1) * KP).collect();
        let n_tail = (rank + 1) % KP;
        if n_tail > 0 {
            want.extend((rank + 1 - n_tail)..=rank);
        }
        if got != want {
            return Err(format!("rank {rank}: {got:?} vs {want:?}"));
        }
        if !got.windows(2).all(|p| p[0] < p[1]) || got.iter().any(|&p| p > rank) {
            return Err(format!("rank {rank}: not increasing or not causal: {got:?}"));
        }
        // while the context fits in top_k every token is attended to
        if rank + 1 <= top_k && got != (0..=rank).collect::<Vec<_>>() {
            return Err(format!("rank {rank}: short context should keep everything: {got:?}"));
        }
    }
    Ok(())
}

#[test]
fn pool_selection_matches_the_f64_reference_with_tail_and_visibility() {
    clean_and_teeth(&[17, 18], pool_select_check);
}

// ------------------------------------------------------------------ small pieces

#[test]
fn indexer_layer_types_follow_llama_cpp() {
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let want: Vec<bool> = [1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1].iter().map(|&x| x == 1).collect();
    let got: Vec<bool> = (0..want.len()).map(|il| indexer_is_full(il, None, 1_048_576)).collect();
    assert_eq!(got, want);
    // before GLM-5.2 every layer has its own indexer
    assert!((0..10).all(|il| indexer_is_full(il, None, 202_752)));
    // an array in the file wins
    assert!(!indexer_is_full(0, Some(&[0, 1]), 1_048_576) && indexer_is_full(1, Some(&[0, 1]), 1_048_576));
    let _ = planted(0);
}

fn swiglu_check() -> Result<(), String> {
    let mut r = Rng(3);
    let g0 = r.v(32, 25.0);
    let u = r.v(32, 25.0);
    let mut g = g0.clone();
    swiglu_clamp(&mut g, &u, 10.0);
    let want: Vec<f64> = g0
        .iter()
        .zip(&u)
        .map(|(&a, &b)| {
            let x = (a as f64).min(10.0);
            x / (1.0 + (-x).exp()) * (b as f64).clamp(-10.0, 10.0)
        })
        .collect();
    close("swiglu_clamp", &g, &want, 1e-5)
}

#[test]
fn swiglu_clamp_matches_f64_reference() {
    clean_and_teeth(&[40], swiglu_check);
}
