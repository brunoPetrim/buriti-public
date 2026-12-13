//! Tests of the `glm5-next` KDA mixer against an independent f64 reference (a plain token-by-token implementation of the layer as
//! described in `kda.rs`), strict "chunks equal one call" on the outputs and the whole recurrent state, and planted defects.
//! Synthetic weights only: no GLM-5.3-Flash file was read here beyond its tensor names and shapes.

use super::*;
use crate::native::glm::tests::{clean_and_teeth, close, guard, Rng};

const E: usize = 16;
const H: usize = 2;
const S: usize = 8;
const K: usize = 4;
const RANK: usize = 8;

fn layer(seed: u64) -> KdaLayer {
    let mut r = Rng(seed);
    KdaLayer {
        e: E,
        h: H,
        s: S,
        conv_k: K,
        rank: RANK,
        wq: r.v(H * S * E, 0.5),
        wk: r.v(H * S * E, 0.5),
        wv: r.v(H * S * E, 0.5),
        conv_q: r.v(H * S * K, 0.6),
        conv_k_w: r.v(H * S * K, 0.6),
        conv_v: r.v(H * S * K, 0.6),
        f_a: r.v(RANK * E, 0.5),
        f_b: r.v(H * S * RANK, 0.8),
        // ssm_a: -exp(A_log), one per head
        a_log: (0..H).map(|_| -(r.f() * 0.5).exp()).collect(),
        dt_bias: r.v(H * S, 0.3),
        wbeta: r.v(H * E, 0.5),
        g_a: r.v(RANK * E, 0.5),
        g_b: r.v(H * S * RANK, 0.8),
        o_norm: (0..S).map(|_| 1.0 + r.f() * 0.3).collect(),
        wo: r.v(E * H * S, 0.4),
    }
}

fn sg(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

struct RefState {
    m: Vec<f64>,
    raw: [Vec<Vec<f64>>; 3], // the last K - 1 raw projections of q, k, v
}

fn mv(w: &[f32], rows: usize, x: &[f64]) -> Vec<f64> {
    (0..rows).map(|r| (0..x.len()).map(|i| w[r * x.len() + i] as f64 * x[i]).sum()).collect()
}

fn ref_mixer(l: &KdaLayer, cfg: &GlmKdaCfg, st: &mut RefState, x: &[f32], n: usize) -> Vec<f64> {
    let hs = H * S;
    let mut out = Vec::new();
    for t in 0..n {
        let xt: Vec<f64> = x[t * E..(t + 1) * E].iter().map(|&v| v as f64).collect();
        let mut qkv: Vec<Vec<f64>> = Vec::new();
        for (si, (w, taps)) in [(&l.wq, &l.conv_q), (&l.wk, &l.conv_k_w), (&l.wv, &l.conv_v)].into_iter().enumerate() {
            let proj = mv(w, hs, &xt);
            let mut window = st.raw[si].clone();
            window.push(proj.clone());
            let conv: Vec<f64> = (0..hs)
                .map(|c| {
                    let a: f64 = (0..K).map(|j| taps[c * K + j] as f64 * window[j][c]).sum();
                    a * sg(a)
                })
                .collect();
            st.raw[si] = window[1..].to_vec();
            qkv.push(conv);
        }
        let l2 = |v: &mut Vec<f64>| {
            for hh in 0..H {
                let ss: f64 = v[hh * S..(hh + 1) * S].iter().map(|a| a * a).sum();
                let inv = 1.0 / (ss + 1e-6).sqrt();
                v[hh * S..(hh + 1) * S].iter_mut().for_each(|a| *a *= inv);
            }
        };
        l2(&mut qkv[0]);
        l2(&mut qkv[1]);
        let (q, k, v) = (&qkv[0], &qkv[1], &qkv[2]);
        let z: Vec<f64> = mv(&l.f_b, hs, &mv(&l.f_a, RANK, &xt)).iter().zip(&l.dt_bias).map(|(a, b)| a + *b as f64).collect();
        let g: Vec<f64> = (0..hs)
            .map(|c| {
                let a = l.a_log[c / S] as f64;
                match cfg.lower_bound {
                    Some(lb) => lb as f64 * sg(-(z[c] * a)),
                    None => a * (1.0 + z[c].exp()).ln(),
                }
            })
            .collect();
        let beta: Vec<f64> = mv(&l.wbeta, H, &xt).into_iter().map(sg).collect();
        let mut o = vec![0f64; hs];
        for hh in 0..H {
            let m = &mut st.m[hh * S * S..(hh + 1) * S * S];
            for j in 0..S {
                for i in 0..S {
                    m[j * S + i] *= g[hh * S + i].exp();
                }
            }
            let dlt: Vec<f64> = (0..S).map(|j| (v[hh * S + j] - (0..S).map(|i| m[j * S + i] * k[hh * S + i]).sum::<f64>()) * beta[hh]).collect();
            for j in 0..S {
                for i in 0..S {
                    m[j * S + i] += dlt[j] * k[hh * S + i];
                }
                o[hh * S + j] = (0..S).map(|i| m[j * S + i] * q[hh * S + i]).sum::<f64>() / (S as f64).sqrt();
            }
        }
        let og = mv(&l.g_b, hs, &mv(&l.g_a, RANK, &xt));
        for hh in 0..H {
            let ms: f64 = o[hh * S..(hh + 1) * S].iter().map(|a| a * a).sum::<f64>() / S as f64;
            let inv = 1.0 / (ms + cfg.rms_eps as f64).sqrt();
            for i in 0..S {
                o[hh * S + i] = o[hh * S + i] * inv * l.o_norm[i] as f64 * sg(og[hh * S + i]);
            }
        }
        out.extend(mv(&l.wo, E, &o));
    }
    out
}

fn ref_state() -> RefState {
    RefState { m: vec![0.0; H * S * S], raw: std::array::from_fn(|_| vec![vec![0.0; H * S]; K - 1]) }
}

fn cfgs() -> [GlmKdaCfg; 2] {
    [GlmKdaCfg { lower_bound: Some(-5.0), rms_eps: 1e-5 }, GlmKdaCfg { lower_bound: None, rms_eps: 1e-5 }]
}

fn matches_check() -> Result<(), String> {
    let l = layer(7);
    let x = Rng(8).v(6 * E, 1.5);
    for (ci, cfg) in cfgs().iter().enumerate() {
        let mut st = fresh_state(&l);
        let got = glm_kda_mixer(&l, cfg, &mut st, &x, 6);
        let mut rs = ref_state();
        let want = ref_mixer(&l, cfg, &mut rs, &x, 6);
        close(&format!("mixer (config {ci})"), &got, &want, 3e-4)?;
        // the recurrent state, too
        close(&format!("state (config {ci})"), &st.m, &rs.m, 3e-4)?;
    }
    Ok(())
}

#[test]
fn glm_kda_mixer_matches_the_f64_reference() {
    // 30 and 32 only change the lower-bound form (config 0); 33 the output gate
    clean_and_teeth(&[30, 32, 33], matches_check);
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn chunks_check() -> Result<(), String> {
    let l = layer(21);
    let x = Rng(22).v(7 * E, 1.5);
    let cfg = cfgs()[0];
    let mut whole_st = fresh_state(&l);
    let whole = glm_kda_mixer(&l, &cfg, &mut whole_st, &x, 7);
    for split in [vec![3usize, 4], vec![1, 1, 1, 1, 1, 1, 1], vec![6, 1]] {
        let mut st = fresh_state(&l);
        let mut out = Vec::new();
        let mut at = 0;
        for &c in &split {
            out.extend(glm_kda_mixer(&l, &cfg, &mut st, &x[at * E..(at + c) * E], c));
            at += c;
        }
        if bits(&out) != bits(&whole) {
            return Err(format!("chunks {split:?}: the output differs from one call"));
        }
        if bits(&st.m) != bits(&whole_st.m) || st.conv.iter().zip(&whole_st.conv).any(|(a, b)| bits(a) != bits(b)) {
            return Err(format!("chunks {split:?}: the recurrent state differs from one call"));
        }
    }
    Ok(())
}

#[test]
fn glm_kda_chunks_equal_one_call_bitwise() {
    clean_and_teeth(&[34, 35], chunks_check);
}

fn reset_check() -> Result<(), String> {
    // a second sequence started from a fresh state gives the same answer as the first one did
    let l = layer(31);
    let x = Rng(32).v(5 * E, 1.5);
    let cfg = cfgs()[0];
    let mut st = fresh_state(&l);
    let first = glm_kda_mixer(&l, &cfg, &mut st, &x, 5);
    let mut again = fresh_state(&l);
    let second = glm_kda_mixer(&l, &cfg, &mut again, &x, 5);
    let reference = {
        let mut rs = ref_state();
        ref_mixer(&l, &cfg, &mut rs, &x, 5)
    };
    if bits(&first) != bits(&second) {
        return Err("a fresh state does not reproduce the first run".into());
    }
    close("fresh sequence", &second, &reference, 3e-4)
}

#[test]
fn glm_kda_fresh_state_is_zero() {
    clean_and_teeth(&[31], reset_check);
    let _ = guard(0, || Ok(()));
}
