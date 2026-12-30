//! Every block's backward against central finite differences in f64, on tiny shapes. Planted defects 1 to 7, 11, 12 and 17 of
//! `BURITI_PLANT_A72_TT` fail here (the others in `tests_model.rs` and `tests_optim.rs`).
//!
//! The bound of the check. A central difference with step `h = 1e-5 * max(1, |x|)` has a truncation error of `h^2 / 6 * |f'''|`
//! (about 2e-11 times the third derivative) and a round-off error of about `eps * |L| / h` (2e-11 times the loss). The losses here are
//! sums of a few dozen products of numbers of size 1, and the third derivatives stay within a few hundred, so one entry is off by
//! at most about 1e-8 (expected, not measured: the tests print the relative error of every group, so the first run shows the real
//! margin). A group of gradients passes when `|analytic - numeric| <= 1e-4 * (|analytic| + |numeric|) + 1e-8 * sqrt(len)` (Euclidean
//! norms): the relative part is far above the expected error of a healthy group and a thousand times under the smallest change a
//! planted defect makes (a missing term moves a group by a tenth of its norm or more); the absolute part is the noise floor.
//! A group whose norm is under 1e-5 fails as vacuous: the floor would be a tenth of it and a missing term could hide.

use super::blocks::*;
use super::{Real, Rng};

pub(super) const FD_REL: f64 = 1e-4;
pub(super) const FD_ABS: f64 = 1e-8;
pub(super) const FD_MIN_NORM: f64 = 1e-5;

pub(super) fn rand64(rng: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| rng.f() as f64 * scale).collect()
}

pub(super) fn dotv(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Central differences of `loss` with respect to the entries `idx` of `z`.
pub(super) fn fd_grad_at(z: &mut [f64], idx: &[usize], loss: &dyn Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(idx.len());
    for &j in idx {
        let old = z[j];
        let h = 1e-5 * old.abs().max(1.0);
        z[j] = old + h;
        let lp = loss(z);
        z[j] = old - h;
        let lm = loss(z);
        z[j] = old;
        out.push((lp - lm) / (2.0 * h));
    }
    out
}

/// Central differences with respect to every entry of `z`.
pub(super) fn fd_grad(z: &mut [f64], loss: &dyn Fn(&[f64]) -> f64) -> Vec<f64> {
    let idx: Vec<usize> = (0..z.len()).collect();
    fd_grad_at(z, &idx, loss)
}

/// `Ok(relative error)` when the analytic gradient `a` equals the numeric one `n` within the bound of this file.
pub(super) fn compare(name: &str, a: &[f64], n: &[f64]) -> Result<f64, String> {
    if a.len() != n.len() || a.is_empty() {
        return Err(format!("{name}: {} analytic values against {} numeric ones", a.len(), n.len()));
    }
    let (mut d2, mut a2, mut n2) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(n) {
        d2 += (x - y) * (x - y);
        a2 += x * x;
        n2 += y * y;
    }
    let (d, an, nn) = (d2.sqrt(), a2.sqrt(), n2.sqrt());
    let norm = an.max(nn);
    // a NaN anywhere makes every comparison below false, so it fails
    if !(norm > FD_MIN_NORM) {
        return Err(format!("{name}: the gradient norm is {norm:e}, too small for the check to mean anything"));
    }
    let bound = FD_REL * (an + nn) + FD_ABS * (a.len() as f64).sqrt();
    if !(d <= bound) {
        return Err(format!("{name}: analytic and numeric gradients differ by {d:e} (norms {an:e} and {nn:e}, allowed {bound:e})"));
    }
    Ok(d / (an + nn))
}

pub(super) fn check(name: &str, a: &[f64], n: &[f64]) {
    match compare(name, a, n) {
        Ok(e) => eprintln!("  {name}: relative error {e:.2e}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn a72_tt_linear_backward_matches_finite_differences() {
    let (n, rows, cols) = (3usize, 4usize, 5usize);
    let mut rng = Rng::new(11);
    let mut z = rand64(&mut rng, rows * cols + n * cols, 1.0);
    let r = rand64(&mut rng, n * rows, 1.0);
    let loss = |z: &[f64]| -> f64 {
        let (w, x) = z.split_at(rows * cols);
        let mut y = vec![0.0; n * rows];
        linear_fwd(w, rows, cols, x, &mut y);
        dotv(&y, &r)
    };
    let num = fd_grad(&mut z, &loss);
    let (w, x) = z.split_at(rows * cols);
    let (mut dw, mut dx) = (vec![0.0; rows * cols], vec![0.0; n * cols]);
    linear_bwd(w, rows, cols, x, &r, &mut dw, Some(&mut dx));
    check("linear dW", &dw, &num[..rows * cols]);
    check("linear dx", &dx, &num[rows * cols..]);
    // a hand-made case: y = W x with W = [[1, 2], [3, 4]], x = [5, 6]
    let mut y = [0f64; 2];
    linear_fwd(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[5.0, 6.0], &mut y);
    assert_eq!(y, [17.0, 39.0]);
}

#[test]
fn a72_tt_rmsnorm_backward_matches_finite_differences() {
    let (n, d) = (3usize, 6usize);
    let eps = 1e-6f64;
    let mut rng = Rng::new(12);
    let mut z: Vec<f64> = (0..d).map(|_| 1.0 + 0.3 * rng.f() as f64).collect();
    z.extend(rand64(&mut rng, n * d, 1.5));
    let r = rand64(&mut rng, n * d, 1.0);
    let loss = |z: &[f64]| -> f64 {
        let (w, x) = z.split_at(d);
        let (mut y, mut rstd) = (vec![0.0; n * d], vec![0.0; n]);
        rmsnorm_fwd(x, w, eps, &mut y, &mut rstd);
        dotv(&y, &r)
    };
    let num = fd_grad(&mut z, &loss);
    let (w, x) = z.split_at(d);
    let (mut y, mut rstd) = (vec![0.0; n * d], vec![0.0; n]);
    rmsnorm_fwd(x, w, eps, &mut y, &mut rstd);
    let (mut dw, mut dx) = (vec![0.0; d], vec![0.0; n * d]);
    rmsnorm_bwd(x, w, &rstd, &r, &mut dw, &mut dx);
    check("rmsnorm dw", &dw, &num[..d]);
    check("rmsnorm dx", &dx, &num[d..]);
    // a hand-made case: x = [3, 4], w = [1, 2], no eps to speak of: the mean square is 12.5, y = x / sqrt(12.5) * w
    let (mut y2, mut r2) = ([0f64; 2], [0f64; 1]);
    rmsnorm_fwd(&[3.0, 4.0], &[1.0, 2.0], 0.0, &mut y2, &mut r2);
    let s = 12.5f64.sqrt();
    assert!((y2[0] - 3.0 / s).abs() < 1e-12 && (y2[1] - 8.0 / s).abs() < 1e-12, "rmsnorm by hand: {y2:?}");
}

/// `(sin, cos)` of three arbitrary angles.
fn some_angles() -> Vec<(f64, f64)> {
    [0.3f64, 1.7, -2.2].iter().map(|a| (a.sin(), a.cos())).collect()
}

#[test]
fn a72_tt_rope_backward_is_the_inverse_rotation() {
    let cs = some_angles();
    let mut rng = Rng::new(13);
    let mut z = rand64(&mut rng, 8, 1.0); // 3 rotated pairs and 2 values that stay
    let r = rand64(&mut rng, 8, 1.0);
    let loss = |z: &[f64]| -> f64 {
        let mut v = z.to_vec();
        rope_fwd(&mut v, &cs);
        dotv(&v, &r)
    };
    let num = fd_grad(&mut z, &loss);
    let mut d = r.clone();
    rope_bwd(&mut d, &cs);
    check("rope dx", &d, &num);
    // a rotation by a quarter turn sends (1, 0) to (0, 1), and the backward undoes the forward
    let mut q = [1.0f64, 0.0];
    rope_fwd(&mut q, &[(1.0, 0.0)]);
    assert!((q[0]).abs() < 1e-15 && (q[1] - 1.0).abs() < 1e-15, "quarter turn: {q:?}");
    let mut back = z.clone();
    rope_fwd(&mut back, &cs);
    rope_bwd(&mut back, &cs);
    for (a, b) in back.iter().zip(&z) {
        assert!((a - b).abs() < 1e-12, "the backward of a rotation must undo it: {a} against {b}");
    }
}

const AT: (usize, usize, usize, usize) = (4, 2, 6, 3); // tokens, heads, query width, value width

fn attn_loss(z: &[f64], r: &[f64], scale: f64) -> f64 {
    let (t, nh, qd, vd) = AT;
    let (q, rest) = z.split_at(t * nh * qd);
    let (k, v) = rest.split_at(t * nh * qd);
    let (mut out, mut probs) = (vec![0.0; t * nh * vd], vec![0.0; t * nh * t]);
    attn_fwd(t, nh, qd, vd, scale, q, k, v, &mut out, &mut probs);
    dotv(&out, r)
}

#[test]
fn a72_tt_attention_backward_matches_finite_differences() {
    let (t, nh, qd, vd) = AT;
    let scale = 0.7f64;
    let mut rng = Rng::new(14);
    let mut z = rand64(&mut rng, 2 * t * nh * qd + t * nh * vd, 1.2);
    let r = rand64(&mut rng, t * nh * vd, 1.0);
    let loss = |z: &[f64]| attn_loss(z, &r, scale);
    let num = fd_grad(&mut z, &loss);
    let (q, rest) = z.split_at(t * nh * qd);
    let (k, v) = rest.split_at(t * nh * qd);
    let (mut out, mut probs) = (vec![0.0; t * nh * vd], vec![0.0; t * nh * t]);
    attn_fwd(t, nh, qd, vd, scale, q, k, v, &mut out, &mut probs);
    let (mut dq, mut dk, mut dv) = (vec![0.0; q.len()], vec![0.0; k.len()], vec![0.0; v.len()]);
    attn_bwd(t, nh, qd, vd, scale, q, k, v, &probs, &r, &mut dq, &mut dk, &mut dv);
    check("attention dq", &dq, &num[..q.len()]);
    check("attention dk", &dk, &num[q.len()..q.len() + k.len()]);
    check("attention dv", &dv, &num[q.len() + k.len()..]);
    // every row of probabilities sums to 1 and gives nothing to the future
    for i in 0..t {
        for h in 0..nh {
            let pr = &probs[(i * nh + h) * t..(i * nh + h + 1) * t];
            let sum: f64 = pr.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "token {i} head {h}: the probabilities sum to {sum}");
            assert!(pr[i + 1..].iter().all(|&p| p == 0.0), "token {i} head {h} sees the future: {pr:?}");
        }
    }
    // the first token sees only itself: its output is its own value
    for h in 0..nh {
        for j in 0..vd {
            assert!((out[h * vd + j] - v[h * vd + j]).abs() < 1e-12, "the first token must return its own value");
        }
    }
}

#[test]
fn a72_tt_attention_is_causal() {
    let (t, nh, qd, vd) = AT;
    let mut rng = Rng::new(15);
    let z = rand64(&mut rng, 2 * t * nh * qd + t * nh * vd, 1.0);
    let run = |z: &[f64]| -> Vec<f64> {
        let (q, rest) = z.split_at(t * nh * qd);
        let (k, v) = rest.split_at(t * nh * qd);
        let (mut out, mut probs) = (vec![0.0; t * nh * vd], vec![0.0; t * nh * t]);
        attn_fwd(t, nh, qd, vd, 0.5, q, k, v, &mut out, &mut probs);
        out
    };
    let base = run(&z[..]);
    // change the key and the value of the LAST token: nothing before it may move
    let mut z2 = z.clone();
    let k_last = t * nh * qd + (t - 1) * nh * qd;
    for x in z2[k_last..k_last + nh * qd].iter_mut() {
        *x += 1.0;
    }
    let v_last = 2 * t * nh * qd + (t - 1) * nh * vd;
    for x in z2[v_last..v_last + nh * vd].iter_mut() {
        *x -= 2.0;
    }
    let moved = run(&z2[..]);
    let before = (t - 1) * nh * vd;
    assert_eq!(&base[..before], &moved[..before], "an earlier token changed when the last token's key and value changed");
    assert_ne!(&base[before..], &moved[before..], "the last token must see its own key and value");
}

#[test]
fn a72_tt_swiglu_backward_matches_finite_differences() {
    let (n, e, nf) = (2usize, 5usize, 7usize);
    let mut rng = Rng::new(16);
    let mut z = rand64(&mut rng, 3 * nf * e + n * e, 1.0);
    let r = rand64(&mut rng, n * e, 1.0);
    let (og, ou, od, ox) = (0usize, nf * e, 2 * nf * e, 3 * nf * e);
    let loss = |z: &[f64]| -> f64 {
        let mut y = vec![0.0; n * e];
        swiglu_fwd(&z[og..ou], &z[ou..od], &z[od..ox], nf, e, &z[ox..], &mut y);
        dotv(&y, &r)
    };
    let num = fd_grad(&mut z, &loss);
    let mut y = vec![0.0; n * e];
    let tape = swiglu_fwd(&z[og..ou], &z[ou..od], &z[od..ox], nf, e, &z[ox..], &mut y);
    let mut grad = vec![0.0; ox];
    let mut dx = vec![0.0; n * e];
    swiglu_bwd(&z[og..ou], &z[ou..od], &z[od..ox], nf, e, &z[ox..], &tape, &r, &mut grad, og, ou, od, &mut dx);
    check("swiglu dW_gate", &grad[og..ou], &num[og..ou]);
    check("swiglu dW_up", &grad[ou..od], &num[ou..od]);
    check("swiglu dW_down", &grad[od..ox], &num[od..ox]);
    check("swiglu dx", &dx, &num[ox..]);
    // silu by hand
    assert!((silu(0.0f64)).abs() < 1e-15 && (silu(2.0f64) - 2.0 / (1.0 + (-2.0f64).exp())).abs() < 1e-15);
    assert!((silu(-1.5f32) - (-1.5f32 / (1.0 + 1.5f32.exp()))).abs() < 1e-6);
}

#[test]
fn a72_tt_cross_entropy_value_and_gradient() {
    let (n, vocab) = (3usize, 6usize);
    let targets = [4u32, IGNORE, 0];
    let w = 0.5f64; // two counted targets
    let mut rng = Rng::new(17);
    let mut z = rand64(&mut rng, n * vocab, 2.0);
    let loss = |z: &[f64]| cross_entropy(z, vocab, &targets, w, None);
    let num = fd_grad(&mut z, &loss);
    let mut d = vec![7.0; n * vocab]; // not zero on purpose: the function must overwrite
    let l = cross_entropy(&z, vocab, &targets, w, Some(&mut d));
    // the value, by the definition
    let mut expect = 0f64;
    for (i, &t) in targets.iter().enumerate() {
        if t == IGNORE {
            continue;
        }
        let row = &z[i * vocab..(i + 1) * vocab];
        let zsum: f64 = row.iter().map(|x| x.exp()).sum();
        expect -= (row[t as usize].exp() / zsum).ln() * w;
    }
    assert!((l - expect).abs() < 1e-12, "cross-entropy {l} against {expect} by the definition");
    check("cross-entropy dlogits (counted rows)", &[&d[..vocab], &d[2 * vocab..]].concat(), &[&num[..vocab], &num[2 * vocab..]].concat());
    assert!(d[vocab..2 * vocab].iter().all(|&x| x == 0.0), "an ignored row must get a zero gradient");
    assert!(num[vocab..2 * vocab].iter().all(|&x| x == 0.0), "an ignored row must not change the loss");
    // uniform logits: the loss is ln(vocab) per target
    let flat = vec![0.25f32; 2 * vocab];
    let lf = cross_entropy(&flat, vocab, &[1, 5], 0.5f32, None);
    assert!((lf - (vocab as f64).ln()).abs() < 1e-6, "uniform logits give {lf}, expected ln({vocab})");
}

/// The f32 and the f64 instance of the generic code agree (the f32 scalar product has eight accumulators, the f64 one is in order).
#[test]
fn a72_tt_blocks_f32_agrees_with_f64() {
    let (t, nh, qd, vd) = AT;
    let mut rng = Rng::new(18);
    let z = rand64(&mut rng, 2 * t * nh * qd + t * nh * vd, 1.0);
    let z32: Vec<f32> = z.iter().map(|x| *x as f32).collect();
    let z64: Vec<f64> = z32.iter().map(|x| *x as f64).collect();
    fn run<T: Real>(z: &[T], scale: T) -> Vec<T> {
        let (t, nh, qd, vd) = AT;
        let (q, rest) = z.split_at(t * nh * qd);
        let (k, v) = rest.split_at(t * nh * qd);
        let (mut out, mut probs) = (vec![T::ZERO; t * nh * vd], vec![T::ZERO; t * nh * t]);
        attn_fwd(t, nh, qd, vd, scale, q, k, v, &mut out, &mut probs);
        out
    }
    let (a, b) = (run(&z32, 0.5f32), run(&z64, 0.5f64));
    for (x, y) in a.iter().zip(&b) {
        assert!((*x as f64 - y).abs() < 1e-5, "f32 {x} against f64 {y}");
    }
    let _ = (qd, vd);
}
