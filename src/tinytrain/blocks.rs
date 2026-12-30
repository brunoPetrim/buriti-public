//! The building blocks, forward and backward, in any float type (`Real`): linear, RMSNorm, RoPE, causal multi-head softmax
//! attention, SwiGLU and the cross-entropy loss.
//!
//! Conventions: a batch of rows is a flat slice, row after row. Every backward ADDS to the gradients it is given (`dw`, `dx`); the
//! caller zeroes them. A backward never needs the output of its forward again, only what the forward kept (the "tape").

use super::{axpy, tt_plant, Real};

/// A target that is not counted in the loss (padding).
pub(crate) const IGNORE: u32 = u32::MAX;

// ---------------------------------------------------------------------------------------------------------------------
// Linear
// ---------------------------------------------------------------------------------------------------------------------

/// `y = W x` for every row of `x` (`cols` values each); `w` is `rows x cols`, row-major; `y` gets `rows` values per input row.
pub(crate) fn linear_fwd<T: Real>(w: &[T], rows: usize, cols: usize, x: &[T], y: &mut [T]) {
    assert!(w.len() == rows * cols && cols > 0 && x.len() % cols == 0 && y.len() == x.len() / cols * rows, "tinytrain: linear shapes");
    for (xr, yr) in x.chunks_exact(cols).zip(y.chunks_exact_mut(rows)) {
        for (r, o) in yr.iter_mut().enumerate() {
            *o = T::dot(&w[r * cols..(r + 1) * cols], xr);
        }
    }
}

/// Backward of `linear_fwd`: `dw[r][c] += dy[r] x[c]` and, when asked, `dx[c] += sum_r W[r][c] dy[r]`.
pub(crate) fn linear_bwd<T: Real>(w: &[T], rows: usize, cols: usize, x: &[T], dy: &[T], dw: &mut [T], dx: Option<&mut [T]>) {
    assert!(w.len() == rows * cols && dw.len() == rows * cols && cols > 0 && x.len() % cols == 0 && dy.len() == x.len() / cols * rows, "tinytrain: linear shapes");
    let n = x.len() / cols;
    if !tt_plant(3) {
        for i in 0..n {
            let (xr, dyr) = (&x[i * cols..(i + 1) * cols], &dy[i * rows..(i + 1) * rows]);
            for r in 0..rows {
                axpy(dyr[r], xr, &mut dw[r * cols..(r + 1) * cols]);
            }
        }
    }
    if let Some(dx) = dx {
        assert!(dx.len() == x.len(), "tinytrain: linear shapes");
        for i in 0..n {
            let dyr = &dy[i * rows..(i + 1) * rows];
            let dxr = &mut dx[i * cols..(i + 1) * cols];
            for r in 0..rows {
                axpy(dyr[r], &w[r * cols..(r + 1) * cols], dxr);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------------------------------------------------

/// `y = x * r * w` with `r = 1 / sqrt(mean(x^2) + eps)`, per row of `w.len()` values; `rstd` gets `r` of every row. The engine's
/// `rmsnorm` (`src/native/model.rs:2723`), operation for operation.
pub(crate) fn rmsnorm_fwd<T: Real>(x: &[T], w: &[T], eps: T, y: &mut [T], rstd: &mut [T]) {
    let n = w.len();
    assert!(n > 0 && x.len() % n == 0 && y.len() == x.len() && rstd.len() == x.len() / n, "tinytrain: rmsnorm shapes");
    let nf = T::from_f64(n as f64);
    for (i, (xr, yr)) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)).enumerate() {
        let ss = T::dot(xr, xr) / nf;
        let inv = T::ONE / (ss + eps).sqrt();
        rstd[i] = inv;
        for ((o, xv), wv) in yr.iter_mut().zip(xr).zip(w) {
            *o = *xv * inv * *wv;
        }
    }
}

/// Backward of `rmsnorm_fwd`: `dw_j += dy_j x_j r` and `dx_j += r dy_j w_j - x_j r^3 / n * sum_k dy_k w_k x_k` (the second term is
/// the derivative of `r`; the same formula as `rmsnorm_bwd` of `src/native/lora_p0.rs:641`, plus the gradient of the weight).
pub(crate) fn rmsnorm_bwd<T: Real>(x: &[T], w: &[T], rstd: &[T], dy: &[T], dw: &mut [T], dx: &mut [T]) {
    let n = w.len();
    assert!(n > 0 && x.len() % n == 0 && dy.len() == x.len() && dx.len() == x.len() && dw.len() == n && rstd.len() == x.len() / n, "tinytrain: rmsnorm shapes");
    let nf = T::from_f64(n as f64);
    let (no_term, no_r) = (tt_plant(1), tt_plant(2));
    for (i, ((xr, dyr), dxr)) in x.chunks_exact(n).zip(dy.chunks_exact(n)).zip(dx.chunks_exact_mut(n)).enumerate() {
        let r = rstd[i];
        let mut s = T::ZERO;
        for j in 0..n {
            s += dyr[j] * w[j] * xr[j];
        }
        let c = if no_term { T::ZERO } else { r * r * r * s / nf };
        for j in 0..n {
            dw[j] += if no_r { dyr[j] * xr[j] } else { dyr[j] * xr[j] * r };
            dxr[j] += r * dyr[j] * w[j] - xr[j] * c;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------------------------------------------------

/// Rotates the adjacent pairs `(2k, 2k + 1)` of `v` by the angle whose `(sin, cos)` is `cs[k]`: `rot_pair` with `norm`
/// (`src/native/model.rs:2733`), the layout llama.cpp uses for `deepseek2`.
pub(crate) fn rope_fwd<T: Real>(v: &mut [T], cs: &[(T, T)]) {
    assert!(v.len() >= 2 * cs.len(), "tinytrain: rope shapes");
    for (k, &(sin, cos)) in cs.iter().enumerate() {
        let (a, b) = (v[2 * k], v[2 * k + 1]);
        v[2 * k] = a * cos - b * sin;
        v[2 * k + 1] = a * sin + b * cos;
    }
}

/// Backward of `rope_fwd`, in place: the gradient of the output becomes the gradient of the input. The rotation is linear, so this is
/// its transpose: the rotation by the opposite angle.
pub(crate) fn rope_bwd<T: Real>(d: &mut [T], cs: &[(T, T)]) {
    assert!(d.len() >= 2 * cs.len(), "tinytrain: rope shapes");
    let forward = tt_plant(4);
    for (k, &(sin, cos)) in cs.iter().enumerate() {
        let sin = if forward { sin } else { -sin };
        let (a, b) = (d[2 * k], d[2 * k + 1]);
        d[2 * k] = a * cos - b * sin;
        d[2 * k + 1] = a * sin + b * cos;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Causal multi-head softmax attention
// ---------------------------------------------------------------------------------------------------------------------

/// Attention of `t` tokens and `nh` heads. `q` and `k`: `[token][head][qd]`; `v`: `[token][head][vd]`. Token `i` sees tokens `0..=i`.
/// `out` (`[token][head][vd]`) gets `sum_u p_u v_u` with `p = softmax_u(scale * q_i . k_u)`; `probs` (`[token][head][t]`) keeps `p`
/// (zero for the tokens that are not seen).
pub(crate) fn attn_fwd<T: Real>(t: usize, nh: usize, qd: usize, vd: usize, scale: T, q: &[T], k: &[T], v: &[T], out: &mut [T], probs: &mut [T]) {
    assert!(q.len() == t * nh * qd && k.len() == t * nh * qd && v.len() == t * nh * vd && out.len() == t * nh * vd && probs.len() == t * nh * t, "tinytrain: attention shapes");
    let all = tt_plant(7);
    for i in 0..t {
        for h in 0..nh {
            let row = i * nh + h;
            let qr = &q[row * qd..(row + 1) * qd];
            let np = if all { t } else { i + 1 };
            let pr = &mut probs[row * t..(row + 1) * t];
            let mut mx = T::dot(qr, &k[h * qd..(h + 1) * qd]) * scale;
            for u in 0..np {
                let s = T::dot(qr, &k[(u * nh + h) * qd..(u * nh + h + 1) * qd]) * scale;
                pr[u] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut z = T::ZERO;
            for u in 0..np {
                let e = (pr[u] - mx).exp();
                pr[u] = e;
                z += e;
            }
            for u in np..t {
                pr[u] = T::ZERO;
            }
            let o = &mut out[row * vd..(row + 1) * vd];
            for x in o.iter_mut() {
                *x = T::ZERO;
            }
            for u in 0..np {
                let p = pr[u] / z;
                pr[u] = p;
                axpy(p, &v[(u * nh + h) * vd..(u * nh + h + 1) * vd], o);
            }
        }
    }
}

/// Backward of `attn_fwd`. With `dp_u = dout . v_u`: `dv_u += p_u dout`, `ds_u = p_u (dp_u - sum_w p_w dp_w)` (the Jacobian of the
/// softmax), `dq += scale ds_u k_u`, `dk_u += scale ds_u q`.
pub(crate) fn attn_bwd<T: Real>(t: usize, nh: usize, qd: usize, vd: usize, scale: T, q: &[T], k: &[T], v: &[T], probs: &[T], dout: &[T], dq: &mut [T], dk: &mut [T], dv: &mut [T]) {
    assert!(q.len() == t * nh * qd && k.len() == t * nh * qd && v.len() == t * nh * vd && dout.len() == t * nh * vd && probs.len() == t * nh * t, "tinytrain: attention shapes");
    assert!(dq.len() == q.len() && dk.len() == k.len() && dv.len() == v.len(), "tinytrain: attention shapes");
    let (no_mean, no_keys, all) = (tt_plant(5), tt_plant(6), tt_plant(7));
    let mut dp = vec![T::ZERO; t];
    for i in 0..t {
        for h in 0..nh {
            let row = i * nh + h;
            let pr = &probs[row * t..(row + 1) * t];
            let d_o = &dout[row * vd..(row + 1) * vd];
            let np = if all { t } else { i + 1 };
            let mut mean = T::ZERO;
            for u in 0..np {
                let at = (u * nh + h) * vd;
                let d = T::dot(d_o, &v[at..at + vd]);
                dp[u] = d;
                mean += pr[u] * d;
                axpy(pr[u], d_o, &mut dv[at..at + vd]);
            }
            if no_mean {
                mean = T::ZERO;
            }
            let qr = &q[row * qd..(row + 1) * qd];
            for u in 0..np {
                let ds = pr[u] * (dp[u] - mean) * scale;
                let at = (u * nh + h) * qd;
                axpy(ds, &k[at..at + qd], &mut dq[row * qd..(row + 1) * qd]);
                if !no_keys {
                    axpy(ds, qr, &mut dk[at..at + qd]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------------------------------------------------

/// `x / (1 + e^-x)`.
#[inline(always)]
pub(crate) fn silu<T: Real>(x: T) -> T {
    x / (T::ONE + (-x).exp())
}

/// What the backward of a SwiGLU needs: the two projections before the activation and the activation itself.
pub(crate) struct SwigluTape<T> {
    pub g: Vec<T>,
    pub u: Vec<T>,
    pub a: Vec<T>,
}

/// `y = W_down (silu(W_gate x) * (W_up x))` for every row of `x` (`e` values): the dense FFN and every expert of the family
/// (`src/native/deepseek2/ds2.rs:472-479`). `wg` and `wu` are `nf x e`, `wd` is `e x nf`. `y` is overwritten.
pub(crate) fn swiglu_fwd<T: Real>(wg: &[T], wu: &[T], wd: &[T], nf: usize, e: usize, x: &[T], y: &mut [T]) -> SwigluTape<T> {
    assert!(e > 0 && x.len() % e == 0 && y.len() == x.len(), "tinytrain: swiglu shapes");
    let n = x.len() / e;
    let (mut g, mut u) = (vec![T::ZERO; n * nf], vec![T::ZERO; n * nf]);
    linear_fwd(wg, nf, e, x, &mut g);
    linear_fwd(wu, nf, e, x, &mut u);
    let a: Vec<T> = g.iter().zip(&u).map(|(gv, uv)| silu(*gv) * *uv).collect();
    linear_fwd(wd, e, nf, &a, y);
    SwigluTape { g, u, a }
}

/// Backward of `swiglu_fwd`. The three weight gradients live in the flat gradient vector `grad` at the offsets `og`, `ou`, `od`.
/// `d silu(g) / dg = s (1 + g (1 - s))` with `s` the sigmoid of `g`.
pub(crate) fn swiglu_bwd<T: Real>(wg: &[T], wu: &[T], wd: &[T], nf: usize, e: usize, x: &[T], tp: &SwigluTape<T>, dy: &[T], grad: &mut [T], og: usize, ou: usize, od: usize, dx: &mut [T]) {
    assert!(e > 0 && x.len() % e == 0 && dy.len() == x.len() && dx.len() == x.len(), "tinytrain: swiglu shapes");
    let n = x.len() / e;
    let mut da = vec![T::ZERO; n * nf];
    linear_bwd(wd, e, nf, &tp.a, dy, &mut grad[od..od + e * nf], Some(&mut da));
    let (sigmoid_only, no_up) = (tt_plant(11), tt_plant(12));
    let (mut dg, mut du) = (vec![T::ZERO; n * nf], vec![T::ZERO; n * nf]);
    for i in 0..n * nf {
        let g = tp.g[i];
        let s = T::ONE / (T::ONE + (-g).exp());
        let dsilu = if sigmoid_only { s } else { s * (T::ONE + g * (T::ONE - s)) };
        dg[i] = da[i] * tp.u[i] * dsilu;
        du[i] = if no_up { T::ZERO } else { da[i] * g * s };
    }
    linear_bwd(wg, nf, e, x, &dg, &mut grad[og..og + nf * e], Some(&mut *dx));
    linear_bwd(wu, nf, e, x, &du, &mut grad[ou..ou + nf * e], Some(dx));
}

// ---------------------------------------------------------------------------------------------------------------------
// Cross-entropy
// ---------------------------------------------------------------------------------------------------------------------

/// The loss of `targets.len()` rows of `vocab` logits: the sum over the counted targets of `-ln softmax(row)[target] * w` (`w` is the
/// weight of one target, `1 / N` for a mean over `N`). A target equal to `IGNORE` is not counted. With `dlogits` the gradient is
/// WRITTEN there (not added): `(softmax(row) - onehot(target)) * w`, zero for the rows that are not counted.
pub(crate) fn cross_entropy<T: Real>(logits: &[T], vocab: usize, targets: &[u32], w: T, mut dlogits: Option<&mut [T]>) -> f64 {
    assert!(vocab > 0 && logits.len() == targets.len() * vocab, "tinytrain: cross-entropy shapes");
    if let Some(d) = dlogits.as_deref_mut() {
        assert!(d.len() == logits.len(), "tinytrain: cross-entropy shapes");
        for x in d.iter_mut() {
            *x = T::ZERO;
        }
    }
    let k = if tt_plant(17) { T::ONE } else { w };
    let mut loss = 0f64;
    for (i, &tg) in targets.iter().enumerate() {
        if tg == IGNORE {
            continue;
        }
        let tg = tg as usize;
        assert!(tg < vocab, "tinytrain: a target is outside the vocabulary");
        let row = &logits[i * vocab..(i + 1) * vocab];
        let mut mx = row[0];
        for &x in row {
            if x > mx {
                mx = x;
            }
        }
        let mut z = T::ZERO;
        for &x in row {
            z += (x - mx).exp();
        }
        loss += ((mx + z.ln() - row[tg]) * w).to_f64();
        if let Some(d) = dlogits.as_deref_mut() {
            let dr = &mut d[i * vocab..(i + 1) * vocab];
            for (o, &x) in dr.iter_mut().zip(row) {
                *o = (x - mx).exp() / z * k;
            }
            dr[tg] -= k;
        }
    }
    loss
}
