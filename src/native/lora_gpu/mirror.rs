//! A25-LORAGPU: the CPU MIRROR of every WGSL kernel of the GPU LoRA trainer (`shaders/*.wgsl`). Each function here is the same math in the same
//! operation order as its shader (plain sequential f32, the lane-and-tree reductions written out), so that:
//! - the GPU program (`ops.rs`) can be run on the CPU and compared with the CPU trainer (`lora_p0` layer forward and backward) in the normal
//!   test suite, which proves the DATAFLOW and the MATH of the program without a GPU;
//! - the ignored GPU tests compare the real WGSL against this mirror (only rounding differs: the GPU may fuse multiply-adds and its `exp` is not
//!   the libm one).
//!
//! Planted bugs (tests only): `BURITI_PLANT_A25_LORAGPU=<n>` or `set_plant(n)` (a thread-local, so parallel tests do not see each other):
//! 1 the RoPE backward rotates forward, 2 no maximum subtraction in the softmax (attention and cross-entropy), 3 the cross-entropy ignores
//! its mask, 4 AdamW without the bias correction of the first moment, 5 SiLU derivative taken as the sigmoid alone, 6 the RMSNorm backward drops
//! the `c` term, 7 only the first head of a key/value group adds into dk and dv, 8 the causal mask is forgotten in dq, 9 the gradient of B^T
//! forgets the scale (set in `ops.rs`), 10 the attention forward adds the keys after the query (no causal mask).

#![allow(dead_code)]

#[cfg(test)]
thread_local! {
    static PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The planted bug of this thread (tests only; 0 in the program).
#[cfg(test)]
pub fn plant() -> u32 {
    PLANT.with(|c| c.get())
}
#[cfg(not(test))]
#[inline(always)]
pub fn plant() -> u32 {
    0
}
#[cfg(test)]
pub fn set_plant(n: u32) {
    PLANT.with(|c| c.set(n));
}

/// Lanes of the row reductions (the workgroup size of `rms_fwd`, `rms_bwd`, `ce`).
pub const LANES: usize = 256;

/// `C = alpha * (A op B) (+ C)`. Modes: 0 NT `A[m,k] . B[n,k]^T`, 1 NN `A[m,k] . B[k,n]`, 2 TN `A[k,m]^T . B[k,n]`. `C` is `[m, n]`.
/// Every output sums over k in ascending order, like `mm.wgsl`.
pub fn mm(mode: u32, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, alpha: f32, acc: bool) {
    assert!(mode <= 2, "mm mode {mode}");
    for row in 0..m {
        for col in 0..n {
            let mut s = 0f32;
            for kk in 0..k {
                let (av, bv) = match mode {
                    0 => (a[row * k + kk], b[col * k + kk]),
                    1 => (a[row * k + kk], b[kk * n + col]),
                    _ => (a[kk * m + row], b[kk * n + col]),
                };
                s += av * bv;
            }
            let i = row * n + col;
            c[i] = if acc { c[i] + alpha * s } else { alpha * s };
        }
    }
}

/// Lanes of `rank.wgsl`.
const RANK_LANES: usize = 64;

fn dot4(a: &[f32], b: &[f32]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// `Y = X W^T (+ bias) (+ scale H BT)` in the order of `proj.wgsl`: K in groups of four, then the bias, then the LoRA sum (r ascending).
#[allow(clippy::too_many_arguments)]
pub fn proj(x: &[f32], w: &[f32], h: &[f32], bt: &[f32], bias: Option<&[f32]>, y: &mut [f32], t: usize, n: usize, k: usize, r: usize, scale: f32) {
    assert!(n % 4 == 0 && k % 4 == 0 && r % 4 == 0, "proj: {n} x {k}, rank {r}");
    for ti in 0..t {
        for o in 0..n {
            let mut s = 0f32;
            for (wv, xv) in w[o * k..(o + 1) * k].chunks_exact(4).zip(x[ti * k..(ti + 1) * k].chunks_exact(4)) {
                s += dot4(wv, xv);
            }
            if let Some(b) = bias {
                s += b[o];
            }
            if r > 0 {
                let mut l = 0f32;
                for q in 0..r {
                    l += h[ti * r + q] * bt[q * n + o];
                }
                s += scale * l;
            }
            y[ti * n + o] = s;
        }
    }
}

/// `DX (+)= DY W + DH A` in the order of `back.wgsl` (both sums ascending).
#[allow(clippy::too_many_arguments)]
pub fn back(dy: &[f32], w: &[f32], dh: &[f32], a: &[f32], dx: &mut [f32], t: usize, n: usize, k: usize, r: usize, acc: bool) {
    assert!(n % 4 == 0 && r % 4 == 0, "back: {n} columns, rank {r}");
    for ti in 0..t {
        for i in 0..n {
            let mut s = 0f32;
            for o in 0..k {
                s += dy[ti * k + o] * w[o * n + i];
            }
            let mut l = 0f32;
            for q in 0..r {
                l += dh[ti * r + q] * a[q * n + i];
            }
            let v = s + l;
            let at = ti * n + i;
            dx[at] = if acc { dx[at] + v } else { v };
        }
    }
}

/// `H = alpha X A^T` in the order of `rank.wgsl`: 64 lanes, lane `l` adds the groups of four `l, l + 64, ...`, then a halving tree.
pub fn rank(x: &[f32], a: &[f32], h: &mut [f32], t: usize, r: usize, k: usize, alpha: f32) {
    assert!(k % 4 == 0 && r % 4 == 0, "rank: {k} columns, rank {r}");
    for ti in 0..t {
        let xr = &x[ti * k..(ti + 1) * k];
        for q in 0..r {
            let ar = &a[q * k..(q + 1) * k];
            let mut parts = [0f32; RANK_LANES];
            for (i, (av, xv)) in ar.chunks_exact(4).zip(xr.chunks_exact(4)).enumerate() {
                parts[i % RANK_LANES] += dot4(av, xv);
            }
            let mut s = RANK_LANES / 2;
            while s > 0 {
                for l in 0..s {
                    parts[l] += parts[l + s];
                }
                s >>= 1;
            }
            h[ti * r + q] = alpha * parts[0];
        }
    }
}

/// The reduction of the RMSNorm kernels: 256 lanes, lane `l` adds the elements `l, l + 256, ...` in order, then a halving tree.
fn lane_tree(parts: &mut [f32; LANES]) -> f32 {
    let mut s = LANES / 2;
    while s > 0 {
        for l in 0..s {
            parts[l] += parts[l + s];
        }
        s >>= 1;
    }
    parts[0]
}

/// Sum of squares of one row in the order of `rms_fwd.wgsl`.
pub fn row_sumsq(x: &[f32]) -> f32 {
    let mut parts = [0f32; LANES];
    for (lane, part) in parts.iter_mut().enumerate() {
        let mut acc = 0f32;
        let mut i = lane;
        while i < x.len() {
            acc += x[i] * x[i];
            i += LANES;
        }
        *part = acc;
    }
    lane_tree(&mut parts)
}

/// `y[r] = x[r] * inv_r * w`, `rstd[r] = inv_r`, over `rows` rows of `n` values.
pub fn rms_fwd(x: &[f32], w: &[f32], y: &mut [f32], rstd: &mut [f32], n: usize, rows: usize, eps: f32) {
    for row in 0..rows {
        let xr = &x[row * n..(row + 1) * n];
        let ss = row_sumsq(xr) / n as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        rstd[row] = inv;
        for i in 0..n {
            y[row * n + i] = xr[i] * inv * w[i];
        }
    }
}

/// `dx += r dy w - x c`, `c = r^3 s / n`, `s = sum dy w x` (lane-and-tree order). Planted bug 6 drops `c`.
pub fn rms_bwd(x: &[f32], w: &[f32], rstd: &[f32], dy: &[f32], dx: &mut [f32], n: usize, rows: usize) {
    for row in 0..rows {
        let base = row * n;
        let mut parts = [0f32; LANES];
        for (lane, part) in parts.iter_mut().enumerate() {
            let mut acc = 0f32;
            let mut i = lane;
            while i < n {
                acc += dy[base + i] * w[i] * x[base + i];
                i += LANES;
            }
            *part = acc;
        }
        let s = lane_tree(&mut parts);
        let r = rstd[row];
        let c = if plant() == 6 { 0.0 } else { r * r * r * s / n as f32 };
        for i in 0..n {
            dx[base + i] += r * dy[base + i] * w[i] - x[base + i] * c;
        }
    }
}

/// RoPE in place on `x[t, nheads, hd]` with `cs[(ti * hd/2 + i) * 2] = sin`, `+ 1 = cos`. Planted bug 1: `inverse` is ignored.
pub fn rope(x: &mut [f32], cs: &[f32], t: usize, nheads: usize, hd: usize, norm: bool, inverse: bool) {
    let hh = hd / 2;
    let inverse = if plant() == 1 { false } else { inverse };
    for ti in 0..t {
        for h in 0..nheads {
            let base = (ti * nheads + h) * hd;
            for ii in 0..hh {
                let mut s = cs[(ti * hh + ii) * 2];
                let co = cs[(ti * hh + ii) * 2 + 1];
                if inverse {
                    s = -s;
                }
                let (ia, ib) = if norm { (2 * ii, 2 * ii + 1) } else { (ii, ii + hh) };
                let (va, vb) = (x[base + ia], x[base + ib]);
                x[base + ia] = va * co - vb * s;
                x[base + ib] = va * s + vb * co;
            }
        }
    }
}

/// `y[i] += bias[i % n]` over `total` values.
pub fn bias_add(bias: &[f32], y: &mut [f32], n: usize, total: usize) {
    for i in 0..total {
        y[i] += bias[i % n];
    }
}

/// Elementwise helpers: op 0 `c = 0`, 1 `c = a`, 2 `c += a`, 3 `c = alpha a`.
pub fn ew(op: u32, a: &[f32], c: &mut [f32], n: usize, alpha: f32) {
    for i in 0..n {
        match op {
            0 => c[i] = 0.0,
            1 => c[i] = a[i],
            2 => c[i] += a[i],
            _ => c[i] = alpha * a[i],
        }
    }
}

pub fn swiglu_fwd(g: &[f32], u: &[f32], a: &mut [f32], n: usize) {
    for i in 0..n {
        let gv = g[i];
        a[i] = gv / (1.0 + (-gv).exp()) * u[i];
    }
}

/// Planted bug 5: `dsilu` is the sigmoid alone.
pub fn swiglu_bwd(g: &[f32], u: &[f32], da: &[f32], dg: &mut [f32], du: &mut [f32], n: usize) {
    for i in 0..n {
        let gv = g[i];
        let sg = 1.0 / (1.0 + (-gv).exp());
        let silu = gv * sg;
        let dsilu = if plant() == 5 { sg } else { sg * (1.0 + gv * (1.0 - sg)) };
        du[i] = da[i] * silu;
        dg[i] = da[i] * u[i] * dsilu;
    }
}

/// Causal attention forward, `ctx[t, nh*hd]`, `mld[(ti*nh + h)*3 + {0,1}] = (max, sum)`. Planted bugs: 2 the maximum is taken as 0, 10 the keys after the
/// query are included.
pub fn attn_fwd(q: &[f32], k: &[f32], v: &[f32], ctx: &mut [f32], mld: &mut [f32], t: usize, nh: usize, nkv: usize, hd: usize, scale: f32) {
    let gs = nh / nkv;
    let (qd, kvd) = (nh * hd, nkv * hd);
    for ti in 0..t {
        for h in 0..nh {
            let i = ti * nh + h;
            let g = h / gs;
            let qb = ti * qd + h * hd;
            let lim = if plant() == 10 { t } else { ti + 1 };
            let score = |j: usize| -> f32 {
                let kb = j * kvd + g * hd;
                let mut s0 = 0f32;
                for d in 0..hd {
                    s0 += q[qb + d] * k[kb + d];
                }
                s0 * scale
            };
            let mut mx = -3.0e38f32;
            for j in 0..lim {
                let sc = score(j);
                if sc > mx {
                    mx = sc;
                }
            }
            if plant() == 2 {
                mx = 0.0;
            }
            let mut sum = 0f32;
            for j in 0..lim {
                sum += (score(j) - mx).exp();
            }
            let inv = 1.0 / sum;
            for d in 0..hd {
                ctx[qb + d] = 0.0;
            }
            for j in 0..lim {
                let pj = (score(j) - mx).exp() * inv;
                let kb = j * kvd + g * hd;
                for d in 0..hd {
                    ctx[qb + d] += pj * v[kb + d];
                }
            }
            mld[i * 3] = mx;
            mld[i * 3 + 1] = sum;
        }
    }
}

/// `mld[i*3 + 2] = sum_d dctx[i, d] ctx[i, d]` for the `rows` pairs (query, head).
pub fn attn_d(dctx: &[f32], ctx: &[f32], mld: &mut [f32], rows: usize, hd: usize) {
    for i in 0..rows {
        let mut s = 0f32;
        for d in 0..hd {
            s += dctx[i * hd + d] * ctx[i * hd + d];
        }
        mld[i * 3 + 2] = s;
    }
}

/// dq. Planted bug 8: the keys after the query are included.
pub fn attn_bwd_q(q: &[f32], k: &[f32], v: &[f32], dctx: &[f32], mld: &[f32], dq: &mut [f32], t: usize, nh: usize, nkv: usize, hd: usize, scale: f32) {
    let gs = nh / nkv;
    let (qd, kvd) = (nh * hd, nkv * hd);
    for ti in 0..t {
        for h in 0..nh {
            let i = ti * nh + h;
            let g = h / gs;
            let qb = ti * qd + h * hd;
            let mx = mld[i * 3];
            let inv = 1.0 / mld[i * 3 + 1];
            let dd = mld[i * 3 + 2];
            for d in 0..hd {
                dq[qb + d] = 0.0;
            }
            let lim = if plant() == 8 { t } else { ti + 1 };
            for j in 0..lim {
                let kb = j * kvd + g * hd;
                let (mut sc0, mut dp) = (0f32, 0f32);
                for d in 0..hd {
                    sc0 += q[qb + d] * k[kb + d];
                    dp += dctx[qb + d] * v[kb + d];
                }
                let pj = (sc0 * scale - mx).exp() * inv;
                let ds = pj * (dp - dd) * scale;
                for d in 0..hd {
                    dq[qb + d] += ds * k[kb + d];
                }
            }
        }
    }
}

/// dk and dv. Planted bug 7: only the first head of a group adds.
pub fn attn_bwd_kv(q: &[f32], k: &[f32], v: &[f32], dctx: &[f32], mld: &[f32], dk: &mut [f32], dv: &mut [f32], t: usize, nh: usize, nkv: usize, hd: usize, scale: f32) {
    let gs = nh / nkv;
    let (qd, kvd) = (nh * hd, nkv * hd);
    for j in 0..t {
        for g in 0..nkv {
            let ob = j * kvd + g * hd;
            for d in 0..hd {
                dk[ob + d] = 0.0;
                dv[ob + d] = 0.0;
            }
            for hi in 0..gs {
                if plant() == 7 && hi > 0 {
                    continue;
                }
                let h = g * gs + hi;
                for ti in j..t {
                    let qb = ti * qd + h * hd;
                    let idx = ti * nh + h;
                    let (mut sc0, mut dp) = (0f32, 0f32);
                    for d in 0..hd {
                        sc0 += q[qb + d] * k[ob + d];
                        dp += dctx[qb + d] * v[ob + d];
                    }
                    let pj = (sc0 * scale - mld[idx * 3]).exp() * (1.0 / mld[idx * 3 + 1]);
                    let ds = pj * (dp - mld[idx * 3 + 2]) * scale;
                    for d in 0..hd {
                        dk[ob + d] += ds * q[qb + d];
                        dv[ob + d] += pj * dctx[qb + d];
                    }
                }
            }
        }
    }
}

/// Cross-entropy with the answer mask over `[np, v]` logits. `tg` and `mask` are plain integers here (the GPU reads u32 arrays). Planted bugs: 2 no
/// maximum subtraction, 3 the mask is ignored.
pub fn ce_masked(logits: &[f32], tg: &[u32], mask: &[u32], loss: &mut [f32], dl: &mut [f32], np: usize, v: usize, n_counted: u32) {
    let nc = n_counted as f32;
    for row in 0..np {
        let base = row * v;
        if mask[row] == 0 && plant() != 3 {
            for i in 0..v {
                dl[base + i] = 0.0;
            }
            loss[row] = 0.0;
            continue;
        }
        let mut parts = [-3.0e38f32; LANES];
        for (lane, part) in parts.iter_mut().enumerate() {
            let mut i = lane;
            while i < v {
                if logits[base + i] > *part {
                    *part = logits[base + i];
                }
                i += LANES;
            }
        }
        let mut s = LANES / 2;
        while s > 0 {
            for l in 0..s {
                if parts[l + s] > parts[l] {
                    parts[l] = parts[l + s];
                }
            }
            s >>= 1;
        }
        let mx = if plant() == 2 { 0.0 } else { parts[0] };
        let mut sp = [0f32; LANES];
        for (lane, part) in sp.iter_mut().enumerate() {
            let mut acc = 0f32;
            let mut i = lane;
            while i < v {
                acc += (logits[base + i] - mx).exp();
                i += LANES;
            }
            *part = acc;
        }
        let sum = lane_tree(&mut sp);
        let tgt = tg[row] as usize;
        loss[row] = sum.ln() + mx - logits[base + tgt];
        for i in 0..v {
            let oh = if i == tgt { 1.0 } else { 0.0 };
            dl[base + i] = ((logits[base + i] - mx).exp() / sum - oh) / nc;
        }
    }
}

/// Hyper-parameters of one AdamW update (bias corrections already computed for the step).
#[derive(Clone, Copy, Debug)]
pub struct AdamP {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub wd: f32,
    pub bc1: f32,
    pub bc2: f32,
    pub gscale: f32,
}

impl AdamP {
    /// For the 1-based step `t`, like `adamw_update` of the CPU trainer.
    pub fn for_step(lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, t: u64, gscale: f32) -> AdamP {
        let bc1 = (1.0 - (b1 as f64).powi(t as i32)) as f32;
        let bc2 = (1.0 - (b2 as f64).powi(t as i32)) as f32;
        AdamP { lr, b1, b2, eps, wd, bc1, bc2, gscale }
    }
}

/// Planted bug 4: the first moment is not bias-corrected.
pub fn adam(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], n: usize, hp: &AdamP) {
    let bc1 = if plant() == 4 { 1.0 } else { hp.bc1 };
    for i in 0..n {
        let gi = g[i] * hp.gscale;
        let mi = hp.b1 * m[i] + (1.0 - hp.b1) * gi;
        let vi = hp.b2 * v[i] + (1.0 - hp.b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        let mh = mi / bc1;
        let vh = vi / hp.bc2;
        w[i] = w[i] - hp.lr * (mh / (vh.sqrt() + hp.eps) + hp.wd * w[i]);
    }
}
