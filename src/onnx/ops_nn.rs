//! Neural-network operators of the pure-Rust ONNX interpreter (fork T1b, 2026-12-22).
//!
//! Every function works on plain `f32` slices with explicit shapes (row-major), so the executor in `exec.rs` only has to unpack its
//! tensors. All of them are safe code, refuse bad shapes with an English message (never a panic) and give the SAME bits whatever the
//! number of rayon threads: the parallel unit is always one independent piece of the output (an output channel block, a row, a
//! (direction, batch) pair) and the order of the additions inside one output element never depends on the thread count.
//!
//! Final signatures (what the executor calls):
//! * [`conv1d`] `(x, [N,C,L], w, [M,C/group,K], bias, stride, pad_begin, pad_end, dilation, group) -> (data, [N,M,L'])`
//! * [`conv_transpose1d`] `(x, [N,C,L], w, [C,M/group,K], bias, stride, pad_begin, pad_end, output_padding, dilation, group)`
//! * [`lstm`] / [`lstm_with_state`] `(x [seq,batch,input], w [dirs,4H,input], r [dirs,4H,H], b [dirs,8H], hidden, bidirectional, seq_lens)`
//!   -> [`LstmOut`] with `y [seq,dirs,batch,H]`, `y_h` and `y_c` `[dirs,batch,H]`. The graphs of Kitten TTS 2 give an initial state
//!   (zeros made by `ConstantOfShape`): use `lstm_with_state` for it, `lstm` is the same with zero states.
//! * [`resize_nearest`], [`layer_norm`] / [`layer_norm_checked`], [`pad_reflect`]
//! * [`dequantize_linear_int8`] / [`dequantize_linear_u8`] (+ `_checked`), [`dequantize_linear_block_int8`], [`dequantize_linear_block_int4`]
//! * [`f16_bits_to_f32`], [`f32_to_f16_bits`], [`round_f16`]: the scales of the int4 graphs are `float16` and the graph rounds the
//!   dequantized weight to `float16` before its `Cast` to `float32`; `round_f16` reproduces that rounding.
//!
//! The functions of the families that return a plain `Vec<f32>` (`layer_norm`, the per-axis `dequantize_linear_*`) return an EMPTY
//! vector when their inputs are inconsistent: the executor should call the `_checked` twin, which says why.

use rayon::prelude::*;

/// Planted defects of the tests: `BURITI_PLANT_A40_ONNXNN=<n>` (read once per process; `node tools/plants.js` runs the tests with each id and
/// expects a failure). Always false outside the tests. There is no in-process switch on purpose: other tests of the crate call these
/// functions at the same time.
#[cfg(test)]
#[inline]
fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A40_ONNXNN").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// The largest tensor any function here builds or accepts: 1 GiB of `f32`.
const MAX_ELEMS: usize = 1 << 28;

/// Product of a shape with overflow and size checks.
fn prod_checked(shape: &[usize], what: &str) -> Result<usize, String> {
    let mut p: usize = 1;
    for &d in shape {
        p = p.checked_mul(d).ok_or_else(|| format!("{what}: the shape is too large"))?;
        if p > MAX_ELEMS {
            return Err(format!("{what}: the tensor would hold more than {MAX_ELEMS} elements (1 GiB of float32)"));
        }
    }
    Ok(p)
}

/// Eight independent partial sums in a fixed order: vectorizes and gives the same bits on every run and thread count.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let o = c * 8;
        for l in 0..8 {
            acc[l] += a[o + l] * b[o + l];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    s
}

// ------------------------------------------------------------------------------------------------------------------ Conv

/// Output channels computed together (they share every load of the input).
const MB: usize = 4;
/// Output positions per tile: `MB * TILE` accumulators stay in the L1 cache.
const TILE: usize = 512;

struct ConvCtx<'a> {
    x: &'a [f32],
    w: &'a [f32],
    bias: Option<&'a [f32]>,
    c: usize,
    l: usize,
    cg: usize,
    k: usize,
    stride: usize,
    pb: usize,
    dil: usize,
    out_len: usize,
}

struct Blk {
    ni: usize,
    g: usize,
    m0: usize,
    mc: usize,
}

/// The positions `t` of the output with `0 <= t * stride + off < l`, as a half-open range.
#[inline]
fn tap_range(off: isize, l: usize, stride: usize, out_len: usize) -> (usize, usize) {
    let t_min = if off >= 0 { 0 } else { ((-off) as usize).div_ceil(stride) };
    let top = l as isize - 1 - off;
    let t_max = if top < 0 { 0 } else { (top as usize) / stride + 1 };
    (t_min, t_max.min(out_len))
}

fn conv_block(cx: &ConvCtx, b: &Blk, out: &mut [f32]) {
    let xbase = (b.ni * cx.c + b.g * if plant(4) { 0 } else { cx.cg }) * cx.l;
    let mut t0 = 0;
    while t0 < cx.out_len {
        let t1 = (t0 + TILE).min(cx.out_len);
        let tw = t1 - t0;
        let mut acc = [[0f32; TILE]; MB];
        for j in 0..b.mc {
            let bv = cx.bias.map_or(0.0, |bs| bs[b.m0 + j]);
            for v in &mut acc[j][..tw] {
                *v = bv;
            }
        }
        for cl in 0..cx.cg {
            let xrow = &cx.x[xbase + cl * cx.l..xbase + (cl + 1) * cx.l];
            for kk in 0..cx.k {
                let dil = if plant(6) { 1 } else { cx.dil };
                let off = (kk * dil) as isize - cx.pb as isize;
                let (tmin, tmax) = tap_range(off, cx.l, cx.stride, cx.out_len);
                let lo = t0.max(tmin);
                let hi = t1.min(tmax);
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let mut wv = [0f32; MB];
                for j in 0..b.mc {
                    wv[j] = cx.w[((b.m0 + j) * cx.cg + cl) * cx.k + kk];
                }
                if cx.stride == 1 {
                    let s = (lo as isize + off) as usize;
                    let xs = &xrow[s..s + n];
                    if b.mc == MB {
                        let [a0, a1, a2, a3] = &mut acc;
                        let (a0, a1, a2, a3) = (&mut a0[lo - t0..lo - t0 + n], &mut a1[lo - t0..lo - t0 + n], &mut a2[lo - t0..lo - t0 + n], &mut a3[lo - t0..lo - t0 + n]);
                        for i in 0..n {
                            let xv = xs[i];
                            a0[i] += wv[0] * xv;
                            a1[i] += wv[1] * xv;
                            a2[i] += wv[2] * xv;
                            a3[i] += wv[3] * xv;
                        }
                    } else {
                        for j in 0..b.mc {
                            let aj = &mut acc[j][lo - t0..lo - t0 + n];
                            let wj = wv[j];
                            for i in 0..n {
                                aj[i] += wj * xs[i];
                            }
                        }
                    }
                } else {
                    for j in 0..b.mc {
                        let aj = &mut acc[j];
                        let wj = wv[j];
                        for t in lo..hi {
                            let xi = (t * cx.stride) as isize + off;
                            aj[t - t0] += wj * xrow[xi as usize];
                        }
                    }
                }
            }
        }
        for j in 0..b.mc {
            out[j * cx.out_len + t0..j * cx.out_len + t1].copy_from_slice(&acc[j][..tw]);
        }
        t0 = t1;
    }
}

/// ONNX `Conv` in one dimension (`kernel_shape` is `w_shape[2]`, `auto_pad` is the caller's business).
/// `x` is `[N,C,L]`, `w` is `[M, C/group, K]`, the result is `[N, M, L']` with
/// `L' = (L + pad_begin + pad_end - dilation*(K-1) - 1) / stride + 1`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    x: &[f32],
    x_shape: [usize; 3],
    w: &[f32],
    w_shape: [usize; 3],
    bias: Option<&[f32]>,
    stride: usize,
    pad_begin: usize,
    pad_end: usize,
    dilation: usize,
    group: usize,
) -> Result<(Vec<f32>, [usize; 3]), String> {
    let [n, c, l] = x_shape;
    let [m, cg, k] = w_shape;
    if stride == 0 || dilation == 0 || group == 0 {
        return Err("conv1d: stride, dilation and group must be at least 1".into());
    }
    if k == 0 {
        return Err("conv1d: the kernel is empty".into());
    }
    if c % group != 0 || m % group != 0 {
        return Err("conv1d: the group must divide the input and the output channels".into());
    }
    if cg.checked_mul(group) != Some(c) {
        return Err("conv1d: the weight has a wrong number of input channels for this group".into());
    }
    if prod_checked(&[n, c, l], "conv1d input")? != x.len() {
        return Err("conv1d: the input length does not match its shape".into());
    }
    if prod_checked(&[m, cg, k], "conv1d weight")? != w.len() {
        return Err("conv1d: the weight length does not match its shape".into());
    }
    if let Some(bs) = bias {
        if bs.len() != m {
            return Err("conv1d: the bias must have one value per output channel".into());
        }
    }
    let span = dilation
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| "conv1d: the kernel is too large".to_string())?;
    let pe = if plant(5) { 0 } else { pad_end };
    let padded = l
        .checked_add(pad_begin)
        .and_then(|v| v.checked_add(pe))
        .ok_or_else(|| "conv1d: the padding is too large".to_string())?;
    if padded < span {
        return Err("conv1d: the kernel is larger than the padded input".into());
    }
    let out_len = (padded - span) / stride + 1;
    let total = prod_checked(&[n, m, out_len], "conv1d output")?;
    let cx = ConvCtx { x, w, bias, c, l, cg, k, stride, pb: pad_begin, dil: dilation, out_len };
    let mg = m / group;
    let mut blks = Vec::new();
    for ni in 0..n {
        for g in 0..group {
            let mut j = 0;
            while j < mg {
                let mc = (mg - j).min(MB);
                blks.push(Blk { ni, g, m0: g * mg + j, mc });
                j += mc;
            }
        }
    }
    let mut out = vec![0f32; total];
    {
        let mut pieces: Vec<(Blk, &mut [f32])> = Vec::with_capacity(blks.len());
        let mut rest: &mut [f32] = &mut out;
        for b in blks {
            let r = std::mem::take(&mut rest);
            let (head, tail) = r.split_at_mut(b.mc * out_len);
            pieces.push((b, head));
            rest = tail;
        }
        pieces.into_par_iter().for_each(|(b, o)| conv_block(&cx, &b, o));
    }
    Ok((out, [n, m, out_len]))
}

// ------------------------------------------------------------------------------------------------------------ ConvTranspose

/// ONNX `ConvTranspose` in one dimension. `x` is `[N,C,L]`, `w` is `[C, M/group, K]`, the result is `[N, M, L']` with
/// `L' = stride*(L-1) + output_padding + dilation*(K-1) + 1 - pad_begin - pad_end` (`M = w_shape[1] * group`).
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    x: &[f32],
    x_shape: [usize; 3],
    w: &[f32],
    w_shape: [usize; 3],
    bias: Option<&[f32]>,
    stride: usize,
    pad_begin: usize,
    pad_end: usize,
    output_padding: usize,
    dilation: usize,
    group: usize,
) -> Result<(Vec<f32>, [usize; 3]), String> {
    let [n, c_in, l] = x_shape;
    let [wc, mg, k] = w_shape;
    if stride == 0 || dilation == 0 || group == 0 {
        return Err("conv_transpose1d: stride, dilation and group must be at least 1".into());
    }
    if k == 0 {
        return Err("conv_transpose1d: the kernel is empty".into());
    }
    if wc != c_in {
        return Err("conv_transpose1d: the weight must have one row per input channel".into());
    }
    if c_in % group != 0 {
        return Err("conv_transpose1d: the group must divide the input channels".into());
    }
    let c_out = mg.checked_mul(group).ok_or_else(|| "conv_transpose1d: too many channels".to_string())?;
    if prod_checked(&[n, c_in, l], "conv_transpose1d input")? != x.len() {
        return Err("conv_transpose1d: the input length does not match its shape".into());
    }
    if prod_checked(&[wc, mg, k], "conv_transpose1d weight")? != w.len() {
        return Err("conv_transpose1d: the weight length does not match its shape".into());
    }
    if let Some(bs) = bias {
        if bs.len() != c_out {
            return Err("conv_transpose1d: the bias must have one value per output channel".into());
        }
    }
    if l == 0 {
        return Err("conv_transpose1d: the input is empty".into());
    }
    let op = if plant(3) { 0 } else { output_padding };
    let full = (l as u128 - 1) * stride as u128 + op as u128 + (k as u128 - 1) * dilation as u128 + 1;
    let cut = pad_begin as u128 + pad_end as u128;
    if full <= cut {
        return Err("conv_transpose1d: the padding removes the whole output".into());
    }
    let out_len = usize::try_from(full - cut).map_err(|_| "conv_transpose1d: the output is too long".to_string())?;
    let total = prod_checked(&[n, c_out, out_len], "conv_transpose1d output")?;
    let cin_g = c_in / group;
    let pb = (if plant(13) { 0 } else { pad_begin }) as isize;
    let mut out = vec![0f32; total];
    out.par_chunks_mut(out_len).enumerate().for_each(|(idx, row)| {
        let ni = idx / c_out;
        let o = idx % c_out;
        let g = o / mg;
        let ml = o % mg;
        if let Some(bs) = bias {
            let bv = bs[o];
            for v in row.iter_mut() {
                *v = bv;
            }
        }
        for cl in 0..cin_g {
            let ci = g * cin_g + cl;
            let xrow = &x[(ni * c_in + ci) * l..(ni * c_in + ci + 1) * l];
            let wrow = &w[(ci * mg + ml) * k..(ci * mg + ml + 1) * k];
            for (li, &xv) in xrow.iter().enumerate() {
                let base = (li * stride) as isize - pb;
                let kk_lo = if base >= 0 { 0 } else { ((-base) as usize).div_ceil(dilation) };
                let top = out_len as isize - 1 - base;
                if top < 0 {
                    continue;
                }
                let kk_hi = k.min(top as usize / dilation + 1);
                if kk_lo >= kk_hi {
                    continue;
                }
                if dilation == 1 {
                    let t0 = (base + kk_lo as isize) as usize;
                    let cnt = kk_hi - kk_lo;
                    for (ov, &wv) in row[t0..t0 + cnt].iter_mut().zip(&wrow[kk_lo..kk_hi]) {
                        *ov += xv * wv;
                    }
                } else {
                    for kk in kk_lo..kk_hi {
                        let t = (base + (kk * dilation) as isize) as usize;
                        row[t] += xv * wrow[kk];
                    }
                }
            }
        }
    });
    Ok((out, [n, c_out, out_len]))
}

// -------------------------------------------------------------------------------------------------------------------- LSTM

/// Result of [`lstm`]: `y` is `[seq, dirs, batch, hidden]`, `y_h` and `y_c` are `[dirs, batch, hidden]`.
#[derive(Clone, Debug, PartialEq)]
pub struct LstmOut {
    pub y: Vec<f32>,
    pub y_h: Vec<f32>,
    pub y_c: Vec<f32>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ONNX `LSTM` with zero initial states (see [`lstm_with_state`]).
#[allow(clippy::too_many_arguments)]
pub fn lstm(
    x: &[f32],
    x_shape: [usize; 3],
    w: &[f32],
    r: &[f32],
    b: Option<&[f32]>,
    hidden: usize,
    bidirectional: bool,
    seq_lens: Option<&[i32]>,
) -> Result<LstmOut, String> {
    lstm_with_state(x, x_shape, w, r, b, hidden, bidirectional, seq_lens, None, None)
}

/// ONNX `LSTM`: gates in the file order `i, o, f, c` (the rows of `w` and `r`), activations sigmoid, tanh, tanh, no peepholes, no clip,
/// no `input_forget`, `layout = 0`. `x` is `[seq, batch, input]`, `w` is `[dirs, 4*hidden, input]`, `r` is `[dirs, 4*hidden, hidden]`,
/// `b` is `[dirs, 8*hidden]` (`Wb` then `Rb`, each in gate order `i,o,f,c`) or absent (zeros). The backward direction (direction 1)
/// runs the sequence reversed and stores its outputs at the ORIGINAL time positions. With `seq_lens` a sequence shorter than `seq`
/// leaves its output rows after the end at zero and `y_h`/`y_c` hold the state after the last valid step (backward: it starts at
/// the last valid step). `initial_h` / `initial_c` are `[dirs, batch, hidden]` (zeros when absent).
#[allow(clippy::too_many_arguments)]
pub fn lstm_with_state(
    x: &[f32],
    x_shape: [usize; 3],
    w: &[f32],
    r: &[f32],
    b: Option<&[f32]>,
    hidden: usize,
    bidirectional: bool,
    seq_lens: Option<&[i32]>,
    initial_h: Option<&[f32]>,
    initial_c: Option<&[f32]>,
) -> Result<LstmOut, String> {
    let [seq, batch, input] = x_shape;
    let h = hidden;
    let dirs = if bidirectional { 2 } else { 1 };
    if h == 0 || input == 0 || batch == 0 {
        return Err("lstm: hidden size, input size and batch must be at least 1".into());
    }
    let g4 = h.checked_mul(4).ok_or_else(|| "lstm: the hidden size is too large".to_string())?;
    if prod_checked(&[seq, batch, input], "lstm input")? != x.len() {
        return Err("lstm: the input length does not match its shape".into());
    }
    if prod_checked(&[dirs, g4, input], "lstm W")? != w.len() {
        return Err("lstm: W must be [directions, 4*hidden, input]".into());
    }
    if prod_checked(&[dirs, g4, h], "lstm R")? != r.len() {
        return Err("lstm: R must be [directions, 4*hidden, hidden]".into());
    }
    if let Some(bb) = b {
        if bb.len() != dirs * 2 * g4 {
            return Err("lstm: B must be [directions, 8*hidden]".into());
        }
    }
    let state_len = prod_checked(&[dirs, batch, h], "lstm state")?;
    for (name, s) in [("initial_h", initial_h), ("initial_c", initial_c)] {
        if let Some(s) = s {
            if s.len() != state_len {
                return Err(format!("lstm: {name} must be [directions, batch, hidden]"));
            }
        }
    }
    if let Some(sl) = seq_lens {
        if sl.len() != batch {
            return Err("lstm: sequence_lens must have one value per batch item".into());
        }
        if sl.iter().any(|&v| v < 0 || v as usize > seq) {
            return Err("lstm: a sequence length is outside 0..=seq".into());
        }
    }
    let y_len = prod_checked(&[seq, dirs, batch, h], "lstm output")?;
    prod_checked(&[seq, g4], "lstm gate buffer")?;
    let tasks: Vec<(usize, usize)> = (0..dirs).flat_map(|d| (0..batch).map(move |bi| (d, bi))).collect();
    let results: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = tasks
        .par_iter()
        .map(|&(d, bi)| {
            let len = if plant(17) { seq } else { seq_lens.map_or(seq, |s| s[bi] as usize) };
            let wd = &w[d * g4 * input..(d + 1) * g4 * input];
            let rd = &r[d * g4 * h..(d + 1) * g4 * h];
            let mut bsum = vec![0f32; g4];
            if let Some(bb) = b {
                let bd = &bb[d * 2 * g4..(d + 1) * 2 * g4];
                for g in 0..g4 {
                    bsum[g] = if plant(14) { bd[g] } else { bd[g] + bd[g4 + g] };
                }
            }
            let mut xw = vec![0f32; len * g4];
            xw.par_chunks_mut(g4).enumerate().for_each(|(t, row)| {
                let xt = &x[(t * batch + bi) * input..(t * batch + bi + 1) * input];
                for g in 0..g4 {
                    row[g] = bsum[g] + dot(&wd[g * input..(g + 1) * input], xt);
                }
            });
            let so = (d * batch + bi) * h;
            let mut hs: Vec<f32> = initial_h.map_or_else(|| vec![0f32; h], |s| s[so..so + h].to_vec());
            let mut cs: Vec<f32> = initial_c.map_or_else(|| vec![0f32; h], |s| s[so..so + h].to_vec());
            let mut yrows = vec![0f32; seq * h];
            let mut pre = vec![0f32; g4];
            for s in 0..len {
                let t = if d == 1 && !plant(2) { len - 1 - s } else { s };
                for g in 0..g4 {
                    pre[g] = xw[t * g4 + g] + dot(&rd[g * h..(g + 1) * h], &hs);
                }
                for j in 0..h {
                    let gi = sigmoid(pre[j]);
                    let (go, gf) = if plant(1) { (sigmoid(pre[2 * h + j]), sigmoid(pre[h + j])) } else { (sigmoid(pre[h + j]), sigmoid(pre[2 * h + j])) };
                    let gc = pre[3 * h + j].tanh();
                    let c = gf * cs[j] + gi * gc;
                    cs[j] = c;
                    hs[j] = go * c.tanh();
                }
                yrows[t * h..(t + 1) * h].copy_from_slice(&hs);
            }
            (yrows, hs, cs)
        })
        .collect();
    let mut y = vec![0f32; y_len];
    let mut y_h = vec![0f32; state_len];
    let mut y_c = vec![0f32; state_len];
    for (&(d, bi), (yrows, hs, cs)) in tasks.iter().zip(results.iter()) {
        for t in 0..seq {
            let dst = ((t * dirs + d) * batch + bi) * h;
            y[dst..dst + h].copy_from_slice(&yrows[t * h..(t + 1) * h]);
        }
        let so = (d * batch + bi) * h;
        y_h[so..so + h].copy_from_slice(hs);
        y_c[so..so + h].copy_from_slice(cs);
    }
    Ok(LstmOut { y, y_h, y_c })
}

// ------------------------------------------------------------------------------------------------------------------ Resize

fn resize_axis_map(inn: usize, out: usize, coord: &str, nearest: &str) -> Vec<usize> {
    let scale = out as f32 / inn as f32;
    (0..out)
        .map(|o| {
            let of = o as f32;
            let xo = match coord {
                "asymmetric" => of / scale,
                "half_pixel" => {
                    if plant(16) {
                        of / scale
                    } else {
                        (of + 0.5) / scale - 0.5
                    }
                }
                "pytorch_half_pixel" => {
                    if out > 1 {
                        (of + 0.5) / scale - 0.5
                    } else {
                        0.0
                    }
                }
                _ => {
                    // align_corners
                    if out == 1 {
                        0.0
                    } else {
                        of * (inn as f32 - 1.0) / (out as f32 - 1.0)
                    }
                }
            };
            let tie = xo - xo.floor() == 0.5;
            let v = match nearest {
                "floor" => {
                    if plant(12) {
                        xo.round()
                    } else {
                        xo.floor()
                    }
                }
                "ceil" => xo.ceil(),
                "round_prefer_floor" => {
                    if tie {
                        xo.floor()
                    } else {
                        xo.round()
                    }
                }
                _ => {
                    // round_prefer_ceil
                    if tie {
                        xo.ceil()
                    } else {
                        xo.round()
                    }
                }
            };
            (v as isize).clamp(0, inn as isize - 1) as usize
        })
        .collect()
}

/// ONNX `Resize` with `mode = nearest` on an N-dimensional tensor and the output size given (the scales are `out / in`, as the
/// reference computes them in `float32`). `coordinate_transformation_mode`: `asymmetric`, `half_pixel`, `pytorch_half_pixel`,
/// `align_corners`. `nearest_mode`: `floor`, `ceil`, `round_prefer_floor`, `round_prefer_ceil`. Kitten TTS 2 uses
/// `asymmetric` + `floor` (integer upsampling).
pub fn resize_nearest(
    x: &[f32],
    x_shape: &[usize],
    out_shape: &[usize],
    coordinate_transformation_mode: &str,
    nearest_mode: &str,
) -> Result<Vec<f32>, String> {
    let rank = x_shape.len();
    if rank == 0 || out_shape.len() != rank {
        return Err("resize: the input and the output must have the same rank (at least 1)".into());
    }
    if x_shape.iter().any(|&d| d == 0) || out_shape.iter().any(|&d| d == 0) {
        return Err("resize: no dimension may be zero".into());
    }
    if !["asymmetric", "half_pixel", "pytorch_half_pixel", "align_corners"].contains(&coordinate_transformation_mode) {
        return Err(format!("resize: coordinate_transformation_mode '{coordinate_transformation_mode}' is not supported"));
    }
    if !["floor", "ceil", "round_prefer_floor", "round_prefer_ceil"].contains(&nearest_mode) {
        return Err(format!("resize: nearest_mode '{nearest_mode}' is not supported"));
    }
    if prod_checked(x_shape, "resize input")? != x.len() {
        return Err("resize: the input length does not match its shape".into());
    }
    let total = prod_checked(out_shape, "resize output")?;
    let maps: Vec<Vec<usize>> =
        (0..rank).map(|a| resize_axis_map(x_shape[a], out_shape[a], coordinate_transformation_mode, nearest_mode)).collect();
    let mut xstr = vec![1usize; rank];
    for a in (0..rank - 1).rev() {
        xstr[a] = xstr[a + 1] * x_shape[a + 1];
    }
    let last = out_shape[rank - 1];
    let outer = total / last;
    let mut out = vec![0f32; total];
    out.par_chunks_mut(last).enumerate().for_each(|(i, row)| {
        let mut rem = i;
        let mut base = 0usize;
        for a in (0..rank - 1).rev() {
            let idx = rem % out_shape[a];
            rem /= out_shape[a];
            base += maps[a][idx] * xstr[a];
        }
        let ml = &maps[rank - 1];
        for (o, v) in row.iter_mut().enumerate() {
            *v = x[base + ml[o]];
        }
    });
    debug_assert_eq!(outer * last, total);
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------------- LayerNorm

/// ONNX `LayerNormalization` (opset 17): normalizes over the axes `axis..rank` with the biased variance,
/// `y = (x - mean) / sqrt(var + epsilon) * scale + bias`. The mean and variance are summed in `f64`. `scale` (and `bias`) hold one
/// value per normalized element. Empty result when the inputs are inconsistent: use [`layer_norm_checked`] to know why.
pub fn layer_norm(x: &[f32], shape: &[usize], axis: i64, scale: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    layer_norm_checked(x, shape, axis, scale, bias, eps).unwrap_or_default()
}

/// Same as [`layer_norm`] with the reason of a refusal.
pub fn layer_norm_checked(x: &[f32], shape: &[usize], axis: i64, scale: &[f32], bias: Option<&[f32]>, eps: f32) -> Result<Vec<f32>, String> {
    let rank = shape.len() as i64;
    if rank == 0 {
        return Err("layer_norm: the input must have at least one dimension".into());
    }
    let ax = if axis < 0 { axis + rank } else { axis };
    if ax < 0 || ax >= rank {
        return Err("layer_norm: the axis is outside the rank".into());
    }
    let ax = ax as usize;
    if prod_checked(shape, "layer_norm")? != x.len() {
        return Err("layer_norm: the input length does not match its shape".into());
    }
    let n: usize = shape[ax..].iter().product();
    let rows: usize = shape[..ax].iter().product();
    if n == 0 {
        return Err("layer_norm: the normalized part is empty".into());
    }
    if scale.len() != n || bias.is_some_and(|b| b.len() != n) {
        return Err("layer_norm: scale and bias must hold one value per normalized element".into());
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err("layer_norm: epsilon must be a finite non-negative number".into());
    }
    let mut out = vec![0f32; x.len()];
    if rows == 0 {
        return Ok(out);
    }
    let one = |xr: &[f32], yr: &mut [f32]| {
        let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let var = xr.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n as f64;
        let inv = if plant(11) { 1.0 / (var.sqrt() + eps as f64) } else { 1.0 / (var + eps as f64).sqrt() };
        for i in 0..n {
            let nv = ((xr[i] as f64 - mean) * inv) as f32;
            yr[i] = nv * scale[i] + bias.map_or(0.0, |b| b[i]);
        }
    };
    if rows * n >= 16384 && rows > 1 {
        out.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(yr, xr)| one(xr, yr));
    } else {
        for (yr, xr) in out.chunks_mut(n).zip(x.chunks(n)) {
            one(xr, yr);
        }
    }
    Ok(out)
}

// -------------------------------------------------------------------------------------------------------- DequantizeLinear

fn norm_axis(axis: i64, rank: usize, what: &str) -> Result<usize, String> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(format!("{what}: the axis is outside the rank"));
    }
    Ok(a as usize)
}

/// Per-tensor (`axis = None`, one scale) or per-axis dequantization of int8: `y = (q - zero) * scale[channel]` with the
/// subtraction in 32-bit integers, as ONNX defines. Empty result when the inputs are inconsistent: see the `_checked` twin.
pub fn dequantize_linear_int8(q: &[i8], shape: &[usize], scale: &[f32], zero: Option<&[i8]>, axis: Option<i64>) -> Vec<f32> {
    dequantize_linear_int8_checked(q, shape, scale, zero, axis).unwrap_or_default()
}

/// Same as [`dequantize_linear_int8`] with the reason of a refusal.
pub fn dequantize_linear_int8_checked(q: &[i8], shape: &[usize], scale: &[f32], zero: Option<&[i8]>, axis: Option<i64>) -> Result<Vec<f32>, String> {
    let zi = |i: usize| -> i32 { zero.map_or(0, |z| z[i] as i32) };
    per_axis(q.len(), shape, scale.len(), zero.map(|z| z.len()), axis, "dequantize_linear_int8", |i, ch| {
        let zp = if plant(8) { 0 } else { zi(ch) };
        ((q[i] as i32 - zp) as f32) * scale[ch]
    })
}

/// Same for `uint8`.
pub fn dequantize_linear_u8(q: &[u8], shape: &[usize], scale: &[f32], zero: Option<&[u8]>, axis: Option<i64>) -> Vec<f32> {
    dequantize_linear_u8_checked(q, shape, scale, zero, axis).unwrap_or_default()
}

/// Same as [`dequantize_linear_u8`] with the reason of a refusal.
pub fn dequantize_linear_u8_checked(q: &[u8], shape: &[usize], scale: &[f32], zero: Option<&[u8]>, axis: Option<i64>) -> Result<Vec<f32>, String> {
    per_axis(q.len(), shape, scale.len(), zero.map(|z| z.len()), axis, "dequantize_linear_u8", |i, ch| {
        let zp = zero.map_or(0, |z| z[ch] as i32);
        ((q[i] as i32 - zp) as f32) * scale[ch]
    })
}

fn per_axis<F: Fn(usize, usize) -> f32>(
    qlen: usize,
    shape: &[usize],
    slen: usize,
    zlen: Option<usize>,
    axis: Option<i64>,
    what: &str,
    f: F,
) -> Result<Vec<f32>, String> {
    let total = prod_checked(shape, what)?;
    if total != qlen {
        return Err(format!("{what}: the data length does not match its shape"));
    }
    let (dim, inner) = match axis {
        None => (1usize, total.max(1)),
        Some(a) => {
            let a = norm_axis(a, shape.len(), what)?;
            (shape[a], shape[a + 1..].iter().product::<usize>())
        }
    };
    let expect = if axis.is_none() { 1 } else { dim };
    if slen != expect && !(slen == 1 && axis.is_some()) {
        return Err(format!("{what}: the scale must have one value (per tensor) or one per channel of the axis"));
    }
    if let Some(zl) = zlen {
        if zl != slen {
            return Err(format!("{what}: the zero point must have the same length as the scale"));
        }
    }
    let per_tensor = axis.is_none() || slen == 1;
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let ch = if per_tensor || inner == 0 { 0 } else { (i / inner) % dim };
        out.push(f(i, ch));
    }
    Ok(out)
}

/// Element `i` of a packed 4-bit tensor: two values per byte, the LOW nibble is the first element (ONNX `int4`/`uint4`).
#[inline]
fn nibble(packed: &[u8], i: usize, signed: bool) -> i32 {
    let byte = packed[i / 2];
    let low_first = !plant(7);
    let nib = if (i % 2 == 0) == low_first { byte & 0x0F } else { byte >> 4 };
    if signed && !plant(15) {
        (((nib << 4) as i8) >> 4) as i32
    } else {
        nib as i32
    }
}

/// Where the scale of element `i` sits for a block-quantized tensor: the axis dimension is cut into blocks of `block_size`
/// (the last one may be shorter) and the scale tensor has the shape of the data with that dimension replaced by the block count.
struct BlockMap {
    inner: usize,
    dim: usize,
    nblocks: usize,
    block: usize,
}

impl BlockMap {
    fn new(shape: &[usize], axis: usize, block: usize) -> BlockMap {
        let axis = if plant(9) { shape.len() - 1 } else { axis };
        BlockMap { inner: shape[axis + 1..].iter().product(), dim: shape[axis], nblocks: shape[axis].div_ceil(block), block }
    }
    #[inline]
    fn scale_index(&self, i: usize) -> usize {
        let within = i % self.inner.max(1);
        let rest = i / self.inner.max(1);
        let a = rest % self.dim;
        let o = rest / self.dim;
        (o * self.nblocks + a / self.block) * self.inner + within
    }
}

fn block_checks(shape: &[usize], axis: i64, block_size: usize, scale_len: usize, what: &str) -> Result<(usize, usize), String> {
    let total = prod_checked(shape, what)?;
    if block_size == 0 {
        return Err(format!("{what}: the block size must be at least 1"));
    }
    let a = norm_axis(axis, shape.len(), what)?;
    let mut sshape = shape.to_vec();
    sshape[a] = shape[a].div_ceil(block_size);
    let sc: usize = sshape.iter().product();
    if sc != scale_len {
        return Err(format!("{what}: the scale must have the shape of the data with the axis cut in blocks ({sc} values expected)"));
    }
    Ok((total, a))
}

/// Block-quantized `int8` (opset 21 `block_size`): `y = (q - zero) * scale[block]`. `zero` has the shape of `scale`.
pub fn dequantize_linear_block_int8(q: &[i8], shape: &[usize], scale: &[f32], zero: Option<&[i8]>, axis: i64, block_size: usize) -> Result<Vec<f32>, String> {
    let what = "dequantize_linear_block_int8";
    let (total, a) = block_checks(shape, axis, block_size, scale.len(), what)?;
    if total != q.len() {
        return Err(format!("{what}: the data length does not match its shape"));
    }
    if zero.is_some_and(|z| z.len() != scale.len()) {
        return Err(format!("{what}: the zero point must have the shape of the scale"));
    }
    let bm = BlockMap::new(shape, a, block_size);
    Ok((0..total)
        .map(|i| {
            let si = bm.scale_index(i);
            let zp = if plant(8) { 0 } else { zero.map_or(0, |z| z[si] as i32) };
            ((q[i] as i32 - zp) as f32) * scale[si]
        })
        .collect())
}

/// Block-quantized 4-bit integers (`int4` when `signed`, else `uint4`), packed two per byte with the first element in the low nibble.
/// `packed` holds `ceil(n/2)` bytes; `zero` (packed the same way) has the shape of `scale`. The scale of the Kitten int4 graphs is
/// `float16`: convert it with [`f16_bits_to_f32`] first and round the result with [`round_f16`] to reproduce the graph.
pub fn dequantize_linear_block_int4(
    packed: &[u8],
    shape: &[usize],
    scale: &[f32],
    zero: Option<&[u8]>,
    axis: i64,
    block_size: usize,
    signed: bool,
) -> Result<Vec<f32>, String> {
    let what = "dequantize_linear_block_int4";
    let (total, a) = block_checks(shape, axis, block_size, scale.len(), what)?;
    if packed.len() != total.div_ceil(2) {
        return Err(format!("{what}: the packed data must hold ceil(elements / 2) bytes"));
    }
    if zero.is_some_and(|z| z.len() != scale.len().div_ceil(2)) {
        return Err(format!("{what}: the packed zero point must have the shape of the scale"));
    }
    let bm = BlockMap::new(shape, a, block_size);
    Ok((0..total)
        .map(|i| {
            let si = bm.scale_index(i);
            let zp = if plant(8) { 0 } else { zero.map_or(0, |z| nibble(z, si, signed)) };
            ((nibble(packed, i, signed) - zp) as f32) * scale[si]
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------------------------------- Pad

/// Index of the source element for a REFLECT pad (the edge is not repeated; a pad longer than the dimension keeps reflecting).
#[inline]
fn reflect_index(p: i64, d: usize) -> usize {
    if d == 1 {
        return 0;
    }
    if plant(10) {
        // the planted defect repeats the edge (symmetric padding)
        let q = if p < 0 { -p - 1 } else { p };
        return (q.min(d as i64 - 1)) as usize;
    }
    let period = 2 * (d as i64 - 1);
    let m = p.rem_euclid(period);
    (if m >= d as i64 { period - m } else { m }) as usize
}

/// ONNX `Pad` with `mode = reflect`. `pads` is `[begin_0, ..., begin_{r-1}, end_0, ..., end_{r-1}]` (a negative value crops).
/// Returns the padded data and its shape.
pub fn pad_reflect(x: &[f32], shape: &[usize], pads: &[i64]) -> Result<(Vec<f32>, Vec<usize>), String> {
    let rank = shape.len();
    if rank == 0 || pads.len() != 2 * rank {
        return Err("pad: pads must hold two values per dimension (all the begins, then all the ends)".into());
    }
    if shape.iter().any(|&d| d == 0) {
        return Err("pad: a reflect pad needs every dimension to be at least 1".into());
    }
    if prod_checked(shape, "pad input")? != x.len() {
        return Err("pad: the input length does not match its shape".into());
    }
    let mut oshape = Vec::with_capacity(rank);
    for a in 0..rank {
        let nd = shape[a] as i128 + pads[a] as i128 + pads[rank + a] as i128;
        if nd < 1 {
            return Err("pad: the padding removes a whole dimension".into());
        }
        oshape.push(usize::try_from(nd).map_err(|_| "pad: the output is too large".to_string())?);
    }
    let total = prod_checked(&oshape, "pad output")?;
    let maps: Vec<Vec<usize>> =
        (0..rank).map(|a| (0..oshape[a]).map(|o| reflect_index(o as i64 - pads[a], shape[a])).collect()).collect();
    let mut xstr = vec![1usize; rank];
    for a in (0..rank - 1).rev() {
        xstr[a] = xstr[a + 1] * shape[a + 1];
    }
    let last = oshape[rank - 1];
    let mut out = vec![0f32; total];
    for (i, row) in out.chunks_mut(last).enumerate() {
        let mut rem = i;
        let mut base = 0usize;
        for a in (0..rank - 1).rev() {
            let idx = rem % oshape[a];
            rem /= oshape[a];
            base += maps[a][idx] * xstr[a];
        }
        for (o, v) in row.iter_mut().enumerate() {
            *v = x[base + maps[rank - 1][o]];
        }
    }
    Ok((out, oshape))
}

// ------------------------------------------------------------------------------------------------------------------ float16

/// IEEE half precision to `f32` (exact).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let v = (m as f32) * (1.0 / 16_777_216.0);
        return if s != 0 { -v } else { v };
    }
    if e == 0x1F {
        return f32::from_bits(s | 0x7F80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

/// `f32` to IEEE half precision, round to nearest even (overflow gives infinity, tiny values give subnormals or zero).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | q as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    let round_up = if plant(18) { false } else { rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) };
    if round_up {
        h += 1;
    }
    sign | h as u16
}

/// `f32` rounded to the nearest `float16` and back: what a graph computed in half precision stores.
pub fn round_f16(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

#[cfg(test)]
#[path = "ops_nn_tests.rs"]
mod tests;
