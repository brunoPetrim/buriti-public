//! Tests of `ops_nn.rs` (fork T1b). Every function is compared with an INDEPENDENT naive `f64` reference written here from the
//! ONNX operator definition (different loop structure from the production code), with hand-computed small cases, with the real
//! shapes of the Kitten TTS 2 graphs (read from the .onnx files of the study) and with its refusals.
//!
//! Teeth: each planted defect `BURITI_PLANT_A40_ONNXNN=<n>` must make at least one of these tests fail
//! (`node tools/plants.js --only A40_ONNXNN`):
//!  1 LSTM gate order            lstm_hand, lstm_random        2 backward direction not reversed   lstm_backward_is_the_reversed_forward
//!  3 ConvTranspose output_padding   conv_transpose_hand       4 Conv group split                  conv_random
//!  5 Conv pad_end ignored       conv_hand                     6 Conv dilation ignored             conv_hand
//!  7 int4 nibble order          int4_hand                     8 zero point ignored                dequant_int8_hand, int4_hand
//!  9 block axis wrong           int4_hand                    10 reflect repeats the edge          pad_hand
//! 11 LayerNorm eps position     layer_norm_hand              12 resize floor -> round             resize_hand
//! 13 ConvTranspose pad_begin    conv_transpose_hand          14 LSTM Rb ignored                   lstm_random
//! 15 int4 signed as unsigned    int4_hand                    16 half_pixel offset ignored         resize_hand
//! 17 LSTM seq_lens ignored      lstm_seq_lens                18 float16 rounding is truncation    f16_hand

use super::*;

// ------------------------------------------------------------------------------------------------------------------ helpers

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// A float in [-1, 1).
    fn f(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

fn close(name: &str, got: &[f32], want: &[f64], tol: f64) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{name}: {} values, expected {}", got.len(), want.len()));
    }
    for i in 0..got.len() {
        let (g, w) = (got[i] as f64, want[i]);
        if !((g - w).abs() <= tol * (1.0 + w.abs())) {
            return Err(format!("{name}: element {i} is {g}, expected {w}"));
        }
    }
    Ok(())
}

fn exact(name: &str, got: &[f32], want: &[f32]) -> Result<(), String> {
    let w: Vec<f64> = want.iter().map(|&v| v as f64).collect();
    close(name, got, &w, 1e-6)
}

fn same_bits(name: &str, a: &[f32], b: &[f32]) -> Result<(), String> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
        return Err(format!("{name}: the results differ bit for bit"));
    }
    Ok(())
}

fn shape_is(name: &str, got: &[usize], want: &[usize]) -> Result<(), String> {
    if got != want {
        return Err(format!("{name}: shape {got:?}, expected {want:?}"));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------- references

/// Conv by the definition: every output element sums over its group's input channels and the kernel taps.
fn conv_ref(x: &[f32], xs: [usize; 3], w: &[f32], ws: [usize; 3], bias: Option<&[f32]>, stride: usize, pb: usize, pe: usize, dil: usize, group: usize) -> (Vec<f64>, [usize; 3]) {
    let [n, c, l] = xs;
    let [m, cg, k] = ws;
    let span = dil * (k - 1) + 1;
    let out_len = (l + pb + pe - span) / stride + 1;
    let mg = m / group;
    let mut out = vec![0f64; n * m * out_len];
    for ni in 0..n {
        for mi in 0..m {
            let g = mi / mg;
            for t in 0..out_len {
                let mut acc = bias.map_or(0.0, |b| b[mi] as f64);
                for ci in 0..cg {
                    let cin = g * cg + ci;
                    for kk in 0..k {
                        let pos = (t * stride + kk * dil) as i64 - pb as i64;
                        if pos >= 0 && (pos as usize) < l {
                            acc += w[(mi * cg + ci) * k + kk] as f64 * x[(ni * c + cin) * l + pos as usize] as f64;
                        }
                    }
                }
                out[(ni * m + mi) * out_len + t] = acc;
            }
        }
    }
    (out, [n, m, out_len])
}

/// ConvTranspose by the definition seen from the output: the input position that lands on `t` through tap `k` must be an integer.
fn conv_t_ref(x: &[f32], xs: [usize; 3], w: &[f32], ws: [usize; 3], bias: Option<&[f32]>, stride: usize, pb: usize, pe: usize, op: usize, dil: usize, group: usize) -> (Vec<f64>, [usize; 3]) {
    let [n, c, l] = xs;
    let [_, mg, k] = ws;
    let c_out = mg * group;
    let out_len = (l - 1) * stride + op + (k - 1) * dil + 1 - pb - pe;
    let cin_g = c / group;
    let mut out = vec![0f64; n * c_out * out_len];
    for ni in 0..n {
        for o in 0..c_out {
            let (g, ml) = (o / mg, o % mg);
            for t in 0..out_len {
                let mut acc = bias.map_or(0.0, |b| b[o] as f64);
                for cl in 0..cin_g {
                    let ci = g * cin_g + cl;
                    for kk in 0..k {
                        let num = t as i64 + pb as i64 - (kk * dil) as i64;
                        if num >= 0 && num % stride as i64 == 0 {
                            let li = (num / stride as i64) as usize;
                            if li < l {
                                acc += x[(ni * c + ci) * l + li] as f64 * w[(ci * mg + ml) * k + kk] as f64;
                            }
                        }
                    }
                }
                out[(ni * c_out + o) * out_len + t] = acc;
            }
        }
    }
    (out, [n, c_out, out_len])
}

fn sig(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

struct LstmArgs<'a> {
    x: &'a [f32],
    shape: [usize; 3],
    w: &'a [f32],
    r: &'a [f32],
    b: &'a [f32],
    h: usize,
    bidir: bool,
    lens: Option<&'a [i32]>,
    h0: Option<&'a [f32]>,
    c0: Option<&'a [f32]>,
}

/// LSTM by the ONNX definition (gate rows i, o, f, c), `f64`.
fn lstm_ref(a: &LstmArgs) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let [seq, batch, input] = a.shape;
    let h = a.h;
    let dirs = if a.bidir { 2 } else { 1 };
    let mut y = vec![0f64; seq * dirs * batch * h];
    let mut yh = vec![0f64; dirs * batch * h];
    let mut yc = vec![0f64; dirs * batch * h];
    for d in 0..dirs {
        for bi in 0..batch {
            let len = a.lens.map_or(seq, |l| l[bi] as usize);
            let so = (d * batch + bi) * h;
            let mut hs: Vec<f64> = (0..h).map(|j| a.h0.map_or(0.0, |s| s[so + j] as f64)).collect();
            let mut cs: Vec<f64> = (0..h).map(|j| a.c0.map_or(0.0, |s| s[so + j] as f64)).collect();
            let order: Vec<usize> = if d == 0 { (0..len).collect() } else { (0..len).rev().collect() };
            for t in order {
                let mut pre = vec![0f64; 4 * h];
                for g in 0..4 * h {
                    let mut s = a.b[d * 8 * h + g] as f64 + a.b[d * 8 * h + 4 * h + g] as f64;
                    for i in 0..input {
                        s += a.w[(d * 4 * h + g) * input + i] as f64 * a.x[(t * batch + bi) * input + i] as f64;
                    }
                    for j in 0..h {
                        s += a.r[(d * 4 * h + g) * h + j] as f64 * hs[j];
                    }
                    pre[g] = s;
                }
                let mut nh = vec![0f64; h];
                for j in 0..h {
                    let (i_, o_, f_, c_) = (sig(pre[j]), sig(pre[h + j]), sig(pre[2 * h + j]), pre[3 * h + j].tanh());
                    cs[j] = f_ * cs[j] + i_ * c_;
                    nh[j] = o_ * cs[j].tanh();
                }
                hs = nh;
                for j in 0..h {
                    y[((t * dirs + d) * batch + bi) * h + j] = hs[j];
                }
            }
            for j in 0..h {
                yh[so + j] = hs[j];
                yc[so + j] = cs[j];
            }
        }
    }
    (y, yh, yc)
}

fn layer_norm_ref(x: &[f32], shape: &[usize], axis: usize, scale: &[f32], bias: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let n: usize = shape[axis..].iter().product();
    let mut out = Vec::new();
    for row in x.chunks(n) {
        let mean: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let var: f64 = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        for (i, &v) in row.iter().enumerate() {
            out.push((v as f64 - mean) / (var + eps).sqrt() * scale[i] as f64 + bias.map_or(0.0, |b| b[i] as f64));
        }
    }
    out
}

/// Multi-index of a linear index (row-major).
fn unravel(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0; shape.len()];
    for a in (0..shape.len()).rev() {
        idx[a] = i % shape[a];
        i /= shape[a];
    }
    idx
}

fn ravel(idx: &[usize], shape: &[usize]) -> usize {
    let mut i = 0;
    for a in 0..shape.len() {
        i = i * shape[a] + idx[a];
    }
    i
}

/// Block dequantization by coordinates: the scale tensor has the data shape with the axis cut in blocks.
fn block_ref(q: &[i32], shape: &[usize], scale: &[f32], zero: Option<&[i32]>, axis: usize, block: usize) -> Vec<f64> {
    let mut sshape = shape.to_vec();
    sshape[axis] = shape[axis].div_ceil(block);
    (0..q.len())
        .map(|i| {
            let mut idx = unravel(i, shape);
            idx[axis] /= block;
            let si = ravel(&idx, &sshape);
            (q[i] - zero.map_or(0, |z| z[si])) as f64 * scale[si] as f64
        })
        .collect()
}

fn pad_ref(x: &[f32], shape: &[usize], pads: &[i64]) -> (Vec<f64>, Vec<usize>) {
    let r = shape.len();
    let oshape: Vec<usize> = (0..r).map(|a| (shape[a] as i64 + pads[a] + pads[r + a]) as usize).collect();
    let total: usize = oshape.iter().product();
    let out = (0..total)
        .map(|i| {
            let idx = unravel(i, &oshape);
            let src: Vec<usize> = (0..r)
                .map(|a| {
                    let mut p = idx[a] as i64 - pads[a];
                    let d = shape[a] as i64;
                    // reflect by repeated mirroring at the two edges
                    while p < 0 || p >= d {
                        if d == 1 {
                            p = 0;
                        } else if p < 0 {
                            p = -p;
                        } else {
                            p = 2 * (d - 1) - p;
                        }
                    }
                    p as usize
                })
                .collect();
            x[ravel(&src, shape)] as f64
        })
        .collect();
    (out, oshape)
}

fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool").install(f)
}

// ------------------------------------------------------------------------------------------------------------------- checks

fn chk_conv_hand() -> Result<(), String> {
    let x = [1f32, 2.0, 3.0, 4.0];
    let w = [1f32, 10.0];
    let (o, s) = conv1d(&x, [1, 1, 4], &w, [1, 1, 2], None, 1, 0, 0, 1, 1)?;
    exact("plain", &o, &[21.0, 32.0, 43.0])?;
    shape_is("plain", &s, &[1, 1, 3])?;
    let (o, s) = conv1d(&x, [1, 1, 4], &w, [1, 1, 2], None, 1, 1, 1, 1, 1)?;
    exact("padded", &o, &[10.0, 21.0, 32.0, 43.0, 4.0])?;
    shape_is("padded", &s, &[1, 1, 5])?;
    let (o, s) = conv1d(&x, [1, 1, 4], &w, [1, 1, 2], None, 1, 0, 0, 2, 1)?;
    exact("dilated", &o, &[31.0, 42.0])?;
    shape_is("dilated", &s, &[1, 1, 2])?;
    let (o, _) = conv1d(&x, [1, 1, 4], &w, [1, 1, 2], None, 2, 0, 0, 1, 1)?;
    exact("strided", &o, &[21.0, 43.0])?;
    let (o, _) = conv1d(&x, [1, 1, 4], &w, [1, 1, 2], Some(&[0.5]), 1, 0, 0, 1, 1)?;
    exact("bias", &o, &[21.5, 32.5, 43.5])?;
    // two input channels, two output channels with a 1x1 kernel: the identity
    let x2 = [1f32, 2.0, 3.0, 4.0];
    let (o, _) = conv1d(&x2, [1, 2, 2], &[1.0, 0.0, 0.0, 1.0], [2, 2, 1], None, 1, 0, 0, 1, 1)?;
    exact("identity", &o, &x2)?;
    // depthwise: each channel has its own weight
    let (o, _) = conv1d(&x2, [1, 2, 2], &[2.0, 3.0], [2, 1, 1], None, 1, 0, 0, 1, 2)?;
    exact("depthwise", &o, &[2.0, 4.0, 9.0, 12.0])?;
    Ok(())
}

fn conv_cases(rng: &mut Rng, cases: &[(usize, usize, usize, usize, usize, usize, usize, usize, usize, usize)], tol: f64) -> Result<(), String> {
    // (n, c, l, m, k, stride, pad_begin, pad_end, dilation, group)
    for (ci, &(n, c, l, m, k, stride, pb, pe, dil, group)) in cases.iter().enumerate() {
        let cg = c / group;
        let x = rng.vec(n * c * l, 1.0);
        let w = rng.vec(m * cg * k, 0.5);
        let b = rng.vec(m, 0.3);
        let bias = if ci % 2 == 0 { Some(&b[..]) } else { None };
        let (got, gs) = conv1d(&x, [n, c, l], &w, [m, cg, k], bias, stride, pb, pe, dil, group)?;
        let (want, ws) = conv_ref(&x, [n, c, l], &w, [m, cg, k], bias, stride, pb, pe, dil, group);
        shape_is(&format!("conv case {ci}"), &gs, &ws)?;
        close(&format!("conv case {ci} {:?}", (n, c, l, m, k, stride, pb, pe, dil, group)), &got, &want, tol)?;
    }
    Ok(())
}

fn chk_conv_random() -> Result<(), String> {
    let mut rng = Rng::new(11);
    let cases = [
        (1, 3, 17, 5, 3, 1, 1, 1, 1, 1),
        (2, 4, 23, 6, 3, 2, 0, 1, 1, 2),
        (1, 8, 40, 8, 5, 1, 4, 4, 2, 4),
        (1, 6, 31, 6, 3, 1, 1, 1, 1, 6),
        (1, 5, 64, 9, 11, 1, 15, 15, 3, 1),
        (3, 2, 9, 7, 1, 1, 0, 0, 1, 1),
        (1, 3, 1300, 6, 3, 1, 1, 1, 1, 1), // longer than one tile: edges of the tiles
        (1, 4, 1100, 5, 7, 1, 3, 3, 1, 1),
        (1, 1, 500, 22, 20, 5, 0, 0, 1, 1),
        (2, 6, 33, 12, 3, 1, 1, 1, 1, 3),
    ];
    conv_cases(&mut rng, &cases, 2e-4)
}

/// The Conv nodes of the Kitten 2 Nano/Pico/Mini graphs with their real weight shapes and attributes (short signals).
fn chk_conv_real_shapes() -> Result<(), String> {
    let mut rng = Rng::new(12);
    let cases = [
        (1, 48, 40, 48, 11, 1, 5, 5, 1, 1),
        (1, 22, 70, 96, 12, 6, 3, 3, 1, 1),
        (1, 1, 100, 22, 20, 5, 0, 0, 1, 1),
        (1, 48, 50, 48, 11, 1, 15, 15, 3, 1),
        (1, 96, 40, 96, 7, 1, 15, 15, 5, 1),
        (1, 96, 40, 96, 3, 1, 5, 5, 5, 1),
        (1, 48, 50, 48, 11, 1, 25, 25, 5, 1),
        (1, 1, 40, 1, 3, 2, 1, 1, 1, 1),
        (1, 128, 20, 1, 1, 1, 0, 0, 1, 1),
        (1, 256, 12, 256, 5, 1, 2, 2, 1, 1),
        (1, 258, 12, 192, 3, 1, 1, 1, 1, 1),
        (1, 96, 33, 22, 7, 1, 3, 3, 1, 1),
    ];
    conv_cases(&mut rng, &cases, 5e-4)
}

fn chk_conv_transpose_hand() -> Result<(), String> {
    let x = [1f32, 2.0];
    let w = [1f32, 10.0, 100.0];
    let (o, s) = conv_transpose1d(&x, [1, 1, 2], &w, [1, 1, 3], None, 2, 0, 0, 0, 1, 1)?;
    exact("stride 2", &o, &[1.0, 10.0, 102.0, 20.0, 200.0])?;
    shape_is("stride 2", &s, &[1, 1, 5])?;
    let (o, s) = conv_transpose1d(&x, [1, 1, 2], &w, [1, 1, 3], None, 2, 1, 1, 0, 1, 1)?;
    exact("padded", &o, &[10.0, 102.0, 20.0])?;
    shape_is("padded", &s, &[1, 1, 3])?;
    let (o, s) = conv_transpose1d(&x, [1, 1, 2], &w, [1, 1, 3], None, 2, 1, 1, 1, 1, 1)?;
    exact("output_padding", &o, &[10.0, 102.0, 20.0, 200.0])?;
    shape_is("output_padding", &s, &[1, 1, 4])?;
    let (o, _) = conv_transpose1d(&x, [1, 1, 2], &w, [1, 1, 3], Some(&[1.0]), 2, 0, 0, 0, 1, 1)?;
    exact("bias", &o, &[2.0, 11.0, 103.0, 21.0, 201.0])?;
    let (o, s) = conv_transpose1d(&x, [1, 1, 2], &w, [1, 1, 3], None, 1, 0, 0, 0, 2, 1)?;
    exact("dilated", &o, &[1.0, 2.0, 10.0, 20.0, 100.0, 200.0])?;
    shape_is("dilated", &s, &[1, 1, 6])?;
    // depthwise (group 2), kernel 2
    let x2 = [1f32, 2.0, 3.0, 4.0];
    let w2 = [1f32, 10.0, 100.0, 1000.0];
    let (o, s) = conv_transpose1d(&x2, [1, 2, 2], &w2, [2, 1, 2], None, 1, 0, 0, 0, 1, 2)?;
    exact("depthwise", &o, &[1.0, 12.0, 20.0, 300.0, 3400.0, 4000.0])?;
    shape_is("depthwise", &s, &[1, 2, 3])?;
    Ok(())
}

fn chk_conv_transpose_random() -> Result<(), String> {
    let mut rng = Rng::new(13);
    // (n, c_in, l, m_per_group, k, stride, pad_begin, pad_end, output_padding, dilation, group): the real nodes first
    let cases = [
        (1, 96, 20, 48, 12, 6, 3, 3, 0, 1, 1),
        (1, 192, 12, 96, 20, 10, 5, 5, 0, 1, 1),
        (1, 1, 50, 1, 20, 5, 0, 0, 0, 1, 1),
        (1, 22, 30, 1, 20, 5, 0, 0, 0, 1, 1),
        (1, 256, 20, 1, 3, 2, 1, 1, 1, 1, 256),
        (1, 258, 17, 1, 3, 2, 1, 1, 1, 1, 258),
        (1, 6, 9, 2, 5, 3, 1, 2, 2, 2, 3),
        (2, 4, 11, 3, 4, 2, 0, 1, 1, 1, 2),
        (1, 3, 8, 2, 3, 1, 1, 1, 0, 3, 1),
    ];
    for (ci, &(n, c, l, mg, k, stride, pb, pe, op, dil, group)) in cases.iter().enumerate() {
        let x = rng.vec(n * c * l, 1.0);
        let w = rng.vec(c * mg * k, 0.5);
        let b = rng.vec(mg * group, 0.3);
        let bias = if ci % 2 == 1 { Some(&b[..]) } else { None };
        let (got, gs) = conv_transpose1d(&x, [n, c, l], &w, [c, mg, k], bias, stride, pb, pe, op, dil, group)?;
        let (want, ws) = conv_t_ref(&x, [n, c, l], &w, [c, mg, k], bias, stride, pb, pe, op, dil, group);
        shape_is(&format!("convT case {ci}"), &gs, &ws)?;
        close(&format!("convT case {ci}"), &got, &want, 3e-4)?;
    }
    Ok(())
}

fn chk_lstm_hand() -> Result<(), String> {
    // hidden 1, input 1, two directions with the same weights. Rows of W: i, o, f, c. i, o and c are saturated on by their
    // biases, the forget gate follows the input: x = -1 closes it, x = +1 opens it.
    let w = [0f32, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0, 0.0];
    let r = [0f32; 8];
    let b = [30f32, 30.0, 0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 30.0, 30.0, 0.0, 30.0, 0.0, 0.0, 0.0, 0.0];
    let x = [-1f32, 1.0];
    let o = lstm(&x, [2, 1, 1], &w, &r, Some(&b[..]), 1, true, None)?;
    let (t1, t2) = (1f64.tanh(), 2f64.tanh());
    close("y", &o.y, &[t1, t1, t2, t1], 1e-5)?;
    close("y_h", &o.y_h, &[t2, t1], 1e-5)?;
    close("y_c", &o.y_c, &[2.0, 1.0], 1e-5)?;
    // an initial cell state: the input gate is off, the forget gate on, the output gate on: c stays and h = tanh(c)
    let w1 = [0f32; 4];
    let r1 = [0f32; 4];
    let b1 = [-30f32, 30.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let o = lstm_with_state(&[0.0], [1, 1, 1], &w1, &r1, Some(&b1[..]), 1, false, None, None, Some(&[0.5][..]))?;
    close("initial c: h", &o.y_h, &[0.5f64.tanh()], 1e-5)?;
    close("initial c: c", &o.y_c, &[0.5], 1e-5)?;
    Ok(())
}

fn lstm_case(rng: &mut Rng, seq: usize, batch: usize, input: usize, h: usize, bidir: bool, lens: Option<&[i32]>, state: bool) -> Result<(), String> {
    let dirs = if bidir { 2 } else { 1 };
    let x = rng.vec(seq * batch * input, 1.0);
    let w = rng.vec(dirs * 4 * h * input, 0.2);
    let r = rng.vec(dirs * 4 * h * h, 0.2);
    let b = rng.vec(dirs * 8 * h, 0.3);
    let h0 = rng.vec(dirs * batch * h, 0.5);
    let c0 = rng.vec(dirs * batch * h, 0.5);
    let (i0, i1) = if state { (Some(&h0[..]), Some(&c0[..])) } else { (None, None) };
    let got = lstm_with_state(&x, [seq, batch, input], &w, &r, Some(&b[..]), h, bidir, lens, i0, i1)?;
    let (y, yh, yc) = lstm_ref(&LstmArgs { x: &x, shape: [seq, batch, input], w: &w, r: &r, b: &b, h, bidir, lens, h0: i0, c0: i1 });
    let name = format!("lstm seq {seq} batch {batch} input {input} hidden {h} bidir {bidir}");
    close(&format!("{name} y"), &got.y, &y, 2e-4)?;
    close(&format!("{name} y_h"), &got.y_h, &yh, 2e-4)?;
    close(&format!("{name} y_c"), &got.y_c, &yc, 2e-4)
}

/// The LSTM nodes of the real graphs: Nano (hidden 128, input 256 and 384), Pico (96, 192 and 320), Mini (256, 640).
fn chk_lstm_random() -> Result<(), String> {
    let mut rng = Rng::new(14);
    lstm_case(&mut rng, 7, 1, 256, 128, true, None, true)?;
    lstm_case(&mut rng, 6, 1, 384, 128, true, None, true)?;
    lstm_case(&mut rng, 5, 1, 192, 96, true, None, true)?;
    lstm_case(&mut rng, 5, 1, 320, 96, true, None, false)?;
    lstm_case(&mut rng, 4, 1, 640, 256, true, None, true)?;
    lstm_case(&mut rng, 5, 2, 11, 7, true, None, true)?; // odd sizes, batch 2
    lstm_case(&mut rng, 6, 3, 9, 5, false, None, false)?; // one direction
    Ok(())
}

fn chk_lstm_seq_lens() -> Result<(), String> {
    let mut rng = Rng::new(15);
    lstm_case(&mut rng, 5, 2, 8, 6, true, Some(&[5, 2]), true)?;
    lstm_case(&mut rng, 4, 3, 5, 4, true, Some(&[0, 4, 1]), false)?;
    // the rows after the end are exactly zero and y_h is the state after the last valid step
    let (seq, batch, input, h) = (5usize, 2usize, 4usize, 3usize);
    let x = rng.vec(seq * batch * input, 1.0);
    let w = rng.vec(2 * 4 * h * input, 0.3);
    let r = rng.vec(2 * 4 * h * h, 0.3);
    let o = lstm(&x, [seq, batch, input], &w, &r, None, h, true, Some(&[5, 2]))?;
    for t in 2..5 {
        for d in 0..2 {
            let at = ((t * 2 + d) * batch + 1) * h;
            if o.y[at..at + h].iter().any(|&v| v != 0.0) {
                return Err(format!("the row after the end (t={t}, direction {d}) is not zero"));
            }
        }
    }
    // forward y_h of the short sequence = its output at t = 1, backward y_h = its output at t = 0
    let fwd = ((1 * 2) * batch + 1) * h;
    let bwd = ((0 * 2 + 1) * batch + 1) * h;
    same_bits("forward y_h", &o.y_h[(0 * batch + 1) * h..(0 * batch + 2) * h], &o.y[fwd..fwd + h])?;
    same_bits("backward y_h", &o.y_h[(1 * batch + 1) * h..(1 * batch + 2) * h], &o.y[bwd..bwd + h])
}

fn chk_lstm_backward_is_the_reversed_forward() -> Result<(), String> {
    let mut rng = Rng::new(16);
    let (seq, input, h) = (6usize, 5usize, 4usize);
    let x = rng.vec(seq * input, 1.0);
    let w0 = rng.vec(4 * h * input, 0.4);
    let r0 = rng.vec(4 * h * h, 0.4);
    let b0 = rng.vec(8 * h, 0.4);
    let (w2, r2, b2) = ([w0.clone(), w0.clone()].concat(), [r0.clone(), r0.clone()].concat(), [b0.clone(), b0.clone()].concat());
    let both = lstm(&x, [seq, 1, input], &w2, &r2, Some(&b2[..]), h, true, None)?;
    let mut xr = Vec::new();
    for t in (0..seq).rev() {
        xr.extend_from_slice(&x[t * input..(t + 1) * input]);
    }
    let fwd = lstm(&xr, [seq, 1, input], &w0, &r0, Some(&b0[..]), h, false, None)?;
    for t in 0..seq {
        let back = &both.y[(t * 2 + 1) * h..(t * 2 + 2) * h];
        let want = &fwd.y[(seq - 1 - t) * h..(seq - t) * h];
        same_bits(&format!("backward output at t={t}"), back, want)?;
    }
    // and the forward half equals the plain one-direction run on the original order
    let plain = lstm(&x, [seq, 1, input], &w0, &r0, Some(&b0[..]), h, false, None)?;
    for t in 0..seq {
        same_bits(&format!("forward output at t={t}"), &both.y[(t * 2) * h..(t * 2 + 1) * h], &plain.y[t * h..(t + 1) * h])?;
    }
    same_bits("backward y_h", &both.y_h[h..2 * h], &fwd.y_h)
}

fn chk_resize_hand() -> Result<(), String> {
    let x = [1f32, 2.0, 3.0];
    let o = resize_nearest(&x, &[3], &[6], "asymmetric", "floor")?;
    exact("x2", &o, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0])?;
    // not an integer factor: o / (2/3) = 0 and 1.5; floor keeps 1, a round would give 2
    let o = resize_nearest(&x, &[3], &[2], "asymmetric", "floor")?;
    exact("3 -> 2", &o, &[1.0, 2.0])?;
    let o = resize_nearest(&[1.0, 2.0, 3.0, 4.0], &[4], &[2], "asymmetric", "floor")?;
    exact("4 -> 2", &o, &[1.0, 3.0])?;
    // half_pixel on 4 -> 2: coordinates 0.5 and 2.5 (ties)
    let x4 = [10f32, 20.0, 30.0, 40.0];
    exact("tie floor", &resize_nearest(&x4, &[4], &[2], "half_pixel", "round_prefer_floor")?, &[10.0, 30.0])?;
    exact("tie ceil", &resize_nearest(&x4, &[4], &[2], "half_pixel", "round_prefer_ceil")?, &[20.0, 40.0])?;
    exact("tie floor mode", &resize_nearest(&x4, &[4], &[2], "half_pixel", "floor")?, &[10.0, 30.0])?;
    // half_pixel 3 -> 6: coordinates -0.25, 0.25, 0.75, 1.25, 1.75, 2.25 rounded
    exact("half pixel", &resize_nearest(&x, &[3], &[6], "half_pixel", "round_prefer_floor")?, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0])?;
    // half_pixel with floor on 3 -> 6 differs from asymmetric: -0.25 -> -1 -> clamp 0, 0.25 -> 0, 0.75 -> 0, 1.25 -> 1, 1.75 -> 1, 2.25 -> 2
    exact("half pixel floor", &resize_nearest(&x, &[3], &[6], "half_pixel", "floor")?, &[1.0, 1.0, 1.0, 2.0, 2.0, 3.0])?;
    exact("align corners", &resize_nearest(&x, &[3], &[5], "align_corners", "round_prefer_floor")?, &[1.0, 1.0, 2.0, 2.0, 3.0])?;
    // N-dimensional: [2, 2, 3] -> [2, 2, 6] on the last axis only
    let mut rng = Rng::new(17);
    let big = rng.vec(2 * 2 * 3, 1.0);
    let o = resize_nearest(&big, &[2, 2, 3], &[2, 2, 6], "asymmetric", "floor")?;
    for row in 0..4 {
        for c in 0..6 {
            if o[row * 6 + c] != big[row * 3 + c / 2] {
                return Err(format!("resize 3-D: row {row}, column {c} is wrong"));
            }
        }
    }
    // two axes: [2,3] -> [4,6]
    let m = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let o = resize_nearest(&m, &[2, 3], &[4, 6], "asymmetric", "floor")?;
    for r in 0..4 {
        for c in 0..6 {
            if o[r * 6 + c] != m[(r / 2) * 3 + c / 2] {
                return Err(format!("resize 2-D: element ({r},{c}) is wrong"));
            }
        }
    }
    Ok(())
}

fn chk_layer_norm_hand() -> Result<(), String> {
    let x = [1f32, 2.0, 3.0, 4.0];
    let o = layer_norm_checked(&x, &[1, 4], -1, &[1.0; 4], None, 0.0)?;
    let s = 1.25f64.sqrt();
    close("plain", &o, &[-1.5 / s, -0.5 / s, 0.5 / s, 1.5 / s], 1e-6)?;
    let o = layer_norm_checked(&x, &[1, 4], 1, &[2.0; 4], Some(&[1.0; 4]), 0.0)?;
    close("scale and bias", &o, &[-3.0 / s + 1.0, -1.0 / s + 1.0, 1.0 / s + 1.0, 3.0 / s + 1.0], 1e-6)?;
    // epsilon inside the square root: mean 1, variance 1, eps 1 -> (x - 1) / sqrt(2)
    let o = layer_norm_checked(&[0.0, 2.0], &[1, 2], -1, &[1.0; 2], None, 1.0)?;
    close("epsilon", &o, &[-1.0 / 2f64.sqrt(), 1.0 / 2f64.sqrt()], 1e-6)?;
    // random shapes, axis 1 of a 3-D tensor (six normalized elements per row) and the parallel branch
    let mut rng = Rng::new(18);
    for (shape, axis) in [(vec![2usize, 3, 2], 1usize), (vec![4, 8], 1), (vec![200, 128], 1), (vec![3, 5, 7], 2), (vec![6, 4], 0)] {
        let n: usize = shape[axis..].iter().product();
        let x = rng.vec(shape.iter().product(), 3.0);
        let sc = rng.vec(n, 1.0);
        let bi = rng.vec(n, 1.0);
        let got = layer_norm(&x, &shape, axis as i64, &sc, Some(&bi[..]), 1e-5);
        let want = layer_norm_ref(&x, &shape, axis, &sc, Some(&bi[..]), 1e-5);
        close(&format!("layer_norm {shape:?} axis {axis}"), &got, &want, 1e-5)?;
        let neg = layer_norm(&x, &shape, axis as i64 - shape.len() as i64, &sc, Some(&bi[..]), 1e-5);
        same_bits("negative axis", &got, &neg)?;
    }
    Ok(())
}

fn chk_dequant_int8_hand() -> Result<(), String> {
    let q = [1i8, 2, 3, 4, 5, 6];
    let o = dequantize_linear_int8_checked(&q, &[2, 3], &[10.0, 100.0], Some(&[1, 2]), Some(0))?;
    exact("axis 0 with zero point", &o, &[0.0, 10.0, 20.0, 200.0, 300.0, 400.0])?;
    let o = dequantize_linear_int8_checked(&q, &[2, 3], &[1.0, 2.0, 3.0], Some(&[0, 1, 2]), Some(1))?;
    exact("axis 1 with zero point", &o, &[1.0, 2.0, 3.0, 4.0, 8.0, 12.0])?;
    exact("negative axis", &dequantize_linear_int8(&q, &[2, 3], &[1.0, 2.0, 3.0], Some(&[0, 1, 2]), Some(-1)), &[1.0, 2.0, 3.0, 4.0, 8.0, 12.0])?;
    exact("per tensor", &dequantize_linear_int8(&q, &[6], &[0.5], None, None), &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0])?;
    exact("per tensor with zero", &dequantize_linear_int8(&[10, -10], &[2], &[2.0], Some(&[4]), None), &[12.0, -28.0])?;
    exact("u8", &dequantize_linear_u8(&[0, 255], &[2], &[0.5], Some(&[128]), None), &[-64.0, 63.5])?;
    // a 3-D tensor with the axis in the middle against the coordinate reference
    let mut rng = Rng::new(19);
    let q: Vec<i8> = (0..4 * 3 * 5).map(|_| (rng.next_u64() % 256) as u8 as i8).collect();
    let sc = rng.vec(3, 1.0);
    let zp: Vec<i8> = (0..3).map(|_| (rng.next_u64() % 40) as i8 - 20).collect();
    let got = dequantize_linear_int8_checked(&q, &[4, 3, 5], &sc, Some(&zp[..]), Some(1))?;
    let want: Vec<f64> = (0..q.len()).map(|i| (q[i] as i32 - zp[unravel(i, &[4, 3, 5])[1]] as i32) as f64 * sc[unravel(i, &[4, 3, 5])[1]] as f64).collect();
    close("3-D axis 1", &got, &want, 1e-6)
}

/// Pack 4-bit values the way ONNX defines (the first element in the LOW nibble), written independently of the production code.
fn pack4(v: &[i32]) -> Vec<u8> {
    let mut out = vec![0u8; v.len().div_ceil(2)];
    for (i, &e) in v.iter().enumerate() {
        let nib = (e & 0xF) as u8;
        if i % 2 == 0 {
            out[i / 2] |= nib;
        } else {
            out[i / 2] |= nib << 4;
        }
    }
    out
}

fn chk_int4_hand() -> Result<(), String> {
    // unsigned: the bytes 0x21 0x43 hold 1, 2, 3, 4 (low nibble first)
    let o = dequantize_linear_block_int4(&[0x21, 0x43], &[4], &[1.0], None, 0, 4, false)?;
    exact("unsigned order", &o, &[1.0, 2.0, 3.0, 4.0])?;
    // signed: 0xF8 0x07 hold -8, -1, 7, 0; two blocks of two
    let o = dequantize_linear_block_int4(&[0xF8, 0x07], &[4], &[0.5, 2.0], None, 0, 2, true)?;
    exact("signed", &o, &[-4.0, -0.5, 14.0, 0.0])?;
    // signed zero points 1 and -2 (0xE1)
    let o = dequantize_linear_block_int4(&[0xF8, 0x07], &[4], &[0.5, 2.0], Some(&[0xE1]), 0, 2, true)?;
    exact("signed zero point", &o, &[-4.5, -1.0, 18.0, 4.0])?;
    // unsigned zero points 1 and 3 (0x31)
    let o = dequantize_linear_block_int4(&[0x21, 0x43], &[4], &[0.5, 2.0], Some(&[0x31]), 0, 2, false)?;
    exact("unsigned zero point", &o, &[0.0, 0.5, 0.0, 2.0])?;
    // a partial last block on axis 0 of a [3, 2] tensor: rows 0-1 share the scale row 0, row 2 uses the scale row 1
    let o = dequantize_linear_block_int4(&[0x21, 0x43, 0x65], &[3, 2], &[1.0, 10.0, 100.0, 1000.0], None, 0, 2, true)?;
    exact("partial block", &o, &[1.0, 20.0, 3.0, 40.0, 500.0, 6000.0])?;
    // axis 1 of a [2, 4] tensor in blocks of two
    let o = dequantize_linear_block_int4(&[0x21, 0x43, 0xEF, 0xCD], &[2, 4], &[1.0, 2.0, 3.0, 4.0], None, 1, 2, true)?;
    exact("axis 1", &o, &[1.0, 2.0, 6.0, 8.0, -3.0, -6.0, -12.0, -16.0])?;
    let o = dequantize_linear_block_int4(&[0x21, 0x43, 0xEF, 0xCD], &[2, 4], &[1.0, 2.0, 3.0, 4.0], None, -1, 2, true)?;
    exact("negative axis", &o, &[1.0, 2.0, 6.0, 8.0, -3.0, -6.0, -12.0, -16.0])?;
    // int8 in blocks
    let o = dequantize_linear_block_int8(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 4], &[1.0, 10.0, 100.0, 1000.0], None, 1, 2)?;
    exact("block int8", &o, &[1.0, 2.0, 30.0, 40.0, 500.0, 600.0, 7000.0, 8000.0])?;
    // random 3-D tensors against the coordinate reference, with and without zero points, odd element counts
    let mut rng = Rng::new(20);
    for (shape, axis, block) in [(vec![6usize, 5, 4], 1usize, 2usize), (vec![9, 3, 4], 0, 4), (vec![3, 7], 1, 3), (vec![5, 5, 5], 2, 5)] {
        let n: usize = shape.iter().product();
        let qv: Vec<i32> = (0..n).map(|_| (rng.next_u64() % 16) as i32 - 8).collect();
        let mut sshape = shape.clone();
        sshape[axis] = shape[axis].div_ceil(block);
        let sn: usize = sshape.iter().product();
        let sc = rng.vec(sn, 2.0);
        let zv: Vec<i32> = (0..sn).map(|_| (rng.next_u64() % 16) as i32 - 8).collect();
        let got = dequantize_linear_block_int4(&pack4(&qv), &shape, &sc, Some(&pack4(&zv)[..]), axis as i64, block, true)?;
        close(&format!("random int4 {shape:?}"), &got, &block_ref(&qv, &shape, &sc, Some(&zv[..]), axis, block), 1e-6)?;
        let got = dequantize_linear_block_int4(&pack4(&qv), &shape, &sc, None, axis as i64, block, true)?;
        close(&format!("random int4 without zero {shape:?}"), &got, &block_ref(&qv, &shape, &sc, None, axis, block), 1e-6)?;
        let qu: Vec<i32> = qv.iter().map(|&v| v + 8).collect();
        let got = dequantize_linear_block_int4(&pack4(&qu), &shape, &sc, None, axis as i64, block, false)?;
        close(&format!("random uint4 {shape:?}"), &got, &block_ref(&qu, &shape, &sc, None, axis, block), 1e-6)?;
    }
    Ok(())
}

fn chk_pad_hand() -> Result<(), String> {
    let (o, s) = pad_reflect(&[1.0, 2.0, 3.0], &[3], &[2, 2])?;
    exact("by two", &o, &[3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0])?;
    shape_is("by two", &s, &[7])?;
    let (o, _) = pad_reflect(&[1.0, 2.0, 3.0], &[3], &[1, 0])?;
    exact("begin only", &o, &[2.0, 1.0, 2.0, 3.0])?;
    let m = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (o, s) = pad_reflect(&m, &[2, 3], &[1, 1, 1, 1])?;
    shape_is("2-D", &s, &[4, 5])?;
    exact("2-D", &o, &[5.0, 4.0, 5.0, 6.0, 5.0, 2.0, 1.0, 2.0, 3.0, 2.0, 5.0, 4.0, 5.0, 6.0, 5.0, 2.0, 1.0, 2.0, 3.0, 2.0])?;
    // a pad longer than the dimension keeps mirroring; a negative pad crops
    let (o, _) = pad_reflect(&[1.0, 2.0], &[2], &[3, 2])?;
    exact("long pad", &o, &[2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])?;
    let (o, s) = pad_reflect(&[1.0, 2.0, 3.0, 4.0], &[4], &[-1, -1])?;
    exact("crop", &o, &[2.0, 3.0])?;
    shape_is("crop", &s, &[2])?;
    let mut rng = Rng::new(21);
    for (shape, pads) in [(vec![2usize, 5, 4], vec![0i64, 2, 1, 0, 3, 2]), (vec![1, 6], vec![0, 1, 0, 2]), (vec![4, 3], vec![2, 1, 0, 2])] {
        let x = rng.vec(shape.iter().product(), 1.0);
        let (got, gs) = pad_reflect(&x, &shape, &pads)?;
        let (want, ws) = pad_ref(&x, &shape, &pads);
        shape_is("random pad", &gs, &ws)?;
        close(&format!("random pad {shape:?}"), &got, &want, 0.0)?;
    }
    Ok(())
}

fn chk_f16_hand() -> Result<(), String> {
    for (v, bits) in [(1.0f32, 0x3C00u16), (-2.0, 0xC000), (65504.0, 0x7BFF), (65520.0, 0x7C00), (6.103_515_6e-5, 0x0400), (5.960_464_5e-8, 0x0001), (1e-8, 0x0000), (0.0, 0), (f32::INFINITY, 0x7C00)] {
        let got = f32_to_f16_bits(v);
        if got != bits {
            return Err(format!("f32_to_f16_bits({v}) = {got:#06x}, expected {bits:#06x}"));
        }
    }
    // ties to even and the first value above the tie
    let one_ulp = 1.0f32 / 1024.0;
    let cases = [(1.0 + one_ulp / 2.0, 0x3C00u16), (1.0 + one_ulp / 2.0 + 1e-6, 0x3C01), (1.0 + 1.5 * one_ulp, 0x3C02), (-(1.0 + one_ulp / 2.0 + 1e-6), 0xBC01)];
    for (v, bits) in cases {
        let got = f32_to_f16_bits(v);
        if got != bits {
            return Err(format!("f32_to_f16_bits({v}) = {got:#06x}, expected {bits:#06x}"));
        }
    }
    for (bits, v) in [(0x3C00u16, 1.0f32), (0xC000, -2.0), (0x7BFF, 65504.0), (0x0001, 5.960_464_5e-8), (0x3555, 0.333_251_95), (0x0400, 6.103_515_6e-5)] {
        let got = f16_bits_to_f32(bits);
        if (got - v).abs() > v.abs() * 1e-6 {
            return Err(format!("f16_bits_to_f32({bits:#06x}) = {got}, expected {v}"));
        }
    }
    if !f16_bits_to_f32(0x7E00).is_nan() || !f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan() {
        return Err("a half NaN must stay a NaN".into());
    }
    // every half value (but NaN) survives the round trip
    for h in 0..=0xFFFFu32 {
        let h = h as u16;
        let v = f16_bits_to_f32(h);
        if v.is_nan() {
            continue;
        }
        if f32_to_f16_bits(v) != h {
            return Err(format!("the half {h:#06x} does not survive the round trip"));
        }
    }
    if round_f16(1.000_976_6 + 1e-6) != 1.000_976_6 {
        return Err("round_f16 does not round to the nearest half".into());
    }
    Ok(())
}

fn chk_refusals() -> Result<(), String> {
    let x = vec![0f32; 12];
    let w = vec![0f32; 6];
    let is_err = |name: &str, r: Result<(), String>| -> Result<(), String> {
        if r.is_ok() {
            Err(format!("{name} must be refused"))
        } else {
            Ok(())
        }
    };
    is_err("stride 0", conv1d(&x, [1, 3, 4], &w, [2, 3, 1], None, 0, 0, 0, 1, 1).map(|_| ()))?;
    is_err("group not dividing", conv1d(&x, [1, 3, 4], &w, [2, 3, 1], None, 1, 0, 0, 1, 2).map(|_| ()))?;
    is_err("weight channels wrong", conv1d(&x, [1, 3, 4], &w, [2, 1, 3], None, 1, 0, 0, 1, 1).map(|_| ()))?;
    is_err("kernel larger than the padded input", conv1d(&x, [1, 3, 4], &vec![0.0; 3 * 5], [1, 3, 5], None, 1, 0, 0, 1, 1).map(|_| ()))?;
    is_err("dilated kernel larger", conv1d(&x, [1, 3, 4], &vec![0.0; 3 * 3], [1, 3, 3], None, 1, 0, 0, 2, 1).map(|_| ()))?;
    is_err("bias length", conv1d(&x, [1, 3, 4], &w, [2, 3, 1], Some(&[0.0]), 1, 0, 0, 1, 1).map(|_| ()))?;
    is_err("input length", conv1d(&x[..5], [1, 3, 4], &w, [2, 3, 1], None, 1, 0, 0, 1, 1).map(|_| ()))?;
    is_err("shape overflow", conv1d(&[], [usize::MAX, 2, 2], &[], [1, 2, 1], None, 1, 0, 0, 1, 1).map(|_| ()))?;
    is_err("more than 1 GiB", conv1d(&[], [1 << 20, 1 << 10, 1], &[], [1, 1 << 10, 1], None, 1, 0, 0, 1, 1).map(|_| ()))?;
    is_err("kernel size overflow", conv1d(&x, [1, 3, 4], &[], [0, 3, usize::MAX], None, 1, 0, 0, usize::MAX, 1).map(|_| ()))?;
    is_err("convT weight rows", conv_transpose1d(&x, [1, 3, 4], &vec![0.0; 2 * 2], [2, 2, 1], None, 1, 0, 0, 0, 1, 1).map(|_| ()))?;
    is_err("convT padding removes the output", conv_transpose1d(&[1.0, 2.0], [1, 1, 2], &[1.0, 1.0, 1.0], [1, 1, 3], None, 1, 3, 3, 0, 1, 1).map(|_| ()))?;
    is_err("convT group", conv_transpose1d(&x, [1, 3, 4], &vec![0.0; 3 * 2], [3, 1, 2], None, 1, 0, 0, 0, 1, 2).map(|_| ()))?;
    is_err("convT stride 0", conv_transpose1d(&x, [1, 3, 4], &vec![0.0; 3 * 2], [3, 1, 2], None, 0, 0, 0, 0, 1, 1).map(|_| ()))?;
    let (lx, lw, lr) = (vec![0f32; 2 * 1 * 3], vec![0f32; 4 * 2 * 3], vec![0f32; 4 * 2 * 2]);
    is_err("lstm sequence length above seq", lstm(&lx, [2, 1, 3], &lw, &lr, None, 2, false, Some(&[3])).map(|_| ()))?;
    is_err("lstm negative length", lstm(&lx, [2, 1, 3], &lw, &lr, None, 2, false, Some(&[-1])).map(|_| ()))?;
    is_err("lstm W size", lstm(&lx, [2, 1, 3], &lw[..5], &lr, None, 2, false, None).map(|_| ()))?;
    is_err("lstm bidirectional with one direction of weights", lstm(&lx, [2, 1, 3], &lw, &lr, None, 2, true, None).map(|_| ()))?;
    is_err("lstm hidden 0", lstm(&lx, [2, 1, 3], &lw, &lr, None, 0, false, None).map(|_| ()))?;
    is_err("lstm B size", lstm(&lx, [2, 1, 3], &lw, &lr, Some(&[0.0; 3]), 2, false, None).map(|_| ()))?;
    is_err("lstm initial state size", lstm_with_state(&lx, [2, 1, 3], &lw, &lr, None, 2, false, None, Some(&[0.0]), None).map(|_| ()))?;
    is_err("resize mode", resize_nearest(&[1.0, 2.0], &[2], &[4], "tf_crop_and_resize", "floor").map(|_| ()))?;
    is_err("resize nearest mode", resize_nearest(&[1.0, 2.0], &[2], &[4], "asymmetric", "nearest").map(|_| ()))?;
    is_err("resize rank", resize_nearest(&[1.0, 2.0], &[2], &[1, 4], "asymmetric", "floor").map(|_| ()))?;
    is_err("resize zero", resize_nearest(&[1.0, 2.0], &[2], &[0], "asymmetric", "floor").map(|_| ()))?;
    is_err("layer_norm axis", layer_norm_checked(&[1.0, 2.0], &[2], 1, &[1.0, 1.0], None, 1e-5).map(|_| ()))?;
    is_err("layer_norm scale", layer_norm_checked(&[1.0, 2.0], &[2], 0, &[1.0], None, 1e-5).map(|_| ()))?;
    if !layer_norm(&[1.0, 2.0], &[2], 0, &[1.0], None, 1e-5).is_empty() {
        return Err("layer_norm must return an empty vector for bad input".into());
    }
    is_err("dequantize scale", dequantize_linear_int8_checked(&[1, 2, 3, 4], &[2, 2], &[1.0, 2.0, 3.0], None, Some(0)).map(|_| ()))?;
    is_err("dequantize zero length", dequantize_linear_int8_checked(&[1, 2, 3, 4], &[2, 2], &[1.0, 2.0], Some(&[0]), Some(0)).map(|_| ()))?;
    is_err("dequantize axis", dequantize_linear_int8_checked(&[1, 2, 3, 4], &[2, 2], &[1.0, 2.0], None, Some(2)).map(|_| ()))?;
    if !dequantize_linear_int8(&[1, 2, 3, 4], &[2, 2], &[1.0, 2.0, 3.0], None, Some(0)).is_empty() {
        return Err("dequantize_linear_int8 must return an empty vector for bad input".into());
    }
    is_err("block size 0", dequantize_linear_block_int4(&[0], &[2], &[1.0], None, 0, 0, true).map(|_| ()))?;
    is_err("block scale shape", dequantize_linear_block_int4(&[0, 0], &[4], &[1.0], None, 0, 2, true).map(|_| ()))?;
    is_err("packed too short", dequantize_linear_block_int4(&[0], &[4], &[1.0], None, 0, 4, true).map(|_| ()))?;
    is_err("packed zero point shape", dequantize_linear_block_int4(&[0, 0], &[4], &[1.0, 1.0], Some(&[0, 0]), 0, 2, true).map(|_| ()))?;
    is_err("block int8 data length", dequantize_linear_block_int8(&[1, 2, 3], &[4], &[1.0], None, 0, 4).map(|_| ()))?;
    is_err("pad length", pad_reflect(&[1.0, 2.0], &[2], &[1]).map(|_| ()))?;
    is_err("pad removes everything", pad_reflect(&[1.0, 2.0], &[2], &[-1, -1]).map(|_| ()))?;
    is_err("pad data length", pad_reflect(&[1.0], &[2], &[1, 1]).map(|_| ()))?;
    Ok(())
}

fn chk_threads_give_the_same_bits() -> Result<(), String> {
    let mut rng = Rng::new(22);
    let (n, c, l, m, k) = (2usize, 6usize, 700usize, 10usize, 5usize);
    let x = rng.vec(n * c * l, 1.0);
    let w = rng.vec(m * (c / 2) * k, 0.4);
    let b = rng.vec(m, 0.2);
    let run_conv = || conv1d(&x, [n, c, l], &w, [m, c / 2, k], Some(&b[..]), 1, 2, 2, 1, 2).map(|v| v.0);
    same_bits("conv", &in_pool(1, run_conv)?, &in_pool(4, run_conv)?)?;
    let (cin, lt, mg, kt) = (8usize, 40usize, 3usize, 12usize);
    let xt = rng.vec(cin * lt, 1.0);
    let wt = rng.vec(cin * mg * kt, 0.4);
    let run_t = || conv_transpose1d(&xt, [1, cin, lt], &wt, [cin, mg, kt], None, 6, 3, 3, 0, 1, 1).map(|v| v.0);
    same_bits("conv transpose", &in_pool(1, run_t)?, &in_pool(4, run_t)?)?;
    let (seq, batch, input, h) = (9usize, 2usize, 24usize, 16usize);
    let lx = rng.vec(seq * batch * input, 1.0);
    let lw = rng.vec(2 * 4 * h * input, 0.2);
    let lr = rng.vec(2 * 4 * h * h, 0.2);
    let lb = rng.vec(2 * 8 * h, 0.2);
    let run_l = || lstm(&lx, [seq, batch, input], &lw, &lr, Some(&lb[..]), h, true, None);
    let (a, bb) = (in_pool(1, run_l)?, in_pool(4, run_l)?);
    same_bits("lstm y", &a.y, &bb.y)?;
    same_bits("lstm y_h", &a.y_h, &bb.y_h)?;
    same_bits("lstm y_c", &a.y_c, &bb.y_c)?;
    let ln_x = rng.vec(300 * 64, 2.0);
    let sc = rng.vec(64, 1.0);
    let run_n = || layer_norm(&ln_x, &[300, 64], -1, &sc, None, 1e-5);
    same_bits("layer norm", &in_pool(1, run_n), &in_pool(4, run_n))?;
    let rz = rng.vec(5 * 7 * 9, 1.0);
    let run_r = || resize_nearest(&rz, &[5, 7, 9], &[5, 14, 27], "asymmetric", "floor");
    same_bits("resize", &in_pool(1, run_r)?, &in_pool(4, run_r)?)
}

// ------------------------------------------------------------------------------------------------------------------- tests

macro_rules! check_test {
    ($name:ident, $chk:ident) => {
        #[test]
        fn $name() {
            if let Err(e) = $chk() {
                panic!("{e}");
            }
        }
    };
}

check_test!(a40_onnxnn_conv_hand, chk_conv_hand);
check_test!(a40_onnxnn_conv_random, chk_conv_random);
check_test!(a40_onnxnn_conv_real_shapes, chk_conv_real_shapes);
check_test!(a40_onnxnn_conv_transpose_hand, chk_conv_transpose_hand);
check_test!(a40_onnxnn_conv_transpose_random_and_real_shapes, chk_conv_transpose_random);
check_test!(a40_onnxnn_lstm_hand, chk_lstm_hand);
check_test!(a40_onnxnn_lstm_random_real_sizes, chk_lstm_random);
check_test!(a40_onnxnn_lstm_seq_lens, chk_lstm_seq_lens);
check_test!(a40_onnxnn_lstm_backward_is_the_reversed_forward, chk_lstm_backward_is_the_reversed_forward);
check_test!(a40_onnxnn_resize_hand, chk_resize_hand);
check_test!(a40_onnxnn_layer_norm_hand_and_random, chk_layer_norm_hand);
check_test!(a40_onnxnn_dequant_int8_hand, chk_dequant_int8_hand);
check_test!(a40_onnxnn_int4_hand_and_random, chk_int4_hand);
check_test!(a40_onnxnn_pad_hand_and_random, chk_pad_hand);
check_test!(a40_onnxnn_f16_hand, chk_f16_hand);
check_test!(a40_onnxnn_refusals, chk_refusals);
check_test!(a40_onnxnn_threads_give_the_same_bits, chk_threads_give_the_same_bits);

#[test]
fn a40_onnxnn_the_plant_switch_reads_the_environment_once() {
    // with no planted defect every plant id is off (the lead's runs set BURITI_PLANT_A40_ONNXNN to one id at a time)
    let on: Vec<u32> = (1..=18).filter(|&n| plant(n)).collect();
    match std::env::var("BURITI_PLANT_A40_ONNXNN").ok().and_then(|v| v.parse::<u32>().ok()) {
        None => assert!(on.is_empty(), "plants on without the variable: {on:?}"),
        Some(n) if (1..=18).contains(&n) => assert_eq!(on, vec![n]),
        Some(_) => assert!(on.is_empty()),
    }
}
