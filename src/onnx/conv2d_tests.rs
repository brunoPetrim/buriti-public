//! Tests of what a56 (conv2d lot) added for the image models (U2-Net, Real-ESRGAN): 2-D Conv and ConvTranspose, MaxPool, AveragePool, the global
//! pools, Resize and Upsample on NCHW data, DepthToSpace, SpaceToDepth, HardSigmoid, HardSwish, plus whole tiny graphs. Every operator runs through
//! the whole path (the testkit writes a model, the parser reads it, the executor runs it) and is compared with a slow reference written HERE in f64
//! straight from the formulas of the ONNX operator documents (written from memory of docs.onnx.ai; the points not confirmed are in REPORT.md).
//!
//! Planted defects of the family A56_CONV2D (`BURITI_PLANT_A56_CONV2D=<n>`, read once per process); each one breaks at least the tests named:
//!   1 the padded input is shifted up by one row when there is a top pad:   a56_conv2d_matches_the_reference_in_many_configurations, a56_conv2d_hand_values
//!   2 the dilation is ignored by the taps:                                 a56_conv2d_matches_the_reference_in_many_configurations
//!   3 every group reads the first input channels:                          a56_conv2d_matches_the_reference_in_many_configurations
//!   4 ceil_mode is ignored by the pools:                                   a56_conv2d_max_pool_matches_the_reference, a56_conv2d_average_pool_matches_the_reference
//!   5 the begin and end pads of the rows are swapped:                      a56_conv2d_matches_the_reference_in_many_configurations
//!   6 the linear Resize exchanges half_pixel and asymmetric:               a56_conv2d_resize_linear_matches_the_reference
//!   7 DepthToSpace exchanges DCR and CRD:                                  a56_conv2d_depth_to_space_hand_values_and_reshape_transpose
//!   8 nearest swaps round_prefer_floor and round_prefer_ceil:              a56_conv2d_resize_nearest_ties_by_hand
//!   9 the dilation of the taps is the stride:                              a56_conv2d_matches_the_reference_in_many_configurations
//!  10 the bias of Conv is dropped:                                         a56_conv2d_matches_the_reference_in_many_configurations
//!  11 the padding of a MaxPool counts as a zero:                           a56_conv2d_max_pool_matches_the_reference
//!  12 count_include_pad is read the wrong way round:                       a56_conv2d_average_pool_matches_the_reference
//!  13 ConvTranspose ignores output_padding:                                a56_conv2d_conv_transpose_matches_the_reference

use std::sync::atomic::AtomicBool;

use super::session::Session;
use super::testkit::*;
use super::types::Tensor;

// ------------------------------------------------------------------------------------------------ helpers

/// Pseudo-random numbers in [-1, 1) (a linear congruential generator: the same numbers on every run).
fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) as f64) / ((1u64 << 31) as f64) * 2.0 - 1.0) as f32
        })
        .collect()
}

fn fo(shape: &[usize], v: &[f32]) -> Option<Tensor> {
    Some(f32t(shape, v))
}

fn fv(t: &Tensor) -> Vec<f32> {
    t.f32s().unwrap().to_vec()
}

fn iv(v: &[usize]) -> Vec<i64> {
    v.iter().map(|&x| x as i64).collect()
}

fn close64(got: &[f32], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g as f64 - w).abs() <= tol * w.abs().max(1.0), "{what}: element {i}: {g} against {w}");
    }
}

fn with_threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(f)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ------------------------------------------------------------------------------------------------ the references (f64, direct formulas)

/// `Y[n,m,i,j] = B[m] + sum over (c, a, b) of X[n, g*cg + c, i*s0 + a*d0 - pt, j*s1 + b*d1 - pl] * W[m, c, a, b]` (zero outside the input).
#[allow(clippy::too_many_arguments)]
fn ref_conv(x: &[f32], xs: [usize; 4], w: &[f32], ws: [usize; 4], b: Option<&[f32]>, s: [usize; 2], d: [usize; 2], p: [usize; 4], g: usize) -> (Vec<f64>, [usize; 4]) {
    let [n, c, h, wd] = xs;
    let [m, cg, kh, kw] = ws;
    let oh = (h + p[0] + p[2] - d[0] * (kh - 1) - 1) / s[0] + 1;
    let ow = (wd + p[1] + p[3] - d[1] * (kw - 1) - 1) / s[1] + 1;
    let mg = m / g;
    let mut y = vec![0f64; n * m * oh * ow];
    for ni in 0..n {
        for o in 0..m {
            let grp = o / mg;
            for i in 0..oh {
                for j in 0..ow {
                    let mut acc = b.map_or(0.0, |b| b[o] as f64);
                    for cl in 0..cg {
                        for a in 0..kh {
                            for bb in 0..kw {
                                let yy = (i * s[0] + a * d[0]) as i64 - p[0] as i64;
                                let xx = (j * s[1] + bb * d[1]) as i64 - p[1] as i64;
                                if yy < 0 || xx < 0 || yy >= h as i64 || xx >= wd as i64 {
                                    continue;
                                }
                                acc += x[((ni * c + grp * cg + cl) * h + yy as usize) * wd + xx as usize] as f64 * w[((o * cg + cl) * kh + a) * kw + bb] as f64;
                            }
                        }
                    }
                    y[((ni * m + o) * oh + i) * ow + j] = acc;
                }
            }
        }
    }
    (y, [n, m, oh, ow])
}

/// ConvTranspose by scattering: every input element adds `x * w` to the output cell its tap points at.
#[allow(clippy::too_many_arguments)]
fn ref_conv_t(x: &[f32], xs: [usize; 4], w: &[f32], ws: [usize; 4], b: Option<&[f32]>, s: [usize; 2], d: [usize; 2], p: [usize; 4], op: [usize; 2], g: usize) -> (Vec<f64>, [usize; 4]) {
    let [n, c, h, wd] = xs;
    let [_, mg, kh, kw] = ws;
    let m = mg * g;
    let oh = s[0] * (h - 1) + op[0] + d[0] * (kh - 1) + 1 - p[0] - p[2];
    let ow = s[1] * (wd - 1) + op[1] + d[1] * (kw - 1) + 1 - p[1] - p[3];
    let cin_g = c / g;
    let mut y = vec![0f64; n * m * oh * ow];
    for ni in 0..n {
        for o in 0..m {
            for v in y[(ni * m + o) * oh * ow..(ni * m + o + 1) * oh * ow].iter_mut() {
                *v = b.map_or(0.0, |b| b[o] as f64);
            }
        }
        for ci in 0..c {
            let grp = ci / cin_g;
            for ml in 0..mg {
                let o = grp * mg + ml;
                for ih in 0..h {
                    for iw in 0..wd {
                        for a in 0..kh {
                            for bb in 0..kw {
                                let yy = (ih * s[0] + a * d[0]) as i64 - p[0] as i64;
                                let xx = (iw * s[1] + bb * d[1]) as i64 - p[1] as i64;
                                if yy < 0 || xx < 0 || yy >= oh as i64 || xx >= ow as i64 {
                                    continue;
                                }
                                y[((ni * m + o) * oh + yy as usize) * ow + xx as usize] += x[((ni * c + ci) * h + ih) * wd + iw] as f64 * w[((ci * mg + ml) * kh + a) * kw + bb] as f64;
                            }
                        }
                    }
                }
            }
        }
    }
    (y, [n, m, oh, ow])
}

fn ref_out_len(inn: usize, k: usize, s: usize, d: usize, pb: usize, pe: usize, ceil: bool) -> usize {
    let num = inn + pb + pe - (d * (k - 1) + 1);
    let mut o = if ceil { (num + s - 1) / s } else { num / s } + 1;
    if ceil && (o - 1) * s >= inn + pb {
        o -= 1;
    }
    o
}

/// MaxPool (`avg = false`: value and flat index of the first maximum) or AveragePool (`avg = true`) of every window.
#[allow(clippy::too_many_arguments)]
fn ref_pool(x: &[f32], xs: [usize; 4], k: [usize; 2], s: [usize; 2], d: [usize; 2], p: [usize; 4], ceil: bool, avg: bool, incl: bool) -> (Vec<f64>, Vec<i64>, [usize; 4]) {
    let [n, c, h, w] = xs;
    let oh = ref_out_len(h, k[0], s[0], d[0], p[0], p[2], ceil);
    let ow = ref_out_len(w, k[1], s[1], d[1], p[1], p[3], ceil);
    let mut val = vec![0f64; n * c * oh * ow];
    let mut idx = vec![0i64; n * c * oh * ow];
    for pl in 0..n * c {
        for i in 0..oh {
            for j in 0..ow {
                let mut best = f64::NEG_INFINITY;
                let mut at = -1i64;
                let mut sum = 0f64;
                let mut cnt = 0usize;
                for a in 0..k[0] {
                    for b in 0..k[1] {
                        let yy = (i * s[0] + a * d[0]) as i64 - p[0] as i64;
                        let xx = (j * s[1] + b * d[1]) as i64 - p[1] as i64;
                        let inside = yy >= 0 && xx >= 0 && yy < h as i64 && xx < w as i64;
                        let in_padded = yy < (h + p[2]) as i64 && xx < (w + p[3]) as i64;
                        if inside {
                            let v = x[pl * h * w + yy as usize * w + xx as usize] as f64;
                            sum += v;
                            if v > best {
                                best = v;
                                at = (pl * h * w + yy as usize * w + xx as usize) as i64;
                            }
                        }
                        if (incl && in_padded) || (!incl && inside) {
                            cnt += 1;
                        }
                    }
                }
                let o = (pl * oh + i) * ow + j;
                val[o] = if avg { sum / cnt as f64 } else { best };
                idx[o] = at;
            }
        }
    }
    (val, idx, [n, c, oh, ow])
}

/// The coordinate in the input of output cell `o` (the formulas of the Resize document).
fn ref_coord(coord: &str, o: usize, inn: usize, out: usize, scale: f64) -> f64 {
    let x = o as f64;
    match coord {
        "half_pixel" => (x + 0.5) / scale - 0.5,
        "pytorch_half_pixel" => {
            if out > 1 {
                (x + 0.5) / scale - 0.5
            } else {
                0.0
            }
        }
        "align_corners" => {
            if out > 1 {
                x * (inn as f64 - 1.0) / (out as f64 - 1.0)
            } else {
                0.0
            }
        }
        "asymmetric" => x / scale,
        "tf_half_pixel_for_nn" => (x + 0.5) / scale,
        "half_pixel_symmetric" => {
            let adj = out as f64 / (inn as f64 * scale);
            inn as f64 / 2.0 * (1.0 - adj) + (x + 0.5) / scale - 0.5
        }
        _ => panic!("unknown mode"),
    }
}

fn ref_nearest(xo: f64, mode: &str, inn: usize) -> usize {
    let lo = xo.floor();
    let frac = xo - lo;
    let v = match mode {
        "floor" => lo,
        "ceil" => xo.ceil(),
        "round_prefer_floor" => {
            if frac <= 0.5 {
                lo
            } else {
                lo + 1.0
            }
        }
        "round_prefer_ceil" => {
            if frac < 0.5 {
                lo
            } else {
                lo + 1.0
            }
        }
        _ => panic!("unknown nearest mode"),
    };
    v.max(0.0).min(inn as f64 - 1.0) as usize
}

/// The 2-D resize of `[N, C, H, W]` with a size and a scale per spatial axis.
fn ref_resize(x: &[f32], xs: [usize; 4], out_hw: [usize; 2], scale: [f64; 2], coord: &str, linear: bool, nmode: &str) -> Vec<f64> {
    let [n, c, h, w] = xs;
    let [oh, ow] = out_hw;
    let mut y = vec![0f64; n * c * oh * ow];
    for pl in 0..n * c {
        let at = |r: usize, q: usize| x[pl * h * w + r * w + q] as f64;
        for i in 0..oh {
            for j in 0..ow {
                let yo = ref_coord(coord, i, h, oh, scale[0]);
                let xo = ref_coord(coord, j, w, ow, scale[1]);
                y[(pl * oh + i) * ow + j] = if linear {
                    let yc = yo.max(0.0).min(h as f64 - 1.0);
                    let xc = xo.max(0.0).min(w as f64 - 1.0);
                    let (y0, x0) = (yc.floor() as usize, xc.floor() as usize);
                    let (y1, x1) = ((y0 + 1).min(h - 1), (x0 + 1).min(w - 1));
                    let (fy, fx) = (yc - y0 as f64, xc - x0 as f64);
                    (1.0 - fy) * ((1.0 - fx) * at(y0, x0) + fx * at(y0, x1)) + fy * ((1.0 - fx) * at(y1, x0) + fx * at(y1, x1))
                } else {
                    at(ref_nearest(yo, nmode, h), ref_nearest(xo, nmode, w))
                };
            }
        }
    }
    y
}

// ------------------------------------------------------------------------------------------------ Conv

struct Cc {
    n: usize,
    c: usize,
    m: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    s: [usize; 2],
    d: [usize; 2],
    p: [usize; 4],
    g: usize,
    bias: bool,
}

fn conv_case(cc: &Cc, seed: u64) {
    let cg = cc.c / cc.g;
    let xs = [cc.n, cc.c, cc.h, cc.w];
    let ws = [cc.m, cg, cc.k[0], cc.k[1]];
    let x = rnd(xs.iter().product(), seed);
    let w = rnd(ws.iter().product(), seed + 1);
    let b = rnd(cc.m, seed + 2);
    let attrs = vec![A::Is("kernel_shape", iv(&cc.k)), A::Is("strides", iv(&cc.s)), A::Is("dilations", iv(&cc.d)), A::Is("pads", iv(&cc.p)), A::I("group", cc.g as i64)];
    let mut ins = vec![fo(&xs, &x), fo(&ws, &w)];
    if cc.bias {
        ins.push(fo(&[cc.m], &b));
    }
    let got = run1("Conv", 13, &attrs, &ins).unwrap();
    let (want, osh) = ref_conv(&x, xs, &w, ws, if cc.bias { Some(&b[..]) } else { None }, cc.s, cc.d, cc.p, cc.g);
    assert_eq!(got.shape, osh.to_vec(), "shape of {:?}", (cc.n, cc.c, cc.m, cc.h, cc.w, cc.k, cc.s, cc.d, cc.p, cc.g));
    close64(&fv(&got), &want, 2e-4, &format!("conv {:?}", (cc.n, cc.c, cc.m, cc.h, cc.w, cc.k, cc.s, cc.d, cc.p, cc.g)));
}

fn conv_cases() -> Vec<Cc> {
    let cc = |n, c, m, h, w, k: [usize; 2], s: [usize; 2], d: [usize; 2], p: [usize; 4], g, bias| Cc { n, c, m, h, w, k, s, d, p, g, bias };
    vec![
        cc(1, 3, 5, 7, 9, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1], 1, true),
        cc(2, 4, 6, 8, 8, [3, 3], [2, 2], [1, 1], [1, 1, 1, 1], 2, true),
        cc(1, 6, 6, 9, 11, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1], 6, true), // depthwise
        cc(1, 2, 3, 10, 10, [3, 3], [1, 1], [2, 2], [2, 2, 2, 2], 1, false), // dilation 2 with stride 1
        cc(1, 3, 4, 6, 7, [1, 1], [1, 1], [1, 1], [0, 0, 0, 0], 1, true),  // 1x1
        cc(1, 2, 5, 9, 10, [3, 2], [2, 3], [1, 1], [1, 0, 0, 2], 1, true), // asymmetric pads, a kernel that is not square, two strides
        cc(1, 5, 5, 12, 20, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1], 5, false), // 20 columns: two full blocks of 8 and a tail of 4
        cc(1, 3, 7, 5, 5, [5, 5], [1, 1], [1, 1], [2, 2, 2, 2], 1, true),  // 7 output channels: a block of 4 and a block of 3
        cc(1, 4, 8, 6, 6, [3, 3], [1, 2], [1, 1], [0, 1, 2, 1], 2, true),
        cc(1, 2, 2, 11, 13, [3, 3], [3, 2], [2, 3], [3, 3, 1, 2], 1, true), // stride and dilation together
    ]
}

#[test]
fn a56_conv2d_matches_the_reference_in_many_configurations() {
    for (i, cc) in conv_cases().iter().enumerate() {
        conv_case(cc, 100 + i as u64);
    }
}

#[test]
fn a56_conv2d_hand_values() {
    // a 3x3 sum filter with padding 1 on 1..9: the centre sees all nine numbers, a corner four of them
    let x: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let y = run1("Conv", 13, &[A::Is("pads", vec![1, 1, 1, 1])], &[fo(&[1, 1, 3, 3], &x), fo(&[1, 1, 3, 3], &[1.0; 9])]).unwrap();
    assert_eq!(y.shape, vec![1, 1, 3, 3]);
    assert_eq!(fv(&y), vec![12.0, 21.0, 16.0, 27.0, 45.0, 33.0, 24.0, 39.0, 28.0]);
    // a bias and a kernel_shape that agrees; a wrong kernel_shape is refused
    let y2 = run1("Conv", 13, &[A::Is("kernel_shape", vec![1, 1])], &[fo(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]), fo(&[1, 1, 1, 1], &[2.0]), fo(&[1], &[0.5])]).unwrap();
    assert_eq!(fv(&y2), vec![2.5, 4.5, 6.5, 8.5]);
    assert!(run1("Conv", 13, &[A::Is("kernel_shape", vec![3, 3])], &[fo(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]), fo(&[1, 1, 1, 1], &[2.0])]).is_err());
    // the dilation reaches over the gap: taps at 0 and 2 of a row of five
    let y3 = run1("Conv", 13, &[A::Is("dilations", vec![1, 2])], &[fo(&[1, 1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]), fo(&[1, 1, 1, 2], &[1.0, 10.0])]).unwrap();
    assert_eq!(fv(&y3), vec![31.0, 42.0, 53.0]);
    // refusals: a group that does not divide, a kernel larger than the input
    assert!(run1("Conv", 13, &[A::I("group", 2)], &[fo(&[1, 3, 2, 2], &[0.0; 12]), fo(&[2, 3, 1, 1], &[0.0; 6])]).is_err());
    assert!(run1("Conv", 13, &[], &[fo(&[1, 1, 2, 2], &[0.0; 4]), fo(&[1, 1, 3, 3], &[0.0; 9])]).is_err());
}

#[test]
fn a56_conv2d_auto_pad_modes() {
    // input 5, kernel 2, stride 1: SAME needs one cell of padding, SAME_UPPER puts it at the end and SAME_LOWER at the beginning
    let x: Vec<f32> = (1..=5).map(|v| v as f32).collect();
    let w = [1.0f32, 10.0];
    let run = |ap: &'static str| run1("Conv", 13, &[A::S("auto_pad", ap)], &[fo(&[1, 1, 1, 5], &x), fo(&[1, 1, 1, 2], &w)]).unwrap();
    // with kernel (1, 2) the rows need no padding, the columns need one
    assert_eq!(fv(&run("SAME_UPPER")), vec![21.0, 32.0, 43.0, 54.0, 5.0]);
    assert_eq!(fv(&run("SAME_LOWER")), vec![10.0, 21.0, 32.0, 43.0, 54.0]);
    assert_eq!(fv(&run("VALID")), vec![21.0, 32.0, 43.0, 54.0]);
    // stride 2 on an odd size, against the reference with the padding worked out here: out = ceil(7/2) = 4, total = (4-1)*2 + 3 - 7 = 2
    let x2 = rnd(2 * 7 * 7, 5);
    let w2 = rnd(3 * 2 * 3 * 3, 6);
    for (ap, p) in [("SAME_UPPER", [1usize, 1, 1, 1]), ("SAME_LOWER", [1, 1, 1, 1])] {
        let got = run1("Conv", 13, &[A::S("auto_pad", ap), A::Is("strides", vec![2, 2])], &[fo(&[1, 2, 7, 7], &x2), fo(&[3, 2, 3, 3], &w2)]).unwrap();
        let (want, osh) = ref_conv(&x2, [1, 2, 7, 7], &w2, [3, 2, 3, 3], None, [2, 2], [1, 1], p, 1);
        assert_eq!(got.shape, osh.to_vec());
        close64(&fv(&got), &want, 2e-4, ap);
    }
    // an odd total: input 6, kernel 3, stride 2: out 3, total = 2*2 + 3 - 6 = 1
    let x3 = rnd(6 * 6, 7);
    let w3 = rnd(3 * 3, 8);
    for (ap, p) in [("SAME_UPPER", [0usize, 0, 1, 1]), ("SAME_LOWER", [1, 1, 0, 0])] {
        let got = run1("Conv", 13, &[A::S("auto_pad", ap), A::Is("strides", vec![2, 2])], &[fo(&[1, 1, 6, 6], &x3), fo(&[1, 1, 3, 3], &w3)]).unwrap();
        let (want, _) = ref_conv(&x3, [1, 1, 6, 6], &w3, [1, 1, 3, 3], None, [2, 2], [1, 1], p, 1);
        close64(&fv(&got), &want, 2e-4, ap);
    }
}

#[test]
fn a56_conv2d_one_dimensional_conv_still_works() {
    // rank 3 does not take the 2-D path
    let x = f32t(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let y = run1("Conv", 13, &[A::Is("pads", vec![1, 1]), A::Is("kernel_shape", vec![3])], &[Some(x), fo(&[1, 1, 3], &[1.0, 1.0, 1.0])]).unwrap();
    assert_eq!(fv(&y), vec![3.0, 6.0, 9.0, 7.0]);
}

// ------------------------------------------------------------------------------------------------ ConvTranspose

#[test]
fn a56_conv2d_conv_transpose_matches_the_reference() {
    // (n, c, mg, h, w, kernel, stride, dilation, pads, output_padding, group, bias)
    type Case = (usize, usize, usize, usize, usize, [usize; 2], [usize; 2], [usize; 2], [usize; 4], [usize; 2], usize, bool);
    let cases: Vec<Case> = vec![
        (1, 4, 3, 3, 4, [3, 3], [2, 2], [1, 1], [1, 1, 1, 1], [1, 1], 2, true),
        (2, 2, 2, 4, 3, [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], [0, 0], 1, true),
        (1, 3, 1, 5, 5, [3, 3], [1, 1], [2, 2], [2, 2, 2, 2], [0, 0], 3, false),
        (1, 2, 2, 3, 4, [3, 2], [3, 2], [1, 1], [0, 1, 2, 0], [2, 1], 1, true),
    ];
    for (i, &(n, c, mg, h, w, k, s, d, p, op, g, bias)) in cases.iter().enumerate() {
        let xs = [n, c, h, w];
        let ws = [c, mg, k[0], k[1]];
        let x = rnd(xs.iter().product(), 300 + i as u64);
        let wt = rnd(ws.iter().product(), 310 + i as u64);
        let b = rnd(mg * g, 320 + i as u64);
        let attrs = vec![A::Is("strides", iv(&s)), A::Is("dilations", iv(&d)), A::Is("pads", iv(&p)), A::Is("output_padding", iv(&op)), A::I("group", g as i64)];
        let mut ins = vec![fo(&xs, &x), fo(&ws, &wt)];
        if bias {
            ins.push(fo(&[mg * g], &b));
        }
        let got = run1("ConvTranspose", 13, &attrs, &ins).unwrap();
        let (want, osh) = ref_conv_t(&x, xs, &wt, ws, if bias { Some(&b[..]) } else { None }, s, d, p, op, g);
        assert_eq!(got.shape, osh.to_vec(), "case {i}");
        close64(&fv(&got), &want, 2e-4, &format!("conv_transpose case {i}"));
    }
    // output_shape and the SAME modes: input 3, stride 2, kernel 3 gives 7 cells; output 6 needs one cell of padding
    let x = rnd(3 * 3, 40);
    let w = rnd(3 * 3, 41);
    for (ap, p) in [("SAME_UPPER", [0usize, 0, 1, 1]), ("SAME_LOWER", [1, 1, 0, 0])] {
        let got = run1("ConvTranspose", 13, &[A::S("auto_pad", ap), A::Is("strides", vec![2, 2])], &[fo(&[1, 1, 3, 3], &x), fo(&[1, 1, 3, 3], &w)]).unwrap();
        let (want, osh) = ref_conv_t(&x, [1, 1, 3, 3], &w, [1, 1, 3, 3], None, [2, 2], [1, 1], p, [0, 0], 1);
        assert_eq!(got.shape, osh.to_vec());
        close64(&fv(&got), &want, 2e-4, ap);
    }
    let sized = run1("ConvTranspose", 13, &[A::Is("strides", vec![2, 2]), A::Is("output_shape", vec![6, 6])], &[fo(&[1, 1, 3, 3], &x), fo(&[1, 1, 3, 3], &w)]).unwrap();
    assert_eq!(sized.shape, vec![1, 1, 6, 6]);
    // hand: a 1x1 input of 3 with a 2x2 kernel and stride 2 paints the kernel times 3
    let one = run1("ConvTranspose", 13, &[A::Is("strides", vec![2, 2])], &[fo(&[1, 1, 1, 1], &[3.0]), fo(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(fv(&one), vec![3.0, 6.0, 9.0, 12.0]);
}

// ------------------------------------------------------------------------------------------------ pools

fn pool_cases() -> Vec<([usize; 4], [usize; 2], [usize; 2], [usize; 2], [usize; 4], bool)> {
    vec![
        ([1, 2, 5, 5], [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], true),
        ([1, 2, 5, 5], [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], false),
        ([1, 3, 7, 6], [3, 3], [2, 2], [1, 1], [1, 1, 1, 1], true),
        ([1, 3, 7, 6], [3, 3], [2, 2], [1, 1], [1, 1, 1, 1], false),
        ([2, 2, 8, 9], [2, 2], [1, 1], [2, 2], [1, 0, 0, 1], false),
        ([1, 1, 6, 6], [3, 3], [3, 3], [1, 1], [0, 0, 0, 0], true),
        ([1, 1, 6, 6], [3, 3], [2, 2], [1, 1], [1, 1, 1, 1], true),
        ([1, 2, 9, 9], [3, 2], [2, 3], [1, 1], [1, 1, 1, 1], true),
        ([1, 1, 7, 8], [2, 3], [2, 2], [1, 1], [0, 1, 1, 0], true),
    ]
}

#[test]
fn a56_conv2d_max_pool_matches_the_reference() {
    for (i, &(xs, k, s, d, p, ceil)) in pool_cases().iter().enumerate() {
        // all the values are negative: a padding that counted as zero would win a window
        let x: Vec<f32> = rnd(xs.iter().product(), 500 + i as u64).iter().map(|v| v - 2.0).collect();
        let attrs = vec![A::Is("kernel_shape", iv(&k)), A::Is("strides", iv(&s)), A::Is("dilations", iv(&d)), A::Is("pads", iv(&p)), A::I("ceil_mode", ceil as i64)];
        let outs = run_op("MaxPool", 12, &attrs, &[fo(&xs, &x)], 2).unwrap();
        let (want, widx, osh) = ref_pool(&x, xs, k, s, d, p, ceil, false, false);
        assert_eq!(outs[0].shape, osh.to_vec(), "max pool case {i} (ceil {ceil})");
        close64(&fv(&outs[0]), &want, 1e-6, &format!("max pool case {i}"));
        assert_eq!(outs[1].shape, osh.to_vec());
        assert_eq!(outs[1].i64s().unwrap(), &widx[..], "indices of case {i}");
        // without the Indices output the values are the same
        let only = run1("MaxPool", 12, &attrs, &[fo(&xs, &x)]).unwrap();
        assert_eq!(fv(&only), fv(&outs[0]));
    }
    // U2-Net: 2x2 stride 2 with ceil_mode on 5x5 gives 3x3 (the last window has one row and one column)
    let x: Vec<f32> = (1..=25).map(|v| v as f32).collect();
    let y = run1("MaxPool", 11, &[A::Is("kernel_shape", vec![2, 2]), A::Is("strides", vec![2, 2]), A::I("ceil_mode", 1)], &[fo(&[1, 1, 5, 5], &x)]).unwrap();
    assert_eq!(y.shape, vec![1, 1, 3, 3]);
    assert_eq!(fv(&y), vec![7.0, 9.0, 10.0, 17.0, 19.0, 20.0, 22.0, 24.0, 25.0]);
    // a tie keeps the first cell of the window
    let t = run_op("MaxPool", 12, &[A::Is("kernel_shape", vec![2, 2]), A::Is("strides", vec![2, 2])], &[fo(&[1, 1, 2, 2], &[0.0; 4])], 2).unwrap();
    assert_eq!(t[1].i64s().unwrap(), &[0i64]);
    // the kernel is required and has one value per axis of the picture (a 1-D input goes to `ops_diar.rs`)
    assert!(run1("MaxPool", 12, &[], &[fo(&[1, 1, 2, 2], &[0.0; 4])]).is_err());
    assert!(run1("MaxPool", 12, &[A::Is("kernel_shape", vec![2, 2])], &[fo(&[1, 1, 4], &[0.0; 4])]).is_err());
}

#[test]
fn a56_conv2d_average_pool_matches_the_reference() {
    for (i, &(xs, k, s, d, p, ceil)) in pool_cases().iter().enumerate() {
        for incl in [false, true] {
            let x = rnd(xs.iter().product(), 600 + i as u64);
            let attrs = vec![A::Is("kernel_shape", iv(&k)), A::Is("strides", iv(&s)), A::Is("dilations", iv(&d)), A::Is("pads", iv(&p)), A::I("ceil_mode", ceil as i64), A::I("count_include_pad", incl as i64)];
            let got = run1("AveragePool", 19, &attrs, &[fo(&xs, &x)]).unwrap();
            let (want, _, osh) = ref_pool(&x, xs, k, s, d, p, ceil, true, incl);
            assert_eq!(got.shape, osh.to_vec(), "average pool case {i} (ceil {ceil}, include pad {incl})");
            close64(&fv(&got), &want, 1e-5, &format!("average pool case {i} include {incl}"));
        }
    }
    // hand: 2x2 average of 1..4 with padding 1 on each side; the corner cell sees one number (the others are padding)
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let a = |incl: i64| run1("AveragePool", 11, &[A::Is("kernel_shape", vec![2, 2]), A::Is("pads", vec![1, 1, 1, 1]), A::I("count_include_pad", incl)], &[fo(&[1, 1, 2, 2], &x)]).unwrap();
    assert_eq!(fv(&a(0)), vec![1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0]);
    assert_eq!(fv(&a(1)), vec![0.25, 0.75, 0.5, 1.0, 2.5, 1.5, 0.75, 1.75, 1.0]);
}

#[test]
fn a56_conv2d_global_pools() {
    let x = [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -10.0];
    let avg = run1("GlobalAveragePool", 13, &[], &[fo(&[1, 2, 2, 2], &x)]).unwrap();
    assert_eq!(avg.shape, vec![1, 2, 1, 1]);
    assert_eq!(fv(&avg), vec![2.5, -4.0]);
    let max = run1("GlobalMaxPool", 13, &[], &[fo(&[1, 2, 2, 2], &x)]).unwrap();
    assert_eq!(fv(&max), vec![4.0, -1.0]);
    // rank 3 works too
    let avg3 = run1("GlobalAveragePool", 13, &[], &[fo(&[1, 2, 4], &x)]).unwrap();
    assert_eq!(avg3.shape, vec![1, 2, 1]);
    assert_eq!(fv(&avg3), vec![2.5, -4.0]);
}

// ------------------------------------------------------------------------------------------------ Resize and Upsample

fn scales_t(v: &[f32]) -> Option<Tensor> {
    Some(f32t(&[v.len()], v))
}

fn sizes_t(v: &[usize]) -> Option<Tensor> {
    Some(i64t(&[v.len()], &iv(v)))
}

#[test]
fn a56_conv2d_resize_linear_matches_the_reference() {
    // (input h, w, coordinate mode, scales or sizes, linear)
    let x = rnd(2 * 3 * 4, 700);
    let xs = [1usize, 2, 3, 4];
    for coord in ["half_pixel", "asymmetric", "align_corners", "pytorch_half_pixel", "half_pixel_symmetric"] {
        // scales (exact in binary), so the size is floor(in * scale)
        for (sc, oh, ow) in [([2.0f32, 2.0], 6usize, 8usize), ([1.5, 2.0], 4, 8), ([0.5, 0.5], 1, 2)] {
            let got = run1("Resize", 13, &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", coord)], &[fo(&xs, &x), None, scales_t(&[1.0, 1.0, sc[0], sc[1]])]).unwrap();
            assert_eq!(got.shape, vec![1, 2, oh, ow], "{coord} {sc:?}");
            let want = ref_resize(&x, xs, [oh, ow], [sc[0] as f64, sc[1] as f64], coord, true, "floor");
            close64(&fv(&got), &want, 2e-5, &format!("linear {coord} scales {sc:?}"));
        }
        // sizes: the scale is out / in
        for (oh, ow) in [(5usize, 7usize), (2, 3), (7, 9)] {
            let got = run1("Resize", 13, &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", coord)], &[fo(&xs, &x), None, None, sizes_t(&[1, 2, oh, ow])]).unwrap();
            assert_eq!(got.shape, vec![1, 2, oh, ow]);
            let want = ref_resize(&x, xs, [oh, ow], [oh as f64 / 3.0, ow as f64 / 4.0], coord, true, "floor");
            close64(&fv(&got), &want, 2e-5, &format!("linear {coord} sizes {oh}x{ow}"));
        }
    }
    // hand: doubling [0, 4] along the width with half_pixel gives 0, 1, 3, 4 (the outer cells clamp)
    let h = run1("Resize", 13, &[A::S("mode", "linear")], &[fo(&[1, 1, 1, 2], &[0.0, 4.0]), None, scales_t(&[1.0, 1.0, 1.0, 2.0])]).unwrap();
    assert_eq!(fv(&h), vec![0.0, 1.0, 3.0, 4.0]);
    // asymmetric: 0, 2, 4, 4
    let a = run1("Resize", 13, &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", "asymmetric")], &[fo(&[1, 1, 1, 2], &[0.0, 4.0]), None, scales_t(&[1.0, 1.0, 1.0, 2.0])]).unwrap();
    assert_eq!(fv(&a), vec![0.0, 2.0, 4.0, 4.0]);
    // refusals
    let ins = || [fo(&xs, &x), None, scales_t(&[1.0, 1.0, 2.0, 2.0])];
    assert!(run1("Resize", 13, &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", "tf_crop_and_resize")], &ins()).is_err());
    assert!(run1("Resize", 13, &[A::S("mode", "linear"), A::I("antialias", 1)], &ins()).is_err());
}

#[test]
fn a56_conv2d_resize_nearest_matches_the_reference() {
    let x = rnd(3 * 3, 710);
    let xs = [1usize, 1, 3, 3];
    for coord in ["half_pixel", "asymmetric", "align_corners", "pytorch_half_pixel", "tf_half_pixel_for_nn", "half_pixel_symmetric"] {
        for nm in ["round_prefer_floor", "round_prefer_ceil", "floor", "ceil"] {
            for (oh, ow) in [(6usize, 6usize), (7, 5), (2, 2)] {
                let got = run1("Resize", 13, &[A::S("mode", "nearest"), A::S("coordinate_transformation_mode", coord), A::S("nearest_mode", nm)], &[fo(&xs, &x), None, None, sizes_t(&[1, 1, oh, ow])]).unwrap();
                let want = ref_resize(&x, xs, [oh, ow], [oh as f64 / 3.0, ow as f64 / 3.0], coord, false, nm);
                let g: Vec<f64> = fv(&got).iter().map(|&v| v as f64).collect();
                assert_eq!(g, want, "nearest {coord} {nm} {oh}x{ow}");
            }
        }
    }
}

#[test]
fn a56_conv2d_resize_nearest_ties_by_hand() {
    // asymmetric x2: the source coordinates are 0, 0.5, 1, 1.5, so the rounding of the half decides
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let run = |nm: &'static str| {
        run1("Resize", 13, &[A::S("mode", "nearest"), A::S("coordinate_transformation_mode", "asymmetric"), A::S("nearest_mode", nm)], &[fo(&[1, 1, 2, 2], &x), None, scales_t(&[1.0, 1.0, 2.0, 2.0])]).unwrap()
    };
    let rows = |idx: [usize; 4]| -> Vec<f32> {
        let mut v = Vec::new();
        for &i in &idx {
            for &j in &idx {
                v.push(x[i * 2 + j]);
            }
        }
        v
    };
    assert_eq!(fv(&run("round_prefer_floor")), rows([0, 0, 1, 1]));
    assert_eq!(fv(&run("floor")), rows([0, 0, 1, 1]));
    assert_eq!(fv(&run("round_prefer_ceil")), rows([0, 1, 1, 1]));
    assert_eq!(fv(&run("ceil")), rows([0, 1, 1, 1]));
    // the default of the attribute is round_prefer_floor, and half_pixel x2 gives the usual nearest upsampling 0, 0, 1, 1
    let d = run1("Resize", 13, &[A::S("mode", "nearest")], &[fo(&[1, 1, 2, 2], &x), None, scales_t(&[1.0, 1.0, 2.0, 2.0])]).unwrap();
    assert_eq!(fv(&d), rows([0, 0, 1, 1]));
}

#[test]
fn a56_conv2d_resize_falls_back_for_other_ranks_and_changes_of_channels() {
    // a rank 3 tensor takes the older path (the Canora graphs use it)
    let up = run1("Resize", 13, &[A::S("mode", "nearest"), A::S("coordinate_transformation_mode", "asymmetric"), A::S("nearest_mode", "floor")], &[fo(&[1, 1, 2], &[1.0, 2.0]), None, scales_t(&[1.0, 1.0, 2.0])]).unwrap();
    assert_eq!(fv(&up), vec![1.0, 1.0, 2.0, 2.0]);
    // a rank 4 tensor whose channel count changes also takes it (nearest, x2 on the channels)
    let ch = run1("Resize", 13, &[A::S("mode", "nearest"), A::S("coordinate_transformation_mode", "asymmetric"), A::S("nearest_mode", "floor")], &[fo(&[1, 2, 1, 1], &[1.0, 2.0]), None, scales_t(&[1.0, 2.0, 1.0, 1.0])]).unwrap();
    assert_eq!(ch.shape, vec![1, 4, 1, 1]);
    assert_eq!(fv(&ch), vec![1.0, 1.0, 2.0, 2.0]);
}

#[test]
fn a56_conv2d_upsample() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    // opset 9: the scales are an input; nearest is floor with asymmetric coordinates
    let n = run1("Upsample", 9, &[], &[fo(&[1, 1, 2, 2], &x), scales_t(&[1.0, 1.0, 2.0, 2.0])]).unwrap();
    assert_eq!(n.shape, vec![1, 1, 4, 4]);
    assert_eq!(fv(&n), vec![1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0]);
    // linear (called bilinear before opset 9): asymmetric coordinates
    let xl = rnd(1 * 2 * 3 * 4, 720);
    let l = run1("Upsample", 9, &[A::S("mode", "linear")], &[fo(&[1, 2, 3, 4], &xl), scales_t(&[1.0, 1.0, 2.0, 2.0])]).unwrap();
    let want = ref_resize(&xl, [1, 2, 3, 4], [6, 8], [2.0, 2.0], "asymmetric", true, "floor");
    close64(&fv(&l), &want, 2e-5, "upsample linear");
    // without scales (no second input and no attribute) it is refused; a scale of zero too
    assert!(run1("Upsample", 7, &[A::S("mode", "bilinear")], &[fo(&[1, 1, 2, 2], &x)]).is_err());
    assert!(run1("Upsample", 9, &[], &[fo(&[1, 1, 2, 2], &x), scales_t(&[1.0, 1.0, 0.0, 2.0])]).is_err());
}

// ------------------------------------------------------------------------------------------------ DepthToSpace and SpaceToDepth

fn build_run(mb: Mb, feed: &[(&str, Tensor)]) -> Vec<Tensor> {
    let s = Session::from_bytes(&mb.build()).unwrap();
    let cancel = AtomicBool::new(false);
    s.run(feed, 1, &cancel).unwrap().into_iter().map(|(_, t)| t).collect()
}

#[test]
fn a56_conv2d_depth_to_space_hand_values_and_reshape_transpose() {
    // eight channels of one pixel, block 2: DCR takes the channel (bh*2 + bw)*2 + co, CRD takes co*4 + bh*2 + bw
    let x: Vec<f32> = (0..8).map(|v| v as f32).collect();
    let dcr = run1("DepthToSpace", 13, &[A::I("blocksize", 2)], &[fo(&[1, 8, 1, 1], &x)]).unwrap();
    assert_eq!(dcr.shape, vec![1, 2, 2, 2]);
    assert_eq!(fv(&dcr), vec![0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0]);
    let crd = run1("DepthToSpace", 13, &[A::I("blocksize", 2), A::S("mode", "CRD")], &[fo(&[1, 8, 1, 1], &x)]).unwrap();
    assert_eq!(fv(&crd), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    // the same on a bigger random tensor against the Reshape and Transpose graphs of the ONNX document
    let (n, c, h, w, b) = (2usize, 12usize, 3usize, 2usize, 2usize);
    let cout = c / (b * b);
    let xr = rnd(n * c * h * w, 730);
    let xt = f32t(&[n, c, h, w], &xr);
    let graph = |first: Vec<i64>, perm: Vec<i64>| -> Vec<f32> {
        let mb = Mb::new(13)
            .input("x", 1, &iv(&[n, c, h, w]))
            .init("s1", &i64t(&[6], &first))
            .init("s2", &i64t(&[4], &iv(&[n, cout, h * b, w * b])))
            .node("Reshape", &["x", "s1"], &["r1"], &[])
            .node("Transpose", &["r1"], &["t"], &[A::Is("perm", perm)])
            .node("Reshape", &["t", "s2"], &["y"], &[])
            .output("y");
        fv(&build_run(mb, &[("x", xt.clone())])[0])
    };
    let want_dcr = graph(iv(&[n, b, b, cout, h, w]), vec![0, 3, 4, 1, 5, 2]);
    let want_crd = graph(iv(&[n, cout, b, b, h, w]), vec![0, 1, 4, 2, 5, 3]);
    let got_dcr = run1("DepthToSpace", 13, &[A::I("blocksize", 2)], &[Some(xt.clone())]).unwrap();
    let got_crd = run1("DepthToSpace", 13, &[A::I("blocksize", 2), A::S("mode", "CRD")], &[Some(xt.clone())]).unwrap();
    assert_eq!(fv(&got_dcr), want_dcr);
    assert_eq!(fv(&got_crd), want_crd);
    // SpaceToDepth undoes the DCR order
    let back = run1("SpaceToDepth", 13, &[A::I("blocksize", 2)], &[Some(got_dcr.clone())]).unwrap();
    assert_eq!(back.shape, vec![n, c, h, w]);
    assert_eq!(fv(&back), xr);
    // SpaceToDepth by hand: a 2x2 image with one channel and block 2 gives four channels in the order bh, bw
    let s2d = run1("SpaceToDepth", 13, &[A::I("blocksize", 2)], &[fo(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0])]).unwrap();
    assert_eq!(s2d.shape, vec![1, 4, 1, 1]);
    assert_eq!(fv(&s2d), vec![1.0, 2.0, 3.0, 4.0]);
    // another type is moved, not converted
    let i = run1("DepthToSpace", 13, &[A::I("blocksize", 2)], &[Some(i64t(&[1, 4, 1, 1], &[5, 6, 7, 8]))]).unwrap();
    assert_eq!(i.i64s().unwrap(), &[5i64, 6, 7, 8]);
    // refusals
    assert!(run1("DepthToSpace", 13, &[A::I("blocksize", 2)], &[fo(&[1, 3, 1, 1], &[0.0; 3])]).is_err());
    assert!(run1("DepthToSpace", 13, &[A::I("blocksize", 2), A::S("mode", "XYZ")], &[fo(&[1, 4, 1, 1], &[0.0; 4])]).is_err());
    assert!(run1("SpaceToDepth", 13, &[A::I("blocksize", 2)], &[fo(&[1, 1, 3, 2], &[0.0; 6])]).is_err());
}

// ------------------------------------------------------------------------------------------------ activations and the operators that already existed

#[test]
fn a56_conv2d_hard_activations_and_the_old_operators_on_four_dimensions() {
    let x = [-4.0f32, -2.5, -1.0, 0.0, 1.0, 2.5, 4.0, 10.0];
    let hs = run1("HardSigmoid", 13, &[], &[fo(&[2, 4], &x)]).unwrap();
    let want: Vec<f32> = x.iter().map(|&v| (0.2 * v + 0.5f32).clamp(0.0, 1.0)).collect();
    for (g, w) in fv(&hs).iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-6, "{g} {w}");
    }
    let hs2 = run1("HardSigmoid", 13, &[A::F("alpha", 1.0 / 6.0), A::F("beta", 0.5)], &[fo(&[8], &x)]).unwrap();
    assert!((fv(&hs2)[4] - (1.0 / 6.0 + 0.5)).abs() < 1e-6);
    let sw = run1("HardSwish", 14, &[], &[fo(&[8], &x)]).unwrap();
    let want: Vec<f32> = x.iter().map(|&v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0)).collect();
    for (g, w) in fv(&sw).iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-5, "{g} {w}");
    }
    // PRelu with one slope per channel on [N, C, H, W]
    let xp = [-1.0f32, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0];
    let pr = run1("PRelu", 9, &[], &[fo(&[1, 2, 2, 2], &xp), fo(&[2, 1, 1], &[0.5, 0.1])]).unwrap();
    assert_eq!(pr.shape, vec![1, 2, 2, 2]);
    let g = fv(&pr);
    let w = [-0.5f32, 2.0, -1.5, 4.0, -0.5, 6.0, -0.7, 8.0];
    for (a, b) in g.iter().zip(w.iter()) {
        assert!((a - b).abs() < 1e-6, "{g:?}");
    }
    // Clip with the bounds as inputs (opset 11 and later) and LeakyRelu
    let cl = run1("Clip", 13, &[], &[fo(&[1, 2, 2, 2], &xp), fo(&[1], &[-2.0]), fo(&[1], &[3.0])]).unwrap();
    assert_eq!(fv(&cl), vec![-1.0, 2.0, -2.0, 3.0, -2.0, 3.0, -2.0, 3.0]);
    let lk = run1("LeakyRelu", 6, &[A::F("alpha", 0.1)], &[fo(&[1, 2, 2, 2], &xp)]).unwrap();
    assert!((fv(&lk)[0] + 0.1).abs() < 1e-6 && fv(&lk)[1] == 2.0);
}

#[test]
fn a56_conv2d_pad_on_four_dimensions_matches_the_reference() {
    let x = rnd(2 * 3 * 4, 800);
    let xs = [1usize, 2, 3, 4];
    let pads = [0i64, 0, 1, 2, 0, 0, 2, 1];
    for mode in ["constant", "reflect", "edge"] {
        let got = run1("Pad", 13, &[A::S("mode", mode)], &[fo(&xs, &x), Some(i64t(&[8], &pads))]).unwrap();
        assert_eq!(got.shape, vec![1, 2, 6, 7]);
        let g = fv(&got);
        for ch in 0..2usize {
            for i in 0..6i64 {
                for j in 0..7i64 {
                    let (yy, xx) = (i - 1, j - 2);
                    let refl = |p: i64, d: i64| {
                        let per = 2 * (d - 1);
                        let m = p.rem_euclid(per);
                        if m >= d {
                            per - m
                        } else {
                            m
                        }
                    };
                    let v = match mode {
                        "constant" => {
                            if yy < 0 || yy >= 3 || xx < 0 || xx >= 4 {
                                0.0
                            } else {
                                x[ch * 12 + yy as usize * 4 + xx as usize]
                            }
                        }
                        "reflect" => x[ch * 12 + refl(yy, 3) as usize * 4 + refl(xx, 4) as usize],
                        _ => x[ch * 12 + yy.clamp(0, 2) as usize * 4 + xx.clamp(0, 3) as usize],
                    };
                    assert_eq!(g[ch * 42 + i as usize * 7 + j as usize], v, "{mode} at {ch},{i},{j}");
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ whole graphs

#[test]
fn a56_conv2d_a_small_whole_graph_matches_the_composed_references() {
    // Conv -> Relu -> MaxPool (ceil) -> Resize (linear) -> Concat with a padded 1x1 Conv -> PRelu -> Sigmoid, the shape of a U2-Net stage
    let xs = [1usize, 2, 7, 7];
    let x = rnd(98, 900);
    let w1 = rnd(4 * 2 * 3 * 3, 901);
    let b1 = rnd(4, 902);
    let w2 = rnd(3 * 2, 903);
    let slope = rnd(7, 904);
    let mb = Mb::new(13)
        .input("x", 1, &iv(&xs))
        .init("w1", &f32t(&[4, 2, 3, 3], &w1))
        .init("b1", &f32t(&[4], &b1))
        .init("sc", &f32t(&[4], &[1.0, 1.0, 2.0, 2.0]))
        .init("pads", &i64t(&[8], &[0, 0, 0, 0, 0, 0, 1, 1]))
        .init("w2", &f32t(&[3, 2, 1, 1], &w2))
        .init("slope", &f32t(&[7, 1, 1], &slope))
        .node("Conv", &["x", "w1", "b1"], &["c1"], &[A::Is("pads", vec![1, 1, 1, 1])])
        .node("Relu", &["c1"], &["r1"], &[])
        .node("MaxPool", &["r1"], &["p1"], &[A::Is("kernel_shape", vec![2, 2]), A::Is("strides", vec![2, 2]), A::I("ceil_mode", 1)])
        .node("Resize", &["p1", "", "sc"], &["u1"], &[A::S("mode", "linear")])
        .node("Pad", &["x", "pads"], &["pd"], &[])
        .node("Conv", &["pd", "w2"], &["c2"], &[])
        .node("Concat", &["u1", "c2"], &["cat"], &[A::I("axis", 1)])
        .node("PRelu", &["cat", "slope"], &["pr"], &[])
        .node("Sigmoid", &["pr"], &["y"], &[])
        .output("y");
    let out = build_run(mb, &[("x", f32t(&xs, &x))]);
    assert_eq!(out[0].shape, vec![1, 7, 8, 8]);
    // the composed reference
    let (c1, s1) = ref_conv(&x, xs, &w1, [4, 2, 3, 3], Some(&b1[..]), [1, 1], [1, 1], [1, 1, 1, 1], 1);
    let r1: Vec<f32> = c1.iter().map(|&v| (v.max(0.0)) as f32).collect();
    let (p1, _, sp) = ref_pool(&r1, s1, [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], true, false, false);
    assert_eq!(sp, [1, 4, 4, 4]);
    let p1f: Vec<f32> = p1.iter().map(|&v| v as f32).collect();
    let u1 = ref_resize(&p1f, sp, [8, 8], [2.0, 2.0], "half_pixel", true, "floor");
    let mut padded = vec![0f32; 2 * 8 * 8];
    for ch in 0..2 {
        for i in 0..7 {
            for j in 0..7 {
                padded[ch * 64 + i * 8 + j] = x[ch * 49 + i * 7 + j];
            }
        }
    }
    let (c2, _) = ref_conv(&padded, [1, 2, 8, 8], &w2, [3, 2, 1, 1], None, [1, 1], [1, 1], [0, 0, 0, 0], 1);
    let mut cat: Vec<f64> = u1.clone();
    cat.extend(c2.iter());
    let want: Vec<f64> = cat
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let ch = i / 64;
            let pv = if v > 0.0 { v } else { slope[ch] as f64 * v };
            1.0 / (1.0 + (-pv).exp())
        })
        .collect();
    close64(&fv(&out[0]), &want, 5e-4, "whole graph");
}

#[test]
fn a56_conv2d_a_super_resolution_graph_with_a_pixel_shuffle() {
    // the body of a Real-ESRGAN-like net: Conv 3x3 -> PRelu -> Conv 3x3 to 12 channels -> DepthToSpace(2, CRD) -> Add with a nearest x2 of the input
    let xs = [1usize, 3, 4, 5];
    let x = rnd(60, 950);
    let w1 = rnd(6 * 3 * 3 * 3, 951);
    let w2 = rnd(12 * 6 * 3 * 3, 952);
    let b2 = rnd(12, 953);
    let a1 = rnd(6, 954);
    let mb = Mb::new(13)
        .input("x", 1, &iv(&xs))
        .init("w1", &f32t(&[6, 3, 3, 3], &w1))
        .init("w2", &f32t(&[12, 6, 3, 3], &w2))
        .init("b2", &f32t(&[12], &b2))
        .init("a1", &f32t(&[6, 1, 1], &a1))
        .init("sc", &f32t(&[4], &[1.0, 1.0, 2.0, 2.0]))
        .node("Conv", &["x", "w1"], &["c1"], &[A::Is("pads", vec![1, 1, 1, 1])])
        .node("PRelu", &["c1", "a1"], &["p1"], &[])
        .node("Conv", &["p1", "w2", "b2"], &["c2"], &[A::Is("pads", vec![1, 1, 1, 1])])
        .node("DepthToSpace", &["c2"], &["d"], &[A::I("blocksize", 2), A::S("mode", "CRD")])
        .node("Resize", &["x", "", "sc"], &["up"], &[A::S("mode", "nearest"), A::S("coordinate_transformation_mode", "asymmetric"), A::S("nearest_mode", "floor")])
        .node("Add", &["d", "up"], &["y"], &[])
        .output("y");
    let out = build_run(mb, &[("x", f32t(&xs, &x))]);
    assert_eq!(out[0].shape, vec![1, 3, 8, 10]);
    let (c1, s1) = ref_conv(&x, xs, &w1, [6, 3, 3, 3], None, [1, 1], [1, 1], [1, 1, 1, 1], 1);
    let p1: Vec<f32> = c1.iter().enumerate().map(|(i, &v)| (if v > 0.0 { v } else { a1[i / 20] as f64 * v }) as f32).collect();
    let (c2, _) = ref_conv(&p1, s1, &w2, [12, 6, 3, 3], Some(&b2[..]),[1, 1], [1, 1], [1, 1, 1, 1], 1);
    let mut want = vec![0f64; 3 * 8 * 10];
    for co in 0..3usize {
        for oy in 0..8usize {
            for ox in 0..10usize {
                let (bh, bw, yy, xx) = (oy % 2, ox % 2, oy / 2, ox / 2);
                let ci = co * 4 + bh * 2 + bw;
                want[(co * 8 + oy) * 10 + ox] = c2[(ci * 4 + yy) * 5 + xx] + x[(co * 4 + yy) * 5 + xx] as f64;
            }
        }
    }
    close64(&fv(&out[0]), &want, 5e-4, "super-resolution graph");
}

// ------------------------------------------------------------------------------------------------ threads

#[test]
fn a56_conv2d_the_bits_do_not_depend_on_the_number_of_threads() {
    // Conv (groups, stride, bias), ConvTranspose, the pools, the resizes and the shuffle: one thread and four threads give the same bits
    let run_all = || -> Vec<Vec<f32>> {
        let x = rnd(2 * 8 * 13 * 17, 1000);
        let w = rnd(8 * 4 * 3 * 3, 1001);
        let b = rnd(8, 1002);
        let mut res = Vec::new();
        res.push(fv(&run1("Conv", 13, &[A::Is("pads", vec![1, 1, 1, 1]), A::Is("strides", vec![2, 1]), A::I("group", 2)], &[fo(&[2, 8, 13, 17], &x), fo(&[8, 4, 3, 3], &w), fo(&[8], &b)]).unwrap()));
        let wt = rnd(8 * 2 * 3 * 3, 1003);
        res.push(fv(&run1("ConvTranspose", 13, &[A::Is("strides", vec![2, 2]), A::Is("pads", vec![1, 1, 1, 1]), A::I("group", 4)], &[fo(&[2, 8, 13, 17], &x), fo(&[8, 2, 3, 3], &wt)]).unwrap()));
        res.push(fv(&run1("MaxPool", 12, &[A::Is("kernel_shape", vec![3, 3]), A::Is("strides", vec![2, 2]), A::Is("pads", vec![1, 1, 1, 1]), A::I("ceil_mode", 1)], &[fo(&[2, 8, 13, 17], &x)]).unwrap()));
        res.push(fv(&run1("AveragePool", 19, &[A::Is("kernel_shape", vec![3, 3]), A::Is("strides", vec![2, 2]), A::Is("pads", vec![1, 1, 1, 1])], &[fo(&[2, 8, 13, 17], &x)]).unwrap()));
        res.push(fv(&run1("Resize", 13, &[A::S("mode", "linear")], &[fo(&[2, 8, 13, 17], &x), None, scales_t(&[1.0, 1.0, 2.0, 2.0])]).unwrap()));
        res.push(fv(&run1("DepthToSpace", 13, &[A::I("blocksize", 2)], &[fo(&[2, 8, 13, 17], &x)]).unwrap()));
        res
    };
    let one = with_threads(1, run_all);
    let four = with_threads(4, run_all);
    for (i, (a, b)) in one.iter().zip(four.iter()).enumerate() {
        assert!(same_bits(a, b), "operator {i} differs between 1 and 4 threads");
    }
}

#[test]
fn a56_conv2d_the_kernel_is_exact_for_the_blocks() {
    // the same output element in a full block of 8 columns and in a tail column gives the same bits: shift the image by one column
    let h = 5usize;
    let w = 21usize;
    let wide = rnd(3 * h * (w + 1), 1100);
    let wt = rnd(5 * 3 * 3 * 3, 1101);
    // the crop of the first w columns and the crop of the last w columns of the same rows
    let mut left = Vec::new();
    let mut right = Vec::new();
    for r in 0..3 * h {
        left.extend_from_slice(&wide[r * (w + 1)..r * (w + 1) + w]);
        right.extend_from_slice(&wide[r * (w + 1) + 1..(r + 1) * (w + 1)]);
    }
    let yl = run1("Conv", 13, &[A::Is("pads", vec![1, 1, 1, 1])], &[fo(&[1, 3, h, w], &left), fo(&[5, 3, 3, 3], &wt)]).unwrap();
    let yr = run1("Conv", 13, &[A::Is("pads", vec![1, 1, 1, 1])], &[fo(&[1, 3, h, w], &right), fo(&[5, 3, 3, 3], &wt)]).unwrap();
    let (a, b) = (fv(&yl), fv(&yr));
    // column j of the right crop is column j + 1 of the left crop where the window does not touch the padding
    for ch in 0..5 {
        for i in 1..h - 1 {
            for j in 1..w - 2 {
                assert_eq!(b[(ch * h + i) * w + j].to_bits(), a[(ch * h + i) * w + j + 1].to_bits(), "channel {ch} row {i} column {j}");
            }
        }
    }
}

/// Speed of the 3x3 convolution of 64 to 64 channels on 256x256 (not run by default: `cargo test a56_conv2d_speed -- --ignored --nocapture`).
#[test]
#[ignore]
fn a56_conv2d_speed_64_to_64_on_256() {
    let x = rnd(64 * 256 * 256, 1200);
    let w = rnd(64 * 64 * 9, 1201);
    let b = rnd(64, 1202);
    for threads in [1usize, 2] {
        let t0 = std::time::Instant::now();
        let (y, _) = with_threads(threads, || super::conv2d::conv2d(&x, [1, 64, 256, 256], &w, [64, 64, 3, 3], Some(&b), [1, 1], [1, 1], [1, 1, 1, 1], 1).unwrap());
        let dt = t0.elapsed().as_secs_f64();
        let gmac = 64.0 * 64.0 * 9.0 * 256.0 * 256.0 / 1e9;
        println!("[a56 conv2d] 64->64 3x3 on 256x256, {threads} thread(s): {:.0} ms, {:.2} GMAC/s (first value {})", dt * 1000.0, gmac / dt, y[0]);
    }
}
