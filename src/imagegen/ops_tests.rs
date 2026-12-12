//! Tests of `ops.rs` against naive f64 references. Planted bugs (`BURITI_PLANT_IG1=n`, see `plant`) make the matching test fail:
//! 1 conv padding, 2 conv bias skipped, 3 group-norm eps, 4 linear bias skipped, 5 upsample off by one, 6 attention q/k swapped.

use super::*;
use crate::imagegen::weights::WTensor;

pub(crate) fn rnd(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn close(got: &[f32], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0f64;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let e = (*g as f64 - w).abs() / (1.0 + w.abs());
        if !(e <= tol) {
            panic!("{what}: element {i}: got {g}, want {w} (relative error {e:.3e} > {tol:.0e})");
        }
        worst = worst.max(e);
    }
    let _ = worst;
}

fn t(shape: &[usize], seed: u64) -> Tensor {
    Tensor::new(shape.to_vec(), rnd(seed, shape.iter().product())).unwrap()
}

/// Weight in one of the three storage types; returns it and its exact f64 values (after the storage rounding).
fn wt(shape: &[usize], seed: u64, kind: u8) -> (WTensor<'static>, Vec<f64>) {
    let d = rnd(seed, shape.iter().product());
    let w = match kind {
        0 => WTensor::from_f32(shape, &d),
        1 => WTensor::from_f16(shape, &d),
        _ => WTensor::from_bf16(shape, &d),
    };
    let f = w.to_f32().iter().map(|v| *v as f64).collect();
    (w, f)
}

fn ref_gemm(a: &[f32], lda: usize, b: &[f32], ldb: usize, m: usize, k: usize, p: usize) -> Vec<f64> {
    let mut c = vec![0f64; m * p];
    for i in 0..m {
        for kk in 0..k {
            for j in 0..p {
                c[i * p + j] += a[i * lda + kk] as f64 * b[kk * ldb + j] as f64;
            }
        }
    }
    c
}

#[test]
fn gemm_matches_reference() {
    for (m, k, p) in [(1, 1, 1), (3, 5, 7), (4, 16, 16), (5, 300, 17), (9, 513, 40), (6, 8, 8), (33, 70, 23), (2, 260, 9), (1, 7, 100)] {
        let a = rnd(1 + m as u64, m * k);
        let b = rnd(7 + p as u64, k * p);
        let want = ref_gemm(&a, k, &b, p, m, k, p);
        let mut c = vec![f32::NAN; m * p];
        gemm_par(&a, k, &b, p, &mut c, p, m, k, p);
        close(&c, &want, 2e-5, &format!("gemm {m}x{k}x{p}"));
        // strided: B and C embedded in wider matrices
        let (ldb, ldc) = (p + 5, p + 3);
        let mut bw = vec![99f32; k * ldb];
        for kk in 0..k {
            bw[kk * ldb..kk * ldb + p].copy_from_slice(&b[kk * p..(kk + 1) * p]);
        }
        let mut cw = vec![-7f32; m * ldc];
        unsafe { gemm_serial(a.as_ptr(), k, bw.as_ptr(), ldb, cw.as_mut_ptr(), ldc, m, k, p) };
        for i in 0..m {
            close(&cw[i * ldc..i * ldc + p], &want[i * p..(i + 1) * p], 2e-5, "strided gemm");
            assert!(cw[i * ldc + p..(i + 1) * ldc].iter().all(|v| *v == -7.0), "gemm wrote outside its columns");
        }
    }
}

/// The scalar path (what ARM and old CPUs run) against the same reference.
#[test]
fn gemm_scalar_path_matches_reference() {
    for (m, k, p) in [(5, 300, 17), (9, 513, 40), (1, 7, 100)] {
        let a = rnd(3 + m as u64, m * k);
        let b = rnd(9 + p as u64, k * p);
        let want = ref_gemm(&a, k, &b, p, m, k, p);
        let mut c = vec![f32::NAN; m * p];
        unsafe { gemm_serial_impl::<false>(a.as_ptr(), k, b.as_ptr(), p, c.as_mut_ptr(), p, m, k, p) };
        close(&c, &want, 2e-5, "scalar gemm");
    }
}

fn ref_conv(x: &Tensor, w: &[f64], bias: Option<&[f64]>, cout: usize, k: usize, stride: usize, pad: usize) -> (Vec<usize>, Vec<f64>) {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let ho = (h + 2 * pad - k) / stride + 1;
    let wo = (wd + 2 * pad - k) / stride + 1;
    let mut out = vec![0f64; n * cout * ho * wo];
    for ni in 0..n {
        for co in 0..cout {
            for oy in 0..ho {
                for ox in 0..wo {
                    let mut s = bias.map(|b| b[co]).unwrap_or(0.0);
                    for ci in 0..cin {
                        for ky in 0..k {
                            for kx in 0..k {
                                let iy = (oy * stride + ky) as isize - pad as isize;
                                let ix = (ox * stride + kx) as isize - pad as isize;
                                if iy < 0 || ix < 0 || iy >= h as isize || ix >= wd as isize {
                                    continue;
                                }
                                s += x.data[((ni * cin + ci) * h + iy as usize) * wd + ix as usize] as f64 * w[((co * cin + ci) * k + ky) * k + kx];
                            }
                        }
                    }
                    out[((ni * cout + co) * ho + oy) * wo + ox] = s;
                }
            }
        }
    }
    (vec![n, cout, ho, wo], out)
}

#[test]
fn conv2d_matches_reference() {
    // (n, cin, h, w, cout, k, stride, pad)
    let cases = [
        (1, 3, 5, 7, 4, 3, 1, 1),
        (2, 5, 8, 8, 6, 3, 2, 1),
        (1, 4, 9, 9, 3, 1, 1, 0),
        (1, 2, 7, 5, 5, 3, 2, 0),
        (1, 1, 3, 3, 1, 3, 1, 1),
        (2, 6, 4, 11, 17, 3, 1, 1),
        (1, 3, 6, 6, 8, 1, 2, 0),
        (1, 8, 16, 16, 9, 3, 2, 1),
    ];
    for (i, &(n, cin, h, w, cout, k, stride, pad)) in cases.iter().enumerate() {
        for kind in 0..3u8 {
            let x = t(&[n, cin, h, w], 10 + i as u64);
            let (wtn, wf) = wt(&[cout, cin, k, k], 20 + i as u64, kind);
            let (bt, bf) = wt(&[cout], 30 + i as u64, 0);
            let (shape, want) = ref_conv(&x, &wf, Some(&bf), cout, k, stride, pad);
            let got = conv2d(&x, &wtn, Some(&bt), stride, pad).unwrap();
            assert_eq!(got.shape, shape, "case {i}");
            close(&got.data, &want, 1e-4, &format!("conv case {i} kind {kind}"));
            let (shape, want) = ref_conv(&x, &wf, None, cout, k, stride, pad);
            let got = conv2d(&x, &wtn, None, stride, pad).unwrap();
            assert_eq!(got.shape, shape);
            close(&got.data, &want, 1e-4, &format!("conv nobias case {i}"));
        }
    }
}

/// Large enough that the im2col matrix is split into several bands of rows.
#[test]
fn conv2d_banded_matches_reference() {
    let (cin, h, w, cout) = (64, 130, 130, 3);
    let x = t(&[1, cin, h, w], 77);
    let (wtn, wf) = wt(&[cout, cin, 3, 3], 78, 1);
    assert!(cin * 9 * w > MAX_COLS / 130, "the case must need more than one band");
    let (shape, want) = ref_conv(&x, &wf, None, cout, 3, 1, 1);
    let got = conv2d(&x, &wtn, None, 1, 1).unwrap();
    assert_eq!(got.shape, shape);
    close(&got.data, &want, 1e-4, "banded conv");
}

#[test]
fn conv2d_rejects_bad_shapes() {
    let x = t(&[1, 3, 4, 4], 1);
    let (w, _) = wt(&[2, 4, 3, 3], 2, 0);
    assert!(conv2d(&x, &w, None, 1, 1).is_err(), "channel mismatch");
    let (w, _) = wt(&[2, 3, 3, 3], 2, 0);
    let (b, _) = wt(&[5], 3, 0);
    assert!(conv2d(&x, &w, Some(&b), 1, 1).is_err(), "bias size");
    assert!(conv2d(&t(&[3, 4, 4], 1), &w, None, 1, 1).is_err(), "rank");
    assert!(conv2d(&x, &w, None, 0, 1).is_err(), "stride 0");
    let small = t(&[1, 3, 1, 1], 1);
    assert!(conv2d(&small, &w, None, 1, 0).is_err(), "smaller than the kernel");
}

fn ref_group_norm(x: &Tensor, groups: usize, g: &[f64], b: &[f64], eps: f64, silu: bool) -> Vec<f64> {
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let cg = c / groups;
    let mut out = vec![0f64; x.numel()];
    for ni in 0..n {
        for gi in 0..groups {
            let base = (ni * c + gi * cg) * h * w;
            let cnt = cg * h * w;
            let vals: Vec<f64> = x.data[base..base + cnt].iter().map(|v| *v as f64).collect();
            let mean = vals.iter().sum::<f64>() / cnt as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / cnt as f64;
            for cc in 0..cg {
                for p in 0..h * w {
                    let ch = gi * cg + cc;
                    let y = (vals[cc * h * w + p] - mean) / (var + eps).sqrt() * g[ch] + b[ch];
                    out[base + cc * h * w + p] = if silu { y / (1.0 + (-y).exp()) } else { y };
                }
            }
        }
    }
    out
}

#[test]
fn group_norm_matches_reference() {
    for (n, c, h, w, groups) in [(1, 4, 3, 3, 2), (2, 32, 5, 7, 32), (1, 6, 1, 1, 3), (1, 8, 16, 16, 1), (2, 12, 9, 9, 4)] {
        let mut x = t(&[n, c, h, w], 5);
        x.data.iter_mut().for_each(|v| *v = *v * 3.0 + 1.5);
        let (g, gf) = wt(&[c], 6, 0);
        let (b, bf) = wt(&[c], 7, 0);
        for silu in [false, true] {
            let want = ref_group_norm(&x, groups, &gf, &bf, 1e-6, silu);
            let got = group_norm(&x, groups, &g, &b, 1e-6, silu).unwrap();
            close(&got.data, &want, 2e-5, &format!("group_norm {c}/{groups} silu {silu}"));
        }
    }
    // a small variance makes eps matter: a wrong eps shows
    let mut x = t(&[1, 4, 4, 4], 8);
    x.data.iter_mut().for_each(|v| *v *= 1e-2);
    let (g, gf) = wt(&[4], 6, 0);
    let (b, bf) = wt(&[4], 7, 0);
    let want = ref_group_norm(&x, 2, &gf, &bf, 1e-5, false);
    close(&group_norm(&x, 2, &g, &b, 1e-5, false).unwrap().data, &want, 2e-5, "group_norm small variance");
    assert!(group_norm(&t(&[1, 6, 2, 2], 1), 4, &g, &b, 1e-5, false).is_err(), "6 channels in 4 groups must be rejected");
    assert!(group_norm(&t(&[1, 4, 2, 2], 1), 0, &g, &b, 1e-5, false).is_err());
}

#[test]
fn layer_norm_matches_reference() {
    let x = t(&[3, 7, 40], 11);
    let (g, gf) = wt(&[40], 12, 1);
    let (b, bf) = wt(&[40], 13, 2);
    let got = layer_norm(&x, &g, &b, 1e-5).unwrap();
    let mut want = vec![0f64; x.numel()];
    for r in 0..21 {
        let row: Vec<f64> = x.data[r * 40..(r + 1) * 40].iter().map(|v| *v as f64).collect();
        let mean = row.iter().sum::<f64>() / 40.0;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 40.0;
        for i in 0..40 {
            want[r * 40 + i] = (row[i] - mean) / (var + 1e-5).sqrt() * gf[i] + bf[i];
        }
    }
    close(&got.data, &want, 2e-5, "layer_norm");
}

#[test]
fn linear_matches_reference() {
    // (rows, in, out): out not a multiple of 64, rows beyond 1024 (row blocks), 3-D input
    for (shape, inn, out) in [(vec![1, 1, 7], 7, 5), (vec![2, 77, 40], 40, 130), (vec![1, 1200, 33], 33, 65), (vec![5, 300], 300, 64), (vec![1, 3, 256], 256, 1)] {
        for kind in 0..3u8 {
            let x = t(&shape, 40);
            let (w, wf) = wt(&[out, inn], 41, kind);
            let (b, bf) = wt(&[out], 42, 0);
            let rows = x.numel() / inn;
            let mut want = vec![0f64; rows * out];
            for r in 0..rows {
                for o in 0..out {
                    let mut s = bf[o];
                    for i in 0..inn {
                        s += x.data[r * inn + i] as f64 * wf[o * inn + i];
                    }
                    want[r * out + o] = s;
                }
            }
            let got = linear(&x, &w, Some(&b)).unwrap();
            let mut es = shape.clone();
            *es.last_mut().unwrap() = out;
            assert_eq!(got.shape, es);
            close(&got.data, &want, 1e-4, &format!("linear {shape:?} {out} kind {kind}"));
        }
    }
    let (w, _) = wt(&[4, 5], 1, 0);
    assert!(linear(&t(&[2, 6], 1), &w, None).is_err());
}

fn erf_ref(x: f64) -> f64 {
    let ax = x.abs();
    if ax > 5.0 {
        return x.signum();
    }
    if ax < 3.5 {
        let mut sum = 0.0;
        let mut term = ax; // x^(2n+1) / n!
        for n in 0..200 {
            sum += (if n % 2 == 0 { 1.0 } else { -1.0 }) * term / (2 * n + 1) as f64;
            term *= ax * ax / (n + 1) as f64;
        }
        return x.signum() * 2.0 / std::f64::consts::PI.sqrt() * sum;
    }
    x.signum() * (1.0 - (-ax * ax).exp() / (ax * std::f64::consts::PI.sqrt()))
}

#[test]
fn activations_match_reference() {
    let base = Tensor::new(vec![1, 1, 41], (0..41).map(|i| (i as f32 - 20.0) * 0.4).collect()).unwrap();
    let mut a = base.clone();
    silu_inplace(&mut a);
    let want: Vec<f64> = base.data.iter().map(|v| *v as f64 / (1.0 + (-*v as f64).exp())).collect();
    close(&a.data, &want, 1e-6, "silu");
    let mut a = base.clone();
    gelu_inplace(&mut a);
    let want: Vec<f64> = base.data.iter().map(|v| *v as f64 * 0.5 * (1.0 + erf_ref(*v as f64 / 2f64.sqrt()))).collect();
    close(&a.data, &want, 5e-7, "gelu");
    let mut a = base.clone();
    quick_gelu_inplace(&mut a);
    let want: Vec<f64> = base.data.iter().map(|v| *v as f64 / (1.0 + (-1.702 * *v as f64).exp())).collect();
    close(&a.data, &want, 1e-6, "quick_gelu");
    let mut s = t(&[3, 5, 11], 4);
    s.data.iter_mut().for_each(|v| *v *= 20.0);
    let orig = s.clone();
    softmax_last(&mut s);
    for r in 0..15 {
        let row: Vec<f64> = orig.data[r * 11..(r + 1) * 11].iter().map(|v| *v as f64).collect();
        let m = row.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = row.iter().map(|v| (v - m).exp()).sum();
        let want: Vec<f64> = row.iter().map(|v| (v - m).exp() / z).collect();
        close(&s.data[r * 11..(r + 1) * 11], &want, 1e-6, "softmax");
    }
}

#[test]
fn shape_ops() {
    let x = t(&[2, 3, 4, 5], 3);
    let u = upsample_nearest_2x(&x).unwrap();
    assert_eq!(u.shape, vec![2, 3, 8, 10]);
    for ni in 0..2 {
        for c in 0..3 {
            for y in 0..8 {
                for xx in 0..10 {
                    assert_eq!(u.data[((ni * 3 + c) * 8 + y) * 10 + xx], x.data[((ni * 3 + c) * 4 + y / 2) * 5 + xx / 2], "upsample at {ni} {c} {y} {xx}");
                }
            }
        }
    }
    let a = t(&[2, 2, 3, 3], 1);
    let b = t(&[2, 3, 3, 3], 2);
    let c = concat_channels(&a, &b).unwrap();
    assert_eq!(c.shape, vec![2, 5, 3, 3]);
    assert_eq!(&c.data[..18], &a.data[..18]);
    assert_eq!(&c.data[18..45], &b.data[..27]);
    assert_eq!(&c.data[45..63], &a.data[18..36]);
    assert!(concat_channels(&a, &t(&[2, 3, 3, 4], 2)).is_err());
    let s = add(&a, &a).unwrap();
    assert!(s.data.iter().zip(&a.data).all(|(p, q)| *p == 2.0 * q));
    assert!(add(&a, &b).is_err());
    let tok = nchw_to_tokens(&x).unwrap();
    assert_eq!(tok.shape, vec![2, 20, 3]);
    assert_eq!(tok.data[(1 * 20 + 7) * 3 + 2], x.data[((1 * 3 + 2) * 4 + 1) * 5 + 2]);
    let back = tokens_to_nchw(&tok, 4, 5).unwrap();
    assert_eq!(back.data, x.data);
    assert!(tokens_to_nchw(&tok, 3, 5).is_err());
}

fn ref_attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, causal: bool) -> Vec<f64> {
    let (b, tq, c) = (q.shape[0], q.shape[1], q.shape[2]);
    let tk = k.shape[1];
    let dh = c / heads;
    let mut out = vec![0f64; b * tq * c];
    for bi in 0..b {
        for h in 0..heads {
            for i in 0..tq {
                let mut sc = vec![f64::NEG_INFINITY; tk];
                for j in 0..tk {
                    if causal && j > i {
                        continue;
                    }
                    let mut s = 0.0;
                    for d in 0..dh {
                        s += q.data[(bi * tq + i) * c + h * dh + d] as f64 * k.data[(bi * tk + j) * c + h * dh + d] as f64;
                    }
                    sc[j] = s / (dh as f64).sqrt();
                }
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| if *s == f64::NEG_INFINITY { 0.0 } else { (s - m).exp() }).collect();
                let z: f64 = e.iter().sum();
                for d in 0..dh {
                    let mut o = 0.0;
                    for j in 0..tk {
                        o += e[j] / z * v.data[(bi * tk + j) * c + h * dh + d] as f64;
                    }
                    out[(bi * tq + i) * c + h * dh + d] = o;
                }
            }
        }
    }
    out
}

#[test]
fn attention_matches_reference() {
    // (b, tq, tk, heads, dh, causal): self attention beyond one 64-row block, cross attention (77 keys), dh 40 and 64, causal
    for (b, tq, tk, heads, dh, causal) in [(1, 70, 70, 2, 40, false), (2, 17, 77, 3, 8, false), (1, 77, 77, 4, 16, true), (1, 130, 130, 1, 64, false), (1, 1, 1, 1, 8, false), (2, 9, 9, 2, 5, true)] {
        let c = heads * dh;
        let q = t(&[b, tq, c], 50);
        let k = t(&[b, tk, c], 51);
        let v = t(&[b, tk, c], 52);
        let want = ref_attention(&q, &k, &v, heads, causal);
        let got = attention(&q, &k, &v, heads, causal).unwrap();
        assert_eq!(got.shape, vec![b, tq, c]);
        close(&got.data, &want, 1e-4, &format!("attention b{b} tq{tq} tk{tk} h{heads} dh{dh} causal {causal}"));
    }
    let q = t(&[1, 4, 6], 1);
    assert!(attention(&q, &q, &q, 4, false).is_err(), "6 channels in 4 heads");
    assert!(attention(&q, &t(&[1, 5, 6], 1), &t(&[1, 5, 6], 1), 2, true).is_err(), "causal with tq != tk");
}

/// A softmax that attends everywhere must give the mean of the values for equal scores (a sanity check of the tiling).
#[test]
fn attention_uniform_scores_average_the_values() {
    let (tq, tk, c) = (130, 200, 8);
    let q = Tensor::zeros(&[1, tq, c]);
    let k = t(&[1, tk, c], 1);
    let v = t(&[1, tk, c], 2);
    let got = attention(&q, &k, &v, 1, false).unwrap();
    for d in 0..c {
        let mean: f64 = (0..tk).map(|j| v.data[j * c + d] as f64).sum::<f64>() / tk as f64;
        for i in [0, 63, 64, 129] {
            assert!((got.data[i * c + d] as f64 - mean).abs() < 1e-5);
        }
    }
}

#[test]
fn channel_bias_scale_and_geglu() {
    let mut x = t(&[2, 3, 2, 4], 1);
    let orig = x.clone();
    let v = t(&[2, 3], 2);
    add_channel_bias(&mut x, &v).unwrap();
    for i in 0..48 {
        assert_eq!(x.data[i], orig.data[i] + v.data[i / 8]);
    }
    assert!(add_channel_bias(&mut x, &t(&[3, 2], 2)).is_err());
    scale_inplace(&mut x, 0.5);
    assert_eq!(x.data[5], (orig.data[5] + v.data[0]) * 0.5);
    let g = t(&[3, 5, 12], 9);
    let y = geglu(&g).unwrap();
    assert_eq!(y.shape, vec![3, 5, 6]);
    for r in 0..15 {
        for i in 0..6 {
            let gate = g.data[r * 12 + 6 + i] as f64;
            let want = g.data[r * 12 + i] as f64 * gate * 0.5 * (1.0 + erf_ref(gate / 2f64.sqrt()));
            assert!((y.data[r * 6 + i] as f64 - want).abs() < 1e-6, "geglu row {r} col {i}");
        }
    }
    assert!(geglu(&t(&[2, 5], 1)).is_err());
}
