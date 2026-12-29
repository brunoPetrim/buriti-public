//! Tests of a70 on the interpreter: OneHot, Flatten, Size (values worked out by hand from the text of the operators), the blocked matrix
//! product and the strided ConvTranspose (strict equality with the plain loops), and the tensors kept in a second file.
//!
//! Planted defects (`BURITI_PLANT_A70_SEG=<n>`; run the family with the filter `a70_seg_`): `PLANTS` below. The ones from 8 on are caught by the
//! tests of `src/imgtools/` (`ben3_tests.rs`, `select_tests.rs`).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use super::conv2d;
use super::external::plain_name;
use super::mm_fast;
use super::ops_basic::mm_plain;
use super::ops_seg::flatten;
use super::session::Session;
use super::testkit::{f32t, i64t, put_bytes, put_str, put_varint, run1, varint, Mb, A};

pub(crate) const PLANTS: &[(u32, &str)] = &[
    (1, "OneHot: a negative index is not counted from the end"),
    (2, "OneHot: an index outside the range wraps around"),
    (3, "Flatten: the axis is ignored"),
    (4, "Size: the rank instead of the number of elements"),
    (5, "blocked MatMul: a block of the inner index starts again from zero"),
    (6, "external data: the offset is ignored"),
    (7, "external data: any path is accepted"),
    (8, "BEN3: the first mask instead of the best scored one"),
    (9, "BEN3: the mask is stretched to 0..1"),
    (10, "SAM: the picture is not normalised"),
    (11, "SAM: the points stay in pixels of the picture"),
    (12, "SAM: the labels are swapped"),
    (13, "SAM: the last suggestion instead of the best scored one"),
    (14, "SAM: the cut-out is inverted"),
    (15, "ConvTranspose: the padding is forgotten in the column phase"),
    (16, "Lanczos: the weights are not normalised"),
];

#[test]
fn a70_seg_every_plant_has_a_row() {
    let ids: Vec<u32> = PLANTS.iter().map(|p| p.0).collect();
    assert_eq!(ids, (1..=16).collect::<Vec<u32>>());
}

// ------------------------------------------------------------------------------------------------ OneHot, Flatten, Size

#[test]
fn a70_seg_one_hot_last_axis_and_the_shape_the_mask_decoder_uses() {
    // the node of the SAM 2.1 decoder: indices [1] = 1, depth 5 (a scalar), values int64 [0, 1]
    let o = run1("OneHot", 18, &[], &[Some(i64t(&[1], &[1])), Some(i64t(&[], &[5])), Some(i64t(&[2], &[0, 1]))]).unwrap();
    assert_eq!(o, i64t(&[1, 5], &[0, 1, 0, 0, 0]));
    // off and on are values, not 0 and 1; -1 is the last class; 3 and -4 are outside [-3, 2]: a row of `off`
    let o = run1("OneHot", 11, &[], &[Some(i64t(&[4], &[0, -1, 3, -4])), Some(i64t(&[1], &[3])), Some(f32t(&[2], &[-2.0, 7.0]))]).unwrap();
    assert_eq!(o, f32t(&[4, 3], &[7.0, -2.0, -2.0, -2.0, -2.0, 7.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]));
}

#[test]
fn a70_seg_one_hot_other_axes_and_float_indices() {
    // axis 0: the new axis comes first, result[class][position]
    let o = run1("OneHot", 11, &[A::I("axis", 0)], &[Some(f32t(&[3], &[2.0, 0.0, 1.0])), Some(f32t(&[1], &[3.0])), Some(i64t(&[2], &[0, 9]))]).unwrap();
    assert_eq!(o, i64t(&[3, 3], &[0, 9, 0, 0, 0, 9, 9, 0, 0]));
    // axis 1 of a [2, 2] input: result[row][class][column]
    let o = run1("OneHot", 11, &[A::I("axis", 1)], &[Some(i64t(&[2, 2], &[0, 1, 1, 1])), Some(i64t(&[1], &[2])), Some(i64t(&[2], &[0, 1]))]).unwrap();
    assert_eq!(o, i64t(&[2, 2, 2], &[1, 0, 0, 1, 0, 0, 1, 1]));
}

#[test]
fn a70_seg_one_hot_refuses_bad_arguments() {
    let idx = || Some(i64t(&[1], &[0]));
    for (depth, values, axis) in [
        (i64t(&[1], &[-1]), i64t(&[2], &[0, 1]), -1),
        (i64t(&[2], &[1, 1]), i64t(&[2], &[0, 1]), -1),
        (i64t(&[1], &[3]), i64t(&[3], &[0, 1, 2]), -1),
        (i64t(&[1], &[3]), i64t(&[2], &[0, 1]), 2),
        (f32t(&[1], &[2.5]), i64t(&[2], &[0, 1]), -1),
        (i64t(&[1], &[i64::MAX]), i64t(&[2], &[0, 1]), -1),
    ] {
        let e = run1("OneHot", 11, &[A::I("axis", axis)], &[idx(), Some(depth), Some(values)]).unwrap_err();
        assert!(e.starts_with("onnx:"), "{e}");
    }
}

#[test]
fn a70_seg_flatten_axes() {
    // the function itself: another file of the interpreter may answer the node of the same name first
    let v: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let x = f32t(&[2, 3, 4], &v);
    for (axis, want) in [(1, [2, 12]), (0, [1, 24]), (2, [6, 4]), (3, [24, 1]), (-1, [6, 4]), (-3, [1, 24])] {
        assert_eq!(flatten(&x, axis).unwrap(), f32t(&want, &v), "axis {axis}");
    }
    assert!(flatten(&x, 4).is_err() && flatten(&x, -4).is_err());
    assert_eq!(flatten(&i64t(&[], &[5]), 1).unwrap(), i64t(&[1, 1], &[5]));
    // and the node, with the axis BEN3 uses
    assert_eq!(run1("Flatten", 17, &[A::I("axis", 2)], &[Some(x)]).unwrap(), f32t(&[6, 4], &v));
}

#[test]
fn a70_seg_size_counts_the_elements() {
    assert_eq!(run1("Size", 17, &[], &[Some(f32t(&[2, 5], &[0.0; 10]))]).unwrap(), i64t(&[], &[10]));
    assert_eq!(run1("Size", 17, &[], &[Some(i64t(&[], &[3]))]).unwrap(), i64t(&[], &[1]));
    assert_eq!(run1("Size", 17, &[], &[Some(i64t(&[4, 0], &[]))]).unwrap(), i64t(&[], &[0]));
}

// ------------------------------------------------------------------------------------------------ the same bits, faster

/// Values with very different sizes, so that another order of the sum changes the bits.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let m = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            m * [1.0f32, 1000.0, 0.001, 30.0][(s & 3) as usize]
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a70_seg_matmul_blocked_gives_the_same_bits() {
    // sizes that leave every tail: rows not a multiple of 4, columns not a multiple of 16, inner sizes across the block of 256
    for (m, k, n) in [(4, 256, 256), (5, 257, 17), (67, 700, 33), (130, 64, 15), (9, 1, 40), (64, 513, 8), (1, 300, 20)] {
        let (a, b) = (noise(m * k, 3), noise(k * n, 5));
        let mut want = vec![0f32; m * n];
        mm_plain(&a, &b, &mut want, m, k, n);
        let mut got = vec![0f32; m * n];
        mm_fast::mm_blocked(&a, &b, &mut got, m, k, n);
        assert_eq!(bits(&got), bits(&want), "{m} x {k} x {n}");
    }
}

#[test]
fn a70_seg_matmul_node_takes_the_blocked_path_with_the_same_bits() {
    let (m, k, n) = (70, 300, 50);
    assert!(mm_fast::worth_it(m, k, n));
    let (a, b) = (noise(2 * m * k, 7), noise(k * n, 9));
    let o = run1("MatMul", 17, &[], &[Some(f32t(&[2, m, k], &a)), Some(f32t(&[k, n], &b))]).unwrap();
    let mut want = vec![0f32; 2 * m * n];
    for i in 0..2 {
        mm_plain(&a[i * m * k..(i + 1) * m * k], &b, &mut want[i * m * n..(i + 1) * m * n], m, k, n);
    }
    assert_eq!(o.shape, vec![2, m, n]);
    assert_eq!(bits(o.f32s().unwrap()), bits(&want));
}

/// The direct loop `conv_transpose2d` used before a70 for a column stride above 1 (one group).
#[allow(clippy::too_many_arguments)]
fn direct_transpose(x: &[f32], [c, h, wd]: [usize; 3], w: &[f32], [m, kh, kw]: [usize; 3], bias: &[f32], st: [usize; 2], dil: [usize; 2], pads: [usize; 2], [oh, ow]: [usize; 2]) -> Vec<f32> {
    let mut out = vec![0f32; m * oh * ow];
    for o in 0..m {
        let plane = &mut out[o * oh * ow..(o + 1) * oh * ow];
        plane.fill(bias[o]);
        for ci in 0..c {
            for ih in 0..h {
                for a in 0..kh {
                    let y = (ih * st[0] + a * dil[0]) as isize - pads[0] as isize;
                    if y < 0 || y >= oh as isize {
                        continue;
                    }
                    for b in 0..kw {
                        for iw in 0..wd {
                            let p = (iw * st[1] + b * dil[1]) as isize - pads[1] as isize;
                            if p >= 0 && p < ow as isize {
                                plane[y as usize * ow + p as usize] += w[((ci * m + o) * kh + a) * kw + b] * x[(ci * h + ih) * wd + iw];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn a70_seg_conv_transpose_strided_gives_the_same_bits() {
    // (kernel, stride, dilation, padding on every side, output padding): the shapes of BEN3 (4/4/0, 4/2/1, 2/2/0) and harder ones
    for (k, s, d, p, op) in [(4, 4, 1, 0, 0), (4, 2, 1, 1, 0), (2, 2, 1, 0, 0), (3, 2, 1, 1, 1), (3, 3, 2, 2, 0), (5, 3, 1, 1, 2), (2, 4, 1, 0, 0)] {
        let (c, m, h, wd) = (3, 2, 5, 7);
        let x = noise(c * h * wd, 11);
        let w = noise(c * m * k * k, 13);
        let bias = [0.25f32, -3.0];
        let (got, sh) = conv2d::conv_transpose2d(&x, [1, c, h, wd], &w, [c, m, k, k], Some(&bias), [s, s], [d, d], [p; 4], [op, op], 1).unwrap();
        let want = direct_transpose(&x, [c, h, wd], &w, [m, k, k], &bias, [s, s], [d, d], [p, p], [sh[2], sh[3]]);
        assert_eq!(bits(&got), bits(&want), "kernel {k} stride {s} dilation {d} padding {p}");
    }
}

#[test]
fn a70_seg_softmax_and_erf_on_large_tensors_equal_the_small_ones() {
    // the parallel path (many rows) must give what one row alone gives
    let (rows, dim) = (300, 256);
    let v: Vec<f32> = noise(rows * dim, 17).iter().map(|x| x * 0.01).collect();
    let all = run1("Softmax", 17, &[], &[Some(f32t(&[rows, dim], &v))]).unwrap();
    for r in [0, 1, 150, 299] {
        let one = run1("Softmax", 17, &[], &[Some(f32t(&[1, dim], &v[r * dim..(r + 1) * dim]))]).unwrap();
        assert_eq!(bits(&all.f32s().unwrap()[r * dim..(r + 1) * dim]), bits(one.f32s().unwrap()), "row {r}");
    }
    let mut x: Vec<f32> = (0..20_000).map(|i| (i as f32 - 10_000.0) * 0.0007).collect();
    x.extend([3.9999998, 4.0, -4.0, 5.9, f32::INFINITY, f32::NEG_INFINITY]);
    let e = run1("Erf", 17, &[], &[Some(f32t(&[x.len()], &x))]).unwrap();
    for (a, b) in x.iter().zip(e.f32s().unwrap()) {
        assert_eq!(b.to_bits(), (super::ops_tts::erf64(*a as f64) as f32).to_bits(), "erf({a})");
    }
}

// ------------------------------------------------------------------------------------------------ external data

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-a70-onnx-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// A `TensorProto` of float32 whose bytes live in `location`.
fn ext_tensor(name: &str, dims: &[u64], location: &str, offset: Option<u64>, length: Option<u64>) -> Vec<u8> {
    let mut o = Vec::new();
    let mut d = Vec::new();
    for &x in dims {
        varint(&mut d, x);
    }
    put_bytes(&mut o, 1, &d);
    put_varint(&mut o, 2, 1);
    put_str(&mut o, 8, name);
    let mut pair = |k: &str, v: &str| {
        let mut e = Vec::new();
        put_str(&mut e, 1, k);
        put_str(&mut e, 2, v);
        put_bytes(&mut o, 13, &e);
    };
    pair("location", location);
    if let Some(v) = offset {
        pair("offset", &v.to_string());
    }
    if let Some(v) = length {
        pair("length", &v.to_string());
    }
    put_varint(&mut o, 14, 1);
    o
}

fn model_with(t: Vec<u8>) -> Vec<u8> {
    Mb::new(17).init_bytes(t).input("x", 1, &[2]).node("Add", &["x", "w"], &["y"], &[]).output("y").build()
}

fn write_case(tag: &str, t: Vec<u8>) -> PathBuf {
    let dir = tmpdir(tag);
    let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("m.onnx_data"), data).unwrap();
    let p = dir.join("m.onnx");
    std::fs::write(&p, model_with(t)).unwrap();
    p
}

#[test]
fn a70_seg_external_data_is_read_from_the_folder_of_the_model() {
    // the second half of the data file: 3 and 4
    let p = write_case("ext", ext_tensor("w", &[2], "m.onnx_data", Some(8), Some(8)));
    let s = Session::load(&p).unwrap();
    let o = s.run(&[("x", f32t(&[2], &[10.0, 20.0]))], 0, &AtomicBool::new(false)).unwrap();
    assert_eq!(o[0].1, f32t(&[2], &[13.0, 24.0]));
    // no offset is 0, no length is what the shape needs
    let p = write_case("ext0", ext_tensor("w", &[2], "m.onnx_data", None, None));
    let o = Session::load(&p).unwrap().run(&[("x", f32t(&[2], &[10.0, 20.0]))], 0, &AtomicBool::new(false)).unwrap();
    assert_eq!(o[0].1, f32t(&[2], &[11.0, 22.0]));
    // the same bytes without a folder are refused
    let e = Session::from_bytes(&std::fs::read(&p).unwrap()).err().unwrap();
    assert!(e.contains("external"), "{e}");
}

#[test]
fn a70_seg_external_data_refuses_what_does_not_fit() {
    for (tag, t, want) in [
        ("past", ext_tensor("w", &[2], "m.onnx_data", Some(12), Some(8)), "shorter"),
        ("over", ext_tensor("w", &[2], "m.onnx_data", Some(u64::MAX), Some(8)), "shorter"),
        ("len", ext_tensor("w", &[2], "m.onnx_data", Some(0), Some(12)), "expected 8"),
        ("huge", ext_tensor("w", &[1 << 40], "m.onnx_data", Some(0), None), "1 GiB"),
        ("gone", ext_tensor("w", &[2], "other.bin", Some(0), Some(8)), "cannot read"),
    ] {
        let e = Session::load(&write_case(tag, t)).err().unwrap();
        assert!(e.contains(want), "{tag}: {e}");
    }
}

#[test]
fn a70_seg_external_data_stays_in_the_folder() {
    for bad in ["../m.onnx_data", "..", ".", "", "/etc/passwd", "a/b", "a\\b", "C:x", "\\\\server\\share\\f", "a\nb"] {
        assert!(!plain_name(bad), "{bad:?}");
    }
    assert!(plain_name("vision_encoder.onnx_data"));
    // the file exists, one folder up: still refused
    let p = write_case("inner", ext_tensor("w", &[2], "../m.onnx_data", Some(0), Some(8)));
    let sub = p.parent().unwrap().join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::copy(&p, sub.join("m.onnx")).unwrap();
    let e = Session::load(&sub.join("m.onnx")).err().unwrap();
    assert!(e.contains("in the folder"), "{e}");
}

// ------------------------------------------------------------------------------------------------ measurements (ignored)

/// `cargo test a70_seg_bench_matmul -- --ignored --nocapture`: the plain and the blocked product on the shapes of BEN3, best of 3.
#[test]
#[ignore = "a measurement, run it on a quiet machine"]
fn a70_seg_bench_matmul() {
    for (m, k, n) in [(4096, 768, 3072), (4096, 64, 4096), (4096, 768, 768)] {
        let (a, b) = (noise(m * k, 3), noise(k * n, 5));
        let mut best = [f64::MAX; 2];
        for _ in 0..3 {
            for (i, t) in best.iter_mut().enumerate() {
                let mut c = vec![0f32; m * n];
                let t0 = std::time::Instant::now();
                if i == 0 {
                    mm_plain(&a, &b, &mut c, m, k, n);
                } else {
                    mm_fast::mm_blocked(&a, &b, &mut c, m, k, n);
                }
                *t = t.min(t0.elapsed().as_secs_f64());
                assert!(c[0].is_finite());
            }
        }
        let g = (m * k * n) as f64 / 1e9;
        println!("{m} x {k} x {n}: plain {:.2} s ({:.1} GMAC/s), blocked {:.2} s ({:.1} GMAC/s)", best[0], g / best[0], best[1], g / best[1]);
    }
}
