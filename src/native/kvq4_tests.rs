//! Tests of the 4-bit KV cache (`kvq4.rs`): the block format, the rotation, the attention against a naive f64 reference, and the
//! kernels against each other bit for bit. The model-level tests are in `new_arch_tests.rs` (`mod kv_q4`).

use super::*;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn values(b: &Q4Blk) -> Vec<f64> {
    let d = f16_to_f32(b.d) as f64;
    b.codes().iter().map(|&c| d * c as f64).collect()
}

/// `H x` with the matrix written out (`ggml_gen_hadamard`: entry (i, j) is negative when i and j share an odd number of bits).
fn by_matrix(x: &[f64], n: usize) -> Vec<f64> {
    let mut o = Vec::with_capacity(x.len());
    for row in x.chunks(n) {
        for i in 0..n {
            o.push(row.iter().enumerate().map(|(j, v)| if (i & j).count_ones() % 2 == 0 { *v } else { -*v }).sum::<f64>() / (n as f64).sqrt());
        }
    }
    o
}

#[test]
fn a70_kvq4_block_format() {
    assert_eq!(BLOCK_BYTES, 18);
    // -8..=7 in the first half, 7..=-8 in the second: a scale of 1 and every code once in each half
    let x: Vec<f32> = (0..32).map(|i| if i < 16 { i as f32 - 8.0 } else { 23.0 - i as f32 }).collect();
    let mut b = [Q4Blk::ZERO];
    quantize_row(&x, &mut b);
    assert_eq!(b[0].d, f32_to_f16(1.0));
    let want: Vec<u8> = (0..16u8).map(|k| k | ((15 - k) << 4)).collect();
    assert_eq!(b[0].q.to_vec(), want, "value i in the low half of byte i, value 16 + i in the high half");
    assert_eq!(values(&b[0]), x.iter().map(|&v| v as f64).collect::<Vec<_>>());
    // the largest value is exact whatever its sign
    for peak in [8.0f32, -8.0] {
        let mut x = [0f32; 32];
        (x[3], x[20]) = (peak, -peak / 2.0);
        quantize_row(&x, &mut b);
        let y = values(&b[0]);
        assert_eq!((y[3], y[20]), (peak as f64, -peak as f64 / 2.0));
        assert!(y.iter().enumerate().all(|(i, v)| i == 3 || i == 20 || *v == 0.0));
    }
    // zeros and values too small for the f16 scale
    for v in [0.0f32, 1e-8] {
        quantize_row(&[v; 32], &mut b);
        assert_eq!(b[0], Q4Blk::ZERO);
    }
    assert!(values(&Q4Blk::ZERO).iter().all(|v| *v == 0.0));
}

/// Half a step of error, or one whole step for the values clipped at the side opposite to the largest one.
#[test]
fn a70_kvq4_round_trip_error() {
    let mut s = 5u64;
    for scale in [1e-3f32, 1.0, 40.0, 3000.0, 100000.0] {
        let x: Vec<f32> = (0..512).map(|_| lcg(&mut s) * scale).collect();
        let mut blks = vec![Q4Blk::ZERO; 16];
        quantize_row(&x, &mut blks);
        for (b, xs) in blks.iter().zip(x.chunks(QB)) {
            let d = f16_to_f32(b.d) as f64;
            for ((a, c), code) in xs.iter().zip(values(b)).zip(b.codes()) {
                let limit = if code == 7 { 1.01 } else { 0.51 };
                assert!((*a as f64 - c).abs() <= limit * d.abs(), "scale {scale}: {a} became {c} (step {d})");
            }
        }
    }
}

#[test]
fn a70_kvq4_rotation_is_the_hadamard_matrix() {
    for (hd, k) in [(64usize, 64usize), (128, 128), (192, 64), (256, 256), (384, 128), (512, 512)] {
        assert!(can_rotate(hd));
        assert_eq!(rot_k(hd), k, "head size {hd}");
    }
    assert!(!can_rotate(0) && !can_rotate(32) && !can_rotate(96) && !can_rotate(80));
    let mut s = 7u64;
    for n in [64usize, 128, 256] {
        let x: Vec<f32> = (0..2 * n).map(|_| lcg(&mut s)).collect();
        let y: Vec<f32> = (0..2 * n).map(|_| lcg(&mut s)).collect();
        let (mut hx, mut hy) = (x.clone(), y.clone());
        rotate(&mut hx, n);
        rotate(&mut hy, n);
        let want = by_matrix(&x.iter().map(|&v| v as f64).collect::<Vec<_>>(), n);
        assert!(hx.iter().zip(&want).all(|(a, b)| (*a as f64 - b).abs() < 1e-5), "n = {n}");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>();
        assert!((dot(&x, &y) - dot(&hx, &hy)).abs() < 1e-4, "the dot product is kept");
        rotate(&mut hx, n);
        assert!(hx.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-5), "H H = I");
    }
}

/// Why the rotation exists: one large value among small ones wipes them out without it.
#[test]
fn a70_kvq4_rotation_protects_the_small_values_next_to_a_large_one() {
    let mut s = 11u64;
    let (mut plain, mut turned) = (0f64, 0f64);
    for at in 0..64 {
        let mut x: Vec<f32> = (0..64).map(|_| 4.0 * lcg(&mut s)).collect();
        x[at] = 50.0;
        let err = |y: &[f64]| y.iter().zip(&x).map(|(a, b)| (a - *b as f64).powi(2)).sum::<f64>();
        let mut b = [Q4Blk::ZERO; 2];
        quantize_row(&x, &mut b);
        plain += err(&b.iter().flat_map(values).collect::<Vec<_>>());
        let mut r = x.clone();
        rotate(&mut r, 64);
        quantize_row(&r, &mut b);
        turned += err(&by_matrix(&b.iter().flat_map(values).collect::<Vec<_>>(), 64));
    }
    eprintln!("squared error with one large value: plain {plain:.0}, rotated {turned:.0}");
    assert!(turned < 0.5 * plain);
}

struct Case {
    group: usize,
    hd: usize,
    pos: usize,
    n_kv: usize,
    g: usize,
    cap: f32,
}

const CASES: [Case; 10] = [
    Case { group: 4, hd: 64, pos: 37, n_kv: 2, g: 1, cap: 0.0 },
    Case { group: 7, hd: 64, pos: 100, n_kv: 3, g: 2, cap: 0.0 },
    Case { group: 2, hd: 128, pos: 20, n_kv: 2, g: 0, cap: 3.0 },
    Case { group: 6, hd: 32, pos: 0, n_kv: 1, g: 0, cap: 0.0 },
    Case { group: 1, hd: 96, pos: 70, n_kv: 2, g: 1, cap: 0.0 },
    Case { group: 3, hd: 256, pos: 2, n_kv: 1, g: 0, cap: 0.0 },
    Case { group: 1, hd: 256, pos: 41, n_kv: 2, g: 1, cap: 2.0 },
    Case { group: 5, hd: 128, pos: 3, n_kv: 2, g: 1, cap: 0.0 },
    Case { group: 2, hd: 64, pos: 4, n_kv: 4, g: 3, cap: 0.0 },
    Case { group: 1, hd: 192, pos: 33, n_kv: 2, g: 1, cap: 0.0 },
];

/// Attention in f64 over the rows of one head (`np` rows of `hd` values).
fn naive(q: &[f32], k: &[f64], v: &[f64], group: usize, hd: usize, scale: f64, cap: f64) -> Vec<f64> {
    let mut out = Vec::new();
    for qj in q.chunks(hd).take(group) {
        let mut p: Vec<f64> = k.chunks(hd).map(|r| scale * r.iter().zip(qj).map(|(a, b)| a * *b as f64).sum::<f64>()).collect();
        if cap > 0.0 {
            p.iter_mut().for_each(|x| *x = cap * (*x / cap).tanh());
        }
        let m = p.iter().cloned().fold(f64::MIN, f64::max);
        p.iter_mut().for_each(|x| *x = (*x - m).exp());
        let z: f64 = p.iter().sum();
        for d in 0..hd {
            out.push(p.iter().zip(v.chunks(hd)).map(|(w, r)| w / z * r[d]).sum());
        }
    }
    out
}

/// With and without the rotation the attention is that of the stored values (turned back by the written-out matrix); the only other
/// difference is the 8-bit query.
#[test]
fn a70_kvq4_attention_equals_the_reference_on_the_stored_values() {
    let mut s = 9u64;
    for c in &CASES {
        for rot in [false, true] {
            if rot && !can_rotate(c.hd) {
                continue;
            }
            let (hd, kv_dim, np) = (c.hd, c.n_kv * c.hd, c.pos + 1);
            let nb = kv_dim / QB;
            let (mut kc, mut vc) = (vec![Q4Blk::ZERO; np * nb], vec![Q4Blk::ZERO; np * nb]);
            for t in 0..np {
                let mut k: Vec<f32> = (0..kv_dim).map(|_| lcg(&mut s) * 2.0).collect();
                let mut v: Vec<f32> = (0..kv_dim).map(|_| lcg(&mut s)).collect();
                store(&mut k, &mut v, &mut kc, &mut vc, t, hd, rot);
            }
            let head = |c4: &[Q4Blk], n: usize| -> Vec<f64> {
                let mut o = Vec::new();
                for t in 0..np {
                    let r: Vec<f64> = c4[t * nb + c.g * hd / QB..][..hd / QB].iter().flat_map(values).collect();
                    o.extend(if rot { by_matrix(&r, n) } else { r });
                }
                o
            };
            let (k, v) = (head(&kc, rot_k(hd)), head(&vc, 64));
            let q: Vec<f32> = (0..c.group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let want = naive(&q, &k, &v, c.group, hd, scale as f64, c.cap as f64);
            let (mut sc, mut out) = (vec![0f32; c.group * np], vec![0f32; c.group * hd]);
            attend(&q, &kc, &vc, c.pos, c.g, c.group, hd, kv_dim, scale, c.cap, rot, &mut sc, &mut out);
            for (i, (a, b)) in out.iter().zip(&want).enumerate() {
                assert!((*a as f64 - b).abs() <= 0.02, "group {} hd {hd} pos {} rot {rot}, value {i}: {a} instead of {b}", c.group, c.pos);
            }
        }
    }
}

/// With one position the answer is the row of V itself, within the error of 4 bits: the rotation of `store` and the one of `attend`
/// belong together for every head size.
#[test]
fn a70_kvq4_one_position_gives_v_back() {
    let mut s = 13u64;
    for hd in [32usize, 64, 128, 192, 256] {
        for rot in [false, true] {
            if rot && !can_rotate(hd) {
                continue;
            }
            let mut k: Vec<f32> = (0..hd).map(|_| lcg(&mut s)).collect();
            let v: Vec<f32> = (0..hd).map(|_| lcg(&mut s)).collect();
            let (mut kc, mut vc) = (vec![Q4Blk::ZERO; hd / QB], vec![Q4Blk::ZERO; hd / QB]);
            store(&mut k, &mut v.clone(), &mut kc, &mut vc, 0, hd, rot);
            let (mut sc, mut out) = (vec![0f32; 1], vec![0f32; hd]);
            attend(&vec![0.5; hd], &kc, &vc, 0, 0, 1, hd, hd, 0.1, 0.0, rot, &mut sc, &mut out);
            assert!((sc[0] - 1.0).abs() < 1e-5);
            let rms = (out.iter().zip(&v).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / hd as f32).sqrt();
            assert!(rms < 0.12, "hd {hd} rot {rot}: error {rms} on values of about 0.58");
        }
    }
}

type Kernel = dyn Fn(&[QBlk], &[Q4Blk], &[Q4Blk], &Case, &mut [f32], &mut [f32]);

/// Every case through `f` and through the generic code: the first difference, if any.
fn against_generic(f: &Kernel) -> Result<(), String> {
    for (i, c) in CASES.iter().enumerate() {
        let (q, kc, vc) = sample(c.group, c.hd, c.pos, c.n_kv, 40 + i as u64);
        let (np, kv_dim, scale) = (c.pos + 1, c.n_kv * c.hd, 1.0 / (c.hd as f32).sqrt());
        let (mut s1, mut s2) = (vec![0f32; c.group * np], vec![0f32; c.group * np]);
        // the kernels must not depend on what the output held
        let (mut o1, mut o2) = (vec![7f32; c.group * c.hd], vec![0f32; c.group * c.hd]);
        f(&q, &kc, &vc, c, &mut s1, &mut o1);
        attend_generic(&q, &kc, &vc, c.pos, c.g, c.group, c.hd, kv_dim, scale, c.cap, &mut s2, &mut o2);
        assert!(o2.iter().all(|x| x.is_finite()) && o2.iter().any(|x| *x != 0.0));
        if s1.iter().zip(&s2).chain(o1.iter().zip(&o2)).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(format!("group {} hd {} pos {} differs from the generic code", c.group, c.hd, c.pos));
        }
    }
    Ok(())
}

/// The kernel this processor uses (AVX2 on x86, NEON on ARM64) gives the bits of the generic code.
#[test]
fn a70_kvq4_the_kernel_in_use_equals_the_generic_code_bit_for_bit() {
    against_generic(&|q, kc, vc, c, s, o| attend_blocks(q, kc, vc, c.pos, c.g, c.group, c.hd, c.n_kv * c.hd, 1.0 / (c.hd as f32).sqrt(), c.cap, s, o)).unwrap();
}

/// The NEON kernel, emulated on x86 and real on ARM64.
#[test]
fn a70_kvq4_neon_equals_the_generic_code_bit_for_bit() {
    // SAFETY: NEON is part of ARMv8; elsewhere the instructions are emulated.
    against_generic(&|q, kc, vc, c, s, o| unsafe { neon_attn_q4::attend_neon(q, kc, vc, c.pos, c.g, c.group, c.hd, c.n_kv * c.hd, 1.0 / (c.hd as f32).sqrt(), c.cap, s, o) }).unwrap();
    assert!(neon_attn_q4::self_test());
}

#[test]
fn a70_kvq4_query_codes() {
    let mut s = 3u64;
    let x: Vec<f32> = (0..96).map(|i| if i < 64 { lcg(&mut s) * 5.0 } else { 0.0 }).collect();
    let mut b = vec![QBlk::ZERO; 3];
    quantize_query(&x, &mut b);
    for (q, xs) in b.iter().zip(x.chunks(QB)) {
        assert_eq!(q.sum, q.q.iter().map(|&v| v as i32).sum::<i32>());
        assert!(q.q.iter().zip(xs).all(|(&c, v)| (c as f32 * q.d - v).abs() <= 0.5001 * q.d));
    }
    assert!(b[0].q.iter().any(|&c| c == 127 || c == -127) && b[2].d == 0.0);
}

#[test]
fn a70_kvq4_kinds() {
    assert_eq!((KvKind::parse("q8_0"), KvKind::parse(""), KvKind::parse("q4_1")), (KvKind::Q8, KvKind::F16, KvKind::F16));
    assert!(matches!(KvKind::parse(" Q4_0 "), KvKind::Q4 { .. }));
    let all = [KvKind::F16, KvKind::Q8, KvKind::Q4 { rot: false }, KvKind::Q4 { rot: true }];
    assert_eq!(all.map(|k| k.name()), ["f16", "q8_0", "q4_0", "q4_0"]);
    assert_eq!(all.map(|k| k.plan_bytes(64 * 1000)), [64_000, 34_000, 18_000, 18_000]);
    // a saved state of one kind must never be read as another one: all four names differ
    for (i, a) in all.iter().enumerate() {
        assert!(all[i + 1..].iter().all(|b| a.tag() != b.tag()), "{a:?} shares its name");
    }
}

/// Speed of the attention with each cache type, interleaved, best of 7 x 3 (one thread, one KV head group).
/// `<test exe> a70_kvq4_attention_bench --ignored --nocapture --test-threads=1` (cold machine, nothing else running)
#[test]
#[ignore]
fn a70_kvq4_attention_bench() {
    use crate::native::kvq8::{self, Q8Blk};
    use crate::native::vmath::{attend_group_capped, attend_group_q8_capped};
    let (group, n_kv, g) = (4usize, 2usize, 1usize);
    let mut s = 91u64;
    for hd in [64usize, 128] {
        let kv_dim = n_kv * hd;
        for np in [512usize, 2048, 8192] {
            let pos = np - 1;
            let kx: Vec<f32> = (0..np * kv_dim).map(|_| lcg(&mut s) * 2.0).collect();
            let vx: Vec<f32> = (0..np * kv_dim).map(|_| lcg(&mut s)).collect();
            let kc: Vec<u16> = kx.iter().map(|&v| f32_to_f16(v)).collect();
            let vc: Vec<u16> = vx.iter().map(|&v| f32_to_f16(v)).collect();
            let n = np * kv_dim / QB;
            let (mut k8, mut v8) = (vec![Q8Blk::ZERO; n], vec![Q8Blk::ZERO; n]);
            kvq8::quantize_row(&kx, &mut k8);
            kvq8::quantize_row(&vx, &mut v8);
            let (mut k4, mut v4) = (vec![Q4Blk::ZERO; n], vec![Q4Blk::ZERO; n]);
            quantize_row(&kx, &mut k4);
            quantize_row(&vx, &mut v4);
            let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let (mut sc, mut o) = (vec![0f32; group * np], vec![0f32; group * hd]);
            let reps = (50_000_000 / (np * hd)).max(5);
            let time = |f: &mut dyn FnMut()| {
                (0..7)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        for _ in 0..reps {
                            f();
                        }
                        t.elapsed().as_secs_f64() / reps as f64
                    })
                    .fold(f64::MAX, f64::min)
            };
            let mut best = [f64::MAX; 4];
            for _ in 0..3 {
                best[0] = best[0].min(time(&mut || attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o)));
                best[1] = best[1].min(time(&mut || attend_group_q8_capped(&q, &k8, &v8, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o)));
                best[2] = best[2].min(time(&mut || attend(&q, &k4, &v4, pos, g, group, hd, kv_dim, scale, 0.0, false, &mut sc, &mut o)));
                best[3] = best[3].min(time(&mut || attend(&q, &k4, &v4, pos, g, group, hd, kv_dim, scale, 0.0, true, &mut sc, &mut o)));
            }
            eprintln!("hd={hd:>3} np={np:>5}: f16 {:.1} us, q8_0 {:.1} us, q4_0 {:.1} us, q4_0 rotated {:.1} us", best[0] * 1e6, best[1] * 1e6, best[2] * 1e6, best[3] * 1e6);
        }
    }
}
