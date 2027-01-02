//! Tests of the VNNI kernels of the IQ formats (`repack_iq_vnni.rs`, round a77). Every test runs the EMULATED kernels (the same kernel
//! code with `vpdpbusd` / `vpdpwssd` in plain Rust; 256 bits and the 512-bit form over pairs of AVX2 registers), so it runs on any AVX2
//! machine; on a processor with AVX-VNNI or AVX-512 VNNI the real kernels are compared as well and the test says which.
//!
//! Planted defects `BURITI_PLANT_A77_IQV`: 1 (scale of another group), 2 (correction taken off twice) and 3 (the 512-bit form swaps its
//! halves) are caught by `a77_iqv_every_kernel_equals_the_avx2_kernel_and_the_plain_kernel` (2 and 3 also by the test of the extremes);
//! 4 (the self-test accepts anything) by `a77_iqv_the_self_test_accepts_the_kernels_and_rejects_a_broken_one`; 5 (a kernel without the
//! check of the processor) by `a77_iqv_without_the_instructions_the_avx2_kernel_runs`. None of them needs a processor with VNNI.
use super::*;
use crate::native::{quant_ik::dot_reference, repack::Repacked, repack_iq::fix_scales};
use std::arch::x86_64::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Can this process build an IQ `Repacked` at all (AVX2, FMA, F16C, and the generic path not forced)?
fn cpu_ok() -> bool {
    crate::native::quant_ik::has_avx2()
}

/// The real kernels this processor can run (without looking at the switches).
fn real_kernels() -> Vec<IqVnni> {
    let mut v = Vec::new();
    if !cpu_ok() {
        return v;
    }
    if std::is_x86_feature_detected!("avxvnni") {
        v.push(IqVnni::Vex);
    }
    if std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl") {
        v.push(IqVnni::Evex);
    }
    if crate::native::x512::detect() {
        v.push(IqVnni::Z512);
    }
    v
}

/// The emulated kernels and the real ones of this processor; one line says which real ones ran.
fn kernels(test: &str) -> Vec<IqVnni> {
    let real = real_kernels();
    if real.is_empty() {
        println!("a77_iqv {test}: this processor has no VNNI; only the emulated kernels were compared");
    } else {
        println!("a77_iqv {test}: the real kernels were compared too: {real:?}");
    }
    [IqVnni::Emu, IqVnni::EmuZ].into_iter().chain(real).collect()
}

/// Runs `f` with the kernel given (`None` = a processor without the instructions: the AVX2 kernel).
fn with<T>(v: Option<IqVnni>, f: impl FnOnce() -> T) -> T {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(None));
        }
    }
    let _b = Back;
    FORCE.with(|c| c.set(Some(v)));
    f()
}

fn calls() -> u64 {
    CALLS.with(|c| c.get())
}

/// Random rows with a finite f16 scale (1/32); `fill` forces every other byte.
fn rows(kind: IqKind, nrows: usize, nb: usize, rng: &mut Rng, fill: Option<u8>) -> Vec<u8> {
    let mut data = synthetic_rows(kind, nrows, nb, rng.next());
    if let Some(f) = fill {
        data.iter_mut().for_each(|b| *b = f);
        fix_scales(kind, &mut data);
    }
    data
}

fn input(n: usize, rng: &mut Rng, extreme: Option<f32>) -> Vec<f32> {
    match extreme {
        Some(v) => (0..n).map(|i| if i % 2 == 0 { v } else { -v }).collect(),
        None => (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * 1.7).collect(),
    }
}

/// Passes of 8, then of 4, then of 1 over the activations of group `g`: the bit patterns of `out[k][r]`.
fn run(rp: &Repacked, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
    let mut res = Vec::new();
    let mut i = 0;
    while i + 8 <= ac.len() {
        let mut o = [[0f32; 8]; 8];
        rp.gemm::<8>(g, std::array::from_fn(|k| &ac[i + k]), &mut o);
        res.extend(o.iter().map(|r| r.map(f32::to_bits)));
        i += 8;
    }
    while i + 4 <= ac.len() {
        let mut o = [[0f32; 8]; 4];
        rp.gemm::<4>(g, std::array::from_fn(|k| &ac[i + k]), &mut o);
        res.extend(o.iter().map(|r| r.map(f32::to_bits)));
        i += 4;
    }
    while i < ac.len() {
        let mut o = [[0f32; 8]; 1];
        rp.gemm::<1>(g, [&ac[i]], &mut o);
        res.push(o[0].map(f32::to_bits));
        i += 1;
    }
    res
}

/// The pass of 32 activations of group `g` over the first 32 of `ac`.
fn run_wide(rp: &Repacked, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
    let mut wide = [[0f32; 8]; 32];
    rp.gemm_wide(g, std::array::from_fn(|k| &ac[k]), &mut wide);
    wide.iter().map(|r| r.map(f32::to_bits)).collect()
}

/// The oracle: the scalar kernel of `quant_ik.rs` on the ORIGINAL layout, one row and one activation at a time.
fn oracle(kind: IqKind, data: &[u8], nb: usize, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
    let rb = nb * kind.src_block();
    ac.iter().map(|a| std::array::from_fn(|r| dot_reference::<1>(kind.dtype(), &data[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], [a])[0].to_bits())).collect()
}

/// Every kernel of this file (emulated 256 and 512 bits; the real ones of the processor) against the AVX2 kernel of the new form and the
/// plain scalar kernel, strict equality, every IQ format, for 1, 4, 8 and 32 activations (45 activations: the pass of 32, five passes of
/// 8, one of 4 and one single): random weights, patterned weights (all ones, all zeros: the smallest scale fields), a float factor of
/// zero, and activations that are random, +127 / -127 alternating, all ones and all zeros. Planted defects 1, 2 and 3 break it.
#[test]
fn a77_iqv_every_kernel_equals_the_avx2_kernel_and_the_plain_kernel() {
    if !cpu_ok() {
        return;
    }
    let ks = kernels("equality");
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_1234_0F0F ^ kind as u64);
        for (trial, fill) in [None, None, None, Some(0xFFu8), Some(0x00), Some(0x5A), Some(0xAA)].into_iter().enumerate() {
            let nb = 1 + trial % 3;
            let mut data = rows(kind, 16, nb, &mut rng, fill);
            if trial == 2 && kind != IqKind::Iq1M {
                // a float factor of zero in the first block of every row
                for r in 0..16 {
                    let o = r * nb * kind.src_block();
                    data[o] = 0;
                    data[o + 1] = 0;
                }
            }
            let mut xs: Vec<Vec<f32>> = (0..41).map(|_| input(nb * 256, &mut rng, None)).collect();
            xs.extend([Some(127.0f32), Some(-127.0), Some(1.0), Some(0.0)].map(|e| input(nb * 256, &mut rng, e)));
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            let rp = Repacked::new_iq_form(kind, IqForm::NEW, &data, 16, nb * 256).unwrap();
            for g in 0..2 {
                let want = oracle(kind, &data, nb, g, &ac);
                let before = calls();
                let (avx, avx32) = with(None, || (run(&rp, g, &ac), run_wide(&rp, g, &ac)));
                assert_eq!(calls(), before, "{kind:?}: without the instructions no kernel of this file runs");
                assert_eq!(avx, want, "{kind:?} trial {trial} group {g}: the AVX2 kernel differs from the plain kernel");
                assert_eq!(avx32[..], want[..32], "{kind:?} trial {trial} group {g}: the pass of 32 of the AVX2 kernel");
                for &v in &ks {
                    let before = calls();
                    let (got, got32) = with(Some(v), || (run(&rp, g, &ac), run_wide(&rp, g, &ac)));
                    // 5 passes of 8, one of 4, one single, one of 32
                    assert_eq!(calls(), before + 8, "{kind:?} {v:?}: the kernel of this file ran for every pass");
                    assert_eq!(got, avx, "{kind:?} {v:?} trial {trial} group {g}: x8 / x4 / x1 differ from the AVX2 kernel");
                    assert_eq!(got32, avx32, "{kind:?} {v:?} trial {trial} group {g}: the pass of 32 differs from the AVX2 kernel");
                }
            }
        }
    }
}

/// Rows whose weights are as large as the format allows, all positive or all negative (`neg`), with the largest scales (the helper of
/// `repack_iq_tests.rs`, which is private to that file: copied): the grid index with the largest pair of neighbour bytes in every
/// position (IQ1: the index and the delta of the wanted sign), every sign bit clear or set, every scale field at its maximum; IQ4_XS:
/// every nibble 0 (-127) or 15 (+113).
fn extreme_rows(kind: IqKind, nrows: usize, nb: usize, neg: bool) -> Vec<u8> {
    use crate::native::ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
    fn best(words: &[u64], n: usize, sign: i32) -> usize {
        let byte = |i: usize, j: usize| sign * ((words[i] >> (8 * j)) as u8 as i8 as i32);
        (0..words.len()).max_by_key(|&i| ((0..n / 2).map(|p| byte(i, 2 * p) + byte(i, 2 * p + 1)).max().unwrap(), (0..n).map(|j| byte(i, j)).sum::<i32>())).unwrap()
    }
    let g32 = |g: &[u32]| g.iter().map(|&v| v as u64).collect::<Vec<u64>>();
    let mut blk = vec![0u8; kind.src_block()];
    let sg: u8 = if neg { 0xFF } else { 0x00 };
    // the u32 of IQ3_XXS / IQ2_XXS: four 7-bit sign indices (0 = no sign, 127 = every sign) and the scale in the top 4 bits
    let aux: u32 = if neg { 0xFFFF_FFFF } else { 0xF000_0000 };
    match kind {
        IqKind::Iq3S => {
            let i = best(&g32(&IQ3S_GRID), 4, 1);
            blk[2..66].fill(i as u8);
            blk[66..74].fill(if i > 255 { 0xFF } else { 0 });
            blk[74..106].fill(sg);
            blk[106..110].fill(0xFF);
        }
        IqKind::Iq3Xxs => {
            let i = best(&g32(&IQ3XXS_GRID), 4, 1);
            blk[2..66].fill(i as u8);
            for c in 0..8 {
                blk[66 + 4 * c..70 + 4 * c].copy_from_slice(&aux.to_le_bytes());
            }
        }
        IqKind::Iq2Xxs => {
            let i = best(&IQ2XXS_GRID, 8, 1);
            for c in 0..8 {
                blk[2 + 8 * c..6 + 8 * c].fill(i as u8);
                blk[6 + 8 * c..10 + 8 * c].copy_from_slice(&aux.to_le_bytes());
            }
        }
        IqKind::Iq2Xs => {
            let i = best(&IQ2XS_GRID, 8, 1);
            let v = i as u16 | (if neg { 127u16 } else { 0 }) << 9;
            for j in 0..32 {
                blk[2 + 2 * j..4 + 2 * j].copy_from_slice(&v.to_le_bytes());
            }
            blk[66..74].fill(0xFF);
        }
        IqKind::Iq2S => {
            let i = best(&IQ2S_GRID, 8, 1);
            let h = (i >> 8) as u8 & 3;
            blk[2..34].fill(i as u8);
            blk[34..66].fill(sg);
            blk[66..74].fill(h | h << 2 | h << 4 | h << 6);
            blk[74..82].fill(0xFF);
        }
        IqKind::Iq1S => {
            let i = best(&IQ1S_GRID, 8, if neg { -1 } else { 1 });
            let h = ((i >> 8) & 7) as u16;
            let qh = h | h << 3 | h << 6 | h << 9 | 7 << 12 | (neg as u16) << 15;
            blk[2..34].fill(i as u8);
            for c in 0..8 {
                blk[34 + 2 * c..36 + 2 * c].copy_from_slice(&qh.to_le_bytes());
            }
        }
        IqKind::Iq1M => {
            let i = best(&IQ1S_GRID, 8, if neg { -1 } else { 1 });
            let nib = ((i >> 8) & 7) as u8 | (neg as u8) << 3;
            blk[0..32].fill(i as u8);
            blk[32..48].fill(nib | nib << 4);
            blk[48..56].fill(0xFF);
        }
        IqKind::Iq4Xs => {
            blk[2..8].fill(0xFF);
            blk[8..136].fill(if neg { 0x00 } else { 0xFF });
        }
    }
    let mut data: Vec<u8> = (0..nrows * nb).flat_map(|_| blk.iter().copied()).collect();
    fix_scales(kind, &mut data);
    data
}

/// The weights at the extremes of each format (all positive and all negative, the largest scales) against activations that are all +127,
/// all -127, alternating, zero and half a block of each sign: the sums of half a chunk sit as close to the i16 that `vpdpwssd` reads
/// as real bytes of the format allow (IQ3_S, IQ1_S, IQ1_M) and the i32 sums at their largest, in every kernel, and still equal the
/// scalar kernel bit for bit. Planted defects 2 and 3 break it.
#[test]
fn a77_iqv_extreme_weights_and_activations_stay_exact() {
    if !cpu_ok() {
        return;
    }
    let ks = kernels("extremes");
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_E87E_0F0F ^ kind as u64);
        let nb = 2;
        for neg in [false, true] {
            // rows 0..4 at the extreme, rows 4..8 random: the two halves of the 512-bit register hold different rows
            let mut data = extreme_rows(kind, 8, nb, neg);
            let rb = nb * kind.src_block();
            let random = rows(kind, 4, nb, &mut rng, None);
            data[4 * rb..].copy_from_slice(&random);
            let n = nb * 256;
            let mut xs: Vec<Vec<f32>> = vec![vec![3.5f32; n], vec![-3.5f32; n], input(n, &mut rng, Some(127.0)), vec![0f32; n]];
            xs.push((0..n).map(|i| if i % 256 < 128 { 2.0 } else { -2.0 }).collect());
            xs.extend((0..27).map(|_| input(n, &mut rng, None)));
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            assert!(ac[0].q.iter().all(|&q| q == 127) && ac[1].q.iter().all(|&q| q == -127), "{kind:?}: the activations sit at the ends");
            let want = oracle(kind, &data, nb, 0, &ac);
            let rp = Repacked::new_iq_form(kind, IqForm::NEW, &data, 8, nb * 256).unwrap();
            assert_eq!(with(None, || run(&rp, 0, &ac)), want, "{kind:?} neg={neg}: the AVX2 kernel");
            for &v in &ks {
                assert_eq!(with(Some(v), || run(&rp, 0, &ac)), want, "{kind:?} {v:?} neg={neg}: extreme weights, x8 / x4 / x1");
                assert_eq!(with(Some(v), || run_wide(&rp, 0, &ac)), want, "{kind:?} {v:?} neg={neg}: extreme weights, the pass of 32");
            }
        }
    }
}

/// The bounds the kernels rely on, read from the grids through `ubias`: half a chunk (8 products per i32 lane) fits the i16 that
/// `vpdpwssd` reads exactly for the formats of `sum4`, and does NOT for the others (they use `mullo`); the i32 sums never overflow.
#[test]
fn a77_iqv_the_bounds_of_the_scale_step() {
    let xu = 2 * UACT_BIAS; // the largest unsigned activation: 127 + 127
    for kind in IqKind::ALL {
        let b = ub(kind as u8) as i32;
        if kind == IqKind::Iq4Xs {
            // the sign form: |w| <= 127 and |x| <= 127, 16 products per lane and chunk, then a scale byte
            assert_eq!(b, 0);
            assert!(16i64 * 127 * 127 * 128 * 8 <= i32::MAX as i64);
            continue;
        }
        assert!(b > 0, "{kind:?}: a grid format");
        if sum4(kind as u8) {
            assert!(8 * xu * b <= i16::MAX as i32, "{kind:?}: half a chunk ({}) does not fit the i16 of vpdpwssd", 8 * xu * b);
        } else {
            assert!(8 * xu * b > i16::MAX as i32, "{kind:?}: half a chunk fits an i16: the kernel could use vpdpwssd");
        }
        // a whole block: 256 products, a scale byte of at most 127; and the correction
        assert!(256i64 * xu as i64 * b as i64 * 127 <= i32::MAX as i64, "{kind:?}: the i32 sum of a block");
    }
}

macro_rules! real256 {
    ($name:ident, $feat:literal, $dpbusd:ident, $dpwssd:ident) => {
        /// (`vpdpbusd`, `vpdpwssd`) of the real instruction on 8 lanes.
        #[target_feature(enable = $feat)]
        unsafe fn $name(s: &[i32; 8], a: &[u8; 32], b: &[u8; 32]) -> ([i32; 8], [i32; 8]) {
            let (vs, va, vb) = (_mm256_loadu_si256(s.as_ptr() as *const __m256i), _mm256_loadu_si256(a.as_ptr() as *const __m256i), _mm256_loadu_si256(b.as_ptr() as *const __m256i));
            let (mut x, mut y) = ([0i32; 8], [0i32; 8]);
            _mm256_storeu_si256(x.as_mut_ptr() as *mut __m256i, $dpbusd(vs, va, vb));
            _mm256_storeu_si256(y.as_mut_ptr() as *mut __m256i, $dpwssd(vs, va, vb));
            (x, y)
        }
    };
}
real256!(real_vex, "avx2,fma,f16c,avxvnni", _mm256_dpbusd_avx_epi32, _mm256_dpwssd_avx_epi32);
real256!(real_evex, "avx2,fma,f16c,avx512vnni,avx512vl", _mm256_dpbusd_epi32, _mm256_dpwssd_epi32);

macro_rules! ops512 {
    ($name:ident, $o:ident, $feat:literal) => {
        /// The operations of the 512-bit kernel on 64 bytes: dpbusd, dpwssd, mullo32, add32, then `bcq` of the low half for the four
        /// elements and the halves swapped by `halves` + `join`.
        #[target_feature(enable = $feat)]
        unsafe fn $name(s: &[u8; 64], a: &[u8; 64], b: &[u8; 64]) -> Vec<[u8; 64]> {
            use super::$o as o;
            let lo = |p: &[u8; 64]| _mm256_loadu_si256(p.as_ptr() as *const __m256i);
            let hi = |p: &[u8; 64]| _mm256_loadu_si256(p.as_ptr().add(32) as *const __m256i);
            let (vs, va, vb) = (o::join(lo(s), hi(s)), o::join(lo(a), hi(a)), o::join(lo(b), hi(b)));
            let mut res = Vec::new();
            let mut results = vec![o::dpbusd(vs, va, vb), o::dpwssd(vs, va, vb), o::mullo32(va, vb), o::add32(va, vb)];
            for q in 0..4 {
                results.push(o::bcq(lo(a), q));
            }
            let (h0, h1) = o::halves(va);
            results.push(o::join(h1, h0));
            for v in results {
                let (x, y) = o::halves(v);
                let mut out = [0u8; 64];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, x);
                _mm256_storeu_si256(out.as_mut_ptr().add(32) as *mut __m256i, y);
                res.push(out);
            }
            res
        }
    };
}
ops512!(ops_emu, zemu, "avx2,fma,f16c");
ops512!(ops_real, zreal, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni");

/// The two instructions in plain Rust (what the emulated kernels run) on hand-made cases, extremes and wrapping included; the emulated
/// 512-bit operations against plain integers; and, on a processor that has them, the REAL instructions against the plain Rust ones.
#[test]
fn a77_iqv_the_plain_rust_instructions_are_exact_and_equal_the_real_ones() {
    // by hand: no saturation (255 * -128 * 4 = -130560 and 255 * 127 * 4 = 129540 do not fit an i16), and the i32 wraps
    assert_eq!(dpbusd_plain([0; 8], [255; 32], [-128; 32]), [-130560; 8]);
    assert_eq!(dpbusd_plain([7; 8], [255; 32], [127; 32]), [129547; 8]);
    assert_eq!(dpbusd_plain([i32::MAX; 8], [1; 32], [1; 32]), [i32::MIN + 3; 8]);
    let mut u = [0u8; 32];
    let mut i = [0i8; 32];
    (u[4], u[5], u[6], u[7]) = (1, 2, 3, 4);
    (i[4], i[5], i[6], i[7]) = (10, -20, 30, -40);
    let mut want = [100i32; 8];
    want[1] = 100 + 10 - 40 + 90 - 160;
    assert_eq!(dpbusd_plain([100; 8], u, i), want, "the four bytes of lane 1 and nothing else");
    assert_eq!(dpwssd_plain([5; 8], [-300; 16], [7; 16]), [5 - 4200; 8]);
    assert_eq!(dpwssd_plain([0; 8], [i16::MIN; 16], [i16::MIN; 16]), [i32::MIN; 8], "2 * 2^30 wraps");
    if !cpu_ok() {
        return;
    }
    let (vex, evex, wide) = (std::is_x86_feature_detected!("avxvnni"), std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl"), crate::native::x512::detect());
    println!("a77_iqv instructions: real AVX-VNNI compared: {vex}; real AVX-512 VNNI 256-bit: {evex}; real 512-bit operations: {wide}");
    let mut rng = Rng(0xA77_0002_7EED);
    for t in 0..300 {
        let a: [u8; 64] = std::array::from_fn(|_| if t == 0 { 255 } else { rng.next() as u8 });
        let b: [u8; 64] = std::array::from_fn(|_| if t == 0 { 0x80 } else if t == 1 { 0x7F } else { rng.next() as u8 });
        let s: [u8; 64] = std::array::from_fn(|_| if t < 2 { 0xFF } else { rng.next() as u8 });
        let d32 = |v: &[u8; 64], l: usize| i32::from_le_bytes([v[4 * l], v[4 * l + 1], v[4 * l + 2], v[4 * l + 3]]);
        let d16 = |v: &[u8; 64], l: usize| i16::from_le_bytes([v[2 * l], v[2 * l + 1]]) as i32;
        // SAFETY: AVX2, FMA and F16C were checked.
        let got = unsafe { ops_emu(&s, &a, &b) };
        for l in 0..16 {
            let dot = (0..4).fold(d32(&s, l), |acc, k| acc.wrapping_add(a[4 * l + k] as i32 * b[4 * l + k] as i8 as i32));
            assert_eq!(d32(&got[0], l), dot, "dpbusd, trial {t} lane {l}");
            let dw = d32(&s, l).wrapping_add(d16(&a, 2 * l) * d16(&b, 2 * l)).wrapping_add(d16(&a, 2 * l + 1) * d16(&b, 2 * l + 1));
            assert_eq!(d32(&got[1], l), dw, "dpwssd, trial {t} lane {l}");
            assert_eq!(d32(&got[2], l), d32(&a, l).wrapping_mul(d32(&b, l)), "mullo32, trial {t} lane {l}");
            assert_eq!(d32(&got[3], l), d32(&a, l).wrapping_add(d32(&b, l)), "add32, trial {t} lane {l}");
            for q in 0..4 {
                assert_eq!(d32(&got[4 + q], l), d32(&a, 2 * q + l % 2), "bcq {q}, trial {t} lane {l}");
            }
            assert_eq!(d32(&got[8], l), d32(&a, (l + 8) % 16), "halves + join, trial {t} lane {l}");
        }
        if wide {
            // SAFETY: the features were just checked.
            assert_eq!(unsafe { ops_real(&s, &a, &b) }, got, "the real 512-bit operations, trial {t}");
        }
        let s8: [i32; 8] = std::array::from_fn(|l| d32(&s, l));
        let (a32, b32): ([u8; 32], [u8; 32]) = (std::array::from_fn(|j| a[j]), std::array::from_fn(|j| b[j]));
        let plain = (
            dpbusd_plain(s8, a32, b32.map(|v| v as i8)),
            dpwssd_plain(s8, std::array::from_fn(|l| d16(&a, l) as i16), std::array::from_fn(|l| d16(&b, l) as i16)),
        );
        if vex {
            // SAFETY: the feature was just checked.
            assert_eq!(unsafe { real_vex(&s8, &a32, &b32) }, plain, "the real AVX-VNNI instructions, trial {t}");
        }
        if evex {
            // SAFETY: the features were just checked.
            assert_eq!(unsafe { real_evex(&s8, &a32, &b32) }, plain, "the real AVX-512 VNNI instructions (256-bit), trial {t}");
        }
    }
}

/// The self-test accepts every kernel (the emulated ones; the real ones of the processor) for every format and rejects a kernel that
/// gives a single wrong bit; the decision after a failed self-test is the AVX2 kernel (never the plain layout: the `Repacked` and its
/// answers stay), and a 512-bit kernel that fails alone leaves the 256-bit one. Planted defect 4 breaks it.
#[test]
fn a77_iqv_the_self_test_accepts_the_kernels_and_rejects_a_broken_one() {
    if !cpu_ok() {
        return;
    }
    let ks = kernels("self-test");
    for kind in IqKind::ALL {
        for &v in &ks {
            assert!(selftest(v, kind), "{kind:?} {v:?}: the self-test refuses a right kernel");
            TEST_BREAK.with(|b| b.set(true));
            let (broken, chosen) = (selftest(v, kind), decide(kind, Some(v), selftest));
            TEST_BREAK.with(|b| b.set(false));
            assert!(!broken, "{kind:?} {v:?}: the self-test did NOT notice a wrong bit");
            assert_eq!(chosen, None, "{kind:?} {v:?}: a kernel that fails its self-test was chosen");
            assert_eq!(decide(kind, Some(v), selftest), Some(v), "{kind:?} {v:?}: control after the defect");
        }
        // the 512-bit kernel alone fails: the 256-bit one is tried and stays
        assert_eq!(decide(kind, Some(IqVnni::EmuZ), |v, k| v != IqVnni::EmuZ && selftest(v, k)), Some(IqVnni::Emu), "{kind:?}");
        assert_eq!(decide(kind, Some(IqVnni::EmuZ), |_, _| false), None, "{kind:?}");
        assert_eq!(decide(kind, None, |_, _| true), None, "{kind:?}: no candidate, no kernel");
        // with a broken kernel forced past the decision, the self-test of the layout itself (`repack_iq`) would notice as well: the
        // answer differs from the AVX2 one
        let mut rng = Rng(0xA77_5E1F ^ kind as u64);
        let data = rows(kind, 8, 1, &mut rng, None);
        let ac: Vec<Act> = (0..8).map(|_| Act::new(kind.dtype(), &input(256, &mut rng, None)).unwrap()).collect();
        let rp = Repacked::new_iq_form(kind, IqForm::NEW, &data, 8, 256).unwrap();
        let good = with(None, || run(&rp, 0, &ac));
        TEST_BREAK.with(|b| b.set(true));
        let bad = with(Some(IqVnni::Emu), || run(&rp, 0, &ac));
        TEST_BREAK.with(|b| b.set(false));
        assert_ne!(bad, good, "{kind:?}: the broken kernel of the test really is broken");
    }
    // the decision of this process, whatever it is, is one of the kernels this processor can run (or none)
    let real = real_kernels();
    for kind in IqKind::ALL {
        if let Some(v) = level(kind) {
            assert!(real.contains(&v), "{kind:?}: {v:?} was chosen on a processor that cannot run it");
        }
    }
    println!("a77_iqv self-test: kernels of this process: {:?}", IqKind::ALL.map(level));
}

/// Without the instructions (`pick` without the 256-bit VNNI kernels, or the test-only override) the AVX2 kernel runs and gives the same
/// bits; the other forms of the layout (the default old form, and either of `BURITI_IQ_UACT=1`, `BURITI_IQ_LANES=64` alone) never reach a
/// kernel of this file, even when one is forced; a kernel is only ever picked from what the other repacked kernels detected. Planted defect 5 breaks it.
#[test]
fn a77_iqv_without_the_instructions_the_avx2_kernel_runs() {
    // the pure rule: nothing without the base kernels, whatever the 512-bit decision says
    assert_eq!(pick(false, None), None, "a kernel was picked on a processor without VNNI");
    assert_eq!(pick(true, None), None, "a kernel was picked on a processor without VNNI");
    assert_eq!(pick(false, Some(Vnni::Avx)), Some(IqVnni::Vex));
    assert_eq!(pick(true, Some(Vnni::Avx)), Some(IqVnni::Vex), "AVX-VNNI has no 512-bit form");
    assert_eq!(pick(false, Some(Vnni::Avx512)), Some(IqVnni::Evex));
    assert_eq!(pick(true, Some(Vnni::Avx512)), Some(IqVnni::Z512));
    assert_eq!(pick(false, Some(Vnni::Emu)), Some(IqVnni::Emu));
    assert_eq!(pick(true, Some(Vnni::Emu)), Some(IqVnni::EmuZ));
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let mut rng = Rng(0xA77_FA11 ^ kind as u64);
        let nb = 2;
        let data = rows(kind, 8, nb, &mut rng, None);
        let ac: Vec<Act> = (0..32).map(|_| Act::new(kind.dtype(), &input(nb * 256, &mut rng, None)).unwrap()).collect();
        let want = oracle(kind, &data, nb, 0, &ac);
        for form in IqForm::ALL {
            let rp = Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
            // "absent": the AVX2 kernel, the right bits, no call of this file
            let before = calls();
            assert_eq!(with(None, || run(&rp, 0, &ac)), want, "{kind:?} {form:?}: the AVX2 kernel");
            assert_eq!(with(None, || run_wide(&rp, 0, &ac)), want, "{kind:?} {form:?}: the pass of 32 of the AVX2 kernel");
            assert_eq!(calls(), before, "{kind:?} {form:?}: a kernel of this file ran without the instructions");
            // forced: only the form of this round reaches it
            for v in [IqVnni::Emu, IqVnni::EmuZ] {
                let before = calls();
                assert_eq!(with(Some(v), || run(&rp, 0, &ac)), want, "{kind:?} {form:?} {v:?}");
                let ran = calls() - before;
                assert_eq!(ran, if form == IqForm::NEW { 4 } else { 0 }, "{kind:?} {form:?} {v:?}: which kernel ran");
            }
        }
        // a test that forces the kernels of the other formats on this thread gets the AVX2 kernel here
        crate::native::repack_vnni::FORCE.with(|c| c.set(Some(Some(Vnni::Emu))));
        let lv = level(kind);
        crate::native::repack_vnni::FORCE.with(|c| c.set(None));
        assert_eq!(lv, None, "{kind:?}");
    }
}

/// AVX2 (the new form) against the VNNI kernels of this processor, one thread, interleaved, best of 7, the same data, 64 rows x 2048
/// columns, for 1, 8 and 32 activations; Gmac/s. Kernel figures, NOT the speed of a model. Says so and stops on a processor without
/// VNNI. `cargo test --locked native::repack_iq_vnni::tests::a77_iqv_bench -- --ignored --exact --nocapture`
#[test]
#[ignore]
fn a77_iqv_bench() {
    let real = real_kernels();
    if real.is_empty() {
        println!("iqv: this processor has no VNNI, nothing to measure");
        return;
    }
    println!("iqv: kernels of this processor: {real:?}; chosen by this process: {:?}", IqKind::ALL.map(level));
    let (nrows, cols) = (64usize, 2048usize);
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_BE4C ^ kind as u64);
        let data = rows(kind, nrows, cols / 256, &mut rng, None);
        let rp = Repacked::new_iq_form(kind, IqForm::NEW, &data, nrows, cols).unwrap();
        let acts: Vec<Act> = (0..32).map(|_| Act::new(dtype, &input(cols, &mut rng, None)).unwrap()).collect();
        let which: Vec<Option<IqVnni>> = std::iter::once(None).chain(real.iter().map(|&v| Some(v))).collect();
        // best[v][n]: v = 0 the AVX2 kernel, then the real ones; n = 0, 1, 2 for 1, 8 and 32 activations
        let mut best = vec![[f64::MAX; 3]; which.len()];
        let reps = [40usize, 10, 4];
        let mut sink = 0f32;
        for _ in 0..7 {
            for n in 0..3usize {
                for (i, &v) in which.iter().enumerate() {
                    with(v, || {
                        let t0 = std::time::Instant::now();
                        for _ in 0..reps[n] {
                            for g in 0..nrows / 8 {
                                match n {
                                    0 => {
                                        let mut o = [[0f32; 8]; 1];
                                        rp.gemm::<1>(g, [&acts[0]], &mut o);
                                        sink += o[0][3];
                                    }
                                    1 => {
                                        let mut o = [[0f32; 8]; 8];
                                        rp.gemm::<8>(g, std::array::from_fn(|k| &acts[k]), &mut o);
                                        sink += o[7][3];
                                    }
                                    _ => {
                                        let mut o = [[0f32; 8]; 32];
                                        rp.gemm_wide(g, std::array::from_fn(|k| &acts[k]), &mut o);
                                        sink += o[31][3];
                                    }
                                }
                            }
                        }
                        best[i][n] = best[i][n].min(t0.elapsed().as_secs_f64());
                    });
                }
            }
        }
        std::hint::black_box(sink);
        let macs = (nrows * cols) as f64 / 1e9;
        let g = |i: usize, n: usize| [1.0, 8.0, 32.0][n] * reps[n] as f64 * macs / best[i][n];
        for (i, v) in real.iter().enumerate() {
            let i = i + 1;
            println!(
                "iqv {dtype:?} {v:?}: x1 AVX2 {:.2}, VNNI {:.2} Gmac/s ({:.2}x); x8 AVX2 {:.2}, VNNI {:.2} Gmac/s ({:.2}x); x32 AVX2 {:.2}, VNNI {:.2} Gmac/s ({:.2}x)",
                g(0, 0),
                g(i, 0),
                g(i, 0) / g(0, 0),
                g(0, 1),
                g(i, 1),
                g(i, 1) / g(0, 1),
                g(0, 2),
                g(i, 2),
                g(i, 2) / g(0, 2)
            );
        }
    }
}
