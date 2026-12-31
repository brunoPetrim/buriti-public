//! AVX2 kernels of `Q1_0`, `Q2_0`, `PQ2_0` and `PTQ1_0` (block layouts and the meaning of every code: `lowbit.rs`), bit-identical to `dot_k` there.
//!
//! All three formats store a weight as a small code `c` with value `(c - 1) * d` (`Q1_0`: 0 or 2, `Q2_0`: 0..3, `PTQ1_0`: 0..2), so
//! `sum(w * x) = sum(c * x) - sum(x)`. The first sum is one `maddubs` per 32 weights, the second comes from `Act::bsums`. The work goes in
//! chunks of four groups of 32 weights (one block, or two blocks of `Q2_0`). A group sums to at most 32 * 3 * 128 = 12288, so its integer
//! part stays exact in i16. The float part is `acc += (dw * dx) * sum`, group after group, in the order of the generic code and without
//! FMA: that is why the bits are the same, for 1, 4 and 8 activations.

use std::arch::x86_64::*;

use super::super::kernels::Act;
use super::{dims, KPQ2, KQ1, KQ2, PTQ_D, PTQ_QS, Q1_D, Q1_QS, Q2_D, Q2_QS, TQ1_BYTES, TQ1_D, TQ2_BYTES, TQ2_D};

/// Test-only planted defect (`BURITI_PLANT_A57_LBAVX=<n>`, ids 1 to 13); always 0 outside tests.
#[inline(always)]
fn plant() -> u32 {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A57_LBAVX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    }
    #[cfg(not(test))]
    0
}

/// The f16 scale at `p`.
#[inline(always)]
unsafe fn scale_at(p: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(std::ptr::read_unaligned(p as *const u16) as i32)))
}

/// 8 bytes of `Q2_0` to 32 codes 0..3, lowest bits first.
#[inline(always)]
unsafe fn codes_q2(p: *const u8, pl: u32) -> __m256i {
    // every byte b alone in 32 bits; b | b << 6 | b << 12 | b << 18 puts code n at bit 8 * n
    let v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
    let v = _mm256_or_si256(v, _mm256_slli_epi32::<12>(v));
    let v = if pl == 1 { _mm256_or_si256(v, _mm256_slli_epi32::<4>(v)) } else { _mm256_or_si256(v, _mm256_slli_epi32::<6>(v)) };
    _mm256_and_si256(v, _mm256_set1_epi8(3))
}

/// 4 bytes of `Q1_0` to 32 codes, 2 for a set bit and 0 for a clear one, lowest bit first.
#[inline(always)]
unsafe fn codes_q1(p: *const u8, pl: u32) -> __m256i {
    let v = _mm256_set1_epi32(std::ptr::read_unaligned(p as *const i32));
    let v = _mm256_shuffle_epi8(v, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    // bytes 1, 2, 4, ... 128
    let bits = _mm256_set1_epi64x(if pl == 2 { 0x0102_0408_1020_4080 } else { 0x8040_2010_0804_0201u64 as i64 });
    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, bits), bits), _mm256_set1_epi8(2))
}

/// One block of `PTQ1_0` to its 128 codes 0..2 in element order.
#[inline(always)]
unsafe fn codes_ptq(p: *const u8, pl: u32) -> [__m256i; 4] {
    // low lane: the stage of 16 bytes; high lane: the stage of 8 bytes, then the 2 bytes of `qh` (8 and 9), then 6 bytes that are not used
    let hi = _mm_and_si128(_mm_loadu_si128(p.add(PTQ_QS + 12) as *const __m128i), _mm_setr_epi32(-1, -1, -1, 0xFFFF));
    let hi = _mm_srli_si128::<4>(hi);
    let mut v = _mm256_set_m128i(hi, _mm_loadu_si128(p.add(PTQ_QS) as *const __m128i));
    // trit n of a byte: v = b * 3^n mod 256, code = (3 * v) >> 8 = (v >= 86) + (v >= 171)
    let (t1, t2) = (_mm256_set1_epi8(if pl == 3 { 87 } else { 86 }), _mm256_set1_epi8(171u8 as i8));
    let mut c = [_mm256_setzero_si256(); 5];
    for o in c.iter_mut() {
        let one = _mm256_cmpeq_epi8(_mm256_max_epu8(v, t1), v);
        let two = _mm256_cmpeq_epi8(_mm256_max_epu8(v, t2), v);
        *o = _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(one, two));
        v = _mm256_add_epi8(v, _mm256_add_epi8(v, v));
    }
    let h: [__m128i; 5] = [
        _mm256_extracti128_si256::<1>(c[0]),
        _mm256_extracti128_si256::<1>(c[1]),
        _mm256_extracti128_si256::<1>(c[2]),
        _mm256_extracti128_si256::<1>(c[3]),
        _mm256_extracti128_si256::<1>(c[4]),
    ];
    // `qh`: element 120 + 2 * n + h, so the byte pairs (8, 9) of trits 0..3 follow each other
    let q = if pl == 4 {
        _mm_unpacklo_epi32(_mm_unpackhi_epi16(h[1], h[0]), _mm_unpackhi_epi16(h[2], h[3]))
    } else {
        _mm_unpacklo_epi32(_mm_unpackhi_epi16(h[0], h[1]), _mm_unpackhi_epi16(h[2], h[3]))
    };
    let (e, f) = if pl == 9 { (h[1], h[0]) } else { (h[0], h[1]) };
    [
        _mm256_permute2x128_si256::<0x20>(c[0], c[1]),
        _mm256_permute2x128_si256::<0x20>(c[2], c[3]),
        _mm256_set_m128i(_mm_unpacklo_epi64(e, f), _mm256_castsi256_si128(c[4])),
        _mm256_set_m128i(_mm_unpacklo_epi64(h[4], q), _mm_unpacklo_epi64(h[2], h[3])),
    ]
}

/// The products `(dw * dx) * sum` of the first `G` (2 or 4) groups at activation group `gi`; the lanes above `G` are not used.
#[inline(always)]
unsafe fn products<const G: usize>(c: &[__m256i; 4], dw: __m128, a: &Act, gi: usize, pl: u32) -> __m128 {
    let x = a.q.as_ptr().add(gi * 32);
    macro_rules! m {
        ($g:expr) => {
            _mm256_maddubs_epi16(c[$g], _mm256_loadu_si256(x.add($g * 32) as *const __m256i))
        };
    }
    let s01 = _mm256_hadd_epi16(m!(0), m!(1));
    let (s23, sums, dx);
    if G == 4 {
        s23 = _mm256_hadd_epi16(m!(2), m!(3));
        sums = _mm_loadu_si128(a.bsums.as_ptr().add(gi * 2) as *const __m128i);
        dx = _mm_loadu_ps(a.d.as_ptr().add(gi));
    } else {
        s23 = _mm256_setzero_si256();
        sums = _mm_loadl_epi64(a.bsums.as_ptr().add(gi * 2) as *const __m128i);
        dx = _mm_castsi128_ps(_mm_loadl_epi64(a.d.as_ptr().add(gi) as *const __m128i));
    }
    // each lane: the half sums of groups 0..3 as pairs of i16
    let s = _mm256_madd_epi16(_mm256_hadd_epi16(s01, s23), _mm256_set1_epi16(1));
    let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    let s = if pl == 5 { s } else { _mm_sub_epi32(s, _mm_madd_epi16(sums, _mm_set1_epi16(1))) };
    _mm_mul_ps(_mm_mul_ps(dw, dx), _mm_cvtepi32_ps(s))
}

/// Adds the first `G` lanes of the products of every activation to its accumulator, one group after the other.
#[inline(always)]
unsafe fn accumulate<const N: usize, const G: usize>(c: &[__m256i; 4], dw: __m128, a: &[&Act; N], gi: usize, acc: &mut [__m128; 2], pl: u32) {
    if N == 1 {
        let p = products::<G>(c, dw, a[0], gi, pl);
        let mut s = _mm_add_ss(acc[0], p);
        s = _mm_add_ss(s, _mm_shuffle_ps::<1>(p, p));
        if G == 4 {
            s = _mm_add_ss(s, _mm_movehl_ps(p, p));
            s = _mm_add_ss(s, _mm_shuffle_ps::<3>(p, p));
        }
        acc[0] = s;
        return;
    }
    for h in 0..N / 4 {
        let mut g0 = products::<G>(c, dw, a[h * 4], gi, pl);
        let mut g1 = products::<G>(c, dw, a[h * 4 + 1], gi, pl);
        let mut g2 = products::<G>(c, dw, a[h * 4 + 2], gi, pl);
        let mut g3 = products::<G>(c, dw, a[h * 4 + 3], gi, pl);
        _MM_TRANSPOSE4_PS(&mut g0, &mut g1, &mut g2, &mut g3);
        if pl == 8 {
            std::mem::swap(&mut g0, &mut g1);
        }
        let mut s = _mm_add_ps(_mm_add_ps(acc[h], g0), g1);
        if G == 4 {
            s = _mm_add_ps(_mm_add_ps(s, g2), g3);
        }
        acc[h] = s;
    }
}

/// One row of weights times `N` (1, 4 or 8) activations.
///
/// # Safety
/// The CPU must have AVX2 and F16C.
#[inline(always)]
pub(super) unsafe fn dot<const N: usize, const K: u8>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    const { assert!(N == 1 || N == 4 || N == 8) };
    let (be, bb) = dims::<K>();
    let nb = row.len() / bb;
    let gpb = be / 32;
    for x in &a {
        assert!(x.q.len() >= nb * be && x.d.len() >= nb * gpb && x.bsums.len() >= nb * gpb * 2, "the activation is shorter than the row");
    }
    let pl = plant();
    let mut acc = [_mm_setzero_ps(); 2];
    let p = row.as_ptr();
    if K == KQ2 {
        let mut i = 0;
        while i + 2 <= nb {
            let (b0, b1) = (p.add(i * bb), p.add((i + 1) * bb));
            let c = [codes_q2(b0.add(Q2_QS), pl), codes_q2(b0.add(Q2_QS + 8), pl), codes_q2(b1.add(Q2_QS), pl), codes_q2(b1.add(Q2_QS + 8), pl)];
            let (d0, d1) = (scale_at(b0.add(Q2_D)), scale_at(if pl == 7 { b0 } else { b1 }.add(Q2_D)));
            accumulate::<N, 4>(&c, _mm_setr_ps(d0, d0, d1, d1), &a, i * 2, &mut acc, pl);
            i += 2;
        }
        if i < nb && pl != 6 {
            let b0 = p.add(i * bb);
            let z = _mm256_setzero_si256();
            let c = [codes_q2(b0.add(Q2_QS), pl), codes_q2(b0.add(Q2_QS + 8), pl), z, z];
            accumulate::<N, 2>(&c, _mm_set1_ps(scale_at(b0.add(Q2_D))), &a, i * 2, &mut acc, pl);
        }
    } else {
        for i in 0..nb {
            let b = p.add(i * bb);
            let (c, d) = if K == KQ1 {
                let q = b.add(Q1_QS);
                ([codes_q1(q, pl), codes_q1(q.add(4), pl), codes_q1(q.add(8), pl), codes_q1(q.add(12), pl)], scale_at(b.add(Q1_D)))
            } else if K == KPQ2 {
                let q = b.add(Q2_QS);
                // planted 13: the third group read twice
                let last = if crate::native::hadamard::plant() == 13 { 16 } else { 24 };
                ([codes_q2(q, pl), codes_q2(q.add(8), pl), codes_q2(q.add(16), pl), codes_q2(q.add(last), pl)], scale_at(b.add(Q2_D)))
            } else {
                (codes_ptq(b, pl), scale_at(b.add(PTQ_D)))
            };
            accumulate::<N, 4>(&c, _mm_set1_ps(d), &a, i * 4, &mut acc, pl);
        }
    }
    let mut all = [0f32; 8];
    _mm_storeu_ps(all.as_mut_ptr(), acc[0]);
    _mm_storeu_ps(all.as_mut_ptr().add(4), acc[1]);
    std::array::from_fn(|k| all[k])
}

// ---- TQ1_0 and TQ2_0 (blocks of 256: eight groups of 32, two calls of `accumulate`) ----
// Planted defects of this part: `BURITI_PLANT_A57_LBAVX` ids 10 to 13.

/// 32 bytes of `TQ2_0` (half a block) to its four groups of 32 codes 0..3: group `l` is the code at bits `2 * l` of every byte.
#[inline(always)]
unsafe fn codes_tq2(p: *const u8, pl: u32) -> [__m256i; 4] {
    let v = _mm256_loadu_si256(p as *const __m256i);
    let m = _mm256_set1_epi8(3);
    // a 16-bit shift moves bits of the upper byte into the lower one, above bit 1 for shifts up to 6: the mask drops them
    let c = [_mm256_and_si256(v, m), _mm256_and_si256(_mm256_srli_epi16::<2>(v), m), _mm256_and_si256(_mm256_srli_epi16::<4>(v), m), _mm256_and_si256(_mm256_srli_epi16::<6>(v), m)];
    if pl == 10 {
        [c[0], c[2], c[1], c[3]]
    } else {
        c
    }
}

/// The five trits (codes 0..2) of every byte of `v`, first trit first: `v = b * 3^n mod 256`, code `(3 * v) >> 8 = (v >= 86) + (v >= 171)`.
#[inline(always)]
unsafe fn trits5(mut v: __m256i, pl: u32) -> [__m256i; 5] {
    let (t1, t2) = (_mm256_set1_epi8(if pl == 11 { 87 } else { 86 }), _mm256_set1_epi8(171u8 as i8));
    let mut c = [_mm256_setzero_si256(); 5];
    for o in c.iter_mut() {
        let one = _mm256_cmpeq_epi8(_mm256_max_epu8(v, t1), v);
        let two = _mm256_cmpeq_epi8(_mm256_max_epu8(v, t2), v);
        *o = _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(one, two));
        v = _mm256_add_epi8(v, _mm256_add_epi8(v, v));
    }
    c
}

/// One block of `TQ1_0` to its 256 codes 0..2 in element order, as eight groups of 32.
#[inline(always)]
unsafe fn codes_tq1(p: *const u8, pl: u32) -> [__m256i; 8] {
    let a = trits5(_mm256_loadu_si256(p as *const __m256i), pl);
    // low lane: the stage of 16 bytes; high lane: the 4 bytes of `qh`, then zeros
    let hi = _mm_cvtsi32_si128(std::ptr::read_unaligned(p.add(48) as *const i32));
    let b = trits5(_mm256_set_m128i(hi, _mm_loadu_si128(p.add(32) as *const __m128i)), pl);
    let l: [__m128i; 5] = [_mm256_castsi256_si128(b[0]), _mm256_castsi256_si128(b[1]), _mm256_castsi256_si128(b[2]), _mm256_castsi256_si128(b[3]), _mm256_castsi256_si128(b[4])];
    let h: [__m128i; 4] = [_mm256_extracti128_si256::<1>(b[0]), _mm256_extracti128_si256::<1>(b[1]), _mm256_extracti128_si256::<1>(b[2]), _mm256_extracti128_si256::<1>(b[3])];
    // `qh`: element 240 + 4 * n + j, so the 4 bytes of trit 0, then of trit 1, 2, 3
    let q = if pl == 12 {
        _mm_unpacklo_epi64(_mm_unpacklo_epi32(h[1], h[0]), _mm_unpacklo_epi32(h[2], h[3]))
    } else {
        _mm_unpacklo_epi64(_mm_unpacklo_epi32(h[0], h[1]), _mm_unpacklo_epi32(h[2], h[3]))
    };
    [a[0], a[1], a[2], a[3], a[4], _mm256_set_m128i(l[1], l[0]), _mm256_set_m128i(l[3], l[2]), _mm256_set_m128i(q, l[4])]
}

/// One row of `TQ1_0` (`two` false) or `TQ2_0` weights times `N` (1, 4 or 8) activations, bit-identical to `dot_tq_k` of `lowbit.rs`.
///
/// # Safety
/// The CPU must have AVX2 and F16C.
#[inline(always)]
pub(super) unsafe fn dot_tq<const N: usize>(two: bool, row: &[u8], a: [&Act; N]) -> [f32; N] {
    const { assert!(N == 1 || N == 4 || N == 8) };
    let bb = if two { TQ2_BYTES } else { TQ1_BYTES };
    let nb = row.len() / bb;
    for x in &a {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb * 8 && x.bsums.len() >= nb * 16, "the activation is shorter than the row");
    }
    let pl = plant();
    let mut acc = [_mm_setzero_ps(); 2];
    let p = row.as_ptr();
    for i in 0..nb {
        let b = p.add(i * bb);
        let (c0, c1, d) = if two {
            (codes_tq2(b, pl), codes_tq2(b.add(32), pl), scale_at(b.add(TQ2_D)))
        } else {
            let c = codes_tq1(b, pl);
            ([c[0], c[1], c[2], c[3]], [c[4], c[5], c[6], c[7]], scale_at(b.add(TQ1_D)))
        };
        let dw = _mm_set1_ps(d);
        accumulate::<N, 4>(&c0, dw, &a, i * 8, &mut acc, pl);
        // planted 13: the second half multiplies the activation groups of the first
        accumulate::<N, 4>(&c1, dw, &a, if pl == 13 { i * 8 } else { i * 8 + 4 }, &mut acc, pl);
    }
    let mut all = [0f32; 8];
    _mm_storeu_ps(all.as_mut_ptr(), acc[0]);
    _mm_storeu_ps(all.as_mut_ptr().add(4), acc[1]);
    std::array::from_fn(|k| all[k])
}
