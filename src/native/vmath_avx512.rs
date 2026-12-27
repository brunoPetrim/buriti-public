//! The attention of the prefill and of the generation with 512-bit registers (round a68): the four inner loops of `vmath::attend_block`, for the f16 KV
//! cache. The same bits as the AVX2 ones, because no sum is widened:
//!   * a score has two accumulators of 8 lanes (the dimensions 0..8 and 8..16 of every 16). They are the two halves of ONE 512-bit register, one register
//!     per row of K; at the end the halves are added and reduced with the same 128-bit steps as before;
//!   * an element of the weighted sum of V is its own chain of `fma(p_t, v_t, acc)`, so more elements per register change nothing;
//!   * the softmax adds the exponentials to one accumulator of 8 lanes, first the low half of a register, then the high one, as two steps of 8 do;
//!   * the conversion from f16 is exact.
//! What is not here: the 8-bit KV cache (`attend_group_q8_avx2`), silu and gelu, the quantization of the activations.
//! Written over the operations of `x512.rs`; the emulated copy (tests) proves the bits on a computer without AVX-512.
use super::super::x512::Wide;
use super::{exp256, hmax, hsum, pv_tile as pv_tile256};
use std::arch::x86_64::*;

macro_rules! kernels {
    ($name:ident, $feat:literal, $o:ident, $plants:literal) => {
        mod $name {
            use super::*;
            use crate::native::x512::$o as o;

            #[inline(always)]
            fn plant(n: u32) -> bool {
                $plants && crate::native::x512::plant(n)
            }

            /// `vmath::convert_tile`.
            #[target_feature(enable = $feat)]
            pub unsafe fn convert_tile(src: &[u16], first: usize, n: usize, kv_dim: usize, base: usize, hd: usize, dst: *mut f32) {
                for r in 0..n {
                    let s = src.as_ptr().add((first + r) * kv_dim + base);
                    let d = dst.add(r * hd);
                    let mut c = 0;
                    while c + 16 <= hd {
                        o::store_ps(d.add(c), o::cvtph(_mm256_loadu_si256(s.add(c) as *const __m256i)));
                        c += 16;
                    }
                    if c < hd {
                        _mm256_storeu_ps(d.add(c), _mm256_cvtph_ps(_mm_loadu_si128(s.add(c) as *const __m128i)));
                    }
                }
            }

            /// The two accumulators of `R` scores, already added: one query against `R` rows of K.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn dots<const R: usize>(qj: *const f32, k: *const f32, hd: usize) -> [__m256; R] {
                let mut acc = [o::zero_ps(); R];
                let mut c = 0;
                while c + 16 <= hd {
                    let q = o::load_ps(qj.add(c));
                    for r in 0..R {
                        acc[r] = o::fmadd(q, o::load_ps(k.add(r * hd + c)), acc[r]);
                    }
                    c += 16;
                }
                let mut v = [_mm256_setzero_ps(); R];
                for r in 0..R {
                    let (mut a0, a1) = o::halves(acc[r]);
                    if c < hd && !plant(9) {
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(k.add(r * hd + c)), a0);
                    }
                    v[r] = _mm256_add_ps(a0, a1);
                }
                v
            }

            /// The same reduction as `hsum`, for four vectors, times the scale (`vmath::score_tile`).
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn reduce4(v: &[__m256], scale: f32, dst: *mut f32) {
                let mut m = [_mm_setzero_ps(); 4];
                for r in 0..4 {
                    m[r] = _mm_add_ps(_mm256_castps256_ps128(v[r]), _mm256_extractf128_ps(v[r], 1));
                }
                let t01 = _mm_add_ps(_mm_unpacklo_ps(m[0], m[1]), _mm_unpackhi_ps(m[0], m[1]));
                let t23 = _mm_add_ps(_mm_unpacklo_ps(m[2], m[3]), _mm_unpackhi_ps(m[2], m[3]));
                let r01 = _mm_add_ps(t01, _mm_movehl_ps(t01, t01));
                let r23 = _mm_add_ps(t23, _mm_movehl_ps(t23, t23));
                _mm_storeu_ps(dst, _mm_mul_ps(_mm_movelh_ps(r01, r23), _mm_set1_ps(scale)));
            }

            /// `vmath::score_tile`, 8 rows of K at a time (8 independent chains keep two multiply units busy).
            #[target_feature(enable = $feat)]
            pub unsafe fn score_tile(qj: *const f32, k: *const f32, hd: usize, n: usize, scale: f32, dst: *mut f32) {
                let mut t = 0;
                while t + 8 <= n {
                    let v = dots::<8>(qj, k.add(t * hd), hd);
                    let (x, y) = if plant(10) { (4, 0) } else { (0, 4) };
                    reduce4(&v[..4], scale, dst.add(t + x));
                    reduce4(&v[4..], scale, dst.add(t + y));
                    t += 8;
                }
                if t + 4 <= n {
                    let v = dots::<4>(qj, k.add(t * hd), hd);
                    reduce4(&v, scale, dst.add(t));
                    t += 4;
                }
                while t < n {
                    let v = dots::<1>(qj, k.add(t * hd), hd);
                    *dst.add(t) = hsum(v[0]) * scale;
                    t += 1;
                }
            }

            /// `J` heads times `W * 16` dimensions of the weighted sum of V over one converted tile, continuing the sums in `out`.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn pv<const J: usize, const W: usize>(v_rows: *const f32, n: usize, sc: *const f32, np: usize, out: *mut f32, hd: usize) {
                let mut acc = [[o::zero_ps(); W]; J];
                for j in 0..J {
                    for w in 0..W {
                        acc[j][w] = o::load_ps(out.add(j * hd + w * 16));
                    }
                }
                for t in 0..n {
                    let mut v = [o::zero_ps(); W];
                    for w in 0..W {
                        v[w] = o::load_ps(v_rows.add(t * hd + w * 16));
                    }
                    for j in 0..J {
                        let p = o::set1_ps(*sc.add(j * np + t));
                        for w in 0..W {
                            acc[j][w] = if plant(11) { o::add_ps(o::mul_ps(p, v[w]), acc[j][w]) } else { o::fmadd(p, v[w], acc[j][w]) };
                        }
                    }
                }
                for j in 0..J {
                    for w in 0..W {
                        o::store_ps(out.add(j * hd + w * 16), acc[j][w]);
                    }
                }
            }

            /// The weighted sum of V for `J` heads and all their dimensions over one converted tile.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn pv_heads<const J: usize>(v_rows: *const f32, n: usize, sc: *const f32, np: usize, out: *mut f32, hd: usize) {
                let mut c = 0;
                while c + 16 <= hd {
                    let w = ((hd - c) / 16).min(4);
                    let (v, d) = (v_rows.add(c), out.add(c));
                    match w {
                        4 => pv::<J, 4>(v, n, sc, np, d, hd),
                        3 => pv::<J, 3>(v, n, sc, np, d, hd),
                        2 => pv::<J, 2>(v, n, sc, np, d, hd),
                        _ => pv::<J, 1>(v, n, sc, np, d, hd),
                    }
                    c += w * 16;
                }
                if c < hd {
                    pv_tile256::<J, 1>(v_rows.add(c), n, sc, np, out.add(c), hd, 0);
                }
            }

            /// `heads` query heads of one token (weights `np` apart, outputs `hd` apart).
            #[target_feature(enable = $feat)]
            pub unsafe fn pv_tile(v_rows: *const f32, n: usize, sc: *const f32, np: usize, out: *mut f32, hd: usize, heads: usize) {
                let mut j = 0;
                while j + 2 <= heads {
                    pv_heads::<2>(v_rows, n, sc.add(j * np), np, out.add(j * hd), hd);
                    j += 2;
                }
                if j < heads {
                    pv_heads::<1>(v_rows, n, sc.add(j * np), np, out.add(j * hd), hd);
                }
            }

            /// `exp256` on 16 lanes: the same steps.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn exp(x: o::F) -> o::F {
                let x = o::min_ps(o::max_ps(x, o::set1_ps(-87.0)), o::set1_ps(88.0));
                let n = o::round_ps(o::mul_ps(x, o::set1_ps(std::f32::consts::LOG2_E)));
                let r = o::fnmadd(n, o::set1_ps(0.693_359_375), x);
                let r = o::fnmadd(n, o::set1_ps(-2.121_944_4e-4), r);
                let mut p = o::set1_ps(1.0 / 5040.0);
                p = o::fmadd(p, r, o::set1_ps(1.0 / 720.0));
                p = o::fmadd(p, r, o::set1_ps(1.0 / 120.0));
                p = o::fmadd(p, r, o::set1_ps(1.0 / 24.0));
                p = o::fmadd(p, r, o::set1_ps(1.0 / 6.0));
                p = o::fmadd(p, r, o::set1_ps(0.5));
                p = o::fmadd(p, r, o::set1_ps(1.0));
                p = o::fmadd(p, r, o::set1_ps(1.0));
                let e = o::slli32::<23>(o::add32(o::cvt_i32(n), o::set1_32(127)));
                o::mul_ps(p, o::cast_ps(e))
            }

            /// `vmath::softmax_avx2`.
            #[target_feature(enable = $feat)]
            pub unsafe fn softmax(v: &mut [f32]) {
                let n = v.len();
                if n == 0 {
                    return;
                }
                let p = v.as_mut_ptr();
                let mut mw = o::set1_ps(f32::NEG_INFINITY);
                let mut i = 0;
                while i + 16 <= n {
                    mw = o::max_ps(mw, o::load_ps(p.add(i)));
                    i += 16;
                }
                let (lo, hi) = o::halves(mw);
                let mut mv = _mm256_max_ps(lo, hi);
                if i + 8 <= n {
                    mv = _mm256_max_ps(mv, _mm256_loadu_ps(p.add(i)));
                    i += 8;
                }
                let mut max = hmax(mv);
                while i < n {
                    max = max.max(*p.add(i));
                    i += 1;
                }
                let (max16, max8) = (o::set1_ps(max), _mm256_set1_ps(max));
                let mut sv = _mm256_setzero_ps();
                i = 0;
                while i + 16 <= n {
                    let e = exp(o::sub_ps(o::load_ps(p.add(i)), max16));
                    o::store_ps(p.add(i), e);
                    let (lo, hi) = o::halves(e);
                    let (first, second) = if plant(12) { (hi, lo) } else { (lo, hi) };
                    sv = _mm256_add_ps(_mm256_add_ps(sv, first), second);
                    i += 16;
                }
                if i + 8 <= n {
                    let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), max8));
                    _mm256_storeu_ps(p.add(i), e);
                    sv = _mm256_add_ps(sv, e);
                    i += 8;
                }
                let mut sum = hsum(sv);
                if i < n {
                    let mut tmp = [max; 8];
                    for l in 0..n - i {
                        tmp[l] = *p.add(i + l);
                    }
                    let mut e = [0f32; 8];
                    _mm256_storeu_ps(e.as_mut_ptr(), exp256(_mm256_sub_ps(_mm256_loadu_ps(tmp.as_ptr()), max8)));
                    for l in 0..n - i {
                        *p.add(i + l) = e[l];
                        sum += e[l];
                    }
                }
                let inv = 1.0 / sum;
                let inv16 = o::set1_ps(inv);
                i = 0;
                while i + 16 <= n {
                    o::store_ps(p.add(i), o::mul_ps(o::load_ps(p.add(i)), inv16));
                    i += 16;
                }
                while i < n {
                    *p.add(i) *= inv;
                    i += 1;
                }
            }
        }
    };
}

kernels!(z, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni", real, false);
#[cfg(test)]
kernels!(e, "avx2,fma,f16c", emu, true);

// SAFETY of the four doors: the bounds of the functions of the same name in `vmath.rs`, `hd` a multiple of 8, and `Wide::Real` only on a processor that
// passed `x512::detect`.

#[inline]
pub unsafe fn convert_tile(v: Wide, src: &[u16], first: usize, n: usize, kv_dim: usize, base: usize, hd: usize, dst: *mut f32) {
    match v {
        Wide::Real => z::convert_tile(src, first, n, kv_dim, base, hd, dst),
        #[cfg(test)]
        Wide::Emu => e::convert_tile(src, first, n, kv_dim, base, hd, dst),
    }
}
#[inline]
pub unsafe fn score_tile(v: Wide, qj: *const f32, k: *const f32, hd: usize, n: usize, scale: f32, dst: *mut f32) {
    match v {
        Wide::Real => z::score_tile(qj, k, hd, n, scale, dst),
        #[cfg(test)]
        Wide::Emu => e::score_tile(qj, k, hd, n, scale, dst),
    }
}
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pv_tile(v: Wide, v_rows: *const f32, n: usize, sc: *const f32, np: usize, out: *mut f32, hd: usize, heads: usize) {
    match v {
        Wide::Real => z::pv_tile(v_rows, n, sc, np, out, hd, heads),
        #[cfg(test)]
        Wide::Emu => e::pv_tile(v_rows, n, sc, np, out, hd, heads),
    }
}
#[inline]
pub unsafe fn softmax(v: Wide, s: &mut [f32]) {
    match v {
        Wide::Real => z::softmax(s),
        #[cfg(test)]
        Wide::Emu => e::softmax(s),
    }
}

/// The whole block attention with these kernels against the AVX2 ones: two head sizes (one with the odd 8 dimensions), 3 query heads, 3 tokens that see
/// different positions, more than one tile. Equal bits. A few tenths of a millisecond.
pub fn selftest(v: Wide) -> bool {
    let mut z = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let (group, n_kv, g, last) = (3usize, 2usize, 1usize, 44usize);
    for hd in [64usize, 104] {
        let kv_dim = n_kv * hd;
        // f16 values of a middle exponent, both signs
        let mut half = |n: usize| -> Vec<u16> { (0..n).map(|_| (next() as u16 & 0x83FF) | (0x3000 + ((next() % 4) as u16) * 0x400)).collect() };
        let (kc, vc) = (half((last + 1) * kv_dim), half((last + 1) * kv_dim));
        let q: Vec<f32> = (0..3 * group * hd).map(|_| (next() % 20001) as f32 / 10000.0 - 1.0).collect();
        let spans = [(0usize, last - 2), (3, last - 1), (0, last)];
        let stride = last + 1;
        let run = |w: Option<Wide>| {
            let mut out = vec![0f32; 3 * group * hd];
            let mut scores = vec![0f32; 3 * group * stride];
            {
                let mut o: Vec<&mut [f32]> = out.chunks_mut(group * hd).collect();
                // SAFETY: the sizes above are those `attend_block` checks; the caller checked the processor.
                unsafe { super::attend_block_avx2(&q, group * hd, &mut o, &spans, &kc, &vc, g, group, hd, kv_dim, 0.125, 0.0, stride, &mut scores, w) };
            }
            out
        };
        if run(None).iter().zip(&run(Some(v))).any(|(x, y)| x.to_bits() != y.to_bits()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
#[path = "vmath_avx512_tests.rs"]
pub(super) mod tests;
