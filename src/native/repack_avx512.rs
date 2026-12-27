//! The repacked kernels of `repack.rs` (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0, IQ4_NL) with 512-bit registers and VNNI (round a68).
//!
//! **The layout of the weights does not change.** In Q4_K, Q5_K and Q6_K a piece is already 64 bytes: 8 rows of 8 bytes, which AVX2 reads as two
//! halves of 4 rows (and then has to undo the order of the lanes). One 512-bit register holds the 8 rows, so every load, product and scale of the
//! 256-bit kernels is done half as many times. In the formats with blocks of 32 a piece is 32 bytes (8 rows of 4), so a register holds the pieces j
//! and j + 1; one `vpermd` puts the two pieces of a row side by side. That shuffle is done on the WEIGHTS, once for all the activations, and the
//! activation is then a plain broadcast of 8 bytes from memory. A layout of 16 rows would save that shuffle and the sum of the two lanes of a row at
//! the end of a block, but it would need another repacked copy, other tasks and other rules for the rows that are left over: not worth it here.
//!
//! In every register, the 64-bit lane r belongs to row r and holds two i32 sums. At the end of a block the sums of TWO activations are folded into one
//! register, (a: row 2l, a: row 2l+1, b: row 2l, b: row 2l+1) in the 128-bit lane l, and the float step runs once for both.
//!
//! **The same bits as the AVX2 kernels.** The integer sums are exact (the proofs of `repack.rs`; sums that wrap would wrap to the same i32). The float
//! steps of one output (row, activation) are the same ones in the same order: per block one `fmadd` of (d * dx) and the sum, and for Q4_K and Q5_K one
//! `fnmadd` of (dmin * dx) and the sum of the minimums. Only the lane where they happen differs. The signed formats (Q8_0, IQ4_NL) have no
//! `vpsignb` at 512 bits: the weights are used as w + 128 (u8) and 128 times the sum of the activation is taken off, exact as well (`vpdpbusd` does not
//! saturate). This needs `bsums`, which `Act::new` always fills for these formats; `Repacked::gemm32` checks and keeps the old kernel without them.
//!
//! Bounds of the `vpdpwssd` steps (they read the low i16 of a sum): Q4_K, one sub-block, 16 products in an i32: 16*15*128 = 30720; Q5_K, half a sub-block,
//! 8 products: 8*31*128 = 31744; both < 32768. Q6_K keeps the two `maddubs` of AVX2 (32256, see `repack.rs`).
use super::kernels::Act;
use super::repack::{Kind32, BB, BB5, BB6, OFF5_QH, OFF6_Q, OFF6_SC, OFF_MN, OFF_QS, OFF_SC};
use super::x512::Wide;
use std::arch::x86_64::*;

const fn scale_mask() -> [u8; 64] {
    // the scale of row r (byte r of the 8 broadcast ones) in the low byte of its two i32 lanes
    let mut m = [0x80u8; 64];
    let mut r = 0;
    while r < 8 {
        m[8 * r] = r as u8;
        m[8 * r + 4] = r as u8;
        r += 1;
    }
    m
}
static SCALE_MASK: [u8; 64] = scale_mask();

const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7]; // lane order of the scales and minimums of the K formats (`repack.rs`); its own inverse

const fn scale_mask6(e: usize) -> [u8; 32] {
    // the scale e (0, 1) of the pair of row r, four times
    let mut m = [0u8; 32];
    let mut r = 0;
    while r < 8 {
        let mut j = 0;
        while j < 4 {
            m[4 * r + j] = (2 * PERM[r] + e) as u8;
            j += 1;
        }
        r += 1;
    }
    m
}
static SCALE_MASK6: [[u8; 32]; 2] = [scale_mask6(0), scale_mask6(1)];
/// Dwords of two pieces of 8 rows -> the two pieces of row 0, of row 1, ...
static ROWS_TOGETHER: [i32; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
/// Every dword of the low half twice.
static TWICE: [i32; 16] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];

/// Two runs of 8 pairs of bytes (a pair per lane of `PERM`) -> 32 bytes, row after row: the pair of the first run, the pair of the second.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn rows_of_pairs(p: *const u8) -> __m256i {
    let a = _mm_loadu_si128(p as *const __m128i);
    let b = _mm_loadu_si128(p.add(16) as *const __m128i);
    let lo = _mm_unpacklo_epi16(a, b); // rows 0 1 4 5
    let hi = _mm_unpackhi_epi16(a, b); // rows 2 3 6 7
    _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi))
}

/// The 8 f16 scales of a block, each pair of rows twice: (2l, 2l+1, 2l, 2l+1) for l = 0..4. `K`: they are stored in the order `PERM`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scales_twice<const K: bool>(p: *const u8) -> __m256i {
    let idx = if K { _mm256_setr_epi32(0, 0, 2, 2, 1, 1, 3, 3) } else { _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3) };
    _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_loadu_si128(p as *const __m128i)), idx)
}

#[inline(always)]
unsafe fn i64_at(p: *const i8) -> i64 {
    (p as *const i64).read_unaligned()
}

macro_rules! kernels {
    ($name:ident, $feat:literal, $o:ident, $plants:literal) => {
        mod $name {
            use super::*;
            use crate::native::x512::$o as o;

            /// The planted defects exist only in the test copy, so that they cost nothing in the kernels that are timed.
            #[inline(always)]
            fn plant(n: u32) -> bool {
                $plants && crate::native::x512::plant(n)
            }

            /// The sums of `a` and `b` over the two i32 lanes of every row, as (a, a, b, b) per 128 bits (see the top of the file).
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn fold(a: o::I, b: o::I) -> o::I {
                o::add32(o::shuf::<0x88>(a, b), o::shuf::<0xDD>(a, b))
            }

            /// The results of the pairs of activations. With an odd `N` the last pair is the last activation twice.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn put<const N: usize>(acc: &[o::F; 4], out: &mut [[f32; 8]; N]) {
                for p in 0..N.div_ceil(2) {
                    let (a, b) = o::split(acc[p]);
                    _mm256_storeu_ps(out[2 * p].as_mut_ptr(), a);
                    _mm256_storeu_ps(out[(2 * p + 1).min(N - 1)].as_mut_ptr(), b);
                }
            }

            /// Q8_0 (K = 0), Q4_0 (K = 1), Q5_0 (K = 2), IQ4_NL (K = 3).
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm32<const N: usize, const K: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let dsec = Kind32::dsec(nb);
                let qbytes = [256usize, 128, 160, 128][K];
                let m4 = o::set1_8(0x0F);
                let h80 = o::set1_8(-128);
                let rows = o::load(ROWS_TOGETHER.as_ptr() as *const u8);
                let twice = o::load(TWICE.as_ptr() as *const u8);
                let tab = o::xor(o::bc128(_mm_loadu_si128(crate::native::ggml_tables::KVALUES_IQ4NL.as_ptr() as *const __m128i)), h80);
                // minus the offset of the weights, for the two sums of 16 of the block, in one of the two lanes of a row
                let off = [if plant(1) { 0i16 } else { -128 }, -8, -16, -128][K] as u16 as i64;
                let off = o::set1_64(off | off << 16);
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let bsp: [*const i32; N] = std::array::from_fn(|k| a[k].bsums.as_ptr() as *const i32);
                let mut acc = [o::zero_ps(); 4];
                for i in 0..nb {
                    let dv = o::cvtph(scales_twice::<false>(w.add(i * 16)));
                    let qb = w.add(dsec + i * qbytes);
                    // wv[j]: the pieces 2j and 2j+1 (elements 8j..8j+8) of the 8 rows
                    let mut wv = [o::zero(); 4];
                    if K == 0 {
                        for j in 0..4 {
                            let v = o::xor(o::load(qb.add(64 * j)), h80);
                            wv[j] = if plant(2) { v } else { o::perm32(rows, v) };
                        }
                    } else {
                        let hq = if K == 2 { o::perm32(twice, o::from256(_mm256_loadu_si256(qb.add(128) as *const __m256i))) } else { o::zero() };
                        for c in 0..2 {
                            let v = o::perm32(rows, o::load(qb.add(64 * c)));
                            let mut lo = o::and(v, m4);
                            let mut hi = o::and(o::srli16::<4>(v), m4);
                            if K == 2 {
                                // the 5th bit of piece j is the bit j of every byte: a rotation by 4 - j takes it to bit 4
                                let bit = |j: i64| o::and(o::rolv32(hq, o::set1_64(((4 - j) & 31) | (((3 - j) & 31) << 32))), o::set1_8(0x10));
                                let j = 2 * c as i64;
                                lo = o::or(lo, bit(j));
                                hi = o::or(hi, bit(if plant(3) { j } else { j + 4 }));
                            }
                            if K == 3 {
                                lo = o::shuffle8(tab, lo);
                                hi = o::shuffle8(tab, hi);
                            }
                            wv[c] = lo;
                            wv[c + 2] = hi;
                        }
                    }
                    let mut s = [o::zero(); N];
                    for k in 0..N {
                        let x = qp[k].add(i * 32);
                        let mut t = o::dpwssd(o::zero(), off, o::set1_32(bsp[k].add(i).read_unaligned()));
                        for j in 0..4 {
                            t = o::dpbusd(t, wv[j], o::set1_64(i64_at(x.add(8 * j))));
                        }
                        s[k] = t;
                    }
                    for p in 0..N.div_ceil(2) {
                        let (ka, kb) = (2 * p, (2 * p + 1).min(N - 1));
                        let dx = o::two(*dp[ka].add(i), *dp[if plant(7) { ka } else { kb }].add(i));
                        acc[p] = o::fmadd(o::mul_ps(dv, dx), o::cvt_ps(fold(s[ka], s[kb])), acc[p]);
                    }
                }
                put::<N>(&acc, out);
            }

            /// Q4_K and Q5_K.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm<const N: usize, const Q5: bool>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let m4 = o::set1_8(0x0F);
                let m10 = o::set1_8(0x10);
                let scm = o::load(SCALE_MASK.as_ptr());
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let bpp: [*const i8; N] = std::array::from_fn(|k| a[k].bp.as_ptr() as *const i8);
                let mut acc = [o::zero_ps(); 4];
                for i in 0..nb {
                    let blk = w.add(i * if Q5 { BB5 } else { BB });
                    let dv = o::cvtph(scales_twice::<true>(blk));
                    let dminv = if plant(8) { o::cvtph(scales_twice::<false>(blk.add(16))) } else { o::cvtph(scales_twice::<true>(blk.add(16))) };
                    // the pairs of minimums p = 0, 1 of every row, then p = 2, 3
                    let mn01 = o::cvt_u8_16(rows_of_pairs(blk.add(OFF_MN)));
                    let mn23 = o::cvt_u8_16(rows_of_pairs(blk.add(OFF_MN + 32)));
                    let mut s = [o::zero(); N];
                    for g in 0..4 {
                        let mut wlo = [o::zero(); 4];
                        let mut whi = [o::zero(); 4];
                        for step in 0..4 {
                            let q = o::load(blk.add(OFF_QS + (g * 4 + step) * 64));
                            wlo[step] = o::and(q, m4);
                            whi[step] = o::and(o::srli16::<4>(q), m4);
                            if Q5 {
                                // the 5th bits: bit 2g of the same 8 bytes for the low nibbles, bit 2g + 1 for the high ones, both to bit 4
                                let qh = o::load(blk.add(OFF5_QH + step * 64));
                                let (b0, b1) = (2 * g as i32, 2 * g as i32 + 1);
                                let l = if b0 <= 4 { o::sll16(qh, _mm_cvtsi32_si128(4 - b0)) } else { o::srl16(qh, _mm_cvtsi32_si128(b0 - 4)) };
                                let h = if b1 <= 4 { o::sll16(qh, _mm_cvtsi32_si128(4 - b1)) } else { o::srl16(qh, _mm_cvtsi32_si128(b1 - 4)) };
                                wlo[step] = o::or(wlo[step], o::and(l, m10));
                                whi[step] = o::or(whi[step], o::and(h, m10));
                            }
                        }
                        let sc0 = o::shuffle8(o::set1_64(i64_at(blk.add(OFF_SC + 16 * g) as *const i8)), scm);
                        let sc1 = if plant(4) { sc0 } else { o::shuffle8(o::set1_64(i64_at(blk.add(OFF_SC + 16 * g + 8) as *const i8)), scm) };
                        // steps whose sum fits an i16 before the scale: a whole sub-block (Q4_K), half of it (Q5_K)
                        let run = if Q5 && !plant(5) { 2 } else { 4 };
                        for k in 0..N {
                            let xp = qp[k].add(i * 256 + g * 64);
                            let mut from = 0;
                            while from < 4 {
                                let (mut tl, mut th) = (o::zero(), o::zero());
                                for step in from..from + run {
                                    tl = o::dpbusd(tl, wlo[step], o::set1_64(i64_at(xp.add(8 * step))));
                                    th = o::dpbusd(th, whi[step], o::set1_64(i64_at(xp.add(32 + 8 * step))));
                                }
                                s[k] = o::dpwssd(o::dpwssd(s[k], tl, sc0), th, sc1);
                                from += run;
                            }
                        }
                    }
                    let mut m = [o::zero(); N];
                    for k in 0..N {
                        let bp = bpp[k].add(i * 16);
                        m[k] = o::dpwssd(o::madd(mn01, o::set1_64(i64_at(bp))), mn23, o::set1_64(i64_at(bp.add(8))));
                    }
                    for p in 0..N.div_ceil(2) {
                        let (ka, kb) = (2 * p, (2 * p + 1).min(N - 1));
                        let dx = o::two(*dp[ka].add(i), *dp[if plant(7) { ka } else { kb }].add(i));
                        acc[p] = o::fmadd(o::mul_ps(dv, dx), o::cvt_ps(fold(s[ka], s[kb])), acc[p]);
                        acc[p] = o::fnmadd(o::mul_ps(dminv, dx), o::cvt_ps(fold(m[ka], m[kb])), acc[p]);
                    }
                }
                put::<N>(&acc, out);
            }

            /// Q6_K.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm6<const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let m4 = o::set1_8(0x0F);
                let m30 = o::set1_8(0x30);
                let masks: [__m256i; 2] = [_mm256_loadu_si256(SCALE_MASK6[0].as_ptr() as *const __m256i), _mm256_loadu_si256(SCALE_MASK6[1].as_ptr() as *const __m256i)];
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let bsp: [*const i8; N] = std::array::from_fn(|k| a[k].bsums.as_ptr() as *const i8);
                let mut acc = [o::zero_ps(); 4];
                for i in 0..nb {
                    let blk = w.add(i * BB6);
                    let dv = o::cvtph(scales_twice::<true>(blk));
                    let mut s = [o::zero(); N];
                    for n in 0..2 {
                        for cc in 0..2 {
                            // the two pieces of 8 positions of a scale group, in the 4 parts
                            let mut wv = [[o::zero(); 4]; 2];
                            for ci in 0..2 {
                                let base = blk.add(OFF6_Q + (n * 4 + cc * 2 + ci) * 192);
                                let (q0, q1, qh) = (o::load(base), o::load(base.add(64)), o::load(base.add(128)));
                                wv[ci][0] = o::or(o::and(q0, m4), o::and(o::slli16::<4>(qh), m30));
                                wv[ci][1] = o::or(o::and(q1, m4), o::and(o::slli16::<2>(qh), m30));
                                wv[ci][2] = o::or(o::and(o::srli16::<4>(q0), m4), o::and(qh, m30));
                                wv[ci][3] = o::or(o::and(o::srli16::<4>(q1), m4), o::and(o::srli16::<2>(qh), m30));
                            }
                            let mut scv = [o::zero(); 4];
                            for p in 0..4 {
                                let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(blk.add(OFF6_SC + 16 * (n * 4 + p)) as *const __m128i));
                                scv[p] = o::cvt_i8_16(_mm256_shuffle_epi8(v, masks[if plant(6) { 0 } else { cc }]));
                            }
                            for k in 0..N {
                                let xp = qp[k].add(i * 256 + n * 128 + cc * 16);
                                for p in 0..4 {
                                    let x0 = o::set1_64(i64_at(xp.add(p * 32)));
                                    let x1 = o::set1_64(i64_at(xp.add(p * 32 + 8)));
                                    let t = o::add16(o::maddubs(wv[0][p], x0), o::maddubs(wv[1][p], x1));
                                    s[k] = o::dpwssd(s[k], t, scv[p]);
                                }
                            }
                        }
                    }
                    // the 32 of (q - 32): 32 times the scales by the sums of 16 of the activation
                    let mut sp = [o::zero(); 4];
                    for q in 0..4 {
                        sp[q] = o::cvt_i8_16(rows_of_pairs(blk.add(OFF6_SC + 32 * q)));
                    }
                    for k in 0..N {
                        let bs = bsp[k].add(i * 32);
                        let mut c = o::zero();
                        for q in 0..4 {
                            c = o::dpwssd(c, sp[q], o::set1_64(i64_at(bs.add(8 * q))));
                        }
                        s[k] = o::sub32(s[k], o::slli32::<5>(c));
                    }
                    for p in 0..N.div_ceil(2) {
                        let (ka, kb) = (2 * p, (2 * p + 1).min(N - 1));
                        let dx = o::two(*dp[ka].add(i), *dp[if plant(7) { ka } else { kb }].add(i));
                        acc[p] = o::fmadd(o::mul_ps(dv, dx), o::cvt_ps(fold(s[ka], s[kb])), acc[p]);
                    }
                }
                put::<N>(&acc, out);
            }
        }
    };
}

kernels!(z, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni", real, false);
#[cfg(test)]
kernels!(e, "avx2,fma,f16c", emu, true);

/// SAFETY of the three doors: the caller checked the sizes (as for `repack::x86`; `gemm32` also needs `2 * nb` sums of 16 in every activation, for every
/// format), and `Wide::Real` only comes from a processor that passed `x512::detect`. `N` is at most 8.
#[inline]
pub unsafe fn gemm32<const N: usize, const K: usize>(v: Wide, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    match v {
        Wide::Real => z::gemm32::<N, K>(w, nb, a, out),
        #[cfg(test)]
        Wide::Emu => e::gemm32::<N, K>(w, nb, a, out),
    }
}
#[inline]
pub unsafe fn gemm<const N: usize, const Q5: bool>(v: Wide, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    match v {
        Wide::Real => z::gemm::<N, Q5>(w, nb, a, out),
        #[cfg(test)]
        Wide::Emu => e::gemm::<N, Q5>(w, nb, a, out),
    }
}
#[inline]
pub unsafe fn gemm6<const N: usize>(v: Wide, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    match v {
        Wide::Real => z::gemm6::<N>(w, nb, a, out),
        #[cfg(test)]
        Wide::Emu => e::gemm6::<N>(w, nb, a, out),
    }
}

struct Rand(u64);
impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// `n` activations of `nb` blocks of 256 for the self-test and the timing: random values, consistent sums.
fn random_acts(z: &mut Rand, n: usize, nb: usize) -> Vec<Act> {
    (0..n)
        .map(|_| {
            let q: Vec<i8> = (0..nb * 256).map(|_| ((z.next() % 255) as i32 - 127) as i8).collect();
            let d: Vec<f32> = (0..nb * 8).map(|_| (z.next() % 1000) as f32 / 4096.0 + 0.001).collect();
            let bsums: Vec<i16> = q.chunks(16).map(|c| c.iter().map(|&x| x as i16).sum()).collect();
            // `bp` pairs the sums of 32
            let bp: Vec<i32> = bsums.chunks(4).map(|c| ((c[0] + c[1]) as u16 as u32 | ((c[2] + c[3]) as u16 as u32) << 16) as i32).collect();
            Act { q, d, bsums, bp }
        })
        .collect()
}

/// Random weights of `groups` groups of `gb` bytes, with `scales` finite f16 values at the start of every `step` bytes of a group.
fn random_weights(z: &mut Rand, groups: usize, gb: usize, step: usize, scales: usize) -> Vec<u8> {
    let mut w: Vec<u8> = (0..groups * gb).map(|_| z.next() as u8).collect();
    for g in 0..groups {
        let mut at = g * gb;
        while at < (g + 1) * gb {
            for j in 0..scales {
                let b = &mut w[at + 2 * j + 1];
                *b = 0x28 | (*b & 0x83); // a middle exponent: finite, either sign
            }
            at += step;
        }
    }
    w
}

/// The seven formats with `N` activations: does `v` give the bits of the AVX2 kernels? `w`: `nb` blocks of Q4_K, Q5_K, Q6_K and of the 32-column formats.
/// SAFETY: the sizes above, activations of `nb` blocks of 256 with their sums, and a processor that has what `v` needs.
unsafe fn same_bits<const N: usize>(v: Wide, w: &[Vec<u8>; 4], nb: usize, a: &[&Act; N]) -> bool {
    use super::repack::x86;
    let [k4, k5, k6, b32] = [w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr()];
    let mut p = [[[0f32; 8]; N]; 7];
    let mut q = [[[1f32; 8]; N]; 7];
    x86::gemm::<N, false>(k4, nb, a, &mut p[0]);
    gemm::<N, false>(v, k4, nb, a, &mut q[0]);
    x86::gemm::<N, true>(k5, nb, a, &mut p[1]);
    gemm::<N, true>(v, k5, nb, a, &mut q[1]);
    x86::gemm6::<N>(k6, nb, a, &mut p[2]);
    gemm6::<N>(v, k6, nb, a, &mut q[2]);
    x86::gemm32::<N, 0>(b32, nb, a, &mut p[3]);
    gemm32::<N, 0>(v, b32, nb, a, &mut q[3]);
    x86::gemm32::<N, 1>(b32, nb, a, &mut p[4]);
    gemm32::<N, 1>(v, b32, nb, a, &mut q[4]);
    x86::gemm32::<N, 2>(b32, nb, a, &mut p[5]);
    gemm32::<N, 2>(v, b32, nb, a, &mut q[5]);
    x86::gemm32::<N, 3>(b32, nb, a, &mut p[6]);
    gemm32::<N, 3>(v, b32, nb, a, &mut q[6]);
    p.iter().flatten().flatten().zip(q.iter().flatten().flatten()).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Every kernel against its AVX2 twin on random weights: 3 blocks; 8, 4 and 1 activations; equal bits. Well under a millisecond.
pub fn selftest(v: Wide) -> bool {
    let mut z = Rand(0x9E37_79B9_7F4A_7C15);
    let nb = 3usize;
    let acts = random_acts(&mut z, 8, nb);
    let gb32 = Kind32::dsec(nb) + nb * 256; // the scales of all the blocks come first; Q8_0 has the most bytes of weights
    let w = [
        random_weights(&mut z, 1, nb * BB, BB, 16),
        random_weights(&mut z, 1, nb * BB5, BB5, 16),
        random_weights(&mut z, 1, nb * BB6, BB6, 8),
        random_weights(&mut z, 1, gb32, gb32, 8 * nb),
    ];
    // SAFETY: the weights and the activations have the sizes `same_bits` asks for; the caller checked the processor.
    unsafe { same_bits::<8>(v, &w, nb, &std::array::from_fn(|k| &acts[k])) && same_bits::<4>(v, &w, nb, &std::array::from_fn(|k| &acts[k + 3])) && same_bits::<1>(v, &w, nb, &[&acts[5]]) }
}

/// What the timing of the start saw: all the threads together, billions of products a second.
pub struct Race {
    pub g256: f64,
    pub g512: f64,
    pub threads: usize,
}

/// 256 against 512 bits on Q4_K, 8 activations, on all the threads at the same time (the clock of a processor depends on how many cores use the wide
/// registers). Four phases by the clock on the wall (256, 512, 256, 512), each 0.7 ms for the clock of the processor to settle and 1 ms that counts; the
/// better of the two phases of a size stands. About 7 ms in total, once per process. No thread waits for another one.
pub fn race(base: super::repack_vnni::Vnni) -> Race {
    use std::time::{Duration, Instant};
    let threads = if rayon::current_thread_index().is_some() { rayon::current_num_threads() } else { std::thread::available_parallelism().map_or(1, |n| n.get()) }.max(1);
    let (nb, groups) = (4usize, 16usize);
    let mut z = Rand(0xA68_5EED_0000_0001);
    let acts = random_acts(&mut z, 8, nb);
    let w = random_weights(&mut z, groups, nb * BB, BB, 16); // 74 KB: the second-level cache
    let macs = (8 * 8 * nb * 256) as f64;
    let start = Instant::now() + Duration::from_micros(200);
    let one = || {
        let a8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let mut o = [[0f32; 8]; 8];
        let mut best = [0f64; 2];
        let mut g = 0usize;
        for phase in 0..4u32 {
            let begin = start + Duration::from_micros(1700) * phase;
            let (count, end) = (begin + Duration::from_micros(700), begin + Duration::from_micros(1700));
            let (mut from, mut n): (Option<Instant>, u64) = (None, 0);
            loop {
                let now = Instant::now();
                if from.is_none() && now >= count {
                    from = Some(now);
                }
                if now >= end {
                    if let Some(f) = from {
                        let dt = (now - f).as_secs_f64();
                        if n > 0 && dt > 0.0 {
                            let i = (phase % 2) as usize;
                            best[i] = best[i].max(n as f64 * macs / dt / 1e9);
                        }
                    }
                    break;
                }
                let p = w[g * nb * BB..(g + 1) * nb * BB].as_ptr();
                // SAFETY: a whole group of `nb` blocks, activations of `nb` blocks with their sums; the caller of `race` checked both instruction sets.
                unsafe {
                    if phase % 2 == 0 {
                        super::repack_vnni::gemm::<8, false>(base, p, nb, &a8, &mut o);
                    } else {
                        gemm::<8, false>(Wide::Real, p, nb, &a8, &mut o);
                    }
                }
                std::hint::black_box(&mut o);
                g = (g + 1) % groups;
                n += from.is_some() as u64;
            }
        }
        best
    };
    let mut sum = [0f64; 2];
    let mut ran = 1;
    std::thread::scope(|s| {
        let hs: Vec<_> = (1..threads).filter_map(|_| std::thread::Builder::new().spawn_scoped(s, &one).ok()).collect();
        ran += hs.len();
        let mine = one();
        for r in std::iter::once(mine).chain(hs.into_iter().map(|h| h.join().unwrap_or([0.0; 2]))) {
            sum[0] += r[0];
            sum[1] += r[1];
        }
    });
    Race { g256: sum[0], g512: sum[1], threads: ran }
}

#[cfg(test)]
#[path = "repack_avx512_tests.rs"]
mod tests;
