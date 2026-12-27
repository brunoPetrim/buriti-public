//! Repacked kernels of `repack.rs` (Q8_0, Q4_0, Q5_0, IQ4_NL, Q4_K, Q5_K, Q6_K) for x86 processors with the VNNI instructions
//! (ROADMAP-PERFORMANCE P20): Intel from the 10th and 11th (AVX-512 VNNI) and 12th generation (AVX-VNNI), AMD from Zen 4.
//!
//! Only the INTEGER part changes. `vpdpbusd` adds four u8 x i8 products to an i32 in one instruction, without saturation, where AVX2
//! needs `maddubs`, `madd` and `add`; `vpdpwssd` does the same for two i16 products. The sums of `repack.rs` are exact (the proofs
//! at the top of that file), so the sums here are the same integers in another order, and the float operations are the same ones in the
//! same order: the answer is EQUAL BIT FOR BIT to the AVX2 kernels. The layout of the weights does not change either.
//!
//! The registers stay at 256 bits here; `repack_avx512.rs` (round a68) has the 512-bit copies over the same layout. AMX is not
//! used (llama.cpp uses it on servers that have it).
//!
//! The development machine has no VNNI: the third copy of the kernels (`emu`, tests only) runs the same code with the two instructions
//! written in AVX2, and the real ones are run by the tests on any machine that has them (the CI prints which).
//! `BURITI_NO_VNNI=1` (environment only) turns them off.
use super::kernels::Act;
use super::repack::{BB, BB5, BB6, OFF5_QH, OFF6_Q, OFF6_SC, OFF_MN, OFF_QS, OFF_SC};
use std::arch::x86_64::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Vnni {
    /// VEX encoding, 256 bits (12th generation Intel Core and later, Zen 5).
    Avx,
    /// EVEX encoding, 256 bits (AVX-512 VNNI with VL).
    Avx512,
    /// The same code over AVX2, for the tests.
    #[cfg(test)]
    Emu,
}

/// What the processor has, without looking at the switch.
pub fn detect() -> Option<Vnni> {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")) {
        return None;
    }
    if std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl") {
        return Some(Vnni::Avx512);
    }
    if std::is_x86_feature_detected!("avxvnni") {
        return Some(Vnni::Avx);
    }
    None
}

fn switch_off(v: Option<std::ffi::OsString>) -> bool {
    v.is_some_and(|v| !v.is_empty() && v != "0")
}

#[cfg(test)]
thread_local! {
    /// Test only: `Some(x)` replaces the decision of the process on this thread.
    pub(super) static FORCE: std::cell::Cell<Option<Option<Vnni>>> = const { std::cell::Cell::new(None) };
}

/// The kernels of this process: decided once, after a self-test against the AVX2 ones.
#[inline]
pub fn level() -> Option<Vnni> {
    #[cfg(test)]
    if let Some(f) = FORCE.with(|c| c.get()) {
        return f;
    }
    static V: OnceLock<Option<Vnni>> = OnceLock::new();
    *V.get_or_init(|| {
        if crate::native::force_generic() || switch_off(std::env::var_os("BURITI_NO_VNNI")) {
            return None;
        }
        let v = detect()?;
        if !selftest(v) {
            eprintln!("[native] x86 VNNI kernels: they failed the self-test on this processor; the AVX2 kernels stay in use");
            return None;
        }
        eprintln!("[native] x86 kernels: AVX2 with {}", if v == Vnni::Avx512 { "AVX-512 VNNI (256-bit)" } else { "AVX-VNNI" });
        Some(v)
    })
}

/// Test-only planted defects, `BURITI_PLANT_A67_VNNI=1..7` (table in tools/plants.js), read once per process.
#[cfg(test)]
fn plant(n: u32) -> bool {
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A67_VNNI").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod emulated {
    use std::arch::x86_64::*;
    /// `vpdpbusd` in AVX2: the four products of each i32 through i16, never saturating.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpbusd_emu(s: __m256i, u: __m256i, i: __m256i) -> __m256i {
        let ones = _mm256_set1_epi16(1);
        // even and odd bytes apart: one u8 x i8 product per i16, |.| <= 255*128 = 32640
        let ue = _mm256_and_si256(u, _mm256_set1_epi16(0xFF));
        let uo = _mm256_srli_epi16(u, 8);
        let ie = _mm256_srai_epi16(_mm256_slli_epi16(i, 8), 8);
        let io = _mm256_srai_epi16(i, 8);
        let e = _mm256_madd_epi16(_mm256_mullo_epi16(ue, ie), ones);
        let o = _mm256_madd_epi16(_mm256_mullo_epi16(uo, io), ones);
        _mm256_add_epi32(s, _mm256_add_epi32(e, o))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpwssd_emu(s: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi32(s, _mm256_madd_epi16(a, b))
    }
}

#[cfg(test)]
use emulated::{dpbusd_emu, dpwssd_emu};

macro_rules! kernels {
    ($name:ident, $feat:literal, $dpbusd:ident, $dpwssd:ident, $plants:literal) => {
        pub(super) mod $name {
            use super::*;
            use crate::native::repack::x86::{hibit, qbit4};
            use super::{$dpbusd as dpbusd, $dpwssd as dpwssd};
            /// The planted defects exist only in the test copy, so that they cost nothing in the kernels that are timed.
            #[inline(always)]
            fn plant(n: u32) -> bool {
                $plants && super::plant(n)
            }

            /// Q8_0 (K = 0), Q4_0 (K = 1), Q5_0 (K = 2), IQ4_NL (K = 3); see `repack::x86::gemm32`.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm32<const N: usize, const K: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let dsec = crate::native::repack::Kind32::dsec(nb);
                let qbytes = [256usize, 128, 160, 128][K];
                let m4 = _mm256_set1_epi8(0x0F);
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let bsp: [*const i16; N] = std::array::from_fn(|k| a[k].bsums.as_ptr());
                let mut acc = [_mm256_setzero_ps(); N];
                for i in 0..nb {
                    let dv = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * 16) as *const __m128i));
                    let qb = w.add(dsec + i * qbytes);
                    let mut s = [_mm256_setzero_si256(); N];
                    if K == 0 {
                        for j in 0..8 {
                            let wv = _mm256_loadu_si256(qb.add(32 * j) as *const __m256i);
                            let aw = _mm256_sign_epi8(wv, wv);
                            for k in 0..N {
                                let x = _mm256_set1_epi32((qp[k].add(i * 32 + 4 * j) as *const i32).read_unaligned());
                                let sx = if plant(1) { x } else { _mm256_sign_epi8(x, wv) };
                                s[k] = dpbusd(s[k], aw, sx);
                            }
                        }
                    } else if K == 3 {
                        let tab = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::native::ggml_tables::KVALUES_IQ4NL.as_ptr() as *const __m128i));
                        for c in 0..4 {
                            let v = _mm256_loadu_si256(qb.add(32 * c) as *const __m256i);
                            let wlo = _mm256_shuffle_epi8(tab, _mm256_and_si256(v, m4));
                            let whi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
                            let alo = _mm256_sign_epi8(wlo, wlo);
                            let ahi = _mm256_sign_epi8(whi, if plant(2) { wlo } else { whi });
                            for k in 0..N {
                                let xl = _mm256_set1_epi32((qp[k].add(i * 32 + 4 * c) as *const i32).read_unaligned());
                                let xh = _mm256_set1_epi32((qp[k].add(i * 32 + 4 * (c + 4)) as *const i32).read_unaligned());
                                s[k] = dpbusd(s[k], alo, _mm256_sign_epi8(xl, wlo));
                                s[k] = dpbusd(s[k], ahi, _mm256_sign_epi8(xh, whi));
                            }
                        }
                    } else {
                        let hq = if K == 2 { _mm256_loadu_si256(qb.add(128) as *const __m256i) } else { _mm256_setzero_si256() };
                        for c in 0..4 {
                            let v = _mm256_loadu_si256(qb.add(32 * c) as *const __m256i);
                            let mut wlo = _mm256_and_si256(v, m4);
                            let mut whi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                            if K == 2 {
                                wlo = _mm256_or_si256(wlo, hibit(hq, c));
                                whi = _mm256_or_si256(whi, hibit(hq, if plant(3) { c } else { c + 4 }));
                            }
                            for k in 0..N {
                                let xl = _mm256_set1_epi32((qp[k].add(i * 32 + 4 * c) as *const i32).read_unaligned());
                                let xh = _mm256_set1_epi32((qp[k].add(i * 32 + 4 * (c + 4)) as *const i32).read_unaligned());
                                s[k] = dpbusd(s[k], wlo, xl);
                                s[k] = dpbusd(s[k], whi, xh);
                            }
                        }
                        let off = if K == 1 && !plant(4) { 8 } else { 16 };
                        for k in 0..N {
                            let sx = *bsp[k].add(2 * i) as i32 + *bsp[k].add(2 * i + 1) as i32;
                            s[k] = _mm256_sub_epi32(s[k], _mm256_set1_epi32(off * sx));
                        }
                    }
                    for k in 0..N {
                        let dx = _mm256_set1_ps(*dp[k].add(i));
                        acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv, dx), _mm256_cvtepi32_ps(s[k]), acc[k]);
                    }
                }
                for k in 0..N {
                    _mm256_storeu_ps(out[k].as_mut_ptr(), acc[k]);
                }
            }

            /// Q4_K and Q5_K; see `repack::x86::gemm`. The sum of one sub-block has 16 products per i32 lane: at most 16*15*128 = 30720 for
            /// Q4_K, which still fits the low i16 of the lane, so `dpwssd` with the scale in the low half (and 0 in the high half) multiplies
            /// it; for Q5_K it reaches 63488 and needs the full 32-bit multiplication.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm<const N: usize, const Q5: bool>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let m4 = _mm256_set1_epi8(0x0F);
                // for the half h (rows 4h..4h+3): the scale of the row as an i32, twice (its two lanes)
                let mut masks = [_mm256_setzero_si256(); 2];
                for h in 0..2 {
                    let mut m = [0x80u8; 32];
                    for lane in 0..2 {
                        for j in 0..4 {
                            m[lane * 16 + 4 * j] = (4 * h + 2 * lane + j / 2) as u8;
                        }
                    }
                    masks[h] = _mm256_loadu_si256(m.as_ptr() as *const __m256i);
                }
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let bpp: [*const i32; N] = std::array::from_fn(|k| a[k].bp.as_ptr());
                let mut acc = [_mm256_setzero_ps(); N];
                for i in 0..nb {
                    let blk = w.add(i * if Q5 { BB5 } else { BB });
                    let dv = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
                    let dminv = _mm256_cvtph_ps(_mm_loadu_si128(blk.add(16) as *const __m128i));
                    let mut mnv = [_mm256_setzero_si256(); 4];
                    for p in 0..4 {
                        mnv[p] = _mm256_cvtepu8_epi16(_mm_loadu_si128(blk.add(OFF_MN + 16 * p) as *const __m128i));
                    }
                    let mut sums = [[_mm256_setzero_si256(); 2]; N];
                    for g in 0..4 {
                        let mut wlo = [[_mm256_setzero_si256(); 2]; 4];
                        let mut whi = [[_mm256_setzero_si256(); 2]; 4];
                        for step in 0..4 {
                            for h in 0..2 {
                                let q = _mm256_loadu_si256(blk.add(OFF_QS + (g * 4 + step) * 64 + h * 32) as *const __m256i);
                                wlo[step][h] = _mm256_and_si256(q, m4);
                                whi[step][h] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                                if Q5 {
                                    let qh = _mm256_loadu_si256(blk.add(OFF5_QH + step * 64 + h * 32) as *const __m256i);
                                    wlo[step][h] = _mm256_or_si256(wlo[step][h], qbit4(qh, 2 * g));
                                    whi[step][h] = _mm256_or_si256(whi[step][h], qbit4(qh, 2 * g + 1));
                                }
                            }
                        }
                        let mut scv = [[_mm256_setzero_si256(); 2]; 2];
                        for t in 0..2 {
                            let v = _mm256_broadcastsi128_si256(_mm_loadl_epi64(blk.add(OFF_SC + 8 * (2 * g + t)) as *const __m128i));
                            for h in 0..2 {
                                scv[t][h] = _mm256_shuffle_epi8(v, masks[h]);
                            }
                        }
                        for k in 0..N {
                            let xp = qp[k].add(i * 256 + g * 64);
                            let mut tl = [_mm256_setzero_si256(); 2];
                            let mut th = [_mm256_setzero_si256(); 2];
                            for step in 0..4 {
                                let xl = _mm256_set1_epi64x((xp.add(step * 8) as *const i64).read_unaligned());
                                let xh = _mm256_set1_epi64x((xp.add(32 + step * 8) as *const i64).read_unaligned());
                                for h in 0..2 {
                                    tl[h] = dpbusd(tl[h], wlo[step][h], xl);
                                    th[h] = dpbusd(th[h], whi[step][h], xh);
                                }
                            }
                            for h in 0..2 {
                                if Q5 && !plant(5) {
                                    let p = _mm256_add_epi32(_mm256_mullo_epi32(tl[h], scv[0][h]), _mm256_mullo_epi32(th[h], scv[1][h]));
                                    sums[k][h] = _mm256_add_epi32(sums[k][h], p);
                                } else {
                                    sums[k][h] = dpwssd(dpwssd(sums[k][h], tl[h], scv[0][h]), th[h], scv[if plant(6) { 0 } else { 1 }][h]);
                                }
                            }
                        }
                    }
                    for k in 0..N {
                        let isum = _mm256_hadd_epi32(sums[k][0], sums[k][1]);
                        let dx = _mm256_set1_ps(*dp[k].add(i));
                        acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv, dx), _mm256_cvtepi32_ps(isum), acc[k]);
                        let bp = bpp[k].add(i * 4);
                        let mut m = _mm256_madd_epi16(mnv[0], _mm256_set1_epi32(*bp));
                        for p in 1..4 {
                            m = dpwssd(m, mnv[p], _mm256_set1_epi32(*bp.add(p)));
                        }
                        acc[k] = _mm256_fnmadd_ps(_mm256_mul_ps(dminv, dx), _mm256_cvtepi32_ps(m), acc[k]);
                    }
                }
                for k in 0..N {
                    let v = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(acc[k]), 0xD8));
                    _mm256_storeu_ps(out[k].as_mut_ptr(), v);
                }
            }

            /// Q6_K; see `repack::x86::gemm6`. The two `maddubs` of one scale group stay (their i16 sum fits, and `dpbusd` would need a 32-bit
            /// multiplication by the scale); only `madd` and `add` become one `dpwssd`, so the gain is smaller here.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm6<const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let m4 = _mm256_set1_epi8(0x0F);
                let m30 = _mm256_set1_epi8(0x30);
                let mut masks = [[_mm256_setzero_si256(); 2]; 2];
                for h in 0..2 {
                    for e in 0..2 {
                        let mut m = [0x80u8; 32];
                        for lane in 0..2 {
                            for j in 0..8 {
                                let src = 2 * h + j / 4;
                                m[lane * 16 + 2 * j] = (4 * src + 2 * e) as u8;
                                m[lane * 16 + 2 * j + 1] = (4 * src + 2 * e + 1) as u8;
                            }
                        }
                        masks[h][e] = _mm256_loadu_si256(m.as_ptr() as *const __m256i);
                    }
                }
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let bsp: [*const i32; N] = std::array::from_fn(|k| a[k].bsums.as_ptr() as *const i32);
                let mut acc = [_mm256_setzero_ps(); N];
                for i in 0..nb {
                    let blk = w.add(i * BB6);
                    let dv = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
                    let mut sp = [_mm256_setzero_si256(); 8];
                    for m in 0..8 {
                        sp[m] = _mm256_cvtepi8_epi16(_mm_loadu_si128(blk.add(OFF6_SC + 16 * m) as *const __m128i));
                    }
                    let mut s = [[_mm256_setzero_si256(); 2]; N];
                    for n in 0..2 {
                        for cc in 0..2 {
                            let mut wv = [[[_mm256_setzero_si256(); 2]; 4]; 2];
                            for ci in 0..2 {
                                let u = n * 4 + cc * 2 + ci;
                                let base = blk.add(OFF6_Q + u * 192);
                                for h in 0..2 {
                                    let q0 = _mm256_loadu_si256(base.add(h * 32) as *const __m256i);
                                    let q1 = _mm256_loadu_si256(base.add(64 + h * 32) as *const __m256i);
                                    let qh = _mm256_loadu_si256(base.add(128 + h * 32) as *const __m256i);
                                    wv[ci][0][h] = _mm256_or_si256(_mm256_and_si256(q0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30));
                                    wv[ci][1][h] = _mm256_or_si256(_mm256_and_si256(q1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
                                    wv[ci][2][h] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m4), _mm256_and_si256(qh, m30));
                                    wv[ci][3][h] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
                                }
                            }
                            let mut scv = [[_mm256_setzero_si256(); 2]; 4];
                            for p in 0..4 {
                                for h in 0..2 {
                                    scv[p][h] = _mm256_shuffle_epi8(sp[n * 4 + p], masks[h][if plant(7) { 0 } else { cc }]);
                                }
                            }
                            for k in 0..N {
                                let xp = qp[k].add(i * 256 + n * 128);
                                for p in 0..4 {
                                    let x0 = _mm256_set1_epi64x((xp.add(p * 32 + (2 * cc) * 8) as *const i64).read_unaligned());
                                    let x1 = _mm256_set1_epi64x((xp.add(p * 32 + (2 * cc + 1) * 8) as *const i64).read_unaligned());
                                    for h in 0..2 {
                                        let t = _mm256_add_epi16(_mm256_maddubs_epi16(wv[0][p][h], x0), _mm256_maddubs_epi16(wv[1][p][h], x1));
                                        s[k][h] = dpwssd(s[k][h], t, scv[p][h]);
                                    }
                                }
                            }
                        }
                    }
                    for k in 0..N {
                        let mut isum = _mm256_hadd_epi32(s[k][0], s[k][1]);
                        let bs = bsp[k].add(i * 8);
                        let mut corr = _mm256_madd_epi16(sp[0], _mm256_set1_epi32(bs.read_unaligned()));
                        for m in 1..8 {
                            corr = dpwssd(corr, sp[m], _mm256_set1_epi32(bs.add(m).read_unaligned()));
                        }
                        isum = _mm256_sub_epi32(isum, _mm256_slli_epi32(corr, 5));
                        let dx = _mm256_set1_ps(*dp[k].add(i));
                        acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv, dx), _mm256_cvtepi32_ps(isum), acc[k]);
                    }
                }
                for k in 0..N {
                    let v = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(acc[k]), 0xD8));
                    _mm256_storeu_ps(out[k].as_mut_ptr(), v);
                }
            }
        }
    };
}

kernels!(vex, "avx2,fma,f16c,avxvnni", _mm256_dpbusd_avx_epi32, _mm256_dpwssd_avx_epi32, false);
kernels!(evex, "avx2,fma,f16c,avx512vnni,avx512vl", _mm256_dpbusd_epi32, _mm256_dpwssd_epi32, false);
#[cfg(test)]
kernels!(emu, "avx2,fma,f16c", dpbusd_emu, dpwssd_emu, true);

/// SAFETY of the three doors: the caller checked the sizes (as for `repack::x86`), and `v` comes from `detect` (or is `Emu`, AVX2).
#[inline]
pub unsafe fn gemm32<const N: usize, const K: usize>(v: Vnni, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    match v {
        Vnni::Avx => vex::gemm32::<N, K>(w, nb, a, out),
        Vnni::Avx512 => evex::gemm32::<N, K>(w, nb, a, out),
        #[cfg(test)]
        Vnni::Emu => emu::gemm32::<N, K>(w, nb, a, out),
    }
}
#[inline]
pub unsafe fn gemm<const N: usize, const Q5: bool>(v: Vnni, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    match v {
        Vnni::Avx => vex::gemm::<N, Q5>(w, nb, a, out),
        Vnni::Avx512 => evex::gemm::<N, Q5>(w, nb, a, out),
        #[cfg(test)]
        Vnni::Emu => emu::gemm::<N, Q5>(w, nb, a, out),
    }
}
#[inline]
pub unsafe fn gemm6<const N: usize>(v: Vnni, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    match v {
        Vnni::Avx => vex::gemm6::<N>(w, nb, a, out),
        Vnni::Avx512 => evex::gemm6::<N>(w, nb, a, out),
        #[cfg(test)]
        Vnni::Emu => emu::gemm6::<N>(w, nb, a, out),
    }
}

/// Every kernel against its AVX2 twin on random weights: 2 blocks, 1 and 8 activations, equal bits. About a tenth of a millisecond.
fn selftest(v: Vnni) -> bool {
    use super::repack::x86;
    let mut z = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
    let nb = 2usize;
    // the first 32 bytes of a block are f16 scales; keep them finite in every layout by clearing the top exponent bit everywhere it can be one
    let mut w: Vec<u8> = (0..nb * BB6.max(BB5).max(BB)).map(|_| next() as u8).collect();
    let bbs = [BB, BB5, BB6];
    let mut acts: Vec<Act> = Vec::new();
    for _ in 0..8 {
        let q: Vec<i8> = (0..nb * 256).map(|_| ((next() % 255) as i32 - 127) as i8).collect();
        let d: Vec<f32> = (0..nb * 256 / 32).map(|_| (next() % 1000) as f32 / 4096.0 + 0.001).collect();
        let bsums: Vec<i16> = q.chunks(16).map(|c| c.iter().map(|&x| x as i16).sum()).collect();
        // `bp` pairs the sums of 32; the value only has to be the same for both kernels
        let bp: Vec<i32> = (0..nb * 4).map(|_| ((next() % 8000) as i32 - 4000) & 0xFFFF | (((next() % 8000) as i32 - 4000) << 16)).collect();
        acts.push(Act { q, d, bsums, bp });
    }
    let a8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
    let same = |x: &[[f32; 8]], y: &[[f32; 8]]| x.iter().flatten().zip(y.iter().flatten()).all(|(p, q)| p.to_bits() == q.to_bits());
    let fix = |w: &mut [u8], at: usize, n: usize| {
        for j in 0..n {
            w[at + 2 * j + 1] = 0x28 | (w[at + 2 * j + 1] & 0x83); // f16 with a middle exponent: finite, either sign
        }
    };
    macro_rules! pair {
        ($n:literal, |$o:ident| $avx:expr, $vn:expr) => {{
            let mut p = [[0f32; 8]; $n];
            let mut q = [[0f32; 8]; $n];
            {
                let $o = &mut p;
                $avx;
            }
            {
                let $o = &mut q;
                $vn;
            }
            if !same(&p, &q) {
                return false;
            }
        }};
    }
    // SAFETY: `w` has `nb` blocks of the largest layout, the activations `nb` blocks of 256; `level` checked AVX2 and VNNI.
    unsafe {
        for (which, bb) in bbs.iter().enumerate() {
            for b in 0..nb {
                fix(&mut w, b * bb, 16);
            }
            let p = w.as_ptr();
            match which {
                0 => {
                    pair!(8, |o| x86::gemm::<8, false>(p, nb, &a8, o), gemm::<8, false>(v, p, nb, &a8, o));
                    pair!(1, |o| x86::gemm::<1, false>(p, nb, &[a8[0]], o), gemm::<1, false>(v, p, nb, &[a8[0]], o));
                }
                1 => pair!(8, |o| x86::gemm::<8, true>(p, nb, &a8, o), gemm::<8, true>(v, p, nb, &a8, o)),
                _ => pair!(8, |o| x86::gemm6::<8>(p, nb, &a8, o), gemm6::<8>(v, p, nb, &a8, o)),
            }
        }
        // 32-weight formats: the scales of all blocks come first (16 bytes per block)
        fix(&mut w, 0, 8 * nb);
        let p = w.as_ptr();
        pair!(8, |o| x86::gemm32::<8, 0>(p, nb, &a8, o), gemm32::<8, 0>(v, p, nb, &a8, o));
        pair!(8, |o| x86::gemm32::<8, 1>(p, nb, &a8, o), gemm32::<8, 1>(v, p, nb, &a8, o));
        pair!(8, |o| x86::gemm32::<8, 2>(p, nb, &a8, o), gemm32::<8, 2>(v, p, nb, &a8, o));
        pair!(8, |o| x86::gemm32::<8, 3>(p, nb, &a8, o), gemm32::<8, 3>(v, p, nb, &a8, o));
        pair!(1, |o| x86::gemm32::<1, 0>(p, nb, &[a8[0]], o), gemm32::<1, 0>(v, p, nb, &[a8[0]], o));
    }
    true
}

#[cfg(test)]
#[path = "repack_vnni_tests.rs"]
mod tests;
