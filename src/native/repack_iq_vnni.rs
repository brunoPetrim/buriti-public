//! The repacked kernels of the IQ formats (`repack_iq.rs`, the form of round a77: 4 rows x 8 columns per 256 bits, the bias on the
//! activation) for x86 processors with the VNNI instructions: AVX-VNNI (256 bits, VEX), AVX-512 VNNI with VL (256 bits, EVEX) and a
//! 512-bit form (round a77).
//!
//! **Only the integer product changes; the layout of the weights, the decode of a chunk (`repack_iq::x86::decode_chunk64`) and the float
//! step (`repack_iq::x86::float_step`) are the ones of the AVX2 kernel `gemm_iq64`.** The integer sum of a (block, row, activation) is the
//! same integer, so the answer is EQUAL BIT FOR BIT to the AVX2 kernel (and so to the old form and to the plain kernel), for any number of
//! activations.
//!
//! What `vpdpbusd` buys. AVX2 multiplies with `maddubs` (u8 x i8, pairs added in an i16 that SATURATES) and then `madd` by the scale of the
//! group; IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS have to leave the i16 after every `maddubs` (one pair reaches 21844 or 31496). `vpdpbusd`
//! adds the four u8 x i8 products of an i32 lane straight into the i32, without saturation (`vpdpbusds`, the saturating one, is NOT used),
//! so every format takes the short path: `acc = dpbusd(acc, x + 127, w)`.
//!
//! Where the scale of the group goes (the three choices, per chunk of 32 columns x 8 rows = 256 products, per activation, 256-bit):
//!   * on the weights in advance: `|w| * scale` would have to fit the i8 of `vpdpbusd`: 62 * 31 does not. Not possible.
//!   * on the i32 sum of the group, `mullo_epi32` (2 micro-operations on Intel): exact for every format, since
//!     `|sum| <= 16 * 254 * 62 = 1007872` and `* 127` fits an i32. Used by IQ2_XXS, IQ3_XXS and IQ4_XS (one group per chunk: 8 `dpbusd`,
//!     2 `mullo`, 2 `add`) and by IQ2_XS and IQ2_S (two groups per chunk: 8 `dpbusd`, 4 `mullo`, 4 `add`).
//!   * on the i32 sum of HALF a chunk (16 columns) with `vpdpwssd`, which reads the low i16 of the sum: exact when that sum fits an i16,
//!     `8 * 254 * B` = 30480 (IQ3_S, B = 15) or 18288 (IQ1_S, IQ1_M, B = 9); the scale sits in the low i16 of its lane and the high i16 is
//!     zero. 8 `dpbusd` and 4 `dpwssd`, nothing else: cheaper than `mullo` + `add`. Used by IQ3_S, IQ1_S and IQ1_M (`repack_iq::sum4`).
//! Instructions of the product per 512 products and activation (two chunks; the 12 that load, bias and spread the 64 activation bytes
//! are the same in every kernel and are not counted; AVX2 = `gemm_iq64`):
//!   IQ1_S, IQ3_S            AVX2 36   VNNI 256-bit 24   512-bit 12
//!   IQ1_M                   AVX2 40   VNNI 256-bit 24   512-bit 12
//!   IQ2_XXS, IQ3_XXS        AVX2 52   VNNI 256-bit 24   512-bit 12
//!   IQ2_XS, IQ2_S           AVX2 52   VNNI 256-bit 32   512-bit 16
//!   IQ4_XS (sign form)      AVX2 68   VNNI 256-bit 40   (no 512-bit form)
//! These are counts, NOT measurements: nothing in this file ran on a processor with VNNI when it was written (the development machine has
//! neither VNNI nor AVX-512). `a77_iqv_bench` prints the measured figures.
//!
//! IQ4_XS keeps its sign form (`|w|` unsigned, the activation with the sign of the weight): `dpbusd(acc, |w|, sign(x, w))`, then one
//! `mullo` by the scale of the chunk (`16 * 127 * 127 = 258064`, times a scale byte, fits an i32). AVX-512 has no `vpsignb`, so IQ4_XS
//! has no 512-bit form: a process that chose 512 bits runs the 256-bit EVEX kernel for it.
//!
//! The 512-bit form. The layout stays: a step of a chunk is two 256-bit vectors (rows 0..4 and 4..8, one 64-bit element per row); they
//! are decoded by the AVX2 code and joined into one register (rows 0..8), once per chunk for all the activations. Per activation the
//! products and the scale run once instead of twice. At the end of a block the register is split again and the same `hadd` as the AVX2
//! kernel joins the two lanes of a row, so the float step is the very same code. (A 512-bit decode would halve the gathers too; it is not
//! written: the decode is shared by all the activations of a pass, so it matters for one activation and not for the prompt.)
//!
//! Which kernel runs (`level`, decided once per process and format):
//!   1. only the form of this round (`IqForm::NEW`, which is NOT the default: it needs `BURITI_IQ_UACT=1` and `BURITI_IQ_LANES=64`, both;
//!      without them, the default, the AVX2 kernels run on every processor);
//!   2. the decision of the other repacked kernels: `repack_vnni::level()` (the processor has VNNI, not `BURITI_NO_VNNI`, not
//!      `BURITI_FORCE_GENERIC`, their self-test passed) and, for 512 bits, `x512::level()` (AVX-512 F, BW, VL and VNNI, not
//!      `BURITI_NO_AVX512`, its self-tests and the timing at start, or `BURITI_AVX512=1`);
//!   3. a self-test of THIS format: the kernel against the AVX2 one for 1, 8 and 32 activations, equal bits. A 512-bit kernel that fails
//!      falls back to the 256-bit one (tested the same way), and that one to the AVX2 kernel; never to the plain layout.
//! One log line says which kernel is in use when it is not the AVX2 one.
//!
//! Tests without the processor: `emu` and `emu512` (tests only) are the same kernel code with `vpdpbusd` and `vpdpwssd` written in plain
//! Rust (the products of four bytes added into an i32 with wrapping), so every line of the kernels but the two instructions themselves
//! runs on any AVX2 machine; on a processor with VNNI the tests run the real kernels as well and compare the real instructions with the
//! plain Rust ones.
use super::kernels::Act;
use super::repack_iq::x86::{decode_chunk64, float_step, gemm_avx2};
use super::repack_iq::{kind_of, repack_group_iq, sum4, synthetic_rows, ub, IqForm, IqKind, K_1M, K_1S, K_2S, K_2XS, K_2XXS, K_3S, K_3XXS, K_4XS, UACT_BIAS};
use super::repack_vnni::Vnni;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Which kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IqVnni {
    /// AVX-VNNI: VEX encoding, 256 bits.
    Vex,
    /// AVX-512 VNNI with VL: EVEX encoding, 256 bits.
    Evex,
    /// AVX-512 VNNI, 512 bits (IQ4_XS: the 256-bit EVEX kernel).
    Z512,
    /// The 256-bit kernel with the two instructions in plain Rust, for the tests.
    #[cfg(test)]
    Emu,
    /// The 512-bit kernel over pairs of AVX2 registers with the two instructions in plain Rust, for the tests.
    #[cfg(test)]
    EmuZ,
}

impl IqVnni {
    fn name(self) -> &'static str {
        match self {
            IqVnni::Vex => "AVX-VNNI (256-bit)",
            IqVnni::Evex => "AVX-512 VNNI (256-bit)",
            IqVnni::Z512 => "AVX-512 VNNI (512-bit; IQ4_XS 256-bit)",
            #[cfg(test)]
            IqVnni::Emu => "emulated VNNI (256-bit, tests)",
            #[cfg(test)]
            IqVnni::EmuZ => "emulated VNNI (512-bit, tests)",
        }
    }

    /// The kernel to try when this one fails its self-test: the 256-bit one after the 512-bit one.
    fn narrower(self) -> Option<IqVnni> {
        match self {
            IqVnni::Z512 => Some(IqVnni::Evex),
            #[cfg(test)]
            IqVnni::EmuZ => Some(IqVnni::Emu),
            _ => None,
        }
    }
}

/// Test-only planted defects, `BURITI_PLANT_A77_IQV=1..5` (table in tools/plants.js), read once per process: 1 the scale of a group
/// applied to another group, 2 the correction of the unsigned activation subtracted twice, 3 the 512-bit form swaps its two halves (all
/// three only in the emulated copies of the kernels), 4 the self-test accepts a broken kernel, 5 a kernel is chosen without the check of
/// the processor.
#[cfg(test)]
fn plant(n: u32) -> bool {
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A77_IQV").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
thread_local! {
    /// Test only: `Some(x)` replaces the decision of the process on this thread (`Some(None)` = a processor without the instructions).
    pub(super) static FORCE: std::cell::Cell<Option<Option<IqVnni>>> = const { std::cell::Cell::new(None) };
    /// Test only: makes the kernels of this file give one wrong bit on this thread, to prove that the self-test notices.
    pub(super) static TEST_BREAK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only: how many times a kernel of this file ran on this thread.
    pub(super) static CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// ------------------------------------------------------------------------------------------------ the decision

/// The kernel that the decisions of the other repacked kernels allow: `base` = `repack_vnni::level()` (the 256-bit VNNI kernels of this
/// process, `None` without the instructions or with a switch), `wide` = the 512-bit kernels are in use (`x512::level()`). Pure. Without
/// `base` there is NO kernel, whatever `wide` says.
fn pick(wide: bool, base: Option<Vnni>) -> Option<IqVnni> {
    match base {
        None => {
            // planted defect 5: a kernel is chosen on a processor that did not show the instructions (the emulated one, so that the
            // planted build does not die of an illegal instruction before a test can say so)
            #[cfg(test)]
            if plant(5) {
                return Some(IqVnni::Emu);
            }
            None
        }
        Some(Vnni::Avx) => Some(IqVnni::Vex),
        Some(Vnni::Avx512) => Some(if wide { IqVnni::Z512 } else { IqVnni::Evex }),
        #[cfg(test)]
        Some(Vnni::Emu) => Some(if wide { IqVnni::EmuZ } else { IqVnni::Emu }),
    }
}

/// `cand` after the self-test of the format `kind` (`test`): itself, the narrower kernel when it fails and that one passes, or `None`
/// (the AVX2 kernel stays). Says in the log what failed.
fn decide(kind: IqKind, cand: Option<IqVnni>, test: impl Fn(IqVnni, IqKind) -> bool) -> Option<IqVnni> {
    let mut v = cand?;
    loop {
        if test(v, kind) {
            return Some(v);
        }
        eprintln!("[native] IQ repacked kernels: {} failed the self-test for {:?} on this processor", v.name(), kind.dtype());
        match v.narrower() {
            Some(n) => v = n,
            None => {
                eprintln!("[native] IQ repacked kernels: {:?} keeps the AVX2 kernel", kind.dtype());
                return None;
            }
        }
    }
}

/// The VNNI kernel of the format `kind` in this process, or `None` (the AVX2 kernel runs). Decided once per format, after the self-test;
/// see the top of the file for the switches.
#[inline]
pub(super) fn level(kind: IqKind) -> Option<IqVnni> {
    #[cfg(test)]
    {
        if let Some(f) = FORCE.with(|c| c.get()) {
            return f;
        }
        // a test that chooses the kernels of the other formats on this thread gets the AVX2 kernels here (its choice must not be kept for
        // the whole process)
        if super::repack_vnni::FORCE.with(|c| c.get()).is_some() || super::x512::FORCE.with(|c| c.get()).is_some() {
            return None;
        }
    }
    static V: [OnceLock<Option<IqVnni>>; 8] = [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()];
    *V[kind as usize].get_or_init(|| {
        let base = super::repack_vnni::level();
        let wide = base.is_some() && super::x512::level().is_some();
        let v = decide(kind, pick(wide, base), selftest);
        if let Some(v) = v {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("[native] IQ repacked kernels: {}", v.name()));
        }
        v
    })
}

// ------------------------------------------------------------------------------------------------ the two instructions in plain Rust

/// `vpdpbusd` on 8 lanes: the four u8 x i8 products of a lane added to its i32, wrapping, no saturation.
#[cfg(test)]
pub(super) fn dpbusd_plain(s: [i32; 8], u: [u8; 32], i: [i8; 32]) -> [i32; 8] {
    std::array::from_fn(|l| (0..4).fold(s[l], |acc, b| acc.wrapping_add(u[4 * l + b] as i32 * i[4 * l + b] as i32)))
}

/// `vpdpwssd` on 8 lanes: the two i16 x i16 products of a lane added to its i32, wrapping.
#[cfg(test)]
pub(super) fn dpwssd_plain(s: [i32; 8], a: [i16; 16], b: [i16; 16]) -> [i32; 8] {
    std::array::from_fn(|l| (0..2).fold(s[l], |acc, e| acc.wrapping_add(a[2 * l + e] as i32 * b[2 * l + e] as i32)))
}

#[cfg(test)]
mod emulated {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpbusd_emu(s: __m256i, u: __m256i, i: __m256i) -> __m256i {
        let (mut sv, mut uv, mut iv) = ([0i32; 8], [0u8; 32], [0i8; 32]);
        _mm256_storeu_si256(sv.as_mut_ptr() as *mut __m256i, s);
        _mm256_storeu_si256(uv.as_mut_ptr() as *mut __m256i, u);
        _mm256_storeu_si256(iv.as_mut_ptr() as *mut __m256i, i);
        let r = super::dpbusd_plain(sv, uv, iv);
        _mm256_loadu_si256(r.as_ptr() as *const __m256i)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpwssd_emu(s: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let (mut sv, mut av, mut bv) = ([0i32; 8], [0i16; 16], [0i16; 16]);
        _mm256_storeu_si256(sv.as_mut_ptr() as *mut __m256i, s);
        _mm256_storeu_si256(av.as_mut_ptr() as *mut __m256i, a);
        _mm256_storeu_si256(bv.as_mut_ptr() as *mut __m256i, b);
        let r = super::dpwssd_plain(sv, av, bv);
        _mm256_loadu_si256(r.as_ptr() as *const __m256i)
    }
}

#[cfg(test)]
use emulated::{dpbusd_emu, dpwssd_emu};

// ------------------------------------------------------------------------------------------------ what the kernels share

/// The `pshufb` masks of `sc32` for the two halves (rows 0..4 and 4..8): the scale byte of the row of a 64-bit element in the top byte
/// of its two i32 lanes.
#[inline(always)]
unsafe fn scale_masks() -> [__m256i; 2] {
    let mut masks = [_mm256_setzero_si256(); 2];
    for h in 0..2 {
        let mut m = [0x80u8; 32];
        for lane in 0..2 {
            for j in 0..4 {
                m[lane * 16 + 4 * j + 3] = (4 * h + 2 * lane + j / 2) as u8;
            }
        }
        masks[h] = _mm256_loadu_si256(m.as_ptr() as *const __m256i);
    }
    masks
}

/// The scale of group `g` of the 4 rows of a half as an i32 (sign extended) in the two lanes of the 64-bit element of each row.
#[inline(always)]
unsafe fn sc32(scb: *const u8, g: usize, mask: __m256i) -> __m256i {
    let v = _mm256_broadcastsi128_si256(_mm_loadl_epi64(scb.add(g * 8) as *const __m128i));
    _mm256_srai_epi32(_mm256_shuffle_epi8(v, mask), 24)
}

/// The two scale groups of chunk `c`: the same group twice when the format has one scale per chunk. `swap` is planted defect 1 (the
/// scale of another group).
#[inline(always)]
fn groups_of(ng: usize, c: usize, swap: bool) -> (usize, usize) {
    match (ng == 8, swap) {
        (true, false) => (c, c),
        (true, true) => (c ^ 1, c ^ 1),
        (false, false) => (2 * c, 2 * c + 1),
        (false, true) => (2 * c + 1, 2 * c),
    }
}

// ------------------------------------------------------------------------------------------------ 256 bits

macro_rules! kernels256 {
    ($name:ident, $feat:literal, $dpbusd:ident, $dpwssd:ident, $plants:literal) => {
        pub(super) mod $name {
            use super::*;
            use super::{$dpbusd as dpbusd, $dpwssd as dpwssd};

            /// The planted defects exist only in the test copy, so that they cost nothing in the kernels that are timed.
            #[inline(always)]
            fn plant(n: u32) -> bool {
                $plants && super::plant(n)
            }

            /// 8 rows x `N` activations of the format `K` repacked in the form `IqForm::NEW`; `out[k][r]` = row `r` times activation `k`,
            /// the bits of `repack_iq::x86::gemm_iq64`.
            ///
            /// # Safety
            /// As `gemm_iq64`, and the processor has the instructions of this copy.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm<const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let kk = kind_of(K);
                let (ng, rec) = (kk.ng(), kk.rec());
                // the grid formats: the bias on the activation and the stored correction; IQ4_XS: the sign form, no correction
                let ua = ub(K) != 0;
                let bb = kk.bb() + if ua { 32 } else { 0 };
                let zero = _mm256_setzero_si256();
                let lo16 = _mm256_set1_epi32(0xFFFF);
                let masks = scale_masks();
                let xb = _mm256_set1_epi8(UACT_BIAS as i8);
                let (p1, p2) = (plant(1), plant(2));
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let mut acc = [_mm256_setzero_ps(); N];
                for i in 0..nb {
                    let blk = w.add(i * bb);
                    let dv = _mm256_loadu_ps(blk as *const f32);
                    let scb = blk.add(32);
                    let data = blk.add(32 + ng * 8);
                    let cv = if ua { _mm256_loadu_si256(data.add(8 * rec) as *const __m256i) } else { zero };
                    // the sums of the rows 0..4 and 4..8, two i32 lanes per row
                    let mut is = [[zero; 2]; N];
                    for c in 0..8usize {
                        let wv = decode_chunk64::<K>(data.add(c * rec), zero, 0);
                        let (ga, gb) = groups_of(ng, c, p1);
                        // the scales of the two groups of 16 columns of the chunk, as i32 for `mullo`
                        let sa = [sc32(scb, ga, masks[0]), sc32(scb, ga, masks[1])];
                        let sb = if ng == 8 { sa } else { [sc32(scb, gb, masks[0]), sc32(scb, gb, masks[1])] };
                        // and as (scale, 0) i16 pairs for `dpwssd`
                        let sa16 = [_mm256_and_si256(sa[0], lo16), _mm256_and_si256(sa[1], lo16)];
                        let sb16 = [_mm256_and_si256(sb[0], lo16), _mm256_and_si256(sb[1], lo16)];
                        let mut wa = [[zero; 2]; 4];
                        if K == K_4XS {
                            for s in 0..4 {
                                wa[s] = [_mm256_abs_epi8(wv[s][0]), _mm256_abs_epi8(wv[s][1])];
                            }
                        }
                        for k in 0..N {
                            let xp = qp[k].add(i * 256 + 32 * c);
                            // the four groups of 8 activations, each in every 64-bit element
                            let xs: [__m256i; 4] = if ua {
                                let xu = _mm256_add_epi8(_mm256_loadu_si256(xp as *const __m256i), xb);
                                [_mm256_permute4x64_epi64(xu, 0x00), _mm256_permute4x64_epi64(xu, 0x55), _mm256_permute4x64_epi64(xu, 0xAA), _mm256_permute4x64_epi64(xu, 0xFF)]
                            } else {
                                [
                                    _mm256_set1_epi64x((xp as *const i64).read_unaligned()),
                                    _mm256_set1_epi64x((xp.add(8) as *const i64).read_unaligned()),
                                    _mm256_set1_epi64x((xp.add(16) as *const i64).read_unaligned()),
                                    _mm256_set1_epi64x((xp.add(24) as *const i64).read_unaligned()),
                                ]
                            };
                            for h in 0..2 {
                                if K == K_4XS {
                                    // |w| times x with the sign of w: four products reach 64516, the sum of the chunk goes to `mullo`
                                    let mut t = zero;
                                    for s in 0..4 {
                                        t = dpbusd(t, wa[s][h], _mm256_sign_epi8(xs[s], wv[s][h]));
                                    }
                                    is[k][h] = _mm256_add_epi32(is[k][h], _mm256_mullo_epi32(t, sa[h]));
                                } else if sum4(K) {
                                    // half a chunk (two steps, 8 products per lane) fits an i16: 8 * 254 * 15 = 30480
                                    let ta = dpbusd(dpbusd(zero, xs[0], wv[0][h]), xs[1], wv[1][h]);
                                    let tb = dpbusd(dpbusd(zero, xs[2], wv[2][h]), xs[3], wv[3][h]);
                                    is[k][h] = dpwssd(dpwssd(is[k][h], ta, sa16[h]), tb, sb16[h]);
                                } else if ng == 8 {
                                    let mut t = zero;
                                    for s in 0..4 {
                                        t = dpbusd(t, xs[s], wv[s][h]);
                                    }
                                    is[k][h] = _mm256_add_epi32(is[k][h], _mm256_mullo_epi32(t, sa[h]));
                                } else {
                                    let ta = dpbusd(dpbusd(zero, xs[0], wv[0][h]), xs[1], wv[1][h]);
                                    let tb = dpbusd(dpbusd(zero, xs[2], wv[2][h]), xs[3], wv[3][h]);
                                    is[k][h] = _mm256_add_epi32(is[k][h], _mm256_add_epi32(_mm256_mullo_epi32(ta, sa[h]), _mm256_mullo_epi32(tb, sb[h])));
                                }
                            }
                        }
                    }
                    for k in 0..N {
                        // the two lanes of a row joined (lane order 0 1 4 5 2 3 6 7, the order of `d` and of the correction in the block)
                        let mut s = _mm256_sub_epi32(_mm256_hadd_epi32(is[k][0], is[k][1]), cv);
                        // planted defect 2: the correction is taken off twice
                        if p2 {
                            s = _mm256_sub_epi32(s, cv);
                        }
                        acc[k] = float_step(acc[k], dv, s, *dp[k].add(i));
                    }
                }
                for k in 0..N {
                    // back to row order (64-bit elements 0 2 1 3)
                    let v = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(acc[k]), 0xD8));
                    _mm256_storeu_ps(out[k].as_mut_ptr(), v);
                }
            }
        }
    };
}

kernels256!(vex, "avx2,fma,f16c,avxvnni", _mm256_dpbusd_avx_epi32, _mm256_dpwssd_avx_epi32, false);
kernels256!(evex, "avx2,fma,f16c,avx512vnni,avx512vl", _mm256_dpbusd_epi32, _mm256_dpwssd_epi32, false);
#[cfg(test)]
kernels256!(emu, "avx2,fma,f16c", dpbusd_emu, dpwssd_emu, true);

// ------------------------------------------------------------------------------------------------ 512 bits

/// The few 512-bit operations of the kernel. SAFETY of every function: the caller runs with the features of `x512::detect`.
mod zreal {
    use std::arch::x86_64::*;
    pub type I = __m512i;
    pub use std::arch::x86_64::{_mm512_add_epi32 as add32, _mm512_dpbusd_epi32 as dpbusd, _mm512_dpwssd_epi32 as dpwssd, _mm512_mullo_epi32 as mullo32, _mm512_setzero_si512 as zero};

    /// Two 256-bit halves in one register (`lo` = the low half).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn join(lo: __m256i, hi: __m256i) -> I {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }
    /// The low and the high 256 bits.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn halves(v: I) -> (__m256i, __m256i) {
        (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
    }
    /// The 64-bit element `s` (0..4) of `x` in the 8 elements.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn bcq(x: __m256i, s: i64) -> I {
        _mm512_permutexvar_epi64(_mm512_set1_epi64(s), _mm512_castsi256_si512(x))
    }
}

/// The same operations over two AVX2 registers (the first = the low 256 bits), the two VNNI instructions in plain Rust. Tests only.
#[cfg(test)]
mod zemu {
    use std::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub struct I(pub __m256i, pub __m256i);

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn zero() -> I {
        I(_mm256_setzero_si256(), _mm256_setzero_si256())
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn join(lo: __m256i, hi: __m256i) -> I {
        I(lo, hi)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn halves(v: I) -> (__m256i, __m256i) {
        (v.0, v.1)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn bcq(x: __m256i, s: i64) -> I {
        let (lo, hi) = (2 * s as i32, 2 * s as i32 + 1);
        let v = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(lo, hi, lo, hi, lo, hi, lo, hi));
        I(v, v)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn add32(a: I, b: I) -> I {
        I(_mm256_add_epi32(a.0, b.0), _mm256_add_epi32(a.1, b.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn mullo32(a: I, b: I) -> I {
        I(_mm256_mullo_epi32(a.0, b.0), _mm256_mullo_epi32(a.1, b.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpbusd(s: I, u: I, i: I) -> I {
        I(super::dpbusd_emu(s.0, u.0, i.0), super::dpbusd_emu(s.1, u.1, i.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpwssd(s: I, a: I, b: I) -> I {
        I(super::dpwssd_emu(s.0, a.0, b.0), super::dpwssd_emu(s.1, a.1, b.1))
    }
}

macro_rules! kernels512 {
    ($name:ident, $feat:literal, $o:ident, $plants:literal) => {
        pub(super) mod $name {
            use super::*;
            use super::$o as o;

            /// The planted defects exist only in the test copy, so that they cost nothing in the kernels that are timed.
            #[inline(always)]
            fn plant(n: u32) -> bool {
                $plants && super::plant(n)
            }

            /// 8 rows x `N` activations of the GRID format `K` (not IQ4_XS) repacked in the form `IqForm::NEW`, the 8 rows of a step in one
            /// 512-bit register; `out[k][r]` = row `r` times activation `k`, the bits of `repack_iq::x86::gemm_iq64`.
            ///
            /// # Safety
            /// As `gemm_iq64` with a grid format, and the processor has the instructions of this copy.
            #[target_feature(enable = $feat)]
            pub unsafe fn gemm<const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
                let kk = kind_of(K);
                let (ng, rec) = (kk.ng(), kk.rec());
                debug_assert!(ub(K) != 0, "the 512-bit kernel is for the grid formats");
                let bb = kk.bb() + 32;
                let zero = _mm256_setzero_si256();
                let lo16 = _mm256_set1_epi32(0xFFFF);
                let masks = scale_masks();
                let xb = _mm256_set1_epi8(UACT_BIAS as i8);
                let (p1, p2, p3) = (plant(1), plant(2), plant(3));
                let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
                let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
                let mut acc = [_mm256_setzero_ps(); N];
                for i in 0..nb {
                    let blk = w.add(i * bb);
                    let dv = _mm256_loadu_ps(blk as *const f32);
                    let scb = blk.add(32);
                    let data = blk.add(32 + ng * 8);
                    let cv = _mm256_loadu_si256(data.add(8 * rec) as *const __m256i);
                    // the sums of the 8 rows, two i32 lanes per row (the 64-bit element r is row r)
                    let mut is = [o::zero(); N];
                    for c in 0..8usize {
                        let wv = decode_chunk64::<K>(data.add(c * rec), zero, 0);
                        // the 8 rows of each step in one register: rows 0..4 in the low half (planted defect 3 swaps the halves)
                        let mut wz = [o::zero(); 4];
                        for s in 0..4 {
                            wz[s] = if p3 { o::join(wv[s][1], wv[s][0]) } else { o::join(wv[s][0], wv[s][1]) };
                        }
                        let (ga, gb) = groups_of(ng, c, p1);
                        let (a0, a1) = (sc32(scb, ga, masks[0]), sc32(scb, ga, masks[1]));
                        let (b0, b1) = if ng == 8 { (a0, a1) } else { (sc32(scb, gb, masks[0]), sc32(scb, gb, masks[1])) };
                        // as i32 for `mullo`, and as (scale, 0) i16 pairs for `dpwssd`
                        let (sa, sb) = (o::join(a0, a1), o::join(b0, b1));
                        let sa16 = o::join(_mm256_and_si256(a0, lo16), _mm256_and_si256(a1, lo16));
                        let sb16 = o::join(_mm256_and_si256(b0, lo16), _mm256_and_si256(b1, lo16));
                        for k in 0..N {
                            let xu = _mm256_add_epi8(_mm256_loadu_si256(qp[k].add(i * 256 + 32 * c) as *const __m256i), xb);
                            // the four groups of 8 activations, each in every 64-bit element
                            let xs = [o::bcq(xu, 0), o::bcq(xu, 1), o::bcq(xu, 2), o::bcq(xu, 3)];
                            if sum4(K) {
                                // half a chunk (two steps, 8 products per lane) fits an i16: 8 * 254 * 15 = 30480
                                let ta = o::dpbusd(o::dpbusd(o::zero(), xs[0], wz[0]), xs[1], wz[1]);
                                let tb = o::dpbusd(o::dpbusd(o::zero(), xs[2], wz[2]), xs[3], wz[3]);
                                is[k] = o::dpwssd(o::dpwssd(is[k], ta, sa16), tb, sb16);
                            } else if ng == 8 {
                                let mut t = o::zero();
                                for s in 0..4 {
                                    t = o::dpbusd(t, xs[s], wz[s]);
                                }
                                is[k] = o::add32(is[k], o::mullo32(t, sa));
                            } else {
                                let ta = o::dpbusd(o::dpbusd(o::zero(), xs[0], wz[0]), xs[1], wz[1]);
                                let tb = o::dpbusd(o::dpbusd(o::zero(), xs[2], wz[2]), xs[3], wz[3]);
                                is[k] = o::add32(is[k], o::add32(o::mullo32(ta, sa), o::mullo32(tb, sb)));
                            }
                        }
                    }
                    for k in 0..N {
                        // rows 0..4 and 4..8 again, and the `hadd` of the AVX2 kernel (lane order 0 1 4 5 2 3 6 7)
                        let (s0, s1) = o::halves(is[k]);
                        let mut s = _mm256_sub_epi32(_mm256_hadd_epi32(s0, s1), cv);
                        // planted defect 2: the correction is taken off twice
                        if p2 {
                            s = _mm256_sub_epi32(s, cv);
                        }
                        acc[k] = float_step(acc[k], dv, s, *dp[k].add(i));
                    }
                }
                for k in 0..N {
                    // back to row order (64-bit elements 0 2 1 3)
                    let v = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(acc[k]), 0xD8));
                    _mm256_storeu_ps(out[k].as_mut_ptr(), v);
                }
            }
        }
    };
}

kernels512!(z, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni", zreal, false);
#[cfg(test)]
kernels512!(emu512, "avx2,fma,f16c", zemu, true);

// ------------------------------------------------------------------------------------------------ the door

/// The kernel `v` of the format `kind` over `nb` blocks repacked in the form `IqForm::NEW`.
///
/// # Safety
/// As `repack_iq::x86::gemm_dispatch` with `IqForm::NEW`; `v` comes from `level` (the processor has its instructions) or is an emulated
/// kernel (AVX2).
#[inline]
pub(super) unsafe fn gemm<const N: usize>(v: IqVnni, kind: IqKind, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    // `$m`: the kernels of the grid formats; `$m4`: the 256-bit kernels that IQ4_XS runs
    macro_rules! by_kind {
        ($m:ident, $m4:ident) => {
            match kind {
                IqKind::Iq1S => $m::gemm::<K_1S, N>(w, nb, a, out),
                IqKind::Iq1M => $m::gemm::<K_1M, N>(w, nb, a, out),
                IqKind::Iq2Xxs => $m::gemm::<K_2XXS, N>(w, nb, a, out),
                IqKind::Iq2Xs => $m::gemm::<K_2XS, N>(w, nb, a, out),
                IqKind::Iq2S => $m::gemm::<K_2S, N>(w, nb, a, out),
                IqKind::Iq3Xxs => $m::gemm::<K_3XXS, N>(w, nb, a, out),
                IqKind::Iq3S => $m::gemm::<K_3S, N>(w, nb, a, out),
                IqKind::Iq4Xs => $m4::gemm::<K_4XS, N>(w, nb, a, out),
            }
        };
    }
    match v {
        IqVnni::Vex => by_kind!(vex, vex),
        IqVnni::Evex => by_kind!(evex, evex),
        IqVnni::Z512 => by_kind!(z, evex),
        #[cfg(test)]
        IqVnni::Emu => by_kind!(emu, emu),
        #[cfg(test)]
        IqVnni::EmuZ => by_kind!(emu512, emu),
    }
    #[cfg(test)]
    {
        CALLS.with(|c| c.set(c.get() + 1));
        if TEST_BREAK.with(|b| b.get()) {
            out[0][0] = f32::from_bits(out[0][0].to_bits() ^ 1);
        }
    }
}

// ------------------------------------------------------------------------------------------------ self-test

/// The kernel `v` against the AVX2 kernel on the format `kind`: 8 rows x 2 blocks of deterministic weights, 32 activations (random, all
/// +127, all -127, zero), passes of 1, 8 and 32, equal bits. The caller checked that the processor has AVX2 and what `v` needs.
pub(super) fn selftest(v: IqVnni, kind: IqKind) -> bool {
    // planted defect 4: the self-test accepts whatever the kernel gives
    if plant(4) {
        return true;
    }
    let nb = 2usize;
    let form = IqForm::NEW;
    let data = synthetic_rows(kind, 8, nb, 0xA77_1F5E_1F7E ^ kind as u64);
    let rb = nb * kind.src_block();
    let mut w = vec![0u8; nb * kind.bb_form(form)];
    repack_group_iq(kind, form, std::array::from_fn(|r| &data[r * rb..(r + 1) * rb]), nb, &mut w);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut acts: Vec<Act> = Vec::with_capacity(32);
    for k in 0..32 {
        let x: Vec<f32> = match k {
            // every activation byte at +127, at -127, at zero
            5 => vec![2.5; nb * 256],
            6 => vec![-2.5; nb * 256],
            7 => vec![0.0; nb * 256],
            _ => (0..nb * 256).map(|_| ((next() % 20001) as f32 / 10000.0 - 1.0) * 1.7).collect(),
        };
        match Act::new(kind.dtype(), &x) {
            Some(a) => acts.push(a),
            None => return false,
        }
    }
    let same = |x: &[[f32; 8]], y: &[[f32; 8]]| x.iter().flatten().zip(y.iter().flatten()).all(|(p, q)| p.to_bits() == q.to_bits());
    macro_rules! pair {
        ($n:literal, $from:literal) => {{
            let a: [&Act; $n] = std::array::from_fn(|k| &acts[$from + k]);
            let mut p = [[0f32; 8]; $n];
            let mut q = [[1f32; 8]; $n];
            // SAFETY: `w` holds `nb` blocks of `kind` repacked in the form `NEW`, every activation has `nb` blocks of 256 values and
            // `nb` factors; the caller checked the processor.
            unsafe {
                gemm_avx2::<$n>(kind, form, w.as_ptr(), nb, &a, &mut p);
                gemm::<$n>(v, kind, w.as_ptr(), nb, &a, &mut q);
            }
            if !same(&p, &q) {
                return false;
            }
        }};
    }
    pair!(32, 0);
    pair!(8, 3);
    pair!(1, 5);
    pair!(1, 6);
    pair!(1, 11);
    true
}

#[cfg(test)]
#[path = "repack_iq_vnni_tests.rs"]
mod tests;
