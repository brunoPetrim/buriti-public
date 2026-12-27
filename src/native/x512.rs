//! What the 512-bit kernels of x86-64 share (round a68): the operations, their emulation for the tests, and the decision to use them.
//!
//! `repack_avx512.rs` (the repacked weights) and `vmath_avx512.rs` (the attention) are written once, over the small set of operations of this
//! file. `real` maps them to the AVX-512 instructions; `emu` (tests only) to pairs of AVX2 registers, so that a computer without AVX-512 runs the
//! same kernel code and compares its bits with the AVX2 kernels.
//!
//! The decision (`level`) is taken once per process:
//!   1. the 256-bit VNNI kernels are in use (`repack_vnni::level`: not `BURITI_NO_VNNI`, not `BURITI_FORCE_GENERIC`, their self-test passed);
//!   2. the processor has AVX-512 F, BW, VL and VNNI, and `BURITI_NO_AVX512=1` is not set;
//!   3. every 512-bit kernel gives the bits of the AVX2 one (self-test);
//!   4. a timing of about 7 ms, on all the threads at once, says that 512 bits are at least 3% faster than 256. Some processors (Skylake-X, Cascade
//!      Lake) lower their clock while 512-bit registers are in use, others (Zen 4) split them in two halves; the timing answers for both, without a
//!      list of models. `BURITI_AVX512=1` skips this step only.
//! One log line says what was chosen. The two sizes give the same bits, so the choice never changes an answer. All the switches are environment
//! only, never settable from the web.
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wide {
    /// The AVX-512 instructions.
    Real,
    /// The same kernels over pairs of AVX2 registers, for the tests.
    #[cfg(test)]
    Emu,
}

/// Does the processor (and the operating system) have what the kernels need? Without looking at the switches.
pub fn detect() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vnni")
}

fn is_set(v: Option<std::ffi::OsString>) -> bool {
    v.is_some_and(|v| !v.is_empty() && v != "0")
}

#[cfg(test)]
thread_local! {
    /// Test only: `Some(x)` replaces the decision of the process on this thread.
    pub(super) static FORCE: std::cell::Cell<Option<Option<Wide>>> = const { std::cell::Cell::new(None) };
}

/// The decision of the process and the line that explains it.
#[inline]
fn decision() -> &'static (Option<Wide>, String) {
    static V: OnceLock<(Option<Wide>, String)> = OnceLock::new();
    V.get_or_init(|| {
        let (w, why) = decide();
        // silent on the many processors that have nothing to choose
        if detect() {
            eprintln!("[native] x86 512-bit kernels: {why}");
        }
        (w, why)
    })
}

fn decide() -> (Option<Wide>, String) {
    if !detect() {
        return (None, "off (this processor has no AVX-512 VNNI)".into());
    }
    if is_set(std::env::var_os("BURITI_NO_AVX512")) {
        return (None, "off (BURITI_NO_AVX512)".into());
    }
    let Some(base) = super::repack_vnni::level() else {
        return (None, "off (the 256-bit VNNI kernels are off)".into());
    };
    if !super::repack_avx512::selftest(Wide::Real) {
        return (None, "off (the products of the weights failed the self-test on this processor)".into());
    }
    if !super::vmath::selftest512(Wide::Real) {
        return (None, "off (the attention failed the self-test on this processor)".into());
    }
    if is_set(std::env::var_os("BURITI_AVX512")) {
        return (Some(Wide::Real), "on (BURITI_AVX512, no timing)".into());
    }
    let t = super::repack_avx512::race(base);
    let on = prefer_wide(t.g256, t.g512);
    let word = if on { "on" } else { "off, the 256-bit ones are used" };
    (on.then_some(Wide::Real), format!("{word} (timing at start, {} threads: 512 bits {:.0}, 256 bits {:.0} Gmac/s)", t.threads, t.g512, t.g256))
}

/// The rule of the timing: 512 bits have to win by more than the noise.
fn prefer_wide(g256: f64, g512: f64) -> bool {
    let margin = if plant(13) { 0.5 } else { 1.03 };
    g512 > margin * g256
}

/// The 512-bit kernels of this process, or `None` (the 256-bit ones run).
#[inline]
pub fn level() -> Option<Wide> {
    #[cfg(test)]
    {
        if let Some(f) = FORCE.with(|c| c.get()) {
            return f;
        }
        // a test that chooses the 256-bit kernels wants those
        if super::repack_vnni::FORCE.with(|c| c.get()).is_some() {
            return None;
        }
    }
    decision().0
}

/// One line for people: what this process chose and why (the "Help us" battery can print it).
#[allow(dead_code)]
pub fn describe() -> &'static str {
    &decision().1
}

/// Test-only planted defects, `BURITI_PLANT_A68_AVX512=1..13` (table in tools/plants.js), read once per process: 1 to 8 in repack_avx512.rs, 9 to 12
/// in vmath_avx512.rs, 13 here.
#[cfg(test)]
pub(super) fn plant(n: u32) -> bool {
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A68_AVX512").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant(_n: u32) -> bool {
    false
}

/// The AVX-512 instructions. SAFETY of every function: the caller runs with the features of `detect`.
pub(super) mod real {
    use std::arch::x86_64::*;
    pub type I = __m512i;
    pub type F = __m512;
    pub use std::arch::x86_64::{
        _mm512_add_epi16 as add16, _mm512_add_epi32 as add32, _mm512_add_ps as add_ps, _mm512_and_si512 as and, _mm512_broadcast_i32x4 as bc128, _mm512_cvtepi32_ps as cvt_ps,
        _mm512_cvtepi8_epi16 as cvt_i8_16, _mm512_cvtepu8_epi16 as cvt_u8_16, _mm512_cvtph_ps as cvtph, _mm512_cvtps_epi32 as cvt_i32, _mm512_dpbusd_epi32 as dpbusd,
        _mm512_dpwssd_epi32 as dpwssd, _mm512_fmadd_ps as fmadd, _mm512_fnmadd_ps as fnmadd, _mm512_loadu_ps as load_ps, _mm512_madd_epi16 as madd, _mm512_maddubs_epi16 as maddubs,
        _mm512_max_ps as max_ps, _mm512_min_ps as min_ps, _mm512_mul_ps as mul_ps, _mm512_or_si512 as or, _mm512_permutexvar_epi32 as perm32, _mm512_rolv_epi32 as rolv32,
        _mm512_set1_epi32 as set1_32, _mm512_set1_epi64 as set1_64, _mm512_set1_epi8 as set1_8, _mm512_set1_ps as set1_ps, _mm512_setzero_ps as zero_ps, _mm512_setzero_si512 as zero,
        _mm512_shuffle_epi8 as shuffle8, _mm512_sll_epi16 as sll16, _mm512_slli_epi16 as slli16, _mm512_slli_epi32 as slli32, _mm512_srl_epi16 as srl16, _mm512_srli_epi16 as srli16,
        _mm512_storeu_ps as store_ps, _mm512_sub_epi32 as sub32, _mm512_sub_ps as sub_ps, _mm512_xor_si512 as xor, _mm512_zextsi256_si512 as from256,
    };

    /// 64 bytes, any alignment.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn load(p: *const u8) -> I {
        _mm512_loadu_epi8(p as *const i8)
    }
    /// `shuffle_ps` on integers: in every 128 bits, two dwords of `a` and two of `b`.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn shuf<const M: i32>(a: I, b: I) -> I {
        _mm512_castps_si512(_mm512_shuffle_ps::<M>(_mm512_castsi512_ps(a), _mm512_castsi512_ps(b)))
    }
    /// (a, a, b, b) in every 128 bits.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn two(a: f32, b: f32) -> F {
        _mm512_mask_broadcastss_ps(_mm512_set1_ps(a), 0xCCCC, _mm_set_ss(b))
    }
    /// The lanes 0 and 1 of every 128 bits, then the lanes 2 and 3.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn split(v: F) -> (__m256, __m256) {
        halves(_mm512_castpd_ps(_mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), _mm512_castps_pd(v))))
    }
    /// The low and the high 256 bits.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn halves(v: F) -> (__m256, __m256) {
        (_mm512_castps512_ps256(v), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v))))
    }
    /// Nearest integer, ties to even, no exception (the `round_ps` of `exp256`).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn round_ps(v: F) -> F {
        _mm512_roundscale_ps::<0x08>(v)
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn cast_ps(v: I) -> F {
        _mm512_castsi512_ps(v)
    }
}

/// The same operations over two AVX2 registers (the first = the low 256 bits). Tests only; slow, not a kernel.
#[cfg(test)]
pub(super) mod emu {
    use std::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub struct I(pub __m256i, pub __m256i);
    #[derive(Clone, Copy)]
    pub struct F(pub __m256, pub __m256);

    macro_rules! ops {
        ($($name:ident ( $($a:ident : $t:ident),* ) -> $r:ident = $f:expr;)*) => {
            $(
                #[target_feature(enable = "avx2,fma,f16c")]
                pub unsafe fn $name($($a: $t),*) -> $r {
                    $r($f($($a.0),*), $f($($a.1),*))
                }
            )*
        };
    }
    ops! {
        add16(a: I, b: I) -> I = _mm256_add_epi16;
        add32(a: I, b: I) -> I = _mm256_add_epi32;
        sub32(a: I, b: I) -> I = _mm256_sub_epi32;
        and(a: I, b: I) -> I = _mm256_and_si256;
        or(a: I, b: I) -> I = _mm256_or_si256;
        xor(a: I, b: I) -> I = _mm256_xor_si256;
        madd(a: I, b: I) -> I = _mm256_madd_epi16;
        maddubs(a: I, b: I) -> I = _mm256_maddubs_epi16;
        shuffle8(a: I, b: I) -> I = _mm256_shuffle_epi8;
        cvt_ps(a: I) -> F = _mm256_cvtepi32_ps;
        cvt_i32(a: F) -> I = _mm256_cvtps_epi32;
        cast_ps(a: I) -> F = _mm256_castsi256_ps;
        round_ps(a: F) -> F = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>;
        add_ps(a: F, b: F) -> F = _mm256_add_ps;
        sub_ps(a: F, b: F) -> F = _mm256_sub_ps;
        mul_ps(a: F, b: F) -> F = _mm256_mul_ps;
        max_ps(a: F, b: F) -> F = _mm256_max_ps;
        min_ps(a: F, b: F) -> F = _mm256_min_ps;
        fmadd(a: F, b: F, c: F) -> F = _mm256_fmadd_ps;
        fnmadd(a: F, b: F, c: F) -> F = _mm256_fnmadd_ps;
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn zero() -> I {
        I(_mm256_setzero_si256(), _mm256_setzero_si256())
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn zero_ps() -> F {
        F(_mm256_setzero_ps(), _mm256_setzero_ps())
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn set1_8(v: i8) -> I {
        I(_mm256_set1_epi8(v), _mm256_set1_epi8(v))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn set1_32(v: i32) -> I {
        I(_mm256_set1_epi32(v), _mm256_set1_epi32(v))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn set1_64(v: i64) -> I {
        I(_mm256_set1_epi64x(v), _mm256_set1_epi64x(v))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn set1_ps(v: f32) -> F {
        F(_mm256_set1_ps(v), _mm256_set1_ps(v))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn bc128(v: __m128i) -> I {
        I(_mm256_broadcastsi128_si256(v), _mm256_broadcastsi128_si256(v))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn from256(v: __m256i) -> I {
        I(v, _mm256_setzero_si256())
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn load(p: *const u8) -> I {
        I(_mm256_loadu_si256(p as *const __m256i), _mm256_loadu_si256(p.add(32) as *const __m256i))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn load_ps(p: *const f32) -> F {
        F(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn store_ps(p: *mut f32, v: F) {
        _mm256_storeu_ps(p, v.0);
        _mm256_storeu_ps(p.add(8), v.1);
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn cvtph(v: __m256i) -> F {
        F(_mm256_cvtph_ps(_mm256_castsi256_si128(v)), _mm256_cvtph_ps(_mm256_extracti128_si256(v, 1)))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn cvt_u8_16(v: __m256i) -> I {
        I(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn cvt_i8_16(v: __m256i) -> I {
        I(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1)))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn slli16<const S: i32>(v: I) -> I {
        I(_mm256_slli_epi16::<S>(v.0), _mm256_slli_epi16::<S>(v.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn srli16<const S: i32>(v: I) -> I {
        I(_mm256_srli_epi16::<S>(v.0), _mm256_srli_epi16::<S>(v.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn slli32<const S: i32>(v: I) -> I {
        I(_mm256_slli_epi32::<S>(v.0), _mm256_slli_epi32::<S>(v.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn sll16(v: I, n: __m128i) -> I {
        I(_mm256_sll_epi16(v.0, n), _mm256_sll_epi16(v.1, n))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn srl16(v: I, n: __m128i) -> I {
        I(_mm256_srl_epi16(v.0, n), _mm256_srl_epi16(v.1, n))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dwords(v: I) -> [u32; 16] {
        let mut o = [0u32; 16];
        _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, v.0);
        _mm256_storeu_si256(o.as_mut_ptr().add(8) as *mut __m256i, v.1);
        o
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn undwords(v: &[u32; 16]) -> I {
        load(v.as_ptr() as *const u8)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn perm32(idx: I, a: I) -> I {
        let (i, v) = (dwords(idx), dwords(a));
        let mut o = [0u32; 16];
        for l in 0..16 {
            o[l] = v[(i[l] & 15) as usize];
        }
        undwords(&o)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rolv32(a: I, n: I) -> I {
        let (v, n) = (dwords(a), dwords(n));
        let mut o = [0u32; 16];
        for l in 0..16 {
            o[l] = v[l].rotate_left(n[l] & 31);
        }
        undwords(&o)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dpbusd1(s: __m256i, u: __m256i, i: __m256i) -> __m256i {
        // even and odd bytes apart: one u8 x i8 product per i16, |.| <= 255*128 = 32640
        let ones = _mm256_set1_epi16(1);
        let e = _mm256_mullo_epi16(_mm256_and_si256(u, _mm256_set1_epi16(0xFF)), _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(i)));
        let o = _mm256_mullo_epi16(_mm256_srli_epi16::<8>(u), _mm256_srai_epi16::<8>(i));
        _mm256_add_epi32(s, _mm256_add_epi32(_mm256_madd_epi16(e, ones), _mm256_madd_epi16(o, ones)))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpbusd(s: I, u: I, i: I) -> I {
        I(dpbusd1(s.0, u.0, i.0), dpbusd1(s.1, u.1, i.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dpwssd(s: I, a: I, b: I) -> I {
        add32(s, madd(a, b))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn shuf<const M: i32>(a: I, b: I) -> I {
        let f = |x: __m256i, y: __m256i| _mm256_castps_si256(_mm256_shuffle_ps::<M>(_mm256_castsi256_ps(x), _mm256_castsi256_ps(y)));
        I(f(a.0, b.0), f(a.1, b.1))
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn two(a: f32, b: f32) -> F {
        let v = _mm256_setr_ps(a, a, b, b, a, a, b, b);
        F(v, v)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn halves(v: F) -> (__m256, __m256) {
        (v.0, v.1)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn split(v: F) -> (__m256, __m256) {
        let mut x = [0f32; 16];
        store_ps(x.as_mut_ptr(), v);
        let pick = |o: usize| -> [f32; 8] { std::array::from_fn(|l| x[4 * (l / 2) + o + l % 2]) };
        (_mm256_loadu_ps(pick(0).as_ptr()), _mm256_loadu_ps(pick(2).as_ptr()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::arch::x86_64::*;

    #[test]
    fn a68_avx512_the_rule_of_the_timing_and_the_switches() {
        assert!(prefer_wide(50.0, 90.0));
        assert!(!prefer_wide(50.0, 51.0), "a win inside the noise keeps 256 bits");
        assert!(!prefer_wide(50.0, 40.0), "a processor that lowers its clock keeps 256 bits");
        assert!(!prefer_wide(0.0, 0.0));
        for (v, on) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true)] {
            assert_eq!(is_set(v.map(Into::into)), on, "{v:?}");
        }
        // the decision of this process, whatever it is, can be told
        assert!(!describe().is_empty());
        println!("a68: 512-bit kernels in this process: {}", describe());
        if !detect() {
            assert_eq!(decision().0, None);
        }
    }

    /// The emulated operations that are not a plain pair of AVX2 instructions, against plain Rust; and against the real ones when they exist.
    #[test]
    fn a68_avx512_the_emulated_operations_are_exact() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")) {
            return;
        }
        let mut z = 0xA68_0001_7EEDu64;
        let mut next = || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            z
        };
        for t in 0..200 {
            let a: [u8; 64] = std::array::from_fn(|_| if t == 0 { 255 } else { next() as u8 });
            let b: [u8; 64] = std::array::from_fn(|_| if t == 0 { 0x80 } else { next() as u8 });
            let s: [u32; 16] = std::array::from_fn(|_| (next() as i32 >> 4) as u32);
            let dw = |v: &[u8; 64], l: usize| u32::from_le_bytes([v[4 * l], v[4 * l + 1], v[4 * l + 2], v[4 * l + 3]]);
            // SAFETY: AVX2, FMA and F16C were checked.
            let got: [[u32; 16]; 5] = unsafe { run_emu(&a, &b, &s) };
            for l in 0..16 {
                let dot = s[l] as i32 + (0..4).map(|k| a[4 * l + k] as i32 * b[4 * l + k] as i8 as i32).sum::<i32>();
                assert_eq!(got[0][l] as i32, dot, "dpbusd, trial {t} lane {l}");
                assert_eq!(got[1][l], dw(&a, (dw(&b, l) & 15) as usize), "perm32, trial {t} lane {l}");
                assert_eq!(got[2][l], dw(&a, l).rotate_left(dw(&b, l) & 31), "rolv32, trial {t} lane {l}");
                let (q, r) = (l / 4 * 4, l % 4);
                assert_eq!(got[3][l], if r < 2 { dw(&a, q + 2 * r) } else { dw(&b, q + 2 * (r - 2)) }, "shuf, trial {t} lane {l}");
                assert_eq!(got[4][l], if l < 8 { dw(&a, 4 * (l / 2) + l % 2) } else { dw(&a, 4 * ((l - 8) / 2) + 2 + l % 2) }, "split, trial {t} lane {l}");
            }
            if detect() {
                // SAFETY: the features were just checked.
                assert_eq!(unsafe { run_real(&a, &b, &s) }, got, "the real instructions, trial {t}");
            }
        }
        println!("a68: real AVX-512 operations compared: {}", detect());
    }

    macro_rules! runner {
        ($name:ident, $o:ident, $feat:literal) => {
            #[target_feature(enable = $feat)]
            unsafe fn $name(a: &[u8; 64], b: &[u8; 64], s: &[u32; 16]) -> [[u32; 16]; 5] {
                use super::$o as o;
                let (va, vb, vs) = (o::load(a.as_ptr()), o::load(b.as_ptr()), o::load(s.as_ptr() as *const u8));
                let mut r = [[0u32; 16]; 5];
                o::store_ps(r[0].as_mut_ptr() as *mut f32, o::cast_ps(o::dpbusd(vs, va, vb)));
                o::store_ps(r[1].as_mut_ptr() as *mut f32, o::cast_ps(o::perm32(vb, va)));
                o::store_ps(r[2].as_mut_ptr() as *mut f32, o::cast_ps(o::rolv32(va, vb)));
                o::store_ps(r[3].as_mut_ptr() as *mut f32, o::cast_ps(o::shuf::<0x88>(va, vb)));
                let (lo, hi) = o::split(o::cast_ps(va));
                _mm256_storeu_ps(r[4].as_mut_ptr() as *mut f32, lo);
                _mm256_storeu_ps((r[4].as_mut_ptr() as *mut f32).add(8), hi);
                r
            }
        };
    }
    runner!(run_emu, emu, "avx2,fma,f16c");
    runner!(run_real, real, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni");
}
