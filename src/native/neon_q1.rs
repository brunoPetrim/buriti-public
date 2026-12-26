//! NEON (ARM64) kernels of `Q1_0` and `PTQ1_0` (block layouts and the meaning of the codes: `lowbit.rs`) for 1, 4 and 8 activations.
//! Child module of `neon.rs`, a sibling of `neon_q2.rs` with the same two integer modes and the same float step: a block of 128 weights
//! is decoded ONCE into eight vectors of int8 (-1, 0 or 1), the four groups of 32 give four exact int32 sums, and
//! `acc += (dw * dx) * sum` runs group after group, without a fused multiply-add, as in `lowbit::dot_k`. So the bits are the same for
//! 1, 4 and 8 activations.
//!
//! Without ARM hardware the tests run this logic on the emulator (`neon_emu.rs`). On a real ARM CPU `active()` compares each format with
//! the Rust code at first use, and a difference sends only that format back to the Rust code.

use super::*;

/// The two formats of this file (const parameter of the kernel).
const Q1: u8 = 0;
const PTQ: u8 = 1;

const fn bb<const K: u8>() -> usize {
    if K == Q1 { 18 } else { 28 }
}
const fn dtype<const K: u8>() -> Dtype {
    if K == Q1 { Dtype::Q1_0 } else { Dtype::PTQ1_0 }
}

/// Bit c of a byte belongs to weight c (lowest bit first).
static BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
/// Planted defect 1: highest bit first.
static BITS_BAD: [u8; 16] = [128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1];

/// `PTQ1_0`: trit n of a byte b is read from `b * 3^n mod 256`. The 48 weights after the stage of 16 bytes, as (byte, factor) pairs. The
/// bytes are indices into the 16 bytes that start at byte 12 of the block: 4..=11 are the stage of 8 bytes, 12 and 13 are `qh`.
static TAIL_BYTE: [[u8; 16]; 3] = [
    [4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11],
    [4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11],
    [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13],
];
static TAIL_POW: [[u8; 16]; 3] = [
    [1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3],
    [9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27],
    [81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27],
];
/// Planted defect 5: `qh` byte by byte instead of trit by trit.
static QH_BAD: [[u8; 16]; 2] =
    [[4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12, 13, 13, 13, 13], [81, 81, 81, 81, 81, 81, 81, 81, 1, 3, 9, 27, 1, 3, 9, 27]];

/// Test-only planted defect (`BURITI_PLANT_A60_NEONQ1=<n>`, ids 1 to 10); always 0 outside tests.
#[inline(always)]
fn plant() -> u32 {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A60_NEONQ1").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    }
    #[cfg(not(test))]
    0
}

/// 16 weights of `Q1_0` from the bytes `2 * n` and `2 * n + 1` of the quants: +1 for a set bit, -1 for a clear one.
#[inline(always)]
unsafe fn weights_q1(q: uint8x16_t, n: usize, pl: u32) -> int8x16_t {
    let (a, b) = ((2 * n) as u8, (2 * n + if pl == 2 { 0 } else { 1 }) as u8);
    let idx = [a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b];
    let bits = vld1q_u8(if pl == 1 { BITS_BAD.as_ptr() } else { BITS.as_ptr() });
    let set = vtstq_u8(vqtbl1q_u8(q, vld1q_u8(idx.as_ptr())), bits);
    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(set, vdupq_n_u8(2))), vdupq_n_s8(if pl == 3 { 0 } else { 1 }))
}

/// 16 trits as -1, 0, 1: `((v * 3) >> 8) - 1 = (v >= 86) + (v >= 171) - 1`, and a comparison that holds is the byte -1.
#[inline(always)]
unsafe fn trits(v: uint8x16_t, pl: u32) -> int8x16_t {
    let one = vreinterpretq_s8_u8(vcgeq_u8(v, vdupq_n_u8(if pl == 4 { 87 } else { 86 })));
    let two = vreinterpretq_s8_u8(vcgeq_u8(v, vdupq_n_u8(171)));
    vsubq_s8(vsubq_s8(vdupq_n_s8(-1), one), two)
}

/// The 128 weights of a block, in element order.
#[inline(always)]
unsafe fn weights<const K: u8>(blk: *const u8, pl: u32) -> [int8x16_t; 8] {
    if K == Q1 {
        let q = vld1q_u8(blk.add(2));
        return [
            weights_q1(q, 0, pl),
            weights_q1(q, 1, pl),
            weights_q1(q, 2, pl),
            weights_q1(q, 3, pl),
            weights_q1(q, 4, pl),
            weights_q1(q, 5, pl),
            weights_q1(q, 6, pl),
            weights_q1(q, 7, pl),
        ];
    }
    // the stage of 16 bytes: elements 16 * n + m; then the stage of 8 bytes and `qh` (bytes 12..28 also hold `d`, which no index reads)
    let (lo, hi) = (vld1q_u8(blk), vld1q_u8(blk.add(12)));
    macro_rules! tail {
        ($n:expr) => {{
            let (b, p) = if pl == 5 && $n == 2 { (&QH_BAD[0], &QH_BAD[1]) } else { (&TAIL_BYTE[$n], &TAIL_POW[if pl == 10 && $n == 1 { 0 } else { $n }]) };
            trits(vmulq_u8(vqtbl1q_u8(hi, vld1q_u8(b.as_ptr())), vld1q_u8(p.as_ptr())), pl)
        }};
    }
    [
        trits(lo, pl),
        trits(vmulq_u8(lo, vdupq_n_u8(3)), pl),
        trits(vmulq_u8(lo, vdupq_n_u8(9)), pl),
        trits(vmulq_u8(lo, vdupq_n_u8(27)), pl),
        trits(vmulq_u8(lo, vdupq_n_u8(81)), pl),
        tail!(0),
        tail!(1),
        tail!(2),
    ]
}

/// One row of blocks times `N` activations, in the integer mode `DP`.
#[inline(always)]
unsafe fn dot_g<const K: u8, const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let bb = bb::<K>();
    let nb = row.len() / bb;
    for x in &a {
        assert!(x.q.len() >= nb * 128 && x.d.len() >= nb * 4, "the activation is shorter than the row");
    }
    let pl = plant();
    let d_at = if K == Q1 { 0 } else { 26 };
    let mut acc = [0f32; N];
    for i in 0..nb {
        let w = weights::<K>(row.as_ptr().add(i * bb), pl);
        let dw = vdupq_n_f32(f16_at(row, if pl == 8 && i == 1 { 0 } else { i } * bb + d_at));
        for k in 0..N {
            let x = a[if pl == 7 && N == 8 && k == 7 { 6 } else { k }].q.as_ptr().add(i * 128);
            let s0 = dot32::<DP>(w[0], w[1], x);
            let s1 = dot32::<DP>(w[2], w[3], x.add(32));
            let s2 = dot32::<DP>(w[4], w[5], x.add(64));
            let s3 = dot32::<DP>(w[6], w[7], x.add(96));
            // the four group sums, in order
            let s = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let v = vmulq_f32(vmulq_f32(dw, vld1q_f32(a[k].d.as_ptr().add(i * 4))), vcvtq_f32_s32(s));
            acc[k] = if pl == 6 {
                acc[k] + (vgetq_lane_f32::<0>(v) + vgetq_lane_f32::<1>(v)) + (vgetq_lane_f32::<2>(v) + vgetq_lane_f32::<3>(v))
            } else {
                acc[k] + vgetq_lane_f32::<0>(v) + vgetq_lane_f32::<1>(v) + vgetq_lane_f32::<2>(v) + vgetq_lane_f32::<3>(v)
            };
        }
    }
    acc
}

#[inline(never)]
unsafe fn dot_legacy<const K: u8, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_g::<K, false, N>(row, a)
}

#[inline(never)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn dot_dp<const K: u8, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_g::<K, true, N>(row, a)
}

/// `N` = 1, 4 or 8 activations in an explicit mode; `d` is `Q1_0` or `PTQ1_0`.
///
/// # Safety
/// `Mode::Dotprod` only on a CPU with dotprod, or off ARM where it is emulated.
pub unsafe fn dot_mode<const N: usize>(mode: Mode, d: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match (d == Dtype::Q1_0, mode) {
        (true, Mode::Legacy) => dot_legacy::<Q1, N>(row, a),
        (true, Mode::Dotprod) => dot_dp::<Q1, N>(row, a),
        (false, Mode::Legacy) => dot_legacy::<PTQ, N>(row, a),
        (false, Mode::Dotprod) => dot_dp::<PTQ, N>(row, a),
    }
}

/// Do 1, 4 and 8 activations give the bits of the Rust code on rows of 1 to 5 random blocks? `tamper` is applied to every result of one
/// activation (tests only).
fn self_test_k<const K: u8>(mode: Mode, tamper: impl Fn(f32) -> f32) -> bool {
    let pl = plant();
    if pl == 9 {
        return true;
    }
    let (d, bb) = (dtype::<K>(), bb::<K>());
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s >> 20
    };
    for nb in 1..=5usize {
        let mut row: Vec<u8> = (0..nb * bb).map(|_| next() as u8).collect();
        for b in row.chunks_exact_mut(bb) {
            let hi = if K == Q1 { 1 } else { 27 };
            b[hi] = 0x28 | (b[hi] & 3); // a finite f16 scale, about 1/32
        }
        let acts: Vec<Act> = (0..8).map(|_| Act::new(d, &(0..nb * 128).map(|_| (next() % 20001) as f32 / 10000.0 - 1.0).collect::<Vec<f32>>()).expect("quantized format")).collect();
        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
        // SAFETY: the callers pass a mode whose instructions exist (ARM64) or are emulated (tests).
        let (g8, g4) = unsafe { (dot_mode::<8>(mode, d, &row, r8), dot_mode::<4>(mode, d, &row, r4)) };
        for k in 0..8 {
            let want = super::super::dot_row_q_impl(d, &row, r8[k]);
            let g1 = tamper(unsafe { dot_mode::<1>(mode, d, &row, [r8[k]]) }[0]);
            if !want.is_finite() || g1.to_bits() != want.to_bits() || g8[k].to_bits() != want.to_bits() || (k < 4 && g4[k].to_bits() != want.to_bits()) {
                return false;
            }
        }
    }
    true
}

/// `self_test_k` for `Q1_0` or `PTQ1_0`.
pub fn self_test(mode: Mode, d: Dtype, tamper: impl Fn(f32) -> f32) -> bool {
    if d == Dtype::Q1_0 { self_test_k::<Q1>(mode, tamper) } else { self_test_k::<PTQ>(mode, tamper) }
}

/// The mode the kernel of `d` (`Q1_0` or `PTQ1_0`) runs in, decided once per process and format; `None` = the Rust code: the self-test
/// failed, `BURITI_NO_LOWBIT_NEON=1` (diagnostic, environment only), or a defect of the Rust code is planted (tests), which the kernel
/// would hide.
#[cfg(target_arch = "aarch64")]
pub fn active(d: Dtype) -> Option<Mode> {
    static M: [std::sync::OnceLock<Option<Mode>>; 2] = [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    let q1 = d == Dtype::Q1_0;
    *M[if q1 { 0 } else { 1 }].get_or_init(|| {
        let set = |k: &str| std::env::var(k).is_ok_and(|v| !matches!(v.trim(), "" | "0"));
        if set("BURITI_NO_LOWBIT_NEON") || (cfg!(test) && set(if q1 { "BURITI_PLANT_A46_Q1" } else { "BURITI_PLANT_A46_PTQ" })) {
            return None;
        }
        let mode = active_mode();
        if self_test(mode, d, |v| v) {
            return Some(mode);
        }
        eprintln!("[native] warning: the NEON kernel of {d:?} failed the self-test; this format uses the generic path (slower)");
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMATS: [(Dtype, usize, usize); 2] = [(Dtype::Q1_0, 18, 0), (Dtype::PTQ1_0, 28, 26)]; // format, bytes per block, offset of the scale

    fn modes() -> Vec<Mode> {
        #[cfg(target_arch = "aarch64")]
        let dp = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let dp = true;
        if dp { vec![Mode::Legacy, Mode::Dotprod] } else { vec![Mode::Legacy] }
    }

    fn act(d: Dtype, f: impl Fn(usize) -> f32, n: usize) -> Act {
        Act::new(d, &(0..n).map(f).collect::<Vec<f32>>()).expect("quantized format")
    }

    fn same(d: Dtype, row: &[u8], acts: &[Act], what: &str) {
        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k + 3]);
        for mode in modes() {
            // SAFETY: only the modes this CPU has (off ARM the instructions are emulated).
            let (g8, g4) = unsafe { (dot_mode::<8>(mode, d, row, r8), dot_mode::<4>(mode, d, row, r4)) };
            for k in 0..8 {
                let want = super::super::super::dot_row_q_impl(d, row, r8[k]);
                let g1 = unsafe { dot_mode::<1>(mode, d, row, [r8[k]]) }[0];
                assert_eq!(g1.to_bits(), want.to_bits(), "{d:?} {mode:?} x1 act {k}, {what}: {g1} vs {want}");
                assert_eq!(g8[k].to_bits(), want.to_bits(), "{d:?} {mode:?} x8 act {k}, {what}: {} vs {want}", g8[k]);
                if k >= 3 && k < 7 {
                    assert_eq!(g4[k - 3].to_bits(), want.to_bits(), "{d:?} {mode:?} x4 act {k}, {what}: {} vs {want}", g4[k - 3]);
                }
            }
        }
    }

    /// Every value of every byte of a block, rows of 1 to 4 blocks, and the largest sums, against the Rust code, bit for bit.
    #[test]
    fn a60_neon_q1_equals_the_rust_code_bit_for_bit() {
        let mut s = 0x5717_BEEF_0A60_0001u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s >> 16
        };
        for (d, bb, d_at) in FORMATS {
            let acts: Vec<Act> = (0..8).map(|k| act(d, |j| (((j * 7919 + k * 104_729 + 13) % 2003) as f32 / 1001.0 - 1.0) * (0.5 + k as f32), 4 * 128)).collect();
            for pos in (0..bb).filter(|p| *p != d_at && *p != d_at + 1) {
                for v in 0..=255u8 {
                    let nb = 1 + (v as usize + pos) % 4;
                    let mut row: Vec<u8> = (0..nb * bb).map(|_| next() as u8).collect();
                    for b in row.chunks_exact_mut(bb) {
                        b[d_at + 1] = 0x28 | (b[d_at + 1] & 3);
                    }
                    let at = (v as usize / 4) % nb;
                    row[at * bb + pos] = v;
                    same(d, &row, &acts, &format!("byte {pos} of block {at} = {v}, {nb} blocks"));
                }
            }
            for fill in [0xFFu8, 0x00, 0xAA, 0x55] {
                for sign in [1.0f32, -1.0] {
                    let mut row = vec![fill; 3 * bb];
                    for b in row.chunks_exact_mut(bb) {
                        (b[d_at], b[d_at + 1]) = (0xEC, 0x35);
                    }
                    let acts: Vec<Act> = (0..8).map(|_| act(d, |_| sign * 3.1, 3 * 128)).collect();
                    same(d, &row, &acts, &format!("fill {fill:#x}, sign {sign}"));
                }
            }
        }
    }

    /// Weights by hand, without the Rust code: an activation of one single 1 reads one weight times the scale 0.5.
    #[test]
    fn a60_neon_q1_weights_by_hand() {
        // Q1_0: byte 0b0000_0101 holds + - + - - - - -
        let mut row = vec![0b0000_0101u8; 18];
        (row[0], row[1]) = (0x00, 0x38); // 0.5
        // PTQ1_0: the byte 128 is 0.5, in base 3 the digits 1 1 1 1 1: every weight 0; byte 0 of the block is 0 (digits 0, every weight
        // -1) and byte 25, the second of `qh`, is 255 (digits 2, every weight +1)
        let mut p = vec![128u8; 28];
        (p[0], p[25], p[26], p[27]) = (0, 255, 0x00, 0x38);
        let q1 = |j: usize| if j % 8 == 0 || j % 8 == 2 { 0.5f32 } else { -0.5 };
        let ptq = |j: usize| if j < 80 && j % 16 == 0 { -0.5f32 } else if j > 120 && j % 2 == 1 { 0.5 } else { 0.0 };
        for mode in modes() {
            for j in 0..128 {
                for (d, row, want) in [(Dtype::Q1_0, &row, q1(j)), (Dtype::PTQ1_0, &p, ptq(j))] {
                    let x = act(d, |i| if i == j { 1.0 } else { 0.0 }, 128);
                    let got = unsafe { dot_mode::<1>(mode, d, row, [&x]) }[0];
                    assert!((got - want).abs() < 1e-5, "{d:?} {mode:?} weight {j}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn a60_neon_q1_the_self_test_has_teeth() {
        for (d, _, _) in FORMATS {
            for mode in modes() {
                assert!(self_test(mode, d, |v| v), "{d:?} {mode:?}");
                assert!(!self_test(mode, d, |v| f32::from_bits(v.to_bits() ^ 1)), "{d:?} {mode:?}: one wrong bit must be refused");
            }
        }
    }
}
