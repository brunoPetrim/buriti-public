//! NEON (ARM64) kernel of `Q2_0` (block layout and the meaning of the codes: `lowbit.rs`) for 1, 4 and 8 activations. Child module of
//! `neon.rs` (same two integer modes: `DP = false` is `vmull_s8` + `vpadalq_s16`, `DP = true` is `sdot`).
//!
//! A block of 64 weights is decoded ONCE into four vectors of int8 (code - 1: -1, 0, 1, 2), two blocks at a time. For each activation the
//! four groups of 32 give four exact int32 sums in one vector, and the float step is the one of the Rust code (`lowbit::dot_k`):
//! `acc += (dw * dx) * sum`, group after group, without a fused multiply-add. So the bits are the same for 1, 4 and 8 activations.
//!
//! Without ARM hardware the tests run this logic on the emulator (`neon_emu.rs`). On a real ARM CPU `active()` compares the kernel with
//! the Rust code at first use, and a difference sends only `Q2_0` back to the Rust code.
//!
//! `PQ2_0` (a70: the same codes, one scale for 128 weights) has its own row function, `dot_mode_pq`, with its own self-test and switch (`active_pq`).

use super::*;

const BB: usize = 18;

/// Every byte of the first (second, ...) four bytes of a half goes to the four lanes of its four codes.
static SPREAD: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7],
    [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11],
    [12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15],
];
/// Right shifts (negative counts of `ushl`) that bring code n of a byte to its low bits.
static SHIFTS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
/// Planted defect 1: codes 1 and 2 of a byte swapped.
static SHIFTS_BAD: [i8; 16] = [0, -4, -2, -6, 0, -4, -2, -6, 0, -4, -2, -6, 0, -4, -2, -6];

/// Test-only planted defect (`BURITI_PLANT_A58_NEONQ2=<n>`, ids 1 to 9); always 0 outside tests.
#[inline(always)]
fn plant() -> u32 {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A58_NEONQ2").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    }
    #[cfg(not(test))]
    0
}

/// The 64 weights of a block, in element order.
#[inline(always)]
unsafe fn weights(blk: *const u8, pl: u32) -> [int8x16_t; 4] {
    let q = vld1q_u8(blk.add(2));
    let sh = vld1q_s8(if pl == 1 { SHIFTS_BAD.as_ptr() } else { SHIFTS.as_ptr() });
    let (m, one) = (vdupq_n_u8(3), vdupq_n_s8(if pl == 3 { 0 } else { 1 }));
    macro_rules! w {
        ($n:expr) => {
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(q, vld1q_u8(SPREAD[$n].as_ptr())), sh), m)), one)
        };
    }
    [w!(0), w!(1), w!(if pl == 2 { 1 } else { 2 }), w!(3)]
}

/// One row of `Q2_0` blocks times `N` activations, in the integer mode `DP`.
#[inline(always)]
unsafe fn dot_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / BB;
    for x in &a {
        assert!(x.q.len() >= nb * 64 && x.d.len() >= nb * 2, "the activation is shorter than the row");
    }
    let pl = plant();
    let mut acc = [0f32; N];
    let p = row.as_ptr();
    let mut i = 0;
    while i + 2 <= nb {
        let (w0, w1) = (weights(p.add(i * BB), pl), weights(p.add((i + 1) * BB), pl));
        let (d0, d1) = (f16_at(row, i * BB), f16_at(row, if pl == 5 { i } else { i + 1 } * BB));
        let dw = [d0, d0, d1, d1];
        let dw = vld1q_f32(dw.as_ptr());
        for k in 0..N {
            let x = a[if pl == 7 && N == 8 && k == 7 { 6 } else { k }].q.as_ptr().add(i * 64);
            let s0 = dot32::<DP>(w0[0], w0[1], x);
            let s1 = dot32::<DP>(w0[2], w0[3], x.add(if pl == 8 { 0 } else { 32 }));
            let s2 = dot32::<DP>(w1[0], w1[1], x.add(64));
            let s3 = dot32::<DP>(w1[2], w1[3], x.add(96));
            // the four group sums, in order
            let s = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let v = vmulq_f32(vmulq_f32(dw, vld1q_f32(a[k].d.as_ptr().add(i * 2))), vcvtq_f32_s32(s));
            acc[k] = if pl == 6 {
                acc[k] + (vgetq_lane_f32::<0>(v) + vgetq_lane_f32::<1>(v)) + (vgetq_lane_f32::<2>(v) + vgetq_lane_f32::<3>(v))
            } else {
                acc[k] + vgetq_lane_f32::<0>(v) + vgetq_lane_f32::<1>(v) + vgetq_lane_f32::<2>(v) + vgetq_lane_f32::<3>(v)
            };
        }
        i += 2;
    }
    if i < nb && pl != 4 {
        let w = weights(p.add(i * BB), pl);
        let dw = f16_at(row, i * BB);
        for k in 0..N {
            let x = a[k].q.as_ptr().add(i * 64);
            let (s0, s1) = (vaddvq_s32(dot32::<DP>(w[0], w[1], x)), vaddvq_s32(dot32::<DP>(w[2], w[3], x.add(32))));
            acc[k] = acc[k] + dw * a[k].d[i * 2] * s0 as f32 + dw * a[k].d[i * 2 + 1] * s1 as f32;
        }
    }
    acc
}

/// Bytes of a block of `PQ2_0`: the scale and 32 bytes of codes (128 weights).
const PB: usize = 34;

/// One row of `PQ2_0` blocks times `N` activations: the two halves of a block are read as two blocks of `Q2_0` with the same scale.
#[inline(always)]
unsafe fn dot_pq_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / PB;
    for x in &a {
        assert!(x.q.len() >= nb * 128 && x.d.len() >= nb * 4, "the activation is shorter than the row");
    }
    let half = if crate_plant() == 14 { 0 } else { 16 }; // planted 14: the first half read twice
    let mut acc = [0f32; N];
    let p = row.as_ptr();
    for i in 0..nb {
        let (w0, w1) = (weights(p.add(i * PB), 0), weights(p.add(i * PB + half), 0));
        let dw = vdupq_n_f32(f16_at(row, i * PB));
        for k in 0..N {
            let x = a[k].q.as_ptr().add(i * 128);
            let (s0, s1) = (dot32::<DP>(w0[0], w0[1], x), dot32::<DP>(w0[2], w0[3], x.add(32)));
            let (s2, s3) = (dot32::<DP>(w1[0], w1[1], x.add(64)), dot32::<DP>(w1[2], w1[3], x.add(96)));
            let s = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let v = vmulq_f32(vmulq_f32(dw, vld1q_f32(a[k].d.as_ptr().add(i * 4))), vcvtq_f32_s32(s));
            acc[k] = acc[k] + vgetq_lane_f32::<0>(v) + vgetq_lane_f32::<1>(v) + vgetq_lane_f32::<2>(v) + vgetq_lane_f32::<3>(v);
        }
    }
    acc
}

/// The planted defect of the a70 kernels (`BURITI_PLANT_A70_BONSAI`); read here because this file is also type-checked outside the crate.
#[inline(always)]
fn crate_plant() -> u32 {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A70_BONSAI").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    }
    #[cfg(not(test))]
    0
}

#[inline(never)]
unsafe fn dot_pq_legacy<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_pq_g::<false, N>(row, a)
}

#[inline(never)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn dot_pq_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_pq_g::<true, N>(row, a)
}

/// `dot_mode` for `PQ2_0`.
///
/// # Safety
/// As `dot_mode`.
pub unsafe fn dot_mode_pq<const N: usize>(mode: Mode, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match mode {
        Mode::Legacy => dot_pq_legacy::<N>(row, a),
        Mode::Dotprod => dot_pq_dp::<N>(row, a),
    }
}

#[inline(never)]
unsafe fn dot_legacy<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_g::<false, N>(row, a)
}

#[inline(never)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn dot_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_g::<true, N>(row, a)
}

/// `N` = 1, 4 or 8 activations in an explicit mode.
///
/// # Safety
/// `Mode::Dotprod` only on a CPU with dotprod, or off ARM where it is emulated.
pub unsafe fn dot_mode<const N: usize>(mode: Mode, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match mode {
        Mode::Legacy => dot_legacy::<N>(row, a),
        Mode::Dotprod => dot_dp::<N>(row, a),
    }
}

/// Do 1, 4 and 8 activations give the bits of the Rust code on rows of 1 to 7 random blocks? `tamper` is applied to every result of one
/// activation (tests only).
pub fn self_test(mode: Mode, tamper: impl Fn(f32) -> f32) -> bool {
    let pl = plant();
    if pl == 9 {
        return true;
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s >> 20
    };
    for nb in 1..=7usize {
        let mut row: Vec<u8> = (0..nb * BB).map(|_| next() as u8).collect();
        for b in row.chunks_exact_mut(BB) {
            b[1] = 0x28 | (b[1] & 3); // a finite f16 scale, about 1/32
        }
        let acts: Vec<Act> = (0..8).map(|_| Act::new(Dtype::Q2_0, &(0..nb * 64).map(|_| (next() % 20001) as f32 / 10000.0 - 1.0).collect::<Vec<f32>>()).expect("quantized format")).collect();
        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
        // SAFETY: the callers pass a mode whose instructions exist (ARM64) or are emulated (tests).
        let (g8, g4) = unsafe { (dot_mode::<8>(mode, &row, r8), dot_mode::<4>(mode, &row, r4)) };
        for k in 0..8 {
            let want = super::super::dot_row_q_impl(Dtype::Q2_0, &row, r8[k]);
            let g1 = tamper(unsafe { dot_mode::<1>(mode, &row, [r8[k]]) }[0]);
            if !want.is_finite() || g1.to_bits() != want.to_bits() || g8[k].to_bits() != want.to_bits() || (k < 4 && g4[k].to_bits() != want.to_bits()) {
                return false;
            }
        }
    }
    true
}

/// `self_test` for `PQ2_0`.
pub fn self_test_pq(mode: Mode, tamper: impl Fn(f32) -> f32) -> bool {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s >> 20
    };
    for nb in 1..=5usize {
        let mut row: Vec<u8> = (0..nb * PB).map(|_| next() as u8).collect();
        for b in row.chunks_exact_mut(PB) {
            b[1] = 0x28 | (b[1] & 3); // a finite f16 scale, about 1/32
        }
        let acts: Vec<Act> = (0..8).map(|_| Act::new(Dtype::PQ2_0, &(0..nb * 128).map(|_| (next() % 20001) as f32 / 10000.0 - 1.0).collect::<Vec<f32>>()).expect("quantized format")).collect();
        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
        // SAFETY: the callers pass a mode whose instructions exist (ARM64) or are emulated (tests).
        let (g8, g4) = unsafe { (dot_mode_pq::<8>(mode, &row, r8), dot_mode_pq::<4>(mode, &row, r4)) };
        for k in 0..8 {
            let want = super::super::dot_row_q_impl(Dtype::PQ2_0, &row, r8[k]);
            let g1 = tamper(unsafe { dot_mode_pq::<1>(mode, &row, [r8[k]]) }[0]);
            if !want.is_finite() || g1.to_bits() != want.to_bits() || g8[k].to_bits() != want.to_bits() || (k < 4 && g4[k].to_bits() != want.to_bits()) {
                return false;
            }
        }
    }
    true
}

/// `active` for `PQ2_0`.
#[cfg(target_arch = "aarch64")]
pub fn active_pq() -> Option<Mode> {
    static M: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        if std::env::var("BURITI_NO_LOWBIT_NEON").is_ok_and(|v| !matches!(v.trim(), "" | "0")) || crate_plant() == 12 {
            return None;
        }
        let mode = active_mode();
        if self_test_pq(mode, |v| v) {
            return Some(mode);
        }
        eprintln!("[native] warning: the NEON kernel of PQ2_0 failed the self-test; this format uses the generic path (slower)");
        None
    })
}

/// The mode the kernel runs in, decided once per process; `None` = the Rust code: the self-test failed, `BURITI_NO_LOWBIT_NEON=1`
/// (diagnostic, environment only), or a defect of the Rust code is planted (tests), which the kernel would hide.
#[cfg(target_arch = "aarch64")]
pub fn active() -> Option<Mode> {
    static M: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let set = |k: &str| std::env::var(k).is_ok_and(|v| !matches!(v.trim(), "" | "0"));
        if set("BURITI_NO_LOWBIT_NEON") || (cfg!(test) && set("BURITI_PLANT_A46_Q2")) {
            return None;
        }
        let mode = active_mode();
        if self_test(mode, |v| v) {
            return Some(mode);
        }
        eprintln!("[native] warning: the NEON kernel of Q2_0 failed the self-test; this format uses the generic path (slower)");
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modes() -> Vec<Mode> {
        #[cfg(target_arch = "aarch64")]
        let dp = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let dp = true;
        if dp { vec![Mode::Legacy, Mode::Dotprod] } else { vec![Mode::Legacy] }
    }

    fn act(f: impl Fn(usize) -> f32, n: usize) -> Act {
        Act::new(Dtype::Q2_0, &(0..n).map(f).collect::<Vec<f32>>()).expect("quantized format")
    }

    fn same(row: &[u8], acts: &[Act], what: &str) {
        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k + 3]);
        for mode in modes() {
            // SAFETY: only the modes this CPU has (off ARM the instructions are emulated).
            let (g8, g4) = unsafe { (dot_mode::<8>(mode, row, r8), dot_mode::<4>(mode, row, r4)) };
            for k in 0..8 {
                let want = super::super::super::dot_row_q_impl(Dtype::Q2_0, row, r8[k]);
                let g1 = unsafe { dot_mode::<1>(mode, row, [r8[k]]) }[0];
                assert_eq!(g1.to_bits(), want.to_bits(), "{mode:?} x1 act {k}, {what}: {g1} vs {want}");
                assert_eq!(g8[k].to_bits(), want.to_bits(), "{mode:?} x8 act {k}, {what}: {} vs {want}", g8[k]);
                if k >= 3 && k < 7 {
                    assert_eq!(g4[k - 3].to_bits(), want.to_bits(), "{mode:?} x4 act {k}, {what}: {} vs {want}", g4[k - 3]);
                }
            }
        }
    }

    /// Every value of every byte of a block, rows of 1 to 5 blocks, and the largest sums, against the Rust code, bit for bit.
    #[test]
    fn a58_neon_q2_equals_the_rust_code_bit_for_bit() {
        let mut s = 0x5717_BEEF_0A58_0001u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s >> 16
        };
        let acts: Vec<Act> = (0..8).map(|k| act(|j| (((j * 7919 + k * 104_729 + 13) % 2003) as f32 / 1001.0 - 1.0) * (0.5 + k as f32), 5 * 64)).collect();
        for pos in 2..BB {
            for v in 0..=255u8 {
                let nb = 1 + (v as usize + pos) % 5;
                let mut row: Vec<u8> = (0..nb * BB).map(|_| next() as u8).collect();
                for b in row.chunks_exact_mut(BB) {
                    b[1] = 0x28 | (b[1] & 3);
                }
                let at = (v as usize / 5) % nb;
                row[at * BB + pos] = v;
                same(&row, &acts, &format!("byte {pos} of block {at} = {v}, {nb} blocks"));
            }
        }
        for fill in [0xFFu8, 0x00, 0xAA, 0x55] {
            for sign in [1.0f32, -1.0] {
                let mut row = vec![fill; 3 * BB];
                for b in row.chunks_exact_mut(BB) {
                    (b[0], b[1]) = (0xEC, 0x35);
                }
                let acts: Vec<Act> = (0..8).map(|_| act(|_| sign * 3.1, 3 * 64)).collect();
                same(&row, &acts, &format!("fill {fill:#x}, sign {sign}"));
            }
        }
    }

    /// Weights by hand: byte 0b11_10_01_00 holds the codes 0, 1, 2, 3, that is -1, 0, 1, 2. With an activation of ones in one place
    /// (127 after quantization, scale 1/127) the dot product is that weight times the scale 0.5.
    #[test]
    fn a58_neon_q2_weights_by_hand() {
        let mut row = vec![0b11_10_01_00u8; BB];
        (row[0], row[1]) = (0x00, 0x38); // 0.5
        for mode in modes() {
            for j in 0..64 {
                let x = act(|i| if i == j { 1.0 } else { 0.0 }, 64);
                let got = unsafe { dot_mode::<1>(mode, &row, [&x]) }[0];
                let want = [-0.5f32, 0.0, 0.5, 1.0][j % 4];
                assert!((got - want).abs() < 1e-5, "{mode:?} weight {j}: {got} vs {want}");
            }
        }
    }

    /// PQ2_0: random rows for 1, 4 and 8 activations against the Rust code, the self-test refuses one wrong bit, and by hand: weight `j` alone, with the
    /// scale 0.5 and every byte holding the weights -1, 0, 1, 2, except the last byte (all 2).
    #[test]
    fn a70_neon_pq2_equals_the_rust_code_and_the_weights_by_hand() {
        let mut row = vec![0b11_10_01_00u8; PB];
        (row[0], row[1], row[33]) = (0x00, 0x38, 0xFF);
        for mode in modes() {
            assert!(self_test_pq(mode, |v| v), "{mode:?}");
            assert!(!self_test_pq(mode, |v| f32::from_bits(v.to_bits() ^ 1)), "{mode:?}: one wrong bit must be refused");
            for j in 0..128 {
                let x = Act::new(Dtype::PQ2_0, &(0..128).map(|i| if i == j { 1.0 } else { 0.0 }).collect::<Vec<f32>>()).expect("quantized format");
                let got = unsafe { dot_mode_pq::<1>(mode, &row, [&x]) }[0];
                let want = if j >= 124 { 1.0 } else { [-0.5f32, 0.0, 0.5, 1.0][j % 4] };
                assert!((got - want).abs() < 1e-5, "{mode:?} weight {j}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn a58_neon_q2_the_self_test_has_teeth() {
        for mode in modes() {
            assert!(self_test(mode, |v| v), "{mode:?}");
            assert!(!self_test(mode, |v| f32::from_bits(v.to_bits() ^ 1)), "{mode:?}: one wrong bit must be refused");
        }
    }
}
