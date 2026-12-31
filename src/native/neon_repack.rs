//! ARM64 repacked weights (rows interleaved 8 by 8) and the kernels that multiply them: Q4_K and Q6_K, with `sdot` (FEAT_DotProd)
//! and, for 2 or more activations at once, `smmla` (FEAT_I8MM). ROADMAP "ARM64 speed", steps 2 and 3.
//!
//! **What was and was not shown (read this first).** Nothing here ran on ARM hardware. What is proven, on the development
//! machine and through the emulator of `neon_emu.rs` (the instructions follow the ARM definitions; the lane order of `sdot`,
//! `smmla`, `zip`, `uzp`, `addp` is checked by hand in tests): every repacked kernel gives the SAME BITS as the existing
//! non-repacked NEON kernels of `neon.rs` (`dot_q4k_dp`, `dot_q6k_dp`, and the legacy ones), for 1, 4 and 8 activations, with
//! both integer products, on random data and on the extreme values (weights all ones, activations at -128/127). The speed is
//! NOT known: every statement about speed in this file or in the decision draft is an expectation, not a measurement.
//!
//! **Why the results are bit-identical to the non-repacked kernels.** Q4_K and Q6_K reduce the integer lanes to ONE integer per
//! (row, block) before any float step (see `lanes_reduced_to_integer` in `neon.rs`), and integer sums are exact, so the order of
//! the products (`sdot` lanes, `smmla` 2x2 tiles, interleaved rows) cannot change them. The float step per (row, block) is then
//! the very same sequence of IEEE operations as in the scalar tail of `dot_q4k_g` / `dot_q6k_g`, done four rows at a time with
//! separate multiply / subtract / add instructions (never a fused multiply-add), and the blocks are added in order. So there is no
//! "different summation order" caveat here, unlike the x86 repack (D48/D52), and `BURITI_NO_REPACK=1` gives the same logits.
//!
//! **Layout of a group of 8 rows** (one 256-column block per `BB` bytes, blocks one after the other; all multi-byte values are
//! little-endian, as on every ARM64 platform the program targets):
//!
//! Q4_K, `BB4` = 1216 bytes (the original 8 x 144 = 1152, +5.6%: `d` and `dmin` are stored as f32, already converted from f16, so
//! the kernel does no conversion):
//!   [  0..32)   d    f32 x 8 (row 0..8)        [ 32..64)   dmin f32 x 8
//!   [ 64..128)  scales u8: [sub-block g 0..8][row 0..8]      [128..192)  mins u8: [g 0..8][row 0..8]
//!   [192..1216) qs: [chunk k 0..16][row 0..8][8 bytes] = bytes 8k..8k+8 of the 128 `qs` bytes of the row. Chunk k belongs to the
//!               sub-block pair jp = k / 4: the low nibbles are sub-block 2jp, the high nibbles sub-block 2jp + 1, elements
//!               8(k % 4) .. +8 of each.
//! Q6_K, `BB6` = 1696 bytes (the original 8 x 210 = 1680, +1%):
//!   [  0..32)   d f32 x 8      [32..160)  scales i8: [s 0..16][row 0..8], s = 8n + 2p + e as in the original `scales[s]`
//!   [160..1696) qs: [unit u 0..8][stream 0..3][row 0..8][8 bytes], u = 4n + c (half n, 8-position chunk c), stream 0 = ql[64n + 8c ..],
//!               stream 1 = ql[64n + 32 + 8c ..], stream 2 = qh[32n + 8c ..] (each 8 bytes).
//! A 16-byte load at row pair `rp` gives rows (2rp, 2rp + 1), 8 bytes each: the operand `smmla` wants (a 2 x 8 matrix), and, with
//! the 8 activation bytes duplicated, the operand `sdot` wants (lanes [row 2rp: k0..3, row 2rp: k4..7, row 2rp+1: k0..3, ...]).
//!
//! Q5_K (ROADMAP item 34a, 1440 bytes, +2.3% over the 8 x 176 of the file; `d` and `dmin` stay f16 and are converted with `fcvtl`):
//!   [  0..16)   d f16 x 8      [ 16..32)  dmin f16 x 8      [ 32..96)  scales u8 [g 0..8][row 0..8]      [ 96..160)  mins u8 [g][row]
//!   [160..1184) qs: as Q4_K (chunk k 0..16, row 0..8, 8 bytes)      [1184..1440) qh: [chunk c 0..4][row 0..8][8 bytes] = bytes 8c..8c+8
//!               of the 32 `qh` bytes of the row; the 5th bit of the elements of sub-block g is bit g of those bytes.
//! The Q5_K kernel is the Q4_K kernel plus the 5th bit, and it is bit-identical to the scalar path (`dot_row_q_impl`) and to the plain
//! NEON kernel `neon::dot_q5k`, for the same reason as Q4_K.
//!
//! Memory: this is an anonymous copy of the weights (like the x86 repack): Q4_K 1.056x and Q6_K 1.010x the file bytes, while the
//! original file-backed pages are no longer read (the kernel may drop them; only on Windows does the loader release them
//! explicitly). On a phone with little RAM `BURITI_NO_REPACK=1` keeps the memory-mapped weights only.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
use super::neon_emu::*;

use super::{f16_at, scale_min_k4, Act};
use crate::native::armperf;
use crate::native::repack::{ArmFlavor, ArmKind};

// ---- layout constants ----
const BB4: usize = 1216;
const Q4_D: usize = 0;
const Q4_DMIN: usize = 32;
const Q4_SC: usize = 64;
const Q4_MN: usize = 128;
const Q4_Q: usize = 192;
const ROW4: usize = 144;
const BB6: usize = 1696;
const Q6_D: usize = 0;
const Q6_SC: usize = 32;
const Q6_Q: usize = 160;
const ROW6: usize = 210;
const BB5: usize = 1440;
const Q5_D: usize = 0;
const Q5_DMIN: usize = 16;
const Q5_SC: usize = 32;
const Q5_MN: usize = 96;
const Q5_Q: usize = 160;
const Q5_QH: usize = 1184;
const ROW5: usize = 176;

// Test hook (tests only): a deliberately planted defect in a kernel, to prove that the tests fail on it. Compiles to `false`.
#[cfg(test)]
thread_local! {
    static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn a35_env_plant() -> u8 {
    static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A35_ARM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}
#[inline(always)]
fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        // ids 13..=15 (round a35, the row-pair blocking of the sdot kernels) can also be planted for a whole test run by
        // `BURITI_PLANT_A35_ARM=<n>` (read once per process); the other ids only through `with_plant`.
        PLANT.with(|c| c.get() == _n) || (_n >= 13 && a35_env_plant() == _n)
    }
    #[cfg(not(test))]
    false
}

/// Planted defects of the Q4_1 layout and kernel (round a59): `BURITI_PLANT_A59_Q41=<n>` for a whole test run (table in tools/plants.js), or
/// `with_plant(100 + n)` inside a test. Compiles to `false` outside tests.
#[inline(always)]
fn a59(_n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let env = *P.get_or_init(|| std::env::var("BURITI_PLANT_A59_Q41").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
        env == _n || PLANT.with(|c| c.get() == 100 + _n)
    }
    #[cfg(not(test))]
    false
}

// =====================================================================================================================
// Repacking (portable, plain Rust: runs and is tested on any CPU)
// =====================================================================================================================

fn put_f32(o: &mut [u8], at: usize, v: f32) {
    o[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Repacks 8 rows (each with `nb` blocks in the original layout) into `nb` blocks of the layout of the module comment (`out`).
pub fn repack_group(kind: ArmKind, rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    match kind {
        ArmKind::Q4K => repack_q4k(rows, nb, out),
        ArmKind::Q6K => repack_q6k(rows, nb, out),
        ArmKind::Q5K => repack_q5k(rows, nb, out),
        k => repack32(k, rows, nb, out),
    }
}

// 32-column formats (Q8_0, Q4_0, Q5_0): one block of 8 rows is `bb` bytes = exactly the 8 original blocks.
//   [0..16)   d as f16, 8 rows (row order), converted to f32 in the kernel with `fcvtl` (no memory overhead)
//   Q8_0 [16..272)  [chunk j 0..4][row 0..8][8 bytes] = bytes 8j..8j+8 of the 32 int8 weights of the row
//   Q4_0 [16..144)  [chunk c 0..2][row 0..8][8 bytes] = bytes 8c..8c+8 of the 16 nibble bytes (low nibbles: elements 8c.., high nibbles: 16 + 8c..)
//   Q4_1 as Q4_0, then [144..160) the minimums as f16, 8 rows (round a59)
//   Q5_0 as Q4_0, then [144..176) the 5th bits: [chunk c 0..4][row 0..8] one byte = (qh >> 8c) & 0xFF (bit k = element 8c + k)
const B32_D: usize = 0;
const B32_Q: usize = 16;
const B32_QH: usize = 144;
const B32_M: usize = 144;

fn repack32(kind: ArmKind, rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    let (sb, bb) = (kind.src_block(), kind.bb());
    assert_eq!(out.len(), nb * bb);
    for i in 0..nb {
        let o = &mut out[i * bb..(i + 1) * bb];
        for r in 0..8 {
            let blk = &rows[r][i * sb..(i + 1) * sb];
            o[B32_D + 2 * r..B32_D + 2 * r + 2].copy_from_slice(&blk[0..2]);
            match kind {
                ArmKind::Q8_0 => {
                    for j in 0..4 {
                        o[B32_Q + j * 64 + r * 8..B32_Q + j * 64 + r * 8 + 8].copy_from_slice(&blk[2 + 8 * j..2 + 8 * j + 8]);
                    }
                }
                ArmKind::Q4_0 => {
                    for c in 0..2 {
                        o[B32_Q + c * 64 + r * 8..B32_Q + c * 64 + r * 8 + 8].copy_from_slice(&blk[2 + 8 * c..2 + 8 * c + 8]);
                    }
                }
                ArmKind::Q4_1 => {
                    for c in 0..2 {
                        o[B32_Q + c * 64 + r * 8..B32_Q + c * 64 + r * 8 + 8].copy_from_slice(&blk[4 + 8 * c..4 + 8 * c + 8]);
                    }
                    let to = if a59(5) { r ^ 1 } else { r }; // planted: the minimum of the neighbouring row
                    o[B32_M + 2 * to..B32_M + 2 * to + 2].copy_from_slice(&blk[2..4]);
                }
                ArmKind::Q5_0 => {
                    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                    for c in 0..2 {
                        o[B32_Q + c * 64 + r * 8..B32_Q + c * 64 + r * 8 + 8].copy_from_slice(&blk[6 + 8 * c..6 + 8 * c + 8]);
                    }
                    for c in 0..4 {
                        o[B32_QH + c * 8 + r] = ((qh >> (8 * c)) & 0xFF) as u8;
                    }
                }
                _ => unreachable!("repack32 is for the 32-column kinds"),
            }
        }
    }
}

fn repack_q4k(rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    assert_eq!(out.len(), nb * BB4);
    for i in 0..nb {
        let o = &mut out[i * BB4..(i + 1) * BB4];
        for r in 0..8 {
            let blk = &rows[r][i * ROW4..(i + 1) * ROW4];
            put_f32(o, Q4_D + 4 * r, f16_at(blk, 0));
            put_f32(o, Q4_DMIN + 4 * r, f16_at(blk, 2));
            for g in 0..8 {
                let (sc, mn) = scale_min_k4(g, &blk[4..16]);
                o[Q4_SC + g * 8 + r] = sc as u8; // 0..63
                o[Q4_MN + g * 8 + r] = mn as u8; // 0..63
            }
            for k in 0..16 {
                o[Q4_Q + k * 64 + r * 8..Q4_Q + k * 64 + r * 8 + 8].copy_from_slice(&blk[16 + k * 8..16 + k * 8 + 8]);
            }
        }
    }
}

fn repack_q5k(rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    assert_eq!(out.len(), nb * BB5);
    for i in 0..nb {
        let o = &mut out[i * BB5..(i + 1) * BB5];
        for r in 0..8 {
            let blk = &rows[r][i * ROW5..(i + 1) * ROW5];
            o[Q5_D + 2 * r..Q5_D + 2 * r + 2].copy_from_slice(&blk[0..2]);
            o[Q5_DMIN + 2 * r..Q5_DMIN + 2 * r + 2].copy_from_slice(&blk[2..4]);
            for g in 0..8 {
                let (sc, mn) = scale_min_k4(g, &blk[4..16]);
                o[Q5_SC + g * 8 + r] = sc as u8; // 0..63
                o[Q5_MN + g * 8 + r] = mn as u8; // 0..63
            }
            for k in 0..16 {
                o[Q5_Q + k * 64 + r * 8..Q5_Q + k * 64 + r * 8 + 8].copy_from_slice(&blk[48 + k * 8..48 + k * 8 + 8]);
            }
            for c in 0..4 {
                o[Q5_QH + c * 64 + r * 8..Q5_QH + c * 64 + r * 8 + 8].copy_from_slice(&blk[16 + c * 8..16 + c * 8 + 8]);
            }
        }
    }
}

fn repack_q6k(rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    assert_eq!(out.len(), nb * BB6);
    for i in 0..nb {
        let o = &mut out[i * BB6..(i + 1) * BB6];
        for r in 0..8 {
            let blk = &rows[r][i * ROW6..(i + 1) * ROW6];
            put_f32(o, Q6_D + 4 * r, f16_at(blk, 208));
            for s in 0..16 {
                o[Q6_SC + s * 8 + r] = blk[192 + s];
            }
            for n in 0..2 {
                for c in 0..4 {
                    let u = 4 * n + c;
                    let src = [64 * n + 8 * c, 64 * n + 32 + 8 * c, 128 + 32 * n + 8 * c];
                    for (st, &from) in src.iter().enumerate() {
                        let to = Q6_Q + u * 192 + st * 64 + r * 8;
                        o[to..to + 8].copy_from_slice(&blk[from..from + 8]);
                    }
                }
            }
        }
    }
}

// =====================================================================================================================
// Kernels
// =====================================================================================================================

/// `smmla`: acc (2x2 int32, row-major) += a (2x8 int8) * b^T (b is 2x8 too). On ARM64 an inline-assembly wrapper (the
/// `vmmlaq_s32` intrinsic is still unstable in Rust 1.100, `stdarch_neon_i8mm`); off ARM64 the emulation of `neon_emu.rs`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn mmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    std::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    acc
}
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn mmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    vmmlaq_s32(acc, a, b)
}

/// 8 activation bytes duplicated into both halves (the `sdot` operand for a 2-row weight vector).
#[inline(always)]
unsafe fn dup8(p: *const i8) -> int8x16_t {
    let v = vld1_s8(p);
    vcombine_s8(v, v)
}

/// 8 bytes of activation `a` then 8 of activation `b` (the `smmla` operand: a 2 x 8 matrix, one activation per row).
#[inline(always)]
unsafe fn pair8(pa: *const i8, pb: *const i8) -> int8x16_t {
    vcombine_s8(vld1_s8(pa), vld1_s8(pb))
}

/// The 8 row values at `p` (one byte per row) as four vectors in "duplicated lane" form: vector `rp` = [v(2rp), v(2rp), v(2rp+1),
/// v(2rp+1)] sign-extended to int32 (the lane form of both `sdot` and `smmla` accumulators for the row pair `rp`).
#[inline(always)]
unsafe fn dup4(p: *const i8) -> [int32x4_t; 4] {
    let v = vld1_s8(p);
    let w1 = vmovl_s8(vzip1_s8(v, v));
    let w2 = vmovl_s8(vzip2_s8(v, v));
    [vmovl_s16(vget_low_s16(w1)), vmovl_high_s16(w1), vmovl_s16(vget_low_s16(w2)), vmovl_high_s16(w2)]
}

/// The 8 row values at `p` as two vectors in row order: [v0..v3], [v4..v7] (int32).
#[inline(always)]
unsafe fn rows4(p: *const i8) -> [int32x4_t; 2] {
    let w = vmovl_s8(vld1_s8(p));
    [vmovl_s16(vget_low_s16(w)), vmovl_high_s16(w)]
}

/// Row totals (row order, 4 rows of quad `q`) of activation `k` out of the accumulators of the 4 row pairs.
/// `sdot` accumulators hold [row r: first 4 products, row r: last 4, row r+1: first 4, row r+1: last 4]: add the pairs (`addp`).
/// `smmla` accumulators of an activation pair (a, b) hold [r.a, r.b, r+1.a, r+1.b]: pick the even or the odd lanes (`uzp`).
#[inline(always)]
unsafe fn quad_totals<const MM: bool, const N: usize>(isum: &[[int32x4_t; 4]; N], k: usize, q: usize) -> int32x4_t {
    if MM {
        let (lo, hi) = (isum[k / 2][2 * q], isum[k / 2][2 * q + 1]);
        if (k % 2 == 0) != plant(4) {
            vuzp1q_s32(lo, hi)
        } else {
            vuzp2q_s32(lo, hi)
        }
    } else {
        vpaddq_s32(isum[k][2 * q], isum[k][2 * q + 1])
    }
}

/// The low-nibble and high-nibble weight vectors (4 chunks each) of row pair `rp`, sub-block pair `jp`, of a Q4_K (`H` = false) or Q5_K block at `b`.
#[inline(always)]
unsafe fn q4k_weights<const H: bool>(b: *const u8, o_q: usize, jp: usize, rp: usize, m4: uint8x16_t, ten: uint8x16_t) -> ([int8x16_t; 4], [int8x16_t; 4]) {
    let (mut lo, mut hi) = ([vdupq_n_s8(0); 4], [vdupq_n_s8(0); 4]);
    for c in 0..4 {
        let qv = vld1q_u8(b.add(o_q + (jp * 4 + c) * 64 + rp * 16));
        let (mut l, mut h) = (vandq_u8(qv, m4), vshrq_n_u8::<4>(qv));
        if H {
            // 5th bit: bit 2jp of the `qh` bytes for the low nibbles (sub-block 2jp), bit 2jp+1 for the high ones
            let qhv = vld1q_u8(b.add(Q5_QH + (if plant(10) { c ^ 1 } else { c }) * 64 + rp * 16));
            l = vorrq_u8(l, vandq_u8(vtstq_u8(qhv, vdupq_n_u8(1u8 << (2 * jp))), ten));
            h = vorrq_u8(h, vandq_u8(vtstq_u8(qhv, vdupq_n_u8(1u8 << (if plant(9) { 2 * jp } else { 2 * jp + 1 }))), ten));
        }
        lo[c] = vreinterpretq_s8_u8(l);
        hi[c] = vreinterpretq_s8_u8(h);
    }
    (lo, hi)
}

/// Q4_K (`H` = false) or Q5_K (`H` = true: the same plus the 5th bit): group of 8 rows (`nb` blocks of `BB4` / `BB5` bytes at `w`)
/// times `N` activations. `MM` selects `smmla` (N even) over `sdot`.
/// Per (row, activation) the float operations are those of `neon::dot_q4k_g` / `dot_q5k_g`: `acc += a.d * (d * sumi - dmin * summ)`, blocks in order.
#[inline(always)]
unsafe fn gemm_q4k_g<const MM: bool, const H: bool, const F: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    assert!(!MM || N % 2 == 0);
    for x in a.iter() {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb && x.bsums.len() >= nb * 16, "activation too short");
    }
    let (m4, ten) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x10));
    let (bbk, o_sc, o_mn, o_q) = if H { (BB5, Q5_SC, Q5_MN, Q5_Q) } else { (BB4, Q4_SC, Q4_MN, Q4_Q) };
    let mut facc = [[vdupq_n_f32(0.0); 2]; N];
    let pfd = if F & 2 != 0 { armperf::prefetch_blocks() } else { 0 }; // BURITI_ARM_PREFETCH (a37): blocks of look-ahead, 0 = none
    for i in 0..nb {
        let b = w.add(i * bbk);
        if pfd != 0 {
            armperf::prefetch_block(w.wrapping_add((i + pfd) * bbk), bbk);
        }
        let (dv, dminv) = if H {
            ([cvt4(b.add(Q5_D)), cvt4(b.add(Q5_D + 8))], [cvt4(b.add(Q5_DMIN)), cvt4(b.add(Q5_DMIN + 8))])
        } else {
            (
                [vld1q_f32(b.add(Q4_D) as *const f32), vld1q_f32(b.add(Q4_D + 16) as *const f32)],
                [vld1q_f32(b.add(Q4_DMIN) as *const f32), vld1q_f32(b.add(Q4_DMIN + 16) as *const f32)],
            )
        };
        let mut isum = [[vdupq_n_s32(0); 4]; N]; // [activation (or pair)][row pair], duplicated-lane form
        for jp in 0..4 {
            let scl = dup4(b.add(o_sc + 2 * jp * 8) as *const i8);
            let sch = if plant(2) { scl } else { dup4(b.add(o_sc + (2 * jp + 1) * 8) as *const i8) };
            // Two row pairs per pass. The weights of both are decoded first; the `sdot` path then loads each activation vector ONCE and
            // feeds both row pairs (ROADMAP item 56: fewer loads per `sdot`). Integer sums are exact: the order cannot change a bit.
            for rb in 0..2 {
                let mut lo = [[vdupq_n_s8(0); 4]; 2];
                let mut hi = [[vdupq_n_s8(0); 4]; 2];
                for h in 0..2 {
                    let (l, hh) = q4k_weights::<H>(b, o_q, jp, 2 * rb + h, m4, ten);
                    lo[h] = l;
                    hi[h] = hh;
                }
                if MM {
                    for h in 0..2 {
                        let rp = 2 * rb + h;
                        for pk in 0..N / 2 {
                            let (xa, xb) = (a[2 * pk].q.as_ptr().add(i * 256), a[2 * pk + 1].q.as_ptr().add(i * 256));
                            let (mut al, mut ah) = (vdupq_n_s32(0), vdupq_n_s32(0));
                            for c in 0..4 {
                                let (ol, oh) = (2 * jp * 32 + 8 * c, (2 * jp + 1) * 32 + 8 * c);
                                al = mmla(al, lo[h][c], pair8(xa.add(ol), xb.add(ol)));
                                ah = mmla(ah, hi[h][c], pair8(xa.add(oh), xb.add(oh)));
                            }
                            isum[pk][rp] = vmlaq_s32(vmlaq_s32(isum[pk][rp], al, scl[rp]), ah, sch[rp]);
                        }
                    }
                } else {
                    // F & 1 (a37, off by default): the experimental variants of the `sdot` loop. `ilp` (BURITI_ARM_DECODE_ILP, one activation) splits
                    // the chain of 4 dependent `sdot` per accumulator over two accumulators (even and odd chunks); `tile` (BURITI_M1_TILE, two or
                    // more activations) works on two activations over the weights already decoded (8 independent chains instead of 4). Integer sums
                    // are exact and wrap-free, so every bit of the result is the same. F = 0 is the original loop.
                    let (ilp, tile) = (F & 1 != 0 && N == 1, F & 1 != 0 && N >= 2);
                    let mut k = 0;
                    while k < N {
                        if tile && k + 2 <= N {
                            let (x0, x1) = (a[k].q.as_ptr().add(i * 256), a[k + 1].q.as_ptr().add(i * 256));
                            let (mut al, mut ah) = ([[vdupq_n_s32(0); 2]; 2], [[vdupq_n_s32(0); 2]; 2]); // [activation][row pair of the pass]
                            for c in 0..4 {
                                let (xl0, xh0) = (dup8(x0.add(2 * jp * 32 + 8 * c)), dup8(x0.add((2 * jp + 1) * 32 + 8 * c)));
                                let (xl1, xh1) = (dup8(x1.add(2 * jp * 32 + 8 * c)), dup8(x1.add((2 * jp + 1) * 32 + 8 * c)));
                                for h in 0..2 {
                                    al[0][h] = vdotq_s32(al[0][h], lo[h][c], xl0);
                                    ah[0][h] = vdotq_s32(ah[0][h], hi[h][c], xh0);
                                    al[1][h] = vdotq_s32(al[1][h], lo[h][c], xl1);
                                    // plant 20: the second activation of the tile reuses the activation of the low half
                                    ah[1][h] = vdotq_s32(ah[1][h], hi[h][c], if plant(20) { xl1 } else { xh1 });
                                }
                            }
                            for u in 0..2 {
                                for h in 0..2 {
                                    let rp = 2 * rb + h;
                                    isum[k + u][rp] = vmlaq_s32(vmlaq_s32(isum[k + u][rp], al[u][h], scl[rp]), ah[u][h], sch[rp]);
                                }
                            }
                            k += 2;
                            continue;
                        }
                        let xk = a[k].q.as_ptr().add(i * 256);
                        let (mut al, mut ah) = ([vdupq_n_s32(0); 2], [vdupq_n_s32(0); 2]);
                        let (mut al2, mut ah2) = ([vdupq_n_s32(0); 2], [vdupq_n_s32(0); 2]); // the odd chunks when `ilp`
                        for c in 0..4 {
                            let xl = dup8(xk.add(2 * jp * 32 + 8 * c));
                            let xh = dup8(xk.add((2 * jp + 1) * 32 + 8 * c));
                            for h in 0..2 {
                                if ilp && c % 2 == 1 {
                                    // plant 21: the odd-chunk accumulator of the second row pair takes the activation of the low half twice
                                    al2[h] = vdotq_s32(al2[h], lo[h][c], xl);
                                    ah2[h] = vdotq_s32(ah2[h], hi[h][c], if plant(21) && h == 1 { xl } else { xh });
                                } else {
                                    // plant 13: the second row pair of the pass reuses the activation of the wrong half
                                    al[h] = vdotq_s32(al[h], lo[h][c], xl);
                                    ah[h] = vdotq_s32(ah[h], hi[h][c], if plant(13) && h == 1 { xl } else { xh });
                                }
                            }
                        }
                        for h in 0..2 {
                            let rp = 2 * rb + h;
                            isum[k][rp] = vmlaq_s32(vmlaq_s32(isum[k][rp], al[h], scl[rp]), ah[h], sch[rp]);
                            if ilp {
                                isum[k][rp] = vmlaq_s32(vmlaq_s32(isum[k][rp], al2[h], scl[rp]), ah2[h], sch[rp]);
                            }
                        }
                        k += 1;
                    }
                }
            }
        }
        // the minimum terms: summ[row] = sum over g of mn[g][row] * (bsums[2g] + bsums[2g+1]) (row order, integer)
        let mut summ = [[vdupq_n_s32(0); 2]; N];
        for g in 0..8 {
            let mq = rows4(b.add(o_mn + g * 8) as *const i8);
            for k in 0..N {
                let bs = a[k].bsums[i * 16 + 2 * g] as i32 + a[k].bsums[i * 16 + 2 * g + 1] as i32;
                if !plant(1) {
                    summ[k][0] = vmlaq_n_s32(summ[k][0], mq[0], bs);
                    summ[k][1] = vmlaq_n_s32(summ[k][1], mq[1], bs);
                }
            }
        }
        for k in 0..N {
            for q in 0..2 {
                let sumi = vcvtq_f32_s32(quad_totals::<MM, N>(&isum, k, q));
                let sm = vcvtq_f32_s32(summ[k][q]);
                let t = vsubq_f32(vmulq_f32(dv[q], sumi), vmulq_f32(dminv[q], sm));
                facc[k][q] = vaddq_f32(facc[k][q], vmulq_n_f32(t, a[k].d[i]));
            }
        }
    }
    for k in 0..N {
        vst1q_f32(out[k].as_mut_ptr(), facc[k][0]);
        vst1q_f32(out[k].as_mut_ptr().add(4), facc[k][1]);
    }
}

/// The four 6-bit weight vectors (as int8, value - 32) of the "parts" p = 0..3 for a pair of rows, from the three streams.
#[inline(always)]
unsafe fn decode6(s0: uint8x16_t, s1: uint8x16_t, s2: uint8x16_t) -> [int8x16_t; 4] {
    let (m4, m3, c32) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x03), vdupq_n_s8(32));
    let hi2 = |v: uint8x16_t| vshlq_n_u8::<4>(vandq_u8(v, m3));
    let fin = |v: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(v), c32);
    let h1 = if plant(5) { vshrq_n_u8::<4>(s2) } else { vshrq_n_u8::<2>(s2) };
    [
        fin(vorrq_u8(vandq_u8(s0, m4), hi2(s2))),
        fin(vorrq_u8(vandq_u8(s1, m4), hi2(h1))),
        fin(vorrq_u8(vshrq_n_u8::<4>(s0), hi2(vshrq_n_u8::<4>(s2)))),
        fin(vorrq_u8(vshrq_n_u8::<4>(s1), hi2(vshrq_n_u8::<6>(s2)))),
    ]
}

/// Q6_K: same contract as `gemm_q4k_g`; per (row, activation) the float step is that of `neon::dot_q6k_g`: `acc += d * a.d * sumi`.
#[inline(always)]
unsafe fn gemm_q6k_g<const MM: bool, const F: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    assert!(!MM || N % 2 == 0);
    for x in a.iter() {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb, "activation too short");
    }
    let mut facc = [[vdupq_n_f32(0.0); 2]; N];
    let pfd = if F & 2 != 0 { armperf::prefetch_blocks() } else { 0 }; // BURITI_ARM_PREFETCH (a37)
    for i in 0..nb {
        let b = w.add(i * BB6);
        if pfd != 0 {
            armperf::prefetch_block(w.wrapping_add((i + pfd) * BB6), BB6);
        }
        let dv = [vld1q_f32(b.add(Q6_D) as *const f32), vld1q_f32(b.add(Q6_D + 16) as *const f32)];
        let mut isum = [[vdupq_n_s32(0); 4]; N];
        for n in 0..2 {
            for e in 0..2 {
                // scale of the 16 elements (half n, part p, 16-position group e): s = 8n + 2p + e
                let ee = if plant(3) { 1 - e } else { e };
                let sc: [[int32x4_t; 4]; 4] = [
                    dup4(b.add(Q6_SC + (8 * n + ee) * 8) as *const i8),
                    dup4(b.add(Q6_SC + (8 * n + 2 + ee) * 8) as *const i8),
                    dup4(b.add(Q6_SC + (8 * n + 4 + ee) * 8) as *const i8),
                    dup4(b.add(Q6_SC + (8 * n + 6 + ee) * 8) as *const i8),
                ];
                // Two row pairs per pass (ROADMAP item 56): the `sdot` path loads each activation vector once for both row pairs.
                for rb in 0..2 {
                    let mut wt = [[[vdupq_n_s8(0); 4]; 2]; 2]; // [row pair of the pass][chunk][part]
                    for h in 0..2 {
                        for cc in 0..2 {
                            let u = 4 * n + 2 * e + cc;
                            let base = b.add(Q6_Q + u * 192 + (2 * rb + h) * 16);
                            wt[h][cc] = decode6(vld1q_u8(base), vld1q_u8(base.add(64)), vld1q_u8(base.add(128)));
                        }
                    }
                    // activation offset of part p, chunk c: 128n + 32p + 8c
                    let xo = |p: usize, cc: usize| 128 * n + 32 * p + 8 * (2 * e + cc);
                    if MM {
                        for h in 0..2 {
                            let rp = 2 * rb + h;
                            for pk in 0..N / 2 {
                                let (xa, xb) = (a[2 * pk].q.as_ptr().add(i * 256), a[2 * pk + 1].q.as_ptr().add(i * 256));
                                for p in 0..4 {
                                    let mut t = mmla(vdupq_n_s32(0), wt[h][0][p], pair8(xa.add(xo(p, 0)), xb.add(xo(p, 0))));
                                    t = mmla(t, wt[h][1][p], pair8(xa.add(xo(p, 1)), xb.add(xo(p, 1))));
                                    isum[pk][rp] = vmlaq_s32(isum[pk][rp], t, sc[p][rp]);
                                }
                            }
                        }
                    } else {
                        for k in 0..N {
                            let xk = a[k].q.as_ptr().add(i * 256);
                            for p in 0..4 {
                                let x0 = dup8(xk.add(xo(p, 0)));
                                let x1 = dup8(xk.add(xo(p, 1)));
                                for h in 0..2 {
                                    let rp = 2 * rb + h;
                                    let mut t = vdotq_s32(vdupq_n_s32(0), wt[h][0][p], x0);
                                    // plant 14: the second row pair of the pass uses the first chunk's activation twice
                                    t = vdotq_s32(t, wt[h][1][p], if plant(14) && h == 1 { x0 } else { x1 });
                                    isum[k][rp] = vmlaq_s32(isum[k][rp], t, sc[p][rp]);
                                }
                            }
                        }
                    }
                }
            }
        }
        for k in 0..N {
            for q in 0..2 {
                let sumi = vcvtq_f32_s32(quad_totals::<MM, N>(&isum, k, q));
                facc[k][q] = vaddq_f32(facc[k][q], vmulq_f32(vmulq_n_f32(dv[q], a[k].d[i]), sumi));
            }
        }
    }
    for k in 0..N {
        vst1q_f32(out[k].as_mut_ptr(), facc[k][0]);
        vst1q_f32(out[k].as_mut_ptr().add(4), facc[k][1]);
    }
}

/// 4 f16 scales (8 bytes at `p`) to f32: `fcvtl` on ARM64 (exact, like the project's f16 conversion for finite values; the self-test
/// compares), the project's conversion off ARM64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn cvt4(p: *const u8) -> float32x4_t {
    let h = vreinterpret_u16_u8(vld1_u8(p));
    let r: float32x4_t;
    std::arch::asm!("fcvtl {r:v}.4s, {h:v}.4h", r = out(vreg) r, h = in(vreg) h, options(pure, nomem, nostack));
    r
}
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn cvt4(p: *const u8) -> float32x4_t {
    let s = std::slice::from_raw_parts(p, 8);
    [f16_at(s, 0), f16_at(s, 2), f16_at(s, 4), f16_at(s, 6)]
}

/// Q5_0 5th bits (ROADMAP P19): table indices for the `tbl` that takes, out of a 16-byte load holding two chunks x 8 rows, the byte of
/// row 2rp into lanes 0..8 and the byte of row 2rp + 1 into lanes 8..16. Entry `cc * 4 + rp` (cc = chunk within the load).
const QH_SPREAD: [[u8; 16]; 8] = {
    let mut t = [[0u8; 16]; 8];
    let mut e = 0;
    while e < 8 {
        let mut l = 0;
        while l < 16 {
            t[e][l] = ((e / 4) * 8 + 2 * (e % 4) + l / 8) as u8;
            l += 1;
        }
        e += 1;
    }
    t
};
/// Lane i tests bit i % 8.
const LANE_BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// The four 8-element chunks of 32 weights (int8, offset removed) of rows 2rp and 2rp + 1 of a 32-column block at `b` (`qh01`, `qh23`: the
/// 5th-bit bytes of Q5_0, ignored by the other kinds; `off`: the Q4_0 offset).
#[inline(always)]
unsafe fn b32_weights<const K: usize>(b: *const u8, rp: usize, qh01: uint8x16_t, qh23: uint8x16_t, m4: uint8x16_t, off: int8x16_t) -> [int8x16_t; 4] {
    let mut wt = [vdupq_n_s8(0); 4];
    if K == 0 {
        for c in 0..4 {
            wt[if plant(6) { c ^ 1 } else { c }] = vld1q_s8(b.add(B32_Q + c * 64 + rp * 16) as *const i8);
        }
    } else {
        for cc in 0..2 {
            let qv = vld1q_u8(b.add(B32_Q + cc * 64 + rp * 16));
            let (lo, hi) = (vandq_u8(qv, m4), vshrq_n_u8::<4>(qv));
            if K == 2 {
                // weight = nibble | bit << 4, minus 16: 0xF0 | nibble (as int8) when the bit is clear, the nibble when set
                let idx = vld1q_u8(QH_SPREAD[(if plant(11) { 1 - cc } else { cc }) * 4 + rp].as_ptr());
                let (bit, clear) = (vld1q_u8(LANE_BIT.as_ptr()), vdupq_n_u8(if plant(8) { 0xF8 } else { 0xF0 }));
                wt[cc] = vreinterpretq_s8_u8(vorrq_u8(lo, vbicq_u8(clear, vtstq_u8(vqtbl1q_u8(qh01, idx), bit))));
                wt[cc + 2] = vreinterpretq_s8_u8(vorrq_u8(hi, vbicq_u8(clear, vtstq_u8(vqtbl1q_u8(qh23, idx), bit))));
            } else if K == 3 && !a59(4) {
                // Q4_1: 0..15 as they are (they fit an int8), the minimum is a term of its own. Planted 4: the offset of Q4_0
                wt[cc] = vreinterpretq_s8_u8(lo);
                wt[cc + 2] = vreinterpretq_s8_u8(hi);
            } else {
                wt[cc] = vsubq_s8(vreinterpretq_s8_u8(lo), off);
                wt[cc + 2] = vsubq_s8(vreinterpretq_s8_u8(hi), off);
            }
        }
    }
    wt
}

/// Q8_0 (`K` = 0), Q4_0 (1), Q5_0 (2) or Q4_1 (3): group of 8 rows (`nb` blocks of 32 columns at `w`) times `N` activations.
/// Per (row, activation) and block the integer sum is exact and the float step is ONE fused multiply-add `acc = fma(dw * dx, sum, acc)`,
/// blocks in order, the same for every N and both products: x1 == x4 == x8, sdot == smmla. It is also the step of the x86 repacked kernel
/// (`repack.rs`, `gemm32`), so the result equals the x86 one. It is NOT the summation order of the older NEON kernels of `neon.rs` (two
/// float accumulators per lane and a horizontal add at the end): results differ from them by float rounding only (the tests bound it).
/// Q4_1 adds a second accumulator for the minimum, `m = fma(mw, dx * sum(x), m)`, added at the end; its plain kernel in `neon.rs` does the
/// same two steps, so for Q4_1 the plain and the repacked results are the same bits.
#[inline(always)]
unsafe fn gemm_b32_g<const K: usize, const MM: bool, const F: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    assert!(!MM || N % 2 == 0);
    let bb = [272usize, 144, 176, 160][K];
    for x in a.iter() {
        assert!(x.q.len() >= nb * 32 && x.d.len() >= nb && (K != 3 || x.bsums.len() >= nb * 2), "activation too short");
    }
    let mut macc = [[vdupq_n_f32(0.0); 2]; N]; // Q4_1 only: the minimum terms
    let (m4, off) = (vdupq_n_u8(0x0F), vdupq_n_s8(if plant(7) { 7 } else { 8 })); // `off`: Q4_0 only
    let mut facc = [[vdupq_n_f32(0.0); 2]; N];
    let pfd = if F & 2 != 0 { armperf::prefetch_blocks() } else { 0 }; // BURITI_ARM_PREFETCH (a37)
    for i in 0..nb {
        let b = w.add(i * bb);
        if pfd != 0 {
            armperf::prefetch_block(w.wrapping_add((i + pfd) * bb), bb);
        }
        let dw = [cvt4(b.add(B32_D)), cvt4(b.add(B32_D + 8))];
        let mut isum = [[vdupq_n_s32(0); 4]; N];
        // Q5_0: the 5th bits of the 8 rows, chunks 0 and 1 (low nibbles) and 2 and 3 (high nibbles), loaded once for the 4 row pairs
        let (qh01, qh23) = if K == 2 {
            (vld1q_u8(b.add(B32_QH)), vld1q_u8(b.add(B32_QH + if plant(12) { 0 } else { 16 })))
        } else {
            (vdupq_n_u8(0), vdupq_n_u8(0))
        };
        if MM {
            for rp in 0..4 {
                let wt = b32_weights::<K>(b, rp, qh01, qh23, m4, off);
                for pk in 0..N / 2 {
                    let (xa, xb) = (a[2 * pk].q.as_ptr().add(i * 32), a[2 * pk + 1].q.as_ptr().add(i * 32));
                    let mut t = vdupq_n_s32(0);
                    for c in 0..4 {
                        t = mmla(t, wt[c], pair8(xa.add(8 * c), xb.add(8 * c)));
                    }
                    isum[pk][rp] = t;
                }
            }
        } else {
            // sdot: the weights of all 4 row pairs (16 vectors) stay in registers and each activation vector is loaded ONCE for the 4
            // row pairs (ROADMAP item 56). Integer sums are exact: no bit changes.
            let wt4 = [b32_weights::<K>(b, 0, qh01, qh23, m4, off), b32_weights::<K>(b, 1, qh01, qh23, m4, off), b32_weights::<K>(b, 2, qh01, qh23, m4, off), b32_weights::<K>(b, 3, qh01, qh23, m4, off)];
            // F & 1 (a37, off by default): `ilp` = one activation, the chain of 4 dependent `sdot` per row pair split over two accumulators
            // (even and odd chunks); `tile` = two activations over the same decoded weights (8 independent chains instead of 4). Integer sums
            // are exact and wrap-free: the same bits. F = 0 is the original loop.
            let (ilp, tile) = (F & 1 != 0 && N == 1, F & 1 != 0 && N >= 2);
            let ones = vdupq_n_s32(1);
            let mut k = 0;
            while k < N {
                if tile && k + 2 <= N {
                    let (x0, x1) = (a[k].q.as_ptr().add(i * 32), a[k + 1].q.as_ptr().add(i * 32));
                    let (mut t0, mut t1) = ([vdupq_n_s32(0); 4], [vdupq_n_s32(0); 4]);
                    for c in 0..4 {
                        let (xa, xb) = (dup8(x0.add(8 * c)), dup8(x1.add(8 * c)));
                        for rp in 0..4 {
                            t0[rp] = vdotq_s32(t0[rp], wt4[rp][c], xa);
                            // plant 20: the last row pair of the second activation takes the first activation
                            t1[rp] = vdotq_s32(t1[rp], wt4[rp][c], if plant(20) && rp == 3 { xa } else { xb });
                        }
                    }
                    for rp in 0..4 {
                        isum[k][rp] = t0[rp];
                        isum[k + 1][rp] = t1[rp];
                    }
                    k += 2;
                    continue;
                }
                let xk = a[k].q.as_ptr().add(i * 32);
                let mut t = [vdupq_n_s32(0); 4];
                let mut t2 = [vdupq_n_s32(0); 4]; // the odd chunks when `ilp`
                for c in 0..4 {
                    let x = dup8(xk.add(8 * c));
                    for rp in 0..4 {
                        if ilp && c % 2 == 1 {
                            // plant 21: the last row pair takes the activation chunk of its neighbour in the odd accumulator
                            t2[rp] = vdotq_s32(t2[rp], wt4[rp][c], if plant(21) && rp == 3 { dup8(xk.add(8 * (c ^ 1))) } else { x });
                        } else {
                            // plant 15: the last row pair takes the activation chunk of its neighbour
                            t[rp] = vdotq_s32(t[rp], wt4[rp][c], if plant(15) && rp == 3 { dup8(xk.add(8 * (c ^ 1))) } else { x });
                        }
                    }
                }
                for rp in 0..4 {
                    isum[k][rp] = if ilp { vmlaq_s32(t[rp], t2[rp], ones) } else { t[rp] };
                }
                k += 1;
            }
        }
        for k in 0..N {
            for q in 0..2 {
                let s = vcvtq_f32_s32(quad_totals::<MM, N>(&isum, k, q));
                facc[k][q] = vfmaq_f32(facc[k][q], vmulq_n_f32(dw[q], a[k].d[i]), s);
            }
            if K == 3 {
                // planted 1: the scale instead of the minimum; 2: only the first 16 activations; 3: rows 4..8 take the minimums of rows 0..4
                let at = if a59(1) { B32_D } else { B32_M };
                let mw = [cvt4(b.add(at)), cvt4(b.add(if a59(3) { at } else { at + 8 }))];
                let sx = a[k].bsums[2 * i] as i32 + if a59(2) { 0 } else { a[k].bsums[2 * i + 1] as i32 };
                let t = a[k].d[i] * sx as f32;
                for q in 0..2 {
                    macc[k][q] = vfmaq_n_f32(macc[k][q], mw[q], t);
                }
            }
        }
    }
    for k in 0..N {
        if K == 3 {
            facc[k] = [vaddq_f32(facc[k][0], macc[k][0]), vaddq_f32(facc[k][1], macc[k][1])];
        }
        vst1q_f32(out[k].as_mut_ptr(), facc[k][0]);
        vst1q_f32(out[k].as_mut_ptr().add(4), facc[k][1]);
    }
}

// Entry points: `_dp` needs the `dotprod` feature, `_mm` needs `i8mm` (and dotprod). Calling one is sound only after the CPU check.
// `F` (a37): bit 0 = the ILP / tile variant of the `sdot` loop, bit 1 = the prefetch hints; both off (F = 0) is the original code.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn q4k_dp<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_q4k_g::<false, false, F, N>(w, nb, a, out)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn q5k_dp<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_q4k_g::<false, true, F, N>(w, nb, a, out)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod,i8mm"))]
unsafe fn q5k_mm<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_q4k_g::<true, true, F, N>(w, nb, a, out)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod,i8mm"))]
unsafe fn q4k_mm<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_q4k_g::<true, false, F, N>(w, nb, a, out)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn q6k_dp<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_q6k_g::<false, F, N>(w, nb, a, out)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod,i8mm"))]
unsafe fn q6k_mm<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_q6k_g::<true, F, N>(w, nb, a, out)
}

macro_rules! b32_entries {
    ($dp:ident, $mm:ident, $k:expr) => {
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
        unsafe fn $dp<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
            gemm_b32_g::<$k, false, F, N>(w, nb, a, out)
        }
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod,i8mm"))]
        unsafe fn $mm<const N: usize, const F: u8>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
            gemm_b32_g::<$k, true, F, N>(w, nb, a, out)
        }
    };
}
b32_entries!(q8_0_dp, q8_0_mm, 0);
b32_entries!(q4_0_dp, q4_0_mm, 1);
b32_entries!(q5_0_dp, q5_0_mm, 2);
b32_entries!(q4_1_dp, q4_1_mm, 3);

/// Group of 8 rows (`w` = its `nb` repacked blocks) times `N` activations; `out[k][r]` = row r times activation k. Each activation
/// gets the same bits whatever `N` and the flavor are. With `Mmla` and an odd (or single) `N` the `sdot` kernel runs instead.
/// The caller (a `Repacked`) guarantees that the CPU has the feature of `fl` (off ARM64 the instructions are emulated).
pub fn gemm<const N: usize>(kind: ArmKind, fl: ArmFlavor, w: &[u8], nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    assert!(w.len() >= nb * kind.bb(), "repacked group too short");
    let mm = fl == ArmFlavor::Mmla && N >= 2 && N % 2 == 0;
    // a37: the experimental variants, each behind its own switch (all off by default: `f` = 0 is the original code). The ILP variant is for ONE
    // activation (decode), the tile for two or more, and only in the `sdot` path (`smmla` already works on activation pairs). Q6_K takes the prefetch only.
    let sw = armperf::switches();
    let x = !mm && ((N == 1 && sw.decode_ilp) || (N >= 2 && sw.m1_tile));
    let f = (x as u8) | (((sw.prefetch != 0) as u8) << 1);
    macro_rules! go {
        ($e:ident) => {
            match f {
                0 => $e::<N, 0>(w.as_ptr(), nb, a, out),
                1 => $e::<N, 1>(w.as_ptr(), nb, a, out),
                2 => $e::<N, 2>(w.as_ptr(), nb, a, out),
                _ => $e::<N, 3>(w.as_ptr(), nb, a, out),
            }
        };
    }
    // SAFETY: see the doc comment; the pointer covers `nb` blocks (checked above) and the activations are checked in the kernels.
    unsafe {
        match (kind, mm) {
            (ArmKind::Q4K, false) => go!(q4k_dp),
            (ArmKind::Q4K, true) => go!(q4k_mm),
            (ArmKind::Q5K, false) => go!(q5k_dp),
            (ArmKind::Q5K, true) => go!(q5k_mm),
            (ArmKind::Q6K, false) => go!(q6k_dp),
            (ArmKind::Q6K, true) => go!(q6k_mm),
            (ArmKind::Q8_0, false) => go!(q8_0_dp),
            (ArmKind::Q8_0, true) => go!(q8_0_mm),
            (ArmKind::Q4_0, false) => go!(q4_0_dp),
            (ArmKind::Q4_0, true) => go!(q4_0_mm),
            (ArmKind::Q5_0, false) => go!(q5_0_dp),
            (ArmKind::Q5_0, true) => go!(q5_0_mm),
            (ArmKind::Q4_1, false) => go!(q4_1_dp),
            (ArmKind::Q4_1, true) => go!(q4_1_mm),
        }
    }
}

// =====================================================================================================================
// Selection at run time: CPU features, BURITI_NEON_MODE, self-test, fall-back
// =====================================================================================================================

/// Does `BURITI_NEON_MODE` allow `smmla`? `dotprod` caps the kernels at `sdot` (to compare the two in CI on a CPU that has
/// i8mm); `legacy` is handled by `neon::active_mode` (no repack at all); `i8mm`, anything else or unset: use it if present.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn i8mm_allowed(v: Option<&str>) -> bool {
    !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("dotprod") | Some("legacy"))
}

/// Pure decision. `neon_dotprod`: the NEON kernels of `neon.rs` run in dotprod mode (CPU feature, its own self-tests, no
/// `legacy` switch, no `BURITI_FORCE_GENERIC`). `dot_ok` / `mm_ok`: the repacked kernels of that flavor passed the self-test;
/// `i8mm_wanted`: the CPU has i8mm and the switch does not cap it. Returns `None` (no repack, the non-repacked NEON kernels run)
/// unless `sdot` works; never returns `Mmla` unless its own self-test passed.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn choose_flavor(neon_dotprod: bool, dot_ok: bool, i8mm_wanted: bool, mm_ok: bool) -> Option<ArmFlavor> {
    if !neon_dotprod || !dot_ok {
        None
    } else if i8mm_wanted && mm_ok {
        Some(ArmFlavor::Mmla)
    } else {
        Some(ArmFlavor::Sdot)
    }
}

/// Test hook (tests only, id read once from `BURITI_PLANT_A45_ARMSEL`): a planted defect in `repack_choice`. Compiles to `false`.
#[allow(unused_variables)]
fn a45_plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A45_ARMSEL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// Pure choice (ROADMAP 117): should the repacked sdot kernel run for `n_act` activations (1 = decode, more = prefill) of `kind`?
/// Measured twice in CI on the same virtual Apple M1 (dotprod, no i8mm; micro-benchmark, not a model speed), repacked against the plain sdot
/// kernel: 1 activation Q4_K 0.84x, Q6_K 0.80x, Q5_0 0.61x, Q8_0 0.49x; 4 and 8 activations Q4_K and Q6_K level (0.96 to 1.01x), Q5_0 1.09 to
/// 1.15x, Q8_0 0.77x. So on a core WITHOUT i8mm: decode never repacks these four formats, prefill repacks only where it did not lose
/// (Q4_K, Q6_K level, Q5_0 gain), never Q8_0. Everything else (cores with i8mm, i.e. smmla or the capped `BURITI_NEON_MODE=dotprod` on one;
/// formats not measured: Q5_K, Q4_0) keeps the old choice: repacked. `restore_old` = `BURITI_ARM_REPACK_ALL=1` (diagnostic, environment only).
/// The output is bit identical on every branch (repacked == plain NEON == scalar, tests below and in `repack.rs`).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn repack_choice(kind: ArmKind, n_act: usize, i8mm: bool, restore_old: bool) -> bool {
    if (restore_old && !a45_plant(4)) || (i8mm && !a45_plant(3)) {
        return true;
    }
    let batch = n_act > 1;
    match kind {
        ArmKind::Q4K => batch || a45_plant(5),
        ArmKind::Q6K => batch || a45_plant(6),
        ArmKind::Q5_0 => batch && !a45_plant(2),
        ArmKind::Q8_0 => a45_plant(1),
        // Q4_1 (round a59): not measured on such a core. On the virtual M1 the plain kernel (it decodes the weights once per batch) already
        // reads a prompt as fast as the 8-bit model (D516) and the other formats lose there, so it stays plain; BURITI_ARM_REPACK_ALL=1 tries it.
        ArmKind::Q4_1 => false,
        _ => true,
    }
}

/// Is the tensor of `kind` repacked at load time on this CPU? A tensor has ONE layout (keeping both would double its memory), so it is
/// repacked only when decode (1 activation) AND prefill (8) both choose the repacked kernel: on a core without i8mm that is none of
/// Q4_K, Q6_K, Q5_0, Q8_0 (decode loses 0.61 to 0.84x, which is what a user waits for; Q5_0's prefill gain of 1.09 to 1.15x is given up on purpose).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn tensor_repack(kind: ArmKind, i8mm: bool, restore_old: bool) -> bool {
    repack_choice(kind, 1, i8mm, restore_old) && repack_choice(kind, 8, i8mm, restore_old)
}

/// Are the four formats repacked on a core without i8mm? ON by default again since 0.9.10 (owner, 2026-12-30): the choice of 2026-12-24
/// (plain kernels there) came from a micro-benchmark of one kernel, and whole-model runs said the opposite. Three paired CI jobs on the
/// virtual Apple M1, 5 rounds each: Qwen 2.5 0.5B Q4_K_M prompt +60% and +34%, answer +55% and +38%; Llama 3.2 1B Q4_K_M prompt +86%,
/// answer +32% (15 of 15 rounds up at the prompt); a real M1 Pro read the prompt 1.68 times faster with the answer at 0.88 inside its
/// 19% noise. `BURITI_ARM_REPACK_ALL=0` goes back to the plain kernels (environment only, never the web); any other value, or none, repacks.
pub fn arm_repack_wanted(value: Option<&str>) -> bool {
    if a45_plant(7) {
        return value.map(str::trim) == Some("1");
    }
    value.map(str::trim) != Some("0")
}

/// Production wrapper of `tensor_repack` (ARM64 only; `true` elsewhere is never asked): detects i8mm, reads `BURITI_ARM_REPACK_ALL`
/// (environment only, never the web) and says once in the log which choice is active.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn tensor_repack_here(kind: ArmKind) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static CTX: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
        let (i8mm, restore) = *CTX.get_or_init(|| {
            let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
            let restore = arm_repack_wanted(std::env::var("BURITI_ARM_REPACK_ALL").ok().as_deref());
            if !i8mm {
                eprintln!(
                    "[native] ARM64 core without i8mm: {}",
                    if restore { "Q4_K, Q6_K, Q5_0, Q8_0 and Q4_1 are repacked (the default since 0.9.10; BURITI_ARM_REPACK_ALL=0 keeps the plain sdot kernels)" } else { "Q4_K, Q6_K, Q5_0, Q8_0 and Q4_1 are NOT repacked (BURITI_ARM_REPACK_ALL=0)" }
                );
            }
            (i8mm, restore)
        });
        tensor_repack(kind, i8mm, restore)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = kind;
        true
    }
}

/// The flavor the repacked ARM64 kernels run in this process, or `None` when they must not be used. Decided once (self-tests run
/// here, once). Always `None` off ARM64.
pub fn flavor() -> Option<ArmFlavor> {
    #[cfg(target_arch = "aarch64")]
    {
        static F: std::sync::OnceLock<Option<ArmFlavor>> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            let neon_dotprod = !crate::native::force_generic() && super::neon_ok() && super::neon::active_mode() == super::neon::Mode::Dotprod;
            let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
            let wanted = has_i8mm && i8mm_allowed(std::env::var("BURITI_NEON_MODE").ok().as_deref());
            let dot_ok = neon_dotprod && self_test(ArmFlavor::Sdot);
            let mm_ok = dot_ok && wanted && self_test(ArmFlavor::Mmla);
            let f = choose_flavor(neon_dotprod, dot_ok, wanted, mm_ok);
            let why = match f {
                Some(ArmFlavor::Mmla) => "i8mm detected, self-tests passed: smmla for 2 or more activations, sdot for one".to_string(),
                Some(ArmFlavor::Sdot) if wanted && !mm_ok => "warning: the smmla kernels failed the self-test, using sdot".to_string(),
                Some(ArmFlavor::Sdot) if has_i8mm => "i8mm not used (BURITI_NEON_MODE=dotprod)".to_string(),
                Some(ArmFlavor::Sdot) => "no i8mm on this CPU, using sdot".to_string(),
                None if !neon_dotprod => "not used: the NEON kernels are not in dotprod mode (no dotprod, BURITI_NEON_MODE=legacy, BURITI_FORCE_GENERIC or a failed self-test)".to_string(),
                None => "warning: the repacked kernels failed the self-test, using the non-repacked NEON kernels".to_string(),
            };
            eprintln!("[native] ARM64 repacked Q4_K/Q6_K kernels: {} ({why})", match f { Some(ArmFlavor::Mmla) => "smmla", Some(ArmFlavor::Sdot) => "sdot", None => "off" });
            f
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// 8 random rows of `nb` blocks (finite f16 scales). `extreme`: two thirds of the other bytes at 0xFF (all weight bits set).
pub fn random_rows(kind: ArmKind, rng: &mut Rng, nb: usize, extreme: bool) -> Vec<u8> {
    let sb = kind.src_block();
    let mut v: Vec<u8> = (0..8 * nb * sb).map(|_| (rng.next() & 0xFF) as u8).collect();
    let d_at: &[usize] = match kind {
        ArmKind::Q4K | ArmKind::Q5K => &[0, 2],
        ArmKind::Q6K => &[208],
        _ => &[0],
    };
    let mut mins = Vec::new(); // Q4_1: a different finite minimum in every block (+-0.25 .. 0.5), so a mixed up one is seen
    if kind == ArmKind::Q4_1 {
        mins = (0..8 * nb).map(|_| [(rng.next() & 0xFF) as u8, [0x34u8, 0xB4][(rng.next() & 1) as usize]]).collect();
    }
    for b in 0..8 * nb {
        if extreme {
            for j in 0..sb {
                let skip = d_at.iter().any(|&o| j == o || j == o + 1);
                if !skip && rng.next() % 3 != 0 {
                    v[b * sb + j] = 0xFF;
                }
            }
        }
        for &o in d_at {
            v[b * sb + o] = 0x00;
            v[b * sb + o + 1] = 0x28; // f16 0x2800 = 0.03125
        }
        if let Some(m) = mins.get(b) {
            v[b * sb + 2..b * sb + 4].copy_from_slice(m);
        }
    }
    v
}

/// A random quantized activation of `nb` blocks of the kind (256 or 32 columns; consistent `bsums`); `extreme`: alternating -128 / 127.
pub fn random_act(kind: ArmKind, rng: &mut Rng, nb: usize, extreme: bool, salt: usize) -> Act {
    let q: Vec<i8> = (0..nb * kind.block_elems())
        .map(|j| if extreme { if (j + salt) % 2 == 0 { -128 } else { 127 } } else { ((rng.next() % 255) as i32 - 127) as i8 })
        .collect();
    let d: Vec<f32> = (0..nb).map(|_| 0.001 + (rng.next() % 1000) as f32 / 40000.0).collect();
    let bsums: Vec<i16> = q.chunks_exact(16).map(|c| c.iter().map(|&v| v as i16).sum()).collect();
    Act { q, d, bsums, bp: Vec::new() }
}

pub fn dtype_of(kind: ArmKind) -> super::Dtype {
    match kind {
        ArmKind::Q4K => super::Dtype::Q4K,
        ArmKind::Q5K => super::Dtype::Q5K,
        ArmKind::Q6K => super::Dtype::Q6K,
        ArmKind::Q8_0 => super::Dtype::Q8_0,
        ArmKind::Q4_0 => super::Dtype::Q4_0,
        ArmKind::Q5_0 => super::Dtype::Q5_0,
        ArmKind::Q4_1 => super::Dtype::Q4_1,
    }
}

/// Scalar reference of the 32-column kinds, straight from the ORIGINAL row bytes: exact integer sum per block, then
/// `acc = fma(dw * dx, sum, acc)` in block order (the float step the repacked kernels and the x86 repacked kernel share). Q4_1 has a second
/// accumulator, `m = fma(mw, dx * sum(x), m)`, added at the end.
pub fn ref_dot_b32(kind: ArmKind, row: &[u8], a: &Act) -> f32 {
    let sb = kind.src_block();
    let (mut acc, mut min) = (0f32, 0f32);
    for (i, blk) in row.chunks_exact(sb).enumerate() {
        let mut s = 0i32;
        for j in 0..32 {
            let wv: i32 = match kind {
                ArmKind::Q4_1 => (if j < 16 { blk[4 + j] & 0x0F } else { blk[4 + j - 16] >> 4 }) as i32,
                ArmKind::Q8_0 => blk[2 + j] as i8 as i32,
                ArmKind::Q4_0 => (if j < 16 { blk[2 + j] & 0x0F } else { blk[2 + j - 16] >> 4 }) as i32 - 8,
                _ => {
                    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                    let n = (if j < 16 { blk[6 + j] & 0x0F } else { blk[6 + j - 16] >> 4 }) as i32;
                    n | (((qh >> j) & 1) as i32) << 4
                }
            };
            let wv = if kind == ArmKind::Q5_0 { wv - 16 } else { wv };
            s += wv * a.q[i * 32 + j] as i32;
        }
        acc = (f16_at(blk, 0) * a.d[i]).mul_add(s as f32, acc);
        if kind == ArmKind::Q4_1 {
            let sx: i32 = a.q[i * 32..i * 32 + 32].iter().map(|&v| v as i32).sum();
            min = f16_at(blk, 2).mul_add(a.d[i] * sx as f32, min);
        }
    }
    if kind == ArmKind::Q4_1 {
        acc + min
    } else {
        acc
    }
}

/// The non-repacked dotprod NEON kernel of `neon.rs` on one row: the reference the repacked kernels must equal bit for bit.
/// Call only where the dotprod kernels run (or off ARM64, emulated, in tests).
pub fn neon_reference(kind: ArmKind, row: &[u8], a: &Act) -> f32 {
    if kind.block_elems() == 32 {
        return ref_dot_b32(kind, row, a); // these kinds change the float order on purpose: the reference is the scalar one above
    }
    // SAFETY: see the doc comment.
    unsafe { super::neon::dot_mode(super::neon::Mode::Dotprod, dtype_of(kind), row, a) }
}

/// Products of the 8 rows of `rows` (original layout) with every activation, through the repacked kernels, batching the
/// activations like `matmat_mm` does (8, then 4, then 1) unless `chunk` forces a size (1, 4 or 8). `tamper` is applied to every result.
fn repacked_products(kind: ArmKind, fl: ArmFlavor, rows: &[u8], nb: usize, acts: &[Act], chunk: usize, tamper: &impl Fn(f32) -> f32) -> Vec<[f32; 8]> {
    let sb = kind.src_block();
    let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * sb..(r + 1) * nb * sb]);
    let mut w = vec![0u8; nb * kind.bb()];
    repack_group(kind, rws, nb, &mut w);
    let mut res: Vec<[f32; 8]> = Vec::new();
    let mut i = 0;
    while i < acts.len() {
        let left = acts.len() - i;
        if chunk >= 8 && left >= 8 {
            let mut o = [[0f32; 8]; 8];
            gemm::<8>(kind, fl, &w, nb, &std::array::from_fn(|k| &acts[i + k]), &mut o);
            res.extend(o);
            i += 8;
        } else if chunk >= 4 && left >= 4 {
            let mut o = [[0f32; 8]; 4];
            gemm::<4>(kind, fl, &w, nb, &std::array::from_fn(|k| &acts[i + k]), &mut o);
            res.extend(o);
            i += 4;
        } else {
            let mut o = [[0f32; 8]; 1];
            gemm::<1>(kind, fl, &w, nb, &[&acts[i]], &mut o);
            res.extend(o);
            i += 1;
        }
    }
    for r in res.iter_mut() {
        for v in r.iter_mut() {
            *v = tamper(*v);
        }
    }
    res
}

/// Do the repacked kernels (flavor `fl`) give, bit for bit, what the non-repacked dotprod kernel of `neon.rs` gives for every
/// (row, activation), for the activation batch sizes in `chunks`? (Used by the self-test and by the tests.)
fn matches_neon(kind: ArmKind, fl: ArmFlavor, nb: usize, seed: u64, extreme: bool, nacts: usize, chunks: &[usize], tamper: &impl Fn(f32) -> f32) -> bool {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let rows = random_rows(kind, &mut rng, nb, extreme);
    let acts: Vec<Act> = (0..nacts).map(|k| random_act(kind, &mut rng, nb, extreme, k)).collect();
    let sb = kind.src_block();
    for &chunk in chunks {
        let got = repacked_products(kind, fl, &rows, nb, &acts, chunk, tamper);
        for (k, g) in got.iter().enumerate() {
            for r in 0..8 {
                let want = neon_reference(kind, &rows[r * nb * sb..(r + 1) * nb * sb], &acts[k]);
                if g[r].to_bits() != want.to_bits() || !want.is_finite() {
                    return false;
                }
            }
        }
    }
    true
}

/// TESTS ONLY: can this CPU run the flavor? The smmla kernels need i8mm: the Apple M1 virtual machines of the CI have dotprod but no i8mm
/// and died with SIGILL on the first smmla test (CI run of 2026-12-11). Off ARM64 the emulator runs both flavors. A test that needs smmla
/// skips that part when this says no (the production code never calls smmla without the same detection, see `choose_flavor`).
#[cfg(test)]
pub(crate) fn flavor_runs(fl: ArmFlavor) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        match fl {
            ArmFlavor::Sdot => std::arch::is_aarch64_feature_detected!("dotprod"),
            ArmFlavor::Mmla => std::arch::is_aarch64_feature_detected!("dotprod") && std::arch::is_aarch64_feature_detected!("i8mm"),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = fl;
        true
    }
}

/// Run once at the first use on ARM64: every repacked kernel of the flavor against the non-repacked dotprod kernels, strict
/// bit equality, for 1, 4 and 8 activations. A failure turns the repack off (the non-repacked NEON kernels keep running).
pub fn self_test(fl: ArmFlavor) -> bool {
    self_test_with(fl, &|v| v)
}

fn self_test_with(fl: ArmFlavor, tamper: &impl Fn(f32) -> f32) -> bool {
    self_test_kinds(fl, &[ArmKind::Q4K, ArmKind::Q6K], tamper)
}

fn self_test_kinds(fl: ArmFlavor, kinds: &[ArmKind], tamper: &impl Fn(f32) -> f32) -> bool {
    for &kind in kinds {
        for (nb, seed, extreme) in [(1usize, 1u64, false), (3, 2, false), (2, 3, true)] {
            if !matches_neon(kind, fl, nb, seed, extreme, 13, &[1, 4, 8], tamper) {
                return false;
            }
        }
    }
    true
}

const B32_KINDS: [ArmKind; 3] = [ArmKind::Q8_0, ArmKind::Q4_0, ArmKind::Q5_0];

/// Self-test of the 32-column kinds (Q8_0, Q4_0, Q5_0): strict equality with the scalar reference. Kept apart from `self_test` so that
/// a failure here (for instance the `fcvtl` scale conversion) switches off only these three kinds, not the Q4_K / Q6_K repack.
pub fn self_test_b32(fl: ArmFlavor) -> bool {
    self_test_kinds(fl, &B32_KINDS, &|v| v)
}

const Q5K_KINDS: [ArmKind; 1] = [ArmKind::Q5K];

/// Self-test of the Q5_K repack: strict equality with the non-repacked dotprod kernel (itself bit-identical to the scalar path). Kept apart
/// so that a failure here (for instance the `fcvtl` scale conversion) switches off only Q5_K, not the Q4_K / Q6_K repack.
pub fn self_test_q5k(fl: ArmFlavor) -> bool {
    self_test_kinds(fl, &Q5K_KINDS, &|v| v)
}

/// Self-test of the Q4_1 repack: strict equality with the scalar reference. Kept apart so that a failure switches off only Q4_1.
pub fn self_test_q41(fl: ArmFlavor) -> bool {
    self_test_kinds(fl, &[ArmKind::Q4_1], &|v| v)
}

/// Is the Q4_1 repack usable in this process? (`flavor()` is `Some` and its own self-test passed; decided once.)
pub fn q41_ok() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            let fl = flavor();
            let ok = fl.is_some_and(self_test_q41);
            match (fl, ok) {
                (Some(f), true) => eprintln!("[native] ARM64 repacked Q4_1 kernels: {} (self-test passed)", if f == ArmFlavor::Mmla { "smmla" } else { "sdot" }),
                (Some(_), false) => eprintln!("[native] warning: the repacked Q4_1 kernels failed the self-test; Q4_1 tensors keep the plain NEON kernel"),
                _ => {}
            }
            ok
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// Is the Q5_K repack usable in this process? (`flavor()` is `Some`, the NEON Q5_K kernels passed their self-test and so did this one; once.)
pub fn q5k_ok() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            let fl = flavor();
            let ok = fl.is_some_and(|f| super::neon::new_formats_ok() && self_test_q5k(f));
            match (fl, ok) {
                (Some(f), true) => eprintln!("[native] ARM64 repacked Q5_K kernels: {} (self-test passed)", if f == ArmFlavor::Mmla { "smmla" } else { "sdot" }),
                (Some(_), false) => eprintln!("[native] warning: the repacked Q5_K kernels failed the self-test (or the NEON Q5_K kernel did); Q5_K tensors keep the generic path"),
                _ => {}
            }
            ok
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// Are the 32-column repacked kinds usable in this process? (`flavor()` is `Some` and their own self-test passed; decided once.)
pub fn b32_ok() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            let ok = flavor().is_some_and(self_test_b32);
            if flavor().is_some() && !ok {
                eprintln!("[native] warning: the repacked Q8_0/Q4_0/Q5_0 kernels failed the self-test; those tensors keep the non-repacked NEON kernels");
            }
            ok
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::quant::{dequant_row, dot_row};
    use super::super::Dtype;

    fn with_plant<R>(n: u8, f: impl FnOnce() -> R) -> R {
        PLANT.with(|c| c.set(n));
        let r = f();
        PLANT.with(|c| c.set(0));
        r
    }

    const KINDS: [ArmKind; 2] = [ArmKind::Q4K, ArmKind::Q6K];
    const FLAVORS: [ArmFlavor; 2] = [ArmFlavor::Sdot, ArmFlavor::Mmla];

    fn same_bits(kind: ArmKind, fl: ArmFlavor, nb: usize, seed: u64, extreme: bool, nacts: usize, chunks: &[usize]) -> bool {
        matches_neon(kind, fl, nb, seed, extreme, nacts, chunks, &|v| v)
    }

    /// The core claim: repacked == non-repacked NEON (dotprod kernel), bit for bit, 1, 4 and 8 activations at a time (and the
    /// mix 8 + 4 + 1 of the matmul loop), both integer products, several lengths, random and extreme data.
    #[test]
    fn repacked_equals_non_repacked_bit_for_bit() {
        for kind in KINDS {
            for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
                for (nb, seed) in [(1usize, 3u64), (2, 5), (3, 7), (7, 11)] {
                    for extreme in [false, true] {
                        assert!(same_bits(kind, fl, nb, seed, extreme, 13, &[1, 4, 8]), "{kind:?} {fl:?} nb={nb} seed={seed} extreme={extreme}");
                    }
                }
            }
        }
    }

    /// ... and the non-repacked LEGACY (vmull) kernels give the same bits too (Q4_K and Q6_K reduce to an integer first).
    #[test]
    fn repacked_equals_legacy_kernels() {
        for kind in KINDS {
            let (nb, sb) = (3usize, kind.src_block());
            let mut rng = Rng(0x1234_5678_9ABC_DEF1);
            let rows = random_rows(kind, &mut rng, nb, false);
            let acts: Vec<Act> = (0..8).map(|k| random_act(kind, &mut rng, nb, k == 3, k)).collect();
            let mm = if flavor_runs(ArmFlavor::Mmla) { ArmFlavor::Mmla } else { ArmFlavor::Sdot }; // without i8mm the sdot kernels stand in
            let got = repacked_products(kind, mm, &rows, nb, &acts, 8, &|v| v);
            for k in 0..8 {
                for r in 0..8 {
                    let want = unsafe { super::super::neon::dot_mode(super::super::neon::Mode::Legacy, dtype_of(kind), &rows[r * nb * sb..(r + 1) * nb * sb], &acts[k]) };
                    assert_eq!(got[k][r].to_bits(), want.to_bits(), "{kind:?} act {k} row {r}");
                }
            }
        }
    }

    /// x1 == x4 == x8 and sdot == smmla for the same activation (principle 1), explicitly, apart from the comparison above.
    #[test]
    fn batch_sizes_and_flavors_agree() {
        for kind in KINDS {
            let nb = 5;
            let mut rng = Rng(77);
            let rows = random_rows(kind, &mut rng, nb, false);
            let acts: Vec<Act> = (0..8).map(|k| random_act(kind, &mut rng, nb, false, k)).collect();
            let base = repacked_products(kind, ArmFlavor::Sdot, &rows, nb, &acts, 1, &|v| v);
            for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
                for chunk in [1, 4, 8] {
                    let got = repacked_products(kind, fl, &rows, nb, &acts, chunk, &|v| v);
                    for k in 0..8 {
                        for r in 0..8 {
                            assert_eq!(got[k][r].to_bits(), base[k][r].to_bits(), "{kind:?} {fl:?} chunk {chunk} act {k} row {r}");
                        }
                    }
                }
            }
        }
    }

    /// Near the float reference (dequantize, multiply in float): a loose bound, the activation is int8-quantized.
    #[test]
    fn repacked_near_float_reference() {
        for kind in KINDS {
            let (nb, sb) = (4usize, kind.src_block());
            let dt: Dtype = dtype_of(kind);
            let mut rng = Rng(4242);
            let rows = random_rows(kind, &mut rng, nb, false);
            let x: Vec<f32> = (0..nb * 256).map(|_| (rng.next() % 20001) as f32 / 10000.0 - 1.0).collect();
            let act = Act::new(dt, &x).expect("quantized");
            let got = repacked_products(kind, ArmFlavor::Sdot, &rows, nb, std::slice::from_ref(&act), 1, &|v| v);
            for r in 0..8 {
                let row = &rows[r * nb * sb..(r + 1) * nb * sb];
                let want = dot_row(dt, row, &x);
                let mut w = vec![0f32; x.len()];
                dequant_row(dt, row, &mut w);
                let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                assert!((got[0][r] - want).abs() <= 0.02 * scale + 1e-3, "{kind:?} row {r}: reference {want}, repacked {}", got[0][r]);
            }
        }
    }

    /// Teeth: each planted defect (a kernel bug: no min term, wrong scale, wrong uzp lane, wrong Q6_K scale index, wrong Q6_K bit
    /// shift) makes the comparison fail. A plant only reaches the kernels it belongs to; the check is on the right kind/flavor.
    #[test]
    fn planted_kernel_bugs_are_caught() {
        let cases: [(u8, ArmKind, ArmFlavor); 5] = [
            (1, ArmKind::Q4K, ArmFlavor::Sdot),
            (2, ArmKind::Q4K, ArmFlavor::Sdot),
            (3, ArmKind::Q6K, ArmFlavor::Sdot),
            (4, ArmKind::Q4K, ArmFlavor::Mmla),
            (5, ArmKind::Q6K, ArmFlavor::Sdot),
        ];
        for (n, kind, fl) in cases {
            if !flavor_runs(fl) {
                continue; // smmla on a CPU without i8mm
            }
            assert!(same_bits(kind, fl, 3, 9, false, 8, &[8]), "unplanted must pass");
            assert!(!with_plant(n, || same_bits(kind, fl, 3, 9, false, 8, &[8])), "plant {n} ({kind:?} {fl:?}) was not caught");
        }
        // the Q6_K uzp lanes too (plant 4 also sits in the shared `quad_totals`)
        if flavor_runs(ArmFlavor::Mmla) {
            assert!(!with_plant(4, || same_bits(ArmKind::Q6K, ArmFlavor::Mmla, 3, 9, false, 8, &[8])));
        }
    }

    const B32: [ArmKind; 3] = [ArmKind::Q8_0, ArmKind::Q4_0, ArmKind::Q5_0];

    /// Round a35 (ROADMAP item 56): the sdot kernels now handle two row pairs per pass (Q4_K, Q5_K, Q6_K) or four (Q8_0, Q4_0, Q5_0) and
    /// load each activation vector once. Every planted defect of that blocking must be caught, for N = 1, 4 and 8 (the equality tests above
    /// prove the unplanted kernels equal the non-repacked / scalar references bit for bit, including N not a multiple of the batch).
    #[test]
    fn a35_sdot_row_pair_blocking_plants_are_caught() {
        let cases: [(u8, ArmKind); 6] = [
            (13, ArmKind::Q4K),
            (13, ArmKind::Q5K),
            (14, ArmKind::Q6K),
            (15, ArmKind::Q8_0),
            (15, ArmKind::Q4_0),
            (15, ArmKind::Q5_0),
        ];
        for (n, kind) in cases {
            for chunk in [1usize, 4, 8] {
                assert!(same_bits(kind, ArmFlavor::Sdot, 3, 9, false, 8, &[chunk]), "unplanted {kind:?} chunk {chunk} must pass");
                assert!(!with_plant(n, || same_bits(kind, ArmFlavor::Sdot, 3, 9, false, 8, &[chunk])), "plant {n} ({kind:?} chunk {chunk}) was not caught");
            }
            assert!(!with_plant(n, || self_test_kinds(ArmFlavor::Sdot, &[kind], &|v| v)), "plant {n} ({kind:?}) was not caught by the self-test");
        }
    }

    /// Round a37 (the `perf-arm` candidates): each switch of `armperf` (the prefetch hints, the split chain of one activation, the
    /// two-activation tile) and all of them together leave EVERY bit of the result as it was, for every batch size (1, 2, 3, 4, 8: the odd
    /// sizes exercise the tail of the tile), every kind, both flavors (with `smmla` the tile switch has no effect, and must not change anything),
    /// random and extreme data. The reference is the same group run one activation at a time with every switch off.
    #[test]
    fn a37_arm_variants_equal_the_plain_kernels_for_every_batch_size() {
        use crate::native::armperf::{with_switches, Switches};
        let sets = [
            Switches { prefetch: 1, ..Switches::OFF },
            Switches { prefetch: 4, ..Switches::OFF },
            Switches { decode_ilp: true, ..Switches::OFF },
            Switches { m1_tile: true, ..Switches::OFF },
            Switches { prefetch: 2, decode_ilp: true, m1_tile: true, ..Switches::OFF },
        ];
        for kind in [ArmKind::Q4K, ArmKind::Q5K, ArmKind::Q6K, ArmKind::Q8_0, ArmKind::Q4_0, ArmKind::Q5_0, ArmKind::Q4_1] {
            for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
                for (nb, seed, extreme) in [(1usize, 3u64, false), (3, 7, false), (2, 5, true)] {
                    let sb = kind.src_block();
                    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                    let rows = random_rows(kind, &mut rng, nb, extreme);
                    let acts: Vec<Act> = (0..8).map(|k| random_act(kind, &mut rng, nb, extreme, k)).collect();
                    let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * sb..(r + 1) * nb * sb]);
                    let mut w = vec![0u8; nb * kind.bb()];
                    repack_group(kind, rws, nb, &mut w);
                    let want: Vec<[f32; 8]> = with_switches(Switches::OFF, || {
                        acts.iter()
                            .map(|x| {
                                let mut o = [[0f32; 8]; 1];
                                gemm::<1>(kind, fl, &w, nb, &[x], &mut o);
                                o[0]
                            })
                            .collect()
                    });
                    let check = |label: &str, got: &[[f32; 8]]| {
                        for (k, g) in got.iter().enumerate() {
                            for r in 0..8 {
                                assert_eq!(g[r].to_bits(), want[k][r].to_bits(), "{kind:?} {fl:?} nb={nb} {label} act {k} row {r}");
                            }
                        }
                    };
                    for sw in sets {
                        with_switches(sw, || {
                            let mut o1 = [[0f32; 8]; 1];
                            gemm::<1>(kind, fl, &w, nb, &[&acts[3]], &mut o1);
                            assert_eq!(o1[0].map(f32::to_bits), want[3].map(f32::to_bits), "{kind:?} {fl:?} nb={nb} {sw:?} N=1");
                            let mut o2 = [[0f32; 8]; 2];
                            gemm::<2>(kind, fl, &w, nb, &[&acts[0], &acts[1]], &mut o2);
                            check(&format!("{sw:?} N=2"), &o2);
                            let mut o3 = [[0f32; 8]; 3];
                            gemm::<3>(kind, fl, &w, nb, &[&acts[0], &acts[1], &acts[2]], &mut o3);
                            check(&format!("{sw:?} N=3"), &o3);
                            let a4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
                            let mut o4 = [[0f32; 8]; 4];
                            gemm::<4>(kind, fl, &w, nb, &a4, &mut o4);
                            check(&format!("{sw:?} N=4"), &o4);
                            let a8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
                            let mut o8 = [[0f32; 8]; 8];
                            gemm::<8>(kind, fl, &w, nb, &a8, &mut o8);
                            check(&format!("{sw:?} N=8"), &o8);
                        });
                    }
                }
            }
        }
    }

    /// Teeth for round a37: plant 20 (the second activation of the tile takes the wrong activation) and plant 21 (the odd-chunk accumulator
    /// of the split chain takes the wrong activation) make the strict comparison fail in every kind that has the variant; unplanted passes.
    /// (The plants live only inside the variants, so they are reached only with the switch on.)
    #[test]
    fn a37_arm_variants_plants_are_caught() {
        use crate::native::armperf::{with_switches, Switches};
        let tile = Switches { m1_tile: true, ..Switches::OFF };
        let ilp = Switches { decode_ilp: true, ..Switches::OFF };
        for kind in [ArmKind::Q4K, ArmKind::Q5K, ArmKind::Q8_0, ArmKind::Q4_0, ArmKind::Q5_0] {
            for (n, sw, chunk) in [(20u8, tile, 4usize), (20, tile, 8), (21, ilp, 1)] {
                assert!(with_switches(sw, || same_bits(kind, ArmFlavor::Sdot, 3, 9, false, 8, &[chunk])), "unplanted {kind:?} plant {n} chunk {chunk} must pass");
                assert!(!with_switches(sw, || with_plant(n, || same_bits(kind, ArmFlavor::Sdot, 3, 9, false, 8, &[chunk]))), "plant {n} ({kind:?} chunk {chunk}) was not caught");
            }
        }
    }

    // ---- round a59 (ROADMAP 102): Q4_1. Planted defects `BURITI_PLANT_A59_Q41=1..5`: 1 the scale instead of the minimum, 2 only half of the
    // activation sum, 3 rows 4..8 take the minimums of rows 0..4, 4 the offset of Q4_0, 5 the layout swaps the minimums of two rows. ----

    /// Repacked Q4_1 == the scalar reference, bit for bit: 1, 4, 8 activations and the mix, both integer products, random and extreme data.
    #[test]
    fn a59_q41_repacked_equals_the_scalar_reference_bit_for_bit() {
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            for (nb, seed) in [(1usize, 3u64), (2, 5), (3, 7), (5, 11), (9, 13), (48, 17)] {
                for extreme in [false, true] {
                    assert!(same_bits(ArmKind::Q4_1, fl, nb, seed, extreme, 13, &[1, 4, 8]), "{fl:?} nb={nb} seed={seed} extreme={extreme}");
                }
            }
        }
    }

    /// The plain NEON kernel (both integer modes; 1, 4 and 8 activations) gives the same bits as the scalar reference, so as the repacked
    /// kernels: the layout of a tensor, which can depend on the free RAM, never changes an answer. And both are near the float reference.
    #[test]
    fn a59_q41_plain_neon_equals_the_repacked_bits() {
        use super::super::neon::{dot_mode, dot_n, Mode};
        for (nb, seed, extreme) in [(1usize, 21u64, false), (3, 22, true), (12, 23, false), (31, 24, false)] {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let rows = random_rows(ArmKind::Q4_1, &mut rng, nb, extreme);
            let acts: Vec<Act> = (0..8).map(|k| random_act(ArmKind::Q4_1, &mut rng, nb, extreme, k)).collect();
            for r in 0..8 {
                let row = &rows[r * nb * 20..(r + 1) * nb * 20];
                // SAFETY: NEON is part of ARMv8, `sdot` only where the CPU has it; off ARM64 the instructions are emulated.
                let (g8, g4) = unsafe { (dot_n::<8>(Dtype::Q4_1, row, std::array::from_fn(|k| &acts[k])), dot_n::<4>(Dtype::Q4_1, row, std::array::from_fn(|k| &acts[k]))) };
                for k in 0..8 {
                    let want = ref_dot_b32(ArmKind::Q4_1, row, &acts[k]);
                    assert_eq!(g8[k].to_bits(), want.to_bits(), "x8 nb={nb} row {r} act {k}");
                    if k < 4 {
                        assert_eq!(g4[k].to_bits(), want.to_bits(), "x4 nb={nb} row {r} act {k}");
                    }
                    assert_eq!(unsafe { dot_mode(Mode::Legacy, Dtype::Q4_1, row, &acts[k]) }.to_bits(), want.to_bits(), "legacy nb={nb} row {r} act {k}");
                    if flavor_runs(ArmFlavor::Sdot) {
                        assert_eq!(unsafe { dot_mode(Mode::Dotprod, Dtype::Q4_1, row, &acts[k]) }.to_bits(), want.to_bits(), "sdot nb={nb} row {r} act {k}");
                    }
                    let x: Vec<f32> = acts[k].q.iter().enumerate().map(|(i, &q)| q as f32 * acts[k].d[i / 32]).collect();
                    let mut w = vec![0f32; x.len()];
                    dequant_row(Dtype::Q4_1, row, &mut w);
                    let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f32>().max(1e-3);
                    assert!((want - dot_row(Dtype::Q4_1, row, &x)).abs() <= 1e-5 * scale, "float reference nb={nb} row {r} act {k}");
                }
            }
        }
    }

    /// Every byte of the layout is where the comment says, with no memory overhead.
    #[test]
    fn a59_q41_layout_holds_the_original_bytes() {
        let nb = 3usize;
        assert_eq!((ArmKind::Q4_1.src_block(), ArmKind::Q4_1.bb(), ArmKind::Q4_1.block_elems()), (20, 160, 32));
        let rows = random_rows(ArmKind::Q4_1, &mut Rng(17), nb, false);
        let mut w = vec![0u8; nb * 160];
        repack_group(ArmKind::Q4_1, std::array::from_fn(|r| &rows[r * nb * 20..(r + 1) * nb * 20]), nb, &mut w);
        for i in 0..nb {
            for r in 0..8 {
                let (blk, o) = (&rows[(r * nb + i) * 20..(r * nb + i + 1) * 20], &w[i * 160..(i + 1) * 160]);
                assert_eq!(&o[2 * r..2 * r + 2], &blk[0..2], "scale of row {r}");
                assert_eq!(&o[B32_M + 2 * r..B32_M + 2 * r + 2], &blk[2..4], "minimum of row {r}");
                for c in 0..2 {
                    assert_eq!(&o[B32_Q + c * 64 + r * 8..B32_Q + c * 64 + r * 8 + 8], &blk[4 + 8 * c..12 + 8 * c], "chunk {c} of row {r}");
                }
            }
        }
    }

    /// The self-test (it runs once on a real ARM64) passes, and refuses each planted defect and a single wrong bit.
    #[test]
    fn a59_q41_self_test_has_teeth() {
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            assert!(self_test_q41(fl), "{fl:?}");
            for n in 1..=5u8 {
                assert!(!with_plant(100 + n, || self_test_q41(fl)), "plant {n} ({fl:?}) was not caught");
            }
            assert!(!self_test_kinds(fl, &[ArmKind::Q4_1], &|v| f32::from_bits(v.to_bits() ^ 1)));
        }
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!q41_ok(), "off ARM64 there is no repack");
    }

    /// The 32-column kinds (Q8_0, Q4_0, Q5_0), strict: repacked == the scalar reference (exact integer sum per block, then one fused
    /// multiply-add per block), for 1, 4, 8 and the 8 + 4 + 1 mix, both integer products, random and extreme data (-128/127 activations,
    /// all weight bits set). x1 == x4 == x8 and sdot == smmla follow, because every variant is compared with the same reference.
    #[test]
    fn b32_repacked_equals_scalar_reference_bit_for_bit() {
        for kind in B32 {
            for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
                for (nb, seed) in [(1usize, 3u64), (2, 5), (3, 7), (5, 11), (9, 13)] {
                    for extreme in [false, true] {
                        assert!(same_bits(kind, fl, nb, seed, extreme, 13, &[1, 4, 8]), "{kind:?} {fl:?} nb={nb} seed={seed} extreme={extreme}");
                    }
                }
            }
        }
    }

    /// How far the new float order is from the old NEON kernels and from the float reference. The integers are identical; only the
    /// order of the float sums changed, so the difference must be float rounding (bound 1e-5 of the sum of |terms|, the tolerance the
    /// project already uses between dotprod and legacy, D192), far below the activation quantization noise (0.02 of the same scale).
    #[test]
    fn b32_numeric_change_is_float_rounding_only() {
        let mut worst_old = 0f32;
        let mut worst_float = 0f32;
        for kind in B32 {
            let (nb, sb) = (12usize, kind.src_block());
            let dt: Dtype = dtype_of(kind);
            for seed in 1..=6u64 {
                let mut rng = Rng(seed * 7919);
                let rows = random_rows(kind, &mut rng, nb, false);
                let x: Vec<f32> = (0..nb * 32).map(|_| (rng.next() % 20001) as f32 / 10000.0 - 1.0).collect();
                let act = Act::new(dt, &x).expect("quantized");
                let got = repacked_products(kind, ArmFlavor::Mmla, &rows, nb, std::slice::from_ref(&act), 1, &|v| v);
                for r in 0..8 {
                    let row = &rows[r * nb * sb..(r + 1) * nb * sb];
                    let mut w = vec![0f32; x.len()];
                    dequant_row(dt, row, &mut w);
                    let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum::<f32>().max(1e-3);
                    let old = unsafe { super::super::neon::dot_mode(super::super::neon::Mode::Dotprod, dt, row, &act) };
                    worst_old = worst_old.max((got[0][r] - old).abs() / scale);
                    worst_float = worst_float.max((got[0][r] - dot_row(dt, row, &x)).abs() / scale);
                    assert!((got[0][r] - old).abs() <= 1e-5 * scale, "{kind:?} row {r}: new {} old {old} scale {scale}", got[0][r]);
                    assert!((got[0][r] - dot_row(dt, row, &x)).abs() <= 0.02 * scale + 1e-3, "{kind:?} row {r}: float reference");
                }
            }
        }
        eprintln!("b32 numeric change: max |new - old NEON| / sum|terms| = {worst_old:e}; max |new - float reference| / sum|terms| = {worst_float:e}");
    }

    /// Teeth, one planted defect per kernel: Q8_0 chunk order, Q4_0 offset 7 instead of 8, Q5_0 wrong high-bit mask, and the smmla
    /// lane pick (Q8_0). Each makes the strict comparison fail; the unplanted run passes.
    #[test]
    fn b32_planted_kernel_bugs_are_caught() {
        for (n, kind, fl) in [(6u8, ArmKind::Q8_0, ArmFlavor::Sdot), (7, ArmKind::Q4_0, ArmFlavor::Sdot), (8, ArmKind::Q5_0, ArmFlavor::Sdot), (4, ArmKind::Q8_0, ArmFlavor::Mmla), (6, ArmKind::Q8_0, ArmFlavor::Mmla), (7, ArmKind::Q4_0, ArmFlavor::Mmla), (8, ArmKind::Q5_0, ArmFlavor::Mmla)] {
            if !flavor_runs(fl) {
                continue; // smmla on a CPU without i8mm
            }
            assert!(same_bits(kind, fl, 3, 9, false, 8, &[8]), "unplanted must pass");
            assert!(!with_plant(n, || same_bits(kind, fl, 3, 9, false, 8, &[8])), "plant {n} ({kind:?} {fl:?}) was not caught");
        }
        assert!(!with_plant(6, || self_test_b32(ArmFlavor::Sdot)));
        if flavor_runs(ArmFlavor::Mmla) {
            assert!(!with_plant(7, || self_test_b32(ArmFlavor::Mmla)));
        }
        assert!(!with_plant(8, || self_test_b32(ArmFlavor::Sdot)));
    }

    /// Q5_0 decode (P19): ONE 5th bit set at a time, every row and every one of the 32 positions, repacked kernels == scalar reference.
    #[test]
    fn b32_q5_0_every_single_5th_bit() {
        let kind = ArmKind::Q5_0;
        let mut rng = Rng(91);
        let acts: Vec<Act> = (0..4).map(|k| random_act(kind, &mut rng, 1, false, k)).collect();
        for r in 0..8 {
            for j in 0..32 {
                let mut rows = vec![0u8; 8 * 22];
                for row in rows.chunks_exact_mut(22) {
                    row[1] = 0x28;
                }
                rows[r * 22 + 2 + j / 8] = 1 << (j % 8);
                for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
                    let got = repacked_products(kind, fl, &rows, 1, &acts, 4, &|v| v);
                    for k in 0..4 {
                        for q in 0..8 {
                            let want = ref_dot_b32(kind, &rows[q * 22..(q + 1) * 22], &acts[k]);
                            assert_eq!(got[k][q].to_bits(), want.to_bits(), "{fl:?} bit {j} of row {r}: row {q}, act {k}");
                        }
                    }
                }
            }
        }
    }

    /// Teeth for the P19 decode: the wrong chunk in the `tbl` index (11) and the high nibbles reading the bits of the low ones (12).
    #[test]
    fn b32_q5_0_planted_decode_bugs_are_caught() {
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            for n in [8u8, 11, 12] {
                assert!(same_bits(ArmKind::Q5_0, fl, 3, 9, false, 8, &[8]), "unplanted must pass");
                assert!(!with_plant(n, || same_bits(ArmKind::Q5_0, fl, 3, 9, false, 8, &[8])), "plant {n} ({fl:?}) was not caught");
                assert!(!with_plant(n, || self_test_b32(fl)), "plant {n} ({fl:?}) was not caught by the self-test");
            }
        }
    }

    /// Teeth for the 32-column layouts, and every byte where the comment says.
    #[test]
    fn b32_layout_decodes_and_corruption_is_caught() {
        for kind in B32 {
            let (nb, sb, bb) = (3usize, kind.src_block(), kind.bb());
            assert_eq!(bb, 8 * sb, "no memory overhead: the group is as big as the 8 original rows");
            let mut rng = Rng(17);
            let rows = random_rows(kind, &mut rng, nb, false);
            let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * sb..(r + 1) * nb * sb]);
            let mut w = vec![0u8; nb * bb];
            repack_group(kind, rws, nb, &mut w);
            for i in 0..nb {
                for r in 0..8 {
                    let blk = &rows[(r * nb + i) * sb..(r * nb + i + 1) * sb];
                    let o = i * bb;
                    assert_eq!(&w[o + 2 * r..o + 2 * r + 2], &blk[0..2]);
                    match kind {
                        ArmKind::Q8_0 => (0..4).for_each(|j| assert_eq!(&w[o + B32_Q + j * 64 + r * 8..o + B32_Q + j * 64 + r * 8 + 8], &blk[2 + 8 * j..2 + 8 * j + 8])),
                        ArmKind::Q4_0 => (0..2).for_each(|c| assert_eq!(&w[o + B32_Q + c * 64 + r * 8..o + B32_Q + c * 64 + r * 8 + 8], &blk[2 + 8 * c..2 + 8 * c + 8])),
                        _ => {
                            (0..2).for_each(|c| assert_eq!(&w[o + B32_Q + c * 64 + r * 8..o + B32_Q + c * 64 + r * 8 + 8], &blk[6 + 8 * c..6 + 8 * c + 8]));
                            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                            (0..4).for_each(|c| assert_eq!(w[o + B32_QH + c * 8 + r] as u32, (qh >> (8 * c)) & 0xFF));
                        }
                    }
                }
            }
            let acts: Vec<Act> = (0..4).map(|k| random_act(kind, &mut rng, nb, false, k)).collect();
            let run = |w: &[u8]| {
                let mut o = [[0f32; 8]; 4];
                gemm::<4>(kind, ArmFlavor::Sdot, w, nb, &std::array::from_fn(|k| &acts[k]), &mut o);
                o
            };
            let good = run(&w);
            let mut plants: Vec<(&str, Box<dyn Fn(&mut Vec<u8>)>)> = vec![
                ("swap two rows of the weight stream", Box::new(|w: &mut Vec<u8>| (0..8).for_each(|j| w.swap(B32_Q + j, B32_Q + 8 + j)))),
                ("flip a weight byte", Box::new(|w: &mut Vec<u8>| w[B32_Q + 70] ^= 0x5A)),
                ("change the f16 scale of row 0", Box::new(|w: &mut Vec<u8>| w[1] ^= 0x10)),
            ];
            if kind == ArmKind::Q5_0 {
                plants.push(("flip a 5th-bit byte", Box::new(|w: &mut Vec<u8>| w[B32_QH + 3] ^= 0xFF)));
            }
            for (name, f) in plants {
                let mut bad = w.clone();
                f(&mut bad);
                let o = run(&bad);
                assert!(!(0..4).all(|k| (0..8).all(|r| o[k][r].to_bits() == good[k][r].to_bits())), "{kind:?}: the plant '{name}' was not noticed");
            }
        }
    }

    /// The 32-column self-test passes (both flavors) and has teeth; the f16 -> f32 scale conversion is part of what it checks.
    #[test]
    fn b32_self_test_passes_and_has_teeth() {
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            assert!(self_test_b32(fl));
            assert!(!self_test_kinds(fl, &B32_KINDS, &|v| f32::from_bits(v.to_bits() ^ 1)));
            assert!(!self_test_kinds(fl, &B32_KINDS, &|_| f32::NAN));
        }
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!b32_ok(), "off ARM64 there is no repack");
    }

    /// Teeth for the layout: a corrupted repacked buffer (swapped rows, swapped scales, a flipped weight byte) is noticed.
    #[test]
    fn corrupted_layout_is_caught() {
        for kind in KINDS {
            let (nb, sb) = (2usize, kind.src_block());
            let mut rng = Rng(31);
            let rows = random_rows(kind, &mut rng, nb, false);
            let acts: Vec<Act> = (0..4).map(|k| random_act(kind, &mut rng, nb, false, k)).collect();
            let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * sb..(r + 1) * nb * sb]);
            let run = |w: &[u8]| {
                let mut o = [[0f32; 8]; 4];
                gemm::<4>(kind, ArmFlavor::Sdot, w, nb, &std::array::from_fn(|k| &acts[k]), &mut o);
                o
            };
            let mut w = vec![0u8; nb * kind.bb()];
            repack_group(kind, rws, nb, &mut w);
            let good = run(&w);
            let (qoff, scoff) = match kind {
                ArmKind::Q4K => (Q4_Q, Q4_SC),
                ArmKind::Q6K => (Q6_Q, Q6_SC),
                _ => unreachable!("K-quants only"),
            };
            let plants: Vec<(&str, Box<dyn Fn(&mut Vec<u8>)>)> = vec![
                ("swap two rows of the weight stream", Box::new(move |w: &mut Vec<u8>| {
                    for j in 0..8 {
                        w.swap(qoff + j, qoff + 8 + j);
                    }
                })),
                ("swap two scales", Box::new(move |w: &mut Vec<u8>| w.swap(scoff, scoff + 1))),
                ("flip a weight byte", Box::new(move |w: &mut Vec<u8>| w[qoff + 100] ^= 0x5A)),
                ("change the f32 scale d of row 0", Box::new(|w: &mut Vec<u8>| w[3] ^= 0x10)),
            ];
            for (name, f) in plants {
                let mut bad = w.clone();
                f(&mut bad);
                let o = run(&bad);
                let same = (0..4).all(|k| (0..8).all(|r| o[k][r].to_bits() == good[k][r].to_bits()));
                assert!(!same, "{kind:?}: the plant '{name}' was not noticed");
            }
        }
    }

    /// Every byte of the layout is where the module comment says (decoded back by plain Rust, independent of the kernels).
    #[test]
    fn layout_decodes_back_to_the_original_rows() {
        let nb = 2;
        let mut rng = Rng(5);
        // Q4_K
        let rows = random_rows(ArmKind::Q4K, &mut rng, nb, false);
        let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * ROW4..(r + 1) * nb * ROW4]);
        let mut w = vec![0u8; nb * BB4];
        repack_group(ArmKind::Q4K, rws, nb, &mut w);
        let f32_at = |o: usize| f32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]]);
        for i in 0..nb {
            for r in 0..8 {
                let blk = &rows[(r * nb + i) * ROW4..(r * nb + i + 1) * ROW4];
                assert_eq!(f32_at(i * BB4 + Q4_D + 4 * r), f16_at(blk, 0));
                assert_eq!(f32_at(i * BB4 + Q4_DMIN + 4 * r), f16_at(blk, 2));
                for g in 0..8 {
                    let (sc, mn) = scale_min_k4(g, &blk[4..16]);
                    assert_eq!(w[i * BB4 + Q4_SC + g * 8 + r] as i32, sc);
                    assert_eq!(w[i * BB4 + Q4_MN + g * 8 + r] as i32, mn);
                }
                for k in 0..16 {
                    assert_eq!(&w[i * BB4 + Q4_Q + k * 64 + r * 8..i * BB4 + Q4_Q + k * 64 + r * 8 + 8], &blk[16 + 8 * k..16 + 8 * k + 8]);
                }
            }
        }
        // Q6_K
        let rows = random_rows(ArmKind::Q6K, &mut rng, nb, false);
        let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * ROW6..(r + 1) * nb * ROW6]);
        let mut w = vec![0u8; nb * BB6];
        repack_group(ArmKind::Q6K, rws, nb, &mut w);
        for i in 0..nb {
            for r in 0..8 {
                let blk = &rows[(r * nb + i) * ROW6..(r * nb + i + 1) * ROW6];
                let o = i * BB6;
                assert_eq!(f32::from_le_bytes([w[o + 4 * r], w[o + 4 * r + 1], w[o + 4 * r + 2], w[o + 4 * r + 3]]), f16_at(blk, 208));
                for s in 0..16 {
                    assert_eq!(w[o + Q6_SC + s * 8 + r], blk[192 + s]);
                }
                for n in 0..2 {
                    for c in 0..4 {
                        let u = 4 * n + c;
                        let want = [&blk[64 * n + 8 * c..64 * n + 8 * c + 8], &blk[64 * n + 32 + 8 * c..64 * n + 32 + 8 * c + 8], &blk[128 + 32 * n + 8 * c..128 + 32 * n + 8 * c + 8]];
                        for st in 0..3 {
                            assert_eq!(&w[o + Q6_Q + u * 192 + st * 64 + r * 8..o + Q6_Q + u * 192 + st * 64 + r * 8 + 8], want[st]);
                        }
                    }
                }
            }
        }
        // sizes: the memory cost stated in the module comment
        assert_eq!(BB4, Q4_Q + 16 * 64);
        assert_eq!(BB6, Q6_Q + 8 * 3 * 64);
        assert_eq!(ArmKind::Q4K.bb(), BB4);
        assert_eq!(ArmKind::Q6K.bb(), BB6);
        assert_eq!(ArmKind::Q4K.src_block(), ROW4);
        assert_eq!(ArmKind::Q6K.src_block(), ROW6);
        assert!(BB4 % 32 == 0 && BB6 % 32 == 0, "groups must be a whole number of 32-byte chunks (Repacked::buf)");
        assert!((BB4 as f64 / (8.0 * ROW4 as f64) - 1.0) < 0.057 && (BB6 as f64 / (8.0 * ROW6 as f64) - 1.0) < 0.011);
    }

    /// The self-test passes on the real kernels (both flavors) and notices a one-ulp error, NaN and a plain wrong value: this is
    /// what makes a broken repacked kernel on a real CPU fall back to the non-repacked NEON kernels.
    #[test]
    fn self_test_passes_and_has_teeth() {
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            assert!(self_test(fl), "{fl:?}");
            assert!(!self_test_with(fl, &|v| f32::from_bits(v.to_bits() ^ 1)), "{fl:?}: one ulp must be seen");
            assert!(!self_test_with(fl, &|_| f32::NAN), "{fl:?}: NaN must be seen");
            assert!(!self_test_with(fl, &|v| v * 1.001 + 0.01), "{fl:?}: a 0.1% error must be seen");
        }
        // a planted kernel bug is seen by the self-test too (not only by the unit tests)
        assert!(!with_plant(1, || self_test(ArmFlavor::Sdot)));
        if flavor_runs(ArmFlavor::Mmla) {
            assert!(!with_plant(4, || self_test(ArmFlavor::Mmla)));
        }
    }

    /// Selection: sdot needs the dotprod NEON mode and a passed self-test; smmla needs its own; nothing else changes the result.
    #[test]
    fn flavor_choice_table() {
        assert_eq!(choose_flavor(true, true, true, true), Some(ArmFlavor::Mmla));
        assert_eq!(choose_flavor(true, true, true, false), Some(ArmFlavor::Sdot), "smmla self-test failed: sdot");
        assert_eq!(choose_flavor(true, true, false, true), Some(ArmFlavor::Sdot), "no i8mm or capped: sdot");
        assert_eq!(choose_flavor(true, false, true, true), None, "sdot self-test failed: no repack");
        assert_eq!(choose_flavor(false, true, true, true), None, "neon kernels not in dotprod mode: no repack");
        assert!(i8mm_allowed(None) && i8mm_allowed(Some("i8mm")) && i8mm_allowed(Some("sve")));
        assert!(!i8mm_allowed(Some("dotprod")) && !i8mm_allowed(Some(" DotProd ")) && !i8mm_allowed(Some("legacy")));
        // off ARM64 there is no repack
        #[cfg(not(target_arch = "aarch64"))]
        assert_eq!(flavor(), None);
    }

    /// The default of a core without i8mm since 0.9.10: repacked, and only the value 0 of the variable goes back (plant 7 of
    /// `BURITI_PLANT_A45_ARMSEL`: the old default).
    #[test]
    fn a45_armsel_the_repack_is_the_default_again_and_only_zero_turns_it_off() {
        assert!(arm_repack_wanted(None), "no variable: repacked");
        assert!(arm_repack_wanted(Some("1")) && arm_repack_wanted(Some("")) && arm_repack_wanted(Some("yes")));
        assert!(!arm_repack_wanted(Some("0")) && !arm_repack_wanted(Some(" 0 ")));
        // what the tensors of such a core get with each answer
        for kind in [ArmKind::Q4K, ArmKind::Q6K, ArmKind::Q5_0, ArmKind::Q8_0, ArmKind::Q4_1] {
            assert!(tensor_repack(kind, false, arm_repack_wanted(None)), "{kind:?}: repacked by default");
            assert!(!tensor_repack(kind, false, arm_repack_wanted(Some("0"))), "{kind:?}: plain with the variable at 0");
        }
    }

    /// ROADMAP 117: the choice table (`BURITI_PLANT_A45_ARMSEL` ids 1 to 6 must fail this test, run once per id). Cores without i8mm: decode plain for
    /// Q4_K, Q6_K, Q5_0, Q8_0; prefill repacked for Q4_K, Q6_K, Q5_0 and plain for Q8_0; with i8mm, the switch, or an unmeasured format: repacked.
    #[test]
    fn a45_armsel_choice_table() {
        use ArmKind::*;
        // (kind, 1 activation, 4 or 8 activations) on a core without i8mm
        for (kind, one, many) in [(Q4K, false, true), (Q6K, false, true), (Q5_0, false, true), (Q8_0, false, false), (Q4_1, false, false), (Q5K, true, true), (Q4_0, true, true)] {
            for n in [1usize, 2, 4, 8, 13] {
                assert_eq!(repack_choice(kind, n, false, false), if n == 1 { one } else { many }, "{kind:?} n={n} no i8mm");
                assert!(repack_choice(kind, n, true, false), "{kind:?} n={n}: a core with i8mm (Neoverse) keeps the old choice");
                assert!(repack_choice(kind, n, false, true), "{kind:?} n={n}: BURITI_ARM_REPACK_ALL=1 restores the old choice");
                assert!(repack_choice(kind, n, true, true));
            }
            // one layout per tensor: repacked only if decode and prefill both want it
            assert_eq!(tensor_repack(kind, false, false), one && many, "{kind:?} tensor level");
            assert!(tensor_repack(kind, true, false) && tensor_repack(kind, false, true));
        }
        for kind in [Q4K, Q6K, Q5_0, Q8_0, Q4_1] {
            assert!(!tensor_repack(kind, false, false), "{kind:?} is not repacked on a core without i8mm");
        }
        #[cfg(not(target_arch = "aarch64"))]
        assert!(tensor_repack_here(Q8_0), "off ARM64 the wrapper is never consulted and says yes");
    }

    /// ROADMAP 117: a tensor keeps ONE layout (repacked only if decode and prefill both choose it, `tensor_repack`), so for every kind and with or
    /// without i8mm the products of 1, 4 and 8 activations must be bit for bit the same among themselves (principle 1 of the project: the kernels of
    /// 1, 4 and 8 activations are identical), and close to the scalar path (the plain NEON kernels and the repacked ones add their float lanes in a
    /// different order from the scalar code, so against it the rule is float rounding, not equality).
    #[test]
    fn a45_armsel_every_choice_is_bit_identical_to_scalar() {
        if !flavor_runs(ArmFlavor::Sdot) {
            return;
        }
        for kind in [ArmKind::Q4K, ArmKind::Q6K, ArmKind::Q5_0, ArmKind::Q8_0] {
            for (nb, seed, extreme) in [(2usize, 21u64, false), (3, 22, true)] {
                let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                let rows = random_rows(kind, &mut rng, nb, extreme);
                let acts: Vec<Act> = (0..8).map(|k| random_act(kind, &mut rng, nb, extreme, k)).collect();
                let sb = kind.src_block();
                for i8mm in [false, true] {
                    let repacked = tensor_repack(kind, i8mm, false);
                    let mut first: Option<Vec<Vec<f32>>> = None;
                    for chunk in [1usize, 4, 8] {
                        let got = if repacked { Some(repacked_products(kind, ArmFlavor::Sdot, &rows, nb, &acts, chunk, &|v| v)) } else { None };
                        let mut cur = vec![vec![0f32; 8]; 8];
                        for (k, a) in acts.iter().enumerate() {
                            for r in 0..8 {
                                let row = &rows[r * nb * sb..(r + 1) * nb * sb];
                                let want = super::super::dot_row_q_impl(dtype_of(kind), row, a);
                                let have = match &got {
                                    Some(g) => g[k][r],
                                    None => unsafe { super::super::neon::dot_mode(super::super::neon::Mode::Dotprod, dtype_of(kind), row, a) },
                                };
                                let ctx = format!("{kind:?} i8mm={i8mm} chunk={chunk} repacked={repacked} act {k} row {r}");
                                let tol = 1e-5_f32 * want.abs().max(1.0);
                                assert!((have - want).abs() <= tol, "{ctx}: {have} against {want}");
                                cur[k][r] = have;
                            }
                        }
                        match &first {
                            None => first = Some(cur),
                            Some(f1) => {
                                for k in 0..8 {
                                    for r in 0..8 {
                                        assert_eq!(cur[k][r].to_bits(), f1[k][r].to_bits(), "{kind:?} i8mm={i8mm} repacked={repacked}: chunk {chunk} differs from chunk 1 (act {k} row {r})");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Q5_K (ROADMAP item 34a): the repacked kernels equal, bit for bit, the scalar path (`dot_row_q_impl`, the strongest reference), the
    /// plain NEON kernels of both modes and (through `same_bits`) the batch sizes 1, 4, 8 and the 8 + 4 + 1 mix, both flavors, on random and
    /// extreme data and on several lengths.
    #[test]
    fn q5k_repacked_equals_scalar_and_plain_neon_bit_for_bit() {
        let kind = ArmKind::Q5K;
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            for (nb, seed) in [(1usize, 3u64), (2, 5), (3, 7), (5, 11), (9, 13)] {
                for extreme in [false, true] {
                    assert!(same_bits(kind, fl, nb, seed, extreme, 13, &[1, 4, 8]), "{fl:?} nb={nb} seed={seed} extreme={extreme}");
                    // against the scalar path directly
                    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                    let rows = random_rows(kind, &mut rng, nb, extreme);
                    let acts: Vec<Act> = (0..9).map(|k| random_act(kind, &mut rng, nb, extreme, k)).collect();
                    let sb = kind.src_block();
                    for chunk in [1usize, 4, 8] {
                        let got = repacked_products(kind, fl, &rows, nb, &acts, chunk, &|v| v);
                        for (k, g) in got.iter().enumerate() {
                            for r in 0..8 {
                                let row = &rows[r * nb * sb..(r + 1) * nb * sb];
                                let want = super::super::dot_row_q_impl(Dtype::Q5K, row, &acts[k]);
                                assert_eq!(g[r].to_bits(), want.to_bits(), "{fl:?} nb={nb} extreme={extreme} chunk={chunk} act {k} row {r}: repacked vs scalar");
                                let legacy = unsafe { super::super::neon::dot_mode(super::super::neon::Mode::Legacy, Dtype::Q5K, row, &acts[k]) };
                                assert_eq!(legacy.to_bits(), want.to_bits(), "legacy NEON Q5_K vs scalar");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Teeth for Q5_K: the two planted defects of the 5th bit (the high nibbles read the low bit; the qh chunks swapped) and the shared ones
    /// (no min term, wrong scale, wrong uzp lane) are caught, the unplanted run passes; the Q5_K self-test sees them too.
    #[test]
    fn q5k_planted_kernel_bugs_are_caught() {
        for (n, fl) in [(9u8, ArmFlavor::Sdot), (10, ArmFlavor::Sdot), (9, ArmFlavor::Mmla), (10, ArmFlavor::Mmla), (1, ArmFlavor::Sdot), (2, ArmFlavor::Sdot), (4, ArmFlavor::Mmla)] {
            if !flavor_runs(fl) {
                continue; // smmla on a CPU without i8mm
            }
            assert!(same_bits(ArmKind::Q5K, fl, 3, 9, false, 8, &[8]), "unplanted must pass");
            assert!(!with_plant(n, || same_bits(ArmKind::Q5K, fl, 3, 9, false, 8, &[8])), "plant {n} (Q5K {fl:?}) was not caught");
        }
        assert!(!with_plant(9, || self_test_q5k(ArmFlavor::Sdot)));
        if flavor_runs(ArmFlavor::Mmla) {
            assert!(!with_plant(10, || self_test_q5k(ArmFlavor::Mmla)));
        }
        for fl in FLAVORS.into_iter().filter(|f| flavor_runs(*f)) {
            assert!(self_test_q5k(fl));
            assert!(!self_test_kinds(fl, &Q5K_KINDS, &|v| f32::from_bits(v.to_bits() ^ 1)));
            assert!(!self_test_kinds(fl, &Q5K_KINDS, &|_| f32::NAN));
        }
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!q5k_ok(), "off ARM64 there is no repack");
    }

    /// The Q5_K layout is where the module comment says, its size is the stated overhead, and a corrupted buffer is noticed (also in the
    /// 5th-bit area and in the f16 scales).
    #[test]
    fn q5k_layout_decodes_and_corruption_is_caught() {
        let (nb, kind) = (3usize, ArmKind::Q5K);
        let mut rng = Rng(23);
        let rows = random_rows(kind, &mut rng, nb, false);
        let rws: [&[u8]; 8] = std::array::from_fn(|r| &rows[r * nb * ROW5..(r + 1) * nb * ROW5]);
        let mut w = vec![0u8; nb * BB5];
        repack_group(kind, rws, nb, &mut w);
        for i in 0..nb {
            for r in 0..8 {
                let blk = &rows[(r * nb + i) * ROW5..(r * nb + i + 1) * ROW5];
                let o = i * BB5;
                assert_eq!(&w[o + Q5_D + 2 * r..o + Q5_D + 2 * r + 2], &blk[0..2]);
                assert_eq!(&w[o + Q5_DMIN + 2 * r..o + Q5_DMIN + 2 * r + 2], &blk[2..4]);
                for g in 0..8 {
                    let (sc, mn) = scale_min_k4(g, &blk[4..16]);
                    assert_eq!(w[o + Q5_SC + g * 8 + r] as i32, sc);
                    assert_eq!(w[o + Q5_MN + g * 8 + r] as i32, mn);
                }
                for k in 0..16 {
                    assert_eq!(&w[o + Q5_Q + k * 64 + r * 8..o + Q5_Q + k * 64 + r * 8 + 8], &blk[48 + 8 * k..48 + 8 * k + 8]);
                }
                for c in 0..4 {
                    assert_eq!(&w[o + Q5_QH + c * 64 + r * 8..o + Q5_QH + c * 64 + r * 8 + 8], &blk[16 + 8 * c..16 + 8 * c + 8]);
                }
            }
        }
        assert_eq!(BB5, Q5_QH + 4 * 64);
        assert_eq!(ArmKind::Q5K.bb(), BB5);
        assert_eq!(ArmKind::Q5K.src_block(), ROW5);
        assert!(BB5 % 32 == 0, "groups must be a whole number of 32-byte chunks (Repacked::buf)");
        assert!(BB5 as f64 / (8.0 * ROW5 as f64) - 1.0 < 0.0228, "the overhead is 2.3%");
        let acts: Vec<Act> = (0..4).map(|k| random_act(kind, &mut rng, nb, false, k)).collect();
        let run = |w: &[u8]| {
            let mut o = [[0f32; 8]; 4];
            gemm::<4>(kind, ArmFlavor::Sdot, w, nb, &std::array::from_fn(|k| &acts[k]), &mut o);
            o
        };
        let good = run(&w);
        let plants: Vec<(&str, Box<dyn Fn(&mut Vec<u8>)>)> = vec![
            ("swap two rows of the weight stream", Box::new(|w: &mut Vec<u8>| (0..8).for_each(|j| w.swap(Q5_Q + j, Q5_Q + 8 + j)))),
            ("swap two scales", Box::new(|w: &mut Vec<u8>| w.swap(Q5_SC, Q5_SC + 1))),
            ("flip a weight byte", Box::new(|w: &mut Vec<u8>| w[Q5_Q + 100] ^= 0x5A)),
            ("flip a 5th-bit byte", Box::new(|w: &mut Vec<u8>| w[Q5_QH + 70] ^= 0xFF)),
            ("swap two 5th-bit rows", Box::new(|w: &mut Vec<u8>| (0..8).for_each(|j| w.swap(Q5_QH + j, Q5_QH + 8 + j)))),
            ("change the f16 d of row 0", Box::new(|w: &mut Vec<u8>| w[1] ^= 0x10)),
            ("change the f16 dmin of row 3", Box::new(|w: &mut Vec<u8>| w[Q5_DMIN + 7] ^= 0x10)),
        ];
        for (name, f) in plants {
            let mut bad = w.clone();
            f(&mut bad);
            let o = run(&bad);
            assert!(!(0..4).all(|k| (0..8).all(|r| o[k][r].to_bits() == good[k][r].to_bits())), "Q5K: the plant '{name}' was not noticed");
        }
    }

    // ---- micro-benchmark (n1, 2026-12-09): `cargo test bench_repack -- --ignored --nocapture`
    // Times, in ONE process and interleaved, the repacked kernels (sdot and smmla) and the non-repacked NEON kernels (sdot and legacy
    // vmull) of Q4_K, Q6_K and Q8_0 for 1, 4 and 8 activations on the same weights. The non-repacked kernels have one activation per
    // call, so N activations are N calls per row (as the matmul loop does for these formats on ARM64). Off ARM64 the instructions are
    // EMULATED (`neon_emu.rs`): it only proves that the code runs; the printed rates then are NOT speed and carry that label.

    #[cfg(target_arch = "aarch64")]
    fn cpu_can(fl: Option<ArmFlavor>) -> bool {
        match fl {
            None => true, // the legacy kernels need plain NEON only
            Some(ArmFlavor::Sdot) => std::arch::is_aarch64_feature_detected!("dotprod"),
            Some(ArmFlavor::Mmla) => std::arch::is_aarch64_feature_detected!("dotprod") && std::arch::is_aarch64_feature_detected!("i8mm"),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    fn cpu_can(_fl: Option<ArmFlavor>) -> bool {
        true // emulated
    }

    /// Best of `rounds` of `reps` passes over all groups, in seconds, of the repacked kernel for `N` activations.
    fn time_repacked<const N: usize>(kind: ArmKind, fl: ArmFlavor, groups: &[Vec<u8>], nb: usize, acts: &[Act], reps: usize, rounds: usize) -> f64 {
        let a: [&Act; N] = std::array::from_fn(|k| &acts[k]);
        let mut out = [[0f32; 8]; N];
        let (mut best, mut sink) = (f64::MAX, 0f32);
        for _ in 0..rounds {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for w in groups {
                    gemm::<N>(kind, fl, w, nb, &a, &mut out);
                    sink += out[0][0];
                }
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        std::hint::black_box(sink);
        best
    }

    /// Same for the non-repacked kernel of `neon.rs` in `mode`: one call per (row, activation), on the original rows.
    fn time_plain(mode: super::super::neon::Mode, kind: ArmKind, rows: &[Vec<u8>], nb: usize, acts: &[Act], n: usize, reps: usize, rounds: usize) -> f64 {
        let (dt, sb) = (dtype_of(kind), kind.src_block());
        let (mut best, mut sink) = (f64::MAX, 0f32);
        for _ in 0..rounds {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for g in rows {
                    for r in 0..8 {
                        let row = &g[r * nb * sb..(r + 1) * nb * sb];
                        for a in &acts[..n] {
                            // SAFETY: the caller checked `cpu_can` for the mode; the rows and activations have `nb` blocks of the kind
                            sink += unsafe { super::super::neon::dot_mode(mode, dt, row, a) };
                        }
                    }
                }
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        std::hint::black_box(sink);
        best
    }

    /// The batch kernel of `neon.rs` (a69: one row decoded once for the `N` activations), on the original rows.
    fn time_batch<const N: usize>(kind: ArmKind, rows: &[Vec<u8>], nb: usize, acts: &[Act], reps: usize, rounds: usize) -> f64 {
        let (dt, sb) = (dtype_of(kind), kind.src_block());
        let refs: [&Act; N] = std::array::from_fn(|k| &acts[k]);
        let (mut best, mut sink) = (f64::MAX, 0f32);
        for _ in 0..rounds {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for g in rows {
                    for r in 0..8 {
                        let row = &g[r * nb * sb..(r + 1) * nb * sb];
                        // SAFETY: the caller checked that the CPU has dotprod (or the instructions are emulated).
                        sink += unsafe {
                            if N == 1 { super::super::neon::dot_plain_decode(dt, row, refs[0]) } else { super::super::neon::dot_n_mode::<N>(super::super::neon::Mode::Dotprod, dt, row, refs)[N - 1] }
                        };
                    }
                }
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        std::hint::black_box(sink);
        best
    }

    /// The Q5_0 kernel of `neon.rs` as it was before P19 (`sdot`), on the original rows: the "before" of the benchmark.
    fn time_previous_q5_0(rows: &[Vec<u8>], nb: usize, acts: &[Act], n: usize, reps: usize, rounds: usize) -> f64 {
        let (mut best, mut sink) = (f64::MAX, 0f32);
        for _ in 0..rounds {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for g in rows {
                    for r in 0..8 {
                        let row = &g[r * nb * 22..(r + 1) * nb * 22];
                        for a in &acts[..n] {
                            // SAFETY: the caller checked that the CPU has dotprod (or the instructions are emulated).
                            sink += unsafe { super::super::neon::dot_q5_0_previous_dp(row, a) };
                        }
                    }
                }
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        std::hint::black_box(sink);
        best
    }

    #[test]
    #[ignore]
    fn bench_repack() {
        use super::super::neon::Mode;
        let arm = cfg!(target_arch = "aarch64");
        // 256 rows x 4096 columns of weights per format (about 0.6 MB of Q4_K: it does not fit the L1 cache, like a real matrix row set);
        // emulated: 16 rows, 1 pass, the numbers mean nothing
        let (ngroups, cols, reps, rounds) = if arm { (32usize, 4096usize, 3usize, 7usize) } else { (2, 512, 1, 1) };
        println!("bench_repack: {} ({ngroups} groups of 8 rows x {cols} columns, best of {rounds} rounds of {reps} pass(es), 1 thread)", if arm { "REAL ARM64 INSTRUCTIONS" } else { "EMULATED INSTRUCTIONS on this CPU: the rates below are NOT speed, they only prove the code runs" });
        for kind in [ArmKind::Q4K, ArmKind::Q6K, ArmKind::Q8_0, ArmKind::Q5_0, ArmKind::Q4_1] {
            let nb = cols / kind.block_elems();
            let mut rng = Rng(0x2468_ACE0_1357_9BDF);
            let rows: Vec<Vec<u8>> = (0..ngroups).map(|_| random_rows(kind, &mut rng, nb, false)).collect();
            let groups: Vec<Vec<u8>> = rows
                .iter()
                .map(|g| {
                    let sb = kind.src_block();
                    let rws: [&[u8]; 8] = std::array::from_fn(|r| &g[r * nb * sb..(r + 1) * nb * sb]);
                    let mut w = vec![0u8; nb * kind.bb()];
                    repack_group(kind, rws, nb, &mut w);
                    w
                })
                .collect();
            let acts: Vec<Act> = (0..8).map(|k| random_act(kind, &mut rng, nb, false, k)).collect();
            for n in [1usize, 4, 8] {
                let macs = (reps * ngroups * 8 * cols * n) as f64;
                let mut base_dp = None;
                // the non-repacked kernels first (the baseline of the ratios), then the repacked ones
                for (label, mode) in [("plain sdot", Some(Mode::Dotprod)), ("plain legacy vmull", Some(Mode::Legacy)), ("repacked sdot", None), ("repacked smmla", None)] {
                    let fl = match label {
                        "repacked sdot" => Some(ArmFlavor::Sdot),
                        "repacked smmla" => Some(ArmFlavor::Mmla),
                        "plain sdot" => Some(ArmFlavor::Sdot),
                        _ => None,
                    };
                    if !cpu_can(fl) {
                        println!("{kind:?} x{n} {label}: skipped (this CPU lacks the feature)");
                        continue;
                    }
                    let t = match mode {
                        Some(m) => time_plain(m, kind, &rows, nb, &acts, n, reps, rounds),
                        None => {
                            let f = fl.unwrap();
                            match n {
                                1 => time_repacked::<1>(kind, f, &groups, nb, &acts, reps, rounds),
                                4 => time_repacked::<4>(kind, f, &groups, nb, &acts, reps, rounds),
                                _ => time_repacked::<8>(kind, f, &groups, nb, &acts, reps, rounds),
                            }
                        }
                    };
                    if label == "plain sdot" {
                        base_dp = Some(t);
                    }
                    let ratio = base_dp.map(|b| format!("{:.2}x of plain sdot", b / t)).unwrap_or_default();
                    println!("{kind:?} x{n} {label}: {:.2} Gmac/s {ratio}{}", macs / t / 1e9, if arm { "" } else { "  [EMULATED, not speed]" });
                }
                // a69: the plain kernel with one decode per batch (what a core without i8mm runs in the prompt), and the plain decode of a repacked tensor
                if cpu_can(Some(ArmFlavor::Sdot)) && (n > 1 || matches!(kind, ArmKind::Q8_0 | ArmKind::Q6K)) {
                    let (label, t) = match n {
                        1 => ("plain decode a69", time_batch::<1>(kind, &rows, nb, &acts, reps, rounds)),
                        4 => ("batched sdot a69", time_batch::<4>(kind, &rows, nb, &acts, reps, rounds)),
                        _ => ("batched sdot a69", time_batch::<8>(kind, &rows, nb, &acts, reps, rounds)),
                    };
                    let ratio = base_dp.map(|b| format!("{:.2}x of plain sdot", b / t)).unwrap_or_default();
                    println!("{kind:?} x{n} {label}: {:.2} Gmac/s {ratio}{}", macs / t / 1e9, if arm { "" } else { "  [EMULATED, not speed]" });
                }
                if kind == ArmKind::Q5_0 && cpu_can(Some(ArmFlavor::Sdot)) {
                    let t = time_previous_q5_0(&rows, nb, &acts, n, reps, rounds);
                    let ratio = base_dp.map(|b| format!("{:.2}x of plain sdot", b / t)).unwrap_or_default();
                    println!("{kind:?} x{n} plain sdot, decode before P19: {:.2} Gmac/s {ratio}{}", macs / t / 1e9, if arm { "" } else { "  [EMULATED, not speed]" });
                }
            }
        }
    }

    /// The emulated instructions follow the ARM definitions (small cases worked by hand). Off ARM64 only: on ARM the real
    /// intrinsics take vector types, the emulator takes arrays.
    #[cfg(not(target_arch = "aarch64"))]
    #[test]
    fn emulated_instructions_by_hand() {
        use super::super::neon_emu::*;
        // smmla: a = rows [1..8] and [-1..-8]; b = rows [1;8] and [2;8]
        let a: [i8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8];
        let b: [i8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2];
        // [a0.b0, a0.b1, a1.b0, a1.b1] = [36, 72, -36, -72]
        assert_eq!(vmmlaq_s32([0; 4], a, b), [36, 72, -36, -72]);
        assert_eq!(vmmlaq_s32([1, 2, 3, 4], a, b), [37, 74, -33, -68]);
        // the operand order matters (a transposed emulation would give [36, -36, 72, -72])
        assert_ne!(vmmlaq_s32([0; 4], a, b), [36, -36, 72, -72]);
        // extremes: 8 * (-128 * -128)
        assert_eq!(vmmlaq_s32([0; 4], [-128; 16], [-128; 16]), [131072; 4]);
        assert_eq!(vzip1_s8([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]), [0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(vzip2_s8([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]), [4, 4, 5, 5, 6, 6, 7, 7]);
        assert_eq!(vmovl_s8([-1, 2, -3, 4, -5, 6, -7, 8]), [-1, 2, -3, 4, -5, 6, -7, 8]);
        assert_eq!(vmovl_s16(vget_low_s16([-1, 2, -3, 4, 5, 6, 7, 8])), [-1, 2, -3, 4]);
        assert_eq!(vmovl_high_s16([-1, 2, -3, 4, 5, -6, 7, -8]), [5, -6, 7, -8]);
        assert_eq!(vpaddq_s32([1, 2, 3, 4], [10, 20, 30, 40]), [3, 7, 30, 70]);
        assert_eq!(vuzp1q_s32([1, 2, 3, 4], [10, 20, 30, 40]), [1, 3, 10, 30]);
        assert_eq!(vuzp2q_s32([1, 2, 3, 4], [10, 20, 30, 40]), [2, 4, 20, 40]);
        assert_eq!(vmlaq_s32([1, 1, 1, 1], [1, 2, 3, 4], [5, 6, 7, 8]), [6, 13, 22, 33]);
        assert_eq!(vcombine_s8([1; 8], [2; 8])[7..9], [1, 2]);
        let v = [1.5f32, 2.5, -3.5, 4.5];
        assert_eq!(vmulq_n_f32(v, 2.0), [3.0, 5.0, -7.0, 9.0]);
        assert_eq!(vsubq_f32(vaddq_f32(v, v), v), v);
        let mut buf = [0f32; 5];
        unsafe {
            vst1q_f32(buf.as_mut_ptr().add(1), v);
            assert_eq!(vld1q_f32(buf.as_ptr().add(1)), v);
        }
        assert_eq!(buf[0], 0.0);
    }
}
