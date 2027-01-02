//! ARM64 (NEON) kernels of the repacked IQ layout of `repack_iq.rs` (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS), round a77.
//! Child module of `neon.rs` (same instruction set, same emulator off ARM64), beside `neon_ik.rs`, the plain kernels of the same formats.
//!
//! **What was and was not shown (read this first).** Nothing here ran on ARM hardware and nothing here was even compiled when it was
//! written (no compiler in the round). What the tests of `neon_repack_iq_tests.rs` are written to prove, on the development machine through
//! the emulator of `neon_emu.rs`: every kernel of this file gives the SAME BITS as the generic path (`dot_row_q_impl`, the reference of the
//! plain NEON kernels of `neon_ik.rs`), for 1, 4, 8 and 32 activations, with `sdot` and with `smmla`. The speed is NOT known: the layout is
//! OFF by default ([`DEFAULT_ON`]) until the CI measures it (`BURITI_ARM_REPACK_IQ=1` turns it on).
//!
//! ## The stored form: `IqForm { lanes64: true, uact: false }` ([`ARM_FORM`]), byte for byte the x86 layout of that form
//!
//! The repack (`repack_iq::repack_group_iq`), the sizes (`IqKind::bb_form`) and the planted-byte tests are shared with x86-64; only the
//! decode and the products are written again here. Why this form and not the default of x86-64 (`IqForm::NEW`):
//! * **No bias and no correction.** The x86 product is `maddubs` (unsigned x signed, saturating i16), which is why x86 biases the weight or
//!   the activation and carries a correction. `sdot` (`vdotq_s32`) multiplies SIGNED int8 by SIGNED int8 and adds four products into an
//!   int32 with no saturation, and `smmla` does the same for a 2 x 8 by 2 x 8 tile. So the weights stay signed, the activation is the int8
//!   of the `Act` as it is, nothing is subtracted, and the 32 bytes of correction per block of the `uact` form are not stored (`uact: false`
//!   never writes them: the ARM copy is 0.125 bit per weight smaller than the x86 one).
//! * **4 rows x 8 columns per 256-bit unit is 2 rows x 8 columns per 128-bit half.** A 16-byte vector that holds the 8 columns of a step
//!   (a chunk of 32 columns is 4 steps) of the rows `2rp` and `2rp + 1` (`rp` = the row pair, 0..4) is at once the operand `sdot` wants
//!   (with the 8 activation bytes repeated in both halves the four int32 lanes are row `2rp` columns 0..4, row `2rp` columns 4..8, row
//!   `2rp + 1` columns 0..4, row `2rp + 1` columns 4..8) and the operand `smmla` wants (a 2 x 8 matrix; against 8 bytes of two activations
//!   the result is `[r.a, r.b, r+1.a, r+1.b]`). It is the shape of the repacked Q4_K kernel of `neon_repack.rs`, which the CI ran on both
//!   ARM machines. For IQ4_XS the two halves of the 256-bit unit `qs[t][half]` are read with two 16-byte loads; for IQ3 the four index
//!   bytes at `16s + 4rp` are, in order, (row `2rp`, piece `2s`), (row `2rp`, piece `2s + 1`), (row `2rp + 1`, piece `2s`), (row `2rp + 1`,
//!   piece `2s + 1`): the four 32-bit grid words of the vector in lane order; the records of IQ2 and IQ1 are the same bytes in every form
//!   (one 64-bit grid word = the 8 weights of one row).
//! * The per-row values (`d`) are stored in the lane order `PERM` = 0 1 4 5 2 3 6 7 in this form. The kernel keeps its float accumulators
//!   in that order (lanes 0..4 = the row pairs 0 and 2, lanes 4..8 = the row pairs 1 and 3) and writes the result in row order once, at
//!   the end.
//!
//! ## The products, the scales and the float step
//!
//! Per chunk the weights are decoded ONCE into 16 vectors (`[step][row pair]`) and used for every activation of the call (1, 4, 8 or 32).
//! `sdot`: 16 instructions per (chunk, activation) = 256 products. `smmla` (CPUs with i8mm, an even number of activations): 16 instructions
//! per (chunk, PAIR of activations) = 512 products; with one activation, or an odd number, the `sdot` kernel runs. The scale of a group
//! multiplies the int32 sum of the group (`vmlaq_s32`): folding it into the weights would need `|w * scale| <= 127` and no format has it
//! (IQ1: 9 x 15 = 135; IQ2: 43 x 31; IQ3_S: 15 x 31; IQ3_XXS: 62 x 31; IQ4_XS: 127 x 32). Bounds of the integers: a lane of a group sum is at
//! most 32 columns x 127 x 127 = 516128, times a scale of at most 32 in magnitude is 1.7e7, over the 8 chunks of a block 1.3e8: nothing wraps,
//! so the sum per (block, row, activation) is the exact integer, the one the x86 kernels and the plain kernels compute.
//! The float step is `acc + dx * (d * sum)` per (row, activation) over the blocks in order, with separate `vmulq_f32` and `vaddq_f32`
//! (never `vfmaq_f32`): the operations of `repack_iq::x86::float_step` and of `neon_ik::dot_g`, so repacked == plain bit for bit.
//!
//! ## A CPU without dotprod, and the switches
//!
//! No repack on a CPU without dotprod (or with `BURITI_NEON_MODE=legacy`): the plain `vmull` kernels of `neon_ik.rs` stay. A `vmull_s8` +
//! `vpadalq_s16` product costs three instructions per 16 products, such CPUs are the ones with the least memory (the copy is 3% to 24%
//! larger than the file bytes), and no CI machine could measure it.
//! `BURITI_ARM_REPACK_IQ=1` turns the layout on while [`DEFAULT_ON`] is false (`=0` turns it off once it is true); `BURITI_NO_REPACK_IQ=1`,
//! `BURITI_NO_REPACK`, `BURITI_FLOAT_ACT`, `BURITI_FORCE_GENERIC=1` and `BURITI_NEON_MODE=legacy` keep the plain layout;
//! `BURITI_NEON_MODE=dotprod` caps the kernels at `sdot` on a CPU with i8mm. Environment only, read once per process. At the first use of
//! a format its kernel is compared with the generic path on a small matrix (1, 4, 8 and 32 activations): `smmla` first where allowed,
//! then `sdot`; a format that fails both keeps the plain layout.

use super::*;

use crate::native::ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL};
use crate::native::repack::ArmFlavor;
use crate::native::repack_iq::{kind_of, repack_group_iq, synthetic_rows, IqForm, IqKind, K_1M, K_1S, K_2S, K_2XS, K_2XXS, K_3S, K_3XXS, K_4XS};

/// Is the repacked IQ layout used on ARM64 when nothing says otherwise? OFF until the CI measures it (the project turns an ARM path on
/// only after a measurement there); the lead flips this one line. `BURITI_ARM_REPACK_IQ=1` turns it on meanwhile.
pub const DEFAULT_ON: bool = false;

/// The stored form the ARM64 kernels read (see the module text): 4 rows x 8 columns per 256-bit unit, signed weights, no correction.
pub const ARM_FORM: IqForm = IqForm { lanes64: true, uact: false };

/// Lane order of the per-row values of [`ARM_FORM`] (`repack_iq::PERM`): lane `L` holds row `PERM[L]` (its own inverse).
const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

// Test hook (tests only): a deliberately planted defect, to prove that the tests fail on it. Compiles to `false` in the program.
// Two ways to switch one on: the thread-local (the planted-defect test) or `BURITI_PLANT_A77_IQN=<n>` for a whole test run (the lead runs
// each plant from the built test executable; table in tools/plants.js).
#[cfg(test)]
thread_local! {
    static IQN_PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn env_plant() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A77_IQN").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0))
}
#[inline(always)]
fn plant_iqn(_n: u32) -> bool {
    #[cfg(test)]
    {
        IQN_PLANT.with(|c| c.get() == _n) || env_plant() == _n
    }
    #[cfg(not(test))]
    false
}

// =====================================================================================================================
// Small vector helpers (the ones of `neon_repack.rs` and `neon_ik.rs`, which are private there)
// =====================================================================================================================

/// `smmla`: acc (2x2 int32, row-major) += a (2x8 int8) * b^T (b is 2x8 too). On ARM64 an inline-assembly wrapper (the `vmmlaq_s32`
/// intrinsic is not stable); off ARM64 the emulation of `neon_emu.rs`. The same wrapper as in `neon_repack.rs`.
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

/// 8 activation bytes repeated in both halves (the `sdot` operand for a vector of two rows x 8 columns).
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

/// The 8 row values at `p` (one int8 per row, row order) as four vectors, one per row pair: vector `rp` = [v(2rp), v(2rp), v(2rp+1),
/// v(2rp+1)] as int32: the lane form of the `sdot` and of the `smmla` accumulators of the row pair `rp`.
#[inline(always)]
unsafe fn dup4(p: *const i8) -> [int32x4_t; 4] {
    let v = vld1_s8(p);
    let w1 = vmovl_s8(vzip1_s8(v, v));
    let w2 = vmovl_s8(vzip2_s8(v, v));
    [vmovl_s16(vget_low_s16(w1)), vmovl_high_s16(w1), vmovl_s16(vget_low_s16(w2)), vmovl_high_s16(w2)]
}

/// Four 32-bit grid words (little endian, as the scalar decode reads them) as 16 bytes: lanes 0..4 from `g[0]`, 4..8 from `g[1]`, ...
#[inline(always)]
unsafe fn ld32(g: &[u32; 4]) -> uint8x16_t {
    let mut b = [0u8; 16];
    for (j, v) in g.iter().enumerate() {
        b[4 * j..4 * j + 4].copy_from_slice(&v.to_le_bytes());
    }
    vld1q_u8(b.as_ptr())
}

/// Two 64-bit grid words as 16 bytes: lanes 0..8 from `g[0]` (the 8 weights of one row), 8..16 from `g[1]`.
#[inline(always)]
unsafe fn ld64(g: &[u64; 2]) -> uint8x16_t {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&g[0].to_le_bytes());
    b[8..].copy_from_slice(&g[1].to_le_bytes());
    vld1q_u8(b.as_ptr())
}

/// Lane i tests bit i % 8 (the first 8 lanes are the bits of the sign byte of the first row, the last 8 those of the second row).
static SIGN_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Applies the sign bytes of two rows to their 2 x 8 grid values: bit j of `s0` negates lane j, bit j of `s1` lane 8 + j. The mask `m` is
/// 0xFF where negative, and `(g ^ m) - m` is `-g` there and `g` elsewhere (wrapping, like the scalar decode and `neon_ik::signed`).
#[inline(always)]
unsafe fn signed(g: uint8x16_t, s0: u8, s1: u8) -> int8x16_t {
    let m = vtstq_u8(vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1)), vld1q_u8(SIGN_BITS.as_ptr()));
    vsubq_s8(vreinterpretq_s8_u8(veorq_u8(g, m)), vreinterpretq_s8_u8(m))
}

#[inline(always)]
fn u16_of(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes([b[i], b[i + 1]]) as usize
}

// =====================================================================================================================
// Decode of a chunk record (32 columns of 8 rows) of `ARM_FORM`
// =====================================================================================================================

/// The chunk record `rc` (`IqKind::rec` bytes, the form [`ARM_FORM`]) as signed int8 weights: `w[s][rp]` = the 8 columns of step `s`
/// (columns `8s .. 8s + 8` of the chunk) of the rows `2rp` (lanes 0..8) and `2rp + 1` (lanes 8..16). The offsets are the ones
/// `repack_iq::put_chunk` writes with `l64` = true (see the layout in the module text of `repack_iq.rs`); the decoding rules are the ones
/// of `neon_ik::decode_block` and `repack_iq::weights_of`.
#[inline(always)]
unsafe fn decode_chunk<const K: u8>(rc: &[u8]) -> [[int8x16_t; 4]; 4] {
    let mut w = [[vdupq_n_s8(0); 4]; 4];
    match K {
        K_3S | K_3XXS => {
            // idx [step][half][row in the half][piece 0..2] = 4 bytes per row pair at 16s + 4rp; IQ3_S: qh [row] at 64 (bit p = bit 8 of
            // the index of piece p); signs [step][row] at 72 (IQ3_S) or 64 (IQ3_XXS, already the 8-bit sign byte)
            let sgo = if K == K_3S { 72 } else { 64 };
            for s in 0..4 {
                for rp in 0..4 {
                    let (r0, r1) = (2 * rp, 2 * rp + 1);
                    let o = 16 * s + 4 * rp;
                    let mut ix = [rc[o] as usize, rc[o + 1] as usize, rc[o + 2] as usize, rc[o + 3] as usize];
                    let g: [u32; 4] = if K == K_3S {
                        let (h0, h1) = (rc[64 + r0] as usize, rc[64 + r1] as usize);
                        ix[0] |= ((h0 >> (2 * s)) & 1) << 8;
                        ix[1] |= ((h0 >> (2 * s + 1)) & 1) << 8;
                        ix[2] |= ((h1 >> (2 * s)) & 1) << 8;
                        ix[3] |= ((h1 >> (2 * s + 1)) & 1) << 8;
                        [IQ3S_GRID[ix[0]], IQ3S_GRID[ix[1]], IQ3S_GRID[ix[2]], IQ3S_GRID[ix[3]]]
                    } else {
                        [IQ3XXS_GRID[ix[0]], IQ3XXS_GRID[ix[1]], IQ3XXS_GRID[ix[2]], IQ3XXS_GRID[ix[3]]]
                    };
                    w[s][rp] = signed(ld32(&g), rc[sgo + 8 * s + r0], rc[sgo + 8 * s + r1]);
                }
            }
        }
        K_2XXS | K_2XS | K_2S => {
            // idx [l][row] (low 8 bits) at 0; IQ2_XS / IQ2_S: qh [row] at 32 (two bits per l; IQ2_XS uses one); signs [l][row] at 32
            // (IQ2_XXS) or 40. One 64-bit grid word is the 8 weights of step l of one row.
            let sgo = if K == K_2XXS { 32 } else { 40 };
            for l in 0..4 {
                for rp in 0..4 {
                    let (r0, r1) = (2 * rp, 2 * rp + 1);
                    let (mut i0, mut i1) = (rc[8 * l + r0] as usize, rc[8 * l + r1] as usize);
                    if K != K_2XXS {
                        i0 |= ((rc[32 + r0] as usize >> (2 * l)) & 3) << 8;
                        i1 |= ((rc[32 + r1] as usize >> (2 * l)) & 3) << 8;
                    }
                    let g: [u64; 2] = if K == K_2XXS {
                        [IQ2XXS_GRID[i0], IQ2XXS_GRID[i1]]
                    } else if K == K_2XS {
                        // the repack writes one high bit per index (9-bit indices); the mask keeps a damaged byte inside the table
                        [IQ2XS_GRID[i0 & 511], IQ2XS_GRID[i1 & 511]]
                    } else {
                        [IQ2S_GRID[i0], IQ2S_GRID[i1]]
                    };
                    w[l][rp] = signed(ld64(&g), rc[sgo + 8 * l + r0], rc[sgo + 8 * l + r1]);
                }
            }
        }
        K_1S | K_1M => {
            // idx [l][row] (low 8 bits) at 0; qh [row] as the u16 of the file at 32: IQ1_S three high bits per l and the delta sign in bit
            // 15; IQ1_M four bits per l (three high bits, then the delta sign). weight = 8 * grid + delta, grid in {-1, 0, 1}.
            for l in 0..4 {
                for rp in 0..4 {
                    let (r0, r1) = (2 * rp, 2 * rp + 1);
                    let (h0, h1) = (u16_of(rc, 32 + 2 * r0), u16_of(rc, 32 + 2 * r1));
                    let part = |h: usize| -> (usize, bool) {
                        if K == K_1S {
                            ((h >> (3 * l)) & 7, h & 0x8000 != 0)
                        } else {
                            ((h >> (4 * l)) & 7, (h >> (4 * l + 3)) & 1 != 0)
                        }
                    };
                    let ((hi0, n0), (hi1, n1)) = (part(h0), part(h1));
                    let g: [u64; 2] = [IQ1S_GRID[rc[8 * l + r0] as usize | (hi0 << 8)], IQ1S_GRID[rc[8 * l + r1] as usize | (hi1 << 8)]];
                    let delta = vcombine_s8(vdup_n_s8(if n0 { -1 } else { 1 }), vdup_n_s8(if n1 { -1 } else { 1 }));
                    w[l][rp] = vaddq_s8(vshlq_n_s8::<3>(vreinterpretq_s8_u8(ld64(&g))), delta);
                }
            }
        }
        _ => {
            // IQ4_XS: qs [t 0..2][half][row in the half][8 bytes] = 16 bytes per row pair at 64t + 16rp: the bytes 8t .. 8t + 8 of the 16
            // nibble bytes of the chunk of the rows 2rp and 2rp + 1; the low nibbles are step t, the high nibbles step t + 2
            let (table, m4) = (vld1q_s8(KVALUES_IQ4NL.as_ptr()), vdupq_n_u8(0x0F));
            for t in 0..2 {
                for rp in 0..4 {
                    let q = vld1q_u8(rc[64 * t + 16 * rp..64 * t + 16 * rp + 16].as_ptr());
                    w[t][rp] = vqtbl1q_s8(table, vandq_u8(q, m4));
                    w[t + 2][rp] = vqtbl1q_s8(table, vshrq_n_u8::<4>(q));
                }
            }
        }
    }
    w
}

// =====================================================================================================================
// The kernel
// =====================================================================================================================

/// The sums of the 4 rows of the lanes `4q .. 4q + 4` of the order `PERM` (the row pairs `q` and `q + 2`) of activation `k`.
/// `sdot` accumulators hold [row r: columns 0..4, row r: columns 4..8, row r+1: columns 0..4, row r+1: columns 4..8]: add the pairs
/// (`addp`). `smmla` accumulators of the activation pair (a, b) hold [r.a, r.b, r+1.a, r+1.b]: the even or the odd lanes (`uzp`).
#[inline(always)]
unsafe fn totals<const MM: bool, const N: usize>(isum: &[[int32x4_t; 4]; N], k: usize, q: usize, p6: bool) -> int32x4_t {
    if MM {
        let (lo, hi) = (isum[k / 2][q], isum[k / 2][q + 2]);
        // planted defect 6: the second activation of a pair takes the sums of the first
        if k % 2 == 0 || p6 {
            vuzp1q_s32(lo, hi)
        } else {
            vuzp2q_s32(lo, hi)
        }
    } else {
        vpaddq_s32(isum[k][q], isum[k][q + 2])
    }
}

/// 8 rows (`nb` blocks of kind `K` in the form [`ARM_FORM`] at `w`) times `N` activations; `out[k][r]` = row `r` times activation `k`.
/// `MM` = `smmla` (`N` even) instead of `sdot`. Every activation gets the same bits whatever `N` and `MM` are.
///
/// # Safety
/// The CPU must have dotprod (and i8mm when `MM`), or the instructions are emulated (tests off ARM64); `w` must point to `nb` blocks of
/// `kind_of(K).bb()` bytes; every activation must have at least `nb` blocks of `q` (256 each) and `d` (checked by `gemm`).
#[inline(always)]
unsafe fn gemm_g<const MM: bool, const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    assert!(!MM || N % 2 == 0);
    let kk = kind_of(K);
    let (bb, ng, rec, data_off) = (kk.bb(), kk.ng(), kk.rec(), kk.data_off());
    // planted defects (read once per call; all false in the program)
    let (p1, p2, p3, p6, p7) = (plant_iqn(1), plant_iqn(2), plant_iqn(3), plant_iqn(6), plant_iqn(7));
    let p4 = N == 8 && plant_iqn(4);
    let p8 = N == 32 && plant_iqn(8);
    // planted defect 4: slot k of the pass of 8 reads the int8 values of the activation of slot k + 1 (and keeps its own scale)
    let qp: [*const i8; N] = std::array::from_fn(|k| a[if p4 { (k + 1) % N } else { k }].q.as_ptr());
    let zero = vdupq_n_s32(0);
    // float accumulators in the lane order PERM: [0] = rows 0 1 4 5, [1] = rows 2 3 6 7
    let mut facc = [[vdupq_n_f32(0.0); 2]; N];
    for i in 0..nb {
        let blk = w.add(i * bb);
        let dv = [vld1q_f32(blk as *const f32), vld1q_f32(blk.add(16) as *const f32)];
        let scb = blk.add(32) as *const i8;
        let data = blk.add(data_off);
        // [activation (sdot) or activation pair (smmla)][row pair]
        let mut isum = [[zero; 4]; N];
        for c in 0..8usize {
            let mut wv = decode_chunk::<K>(std::slice::from_raw_parts(data.add(c * rec), rec));
            if p1 {
                // planted defect 1: the second 128-bit half of every 256-bit unit reads the weights of the first half
                for s in 0..4 {
                    wv[s][1] = wv[s][0];
                    wv[s][3] = wv[s][2];
                }
            }
            // the scale groups of the two halves of 16 columns of the chunk (the same group when the format has one scale per chunk)
            let (ga, gb) = if ng == 8 { (c, c) } else { (2 * c, 2 * c + 1) };
            // planted defect 2: the scale of the neighbour group
            let ga = if p2 { ga ^ 1 } else { ga };
            let sa = dup4(scb.add(ga * 8));
            let sb = if ng == 8 { sa } else { dup4(scb.add(gb * 8)) };
            // planted defect 8: the pass of 32 activations reads the activation one column ahead (not in the last chunk: the read stays inside)
            let base = i * 256 + 32 * c + if p8 && c < 7 { 1 } else { 0 };
            if MM {
                for pk in 0..N / 2 {
                    let (xa, xb) = (qp[2 * pk].add(base), qp[2 * pk + 1].add(base));
                    let x = [pair8(xa, xb), pair8(xa.add(8), xb.add(8)), pair8(xa.add(16), xb.add(16)), pair8(xa.add(24), xb.add(24))];
                    for rp in 0..4 {
                        let lo = mmla(mmla(zero, wv[0][rp], x[0]), wv[1][rp], x[1]);
                        if ng == 8 {
                            let all = mmla(mmla(lo, wv[2][rp], x[2]), wv[3][rp], x[3]);
                            isum[pk][rp] = vmlaq_s32(isum[pk][rp], all, sa[rp]);
                        } else {
                            let hi = mmla(mmla(zero, wv[2][rp], x[2]), wv[3][rp], x[3]);
                            isum[pk][rp] = vmlaq_s32(vmlaq_s32(isum[pk][rp], lo, sa[rp]), hi, sb[rp]);
                        }
                    }
                }
            } else {
                for k in 0..N {
                    let xk = qp[k].add(base);
                    let x = [dup8(xk), dup8(xk.add(8)), dup8(xk.add(16)), dup8(xk.add(24))];
                    for rp in 0..4 {
                        let lo = vdotq_s32(vdotq_s32(zero, wv[0][rp], x[0]), wv[1][rp], x[1]);
                        if ng == 8 {
                            let all = vdotq_s32(vdotq_s32(lo, wv[2][rp], x[2]), wv[3][rp], x[3]);
                            isum[k][rp] = vmlaq_s32(isum[k][rp], all, sa[rp]);
                        } else {
                            let hi = vdotq_s32(vdotq_s32(zero, wv[2][rp], x[2]), wv[3][rp], x[3]);
                            isum[k][rp] = vmlaq_s32(vmlaq_s32(isum[k][rp], lo, sa[rp]), hi, sb[rp]);
                        }
                    }
                }
            }
        }
        // the float step of the block, the operations of `repack_iq::x86::float_step`: acc + dx * (d * sum), separate multiplications
        for k in 0..N {
            let dx = vdupq_n_f32(a[k].d[i]);
            for q in 0..2 {
                let t = vmulq_f32(dv[q], vcvtq_f32_s32(totals::<MM, N>(&isum, k, q, p6)));
                // planted defect 3: a fused multiply-add (one rounding instead of two)
                facc[k][q] = if p3 { vfmaq_f32(facc[k][q], dx, t) } else { vaddq_f32(facc[k][q], vmulq_f32(dx, t)) };
            }
        }
    }
    for k in 0..N {
        let mut lanes = [0f32; 8];
        vst1q_f32(lanes.as_mut_ptr(), facc[k][0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), facc[k][1]);
        for l in 0..8 {
            // back to row order; planted defect 7 leaves the lane order of the sums
            out[k][if p7 { l } else { PERM[l] }] = lanes[l];
        }
    }
}

// Entry points: `_dp` needs the `dotprod` feature, `_mm` needs `i8mm` (and dotprod). Calling one is sound only after the CPU check.
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn gemm_dp<const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_g::<false, K, N>(w, nb, a, out)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod,i8mm"))]
unsafe fn gemm_mm<const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    gemm_g::<true, K, N>(w, nb, a, out)
}

/// Group of 8 rows (`w` = its `nb` blocks of `kind`, repacked in the form [`ARM_FORM`]) times `N` activations (1, 4, 8 or the wide pass of
/// 32; any `N` works); `out[k][r]` = row `r` times activation `k`. Each activation gets the same bits whatever `N` and the flavor are.
/// With `Mmla` and an odd (or single) `N` the `sdot` kernel runs instead.
/// The caller (a `Repacked`, or the self-test) guarantees that the CPU has the feature of `fl` (off ARM64 the instructions are emulated).
pub fn gemm<const N: usize>(kind: IqKind, fl: ArmFlavor, w: &[u8], nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
    assert!(w.len() >= nb * kind.bb_form(ARM_FORM), "repacked IQ group too short");
    for x in a.iter() {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb, "activation too short");
    }
    let mm = fl == ArmFlavor::Mmla && N >= 2 && N % 2 == 0;
    macro_rules! go {
        ($k:ident) => {
            if mm {
                gemm_mm::<$k, N>(w.as_ptr(), nb, a, out)
            } else {
                gemm_dp::<$k, N>(w.as_ptr(), nb, a, out)
            }
        };
    }
    // SAFETY: see the doc comment; the pointer covers `nb` blocks and the activations have `nb` blocks (both checked above).
    unsafe {
        match kind {
            IqKind::Iq1S => go!(K_1S),
            IqKind::Iq1M => go!(K_1M),
            IqKind::Iq2Xxs => go!(K_2XXS),
            IqKind::Iq2Xs => go!(K_2XS),
            IqKind::Iq2S => go!(K_2S),
            IqKind::Iq3Xxs => go!(K_3XXS),
            IqKind::Iq3S => go!(K_3S),
            IqKind::Iq4Xs => go!(K_4XS),
        }
    }
}

// =====================================================================================================================
// Self-test (shared with the tests): the repacked kernels against the generic path
// =====================================================================================================================

/// 8 source rows (`data` = the original layout, contiguous, `nb` blocks each) repacked into one group of the form [`ARM_FORM`].
pub fn pack_group(kind: IqKind, data: &[u8], nb: usize) -> Vec<u8> {
    let rb = nb * kind.src_block();
    assert!(data.len() >= 8 * rb, "8 rows of {nb} blocks needed");
    let rows: [&[u8]; 8] = std::array::from_fn(|r| &data[r * rb..(r + 1) * rb]);
    let mut w = vec![0u8; nb * kind.bb_form(ARM_FORM)];
    repack_group_iq(kind, ARM_FORM, rows, nb, &mut w);
    w
}

/// The products of the group `w` with the activations `acts`, `n` at a time (1, 2, 4, 8 or 32; the tail that does not fill a pass goes one
/// at a time). One `[f32; 8]` (the 8 rows) per activation.
pub fn products(kind: IqKind, fl: ArmFlavor, w: &[u8], nb: usize, acts: &[&Act], n: usize) -> Vec<[f32; 8]> {
    fn pass<const N: usize>(kind: IqKind, fl: ArmFlavor, w: &[u8], nb: usize, acts: &[&Act], res: &mut Vec<[f32; 8]>) {
        let a: [&Act; N] = std::array::from_fn(|k| acts[k]);
        let mut o = [[0f32; 8]; N];
        gemm::<N>(kind, fl, w, nb, &a, &mut o);
        res.extend(o);
    }
    let mut res: Vec<[f32; 8]> = Vec::with_capacity(acts.len());
    let mut i = 0;
    while i < acts.len() {
        let left = &acts[i..];
        let step = if left.len() >= n { n } else { 1 };
        match step {
            32 => pass::<32>(kind, fl, w, nb, left, &mut res),
            8 => pass::<8>(kind, fl, w, nb, left, &mut res),
            4 => pass::<4>(kind, fl, w, nb, left, &mut res),
            2 => pass::<2>(kind, fl, w, nb, left, &mut res),
            1 => pass::<1>(kind, fl, w, nb, left, &mut res),
            other => panic!("no pass of {other} activations"),
        }
        i += step;
    }
    res
}

/// Do the repacked kernels (flavor `fl`) give, bit for bit, what the generic path gives for every (row, activation) of the 8 rows `data`
/// (original layout, `nb` blocks each), for every pass size in `ns`? `tamper` is applied to every result of the repacked kernels.
pub fn matches_plain(kind: IqKind, fl: ArmFlavor, data: &[u8], nb: usize, acts: &[Act], ns: &[usize], tamper: &impl Fn(f32) -> f32) -> bool {
    let (dtype, rb) = (kind.dtype(), nb * kind.src_block());
    let w = pack_group(kind, data, nb);
    let refs: Vec<&Act> = acts.iter().collect();
    let want: Vec<[f32; 8]> = acts.iter().map(|a| std::array::from_fn(|r| super::neon_ik::oracle(dtype, &data[r * rb..(r + 1) * rb], a))).collect();
    for &n in ns {
        let got = products(kind, fl, &w, nb, &refs, n);
        for (g, wt) in got.iter().zip(want.iter()) {
            for r in 0..8 {
                if !wt[r].is_finite() || tamper(g[r]).to_bits() != wt[r].to_bits() {
                    return false;
                }
            }
        }
    }
    true
}

/// `n` quantized activations of `nb` blocks for the self-test (`None` when the activations are not int8 in this process: `BURITI_FLOAT_ACT`).
fn sample_acts(dtype: Dtype, nb: usize, n: usize, seed: u64) -> Option<Vec<Act>> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            let x: Vec<f32> = (0..nb * 256)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s % 20001) as f32 / 10000.0 - 1.0) * 1.7
                })
                .collect();
            Act::new(dtype, &x)
        })
        .collect()
}

/// The self-test of one format in one flavor: on two small synthetic matrices the passes of 1, 4, 8 and 32 activations must equal the
/// generic path BIT FOR BIT. Run once at the first use of the format on ARM64; a failure keeps the plain layout for that format.
pub fn self_test(kind: IqKind, fl: ArmFlavor) -> bool {
    self_test_with(kind, fl, &|v| v)
}

/// [`self_test`] with `tamper` applied to every result of the repacked kernels (tests only: a broken kernel must be refused).
pub fn self_test_with(kind: IqKind, fl: ArmFlavor, tamper: &impl Fn(f32) -> f32) -> bool {
    for (nb, seed) in [(1usize, 1u64), (2, 2)] {
        let data = synthetic_rows(kind, 8, nb, 0x5E1F_7E57 ^ (kind as u64) ^ (seed << 32));
        let Some(acts) = sample_acts(kind.dtype(), nb, 32, seed ^ ((kind as u64) << 8)) else { return false };
        // planted defect 5: a comparison that failed is accepted
        if !matches_plain(kind, fl, &data, nb, &acts, &[1, 4, 8, 32], tamper) && !plant_iqn(5) {
            return false;
        }
    }
    true
}

// =====================================================================================================================
// Selection at run time: the default, the switches, the CPU features, the self-test and the fall back
// =====================================================================================================================

/// Pure: do the switches ask for the repacked IQ layout on ARM64? `arm_repack_iq` = the value of `BURITI_ARM_REPACK_IQ` (`1` on, `0` off,
/// anything else or unset: `default_on`); `off` = one of `BURITI_NO_REPACK_IQ=1`, `BURITI_NO_REPACK`, `BURITI_FLOAT_ACT` is set (they win).
pub fn wanted(default_on: bool, arm_repack_iq: Option<&str>, off: bool) -> bool {
    if off {
        return false;
    }
    match arm_repack_iq.map(|s| s.trim()) {
        Some("1") => true,
        Some("0") => false,
        _ => default_on,
    }
}

/// Does `BURITI_NEON_MODE` allow `smmla`? `dotprod` caps the kernels at `sdot` (to compare the two in CI on a CPU that has i8mm);
/// `legacy` means no repack at all (decided through `neon::active_mode`).
pub fn i8mm_allowed(v: Option<&str>) -> bool {
    !matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("dotprod") | Some("legacy"))
}

/// Pure decision of the flavor to TRY (the self-test of each format has the last word, see [`enabled`]). `neon_dotprod`: the NEON kernels
/// of `neon.rs` run in dotprod mode (CPU feature, their own self-tests, no `BURITI_NEON_MODE=legacy`, no `BURITI_FORCE_GENERIC`);
/// `i8mm_wanted`: the CPU has i8mm and the switch does not cap it. `None` = the plain layout (a CPU without dotprod never repacks).
pub fn choose_flavor(wanted: bool, neon_dotprod: bool, i8mm_wanted: bool) -> Option<ArmFlavor> {
    // planted defect 9: a CPU without dotprod (or the legacy mode) gets the repacked layout
    if !wanted || (!neon_dotprod && !plant_iqn(9)) {
        None
    } else if i8mm_wanted {
        Some(ArmFlavor::Mmla)
    } else {
        Some(ArmFlavor::Sdot)
    }
}

/// Pure: the flavor a format runs in after its self-tests. `try_fl` = [`choose_flavor`]; `ok(fl)` runs the self-test of the flavor (`smmla`
/// is tried first where allowed, then `sdot`). `None` = this format keeps the plain layout.
pub fn settle(try_fl: Option<ArmFlavor>, mut ok: impl FnMut(ArmFlavor) -> bool) -> Option<ArmFlavor> {
    match try_fl {
        Some(ArmFlavor::Mmla) if ok(ArmFlavor::Mmla) => Some(ArmFlavor::Mmla),
        Some(_) if ok(ArmFlavor::Sdot) => Some(ArmFlavor::Sdot),
        _ => None,
    }
}

/// The flavor the repacked IQ kernels try in this process, or `None` when the layout must not be used (switches, CPU). Decided once;
/// no self-test runs here. Always `None` off ARM64 (the tests call the kernels directly).
pub fn flavor() -> Option<ArmFlavor> {
    #[cfg(target_arch = "aarch64")]
    {
        static F: std::sync::OnceLock<Option<ArmFlavor>> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            let set = |n: &str| std::env::var_os(n).is_some_and(|v| v != "0" && !v.is_empty());
            let off = set("BURITI_NO_REPACK_IQ") || std::env::var_os("BURITI_NO_REPACK").is_some() || std::env::var_os("BURITI_FLOAT_ACT").is_some();
            let want = wanted(DEFAULT_ON, std::env::var("BURITI_ARM_REPACK_IQ").ok().as_deref(), off);
            if !want {
                return None; // the default while DEFAULT_ON is false: no line in the log, no self-test
            }
            let neon_dotprod = !crate::native::force_generic() && super::super::neon_ok() && active_mode() == Mode::Dotprod;
            let has_i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
            let i8mm_wanted = has_i8mm && i8mm_allowed(std::env::var("BURITI_NEON_MODE").ok().as_deref());
            let f = choose_flavor(want, neon_dotprod, i8mm_wanted);
            let why = match f {
                Some(ArmFlavor::Mmla) => "i8mm detected: smmla for an even number of activations, sdot for one",
                Some(ArmFlavor::Sdot) if has_i8mm => "i8mm not used (BURITI_NEON_MODE=dotprod)",
                Some(ArmFlavor::Sdot) => "no i8mm on this CPU, using sdot",
                None => "not used: the NEON kernels are not in dotprod mode (no dotprod, BURITI_NEON_MODE=legacy, BURITI_FORCE_GENERIC or a failed self-test)",
            };
            eprintln!("[native] ARM64 repacked IQ kernels: {} ({why}; each format is compared with the generic path at its first use)", match f { Some(ArmFlavor::Mmla) => "smmla", Some(ArmFlavor::Sdot) => "sdot", None => "off" });
            f
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

/// Will the layout be tried on this machine (switches and CPU; the self-test of each format is run by [`enabled`])? For the fit plan and
/// the decision of the loader (`repack_iq::can_run`).
pub fn can_run() -> bool {
    flavor().is_some()
}

/// The flavor the repacked layout of this format runs in, in this process: `None` = the format keeps the plain layout (switched off, the
/// CPU cannot run it, or its kernels failed the self-test). Decided once per format; always `None` off ARM64.
pub fn enabled(kind: IqKind) -> Option<ArmFlavor> {
    #[cfg(target_arch = "aarch64")]
    {
        static OK: [std::sync::OnceLock<Option<ArmFlavor>>; 8] = [
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
            std::sync::OnceLock::new(),
        ];
        *OK[kind as usize].get_or_init(|| {
            let try_fl = flavor();
            let got = settle(try_fl, |fl| self_test(kind, fl));
            match (try_fl, got) {
                (Some(_), None) => eprintln!("[native] warning: the ARM64 repacked IQ kernels failed the self-test for {:?}: this format keeps the plain layout", kind.dtype()),
                (Some(ArmFlavor::Mmla), Some(ArmFlavor::Sdot)) => eprintln!("[native] warning: the smmla kernel of the repacked {:?} failed the self-test, using sdot", kind.dtype()),
                _ => {}
            }
            got
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = kind;
        None
    }
}

#[cfg(test)]
#[path = "neon_repack_iq_tests.rs"]
mod tests;
