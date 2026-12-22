//! NEON (ARM64) kernels of the IQ formats that had none: IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M, for 1, 4 and 8
//! activations (IQ4_NL has its own kernel in `neon.rs`). Child module of `neon.rs` (same instruction set, same two integer modes:
//! `DP = false` is `vmull_s8` + `vpadalq_s16`, `DP = true` is `sdot`).
//!
//! Block layouts and decoding rules follow `ggml-quants.c` / `ggml-common.h` and the NEON dot products of `ggml-cpu/arch/arm/quants.c` of
//! llama.cpp (tag b13526), Copyright (c) 2023-2026 The ggml authors, MIT License (see `THIRD-PARTY-NOTICES.txt`).
//!
//! Shape of every kernel: the 256 weights of a block are decoded ONCE into 16 vectors of 16 int8 (`w[g]`, group `g` of 16 weights) and 16
//! integer scales (`sc[g]`); then, for each of the N activations, `sum = sum over g of sc[g] * dot16(w[g], x[g])`. The integer sum is exact
//! whatever the lane layout, and the float step is the one of the scalar kernel (`quant_ik::dot_scalar`: `acc += a.d * (d * sum)`; its
//! `- dmin * 0` term is `- 0.0`, which changes no float), so the result is BIT-IDENTICAL to the scalar path for every N and both modes.
//! How the instruction choices differ from llama.cpp: ggml keeps the grid lookups in `vld1q` of gathered words and multiplies the signs
//! with `vmulq_s8` by a +-1 table (`keven_signs`); here the signs come from the 7- or 8-bit sign byte by `vtstq_u8` against the bit mask,
//! then `(w ^ m) - m` (the scalar decode does the same), so no 128-entry sign table is needed and only five new intrinsics are emulated.
//!
//! Validation without ARM hardware: the emulator (`neon_emu.rs`) runs this logic in the tests against the scalar path, with hand-computed
//! blocks (`neon_ik_tests.rs`); `tools/verify-neon-aarch64` type-checks the module and its tests for aarch64; on a real ARM CPU
//! `iq_formats_ok()` self-tests the kernels at first use and a failure sends only these formats back to the generic path.

use super::*;

use crate::native::ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};

// Test hook (tests only): a deliberately planted defect, to prove that the tests fail on it. Compiles to `false` in the program.
// Two ways to switch one on: the thread-local (the planted-defect test of this file) or the environment variable
// `BURITI_PLANT_A38_NEONIK=<n>` (the lead runs each plant from the built test executable).
#[cfg(test)]
thread_local! {
    pub(super) static IQ_PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn env_plant() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A38_NEONIK").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
}
#[inline(always)]
pub(super) fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        IQ_PLANT.with(|c| c.get() == _n) || env_plant() == _n
    }
    #[cfg(not(test))]
    false
}

/// Planted routing defect (13): the batch route of IQ2_S is left out (the routing test must notice). Never true outside the tests.
pub fn route_planted(dtype: Dtype) -> bool {
    dtype == Dtype::IQ2S && plant(13)
}

const T_IQ4XS: u8 = Dtype::IQ4XS as u8;
const T_IQ3XXS: u8 = Dtype::IQ3XXS as u8;
const T_IQ3S: u8 = Dtype::IQ3S as u8;
const T_IQ2XXS: u8 = Dtype::IQ2XXS as u8;
const T_IQ2XS: u8 = Dtype::IQ2XS as u8;
const T_IQ2S: u8 = Dtype::IQ2S as u8;
const T_IQ1S: u8 = Dtype::IQ1S as u8;
const T_IQ1M: u8 = Dtype::IQ1M as u8;

/// The formats of this file (they share one self-test and one switch).
pub const IQ_FORMATS: [Dtype; 8] = [Dtype::IQ4XS, Dtype::IQ3XXS, Dtype::IQ3S, Dtype::IQ2XXS, Dtype::IQ2XS, Dtype::IQ2S, Dtype::IQ1S, Dtype::IQ1M];

pub fn is_iq_format(dtype: Dtype) -> bool {
    IQ_FORMATS.contains(&dtype)
}

/// Bytes per block (all of them hold 256 weights); checked against `Dtype::block` by a test.
const fn block_bytes(t: u8) -> usize {
    match t {
        T_IQ4XS => 136,
        T_IQ3XXS => 98,
        T_IQ3S => 110,
        T_IQ2XXS => 66,
        T_IQ2XS => 74,
        T_IQ2S => 82,
        T_IQ1S => 50,
        _ => 56,
    }
}

/// Lane i tests bit i % 8 (the first 8 lanes are the bits of one sign byte, the last 8 those of the next).
static SIGN_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

#[inline(always)]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

#[inline(always)]
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Two grid entries of 8 bytes (little endian, as the scalar decode reads them) in one vector: lanes 0..8 from `g0`, 8..16 from `g1`.
#[inline(always)]
unsafe fn gather8(g0: u64, g1: u64) -> uint8x16_t {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&g0.to_le_bytes());
    b[8..].copy_from_slice(&g1.to_le_bytes());
    vld1q_u8(b.as_ptr())
}

/// Applies the sign bytes to a vector of two groups of 8 grid values: bit j of `s0` negates lane j, bit j of `s1` lane 8 + j.
/// Mask `m` is 0xFF where negative, and `(w ^ m) - m` is `-w` there and `w` elsewhere (wrapping, like the scalar decode).
#[inline(always)]
unsafe fn signed(g: uint8x16_t, s0: u8, s1: u8) -> int8x16_t {
    let (s0, s1) = if plant(1) { (s1, s0) } else { (s0, s1) };
    let m = vtstq_u8(vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1)), vld1q_u8(SIGN_BITS.as_ptr()));
    vsubq_s8(vreinterpretq_s8_u8(veorq_u8(g, m)), vreinterpretq_s8_u8(m))
}

/// IQ1 weights: `8 * grid + delta` per lane (the grid bytes are -1, 0, 1 as int8).
#[inline(always)]
unsafe fn iq1_w(g0: u64, g1: u64, delta: int8x16_t) -> int8x16_t {
    vaddq_s8(vshlq_n_s8::<3>(vreinterpretq_s8_u8(gather8(g0, g1))), delta)
}

/// Decodes the 256 weights of a block into 16 vectors of 16 (group g = weights 16g..16g+16) and the 16 integer scales, and returns the
/// float factor of the block (`d`, with the format's constant factor applied exactly as the scalar `scales`).
#[inline(always)]
unsafe fn decode_block<const T: u8>(blk: &[u8], w: &mut [int8x16_t; 16], sc: &mut [i32; 16]) -> f32 {
    match T {
        T_IQ4XS => {
            let (table, m4) = (vld1q_s8(KVALUES_IQ4NL.as_ptr()), vdupq_n_u8(0x0F));
            let h = u16_at(blk, 2);
            for ib in 0..8 {
                let hi = if plant(2) { 0 } else { (((h >> (2 * ib)) & 3) as i32) << 4 };
                let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | hi;
                sc[2 * ib] = ls - 32;
                sc[2 * ib + 1] = ls - 32;
                // 16 bytes of nibbles: the low nibbles are weights 0..15 of the chunk, the high nibbles 16..31
                let q = vld1q_u8(blk.as_ptr().add(8 + 16 * ib));
                w[2 * ib] = vqtbl1q_s8(table, vandq_u8(q, m4));
                w[2 * ib + 1] = vqtbl1q_s8(table, vshrq_n_u8::<4>(q));
            }
            f16_at(blk, 0)
        }
        T_IQ3XXS => {
            for c in 0..8 {
                let aux = u32_at(blk, 66 + 4 * c);
                let s = 2 * (aux >> 28) as i32 + 1;
                sc[2 * c] = s;
                sc[2 * c + 1] = s;
                let q = &blk[2 + 8 * c..2 + 8 * c + 8];
                let mut gr = [0u64; 4];
                let mut sg = [0u8; 4];
                for l in 0..4 {
                    gr[l] = IQ3XXS_GRID[q[2 * l] as usize] as u64 | (IQ3XXS_GRID[q[2 * l + 1] as usize] as u64) << 32;
                    let sh = if plant(8) { 6 * l } else { 7 * l };
                    sg[l] = KSIGNS_IQ2XS[((aux >> sh) & 127) as usize];
                }
                w[2 * c] = signed(gather8(gr[0], gr[1]), sg[0], sg[1]);
                w[2 * c + 1] = signed(gather8(gr[2], gr[3]), sg[2], sg[3]);
            }
            f16_at(blk, 0) * 0.25
        }
        T_IQ3S => {
            for c in 0..8 {
                let s = 2 * ((blk[106 + c / 2] >> (4 * (c % 2))) & 0xF) as i32 + 1;
                sc[2 * c] = s;
                sc[2 * c + 1] = s;
                let h = blk[66 + c] as usize;
                let q = &blk[2 + 8 * c..2 + 8 * c + 8];
                let mut gr = [0u64; 4];
                let mut sg = [0u8; 4];
                for l in 0..4 {
                    let i1 = q[2 * l] as usize | (((h >> (2 * l)) & 1) << 8);
                    let i2 = q[2 * l + 1] as usize | (((h >> if plant(3) { 2 * l } else { 2 * l + 1 }) & 1) << 8);
                    gr[l] = IQ3S_GRID[i1] as u64 | (IQ3S_GRID[i2] as u64) << 32;
                    sg[l] = blk[74 + 4 * c + l];
                }
                w[2 * c] = signed(gather8(gr[0], gr[1]), sg[0], sg[1]);
                w[2 * c + 1] = signed(gather8(gr[2], gr[3]), sg[2], sg[3]);
            }
            f16_at(blk, 0)
        }
        T_IQ2XXS => {
            for c in 0..8 {
                let aux = u32_at(blk, 2 + 8 * c + 4);
                let s = 2 * (aux >> 28) as i32 + if plant(9) { 0 } else { 1 };
                sc[2 * c] = s;
                sc[2 * c + 1] = s;
                let mut gr = [0u64; 4];
                let mut sg = [0u8; 4];
                for l in 0..4 {
                    gr[l] = IQ2XXS_GRID[blk[2 + 8 * c + l] as usize];
                    sg[l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                }
                w[2 * c] = signed(gather8(gr[0], gr[1]), sg[0], sg[1]);
                w[2 * c + 1] = signed(gather8(gr[2], gr[3]), sg[2], sg[3]);
            }
            f16_at(blk, 0) * 0.125
        }
        T_IQ2XS => {
            for c in 0..8 {
                sc[2 * c] = 2 * (blk[66 + c] & 0xF) as i32 + 1;
                sc[2 * c + 1] = 2 * (blk[66 + c] >> 4) as i32 + 1;
                let mut gr = [0u64; 4];
                let mut sg = [0u8; 4];
                for l in 0..4 {
                    let v = u16_at(blk, 2 + 8 * c + 2 * l);
                    gr[l] = IQ2XS_GRID[(v & 511) as usize];
                    sg[l] = KSIGNS_IQ2XS[if plant(4) { ((v >> 8) & 127) as usize } else { (v >> 9) as usize }];
                }
                w[2 * c] = signed(gather8(gr[0], gr[1]), sg[0], sg[1]);
                w[2 * c + 1] = signed(gather8(gr[2], gr[3]), sg[2], sg[3]);
            }
            f16_at(blk, 0) * 0.125
        }
        T_IQ2S => {
            for c in 0..8 {
                sc[2 * c] = 2 * (blk[74 + c] & 0xF) as i32 + 1;
                sc[2 * c + 1] = 2 * (blk[74 + c] >> 4) as i32 + 1;
                let h = blk[66 + c] as usize;
                let mut gr = [0u64; 4];
                let mut sg = [0u8; 4];
                for l in 0..4 {
                    let i = blk[2 + 4 * c + l] as usize | (((h >> if plant(7) { 2 * l + 1 } else { 2 * l }) & 3) << 8);
                    gr[l] = IQ2S_GRID[i];
                    sg[l] = blk[34 + 4 * c + l];
                }
                w[2 * c] = signed(gather8(gr[0], gr[1]), sg[0], sg[1]);
                w[2 * c + 1] = signed(gather8(gr[2], gr[3]), sg[2], sg[3]);
            }
            f16_at(blk, 0) * 0.125
        }
        T_IQ1S => {
            for c in 0..8 {
                let h = u16_at(blk, 34 + 2 * c) as usize;
                let s = 2 * ((h >> 12) & 7) as i32 + 1;
                sc[2 * c] = s;
                sc[2 * c + 1] = s;
                let neg = (h & 0x8000 != 0) != plant(5);
                let dv = vdupq_n_s8(if neg { -1 } else { 1 });
                let mut gr = [0u64; 4];
                for l in 0..4 {
                    gr[l] = IQ1S_GRID[blk[2 + 4 * c + l] as usize | (((h >> (3 * l)) & 7) << 8)];
                }
                w[2 * c] = iq1_w(gr[0], gr[1], dv);
                w[2 * c + 1] = iq1_w(gr[2], gr[3], dv);
            }
            f16_at(blk, 0) * 0.125
        }
        T_IQ1M => {
            let sw: [u16; 4] = [u16_at(blk, 48), u16_at(blk, 50), u16_at(blk, 52), u16_at(blk, 54)];
            for c in 0..8 {
                let v = sw[c / 2] >> (6 * (if plant(11) { (c + 1) % 2 } else { c % 2 }));
                sc[2 * c] = 2 * (v & 7) as i32 + 1;
                sc[2 * c + 1] = 2 * ((v >> 3) & 7) as i32 + 1;
                let (h0, h1) = (blk[32 + 2 * c] as usize, blk[32 + 2 * c + 1] as usize);
                let q = &blk[4 * c..4 * c + 4];
                let idx = [
                    q[0] as usize | ((h0 & 7) << 8),
                    q[1] as usize | (((h0 >> 4) & 7) << 8),
                    q[2] as usize | ((h1 & 7) << 8),
                    q[3] as usize | (((h1 >> 4) & 7) << 8),
                ];
                let sgn = |neg: bool| -> i8 { if neg { -1 } else { 1 } };
                let d0 = sgn(h0 & 0x08 != 0);
                let d1 = sgn(if plant(6) { h0 & 0x08 != 0 } else { h0 & 0x80 != 0 });
                let d2 = sgn(h1 & 0x08 != 0);
                let d3 = sgn(h1 & 0x80 != 0);
                let (da, db) = (vcombine_s8(vdup_n_s8(d0), vdup_n_s8(d1)), vcombine_s8(vdup_n_s8(d2), vdup_n_s8(d3)));
                w[2 * c] = iq1_w(IQ1S_GRID[idx[0]], IQ1S_GRID[idx[1]], da);
                w[2 * c + 1] = iq1_w(IQ1S_GRID[idx[2]], IQ1S_GRID[idx[3]], db);
            }
            // the f16 scale hides in the top nibble of the four scale words (low nibble first)
            let bits = (sw[0] >> 12) | ((sw[1] >> 8) & 0x00F0) | ((sw[2] >> 4) & 0x0F00) | (sw[3] & 0xF000);
            crate::native::quant::f16_to_f32(bits) * 0.125
        }
        _ => unreachable!("not one of the IQ formats of neon_ik.rs"),
    }
}

/// The kernel: N activations against one row of blocks of format `T`, in the integer mode `DP`.
#[inline(always)]
unsafe fn dot_g<const DP: bool, const N: usize, const T: u8>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let bb = block_bytes(T);
    let nb = row.len() / bb;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 256 && a[k].d.len() >= nb);
    }
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(bb).enumerate() {
        let mut w = [vdupq_n_s8(0); 16];
        let mut sc = [0i32; 16];
        let d = decode_block::<T>(blk, &mut w, &mut sc);
        for k in 0..N {
            let blk_i = if plant(10) && k == 1 { i.saturating_sub(1) } else { i };
            let xq = a[k].q.as_ptr().add(blk_i * 256);
            let mut sumi = vdupq_n_s32(0);
            let groups = if plant(12) && N >= 4 { 15 } else { 16 };
            for g in 0..groups {
                let s = dot16::<DP>(vdupq_n_s32(0), w[g], vld1q_s8(xq.add(16 * g)));
                sumi = vmlaq_n_s32(sumi, s, sc[g]);
            }
            acc[k] += a[k].d[i] * (d * vaddvq_s32(sumi) as f32);
        }
    }
    acc
}

#[inline(never)]
unsafe fn dot_legacy<const N: usize, const T: u8>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_g::<false, N, T>(row, a)
}

#[inline(never)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn dot_dp<const N: usize, const T: u8>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_g::<true, N, T>(row, a)
}

/// N = 1, 4 or 8 activations of one of the `IQ_FORMATS`, in an explicit mode (`Mode::Dotprod` only after `cpu_has_dotprod()`, or off ARM
/// where it is emulated).
pub unsafe fn dot_n_mode<const N: usize>(mode: Mode, dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    macro_rules! pick {
        ($($d:ident => $t:ident),*) => {
            match (mode, dtype) {
                $(
                    (Mode::Legacy, Dtype::$d) => dot_legacy::<N, $t>(row, a),
                    (Mode::Dotprod, Dtype::$d) => dot_dp::<N, $t>(row, a),
                )*
                _ => unreachable!("no NEON IQ kernel for {dtype:?}"),
            }
        };
    }
    pick!(IQ4XS => T_IQ4XS, IQ3XXS => T_IQ3XXS, IQ3S => T_IQ3S, IQ2XXS => T_IQ2XXS, IQ2XS => T_IQ2XS, IQ2S => T_IQ2S, IQ1S => T_IQ1S, IQ1M => T_IQ1M)
}

/// A row of random blocks with finite scales (f16 0x2800 = 1/32; IQ1_M keeps its f16 in the top nibbles of the scale words), as the tests
/// and the self-test need.
pub fn iq_row(dtype: Dtype, nblocks: usize, seed: u64) -> Vec<u8> {
    let (_, bb) = dtype.block();
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut row: Vec<u8> = (0..nblocks * bb).map(|_| (next() >> 11) as u8).collect();
    for blk in row.chunks_exact_mut(bb) {
        fix_scale(dtype, blk);
    }
    row
}

/// Puts a finite f16 scale (1/32) into a block.
pub fn fix_scale(dtype: Dtype, blk: &mut [u8]) {
    if dtype == Dtype::IQ1M {
        for (i, nib) in [0u8, 0, 8, 2].into_iter().enumerate() {
            blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0F) | (nib << 4);
        }
    } else {
        blk[0] = 0x00;
        blk[1] = 0x28;
    }
}

/// Self-test data: the row and 8 quantized activations of a format.
fn iq_sample(dtype: Dtype, nblocks: usize, seed: u64) -> (Vec<u8>, Vec<Act>) {
    let row = iq_row(dtype, nblocks, seed);
    let acts = (0..8u64)
        .map(|k| {
            let mut s = (seed ^ (k + 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let x: Vec<f32> = (0..nblocks * 256)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s % 20001) as f32 / 10000.0 - 1.0
                })
                .collect();
            Act::new(dtype, &x).expect("quantized format")
        })
        .collect();
    (row, acts)
}

/// The generic path (what the engine runs without these kernels): the scalar kernel of `quant_ik.rs` through `dot_row_q_impl`.
pub(super) fn oracle(dtype: Dtype, row: &[u8], a: &Act) -> f32 {
    super::super::dot_row_q_impl(dtype, row, a)
}

/// The self-test of the IQ kernels in one mode: 1, 4 and 8 activations must equal the generic path BIT FOR BIT. `tamper` is applied to
/// every x1 result (tests only).
pub fn self_test_mode_with(mode: Mode, tamper: impl Fn(Dtype, f32) -> f32) -> bool {
    for dtype in IQ_FORMATS {
        for seed in 1..=2u64 {
            let (row, acts) = iq_sample(dtype, 6, seed.wrapping_mul(0xA076_1D64_78BD_642F));
            let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
            let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
            // SAFETY: the caller runs this only where the mode's instructions exist (ARM64 with the feature) or are emulated (tests).
            let (g8, g4) = unsafe { (dot_n_mode::<8>(mode, dtype, &row, r8), dot_n_mode::<4>(mode, dtype, &row, r4)) };
            for k in 0..8 {
                let want = oracle(dtype, &row, &acts[k]);
                let g1 = tamper(dtype, unsafe { dot_n_mode::<1>(mode, dtype, &row, [r8[k]]) }[0]);
                if !want.is_finite() || g1.to_bits() != want.to_bits() || g8[k].to_bits() != want.to_bits() || (k < 4 && g4[k].to_bits() != want.to_bits()) {
                    return false;
                }
            }
        }
    }
    true
}

/// The mode the IQ kernels run in, decided once per process: the mode of the other kernels (`active_mode`) if the IQ kernels pass the
/// self-test in it; if dotprod fails, the legacy `vmull` kernels get their chance before the generic path; `None` = generic path.
/// Off ARM64: `None` (the tests call the kernels directly).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn iq_active_mode() -> Option<Mode> {
    #[cfg(target_arch = "aarch64")]
    {
        static M: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
        *M.get_or_init(|| {
            let first = super::active_mode();
            let pick = if self_test_mode_with(first, |_, v| v) {
                Some(first)
            } else if first == Mode::Dotprod && self_test_mode_with(Mode::Legacy, |_, v| v) {
                Some(Mode::Legacy)
            } else {
                None
            };
            let names = "IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M";
            match pick {
                Some(m) => eprintln!("[native] NEON kernels for {names}: {} (self-test passed, bit-identical to the generic path)", if m == Mode::Dotprod { "dotprod (sdot)" } else { "legacy (vmull)" }),
                None => eprintln!("[native] warning: the NEON kernels for {names} failed the self-test; those formats use the generic path (slower)"),
            }
            pick
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

/// May the IQ kernels run in this process? (`iq_active_mode` found a mode that passed.)
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn iq_formats_ok() -> bool {
    iq_active_mode().is_some()
}

/// The mode the IQ batch routes use: the verified one on ARM64; off ARM64 (tests) the mode of the other kernels.
pub fn iq_mode_in_use() -> Mode {
    #[cfg(target_arch = "aarch64")]
    {
        iq_active_mode().unwrap_or(Mode::Legacy)
    }
    #[cfg(not(target_arch = "aarch64"))]
    super::active_mode()
}

#[cfg(test)]
#[path = "neon_ik_tests.rs"]
mod tests;
