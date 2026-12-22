//! Q2_K, Q3_K and the IQ family (IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M).
//!
//! Block layouts and decoding rules follow `ggml-quants.c` / `ggml-common.h` of llama.cpp (tag b12606),
//! Copyright (c) 2023-2026 The ggml authors, MIT License (see `THIRD-PARTY-NOTICES.txt`). The lookup tables are in
//! `ggml_tables.rs`.
//!
//! Two decoders, written separately on purpose so that each one tests the other:
//! - [`dequant_ref`]: the float reference, a transcription of ggml's `dequantize_row_*`, element by element.
//! - `decode` (scalar) and `x86::decode` (AVX2): the integer form used by the kernels. Every one of these formats is
//!   `weight = d * sc[group of 16] * w[i] - dmin * min[group of 16]` with `w` an int8 and `sc`, `min` small integers,
//!   so the product with an int8 activation is exact integer arithmetic.
//!
//! The kernels of this file work on the original layout: every call decodes the block and multiplies it by 1, 4 or 8 activations (the
//! grid formats in the unsigned form, see `ubias`). The adaptive repacked layout of the IQ formats is `repack_iq.rs` (round a38).
//! The float operations are the same, in the same order, in the scalar and AVX2 paths and for any number of
//! activations, so all of them give bit-identical results. ARM64 uses the scalar path (no NEON kernels here).
//! Exception: IQ4_NL (blocks of 32) uses the engine's 32-block AVX2 kernel in `kernels.rs`, which, like the Q4_0
//! one, sums in a different float order than the scalar path (1, 4 and 8 activations are still identical).

use super::{ggml_tables::*, gguf::Dtype, kernels::Act, quant::f16_to_f32};

/// Test only: `BURITI_PLANT_A32_IQWIDE=<n>` plants defect `n` in the wide IQ kernel and its callers (`quant_ik_wide.rs`); never true outside the tests.
#[cfg(test)]
pub(super) fn plant(n: u32) -> bool {
    // The variable only comes from outside (the planted-defect runs of the built test executable), so it is constant for the
    // process: read it once. Reading it on every call made a kernel call cost about 10 microseconds in the test build.
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A32_IQWIDE").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
pub(super) fn plant(_n: u32) -> bool {
    false
}

/// Test only: `BURITI_PLANT_A38_IQSPEED=<n>` plants defect `n` in the unsigned-weight kernels (`prep_u`), in the repacked IQ layout and
/// kernel (`repack_iq.rs`), in the memory rule and in the fit plan; never true outside the tests.
#[cfg(test)]
pub(super) fn plant38(n: u32) -> bool {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A38_IQSPEED").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
pub(super) fn plant38(_n: u32) -> bool {
    false
}

#[inline(always)]
fn f16_at(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

#[inline(always)]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

#[inline(always)]
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// The 16 six-bit scales of a Q3_K block (stored in 12 bytes), already shifted by -32.
#[inline(always)]
pub(super) fn q3k_scales(s: &[u8]) -> [i16; 16] {
    const K1: u32 = 0x0303_0303;
    const K2: u32 = 0x0f0f_0f0f;
    let (a0, a1, t) = (u32_at(s, 0), u32_at(s, 4), u32_at(s, 8));
    let aux = [
        (a0 & K2) | ((t & K1) << 4),
        (a1 & K2) | (((t >> 2) & K1) << 4),
        ((a0 >> 4) & K2) | (((t >> 4) & K1) << 4),
        ((a1 >> 4) & K2) | (((t >> 6) & K1) << 4),
    ];
    let mut out = [0i16; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = ((aux[i / 4] >> (8 * (i % 4))) as u8 as i8 as i16) - 32;
    }
    out
}

/// The f16 scale of an IQ1_M block, hidden in the top nibble of its four scale words.
#[inline(always)]
fn iq1m_d(sc: [u16; 4]) -> f32 {
    f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000))
}

// ------------------------------------------------------------------ float reference

/// Float reference: decodes ONE block (`dtype.block()`), following ggml's `dequantize_row_*`.
pub(super) fn dequant_ref(dtype: Dtype, blk: &[u8], y: &mut [f32]) {
    let (be, bb) = dtype.block();
    let (blk, y) = (&blk[..bb], &mut y[..be]);
    // sign mask byte -> +1 or -1 for element j of a group of 8
    let sign = |s: u8, j: usize| if s & (1 << j) != 0 { -1.0f32 } else { 1.0 };
    let signs7 = |i: u32| KSIGNS_IQ2XS[(i & 127) as usize];
    match dtype {
        Dtype::Q2K => {
            let (d, dmin) = (f16_at(blk, 80), f16_at(blk, 82));
            let mut o = 0;
            let mut is = 0;
            for n in 0..2 {
                let q = &blk[16 + 32 * n..16 + 32 * n + 32];
                for j in 0..4 {
                    for half in 0..2 {
                        let sc = blk[is];
                        is += 1;
                        let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                        for l in 0..16 {
                            y[o] = dl * ((q[l + 16 * half] >> (2 * j)) & 3) as f32 - ml;
                            o += 1;
                        }
                    }
                }
            }
        }
        Dtype::Q3K => {
            let d = f16_at(blk, 108);
            let (hm, qs) = (&blk[0..32], &blk[32..96]);
            let sc = q3k_scales(&blk[96..108]);
            let (mut o, mut is, mut m) = (0, 0, 1u8);
            for n in 0..2 {
                let q = &qs[32 * n..32 * n + 32];
                for j in 0..4 {
                    for half in 0..2 {
                        let dl = d * sc[is] as f32;
                        is += 1;
                        for l in 16 * half..16 * half + 16 {
                            let low = ((q[l] >> (2 * j)) & 3) as i8;
                            y[o] = dl * (low - if hm[l] & m != 0 { 0 } else { 4 }) as f32;
                            o += 1;
                        }
                    }
                    m = m.rotate_left(1);
                }
            }
        }
        Dtype::IQ4NL => {
            let d = f16_at(blk, 0);
            for j in 0..16 {
                y[j] = d * KVALUES_IQ4NL[(blk[2 + j] & 0xf) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f32;
            }
        }
        Dtype::IQ4XS => {
            let d = f16_at(blk, 0);
            let scales_h = u16_at(blk, 2);
            for ib in 0..8 {
                let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    let q = blk[8 + 16 * ib + j];
                    y[32 * ib + j] = dl * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
                    y[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        Dtype::IQ3XXS => {
            let d = f16_at(blk, 0);
            for ib in 0..8 {
                let qs = &blk[2 + 8 * ib..2 + 8 * ib + 8];
                let aux = u32_at(blk, 66 + 4 * ib);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let s = signs7(aux >> (7 * l));
                    let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                    for j in 0..4 {
                        y[32 * ib + 8 * l + j] = db * g1[j] as f32 * sign(s, j);
                        y[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * sign(s, j + 4);
                    }
                }
            }
        }
        Dtype::IQ3S => {
            let d = f16_at(blk, 0);
            let (qs, qh, signs, scales) = (&blk[2..66], &blk[66..74], &blk[74..106], &blk[106..110]);
            for ib in 0..8 {
                let db = d * (1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32) as f32;
                for l in 0..4 {
                    let hi = |bit: usize| (((qh[ib] >> bit) & 1) as usize) << 8;
                    let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | hi(2 * l)].to_le_bytes();
                    let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | hi(2 * l + 1)].to_le_bytes();
                    let s = signs[4 * ib + l];
                    for j in 0..4 {
                        y[32 * ib + 8 * l + j] = db * g1[j] as f32 * sign(s, j);
                        y[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * sign(s, j + 4);
                    }
                }
            }
        }
        Dtype::IQ2XXS => {
            let d = f16_at(blk, 0);
            for ib in 0..8 {
                let idx = &blk[2 + 8 * ib..2 + 8 * ib + 4];
                let aux = u32_at(blk, 2 + 8 * ib + 4);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[idx[l] as usize].to_le_bytes();
                    let s = signs7(aux >> (7 * l));
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = db * g[j] as f32 * sign(s, j);
                    }
                }
            }
        }
        Dtype::IQ2XS => {
            let d = f16_at(blk, 0);
            for ib in 0..8 {
                let sc = blk[66 + ib];
                let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let v = u16_at(blk, 2 + 8 * ib + 2 * l);
                    let g = IQ2XS_GRID[(v & 511) as usize].to_le_bytes();
                    let s = KSIGNS_IQ2XS[(v >> 9) as usize];
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = db[l / 2] * g[j] as f32 * sign(s, j);
                    }
                }
            }
        }
        Dtype::IQ2S => {
            let d = f16_at(blk, 0);
            let (qs, signs, qh, scales) = (&blk[2..34], &blk[34..66], &blk[66..74], &blk[74..82]);
            for ib in 0..8 {
                let sc = scales[ib];
                let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | (((qh[ib] >> (2 * l)) & 3) as usize) << 8;
                    let g = IQ2S_GRID[idx].to_le_bytes();
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = db[l / 2] * g[j] as f32 * sign(signs[4 * ib + l], j);
                    }
                }
            }
        }
        Dtype::IQ1S => {
            let d = f16_at(blk, 0);
            for ib in 0..8 {
                let qh = u16_at(blk, 34 + 2 * ib);
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                for l in 0..4 {
                    let idx = blk[2 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
                    let g = IQ1S_GRID[idx].to_le_bytes();
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = dl * (g[j] as i8 as f32 + delta);
                    }
                }
            }
        }
        Dtype::IQ1M => {
            let (qs, qh) = (&blk[0..32], &blk[32..48]);
            let sc: [u16; 4] = std::array::from_fn(|i| u16_at(blk, 48 + 2 * i));
            let d = iq1m_d(sc);
            for ib in 0..8 {
                let w = sc[ib / 2] >> (6 * (ib % 2));
                let dl = [d * (2 * (w & 7) + 1) as f32, d * (2 * ((w >> 3) & 7) + 1) as f32];
                let (h0, h1) = (qh[2 * ib], qh[2 * ib + 1]);
                let idx = [
                    qs[4 * ib] as usize | (((h0 as u16) << 8) & 0x700) as usize,
                    qs[4 * ib + 1] as usize | (((h0 as u16) << 4) & 0x700) as usize,
                    qs[4 * ib + 2] as usize | (((h1 as u16) << 8) & 0x700) as usize,
                    qs[4 * ib + 3] as usize | (((h1 as u16) << 4) & 0x700) as usize,
                ];
                let neg = [h0 & 0x08, h0 & 0x80, h1 & 0x08, h1 & 0x80];
                for l in 0..4 {
                    let g = IQ1S_GRID[idx[l]].to_le_bytes();
                    let delta = if neg[l] != 0 { -0.125 } else { 0.125 };
                    for j in 0..8 {
                        y[32 * ib + 8 * l + j] = dl[l / 2] * (g[j] as i8 as f32 + delta);
                    }
                }
            }
        }
        _ => unreachable!("not a Q2_K/Q3_K/IQ format"),
    }
}

// ------------------------------------------------------------------ integer form (kernels)

/// `weight[i] = d * sc[i / 16] * w[i] - dmin * min[i / 16]`
struct Block {
    w: [i8; 256],
    sc: [i16; 16],
    min: [i16; 16],
    d: f32,
    dmin: f32,
}

// the dtype as a const generic, so each kernel is compiled for one format
pub(super) const T_Q2K: u8 = Dtype::Q2K as u8;
pub(super) const T_Q3K: u8 = Dtype::Q3K as u8;
pub(super) const T_IQ4NL: u8 = Dtype::IQ4NL as u8;
pub(super) const T_IQ4XS: u8 = Dtype::IQ4XS as u8;
pub(super) const T_IQ3XXS: u8 = Dtype::IQ3XXS as u8;
pub(super) const T_IQ3S: u8 = Dtype::IQ3S as u8;
pub(super) const T_IQ2XXS: u8 = Dtype::IQ2XXS as u8;
pub(super) const T_IQ2XS: u8 = Dtype::IQ2XS as u8;
pub(super) const T_IQ2S: u8 = Dtype::IQ2S as u8;
pub(super) const T_IQ1S: u8 = Dtype::IQ1S as u8;
pub(super) const T_IQ1M: u8 = Dtype::IQ1M as u8;

/// (elements per block, bytes per block) for the const-generic kernels; checked against `Dtype::block` by a test.
pub(super) const fn shape(t: u8) -> (usize, usize) {
    match t {
        T_Q2K => (256, 84),
        T_Q3K => (256, 110),
        T_IQ4NL => (32, 18),
        T_IQ4XS => (256, 136),
        T_IQ3XXS => (256, 98),
        T_IQ3S => (256, 110),
        T_IQ2XXS => (256, 66),
        T_IQ2XS => (256, 74),
        T_IQ2S => (256, 82),
        T_IQ1S => (256, 50),
        _ => (256, 56),
    }
}

/// The unsigned form of the grid formats (round a38). `weight = grid * sign` is an int8 in `[-B, B]`; `w + B` is an unsigned byte in
/// `[0, 2B]`, so `maddubs(w + B, x)` takes the activation straight from memory (no `abs`, no `sign` per activation) and the offset is
/// taken back with the sums of 16 activations the `Act` already has: `sum(sc * w * x) = sum(sc * (w + B) * x) - B * sum(sc * bsum)`, exact
/// integers, so the result is bit-identical to the signed form. Bounds: `2B <= 124`, one `maddubs` pair is at most 2*124*127 = 31496 < 32767.
/// `B` is the largest |weight| of the format (a test reads it from the grids). 0 = the format keeps the signed form (IQ4_XS, whose
/// codebook reaches -127, and the formats that are not grids).
pub(super) const fn ubias(t: u8) -> i16 {
    match t {
        T_IQ3XXS => 62,
        T_IQ3S => 15,
        T_IQ2XXS | T_IQ2XS | T_IQ2S => 43,
        T_IQ1S | T_IQ1M => 9,
        _ => 0,
    }
}

/// The integer scales and float factors of a block (everything but the weights).
#[inline(always)]
pub(super) fn scales<const T: u8>(blk: &[u8], sc: &mut [i16; 16], min: &mut [i16; 16]) -> (f32, f32) {
    // per-32 scale nibbles stored in consecutive bytes (low nibble first group of 16, high nibble the second)
    let mut nibble_pairs = |s: &[u8]| {
        for ib in 0..8 {
            sc[2 * ib] = 2 * (s[ib] & 0xf) as i16 + 1;
            sc[2 * ib + 1] = 2 * (s[ib] >> 4) as i16 + 1;
        }
    };
    match T {
        T_Q2K => {
            for g in 0..16 {
                sc[g] = (blk[g] & 0xF) as i16;
                min[g] = (blk[g] >> 4) as i16;
            }
            (f16_at(blk, 80), f16_at(blk, 82))
        }
        T_Q3K => {
            *sc = q3k_scales(&blk[96..108]);
            (f16_at(blk, 108), 0.0)
        }
        T_IQ4NL => {
            sc[0] = 1;
            sc[1] = 1;
            (f16_at(blk, 0), 0.0)
        }
        T_IQ4XS => {
            let h = u16_at(blk, 2);
            for ib in 0..8 {
                let ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i16 | ((((h >> (2 * ib)) & 3) as i16) << 4);
                sc[2 * ib] = ls - 32;
                sc[2 * ib + 1] = ls - 32;
            }
            (f16_at(blk, 0), 0.0)
        }
        T_IQ3XXS => {
            for ib in 0..8 {
                let s = 2 * (u32_at(blk, 66 + 4 * ib) >> 28) as i16 + 1;
                sc[2 * ib] = s;
                sc[2 * ib + 1] = s;
            }
            (f16_at(blk, 0) * 0.25, 0.0)
        }
        T_IQ3S => {
            for ib in 0..8 {
                let s = 2 * ((blk[106 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i16 + 1;
                sc[2 * ib] = s;
                sc[2 * ib + 1] = s;
            }
            (f16_at(blk, 0), 0.0)
        }
        T_IQ2XXS => {
            for ib in 0..8 {
                let s = 2 * (u32_at(blk, 2 + 8 * ib + 4) >> 28) as i16 + 1;
                sc[2 * ib] = s;
                sc[2 * ib + 1] = s;
            }
            (f16_at(blk, 0) * 0.125, 0.0)
        }
        T_IQ2XS => {
            nibble_pairs(&blk[66..74]);
            (f16_at(blk, 0) * 0.125, 0.0)
        }
        T_IQ2S => {
            nibble_pairs(&blk[74..82]);
            (f16_at(blk, 0) * 0.125, 0.0)
        }
        T_IQ1S => {
            for ib in 0..8 {
                let s = 2 * ((u16_at(blk, 34 + 2 * ib) >> 12) & 7) as i16 + 1;
                sc[2 * ib] = s;
                sc[2 * ib + 1] = s;
            }
            (f16_at(blk, 0) * 0.125, 0.0)
        }
        _ => {
            let w: [u16; 4] = std::array::from_fn(|i| u16_at(blk, 48 + 2 * i));
            for ib in 0..8 {
                let v = w[ib / 2] >> (6 * (ib % 2));
                sc[2 * ib] = 2 * (v & 7) as i16 + 1;
                sc[2 * ib + 1] = 2 * ((v >> 3) & 7) as i16 + 1;
            }
            (iq1m_d(w) * 0.125, 0.0)
        }
    }
}

/// Byte `j` is 0xFF when bit `j` of the index is set (sign masks: `(w ^ m) - m` negates where `m` is 0xFF).
static BITS64: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut j = 0;
        while j < 8 {
            if i & (1 << j) != 0 {
                t[i] |= 0xff << (8 * j);
            }
            j += 1;
        }
        i += 1;
    }
    t
};

/// `BITS64[KSIGNS_IQ2XS[i]]` for every 7-bit sign index: the sign byte of IQ2_XXS/IQ2_XS/IQ3_XXS is the index with an
/// even-parity bit on top; a test checks this table against the two lookups it replaces.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
static SIGN7: [u64; 128] = {
    let mut t = [0u64; 128];
    let mut i = 0usize;
    while i < 128 {
        let s = i | (((i as u32).count_ones() & 1) as usize) << 7;
        let mut j = 0;
        while j < 8 {
            if s & (1 << j) != 0 {
                t[i] |= 0xff << (8 * j);
            }
            j += 1;
        }
        i += 1;
    }
    t
};

/// IQ1_M: the four grid indices and the four delta signs (true = negative) of 32 weights.
#[inline(always)]
fn iq1m_group(blk: &[u8], ib: usize) -> ([usize; 4], [bool; 4]) {
    let (h0, h1) = (blk[32 + 2 * ib] as usize, blk[32 + 2 * ib + 1] as usize);
    let q = &blk[4 * ib..4 * ib + 4];
    (
        [
            q[0] as usize | ((h0 & 7) << 8),
            q[1] as usize | (((h0 >> 4) & 7) << 8),
            q[2] as usize | ((h1 & 7) << 8),
            q[3] as usize | (((h1 >> 4) & 7) << 8),
        ],
        [h0 & 0x08 != 0, h0 & 0x80 != 0, h1 & 0x08 != 0, h1 & 0x80 != 0],
    )
}

/// Scalar decode of the 32 weights of chunk `c` (c < elements / 32), in element order.
#[inline(always)]
fn decode_chunk<const T: u8>(blk: &[u8], c: usize, w: &mut [i8]) {
    // eight grid bytes with signs applied
    let put8 = |w: &mut [i8], l: usize, g: u64, s: u8| {
        let m = BITS64[s as usize].to_le_bytes();
        for (j, v) in g.to_le_bytes().into_iter().enumerate() {
            w[8 * l + j] = (v as i8 ^ m[j] as i8).wrapping_sub(m[j] as i8);
        }
    };
    match T {
        T_Q2K => {
            let q = &blk[16 + 32 * (c / 4)..16 + 32 * (c / 4) + 32];
            for l in 0..32 {
                w[l] = ((q[l] >> (2 * (c % 4))) & 3) as i8;
            }
        }
        T_Q3K => {
            let q = &blk[32 + 32 * (c / 4)..32 + 32 * (c / 4) + 32];
            for l in 0..32 {
                let low = ((q[l] >> (2 * (c % 4))) & 3) as i8;
                w[l] = low - if blk[l] & (1 << c) != 0 { 0 } else { 4 };
            }
        }
        T_IQ4NL | T_IQ4XS => {
            let q = if T == T_IQ4NL { &blk[2..18] } else { &blk[8 + 16 * c..8 + 16 * c + 16] };
            for l in 0..16 {
                w[l] = KVALUES_IQ4NL[(q[l] & 0xf) as usize];
                w[l + 16] = KVALUES_IQ4NL[(q[l] >> 4) as usize];
            }
        }
        T_IQ3XXS | T_IQ3S => {
            for l in 0..4 {
                let (g1, g2, s) = if T == T_IQ3XXS {
                    let aux = u32_at(blk, 66 + 4 * c);
                    let q = &blk[2 + 8 * c + 2 * l..2 + 8 * c + 2 * l + 2];
                    (IQ3XXS_GRID[q[0] as usize], IQ3XXS_GRID[q[1] as usize], KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize])
                } else {
                    let h = blk[66 + c] as usize;
                    let q = &blk[2 + 8 * c + 2 * l..2 + 8 * c + 2 * l + 2];
                    let i1 = q[0] as usize | (((h >> (2 * l)) & 1) << 8);
                    let i2 = q[1] as usize | (((h >> (2 * l + 1)) & 1) << 8);
                    (IQ3S_GRID[i1], IQ3S_GRID[i2], blk[74 + 4 * c + l])
                };
                put8(w, l, g1 as u64 | (g2 as u64) << 32, s);
            }
        }
        T_IQ2XXS => {
            let aux = u32_at(blk, 2 + 8 * c + 4);
            for l in 0..4 {
                put8(w, l, IQ2XXS_GRID[blk[2 + 8 * c + l] as usize], KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize]);
            }
        }
        T_IQ2XS => {
            for l in 0..4 {
                let v = u16_at(blk, 2 + 8 * c + 2 * l);
                put8(w, l, IQ2XS_GRID[(v & 511) as usize], KSIGNS_IQ2XS[(v >> 9) as usize]);
            }
        }
        T_IQ2S => {
            let h = blk[66 + c] as usize;
            for l in 0..4 {
                let i = blk[2 + 4 * c + l] as usize | (((h >> (2 * l)) & 3) << 8);
                put8(w, l, IQ2S_GRID[i], blk[34 + 4 * c + l]);
            }
        }
        T_IQ1S => {
            let h = u16_at(blk, 34 + 2 * c) as usize;
            let delta: i8 = if h & 0x8000 != 0 { -1 } else { 1 };
            for l in 0..4 {
                let g = IQ1S_GRID[blk[2 + 4 * c + l] as usize | (((h >> (3 * l)) & 7) << 8)];
                for (j, v) in g.to_le_bytes().into_iter().enumerate() {
                    w[8 * l + j] = 8 * (v as i8) + delta;
                }
            }
        }
        _ => {
            let (idx, neg) = iq1m_group(blk, c);
            for l in 0..4 {
                let delta: i8 = if neg[l] { -1 } else { 1 };
                for (j, v) in IQ1S_GRID[idx[l]].to_le_bytes().into_iter().enumerate() {
                    w[8 * l + j] = 8 * (v as i8) + delta;
                }
            }
        }
    }
}

#[inline(always)]
fn decode<const T: u8>(blk: &[u8]) -> Block {
    let mut b = Block { w: [0; 256], sc: [0; 16], min: [0; 16], d: 0.0, dmin: 0.0 };
    (b.d, b.dmin) = scales::<T>(blk, &mut b.sc, &mut b.min);
    for c in 0..shape(T).0 / 32 {
        decode_chunk::<T>(blk, c, &mut b.w[32 * c..32 * c + 32]);
    }
    b
}

fn check_lengths<const N: usize>(a: &[&Act; N], nb: usize, be: usize, mins: bool) {
    for x in a {
        assert!(x.q.len() >= nb * be && x.d.len() >= nb && (!mins || x.bsums.len() >= nb * be / 16));
    }
}

/// Scalar kernel (ARM64, and x86 without AVX2). Same float operations in the same order as the AVX2 one.
fn dot_scalar<const N: usize, const T: u8>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let (be, bb) = shape(T);
    let nb = row.len() / bb;
    check_lengths(&a, nb, be, T == T_Q2K);
    let ng = be / 16;
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(bb).enumerate() {
        let b = decode::<T>(blk);
        for n in 0..N {
            let x = &a[n].q[i * be..(i + 1) * be];
            let mut sum = 0i32;
            let mut summ = 0i32;
            for g in 0..ng {
                let mut s = 0i32;
                for l in 16 * g..16 * g + 16 {
                    s += (b.w[l] as i16 * x[l] as i16) as i32;
                }
                sum += s * b.sc[g] as i32;
                if T == T_Q2K {
                    summ += b.min[g] as i32 * a[n].bsums[i * ng + g] as i32;
                }
            }
            acc[n] += a[n].d[i] * (b.d * sum as f32 - b.dmin * summ as f32);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;

    #[inline(always)]
    unsafe fn load32(b: &[u8]) -> __m256i {
        assert!(b.len() >= 32);
        _mm256_loadu_si256(b.as_ptr() as *const __m256i)
    }

    /// Four groups of 8 grid bytes with their sign bytes.
    #[inline(always)]
    unsafe fn grid_signed(g: [u64; 4], s: [u8; 4]) -> __m256i {
        grid_masked(g, [BITS64[s[0] as usize], BITS64[s[1] as usize], BITS64[s[2] as usize], BITS64[s[3] as usize]])
    }

    /// Four groups of 8 grid bytes with their sign MASKS (0xFF in the bytes to negate).
    #[inline(always)]
    unsafe fn grid_masked(g: [u64; 4], m: [u64; 4]) -> __m256i {
        let w = _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64);
        let m = _mm256_set_epi64x(m[3] as i64, m[2] as i64, m[1] as i64, m[0] as i64);
        _mm256_sub_epi8(_mm256_xor_si256(w, m), m)
    }

    /// IQ1: `8 * grid + delta`, with grid in {-1, 0, 1} and one delta (+1 or -1) per group of 8.
    #[inline(always)]
    unsafe fn iq1(idx: [usize; 4], neg: [bool; 4]) -> __m256i {
        let g = _mm256_set_epi64x(IQ1S_GRID[idx[3]] as i64, IQ1S_GRID[idx[2]] as i64, IQ1S_GRID[idx[1]] as i64, IQ1S_GRID[idx[0]] as i64);
        let g2 = _mm256_add_epi8(g, g);
        let g4 = _mm256_add_epi8(g2, g2);
        let g8 = _mm256_add_epi8(g4, g4);
        let d = |n: bool| if n { -1i64 } else { 0x0101_0101_0101_0101 };
        _mm256_add_epi8(g8, _mm256_set_epi64x(d(neg[3]), d(neg[2]), d(neg[1]), d(neg[0])))
    }

    /// The 32 weights of chunk `c` as int8, in element order (same values as `decode_chunk`).
    #[inline(always)]
    unsafe fn chunk<const T: u8, const NEW: bool>(blk: &[u8], c: usize) -> __m256i {
        // sign mask of a 7-bit sign index: one lookup (NEW) instead of `BITS64[KSIGNS_IQ2XS[i]]` (two dependent ones)
        let mask7 = |i: u32| -> u64 {
            if NEW {
                SIGN7[(i & 127) as usize]
            } else {
                BITS64[KSIGNS_IQ2XS[(i & 127) as usize] as usize]
            }
        };
        match T {
            T_Q2K => {
                let v = load32(&blk[16 + 32 * (c / 4)..]);
                let s = _mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * (c % 4) as i32));
                _mm256_and_si256(s, _mm256_set1_epi8(3))
            }
            T_Q3K => {
                let v = load32(&blk[32 + 32 * (c / 4)..]);
                let s = _mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * (c % 4) as i32));
                let low = _mm256_and_si256(s, _mm256_set1_epi8(3));
                let hm = _mm256_and_si256(load32(blk), _mm256_set1_epi8((1u8 << c) as i8));
                let unset = _mm256_cmpeq_epi8(hm, _mm256_setzero_si256());
                _mm256_sub_epi8(low, _mm256_and_si256(unset, _mm256_set1_epi8(4)))
            }
            T_IQ4XS => {
                let q = &blk[8 + 16 * c..8 + 16 * c + 16];
                let qs = _mm_loadu_si128(q.as_ptr() as *const __m128i);
                let m4 = _mm_set1_epi8(0x0F);
                let idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(qs, 4), m4), _mm_and_si128(qs, m4));
                let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
                _mm256_shuffle_epi8(table, idx)
            }
            T_IQ3XXS | T_IQ3S => {
                let q = &blk[2 + 8 * c..2 + 8 * c + 8];
                let (idx, m): ([usize; 8], [u64; 4]) = if T == T_IQ3XXS {
                    let aux = u32_at(blk, 66 + 4 * c);
                    (std::array::from_fn(|k| q[k] as usize), std::array::from_fn(|l| mask7(aux >> (7 * l))))
                } else {
                    let h = blk[66 + c] as usize;
                    (std::array::from_fn(|k| q[k] as usize | (((h >> k) & 1) << 8)), std::array::from_fn(|l| BITS64[blk[74 + 4 * c + l] as usize]))
                };
                let g = |k: usize| if T == T_IQ3XXS { IQ3XXS_GRID[idx[k]] as u64 } else { IQ3S_GRID[idx[k]] as u64 };
                grid_masked(std::array::from_fn(|l| g(2 * l) | (g(2 * l + 1) << 32)), m)
            }
            T_IQ2XXS => {
                let aux = u32_at(blk, 2 + 8 * c + 4);
                grid_masked(std::array::from_fn(|l| IQ2XXS_GRID[blk[2 + 8 * c + l] as usize]), std::array::from_fn(|l| mask7(aux >> (7 * l))))
            }
            T_IQ2XS => {
                let v: [u16; 4] = std::array::from_fn(|l| u16_at(blk, 2 + 8 * c + 2 * l));
                grid_masked(std::array::from_fn(|l| IQ2XS_GRID[(v[l] & 511) as usize]), std::array::from_fn(|l| mask7((v[l] >> 9) as u32)))
            }
            T_IQ2S => {
                let h = blk[66 + c] as usize;
                grid_signed(
                    std::array::from_fn(|l| IQ2S_GRID[blk[2 + 4 * c + l] as usize | (((h >> (2 * l)) & 3) << 8)]),
                    std::array::from_fn(|l| blk[34 + 4 * c + l]),
                )
            }
            T_IQ1S => {
                let h = u16_at(blk, 34 + 2 * c) as usize;
                iq1(std::array::from_fn(|l| blk[2 + 4 * c + l] as usize | (((h >> (3 * l)) & 7) << 8)), [h & 0x8000 != 0; 4])
            }
            _ => {
                let (idx, neg) = iq1m_group(blk, c);
                iq1(idx, neg)
            }
        }
    }

    /// Weights of chunk `c` of a Q2_K block as UNSIGNED bytes 0..3 (no sign handling needed in the product).
    #[inline(always)]
    unsafe fn chunk_q2k(blk: &[u8], c: usize) -> __m256i {
        let v = load32(&blk[16 + 32 * (c / 4)..]);
        let s = _mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * (c % 4) as i32));
        _mm256_and_si256(s, _mm256_set1_epi8(3))
    }

    /// Weights of chunk `c` of a Q3_K block plus 4, as UNSIGNED bytes 0..7: `low2 + 4 * highbit`. The true weight is
    /// `u - 4`, so the product is `sum(u*x) - 4*sum(x)` and the second term comes from the activation's `bsums`.
    #[inline(always)]
    unsafe fn chunk_q3k_plus4(blk: &[u8], c: usize) -> __m256i {
        let v = load32(&blk[32 + 32 * (c / 4)..]);
        let low = _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * (c % 4) as i32)), _mm256_set1_epi8(3));
        // bit `c` of every hmask byte moved to bit 2 (a 16-bit shift is enough: bit 2 of each byte only sees its own byte
        // because the shift distance |c - 2| <= 5), then masked to 0 or 4
        let hm = load32(blk);
        let moved = if c >= 2 { _mm256_srl_epi16(hm, _mm_cvtsi32_si128(c as i32 - 2)) } else { _mm256_sll_epi16(hm, _mm_cvtsi32_si128(2 - c as i32)) };
        _mm256_or_si256(low, _mm256_and_si256(moved, _mm256_set1_epi8(4)))
    }

    /// The per-chunk scale vector: 8 lanes (i16) with scale `2c` then 8 lanes with scale `2c+1`, taken from the 16
    /// scale bytes (zero- or sign-extended).
    #[inline(always)]
    unsafe fn scale_lanes<const SIGNED: bool>(sc8: __m128i, c: usize) -> __m256i {
        let lo = (2 * c) as u64 * 0x0101_0101_0101_0101;
        let hi = (2 * c + 1) as u64 * 0x0101_0101_0101_0101;
        let picked = _mm_shuffle_epi8(sc8, _mm_set_epi64x(hi as i64, lo as i64));
        if SIGNED {
            _mm256_cvtepi8_epi16(picked)
        } else {
            _mm256_cvtepu8_epi16(picked)
        }
    }

    /// The 16 six-bit scales of a Q3_K block (12 bytes at `s`) as bytes, already shifted by -32 (same bit shuffling as
    /// `q3k_scales`, which is the oracle in the tests).
    #[inline(always)]
    pub(super) unsafe fn q3k_scale_bytes(s: &[u8]) -> __m128i {
        const K1: u32 = 0x0303_0303;
        const K2: u32 = 0x0f0f_0f0f;
        let (a0, a1, t) = (u32_at(s, 0), u32_at(s, 4), u32_at(s, 8));
        let aux = _mm_set_epi32(
            (((a1 >> 4) & K2) | (((t >> 6) & K1) << 4)) as i32,
            (((a0 >> 4) & K2) | (((t >> 4) & K1) << 4)) as i32,
            ((a1 & K2) | (((t >> 2) & K1) << 4)) as i32,
            ((a0 & K2) | ((t & K1) << 4)) as i32,
        );
        _mm_sub_epi8(aux, _mm_set1_epi8(32))
    }

    /// `2n + 1` in every lane.
    #[inline(always)]
    unsafe fn odd1(n: __m256i) -> __m256i {
        _mm256_add_epi32(_mm256_slli_epi32(n, 1), _mm256_set1_epi32(1))
    }

    /// The block scales of the formats whose 8 scales are one per chunk of 32 (IQ3_XXS, IQ3_S, IQ2_XXS, IQ1_S), as 8 lanes of `2n + 1`
    /// (lane `c` = the scale of chunk `c`), unpacked with vector instructions instead of 8 scalar extractions; and the float factor of the
    /// block. The same numbers as `scales::<T>` (the tests compare the kernels that use them with the scalar path).
    #[inline(always)]
    unsafe fn per32<const T: u8>(blk: &[u8]) -> (f32, __m256i) {
        match T {
            T_IQ3XXS => {
                // the top nibble of the 8 words `aux` at 66 + 4c
                let v = load32(&blk[66..]);
                (f16_at(blk, 0) * 0.25, odd1(_mm256_srli_epi32(v, 28)))
            }
            T_IQ3S => {
                // 4 bytes of two nibbles each: low nibble = chunk 2j, high nibble = chunk 2j + 1
                let x = u32_at(blk, 106);
                let (lo, hi) = (x & 0x0F0F_0F0F, (x >> 4) & 0x0F0F_0F0F);
                let b = _mm_unpacklo_epi8(_mm_cvtsi32_si128(lo as i32), _mm_cvtsi32_si128(hi as i32));
                (f16_at(blk, 0), odd1(_mm256_cvtepu8_epi32(b)))
            }
            T_IQ2XXS => {
                // the word `aux` of chunk c is the second word of its 8 bytes at 2 + 8c; shuffle_ps picks [aux0 aux1 aux4 aux5 | aux2 aux3 aux6 aux7]
                let v0 = _mm256_castsi256_ps(load32(&blk[2..]));
                let v1 = _mm256_castsi256_ps(load32(&blk[34..]));
                let aux = _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(v0, v1)));
                (f16_at(blk, 0) * 0.125, odd1(_mm256_srli_epi32(aux, 28)))
            }
            _ => {
                // IQ1_S: bits 12..14 of the 8 words at 34 + 2c
                let v = _mm_loadu_si128(blk[34..].as_ptr() as *const __m128i);
                let n = _mm256_and_si256(_mm256_srli_epi32(_mm256_cvtepu16_epi32(v), 12), _mm256_set1_epi32(7));
                (f16_at(blk, 0) * 0.125, odd1(n))
            }
        }
    }

    /// Test-only door to `per32`.
    #[cfg(test)]
    #[inline(always)]
    pub(super) unsafe fn per32_for_test<const T: u8>(blk: &[u8]) -> (f32, __m256i) {
        per32::<T>(blk)
    }

    /// One block of a grid format in the unsigned form: the float factor, the 8 chunks of `w + B` as unsigned bytes, the 8 scale vectors
    /// (16 lanes of i16, the first 8 for the group `2c`, the others for `2c + 1`) and the 16 scales times `B` (one lane per group) for the
    /// offset term. `blk` is one block of format `T` with `ubias(T) != 0`.
    #[inline(always)]
    unsafe fn prep_u<const T: u8>(blk: &[u8]) -> (f32, [__m256i; 8], [__m256i; 8], __m256i) {
        let b = ubias(T);
        // planted defect 2: the bias added to the weights is one too many
        let bias = _mm256_set1_epi8((if plant38(2) { b + 1 } else { b }) as i8);
        let mut w = [_mm256_setzero_si256(); 8];
        for c in 0..8 {
            w[c] = _mm256_add_epi8(chunk::<T, true>(blk, c), bias);
        }
        let mut scv = [_mm256_setzero_si256(); 8];
        let d: f32;
        let mut scb: __m256i;
        if matches!(T, T_IQ3XXS | T_IQ3S | T_IQ2XXS | T_IQ1S) {
            let (dd, s) = per32::<T>(blk);
            d = dd;
            // every 32-bit lane = (scale, scale) as two i16: the vector of chunk c is lane c broadcast, and the same vector is the 16 scales
            let pair = _mm256_or_si256(s, _mm256_slli_epi32(s, 16));
            for c in 0..8 {
                scv[c] = _mm256_permutevar8x32_epi32(pair, _mm256_set1_epi32(c as i32));
            }
            scb = _mm256_mullo_epi16(pair, _mm256_set1_epi16(b));
        } else {
            let (mut sc, mut min) = ([0i16; 16], [0i16; 16]);
            d = scales::<T>(blk, &mut sc, &mut min).0;
            for c in 0..8 {
                scv[c] = _mm256_set_m128i(_mm_set1_epi16(sc[2 * c + 1]), _mm_set1_epi16(sc[2 * c]));
            }
            scb = _mm256_mullo_epi16(_mm256_loadu_si256(sc.as_ptr() as *const __m256i), _mm256_set1_epi16(b));
        }
        // planted defect 1: the offset term is dropped; 3: the scale of the last chunk is the one of the chunk before it
        if plant38(1) {
            scb = _mm256_setzero_si256();
        }
        if plant38(3) {
            scv[7] = scv[6];
        }
        (d, w, scv, scb)
    }

    /// Exact integer sums of 8 vectors of 8 lanes: lane `n` of the result is the sum of all lanes of `v[n]`.
    #[inline(always)]
    unsafe fn reduce8(v: &[__m256i]) -> __m256i {
        let a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        let b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
        let lo = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        let hi = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
        _mm256_set_m128i(hi, lo)
    }

    #[inline(always)]
    unsafe fn reduce4(v: &[__m256i]) -> __m128i {
        let a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1))
    }

    /// Decodes each block once and multiplies it by `N` activations. `C` = chunks of 32 per block.
    ///
    /// Compared with [`dot_prev`] (same results, bit for bit): the chunks are decoded on the fly (no spill of 24 vectors),
    /// Q2_K and Q3_K use unsigned weights (no `abs`/`sign` per activation; Q3_K's `-4` offset is folded back through
    /// `bsums`), their scales are unpacked with vector instructions, and for 4 and 8 activations the integer sums of the
    /// block are reduced together (`hadd` tree) and the float step `acc += dx * (d * sum - dmin * summ)` runs lane-wise
    /// across the activations. Every float operation is the same, in the same order, per activation, and the integer
    /// sums are exact, so the result does not change.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot<const N: usize, const T: u8, const C: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
        let (be, bb) = shape(T);
        debug_assert_eq!(C, be / 32);
        let nb = row.len() / bb;
        check_lengths(&a, nb, be, T == T_Q2K || T == T_Q3K || ubias(T) != 0);
        let mut acc = [0f32; N];
        let mut accv8 = _mm256_setzero_ps();
        let mut accv4 = _mm_setzero_ps();
        for (i, blk) in row.chunks_exact(bb).enumerate() {
            let xp: [*const i8; N] = std::array::from_fn(|n| a[n].q.as_ptr().add(i * be));
            let mut s = [_mm256_setzero_si256(); N];
            let mut m = [_mm256_setzero_si256(); N];
            let (d, dmin);
            if T == T_Q2K {
                d = f16_at(blk, 80);
                dmin = f16_at(blk, 82);
                let v = _mm_loadu_si128(blk.as_ptr() as *const __m128i);
                let m4 = _mm_set1_epi8(0x0F);
                let sc8 = _mm_and_si128(v, m4);
                let min16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m4));
                for c in 0..C {
                    let w = chunk_q2k(blk, c);
                    let scv = scale_lanes::<false>(sc8, c);
                    for n in 0..N {
                        let xv = _mm256_loadu_si256(xp[n].add(32 * c) as *const __m256i);
                        s[n] = _mm256_add_epi32(s[n], _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv));
                    }
                }
                for n in 0..N {
                    let bs = _mm256_loadu_si256(a[n].bsums.as_ptr().add(i * 16) as *const __m256i);
                    m[n] = _mm256_madd_epi16(min16, bs);
                }
            } else if T == T_Q3K {
                d = f16_at(blk, 108);
                dmin = 0.0;
                let sc8 = q3k_scale_bytes(&blk[96..108]);
                let sc16 = _mm256_cvtepi8_epi16(sc8);
                for c in 0..C {
                    let w = chunk_q3k_plus4(blk, c);
                    let scv = scale_lanes::<true>(sc8, c);
                    for n in 0..N {
                        let xv = _mm256_loadu_si256(xp[n].add(32 * c) as *const __m256i);
                        s[n] = _mm256_add_epi32(s[n], _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv));
                    }
                }
                // - 4 * sum_g sc[g] * bsum[g]
                for n in 0..N {
                    let bs = _mm256_loadu_si256(a[n].bsums.as_ptr().add(i * 16) as *const __m256i);
                    s[n] = _mm256_sub_epi32(s[n], _mm256_slli_epi32(_mm256_madd_epi16(sc16, bs), 2));
                }
            } else if ubias(T) != 0 {
                // the grid formats in the unsigned form (see `ubias`): the activation is read straight into `maddubs`
                let (dd, w, scv, scb) = prep_u::<T>(blk);
                d = dd;
                dmin = 0.0;
                // the block after the next one (a prefetch never faults; the pointer may point past the row)
                _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(2 * bb) as *const i8);
                for c in 0..C {
                    for n in 0..N {
                        let xv = _mm256_loadu_si256(xp[n].add(32 * c) as *const __m256i);
                        s[n] = _mm256_add_epi32(s[n], _mm256_madd_epi16(_mm256_maddubs_epi16(w[c], xv), scv[c]));
                    }
                }
                // - B * sum_g sc[g] * bsum[g]
                for n in 0..N {
                    let bs = _mm256_loadu_si256(a[n].bsums.as_ptr().add(i * 16) as *const __m256i);
                    s[n] = _mm256_sub_epi32(s[n], _mm256_madd_epi16(scb, bs));
                }
            } else {
                let (mut sc, mut min) = ([0i16; 16], [0i16; 16]);
                (d, dmin) = scales::<T>(blk, &mut sc, &mut min);
                for c in 0..C {
                    let w = chunk::<T, true>(blk, c);
                    let abs = _mm256_abs_epi8(w);
                    let scv = _mm256_set_m128i(_mm_set1_epi16(sc[2 * c + 1]), _mm_set1_epi16(sc[2 * c]));
                    for n in 0..N {
                        let xv = _mm256_loadu_si256(xp[n].add(32 * c) as *const __m256i);
                        // |w| (unsigned, <= 127) times x with the sign of w: pairs fit in i16
                        let p = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(xv, w));
                        s[n] = _mm256_add_epi32(s[n], _mm256_madd_epi16(p, scv));
                    }
                }
            }
            let has_min = T == T_Q2K;
            if N == 8 {
                let sums = _mm256_cvtepi32_ps(reduce8(&s));
                let mut t = _mm256_mul_ps(_mm256_set1_ps(d), sums);
                if has_min {
                    t = _mm256_sub_ps(t, _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(reduce8(&m))));
                }
                let g = |n: usize| *a[n.min(N - 1)].d.get_unchecked(i);
                let dx = _mm256_set_ps(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                accv8 = _mm256_add_ps(accv8, _mm256_mul_ps(dx, t));
            } else if N == 4 {
                let sums = _mm_cvtepi32_ps(reduce4(&s));
                let mut t = _mm_mul_ps(_mm_set1_ps(d), sums);
                if has_min {
                    t = _mm_sub_ps(t, _mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(reduce4(&m))));
                }
                let g = |n: usize| *a[n.min(N - 1)].d.get_unchecked(i);
                let dx = _mm_set_ps(g(3), g(2), g(1), g(0));
                accv4 = _mm_add_ps(accv4, _mm_mul_ps(dx, t));
            } else {
                for n in 0..N {
                    let (sum, summ) = if has_min {
                        // both sums in one tree: lane 0 = sum, lane 1 = summ
                        let x = _mm256_hadd_epi32(s[n], m[n]);
                        let x = _mm256_hadd_epi32(x, x);
                        let y = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
                        (_mm_cvtsi128_si32(y), _mm_extract_epi32(y, 1))
                    } else {
                        (hsum_i32(s[n]), 0)
                    };
                    acc[n] += a[n].d[i] * (d * sum as f32 - dmin * summ as f32);
                }
            }
        }
        if N == 8 {
            let mut out = [0f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), accv8);
            for n in 0..N {
                acc[n] = out[n];
            }
        } else if N == 4 {
            let mut out = [0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), accv4);
            for n in 0..N {
                acc[n] = out[n];
            }
        }
        acc
    }

    /// Like [`dot`] with `N = 8`, for `a.len()` = 8, 16, 24 or 32 activations in ONE pass: each block of the row is decoded once (the
    /// 8 chunks of int8 weights and the scale vectors are kept on the stack) and then multiplied by every group of 8 activations.
    /// Per activation the integer sum of a block is exact and the float step `acc += dx * (d * sum)` is the same operation in the
    /// same block order as in `dot`, so `out[k]` is bit-identical to `dot::<8>` (and to `dot::<1>`) of activation `k`.
    /// `T` is one of the IQ formats with 256-element blocks and no minimum term (not Q2_K, not IQ4_NL).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_wide<const T: u8, const C: usize>(row: &[u8], a: &[&Act], out: &mut [f32]) {
        let (be, bb) = shape(T);
        debug_assert_eq!(C, be / 32);
        let m = a.len();
        assert!(m >= 8 && m % 8 == 0 && m <= 32 && out.len() >= m);
        let nb = row.len() / bb;
        // the grid formats use the unsigned form (see `ubias`): it needs the sums of 16 activations
        let u = ubias(T) != 0;
        for x in a {
            assert!(x.q.len() >= nb * be && x.d.len() >= nb && (!u || x.bsums.len() >= nb * 16));
        }
        let (p1, p2, p3, p5) = (plant(1), plant(2), plant(3), plant(5));
        let ng = m / 8;
        let mut accv = [_mm256_setzero_ps(); 4];
        for (i, blk) in row.chunks_exact(bb).enumerate() {
            let mut w = [_mm256_setzero_si256(); C];
            let mut scv = [_mm256_setzero_si256(); C];
            let mut scb = _mm256_setzero_si256();
            let d: f32;
            if u {
                let (dd, ww, ss, sb) = prep_u::<T>(blk);
                d = dd;
                scb = sb;
                for c in 0..C {
                    w[c] = ww[c];
                    scv[c] = ss[c];
                }
                // planted defect 1 (also here): the scale of the last chunk is the one before it
                if p1 {
                    scv[C - 1] = scv[C - 2];
                }
            } else {
                let (mut sc, mut min) = ([0i16; 16], [0i16; 16]);
                d = scales::<T>(blk, &mut sc, &mut min).0;
                for c in 0..C {
                    w[c] = chunk::<T, true>(blk, c);
                    let hi = if p1 && c == C - 1 { sc[2 * c] } else { sc[2 * c + 1] };
                    scv[c] = _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(sc[2 * c]));
                }
            }
            if p5 && i == 0 {
                continue;
            }
            let dv = _mm256_set1_ps(d);
            for gi in 0..ng {
                let base = if p2 && gi > 0 { 0 } else { 8 * gi };
                let xp: [*const i8; 8] = std::array::from_fn(|n| a[base + n].q.as_ptr().add(i * be));
                let mut s = [_mm256_setzero_si256(); 8];
                if u {
                    for c in 0..C {
                        for n in 0..8 {
                            let xv = _mm256_loadu_si256(xp[n].add(32 * c) as *const __m256i);
                            // (w + B) unsigned times x: pairs fit in i16
                            s[n] = _mm256_add_epi32(s[n], _mm256_madd_epi16(_mm256_maddubs_epi16(w[c], xv), scv[c]));
                        }
                    }
                    for n in 0..8 {
                        let bs = _mm256_loadu_si256(a[base + n].bsums.as_ptr().add(i * 16) as *const __m256i);
                        s[n] = _mm256_sub_epi32(s[n], _mm256_madd_epi16(scb, bs));
                    }
                } else {
                    for c in 0..C {
                        let abs = _mm256_abs_epi8(w[c]);
                        for n in 0..8 {
                            let xv = _mm256_loadu_si256(xp[n].add(32 * c) as *const __m256i);
                            // |w| (unsigned, <= 127) times x with the sign of w: pairs fit in i16
                            let p = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(xv, w[c]));
                            s[n] = _mm256_add_epi32(s[n], _mm256_madd_epi16(p, scv[c]));
                        }
                    }
                }
                let t = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(reduce8(&s)));
                let g = |n: usize| *a[if p3 { 8 * gi } else { 8 * gi + n }].d.get_unchecked(i);
                let dx = _mm256_set_ps(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                accv[gi] = _mm256_add_ps(accv[gi], _mm256_mul_ps(dx, t));
            }
        }
        for gi in 0..ng {
            _mm256_storeu_ps(out.as_mut_ptr().add(8 * gi), accv[gi]);
        }
    }

    /// The decoder and multiply as they were before the Q2_K/Q3_K work (kept as the oracle and as the baseline of the
    /// benchmark; the tests require its results to be bit-identical to [`dot`]).
    #[cfg(test)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_prev<const N: usize, const T: u8, const C: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
        let (be, bb) = shape(T);
        debug_assert_eq!(C, be / 32);
        let nb = row.len() / bb;
        check_lengths(&a, nb, be, T == T_Q2K);
        let mut acc = [0f32; N];
        for (i, blk) in row.chunks_exact(bb).enumerate() {
            let (mut sc, mut min) = ([0i16; 16], [0i16; 16]);
            let (d, dmin) = scales::<T>(blk, &mut sc, &mut min);
            let mut w = [_mm256_setzero_si256(); C];
            let mut abs = [_mm256_setzero_si256(); C];
            let mut scv = [_mm256_setzero_si256(); C];
            for c in 0..C {
                w[c] = chunk::<T, false>(blk, c);
                abs[c] = _mm256_abs_epi8(w[c]);
                scv[c] = _mm256_set_m128i(_mm_set1_epi16(sc[2 * c + 1]), _mm_set1_epi16(sc[2 * c]));
            }
            for n in 0..N {
                let x = a[n].q.as_ptr().add(i * be);
                let mut s = _mm256_setzero_si256();
                for c in 0..C {
                    let xv = _mm256_loadu_si256(x.add(32 * c) as *const __m256i);
                    // |w| (unsigned, <= 127) times x with the sign of w: pairs fit in i16
                    let p = _mm256_maddubs_epi16(abs[c], _mm256_sign_epi8(xv, w[c]));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(p, scv[c]));
                }
                let sum = hsum_i32(s);
                let summ = if T == T_Q2K {
                    let b = _mm256_loadu_si256(a[n].bsums.as_ptr().add(i * 16) as *const __m256i);
                    hsum_i32(_mm256_madd_epi16(_mm256_loadu_si256(min.as_ptr() as *const __m256i), b))
                } else {
                    0
                };
                acc[n] += a[n].d[i] * (d * sum as f32 - dmin * summ as f32);
            }
        }
        acc
    }

    #[inline(always)]
    unsafe fn hsum_i32(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) fn has_avx2() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| (!crate::native::force_generic() && std::is_x86_feature_detected!("avx2")) && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c"))
}

/// One row of weights times 8, 16, 24 or 32 activations in a single pass (each block decoded once for all of them), for the IQ
/// formats with 256-element blocks other than IQ4_NL, on AVX2. Returns `false` (and writes nothing) when it does not apply: the
/// caller then uses `dot::<8>` in groups. The results are bit-identical to those (see `dot_wide` in `x86`).
pub(super) fn dot_wide(dtype: Dtype, row: &[u8], a: &[&Act], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 8 && a.len() % 8 == 0 && a.len() <= 32 && out.len() >= a.len() && has_avx2() {
            macro_rules! go {
                ($t:ident) => {{
                    // SAFETY: only called after AVX2, FMA and F16C were detected; lengths are asserted inside.
                    unsafe { x86::dot_wide::<$t, 8>(row, a, out) };
                    return true;
                }};
            }
            match dtype {
                Dtype::IQ4XS => go!(T_IQ4XS),
                Dtype::IQ3XXS => go!(T_IQ3XXS),
                Dtype::IQ3S => go!(T_IQ3S),
                Dtype::IQ2XXS => go!(T_IQ2XXS),
                Dtype::IQ2XS => go!(T_IQ2XS),
                Dtype::IQ2S => go!(T_IQ2S),
                Dtype::IQ1S => go!(T_IQ1S),
                Dtype::IQ1M => go!(T_IQ1M),
                _ => {}
            }
        }
    }
    let _ = (&dtype, &row, &a, &out);
    false
}

/// The scalar kernel of Q2_K and Q3_K on every CPU, whatever the features: the oracle that the NEON kernels
/// (`neon.rs`) must equal bit for bit, in their runtime self-test and in the emulated tests.
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
pub(super) fn dot_generic<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::Q2K => dot_scalar::<N, T_Q2K>(row, a),
        Dtype::Q3K => dot_scalar::<N, T_Q3K>(row, a),
        _ => unreachable!("only Q2_K and Q3_K have a NEON kernel"),
    }
}

/// The scalar kernel of any IQ4_XS / grid format on every CPU: the oracle of the tests (the AVX2 kernels, the unsigned form and the repacked
/// layout of `repack_iq.rs` must equal it bit for bit).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn dot_reference<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::IQ4XS => dot_scalar::<N, T_IQ4XS>(row, a),
        Dtype::IQ3XXS => dot_scalar::<N, T_IQ3XXS>(row, a),
        Dtype::IQ3S => dot_scalar::<N, T_IQ3S>(row, a),
        Dtype::IQ2XXS => dot_scalar::<N, T_IQ2XXS>(row, a),
        Dtype::IQ2XS => dot_scalar::<N, T_IQ2XS>(row, a),
        Dtype::IQ2S => dot_scalar::<N, T_IQ2S>(row, a),
        Dtype::IQ1S => dot_scalar::<N, T_IQ1S>(row, a),
        Dtype::IQ1M => dot_scalar::<N, T_IQ1M>(row, a),
        _ => unreachable!("not an IQ4_XS or grid format"),
    }
}

/// One row of weights times `N` activations. `dtype.is_ik()` must hold.
pub(super) fn dot<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    macro_rules! run {
        ($t:ident, $c:expr) => {{
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() {
                    // SAFETY: only called after AVX2, FMA and F16C were detected; lengths are asserted inside.
                    return unsafe { x86::dot::<N, $t, $c>(row, a) };
                }
            }
            dot_scalar::<N, $t>(row, a)
        }};
    }
    match dtype {
        Dtype::Q2K => run!(T_Q2K, 8),
        Dtype::Q3K => run!(T_Q3K, 8),
        // IQ4_NL: with AVX2 the kernel is in kernels.rs (shared shape with Q4_0); only the scalar path lives here
        Dtype::IQ4NL => dot_scalar::<N, T_IQ4NL>(row, a),
        Dtype::IQ4XS => run!(T_IQ4XS, 8),
        Dtype::IQ3XXS => run!(T_IQ3XXS, 8),
        Dtype::IQ3S => run!(T_IQ3S, 8),
        Dtype::IQ2XXS => run!(T_IQ2XXS, 8),
        Dtype::IQ2XS => run!(T_IQ2XS, 8),
        Dtype::IQ2S => run!(T_IQ2S, 8),
        Dtype::IQ1S => run!(T_IQ1S, 8),
        Dtype::IQ1M => run!(T_IQ1M, 8),
        _ => unreachable!("not a Q2_K/Q3_K/IQ format"),
    }
}

#[cfg(test)]
#[path = "quant_ik_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "quant_ik_speed_tests.rs"]
mod speed_tests;
