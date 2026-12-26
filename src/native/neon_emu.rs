//! Emulação em software das poucas instruções NEON que os kernels de `neon.rs` usam.
//!
//! Só existe em testes fora do ARM64: permite executar aqui (no x86) a lógica dos kernels NEON —
//! índices, deslocamentos, ordem das lanes, sinais — contra a referência em float, sem ter hardware
//! ARM. Cada função segue a definição da instrução ARM de mesmo nome. Não é código de produção.
#![allow(non_camel_case_types)]

pub type int8x8_t = [i8; 8];
pub type uint8x8_t = [u8; 8];
pub type int8x16_t = [i8; 16];
pub type uint8x16_t = [u8; 16];
pub type int16x8_t = [i16; 8];
pub type int32x4_t = [i32; 4];
pub type float32x4_t = [f32; 4];

pub unsafe fn vld1q_s8(p: *const i8) -> int8x16_t {
    let mut r = [0i8; 16];
    for i in 0..16 {
        r[i] = *p.add(i);
    }
    r
}

pub unsafe fn vld1q_u8(p: *const u8) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = *p.add(i);
    }
    r
}

pub fn vdupq_n_s32(v: i32) -> int32x4_t {
    [v; 4]
}
pub fn vdupq_n_f32(v: f32) -> float32x4_t {
    [v; 4]
}
pub fn vdupq_n_s8(v: i8) -> int8x16_t {
    [v; 16]
}
pub fn vdupq_n_u8(v: u8) -> uint8x16_t {
    [v; 16]
}
pub fn vdup_n_u8(v: u8) -> uint8x8_t {
    [v; 8]
}

/// `vcombine_u8(lo, hi)`: as 8 lanes de `lo` seguidas das 8 de `hi`.
pub fn vcombine_u8(lo: uint8x8_t, hi: uint8x8_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    r[..8].copy_from_slice(&lo);
    r[8..].copy_from_slice(&hi);
    r
}

pub fn vandq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] & b[i];
    }
    r
}

pub fn vorrq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] | b[i];
    }
    r
}

/// Deslocamento lógico à direita por constante, por lane.
pub fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] >> N;
    }
    r
}

/// Deslocamento à esquerda por constante, por lane (descarta os bits que saem).
pub fn vshlq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] << N;
    }
    r
}

/// Subtração por lane com wraparound (como a instrução).
pub fn vsubq_s8(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    let mut r = [0i8; 16];
    for i in 0..16 {
        r[i] = a[i].wrapping_sub(b[i]);
    }
    r
}

pub fn vreinterpretq_s8_u8(a: uint8x16_t) -> int8x16_t {
    let mut r = [0i8; 16];
    for i in 0..16 {
        r[i] = a[i] as i8;
    }
    r
}

/// `vcgeq_u8(a, b)` (CMHS): a lane is 0xFF when a >= b (unsigned), 0 otherwise.
pub fn vcgeq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    std::array::from_fn(|i| if a[i] >= b[i] { 0xFF } else { 0 })
}

/// `vmulq_u8(a, b)` (MUL): the low 8 bits of every product.
pub fn vmulq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    std::array::from_fn(|i| a[i].wrapping_mul(b[i]))
}

/// `vtstq_u8`: cada lane vira 0xFF se `(a & b) != 0`, senão 0.
pub fn vtstq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = if a[i] & b[i] != 0 { 0xFF } else { 0 };
    }
    r
}

pub fn vget_low_s8(a: int8x16_t) -> int8x8_t {
    let mut r = [0i8; 8];
    r.copy_from_slice(&a[..8]);
    r
}

/// `vqtbl1q_s8(t, idx)`: table lookup, lane i = t[idx[i]]; an index >= 16 gives 0 (as the instruction does).
pub fn vqtbl1q_s8(t: int8x16_t, idx: uint8x16_t) -> int8x16_t {
    let mut r = [0i8; 16];
    for i in 0..16 {
        r[i] = if idx[i] < 16 { t[idx[i] as usize] } else { 0 };
    }
    r
}

#[allow(dead_code)]
/// `vqtbl1q_u8(t, idx)` (TBL): the same lookup on unsigned bytes.
pub fn vqtbl1q_u8(t: uint8x16_t, idx: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = if idx[i] < 16 { t[idx[i] as usize] } else { 0 };
    }
    r
}

#[allow(dead_code)]
/// `vbicq_u8(a, b)` (BIC): a AND NOT b.
pub fn vbicq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] & !b[i];
    }
    r
}

/// Multiplicação alargada 8×8 → 16 bits, por lane.
pub fn vmull_s8(a: int8x8_t, b: int8x8_t) -> int16x8_t {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = a[i] as i16 * b[i] as i16;
    }
    r
}

/// Como `vmull_s8`, mas sobre as 8 lanes ALTAS dos dois vetores de 16.
pub fn vmull_high_s8(a: int8x16_t, b: int8x16_t) -> int16x8_t {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = a[8 + i] as i16 * b[8 + i] as i16;
    }
    r
}

/// `vpadalq_s16(acc, b)`: acc[i] += b[2i] + b[2i+1] (soma de pares adjacentes, alargada para 32 bits).
pub fn vpadalq_s16(acc: int32x4_t, b: int16x8_t) -> int32x4_t {
    let mut r = acc;
    for i in 0..4 {
        r[i] = r[i].wrapping_add(b[2 * i] as i32 + b[2 * i + 1] as i32);
    }
    r
}

/// `vdotq_s32(acc, a, b)` (`sdot`, FEAT_DotProd): lane i = acc[i] + a[4i]*b[4i] + a[4i+1]*b[4i+1] + a[4i+2]*b[4i+2] + a[4i+3]*b[4i+3],
/// int8 x int8 products widened to int32 (wrapping add, like the instruction).
pub fn vdotq_s32(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    for i in 0..4 {
        for j in 0..4 {
            r[i] = r[i].wrapping_add(a[4 * i + j] as i32 * b[4 * i + j] as i32);
        }
    }
    r
}

/// `vmlaq_n_s32(a, b, n)`: a[i] + b[i] * n.
pub fn vmlaq_n_s32(a: int32x4_t, b: int32x4_t, n: i32) -> int32x4_t {
    let mut r = [0i32; 4];
    for i in 0..4 {
        r[i] = a[i].wrapping_add(b[i].wrapping_mul(n));
    }
    r
}

pub fn vaddvq_s32(a: int32x4_t) -> i32 {
    a[0].wrapping_add(a[1]).wrapping_add(a[2]).wrapping_add(a[3])
}

pub fn vcvtq_f32_s32(a: int32x4_t) -> float32x4_t {
    [a[0] as f32, a[1] as f32, a[2] as f32, a[3] as f32]
}

/// `vfmaq_n_f32(a, b, n)`: a[i] + b[i] * n (multiplicação-soma fundida).
pub fn vfmaq_n_f32(a: float32x4_t, b: float32x4_t, n: f32) -> float32x4_t {
    [b[0].mul_add(n, a[0]), b[1].mul_add(n, a[1]), b[2].mul_add(n, a[2]), b[3].mul_add(n, a[3])]
}

pub fn vaddvq_f32(a: float32x4_t) -> f32 {
    (a[0] + a[1]) + (a[2] + a[3])
}

// ---- Emulation of the instructions used by `neon_repack.rs` (ARM64 repacked kernels). Same rule as above: each function
// follows the definition of the ARM instruction of the same name; plain arrays, lane order as in the manual. ----

pub type int16x4_t = [i16; 4];

pub unsafe fn vld1_s8(p: *const i8) -> int8x8_t {
    let mut r = [0i8; 8];
    for i in 0..8 {
        r[i] = *p.add(i);
    }
    r
}

/// `vcombine_s8(lo, hi)`: the 8 lanes of `lo` followed by the 8 of `hi`.
pub fn vcombine_s8(lo: int8x8_t, hi: int8x8_t) -> int8x16_t {
    let mut r = [0i8; 16];
    r[..8].copy_from_slice(&lo);
    r[8..].copy_from_slice(&hi);
    r
}

/// `vzip1_s8(a, b)` (ZIP1, 8 lanes): a0 b0 a1 b1 a2 b2 a3 b3.
pub fn vzip1_s8(a: int8x8_t, b: int8x8_t) -> int8x8_t {
    [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]]
}

/// `vzip2_s8(a, b)` (ZIP2, 8 lanes): a4 b4 a5 b5 a6 b6 a7 b7.
pub fn vzip2_s8(a: int8x8_t, b: int8x8_t) -> int8x8_t {
    [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]]
}

/// `vmovl_s8` (SXTL): sign-extends 8 lanes to 16 bits.
pub fn vmovl_s8(a: int8x8_t) -> int16x8_t {
    let mut r = [0i16; 8];
    for i in 0..8 {
        r[i] = a[i] as i16;
    }
    r
}

pub fn vget_low_s16(a: int16x8_t) -> int16x4_t {
    [a[0], a[1], a[2], a[3]]
}

/// `vmovl_s16` (SXTL): sign-extends 4 lanes to 32 bits.
pub fn vmovl_s16(a: int16x4_t) -> int32x4_t {
    [a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32]
}

/// `vmovl_high_s16` (SXTL2): sign-extends the 4 high lanes of 8 to 32 bits.
pub fn vmovl_high_s16(a: int16x8_t) -> int32x4_t {
    [a[4] as i32, a[5] as i32, a[6] as i32, a[7] as i32]
}

/// `vmlaq_s32(a, b, c)`: a[i] + b[i] * c[i] (wrapping, like the instruction).
pub fn vmlaq_s32(a: int32x4_t, b: int32x4_t, c: int32x4_t) -> int32x4_t {
    let mut r = [0i32; 4];
    for i in 0..4 {
        r[i] = a[i].wrapping_add(b[i].wrapping_mul(c[i]));
    }
    r
}

/// `vpaddq_s32(a, b)` (ADDP): [a0 + a1, a2 + a3, b0 + b1, b2 + b3].
pub fn vpaddq_s32(a: int32x4_t, b: int32x4_t) -> int32x4_t {
    [a[0].wrapping_add(a[1]), a[2].wrapping_add(a[3]), b[0].wrapping_add(b[1]), b[2].wrapping_add(b[3])]
}

/// `vuzp1q_s32(a, b)` (UZP1): the even lanes of a then of b: [a0, a2, b0, b2].
pub fn vuzp1q_s32(a: int32x4_t, b: int32x4_t) -> int32x4_t {
    [a[0], a[2], b[0], b[2]]
}

/// `vuzp2q_s32(a, b)` (UZP2): the odd lanes of a then of b: [a1, a3, b1, b3].
pub fn vuzp2q_s32(a: int32x4_t, b: int32x4_t) -> int32x4_t {
    [a[1], a[3], b[1], b[3]]
}

/// `vmmlaq_s32(acc, a, b)` (`smmla`, FEAT_I8MM): `a` is a 2x8 int8 matrix (row 0 = lanes 0..8, row 1 = lanes 8..16), `b` is
/// the same shape; the result is the 2x2 int32 matrix acc + a * b^T, row-major:
/// [acc0 + a_row0.b_row0, acc1 + a_row0.b_row1, acc2 + a_row1.b_row0, acc3 + a_row1.b_row1]. Wrapping int32 add.
pub fn vmmlaq_s32(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    for i in 0..2 {
        for j in 0..2 {
            let mut s = 0i32;
            for k in 0..8 {
                s = s.wrapping_add(a[8 * i + k] as i32 * b[8 * j + k] as i32);
            }
            r[2 * i + j] = r[2 * i + j].wrapping_add(s);
        }
    }
    r
}

/// `vld1q_f32`: unaligned load of 4 floats (the instruction has no alignment requirement).
pub unsafe fn vld1q_f32(p: *const f32) -> float32x4_t {
    [p.read_unaligned(), p.add(1).read_unaligned(), p.add(2).read_unaligned(), p.add(3).read_unaligned()]
}

pub unsafe fn vst1q_f32(p: *mut f32, v: float32x4_t) {
    for i in 0..4 {
        p.add(i).write_unaligned(v[i]);
    }
}

pub fn vmulq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

pub fn vsubq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

pub fn vaddq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// `vmulq_n_f32(a, n)`: a[i] * n (an ordinary multiplication, not fused).
pub fn vmulq_n_f32(a: float32x4_t, n: f32) -> float32x4_t {
    [a[0] * n, a[1] * n, a[2] * n, a[3] * n]
}

/// `vfmaq_f32(a, b, c)`: a + b * c, fused (one rounding), lane by lane.
pub fn vfmaq_f32(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
    [b[0].mul_add(c[0], a[0]), b[1].mul_add(c[1], a[1]), b[2].mul_add(c[2], a[2]), b[3].mul_add(c[3], a[3])]
}

// ---- Emulation of the instructions used by `neon_attn.rs` (the f16 KV-cache attention). Same rule: plain arrays, lane order as in the manual. ----

#[allow(dead_code)] // used by neon_attn.rs (its own copy of this file); unused in the kernels copy
/// `vpaddq_f32(a, b)` (`faddp`): pairwise sums, [a0+a1, a2+a3, b0+b1, b2+b3].
pub fn vpaddq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    [a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3]]
}

#[allow(dead_code)]
/// `vgetq_lane_f32::<L>(a)`: lane L as a scalar.
pub fn vgetq_lane_f32<const L: i32>(a: float32x4_t) -> f32 {
    a[L as usize]
}

// ---- Emulation of the instructions used by `neon_ik.rs` (the NEON kernels of the IQ formats), in addition to `vtstq_u8`, `vqtbl1q_s8`,
// `vcombine_u8`, `vdup_n_u8`, `vsubq_s8`, `vreinterpretq_s8_u8`, `vcombine_s8` and `vmlaq_n_s32` above. Same rule: plain arrays, lane order as in the manual. ----

#[allow(dead_code)]
/// `veorq_u8(a, b)` (EOR): a XOR b.
pub fn veorq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] ^ b[i];
    }
    r
}

#[allow(dead_code)]
/// `vreinterpretq_u8_s8(a)`: the same 128 bits seen as unsigned bytes.
pub fn vreinterpretq_u8_s8(a: int8x16_t) -> uint8x16_t {
    let mut r = [0u8; 16];
    for i in 0..16 {
        r[i] = a[i] as u8;
    }
    r
}

#[allow(dead_code)]
/// `vshlq_n_s8::<N>(a)` (SHL by immediate): lane << N, the bits that leave the byte are dropped (wrapping, no saturation).
pub fn vshlq_n_s8<const N: i32>(a: int8x16_t) -> int8x16_t {
    let mut r = [0i8; 16];
    for i in 0..16 {
        r[i] = ((a[i] as u8) << N) as i8;
    }
    r
}

#[allow(dead_code)]
/// `vaddq_s8(a, b)` (ADD): lane sum with wraparound.
pub fn vaddq_s8(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    let mut r = [0i8; 16];
    for i in 0..16 {
        r[i] = a[i].wrapping_add(b[i]);
    }
    r
}

#[allow(dead_code)]
/// `vshlq_u8(a, n)` (USHL): every lane shifted by its own signed count, left when positive and right when negative (logical, zeros enter);
/// a count of 8 or more either way gives 0.
pub fn vshlq_u8(a: uint8x16_t, n: int8x16_t) -> uint8x16_t {
    std::array::from_fn(|i| match n[i] {
        s if s >= 8 || s <= -8 => 0,
        s if s >= 0 => a[i] << s,
        s => a[i] >> -s,
    })
}

#[allow(dead_code)]
/// `vdup_n_s8(v)`: 8 lanes, all `v`.
pub fn vdup_n_s8(v: i8) -> int8x8_t {
    [v; 8]
}
