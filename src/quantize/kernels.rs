//! Row quantizers (f32 -> ggml block formats): Q8_0, Q4_0, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K here; Q4_1, Q2_K, Q3_K and
//! IQ4_NL (and every format with an importance matrix) in `kernels_more.rs`.
//!
//! Ported to Rust from ggml's reference quantizers (`quantize_row_*_ref` and the `make_q*_quants` helpers of
//! ggml/src/ggml-quants.c, llama.cpp tags b12606 and b13526, MIT licence, (c) 2023-2026 The ggml authors; see
//! THIRD-PARTY-NOTICES.txt). Without `qw` this is the path `llama-quantize` takes when no importance matrix is given
//! (`quant_weights == NULL`); with `qw` it is the `*_impl` path (D455: the b13526 sources weight Q4_0, Q5_0, Q4_1 and Q5_1 too).
//!
//! The float operations keep the order and the f32 precision of the C code (no fused multiply-add, no reassociation),
//! because the goal is a result bit-identical to ggml's. Every block is independent, so any split of the work across
//! threads gives the same bytes. Plain scalar code: it compiles on every target.

use super::{iq1, iq2, iq3, kernels_more as more, plant};
use crate::native::{f16::f32_to_f16, gguf::Dtype};

pub(super) const GROUP_MAX_EPS: f32 = 1e-15;

/// ggml's `nearest_int`: round to nearest even by the magic-number trick (valid for |x| <= 4194303).
#[inline(always)]
pub(super) fn nearest_int(x: f32) -> i32 {
    let v = x + 12582912.0;
    ((v.to_bits() as i32) & 0x007f_ffff) - 0x0040_0000
}

#[inline(always)]
pub(super) fn put_f16(dst: &mut [u8], v: f32) {
    dst[..2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
}

#[inline(always)]
pub(super) fn get_f16(dst: &[u8]) -> f32 {
    crate::native::quant::f16_to_f32(u16::from_le_bytes([dst[0], dst[1]]))
}

/// ggml type id (the number stored in a GGUF tensor-info entry) of the formats this module can produce.
pub fn ggml_id(d: Dtype) -> u32 {
    match d {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::Q4_0 => 2,
        Dtype::Q4_1 => 3,
        Dtype::Q5_0 => 6,
        Dtype::Q5_1 => 7,
        Dtype::Q8_0 => 8,
        Dtype::Q2K => 10,
        Dtype::Q3K => 11,
        Dtype::Q4K => 12,
        Dtype::Q5K => 13,
        Dtype::Q6K => 14,
        Dtype::IQ2XXS => 16,
        Dtype::IQ2XS => 17,
        Dtype::IQ3XXS => 18,
        Dtype::IQ1S => 19,
        Dtype::IQ4NL => 20,
        Dtype::IQ3S => 21,
        Dtype::IQ2S => 22,
        Dtype::IQ4XS => 23,
        Dtype::IQ1M => 29,
        Dtype::BF16 => 30,
        Dtype::MXFP4 => 39,
        // read-only format of `native/nvfp4.rs` (no quantizer; not in `from_ggml_id`)
        Dtype::NVFP4 => 40,
        // read-only formats of `native/lowbit.rs` (no quantizer; not in `from_ggml_id`)
        Dtype::Q1_0 => 41,
        Dtype::Q2_0 => 42,
        Dtype::PTQ1_0 => 143,
        Dtype::PQ2_0 => 142,
        Dtype::TQ1_0 => 34,
        Dtype::TQ2_0 => 35,
    }
}

/// The inverse of `ggml_id`.
pub fn from_ggml_id(t: u32) -> Option<Dtype> {
    const ALL: [Dtype; 24] = [
        Dtype::Q2_0,
        Dtype::F32,
        Dtype::F16,
        Dtype::Q4_0,
        Dtype::Q4_1,
        Dtype::Q5_0,
        Dtype::Q5_1,
        Dtype::Q8_0,
        Dtype::Q2K,
        Dtype::Q3K,
        Dtype::Q4K,
        Dtype::Q5K,
        Dtype::Q6K,
        Dtype::IQ2XXS,
        Dtype::IQ2XS,
        Dtype::IQ3XXS,
        Dtype::IQ1S,
        Dtype::IQ4NL,
        Dtype::IQ3S,
        Dtype::IQ2S,
        Dtype::IQ4XS,
        Dtype::IQ1M,
        Dtype::BF16,
        Dtype::MXFP4,
    ];
    ALL.into_iter().find(|d| ggml_id(*d) == t)
}

/// True for the block formats that hold quantized weights (everything but F32/F16/BF16).
pub fn is_quantized(d: Dtype) -> bool {
    !matches!(d, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

/// Bytes of one row of `n` elements.
pub fn row_size(d: Dtype, n: usize) -> usize {
    let (be, bb) = d.block();
    n / be * bb
}

/// The formats `quantize_row` can write.
pub fn can_produce(d: Dtype) -> bool {
    matches!(
        d,
        Dtype::Q4_0
            | Dtype::Q4_1
            | Dtype::Q5_0
            | Dtype::Q5_1
            | Dtype::Q8_0
            | Dtype::Q2_0
            | Dtype::Q2K
            | Dtype::Q3K
            | Dtype::Q4K
            | Dtype::Q5K
            | Dtype::Q6K
            | Dtype::IQ4NL
            | Dtype::IQ2XXS
            | Dtype::IQ2XS
            | Dtype::IQ2S
            | Dtype::IQ3XXS
            | Dtype::IQ3S
            | Dtype::IQ1S
            | Dtype::IQ1M
    )
}

/// Quantizes `x` (a whole number of blocks) into `out` (`row_size(d, x.len())` bytes), without an importance matrix.
pub fn quantize_row(d: Dtype, x: &[f32], out: &mut [u8]) {
    quantize_row_w(d, x, None, out)
}

/// Quantizes one ROW `x` (a whole number of blocks) into `out`. `qw`: the importance weights of the columns of this row
/// (same length as `x`; for a MoE tensor the slice of the expert the row belongs to), exactly what `llama-quantize` passes
/// as `quant_weights`. Q8_0 ignores it, as in ggml. `x` must be the whole row: Q4_0, Q5_0, Q4_1 and Q5_1 take the mean
/// square of the row (`sigma2`) when weights are given.
pub fn quantize_row_w(d: Dtype, x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    let (be, bb) = d.block();
    debug_assert!(x.len() % be == 0 && out.len() == x.len() / be * bb);
    let qw = if plant(1) { None } else { qw }; // planted: the weights are dropped
    if let Some(w) = qw {
        debug_assert_eq!(w.len(), x.len());
    }
    if matches!(d, Dtype::IQ2XXS | Dtype::IQ2XS | Dtype::IQ2S | Dtype::IQ3XXS | Dtype::IQ3S | Dtype::IQ1S | Dtype::IQ1M) {
        // The IQ formats work on whole rows (each block of 256 reads its own part of the weights). IQ2_XXS, IQ2_XS and IQ1_S need
        // importance weights (the C code asserts them and the planner refuses to start without a matrix); unit weights only keep a
        // direct call without them from failing.
        let unit: Vec<f32>;
        let wreq: &[f32] = match qw {
            Some(w) => w,
            None => {
                unit = vec![1.0f32; x.len()];
                &unit
            }
        };
        match d {
            Dtype::IQ2XXS => iq2::xxs_row(x, wreq, out),
            Dtype::IQ2XS => iq2::row16(true, x, Some(wreq), out),
            Dtype::IQ2S => iq2::row16(false, x, qw, out),
            Dtype::IQ3XXS => iq3::xxs_row(x, qw, out),
            Dtype::IQ3S => iq3::s_row(x, qw, out),
            Dtype::IQ1S => iq1::s_row(x, wreq, out),
            _ => iq1::m_row(x, qw, out),
        }
        return;
    }
    match (d, qw) {
        (Dtype::Q4_0 | Dtype::Q5_0 | Dtype::Q4_1 | Dtype::Q5_1, Some(w)) => more::legacy_weighted(d, x, w, out),
        _ => {
            for (i, (xb, ob)) in x.chunks_exact(be).zip(out.chunks_exact_mut(bb)).enumerate() {
                let wb = qw.map(|w| &w[i * be..(i + 1) * be]);
                match d {
                    Dtype::Q8_0 => q8_0(xb, ob),
                    Dtype::Q2_0 => super::q2_0::q2_0(xb, ob),
                    Dtype::Q4_0 => q4_0(xb, ob),
                    Dtype::Q5_0 => q5_0(xb, ob),
                    Dtype::Q5_1 => q5_1(xb, ob),
                    Dtype::Q4_1 => more::q4_1_ref(xb, ob),
                    Dtype::Q4K => q45_k(xb, wb, ob, false),
                    Dtype::Q5K => q45_k(xb, wb, ob, true),
                    Dtype::Q6K => q6_k(xb, wb, ob),
                    Dtype::Q2K => more::q2_k(xb, wb, ob),
                    Dtype::Q3K => more::q3_k(xb, wb, ob),
                    Dtype::IQ4NL => more::iq4_nl(xb, wb, ob),
                    _ => unreachable!("quantize_row: format not supported"),
                }
            }
        }
    }
}

fn q8_0(x: &[f32], y: &mut [u8]) {
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(y, d);
    for j in 0..32 {
        y[2 + j] = (x[j] * id).round() as i8 as u8;
    }
}

fn q4_0(x: &[f32], y: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(y, d);
    for j in 0..16 {
        let x0 = x[j] * id;
        let x1 = x[16 + j] * id;
        let xi0 = ((x0 + 8.5) as i8).min(15) as u8;
        let xi1 = ((x1 + 8.5) as i8).min(15) as u8;
        y[2 + j] = xi0 | (xi1 << 4);
    }
}

fn q5_0(x: &[f32], y: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -16.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(y, d);
    let mut qh = 0u32;
    for j in 0..16 {
        let x0 = x[j] * id;
        let x1 = x[16 + j] * id;
        let xi0 = ((x0 + 16.5) as i8).min(31) as u8;
        let xi1 = ((x1 + 16.5) as i8).min(31) as u8;
        y[6 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        qh |= (((xi0 & 0x10) >> 4) as u32) << j;
        qh |= (((xi1 & 0x10) >> 4) as u32) << (j + 16);
    }
    y[2..6].copy_from_slice(&qh.to_le_bytes());
}

fn q5_1(x: &[f32], y: &mut [u8]) {
    let mut min = f32::MAX;
    let mut max = -f32::MAX;
    for &v in x {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    let d = (max - min) / 31.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(y, d);
    put_f16(&mut y[2..], min);
    let mut qh = 0u32;
    for j in 0..16 {
        let x0 = (x[j] - min) * id;
        let x1 = (x[16 + j] - min) * id;
        let xi0 = (x0 + 0.5) as u8;
        let xi1 = (x1 + 0.5) as u8;
        y[8 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        qh |= (((xi0 & 0x10) >> 4) as u32) << j;
        qh |= (((xi1 & 0x10) >> 4) as u32) << (j + 16);
    }
    y[4..8].copy_from_slice(&qh.to_le_bytes());
}

/// ggml's `make_qkx2_quants` (weighted least squares for a scale and a minimum). Returns `(scale, the_min)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_qkx2(n: usize, nmax: i32, x: &[f32], weights: &[f32], l: &mut [u8], laux: &mut [u8], rmin: f32, rdelta: f32, nstep: i32, use_mad: bool) -> (f32, f32) {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        for v in l.iter_mut().take(n) {
            *v = 0;
        }
        return (0.0, -min);
    }
    let nmaxf = nmax as f32;
    let mut iscale = nmaxf / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for i in 0..n {
        let li = nearest_int(iscale * (x[i] - min));
        l[i] = li.clamp(0, nmax) as u8;
        let mut diff = scale * (l[i] as f32) + min - x[i];
        diff = if use_mad { diff.abs() } else { diff * diff };
        best_error += weights[i] * diff;
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * (is as f32) + nmaxf) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let li = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = li as u8;
            let w = weights[i];
            let lf = li as f32;
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let dd = sum_w * sum_l2 - sum_l * sum_l;
        if dd > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / dd;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / dd;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0f32;
            for i in 0..n {
                let mut diff = this_scale * (laux[i] as f32) + this_min - x[i];
                diff = if use_mad { diff.abs() } else { diff * diff };
                cur_error += weights[i] * diff;
            }
            if cur_error < best_error {
                l[..n].copy_from_slice(&laux[..n]);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// ggml's `get_scale_min_k4`.
pub(super) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Q4_K (`five == false`) and Q5_K (`five == true`): same scale search, different level count and packing.
/// Without `qw`: `quantize_row_q{4,5}_K_ref`; with `qw` (the 256 weights of this block): `quantize_row_q{4,5}_K_impl`.
fn q45_k(x: &[f32], qw: Option<&[f32]>, y: &mut [u8], five: bool) {
    let nmax = if five { 31 } else { 15 };
    let mut l = [0u8; 256];
    let mut laux = [0u8; 32];
    let mut weights = [0f32; 32];
    let mut mins = [0f32; 8];
    let mut scales = [0f32; 8];
    let mut ls = [0u8; 8];
    let mut lm = [0u8; 8];
    let (d_blk, m_blk);
    if let Some(qw) = qw {
        let mut sw = [0f32; 8];
        let mut sum_x2 = 0.0f32;
        for &v in x {
            sum_x2 += v * v;
        }
        let sigma2 = 2.0 * sum_x2 / 256.0;
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            for k in 0..32 {
                weights[k] = qw[32 * j + k] * (sigma2 + xs[k] * xs[k]).sqrt();
            }
            let mut sumw = 0.0f32;
            for &w in &weights {
                sumw += w;
            }
            sw[j] = sumw;
            let (s, m) = more::make_qkx3(32, nmax, xs, &weights, &mut l[32 * j..32 * j + 32], &mut laux, -0.9, 0.05, 36, false);
            scales[j] = s;
            mins[j] = m;
        }
        d_blk = more::make_qp_quants(8, 63, &scales, &mut ls, &sw);
        m_blk = more::make_qp_quants(8, 63, &mins, &mut lm, &sw);
    } else {
        let (rmin, rdelta, nstep) = if five { (-0.5f32, 0.1f32, 15) } else { (-1.0f32, 0.1f32, 20) };
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let mut sum_x2 = 0.0f32;
            for &v in xs {
                sum_x2 += v * v;
            }
            let av_x = (sum_x2 / 32.0).sqrt();
            for k in 0..32 {
                weights[k] = av_x + xs[k].abs();
            }
            let (s, m) = make_qkx2(32, nmax, xs, &weights, &mut l[32 * j..32 * j + 32], &mut laux, rmin, rdelta, nstep, false);
            scales[j] = s;
            mins[j] = m;
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
        }
        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        for j in 0..8 {
            ls[j] = nearest_int(inv_scale * scales[j]) as u8;
            lm[j] = nearest_int(inv_min * mins[j]) as u8;
        }
        d_blk = max_scale / 63.0;
        m_blk = max_min / 63.0;
    }
    let mut sc = [0u8; 12];
    for j in 0..8 {
        let (ls, lm) = (ls[j].min(63), lm[j].min(63));
        if j < 4 {
            sc[j] = ls;
            sc[j + 4] = lm;
        } else {
            sc[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            sc[j - 4] |= (ls >> 4) << 6;
            sc[j] |= (lm >> 4) << 6;
        }
    }
    put_f16(y, d_blk);
    put_f16(&mut y[2..], m_blk);
    y[4..16].copy_from_slice(&sc);
    let d_all = get_f16(&y[0..2]);
    let dmin_all = get_f16(&y[2..4]);
    for j in 0..8 {
        let (s, m) = get_scale_min_k4(j, &sc);
        let d = d_all * (s as f32);
        if d == 0.0 {
            continue;
        }
        let dm = dmin_all * (m as f32);
        for ii in 0..32 {
            let li = nearest_int((x[32 * j + ii] + dm) / d);
            l[32 * j + ii] = li.clamp(0, nmax) as u8;
        }
    }
    if !five {
        let mut o = 16;
        for j in (0..256).step_by(64) {
            for k in 0..32 {
                y[o + k] = l[j + k] | (l[j + k + 32] << 4);
            }
            o += 32;
        }
    } else {
        // d, dmin, scales[12], qh[32], qs[128]
        let (head, rest) = y.split_at_mut(48);
        let qh = &mut head[16..48];
        qh.fill(0);
        let (mut m1, mut m2) = (1u8, 2u8);
        let mut o = 0;
        for n in (0..256).step_by(64) {
            for j in 0..32 {
                let mut l1 = l[n + j];
                if l1 > 15 {
                    l1 -= 16;
                    qh[j] |= m1;
                }
                let mut l2 = l[n + j + 32];
                if l2 > 15 {
                    l2 -= 16;
                    qh[j] |= m2;
                }
                rest[o + j] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
            o += 32;
        }
    }
}

/// ggml's `make_qx_quants` with `rmse_type == 1` (the only way it is called here); `qw` None = the weights are `x * x`
/// (the Q6_K reference path). `l` gets `nmax + level`.
pub(super) fn make_qx_quants(n: usize, nmax: i32, x: &[f32], l: &mut [u8], qw: Option<&[f32]>) -> f32 {
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in &x[..n] {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        for v in l.iter_mut().take(n) {
            *v = 0;
        }
        return 0.0;
    }
    let nmaxf = nmax as f32;
    let mut iscale = -nmaxf / max;
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (li + nmax) as u8;
        let w = qw.map_or(x[i] * x[i], |q| q[i]);
        let lf = li as f32;
        sumlx += w * x[i] * lf;
        suml2 += w * lf * lf;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9i32..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmaxf + 0.1 * (is as f32)) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..n {
            let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            let w = qw.map_or(x[i] * x[i], |q| q[i]);
            let lf = li as f32;
            sumlx += w * x[i] * lf;
            suml2 += w * lf * lf;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..n {
                let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
                l[i] = (nmax + li) as u8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

fn q6_k(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    // ql[128], qh[64], scales[16] (i8), d (f16)
    let mut l = [0u8; 256];
    let mut scales = [0f32; 16];
    let mut max_scale = 0.0f32;
    let mut max_abs_scale = 0.0f32;
    for ib in 0..16 {
        let scale = make_qx_quants(16, 32, &x[16 * ib..16 * ib + 16], &mut l[16 * ib..16 * ib + 16], qw.map(|w| &w[16 * ib..16 * ib + 16]));
        scales[ib] = scale;
        let abs_scale = scale.abs();
        if abs_scale > max_abs_scale {
            max_abs_scale = abs_scale;
            max_scale = scale;
        }
    }
    if max_abs_scale < GROUP_MAX_EPS {
        y.fill(0);
        put_f16(&mut y[208..], 0.0);
        return;
    }
    let iscale = -128.0 / max_scale;
    put_f16(&mut y[208..], 1.0 / iscale);
    for ib in 0..16 {
        y[192 + ib] = (nearest_int(iscale * scales[ib]).min(127) as i8) as u8;
    }
    let d_all = get_f16(&y[208..210]);
    for j in 0..16 {
        let d = d_all * ((y[192 + j] as i8) as f32);
        if d == 0.0 {
            continue;
        }
        for ii in 0..16 {
            let li = nearest_int(x[16 * j + ii] / d).clamp(-32, 31);
            l[16 * j + ii] = (li + 32) as u8;
        }
    }
    let (ql, rest) = y.split_at_mut(128);
    let qh = &mut rest[..64];
    for half in 0..2 {
        let j = half * 128;
        for k in 0..32 {
            let q1 = l[j + k] & 0xF;
            let q2 = l[j + k + 32] & 0xF;
            let q3 = l[j + k + 64] & 0xF;
            let q4 = l[j + k + 96] & 0xF;
            ql[half * 64 + k] = q1 | (q3 << 4);
            ql[half * 64 + k + 32] = q2 | (q4 << 4);
            qh[half * 32 + k] = (l[j + k] >> 4) | ((l[j + k + 32] >> 4) << 2) | ((l[j + k + 64] >> 4) << 4) | ((l[j + k + 96] >> 4) << 6);
        }
    }
}
