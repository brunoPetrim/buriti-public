//! More row quantizers: Q4_1, Q2_K, Q3_K and IQ4_NL, and every weighted ("importance matrix") variant that is not Q4_K, Q5_K or
//! Q6_K (those sit in `kernels.rs`).
//!
//! Ported to Rust from ggml/src/ggml-quants.c of llama.cpp tag b13526 (MIT licence, (c) 2023-2026 The ggml authors; see
//! THIRD-PARTY-NOTICES.txt): `quantize_row_q2_K_ref`, `quantize_row_q2_K_impl`, `make_q3_quants`, `quantize_row_q3_K_ref`,
//! `quantize_row_q3_K_impl`, `make_qkx3_quants`, `make_qp_quants`, `quantize_row_q4_1_ref`, `quantize_row_q{4,5}_{0,1}_impl`
//! and `quantize_row_iq4_nl_impl` (called with `ntry = 7`, as `quantize_iq4_nl` does). The float operations keep the order and
//! the f32 precision of the C code (no fused multiply-add: `llama-quantize` compiled with FMA contraction may round the
//! products of the search loops differently; see the decision text), and nothing here depends on the thread count.

use super::{
    kernels::{get_f16, make_qkx2, make_qx_quants, nearest_int, put_f16, GROUP_MAX_EPS},
    plant,
};
use crate::native::gguf::Dtype;

/// `kvalues_iq4nl` of ggml-common.h (the same 16 numbers as the decoder in `native::ggml_tables`).
const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

// ------------------------------------------------------------------------------------------------ search helpers

/// ggml's `make_qkx3_quants` (weights always given by the callers). Returns `(scale, the_min)`; `the_min` is `-min`.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_qkx3(n: usize, nmax: i32, x: &[f32], weights: &[f32], l: &mut [u8], laux: &mut [u8], rmin: f32, rdelta: f32, nstep: i32, use_mad: bool) -> (f32, f32) {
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
    if max <= min {
        for v in l.iter_mut().take(n) {
            *v = 0;
        }
        return (0.0, -min);
    }
    let nmaxf = nmax as f32;
    let mut iscale = nmaxf / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_mad = 0.0f32;
    for i in 0..n {
        let li = nearest_int(iscale * (x[i] - min));
        l[i] = li.clamp(0, nmax) as u8;
        let mut diff = scale * (l[i] as f32) + min - x[i];
        diff = if use_mad { diff.abs() } else { diff * diff };
        best_mad += weights[i] * diff;
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * (is as f32) + nmaxf) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            // min is the best fit so far and can be at or near max, so v can be inf, nan or out of range for nearest_int
            let v = iscale * (x[i] - min);
            let li = if v > 0.0 { nearest_int(if v < nmaxf { v } else { nmaxf }) } else { 0 };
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
            let mut mad = 0.0f32;
            for i in 0..n {
                let mut diff = this_scale * (laux[i] as f32) + this_min - x[i];
                diff = if use_mad { diff.abs() } else { diff * diff };
                mad += weights[i] * diff;
            }
            if mad < best_mad {
                l[..n].copy_from_slice(&laux[..n]);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// ggml's `make_qp_quants` (non-negative values, unsigned levels `0..=nmax`, always weighted).
pub(super) fn make_qp_quants(n: usize, nmax: i32, x: &[f32], l: &mut [u8], qw: &[f32]) -> f32 {
    let mut max = 0.0f32;
    for &v in &x[..n] {
        if v > max {
            max = v;
        }
    }
    if max < GROUP_MAX_EPS {
        for v in l.iter_mut().take(n) {
            *v = 0;
        }
        return 0.0;
    }
    let nmaxf = nmax as f32;
    let mut iscale = nmaxf / max;
    for i in 0..n {
        l[i] = nearest_int(iscale * x[i]) as u8;
    }
    let scale = 1.0 / iscale;
    let mut best_mse = 0.0f32;
    for i in 0..n {
        let diff = x[i] - scale * (l[i] as f32);
        let w = qw[i];
        best_mse += w * diff * diff;
    }
    for is in -4i32..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = (0.1f32 * (is as f32) + nmaxf) / max;
        let scale_is = 1.0 / iscale_is;
        let mut mse = 0.0f32;
        for i in 0..n {
            let li = nearest_int(iscale_is * x[i]).min(nmax);
            let diff = x[i] - scale_is * (li as f32);
            let w = qw[i];
            mse += w * diff * diff;
        }
        if mse < best_mse {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let li = nearest_int(iscale * x[i]).min(nmax);
        l[i] = li as u8;
        let w = qw[i];
        sumlx += w * x[i] * (li as f32);
        suml2 += w * (li as f32) * (li as f32);
    }
    for _itry in 0..5 {
        let mut n_changed = 0;
        for i in 0..n {
            let w = qw[i];
            let li = l[i] as f32;
            let mut slx = sumlx - w * x[i] * li;
            let mut sl2 = suml2 - w * li * li;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest_int(x[i] * sl2 / slx).min(nmax);
                if new_l != l[i] as i32 {
                    slx += w * x[i] * (new_l as f32);
                    sl2 += w * (new_l as f32) * (new_l as f32);
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        l[i] = new_l as u8;
                        sumlx = slx;
                        suml2 = sl2;
                        n_changed += 1;
                    }
                }
            }
        }
        if n_changed == 0 {
            break;
        }
    }
    if suml2 > 0.0 {
        sumlx / suml2
    } else {
        0.0
    }
}

/// ggml's `make_q3_quants`. `l` gets `nmax + level` (0..=2*nmax-1); n is at most 16 here.
fn make_q3_quants(n: usize, nmax: i32, x: &[f32], l: &mut [u8], do_rmse: bool) -> f32 {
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
    let iscale = -nmaxf / max;
    if do_rmse {
        let mut li = [0i32; 16];
        let mut sumlx = 0.0f32;
        let mut suml2 = 0.0f32;
        for i in 0..n {
            let v = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            li[i] = v;
            let w = x[i] * x[i];
            let vf = v as f32;
            sumlx += w * x[i] * vf;
            suml2 += w * vf * vf;
        }
        for _itry in 0..5 {
            let mut n_changed = 0;
            for i in 0..n {
                let w = x[i] * x[i];
                let mut slx = sumlx - w * x[i] * (li[i] as f32);
                if slx > 0.0 {
                    let mut sl2 = suml2 - w * (li[i] as f32) * (li[i] as f32);
                    let new_l = nearest_int(x[i] * sl2 / slx).clamp(-nmax, nmax - 1);
                    if new_l != li[i] {
                        slx += w * x[i] * (new_l as f32);
                        sl2 += w * (new_l as f32) * (new_l as f32);
                        if sl2 > 0.0 && slx * slx * suml2 > sumlx * sumlx * sl2 {
                            li[i] = new_l;
                            sumlx = slx;
                            suml2 = sl2;
                            n_changed += 1;
                        }
                    }
                }
            }
            if n_changed == 0 {
                break;
            }
        }
        for i in 0..n {
            l[i] = (li[i] + nmax) as u8;
        }
        return if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
    }
    for i in 0..n {
        let v = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (v + nmax) as u8;
    }
    1.0 / iscale
}

// ------------------------------------------------------------------------------------------------ Q4_1 and the 32-element formats with weights

/// `quantize_row_q4_1_ref` for one block (20 bytes).
pub(super) fn q4_1_ref(x: &[f32], y: &mut [u8]) {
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
    let d = (max - min) / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(y, d);
    put_f16(&mut y[2..], min);
    for j in 0..16 {
        let x0 = (x[j] - min) * id;
        let x1 = (x[16 + j] - min) * id;
        let xi0 = ((x0 + 0.5) as i8).min(15) as u8;
        let xi1 = ((x1 + 0.5) as i8).min(15) as u8;
        y[4 + j] = xi0 | (xi1 << 4);
    }
}

/// `quantize_row_q{4,5}_{0,1}_impl` with weights, for a whole row (`sigma2` is the mean square of the row).
pub(super) fn legacy_weighted(d: Dtype, x: &[f32], qw: &[f32], out: &mut [u8]) {
    let n = x.len();
    let mut sum_x2 = 0.0f32;
    for &v in x {
        sum_x2 += v * v;
    }
    let sigma2 = sum_x2 / (n as f32);
    let bb = d.block().1;
    let mut weight = [0f32; 32];
    let mut l = [0u8; 32];
    let mut laux = [0u8; 32];
    for (ib, y) in out.chunks_exact_mut(bb).enumerate() {
        let xb = &x[32 * ib..32 * ib + 32];
        let qb = &qw[32 * ib..32 * ib + 32];
        for j in 0..32 {
            weight[j] = qb[j] * (sigma2 + xb[j] * xb[j]).sqrt();
        }
        match d {
            Dtype::Q4_0 => {
                let dd = make_qx_quants(32, 8, xb, &mut l, Some(&weight[..]));
                put_f16(y, dd);
                for j in 0..16 {
                    y[2 + j] = l[j] | (l[j + 16] << 4);
                }
            }
            Dtype::Q5_0 => {
                let dd = make_qx_quants(32, 16, xb, &mut l, Some(&weight[..]));
                put_f16(y, dd);
                let mut qh = 0u32;
                for j in 0..16 {
                    let (xi0, xi1) = (l[j], l[j + 16]);
                    y[6 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
                    qh |= (((xi0 & 0x10) >> 4) as u32) << j;
                    qh |= (((xi1 & 0x10) >> 4) as u32) << (j + 16);
                }
                y[2..6].copy_from_slice(&qh.to_le_bytes());
            }
            Dtype::Q4_1 => {
                let (dd, the_min) = make_qkx3(32, 15, xb, &weight, &mut l, &mut laux, -0.9, 0.05, 36, false);
                put_f16(y, dd);
                put_f16(&mut y[2..], -the_min);
                for j in 0..16 {
                    y[4 + j] = l[j] | (l[j + 16] << 4);
                }
            }
            Dtype::Q5_1 => {
                let (dd, the_min) = make_qkx3(32, 31, xb, &weight, &mut l, &mut laux, -0.9, 0.05, 36, false);
                put_f16(y, dd);
                put_f16(&mut y[2..], -the_min);
                let mut qh = 0u32;
                for j in 0..16 {
                    let (xi0, xi1) = (l[j], l[j + 16]);
                    y[8 + j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
                    qh |= (((xi0 & 0x10) >> 4) as u32) << j;
                    qh |= (((xi1 & 0x10) >> 4) as u32) << (j + 16);
                }
                y[4..8].copy_from_slice(&qh.to_le_bytes());
            }
            _ => unreachable!("legacy_weighted: format not supported"),
        }
    }
}

// ------------------------------------------------------------------------------------------------ Q2_K

/// The part Q2_K's two paths share: store `d`/`dmin` (through f16), requantize every group against the stored scales and
/// pack the 2-bit levels. `y`: scales[16], qs[64], d, dmin.
fn q2k_finish(x: &[f32], y: &mut [u8], l: &mut [u8; 256], sc: &[u8; 16], d: f32, dmin: f32) {
    y[0..16].copy_from_slice(sc);
    put_f16(&mut y[80..], d);
    put_f16(&mut y[82..], dmin);
    let d_all = get_f16(&y[80..82]);
    let dmin_all = get_f16(&y[82..84]);
    for j in 0..16 {
        let dd = d_all * ((sc[j] & 0xF) as f32);
        if dd == 0.0 {
            continue;
        }
        let dm = dmin_all * ((sc[j] >> 4) as f32);
        for ii in 0..16 {
            let li = nearest_int((x[16 * j + ii] + dm) / dd);
            l[16 * j + ii] = li.clamp(0, 3) as u8;
        }
    }
    for j in (0..256).step_by(128) {
        for k in 0..32 {
            y[16 + j / 4 + k] = l[j + k] | (l[j + k + 32] << 2) | (l[j + k + 64] << 4) | (l[j + k + 96] << 6);
        }
    }
}

/// Q2_K block (84 bytes): `quantize_row_q2_K_ref` without `qw`, `quantize_row_q2_K_impl` with it.
pub(super) fn q2_k(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let mut l = [0u8; 256];
    let mut laux = [0u8; 16];
    let mut mins = [0f32; 16];
    let mut scales = [0f32; 16];
    let mut sc = [0u8; 16];
    if let Some(qw) = qw {
        let mut sw = [0f32; 16];
        let mut weight = [0f32; 16];
        let mut ls = [0u8; 16];
        let mut lm = [0u8; 16];
        let mut sumx2 = 0.0f32;
        for &v in x {
            sumx2 += v * v;
        }
        let sigma2 = sumx2 / 256.0;
        for j in 0..16 {
            for k in 0..16 {
                weight[k] = qw[16 * j + k] * (sigma2 + x[16 * j + k] * x[16 * j + k]).sqrt();
            }
            for k in 0..16 {
                sw[j] += weight[k];
            }
            let (s, m) = make_qkx3(16, 3, &x[16 * j..16 * j + 16], &weight, &mut l[16 * j..16 * j + 16], &mut laux, -0.9, 0.05, 36, false);
            scales[j] = s;
            mins[j] = m;
        }
        let dm = make_qp_quants(16, 15, &scales, &mut ls, &sw);
        let mm = make_qp_quants(16, 15, &mins, &mut lm, &sw);
        for j in 0..16 {
            sc[j] = ls[j] | (lm[j] << 4);
        }
        q2k_finish(x, y, &mut l, &sc, dm, mm);
        return;
    }
    let q4scale = 15.0f32;
    let mut weights = [0f32; 16];
    let mut max_scale = 0.0f32; // as we are deducting the min, scales are always positive
    let mut max_min = 0.0f32;
    for j in 0..16 {
        for k in 0..16 {
            weights[k] = x[16 * j + k].abs();
        }
        let (s, m) = make_qkx2(16, 3, &x[16 * j..16 * j + 16], &weights, &mut l[16 * j..16 * j + 16], &mut laux, -0.5, 0.1, 15, true);
        scales[j] = s;
        mins[j] = m;
        if s > max_scale {
            max_scale = s;
        }
        if m > max_min {
            max_min = m;
        }
    }
    let (d, dmin);
    if max_scale > 0.0 {
        let iscale = q4scale / max_scale;
        for j in 0..16 {
            sc[j] = nearest_int(iscale * scales[j]) as u8;
        }
        d = max_scale / q4scale;
    } else {
        d = 0.0;
    }
    if max_min > 0.0 {
        let iscale = q4scale / max_min;
        for j in 0..16 {
            let lv = nearest_int(iscale * mins[j]);
            sc[j] |= (lv << if plant(7) { 3 } else { 4 }) as u8; // planted 7: the minimum nibble is shifted by 3
        }
        dmin = max_min / q4scale;
    } else {
        dmin = 0.0;
    }
    q2k_finish(x, y, &mut l, &sc, d, dmin);
}

// ------------------------------------------------------------------------------------------------ Q3_K

/// The part Q3_K's two paths share: `sc` are the 12 packed scale bytes. `y`: hmask[32], qs[64], scales[12], d.
fn q3k_finish(x: &[f32], y: &mut [u8], l: &mut [u8; 256], sc: &[u8; 12], d: f32) {
    y[96..108].copy_from_slice(sc);
    put_f16(&mut y[108..], d);
    let d_all = get_f16(&y[108..110]);
    for j in 0..16 {
        let low = if j < 8 { sc[j] & 0xF } else { sc[j - 8] >> 4 } as i32;
        let s = (low | ((((sc[8 + j % 4] >> (2 * (j / 4))) & 3) as i32) << 4)) - 32;
        let dd = d_all * (s as f32);
        if dd == 0.0 {
            continue;
        }
        for ii in 0..16 {
            let li = nearest_int(x[16 * j + ii] / dd).clamp(-4, 3);
            l[16 * j + ii] = (li + 4) as u8;
        }
    }
    let (hmask, rest) = y.split_at_mut(32);
    hmask.fill(0);
    // the high bit of the first 8 quants goes into bit 0, the next 8 into bit 1, etc.
    let mut m = 0usize;
    let mut hm = 1u8;
    for j in 0..256 {
        if l[j] > 3 {
            hmask[m] |= hm;
            l[j] -= 4;
        }
        m += 1;
        if m == 32 {
            m = 0;
            hm <<= if plant(15) { 2 } else { 1 }; // planted 15: the high-bit planes are spread out
        }
    }
    for j in (0..256).step_by(128) {
        for k in 0..32 {
            rest[j / 4 + k] = l[j + k] | (l[j + k + 32] << 2) | (l[j + k + 64] << 4) | (l[j + k + 96] << 6);
        }
    }
}

/// Q3_K block (110 bytes): `quantize_row_q3_K_ref` without `qw`, `quantize_row_q3_K_impl` with it.
pub(super) fn q3_k(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let mut l = [0u8; 256];
    let mut scales = [0f32; 16];
    let mut sc = [0u8; 12];
    if let Some(qw) = qw {
        let mut sumx2 = 0.0f32;
        for &v in x {
            sumx2 += v * v;
        }
        let sigma2 = 2.0 * sumx2 / 256.0;
        let mut weight = [0f32; 16];
        let mut sw = [0f32; 16];
        let mut ls = [0u8; 16];
        for j in 0..16 {
            for k in 0..16 {
                weight[k] = qw[16 * j + k] * (sigma2 + x[16 * j + k] * x[16 * j + k]).sqrt();
            }
            let mut sumw = 0.0f32;
            for k in 0..16 {
                sumw += weight[k];
            }
            sw[j] = sumw;
            scales[j] = make_qx_quants(16, 4, &x[16 * j..16 * j + 16], &mut l[16 * j..16 * j + 16], Some(&weight[..]));
        }
        let d_block = make_qx_quants(16, 32, &scales, &mut ls, Some(&sw[..]));
        for j in 0..16 {
            let mut lv = ls[j] as i32;
            if j < 8 {
                sc[j] = (lv & 0xF) as u8;
            } else {
                sc[j - 8] |= ((lv & 0xF) << 4) as u8;
            }
            lv >>= 4;
            sc[j % 4 + 8] |= (lv << (2 * (j / 4))) as u8;
        }
        q3k_finish(x, y, &mut l, &sc, d_block);
        return;
    }
    let mut max_scale = 0.0f32;
    let mut amax = 0.0f32;
    for j in 0..16 {
        scales[j] = make_q3_quants(16, 4, &x[16 * j..16 * j + 16], &mut l[16 * j..16 * j + 16], true);
        let scale = scales[j].abs();
        if scale > amax {
            amax = scale;
            max_scale = scales[j];
        }
    }
    let d;
    if max_scale != 0.0 {
        let iscale = -32.0 / max_scale;
        for j in 0..16 {
            let lv = (nearest_int(iscale * scales[j]) as i8) as i32;
            let mut lv = lv.clamp(-32, 31) + 32;
            if j < 8 {
                sc[j] = (lv & 0xF) as u8;
            } else {
                sc[j - 8] |= ((lv & 0xF) << 4) as u8;
            }
            lv >>= 4;
            sc[j % 4 + 8] |= (lv << (2 * (j / 4))) as u8;
        }
        d = 1.0 / iscale;
    } else {
        d = 0.0;
    }
    q3k_finish(x, y, &mut l, &sc, d);
}

// ------------------------------------------------------------------------------------------------ IQ4_NL

/// ggml's `best_index_iq4nl`: index of the nearest `kvalues_iq4nl` entry (`mid[k]` is the midpoint of entries k and k+1).
#[inline(always)]
fn best_index_iq4nl(mid: &[f32; 15], x: f32) -> usize {
    let mut l = 15i32;
    for k in 0..15 {
        l -= (x < mid[k]) as i32;
    }
    l as usize
}

/// IQ4_NL block (18 bytes: d, 16 bytes of nibbles): `quantize_row_iq4_nl_impl(32, 32, ..., ntry = 7)`, with `qw` the 32
/// weights of the block (None: the weights are `x * x`).
pub(super) fn iq4_nl(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    const NTRY: i32 = 7;
    let qw = if plant(8) { None } else { qw }; // planted: the weights of IQ4_NL are dropped
    let mut sigma2 = 0.0f32;
    for &v in x {
        sigma2 += v * v;
    }
    sigma2 *= 2.0f32 / 32.0;
    let values = &KVALUES_IQ4NL;
    let mut mid = [0f32; 15];
    let round_down = plant(9); // planted: the thresholds between entries are the entries themselves (biased rounding, not to nearest)
    for k in 0..15 {
        mid[k] = if round_down { values[k] as f32 } else { 0.5f32 * ((values[k] as i32 + values[k + 1] as i32) as f32) };
    }
    let mut fval = [0f32; 16];
    for k in 0..16 {
        fval[k] = values[k] as f32;
    }
    let mut weight = [0f32; 32];
    match qw {
        Some(q) => {
            for j in 0..32 {
                weight[j] = q[j] * (sigma2 + x[j] * x[j]).sqrt();
            }
        }
        None => {
            for j in 0..32 {
                weight[j] = x[j] * x[j];
            }
        }
    }
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    let mut scale0 = 0.0f32;
    if amax >= GROUP_MAX_EPS {
        let d0 = -max / (values[0] as f32);
        // lane 0 is the initial guess, lanes 1..nt-1 are itry = -ntry..ntry; each lane sums over j in order
        let nt = (2 * NTRY + 2) as usize;
        let mut idt = [0f32; 16];
        let mut sqx = [0f32; 16];
        let mut sq2 = [0f32; 16];
        idt[0] = 1.0 / d0;
        for t in 1..nt {
            idt[t] = ((t as i32 - 1 - NTRY + values[0] as i32) as f32) / max;
        }
        for j in 0..32 {
            let w = weight[j];
            for t in 0..nt {
                let q = fval[best_index_iq4nl(&mid, idt[t] * x[j])];
                sqx[t] += w * q * x[j];
                sq2[t] += w * q * q;
            }
        }
        let mut d = if sq2[0] > 0.0 { sqx[0] / sq2[0] } else { 0.0 };
        let mut best = d * sqx[0];
        for t in 1..nt {
            if sq2[t] > 0.0 && sqx[t] * sqx[t] > best * sq2[t] {
                d = sqx[t] / sq2[t];
                best = d * sqx[t];
            }
        }
        scale0 = d;
    }
    put_f16(y, scale0);
    let id = if scale0 != 0.0 { 1.0 / scale0 } else { 0.0 };
    let mut l = [0u8; 32];
    for j in 0..32 {
        l[j] = best_index_iq4nl(&mid, id * x[j]) as u8;
    }
    let swap = plant(10); // planted: the two nibbles of a byte are swapped
    for j in 0..16 {
        y[2 + j] = if swap { l[16 + j] | (l[j] << 4) } else { l[j] | (l[16 + j] << 4) };
    }
}
