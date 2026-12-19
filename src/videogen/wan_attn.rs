//! Tiled ("flash style") attention for the Wan transformer: online softmax over blocks of keys, so the score matrix is never
//! held. The 5B model at 1280x704 and 121 frames has 27,280 tokens; one full score matrix per head would be
//! 27,280 x 27,280 x 4 bytes = 2.98 GB, and 24 heads 71.5 GB. Here a task owns one head and one block of queries and keeps
//! only `QB x KB` scores (64 x 256 x 4 = 64 KB) plus its running maximum, sum and `QB x dh` accumulator.
//!
//! Layout: `q [nq, heads*dh]`, `k, v [nk, heads*dh]`, `out [nq, heads*dh]`, token-major with the heads side by side (the
//! layout the linear layers produce, so nothing is transposed globally). Scale `1/sqrt(dh)`, no mask (upstream runs the
//! video self-attention and the text cross-attention with `k_lens` covering every key).

use std::sync::atomic::AtomicBool;

use rayon::prelude::*;

use crate::imagegen::ops::gemm_serial;

use super::wan_weights::{cancelled, plant, SendPtr};

pub const QB: usize = 64;
pub const KB: usize = 256;

pub fn attention(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, heads: usize, dh: usize, out: &mut [f32], cancel: &AtomicBool) -> Result<(), String> {
    attention_tiled(q, k, v, nq, nk, heads, dh, out, QB, KB, cancel)
}

/// Same with explicit tile sizes (the tests use tiles that do not divide the sizes).
#[allow(clippy::too_many_arguments)]
pub fn attention_tiled(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, heads: usize, dh: usize, out: &mut [f32], qb: usize, kb: usize, cancel: &AtomicBool) -> Result<(), String> {
    let dim = heads * dh;
    if heads == 0 || dh == 0 || qb == 0 || kb == 0 {
        return Err("attention: empty head layout or tile".into());
    }
    if q.len() != nq * dim || k.len() != nk * dim || v.len() != nk * dim || out.len() != nq * dim {
        return Err("attention: q, k, v or out do not match the stated token counts".into());
    }
    if nq == 0 {
        return Ok(());
    }
    if nk == 0 {
        return Err("attention: no keys".into());
    }
    let scale = 1.0 / (dh as f32).sqrt();
    let nqb = nq.div_ceil(qb);
    let op = SendPtr(out.as_mut_ptr());
    (0..heads * nqb).into_par_iter().for_each(move |task| {
        let op = op;
        if cancelled(cancel) {
            return;
        }
        let (h, bi) = (task / nqb, task % nqb);
        let i0 = bi * qb;
        let rows = qb.min(nq - i0);
        let mut m = vec![f32::NEG_INFINITY; rows];
        let mut l = vec![0f32; rows];
        let mut acc = vec![0f32; rows * dh];
        let mut s = vec![0f32; rows * kb];
        let mut kt = vec![0f32; dh * kb];
        let mut pv = vec![0f32; rows * dh];
        let mut j0 = 0;
        // the planted bug skips the last block of keys
        let nk_used = if plant(8) && nk > kb { nk - 1 } else { nk };
        while j0 < nk_used {
            let kc = kb.min(nk_used - j0);
            for jj in 0..kc {
                let src = &k[(j0 + jj) * dim + h * dh..(j0 + jj) * dim + (h + 1) * dh];
                for (d, val) in src.iter().enumerate() {
                    kt[d * kc + jj] = *val;
                }
            }
            // SAFETY: the slices were length-checked above; `s` and `pv` are private to the task.
            unsafe {
                gemm_serial(q.as_ptr().add(i0 * dim + h * dh), dim, kt.as_ptr(), kc, s.as_mut_ptr(), kc, rows, dh, kc);
            }
            for r in 0..rows {
                let row = &mut s[r * kc..(r + 1) * kc];
                let mut mx = f32::NEG_INFINITY;
                for x in row.iter_mut() {
                    *x *= scale;
                    if *x > mx {
                        mx = *x;
                    }
                }
                let nm = if m[r] > mx { m[r] } else { mx };
                let alpha = if plant(7) {
                    1.0
                } else if m[r] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (m[r] - nm).exp()
                };
                let mut sum = 0f32;
                for x in row.iter_mut() {
                    *x = (*x - nm).exp();
                    sum += *x;
                }
                l[r] = l[r] * alpha + sum;
                m[r] = nm;
                for a in acc[r * dh..(r + 1) * dh].iter_mut() {
                    *a *= alpha;
                }
            }
            // SAFETY: as above; `v` rows j0..j0+kc of this head's columns.
            unsafe {
                gemm_serial(s.as_ptr(), kc, v.as_ptr().add(j0 * dim + h * dh), dim, pv.as_mut_ptr(), dh, rows, kc, dh);
            }
            for (a, p) in acc.iter_mut().zip(pv.iter()) {
                *a += *p;
            }
            j0 += kc;
        }
        for r in 0..rows {
            let inv = 1.0 / l[r];
            // SAFETY: each task writes the columns h*dh..(h+1)*dh of its own rows of `out`.
            unsafe {
                let dst = op.0.add((i0 + r) * dim + h * dh);
                for d in 0..dh {
                    *dst.add(d) = acc[r * dh + d] * inv;
                }
            }
        }
    });
    if cancelled(cancel) {
        return Err("cancelled".into());
    }
    Ok(())
}

/// Peak scratch bytes of the tiled attention (per worker thread): scores + transposed key tile + accumulator + product tile.
pub fn scratch_bytes_per_thread(dh: usize) -> usize {
    (QB * KB + dh * KB + 2 * QB * dh + 3 * QB) * 4
}
