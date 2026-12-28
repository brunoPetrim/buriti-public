//! Tiled f32 matrix products and attention for the Qwen3-VL tower (D105). The tower is f32 and large (400 G
//! multiply-adds for a small image), so the one-dot-product-at-a-time kernel of `ops.rs` (kept as it is for SmolVLM and
//! audio) is too slow for it.
//!
//! Layout: the weights of 16 outputs are interleaved in a "panel" (`cols x 16`), and a micro-kernel multiplies up to 6
//! input vectors by one panel with 12 accumulators (AVX2 + FMA, detected at run time; a generic version of the same
//! loop everywhere else, without FMA, so equal within tolerance and not bit for bit). Every output value is computed by
//! one thread in a fixed order: the result does not depend on the number of threads.

use rayon::prelude::*;

use super::ops::has_avx2;
use crate::native::{gguf::Dtype, vmath};

/// outputs per panel
const W: usize = 16;
/// input vectors per micro-kernel call
const R: usize = 6;
/// tokens handled together by one attention task
const ATT_BLOCK: usize = 4 * R;

/// `acc[i][j] = sum_k x[i][k] * panel[k * 16 + j]` for `N` inputs.
#[inline(always)]
fn micro_generic<const N: usize>(panel: &[f32], x: [&[f32]; N]) -> [[f32; W]; N] {
    let mut acc = [[0f32; W]; N];
    for (k, w) in panel.chunks_exact(W).enumerate() {
        for i in 0..N {
            let v = x[i][k];
            for j in 0..W {
                acc[i][j] += v * w[j];
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_avx2<const N: usize>(panel: &[f32], x: [&[f32]; N]) -> [[f32; W]; N] {
    use std::arch::x86_64::*;
    let cols = panel.len() / W;
    assert!(x.iter().all(|v| v.len() == cols));
    let mut lo = [_mm256_setzero_ps(); N];
    let mut hi = [_mm256_setzero_ps(); N];
    let xp: [*const f32; N] = std::array::from_fn(|i| x[i].as_ptr());
    let mut wp = panel.as_ptr();
    for k in 0..cols {
        let w0 = _mm256_loadu_ps(wp);
        let w1 = _mm256_loadu_ps(wp.add(8));
        for i in 0..N {
            let b = _mm256_set1_ps(*xp[i].add(k));
            lo[i] = _mm256_fmadd_ps(b, w0, lo[i]);
            hi[i] = _mm256_fmadd_ps(b, w1, hi[i]);
        }
        wp = wp.add(W);
    }
    let mut out = [[0f32; W]; N];
    for i in 0..N {
        _mm256_storeu_ps(out[i].as_mut_ptr(), lo[i]);
        _mm256_storeu_ps(out[i].as_mut_ptr().add(8), hi[i]);
    }
    out
}

/// All `n` rows of `x` (`cols` values each) against one panel; `put(t, values)` receives the 16 results of row `t`.
#[inline(always)]
fn panel_rows<const AVX: bool>(panel: &[f32], x: &[f32], cols: usize, n: usize, put: &mut impl FnMut(usize, &[f32; W])) {
    let row = |t: usize| &x[t * cols..(t + 1) * cols];
    macro_rules! run {
        ($t:expr, $n:literal) => {{
            let xs: [&[f32]; $n] = std::array::from_fn(|i| row($t + i));
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `AVX` is only true inside functions compiled for avx2+fma, called after `has_avx2()`.
            let r = if AVX { unsafe { micro_avx2::<$n>(panel, xs) } } else { micro_generic::<$n>(panel, xs) };
            #[cfg(not(target_arch = "x86_64"))]
            let r = micro_generic::<$n>(panel, xs);
            for (i, v) in r.iter().enumerate() {
                put($t + i, v);
            }
        }};
    }
    let mut t = 0;
    while t + R <= n {
        run!(t, 6);
        t += R;
    }
    match n - t {
        1 => run!(t, 1),
        2 => run!(t, 2),
        3 => run!(t, 3),
        4 => run!(t, 4),
        5 => run!(t, 5),
        _ => {}
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_rows_avx2(panel: &[f32], x: &[f32], cols: usize, n: usize, put: &mut impl FnMut(usize, &[f32; W])) {
    panel_rows::<true>(panel, x, cols, n, put)
}

fn panel_run(avx: bool, panel: &[f32], x: &[f32], cols: usize, n: usize, put: &mut impl FnMut(usize, &[f32; W])) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx {
            // SAFETY: `avx` is only true when `has_avx2()` confirmed AVX2 and FMA.
            return unsafe { panel_rows_avx2(panel, x, cols, n, put) };
        }
    }
    let _ = avx;
    panel_rows::<false>(panel, x, cols, n, put)
}

/// Interleaves rows `o0 .. o0 + 16` (missing ones are zero) of a `rows x cols` matrix given row by row.
fn pack(panel: &mut [f32], rows: usize, cols: usize, o0: usize, tmp: &mut [f32], load: &impl Fn(usize, &mut [f32])) {
    panel.fill(0.0);
    for j in 0..W.min(rows - o0) {
        load(o0 + j, tmp);
        for k in 0..cols {
            panel[k * W + j] = tmp[k];
        }
    }
}

struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

/// `out[t][o] = sum_k W[o][k] * x[t][k] + bias[o]` for `n` vectors; `load(o, row)` writes row `o` of `W` as f32.
#[allow(clippy::too_many_arguments)]
pub fn linear(rows: usize, cols: usize, load: impl Fn(usize, &mut [f32]) + Sync, x: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    linear_isa(has_avx2(), rows, cols, load, x, n, bias, out)
}

/// `ops::linear` (a matrix of the file, any type) with the tiled product: for MANY vectors at once. The sums run in another order, so the last bits differ.
#[allow(clippy::too_many_arguments)]
pub fn linear_bytes(wbytes: &[u8], dtype: Dtype, rows: usize, cols: usize, x: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    let (be, bb) = dtype.block();
    assert_eq!(cols % be, 0);
    let rb = cols / be * bb;
    assert_eq!(wbytes.len(), rows * rb);
    linear(rows, cols, |o, row| super::ops::row_f32(dtype, &wbytes[o * rb..(o + 1) * rb], row), x, n, bias, out)
}

#[allow(clippy::too_many_arguments)]
fn linear_isa(avx: bool, rows: usize, cols: usize, load: impl Fn(usize, &mut [f32]) + Sync, x: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    assert_eq!(x.len(), n * cols);
    assert_eq!(out.len(), n * rows);
    assert!(bias.is_none_or(|b| b.len() == rows));
    let optr = SyncPtr(out.as_mut_ptr());
    let optr = &optr;
    (0..rows.div_ceil(W)).into_par_iter().for_each_init(
        || (vec![0f32; cols * W], vec![0f32; cols]),
        |(panel, tmp), p| {
            let o0 = p * W;
            let width = W.min(rows - o0);
            pack(panel, rows, cols, o0, tmp, &load);
            panel_run(avx, panel, x, cols, n, &mut |t, v| {
                for j in 0..width {
                    let value = v[j] + bias.map_or(0.0, |b| b[o0 + j]);
                    // SAFETY: `out` has `n * rows` values, borrowed mutably by this call; `t < n`, `o0 + j < rows`,
                    // and each task writes only its own columns `o0 .. o0 + width`.
                    unsafe { *optr.0.add(t * rows + o0 + j) = value };
                }
            });
        },
    );
}

/// Full (unmasked) multi-head attention, like `ops::attention`: for every token and head, `softmax(q K^T * scale) V`.
/// `q`, `k`, `v`, `out`: `n x (n_head * d)`.
#[allow(clippy::too_many_arguments)]
pub fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, d: usize, scale: f32, out: &mut [f32]) {
    attention_isa(has_avx2(), q, k, v, n, n_head, d, scale, out)
}

#[allow(clippy::too_many_arguments)]
fn attention_isa(avx: bool, q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, d: usize, scale: f32, out: &mut [f32]) {
    let dim = n_head * d;
    assert!(q.len() == n * dim && k.len() == n * dim && v.len() == n * dim && out.len() == n * dim);
    // per head: the keys as "outputs" (a panel per 16 keys, d columns) and V transposed (a panel per 16 dimensions,
    // n columns)
    let packed: Vec<(Vec<f32>, Vec<f32>)> = (0..n_head)
        .into_par_iter()
        .map(|h| {
            let (key_panels, dim_panels) = (n.div_ceil(W), d.div_ceil(W));
            let mut pk = vec![0f32; key_panels * d * W];
            let mut pv = vec![0f32; dim_panels * n * W];
            for s in 0..n {
                for i in 0..d {
                    pk[(s / W) * d * W + i * W + s % W] = k[s * dim + h * d + i];
                    pv[(i / W) * n * W + s * W + i % W] = v[s * dim + h * d + i];
                }
            }
            (pk, pv)
        })
        .collect();
    out.par_chunks_mut(ATT_BLOCK * dim).enumerate().for_each_init(
        || (vec![0f32; ATT_BLOCK * d], vec![0f32; ATT_BLOCK * n]),
        |(qb, scores), (block, ob)| {
            let t0 = block * ATT_BLOCK;
            let nt = ob.len() / dim;
            for (h, (pk, pv)) in packed.iter().enumerate() {
                for t in 0..nt {
                    qb[t * d..(t + 1) * d].copy_from_slice(&q[(t0 + t) * dim + h * d..(t0 + t) * dim + (h + 1) * d]);
                }
                for (p, panel) in pk.chunks_exact(d * W).enumerate() {
                    let s0 = p * W;
                    let width = W.min(n - s0);
                    panel_run(avx, panel, &qb[..nt * d], d, nt, &mut |t, r| {
                        for j in 0..width {
                            scores[t * n + s0 + j] = r[j] * scale;
                        }
                    });
                }
                for row in scores[..nt * n].chunks_mut(n) {
                    vmath::softmax(row);
                }
                for (p, panel) in pv.chunks_exact(n * W).enumerate() {
                    let d0 = p * W;
                    let width = W.min(d - d0);
                    panel_run(avx, panel, &scores[..nt * n], n, nt, &mut |t, r| {
                        ob[t * dim + h * d + d0..t * dim + h * d + d0 + width].copy_from_slice(&r[..width]);
                    });
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn paths() -> Vec<bool> {
        if has_avx2() {
            vec![false, true]
        } else {
            vec![false]
        }
    }

    #[test]
    fn linear_matches_f64_for_every_tail() {
        for (rows, cols, n) in [(1, 1, 1), (16, 7, 6), (17, 33, 5), (31, 64, 13), (48, 10, 7), (5, 128, 23)] {
            let w = random(rows * cols, 1);
            let x = random(n * cols, 2);
            let b = random(rows, 3);
            let want: Vec<f64> = (0..n * rows)
                .map(|i| {
                    let (t, o) = (i / rows, i % rows);
                    b[o] as f64 + (0..cols).map(|k| w[o * cols + k] as f64 * x[t * cols + k] as f64).sum::<f64>()
                })
                .collect();
            for avx in paths() {
                let mut out = vec![f32::NAN; n * rows];
                linear_isa(avx, rows, cols, |o, row| row.copy_from_slice(&w[o * cols..(o + 1) * cols]), &x, n, Some(&b), &mut out);
                for (i, (a, e)) in out.iter().zip(&want).enumerate() {
                    assert!((*a as f64 - e).abs() < 1e-5, "avx={avx} {rows}x{cols}x{n} value {i}: {a} != {e}");
                }
            }
        }
    }

    #[test]
    fn attention_matches_f64_and_ignores_the_thread_count() {
        for (n, nh, d) in [(1, 1, 4), (5, 2, 8), (24, 1, 16), (25, 3, 20), (70, 2, 64)] {
            let dim = nh * d;
            let (q, k, v) = (random(n * dim, 4), random(n * dim, 5), random(n * dim, 6));
            let scale = 1.0 / (d as f32).sqrt();
            let mut want = vec![0f64; n * dim];
            for t in 0..n {
                for h in 0..nh {
                    let sc: Vec<f64> = (0..n).map(|s| (0..d).map(|i| q[t * dim + h * d + i] as f64 * k[s * dim + h * d + i] as f64).sum::<f64>() * scale as f64).collect();
                    let z: f64 = sc.iter().map(|x| x.exp()).sum();
                    for i in 0..d {
                        want[t * dim + h * d + i] = (0..n).map(|s| sc[s].exp() / z * v[s * dim + h * d + i] as f64).sum();
                    }
                }
            }
            for avx in paths() {
                let run = |threads: usize| {
                    let mut out = vec![f32::NAN; n * dim];
                    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| attention_isa(avx, &q, &k, &v, n, nh, d, scale, &mut out));
                    out
                };
                let out = run(1);
                assert_eq!(out, run(3), "n={n}: depends on the number of threads");
                for (i, (a, e)) in out.iter().zip(&want).enumerate() {
                    assert!((*a as f64 - e).abs() < 1e-5, "avx={avx} n={n} value {i}: {a} != {e}");
                }
            }
        }
    }
}
