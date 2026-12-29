//! A blocked matrix multiplication for the large `MatMul` and `Gemm` nodes of the image models (a70): BEN3 does about 600 billion
//! multiplications in MatMul for one picture, SAM 2.1 tiny about 140 billion.
//!
//! THE SAME BITS as the plain loop of `ops_basic.rs`: every output element is still `((0 + a0*b0) + a1*b1) + ...` with the inner index
//! ascending, one multiplication and one addition per step (never a fused multiply-add), so neither the block, nor the instruction set, nor the
//! number of threads changes a result. The strict-equality test is `a70_seg_matmul_blocked_gives_the_same_bits` in `ops_seg_tests.rs`.
//!
//! What is faster: `B` is copied once into panels of 16 columns, the sums of 4 rows by 16 columns stay in registers, the inner index is cut in
//! blocks that fit the first cache level, and on x86 with AVX2 the same Rust code is compiled a second time for it (no intrinsics).
//! The gain was NOT measured when this was written (see `a70_seg_bench_matmul`, an ignored test).

use rayon::prelude::*;

use super::ops_seg::plant70;

/// Rows computed together.
const MR: usize = 4;
/// Columns of a panel.
const NR: usize = 16;
/// Steps of the inner index per block (a panel block is 16 KiB).
const KC: usize = 256;
/// The most rows of one parallel task.
const TASK_ROWS: usize = 64;

/// True when the blocked path is worth its copy of `B`.
pub(crate) fn worth_it(m: usize, k: usize, n: usize) -> bool {
    m >= MR && n >= NR / 2 && m.saturating_mul(k).saturating_mul(n) >= 1 << 18
}

/// True when this processor runs the AVX2 copy of the code (`BURITI_FORCE_GENERIC` turns it off, as for the other kernels).
pub(crate) fn wide_cpu() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let generic = std::env::var_os("BURITI_FORCE_GENERIC").is_some_and(|v| !v.is_empty() && v != "0");
            !generic && std::is_x86_feature_detected!("avx2")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `R` rows of `A` (each `k_row` long, starting at `p0`) times one panel block, added to the columns `j0 .. j0 + cols` of `R` rows of `C`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn kern<const R: usize>(a: &[f32], k_row: usize, p0: usize, pan: &[f32], c: &mut [f32], n: usize, j0: usize, cols: usize) {
    let kc = pan.len() / NR;
    let mut rows: [&[f32]; R] = [&a[..0]; R];
    let mut acc = [[0f32; NR]; R];
    for r in 0..R {
        rows[r] = &a[r * k_row + p0..r * k_row + p0 + kc];
        if !plant70(5) {
            // planted 5: every block of the inner index starts again from zero
            acc[r][..cols].copy_from_slice(&c[r * n + j0..r * n + j0 + cols]);
        }
    }
    for (p, b) in pan.chunks_exact(NR).enumerate() {
        for r in 0..R {
            let av = rows[r][p];
            for l in 0..NR {
                acc[r][l] += av * b[l];
            }
        }
    }
    for r in 0..R {
        c[r * n + j0..r * n + j0 + cols].copy_from_slice(&acc[r][..cols]);
    }
}

/// The rows of one task: `a` and `c` start at the first row of the task.
#[inline(always)]
fn task_body(a: &[f32], pb: &[f32], c: &mut [f32], k: usize, n: usize) {
    let m = c.len() / n;
    let mut p0 = 0;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let mut j0 = 0;
        while j0 < n {
            let cols = (n - j0).min(NR);
            // panel j0 / NR holds k rows of NR values
            let base = (j0 / NR) * k * NR;
            let pan = &pb[base + p0 * NR..base + (p0 + kc) * NR];
            let mut i = 0;
            while i + MR <= m {
                kern::<MR>(&a[i * k..], k, p0, pan, &mut c[i * n..], n, j0, cols);
                i += MR;
            }
            while i < m {
                kern::<1>(&a[i * k..], k, p0, pan, &mut c[i * n..], n, j0, cols);
                i += 1;
            }
            j0 += NR;
        }
        p0 += kc;
    }
}

/// # Safety
/// The processor must have AVX2 (`wide_cpu`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn task_avx2(a: &[f32], pb: &[f32], c: &mut [f32], k: usize, n: usize) {
    task_body(a, pb, c, k, n)
}

fn task(a: &[f32], pb: &[f32], c: &mut [f32], k: usize, n: usize, wide: bool) {
    #[cfg(target_arch = "x86_64")]
    if wide {
        // SAFETY: `wide` comes from `wide_cpu`, which checked the processor
        unsafe { task_avx2(a, pb, c, k, n) };
        return;
    }
    let _ = wide;
    task_body(a, pb, c, k, n)
}

/// `c += a (m x k) * b (k x n)`; `c` starts zeroed.
pub(crate) fn mm_blocked(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let mut pb = vec![0f32; n.div_ceil(NR) * NR * k];
    pb.par_chunks_mut(k * NR).enumerate().for_each(|(j, pan)| {
        let j0 = j * NR;
        let cols = (n - j0).min(NR);
        for (p, dst) in pan.chunks_exact_mut(NR).enumerate() {
            dst[..cols].copy_from_slice(&b[p * n + j0..p * n + j0 + cols]);
        }
    });
    let threads = rayon::current_num_threads().max(1);
    let rows = m.div_ceil(threads * 4).next_multiple_of(MR).min(TASK_ROWS);
    let wide = wide_cpu();
    c[..m * n].par_chunks_mut(rows * n).zip(a[..m * k].par_chunks(rows * k)).for_each(|(cc, aa)| task(aa, &pb, cc, k, n, wide));
}
