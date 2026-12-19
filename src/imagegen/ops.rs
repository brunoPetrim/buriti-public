//! CPU tensor operations for diffusion models (image engine). f32 activations; weights are read from f16/bf16/f32 tile by
//! tile (`WTensor::read_f32`), never expanded whole. Layout: images NCHW, token tensors `[b, t, c]`.
//!
//! The heavy work is one register-blocked matrix product (`gemm`): AVX2/FMA on x86-64 behind runtime detection, a plain
//! scalar version everywhere else (same loop structure, so both give the same result up to the rounding of the FMA).
//! Convolutions are im2col (in bands of output rows, so the column matrix stays small) plus `gemm`; attention tiles the
//! query rows so the full `tq x tk` matrix per head is never held. Every function checks its shapes and returns an error
//! instead of panicking.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use super::weights::WTensor;

// ---------------------------------------------------------------------------------------------------------------------
// planted bugs (tests only; see the tests at the bottom)

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_IG1").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ---------------------------------------------------------------------------------------------------------------------
// diagnostics: BURITI_DIAG=1 prints the time per op family

static T_CONV: AtomicU64 = AtomicU64::new(0);
static T_NORM: AtomicU64 = AtomicU64::new(0);
static T_ATTN: AtomicU64 = AtomicU64::new(0);
static T_LINEAR: AtomicU64 = AtomicU64::new(0);
static T_OTHER: AtomicU64 = AtomicU64::new(0);

fn diag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURITI_DIAG").map(|v| v == "1").unwrap_or(false))
}

struct Timer(Option<(Instant, &'static AtomicU64)>);
impl Timer {
    fn start(f: &'static AtomicU64) -> Timer {
        Timer(if diag_on() { Some((Instant::now(), f)) } else { None })
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((t, f)) = self.0.take() {
            f.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// Time per op family since the start (or the last `diag_reset`), as one line. Empty counters read 0 when BURITI_DIAG is off.
pub fn diag_report() -> String {
    let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
    format!(
        "[imagegen] ops ms: conv {:.0}, norm {:.0}, attention {:.0}, linear {:.0}, other {:.0}",
        ms(&T_CONV),
        ms(&T_NORM),
        ms(&T_ATTN),
        ms(&T_LINEAR),
        ms(&T_OTHER)
    )
}

pub fn diag_reset() {
    for a in [&T_CONV, &T_NORM, &T_ATTN, &T_LINEAR, &T_OTHER] {
        a.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// tensor

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Tensor, String> {
        let n = shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d)).ok_or("tensor shape overflows")?;
        if n != data.len() {
            return Err(format!("tensor data has {} values but shape {:?} needs {}", data.len(), shape, n));
        }
        Ok(Tensor { shape, data })
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor { shape: shape.to_vec(), data: vec![0.0; shape.iter().product()] }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

fn nchw(x: &Tensor, what: &str) -> Result<(usize, usize, usize, usize), String> {
    match x.shape.as_slice() {
        [n, c, h, w] => Ok((*n, *c, *h, *w)),
        s => Err(format!("{what}: expected a [n,c,h,w] tensor, got {s:?}")),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// matrix product

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

const KC: usize = 256;

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| !crate::native::force_generic() && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_avx<const MR: usize, const NV: usize>(a: *const f32, lda: usize, bp: *const f32, kc: usize, c: *mut f32, ldc: usize, first: bool) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); NV]; MR];
    if !first {
        for i in 0..MR {
            for v in 0..NV {
                acc[i][v] = _mm256_loadu_ps(c.add(i * ldc + v * 8));
            }
        }
    }
    for kk in 0..kc {
        let mut bv = [_mm256_setzero_ps(); NV];
        for v in 0..NV {
            bv[v] = _mm256_loadu_ps(bp.add(kk * NV * 8 + v * 8));
        }
        for i in 0..MR {
            let av = _mm256_broadcast_ss(&*a.add(i * lda + kk));
            for v in 0..NV {
                acc[i][v] = _mm256_fmadd_ps(av, bv[v], acc[i][v]);
            }
        }
    }
    for i in 0..MR {
        for v in 0..NV {
            _mm256_storeu_ps(c.add(i * ldc + v * 8), acc[i][v]);
        }
    }
}

/// Scalar micro kernel on a packed panel of width `w` (any width up to 16).
unsafe fn micro_scalar(mr: usize, w: usize, a: *const f32, lda: usize, bp: *const f32, kc: usize, c: *mut f32, ldc: usize, first: bool) {
    for i in 0..mr {
        let mut acc = [0f32; 16];
        if !first {
            for j in 0..w {
                acc[j] = *c.add(i * ldc + j);
            }
        }
        for kk in 0..kc {
            let av = *a.add(i * lda + kk);
            let brow = bp.add(kk * w);
            for j in 0..w {
                acc[j] += av * *brow.add(j);
            }
        }
        for j in 0..w {
            *c.add(i * ldc + j) = acc[j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_serial_avx(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, m: usize, k: usize, p: usize) {
    gemm_serial_impl::<true>(a, lda, b, ldb, c, ldc, m, k, p)
}

#[inline(always)]
unsafe fn gemm_serial_impl<const AVX: bool>(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, m: usize, k: usize, p: usize) {
    let mut pack = vec![0f32; KC * 16];
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        let first = k0 == 0;
        let mut j = 0;
        while j < p {
            let rem = p - j;
            let w = if rem >= 16 {
                16
            } else if rem >= 8 {
                8
            } else {
                rem
            };
            for kk in 0..kc {
                std::ptr::copy_nonoverlapping(b.add((k0 + kk) * ldb + j), pack.as_mut_ptr().add(kk * w), w);
            }
            let mut i = 0;
            while i < m {
                let mr = if m - i >= 4 { 4 } else { 1 };
                let ap = a.add(i * lda + k0);
                let cp = c.add(i * ldc + j);
                #[cfg(target_arch = "x86_64")]
                {
                    if AVX && w == 16 {
                        if mr == 4 {
                            micro_avx::<4, 2>(ap, lda, pack.as_ptr(), kc, cp, ldc, first);
                        } else {
                            micro_avx::<1, 2>(ap, lda, pack.as_ptr(), kc, cp, ldc, first);
                        }
                        i += mr;
                        continue;
                    }
                    if AVX && w == 8 {
                        if mr == 4 {
                            micro_avx::<4, 1>(ap, lda, pack.as_ptr(), kc, cp, ldc, first);
                        } else {
                            micro_avx::<1, 1>(ap, lda, pack.as_ptr(), kc, cp, ldc, first);
                        }
                        i += mr;
                        continue;
                    }
                }
                micro_scalar(mr, w, ap, lda, pack.as_ptr(), kc, cp, ldc, first);
                i += mr;
            }
            j += w;
        }
        k0 += kc;
    }
}

/// `C[m,p] = A[m,k] * B[k,p]` (C overwritten), row-major with leading dimensions. Serial.
pub(crate) unsafe fn gemm_serial(a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, m: usize, k: usize, p: usize) {
    if m == 0 || p == 0 {
        return;
    }
    if k == 0 {
        for i in 0..m {
            std::ptr::write_bytes(c.add(i * ldc), 0, p);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            gemm_serial_avx(a, lda, b, ldb, c, ldc, m, k, p);
            return;
        }
    }
    gemm_serial_impl::<false>(a, lda, b, ldb, c, ldc, m, k, p)
}

/// Same, with the columns of C split over the rayon pool. The caller guarantees the slices cover the strided matrices.
pub(crate) fn gemm_par(a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize, m: usize, k: usize, p: usize) {
    assert!(m == 0 || k == 0 || a.len() >= (m - 1) * lda + k);
    assert!(k == 0 || p == 0 || b.len() >= (k - 1) * ldb + p);
    assert!(m == 0 || p == 0 || c.len() >= (m - 1) * ldc + p);
    let threads = rayon::current_num_threads().max(1);
    let pw = ((p / (threads * 4)).max(16) + 15) / 16 * 16;
    let pw = pw.min(256);
    let nt = (p + pw - 1) / pw;
    let cp = SendPtr(c.as_mut_ptr());
    let (ap, bp) = (a.as_ptr() as usize, b.as_ptr() as usize);
    (0..nt).into_par_iter().for_each(move |t| {
        let cp = cp;
        let j0 = t * pw;
        let w = pw.min(p - j0);
        // SAFETY: tiles write disjoint column ranges of C; the bounds were asserted above.
        unsafe { gemm_serial(ap as *const f32, lda, (bp as *const f32).add(j0), ldb, cp.0.add(j0), ldc, m, k, w) }
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// convolution

/// im2col columns are kept under this many floats per band (32 MB).
const MAX_COLS: usize = 8 << 20;

/// `x [n,cin,h,w]`, `w [cout,cin,k,k]` (k = 1 or 3, any odd k works), `bias [cout]`; output `[n,cout,ho,wo]`.
pub fn conv2d(x: &Tensor, w: &WTensor, bias: Option<&WTensor>, stride: usize, pad: usize) -> Result<Tensor, String> {
    let _t = Timer::start(&T_CONV);
    let (n, cin, h, wd) = nchw(x, "conv2d")?;
    let (cout, wcin, kh, kw) = match w.shape.as_slice() {
        [a, b, c, d] => (*a, *b, *c, *d),
        s => return Err(format!("conv2d: weight must be [cout,cin,kh,kw], got {s:?}")),
    };
    if wcin != cin {
        return Err(format!("conv2d: input has {cin} channels but the weight expects {wcin}"));
    }
    if kh != kw || kh == 0 || stride == 0 {
        return Err("conv2d: only square kernels and stride >= 1 are supported".into());
    }
    if let Some(b) = bias {
        if b.numel() != cout {
            return Err(format!("conv2d: bias has {} values for {cout} channels", b.numel()));
        }
    }
    let pad = if plant(1) && pad > 0 { pad - 1 } else { pad };
    if h + 2 * pad < kh || wd + 2 * pad < kw {
        return Err("conv2d: input smaller than the kernel".into());
    }
    let ho = (h + 2 * pad - kh) / stride + 1;
    let wo = (wd + 2 * pad - kw) / stride + 1;
    let kk = cin * kh * kw;
    let wf = w.to_f32();
    let mut out = Tensor::zeros(&[n, cout, ho, wo]);
    let plane_in = cin * h * wd;
    let plane_out = cout * ho * wo;
    let direct = kh == 1 && stride == 1 && pad == 0;
    for ni in 0..n {
        let xi = &x.data[ni * plane_in..(ni + 1) * plane_in];
        let oi = &mut out.data[ni * plane_out..(ni + 1) * plane_out];
        if direct {
            gemm_par(&wf, kk, xi, h * wd, oi, ho * wo, cout, kk, ho * wo);
            continue;
        }
        let rows_per_band = (MAX_COLS / (kk * wo).max(1)).clamp(1, ho);
        let mut cols = vec![0f32; kk * rows_per_band * wo];
        let mut r0 = 0;
        while r0 < ho {
            let rb = rows_per_band.min(ho - r0);
            let pb = rb * wo;
            let cols = &mut cols[..kk * pb];
            cols.par_chunks_mut(pb).enumerate().for_each(|(row, dst)| {
                let ci = row / (kh * kw);
                let ky = (row / kw) % kh;
                let kx = row % kw;
                let src = &xi[ci * h * wd..(ci + 1) * h * wd];
                for r in 0..rb {
                    let oy = r0 + r;
                    let d = &mut dst[r * wo..(r + 1) * wo];
                    let iy = (oy * stride + ky) as isize - pad as isize;
                    if iy < 0 || iy >= h as isize {
                        d.fill(0.0);
                        continue;
                    }
                    let srow = &src[iy as usize * wd..(iy as usize + 1) * wd];
                    if stride == 1 {
                        // contiguous copy of the valid span, zeros at the padded edges
                        let lo = pad.saturating_sub(kx).min(wo);
                        let hi = (wd + pad).saturating_sub(kx).min(wo).max(lo);
                        d[..lo].fill(0.0);
                        d[hi..].fill(0.0);
                        if hi > lo {
                            d[lo..hi].copy_from_slice(&srow[lo + kx - pad..hi + kx - pad]);
                        }
                        continue;
                    }
                    for (ox, o) in d.iter_mut().enumerate() {
                        let ix = (ox * stride + kx) as isize - pad as isize;
                        *o = if ix < 0 || ix >= wd as isize { 0.0 } else { srow[ix as usize] };
                    }
                }
            });
            let cslice = &mut oi[r0 * wo..];
            gemm_par(&wf, kk, cols, pb, cslice, ho * wo, cout, kk, pb);
            r0 += rb;
        }
    }
    if let Some(b) = bias {
        if !plant(2) {
            let bv = b.to_f32();
            out.data.par_chunks_mut(ho * wo).enumerate().for_each(|(i, plane)| {
                let bb = bv[i % cout];
                plane.iter_mut().for_each(|v| *v += bb);
            });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
// normalisation and activations

#[inline(always)]
fn silu_f(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Sum and sum of squared deviations of a slice with f32 lane sums over blocks, accumulated in f64.
fn sum_f64(v: &[f32]) -> f64 {
    let mut total = 0f64;
    for blk in v.chunks(2048) {
        let mut lanes = [0f32; 8];
        let mut it = blk.chunks_exact(8);
        for c in &mut it {
            for j in 0..8 {
                lanes[j] += c[j];
            }
        }
        let mut s = lanes.iter().map(|x| *x as f64).sum::<f64>();
        s += it.remainder().iter().map(|x| *x as f64).sum::<f64>();
        total += s;
    }
    total
}

fn sumsq_dev_f64(v: &[f32], mean: f32) -> f64 {
    let mut total = 0f64;
    for blk in v.chunks(2048) {
        let mut lanes = [0f32; 8];
        let mut it = blk.chunks_exact(8);
        for c in &mut it {
            for j in 0..8 {
                let d = c[j] - mean;
                lanes[j] += d * d;
            }
        }
        let mut s = lanes.iter().map(|x| *x as f64).sum::<f64>();
        s += it.remainder().iter().map(|x| ((*x - mean) as f64).powi(2)).sum::<f64>();
        total += s;
    }
    total
}

/// Group normalisation of `[n,c,h,w]` in place (`gamma`, `beta` of `c` values), optional SiLU fused into the output.
pub fn group_norm_inplace(x: &mut Tensor, groups: usize, gamma: &WTensor, beta: &WTensor, eps: f32, silu: bool) -> Result<(), String> {
    let _t = Timer::start(&T_NORM);
    let (n, c, h, w) = nchw(x, "group_norm")?;
    if groups == 0 || c % groups != 0 {
        return Err(format!("group_norm: {c} channels are not divisible by {groups} groups"));
    }
    if gamma.numel() != c || beta.numel() != c {
        return Err("group_norm: gamma and beta must have one value per channel".into());
    }
    let g = gamma.to_f32();
    let b = beta.to_f32();
    let cg = c / groups;
    let hw = h * w;
    let eps = if plant(3) { eps * 1e4 + 1e-3 } else { eps };
    x.data.par_chunks_mut(cg * hw.max(1)).enumerate().for_each(|(idx, grp)| {
        if grp.is_empty() {
            return;
        }
        let gi = idx % groups;
        let cnt = grp.len() as f64;
        let mean = (sum_f64(grp) / cnt) as f32;
        let var = sumsq_dev_f64(grp, mean) / cnt;
        let rstd = 1.0 / ((var as f32) + eps).sqrt();
        for cc in 0..cg {
            let ch = gi * cg + cc;
            let sc = rstd * g[ch];
            let sh = b[ch] - mean * sc;
            let plane = &mut grp[cc * hw..(cc + 1) * hw];
            if silu {
                plane.iter_mut().for_each(|v| *v = silu_f(*v * sc + sh));
            } else {
                plane.iter_mut().for_each(|v| *v = *v * sc + sh);
            }
        }
    });
    let _ = n;
    Ok(())
}

pub fn group_norm(x: &Tensor, groups: usize, gamma: &WTensor, beta: &WTensor, eps: f32, silu: bool) -> Result<Tensor, String> {
    let mut y = x.clone();
    group_norm_inplace(&mut y, groups, gamma, beta, eps, silu)?;
    Ok(y)
}

/// Layer normalisation over the last dimension.
pub fn layer_norm(x: &Tensor, gamma: &WTensor, beta: &WTensor, eps: f32) -> Result<Tensor, String> {
    let _t = Timer::start(&T_NORM);
    let dim = *x.shape.last().ok_or("layer_norm: empty shape")?;
    if dim == 0 || gamma.numel() != dim || beta.numel() != dim {
        return Err("layer_norm: gamma and beta must match the last dimension".into());
    }
    let g = gamma.to_f32();
    let b = beta.to_f32();
    let mut y = x.clone();
    y.data.par_chunks_mut(dim).for_each(|row| {
        let mean = (sum_f64(row) / dim as f64) as f32;
        let var = sumsq_dev_f64(row, mean) / dim as f64;
        let rstd = 1.0 / ((var as f32) + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * rstd * g[i] + b[i];
        }
    });
    Ok(y)
}

pub fn silu_inplace(x: &mut Tensor) {
    let _t = Timer::start(&T_OTHER);
    x.data.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v = silu_f(*v)));
}

/// erf with an absolute error below 1.5e-7 (Abramowitz and Stegun 7.1.26), enough for f32 activations.
fn erf_approx(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}

pub fn gelu_inplace(x: &mut Tensor) {
    let _t = Timer::start(&T_OTHER);
    x.data.par_chunks_mut(1 << 14).for_each(|c| {
        c.iter_mut().for_each(|v| {
            let f = *v as f64;
            *v = (0.5 * f * (1.0 + erf_approx(f * std::f64::consts::FRAC_1_SQRT_2))) as f32;
        })
    });
}

pub fn quick_gelu_inplace(x: &mut Tensor) {
    let _t = Timer::start(&T_OTHER);
    x.data.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v /= 1.0 + (-1.702 * *v).exp()));
}

fn softmax_row(row: &mut [f32]) {
    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if mx == f32::NEG_INFINITY {
        row.fill(0.0);
        return;
    }
    let mut s = 0f32;
    for v in row.iter_mut() {
        *v = (*v - mx).exp();
        s += *v;
    }
    let inv = 1.0 / s;
    row.iter_mut().for_each(|v| *v *= inv);
}

/// Softmax over the last dimension.
pub fn softmax_last(x: &mut Tensor) {
    let _t = Timer::start(&T_OTHER);
    let dim = x.shape.last().copied().unwrap_or(0);
    if dim == 0 {
        return;
    }
    x.data.par_chunks_mut(dim).for_each(softmax_row);
}

// ---------------------------------------------------------------------------------------------------------------------
// linear

/// `x [..., in]`, `w [out,in]`, `bias [out]` -> `[..., out]`. The weight is converted and transposed in chunks of 64
/// output columns, one parallel task per chunk (and per block of 512 rows when there are many).
pub fn linear(x: &Tensor, w: &WTensor, bias: Option<&WTensor>) -> Result<Tensor, String> {
    let _t = Timer::start(&T_LINEAR);
    let (out, inn) = match w.shape.as_slice() {
        [o, i] => (*o, *i),
        s => return Err(format!("linear: weight must be [out,in], got {s:?}")),
    };
    let last = *x.shape.last().ok_or("linear: empty shape")?;
    if last != inn {
        return Err(format!("linear: input has {last} features but the weight expects {inn}"));
    }
    if let Some(b) = bias {
        if b.numel() != out {
            return Err(format!("linear: bias has {} values for {out} outputs", b.numel()));
        }
    }
    let t = if inn == 0 { 0 } else { x.numel() / inn };
    let mut shape = x.shape.clone();
    *shape.last_mut().unwrap() = out;
    let mut y = Tensor::zeros(&shape);
    if t == 0 || out == 0 {
        return Ok(y);
    }
    const OC: usize = 64;
    let tb = if t >= 1024 { 512 } else { t };
    let n_oc = (out + OC - 1) / OC;
    let n_tb = (t + tb - 1) / tb;
    let yp = SendPtr(y.data.as_mut_ptr());
    let bv = bias.map(|b| b.to_f32());
    let swap = plant(4);
    (0..n_oc * n_tb).into_par_iter().for_each(move |task| {
        let yp = yp;
        let (oci, tbi) = (task % n_oc, task / n_oc);
        let o0 = oci * OC;
        let cw = OC.min(out - o0);
        let t0 = tbi * tb;
        let rows = tb.min(t - t0);
        let mut wt = vec![0f32; inn * cw];
        let mut rowbuf = vec![0f32; inn];
        for oo in 0..cw {
            w.read_f32((o0 + oo) * inn, &mut rowbuf);
            for (kk, v) in rowbuf.iter().enumerate() {
                wt[kk * cw + oo] = *v;
            }
        }
        // SAFETY: tasks write disjoint (row block, column chunk) rectangles of y.
        unsafe {
            let cptr = yp.0.add(t0 * out + o0);
            gemm_serial(x.data.as_ptr().add(t0 * inn), inn, wt.as_ptr(), cw, cptr, out, rows, inn, cw);
            if let Some(bv) = &bv {
                if !swap {
                    for r in 0..rows {
                        for oo in 0..cw {
                            *cptr.add(r * out + oo) += bv[o0 + oo];
                        }
                    }
                }
            }
        }
    });
    Ok(y)
}

// ---------------------------------------------------------------------------------------------------------------------
// shapes

pub fn upsample_nearest_2x(x: &Tensor) -> Result<Tensor, String> {
    let _t = Timer::start(&T_OTHER);
    let (n, c, h, w) = nchw(x, "upsample")?;
    let mut y = Tensor::zeros(&[n, c, 2 * h, 2 * w]);
    if h == 0 || w == 0 {
        return Ok(y);
    }
    let off = plant(5);
    y.data.par_chunks_mut(4 * h * w).zip(x.data.par_chunks(h * w)).for_each(|(dst, src)| {
        for oy in 0..2 * h {
            let sy = (if off { (oy + 1) / 2 } else { oy / 2 }).min(h - 1);
            for ox in 0..2 * w {
                dst[oy * 2 * w + ox] = src[sy * w + ox / 2];
            }
        }
    });
    Ok(y)
}

pub fn add_inplace(a: &mut Tensor, b: &Tensor) -> Result<(), String> {
    let _t = Timer::start(&T_OTHER);
    if a.shape != b.shape {
        return Err(format!("add: shapes {:?} and {:?} differ", a.shape, b.shape));
    }
    a.data.par_chunks_mut(1 << 14).zip(b.data.par_chunks(1 << 14)).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(p, q)| *p += *q));
    Ok(())
}

pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let mut r = a.clone();
    add_inplace(&mut r, b)?;
    Ok(r)
}

pub fn concat_channels(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let _t = Timer::start(&T_OTHER);
    let (n, ca, h, w) = nchw(a, "concat")?;
    let (n2, cb, h2, w2) = nchw(b, "concat")?;
    if (n, h, w) != (n2, h2, w2) {
        return Err("concat: batch and spatial sizes differ".into());
    }
    let mut y = Tensor::zeros(&[n, ca + cb, h, w]);
    let hw = h * w;
    for ni in 0..n {
        let dst = &mut y.data[ni * (ca + cb) * hw..(ni + 1) * (ca + cb) * hw];
        dst[..ca * hw].copy_from_slice(&a.data[ni * ca * hw..(ni + 1) * ca * hw]);
        dst[ca * hw..].copy_from_slice(&b.data[ni * cb * hw..(ni + 1) * cb * hw]);
    }
    Ok(y)
}

/// `[n,c,h,w] -> [n,h*w,c]`.
pub fn nchw_to_tokens(x: &Tensor) -> Result<Tensor, String> {
    let _t = Timer::start(&T_OTHER);
    let (n, c, h, w) = nchw(x, "nchw_to_tokens")?;
    let hw = h * w;
    let mut y = Tensor::zeros(&[n, hw, c]);
    y.data.par_chunks_mut(c.max(1)).enumerate().for_each(|(i, row)| {
        let (ni, p) = (i / hw.max(1), i % hw.max(1));
        for (ci, v) in row.iter_mut().enumerate() {
            *v = x.data[(ni * c + ci) * hw + p];
        }
    });
    Ok(y)
}

/// `[n,h*w,c] -> [n,c,h,w]`.
pub fn tokens_to_nchw(x: &Tensor, h: usize, w: usize) -> Result<Tensor, String> {
    let _t = Timer::start(&T_OTHER);
    let (n, t, c) = match x.shape.as_slice() {
        [n, t, c] => (*n, *t, *c),
        s => return Err(format!("tokens_to_nchw: expected [b,t,c], got {s:?}")),
    };
    if t != h * w {
        return Err(format!("tokens_to_nchw: {t} tokens do not fill {h}x{w}"));
    }
    let mut y = Tensor::zeros(&[n, c, h, w]);
    let hw = h * w;
    y.data.par_chunks_mut(hw.max(1)).enumerate().for_each(|(i, plane)| {
        let (ni, ci) = (i / c.max(1), i % c.max(1));
        for (p, v) in plane.iter_mut().enumerate() {
            *v = x.data[(ni * hw + p) * c + ci];
        }
    });
    Ok(y)
}

/// `x [n,c,h,w] += v [n,c]` (the time-embedding projection added to every pixel of a channel).
pub fn add_channel_bias(x: &mut Tensor, v: &Tensor) -> Result<(), String> {
    let _t = Timer::start(&T_OTHER);
    let (n, c, h, w) = nchw(x, "add_channel_bias")?;
    if v.shape != [n, c] {
        return Err(format!("add_channel_bias: bias {:?} does not match [n={n}, c={c}]", v.shape));
    }
    x.data.par_chunks_mut((h * w).max(1)).enumerate().for_each(|(i, plane)| {
        let b = v.data[i];
        plane.iter_mut().for_each(|p| *p += b);
    });
    Ok(())
}

/// `x *= s`.
pub fn scale_inplace(x: &mut Tensor, s: f32) {
    let _t = Timer::start(&T_OTHER);
    x.data.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v *= s));
}

/// GEGLU of `x [..., 2d]`: `a * gelu(g)` with `a` the first half and `g` the second half of the last dimension -> `[..., d]`.
pub fn geglu(x: &Tensor) -> Result<Tensor, String> {
    let _t = Timer::start(&T_OTHER);
    let last = *x.shape.last().ok_or("geglu: empty shape")?;
    if last == 0 || last % 2 != 0 {
        return Err("geglu: the last dimension must be even".into());
    }
    let d = last / 2;
    let mut shape = x.shape.clone();
    *shape.last_mut().unwrap() = d;
    let mut y = Tensor::zeros(&shape);
    y.data.par_chunks_mut(d).zip(x.data.par_chunks(last)).for_each(|(o, row)| {
        for i in 0..d {
            let g = row[d + i] as f64;
            o[i] = row[i] * (0.5 * g * (1.0 + erf_approx(g * std::f64::consts::FRAC_1_SQRT_2))) as f32;
        }
    });
    Ok(y)
}

// ---------------------------------------------------------------------------------------------------------------------
// attention

const ATT_ROWS: usize = 64;

/// Multi-head attention on projected `q [b,tq,c]`, `k,v [b,tk,c]` (`c = heads * dh`, scale `1/sqrt(dh)`), result `[b,tq,c]`.
/// Each task takes one head and a block of 64 query rows: scores `[64,tk]` by a matrix product with the transposed keys,
/// softmax, then the product with the values, so the memory per task is `64 * tk` floats.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, causal: bool) -> Result<Tensor, String> {
    let _t = Timer::start(&T_ATTN);
    let dims = |t: &Tensor, n: &str| match t.shape.as_slice() {
        [b, t, c] => Ok((*b, *t, *c)),
        s => Err(format!("attention: {n} must be [b,t,c], got {s:?}")),
    };
    let (b, tq, c) = dims(q, "q")?;
    let (bk, tk, ck) = dims(k, "k")?;
    let (bv, tv, cv) = dims(v, "v")?;
    if (b, c) != (bk, ck) || (bk, tk, ck) != (bv, tv, cv) {
        return Err("attention: q, k and v shapes do not match".into());
    }
    if heads == 0 || c % heads != 0 {
        return Err(format!("attention: {c} channels are not divisible by {heads} heads"));
    }
    if causal && tq != tk {
        return Err("attention: a causal mask needs as many queries as keys".into());
    }
    let dh = c / heads;
    let scale = 1.0 / (dh as f32).sqrt();
    let (q, k) = if plant(6) { (k, q) } else { (q, k) };
    let (tq, tk) = if plant(6) { (tk, tq) } else { (tq, tk) };
    let mut out = Tensor::zeros(&[b, tq, c]);
    if tq == 0 || tk == 0 {
        return Ok(out);
    }
    for bi in 0..b {
        let qb = &q.data[bi * tq * c..(bi + 1) * tq * c];
        let kb = &k.data[bi * tk * c..(bi + 1) * tk * c];
        let vb = &v.data[bi * tk * c..(bi + 1) * tk * c];
        // transposed keys per head: [dh, tk]
        let mut kt = vec![0f32; heads * dh * tk];
        kt.par_chunks_mut(dh * tk).enumerate().for_each(|(h, dst)| {
            for t in 0..tk {
                for d in 0..dh {
                    dst[d * tk + t] = kb[t * c + h * dh + d];
                }
            }
        });
        let nb = (tq + ATT_ROWS - 1) / ATT_ROWS;
        let op = SendPtr(out.data[bi * tq * c..].as_mut_ptr());
        let kt = &kt;
        (0..heads * nb).into_par_iter().for_each(move |task| {
            let op = op;
            let (h, blk) = (task / nb, task % nb);
            let i0 = blk * ATT_ROWS;
            let rows = ATT_ROWS.min(tq - i0);
            let mut s = vec![0f32; rows * tk];
            // SAFETY: each task writes the columns h*dh..(h+1)*dh of its own rows of `out`.
            unsafe {
                gemm_serial(qb.as_ptr().add(i0 * c + h * dh), c, kt.as_ptr().add(h * dh * tk), tk, s.as_mut_ptr(), tk, rows, dh, tk);
            }
            for r in 0..rows {
                let row = &mut s[r * tk..(r + 1) * tk];
                row.iter_mut().for_each(|x| *x *= scale);
                if causal {
                    let lim = (i0 + r + 1).min(tk);
                    row[lim..].fill(f32::NEG_INFINITY);
                }
                softmax_row(row);
            }
            unsafe {
                gemm_serial(s.as_ptr(), tk, vb.as_ptr().add(h * dh), c, op.0.add(i0 * c + h * dh), c, rows, tk, dh);
            }
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
#[cfg(test)]
#[path = "ops_tests.rs"]
pub(crate) mod tests;
