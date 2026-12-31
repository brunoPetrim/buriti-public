//! LoRA training, step P0 (`docs/LORA-TRAINING.md`): measurement code and the layer forward and backward of the trainer. Part of the
//! program since A24-LORAP1 (the trainer of `lora_job.rs`); the tests, the planted-bug hooks and the measurements stay `#[cfg(test)]` or `#[ignore]`.
//!
//! A self-contained f32 forward and backward of ONE dense transformer layer (Qwen2 / Qwen3 / Llama shape: RMSNorm, q/k/v
//! projections with optional bias, optional per-head QK RMSNorm (Qwen3), RoPE (NeoX or adjacent pairs), causal attention
//! with GQA, o projection, SwiGLU MLP, residuals) plus the LoRA part on the seven matrices (q, k, v, o, gate, up, down).
//! The frozen weights stay in their stored format (`Mat` over the GGUF bytes) and are dequantized on the fly in tiles with
//! the engine's own `dequant_row`; the whole matrix is never held in f32.
//!
//! Layout: activations are row-major `[T, features]`; a weight `Mat` is `[rows = out, cols = in]` as in the GGUF.
//! The LoRA pair is stored `a: [r, in]` and `bt: [r, out]` (B transposed, so every inner loop is a long contiguous axpy or
//! dot; an exporter writes `lora_B = bt^T`, the shape `[out, r]` of D127). Scale = alpha / r.
//!
//! Tests (all `#[test]`, no model file): finite differences against the analytic gradients on a tiny synthetic layer with
//! planted bugs (`BURITI_PLANT_LORA=1..8`), parallel versus sequential, tile kernels versus a naive product, the tape size
//! formula. The ignored `lora_p0_cost` is the measurement: see its doc comment.
#![allow(dead_code)]

use super::gguf::{Dtype, Gguf};
use super::quant::{dequant_row, dot_f32};
use rayon::prelude::*;
use std::borrow::Cow;
use std::path::Path;
use std::time::Instant;

// ---------------------------------------------------------------------------------------------------------------------
// Configuration, weights
// ---------------------------------------------------------------------------------------------------------------------

/// Index of the seven adaptable matrices.
const M_Q: usize = 0;
const M_K: usize = 1;
const M_V: usize = 2;
const M_O: usize = 3;
const M_G: usize = 4;
const M_U: usize = 5;
const M_D: usize = 6;
const MAT_NAMES: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];

/// Execution context: `par` switches the rayon version on.
#[derive(Clone, Copy)]
struct Cx {
    par: bool,
}

#[derive(Clone, Debug)]
struct Cfg {
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    ff: usize,
    eps: f32,
    theta: f32,
    /// RoPE pairs (2i, 2i+1) (Llama) instead of (i, i + hd/2) (NeoX: Qwen2, Qwen3)
    rope_norm: bool,
    /// per-head RMSNorm of q and k before RoPE (Qwen3)
    qk_norm: bool,
    /// bias in the q, k, v projections (Qwen2)
    bias: bool,
    /// what the other dense architectures add (A25-LORAARCH); all neutral for Qwen2, Qwen3 and plain Llama
    x: ArchX,
}

/// The features of the dense architectures beyond the Qwen2 / Qwen3 / Llama layer (A25-LORAARCH). The defaults change nothing.
/// Each field mirrors the same rule of the own engine (`model.rs`, `Model::load_with` and `forward_batch`).
#[derive(Clone, Debug)]
struct ArchX {
    /// the embedding is multiplied by this (Gemma: sqrt(d); Granite: `embedding_scale`)
    embed_scale: f32,
    /// GeGLU (tanh GELU) instead of SwiGLU (Gemma 3)
    gelu: bool,
    /// the attention scale (0 = 1 / sqrt(head_dim)); Gemma 3 27B and Granite carry their own
    att_scale: f32,
    /// the branch of each sub-block is multiplied by this before the residual sum (Granite `residual_scale`)
    residual_scale: f32,
    /// the logits are divided by this (Granite `logit_scale`; 0 = no)
    logit_scale: f32,
    /// sliding window in positions (0 = none); which layers use it: `swa_all` or the `swa_pattern` rule
    window: usize,
    swa_all: bool,
    /// Gemma 3: layers with `i % pattern < pattern - 1` are local (window and the local RoPE table); 0 = none
    swa_pattern: usize,
    /// SmolLM3: every `nope_every`-th layer (1-based) has no RoPE; 0 = none
    nope_every: usize,
    /// rotated dimensions per head (0 = all, `hd`); Phi-4-mini rotates a part
    n_rot: usize,
    /// inverse frequencies of the global RoPE (`n_rot / 2` values; empty = `theta^(-2i/n_rot)`); carries the Llama 3
    /// `rope_freqs.weight`, the Phi-3.5 `short` factors, linear scaling and YaRN, exactly as the engine builds them
    rope_inv: Vec<f32>,
    /// inverse frequencies of the local layers (Gemma 3; empty = no separate table)
    rope_inv_local: Vec<f32>,
    /// multiplies sine and cosine (`rope.scaling.attn_factor`)
    rope_mscale: f32,
    /// the model has the post-attention and post-feed-forward norms (Gemma 3)
    post_norms: bool,
    /// Phi-3: `attn_qkv` is one matrix `[q; k; v]` and one LoRA pair adapts it
    fused_qkv: bool,
    /// Phi-3: `ffn_up` is one matrix `[gate; up]` and one LoRA pair adapts it
    fused_gate_up: bool,
    /// longest context the short RoPE factors are valid for (0 = no limit); longer runs would need the `long` set
    ctx_limit: usize,
}

impl Default for ArchX {
    fn default() -> ArchX {
        ArchX {
            embed_scale: 1.0,
            gelu: false,
            att_scale: 0.0,
            residual_scale: 1.0,
            logit_scale: 0.0,
            window: 0,
            swa_all: false,
            swa_pattern: 0,
            nope_every: 0,
            n_rot: 0,
            rope_inv: Vec::new(),
            rope_inv_local: Vec::new(),
            rope_mscale: 1.0,
            post_norms: false,
            fused_qkv: false,
            fused_gate_up: false,
            ctx_limit: 0,
        }
    }
}

impl Cfg {
    fn qd(&self) -> usize {
        self.nh * self.hd
    }
    fn kvd(&self) -> usize {
        self.nkv * self.hd
    }
    /// Rotated dimensions of a head.
    fn n_rot(&self) -> usize {
        if self.x.n_rot == 0 { self.hd } else { self.x.n_rot }
    }
    /// Attention scale.
    fn att_scale(&self) -> f32 {
        if self.x.att_scale > 0.0 { self.x.att_scale } else { 1.0 / (self.hd as f32).sqrt() }
    }
    /// (in, out) of the matrix `i` as the model stores it (q, k, v, gate and up are separate matrices here; a fused file is viewed in slices).
    fn mat_dims(&self, i: usize) -> (usize, usize) {
        match i {
            M_Q => (self.d, self.qd()),
            M_K | M_V => (self.d, self.kvd()),
            M_O => (self.qd(), self.d),
            M_G | M_U => (self.d, self.ff),
            _ => (self.ff, self.d),
        }
    }
    /// Does the adapter have a LoRA pair in slot `i`? With a fused matrix the pair sits in the first slot of the group (q, gate) and the
    /// other slots (k, v, up) stay empty.
    fn has_slot(&self, i: usize) -> bool {
        !((self.x.fused_qkv && (i == M_K || i == M_V)) || (self.x.fused_gate_up && i == M_U))
    }
    /// (in, out) of the LoRA pair of slot `i` (the fused slots span the whole fused matrix).
    fn dims(&self, i: usize) -> (usize, usize) {
        match i {
            M_Q if self.x.fused_qkv => (self.d, self.qd() + 2 * self.kvd()),
            M_G if self.x.fused_gate_up => (self.d, 2 * self.ff),
            _ => self.mat_dims(i),
        }
    }
    /// LoRA parameters of one layer for rank `r` on all adapted matrices.
    fn lora_params(&self, r: usize) -> usize {
        (0..7).filter(|&i| self.has_slot(i)).map(|i| {
            let (a, b) = self.dims(i);
            r * (a + b)
        }).sum()
    }
    /// (sliding window active, local RoPE table, no RoPE) of layer `i`.
    fn layer_flags(&self, i: usize) -> (bool, bool, bool) {
        let pat = self.x.swa_pattern > 0 && i % self.x.swa_pattern < self.x.swa_pattern - 1;
        let swa = self.x.window > 0 && (self.x.swa_all || pat);
        let local = self.x.window > 0 && pat;
        let nope = self.x.nope_every > 0 && (i + 1) % self.x.nope_every == 0;
        (swa, local, nope)
    }
}

/// A frozen weight matrix in its stored format (or f32 bytes for the synthetic layer).
struct Mat<'a> {
    dtype: Dtype,
    bytes: Cow<'a, [u8]>,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl<'a> Mat<'a> {
    fn from_gguf(g: &'a Gguf, name: &str) -> Result<Mat<'a>, String> {
        let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor: {name}"))?;
        let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("tensor {name}: quantization type {} is not supported", info.ggml_type))?;
        let cols = info.dims[0];
        let rows: usize = info.dims[1..].iter().product();
        let (be, bb) = dtype.block();
        if cols % be != 0 {
            return Err(format!("tensor {name}: {cols} columns is not a multiple of the block size {be}"));
        }
        let row_bytes = cols / be * bb;
        let end = rows.checked_mul(row_bytes).and_then(|n| n.checked_add(info.offset)).ok_or("tensor size overflow")?;
        let bytes = g.mmap.get(info.offset..end).ok_or_else(|| format!("tensor {name} goes past the end of the file"))?;
        Ok(Mat { dtype, bytes: Cow::Borrowed(bytes), rows, cols, row_bytes })
    }

    fn from_f32(v: &[f32], rows: usize, cols: usize) -> Mat<'static> {
        assert_eq!(v.len(), rows * cols);
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        Mat { dtype: Dtype::F32, bytes: Cow::Owned(bytes), rows, cols, row_bytes: cols * 4 }
    }

    /// A view of `n` rows from row `r0` (a slice of a fused matrix: Phi-3 `[q; k; v]` and `[gate; up]`). Only for a matrix that
    /// borrows the file.
    fn rows_view(&self, r0: usize, n: usize) -> Result<Mat<'a>, String> {
        let Cow::Borrowed(b) = &self.bytes else { return Err("cannot take rows of an owned matrix".to_string()) };
        let b: &'a [u8] = *b;
        if r0 + n > self.rows {
            return Err("the rows of the fused matrix do not add up".to_string());
        }
        Ok(Mat { dtype: self.dtype, bytes: Cow::Borrowed(&b[r0 * self.row_bytes..(r0 + n) * self.row_bytes]), rows: n, cols: self.cols, row_bytes: self.row_bytes })
    }

    /// Dequantizes rows `r0..r1` into `out` (`(r1 - r0) * cols` floats).
    fn dequant_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        for (i, r) in (r0..r1).enumerate() {
            dequant_row(self.dtype, &self.bytes[r * self.row_bytes..(r + 1) * self.row_bytes], &mut out[i * self.cols..(i + 1) * self.cols]);
        }
    }
}

struct LayerW<'a> {
    attn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    wg: Mat<'a>,
    wu: Mat<'a>,
    wd: Mat<'a>,
    /// Gemma 3: norms after the attention and after the feed-forward, applied to the branch before the residual sum
    post_attn_norm: Option<Vec<f32>>,
    post_ffn_norm: Option<Vec<f32>>,
    /// sliding window on this layer, the local RoPE table on this layer, no RoPE on this layer (`Cfg::layer_flags`)
    swa: bool,
    local: bool,
    nope: bool,
}

impl<'a> LayerW<'a> {
    fn mat(&self, i: usize) -> &Mat<'a> {
        match i {
            M_Q => &self.wq,
            M_K => &self.wk,
            M_V => &self.wv,
            M_O => &self.wo,
            M_G => &self.wg,
            M_U => &self.wu,
            _ => &self.wd,
        }
    }
    fn stored_bytes(&self) -> usize {
        (0..7).map(|i| self.mat(i).bytes.len()).sum()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tile kernels: y = x W^T and dx += dy W over a tile of dequantized rows (blocked, AVX2 when the CPU has it)
// ---------------------------------------------------------------------------------------------------------------------

/// Floats of a tile of the weight (512 KB).
const TILE_FLOATS: usize = 131072;

/// Four dot products with the same vector `w` (shares the loads of `w`), 8 accumulators each so that it vectorizes.
#[inline(always)]
fn dot4(x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32], w: &[f32]) -> [f32; 4] {
    let n = w.len();
    let (x0, x1, x2, x3) = (&x0[..n], &x1[..n], &x2[..n], &x3[..n]);
    let (mut a0, mut a1, mut a2, mut a3) = ([0f32; 8], [0f32; 8], [0f32; 8], [0f32; 8]);
    let nc = n / 8 * 8;
    let mut i = 0;
    while i < nc {
        for l in 0..8 {
            let wv = w[i + l];
            a0[l] += x0[i + l] * wv;
            a1[l] += x1[i + l] * wv;
            a2[l] += x2[i + l] * wv;
            a3[l] += x3[i + l] * wv;
        }
        i += 8;
    }
    let mut r = [a0.iter().sum::<f32>(), a1.iter().sum::<f32>(), a2.iter().sum::<f32>(), a3.iter().sum::<f32>()];
    for j in nc..n {
        let wv = w[j];
        r[0] += x0[j] * wv;
        r[1] += x1[j] * wv;
        r[2] += x2[j] * wv;
        r[3] += x3[j] * wv;
    }
    r
}

/// Rows of `x` kept together so that the block stays in the L2 cache (about 128 KB).
#[inline(always)]
fn t_block(k: usize) -> usize {
    ((131072 / (4 * k.max(1))) / 4 * 4).clamp(4, 64)
}

/// `y[ti * tr + o] = dot(x[ti], w[o])` for `ti` in `0..t`, `o` in `0..tr`; `x` is `[t, k]`, `w` is `[tr, k]`.
#[inline(always)]
fn tile_nt_impl(x: &[f32], t: usize, k: usize, w: &[f32], tr: usize, y: &mut [f32]) {
    let tb = t_block(k);
    let mut t0 = 0;
    while t0 < t {
        let t1 = (t0 + tb).min(t);
        for o in 0..tr {
            let wr = &w[o * k..(o + 1) * k];
            let mut ti = t0;
            while ti + 4 <= t1 {
                let r = dot4(&x[ti * k..(ti + 1) * k], &x[(ti + 1) * k..(ti + 2) * k], &x[(ti + 2) * k..(ti + 3) * k], &x[(ti + 3) * k..(ti + 4) * k], wr);
                for q in 0..4 {
                    y[(ti + q) * tr + o] = r[q];
                }
                ti += 4;
            }
            while ti < t1 {
                y[ti * tr + o] = dot_f32(&x[ti * k..(ti + 1) * k], wr);
                ti += 1;
            }
        }
        t0 = t1;
    }
}

/// `dx[ti] += sum_o dy[ti * stride + off + o] * w[o]`; `dx` is `[t, k]`, `w` is `[tr, k]`.
#[inline(always)]
fn tile_bwd_impl(dy: &[f32], stride: usize, off: usize, w: &[f32], tr: usize, t: usize, k: usize, dx: &mut [f32]) {
    let tb = t_block(k);
    let mut t0 = 0;
    while t0 < t {
        let t1 = (t0 + tb).min(t);
        let mut o = 0;
        while o + 4 <= tr {
            let (w0, w1, w2, w3) = (&w[o * k..(o + 1) * k], &w[(o + 1) * k..(o + 2) * k], &w[(o + 2) * k..(o + 3) * k], &w[(o + 3) * k..(o + 4) * k]);
            for ti in t0..t1 {
                let b = ti * stride + off + o;
                let (s0, s1, s2, s3) = (dy[b], dy[b + 1], dy[b + 2], dy[b + 3]);
                let row = &mut dx[ti * k..(ti + 1) * k];
                let n = row.len();
                let (w0, w1, w2, w3) = (&w0[..n], &w1[..n], &w2[..n], &w3[..n]);
                for i in 0..n {
                    row[i] += s0 * w0[i] + s1 * w1[i] + s2 * w2[i] + s3 * w3[i];
                }
            }
            o += 4;
        }
        while o < tr {
            let wr = &w[o * k..(o + 1) * k];
            for ti in t0..t1 {
                let s = dy[ti * stride + off + o];
                let row = &mut dx[ti * k..(ti + 1) * k];
                let n = row.len();
                let wr = &wr[..n];
                for i in 0..n {
                    row[i] += s * wr[i];
                }
            }
            o += 1;
        }
        t0 = t1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_nt_avx2(x: &[f32], t: usize, k: usize, w: &[f32], tr: usize, y: &mut [f32]) {
    tile_nt_impl(x, t, k, w, tr, y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_bwd_avx2(dy: &[f32], stride: usize, off: usize, w: &[f32], tr: usize, t: usize, k: usize, dx: &mut [f32]) {
    tile_bwd_impl(dy, stride, off, w, tr, t, k, dx)
}

fn tile_nt(x: &[f32], t: usize, k: usize, w: &[f32], tr: usize, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if super::quant::has_avx2_fma_for_test() {
            // SAFETY: the CPU has AVX2 and FMA (checked at run time).
            unsafe { tile_nt_avx2(x, t, k, w, tr, y) };
            return;
        }
    }
    tile_nt_impl(x, t, k, w, tr, y)
}

fn tile_bwd(dy: &[f32], stride: usize, off: usize, w: &[f32], tr: usize, t: usize, k: usize, dx: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if super::quant::has_avx2_fma_for_test() {
            // SAFETY: the CPU has AVX2 and FMA (checked at run time).
            unsafe { tile_bwd_avx2(dy, stride, off, w, tr, t, k, dx) };
            return;
        }
    }
    tile_bwd_impl(dy, stride, off, w, tr, t, k, dx)
}

/// `y[t, rows] = x[t, cols] W^T` (overwrites `y`), dequantizing W tile by tile.
fn mat_fwd(cx: Cx, w: &Mat, x: &[f32], t: usize, y: &mut [f32]) {
    let (rows, k) = (w.rows, w.cols);
    assert_eq!(x.len(), t * k);
    assert_eq!(y.len(), t * rows);
    let tr = (TILE_FLOATS / k).clamp(4, 64);
    let starts: Vec<usize> = (0..rows).step_by(tr).collect();
    let work = |&r0: &usize| -> (usize, usize, Vec<f32>) {
        let r1 = (r0 + tr).min(rows);
        let n = r1 - r0;
        let mut tile = vec![0f32; n * k];
        w.dequant_rows(r0, r1, &mut tile);
        let mut yb = vec![0f32; t * n];
        tile_nt(x, t, k, &tile, n, &mut yb);
        (r0, n, yb)
    };
    let scatter = |r0: usize, n: usize, yb: &[f32], y: &mut [f32]| {
        for ti in 0..t {
            y[ti * rows + r0..ti * rows + r0 + n].copy_from_slice(&yb[ti * n..(ti + 1) * n]);
        }
    };
    if cx.par {
        let res: Vec<(usize, usize, Vec<f32>)> = starts.par_iter().map(work).collect();
        for (r0, n, yb) in res {
            scatter(r0, n, &yb, y);
        }
    } else {
        for s in &starts {
            let (r0, n, yb) = work(s);
            scatter(r0, n, &yb, y);
        }
    }
}

/// `dx[t, cols] += dy[t, rows] W` (the gradient through a frozen matrix), dequantizing W tile by tile.
/// Parallel version: the tiles are split in one contiguous group per thread, each group has its own partial `dx`.
fn mat_bwd_x(cx: Cx, w: &Mat, dy: &[f32], t: usize, dx: &mut [f32]) {
    let (rows, k) = (w.rows, w.cols);
    assert_eq!(dy.len(), t * rows);
    assert_eq!(dx.len(), t * k);
    let tr = (TILE_FLOATS / k).clamp(4, 64);
    let starts: Vec<usize> = (0..rows).step_by(tr).collect();
    let run = |grp: &[usize], acc: &mut [f32]| {
        for &r0 in grp {
            let r1 = (r0 + tr).min(rows);
            let n = r1 - r0;
            let mut tile = vec![0f32; n * k];
            w.dequant_rows(r0, r1, &mut tile);
            tile_bwd(dy, rows, r0, &tile, n, t, k, acc);
        }
    };
    if cx.par {
        let nth = rayon::current_num_threads().max(1);
        let per = starts.len().div_ceil(nth).max(1);
        let parts: Vec<Vec<f32>> = starts
            .par_chunks(per)
            .map(|grp| {
                let mut acc = vec![0f32; t * k];
                run(grp, &mut acc);
                acc
            })
            .collect();
        for p in &parts {
            for (a, b) in dx.iter_mut().zip(p) {
                *a += *b;
            }
        }
    } else {
        run(&starts, dx);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Small dense helpers and the LoRA pair
// ---------------------------------------------------------------------------------------------------------------------

fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yy, xx) in y.iter_mut().zip(x) {
        *yy += a * xx;
    }
}

/// Runs `f(row index, row)` over the rows of `buf`, in parallel when `cx.par`.
fn rows_mut<F>(cx: Cx, buf: &mut [f32], rowlen: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    if rowlen == 0 {
        return;
    }
    if cx.par {
        buf.par_chunks_mut(rowlen).enumerate().for_each(|(i, r)| f(i, r));
    } else {
        for (i, r) in buf.chunks_mut(rowlen).enumerate() {
            f(i, r);
        }
    }
}

#[derive(Clone)]
struct Lora {
    r: usize,
    inn: usize,
    out: usize,
    /// `[r, in]`
    a: Vec<f32>,
    /// `[r, out]` (B transposed)
    bt: Vec<f32>,
}

struct LoraGrad {
    da: Vec<f32>,
    dbt: Vec<f32>,
}

impl Lora {
    fn grad_zeros(&self) -> LoraGrad {
        LoraGrad { da: vec![0.0; self.a.len()], dbt: vec![0.0; self.bt.len()] }
    }
}

struct LayerLora {
    m: [Option<Lora>; 7],
}

struct LayerGrad {
    g: [Option<LoraGrad>; 7],
}

impl LayerLora {
    /// Random pair on every matrix (`a` and `bt` both nonzero, so that every gradient is nonzero in the checks).
    fn random(c: &Cfg, r: usize, rng: &mut Rng, a_scale: f32, b_scale: f32) -> LayerLora {
        LayerLora {
            m: std::array::from_fn(|i| {
                if !c.has_slot(i) {
                    return None;
                }
                let (inn, out) = c.dims(i);
                Some(Lora { r, inn, out, a: (0..r * inn).map(|_| rng.f() * a_scale).collect(), bt: (0..r * out).map(|_| rng.f() * b_scale).collect() })
            }),
        }
    }
    fn zeros_like(&self) -> LayerGrad {
        LayerGrad { g: std::array::from_fn(|i| self.m[i].as_ref().map(|l| l.grad_zeros())) }
    }
}

/// `h[t, r] = x A^T`
fn lora_h(cx: Cx, lo: &Lora, x: &[f32], t: usize) -> Vec<f32> {
    let mut h = vec![0f32; t * lo.r];
    rows_mut(cx, &mut h, lo.r, |ti, hr| {
        let xr = &x[ti * lo.inn..(ti + 1) * lo.inn];
        for k in 0..lo.r {
            hr[k] = dot_f32(xr, &lo.a[k * lo.inn..(k + 1) * lo.inn]);
        }
    });
    h
}

/// `y += scale * (x A^T) B^T`
fn lora_fwd(cx: Cx, lo: &Lora, scale: f32, x: &[f32], t: usize, y: &mut [f32]) {
    let h = lora_h(cx, lo, x, t);
    let (r, out) = (lo.r, lo.out);
    rows_mut(cx, y, out, |ti, yr| {
        for k in 0..r {
            axpy(scale * h[ti * r + k], &lo.bt[k * out..(k + 1) * out], yr);
        }
    });
}

/// Gradients of the pair given the input `x` and `dy` (the gradient of the output of the adapted matrix):
/// `dBt[k,o] += s sum_t h[t,k] dy[t,o]`, `dA[k,i] += sum_t dH[t,k] x[t,i]` with `dH = s dy B`, and `dx += dH A`.
fn lora_bwd(cx: Cx, lo: &Lora, scale: f32, x: &[f32], t: usize, dy: &[f32], dx: &mut [f32], g: &mut LoraGrad, plant: u32) {
    let (r, inn, out) = (lo.r, lo.inn, lo.out);
    let h = lora_h(cx, lo, x, t);
    let mut dh = vec![0f32; t * r];
    rows_mut(cx, &mut dh, r, |ti, dr| {
        let dyr = &dy[ti * out..(ti + 1) * out];
        for k in 0..r {
            dr[k] = scale * dot_f32(dyr, &lo.bt[k * out..(k + 1) * out]);
        }
    });
    let sb = if plant == 4 { 1.0 } else { scale };
    rows_mut(cx, &mut g.dbt, out, |k, row| {
        for ti in 0..t {
            axpy(sb * h[ti * r + k], &dy[ti * out..(ti + 1) * out], row);
        }
    });
    rows_mut(cx, &mut g.da, inn, |k, row| {
        for ti in 0..t {
            axpy(dh[ti * r + k], &x[ti * inn..(ti + 1) * inn], row);
        }
    });
    rows_mut(cx, dx, inn, |ti, row| {
        for k in 0..r {
            axpy(dh[ti * r + k], &lo.a[k * inn..(k + 1) * inn], row);
        }
    });
}

fn lora_bwd_opt(cx: Cx, lo: Option<&LayerLora>, i: usize, scale: f32, x: &[f32], t: usize, dy: &[f32], dx: &mut [f32], gr: &mut LayerGrad, plant: u32) {
    if let Some(l) = lo.and_then(|l| l.m[i].as_ref()) {
        let g = gr.g[i].as_mut().expect("gradient buffer of an adapted matrix");
        lora_bwd(cx, l, scale, x, t, dy, dx, g, plant);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// RMSNorm, RoPE, attention
// ---------------------------------------------------------------------------------------------------------------------

/// `y = x * rstd * w` per row of length `n`; `rstd` gets one value per row.
fn rmsnorm_fwd(x: &[f32], w: &[f32], n: usize, eps: f32, y: &mut [f32], rstd: &mut [f32]) {
    for (ri, (xr, yr)) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)).enumerate() {
        let ss = dot_f32(xr, xr);
        let r = 1.0 / (ss / n as f32 + eps).sqrt();
        rstd[ri] = r;
        for i in 0..n {
            yr[i] = xr[i] * r * w[i];
        }
    }
}

/// `dx += d(rmsnorm)/dx * dy`: `dx_i = r dy_i w_i - x_i r^3 / n sum_j dy_j w_j x_j`.
fn rmsnorm_bwd(x: &[f32], w: &[f32], rstd: &[f32], dy: &[f32], n: usize, dx: &mut [f32], plant: u32) {
    for (ri, ((xr, dyr), dxr)) in x.chunks_exact(n).zip(dy.chunks_exact(n)).zip(dx.chunks_exact_mut(n)).enumerate() {
        let r = rstd[ri];
        let mut s = 0f32;
        for i in 0..n {
            s += dyr[i] * w[i] * xr[i];
        }
        let c = if plant == 5 { 0.0 } else { r * r * r * s / n as f32 };
        for i in 0..n {
            dxr[i] += r * dyr[i] * w[i] - xr[i] * c;
        }
    }
}

/// (sin, cos) of `pos * inv[i]` for `pos` in `0..t`, `i` in `0..n_rot/2`, multiplied by `rope_mscale`. `inv` empty means
/// `theta^(-2i/n_rot)` (the plain RoPE of Qwen and Llama without scaling); otherwise the inverse frequencies the engine built.
fn rope_one(c: &Cfg, t: usize, inv_tab: &[f32]) -> Vec<(f32, f32)> {
    let nrot = c.n_rot();
    let half = nrot / 2;
    let ms = c.x.rope_mscale as f64;
    let mut cs = Vec::with_capacity(t * half);
    for pos in 0..t {
        for i in 0..half {
            let inv = if inv_tab.is_empty() { (c.theta as f64).powf(-2.0 * i as f64 / nrot as f64) } else { inv_tab[i] as f64 };
            let (s, co) = (pos as f64 * inv).sin_cos();
            cs.push(((s * ms) as f32, (co * ms) as f32));
        }
    }
    cs
}

/// The RoPE table of a run over `t` positions: the global one, followed by the local one when the model has local layers (Gemma 3).
/// A layer takes its half with `layer_cs`.
fn rope_table(c: &Cfg, t: usize) -> Vec<(f32, f32)> {
    let mut cs = rope_one(c, t, &c.x.rope_inv);
    if !c.x.rope_inv_local.is_empty() {
        cs.extend(rope_one(c, t, &c.x.rope_inv_local));
    }
    cs
}

/// The table a layer uses: its own (local) half when the model has two tables and the layer is local, else the global one.
fn layer_cs<'a>(c: &Cfg, local: bool, cs: &'a [(f32, f32)], t: usize) -> &'a [(f32, f32)] {
    let n = t * (c.n_rot() / 2);
    if local && cs.len() == 2 * n && n > 0 {
        &cs[n..]
    } else {
        &cs[..n.min(cs.len())]
    }
}

/// Rotates every head of `x` (`[t, nheads * hd]`); `inverse` rotates the other way (the gradient of the rotation).
fn rope_apply(x: &mut [f32], t: usize, nheads: usize, hd: usize, cs: &[(f32, f32)], norm: bool, inverse: bool) {
    // `cs` holds `n_rot / 2` pairs per position: only the first `n_rot` dimensions of a head rotate (partial RoPE, Phi-4-mini)
    let half = if t == 0 { hd / 2 } else { cs.len() / t };
    for ti in 0..t {
        for h in 0..nheads {
            let v = &mut x[(ti * nheads + h) * hd..(ti * nheads + h + 1) * hd];
            for i in 0..half {
                let (mut s, co) = cs[ti * half + i];
                if inverse {
                    s = -s;
                }
                let (ia, ib) = if norm { (2 * i, 2 * i + 1) } else { (i, i + half) };
                let (a, b) = (v[ia], v[ib]);
                v[ia] = a * co - b * s;
                v[ib] = a * s + b * co;
            }
        }
    }
}

/// Causal self-attention with GQA: `ctx[t, nh * hd]` from `q[t, nh * hd]`, `k, v[t, nkv * hd]` (already rotated).
fn attn_fwd(cx: Cx, c: &Cfg, t: usize, q: &[f32], k: &[f32], v: &[f32], ctx: &mut [f32], win: usize) {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    let gs = nh / nkv;
    let (qd, kvd) = (nh * hd, nkv * hd);
    let scale = c.att_scale();
    let head = |h: usize| -> Vec<f32> {
        let g = h / gs;
        let mut out = vec![0f32; t * hd];
        let mut s = vec![0f32; t];
        for ti in 0..t {
            let qv = &q[ti * qd + h * hd..ti * qd + (h + 1) * hd];
            // sliding window: the last `win` positions including this one (the engine's `t0`)
            let j0 = if win > 0 { (ti + 1).saturating_sub(win) } else { 0 };
            let mut mx = f32::NEG_INFINITY;
            for j in j0..=ti {
                let sc = dot_f32(qv, &k[j * kvd + g * hd..j * kvd + (g + 1) * hd]) * scale;
                s[j] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum = 0f32;
            for j in j0..=ti {
                let e = (s[j] - mx).exp();
                s[j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            let o = &mut out[ti * hd..(ti + 1) * hd];
            for j in j0..=ti {
                axpy(s[j] * inv, &v[j * kvd + g * hd..j * kvd + (g + 1) * hd], o);
            }
        }
        out
    };
    let heads: Vec<Vec<f32>> = if cx.par { (0..nh).into_par_iter().map(head).collect() } else { (0..nh).map(head).collect() };
    for (h, o) in heads.iter().enumerate() {
        for ti in 0..t {
            ctx[ti * qd + h * hd..ti * qd + (h + 1) * hd].copy_from_slice(&o[ti * hd..(ti + 1) * hd]);
        }
    }
}

struct GroupGrad {
    /// `[gs][t][hd]`
    dq: Vec<f32>,
    /// `[t][hd]`
    dk: Vec<f32>,
    dv: Vec<f32>,
}

/// Backward of `attn_fwd`: recomputes the probabilities (nothing of the `[T, T]` matrices is stored) and returns
/// `(dq[t, nh*hd], dk[t, nkv*hd], dv[t, nkv*hd])`. One task per key/value group (the heads of a group add into the same dk, dv).
fn attn_bwd(cx: Cx, c: &Cfg, t: usize, q: &[f32], k: &[f32], v: &[f32], dctx: &[f32], win: usize, plant: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nh, nkv, hd) = (c.nh, c.nkv, c.hd);
    // planted A25 bugs: 101 the backward uses 1/sqrt(head_dim) whatever the model's attention scale, 102 the group size is taken from the key/value heads of a model without grouping, 104 the window is ignored
    let gs = if plant == 102 && nh >= 2 * nkv { (nh / nkv) / 2 } else { nh / nkv };
    let (qd, kvd) = (nh * hd, nkv * hd);
    let scale = if plant == 101 { 1.0 / (hd as f32).sqrt() } else { c.att_scale() };
    let group = |g: usize| -> GroupGrad {
        let mut dq = vec![0f32; gs * t * hd];
        let mut dk = vec![0f32; t * hd];
        let mut dv = vec![0f32; t * hd];
        let mut p = vec![0f32; t];
        let mut dp = vec![0f32; t];
        for hi in 0..gs {
            let h = g * gs + hi;
            for ti in 0..t {
                let qv = &q[ti * qd + h * hd..ti * qd + (h + 1) * hd];
                let dc = &dctx[ti * qd + h * hd..ti * qd + (h + 1) * hd];
                // planted bug 3: the recomputed probabilities forget the causal mask
                let lim = if plant == 3 { t } else { ti + 1 };
                let j0 = if win > 0 && plant != 104 { (ti + 1).saturating_sub(win) } else { 0 };
                let mut mx = f32::NEG_INFINITY;
                for j in j0..lim {
                    let sc = dot_f32(qv, &k[j * kvd + g * hd..j * kvd + (g + 1) * hd]) * scale;
                    p[j] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut sum = 0f32;
                for j in j0..lim {
                    let e = (p[j] - mx).exp();
                    p[j] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                let mut sdot = 0f32;
                for j in j0..lim {
                    p[j] *= inv;
                    dp[j] = dot_f32(dc, &v[j * kvd + g * hd..j * kvd + (g + 1) * hd]);
                    sdot += p[j] * dp[j];
                }
                if plant == 2 {
                    // planted bug 2: the softmax backward forgets the "minus the weighted sum" term
                    sdot = 0.0;
                }
                let dqr = &mut dq[(hi * t + ti) * hd..(hi * t + ti + 1) * hd];
                for j in j0..lim {
                    let ds = p[j] * (dp[j] - sdot) * scale;
                    axpy(ds, &k[j * kvd + g * hd..j * kvd + (g + 1) * hd], dqr);
                    // planted bug 7: only the first head of a group adds into dk and dv
                    if !(plant == 7 && hi > 0) {
                        axpy(ds, qv, &mut dk[j * hd..(j + 1) * hd]);
                        axpy(p[j], dc, &mut dv[j * hd..(j + 1) * hd]);
                    }
                }
            }
        }
        GroupGrad { dq, dk, dv }
    };
    let groups: Vec<GroupGrad> = if cx.par { (0..nkv).into_par_iter().map(group).collect() } else { (0..nkv).map(group).collect() };
    let mut dq = vec![0f32; t * qd];
    let mut dk = vec![0f32; t * kvd];
    let mut dv = vec![0f32; t * kvd];
    for (g, gg) in groups.iter().enumerate() {
        for ti in 0..t {
            dk[ti * kvd + g * hd..ti * kvd + (g + 1) * hd].copy_from_slice(&gg.dk[ti * hd..(ti + 1) * hd]);
            dv[ti * kvd + g * hd..ti * kvd + (g + 1) * hd].copy_from_slice(&gg.dv[ti * hd..(ti + 1) * hd]);
            for hi in 0..gs {
                let h = g * gs + hi;
                dq[ti * qd + h * hd..ti * qd + (h + 1) * hd].copy_from_slice(&gg.dq[(hi * t + ti) * hd..(hi * t + ti + 1) * hd]);
            }
        }
    }
    (dq, dk, dv)
}

// ---------------------------------------------------------------------------------------------------------------------
// One layer: forward with a tape, backward
// ---------------------------------------------------------------------------------------------------------------------

/// What the backward needs from the forward of one layer (everything is f32, `[T, ..]`).
struct Tape {
    x0: Vec<f32>,
    n1: Vec<f32>,
    r1: Vec<f32>,
    /// q and k after the projection, BEFORE the QK norm (empty without QK norm), and the norm's reciprocal deviations
    q0: Vec<f32>,
    rq: Vec<f32>,
    k0: Vec<f32>,
    rk: Vec<f32>,
    /// q and k after the QK norm and RoPE
    qr: Vec<f32>,
    kr: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    x1: Vec<f32>,
    n2: Vec<f32>,
    r2: Vec<f32>,
    g: Vec<f32>,
    u: Vec<f32>,
    a: Vec<f32>,
    /// Gemma 3: the branch before each post norm and the norm's reciprocal deviations (empty without post norms)
    att0: Vec<f32>,
    ra: Vec<f32>,
    dn0: Vec<f32>,
    rf: Vec<f32>,
}

impl Tape {
    fn floats(&self) -> usize {
        [&self.x0, &self.n1, &self.r1, &self.q0, &self.rq, &self.k0, &self.rk, &self.qr, &self.kr, &self.v, &self.ctx, &self.x1, &self.n2, &self.r2, &self.g, &self.u, &self.a, &self.att0, &self.ra, &self.dn0, &self.rf]
            .iter()
            .map(|v| v.len())
            .sum()
    }
}

/// Floats kept per layer by the tape (the formula used by the memory plan; a test checks it against the real tape).
fn tape_floats_formula(c: &Cfg, t: usize) -> usize {
    let qk = if c.qk_norm { c.qd() + c.nh + c.kvd() + c.nkv } else { 0 };
    let post = if c.x.post_norms { 2 * c.d + 2 } else { 0 };
    t * (4 * c.d + 2 + 2 * c.qd() + 2 * c.kvd() + 3 * c.ff + qk + post)
}

/// Floats of the working buffers of the backward of one layer (the gradients flowing back; an upper estimate).
fn bwd_transient_formula(c: &Cfg, t: usize) -> usize {
    t * (3 * c.ff + 4 * c.d + 3 * c.qd() + 4 * c.kvd())
}

/// `y = x W^T (+ bias) (+ LoRA)` for the adapted matrix `i`.
fn proj(cx: Cx, w: &Mat, bias: Option<&[f32]>, lo: Option<&LayerLora>, i: usize, scale: f32, x: &[f32], t: usize) -> Vec<f32> {
    let mut y = vec![0f32; t * w.rows];
    mat_fwd(cx, w, x, t, &mut y);
    if let Some(b) = bias {
        for row in y.chunks_exact_mut(w.rows) {
            for (a, bb) in row.iter_mut().zip(b) {
                *a += *bb;
            }
        }
    }
    if let Some(l) = lo.and_then(|l| l.m[i].as_ref()) {
        lora_fwd(cx, l, scale, x, t, &mut y);
    }
    y
}

fn layer_fwd(cx: Cx, c: &Cfg, w: &LayerW, lo: Option<&LayerLora>, scale: f32, x0: &[f32], t: usize, cs: &[(f32, f32)]) -> (Vec<f32>, Tape) {
    let (d, qd, kvd, ff, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.hd);
    let cs = layer_cs(c, w.local, cs, t);
    let rs = c.x.residual_scale;
    let mut n1 = vec![0f32; t * d];
    let mut r1 = vec![0f32; t];
    rmsnorm_fwd(x0, &w.attn_norm, d, c.eps, &mut n1, &mut r1);
    let (q, k, v) = if c.x.fused_qkv {
        // Phi-3: ONE LoRA pair adapts the fused `[q; k; v]` matrix; its output is added to the three slices
        let mut q = proj(cx, &w.wq, w.bq.as_deref(), None, M_Q, scale, &n1, t);
        let mut k = proj(cx, &w.wk, w.bk.as_deref(), None, M_K, scale, &n1, t);
        let mut v = proj(cx, &w.wv, w.bv.as_deref(), None, M_V, scale, &n1, t);
        if let Some(l) = lo.and_then(|l| l.m[M_Q].as_ref()) {
            let f = qd + 2 * kvd;
            let mut dl = vec![0f32; t * f];
            lora_fwd(cx, l, scale, &n1, t, &mut dl);
            for ti in 0..t {
                let r = &dl[ti * f..(ti + 1) * f];
                for (a, b) in q[ti * qd..(ti + 1) * qd].iter_mut().zip(&r[..qd]) {
                    *a += *b;
                }
                for (a, b) in k[ti * kvd..(ti + 1) * kvd].iter_mut().zip(&r[qd..qd + kvd]) {
                    *a += *b;
                }
                for (a, b) in v[ti * kvd..(ti + 1) * kvd].iter_mut().zip(&r[qd + kvd..]) {
                    *a += *b;
                }
            }
        }
        (q, k, v)
    } else {
        let q = proj(cx, &w.wq, w.bq.as_deref(), lo, M_Q, scale, &n1, t);
        let k = proj(cx, &w.wk, w.bk.as_deref(), lo, M_K, scale, &n1, t);
        let v = proj(cx, &w.wv, w.bv.as_deref(), lo, M_V, scale, &n1, t);
        (q, k, v)
    };
    let (q0, rq, mut qr) = match &w.q_norm {
        Some(qw) => {
            let mut qn = vec![0f32; t * qd];
            let mut rq = vec![0f32; t * c.nh];
            rmsnorm_fwd(&q, qw, hd, c.eps, &mut qn, &mut rq);
            (q, rq, qn)
        }
        None => (Vec::new(), Vec::new(), q),
    };
    let (k0, rk, mut kr) = match &w.k_norm {
        Some(kw) => {
            let mut kn = vec![0f32; t * kvd];
            let mut rk = vec![0f32; t * c.nkv];
            rmsnorm_fwd(&k, kw, hd, c.eps, &mut kn, &mut rk);
            (k, rk, kn)
        }
        None => (Vec::new(), Vec::new(), k),
    };
    if !w.nope {
        rope_apply(&mut qr, t, c.nh, hd, cs, c.rope_norm, false);
        rope_apply(&mut kr, t, c.nkv, hd, cs, c.rope_norm, false);
    }
    let mut ctx = vec![0f32; t * qd];
    attn_fwd(cx, c, t, &qr, &kr, &v, &mut ctx, if w.swa { c.x.window } else { 0 });
    let att = proj(cx, &w.wo, None, lo, M_O, scale, &ctx, t);
    // Gemma 3: the post-attention norm acts on the branch before the residual sum
    let (att0, ra, att) = match &w.post_attn_norm {
        Some(pw) => {
            let mut an = vec![0f32; t * d];
            let mut ra = vec![0f32; t];
            rmsnorm_fwd(&att, pw, d, c.eps, &mut an, &mut ra);
            (att, ra, an)
        }
        None => (Vec::new(), Vec::new(), att),
    };
    let x1: Vec<f32> = x0.iter().zip(&att).map(|(a, b)| a + rs * b).collect();
    let mut n2 = vec![0f32; t * d];
    let mut r2 = vec![0f32; t];
    rmsnorm_fwd(&x1, &w.ffn_norm, d, c.eps, &mut n2, &mut r2);
    let (g, u) = if c.x.fused_gate_up {
        let mut g = proj(cx, &w.wg, None, None, M_G, scale, &n2, t);
        let mut u = proj(cx, &w.wu, None, None, M_U, scale, &n2, t);
        if let Some(l) = lo.and_then(|l| l.m[M_G].as_ref()) {
            let mut dl = vec![0f32; t * 2 * ff];
            lora_fwd(cx, l, scale, &n2, t, &mut dl);
            for ti in 0..t {
                let r = &dl[ti * 2 * ff..(ti + 1) * 2 * ff];
                for (a, b) in g[ti * ff..(ti + 1) * ff].iter_mut().zip(&r[..ff]) {
                    *a += *b;
                }
                for (a, b) in u[ti * ff..(ti + 1) * ff].iter_mut().zip(&r[ff..]) {
                    *a += *b;
                }
            }
        }
        (g, u)
    } else {
        let g = proj(cx, &w.wg, None, lo, M_G, scale, &n2, t);
        let u = proj(cx, &w.wu, None, lo, M_U, scale, &n2, t);
        (g, u)
    };
    let a: Vec<f32> = if c.x.gelu {
        g.iter().zip(&u).map(|(&gv, &uv)| gelu_f(gv) * uv).collect()
    } else {
        g.iter().zip(&u).map(|(&gv, &uv)| gv / (1.0 + (-gv).exp()) * uv).collect()
    };
    debug_assert_eq!(a.len(), t * ff);
    let down = proj(cx, &w.wd, None, lo, M_D, scale, &a, t);
    let (dn0, rf, down) = match &w.post_ffn_norm {
        Some(pw) => {
            let mut dn = vec![0f32; t * d];
            let mut rf = vec![0f32; t];
            rmsnorm_fwd(&down, pw, d, c.eps, &mut dn, &mut rf);
            (down, rf, dn)
        }
        None => (Vec::new(), Vec::new(), down),
    };
    let x2: Vec<f32> = x1.iter().zip(&down).map(|(a, b)| a + rs * b).collect();
    (x2, Tape { x0: x0.to_vec(), n1, r1, q0, rq, k0, rk, qr, kr, v, ctx, x1, n2, r2, g, u, a, att0, ra, dn0, rf })
}

/// A copy of `v` scaled by `s` (the branch gradient of a residual sum `x + s * branch`).
fn scaled(v: &[f32], s: f32) -> Vec<f32> {
    v.iter().map(|x| x * s).collect()
}

/// Backward of `layer_fwd` given `dy` (gradient of the layer output): adds the LoRA gradients into `gr` and returns `dx0`.
/// Planted A25 bugs (read by the tests of `lora_arch_tests.rs`): 101 and 102 and 104 in `attn_bwd`; 103 the fused split swaps the
/// k and v parts (and the gate and up parts); 106 the GELU derivative loses the inner term; 107 the post norms are skipped in the
/// backward; 108 the residual scale is missing in the backward.
fn layer_bwd(cx: Cx, c: &Cfg, w: &LayerW, lo: Option<&LayerLora>, scale: f32, tp: &Tape, dy: &[f32], t: usize, cs: &[(f32, f32)], gr: &mut LayerGrad, plant: u32) -> Vec<f32> {
    let (d, qd, kvd, ff, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.hd);
    let cs = layer_cs(c, w.local, cs, t);
    let rs_b = if plant == 108 { 1.0 } else { c.x.residual_scale };
    // MLP: x2 = x1 + rs * N(down(a)); `dd` is the gradient at the output of `down`
    let dd: Vec<f32> = match &w.post_ffn_norm {
        Some(pw) if plant != 107 => {
            let mut dd = vec![0f32; t * d];
            rmsnorm_bwd(&tp.dn0, pw, &tp.rf, &scaled(dy, rs_b), d, &mut dd, 0);
            dd
        }
        _ => scaled(dy, rs_b),
    };
    let mut d_a = vec![0f32; t * ff];
    mat_bwd_x(cx, &w.wd, &dd, t, &mut d_a);
    lora_bwd_opt(cx, lo, M_D, scale, &tp.a, t, &dd, &mut d_a, gr, plant);
    let mut d_g = vec![0f32; t * ff];
    let mut d_u = vec![0f32; t * ff];
    for i in 0..t * ff {
        let gv = tp.g[i];
        if c.x.gelu {
            d_u[i] = d_a[i] * gelu_f(gv);
            d_g[i] = d_a[i] * tp.u[i] * gelu_d(gv, plant);
        } else {
            let sg = 1.0 / (1.0 + (-gv).exp());
            let silu = gv * sg;
            // planted bug 6: the derivative of SiLU is taken as the sigmoid alone
            let dsilu = if plant == 6 { sg } else { sg * (1.0 + gv * (1.0 - sg)) };
            d_u[i] = d_a[i] * silu;
            d_g[i] = d_a[i] * tp.u[i] * dsilu;
        }
    }
    let mut d_n2 = vec![0f32; t * d];
    mat_bwd_x(cx, &w.wg, &d_g, t, &mut d_n2);
    if !c.x.fused_gate_up {
        lora_bwd_opt(cx, lo, M_G, scale, &tp.n2, t, &d_g, &mut d_n2, gr, plant);
    }
    mat_bwd_x(cx, &w.wu, &d_u, t, &mut d_n2);
    if !c.x.fused_gate_up {
        lora_bwd_opt(cx, lo, M_U, scale, &tp.n2, t, &d_u, &mut d_n2, gr, plant);
    } else if let Some(l) = lo.and_then(|l| l.m[M_G].as_ref()) {
        // the gradient at the output of the fused `[gate; up]` matrix: gate part, then up part
        let (first, second) = if plant == 103 { (&d_u, &d_g) } else { (&d_g, &d_u) };
        let mut df = vec![0f32; t * 2 * ff];
        for ti in 0..t {
            df[ti * 2 * ff..ti * 2 * ff + ff].copy_from_slice(&first[ti * ff..(ti + 1) * ff]);
            df[ti * 2 * ff + ff..(ti + 1) * 2 * ff].copy_from_slice(&second[ti * ff..(ti + 1) * ff]);
        }
        let g = gr.g[M_G].as_mut().expect("gradient buffer of an adapted matrix");
        lora_bwd(cx, l, scale, &tp.n2, t, &df, &mut d_n2, g, plant);
    }
    let mut d_x1 = dy.to_vec();
    rmsnorm_bwd(&tp.x1, &w.ffn_norm, &tp.r2, &d_n2, d, &mut d_x1, plant);
    // attention block: x1 = x0 + rs * N(o(ctx)); `da` is the gradient at the output of `o`
    let da: Vec<f32> = match &w.post_attn_norm {
        Some(pw) if plant != 107 => {
            let mut da = vec![0f32; t * d];
            rmsnorm_bwd(&tp.att0, pw, &tp.ra, &scaled(&d_x1, rs_b), d, &mut da, 0);
            da
        }
        _ => scaled(&d_x1, rs_b),
    };
    let mut d_ctx = vec![0f32; t * qd];
    mat_bwd_x(cx, &w.wo, &da, t, &mut d_ctx);
    lora_bwd_opt(cx, lo, M_O, scale, &tp.ctx, t, &da, &mut d_ctx, gr, plant);
    let (mut dq, mut dk, dv) = attn_bwd(cx, c, t, &tp.qr, &tp.kr, &tp.v, &d_ctx, if w.swa { c.x.window } else { 0 }, plant);
    // planted bug 1: the RoPE backward rotates forward instead of backward
    let inv = plant != 1;
    if !w.nope {
        rope_apply(&mut dq, t, c.nh, hd, cs, c.rope_norm, inv);
        rope_apply(&mut dk, t, c.nkv, hd, cs, c.rope_norm, inv);
    }
    if plant != 8 {
        if let Some(qw) = &w.q_norm {
            let mut dq0 = vec![0f32; t * qd];
            rmsnorm_bwd(&tp.q0, qw, &tp.rq, &dq, hd, &mut dq0, plant);
            dq = dq0;
        }
        if let Some(kw) = &w.k_norm {
            let mut dk0 = vec![0f32; t * kvd];
            rmsnorm_bwd(&tp.k0, kw, &tp.rk, &dk, hd, &mut dk0, plant);
            dk = dk0;
        }
    }
    let mut d_n1 = vec![0f32; t * d];
    mat_bwd_x(cx, &w.wq, &dq, t, &mut d_n1);
    if !c.x.fused_qkv {
        lora_bwd_opt(cx, lo, M_Q, scale, &tp.n1, t, &dq, &mut d_n1, gr, plant);
    }
    mat_bwd_x(cx, &w.wk, &dk, t, &mut d_n1);
    if !c.x.fused_qkv {
        lora_bwd_opt(cx, lo, M_K, scale, &tp.n1, t, &dk, &mut d_n1, gr, plant);
    }
    mat_bwd_x(cx, &w.wv, &dv, t, &mut d_n1);
    if !c.x.fused_qkv {
        lora_bwd_opt(cx, lo, M_V, scale, &tp.n1, t, &dv, &mut d_n1, gr, plant);
    } else if let Some(l) = lo.and_then(|l| l.m[M_Q].as_ref()) {
        // the gradient at the output of the fused `[q; k; v]` matrix: q part, k part, v part
        let (kpart, vpart) = if plant == 103 { (&dv, &dk) } else { (&dk, &dv) };
        let f = qd + 2 * kvd;
        let mut df = vec![0f32; t * f];
        for ti in 0..t {
            df[ti * f..ti * f + qd].copy_from_slice(&dq[ti * qd..(ti + 1) * qd]);
            df[ti * f + qd..ti * f + qd + kvd].copy_from_slice(&kpart[ti * kvd..(ti + 1) * kvd]);
            df[ti * f + qd + kvd..(ti + 1) * f].copy_from_slice(&vpart[ti * kvd..(ti + 1) * kvd]);
        }
        let g = gr.g[M_Q].as_mut().expect("gradient buffer of an adapted matrix");
        lora_bwd(cx, l, scale, &tp.n1, t, &df, &mut d_n1, g, plant);
    }
    let mut d_x0 = d_x1;
    rmsnorm_bwd(&tp.x0, &w.attn_norm, &tp.r1, &d_n1, d, &mut d_x0, plant);
    d_x0
}

const GELU_C: f32 = 0.797_884_56;

/// The tanh GELU of Gemma, written like the engine's `gelu_scalar`: `x / (1 + exp(-2 C (x + 0.044715 x^3)))`.
fn gelu_f(x: f32) -> f32 {
    x / (1.0 + (-2.0 * GELU_C * (x + 0.044_715 * x * x * x)).exp())
}

/// Its derivative: `s + x s (1 - s) dz/dx` with `s = sigmoid(z)`, `z = 2 C (x + 0.044715 x^3)`. Planted bug 106: the `dz/dx` factor is dropped.
fn gelu_d(x: f32, plant: u32) -> f32 {
    let z = 2.0 * GELU_C * (x + 0.044_715 * x * x * x);
    let s = 1.0 / (1.0 + (-z).exp());
    let dz = 2.0 * GELU_C * (1.0 + 3.0 * 0.044_715 * x * x);
    if plant == 106 { s + x * s * (1.0 - s) } else { s + x * s * (1.0 - s) * dz }
}

// ---------------------------------------------------------------------------------------------------------------------
// Output head (chunked cross-entropy), AdamW
// ---------------------------------------------------------------------------------------------------------------------

/// Rows of the vocabulary per chunk of the head.
fn vocab_tile(k: usize) -> usize {
    (262144 / k.max(1)).clamp(16, 1024)
}

/// Mean cross-entropy over `t` positions with the head `out_w` (`[vocab, d]`) in chunks of the vocabulary, never the whole
/// `[t, vocab]` logits: pass 1 gets the log-sum-exp (online), pass 2 recomputes each chunk and adds `dlogits W` into `dh`.
/// Returns the loss. (Frozen head: no gradient of the head itself.)
fn head_loss_bwd(cx: Cx, out_w: &Mat, h: &[f32], targets: &[usize], t: usize, dh: &mut [f32]) -> f64 {
    let (v, k) = (out_w.rows, out_w.cols);
    let vt = vocab_tile(k);
    let starts: Vec<usize> = (0..v).step_by(vt).collect();
    // pass 1
    let p1 = |&r0: &usize| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let r1 = (r0 + vt).min(v);
        let n = r1 - r0;
        let mut tile = vec![0f32; n * k];
        out_w.dequant_rows(r0, r1, &mut tile);
        let mut yb = vec![0f32; t * n];
        tile_nt(h, t, k, &tile, n, &mut yb);
        let mut mx = vec![f32::NEG_INFINITY; t];
        let mut se = vec![0f32; t];
        let mut tl = vec![f32::NEG_INFINITY; t];
        for ti in 0..t {
            let row = &yb[ti * n..(ti + 1) * n];
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            mx[ti] = m;
            se[ti] = row.iter().map(|l| (l - m).exp()).sum();
            if targets[ti] >= r0 && targets[ti] < r1 {
                tl[ti] = row[targets[ti] - r0];
            }
        }
        (mx, se, tl)
    };
    let res: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = if cx.par { starts.par_iter().map(p1).collect() } else { starts.iter().map(p1).collect() };
    let mut gm = vec![f32::NEG_INFINITY; t];
    for (mx, _, _) in &res {
        for ti in 0..t {
            gm[ti] = gm[ti].max(mx[ti]);
        }
    }
    let mut gs = vec![0f64; t];
    let mut tgt = vec![f32::NEG_INFINITY; t];
    for (mx, se, tl) in &res {
        for ti in 0..t {
            gs[ti] += se[ti] as f64 * ((mx[ti] - gm[ti]) as f64).exp();
            tgt[ti] = tgt[ti].max(tl[ti]);
        }
    }
    let lse: Vec<f32> = (0..t).map(|ti| gm[ti] + gs[ti].ln() as f32).collect();
    let loss: f64 = (0..t).map(|ti| (lse[ti] - tgt[ti]) as f64).sum::<f64>() / t as f64;
    // pass 2
    let inv_t = 1.0 / t as f32;
    let run = |grp: &[usize], acc: &mut [f32]| {
        for &r0 in grp {
            let r1 = (r0 + vt).min(v);
            let n = r1 - r0;
            let mut tile = vec![0f32; n * k];
            out_w.dequant_rows(r0, r1, &mut tile);
            let mut yb = vec![0f32; t * n];
            tile_nt(h, t, k, &tile, n, &mut yb);
            for ti in 0..t {
                for o in 0..n {
                    let mut p = (yb[ti * n + o] - lse[ti]).exp();
                    if targets[ti] == r0 + o {
                        p -= 1.0;
                    }
                    yb[ti * n + o] = p * inv_t;
                }
            }
            tile_bwd(&yb, n, 0, &tile, n, t, k, acc);
        }
    };
    if cx.par {
        let nth = rayon::current_num_threads().max(1);
        let per = starts.len().div_ceil(nth).max(1);
        let parts: Vec<Vec<f32>> = starts
            .par_chunks(per)
            .map(|grp| {
                let mut acc = vec![0f32; t * k];
                run(grp, &mut acc);
                acc
            })
            .collect();
        for p in &parts {
            for (a, b) in dh.iter_mut().zip(p) {
                *a += *b;
            }
        }
    } else {
        run(&starts, dh);
    }
    loss
}

#[inline(always)]
fn adamw_chunk(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32) {
    for i in 0..p.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * g[i];
        v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * p[i]);
    }
}

/// One AdamW step over a flat parameter vector (the LoRA parameters of the whole model).
fn adamw_step(cx: Cx, p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], step: i32) {
    let (lr, b1, b2, eps, wd) = (1e-4f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);
    let bc1 = 1.0 - b1.powi(step);
    let bc2 = 1.0 - b2.powi(step);
    if cx.par {
        p.par_chunks_mut(4096)
            .zip(g.par_chunks(4096))
            .zip(m.par_chunks_mut(4096))
            .zip(v.par_chunks_mut(4096))
            .for_each(|(((p, g), m), v)| adamw_chunk(p, g, m, v, lr, b1, b2, eps, wd, bc1, bc2));
    } else {
        adamw_chunk(p, g, m, v, lr, b1, b2, eps, wd, bc1, bc2);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Random numbers, synthetic layer, finite differences
// ---------------------------------------------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// uniform in [-1, 1)
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / 16777216.0) * 2.0 - 1.0
    }
}

#[cfg(test)]
fn plant_env() -> u32 {
    std::env::var("BURITI_PLANT_LORA").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

struct Synth {
    c: Cfg,
    w: LayerW<'static>,
    lo: LayerLora,
    x0: Vec<f32>,
    dy: Vec<f32>,
    scale: f32,
    cs: Vec<(f32, f32)>,
    t: usize,
}

fn synth_mat(rng: &mut Rng, rows: usize, cols: usize) -> Mat<'static> {
    let s = 1.7 / (cols as f32).sqrt();
    let v: Vec<f32> = (0..rows * cols).map(|_| rng.f() * s).collect();
    Mat::from_f32(&v, rows, cols)
}

fn synth(c: &Cfg, t: usize, r: usize, seed: u64) -> Synth {
    let mut rng = Rng(seed | 1);
    let nw = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + 0.2 * rng.f()).collect() };
    let bv = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 0.1 * rng.f()).collect() };
    let (d, qd, kvd, ff, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.hd);
    let w = LayerW {
        attn_norm: nw(&mut rng, d),
        q_norm: if c.qk_norm { Some(nw(&mut rng, hd)) } else { None },
        k_norm: if c.qk_norm { Some(nw(&mut rng, hd)) } else { None },
        wq: synth_mat(&mut rng, qd, d),
        wk: synth_mat(&mut rng, kvd, d),
        wv: synth_mat(&mut rng, kvd, d),
        wo: synth_mat(&mut rng, d, qd),
        bq: if c.bias { Some(bv(&mut rng, qd)) } else { None },
        bk: if c.bias { Some(bv(&mut rng, kvd)) } else { None },
        bv: if c.bias { Some(bv(&mut rng, kvd)) } else { None },
        ffn_norm: nw(&mut rng, d),
        wg: synth_mat(&mut rng, ff, d),
        wu: synth_mat(&mut rng, ff, d),
        wd: synth_mat(&mut rng, d, ff),
        post_attn_norm: if c.x.post_norms { Some(nw(&mut rng, d)) } else { None },
        post_ffn_norm: if c.x.post_norms { Some(nw(&mut rng, d)) } else { None },
        swa: false,
        local: false,
        nope: false,
    };
    let lo = LayerLora::random(c, r, &mut rng, 0.4, 0.4);
    let x0: Vec<f32> = (0..t * d).map(|_| rng.f() * 1.5).collect();
    let dy: Vec<f32> = (0..t * d).map(|_| rng.f()).collect();
    Synth { c: c.clone(), w, lo, x0, dy, scale: 2.0, cs: rope_table(c, t), t }
}

/// Scalar loss: `sum(y * dy)` accumulated in f64, so that its gradient with respect to the output is exactly `dy`.
fn loss(s: &Synth) -> f64 {
    let (y, _) = layer_fwd(Cx { par: false }, &s.c, &s.w, Some(&s.lo), s.scale, &s.x0, s.t, &s.cs);
    y.iter().zip(&s.dy).map(|(a, b)| *a as f64 * *b as f64).sum()
}

/// Central finite differences of `loss` with respect to the first `n` entries of the vector chosen by `sel`.
fn fd<F>(s: &mut Synth, n: usize, sel: F) -> Vec<f64>
where
    F: for<'a> Fn(&'a mut Synth) -> &'a mut Vec<f32>,
{
    let eps = 1e-2f32;
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        let old = sel(s)[j];
        let (up, dn) = (old + eps, old - eps);
        sel(s)[j] = up;
        let lp = loss(s);
        sel(s)[j] = dn;
        let lm = loss(s);
        sel(s)[j] = old;
        out.push((lp - lm) / (up as f64 - dn as f64));
    }
    out
}

/// (relative error of the vector `a` against `n`, the larger of the two norms).
fn rel(a: &[f32], n: &[f64]) -> (f64, f64) {
    let (mut d2, mut a2, mut n2) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(n) {
        let x = *x as f64;
        d2 += (x - y) * (x - y);
        a2 += x * x;
        n2 += y * y;
    }
    (d2.sqrt() / (a2.sqrt() + n2.sqrt() + 1e-30), a2.sqrt().max(n2.sqrt()))
}

/// Tolerance of the check in f32 (the task asks for 2e-2 in f32).
const GRAD_TOL: f64 = 2e-2;

/// Analytic gradients (with the planted bug `plant`, 0 = none) against finite differences, for dX and for the gradients of
/// A and B of the seven adapted matrices. Returns the worst relative error and a text with one line per group.
fn gradcheck(c: &Cfg, plant: u32) -> Result<(f64, String), String> {
    let mut s = synth(c, 5, 2, 0x5eed_1234_abcd);
    let (_, tape) = layer_fwd(Cx { par: false }, &s.c, &s.w, Some(&s.lo), s.scale, &s.x0, s.t, &s.cs);
    let mut gr = s.lo.zeros_like();
    let dx = layer_bwd(Cx { par: false }, &s.c, &s.w, Some(&s.lo), s.scale, &tape, &s.dy, s.t, &s.cs, &mut gr, plant);
    let mut worst = 0f64;
    let mut text = String::new();
    let mut check = |name: String, analytic: &[f32], numeric: Vec<f64>| -> Result<(), String> {
        let (e, nrm) = rel(analytic, &numeric);
        if !(nrm > 1e-4) {
            return Err(format!("{name}: gradient norm {nrm:e} is too small, the check would be vacuous"));
        }
        text.push_str(&format!("  {name}: rel err {e:.2e} (norm {nrm:.3})\n"));
        // a NaN anywhere stays NaN (and fails the tolerance test)
        worst = if worst.is_nan() || e.is_nan() { f64::NAN } else { worst.max(e) };
        Ok(())
    };
    let n = s.x0.len();
    let num = fd(&mut s, n, |s| &mut s.x0);
    check("dX".into(), &dx, num)?;
    for i in 0..7 {
        let la = s.lo.m[i].as_ref().unwrap().a.len();
        let lb = s.lo.m[i].as_ref().unwrap().bt.len();
        let num = fd(&mut s, la, |s| &mut s.lo.m[i].as_mut().unwrap().a);
        check(format!("dA[{}]", MAT_NAMES[i]), &gr.g[i].as_ref().unwrap().da, num)?;
        let num = fd(&mut s, lb, |s| &mut s.lo.m[i].as_mut().unwrap().bt);
        check(format!("dB[{}]", MAT_NAMES[i]), &gr.g[i].as_ref().unwrap().dbt, num)?;
    }
    Ok((worst, text))
}

fn tiny(qk_norm: bool, bias: bool, rope_norm: bool) -> Cfg {
    Cfg { d: 16, nh: 2, nkv: 1, hd: 8, ff: 24, eps: 1e-5, theta: 10000.0, rope_norm, qk_norm, bias, x: ArchX::default() }
}

/// The three shapes of the check: Qwen3 (QK norm, NeoX RoPE), Qwen2 (bias, NeoX), Llama (adjacent-pair RoPE).
fn tiny_cfgs() -> Vec<(&'static str, Cfg)> {
    vec![("qwen3-like", tiny(true, false, false)), ("qwen2-like", tiny(false, true, false)), ("llama-like", tiny(false, false, true))]
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests that run everywhere
// ---------------------------------------------------------------------------------------------------------------------

/// Finite differences against the analytic gradients (dX and the LoRA gradients of the seven matrices) in the three shapes.
/// `BURITI_PLANT_LORA=<1..8>` plants a bug and this test must then FAIL (run it from the compiled test executable).
#[test]
fn lora_gradcheck_matches_finite_differences() {
    let plant = plant_env();
    for (name, c) in tiny_cfgs() {
        let (worst, text) = gradcheck(&c, plant).unwrap_or_else(|e| panic!("{name}: {e}"));
        println!("gradcheck {name} (plant {plant}): worst rel err {worst:.2e}\n{text}");
        assert!(worst <= GRAD_TOL, "{name}: worst relative error {worst:e} above {GRAD_TOL:e} (plant {plant})\n{text}");
    }
}

/// Teeth: each planted bug (1 RoPE backward forward-rotates, 2 softmax backward without the sum term, 3 unmasked probabilities
/// in the backward, 4 dB without the scale, 5 RMSNorm backward without the projection term, 6 SiLU derivative wrong,
/// 7 GQA group adds only the first head, 8 QK norm backward skipped) must be caught in at least one of the three shapes,
/// and the unplanted run must pass (so the detection means something).
#[test]
fn lora_gradcheck_catches_planted_bugs() {
    for (name, c) in tiny_cfgs() {
        let (worst, text) = gradcheck(&c, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(worst <= GRAD_TOL, "baseline {name}: {worst:e}\n{text}");
    }
    for plant in 1..=8u32 {
        let mut caught = false;
        let mut seen = Vec::new();
        for (name, c) in tiny_cfgs() {
            match gradcheck(&c, plant) {
                Ok((worst, _)) => {
                    seen.push(format!("{name}={worst:.2e}"));
                    if !(worst <= GRAD_TOL) {
                        caught = true;
                    }
                }
                Err(_) => caught = true,
            }
        }
        println!("planted bug {plant}: caught={caught} ({})", seen.join(", "));
        assert!(caught, "planted bug {plant} was NOT caught: {}", seen.join(", "));
    }
}

fn max_rel_vec(a: &[f32], b: &[f32]) -> f64 {
    let (mut d2, mut n2) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d2 += (*x as f64 - *y as f64).powi(2);
        n2 += (*x as f64).powi(2) + (*y as f64).powi(2);
    }
    (d2 / n2.max(1e-30)).sqrt()
}

/// The rayon version gives the same forward output, dX and LoRA gradients as the sequential one (partial sums are added in a
/// different order, so a tolerance of 1e-5 in relative norm, not bit equality), on a shape big enough to have several tiles.
#[test]
fn lora_parallel_equals_sequential() {
    let c = Cfg { d: 64, nh: 4, nkv: 2, hd: 16, ff: 96, eps: 1e-5, theta: 10000.0, rope_norm: false, qk_norm: true, bias: true, x: ArchX::default() };
    let t = 33;
    let s = synth(&c, t, 4, 77);
    let run = |par: bool| {
        let cx = Cx { par };
        let (y, tape) = layer_fwd(cx, &s.c, &s.w, Some(&s.lo), s.scale, &s.x0, t, &s.cs);
        let mut gr = s.lo.zeros_like();
        let dx = layer_bwd(cx, &s.c, &s.w, Some(&s.lo), s.scale, &tape, &s.dy, t, &s.cs, &mut gr, 0);
        (y, dx, gr)
    };
    let (y1, dx1, g1) = run(false);
    let (y2, dx2, g2) = run(true);
    assert!(max_rel_vec(&y1, &y2) < 1e-5, "forward differs: {:e}", max_rel_vec(&y1, &y2));
    assert!(max_rel_vec(&dx1, &dx2) < 1e-5, "dX differs: {:e}", max_rel_vec(&dx1, &dx2));
    for i in 0..7 {
        let (a, b) = (g1.g[i].as_ref().unwrap(), g2.g[i].as_ref().unwrap());
        assert!(max_rel_vec(&a.da, &b.da) < 1e-5, "dA[{}] differs", MAT_NAMES[i]);
        assert!(max_rel_vec(&a.dbt, &b.dbt) < 1e-5, "dB[{}] differs", MAT_NAMES[i]);
    }
    // the comparison has teeth: a corrupted copy is far above the tolerance
    let mut bad = dx2.clone();
    let top = dx2.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    bad[3] += 0.5 * top; // half of the largest entry: the relative error is far above the tolerance whatever the scale of the numbers
    assert!(max_rel_vec(&dx1, &bad) > 1e-3);
}

/// The tile kernels (forward product, backward product, odd sizes for the remainders, several tiles, both versions) against
/// a naive f64 product on f32 weights.
#[test]
fn lora_tile_kernels_match_naive() {
    let mut rng = Rng(99);
    for &(rows, cols, t) in &[(70usize, 21usize, 7usize), (130, 1000, 70), (5, 8, 1), (64, 33, 4)] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rng.f()).collect();
        let w = Mat::from_f32(&wv, rows, cols);
        let x: Vec<f32> = (0..t * cols).map(|_| rng.f()).collect();
        let dy: Vec<f32> = (0..t * rows).map(|_| rng.f()).collect();
        let dx0: Vec<f32> = (0..t * cols).map(|_| rng.f()).collect();
        let mut y_ref = vec![0f32; t * rows];
        let mut dx_ref = dx0.clone();
        for ti in 0..t {
            for o in 0..rows {
                y_ref[ti * rows + o] = (0..cols).map(|i| x[ti * cols + i] as f64 * wv[o * cols + i] as f64).sum::<f64>() as f32;
            }
            for i in 0..cols {
                dx_ref[ti * cols + i] += (0..rows).map(|o| dy[ti * rows + o] as f64 * wv[o * cols + i] as f64).sum::<f64>() as f32;
            }
        }
        for par in [false, true] {
            let cx = Cx { par };
            let mut y = vec![0f32; t * rows];
            mat_fwd(cx, &w, &x, t, &mut y);
            let e = max_rel_vec(&y, &y_ref);
            assert!(e < 1e-5, "forward {rows}x{cols} t={t} par={par}: {e:e}");
            let mut dx = dx0.clone();
            mat_bwd_x(cx, &w, &dy, t, &mut dx);
            let e = max_rel_vec(&dx, &dx_ref);
            assert!(e < 1e-5, "backward {rows}x{cols} t={t} par={par}: {e:e}");
        }
        // teeth: dropping the last column of the reference product is seen
        let mut y_bad = y_ref.clone();
        y_bad[t * rows - 1] += 0.1;
        assert!(max_rel_vec(&y_ref, &y_bad) > 1e-6);
    }
}

/// The tape size formula of the memory plan equals the real tape (so the plan counts what the code keeps).
#[test]
fn lora_tape_formula_matches_real_tape() {
    for (name, c) in tiny_cfgs() {
        let s = synth(&c, 5, 2, 3);
        let (_, tape) = layer_fwd(Cx { par: false }, &s.c, &s.w, Some(&s.lo), s.scale, &s.x0, s.t, &s.cs);
        assert_eq!(tape.floats(), tape_floats_formula(&c, 5), "{name}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The measurement (ignored): needs a real GGUF
// ---------------------------------------------------------------------------------------------------------------------

fn read_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let m = Mat::from_gguf(g, name)?;
    let mut out = vec![0f32; m.rows * m.cols];
    m.dequant_rows(0, m.rows, &mut out);
    Ok(out)
}

fn load_layer<'a>(g: &'a Gguf, c: &Cfg, i: usize) -> Result<LayerW<'a>, String> {
    let p = |s: &str| format!("blk.{i}.{s}");
    let getv = |s: &str| read_vec(g, &p(s));
    let opt = |s: &str| -> Result<Option<Vec<f32>>, String> {
        let n = p(s);
        if g.tensors.contains_key(&n) {
            Ok(Some(read_vec(g, &n)?))
        } else {
            Ok(None)
        }
    };
    let mat = |s: &str| Mat::from_gguf(g, &p(s));
    let (qd, kvd, ff) = (c.qd(), c.kvd(), c.ff);
    // Phi-3 keeps q, k and v in one matrix `[q; k; v]` and gate and up in one `[gate; up]` (the engine slices them the same way)
    let (wq, wk, wv) = if c.x.fused_qkv {
        let f = mat("attn_qkv.weight")?;
        if f.cols != c.d || f.rows != qd + 2 * kvd {
            return Err(format!("layer {i}: attn_qkv is {}x{}, expected {}x{}", f.rows, f.cols, qd + 2 * kvd, c.d));
        }
        (f.rows_view(0, qd)?, f.rows_view(qd, kvd)?, f.rows_view(qd + kvd, kvd)?)
    } else {
        (mat("attn_q.weight")?, mat("attn_k.weight")?, mat("attn_v.weight")?)
    };
    let (wg, wu) = if c.x.fused_gate_up {
        let f = mat("ffn_up.weight")?;
        if f.cols != c.d || f.rows != 2 * ff {
            return Err(format!("layer {i}: the fused ffn_up is {}x{}, expected {}x{}", f.rows, f.cols, 2 * ff, c.d));
        }
        (f.rows_view(0, ff)?, f.rows_view(ff, ff)?)
    } else {
        (mat("ffn_gate.weight")?, mat("ffn_up.weight")?)
    };
    let (swa, local, nope) = c.layer_flags(i);
    let w = LayerW {
        attn_norm: getv("attn_norm.weight")?,
        q_norm: if c.qk_norm { opt("attn_q_norm.weight")? } else { None },
        k_norm: if c.qk_norm { opt("attn_k_norm.weight")? } else { None },
        wq,
        wk,
        wv,
        wo: mat("attn_output.weight")?,
        bq: if c.bias { opt("attn_q.bias")? } else { None },
        bk: if c.bias { opt("attn_k.bias")? } else { None },
        bv: if c.bias { opt("attn_v.bias")? } else { None },
        ffn_norm: getv("ffn_norm.weight")?,
        wg,
        wu,
        wd: mat("ffn_down.weight")?,
        post_attn_norm: if c.x.post_norms { Some(getv("post_attention_norm.weight")?) } else { None },
        post_ffn_norm: if c.x.post_norms { Some(getv("post_ffw_norm.weight")?) } else { None },
        swa,
        local,
        nope,
    };
    for k in 0..7 {
        let (inn, out) = c.mat_dims(k);
        let m = w.mat(k);
        if m.cols != inn || m.rows != out {
            return Err(format!("layer {i}: matrix {} is {}x{}, expected {out}x{inn}", MAT_NAMES[k], m.rows, m.cols));
        }
    }
    for (name, v) in [("attn_norm", &w.attn_norm), ("ffn_norm", &w.ffn_norm)] {
        if v.len() != c.d {
            return Err(format!("layer {i}: {name} has {} values, expected {}", v.len(), c.d));
        }
    }
    Ok(w)
}

/// The architectures the trainer covers (dense, text): GGUF `general.architecture` names. Mistral v0.3 is stored as `llama`.
const COVERED_ARCHS: [&str; 7] = ["qwen2", "qwen3", "llama", "gemma3", "phi3", "granite", "smollm3"];

/// (config, number of layers, vocabulary) from the GGUF metadata; the dense architectures of `COVERED_ARCHS`. Every rule here is the
/// rule of `Model::load_with` in `model.rs` for the same architecture (RoPE inverse frequencies, scales, windows, which layers have none).
fn real_cfg(g: &Gguf) -> Result<(Cfg, usize, usize), String> {
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).ok_or("no general.architecture")?.to_string();
    if !COVERED_ARCHS.contains(&arch.as_str()) {
        return Err(format!("architecture {arch} is not covered by the trainer (dense {})", COVERED_ARCHS.join(", ")));
    }
    let key = |k: &str| format!("{arch}.{k}");
    let d = g.u64(&key("embedding_length"))? as usize;
    let nh = g.u64(&key("attention.head_count"))? as usize;
    let nkv = g.u64(&key("attention.head_count_kv"))? as usize;
    let ff = g.u64(&key("feed_forward_length"))? as usize;
    let n_layer = g.u64(&key("block_count"))? as usize;
    let hd = g.u64(&key("attention.key_length")).map(|x| x as usize).unwrap_or(if nh > 0 { d / nh } else { 0 });
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let vocab = g.tensors.get("token_embd.weight").ok_or("no token_embd.weight")?.dims[1];
    if nh == 0 || nkv == 0 || nh % nkv != 0 || hd == 0 || hd % 2 != 0 {
        return Err("inconsistent hyperparameters".into());
    }
    let nrot = g.u64(&key("rope.dimension_count")).map(|x| x as usize).unwrap_or(hd);
    if nrot == 0 || nrot % 2 != 0 || nrot > hd {
        return Err(format!("{arch}.rope.dimension_count = {nrot} is invalid for head_dim = {hd}"));
    }
    let half = nrot / 2;
    let (gemma, granite, phi3) = (arch == "gemma3", arch == "granite", arch == "phi3");
    let mut x = ArchX::default();
    x.n_rot = if nrot == hd { 0 } else { nrot };
    // RoPE inverse frequencies, built as the engine builds them (f32): the Llama 3 `rope_freqs.weight`, the Phi-3.5 / Phi-4-mini
    // `short` factors (the trainer stays inside the original context: `ctx_limit`), linear scaling and YaRN
    let ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let n_ctx_orig = g.u64(&key("rope.scaling.original_context_length")).unwrap_or(ctx_train as u64) as usize;
    let base: Vec<f32> = (0..half).map(|i| theta.powf(-(2.0 * i as f32) / nrot as f32)).collect();
    let factors = |name: &str| -> Result<Option<Vec<f32>>, String> {
        if !g.tensors.contains_key(name) {
            return Ok(None);
        }
        let f = read_vec(g, name)?;
        if f.len() != half {
            return Err(format!("{name} has {} values; expected {half}", f.len()));
        }
        Ok(Some(f))
    };
    let mut inv: Option<Vec<f32>> = None;
    if let Some(f) = factors("rope_freqs.weight")? {
        inv = Some(base.iter().zip(&f).map(|(b, f)| b / f).collect());
    }
    if let Some(s) = factors("rope_factors_short.weight")? {
        inv = Some(base.iter().zip(&s).map(|(b, f)| b / f).collect());
        if g.tensors.contains_key("rope_factors_long.weight") {
            x.ctx_limit = n_ctx_orig;
        }
    }
    let mut mscale = g.f64(&key("rope.scaling.attn_factor")).unwrap_or(1.0) as f32;
    let stype = g.meta.get(&key("rope.scaling.type")).and_then(|v| v.as_str()).map(str::to_string);
    if stype.as_deref() == Some("linear") {
        if let Some(f) = g.f64(&key("rope.scaling.factor")) {
            let cur = inv.take().unwrap_or_else(|| base.clone());
            inv = Some(cur.iter().map(|v| v / f as f32).collect());
        }
    }
    if stype.as_deref() == Some("yarn") {
        let factor = g.f64(&key("rope.scaling.factor")).ok_or("rope.scaling.type is yarn but rope.scaling.factor is missing")? as f32;
        if factor > 1.0 && factor.is_finite() {
            let (f, ms) = crate::native::gptoss::yarn::Yarn::dense_pair_freqs(nrot, theta, n_ctx_orig, factor, mscale);
            inv = Some(f);
            mscale = ms;
        }
    }
    x.rope_inv = inv.unwrap_or_default();
    x.rope_mscale = mscale;
    if gemma {
        let theta_local = g.f64(&key("rope.freq_base_swa")).unwrap_or(10000.0) as f32;
        x.rope_inv_local = (0..half).map(|i| theta_local.powf(-(2.0 * i as f32) / nrot as f32)).collect();
        x.window = g.u64(&key("attention.sliding_window")).unwrap_or(0) as usize;
        x.swa_pattern = g.u64(&key("attention.sliding_window_pattern")).unwrap_or(6) as usize;
        x.embed_scale = (d as f32).sqrt();
        x.att_scale = crate::native::model::gemma3_att_scale(g.f64(&key("attention.scale")), n_layer, d, nh);
        x.gelu = true;
        x.post_norms = true;
        if !g.tensors.contains_key("blk.0.post_attention_norm.weight") || !g.tensors.contains_key("blk.0.post_ffw_norm.weight") {
            return Err("a Gemma 3 file needs post_attention_norm and post_ffw_norm in every layer".into());
        }
        if x.window == 0 || x.swa_pattern == 0 {
            x.rope_inv_local = Vec::new();
        }
    }
    if phi3 {
        x.window = g.u64(&key("attention.sliding_window")).unwrap_or(0) as usize;
        x.swa_all = true;
    }
    if granite {
        x.embed_scale = g.f64(&key("embedding_scale")).unwrap_or(1.0) as f32;
        x.att_scale = g.f64(&key("attention.scale")).unwrap_or(0.0) as f32;
        x.residual_scale = g.f64(&key("residual_scale")).unwrap_or(1.0) as f32;
        x.logit_scale = g.f64(&key("logit_scale")).unwrap_or(0.0) as f32;
    }
    if arch == "smollm3" {
        x.nope_every = 4;
    }
    x.fused_qkv = g.tensors.contains_key("blk.0.attn_qkv.weight");
    x.fused_gate_up = !g.tensors.contains_key("blk.0.ffn_gate.weight");
    if x.fused_qkv && g.tensors.contains_key("blk.0.attn_qkv.bias") {
        return Err("a fused attention projection with a bias is not covered by the trainer".into());
    }
    if x.fused_gate_up && !g.tensors.contains_key("blk.0.ffn_up.weight") {
        return Err("the feed-forward matrices are missing".into());
    }
    // a74: two things the own engine now reads in `llama` files and the trainer's forward pass does not have: the biases of the attention output
    // and of the feed-forward matrices (Granite Code) and the older linear RoPE factor `rope.scale_linear` (DeepSeek-Coder)
    if arch == "llama" && ["attn_output.bias", "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"].iter().any(|t| g.tensors.contains_key(&format!("blk.0.{t}"))) {
        return Err("a model with a bias on the attention output or on the feed-forward matrices is not covered by the trainer".into());
    }
    if arch == "llama" && g.f64(&key("rope.scale_linear")).is_some() && g.f64(&key("rope.scaling.factor")).is_none() {
        return Err("the older linear RoPE factor (rope.scale_linear) is not covered by the trainer".into());
    }
    let c = Cfg {
        d,
        nh,
        nkv,
        hd,
        ff,
        eps,
        theta,
        rope_norm: matches!(arch.as_str(), "llama" | "granite" | "smollm3"),
        qk_norm: g.tensors.contains_key("blk.0.attn_q_norm.weight"),
        bias: g.tensors.contains_key("blk.0.attn_q.bias"),
        x,
    };
    Ok((c, n_layer, vocab))
}

fn best_ms<F: FnMut()>(n: usize, mut f: F) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..n {
        let s = Instant::now();
        f();
        b = b.min(s.elapsed().as_secs_f64() * 1e3);
    }
    b
}

fn env_list(name: &str, default: &str) -> Vec<usize> {
    std::env::var(name).unwrap_or_else(|_| default.to_string()).split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// The memory plan (bytes, f32 everywhere except the frozen weights as stored) of a training step with batch 1 of `t` tokens.
/// Returns (lines, peak without checkpointing, peak with checkpointing).
fn memory_plan(c: &Cfg, n_layer: usize, vocab: usize, t: usize, r: usize, file_bytes: usize, threads: usize) -> (Vec<String>, f64, f64) {
    let lora_params = n_layer * c.lora_params(r);
    // parameters + gradients + AdamW m and v, f32
    let lora_state = lora_params as f64 * 16.0;
    let tape = tape_floats_formula(c, t) as f64 * 4.0;
    let trans = bwd_transient_formula(c, t) as f64 * 4.0;
    // partial dx of the parallel backward: one `[t, cols]` per thread, the biggest matrix is the down projection (cols = ff)
    let partial = threads as f64 * (t * c.ff.max(c.qd()).max(c.d)) as f64 * 4.0;
    let vt = vocab_tile(c.d);
    let head = ((t * vt + vt * c.d + 2 * t * c.d) as f64 + threads as f64 * (t * c.d) as f64) * 4.0;
    let inputs_ckpt = (n_layer * t * c.d) as f64 * 4.0;
    let act_no = n_layer as f64 * tape;
    let act_ck = inputs_ckpt + tape;
    let weights = file_bytes as f64;
    let peak_no = weights + lora_state + act_no + trans + partial + head;
    let peak_ck = weights + lora_state + act_ck + trans + partial + head;
    let lines = vec![
        format!("P0 memory T={t} r={r}: frozen weights as stored {:.2} GiB (the file, mapped); LoRA params {lora_params} ({:.1} MiB) + grads + AdamW state = {:.1} MiB", weights / GIB, lora_params as f64 * 4.0 / 1048576.0, lora_state / 1048576.0),
        format!("P0 memory T={t} r={r}: activations per layer kept (tape) {:.1} MiB; all layers without checkpointing {:.2} GiB; with checkpointing (layer inputs + one tape) {:.1} MiB", tape / 1048576.0, act_no / GIB, act_ck / 1048576.0),
        format!("P0 memory T={t} r={r}: backward buffers {:.1} MiB, parallel partials {:.1} MiB, head chunk {:.1} MiB", trans / 1048576.0, partial / 1048576.0, head / 1048576.0),
        format!("P0 memory T={t} r={r}: PEAK ESTIMATE without checkpointing {:.2} GiB, with checkpointing {:.2} GiB (machine: 15.9 GiB total; estimate, not a measurement)", peak_no / GIB, peak_ck / GIB),
    ];
    (lines, peak_no / GIB, peak_ck / GIB)
}

/// P0 measurement. Run on an IDLE machine (no compilation, no browser, no video; the CPU throttles, D33):
/// `BURITI_TEST_MODEL=<dense qwen2/qwen3/llama .gguf> [BURITI_TEST_T=64,128,256,512] [BURITI_TEST_RANK=8] [BURITI_TEST_LAYER=12]
///  [BURITI_TEST_SINGLE_MAXT=128] cargo test --bin buriti lora_p0_cost -- --ignored --nocapture`
/// (`BURITI_TEST_LAYER` takes a comma list: layers differ in the dtype mix of Q4_K_M files, the mean of the listed layers is
/// used for the extrapolation; default the middle layer. `BURITI_TEST_SINGLE_MAXT`: the single-thread version is timed only up to
/// this T, it is linear in T and slow.) Memory: one T=512 run of a 1.5B model holds a few hundred MB beyond the mapped file.
/// Prints lines starting with `P0 `: one per (layer, T) `P0 layer T=.. fwd=..ms fwdbwd=..ms`, the single-thread `P0 layer1 ...`,
/// the dequantization-only time, the head, AdamW, the step extrapolation with and without checkpointing, and the memory plan.
#[test]
#[ignore]
fn lora_p0_cost() {
    let path = match std::env::var("BURITI_TEST_MODEL") {
        Ok(p) => p,
        Err(_) => {
            println!("set BURITI_TEST_MODEL to a dense qwen2 / qwen3 / llama .gguf");
            return;
        }
    };
    let ts = env_list("BURITI_TEST_T", "64,128,256,512");
    let ranks = env_list("BURITI_TEST_RANK", "8");
    let r = *ranks.first().unwrap_or(&8);
    let single_max = env_list("BURITI_TEST_SINGLE_MAXT", "128").first().copied().unwrap_or(128);
    let g = Gguf::open(Path::new(&path)).expect("open the model");
    let (c, n_layer, vocab) = real_cfg(&g).expect("model configuration");
    let layers: Vec<usize> = {
        let l = env_list("BURITI_TEST_LAYER", &(n_layer / 2).to_string());
        l.into_iter().filter(|x| *x < n_layer).collect()
    };
    assert!(!layers.is_empty(), "no valid layer");
    let nth = rayon::current_num_threads();
    println!("P0 model {path}\nP0 config {c:?} layers={n_layer} vocab={vocab} rank={r} alpha={} threads={nth}; one run, noisy machine (clock throttles, D33)", 2 * r);
    let emb = Mat::from_gguf(&g, "token_embd.weight").expect("token_embd");
    let head_w = Mat::from_gguf(&g, "output.weight").or_else(|_| Mat::from_gguf(&g, "token_embd.weight")).expect("output head");
    let out_norm = read_vec(&g, "output_norm.weight").expect("output_norm");
    let scale = 2.0f32; // alpha / r with alpha = 2r
    let mut rng = Rng(12345);
    let lws: Vec<(usize, LayerW)> = layers.iter().map(|&i| (i, load_layer(&g, &c, i).expect("layer"))).collect();
    let lora = LayerLora::random(&c, r, &mut rng, 0.05, 0.02);
    for (i, w) in &lws {
        let mix: Vec<String> = (0..7).map(|m| format!("{}={}", MAT_NAMES[m], Dtype::NAMES[w.mat(m).dtype as usize])).collect();
        let deq = best_ms(2, || {
            for m in 0..7 {
                let w = w.mat(m);
                let tr = (TILE_FLOATS / w.cols).clamp(4, 64);
                let mut tile = vec![0f32; tr * w.cols];
                let mut r0 = 0;
                while r0 < w.rows {
                    let r1 = (r0 + tr).min(w.rows);
                    w.dequant_rows(r0, r1, &mut tile[..(r1 - r0) * w.cols]);
                    r0 = r1;
                }
            }
        });
        println!("P0 dequant layer={i} ms={deq:.1} (single thread, all 7 matrices, one pass; {}; stored {:.1} MiB)", mix.join(" "), w.stored_bytes() as f64 / 1048576.0);
    }
    let params_total = n_layer * c.lora_params(r);
    let mut pp = vec![0.01f32; params_total];
    let gg = vec![0.001f32; params_total];
    let (mut mm, mut vv) = (vec![0f32; params_total], vec![0f32; params_total]);
    let adam_par = best_ms(3, || adamw_step(Cx { par: true }, &mut pp, &gg, &mut mm, &mut vv, 1));
    let adam_seq = best_ms(3, || adamw_step(Cx { par: false }, &mut pp, &gg, &mut mm, &mut vv, 1));
    println!("P0 adamw params={params_total} par={adam_par:.2}ms single={adam_seq:.2}ms");
    drop((pp, gg, mm, vv));
    let (mut best_ckpt_toks, mut best_peak_ck) = (0f64, 0f64);
    for &t in &ts {
        let cs = rope_table(&c, t);
        let mut x0 = vec![0f32; t * c.d];
        for ti in 0..t {
            let id = (rng.next() % vocab as u64) as usize;
            emb.dequant_rows(id, id + 1, &mut x0[ti * c.d..(ti + 1) * c.d]);
        }
        let dy: Vec<f32> = (0..t * c.d).map(|_| rng.f() * 0.1).collect();
        let (mut fwd_par, mut both_par) = (0f64, 0f64);
        for (li, w) in &lws {
            let cxp = Cx { par: true };
            // warm-up (touches the mapped weights: the first pass reads the file from disk)
            let (_, tp) = layer_fwd(cxp, &c, w, Some(&lora), scale, &x0, t, &cs);
            let mut gr = lora.zeros_like();
            layer_bwd(cxp, &c, w, Some(&lora), scale, &tp, &dy, t, &cs, &mut gr, 0);
            if *li == lws[0].0 {
                println!("P0 tape T={t} floats={} formula={} ({:.1} MiB)", tp.floats(), tape_floats_formula(&c, t), tp.floats() as f64 * 4.0 / 1048576.0);
            }
            let fwd = best_ms(3, || {
                let _ = layer_fwd(cxp, &c, w, Some(&lora), scale, &x0, t, &cs);
            });
            let both = best_ms(3, || {
                let (_, tp) = layer_fwd(cxp, &c, w, Some(&lora), scale, &x0, t, &cs);
                let mut gr = lora.zeros_like();
                let _ = layer_bwd(cxp, &c, w, Some(&lora), scale, &tp, &dy, t, &cs, &mut gr, 0);
            });
            println!("P0 layer T={t} fwd={fwd:.1}ms fwdbwd={both:.1}ms par=1 threads={nth} layer={li} rank={r}");
            fwd_par += fwd;
            both_par += both;
            if t <= single_max {
                let cxs = Cx { par: false };
                let f1 = best_ms(3, || {
                    let _ = layer_fwd(cxs, &c, w, Some(&lora), scale, &x0, t, &cs);
                });
                let b1 = best_ms(3, || {
                    let (_, tp) = layer_fwd(cxs, &c, w, Some(&lora), scale, &x0, t, &cs);
                    let mut gr = lora.zeros_like();
                    let _ = layer_bwd(cxs, &c, w, Some(&lora), scale, &tp, &dy, t, &cs, &mut gr, 0);
                });
                println!("P0 layer1 T={t} fwd={f1:.1}ms fwdbwd={b1:.1}ms par=0 layer={li} rank={r}");
            }
        }
        let nl = lws.len() as f64;
        let (fwd_ms, both_ms) = (fwd_par / nl, both_par / nl);
        // the head, the cross-entropy over the real vocabulary, with every one of the t positions as a target (worst case)
        let (x2, _) = layer_fwd(Cx { par: true }, &c, &lws[0].1, Some(&lora), scale, &x0, t, &cs);
        let mut hn = vec![0f32; t * c.d];
        let mut rs = vec![0f32; t];
        rmsnorm_fwd(&x2, &out_norm, c.d, c.eps, &mut hn, &mut rs);
        let targets: Vec<usize> = (0..t).map(|_| (rng.next() % vocab as u64) as usize).collect();
        let mut loss_v = 0f64;
        let head_ms = best_ms(2, || {
            let mut dh = vec![0f32; t * c.d];
            loss_v = head_loss_bwd(Cx { par: true }, &head_w, &hn, &targets, t, &mut dh);
        });
        println!("P0 head T={t} vocab={vocab} ms={head_ms:.0} (chunked cross-entropy fwd + dlogits x W, par=1, all {t} positions are targets) loss={loss_v:.3}");
        let step_no = (n_layer as f64 * both_ms + head_ms + adam_par) / 1e3;
        let step_ck = (n_layer as f64 * (fwd_ms + both_ms) + head_ms + adam_par) / 1e3;
        let (tps_no, tps_ck) = (t as f64 / step_no, t as f64 / step_ck);
        println!(
            "P0 step T={t}: no checkpointing {step_no:.1}s = {tps_no:.1} tok/s; with checkpointing {step_ck:.1}s = {tps_ck:.1} tok/s (layers x measured mean + head + AdamW par; embedding, data and chat not counted); epoch of 100k tokens: {:.1} h / {:.1} h",
            100_000.0 / tps_no / 3600.0,
            100_000.0 / tps_ck / 3600.0
        );
        let (lines, _pk_no, pk_ck) = memory_plan(&c, n_layer, vocab, t, r, g.mmap.len(), nth);
        for l in lines {
            println!("{l}");
        }
        if tps_ck > best_ckpt_toks {
            best_ckpt_toks = tps_ck;
            best_peak_ck = pk_ck;
        }
    }
    // memory plan for the other ranks at the biggest T
    if let Some(&tmax) = ts.iter().max() {
        for rr in [4usize, 8, 16] {
            if rr != r {
                let (lines, _, _) = memory_plan(&c, n_layer, vocab, tmax, rr, g.mmap.len(), nth);
                for l in lines {
                    println!("{l}");
                }
            }
        }
    }
    let hours_100k = 100_000.0 / best_ckpt_toks / 3600.0;
    println!(
        "P0 criterion (draft, see docs/LORA-TRAINING.md): epoch of 100k tokens {hours_100k:.1} h (go if < 4 h) and peak with checkpointing {best_peak_ck:.2} GiB (go if < 8 GiB) -> {}",
        if hours_100k < 4.0 && best_peak_ck < 8.0 { "GO by the draft criteria (the lead decides)" } else { "REVISIT (the lead decides)" }
    );
}

// Step P1 (loss only on the assistant tokens, a faster head): a child module that reuses the private pieces above.
#[path = "lora_p1.rs"]
pub(crate) mod lora_p1;
