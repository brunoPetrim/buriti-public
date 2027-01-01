//! GLM-OCR vision (`clip.projector_type = "glm4v"`): `mmproj` loader and f32 tower with the GLM4V merger.
//!
//! The graph follows llama.cpp b12606, read as text (MIT, see THIRD-PARTY-NOTICES.txt): `tools/mtmd/models/glm4v.cpp`,
//! `mtmd_graph::build_vit` in `mtmd-graph.cpp`, the position input of `PROJECTOR_TYPE_GLM4V` in `mtmd-subcontext.cpp`
//! and `ggml_compute_forward_rope_flt` (VISION mode) in `ggml-cpu/ops.cpp`. Rules copied:
//! * Input: `w` x `h` RGB bytes, both multiples of `patch * 2` (= 28), already resized (`FitRule`, the llama.cpp
//!   `calc_size_preserved_ratio`, min 8 and max 4096 image tokens). Normalised with the file's mean and std.
//! * Patch embedding: two convolutions (the file's `v.patch_embd.weight` and `.weight.1`, the two temporal taps) added up,
//!   then the bias; patches are visited in 2x2 blocks (`qwen3vl::merge_order`), the same order the position input uses.
//!   The checkpoint has NO learned position table and no `v.norm_embd` (llama.cpp skips both when absent; here absent = error
//!   only for a table that would be silently ignored).
//! * Layers: RMSNorm (`ln1`), fused QKV with bias, per-head RMSNorm of Q and K (`attn_q_norm`, `attn_k_norm`, `d_head` weights),
//!   vision RoPE (rows first half of the pairs, columns second half; theta 10000; same table as Qwen3-VL), attention scale
//!   `1/sqrt(d_head)`, output projection with bias, residual; RMSNorm (`ln2`), gated FFN `down(silu(gate) * up)` with biases,
//!   residual. All norms use `clip.vision.attention.layer_norm_epsilon`.
//! * After the layers: RMSNorm `v.post_ln`; merger = a 2x2 stride-2 convolution (`mm.patch_merger`, `[2, 2, n_embd, proj]`,
//!   taps in the order (channel, dy, dx)) plus bias; `mm.model.fc` (no bias); LayerNorm with bias (`mm.post_norm`, eps 1e-5);
//!   GELU (erf); gated FFN `mm.down(silu(mm.gate) * mm.up)` without biases. One row of `proj_dim` per 2x2 block, row-major.
//!
//! Output: `n_tokens x proj_dim` f32 (no DeepStack). The language model puts them in place of `<|image|>` tokens.

use std::path::Path;

use super::{
    gemm,
    mmproj::{get_u, mat, mat_raw, opt_vec_f32, vec_f32, Linear, Mat, Norm},
    ops,
    qwen3vl::{merge_order, rope_table, rotate},
};
use crate::{
    image::FitRule,
    native::{
        gguf::{Dtype, Gguf, Value},
        quant::dequant_row,
    },
};

pub const PROJECTOR: &str = "glm4v";
const MERGE: usize = 2;
/// llama.cpp `set_limit_image_tokens(8, 4096)` for GLM4V.
const MIN_TOKENS: usize = 8;
const MAX_TOKENS: usize = 4096;
const MAX_PATCHES: usize = MAX_TOKENS * MERGE * MERGE;
/// `build_norm(..., NORM_TYPE_NORMAL, 1e-5)` of `mm.post_norm` in `glm4v.cpp` (fixed, not the tower's epsilon).
const POST_NORM_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
pub struct Hp {
    pub patch: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub proj_dim: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

pub struct Layer {
    pub ln1: Vec<f32>,
    pub qkv: Linear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub o: Linear,
    pub ln2: Vec<f32>,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

pub struct GlmMmproj {
    pub gguf: Gguf,
    pub hp: Hp,
    /// the two patch convolutions added, `n_embd x 3*patch*patch`, columns (channel, y, x), f32 little-endian bytes
    pub patch_w: Vec<u8>,
    pub patch_b: Vec<f32>,
    pub layers: Vec<Layer>,
    pub post_ln: Vec<f32>,
    /// `proj_dim x (4 * n_embd)`, columns (channel, dy, dx)
    pub merger: Linear,
    pub fc: Linear,
    pub post_norm: Norm,
    pub mm_gate: Linear,
    pub mm_up: Linear,
    pub mm_down: Linear,
}

impl std::fmt::Debug for GlmMmproj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GlmMmproj({:?})", self.hp)
    }
}

pub fn is_glm4v(g: &Gguf) -> bool {
    g.meta.get("clip.projector_type").and_then(Value::as_str) == Some(PROJECTOR)
}

fn read_hp(g: &Gguf) -> Result<Hp, String> {
    if g.meta.get("general.architecture").and_then(Value::as_str) != Some("clip") {
        return Err("not an mmproj file (general.architecture != clip)".into());
    }
    if g.meta.get("clip.has_vision_encoder").and_then(Value::as_bool) != Some(true) {
        return Err("the mmproj has no vision encoder".into());
    }
    if !is_glm4v(g) {
        return Err("not a GLM4V projector".into());
    }
    // the gated FFN uses SiLU (clip.use_silu); anything else would be computed wrongly, so it is refused
    if g.meta.get("clip.use_silu").and_then(Value::as_bool) != Some(true) {
        return Err("unsupported activation in the GLM4V tower (only SiLU, clip.use_silu)".into());
    }
    if g.meta.get("clip.vision.spatial_merge_size").and_then(Value::as_u64).is_some_and(|m| m != MERGE as u64) {
        return Err("unsupported spatial_merge_size (only 2)".into());
    }
    if g.tensors.contains_key("v.position_embd.weight") || g.tensors.contains_key("v.norm_embd.weight") || g.tensors.contains_key("v.pre_ln.weight") {
        return Err("this GLM4V file has position embeddings or an embedding norm, which are not implemented (only GLM-OCR)".into());
    }
    let rgb = |key: &str| -> Result<[f32; 3], String> {
        let a = g.meta.get(key).and_then(Value::as_arr).ok_or_else(|| format!("missing metadata: {key}"))?;
        if a.len() < 3 {
            return Err(format!("{key} needs 3 values"));
        }
        let mut o = [0f32; 3];
        for (i, v) in a.iter().take(3).enumerate() {
            o[i] = v.as_f64().ok_or_else(|| format!("invalid {key}"))? as f32;
        }
        Ok(o)
    };
    let hp = Hp {
        patch: get_u(g, "clip.vision.patch_size")?,
        n_embd: get_u(g, "clip.vision.embedding_length")?,
        n_ff: get_u(g, "clip.vision.feed_forward_length")?,
        n_layer: get_u(g, "clip.vision.block_count")?,
        n_head: get_u(g, "clip.vision.attention.head_count")?,
        proj_dim: get_u(g, "clip.vision.projection_dim")?,
        eps: g.f64("clip.vision.attention.layer_norm_epsilon").ok_or("missing metadata: clip.vision.attention.layer_norm_epsilon")? as f32,
        mean: rgb("clip.vision.image_mean")?,
        std: rgb("clip.vision.image_std")?,
    };
    let ok = (1..=64).contains(&hp.patch)
        && (1..=8192).contains(&hp.n_embd)
        && (1..=65536).contains(&hp.n_ff)
        && (1..=128).contains(&hp.n_layer)
        && (1..=128).contains(&hp.n_head)
        && hp.n_embd % hp.n_head == 0
        && (hp.n_embd / hp.n_head) % 4 == 0
        && (1..=16384).contains(&hp.proj_dim)
        && hp.eps > 0.0
        && hp.std.iter().all(|s| *s > 0.0);
    if !ok {
        return Err("invalid or out-of-range vision hyperparameters".into());
    }
    Ok(hp)
}

fn rows_of(g: &Gguf, name: &str) -> Result<usize, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor in the mmproj: {name}"))?;
    match info.dims.get(1) {
        Some(&r) if info.dims.len() == 2 && (1..=65536).contains(&r) => Ok(r),
        _ => Err(format!("unexpected shape of {name}: {:?}", info.dims)),
    }
}

/// A linear layer whose bias is optional in the file.
fn linear_opt(g: &Gguf, prefix: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    Ok(Linear { w: mat(g, &format!("{prefix}.weight"), rows, cols)?, b: opt_vec_f32(g, &format!("{prefix}.bias"), rows)? })
}

impl GlmMmproj {
    pub fn open(path: &Path) -> Result<GlmMmproj, String> {
        GlmMmproj::from_gguf(Gguf::open_weights(path)?)
    }

    pub fn from_gguf(g: Gguf) -> Result<GlmMmproj, String> {
        let hp = read_hp(&g)?;
        let (n, ff, p) = (hp.n_embd, hp.n_ff, hp.patch);
        let k = 3 * p * p;
        let mut patch = vec![0f32; n * k];
        for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
            let m = mat_raw(&g, name, &[p, p, 3, n], n, k)?;
            if !matches!(m.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                return Err(format!("{name} must be F32, F16 or BF16"));
            }
            let mut v = vec![0f32; n * k];
            dequant_row(m.dtype, &g.mmap[m.off..m.off + n * k * m.dtype.block().1], &mut v);
            patch.iter_mut().zip(&v).for_each(|(a, b)| *a += b);
        }
        let patch_w: Vec<u8> = patch.iter().flat_map(|v| v.to_le_bytes()).collect();
        let patch_b = vec_f32(&g, "v.patch_embd.bias", n)?;
        let d = n / hp.n_head;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("v.blk.{il}.{s}");
            layers.push(Layer {
                ln1: vec_f32(&g, &t("ln1.weight"), n)?,
                qkv: linear_opt(&g, &t("attn_qkv"), 3 * n, n)?,
                q_norm: vec_f32(&g, &t("attn_q_norm.weight"), d)?,
                k_norm: vec_f32(&g, &t("attn_k_norm.weight"), d)?,
                o: linear_opt(&g, &t("attn_out"), n, n)?,
                ln2: vec_f32(&g, &t("ln2.weight"), n)?,
                gate: linear_opt(&g, &t("ffn_gate"), ff, n)?,
                up: linear_opt(&g, &t("ffn_up"), ff, n)?,
                down: linear_opt(&g, &t("ffn_down"), n, ff)?,
            });
        }
        let post_ln = vec_f32(&g, "v.post_ln.weight", n)?;
        let pd = hp.proj_dim;
        // the merger kernel is stored as [kw, kh, in, out]: row `o` holds (channel, dy, dx), dx fastest
        let mw = mat_raw(&g, "mm.patch_merger.weight", &[MERGE, MERGE, n, pd], pd, MERGE * MERGE * n)?;
        if !matches!(mw.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
            return Err("mm.patch_merger.weight must be F32, F16 or BF16".into());
        }
        let merger = Linear { w: mw, b: Some(vec_f32(&g, "mm.patch_merger.bias", pd)?) };
        let fc = linear_opt(&g, "mm.model.fc", pd, pd)?;
        let post_norm = Norm { w: vec_f32(&g, "mm.post_norm.weight", pd)?, b: vec_f32(&g, "mm.post_norm.bias", pd)? };
        let hidden = rows_of(&g, "mm.up.weight")?;
        let mm_up = linear_opt(&g, "mm.up", hidden, pd)?;
        let mm_gate = linear_opt(&g, "mm.gate", hidden, pd)?;
        let mm_down = linear_opt(&g, "mm.down", pd, hidden)?;
        Ok(GlmMmproj { gguf: g, hp, patch_w, patch_b, layers, post_ln, merger, fc, post_norm, mm_gate, mm_up, mm_down })
    }

    pub fn bytes(&self, m: &Mat) -> &[u8] {
        let (be, bb) = m.dtype.block();
        &self.gguf.mmap[m.off..m.off + m.rows * (m.cols / be * bb)]
    }

    /// Side in pixels of the square that becomes one image token.
    pub fn factor(&self) -> usize {
        self.hp.patch * MERGE
    }

    pub fn out_dim(&self) -> usize {
        self.hp.proj_dim
    }

    /// The size rule advertised to the page: as for Qwen3-VL (`qwen3vl::QwenMmproj::fit_rule`), an image takes at most
    /// half of the context and, up to 4 threads, at most 1024 tokens (the tower is f32 on the CPU).
    pub fn fit_rule(&self, ctx: usize, threads: usize, max_override: Option<usize>) -> FitRule {
        let cap = max_override.unwrap_or(if threads <= 4 { 1024 } else { 2048 });
        let tokens = cap.min(ctx / 2).clamp(MIN_TOKENS, MAX_TOKENS);
        let area = self.factor() * self.factor();
        FitRule { factor: self.factor(), min_pixels: MIN_TOKENS * area, max_pixels: tokens * area }
    }
}

/// Defects planted by the tests (never used in production).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Bug {
    #[default]
    None,
    /// no per-head RMSNorm of Q and K
    NoQkNorm,
    /// no vision RoPE
    NoRope,
    /// merger taps with (dy, dx) swapped
    MergerSwapped,
    /// patches in plain raster order instead of 2x2 blocks
    RasterOrder,
    /// tanh GELU instead of erf in the projector
    TanhGelu,
}

fn lin(m: &GlmMmproj, l: &Linear, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * l.w.rows];
    let (bytes, dtype) = (m.bytes(&l.w), l.w.dtype);
    let (be, bb) = dtype.block();
    let rb = l.w.cols / be * bb;
    gemm::linear(l.w.rows, l.w.cols, |o, row| dequant_row(dtype, &bytes[o * rb..(o + 1) * rb], row), x, n, l.b.as_deref(), &mut out);
    out
}

/// `x / sqrt(mean(x^2) + eps) * w` over each `w.len()` group (mean in f64, as ggml).
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xr, or) in x.chunks(w.len()).zip(out.chunks_mut(w.len())) {
        let ss: f64 = xr.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / w.len() as f64;
        let s = 1.0 / ((ss as f32 + eps).sqrt());
        for ((o, &v), &g) in or.iter_mut().zip(xr).zip(w) {
            *o = v * s * g;
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `down(silu(gate(x)) * up(x))`
fn gated(m: &GlmMmproj, gate: &Linear, up: &Linear, down: &Linear, x: &[f32], n: usize) -> Vec<f32> {
    let mut g = lin(m, gate, x, n);
    let u = lin(m, up, x, n);
    g.iter_mut().zip(&u).for_each(|(a, b)| *a = silu(*a) * b);
    lin(m, down, &g, n)
}

pub fn gelu_erf(x: f32) -> f32 {
    crate::native::audio::encoder::gelu_erf(x)
}

/// Runs the tower on one `w` x `h` image (interleaved RGB bytes). `cancel` is checked between layers.
pub fn encode(m: &GlmMmproj, rgb: &[u8], w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
    encode_with(m, rgb, w, h, cancel, Bug::None)
}

pub fn encode_with(m: &GlmMmproj, rgb: &[u8], w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>, bug: Bug) -> Result<Vec<f32>, String> {
    let hp = &m.hp;
    let (n, p, f) = (hp.n_embd, hp.patch, m.factor());
    if w < f || h < f || w % f != 0 || h % f != 0 {
        return Err(format!("image of {w}x{h}: both sides must be positive multiples of {f}"));
    }
    let (gw, gh) = (w / p, h / p);
    let np = gw.checked_mul(gh).filter(|&v| v <= MAX_PATCHES).ok_or_else(|| format!("image of {w}x{h} is too large"))?;
    if rgb.len() != w * h * 3 {
        return Err(format!("image with {} bytes; expected {w}x{h}x3", rgb.len()));
    }
    let stop = || cancel.is_some_and(|c| c());
    let order: Vec<(usize, usize)> = if bug == Bug::RasterOrder { (0..gh).flat_map(|y| (0..gw).map(move |x| (y, x))).collect() } else { merge_order(gw, gh) };

    // 1. patches in tower order; column = (channel, y, x)
    let k = 3 * p * p;
    let norm: [[f32; 256]; 3] = std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - hp.mean[c]) / hp.std[c]));
    let mut cols = vec![0f32; np * k];
    for (dst, &(py, px)) in cols.chunks_mut(k).zip(&order) {
        for c in 0..3 {
            for ky in 0..p {
                for kx in 0..p {
                    dst[(c * p + ky) * p + kx] = norm[c][rgb[((py * p + ky) * w + px * p + kx) * 3 + c] as usize];
                }
            }
        }
    }
    let mut x = vec![0f32; np * n];
    gemm::linear(n, k, |o, row| dequant_row(Dtype::F32, &m.patch_w[o * k * 4..(o + 1) * k * 4], row), &cols, np, Some(&m.patch_b), &mut x);
    drop(cols);

    // 2. layers
    let d = n / hp.n_head;
    let table = rope_table(&order, d);
    let scale = 1.0 / (d as f32).sqrt();
    for l in &m.layers {
        if stop() {
            return Err("cancelled".into());
        }
        let qkv = lin(m, &l.qkv, &rms_norm(&x, &l.ln1, hp.eps), np);
        let (mut q, mut kk, mut v) = (vec![0f32; np * n], vec![0f32; np * n], vec![0f32; np * n]);
        for (t, row) in qkv.chunks(3 * n).enumerate() {
            q[t * n..(t + 1) * n].copy_from_slice(&row[..n]);
            kk[t * n..(t + 1) * n].copy_from_slice(&row[n..2 * n]);
            v[t * n..(t + 1) * n].copy_from_slice(&row[2 * n..]);
        }
        drop(qkv);
        if bug != Bug::NoQkNorm {
            q = rms_norm(&q, &l.q_norm, hp.eps);
            kk = rms_norm(&kk, &l.k_norm, hp.eps);
        }
        if bug != Bug::NoRope {
            rotate(&mut q, &table, d);
            rotate(&mut kk, &table, d);
        }
        let mut att = vec![0f32; np * n];
        gemm::attention(&q, &kk, &v, np, hp.n_head, d, scale, &mut att);
        let out = lin(m, &l.o, &att, np);
        x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
        let ff = gated(m, &l.gate, &l.up, &l.down, &rms_norm(&x, &l.ln2, hp.eps), np);
        x.iter_mut().zip(&ff).for_each(|(a, b)| *a += b);
    }

    // 3. final norm and the merger: the 4 patches of each block become one vector, taps in the order (channel, dy, dx)
    let normed = rms_norm(&x, &m.post_ln, hp.eps);
    let n_tok = np / (MERGE * MERGE);
    let wide = 4 * n;
    let mut blocks = vec![0f32; n_tok * wide];
    for t in 0..n_tok {
        for dy in 0..MERGE {
            for dx in 0..MERGE {
                let patch = t * 4 + if bug == Bug::MergerSwapped { dx * 2 + dy } else { dy * 2 + dx };
                for c in 0..n {
                    blocks[t * wide + (c * MERGE + dy) * MERGE + dx] = normed[patch * n + c];
                }
            }
        }
    }
    let merged = lin(m, &m.merger, &blocks, n_tok);
    drop(blocks);
    let mut cur = lin(m, &m.fc, &merged, n_tok);
    let pd = hp.proj_dim;
    let mut ln = vec![0f32; cur.len()];
    ops::layer_norm(&cur, pd, &m.post_norm.w, &m.post_norm.b, POST_NORM_EPS, &mut ln);
    cur = ln;
    if bug == Bug::TanhGelu {
        ops::gelu(&mut cur, ops::GeluMode::Exact);
    } else {
        cur.iter_mut().for_each(|v| *v = gelu_erf(*v));
    }
    let out = gated(m, &m.mm_gate, &m.mm_up, &m.mm_down, &cur, n_tok);
    if out.iter().any(|v| !v.is_finite()) {
        return Err("the vision tower produced non-finite values".into());
    }
    Ok(out)
}
