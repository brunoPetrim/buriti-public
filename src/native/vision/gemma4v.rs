//! Gemma 4 vision (E2B and E4B, `clip.vision.projector_type = "gemma4v"`, a20 G4VIS): `mmproj` loader, f32 tower, 3x3 pooling and the
//! projection into the width of the text model.
//!
//! The graph follows llama.cpp (master, read as text, MIT, see THIRD-PARTY-NOTICES.txt): `tools/mtmd/models/gemma4v.cpp`, `build_vit` and the
//! `mtmd_hparams` setters (`mtmd-graph.cpp`, `mtmd-model.h`, `mtmd-model.cpp`), the position inputs of `PROJECTOR_TYPE_GEMMA4V`
//! (`mtmd-subcontext.cpp`) and `mtmd_image_preprocessor_dyn_size` (`mtmd-image.cpp`). The tensor list and metadata come from the headers of the
//! official `ggml-org/gemma-4-E2B-it-GGUF` / `E4B` mmproj files (658 vision tensors, 16 layers). Rules copied:
//! * Input: `w` x `h` RGB bytes, both multiples of `patch * pool = 48`, already resized (`FitRule`: 70 to 280 image tokens by default, up to
//!   1120). Pixels are scaled to `[0, 1]`, normalised with the file's mean and std (0 and 1 here) and then mapped to `[-1, 1]` (`2x - 1`).
//! * Patch embedding: one convolution (`v.patch_embd.weight`, `[16, 16, 3, 768]`, no bias), patches in raster order. Learned positions: the table
//!   `v.position_embd.weight` is `[n_embd, 10240, 2]`; slice 0 is indexed by the patch column and slice 1 by the patch row, both ADDED.
//! * Layers (all with the same rules): RMSNorm `ln1`; Q, K, V and the output projection are "clipped linears" (the activation is clamped before
//!   the product with `input_min/max` and the result after it with `output_min/max`, scalars next to each weight; no bias); per-head RMSNorm of Q and
//!   K with a weight (`attn_q_norm`, `attn_k_norm`, `head_dim` values); 2D RoPE (NEOX pairs, theta 100) on Q and K: the first half of the head turns by the
//!   patch column, the second half by the patch row; V gets an UNWEIGHTED RMSNorm; attention over all patches, no mask, scale 1.0 (not `1/sqrt(d)`);
//!   `attn_post_norm` on the attention output, residual; RMSNorm `ln2`; clipped `gate`/`up`/`down` with `down(gelu_tanh(gate) * up)`;
//!   `ffn_post_norm`, residual. There is no `post_ln`, no layer scale.
//! * After the layers: average pooling over `pool x pool` (3x3) patch squares (raster order of the pooled grid), times `sqrt(n_embd)`, the optional
//!   standardisation `(x - v.std_bias) * v.std_scale` (the 26B and 31B files), RMSNorm without weight, clipped linear `mm.input_projection`
//!   (`n_embd` -> the text width, 1536 for E2B and 2560 for E4B).
//!
//! Output: `n_tokens x proj_dim` f32, row-major over the pooled grid. The language model puts them in place of the `<|image|>` tokens (they are NOT
//! scaled by `sqrt(n_embd)`; their per-layer-embedding row is the one of token 0, see `gemma4.rs`). The images of the E2B and E4B are attended
//! causally like the text (llama.cpp: `mtmd_decode_use_non_causal` is false for the widths 1536 and 2560), so the text model needs no mask change.

use std::path::Path;

use super::{
    gemm,
    mmproj::{get_u, mat, mat_raw, opt_vec_f32, vec_f32, Mat},
    ops::{self, GeluMode},
};
use crate::{
    image::FitRule,
    native::{
        gguf::{Dtype, Gguf, Value},
        quant::dequant_row,
    },
};

pub const PROJECTOR: &str = "gemma4v";
/// `hparams.rope_theta = 100` of `PROJECTOR_TYPE_GEMMA4V`
const ROPE_THETA: f32 = 100.0;
/// `pooling_kernel_size` (`hparams.n_merge = 3`), overridable by `clip.vision.projector.scale_factor`
const DEFAULT_POOL: usize = 3;
/// `set_limit_image_tokens(70, 1120)` and `set_default_max_tokens(280)` of llama.cpp for this projector
pub const MIN_TOKENS: usize = 70;
pub const MAX_TOKENS: usize = 1120;
pub const DEFAULT_TOKENS: usize = 280;

#[derive(Debug, Clone)]
pub struct Hp {
    pub patch: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// width of the text model
    pub proj_dim: usize,
    pub eps: f32,
    pub pool: usize,
    /// rows of each of the two position tables
    pub pos_rows: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// The four clamp scalars of a clipped linear (`Gemma4ClippableLinear`); absent in the file = no limit (llama.cpp: +-FLT_MAX).
#[derive(Debug, Clone, Copy)]
pub struct Clip {
    pub in_min: f32,
    pub in_max: f32,
    pub out_min: f32,
    pub out_max: f32,
}

impl Clip {
    const NONE: Clip = Clip { in_min: -f32::MAX, in_max: f32::MAX, out_min: -f32::MAX, out_max: f32::MAX };
    fn active(&self) -> bool {
        self.in_min > -f32::MAX || self.in_max < f32::MAX || self.out_min > -f32::MAX || self.out_max < f32::MAX
    }
}

/// A weight without bias and its clamp scalars.
pub struct CLinear {
    pub w: Mat,
    pub clip: Clip,
}

pub struct Layer {
    pub ln1: Vec<f32>,
    pub q: CLinear,
    pub k: CLinear,
    pub v: CLinear,
    pub o: CLinear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub attn_post: Option<Vec<f32>>,
    pub ln2: Vec<f32>,
    pub gate: CLinear,
    pub up: CLinear,
    pub down: CLinear,
    pub ffn_post: Option<Vec<f32>>,
}

pub struct G4Mmproj {
    pub gguf: Gguf,
    pub hp: Hp,
    /// `n_embd x (3 * patch * patch)`, columns (channel, y, x)
    pub patch_w: Vec<f32>,
    /// `2 * pos_rows` rows of `n_embd`: the table of the columns, then the table of the rows
    pub pos: Mat,
    pub layers: Vec<Layer>,
    pub std_bias: Option<Vec<f32>>,
    pub std_scale: Option<Vec<f32>>,
    pub proj: CLinear,
}

impl std::fmt::Debug for G4Mmproj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "G4Mmproj({:?})", self.hp)
    }
}

/// Is this GGUF a Gemma 4 vision projector? (The key is the vision one: the audio tower of the same file has its own.)
pub fn is_gemma4v(g: &Gguf) -> bool {
    let key = |k: &str| g.meta.get(k).and_then(Value::as_str) == Some(PROJECTOR);
    key("clip.vision.projector_type") || key("clip.projector_type")
}

fn read_hp(g: &Gguf) -> Result<Hp, String> {
    if g.meta.get("general.architecture").and_then(Value::as_str) != Some("clip") {
        return Err("not an mmproj file (general.architecture != clip)".into());
    }
    if g.meta.get("clip.has_vision_encoder").and_then(Value::as_bool) != Some(true) {
        return Err("the mmproj has no vision encoder".into());
    }
    if !is_gemma4v(g) {
        return Err("not a Gemma 4 vision projector".into());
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
    let pool = g.meta.get("clip.vision.projector.scale_factor").and_then(Value::as_u64).map_or(DEFAULT_POOL, |v| v as usize);
    let pos_info = g.tensors.get("v.position_embd.weight").ok_or("missing tensor in the mmproj: v.position_embd.weight")?;
    let pos_rows = match pos_info.dims.as_slice() {
        [_, r, 2] if (1..=65536).contains(r) => *r,
        d => return Err(format!("unexpected shape of v.position_embd.weight: {d:?}")),
    };
    let hp = Hp {
        patch: get_u(g, "clip.vision.patch_size")?,
        n_embd: get_u(g, "clip.vision.embedding_length")?,
        n_ff: get_u(g, "clip.vision.feed_forward_length")?,
        n_layer: get_u(g, "clip.vision.block_count")?,
        n_head: get_u(g, "clip.vision.attention.head_count")?,
        proj_dim: get_u(g, "clip.vision.projection_dim")?,
        eps: g.f64("clip.vision.attention.layer_norm_epsilon").ok_or("missing metadata: clip.vision.attention.layer_norm_epsilon")? as f32,
        pool,
        pos_rows,
        mean: rgb("clip.vision.image_mean")?,
        std: rgb("clip.vision.image_std")?,
    };
    // `d / 4` pairs per half of the head: the head size must be a multiple of 4
    let ok = (1..=64).contains(&hp.patch)
        && (1..=8192).contains(&hp.n_embd)
        && (1..=65536).contains(&hp.n_ff)
        && (1..=128).contains(&hp.n_layer)
        && (1..=128).contains(&hp.n_head)
        && hp.n_embd % hp.n_head == 0
        && (hp.n_embd / hp.n_head) % 4 == 0
        && (1..=16384).contains(&hp.proj_dim)
        && (1..=8).contains(&hp.pool)
        && hp.eps > 0.0
        && hp.std.iter().all(|s| *s > 0.0);
    if !ok {
        return Err("invalid or out-of-range vision hyperparameters".into());
    }
    Ok(hp)
}

/// One scalar tensor of the file (`[1]`, F32/F16/BF16), if present.
fn scalar(g: &Gguf, name: &str) -> Result<Option<f32>, String> {
    Ok(opt_vec_f32(g, name, 1)?.map(|v| v[0]))
}

fn clinear(g: &Gguf, prefix: &str, rows: usize, cols: usize) -> Result<CLinear, String> {
    let w = mat(g, &format!("{prefix}.weight"), rows, cols)?;
    let s = |suffix: &str, default: f32| -> Result<f32, String> { Ok(scalar(g, &format!("{prefix}.{suffix}"))?.unwrap_or(default)) };
    let clip = Clip { in_min: s("input_min", -f32::MAX)?, in_max: s("input_max", f32::MAX)?, out_min: s("output_min", -f32::MAX)?, out_max: s("output_max", f32::MAX)? };
    if clip.in_min.is_nan() || clip.in_max.is_nan() || clip.out_min.is_nan() || clip.out_max.is_nan() {
        return Err(format!("{prefix}: a clamp scalar is not a number"));
    }
    Ok(CLinear { w, clip })
}

impl G4Mmproj {
    pub fn open(path: &Path) -> Result<G4Mmproj, String> {
        G4Mmproj::from_gguf(Gguf::open(path)?)
    }

    pub fn from_gguf(g: Gguf) -> Result<G4Mmproj, String> {
        let hp = read_hp(&g)?;
        let (n, ff, p) = (hp.n_embd, hp.n_ff, hp.patch);
        let k = 3 * p * p;
        let pm = mat_raw(&g, "v.patch_embd.weight", &[p, p, 3, n], n, k)?;
        if !matches!(pm.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
            return Err("v.patch_embd.weight must be F32, F16 or BF16".into());
        }
        let mut patch_w = vec![0f32; n * k];
        dequant_row(pm.dtype, &g.mmap[pm.off..pm.off + n * k * pm.dtype.block().1], &mut patch_w);
        let pos = mat_raw(&g, "v.position_embd.weight", &[n, hp.pos_rows, 2], 2 * hp.pos_rows, n)?;
        if !matches!(pos.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
            return Err("v.position_embd.weight must be F32, F16 or BF16".into());
        }
        let d = n / hp.n_head;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("v.blk.{il}.{s}");
            // a layer scale would be applied by llama.cpp; it is not implemented here, so a file that has one is refused instead of computed wrongly
            for s in ["ls1.weight", "ls2.weight", "out_scale.weight"] {
                if g.tensors.contains_key(&t(s)) {
                    return Err(format!("v.blk.{il}.{s}: layer scales are not implemented in the Gemma 4 vision tower"));
                }
            }
            let opt_norm = |name: &str| -> Result<Option<Vec<f32>>, String> { opt_vec_f32(&g, &t(&format!("{name}.weight")), n) };
            layers.push(Layer {
                ln1: vec_f32(&g, &t("ln1.weight"), n)?,
                q: clinear(&g, &t("attn_q"), n, n)?,
                k: clinear(&g, &t("attn_k"), n, n)?,
                v: clinear(&g, &t("attn_v"), n, n)?,
                o: clinear(&g, &t("attn_out"), n, n)?,
                q_norm: vec_f32(&g, &t("attn_q_norm.weight"), d)?,
                k_norm: vec_f32(&g, &t("attn_k_norm.weight"), d)?,
                attn_post: opt_norm("attn_post_norm")?,
                ln2: vec_f32(&g, &t("ln2.weight"), n)?,
                gate: clinear(&g, &t("ffn_gate"), ff, n)?,
                up: clinear(&g, &t("ffn_up"), ff, n)?,
                down: clinear(&g, &t("ffn_down"), n, ff)?,
                ffn_post: opt_norm("ffn_post_norm")?,
            });
        }
        if g.tensors.contains_key("v.post_ln.weight") || g.tensors.contains_key("v.pre_ln.weight") {
            return Err("this Gemma 4 vision file has a pre or post LayerNorm, which is not implemented".into());
        }
        let std_bias = opt_vec_f32(&g, "v.std_bias", n)?;
        let std_scale = opt_vec_f32(&g, "v.std_scale", n)?;
        if std_bias.is_some() != std_scale.is_some() {
            return Err("v.std_bias and v.std_scale must come together".into());
        }
        let proj = clinear(&g, "mm.input_projection", hp.proj_dim, n)?;
        Ok(G4Mmproj { gguf: g, hp, patch_w, pos, layers, std_bias, std_scale, proj })
    }

    pub fn bytes(&self, m: &Mat) -> &[u8] {
        let (be, bb) = m.dtype.block();
        &self.gguf.mmap[m.off..m.off + m.rows * (m.cols / be * bb)]
    }

    /// Side in pixels of the square that becomes one image token (`patch * pool`, 48).
    pub fn factor(&self) -> usize {
        self.hp.patch * self.hp.pool
    }

    /// Values per image token: the width of the text model.
    pub fn out_dim(&self) -> usize {
        self.hp.proj_dim
    }

    /// The size rule advertised to the page: 280 image tokens at most (the default of llama.cpp and of the model's processor; `max_override` =
    /// `BURITI_VISION_MAX_TOKENS` up to 1120), never more than half of the context, at least 70 (llama.cpp's smallest).
    pub fn fit_rule(&self, ctx: usize, _threads: usize, max_override: Option<usize>) -> FitRule {
        let cap = max_override.unwrap_or(DEFAULT_TOKENS);
        let tokens = cap.min(ctx / 2).clamp(MIN_TOKENS, MAX_TOKENS);
        let area = self.factor() * self.factor();
        FitRule { factor: self.factor(), min_pixels: MIN_TOKENS.min(tokens) * area, max_pixels: tokens * area }
    }
}

/// llama.cpp's size rule for this projector (`calc_size_preserved_ratio` with `image_round_half_even = false`: a half rounds AWAY from zero, unlike
/// Qwen3-VL's half to even that `FitRule::fit` implements). The two differ only when a side divided by the factor ends in exactly .5 (a side of
/// 1080 pixels with the factor 48 is 22.5). The page and `/v1` use `FitRule::fit`; the difference is one 48-pixel step on such a side.
pub fn fit_llama(rule: &FitRule, w: usize, h: usize) -> (usize, usize) {
    let f = rule.factor;
    if w == 0 || h == 0 || f == 0 {
        return (0, 0);
    }
    let (wf, hf) = (w as f32, h as f32);
    let round = |x: f32| if planted_vis(12) { (x / f as f32).round_ties_even() as usize * f } else { (x / f as f32).round() as usize * f };
    let ceil = |x: f32| (x / f as f32).ceil() as usize * f;
    let floor = |x: f32| (x / f as f32).floor() as usize * f;
    let (mut wb, mut hb) = (round(wf).max(f), round(hf).max(f));
    if wb.saturating_mul(hb) > rule.max_pixels {
        let beta = (hf * wf / rule.max_pixels as f32).sqrt();
        hb = floor(hf / beta).max(f);
        wb = floor(wf / beta).max(f);
    } else if wb * hb < rule.min_pixels {
        let beta = (rule.min_pixels as f32 / (hf * wf)).sqrt();
        hb = ceil(hf * beta);
        wb = ceil(wf * beta);
    }
    // `limit_long_edge`: a very thin image whose aligned short side pushes the area above the maximum loses length on the long side
    if wb.saturating_mul(hb) > rule.max_pixels {
        if wb >= hb {
            wb = (rule.max_pixels / hb / f * f).max(f);
        } else {
            hb = (rule.max_pixels / wb / f * f).max(f);
        }
    }
    (wb, hb)
}

// ------------------------------------------------------------------ the tower

/// Planted defects of the tests (`BURITI_PLANT_A20_G4VIS=n`, read only under `cfg(test)`; always false in the program):
/// 1 to 4 live in `gemma4.rs` (the language model side); here 6 to 19 (12 is `fit_llama`).
#[cfg(test)]
pub(super) fn planted_vis(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A20_G4VIS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn planted_vis(_n: u32) -> bool {
    false
}

fn clamp1(v: f32, lo: f32, hi: f32) -> f32 {
    // ggml_clamp: `x < min ? min : (x > max ? max : x)`
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// `out = clamp(W clamp(x))` for `n` rows.
fn clin(m: &G4Mmproj, l: &CLinear, x: &[f32], n: usize) -> Vec<f32> {
    let clipped: Vec<f32>;
    let mut input = x;
    if l.clip.active() && !planted_vis(6) {
        clipped = x.iter().map(|&v| clamp1(v, l.clip.in_min, l.clip.in_max)).collect();
        input = &clipped;
    }
    let mut out = vec![0f32; n * l.w.rows];
    let (bytes, dtype) = (m.bytes(&l.w), l.w.dtype);
    let (be, bb) = dtype.block();
    let rb = l.w.cols / be * bb;
    gemm::linear(l.w.rows, l.w.cols, |o, row| dequant_row(dtype, &bytes[o * rb..(o + 1) * rb], row), input, n, None, &mut out);
    if l.clip.active() && !planted_vis(7) {
        out.iter_mut().for_each(|v| *v = clamp1(*v, l.clip.out_min, l.clip.out_max));
    }
    out
}

/// `x / sqrt(mean(x^2) + eps) [* w]` over each `dim` group (mean in f64, as ggml).
fn rms_norm(x: &[f32], dim: usize, w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xr, or) in x.chunks(dim).zip(out.chunks_mut(dim)) {
        let ss: f64 = xr.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / dim as f64;
        let s = 1.0 / ((ss as f32 + eps).sqrt());
        match w {
            Some(w) => or.iter_mut().zip(xr).zip(w).for_each(|((o, &v), &g)| *o = v * s * g),
            None => or.iter_mut().zip(xr).for_each(|(o, &v)| *o = v * s),
        }
    }
    out
}

/// `(sin, cos)` for every patch (in raster order): `d / 2` entries per patch, the first `d / 4` for the column and the next `d / 4` for the row.
/// ggml's NEOX rope with `n_dims = d / 2`: `theta` starts at the position and is multiplied by `freq_base^(-2 / n_dims)` at every pair.
fn rope_table(gw: usize, gh: usize, d: usize) -> Vec<(f32, f32)> {
    let quarter = d / 4;
    let scale = ROPE_THETA.powf(-2.0 / (d / 2) as f32);
    let mut out = Vec::with_capacity(gw * gh * (d / 2));
    for py in 0..gh {
        for px in 0..gw {
            let (first, second) = if planted_vis(9) { (py, px) } else { (px, py) };
            for pos in [first, second] {
                let mut theta = pos as f32;
                for _ in 0..quarter {
                    out.push(theta.sin_cos());
                    theta *= scale;
                }
            }
        }
    }
    out
}

/// Rotates every head of every patch: pairs `(i, i + d/4)` inside the first half with the first `d/4` entries of the patch, and the same inside the
/// second half with the other `d/4` entries.
fn rotate(v: &mut [f32], table: &[(f32, f32)], d: usize) {
    let (half, quarter) = (d / 2, d / 4);
    let np = table.len() / half;
    let dim = v.len() / np;
    for (token, cs) in v.chunks_mut(dim).zip(table.chunks(half)) {
        for head in token.chunks_mut(d) {
            for h in 0..2 {
                let base = h * half;
                for i in 0..quarter {
                    let (s, c) = cs[h * quarter + i];
                    let (a, b) = if planted_vis(10) { (head[i], head[i + half]) } else { (head[base + i], head[base + i + quarter]) };
                    let (ra, rb) = (a * c - b * s, a * s + b * c);
                    if planted_vis(10) {
                        head[i] = ra;
                        head[i + half] = rb;
                    } else {
                        head[base + i] = ra;
                        head[base + i + quarter] = rb;
                    }
                }
            }
        }
    }
}

/// Options of a run, for the tests and the comparison with llama.cpp.
#[derive(Debug, Clone, Copy, Default)]
pub struct EncodeOpts {
    /// `GgmlF16Table` imitates the f16 table of ggml's GELU (the noise llama.cpp itself has); the default is the exact tanh GELU
    pub gelu: GeluMode,
}

/// Runs the tower on one `w` x `h` image (interleaved RGB bytes). `cancel` is checked between layers.
pub fn encode(m: &G4Mmproj, rgb: &[u8], w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
    encode_with(m, rgb, w, h, cancel, EncodeOpts::default())
}

pub fn encode_with(m: &G4Mmproj, rgb: &[u8], w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>, opts: EncodeOpts) -> Result<Vec<f32>, String> {
    if w.checked_mul(h).and_then(|a| a.checked_mul(3)) != Some(rgb.len()) {
        return Err(format!("image with {} bytes; expected {w}x{h}x3", rgb.len()));
    }
    // pixels: x / 255, then the file's mean and std (0 and 1 in the official files)
    let hp = &m.hp;
    let norm: [[f32; 256]; 3] = std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - hp.mean[c]) / hp.std[c]));
    encode_inner(m, w, h, cancel, opts, &|c, y, x| norm[c][rgb[(y * w + x) * 3 + c] as usize])
}

/// The same tower on pixels that are already floats in `[0, 1]`, interleaved RGB, taken as they are (no mean and std, no 8-bit rounding): what
/// `llama-mtmd-debug` feeds the tower with its synthetic images, for the stage comparison with llama.cpp.
pub fn encode_unit(m: &G4Mmproj, pix: &[f32], w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>, opts: EncodeOpts) -> Result<Vec<f32>, String> {
    if w.checked_mul(h).and_then(|a| a.checked_mul(3)) != Some(pix.len()) {
        return Err(format!("image with {} values; expected {w}x{h}x3", pix.len()));
    }
    encode_inner(m, w, h, cancel, opts, &|c, y, x| pix[(y * w + x) * 3 + c])
}

/// `px(channel, y, x)`: the pixel after mean and std, before the map to `[-1, 1]`.
fn encode_inner(m: &G4Mmproj, w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>, opts: EncodeOpts, px: &dyn Fn(usize, usize, usize) -> f32) -> Result<Vec<f32>, String> {
    let hp = &m.hp;
    let (n, p, f, pool) = (hp.n_embd, hp.patch, m.factor(), hp.pool);
    if w < f || h < f || w % f != 0 || h % f != 0 {
        return Err(format!("image of {w}x{h}: both sides must be positive multiples of {f}"));
    }
    let (gw, gh) = (w / p, h / p);
    let max_patches = MAX_TOKENS * pool * pool;
    let np = gw.checked_mul(gh).filter(|&v| v <= max_patches && gw <= hp.pos_rows && gh <= hp.pos_rows).ok_or_else(|| format!("image of {w}x{h} is too large"))?;
    let stop = || cancel.is_some_and(|c| c());

    // 1. patches in raster order; column = (channel, y, x), the order of the convolution weights. Pixels: x/255, mean and std, then 2x - 1.
    let k = 3 * p * p;
    let to_unit = |u: f32| if planted_vis(8) { u } else { u * 2.0 - 1.0 };
    let px_of = px;
    let mut cols = vec![0f32; np * k];
    for (i, dst) in cols.chunks_mut(k).enumerate() {
        let (py, pxi) = (i / gw, i % gw);
        for c in 0..3 {
            for ky in 0..p {
                for kx in 0..p {
                    dst[(c * p + ky) * p + kx] = to_unit(px_of(c, py * p + ky, pxi * p + kx));
                }
            }
        }
    }
    let mut x = vec![0f32; np * n];
    gemm::linear(n, k, |o, row| row.copy_from_slice(&m.patch_w[o * k..(o + 1) * k]), &cols, np, None, &mut x);
    drop(cols);

    // 2. learned positions: slice 0 of the table by the column, slice 1 by the row, added one after the other
    {
        let pos = m.bytes(&m.pos);
        let (be, bb) = m.pos.dtype.block();
        let rb = n / be * bb;
        let row_of = |slice: usize, at: usize, out: &mut [f32]| {
            let r = slice * hp.pos_rows + at;
            dequant_row(m.pos.dtype, &pos[r * rb..(r + 1) * rb], out);
        };
        let (mut ex, mut ey) = (vec![0f32; n], vec![0f32; n]);
        let (sx, sy) = if planted_vis(11) { (1, 0) } else { (0, 1) };
        for (i, xr) in x.chunks_mut(n).enumerate() {
            row_of(sx, i % gw, &mut ex);
            row_of(sy, i / gw, &mut ey);
            xr.iter_mut().zip(&ex).for_each(|(a, b)| *a += b);
            xr.iter_mut().zip(&ey).for_each(|(a, b)| *a += b);
        }
    }

    // 3. layers
    let d = n / hp.n_head;
    let table = rope_table(gw, gh, d);
    let scale = if planted_vis(13) { 1.0 / (d as f32).sqrt() } else { 1.0 };
    for l in &m.layers {
        if stop() {
            return Err("cancelled".into());
        }
        let xn = rms_norm(&x, n, Some(&l.ln1), hp.eps);
        let (mut q, mut kk, mut v) = (clin(m, &l.q, &xn, np), clin(m, &l.k, &xn, np), clin(m, &l.v, &xn, np));
        drop(xn);
        if !planted_vis(14) {
            q = rms_norm(&q, d, Some(&l.q_norm), hp.eps);
            kk = rms_norm(&kk, d, Some(&l.k_norm), hp.eps);
        }
        rotate(&mut q, &table, d);
        rotate(&mut kk, &table, d);
        if !planted_vis(15) {
            v = rms_norm(&v, d, None, hp.eps);
        }
        let mut att = vec![0f32; np * n];
        gemm::attention(&q, &kk, &v, np, hp.n_head, d, scale, &mut att);
        drop((q, kk, v));
        let mut out = clin(m, &l.o, &att, np);
        drop(att);
        if let (Some(pn), false) = (&l.attn_post, planted_vis(16)) {
            out = rms_norm(&out, n, Some(pn), hp.eps);
        }
        x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
        let xn = rms_norm(&x, n, Some(&l.ln2), hp.eps);
        let mut g = clin(m, &l.gate, &xn, np);
        let u = clin(m, &l.up, &xn, np);
        drop(xn);
        ops::gelu(&mut g, opts.gelu);
        g.iter_mut().zip(&u).for_each(|(a, b)| *a *= b);
        drop(u);
        let mut ff = clin(m, &l.down, &g, np);
        drop(g);
        if let (Some(pn), false) = (&l.ffn_post, planted_vis(17)) {
            ff = rms_norm(&ff, n, Some(pn), hp.eps);
        }
        x.iter_mut().zip(&ff).for_each(|(a, b)| *a += b);
    }

    // 4. pooling over pool x pool squares of patches, the scale, the optional standardisation, RMSNorm without weight and the projection
    let (ow, oh) = (gw / pool, gh / pool);
    let n_tok = ow * oh;
    let mut pooled = vec![0f32; n_tok * n];
    let area = (pool * pool) as f32;
    for oy in 0..oh {
        for ox in 0..ow {
            let t = if planted_vis(18) { ox * oh + oy } else { oy * ow + ox };
            let dst = &mut pooled[t * n..(t + 1) * n];
            for ky in 0..pool {
                for kx in 0..pool {
                    let src = &x[((oy * pool + ky) * gw + ox * pool + kx) * n..][..n];
                    dst.iter_mut().zip(src).for_each(|(a, b)| *a += b);
                }
            }
            dst.iter_mut().for_each(|a| *a /= area);
        }
    }
    drop(x);
    if !planted_vis(19) {
        let s = (n as f32).sqrt();
        pooled.iter_mut().for_each(|a| *a *= s);
    }
    if let (Some(b), Some(s)) = (&m.std_bias, &m.std_scale) {
        for row in pooled.chunks_mut(n) {
            row.iter_mut().zip(b).zip(s).for_each(|((a, b), s)| *a = (*a - b) * s);
        }
    }
    let normed = rms_norm(&pooled, n, None, hp.eps);
    let out = clin(m, &m.proj, &normed, n_tok);
    if out.iter().any(|v| !v.is_finite()) {
        return Err("the vision tower produced non-finite values".into());
    }
    Ok(out)
}
