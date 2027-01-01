//! Qwen3-VL vision: `mmproj` loader, vision tower, merger, DeepStack features and the image prompt (D105).
//!
//! The graph follows llama.cpp b12606, read as text (MIT, see THIRD-PARTY-NOTICES.txt): `tools/mtmd/models/qwen3vl.cpp`,
//! `build_inp_temporal_merge` and `resize_position_embeddings` in `tools/mtmd/mtmd-graph.cpp`, and the vision M-RoPE in
//! `ggml/src/ggml-cpu/ops.cpp`. Everything is f32 (matrix products and attention in `gemm.rs`, norms and GELU from `ops.rs`); CPU only.
//!
//! Input: `w` x `h` RGB bytes, both multiples of `factor = patch * 2`, already resized by the browser. Output: one row
//! per image token, in row-major order of the `(h / factor) x (w / factor)` token grid, each row being
//! `[merger output | DeepStack features of the 1st, 2nd, 3rd marked layer]`, `proj_dim * (1 + n_deepstack)` values.
//! The language model puts the first part in place of the token embedding and adds the other parts after its first
//! layers (`Model::forward_batch_embd`).

use std::path::Path;

use sha2::{Digest, Sha256};

use super::{
    gemm,
    mmproj::{get_u, mat, mat_raw, vec_f32, Linear, Mat, Norm},
    ops::{self, GeluMode},
};
use crate::{
    engine::ChatMsg,
    image::{ChatImage, FitRule},
    native::{
        gguf::{Dtype, Gguf, Value},
        model::ImageSpan,
        quant::dequant_row,
        tokenizer::Tokenizer,
    },
};

pub const PROJECTOR: &str = "qwen3vl_merger";
/// Spatial merge: 2x2 patches become one vector (the only value llama.cpp accepts).
const MERGE: usize = 2;
/// Base of the vision rotary embedding.
const ROPE_THETA: f32 = 10000.0;
/// Upper bound of patches in one image (4096 image tokens, llama.cpp's maximum for this model).
const MAX_PATCHES: usize = 4096 * MERGE * MERGE;
/// llama.cpp's smallest and largest number of image tokens for Qwen3-VL (`set_limit_image_tokens(8, 4096)`).
const MIN_TOKENS: usize = 8;
const MAX_TOKENS: usize = 4096;

#[derive(Debug, Clone)]
pub struct Hp {
    pub patch: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub proj_dim: usize,
    pub eps: f32,
    /// side, in patches, of the stored position table (48 in the 2B file)
    pub pos_side: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

pub struct Layer {
    pub ln1: Norm,
    /// `n_embd` -> `3 * n_embd`, rows `[Q | K | V]`
    pub qkv: Linear,
    pub o: Linear,
    pub ln2: Norm,
    pub up: Linear,
    pub down: Linear,
}

pub struct DeepStack {
    /// vision layer after which the features are taken
    pub layer: usize,
    /// LayerNorm over the `4 * n_embd` values of one 2x2 block
    pub norm: Norm,
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct QwenMmproj {
    pub gguf: Gguf,
    pub hp: Hp,
    /// the two temporal convolutions summed (a still image feeds the same frame to both), `n_embd x 3*patch*patch`,
    /// columns ordered (channel, y, x), as f32 little-endian bytes
    pub patch_w: Vec<u8>,
    pub patch_b: Vec<f32>,
    /// `pos_side * pos_side x n_embd`
    pub pos: Vec<f32>,
    pub layers: Vec<Layer>,
    pub deepstack: Vec<DeepStack>,
    pub post_ln: Norm,
    pub mm0: Linear,
    pub mm2: Linear,
}

impl std::fmt::Debug for QwenMmproj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QwenMmproj({:?}, deepstack {})", self.hp, self.deepstack.len())
    }
}

/// Is this GGUF a Qwen3-VL projector?
pub fn is_qwen3vl(g: &Gguf) -> bool {
    g.meta.get("clip.projector_type").and_then(Value::as_str) == Some(PROJECTOR)
}

fn read_hp(g: &Gguf) -> Result<Hp, String> {
    if g.meta.get("general.architecture").and_then(Value::as_str) != Some("clip") {
        return Err("not an mmproj file (general.architecture != clip)".into());
    }
    if g.meta.get("clip.has_vision_encoder").and_then(Value::as_bool) != Some(true) {
        return Err("the mmproj has no vision encoder".into());
    }
    if !is_qwen3vl(g) {
        return Err("not a Qwen3-VL projector".into());
    }
    if g.meta.get("clip.use_gelu").and_then(Value::as_bool) != Some(true) {
        return Err("unsupported activation in the vision tower (only the tanh GELU, clip.use_gelu)".into());
    }
    if g.meta.get("clip.vision.spatial_merge_size").and_then(Value::as_u64).is_some_and(|m| m != MERGE as u64) {
        return Err("unsupported spatial_merge_size (only 2)".into());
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
    let patch = get_u(g, "clip.vision.patch_size")?;
    let image_size = get_u(g, "clip.vision.image_size")?;
    let hp = Hp {
        patch,
        n_embd: get_u(g, "clip.vision.embedding_length")?,
        n_ff: get_u(g, "clip.vision.feed_forward_length")?,
        n_layer: get_u(g, "clip.vision.block_count")?,
        n_head: get_u(g, "clip.vision.attention.head_count")?,
        proj_dim: get_u(g, "clip.vision.projection_dim")?,
        eps: g.f64("clip.vision.attention.layer_norm_epsilon").ok_or("missing metadata: clip.vision.attention.layer_norm_epsilon")? as f32,
        pos_side: image_size.checked_div(patch).unwrap_or(0),
        mean: rgb("clip.vision.image_mean")?,
        std: rgb("clip.vision.image_std")?,
    };
    // limits that avoid absurd allocations and divisions by zero in a malformed file
    let ok = (1..=64).contains(&hp.patch)
        && (1..=8192).contains(&hp.n_embd)
        && (1..=65536).contains(&hp.n_ff)
        && (1..=128).contains(&hp.n_layer)
        && (1..=128).contains(&hp.n_head)
        && hp.n_embd % hp.n_head == 0
        && (hp.n_embd / hp.n_head) % 4 == 0
        && (1..=16384).contains(&hp.proj_dim)
        && image_size <= 4096
        && image_size % hp.patch == 0
        && (2..=256).contains(&hp.pos_side)
        && hp.eps > 0.0
        && hp.std.iter().all(|s| *s > 0.0);
    if !ok {
        return Err("invalid or out-of-range vision hyperparameters".into());
    }
    Ok(hp)
}

/// Output size (rows) of a 2D matrix tensor, bounded.
fn rows_of(g: &Gguf, name: &str) -> Result<usize, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor in the mmproj: {name}"))?;
    match info.dims.get(1) {
        Some(&r) if info.dims.len() == 2 && (1..=65536).contains(&r) => Ok(r),
        _ => Err(format!("unexpected shape of {name}: {:?}", info.dims)),
    }
}

fn linear_of(g: &Gguf, prefix: &str, rows: usize, cols: usize) -> Result<Linear, String> {
    Ok(Linear { w: mat(g, &format!("{prefix}.weight"), rows, cols)?, b: Some(vec_f32(g, &format!("{prefix}.bias"), rows)?) })
}

fn norm_of(g: &Gguf, prefix: &str, n: usize) -> Result<Norm, String> {
    Ok(Norm { w: vec_f32(g, &format!("{prefix}.weight"), n)?, b: vec_f32(g, &format!("{prefix}.bias"), n)? })
}

impl QwenMmproj {
    pub fn open(path: &Path) -> Result<QwenMmproj, String> {
        QwenMmproj::from_gguf(Gguf::open_weights(path)?)
    }

    pub fn from_gguf(g: Gguf) -> Result<QwenMmproj, String> {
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
        let pos = vec_f32(&g, "v.position_embd.weight", hp.pos_side * hp.pos_side * n)?;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("v.blk.{il}.{s}");
            layers.push(Layer {
                ln1: norm_of(&g, &t("ln1"), n)?,
                qkv: linear_of(&g, &t("attn_qkv"), 3 * n, n)?,
                o: linear_of(&g, &t("attn_out"), n, n)?,
                ln2: norm_of(&g, &t("ln2"), n)?,
                up: linear_of(&g, &t("ffn_up"), ff, n)?,
                down: linear_of(&g, &t("ffn_down"), n, ff)?,
            });
        }

        let flags: Vec<bool> = match g.meta.get("clip.vision.is_deepstack_layers") {
            None => vec![false; hp.n_layer],
            Some(v) => {
                let a = v.as_arr().ok_or("clip.vision.is_deepstack_layers is not a list")?;
                if a.len() != hp.n_layer {
                    return Err("clip.vision.is_deepstack_layers does not have one entry per layer".into());
                }
                a.iter().map(|x| x.as_bool().ok_or_else(|| "clip.vision.is_deepstack_layers is not a list of booleans".to_string())).collect::<Result<_, _>>()?
            }
        };
        let wide = n * MERGE * MERGE;
        let mut deepstack = Vec::new();
        for (il, _) in flags.iter().enumerate().filter(|(_, &f)| f) {
            let t = |s: &str| format!("v.deepstack.{il}.{s}");
            let hidden = rows_of(&g, &t("fc1.weight"))?;
            deepstack.push(DeepStack { layer: il, norm: norm_of(&g, &t("norm"), wide)?, fc1: linear_of(&g, &t("fc1"), hidden, wide)?, fc2: linear_of(&g, &t("fc2"), hp.proj_dim, hidden)? });
        }
        // every DeepStack tensor in the file must belong to a marked layer, or features would be silently left out
        if g.tensors.keys().filter(|k| k.starts_with("v.deepstack.") && k.ends_with(".fc1.weight")).count() != deepstack.len() {
            return Err("the DeepStack tensors do not match clip.vision.is_deepstack_layers".into());
        }

        let post_ln = norm_of(&g, "v.post_ln", n)?;
        let hidden = rows_of(&g, "mm.0.weight")?;
        let mm0 = linear_of(&g, "mm.0", hidden, wide)?;
        let mm2 = linear_of(&g, "mm.2", hp.proj_dim, hidden)?;
        Ok(QwenMmproj { gguf: g, hp, patch_w, patch_b, pos, layers, deepstack, post_ln, mm0, mm2 })
    }

    pub fn bytes(&self, m: &Mat) -> &[u8] {
        let (be, bb) = m.dtype.block();
        &self.gguf.mmap[m.off..m.off + m.rows * (m.cols / be * bb)]
    }

    /// Side in pixels of the square that becomes one image token.
    pub fn factor(&self) -> usize {
        self.hp.patch * MERGE
    }

    /// Values per image token: the merger output plus one part per DeepStack layer.
    pub fn out_dim(&self) -> usize {
        self.hp.proj_dim * (1 + self.deepstack.len())
    }

    /// The size rule the engine advertises for a context of `ctx` tokens on `threads` threads. An image takes at most
    /// half of the context; up to 4 threads the cap is 1024 tokens (about one megapixel), else 2048, because the tower
    /// is f32 on the CPU. `max_override` (`BURITI_VISION_MAX_TOKENS`) replaces the per-machine cap, not the context one.
    pub fn fit_rule(&self, ctx: usize, threads: usize, max_override: Option<usize>) -> FitRule {
        let cap = max_override.unwrap_or(if threads <= 4 { 1024 } else { 2048 });
        let tokens = cap.min(ctx / 2).clamp(MIN_TOKENS, MAX_TOKENS);
        let area = self.factor() * self.factor();
        FitRule { factor: self.factor(), min_pixels: MIN_TOKENS * area, max_pixels: tokens * area }
    }
}

/// Patch coordinates `(y, x)` in the order the tower processes them: 2x2 blocks in row-major order, and inside each
/// block row-major too (so 4 consecutive patches become one image token).
pub fn merge_order(gw: usize, gh: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(gw * gh);
    for ty in 0..gh / MERGE {
        for tx in 0..gw / MERGE {
            for dy in 0..MERGE {
                for dx in 0..MERGE {
                    out.push((ty * MERGE + dy, tx * MERGE + dx));
                }
            }
        }
    }
    out
}

/// The stored `side` x `side` position table resized to `gw` x `gh` patches, bilinear with aligned corners (ggml
/// `GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS`), one `n`-vector per `(y, x)` in row-major order.
pub fn resize_positions(table: &[f32], side: usize, n: usize, gw: usize, gh: usize) -> Vec<f32> {
    if gw == side && gh == side {
        return table.to_vec();
    }
    let scale = |out: usize, inp: usize| if out > 1 && inp > 1 { (out - 1) as f32 / (inp - 1) as f32 } else { out as f32 / inp as f32 };
    let (sf0, sf1) = (scale(gw, side), scale(gh, side));
    let mut out = vec![0f32; gw * gh * n];
    for i1 in 0..gh {
        let y = i1 as f32 / sf1;
        let y0 = (y.floor() as usize).min(side - 1);
        let y1 = (y.floor() as usize + 1).min(side - 1);
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        for i0 in 0..gw {
            let x = i0 as f32 / sf0;
            let x0 = (x.floor() as usize).min(side - 1);
            let x1 = (x.floor() as usize + 1).min(side - 1);
            let dx = (x - x0 as f32).clamp(0.0, 1.0);
            let at = |yy: usize, xx: usize, c: usize| table[(yy * side + xx) * n + c];
            for c in 0..n {
                out[(i1 * gw + i0) * n + c] = at(y0, x0, c) * (1.0 - dx) * (1.0 - dy) + at(y0, x1, c) * dx * (1.0 - dy) + at(y1, x0, c) * (1.0 - dx) * dy + at(y1, x1, c) * dx * dy;
            }
        }
    }
    out
}

/// `(sin, cos)` of the vision rotary embedding for each patch (in tower order): `d / 2` pairs per patch, the first half
/// of them turned by the row and the second half by the column.
pub(super) fn rope_table(order: &[(usize, usize)], d: usize) -> Vec<(f32, f32)> {
    let (half, quarter) = (d / 2, d / 4);
    let freq: Vec<f32> = (0..quarter).map(|m| ROPE_THETA.powf(-(m as f32) / quarter as f32)).collect();
    let mut out = Vec::with_capacity(order.len() * half);
    for &(y, x) in order {
        for p in [y, x] {
            out.extend(freq.iter().map(|f| (p as f32 * f).sin_cos()));
        }
    }
    out
}

/// Rotates the pairs `(i, i + d/2)` of every head of every patch.
pub(super) fn rotate(v: &mut [f32], table: &[(f32, f32)], d: usize) {
    let half = d / 2;
    let np = table.len() / half;
    let dim = v.len() / np;
    for (token, cs) in v.chunks_mut(dim).zip(table.chunks(half)) {
        for head in token.chunks_mut(d) {
            for (i, &(s, c)) in cs.iter().enumerate() {
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * c - b * s;
                head[i + half] = a * s + b * c;
            }
        }
    }
}

fn lin(m: &QwenMmproj, l: &Linear, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * l.w.rows];
    let (bytes, dtype) = (m.bytes(&l.w), l.w.dtype);
    let (be, bb) = dtype.block();
    let rb = l.w.cols / be * bb;
    gemm::linear(l.w.rows, l.w.cols, |o, row| dequant_row(dtype, &bytes[o * rb..(o + 1) * rb], row), x, n, l.b.as_deref(), &mut out);
    out
}

fn layer_norm(x: &[f32], nm: &Norm, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    ops::layer_norm(x, nm.w.len(), &nm.w, &nm.b, eps, &mut out);
    out
}

/// linear -> tanh GELU -> linear
fn mlp(m: &QwenMmproj, a: &Linear, b: &Linear, x: &[f32], n: usize) -> Vec<f32> {
    let mut h = lin(m, a, x, n);
    ops::gelu(&mut h, GeluMode::Exact);
    lin(m, b, &h, n)
}

/// Runs the tower on one `w` x `h` image (interleaved RGB bytes). `cancel` is checked between layers.
pub fn encode(m: &QwenMmproj, rgb: &[u8], w: usize, h: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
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
    let order = merge_order(gw, gh);

    // 1. patches in tower order; column = (channel, y, x), the order of the convolution weights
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

    // 2. learned positions, resized to this grid and visited in the same order
    let pos = resize_positions(&m.pos, hp.pos_side, n, gw, gh);
    for (xr, &(py, px)) in x.chunks_mut(n).zip(&order) {
        xr.iter_mut().zip(&pos[(py * gw + px) * n..(py * gw + px + 1) * n]).for_each(|(a, b)| *a += b);
    }

    // 3. layers
    let d = n / hp.n_head;
    let table = rope_table(&order, d);
    let scale = 1.0 / (d as f32).sqrt();
    let n_tok = np / (MERGE * MERGE);
    let mut deep: Vec<Vec<f32>> = Vec::with_capacity(m.deepstack.len());
    for (il, l) in m.layers.iter().enumerate() {
        if stop() {
            return Err("cancelled".into());
        }
        let qkv = lin(m, &l.qkv, &layer_norm(&x, &l.ln1, hp.eps), np);
        let (mut q, mut kk, mut v) = (vec![0f32; np * n], vec![0f32; np * n], vec![0f32; np * n]);
        for (t, row) in qkv.chunks(3 * n).enumerate() {
            q[t * n..(t + 1) * n].copy_from_slice(&row[..n]);
            kk[t * n..(t + 1) * n].copy_from_slice(&row[n..2 * n]);
            v[t * n..(t + 1) * n].copy_from_slice(&row[2 * n..]);
        }
        drop(qkv);
        rotate(&mut q, &table, d);
        rotate(&mut kk, &table, d);
        let mut att = vec![0f32; np * n];
        gemm::attention(&q, &kk, &v, np, hp.n_head, d, scale, &mut att);
        let out = lin(m, &l.o, &att, np);
        x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
        let ff = mlp(m, &l.up, &l.down, &layer_norm(&x, &l.ln2, hp.eps), np);
        x.iter_mut().zip(&ff).for_each(|(a, b)| *a += b);
        // DeepStack: the 4 patches of each block together, from the output of this layer
        if let Some(ds) = m.deepstack.iter().find(|ds| ds.layer == il) {
            deep.push(mlp(m, &ds.fc1, &ds.fc2, &layer_norm(&x, &ds.norm, hp.eps), n_tok));
        }
    }

    // 4. final norm, merger, and the DeepStack parts after it
    let normed = layer_norm(&x, &m.post_ln, hp.eps);
    let main = mlp(m, &m.mm0, &m.mm2, &normed, n_tok);
    let pd = hp.proj_dim;
    let mut out = Vec::with_capacity(n_tok * m.out_dim());
    for t in 0..n_tok {
        out.extend_from_slice(&main[t * pd..(t + 1) * pd]);
        for part in &deep {
            out.extend_from_slice(&part[t * pd..(t + 1) * pd]);
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("the vision tower produced non-finite values".into());
    }
    Ok(out)
}

// ------------------------------------------------------------------ prompt

/// The image part of a prompt: where the image vectors go, the token grid (for M-RoPE) and the pixels.
pub struct QwenPrompt {
    /// position in the prompt of each image vector, in order
    pub slots: Vec<usize>,
    /// one entry per image, for the 3D positions of the language model
    pub spans: Vec<ImageSpan>,
    /// identifies the images (content and size) for the KV cache; never 0
    pub key: u64,
    pub images: Vec<ChatImage>,
}

/// 64 bits of the SHA-256 of each image's message, size and pixels, in order.
pub fn image_key(images: &[ChatImage]) -> u64 {
    let mut h = Sha256::new();
    for im in images {
        let (w, ht) = im.size.unwrap_or((0, 0));
        for v in [im.msg, w, ht] {
            h.update((v as u64).to_le_bytes());
        }
        for t in &im.tiles {
            h.update(t);
        }
    }
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap()) | 1
}

/// The token grid of an image (one prepared picture of a user message whose sides are multiples of `factor`), or why it does not fit.
pub(crate) fn grid_of(im: &ChatImage, msgs: &[ChatMsg], factor: usize) -> Result<(usize, usize), String> {
    if msgs.get(im.msg).map(|m| m.role.as_str()) != Some("user") {
        return Err("the image must belong to a user message".into());
    }
    let (w, h) = im.size.ok_or("the image has no size")?;
    if factor == 0 || w == 0 || h == 0 || w % factor != 0 || h % factor != 0 || im.tiles.len() != 1 || Some(im.tiles[0].len()) != w.checked_mul(h).and_then(|a| a.checked_mul(3)) {
        return Err(format!("image of {w}x{h} does not fit this model"));
    }
    Ok((w / factor, h / factor))
}

/// Prompt ids for a chat with images: `<|vision_start|>`, one `<|image_pad|>` per image vector and `<|vision_end|>`,
/// before the text of the message that carries the image.
pub fn build_prompt(tok: &Tokenizer, factor: usize, msgs: &[ChatMsg], images: &[ChatImage]) -> Result<(Vec<u32>, QwenPrompt), String> {
    let slot = tok.image_slot_id().ok_or("this model has no image format")?;
    let mut order: Vec<&ChatImage> = images.iter().collect();
    order.sort_by_key(|im| im.msg);
    let mut grids = Vec::with_capacity(order.len());
    for im in &order {
        grids.push(grid_of(im, msgs, factor)?);
    }
    let clean = super::prompt::mark_messages(msgs, &order);
    let expand = |k: usize| -> Vec<u32> { grids.get(k).and_then(|&(nx, ny)| tok.qwen_vl_image_ids(nx * ny)).unwrap_or_default() };
    let ids = tok.chat_prompt_images(&clean, Some(&expand));
    let slots: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == slot).map(|(i, _)| i).collect();
    let want: usize = grids.iter().map(|&(x, y)| x * y).sum();
    if slots.len() != want {
        return Err(format!("the prompt has {} image positions, expected {want}", slots.len()));
    }
    let mut spans = Vec::with_capacity(grids.len());
    let mut at = 0;
    for &(nx, ny) in &grids {
        let start = slots[at];
        if slots[at + nx * ny - 1] != start + nx * ny - 1 {
            return Err("image positions are not contiguous".into());
        }
        spans.push(ImageSpan { start, nx, ny });
        at += nx * ny;
    }
    let images: Vec<ChatImage> = order.into_iter().cloned().collect();
    Ok((ids, QwenPrompt { slots, spans, key: image_key(&images), images }))
}

impl QwenPrompt {
    /// `slots.len() x mm.out_dim()` values, image by image.
    pub fn embeddings(&self, mm: &QwenMmproj, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(self.slots.len() * mm.out_dim());
        for im in &self.images {
            let (w, h) = im.size.ok_or("the image has no size")?;
            out.extend(encode(mm, &im.tiles[0], w, h, cancel)?);
        }
        if out.len() != self.slots.len() * mm.out_dim() {
            return Err("the tower returned an unexpected number of vectors".into());
        }
        Ok(out)
    }
}
