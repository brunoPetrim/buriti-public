//! The Wan 2.2 video diffusion transformer (TI2V-5B: 30 blocks, dim 3072, 24 heads of 128, FFN 14336), in the own engine.
//!
//! Written from the upstream code (`Wan-Video/Wan2.2`, `wan/modules/model.py`, `wan/textimage2video.py`, read on 2026-12-18)
//! and the header of the community GGUF (QuantStack, Q4_K_M; tensor names, shapes and types in the report). The graph:
//!
//! 1. Patch embedding: Conv3d, kernel = stride = (1,2,2), on the latent `[C=48, F, H, W]` -> tokens in (f, h, w) order.
//! 2. Time: `sinusoidal(256, t)` (cos first, then sin; frequencies `10000^(-i/128)`, float64) -> Linear -> SiLU -> Linear = `e`
//!    `[dim]`; `e0 = Linear(SiLU(e))` -> `[6, dim]`. For TI2V the timestep is PER TOKEN (the conditioned first frame has t = 0);
//!    here the distinct values are computed once (`groups`) and each token points at its group, so the 2 GB a naive
//!    `[tokens, 6, dim]` tensor would need is never built.
//! 3. Text: `context [L, 4096]` zero-padded to 512 rows, then Linear -> GELU(tanh) -> Linear. The padded rows are NOT masked in
//!    the cross-attention (upstream passes no lengths), they go through the key/value projections and their biases.
//! 4. Block (`modulation [6, dim]` is ADDED to `e0`, then chunked: shift_sa, scale_sa, gate_sa, shift_ffn, scale_ffn, gate_ffn):
//!    `x += gate_sa * SelfAttn(LN(x) * (1 + scale_sa) + shift_sa)`; `x += CrossAttn(norm3(x), text)` (norm3 is an affine
//!    LayerNorm, no gate, no modulation); `x += gate_ffn * FFN(LN(x) * (1 + scale_ffn) + shift_ffn)`. LN1/LN2 are non-affine,
//!    eps 1e-6. Self-attention: q, k, v Linear with bias; RMS norm over the WHOLE dim (not per head) on q and k; 3D RoPE on q,
//!    k; full bidirectional attention; `o`. FFN: Linear -> GELU(tanh) -> Linear.
//! 5. Head: `(shift, scale) = head.modulation [2, dim] + e`; `Linear(LN(x) * (1 + scale) + shift)` to `1*2*2*out_dim` values
//!    per token, unpatchified with `fhwpqrc -> cfphqwr`.
//!
//! Activations are f32 everywhere; the matrices stay quantised in the mapped GGUF. Attention is tiled (`wan_attn`), the FFN
//! runs in chunks of 1024 tokens, so the peak memory is about 5 token-sized buffers (see `memory_estimate`).

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use rayon::prelude::*;

use super::wan_attn;
use super::wan_rope::Rope;
use super::wan_weights::{cancelled, linear, plant, TView, WanStore};

// ---------------------------------------------------------------------------------------------------------------------
// configuration

#[derive(Clone, Debug, PartialEq)]
pub struct WanConfig {
    pub dim: usize,
    pub ffn_dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub freq_dim: usize,
    pub text_dim: usize,
    pub text_len: usize,
    pub patch: [usize; 3],
    pub eps: f32,
}

impl WanConfig {
    /// Wan 2.2 TI2V-5B (upstream `wan_ti2v_5B.py`).
    pub fn ti2v_5b() -> WanConfig {
        WanConfig { dim: 3072, ffn_dim: 14336, heads: 24, layers: 30, in_dim: 48, out_dim: 48, freq_dim: 256, text_dim: 4096, text_len: 512, patch: [1, 2, 2], eps: 1e-6 }
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.heads.max(1)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.heads == 0 || self.dim % self.heads != 0 {
            return Err(format!("config: dim {} is not divisible by {} heads", self.dim, self.heads));
        }
        let hd = self.head_dim();
        if hd < 6 || hd % 2 != 0 {
            return Err(format!("config: head dimension {hd} must be even and at least 6"));
        }
        if self.patch != [1, 2, 2] {
            return Err(format!("config: patch size {:?} is not supported (only 1x2x2)", self.patch));
        }
        if self.layers == 0 || self.ffn_dim == 0 || self.in_dim == 0 || self.out_dim == 0 || self.text_dim == 0 || self.text_len == 0 {
            return Err("config: a size is zero".into());
        }
        if self.freq_dim == 0 || self.freq_dim % 2 != 0 {
            return Err("config: the frequency dimension must be even".into());
        }
        Ok(())
    }

    /// Reads the sizes off the tensor shapes (the GGUF of the community carries no config). `head_dim` is 128 for every Wan 2.x.
    pub fn infer(st: &WanStore, head_dim: usize) -> Result<WanConfig, String> {
        let pe = st.get("patch_embedding.weight")?;
        if pe.shape.len() != 5 {
            return Err(format!("patch_embedding.weight has shape {:?}, expected [dim, in, kt, kh, kw]", pe.shape));
        }
        let dim = pe.shape[0];
        let patch = [pe.shape[2], pe.shape[3], pe.shape[4]];
        let mut layers = 0;
        while st.has(&format!("blocks.{layers}.modulation")) {
            layers += 1;
        }
        let dim_of = |name: &str, i: usize| -> Result<usize, String> { st.get(name)?.shape.get(i).copied().ok_or_else(|| format!("{name}: too few dimensions")) };
        let ffn_dim = dim_of("blocks.0.ffn.0.weight", 0)?;
        let text_dim = dim_of("text_embedding.0.weight", 1)?;
        let freq_dim = dim_of("time_embedding.0.weight", 1)?;
        let po = dim_of("head.head.weight", 0)?;
        let pp: usize = patch.iter().product();
        if pp == 0 || po % pp != 0 {
            return Err("head.head.weight does not match the patch size".into());
        }
        if head_dim == 0 || dim % head_dim != 0 {
            return Err(format!("dim {dim} is not divisible by the head dimension {head_dim}"));
        }
        let cfg = WanConfig { dim, ffn_dim, heads: dim / head_dim, layers, in_dim: pe.shape[1], out_dim: po / pp, freq_dim, text_dim, text_len: 512, patch, eps: 1e-6 };
        cfg.validate()?;
        Ok(cfg)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// weights

struct Lin<'a> {
    w: TView<'a>,
    b: Vec<f32>,
}

impl<'a> Lin<'a> {
    fn load(st: &WanStore<'a>, prefix: &str, outn: usize, inn: usize) -> Result<Lin<'a>, String> {
        let w = st.expect(&format!("{prefix}.weight"), &[outn, inn])?.clone();
        w.row_bytes().map_err(|e| format!("{prefix}.weight: {e}"))?;
        let b = load_vec(st, &format!("{prefix}.bias"), &[outn])?;
        Ok(Lin { w, b })
    }

    fn run(&self, x: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let mut o = vec![0f32; t * self.w.shape[0]];
        linear(x, t, &self.w, Some(&self.b), &mut o)?;
        Ok(o)
    }
}

fn load_vec(st: &WanStore, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    st.expect(name, shape)?.to_f32().map_err(|e| format!("{name}: {e}"))
}

struct Block<'a> {
    modulation: Vec<f32>,
    sq: Lin<'a>,
    sk: Lin<'a>,
    sv: Lin<'a>,
    so: Lin<'a>,
    snq: Vec<f32>,
    snk: Vec<f32>,
    cq: Lin<'a>,
    ck: Lin<'a>,
    cv: Lin<'a>,
    co: Lin<'a>,
    cnq: Vec<f32>,
    cnk: Vec<f32>,
    n3w: Vec<f32>,
    n3b: Vec<f32>,
    f0: Lin<'a>,
    f2: Lin<'a>,
}

pub struct WanDit<'a> {
    pub cfg: WanConfig,
    patch_w: TView<'a>,
    patch_b: Vec<f32>,
    text0: Lin<'a>,
    text2: Lin<'a>,
    time0: Lin<'a>,
    time2: Lin<'a>,
    proj: Lin<'a>,
    blocks: Vec<Block<'a>>,
    head: Lin<'a>,
    head_mod: Vec<f32>,
}

impl<'a> WanDit<'a> {
    /// Loads and validates every tensor against `cfg`; a missing tensor or a wrong shape is an error that names the tensor.
    pub fn load(st: &WanStore<'a>, cfg: WanConfig) -> Result<WanDit<'a>, String> {
        cfg.validate()?;
        let (d, f) = (cfg.dim, cfg.ffn_dim);
        let pe = st.expect("patch_embedding.weight", &[d, cfg.in_dim, 1, 2, 2])?;
        if !matches!(pe.dtype, crate::native::gguf::Dtype::F32 | crate::native::gguf::Dtype::F16 | crate::native::gguf::Dtype::BF16) {
            return Err("patch_embedding.weight must be stored as F32, F16 or BF16".into());
        }
        let patch_w = pe.reshaped(&[d, cfg.in_dim * 4])?;
        let patch_b = load_vec(st, "patch_embedding.bias", &[d])?;
        let text0 = Lin::load(st, "text_embedding.0", d, cfg.text_dim)?;
        let text2 = Lin::load(st, "text_embedding.2", d, d)?;
        let time0 = Lin::load(st, "time_embedding.0", d, cfg.freq_dim)?;
        let time2 = Lin::load(st, "time_embedding.2", d, d)?;
        let proj = Lin::load(st, "time_projection.1", 6 * d, d)?;
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("blocks.{i}");
            blocks.push(Block {
                modulation: load_vec(st, &format!("{p}.modulation"), &[1, 6, d])?,
                sq: Lin::load(st, &format!("{p}.self_attn.q"), d, d)?,
                sk: Lin::load(st, &format!("{p}.self_attn.k"), d, d)?,
                sv: Lin::load(st, &format!("{p}.self_attn.v"), d, d)?,
                so: Lin::load(st, &format!("{p}.self_attn.o"), d, d)?,
                snq: load_vec(st, &format!("{p}.self_attn.norm_q.weight"), &[d])?,
                snk: load_vec(st, &format!("{p}.self_attn.norm_k.weight"), &[d])?,
                cq: Lin::load(st, &format!("{p}.cross_attn.q"), d, d)?,
                ck: Lin::load(st, &format!("{p}.cross_attn.k"), d, d)?,
                cv: Lin::load(st, &format!("{p}.cross_attn.v"), d, d)?,
                co: Lin::load(st, &format!("{p}.cross_attn.o"), d, d)?,
                cnq: load_vec(st, &format!("{p}.cross_attn.norm_q.weight"), &[d])?,
                cnk: load_vec(st, &format!("{p}.cross_attn.norm_k.weight"), &[d])?,
                n3w: load_vec(st, &format!("{p}.norm3.weight"), &[d])?,
                n3b: load_vec(st, &format!("{p}.norm3.bias"), &[d])?,
                f0: Lin::load(st, &format!("{p}.ffn.0"), f, d)?,
                f2: Lin::load(st, &format!("{p}.ffn.2"), d, f)?,
            });
        }
        let head = Lin::load(st, "head.head", 4 * cfg.out_dim, d)?;
        let head_mod = load_vec(st, "head.modulation", &[1, 2, d])?;
        Ok(WanDit { cfg, patch_w, patch_b, text0, text2, time0, time2, proj, blocks, head, head_mod })
    }

    // -----------------------------------------------------------------------------------------------------------------
    // text

    /// Embeds the text encoder output `[len, text_dim]` and projects the cross-attention keys and values of every block once
    /// (they do not change between steps or between the cond and uncond passes of different latents): reuse the result.
    pub fn prepare_context(&self, ctx: &[f32], len: usize) -> Result<WanContext, String> {
        let c = &self.cfg;
        if len == 0 || len > c.text_len {
            return Err(format!("context: {len} tokens, between 1 and {} expected", c.text_len));
        }
        if ctx.len() != len * c.text_dim {
            return Err(format!("context: {} values, expected {len} x {}", ctx.len(), c.text_dim));
        }
        if ctx.iter().any(|v| !v.is_finite()) {
            return Err("context: the text features contain a NaN or infinity".into());
        }
        // upstream pads the raw features with zeros to `text_len` BEFORE the text embedding
        let rows = if plant(16) { len } else { c.text_len };
        let mut padded = vec![0f32; rows * c.text_dim];
        padded[..ctx.len()].copy_from_slice(ctx);
        let mut h = self.text0.run(&padded, rows)?;
        drop(padded);
        gelu_tanh(&mut h);
        let e = self.text2.run(&h, rows)?;
        drop(h);
        let mut ks = Vec::with_capacity(c.layers);
        let mut vs = Vec::with_capacity(c.layers);
        for b in &self.blocks {
            let mut k = b.ck.run(&e, rows)?;
            rms_norm(&mut k, c.dim, c.eps, &b.cnk);
            ks.push(k);
            vs.push(b.cv.run(&e, rows)?);
        }
        Ok(WanContext { real_len: len, rows, k: ks, v: vs })
    }

    // -----------------------------------------------------------------------------------------------------------------
    // forward, in pieces so a caller can show progress and cancel between layers

    /// Patch embedding and time embedding. `x` is `[C, F, H, W]` (row-major), `t` the timestep of every token (`F * H/2 * W/2`
    /// values in token order) or one value for all of them.
    pub fn begin(&self, x: &[f32], dims: [usize; 4], t: &[f32]) -> Result<WanState, String> {
        let c = &self.cfg;
        let [ch, f, h, w] = dims;
        if ch != c.in_dim {
            return Err(format!("latent has {ch} channels, the model takes {}", c.in_dim));
        }
        if f == 0 || h == 0 || w == 0 || h % 2 != 0 || w % 2 != 0 {
            return Err(format!("latent grid {f}x{h}x{w}: height and width must be even and nothing may be zero"));
        }
        if x.len() != ch * f * h * w {
            return Err(format!("latent has {} values, expected {}", x.len(), ch * f * h * w));
        }
        let (hp, wp) = (h / 2, w / 2);
        let n = f * hp * wp;
        if t.len() != n && t.len() != 1 {
            return Err(format!("timesteps: {} values for {n} tokens (or exactly one)", t.len()));
        }
        if t.iter().any(|v| !v.is_finite()) {
            return Err("timesteps must be finite".into());
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("the latent contains a NaN or infinity".into());
        }
        let kdim = ch * 4;
        let mut pm = vec![0f32; n * kdim];
        pm.par_chunks_mut(kdim).enumerate().for_each(|(tok, row)| {
            let (ff, hh, ww) = (tok / (hp * wp), (tok / wp) % hp, tok % wp);
            for cc in 0..ch {
                for q in 0..2 {
                    for r in 0..2 {
                        let col = if plant(10) { cc * 4 + r * 2 + q } else { cc * 4 + q * 2 + r };
                        row[col] = x[((cc * f + ff) * h + hh * 2 + q) * w + ww * 2 + r];
                    }
                }
            }
        });
        let mut tokens = vec![0f32; n * c.dim];
        linear(&pm, n, &self.patch_w, Some(&self.patch_b), &mut tokens)?;
        drop(pm);
        // distinct timesteps
        let mut grp = Vec::with_capacity(n);
        let mut tvals: Vec<f32> = Vec::new();
        let mut idx: HashMap<u32, u32> = HashMap::new();
        for i in 0..n {
            let tv = if plant(13) || t.len() == 1 { t[0] } else { t[i] };
            let g = match idx.get(&tv.to_bits()) {
                Some(g) => *g,
                None => {
                    tvals.push(tv);
                    idx.insert(tv.to_bits(), (tvals.len() - 1) as u32);
                    (tvals.len() - 1) as u32
                }
            };
            grp.push(g);
        }
        if tvals.len() > 4096 {
            return Err("timesteps: more than 4096 distinct values".into());
        }
        let g = tvals.len();
        let fd = c.freq_dim;
        let mut sin = vec![0f32; g * fd];
        for (i, tv) in tvals.iter().enumerate() {
            sin[i * fd..(i + 1) * fd].copy_from_slice(&sinusoid(*tv, fd));
        }
        let mut e = self.time0.run(&sin, g)?;
        silu(&mut e);
        let e = self.time2.run(&e, g)?;
        let mut s = e.clone();
        silu(&mut s);
        let e0 = self.proj.run(&s, g)?;
        let rope = Rope::new(c.head_dim(), [f, hp, wp])?;
        Ok(WanState { tokens, n, grid: [f, hp, wp], grp, e, e0, groups: g, rope, next_layer: 0 })
    }

    /// Runs the next block. Checks `cancel` before the block, between attention tiles and between FFN chunks.
    pub fn run_layer(&self, st: &mut WanState, ctx: &WanContext, cancel: &AtomicBool) -> Result<(), String> {
        let c = &self.cfg;
        let li = st.next_layer;
        if li >= c.layers {
            return Err("all layers already ran".into());
        }
        if ctx.k.len() != c.layers || ctx.v.len() != c.layers {
            return Err("the context was prepared for another model".into());
        }
        if cancelled(cancel) {
            return Err("cancelled".into());
        }
        let blk = &self.blocks[li];
        let (d, n, heads, eps) = (c.dim, st.n, c.heads, c.eps);
        let dh = c.head_dim();
        let groups = st.e0.len() / (6 * d);
        // modulation of this block per group: [group][6][dim]
        let mut mods = vec![0f32; groups * 6 * d];
        for g in 0..groups {
            for j in 0..6 * d {
                mods[g * 6 * d + j] = blk.modulation[j] + st.e0[g * 6 * d + j];
            }
        }
        // --- self-attention
        let (si, ci, gi) = if plant(1) { (1, 0, 2) } else { (0, 1, 2) };
        let mut xm = vec![0f32; n * d];
        ln_modulate(&st.tokens, &mut xm, d, eps, &st.grp, &mods, 6, si, ci);
        {
            let mut q = blk.sq.run(&xm, n)?;
            let mut k = blk.sk.run(&xm, n)?;
            let v = blk.sv.run(&xm, n)?;
            rms_norm(&mut q, d, eps, &blk.snq);
            if !plant(12) {
                rms_norm(&mut k, d, eps, &blk.snk);
            }
            st.rope.apply(&mut q, heads)?;
            st.rope.apply(&mut k, heads)?;
            wan_attn::attention(&q, &k, &v, n, n, heads, dh, &mut xm, cancel)?;
        }
        let y = blk.so.run(&xm, n)?;
        add_gated(&mut st.tokens, &y, d, &st.grp, &mods, 6, gi);
        drop(y);
        // --- cross-attention to the text (no gate, no modulation, no mask)
        ln_affine(&st.tokens, &mut xm, d, eps, &blk.n3w, &blk.n3b);
        {
            let mut q = blk.cq.run(&xm, n)?;
            rms_norm(&mut q, d, eps, &blk.cnq);
            let nk = if plant(3) { ctx.real_len } else { ctx.rows };
            wan_attn::attention(&q, &ctx.k[li][..nk * d], &ctx.v[li][..nk * d], n, nk, heads, dh, &mut xm, cancel)?;
        }
        let y = blk.co.run(&xm, n)?;
        for (a, b) in st.tokens.iter_mut().zip(y.iter()) {
            *a += *b;
        }
        drop(y);
        drop(xm);
        // --- feed-forward, in chunks of tokens
        let (sf, cf, gf) = (3, 4, if plant(6) { 2 } else { 5 });
        const CH: usize = 1024;
        let mut t0 = 0;
        while t0 < n {
            let t1 = (t0 + CH).min(n);
            let rows = t1 - t0;
            let mut xc = vec![0f32; rows * d];
            ln_modulate(&st.tokens[t0 * d..t1 * d], &mut xc, d, eps, &st.grp[t0..t1], &mods, 6, sf, cf);
            let mut hbuf = blk.f0.run(&xc, rows)?;
            gelu_tanh(&mut hbuf);
            let y = blk.f2.run(&hbuf, rows)?;
            add_gated(&mut st.tokens[t0 * d..t1 * d], &y, d, &st.grp[t0..t1], &mods, 6, gf);
            t0 = t1;
            if cancelled(cancel) {
                return Err("cancelled".into());
            }
        }
        st.next_layer += 1;
        Ok(())
    }

    /// Head and unpatchify: the velocity `[out_dim, F, H, W]`.
    pub fn finish(&self, st: WanState) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        if st.next_layer != c.layers {
            return Err(format!("finish after {} of {} layers", st.next_layer, c.layers));
        }
        let (d, n) = (c.dim, st.n);
        let g = st.e.len() / d;
        let (si, ci) = if plant(5) { (1, 0) } else { (0, 1) };
        let mut hm = vec![0f32; g * 2 * d];
        for gi in 0..g {
            for j in 0..d {
                hm[gi * 2 * d + j] = self.head_mod[j] + st.e[gi * d + j];
                hm[gi * 2 * d + d + j] = self.head_mod[d + j] + st.e[gi * d + j];
            }
        }
        let mut xm = vec![0f32; n * d];
        ln_modulate(&st.tokens, &mut xm, d, c.eps, &st.grp, &hm, 2, si, ci);
        let po = 4 * c.out_dim;
        let mut ho = vec![0f32; n * po];
        linear(&xm, n, &self.head.w, Some(&self.head.b), &mut ho)?;
        drop(xm);
        let [f, hp, wp] = st.grid;
        let (hh_full, ww_full) = (hp * 2, wp * 2);
        let mut out = vec![0f32; c.out_dim * f * hh_full * ww_full];
        for tok in 0..n {
            let (ff, hh, ww) = (tok / (hp * wp), (tok / wp) % hp, tok % wp);
            for q in 0..2 {
                for r in 0..2 {
                    let pq = if plant(4) { r * 2 + q } else { q * 2 + r };
                    for ch in 0..c.out_dim {
                        out[((ch * f + ff) * hh_full + hh * 2 + q) * ww_full + ww * 2 + r] = ho[tok * po + pq * c.out_dim + ch];
                    }
                }
            }
        }
        Ok(out)
    }

    /// The whole forward pass. `progress(done_layers, total_layers)` is called before the first block and after each one.
    pub fn forward(&self, x: &[f32], dims: [usize; 4], t: &[f32], ctx: &WanContext, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Vec<f32>, String> {
        let mut st = self.begin(x, dims, t)?;
        let total = self.cfg.layers;
        progress(0, total);
        for _ in 0..total {
            self.run_layer(&mut st, ctx, cancel)?;
            progress(st.next_layer, total);
        }
        self.finish(st)
    }
}

/// Text keys and values of every block for one prompt (see `prepare_context`).
pub struct WanContext {
    real_len: usize,
    /// rows after padding (512 for the real model)
    rows: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl WanContext {
    pub fn bytes(&self) -> usize {
        (self.k.iter().map(|v| v.len()).sum::<usize>() + self.v.iter().map(|v| v.len()).sum::<usize>()) * 4
    }
}

/// The running state between layers: the token matrix and the time embeddings.
pub struct WanState {
    tokens: Vec<f32>,
    n: usize,
    /// (frames, height tokens, width tokens)
    grid: [usize; 3],
    grp: Vec<u32>,
    /// time embedding per group `[groups, dim]` (the head uses it)
    e: Vec<f32>,
    /// time projection per group `[groups, 6, dim]`
    e0: Vec<f32>,
    groups: usize,
    rope: Rope,
    next_layer: usize,
}

impl WanState {
    pub fn layers_done(&self) -> usize {
        self.next_layer
    }
    pub fn tokens(&self) -> usize {
        self.n
    }
    pub fn groups(&self) -> usize {
        self.groups
    }
}

/// Timestep of every token for text-to-video (`conditioned_frames = 0`) and image-to-video (`conditioned_frames = 1`: the
/// first latent frame is clean, its tokens get 0, the others `t`), the vector upstream builds as
/// `(mask2[0][0][:, ::2, ::2] * t).flatten()`. `h`, `w` are the LATENT height and width.
pub fn token_timesteps(t: f32, f: usize, h: usize, w: usize, conditioned_frames: usize) -> Vec<f32> {
    let per = (h / 2) * (w / 2);
    let mut v = vec![t; f * per];
    for x in v.iter_mut().take(conditioned_frames.min(f) * per) {
        *x = 0.0;
    }
    v
}

// ---------------------------------------------------------------------------------------------------------------------
// memory

#[derive(Clone, Debug)]
pub struct MemEstimate {
    /// the quantised weights (what the mapping must keep resident while it runs)
    pub weights: u64,
    /// five `tokens x dim` f32 buffers alive at the self-attention, plus the chunked FFN and the attention tiles
    pub activations: u64,
    /// the cross-attention keys and values of one prompt (`prepare_context`)
    pub context_per_prompt: u64,
    pub total_one_prompt: u64,
    pub total_cfg_two_prompts: u64,
}

/// Peak memory of a forward pass over `n_tokens` tokens, by arithmetic (the report derives the 5B numbers from it).
pub fn memory_estimate(cfg: &WanConfig, n_tokens: usize, weight_bytes: u64, threads: usize) -> MemEstimate {
    let (n, d) = (n_tokens as u64, cfg.dim as u64);
    let token_buf = n * d * 4;
    let ffn_chunk = 1024u64 * (cfg.ffn_dim as u64 + 2 * d) * 4;
    let tiles = threads as u64 * wan_attn::scratch_bytes_per_thread(cfg.head_dim()) as u64;
    let panel = threads as u64 * (cfg.ffn_dim.max(cfg.text_dim) as u64) * 64 * 4;
    let activations = 5 * token_buf + ffn_chunk + tiles + panel;
    let context = cfg.layers as u64 * 2 * cfg.text_len as u64 * d * 4;
    MemEstimate { weights: weight_bytes, activations, context_per_prompt: context, total_one_prompt: weight_bytes + activations + context, total_cfg_two_prompts: weight_bytes + activations + 2 * context }
}

// ---------------------------------------------------------------------------------------------------------------------
// row operations

/// `[cos(t * 10000^(-i/half)) ..., sin(...) ...]`, float64 as upstream.
pub fn sinusoid(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut v = vec![0f32; dim];
    for i in 0..half {
        let ang = t as f64 * 10000f64.powf(-(i as f64) / half as f64);
        let (a, b) = if plant(11) { (ang.sin(), ang.cos()) } else { (ang.cos(), ang.sin()) };
        v[i] = a as f32;
        v[half + i] = b as f32;
    }
    v
}

fn silu(x: &mut [f32]) {
    x.par_chunks_mut(1 << 14).for_each(|c| {
        for v in c.iter_mut() {
            *v /= 1.0 + (-*v).exp();
        }
    });
}

fn gelu_tanh(x: &mut [f32]) {
    x.par_chunks_mut(1 << 14).for_each(|c| {
        for v in c.iter_mut() {
            let u = *v;
            *v = 0.5 * u * (1.0 + (0.797_884_56_f32 * (u + 0.044715 * u * u * u)).tanh());
        }
    });
}

/// `x * rsqrt(mean(x^2) + eps) * w` over the whole row of `dim` (upstream `WanRMSNorm`, applied BEFORE the head split).
fn rms_norm(x: &mut [f32], dim: usize, eps: f32, w: &[f32]) {
    x.par_chunks_mut(dim).for_each(|row| {
        let mut s = 0f64;
        for v in row.iter() {
            s += (*v as f64) * (*v as f64);
        }
        let inv = 1.0 / (s / dim as f64 + eps as f64).sqrt();
        for (v, wi) in row.iter_mut().zip(w.iter()) {
            *v = (*v as f64 * inv) as f32 * *wi;
        }
    });
}

fn ln_stats(row: &[f32], eps: f32) -> (f64, f64) {
    let dim = row.len() as f64;
    let mean = row.iter().map(|v| *v as f64).sum::<f64>() / dim;
    let var = row.iter().map(|v| (*v as f64 - mean) * (*v as f64 - mean)).sum::<f64>() / dim;
    (mean, 1.0 / (var + eps as f64).sqrt())
}

/// `out = LN(x) * (1 + scale) + shift` where `shift`/`scale` come from the token's group in `mods [groups][nmod][dim]`
/// (`si` and `ci` are the chunk indexes of shift and scale).
#[allow(clippy::too_many_arguments)]
fn ln_modulate(x: &[f32], out: &mut [f32], dim: usize, eps: f32, grp: &[u32], mods: &[f32], nmod: usize, si: usize, ci: usize) {
    out.par_chunks_mut(dim).enumerate().for_each(|(i, orow)| {
        let xr = &x[i * dim..(i + 1) * dim];
        let g = grp[i] as usize;
        let shift = &mods[(g * nmod + si) * dim..(g * nmod + si + 1) * dim];
        let scale = &mods[(g * nmod + ci) * dim..(g * nmod + ci + 1) * dim];
        let (mean, inv) = ln_stats(xr, eps);
        for j in 0..dim {
            let nrm = ((xr[j] as f64 - mean) * inv) as f32;
            orow[j] = nrm * (1.0 + scale[j]) + shift[j];
        }
    });
}

/// Affine LayerNorm (`norm3`).
fn ln_affine(x: &[f32], out: &mut [f32], dim: usize, eps: f32, w: &[f32], b: &[f32]) {
    out.par_chunks_mut(dim).enumerate().for_each(|(i, orow)| {
        let xr = &x[i * dim..(i + 1) * dim];
        let (mean, inv) = ln_stats(xr, eps);
        for j in 0..dim {
            orow[j] = ((xr[j] as f64 - mean) * inv) as f32 * w[j] + b[j];
        }
    });
}

/// `x += y * gate` with the gate of the token's group (chunk `gi`).
fn add_gated(x: &mut [f32], y: &[f32], dim: usize, grp: &[u32], mods: &[f32], nmod: usize, gi: usize) {
    x.par_chunks_mut(dim).enumerate().for_each(|(i, xr)| {
        let g = grp[i] as usize;
        let gate = &mods[(g * nmod + gi) * dim..(g * nmod + gi + 1) * dim];
        let yr = &y[i * dim..(i + 1) * dim];
        for j in 0..dim {
            xr[j] += yr[j] * gate[j];
        }
    });
}

#[cfg(test)]
#[path = "wan_dit_tests.rs"]
mod tests;
