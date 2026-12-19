//! Wan 2.2 TI2V-5B video VAE (z = 48, stride 4 x 16 x 16) in the own engine, CPU, f32.
//!
//! Source of truth: the upstream file `wan/modules/vae2_2.py` of Wan-Video/Wan2.2 (read as plain text on 2026-12-18) and the
//! header of the community `Wan2.2_VAE.safetensors` (196 tensors, all F16, 704,688,668 parameters; names and shapes are
//! listed by `tensor_manifest` and checked by a test against that header). Nothing here ran on a real file: the tests use
//! a tiny synthetic VAE with the same block structure and an independent f64 reference written in the test file.
//!
//! What the upstream code does, and how this file reproduces it:
//! * Every convolution of the video path is a `CausalConv3d`: zero padding on the PAST side of time only (2 frames for a
//!   kernel of 3), same padding in space. The upstream decoder runs ONE latent frame at a time and keeps the last 2 input
//!   frames of every such convolution (`feat_cache`). A cache that starts empty is the same as 2 zero frames, so here the cache
//!   of a convolution is "the last 2 input frames, zeros at the start" (`Slot::Fr`), and a chunk of any length gives the same
//!   result as one long stream. That is what makes a streaming decode equal to a full decode (tested).
//! * `upsample3d` (decoder, two stages): the FIRST call of the stream (the first latent frame) does NOT run the time
//!   convolution and does not double the frames (`Slot::Rep`; the frame is not remembered either). Every later call runs the
//!   (3,1,1) convolution with zero history (`Rep` counts as zero history) and cache, producing 2 channels groups that are
//!   interleaved into time: output channel `k*c + ch` of the convolution becomes frame `2*t + k`. The shortcut `DupUp3D` of
//!   the first latent frame drops its first `factor_t - 1` frames. So `T` latent frames give `4 * (T - 1) + 1` frames.
//! * `downsample3d` (encoder): the first call stores the frame and returns it unchanged; later calls convolve
//!   `[stored last frame, x...]` with kernel 3, stride 2 and no padding, and store the last frame of `x`.
//! * Latent normalisation: `scale = [mean, 1/std]`. Decode: `z / (1/std) + mean`; encode: `(mu - mean) * (1/std)`. The
//!   decode output is clamped to [-1, 1]. Only `mu` of the encoder is used (no sampling).
//! * Patchify 2 (3 -> 12 channels): channel `(c * 2 + r) * 2 + q` holds pixel `(2 * y + q, 2 * x + r)` (q goes with the row).
//!
//! SPATIAL TILING. The decoder runs in two parts. Part one (`conv2`, `decoder.conv1`, the middle block with its
//! full-frame attention) works on the whole latent frame (1024 channels, latent resolution: 14 MB per frame at 720p) and its
//! results for all frames are kept. Part two (the four up stages and the head, where the memory is) runs per spatial tile with
//! a halo and its own caches, frame after frame. The tiling is EXACT, not approximate: the halo is the receptive field of
//! part two in latent pixels (`receptive_halo`, 13 for this VAE: 6 + 1/2 + 3 + 1/4 + 3/2 + 1/8 + 3/4 + 1/8 = 12.25, rounded
//! up stage by stage), so every kept output pixel sees exactly the same inputs as in the untiled run. The only difference is
//! the floating point rounding of the matrix product (a column lands in an AVX or a scalar tail depending on the tile width);
//! the tests accept 1e-4 on values in [-1, 1]. The price is compute: a tile of `core` latent pixels costs
//! `((core + 26) / core)^2` times its share (4.5x at core 22).

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::imagegen::ops::gemm_par;
use crate::imagegen::weights::{WTensor, Weights};

#[cfg(test)]
#[path = "wanvae_tests.rs"]
mod tests;

/// Error text returned when the cancel flag was seen (the caller maps it to its own cancelled state).
pub const CANCELLED: &str = "cancelled";

// ---------------------------------------------------------------------------------------------------------------------
// planted bugs (tests only): BURITI_PLANT_A23_VAE=<n>

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_VAE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ---------------------------------------------------------------------------------------------------------------------
// configuration

/// Latent mean per channel (`Wan2_2_VAE.__init__`).
pub const WAN22_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246,
    -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649,
    0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];
/// Latent standard deviation per channel.
pub const WAN22_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523,
    0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

#[derive(Clone, Debug)]
pub struct WanVaeCfg {
    /// Latent channels (48).
    pub z: usize,
    /// Encoder base width (`c_dim`, 160) and decoder base width (`dec_dim`, 256).
    pub enc_dim: usize,
    pub dec_dim: usize,
    /// `dim_mult` ([1, 2, 4, 4]); its length is the number of stages.
    pub mult: Vec<usize>,
    /// Residual blocks per encoder stage (2); the decoder has one more per stage.
    pub num_res: usize,
    /// `temperal_downsample` of the encoder ([false, true, true]); the decoder uses it reversed.
    pub tdown: Vec<bool>,
    /// Patchify size (2).
    pub patch: usize,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl WanVaeCfg {
    pub fn wan22() -> WanVaeCfg {
        WanVaeCfg {
            z: 48,
            enc_dim: 160,
            dec_dim: 256,
            mult: vec![1, 2, 4, 4],
            num_res: 2,
            tdown: vec![false, true, true],
            patch: 2,
            mean: WAN22_MEAN.to_vec(),
            std: WAN22_STD.to_vec(),
        }
    }

    fn stages(&self) -> usize {
        self.mult.len()
    }
    /// Channels of the (patchified) video: 3 * patch^2 (12).
    pub fn pix_ch(&self) -> usize {
        3 * self.patch * self.patch
    }
    fn enc_dims(&self) -> Vec<usize> {
        let mut v = vec![self.enc_dim];
        v.extend(self.mult.iter().map(|m| self.enc_dim * m));
        v
    }
    fn dec_dims(&self) -> Vec<usize> {
        let last = *self.mult.last().unwrap_or(&1);
        let mut v = vec![self.dec_dim * last];
        v.extend(self.mult.iter().rev().map(|m| self.dec_dim * m));
        v
    }
    /// Temporal upsampling flag of each decoder stage (`temperal_downsample` reversed).
    fn tup(&self) -> Vec<bool> {
        self.tdown.iter().rev().copied().collect()
    }
    fn tdown_at(&self, s: usize) -> bool {
        s < self.tdown.len() && s + 1 < self.stages() && self.tdown[s]
    }
    fn tup_at(&self, s: usize) -> bool {
        let t = self.tup();
        s < t.len() && s + 1 < self.stages() && t[s]
    }
    /// Pixel frames per latent frame (4).
    pub fn t_factor(&self) -> usize {
        1usize << (0..self.stages().saturating_sub(1)).filter(|s| self.tdown_at(*s)).count()
    }
    /// Pixels per latent pixel (16): the patch size times one 2x per stage except the last.
    pub fn s_factor(&self) -> usize {
        self.patch << self.stages().saturating_sub(1)
    }
    /// Scale of the decoder tail output relative to the latent (8).
    fn up_scale(&self) -> usize {
        1usize << self.stages().saturating_sub(1)
    }
    /// First stage after the last temporal upsampling stage: from there on the decoder works one frame at a time.
    fn tail_split(&self) -> usize {
        (0..self.stages()).filter(|s| self.tup_at(*s)).last().map(|s| s + 1).unwrap_or(0)
    }

    /// Receptive field of the decoder tail (up stages and head) in LATENT pixels, rounded up stage by stage (13 for Wan 2.2).
    /// Computed backwards from the output: the head convolution, then per stage the res block convolutions (3x3 at the
    /// stage scale), and before them, for stages that upsample, the 3x3 convolution after the nearest 2x upsample.
    pub fn receptive_halo(&self) -> usize {
        let n = self.stages();
        if n == 0 {
            return 0;
        }
        let mut r = 1usize; // head conv, in pixels of the final scale
        for s in (0..n).rev() {
            if s != n - 1 {
                r += 1; // the 3x3 after the nearest upsample (pixels of the stage output scale)
                r = (r + 1) / 2; // back to the stage input scale
            }
            r += 2 * (self.num_res + 1); // 2 convolutions per res block
        }
        r
    }

    /// Estimated peak bytes of the decoder tail per LATENT pixel of a padded tile (4 live f32 tensors of the largest stage). An
    /// estimate by arithmetic, not a measurement.
    pub fn peak_bytes_per_latent_px(&self) -> usize {
        let dims = self.dec_dims();
        let n = self.stages();
        let sp = self.tail_split();
        let (mut frames, mut scale, mut peak) = (1usize, 1usize, 0usize);
        for s in 0..n {
            let up = s != n - 1;
            let t = self.tup_at(s);
            let (din, dout) = (dims[s], dims[s + 1]);
            let f_in = if s >= sp { 1 } else { frames };
            let f_out = if t { frames * 2 } else { frames };
            let f_eff = if s >= sp { 1 } else { f_out };
            let sc_out = if up { scale * 2 } else { scale };
            let mut m = (f_in * din * scale * scale).max(f_eff * dout * sc_out * sc_out);
            if t {
                m = m.max(f_in * 2 * dout * scale * scale);
            }
            peak = peak.max(m * 4 * 4);
            frames = f_out;
            scale = sc_out;
        }
        peak
    }
}

/// Names and shapes of every tensor of the VAE, as in the safetensors file.
pub fn tensor_manifest(cfg: &WanVaeCfg) -> Vec<(String, Vec<usize>)> {
    let mut m: Vec<(String, Vec<usize>)> = Vec::new();
    fn res(m: &mut Vec<(String, Vec<usize>)>, p: &str, i: usize, o: usize) {
        m.push((format!("{p}.residual.0.gamma"), vec![i, 1, 1, 1]));
        m.push((format!("{p}.residual.2.weight"), vec![o, i, 3, 3, 3]));
        m.push((format!("{p}.residual.2.bias"), vec![o]));
        m.push((format!("{p}.residual.3.gamma"), vec![o, 1, 1, 1]));
        m.push((format!("{p}.residual.6.weight"), vec![o, o, 3, 3, 3]));
        m.push((format!("{p}.residual.6.bias"), vec![o]));
        if i != o {
            m.push((format!("{p}.shortcut.weight"), vec![o, i, 1, 1, 1]));
            m.push((format!("{p}.shortcut.bias"), vec![o]));
        }
    }
    fn attn(m: &mut Vec<(String, Vec<usize>)>, p: &str, c: usize) {
        m.push((format!("{p}.norm.gamma"), vec![c, 1, 1]));
        m.push((format!("{p}.to_qkv.weight"), vec![3 * c, c, 1, 1]));
        m.push((format!("{p}.to_qkv.bias"), vec![3 * c]));
        m.push((format!("{p}.proj.weight"), vec![c, c, 1, 1]));
        m.push((format!("{p}.proj.bias"), vec![c]));
    }
    let n = cfg.stages();
    let z = cfg.z;
    let oc = cfg.pix_ch();
    m.push(("conv1.weight".into(), vec![2 * z, 2 * z, 1, 1, 1]));
    m.push(("conv1.bias".into(), vec![2 * z]));
    m.push(("conv2.weight".into(), vec![z, z, 1, 1, 1]));
    m.push(("conv2.bias".into(), vec![z]));
    let (ed, dd) = (cfg.enc_dims(), cfg.dec_dims());
    m.push(("decoder.conv1.weight".into(), vec![dd[0], z, 3, 3, 3]));
    m.push(("decoder.conv1.bias".into(), vec![dd[0]]));
    res(&mut m, "decoder.middle.0", dd[0], dd[0]);
    attn(&mut m, "decoder.middle.1", dd[0]);
    res(&mut m, "decoder.middle.2", dd[0], dd[0]);
    for s in 0..n {
        let (mut i, o) = (dd[s], dd[s + 1]);
        for b in 0..cfg.num_res + 1 {
            res(&mut m, &format!("decoder.upsamples.{s}.upsamples.{b}"), i, o);
            i = o;
        }
        if s != n - 1 {
            let p = format!("decoder.upsamples.{s}.upsamples.{}", cfg.num_res + 1);
            m.push((format!("{p}.resample.1.weight"), vec![o, o, 3, 3]));
            m.push((format!("{p}.resample.1.bias"), vec![o]));
            if cfg.tup_at(s) {
                m.push((format!("{p}.time_conv.weight"), vec![2 * o, o, 3, 1, 1]));
                m.push((format!("{p}.time_conv.bias"), vec![2 * o]));
            }
        }
    }
    m.push(("decoder.head.0.gamma".into(), vec![dd[n], 1, 1, 1]));
    m.push(("decoder.head.2.weight".into(), vec![oc, dd[n], 3, 3, 3]));
    m.push(("decoder.head.2.bias".into(), vec![oc]));
    m.push(("encoder.conv1.weight".into(), vec![ed[0], oc, 3, 3, 3]));
    m.push(("encoder.conv1.bias".into(), vec![ed[0]]));
    for s in 0..n {
        let (mut i, o) = (ed[s], ed[s + 1]);
        for b in 0..cfg.num_res {
            res(&mut m, &format!("encoder.downsamples.{s}.downsamples.{b}"), i, o);
            i = o;
        }
        if s != n - 1 {
            let p = format!("encoder.downsamples.{s}.downsamples.{}", cfg.num_res);
            m.push((format!("{p}.resample.1.weight"), vec![o, o, 3, 3]));
            m.push((format!("{p}.resample.1.bias"), vec![o]));
            if cfg.tdown_at(s) {
                m.push((format!("{p}.time_conv.weight"), vec![o, o, 3, 1, 1]));
                m.push((format!("{p}.time_conv.bias"), vec![o]));
            }
        }
    }
    let e = ed[n];
    res(&mut m, "encoder.middle.0", e, e);
    attn(&mut m, "encoder.middle.1", e);
    res(&mut m, "encoder.middle.2", e, e);
    m.push(("encoder.head.0.gamma".into(), vec![e, 1, 1, 1]));
    m.push(("encoder.head.2.weight".into(), vec![2 * z, e, 3, 3, 3]));
    m.push(("encoder.head.2.bias".into(), vec![2 * z]));
    m
}

// ---------------------------------------------------------------------------------------------------------------------
// public data types

/// Latents `[z][t][h][w]` (row major), as the DiT produces them.
#[derive(Clone, Debug)]
pub struct Latents {
    pub z: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

/// RGB frames `[n][h][w][3]`, 8 bits.
#[derive(Clone, Debug)]
pub struct Frames {
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub rgb: Vec<u8>,
}

/// Spatial tiling of the decoder tail: tiles of `core_h x core_w` latent pixels plus `halo` latent pixels on every side.
#[derive(Clone, Copy, Debug)]
pub struct Tiling {
    pub core_h: usize,
    pub core_w: usize,
    pub halo: usize,
}

impl Tiling {
    /// One tile for the whole frame (no halo needed).
    pub fn whole() -> Tiling {
        Tiling { core_h: usize::MAX / 4, core_w: usize::MAX / 4, halo: 0 }
    }
}

/// Largest square tile whose estimated peak (`peak_bytes_per_latent_px` x padded tile) fits `budget` bytes; `whole()` when the
/// whole frame fits. The halo is always the exact receptive field.
pub fn plan_tiling(cfg: &WanVaeCfg, h: usize, w: usize, budget: usize) -> Tiling {
    let halo = cfg.receptive_halo();
    let per = cfg.peak_bytes_per_latent_px();
    let big = h.max(w).max(1);
    let mut core = big;
    loop {
        let ph = h.min(core + 2 * halo);
        let pw = w.min(core + 2 * halo);
        if core == 1 || ph.saturating_mul(pw).saturating_mul(per) <= budget {
            break;
        }
        core = (core * 3 / 4).min(core - 1).max(1);
    }
    if core >= big {
        return Tiling::whole();
    }
    Tiling { core_h: core, core_w: core, halo }
}

fn tile_grid(h: usize, w: usize, th: usize, tw: usize) -> Vec<(usize, usize, usize, usize)> {
    let (th, tw) = (th.max(1), tw.max(1));
    let mut v = Vec::new();
    let mut y0 = 0;
    while y0 < h {
        let y1 = y0.saturating_add(th).min(h);
        let mut x0 = 0;
        while x0 < w {
            let x1 = x0.saturating_add(tw).min(w);
            v.push((y0, y1, x0, x1));
            x0 = x1;
        }
        y0 = y1;
    }
    v
}

// ---------------------------------------------------------------------------------------------------------------------
// volumes and convolution

/// A video tensor, frame major: `d[((t * c + ch) * h + y) * w + x]`.
#[derive(Clone, Debug)]
pub struct Vol {
    pub t: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub d: Vec<f32>,
}

impl Vol {
    pub fn zeros(t: usize, c: usize, h: usize, w: usize) -> Vol {
        Vol { t, c, h, w, d: vec![0.0; t * c * h * w] }
    }
    fn fsz(&self) -> usize {
        self.c * self.h * self.w
    }
    fn frame(&self, i: usize) -> &[f32] {
        let n = self.fsz();
        &self.d[i * n..(i + 1) * n]
    }
    fn take_frames(&self, a: usize, b: usize) -> Vol {
        let n = self.fsz();
        Vol { t: b - a, c: self.c, h: self.h, w: self.w, d: self.d[a * n..b * n].to_vec() }
    }
    fn cat_t(a: &Vol, b: &Vol) -> Result<Vol, String> {
        if (a.c, a.h, a.w) != (b.c, b.h, b.w) {
            return Err("video volumes of different sizes cannot be joined".into());
        }
        let mut d = Vec::with_capacity(a.d.len() + b.d.len());
        d.extend_from_slice(&a.d);
        d.extend_from_slice(&b.d);
        Ok(Vol { t: a.t + b.t, c: a.c, h: a.h, w: a.w, d })
    }
}

fn add_inplace(a: &mut Vol, b: &Vol) -> Result<(), String> {
    if (a.t, a.c, a.h, a.w) != (b.t, b.c, b.h, b.w) {
        return Err(format!("residual sum of different shapes: {:?} and {:?}", (a.t, a.c, a.h, a.w), (b.t, b.c, b.h, b.w)));
    }
    a.d.par_iter_mut().zip(b.d.par_iter()).for_each(|(x, y)| *x += *y);
    Ok(())
}

#[inline(always)]
fn silu_f(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// im2col columns are kept under this many floats per band (48 MB).
const MAX_COLS: usize = 12 << 20;

#[derive(Clone, Copy)]
struct ConvP {
    /// Temporal kernel (1 or 3), valid in time (the caller pads), temporal stride.
    kt: usize,
    /// Spatial kernel (square), zero pad on all four sides, spatial stride.
    kh: usize,
    st: usize,
    ss: usize,
    pad: usize,
}

const P111: ConvP = ConvP { kt: 1, kh: 1, st: 1, ss: 1, pad: 0 };

/// Convolution over `x` with weight `[cout, cin, (kt,) kh, kh]` (the weight may have 4 dims when kt is 1), valid in time,
/// zero padded in space. Output frame `o` uses input frames `o * st .. o * st + kt`.
fn conv_valid(x: &Vol, w: &WTensor, bias: Option<&WTensor>, p: ConvP) -> Result<Vol, String> {
    if w.shape.len() < 4 {
        return Err(format!("convolution weight has the shape {:?}", w.shape));
    }
    let (cout, cin) = (w.shape[0], w.shape[1]);
    if cin != x.c {
        return Err(format!("convolution: the input has {} channels but the weight expects {cin}", x.c));
    }
    if p.kt == 0 || p.kh == 0 || p.st == 0 || p.ss == 0 {
        return Err("convolution: kernel and strides must be at least 1".into());
    }
    if w.numel() != cout * cin * p.kt * p.kh * p.kh {
        return Err(format!("convolution: weight {:?} does not fit the kernel {}x{}x{}", w.shape, p.kt, p.kh, p.kh));
    }
    if let Some(b) = bias {
        if b.numel() != cout {
            return Err("convolution: bias size differs from the output channels".into());
        }
    }
    if x.t < p.kt || x.h + 2 * p.pad < p.kh || x.w + 2 * p.pad < p.kh {
        return Err("convolution: input smaller than the kernel".into());
    }
    let to = (x.t - p.kt) / p.st + 1;
    let ho = (x.h + 2 * p.pad - p.kh) / p.ss + 1;
    let wo = (x.w + 2 * p.pad - p.kh) / p.ss + 1;
    let kk = cin * p.kt * p.kh * p.kh;
    let wf = w.to_f32();
    let bv = bias.map(|b| b.to_f32());
    let mut out = Vol::zeros(to, cout, ho, wo);
    let (h, wd) = (x.h, x.w);
    let fin = x.fsz();
    let fout = cout * ho * wo;
    let kk2 = p.kh * p.kh;
    let ktk = p.kt * kk2;
    let direct = p.kt == 1 && p.kh == 1 && p.st == 1 && p.ss == 1 && p.pad == 0;
    let rows_per_band = (MAX_COLS / (kk * wo).max(1)).clamp(1, ho);
    let mut cols: Vec<f32> = if direct { Vec::new() } else { vec![0f32; kk * rows_per_band * wo] };
    for o in 0..to {
        let oi = &mut out.d[o * fout..(o + 1) * fout];
        if direct {
            gemm_par(&wf, kk, &x.d[o * fin..(o + 1) * fin], ho * wo, oi, ho * wo, cout, kk, ho * wo);
        } else {
            let mut r0 = 0;
            while r0 < ho {
                let rb = rows_per_band.min(ho - r0);
                let pb = rb * wo;
                let cols_s = &mut cols[..kk * pb];
                cols_s.par_chunks_mut(pb).enumerate().for_each(|(row, dst)| {
                    let ci = row / ktk;
                    let rem = row % ktk;
                    let a = rem / kk2;
                    let ky = (rem % kk2) / p.kh;
                    let kx = rem % p.kh;
                    let src = &x.d[(o * p.st + a) * fin + ci * h * wd..][..h * wd];
                    for r in 0..rb {
                        let oy = r0 + r;
                        let d = &mut dst[r * wo..(r + 1) * wo];
                        let iy = (oy * p.ss + ky) as isize - p.pad as isize;
                        if iy < 0 || iy >= h as isize {
                            d.fill(0.0);
                            continue;
                        }
                        let srow = &src[iy as usize * wd..(iy as usize + 1) * wd];
                        if p.ss == 1 {
                            let lo = p.pad.saturating_sub(kx).min(wo);
                            let hi = (wd + p.pad).saturating_sub(kx).min(wo).max(lo);
                            d[..lo].fill(0.0);
                            d[hi..].fill(0.0);
                            if hi > lo {
                                d[lo..hi].copy_from_slice(&srow[lo + kx - p.pad..hi + kx - p.pad]);
                            }
                            continue;
                        }
                        for (ox, v) in d.iter_mut().enumerate() {
                            let ix = (ox * p.ss + kx) as isize - p.pad as isize;
                            *v = if ix < 0 || ix >= wd as isize { 0.0 } else { srow[ix as usize] };
                        }
                    }
                });
                gemm_par(&wf, kk, cols_s, pb, &mut oi[r0 * wo..], ho * wo, cout, kk, pb);
                r0 += rb;
            }
        }
        if let Some(bv) = &bv {
            oi.par_chunks_mut(ho * wo).enumerate().for_each(|(i, plane)| {
                let b = bv[i];
                plane.iter_mut().for_each(|v| *v += b);
            });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
// the causal feature cache

enum Slot {
    /// Nothing seen yet (a causal convolution: 2 zero frames of history; an upsample3d: the first call is still to come).
    Empty,
    /// upsample3d after its first call: zero history, the time convolution runs from now on.
    Rep,
    /// The last 2 input frames of a causal convolution.
    Fr(Vol),
}

struct Feat {
    slots: Vec<Slot>,
    idx: usize,
}

impl Feat {
    fn new() -> Feat {
        Feat { slots: Vec::new(), idx: 0 }
    }
    fn next(&mut self) -> usize {
        let i = self.idx;
        self.idx += 1;
        while self.slots.len() <= i {
            self.slots.push(Slot::Empty);
        }
        i
    }
    fn take(&mut self, i: usize) -> Slot {
        std::mem::replace(&mut self.slots[i], Slot::Empty)
    }
}

/// Two frames of history in front of `x`: the cache, or zeros.
fn causal_pad(prev: Option<&Vol>, x: &Vol) -> Result<Vol, String> {
    let zeros = Vol::zeros(2, x.c, x.h, x.w);
    if plant(1) {
        // planted bug: the padding goes on the wrong (future) side
        return Vol::cat_t(x, &zeros);
    }
    match prev {
        Some(v) => Vol::cat_t(v, x),
        None => Vol::cat_t(&zeros, x),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// layers that do not touch weights

fn nearest2(x: &Vol) -> Vol {
    let (h2, w2) = (x.h * 2, x.w * 2);
    let mut o = Vol::zeros(x.t, x.c, h2, w2);
    let xw = x.w;
    o.d.par_chunks_mut(h2 * w2).zip(x.d.par_chunks(x.h * x.w)).for_each(|(dst, src)| {
        for y in 0..h2 {
            let sr = &src[(y / 2) * xw..(y / 2 + 1) * xw];
            let dr = &mut dst[y * w2..(y + 1) * w2];
            for (xx, v) in dr.iter_mut().enumerate() {
                *v = sr[xx / 2];
            }
        }
    });
    o
}

fn pad_right_bottom(x: &Vol) -> Vol {
    let (h2, w2) = (x.h + 1, x.w + 1);
    let mut o = Vol::zeros(x.t, x.c, h2, w2);
    let xw = x.w;
    o.d.par_chunks_mut(h2 * w2).zip(x.d.par_chunks(x.h * x.w)).for_each(|(dst, src)| {
        for y in 0..x.h {
            dst[y * w2..y * w2 + xw].copy_from_slice(&src[y * xw..(y + 1) * xw]);
        }
    });
    o
}

/// `[t, 2c, h, w]` -> `[2t, c, h, w]`: channel `k * c + ch` of frame `t` becomes channel `ch` of frame `2 t + k`.
fn interleave_time(y: &Vol) -> Vol {
    let c = y.c / 2;
    let fs = c * y.h * y.w;
    let mut o = Vol::zeros(y.t * 2, c, y.h, y.w);
    for t in 0..y.t {
        for k in 0..2 {
            let dst_t = if plant(6) { t + k * y.t } else { 2 * t + k };
            let src = &y.d[t * 2 * fs + k * fs..t * 2 * fs + (k + 1) * fs];
            o.d[dst_t * fs..(dst_t + 1) * fs].copy_from_slice(src);
        }
    }
    o
}

/// `DupUp3D`: repeat channels, spread them into `ft` frames and `fs x fs` pixels. `first` drops the first `ft - 1` frames.
fn dup_up(x: &Vol, cin: usize, cout: usize, ft: usize, fs: usize, first: bool) -> Result<Vol, String> {
    let factor = ft * fs * fs;
    if x.c != cin || cin == 0 || (cout * factor) % cin != 0 {
        return Err("upsample shortcut: channel counts do not fit".into());
    }
    let repeats = cout * factor / cin;
    let drop = if first && !plant(7) { ft - 1 } else { 0 };
    let tt = x.t * ft - drop;
    let (ho, wo) = (x.h * fs, x.w * fs);
    let mut o = Vol::zeros(tt, cout, ho, wo);
    for f in 0..tt {
        let src_f = f + drop;
        let (ti_in, ti) = (src_f / ft, src_f % ft);
        let fr = x.frame(ti_in);
        let dst = &mut o.d[f * cout * ho * wo..(f + 1) * cout * ho * wo];
        dst.par_chunks_mut(ho * wo).enumerate().for_each(|(co, plane)| {
            for y in 0..ho {
                for xx in 0..wo {
                    let j = co * factor + ti * fs * fs + (y % fs) * fs + (xx % fs);
                    let ch = j / repeats;
                    plane[y * wo + xx] = fr[(ch * x.h + y / fs) * x.w + xx / fs];
                }
            }
        });
    }
    Ok(o)
}

/// `AvgDown3D`: zero pad the front of time to a multiple of `ft`, group `ft x fs x fs` voxels into channels, average groups.
fn avg_down(x: &Vol, cin: usize, cout: usize, ft: usize, fs: usize) -> Result<Vol, String> {
    let factor = ft * fs * fs;
    if x.c != cin || cout == 0 || (cin * factor) % cout != 0 || x.h % fs != 0 || x.w % fs != 0 {
        return Err("downsample shortcut: sizes do not fit".into());
    }
    let group = cin * factor / cout;
    let pad = (ft - x.t % ft) % ft;
    let t2 = (x.t + pad) / ft;
    let (ho, wo) = (x.h / fs, x.w / fs);
    let mut o = Vol::zeros(t2, cout, ho, wo);
    for tp in 0..t2 {
        let dst = &mut o.d[tp * cout * ho * wo..(tp + 1) * cout * ho * wo];
        dst.par_chunks_mut(ho * wo).enumerate().for_each(|(co, plane)| {
            for y in 0..ho {
                for xx in 0..wo {
                    let mut s = 0f32;
                    for g in 0..group {
                        let j = co * group + g;
                        let (c, r) = (j / factor, j % factor);
                        let (ti, si, sj) = (r / (fs * fs), (r / fs) % fs, r % fs);
                        let tin = (tp * ft + ti) as isize - pad as isize;
                        if tin >= 0 {
                            s += x.d[((tin as usize * x.c + c) * x.h + y * fs + si) * x.w + xx * fs + sj];
                        }
                    }
                    plane[y * wo + xx] = s / group as f32;
                }
            }
        });
    }
    Ok(o)
}

/// Single-head attention over the pixels of one frame. `qkv` is `[3c, hw]` (q, k, v stacked on channels); result `[c, hw]`.
fn attention_single_head(qkv: &[f32], c: usize, hw: usize) -> Vec<f32> {
    let (q, rest) = qkv.split_at(c * hw);
    let (k, v) = rest.split_at(c * hw);
    let mut vt = vec![0f32; hw * c];
    for ch in 0..c {
        for j in 0..hw {
            vt[j * c + ch] = v[ch * hw + j];
        }
    }
    let scale = if plant(9) { 1.0 } else { 1.0 / (c as f32).sqrt() };
    let mut out = vec![0f32; c * hw];
    let rows = 64usize;
    let mut qt = vec![0f32; rows * c];
    let mut sc = vec![0f32; rows * hw];
    let mut ot = vec![0f32; rows * c];
    let mut i0 = 0;
    while i0 < hw {
        let nb = rows.min(hw - i0);
        for i in 0..nb {
            for ch in 0..c {
                qt[i * c + ch] = q[ch * hw + i0 + i];
            }
        }
        gemm_par(&qt, c, k, hw, &mut sc, hw, nb, c, hw);
        sc[..nb * hw].par_chunks_mut(hw).for_each(|row| {
            let mut mx = f32::MIN;
            for v in row.iter_mut() {
                *v *= scale;
                mx = mx.max(*v);
            }
            let mut sum = 0f32;
            for v in row.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        });
        gemm_par(&sc, hw, &vt, c, &mut ot, c, nb, hw, c);
        for i in 0..nb {
            for ch in 0..c {
                out[ch * hw + i0 + i] = ot[i * c + ch];
            }
        }
        i0 += nb;
    }
    out
}

fn crop(x: &Vol, y0: usize, y1: usize, x0: usize, x1: usize) -> Vol {
    let (hh, ww) = (y1 - y0, x1 - x0);
    let mut o = Vol::zeros(x.t, x.c, hh, ww);
    let xw = x.w;
    o.d.par_chunks_mut(hh * ww).zip(x.d.par_chunks(x.h * x.w)).for_each(|(dst, src)| {
        for y in 0..hh {
            dst[y * ww..(y + 1) * ww].copy_from_slice(&src[(y0 + y) * xw + x0..(y0 + y) * xw + x1]);
        }
    });
    o
}

/// Unpatchify one frame of the head output (`3 * p * p` channels) for the region `y0..y1 x x0..x1` of its pixels: returns
/// `[3, (y1-y0)*p, (x1-x0)*p]`. Channel `(c * p + r) * p + q` goes to row `y * p + q`, column `x * p + r`.
fn unpatchify_region(out: &Vol, f: usize, y0: usize, y1: usize, x0: usize, x1: usize, p: usize) -> Vec<f32> {
    let (ph, pw) = ((y1 - y0) * p, (x1 - x0) * p);
    let mut o = vec![0f32; 3 * ph * pw];
    let fr = out.frame(f);
    let hw = out.h * out.w;
    for c in 0..3 {
        for r in 0..p {
            for q in 0..p {
                let ch = if plant(4) { (c * p + q) * p + r } else { (c * p + r) * p + q };
                let src = &fr[ch * hw..(ch + 1) * hw];
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        o[(c * ph + (yy - y0) * p + q) * pw + (xx - x0) * p + r] = src[yy * out.w + xx];
                    }
                }
            }
        }
    }
    o
}

fn to_u8(v: f32) -> u8 {
    ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8
}

// ---------------------------------------------------------------------------------------------------------------------
// the model

pub struct WanVae<'w> {
    pub cfg: WanVaeCfg,
    w: &'w Weights,
}

impl<'w> WanVae<'w> {
    /// Checks that every tensor of the manifest exists with the right shape.
    pub fn new(w: &'w Weights, cfg: WanVaeCfg) -> Result<WanVae<'w>, String> {
        if cfg.mean.len() != cfg.z || cfg.std.len() != cfg.z || cfg.std.iter().any(|s| !(*s > 0.0)) {
            return Err("video VAE: the latent mean and std must have one positive value per channel".into());
        }
        if cfg.stages() == 0 || cfg.patch == 0 {
            return Err("video VAE: bad configuration".into());
        }
        for (name, shape) in tensor_manifest(&cfg) {
            match w.shape(&name) {
                None => return Err(format!("video VAE: missing tensor {name}")),
                Some(s) if s != shape => return Err(format!("video VAE: tensor {name} has the shape {s:?}, expected {shape:?}")),
                _ => {}
            }
        }
        Ok(WanVae { cfg, w })
    }

    fn conv_named(&self, x: &Vol, name: &str, p: ConvP) -> Result<Vol, String> {
        let w = self.w.get(&format!("{name}.weight"))?;
        let b = self.w.get(&format!("{name}.bias"))?;
        conv_valid(x, &w, Some(&b), p)
    }

    /// A `CausalConv3d` with kernel `kt x kh x kh`: for kt = 3 the 2 frame cache of the slot is used and refreshed.
    fn cconv(&self, feat: &mut Feat, x: &Vol, name: &str, kt: usize, kh: usize) -> Result<Vol, String> {
        let pad = (kh - 1) / 2;
        if kt == 1 {
            return self.conv_named(x, name, ConvP { kt: 1, kh, st: 1, ss: 1, pad });
        }
        let si = feat.next();
        let old = feat.take(si);
        let prev = match &old {
            Slot::Fr(v) => Some(v),
            _ => None,
        };
        let padded = causal_pad(prev, x)?;
        let keep = padded.take_frames(padded.t - 2, padded.t);
        let y = self.conv_named(&padded, name, ConvP { kt: 3, kh, st: 1, ss: 1, pad })?;
        feat.slots[si] = if plant(2) { Slot::Empty } else { Slot::Fr(keep) };
        Ok(y)
    }

    /// `RMS_norm` (L2 over channels x sqrt(c) x gamma), optionally followed by SiLU.
    fn rms_norm(&self, x: &mut Vol, gamma: &str, silu: bool) -> Result<(), String> {
        let g = self.w.get(gamma)?;
        if g.numel() != x.c {
            return Err(format!("{gamma} has {} values for {} channels", g.numel(), x.c));
        }
        let gv = g.to_f32();
        let scale = if plant(8) { 1.0 } else { (x.c as f32).sqrt() };
        let (c, hw, fsz) = (x.c, x.h * x.w, x.fsz());
        let mut inv = vec![0f32; hw];
        for f in 0..x.t {
            let fr = &mut x.d[f * fsz..(f + 1) * fsz];
            inv.iter_mut().for_each(|v| *v = 0.0);
            {
                let ro: &[f32] = &*fr;
                inv.par_chunks_mut(512).enumerate().for_each(|(ci, chunk)| {
                    let s0 = ci * 512;
                    for ch in 0..c {
                        let row = &ro[ch * hw + s0..ch * hw + s0 + chunk.len()];
                        for (a, v) in chunk.iter_mut().zip(row) {
                            *a += *v * *v;
                        }
                    }
                    for a in chunk.iter_mut() {
                        *a = scale / a.sqrt().max(1e-12);
                    }
                });
            }
            let invr = &inv;
            fr.par_chunks_mut(hw).enumerate().for_each(|(ch, row)| {
                let gg = gv[ch];
                for (v, iv) in row.iter_mut().zip(invr.iter()) {
                    let y = *v * *iv * gg;
                    *v = if silu { silu_f(y) } else { y };
                }
            });
        }
        Ok(())
    }

    fn res_block(&self, feat: &mut Feat, x: Vol, p: &str, cin: usize, cout: usize) -> Result<Vol, String> {
        let sc = if cin != cout { Some(self.conv_named(&x, &format!("{p}.shortcut"), P111)?) } else { None };
        let (mut y, hres) = match sc {
            Some(s) => (x, s),
            None => (x.clone(), x),
        };
        self.rms_norm(&mut y, &format!("{p}.residual.0.gamma"), true)?;
        let mut y = self.cconv(feat, &y, &format!("{p}.residual.2"), 3, 3)?;
        self.rms_norm(&mut y, &format!("{p}.residual.3.gamma"), true)?;
        let mut y = self.cconv(feat, &y, &format!("{p}.residual.6"), 3, 3)?;
        add_inplace(&mut y, &hres)?;
        Ok(y)
    }

    /// Per-frame single-head spatial attention with a residual; the 1x1 convolutions are 2D weights `[co, ci, 1, 1]`.
    fn attn_block(&self, x: &Vol, p: &str) -> Result<Vol, String> {
        let mut out = x.clone();
        let (c, hw, fs) = (x.c, x.h * x.w, x.fsz());
        for f in 0..x.t {
            let mut n = x.take_frames(f, f + 1);
            self.rms_norm(&mut n, &format!("{p}.norm.gamma"), false)?;
            let qkv = self.conv_named(&n, &format!("{p}.to_qkv"), P111)?;
            let att = attention_single_head(&qkv.d, c, hw);
            let av = Vol { t: 1, c, h: x.h, w: x.w, d: att };
            let pr = self.conv_named(&av, &format!("{p}.proj"), P111)?;
            out.d[f * fs..(f + 1) * fs].iter_mut().zip(pr.d.iter()).for_each(|(a, b)| *a += *b);
        }
        Ok(out)
    }

    /// Decoder `Resample` in mode upsample2d / upsample3d.
    fn up_resample(&self, feat: &mut Feat, mut x: Vol, p: &str, temporal: bool) -> Result<Vol, String> {
        if temporal {
            let si = feat.next();
            match feat.take(si) {
                Slot::Empty => {
                    // first call of the stream: no time convolution, nothing remembered
                    feat.slots[si] = Slot::Rep;
                }
                old => {
                    let prev = match &old {
                        Slot::Fr(v) => Some(v),
                        _ => None,
                    };
                    let padded = causal_pad(prev, &x)?;
                    let keep = padded.take_frames(padded.t - 2, padded.t);
                    let y = self.conv_named(&padded, &format!("{p}.time_conv"), ConvP { kt: 3, kh: 1, st: 1, ss: 1, pad: 0 })?;
                    x = interleave_time(&y);
                    feat.slots[si] = if plant(2) { Slot::Rep } else { Slot::Fr(keep) };
                }
            }
        }
        let up = nearest2(&x);
        drop(x);
        self.conv_named(&up, &format!("{p}.resample.1"), ConvP { kt: 1, kh: 3, st: 1, ss: 1, pad: 1 })
    }

    fn up_block(&self, feat: &mut Feat, x: Vol, s: usize, first: bool) -> Result<Vol, String> {
        let dims = self.cfg.dec_dims();
        let (cin, cout) = (dims[s], dims[s + 1]);
        let up = s != self.cfg.stages() - 1;
        let tflag = self.cfg.tup_at(s);
        let pre = format!("decoder.upsamples.{s}.upsamples");
        let sc = if up { Some(dup_up(&x, cin, cout, if tflag { 2 } else { 1 }, 2, first)?) } else { None };
        let mut m = x;
        let mut ic = cin;
        for b in 0..self.cfg.num_res + 1 {
            m = self.res_block(feat, m, &format!("{pre}.{b}"), ic, cout)?;
            ic = cout;
        }
        if up {
            m = self.up_resample(feat, m, &format!("{pre}.{}", self.cfg.num_res + 1), tflag)?;
        }
        if let Some(sc) = sc {
            add_inplace(&mut m, &sc)?;
        }
        Ok(m)
    }

    /// `decoder.conv1` and the middle block for one latent frame (after `conv2`). Slots are numbered from `feat.idx`.
    fn dec_mid(&self, feat: &mut Feat, z: &Vol) -> Result<Vol, String> {
        let d0 = self.cfg.dec_dims()[0];
        let x = self.cconv(feat, z, "decoder.conv1", 3, 3)?;
        let x = self.res_block(feat, x, "decoder.middle.0", d0, d0)?;
        let x = self.attn_block(&x, "decoder.middle.1")?;
        self.res_block(feat, x, "decoder.middle.2", d0, d0)
    }

    /// The up stages and the head for one chunk (1 frame at the start, then it grows to `t_factor` frames). From the first
    /// stage that no longer upsamples in time the chunk is run one frame at a time (same result, less memory).
    fn dec_tail(&self, feat: &mut Feat, x: Vol, first: bool) -> Result<Vol, String> {
        let n = self.cfg.stages();
        let sp = self.cfg.tail_split();
        let mut x = x;
        for s in 0..sp {
            x = self.up_block(feat, x, s, first)?;
        }
        let idx0 = feat.idx;
        let mut outs: Option<Vol> = None;
        for f in 0..x.t {
            feat.idx = idx0;
            let mut y = x.take_frames(f, f + 1);
            for s in sp..n {
                y = self.up_block(feat, y, s, first)?;
            }
            self.rms_norm(&mut y, "decoder.head.0.gamma", true)?;
            let y = self.cconv(feat, &y, "decoder.head.2", 3, 3)?;
            outs = Some(match outs {
                None => y,
                Some(o) => Vol::cat_t(&o, &y)?,
            });
        }
        outs.ok_or_else(|| "video VAE: empty chunk".to_string())
    }

    fn latent_frame(&self, lat: &Latents, t: usize) -> Vol {
        let hw = lat.h * lat.w;
        let mut v = Vol::zeros(1, lat.z, lat.h, lat.w);
        let (mean, std) = if plant(3) { (&self.cfg.std, &self.cfg.mean) } else { (&self.cfg.mean, &self.cfg.std) };
        for ch in 0..lat.z {
            let inv = 1.0 / std[ch];
            let src = &lat.data[(ch * lat.t + t) * hw..(ch * lat.t + t + 1) * hw];
            for (o, s) in v.d[ch * hw..(ch + 1) * hw].iter_mut().zip(src) {
                *o = *s / inv + mean[ch];
            }
        }
        v
    }

    /// Decodes into `sink(frame, y0, x0, ph, pw, data)`: `data` is `[3, ph, pw]` unclamped f32 for the pixel region.
    /// Frames of one tile arrive in order; tiles one after the other. `progress(done, total)`; the cancel flag is checked once
    /// per latent frame and tile.
    pub(crate) fn decode_with(
        &self,
        lat: &Latents,
        tiling: Tiling,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(usize, usize, usize, usize, usize, &[f32]),
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        if lat.z != cfg.z || lat.t == 0 || lat.h == 0 || lat.w == 0 || lat.data.len() != lat.z * lat.t * lat.h * lat.w {
            return Err("video VAE: the latents do not have the shape [z, t, h, w]".into());
        }
        let tiles = tile_grid(lat.h, lat.w, tiling.core_h, tiling.core_w);
        let total = lat.t + tiles.len() * lat.t;
        let mut done = 0usize;
        // part one: the whole frame, all latent frames
        let mut feat = Feat::new();
        let mut mid: Vec<Vol> = Vec::with_capacity(lat.t);
        for t in 0..lat.t {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            feat.idx = 0;
            let z = self.latent_frame(lat, t);
            let x = self.conv_named(&z, "conv2", P111)?;
            mid.push(self.dec_mid(&mut feat, &x)?);
            done += 1;
            progress(done, total);
        }
        // part two: tile by tile
        let up = cfg.up_scale();
        let sf = cfg.s_factor();
        let halo = if plant(5) { tiling.halo.saturating_sub(6) } else { tiling.halo };
        for &(y0, y1, x0, x1) in &tiles {
            let (ly0, ly1) = (y0.saturating_sub(halo), (y1 + halo).min(lat.h));
            let (lx0, lx1) = (x0.saturating_sub(halo), (x1 + halo).min(lat.w));
            let mut feat = Feat::new();
            let mut of = 0usize;
            for t in 0..lat.t {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CANCELLED.into());
                }
                feat.idx = 0;
                let x = crop(&mid[t], ly0, ly1, lx0, lx1);
                let out = self.dec_tail(&mut feat, x, t == 0)?;
                for i in 0..out.t {
                    let reg = unpatchify_region(&out, i, (y0 - ly0) * up, (y1 - ly0) * up, (x0 - lx0) * up, (x1 - lx0) * up, cfg.patch);
                    sink(of + i, y0 * sf, x0 * sf, (y1 - y0) * sf, (x1 - x0) * sf, &reg);
                }
                of += out.t;
                done += 1;
                progress(done, total);
            }
        }
        Ok(())
    }

    /// Latents -> RGB frames. `4 * (t - 1) + 1` frames of `16 h x 16 w` pixels.
    pub fn decode(&self, lat: &Latents, tiling: Tiling, progress: &mut dyn FnMut(usize, usize), cancel: &AtomicBool) -> Result<Frames, String> {
        let cfg = &self.cfg;
        let tf = cfg.t_factor();
        let nf = tf * lat.t.saturating_sub(1) + 1;
        let (hh, ww) = (lat.h * cfg.s_factor(), lat.w * cfg.s_factor());
        let bytes = nf.checked_mul(hh).and_then(|v| v.checked_mul(ww)).and_then(|v| v.checked_mul(3)).ok_or("video VAE: the output is too large")?;
        let mut rgb = vec![0u8; bytes];
        let mut sink = |f: usize, py: usize, px: usize, ph: usize, pw: usize, data: &[f32]| {
            if f >= nf {
                return;
            }
            for y in 0..ph {
                for x in 0..pw {
                    let o = ((f * hh + py + y) * ww + px + x) * 3;
                    for c in 0..3 {
                        rgb[o + c] = to_u8(data[(c * ph + y) * pw + x]);
                    }
                }
            }
        };
        self.decode_with(lat, tiling, progress, cancel, &mut sink)?;
        Ok(Frames { n: nf, h: hh, w: ww, rgb })
    }

    // ---- encoder ----

    fn down_resample(&self, feat: &mut Feat, x: Vol, p: &str, temporal: bool) -> Result<Vol, String> {
        let padded = pad_right_bottom(&x);
        drop(x);
        let x = self.conv_named(&padded, &format!("{p}.resample.1"), ConvP { kt: 1, kh: 3, st: 1, ss: 2, pad: 0 })?;
        if !temporal {
            return Ok(x);
        }
        let si = feat.next();
        match feat.take(si) {
            Slot::Fr(prev) => {
                let last = x.take_frames(x.t - 1, x.t);
                let cat = Vol::cat_t(&prev, &x)?;
                let y = self.conv_named(&cat, &format!("{p}.time_conv"), ConvP { kt: 3, kh: 1, st: 2, ss: 1, pad: 0 })?;
                feat.slots[si] = Slot::Fr(last);
                Ok(y)
            }
            _ => {
                // first call: remember the (last) frame, return the input unchanged
                feat.slots[si] = Slot::Fr(x.take_frames(x.t - 1, x.t));
                Ok(x)
            }
        }
    }

    fn down_block(&self, feat: &mut Feat, x: Vol, s: usize) -> Result<Vol, String> {
        let dims = self.cfg.enc_dims();
        let (cin, cout) = (dims[s], dims[s + 1]);
        let down = s != self.cfg.stages() - 1;
        let tflag = self.cfg.tdown_at(s);
        let pre = format!("encoder.downsamples.{s}.downsamples");
        let sc = avg_down(&x, cin, cout, if tflag { 2 } else { 1 }, if down { 2 } else { 1 })?;
        let mut m = x;
        let mut ic = cin;
        for b in 0..self.cfg.num_res {
            m = self.res_block(feat, m, &format!("{pre}.{b}"), ic, cout)?;
            ic = cout;
        }
        if down {
            m = self.down_resample(feat, m, &format!("{pre}.{}", self.cfg.num_res), tflag)?;
        }
        add_inplace(&mut m, &sc)?;
        Ok(m)
    }

    fn enc_chunk(&self, feat: &mut Feat, x: Vol) -> Result<Vol, String> {
        let n = self.cfg.stages();
        let e = self.cfg.enc_dims()[n];
        let mut x = self.cconv(feat, &x, "encoder.conv1", 3, 3)?;
        for s in 0..n {
            x = self.down_block(feat, x, s)?;
        }
        x = self.res_block(feat, x, "encoder.middle.0", e, e)?;
        x = self.attn_block(&x, "encoder.middle.1")?;
        x = self.res_block(feat, x, "encoder.middle.2", e, e)?;
        self.rms_norm(&mut x, "encoder.head.0.gamma", true)?;
        self.cconv(feat, &x, "encoder.head.2", 3, 3)
    }

    /// RGB frames -> latents (`mu`, normalised). `n = 1 + k * t_factor` frames, sizes multiple of `s_factor`. The first frame is
    /// encoded alone, then chunks of `t_factor` frames, as upstream. Not tiled: one frame at 1280x704 holds about 150 MB per
    /// 160 channel tensor at the first stage.
    pub fn encode(&self, fr: &Frames, progress: &mut dyn FnMut(usize, usize), cancel: &AtomicBool) -> Result<Latents, String> {
        let cfg = &self.cfg;
        let tf = cfg.t_factor();
        let sf = cfg.s_factor();
        if fr.n == 0 || (fr.n - 1) % tf != 0 {
            return Err(format!("video VAE: the number of frames must be 1 + a multiple of {tf}"));
        }
        if fr.h == 0 || fr.w == 0 || fr.h % sf != 0 || fr.w % sf != 0 {
            return Err(format!("video VAE: the frame size must be a multiple of {sf}"));
        }
        if fr.rgb.len() != fr.n * fr.h * fr.w * 3 {
            return Err("video VAE: the frame data does not match its size".into());
        }
        let p = cfg.patch;
        let (ph, pw) = (fr.h / p, fr.w / p);
        let mut x = Vol::zeros(fr.n, cfg.pix_ch(), ph, pw);
        for f in 0..fr.n {
            for c in 0..3 {
                for r in 0..p {
                    for q in 0..p {
                        let ch = if plant(10) { (c * p + q) * p + r } else { (c * p + r) * p + q };
                        let base = (f * cfg.pix_ch() + ch) * ph * pw;
                        for yy in 0..ph {
                            for xx in 0..pw {
                                let px = ((f * fr.h + yy * p + q) * fr.w + xx * p + r) * 3 + c;
                                x.d[base + yy * pw + xx] = fr.rgb[px] as f32 / 127.5 - 1.0;
                            }
                        }
                    }
                }
            }
        }
        let chunks = 1 + (fr.n - 1) / tf;
        let mut feat = Feat::new();
        let mut all: Option<Vol> = None;
        for i in 0..chunks {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            feat.idx = 0;
            let chunk = if i == 0 { x.take_frames(0, 1) } else { x.take_frames(1 + tf * (i - 1), 1 + tf * i) };
            let o = self.enc_chunk(&mut feat, chunk)?;
            all = Some(match all {
                None => o,
                Some(a) => Vol::cat_t(&a, &o)?,
            });
            progress(i + 1, chunks);
        }
        let all = all.ok_or("video VAE: nothing to encode")?;
        let mu = self.conv_named(&all, "conv1", P111)?;
        let z = cfg.z;
        let (t, h, w) = (mu.t, mu.h, mu.w);
        let hw = h * w;
        let mut data = vec![0f32; z * t * hw];
        for ch in 0..z {
            let inv = 1.0 / cfg.std[ch];
            for ti in 0..t {
                let src = &mu.d[(ti * mu.c + ch) * hw..(ti * mu.c + ch + 1) * hw];
                let dst = &mut data[(ch * t + ti) * hw..(ch * t + ti + 1) * hw];
                for (o, s) in dst.iter_mut().zip(src) {
                    *o = (*s - cfg.mean[ch]) * inv;
                }
            }
        }
        Ok(Latents { z, t, h, w, data })
    }
}
