//! The real video engine behind the shell: `RealLoader` opens the three real pieces from a model folder, one at a time, for
//! `pipeline::Pipeline`, and `RealOut` writes the playable file with `video_out`.
//!
//! * text: `native::model::encoder::umt5::Umt5` (GGUF `text_encoder.gguf`); the hidden states of the real tokens are handed to the DiT
//!   WITHOUT the zero padding (the DiT pads to 512 rows itself).
//! * draw: `wan_dit::WanDit` over `WanGguf` (`dit.gguf`); the text keys and values of each prompt are prepared once and kept for every step
//!   (`ContextCache`); the per-latent-frame timesteps of the pipeline become per-token timesteps here (`expand_frame_t`).
//! * decode: `wanvae::WanVae` over the safetensors file `vae.safetensors`; the tile size comes from the memory this computer can give
//!   (`vae_budget_bytes`). The latent layout `[C][F][H][W]` is the same in the sampler, the DiT and the VAE.
//! * `spiece.model` and `LICENSE.txt` of the model folder are not read by the engine (the umT5 GGUF carries its own tokenizer).
//!
//! Each piece is a struct that owns its mapped file and is DROPPED by the pipeline before the next one is opened. Nothing here was run
//! against the real files (no weights on the machine that wrote it); the tests use fakes and tiny inputs.

use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use super::{
    pipeline::{Loader, TextEmbedding, TextEncoder, VaeDecoder, Denoiser},
    sampler::LatentDims,
    wan_dit::{WanConfig, WanContext, WanDit},
    wan_weights::WanGguf,
    wanvae::{plan_tiling, Frames, Latents, WanVae, WanVaeCfg},
    VideoOut,
};
use crate::{
    fit::{self, Machine},
    imagegen::weights::Weights,
    native::model::encoder::umt5::Umt5,
    video_out::{self, Format, Frame},
};

/// The files of a model folder (the names the catalog downloads them as).
pub const TEXT_FILE: &str = "text_encoder.gguf";
pub const DIT_FILE: &str = "dit.gguf";
pub const VAE_FILE: &str = "vae.safetensors";

/// Test only: `BURITI_PLANT_A23_GLUE=<n>` plants defect `n` in the glue code to prove its tests reprove it: 1 = the frame timesteps are not
/// repeated per token, 2 = the text is handed over with its padding, 3 = a format that cannot be written is chosen, 4 = the last decoded
/// frame is lost, 5 = the tile budget ignores the free memory, 6 = the prepared text is never reused, 7 = a missing file is not noticed,
/// 8 = the catalog shows the requested format, not the real one, 9 = the extension of WebP is wrong, 10 = the stage names reach the Compare screen unchanged (`compare/video_glue.rs`). Never true outside tests.
pub(crate) fn glue_plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A23_GLUE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

// ------------------------------------------------------------------------------------------------ step marks (diagnosis)

/// a75, diagnosis only: with `BURITI_VIDEO_MARKS=<file>` (environment only) every step of the video transformer writes one line to that
/// file and waits until the system has put it on the disk, BEFORE the step starts. The development laptop stopped dead four times at the
/// start of this stage; a line that is on the disk says which step was running. Costs nothing when the variable is not set.
pub(crate) fn step_mark(what: &str) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<std::sync::Mutex<(std::fs::File, std::time::Instant)>>> = std::sync::OnceLock::new();
    let f = FILE.get_or_init(|| {
        let p = std::env::var_os("BURITI_VIDEO_MARKS")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
        Some(std::sync::Mutex::new((f, std::time::Instant::now())))
    });
    if let Some(m) = f {
        let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
        let t = g.1.elapsed().as_secs_f64();
        let _ = writeln!(g.0, "{t:9.3} s  {what}");
        let _ = g.0.sync_all();
    }
}

// ------------------------------------------------------------------------------------------------ the loader

/// Opens the pieces of the real engine. Stateless: every call opens the file again (the pipeline drops each piece before the next one).
#[derive(Default, Clone, Copy)]
pub struct RealLoader;

fn file_of(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let p = dir.join(name);
    if !glue_plant(7) && !p.is_file() {
        return Err(format!("The model file {name} is missing from the model folder. Download the model again in the Models tab."));
    }
    Ok(p)
}

impl Loader for RealLoader {
    fn text_encoder(&self, dir: &Path) -> Result<Box<dyn TextEncoder>, String> {
        let p = file_of(dir, TEXT_FILE)?;
        // no repack: it costs memory and the prompt is a few dozen tokens
        let m = Umt5::load(&p, false).map_err(|e| format!("The text encoder could not be opened: {e}"))?;
        Ok(Box::new(RealText { m }))
    }

    fn denoiser(&self, dir: &Path) -> Result<Box<dyn Denoiser>, String> {
        let p = file_of(dir, DIT_FILE)?;
        step_mark("denoiser: open the file (read in order first)");
        let gguf = WanGguf::open(&p).map_err(|e| format!("The video model could not be opened: {e}"))?;
        step_mark("denoiser: file open; reading the shape of the model");
        let cfg = {
            let st = gguf.store();
            let cfg = WanConfig::infer(&st, 128)?;
            step_mark("denoiser: shape read; reading every tensor once");
            // read every tensor once now, so a wrong file fails here with the name of the tensor and not after the text encoder's work
            WanDit::load(&st, cfg.clone())?;
            step_mark("denoiser: every tensor read; ready");
            cfg
        };
        Ok(Box::new(RealDit { gguf, cfg, cache: RefCell::new(ContextCache::new(2)) }))
    }

    fn vae(&self, dir: &Path) -> Result<Box<dyn VaeDecoder>, String> {
        let p = file_of(dir, VAE_FILE)?;
        let w = Weights::open(&p).map_err(|e| format!("The video decoder could not be opened: {e}"))?;
        // check the tensors now (names and shapes), not after the drawing
        WanVae::new(&w, WanVaeCfg::wan22())?;
        Ok(Box::new(RealVae { w }))
    }
}

// ------------------------------------------------------------------------------------------------ text

struct RealText {
    m: Umt5,
}

/// The hidden states without the zero padding: the first `len` rows of `hidden` (rows of `dim` floats).
pub fn trim_text(mut hidden: Vec<f32>, len: usize, dim: usize) -> Result<TextEmbedding, String> {
    if len == 0 || dim == 0 || hidden.len() < len * dim {
        return Err("The text encoder returned a result of the wrong size.".into());
    }
    if !glue_plant(2) {
        hidden.truncate(len * dim);
    }
    let tokens = if glue_plant(2) { hidden.len() / dim } else { len };
    Ok(TextEmbedding { data: hidden, tokens, dim })
}

impl TextEncoder for RealText {
    fn encode(&self, prompt: &str, cancel: &AtomicBool) -> Result<TextEmbedding, String> {
        if cancel.load(Ordering::SeqCst) {
            return Err("cancelled".into());
        }
        let (hidden, len) = self.m.encode(prompt)?;
        trim_text(hidden, len, self.m.cfg.n_embd)
    }
}

// ------------------------------------------------------------------------------------------------ the DiT

/// A tiny cache of prepared prompts (the text keys and values of every block, 377 MB each): looked up by the text itself.
pub struct ContextCache<T> {
    keep: usize,
    items: Vec<(TextEmbedding, T)>,
}

impl<T> ContextCache<T> {
    pub fn new(keep: usize) -> Self {
        ContextCache { keep: keep.max(1), items: Vec::new() }
    }

    /// The prepared value of `key`: reused when the same text was seen, else made by `make` (the oldest entry goes when the cache is full).
    pub fn get_or_make(&mut self, key: &TextEmbedding, make: impl FnOnce() -> Result<T, String>) -> Result<&T, String> {
        let hit = if glue_plant(6) { None } else { self.items.iter().position(|(k, _)| k == key) };
        let i = match hit {
            Some(i) => i,
            None => {
                let v = make()?;
                if self.items.len() >= self.keep {
                    self.items.remove(0);
                }
                self.items.push((key.clone(), v));
                self.items.len() - 1
            }
        };
        Ok(&self.items[i].1)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}

/// The timestep of every TOKEN from the timestep of every latent frame: the DiT wants one value per token (frames x (h/2) x (w/2),
/// token order = frame, row, column), the pipeline gives one per latent frame. `lat_h` and `lat_w` are the LATENT size (even).
pub fn expand_frame_t(frame_t: &[f32], lat_h: usize, lat_w: usize) -> Result<Vec<f32>, String> {
    if lat_h == 0 || lat_w == 0 || lat_h % 2 != 0 || lat_w % 2 != 0 {
        return Err("The latent size must be even.".into());
    }
    let per = (lat_h / 2) * (lat_w / 2);
    if glue_plant(1) {
        return Ok(frame_t.to_vec());
    }
    let mut v = Vec::with_capacity(frame_t.len() * per);
    for &t in frame_t {
        v.extend(std::iter::repeat(t).take(per));
    }
    Ok(v)
}

struct RealDit {
    gguf: WanGguf,
    cfg: WanConfig,
    cache: RefCell<ContextCache<WanContext>>,
}

impl Denoiser for RealDit {
    fn forward(&self, latent: &[f32], dims: LatentDims, frame_t: &[f32], text: &TextEmbedding, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        if frame_t.len() != dims.f {
            return Err("The timesteps do not match the number of latent frames.".into());
        }
        let t = expand_frame_t(frame_t, dims.h, dims.w)?;
        // the view of the mapped file is cheap to rebuild (a few MB of small tensors); the 377 MB of prepared text is what is kept
        step_mark("forward: load the small tensors");
        let st = self.gguf.store();
        let dit = WanDit::load(&st, self.cfg.clone())?;
        let mut cache = self.cache.borrow_mut();
        step_mark("forward: prepare the text (keys and values of every block), unless kept");
        let ctx = cache.get_or_make(text, || dit.prepare_context(&text.data, text.tokens))?;
        step_mark("forward: text ready; the blocks begin");
        let out = dit.forward(latent, [dims.c, dims.f, dims.h, dims.w], &t, ctx, cancel, &|done, total| step_mark(&format!("forward: block {done} of {total} done")));
        step_mark("forward: done");
        out
    }
}

// ------------------------------------------------------------------------------------------------ the VAE

/// The memory the decoder's own working set may take: what this computer can give minus the resident decoder (about 1.4 GB), at least
/// 512 MiB, at most 6 GiB. The tile size follows (`wanvae::plan_tiling`).
pub fn vae_budget_bytes(total_mb: u64, avail_mb: Option<u64>) -> usize {
    let avail = if glue_plant(5) { None } else { avail_mb };
    let m = Machine { ram_total_mb: total_mb, ram_available_mb: avail, gpu: None, reserved_mb: 0 };
    let usable = fit::usable_ram_mb(&m);
    let mb = (usable - 1_400.0).clamp(512.0, 6_144.0);
    (mb as usize) * 1024 * 1024
}

/// One RGB picture per frame out of the decoder's `[n][h][w][3]` block.
pub fn split_frames(fr: Frames) -> Result<Vec<Vec<u8>>, String> {
    let one = fr.h * fr.w * 3;
    if one == 0 || fr.rgb.len() != fr.n * one {
        return Err("The decoder returned a result of the wrong size.".into());
    }
    let n = if glue_plant(4) { fr.n.saturating_sub(1) } else { fr.n };
    Ok(fr.rgb.chunks_exact(one).take(n).map(|c| c.to_vec()).collect())
}

struct RealVae {
    w: Weights,
}

impl VaeDecoder for RealVae {
    fn decode(&self, latent: &[f32], dims: LatentDims, cancel: &AtomicBool, progress: &dyn Fn(u32, u32)) -> Result<Vec<Vec<u8>>, String> {
        let vae = WanVae::new(&self.w, WanVaeCfg::wan22())?;
        let lat = Latents { z: dims.c, t: dims.f, h: dims.h, w: dims.w, data: latent.to_vec() };
        let (total, avail) = fit::machine_ram(0);
        let tiling = plan_tiling(&vae.cfg, dims.h, dims.w, vae_budget_bytes(total, avail));
        let fr = vae.decode(&lat, tiling, &mut |done, all| progress(done as u32, all as u32), cancel)?;
        split_frames(fr)
    }

    fn encode_image(&self, rgb: &[u8], width: u32, height: u32, dims: LatentDims, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let (w, h) = (width as usize, height as usize);
        if rgb.len() != w * h * 3 {
            return Err("The starting picture does not match its size.".into());
        }
        let vae = WanVae::new(&self.w, WanVaeCfg::wan22())?;
        let lat = vae.encode(&Frames { n: 1, h, w, rgb: rgb.to_vec() }, &mut |_, _| {}, cancel)?;
        first_frame_latent(&lat, dims)
    }
}

/// The encoder's `[z][t][h][w]` latent of one picture placed on latent frame 0 of a full latent of `dims` (the rest is zero and never read).
pub(crate) fn first_frame_latent(lat: &Latents, dims: LatentDims) -> Result<Vec<f32>, String> {
    let hw = dims.h * dims.w;
    if lat.z != dims.c || lat.h != dims.h || lat.w != dims.w || lat.t < 1 || lat.data.len() != lat.z * lat.t * hw {
        return Err("The encoded picture has the wrong size.".into());
    }
    let mut out = vec![0f32; dims.len()];
    for c in 0..dims.c {
        let from = if super::first_frame::plant(4) { c * hw } else { (c * lat.t) * hw };
        let at = dims.index(c, 0, 0, 0);
        out[at..at + hw].copy_from_slice(&lat.data[from..from + hw]);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ the file

/// The containers this build can write now. `Mp4Av1` is not listed: the muxer exists but no AV1 encoder is built in yet.
pub fn available_formats() -> Vec<Format> {
    vec![Format::WebpAnim, Format::Apng]
}

/// The container for a requested one (`"mp4"`, `"webp"`, `"apng"` as the catalog says): what was asked when it can be written, else the
/// best one that can (`video_out::pick`).
pub fn choose_format(requested: &str, available: &[Format]) -> Format {
    let want = match requested {
        "mp4" => Format::Mp4Av1,
        "webp" => Format::WebpAnim,
        "apng" => Format::Apng,
        _ => return video_out::pick(available),
    };
    if glue_plant(3) {
        return want;
    }
    if available.contains(&want) || want == Format::Apng {
        want
    } else {
        video_out::pick(available)
    }
}

/// The name the catalog's `format` field shows: the container that will really be written.
pub fn shown_format(requested: &str) -> &'static str {
    if glue_plant(8) {
        return match requested {
            "webp" => "webp",
            "apng" => "apng",
            _ => "mp4",
        };
    }
    choose_format(requested, &available_formats()).name()
}

/// The file extension (without the dot) for a content type the writer returns.
pub fn extension_of_mime(mime: &str) -> &'static str {
    match mime {
        "video/mp4" => "mp4",
        "image/webp" => {
            if glue_plant(9) {
                "png"
            } else {
                "webp"
            }
        }
        "image/apng" => "png",
        _ => "bin",
    }
}

/// The real writer: the frames become a `video_out` clip in the container `choose_format` picks.
pub struct RealOut;

pub fn real_out() -> std::sync::Arc<dyn VideoOut> {
    std::sync::Arc::new(RealOut)
}

impl VideoOut for RealOut {
    fn write(&self, frames: &[Vec<u8>], width: u32, height: u32, fps: u32, format: &str) -> Result<(Vec<u8>, &'static str), String> {
        let f = choose_format(format, &available_formats());
        let clip: Vec<Frame> = frames.iter().map(|rgb| Frame { width, height, rgb: rgb.clone() }).collect();
        let bytes = video_out::write(&clip, fps, f)?;
        Ok((bytes, f.mime()))
    }
}
