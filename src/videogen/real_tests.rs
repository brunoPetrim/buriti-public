//! Tests of the glue between the shell and the real engine (`real.rs`, the hooks of `mod.rs`): no weights are needed. The real pieces are
//! never loaded here; what is tested is the wiring around them (adapters of layout and units, the refusal of a missing or broken file, the
//! stage and freeing order, the choice of the output container, the snap of the frame count). Planted defects are the numbers of
//! `BURITI_PLANT_A23_GLUE=<n>` (`real::glue_plant`) and `BURITI_PLANT_A23_VIDEO=40|30`; each test names the ones it must catch.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Mutex,
    },
};

use super::{
    pipeline::{Denoiser, Loader, Pipeline, TextEmbedding, TextEncoder, VaeDecoder},
    real::{self, ContextCache, RealLoader},
    sampler::LatentDims,
    wanvae::Frames,
    GenRequest, GenResult, Progress, VidRequest, VideoBackend, VideoOut,
};
use crate::video_out::Format;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-a23-glue-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn embedding(tag: f32) -> TextEmbedding {
    TextEmbedding { data: vec![tag; 8], tokens: 2, dim: 4 }
}

// ------------------------------------------------------------------------------------------------ the adapters

/// Catches GLUE=1 (the timesteps stay one per latent frame).
#[test]
fn frame_timesteps_become_one_per_token_in_token_order() {
    // latent 4 x 6 -> tokens 2 x 3 = 6 per frame; the first frame is the conditioned one (0)
    let v = real::expand_frame_t(&[0.0, 800.0, 800.0], 4, 6).unwrap();
    assert_eq!(v.len(), 3 * 6);
    assert!(v[..6].iter().all(|t| *t == 0.0));
    assert!(v[6..].iter().all(|t| *t == 800.0));
    // the same numbers the DiT's own helper makes for image-to-video
    assert_eq!(v, super::wan_dit::token_timesteps(800.0, 3, 4, 6, 1));
    assert!(real::expand_frame_t(&[1.0], 3, 6).is_err(), "an odd latent size cannot be patched 2x2");
    assert!(real::expand_frame_t(&[1.0], 0, 6).is_err());
}

/// Catches GLUE=2 (the zero rows of umT5 reach the DiT).
#[test]
fn the_text_is_handed_to_the_dit_without_its_padding() {
    let mut hidden = vec![0.0f32; 6 * 4];
    for (i, v) in hidden.iter_mut().take(3 * 4).enumerate() {
        *v = 1.0 + i as f32;
    }
    let t = real::trim_text(hidden, 3, 4).unwrap();
    assert_eq!((t.tokens, t.dim, t.data.len()), (3, 4, 12));
    assert_eq!(t.data[0], 1.0);
    assert!(real::trim_text(vec![0.0; 4], 2, 4).is_err(), "fewer values than the real tokens need");
    assert!(real::trim_text(vec![0.0; 8], 0, 4).is_err());
}

/// Catches GLUE=4 (the last frame is lost).
#[test]
fn the_decoded_block_is_split_into_one_picture_per_frame() {
    let n = 5;
    let one = 2 * 3 * 3;
    let rgb: Vec<u8> = (0..n * one).map(|i| (i / one) as u8).collect();
    let v = real::split_frames(Frames { n, h: 2, w: 3, rgb }).unwrap();
    assert_eq!(v.len(), n);
    for (i, f) in v.iter().enumerate() {
        assert_eq!(f.len(), one);
        assert!(f.iter().all(|b| *b == i as u8), "frame {i} holds the bytes of frame {i}");
    }
    assert!(real::split_frames(Frames { n: 2, h: 2, w: 3, rgb: vec![0; 5] }).is_err());
}

/// Catches GLUE=5 (the free memory is ignored).
#[test]
fn the_tile_budget_follows_the_free_memory() {
    let mb = |b: usize| b / (1024 * 1024);
    let tight = mb(real::vae_budget_bytes(16_000, Some(4_000)));
    assert!(tight > 1_000 && tight < 2_800, "{tight}");
    assert_eq!(mb(real::vae_budget_bytes(16_000, Some(1_000))), 512, "never below the floor");
    assert_eq!(mb(real::vae_budget_bytes(64_000, Some(60_000))), 6_144, "never above the cap");
    assert!(real::vae_budget_bytes(16_000, Some(8_000)) > real::vae_budget_bytes(16_000, Some(4_000)));
}

/// Catches GLUE=6 (the prepared text is made again every step) and shows the oldest entry goes first.
#[test]
fn a_prepared_prompt_is_reused_and_the_cache_is_bounded() {
    let made = AtomicU32::new(0);
    let mut c: ContextCache<u32> = ContextCache::new(2);
    let mk = |v: u32| {
        let made = &made;
        move || {
            made.fetch_add(1, Ordering::SeqCst);
            Ok(v)
        }
    };
    assert_eq!(*c.get_or_make(&embedding(1.0), mk(10)).unwrap(), 10);
    assert_eq!(*c.get_or_make(&embedding(2.0), mk(20)).unwrap(), 20);
    for _ in 0..5 {
        assert_eq!(*c.get_or_make(&embedding(1.0), mk(99)).unwrap(), 10, "the same text is reused");
        assert_eq!(*c.get_or_make(&embedding(2.0), mk(99)).unwrap(), 20);
    }
    assert_eq!(made.load(Ordering::SeqCst), 2);
    assert_eq!(*c.get_or_make(&embedding(3.0), mk(30)).unwrap(), 30);
    assert_eq!(c.len(), 2, "bounded");
    assert_eq!(*c.get_or_make(&embedding(1.0), mk(11)).unwrap(), 11, "the oldest one was dropped");
    assert!(c.get_or_make(&embedding(4.0), || Err("boom".to_string())).is_err());
}

// ------------------------------------------------------------------------------------------------ the loader

/// Catches GLUE=7 (a missing file is not noticed: the message would be the opener's, not ours).
#[test]
fn the_loader_refuses_a_missing_file_in_english_and_does_not_panic() {
    let dir = scratch("missing");
    let l = RealLoader;
    for (r, name) in [
        (l.text_encoder(&dir).err(), real::TEXT_FILE),
        (l.denoiser(&dir).err(), real::DIT_FILE),
        (l.vae(&dir).err(), real::VAE_FILE),
    ] {
        let m = r.unwrap_or_else(|| panic!("{name}: an empty folder must be refused"));
        assert!(m.starts_with(&format!("The model file {name} is missing from the model folder.")), "{m}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_loader_refuses_files_that_are_not_models_without_panicking() {
    let dir = scratch("junk");
    for n in [real::TEXT_FILE, real::DIT_FILE, real::VAE_FILE] {
        std::fs::write(dir.join(n), b"this is not a model").unwrap();
    }
    let l = RealLoader;
    assert!(l.text_encoder(&dir).is_err());
    assert!(l.denoiser(&dir).is_err());
    assert!(l.vae(&dir).is_err());
    // a truncated GGUF header is refused too
    std::fs::write(dir.join(real::DIT_FILE), b"GGUF\x03\x00\x00\x00").unwrap();
    assert!(l.denoiser(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_real_backend_is_wired_and_fails_cleanly_on_an_empty_model_folder() {
    let b = super::real_backend().expect("the real backend exists");
    let dir = scratch("backend");
    let req = GenRequest { prompt: "a cat".into(), negative_prompt: None, width: 64, height: 32, frames: 5, steps: 1, seed: 1, guidance: 5.0, shift: 5.0, fps: 8, first_frame: None, sampler: Default::default() };
    let stages = Mutex::new(Vec::<&'static str>::new());
    let e = b.generate(&dir, &req, &AtomicBool::new(false), &|p: Progress| stages.lock().unwrap().push(p.stage)).err().expect("no files, no clip");
    assert!(e.contains("text_encoder.gguf") && e.contains("missing"), "{e}");
    assert_eq!(stages.lock().unwrap().as_slice(), &["text"], "it stops at the first stage");
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------------------------------------ order with fakes

type Log = Arc<Mutex<Vec<String>>>;

struct Guard(Log, &'static str);
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.lock().unwrap().push(format!("drop:{}", self.1));
    }
}
struct FEnc(Guard, Log);
struct FDit(Guard, Log);
struct FVae(Guard, Log);
struct FLoader(Log);

impl TextEncoder for FEnc {
    fn encode(&self, _p: &str, _c: &AtomicBool) -> Result<TextEmbedding, String> {
        self.1.lock().unwrap().push("encode".into());
        Ok(embedding(1.0))
    }
}
impl Denoiser for FDit {
    fn forward(&self, latent: &[f32], _d: LatentDims, _t: &[f32], _x: &TextEmbedding, _c: &AtomicBool) -> Result<Vec<f32>, String> {
        self.1.lock().unwrap().push("forward".into());
        Ok(vec![0.0; latent.len()])
    }
}
impl VaeDecoder for FVae {
    fn decode(&self, _l: &[f32], _d: LatentDims, _c: &AtomicBool, _p: &dyn Fn(u32, u32)) -> Result<Vec<Vec<u8>>, String> {
        self.1.lock().unwrap().push("decode".into());
        Ok((0..5).map(|_| vec![0u8; 64 * 32 * 3]).collect())
    }
}
impl Loader for FLoader {
    fn text_encoder(&self, _d: &Path) -> Result<Box<dyn TextEncoder>, String> {
        self.0.lock().unwrap().push("open:text".into());
        Ok(Box::new(FEnc(Guard(self.0.clone(), "text"), self.0.clone())))
    }
    fn denoiser(&self, _d: &Path) -> Result<Box<dyn Denoiser>, String> {
        self.0.lock().unwrap().push("open:dit".into());
        Ok(Box::new(FDit(Guard(self.0.clone(), "dit"), self.0.clone())))
    }
    fn vae(&self, _d: &Path) -> Result<Box<dyn VaeDecoder>, String> {
        self.0.lock().unwrap().push("open:vae".into());
        Ok(Box::new(FVae(Guard(self.0.clone(), "vae"), self.0.clone())))
    }
}

/// The order the real loader's contract needs (the same pipeline drives it): text in, both prompts read, text out; DiT in, steps, DiT
/// out; VAE in, decode, VAE out. Catches `BURITI_PLANT_A23_VIDEO=30` (the text encoder stays alive while the DiT opens) and `=31`.
#[test]
fn the_three_parts_are_opened_and_freed_one_after_the_other() {
    let log: Log = Arc::new(Mutex::new(vec![]));
    let p = Pipeline::new(FLoader(log.clone()));
    let req = GenRequest { prompt: "x".into(), negative_prompt: None, width: 64, height: 32, frames: 5, steps: 2, seed: 3, guidance: 5.0, shift: 5.0, fps: 8, first_frame: None, sampler: Default::default() };
    let r = p.generate(Path::new("."), &req, &AtomicBool::new(false), &|_| {}).unwrap();
    assert_eq!(r.frames.len(), 5);
    let l = log.lock().unwrap().clone();
    let at = |s: &str| l.iter().position(|x| x == s).unwrap_or_else(|| panic!("{s} missing in {l:?}"));
    assert_eq!(l.iter().filter(|x| *x == "encode").count(), 2, "the prompt and the empty negative prompt: {l:?}");
    assert_eq!(l.iter().filter(|x| *x == "forward").count(), 4, "two steps, two forwards each: {l:?}");
    assert!(at("drop:text") < at("open:dit"), "the text encoder is freed before the DiT opens: {l:?}");
    assert!(at("drop:dit") < at("open:vae"), "the DiT is freed before the decoder opens: {l:?}");
    assert!(at("decode") < at("drop:vae"));
    assert!(at("open:text") < at("encode"));
}

// ------------------------------------------------------------------------------------------------ the file

fn gradient(w: u32, h: u32, seed: u8) -> Vec<u8> {
    (0..w * h * 3).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect()
}

/// Catches GLUE=3 (a container that cannot be written is chosen), GLUE=8 (the catalog names the requested format) and GLUE=9 (extension).
#[test]
fn the_output_container_is_the_best_one_that_can_be_written() {
    let a = real::available_formats();
    assert!(!a.contains(&Format::Mp4Av1), "no AV1 encoder is built in");
    assert_eq!(real::choose_format("mp4", &a), Format::WebpAnim);
    assert_eq!(real::choose_format("webp", &a), Format::WebpAnim);
    assert_eq!(real::choose_format("apng", &a), Format::Apng);
    assert_eq!(real::choose_format("whatever", &a), Format::WebpAnim);
    assert_eq!(real::choose_format("webp", &[Format::Apng]), Format::Apng);
    assert_eq!(real::choose_format("mp4", &[Format::Mp4Av1, Format::WebpAnim]), Format::Mp4Av1, "with an encoder the MP4 is used");
    assert_eq!(real::shown_format("mp4"), "webp", "the catalog says what is really written");
    assert_eq!(real::shown_format("apng"), "apng");
    assert_eq!(real::extension_of_mime("image/webp"), "webp");
    assert_eq!(real::extension_of_mime("image/apng"), "png");
    assert_eq!(real::extension_of_mime("video/mp4"), "mp4");
    assert_eq!(real::extension_of_mime("x"), "bin");
}

/// Catches GLUE=3 (writing MP4 without an encoder fails) end to end through `RealOut`.
#[test]
fn the_real_writer_makes_a_playable_file_of_the_chosen_container() {
    let frames: Vec<Vec<u8>> = (0..3).map(|i| gradient(16, 8, i)).collect();
    let o = real::RealOut;
    let (b, ct) = o.write(&frames, 16, 8, 24, "mp4").unwrap();
    assert_eq!(ct, "image/webp");
    assert_eq!((&b[..4], &b[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
    let (b, ct) = o.write(&frames, 16, 8, 24, "apng").unwrap();
    assert_eq!(ct, "image/apng");
    assert_eq!(&b[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    assert!(o.write(&[], 16, 8, 24, "mp4").is_err(), "no frames, no file");
    assert!(o.write(&frames, 16, 7, 24, "mp4").is_err(), "frames of the wrong size are refused, not written");
}

// ------------------------------------------------------------------------------------------------ the Compare entry point

struct Recording {
    frames: Mutex<Vec<u32>>,
}

impl VideoBackend for Recording {
    fn generate(&self, _d: &Path, req: &GenRequest, _c: &AtomicBool, _p: &dyn Fn(Progress)) -> Result<GenResult, String> {
        self.frames.lock().unwrap().push(req.frames);
        Ok(GenResult { frames: (0..req.frames).map(|i| gradient(req.width, req.height, i as u8)).collect(), width: req.width, height: req.height, fps: req.fps })
    }
}

/// Catches `BURITI_PLANT_A23_VIDEO=40` (the frames of the Compare screen are not snapped to 4k+1).
#[test]
fn the_compare_screen_frames_are_snapped_to_four_k_plus_one_and_capped() {
    assert_eq!(super::snap_frames(9, 4, 81), 9);
    assert_eq!(super::snap_frames(10, 4, 81), 9);
    assert_eq!(super::snap_frames(12, 4, 81), 13);
    assert_eq!(super::snap_frames(11, 4, 81), 13, "a tie rounds up");
    assert_eq!(super::snap_frames(0, 4, 81), 1);
    assert_eq!(super::snap_frames(500, 4, 81), 81);
    assert_eq!(super::snap_frames(80, 4, 17), 17);
    assert_eq!(super::snap_frames(7, 1, 81), 7);

    let port = 59_231;
    let rec = Arc::new(Recording { frames: Mutex::new(vec![]) });
    super::tests::OVERRIDES.lock().unwrap().push((port, Some(rec.clone() as Arc<dyn VideoBackend>)));
    let dir = Path::new("models").join("videogen").join("test-vid");
    for (asked, seen) in [(10u32, 9u32), (12, 13), (200, 17)] {
        let req = VidRequest { prompt: "p".into(), width: 64, height: 32, frames: asked, steps: 2, seed: 1, guidance: 5.0 };
        let o = super::run_one(port, &dir, &req, &AtomicBool::new(false), &|_| {}).unwrap();
        assert_eq!(o.frames, seen, "asked {asked}");
        assert_eq!((o.width, o.height, o.fps), (64, 32, 8));
        assert!(!o.bytes.is_empty());
    }
    assert_eq!(rec.frames.lock().unwrap().as_slice(), &[9, 13, 17]);
    // a folder that is not a catalog model and a cancelled run are refused
    let bad = Path::new("models").join("videogen").join("nope");
    let req = VidRequest { prompt: "p".into(), width: 64, height: 32, frames: 9, steps: 2, seed: 1, guidance: 5.0 };
    assert!(super::run_one(port, &bad, &req, &AtomicBool::new(false), &|_| {}).is_err());
    assert_eq!(super::run_one(port, &dir, &req, &AtomicBool::new(true), &|_| {}).err().as_deref(), Some("cancelled"));
    super::tests::OVERRIDES.lock().unwrap().retain(|(p, _)| *p != port);
}

#[test]
fn the_prompt_check_of_the_compare_screen_is_the_one_of_create_video() {
    assert_eq!(super::check_prompt("  a calm lake  ").unwrap(), "a calm lake");
    let (s, m) = super::check_prompt("   ").unwrap_err();
    assert_eq!(s, axum::http::StatusCode::BAD_REQUEST);
    assert_eq!(crate::errcode::code_of(&m).as_deref(), Some("err_vid_prompt"));
    let long = "x".repeat(crate::imagegen::api::PROMPT_MAX_CHARS + 1);
    assert!(super::check_prompt(&long).is_err());
}

// ------------------------------------------------------------------------------------------------ the real files (a72)

/// The first clip on the real weights. `BURITI_TEST_WAN_DIR` = the folder of the model (`text_encoder.gguf`, `dit.gguf`, `vae.safetensors`,
/// `spiece.model`); optional `BURITI_TEST_WAN_OUT` (a folder for the clip and the stage marks), `BURITI_TEST_WAN_SIZE` (`WxH`, multiples
/// of 32, default 160x96), `BURITI_TEST_WAN_FRAMES` (4k+1, default 5), `BURITI_TEST_WAN_STEPS` (default 2), `BURITI_TEST_WAN_GUIDANCE`
/// (default 1 = one forward per step), `BURITI_TEST_WAN_PROMPT`. Every stage is marked on the disk, written through, BEFORE it starts,
/// so a frozen computer leaves the name of the stage. One heavy job at a time.
#[test]
#[ignore]
fn a72_real_wan_clip() {
    use std::io::Write;
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(dir) = var("BURITI_TEST_WAN_DIR") else {
        println!("BURITI_TEST_WAN_DIR must be set: nothing to do");
        return;
    };
    let out = PathBuf::from(var("BURITI_TEST_WAN_OUT").unwrap_or_else(|| std::env::temp_dir().to_string_lossy().into_owned()));
    std::fs::create_dir_all(&out).unwrap();
    let num = |k: &str, d: u32| var(k).and_then(|v| v.parse::<u32>().ok()).unwrap_or(d);
    let size = var("BURITI_TEST_WAN_SIZE").unwrap_or_else(|| "160x96".into());
    let (w, h) = size.split_once('x').map(|(a, b)| (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap())).expect("WxH");
    let guidance = var("BURITI_TEST_WAN_GUIDANCE").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
    // a75: `BURITI_TEST_WAN_FIRST=bars` starts from a known picture (colour bars, a grey ramp and a red disc). The decoder is causal and
    // the first latent frame is put back after every step, so frame 0 of the clip is that picture encoded and decoded by the VAE alone:
    // a recognisable frame 0 proves the VAE, its latent scale and the byte order on the real weights, whatever the transformer does.
    let first: Option<Vec<u8>> = (var("BURITI_TEST_WAN_FIRST").as_deref() == Some("bars")).then(|| {
        let bars: [[u8; 3]; 8] = [[235, 235, 235], [235, 235, 16], [16, 235, 235], [16, 235, 16], [235, 16, 235], [235, 16, 16], [16, 16, 235], [16, 16, 16]];
        let (cx, cy, rad) = (w as f32 * 0.5, h as f32 * 0.4, h as f32 * 0.22);
        let mut p = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                let px = if d < rad {
                    [220, 30, 30]
                } else if y * 3 < h * 2 {
                    bars[(x * 8 / w) as usize]
                } else {
                    let g = (x * 255 / w.max(1)) as u8;
                    [g, g, g]
                };
                p.extend_from_slice(&px);
            }
        }
        p
    });
    let req = GenRequest {
        prompt: var("BURITI_TEST_WAN_PROMPT").unwrap_or_else(|| "a red ball rolling on green grass, sunny day".into()),
        negative_prompt: (guidance > 1.0).then(|| super::catalog::WAN_DEFAULT_NEGATIVE.to_string()),
        width: w,
        height: h,
        frames: num("BURITI_TEST_WAN_FRAMES", 5),
        steps: num("BURITI_TEST_WAN_STEPS", 2),
        seed: 42,
        guidance,
        shift: 5.0,
        fps: 24,
        first_frame: first.clone(),
        sampler: Default::default(),
    };
    let marks = out.join("wan-stages.txt");
    let at = std::time::Instant::now();
    let last = Mutex::new((String::new(), std::time::Instant::now()));
    let mark = |line: String| {
        println!("{line}");
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&marks) {
            let _ = writeln!(f, "{line}");
            let _ = f.sync_all();
        }
    };
    mark(format!("START {w}x{h} frames {} steps {} guidance {guidance}", req.frames, req.steps));
    let progress = |p: Progress| {
        let mut l = last.lock().unwrap();
        let name = format!("{} {}/{}", p.stage, p.step, p.steps);
        mark(format!("{:8.1} s  {name}  (the stage before, {}, took {:.1} s)", at.elapsed().as_secs_f64(), l.0, l.1.elapsed().as_secs_f64()));
        *l = (name, std::time::Instant::now());
    };
    let b = super::real_backend().expect("the real backend exists");
    let r = b.generate(Path::new(&dir), &req, &AtomicBool::new(false), &progress);
    mark(format!("{:8.1} s  END ok={}", at.elapsed().as_secs_f64(), r.is_ok()));
    let r = r.expect("the clip");
    assert_eq!((r.frames.len() as u32, r.width, r.height), (req.frames, w, h));
    let mut flat = 0;
    for (i, f) in r.frames.iter().enumerate() {
        assert_eq!(f.len(), (w * h * 3) as usize, "frame {i}");
        let n = f.len() as f64;
        let mean = f.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let sd = (f.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n).sqrt();
        let px = (w * h) as f64;
        let ch = |c: usize| f.iter().skip(c).step_by(3).map(|&v| f64::from(v)).sum::<f64>() / px;
        println!("frame {i}: mean {mean:.1}, spread {sd:.1}, red {:.1}, green {:.1}, blue {:.1}", ch(0), ch(1), ch(2));
        if sd < 2.0 {
            flat += 1;
        }
    }
    if let Some(p) = &first {
        // the round trip of the known picture through the VAE: mean absolute difference per byte, and per colour channel
        let n = p.len() as f64;
        let mad = p.iter().zip(&r.frames[0]).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).sum::<f64>() / n;
        let chd = |c: usize| p.iter().skip(c).step_by(3).zip(r.frames[0].iter().skip(c).step_by(3)).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).sum::<f64>() / (n / 3.0);
        println!("round trip of the known picture (frame 0 against the input): mean absolute difference {mad:.1} of 255 (red {:.1}, green {:.1}, blue {:.1})", chd(0), chd(1), chd(2));
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        ppm.extend_from_slice(p);
        std::fs::write(out.join("wan-input.ppm"), ppm).unwrap();
    }
    for fmt in ["webp", "apng"] {
        let (bytes, ct) = real::RealOut.write(&r.frames, r.width, r.height, r.fps, fmt).expect("the writer");
        let p = out.join(format!("wan-{w}x{h}-{}f-{}s.{}", req.frames, req.steps, real::extension_of_mime(ct)));
        std::fs::write(&p, &bytes).unwrap();
        println!("wrote {} bytes ({ct})", bytes.len());
    }
    // a first frame as a plain PPM, which any viewer and any script reads
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm.extend_from_slice(&r.frames[0]);
    std::fs::write(out.join("wan-frame0.ppm"), ppm).unwrap();
    assert_eq!(flat, 0, "{flat} frame(s) of one colour: the clip is empty");
}

/// a75, real weights (`BURITI_TEST_WAN_DIR`), measurement only: ONE forward of the transformer on a latent whose clean value is known.
/// A known picture is encoded by the VAE (proved on the real weights by the round trip of `a72_real_wan_clip`: 2.5 of 255) to `z`; then
/// `x = (1 - sigma) z + sigma noise` is what the sampler would hold at that noise level, and a correct flow model answers the velocity
/// `v = noise - z`. So `x - sigma v` must come much closer to `z` than `x` is, and `v` must point along `noise - z`. A wrong sign, a wrong
/// timestep, a wrong patch order or a wrong reading of the weights shows here in one forward, with no reference implementation.
#[test]
#[ignore]
fn a75_real_wan_denoise_check() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(dir) = var("BURITI_TEST_WAN_DIR") else {
        println!("BURITI_TEST_WAN_DIR must be set: nothing to do");
        return;
    };
    let dir = PathBuf::from(dir);
    let (w, h) = (160u32, 96u32);
    let dims = super::pipeline::PipeSpec::WAN22_5B.dims(w, h, 1);
    let cancel = AtomicBool::new(false);
    // the same known picture as `BURITI_TEST_WAN_FIRST=bars`
    let bars: [[u8; 3]; 8] = [[235, 235, 235], [235, 235, 16], [16, 235, 235], [16, 235, 16], [235, 16, 235], [235, 16, 16], [16, 16, 235], [16, 16, 16]];
    let (cx, cy, rad) = (w as f32 * 0.5, h as f32 * 0.4, h as f32 * 0.22);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            let px = if d < rad {
                [220, 30, 30]
            } else if y * 3 < h * 2 {
                bars[(x * 8 / w) as usize]
            } else {
                let g = (x * 255 / w.max(1)) as u8;
                [g, g, g]
            };
            rgb.extend_from_slice(&px);
        }
    }
    let l = RealLoader;
    let z = {
        let vae = l.vae(&dir).expect("the video decoder");
        vae.encode_image(&rgb, w, h, dims, &cancel).expect("the picture encoded")
    };
    assert_eq!(z.len(), dims.len());
    let rms = |v: &[f32]| (v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>() / v.len().max(1) as f64).sqrt();
    println!("latent of the known picture: {} values ({} channels, {} x {}), rms {:.3}", z.len(), dims.c, dims.h, dims.w, rms(&z));
    let prompt = var("BURITI_TEST_WAN_PROMPT").unwrap_or_else(|| "colour bars of a television test pattern with a red circle in the middle".into());
    let text = {
        let te = l.text_encoder(&dir).expect("the text encoder");
        te.encode(&prompt, &cancel).expect("the prompt encoded")
    };
    println!("text: {} tokens of {} values", text.tokens, text.dim);
    let noise = super::sampler::initial_noise(42, dims);
    let dit = l.denoiser(&dir).expect("the video model");
    for sigma in [0.3f32, 0.7] {
        let x: Vec<f32> = z.iter().zip(&noise).map(|(a, n)| (1.0 - sigma) * a + sigma * n).collect();
        let t = super::sampler::timestep_of(sigma);
        let ft = super::sampler::frame_timesteps(dims.f, t, false);
        let v = dit.forward(&x, dims, &ft, &text, &cancel).expect("one forward");
        assert_eq!(v.len(), x.len());
        assert!(v.iter().all(|a| a.is_finite()), "the velocity has values that are not finite");
        let want: Vec<f32> = noise.iter().zip(&z).map(|(n, a)| n - a).collect();
        let before: Vec<f32> = x.iter().zip(&z).map(|(a, b)| a - b).collect();
        let after: Vec<f32> = x.iter().zip(&v).zip(&z).map(|((a, vi), b)| a - sigma * vi - b).collect();
        let flipped: Vec<f32> = x.iter().zip(&v).zip(&z).map(|((a, vi), b)| a + sigma * vi - b).collect();
        let dot: f64 = v.iter().zip(&want).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
        let cos = dot / (rms(&v) * rms(&want) * v.len() as f64).max(1e-30);
        println!(
            "sigma {sigma} (timestep {t}): distance to the clean latent before {:.3}, after one estimate {:.3} (with the sign flipped {:.3}); velocity rms {:.3}, wanted {:.3}, cosine between them {cos:.3}",
            rms(&before),
            rms(&after),
            rms(&flipped),
            rms(&v),
            rms(&want)
        );
        // per channel: the cosine of the velocity with the wanted one, lowest and highest (a wrong channel order shows as cosines near 0)
        let per = dims.len() / dims.c;
        let cs: Vec<f64> = (0..dims.c)
            .map(|c| {
                let (a, b) = (&v[c * per..(c + 1) * per], &want[c * per..(c + 1) * per]);
                a.iter().zip(b).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum::<f64>() / (rms(a) * rms(b) * per as f64).max(1e-30)
            })
            .collect();
        let (lo, hi) = cs.iter().fold((f64::MAX, f64::MIN), |m, c| (m.0.min(*c), m.1.max(*c)));
        println!("  per channel: cosine {lo:.3} to {hi:.3}; channels below 0.5: {}", cs.iter().filter(|c| **c < 0.5).count());
    }
}
