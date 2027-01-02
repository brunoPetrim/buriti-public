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
/// (default 1 = one forward per step), `BURITI_TEST_WAN_PROMPT`; a76: `BURITI_TEST_WAN_SAMPLER` (`euler`, the default, or `unipc`) and
/// `BURITI_TEST_WAN_FIRST` (`bars` = the known test pattern, `scene` = a drawn scene, see `test_scene`: image-to-video from a picture
/// made here, no file). Every stage is marked on the disk, written through, BEFORE it starts, so a frozen computer leaves the name of
/// the stage. One heavy job at a time.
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
    // a76: `BURITI_TEST_WAN_FIRST=scene` starts from a drawn scene that fits the default prompt (image-to-video at a size that gives a picture)
    let first_kind = var("BURITI_TEST_WAN_FIRST");
    assert!(matches!(first_kind.as_deref(), None | Some("bars") | Some("scene")), "BURITI_TEST_WAN_FIRST must be bars or scene");
    let first = first.or_else(|| (first_kind.as_deref() == Some("scene")).then(|| test_scene(w, h)));
    // a76: the solver of the sampling loop (the product default is Euler; UniPC is the one of the reference implementation)
    let sampler = match var("BURITI_TEST_WAN_SAMPLER") {
        None => super::unipc::SamplerKind::default(),
        Some(s) => super::unipc::SamplerKind::parse(&s).expect("BURITI_TEST_WAN_SAMPLER must be euler or unipc"),
    };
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
        sampler,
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
    mark(format!("CONDITION sampler {} first {}", req.sampler.name(), first_kind.as_deref().unwrap_or("none")));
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

/// a76: the starting picture of the image-to-video run of the real-file test and of the CI, DRAWN here (no photograph, no file): a sky
/// that gets paler towards the horizon, green ground that gets darker towards the viewer, and a red ball with a lit side and a dark
/// shadow under it, left of the middle. It fits the default prompt ("a red ball rolling on green grass, sunny day"). 8-bit RGB,
/// `width * height * 3` bytes, the same for every run.
fn test_scene(w: u32, h: u32) -> Vec<u8> {
    let (wf, hf) = (w as f32, h as f32);
    let horizon = hf * 0.55;
    let (cx, cy, rad) = (wf * 0.30, hf * 0.66, hf * 0.16);
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    let mut p = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut c = if yf < horizon {
                mix([70.0, 130.0, 220.0], [190.0, 215.0, 240.0], yf / horizon)
            } else {
                mix([90.0, 170.0, 70.0], [40.0, 110.0, 35.0], (yf - horizon) / (hf - horizon).max(1.0))
            };
            // the shadow: a flat ellipse on the ground, under the ball and a little to the right (the sun is up on the left)
            let (sx, sy) = ((xf - cx - rad * 0.35) / (rad * 1.25), (yf - cy - rad * 0.95) / (rad * 0.28));
            if sx * sx + sy * sy < 1.0 {
                c = mix(c, [15.0, 45.0, 15.0], 0.7);
            }
            let (dx, dy) = ((xf - cx) / rad, (yf - cy) / rad);
            let d2 = dx * dx + dy * dy;
            if d2 < 1.0 {
                // brighter towards the upper left, darker towards the lower right
                let light = (0.55 - 0.45 * (dx * 0.6 + dy * 0.8)).clamp(0.25, 1.0);
                c = [225.0 * light, 35.0 * light, 30.0 * light];
            }
            p.extend_from_slice(&[c[0].round().clamp(0.0, 255.0) as u8, c[1].round().clamp(0.0, 255.0) as u8, c[2].round().clamp(0.0, 255.0) as u8]);
        }
    }
    p
}

/// The drawn scene has what its prompt names, where it should be: blue sky above, green ground below, a red ball left of the middle.
#[test]
fn a76_the_drawn_scene_has_a_sky_a_green_ground_and_a_red_ball() {
    for (w, h) in [(480u32, 256u32), (160, 96)] {
        let p = test_scene(w, h);
        assert_eq!(p.len(), (w * h * 3) as usize);
        let px = |fx: f32, fy: f32| {
            let at = (((fy * h as f32) as u32).min(h - 1) * w + ((fx * w as f32) as u32).min(w - 1)) as usize * 3;
            [p[at], p[at + 1], p[at + 2]]
        };
        let sky = px(0.8, 0.1);
        assert!(sky[2] > sky[0] + 60 && sky[2] > sky[1] + 40, "{w}x{h}: the sky is blue: {sky:?}");
        let ground = px(0.8, 0.9);
        assert!(ground[1] > ground[0] + 40 && ground[1] > ground[2] + 40, "{w}x{h}: the ground is green: {ground:?}");
        let ball = px(0.30, 0.66);
        assert!(ball[0] > 90 && ball[0] > ball[1].saturating_mul(3) && ball[0] > ball[2].saturating_mul(3), "{w}x{h}: the ball is red: {ball:?}");
        assert_eq!(p, test_scene(w, h), "the same picture every time");
    }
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

// ------------------------------------------------------------------------------------------------ files for the reference comparison (a76)

/// Test only: `BURITI_PLANT_A76_VIDREF=<n>` plants defect `n` in the two file helpers below, to prove their test reproves it: 1 = the
/// values are read big-endian, 2 = a file of the wrong length is accepted (cut or filled with zeros), 3 = the values are written
/// big-endian. Read once per process.
fn vidref_plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A76_VIDREF").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

/// A file of little-endian f32 values (what `tools/ci-video-ref.js` and `tools/ci-video-ref.py` write). `want` = the number of values
/// the file must hold.
fn f32_file_read(path: &Path, want: Option<usize>) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() % 4 != 0 && !vidref_plant(2) {
        return Err(format!("{}: {} bytes are not whole f32 values", path.display(), b.len()));
    }
    let mut v: Vec<f32> = b
        .chunks_exact(4)
        .map(|c| {
            let a = [c[0], c[1], c[2], c[3]];
            if vidref_plant(1) {
                f32::from_be_bytes(a)
            } else {
                f32::from_le_bytes(a)
            }
        })
        .collect();
    if let Some(n) = want {
        if v.len() != n {
            if vidref_plant(2) {
                v.resize(n, 0.0);
            } else {
                return Err(format!("{}: {} values, {n} expected", path.display(), v.len()));
            }
        }
    }
    Ok(v)
}

/// Writes little-endian f32 values.
fn f32_file_write(path: &Path, v: &[f32]) -> Result<(), String> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&if vidref_plant(3) { x.to_be_bytes() } else { x.to_le_bytes() });
    }
    std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
}

/// The bytes are fixed here and in `tools/ci-video-ref.test.js` (the same three values), so the two sides of the comparison cannot
/// disagree about the byte order. Catches `BURITI_PLANT_A76_VIDREF` 1, 2 and 3.
#[test]
fn a76_reference_files_are_little_endian_f32_of_the_stated_length() {
    let d = scratch("a76-ref-files");
    let p = d.join("x.f32");
    std::fs::write(&p, [0u8, 0, 0x80, 0x3f, 0, 0, 0, 0xc0]).unwrap();
    assert_eq!(f32_file_read(&p, Some(2)).unwrap(), vec![1.0, -2.0]);
    assert_eq!(f32_file_read(&p, None).unwrap().len(), 2);
    assert!(f32_file_read(&p, Some(3)).is_err(), "a file with fewer values than stated is refused");
    assert!(f32_file_read(&p, Some(1)).is_err(), "a file with more values than stated is refused");
    std::fs::write(&p, [0u8; 7]).unwrap();
    assert!(f32_file_read(&p, None).is_err(), "seven bytes are not whole values");
    assert!(f32_file_read(&d.join("missing.f32"), None).is_err());
    f32_file_write(&p, &[1.0, -2.0, 0.15625]).unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), vec![0u8, 0, 0x80, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0x20, 0x3e]);
    let _ = std::fs::remove_dir_all(&d);
}

/// a76, real weights, measurement only, for the comparison with the official code in the CI (`compare-video-ref.yml`): the forward of the
/// transformer on inputs READ FROM FILES, and the velocity written to a file, so that the official code can run on the very same numbers.
/// `BURITI_TEST_WAN_DIR` = the folder with `dit.gguf`; `BURITI_TEST_WAN_REF_LATENT` = the latent, little-endian f32, `[C][F][H][W]` of
/// the clip size (`BURITI_TEST_WAN_SIZE`, default 480x256, and `BURITI_TEST_WAN_FRAMES`, default 9); `BURITI_TEST_WAN_REF_TEXT` = the text
/// embedding, rows of 4096 little-endian f32 (no padding rows); `BURITI_TEST_WAN_REF_T` = timesteps separated by commas (default 1000),
/// one forward each, the same timestep on every latent frame; `BURITI_TEST_WAN_REF_OUT` = a folder, which receives `ours-t<i>.f32`.
/// The step marks of `BURITI_VIDEO_MARKS` are written as in every forward. One heavy job at a time.
#[test]
#[ignore]
fn a76_real_wan_forward_files() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let (Some(dir), Some(latent), Some(text), Some(out)) = (var("BURITI_TEST_WAN_DIR"), var("BURITI_TEST_WAN_REF_LATENT"), var("BURITI_TEST_WAN_REF_TEXT"), var("BURITI_TEST_WAN_REF_OUT")) else {
        println!("BURITI_TEST_WAN_DIR, BURITI_TEST_WAN_REF_LATENT, BURITI_TEST_WAN_REF_TEXT and BURITI_TEST_WAN_REF_OUT must be set: nothing to do");
        return;
    };
    let size = var("BURITI_TEST_WAN_SIZE").unwrap_or_else(|| "480x256".into());
    let (w, h) = size.split_once('x').map(|(a, b)| (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap())).expect("WxH");
    let frames = var("BURITI_TEST_WAN_FRAMES").and_then(|v| v.parse::<u32>().ok()).unwrap_or(9);
    let dims = super::pipeline::PipeSpec::WAN22_5B.dims(w, h, frames);
    let x = f32_file_read(Path::new(&latent), Some(dims.len())).expect("the latent file");
    let dim = 4096usize;
    let data = f32_file_read(Path::new(&text), None).expect("the text file");
    assert!(!data.is_empty() && data.len() % dim == 0, "the text file is not rows of {dim} values");
    let tokens = data.len() / dim;
    let text = TextEmbedding { data, tokens, dim };
    let ts: Vec<f32> = var("BURITI_TEST_WAN_REF_T").unwrap_or_else(|| "1000".into()).split(',').map(|s| s.trim().parse::<f32>().expect("a timestep")).collect();
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    let rms = |v: &[f32]| (v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>() / v.len().max(1) as f64).sqrt();
    println!("reference inputs: latent {} values ({} channels, {} frames, {} x {}), rms {:.4}; text {} rows of {} values; timesteps {:?}", x.len(), dims.c, dims.f, dims.h, dims.w, rms(&x), text.tokens, text.dim, ts);
    let cancel = AtomicBool::new(false);
    let l = RealLoader;
    let dit = l.denoiser(Path::new(&dir)).expect("the video model");
    for (i, &t) in ts.iter().enumerate() {
        let ft = super::sampler::frame_timesteps(dims.f, t, false);
        let at = std::time::Instant::now();
        let v = dit.forward(&x, dims, &ft, &text, &cancel).expect("one forward");
        assert_eq!(v.len(), x.len());
        assert!(v.iter().all(|a| a.is_finite()), "the velocity has values that are not finite");
        let name = format!("ours-t{i}.f32");
        f32_file_write(&out.join(&name), &v).expect("the output file");
        println!("forward {i}: timestep {t}, {:.1} s, velocity rms {:.4}, wrote {name}", at.elapsed().as_secs_f64(), rms(&v));
    }
}

// ------------------------------------------------------------------------------------------------ diagnosis of image-to-video (a76)

/// Catches `BURITI_PLANT_A76_VIDDIAG` 1 (frame-first layout), 2 (spread not centred), 3 (last frame left out), 4 (shape file with the
/// frames before the channels) and 5 (big-endian values): the two helpers behind the `BURITI_DIAG` line and `BURITI_VIDEO_LATENT_OUT`.
#[test]
fn a76_latent_frame_statistics_and_the_latent_file() {
    let d = LatentDims { c: 2, f: 3, h: 1, w: 2 };
    // frame f holds 10f + {1, 3} in channel 0 and 10f - {1, 3} in channel 1: mean 10f, spread sqrt(5), whatever the frame
    let mut x = vec![0f32; d.len()];
    for f in 0..d.f {
        let base = 10.0 * f as f32;
        x[d.index(0, f, 0, 0)] = base + 1.0;
        x[d.index(0, f, 0, 1)] = base + 3.0;
        x[d.index(1, f, 0, 0)] = base - 1.0;
        x[d.index(1, f, 0, 1)] = base - 3.0;
    }
    let s = super::pipeline::latent_frame_stats(&x, d);
    assert_eq!(s.len(), 3, "one pair per latent frame");
    for (f, (mean, spread)) in s.iter().enumerate() {
        assert!((mean - 10.0 * f as f64).abs() < 1e-9, "frame {f}: mean {mean}");
        assert!((spread - 5f64.sqrt()).abs() < 1e-9, "frame {f}: spread {spread}");
    }
    assert!(super::pipeline::latent_frame_stats(&x[1..], d).is_empty(), "data that does not match the shape gives nothing");

    let dir = scratch("a76-viddiag");
    let p = dir.join("z.f32");
    super::pipeline::latent_file_write(&p, &x, d).unwrap();
    let bytes = std::fs::read(&p).unwrap();
    assert_eq!(bytes.len(), d.len() * 4);
    assert_eq!(&bytes[..4], &[0u8, 0, 0x80, 0x3f], "the first value is 1.0, little-endian");
    let back: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(back, x);
    let shape = std::fs::read_to_string(dir.join("z.f32.txt")).unwrap();
    assert_eq!(shape.lines().next(), Some("2 3 1 2"), "C F H W");
    assert!(super::pipeline::latent_file_write(&p, &x[1..], d).is_err(), "values that do not match the shape are not written");
    let _ = std::fs::remove_dir_all(&dir);
}

/// One line of the a76 real-file tests: printed, appended to `file` and put on the disk before returning, and also sent to the step-mark
/// file of `BURITI_VIDEO_MARKS` when that is set. Called BEFORE each stage, so a computer that stops leaves the name of the stage.
fn a76_mark(file: &Path, at: std::time::Instant, what: &str) {
    use std::io::Write;
    let line = format!("{:8.1} s  {what}", at.elapsed().as_secs_f64());
    println!("{line}");
    real::step_mark(what);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(file) {
        let _ = writeln!(f, "{line}");
        let _ = f.sync_all();
    }
}

/// `BURITI_TEST_WAN_SIZE` (default 480x256) and `BURITI_TEST_WAN_FRAMES` (default 9) of the a76 diagnostic tests.
fn a76_size() -> (u32, u32, u32) {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let size = var("BURITI_TEST_WAN_SIZE").unwrap_or_else(|| "480x256".into());
    let (w, h) = size.split_once('x').map(|(a, b)| (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap())).expect("WxH");
    let frames = var("BURITI_TEST_WAN_FRAMES").and_then(|v| v.parse::<u32>().ok()).unwrap_or(9);
    assert!(w > 0 && h > 0 && w % 32 == 0 && h % 32 == 0, "the size must be a multiple of 32 pixels");
    assert!(frames >= 5 && (frames - 1) % 4 == 0, "the number of frames must be 4k+1 and at least 5");
    (w, h, frames)
}

fn a76_rms(v: &[f32]) -> f64 {
    (v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

fn a76_cos(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
    dot / (a76_rms(a) * a76_rms(b) * a.len().max(1) as f64).max(1e-30)
}

/// Mean absolute difference of two RGB pictures, of 255: overall, red, green, blue.
fn a76_mad(a: &[u8], b: &[u8]) -> [f64; 4] {
    let mut s = [0f64; 3];
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        s[i % 3] += (f64::from(*p) - f64::from(*q)).abs();
    }
    let n = (a.len() / 3).max(1) as f64;
    [(s[0] + s[1] + s[2]) / (3.0 * n), s[0] / n, s[1] / n, s[2] / n]
}

fn a76_ppm(path: &Path, w: u32, h: u32, rgb: &[u8]) {
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm.extend_from_slice(rgb);
    std::fs::write(path, ppm).unwrap();
}

/// The latent of a clip of `frames` copies of `scene`, by the encoder's own path for more than one frame (first frame alone, then
/// chunks of four).
fn a76_encode_static(vae: &super::wanvae::WanVae<'_>, scene: &[u8], w: u32, h: u32, frames: u32, cancel: &AtomicBool, mark: &dyn Fn(&str)) -> super::wanvae::Latents {
    let mut rgb = Vec::with_capacity(scene.len() * frames as usize);
    for _ in 0..frames {
        rgb.extend_from_slice(scene);
    }
    let clip = Frames { n: frames as usize, h: h as usize, w: w as usize, rgb };
    vae.encode(&clip, &mut |done, all| mark(&format!("A76-VAE encoder: chunk {done} of {all} done")), cancel).expect("the static clip encoded")
}

/// a76, real weights (`BURITI_TEST_WAN_DIR`), measurement only, experiment A of the image-to-video review: the VAE ALONE on a clip that
/// does not move. No transformer, no text encoder. The drawn scene (`test_scene`) is repeated over `BURITI_TEST_WAN_FRAMES` frames
/// (default 9) at `BURITI_TEST_WAN_SIZE` (default 480x256), encoded by `WanVae::encode` (the path for more than one frame, which the
/// product never uses: it encodes one picture), decoded, and EVERY output frame is compared with the input. A correct temporal VAE gives
/// back the same picture on every frame. `BURITI_TEST_WAN_OUT` (a folder) receives `z_static.f32` (+ `.txt`, the shape), the input and
/// three frames as PPM, and `a76-vae-stages.txt` (one line on the disk before each stage). `BURITI_TEST_WAN_VAE_REPEAT=1` also decodes a
/// latent made of the frame-0 latent repeated over every latent frame (a second decode). One heavy job at a time.
#[test]
#[ignore]
fn a76_real_wan_vae_static() {
    use super::wanvae::{plan_tiling, Latents, WanVae, WanVaeCfg};
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(dir) = var("BURITI_TEST_WAN_DIR") else {
        println!("BURITI_TEST_WAN_DIR must be set: nothing to do");
        return;
    };
    let dir = PathBuf::from(dir);
    let out = PathBuf::from(var("BURITI_TEST_WAN_OUT").unwrap_or_else(|| std::env::temp_dir().to_string_lossy().into_owned()));
    std::fs::create_dir_all(&out).unwrap();
    let (w, h, frames) = a76_size();
    let dims = super::pipeline::PipeSpec::WAN22_5B.dims(w, h, frames);
    let at = std::time::Instant::now();
    let marks = out.join("a76-vae-stages.txt");
    let mark = |s: &str| a76_mark(&marks, at, s);
    mark(&format!("A76-VAE START {w}x{h}, {frames} identical frames, latent {} x {} x {} x {}", dims.c, dims.f, dims.h, dims.w));
    let scene = test_scene(w, h);
    a76_ppm(&out.join("a76-vae-input.ppm"), w, h, &scene);
    let cancel = AtomicBool::new(false);

    mark("A76-VAE stage: open the VAE file and check its tensors");
    let weights = crate::imagegen::weights::Weights::open(&dir.join(real::VAE_FILE)).expect("the VAE file");
    let vae = WanVae::new(&weights, WanVaeCfg::wan22()).expect("the VAE tensors");

    mark("A76-VAE stage: encode the static clip (first frame alone, then chunks of four)");
    let t0 = std::time::Instant::now();
    let lat = a76_encode_static(&vae, &scene, w, h, frames, &cancel, &mark);
    println!("A76-VAE encoder: {:.1} s", t0.elapsed().as_secs_f64());
    assert_eq!((lat.z, lat.t, lat.h, lat.w), (dims.c, dims.f, dims.h, dims.w), "the latent has the shape of the clip");
    assert_eq!(lat.data.len(), dims.len());
    assert!(lat.data.iter().all(|v| v.is_finite()), "the latent has values that are not finite");

    mark("A76-VAE stage: write z_static.f32");
    super::pipeline::latent_file_write(&out.join("z_static.f32"), &lat.data, dims).expect("the latent file");
    let hw = dims.frame_len();
    let frame_of = |data: &[f32], f: usize| -> Vec<f32> {
        let mut o = Vec::with_capacity(dims.c * hw);
        for c in 0..dims.c {
            let a = dims.index(c, f, 0, 0);
            o.extend_from_slice(&data[a..a + hw]);
        }
        o
    };
    let z_first = frame_of(&lat.data, 0);
    for (f, (mean, spread)) in super::pipeline::latent_frame_stats(&lat.data, dims).iter().enumerate() {
        let zf = frame_of(&lat.data, f);
        let diff: Vec<f32> = zf.iter().zip(&z_first).map(|(a, b)| a - b).collect();
        println!("A76-VAE latent frame {f}: mean {mean:.3}, spread {spread:.3}, rms {:.3}; against latent frame 0: rms of the difference {:.3}, cosine {:.3}", a76_rms(&zf), a76_rms(&diff), a76_cos(&zf, &z_first));
    }

    let (total, avail) = crate::fit::machine_ram(0);
    let tiling = plan_tiling(&vae.cfg, dims.h, dims.w, real::vae_budget_bytes(total, avail));
    // decodes one latent and prints the difference of every frame to the input; returns the frames that are over the bound
    let bound = 6.0f64;
    let decode_and_compare = |tag: &str, l: &Latents| -> Vec<usize> {
        mark(&format!("A76-VAE stage: decode ({tag}), {} latent frames", l.t));
        let t1 = std::time::Instant::now();
        let fr = vae.decode(l, tiling, &mut |done, all| mark(&format!("A76-VAE decoder ({tag}): latent frame {done} of {all} done")), &cancel).expect("the latent decoded");
        println!("A76-VAE decoder ({tag}): {:.1} s", t1.elapsed().as_secs_f64());
        assert_eq!((fr.n, fr.h, fr.w), (frames as usize, h as usize, w as usize), "the decoded clip has the size of the input");
        let one = scene.len();
        let mut off = Vec::new();
        for (i, f) in fr.rgb.chunks_exact(one).enumerate() {
            let m = a76_mad(&scene, f);
            println!("A76-VAE {tag} frame {i}: mean absolute difference to the input {:.2} of 255 (red {:.2}, green {:.2}, blue {:.2})", m[0], m[1], m[2], m[3]);
            if m[0] >= bound {
                off.push(i);
            }
        }
        let last = frames as usize - 1;
        for i in [0, last / 2, last] {
            a76_ppm(&out.join(format!("a76-vae-{tag}-f{i}.ppm")), w, h, &fr.rgb[i * one..(i + 1) * one]);
        }
        off
    };
    let off = decode_and_compare("static", &lat);
    if off.is_empty() {
        println!("A76-VAE VERDICT static: clean, every frame is under {bound} of 255 (the bound is a guess; frame 0 alone measured 0.4 to 2.5 before)");
    } else {
        println!("A76-VAE VERDICT static: frames {off:?} are at or over {bound} of 255 (the bound is a guess): the temporal part of the VAE does not hold a still picture");
    }

    if var("BURITI_TEST_WAN_VAE_REPEAT").as_deref() == Some("1") {
        // the latent of frame 0 on every latent frame: not what the encoder gives for a still clip, only a second view of the decoder
        let mut data = vec![0f32; dims.len()];
        for c in 0..dims.c {
            let from = dims.index(c, 0, 0, 0);
            for f in 0..dims.f {
                let to = dims.index(c, f, 0, 0);
                data[to..to + hw].copy_from_slice(&lat.data[from..from + hw]);
            }
        }
        let rep = Latents { z: dims.c, t: dims.f, h: dims.h, w: dims.w, data };
        let off = decode_and_compare("repeat", &rep);
        println!("A76-VAE VERDICT repeat (frame-0 latent on every latent frame; a correct decoder need NOT give a clean clip here): frames at or over {bound} of 255: {off:?}");
    }
    mark("A76-VAE END");
}

/// a76, real weights (`BURITI_TEST_WAN_DIR`), measurement only, experiment B of the image-to-video review: does the transformer USE a
/// clean first frame? Six single forwards, no sampling loop, no guidance. `z_static` (the latent of the still clip, read from
/// `<BURITI_TEST_WAN_OUT>/z_static.f32`, or encoded here when the file is missing) is the known clean latent; with noise of seed 42 and
/// sigma 0.3 and 0.7, three inputs: (a) image-to-video: latent frame 0 clean, the others noised, timesteps `[0, t, t]`; (b) every frame
/// noised, `[t, t, t]`; (c) frame 0 clean, `[t, t, t]`. On latent frames 1 and later ONLY: the distance of `x - sigma v` to `z_static`
/// and the cosine of `v` with `noise - z_static`. A model that uses the clean frame does clearly better in (a) than in (b), most at
/// sigma 0.7, because the answer (a still picture) is in frame 0. Same size and frame variables as `a76_real_wan_vae_static`;
/// `BURITI_TEST_WAN_PROMPT` replaces the default prompt. Marks in `<out>/a76-cond-stages.txt`. One heavy job at a time.
#[test]
#[ignore]
fn a76_real_wan_conditioning() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(dir) = var("BURITI_TEST_WAN_DIR") else {
        println!("BURITI_TEST_WAN_DIR must be set: nothing to do");
        return;
    };
    let dir = PathBuf::from(dir);
    let out = PathBuf::from(var("BURITI_TEST_WAN_OUT").unwrap_or_else(|| std::env::temp_dir().to_string_lossy().into_owned()));
    std::fs::create_dir_all(&out).unwrap();
    let (w, h, frames) = a76_size();
    let dims = super::pipeline::PipeSpec::WAN22_5B.dims(w, h, frames);
    assert!(dims.f >= 2, "at least two latent frames are needed");
    let at = std::time::Instant::now();
    let marks = out.join("a76-cond-stages.txt");
    let mark = |s: &str| a76_mark(&marks, at, s);
    mark(&format!("A76-COND START {w}x{h}, {frames} frames, latent {} x {} x {} x {}, {} tokens", dims.c, dims.f, dims.h, dims.w, dims.f * (dims.h / 2) * (dims.w / 2)));
    let cancel = AtomicBool::new(false);
    let l = RealLoader;

    let zfile = out.join("z_static.f32");
    let z: Vec<f32> = if zfile.is_file() {
        mark("A76-COND stage: read z_static.f32");
        f32_file_read(&zfile, Some(dims.len())).expect("z_static.f32 of this size and number of frames")
    } else {
        mark("A76-COND stage: z_static.f32 is missing; open the VAE and encode the static clip");
        let weights = crate::imagegen::weights::Weights::open(&dir.join(real::VAE_FILE)).expect("the VAE file");
        let vae = super::wanvae::WanVae::new(&weights, super::wanvae::WanVaeCfg::wan22()).expect("the VAE tensors");
        let lat = a76_encode_static(&vae, &test_scene(w, h), w, h, frames, &cancel, &mark);
        assert_eq!((lat.z, lat.t, lat.h, lat.w), (dims.c, dims.f, dims.h, dims.w), "the latent has the shape of the clip");
        super::pipeline::latent_file_write(&zfile, &lat.data, dims).expect("the latent file");
        lat.data
    };
    assert_eq!(z.len(), dims.len());
    println!("A76-COND z_static: {} values, rms {:.3}", z.len(), a76_rms(&z));

    mark("A76-COND stage: open the text encoder and read the prompt");
    let prompt = var("BURITI_TEST_WAN_PROMPT").unwrap_or_else(|| "a red ball rolling on green grass, sunny day".into());
    let text = {
        let te = l.text_encoder(&dir).expect("the text encoder");
        te.encode(&prompt, &cancel).expect("the prompt encoded")
    };
    println!("A76-COND text: {} tokens of {} values", text.tokens, text.dim);

    let noise = super::sampler::initial_noise(42, dims);
    let hw = dims.frame_len();
    // latent frames 1 and later of a `[C][F][H][W]` block, as `[C][F-1][H][W]`
    let tail = |v: &[f32]| -> Vec<f32> {
        let n = (dims.f - 1) * hw;
        let mut o = Vec::with_capacity(dims.c * n);
        for c in 0..dims.c {
            let a = dims.index(c, 1, 0, 0);
            o.extend_from_slice(&v[a..a + n]);
        }
        o
    };
    // one latent frame over all channels
    let frame_of = |v: &[f32], f: usize| -> Vec<f32> {
        let mut o = Vec::with_capacity(dims.c * hw);
        for c in 0..dims.c {
            let a = dims.index(c, f, 0, 0);
            o.extend_from_slice(&v[a..a + hw]);
        }
        o
    };
    let want: Vec<f32> = noise.iter().zip(&z).map(|(n, a)| n - a).collect();
    let want_tail = tail(&want);
    let z_tail = tail(&z);

    mark("A76-COND stage: open the video model");
    let dit = l.denoiser(&dir).expect("the video model");
    // per sigma, per case (a, b, c): distance after the one-step estimate, cosine
    let mut table: Vec<(f32, [(f64, f64); 3])> = Vec::new();
    for sigma in [0.3f32, 0.7] {
        let t = super::sampler::timestep_of(sigma);
        let noised: Vec<f32> = z.iter().zip(&noise).map(|(a, n)| (1.0 - sigma) * a + sigma * n).collect();
        let mut clean_first = noised.clone();
        super::sampler::blend_first_frame(&mut clean_first, &z, dims);
        let cases: [(&str, &str, &Vec<f32>, Vec<f32>); 3] = [
            ("a", "frame 0 clean, timesteps [0, t, ..]", &clean_first, super::sampler::frame_timesteps(dims.f, t, true)),
            ("b", "every frame noised, timesteps [t, t, ..]", &noised, super::sampler::frame_timesteps(dims.f, t, false)),
            ("c", "frame 0 clean, timesteps [t, t, ..]", &clean_first, super::sampler::frame_timesteps(dims.f, t, false)),
        ];
        let mut row = [(0f64, 0f64); 3];
        for (k, (id, what, x, ft)) in cases.iter().enumerate() {
            mark(&format!("A76-COND stage: forward sigma {sigma} case ({id}) {what}"));
            let t1 = std::time::Instant::now();
            let v = dit.forward(x.as_slice(), dims, ft, &text, &cancel).expect("one forward");
            let secs = t1.elapsed().as_secs_f64();
            assert_eq!(v.len(), x.len());
            assert!(v.iter().all(|a| a.is_finite()), "the velocity has values that are not finite");
            let est: Vec<f32> = x.iter().zip(&v).map(|(a, vi)| a - sigma * vi).collect();
            let (x_tail, v_tail, est_tail) = (tail(x.as_slice()), tail(&v), tail(&est));
            let before: Vec<f32> = x_tail.iter().zip(&z_tail).map(|(a, b)| a - b).collect();
            let after: Vec<f32> = est_tail.iter().zip(&z_tail).map(|(a, b)| a - b).collect();
            let cos = a76_cos(&v_tail, &want_tail);
            let per = (dims.f - 1) * hw;
            let cs: Vec<f64> = (0..dims.c).map(|c| a76_cos(&v_tail[c * per..(c + 1) * per], &want_tail[c * per..(c + 1) * per])).collect();
            let lo = cs.iter().fold(f64::MAX, |m, c| m.min(*c));
            let by_frame: Vec<String> = (1..dims.f).map(|f| format!("{:.3}", a76_cos(&frame_of(&v, f), &frame_of(&want, f)))).collect();
            println!(
                "A76-COND sigma {sigma} (timestep {t}) case ({id}) {what}: {secs:.1} s; latent frames 1 and later: distance to z_static before {:.3}, after one estimate {:.3}; cosine with the true velocity {cos:.3} (per latent frame [{}]); lowest cosine of a channel {lo:.3}; velocity rms {:.3}, wanted {:.3}",
                a76_rms(&before),
                a76_rms(&after),
                by_frame.join(", "),
                a76_rms(&v_tail),
                a76_rms(&want_tail)
            );
            row[k] = (a76_rms(&after), cos);
        }
        table.push((sigma, row));
    }
    // the reading: (a) against (b) at each sigma. The limits are guesses, stated here: "better" = the cosine is at least 0.03 higher AND
    // the distance after is at most 0.9 of the control's; "equal" = the cosine within 0.01 and the distance within 3%.
    let mut notes = Vec::new();
    let (mut better, mut equal, mut worse) = (0, 0, 0);
    for (sigma, row) in &table {
        let ((da, ca), (db, cb), (dc, cc)) = (row[0], row[1], row[2]);
        let ratio = da / db.max(1e-30);
        let kind = if ca - cb >= 0.03 && ratio <= 0.9 {
            better += 1;
            "better"
        } else if (ca - cb).abs() < 0.01 && (ratio - 1.0).abs() < 0.03 {
            equal += 1;
            "equal"
        } else if ca < cb && ratio > 1.0 {
            worse += 1;
            "worse"
        } else {
            "unclear"
        };
        notes.push(format!("sigma {sigma}: (a) is {kind} than (b) (cosine {ca:.3} against {cb:.3}, distance {da:.3} against {db:.3}); (c) cosine {cc:.3}, distance {dc:.3}"));
    }
    let reading = if better == table.len() || (better > 0 && worse == 0 && equal == 0) {
        "the clean first frame is USED (conditioning works on a single forward)"
    } else if equal == table.len() {
        "the clean first frame is IGNORED ((a) equals the control)"
    } else if worse > 0 && better == 0 {
        "the clean first frame makes the answer WORSE"
    } else {
        "no clear reading (the limits are guesses: read the numbers)"
    };
    println!("A76-COND READING: {reading}; {}", notes.join("; "));
    mark("A76-COND END");
}
