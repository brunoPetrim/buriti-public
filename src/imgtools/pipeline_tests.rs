//! Tests of the two pipelines with FAKE networks (a closure behind the `Net` trait), of the memory estimate, of the output files and of
//! `execute` end to end (the picture is decoded for real, in process under `cfg(test)`). NOTHING here ran on a real ONNX model.
//!
//! Planted defects (`BURITI_PLANT_A56_IMGTOOLS=<n>`; run the family with the filter `a56_imgtools_`):
//!   1 wrong mean and std (`pixels_tests`, `a56_imgtools_removebg_input_*` here)      2 red and blue swapped (the same tests, and the tile input)
//!   3 the mask is not resized back (`a56_imgtools_removebg_*`)                       4 the alpha is inverted (`a56_imgtools_removebg_*`)
//!   5 the overlap weights are wrong (`tiling_tests`: the weights of two neighbours)  6 the tiles are not normalised (`tiling_tests`, the seam test)
//!   7 the last tile is one pixel short (`tiling_tests`, the seam test)               8 a result overwrites a file (`a56_imgtools_write_unique_*`)
//!   9 the memory estimate forgets the accumulators (`a56_imgtools_estimate_*`)       10 the 2x result stays 4x (`a56_imgtools_upscale_scale_2_*`)

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::api::{execute, Work};
use super::catalog::Kind;
use super::net::{Net, NetLoader};
use super::outfile::{safe_stem, write_unique};
use super::{pngout, removebg, upscale, NET_SCALE, U2_SIDE};
use crate::errcode::code_of;
use crate::v1_images::{tests::png_bytes, Rgb};

pub(crate) const PLANTS: &[(u32, &str)] = &[
    (1, "wrong mean and std"),
    (2, "red and blue swapped"),
    (3, "mask not resized back"),
    (4, "alpha inverted"),
    (5, "overlap weights wrong"),
    (6, "tiles not normalised"),
    (7, "last tile one pixel short"),
    (8, "a result overwrites a file"),
    (9, "memory estimate too small"),
    (10, "2x result stays 4x"),
];

type Out = Result<(Vec<f32>, Vec<usize>), String>;

/// A network made of a closure. `seen` keeps the last input it was given.
struct Fake {
    f: Box<dyn Fn(&[f32], [usize; 4]) -> Out + Send + Sync>,
    fixed: Option<(usize, usize)>,
    seen: Mutex<Option<(Vec<f32>, [usize; 4])>>,
}

impl Fake {
    fn new(f: impl Fn(&[f32], [usize; 4]) -> Out + Send + Sync + 'static) -> Fake {
        Fake { f: Box::new(f), fixed: None, seen: Mutex::new(None) }
    }
}

impl Net for Fake {
    fn infer(&self, input: Vec<f32>, shape: [usize; 4], _cancel: &AtomicBool) -> Out {
        *self.seen.lock().unwrap() = Some((input.clone(), shape));
        (self.f)(&input, shape)
    }
    fn fixed_size(&self) -> Option<(usize, usize)> {
        self.fixed
    }
}

/// The identity "model" of the upscaler: every pixel becomes a 4 x 4 block of itself (what a perfect nearest-neighbour x4 network does).
fn nearest_x4(input: &[f32], s: [usize; 4]) -> Out {
    let (h, w) = (s[2], s[3]);
    let (oh, ow) = (h * 4, w * 4);
    let mut out = vec![0f32; 3 * oh * ow];
    for c in 0..3 {
        for y in 0..oh {
            for x in 0..ow {
                out[(c * oh + y) * ow + x] = input[(c * h + y / 4) * w + x / 4];
            }
        }
    }
    Ok((out, vec![1, 3, oh, ow]))
}

/// The fused map of the background model: the left half of the 320 x 320 square high, the right half low (not in 0..1: the min-max matters).
fn left_half(_input: &[f32], _s: [usize; 4]) -> Out {
    let mut v = vec![-5.0f32; U2_SIDE * U2_SIDE];
    for y in 0..U2_SIDE {
        for x in 0..U2_SIDE / 2 {
            v[y * U2_SIDE + x] = 5.0;
        }
    }
    Ok((v, vec![1, 1, U2_SIDE, U2_SIDE]))
}

fn picture(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Rgb {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&f(x, y));
        }
    }
    Rgb { w, h, data }
}

fn nearest_x4_of(img: &Rgb) -> Vec<u8> {
    let (ow, oh) = (img.w * 4, img.h * 4);
    let mut out = Vec::with_capacity(ow * oh * 3);
    for y in 0..oh {
        for x in 0..ow {
            let at = ((y / 4) * img.w + x / 4) * 3;
            out.extend_from_slice(&img.data[at..at + 3]);
        }
    }
    out
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-a56-imgtools-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

// ------------------------------------------------------------------------------------------------ background removal

#[test]
fn a56_imgtools_removebg_input_is_what_the_model_expects() {
    // a uniform (51, 102, 204) picture: the network sees 1 x 3 x 320 x 320, RGB, ImageNet-normalised
    let im = picture(8, 6, |_, _| [51, 102, 204]);
    let net = Fake::new(left_half);
    removebg::remove_background(&im, &net, &no_cancel()).unwrap();
    let (input, shape) = net.seen.lock().unwrap().clone().unwrap();
    assert_eq!(shape, [1, 3, U2_SIDE, U2_SIDE]);
    let plane = U2_SIDE * U2_SIDE;
    assert_eq!(input.len(), 3 * plane);
    let want = [(0.25f32 - 0.485) / 0.229, (0.5f32 - 0.456) / 0.224, (1.0f32 - 0.406) / 0.225];
    for c in 0..3 {
        assert!((input[c * plane + 17] - want[c]).abs() < 1e-5, "channel {c}: {}", input[c * plane + 17]);
    }
}

#[test]
fn a56_imgtools_removebg_alpha_follows_the_mask_at_the_size_of_the_picture() {
    let im = picture(8, 6, |x, y| [x as u8 * 10, y as u8 * 10, 99]);
    let net = Fake::new(left_half);
    let r = removebg::remove_background(&im, &net, &no_cancel()).unwrap();
    assert_eq!(r.alpha.len(), 8 * 6, "the mask must be resized back to the picture");
    assert_eq!(r.rgba.len(), 8 * 6 * 4);
    for y in 0..6 {
        for x in 0..8 {
            let a = r.alpha[y * 8 + x];
            assert_eq!(a, if x < 4 { 255 } else { 0 }, "({x},{y})"); // the left half is foreground: opaque, not inverted
            let p = &r.rgba[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
            // a70: under full transparency the colour is erased, so the removed background cannot be brought back
            let want = if a == 0 { &[0u8; 3][..] } else { &im.data[(y * 8 + x) * 3..(y * 8 + x) * 3 + 3] };
            assert_eq!(&p[0..3], want, "the colours of what is kept are untouched");
            assert_eq!(p[3], a);
        }
    }
}

#[test]
fn a56_imgtools_removebg_refuses_a_bad_output_and_honours_cancel() {
    let im = picture(4, 4, |_, _| [1, 2, 3]);
    let short = Fake::new(|_, _| Ok((vec![0.0; 10], vec![1, 1, 2, 5])));
    assert!(removebg::remove_background(&im, &short, &no_cancel()).is_err());
    let flag = AtomicBool::new(true);
    let e = removebg::remove_background(&im, &Fake::new(left_half), &flag).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_cancelled"));
}

// ------------------------------------------------------------------------------------------------ upscaling

#[test]
fn a56_imgtools_upscale_through_an_identity_model_has_no_seam() {
    // a gradient of 37 x 29 (not a multiple of the tile), tiles of 16 with an overlap of 16 -> capped to 7: many overlaps
    let im = picture(37, 29, |x, y| [(x * 6) as u8, (y * 8) as u8, ((x + y) * 3) as u8]);
    let net = Fake::new(nearest_x4);
    let calls = Mutex::new((0usize, 0usize));
    let out = upscale::upscale(&im, &net, &upscale::Options { tile: 16, scale: 4 }, &no_cancel(), &|d, t| *calls.lock().unwrap() = (d, t)).unwrap();
    assert_eq!((out.w, out.h), (37 * 4, 29 * 4));
    assert_eq!(out.data, nearest_x4_of(&im), "the blended tiles differ from the whole picture: a seam, a gap or a wrong weight");
    let (d, t) = *calls.lock().unwrap();
    assert!(t > 4 && d == t, "progress must end at the total: {d}/{t}");
}

#[test]
fn a56_imgtools_upscale_with_a_single_tile_and_with_a_fixed_size_network() {
    let im = picture(10, 7, |x, y| [(x * 20) as u8, (y * 30) as u8, 7]);
    // the whole picture in one tile
    let net = Fake::new(nearest_x4);
    let out = upscale::upscale(&im, &net, &upscale::Options { tile: 64, scale: 4 }, &no_cancel(), &|_, _| {}).unwrap();
    assert_eq!(out.data, nearest_x4_of(&im));
    // a network that takes 16 x 16 only: the picture is padded with its edge, the result cropped
    let mut fixed = Fake::new(|i, s| {
        assert_eq!((s[2], s[3]), (16, 16));
        nearest_x4(i, s)
    });
    fixed.fixed = Some((16, 16));
    let out = upscale::upscale(&im, &fixed, &upscale::Options { tile: 64, scale: 4 }, &no_cancel(), &|_, _| {}).unwrap();
    assert_eq!(out.data, nearest_x4_of(&im));
}

#[test]
fn a56_imgtools_upscale_scale_2_gives_twice_the_size_and_keeps_the_colour() {
    let im = picture(9, 6, |_, _| [200, 100, 50]);
    let out = upscale::upscale(&im, &Fake::new(nearest_x4), &upscale::Options { tile: 8, scale: 2 }, &no_cancel(), &|_, _| {}).unwrap();
    assert_eq!((out.w, out.h), (18, 12));
    assert!(out.data.chunks_exact(3).all(|p| p == [200, 100, 50]));
}

#[test]
fn a56_imgtools_upscale_refuses_bad_options_and_bad_output() {
    let im = picture(8, 8, |_, _| [1, 1, 1]);
    assert!(upscale::upscale(&im, &Fake::new(nearest_x4), &upscale::Options { tile: 8, scale: 3 }, &no_cancel(), &|_, _| {}).is_err());
    let wrong = Fake::new(|_, s| Ok((vec![0.0; 3 * s[2] * s[3]], vec![1, 3, s[2], s[3]]))); // a network that does not scale
    assert!(upscale::upscale(&im, &wrong, &upscale::Options { tile: 8, scale: 4 }, &no_cancel(), &|_, _| {}).is_err());
}

#[test]
fn a56_imgtools_upscale_stops_between_tiles() {
    let im = picture(40, 40, |_, _| [9, 9, 9]);
    let flag = AtomicBool::new(false);
    let seen = std::sync::Arc::new(Mutex::new(0usize));
    let seen2 = seen.clone();
    let net = Fake::new(move |i, s| {
        *seen2.lock().unwrap() += 1;
        nearest_x4(i, s)
    });
    // cancel from the progress callback after the first tile
    let e = upscale::upscale(&im, &net, &upscale::Options { tile: 16, scale: 4 }, &flag, &|d, _| {
        if d >= 1 {
            flag.store(true, Ordering::SeqCst);
        }
    })
    .unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_cancelled"));
    assert_eq!(*seen.lock().unwrap(), 1, "no tile may run after the cancel");
}

// ------------------------------------------------------------------------------------------------ memory

#[test]
fn a56_imgtools_estimate_counts_the_accumulators_and_the_output() {
    let (w, h) = (1000usize, 1000usize); // large enough that the tile is small next to the output buffers
    let (ow, oh) = (w * NET_SCALE, h * NET_SCALE);
    // what the stitcher holds for certain: 3 f32 per output pixel, one f32 weight, and the final bytes
    let floor = (ow * oh * 3 * 4 + ow * oh * 4 + ow * oh * 3) as u64;
    assert!(upscale::estimate_bytes(w, h, 64) >= floor, "the estimate is below what the stitcher allocates");
    // and it grows with the tile
    assert!(upscale::estimate_bytes(w, h, 128) > upscale::estimate_bytes(w, h, 64));
}

#[test]
fn a56_imgtools_choose_tile_follows_the_budget() {
    // plenty of memory: the smallest choice that covers the longest side (100 px -> 128)
    assert_eq!(upscale::choose_tile(100, 80, u64::MAX, None), Ok(128));
    // the user's cap
    assert_eq!(upscale::choose_tile(1000, 800, u64::MAX, Some(64)), Ok(64));
    // a budget that fits tile 96 and not tile 128
    let b = upscale::estimate_bytes(2000, 1000, 96);
    assert_eq!(upscale::choose_tile(2000, 1000, b, None), Ok(96));
    // a budget that fits nothing
    let e = upscale::choose_tile(2000, 1000, 1000, None).unwrap_err();
    assert_eq!(e.1, 1000);
    assert!(e.0 > 1000);
}

// ------------------------------------------------------------------------------------------------ files

#[test]
fn a56_imgtools_safe_stem() {
    assert_eq!(safe_stem("photo 1.JPG"), "photo_1");
    assert_eq!(safe_stem("../../x/evil.name.png"), "evil.name");
    assert_eq!(safe_stem("a\\b\\c.png"), "c");
    assert_eq!(safe_stem(".hidden.png"), "hidden");
    assert_eq!(safe_stem(""), "image");
    assert_eq!(safe_stem("..."), "image");
    assert_eq!(safe_stem(&"x".repeat(200)).len(), 60);
}

#[test]
fn a56_imgtools_write_unique_never_overwrites() {
    let dir = tmpdir("unique");
    std::fs::write(dir.join("p_nobg.png"), b"keep").unwrap();
    let a = write_unique(&dir, "p", "_nobg", "png", b"one").unwrap();
    assert_eq!(a.file_name().unwrap().to_string_lossy(), "p_nobg_2.png");
    let b = write_unique(&dir, "p", "_nobg", "png", b"two").unwrap();
    assert_eq!(b.file_name().unwrap().to_string_lossy(), "p_nobg_3.png");
    assert_eq!(std::fs::read(dir.join("p_nobg.png")).unwrap(), b"keep");
    assert_eq!(std::fs::read(&a).unwrap(), b"one");
    assert_eq!(std::fs::read(&b).unwrap(), b"two");
    assert!(write_unique(&dir.join("missing"), "p", "", "png", b"x").is_err());
}

#[test]
fn a56_imgtools_png_output_is_a_real_png_with_alpha() {
    let rgba = [1u8, 2, 3, 0, 4, 5, 6, 255];
    let bytes = pngout::encode_rgba(&rgba, 2, 1).unwrap();
    assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    assert_eq!(bytes[25], 6, "IHDR colour type 6 = RGBA"); // 8 signature + 4 length + 4 type + 4 width + 4 height + 1 depth
    let mut r = png::Decoder::new(std::io::Cursor::new(&bytes)).read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!((info.width, info.height, info.color_type), (2, 1, png::ColorType::Rgba));
    assert_eq!(&buf[..8], &rgba);
    let g = pngout::encode_gray(&[0, 255], 2, 1).unwrap();
    assert_eq!(g[25], 0, "IHDR colour type 0 = grey");
    assert!(pngout::encode_rgba(&rgba, 3, 1).is_err());
    assert!(pngout::encode_rgb(&[0; 5], 2, 1).is_err());
}

// ------------------------------------------------------------------------------------------------ execute end to end

struct FakeLoader(fn(&[f32], [usize; 4]) -> Out);

impl NetLoader for FakeLoader {
    fn load(&self, _file: &std::path::Path) -> Result<Box<dyn Net>, String> {
        let f = self.0;
        Ok(Box::new(Fake::new(f)))
    }
}

struct BadLoader;

impl NetLoader for BadLoader {
    fn load(&self, _file: &std::path::Path) -> Result<Box<dyn Net>, String> {
        Err("onnx: unsupported operator Foo".to_string())
    }
}

fn png_of(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
    let p = picture(w, h, f);
    png_bytes(w as u32, h as u32, png::ColorType::Rgb, png::BitDepth::Eight, &p.data)
}

fn work(kind: Kind, bytes: Vec<u8>, dir: &std::path::Path) -> Work {
    Work { kind, model: "u2netp", bytes: std::sync::Arc::new(bytes), stem: "pic".into(), out_dir: dir.to_path_buf(), model_file: PathBuf::from("unused.onnx"), scale: 4, tile: None, keep_mask: false, budget: 1 << 30 }
}

fn read_png(p: &std::path::Path) -> (png::OutputInfo, Vec<u8>) {
    let mut r = png::Decoder::new(std::io::Cursor::new(std::fs::read(p).unwrap())).read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info, buf)
}

#[test]
fn a56_imgtools_execute_removebg_writes_an_rgba_png_and_the_mask() {
    let dir = tmpdir("exec-bg");
    let mut w = work(Kind::RemoveBg, png_of(8, 6, |x, y| [x as u8 * 30, y as u8 * 30, 5]), &dir);
    w.keep_mask = true;
    let steps = Mutex::new(Vec::new());
    let o = execute(&w, &FakeLoader(left_half), &no_cancel(), &|d, t| steps.lock().unwrap().push((d, t))).unwrap();
    assert_eq!(o.result.file_name().unwrap().to_string_lossy(), "pic_nobg.png");
    assert_eq!((o.w, o.h), (8, 6));
    let (info, px) = read_png(&o.result);
    assert_eq!((info.width, info.height, info.color_type), (8, 6, png::ColorType::Rgba));
    for x in 0..8 {
        assert_eq!(px[x * 4 + 3], if x < 4 { 255 } else { 0 }, "alpha at x={x}");
    }
    assert_eq!(&px[0..3], &[0, 0, 5]);
    let m = o.mask.unwrap();
    assert_eq!(m.file_name().unwrap().to_string_lossy(), "pic_mask.png");
    let (mi, mp) = read_png(&m);
    assert_eq!((mi.color_type, mp.len()), (png::ColorType::Grayscale, 48));
    assert_eq!(steps.lock().unwrap().last(), Some(&(3, 3)));
    // a second run does not touch the first result
    let o2 = execute(&w, &FakeLoader(left_half), &no_cancel(), &|_, _| {}).unwrap();
    assert_eq!(o2.result.file_name().unwrap().to_string_lossy(), "pic_nobg_2.png");
    assert!(o.result.is_file());
}

#[test]
fn a56_imgtools_execute_upscale_writes_a_png_of_the_right_size() {
    let dir = tmpdir("exec-up");
    let src = picture(21, 13, |x, y| [(x * 10) as u8, (y * 15) as u8, 40]);
    let bytes = png_bytes(21, 13, png::ColorType::Rgb, png::BitDepth::Eight, &src.data);
    let mut w = work(Kind::Upscale, bytes.clone(), &dir);
    w.tile = Some(32);
    let o = execute(&w, &FakeLoader(nearest_x4), &no_cancel(), &|_, _| {}).unwrap();
    assert_eq!(o.result.file_name().unwrap().to_string_lossy(), "pic_x4.png");
    let (info, px) = read_png(&o.result);
    assert_eq!((info.width, info.height), (84, 52));
    assert_eq!(px, nearest_x4_of(&src));
    w.scale = 2;
    let o = execute(&w, &FakeLoader(nearest_x4), &no_cancel(), &|_, _| {}).unwrap();
    assert_eq!(o.result.file_name().unwrap().to_string_lossy(), "pic_x2.png");
    let (info, _) = read_png(&o.result);
    assert_eq!((info.width, info.height), (42, 26), "scale 2 must be a 2x picture, not the 4x one");
}

#[test]
fn a56_imgtools_execute_refuses_what_does_not_fit_or_does_not_decode() {
    let dir = tmpdir("exec-refuse");
    // too little memory
    let mut w = work(Kind::Upscale, png_of(64, 64, |_, _| [1, 2, 3]), &dir);
    w.budget = 1000;
    let e = execute(&w, &FakeLoader(nearest_x4), &no_cancel(), &|_, _| {}).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_imgt_memory"));
    let mut w = work(Kind::RemoveBg, png_of(64, 64, |_, _| [1, 2, 3]), &dir);
    w.budget = 1000;
    assert_eq!(code_of(&execute(&w, &FakeLoader(left_half), &no_cancel(), &|_, _| {}).unwrap_err()).as_deref(), Some("err_imgt_memory"));
    // a picture above the limit of the upscaler (1500 x 1500 = 2.25 megapixels)
    let w = work(Kind::Upscale, png_of(1500, 1500, |_, _| [0, 0, 0]), &dir);
    let e = execute(&w, &FakeLoader(nearest_x4), &no_cancel(), &|_, _| {}).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_imgt_too_large"));
    // bytes that are not a picture
    let w = work(Kind::RemoveBg, b"definitely not a picture".to_vec(), &dir);
    assert_eq!(code_of(&execute(&w, &FakeLoader(left_half), &no_cancel(), &|_, _| {}).unwrap_err()).as_deref(), Some("err_imgt_decode"));
    // a model that does not load
    let w = work(Kind::RemoveBg, png_of(4, 4, |_, _| [1, 2, 3]), &dir);
    assert_eq!(code_of(&execute(&w, &BadLoader, &no_cancel(), &|_, _| {}).unwrap_err()).as_deref(), Some("err_imgt_model"));
    // nothing was written by any of the refusals
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
}

#[test]
fn a56_imgtools_every_plant_has_a_row() {
    let ids: Vec<u32> = PLANTS.iter().map(|p| p.0).collect();
    assert_eq!(ids, (1..=10).collect::<Vec<u32>>());
}
