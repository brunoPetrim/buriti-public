//! Tests of "select an object" with FAKE graphs, and one ignored test on the real files.
//! Planted defects of the family A70_SEG caught here: 10 to 14 (the table is in `src/onnx/ops_seg_tests.rs`).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use super::catalog::{self, Kind};
use super::select::*;
use super::select_api::{open_picture, preview, save};
use crate::errcode::code_of;
use crate::onnx::{Tensor, TensorData};
use crate::v1_images::{tests::png_bytes, Rgb};

type Seen = Arc<Mutex<Vec<(Vec<f32>, Vec<i64>)>>>;

struct FakeLoader {
    seen: Seen,
    inputs: Arc<Mutex<Vec<f32>>>,
}

fn loader() -> FakeLoader {
    FakeLoader { seen: Arc::new(Mutex::new(Vec::new())), inputs: Arc::new(Mutex::new(Vec::new())) }
}

struct Enc(Arc<Mutex<Vec<f32>>>);

impl Encoder for Enc {
    fn encode(&self, input: Vec<f32>, _c: &AtomicBool) -> Result<Vec<Tensor>, String> {
        *self.0.lock().unwrap() = input;
        Ok(vec![Tensor { shape: vec![1], data: TensorData::F32(vec![42.0]) }])
    }
}

struct Dec(Seen);

impl Decoder for Dec {
    /// Three masks: nothing, the left half, everything; the second has the best score, the third comes next.
    fn decode(&self, features: &[Tensor], coords: Vec<f32>, labels: Vec<i64>, _c: &AtomicBool) -> Result<Masks, String> {
        assert_eq!(features[0].data, TensorData::F32(vec![42.0]), "the features of the open picture");
        self.0.lock().unwrap().push((coords, labels));
        let n = MASK_SIDE * MASK_SIDE;
        let mut logits = vec![-3f32; n];
        logits.extend((0..n).map(|i| if i % MASK_SIDE < MASK_SIDE / 2 { 5.0f32 } else { -5.0 }));
        logits.extend(vec![2f32; n]);
        Ok(Masks { scores: vec![0.3, 0.9, 0.6], logits })
    }
}

impl SelLoader for FakeLoader {
    fn encoder(&self, _f: &Path) -> Result<Box<dyn Encoder>, String> {
        Ok(Box::new(Enc(self.inputs.clone())))
    }
    fn decoder(&self, _f: &Path) -> Result<Box<dyn Decoder>, String> {
        Ok(Box::new(Dec(self.seen.clone())))
    }
}

fn png_plain(w: usize, h: usize, c: [u8; 3]) -> Vec<u8> {
    let data: Vec<u8> = c.iter().copied().cycle().take(w * h * 3).collect();
    png_bytes(w as u32, h as u32, png::ColorType::Rgb, png::BitDepth::Eight, &data)
}

fn open(l: &FakeLoader, w: usize, h: usize) -> Opened {
    open_picture(&png_plain(w, h, [51, 102, 204]), Path::new("e"), Path::new("d"), l, 2 << 30, &AtomicBool::new(false), &|_, _| {}).unwrap()
}

fn on(x: f32, y: f32) -> Point {
    Point { x, y, on: true }
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-a70-select-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn a70_seg_select_the_first_graph_gets_the_normalised_square() {
    let l = loader();
    open(&l, 8, 4);
    let v = l.inputs.lock().unwrap().clone();
    let plane = SIDE * SIDE;
    assert_eq!(v.len(), 3 * plane);
    let want = [(0.2f32 - 0.485) / 0.229, (0.4f32 - 0.456) / 0.224, (0.8f32 - 0.406) / 0.225];
    for c in 0..3 {
        for at in [0, 77, plane - 1] {
            assert!((v[c * plane + at] - want[c]).abs() < 1e-5, "channel {c}: {}", v[c * plane + at]);
        }
    }
}

#[test]
fn a70_seg_select_points_are_scaled_to_the_square_and_labelled() {
    let l = loader();
    let o = open(&l, 8, 4);
    o.masks(&[on(2.0, 1.0), Point { x: 8.0, y: 3.0, on: false }], &AtomicBool::new(false)).unwrap();
    // 8 x 4 becomes 1024 x 1024: x times 128, y times 256
    assert_eq!(l.seen.lock().unwrap()[0], (vec![256.0, 256.0, 1024.0, 768.0], vec![1, 0]));
}

#[test]
fn a70_seg_select_checks_the_points() {
    assert!(points_ok(&[on(0.0, 0.0), on(8.0, 4.0)], 8, 4));
    assert!(!points_ok(&[], 8, 4));
    for bad in [on(-0.1, 1.0), on(8.1, 1.0), on(1.0, 4.5), on(f32::NAN, 1.0), on(1.0, f32::INFINITY)] {
        assert!(!points_ok(&[on(1.0, 1.0), bad], 8, 4), "{bad:?}");
    }
    assert!(points_ok(&vec![on(1.0, 1.0); MAX_POINTS], 8, 4));
    assert!(!points_ok(&vec![on(1.0, 1.0); MAX_POINTS + 1], 8, 4));
}

#[test]
fn a70_seg_select_preview_gives_the_best_mask_first_and_the_others_on_request() {
    let l = loader();
    let o = open(&l, 8, 4);
    let covered = |pick: usize| {
        let v = preview(&o, &[on(1.0, 1.0)], pick).unwrap();
        assert_eq!((v["width"].as_u64(), v["height"].as_u64(), v["suggestions"].as_u64()), (Some(8), Some(4), Some(3)));
        assert!(v["png"].as_str().unwrap().starts_with("iVBOR"));
        v["covered"].as_f64().unwrap()
    };
    assert_eq!([covered(0), covered(1), covered(2), covered(3)], [50.0, 100.0, 0.0, 50.0]);
}

#[test]
fn a70_seg_select_soft_alpha_averages_the_edge() {
    // two columns of the object in a 5 x 3 picture
    let mask: Vec<u8> = (0..15).map(|i| (i % 5 < 2) as u8).collect();
    let a = soft_alpha(&mask, 5, 3);
    for y in 0..3 {
        assert_eq!(&a[y * 5..y * 5 + 5], &[255, 170, 85, 0, 0], "row {y}");
    }
    assert_eq!(soft_alpha(&[1], 1, 1), [255]);
}

#[test]
fn a70_seg_select_preview_size_keeps_the_proportions() {
    assert_eq!(preview_size(800, 600, 1024), (800, 600));
    assert_eq!(preview_size(4000, 3000, 1024), (1024, 768));
    assert_eq!(preview_size(5000, 1, 1024), (1024, 1));
}

fn read_png(p: &Path) -> (png::OutputInfo, Vec<u8>) {
    let mut r = png::Decoder::new(std::io::Cursor::new(std::fs::read(p).unwrap())).read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info, buf)
}

#[test]
fn a70_seg_select_saves_new_files() {
    let dir = tmpdir("save");
    let l = loader();
    let o = open(&l, 8, 4);
    let pts = [on(1.0, 1.0)];
    let c = save(&o, &pts, 0, true, &dir, "pic").unwrap();
    assert_eq!(c.file_name().unwrap().to_string_lossy(), "pic_cutout.png");
    let (info, px) = read_png(&c);
    assert_eq!((info.width, info.height, info.color_type), (8, 4, png::ColorType::Rgba));
    assert_eq!(&px[..4], &[51, 102, 204, 255]); // inside: opaque, the colour is untouched
    assert_eq!(px[7 * 4 + 3], 0); // outside: transparent
    let m = save(&o, &pts, 0, false, &dir, "pic").unwrap();
    assert_eq!(m.file_name().unwrap().to_string_lossy(), "pic_objmask.png");
    let (info, px) = read_png(&m);
    assert_eq!((info.color_type, &px[..8]), (png::ColorType::Grayscale, &[255u8, 255, 255, 255, 0, 0, 0, 0][..]));
    // never over another file
    assert_eq!(save(&o, &pts, 0, true, &dir, "pic").unwrap().file_name().unwrap().to_string_lossy(), "pic_cutout_2.png");
    // an empty suggestion is not saved
    assert_eq!(code_of(&save(&o, &pts, 2, true, &dir, "pic").unwrap_err()).as_deref(), Some("err_imgt_sel_empty"));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
}

#[test]
fn a70_seg_select_open_refuses_what_does_not_fit_or_decode_and_stops() {
    let l = loader();
    let go = |bytes: &[u8], budget: u64, stop: bool| open_picture(bytes, Path::new("e"), Path::new("d"), &l, budget, &AtomicBool::new(stop), &|_, _| {}).err().and_then(|e| code_of(&e));
    assert_eq!(go(&png_plain(4, 4, [1, 2, 3]), 1000, false).as_deref(), Some("err_imgt_memory"));
    assert_eq!(go(b"not a picture", 2 << 30, false).as_deref(), Some("err_imgt_decode"));
    assert_eq!(go(&png_plain(4, 4, [1, 2, 3]), 2 << 30, true).as_deref(), Some("err_cancelled"));
}

#[test]
fn a70_seg_select_catalog_has_the_four_files_under_the_names_the_graphs_use() {
    let e = catalog::for_kind(Kind::Select);
    let s = super::api::specs_of(e, Some("http://127.0.0.1:9/"));
    let names: Vec<&str> = s.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["vision_encoder.onnx", "vision_encoder.onnx_data", catalog::SAM_DECODER, "prompt_encoder_mask_decoder.onnx_data"]);
    assert!(s.iter().all(|p| p.url.starts_with("http://127.0.0.1:9/") && p.url.ends_with(&p.name) && p.sha256.len() == 64));
    assert_eq!(s.iter().map(|p| p.size).sum::<u64>(), e.total_size());
    assert!(e.available());
    // one file missing = not installed
    let dir = tmpdir("installed");
    let folder = catalog::folder_of(&dir, e.id);
    std::fs::create_dir_all(&folder).unwrap();
    for n in &names {
        assert!(!catalog::is_installed(&dir, e), "before {n}");
        std::fs::write(folder.join(n), b"x").unwrap();
    }
    assert!(catalog::is_installed(&dir, e));
}

#[test]
fn a70_seg_select_routes_are_owner_only() {
    for r in ["open", "points", "save", "close"] {
        assert_eq!(crate::lan::route_row(&format!("/api/imgtools/select/{r}")), crate::lan::route_row("/api/imgtools/removebg"));
    }
}

/// The real files. `BURITI_TEST_SAM_DIR` = the folder with the four files, `BURITI_TEST_IMAGE` = a PNG or JPEG photo, `BURITI_TEST_POINTS` =
/// `x,y,1;x,y,0` in pixels of the photo (default: its centre), `BURITI_TEST_OUT` = a folder for the results. Prints the times and the scores;
/// needs about 1.2 GB of free memory. Look at the pictures it writes.
#[test]
#[ignore = "needs the four SAM 2.1 tiny files (155 MB) and a photo"]
fn a70_seg_real_sam() {
    let dir = PathBuf::from(std::env::var("BURITI_TEST_SAM_DIR").expect("BURITI_TEST_SAM_DIR"));
    let bytes = std::fs::read(std::env::var("BURITI_TEST_IMAGE").expect("BURITI_TEST_IMAGE")).unwrap();
    let out = std::env::var("BURITI_TEST_OUT").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let img: Rgb = super::decode::decode_full(&bytes).unwrap();
    println!("photo {} x {}", img.w, img.h);
    let t = std::time::Instant::now();
    let steps = Mutex::new(t);
    let o = Opened::new(img, &dir.join("vision_encoder.onnx"), &dir.join(catalog::SAM_DECODER), &OnnxSelLoader, &AtomicBool::new(false), &|d| {
        let mut last = steps.lock().unwrap();
        println!("step {d}: {:.1} s", last.elapsed().as_secs_f64());
        *last = std::time::Instant::now();
    })
    .unwrap();
    println!("open {:.1} s in all, memory now {:?}", t.elapsed().as_secs_f64(), crate::fit::machine_ram(0));
    let points: Vec<Point> = match std::env::var("BURITI_TEST_POINTS") {
        Ok(s) => s
            .split(';')
            .map(|p| {
                let v: Vec<f32> = p.split(',').map(|x| x.trim().parse().unwrap()).collect();
                Point { x: v[0], y: v[1], on: v[2] != 0.0 }
            })
            .collect(),
        Err(_) => vec![on(o.img.w as f32 / 2.0, o.img.h as f32 / 2.0)],
    };
    let t = std::time::Instant::now();
    let m = o.masks(&points, &AtomicBool::new(false)).unwrap();
    println!("points {:.2} s, scores {:?}", t.elapsed().as_secs_f64(), m.scores);
    assert!(m.scores.iter().all(|s| (-0.2..=1.2).contains(s)), "a score is a predicted overlap, close to 0..1");
    let best = mask_at(&m, ranking(&m.scores)[0], o.img.w, o.img.h);
    // the best mask must agree with every point the caller gave
    for p in &points {
        let (x, y) = ((p.x as usize).min(o.img.w - 1), (p.y as usize).min(o.img.h - 1));
        println!("point {},{}: wanted {}, mask {}", p.x, p.y, p.on, best[y * o.img.w + x] == 1);
        assert_eq!(best[y * o.img.w + x] == 1, p.on, "the mask does not agree with the point {},{}", p.x, p.y);
    }
    for pick in 0..m.scores.len() {
        match save(&o, &points, pick, pick == 0, &out, &format!("sam{pick}")) {
            Ok(p) => println!("written: {}", p.display()),
            Err(e) => println!("suggestion {pick}: {e}"),
        }
    }
}
