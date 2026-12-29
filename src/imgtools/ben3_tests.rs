//! Tests of the BEN3 pipeline with a FAKE network, and one ignored test on the real file.
//! Planted defects of the family A70_SEG caught here: 8, 9 and 16 (the table is in `src/onnx/ops_seg_tests.rs`).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use super::api::{execute, Work};
use super::ben3::{self, SIDE};
use super::catalog::{self, Kind};
use super::net::{Net, NetLoader, OnnxNet};
use crate::errcode::code_of;
use crate::v1_images::{tests::png_bytes, Rgb};

/// Three masks: the first all ones, the second 0.75 on the left half and 0.25 on the right one, the third zeros. The second has the best score.
struct Fake {
    seen: Mutex<Option<(Vec<f32>, [usize; 4], Vec<String>)>>,
}

fn fake() -> Fake {
    Fake { seen: Mutex::new(None) }
}

impl Net for Fake {
    fn infer(&self, _input: Vec<f32>, _shape: [usize; 4], _cancel: &AtomicBool) -> Result<(Vec<f32>, Vec<usize>), String> {
        Err("BEN3 needs its two outputs".to_string())
    }
    fn infer_named(&self, input: Vec<f32>, shape: [usize; 4], names: &[&str], _cancel: &AtomicBool) -> Result<Vec<(Vec<f32>, Vec<usize>)>, String> {
        *self.seen.lock().unwrap() = Some((input, shape, names.iter().map(|s| s.to_string()).collect()));
        let plane = SIDE * SIDE;
        let mut m = vec![1f32; plane];
        m.extend((0..plane).map(|i| if i % SIDE < SIDE / 2 { 0.75 } else { 0.25 }));
        m.extend(vec![0f32; plane]);
        Ok(vec![(m, vec![1, 3, SIDE, SIDE]), (vec![0.2, 0.9, 0.5], vec![1, 3])])
    }
}

struct FakeLoader;

impl NetLoader for FakeLoader {
    fn load(&self, _file: &Path) -> Result<Box<dyn Net>, String> {
        Ok(Box::new(fake()))
    }
}

fn plain(w: usize, h: usize, c: [u8; 3]) -> Rgb {
    Rgb { w, h, data: c.iter().copied().cycle().take(w * h * 3).collect() }
}

#[test]
fn a70_seg_lanczos_weights_match_the_formula_of_opencv() {
    // numbers worked out with the table form of interpolateLanczos4 in another language
    let want = [
        (0.0, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        (0.25, [-0.015054, 0.055449, -0.152304, 0.893389, 0.282684, -0.091661, 0.031468, -0.003971]),
        (0.8, [-0.002578, 0.024560, -0.072553, 0.218585, 0.930794, -0.133714, 0.048569, -0.013662]),
    ];
    for (x, w) in want {
        for (got, want) in ben3::lanczos4(x).iter().zip(w) {
            assert!((got - want).abs() < 1e-5, "x = {x}: {got} against {want}");
        }
    }
}

#[test]
fn a70_seg_lanczos_keeps_a_plain_colour_and_a_picture_of_the_same_size() {
    let r = ben3::lanczos4_resize(&plain(13, 9, [200, 100, 7]), 20, 5);
    assert_eq!((r.w, r.h), (20, 5));
    assert!(r.data.chunks_exact(3).all(|p| p == [200, 100, 7]));
    let im = Rgb { w: 5, h: 3, data: (0..45u8).map(|v| v.wrapping_mul(37)).collect() };
    assert_eq!(ben3::lanczos4_resize(&im, 5, 3).data, im.data);
    // a step from 0 to 255 at double size: the overshoot is cut at both ends and the step stays in its place
    let step = Rgb { w: 8, h: 1, data: (0..8).flat_map(|x| [if x < 4 { 0u8 } else { 255 }; 3]).collect() };
    let r = ben3::lanczos4_resize(&step, 16, 1);
    let row: Vec<u8> = r.data.chunks_exact(3).map(|p| p[0]).collect();
    assert_eq!(row[7] as u32 + row[8] as u32, 255, "{row:?}");
    assert!(row[7] < 100 && row[8] > 155 && row[0] < 10 && row[15] > 245, "{row:?}");
}

#[test]
fn a70_seg_ben3_takes_the_best_scored_mask_and_does_not_stretch_it() {
    let im = plain(8, 6, [255, 51, 0]);
    let net = fake();
    let r = ben3::remove_background(&im, &net, &AtomicBool::new(false)).unwrap();
    for (i, &a) in r.alpha.iter().enumerate() {
        assert_eq!(a, if i % 8 < 4 { 191 } else { 64 }, "pixel {i}"); // 0.75 and 0.25 of 255
    }
    assert_eq!(&r.rgba[..4], &[255, 51, 0, 191]);
    let (input, shape, names) = net.seen.lock().unwrap().clone().unwrap();
    assert_eq!((shape, names), ([1, 3, SIDE, SIDE], vec!["masks".to_string(), "scores".to_string()]));
    // RGB planes, 0..1, no mean and no standard deviation (the graph has them)
    let plane = SIDE * SIDE;
    assert_eq!((input.len(), input[5], input[plane + 5], input[2 * plane + 5]), (3 * plane, 1.0, 0.2, 0.0));
}

#[test]
fn a70_seg_best_of_is_the_first_maximum() {
    assert_eq!(ben3::best_of(&[0.1, 0.7, 0.7]), 1);
    assert_eq!(ben3::best_of(&[3.0]), 0);
}

#[test]
fn a70_seg_ben3_stops_and_refuses_bad_outputs() {
    let im = plain(4, 4, [1, 2, 3]);
    let e = ben3::remove_background(&im, &fake(), &AtomicBool::new(true)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_cancelled"));
    struct Nan;
    impl Net for Nan {
        fn infer(&self, _: Vec<f32>, _: [usize; 4], _: &AtomicBool) -> Result<(Vec<f32>, Vec<usize>), String> {
            Err(String::new())
        }
        fn infer_named(&self, _: Vec<f32>, _: [usize; 4], _: &[&str], _: &AtomicBool) -> Result<Vec<(Vec<f32>, Vec<usize>)>, String> {
            Ok(vec![(vec![f32::NAN; SIDE * SIDE], vec![1, 1, SIDE, SIDE]), (vec![1.0], vec![1, 1])])
        }
    }
    assert!(ben3::remove_background(&im, &Nan, &AtomicBool::new(false)).unwrap_err().contains("not numbers"));
}

fn work(dir: &Path, budget: u64) -> Work {
    let im = plain(8, 6, [9, 8, 7]);
    let bytes = png_bytes(8, 6, png::ColorType::Rgb, png::BitDepth::Eight, &im.data);
    Work { kind: Kind::RemoveBg, model: ben3::ID, bytes: std::sync::Arc::new(bytes), stem: "pic".into(), out_dir: dir.to_path_buf(), model_file: PathBuf::from("unused.onnx"), scale: 4, tile: None, keep_mask: true, budget }
}

#[test]
fn a70_seg_execute_uses_ben3_for_its_id_and_asks_for_its_memory() {
    assert_eq!(catalog::find(ben3::ID).unwrap().kind, Kind::RemoveBg);
    let dir = std::env::temp_dir().join(format!("buriti-a70-ben3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // enough for U2-Netp, not for BEN3
    let e = execute(&work(&dir, 1 << 30), &FakeLoader, &AtomicBool::new(false), &|_, _| {}).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_imgt_memory"));
    let o = execute(&work(&dir, 4 << 30), &FakeLoader, &AtomicBool::new(false), &|_, _| {}).unwrap();
    assert_eq!(o.result.file_name().unwrap().to_string_lossy(), "pic_nobg.png");
    assert_eq!(o.mask.unwrap().file_name().unwrap().to_string_lossy(), "pic_mask.png");
}

/// The real file. `BURITI_TEST_BEN3` = the path of `ben3.onnx`, `BURITI_TEST_IMAGE` = a PNG or JPEG photo, `BURITI_TEST_OUT` = a folder for the
/// result (default: the temporary folder). Prints the times; needs about 3 GB of free memory. Look at the picture it writes.
#[test]
#[ignore = "needs the real BEN3 file (432 MB) and a photo"]
fn a70_seg_real_ben3() {
    let model = PathBuf::from(std::env::var("BURITI_TEST_BEN3").expect("BURITI_TEST_BEN3"));
    let photo = std::fs::read(std::env::var("BURITI_TEST_IMAGE").expect("BURITI_TEST_IMAGE")).unwrap();
    let out = std::env::var("BURITI_TEST_OUT").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let img = super::decode::decode_full(&photo).unwrap();
    println!("photo {} x {}", img.w, img.h);
    let t = std::time::Instant::now();
    let net = OnnxNet::load(&model).unwrap();
    println!("load {:.1} s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let r = ben3::remove_background(&img, &net, &AtomicBool::new(false)).unwrap();
    println!("run {:.1} s, memory now {:?}", t.elapsed().as_secs_f64(), crate::fit::machine_ram(0));
    let opaque = r.alpha.iter().filter(|&&a| a > 127).count() as f64 / r.alpha.len() as f64;
    println!("part kept: {:.1}%", opaque * 100.0);
    let p = super::outfile::write_unique(&out, "ben3", "_nobg", "png", &super::pngout::encode_rgba(&r.rgba, img.w, img.h).unwrap()).unwrap();
    println!("written: {}", p.display());
    assert!(opaque > 0.005 && opaque < 0.995, "the mask is empty or covers everything: wrong for a photo with a subject");
}
