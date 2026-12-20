//! Synthetic checks against own f64 loops. Planted bugs `BURITI_PLANT_A26_CLIP=1..14`: 1..5 and 10 `vision_matches_naive_f64`;
//! 6..8 `preprocess_matches_naive`; 11 `search::ocr::tests`; 12 `pictures_only_when_asked`; 13 `ranking_and_file`; 14
//! `only_listed_pictures_are_served`.

use super::{model::*, *};
use crate::imagegen::{
    ops::Tensor,
    weights::{WTensor, Weights},
};
use chacha20poly1305::KeyInit;

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize, scale: f32, off: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                off + ((((self.0 >> 33) as u32) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

const D: usize = 128; // two heads of 64, as `VisionConfig::detect` assumes
const M: usize = 96;
const PATCH: usize = 4;
const IMG: usize = 8;
const N: usize = 5;
const OUT: usize = 12;
const L: usize = 2;

fn synth() -> Weights {
    let mut r = Rng(7);
    let mut list: Vec<(String, WTensor<'static>)> = Vec::new();
    let mut add = |name: String, shape: &[usize], data: Vec<f32>| list.push((name, WTensor::from_f32(shape, &data)));
    let s = 1.0 / (D as f32).sqrt();
    add("vision_model.embeddings.patch_embedding.weight".into(), &[D, 3, PATCH, PATCH], r.vec(D * 3 * PATCH * PATCH, 0.2, 0.0));
    add("vision_model.embeddings.class_embedding".into(), &[D], r.vec(D, 1.0, 0.0));
    add("vision_model.embeddings.position_embedding.weight".into(), &[N, D], r.vec(N * D, 0.5, 0.0));
    for n in ["pre_layrnorm", "post_layernorm"] {
        add(format!("vision_model.{n}.weight"), &[D], r.vec(D, 0.3, 1.2));
        add(format!("vision_model.{n}.bias"), &[D], r.vec(D, 0.3, 0.0));
    }
    for i in 0..L {
        let l = format!("vision_model.encoder.layers.{i}.");
        for n in ["layer_norm1", "layer_norm2"] {
            add(format!("{l}{n}.weight"), &[D], r.vec(D, 0.2, 1.0));
            add(format!("{l}{n}.bias"), &[D], r.vec(D, 0.2, 0.0));
        }
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            add(format!("{l}self_attn.{n}.weight"), &[D, D], r.vec(D * D, 2.0 * s, 0.0));
            add(format!("{l}self_attn.{n}.bias"), &[D], r.vec(D, 0.2, 0.0));
        }
        add(format!("{l}mlp.fc1.weight"), &[M, D], r.vec(M * D, 2.0 * s, 0.0));
        add(format!("{l}mlp.fc1.bias"), &[M], r.vec(M, 1.0, 0.0));
        add(format!("{l}mlp.fc2.weight"), &[D, M], r.vec(D * M, 2.0 * s, 0.0));
        add(format!("{l}mlp.fc2.bias"), &[D], r.vec(D, 0.2, 0.0));
    }
    add("visual_projection.weight".into(), &[OUT, D], r.vec(OUT * D, 2.0 * s, 0.0));
    Weights::from_tensors(list)
}

fn t(w: &Weights, n: &str) -> Vec<f64> {
    w.get(n).unwrap().to_f32().iter().map(|&v| v as f64).collect()
}

fn lin(w: &Weights, name: &str, x: &[f64], out: usize, bias: bool) -> Vec<f64> {
    let m = t(w, &format!("{name}.weight"));
    let b = if bias { t(w, &format!("{name}.bias")) } else { vec![0.0; out] };
    (0..out).map(|o| x.iter().enumerate().map(|(i, v)| m[o * x.len() + i] * v).sum::<f64>() + b[o]).collect()
}

fn norm(w: &Weights, name: &str, x: &[f64]) -> Vec<f64> {
    let (g, b) = (t(w, &format!("{name}.weight")), t(w, &format!("{name}.bias")));
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / x.len() as f64;
    x.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * g[i] + b[i]).collect()
}

fn erf(x: f64) -> f64 {
    if x.abs() > 4.0 {
        return x.signum();
    }
    let (mut sum, mut term) = (0.0, x);
    for n in 0..80 {
        sum += term / (2 * n + 1) as f64;
        term *= -x * x / (n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn naive(w: &Weights, px: &[f32]) -> Vec<f64> {
    let patch = t(w, "vision_model.embeddings.patch_embedding.weight");
    let class = t(w, "vision_model.embeddings.class_embedding");
    let pos = t(w, "vision_model.embeddings.position_embedding.weight");
    let g = IMG / PATCH;
    let mut x: Vec<Vec<f64>> = vec![class];
    for gy in 0..g {
        for gx in 0..g {
            x.push(
                (0..D)
                    .map(|o| {
                        let mut s = 0.0;
                        for c in 0..3 {
                            for ky in 0..PATCH {
                                for kx in 0..PATCH {
                                    s += patch[((o * 3 + c) * PATCH + ky) * PATCH + kx] * px[(c * IMG + gy * PATCH + ky) * IMG + gx * PATCH + kx] as f64;
                                }
                            }
                        }
                        s
                    })
                    .collect(),
            );
        }
    }
    for (i, row) in x.iter_mut().enumerate() {
        row.iter_mut().enumerate().for_each(|(j, v)| *v += pos[i * D + j]);
        *row = norm(w, "vision_model.pre_layrnorm", row);
    }
    for i in 0..L {
        let l = format!("vision_model.encoder.layers.{i}.");
        let h: Vec<Vec<f64>> = x.iter().map(|r| norm(w, &format!("{l}layer_norm1"), r)).collect();
        let p = |n: &str| -> Vec<Vec<f64>> { h.iter().map(|r| lin(w, &format!("{l}self_attn.{n}"), r, D, true)).collect() };
        let (q, k, v) = (p("q_proj"), p("k_proj"), p("v_proj"));
        let mut att = vec![vec![0.0; D]; N];
        for head in 0..2 {
            let r = head * 64..(head + 1) * 64;
            for a in 0..N {
                let s: Vec<f64> = (0..N).map(|b| r.clone().map(|j| q[a][j] * k[b][j]).sum::<f64>() / 8.0).collect();
                let top = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
                let z: f64 = e.iter().sum();
                for b in 0..N {
                    for j in r.clone() {
                        att[a][j] += e[b] / z * v[b][j];
                    }
                }
            }
        }
        for a in 0..N {
            let o = lin(w, &format!("{l}self_attn.out_proj"), &att[a], D, true);
            x[a].iter_mut().zip(&o).for_each(|(v, o)| *v += o);
            let h = norm(w, &format!("{l}layer_norm2"), &x[a]);
            let h: Vec<f64> = lin(w, &format!("{l}mlp.fc1"), &h, M, true).iter().map(|&v| v * 0.5 * (1.0 + erf(v / std::f64::consts::SQRT_2))).collect();
            let h = lin(w, &format!("{l}mlp.fc2"), &h, D, true);
            x[a].iter_mut().zip(&h).for_each(|(v, o)| *v += o);
        }
    }
    let row = norm(w, "vision_model.post_layernorm", &x[0]);
    let out = lin(w, "visual_projection", &row, OUT, false);
    let n = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    out.iter().map(|v| v / n).collect()
}

#[test]
fn vision_matches_naive_f64() {
    let w = synth();
    let c = VisionConfig::detect(&w).unwrap();
    assert_eq!((c.width, c.layers, c.heads, c.patch, c.image), (D, L, 2, PATCH, IMG));
    let px = Rng(99).vec(3 * IMG * IMG, 1.5, 0.0);
    let got = image_vector(&w, &c, &Tensor::new(vec![1, 3, IMG, IMG], px.clone()).unwrap()).unwrap();
    let want = naive(&w, &px);
    for (i, (g, e)) in got.iter().zip(&want).enumerate() {
        assert!((*g as f64 - e).abs() < 2e-3, "value {i}: {g} against {e}");
    }
}

#[test]
fn preprocess_matches_naive() {
    // 9 x 6 picture to 4 x 4: centred 6 x 6 square, scale 1.5, antialiased bicubic
    let (w, h, side) = (9usize, 6usize, 4usize);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
    let got = preprocess(&rgb, w, h, side).unwrap();
    let cubic = |x: f64| {
        let x = x.abs();
        if x < 1.0 {
            1.5 * x * x * x - 2.5 * x * x + 1.0
        } else if x < 2.0 {
            -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
        } else {
            0.0
        }
    };
    for c in 0..3 {
        for y in 0..side {
            for x in 0..side {
                let (cx, cy) = (1.5 + (x as f64 + 0.5) * 1.5, (y as f64 + 0.5) * 1.5);
                let (mut s, mut z) = (0.0, 0.0);
                for yy in 0..h {
                    for xx in 0..w {
                        let k = cubic((xx as f64 + 0.5 - cx) / 1.5) * cubic((yy as f64 + 0.5 - cy) / 1.5);
                        s += k * rgb[(yy * w + xx) * 3 + c] as f64;
                        z += k;
                    }
                }
                let want = ((s / z).clamp(0.0, 255.0) / 255.0 - MEAN[c] as f64) / STD[c] as f64;
                let g = got.data[(c * side + y) * side + x] as f64;
                assert!((g - want).abs() < 1e-4, "{c} {x} {y}: {g} against {want}");
            }
        }
    }
    assert!(preprocess(&rgb, 9, 7, 4).is_err() && preprocess(&[], 0, 0, 4).is_err());
}

fn photo(rel: &str, vector: Vec<f32>) -> Photo {
    Photo { rel: rel.into(), size: 1, mtime: 1, vector }
}

#[test]
fn ranking_and_file() {
    let album = Album { path: "x".into(), photos: vec![photo("far.png", vec![0.0, 1.0]), photo("near.png", vec![1.0, 0.0]), photo("broken.png", vec![])] };
    let r = rank(&album, &[0.8, 0.6], 10);
    assert_eq!(r.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["near.png", "far.png"]);
    assert!((r[0].1 - 0.8).abs() < 1e-6 && album.failed() == 1);
    let file = std::env::temp_dir().join(format!("buriti-photos-{}.bin", std::process::id()));
    let key = ChaCha20Poly1305::new_from_slice(&[3; 32]).unwrap();
    save(&file, &key, &album).unwrap();
    assert!(!std::fs::read(&file).unwrap().windows(8).any(|w| w == b"near.png"));
    assert_eq!(load(&file, &key), Some(album));
    assert_eq!(load(&file, &ChaCha20Poly1305::new_from_slice(&[4; 32]).unwrap()), None);
    let _ = std::fs::remove_file(file);
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-photodir-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("a.png"), b"aaa").unwrap();
    std::fs::write(d.join("b.JPG"), b"bbbb").unwrap();
    std::fs::write(d.join("note.txt"), b"hello").unwrap();
    d
}

#[test]
fn pictures_only_when_asked() {
    let d = folder("walk");
    let p = d.to_string_lossy().to_string();
    let plain = walk::walk(&p, &[], walk::Limits::default()).unwrap();
    assert_eq!((plain.files.len(), plain.unsupported, plain.images), (1, 2, false));
    let with = walk::walk_with(&p, &[], walk::Limits::default(), true).unwrap();
    assert_eq!((with.files.len(), with.images), (3, true));
    // the album reuses unchanged vectors and records unreadable pictures
    let found = walk_photos(&p, &[]).unwrap();
    let job = Job::default();
    let album = build(&found, &p, None, &|b| if b.len() == 3 { Ok(vec![1.0]) } else { Err("bad".into()) }, &job);
    assert_eq!((album.photos.len(), album.failed(), job.done.load(SeqCst)), (2, 1, 2));
    let again = build(&found, &p, Some(&album), &|_| Err("must not be called for a.png".into()), &Job::default());
    assert_eq!(again.photos.iter().find(|x| x.rel == "a.png").unwrap().vector, vec![1.0]);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn only_listed_pictures_are_served() {
    let d = folder("thumb");
    // b.JPG is in the folder but not in the album
    let album = Album { path: d.to_string_lossy().to_string(), photos: vec![photo("a.png", vec![1.0])] };
    assert_eq!(picture_of(&album, "a.png", &[]).unwrap(), (b"aaa".to_vec(), "image/png"));
    for other in ["b.JPG", "note.txt", "../a.png"] {
        assert!(picture_of(&album, other, &[]).is_err(), "{other}");
    }
    let _ = std::fs::remove_dir_all(d);
}

/// The real CLIP ViT-B/32 (LAION, the pinned files of `FILES`): the six drawn pictures are written as PNG files, indexed by the
/// product code (folder walk, decoder, vectors, encrypted album) and searched by each description. The scores are printed, to
/// compare with a reference implementation. `BURITI_TEST_CLIP_DIR` = folder with `model.safetensors`, `vocab.json`,
/// `merges.txt`; `BURITI_TEST_CLIP_OUT` (optional) keeps the pictures there.
#[test]
#[ignore = "needs the real CLIP weights: BURITI_TEST_CLIP_DIR=<folder>"]
fn real_clip_ranks_the_drawn_pictures() {
    let dir = PathBuf::from(std::env::var("BURITI_TEST_CLIP_DIR").expect("BURITI_TEST_CLIP_DIR"));
    let keep = std::env::var_os("BURITI_TEST_CLIP_OUT").map(PathBuf::from);
    let out = keep.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("buriti-clip-real-{}", std::process::id())));
    let pics = out.join("pictures");
    std::fs::create_dir_all(&pics).unwrap();
    for (i, d) in probe::PICTURES.iter().enumerate() {
        std::fs::write(pics.join(d.name), probe::png(i).unwrap()).unwrap();
    }
    let t0 = std::time::Instant::now();
    let clip = Clip::open(&dir).expect("open the model");
    println!("loaded in {:.2} s, input side {}", t0.elapsed().as_secs_f64(), clip.side());
    assert_eq!(clip.side(), 224);

    let path = pics.to_string_lossy().to_string();
    let found = walk_photos(&path, &[]).unwrap();
    assert_eq!(found.files.len(), probe::PICTURES.len());
    let t0 = std::time::Instant::now();
    let album = build(&found, &path, None, &|b| decode(b).and_then(|(rgb, w, h)| clip.picture(&rgb, w, h)), &Job::default());
    println!("indexed {} pictures in {:.2} s", album.photos.len(), t0.elapsed().as_secs_f64());
    assert_eq!(album.failed(), 0, "every picture was read");
    let cipher = chacha20poly1305::ChaCha20Poly1305::new(&[7u8; 32].into());
    let file = out.join("album.bin");
    save(&file, &cipher, &album).unwrap();
    let album = load(&file, &cipher).unwrap();

    let mut wrong = Vec::new();
    for d in &probe::PICTURES {
        let q = clip.text(d.query).unwrap();
        assert_eq!(q.len(), album.photos[0].vector.len(), "text and picture vectors have one size");
        assert!((q.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-3);
        let r = rank(&album, &q, probe::PICTURES.len());
        println!("{:?}: {}", d.query, r.iter().map(|(n, s)| format!("{n}={s:.4}")).collect::<Vec<_>>().join(" "));
        if r[0].0 != d.name {
            wrong.push((d.query, r[0].0.clone()));
        }
    }
    if keep.is_none() {
        let _ = std::fs::remove_dir_all(&out);
    }
    assert!(wrong.is_empty(), "descriptions whose picture did not come first: {wrong:?}");
}
