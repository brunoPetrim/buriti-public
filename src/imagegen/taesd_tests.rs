//! Tests of the tiny decoder (TAESD): a small synthetic configuration against a naive f64 implementation of the same graph, the
//! tensor layout of the real SDXS file, the configuration reader, the 8-bit conversion, cancel and progress.
//! Planted bugs (`BURITI_PLANT_IG5`, see `taesd.rs`): 1 no latent clamp, 2 no residual skip, 3 shifted upsample, 4 no ReLU after the
//! residual sum, 5 output not mapped to [-1,1], 6 no ReLU after the first convolution, 7 no scaling factor, 8 wrong clamp.

use super::*;
use crate::imagegen::ops::tests::rnd;

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

/// One element of the `nn.Sequential`, in order (the index of a layer in `decoder.layers.N` is its position in this list).
#[derive(Clone, Copy, Debug, PartialEq)]
enum El {
    Conv { bias: bool, last: bool },
    Relu,
    Block,
    Up,
}

/// The layer list exactly as diffusers' `DecoderTiny.__init__` builds it.
fn sequence(blocks: &[usize]) -> Vec<El> {
    let mut v = vec![El::Conv { bias: true, last: false }, El::Relu];
    for (g, &n) in blocks.iter().enumerate() {
        let fin = g + 1 == blocks.len();
        for _ in 0..n {
            v.push(El::Block);
        }
        if !fin {
            v.push(El::Up);
        }
        v.push(El::Conv { bias: fin, last: fin });
    }
    v
}

struct Syn {
    names: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Syn {
    fn add(&mut self, name: &str, shape: &[usize], scale: f32, seed: &mut u64) {
        *seed += 1;
        let d: Vec<f32> = rnd(*seed, shape.iter().product()).iter().map(|v| v * scale).collect();
        self.names.push((name.to_string(), shape.to_vec(), d));
    }
    fn conv(&mut self, base: &str, cin: usize, cout: usize, bias: bool, seed: &mut u64) {
        let s = 1.9 / ((cin * 9) as f32).sqrt();
        self.add(&format!("{base}.weight"), &[cout, cin, 3, 3], s, seed);
        if bias {
            self.add(&format!("{base}.bias"), &[cout], 0.15, seed);
        }
    }
    fn weights(&self, kind: u8) -> Weights {
        Weights::from_tensors(
            self.names
                .iter()
                .map(|(n, s, d)| {
                    let w = match kind {
                        0 => WTensor::from_f32(s, d),
                        1 => WTensor::from_f16(s, d),
                        _ => WTensor::from_bf16(s, d),
                    };
                    (n.clone(), w)
                })
                .collect(),
        )
    }
}

fn synthetic(cfg: &TaesdConfig, seed0: u64) -> Syn {
    let mut s = Syn { names: vec![] };
    let mut seed = seed0;
    let c = cfg.channels;
    for (i, e) in sequence(&cfg.blocks).iter().enumerate() {
        let base = format!("decoder.layers.{i}");
        match *e {
            El::Conv { bias, last } => {
                let (cin, cout) = if i == 0 { (cfg.in_channels, c) } else if last { (c, cfg.out_channels) } else { (c, c) };
                s.conv(&base, cin, cout, bias, &mut seed);
            }
            El::Block => {
                for j in [0, 2, 4] {
                    s.conv(&format!("{base}.conv.{j}"), c, c, true, &mut seed);
                }
            }
            El::Relu | El::Up => {}
        }
    }
    s
}

fn small_cfg() -> TaesdConfig {
    // 8 wide, [2,1,2,1] blocks = three upsamples (8x), 4 latent channels, 3 out; a scaling factor that is not 1 so that a missing
    // division is visible
    TaesdConfig { in_channels: 4, out_channels: 3, channels: 8, blocks: vec![2, 1, 2, 1], latent_magnitude: 3.0, scaling: 0.5 }
}

// ---------------------------------------------------------------------------------------------------------------------
// the naive f64 reference (written from the diffusers source, not from `taesd.rs`)

#[derive(Clone)]
struct F {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f64>,
}

fn getw(w: &Weights, n: &str) -> Vec<f64> {
    w.get(n).unwrap_or_else(|e| panic!("no {n}: {e}")).to_f32().iter().map(|v| *v as f64).collect()
}

fn r_conv(x: &F, w: &Weights, base: &str, cout: usize, bias: bool) -> F {
    let wt = getw(w, &format!("{base}.weight"));
    let b = if bias { getw(w, &format!("{base}.bias")) } else { vec![0.0; cout] };
    let mut o = F { c: cout, h: x.h, w: x.w, d: vec![0.0; cout * x.h * x.w] };
    for co in 0..cout {
        for oy in 0..x.h {
            for ox in 0..x.w {
                let mut a = b[co];
                for ci in 0..x.c {
                    for ky in 0..3usize {
                        for kx in 0..3usize {
                            let (iy, ix) = (oy as isize + ky as isize - 1, ox as isize + kx as isize - 1);
                            if iy < 0 || ix < 0 || iy >= x.h as isize || ix >= x.w as isize {
                                continue;
                            }
                            a += x.d[(ci * x.h + iy as usize) * x.w + ix as usize] * wt[((co * x.c + ci) * 3 + ky) * 3 + kx];
                        }
                    }
                }
                o.d[(co * o.h + oy) * o.w + ox] = a;
            }
        }
    }
    o
}

fn r_relu(mut x: F) -> F {
    x.d.iter_mut().for_each(|v| *v = v.max(0.0));
    x
}

fn r_up(x: &F) -> F {
    let mut o = F { c: x.c, h: 2 * x.h, w: 2 * x.w, d: vec![0.0; x.c * 4 * x.h * x.w] };
    for c in 0..x.c {
        for y in 0..o.h {
            for xx in 0..o.w {
                o.d[(c * o.h + y) * o.w + xx] = x.d[(c * x.h + y / 2) * x.w + xx / 2];
            }
        }
    }
    o
}

/// The whole decoder in f64; returns the image in [-1, 1] ("x.mul(2).sub(1)").
fn reference(w: &Weights, cfg: &TaesdConfig, lat: &Tensor) -> F {
    let c = cfg.channels;
    let mut x = F { c: lat.shape[1], h: lat.shape[2], w: lat.shape[3], d: lat.data.iter().map(|v| *v as f64 / cfg.scaling as f64).collect() };
    let m = cfg.latent_magnitude as f64;
    x.d.iter_mut().for_each(|v| *v = (*v / m).tanh() * m);
    for (i, e) in sequence(&cfg.blocks).iter().enumerate() {
        let base = format!("decoder.layers.{i}");
        x = match *e {
            El::Conv { bias, last } => r_conv(&x, w, &base, if last { cfg.out_channels } else { c }, bias),
            El::Relu => r_relu(x),
            El::Up => r_up(&x),
            El::Block => {
                let y = r_relu(r_conv(&x, w, &format!("{base}.conv.0"), c, true));
                let y = r_relu(r_conv(&y, w, &format!("{base}.conv.2"), c, true));
                let mut y = r_conv(&y, w, &format!("{base}.conv.4"), c, true);
                y.d.iter_mut().zip(&x.d).for_each(|(a, b)| *a += *b);
                r_relu(y)
            }
        };
    }
    x.d.iter_mut().for_each(|v| *v = *v * 2.0 - 1.0);
    x
}

fn latent(h: usize, w: usize, amp: f32, seed: u64) -> Tensor {
    Tensor::new(vec![1, 4, h, w], rnd(seed, 4 * h * w).iter().map(|v| v * amp).collect()).unwrap()
}

/// Largest error relative to the magnitude of the reference image.
fn rel_err(got: &Tensor, want: &F) -> f64 {
    assert_eq!(got.shape, vec![1, want.c, want.h, want.w]);
    let scale = want.d.iter().fold(1.0f64, |a, v| a.max(v.abs()));
    got.data.iter().zip(&want.d).map(|(g, w)| (*g as f64 - w).abs()).fold(0.0, f64::max) / scale
}

fn check_decoder(kind: u8) {
    let cfg = small_cfg();
    let syn = synthetic(&cfg, 500);
    let w = syn.weights(kind);
    let dec = Taesd::load(&w, cfg.clone()).unwrap();
    // a non-square latent, amplitude large enough that the clamp matters (|x| up to 12, 3 tanh(x/3) saturates near 3)
    let lat = latent(3, 5, 12.0, 77);
    let got = dec.decode_tensor(&lat, &|_| {}, &no_cancel()).unwrap();
    assert_eq!(got.shape, vec![1, 3, 24, 40]);
    let want = reference(&w, &cfg, &lat);
    let e = rel_err(&got, &want);
    let spread = want.d.iter().cloned().fold(f64::MIN, f64::max) - want.d.iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread > 0.5, "the reference image is nearly flat ({spread}): the test has no teeth");
    assert!(e < 1e-3, "kind {kind}: relative error {e}");
}

#[test]
fn decoder_matches_the_f64_reference_f32_weights() {
    check_decoder(0);
}

#[test]
fn decoder_matches_the_f64_reference_f16_and_bf16_weights() {
    check_decoder(1);
    check_decoder(2);
}

#[test]
fn a_saturated_latent_decodes_like_the_clamped_one() {
    // values far beyond the clamp (|x| >= 20 and 50 times that) both end up at +-3 (tanh(6.7) = 0.99999), so the pictures must agree
    let cfg = small_cfg();
    let syn = synthetic(&cfg, 900);
    let w = syn.weights(0);
    let dec = Taesd::load(&w, cfg).unwrap();
    let signs = rnd(5, 16);
    let mags = rnd(6, 16);
    let base: Vec<f32> = signs.iter().zip(&mags).map(|(s, m)| s.signum() * (20.0 + 10.0 * m.abs())).collect();
    let a = dec.decode_tensor(&Tensor::new(vec![1, 4, 2, 2], base.clone()).unwrap(), &|_| {}, &no_cancel()).unwrap();
    let b = dec.decode_tensor(&Tensor::new(vec![1, 4, 2, 2], base.iter().map(|v| v * 50.0).collect()).unwrap(), &|_| {}, &no_cancel()).unwrap();
    assert!(a.data.iter().all(|v| v.is_finite()) && b.data.iter().all(|v| v.is_finite()));
    let d = a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    let scale = a.data.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    assert!(d / scale < 1e-3, "clamp: {d} vs scale {scale}");
}

// ---------------------------------------------------------------------------------------------------------------------
// the layout of the real file

/// The tensors of the real SDXS `vae/diffusion_pytorch_model.safetensors` decoder, from its header (`ig0/data/sdxs/vae.hdr.json`):
/// conv `layers.0` (64x4x3x3 + bias), blocks at 2 3 4 | 7 8 9 | 12 13 14 | 17 (`conv.0/2/4`, each 64x64x3x3 + bias), plain convs
/// without bias at 6 11 16, the output conv 18 (3x64x3x3 + bias); 5, 10, 15 are the upsamples and 1 the ReLU (no parameters).
fn sdxs_real_names() -> Vec<(String, Vec<usize>)> {
    let mut v = vec![("decoder.layers.0.weight".to_string(), vec![64, 4, 3, 3]), ("decoder.layers.0.bias".to_string(), vec![64])];
    for b in [2, 3, 4, 7, 8, 9, 12, 13, 14, 17] {
        for j in [0, 2, 4] {
            v.push((format!("decoder.layers.{b}.conv.{j}.weight"), vec![64, 64, 3, 3]));
            v.push((format!("decoder.layers.{b}.conv.{j}.bias"), vec![64]));
        }
    }
    for p in [6, 11, 16] {
        v.push((format!("decoder.layers.{p}.weight"), vec![64, 64, 3, 3]));
    }
    v.push(("decoder.layers.18.weight".to_string(), vec![3, 64, 3, 3]));
    v.push(("decoder.layers.18.bias".to_string(), vec![3]));
    v
}

fn real_layout_weights(skip: Option<&str>, wrong_shape: Option<&str>) -> Weights {
    Weights::from_tensors(
        sdxs_real_names()
            .into_iter()
            .filter(|(n, _)| Some(n.as_str()) != skip)
            .map(|(n, mut s)| {
                if Some(n.as_str()) == wrong_shape {
                    s[0] += 1;
                }
                let len: usize = s.iter().product();
                let w = WTensor::from_f32(&s, &vec![0.01f32; len]);
                (n, w)
            })
            .collect(),
    )
}

#[test]
fn the_sdxs_layout_of_the_real_file_loads() {
    assert_eq!(sdxs_real_names().len(), 2 + 60 + 3 + 2);
    let w = real_layout_weights(None, None);
    assert!(is_taesd(&w));
    let t = Taesd::load(&w, TaesdConfig::sdxs()).unwrap();
    assert_eq!(t.config().upscale(), 8);
    // the real file also holds the encoder: it must not matter
    let mut v: Vec<(String, WTensor<'static>)> = vec![];
    for (n, s) in sdxs_real_names() {
        let len: usize = s.iter().product();
        v.push((n, WTensor::from_f32(&s, &vec![0.0f32; len])));
    }
    v.push(("encoder.layers.0.weight".into(), WTensor::from_f32(&[64, 3, 3, 3], &vec![0.0f32; 64 * 27])));
    assert!(Taesd::load(&Weights::from_tensors(v), TaesdConfig::sdxs()).is_ok());
}

#[test]
fn a_missing_or_misshapen_tensor_is_named() {
    let e = Taesd::load(&real_layout_weights(Some("decoder.layers.12.conv.2.bias"), None), TaesdConfig::sdxs()).err().unwrap();
    assert!(e.contains("decoder.layers.12.conv.2.bias"), "{e}");
    let e = Taesd::load(&real_layout_weights(None, Some("decoder.layers.16.weight")), TaesdConfig::sdxs()).err().unwrap();
    assert!(e.contains("decoder.layers.16.weight"), "{e}");
    // another number of blocks than the file has is a missing tensor, not a panic
    let mut c = TaesdConfig::sdxs();
    c.blocks = vec![3, 3, 3, 3];
    assert!(Taesd::load(&real_layout_weights(None, None), c).is_err());
}

#[test]
fn full_vae_files_are_not_taesd() {
    let w = Weights::from_tensors(vec![
        ("decoder.conv_in.weight".into(), WTensor::from_f32(&[512, 4, 3, 3], &vec![0.0; 512 * 36])),
        ("decoder.conv_in.bias".into(), WTensor::from_f32(&[512], &vec![0.0; 512])),
    ]);
    assert!(!is_taesd(&w));
    assert!(!is_taesd(&Weights::from_tensors(vec![])));
}

// ---------------------------------------------------------------------------------------------------------------------
// configuration

const SDXS_VAE_JSON: &str = r#"{"_class_name":"AutoencoderTiny","_diffusers_version":"0.20.0.dev0","act_fn":"relu",
"block_out_channels":[64,64,64,64],"decoder_block_out_channels":[64,64,64,64],"encoder_block_out_channels":[64,64,64,64],
"force_upcast":false,"in_channels":3,"latent_channels":4,"latent_magnitude":3,"latent_shift":0.5,"num_decoder_blocks":[3,3,3,1],
"num_encoder_blocks":[1,3,3,3],"out_channels":3,"sample_size":512,"scaling_factor":1.0,"upsampling_scaling_factor":2}"#;

#[test]
fn the_config_of_the_sdxs_repository_is_read() {
    assert_eq!(TaesdConfig::from_json(SDXS_VAE_JSON).unwrap(), TaesdConfig::sdxs());
}

#[test]
fn unsupported_configs_are_errors() {
    let kl = SDXS_VAE_JSON.replace("AutoencoderTiny", "AutoencoderKL");
    assert!(TaesdConfig::from_json(&kl).unwrap_err().contains("AutoencoderKL"));
    assert!(TaesdConfig::from_json(&SDXS_VAE_JSON.replace("\"relu\"", "\"gelu\"")).is_err());
    assert!(TaesdConfig::from_json(&SDXS_VAE_JSON.replace("\"upsampling_scaling_factor\":2", "\"upsampling_scaling_factor\":4")).is_err());
    assert!(TaesdConfig::from_json(&SDXS_VAE_JSON.replace("\"decoder_block_out_channels\":[64,64,64,64]", "\"decoder_block_out_channels\":[64,32,64,64]")).is_err());
    assert!(TaesdConfig::from_json(&SDXS_VAE_JSON.replace("[3,3,3,1]", "[3,3,3]")).is_err());
    assert!(TaesdConfig::from_json("{").is_err());
    assert!(TaesdConfig::from_json("{}").is_err());
}

// ---------------------------------------------------------------------------------------------------------------------
// output, cancel, progress, input checks

#[test]
fn the_8_bit_conversion_is_exact() {
    // raw decoder values in [-1,1]: -1 -> 0, 0 -> 128 (0.5 * 255 + 0.5 = 128.0), 1 -> 255, beyond the range clamps, 0.3 -> 166
    let t = Tensor::new(vec![1, 3, 1, 2], vec![-1.0, 3.0, 0.0, -3.0, 1.0, 0.3]).unwrap();
    let img = to_rgb(&t);
    assert_eq!((img.width, img.height), (2, 1));
    // planar [r0 r1 | g0 g1 | b0 b1] -> interleaved pixel 0 = (r0, g0, b0), pixel 1 = (r1, g1, b1)
    assert_eq!(img.rgb, vec![0, 128, 255, 255, 0, 166]);
}

#[test]
fn progress_reaches_one_and_cancel_stops() {
    let cfg = small_cfg();
    let w = synthetic(&cfg, 31).weights(0);
    let dec = Taesd::load(&w, cfg).unwrap();
    let seen = std::sync::Mutex::new(vec![]);
    dec.decode(&latent(2, 2, 1.0, 3), &|p| seen.lock().unwrap().push(p), &no_cancel()).unwrap();
    let s = seen.lock().unwrap();
    assert!(s.windows(2).all(|p| p[0] < p[1]), "progress must increase: {s:?}");
    assert!((s.last().unwrap() - 1.0).abs() < 1e-6);
    let e = dec.decode(&latent(2, 2, 1.0, 3), &|_| {}, &AtomicBool::new(true)).err().unwrap();
    assert!(e.contains("cancelled"), "{e}");
}

#[test]
fn bad_latent_shapes_are_errors() {
    let cfg = small_cfg();
    let w = synthetic(&cfg, 31).weights(0);
    let dec = Taesd::load(&w, cfg).unwrap();
    for shape in [vec![1, 3, 2, 2], vec![2, 4, 2, 2], vec![4, 2, 2]] {
        let n: usize = shape.iter().product();
        let t = Tensor::new(shape, vec![0.0; n]).unwrap();
        assert!(dec.decode_tensor(&t, &|_| {}, &no_cancel()).is_err());
    }
}

#[test]
fn the_picture_is_eight_times_the_latent() {
    let cfg = small_cfg();
    let w = synthetic(&cfg, 31).weights(0);
    let dec = Taesd::load(&w, cfg).unwrap();
    let img = dec.decode(&latent(4, 6, 1.0, 9), &|_| {}, &no_cancel()).unwrap();
    assert_eq!((img.width, img.height, img.rgb.len()), (48, 32, 48 * 32 * 3));
}

// ---------------------------------------------------------------------------------------------------------------------
// real weights (ignored; the lead or the owner runs them with the file)

/// `BURITI_TEST_TAESD=<vae.safetensors of SDXS> [BURITI_TEST_VAE=<full SD VAE>] [BURITI_TEST_OUT=<dir>]`
/// `cargo test real_taesd_decode -- --ignored --nocapture`. Decodes a fixed pseudo-random latent at 256 and 512 pixels, writes the
/// pictures and, when the full VAE is given, decodes the same latent (divided by the SD scaling factor inside) with it as well.
#[test]
#[ignore]
fn real_taesd_decode() {
    let Ok(path) = std::env::var("BURITI_TEST_TAESD") else {
        println!("BURITI_TEST_TAESD not set; nothing to do");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("BURITI_TEST_OUT").unwrap_or_else(|_| ".".into()));
    let w = Weights::open(std::path::Path::new(&path)).unwrap();
    assert!(is_taesd(&w));
    let t = Taesd::load(&w, TaesdConfig::sdxs()).unwrap();
    for px in [32usize, 64] {
        let lat = latent(px, px, 1.5, 1234);
        crate::imagegen::ops::diag_reset();
        let t0 = std::time::Instant::now();
        let img = t.decode(&lat, &|_| {}, &no_cancel()).unwrap();
        println!("TAESD decode {}x{}: {:.2} s", img.width, img.height, t0.elapsed().as_secs_f64());
        println!("{}", crate::imagegen::ops::diag_report());
        let mean = img.rgb.iter().map(|v| *v as f64).sum::<f64>() / img.rgb.len() as f64;
        println!("mean pixel value {mean:.1} (0..255)");
        img.write_png(&out.join(format!("taesd_{}.png", img.width))).unwrap();
    }
}

/// Decodes the SAME real latent with the TAESD of SDXS and with the full SD VAE and prints the PSNR between the two pictures. The latent
/// is the final latent of an SD-Turbo run (`latent_final.f32` of a `BURITI_IMG_DUMP` folder, `[1,4,h,w]`, h = w = sqrt(len / 4), in the
/// 0.18215-scaled space the sampler works in). The full VAE divides by 0.18215 itself; TAESD has scaling factor 1 and the same latent
/// space as the unscaled SD latent (its README), so it is given `x / 0.18215`. They are different networks: the pictures must look
/// alike, not match; the number is a rough measure. `BURITI_TEST_TAESD`, `BURITI_TEST_VAE` (SD-Turbo `vae.safetensors`),
/// `BURITI_TEST_LATENT`, `BURITI_TEST_OUT`.
#[test]
#[ignore]
fn real_taesd_vs_full_vae_same_latent() {
    let (Ok(tp), Ok(vp), Ok(lp)) = (std::env::var("BURITI_TEST_TAESD"), std::env::var("BURITI_TEST_VAE"), std::env::var("BURITI_TEST_LATENT")) else {
        println!("BURITI_TEST_TAESD, BURITI_TEST_VAE and BURITI_TEST_LATENT not set; nothing to do");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("BURITI_TEST_OUT").unwrap_or_else(|_| ".".into()));
    let raw = std::fs::read(&lp).unwrap();
    let data: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let side = ((data.len() / 4) as f64).sqrt() as usize;
    assert_eq!(side * side * 4, data.len(), "the latent file is not [1,4,s,s]");
    let wt = Weights::open(std::path::Path::new(&tp)).unwrap();
    let t = Taesd::load(&wt, TaesdConfig::sdxs()).unwrap();
    let wv = Weights::open(std::path::Path::new(&vp)).unwrap();
    let v = crate::imagegen::vae::Vae::load(&wv).unwrap();
    let x = Tensor::new(vec![1, 4, side, side], data).unwrap();
    let b = v.decode(&x, &|_| {}, &no_cancel()).unwrap();
    let mut z = x.clone();
    z.data.iter_mut().for_each(|e| *e /= crate::imagegen::vae::SCALING_FACTOR);
    let a = t.decode(&z, &|_| {}, &no_cancel()).unwrap();
    let mse = a.rgb.iter().zip(&b.rgb).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum::<f64>() / a.rgb.len() as f64;
    println!("PSNR TAESD (x / 0.18215) vs full VAE on the same SD-Turbo latent, {}x{}: {:.2} dB", a.width, a.height, 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10());
    a.write_png(&out.join("same_latent_taesd.png")).unwrap();
    b.write_png(&out.join("same_latent_fullvae.png")).unwrap();
}

// ---------------------------------------------------------------------------------------------------------------------
// the catalog entry and what the pipeline reads from the folder

#[test]
fn the_sdxs_catalog_entry_matches_what_the_pipeline_reads() {
    let e = crate::imagegen::catalog::find("sdxs-512-dreamshaper").expect("catalog entry");
    // the flat names `pipeline.rs` opens (the same as SD-Turbo's), plus the configs that tell the family
    for n in ["unet.safetensors", "text_encoder.safetensors", "vae.safetensors", "vocab.json", "merges.txt", "vae_config.json", "unet_config.json", "scheduler_config.json", "LICENSE.md"] {
        assert!(e.files.iter().any(|f| f.name == n), "missing {n}");
    }
    // one step, no guidance, the 512 model
    assert_eq!((e.default_steps, e.max_steps, e.default_size), (1, 1, 512));
    assert_eq!(e.guidance, 0.0);
    // sizes and hashes read over HTTP (the three LFS files: X-Linked-ETag, the others hashed after download)
    let f = |n: &str| e.files.iter().find(|f| f.name == n).unwrap();
    assert_eq!((f("vae.safetensors").size, f("vae.safetensors").sha256), (9_793_292, "d7956d561b1efbd861ad9b03fd8f01510f9e87eddc07bdfd20837009433f6ee5"));
    assert_eq!(f("unet.safetensors").size, 1_263_018_648);
    assert_eq!(f("text_encoder.safetensors").size, 492_265_168);
    // the SDXS tokenizer files are the ones of SD-Turbo (same BPE): same hashes
    let sd = crate::imagegen::catalog::find("sd-turbo").unwrap();
    for n in ["vocab.json", "merges.txt"] {
        assert_eq!(f(n).sha256, sd.files.iter().find(|x| x.name == n).unwrap().sha256);
    }
    assert!(e.license.contains("RAIL"));
}
