//! Tests of the SDXL support. Nothing here needs a real model: a synthetic SDXL-shaped FOLDER (tiny random weights, two tiny text encoders,
//! a three-level UNet with the `text_time` added embedding, a 32-channel decoder) goes through the real pipeline and is checked against
//! independent recomputations of every new step. The operations themselves are tested where they live: the UNet with the added embedding
//! against an f64 graph (`unet_tests.rs`), the penultimate state and the pooled row against an f64 graph (`clip_tests.rs`), the x0 step and
//! the trailing tables below. Planted defects `BURITI_PLANT_A20_SDXL=1..14` (see `sdxl.rs`) must each fail at least one of them.
//! The real-file tests are `#[ignore]`: see the commands in the comment above `real_sdxl_lightning_folder`.

use super::*;
use crate::imagegen::clip::ClipTextEncoder;
use crate::imagegen::ops::tests::rnd;
use crate::imagegen::pipeline;
use crate::imagegen::sched::Prediction;
use crate::imagegen::unet::tests::{cfg_sdxl_like, synthetic_tensors};
use std::path::PathBuf;

type T3 = (String, Vec<usize>, Vec<f32>);

// ---------------------------------------------------------------------------------------------------------------------
// small pieces

#[test]
fn the_size_ids_are_original_crop_and_target_with_height_first() {
    assert_eq!(time_ids(1024, 768), [768.0, 1024.0, 0.0, 0.0, 768.0, 1024.0]);
    assert_eq!(time_ids(512, 512), [512.0, 512.0, 0.0, 0.0, 512.0, 512.0]);
}

#[test]
fn the_two_encoders_are_joined_with_the_first_one_in_front() {
    let a = Tensor::new(vec![1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = Tensor::new(vec![1, 2, 2], vec![10.0, 20.0, 30.0, 40.0]).unwrap();
    let c = concat_features(&a, &b).unwrap();
    assert_eq!(c.shape, vec![1, 2, 5]);
    assert_eq!(c.data, vec![1.0, 2.0, 3.0, 10.0, 20.0, 4.0, 5.0, 6.0, 30.0, 40.0]);
    let short = Tensor::new(vec![1, 1, 2], vec![0.0, 0.0]).unwrap();
    assert!(concat_features(&a, &short).is_err());
}

/// diffusers `EulerDiscreteScheduler.from_config(base config, timestep_spacing="trailing")`: `arange(1000, 0, -1000/n).round() - 1`.
fn trailing(n: usize) -> Vec<usize> {
    (0..n).map(|k| ((1000.0 - k as f64 * 1000.0 / n as f64) + 0.5).floor() as usize - 1).collect()
}

/// The real `scheduler/scheduler_config.json` of stabilityai/stable-diffusion-xl-base-1.0 (it says `leading`).
const BASE_SCHED: &str = r#"{"_class_name":"EulerDiscreteScheduler","_diffusers_version":"0.19.0.dev0","beta_end":0.012,"beta_schedule":"scaled_linear","beta_start":0.00085,"clip_sample":false,"interpolation_type":"linear","num_train_timesteps":1000,"prediction_type":"epsilon","sample_max_value":1.0,"set_alpha_to_one":false,"skip_prk_steps":true,"steps_offset":1,"timestep_spacing":"leading","trained_betas":null,"use_karras_sigmas":false}"#;

/// The naive running product of `sigma_i = sqrt((1 - ac_i) / ac_i)` with the powers written out.
fn naive_sigma(i: usize) -> f64 {
    let mut ac = 1.0f64;
    for j in 0..=i {
        let a = 0.00085f64.powf(0.5);
        let b = 0.012f64.powf(0.5);
        let beta = (a + (b - a) * (j as f64) / 999.0).powi(2);
        ac *= 1.0 - beta;
    }
    ((1.0 - ac) / ac).powf(0.5)
}

#[test]
fn a_distilled_sdxl_schedule_is_trailing_whatever_the_base_config_says() {
    let base = SchedConfig::from_json(BASE_SCHED).unwrap();
    assert_eq!(base.spacing, Spacing::Leading, "the SDXL base repository ships leading");
    assert_eq!(base.prediction, Prediction::Epsilon);
    for n in [1usize, 2, 4, 8] {
        let s = Schedule::new(&distilled_sched(base.clone()), n).unwrap();
        assert_eq!(s.timesteps, trailing(n), "n={n}");
        for (k, t) in s.timesteps.iter().enumerate() {
            assert!((s.sigmas[k] - naive_sigma(*t)).abs() < 1e-9 * s.sigmas[k].max(1.0), "n={n} k={k}");
        }
        assert_eq!(*s.sigmas.last().unwrap(), 0.0);
        assert!((s.init_sigma - 14.614641229333646).abs() < 1e-9, "trailing spacing starts from sigma_max");
    }
    // the Lightning checkpoints: 2 steps 999 499, 4 steps 999 749 499 249, 8 steps 999 874 ... 124
    assert_eq!(trailing(8), vec![999, 874, 749, 624, 499, 374, 249, 124]);
    let s4 = Schedule::new(&distilled_sched(base.clone()), 4).unwrap();
    for (a, b) in s4.sigmas.iter().zip([14.61464, 4.08173, 1.61289, 0.69320, 0.0]) {
        assert!((a - b).abs() < 6e-6, "{a} vs {b}");
    }
    // the same base config with its own spacing would start from other timesteps (what the planted defect does)
    let lead = Schedule::new(&base, 4).unwrap();
    assert_eq!(lead.timesteps, vec![751, 501, 251, 1]);
}

#[test]
fn the_x0_prediction_follows_diffusers_and_ends_on_the_prediction() {
    let one = SchedConfig::from_json(&BASE_SCHED.replace("\"epsilon\"", "\"sample\"").replace("\"leading\"", "\"trailing\"")).unwrap();
    assert_eq!(one.prediction, Prediction::Sample);
    assert_eq!(one.spacing, Spacing::Trailing);
    assert!(SchedConfig::from_json(&BASE_SCHED.replace("\"epsilon\"", "\"v_prediction\"")).is_err());
    // one step: x_1 = x_0 - (x_0 - pred) / sigma * sigma = the prediction
    let s = Schedule::new(&one, 1).unwrap();
    assert_eq!(s.timesteps, vec![999]);
    assert_eq!(s.prediction, Prediction::Sample);
    let noise = [0.5f32, -1.0, 2.0, 0.25];
    let mut x = s.initial_latent(&noise, &[1, 4, 1, 1]).unwrap();
    let pred = Tensor::new(vec![1, 4, 1, 1], vec![0.1, 0.2, -0.3, 0.4]).unwrap();
    s.step(&mut x, &pred, 0).unwrap();
    for i in 0..4 {
        assert!((x.data[i] - pred.data[i]).abs() < 1e-4, "{} vs {}", x.data[i], pred.data[i]);
    }
    // the input scaling is the same as for epsilon models (diffusers scale_model_input does not look at the prediction type)
    let x0 = s.initial_latent(&noise, &[1, 4, 1, 1]).unwrap();
    let inp = s.scale_input(&x0, 0);
    let f = 1.0 / (s.sigmas[0] * s.sigmas[0] + 1.0).sqrt();
    for (a, b) in inp.data.iter().zip(&x0.data) {
        assert!((*a as f64 - *b as f64 * f).abs() < 1e-5);
    }
    // four steps against a transcription of `EulerDiscreteScheduler.step` (prediction_type "sample"), in f64, with a model whose x0
    // output changes at every step
    let s = Schedule::new(&one, 4).unwrap();
    let mut x = Tensor::new(vec![1, 4, 1, 1], noise.iter().map(|v| v * s.init_sigma as f32).collect()).unwrap();
    let mut xr: Vec<f64> = x.data.iter().map(|v| *v as f64).collect();
    for k in 0..4 {
        let out: Vec<f32> = (0..4).map(|i| ((i + 1) as f32 * 0.3 + k as f32 * 0.17).sin()).collect();
        let t = Tensor::new(vec![1, 4, 1, 1], out.clone()).unwrap();
        s.step(&mut x, &t, k).unwrap();
        let (sig, next) = (s.sigmas[k], s.sigmas[k + 1]);
        for i in 0..4 {
            let derivative = (xr[i] - out[i] as f64) / sig;
            xr[i] += derivative * (next - sig);
        }
        for i in 0..4 {
            assert!((x.data[i] as f64 - xr[i]).abs() < 2e-4 * xr[i].abs().max(1.0), "step {k} value {i}: {} vs {}", x.data[i], xr[i]);
        }
    }
    // and the same outputs read as noise predictions give a different image (the two formulas differ)
    let mut e = Schedule::new(&SchedConfig { prediction: Prediction::Epsilon, ..one.clone() }, 1).unwrap();
    e.prediction = Prediction::Epsilon;
    let mut y = e.initial_latent(&noise, &[1, 4, 1, 1]).unwrap();
    e.step(&mut y, &pred, 0).unwrap();
    assert!((y.data[0] - pred.data[0]).abs() > 0.5);
}

#[test]
fn the_vae_scale_comes_from_the_config_and_the_sd_value_is_untouched() {
    // the real SDXL vae/config.json says 0.13025; the SD-Turbo one says 0.18215 and must give exactly the old constant
    let sdxl = r#"{"_class_name":"AutoencoderKL","force_upcast":true,"latent_channels":4,"scaling_factor":0.13025}"#;
    assert_eq!(parse_scaling(sdxl).unwrap(), 0.13025f64 as f32);
    let sd = r#"{"_class_name":"AutoencoderKL","scaling_factor":0.18215}"#;
    assert_eq!(parse_scaling(sd).unwrap().to_bits(), SCALING_FACTOR.to_bits());
    assert_eq!(parse_scaling(r#"{"_class_name":"AutoencoderKL"}"#).unwrap().to_bits(), SCALING_FACTOR.to_bits());
    assert_eq!(0.18215f64 as f32, SCALING_FACTOR, "the f64 to f32 conversion gives the constant itself");
    assert!(parse_scaling(r#"{"scaling_factor":-1}"#).is_err());
    assert!(parse_scaling(r#"{"scaling_factor":"x"}"#).is_err());
    assert!(parse_scaling("{").is_err());
    assert_ne!(parse_scaling(sdxl).unwrap(), SCALING_FACTOR);
}

// ---------------------------------------------------------------------------------------------------------------------
// a synthetic SDXL folder

fn bytes_to_unicode() -> Vec<char> {
    let mut printable = vec![false; 256];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        printable[b as usize] = true;
    }
    let mut out = Vec::new();
    let mut n = 0u32;
    for b in 0..256usize {
        if printable[b] {
            out.push(char::from_u32(b as u32).unwrap());
        } else {
            out.push(char::from_u32(256 + n).unwrap());
            n += 1;
        }
    }
    out
}

/// 256 byte pieces, the same with `</w>`, then the two special tokens at their real ids; no merges (the merge count of the tokenizer is
/// the vocabulary size minus 514, so zero).
fn write_vocab(dir: &Path) {
    let enc = bytes_to_unicode();
    let mut names: Vec<(String, usize)> = Vec::new();
    for c in &enc {
        names.push((c.to_string(), names.len()));
    }
    for c in &enc {
        names.push((format!("{c}</w>"), names.len()));
    }
    names.push(("<|startoftext|>".into(), 49406));
    names.push(("<|endoftext|>".into(), 49407));
    let body: Vec<String> = names.iter().map(|(n, i)| format!("{}:{}", serde_json::to_string(n).unwrap(), i)).collect();
    std::fs::write(dir.join("vocab.json"), format!("{{{}}}", body.join(","))).unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
}

fn write_st(path: &Path, tensors: &[T3]) {
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (n, shape, d) in tensors {
        hdr.insert(n.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + d.len() * 4]}));
        off += d.len() * 4;
    }
    let h = serde_json::to_string(&hdr).unwrap();
    let mut b = (h.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(h.as_bytes());
    for (_, _, d) in tensors {
        for v in d {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, b).unwrap();
}

fn push(v: &mut Vec<T3>, seed: &mut u64, name: &str, shape: &[usize], scale: f32, off: f32) {
    *seed += 1;
    let n: usize = shape.iter().product();
    v.push((name.to_string(), shape.to_vec(), rnd(*seed, n).iter().map(|x| off + x * scale).collect()));
}

/// A CLIP text model with the diffusers names; `proj` > 0 adds `text_projection.weight [proj, d]`.
fn clip_tensors(d: usize, layers: usize, mlp: usize, proj: usize, mut seed: u64) -> Vec<T3> {
    let mut v = Vec::new();
    let s = &mut seed;
    push(&mut v, s, "text_model.embeddings.token_embedding.weight", &[49408, d], 1.0, 0.0);
    push(&mut v, s, "text_model.embeddings.position_embedding.weight", &[77, d], 0.5, 0.0);
    for i in 0..layers {
        let l = format!("text_model.encoder.layers.{i}.");
        for n in ["layer_norm1", "layer_norm2"] {
            push(&mut v, s, &format!("{l}{n}.weight"), &[d], 0.2, 1.0);
            push(&mut v, s, &format!("{l}{n}.bias"), &[d], 0.2, 0.0);
        }
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push(&mut v, s, &format!("{l}self_attn.{n}.weight"), &[d, d], 0.6, 0.0);
            push(&mut v, s, &format!("{l}self_attn.{n}.bias"), &[d], 0.3, 0.0);
        }
        push(&mut v, s, &format!("{l}mlp.fc1.weight"), &[mlp, d], 0.8, 0.0);
        push(&mut v, s, &format!("{l}mlp.fc1.bias"), &[mlp], 1.0, 0.0);
        push(&mut v, s, &format!("{l}mlp.fc2.weight"), &[d, mlp], 0.5, 0.0);
        push(&mut v, s, &format!("{l}mlp.fc2.bias"), &[d], 0.3, 0.0);
    }
    push(&mut v, s, "text_model.final_layer_norm.weight", &[d], 0.3, 1.5);
    push(&mut v, s, "text_model.final_layer_norm.bias", &[d], 0.5, 0.0);
    if proj > 0 {
        push(&mut v, s, "text_projection.weight", &[proj, d], 0.7, 0.0);
    }
    v
}

/// A decoder of 32 channels (the engine reads 32 GroupNorm groups) with 4 up blocks and 3 upsamplers: latent `h x w` gives `8h x 8w`.
fn vae_tensors() -> Vec<T3> {
    const C: usize = 32;
    let mut v = Vec::new();
    let mut seed = 900u64;
    let s = &mut seed;
    let conv = |v: &mut Vec<T3>, s: &mut u64, base: &str, cin: usize, cout: usize, k: usize| {
        push(v, s, &format!("{base}.weight"), &[cout, cin, k, k], 1.7 / ((cin * k * k) as f32).sqrt(), 0.0);
        push(v, s, &format!("{base}.bias"), &[cout], 0.1, 0.0);
    };
    let norm = |v: &mut Vec<T3>, s: &mut u64, base: &str| {
        push(v, s, &format!("{base}.weight"), &[C], 0.2, 1.0);
        push(v, s, &format!("{base}.bias"), &[C], 0.2, 0.0);
    };
    let resnet = |v: &mut Vec<T3>, s: &mut u64, base: &str| {
        norm(v, s, &format!("{base}.norm1"));
        conv(v, s, &format!("{base}.conv1"), C, C, 3);
        norm(v, s, &format!("{base}.norm2"));
        conv(v, s, &format!("{base}.conv2"), C, C, 3);
    };
    conv(&mut v, s, "decoder.conv_in", 4, C, 3);
    resnet(&mut v, s, "decoder.mid_block.resnets.0");
    norm(&mut v, s, "decoder.mid_block.attentions.0.group_norm");
    for n in ["to_q", "to_k", "to_v", "to_out.0"] {
        push(&mut v, s, &format!("decoder.mid_block.attentions.0.{n}.weight"), &[C, C], 0.4, 0.0);
        push(&mut v, s, &format!("decoder.mid_block.attentions.0.{n}.bias"), &[C], 0.1, 0.0);
    }
    resnet(&mut v, s, "decoder.mid_block.resnets.1");
    for i in 0..4 {
        resnet(&mut v, s, &format!("decoder.up_blocks.{i}.resnets.0"));
        if i < 3 {
            conv(&mut v, s, &format!("decoder.up_blocks.{i}.upsamplers.0.conv"), C, C, 3);
        }
    }
    norm(&mut v, s, "decoder.conv_norm_out");
    conv(&mut v, s, "decoder.conv_out", C, 3, 3);
    v
}

const UNET_JSON: &str = r#"{"_class_name":"UNet2DConditionModel","act_fn":"silu","addition_embed_type":"text_time","addition_time_embed_dim":8,
"attention_head_dim":[1,2,2],"block_out_channels":[8,16,16],"cross_attention_dim":40,"down_block_types":["DownBlock2D","CrossAttnDownBlock2D","CrossAttnDownBlock2D"],
"flip_sin_to_cos":true,"freq_shift":0,"in_channels":4,"layers_per_block":2,"mid_block_type":"UNetMidBlock2DCrossAttn","norm_eps":1e-05,"norm_num_groups":4,
"out_channels":4,"projection_class_embeddings_input_dim":72,"transformer_layers_per_block":[1,2,3],
"up_block_types":["CrossAttnUpBlock2D","CrossAttnUpBlock2D","UpBlock2D"],"use_linear_projection":true}"#;

const VAE_JSON: &str = r#"{"_class_name":"AutoencoderKL","force_upcast":true,"latent_channels":4,"scaling_factor":0.13025}"#;

const CLIP_A: (usize, usize, usize) = (16, 2, 32); // width, layers, mlp
const CLIP_B: (usize, usize, usize) = (24, 3, 48);

fn tmp(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("buriti-a20sdxl-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn folder(tag: &str, sched_json: &str) -> PathBuf {
    let d = tmp(tag);
    write_vocab(&d);
    write_st(&d.join("text_encoder.safetensors"), &clip_tensors(CLIP_A.0, CLIP_A.1, CLIP_A.2, 0, 100));
    write_st(&d.join("text_encoder_2.safetensors"), &clip_tensors(CLIP_B.0, CLIP_B.1, CLIP_B.2, CLIP_B.0, 200));
    write_st(&d.join("unet.safetensors"), &synthetic_tensors(&cfg_sdxl_like(), 8, 5));
    write_st(&d.join("vae.safetensors"), &vae_tensors());
    std::fs::write(d.join("unet_config.json"), UNET_JSON).unwrap();
    std::fs::write(d.join("vae_config.json"), VAE_JSON).unwrap();
    std::fs::write(d.join("scheduler_config.json"), sched_json).unwrap();
    d
}

fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
    std::fs::read(dir.join(format!("{name}.f32"))).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn req(prompt: &str, w: u32, h: u32, steps: u32, seed: u64) -> GenRequest {
    GenRequest { prompt: prompt.into(), negative_prompt: None, width: w, height: h, steps, seed, guidance: 0.0, fast_decode: true }
}

fn run_dump(d: &Path, r: &GenRequest) -> (GenResult, PathBuf) {
    let dump = d.join(format!("dump-{}-{}-{}", r.steps, r.seed, r.prompt.len()));
    let (res, _) = pipeline::run(d, r, &AtomicBool::new(false), &|_| {}, Some(&dump)).expect("the synthetic SDXL folder must draw a picture");
    (res, dump)
}

#[test]
fn the_synthetic_folder_config_is_what_the_test_models_are_built_for() {
    assert_eq!(UNetConfig::from_json(UNET_JSON).unwrap(), cfg_sdxl_like());
    assert_eq!(parse_scaling(VAE_JSON).unwrap(), 0.13025f64 as f32);
}

/// The whole path against recomputations the test makes itself: the text context (each encoder through `encode`, not `encode_xl`), the
/// pooled row, the noise scale, the UNet input with the size ids of a NON-square picture, the Euler step and the decode.
#[test]
fn an_sdxl_folder_runs_the_whole_path_and_each_stage_matches_an_independent_computation() {
    let d = folder("eps", BASE_SCHED);
    let r = req("a cat", 128, 64, 1, 5);
    let (res, dump) = run_dump(&d, &r);
    assert_eq!((res.width, res.height, res.rgb.len()), (128, 64, 128 * 64 * 3));

    // -- the text context: [CLIP-A penultimate | CLIP-B penultimate], the pad ids 49407 and 0
    let ctx = read_f32(&dump, "text_context");
    let pooled = read_f32(&dump, "pooled");
    assert_eq!(ctx.len(), 77 * 40);
    assert_eq!(pooled.len(), CLIP_B.0);
    let (vocab, merges) = (d.join("vocab.json"), d.join("merges.txt"));
    let wa = Weights::open(&d.join("text_encoder.safetensors")).unwrap();
    let wb = Weights::open(&d.join("text_encoder_2.safetensors")).unwrap();
    let (ca, cb) = (ClipConfig::detect(&wa, "text_model.").unwrap(), ClipConfig::detect(&wb, "text_model.").unwrap());
    let ids_a = ClipTokenizer::from_files(&vocab, &merges, 49407).unwrap().encode("a cat");
    let ids_b = ClipTokenizer::from_files(&vocab, &merges, 0).unwrap().encode("a cat");
    assert_eq!(ids_a.len(), 77);
    assert_ne!(ids_a, ids_b, "the two tokenizers differ in the pad id");
    let pen_a = ClipTextEncoder::new(&wa, ClipConfig { layers: ca.layers - 1, final_norm: false, ..ca.clone() }, "text_model.").unwrap().encode(&ids_a).unwrap();
    let pen_b = ClipTextEncoder::new(&wb, ClipConfig { layers: cb.layers - 1, final_norm: false, ..cb.clone() }, "text_model.").unwrap().encode(&ids_b).unwrap();
    for t in 0..77 {
        assert_eq!(&ctx[t * 40..t * 40 + 16], &pen_a.data[t * 16..(t + 1) * 16], "position {t}: the first 16 features are CLIP-A's");
        assert_eq!(&ctx[t * 40 + 16..(t + 1) * 40], &pen_b.data[t * 24..(t + 1) * 24], "position {t}: the last 24 features are CLIP-B's");
    }
    // -- the pooled row: the end-token row of CLIP-B's full output (final norm applied) through text_projection
    let full_b = ClipTextEncoder::new(&wb, cb.clone(), "text_model.").unwrap().encode(&ids_b).unwrap();
    let eos = ids_b.iter().position(|&i| i == 49407).unwrap();
    let row = Tensor::new(vec![1, 1, 24], full_b.data[eos * 24..(eos + 1) * 24].to_vec()).unwrap();
    let want_pooled = ops::linear(&row, &wb.get("text_projection.weight").unwrap(), None).unwrap();
    assert_eq!(pooled, want_pooled.data);

    // -- the noise: one trailing step starts from sigma_max (14.6146...)
    let noise = read_f32(&dump, "noise");
    let init = read_f32(&dump, "latent_init");
    assert_eq!(init.len(), 4 * 8 * 16);
    for (a, n) in init.iter().zip(&noise) {
        assert!((*a as f64 - *n as f64 * 14.614641229333646).abs() < 1e-4 * (1.0 + a.abs() as f64), "{a} vs {n}");
    }

    // -- the UNet pass with the size ids of a 128 x 64 picture: [64, 128, 0, 0, 64, 128] (height first)
    let ucfg = UNetConfig::from_json(UNET_JSON).unwrap();
    let wu = Weights::open(&d.join("unet.safetensors")).unwrap();
    let unet = UNet::load(&wu, ucfg).unwrap();
    let sig = 14.614641229333646f64;
    let f = (1.0 / (sig * sig + 1.0).sqrt()) as f32;
    let inp = Tensor::new(vec![1, 4, 8, 16], init.iter().map(|v| v * f).collect()).unwrap();
    let ctx_t = Tensor::new(vec![1, 77, 40], ctx.clone()).unwrap();
    let ids = [64.0f32, 128.0, 0.0, 0.0, 64.0, 128.0];
    let out = unet.forward_full(&inp, 999.0, &ctx_t, None, Some(&Added { text_embeds: &pooled, time_ids: &ids }), &AtomicBool::new(false), &|_| {}).unwrap();
    let got = read_f32(&dump, "unet_out_0");
    let scale = out.data.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
    let diff = out.data.iter().zip(&got).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(diff <= 1e-5 * scale, "the UNet output of the pipeline differs from the independent pass by {diff}");

    // -- the Euler step of an epsilon model: x_1 = x_0 + eps * (0 - sigma_0)
    let fin = read_f32(&dump, "latent_final");
    for i in 0..fin.len() {
        let want = init[i] as f64 + got[i] as f64 * (0.0 - sig);
        assert!((fin[i] as f64 - want).abs() < 1e-3 * (1.0 + want.abs()), "latent {i}: {} vs {want}", fin[i]);
    }
    // -- the decode with the scale of the config (0.13025), not the SD one
    let wv = Weights::open(&d.join("vae.safetensors")).unwrap();
    let vae = Vae::load_config(&wv, VaeConfig { scaling: 0.13025f64 as f32, ..Default::default() }).unwrap();
    let img = vae.decode(&Tensor::new(vec![1, 4, 8, 16], fin.clone()).unwrap(), &|_| {}, &AtomicBool::new(false)).unwrap();
    assert_eq!(img.rgb, res.rgb);
    let lat = Tensor::new(vec![1, 4, 8, 16], fin).unwrap();
    let with_config = vae.decode_tensor(&lat, &|_| {}, &AtomicBool::new(false)).unwrap();
    let with_sd = Vae::load(&wv).unwrap().decode_tensor(&lat, &|_| {}, &AtomicBool::new(false)).unwrap();
    assert_ne!(with_config.data, with_sd.data, "the test must be able to tell the two scales apart");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_one_step_x0_checkpoint_ends_on_the_unet_output_and_the_epsilon_one_does_not() {
    let x0 = BASE_SCHED.replace("\"epsilon\"", "\"sample\"");
    let d = folder("x0", &x0);
    let (_, dump) = run_dump(&d, &req("a cat", 128, 64, 1, 5));
    let (out, fin) = (read_f32(&dump, "unet_out_0"), read_f32(&dump, "latent_final"));
    for i in 0..out.len() {
        assert!((fin[i] - out[i]).abs() < 1e-3 * (1.0 + out[i].abs()), "latent {i}: {} vs the x0 prediction {}", fin[i], out[i]);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn several_steps_are_deterministic_use_the_trailing_timesteps_and_react_to_prompt_and_seed() {
    let d = folder("multi", BASE_SCHED);
    let (a, dump) = run_dump(&d, &req("a cat", 64, 64, 4, 7));
    let (b, _) = run_dump(&d, &req("a cat", 64, 64, 4, 7));
    assert_eq!(a.rgb, b.rgb, "same request, same picture");
    let shapes: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dump.join("shapes.json")).unwrap()).unwrap();
    assert_eq!(shapes["timesteps"], serde_json::json!([999, 749, 499, 249]), "the base config says leading; the distilled path draws trailing");
    assert!(read_f32(&dump, "latent_final").iter().all(|v| v.is_finite()));
    let last = |p: &Path| read_f32(p, "latent_final");
    let (_, dc) = run_dump(&d, &req("a dog barking", 64, 64, 4, 7));
    assert_ne!(last(&dump), last(&dc), "the prompt must reach the picture");
    let (_, de) = run_dump(&d, &req("a cat", 64, 64, 4, 8));
    assert_ne!(last(&dump), last(&de), "the seed must reach the picture");
    let (_, d2) = run_dump(&d, &req("a cat", 64, 64, 2, 7));
    assert_ne!(last(&dump), last(&d2), "the number of steps must reach the picture");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_sdxl_folder_with_a_missing_piece_or_a_bad_request_is_an_error_not_a_guess() {
    let d = folder("err", BASE_SCHED);
    std::fs::remove_file(d.join("text_encoder_2.safetensors")).unwrap();
    let e = pipeline::run(&d, &req("a cat", 64, 64, 1, 1), &AtomicBool::new(false), &|_| {}, None).err().unwrap();
    assert!(e.contains("text_encoder_2.safetensors"), "{e}");
    // a second encoder without its projection (an SD-style CLIP file) is named
    write_st(&d.join("text_encoder_2.safetensors"), &clip_tensors(CLIP_B.0, CLIP_B.1, CLIP_B.2, 0, 200));
    let e = pipeline::run(&d, &req("a cat", 64, 64, 1, 1), &AtomicBool::new(false), &|_| {}, None).err().unwrap();
    assert!(e.contains("text_projection"), "{e}");
    write_st(&d.join("text_encoder_2.safetensors"), &clip_tensors(CLIP_B.0, CLIP_B.1, CLIP_B.2, CLIP_B.0, 200));
    let mut guided = req("a cat", 64, 64, 1, 1);
    guided.guidance = 7.0;
    assert!(pipeline::run(&d, &guided, &AtomicBool::new(false), &|_| {}, None).is_err(), "the distilled models are drawn without guidance");
    let e = pipeline::run(&d, &req("a cat", 64, 64, 1, 1), &AtomicBool::new(true), &|_| {}, None).err().unwrap();
    assert_eq!(e, "cancelled");
    let _ = std::fs::remove_dir_all(&d);
}

/// The folder of an SD model keeps its old path: the SD-Turbo UNet config has no added embedding, so the pipeline never enters `sdxl.rs`.
#[test]
fn the_older_models_do_not_take_the_sdxl_path() {
    assert!(UNetConfig::sd_turbo().add_embed.is_none());
    assert!(UNetConfig::sdxs_512().add_embed.is_none());
    assert!(UNetConfig::lcm_sd15().add_embed.is_none());
    assert!(UNetConfig::sdxl().add_embed.is_some());
}

// ---------------------------------------------------------------------------------------------------------------------
// SDXL-Turbo: the Euler ancestral sampler (planted defects BURITI_PLANT_A31_TURBO=1..6)

/// `EulerAncestralDiscreteScheduler.step` of diffusers 0.31 (epsilon), written out in f64.
fn ancestral_reference(x: &mut [f64], eps: &[f32], noise: Option<&[f32]>, from: f64, to: f64) {
    let up = (to.powi(2) * (from.powi(2) - to.powi(2)) / from.powi(2)).powf(0.5);
    let down = (to.powi(2) - up.powi(2)).max(0.0).powf(0.5);
    for i in 0..x.len() {
        let pred_original = x[i] - from * eps[i] as f64;
        let derivative = (x[i] - pred_original) / from;
        x[i] += derivative * (down - from);
        if let Some(z) = noise {
            x[i] += z[i] as f64 * up;
        }
    }
}

#[test]
fn the_ancestral_step_matches_the_diffusers_formulas_in_f64() {
    let base = SchedConfig::from_json(BASE_SCHED).unwrap();
    for n in [1usize, 2, 3, 4] {
        let s = Schedule::new(&distilled_sched(base.clone()), n).unwrap();
        assert_eq!(s.timesteps, trailing(n));
        let mut x = Tensor::new(vec![1, 4, 1, 1], vec![7.0, -14.0, 29.0, 3.5]).unwrap();
        let mut xr: Vec<f64> = x.data.iter().map(|v| *v as f64).collect();
        for k in 0..n {
            let (from, to) = (s.sigmas[k], s.sigmas[k + 1]);
            let (up, down) = s.ancestral_sigmas(k);
            assert!((up * up + down * down - to * to).abs() < 1e-9 * (1.0 + to * to), "n={n} k={k}: the variance adds up to sigma_to");
            assert_eq!(up > 0.0, k + 1 < n, "noise on every step but the last (n={n} k={k})");
            let eps: Vec<f32> = (0..4).map(|i| ((i + 1) as f32 * 0.7 + k as f32 * 0.31).sin()).collect();
            let z: Vec<f32> = (0..4).map(|i| ((i + 2) as f32 * 1.3 + k as f32 * 0.57).cos()).collect();
            let z = (k + 1 < n).then_some(z);
            ancestral_reference(&mut xr, &eps, z.as_deref(), from, to);
            s.step_ancestral(&mut x, &Tensor::new(vec![1, 4, 1, 1], eps).unwrap(), k, z.as_deref()).unwrap();
            for i in 0..4 {
                assert!((x.data[i] as f64 - xr[i]).abs() < 2e-4 * xr[i].abs().max(1.0), "n={n} k={k} value {i}: {} vs {}", x.data[i], xr[i]);
            }
        }
    }
    let s = Schedule::new(&distilled_sched(base.clone()), 2).unwrap();
    let mut x = Tensor::zeros(&[1, 4, 1, 1]);
    let eps = Tensor::zeros(&[1, 4, 1, 1]);
    assert!(s.step_ancestral(&mut x, &eps, 0, None).is_err(), "a middle step without noise is an error");
    assert!(s.step_ancestral(&mut x, &eps, 0, Some(&[0.0; 3])).is_err());
    assert!(s.step_ancestral(&mut x, &Tensor::zeros(&[1, 3, 1, 1]), 1, None).is_err());
    let x0 = Schedule { prediction: Prediction::Sample, ..s };
    assert!(x0.step_ancestral(&mut x, &eps, 1, None).is_err());
}

#[test]
fn a_turbo_folder_draws_with_fresh_noise_between_the_steps() {
    let d = folder("turbo", BASE_SCHED);
    let r = req("a cat", 64, 64, 4, 7);
    let (plain, plain_dump) = run_dump(&d, &r);
    let plain_latent = read_f32(&plain_dump, "latent_final");
    // the same folder as a Turbo folder: the scheduler file has the other name
    std::fs::rename(d.join("scheduler_config.json"), d.join(TURBO_SCHED)).unwrap();
    let (turbo, dump) = run_dump(&d, &r);
    let shapes: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dump.join("shapes.json")).unwrap()).unwrap();
    assert_eq!(shapes["timesteps"], serde_json::json!([999, 749, 499, 249]), "trailing, although the base file says leading");
    let got = read_f32(&dump, "latent_final");
    assert_ne!(got, plain_latent, "Turbo is not plain Euler");
    assert_eq!((turbo.width, turbo.height, turbo.rgb.len()), (plain.width, plain.height, plain.rgb.len()));
    // the whole run again in f64 from the dumped UNet outputs, with the Philox draws 1, 2, 3 of the seed
    let s = Schedule::new(&distilled_sched(SchedConfig::from_json(BASE_SCHED).unwrap()), 4).unwrap();
    let mut rng = Philox::new(7);
    let first = rng.randn(got.len());
    assert_eq!(read_f32(&dump, "noise"), first);
    let mut xr: Vec<f64> = read_f32(&dump, "latent_init").iter().map(|v| *v as f64).collect();
    for k in 0..4 {
        let z = (k < 3).then(|| rng.randn(got.len()));
        if let Some(z) = &z {
            assert_eq!(&read_f32(&dump, &format!("noise_step_{k}")), z, "step {k}: the next draw of the generator");
        }
        ancestral_reference(&mut xr, &read_f32(&dump, &format!("unet_out_{k}")), z.as_deref(), s.sigmas[k], s.sigmas[k + 1]);
    }
    for i in 0..got.len() {
        assert!((got[i] as f64 - xr[i]).abs() < 1e-3 * (1.0 + xr[i].abs()), "latent {i}: {} vs {}", got[i], xr[i]);
    }
    let (again, _) = run_dump(&d, &r);
    assert_eq!(turbo.rgb, again.rgb, "same request, same picture");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_sdxl_turbo_entry_matches_what_the_pipeline_reads() {
    let e = crate::imagegen::catalog::find("sdxl-turbo").expect("catalog entry");
    for need in ["unet.safetensors", "text_encoder.safetensors", "text_encoder_2.safetensors", "vae.safetensors", "vocab.json", "merges.txt", "unet_config.json", "vae_config.json", TURBO_SCHED, "LICENSE.md"] {
        assert!(e.files.iter().any(|f| f.name == need), "the pipeline reads {need}");
    }
    assert!(!e.files.iter().any(|f| f.name == "scheduler_config.json"), "one scheduler file only, the Turbo one");
    let sum: u64 = [5_135_149_760u64, 246_144_152, 1_389_382_176, 167_335_342, 1_059_962, 524_619, 565, 1680, 642, 479, 11_852].iter().sum();
    assert_eq!(e.total_size(), sum);
    assert_eq!((e.default_steps, e.max_steps, e.default_size, e.guidance, e.sizes), (1, 4, 512, 0.0, &[512u32][..]));
    // the licence with the revenue limit, exactly as web/licence.js classifies it
    assert_eq!(e.license, "Stability AI Community License");
    assert!(e.license_note.contains("USD 1 million") && e.license_note.contains("Powered by Stability AI"));
    for n in ["unet.safetensors", "vae.safetensors", "LICENSE.md"] {
        assert!(e.files.iter().find(|f| f.name == n).unwrap().url.contains("/stabilityai/sdxl-turbo/resolve/"), "{n}");
    }
    // said, not hidden: too big for an 8 GB computer and above the 5 GB limit of the development machine; never run on real weights
    assert!(e.min_ram_mb >= 8000 && e.files.iter().any(|f| f.size > 5_000_000_000) && e.experimental);
}

// ---------------------------------------------------------------------------------------------------------------------
// the catalog entry

#[test]
fn the_sdxl_lightning_entry_matches_what_the_pipeline_reads() {
    let e = crate::imagegen::catalog::find("sdxl-lightning-4step").expect("catalog entry");
    for need in ["unet.safetensors", "text_encoder.safetensors", "text_encoder_2.safetensors", "vae.safetensors", "vocab.json", "merges.txt", "unet_config.json", "vae_config.json", "scheduler_config.json", "LICENSE.md"] {
        assert!(e.files.iter().any(|f| f.name == need), "the pipeline reads {need}");
    }
    let sum: u64 = [5_135_149_736u64, 246_144_152, 1_389_382_176, 167_335_342, 1_059_962, 524_619, 565, 1680, 642, 479, 14_143, 14_109].iter().sum();
    assert_eq!(e.total_size(), sum);
    assert_eq!((e.default_steps, e.max_steps, e.default_size, e.guidance), (4, 4, 1024, 0.0));
    assert!(e.sizes.contains(&1024) && e.sizes.iter().all(|s| s % 64 == 0));
    assert!(e.license.contains("RAIL++"));
    // the UNet comes from the Lightning repository, everything else from the SDXL base repository
    assert!(e.files.iter().find(|f| f.name == "unet.safetensors").unwrap().url.contains("/ByteDance/SDXL-Lightning/resolve/"));
    assert!(e.files.iter().find(|f| f.name == "text_encoder_2.safetensors").unwrap().url.contains("/stabilityai/stable-diffusion-xl-base-1.0/resolve/"));
    // the 1 MiB-and-a-bit tokenizer files are the SD-Turbo ones (same git blob ids on the Hub): the same hashes
    let turbo = crate::imagegen::catalog::find("sd-turbo").unwrap();
    for n in ["vocab.json", "merges.txt"] {
        assert_eq!(e.files.iter().find(|f| f.name == n).unwrap().sha256, turbo.files.iter().find(|f| f.name == n).unwrap().sha256, "{n}");
    }
    // the largest file is above the 5 GB limit of the development machine: said, not hidden
    assert!(e.files.iter().any(|f| f.size > 5_000_000_000));
    assert!(e.min_ram_mb >= 8000);
}

// ---------------------------------------------------------------------------------------------------------------------
// the real files (a bigger machine; NOT run here: the UNet is 5.1 GB, over the 5 GB limit of the development machine)

/// A real SDXL-Lightning folder, laid out like the catalog does (`models/imagegen/sdxl-lightning-4step`).
///
/// ```text
/// $env:BURITI_SDXL_DIR = "<folder>"      # the downloaded catalog folder
/// $env:BURITI_IMG_PROMPT = "a red apple on a wooden table"; $env:BURITI_SDXL_OUT = "<png>"
/// <test exe> real_sdxl_lightning_folder --ignored --nocapture
/// ```
///
/// What it checks without a reference picture: the tensor names and shapes of the UNet file match the plan (`UNet::load` names the first bad
/// tensor), the penultimate states and the pooled embedding are finite with the expected shapes, 4 steps at 1024 x 1024 give a finite
/// latent and a PNG whose mean pixel is not flat. It does NOT prove the picture is right: for that compare with a reference run of the
/// same seed (diffusers `StableDiffusionXLPipeline` with the same UNet file, trailing Euler, guidance 0, or stable-diffusion.cpp with the
/// Philox sampler; the dump folder `BURITI_SDXL_DUMP` holds `noise`, `text_context`, `pooled`, `unet_out_k`, `latent_final` as raw f32).
#[test]
#[ignore]
fn real_sdxl_lightning_folder() {
    let dir = PathBuf::from(std::env::var("BURITI_SDXL_DIR").expect("BURITI_SDXL_DIR"));
    let prompt = std::env::var("BURITI_IMG_PROMPT").unwrap_or_else(|_| "a red apple on a wooden table".into());
    let size: u32 = std::env::var("BURITI_IMG_SIZE").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    let steps: u32 = std::env::var("BURITI_IMG_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let dump = std::env::var("BURITI_SDXL_DUMP").ok().map(PathBuf::from);
    // 1. the header check of the UNet against the plan (reads a few hundred KB of the 5 GB file)
    let ucfg = UNetConfig::from_json(&std::fs::read_to_string(dir.join("unet_config.json")).unwrap()).unwrap();
    assert_eq!(ucfg, UNetConfig::sdxl());
    {
        let w = Weights::open(&dir.join("unet.safetensors")).unwrap();
        UNet::load(&w, ucfg).expect("the plan and the real UNet file disagree");
    }
    // 2. the encoders: shapes and finiteness
    let (vocab, merges, te, te2) = (dir.join("vocab.json"), dir.join("merges.txt"), dir.join("text_encoder.safetensors"), dir.join("text_encoder_2.safetensors"));
    let (unet_f, vae_f) = (dir.join("unet.safetensors"), dir.join("vae.safetensors"));
    let f = Files { dir: &dir, vocab: &vocab, merges: &merges, te: &te, unet: &unet_f, vae: &vae_f };
    let (ctx, pooled) = encode_prompt(&f, &te2, &prompt, &AtomicBool::new(false)).unwrap();
    assert_eq!(ctx.shape, vec![1, 77, 2048]);
    assert_eq!(pooled.shape, vec![1, 1, 1280]);
    assert!(ctx.data.iter().chain(&pooled.data).all(|v| v.is_finite()));
    // 3. a picture
    let r = req(&prompt, size, size, steps, 42);
    let (res, rep) = pipeline::run(&dir, &r, &AtomicBool::new(false), &|p| eprintln!("progress {} {}/{}", p.stage, p.step, p.steps), dump.as_deref()).expect("generation failed");
    let img = crate::imagegen::vae::RgbImage { width: res.width as usize, height: res.height as usize, rgb: res.rgb };
    let mean = img.rgb.iter().map(|&v| v as f64).sum::<f64>() / img.rgb.len() as f64;
    let var = img.rgb.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / img.rgb.len() as f64;
    if let Ok(out) = std::env::var("BURITI_SDXL_OUT") {
        img.write_png(Path::new(&out)).unwrap();
    }
    println!("SDXL {size}x{size} steps={steps} text={:.1}s unet={:.1}s (per step {:?}) vae={:.1}s total={:.1}s peak={:.0}MiB mean={mean:.1} std={:.1}", rep.text_s, rep.unet_s, rep.unet_step_s, rep.vae_s, rep.total_s, rep.peak_mb, var.sqrt());
    assert!(var.sqrt() > 5.0, "the picture is flat");
}
