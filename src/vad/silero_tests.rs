//! The Silero network against an independent reference in f64, on synthetic weights. The reference is written from the published
//! architecture (`tinygrad_model.py` of snakers4/silero-vad) as plain channel-first tensors, without looking at the f32 code's layout. It was
//! written by the same author from the same reading, and nothing here was compared with the output of Silero or of whisper.cpp.

use std::collections::HashMap;

use super::{silero::*, FRAME};
use crate::native::{f16::f32_to_f16, quant::f16_to_f32};

pub(super) struct Rng(pub u64);
impl Rng {
    /// uniform in -1..1
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Random weights of the right shapes, sized so that the probabilities stay in the middle of the sigmoid. Those the file keeps as f16
/// are f16 values already.
fn synthetic() -> Tensors {
    let mut rng = Rng(7);
    let mut out = HashMap::new();
    for (name, shape) in expected() {
        let scale = if name.contains("stft") { 0.05 } else if name.contains("decoder.2") { 0.5 } else { 0.2 };
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| rng.next() * scale).map(|v| if is_f16(&name) { f16_to_f32(f32_to_f16(v)) } else { v }).collect();
        out.insert(name, (shape, data));
    }
    out
}

fn is_f16(name: &str) -> bool {
    name.contains("stft") || (name.ends_with("weight") && !name.contains("rnn"))
}

/// The file as the published converter writes it.
fn file_of(t: &Tensors, major: i32) -> Vec<u8> {
    let mut b = Vec::new();
    let int = |b: &mut Vec<u8>, v: i32| b.extend(v.to_le_bytes());
    int(&mut b, 0x6767_6d6c);
    int(&mut b, 10);
    b.extend(b"silero-16k");
    for v in [major, 2, 0] {
        int(&mut b, v);
    }
    for v in header_sizes() {
        int(&mut b, v as i32);
    }
    for (name, _) in expected() {
        let (shape, data) = &t[&name];
        int(&mut b, shape.len() as i32);
        int(&mut b, name.len() as i32);
        int(&mut b, i32::from(is_f16(&name)));
        for d in shape.iter().rev() {
            int(&mut b, *d as i32);
        }
        b.extend(name.bytes());
        for v in data {
            if is_f16(&name) {
                b.extend(f32_to_f16(*v).to_le_bytes());
            } else {
                b.extend(v.to_le_bytes());
            }
        }
    }
    b
}

/// 1-D convolution, channel first, as PyTorch defines it. `w`: out x in x width.
fn conv1d(x: &[Vec<f64>], w: &[f32], b: Option<&[f32]>, outs: usize, width: usize, stride: usize, pad: usize) -> Vec<Vec<f64>> {
    let ins = x.len();
    let padded: Vec<Vec<f64>> = x.iter().map(|c| [vec![0.0; pad], c.clone(), vec![0.0; pad]].concat()).collect();
    let steps = (padded[0].len() - width) / stride + 1;
    (0..outs)
        .map(|o| {
            (0..steps)
                .map(|t| {
                    let mut sum = b.map_or(0.0, |b| f64::from(b[o]));
                    for (i, c) in padded.iter().enumerate() {
                        for k in 0..width {
                            sum += f64::from(w[(o * ins + i) * width + k]) * c[t * stride + k];
                        }
                    }
                    sum
                })
                .collect()
        })
        .collect()
}

fn reference(t: &Tensors, samples: &[f32]) -> Vec<f64> {
    let get = |n: &str| &t[&format!("_model.{n}")].1[..];
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    // the whole clip: 64 zeros in front, zeros up to a whole number of windows after
    let mut wav = vec![0f64; 64];
    wav.extend(samples.iter().map(|&v| f64::from(v)));
    while (wav.len() - 64) % 512 != 0 {
        wav.push(0.0);
    }
    let (mut h, mut c) = (vec![0f64; 128], vec![0f64; 128]);
    let mut out = Vec::new();
    let mut at = 64;
    while at < wav.len() {
        let mut x = wav[at - 64..at + 512].to_vec();
        let mirror: Vec<f64> = x[x.len() - 65..x.len() - 1].iter().rev().copied().collect();
        x.extend(mirror);
        let spec = conv1d(&[x], get("stft.forward_basis_buffer"), None, 258, 256, 128, 0);
        let mut y: Vec<Vec<f64>> = (0..129).map(|k| spec[k].iter().zip(&spec[k + 129]).map(|(r, i)| (r * r + i * i).sqrt()).collect()).collect();
        for (n, (outs, stride)) in [(128, 1), (64, 2), (64, 2), (128, 1)].into_iter().enumerate() {
            let (w, b) = (get(&format!("encoder.{n}.reparam_conv.weight")), get(&format!("encoder.{n}.reparam_conv.bias")));
            y = conv1d(&y, w, Some(b), outs, 3, stride, 1);
            y.iter_mut().flatten().for_each(|v| *v = v.max(0.0));
        }
        assert!(y.iter().all(|c| c.len() == 1), "one frame is left");
        // PyTorch's LSTMCell: rows of the weights in the order input, forget, cell, output
        let (ih, hh, bi, bh) = (get("decoder.rnn.weight_ih"), get("decoder.rnn.weight_hh"), get("decoder.rnn.bias_ih"), get("decoder.rnn.bias_hh"));
        let g: Vec<f64> = (0..512)
            .map(|r| {
                let a: f64 = (0..128).map(|j| f64::from(ih[r * 128 + j]) * y[j][0]).sum();
                let b: f64 = (0..128).map(|j| f64::from(hh[r * 128 + j]) * h[j]).sum();
                a + b + f64::from(bi[r]) + f64::from(bh[r])
            })
            .collect();
        c = (0..128).map(|j| sig(g[128 + j]) * c[j] + sig(g[j]) * g[256 + j].tanh()).collect();
        h = (0..128).map(|j| sig(g[384 + j]) * c[j].tanh()).collect();
        let (w, b) = (get("decoder.decoder.2.weight"), get("decoder.decoder.2.bias"));
        out.push(sig(h.iter().zip(w).map(|(v, w)| v.max(0.0) * f64::from(*w)).sum::<f64>() + f64::from(b[0])));
        at += 512;
    }
    out
}

fn worst(ours: &[f32], want: &[f64]) -> f64 {
    assert_eq!(ours.len(), want.len());
    ours.iter().zip(want).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max)
}

#[test]
fn a63_vad_network_matches_the_f64_reference_on_synthetic_weights() {
    let t = synthetic();
    let v = Vad::parse(&file_of(&t, 6)).expect("the synthetic file is read");
    let mut rng = Rng(99);
    // 10 windows and a part of one
    let x: Vec<f32> = (0..10 * FRAME + 100).map(|i| 0.4 * rng.next() * (0.2 + ((i / 700) % 3) as f32 * 0.4)).collect();
    let ours = v.scores(&x, &|| false).unwrap();
    let want = reference(&t, &x);
    assert_eq!(ours.len(), 11);
    assert!(want.iter().all(|p| (0.02..0.98).contains(p)), "the weights must not saturate the output: {want:?}");
    let d = worst(&ours, &want);
    assert!(d < 2e-5, "largest difference {d:.2e}\n ours {ours:?}\n f64 {want:?}");
}

#[test]
fn a63_vad_network_file_is_checked() {
    let t = synthetic();
    let good = file_of(&t, 5);
    // every value arrives as written, for both storage types
    let read = read_tensors(&good).unwrap();
    assert_eq!(read, t);
    let err = |b: &[u8]| Vad::parse(b).err().unwrap_or_else(|| panic!("a bad file of {} bytes was accepted", b.len()));
    for cut in [0, 3, 4, 17, 60, 100, 5000, good.len() / 2, good.len() - 1] {
        err(&good[..cut]);
    }
    let mut more = good.clone();
    more.extend([0u8; 12]);
    err(&more);
    assert!(err(&file_of(&t, 4)).contains("version"));
    let mut b = good.clone();
    b[0] ^= 1;
    err(&b);
    // the window size of the header (after the magic, the type and the version)
    let mut b = good.clone();
    b[4 + 4 + 10 + 12] ^= 1;
    err(&b);
    // a name that is not one of the network's
    let at = good.windows(9).position(|w| w == b"encoder.0").unwrap();
    let mut b = good.clone();
    b[at + 8] = b'9';
    err(&b);
    // a value that is not a number
    let mut nan = t.clone();
    nan.get_mut("_model.decoder.rnn.bias_ih").unwrap().1[3] = f32::NAN;
    assert!(err(&file_of(&nan, 6)).contains("not a number"));
}

#[test]
fn a63_vad_network_stops_when_cancelled() {
    let v = Vad::parse(&file_of(&synthetic(), 6)).unwrap();
    assert!(v.scores(&[0.0; FRAME * 2], &|| true).is_none());
    assert_eq!(v.scores(&[], &|| false).unwrap().len(), 0);
}

/// The REAL file (`ggml-silero-v6.2.0.bin`) against the f64 reference, on noise and on a WAV when one is given; also its SHA-256.
/// `BURITI_TEST_VAD=<ggml-silero-v6.2.0.bin> [BURITI_TEST_WAV=<wav>] cargo test a63_vad_real_weights -- --ignored --nocapture`
#[test]
#[ignore]
fn a63_vad_real_weights_match_the_f64_reference() {
    use sha2::Digest;
    let Ok(path) = std::env::var("BURITI_TEST_VAD") else {
        println!("BURITI_TEST_VAD is not set: nothing to compare");
        return;
    };
    let bytes = std::fs::read(&path).expect("read the file");
    let sha: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!((sha.as_str(), bytes.len() as u64), (super::MODEL.sha256, super::MODEL.size));
    let (t, v) = (read_tensors(&bytes).unwrap(), Vad::parse(&bytes).unwrap());
    let mut rng = Rng(3);
    let mut clips = vec![("noise", (0..20 * FRAME).map(|_| rng.next() * 0.1).collect::<Vec<f32>>())];
    if let Ok(w) = std::env::var("BURITI_TEST_WAV") {
        let s = crate::wavconv::to_16k_mono(&std::fs::read(w).expect("read the WAV")).expect("decode the WAV");
        // 6 s are enough: the reference is slow
        clips.push(("wav", s.iter().take(6 * 16_000).map(|&v| f32::from(v) / 32768.0).collect()));
    }
    for (name, x) in clips {
        let started = std::time::Instant::now();
        let ours = v.scores(&x, &|| false).unwrap();
        let took = started.elapsed();
        let want = reference(&t, &x);
        let d = worst(&ours, &want);
        println!("{name}: {} windows in {took:?}, largest difference {d:.2e}; scores {:?}", ours.len(), ours.iter().map(|p| (p * 100.0).round() / 100.0).collect::<Vec<f32>>());
        assert!(d < 1e-3, "{name}: {d}");
    }
}
