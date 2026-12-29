//! The network against a plain f64 reference on a small made-up model. The reference below was written from the source of the makers (`layers.py`, `model.py`,
//! `text_layers.py` of `amazon-science/chronos-forecasting`, commit 4d9f563ed54305dd3e9398bfbe543be57f05f5ca), line by line, not from `chronos3.rs`: every
//! function names what it copies. It keeps the shapes of the original (all rows through every layer, a mask of -inf, both halves of the angles), which the
//! engine does not. It proves the arithmetic as WE read the source; it is not a comparison with the program of the makers.

use std::{collections::HashMap, path::PathBuf, sync::atomic::AtomicBool};

use super::chronos3::{levels, normal_quantile, Chronos3, HIGH, LEVELS, LOW, MEDIAN};
use crate::{
    hfmodel::safetensors::{write_safetensors, StDtype},
    native::f16::f32_to_f16,
};

const D: usize = 12;
const FF: usize = 20;
const HEADS: usize = 2;
const DK: usize = 8;
const LAYERS: usize = 2;
const P: usize = 16;

type M = Vec<Vec<f64>>;
type Weights = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn made_up() -> Weights {
    let mut w = Weights::new();
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut put = |name: String, shape: &[usize], size: f32, middle: f32| {
        let v = (0..shape.iter().product::<usize>())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // multiples of 1/256: exact in 16 bits too
                (((state >> 40) % 257) as f32 - 128.0) / 256.0 * size + middle
            })
            .collect();
        w.insert(name, (shape.to_vec(), v));
    };
    put("shared.weight".into(), &[2, D], 1.0, 0.0);
    put("text.sentinel.weight".into(), &[1, D], 1.0, 0.0);
    put("encoder.final_layer_norm.weight".into(), &[D], 0.5, 1.0);
    for (name, inp, out, size) in [("input_patch_embedding", 3 * P, D, 1.0), ("frame.mlp", 11, D, 1.0), ("output_patch_embedding", D, LEVELS * P, 0.25)] {
        for (part, i, o) in [("hidden_layer", inp, FF), ("output_layer", FF, out), ("residual_layer", inp, out)] {
            put(format!("{name}.{part}.weight"), &[o, i], size, 0.0);
            put(format!("{name}.{part}.bias"), &[o], size, 0.0);
        }
    }
    for b in 0..LAYERS {
        let b = format!("encoder.block.{b}.layer");
        for n in 0..3 {
            put(format!("{b}.{n}.layer_norm.weight"), &[D], 0.5, 1.0);
        }
        for (n, part) in [(0, "q"), (0, "k"), (0, "v"), (1, "v")] {
            put(format!("{b}.{n}.self_attention.{part}.weight"), &[HEADS * DK, D], 1.0, 0.0);
        }
        for n in 0..2 {
            put(format!("{b}.{n}.self_attention.o.weight"), &[D, HEADS * DK], 1.0, 0.0);
        }
        put(format!("{b}.0.self_attention.q_norm.weight"), &[DK], 0.5, 1.0);
        put(format!("{b}.0.self_attention.k_norm.weight"), &[DK], 0.5, 1.0);
        put(format!("{b}.0.self_attention.logn_gain"), &[HEADS], 0.5, 1.5);
        put(format!("{b}.2.mlp.wi.weight"), &[FF, D], 1.0, 0.0);
        put(format!("{b}.2.mlp.wo.weight"), &[D, FF], 1.0, 0.0);
    }
    w
}

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn written(w: &Weights, half: bool) -> Folder {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-forecast-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    let bytes: Vec<Vec<u8>> = names
        .iter()
        .map(|n| w[*n].1.iter().flat_map(|v| if half { f32_to_f16(*v).to_le_bytes().to_vec() } else { v.to_le_bytes().to_vec() }).collect())
        .collect();
    let kind = || if half { StDtype::F16 } else { StDtype::F32 };
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = names.iter().zip(&bytes).map(|(n, b)| (n.as_str(), kind(), w[*n].0.as_slice(), b.as_slice())).collect();
    write_safetensors(&dir.join("model.safetensors"), &list, Some("pt"));
    Folder(dir)
}

// ------------------------------------------------------------------------------------------------ the reference

struct Reference(Weights);

fn silu(m: M) -> M {
    m.into_iter().map(|r| r.into_iter().map(|x| x / (1.0 + (-x).exp())).collect()).collect()
}

fn plus(a: &M, b: &M) -> M {
    a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect()).collect()
}

/// `torch.special.ndtri` by bisection on Simpson's integral of the density.
fn ndtri(p: f64) -> f64 {
    let area = |z: f64| {
        let (n, h) = (400, z / 400.0);
        let f = |x: f64| (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
        0.5 + h / 3.0 * (0..=n).map(|i| f(i as f64 * h) * if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum::<f64>()
    };
    let (mut lo, mut hi) = (-6.0, 6.0);
    for _ in 0..70 {
        let mid = (lo + hi) / 2.0;
        if area(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

impl Reference {
    fn vec(&self, name: &str) -> Vec<f64> {
        self.0[name].1.iter().map(|v| f64::from(*v)).collect()
    }

    /// `nn.Linear`
    fn linear(&self, name: &str, x: &M) -> M {
        let (shape, w) = &self.0[&format!("{name}.weight")];
        let bias = self.0.get(&format!("{name}.bias")).map(|b| &b.1);
        x.iter()
            .map(|r| {
                assert_eq!(r.len(), shape[1]);
                (0..shape[0]).map(|o| r.iter().enumerate().map(|(i, v)| v * f64::from(w[o * shape[1] + i])).sum::<f64>() + bias.map_or(0.0, |b| f64::from(b[o]))).collect()
            })
            .collect()
    }

    /// `ResidualBlock.forward`
    fn residual_block(&self, name: &str, x: &M) -> M {
        let hidden = silu(self.linear(&format!("{name}.hidden_layer"), x));
        plus(&self.linear(&format!("{name}.output_layer"), &hidden), &self.linear(&format!("{name}.residual_layer"), x))
    }

    /// `RMSNorm.forward`
    fn rms_norm(&self, name: &str, x: &M) -> M {
        let w = self.vec(&format!("{name}.weight"));
        x.iter()
            .map(|r| {
                let variance = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                r.iter().zip(&w).map(|(v, g)| g * (v * (variance + 1e-6).powf(-0.5))).collect()
            })
            .collect()
    }

    /// `MHA.forward` with `TimeRoPE`, a mask and `query_logn`
    fn time_attention(&self, name: &str, x: &M, mask: &[bool], position_ids: &[f64], logn: f64) -> M {
        let gain = self.vec(&format!("{name}.logn_gain"));
        let heads = |m: M| -> Vec<M> { (0..HEADS).map(|h| m.iter().map(|r| r[h * DK..(h + 1) * DK].to_vec()).collect()).collect() };
        let (q, k, v) = (heads(self.linear(&format!("{name}.q"), x)), heads(self.linear(&format!("{name}.k"), x)), heads(self.linear(&format!("{name}.v"), x)));
        // pair_speeds; inv_freq[1::2] = 0; emb = cat(freqs, freqs)
        let mut inv_freq: Vec<f64> = (0..DK).step_by(2).map(|i| 1.0 / 10000f64.powf(i as f64 / DK as f64)).collect();
        inv_freq.iter_mut().skip(1).step_by(2).for_each(|f| *f = 0.0);
        let turned = |m: &M| -> M {
            m.iter()
                .zip(position_ids)
                .map(|(r, pos)| {
                    let emb: Vec<f64> = inv_freq.iter().chain(&inv_freq).map(|f| f * pos).collect();
                    // rotate_half: (-x2, x1)
                    let swapped: Vec<f64> = r[DK / 2..].iter().map(|v| -v).chain(r[..DK / 2].iter().copied()).collect();
                    (0..DK).map(|i| r[i] * emb[i].cos() + swapped[i] * emb[i].sin()).collect()
                })
                .collect()
        };
        let mut out: M = vec![Vec::new(); x.len()];
        for h in 0..HEADS {
            let query: M = self.rms_norm(&format!("{name}.q_norm"), &q[h]).into_iter().map(|r| r.into_iter().map(|v| v * (logn * gain[h])).collect()).collect();
            let (query, key) = (turned(&query), turned(&self.rms_norm(&format!("{name}.k_norm"), &k[h])));
            for (row, a) in out.iter_mut().zip(&query) {
                let score: Vec<f64> = key.iter().zip(mask).map(|(b, m)| if *m { a.iter().zip(b).map(|(p, q)| p * q).sum() } else { f64::NEG_INFINITY }).collect();
                let top = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = score.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = e.iter().sum();
                row.extend((0..DK).map(|i| e.iter().zip(&v[h]).map(|(p, r)| p / total * r[i]).sum::<f64>()));
            }
        }
        self.linear(&format!("{name}.o"), &out)
    }

    /// `context_scale_features`: SCALE_FRACTIONS = (1, 0.5, 0.25, 0.125)
    fn scale_features(context: &[f64], scale: f64) -> Vec<f64> {
        let l = context.len();
        let first = context.iter().position(|v| v.is_finite()).unwrap_or(l);
        let n = (l - first) as f64;
        let mut features = Vec::new();
        for f in [1.0, 0.5, 0.25, 0.125] {
            let k = (n * f).floor() as usize;
            let xs: Vec<f64> = context.iter().enumerate().filter(|(i, v)| l - 1 - i < k && v.is_finite()).map(|(_, v)| *v).collect();
            let count = xs.len();
            let c = count.max(1) as f64;
            let mean = xs.iter().sum::<f64>() / c;
            let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / c;
            let std = if count >= 2 { var.sqrt() } else { 0.0 };
            let mut ordered = xs.clone();
            ordered.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let last = count.saturating_sub(1);
            let quantile = |p: f64| {
                let pos = p * last as f64;
                let lo = pos.floor() as usize;
                let hi = (lo + 1).min(last);
                ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo as f64)
            };
            let iqr = if count >= 2 { quantile(0.75) - quantile(0.25) } else { 0.0 };
            if f < 1.0 {
                features.push(std);
            }
            features.push(iqr);
        }
        features.into_iter().map(|v| (v / scale.max(1e-12)).max(1e-3).ln()).collect()
    }

    /// The normalized quantiles (`Q x steps`), before `InstanceNorm.inverse`, with the loc and the scale.
    fn forward(&self, context: &[f64], num_output_patches: usize) -> (M, f64, f64) {
        // InstanceNorm.forward
        let seen: Vec<f64> = context.iter().copied().filter(|v| !v.is_nan()).collect();
        let mut loc = seen.iter().sum::<f64>() / seen.len() as f64;
        let mut scale = (seen.iter().map(|v| (v - loc) * (v - loc)).sum::<f64>() / seen.len() as f64).sqrt();
        let (hi, lo) = (seen.iter().copied().fold(f64::NEG_INFINITY, f64::max), seen.iter().copied().fold(f64::INFINITY, f64::min));
        if hi == lo {
            loc = hi;
        }
        if hi == lo || scale == 0.0 {
            scale = 1e-5;
        }
        // Patch (NaN on the left), _prepare_patched_context, _time_encoding
        let mut padded = vec![f64::NAN; (P - context.len() % P) % P];
        padded.extend_from_slice(context);
        let num_patches = padded.len() / P;
        let mut patched: M = Vec::new();
        let mut attention_mask = Vec::new();
        for (n, patch) in padded.chunks(P).enumerate() {
            let mut row: Vec<f64> = (0..P).map(|i| ((n * P + i) as f64 - (num_patches * P) as f64) / 8192.0).collect();
            row.extend(patch.iter().map(|v| if v.is_nan() { 0.0 } else { ((v - loc) / scale).asinh() }));
            row.extend(patch.iter().map(|v| if v.is_nan() { 0.0 } else { 1.0 }));
            attention_mask.push(patch.iter().any(|v| !v.is_nan()));
            patched.push(row);
        }
        // _embed: [context patches, [REG], future patches]
        let first = attention_mask.iter().position(|m| *m).unwrap();
        let mut embeds = self.residual_block("input_patch_embedding", &patched);
        embeds.push(self.vec("shared.weight")[D..].to_vec());
        attention_mask.push(true);
        let future: M = (0..num_output_patches).map(|n| (0..P).map(|i| (n * P + i) as f64 / 8192.0).chain(vec![0.0; 2 * P]).collect()).collect();
        embeds.extend(self.residual_block("input_patch_embedding", &future));
        attention_mask.extend(vec![true; num_output_patches]);
        let mut position_ids: Vec<f64> = (0..embeds.len()).map(|i| i as f64).collect();
        // FrameToken.forward and _prepend_text_tokens
        let safe = scale.max(1e-3);
        let sign = if loc > 0.0 { 1.0 } else if loc < 0.0 { -1.0 } else { 0.0 };
        let mut features = vec![(loc / safe).asinh(), sign * (1.0 + loc.abs()).ln(), safe.ln(), f64::from(u8::from(scale < 1e-3))];
        features.extend(Self::scale_features(context, safe));
        let frame = self.residual_block("frame.mlp", &vec![features]);
        let sentinel = self.vec("text.sentinel.weight");
        let mut x: M = vec![sentinel.clone(), sentinel, frame[0].clone()];
        x.extend(embeds);
        drop(attention_mask.splice(0..0, [true; 3]));
        drop(position_ids.splice(0..0, [first as f64 - 1.0; 3]));
        // query_logn
        let n = attention_mask[..attention_mask.len() - num_output_patches].iter().filter(|m| **m).count().max(1) as f64;
        let logn = 1.0 + (n / 129.0).ln() / 129f64.ln();
        // Chronos3EncoderBlock.forward, every row its own group
        for i in 0..LAYERS {
            let b = format!("encoder.block.{i}.layer");
            let a = self.time_attention(&format!("{b}.0.self_attention"), &self.rms_norm(&format!("{b}.0.layer_norm"), &x), &attention_mask, &position_ids, logn);
            x = plus(&x, &a);
            let v = self.linear(&format!("{b}.1.self_attention.v"), &self.rms_norm(&format!("{b}.1.layer_norm"), &x));
            x = plus(&x, &self.linear(&format!("{b}.1.self_attention.o"), &v));
            let wi = silu(self.linear(&format!("{b}.2.mlp.wi"), &self.rms_norm(&format!("{b}.2.layer_norm"), &x)));
            x = plus(&x, &self.linear(&format!("{b}.2.mlp.wo"), &wi));
        }
        let x = self.rms_norm("encoder.final_layer_norm", &x);
        // _normalized_quantiles: "b n (q p) -> b q (n p)"
        let out = self.residual_block("output_patch_embedding", &x[x.len() - num_output_patches..].to_vec());
        let head: M = (0..LEVELS).map(|q| out.iter().flat_map(|r| r[q * P..(q + 1) * P].to_vec()).collect()).collect();
        // initial_buffers and _monotone_quantiles
        let z: Vec<f64> = levels().into_iter().map(ndtri).collect();
        let diff: Vec<f64> = z.windows(2).map(|w| (w[1] - w[0]) / 2f64.ln()).collect();
        let m = MEDIAN;
        let mut gaps = diff[..m].to_vec();
        gaps.push(0.0);
        gaps.extend_from_slice(&diff[m..]);
        let inc = |q: usize, s: usize| (1.0 + head[q][s].exp()).ln() * gaps[q];
        let result = (0..LEVELS)
            .map(|q| {
                (0..num_output_patches * P)
                    .map(|s| {
                        if q >= m {
                            head[m][s] + (m + 1..=q).map(|j| inc(j, s)).sum::<f64>()
                        } else {
                            head[m][s] - (q..m).map(|j| inc(j, s)).sum::<f64>()
                        }
                    })
                    .collect()
            })
            .collect();
        (result, loc, scale)
    }
}

fn wave(n: usize) -> Vec<f64> {
    (0..n).map(|i| 40.0 + 9.0 * (i as f64 * 0.7).sin() + 0.2 * i as f64 + ((i * 37) % 11) as f64).collect()
}

fn with_gaps(n: usize, gaps: &[std::ops::Range<usize>]) -> Vec<f64> {
    let mut v = wave(n);
    for g in gaps {
        v[g.clone()].fill(f64::NAN);
    }
    v
}

#[test]
fn a71_fore_the_network_equals_the_reference() {
    let w = made_up();
    let cancel = AtomicBool::new(false);
    for half in [false, true] {
        let dir = written(&w, half);
        let net = Chronos3::load(&dir.0).expect("the made-up model loads");
        let reference = Reference(w.clone());
        let cases: Vec<(&str, Vec<f64>, usize)> = vec![
            ("shorter than a patch", wave(5), 1),
            ("one patch", wave(16), 1),
            ("three patches ahead", wave(37), 3),
            ("a late start and gaps", with_gaps(100, &[0..40, 57..59, 68..84]), 2),
            ("below zero", wave(50).iter().map(|v| v - 60.0).collect(), 2),
            ("one value again and again", vec![7.0; 40], 1),
        ];
        for (name, ctx, patches) in cases {
            let got = net.forward(&ctx, patches, &cancel).expect(name);
            let (want, loc, scale) = reference.forward(&ctx, patches);
            assert_eq!(got.len(), LEVELS * patches * P, "{name}");
            let mut worst = 0f64;
            for (q, row) in want.iter().enumerate() {
                for (s, v) in row.iter().enumerate() {
                    // back in the units of the network, where the size of the series plays no part
                    worst = worst.max((((got[q * patches * P + s] - loc) / scale).asinh() - v).abs());
                }
            }
            assert!(worst < 5e-4, "{name} (16-bit file: {half}): the largest difference is {worst}");
        }
    }
}

#[test]
fn a71_fore_the_levels_never_cross() {
    let dir = written(&made_up(), true);
    let net = Chronos3::load(&dir.0).unwrap();
    let v = net.forward(&wave(200), 4, &AtomicBool::new(false)).unwrap();
    let steps = 4 * P;
    for q in 1..LEVELS {
        for s in 0..steps {
            assert!(v[q * steps + s] >= v[(q - 1) * steps + s], "level {q}, step {s}");
        }
    }
    // Stop is seen between two layers
    let e = net.forward(&wave(20), 1, &AtomicBool::new(true)).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_cancelled"));
}

#[test]
fn a71_fore_the_levels_are_the_ones_of_the_config() {
    let l = levels();
    assert_eq!(l.len(), LEVELS);
    assert_eq!((l[LOW], l[MEDIAN], l[HIGH]), (0.1, 0.5, 0.9));
    for (p, z) in [(0.5, 0.0), (0.975, 1.959963984540054), (0.999, 3.090232306167813), (0.001, -3.090232306167813)] {
        assert!((normal_quantile(p) - z).abs() < 1e-9 && (ndtri(p) - z).abs() < 1e-7, "{p}: {} and {}", normal_quantile(p), ndtri(p));
    }
}

#[test]
fn a71_fore_a_wrong_file_is_an_error_and_never_a_crash() {
    for (name, change) in [("frame.mlp.output_layer.bias", 0), ("encoder.block.1.layer.2.mlp.wo.weight", 0), ("shared.weight", 1), ("output_patch_embedding.output_layer.weight", 1)] {
        let mut w = made_up();
        if change == 0 {
            w.remove(name);
        } else {
            let t = w.get_mut(name).unwrap();
            t.0 = vec![t.1.len()];
        }
        let dir = written(&w, false);
        let e = Chronos3::load(&dir.0).err().expect("refused");
        assert!(e.contains(name), "{name}: {e}");
    }
    let empty = written(&Weights::new(), false);
    assert!(Chronos3::load(&empty.0).is_err());
}
