//! A second, naive implementation in f64 for the tests, written from the reference's modules line by line (one loop per tensor
//! operation, no cache, no folding of the batch norm), and a tiny synthetic model folder.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};

use crate::hfmodel::safetensors::{write_safetensors, StDtype};

pub type M = Vec<Vec<f64>>;

/// The tensors of a synthetic model.
pub struct Kit {
    pub t: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    pub cfg: Value,
}

pub const N_MEL: usize = 16;
pub const D: usize = 32;
pub const HEADS: usize = 2;
pub const DEC: usize = 32;
pub const DEC_HEADS: usize = 4;
pub const KV: usize = 2;
pub const HD: usize = 8;
pub const VOCAB: usize = 52;
pub const LABELS: usize = 33;
pub const ALIGN: usize = 8;
const FF: usize = 64;
const CH: usize = 4;
const LAYERS: usize = 2;
const KERNEL: usize = 5;
const EPS: f64 = 1e-6;
const DILATIONS: [usize; 2] = [1, 2];

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

impl Kit {
    pub fn new(seed: u64) -> Kit {
        let mut k = Kit { t: BTreeMap::new(), cfg: config() };
        let mut r = Rng(seed);
        let mut put = |name: String, shape: &[usize], scale: f32, base: f32| {
            let n: usize = shape.iter().product();
            let v = r.vec(n, scale).into_iter().map(|v| v + base).collect();
            k.t.insert(name, (shape.to_vec(), v));
        };
        let lin = |put: &mut dyn FnMut(String, &[usize], f32, f32), base: &str, shape: &[usize], bias: bool| {
            let fan: usize = shape[1..].iter().product();
            put(format!("{base}.weight"), shape, 3.0 / (fan as f32).sqrt(), 0.0);
            if bias {
                put(format!("{base}.bias"), &shape[..1], 0.6, 0.1);
            }
        };
        let pre = "encoder.pre_encode";
        lin(&mut put, &format!("{pre}.conv.0"), &[CH, 1, 3, 3], true);
        for (dw, pw) in [(2, 3), (5, 6)] {
            lin(&mut put, &format!("{pre}.conv.{dw}"), &[CH, 1, 3, 3], true);
            lin(&mut put, &format!("{pre}.conv.{pw}"), &[CH, CH, 1, 1], true);
        }
        lin(&mut put, &format!("{pre}.out"), &[D, CH * N_MEL / 8], true);
        for l in 0..LAYERS {
            let b = format!("encoder.layers.{l}");
            for n in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"] {
                put(format!("{b}.{n}.weight"), &[D], 0.8, 1.0);
            }
            for f in ["feed_forward1", "feed_forward2"] {
                lin(&mut put, &format!("{b}.{f}.gate_proj"), &[FF, D], true);
                lin(&mut put, &format!("{b}.{f}.up_proj"), &[FF, D], true);
                lin(&mut put, &format!("{b}.{f}.down_proj"), &[D, FF], true);
            }
            for q in ["linear_q", "linear_k", "linear_v"] {
                lin(&mut put, &format!("{b}.self_attn.{q}"), &[D, D], false);
            }
            lin(&mut put, &format!("{b}.self_attn.linear_out"), &[D, D], true);
            put(format!("{b}.self_attn.q_norm.weight"), &[D / HEADS], 0.8, 1.0);
            put(format!("{b}.self_attn.k_norm.weight"), &[D / HEADS], 0.8, 1.0);
            lin(&mut put, &format!("{b}.conv.pointwise_conv1"), &[2 * D, D, 1], true);
            lin(&mut put, &format!("{b}.conv.depthwise_conv"), &[D, 1, KERNEL], true);
            lin(&mut put, &format!("{b}.conv.pointwise_conv2"), &[D, D, 1], true);
            put(format!("{b}.conv.batch_norm.weight"), &[D], 0.8, 1.0);
            put(format!("{b}.conv.batch_norm.bias"), &[D], 0.6, 0.0);
            put(format!("{b}.conv.batch_norm.running_mean"), &[D], 0.8, 0.3);
            put(format!("{b}.conv.batch_norm.running_var"), &[D], 0.8, 0.9);
        }
        put("encoder.final_norm.weight".into(), &[D], 0.8, 1.0);
        let p = "transf_decoder._decoder";
        put(format!("{p}.embedding.token_embedding.weight"), &[VOCAB, DEC], 1.0, 0.0);
        lin(&mut put, &format!("{p}.encoder_bridge"), &[DEC, D], false);
        put(format!("{p}.final_norm.weight"), &[DEC], 0.8, 1.0);
        for l in 0..LAYERS {
            let b = format!("{p}.layers.{l}");
            for n in ["self_norm", "cross_norm", "ffn_norm"] {
                put(format!("{b}.{n}.weight"), &[DEC], 0.8, 1.0);
            }
            for (a, kv) in [("self_attention", KV), ("cross_attention", DEC_HEADS)] {
                lin(&mut put, &format!("{b}.{a}.q_proj"), &[DEC_HEADS * HD, DEC], false);
                lin(&mut put, &format!("{b}.{a}.k_proj"), &[kv * HD, DEC], false);
                lin(&mut put, &format!("{b}.{a}.v_proj"), &[kv * HD, DEC], false);
                lin(&mut put, &format!("{b}.{a}.o_proj"), &[DEC, DEC_HEADS * HD], false);
                put(format!("{b}.{a}.q_norm.weight"), &[HD], 0.8, 1.0);
                put(format!("{b}.{a}.k_norm.weight"), &[HD], 0.8, 1.0);
            }
            lin(&mut put, &format!("{b}.ffn.gate_proj"), &[FF, DEC], false);
            lin(&mut put, &format!("{b}.ffn.up_proj"), &[FF, DEC], false);
            lin(&mut put, &format!("{b}.ffn.down_proj"), &[DEC, FF], false);
        }
        lin(&mut put, "aux_ctc.heads.0.net.1", &[LABELS, D, 1], true);
        let b = "aux_ctc.boundary_head";
        lin(&mut put, &format!("{b}.enc_proj"), &[ALIGN, D], true);
        put(format!("{b}.sub"), &[8, ALIGN], 1.0, 0.0);
        lin(&mut put, &format!("{b}.mel_proj"), &[ALIGN, N_MEL, 5], true);
        for i in 0..DILATIONS.len() {
            put(format!("{b}.blocks.{i}.norm.weight"), &[ALIGN], 0.8, 1.0);
            put(format!("{b}.blocks.{i}.norm.bias"), &[ALIGN], 0.6, 0.0);
            lin(&mut put, &format!("{b}.blocks.{i}.conv"), &[ALIGN, ALIGN, KERNEL], true);
            lin(&mut put, &format!("{b}.blocks.{i}.pw"), &[ALIGN, ALIGN, 1], true);
        }
        lin(&mut put, &format!("{b}.out"), &[2, ALIGN, 1], true);
        k
    }

    /// Makes the decoder write a fixed text after the last token of the prompt, whatever the audio: its layers add nothing, and the
    /// scores (a symmetric product of embeddings, so built edge by edge with growing weights) lead from each token to the next.
    pub fn speak(&mut self, chains: &[&[usize]]) {
        let p = "transf_decoder._decoder";
        for (name, (_, v)) in self.t.iter_mut() {
            if name.starts_with(p) && (name.ends_with(".o_proj.weight") || name.ends_with(".down_proj.weight")) {
                v.fill(0.0);
            }
        }
        let mut emb = vec![0f32; VOCAB * DEC];
        let mut w = vec![0f32; DEC];
        let mut e = 0;
        for chain in chains {
            for (i, pair) in chain.windows(2).enumerate() {
                assert!(2 * e + 1 < DEC, "too many tokens for the size of the synthetic decoder");
                let value = (i + 1) as f32;
                emb[pair[0] * DEC + 2 * e] = 1.0;
                emb[pair[1] * DEC + 2 * e] = 1.0;
                emb[pair[0] * DEC + 2 * e + 1] = 1.0;
                emb[pair[1] * DEC + 2 * e + 1] = -1.0;
                w[2 * e] = value;
                w[2 * e + 1] = -value;
                e += 1;
            }
        }
        self.t.get_mut(&format!("{p}.embedding.token_embedding.weight")).unwrap().1 = emb;
        self.t.get_mut(&format!("{p}.final_norm.weight")).unwrap().1 = w;
    }

    pub fn write(&self, dir: &Path) {
        let bytes: Vec<Vec<u8>> = self.t.values().map(|(_, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect()).collect();
        let list: Vec<(&str, StDtype, &[usize], &[u8])> = self.t.iter().zip(&bytes).map(|((n, (s, _)), b)| (n.as_str(), StDtype::F32, s.as_slice(), b.as_slice())).collect();
        write_safetensors(&dir.join("model.safetensors"), &list, Some("pt"));
        std::fs::write(dir.join("config.json"), self.cfg.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tokenizer().to_string()).unwrap();
        std::fs::write(dir.join(super::ALIGN_FILE), align_tokenizer().to_string()).unwrap();
    }

    fn v(&self, name: &str) -> Vec<f64> {
        self.t[name].1.iter().map(|x| f64::from(*x)).collect()
    }

    /// `W x + b` on every row; the weights as `rows x (everything else)`.
    fn lin(&self, base: &str, x: &M) -> M {
        let (shape, _) = &self.t[&format!("{base}.weight")];
        let w = self.v(&format!("{base}.weight"));
        let b = self.t.get(&format!("{base}.bias")).map(|b| b.1.clone());
        let cols = w.len() / shape[0];
        x.iter()
            .map(|r| {
                assert_eq!(r.len(), cols, "{base}");
                (0..shape[0]).map(|o| (0..cols).map(|i| w[o * cols + i] * r[i]).sum::<f64>() + b.as_ref().map_or(0.0, |b| f64::from(b[o]))).collect()
            })
            .collect()
    }

    /// `nn.Conv1d` over `x` (`time x channels`).
    fn conv1d(&self, base: &str, x: &M, dilation: usize, depthwise: bool) -> M {
        let shape = self.t[&format!("{base}.weight")].0.clone();
        let (w, b) = (self.v(&format!("{base}.weight")), self.v(&format!("{base}.bias")));
        let (out, inn, k) = (shape[0], shape[1], shape[2]);
        let pad = (k / 2 * dilation) as isize;
        (0..x.len())
            .map(|t| {
                (0..out)
                    .map(|o| {
                        let mut s = b[o];
                        for c in 0..inn {
                            for j in 0..k {
                                let at = t as isize + (j * dilation) as isize - pad;
                                if at >= 0 && (at as usize) < x.len() {
                                    s += w[(o * inn + c) * k + j] * x[at as usize][if depthwise { o } else { c }];
                                }
                            }
                        }
                        s
                    })
                    .collect()
            })
            .collect()
    }

    fn rms(&self, name: &str, x: &M) -> M {
        let w = self.v(name);
        x.iter()
            .map(|r| {
                let m = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                r.iter().zip(&w).map(|(v, w)| w * (v / (m + EPS).sqrt())).collect()
            })
            .collect()
    }

    fn ffn(&self, base: &str, x: &M) -> M {
        let (g, u) = (self.lin(&format!("{base}.gate_proj"), x), self.lin(&format!("{base}.up_proj"), x));
        let m = g.iter().zip(&u).map(|(g, u)| g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect()).collect();
        self.lin(&format!("{base}.down_proj"), &m)
    }

    /// Attention with the norms of Q and K, and the rotation when `rope`. `q`, `k`, `v`, `o`: names of the projections.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, base: &str, names: [&str; 4], x: &M, kv: &M, heads: usize, kv_heads: usize, hd: usize, rope: bool, causal: bool) -> M {
        let split = |m: M, heads: usize| -> Vec<M> { (0..heads).map(|h| m.iter().map(|r| r[h * hd..(h + 1) * hd].to_vec()).collect()).collect() };
        let q = split(self.lin(&format!("{base}.{}", names[0]), x), heads);
        let k = split(self.lin(&format!("{base}.{}", names[1]), kv), kv_heads);
        let v = split(self.lin(&format!("{base}.{}", names[2]), kv), kv_heads);
        let rot = |m: M| -> M {
            if !rope {
                return m;
            }
            m.iter()
                .enumerate()
                .map(|(p, r)| {
                    let half = hd / 2;
                    let angle = |i: usize| p as f64 / 10000f64.powf((2 * i) as f64 / hd as f64);
                    (0..hd)
                        .map(|i| {
                            let a = angle(i % half);
                            let turned = if i < half { -r[i + half] } else { r[i - half] };
                            r[i] * a.cos() + turned * a.sin()
                        })
                        .collect()
                })
                .collect()
        };
        let q: Vec<M> = q.into_iter().map(|m| rot(self.rms(&format!("{base}.q_norm.weight"), &m))).collect();
        let k: Vec<M> = k.into_iter().map(|m| rot(self.rms(&format!("{base}.k_norm.weight"), &m))).collect();
        let mut out = vec![vec![0f64; heads * hd]; x.len()];
        for h in 0..heads {
            let g = h / (heads / kv_heads);
            for (t, row) in out.iter_mut().enumerate() {
                let n = if causal { t + 1 } else { kv.len() };
                let s: Vec<f64> = (0..n).map(|s| q[h][t].iter().zip(&k[g][s]).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()).collect();
                let top = s.iter().copied().fold(f64::MIN, f64::max);
                let z: f64 = s.iter().map(|v| (v - top).exp()).sum();
                for i in 0..hd {
                    row[h * hd + i] = (0..n).map(|j| (s[j] - top).exp() / z * v[g][j][i]).sum();
                }
            }
        }
        self.lin(&format!("{base}.{}", names[3]), &out)
    }

    /// A 3x3 convolution of stride 2 and padding 1 over images `[channel][time][band]`.
    fn conv2d(&self, base: &str, x: &[M], depthwise: bool) -> Vec<M> {
        let shape = self.t[&format!("{base}.weight")].0.clone();
        let (w, b) = (self.v(&format!("{base}.weight")), self.v(&format!("{base}.bias")));
        let (t, f) = (x[0].len(), x[0][0].len());
        let inn = shape[1];
        (0..shape[0])
            .map(|o| {
                (0..(t + 2 - 3) / 2 + 1)
                    .map(|ot| {
                        (0..(f + 2 - 3) / 2 + 1)
                            .map(|of| {
                                let mut s = b[o];
                                for c in 0..inn {
                                    for a in 0..3 {
                                        for d in 0..3 {
                                            let (y, z) = (2 * ot as isize + a - 1, 2 * of as isize + d - 1);
                                            if y >= 0 && z >= 0 && (y as usize) < t && (z as usize) < f {
                                                s += w[((o * inn + c) * 3 + a as usize) * 3 + d as usize] * x[if depthwise { o } else { c }][y as usize][z as usize];
                                            }
                                        }
                                    }
                                }
                                s
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    /// The encoder: its states and the output of every block.
    pub fn encode(&self, mel: &M) -> (M, Vec<M>) {
        let pre = "encoder.pre_encode";
        let on = |x: Vec<M>| -> Vec<M> { x.into_iter().map(|c| c.into_iter().map(|r| r.into_iter().map(silu).collect()).collect()).collect() };
        let mut img = on(self.conv2d(&format!("{pre}.conv.0"), std::slice::from_ref(mel), false));
        for (dw, pw) in [(2, 3), (5, 6)] {
            let y = self.conv2d(&format!("{pre}.conv.{dw}"), &img, true);
            // a 1x1 convolution: a product over the channels at each point
            let (t, f) = (y[0].len(), y[0][0].len());
            let mut z = vec![vec![vec![0f64; f]; t]; CH];
            for a in 0..t {
                for b in 0..f {
                    let r = self.lin(&format!("{pre}.conv.{pw}"), &vec![(0..CH).map(|c| y[c][a][b]).collect()]);
                    for c in 0..CH {
                        z[c][a][b] = r[0][c];
                    }
                }
            }
            img = on(z);
        }
        let flat: M = (0..img[0].len()).map(|t| img.iter().flat_map(|c| c[t].iter().copied()).collect()).collect();
        let mut x = self.lin(&format!("{pre}.out"), &flat);
        let mut blocks = Vec::new();
        for l in 0..LAYERS {
            let b = format!("encoder.layers.{l}");
            let y = self.ffn(&format!("{b}.feed_forward1"), &self.rms(&format!("{b}.norm_feed_forward1.weight"), &x));
            x = plus(&x, &y, 0.5);
            let y = self.rms(&format!("{b}.norm_self_att.weight"), &x);
            let y = self.attention(&format!("{b}.self_attn"), ["linear_q", "linear_k", "linear_v", "linear_out"], &y, &y, HEADS, HEADS, D / HEADS, true, false);
            x = plus(&x, &y, 1.0);
            let y = self.lin(&format!("{b}.conv.pointwise_conv1"), &self.rms(&format!("{b}.norm_conv.weight"), &x));
            let y: M = y.iter().map(|r| (0..D).map(|i| r[i] / (1.0 + (-r[D + i]).exp())).collect()).collect();
            let y = self.conv1d(&format!("{b}.conv.depthwise_conv"), &y, 1, true);
            let bn = |n: &str| self.v(&format!("{b}.conv.batch_norm.{n}"));
            let (w, s, m, v) = (bn("weight"), bn("bias"), bn("running_mean"), bn("running_var"));
            let y: M = y.iter().map(|r| (0..D).map(|i| silu((r[i] - m[i]) / (v[i] + 1e-5).sqrt() * w[i] + s[i])).collect()).collect();
            x = plus(&x, &self.lin(&format!("{b}.conv.pointwise_conv2"), &y), 1.0);
            let y = self.ffn(&format!("{b}.feed_forward2"), &self.rms(&format!("{b}.norm_feed_forward2.weight"), &x));
            x = plus(&x, &y, 0.5);
            blocks.push(x.clone());
        }
        (self.rms("encoder.final_norm.weight", &x), blocks)
    }

    /// The scores after every token of `ids`, with no cache.
    pub fn decode(&self, states: &M, ids: &[u32]) -> M {
        let p = "transf_decoder._decoder";
        let emb = self.v(&format!("{p}.embedding.token_embedding.weight"));
        let audio = self.lin(&format!("{p}.encoder_bridge"), states);
        let mut x: M = ids.iter().map(|i| emb[*i as usize * DEC..(*i as usize + 1) * DEC].to_vec()).collect();
        let names = ["q_proj", "k_proj", "v_proj", "o_proj"];
        for l in 0..LAYERS {
            let b = format!("{p}.layers.{l}");
            let y = self.rms(&format!("{b}.self_norm.weight"), &x);
            x = plus(&x, &self.attention(&format!("{b}.self_attention"), names, &y, &y, DEC_HEADS, KV, HD, true, true), 1.0);
            let y = self.rms(&format!("{b}.cross_norm.weight"), &x);
            x = plus(&x, &self.attention(&format!("{b}.cross_attention"), names, &y, &audio, DEC_HEADS, DEC_HEADS, HD, false, false), 1.0);
            let y = self.ffn(&format!("{b}.ffn"), &self.rms(&format!("{b}.ffn_norm.weight"), &x));
            x = plus(&x, &y, 1.0);
        }
        let x = self.rms(&format!("{p}.final_norm.weight"), &x);
        x.iter().map(|r| (0..VOCAB).map(|t| (0..DEC).map(|i| emb[t * DEC + i] * r[i]).sum()).collect()).collect()
    }

    pub fn labels(&self, tap: &M) -> M {
        self.lin("aux_ctc.heads.0.net.1", tap)
    }

    /// The word-boundary head: `frames x 2`.
    pub fn limits(&self, tap: &M, mel: &M) -> M {
        let b = "aux_ctc.boundary_head";
        let (e, sub) = (self.lin(&format!("{b}.enc_proj"), tap), self.v(&format!("{b}.sub")));
        let fine: M = e.iter().flat_map(|r| (0..8).map(|s| (0..ALIGN).map(|i| r[i] + sub[s * ALIGN + i]).collect::<Vec<f64>>()).collect::<Vec<_>>()).collect();
        let mut x: M = self.conv1d(&format!("{b}.mel_proj"), mel, 1, false).iter().zip(&fine).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect()).collect();
        assert_eq!(x.len(), mel.len());
        for (i, d) in DILATIONS.iter().enumerate() {
            let n = (x.len() * ALIGN) as f64;
            let mean = x.iter().flatten().sum::<f64>() / n;
            let var = x.iter().flatten().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            let (w, s) = (self.v(&format!("{b}.blocks.{i}.norm.weight")), self.v(&format!("{b}.blocks.{i}.norm.bias")));
            let y: M = x.iter().map(|r| (0..ALIGN).map(|c| (r[c] - mean) / (var + 1e-5).sqrt() * w[c] + s[c]).collect()).collect();
            let y: M = self.conv1d(&format!("{b}.blocks.{i}.conv"), &y, *d, false).into_iter().map(|r| r.into_iter().map(gelu).collect()).collect();
            x = plus(&x, &self.lin(&format!("{b}.blocks.{i}.pw"), &y), 1.0);
        }
        self.lin(&format!("{b}.out"), &x)
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// `x * Phi(x)`, with the normal distribution integrated numerically (Simpson), so that it shares nothing with the program.
fn gelu(x: f64) -> f64 {
    let n = 2000;
    let h = x / n as f64;
    let pdf = |t: f64| (-t * t / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let s: f64 = (0..=n).map(|i| pdf(i as f64 * h) * if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 }).sum();
    x * (0.5 + s * h / 3.0)
}

fn plus(x: &M, y: &M, by: f64) -> M {
    x.iter().zip(y).map(|(x, y)| x.iter().zip(y).map(|(x, y)| x + by * y).collect()).collect()
}

/// The log-mel by the definition: a plain Fourier sum per bin, the triangular filters from their formula.
pub fn log_mel(wave: &[f64], n_mel: usize) -> M {
    let pi = std::f64::consts::PI;
    let mel = |f: f64| if f >= 1000.0 { 15.0 + 27.0 * (f / 1000.0).ln() / 6.4f64.ln() } else { f * 3.0 / 200.0 };
    let hz = |m: f64| if m >= 15.0 { 1000.0 * (6.4f64.ln() / 27.0 * (m - 15.0)).exp() } else { m * 200.0 / 3.0 };
    let edge: Vec<f64> = (0..n_mel + 2).map(|i| hz(mel(8000.0) * i as f64 / (n_mel + 1) as f64)).collect();
    let mut x = vec![wave[0]];
    x.extend(wave.windows(2).map(|w| w[1] - f64::from(0.97f32) * w[0]));
    let frames = wave.len() / 160;
    let mut out: M = (0..frames)
        .map(|t| {
            let sample = |i: usize| (t * 160 + i).checked_sub(256).and_then(|a| x.get(a)).copied().unwrap_or(0.0);
            let power: Vec<f64> = (0..257)
                .map(|k| {
                    let (mut re, mut im) = (0.0, 0.0);
                    for i in 0..400 {
                        let v = sample(56 + i) * (0.5 - 0.5 * (2.0 * pi * i as f64 / 399.0).cos());
                        let a = 2.0 * pi * (k * (56 + i) % 512) as f64 / 512.0;
                        re += v * a.cos();
                        im -= v * a.sin();
                    }
                    re * re + im * im
                })
                .collect();
            (0..n_mel)
                .map(|m| {
                    let e: f64 = (0..257)
                        .map(|k| {
                            let f = k as f64 * 31.25;
                            let up = (f - edge[m]) / (edge[m + 1] - edge[m]);
                            let down = (edge[m + 2] - f) / (edge[m + 2] - edge[m + 1]);
                            up.min(down).max(0.0) * 2.0 / (edge[m + 2] - edge[m]) * power[k]
                        })
                        .sum();
                    (e + 2f64.powi(-24)).ln()
                })
                .collect()
        })
        .collect();
    for m in 0..n_mel {
        let mean = out.iter().map(|r| r[m]).sum::<f64>() / frames as f64;
        let std = (out.iter().map(|r| (r[m] - mean).powi(2)).sum::<f64>() / (frames - 1) as f64).sqrt();
        out.iter_mut().for_each(|r| r[m] = (r[m] - mean) / (std + 1e-5));
    }
    out
}

fn config() -> Value {
    let rope = json!({ "rope_type": "default", "rope_theta": 10000.0 });
    json!({
        "model_type": "cohere_asr_v2", "tie_word_embeddings": true, "eos_token_id": 3,
        "encoder_config": {
            "hidden_size": D, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "intermediate_size": FF, "hidden_act": "silu", "rms_norm_eps": EPS,
            "rope_parameters": rope, "conv_kernel_size": KERNEL, "subsampling_factor": 8, "subsampling_conv_channels": CH, "num_mel_bins": N_MEL,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "attention_bias": false, "mlp_bias": true, "convolution_bias": true,
        },
        "decoder_config": {
            "vocab_size": VOCAB, "hidden_size": DEC, "num_hidden_layers": LAYERS, "num_attention_heads": DEC_HEADS, "num_key_value_heads": KV, "head_dim": HD,
            "intermediate_size": FF, "hidden_act": "silu", "rms_norm_eps": EPS, "rope_parameters": rope, "attention_bias": false, "mlp_bias": false,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 0, "word_boundary_layer": 1, "vocab_size": LABELS, "hidden_size": ALIGN, "kernel_size": KERNEL, "word_boundary_dilations": DILATIONS,
        },
    })
}

/// The tokens of the synthetic decoder, by id.
pub fn vocab() -> Vec<String> {
    let mut v: Vec<String> = ["<unk>", "<s>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>", "<|startofcontext|>", "<|verbatim|>", "<|unklang|>", "<|en|>", "<|zh|>", "<|de|>", "\u{2581}"].map(String::from).to_vec();
    v.extend(('a'..='z').map(String::from));
    v.extend([".", ",", "?", "1", "2", "中", "文", "<0xE6>", "<0x8D>", "<0xA8>", "-", "ß"].map(String::from));
    v
}

pub fn id(token: &str) -> usize {
    vocab().iter().position(|t| t == token).unwrap()
}

fn bpe(tokens: &[String], normalizers: Vec<Value>, added: Vec<Value>) -> Value {
    let vocab: serde_json::Map<String, Value> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), json!(i))).collect();
    json!({
        "added_tokens": added,
        "normalizer": { "type": "Sequence", "normalizers": normalizers },
        "pre_tokenizer": null, "post_processor": null,
        "decoder": { "type": "Sequence", "decoders": [
            { "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " }, { "type": "ByteFallback" }, { "type": "Fuse" },
            { "type": "Strip", "content": " ", "start": 1, "stop": 0 },
        ] },
        "model": { "type": "BPE", "unk_token": "<unk>", "fuse_unk": true, "byte_fallback": true, "vocab": vocab, "merges": [] },
    })
}

fn spaces() -> Vec<Value> {
    vec![json!({ "type": "Prepend", "prepend": "\u{2581}" }), json!({ "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" })]
}

pub fn tokenizer() -> Value {
    let v = vocab();
    let added = (0..13).map(|i| json!({ "id": i, "content": v[i], "special": true, "normalized": false })).collect();
    bpe(&v, spaces(), added)
}

pub fn align_tokenizer() -> Value {
    let mut v = vec!["<unk>".to_string()];
    v.extend(('a'..='z').map(String::from));
    v.extend([".", "1", "2", "中", "文", "\u{2581}"].map(String::from));
    assert_eq!(v.len(), LABELS);
    let re = |r: &str, to: &str| json!({ "type": "Replace", "pattern": { "Regex": r }, "content": to });
    let mut n = vec![
        re(r"[\s\x{1C}-\x{1F}]+", " "),
        re(r"(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])", "."),
        re(r"[[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.", ""),
        json!({ "type": "Strip", "strip_left": true, "strip_right": true }),
    ];
    n.extend(spaces());
    bpe(&v, n, vec![json!({ "id": 0, "content": "<unk>", "special": true, "normalized": false })])
}
