//! A second, naive implementation in f64 for the tests, and the tiny synthetic pack they run on.
//!
//! It is written from the formulas of the modules as icefall defines them (channels-first images and a general 2-D convolution,
//! explicit zero padding, the edge factors of the convolution built by joining vectors, the positional encoding computed for each
//! pair of frames), not from the f32 code of `encoder.rs`. It was still written by the same author from the same reading of the
//! library: what both get wrong the same way, only the comparison with the library itself can show.

use super::tzf::{
    write::{quantize, Data, Writer},
    Tzf,
};

pub type M = Vec<Vec<f64>>;

// ------------------------------------------------------------------------------------------------ the synthetic pack

pub const DIMS: [usize; 3] = [16, 24, 16];
pub const DS: [usize; 3] = [1, 2, 4];
pub const LAYERS: [usize; 3] = [1, 2, 1];
pub const KERNEL: [usize; 3] = [7, 15, 15];
pub const FF: [usize; 3] = [20, 24, 28];
pub const HEADS: usize = 2;
pub const QD: usize = 4;
pub const PD: usize = 2;
pub const VD: usize = 3;
pub const POS: usize = 8;
pub const DEC: usize = 12;
pub const JOIN: usize = 16;
pub const CONTEXT: usize = 2;
pub const SHARED: usize = 4;
pub const SIZE: usize = 3;
pub const LANGS: usize = 2;
pub const VOCAB: usize = SHARED + SIZE * LANGS;
pub const CH: [usize; 3] = [4, 6, 8];
const EXPAND: usize = 12;
const BANDS: usize = 19;

pub struct Rng(pub u64);
impl Rng {
    /// in -0.5 .. 0.5
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
    pub fn vec(&mut self, n: usize, scale: f32, base: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale + base).collect()
    }
}

/// A tensor as the exporter stores it: one dimension or none = f32; the front, the decoder and the joiner = 8 bits with one
/// scale for each row; everything else = 4 bits with one f16 scale for each 64 weights of a row.
pub fn stored(name: &str, dims: &[usize], v: Vec<f32>) -> (String, Vec<usize>, Data) {
    let data = if dims.len() < 2 {
        Data::F32(v)
    } else if ["encoder_embed", "decoder", "joiner"].iter().any(|p| name.starts_with(p)) {
        quantize(&v, dims[0], 8, 0)
    } else {
        quantize(&v, dims[0], 4, 64)
    };
    (name.to_string(), dims.to_vec(), data)
}

fn put(w: &mut Writer, r: &mut Rng, name: &str, dims: &[usize], scale: f32, base: f32) {
    let n: usize = dims.iter().product();
    w.tensors.push(stored(name, dims, r.vec(n, scale, base)));
}

/// `name.weight` (scaled by the number of inputs) and, with `bias`, `name.bias`.
fn lin(w: &mut Writer, r: &mut Rng, name: &str, dims: &[usize], bias: bool) {
    let fan: usize = dims[1..].iter().product();
    put(w, r, &format!("{name}.weight"), dims, 3.0 / (fan as f32).sqrt(), 0.0);
    if bias {
        put(w, r, &format!("{name}.bias"), &dims[..1], 0.4, 0.05);
    }
}

/// The settings of the tiny pack: three stacks (the middle one the widest, as in the real packs), two languages.
pub fn settings() -> Vec<(String, i32)> {
    let mut cfg: Vec<(String, i32)> = [("shared", SHARED), ("lang_size", SIZE), ("n_langs", LANGS), ("vocab", VOCAB), ("pos_dim", POS), ("decoder_dim", DEC), ("joiner_dim", JOIN), ("context", CONTEXT), ("blank", 0), ("left_context", 128), ("chunk", 16), ("n_stacks", DIMS.len())]
        .iter()
        .map(|(k, v)| (k.to_string(), *v as i32))
        .collect();
    for s in 0..DIMS.len() {
        for (k, v) in [("encoder_dim", DIMS[s]), ("num_encoder_layers", LAYERS[s]), ("downsampling_factor", DS[s]), ("num_heads", HEADS), ("query_head_dim", QD), ("value_head_dim", VD), ("pos_head_dim", PD), ("cnn_module_kernel", KERNEL[s]), ("feedforward_dim", FF[s])] {
            cfg.push((format!("{k}.{s}"), v as i32));
        }
    }
    cfg
}

/// The tensors of one layer under the prefix `p`.
pub fn layer_tensors(w: &mut Writer, r: &mut Rng, p: &str, dim: usize, kernel: usize, ff: usize) {
    let hid = 3 * dim / 4;
    for (i, extra) in [0, 4, 8].iter().enumerate() {
        lin(w, r, &format!("{p}.feed_forward{}.in_proj", i + 1), &[ff + extra, dim], true);
        lin(w, r, &format!("{p}.feed_forward{}.out_proj", i + 1), &[dim, ff + extra], true);
    }
    lin(w, r, &format!("{p}.nonlin_attention.in_proj"), &[3 * hid, dim], true);
    lin(w, r, &format!("{p}.nonlin_attention.out_proj"), &[dim, hid], true);
    for n in 1..=2 {
        lin(w, r, &format!("{p}.self_attn{n}.in_proj"), &[HEADS * VD, dim], true);
        lin(w, r, &format!("{p}.self_attn{n}.out_proj"), &[dim, HEADS * VD], true);
        let c = format!("{p}.conv_module{n}");
        lin(w, r, &format!("{c}.in_proj"), &[2 * dim, dim], true);
        lin(w, r, &format!("{c}.depthwise_conv.causal_conv"), &[dim, 1, kernel / 2 + 1], true);
        lin(w, r, &format!("{c}.depthwise_conv.chunkwise_conv"), &[dim, 1, kernel], true);
        put(w, r, &format!("{c}.depthwise_conv.chunkwise_conv_scale"), &[2, dim, kernel], 1.2, 0.0);
        lin(w, r, &format!("{c}.out_proj"), &[dim, dim], true);
    }
    // large enough that both the content and the position decide the weights
    lin(w, r, &format!("{p}.self_attn_weights.in_proj"), &[2 * HEADS * QD + HEADS * PD, dim], true);
    put(w, r, &format!("{p}.self_attn_weights.linear_pos.weight"), &[HEADS * PD, POS], 3.0, 0.0);
    put(w, r, &format!("{p}.norm.bias"), &[dim], 0.6, 0.1);
    put(w, r, &format!("{p}.norm.log_scale"), &[], 0.4, 0.2);
    put(w, r, &format!("{p}.bypass.bypass_scale"), &[dim], 0.6, 0.55);
    put(w, r, &format!("{p}.bypass_mid.bypass_scale"), &[dim], 0.6, 0.55);
}

/// The whole tiny pack.
pub fn kit(seed: u64) -> Writer {
    let mut w = Writer { cfg: settings(), text: vec![("lang.0".into(), "en".into()), ("lang.1".into(), "pt".into())], ..Default::default() };
    let r = &mut Rng(seed);
    let d0 = DIMS[0];
    lin(&mut w, r, "encoder_embed.conv.0", &[CH[0], 1, 3, 3], true);
    lin(&mut w, r, "encoder_embed.conv.4", &[CH[1], CH[0], 3, 3], true);
    lin(&mut w, r, "encoder_embed.conv.7", &[CH[2], CH[1], 3, 3], true);
    lin(&mut w, r, "encoder_embed.convnext.depthwise_conv", &[CH[2], 1, 7, 7], true);
    lin(&mut w, r, "encoder_embed.convnext.pointwise_conv1", &[EXPAND, CH[2], 1, 1], true);
    lin(&mut w, r, "encoder_embed.convnext.pointwise_conv2", &[CH[2], EXPAND, 1, 1], true);
    lin(&mut w, r, "encoder_embed.out", &[d0, CH[2] * BANDS], true);
    put(&mut w, r, "encoder_embed.out_norm.bias", &[d0], 0.6, 0.1);
    put(&mut w, r, "encoder_embed.out_norm.log_scale", &[], 0.4, 0.2);
    put(&mut w, r, "lang_embed.weight", &[LANGS + 2, d0], 2.0, 0.0);
    for s in 0..DIMS.len() {
        let base = format!("encoder.encoders.{s}{}", if DS[s] == 1 { "" } else { ".encoder" });
        for l in 0..LAYERS[s] {
            layer_tensors(&mut w, r, &format!("{base}.layers.{l}"), DIMS[s], KERNEL[s], FF[s]);
        }
        if DS[s] > 1 {
            put(&mut w, r, &format!("encoder.encoders.{s}.downsample.bias"), &[DS[s]], 2.0, 0.0);
            put(&mut w, r, &format!("encoder.encoders.{s}.out_combiner.bypass_scale"), &[DIMS[s]], 0.6, 0.55);
        }
    }
    put(&mut w, r, "encoder.downsample_output.bias", &[2], 2.0, 0.0);
    put(&mut w, r, "decoder.embedding.weight", &[VOCAB, DEC], 2.0, 0.0);
    put(&mut w, r, "decoder.conv.weight", &[DEC, 4, CONTEXT], 1.5, 0.0);
    lin(&mut w, r, "joiner.encoder_proj", &[JOIN, 24], true);
    lin(&mut w, r, "joiner.decoder_proj", &[JOIN, DEC], true);
    put(&mut w, r, "joiner.output_linear.weight", &[VOCAB, JOIN], 1.5, 0.0);
    // fixed, so that the blank wins on some frames and loses on others
    let bias: Vec<f32> = (0..VOCAB).map(|i| [if i == 0 { -0.6 } else { 0.0 }, 0.4, -0.3, 0.2, -0.1, 0.3, -0.4, 0.1, 0.35, -0.2][i % 10]).collect();
    w.tensors.push(("joiner.output_linear.bias".into(), vec![VOCAB], Data::F32(bias)));
    w.pieces = ["<blk>", "<sos/eos>", ",", ".", "\u{2581}a", "b", "\u{2581}c", "\u{2581}d", "e", "\u{2581}f"].iter().map(|s| s.to_string()).collect();
    w
}

// ------------------------------------------------------------------------------------------------ small helpers

pub fn to_m(x: &[f32], cols: usize) -> M {
    x.chunks(cols).map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect()
}

/// The largest difference between a matrix and the same values as flat f32 rows.
pub fn max_diff(a: &M, b: &[f32]) -> f64 {
    let flat: Vec<f64> = a.iter().flatten().copied().collect();
    assert_eq!(flat.len(), b.len(), "the two results do not have the same size");
    flat.iter().zip(b).map(|(x, y)| (x - f64::from(*y)).abs()).fold(0.0, f64::max)
}

pub fn max_abs(a: &M) -> f64 {
    a.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max)
}

fn tensor(f: &Tzf, name: &str) -> (Vec<usize>, Vec<f64>) {
    let t = f.get(name);
    (t.dims.clone(), t.data.iter().map(|&v| f64::from(v)).collect())
}

fn values(f: &Tzf, name: &str) -> Vec<f64> {
    tensor(f, name).1
}

pub fn swoosh_l(x: f64) -> f64 {
    (1.0 + (x - 4.0).exp()).ln() - 0.08 * x - 0.035
}

pub fn swoosh_r(x: f64) -> f64 {
    (1.0 + (x - 1.0).exp()).ln() - 0.08 * x - 0.313261687
}

fn map(x: &M, g: impl Fn(f64) -> f64) -> M {
    x.iter().map(|r| r.iter().map(|&v| g(v)).collect()).collect()
}

fn sum(a: &M, b: &M) -> M {
    a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect()).collect()
}

fn softmax(v: &[f64]) -> Vec<f64> {
    let e: Vec<f64> = v.iter().map(|x| x.exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

/// `name.weight` (rows of inputs) times every row of `x`, plus `name.bias`.
pub fn linear(f: &Tzf, name: &str, x: &M, bias: bool) -> M {
    let (dims, w) = tensor(f, &format!("{name}.weight"));
    let n = dims[0];
    let k = w.len() / n;
    let b = if bias { values(f, &format!("{name}.bias")) } else { vec![0.0; n] };
    x.iter()
        .map(|row| {
            assert_eq!(row.len(), k, "{name}");
            (0..n).map(|j| b[j] + (0..k).map(|c| w[j * k + c] * row[c]).sum::<f64>()).collect()
        })
        .collect()
}

/// BiasNorm: `x * exp(log_scale) * mean((x - bias)^2) ^ -0.5`.
pub fn bias_norm(f: &Tzf, name: &str, x: &M) -> M {
    let bias = values(f, &format!("{name}.bias"));
    let scale = values(f, &format!("{name}.log_scale"))[0].exp();
    x.iter()
        .map(|row| {
            let mean = row.iter().zip(&bias).map(|(v, b)| (v - b).powi(2)).sum::<f64>() / row.len() as f64;
            row.iter().map(|v| v * scale * mean.powf(-0.5)).collect()
        })
        .collect()
}

/// The bypass: `scale` of the new value and the rest of the old one.
pub fn bypass(scale: &[f64], orig: &M, x: &M) -> M {
    orig.iter().zip(x).map(|(o, n)| o.iter().zip(n).zip(scale).map(|((o, n), s)| (1.0 - s) * o + s * n).collect()).collect()
}

/// The encoding of the relative position `rel` (key minus query), `dim` values.
pub fn pos_encoding(rel: i64, dim: usize) -> Vec<f64> {
    let x = rel as f64;
    let length = (dim as f64).sqrt();
    let sign = if rel > 0 {
        1.0
    } else if rel < 0 {
        -1.0
    } else {
        0.0
    };
    let compressed = length * sign * ((x.abs() + length).ln() - length.ln());
    let angle = (compressed / (dim as f64 / (2.0 * std::f64::consts::PI))).atan();
    let mut pe = vec![0.0; dim];
    for i in 0..dim / 2 {
        pe[2 * i] = (angle * (i + 1) as f64).cos();
        pe[2 * i + 1] = (angle * (i + 1) as f64).sin();
    }
    pe[dim - 1] = 1.0;
    pe
}

/// The attention weights `[head][query][key]` of the module `name` (RelPositionMultiheadAttentionWeights).
pub fn attn_weights(f: &Tzf, name: &str, x: &M, heads: usize, qd: usize, pd: usize, pos_dim: usize) -> Vec<M> {
    let y = linear(f, &format!("{name}.in_proj"), x, true);
    let t = x.len();
    (0..heads)
        .map(|h| {
            (0..t)
                .map(|i| {
                    let scores: Vec<f64> = (0..t)
                        .map(|j| {
                            let content: f64 = (0..qd).map(|c| y[i][h * qd + c] * y[j][heads * qd + h * qd + c]).sum();
                            let pos = linear(f, &format!("{name}.linear_pos"), &vec![pos_encoding(j as i64 - i as i64, pos_dim)], false).remove(0);
                            content + (0..pd).map(|c| y[i][2 * heads * qd + h * pd + c] * pos[h * pd + c]).sum::<f64>()
                        })
                        .collect();
                    softmax(&scores)
                })
                .collect()
        })
        .collect()
}

/// `name` = a self-attention: the values of each head mixed by that head's weights.
pub fn self_attn(f: &Tzf, name: &str, x: &M, w: &[M]) -> M {
    let v = linear(f, &format!("{name}.in_proj"), x, true);
    let (t, heads) = (x.len(), w.len());
    let vd = v[0].len() / heads;
    let mixed: M = (0..t).map(|i| (0..heads * vd).map(|c| (0..t).map(|j| w[c / vd][i][j] * v[j][c]).sum()).collect()).collect();
    linear(f, &format!("{name}.out_proj"), &mixed, true)
}

/// NonlinAttention: `s, x, y = in(x)` in three parts; `x * tanh(s)` mixed by the weights of the first head, times `y`.
pub fn nonlin_attn(f: &Tzf, name: &str, x: &M, w0: &M) -> M {
    let z = linear(f, &format!("{name}.in_proj"), x, true);
    let t = x.len();
    let hid = z[0].len() / 3;
    let gated: M = z.iter().map(|r| (0..hid).map(|c| r[hid + c] * r[c].tanh()).collect()).collect();
    let mixed: M = (0..t).map(|i| (0..hid).map(|c| (0..t).map(|j| w0[i][j] * gated[j][c]).sum::<f64>() * z[i][2 * hid + c]).collect()).collect();
    linear(f, &format!("{name}.out_proj"), &mixed, true)
}

pub fn feed_forward(f: &Tzf, name: &str, x: &M) -> M {
    linear(f, &format!("{name}.out_proj"), &map(&linear(f, &format!("{name}.in_proj"), x, true), swoosh_l), true)
}

/// ConvolutionModule with ChunkCausalDepthwiseConv1d, the whole piece as one chunk.
pub fn conv_module(f: &Tzf, name: &str, x: &M) -> M {
    let z = linear(f, &format!("{name}.in_proj"), x, true);
    let (t, d) = (x.len(), x[0].len());
    let gated: M = z.iter().map(|r| (0..d).map(|c| r[c] / (1.0 + (-r[d + c]).exp())).collect()).collect();
    let (cd, cw) = tensor(f, &format!("{name}.depthwise_conv.causal_conv.weight"));
    let cb = values(f, &format!("{name}.depthwise_conv.causal_conv.bias"));
    let (kd, kw) = tensor(f, &format!("{name}.depthwise_conv.chunkwise_conv.weight"));
    let kb = values(f, &format!("{name}.depthwise_conv.chunkwise_conv.bias"));
    let edges = values(f, &format!("{name}.depthwise_conv.chunkwise_conv_scale"));
    let (half, kernel) = (cd[2], kd[2]);
    let left_pad = kernel / 2;
    assert_eq!(half, (kernel + 1) / 2);
    let zeros = |n: usize| vec![vec![0.0; d]; n];
    // causal: the input padded on the left only, a kernel of (kernel + 1) / 2
    let padded: M = zeros(left_pad).into_iter().chain(gated.iter().cloned()).collect();
    // the other one: the input padded on both sides, the whole kernel
    let both: M = zeros(left_pad).into_iter().chain(gated.iter().cloned()).chain(zeros(left_pad)).collect();
    let mut y = zeros(t);
    for c in 0..d {
        // the factors of the edges (`_get_chunk_scale`)
        let left = &edges[c * kernel..(c + 1) * kernel];
        let right = &edges[(d + c) * kernel..(d + c + 1) * kernel];
        let (left, right): (Vec<f64>, Vec<f64>) = if t < kernel {
            (left[..t].to_vec(), right[kernel - t..].to_vec())
        } else {
            let pad = vec![0.0; t - kernel];
            ([left, &pad[..]].concat(), [&pad[..], right].concat())
        };
        for i in 0..t {
            let causal = cb[c] + (0..half).map(|u| cw[c * half + u] * padded[i + u][c]).sum::<f64>();
            let chunk = kb[c] + (0..kernel).map(|u| kw[c * kernel + u] * both[i + u][c]).sum::<f64>();
            y[i][c] = swoosh_r(chunk * (1.0 + (left[i] + right[i])) + causal);
        }
    }
    linear(f, &format!("{name}.out_proj"), &y, true)
}

/// The sizes of one stack, read from the settings of the file.
#[derive(Clone, Copy)]
pub struct StackCfg {
    pub ds: usize,
    pub layers: usize,
    pub heads: usize,
    pub qd: usize,
    pub pd: usize,
}

pub fn stack_cfg(f: &Tzf, s: usize) -> StackCfg {
    let g = |k: &str| f.setting(&format!("{k}.{s}"), 1, 4096).unwrap();
    StackCfg { ds: g("downsampling_factor"), layers: g("num_encoder_layers"), heads: g("num_heads"), qd: g("query_head_dim"), pd: g("pos_head_dim") }
}

/// One Zipformer2EncoderLayer under the prefix `p`.
pub fn layer(f: &Tzf, p: &str, x: &M, c: StackCfg, pos_dim: usize) -> M {
    let q = |n: &str| format!("{p}.{n}");
    let w = attn_weights(f, &q("self_attn_weights"), x, c.heads, c.qd, c.pd, pos_dim);
    let mut src = sum(x, &feed_forward(f, &q("feed_forward1"), x));
    src = sum(&src, &nonlin_attn(f, &q("nonlin_attention"), &src, &w[0]));
    src = sum(&src, &self_attn(f, &q("self_attn1"), &src, &w));
    src = sum(&src, &conv_module(f, &q("conv_module1"), &src));
    src = sum(&src, &feed_forward(f, &q("feed_forward2"), &src));
    src = bypass(&values(f, &q("bypass_mid.bypass_scale")), x, &src);
    src = sum(&src, &self_attn(f, &q("self_attn2"), &src, &w));
    src = sum(&src, &conv_module(f, &q("conv_module2"), &src));
    src = sum(&src, &feed_forward(f, &q("feed_forward3"), &src));
    src = bias_norm(f, &q("norm"), &src);
    bypass(&values(f, &q("bypass.bypass_scale")), x, &src)
}

/// SimpleDownsample: the rows completed with copies of the last one to a multiple of the factor, then the weighted sum
/// (softmax of the bias) of each group.
pub fn downsample(bias: &[f64], x: &M) -> M {
    let ds = bias.len();
    let weights = softmax(bias);
    let mut padded = x.clone();
    while padded.len() % ds != 0 {
        padded.push(x[x.len() - 1].clone());
    }
    padded.chunks(ds).map(|g| (0..g[0].len()).map(|c| (0..ds).map(|k| weights[k] * g[k][c]).sum()).collect()).collect()
}

/// SimpleUpsample: every row `ds` times, cut to `t` rows.
pub fn upsample(x: &M, ds: usize, t: usize) -> M {
    x.iter().flat_map(|r| std::iter::repeat(r.clone()).take(ds)).take(t).collect()
}

/// Stack `s` of the encoder on rows of its own width.
pub fn stack(f: &Tzf, s: usize, x: &M, pos_dim: usize) -> M {
    let c = stack_cfg(f, s);
    if c.ds == 1 {
        return (0..c.layers).fold(x.clone(), |x, l| layer(f, &format!("encoder.encoders.{s}.layers.{l}"), &x, c, pos_dim));
    }
    let down = downsample(&values(f, &format!("encoder.encoders.{s}.downsample.bias")), x);
    let y = (0..c.layers).fold(down, |x, l| layer(f, &format!("encoder.encoders.{s}.encoder.layers.{l}"), &x, c, pos_dim));
    bypass(&values(f, &format!("encoder.encoders.{s}.out_combiner.bypass_scale")), x, &upsample(&y, c.ds, x.len()))
}

/// An image as PyTorch holds it: channels, then time, then frequency.
#[derive(Clone)]
struct Img {
    c: usize,
    t: usize,
    f: usize,
    v: Vec<f64>,
}

impl Img {
    fn at(&self, c: usize, t: usize, f: usize) -> f64 {
        self.v[(c * self.t + t) * self.f + f]
    }
}

/// torch.nn.Conv2d with the weights `name.weight` (`out x in / groups x kh x kw`) and `name.bias`.
fn conv2d(f: &Tzf, name: &str, x: &Img, stride: (usize, usize), pad: (usize, usize), groups: usize) -> Img {
    let (dims, w) = tensor(f, &format!("{name}.weight"));
    let b = values(f, &format!("{name}.bias"));
    let (out, per_group, kh, kw) = (dims[0], dims[1], dims[2], dims[3]);
    assert_eq!(per_group * groups, x.c, "{name}");
    let (ot, of) = ((x.t + 2 * pad.0 - kh) / stride.0 + 1, (x.f + 2 * pad.1 - kw) / stride.1 + 1);
    let mut y = Img { c: out, t: ot, f: of, v: vec![0.0; out * ot * of] };
    for o in 0..out {
        let group = o / (out / groups);
        for ti in 0..ot {
            for fi in 0..of {
                let mut acc = b[o];
                for i in 0..per_group {
                    for a in 0..kh {
                        for bb in 0..kw {
                            let (tt, ff) = ((ti * stride.0 + a) as i64 - pad.0 as i64, (fi * stride.1 + bb) as i64 - pad.1 as i64);
                            if tt >= 0 && ff >= 0 && (tt as usize) < x.t && (ff as usize) < x.f {
                                acc += w[((o * per_group + i) * kh + a) * kw + bb] * x.at(group * per_group + i, tt as usize, ff as usize);
                            }
                        }
                    }
                }
                y.v[(o * ot + ti) * of + fi] = acc;
            }
        }
    }
    y
}

fn img_map(x: &Img, g: impl Fn(f64) -> f64) -> Img {
    Img { v: x.v.iter().map(|&v| g(v)).collect(), ..x.clone() }
}

/// Conv2dSubsampling with its ConvNeXt block (features `t x 80`), without the vector of the language.
pub fn front(f: &Tzf, feats: &M) -> M {
    let x = Img { c: 1, t: feats.len(), f: feats[0].len(), v: feats.iter().flatten().copied().collect() };
    let x = img_map(&conv2d(f, "encoder_embed.conv.0", &x, (1, 1), (0, 1), 1), swoosh_r);
    let x = img_map(&conv2d(f, "encoder_embed.conv.4", &x, (2, 2), (0, 0), 1), swoosh_r);
    let x = img_map(&conv2d(f, "encoder_embed.conv.7", &x, (1, 2), (0, 0), 1), swoosh_r);
    let y = conv2d(f, "encoder_embed.convnext.depthwise_conv", &x, (1, 1), (3, 3), x.c);
    let y = img_map(&conv2d(f, "encoder_embed.convnext.pointwise_conv1", &y, (1, 1), (0, 0), 1), swoosh_l);
    let y = conv2d(f, "encoder_embed.convnext.pointwise_conv2", &y, (1, 1), (0, 0), 1);
    // (channels, time, bands) -> (time, channels * bands)
    let rows: M = (0..y.t).map(|t| (0..y.c * y.f).map(|i| y.at(i / y.f, t, i % y.f) + x.at(i / y.f, t, i % y.f)).collect()).collect();
    bias_norm(f, "encoder_embed.out_norm", &linear(f, "encoder_embed.out", &rows, true))
}

/// The whole encoder: features (`t x 80`) to its output at 25 rows a second.
pub fn encoder(f: &Tzf, feats: &M, lang: usize) -> M {
    let stacks = f.setting("n_stacks", 1, 16).unwrap();
    let pos_dim = f.setting("pos_dim", 2, 1024).unwrap();
    let dims: Vec<usize> = (0..stacks).map(|s| f.setting(&format!("encoder_dim.{s}"), 1, 4096).unwrap()).collect();
    let (ld, lv) = tensor(f, "lang_embed.weight");
    let lang_vec = &lv[lang * ld[1]..(lang + 1) * ld[1]];
    let mut x: M = front(f, feats).iter().map(|r| r.iter().zip(lang_vec).map(|(a, b)| a + b).collect()).collect();
    let mut outs: Vec<M> = Vec::new();
    for s in 0..stacks {
        // convert_num_channels: cut, or completed with zeros
        x = x.iter().map(|r| (0..dims[s]).map(|c| r.get(c).copied().unwrap_or(0.0)).collect()).collect();
        x = stack(f, s, &x, pos_dim);
        outs.push(x.clone());
    }
    // `_get_full_dim_output`: the last output, then what each earlier, wider one has beyond the width reached so far
    let mut full = outs[stacks - 1].clone();
    let mut width = dims[stacks - 1];
    for s in (0..stacks - 1).rev() {
        if dims[s] > width {
            for (row, extra) in full.iter_mut().zip(&outs[s]) {
                row.extend_from_slice(&extra[width..]);
            }
            width = dims[s];
        }
    }
    downsample(&values(f, "encoder.downsample_output.bias"), &full)
}

/// The decoder for the last `context` ids of `ctx`: Embedding, a Conv1d in groups of 4 channels over the context, ReLU.
pub fn decoder(f: &Tzf, ctx: &[u32]) -> Vec<f64> {
    let (ed, e) = tensor(f, "decoder.embedding.weight");
    let (cd, w) = tensor(f, "decoder.conv.weight");
    let (d, context) = (ed[1], cd[2]);
    let toks = &ctx[ctx.len() - context..];
    (0..d).map(|o| (0..4).flat_map(|i| (0..context).map(move |k| (i, k))).map(|(i, k)| w[(o * 4 + i) * context + k] * e[toks[k] as usize * d + (o / 4) * 4 + i]).sum::<f64>().max(0.0)).collect()
}

/// The logits of every id of the vocabulary for one row of the encoder and one history.
pub fn joiner(f: &Tzf, enc_row: &[f64], ctx: &[u32]) -> Vec<f64> {
    let e = linear(f, "joiner.encoder_proj", &vec![enc_row.to_vec()], true).remove(0);
    let d = linear(f, "joiner.decoder_proj", &vec![decoder(f, ctx)], true).remove(0);
    let h: Vec<f64> = e.iter().zip(&d).map(|(a, b)| (a + b).tanh()).collect();
    linear(f, "joiner.output_linear", &vec![h], true).remove(0)
}

// ------------------------------------------------------------------------------------------------ the filterbank

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// The lower edge, the top and the upper edge (Hz) of filter `b` of 80 between 20 and 7600 Hz, evenly spaced in mel.
pub fn filter_hz(b: usize) -> (f64, f64, f64) {
    let (lo, hi) = (mel(20.0), mel(7600.0));
    let hz = |m: f64| 700.0 * ((m / 1127.0).exp() - 1.0);
    let point = |i: usize| lo + (hi - lo) * i as f64 / 81.0;
    (hz(point(b)), hz(point(b + 1)), hz(point(b + 2)))
}

/// Frame `i` of the filterbank of `x`, with a direct Fourier sum instead of a fast transform.
pub fn fbank_frame(x: &[f32], i: usize) -> Vec<f64> {
    let n = x.len() as i64;
    let reflect = |mut s: i64| {
        while s < 0 || s >= n {
            s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
        }
        f64::from(x[s as usize])
    };
    let raw: Vec<f64> = (0..400).map(|j| reflect(160 * i as i64 - 120 + j)).collect();
    let mean = raw.iter().sum::<f64>() / 400.0;
    let flat: Vec<f64> = raw.iter().map(|v| v - mean).collect();
    let windowed: Vec<f64> = (0..400)
        .map(|j| {
            let before = if j == 0 { flat[0] } else { flat[j - 1] };
            (flat[j] - 0.97 * before) * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / 399.0).cos()).powf(0.85)
        })
        .collect();
    let power: Vec<f64> = (0..256)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, v) in windowed.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (j * k) as f64 / 512.0;
                re += v * a.cos();
                im += v * a.sin();
            }
            re * re + im * im
        })
        .collect();
    let (lo, hi) = (mel(20.0), mel(7600.0));
    let point = |p: usize| lo + (hi - lo) * p as f64 / 81.0;
    (0..80)
        .map(|b| {
            let energy: f64 = (0..256)
                .map(|k| {
                    let m = mel(k as f64 * 16000.0 / 512.0);
                    let up = (m - point(b)) / (point(b + 1) - point(b));
                    let down = (point(b + 2) - m) / (point(b + 2) - point(b + 1));
                    up.min(down).max(0.0) * power[k]
                })
                .sum();
            energy.max(f64::from(f32::EPSILON)).ln()
        })
        .collect()
}
