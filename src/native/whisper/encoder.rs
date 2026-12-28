//! Whisper audio ENCODER over a ggml `.bin` (A25 wh1; spec sections 4.2 and 5.2).
//!
//! One 30 s window: log-mel `n_mels x 3000` (planar, one row per band) -> Conv1d(n_mels, d, k 3, pad 1) + GELU ->
//! Conv1d(d, d, k 3, stride 2, pad 1) + GELU -> `+ encoder.positional_embedding` (stored in the file) -> `n_audio_layer`
//! pre-LayerNorm blocks (bidirectional attention scaled by `1/sqrt(d_head)` with NO bias on K, GELU MLP `d -> 4d -> d`)
//! -> final LayerNorm (`ln_post`). Output: `1500 x d`, straight into the decoder (no pooling, no projector).
//!
//! GELU is the TANH form (what ggml's `ggml_gelu` computes; the Voxtral path in `native/audio/encoder.rs` uses erf):
//! `GeluMode::Exact` of `vision::ops` by default, `GeluMode::GgmlF16Table` (ggml's CPU lookup table emulated) through
//! `set_gelu_mode` for the parity comparisons against whisper.cpp.
//!
//! Reuse: the layer loop, the convolution by im2col and the f32 kernels (`vision::ops::{layer_norm, attention, gelu}`)
//! follow `native/audio/encoder.rs`, COPIED here rather than shared so the Voxtral path is untouched. The matrix products
//! go through `WTensor::linear_wide` and the attention through `gemm::attention` (`vision::gemm`: weights stay in their storage type,
//! f32 activations, the result does not depend on the thread count). whisper.cpp scales Q and K each by `d_head^-1/4`; this code scales the scores by
//! `1/sqrt(d_head)`: the same value up to float rounding.
//!
//! Speed: plain f32 with the weights converted row by row (no int8 activation path). Until a69 the products used the kernels of
//! `vision::ops` (one weight row against four vectors); the numbers before and after are in docs/DECISIONS.md, D528.
#![allow(dead_code)]

use rayon::prelude::*;

use super::reader::{plant, Hparams, WTensor, WhisperBin};
use crate::native::vision::{
    gemm,
    ops::{self, GeluMode},
};

/// frames of one window (30 s at 10 ms)
pub const N_FRAMES: usize = 3000;
const EPS: f32 = 1e-5;
pub const CANCELLED: &str = "Whisper encoding cancelled";

struct Ln {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Lin {
    w: WTensor,
    b: Option<Vec<f32>>,
}

impl Lin {
    fn apply(&self, x: &[f32], n: usize, out: &mut [f32]) {
        self.w.linear_wide(self.w.rows(), self.w.cols(), x, n, self.b.as_deref(), out);
    }
    fn apply_no_bias(&self, x: &[f32], n: usize, out: &mut [f32]) {
        self.w.linear_wide(self.w.rows(), self.w.cols(), x, n, None, out);
    }
}

struct Block {
    attn_ln: Ln,
    q: Lin,
    k: Lin, // no bias in the file
    v: Lin,
    o: Lin,
    mlp_ln: Ln,
    up: Lin,
    down: Lin,
}

pub struct WhisperEncoder {
    hp: Hparams,
    conv1: Lin,
    conv2: Lin,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    ln_post: Ln,
    gelu_mode: GeluMode,
}

#[cfg(test)]
fn gelu_planted(x: &mut [f32]) -> bool {
    if plant() == 5 {
        // planted: the erf GELU of the Voxtral path instead of the tanh one
        use crate::native::audio::encoder::gelu_erf;
        x.par_chunks_mut(4096).for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
        return true;
    }
    false
}
#[cfg(not(test))]
#[inline(always)]
fn gelu_planted(_x: &mut [f32]) -> bool {
    false
}

impl WhisperEncoder {
    pub fn new(bin: &WhisperBin) -> Result<Self, String> {
        let hp = bin.hp.clone();
        if hp.n_audio_ctx != N_FRAMES / 2 {
            return Err(format!("the Whisper encoder needs an audio context of {} positions, the model has {}", N_FRAMES / 2, hp.n_audio_ctx));
        }
        let d = hp.n_audio_state;
        let ln = |name: &str| -> Result<Ln, String> { Ok(Ln { w: bin.tensor(&format!("{name}.weight"))?.to_f32(), b: bin.tensor(&format!("{name}.bias"))?.to_f32() }) };
        let lin = |name: &str, bias: bool| -> Result<Lin, String> {
            let w = bin.tensor(&format!("{name}.weight"))?.clone();
            let b = if bias { Some(bin.tensor(&format!("{name}.bias"))?.to_f32()) } else { None };
            Ok(Lin { w, b })
        };
        let conv1 = lin("encoder.conv1", true)?;
        let conv2 = lin("encoder.conv2", true)?;
        // the kernels are [3, C, D]: they are read as D x 3C matrices
        if conv1.w.dims != [3, hp.n_mels, d] || conv2.w.dims != [3, d, d] {
            return Err("unexpected convolution shapes in the Whisper model".into());
        }
        let pos = bin.tensor("encoder.positional_embedding")?.to_f32();
        if pos.len() != d * hp.n_audio_ctx {
            return Err("unexpected positional embedding size in the Whisper model".into());
        }
        let mut blocks = Vec::with_capacity(hp.n_audio_layer);
        for i in 0..hp.n_audio_layer {
            let p = format!("encoder.blocks.{i}");
            blocks.push(Block {
                attn_ln: ln(&format!("{p}.attn_ln"))?,
                q: lin(&format!("{p}.attn.query"), true)?,
                k: lin(&format!("{p}.attn.key"), false)?,
                v: lin(&format!("{p}.attn.value"), true)?,
                o: lin(&format!("{p}.attn.out"), true)?,
                mlp_ln: ln(&format!("{p}.mlp_ln"))?,
                up: lin(&format!("{p}.mlp.0"), true)?,
                down: lin(&format!("{p}.mlp.2"), true)?,
            });
        }
        let ln_post = ln("encoder.ln_post")?;
        Ok(WhisperEncoder { hp, conv1, conv2, pos, blocks, ln_post, gelu_mode: GeluMode::Exact })
    }

    /// `GeluMode::Exact` (the default) or the emulation of ggml's f16 lookup table (parity diagnostics).
    pub fn set_gelu_mode(&mut self, mode: GeluMode) {
        self.gelu_mode = mode;
    }

    /// Encodes one window: `mel` is `n_mels x 3000` (row per band) -> `n_audio_ctx x n_audio_state`. A mel of the wrong
    /// size, or non-finite output, gives an EMPTY vector (use `encode_with` for the reason).
    pub fn encode(&self, mel: &[f32]) -> Vec<f32> {
        self.encode_with(mel, &|| false).unwrap_or_default()
    }

    fn gelu(&self, x: &mut [f32]) {
        if gelu_planted(x) {
            return;
        }
        ops::gelu(x, self.gelu_mode);
    }

    /// 1D convolution, kernel 3, padding 1: `x` is planar (`channels x len`), the result `out_len x out_c` (time-major).
    fn conv(&self, l: &Lin, x: &[f32], channels: usize, len: usize, stride: usize, out_c: usize) -> (Vec<f32>, usize) {
        let out_len = (len - 1) / stride + 1; // (len + 2 - 3) / stride + 1
        let k = channels * 3;
        let mut cols = vec![0f32; out_len * k];
        cols.par_chunks_mut(k).enumerate().for_each(|(t, col)| {
            for c in 0..channels {
                for j in 0..3 {
                    let pos = (t * stride + j).wrapping_sub(1);
                    let v = if pos < len { x[c * len + pos] } else { 0.0 };
                    // the file's kernel [3, C, D] has the kernel position fastest: column c * 3 + j
                    let at = if plant() == 9 { j * channels + c } else { c * 3 + j };
                    col[at] = v;
                }
            }
        });
        let mut out = vec![0f32; out_len * out_c];
        l.w.linear_wide(out_c, k, &cols, out_len, l.b.as_deref(), &mut out);
        (out, out_len)
    }

    /// Like `encode`, with a cancellation check between layers and the reason of a failure.
    pub fn encode_with(&self, mel: &[f32], cancel: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let hp = &self.hp;
        let (m, d) = (hp.n_mels, hp.n_audio_state);
        if mel.len() != m * N_FRAMES {
            return Err(format!("mel window with {} values; expected {m} bands x {N_FRAMES} frames", mel.len()));
        }
        let norm = |x: &[f32], l: &Ln, out: &mut [f32]| ops::layer_norm(x, d, &l.w, &l.b, EPS, out);

        // convolution stem
        let (mut h, len1) = self.conv(&self.conv1, mel, m, N_FRAMES, 1, d);
        self.gelu(&mut h);
        let mut planar = vec![0f32; d * len1];
        planar.par_chunks_mut(len1).enumerate().for_each(|(c, row)| {
            for (t, v) in row.iter_mut().enumerate() {
                *v = h[t * d + c];
            }
        });
        let (mut x, np) = self.conv(&self.conv2, &planar, d, len1, 2, d);
        drop((h, planar));
        self.gelu(&mut x);
        debug_assert_eq!(np, hp.n_audio_ctx);

        if plant() != 8 {
            for (a, b) in x.iter_mut().zip(&self.pos) {
                *a += *b;
            }
        }

        let head = d / hp.n_audio_head;
        let scale = if plant() == 7 { 1.0 / head as f32 } else { 1.0 / (head as f32).sqrt() };
        let mut normed = vec![0f32; np * d];
        let mut q = vec![0f32; np * d];
        let mut k = vec![0f32; np * d];
        let mut v = vec![0f32; np * d];
        let mut att = vec![0f32; np * d];
        let mut out = vec![0f32; np * d];
        let mut up = vec![0f32; np * 4 * d];
        for l in &self.blocks {
            if cancel() {
                return Err(CANCELLED.into());
            }
            norm(&x, &l.attn_ln, &mut normed);
            l.q.apply(&normed, np, &mut q);
            l.k.apply(&normed, np, &mut k);
            if plant() == 6 {
                // planted: the bias of V is dropped
                l.v.apply_no_bias(&normed, np, &mut v);
            } else {
                l.v.apply(&normed, np, &mut v);
            }
            gemm::attention(&q, &k, &v, np, hp.n_audio_head, head, scale, &mut att);
            l.o.apply(&att, np, &mut out);
            x.iter_mut().zip(&out).for_each(|(a, b)| *a += *b);
            norm(&x, &l.mlp_ln, &mut normed);
            l.up.apply(&normed, np, &mut up);
            self.gelu(&mut up);
            l.down.apply(&up, np, &mut out);
            x.iter_mut().zip(&out).for_each(|(a, b)| *a += *b);
        }
        if cancel() {
            return Err(CANCELLED.into());
        }
        norm(&x, &self.ln_post, &mut normed);
        if normed.iter().any(|v| !v.is_finite()) {
            return Err("the Whisper encoder produced non-finite values".into());
        }
        Ok(normed)
    }
}

#[cfg(test)]
mod tests {
    use super::super::reader::synth::*;
    use super::super::reader::WhisperBin;
    use super::*;

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn model(ft: i32, seed: u64) -> WhisperBin {
        WhisperBin::from_bytes(&synth_bin(small_hp(ft), seed)).unwrap()
    }

    fn mel_for(m: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..m * N_FRAMES).map(|_| rng.unit()).collect()
    }

    // ---- an independent, naive f64 encoder written straight from the spec ----

    fn r_gelu(x: f64) -> f64 {
        0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x)).tanh())
    }

    fn r_ln(x: &[f64], d: usize, w: &[f32], b: &[f32]) -> Vec<f64> {
        let mut out = vec![0f64; x.len()];
        for (xr, or) in x.chunks(d).zip(out.chunks_mut(d)) {
            let mean = xr.iter().sum::<f64>() / d as f64;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..d {
                or[i] = (xr[i] - mean) * inv * w[i] as f64 + b[i] as f64;
            }
        }
        out
    }

    /// `out[t][o] = sum_i W[o][i] x[t][i] + bias[o]` (W is rows x cols in storage order)
    fn r_lin(w: &WTensor, x: &[f64], n: usize, bias: Option<&[f32]>) -> Vec<f64> {
        let (rows, cols) = (w.rows(), w.cols());
        let wf: Vec<f64> = w.to_f32().iter().map(|&v| v as f64).collect();
        let mut out = vec![0f64; n * rows];
        for t in 0..n {
            for o in 0..rows {
                let mut s = bias.map_or(0.0, |b| b[o] as f64);
                for i in 0..cols {
                    s += wf[o * cols + i] * x[t * cols + i];
                }
                out[t * rows + o] = s;
            }
        }
        out
    }

    fn r_conv(w: &WTensor, b: &[f32], x: &[f64], c: usize, len: usize, stride: usize, d: usize) -> (Vec<f64>, usize) {
        let out_len = (len - 1) / stride + 1;
        let wf = w.to_f32();
        let mut out = vec![0f64; out_len * d];
        for t in 0..out_len {
            for o in 0..d {
                let mut s = b[o] as f64;
                for ch in 0..c {
                    for j in 0..3 {
                        let pos = (t * stride + j) as isize - 1;
                        if pos >= 0 && (pos as usize) < len {
                            s += wf[o * 3 * c + ch * 3 + j] as f64 * x[ch * len + pos as usize];
                        }
                    }
                }
                out[t * d + o] = s;
            }
        }
        (out, out_len)
    }

    fn ref_encode(bin: &WhisperBin, mel: &[f32]) -> Vec<f64> {
        let hp = &bin.hp;
        let (m, d, nh) = (hp.n_mels, hp.n_audio_state, hp.n_audio_head);
        let t = |n: &str| bin.tensor(n).unwrap();
        let v32 = |n: &str| bin.tensor(n).unwrap().to_f32();
        let melf: Vec<f64> = mel.iter().map(|&v| v as f64).collect();
        let (mut h, len1) = r_conv(t("encoder.conv1.weight"), &v32("encoder.conv1.bias"), &melf, m, N_FRAMES, 1, d);
        h.iter_mut().for_each(|v| *v = r_gelu(*v));
        let mut planar = vec![0f64; d * len1];
        for c in 0..d {
            for tt in 0..len1 {
                planar[c * len1 + tt] = h[tt * d + c];
            }
        }
        let (mut x, np) = r_conv(t("encoder.conv2.weight"), &v32("encoder.conv2.bias"), &planar, d, len1, 2, d);
        x.iter_mut().for_each(|v| *v = r_gelu(*v));
        let pos = v32("encoder.positional_embedding");
        for (a, b) in x.iter_mut().zip(&pos) {
            *a += *b as f64;
        }
        let hd = d / nh;
        for i in 0..hp.n_audio_layer {
            let p = format!("encoder.blocks.{i}");
            let y = r_ln(&x, d, &v32(&format!("{p}.attn_ln.weight")), &v32(&format!("{p}.attn_ln.bias")));
            let q = r_lin(t(&format!("{p}.attn.query.weight")), &y, np, Some(&v32(&format!("{p}.attn.query.bias"))));
            let k = r_lin(t(&format!("{p}.attn.key.weight")), &y, np, None);
            let v = r_lin(t(&format!("{p}.attn.value.weight")), &y, np, Some(&v32(&format!("{p}.attn.value.bias"))));
            let mut ctx = vec![0f64; np * d];
            for hh in 0..nh {
                for a in 0..np {
                    let mut sc = vec![0f64; np];
                    for b in 0..np {
                        sc[b] = (0..hd).map(|e| q[a * d + hh * hd + e] * k[b * d + hh * hd + e]).sum::<f64>() / (hd as f64).sqrt();
                    }
                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let mut z = 0.0;
                    for s in sc.iter_mut() {
                        *s = (*s - mx).exp();
                        z += *s;
                    }
                    for e in 0..hd {
                        ctx[a * d + hh * hd + e] = (0..np).map(|b| sc[b] * v[b * d + hh * hd + e]).sum::<f64>() / z;
                    }
                }
            }
            let o = r_lin(t(&format!("{p}.attn.out.weight")), &ctx, np, Some(&v32(&format!("{p}.attn.out.bias"))));
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += *b);
            let y = r_ln(&x, d, &v32(&format!("{p}.mlp_ln.weight")), &v32(&format!("{p}.mlp_ln.bias")));
            let mut up = r_lin(t(&format!("{p}.mlp.0.weight")), &y, np, Some(&v32(&format!("{p}.mlp.0.bias"))));
            up.iter_mut().for_each(|v| *v = r_gelu(*v));
            let dn = r_lin(t(&format!("{p}.mlp.2.weight")), &up, np, Some(&v32(&format!("{p}.mlp.2.bias"))));
            x.iter_mut().zip(&dn).for_each(|(a, b)| *a += *b);
        }
        r_ln(&x, d, &v32("encoder.ln_post.weight"), &v32("encoder.ln_post.bias"))
    }

    fn max_diff(a: &[f32], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn encoder_matches_the_f64_reference() {
        // F32, F16 and Q5_0 matrices (convolution kernels F32 / F16 / F16)
        for ft in [0, 1, 8] {
            let bin = model(ft, 21 + ft as u64);
            let enc = WhisperEncoder::new(&bin).unwrap();
            let mel = mel_for(bin.hp.n_mels, 5);
            let got = enc.encode(&mel);
            assert_eq!(got.len(), 1500 * bin.hp.n_audio_state);
            let want = ref_encode(&bin, &mel);
            let dmax = max_diff(&got, &want);
            assert!(dmax < 1.5e-4, "ftype {ft}: max abs difference {dmax}");
            // the output is a LayerNorm output: it must not be trivial
            let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
            assert!(rms > 0.02, "rms {rms}"); // the synthetic LayerNorm weights are small: only a trivial (all-zero) output must fail
        }
    }

    #[test]
    fn gelu_is_the_tanh_form() {
        let bin = model(1, 1);
        let enc = WhisperEncoder::new(&bin).unwrap();
        // |tanh GELU - erf GELU| peaks near 4.7e-4 around |x| = 2: the tolerance (2e-5) tells them apart
        let xs: Vec<f32> = (-60..=60).map(|i| i as f32 * 0.1).collect();
        let mut y = xs.clone();
        enc.gelu(&mut y);
        for (x, g) in xs.iter().zip(&y) {
            let want = r_gelu(*x as f64);
            assert!((*g as f64 - want).abs() < 2e-5, "gelu({x}) = {g}, tanh form {want}");
        }
    }

    #[test]
    fn ggml_table_gelu_mode_stays_close() {
        let bin = model(1, 2);
        let mut enc = WhisperEncoder::new(&bin).unwrap();
        let mel = mel_for(bin.hp.n_mels, 6);
        let a = enc.encode(&mel);
        enc.set_gelu_mode(GeluMode::GgmlF16Table);
        let b = enc.encode(&mel);
        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(d > 0.0 && d < 0.05, "table GELU differs by {d}");
    }

    #[test]
    fn encoder_is_independent_of_the_thread_count() {
        let bin = model(8, 4);
        let enc = WhisperEncoder::new(&bin).unwrap();
        let mel = mel_for(bin.hp.n_mels, 8);
        let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| bits(&enc.encode(&mel)));
        assert_eq!(run(1), run(3));
    }

    #[test]
    fn rejects_bad_input_and_models() {
        let bin = model(1, 3);
        let enc = WhisperEncoder::new(&bin).unwrap();
        assert!(enc.encode_with(&vec![0.0; 5], &|| false).is_err());
        assert!(enc.encode(&vec![0.0; 5]).is_empty());
        // cancellation is honoured
        assert_eq!(enc.encode_with(&mel_for(8, 1), &|| true).unwrap_err(), CANCELLED);
        // a model whose audio context is not 1500 cannot run the encoder
        let mut hp = small_hp(1);
        hp.n_audio_ctx = 1000;
        let b2 = WhisperBin::from_bytes(&synth_bin(hp, 3)).unwrap();
        assert!(WhisperEncoder::new(&b2).is_err());
        // non-finite weights give an error, not a panic
        let mut mel = mel_for(8, 2);
        mel[10] = f32::NAN;
        assert!(enc.encode_with(&mel, &|| false).is_err());
    }

    #[test]
    fn the_input_matters() {
        // two different windows give different encodings (a dead path would not)
        let bin = model(1, 9);
        let enc = WhisperEncoder::new(&bin).unwrap();
        let a = enc.encode(&mel_for(8, 1));
        let b = enc.encode(&mel_for(8, 2));
        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(d > 0.1, "{d}");
    }
}
