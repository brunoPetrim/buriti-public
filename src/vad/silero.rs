//! The Silero VAD network (16 kHz branch, v5 and v6: the same shapes) in plain Rust, read from the ggml `.bin` file published for
//! whisper.cpp (`ggml-org/whisper-vad`).
//!
//! The architecture is the one Silero publishes in `src/silero_vad/tinygrad_model.py`: a window of 512 samples with the 64 samples before
//! it in front, 64 reflected samples after it; a convolution with a stored Fourier basis (256 wide, step 128: 4 frames of 129 bins) and the
//! magnitude; four convolutions of width 3 (steps 1, 2, 2, 1) with ReLU, which leave one vector of 128; an LSTM cell of 128; ReLU, one
//! linear output and a sigmoid. The context and the LSTM state go from window to window.
//! NOTE: whisper.cpp's own port has no context (it reflects 64 samples on BOTH sides of the 512), so its scores are expected to differ a
//! little from these; this file follows Silero.
//!
//! File: magic `ggml`, a type string, three version numbers, window, context, the encoder, LSTM and output sizes, then 15 tensors
//! (`n_dims, name_len, type`, extents innermost first, name, payload; type 0 = f32, 1 = f16). Everything is checked: a malformed file
//! is an error, never a panic.

use std::{collections::HashMap, path::Path};

use super::{plant_vad, FRAME};

const MAGIC: i32 = 0x6767_6d6c;
const KIND: &[u8] = b"silero-16k";
const CONTEXT: usize = 64;
const FFT: usize = 256;
const HOP: usize = 128;
const BINS: usize = 129;
const HIDDEN: usize = 128;
/// (channels in, channels out, step) of the encoder
const ENCODER: [(usize, usize, usize); 4] = [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)];
/// Far above the real file (0.9 MB); nothing larger is read into memory.
const MAX_FILE: u64 = 4 << 20;

/// A tensor of the file: extents outermost first (as PyTorch writes them) and the values.
pub(super) type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("the file ends too early")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn int(&mut self) -> Result<i32, String> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    /// a count or an extent: never negative, never large
    fn size(&mut self) -> Result<usize, String> {
        usize::try_from(self.int()?).ok().filter(|&n| n <= 65_536).ok_or_else(|| "a size in the file is out of range".to_string())
    }
}

/// The tensors every file must have, with their extents (outermost first).
pub(super) fn expected() -> Vec<(String, Vec<usize>)> {
    let mut v = Vec::new();
    for (i, (cin, cout, _)) in ENCODER.iter().enumerate() {
        v.push((format!("_model.encoder.{i}.reparam_conv.weight"), vec![*cout, *cin, 3]));
        v.push((format!("_model.encoder.{i}.reparam_conv.bias"), vec![*cout]));
    }
    v.push(("_model.decoder.rnn.weight_ih".into(), vec![4 * HIDDEN, HIDDEN]));
    v.push(("_model.decoder.rnn.weight_hh".into(), vec![4 * HIDDEN, HIDDEN]));
    v.push(("_model.decoder.rnn.bias_ih".into(), vec![4 * HIDDEN]));
    v.push(("_model.decoder.rnn.bias_hh".into(), vec![4 * HIDDEN]));
    v.push(("_model.decoder.decoder.2.weight".into(), vec![HIDDEN]));
    v.push(("_model.decoder.decoder.2.bias".into(), vec![]));
    v.push(("_model.stft.forward_basis_buffer".into(), vec![2 * BINS, 1, FFT]));
    v
}

/// The numbers of the header after the version: window, context, layers, (in, out, width) of each, LSTM in and hidden, output in and out.
pub(super) fn header_sizes() -> Vec<usize> {
    let mut v = vec![FRAME, CONTEXT, ENCODER.len()];
    for (cin, cout, _) in ENCODER {
        v.extend([cin, cout, 3]);
    }
    v.extend([HIDDEN, HIDDEN, HIDDEN, 1]);
    v
}

pub(super) fn read_tensors(bytes: &[u8]) -> Result<Tensors, String> {
    let mut r = Reader { b: bytes, at: 0 };
    if r.int()? != MAGIC {
        return Err("not a ggml file".into());
    }
    let n = r.size()?;
    if r.take(n)? != KIND {
        return Err("not a Silero 16 kHz voice detection file".into());
    }
    let major = r.int()?;
    let _minor_and_patch = (r.int()?, r.int()?);
    if !(5..=6).contains(&major) {
        return Err(format!("Silero version {major} is not known"));
    }
    for want in header_sizes() {
        if r.size()? != want {
            return Err("the sizes of the network are not the known ones".into());
        }
    }
    let names = expected();
    let mut out = Tensors::new();
    while r.at < bytes.len() && !(plant_vad(7) && out.len() == names.len()) {
        let (dims, name_len, kind) = (r.size()?, r.size()?, r.int()?);
        if dims > 4 || name_len > 128 {
            return Err("a tensor header is not valid".into());
        }
        let mut shape = Vec::with_capacity(dims);
        for _ in 0..dims {
            shape.push(r.size()?);
        }
        shape.reverse();
        let name = std::str::from_utf8(r.take(name_len)?).map_err(|_| "a tensor name is not text")?.to_string();
        if !names.iter().any(|(n, s)| *n == name && *s == shape) {
            return Err(format!("unexpected tensor {} {shape:?}", name.chars().take(60).collect::<String>()));
        }
        // the shape is one of the known ones: no overflow
        let count: usize = shape.iter().product();
        let data: Vec<f32> = match kind {
            0 => r.take(count * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            1 => r.take(count * 2)?.chunks_exact(2).map(|c| crate::native::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            k => return Err(format!("tensor type {k} is not known")),
        };
        if data.iter().any(|v| !v.is_finite()) {
            return Err(format!("tensor {name} has a value that is not a number"));
        }
        if out.insert(name, (shape, data)).is_some() {
            return Err("a tensor is repeated".into());
        }
    }
    if out.len() != names.len() {
        return Err("a tensor is missing".into());
    }
    Ok(out)
}

/// Sum of products in 8 lanes (the compiler makes SIMD of it; the order, and so the result, is the same on every machine).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Convolution of width 3 with one zero on each side, then ReLU. Data are `time x channels`.
struct Conv {
    /// `out x 3 x in`
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    step: usize,
}

impl Conv {
    fn new(w: &[f32], b: &[f32], cin: usize, cout: usize, step: usize) -> Conv {
        // the file has `out x in x 3`
        let mut t = vec![0f32; w.len()];
        for o in 0..cout {
            for c in 0..cin {
                for k in 0..3 {
                    t[(o * 3 + k) * cin + c] = w[(o * cin + c) * 3 + k];
                }
            }
        }
        Conv { w: t, b: b.to_vec(), cin, cout, step }
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let frames = x.len() / self.cin;
        let n = (frames - 1) / self.step + 1;
        let mut out = Vec::with_capacity(n * self.cout);
        for t in 0..n {
            for o in 0..self.cout {
                let mut sum = self.b[o];
                for k in 0..3 {
                    // position in the padded signal, whose first and last frames are zeros
                    let p = t * self.step + k;
                    if (1..=frames).contains(&p) {
                        sum += dot(&self.w[(o * 3 + k) * self.cin..][..self.cin], &x[(p - 1) * self.cin..][..self.cin]);
                    }
                }
                out.push(sum.max(0.0));
            }
        }
        out
    }
}

/// What goes from one window to the next.
struct State {
    context: [f32; CONTEXT],
    h: [f32; HIDDEN],
    c: [f32; HIDDEN],
}

/// The network. Read-only after loading.
pub struct Vad {
    /// `258 x 256`: 129 cosines, then 129 sines
    basis: Vec<f32>,
    encoder: Vec<Conv>,
    /// `512 x 128` each; the four gates in the order input, forget, cell, output
    ih: Vec<f32>,
    hh: Vec<f32>,
    /// the two biases added
    bias: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
}

impl Vad {
    pub fn open(path: &Path) -> Result<Vad, String> {
        let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
        if size > MAX_FILE {
            return Err("the file is too large".into());
        }
        Vad::parse(&std::fs::read(path).map_err(|e| e.to_string())?)
    }

    pub fn parse(bytes: &[u8]) -> Result<Vad, String> {
        let mut t = read_tensors(bytes)?;
        // `read_tensors` checked that every name is there with its shape
        let mut get = |n: &str| t.remove(n).map(|(_, d)| d).ok_or_else(|| format!("tensor {n} is missing"));
        let mut encoder = Vec::with_capacity(ENCODER.len());
        for (i, (cin, cout, step)) in ENCODER.into_iter().enumerate() {
            let w = get(&format!("_model.encoder.{i}.reparam_conv.weight"))?;
            let b = get(&format!("_model.encoder.{i}.reparam_conv.bias"))?;
            encoder.push(Conv::new(&w, &b, cin, cout, step));
        }
        let (bi, bh) = (get("_model.decoder.rnn.bias_ih")?, get("_model.decoder.rnn.bias_hh")?);
        Ok(Vad {
            basis: get("_model.stft.forward_basis_buffer")?,
            encoder,
            ih: get("_model.decoder.rnn.weight_ih")?,
            hh: get("_model.decoder.rnn.weight_hh")?,
            bias: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: get("_model.decoder.decoder.2.weight")?,
            out_b: get("_model.decoder.decoder.2.bias")?[0],
        })
    }

    /// The speech probability of one window.
    fn step(&self, window: &[f32; FRAME], st: &mut State) -> f32 {
        const LEN: usize = CONTEXT + FRAME;
        let mut x = [0f32; LEN + 64];
        x[..CONTEXT].copy_from_slice(&st.context);
        x[CONTEXT..LEN].copy_from_slice(window);
        for i in 0..64 {
            // a reflection does not repeat the last sample
            x[LEN + i] = x[LEN - if plant_vad(1) { 1 } else { 2 } - i];
        }
        if !plant_vad(2) {
            st.context.copy_from_slice(&window[FRAME - CONTEXT..]);
        }
        let frames = (x.len() - FFT) / HOP + 1;
        let mut y = Vec::with_capacity(frames * BINS);
        for f in 0..frames {
            let s = &x[f * HOP..f * HOP + FFT];
            for k in 0..BINS {
                let re = dot(&self.basis[k * FFT..][..FFT], s);
                let im = dot(&self.basis[(BINS + k) * FFT..][..FFT], s);
                let power = re * re + im * im;
                y.push(if plant_vad(5) { power } else { power.sqrt() });
            }
        }
        for c in &self.encoder {
            y = c.run(&y);
        }
        // the steps leave exactly one frame of 128
        if plant_vad(3) {
            (st.h, st.c) = ([0.0; HIDDEN], [0.0; HIDDEN]);
        }
        let gate = |g: usize, j: usize| {
            let r = g * HIDDEN + j;
            dot(&self.ih[r * HIDDEN..][..HIDDEN], &y) + dot(&self.hh[r * HIDDEN..][..HIDDEN], &st.h) + self.bias[r]
        };
        let (gi, gf) = if plant_vad(4) { (1, 0) } else { (0, 1) };
        let mut h = [0f32; HIDDEN];
        let mut c = [0f32; HIDDEN];
        for j in 0..HIDDEN {
            c[j] = sigmoid(gate(gf, j)) * st.c[j] + sigmoid(gate(gi, j)) * gate(2, j).tanh();
            h[j] = sigmoid(gate(3, j)) * c[j].tanh();
        }
        (st.h, st.c) = (h, c);
        let up = if plant_vad(6) { h } else { h.map(|v| v.max(0.0)) };
        sigmoid(dot(&self.out_w, &up) + self.out_b)
    }

    /// One probability per window of 512 samples (the last one completed with zeros); `None` = cancelled.
    pub fn scores(&self, samples: &[f32], cancel: &dyn Fn() -> bool) -> Option<Vec<f32>> {
        let mut st = State { context: [0.0; CONTEXT], h: [0.0; HIDDEN], c: [0.0; HIDDEN] };
        let mut out = Vec::with_capacity(samples.len().div_ceil(FRAME));
        for (i, chunk) in samples.chunks(FRAME).enumerate() {
            if i % 64 == 0 && cancel() {
                return None;
            }
            let mut window = [0f32; FRAME];
            window[..chunk.len()].copy_from_slice(chunk);
            out.push(self.step(&window, &mut st));
        }
        Some(out)
    }
}
