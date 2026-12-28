//! Reader of the whisper.cpp ggml `.bin` container (NOT a GGUF) and its weight tensors (A25 wh1; spec
//! `docs/specs/Whisper-in-Rust.md`, section 3).
//!
//! Layout (little endian, no alignment padding anywhere): magic `0x67676d6c`; eleven `i32` hyperparameters
//! (`n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer, n_text_ctx, n_text_state, n_text_head,
//! n_text_layer, n_mels, ftype`); `n_mel`, `n_fft` and `n_mel * n_fft` f32 mel filters; the vocabulary
//! (`n` entries of `u32 len` + raw bytes); then tensor records until the end of the file
//! (`n_dims, name_len, ttype`, `n_dims` extents innermost first, the name, the payload).
//!
//! Decisions:
//! * The file is read sequentially (no mmap, no `unsafe`) and every tensor owns its payload in an
//!   `Arc<Vec<u8>>`: resident memory is about the file size (turbo q5_0: about 574 MB). Cheap to clone, simple to
//!   keep alive from the encoder and the decoder. An mmap-backed variant is a possible later step (the
//!   contract keeps `data` public, so the change would touch the two consumers).
//! * `Hparams.ftype` holds `ftype % 1000` (the quantisation version `qntvr` is dropped, as whisper.cpp does).
//! * Every number from the file is checked before it is used for an allocation or an index: a malformed
//!   file gives an `Err`, never a panic and never an absurd allocation (a payload is only allocated after
//!   checking that the file still holds that many bytes).
//! * Like whisper.cpp, the reader refuses unknown tensor names, wrong shapes, duplicates and missing
//!   tensors: the expected list is `expected()` (spec section 3.2). The positional embeddings and the
//!   vectors are F32 in real files; F16 is accepted too (converted by `to_f32`).
#![allow(dead_code)]

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::native::{
    gguf::Dtype,
    quant::dequant_row,
    vision::{gemm, ops},
};

/// `0x67676d6c`, "ggml" as a number.
pub const GGML_MAGIC: i32 = 0x6767_6d6c;
/// The number of FFT bins of the mel filters (`1 + 400 / 2`).
pub const N_FFT_BINS: usize = 201;

/// Planted defects of the tests of this file (`BURITI_PLANT_A25_WHISPER`, wh1 owns 1 to 9; 0 in production).
#[cfg(test)]
pub(crate) fn plant() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A25_WHISPER").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant() -> u32 {
    0
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hparams {
    pub n_vocab: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
    pub n_mels: usize,
    /// the file type without the quantisation version (`raw % 1000`): 0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 7 Q8_0, 8 Q5_0, 9 Q5_1
    pub ftype: i32,
}

/// The tensor storage types a whisper.cpp quantiser can emit (ggml type ids 0, 1, 2, 3, 6, 7, 8).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WKind {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}

impl WKind {
    /// ggml type id of the tensor record (`ttype`).
    pub fn from_ggml(id: i32) -> Option<WKind> {
        Some(match id {
            0 => WKind::F32,
            1 => WKind::F16,
            2 => WKind::Q4_0,
            3 => WKind::Q4_1,
            6 => WKind::Q5_0,
            7 => WKind::Q5_1,
            8 => WKind::Q8_0,
            _ => return None,
        })
    }
    pub fn ggml_id(self) -> i32 {
        match self {
            WKind::F32 => 0,
            WKind::F16 => 1,
            WKind::Q4_0 => 2,
            WKind::Q4_1 => 3,
            WKind::Q5_0 => 6,
            WKind::Q5_1 => 7,
            WKind::Q8_0 => 8,
        }
    }
    /// The engine's `Dtype` with the same block layout.
    pub fn dtype(self) -> Dtype {
        match self {
            WKind::F32 => Dtype::F32,
            WKind::F16 => Dtype::F16,
            WKind::Q4_0 => Dtype::Q4_0,
            WKind::Q4_1 => Dtype::Q4_1,
            WKind::Q5_0 => Dtype::Q5_0,
            WKind::Q5_1 => Dtype::Q5_1,
            WKind::Q8_0 => Dtype::Q8_0,
        }
    }
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        self.dtype().block()
    }
    pub fn is_quantized(self) -> bool {
        !matches!(self, WKind::F32 | WKind::F16)
    }
}

/// One tensor of the file. `dims` is the ggml order as stored (`dims[0]` is the contiguous axis: for a matrix
/// the INPUT size, so `cols() == dims[0]` and `rows() == dims[1..].product()`). A quantised tensor is a row-major
/// array of blocks along `dims[0]`.
#[derive(Debug, Clone)]
pub struct WTensor {
    pub dims: Vec<usize>,
    pub kind: WKind,
    /// the payload of the record exactly as stored (`nelements / block * type_size` bytes)
    pub data: Arc<Vec<u8>>,
}

impl WTensor {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }
    /// the contiguous axis (the input size of a matrix)
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(0)
    }
    pub fn rows(&self) -> usize {
        let c = self.cols();
        if c == 0 {
            0
        } else {
            self.n_elements() / c
        }
    }

    /// All the values as f32 (dequantised, in storage order).
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.n_elements()];
        dequant_row(self.kind.dtype(), &self.data, &mut out);
        out
    }

    /// `out = W * x` for ONE vector; `W` is `rows() x cols()`.
    pub fn matmul_row(&self, x: &[f32], out: &mut [f32]) {
        self.linear_shaped(self.rows(), self.cols(), x, 1, None, out);
    }

    /// `out[t] = W * x[t]` for `n` vectors (row-major, `n x cols()` in, `n x rows()` out). Bit-identical to `n` calls of
    /// `matmul_row`: the value of every output depends only on its weight row and its vector (the kernel sums each
    /// product in a fixed order whatever the grouping of the vectors, `ops::linear`).
    pub fn matmul_batch(&self, x: &[f32], n: usize, out: &mut [f32]) {
        self.linear_shaped(self.rows(), self.cols(), x, n, None, out);
        if plant() == 4 && n >= 2 {
            // planted: the last vector is computed with another summation order
            let (rows, cols) = (self.rows(), self.cols());
            let rb = cols / self.kind.block().0 * self.kind.block().1;
            let t = n - 1;
            for o in 0..rows {
                out[t * rows + o] = crate::native::quant::dot_row(self.kind.dtype(), &self.data[o * rb..(o + 1) * rb], &x[t * cols..(t + 1) * cols]);
            }
        }
    }

    /// `linear_shaped` for MANY vectors (the 1500 of an audio window): the blocked product of `vision::gemm`, about twice as fast (a69). Its sums run in
    /// another order, so the last bits differ from `matmul_row`: only for products that are never repeated one vector at a time.
    pub fn linear_wide(&self, rows: usize, cols: usize, x: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (be, bb) = self.kind.block();
        assert!(rows * cols == self.n_elements() && cols % be == 0, "tensor shape does not fit the requested matrix");
        let (dt, rb) = (self.kind.dtype(), cols / be * bb);
        gemm::linear(rows, cols, |o, row| ops::row_f32(dt, &self.data[o * rb..(o + 1) * rb], row), x, n, bias, out)
    }

    /// The general entry: the tensor read as a `rows x cols` matrix (`rows * cols == n_elements()`, `cols` a multiple
    /// of the block size) with an optional bias per row. The encoder reads a convolution kernel `[3, C, D]` as a
    /// `D x 3C` matrix this way. For one vector the rows are split in chunks across the rayon pool (the result of a row
    /// does not depend on the chunking).
    pub fn linear_shaped(&self, rows: usize, cols: usize, x: &[f32], n: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (be, bb) = self.kind.block();
        assert!(rows * cols == self.n_elements() && cols % be == 0, "tensor shape does not fit the requested matrix");
        assert!(x.len() == n * cols && out.len() == n * rows, "activation or output size mismatch");
        assert!(bias.map_or(true, |b| b.len() == rows), "bias size mismatch");
        let dt = self.kind.dtype();
        const CH: usize = 128;
        if n == 1 && rows > CH && rows * cols >= 1 << 18 {
            let rb = cols / be * bb;
            out.par_chunks_mut(CH).enumerate().for_each(|(ci, oc)| {
                let r0 = ci * CH;
                let rn = oc.len();
                ops::linear(&self.data[r0 * rb..(r0 + rn) * rb], dt, rn, cols, x, 1, bias.map(|b| &b[r0..r0 + rn]), oc);
            });
        } else {
            ops::linear(&self.data, dt, rows, cols, x, n, bias, out);
        }
    }
}

/// Not derived: the tensor map holds the whole file.
impl std::fmt::Debug for WhisperBin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperBin").field("hp", &self.hp).finish_non_exhaustive()
    }
}

pub struct WhisperBin {
    pub hp: Hparams,
    /// `n_mels x 201`, row = mel band
    pub mel_filters: Vec<f32>,
    /// id -> raw bytes of the token (ids at or above the vocabulary length are synthesised by whisper.cpp, not stored)
    pub vocab: Vec<Vec<u8>>,
    tensors: HashMap<String, WTensor>,
}

impl WhisperBin {
    pub fn open(path: &Path) -> Result<WhisperBin, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("cannot open the Whisper model: {e}"))?;
        let len = f.metadata().map_err(|e| format!("cannot read the Whisper model: {e}"))?.len();
        parse(std::io::BufReader::with_capacity(1 << 20, f), len)
    }

    /// Same as `open` over bytes in memory (tests, and callers that already hold the file).
    pub fn from_bytes(bytes: &[u8]) -> Result<WhisperBin, String> {
        parse(std::io::Cursor::new(bytes), bytes.len() as u64)
    }

    /// A tensor by exactly the name stored in the file.
    pub fn tensor(&self, name: &str) -> Result<&WTensor, String> {
        self.tensors.get(name).ok_or_else(|| format!("tensor '{name}' not found in the Whisper model"))
    }

    pub fn n_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// Sorted names of every tensor of the file.
    pub fn tensor_names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.tensors.keys().map(|s| s.as_str()).collect();
        v.sort_unstable();
        v
    }
}

// ------------------------------------------------------------------------------------------ expected list

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    /// a weight matrix: any of the seven types
    Matrix,
    /// a convolution kernel: F16 (F32 in an unquantised-everything file)
    Conv,
    /// a bias, a LayerNorm vector or a positional embedding: F32 (F16 accepted)
    Vector,
    /// a convolution bias, `[1, d]` in the file (`[d]` accepted)
    ConvBias,
}

struct Exp {
    name: String,
    dims: Vec<usize>,
    role: Role,
}

/// Every tensor that the model must have, with its ggml shape (spec section 3.2). Count: `11 + 15 Le + 24 Ld`.
fn expected(hp: &Hparams) -> Vec<Exp> {
    let d = hp.n_audio_state;
    let mut v: Vec<Exp> = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, role: Role| v.push(Exp { name, dims, role });
    add("encoder.positional_embedding".into(), vec![d, hp.n_audio_ctx], Role::Vector);
    add("encoder.conv1.weight".into(), vec![3, hp.n_mels, d], Role::Conv);
    add("encoder.conv1.bias".into(), vec![1, d], Role::ConvBias);
    add("encoder.conv2.weight".into(), vec![3, d, d], Role::Conv);
    add("encoder.conv2.bias".into(), vec![1, d], Role::ConvBias);
    add("encoder.ln_post.weight".into(), vec![d], Role::Vector);
    add("encoder.ln_post.bias".into(), vec![d], Role::Vector);
    add("decoder.positional_embedding".into(), vec![d, hp.n_text_ctx], Role::Vector);
    add("decoder.token_embedding.weight".into(), vec![d, hp.n_vocab], Role::Matrix);
    add("decoder.ln.weight".into(), vec![d], Role::Vector);
    add("decoder.ln.bias".into(), vec![d], Role::Vector);
    for (side, n_layer, cross) in [("encoder", hp.n_audio_layer, false), ("decoder", hp.n_text_layer, true)] {
        for i in 0..n_layer {
            let p = format!("{side}.blocks.{i}");
            for ln in ["attn_ln", "mlp_ln"] {
                add(format!("{p}.{ln}.weight"), vec![d], Role::Vector);
                add(format!("{p}.{ln}.bias"), vec![d], Role::Vector);
            }
            let mut attn = vec![("attn", true)];
            if cross {
                add(format!("{p}.cross_attn_ln.weight"), vec![d], Role::Vector);
                add(format!("{p}.cross_attn_ln.bias"), vec![d], Role::Vector);
                attn.push(("cross_attn", true));
            }
            for (a, _) in attn {
                add(format!("{p}.{a}.query.weight"), vec![d, d], Role::Matrix);
                add(format!("{p}.{a}.query.bias"), vec![d], Role::Vector);
                add(format!("{p}.{a}.key.weight"), vec![d, d], Role::Matrix); // no bias on K
                add(format!("{p}.{a}.value.weight"), vec![d, d], Role::Matrix);
                add(format!("{p}.{a}.value.bias"), vec![d], Role::Vector);
                add(format!("{p}.{a}.out.weight"), vec![d, d], Role::Matrix);
                add(format!("{p}.{a}.out.bias"), vec![d], Role::Vector);
            }
            add(format!("{p}.mlp.0.weight"), vec![d, 4 * d], Role::Matrix);
            add(format!("{p}.mlp.0.bias"), vec![4 * d], Role::Vector);
            add(format!("{p}.mlp.2.weight"), vec![4 * d, d], Role::Matrix);
            add(format!("{p}.mlp.2.bias"), vec![d], Role::Vector);
        }
    }
    v
}

// ------------------------------------------------------------------------------------------------ parsing

struct Src<R: Read> {
    r: R,
    pos: u64,
    len: u64,
}

impl<R: Read> Src<R> {
    fn left(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }
    /// `n` bytes, only after checking that the file still holds them (so a corrupt length never allocates much).
    fn bytes(&mut self, n: u64, what: &str) -> Result<Vec<u8>, String> {
        if n > self.left() {
            return Err(format!("Whisper model is truncated or corrupt (reading {what})"));
        }
        let mut v = vec![0u8; n as usize];
        self.r.read_exact(&mut v).map_err(|e| format!("cannot read the Whisper model ({what}): {e}"))?;
        self.pos += n;
        Ok(v)
    }
    fn i32(&mut self, what: &str) -> Result<i32, String> {
        let b = self.bytes(4, what)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u32(&mut self, what: &str) -> Result<u32, String> {
        let b = self.bytes(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn hp_field(v: i32, name: &str, lo: usize, hi: usize) -> Result<usize, String> {
    if v < 0 || (v as usize) < lo || (v as usize) > hi {
        return Err(format!("Whisper model has an invalid {name} ({v})"));
    }
    Ok(v as usize)
}

fn parse<R: Read>(r: R, len: u64) -> Result<WhisperBin, String> {
    let mut s = Src { r, pos: 0, len };
    let magic = s.i32("magic")?;
    if magic != GGML_MAGIC {
        return Err("not a whisper.cpp ggml model (bad magic)".into());
    }
    let mut h = [0i32; 11];
    for (i, v) in h.iter_mut().enumerate() {
        *v = s.i32(&format!("hyperparameter {i}"))?;
    }
    let raw_ftype = h[10];
    if raw_ftype < 0 {
        return Err(format!("Whisper model has an invalid ftype ({raw_ftype})"));
    }
    let hp = Hparams {
        n_vocab: hp_field(h[0], "n_vocab", 1, 200_000)?,
        n_audio_ctx: hp_field(h[1], "n_audio_ctx", 1, 65_536)?,
        n_audio_state: hp_field(h[2], "n_audio_state", 1, 16_384)?,
        n_audio_head: hp_field(h[3], "n_audio_head", 1, 256)?,
        n_audio_layer: hp_field(h[4], "n_audio_layer", 1, 256)?,
        n_text_ctx: hp_field(h[5], "n_text_ctx", 1, 65_536)?,
        n_text_state: hp_field(h[6], "n_text_state", 1, 16_384)?,
        n_text_head: hp_field(h[7], "n_text_head", 1, 256)?,
        n_text_layer: hp_field(h[8], "n_text_layer", 1, 256)?,
        n_mels: hp_field(h[9], "n_mels", 1, 512)?,
        ftype: if plant() == 1 { raw_ftype } else { raw_ftype % 1000 },
    };
    if hp.n_audio_state != hp.n_text_state {
        return Err("Whisper model has different audio and text widths (not supported)".into());
    }
    if hp.n_audio_state % hp.n_audio_head != 0 || hp.n_text_state % hp.n_text_head != 0 {
        return Err("Whisper model has a head count that does not divide its width".into());
    }

    // mel filters
    let n_mel = s.i32("mel filter count")?;
    let n_fft = s.i32("mel filter size")?;
    if n_mel < 0 || n_mel as usize != hp.n_mels || n_fft < 0 || n_fft as usize != N_FFT_BINS {
        return Err(format!("Whisper model has unexpected mel filters ({n_mel} x {n_fft})"));
    }
    let nf = hp.n_mels * N_FFT_BINS;
    let fb = s.bytes(nf as u64 * 4, "mel filters")?;
    let mut mel_filters: Vec<f32> = fb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if plant() == 2 {
        // planted: the last filter value is lost
        mel_filters.pop();
    }

    // vocabulary
    let nv = s.i32("vocabulary size")?;
    if nv < 0 || nv as usize > hp.n_vocab {
        return Err(format!("Whisper model has an invalid vocabulary size ({nv})"));
    }
    let mut vocab: Vec<Vec<u8>> = Vec::with_capacity((nv as usize).min(1 << 16));
    for _ in 0..nv {
        let l = s.u32("token length")?;
        vocab.push(s.bytes(l as u64, "token")?);
    }
    if plant() == 3 {
        // planted: the last token is dropped
        vocab.pop();
    }

    // tensors
    let exp: HashMap<String, Exp> = expected(&hp).into_iter().map(|e| (e.name.clone(), e)).collect();
    let mut tensors: HashMap<String, WTensor> = HashMap::with_capacity(exp.len());
    while s.left() > 0 {
        let n_dims = s.i32("tensor rank")?;
        let name_len = s.i32("tensor name length")?;
        let ttype = s.i32("tensor type")?;
        if !(1..=4).contains(&n_dims) {
            return Err(format!("Whisper model has a tensor with an invalid rank ({n_dims})"));
        }
        if !(1..=256).contains(&name_len) {
            return Err(format!("Whisper model has a tensor with an invalid name length ({name_len})"));
        }
        let mut dims: Vec<usize> = Vec::with_capacity(n_dims as usize);
        let mut nel: u64 = 1;
        for _ in 0..n_dims {
            let e = s.i32("tensor extent")?;
            if e < 1 {
                return Err(format!("Whisper model has a tensor with an invalid extent ({e})"));
            }
            nel = nel.checked_mul(e as u64).filter(|&n| n <= 1u64 << 36).ok_or("Whisper model has a tensor that is too large")?;
            dims.push(e as usize);
        }
        let name = String::from_utf8(s.bytes(name_len as u64, "tensor name")?).map_err(|_| "Whisper model has a tensor name that is not UTF-8".to_string())?;
        let kind = WKind::from_ggml(ttype).ok_or_else(|| format!("tensor '{name}' has an unsupported type ({ttype}); the Whisper reader handles F32, F16, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0"))?;
        let e = exp.get(&name).ok_or_else(|| format!("Whisper model has an unknown tensor '{name}'"))?;
        let shape_ok = dims == e.dims || (e.role == Role::ConvBias && dims.len() == 1 && dims[0] == e.dims[1]);
        if !shape_ok {
            return Err(format!("tensor '{name}' has shape {dims:?}, expected {:?}", e.dims));
        }
        let kind_ok = match e.role {
            Role::Matrix => true,
            Role::Conv => matches!(kind, WKind::F16 | WKind::F32),
            Role::Vector | Role::ConvBias => matches!(kind, WKind::F16 | WKind::F32),
        };
        if !kind_ok {
            return Err(format!("tensor '{name}' has a storage type that is not allowed for it"));
        }
        let (be, bb) = kind.block();
        if dims[0] % be != 0 {
            return Err(format!("tensor '{name}' has a first extent that is not a multiple of its block size"));
        }
        if tensors.contains_key(&name) {
            return Err(format!("Whisper model has the tensor '{name}' twice"));
        }
        let nbytes = (nel / be as u64).checked_mul(bb as u64).ok_or("Whisper model has a tensor that is too large")?;
        let data = s.bytes(nbytes, &name)?;
        tensors.insert(name, WTensor { dims, kind, data: Arc::new(data) });
    }
    if tensors.len() != exp.len() {
        let mut missing: Vec<&str> = exp.keys().filter(|k| !tensors.contains_key(*k)).map(|k| k.as_str()).collect();
        missing.sort_unstable();
        let shown: Vec<&str> = missing.iter().take(3).copied().collect();
        return Err(format!("Whisper model is missing {} tensor(s), for example {}", missing.len(), shown.join(", ")));
    }
    Ok(WhisperBin { hp, mel_filters, vocab, tensors })
}

// ------------------------------------------------------------------------------------------------- tests

/// Synthetic `.bin` builders for all the Whisper tests (reader, encoder, decoder, decoding).
#[cfg(test)]
pub(crate) mod synth {
    use super::*;
    use crate::native::f16::f32_to_f16;

    /// One tensor record of a synthetic file.
    #[derive(Clone)]
    pub(crate) struct SynthTensor {
        pub name: String,
        pub dims: Vec<usize>,
        pub kind: WKind,
        pub payload: Vec<u8>,
    }

    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            // splitmix64
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// uniform in [-1, 1)
        pub fn unit(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// `nel` random values of the kind, spread `+-a`: F32/F16 as is; quantised kinds get random quants with a
    /// finite fp16 scale chosen so that the values span about `+-a`.
    pub(crate) fn rand_payload(kind: WKind, nel: usize, rng: &mut Rng, a: f32) -> Vec<u8> {
        let mut out = Vec::new();
        match kind {
            WKind::F32 => {
                for _ in 0..nel {
                    out.extend_from_slice(&(rng.unit() * a).to_le_bytes());
                }
            }
            WKind::F16 => {
                for _ in 0..nel {
                    out.extend_from_slice(&f32_to_f16(rng.unit() * a).to_le_bytes());
                }
            }
            _ => {
                let (be, bb) = kind.block();
                let levels = match kind {
                    WKind::Q4_0 => 8.0,
                    WKind::Q5_0 => 16.0,
                    WKind::Q8_0 => 127.0,
                    WKind::Q4_1 => 15.0 / 2.0,
                    _ => 31.0 / 2.0, // Q5_1
                };
                for _ in 0..nel / be {
                    let d = a / levels * (0.5 + 0.5 * (rng.unit() + 1.0));
                    let start = out.len();
                    out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    if matches!(kind, WKind::Q4_1 | WKind::Q5_1) {
                        out.extend_from_slice(&f32_to_f16(-a * 0.5).to_le_bytes());
                    }
                    while out.len() < start + bb {
                        out.push((rng.next() >> 33) as u8);
                    }
                }
            }
        }
        out
    }

    /// the ggml type of the big matrices for a file type
    pub(crate) fn matrix_kind(ftype: i32) -> WKind {
        match ftype % 1000 {
            0 => WKind::F32,
            2 => WKind::Q4_0,
            3 => WKind::Q4_1,
            7 => WKind::Q8_0,
            8 => WKind::Q5_0,
            9 => WKind::Q5_1,
            _ => WKind::F16,
        }
    }

    /// Every tensor of the model with random weights: matrices of `hp.ftype`, convolution kernels F16 (F32 when
    /// `ftype % 1000 == 0`), vectors F32; matrix values spread `+-sqrt(3 / cols)` (about unit pre-activations).
    pub(crate) fn synth_tensors(hp: &Hparams, seed: u64) -> Vec<SynthTensor> {
        let mut rng = Rng(seed ^ 0xA25_0001);
        let mk = matrix_kind(hp.ftype);
        let conv_kind = if mk == WKind::F32 { WKind::F32 } else { WKind::F16 };
        let mut out = Vec::new();
        for e in expected(hp) {
            let nel: usize = e.dims.iter().product();
            let cols = e.dims[0];
            let (kind, a) = match e.role {
                Role::Matrix => (mk, (3.0 / cols as f32).sqrt()),
                Role::Conv => (conv_kind, (3.0 / (cols * e.dims[1]) as f32).sqrt()),
                Role::Vector | Role::ConvBias => (WKind::F32, 0.1),
            };
            // LayerNorm weights near 1, positional embeddings and biases small
            let mut payload = rand_payload(kind, nel, &mut rng, a);
            if e.name.ends_with("ln.weight") || e.name.ends_with("_ln.weight") {
                payload.clear();
                for _ in 0..nel {
                    payload.extend_from_slice(&(1.0 + 0.2 * rng.unit()).to_le_bytes());
                }
            }
            out.push(SynthTensor { name: e.name, dims: e.dims, kind, payload });
        }
        out
    }

    /// Vocabulary of the synthetic files: ids 0..256 are the single byte `id`, the others the ASCII `<id>`.
    pub(crate) fn synth_vocab(hp: &Hparams) -> Vec<Vec<u8>> {
        (0..hp.n_vocab.min(50_257)).map(|i| if i < 256 { vec![i as u8] } else { format!("<{i}>").into_bytes() }).collect()
    }

    pub(crate) fn synth_filters(hp: &Hparams, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed ^ 0xA25_0002);
        (0..hp.n_mels * N_FFT_BINS).map(|_| (rng.unit() + 1.0) * 0.01).collect()
    }

    /// Serialises a model. `raw_ftype` is written as is (so a test can add the quantisation version).
    pub(crate) fn write_bin(hp: &Hparams, raw_ftype: i32, filters: &[f32], vocab: &[Vec<u8>], tensors: &[SynthTensor]) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();
        let p32 = |b: &mut Vec<u8>, v: i32| b.extend_from_slice(&v.to_le_bytes());
        p32(&mut b, GGML_MAGIC);
        for v in [hp.n_vocab, hp.n_audio_ctx, hp.n_audio_state, hp.n_audio_head, hp.n_audio_layer, hp.n_text_ctx, hp.n_text_state, hp.n_text_head, hp.n_text_layer, hp.n_mels] {
            p32(&mut b, v as i32);
        }
        p32(&mut b, raw_ftype);
        p32(&mut b, hp.n_mels as i32);
        p32(&mut b, N_FFT_BINS as i32);
        for f in filters {
            b.extend_from_slice(&f.to_le_bytes());
        }
        p32(&mut b, vocab.len() as i32);
        for t in vocab {
            b.extend_from_slice(&(t.len() as u32).to_le_bytes());
            b.extend_from_slice(t);
        }
        for t in tensors {
            p32(&mut b, t.dims.len() as i32);
            p32(&mut b, t.name.len() as i32);
            p32(&mut b, t.kind.ggml_id());
            for &d in &t.dims {
                p32(&mut b, d as i32);
            }
            b.extend_from_slice(t.name.as_bytes());
            b.extend_from_slice(&t.payload);
        }
        b
    }

    /// **The shared synthetic model**: a valid tiny `.bin` in memory with random weights of the file type `hp.ftype`
    /// (0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 7 Q8_0, 8 Q5_0, 9 Q5_1; `ftype >= 1000` adds a quantisation version that the
    /// reader drops), the mel filters, the vocabulary of `synth_vocab` and every tensor of `expected()`.
    /// The widths must be multiples of 32 for the quantised types (the reader refuses a matrix row that is not a whole
    /// number of blocks) and `n_audio_ctx` must be 1500 to run the encoder.
    pub(crate) fn synth_bin(hp: Hparams, seed: u64) -> Vec<u8> {
        let tensors = synth_tensors(&hp, seed);
        write_bin(&hp, hp.ftype, &synth_filters(&hp, seed), &synth_vocab(&hp), &tensors)
    }

    /// small hyperparameters for tests: width 32 (so every type fits), 2 layers each side, 8 mels
    pub(crate) fn small_hp(ftype: i32) -> Hparams {
        Hparams { n_vocab: 300, n_audio_ctx: 1500, n_audio_state: 32, n_audio_head: 2, n_audio_layer: 2, n_text_ctx: 16, n_text_state: 32, n_text_head: 2, n_text_layer: 2, n_mels: 8, ftype }
    }
}

#[cfg(test)]
pub(crate) use synth::synth_bin;

#[cfg(test)]
mod tests {
    use super::synth::*;
    use super::*;
    use crate::native::quant::f16_to_f32;

    const ALL_FTYPES: [i32; 7] = [0, 1, 2, 3, 7, 8, 9];

    fn open(b: &[u8]) -> Result<WhisperBin, String> {
        WhisperBin::from_bytes(b)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn round_trip_every_type() {
        for ft in ALL_FTYPES {
            let hp = small_hp(ft);
            let bytes = synth_bin(hp.clone(), 11);
            let bin = open(&bytes).unwrap_or_else(|e| panic!("ftype {ft}: {e}"));
            assert_eq!(bin.hp, hp);
            let tensors = synth_tensors(&hp, 11);
            assert_eq!(bin.n_tensors(), 11 + 15 * hp.n_audio_layer + 24 * hp.n_text_layer);
            assert_eq!(tensors.len(), bin.n_tensors());
            for t in &tensors {
                let w = bin.tensor(&t.name).unwrap();
                assert_eq!(w.dims, t.dims, "{}", t.name);
                assert_eq!(w.kind, t.kind, "{}", t.name);
                assert_eq!(**w.data, t.payload, "{}", t.name);
            }
            assert_eq!(bin.mel_filters, synth_filters(&hp, 11));
            assert_eq!(bin.vocab, synth_vocab(&hp));
            assert!(bin.tensor("encoder.blocks.0.attn.key.bias").is_err(), "K has no bias");
            assert!(bin.tensor("decoder.blocks.1.cross_attn.out.bias").is_ok());
        }
    }

    #[test]
    fn quantisation_version_is_dropped() {
        for (raw, want) in [(1008, 8), (2008, 8), (1009, 9), (1, 1), (0, 0)] {
            let hp = small_hp(raw);
            let bin = open(&synth_bin(hp.clone(), 3)).unwrap();
            assert_eq!(bin.hp.ftype, want, "raw ftype {raw}");
            assert_eq!(bin.hp.n_vocab, hp.n_vocab);
        }
    }

    #[test]
    fn dequantisation_matches_an_independent_decoder() {
        for ft in [0, 1, 2, 7, 8] {
            let hp = small_hp(ft);
            let bin = open(&synth_bin(hp.clone(), 5)).unwrap();
            let w = bin.tensor("encoder.blocks.0.mlp.0.weight").unwrap();
            let got = w.to_f32();
            assert_eq!(got.len(), w.n_elements());
            let d = &w.data;
            let mut want: Vec<f32> = Vec::new();
            match w.kind {
                WKind::F32 => want.extend(d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
                WKind::F16 => want.extend(d.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))),
                WKind::Q4_0 => {
                    for b in d.chunks_exact(18) {
                        let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        let lo: Vec<f32> = (0..16).map(|i| ((b[2 + i] & 15) as i32 - 8) as f32 * s).collect();
                        let hi: Vec<f32> = (0..16).map(|i| ((b[2 + i] >> 4) as i32 - 8) as f32 * s).collect();
                        want.extend(lo);
                        want.extend(hi);
                    }
                }
                WKind::Q8_0 => {
                    for b in d.chunks_exact(34) {
                        let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        want.extend((0..32).map(|i| (b[2 + i] as i8) as f32 * s));
                    }
                }
                WKind::Q5_0 => {
                    for b in d.chunks_exact(22) {
                        let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                        for i in 0..32 {
                            let nib = (if i < 16 { b[6 + i] & 15 } else { b[6 + i - 16] >> 4 }) as i32;
                            let hi = ((qh >> i) & 1) as i32;
                            want.push((nib + 16 * hi - 16) as f32 * s);
                        }
                    }
                }
                _ => unreachable!(),
            }
            assert_eq!(bits(&got), bits(&want), "ftype {ft}");
        }
    }

    #[test]
    fn rows_and_cols_follow_the_ggml_order() {
        let bin = open(&synth_bin(small_hp(1), 1)).unwrap();
        let m = bin.tensor("encoder.blocks.0.mlp.0.weight").unwrap(); // [d, 4d]
        assert_eq!((m.cols(), m.rows()), (32, 128));
        let m = bin.tensor("encoder.blocks.0.mlp.2.weight").unwrap(); // [4d, d]
        assert_eq!((m.cols(), m.rows()), (128, 32));
        let c = bin.tensor("encoder.conv1.weight").unwrap(); // [3, M, d]
        assert_eq!(c.dims, vec![3, 8, 32]);
    }

    // ------------------------------------------------------------------------------ malformed files

    #[test]
    fn every_truncation_is_an_error() {
        let bytes = synth_bin(small_hp(8), 2);
        let mut cuts: Vec<usize> = (0..200).collect();
        cuts.extend((200..bytes.len()).step_by(991));
        cuts.push(bytes.len() - 1);
        for c in cuts {
            assert!(open(&bytes[..c]).is_err(), "a file cut at {c} of {} opened", bytes.len());
        }
        assert!(open(&bytes).is_ok());
    }

    #[test]
    fn bad_magic_and_trailing_junk() {
        let mut b = synth_bin(small_hp(1), 2);
        let mut bad = b.clone();
        bad[0] ^= 0xFF;
        assert!(open(&bad).unwrap_err().contains("magic"));
        b.extend_from_slice(&[1, 2, 3, 4, 5]);
        assert!(open(&b).is_err(), "trailing bytes that are not a tensor record");
        assert!(open(&[]).is_err());
    }

    fn set_i32(b: &mut [u8], at: usize, v: i32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn absurd_hyperparameters_are_errors() {
        // header: magic at 0, hyperparameters from 4 (field i at 4 + 4 i)
        let good = synth_bin(small_hp(1), 2);
        for (field, v) in [
            (0, 0),
            (0, -5),
            (0, 1_000_000_000),
            (1, 0),
            (2, 0),
            (2, 17),   // head count 2 does not divide 17 (and widths differ)
            (3, 3),    // 3 heads do not divide 32
            (4, 0),
            (4, 1_000_000_000),
            (5, -1),
            (8, 0),
            (9, 0),
            (9, 100_000),
            (10, -3),
        ] {
            let mut b = good.clone();
            set_i32(&mut b, 4 + 4 * field, v);
            assert!(open(&b).is_err(), "field {field} = {v} was accepted");
        }
        // audio and text widths must agree
        let mut b = good.clone();
        set_i32(&mut b, 4 + 4 * 6, 64);
        assert!(open(&b).is_err());
    }

    #[test]
    fn mel_filter_header_must_match() {
        let good = synth_bin(small_hp(1), 2);
        let at = 4 + 44; // n_mel, then n_fft
        let mut b = good.clone();
        set_i32(&mut b, at, 9);
        assert!(open(&b).is_err());
        let mut b = good.clone();
        set_i32(&mut b, at + 4, 200);
        assert!(open(&b).is_err());
        let mut b = good.clone();
        set_i32(&mut b, at + 4, i32::MAX);
        assert!(open(&b).is_err());
    }

    fn rebuild(mutate: impl Fn(&mut Vec<SynthTensor>)) -> Vec<u8> {
        let hp = small_hp(8);
        let mut t = synth_tensors(&hp, 9);
        mutate(&mut t);
        write_bin(&hp, hp.ftype, &synth_filters(&hp, 9), &synth_vocab(&hp), &t)
    }

    #[test]
    fn tensor_set_errors() {
        assert!(open(&rebuild(|_| {})).is_ok());
        // missing tensor
        let e = open(&rebuild(|t| {
            t.retain(|x| x.name != "decoder.blocks.1.mlp.2.bias");
        }))
        .err()
        .unwrap();
        assert!(e.contains("missing"), "{e}");
        // duplicate
        assert!(open(&rebuild(|t| {
            let c = t[3].clone();
            t.push(c);
        }))
        .is_err());
        // unknown name
        assert!(open(&rebuild(|t| {
            let mut c = t[3].clone();
            c.name = "encoder.blocks.0.attn.key.bias".into();
            t.push(c);
        }))
        .is_err());
        // wrong shape (transposed matrix)
        assert!(open(&rebuild(|t| {
            let x = t.iter_mut().find(|x| x.name == "encoder.blocks.0.mlp.0.weight").unwrap();
            x.dims = vec![128, 32];
        }))
        .is_err());
        // wrong shape of a vector
        assert!(open(&rebuild(|t| {
            let x = t.iter_mut().find(|x| x.name == "encoder.ln_post.bias").unwrap();
            x.dims = vec![31];
            x.payload.truncate(31 * 4);
        }))
        .is_err());
        // a quantised vector
        assert!(open(&rebuild(|t| {
            let x = t.iter_mut().find(|x| x.name == "encoder.ln_post.bias").unwrap();
            x.kind = WKind::Q8_0;
            x.payload = vec![0; 34];
        }))
        .is_err());
        // a quantised convolution kernel
        assert!(open(&rebuild(|t| {
            let x = t.iter_mut().find(|x| x.name == "encoder.conv2.weight").unwrap();
            x.kind = WKind::Q8_0;
            x.payload = vec![0; 3 * 32 * 32 / 32 * 34];
        }))
        .is_err());
        // a payload shorter than its shape says (the next record is then read from the middle of the data)
        assert!(open(&rebuild(|t| {
            let x = t.iter_mut().find(|x| x.name == "decoder.blocks.0.attn.query.weight").unwrap();
            x.payload.truncate(x.payload.len() - 7);
        }))
        .is_err());
        // the [d] form of a convolution bias is accepted
        assert!(open(&rebuild(|t| {
            let x = t.iter_mut().find(|x| x.name == "encoder.conv1.bias").unwrap();
            x.dims = vec![32];
        }))
        .is_ok());
    }

    #[test]
    fn corrupt_tensor_records_are_errors_not_panics() {
        let hp = small_hp(8);
        let t = synth_tensors(&hp, 9);
        let good = write_bin(&hp, hp.ftype, &synth_filters(&hp, 9), &synth_vocab(&hp), &t);
        // header size: magic + 11 + 2 + filters + vocab count + vocab
        let vocab_len: usize = synth_vocab(&hp).iter().map(|v| 4 + v.len()).sum();
        let start = 4 + 44 + 8 + hp.n_mels * N_FFT_BINS * 4 + 4 + vocab_len;
        // first record: n_dims, name_len, ttype, extents...
        for (off, v) in [(0, 0), (0, 99), (0, -1), (4, 0), (4, i32::MAX), (4, -4), (8, 4), (8, 5), (8, 12), (8, -1), (8, 99), (12, 0), (12, -2), (12, i32::MAX)] {
            let mut b = good.clone();
            set_i32(&mut b, start + off, v);
            assert!(open(&b).is_err(), "record field at +{off} = {v} was accepted");
        }
        // absurd extents on the second record too (product overflows)
        let first_len = 12 + 4 * t[0].dims.len() + t[0].name.len() + t[0].payload.len();
        let mut b = good.clone();
        for k in 0..t[1].dims.len() {
            set_i32(&mut b, start + first_len + 12 + 4 * k, i32::MAX);
        }
        assert!(open(&b).is_err());
        // an absurd vocabulary token length
        let mut b = good.clone();
        let tok0 = start - vocab_len;
        set_i32(&mut b, tok0, i32::MAX);
        assert!(open(&b).is_err());
    }

    #[test]
    fn corrupt_headers_never_panic() {
        let good = synth_bin(small_hp(9), 4);
        let mut rng = Rng(77);
        let head = 4 + 44 + 8 + 8 * N_FFT_BINS * 4 + 4 + 600;
        for _ in 0..1500 {
            let mut b = good.clone();
            for _ in 0..(1 + rng.next() % 3) {
                let at = (rng.next() as usize) % head.min(b.len());
                b[at] = (rng.next() >> 20) as u8;
            }
            let _ = open(&b); // any result, no panic and no huge allocation
        }
    }

    #[test]
    fn open_from_a_path_works() {
        let dir = std::env::temp_dir().join(format!("buriti-wh1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.bin");
        std::fs::write(&p, synth_bin(small_hp(1), 6)).unwrap();
        assert_eq!(WhisperBin::open(&p).unwrap().hp, small_hp(1));
        assert!(WhisperBin::open(&dir.join("nope.bin")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------------------------ matmul

    fn tensor(kind: WKind, rows: usize, cols: usize, seed: u64) -> WTensor {
        let mut rng = Rng(seed);
        let payload = rand_payload(kind, rows * cols, &mut rng, (3.0 / cols as f32).sqrt());
        WTensor { dims: vec![cols, rows], kind, data: Arc::new(payload) }
    }

    fn acts(n: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..n * cols).map(|_| rng.unit()).collect()
    }

    const KINDS: [WKind; 7] = [WKind::F32, WKind::F16, WKind::Q4_0, WKind::Q4_1, WKind::Q5_0, WKind::Q5_1, WKind::Q8_0];

    #[test]
    fn matmul_batch_equals_matmul_row_strictly() {
        // (rows, cols): small, odd row counts, and rows >= 1024 (the chunked path of one vector)
        for (rows, cols) in [(37, 96), (5, 32), (130, 224), (1100, 64)] {
            for kind in KINDS {
                let w = tensor(kind, rows, cols, 31 + rows as u64);
                for n in [1, 2, 3, 4, 5, 7, 8, 9, 33, 40] {
                    let x = acts(n, cols, 100 + n as u64);
                    let mut batch = vec![0f32; n * rows];
                    w.matmul_batch(&x, n, &mut batch);
                    for t in 0..n {
                        let mut one = vec![0f32; rows];
                        w.matmul_row(&x[t * cols..(t + 1) * cols], &mut one);
                        assert_eq!(bits(&one), bits(&batch[t * rows..(t + 1) * rows]), "{kind:?} rows {rows} cols {cols} n {n} vector {t}");
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_matches_an_f64_reference() {
        for kind in KINDS {
            let (rows, cols, n) = (41, 128, 6);
            let w = tensor(kind, rows, cols, 8);
            let wf = w.to_f32();
            let x = acts(n, cols, 9);
            let mut out = vec![0f32; n * rows];
            w.matmul_batch(&x, n, &mut out);
            for t in 0..n {
                for o in 0..rows {
                    let r: f64 = (0..cols).map(|i| wf[o * cols + i] as f64 * x[t * cols + i] as f64).sum();
                    assert!((r - out[t * rows + o] as f64).abs() < 2e-4, "{kind:?} t {t} o {o}: {r} vs {}", out[t * rows + o]);
                }
            }
        }
    }

    #[test]
    fn linear_shaped_reads_a_convolution_kernel_as_a_matrix_with_bias() {
        // kernel [3, C, D] read as D x 3C: row o = the weights of output channel o, column c*3+j
        let (c, dd) = (4usize, 6usize);
        let w = WTensor { dims: vec![3, c, dd], kind: WKind::F16, data: Arc::new(rand_payload(WKind::F16, 3 * c * dd, &mut Rng(2), 1.0)) };
        let wf = w.to_f32();
        let x = acts(3, 3 * c, 3);
        let bias: Vec<f32> = (0..dd).map(|i| i as f32 * 0.5).collect();
        let mut out = vec![0f32; 3 * dd];
        w.linear_shaped(dd, 3 * c, &x, 3, Some(&bias), &mut out);
        for t in 0..3 {
            for o in 0..dd {
                let r: f64 = (0..3 * c).map(|i| wf[o * 3 * c + i] as f64 * x[t * 3 * c + i] as f64).sum::<f64>() + bias[o] as f64;
                assert!((r - out[t * dd + o] as f64).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn matmul_is_independent_of_the_thread_count() {
        let run = |threads: usize| -> Vec<Vec<u32>> {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let mut all = Vec::new();
                for kind in [WKind::F16, WKind::Q5_0, WKind::Q8_0, WKind::Q5_1] {
                    let w = tensor(kind, 1500, 160, 4);
                    let x = acts(70, 160, 5);
                    let mut b = vec![0f32; 70 * 1500];
                    w.matmul_batch(&x, 70, &mut b);
                    all.push(bits(&b));
                    let mut o = vec![0f32; 1500];
                    w.matmul_row(&x[..160], &mut o);
                    all.push(bits(&o));
                }
                all
            })
        };
        assert_eq!(run(1), run(4));
    }
}
