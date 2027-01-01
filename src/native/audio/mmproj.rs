//! Reader of the Voxtral audio `mmproj` (GGUF, `general.architecture = "clip"`, `clip.projector_type = "voxtral"`).
//! Every name, shape and range is checked: a malformed file is an error, never a panic. Matrices stay in the mmap
//! (Q8_0, F16...), only the small vectors are copied as f32. Names follow llama.cpp b12606 `mtmd-model.cpp`. (D100)

use std::path::Path;

use crate::native::{
    gguf::{Dtype, Gguf, Value},
    quant::dequant_row,
};

/// Positions needed by one 30 s chunk: 3000 mel frames halved by the second convolution.
pub const CHUNK_POSITIONS: usize = super::mel::CHUNK_FRAMES / 2;

#[derive(Debug, Clone)]
pub struct AudioHparams {
    pub n_mel: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// output size of the projector = `n_embd` of the text model
    pub proj_dim: usize,
    pub eps: f32,
    /// consecutive encoder frames joined into one projector input
    pub stack: usize,
}

/// `rows` outputs × `cols` inputs, one row per output (GGUF `dims = [cols, rows]`).
#[derive(Debug, Clone, Copy)]
pub struct Mat {
    pub off: usize,
    pub dtype: Dtype,
    pub rows: usize,
    pub cols: usize,
}

pub struct Linear {
    pub w: Mat,
    pub b: Option<Vec<f32>>,
}

pub struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct Layer {
    pub ln1: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub ln2: Norm,
    pub up: Linear,
    pub down: Linear,
}

pub struct AudioMmproj {
    pub gguf: Gguf,
    pub hp: AudioHparams,
    /// convolution 1 as a matrix `n_embd × (n_mel·3)`, columns in the order (input channel, kernel position)
    pub conv1: Linear,
    /// convolution 2 (stride 2) as a matrix `n_embd × (n_embd·3)`
    pub conv2: Linear,
    /// `positions × n_embd`
    pub pos: Vec<f32>,
    pub layers: Vec<Layer>,
    pub post_ln: Norm,
    /// `n_embd·stack -> proj_dim`
    pub mm1: Linear,
    /// `proj_dim -> proj_dim`
    pub mm2: Linear,
}

impl std::fmt::Debug for AudioMmproj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AudioMmproj({:?}, {} layers)", self.hp, self.layers.len())
    }
}

impl AudioMmproj {
    pub fn open(path: &Path) -> Result<AudioMmproj, String> {
        AudioMmproj::from_gguf(Gguf::open_weights(path)?)
    }

    /// Bytes of a matrix (range already checked in `from_gguf`).
    pub fn bytes(&self, m: &Mat) -> &[u8] {
        let (be, bb) = m.dtype.block();
        &self.gguf.mmap[m.off..m.off + m.rows * (m.cols / be * bb)]
    }

    pub fn from_gguf(g: Gguf) -> Result<AudioMmproj, String> {
        let hp = read_hparams(&g)?;
        let (n, ff, mel, d) = (hp.n_embd, hp.n_ff, hp.n_mel, hp.proj_dim);

        let conv = |name: &str, inp: usize| -> Result<Linear, String> {
            let w = mat_raw(&g, &format!("{name}.weight"), &[3, inp, n], n, inp * 3)?;
            if !matches!(w.dtype, Dtype::F32 | Dtype::F16) {
                return Err(format!("{name}.weight must be F32 or F16"));
            }
            Ok(Linear { w, b: Some(vec_f32(&g, &format!("{name}.bias"), n)?) })
        };
        let conv1 = conv("a.conv1d.1", mel)?;
        let conv2 = conv("a.conv1d.2", n)?;

        let pos_info = g.tensors.get("a.position_embd.weight").ok_or("missing tensor in the audio mmproj: a.position_embd.weight")?;
        if pos_info.dims.len() != 2 || pos_info.dims[0] != n || pos_info.dims[1] < CHUNK_POSITIONS || pos_info.dims[1] > 1 << 16 {
            return Err(format!("unexpected shape of a.position_embd.weight: {:?}", pos_info.dims));
        }
        let n_pos = pos_info.dims[1];
        let pos = vec_f32(&g, "a.position_embd.weight", n * n_pos)?;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("a.blk.{il}.{s}");
            let lin = |name: &str, rows: usize, cols: usize| -> Result<Linear, String> {
                let w = mat(&g, &t(&format!("{name}.weight")), rows, cols)?;
                Ok(Linear { w, b: Some(vec_f32(&g, &t(&format!("{name}.bias")), rows)?) })
            };
            let norm = |name: &str| -> Result<Norm, String> {
                Ok(Norm { w: vec_f32(&g, &t(&format!("{name}.weight")), n)?, b: vec_f32(&g, &t(&format!("{name}.bias")), n)? })
            };
            // Whisper has no bias on K; llama.cpp asserts the same
            if g.tensors.contains_key(&t("attn_k.bias")) {
                return Err(format!("unexpected tensor {}", t("attn_k.bias")));
            }
            layers.push(Layer {
                ln1: norm("ln1")?,
                q: lin("attn_q", n, n)?,
                k: Linear { w: mat(&g, &t("attn_k.weight"), n, n)?, b: None },
                v: lin("attn_v", n, n)?,
                o: lin("attn_out", n, n)?,
                ln2: norm("ln2")?,
                up: lin("ffn_up", ff, n)?,
                down: lin("ffn_down", n, ff)?,
            });
        }

        let post_ln = Norm { w: vec_f32(&g, "a.post_ln.weight", n)?, b: vec_f32(&g, "a.post_ln.bias", n)? };
        // the projector has no bias (llama.cpp loads only the two weights)
        let mm1 = Linear { w: mat(&g, "mm.a.mlp.1.weight", d, n * hp.stack)?, b: None };
        let mm2 = Linear { w: mat(&g, "mm.a.mlp.2.weight", d, d)?, b: None };
        Ok(AudioMmproj { gguf: g, hp, conv1, conv2, pos, layers, post_ln, mm1, mm2 })
    }
}

pub(crate) fn get_u(g: &Gguf, key: &str) -> Result<usize, String> {
    let v = g.meta.get(key).and_then(Value::as_u64).ok_or_else(|| format!("missing metadata in the audio mmproj: {key}"))?;
    usize::try_from(v).map_err(|_| format!("huge value in {key}"))
}

fn read_hparams(g: &Gguf) -> Result<AudioHparams, String> {
    if g.meta.get("general.architecture").and_then(Value::as_str) != Some("clip") {
        return Err("not an mmproj file (general.architecture is not 'clip')".into());
    }
    if g.meta.get("clip.has_audio_encoder").and_then(Value::as_bool) != Some(true) {
        return Err("the mmproj has no audio encoder".into());
    }
    let projector = g.meta.get("clip.audio.projector_type").or_else(|| g.meta.get("clip.projector_type")).and_then(Value::as_str);
    if projector != Some("voxtral") {
        return Err(format!("audio projector '{}' is not supported by the own engine (only 'voxtral')", projector.unwrap_or("?")));
    }
    let eps = g.f64("clip.audio.attention.layer_norm_epsilon").ok_or("missing metadata in the audio mmproj: clip.audio.attention.layer_norm_epsilon")? as f32;
    let hp = AudioHparams {
        n_mel: get_u(g, "clip.audio.num_mel_bins")?,
        n_embd: get_u(g, "clip.audio.embedding_length")?,
        n_ff: get_u(g, "clip.audio.feed_forward_length")?,
        n_layer: get_u(g, "clip.audio.block_count")?,
        n_head: get_u(g, "clip.audio.attention.head_count")?,
        proj_dim: get_u(g, "clip.audio.projection_dim")?,
        eps,
        stack: get_u(g, "clip.audio.projector.stack_factor")?,
    };
    // limits that rule out absurd allocations and divisions by zero
    let ok = (1..=256).contains(&hp.n_mel)
        && (1..=4096).contains(&hp.n_embd)
        && (1..=32768).contains(&hp.n_ff)
        && (1..=128).contains(&hp.n_layer)
        && (1..=128).contains(&hp.n_head)
        && hp.n_embd % hp.n_head == 0
        && (1..=32768).contains(&hp.proj_dim)
        && (1..=16).contains(&hp.stack)
        && hp.eps > 0.0
        && hp.eps < 1.0;
    if !ok {
        return Err("invalid or out-of-range audio encoder hyperparameters".into());
    }
    Ok(hp)
}

pub(crate) fn mat_raw(g: &Gguf, name: &str, dims: &[usize], rows: usize, cols: usize) -> Result<Mat, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor in the audio mmproj: {name}"))?;
    if info.dims != dims {
        return Err(format!("unexpected shape of {name}: {:?} (expected {:?})", info.dims, dims));
    }
    let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("unsupported tensor type in {name} (ggml {})", info.ggml_type))?;
    let (be, bb) = dtype.block();
    if cols % be != 0 {
        return Err(format!("{name}: {cols} columns is not a multiple of the block of {be}"));
    }
    let bytes = rows.checked_mul(cols / be * bb).ok_or("huge tensor")?;
    match info.offset.checked_add(bytes) {
        Some(end) if end <= g.mmap.len() => {}
        _ => return Err(format!("tensor {name} outside the file (truncated?)")),
    }
    Ok(Mat { off: info.offset, dtype, rows, cols })
}

pub(crate) fn mat(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    mat_raw(g, name, &[cols, rows], rows, cols)
}

/// A small F32/F16/BF16 tensor as f32, with its element count checked.
pub(crate) fn vec_f32(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor in the audio mmproj: {name}"))?;
    let total = info.dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    if total != Some(len) {
        return Err(format!("unexpected size of {name}: {:?} (expected {len} values)", info.dims));
    }
    let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("unsupported tensor type in {name}"))?;
    if !matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
        return Err(format!("{name} must be F32, F16 or BF16"));
    }
    let bytes = len.checked_mul(dtype.block().1).ok_or("huge tensor")?;
    match info.offset.checked_add(bytes) {
        Some(end) if end <= g.mmap.len() => {}
        _ => return Err(format!("tensor {name} outside the file (truncated?)")),
    }
    let mut out = vec![0f32; len];
    dequant_row(dtype, &g.mmap[info.offset..info.offset + bytes], &mut out);
    Ok(out)
}
