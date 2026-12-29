//! "Make this model smaller" (D123): Buriti's own GGUF quantizer, no `llama-quantize` involved.
//!
//! `plan` reads only the header and says what would happen (format of each tensor, output size, warnings); `run` rewrites
//! the file tensor by tensor (at most a few slabs of rows are in memory at once, never the whole model), writes to
//! `<output>.part` and renames it only when everything succeeded. The formats and the rules that choose the format of
//! each tensor are ports of ggml's (see `kernels.rs` and `rules.rs`), so a file made here can be compared byte for byte
//! with one made by `llama-quantize` (with the same importance matrix, or none, on both sides).
//!
//! Errors and warnings are coded strings (`errcode::coded`): the UI translates them by their `err_quant_*` /
//! `warn_quant_*` code. Pure Rust, no platform-specific API: it compiles on Windows, Linux, macOS and ARM.

pub mod imatrix;
pub mod join; // A70-TRAIN: a base and its adapters in one file
pub(crate) mod header;
pub(crate) mod kernels;
mod iq1;
mod iq2;
mod iq3;
mod iq_grids;
mod iq_plant;
mod iq_tab;
mod kernels_more;
mod overrides;
pub mod prov;
mod q2_0;
mod rules;
pub mod errplan; // A55-QUANT: the plan by measured error (P16)
#[cfg(test)]
mod errplan_tests;
#[cfg(test)]
mod plan_real_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_iq;
#[cfg(test)]
mod tests_more;

pub use overrides::{parse_override, presets, render as render_overrides, type_allowed, Override, TARGETS as OVERRIDE_TARGETS};
pub use prov::{provenance, Provenance};

/// Planted defects of round a33 (`BURITI_PLANT_A33_QUANT=<n>`, tests only; the table is in tools/plants.js). Always false in a
/// normal build.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A33_QUANT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use serde::Serialize;

use crate::{
    errcode::{coded, coded_owned},
    native::{
        gguf::{Dtype, Gguf, Value},
        quant::dequant_row,
    },
};

/// The files this module can write.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
pub enum QType {
    Q8_0,
    Q4_0,
    Q5_0,
    Q4_1,
    Q5_1,
    #[serde(rename = "Q2_K")]
    Q2K,
    #[serde(rename = "Q3_K_S")]
    Q3KS,
    #[serde(rename = "Q3_K_M")]
    Q3KM,
    #[serde(rename = "Q3_K_L")]
    Q3KL,
    #[serde(rename = "Q4_K_S")]
    Q4KS,
    #[serde(rename = "Q4_K_M")]
    Q4KM,
    #[serde(rename = "Q5_K_S")]
    Q5KS,
    #[serde(rename = "Q5_K_M")]
    Q5KM,
    #[serde(rename = "Q6_K")]
    Q6K,
    #[serde(rename = "IQ4_NL")]
    IQ4NL,
    #[serde(rename = "IQ3_M")]
    IQ3M,
    #[serde(rename = "IQ3_S")]
    IQ3S,
    #[serde(rename = "IQ3_XS")]
    IQ3XS,
    #[serde(rename = "IQ3_XXS")]
    IQ3XXS,
    #[serde(rename = "IQ2_M")]
    IQ2M,
    #[serde(rename = "IQ2_S")]
    IQ2S,
    #[serde(rename = "IQ2_XS")]
    IQ2XS,
    #[serde(rename = "IQ2_XXS")]
    IQ2XXS,
    #[serde(rename = "IQ1_M")]
    IQ1M,
    #[serde(rename = "IQ1_S")]
    IQ1S,
}

impl QType {
    /// Every file type, in the order the screen shows them (the best known first).
    pub const ALL: [QType; 25] = [
        QType::Q4KM,
        QType::Q5KM,
        QType::Q8_0,
        QType::Q6K,
        QType::Q4KS,
        QType::Q5KS,
        QType::Q3KM,
        QType::Q3KL,
        QType::Q3KS,
        QType::Q2K,
        QType::IQ4NL,
        QType::Q4_0,
        QType::Q5_0,
        QType::Q4_1,
        QType::Q5_1,
        QType::IQ3M,
        QType::IQ3S,
        QType::IQ3XS,
        QType::IQ3XXS,
        QType::IQ2M,
        QType::IQ2S,
        QType::IQ2XS,
        QType::IQ2XXS,
        QType::IQ1M,
        QType::IQ1S,
    ];

    pub fn name(self) -> &'static str {
        match self {
            QType::Q8_0 => "Q8_0",
            QType::Q4_0 => "Q4_0",
            QType::Q5_0 => "Q5_0",
            QType::Q4_1 => "Q4_1",
            QType::Q5_1 => "Q5_1",
            QType::Q2K => "Q2_K",
            QType::Q3KS => "Q3_K_S",
            QType::Q3KM => "Q3_K_M",
            QType::Q3KL => "Q3_K_L",
            QType::Q4KS => "Q4_K_S",
            QType::Q4KM => "Q4_K_M",
            QType::Q5KS => "Q5_K_S",
            QType::Q5KM => "Q5_K_M",
            QType::Q6K => "Q6_K",
            QType::IQ4NL => "IQ4_NL",
            QType::IQ3M => "IQ3_M",
            QType::IQ3S => "IQ3_S",
            QType::IQ3XS => "IQ3_XS",
            QType::IQ3XXS => "IQ3_XXS",
            QType::IQ2M => "IQ2_M",
            QType::IQ2S => "IQ2_S",
            QType::IQ2XS => "IQ2_XS",
            QType::IQ2XXS => "IQ2_XXS",
            QType::IQ1M => "IQ1_M",
            QType::IQ1S => "IQ1_S",
        }
    }

    pub fn parse(s: &str) -> Result<QType, String> {
        let t = s.trim().to_ascii_uppercase().replace('-', "_");
        QType::ALL
            .into_iter()
            .find(|q| q.name() == t || q.name().replace('_', "") == t.replace('_', ""))
            .ok_or_else(|| coded("err_quant_unknown_type", &[s], format!("Unknown quantization type: {s}")))
    }

    /// `general.file_type` value (llama.cpp's `llama_ftype`).
    pub fn ftype(self) -> u32 {
        match self {
            QType::Q8_0 => 7,
            QType::Q4_0 => 2,
            QType::Q4_1 => 3,
            QType::Q5_0 => 8,
            QType::Q5_1 => 9,
            QType::Q2K => 10,
            QType::Q3KS => 11,
            QType::Q3KM => 12,
            QType::Q3KL => 13,
            QType::Q4KS => 14,
            QType::Q4KM => 15,
            QType::Q5KS => 16,
            QType::Q5KM => 17,
            QType::Q6K => 18,
            QType::IQ4NL => 25,
            QType::IQ2XXS => 19,
            QType::IQ2XS => 20,
            QType::IQ3XS => 22,
            QType::IQ3XXS => 23,
            QType::IQ1S => 24,
            QType::IQ3S => 26,
            QType::IQ3M => 27,
            QType::IQ2S => 28,
            QType::IQ2M => 29,
            QType::IQ1M => 31,
        }
    }

    /// The format most tensors of the file get (before the mix rules).
    pub(crate) fn default_type(self) -> Dtype {
        match self {
            QType::Q8_0 => Dtype::Q8_0,
            QType::Q4_0 => Dtype::Q4_0,
            QType::Q5_0 => Dtype::Q5_0,
            QType::Q4_1 => Dtype::Q4_1,
            QType::Q5_1 => Dtype::Q5_1,
            QType::Q2K => Dtype::Q2K,
            QType::Q3KS | QType::Q3KM | QType::Q3KL => Dtype::Q3K,
            QType::Q4KS | QType::Q4KM => Dtype::Q4K,
            QType::Q5KS | QType::Q5KM => Dtype::Q5K,
            QType::Q6K => Dtype::Q6K,
            QType::IQ4NL => Dtype::IQ4NL,
            QType::IQ2XXS => Dtype::IQ2XXS,
            QType::IQ2XS | QType::IQ2S => Dtype::IQ2XS,
            QType::IQ2M => Dtype::IQ2S,
            QType::IQ3XXS => Dtype::IQ3XXS,
            QType::IQ3XS | QType::IQ3S | QType::IQ3M => Dtype::IQ3S,
            QType::IQ1S => Dtype::IQ1S,
            QType::IQ1M => Dtype::IQ1M,
        }
    }

    /// Typical bits per weight of a whole file of this type (embedding and output included), a rough guide for the screen
    /// and for the size estimate of a conversion from float files (the exact size comes from `plan`).
    pub fn approx_bpw(self) -> f64 {
        match self {
            QType::Q8_0 => 8.5,
            QType::Q4_0 => 4.5,
            QType::Q5_0 => 5.5,
            QType::Q4_1 => 5.1,
            QType::Q5_1 => 6.1,
            QType::Q2K => 3.0,
            QType::Q3KS => 3.5,
            QType::Q3KM => 3.9,
            QType::Q3KL => 4.1,
            QType::Q4KS => 4.6,
            QType::Q4KM => 4.9,
            QType::Q5KS => 5.5,
            QType::Q5KM => 5.7,
            QType::Q6K => 6.6,
            QType::IQ4NL => 4.6,
            // rough whole-file figures (the embedding table and the output matrix stay at 2.6 and 5.5 bits)
            QType::IQ3M => 3.8,
            QType::IQ3S => 3.6,
            QType::IQ3XS => 3.5,
            QType::IQ3XXS => 3.3,
            QType::IQ2M => 3.0,
            QType::IQ2S => 2.8,
            QType::IQ2XS => 2.6,
            QType::IQ2XXS => 2.4,
            QType::IQ1M => 2.1,
            QType::IQ1S => 1.9,
        }
    }

    /// (bits per weight text, one-line English hint) for the format list of the screen.
    pub fn describe(self) -> (&'static str, &'static str) {
        match self {
            QType::Q4KM => ("about 4.9 bits", "The usual choice: good quality at about a quarter of the float size."),
            QType::Q5KM => ("about 5.7 bits", "A little larger than Q4_K_M and closer to the original."),
            QType::Q8_0 => ("about 8.5 bits", "Almost lossless; half the size of a 16-bit file."),
            QType::Q6K => ("about 6.6 bits", "Very close to the original; larger than the 4 and 5 bit choices."),
            QType::Q4KS => ("about 4.6 bits", "Slightly smaller and a little less accurate than Q4_K_M."),
            QType::Q5KS => ("about 5.5 bits", "Slightly smaller and a little less accurate than Q5_K_M."),
            QType::Q3KM => ("about 3.9 bits", "Small; some quality loss. An importance matrix helps."),
            QType::Q3KL => ("about 4.1 bits", "The largest 3-bit mix; some quality loss."),
            QType::Q3KS => ("about 3.5 bits", "The smallest 3-bit mix; more quality loss. An importance matrix helps."),
            QType::Q2K => ("about 3.0 bits", "Very small and clearly worse; use an importance matrix and expect mistakes."),
            QType::IQ4NL => ("about 4.6 bits", "A 4-bit format with a non-linear scale; an importance matrix helps."),
            QType::Q4_0 => ("about 4.5 bits", "The older 4-bit format: simple and fast, less accurate than the K formats."),
            QType::Q5_0 => ("about 5.5 bits", "The older 5-bit format: simple, less accurate than the K formats."),
            QType::Q4_1 => ("about 5.1 bits", "The older 4-bit format with an offset; larger than Q4_0."),
            QType::Q5_1 => ("about 6.1 bits", "The older 5-bit format with an offset; larger than Q5_0."),
            QType::IQ3M => ("about 3.8 bits", "A 3-bit mix with a lattice code; between Q3_K_M and Q4_K_S in size. An importance matrix helps."),
            QType::IQ3S => ("about 3.6 bits", "A 3-bit lattice code; usually better than Q3_K_M at a similar size. An importance matrix helps."),
            QType::IQ3XS => ("about 3.5 bits", "A smaller 3-bit mix; needs an importance matrix."),
            QType::IQ3XXS => ("about 3.3 bits", "The smallest 3-bit lattice mix; needs an importance matrix."),
            QType::IQ2M => ("about 3.0 bits", "A 2-bit mix with larger parts at 3 bits; needs an importance matrix; expect mistakes."),
            QType::IQ2S => ("about 2.8 bits", "A 2-bit mix; needs an importance matrix; expect clear quality loss."),
            QType::IQ2XS => ("about 2.6 bits", "A very small 2-bit format; needs an importance matrix; expect clear quality loss."),
            QType::IQ2XXS => ("about 2.4 bits", "The smallest 2-bit format; needs an importance matrix; expect clear quality loss."),
            QType::IQ1M => ("about 2.1 bits", "An extremely small 1-bit format; needs an importance matrix; only for very large models."),
            QType::IQ1S => ("about 1.9 bits", "The smallest format there is; needs an importance matrix; only for very large models."),
        }
    }

    /// The formats that lose clearly more quality without an importance matrix (the screen warns when none is chosen).
    pub fn imatrix_recommended(self) -> bool {
        matches!(self, QType::Q2K | QType::Q3KS | QType::Q3KM | QType::Q3KL | QType::IQ4NL) || self.needs_imatrix() || matches!(self, QType::IQ3S | QType::IQ3M)
    }

    /// The file types that `llama-quantize` refuses to make without an importance matrix: their mix puts IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
    /// IQ1_S or IQ1_M on tensors other than the embedding table and the output matrix (`tensor_requires_imatrix`; IQ3_S and IQ3_M do not
    /// need one). The exact answer for a model is `Plan::requires_imatrix`; this is the answer for any model with a few layers.
    pub fn needs_imatrix(self) -> bool {
        matches!(self, QType::IQ1S | QType::IQ1M | QType::IQ2XXS | QType::IQ2XS | QType::IQ2S | QType::IQ2M | QType::IQ3XXS | QType::IQ3XS)
    }
}

/// A tensor format: one of Buriti's `Dtype`s, or a plain type this module only copies (I8..I64, F64).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fmt {
    Dt(Dtype),
    Raw { id: u32, elem: usize },
}

impl Fmt {
    fn from_id(id: u32) -> Option<Fmt> {
        if let Some(d) = kernels::from_ggml_id(id) {
            return Some(Fmt::Dt(d));
        }
        match id {
            24 => Some(Fmt::Raw { id, elem: 1 }),
            25 => Some(Fmt::Raw { id, elem: 2 }),
            26 => Some(Fmt::Raw { id, elem: 4 }),
            27 | 28 => Some(Fmt::Raw { id, elem: 8 }),
            _ => None,
        }
    }
    fn id(self) -> u32 {
        match self {
            Fmt::Dt(d) => kernels::ggml_id(d),
            Fmt::Raw { id, .. } => id,
        }
    }
    fn name(self) -> String {
        match self {
            Fmt::Dt(d) => Dtype::NAMES[d as usize].to_string(),
            Fmt::Raw { id, .. } => ["I8", "I16", "I32", "I64", "F64"][(id - 24) as usize].to_string(),
        }
    }
    /// bytes of `n` elements (`None` when `n` does not fill whole blocks)
    fn bytes(self, n: u64) -> Option<u64> {
        match self {
            Fmt::Dt(d) => {
                let (be, bb) = d.block();
                (n % be as u64 == 0).then(|| n / be as u64 * bb as u64)
            }
            Fmt::Raw { elem, .. } => n.checked_mul(elem as u64),
        }
    }
    fn quantized(self) -> bool {
        matches!(self, Fmt::Dt(d) if kernels::is_quantized(d))
    }
}

#[derive(Clone, Serialize, Debug)]
pub struct TensorPlan {
    pub name: String,
    pub dims: Vec<u64>,
    pub from: String,
    pub to: String,
    pub from_bytes: u64,
    pub to_bytes: u64,
    /// "copy" (bytes untouched) or "convert" (re-encoded)
    pub action: &'static str,
    /// the row length does not fit the block of the wanted format, so a compatible one is used
    pub fallback: bool,
    /// the format came from an override of the user, not from the mix rules
    pub overridden: bool,
    #[serde(skip)]
    to_id: u32,
    #[serde(skip)]
    from_id: u32,
}

#[derive(Clone, Serialize, Debug)]
pub struct Plan {
    pub qtype: QType,
    pub arch: String,
    pub tensors: Vec<TensorPlan>,
    /// size of the input file
    pub input_bytes: u64,
    /// exact size of the output file
    pub output_bytes: u64,
    pub converted: usize,
    pub copied: usize,
    pub fallbacks: usize,
    /// some tensor to convert is already quantized: needs `Options::allow_requantize`
    pub needs_requantize: bool,
    /// coded warnings (`warn_quant_*`)
    pub warnings: Vec<String>,
    /// what the output file will say about itself (`buriti.quantized_*`)
    pub provenance: Provenance,
    /// some tensor gets a format that `llama-quantize` makes only with an importance matrix (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
    /// IQ3_XXS; not for the embedding table and the output matrix): without a matrix `run` refuses
    pub requires_imatrix: bool,
    /// the first such tensor and its format, for the message of the refusal
    #[serde(skip)]
    first_required: Option<(String, String)>,
}

/// The refusal for a plan that needs an importance matrix when none is given (`err_quant_needs_imatrix`: tensor, format), else `None`.
pub fn refusal_without_imatrix(plan: &Plan) -> Option<String> {
    if !plan.requires_imatrix {
        return None;
    }
    let (t, f) = plan.first_required.clone().unwrap_or_default();
    Some(coded_owned(
        "err_quant_needs_imatrix",
        vec![t.clone(), f.clone()],
        format!("This quantization needs an importance matrix: tensor {t} would be {f}. Make one for this model first (it keeps the weights that matter most) and choose it."),
    ))
}

#[derive(Clone, Serialize, Debug)]
pub struct Estimate {
    pub qtype: QType,
    pub output_bytes: u64,
}

#[derive(Clone, Serialize, Debug)]
pub struct Progress {
    /// input bytes processed so far / in total
    pub done: u64,
    pub total: u64,
    /// 1-based index of the tensor being processed, and how many there are
    pub tensor: usize,
    pub tensors: usize,
    pub name: String,
}

#[derive(Clone, Serialize, Debug)]
pub struct Report {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub converted: usize,
    pub copied: usize,
    pub fallbacks: usize,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

pub struct Options {
    /// worker threads; 0 = all the CPU threads
    pub threads: usize,
    /// accept a source that is already quantized (loses quality)
    pub allow_requantize: bool,
    /// set to true to stop; the partial file is deleted
    pub cancel: Arc<AtomicBool>,
    pub progress: Option<Arc<dyn Fn(Progress) + Send + Sync>>,
    /// elements per slab of rows (0 = default, 8M); only tests change it
    pub slab_elems: usize,
    /// per-tensor formats that replace what the mix rules choose (see `Override`)
    pub overrides: Vec<Override>,
    /// importance matrix; its weights go to every kernel that takes them
    pub imatrix: Option<Arc<imatrix::Imatrix>>,
    /// name of the model file for the provenance ("" = the file name of the input)
    pub source_name: String,
    /// name of the importance matrix for the provenance
    pub imatrix_name: String,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            threads: 0,
            allow_requantize: false,
            cancel: Arc::new(AtomicBool::new(false)),
            progress: None,
            slab_elems: 0,
            overrides: Vec::new(),
            imatrix: None,
            source_name: String::new(),
            imatrix_name: String::new(),
        }
    }
}

// ------------------------------------------------------------------------------------------------ source and plan

struct Source {
    path: PathBuf,
    len: u64,
    gguf: Gguf,
    hdr: header::RawHeader,
    alignment: usize,
}

fn nelements(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1u64, |a, d| a.checked_mul(*d))
}

impl Source {
    fn open(path: &Path) -> Result<Source, String> {
        let gguf = Gguf::open(path)?;
        if !gguf.shards.is_empty() {
            let n = gguf.shards.len().to_string();
            return Err(coded("err_split_native", &[&n], format!("This model is split in {n} files and this tool reads one file. Use the llama.cpp engine.")));
        }
        let len = gguf.mmap.len() as u64;
        let alignment = gguf.meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32).max(1) as usize;
        let hdr = header::scan(&gguf.mmap, alignment)?;
        let s = Source { path: path.to_path_buf(), len, gguf, hdr, alignment };
        // every tensor must be known and lie inside the file
        for t in &s.hdr.tensors {
            let fmt = Fmt::from_id(t.ty).ok_or_else(|| coded_owned("err_quant_unsupported_tensor", vec![t.name.clone(), t.ty.to_string()], format!("Tensor {} has a type this tool cannot handle (ggml type {}).", t.name, t.ty)))?;
            let bad = || coded("err_quant_bad_input", &[], "The model file is truncated or corrupted.");
            let n = nelements(&t.dims).ok_or_else(bad)?;
            let bytes = fmt.bytes(n).ok_or_else(bad)?;
            let end = (s.hdr.data_start as u64).checked_add(t.offset).and_then(|o| o.checked_add(bytes)).ok_or_else(bad)?;
            if end > len {
                return Err(bad());
            }
        }
        Ok(s)
    }

    fn meta_u64(&self, key: &str) -> Option<u64> {
        match self.gguf.meta.get(key)? {
            Value::A(a) => a.first().and_then(Value::as_u64),
            v => v.as_u64(),
        }
    }
}

fn pad_to(n: u64, align: usize) -> u64 {
    let a = align as u64;
    n.div_ceil(a) * a
}

/// What the plan needs besides the file: the overrides and the names for the provenance.
struct PlanCtx<'a> {
    overrides: &'a [Override],
    /// name of the importance matrix when one is used
    imatrix: Option<&'a str>,
    source_name: &'a str,
}

fn build_plan(src: &Source, q: QType, ctx: &PlanCtx) -> Result<Plan, String> {
    let mut ovr = overrides::Resolved::new(ctx.overrides)?;
    let arch = src.gguf.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_string();
    let n_layer = src.meta_u64(&format!("{arch}.block_count")).unwrap_or(0) as usize;
    let n_head = src.meta_u64(&format!("{arch}.attention.head_count")).unwrap_or(0);
    let n_head_kv = src.meta_u64(&format!("{arch}.attention.head_count_kv")).unwrap_or(n_head);
    let hp = rules::Hparams {
        n_expert: src.meta_u64(&format!("{arch}.expert_count")).unwrap_or(0) as u32,
        // llama.cpp calls a 80-layer Llama with grouped-query attention "70B" (it gets more bits for attn_v)
        is_70b: arch == "llama" && n_layer == 80 && n_head != n_head_kv,
        arch: arch.clone(),
        n_layer,
        n_gqa: if n_head_kv == 0 { 0 } else { (n_head / n_head_kv) as u32 },
    };
    let tensors = &src.hdr.tensors;
    // ggml visits the tensors sorted by (layer, name); its counters depend on that order
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|&a, &b| (rules::layer_of(&tensors[a].name), &tensors[a].name).cmp(&(rules::layer_of(&tensors[b].name), &tensors[b].name)));
    let cats: Vec<rules::Cat> = tensors.iter().map(|t| rules::category(&t.name)).collect();
    let mut st = rules::State {
        n_attention_wv: cats.iter().filter(|c| matches!(c, rules::Cat::AttnV | rules::Cat::AttnQkv | rules::Cat::AttnKvB)).count(),
        i_attention_wv: 0,
        i_ffn_down: 0,
        has_tied_embeddings: !cats.contains(&rules::Cat::Output),
        has_imatrix: ctx.imatrix.is_some(),
        i_ffn_gate: 0,
        i_ffn_up: 0,
    };
    let mut plans: Vec<Option<TensorPlan>> = vec![None; tensors.len()];
    let mut first_required: Option<(String, String)> = None;
    let (mut fallbacks, mut converted, mut copied) = (0usize, 0usize, 0usize);
    let mut needs_requantize = false;
    for &i in &order {
        let t = &tensors[i];
        let from = Fmt::from_id(t.ty).expect("checked in Source::open");
        let n = nelements(&t.dims).unwrap();
        let ne0 = t.dims[0];
        let from_bytes = from.bytes(n).unwrap();
        let mut to = from;
        let mut fb = false;
        let mut overridden = false;
        if rules::allows_quantization(&t.name, t.dims.len()) && matches!(from, Fmt::Dt(_)) {
            // an overridden tensor skips the mix rules (and their counters), as --tensor-type does in llama-quantize
            let sel = match ovr.find(&t.name, cats[i], st.has_tied_embeddings) {
                Some(d) if !plant(2) => {
                    overridden = true;
                    if plant(13) {
                        // planted: an overridden tensor still advances the counters of the mix rules
                        let _ = rules::select(q, &t.name, ne0, cats[i], &hp, &mut st)?;
                    }
                    d
                }
                _ => rules::select(q, &t.name, ne0, cats[i], &hp, &mut st)?,
            };
            let (d, f) = rules::fallback(sel, ne0);
            to = Fmt::Dt(d);
            fb = f;
            if first_required.is_none() && rules::requires_imatrix(d, &t.name) {
                first_required = Some((t.name.clone(), Dtype::NAMES[d as usize].to_string()));
            }
        }
        if fb {
            fallbacks += 1;
        }
        let (action, to_bytes) = if to == from {
            copied += 1;
            ("copy", from_bytes)
        } else {
            converted += 1;
            if from.quantized() {
                needs_requantize = true;
            }
            ("convert", to.bytes(n).expect("row length fits the block of the target"))
        };
        plans[i] = Some(TensorPlan {
            name: t.name.clone(),
            dims: t.dims.clone(),
            from: from.name(),
            to: to.name(),
            from_bytes,
            to_bytes,
            action,
            fallback: fb,
            overridden,
            to_id: to.id(),
            from_id: from.id(),
        });
    }
    let plans: Vec<TensorPlan> = plans.into_iter().map(|p| p.unwrap()).collect();
    let prov = Provenance::new(ctx.source_name, q.name(), ctx.imatrix.map(|n| if n.is_empty() { "imatrix" } else { n }).unwrap_or(""), &overrides::render_short(ctx.overrides), needs_requantize);
    let (hdr_bytes, _) = out_header(src, q, &plans, &prov);
    let output_bytes = hdr_bytes.len() as u64 + plans.iter().map(|p| pad_to(p.to_bytes, src.alignment)).sum::<u64>();
    let mut warnings = Vec::new();
    if fallbacks > 0 {
        warnings.push(coded_owned(
            "warn_quant_fallback",
            vec![fallbacks.to_string()],
            format!("{fallbacks} tensor(s) have a row length that does not fit the chosen format and use a compatible one instead (llama.cpp does the same)."),
        ));
    }
    if needs_requantize {
        warnings.push(coded("warn_quant_requantize", &[], "The model is already quantized: converting it again loses quality."));
    }
    if output_bytes > src.len {
        warnings.push(coded("warn_quant_bigger", &[], "The result is larger than the original file."));
    }
    for t in ovr.unused() {
        warnings.push(coded_owned("warn_quant_override_unused", vec![t.clone()], format!("The override {t} matches no tensor of this model and was not used.")));
    }
    Ok(Plan {
        qtype: q,
        arch,
        tensors: plans,
        input_bytes: src.len,
        output_bytes,
        converted,
        copied,
        fallbacks,
        needs_requantize,
        warnings,
        provenance: prov,
        requires_imatrix: first_required.is_some(),
        first_required,
    })
}

/// The output header and the data offset of each tensor.
fn out_header(src: &Source, q: QType, plans: &[TensorPlan], prov: &Provenance) -> (Vec<u8>, Vec<u64>) {
    let mut entries: Vec<Vec<u8>> = Vec::with_capacity(src.hdr.kvs.len() + 8);
    let (mut has_ft, mut has_qv) = (false, false);
    for kv in &src.hdr.kvs {
        match kv.key.as_str() {
            // a source made by Buriti already says so: the new run's entries replace them
            k if k.starts_with(prov::KEY_PREFIX) => {}
            "general.file_type" => {
                has_ft = true;
                entries.push(header::kv_u32(&kv.key, q.ftype()));
            }
            "general.quantization_version" => {
                has_qv = true;
                entries.push(header::kv_u32(&kv.key, 2));
            }
            _ => entries.push(src.gguf.mmap[kv.start..kv.end].to_vec()),
        }
    }
    if !has_qv {
        entries.push(header::kv_u32("general.quantization_version", 2));
    }
    if !has_ft {
        entries.push(header::kv_u32("general.file_type", q.ftype()));
    }
    entries.extend(prov.entries());
    let mut offsets = Vec::with_capacity(plans.len());
    let mut off = 0u64;
    for p in plans {
        offsets.push(off);
        off += pad_to(p.to_bytes, src.alignment);
    }
    let out: Vec<header::OutTensor> =
        plans.iter().zip(&offsets).map(|(p, o)| header::OutTensor { name: &p.name, dims: &p.dims, ty: p.to_id, offset: *o }).collect();
    (header::build(src.hdr.version, &entries, &out, src.alignment), offsets)
}

/// What would happen if `input` were converted to `q`: format of every tensor, exact output size, warnings.
/// Reads only the header.
pub fn plan(input: &Path, q: QType) -> Result<Plan, String> {
    plan_full(input, q, &[], None)
}

/// `plan` with per-tensor overrides.
pub fn plan_with(input: &Path, q: QType, overrides: &[Override]) -> Result<Plan, String> {
    plan_full(input, q, overrides, None)
}

/// `plan` with overrides and the name of the importance matrix that will be used (`None` = none): an importance matrix
/// changes the mix rules (the first `ffn_down` layers of Q4_0, Q5_0 and IQ4_NL) and the length of the provenance text, so
/// the exact size needs to know it.
pub fn plan_full(input: &Path, q: QType, overrides: &[Override], imatrix: Option<&str>) -> Result<Plan, String> {
    let src = Source::open(input)?;
    let name = file_name_of(input);
    build_plan(&src, q, &PlanCtx { overrides, imatrix, source_name: &name })
}

fn file_name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The output size for each of the offered formats (one header read).
pub fn estimates(input: &Path) -> Result<Vec<Estimate>, String> {
    estimates_full(input, &[], None)
}

/// `estimates` with overrides and the importance matrix name, like `plan_full`.
pub fn estimates_full(input: &Path, overrides: &[Override], imatrix: Option<&str>) -> Result<Vec<Estimate>, String> {
    let src = Source::open(input)?;
    let name = file_name_of(input);
    let ctx = PlanCtx { overrides, imatrix, source_name: &name };
    QType::ALL.into_iter().map(|q| build_plan(&src, q, &ctx).map(|p| Estimate { qtype: q, output_bytes: p.output_bytes })).collect()
}

// ------------------------------------------------------------------------------------------------ run

struct PartGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for PartGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn io_err(e: std::io::Error) -> String {
    coded("err_quant_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))
}

fn cancelled() -> String {
    coded("err_quant_cancelled", &[], "Quantization cancelled.")
}

fn norm_path(p: &Path) -> String {
    let s = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().to_string();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

pub(crate) fn part_path(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Converts `input` to `output` in format `q`. Writes `<output>.part` and renames it at the end; any error or
/// cancellation deletes the partial file.
pub fn run(input: &Path, output: &Path, q: QType, opts: &Options) -> Result<Report, String> {
    let t0 = Instant::now();
    if norm_path(input) == norm_path(output) {
        return Err(coded("err_quant_same_file", &[], "The output file must be different from the input file."));
    }
    if output.exists() {
        return Err(coded_owned(
            "err_quant_output_exists",
            vec![output.display().to_string()],
            format!("The output file already exists: {}", output.display()),
        ));
    }
    let src = Source::open(input)?;
    let source_name = if opts.source_name.is_empty() { file_name_of(input) } else { opts.source_name.clone() };
    let im_name: Option<&str> = opts.imatrix.as_ref().map(|_| opts.imatrix_name.as_str());
    let plan = build_plan(&src, q, &PlanCtx { overrides: &opts.overrides, imatrix: im_name, source_name: &source_name })?;
    let mut warnings = plan.warnings.clone();
    if opts.imatrix.is_none() && !iq_plant::a38_iqq_plant(30) {
        if let Some(e) = refusal_without_imatrix(&plan) {
            return Err(e);
        }
    }
    if let Some(im) = &opts.imatrix {
        im.check_finite()?;
        let missing = check_imatrix(&plan, im)?;
        if missing > 0 {
            warnings.push(coded_owned(
                "warn_quant_imatrix_missing",
                vec![missing.to_string()],
                format!("{missing} tensor(s) have no data in the importance matrix and were quantized without it."),
            ));
        }
        if plan.tensors.iter().all(|t| t.action == "copy" || !uses_weights(t.to_id)) {
            warnings.push(coded("warn_quant_imatrix_ignored", &[], "The chosen format does not use an importance matrix; it was ignored."));
        }
    }
    if plan.needs_requantize && !opts.allow_requantize {
        return Err(coded("err_quant_already_quantized", &[], "This model is already quantized. Converting it again loses quality; allow it explicitly to continue."));
    }
    if plan.converted == 0 {
        return Err(coded("err_quant_nothing_to_do", &[], "The model already has this format; there is nothing to convert."));
    }
    let threads = if opts.threads == 0 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) } else { opts.threads }.clamp(1, 256);
    let slab_elems = if opts.slab_elems == 0 { 8 << 20 } else { opts.slab_elems };

    let part = part_path(output);
    let mut guard = PartGuard { path: part.clone(), armed: true };
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&part).map_err(io_err)?);
    let (hdr_bytes, _offsets) = out_header(&src, q, &plan.tensors, &plan.provenance);
    w.write_all(&hdr_bytes).map_err(io_err)?;
    let mut f = File::open(input).map_err(io_err)?;

    let total: u64 = plan.tensors.iter().map(|p| p.from_bytes).sum();
    let mut done = 0u64;
    let ntens = plan.tensors.len();
    let report = |done: u64, i: usize, name: &str| {
        if let Some(cb) = &opts.progress {
            cb(Progress { done, total, tensor: i + 1, tensors: ntens, name: name.to_string() });
        }
    };
    let zeros = [0u8; 4096];
    for (i, (p, rt)) in plan.tensors.iter().zip(&src.hdr.tensors).enumerate() {
        if opts.cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        let abs = src.hdr.data_start as u64 + rt.offset;
        f.seek(SeekFrom::Start(abs)).map_err(io_err)?;
        report(done, i, &p.name);
        if p.action == "copy" {
            let mut left = p.from_bytes;
            let mut buf = vec![0u8; (8usize << 20).min(left.max(1) as usize)];
            while left > 0 {
                if opts.cancel.load(Ordering::Relaxed) {
                    return Err(cancelled());
                }
                let n = (buf.len() as u64).min(left) as usize;
                f.read_exact(&mut buf[..n]).map_err(io_err)?;
                w.write_all(&buf[..n]).map_err(io_err)?;
                left -= n as u64;
                done += n as u64;
                report(done, i, &p.name);
            }
        } else {
            let from = match Fmt::from_id(p.from_id) {
                Some(Fmt::Dt(d)) => d,
                _ => unreachable!("only Dtype tensors are converted"),
            };
            let to = match Fmt::from_id(p.to_id) {
                Some(Fmt::Dt(d)) => d,
                _ => unreachable!(),
            };
            let ne0 = p.dims[0] as usize;
            let nrows = (nelements(&p.dims).unwrap() / p.dims[0].max(1)) as usize;
            // rows of one expert matrix (a dense tensor is one matrix) and the weights of the importance matrix, if any
            let nrpe = (p.dims.get(1).copied().unwrap_or(1) as usize).max(1);
            let qw: Option<Vec<f32>> = match (&opts.imatrix, uses_weights(p.to_id)) {
                // llama.cpp finds a matrix entry by tensor name only, the embedding table included: a tied model records one for
                // `token_embd.weight` (its output matmul), an untied one does not, and then the table is quantized without weights
                // (found by byte comparison on Qwen3 0.6B in 2026-12-22: the old "embedding table never uses the matrix" rule was wrong)
                (Some(im), true) => imatrix::weights_for(im, &p.name, ne0, nrows / nrpe)?,
                _ => None,
            };
            let (rs, rd) = (kernels::row_size(from, ne0), kernels::row_size(to, ne0));
            let rps = (slab_elems / ne0.max(1)).clamp(1, nrows.max(1));
            let mut inb = vec![0u8; rps * rs];
            let mut outb = vec![0u8; rps * rd];
            let mut r0 = 0;
            while r0 < nrows {
                let rows = rps.min(nrows - r0);
                f.read_exact(&mut inb[..rows * rs]).map_err(io_err)?;
                convert_rows(from, to, ne0, &inb[..rows * rs], &mut outb[..rows * rd], threads, &opts.cancel, qw.as_deref(), r0, nrpe);
                if opts.cancel.load(Ordering::Relaxed) {
                    return Err(cancelled());
                }
                w.write_all(&outb[..rows * rd]).map_err(io_err)?;
                r0 += rows;
                done += (rows * rs) as u64;
                report(done, i, &p.name);
            }
        }
        // padding up to the alignment
        let mut pad = (pad_to(p.to_bytes, src.alignment) - p.to_bytes) as usize;
        while pad > 0 {
            let n = pad.min(zeros.len());
            w.write_all(&zeros[..n]).map_err(io_err)?;
            pad -= n;
        }
    }
    w.flush().map_err(io_err)?;
    let file = w.into_inner().map_err(|e| io_err(e.into_error()))?;
    file.sync_all().map_err(io_err)?;
    let written = file.metadata().map_err(io_err)?.len();
    drop(file);
    if written != plan.output_bytes {
        return Err(coded("err_quant_size_mismatch", &[], "The converted file has an unexpected size; it was discarded."));
    }
    std::fs::rename(&part, output).map_err(io_err)?;
    guard.armed = false;
    Ok(Report {
        input_bytes: src.len,
        output_bytes: written,
        converted: plan.converted,
        copied: plan.copied,
        fallbacks: plan.fallbacks,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        warnings,
    })
}

fn is_token_embd(name: &str) -> bool {
    name == "token_embd.weight" || name == "per_layer_token_embd.weight"
}

/// The target formats whose kernels read the importance weights (Q8_0 ignores them, as in ggml; F16 is a plain conversion).
fn uses_weights(to_id: u32) -> bool {
    !matches!(Fmt::from_id(to_id), Some(Fmt::Dt(Dtype::Q8_0)) | Some(Fmt::Dt(Dtype::Q2_0)) | Some(Fmt::Dt(Dtype::F16)) | Some(Fmt::Dt(Dtype::F32)) | Some(Fmt::Dt(Dtype::BF16)) | None)
}

/// llama-quantize's rules for the importance matrix, applied before anything is written: a tensor to quantize whose entry has
/// the wrong size is an error (the embedding table is not checked here: it uses its entry when the matrix has one, and `run` reports a wrong size); a tensor without an entry
/// is quantized without weights. Returns how many converted tensors had no entry (`token_embd` and `output` are not counted).
/// The very low-bit formats (`rules::requires_imatrix`) are stricter, as in llama-quantize: a tensor of such a format without an
/// entry in the matrix is an error (`err_quant_imatrix_tensor_missing`), and so is a whole run without a matrix (`refusal_without_imatrix`).
fn check_imatrix(plan: &Plan, im: &imatrix::Imatrix) -> Result<usize, String> {
    let mut missing = 0;
    for t in plan.tensors.iter().filter(|t| t.action == "convert" && uses_weights(t.to_id)) {
        if is_token_embd(&t.name) {
            continue;
        }
        let ne0 = t.dims[0] as usize;
        let nrpe = (t.dims.get(1).copied().unwrap_or(1) as usize).max(1);
        let nrows = (nelements(&t.dims).unwrap_or(0) / t.dims[0].max(1)) as usize;
        if imatrix::weights_for(im, &t.name, ne0, nrows / nrpe)?.is_none() {
            // llama-quantize: a tensor of a very low-bit format without an entry in the matrix is an error ("the result will be garbage")
            if let Some(Fmt::Dt(d)) = Fmt::from_id(t.to_id) {
                if rules::requires_imatrix(d, &t.name) && !iq_plant::a38_iqq_plant(31) {
                    return Err(coded("err_quant_imatrix_tensor_missing", &[&t.name], format!("The importance matrix has no data for tensor {}, and its very low-bit format needs it.", t.name)));
                }
            }
            if t.name != "output.weight" {
                missing += 1;
            }
        }
    }
    Ok(missing)
}

/// Re-encodes `rows` whole rows from `from` to `to`, splitting the rows among `threads` threads. The blocks are
/// independent, so the bytes do not depend on the thread count. `qw`: importance weights of the tensor (`ne0` per expert
/// matrix, expert-major); `first_row` is the index, in the tensor, of the first row of `input`, and `nrpe` the rows per expert
/// matrix: row r uses the weights of expert `r / nrpe`, as in llama.cpp (`imatrix_for_row`).
#[allow(clippy::too_many_arguments)]
fn convert_rows(from: Dtype, to: Dtype, ne0: usize, input: &[u8], output: &mut [u8], threads: usize, cancel: &AtomicBool, qw: Option<&[f32]>, first_row: usize, nrpe: usize) {
    let (rs, rd) = (kernels::row_size(from, ne0), kernels::row_size(to, ne0));
    let rows = input.len() / rs;
    let nt = threads.min(rows).max(1);
    let per = rows.div_ceil(nt);
    let work = |inb: &[u8], outb: &mut [u8], row0: usize| {
        let mut scratch = vec![0f32; ne0];
        for (k, (ri, ro)) in inb.chunks_exact(rs).zip(outb.chunks_exact_mut(rd)).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            dequant_row(from, ri, &mut scratch);
            if to == Dtype::F16 {
                for (x, o) in scratch.iter().zip(ro.chunks_exact_mut(2)) {
                    o.copy_from_slice(&crate::native::f16::f32_to_f16(*x).to_le_bytes());
                }
            } else {
                let w = qw.map(|q| {
                    let e = if plant(3) { k / nrpe.max(1) } else { (row0 + k) / nrpe.max(1) }; // planted 3: the row index is relative to the slab
                    &q[e * ne0..(e + 1) * ne0]
                });
                kernels::quantize_row_w(to, &scratch, w, ro);
            }
        }
    };
    if nt == 1 {
        work(input, output, first_row);
        return;
    }
    std::thread::scope(|s| {
        for (ci, (inb, outb)) in input.chunks(per * rs).zip(output.chunks_mut(per * rd)).enumerate() {
            let work = &work;
            s.spawn(move || work(inb, outb, first_row + ci * per));
        }
    });
}
