//! "Join into one file" (ROADMAP 137): a base GGUF plus one or more LoRA adapters, each with its scale, written as ONE new GGUF.
//!
//! Tensor by tensor, a slab of rows at a time: the model is never whole in memory (the adapters are). A tensor no adapter touches is copied
//! byte for byte. A touched row is decoded to float, gets `scale * B A` added (the same sum the engine makes at run time, moved into the
//! weights), and is written again in the type the base has there, with this program's own quantizer and the importance matrix when there is one,
//! or in a higher type when asked (`Q8_0`, `F16`; never a lower one). In a tensor whose type does not change, a row that no adapter
//! touches is copied as it is (an expert that was not trained, for example).
//!
//! Writing in a low-bit type again LOSES part of the change: a small adapter can move a weight by less than half a step of a 4-bit grid, and
//! then the rounding puts the old value back. So `run` measures, while it writes, how much of the change is really in the file
//! (`Report::kept`: 1 = all of it, 0 = none) and how big the rounding noise is next to it (`Report::noise`), and warns.
//!
//! The metadata of the base (tokenizer, chat template, licence) is copied byte for byte; `general.name` says that the file is joined, and
//! `buriti.joined_*` say from what. The output goes to `<output>.part`, renamed only when everything succeeded.

use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use serde::{Deserialize, Serialize};

use super::{cancelled, file_name_of, header, imatrix, io_err, kernels, nelements, norm_path, pad_to, part_path, rules, uses_weights, Fmt, PartGuard, Source};
use crate::{
    errcode::{coded, coded_owned},
    native::{
        gguf::{Dtype, Gguf},
        lora::{self, Adapter, Mat},
        quant::dequant_row,
    },
};

pub const KEY_PREFIX: &str = "buriti.joined_";
pub const KEY_BY: &str = "buriti.joined_by";
pub const KEY_BASE: &str = "buriti.joined_base";
pub const KEY_BASE_SHA256: &str = "buriti.joined_base_sha256";
pub const KEY_ADAPTERS: &str = "buriti.joined_adapters";
pub const KEY_TYPE: &str = "buriti.joined_type";
pub const KEY_IMATRIX: &str = "buriti.joined_imatrix";

/// Below this share of the change kept, the result carries a warning.
pub const KEPT_LOW: f64 = 0.8;

/// Test only: `BURITI_PLANT_A70_JOIN=<n>` plants bugs that the tests must catch.
/// 1 the person's scale is ignored, 2 k and v of a fused matrix are swapped, 3 the importance matrix is not used, 4 the name does not say
/// "joined", 5 only the first adapter is joined, 6 the row number is relative to the slab, 7 the loss is measured before the rounding,
/// 8 a cancelled run leaves its partial file, 9 the base of another adapter is accepted, 10 a join starts while a training runs, 11 a dead
/// child counts as a finished join, 12 a device of the network can start a join.
#[cfg(test)]
pub(crate) fn a70_join_plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A70_JOIN").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a70_join_plant(_n: u32) -> bool {
    false
}

/// The type of the tensors that change.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Target {
    /// the type each tensor has in the base
    #[serde(rename = "same")]
    Same,
    #[serde(rename = "Q8_0")]
    Q8,
    #[serde(rename = "F16")]
    F16,
}

impl Target {
    pub const ALL: [Target; 3] = [Target::Same, Target::Q8, Target::F16];

    pub fn name(self) -> &'static str {
        match self {
            Target::Same => "same",
            Target::Q8 => "Q8_0",
            Target::F16 => "F16",
        }
    }

    pub fn parse(s: &str) -> Result<Target, String> {
        let t = s.trim();
        if t.is_empty() {
            return Ok(Target::Same);
        }
        Target::ALL.into_iter().find(|x| x.name().eq_ignore_ascii_case(t) || x.name().replace('_', "").eq_ignore_ascii_case(t)).ok_or_else(|| {
            coded("err_lora_join_target", &[t], format!("Unknown type for the joined file: {t} (use same, Q8_0 or F16)."))
        })
    }

    /// The type a touched tensor of type `from` with rows of `ne0` values gets. `None`: this program cannot write it.
    fn of(self, from: Dtype, ne0: u64) -> Option<Dtype> {
        let float = matches!(from, Dtype::F32 | Dtype::F16 | Dtype::BF16);
        match self {
            Target::Same => (float || kernels::can_produce(from)).then_some(from),
            Target::Q8 if float || from == Dtype::Q8_0 => Some(from),
            Target::Q8 if ne0 % 32 == 0 => Some(Dtype::Q8_0),
            Target::Q8 => Some(Dtype::F16),
            Target::F16 if float => Some(from),
            Target::F16 => Some(Dtype::F16),
        }
    }
}

/// One adapter of the join.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Piece {
    pub path: PathBuf,
    pub scale: f32,
    /// the name written in the file
    pub label: String,
}

/// Everything a join needs (it travels to the child process as JSON).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spec {
    pub base: PathBuf,
    pub adapters: Vec<Piece>,
    pub output: PathBuf,
    pub target: Target,
    pub imatrix: Option<PathBuf>,
    pub imatrix_name: String,
    /// "" = not known
    pub base_sha256: String,
    /// 0 = all the threads of the processor
    pub threads: usize,
    /// values per slab of rows (0 = the default); only tests change it
    #[serde(default)]
    pub slab_elems: usize,
}

/// What a join would write, from the headers alone.
#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub changed: usize,
    pub copied: usize,
    /// the types the changed tensors get, each once
    pub types: Vec<String>,
    /// a changed tensor would be written in a format of 6 bits or less: part of the change will be lost
    pub lossy: bool,
    pub uses_imatrix: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub changed: usize,
    pub copied: usize,
    /// how much of the change is in the file: the projection of what changed on what should have changed (1 = all, 0 = nothing)
    pub kept: f64,
    /// the size of the rounding error next to the size of the change (0 = exact; above 1 the noise is bigger than the change)
    pub noise: f64,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

/// One change of a tensor: the rows from `first` on get `scale * B A`.
struct Change<'a> {
    first: usize,
    mat: &'a Mat,
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    from: Fmt,
    to: Fmt,
    from_bytes: u64,
    to_bytes: u64,
    touched: bool,
}

struct Work<'a> {
    tensors: Vec<Tensor>,
    changes: HashMap<String, Vec<Change<'a>>>,
}

fn load_adapters(spec: &Spec, base: &Gguf) -> Result<Vec<Adapter>, String> {
    if spec.adapters.is_empty() {
        return Err(coded("err_lora_join_none", &[], "Choose at least one adapter to join."));
    }
    if spec.adapters.len() > lora::MAX_ADAPTERS {
        return Err(coded_owned("err_lora_join_many", vec![lora::MAX_ADAPTERS.to_string()], format!("Too many adapters (at most {}).", lora::MAX_ADAPTERS)));
    }
    let mut out = Vec::new();
    for p in &spec.adapters {
        if !(p.scale.is_finite() && p.scale > 0.0 && p.scale <= lora::SCALE_MAX) {
            return Err(coded_owned("err_lora_join_scale", vec![lora::SCALE_MAX.to_string()], format!("The strength of an adapter must be above 0 and at most {}.", lora::SCALE_MAX)));
        }
        let scale = if a70_join_plant(1) { 1.0 } else { p.scale };
        out.push(lora::load(&p.path, base, scale)?);
        if a70_join_plant(5) {
            break;
        }
    }
    Ok(out)
}

fn work<'a>(src: &Source, adapters: &'a [Adapter], target: Target) -> Result<Work<'a>, String> {
    let mut changes: HashMap<String, Vec<Change<'a>>> = HashMap::new();
    for ad in adapters {
        for p in ad.parts(&src.gguf)? {
            changes.entry(p.tensor).or_default().push(Change { first: p.first_row, mat: p.mat });
        }
    }
    let mut tensors = Vec::with_capacity(src.hdr.tensors.len());
    let mut found = 0;
    for t in &src.hdr.tensors {
        let from = Fmt::from_id(t.ty).expect("checked in Source::open");
        let n = nelements(&t.dims).expect("checked in Source::open");
        let from_bytes = from.bytes(n).expect("checked in Source::open");
        let touched = changes.get(&t.name);
        let to = match (touched, from) {
            (None, f) => f,
            (Some(list), Fmt::Dt(d)) => {
                found += 1;
                let rows = n / t.dims[0].max(1);
                if list.iter().any(|c| c.mat.in_dim as u64 != t.dims[0] || (c.first + c.mat.out_dim) as u64 > rows) {
                    return Err(bad_shape(&t.name));
                }
                Fmt::Dt(target.of(d, t.dims[0]).ok_or_else(|| {
                    coded_owned("err_lora_join_type", vec![from.name(), t.name.clone()], format!("This program cannot write the format {} again (tensor {}). Choose Q8_0 or F16 for the parts that change.", from.name(), t.name))
                })?)
            }
            (Some(_), _) => return Err(bad_shape(&t.name)),
        };
        let to_bytes = to.bytes(n).ok_or_else(|| bad_shape(&t.name))?;
        tensors.push(Tensor { name: t.name.clone(), dims: t.dims.clone(), from, to, from_bytes, to_bytes, touched: touched.is_some() });
    }
    if found != changes.len() || found == 0 {
        let lost = changes.keys().find(|k| !tensors.iter().any(|t| t.name == **k)).cloned().unwrap_or_default();
        return Err(coded_owned("err_lora_missing_tensor", vec![lost.clone()], format!("The model has no tensor {lost}, which the adapter changes.")));
    }
    Ok(Work { tensors, changes })
}

fn bad_shape(name: &str) -> String {
    coded("err_lora_shape", &[name], format!("The adapter tensor {name} has an inconsistent shape for this model."))
}

/// `label` or `label x0.5`, joined with ", ".
fn adapters_text(spec: &Spec) -> String {
    spec.adapters.iter().map(|p| if p.scale == 1.0 { p.label.clone() } else { format!("{} x{}", p.label, p.scale) }).collect::<Vec<_>>().join(", ")
}

/// The metadata of the output: the entries of the base as they are, the name with "joined", the type when it went up, and where it came from.
fn entries(src: &Source, spec: &Spec, w: &Work) -> Vec<Vec<u8>> {
    let b = &src.gguf.mmap;
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(src.hdr.kvs.len() + 8);
    let retyped = w.tensors.iter().any(|t| t.touched && t.to != t.from);
    let mut before = String::new(); // a base that was itself joined: its adapters stay in the list
    let (mut named, mut quant_version) = (false, false);
    let with = adapters_text(spec);
    let title = |name: &str| if a70_join_plant(4) { name.to_string() } else { format!("{name} (joined with {with})") };
    for kv in &src.hdr.kvs {
        match kv.key.as_str() {
            KEY_ADAPTERS => before = header::string_value(b, kv).unwrap_or_default(),
            k if k.starts_with(KEY_PREFIX) => {}
            "general.name" if kv.value_type == 8 => {
                named = true;
                out.push(header::kv_str(&kv.key, &title(&header::string_value(b, kv).unwrap_or_default())));
            }
            "general.file_type" if retyped => out.push(header::kv_u32(&kv.key, if spec.target == Target::F16 { 1 } else { 7 })),
            k => {
                quant_version |= k == "general.quantization_version";
                out.push(b[kv.start..kv.end].to_vec());
            }
        }
    }
    let base_name = file_name_of(&spec.base);
    if !named {
        out.push(header::kv_str("general.name", &title(base_name.trim_end_matches(".gguf"))));
    }
    if !quant_version && w.tensors.iter().any(|t| t.to.quantized()) {
        out.push(header::kv_u32("general.quantization_version", 2));
    }
    let all = if before.is_empty() { with } else { format!("{before}, {with}") };
    out.push(header::kv_str(KEY_BY, &format!("Buriti {}", env!("CARGO_PKG_VERSION"))));
    out.push(header::kv_str(KEY_BASE, &base_name));
    out.push(header::kv_str(KEY_BASE_SHA256, &spec.base_sha256));
    out.push(header::kv_str(KEY_ADAPTERS, &all));
    out.push(header::kv_str(KEY_TYPE, spec.target.name()));
    out.push(header::kv_str(KEY_IMATRIX, if spec.imatrix.is_some() { &spec.imatrix_name } else { "" }));
    out
}

fn out_header(src: &Source, spec: &Spec, w: &Work) -> (Vec<u8>, u64) {
    let mut off = 0u64;
    let mut list = Vec::with_capacity(w.tensors.len());
    for t in &w.tensors {
        list.push(header::OutTensor { name: &t.name, dims: &t.dims, ty: t.to.id(), offset: off });
        off += pad_to(t.to_bytes, src.alignment);
    }
    let h = header::build(src.hdr.version, &entries(src, spec, w), &list, src.alignment);
    let total = h.len() as u64 + off;
    (h, total)
}

/// Is the format so coarse that a small change does not survive the rounding whole?
fn coarse(f: Fmt) -> bool {
    f.quantized() && f != Fmt::Dt(Dtype::Q8_0)
}

/// The refusal for a format that needs an importance matrix when none was given.
fn needs_imatrix(w: &Work) -> Option<String> {
    let t = w.tensors.iter().find(|t| t.touched && matches!(t.to, Fmt::Dt(d) if rules::requires_imatrix(d, &t.name)))?;
    Some(coded_owned(
        "err_lora_join_needs_imatrix",
        vec![t.to.name()],
        format!("This model uses the format {}, which can only be written with an importance matrix. Choose one made for this model, or write the parts that change in Q8_0.", t.to.name()),
    ))
}

/// What a join would write. Reads the header of the base and the adapters; nothing is written.
pub fn plan(spec: &Spec) -> Result<Plan, String> {
    let src = Source::open(&spec.base)?;
    let ads = load_adapters(spec, &src.gguf)?;
    let w = work(&src, &ads, spec.target)?;
    if spec.imatrix.is_none() {
        if let Some(e) = needs_imatrix(&w) {
            return Err(e);
        }
    }
    let (_, output_bytes) = out_header(&src, spec, &w);
    let changed: Vec<&Tensor> = w.tensors.iter().filter(|t| t.touched).collect();
    let mut types: Vec<String> = Vec::new();
    for t in &changed {
        if !types.contains(&t.to.name()) {
            types.push(t.to.name());
        }
    }
    Ok(Plan {
        input_bytes: src.len,
        output_bytes,
        changed: changed.len(),
        copied: w.tensors.len() - changed.len(),
        types,
        lossy: changed.iter().any(|t| coarse(t.to)),
        uses_imatrix: changed.iter().any(|t| uses_weights(t.to.id())),
    })
}

/// Sums over the values written: the squared change, the squared rounding error, and the product of the change wanted and the change made.
#[derive(Clone, Copy, Default)]
struct Sums {
    want2: f64,
    err2: f64,
    dot: f64,
    bad: bool,
}

impl Sums {
    fn add(&mut self, o: Sums) {
        self.want2 += o.want2;
        self.err2 += o.err2;
        self.dot += o.dot;
        self.bad |= o.bad;
    }
}

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16 // to the nearest, ties to even
}

fn encode_row(to: Dtype, x: &[f32], w: Option<&[f32]>, out: &mut [u8]) {
    match to {
        Dtype::F32 => x.iter().zip(out.chunks_exact_mut(4)).for_each(|(v, o)| o.copy_from_slice(&v.to_le_bytes())),
        Dtype::F16 => x.iter().zip(out.chunks_exact_mut(2)).for_each(|(v, o)| o.copy_from_slice(&crate::native::f16::f32_to_f16(*v).to_le_bytes())),
        Dtype::BF16 => x.iter().zip(out.chunks_exact_mut(2)).for_each(|(v, o)| o.copy_from_slice(&bf16_bits(*v).to_le_bytes())),
        _ => kernels::quantize_row_w(to, x, w, out),
    }
}

/// The formats and the shape of the tensor whose rows are joined.
struct Rows<'a> {
    from: Dtype,
    to: Dtype,
    ne0: usize,
    /// rows of one expert matrix (a dense tensor is one matrix) and the importance weights, `ne0` per expert
    per_expert: usize,
    weights: Option<&'a [f32]>,
    changes: &'a [Change<'a>],
}

impl Rows<'_> {
    /// Joins whole rows; `first` is the number, in the tensor, of the first row of `input`. A row is worked out alone, so the bytes do not
    /// depend on the number of threads nor on the size of the slab.
    fn join(&self, input: &[u8], output: &mut [u8], first: usize, threads: usize, cancel: &AtomicBool) -> Sums {
        let (rs, rd) = (kernels::row_size(self.from, self.ne0), kernels::row_size(self.to, self.ne0));
        let rows = input.len() / rs;
        let nt = threads.min(rows).max(1);
        if nt == 1 {
            return self.join_some(input, output, first, cancel);
        }
        let per = rows.div_ceil(nt);
        let mut all = Sums::default();
        std::thread::scope(|s| {
            let hs: Vec<_> = input
                .chunks(per * rs)
                .zip(output.chunks_mut(per * rd))
                .enumerate()
                .map(|(i, (a, b))| s.spawn(move || self.join_some(a, b, first + i * per, cancel)))
                .collect();
            for h in hs {
                match h.join() {
                    Ok(x) => all.add(x),
                    Err(p) => std::panic::resume_unwind(p),
                }
            }
        });
        all
    }

    fn join_some(&self, input: &[u8], output: &mut [u8], first: usize, cancel: &AtomicBool) -> Sums {
        let n = self.ne0;
        let (rs, rd) = (kernels::row_size(self.from, n), kernels::row_size(self.to, n));
        let (mut old, mut delta, mut new, mut back) = (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        let mut sums = Sums::default();
        for (k, (ri, ro)) in input.chunks_exact(rs).zip(output.chunks_exact_mut(rd)).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return sums;
            }
            let r = if a70_join_plant(6) { k } else { first + k };
            let mut hit = false;
            delta.fill(0.0);
            for c in self.changes.iter().filter(|c| r >= c.first && r < c.first + c.mat.out_dim) {
                hit = true;
                let m = c.mat;
                let b = &m.b[(r - c.first) * m.rank..(r - c.first + 1) * m.rank];
                for (j, bj) in b.iter().enumerate() {
                    let s = m.scale * bj;
                    delta.iter_mut().zip(&m.a[j * n..(j + 1) * n]).for_each(|(d, a)| *d += s * a);
                }
            }
            if !hit && self.from == self.to {
                ro.copy_from_slice(ri);
                continue;
            }
            dequant_row(self.from, ri, &mut old);
            new.iter_mut().zip(old.iter().zip(&delta)).for_each(|(o, (w, d))| *o = w + d);
            if new.iter().any(|v| !v.is_finite()) {
                sums.bad = true;
                return sums;
            }
            let e = r / self.per_expert.max(1);
            encode_row(self.to, &new, self.weights.map(|q| &q[e * n..(e + 1) * n]), ro);
            dequant_row(self.to, ro, &mut back);
            if a70_join_plant(7) {
                back.copy_from_slice(&new);
            }
            for i in 0..n {
                let (d, got) = (delta[i] as f64, back[i] as f64);
                sums.want2 += d * d;
                sums.err2 += (got - new[i] as f64).powi(2);
                sums.dot += d * (got - old[i] as f64);
            }
        }
        sums
    }
}

/// Writes the joined file. `on(done, total)` counts bytes of the base read. Any error, and a cancel, delete the partial file.
pub fn run(spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(u64, u64)) -> Result<Report, String> {
    let t0 = Instant::now();
    if norm_path(&spec.base) == norm_path(&spec.output) {
        return Err(coded("err_quant_same_file", &[], "The output file must be different from the input file."));
    }
    if spec.output.exists() {
        let p = spec.output.display().to_string();
        return Err(coded_owned("err_quant_output_exists", vec![p.clone()], format!("The output file already exists: {p}")));
    }
    let src = Source::open(&spec.base)?;
    let ads = load_adapters(spec, &src.gguf)?;
    let w = work(&src, &ads, spec.target)?;
    let im = match &spec.imatrix {
        Some(p) => {
            let m = imatrix::read(p)?;
            m.check_finite()?;
            Some(m)
        }
        None => match needs_imatrix(&w) {
            Some(e) => return Err(e),
            None => None,
        },
    };
    let threads = if spec.threads == 0 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) } else { spec.threads }.clamp(1, 256);
    let slab = if spec.slab_elems == 0 { 4 << 20 } else { spec.slab_elems };

    let part = part_path(&spec.output);
    let mut guard = PartGuard { path: part.clone(), armed: !a70_join_plant(8) };
    let mut out = BufWriter::with_capacity(1 << 20, File::create(&part).map_err(io_err)?);
    let (head, want_len) = out_header(&src, spec, &w);
    out.write_all(&head).map_err(io_err)?;
    let mut f = File::open(&spec.base).map_err(io_err)?;
    let total: u64 = w.tensors.iter().map(|t| t.from_bytes).sum();
    let mut done = 0u64;
    let mut sums = Sums::default();
    on(0, total);
    for (t, raw) in w.tensors.iter().zip(&src.hdr.tensors) {
        f.seek(SeekFrom::Start(src.hdr.data_start as u64 + raw.offset)).map_err(io_err)?;
        match (w.changes.get(&t.name), t.from, t.to) {
            (Some(list), Fmt::Dt(from), Fmt::Dt(to)) => {
                let ne0 = t.dims[0] as usize;
                let nrows = (nelements(&t.dims).unwrap_or(0) / t.dims[0].max(1)) as usize;
                let per_expert = (t.dims.get(1).copied().unwrap_or(1) as usize).max(1);
                let weights = match (&im, uses_weights(t.to.id())) {
                    (Some(m), true) if !a70_join_plant(3) => imatrix::weights_for(m, &t.name, ne0, nrows / per_expert)?,
                    _ => None,
                };
                if weights.is_none() && rules::requires_imatrix(to, &t.name) {
                    return Err(coded("err_quant_imatrix_tensor_missing", &[&t.name], format!("The importance matrix has no data for tensor {}, and its very low-bit format needs it.", t.name)));
                }
                let rows = Rows { from, to, ne0, per_expert, weights: weights.as_deref(), changes: list };
                let (rs, rd) = (kernels::row_size(from, ne0), kernels::row_size(to, ne0));
                let step = (slab / ne0.max(1)).clamp(1, nrows.max(1));
                let (mut a, mut b) = (vec![0u8; step * rs], vec![0u8; step * rd]);
                let mut r = 0;
                while r < nrows {
                    let n = step.min(nrows - r);
                    f.read_exact(&mut a[..n * rs]).map_err(io_err)?;
                    let s = rows.join(&a[..n * rs], &mut b[..n * rd], r, threads, cancel);
                    if cancel.load(Ordering::Relaxed) {
                        return Err(cancelled());
                    }
                    if s.bad {
                        return Err(coded("err_lora_nonfinite", &[], "The adapter contains values that are not finite numbers."));
                    }
                    sums.add(s);
                    out.write_all(&b[..n * rd]).map_err(io_err)?;
                    r += n;
                    done += (n * rs) as u64;
                    on(done, total);
                }
            }
            _ => {
                let mut left = t.from_bytes;
                let mut buf = vec![0u8; (4u64 << 20).min(left.max(1)) as usize];
                while left > 0 {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(cancelled());
                    }
                    let n = (buf.len() as u64).min(left) as usize;
                    f.read_exact(&mut buf[..n]).map_err(io_err)?;
                    out.write_all(&buf[..n]).map_err(io_err)?;
                    left -= n as u64;
                    done += n as u64;
                    on(done, total);
                }
            }
        }
        let pad = (pad_to(t.to_bytes, src.alignment) - t.to_bytes) as usize;
        out.write_all(&vec![0u8; pad]).map_err(io_err)?;
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(cancelled());
    }
    out.flush().map_err(io_err)?;
    let file = out.into_inner().map_err(|e| io_err(e.into_error()))?;
    file.sync_all().map_err(io_err)?;
    let written = file.metadata().map_err(io_err)?.len();
    drop(file);
    if written != want_len {
        return Err(coded("err_quant_size_mismatch", &[], "The converted file has an unexpected size; it was discarded."));
    }
    std::fs::rename(&part, &spec.output).map_err(io_err)?;
    guard.armed = false;

    let (kept, noise) = if sums.want2 > 0.0 { (sums.dot / sums.want2, (sums.err2 / sums.want2).sqrt()) } else { (1.0, 0.0) };
    let mut warnings = Vec::new();
    if kept < KEPT_LOW {
        let pct = format!("{:.0}", (kept * 100.0).clamp(0.0, 100.0));
        warnings.push(coded_owned("warn_lora_join_lost", vec![pct.clone()], format!("Only {pct}% of what the adapter changes is in the joined file: the format of the base rounds small changes away. Join again with the changed parts in Q8_0.")));
    }
    let changed = w.tensors.iter().filter(|t| t.touched).count();
    Ok(Report { input_bytes: src.len, output_bytes: written, changed, copied: w.tensors.len() - changed, kept, noise, elapsed_ms: t0.elapsed().as_millis() as u64, warnings })
}

/// What a joined file says about itself (`None` = it was not joined here). Reads only the header.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Joined {
    pub by: String,
    pub base: String,
    pub base_sha256: String,
    pub adapters: String,
    #[serde(rename = "type")]
    pub target: String,
    pub imatrix: String,
}

pub(super) fn from_header(b: &[u8], h: &header::RawHeader) -> Option<Joined> {
    let get = |k: &str| h.kvs.iter().find(|kv| kv.key == k).and_then(|kv| header::string_value(b, kv));
    Some(Joined {
        by: get(KEY_BY)?,
        base: get(KEY_BASE)?,
        base_sha256: get(KEY_BASE_SHA256).unwrap_or_default(),
        adapters: get(KEY_ADAPTERS).unwrap_or_default(),
        target: get(KEY_TYPE).unwrap_or_default(),
        imatrix: get(KEY_IMATRIX).unwrap_or_default(),
    })
}

/// `from_header` of the file at `path`.
pub fn joined(path: &Path) -> Option<Joined> {
    super::prov::with_header(path, from_header)
}
