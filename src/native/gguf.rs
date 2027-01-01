//! Leitor de arquivos GGUF (v2/v3): metadados + tabela de tensores, com os dados mapeados em memória.
//! Todo acesso é checado contra o tamanho do arquivo (um GGUF malformado dá erro, nunca pânico/OOB).

use std::{collections::HashMap, fs::File, path::Path};

use memmap2::Mmap;

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    A(Vec<Value>),
    /// a long array of numbers, kept as the bytes of the file (`COMPACT_FROM`): `as_arr` is `None`, read it with `map_arr`
    N(NumArr),
}

/// A long numeric array of the metadata (scores, token types, a character map): 1 to 8 bytes per element instead of the 32 of a `Value`.
#[derive(Clone)]
pub struct NumArr {
    /// the GGUF value type of the elements (0 to 7, 10 to 12)
    ty: u32,
    raw: Box<[u8]>,
}

impl std::fmt::Debug for NumArr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{} numbers]", self.len())
    }
}

/// Bytes of one element of a numeric GGUF value type; `None` for strings, arrays and unknown types.
fn num_size(ty: u32) -> Option<usize> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

impl NumArr {
    pub fn len(&self) -> usize {
        self.raw.len() / num_size(self.ty).unwrap_or(1)
    }
    fn get(&self, i: usize) -> Option<Value> {
        let n = num_size(self.ty)?;
        let mut r = Rd { b: self.raw.get(i.checked_mul(n)?..)?, p: 0, elems: 0 };
        r.value(self.ty, 0).ok()
    }
    /// Every element as a `Value`, one at a time.
    pub fn iter(&self) -> impl Iterator<Item = Value> + '_ {
        (0..self.len()).filter_map(|i| self.get(i))
    }
}

impl Value {
    /// Every element of an array, long or short, through `f`; `None` when this is not an array.
    pub fn map_arr<T>(&self, mut f: impl FnMut(&Value) -> T) -> Option<Vec<T>> {
        match self {
            Value::A(a) => Some(a.iter().map(f).collect()),
            Value::N(n) => Some(n.iter().map(|v| f(&v)).collect()),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F(v) => Some(*v),
            Value::U(v) => Some(*v as f64),
            Value::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::B(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::S(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::A(a) => Some(a),
            _ => None,
        }
    }
}

/// Tipos de tensor suportados pelo motor próprio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4K,
    Q6K,
    // a ordem importa: o índice (`as usize`) é usado nos contadores de diagnóstico (`Dtype::COUNT`)
    Q4_1,
    Q5_1,
    Q5K,
    BF16,
    // MXFP4 (`mxfp4.rs`); it must stay before `Q2K` (`is_ik` is `>= Q2K`)
    MXFP4,
    // Q1_0, Q2_0 and PTQ1_0 (`lowbit.rs`, ggml 41, 42 and 143); they must stay before `Q2K` too (`is_ik` is `>= Q2K`)
    Q1_0,
    Q2_0,
    PTQ1_0,
    // PQ2_0 (`lowbit.rs`, type 142 of the PrismML fork of llama.cpp: Q2_0 with one scale per 128 weights); before `Q2K` too
    PQ2_0,
    // TQ1_0 and TQ2_0 (`lowbit.rs`, ggml 34 and 35: ternary, blocks of 256); before `Q2K` too
    TQ1_0,
    TQ2_0,
    // NVFP4 (`nvfp4.rs`, ggml 40); it must stay before `Q2K` too (`is_ik` is `>= Q2K`)
    NVFP4,
    // Q2_K, Q3_K e a familia IQ (`quant_ik.rs`); todos a partir de `Q2K`
    Q2K,
    Q3K,
    IQ4NL,
    IQ4XS,
    IQ3XXS,
    IQ3S,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ1S,
    IQ1M,
}

impl Dtype {
    pub const COUNT: usize = 30;
    pub const NAMES: [&'static str; Dtype::COUNT] = [
        "F32", "F16", "Q4_0", "Q5_0", "Q8_0", "Q4_K", "Q6_K", "Q4_1", "Q5_1", "Q5_K", "BF16", "MXFP4", "Q1_0", "Q2_0", "PTQ1_0", "PQ2_0", "TQ1_0", "TQ2_0", "NVFP4", "Q2_K", "Q3_K",
        "IQ4_NL", "IQ4_XS",
        "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M",
    ];

    /// Q2_K, Q3_K ou um formato IQ (decodificados e multiplicados em `quant_ik.rs`).
    #[inline]
    pub fn is_ik(self) -> bool {
        self as usize >= Dtype::Q2K as usize
    }

    /// The ggml type id stored in a GGUF tensor-info entry (inverse of `from_ggml`).
    #[allow(dead_code)] // used by `GgufBuilder` (hfmodel) and the tests
    pub fn ggml_id(self) -> u32 {
        match self {
            Dtype::F32 => 0,
            Dtype::F16 => 1,
            Dtype::Q4_0 => 2,
            Dtype::Q4_1 => 3,
            Dtype::Q5_0 => 6,
            Dtype::Q5_1 => 7,
            Dtype::Q8_0 => 8,
            Dtype::Q2K => 10,
            Dtype::Q3K => 11,
            Dtype::Q4K => 12,
            Dtype::Q5K => 13,
            Dtype::Q6K => 14,
            Dtype::IQ2XXS => 16,
            Dtype::IQ2XS => 17,
            Dtype::IQ3XXS => 18,
            Dtype::IQ1S => 19,
            Dtype::IQ4NL => 20,
            Dtype::IQ3S => 21,
            Dtype::IQ2S => 22,
            Dtype::IQ4XS => 23,
            Dtype::IQ1M => 29,
            Dtype::BF16 => 30,
            Dtype::TQ1_0 => 34,
            Dtype::TQ2_0 => 35,
            Dtype::MXFP4 => 39,
            Dtype::NVFP4 => 40,
            Dtype::Q1_0 => 41,
            Dtype::Q2_0 => 42,
            Dtype::PTQ1_0 => 143,
            Dtype::PQ2_0 => 142,
        }
    }

    pub(super) fn from_ggml(t: u32) -> Option<Dtype> {
        Some(match t {
            0 => Dtype::F32,
            1 => Dtype::F16,
            2 => Dtype::Q4_0,
            3 => Dtype::Q4_1,
            6 => Dtype::Q5_0,
            7 => Dtype::Q5_1,
            8 => Dtype::Q8_0,
            10 => Dtype::Q2K,
            11 => Dtype::Q3K,
            12 => Dtype::Q4K,
            13 => Dtype::Q5K,
            14 => Dtype::Q6K,
            // 15 e o Q8_K: formato interno de ativacao do ggml, nunca de pesos
            16 => Dtype::IQ2XXS,
            17 => Dtype::IQ2XS,
            18 => Dtype::IQ3XXS,
            19 => Dtype::IQ1S,
            20 => Dtype::IQ4NL,
            21 => Dtype::IQ3S,
            22 => Dtype::IQ2S,
            23 => Dtype::IQ4XS,
            29 => Dtype::IQ1M,
            30 => Dtype::BF16,
            34 => Dtype::TQ1_0,
            35 => Dtype::TQ2_0,
            39 => Dtype::MXFP4,
            40 => Dtype::NVFP4,
            41 => Dtype::Q1_0,
            42 => Dtype::Q2_0,
            142 => Dtype::PQ2_0,
            143 => Dtype::PTQ1_0,
            _ => return None,
        })
    }

    /// (elementos por bloco, bytes por bloco)
    pub fn block(self) -> (usize, usize) {
        match self {
            Dtype::F32 => (1, 4),
            Dtype::F16 | Dtype::BF16 => (1, 2),
            Dtype::Q4_0 => (32, 18),
            Dtype::Q4_1 => (32, 20),
            Dtype::Q5_0 => (32, 22),
            Dtype::Q5_1 => (32, 24),
            Dtype::Q8_0 => (32, 34),
            Dtype::MXFP4 => (32, 17),
            // 4 UE4M3 sub-block scales + 32 bytes of E2M1 nibbles for 64 weights (ggml-common.h `block_nvfp4`)
            Dtype::NVFP4 => (64, 36),
            Dtype::Q1_0 => (128, 18),
            Dtype::Q2_0 => (64, 18),
            Dtype::PTQ1_0 => (128, 28),
            Dtype::PQ2_0 => (128, 34),
            // ggml-common.h `block_tq1_0` (qs[48], qh[4], d) and `block_tq2_0` (qs[64], d)
            Dtype::TQ1_0 => (256, 54),
            Dtype::TQ2_0 => (256, 66),
            Dtype::Q4K => (256, 144),
            Dtype::Q5K => (256, 176),
            Dtype::Q6K => (256, 210),
            Dtype::Q2K => (256, 84),
            Dtype::Q3K => (256, 110),
            Dtype::IQ4NL => (32, 18),
            Dtype::IQ4XS => (256, 136),
            Dtype::IQ3XXS => (256, 98),
            Dtype::IQ3S => (256, 110),
            Dtype::IQ2XXS => (256, 66),
            Dtype::IQ2XS => (256, 74),
            Dtype::IQ2S => (256, 82),
            Dtype::IQ1S => (256, 50),
            Dtype::IQ1M => (256, 56),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    /// offset absoluto dentro do arquivo
    pub offset: usize,
}

/// The bytes behind a `Gguf`: a mapped file, or a buffer built in memory (a model folder from Hugging Face / MLX, see
/// `crate::hfmodel`). Both deref to `[u8]`, so every consumer indexes `gguf.mmap[..]` the same way.
#[allow(dead_code)] // `Owned` is built by `hfmodel` (wired by the MLX tasks) and by the tests
pub enum Backing {
    Map(Mmap),
    Owned(Vec<u8>),
    /// the shards of a split model mapped one after the other into one range (`splitmap.rs`); absolute offsets index it like a file
    Split(super::splitmap::SplitMap),
}

impl std::ops::Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Backing::Map(m) => m,
            Backing::Owned(v) => v,
            Backing::Split(m) => m,
        }
    }
}

impl Backing {
    /// True for a mapped file (the OS-level page advice of `release_pages` only makes sense for those).
    pub fn is_map(&self) -> bool {
        matches!(self, Backing::Map(_) | Backing::Split(_))
    }
}

pub struct Gguf {
    /// name kept from the mmap-only days: it is a `Backing` now (derefs to `[u8]`)
    pub mmap: Backing,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    /// the shards of a split model (empty for a single file); `TensorInfo.offset` is absolute into `mmap`, `shard_of` says whose it is
    pub shards: Vec<ShardInfo>,
    /// expert cache and prefetch state of a MoE (`moe_stream.rs`), created on first use
    pub(crate) moe_stream: std::sync::OnceLock<crate::native::model::moe_stream::Stream>,
    /// layer streaming state of a dense model (`layer_stream.rs`, P12), created at load only when the setting asks for it
    pub(crate) lstream: std::sync::OnceLock<crate::native::model::layer_stream::State>,
    /// how the loaded chat model reads its prompts on a Mac (`macauto.rs`, a72); the default leaves the choice to the process, as before
    pub(crate) mac_read: crate::native::model::macauto::Slot,
}

/// One shard of a split model inside the single range of `Backing::Split`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    pub name: String,
    /// where the shard's file starts in `Gguf::mmap`
    pub base: usize,
    /// the file's length
    pub len: usize,
    pub n_tensors: usize,
}

/// The parsed header of one GGUF file: metadata, the tensor table (offsets relative to the data area) and where the data starts.
pub(super) struct Header {
    pub meta: HashMap<String, Value>,
    pub infos: Vec<(String, Vec<usize>, u32, usize)>,
    pub data_start: usize,
}

/// Elements of all metadata arrays of one file together (about 32 bytes of memory each). A real vocabulary with its scores, types and merges
/// is around 1 to 2 million elements; 4 million leaves room and bounds the memory the arrays can take to about 128 MB. (A judgement call.)
pub(crate) const MAX_META_ELEMS: u64 = 4_000_000;

/// Numeric arrays of the top level with at least this many elements are kept as bytes (`Value::N`). Lists with one entry per layer or per
/// dimension are far shorter and stay `Value::A`, which is what their readers expect.
pub(crate) const COMPACT_FROM: usize = 4096;

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
    /// metadata array elements counted so far
    elems: u64,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("GGUF truncated or corrupted")?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        if n > 1 << 28 {
            return Err("huge string in the GGUF".into());
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    fn value(&mut self, ty: u32, depth: u8) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U(self.u8()? as u64),
            1 => Value::I(self.u8()? as i8 as i64),
            2 => Value::U(self.u16()? as u64),
            3 => Value::I(self.u16()? as i16 as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_bits(self.u32()?) as f64),
            7 => Value::B(self.u8()? != 0),
            8 => Value::S(self.string()?),
            9 => {
                if depth > 2 {
                    return Err("arrays nested too deep in the GGUF".into());
                }
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if n > 50_000_000 {
                    return Err("huge array in the GGUF".into());
                }
                // PARSE-03: an array of `n` elements takes at least `n * (smallest element)` bytes of the file, and an element of a
                // string or a short array becomes a 32-byte `Value` in memory: refuse a claim the rest of the file cannot hold BEFORE allocating, and bound the total of all arrays.
                let min_el: usize = match et {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4 | 5 | 6 => 4,
                    10 | 11 | 12 => 8,
                    8 => 8,
                    9 => 12,
                    _ if n == 0 => 1,
                    _ => return Err(format!("unknown GGUF metadata type: {et}")),
                };
                let remaining = self.b.len() - self.p;
                if n.saturating_mul(min_el) > remaining && !crate::fsafe::a39_plant(30) {
                    return Err("the GGUF array is larger than the file".into());
                }
                self.elems = self.elems.saturating_add(n as u64);
                if self.elems > MAX_META_ELEMS && !crate::fsafe::a39_plant(31) {
                    return Err("the GGUF metadata arrays hold too many elements".into());
                }
                if let Some(size) = num_size(et).filter(|_| depth == 0 && n >= COMPACT_FROM && !crate::hardening::plant_a63(8)) {
                    let len = n.checked_mul(size).ok_or("huge array in the GGUF")?;
                    return Ok(Value::N(NumArr { ty: et, raw: self.take(len)?.into() }));
                }
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::A(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_bits(self.u64()?)),
            _ => return Err(format!("unknown GGUF metadata type: {ty}")),
        })
    }
}

/// Reads the header of the GGUF in `b`: magic, version, metadata, tensor table. Every access is bounds-checked.
pub(super) fn parse_header(b: &[u8]) -> Result<Header, String> {
    let mut r = Rd { b, p: 0, elems: 0 };
    if r.take(4)? != b"GGUF" {
        return Err(crate::errcode::coded("err_not_gguf_file", &[], "not a GGUF file"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(crate::errcode::coded("err_gguf_version", &[&version.to_string()], format!("unsupported GGUF version: {version}")));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;
    if n_tensors > 1_000_000 || n_kv > 1_000_000 {
        return Err("invalid GGUF header".into());
    }

    let mut meta = HashMap::new();
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        meta.insert(key, r.value(ty, 0)?);
    }

    let mut infos = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()? as usize;
        if nd == 0 || nd > 4 {
            return Err("tensor with invalid dimensions".into());
        }
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u64()? as usize);
        }
        let ggml_type = r.u32()?;
        let off = r.u64()? as usize;
        // SUP-17: no reader further on may meet a size that wraps around (whether the data is really there is checked by each of them)
        let (per_block, block_bytes) = Dtype::from_ggml(ggml_type).map_or((1, 8), Dtype::block);
        let bytes = dims.iter().try_fold(1usize, |a, d| a.checked_mul(*d)).and_then(|n| n.div_ceil(per_block).checked_mul(block_bytes));
        if bytes.and_then(|n| n.checked_add(off)).is_none() && !crate::hardening::plant_a63(18) {
            return Err(format!("tensor {name}: impossible size"));
        }
        infos.push((name, dims, ggml_type, off));
    }

    let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32).max(1) as usize;
    let data_start = r.p.div_ceil(align) * align;
    Ok(Header { meta, infos, data_start })
}

impl Gguf {
    /// Opens a model file. A split model (`name-00001-of-0000N.gguf`, any shard's name) opens EVERY shard of the set from the
    /// same folder and answers as one model (`gguf_split.rs`); a single file behaves exactly as before.
    pub fn open(path: &Path) -> Result<Gguf, String> {
        Self::open_file(path, true)
    }

    /// `open` for a caller that is about to COMPUTE over the weights (a loader): the file is read in order first when that pays
    /// (`readahead::before_use`, a75). Never for code that reads only the header or the metadata (lists, plans, fit).
    pub fn open_weights(path: &Path) -> Result<Gguf, String> {
        super::readahead::before_use(path);
        Self::open(path)
    }

    /// Like `open`, but a split model gives only the header and tensors of THE FILE NAMED (its first shard: the metadata, no
    /// other shard is opened). For code that reads metadata only (fit, plans); never hand it to the loader.
    pub fn open_header(path: &Path) -> Result<Gguf, String> {
        Self::open_file(path, false)
    }

    fn open_file(path: &Path, follow_split: bool) -> Result<Gguf, String> {
        let file = File::open(path).map_err(|e| crate::errcode::coded("err_open_model", &[&e.to_string()], format!("could not open the model: {e}")))?;
        // SAFETY: o arquivo é só lido; se outro processo o truncar durante o uso, o SO pode
        // gerar um erro de acesso — risco aceito (mesmo comportamento do llama.cpp).
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;

        let h = parse_header(&mmap)?;
        // a split model (llama.cpp gguf-split, D131): the other shards are opened and mapped behind the same view
        if follow_split {
            if let Some(n) = h.meta.get("split.count").and_then(Value::as_u64).filter(|n| *n > 1) {
                drop(mmap);
                return super::gguf_split::open_set(path, n);
            }
        }
        let Header { meta, infos, data_start } = h;
        let tensors = infos
            .into_iter()
            // saturado: um offset absurdo (arquivo malformado) cai na checagem de limites, sem estouro
            .map(|(n, dims, ggml_type, off)| (n, TensorInfo { dims, ggml_type, offset: data_start.saturating_add(off) }))
            .collect::<HashMap<_, _>>();

        Ok(Gguf { mmap: Backing::Map(mmap), meta, tensors, shards: Vec::new(), moe_stream: Default::default(), lstream: Default::default(), mac_read: Default::default() })
    }

    /// Which shard (index into `shards`) holds the bytes of this tensor; 0 for a single file.
    #[allow(dead_code)]
    pub fn shard_of(&self, info: &TensorInfo) -> usize {
        self.shards.iter().rposition(|s| s.base <= info.offset).unwrap_or(0)
    }

    /// A GGUF held in memory. `tensors[..].offset` are ABSOLUTE offsets into `data` (as after `open`).
    #[allow(dead_code)] // used by `GgufBuilder` and the tests until `hfmodel` is wired
    pub fn from_parts(meta: HashMap<String, Value>, tensors: HashMap<String, TensorInfo>, data: Vec<u8>) -> Gguf {
        Gguf { mmap: Backing::Owned(data), meta, tensors, shards: Vec::new(), moe_stream: Default::default(), lstream: Default::default(), mac_read: Default::default() }
    }

    pub fn u64(&self, key: &str) -> Result<u64, String> {
        self.meta.get(key).and_then(Value::as_u64).ok_or_else(|| format!("missing metadata: {key}"))
    }
    pub fn f64(&self, key: &str) -> Option<f64> {
        self.meta.get(key).and_then(Value::as_f64)
    }

    pub fn dtype_of(info: &TensorInfo) -> Option<Dtype> {
        Dtype::from_ggml(info.ggml_type)
    }
}

/// Collects tensors into ONE owned buffer and metadata, then yields a `Gguf` held in memory (no file). Offsets are
/// absolute into the buffer and every tensor starts on a 32-byte boundary, like in a real GGUF file.
#[allow(dead_code)] // used by `hfmodel::arch` once T3 writes it
pub struct GgufBuilder {
    meta: HashMap<String, Value>,
    tensors: HashMap<String, TensorInfo>,
    data: Vec<u8>,
}

#[allow(dead_code)]
impl GgufBuilder {
    pub fn with_capacity(data_bytes: usize) -> Self {
        GgufBuilder { meta: HashMap::new(), tensors: HashMap::new(), data: Vec::with_capacity(data_bytes) }
    }

    pub fn set(&mut self, key: &str, v: Value) {
        self.meta.insert(key.to_string(), v);
    }

    pub fn set_arr_str(&mut self, key: &str, v: Vec<String>) {
        self.meta.insert(key.to_string(), Value::A(v.into_iter().map(Value::S).collect()));
    }

    /// `dims` in GGUF order (dims[0] = columns, then rows ...). `bytes.len()` must equal rows * row_bytes of `dtype`.
    pub fn add_tensor(&mut self, name: &str, dims: &[usize], dtype: Dtype, bytes: &[u8]) -> Result<(), String> {
        let n = Self::expected_len(name, dims, dtype)?;
        if bytes.len() != n {
            return Err(crate::errcode::coded("err_hf_config", &[name], format!("tensor {name}: {} bytes given, {n} expected", bytes.len())));
        }
        self.add_tensor_with(name, dims, dtype, &mut |out| {
            out.copy_from_slice(bytes);
            Ok(())
        })
    }

    /// Reserves the bytes and lets the caller write them in place (no second copy): used by the repack and the permutation.
    pub fn add_tensor_with(&mut self, name: &str, dims: &[usize], dtype: Dtype, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<(), String> {
        let n = Self::expected_len(name, dims, dtype)?;
        if self.tensors.contains_key(name) {
            return Err(crate::errcode::coded("err_hf_config", &[name], format!("tensor {name} added twice")));
        }
        let start = self.data.len().div_ceil(32) * 32;
        self.data.resize(start + n, 0);
        fill(&mut self.data[start..start + n])?;
        self.tensors.insert(name.to_string(), TensorInfo { dims: dims.to_vec(), ggml_type: dtype.ggml_id(), offset: start });
        Ok(())
    }

    /// Bytes of a tensor of `dims` (GGUF order) and `dtype`; refuses shapes that do not tile into whole blocks.
    fn expected_len(name: &str, dims: &[usize], dtype: Dtype) -> Result<usize, String> {
        let bad = || crate::errcode::coded("err_hf_config", &[name], format!("tensor {name}: invalid shape {dims:?}"));
        if dims.is_empty() || dims.len() > 4 || dims.contains(&0) {
            return Err(bad());
        }
        let (be, bb) = dtype.block();
        if dims[0] % be != 0 {
            return Err(bad());
        }
        let mut n = dims[0] / be * bb;
        for d in &dims[1..] {
            n = n.checked_mul(*d).ok_or_else(bad)?;
        }
        Ok(n)
    }

    pub fn finish(self) -> Gguf {
        Gguf::from_parts(self.meta, self.tensors, self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_id_is_the_inverse_of_from_ggml() {
        let mut seen = 0;
        for i in 0..Dtype::COUNT {
            // `NAMES` and the enum share one order; find each variant through its id round trip
            let id = (0..256u32).find(|t| Dtype::from_ggml(*t).is_some_and(|d| d as usize == i)).expect("every dtype has an id");
            let d = Dtype::from_ggml(id).unwrap();
            assert_eq!(d.ggml_id(), id);
            seen += 1;
        }
        assert_eq!(seen, Dtype::COUNT);
    }

    #[test]
    fn builder_aligns_and_bounds_tensors() {
        let mut b = GgufBuilder::with_capacity(0);
        b.set("general.architecture", Value::S("llama".into()));
        b.set_arr_str("tokenizer.ggml.tokens", vec!["a".into(), "b".into()]);
        b.add_tensor("x", &[32, 2], Dtype::F32, &[1u8; 256]).unwrap();
        b.add_tensor("y", &[64, 1], Dtype::Q8_0, &[2u8; 68]).unwrap();
        assert!(b.add_tensor("x", &[1], Dtype::F32, &[0; 4]).is_err(), "duplicate name");
        assert!(b.add_tensor("z", &[32, 1], Dtype::F32, &[0; 3]).is_err(), "wrong byte count");
        assert!(b.add_tensor("w", &[33, 1], Dtype::Q8_0, &[0; 34]).is_err(), "not whole blocks");
        let g = b.finish();
        assert!(!g.mmap.is_map());
        assert_eq!(g.tensors["x"].offset % 32, 0);
        assert_eq!(g.tensors["y"].offset % 32, 0);
        assert_eq!(&g.mmap[g.tensors["y"].offset..g.tensors["y"].offset + 68], &[2u8; 68][..]);
        assert_eq!(g.meta["general.architecture"].as_str(), Some("llama"));
        assert_eq!(g.meta["tokenizer.ggml.tokens"].as_arr().map(<[Value]>::len), Some(2));
    }
}
