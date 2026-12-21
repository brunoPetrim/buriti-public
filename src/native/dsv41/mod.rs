//! DeepSeek-V4.1-Flash (`general.architecture = "deepseek41"`), text trunk (ROADMAP item 51, study D293).
//!
//! Wired into the own engine as EXPERIMENTAL (`wire.rs`, a child of `model.rs`; prompt: `prompt.rs`, a child of `tokenizer.rs`; tool
//! calls: `tools/dsml.rs`), but it has only ever run on small synthetic models: no real weights, no comparison with llama.cpp. Written from two public sources read as TEXT (nothing was run):
//! the official `inference/model.py`, `kernel.py`, `engram.py` (MIT, repository `deepseek-ai/DeepSeek-V4.1-Flash-1214`) and
//! llama.cpp `src/models/deepseek41.cpp` (MIT). Tensor names, shapes and metadata keys were read from the headers of the public Q8_0 GGUF
//! (HTTP Range, header bytes only).
//!
//! Per token and layer:
//! - 4 residual streams ("mHC"). Every sub-layer computes `pre`/`post`/`comb` from the streams; the sub-layer input is mixed with the
//!   `pre` weights of the PREVIOUS sub-layer (lagged; the first one is the one-hot of stream 0), and the final stream collapse uses the
//!   `pre` of the last FFN. `comb` and `post` are those of `glm/hc.rs`;
//! - Engram (some layers, before the layer): 2-, 3- and 4-gram hashes of compressed token ids fetch rows of one large table; a gated
//!   value is added to every stream;
//! - attention: 64-style heads over ONE shared K=V vector per position (RoPE on the last `rope_dim` numbers), over a sliding window
//!   plus, on layers with `compress_ratios[il] != 0`, the `indexer.top_k` best COMPRESSED rows (one row per `ratio` tokens, pooled with a
//!   learned per-channel softmax gate on the `kv_source_layers`), chosen by the indexer of the `indexer.source_layers` (optionally inside
//!   the candidate blocks of one source layer); a learned attention sink enters the softmax denominator; the output is de-rotated and
//!   projected by a grouped low-rank pair;
//! - MoE: router `sqrt(softplus(logit))`, a correction bias that only picks, weights normalised and scaled, one shared expert, SwiGLU
//!   clamp.
//!
//! Numerics of this slice: f32 products through `quant::dot_row` on the stored tensors, f32 caches. The activation and cache
//! quantization of the reference (fp8 / fp4) is NOT emulated, and llama.cpp's extra RoPE "attention factor" under YaRN is NOT applied
//! (the official code has none); neither difference has been measured. Vision, the DSpark draft and image bias are not handled.
//!
//! One code path: `forward` walks the layers over the whole chunk (the order a prefill uses), so a chunk of one is the decode step.
//! Threads only split independent rows and heads, so the result does not depend on the thread count.
//!
//! State (`Session`) and rewinding: the engine may cut a session back to a shared prefix (next chat turn). The window rows are kept in a
//! ring of TWICE the window, so a cut of up to one window below the highest position reached is exact; the compressed rows and the Engram
//! history are simply truncated; an unfinished compressed group is rebuilt from the ring. A deeper cut starts over (`resume` answers 0).

use super::{
    glm::{self, hc},
    gguf::{Dtype, Gguf},
    model::{rmsnorm, rope},
    quant::{dequant_row, dot_row},
};
use rayon::prelude::*;

#[cfg(test)]
mod tests;

pub(crate) mod memplan;

/// Planted defects for the tests (`BURITI_PLANT_A26_DSV41=<n>` or the atomic).
#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
fn planted(id: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A26_DSV41").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env == id
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_id: u32) -> bool {
    false
}

const ARCH: &str = "deepseek41";
/// `expert_gating_func` of `sqrt(softplus)` in llama.cpp's numbering.
const GATING_SQRT_SOFTPLUS: u64 = 4;

#[derive(Clone, Debug)]
pub(crate) struct Engram {
    /// layers that have an Engram block, increasing
    pub layers: Vec<usize>,
    pub ngram: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// `layers x ngram` multipliers
    pub mult: Vec<u64>,
    /// `layers x (ngram - 1) x heads`
    pub offsets: Vec<u64>,
    pub primes: Vec<u64>,
    pub pad: u64,
    pub token_map: Vec<u64>,
}

#[derive(Clone, Debug)]
pub(crate) struct Cfg {
    pub layers: usize,
    pub e: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_rank: usize,
    pub window: usize,
    pub o_groups: usize,
    pub o_rank: usize,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub comp_rope_base: f32,
    pub yarn_factor: f32,
    pub yarn_orig: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub ratios: Vec<usize>,
    /// per layer: the layer whose compressed cache it reads (usize::MAX when ratio is 0)
    pub kv_src: Vec<usize>,
    /// per layer: the layer whose top-k it uses
    pub idx_src: Vec<usize>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    pub cand: Option<usize>,
    pub cand_blocks: usize,
    pub cand_block: usize,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub weights_norm: bool,
    pub weights_scale: f32,
    pub clamp_exp: Vec<f32>,
    pub clamp_sh: Vec<f32>,
    pub hc_eps: f32,
    pub hc_iters: usize,
    pub engram: Option<Engram>,
}

fn bad(what: impl std::fmt::Display) -> String {
    format!("DeepSeek-V4.1: {what} (the own engine has only a partial, unreleased port of this architecture)")
}

fn num(g: &Gguf, key: &str) -> Result<usize, String> {
    let v = g.u64(&format!("{ARCH}.{key}"))?;
    usize::try_from(v).ok().filter(|&v| v <= 1 << 30).ok_or_else(|| bad(format!("{key} = {v} is out of range")))
}

fn real(g: &Gguf, key: &str) -> Result<f32, String> {
    g.f64(&format!("{ARCH}.{key}")).map(|v| v as f32).filter(|v| v.is_finite()).ok_or_else(|| bad(format!("missing metadata {key}")))
}

fn list<T>(g: &Gguf, key: &str, f: impl Fn(&super::gguf::Value) -> Option<T>) -> Result<Vec<T>, String> {
    let a = g.meta.get(&format!("{ARCH}.{key}")).and_then(super::gguf::Value::as_arr).ok_or_else(|| bad(format!("missing metadata {key}")))?;
    a.iter().map(|v| f(v).ok_or_else(|| bad(format!("metadata {key} has a value of the wrong type")))).collect()
}

fn ints(g: &Gguf, key: &str) -> Result<Vec<u64>, String> {
    list(g, key, |v| v.as_u64())
}

impl Cfg {
    pub(crate) fn from_gguf(g: &Gguf) -> Result<Cfg, String> {
        let arch = g.meta.get("general.architecture").and_then(super::gguf::Value::as_str).unwrap_or("");
        if arch != ARCH {
            return Err(bad(format!("this file is '{arch}', not '{ARCH}'")));
        }
        let layers = num(g, "block_count")?;
        let e = num(g, "embedding_length")?;
        let heads = num(g, "attention.head_count")?;
        let head_dim = num(g, "attention.key_length")?;
        let rope_dim = num(g, "rope.dimension_count")?;
        let idx_dim = num(g, "attention.indexer.key_length")?;
        if layers == 0 || layers > 512 || e == 0 || heads == 0 || head_dim == 0 {
            return Err(bad("empty or absurd dimensions"));
        }
        if num(g, "attention.head_count_kv")? != 1 || num(g, "attention.value_length")? != head_dim {
            return Err(bad("only one KV head with value_length = key_length is supported"));
        }
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim || rope_dim > idx_dim {
            return Err(bad(format!("unsupported RoPE dimension {rope_dim}")));
        }
        let scaling = g.meta.get(&format!("{ARCH}.rope.scaling.type")).and_then(super::gguf::Value::as_str);
        if scaling != Some("yarn") {
            return Err(bad("only YaRN rope scaling is supported"));
        }
        if g.u64(&format!("{ARCH}.expert_gating_func")).ok() != Some(GATING_SQRT_SOFTPLUS) {
            return Err(bad("only the sqrt(softplus) router is supported"));
        }
        if num(g, "expert_shared_count")? != 1 {
            return Err(bad("exactly one shared expert is supported"));
        }
        if num(g, "hyper_connection.count")? != hc::HC {
            return Err(bad("only 4 hyper-connection streams are supported"));
        }
        let o_groups = num(g, "attention.output_group_count")?;
        if o_groups == 0 || (heads * head_dim) % o_groups != 0 {
            return Err(bad("the output groups do not divide the heads"));
        }
        let experts = num(g, "expert_count")?;
        let used = num(g, "expert_used_count")?;
        if used == 0 || used > experts {
            return Err(bad("unsupported number of experts per token"));
        }
        // the file may list more layers than the trunk (the draft layers)
        let mut ratios: Vec<usize> = ints(g, "attention.compress_ratios")?.into_iter().map(|v| v.min(1 << 20) as usize).collect();
        if ratios.len() < layers {
            return Err(bad("compress_ratios is shorter than the layer count"));
        }
        ratios.truncate(layers);
        let kv_list = ints(g, "attention.kv_source_layers")?;
        let idx_list = ints(g, "attention.indexer.source_layers")?;
        let (mut kv_src, mut idx_src) = (vec![usize::MAX; layers], vec![usize::MAX; layers]);
        let (mut last_kv, mut last_idx): (Option<usize>, Option<usize>) = (None, None);
        if kv_list.iter().chain(&idx_list).any(|&l| l >= layers as u64) {
            return Err(bad("kv / indexer source layer out of range"));
        }
        for il in 0..layers {
            let r = ratios[il];
            let is_kv = kv_list.contains(&(il as u64));
            let is_idx = idx_list.contains(&(il as u64));
            if (is_kv || is_idx) && r == 0 {
                return Err(bad(format!("source layer {il} has compress ratio 0")));
            }
            if is_kv {
                last_kv = Some(il);
            }
            if is_idx {
                last_idx = Some(il);
            }
            if r == 0 {
                continue;
            }
            match (last_kv, last_idx) {
                (Some(k), Some(x)) if r <= 2 && x >= k && ratios[k] == r && ratios[x] == r => {
                    kv_src[il] = k;
                    idx_src[il] = x;
                }
                _ => return Err(bad(format!("layer {il}: compress ratio {r} without a matching kv / indexer source"))),
            }
        }
        let cand = g.meta.get(&format!("{ARCH}.attention.indexer.candidate_source_layer")).and_then(super::gguf::Value::as_u64).map(|v| v as usize);
        let (mut cand_blocks, mut cand_block) = (0, 0);
        if let Some(c) = cand {
            cand_blocks = num(g, "attention.indexer.candidate_top_k_blocks")?;
            cand_block = num(g, "attention.indexer.candidate_block_size")?;
            if c >= layers || idx_src[c] != c || cand_blocks == 0 || cand_block == 0 {
                return Err(bad("invalid candidate selection"));
            }
            if (c + 1..layers).any(|il| idx_src[il] == il && ratios[il] != ratios[c]) {
                return Err(bad("candidate consumers must share the source's compress ratio"));
            }
        }
        let clamp = |key: &str| -> Result<Vec<f32>, String> {
            let v: Vec<f32> = list(g, key, |v| v.as_f64().map(|x| x as f32))?;
            if v.len() < layers {
                return Err(bad(format!("{key} is shorter than the layer count")));
            }
            Ok(v)
        };
        let engram_layers: Vec<usize> = match g.meta.get(&format!("{ARCH}.ple.layers")) {
            Some(_) => ints(g, "ple.layers")?.into_iter().map(|v| v.min(1 << 20) as usize).collect(),
            None => Vec::new(),
        };
        let engram = if engram_layers.is_empty() {
            None
        } else {
            let ngram = num(g, "ple.ngram_size")?;
            let n_heads = num(g, "ple.heads_per_ngram")?;
            let n_e = engram_layers.len();
            let token_map = ints(g, "engram.token_map")?;
            let pad_id = num(g, "engram.pad_token_id")?;
            let mult = ints(g, "ple.layer_multipliers")?;
            let offsets = ints(g, "ple.head_offsets")?;
            let primes = ints(g, "ple.head_vocab_sizes")?;
            let ordered = engram_layers.windows(2).all(|w| w[0] < w[1]) && engram_layers[n_e - 1] < layers;
            let shapes_ok = ngram >= 2 && ngram <= 8 && n_heads >= 1 && n_heads <= 64 && mult.len() == n_e * ngram;
            let n_cols = if shapes_ok { (ngram - 1) * n_heads } else { 0 };
            if !ordered || !shapes_ok || primes.len() != n_e * n_cols || offsets.len() != n_e * n_cols || pad_id >= token_map.len() || primes.iter().any(|&p| p < 2) {
                return Err(bad("inconsistent Engram metadata"));
            }
            Some(Engram {
                pad: token_map[pad_id],
                layers: engram_layers,
                ngram,
                heads: n_heads,
                head_dim: num(g, "embedding_length_per_layer_input")?,
                mult,
                offsets,
                primes,
                token_map,
            })
        };
        let cfg = Cfg {
            layers,
            e,
            heads,
            head_dim,
            rope_dim,
            q_rank: num(g, "attention.q_lora_rank")?,
            window: num(g, "attention.sliding_window")?,
            o_groups,
            o_rank: num(g, "attention.output_lora_rank")?,
            rms_eps: real(g, "attention.layer_norm_rms_epsilon")?,
            rope_base: real(g, "rope.freq_base")?,
            comp_rope_base: real(g, "attention.compress_rope_freq_base")?,
            yarn_factor: real(g, "rope.scaling.factor")?,
            yarn_orig: num(g, "rope.scaling.original_context_length")?,
            beta_fast: real(g, "rope.scaling.yarn_beta_fast")?,
            beta_slow: real(g, "rope.scaling.yarn_beta_slow")?,
            ratios,
            kv_src,
            idx_src,
            idx_heads: num(g, "attention.indexer.head_count")?,
            idx_dim,
            top_k: num(g, "attention.indexer.top_k")?,
            cand,
            cand_blocks,
            cand_block,
            experts,
            used,
            ff: num(g, "expert_feed_forward_length")?,
            weights_norm: g.meta.get(&format!("{ARCH}.expert_weights_norm")).and_then(super::gguf::Value::as_bool).unwrap_or(false),
            weights_scale: real(g, "expert_weights_scale")?,
            clamp_exp: clamp("swiglu_clamp_exp")?,
            clamp_sh: clamp("swiglu_clamp_shexp")?,
            hc_eps: real(g, "hyper_connection.epsilon")?,
            hc_iters: num(g, "hyper_connection.sinkhorn_iterations")?,
            engram,
        };
        if cfg.window == 0 || cfg.top_k == 0 || cfg.idx_heads == 0 || cfg.q_rank == 0 || cfg.o_rank == 0 || cfg.ff == 0 || cfg.yarn_factor < 1.0 || cfg.yarn_orig == 0 {
            return Err(bad("zero or impossible hyperparameter"));
        }
        Ok(cfg)
    }

    /// Inverse frequencies of a layer. Layers without compression: plain RoPE; the others: the compressed base with YaRN, as
    /// `precompute_freqs_cis` of the official code.
    fn inv_freq(&self, ratio: usize) -> Vec<f32> {
        let dim = self.rope_dim;
        let base = if ratio == 0 { self.rope_base } else { self.comp_rope_base } as f64;
        let mut f: Vec<f64> = (0..dim / 2).map(|i| 1.0 / base.powf((2 * i) as f64 / dim as f64)).collect();
        // planted 14: no YaRN
        if ratio != 0 && !planted(14) {
            let corrected = |rot: f64| dim as f64 * (self.yarn_orig as f64 / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
            let low = corrected(self.beta_fast as f64).floor().max(0.0);
            let high = corrected(self.beta_slow as f64).ceil().min(dim as f64 - 1.0);
            for (i, v) in f.iter_mut().enumerate() {
                let ramp = ((i as f64 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
                *v = *v / self.yarn_factor as f64 * ramp + *v * (1.0 - ramp);
            }
        }
        f.into_iter().map(|v| v as f32).collect()
    }
}

/// A stored matrix: `rows` rows of `cols` values, in the file's quantization.
#[derive(Clone, Copy)]
struct Mat {
    dtype: Dtype,
    off: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl Mat {
    fn row<'a>(&self, mm: &'a [u8], r: usize) -> &'a [u8] {
        let s = self.off + r * self.row_bytes;
        &mm[s..s + self.row_bytes]
    }

    /// `n` rows starting at `first`, times `x`.
    fn mv(&self, mm: &[u8], first: usize, n: usize, x: &[f32]) -> Vec<f32> {
        debug_assert!(x.len() == self.cols && first + n <= self.rows);
        (first..first + n).into_par_iter().map(|r| dot_row(self.dtype, self.row(mm, r), x)).collect()
    }

    fn all(&self, mm: &[u8], x: &[f32]) -> Vec<f32> {
        self.mv(mm, 0, self.rows, x)
    }

    fn dense(&self, mm: &[u8]) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for (r, o) in out.chunks_exact_mut(self.cols).enumerate() {
            dequant_row(self.dtype, self.row(mm, r), o);
        }
        out
    }
}

/// Takes tensors by name and remembers which were used, so that anything left over is refused.
struct Binder<'a> {
    g: &'a Gguf,
    used: std::collections::HashSet<String>,
}

impl Binder<'_> {
    fn mat(&mut self, name: &str, cols: usize, rows: usize) -> Result<Mat, String> {
        let info = self.g.tensors.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
        let dtype = Gguf::dtype_of(info).ok_or_else(|| bad(format!("tensor {name}: unsupported quantization type {}", info.ggml_type)))?;
        let got_rows = info.dims.iter().skip(1).fold(1usize, |n, &d| n.saturating_mul(d));
        if info.dims.first() != Some(&cols) || got_rows != rows {
            return Err(bad(format!("tensor {name}: shape {:?}, expected {cols} x {rows}", info.dims)));
        }
        let (be, bb) = dtype.block();
        if cols % be != 0 {
            return Err(bad(format!("tensor {name}: {cols} columns is not a multiple of the block size {be}")));
        }
        let row_bytes = (cols / be).saturating_mul(bb);
        let end = rows.checked_mul(row_bytes).and_then(|n| n.checked_add(info.offset));
        if end.is_none_or(|end| end > self.g.mmap.len()) {
            return Err(bad(format!("tensor {name} goes past the end of the file")));
        }
        self.used.insert(name.to_string());
        Ok(Mat { dtype, off: info.offset, rows, cols, row_bytes })
    }

    fn vec(&mut self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        Ok(self.mat(name, n, 1)?.dense(&self.g.mmap[..]))
    }

    fn small(&mut self, name: &str, cols: usize, rows: usize) -> Result<Vec<f32>, String> {
        Ok(self.mat(name, cols, rows)?.dense(&self.g.mmap[..]))
    }
}

struct Comp {
    kv: Mat,
    /// only with ratio > 1
    gate: Option<Mat>,
    norm: Vec<f32>,
    idx_k: Mat,
    idx_k_norm: Vec<f32>,
}

struct Idx {
    q_b: Mat,
    proj: Mat,
}

struct HcT {
    fn_: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct EngramL {
    kv: Mat,
    /// `HC` rows of `e`
    gate: Vec<f32>,
}

struct Layer {
    attn_norm: Vec<f32>,
    sinks: Vec<f32>,
    q_a: Mat,
    q_a_norm: Vec<f32>,
    q_b: Mat,
    kv: Mat,
    kv_norm: Vec<f32>,
    o_a: Mat,
    o_b: Mat,
    hc_attn: HcT,
    hc_ffn: HcT,
    comp: Option<Comp>,
    idx: Option<Idx>,
    engram: Option<EngramL>,
    ffn_norm: Vec<f32>,
    gate_inp: Mat,
    probs_b: Vec<f32>,
    gate_exps: Mat,
    down_exps: Mat,
    up_exps: Mat,
    gate_sh: Mat,
    down_sh: Mat,
    up_sh: Mat,
    inv_freq: Vec<f32>,
}

/// The bound weights of one file. The bytes stay in the caller's `Gguf`: every call takes its mapping.
pub(crate) struct Dsv41 {
    pub(crate) cfg: Cfg,
    pub(crate) vocab: usize,
    tok_embd: Mat,
    output_norm: Vec<f32>,
    output: Mat,
    table: Option<Mat>,
    layers: Vec<Layer>,
}

/// What one layer keeps between calls.
#[derive(Clone, Default, PartialEq, Debug)]
pub(crate) struct LayerState {
    /// ring (`2 * window` slots, position `p` in slot `p % slots`) of rotated K rows of the sliding window
    window: Vec<Vec<f32>>,
    /// kv source layers with ratio > 1: the same ring of (`kv`, `gate score`) rows, from which a finished group is pooled
    pending: Vec<(Vec<f32>, Vec<f32>)>,
    /// compressed rows (rotated) and their index keys
    rows: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
}

/// Writes `v` at ring slot `i` (positions are written in order, so a slot is at most one past the end).
fn ring_put<T>(ring: &mut Vec<T>, i: usize, v: T) {
    if i < ring.len() {
        ring[i] = v;
    } else {
        debug_assert_eq!(i, ring.len());
        ring.push(v);
    }
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Session {
    layers: Vec<LayerState>,
    /// compressed token ids of everything seen (Engram history)
    history: Vec<u64>,
    pos: usize,
    /// the highest `pos` since the last start over: the oldest row a ring can still hold is `high - 2 * window`
    high: usize,
    /// sliding window, compress ratio of each kv source layer (0 elsewhere), whether there is an Engram history: what `resume` needs
    window: usize,
    cut: Vec<usize>,
    engram: bool,
}

impl Session {
    fn empty(window: usize, cut: Vec<usize>, engram: bool) -> Session {
        Session { layers: vec![LayerState::default(); cut.len()], history: Vec::new(), pos: 0, high: 0, window, cut, engram }
    }

    /// Cuts the session back to its first `n` positions if the state allows it exactly; otherwise empties it. Returns the positions kept.
    pub(crate) fn resume(&mut self, n: usize) -> usize {
        // planted 18 (A27): a cut deeper than the ring can answer is accepted
        let held = n + self.window >= self.high || planted(18);
        if n > self.pos || n == 0 || !held {
            *self = Session::empty(self.window, std::mem::take(&mut self.cut), self.engram);
            return 0;
        }
        self.pos = n;
        // planted 19: the compressed rows of the discarded positions survive
        if !planted(19) {
            for (st, &r) in self.layers.iter_mut().zip(&self.cut) {
                if r > 0 {
                    st.rows.truncate(n / r);
                    st.keys.truncate(n / r);
                }
            }
        }
        // planted 20: the Engram history keeps the discarded tokens
        if !planted(20) && self.engram {
            self.history.truncate(n);
        }
        n
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Bytes of the state (diagnostic and memory reports).
    pub(crate) fn bytes(&self) -> usize {
        let v = |x: &[Vec<f32>]| x.iter().map(|r| r.len() * 4).sum::<usize>();
        self.layers.iter().map(|l| v(&l.window) + v(&l.rows) + v(&l.keys) + l.pending.iter().map(|p| (p.0.len() + p.1.len()) * 4).sum::<usize>()).sum::<usize>() + self.history.len() * 8
    }
}

/// Which rows of logits a call computes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Want {
    /// tests only: the engine asks for the last row or none
    #[cfg_attr(not(test), allow(dead_code))]
    All,
    Last,
    None,
}

/// What travels up the stack for one token of a chunk.
struct Tok {
    /// `HC * e`
    h: Vec<f32>,
    pre_mix: [f32; hc::HC],
    /// compressed rows chosen by the last indexer source
    topk: Vec<usize>,
    /// candidate blocks of the candidate source
    blocks: Vec<bool>,
    hist: Vec<u64>,
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Indices of the `k` largest finite scores (ties: lower index), returned in increasing order.
fn top_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] != f32::NEG_INFINITY).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(k);
    order.sort_unstable();
    order
}

/// `pre`, `post` and `comb` of a sub-layer from the current streams.
fn mixes(cfg: &Cfg, t: &HcT, h: &[f32]) -> ([f32; hc::HC], [f32; hc::HC], [f32; hc::HC * hc::HC]) {
    let ms = h.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / h.len() as f64;
    let inv = 1.0 / (ms as f32 + cfg.rms_eps).sqrt();
    let xn: Vec<f32> = h.iter().map(|&v| v * inv).collect();
    let m: Vec<f32> = t.fn_.par_chunks_exact(h.len()).map(|row| super::quant::dot_f32(row, &xn)).collect();
    let mut pre = [0f32; hc::HC];
    let mut post = [0f32; hc::HC];
    for i in 0..hc::HC {
        pre[i] = sigmoid(m[i] * t.scale[0] + t.base[i]) + cfg.hc_eps;
        post[i] = 2.0 * sigmoid(m[hc::HC + i] * t.scale[1] + t.base[hc::HC + i]);
    }
    let mut comb = [0f32; hc::HC * hc::HC];
    for (i, c) in comb.iter_mut().enumerate() {
        *c = m[2 * hc::HC + i] * t.scale[2] + t.base[2 * hc::HC + i];
    }
    hc::sinkhorn(&mut comb, cfg.hc_eps, cfg.hc_iters);
    (pre, post, comb)
}

fn mix_down(h: &[f32], pre: &[f32; hc::HC], e: usize) -> Vec<f32> {
    let mut x: Vec<f32> = h[..e].iter().map(|&v| v * pre[0]).collect();
    for s in 1..hc::HC {
        for (a, &b) in x.iter_mut().zip(&h[s * e..(s + 1) * e]) {
            *a += b * pre[s];
        }
    }
    x
}

impl Dsv41 {
    /// Reads the hyperparameters and binds every tensor of the file (a missing, extra or misshaped one is refused).
    pub(crate) fn bind(g: &Gguf) -> Result<Dsv41, String> {
        let cfg = Cfg::from_gguf(g)?;
        let c = &cfg;
        let e = c.e;
        let vocab = g.tensors.get("token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| bad("missing tensor token_embd.weight"))?;
        if let Some(en) = &c.engram {
            if en.token_map.len() != vocab {
                return Err(bad("the Engram token map does not cover the vocabulary"));
            }
        }
        let mut b = Binder { g, used: Default::default() };
        let tok_embd = b.mat("token_embd.weight", e, vocab)?;
        let output_norm = b.vec("output_norm.weight", e)?;
        let output = b.mat("output.weight", e, vocab)?;
        let table = match &c.engram {
            None => None,
            Some(en) => {
                let rows = g.tensors.get("per_layer_token_embd.weight").and_then(|t| t.dims.get(1).copied()).ok_or_else(|| bad("missing tensor per_layer_token_embd.weight"))?;
                if en.offsets.iter().zip(&en.primes).any(|(&o, &p)| o.saturating_add(p) > rows as u64) {
                    return Err(bad("the Engram table has too few rows for its heads"));
                }
                Some(b.mat("per_layer_token_embd.weight", en.head_dim, rows)?)
            }
        };
        let mut layers = Vec::with_capacity(c.layers);
        for il in 0..c.layers {
            let n = |s: &str| format!("blk.{il}.{s}");
            let hd = c.head_dim;
            let hct = |b: &mut Binder, which: &str| -> Result<HcT, String> {
                Ok(HcT {
                    fn_: b.small(&format!("blk.{il}.hc_{which}_fn.weight"), hc::HC * e, hc::MIX)?,
                    base: b.vec(&format!("blk.{il}.hc_{which}_base.weight"), hc::MIX)?,
                    scale: b.vec(&format!("blk.{il}.hc_{which}_scale.weight"), 3)?,
                })
            };
            let comp = if c.kv_src[il] == il {
                Some(Comp {
                    kv: b.mat(&n("attn_compressor_kv.weight"), e, hd)?,
                    gate: if c.ratios[il] > 1 { Some(b.mat(&n("attn_compressor_gate.weight"), e, hd)?) } else { None },
                    norm: b.vec(&n("attn_compressor_norm.weight"), hd)?,
                    idx_k: b.mat(&n("indexer.attn_k.weight"), hd, c.idx_dim)?,
                    idx_k_norm: b.vec(&n("indexer.k_norm.weight"), c.idx_dim)?,
                })
            } else {
                None
            };
            let idx = if c.idx_src[il] == il {
                Some(Idx { q_b: b.mat(&n("indexer.attn_q_b.weight"), c.q_rank, c.idx_heads * c.idx_dim)?, proj: b.mat(&n("indexer.proj.weight"), e, c.idx_heads)? })
            } else {
                None
            };
            let engram = match &c.engram {
                Some(en) if en.layers.contains(&il) => Some(EngramL {
                    kv: b.mat(&n("engram_kv.weight"), (en.ngram - 1) * en.heads * en.head_dim, e * (hc::HC + 1))?,
                    gate: b.small(&n("engram_gate.weight"), e, hc::HC)?,
                }),
                _ => None,
            };
            // the image bias of the router: only used with images, which this port does not take
            if g.tensors.contains_key(&n("exp_probs_b_vl.bias")) {
                b.vec(&n("exp_probs_b_vl.bias"), c.experts)?;
            }
            layers.push(Layer {
                attn_norm: b.vec(&n("attn_norm.weight"), e)?,
                sinks: b.vec(&n("attn_sinks.weight"), c.heads)?,
                q_a: b.mat(&n("attn_q_a.weight"), e, c.q_rank)?,
                q_a_norm: b.vec(&n("attn_q_a_norm.weight"), c.q_rank)?,
                q_b: b.mat(&n("attn_q_b.weight"), c.q_rank, c.heads * hd)?,
                kv: b.mat(&n("attn_kv.weight"), e, hd)?,
                kv_norm: b.vec(&n("attn_kv_a_norm.weight"), hd)?,
                o_a: b.mat(&n("attn_output_a.weight"), c.heads * hd / c.o_groups, c.o_groups * c.o_rank)?,
                o_b: b.mat(&n("attn_output_b.weight"), c.o_groups * c.o_rank, e)?,
                hc_attn: hct(&mut b, "attn")?,
                hc_ffn: hct(&mut b, "ffn")?,
                comp,
                idx,
                engram,
                ffn_norm: b.vec(&n("ffn_norm.weight"), e)?,
                gate_inp: b.mat(&n("ffn_gate_inp.weight"), e, c.experts)?,
                probs_b: b.vec(&n("exp_probs_b.bias"), c.experts)?,
                gate_exps: b.mat(&n("ffn_gate_exps.weight"), e, c.ff * c.experts)?,
                down_exps: b.mat(&n("ffn_down_exps.weight"), c.ff, e * c.experts)?,
                up_exps: b.mat(&n("ffn_up_exps.weight"), e, c.ff * c.experts)?,
                gate_sh: b.mat(&n("ffn_gate_shexp.weight"), e, c.ff)?,
                down_sh: b.mat(&n("ffn_down_shexp.weight"), c.ff, e)?,
                up_sh: b.mat(&n("ffn_up_shexp.weight"), e, c.ff)?,
                inv_freq: c.inv_freq(c.ratios[il]),
            });
        }
        let used = b.used;
        if let Some(extra) = g.tensors.keys().filter(|k| !used.contains(*k)).min() {
            return Err(bad(format!("unexpected tensor {extra}")));
        }
        Ok(Dsv41 { cfg, vocab, tok_embd, output_norm, output, table, layers })
    }

    pub(crate) fn session(&self) -> Session {
        let c = &self.cfg;
        let cut = (0..c.layers).map(|il| if c.kv_src[il] == il { c.ratios[il] } else { 0 }).collect();
        Session::empty(c.window, cut, c.engram.is_some())
    }

    /// Table rows of one position for Engram module `m`. `hist` ends with the position's own token.
    fn hash(&self, en: &Engram, m: usize, hist: &[u64]) -> Vec<usize> {
        let p = hist.len() - 1;
        let n_cols = (en.ngram - 1) * en.heads;
        let mult = &en.mult[m * en.ngram..(m + 1) * en.ngram];
        let primes = &en.primes[m * n_cols..(m + 1) * n_cols];
        let offs = &en.offsets[m * n_cols..(m + 1) * n_cols];
        let mut out = vec![0usize; n_cols];
        let mut rolling = 0u64;
        for s in 0..en.ngram {
            // planted 13: before the start of the sequence the look-back wraps to token 0 instead of the pad
            let t = if s <= p { hist[p - s] } else if planted(13) { hist[0] } else { en.pad };
            rolling ^= t.wrapping_mul(mult[s]);
            if s > 0 {
                for h in 0..en.heads {
                    let col = (s - 1) * en.heads + h;
                    out[col] = (rolling % primes[col] + offs[col]) as usize;
                }
            }
        }
        out
    }

    fn engram(&self, mm: &[u8], en: &Engram, m: usize, l: &EngramL, t: &mut Tok) {
        let table = self.table.as_ref().expect("engram table");
        let mut rows = Vec::new();
        for r in self.hash(en, m, &t.hist) {
            let mut v = vec![0f32; en.head_dim];
            dequant_row(table.dtype, table.row(mm, r), &mut v);
            rows.extend(v);
        }
        let kv = l.kv.all(mm, &rows);
        let e = self.cfg.e;
        let value = &kv[hc::HC * e..];
        for s in 0..hc::HC {
            let key = &kv[s * e..(s + 1) * e];
            let h = &mut t.h[s * e..(s + 1) * e];
            let ms = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>() / e as f32;
            let rstd = 1.0 / (ms(&h[..]) + self.cfg.rms_eps).sqrt() / (ms(key) + self.cfg.rms_eps).sqrt();
            let w = &l.gate[s * e..(s + 1) * e];
            let dot = h.iter().zip(w).zip(key).map(|((a, b), c)| a * b * c).sum::<f32>() * rstd / (e as f32).sqrt();
            // planted 12: no signed square root before the sigmoid
            let z = if planted(12) { dot } else { dot.abs().max(1e-6).sqrt().copysign(dot) };
            let gate = sigmoid(z);
            for (a, &v) in h.iter_mut().zip(value) {
                *a += gate * v;
            }
        }
    }

    /// Rotates the last `rope_dim` numbers of `v`.
    fn rotate(&self, v: &mut [f32], pos: usize, inv_freq: &[f32]) {
        let n = v.len();
        rope(&mut v[n - self.cfg.rope_dim..], pos, inv_freq, true, 1.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, mm: &[u8], il: usize, states: &mut [LayerState], t: &mut Tok, x: &[f32], p: usize) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[il];
        let (hd, ratio) = (c.head_dim, c.ratios[il]);
        let norm = |v: Vec<f32>, w: &[f32]| {
            let mut o = vec![0f32; v.len()];
            rmsnorm(&mut o, &v, w, c.rms_eps);
            o
        };
        let qr = norm(l.q_a.all(mm, x), &l.q_a_norm);
        let mut q = l.q_b.all(mm, &qr);
        q.chunks_exact_mut(hd).for_each(|h| self.rotate(h, p, &l.inv_freq));
        let mut kv = norm(l.kv.all(mm, x), &l.kv_norm);
        self.rotate(&mut kv, p, &l.inv_freq);
        let slots = 2 * c.window.max(ratio);
        ring_put(&mut states[il].window, p % slots, kv);

        if ratio != 0 {
            // the compressor of a source layer: one row (and one index key) per finished group
            if let Some(cm) = &l.comp {
                let latent = match &cm.gate {
                    None => Some(norm(cm.kv.all(mm, x), &cm.norm)),
                    Some(gate) => {
                        ring_put(&mut states[il].pending, p % slots, (cm.kv.all(mm, x), gate.all(mm, x)));
                        if (p + 1) % ratio == 0 {
                            let group: Vec<&(Vec<f32>, Vec<f32>)> = (p + 1 - ratio..=p).map(|i| &states[il].pending[i % slots]).collect();
                            let pooled = (0..hd)
                                .map(|d| {
                                    // planted 4: the gate is ignored (plain mean)
                                    if planted(4) {
                                        return group.iter().map(|g| g.0[d]).sum::<f32>() / ratio as f32;
                                    }
                                    let mx = group.iter().map(|g| g.1[d]).fold(f32::NEG_INFINITY, f32::max);
                                    let den: f32 = group.iter().map(|g| (g.1[d] - mx).exp()).sum();
                                    group.iter().map(|g| g.0[d] * ((g.1[d] - mx).exp() / den)).sum()
                                })
                                .collect();
                            Some(norm(pooled, &cm.norm))
                        } else {
                            None
                        }
                    }
                };
                if let Some(mut latent) = latent {
                    // a row stands for the FIRST token of its group; the index key sees the unrotated latent
                    let at = if planted(5) { p } else { p + 1 - ratio };
                    let mut key = norm(cm.idx_k.all(mm, &latent), &cm.idx_k_norm);
                    self.rotate(&mut key, at, &l.inv_freq);
                    self.rotate(&mut latent, at, &l.inv_freq);
                    states[il].keys.push(key);
                    states[il].rows.push(latent);
                }
            }
            if let Some(ix) = &l.idx {
                let src = &states[c.kv_src[il]];
                // planted 3: rows written for later tokens of the chunk become visible
                let visible = if planted(3) { src.rows.len() } else { (p + 1) / ratio };
                let mut iq = ix.q_b.all(mm, &qr);
                iq.chunks_exact_mut(c.idx_dim).for_each(|h| self.rotate(h, p, &l.inv_freq));
                let scale = 1.0 / (c.idx_dim as f32).sqrt() / (c.idx_heads as f32).sqrt();
                let mut w: Vec<f32> = ix.proj.all(mm, x).into_iter().map(|v| v * scale).collect();
                if planted(7) {
                    w.iter_mut().for_each(|v| *v = scale);
                }
                let mut scores: Vec<f32> = src.keys[..visible]
                    .par_iter()
                    .map(|k| iq.chunks_exact(c.idx_dim).zip(&w).map(|(h, &wh)| super::quant::dot_f32(h, k).max(0.0) * wh).sum())
                    .collect();
                if c.cand == Some(il) {
                    let mut best: Vec<f32> = scores.chunks(c.cand_block).map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
                    // planted 8: the block with the newest row is not pinned
                    if visible > 0 && !planted(8) {
                        let last = (visible - 1) / c.cand_block;
                        if last < best.len() {
                            best[last] = f32::INFINITY;
                        }
                    }
                    t.blocks = vec![false; best.len()];
                    for b in top_indices(&best, c.cand_blocks) {
                        t.blocks[b] = true;
                    }
                } else if c.cand.is_some_and(|s| s < il) {
                    for (i, s) in scores.iter_mut().enumerate() {
                        if !t.blocks.get(i / c.cand_block).copied().unwrap_or(false) {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }
                t.topk = top_indices(&scores, c.top_k);
            }
        }

        // the keys of this query: the window (oldest first), then the chosen compressed rows
        let first = (p + 1).saturating_sub(c.window + usize::from(planted(2)));
        let ring = &states[il].window;
        let mut keys: Vec<&[f32]> = (first..=p).map(|i| ring[i % slots].as_slice()).collect();
        if ratio != 0 {
            let src = &states[c.kv_src[il]];
            keys.extend(t.topk.iter().filter_map(|&i| src.rows.get(i).map(Vec::as_slice)));
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; c.heads * hd];
        o.par_chunks_mut(hd).zip(q.par_chunks(hd)).enumerate().for_each(|(h, (o, q))| {
            let s: Vec<f32> = keys.iter().map(|k| super::quant::dot_f32(q, k) * scale).collect();
            let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            // planted 1: the sink is missing from the denominator
            let sink = if planted(1) { 0.0 } else { (l.sinks[h] - mx).exp() };
            let w: Vec<f32> = s.iter().map(|&v| (v - mx).exp()).collect();
            let den: f32 = w.iter().sum::<f32>() + sink;
            for (k, &wk) in keys.iter().zip(&w) {
                for (a, &b) in o.iter_mut().zip(*k) {
                    *a += wk * b;
                }
            }
            o.iter_mut().for_each(|a| *a /= den);
        });
        if !planted(6) {
            let back: Vec<f32> = l.inv_freq.iter().map(|&f| -f).collect();
            o.chunks_exact_mut(hd).for_each(|h| self.rotate(h, p, &back));
        }
        let gw = c.heads * hd / c.o_groups;
        let mut z = Vec::with_capacity(c.o_groups * c.o_rank);
        for g in 0..c.o_groups {
            // planted 15: every group uses the projection of group 0
            let row = if planted(15) { 0 } else { g * c.o_rank };
            z.extend(l.o_a.mv(mm, row, c.o_rank, &o[g * gw..(g + 1) * gw]));
        }
        l.o_b.all(mm, &z)
    }

    fn moe(&self, mm: &[u8], il: usize, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[il];
        let logits = l.gate_inp.all(mm, x);
        // planted 10: softplus without the square root
        let scores: Vec<f32> = logits.iter().map(|&v| if planted(10) { softplus(v) } else { softplus(v).sqrt() }).collect();
        // planted 9: the correction bias does not take part in the selection
        let sel: Vec<f32> = scores.iter().zip(&l.probs_b).map(|(&s, &b)| if planted(9) { s } else { s + b }).collect();
        let picked = top_indices(&sel, c.used);
        let mut w: Vec<f32> = picked.iter().map(|&i| scores[i]).collect();
        if c.weights_norm && picked.len() > 1 {
            let sum: f32 = w.iter().sum::<f32>() + 1e-20;
            w.iter_mut().for_each(|v| *v /= sum);
        }
        if c.weights_scale != 0.0 {
            w.iter_mut().for_each(|v| *v *= c.weights_scale);
        }
        let ffn = |gate: &Mat, up: &Mat, down: &Mat, first: usize, down_first: usize, limit: f32| {
            let mut g = gate.mv(mm, first, c.ff, x);
            let u = up.mv(mm, first, c.ff, x);
            // planted 16: the SwiGLU clamp is ignored
            if limit > 1e-6 && !planted(16) {
                glm::swiglu_clamp(&mut g, &u, limit);
            } else {
                for (a, &b) in g.iter_mut().zip(&u) {
                    *a = *a * sigmoid(*a) * b;
                }
            }
            down.mv(mm, down_first, c.e, &g)
        };
        let mut y = vec![0f32; c.e];
        for (&i, &wi) in picked.iter().zip(&w) {
            let part = ffn(&l.gate_exps, &l.up_exps, &l.down_exps, i * c.ff, i * c.e, c.clamp_exp[il]);
            for (a, b) in y.iter_mut().zip(part) {
                *a += wi * b;
            }
        }
        let shared = ffn(&l.gate_sh, &l.up_sh, &l.down_sh, 0, 0, c.clamp_sh[il]);
        y.iter_mut().zip(shared).for_each(|(a, b)| *a += b);
        y
    }

    /// Runs `tokens` after what the session holds and returns the logits asked for (`want`), in token order. `mm` is the mapping of the
    /// file that `bind` read.
    pub(crate) fn forward(&self, mm: &[u8], s: &mut Session, tokens: &[u32], want: Want) -> Result<Vec<Vec<f32>>, String> {
        let c = &self.cfg;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(format!("DeepSeek-V4.1: token {t} is outside the vocabulary"));
        }
        let e = c.e;
        let mut chunk: Vec<Tok> = tokens
            .iter()
            .map(|&id| {
                let mut emb = vec![0f32; e];
                dequant_row(self.tok_embd.dtype, self.tok_embd.row(mm, id as usize), &mut emb);
                let mut h = vec![0f32; hc::HC * e];
                hc::init_streams(&emb, &mut h);
                let mut hist = Vec::new();
                if let Some(en) = &c.engram {
                    s.history.push(en.token_map[id as usize]);
                    hist = s.history[s.history.len().saturating_sub(en.ngram)..].to_vec();
                }
                let mut pre_mix = [0f32; hc::HC];
                pre_mix[0] = 1.0;
                Tok { h, pre_mix, topk: Vec::new(), blocks: Vec::new(), hist }
            })
            .collect();
        let dims = hc::HcDims { e, eps: c.hc_eps, rms_eps: c.rms_eps, iters: c.hc_iters };
        let mut module = 0;
        for il in 0..c.layers {
            let l = &self.layers[il];
            for (j, t) in chunk.iter_mut().enumerate() {
                let p = s.pos + j;
                if let (Some(en), Some(eg)) = (&c.engram, &l.engram) {
                    self.engram(mm, en, module, eg, t);
                }
                for ffn in [false, true] {
                    let (hct, norm) = if ffn { (&l.hc_ffn, &l.ffn_norm) } else { (&l.hc_attn, &l.attn_norm) };
                    let (pre, post, comb) = mixes(c, hct, &t.h);
                    // planted 11: the sub-layer uses its own mix instead of the previous one
                    let mixed = mix_down(&t.h, if planted(11) { &pre } else { &t.pre_mix }, e);
                    let mut x = vec![0f32; e];
                    rmsnorm(&mut x, &mixed, norm, c.rms_eps);
                    let y = if ffn { self.moe(mm, il, &x) } else { self.attention(mm, il, &mut s.layers, t, &x, p) };
                    let mut out = vec![0f32; hc::HC * e];
                    hc::post(&dims, &y, &t.h, &post, &comb, &mut out);
                    t.h = out;
                    t.pre_mix = pre;
                }
            }
            if l.engram.is_some() {
                module += 1;
            }
        }
        s.pos += tokens.len();
        s.high = s.high.max(s.pos);
        let from = match want {
            Want::All => 0,
            Want::Last => chunk.len().saturating_sub(1),
            Want::None => chunk.len(),
        };
        Ok(chunk[from..]
            .iter()
            .map(|t| {
                let x = mix_down(&t.h, &t.pre_mix, e);
                let mut n = vec![0f32; e];
                rmsnorm(&mut n, &x, &self.output_norm, c.rms_eps);
                self.output.all(mm, &n)
            })
            .collect())
    }
}
