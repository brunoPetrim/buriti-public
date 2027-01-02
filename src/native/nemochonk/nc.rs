//! Mistral 5 Nano (`nemochonk`) in the own engine: loader, forward pass and session state. A child module of `model.rs` (it sees the private `Tensor`,
//! `Session`, `matvec`, `matmat`...), like `nemotron_h/nh.rs`. EXPERIMENTAL.
//!
//! Sources, read as TEXT (never run): llama.cpp `src/models/nemochonk.cpp` (MIT) for the tensors, the metadata and the order of the operations, and the
//! scalar reference of the Sparkplug project (`crates/sparkplug-core/src/reference`, Apache-2.0) as a second reading of the same formulas. No code was copied.
//!
//! - Trunk: THREE residual streams, all starting as the token embedding. A block reads `norm(sum_s read[s] * stream[s])` and writes
//!   `stream[s] = sum_j mix[s][j] * stream[j] + write[s] * update`. The end of the model reads the streams once more (`hc_head_read`, `output_norm`).
//! - A layer is a mixer (gated delta product or attention) and, when the file has `ffn_norm`, a feed-forward block: dense, or latent MoE. The router and the
//!   routed experts of a MoE layer read the streams as they were BEFORE the mixer wrote (`hc_moe_read`, `ffn_pre_exp_norm`); the shared expert reads them after.
//! - Gated delta product (GDP, `head_count_kv == 0`): `q`, three `k` and three `v` per head go through one causal depthwise convolution (4 taps, no bias) and SiLU;
//!   `q` and `k` are scaled to length one; the state `S` (`64 x 128` per head) is multiplied by `exp(g)`, `g = softplus(alpha . x + b) * a <= 0`, then gets
//!   three updates in order `S += beta_j (v_j - S k_j) k_j^T`; the output is `S q / sqrt(128)`, gated by `silu(attn_gate . x)`, RMS-normalised per head.
//! - Attention (`head_count_kv == 1`): 16 query heads, one K/V head, NO rotary positions. An indexer keeps one 128-value key per position; past `top_k` (2048)
//!   visible positions only the `top_k` best ones are attended to.
//! - Every feed-forward block is `down(relu(16 tanh(up x / 16))^2)`.
//!
//! Not covered: the multi-token prediction block (skipped when present), images (a separate `mmproj` file), embeddings, GPU, the 8-bit KV cache, LoRA.
//!
//! One code path for one token and for a batch, equal bit for bit (tested): the recurrence visits the tokens in order, the products are `matvec` for one and
//! `matmat` for several, the routed experts are summed in expert-index order. The recurrent state lives in the `RecSlot` of `qwen35.rs`, the indexer keys in
//! `Session.gidx` (they are written by position, so a rewind needs nothing).

use super::qwen35::{l2_norm_head, new_rec_with, sigmoid, silu, softplus, Rec, RecSlot};
use super::*;
use crate::native::glm::dsa::dsa_select;
use crate::native::laguna::router::{route, Route};
use crate::native::nemochonk::planted;

/// Residual streams, delta updates per token, the limit of the activation: fixed by the architecture (llama.cpp refuses any other value too).
const STREAMS: usize = 3;
const STEPS: usize = 3;
const CLAMP: f32 = 16.0;

/// The weights with which a block reads and writes the three streams.
struct Hc {
    read: [f32; STREAMS],
    write: [f32; STREAMS],
    /// `mix[s][j]`: how much of stream `j` goes into stream `s`
    mix: [[f32; STREAMS]; STREAMS],
}

struct Gdp {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    gate: Tensor,
    alpha: Tensor,
    beta: Tensor,
    /// `taps[j * channels + c]`: tap `j` (the last one multiplies the newest input) of channel `c`
    taps: Vec<f32>,
    a: Vec<f32>,
    dt_b: Vec<f32>,
    norm: Vec<f32>,
}

struct Mqa {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    ix_q: Tensor,
    ix_k: Tensor,
    ix_w: Tensor,
    q_norm: (Vec<f32>, Vec<f32>),
    k_norm: (Vec<f32>, Vec<f32>),
}

enum Mixer {
    Gdp(Box<Gdp>),
    Mqa(Box<Mqa>),
}

struct Moe {
    gate_inp: Vec<f32>,
    bias: Vec<f32>,
    read: [f32; STREAMS],
    pre_norm: Vec<f32>,
    routed_norm: Vec<f32>,
    lat_down: Tensor,
    lat_up: Tensor,
    ups: Vec<Tensor>,
    downs: Vec<Tensor>,
    sh_up: Tensor,
    sh_down: Tensor,
    n_used: usize,
}

enum FfnKind {
    Dense { up: Tensor, down: Tensor },
    Moe(Box<Moe>),
}

struct Ffn {
    norm: Vec<f32>,
    hc: Hc,
    kind: FfnKind,
}

pub(super) struct NcLayer {
    norm: Vec<f32>,
    hc: Hc,
    mixer: Mixer,
    ffn: Option<Ffn>,
}

pub(crate) struct Nc {
    layers: Vec<NcLayer>,
    head_read: [f32; STREAMS],
    /// delta product: heads, key and value width of a head, convolution taps, lower limit of the decay exponent (0 = none)
    heads: usize,
    dk: usize,
    dv: usize,
    d_conv: usize,
    decay_min: f32,
    /// indexer: query heads, key width, positions kept
    ix_heads: usize,
    ix_dim: usize,
    top_k: usize,
    ln_eps: f32,
    route_norm: bool,
    route_scale: f32,
    /// the correction bias of the router is added to the logits, not to the probabilities
    bias_on_logits: bool,
}

impl Nc {
    pub(super) fn has_kv(&self, i: usize) -> bool {
        matches!(self.layers[i].mixer, Mixer::Mqa(_))
    }

    /// Values of the indexer cache of layer `i`.
    pub(super) fn gidx_len(&self, i: usize, ctx: usize) -> usize {
        if self.has_kv(i) {
            ctx * self.ix_dim
        } else {
            0
        }
    }

    fn channels(&self) -> usize {
        self.heads * (self.dk + STEPS * (self.dk + self.dv))
    }

    /// Bytes of recurrent state one copy of a session keeps.
    pub(crate) fn state_bytes(&self) -> usize {
        let m = (0..self.layers.len()).filter(|&i| !self.has_kv(i)).count();
        m * (self.heads * self.dv * self.dk + self.channels() * (self.d_conv - 1)) * 4
    }
}

/// A fresh recurrent slot: `st` = the delta-product state (`heads` blocks of `dv x dk`), `conv` = the last `d_conv - 1` inputs (row after row, oldest first).
pub(super) fn new_rec(n: &Nc, ctx: usize) -> RecSlot {
    let per = |len: usize| (0..n.layers.len()).map(|i| vec![0.0f32; if n.has_kv(i) { 0 } else { len }]).collect::<Vec<_>>();
    let cur = Rec { st: per(n.heads * n.dv * n.dk), conv: per(n.channels() * (n.d_conv - 1)), aux: Vec::new(), len: 0 };
    new_rec_with(cur, n.state_bytes(), ctx)
}

/// `relu(16 tanh(x / 16))^2` in place.
fn act(v: &mut [f32]) {
    for x in v.iter_mut() {
        // planted 1: no soft limit; planted 2: the ReLU is not squared
        let c = if planted(1) { *x } else { CLAMP * (*x * (1.0 / CLAMP)).tanh() };
        let r = c.max(0.0);
        *x = if planted(2) { r } else { r * r };
    }
}

/// `(x - mean) / sqrt(var + eps) * w + b` (ggml `NORM`).
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for ((v, w), b) in x.iter_mut().zip(w).zip(b) {
        // planted 3: the bias of the norm is ignored
        *v = (*v - mean) * inv * w + if planted(3) { 0.0 } else { *b };
    }
}

/// Dot product with 8 fixed accumulators.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// The inputs of one head for `n` tokens: `q` (`dk` per token), `k` (`STEPS x dk`), `v` (`STEPS x dv`), `beta` (`STEPS`), `decay` (`exp(g)`).
struct HeadIn<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    beta: &'a [f32],
    decay: &'a [f32],
}

/// The recurrence of one head over `n` tokens; writes `out[t * dv ..]`. The rows of the state do not depend on each other, so each row goes through all the
/// tokens while it is in the L1 cache; the result does not depend on how the tokens are split into calls.
#[inline(always)]
fn gdp_rows(dk: usize, dv: usize, n: usize, s: &mut [f32], h: &HeadIn, out: &mut [f32]) {
    let scale = if planted(4) { 1.0 } else { 1.0 / (dk as f32).sqrt() };
    for (j, row) in s.chunks_exact_mut(dk).enumerate().take(dv) {
        for t in 0..n {
            let eg = h.decay[t];
            for x in row.iter_mut() {
                *x *= eg;
            }
            // planted 5: only the first of the three updates runs
            for r in 0..if planted(5) { 1 } else { STEPS } {
                let k = &h.k[(t * STEPS + r) * dk..(t * STEPS + r + 1) * dk];
                let d = (h.v[(t * STEPS + r) * dv + j] - dot(row, k)) * h.beta[t * STEPS + r];
                for (x, kk) in row.iter_mut().zip(k) {
                    *x += d * kk;
                }
            }
            out[t * dv + j] = dot(row, &h.q[t * dk..(t + 1) * dk]) * scale;
        }
    }
}

/// The same code compiled for AVX2 (WITHOUT fused multiply-add: the same roundings, so the same bytes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gdp_rows_avx2(dk: usize, dv: usize, n: usize, s: &mut [f32], h: &HeadIn, out: &mut [f32]) {
    gdp_rows(dk, dv, n, s, h, out)
}

fn gdp_head(dk: usize, dv: usize, n: usize, s: &mut [f32], h: &HeadIn, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if !crate::native::force_generic() && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected; the function has no other requirement (its body is safe code).
        return unsafe { gdp_rows_avx2(dk, dv, n, s, h, out) };
    }
    gdp_rows(dk, dv, n, s, h, out)
}

/// Causal depthwise convolution and SiLU over `n` rows of `ch` channels; `hist` (`d_conv - 1` rows, oldest first) moves on.
fn conv_silu(x: &[f32], n: usize, ch: usize, taps: &[f32], k: usize, hist: &mut [f32]) -> Vec<f32> {
    let mut all = Vec::with_capacity(hist.len() + x.len());
    all.extend_from_slice(hist);
    all.extend_from_slice(x);
    let mut out = vec![0f32; n * ch];
    out.par_chunks_mut(ch).enumerate().for_each(|(t, o)| {
        for j in 0..k {
            // planted 6: the taps are applied in the reverse order
            let tap = if planted(6) { k - 1 - j } else { j };
            let (w, inp) = (&taps[tap * ch..(tap + 1) * ch], &all[(t + j) * ch..(t + j + 1) * ch]);
            for ((o, w), i) in o.iter_mut().zip(w).zip(inp) {
                *o += w * i;
            }
        }
        o.iter_mut().for_each(|v| *v = silu(*v));
    });
    // planted 7: the history of the convolution is not carried to the next call
    if !planted(7) {
        hist.copy_from_slice(&all[n * ch..]);
    }
    out
}

/// Experts and weights of one token, by increasing expert index.
fn pick(logits: &[f32], bias: &[f32], r: &Route, bias_on_logits: bool) -> Vec<(usize, f32)> {
    if !bias_on_logits {
        return route(logits, Some(bias), r);
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| (logits[b] + bias[b]).total_cmp(&(logits[a] + bias[a])).then(a.cmp(&b)));
    order.truncate(r.k);
    let mut w: Vec<f32> = order.iter().map(|&e| sigmoid(logits[e])).collect();
    if r.norm {
        let sum: f32 = w.iter().sum::<f32>().max(6.103515625e-5);
        w.iter_mut().for_each(|x| *x /= sum);
    }
    if r.scale != 0.0 {
        w.iter_mut().for_each(|x| *x *= r.scale);
    }
    let mut out: Vec<(usize, f32)> = order.into_iter().zip(w).collect();
    out.sort_by_key(|p| p.0);
    out
}

/// How many hidden values of the routed experts are zero after the squared ReLU, and how many whole groups of 8 and of 32 (what a kernel that reads a row block
/// by block could skip). Counted only with `BURITI_DIAG=1` or in the tests; printed by the diagnosis of the engine.
pub(crate) static ZEROS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn count_zeros(h: &[f32]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| cfg!(test) || std::env::var("BURITI_DIAG").is_ok_and(|v| v == "1")) {
        return;
    }
    let zero = |c: &[f32]| c.iter().all(|&x| x == 0.0);
    let add = |i: usize, n: usize| ZEROS[i].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    add(0, h.len());
    add(1, h.iter().filter(|&&x| x == 0.0).count());
    add(2, h.chunks(8).filter(|c| zero(c)).count() * 8);
    add(3, h.chunks(32).filter(|c| zero(c)).count() * 32);
}

/// `[total, zeros, in all-zero groups of 8, in all-zero groups of 32]` since the start.
pub(crate) fn zero_counts() -> [u64; 4] {
    std::array::from_fn(|i| ZEROS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// All the values of a tensor as f32, checked for the length.
fn values(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let t = load_tensor(g, name)?;
    if t.rows * t.cols != len {
        return Err(format!("unexpected shape of {name}"));
    }
    let mut out = vec![0f32; len];
    for (r, o) in out.chunks_mut(t.cols).enumerate() {
        dequant_row(t.dtype, t.row(&g.mmap[..], r), o);
    }
    Ok(out)
}

fn three(g: &Gguf, name: &str) -> Result<[f32; STREAMS], String> {
    values(g, name, STREAMS).map(|v| std::array::from_fn(|i| v[i]))
}

fn hc(g: &Gguf, layer: usize, part: &str) -> Result<Hc, String> {
    let p = |x: &str| format!("blk.{layer}.hc_{part}_{x}.weight");
    let m = values(g, &p("mix"), STREAMS * STREAMS)?;
    Ok(Hc { read: three(g, &p("read"))?, write: three(g, &p("write"))?, mix: std::array::from_fn(|s| std::array::from_fn(|j| m[s * STREAMS + j])) })
}

/// One value per layer: an array of the file, or one number for every layer.
fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Vec<usize>, String> {
    let bad = || format!("inconsistent hyperparameters in the model ({key})");
    match g.meta.get(key) {
        Some(Value::A(a)) if a.len() >= n => a.iter().take(n).map(|v| v.as_u64().map(|x| x as usize).ok_or_else(bad)).collect(),
        Some(Value::A(_)) => Err(bad()),
        Some(v) => v.as_u64().map(|x| vec![x as usize; n]).ok_or_else(bad),
        None => Err(format!("missing metadata: {key}")),
    }
}

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let key = |k: &str| format!("nemochonk.{k}");
    let int = |k: &str| g.u64(&key(k)).map(|x| x as usize);
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let unsupported = |what: &str| format!("nemochonk.{what} has a value the own engine does not support");
    let n_all = int("block_count")?;
    // the multi-token prediction block, when the file has one, is not loaded
    let n_next = int("nextn_predict_layers").unwrap_or(0);
    if n_all == 0 || n_all > 512 || n_next >= n_all {
        return Err(bad("block_count"));
    }
    let n_layer = n_all - n_next;
    let n_embd = int("embedding_length")?;
    let n_ctx_train = int("context_length").unwrap_or(4096);
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32;
    let ln_eps = g.f64(&key("attention.layer_norm_epsilon")).unwrap_or(1e-6) as f32;
    let n_head = int("attention.head_count")?;
    let head_dim = int("attention.key_length")?;
    let kvs = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    let ffs = per_layer(&g, &key("feed_forward_length"), n_layer)?;
    let ffe = per_layer(&g, &key("expert_feed_forward_length"), n_layer)?;
    if n_embd == 0 || n_embd > 1 << 20 || n_head == 0 || n_head > 4096 || head_dim == 0 || head_dim % 2 != 0 || head_dim > 512 || kvs.iter().any(|&k| k > 1) || ffs.iter().chain(&ffe).any(|&f| f > 1 << 24) {
        return Err(bad("layers"));
    }
    if int("attention.value_length").unwrap_or(head_dim) != head_dim {
        return Err(unsupported("attention.value_length"));
    }
    let (heads, dk, inner, d_conv) = (int("ssm.group_count")?, int("ssm.state_size")?, int("ssm.inner_size")?, int("ssm.conv_kernel")?);
    if heads == 0 || heads > 256 || dk == 0 || dk > 4096 || inner == 0 || inner > 1 << 20 || inner % heads != 0 || !(2..=64).contains(&d_conv) || int("ssm.time_step_rank").unwrap_or(heads) != heads {
        return Err(bad("ssm"));
    }
    let dv = inner / heads;
    let decay_min = g.f64(&key("ssm.decay_min")).unwrap_or(0.0) as f32;
    let (ix_heads, ix_dim, top_k) = (int("attention.indexer.head_count")?, int("attention.indexer.key_length")?, int("attention.indexer.top_k")?);
    if ix_heads == 0 || ix_heads > 256 || ix_dim == 0 || ix_dim > 4096 || top_k == 0 {
        return Err(bad("indexer"));
    }
    if int("hyper_connection.count")? != STREAMS {
        return Err(unsupported("hyper_connection.count"));
    }
    if int("expert_gating_func").unwrap_or(2) != 2 {
        return Err(unsupported("expert_gating_func"));
    }
    if int("expert_shared_count").unwrap_or(1) != 1 {
        return Err(unsupported("expert_shared_count"));
    }
    let bias_on_logits = match g.meta.get(&key("router_bias_space")).and_then(|v| v.as_str()) {
        Some("score") => false,
        Some("logit") => true,
        _ => return Err(unsupported("router_bias_space")),
    };
    let route_norm = g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false);
    let route_scale = g.f64(&key("expert_weights_scale")).unwrap_or(0.0) as f32;
    let n_expert = int("expert_count").unwrap_or(0);
    let n_used = int("expert_used_count").unwrap_or(0);
    let lat = int("moe_latent_size").unwrap_or(0);
    if ffe.iter().any(|&f| f > 0) && (n_expert == 0 || n_expert > 4096 || n_used == 0 || n_used > n_expert || lat == 0 || lat > 1 << 20) {
        return Err(bad("experts"));
    }

    let tok = Tokenizer::from_gguf(&g)?;
    let n_vocab = tok.vocab_size();
    let embd = load_tensor(&g, "token_embd.weight")?;
    let output = load_tensor(&g, "output.weight")?;
    if embd.cols != n_embd || embd.rows < n_vocab || output.cols != n_embd || output.rows < n_vocab {
        return Err("unexpected shape of token_embd/output".into());
    }
    let channels = heads * (dk + STEPS * (dk + dv));
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let mat = |name: &str, cols: usize, rows: usize| -> Result<Tensor, String> {
            let t = load_tensor(&g, &p(name))?;
            if t.cols != cols || t.rows != rows {
                return Err(format!("unexpected tensor shapes in layer {i} ({name})"));
            }
            Ok(t)
        };
        let vals = |name: &str, len: usize| values(&g, &p(name), len);
        let mixer = if kvs[i] == 0 {
            let taps = vals("ssm_conv1d.weight", d_conv * channels)?;
            Mixer::Gdp(Box::new(Gdp {
                wq: mat("attn_q.weight", n_embd, heads * dk)?,
                wk: mat("attn_k.weight", n_embd, heads * dk * STEPS)?,
                wv: mat("attn_v.weight", n_embd, inner * STEPS)?,
                wo: mat("attn_output.weight", inner, n_embd)?,
                gate: mat("attn_gate.weight", n_embd, inner)?,
                alpha: mat("ssm_alpha.weight", n_embd, heads)?,
                beta: mat("ssm_beta.weight", n_embd, heads * STEPS)?,
                // the file keeps the taps of a channel together; the convolution wants the channels of a tap together
                taps: (0..d_conv).flat_map(|j| taps.iter().skip(j).step_by(d_conv).copied()).collect(),
                a: vals("ssm_a.weight", heads)?,
                dt_b: vals("ssm_dt.bias", heads)?,
                norm: vals("ssm_norm.weight", inner)?,
            }))
        } else {
            Mixer::Mqa(Box::new(Mqa {
                wq: mat("attn_q.weight", n_embd, n_head * head_dim)?,
                wk: mat("attn_k.weight", n_embd, head_dim)?,
                wv: mat("attn_v.weight", n_embd, head_dim)?,
                wo: mat("attn_output.weight", n_head * head_dim, n_embd)?,
                ix_q: mat("indexer.attn_q_b.weight", n_embd, ix_heads * ix_dim)?,
                ix_k: mat("indexer.attn_k.weight", n_embd, ix_dim)?,
                ix_w: mat("indexer.proj.weight", n_embd, ix_heads)?,
                q_norm: (vals("indexer.q_norm.weight", n_embd)?, vals("indexer.q_norm.bias", n_embd)?),
                k_norm: (vals("indexer.k_norm.weight", ix_dim)?, vals("indexer.k_norm.bias", ix_dim)?),
            }))
        };
        let ffn = if ffs[i] == 0 && ffe[i] == 0 {
            None
        } else {
            let kind = if ffe[i] == 0 {
                FfnKind::Dense { up: mat("ffn_up.weight", n_embd, ffs[i])?, down: mat("ffn_down.weight", ffs[i], n_embd)? }
            } else {
                let f = ffe[i];
                let (up, down) = (mat("ffn_up_exps.weight", lat, f * n_expert)?, mat("ffn_down_exps.weight", f, lat * n_expert)?);
                FfnKind::Moe(Box::new(Moe {
                    gate_inp: vals("ffn_gate_inp.weight", n_embd * n_expert)?,
                    bias: vals("exp_probs_b.bias", n_expert)?,
                    read: three(&g, &p("hc_moe_read.weight"))?,
                    pre_norm: vals("ffn_pre_exp_norm.weight", n_embd)?,
                    routed_norm: vals("ffn_routed_norm.weight", lat)?,
                    lat_down: mat("ffn_latent_down.weight", n_embd, lat)?,
                    lat_up: mat("ffn_latent_up.weight", lat, n_embd)?,
                    ups: (0..n_expert).map(|e| up.slice_rows(e * f, f)).collect(),
                    downs: (0..n_expert).map(|e| down.slice_rows(e * lat, lat)).collect(),
                    sh_up: mat("ffn_up_shexp.weight", n_embd, f)?,
                    sh_down: mat("ffn_down_shexp.weight", f, n_embd)?,
                    n_used,
                }))
            };
            Some(Ffn { norm: vals("ffn_norm.weight", n_embd)?, hc: hc(&g, i, "ffn")?, kind })
        };
        layers.push(NcLayer { norm: vals("attn_norm.weight", n_embd)?, hc: hc(&g, i, "attn")?, mixer, ffn });
    }
    let out_norm = values(&g, "output_norm.weight", n_embd)?;
    let head_read = three(&g, "hc_head_read.weight")?;

    // the same repacking as in the other families (layer matrices only, never the embedding or the output)
    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = match &mut l.mixer {
                Mixer::Gdp(m) => vec![&mut m.wq, &mut m.wk, &mut m.wv, &mut m.wo, &mut m.gate],
                Mixer::Mqa(m) => vec![&mut m.wq, &mut m.wk, &mut m.wv, &mut m.wo],
            };
            match l.ffn.as_mut().map(|f| &mut f.kind) {
                Some(FfnKind::Dense { up, down }) => ts.extend([up, down]),
                Some(FfnKind::Moe(m)) => {
                    let m = &mut **m;
                    ts.extend([&mut m.sh_up, &mut m.sh_down, &mut m.lat_down, &mut m.lat_up]);
                    ts.extend(m.ups.iter_mut().chain(m.downs.iter_mut()));
                }
                None => {}
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let nc = Nc { layers, head_read, heads, dk, dv, d_conv, decay_min, ix_heads, ix_dim, top_k, ln_eps, route_norm, route_scale, bias_on_logits };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff: 0, n_head, n_kv: 1, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot: head_dim, rope_mscale: 1.0, n_expert, n_expert_used: n_used, moe_norm: route_norm, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq_local: Vec::new(),
        inv_freq: Vec::new(),
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: None,
        mrope: None,
        lora: None,
        oss: None,
        lag: None,
        g4: None,
        ds2: None,
        glm: None,
        bl3: None,
        ink: None,
        ds41: None,
        nh: None,
        nc: Some(nc),
        qk: None,
        attn_temp: None,
        q4x: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
        kv_q4: std::sync::atomic::AtomicBool::new(false),
    })
}

impl Model {
    fn mm_nc(&self, t: &Tensor, xs: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * t.rows];
        if n == 1 {
            self.matvec(t, xs, &mut out, &mut ActCache::default());
        } else {
            self.matmat(t, xs, n, t.rows, &mut out);
        }
        out
    }

    /// `norm(sum_s w[s] * stream[s])` for the `n` tokens.
    fn nc_read(&self, streams: &[Vec<f32>; STREAMS], w: &[f32; STREAMS], norm: &[f32], n: usize) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut out = vec![0.0f32; n * d];
        out.par_chunks_mut(d).enumerate().for_each_init(
            || vec![0.0f32; d],
            |sum, (t, o)| {
                for (i, s) in sum.iter_mut().enumerate() {
                    let j = t * d + i;
                    *s = w[0] * streams[0][j] + w[1] * streams[1][j] + w[2] * streams[2][j];
                }
                rmsnorm(o, sum, norm, self.cfg.eps);
            },
        );
        out
    }

    fn nc_write(&self, streams: &mut [Vec<f32>; STREAMS], hc: &Hc, update: &[f32]) {
        for (i, &u) in update.iter().enumerate() {
            let old: [f32; STREAMS] = std::array::from_fn(|s| streams[s][i]);
            for s in 0..STREAMS {
                // planted 8: the streams are not mixed (each one keeps only its own part); planted 9: every stream gets the whole update
                let kept = if planted(8) { hc.mix[s][s] * old[s] } else { hc.mix[s][0] * old[0] + hc.mix[s][1] * old[1] + hc.mix[s][2] * old[2] };
                streams[s][i] = kept + if planted(9) { u } else { hc.write[s] * u };
            }
        }
    }

    fn nc_ffn(&self, up: &Tensor, down: &Tensor, xs: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.mm_nc(up, xs, n);
        act(&mut h);
        self.mm_nc(down, &h, n)
    }

    /// The gated delta product of one layer.
    fn nc_gdp(&self, c: &Nc, m: &Gdp, st: &mut [f32], conv: &mut [f32], x: &[f32], n: usize) -> Vec<f32> {
        let (h, dk, dv) = (c.heads, c.dk, c.dv);
        let (ch, inner) = (c.channels(), h * dv);
        if planted(10) {
            st.fill(0.0); // planted 10: the state is lost at every call
        }
        let (q, k, v) = (self.mm_nc(&m.wq, x, n), self.mm_nc(&m.wk, x, n), self.mm_nc(&m.wv, x, n));
        let mut qkv = Vec::with_capacity(n * ch);
        for t in 0..n {
            for (part, w) in [(&q, h * dk), (&k, h * dk * STEPS), (&v, inner * STEPS)] {
                qkv.extend_from_slice(&part[t * w..(t + 1) * w]);
            }
        }
        let mut mixed = conv_silu(&qkv, n, ch, &m.taps, c.d_conv, conv);
        // q and the three k of every head: length one
        for row in mixed.chunks_exact_mut(ch) {
            for u in row[..h * dk * (1 + STEPS)].chunks_exact_mut(dk) {
                l2_norm_head(u, 1e-6);
            }
        }
        let beta: Vec<f32> = self.mm_nc(&m.beta, x, n).into_iter().map(sigmoid).collect();
        let decay: Vec<f32> = self.mm_nc(&m.alpha, x, n).iter().enumerate().map(|(i, &a)| {
            // planted 11: the bias of the decay is ignored; planted 12: no decay at all
            let g = softplus(a + if planted(11) { 0.0 } else { m.dt_b[i % h] }) * m.a[i % h];
            let g = if c.decay_min < 0.0 && !planted(13) { g.clamp(c.decay_min, 0.0) } else { g };
            if planted(12) { 1.0 } else { g.exp() }
        }).collect();
        // one head at a time: its inputs token after token, its block of the state
        let per_head: Vec<Vec<f32>> = st
            .par_chunks_mut(dv * dk)
            .enumerate()
            .map(|(hh, s)| {
                let (mut hq, mut hk, mut hv) = (Vec::with_capacity(n * dk), Vec::with_capacity(n * dk * STEPS), Vec::with_capacity(n * dv * STEPS));
                let (mut hb, mut hd) = (Vec::with_capacity(n * STEPS), Vec::with_capacity(n));
                for t in 0..n {
                    let row = &mixed[t * ch..(t + 1) * ch];
                    hq.extend_from_slice(&row[hh * dk..(hh + 1) * dk]);
                    for r in 0..STEPS {
                        // step r of ALL the heads comes before step r + 1; planted 14: the layout is head after head
                        let at = if planted(14) { hh * STEPS + r } else { r * h + hh };
                        hk.extend_from_slice(&row[(h + at) * dk..(h + at + 1) * dk]);
                        let v0 = h * dk * (1 + STEPS) + at * dv;
                        hv.extend_from_slice(&row[v0..v0 + dv]);
                        hb.push(beta[t * h * STEPS + at]);
                    }
                    hd.push(decay[t * h + hh]);
                }
                let mut out = vec![0.0f32; n * dv];
                gdp_head(dk, dv, n, s, &HeadIn { q: &hq, k: &hk, v: &hv, beta: &hb, decay: &hd }, &mut out);
                out
            })
            .collect();
        let gate = self.mm_nc(&m.gate, x, n);
        let mut y = vec![0.0f32; n * inner];
        let mut tmp = vec![0.0f32; dv];
        for t in 0..n {
            for hh in 0..h {
                let at = hh * dv;
                for i in 0..dv {
                    // planted 15: no gate
                    let gv = if planted(15) { 1.0 } else { silu(gate[t * inner + at + i]) };
                    tmp[i] = per_head[hh][t * dv + i] * gv;
                }
                rmsnorm(&mut y[t * inner + at..t * inner + at + dv], &tmp, &m.norm[at..at + dv], self.cfg.eps);
            }
        }
        self.mm_nc(&m.wo, &y, n)
    }

    /// The attention of layer `li` for the tokens at `start..start + n`; writes the K/V rows and the indexer keys of the layer.
    fn nc_mqa(&self, c: &Nc, m: &Mqa, s: &mut Session, li: usize, x: &[f32], start: usize, n: usize) -> Vec<f32> {
        let (hd, nh, d, id) = (self.cfg.head_dim, self.cfg.n_head, self.cfg.n_embd, c.ix_dim);
        let q_dim = nh * hd;
        let q = self.mm_nc(&m.wq, x, n);
        let (k, v, mut ik) = (self.mm_nc(&m.wk, x, n), self.mm_nc(&m.wv, x, n), self.mm_nc(&m.ix_k, x, n));
        for i in 0..n {
            let pos = start + i;
            store_f16(&k[i * hd..(i + 1) * hd], &mut s.k[li][pos * hd..(pos + 1) * hd]);
            store_f16(&v[i * hd..(i + 1) * hd], &mut s.v[li][pos * hd..(pos + 1) * hd]);
            let row = &mut ik[i * id..(i + 1) * id];
            layer_norm(row, &m.k_norm.0, &m.k_norm.1, c.ln_eps);
            s.gidx[li][pos * id..(pos + 1) * id].copy_from_slice(row);
        }
        // the queries of the indexer are needed only when a token of this call sees more than `top_k` positions
        let sparse = start + n > c.top_k && !planted(16); // planted 16: every position is attended to
        let (iq, iw) = if sparse {
            let mut xn = x.to_vec();
            xn.chunks_exact_mut(d).for_each(|r| layer_norm(r, &m.q_norm.0, &m.q_norm.1, c.ln_eps));
            (self.mm_nc(&m.ix_q, &xn, n), self.mm_nc(&m.ix_w, x, n))
        } else {
            (Vec::new(), Vec::new())
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc, keys) = (&s.k[li], &s.v[li], &s.gidx[li]);
        let mut att = vec![0.0f32; n * q_dim];
        // a token on its own is split by groups of heads, a batch by tokens; a head never depends on the others
        let parts = if n == 1 { nh.min(4) } else { 1 };
        let parts = if nh % parts == 0 { parts } else { 1 };
        let sel: Vec<Option<(Vec<u16>, Vec<u16>)>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vis = start + i + 1;
                if !sparse || vis <= c.top_k {
                    return None;
                }
                let ids = dsa_select(c.ix_heads, id, c.top_k, &iq[i * c.ix_heads * id..(i + 1) * c.ix_heads * id], &iw[i * c.ix_heads..(i + 1) * c.ix_heads], keys, vis);
                let gather = |src: &[u16]| ids.iter().flat_map(|&p| src[p * hd..(p + 1) * hd].iter().copied()).collect::<Vec<u16>>();
                Some((gather(kc), gather(vc)))
            })
            .collect();
        let per = nh / parts;
        att.par_chunks_mut(per * hd).enumerate().for_each(|(idx, out)| {
            let (i, g) = (idx / parts, idx % parts);
            let qg = &q[i * q_dim + g * per * hd..i * q_dim + (g + 1) * per * hd];
            let (kk, vv, seen): (&[u16], &[u16], usize) = match &sel[i] {
                Some((k, v)) => (k, v, k.len() / hd),
                None => (kc, vc, start + i + 1),
            };
            // planted 17: in a batch the last token sees one position fewer
            let seen = if planted(17) && n > 1 && i == n - 1 && seen > 1 { seen - 1 } else { seen };
            let mut sc = vec![0.0f32; per * seen];
            crate::native::vmath::attend_group(qg, kk, vv, seen - 1, 0, per, hd, hd, scale, &mut sc, out);
        });
        self.mm_nc(&m.wo, &att, n)
    }

    /// The sum of the routed experts of `n` tokens of `xin` (latent width), in expert-index order.
    fn nc_routed(&self, m: &Moe, sel: &[Vec<(usize, f32)>], xin: &[f32], n: usize) -> Vec<f32> {
        let lat = m.lat_down.rows;
        let mut out = vec![0.0f32; n * lat];
        let mut users: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = Default::default();
        for (i, list) in sel.iter().enumerate() {
            for &(e, w) in list {
                users.entry(e).or_default().push((i, w));
            }
        }
        for (e, list) in &users {
            let x: Vec<f32> = list.iter().flat_map(|&(i, _)| xin[i * lat..(i + 1) * lat].iter().copied()).collect();
            let mut h = self.mm_nc(&m.ups[*e], &x, list.len());
            act(&mut h);
            count_zeros(&h);
            let y = self.mm_nc(&m.downs[*e], &h, list.len());
            for (&(i, w), y) in list.iter().zip(y.chunks_exact(lat)) {
                for (o, v) in out[i * lat..(i + 1) * lat].iter_mut().zip(y) {
                    *o += w * v;
                }
            }
        }
        out
    }

    /// The MoE block: `x` feeds the shared expert, `routed_in` (read before the mixer) the router and the routed experts.
    fn nc_moe(&self, c: &Nc, m: &Moe, x: &[f32], routed_in: &[f32], n: usize) -> Vec<f32> {
        let (d, lat) = (self.cfg.n_embd, m.lat_down.rows);
        let r = Route { k: m.n_used, norm: c.route_norm, scale: c.route_scale };
        let mut sel: Vec<Vec<(usize, f32)>> = routed_in.par_chunks_exact(d).map(|row| pick(&moe_logits(&m.gate_inp, row), &m.bias, &r, c.bias_on_logits)).collect();
        // planted 18: every chosen expert weighs the same (a wrong common scale cannot be seen: the sum is normalised below)
        if planted(18) {
            sel.iter_mut().flatten().for_each(|e| e.1 = 1.0);
        }
        let latent = self.mm_nc(&m.lat_down, routed_in, n);
        let sum = self.nc_routed(m, &sel, &latent, n);
        let mut normed = vec![0.0f32; n * lat];
        for (o, y) in normed.chunks_exact_mut(lat).zip(sum.chunks_exact(lat)) {
            // planted 19: the sum of the experts is not normalised
            if planted(19) {
                o.copy_from_slice(y);
            } else {
                rmsnorm(o, y, &m.routed_norm, self.cfg.eps);
            }
        }
        let mut out = self.mm_nc(&m.lat_up, &normed, n);
        // planted 20: the shared expert is dropped
        if !planted(20) {
            for (o, v) in out.iter_mut().zip(self.nc_ffn(&m.sh_up, &m.sh_down, x, n)) {
                *o += v;
            }
        }
        out
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_nc(&self, c: &Nc, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let d = self.cfg.n_embd;
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < self.cfg.n_vocab), "nemochonk: position or token out of range");
        let mut rec = s.rec.take().expect("a nemochonk session carries its recurrent state");
        // the recurrent state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "recurrent state is at position {} but the call starts at {start}", rec.cur.len);
        let mut x = vec![0.0f32; n * d];
        for (o, &t) in x.chunks_exact_mut(d).zip(tokens) {
            dequant_row(self.embd.dtype, self.embd.row(&self.gguf.mmap[..], t as usize), o);
        }
        let mut streams: [Vec<f32>; STREAMS] = [x.clone(), x.clone(), x];
        for (li, l) in c.layers.iter().enumerate() {
            let xn = self.nc_read(&streams, &l.hc.read, &l.norm, n);
            let mut early = match l.ffn.as_ref().map(|f| &f.kind) {
                Some(FfnKind::Moe(m)) => Some(self.nc_read(&streams, &m.read, &m.pre_norm, n)),
                _ => None,
            };
            let y = match &l.mixer {
                Mixer::Gdp(m) => self.nc_gdp(c, m, &mut rec.cur.st[li], &mut rec.cur.conv[li], &xn, n),
                Mixer::Mqa(m) => self.nc_mqa(c, m, s, li, &xn, start, n),
            };
            self.nc_write(&mut streams, &l.hc, &y);
            if let Some(f) = &l.ffn {
                let xn = self.nc_read(&streams, &f.hc.read, &f.norm, n);
                let y = match &f.kind {
                    FfnKind::Dense { up, down } => self.nc_ffn(up, down, &xn, n),
                    FfnKind::Moe(m) => {
                        // planted 21: the router reads the streams after the mixer wrote
                        if planted(21) {
                            early = Some(self.nc_read(&streams, &m.read, &m.pre_norm, n));
                        }
                        self.nc_moe(c, m, &xn, early.as_deref().expect("a MoE layer reads the streams before its mixer"), n)
                    }
                };
                self.nc_write(&mut streams, &f.hc, &y);
            }
        }
        rec.cur.len = start + n;
        s.rec = Some(rec);
        if want_logits {
            let last: [Vec<f32>; STREAMS] = std::array::from_fn(|i| streams[i][(n - 1) * d..].to_vec());
            // planted 22: the end of the model reads only the first stream
            let w = if planted(22) { [1.0, 0.0, 0.0] } else { c.head_read };
            let xn = self.nc_read(&last, &w, &self.out_norm, 1);
            s.xn.copy_from_slice(&xn);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

#[cfg(test)]
#[path = "nc_tests.rs"]
mod tests;
