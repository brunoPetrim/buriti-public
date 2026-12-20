//! Qwen3.8-Flash-Next (`general.architecture = "qwen4exp"`, text only) in the own engine. Submodule of `model.rs`, like
//! `qwen35.rs` (it uses the private `Tensor`, `Session`, `matvec`, `matmat`, `Moe`...): `Model::forward*` come here when `q4x` exists.
//!
//! What the model is, read from the llama.cpp b12606 sources as text (`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.cpp`,
//! `ggml/src/ggml-cpu/ops.cpp` for the lightning indexer; MIT), from the real first shard of Qwen3.8-Flash-Next-UD-Q4_K_XL (the
//! metadata, the tokenizer and the chat template) and from the tensor names and shapes of the 207 M random-weight micro model
//! `Lynxpda/micro-qwen4exp` (which has every tensor kind of the real one, at small sizes):
//!
//! - **hyper-connections (HC)**: the residual stream is `hc` (4) parallel copies of the hidden vector, `[hc, n_embd]` per token, not
//!   one. Before every mixer and every FFN a small module reads the streams: `xn_s = rmsnorm(x_s) * w_s` per stream, `lo =
//!   silu(down . xn / hc)`, `gate = up . lo`, the block input is `(1/hc) * sum_s xn_s * sigmoid(gate_s)` and `inject = inject_w . xn /
//!   hc` (`hc` numbers). After the block every stream gets the output back: `x_s += out * 2 * sigmoid(inject_s)`. There is no output
//!   norm: the last HC module (`output_hc_*`, no inject) mixes the streams into the vector the output matrix reads;
//! - **mixers** (layer `i` is full attention when `(i + 1) % full_attention_interval == 0`, else Gated DeltaNet): the Gated DeltaNet is
//!   the one of Qwen3.5 (same conv, same L2 norms, same delta rule and `h % H_k` head mapping) with ONE numerical difference: the
//!   output gate is `sigmoid(z)`, not `silu(z)`; the full attention is Qwen3-Next's (`[query | gate]` per head, per-head RMS norms,
//!   NeoX RoPE on the first `rope.dimension_count` dimensions; the M-RoPE sections `[11, 11, 10, 0]` add up to the pair count, so text
//!   positions make it plain NeoX) and every full-attention layer of the trunk is **QSA**: a cheap indexer picks which cells it reads;
//! - **QSA selection** (`compress_ratio` = `kpool` = 4, `indexer.top_k` = 2048): the indexer keeps for every cell a raw key
//!   `k_proj(x)` (128 values, stored as f16); a complete block of `kpool` consecutive cells has a pooled key = `rope(rmsnorm(mean of
//!   its raw keys), position of its first cell)`; a query scores each complete block that ends at or before it with `sum_h
//!   max(q_h . pooled, 0) / sqrt(128)` (`q_h` = `rope(rmsnorm(q_proj(x)))` per indexer head), keeps the best `top_k / kpool` blocks and
//!   ALSO the cells of its own incomplete block, and attends to exactly those cells (the usual softmax over them). With at most `top_k /
//!   kpool` complete blocks before the query (contexts up to 2051 tokens) nothing is dropped, so QSA is the plain causal attention
//!   there and no score is needed (the code takes that shortcut and the tests check that it equals the full selection);
//! - **n-gram embedding (PLE)**: layer 1 only. For every token the 2- and 3-gram hashes of the context (`mixed = (t0 * m0) ^ (t1 *
//!   m1) [^ (t2 * m2)]` in 64-bit wrapping arithmetic, an EOS in the window cuts everything at or before it, a missing predecessor
//!   counts as an EOS) pick `heads_per_ngram` rows each of one huge table (`row = mixed % vocab[h] + offset[h]`, 16 heads of 160 values
//!   concatenated to `n_embd`); the table is about 29 GB and is read through the memory map, one row at a time, never copied. The
//!   layer then adds a gated value and a dilated causal convolution of it to the hidden streams (see `ple_apply`);
//! - **MoE**: 512 routed experts of which 10 are used (softmax over all, top-k, weights renormalised) plus one shared expert scaled by
//!   `sigmoid(dot(x, ffn_gate_inp_shexp))`, exactly the FFN of Qwen3-Next that `qwen35.rs` already has (`expert_weights_scale` is not
//!   in the files; another value is refused);
//! - not implemented: the vision tower, the multi-token-prediction head (a separate file; the trunk ignores it), tool calls (the
//!   template's XML call format is refused, like Qwen3.5's).
//!
//! Recurrent state: the Gated DeltaNet state and conv of every linear layer (as `qwen35.rs`) plus `Rec::aux`: `aux[0]` = the last
//! `ngram - 1` tokens (count first) for the n-gram hash and `aux[1]` = the convolution history of the n-gram layer. Both follow the
//! checkpoint and ring rules of `RecSlot`, so a reused prefix restores them with the rest. The QSA indexer keys live in
//! `Session::ix`, indexed by position like the KV cache (a cut needs nothing: a later token overwrites them before they are read).
//!
//! One code path (generic Rust; the matrix products use the engine's kernels). One token and a batch run the SAME function
//! (`q4x_core`); only the matrix product differs (`matvec` for one, `matmat` for a batch, kept strictly equal by the engine), so batch ==
//! sequential is bit-exact by construction and is tested, state bytes and indexer bytes included.

use super::qwen35::{dot8, gdn_head, h_off, l2_norm_head, new_rec_with, sigmoid, silu, softplus, Rec, RecSlot};
use super::*;

/// Only in tests: planted defects (CLAUDE.md principle 3). Outside the tests `planted` is always false and disappears.
#[cfg(test)]
pub(super) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// A defect can also be planted from the built test executable: `BURITI_PLANT_Q4X=<id>` (read once per process), so one executable proves every plant.
#[cfg(test)]
fn env_plant() -> u32 {
    static E: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("BURITI_PLANT_Q4X").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
#[cfg(test)]
#[inline(always)]
fn planted(id: u32) -> bool {
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env_plant() == id
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_id: u32) -> bool {
    false
}

/// One hyper-connection module: the per-stream norm weights (`hc * n_embd`, stream-major), the two matrices and the optional inject.
pub(super) struct HcW {
    norm: Vec<f32>,
    down: Tensor,
    up: Tensor,
    /// `hc` rows; `None` for the head module
    inject: Option<Tensor>,
}

pub(super) struct LinLayer4 {
    wqkv: Tensor,
    wz: Tensor,
    beta: Tensor,
    alpha: Tensor,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    wout: Tensor,
}

/// The indexer of a QSA layer.
pub(super) struct QsaIdx {
    q_proj: Tensor,
    k_proj: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

pub(super) struct AttnLayer4 {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// `Some` = a QSA layer; `None` = dense causal attention (the MTP block's kind; never in a trunk file seen so far)
    idx: Option<QsaIdx>,
}

pub(super) enum Mixer4 {
    Attn(AttnLayer4),
    Lin(LinLayer4),
}

/// The per-layer tensors of the n-gram embedding.
pub(super) struct Ple {
    key: Tensor,
    value: Tensor,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `hc * n_embd` channels of `kern` taps (tap `kern - 1` multiplies the newest input)
    conv: Vec<f32>,
}

pub(super) struct MoeFfn4 {
    moe: Moe,
    sh_gate: Tensor,
    sh_up: Tensor,
    sh_down: Tensor,
    sh_inp: Vec<f32>,
}

pub(super) struct Layer4 {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: Mixer4,
    ple: Option<Ple>,
    ffn: MoeFfn4,
}

/// The model-wide part of the n-gram embedding.
pub(super) struct PleGlobal {
    /// `[head_dim, rows]` (rows = sum of the head vocabularies, about 320 million in the real file); never copied
    table: Tensor,
    /// optional per-tensor scale of a quantized table (`per_layer_token_embd.scale`), 1 when absent
    scale: f32,
    n_gram: usize,
    per_gram: usize,
    head_dim: usize,
    n_heads: usize,
    eos: u32,
    mult: Vec<u64>,
    offs: Vec<u64>,
    vocab: Vec<u64>,
    kern: usize,
}

pub(super) struct Q4x {
    layers: Vec<Layer4>,
    head: HcW,
    ple: Option<PleGlobal>,
    hc: usize,
    hc_lr: usize,
    s: usize,
    h_k: usize,
    h_v: usize,
    conv_k: usize,
    conv_dim: usize,
    key_dim: usize,
    value_dim: usize,
    inv_freq: Vec<f32>,
    idx_dim: usize,
    idx_heads: usize,
    top_k: usize,
    kpool: usize,
    ff_scratch: usize,
}

impl Q4x {
    /// does layer `i` keep a KV cache (full attention)?
    pub(super) fn has_kv(&self, i: usize) -> bool {
        matches!(self.layers[i].mixer, Mixer4::Attn(_))
    }

    /// `u16` entries of the indexer cache of layer `i` for a context of `ctx` positions (`raw key | pooled key` per position as f16)
    pub(super) fn ix_len(&self, i: usize, ctx: usize) -> usize {
        match &self.layers[i].mixer {
            Mixer4::Attn(a) if a.idx.is_some() => ctx * 2 * self.idx_dim,
            _ => 0,
        }
    }

    fn ple_hist_len(&self) -> usize {
        self.ple.as_ref().map_or(0, |p| p.kern.saturating_sub(1) * p.n_gram)
    }

    /// bytes of recurrent state one session keeps for one copy
    pub(super) fn state_bytes(&self, n_embd: usize) -> usize {
        let lin = self.layers.iter().filter(|l| matches!(l.mixer, Mixer4::Lin(_))).count();
        let aux = self.ple.as_ref().map_or(0, |p| p.n_gram + n_embd * self.hc * self.ple_hist_len());
        (lin * (self.h_v * self.s * self.s + self.conv_dim * (self.conv_k - 1)) + aux) * 4
    }
}

pub(super) fn new_rec(q: &Q4x, n_embd: usize, ctx: usize) -> RecSlot {
    let lin = |l: &Layer4| matches!(l.mixer, Mixer4::Lin(_));
    let aux = match &q.ple {
        Some(p) => vec![vec![0.0f32; p.n_gram], vec![0.0f32; n_embd * q.hc * q.ple_hist_len()]],
        None => Vec::new(),
    };
    let cur = Rec {
        st: q.layers.iter().map(|l| if lin(l) { vec![0.0; q.h_v * q.s * q.s] } else { Vec::new() }).collect(),
        conv: q.layers.iter().map(|l| if lin(l) { vec![0.0; q.conv_dim * (q.conv_k - 1)] } else { Vec::new() }).collect(),
        aux,
        len: 0,
    };
    new_rec_with(cur, q.state_bytes(n_embd), ctx)
}

/// `arch` is always `qwen4exp`; the hyperparameters are read and checked here, the tensors by name (the converter may write the
/// matrices that read the same input merged, `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`, `ffn_gate_up_exps`: both forms load).
pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let arch = "qwen4exp";
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer_all = g.u64(&key("block_count"))? as usize;
    // Qwen4-35B-A3B keeps its multi-token-prediction layer INSIDE the trunk file (`block_count` = 40 + 1, `nextn_predict_layers` = 1, tensors `blk.40.*`):
    // it is not part of the trunk (planted defect 17: it is counted as a trunk layer)
    let n_next = if planted(17) { 0 } else { g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize };
    if n_next >= n_layer_all {
        return Err(bad("nextn_predict_layers"));
    }
    if n_next > 0 && !g.tensors.contains_key("blk.0.hc_attn_norm.weight") {
        return Err("this GGUF is the multi-token-prediction sidecar of Qwen3.8-Flash-Next, not the model: load the main file".into());
    }
    let n_layer = n_layer_all - n_next;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let ne = g.u64(&key("expert_count"))? as usize;
    let nu = g.u64(&key("expert_used_count"))? as usize;
    if ne == 0 || nu == 0 || nu > ne || ne > 4096 {
        return Err(bad("expert_count"));
    }
    let fe = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    let fs = g.u64(&key("expert_shared_feed_forward_length")).map(|x| x as usize).unwrap_or(fe);
    if fe == 0 || fs == 0 {
        return Err(bad("expert_feed_forward_length"));
    }
    // a scale of the routing weights other than 1 is not implemented: refuse rather than compute wrong numbers
    if let Some(sc) = g.f64(&key("expert_weights_scale")) {
        if sc != 0.0 && sc != 1.0 {
            return Err(format!("{arch}.expert_weights_scale = {sc}: not supported by the own engine"));
        }
    }
    let n_head = g.u64(&key("attention.head_count"))? as usize;
    let n_kv = g.u64(&key("attention.head_count_kv"))? as usize;
    let head_dim = g.u64(&key("attention.key_length"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let n_rot = g.u64(&key("rope.dimension_count")).map(|x| x as usize).unwrap_or(head_dim);
    if n_layer == 0 || n_head == 0 || n_kv == 0 || n_head % n_kv != 0 || head_dim == 0 || head_dim % 2 != 0 || head_dim > 512 || n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
        return Err(bad("attention"));
    }
    if let Ok(x) = g.u64(&key("attention.value_length")) {
        if x as usize != head_dim {
            return Err(format!("{arch}.attention.value_length = {x} differs from key_length = {head_dim}: not supported by the own engine"));
        }
    }
    // text only: the used rotary sections add up to the number of pairs, the 4th is 0 (every axis then carries the text position)
    let list = g.meta.get(&key("rope.dimension_sections")).and_then(Value::as_arr).ok_or_else(|| bad("rope.dimension_sections"))?;
    let list: Vec<usize> = list.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("rope.dimension_sections"))).collect::<Result<_, _>>()?;
    if list.len() < 3 || list.iter().any(|&x| x > 4096) || list[3..].iter().any(|&x| x != 0) || list[..3].iter().sum::<usize>() != n_rot / 2 {
        return Err(bad("rope.dimension_sections"));
    }
    let conv_k = g.u64(&key("ssm.conv_kernel"))? as usize;
    let s = g.u64(&key("ssm.state_size"))? as usize;
    let h_k = g.u64(&key("ssm.group_count"))? as usize;
    let h_v = g.u64(&key("ssm.time_step_rank"))? as usize;
    let inner = g.u64(&key("ssm.inner_size"))? as usize;
    let interval = g.u64(&key("full_attention_interval")).unwrap_or(4) as usize;
    if conv_k < 2 || conv_k > 16 || s == 0 || s % 8 != 0 || s > 1024 || h_k == 0 || h_v == 0 || h_v % h_k != 0 || inner != s * h_v || interval == 0 {
        return Err(bad("ssm"));
    }
    let (key_dim, value_dim) = (s * h_k, s * h_v);
    let conv_dim = 2 * key_dim + value_dim;
    // hyper-connections
    let hc = g.u64(&key("hyper_connection.count"))? as usize;
    let hc_lr = g.u64(&key("hyper_connection.low_rank"))? as usize;
    if hc <= 1 || hc > 16 || hc_lr == 0 || hc_lr > 65536 {
        return Err(bad("hyper_connection"));
    }
    let hc_dim = hc * n_embd;
    // the QSA indexer
    let idx_heads = g.u64(&key("attention.indexer.head_count"))? as usize;
    let idx_dim = g.u64(&key("attention.indexer.key_length"))? as usize;
    let top_k = g.u64(&key("attention.indexer.top_k"))? as usize;
    if idx_heads == 0 || idx_dim == 0 || idx_dim % 2 != 0 || idx_dim > 1024 || idx_dim < n_rot || top_k == 0 {
        return Err(bad("attention.indexer"));
    }
    let ratios: Vec<usize> = match g.meta.get(&key("attention.compress_ratios")).and_then(Value::as_arr) {
        Some(a) => a.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("attention.compress_ratios"))).collect::<Result<_, _>>()?,
        None => vec![0; n_layer_all],
    };
    if ratios.len() < n_layer {
        return Err(bad("attention.compress_ratios"));
    }
    let mut kpool = 0usize;
    for &r in &ratios[..n_layer] {
        if r == 0 {
            continue;
        }
        if kpool != 0 && r != kpool {
            return Err(bad("QSA layers must share one compress ratio"));
        }
        kpool = r;
    }
    if kpool == 1 || (kpool > 0 && top_k % kpool != 0) || kpool > 64 {
        return Err(bad("QSA needs a compress ratio above 1 that divides the budget"));
    }
    // the n-gram embedding: absent keys = absent module
    let ple_layers: Vec<usize> = match g.meta.get(&key("ple.layers")).and_then(Value::as_arr) {
        Some(a) => a.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("ple.layers"))).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    if ple_layers.len() > 1 {
        return Err(format!("{arch}.ple.layers lists {} layers, but only one n-gram layer is supported", ple_layers.len()));
    }
    if ple_layers.iter().any(|&l| l >= n_layer) {
        return Err(bad("ple.layers"));
    }

    let tok = Tokenizer::from_gguf(&g)?;
    let n_vocab = tok.vocab_size();
    let t = |name: &str| load_tensor(&g, name);
    let v = |name: &str| load_vec(&g, name);
    let t_opt = |name: &str| -> Option<Result<Tensor, String>> { if g.tensors.contains_key(name) { Some(load_tensor(&g, name)) } else { None } };

    let embd = t("token_embd.weight")?;
    let output = match t("output.weight") {
        Ok(o) => o,
        Err(_) => t("token_embd.weight")?,
    };
    if embd.cols != n_embd || embd.rows < n_vocab || output.cols != n_embd || output.rows < n_vocab {
        return Err("unexpected shape of token_embd/output".into());
    }

    let ple = if let Some(&pl) = ple_layers.first() {
        let n_gram = g.u64(&key("ple.ngram_size"))? as usize;
        let per_gram = g.u64(&key("ple.heads_per_ngram"))? as usize;
        let kern = g.u64(&key("ple.conv_kernel"))? as usize;
        let eos = g.u64(&key("ple.eos_token_id"))? as u32;
        let head_dim_p = g.u64(&key("embedding_length_per_layer_input"))? as usize;
        if !(2..=4).contains(&n_gram) || per_gram == 0 || per_gram > 64 || kern == 0 || kern > 16 || head_dim_p == 0 || (eos as usize) >= n_vocab {
            return Err(bad("ple"));
        }
        let n_heads = (n_gram - 1) * per_gram;
        if head_dim_p * n_heads != n_embd {
            return Err(bad("ple: the heads do not add up to the embedding width"));
        }
        let arr_u64 = |k: &str, min: usize| -> Result<Vec<u64>, String> {
            let a = g.meta.get(&key(k)).and_then(Value::as_arr).ok_or_else(|| bad(k))?;
            if a.len() < min {
                return Err(format!("{arch}.{k} has {} entries, but at least {min} are required", a.len()));
            }
            a.iter().map(|x| x.as_u64().ok_or_else(|| bad(k))).collect()
        };
        let mult = arr_u64("ple.layer_multipliers", n_gram)?;
        let offs = arr_u64("ple.head_offsets", n_heads)?;
        let vocab = arr_u64("ple.head_vocab_sizes", n_heads)?;
        let table = t("per_layer_token_embd.weight")?;
        if table.cols != head_dim_p {
            return Err("unexpected shape of per_layer_token_embd".into());
        }
        let mut need = 0u64;
        for h in 0..n_heads {
            if vocab[h] == 0 || offs[h].checked_add(vocab[h]).is_none() {
                return Err(bad("ple head ranges"));
            }
            need = need.max(offs[h] + vocab[h]);
        }
        if (table.rows as u64) < need {
            return Err(format!("per_layer_token_embd has {} rows, too few for the n-gram head ranges ({need})", table.rows));
        }
        let scale = match t_opt("per_layer_token_embd.scale") {
            Some(Ok(_)) => v("per_layer_token_embd.scale")?.first().copied().unwrap_or(1.0),
            _ => 1.0,
        };
        Some((pl, PleGlobal { table, scale, n_gram, per_gram, head_dim: head_dim_p, n_heads, eos, mult, offs, vocab, kern }))
    } else {
        None
    };

    let hc_w = |pre: &str| -> Result<HcW, String> {
        let norm = v(&format!("{pre}_norm.weight"))?;
        let up = t(&format!("{pre}_up.weight"))?;
        let (down, inject) = match t_opt(&format!("{pre}_down_inject.weight")) {
            Some(m) => {
                let m = m?;
                if m.cols != hc_dim || m.rows != hc_lr + hc {
                    return Err(format!("unexpected shape of {pre}_down_inject"));
                }
                (m.slice_rows(0, hc_lr), m.slice_rows(hc_lr, hc))
            }
            None => (t(&format!("{pre}_down.weight"))?, t(&format!("{pre}_inject.weight"))?),
        };
        if norm.len() != hc_dim || up.cols != hc_lr || up.rows != hc_dim || down.cols != hc_dim || down.rows != hc_lr || inject.cols != hc_dim || inject.rows != hc {
            return Err(format!("unexpected tensor shapes of {pre}"));
        }
        Ok(HcW { norm, down, up, inject: Some(inject) })
    };
    let head = {
        let norm = v("output_hc_norm.weight")?;
        let (down, up) = (t("output_hc_down.weight")?, t("output_hc_up.weight")?);
        if norm.len() != hc_dim || up.cols != hc_lr || up.rows != hc_dim || down.cols != hc_dim || down.rows != hc_lr {
            return Err("unexpected tensor shapes of output_hc".into());
        }
        HcW { norm, down, up, inject: None }
    };

    let (q_dim, kv_dim) = (n_head * head_dim, n_kv * head_dim);
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let recurrent = (i + 1) % interval != 0;
        if recurrent && ratios[i] != 0 {
            return Err(bad("a QSA layer cannot be a linear-attention layer"));
        }
        let mixer = if recurrent {
            let (wqkv, wz) = match t_opt(&p("attn_qkv_gate.weight")) {
                Some(m) => {
                    let m = m?;
                    if m.cols != n_embd || m.rows != conv_dim + value_dim {
                        return Err(err());
                    }
                    (m.slice_rows(0, conv_dim), m.slice_rows(conv_dim, value_dim))
                }
                None => (t(&p("attn_qkv.weight"))?, t(&p("attn_gate.weight"))?),
            };
            let (beta, alpha) = match t_opt(&p("ssm_beta_alpha.weight")) {
                Some(m) => {
                    let m = m?;
                    if m.cols != n_embd || m.rows != 2 * h_v {
                        return Err(err());
                    }
                    (m.slice_rows(0, h_v), m.slice_rows(h_v, h_v))
                }
                None => (t(&p("ssm_beta.weight"))?, t(&p("ssm_alpha.weight"))?),
            };
            let l = LinLayer4 { wqkv, wz, beta, alpha, conv: v(&p("ssm_conv1d.weight"))?, dt_bias: v(&p("ssm_dt.bias"))?, a: v(&p("ssm_a"))?, norm: v(&p("ssm_norm.weight"))?, wout: t(&p("ssm_out.weight"))? };
            let ok = l.wqkv.cols == n_embd && l.wqkv.rows == conv_dim
                && l.wz.cols == n_embd && l.wz.rows == value_dim
                && l.beta.cols == n_embd && l.beta.rows == h_v && l.alpha.cols == n_embd && l.alpha.rows == h_v
                && l.conv.len() == conv_dim * conv_k
                && l.dt_bias.len() == h_v && l.a.len() == h_v && l.norm.len() == s
                && l.wout.cols == value_dim && l.wout.rows == n_embd;
            if !ok {
                return Err(err());
            }
            Mixer4::Lin(l)
        } else {
            let idx = if ratios[i] > 0 {
                let ix = QsaIdx { q_proj: t(&p("indexer.q_proj.weight"))?, k_proj: t(&p("indexer.k_proj.weight"))?, q_norm: v(&p("indexer.q_norm.weight"))?, k_norm: v(&p("indexer.k_norm.weight"))? };
                if !(ix.q_proj.cols == n_embd && ix.q_proj.rows == idx_heads * idx_dim && ix.k_proj.cols == n_embd && ix.k_proj.rows == idx_dim && ix.q_norm.len() == idx_dim && ix.k_norm.len() == idx_dim) {
                    return Err(err());
                }
                Some(ix)
            } else {
                None
            };
            let l = AttnLayer4 { wq: t(&p("attn_q.weight"))?, wk: t(&p("attn_k.weight"))?, wv: t(&p("attn_v.weight"))?, wo: t(&p("attn_output.weight"))?, q_norm: v(&p("attn_q_norm.weight"))?, k_norm: v(&p("attn_k_norm.weight"))?, idx };
            let ok = l.wq.cols == n_embd && l.wq.rows == 2 * q_dim
                && l.wk.cols == n_embd && l.wk.rows == kv_dim
                && l.wv.cols == n_embd && l.wv.rows == kv_dim
                && l.wo.cols == q_dim && l.wo.rows == n_embd
                && l.q_norm.len() == head_dim && l.k_norm.len() == head_dim;
            if !ok {
                return Err(err());
            }
            Mixer4::Attn(l)
        };
        let ple_l = if ple_layers.first() == Some(&i) {
            let pl = Ple { key: t(&p("ple_key.weight"))?, value: t(&p("ple_value.weight"))?, norm_key: v(&p("ple_norm_key.weight"))?, norm_query: v(&p("ple_norm_query.weight"))?, norm_conv: v(&p("ple_norm_conv.weight"))?, conv: v(&p("ple_conv1d.weight"))? };
            let kern = ple.as_ref().map_or(0, |x| x.1.kern);
            if !(pl.key.cols == n_embd && pl.key.rows == hc_dim && pl.value.cols == n_embd && pl.value.rows == n_embd && pl.norm_key.len() == hc_dim && pl.norm_query.len() == hc_dim && pl.norm_conv.len() == hc_dim && pl.conv.len() == hc_dim * kern) {
                return Err(err());
            }
            Some(pl)
        } else {
            None
        };
        let gate_inp = v(&p("ffn_gate_inp.weight"))?;
        let down = t(&p("ffn_down_exps.weight"))?;
        let (gate, up) = match t_opt(&p("ffn_gate_up_exps.weight")) {
            Some(m) => {
                // per expert `2 * fe` rows: the gate rows, then the up rows
                let m = m?;
                if m.cols != n_embd || m.rows != ne * 2 * fe {
                    return Err(format!("unexpected expert shapes in layer {i}"));
                }
                let mut gs = Vec::with_capacity(ne);
                let mut us = Vec::with_capacity(ne);
                for e in 0..ne {
                    gs.push(m.slice_rows(e * 2 * fe, fe));
                    us.push(m.slice_rows(e * 2 * fe + fe, fe));
                }
                (gs, us)
            }
            None => {
                let (g3, u3) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?);
                if g3.cols != n_embd || g3.rows != ne * fe || u3.cols != n_embd || u3.rows != ne * fe {
                    return Err(format!("unexpected expert shapes in layer {i}"));
                }
                ((0..ne).map(|e| g3.slice_rows(e * fe, fe)).collect(), (0..ne).map(|e| u3.slice_rows(e * fe, fe)).collect())
            }
        };
        if gate_inp.len() != ne * n_embd || down.cols != fe || down.rows != ne * n_embd {
            return Err(format!("unexpected expert shapes in layer {i}"));
        }
        let experts: Vec<Expert> = gate.into_iter().zip(up).enumerate().map(|(e, (gate, up))| Expert { gate, up, down: down.slice_rows(e * n_embd, n_embd) }).collect();
        let m = MoeFfn4 { moe: Moe { gate_inp, experts, oss: None }, sh_gate: t(&p("ffn_gate_shexp.weight"))?, sh_up: t(&p("ffn_up_shexp.weight"))?, sh_down: t(&p("ffn_down_shexp.weight"))?, sh_inp: v(&p("ffn_gate_inp_shexp.weight"))? };
        if m.sh_inp.len() != n_embd
            || m.sh_gate.cols != n_embd || m.sh_gate.rows != fs
            || m.sh_up.cols != n_embd || m.sh_up.rows != fs
            || m.sh_down.cols != fs || m.sh_down.rows != n_embd
        {
            return Err(format!("unexpected shared-expert shapes in layer {i}"));
        }
        layers.push(Layer4 { hc_attn: hc_w(&format!("blk.{i}.hc_attn"))?, hc_ffn: hc_w(&format!("blk.{i}.hc_ffn"))?, mixer, ple: ple_l, ffn: m });
    }

    // same repacking of Q4_K/Q6_K... as the other families (layer matrices only, never the embedding); a file that does not fit twice
    // in the RAM stays in the memory map
    let repack = repack && !too_big_to_copy(g.mmap.len());
    if repack {
        let mut released: Vec<(usize, usize)> = Vec::new();
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = Vec::new();
            ts.extend([&mut l.ffn.sh_gate, &mut l.ffn.sh_up, &mut l.ffn.sh_down]);
            for e in l.ffn.moe.experts.iter_mut() {
                ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
            }
            match &mut l.mixer {
                Mixer4::Attn(a) => ts.extend([&mut a.wq, &mut a.wk, &mut a.wv, &mut a.wo]),
                Mixer4::Lin(a) => ts.extend([&mut a.wqkv, &mut a.wz, &mut a.wout, &mut a.beta, &mut a.alpha]),
            }
            for t in ts {
                let b = t.try_repack(&g.mmap);
                if b > 0 {
                    released.push((t.off, b));
                }
            }
        }
        for &(o, n) in &released {
            if g.mmap.is_map() {
                release_pages(&g.mmap, o, n);
            }
        }
    }

    let inv_freq: Vec<f32> = (0..n_rot / 2).map(|i| theta.powf(-(2.0 * i as f32) / n_rot as f32)).collect();
    let ple = ple.map(|(_, p)| p);
    let q4x = Q4x { layers, head, ple, hc, hc_lr, s, h_k, h_v, conv_k, conv_dim, key_dim, value_dim, inv_freq: inv_freq.clone(), idx_dim, idx_heads, top_k, kpool, ff_scratch: fs };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff: fe, n_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot, rope_mscale: 1.0, n_expert: ne, n_expert_used: nu, moe_norm: true, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm: Vec::new(),
        inv_freq_local: inv_freq.clone(),
        inv_freq,
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: None,
        q4x: Some(q4x),
        mrope: None,
        lora: None,
        oss: None,
        lag: None,
        g4: None,
        ds2: None,
        glm: None,
        bl3: None,
        ds41: None,
        attn_temp: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
    })
}

// ------------------------------------------------------------------ the pieces of the forward pass

/// Rows of the n-gram table for `tokens` (`n_heads` rows per token). `prev` is the window state `[count, last, before last, ...]`
/// (`n_gram` entries): the tokens that came before `tokens[0]`, newest first. An EOS in the window cuts everything at or before it,
/// a predecessor that does not exist counts as an EOS, the token itself is never cut (as the reference does).
pub(super) fn ple_rows(p: &PleGlobal, tokens: &[u32], prev: &[f32]) -> Vec<usize> {
    let np = prev[0] as usize;
    let mut out = Vec::with_capacity(tokens.len() * p.n_heads);
    let pred = |i: usize, s: usize| -> Option<u32> {
        if i >= s {
            Some(tokens[i - s])
        } else {
            let back = s - i; // 1 = the newest token of the window
            if back <= np { Some(prev[back] as u32) } else { None }
        }
    };
    for i in 0..tokens.len() {
        let mut ctx = [0u64; 4];
        ctx[0] = tokens[i] as u64;
        let mut cut = false;
        for s in 1..p.n_gram {
            let t = if planted(11) { pred(i, s).or(Some(0)) } else { pred(i, s) };
            cut = cut || t.is_none() || (t == Some(p.eos) && !planted(11));
            ctx[s] = if cut { p.eos as u64 } else { t.unwrap() as u64 };
        }
        for n in 2..=p.n_gram {
            let m = |j: usize| if planted(1) { p.mult[(j + 1) % p.mult.len()] } else { p.mult[j] };
            let mut mixed = ctx[0].wrapping_mul(m(0));
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(m(j));
            }
            let base = (n - 2) * p.per_gram;
            for gi in 0..p.per_gram {
                let h = base + gi;
                out.push((mixed % p.vocab[h] + p.offs[h]) as usize);
            }
        }
    }
    out
}

/// The window state after `tokens` followed `prev`: the newest `n_gram - 1` tokens, newest first, with their count.
fn ple_window_after(p: &PleGlobal, tokens: &[u32], prev: &[f32]) -> Vec<f32> {
    let keep = p.n_gram - 1;
    let np = prev[0] as usize;
    let mut out = vec![0.0f32; p.n_gram];
    let mut cnt = 0usize;
    for back in 1..=keep {
        let t = if back <= tokens.len() {
            Some(tokens[tokens.len() - back] as f32)
        } else if back - tokens.len() <= np {
            Some(prev[back - tokens.len()])
        } else {
            None
        };
        match t {
            Some(t) => {
                out[1 + cnt] = t;
                cnt += 1;
            }
            None => break,
        }
    }
    out[0] = cnt as f32;
    out
}

/// `(sin, cos)` of the rotary pairs at position `pos`
fn cs_at(inv_freq: &[f32], pos: usize) -> Vec<(f32, f32)> {
    inv_freq.iter().map(|f| (pos as f32 * f).sin_cos()).collect()
}

/// Which cells a QSA query at rank `r` reads, in ascending order, or `None` for all of `0..=r` (dense). `score(b)` is the indexer score of
/// complete block `b`. The best `top_k / kpool` complete blocks (ties: the lower block) and the cells of the incomplete block of the query.
fn qsa_select(r: usize, kpool: usize, top_k: usize, score: &dyn Fn(usize) -> f32) -> Option<Vec<u32>> {
    let nv = (r + 1) / kpool;
    let n_top = top_k / kpool;
    if nv <= n_top {
        return None;
    }
    let mut sc: Vec<(usize, f32)> = (0..nv).map(|b| (b, score(b))).collect();
    if planted(4) {
        // planted: the WORST blocks are kept
        sc.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    } else {
        sc.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    sc.truncate(n_top);
    let mut blocks: Vec<usize> = sc.into_iter().map(|e| e.0).collect();
    blocks.sort_unstable();
    let mut pos: Vec<u32> = Vec::with_capacity(blocks.len() * kpool + kpool);
    for b in blocks {
        for k in 0..kpool {
            pos.push((b * kpool + k) as u32);
        }
    }
    let n_tail = (r + 1) % kpool;
    if !planted(5) {
        for k in (0..n_tail).rev() {
            pos.push((r - k) as u32);
        }
    }
    Some(pos)
}

/// Attention of one query group over the listed positions (ascending), the same scalar code and order of operations as `vmath`'s
/// scalar attention: scores, softmax (`exp(x - max)`, one reciprocal), then the weighted sum of the values.
#[allow(clippy::too_many_arguments)]
fn attend_sel(q: &[f32], kc: &[u16], vc: &[u16], pos: &[u32], g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, scores: &mut [f32], out: &mut [f32]) {
    let np = pos.len();
    assert!(hd <= 512 && q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * np);
    let mut buf = [0f32; 512];
    for (ti, &p) in pos.iter().enumerate() {
        let p = p as usize;
        for (b, &k) in buf[..hd].iter_mut().zip(&kc[p * kv_dim + g * hd..p * kv_dim + (g + 1) * hd]) {
            *b = f16_to_f32(k);
        }
        for j in 0..group {
            let mut s = 0.0;
            for (a, b) in q[j * hd..(j + 1) * hd].iter().zip(&buf[..hd]) {
                s += a * b;
            }
            scores[j * np + ti] = s * scale;
        }
    }
    for j in 0..group {
        let sc = &mut scores[j * np..(j + 1) * np];
        let max = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for x in sc.iter_mut() {
            *x = (*x - max).exp();
            sum += *x;
        }
        let inv = 1.0 / sum;
        for x in sc.iter_mut() {
            *x *= inv;
        }
    }
    out[..group * hd].fill(0.0);
    for (ti, &p) in pos.iter().enumerate() {
        let p = p as usize;
        for (b, &v) in buf[..hd].iter_mut().zip(&vc[p * kv_dim + g * hd..p * kv_dim + (g + 1) * hd]) {
            *b = f16_to_f32(v);
        }
        for j in 0..group {
            let pr = scores[j * np + ti];
            for (o, b) in out[j * hd..(j + 1) * hd].iter_mut().zip(&buf[..hd]) {
                *o += pr * b;
            }
        }
    }
}

impl Model {
    /// One token at position `pos`. Same function as the batch (`q4x_core`), with `matvec` as the product.
    pub(super) fn forward_q4x(&self, q: &Q4x, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.q4x_core(q, s, &[token], pos, want_logits)
    }

    /// `tokens` at positions `start..start + n` at once (prefill): bit-identical (logits, KV bytes, indexer bytes and state bytes) to
    /// `forward_q4x` token by token.
    pub(super) fn forward_batch_q4x(&self, q: &Q4x, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        self.q4x_core(q, s, tokens, start, want_logits)
    }

    /// `out[i] = W xs[i]` for the `n` rows of `xs`: `matvec` for one, `matmat` for a batch.
    fn mm4(&self, t: &Tensor, xs: &[f32], n: usize, out: &mut [f32], ac: &mut ActCache) {
        if n == 1 {
            self.matvec(t, xs, out, ac);
        } else {
            self.matmat(t, xs, n, t.rows, out);
        }
    }

    /// The hyper-connection module: returns the block input (`n * n_embd`) and the inject values (`n * hc`, empty for the head).
    fn hc_mix(&self, q: &Q4x, w: &HcW, x: &[f32], n: usize, ac: &mut ActCache) -> (Vec<f32>, Vec<f32>) {
        let (hc, n_embd, eps) = (q.hc, self.cfg.n_embd, self.cfg.eps);
        let hd = hc * n_embd;
        let mut xn = vec![0.0f32; n * hd];
        for i in 0..n {
            for st in 0..hc {
                let o = i * hd + st * n_embd;
                rmsnorm(&mut xn[o..o + n_embd], &x[o..o + n_embd], &w.norm[st * n_embd..(st + 1) * n_embd], eps);
            }
        }
        let inv_hc = if planted(7) { 1.0 } else { 1.0 / hc as f32 };
        let mut lo = vec![0.0f32; n * q.hc_lr];
        ac.clear();
        self.mm4(&w.down, &xn, n, &mut lo, ac);
        let mut inject = Vec::new();
        if let Some(inj) = &w.inject {
            inject = vec![0.0f32; n * hc];
            self.mm4(inj, &xn, n, &mut inject, ac);
            for x in inject.iter_mut() {
                *x *= inv_hc;
            }
        }
        for x in lo.iter_mut() {
            *x = silu(*x * inv_hc);
        }
        let mut gate = vec![0.0f32; n * hd];
        ac.clear();
        self.mm4(&w.up, &lo, n, &mut gate, ac);
        let mut mixed = vec![0.0f32; n * n_embd];
        for i in 0..n {
            for d in 0..n_embd {
                let at = |st: usize| xn[i * hd + st * n_embd + d] * sigmoid(gate[i * hd + st * n_embd + d]);
                let rev = planted(14) && n > 1; // planted: another order of the sum, batch only
                let pick = |k: usize| if rev { hc - 1 - k } else { k };
                let mut acc = at(pick(0));
                for k in 1..hc {
                    acc += at(pick(k));
                }
                mixed[i * n_embd + d] = acc * inv_hc;
            }
        }
        (mixed, inject)
    }

    /// `x_s += out * 2 * sigmoid(inject_s)` for every stream of every token.
    fn hc_combine(&self, q: &Q4x, x: &mut [f32], out: &[f32], inject: &[f32], n: usize) {
        let (hc, n_embd) = (q.hc, self.cfg.n_embd);
        for i in 0..n {
            for st in 0..hc {
                let sg = sigmoid(inject[i * hc + st]);
                let w = if planted(6) { sg } else { 2.0 * sg };
                let xs = &mut x[(i * hc + st) * n_embd..(i * hc + st + 1) * n_embd];
                for (a, b) in xs.iter_mut().zip(&out[i * n_embd..(i + 1) * n_embd]) {
                    *a += b * w;
                }
            }
        }
    }

    /// The n-gram embedding vectors of `tokens` (`n * n_embd`): `n_heads` rows of the table, side by side.
    fn ple_embed(&self, p: &PleGlobal, tokens: &[u32], prev: &[f32]) -> Vec<f32> {
        let n_embd = self.cfg.n_embd;
        let rows = ple_rows(p, tokens, prev);
        let mm = &self.gguf.mmap[..];
        let mut emb = vec![0.0f32; tokens.len() * n_embd];
        for (i, rs) in rows.chunks(p.n_heads).enumerate() {
            for (h, &r) in rs.iter().enumerate() {
                assert!(r < p.table.rows, "n-gram row {r} is outside the table");
                let dst = &mut emb[i * n_embd + h * p.head_dim..i * n_embd + (h + 1) * p.head_dim];
                dequant_row(p.table.dtype, p.table.row(mm, r), dst);
                if p.scale != 1.0 {
                    dst.iter_mut().for_each(|x| *x *= p.scale);
                }
            }
        }
        emb
    }

    /// The n-gram layer: `x_s += gated_s + silu(conv(norm(gated)))` per stream, with `gated_s = value * sigmoid(sgn(a_s) * sqrt(|a_s|))`
    /// and `a_s = key_s . query_s / sqrt(n_embd)` (`key` = norm(ple_key(emb)) and `query` = norm(x_s) per stream). `hist` is the
    /// convolution history `[channel][(kern - 1) * n_gram]` (oldest first), updated in place.
    #[allow(clippy::too_many_arguments)]
    fn ple_apply(&self, q: &Q4x, pg: &PleGlobal, pl: &Ple, emb: &[f32], x: &mut [f32], n: usize, hist: &mut [f32], ac: &mut ActCache) {
        let (hc, n_embd, eps) = (q.hc, self.cfg.n_embd, self.cfg.eps);
        let hd = hc * n_embd;
        let mut key = vec![0.0f32; n * hd];
        let mut value = vec![0.0f32; n * n_embd];
        ac.clear();
        self.mm4(&pl.key, emb, n, &mut key, ac);
        self.mm4(&pl.value, emb, n, &mut value, ac);
        let grouped = |dst: &mut [f32], src: &[f32], w: &[f32]| {
            for st in 0..hc * n {
                let st_in_tok = st % hc;
                rmsnorm(&mut dst[st * n_embd..(st + 1) * n_embd], &src[st * n_embd..(st + 1) * n_embd], &w[st_in_tok * n_embd..(st_in_tok + 1) * n_embd], eps);
            }
        };
        let mut keyn = vec![0.0f32; n * hd];
        let mut query = vec![0.0f32; n * hd];
        grouped(&mut keyn[..], &key[..], &pl.norm_key[..]);
        grouped(&mut query[..], &x[..], &pl.norm_query[..]);
        let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
        let mut gated = vec![0.0f32; n * hd];
        for i in 0..n {
            for st in 0..hc {
                let o = i * hd + st * n_embd;
                let a = dot8(&keyn[o..o + n_embd], &query[o..o + n_embd]) * inv_sqrt;
                let mag = a.abs().max(1e-6).sqrt();
                let sgn = if a > 0.0 { 1.0 } else if a < 0.0 { -1.0 } else { 0.0 };
                let gate = if planted(9) { sigmoid(mag) } else { sigmoid(sgn * mag) };
                for d in 0..n_embd {
                    gated[o + d] = value[i * n_embd + d] * gate;
                }
            }
        }
        let mut normalized = vec![0.0f32; n * hd];
        grouped(&mut normalized[..], &gated[..], &pl.norm_conv[..]);
        // depthwise causal convolution dilated by the n-gram size: out[c, t] = sum_k w[c, k] * x[c, t - (kern - 1 - k) * dil]
        let (kern, dil) = (pg.kern, if planted(10) { 1 } else { pg.n_gram });
        let hl = (kern - 1) * pg.n_gram;
        assert_eq!(hist.len(), hd * hl);
        let at = |t: isize, c: usize| -> f32 {
            if t >= 0 { normalized[t as usize * hd + c] } else { hist[c * hl + (hl as isize + t) as usize] }
        };
        let mut conv = vec![0.0f32; n * hd];
        for i in 0..n {
            for c in 0..hd {
                let w = &pl.conv[c * kern..(c + 1) * kern];
                let mut acc = 0.0f32;
                for k in 0..kern {
                    let lag = (kern - 1 - k) * dil;
                    let term = at(i as isize - lag as isize, c) * w[k];
                    acc = if k == 0 { term } else { acc + term };
                }
                conv[i * hd + c] = silu(acc);
            }
        }
        // the new history: the last `hl` columns of (old history ++ this batch)
        let mut nh = vec![0.0f32; hist.len()];
        for c in 0..hd {
            for j in 0..hl {
                nh[c * hl + j] = at(n as isize - hl as isize + j as isize, c);
            }
        }
        if !planted(16) {
            hist.copy_from_slice(&nh);
        }
        for (xv, (g, cv)) in x.iter_mut().zip(gated.iter().zip(&conv)) {
            *xv += g + cv;
        }
    }

    /// The Gated DeltaNet mixer of Qwen3.5 with the sigmoid output gate; `xn` is the block input (`n * n_embd`), `out` gets `n * n_embd`.
    #[allow(clippy::too_many_arguments)]
    fn lin_mix(&self, q: &Q4x, a: &LinLayer4, rec: &mut Rec, li: usize, xn: &[f32], n: usize, out: &mut [f32], ac: &mut ActCache) {
        let c = &self.cfg;
        let (sd, h_k, h_v, ck, conv_dim, key_dim, value_dim) = (q.s, q.h_k, q.h_v, q.conv_k, q.conv_dim, q.key_dim, q.value_dim);
        let mut qkv = vec![0.0f32; n * conv_dim];
        let mut z = vec![0.0f32; n * value_dim];
        let mut braw = vec![0.0f32; n * h_v];
        let mut araw = vec![0.0f32; n * h_v];
        ac.clear();
        self.mm4(&a.wqkv, xn, n, &mut qkv, ac);
        self.mm4(&a.wz, xn, n, &mut z, ac);
        self.mm4(&a.beta, xn, n, &mut braw, ac);
        self.mm4(&a.alpha, xn, n, &mut araw, ac);
        let st = &mut rec.st[li];
        let cst = &mut rec.conv[li];
        // causal depthwise convolution, token by token: the window is the conv state (oldest first) then the input
        let mut conv_out = vec![0.0f32; n * conv_dim];
        for t in 0..n {
            let xin = &qkv[t * conv_dim..(t + 1) * conv_dim];
            let o = &mut conv_out[t * conv_dim..(t + 1) * conv_dim];
            for ch in 0..conv_dim {
                let w = &a.conv[ch * ck..(ch + 1) * ck];
                let sc = &mut cst[ch * (ck - 1)..(ch + 1) * (ck - 1)];
                let mut sum = 0f32;
                for tap in 0..ck - 1 {
                    sum += sc[tap] * w[tap];
                }
                sum += xin[ch] * w[ck - 1];
                o[ch] = silu(sum);
                sc.rotate_left(1);
                sc[ck - 2] = xin[ch];
            }
        }
        // q and k: L2 norm per head
        for t in 0..n {
            let row = &mut conv_out[t * conv_dim..(t + 1) * conv_dim];
            for h in 0..h_k {
                l2_norm_head(&mut row[h * sd..(h + 1) * sd], c.eps);
                l2_norm_head(&mut row[key_dim + h * sd..key_dim + (h + 1) * sd], c.eps);
            }
        }
        // gate and beta per (token, head)
        let mut gv = vec![0.0f32; n * h_v];
        let mut bv = vec![0.0f32; n * h_v];
        for t in 0..n {
            for h in 0..h_v {
                gv[t * h_v + h] = softplus(araw[t * h_v + h] + a.dt_bias[h]) * a.a[h];
                bv[t * h_v + h] = sigmoid(braw[t * h_v + h]);
            }
        }
        // the delta rule: one task per value head (heads are independent; tokens in order inside)
        let heads: Vec<Vec<f32>> = st
            .par_chunks_mut(sd * sd)
            .enumerate()
            .map(|(h, m)| {
                let kh = h % h_k;
                let (g1, b1): (Vec<f32>, Vec<f32>) = (0..n).map(|t| (gv[t * h_v + h], bv[t * h_v + h])).unzip();
                let mut o = vec![0.0f32; n * sd];
                gdn_head(sd, n, m, &conv_out[h_off(0, kh, sd)..], conv_dim, &conv_out[h_off(key_dim, kh, sd)..], conv_dim, &conv_out[h_off(2 * key_dim, h, sd)..], conv_dim, &g1, &b1, &mut o);
                o
            })
            .collect();
        // gated RMSNorm per head: rmsnorm(out, ssm_norm) * sigmoid(z)  (Qwen3.5 has silu here: the one numerical difference of the GDN)
        let mut core = vec![0.0f32; n * value_dim];
        for t in 0..n {
            for (h, o) in heads.iter().enumerate() {
                let src = &o[t * sd..(t + 1) * sd];
                let dst = &mut core[t * value_dim + h * sd..t * value_dim + (h + 1) * sd];
                rmsnorm(dst, src, &a.norm, c.eps);
                let zz = &z[t * value_dim + h * sd..t * value_dim + (h + 1) * sd];
                for (d, zv) in dst.iter_mut().zip(zz) {
                    *d *= if planted(8) { silu(*zv) } else { sigmoid(*zv) };
                }
            }
        }
        ac.clear();
        self.mm4(&a.wout, &core, n, out, ac);
    }

    /// The (QSA) attention mixer; see the module comment. `cs` holds the `(sin, cos)` pairs of the `n` positions.
    #[allow(clippy::too_many_arguments)]
    fn attn_mix(&self, q: &Q4x, a: &AttnLayer4, s: &mut Session, li: usize, xn: &[f32], n: usize, start: usize, cs: &[(f32, f32)], out: &mut [f32], ac: &mut ActCache) {
        let c = &self.cfg;
        let (hd, n_head, n_kv) = (c.head_dim, c.n_head, c.n_kv);
        let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
        let group = n_head / n_kv;
        let half = c.n_rot / 2;
        let ctx = s.ctx;
        let mut qf = vec![0.0f32; n * 2 * q_dim];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        let mut qq = vec![0.0f32; n * q_dim];
        ac.clear();
        self.mm4(&a.wq, xn, n, &mut qf, ac);
        self.mm4(&a.wk, xn, n, &mut kk, ac);
        self.mm4(&a.wv, xn, n, &mut vv, ac);
        for i in 0..n {
            let pos = start + i;
            let qrow = &qf[i * 2 * q_dim..(i + 1) * 2 * q_dim];
            let (qi, ki, vi) = (&mut qq[i * q_dim..(i + 1) * q_dim], &mut kk[i * kv_dim..(i + 1) * kv_dim], &vv[i * kv_dim..(i + 1) * kv_dim]);
            for h in 0..n_head {
                // per head the row is [query | gate]
                qi[h * hd..(h + 1) * hd].copy_from_slice(&qrow[h * 2 * hd..h * 2 * hd + hd]);
                rmsnorm_inplace(&mut qi[h * hd..(h + 1) * hd], &a.q_norm, c.eps);
            }
            for h in 0..n_kv {
                rmsnorm_inplace(&mut ki[h * hd..(h + 1) * hd], &a.k_norm, c.eps);
            }
            let cs_i = &cs[i * half..(i + 1) * half];
            for h in 0..n_head {
                rope_cs(&mut qi[h * hd..(h + 1) * hd], cs_i, false);
            }
            for h in 0..n_kv {
                rope_cs(&mut ki[h * hd..(h + 1) * hd], cs_i, false);
            }
            store_f16(ki, &mut s.k[li][pos * kv_dim..(pos + 1) * kv_dim]);
            store_f16(vi, &mut s.v[li][pos * kv_dim..(pos + 1) * kv_dim]);
        }

        // QSA: which cells each query reads (`None` = every cell up to it)
        let mut sel: Vec<Option<Vec<u32>>> = vec![None; n];
        if let Some(ix) = &a.idx {
            let (idim, nih, kp) = (q.idx_dim, q.idx_heads, q.kpool);
            let row = 2 * idim;
            let mut kraw = vec![0.0f32; n * idim];
            self.mm4(&ix.k_proj, xn, n, &mut kraw, ac);
            let mut qi_all = vec![0.0f32; n * nih * idim];
            self.mm4(&ix.q_proj, xn, n, &mut qi_all, ac);
            for i in 0..n {
                let pos = start + i;
                store_f16(&kraw[i * idim..(i + 1) * idim], &mut s.ix[li][pos * row..pos * row + idim]);
            }
            // pooled keys of the blocks this batch completes: mean of the raw keys, norm, rotation to the first cell of the block
            let mut b1 = (start + kp) / kp;
            while b1 <= (start + n) / kp {
                let b = b1 - 1;
                let mut acc = vec![0.0f32; idim];
                for k in 0..kp {
                    let p = b * kp + k;
                    for (d, &h) in acc.iter_mut().zip(&s.ix[li][p * row..p * row + idim]) {
                        let h = f16_to_f32(h);
                        *d = if k == 0 { h } else { *d + h };
                    }
                }
                let inv = 1.0 / kp as f32;
                acc.iter_mut().for_each(|d| *d *= inv);
                rmsnorm_inplace(&mut acc, &ix.k_norm, c.eps);
                let first = if planted(12) { b * kp + kp - 1 } else { b * kp };
                rope_cs(&mut acc, &cs_at(&q.inv_freq, first), false);
                let last = b * kp + kp - 1;
                store_f16(&acc, &mut s.ix[li][last * row + idim..last * row + 2 * idim]);
                b1 += 1;
            }
            for i in 0..n {
                for h in 0..nih {
                    let hv = &mut qi_all[(i * nih + h) * idim..(i * nih + h + 1) * idim];
                    rmsnorm_inplace(hv, &ix.q_norm, c.eps);
                    rope_cs(hv, &cs[i * half..(i + 1) * half], false);
                }
            }
            let ixb = &s.ix[li];
            let w = 1.0 / (idim as f32).sqrt();
            let picks: Vec<Option<Vec<u32>>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let r = start + i;
                    let qh = &qi_all[i * nih * idim..(i + 1) * nih * idim];
                    let score = |b: usize| -> f32 {
                        let last = b * kp + kp - 1;
                        let mut pk = [0f32; 1024];
                        for (d, &h) in pk[..idim].iter_mut().zip(&ixb[last * row + idim..last * row + 2 * idim]) {
                            *d = f16_to_f32(h);
                        }
                        let mut sc = 0.0f32;
                        for h in 0..nih {
                            let qk = dot8(&qh[h * idim..(h + 1) * idim], &pk[..idim]);
                            sc += (if planted(13) { qk } else { qk.max(0.0) }) * w;
                        }
                        sc
                    };
                    qsa_select(r, kp, q.top_k, &score)
                })
                .collect();
            sel = picks;
        }

        let mut att = vec![0.0f32; n * q_dim];
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc) = (&s.k[li], &s.v[li]);
        att.par_chunks_mut(group * hd).enumerate().for_each_init(
            || vec![0.0f32; group * ctx],
            |sc_buf, (idx, o)| {
                let (i, g) = (idx / n_kv, idx % n_kv);
                let qg = &qq[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                match &sel[i] {
                    None => attend_group(qg, kc, vc, start + i, g, group, hd, kv_dim, scale, sc_buf, o),
                    Some(p) => attend_sel(qg, kc, vc, p, g, group, hd, kv_dim, scale, sc_buf, o),
                }
            },
        );
        // output gate: att * sigmoid(gate), gate = the second half of each head's row
        for i in 0..n {
            let qrow = &qf[i * 2 * q_dim..(i + 1) * 2 * q_dim];
            for h in 0..n_head {
                for d in 0..hd {
                    att[i * q_dim + h * hd + d] *= sigmoid(qrow[h * 2 * hd + hd + d]);
                }
            }
        }
        ac.clear();
        self.mm4(&a.wo, &att, n, out, ac);
    }

    /// The MoE FFN of a layer: routed experts plus the gated shared expert; `xn` is the block input, `out` gets `n * n_embd`.
    #[allow(clippy::too_many_arguments)]
    fn moe_mix(&self, q: &Q4x, m: &MoeFfn4, xn: &[f32], n: usize, out: &mut [f32], ac: &mut ActCache) {
        let n_embd = self.cfg.n_embd;
        let n_ff = q.ff_scratch;
        let mut routed = vec![0.0f32; n * n_embd];
        if n == 1 {
            self.moe_token(&m.moe, &xn[..n_embd], &mut routed);
        } else {
            self.moe_batch(&m.moe, xn, n, &mut routed);
        }
        let mut gate = vec![0.0f32; n * n_ff];
        let mut up = vec![0.0f32; n * n_ff];
        ac.clear();
        self.mm4(&m.sh_gate, xn, n, &mut gate, ac);
        self.mm4(&m.sh_up, xn, n, &mut up, ac);
        for i in 0..n {
            silu_mul(&mut gate[i * n_ff..(i + 1) * n_ff], &up[i * n_ff..(i + 1) * n_ff]);
        }
        ac.clear();
        self.mm4(&m.sh_down, &gate, n, out, ac);
        for i in 0..n {
            let sg = if planted(3) { 1.0 } else { sigmoid(dot8(&m.sh_inp, &xn[i * n_embd..(i + 1) * n_embd])) };
            for (t, r) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&routed[i * n_embd..(i + 1) * n_embd]) {
                *t = if planted(2) { *r } else { r + *t * sg };
            }
        }
    }

    fn q4x_core(&self, q: &Q4x, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        let c = &self.cfg;
        let (n_embd, hc) = (c.n_embd, q.hc);
        let hd = hc * n_embd;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab));
        let mut rec = s.rec.take().expect("a Qwen3.8 session carries its recurrent state");
        // the recurrent state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "recurrent state is at position {} but the call starts at {start}", rec.cur.len);
        let mut ac = ActCache::default();

        // the residual streams start as `hc` identical copies of the embedding
        let mut x = vec![0.0f32; n * hd];
        let mut row = vec![0.0f32; n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut row);
            for st in 0..hc {
                x[(i * hc + st) * n_embd..(i * hc + st + 1) * n_embd].copy_from_slice(&row);
            }
        }
        // the n-gram vectors (hash of the context) and the new window state
        let ple_emb = q.ple.as_ref().map(|p| {
            let emb = self.ple_embed(p, tokens, &rec.cur.aux[0]);
            if !planted(15) {
                rec.cur.aux[0] = ple_window_after(p, tokens, &rec.cur.aux[0]);
            }
            emb
        });
        let half = c.n_rot / 2;
        let mut cs = vec![(0f32, 0f32); n * half];
        for i in 0..n {
            for j in 0..half {
                cs[i * half + j] = ((start + i) as f32 * q.inv_freq[j]).sin_cos();
            }
        }

        let mut tmp = vec![0.0f32; n * n_embd];
        for (li, l) in q.layers.iter().enumerate() {
            if let (Some(pl), Some(pg), Some(emb)) = (&l.ple, &q.ple, &ple_emb) {
                self.ple_apply(q, pg, pl, emb, &mut x, n, &mut rec.cur.aux[1], &mut ac);
            }
            let (mixed, inject) = self.hc_mix(q, &l.hc_attn, &x, n, &mut ac);
            match &l.mixer {
                Mixer4::Attn(a) => self.attn_mix(q, a, s, li, &mixed, n, start, &cs, &mut tmp, &mut ac),
                Mixer4::Lin(a) => self.lin_mix(q, a, &mut rec.cur, li, &mixed, n, &mut tmp, &mut ac),
            }
            self.hc_combine(q, &mut x, &tmp, &inject, n);
            let (mixed, inject) = self.hc_mix(q, &l.hc_ffn, &x, n, &mut ac);
            self.moe_mix(q, &l.ffn, &mixed, n, &mut tmp, &mut ac);
            self.hc_combine(q, &mut x, &tmp, &inject, n);
        }
        rec.cur.len = start + n;
        s.rec = Some(rec);

        if want_logits {
            // the head module is the output norm: it mixes the streams of the last token into the vector the output matrix reads
            let (mixed, _) = self.hc_mix(q, &q.head, &x[(n - 1) * hd..], 1, &mut ac);
            s.xn.copy_from_slice(&mixed);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

#[cfg(test)]
#[path = "q4x_tests.rs"]
mod tests;
