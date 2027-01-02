//! NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`: Nemotron 3.5 Lightning 30B-A3B, and the relatives that share the layout) in the own engine:
//! loader, forward pass and session state. A child module of `model.rs` (it sees the private `Tensor`, `Session`, `matvec`, `matmat`...), like `bailing3`
//! and `laguna`. EXPERIMENTAL: written from the sources named below, never run on real weights, never compared with llama.cpp.
//!
//! Sources, read as TEXT (never run): llama.cpp `src/models/nemotron-h.cpp` (hyper-parameters, tensor list, attention and FFN builders) and
//! `src/models/mamba-base.cpp` (`build_mamba2_layer`), the Hugging Face `config.json` of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, and the
//! model card. What the model is:
//!
//! - every layer is `x = x + mixer(rmsnorm(x, attn_norm))`: ONE norm per layer, no FFN block after an attention or Mamba block. The mixer is one of
//!   - **Mamba-2** (a layer with `ssm_in.weight`; llama.cpp: recurrent iff `head_count_kv == 0` and `feed_forward_length == 0`): `ssm_in` projects to
//!     `[z (d_inner) | xBC (d_inner + 2 * n_group * d_state) | dt (n_head)]`; a causal depthwise convolution (`ssm_conv1d`, `d_conv` taps, bias) and SiLU
//!     over `xBC`, split into `x` (`d_inner`), `B` and `C` (`n_group * d_state` each); `dt = softplus(dt + ssm_dt.bias)`; per head `h` (group
//!     `g = h / (n_head / n_group)`): `S = S * exp(dt * A[h]) + B[g] (x * dt)`, `y = S . C[g] + D[h] * x` (`ssm_a` is stored already negated, `A = -exp(A_log)`);
//!     then `y = y * silu(z)`, an RMS norm per group of `d_inner / n_group` values with `ssm_norm`, and `ssm_out`;
//!   - **attention** (a layer with `attn_q`, `attn_k`, `attn_v` or the fused `attn_qkv`, and `attn_output`): grouped-query attention, **NO RoPE** (llama.cpp
//!     `build_attention_layer` has no rope call; the Mamba layers carry the order), scale `1 / sqrt(head_dim)`, no biases;
//!   - **MoE** (a layer with `ffn_gate_inp.weight`): sigmoid router with the correction bias `exp_probs_b.bias` for the SELECTION only,
//!     `expert_used_count` experts, weights normalised (`expert_weights_norm`) and scaled (`expert_weights_scale`), each expert a plain
//!     `down(relu(up x)^2)` (no gate matrix), plus one always-on shared expert of the same shape (width `expert_shared_feed_forward_length`) whose output is
//!     added unscaled. Optional "latent" MoE (`ffn_latent_down` / `ffn_latent_up`, the 74B-A9B and 120B-A12B relatives): the routed experts work on a latent
//!     vector of `moe_latent_size` values (the router and the shared expert still read the normed input). The expert count and width may differ per layer
//!     (they are read from the tensor shapes);
//!   - **MLP** (a layer with `ffn_up.weight` and no router; the dense Nemotron-H models): `down(relu(up x)^2)`.
//! - the last `nextn_predict_layers` blocks (multi-token prediction) are NOT loaded and never run.
//!
//! Not covered: tool calls (the generic chat path refuses them), embeddings, GPU, the 8-bit KV cache, LoRA, speculative decoding with the MTP block, the
//! pipeline split, vision (the 74B and 120B relatives carry a vision encoder in a separate `mmproj` file).
//!
//! One code path for one token and for a batch: the Mamba scan visits the tokens one after another with the same arithmetic, and the matrix products use
//! `matvec` for one token and `matmat` for several (equal by the kernels, D153); the routed experts are summed in expert-index order in both. So a prefill batch
//! is bit-identical to the token-by-token run, KV bytes and recurrent state included (tested).
//!
//! State: the recurrent state of a session is the `RecSlot` of `qwen35.rs` (`Rec::st[layer]` = the SSM state, `d_inner * d_state` floats; `Rec::conv[layer]` =
//! the last `d_conv - 1` inputs of every convolution channel, oldest first), so the checkpoint ring, the rewind to a shared prefix and the reset all come from
//! there. Only the attention layers keep a KV cache (f16).

use super::qwen35::{new_rec_with, Rec, RecSlot};
use super::*;
use crate::native::laguna::router::{route, Route};
use crate::native::nemotron_h::planted;

/// The weights of a Mamba-2 layer.
pub(super) struct Mamba {
    in_proj: Tensor,
    /// depthwise taps, `[channel][d_conv]`; tap `d_conv - 1` multiplies the newest input
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    /// `n_head` values each
    dt_b: Vec<f32>,
    a: Vec<f32>,
    d: Vec<f32>,
    /// `d_inner` values (`n_group` groups of `d_inner / n_group`)
    norm: Vec<f32>,
    out: Tensor,
}

pub(super) struct Attn {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    n_head: usize,
}

/// The routed experts and the shared expert of a MoE layer.
pub(super) struct NhMoe {
    /// router, `n_expert * n_embd` values
    gate_inp: Vec<f32>,
    bias: Vec<f32>,
    ups: Vec<Tensor>,
    downs: Vec<Tensor>,
    n_used: usize,
    n_ff_exp: usize,
    /// width the routed experts work in: `n_embd`, or the latent size
    moe_dim: usize,
    lat_down: Option<Tensor>,
    lat_up: Option<Tensor>,
    sh_up: Option<Tensor>,
    sh_down: Option<Tensor>,
}

pub(super) enum NhMixer {
    Mamba(Mamba),
    Attn(Attn),
    Moe(NhMoe),
    Mlp { up: Tensor, down: Tensor },
}

pub(super) struct NhLayer {
    norm: Vec<f32>,
    mixer: NhMixer,
}

pub(crate) struct Nh {
    pub(super) layers: Vec<NhLayer>,
    /// Mamba geometry: inner width, state size, groups, heads, head width, convolution taps
    pub(super) d_inner: usize,
    pub(super) d_state: usize,
    pub(super) n_group: usize,
    pub(super) n_ssm_head: usize,
    pub(super) head_p: usize,
    pub(super) d_conv: usize,
    route_norm: bool,
    route_scale: f32,
    /// the widest attention layer (scratch sizes)
    max_head: usize,
}

impl Nh {
    pub(super) fn has_kv(&self, i: usize) -> bool {
        matches!(self.layers[i].mixer, NhMixer::Attn(_))
    }

    fn conv_dim(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }

    /// Bytes of recurrent state one copy of a session keeps: the SSM state and the convolution history of every Mamba layer (f32).
    pub(crate) fn state_bytes(&self) -> usize {
        let m = self.layers.iter().filter(|l| matches!(l.mixer, NhMixer::Mamba(_))).count();
        m * (self.d_inner * self.d_state + self.conv_dim() * (self.d_conv - 1)) * 4
    }
}

/// A fresh recurrent slot (zeros; the checkpoint ring is planned like Qwen3.5's).
pub(super) fn new_rec(n: &Nh, ctx: usize) -> RecSlot {
    let mamba = |l: &NhLayer| matches!(l.mixer, NhMixer::Mamba(_));
    let cur = Rec {
        st: n.layers.iter().map(|l| if mamba(l) { vec![0.0; n.d_inner * n.d_state] } else { Vec::new() }).collect(),
        conv: n.layers.iter().map(|l| if mamba(l) { vec![0.0; n.conv_dim() * (n.d_conv - 1)] } else { Vec::new() }).collect(),
        aux: Vec::new(),
        len: 0,
    };
    new_rec_with(cur, n.state_bytes(), ctx)
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// ReLU squared in place (planted 11: plain ReLU).
fn relu2(v: &mut [f32]) {
    let sq = !planted(11);
    for x in v.iter_mut() {
        let r = x.max(0.0);
        *x = if sq { r * r } else { r };
    }
}

/// Causal depthwise convolution (with bias) + SiLU over `n` tokens of `ch` channels; `hist` (`ch * (k - 1)`, per channel oldest first) is updated.
/// The taps of channel `c` are `taps[c * k ..]`; tap `j` multiplies the input `k - 1 - j` positions back (tap `k - 1` the newest).
fn conv_silu_bias(x: &[f32], n: usize, ch: usize, taps: &[f32], bias: &[f32], k: usize, hist: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; n * ch];
    let mut new_hist = vec![0f32; ch * (k - 1)];
    for c in 0..ch {
        let inp = |i: usize| if i < k - 1 { hist[c * (k - 1) + i] } else { x[(i - (k - 1)) * ch + c] };
        for t in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                // planted 9: the taps are applied in the reverse order
                let tap = if planted(9) { taps[c * k + (k - 1 - j)] } else { taps[c * k + j] };
                acc += tap * inp(t + j);
            }
            // planted 16: the convolution bias is ignored; planted 21: no SiLU after the convolution
            if !planted(16) {
                acc += bias[c];
            }
            out[t * ch + c] = if planted(21) { acc } else { silu(acc) };
        }
        for j in 0..k - 1 {
            new_hist[c * (k - 1) + j] = inp(n + j);
        }
    }
    // planted 6: the convolution history is not carried to the next call
    if !planted(6) {
        hist.copy_from_slice(&new_hist);
    }
    out
}

/// All the values of a tensor as f32 (small vectors: any stored type whose row fits).
fn all_values(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = load_tensor(g, name)?;
    let mm = &g.mmap[..];
    let mut out = vec![0f32; t.rows * t.cols];
    for (r, o) in out.chunks_mut(t.cols).enumerate() {
        dequant_row(t.dtype, t.row(mm, r), o);
    }
    Ok(out)
}

/// An array of the file (one value per layer) or one scalar repeated `n` times.
fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Vec<usize>, String> {
    match g.meta.get(key) {
        Some(Value::A(a)) => {
            if a.len() < n {
                return Err(format!("inconsistent hyperparameters in the model ({key} has {} values for {n} layers)", a.len()));
            }
            a.iter().take(n).map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| format!("inconsistent hyperparameters in the model ({key})"))).collect()
        }
        Some(v) => v.as_u64().map(|x| vec![x as usize; n]).ok_or_else(|| format!("inconsistent hyperparameters in the model ({key})")),
        None => Err(format!("missing metadata: {key}")),
    }
}

pub(super) fn load(g: Gguf, repack: bool, arch: &str) -> Result<Model, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer_all = g.u64(&key("block_count"))? as usize;
    let n_next = g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    if n_next >= n_layer_all {
        return Err(bad("nextn_predict_layers"));
    }
    let n_layer = n_layer_all - n_next;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).or_else(|| g.f64(&key("attention.layer_norm_epsilon"))).unwrap_or(1e-5) as f32;
    let heads = per_layer(&g, &key("attention.head_count"), n_layer)?;
    let kvs = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    if n_layer == 0 || n_layer > 512 || n_embd == 0 || heads.iter().any(|&h| h > 4096) || kvs.iter().any(|&k| k > 4096) {
        return Err(bad("layers"));
    }
    // Mamba-2 geometry
    let d_conv = g.u64(&key("ssm.conv_kernel"))? as usize;
    let d_inner = g.u64(&key("ssm.inner_size"))? as usize;
    let d_state = g.u64(&key("ssm.state_size"))? as usize;
    let n_ssm_head = g.u64(&key("ssm.time_step_rank"))? as usize;
    let n_group = g.u64(&key("ssm.group_count"))? as usize;
    if !(2..=64).contains(&d_conv) || d_inner == 0 || d_state == 0 || n_ssm_head == 0 || n_group == 0 || d_inner % n_ssm_head != 0 || n_ssm_head % n_group != 0 || d_inner % n_group != 0 || d_inner > 1 << 20 || d_state > 4096 {
        return Err(bad("ssm"));
    }
    let head_p = d_inner / n_ssm_head;
    let conv_dim = d_inner + 2 * n_group * d_state;
    let d_in_proj = d_inner + conv_dim + n_ssm_head;
    // router
    let gating = g.u64(&key("expert_gating_func")).unwrap_or(2);
    if gating != 2 {
        return Err(format!("{arch}.expert_gating_func = {gating} is not supported by the own engine (only the sigmoid router)"));
    }
    let route_norm = g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false);
    let route_scale = g.f64(&key("expert_weights_scale")).unwrap_or(0.0) as f32;
    let used_of = |i: usize| -> Result<usize, String> {
        match g.meta.get(&key("expert_used_count")) {
            Some(Value::A(a)) => a.get(i).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| bad("expert_used_count")),
            Some(v) => v.as_u64().map(|x| x as usize).ok_or_else(|| bad("expert_used_count")),
            None => Err(format!("missing metadata: {}", key("expert_used_count"))),
        }
    };

    let tok = Tokenizer::from_gguf(&g)?;
    let n_vocab = tok.vocab_size();
    let t = |name: &str| load_tensor(&g, name);
    let v = |name: &str| load_vec(&g, name);
    let embd = t("token_embd.weight")?;
    let output = match t("output.weight") {
        Ok(o) => o,
        Err(_) => t("token_embd.weight")?,
    };
    if embd.cols != n_embd || embd.rows < n_vocab || output.cols != n_embd || output.rows < n_vocab {
        return Err("unexpected shape of token_embd/output".into());
    }

    let mut head_dim = g.u64(&key("attention.key_length")).map(|x| x as usize).unwrap_or(0);
    if let Ok(vl) = g.u64(&key("attention.value_length")) {
        if head_dim != 0 && vl as usize != head_dim {
            return Err(format!("{arch}.attention.value_length = {vl} differs from the key length {head_dim}: not supported by the own engine"));
        }
    }
    let mut n_kv = 0usize;
    let mut layers: Vec<NhLayer> = Vec::with_capacity(n_layer);
    let mut max_head = 1usize;
    let mut max_expert = 0usize;
    let mut max_used = 0usize;
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let has = |x: &str| g.tensors.contains_key(&p(x));
        let err = || format!("unexpected tensor shapes in layer {i}");
        // a tensor `cols x rows` of the layer, checked
        let mat = |name: &str, cols: usize, rows: usize| -> Result<Tensor, String> {
            let tn = load_tensor(&g, &p(name))?;
            if tn.cols != cols || tn.rows != rows {
                return Err(err());
            }
            Ok(tn)
        };
        let vec_of = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let x = all_values(&g, &p(name))?;
            if x.len() != len {
                return Err(err());
            }
            Ok(x)
        };
        for bias in ["attn_output.bias", "ffn_up.bias", "ffn_down.bias", "ssm_out.bias", "ssm_in.bias"] {
            if has(bias) {
                return Err(format!("layer {i} has the tensor {} (a bias the own engine does not apply); use the llama.cpp engine", p(bias)));
            }
        }
        let norm = v(&p("attn_norm.weight"))?;
        if norm.len() != n_embd {
            return Err(err());
        }
        let mixer = if has("ssm_in.weight") {
            NhMixer::Mamba(Mamba {
                in_proj: mat("ssm_in.weight", n_embd, d_in_proj)?,
                conv_w: vec_of("ssm_conv1d.weight", conv_dim * d_conv)?,
                conv_b: if has("ssm_conv1d.bias") { vec_of("ssm_conv1d.bias", conv_dim)? } else { vec![0.0; conv_dim] },
                dt_b: vec_of("ssm_dt.bias", n_ssm_head)?,
                a: vec_of("ssm_a", n_ssm_head)?,
                d: vec_of("ssm_d", n_ssm_head)?,
                norm: vec_of("ssm_norm.weight", d_inner)?,
                out: mat("ssm_out.weight", d_inner, n_embd)?,
            })
        } else if has("attn_q.weight") || has("attn_qkv.weight") {
            let (nh, nk) = (heads[i], kvs[i]);
            if nh == 0 || nk == 0 || nh % nk != 0 {
                return Err(bad("head counts"));
            }
            if n_kv != 0 && nk != n_kv {
                return Err("attention layers with different numbers of KV heads are not supported by the own engine".into());
            }
            n_kv = nk;
            if head_dim == 0 {
                head_dim = n_embd / nh;
            }
            if head_dim == 0 || head_dim % 2 != 0 || head_dim > 256 {
                return Err("odd head_dim is not supported".into());
            }
            let (q_dim, kv_dim) = (nh * head_dim, nk * head_dim);
            let (wq, wk, wv) = if has("attn_qkv.weight") {
                let qkv = mat("attn_qkv.weight", n_embd, q_dim + 2 * kv_dim)?;
                (qkv.slice_rows(0, q_dim), qkv.slice_rows(q_dim, kv_dim), qkv.slice_rows(q_dim + kv_dim, kv_dim))
            } else {
                (mat("attn_q.weight", n_embd, q_dim)?, mat("attn_k.weight", n_embd, kv_dim)?, mat("attn_v.weight", n_embd, kv_dim)?)
            };
            max_head = max_head.max(nh);
            NhMixer::Attn(Attn { wq, wk, wv, wo: mat("attn_output.weight", q_dim, n_embd)?, n_head: nh })
        } else if has("ffn_gate_inp.weight") {
            let gi = load_tensor(&g, &p("ffn_gate_inp.weight"))?;
            let n_expert = gi.rows;
            if gi.cols != n_embd || n_expert == 0 || n_expert > 4096 {
                return Err(err());
            }
            let gate_inp = vec_of("ffn_gate_inp.weight", n_expert * n_embd)?;
            let bias = v(&p("exp_probs_b.bias"))?;
            if bias.len() != n_expert {
                return Err(err());
            }
            let lat = match (has("ffn_latent_down.weight"), has("ffn_latent_up.weight")) {
                (true, true) => {
                    let d = load_tensor(&g, &p("ffn_latent_down.weight"))?;
                    let u = load_tensor(&g, &p("ffn_latent_up.weight"))?;
                    if d.cols != n_embd || u.rows != n_embd || d.rows != u.cols || d.rows == 0 {
                        return Err(err());
                    }
                    Some((d, u))
                }
                (false, false) => None,
                _ => return Err(err()),
            };
            let moe_dim = lat.as_ref().map_or(n_embd, |l| l.0.rows);
            let up = load_tensor(&g, &p("ffn_up_exps.weight"))?;
            let down = load_tensor(&g, &p("ffn_down_exps.weight"))?;
            if up.cols != moe_dim || up.rows == 0 || up.rows % n_expert != 0 {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let n_ff_exp = up.rows / n_expert;
            if down.cols != n_ff_exp || down.rows != moe_dim * n_expert {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let n_used = used_of(i)?;
            if n_used == 0 || n_used > n_expert {
                return Err(bad("expert_used_count"));
            }
            let (sh_up, sh_down) = if has("ffn_up_shexp.weight") {
                let su = load_tensor(&g, &p("ffn_up_shexp.weight"))?;
                let n_sh = su.rows;
                if su.cols != n_embd || n_sh == 0 {
                    return Err(format!("unexpected shared-expert shapes in layer {i}"));
                }
                (Some(su), Some(mat("ffn_down_shexp.weight", n_sh, n_embd).map_err(|_| format!("unexpected shared-expert shapes in layer {i}"))?))
            } else {
                (None, None)
            };
            max_expert = max_expert.max(n_expert);
            max_used = max_used.max(n_used);
            let (lat_down, lat_up) = match lat {
                Some((d, u)) => (Some(d), Some(u)),
                None => (None, None),
            };
            NhMixer::Moe(NhMoe {
                gate_inp,
                bias,
                ups: (0..n_expert).map(|e| up.slice_rows(e * n_ff_exp, n_ff_exp)).collect(),
                downs: (0..n_expert).map(|e| down.slice_rows(e * moe_dim, moe_dim)).collect(),
                n_used,
                n_ff_exp,
                moe_dim,
                lat_down,
                lat_up,
                sh_up,
                sh_down,
            })
        } else if has("ffn_up.weight") {
            let up = load_tensor(&g, &p("ffn_up.weight"))?;
            let n_ff = up.rows;
            if up.cols != n_embd || n_ff == 0 {
                return Err(err());
            }
            NhMixer::Mlp { up, down: mat("ffn_down.weight", n_ff, n_embd)? }
        } else {
            return Err(format!("layer {i} has none of the tensors of a Mamba, attention, MoE or MLP block"));
        };
        layers.push(NhLayer { norm, mixer });
    }
    if n_kv == 0 {
        // no attention layer at all: nothing keeps a KV cache; the numbers only keep the session buffers well formed
        n_kv = 1;
        head_dim = if head_dim == 0 { 64 } else { head_dim };
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    // same repacking of Q4_K/Q6_K/Q8_0... as the other families (layer matrices only, never the embedding or the output)
    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = Vec::new();
            match &mut l.mixer {
                NhMixer::Mamba(m) => ts.extend([&mut m.in_proj, &mut m.out]),
                NhMixer::Attn(a) => ts.extend([&mut a.wq, &mut a.wk, &mut a.wv, &mut a.wo]),
                NhMixer::Mlp { up, down } => ts.extend([up, down]),
                NhMixer::Moe(m) => {
                    ts.extend(m.sh_up.iter_mut());
                    ts.extend(m.sh_down.iter_mut());
                    ts.extend(m.lat_down.iter_mut());
                    ts.extend(m.lat_up.iter_mut());
                    ts.extend(m.ups.iter_mut());
                    ts.extend(m.downs.iter_mut());
                }
            }
            for tn in ts {
                tn.repack_release(&g);
            }
        }
    }

    let nh = Nh { layers, d_inner, d_state, n_group, n_ssm_head, head_p, d_conv, route_norm, route_scale, max_head };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff: 0, n_head: max_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot: head_dim, rope_mscale: 1.0, n_expert: max_expert, n_expert_used: max_used, moe_norm: route_norm, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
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
        nh: Some(nh),
        nc: None,
        qk: None,
        attn_temp: None,
        q4x: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
        kv_q4: std::sync::atomic::AtomicBool::new(false),
    })
}

impl Model {
    pub(super) fn forward_nh(&self, n: &Nh, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_nh(n, s, &[token], pos, want_logits)
    }

    /// `out[i] = W xs[i]` for the `n` rows of `xs`: `matvec` for one, `matmat` for a batch.
    fn mm_nh(&self, t: &Tensor, xs: &[f32], n: usize, out: &mut [f32]) {
        if n == 1 {
            self.matvec(t, xs, out, &mut ActCache::default());
        } else {
            self.matmat(t, xs, n, t.rows, out);
        }
    }

    /// `down(relu(up x)^2)` for `n` tokens of `xs` (width of `up.cols`); the result has `down.rows` values per token.
    fn relu2_ffn_nh(&self, up: &Tensor, down: &Tensor, xs: &[f32], n: usize) -> Vec<f32> {
        let nf = up.rows;
        let mut h = vec![0.0f32; n * nf];
        self.mm_nh(up, xs, n, &mut h);
        h.chunks_mut(nf).for_each(relu2);
        let mut out = vec![0.0f32; n * down.rows];
        self.mm_nh(down, &h, n, &mut out);
        out
    }

    /// The Mamba-2 mixer of one layer for `n` tokens of normalised inputs `xn`; `st` is the SSM state (`n_head` blocks of `head_p x d_state`), `conv` the
    /// convolution history. Returns the layer output (`n * n_embd`).
    fn nh_mamba(&self, nh: &Nh, m: &Mamba, st: &mut [f32], conv: &mut [f32], xn: &[f32], n: usize) -> Vec<f32> {
        let (di, ds, ng, hp, kc) = (nh.d_inner, nh.d_state, nh.n_group, nh.head_p, nh.d_conv);
        let nhs = nh.n_ssm_head;
        let cdim = nh.conv_dim();
        let dip = di + cdim + nhs;
        let mut proj = vec![0.0f32; n * dip];
        self.mm_nh(&m.in_proj, xn, n, &mut proj);
        // planted 7: the SSM state is reset at every call
        if planted(7) {
            st.fill(0.0);
        }
        let mut xbc = vec![0.0f32; n * cdim];
        for t in 0..n {
            xbc[t * cdim..(t + 1) * cdim].copy_from_slice(&proj[t * dip + di..t * dip + di + cdim]);
        }
        let xc = conv_silu_bias(&xbc, n, cdim, &m.conv_w, &m.conv_b, kc, conv);
        let per_group = nhs / ng;
        let mut y = vec![0.0f32; n * di];
        for t in 0..n {
            let xt = &xc[t * cdim..t * cdim + di];
            let (bt, ct) = (&xc[t * cdim + di..t * cdim + di + ng * ds], &xc[t * cdim + di + ng * ds..(t + 1) * cdim]);
            // planted 20: B and C are swapped
            let (bt, ct) = if planted(20) { (ct, bt) } else { (bt, ct) };
            let dtr = &proj[t * dip + di + cdim..(t + 1) * dip];
            y[t * di..(t + 1) * di].par_chunks_mut(hp).zip(st.par_chunks_mut(hp * ds)).enumerate().for_each(|(h, (yh, sh))| {
                // planted 19: no dt bias; planted 1: no softplus on dt; planted 2: the sign of A is flipped
                let dt_raw = dtr[h] + if planted(19) { 0.0 } else { m.dt_b[h] };
                let dt = if planted(1) { dt_raw } else { softplus(dt_raw) };
                let a = if planted(2) { -m.a[h] } else { m.a[h] };
                let da = (dt * a).exp();
                // planted 8: the head-to-group map is `h % n_group` instead of `h / (n_head / n_group)`
                let gi = if planted(8) { h % ng } else { h / per_group };
                let (bg, cg) = (&bt[gi * ds..(gi + 1) * ds], &ct[gi * ds..(gi + 1) * ds]);
                // planted 3: no D skip
                let dh = if planted(3) { 0.0 } else { m.d[h] };
                for p in 0..hp {
                    let xv = xt[h * hp + p];
                    let dtx = xv * dt;
                    let row = &mut sh[p * ds..(p + 1) * ds];
                    let mut acc = 0.0f32;
                    for k in 0..ds {
                        let sv = row[k] * da + bg[k] * dtx;
                        row[k] = sv;
                        acc += sv * cg[k];
                    }
                    yh[p] = acc + xv * dh;
                }
            });
        }
        // gate with silu(z) (planted 4: no gate), then the RMS norm of every group (planted 5: one group for the whole width)
        let groups = if planted(5) { 1 } else { ng };
        let gs = di / groups;
        let mut tmp = vec![0.0f32; gs];
        for t in 0..n {
            let z = &proj[t * dip..t * dip + di];
            let yt = &mut y[t * di..(t + 1) * di];
            if !planted(4) {
                for (a, &zv) in yt.iter_mut().zip(z) {
                    *a *= silu(zv);
                }
            }
            for gi in 0..groups {
                let sl = gi * gs..(gi + 1) * gs;
                rmsnorm(&mut tmp, &yt[sl.clone()], &m.norm[sl.clone()], self.cfg.eps);
                yt[sl].copy_from_slice(&tmp);
            }
        }
        let mut out = vec![0.0f32; n * self.cfg.n_embd];
        self.mm_nh(&m.out, &y, n, &mut out);
        out
    }

    /// The attention mixer of layer `li` (no RoPE) for `n` tokens at positions `start..start + n`; writes the K/V rows of the layer.
    fn nh_attn(&self, nh: &Nh, a: &Attn, s: &mut Session, li: usize, xn: &[f32], start: usize, n: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, n_kv, n_embd) = (c.head_dim, c.n_kv, c.n_embd);
        let kv_dim = n_kv * hd;
        let q_dim = a.n_head * hd;
        let group = a.n_head / n_kv;
        let max_group = nh.max_head / n_kv;
        let ctx = s.ctx;
        let mut q = vec![0.0f32; n * q_dim];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        self.mm_nh(&a.wq, xn, n, &mut q);
        self.mm_nh(&a.wk, xn, n, &mut kk);
        self.mm_nh(&a.wv, xn, n, &mut vv);
        for i in 0..n {
            let pos = start + i;
            store_f16(&kk[i * kv_dim..(i + 1) * kv_dim], &mut s.k[li][pos * kv_dim..(pos + 1) * kv_dim]);
            store_f16(&vv[i * kv_dim..(i + 1) * kv_dim], &mut s.v[li][pos * kv_dim..(pos + 1) * kv_dim]);
        }
        // planted 10: the attention scale is 1/head_dim instead of 1/sqrt(head_dim)
        let scale = if planted(10) { 1.0 / hd as f32 } else { 1.0 / (hd as f32).sqrt() };
        let mut att = vec![0.0f32; n * q_dim];
        let (kc, vc) = (&s.k[li], &s.v[li]);
        att.par_chunks_mut(group * hd).enumerate().for_each_init(
            || vec![0.0f32; max_group * ctx],
            |sc, (idx, out)| {
                let (i, g) = (idx / n_kv, idx % n_kv);
                let qg = &q[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                let mut pos = start + i;
                // planted 18: in a batch the last token sees one position fewer (the equality of batch and token-by-token must catch it)
                if planted(18) && n > 1 && i == n - 1 && pos > 0 {
                    pos -= 1;
                }
                crate::native::vmath::attend_group(qg, kc, vc, pos, g, group, hd, kv_dim, scale, sc, out);
            },
        );
        let mut out = vec![0.0f32; n * n_embd];
        self.mm_nh(&a.wo, &att, n, &mut out);
        out
    }

    /// The routed experts of `n` tokens of `xin` (width `moe_dim`): `out[i] = sum over the experts of token i, in expert-index order, of w * expert(x_i)`.
    fn nh_routed(&self, m: &NhMoe, sel: &[Vec<(usize, f32)>], xin: &[f32], n: usize, out: &mut [f32]) {
        let md = m.moe_dim;
        let nf = m.n_ff_exp;
        out.fill(0.0);
        if n == 1 {
            let (mut h, mut down) = (vec![0.0f32; nf], vec![0.0f32; md]);
            for &(e, w) in &sel[0] {
                self.matvec(&m.ups[e], xin, &mut h, &mut ActCache::default());
                relu2(&mut h);
                self.matvec(&m.downs[e], &h, &mut down, &mut ActCache::default());
                for (o, d) in out.iter_mut().zip(&down) {
                    *o += w * d;
                }
            }
            return;
        }
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m.ups.len()];
        for (i, list) in sel.iter().enumerate() {
            for &(e, w) in list {
                users[e].push((i, w));
            }
        }
        for (e, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let cnt = list.len();
            let x: Vec<f32> = list.iter().flat_map(|&(i, _)| xin[i * md..(i + 1) * md].iter().copied()).collect();
            let (mut h, mut down) = (vec![0.0f32; cnt * nf], vec![0.0f32; cnt * md]);
            self.matmat(&m.ups[e], &x, cnt, nf, &mut h);
            h.chunks_mut(nf).for_each(relu2);
            self.matmat(&m.downs[e], &h, cnt, md, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, d) in out[i * md..(i + 1) * md].iter_mut().zip(&down[j * md..(j + 1) * md]) {
                    *o += w * d;
                }
            }
        }
    }

    /// The MoE mixer of `n` tokens of normalised inputs `xn`.
    fn nh_moe(&self, nh: &Nh, m: &NhMoe, xn: &[f32], n: usize) -> Vec<f32> {
        let n_embd = self.cfg.n_embd;
        let md = m.moe_dim;
        // planted 12: the weights are not normalised; planted 13: the routed scale is ignored
        let r = Route { k: m.n_used, norm: nh.route_norm && !planted(12), scale: if planted(13) { 1.0 } else { nh.route_scale } };
        // the router reads the normed input, never the latent vector
        let sel: Vec<Vec<(usize, f32)>> = (0..n).map(|i| route(&moe_logits(&m.gate_inp, &xn[i * n_embd..(i + 1) * n_embd]), Some(&m.bias), &r)).collect();
        let latent: Vec<f32>;
        let xin: &[f32] = match &m.lat_down {
            Some(d) => {
                let mut l = vec![0.0f32; n * md];
                self.mm_nh(d, xn, n, &mut l);
                latent = l;
                &latent
            }
            None => xn,
        };
        let mut routed = vec![0.0f32; n * md];
        self.nh_routed(m, &sel, xin, n, &mut routed);
        let mut out = match &m.lat_up {
            // planted 15: the latent up-projection is skipped (the first n_embd values are used as they are)
            Some(u) if !planted(15) => {
                let mut o = vec![0.0f32; n * n_embd];
                self.mm_nh(u, &routed, n, &mut o);
                o
            }
            Some(_) => routed.chunks(md).flat_map(|c| c.iter().copied().chain(std::iter::repeat(0.0)).take(n_embd)).collect(),
            None => routed,
        };
        // planted 14: the shared expert is dropped
        if let (Some(su), Some(sd)) = (&m.sh_up, &m.sh_down) {
            if !planted(14) {
                let sh = self.relu2_ffn_nh(su, sd, xn, n);
                for (o, v) in out.iter_mut().zip(&sh) {
                    *o += v;
                }
            }
        }
        out
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_nh(&self, nh: &Nh, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "nemotron_h: position or token out of range");
        let mut rec = s.rec.take().expect("a nemotron_h session carries its recurrent state");
        // the recurrent state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "recurrent state is at position {} but the call starts at {start}", rec.cur.len);

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        for (li, l) in nh.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.norm, c.eps);
            }
            let y = match &l.mixer {
                NhMixer::Mamba(m) => {
                    let (st, conv) = (&mut rec.cur.st[li], &mut rec.cur.conv[li]);
                    self.nh_mamba(nh, m, st, conv, &xn, n)
                }
                NhMixer::Attn(a) => self.nh_attn(nh, a, s, li, &xn, start, n),
                NhMixer::Moe(m) => self.nh_moe(nh, m, &xn, n),
                NhMixer::Mlp { up, down } => self.relu2_ffn_nh(up, down, &xn, n),
            };
            // planted 17: a Mamba layer adds nothing to the residual stream
            if planted(17) && matches!(l.mixer, NhMixer::Mamba(_)) {
                continue;
            }
            for (a, v) in x.iter_mut().zip(&y) {
                *a += v;
            }
        }
        rec.cur.len = start + n;
        s.rec = Some(rec);

        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

#[cfg(test)]
#[path = "nh_tests.rs"]
mod tests;
