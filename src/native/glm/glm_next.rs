//! GLM-5.3-Flash (`general.architecture = "glm5-next"`, 321B) in the own engine: loader, forward pass and session state (agent gl3, phase 3 of
//! the GLM work after gl2's building blocks). Child module of `model.rs` through `glm_dsa.rs` (`GlmDsa.next`), like `q4x.rs`.
//!
//! The model, read from llama.cpp b12606 as TEXT (`src/models/glm5-next.cpp`, `src/llama-arch.cpp`, `conversion/glm.py`; nothing was run):
//! - 4 residual streams ("mHC"): the embedding is repeated into 4 streams; per sub-layer `hc_pre` (`glm/hc.rs`) mixes the streams into one
//!   vector, the sub-layer's own RMS norm follows, the sub-layer runs, `hc_post` writes the 4 new streams; after the last layer the streams
//!   are averaged and the output norm and the output matrix follow (`output_hc_*` tensors do not exist in this architecture);
//! - the mixer of a layer is chosen by `attention.head_count_kv[il]`: 0 = KDA (Kimi Delta Attention, `kda.head_dim`-wide heads, a per-channel
//!   decay gate with the lower bound, three short causal convs, output gate), 1 = nope-only MLA (`rope.dimension_count` = 0) with an indexer over
//!   POOLED keys (`indexer.kpool` tokens per pool; the selection keeps `top_k / kpool` pools plus the unfinished pool of the token);
//! - FFN: the first `leading_dense_block_count` layers are dense SwiGLU, the others a sigmoid-routed MoE plus one shared expert; the SwiGLU of
//!   every FFN is clamped (`swiglu_clamp_exp` for the routed experts, `swiglu_clamp_shexp` for the shared expert AND the dense layers);
//! - the NextN/MTP block (the last `nextn_predict_layers` of `block_count`) is not used; the vision tower is not loaded.
//!
//! Tensor names (b12606): `hc_attn_fn|base|scale.weight`, `hc_ffn_*`, `attn_norm`, `ffn_norm`; KDA: `attn_q|k|v.weight`, `ssm_conv1d_q|k|v.weight`
//! (`d_inner` rows of `d_conv` taps), `ssm_f_a|f_b|g_a|g_b|beta.weight`, `ssm_a` (`-exp(A_log)`, NO suffix), `ssm_dt.bias`, `ssm_norm.weight`,
//! `attn_output.weight`; MLA: `attn_q_a|q_b|kv_a_mqa|k_b|v_b|output.weight`, `attn_q_a_norm`, `attn_kv_a_norm`; indexer: `indexer.attn_q_b|attn_k|proj.weight`,
//! `indexer.k_norm.weight|bias`, `indexer_compressor_gate.weight`, `indexer_compressor_ape.weight` (`kpool` rows of `dim`).
//!
//! State of a session: the KDA recurrent state and its three conv histories live in `Session.rec` (`qwen35::RecSlot`, the same checkpoint ring
//! as Qwen3.5: a recurrent state cannot be cut, the ring restores the newest snapshot not beyond the shared prefix); the MLA latent cache is
//! the f16 `Session.k` of the MLA layers only; the indexer rows live in `Session.gidx[layer]` = `ctx * 2 * dim` (per position `key | gate`)
//! followed by `ctx / kpool + 1` pooled keys. A pooled key is written when its last token is processed, so a cut in the middle of a pool leaves
//! the members before the cut and nothing else: the partial pool is recomputed from the old members and the new tokens.
//!
//! One code path for one token and a batch (`forward_batch_gln`); every product goes through `matmat`, the recurrences, the attention and the
//! expert sum run in a fixed order, so batch == token by token (tested, state bytes included).

use super::glm_dsa::{layernorm, GFfn, GlmDsa};
use super::qwen35::{dot8, kda_head, l2_norm_head, new_rec_with, sigmoid, silu, softplus, Rec, RecSlot};
use super::*;
use crate::native::{
    glm::{self, dsa, hc},
    laguna::router::{self, Route},
    mla::{self, MlaDims, MlaUp},
};

pub(super) struct KdaW {
    pub(super) wq: Tensor,
    pub(super) wk: Tensor,
    pub(super) wv: Tensor,
    /// `d_inner` rows of `d_conv` taps (tap `d_conv - 1` multiplies the newest input)
    pub(super) conv_q: Vec<f32>,
    pub(super) conv_k: Vec<f32>,
    pub(super) conv_v: Vec<f32>,
    pub(super) f_a: Tensor,
    pub(super) f_b: Tensor,
    /// `ssm_a`: `-exp(A_log)` per head
    pub(super) a: Vec<f32>,
    /// `ssm_dt.bias`: per channel
    pub(super) dt_b: Vec<f32>,
    pub(super) beta: Tensor,
    pub(super) g_a: Tensor,
    pub(super) g_b: Tensor,
    pub(super) o_norm: Vec<f32>,
    pub(super) wo: Tensor,
}

pub(super) struct NIdx {
    pub(super) q_b: Tensor,
    pub(super) k: Tensor,
    pub(super) k_norm: Vec<f32>,
    pub(super) k_norm_b: Vec<f32>,
    pub(super) proj: Tensor,
    pub(super) gate: Tensor,
    /// `kpool` rows of `dim` values
    pub(super) ape: Vec<f32>,
}

pub(super) struct MlaW {
    pub(super) q_a: Tensor,
    pub(super) q_a_norm: Vec<f32>,
    pub(super) q_b: Tensor,
    pub(super) wkv_a: Tensor,
    pub(super) kv_norm: Vec<f32>,
    pub(super) up: MlaUp,
    pub(super) wo: Tensor,
    /// `Some` on the "full" indexer layers
    pub(super) idx: Option<NIdx>,
}

pub(super) enum Mixer {
    Kda(KdaW),
    Mla(MlaW),
}

/// The three small tensors of one hyper-connection sub-layer (`hc_attn_*` or `hc_ffn_*`), f32.
pub(super) struct HcT {
    pub(super) fn_: Vec<f32>,
    pub(super) base: Vec<f32>,
    pub(super) scale: Vec<f32>,
}

pub(super) struct NLayer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) ffn_norm: Vec<f32>,
    pub(super) hc_attn: HcT,
    pub(super) hc_ffn: HcT,
    pub(super) mixer: Mixer,
    pub(super) ffn: GFfn,
    /// SwiGLU limit of the routed experts / of the shared expert and the dense layers (`<= 1e-6` = plain SwiGLU)
    pub(super) clamp_exp: f32,
    pub(super) clamp_sh: f32,
}

pub(crate) struct GlmNext {
    pub(super) layers: Vec<NLayer>,
    pub(super) hc: hc::HcDims,
    /// KDA: heads, head width, conv taps, the lower bound of the decay gate
    pub(super) h: usize,
    pub(super) s: usize,
    pub(super) d_conv: usize,
    pub(super) lower_bound: Option<f32>,
    pub(super) kpool: usize,
    pub(super) select_tail: bool,
}

impl GlmNext {
    pub(super) fn has_kv(&self, i: usize) -> bool {
        matches!(self.layers[i].mixer, Mixer::Mla(_))
    }

    /// bytes of recurrent state one copy of a session keeps (KDA state and the three conv histories of every KDA layer)
    pub(super) fn state_bytes(&self) -> usize {
        let kda = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Kda(_))).count();
        kda * (self.h * self.s * self.s + 3 * self.h * self.s * (self.d_conv - 1)) * 4
    }
}

/// A fresh recurrent slot (zeros; the checkpoint ring is planned like Qwen3.5's).
pub(super) fn new_rec(nx: &GlmNext, ctx: usize) -> RecSlot {
    let hs = nx.h * nx.s;
    let kda = |l: &NLayer| matches!(l.mixer, Mixer::Kda(_));
    let cur = Rec {
        st: nx.layers.iter().map(|l| if kda(l) { vec![0.0; nx.h * nx.s * nx.s] } else { Vec::new() }).collect(),
        conv: nx.layers.iter().map(|l| if kda(l) { vec![0.0; 3 * hs * (nx.d_conv - 1)] } else { Vec::new() }).collect(),
        aux: Vec::new(),
        len: 0,
    };
    new_rec_with(cur, nx.state_bytes(), ctx)
}

/// Floats of the indexer rows of layer `li` for a context of `ctx`: `key | gate` per position, then the pooled keys.
pub(super) fn gidx_len(nx: &GlmNext, d: &GlmDsa, li: usize, ctx: usize) -> usize {
    match &nx.layers[li].mixer {
        Mixer::Mla(m) if m.idx.is_some() => ctx * 2 * d.idx_dim + (ctx / nx.kpool + 1) * d.idx_dim,
        _ => 0,
    }
}

// ------------------------------------------------------------------------------------------------------------------------ loader

/// A key that is one number for every layer or an array with one per layer.
fn per_layer(g: &Gguf, key: &str, n: usize) -> Option<Vec<f64>> {
    let num = |v: &Value| v.as_f64().or_else(|| v.as_u64().map(|x| x as f64));
    match g.meta.get(key) {
        Some(Value::A(a)) => Some((0..n).map(|i| a.get(i).and_then(num).unwrap_or(0.0)).collect()),
        Some(v) => num(v).map(|x| vec![x; n]),
        None => None,
    }
}

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let arch = "glm5-next";
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer_all = g.u64(&key("block_count"))? as usize;
    let n_next = g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    if n_next >= n_layer_all {
        return Err(bad("nextn_predict_layers"));
    }
    let n_layer = n_layer_all - n_next;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_ff = g.u64(&key("feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    let n_head = g.u64(&key("attention.head_count"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32;
    let ln_eps = g.f64(&key("attention.layer_norm_epsilon")).unwrap_or(1e-6) as f32;
    let rank = g.u64(&key("attention.kv_lora_rank"))? as usize;
    let q_head = g.u64(&key("attention.key_length_mla"))? as usize;
    let v_head = g.u64(&key("attention.value_length_mla"))? as usize;
    let qk_rope = g.u64(&key("rope.dimension_count")).unwrap_or(0) as usize;
    let q_lora = g.u64(&key("attention.q_lora_rank"))? as usize;
    if qk_rope != 0 {
        return Err(format!("{arch}.rope.dimension_count = {qk_rope}: the own engine runs the nope-only MLA of GLM-5.3-Flash (no rotary dimensions); use the llama.cpp engine"));
    }
    if n_layer == 0 || n_head == 0 || n_head > 512 || rank == 0 || rank % 8 != 0 || rank > 4096 || q_head == 0 || q_head % 8 != 0 || v_head == 0 || v_head % 8 != 0 || q_lora == 0 {
        return Err(bad("attention"));
    }
    let qk_nope = q_head;
    // the mixer of every layer: head_count_kv 0 = KDA, anything else = MLA
    let kv_heads: Vec<u64> = match g.meta.get(&key("attention.head_count_kv")).and_then(Value::as_arr) {
        Some(a) if a.len() >= n_layer => a.iter().map(|v| v.as_u64().unwrap_or(1)).collect(),
        _ => return Err(bad("attention.head_count_kv must be an array with one entry per layer")),
    };
    let is_kda: Vec<bool> = (0..n_layer).map(|i| kv_heads[i] == 0).collect();
    let s = g.u64(&key("kda.head_dim")).unwrap_or(0) as usize;
    let d_conv = g.u64(&key("ssm.conv_kernel")).unwrap_or(0) as usize;
    let lower_bound = g.f64(&key("kda.gate_lower_bound")).map(|x| x as f32);
    if is_kda.iter().any(|&k| k) && (s == 0 || s % 8 != 0 || s > 1024 || d_conv < 2 || d_conv > 16) {
        return Err(bad("kda.head_dim / ssm.conv_kernel"));
    }
    let hs = n_head * s;
    let n_dense = g.u64(&key("leading_dense_block_count")).unwrap_or(0) as usize;
    if n_dense > n_layer || (n_dense > 0 && n_ff == 0) {
        return Err(bad("leading_dense_block_count"));
    }
    let n_expert = g.u64(&key("expert_count")).unwrap_or(0) as usize;
    let n_expert_used = g.u64(&key("expert_used_count")).unwrap_or(0) as usize;
    let n_shared = g.u64(&key("expert_shared_count")).unwrap_or(0) as usize;
    let ff_exp = per_layer(&g, &key("expert_feed_forward_length"), n_layer).map(|v| v.iter().map(|&x| x as usize).collect::<Vec<_>>()).unwrap_or_else(|| vec![0; n_layer]);
    if n_dense < n_layer && (n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || n_expert > 4096 || ff_exp[n_dense..].iter().any(|&f| f == 0) || n_shared == 0 || n_shared > 64) {
        return Err(bad("experts"));
    }
    match g.u64(&key("expert_gating_func")) {
        Ok(2) | Ok(0) | Err(_) => {}
        Ok(x) => return Err(format!("{arch}.expert_gating_func = {x}: only the sigmoid router is supported by the own engine; use the llama.cpp engine")),
    }
    let scale = g.f64(&key("expert_weights_scale")).map(|x| x as f32).unwrap_or(1.0);
    let norm = g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false);
    let clamp_exp = per_layer(&g, &key("swiglu_clamp_exp"), n_layer).unwrap_or_else(|| vec![0.0; n_layer]);
    let clamp_sh = per_layer(&g, &key("swiglu_clamp_shexp"), n_layer).unwrap_or_else(|| clamp_exp.clone());
    let (idx_heads, idx_dim, top_k, kpool) = (g.u64(&key("attention.indexer.head_count"))? as usize, g.u64(&key("attention.indexer.key_length"))? as usize, g.u64(&key("attention.indexer.top_k"))? as usize, g.u64(&key("attention.indexer.kpool"))? as usize);
    // llama.cpp asserts `kpool > 1 && top_k % kpool == 0`
    if idx_heads == 0 || idx_heads > 256 || idx_dim == 0 || idx_dim % 8 != 0 || kpool < 2 || kpool > 64 || top_k == 0 || top_k % kpool != 0 {
        return Err(bad("indexer"));
    }
    let select_tail = g.meta.get(&key("attention.indexer.kpool_select_tail")).and_then(Value::as_bool).unwrap_or(true);
    let types: Option<Vec<bool>> = g.meta.get(&key("attention.indexer.types")).and_then(Value::as_arr).map(|a| a.iter().map(|v| v.as_u64().map(|x| x != 0).or_else(|| v.as_bool()).unwrap_or(true)).collect());
    let full = |il: usize| types.as_ref().and_then(|t| t.get(il).copied()).unwrap_or(true);
    let hc_count = g.u64(&key("hyper_connection.count")).unwrap_or(0) as usize;
    if hc_count != hc::HC {
        return Err(format!("{arch}.hyper_connection.count = {hc_count}: only 4 residual streams are supported; use the llama.cpp engine"));
    }
    let hcd = hc::HcDims { e: n_embd, eps: g.f64(&key("hyper_connection.epsilon")).unwrap_or(1e-6) as f32, rms_eps: eps, iters: g.u64(&key("hyper_connection.sinkhorn_iterations")).unwrap_or(20) as usize };
    if hcd.iters == 0 || hcd.iters > 1000 {
        return Err(bad("hyper_connection.sinkhorn_iterations"));
    }
    let att_scale = 1.0 / (q_head as f32).sqrt();
    let dims = MlaDims { n_head, qk_nope, qk_rope: 0, v_head, rank, scale: att_scale };
    let n_ff_sh = ff_exp[n_dense.min(n_layer - 1)] * n_shared;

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
    let mm = &g.mmap[..];
    let deq = |tn: &Tensor, r: usize, out: &mut [f32]| dequant_row(tn.dtype, tn.row(mm, r), out);
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let hct = |which: &str| -> Result<HcT, String> {
            let w = HcT { fn_: v(&p(&format!("hc_{which}_fn.weight")))?, base: v(&p(&format!("hc_{which}_base.weight")))?, scale: v(&p(&format!("hc_{which}_scale.weight")))? };
            if w.fn_.len() != hc::MIX * hc::HC * n_embd || w.base.len() != hc::MIX || w.scale.len() != 3 {
                return Err(err());
            }
            Ok(w)
        };
        let mixer = if is_kda[i] {
            let kw = KdaW {
                wq: t(&p("attn_q.weight"))?,
                wk: t(&p("attn_k.weight"))?,
                wv: t(&p("attn_v.weight"))?,
                conv_q: v(&p("ssm_conv1d_q.weight"))?,
                conv_k: v(&p("ssm_conv1d_k.weight"))?,
                conv_v: v(&p("ssm_conv1d_v.weight"))?,
                f_a: t(&p("ssm_f_a.weight"))?,
                f_b: t(&p("ssm_f_b.weight"))?,
                a: v(&p("ssm_a"))?,
                dt_b: v(&p("ssm_dt.bias"))?,
                beta: t(&p("ssm_beta.weight"))?,
                g_a: t(&p("ssm_g_a.weight"))?,
                g_b: t(&p("ssm_g_b.weight"))?,
                o_norm: v(&p("ssm_norm.weight"))?,
                wo: t(&p("attn_output.weight"))?,
            };
            let rk = kw.f_a.rows;
            let ok = [&kw.wq, &kw.wk, &kw.wv].iter().all(|w| w.cols == n_embd && w.rows == hs)
                && kw.conv_q.len() == hs * d_conv
                && kw.conv_k.len() == hs * d_conv
                && kw.conv_v.len() == hs * d_conv
                && rk > 0
                && kw.f_a.cols == n_embd
                && kw.f_b.cols == rk
                && kw.f_b.rows == hs
                && kw.a.len() == n_head
                && kw.dt_b.len() == hs
                && kw.beta.cols == n_embd
                && kw.beta.rows == n_head
                && kw.g_a.cols == n_embd
                && kw.g_a.rows == rk
                && kw.g_b.cols == rk
                && kw.g_b.rows == hs
                && kw.o_norm.len() == s
                && kw.wo.cols == hs
                && kw.wo.rows == n_embd;
            if !ok {
                return Err(err());
            }
            Mixer::Kda(kw)
        } else {
            let (q_a, q_b) = (t(&p("attn_q_a.weight"))?, t(&p("attn_q_b.weight"))?);
            let q_a_norm = v(&p("attn_q_a_norm.weight"))?;
            if q_a.cols != n_embd || q_a.rows != q_lora || q_b.cols != q_lora || q_b.rows != n_head * q_head || q_a_norm.len() != q_lora {
                return Err(err());
            }
            let wkv_a = t(&p("attn_kv_a_mqa.weight"))?;
            let kv_norm = v(&p("attn_kv_a_norm.weight"))?;
            if wkv_a.cols != n_embd || wkv_a.rows != rank || kv_norm.len() != rank {
                return Err(err());
            }
            let (kb, vb) = (t(&p("attn_k_b.weight"))?, t(&p("attn_v_b.weight"))?);
            if kb.cols != qk_nope || kb.rows != n_head * rank || vb.cols != rank || vb.rows != n_head * v_head {
                return Err(err());
            }
            let up = MlaUp::from_split(&dims, |r, out| deq(&kb, r, out), |r, out| deq(&vb, r, out));
            let wo = t(&p("attn_output.weight"))?;
            if wo.cols != n_head * v_head || wo.rows != n_embd {
                return Err(err());
            }
            let idx = if full(i) {
                let ix = NIdx { q_b: t(&p("indexer.attn_q_b.weight"))?, k: t(&p("indexer.attn_k.weight"))?, k_norm: v(&p("indexer.k_norm.weight"))?, k_norm_b: v(&p("indexer.k_norm.bias"))?, proj: t(&p("indexer.proj.weight"))?, gate: t(&p("indexer_compressor_gate.weight"))?, ape: v(&p("indexer_compressor_ape.weight"))? };
                if ix.q_b.cols != q_lora || ix.q_b.rows != idx_heads * idx_dim || ix.k.cols != n_embd || ix.k.rows != idx_dim || ix.k_norm.len() != idx_dim || ix.k_norm_b.len() != idx_dim || ix.proj.cols != n_embd || ix.proj.rows != idx_heads || ix.gate.cols != n_embd || ix.gate.rows != idx_dim || ix.ape.len() != kpool * idx_dim {
                    return Err(err());
                }
                Some(ix)
            } else {
                None
            };
            Mixer::Mla(MlaW { q_a, q_a_norm, q_b, wkv_a, kv_norm, up, wo, idx })
        };
        let ffn = if i < n_dense {
            let (gate, up, down) = (t(&p("ffn_gate.weight"))?, t(&p("ffn_up.weight"))?, t(&p("ffn_down.weight"))?);
            if !(gate.cols == n_embd && gate.rows == n_ff && up.cols == n_embd && up.rows == n_ff && down.cols == n_ff && down.rows == n_embd) {
                return Err(err());
            }
            GFfn::Dense { gate, up, down }
        } else {
            let n_ff_exp = ff_exp[i];
            let gate_inp = v(&p("ffn_gate_inp.weight"))?;
            let bias = v(&p("exp_probs_b.bias"))?;
            let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
            if gate_inp.len() != n_expert * n_embd || bias.len() != n_expert || gate.cols != n_embd || gate.rows != n_expert * n_ff_exp || up.cols != n_embd || up.rows != n_expert * n_ff_exp || down.cols != n_ff_exp || down.rows != n_expert * n_embd {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            let (sh_gate, sh_up, sh_down) = (t(&p("ffn_gate_shexp.weight"))?, t(&p("ffn_up_shexp.weight"))?, t(&p("ffn_down_shexp.weight"))?);
            let nsh = n_ff_exp * n_shared;
            if sh_gate.cols != n_embd || sh_gate.rows != nsh || sh_up.cols != n_embd || sh_up.rows != nsh || sh_down.cols != nsh || sh_down.rows != n_embd {
                return Err(format!("unexpected shared-expert shapes in layer {i}"));
            }
            GFfn::Moe { gate_inp, bias, experts, sh_gate, sh_up, sh_down }
        };
        let l = NLayer { attn_norm: v(&p("attn_norm.weight"))?, ffn_norm: v(&p("ffn_norm.weight"))?, hc_attn: hct("attn")?, hc_ffn: hct("ffn")?, mixer, ffn, clamp_exp: clamp_exp[i] as f32, clamp_sh: clamp_sh[i] as f32 };
        if l.attn_norm.len() != n_embd || l.ffn_norm.len() != n_embd {
            return Err(err());
        }
        layers.push(l);
    }
    if !layers.iter().any(|l| matches!(l.mixer, Mixer::Mla(_))) {
        return Err(bad("no MLA layer"));
    }
    if !matches!(layers.iter().find_map(|l| match &l.mixer { Mixer::Mla(m) => Some(m.idx.is_some()), _ => None }), Some(true)) {
        return Err(bad("the first MLA layer must have its own indexer"));
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    if repack {
        let mut released: Vec<(usize, usize)> = Vec::new();
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = Vec::new();
            match &mut l.mixer {
                Mixer::Kda(k) => ts.extend([&mut k.wq, &mut k.wk, &mut k.wv, &mut k.f_a, &mut k.f_b, &mut k.beta, &mut k.g_a, &mut k.g_b, &mut k.wo]),
                Mixer::Mla(m) => {
                    ts.extend([&mut m.wkv_a, &mut m.wo, &mut m.q_a, &mut m.q_b]);
                    if let Some(ix) = &mut m.idx {
                        ts.extend([&mut ix.q_b, &mut ix.k, &mut ix.proj, &mut ix.gate]);
                    }
                }
            }
            match &mut l.ffn {
                GFfn::Dense { gate, up, down } => ts.extend([gate, up, down]),
                GFfn::Moe { experts, sh_gate, sh_up, sh_down, .. } => {
                    ts.extend([sh_gate, sh_up, sh_down]);
                    for e in experts.iter_mut() {
                        ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
                    }
                }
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

    let route = Route { k: n_expert_used, norm, scale };
    let nx = GlmNext { layers, hc: hcd, h: n_head, s, d_conv, lower_bound, kpool, select_tail };
    let (yarn, _) = mla::yarn_for_deepseek(0, 10000.0, 1.0, n_ctx_train, 32.0, 1.0, 0.0, 1.0, false, q_head);
    let glm = GlmDsa { dims, yarn, layers: Vec::new(), n_ff_sh, route, idx_heads, idx_dim, top_k, ln_eps, next: Some(Box::new(nx)) };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv: 1, head_dim: q_head, eps, n_ctx_train, n_vocab, rope_norm: true, embed_scale: 1.0, gelu: false, window: 0, n_rot: 0, rope_mscale: 1.0, n_expert, n_expert_used, moe_norm: norm, att_scale, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq: Vec::new(),
        inv_freq_local: Vec::new(),
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: None,
        mrope: None,
        lora: None,
        oss: None,
        ds2: None,
        lag: None,
        g4: None,
        attn_temp: None,
        q4x: None,
        glm: Some(glm),
        bl3: None,
        ds41: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
    })
}

// ------------------------------------------------------------------------------------------------------------------------ forward

/// Causal depthwise convolution + SiLU over `n` tokens of `ch` channels with `k` taps; `hist` (`ch * (k - 1)`, oldest first) is updated.
fn conv_silu(x: &[f32], n: usize, ch: usize, taps: &[f32], k: usize, hist: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; n * ch];
    let mut new_hist = vec![0f32; ch * (k - 1)];
    for c in 0..ch {
        let inp = |i: usize| if i < k - 1 { hist[c * (k - 1) + i] } else { x[(i - (k - 1)) * ch + c] };
        for t in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                // planted 64: the taps are applied in the reverse order
                let tap = if glm::planted(64) { taps[c * k + (k - 1 - j)] } else { taps[c * k + j] };
                acc += tap * inp(t + j);
            }
            out[t * ch + c] = silu(acc);
        }
        for j in 0..k - 1 {
            new_hist[c * (k - 1) + j] = inp(n + j);
        }
    }
    // planted 65: the conv history is not carried to the next call
    if !glm::planted(65) {
        hist.copy_from_slice(&new_hist);
    }
    out
}

/// Test-only trace (a thread-local, set by the tests that localise a disagreement with the reference): the last token's vector after each step.
#[cfg(test)]
thread_local! {
    pub(super) static TRACE: std::cell::RefCell<Option<Vec<(String, Vec<f32>)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn trace(name: String, v: &[f32]) {
    TRACE.with(|t| {
        if let Some(list) = t.borrow_mut().as_mut() {
            list.push((name, v.to_vec()));
        }
    });
}

#[cfg(not(test))]
#[inline(always)]
fn trace(_name: String, _v: &[f32]) {}

/// `silu(gate) * up` with the clamp of the file when the limit is above `1e-6` (`ggml_swiglu_clamp`), else the plain SwiGLU.
fn act(gate: &mut [f32], up: &[f32], limit: f32) {
    if limit > 1e-6 {
        glm::swiglu_clamp(gate, up, limit);
    } else {
        silu_mul(gate, up);
    }
}

impl Model {
    pub(super) fn forward_batch_gln(&self, d: &GlmDsa, nx: &GlmNext, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let (e, hd) = (c.n_embd, hc::HC * c.n_embd);
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "glm5-next: position or token out of range");
        let mut rec = s.rec.take().expect("a glm5-next session carries its recurrent state");
        // the recurrent state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "recurrent state is at position {} but the call starts at {start}", rec.cur.len);

        // the residual: the embedding repeated in every stream
        let mut x = vec![0.0f32; n * hd];
        let mut row = vec![0.0f32; e];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut row);
            hc::init_streams(&row, &mut x[i * hd..(i + 1) * hd]);
        }
        let mut xn = vec![0.0f32; n * e];
        let mut sel: Vec<Vec<usize>> = Vec::new();
        for (li, l) in nx.layers.iter().enumerate() {
            // ---- attention sub-layer
            let mixes = self.gln_pre(nx, &l.hc_attn, &x, n);
            for i in 0..n {
                rmsnorm(&mut xn[i * e..(i + 1) * e], &mixes[i].cur, &l.attn_norm, c.eps);
            }
            let y = match &l.mixer {
                Mixer::Kda(k) => {
                    let (st, conv) = (&mut rec.cur.st[li], &mut rec.cur.conv[li]);
                    self.gln_kda(nx, k, st, conv, &xn, n)
                }
                Mixer::Mla(m) => self.gln_mla(d, nx, m, s, li, &xn, start, n, &mut sel),
            };
            #[cfg(test)]
            trace(format!("L{li}.mix"), &y[(n - 1) * e..]);
            x = self.gln_post(nx, &y, &x, &mixes, n);
            #[cfg(test)]
            trace(format!("L{li}.x1"), &x[(n - 1) * hd..]);
            // ---- FFN sub-layer
            let mixes = self.gln_pre(nx, &l.hc_ffn, &x, n);
            for i in 0..n {
                rmsnorm(&mut xn[i * e..(i + 1) * e], &mixes[i].cur, &l.ffn_norm, c.eps);
            }
            let y = self.gln_ffn(d, l, &xn, n);
            #[cfg(test)]
            trace(format!("L{li}.ffn"), &y[(n - 1) * e..]);
            x = self.gln_post(nx, &y, &x, &mixes, n);
            #[cfg(test)]
            trace(format!("L{li}.x2"), &x[(n - 1) * hd..]);
        }
        rec.cur.len = start + n;
        s.rec = Some(rec);

        if want_logits {
            let mut mean = vec![0.0f32; e];
            hc::head_mean(&nx.hc, &x[(n - 1) * hd..], &mut mean);
            rmsnorm(&mut s.xn, &mean, &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }

    fn gln_pre(&self, nx: &GlmNext, w: &HcT, x: &[f32], n: usize) -> Vec<hc::HcMix> {
        let hd = hc::HC * self.cfg.n_embd;
        let hw = hc::HcW { fn_: &w.fn_, base: &w.base, scale: &w.scale };
        (0..n).into_par_iter().map(|i| hc::pre(&nx.hc, &hw, &x[i * hd..(i + 1) * hd])).collect()
    }

    /// The new streams from the sub-layer output `y` (`n * e`) and the streams before it.
    fn gln_post(&self, nx: &GlmNext, y: &[f32], x: &[f32], mixes: &[hc::HcMix], n: usize) -> Vec<f32> {
        let (e, hd) = (self.cfg.n_embd, hc::HC * self.cfg.n_embd);
        let mut out = vec![0.0f32; n * hd];
        out.par_chunks_mut(hd).enumerate().for_each(|(i, o)| hc::post(&nx.hc, &y[i * e..(i + 1) * e], &x[i * hd..(i + 1) * hd], &mixes[i].post, &mixes[i].comb, o));
        out
    }

    /// The KDA mixer of one layer for `n` tokens (`xn`: the normalised inputs); `st`/`conv` are the layer's recurrent state and the three
    /// conv histories (q, k, v), updated in place.
    fn gln_kda(&self, nx: &GlmNext, k: &KdaW, st: &mut [f32], conv: &mut [f32], xn: &[f32], n: usize) -> Vec<f32> {
        let (e, h, s, ck) = (self.cfg.n_embd, nx.h, nx.s, nx.d_conv);
        let hs = h * s;
        let rank = k.f_a.rows;
        // planted 66: the recurrent state is not carried from the previous call
        if glm::planted(66) {
            st.fill(0.0);
        }
        let proj = |t: &Tensor, rows: usize, x: &[f32]| -> Vec<f32> {
            let mut o = vec![0.0f32; n * rows];
            self.matmat(t, x, n, rows, &mut o);
            o
        };
        let (hq, rest) = conv.split_at_mut(hs * (ck - 1));
        let (hk, hv) = rest.split_at_mut(hs * (ck - 1));
        let mut q = conv_silu(&proj(&k.wq, hs, xn), n, hs, &k.conv_q, ck, hq);
        let mut kk = conv_silu(&proj(&k.wk, hs, xn), n, hs, &k.conv_k, ck, hk);
        let v = conv_silu(&proj(&k.wv, hs, xn), n, hs, &k.conv_v, ck, hv);
        for t in 0..n {
            for hh in 0..h {
                l2_norm_head(&mut q[t * hs + hh * s..t * hs + (hh + 1) * s], 1e-6);
                l2_norm_head(&mut kk[t * hs + hh * s..t * hs + (hh + 1) * s], 1e-6);
            }
        }
        // the decay gate (a log-decay per key channel, always <= 0)
        let fa = proj(&k.f_a, rank, xn);
        let mut g = proj(&k.f_b, hs, &fa);
        for t in 0..n {
            for ch in 0..hs {
                let a = k.a[ch / s]; // `ssm_a` holds -exp(A_log) already
                let z = g[t * hs + ch] + k.dt_b[ch];
                g[t * hs + ch] = match nx.lower_bound {
                    // planted 62: the lower-bound form is ignored; planted 63: the sigmoid has the wrong sign
                    Some(lb) if !glm::planted(62) => {
                        let arg = z * a;
                        lb * sigmoid(if glm::planted(63) { arg } else { -arg })
                    }
                    _ => a * softplus(z),
                };
            }
        }
        let beta: Vec<f32> = proj(&k.beta, h, xn).into_iter().map(sigmoid).collect();
        // the recurrence: heads are independent, each runs its tokens in order
        let heads: Vec<Vec<f32>> = st
            .par_chunks_mut(s * s)
            .enumerate()
            .map(|(hh, m)| {
                let beta_h: Vec<f32> = (0..n).map(|t| beta[t * h + hh]).collect();
                let mut out_h = vec![0f32; n * s];
                kda_head(s, n, m, &q[hh * s..], hs, &kk[hh * s..], hs, &v[hh * s..], hs, &g[hh * s..], hs, &beta_h, &mut out_h);
                out_h
            })
            .collect();
        let mut o = vec![0f32; n * hs];
        for (hh, out_h) in heads.iter().enumerate() {
            for t in 0..n {
                o[t * hs + hh * s..t * hs + (hh + 1) * s].copy_from_slice(&out_h[t * s..(t + 1) * s]);
            }
        }
        // the output gate: RMSNorm(o) * ssm_norm * sigmoid(g_b(g_a(x)))
        let ga = proj(&k.g_a, rank, xn);
        let og = proj(&k.g_b, hs, &ga);
        for t in 0..n {
            for hh in 0..h {
                let r = &mut o[t * hs + hh * s..t * hs + (hh + 1) * s];
                let inv = 1.0 / (dot8(r, r) / s as f32 + self.cfg.eps).sqrt();
                for (i, val) in r.iter_mut().enumerate() {
                    let gate = if glm::planted(67) { 1.0 } else { sigmoid(og[t * hs + hh * s + i]) };
                    *val = *val * inv * k.o_norm[i] * gate;
                }
            }
        }
        let mut y = vec![0.0f32; n * e];
        self.matmat(&k.wo, &o, n, e, &mut y);
        y
    }

    /// The nope-only MLA of one layer for `n` tokens at `start..`: writes the latent cache rows and (on a full indexer layer) the indexer
    /// rows and the pooled keys, selects, attends. `sel` is the selection of the last full indexer layer (reused by the shared ones).
    #[allow(clippy::too_many_arguments)]
    fn gln_mla(&self, d: &GlmDsa, nx: &GlmNext, m: &MlaW, s: &mut Session, li: usize, xn: &[f32], start: usize, n: usize, sel: &mut Vec<Vec<usize>>) -> Vec<f32> {
        let c = &self.cfg;
        let dm = &d.dims;
        let (e, nh, qh, cd) = (c.n_embd, dm.n_head, dm.q_head(), dm.cache_dim());
        let (ih, id, kp) = (d.idx_heads, d.idx_dim, nx.kpool);
        let ql = m.q_a.rows;
        let mut qa = vec![0.0f32; n * ql];
        self.matmat(&m.q_a, xn, n, ql, &mut qa);
        let mut qn = vec![0.0f32; n * ql];
        for i in 0..n {
            rmsnorm(&mut qn[i * ql..(i + 1) * ql], &qa[i * ql..(i + 1) * ql], &m.q_a_norm, c.eps);
        }
        let mut q = vec![0.0f32; n * nh * qh];
        self.matmat(&m.q_b, &qn, n, nh * qh, &mut q);
        let mut kv = vec![0.0f32; n * cd];
        self.matmat(&m.wkv_a, xn, n, cd, &mut kv);
        for i in 0..n {
            let pos = start + i;
            mla::cache_row(dm, &kv[i * cd..(i + 1) * cd], &m.kv_norm, c.eps, |_| {}, rmsnorm, &mut s.k[li][pos * cd..(pos + 1) * cd]);
        }
        if let Some(ix) = &m.idx {
            let mut iq = vec![0.0f32; n * ih * id];
            self.matmat(&ix.q_b, &qn, n, ih * id, &mut iq);
            let mut ik = vec![0.0f32; n * id];
            self.matmat(&ix.k, xn, n, id, &mut ik);
            let mut ig = vec![0.0f32; n * id];
            self.matmat(&ix.gate, xn, n, id, &mut ig);
            let mut iw = vec![0.0f32; n * ih];
            self.matmat(&ix.proj, xn, n, ih, &mut iw);
            let poff = s.ctx * 2 * id;
            for i in 0..n {
                let pos = start + i;
                let row = &mut ik[i * id..(i + 1) * id];
                layernorm(row, &ix.k_norm, &ix.k_norm_b, d.ln_eps);
                s.gidx[li][pos * 2 * id..pos * 2 * id + id].copy_from_slice(row);
                // planted 68: the pool gate is stored from the key row instead of its own projection
                let gate_row = if glm::planted(68) { &ik[i * id..(i + 1) * id] } else { &ig[i * id..(i + 1) * id] };
                s.gidx[li][pos * 2 * id + id..(pos + 1) * 2 * id].copy_from_slice(gate_row);
            }
            // every pool whose last token is in this batch is complete now: pool its members (some come from earlier batches)
            let mut keys = vec![0.0f32; kp * id];
            let mut gates = vec![0.0f32; kp * id];
            let mut pooled = vec![0.0f32; id];
            for pos in start..start + n {
                if (pos + 1) % kp != 0 {
                    continue;
                }
                let first = pos + 1 - kp;
                for j in 0..kp {
                    let r = &s.gidx[li][(first + j) * 2 * id..(first + j + 1) * 2 * id];
                    keys[j * id..(j + 1) * id].copy_from_slice(&r[..id]);
                    gates[j * id..(j + 1) * id].copy_from_slice(&r[id..]);
                    // planted 70: the members that came in an earlier batch are replaced by zeros (a pool built from the current batch only)
                    if glm::planted(70) && first + j < start {
                        keys[j * id..(j + 1) * id].fill(0.0);
                        gates[j * id..(j + 1) * id].fill(0.0);
                    }
                }
                dsa::pool_key(kp, id, &keys, &gates, &ix.ape, &mut pooled);
                let pi = (pos + 1) / kp - 1;
                s.gidx[li][poff + pi * id..poff + (pi + 1) * id].copy_from_slice(&pooled);
            }
            sel.clear();
            for i in 0..n {
                let pos = start + i;
                let top_k = if glm::planted(69) { d.top_k + kp } else { d.top_k };
                sel.push(dsa::pool_select(ih, id, kp, top_k, nx.select_tail, &iq[i * ih * id..(i + 1) * ih * id], &iw[i * ih..(i + 1) * ih], &s.gidx[li][poff..], pos));
            }
        }
        assert_eq!(sel.len(), n, "glm5-next: a shared indexer layer needs a selection from a full layer before it");
        let cache = mla::cache_to_f32(&s.k[li], start + n, cd);
        let mut att = vec![0.0f32; n * dm.out_dim()];
        dsa::attend_selected(dm, &m.up, &q, &cache, start, n, sel, &mut att);
        let mut y = vec![0.0f32; n * e];
        self.matmat(&m.wo, &att, n, e, &mut y);
        y
    }

    /// The FFN of one layer (`xn`: `n` normalised rows): dense or routed + shared expert, with the SwiGLU clamp of the file.
    fn gln_ffn(&self, d: &GlmDsa, l: &NLayer, xn: &[f32], n: usize) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let mut out = vec![0.0f32; n * e];
        match &l.ffn {
            GFfn::Dense { gate: wg, up: wu, down: wd } => {
                let nf = wg.rows;
                let (mut gate, mut up) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf]);
                self.matmat(wg, xn, n, nf, &mut gate);
                self.matmat(wu, xn, n, nf, &mut up);
                let lim = l.clamp_sh;
                gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| act(gc, uc, lim));
                self.matmat(wd, &gate, n, e, &mut out);
            }
            f @ GFfn::Moe { .. } => self.gln_moe(d, l, f, xn, n, &mut out),
        }
        out
    }

    /// The routed experts grouped by expert, summed in expert-index order, then the shared expert added unscaled.
    fn gln_moe(&self, d: &GlmDsa, l: &NLayer, f: &GFfn, xn: &[f32], n: usize, out: &mut [f32]) {
        let GFfn::Moe { gate_inp, bias, experts, sh_gate, sh_up, sh_down } = f else { unreachable!("gln_moe on a dense layer") };
        let n_embd = self.cfg.n_embd;
        let n_ff_exp = experts[0].gate.rows;
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts.len()];
        for i in 0..n {
            let logits = moe_logits(gate_inp, &xn[i * n_embd..(i + 1) * n_embd]);
            for (ex, w) in router::route(&logits, Some(bias), &d.route) {
                users[ex].push((i, w));
            }
        }
        out.fill(0.0);
        // planted 61: the routed experts use the limit of the shared expert
        let lim_exp = if glm::planted(61) { l.clamp_sh * 0.5 } else { l.clamp_exp };
        self.moe_hint_users(experts, &users);
        for (ex, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let m = list.len();
            let x = self.moe_expert(&experts[ex]);
            let h: Vec<f32> = list.iter().flat_map(|&(i, _)| xn[i * n_embd..(i + 1) * n_embd].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * n_ff_exp], vec![0.0f32; m * n_ff_exp], vec![0.0f32; m * n_embd]);
            self.matmat(&x.gate, &h, m, n_ff_exp, &mut gate);
            self.matmat(&x.up, &h, m, n_ff_exp, &mut up);
            gate.par_chunks_mut(n_ff_exp).zip(up.par_chunks(n_ff_exp)).for_each(|(g, u)| act(g, u, lim_exp));
            self.matmat(&x.down, &gate, m, n_embd, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, dv) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * dv;
                }
            }
        }
        let nf = d.n_ff_sh;
        let (mut gate, mut up, mut down) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf], vec![0.0f32; n * n_embd]);
        self.matmat(sh_gate, xn, n, nf, &mut gate);
        self.matmat(sh_up, xn, n, nf, &mut up);
        let lim_sh = l.clamp_sh;
        gate.par_chunks_mut(nf).zip(up.par_chunks(nf)).for_each(|(g, u)| act(g, u, lim_sh));
        self.matmat(sh_down, &gate, n, n_embd, &mut down);
        for (o, dv) in out.iter_mut().zip(&down) {
            *o += dv;
        }
    }
}

#[cfg(test)]
#[path = "glm_next_tests.rs"]
mod tests;
