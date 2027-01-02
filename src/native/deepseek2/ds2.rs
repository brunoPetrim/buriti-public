//! DeepSeek-V2 family (`general.architecture = "deepseek2"`: DeepSeek-V2-Lite, DeepSeek-Coder-V2-Lite) in the own engine.
//! Child module of `model.rs` (it sees the private `Tensor`, `Session`, `Moe`, `matmat`...), like `qwen35.rs` and `gptoss/oss.rs`.
//!
//! What the model is (llama.cpp b12606 `src/models/deepseek2.cpp` read as text, and the `config.json` and GGUF headers of
//! DeepSeek-V2-Lite-Chat and DeepSeek-Coder-V2-Lite-Instruct, see docs/DECISIONS.md):
//! - every layer: `x += attn(rmsnorm(x, attn_norm))`, then `x += ffn(rmsnorm(x, ffn_norm))`;
//! - attention is MLA (`mla.rs`): `q = attn_q x` (or `attn_q_b(rmsnorm(attn_q_a x))` for the models with a query low-rank), per head
//!   `[nope | rope]`; `kv = attn_kv_a_mqa x` = `[latent (kv_lora_rank) | k_pe (rope)]`; the latent goes through `attn_kv_a_norm`; the
//!   `rope` parts of q and k_pe are rotated with YaRN on ADJACENT pairs (llama.cpp rope type NORM for deepseek2); the cache stores
//!   `[latent | k_pe]` only; the output projection is `attn_output` (`n_head * v_head` -> `n_embd`);
//! - the first `leading_dense_block_count` layers have a plain SwiGLU FFN (`ffn_gate/up/down`); the others are MoE: softmax over
//!   all `expert_count` router logits (`ffn_gate_inp`), the top `expert_used_count` (no renormalisation unless
//!   `expert_weights_norm`), times `expert_weights_scale`, SwiGLU experts (`ffn_*_exps`), plus the always-on shared expert
//!   (`ffn_*_shexp`, width `expert_feed_forward_length * expert_shared_count`) added to the routed sum;
//! - output norm, `output.weight` (or the tied embedding).
//!
//! One path for one token and a batch (`forward_ds2` is `forward_batch_ds2` with one token) and every product goes through `matmat`
//! (grouped by expert for the MoE), so "batch == sequential, KV bytes included" is a property of the kernels (D153) and of the fixed
//! order of the attention and the expert sum; the tests check it for several chunkings.
//!
//! Not covered (refused at load with a message): sigmoid gating or a router bias (`exp_probs_b`: DeepSeek-V3 and GLM, the router of agent
//! la1), the multi-token-prediction blocks (ignored), the GPU, 8-bit KV cache, LoRA, embeddings, speculative decoding.

use super::*;
use crate::native::mla::{self, planted, MlaDims, MlaUp};

/// Mistral Small 4 (`mistral4`, experimental): the fused expert tensors, the attention temperature and the test plants of the variant (`m4.rs`).
#[path = "m4.rs"]
pub(super) mod m4;

/// Multi-token-prediction head (DS-5, round a56): loader of the `nextn` block, its forward pass and the draft source of the speculative loop (`mtp.rs`).
#[path = "mtp.rs"]
pub(crate) mod mtp;

/// How the query is produced.
pub(super) enum QProj {
    Plain(Tensor),
    /// `attn_q_a`, `attn_q_a_norm`, `attn_q_b` (models with `q_lora_rank`)
    Lora { a: Tensor, norm: Vec<f32>, b: Tensor },
}

/// The FFN of a layer.
pub(super) enum DsFfn {
    Dense { gate: Tensor, up: Tensor, down: Tensor },
    /// routed experts (`Moe`: router + experts) plus the shared expert
    /// `bias` = the router correction bias (`exp_probs_b.bias`) of the sigmoid router; empty for the V2 softmax router
    Moe { moe: Moe, sh_gate: Tensor, sh_up: Tensor, sh_down: Tensor, bias: Vec<f32> },
}

pub(super) struct DsLayer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) q: QProj,
    pub(super) wkv_a: Tensor,
    pub(super) kv_norm: Vec<f32>,
    pub(super) up: MlaUp,
    pub(super) wo: Tensor,
    pub(super) ffn_norm: Vec<f32>,
    pub(super) ffn: DsFfn,
}

pub(crate) struct Ds2 {
    pub(super) dims: MlaDims,
    pub(super) yarn: crate::native::gptoss::yarn::Yarn,
    pub(super) layers: Vec<DsLayer>,
    /// width of the shared expert
    pub(super) n_ff_sh: usize,
    pub(super) weights_scale: f32,
    /// the router is the DeepSeek-V3 one (sigmoid scores, a correction bias that only decides the selection; `laguna/router.rs`), not the V2 softmax
    pub(super) sigmoid: bool,
    /// attention temperature `(scale, floor)` of `mistral4` (`m4.rs`); `None` for every `deepseek2` file
    pub(super) temp: Option<m4::Temp>,
    /// the multi-token-prediction head (`nextn` block) when the file has one and `BURITI_MTP=1` enables it (`mtp.rs`)
    pub(super) mtp: Option<mtp::Head>,
}

impl Ds2 {
    /// Bytes of the cache one session keeps per position (all layers, f16): the honest figure of the memory plan.
    #[allow(dead_code)]
    pub(crate) fn cache_bytes_per_token(&self) -> usize {
        self.layers.len() * self.dims.cache_dim() * 2
    }
}

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    load_arch(g, repack, "deepseek2")
}

/// The loader of the whole DeepSeek-V2 family; `arch` is the GGUF architecture name whose keys are read ("deepseek2" or "mistral4").
pub(super) fn load_arch(g: Gguf, repack: bool, arch: &str) -> Result<Model, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer_all = g.u64(&key("block_count"))? as usize;
    let n_next = g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    if n_next >= n_layer_all {
        return Err(bad("nextn_predict_layers"));
    }
    // planted defect A56_MTP 7: the nextn block counted as an ordinary layer of the trunk
    let n_layer = if mtp::plant(7) { n_layer_all } else { n_layer_all - n_next };
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_ff = g.u64(&key("feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    let n_head = g.u64(&key("attention.head_count"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let rank = g.u64(&key("attention.kv_lora_rank"))? as usize;
    // head sizes: the MLA keys of newer conversions (`key_length_mla`), else the plain ones (`key_length` = nope + rope)
    let q_head = g.u64(&key("attention.key_length_mla")).or_else(|_| g.u64(&key("attention.key_length")))? as usize;
    let v_head = g.u64(&key("attention.value_length_mla")).or_else(|_| g.u64(&key("attention.value_length")))? as usize;
    let qk_rope = g.u64(&key("rope.dimension_count"))? as usize;
    if n_layer == 0 || n_head == 0 || n_head > 512 || rank == 0 || rank % 8 != 0 || rank > 4096 || qk_rope == 0 || qk_rope % 2 != 0 || qk_rope >= q_head || v_head == 0 || v_head % 8 != 0 || q_head - qk_rope == 0 || (q_head - qk_rope) % 8 != 0 {
        return Err(bad("attention"));
    }
    let qk_nope = q_head - qk_rope;
    let q_lora = g.u64(&key("attention.q_lora_rank")).unwrap_or(0) as usize;
    let n_dense = g.u64(&key("leading_dense_block_count")).unwrap_or(0) as usize;
    if n_dense > n_layer {
        return Err(bad("leading_dense_block_count"));
    }
    let n_expert = g.u64(&key("expert_count")).unwrap_or(0) as usize;
    let n_expert_used = g.u64(&key("expert_used_count")).unwrap_or(0) as usize;
    let n_shared = g.u64(&key("expert_shared_count")).unwrap_or(0) as usize;
    let n_ff_exp = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    if n_dense < n_layer && (n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || n_expert > 4096 || n_ff_exp == 0 || n_shared == 0 || n_shared > 64) {
        return Err(bad("experts"));
    }
    if n_dense > 0 && n_ff == 0 {
        return Err(bad("feed_forward_length"));
    }
    // gating: softmax (DeepSeek-V2) or sigmoid with a correction bias (DeepSeek-V3 recipe, GigaChat 3.1: laguna/router.rs). Expert groups are not implemented.
    let sigmoid = match g.u64(&key("expert_gating_func")) {
        Ok(1) | Err(_) => false,
        Ok(2) => true,
        Ok(x) => return Err(format!("deepseek2.expert_gating_func = {x}: only the softmax and the sigmoid routers are supported by the own engine; use the llama.cpp engine")),
    };
    let sigmoid = sigmoid && !m4::plant(3);
    if sigmoid && g.u64(&key("expert_group_count")).unwrap_or(1) > 1 {
        return Err("deepseek2 with expert groups (expert_group_count > 1) is not supported by the own engine yet; use the llama.cpp engine".into());
    }
    let weights_scale = g.f64(&key("expert_weights_scale")).map(|x| x as f32).unwrap_or(1.0);
    let weights_scale = if weights_scale == 0.0 { 1.0 } else { weights_scale };
    let weights_norm = g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false);
    let weights_norm = weights_norm && !m4::plant(4);
    let n_ff_sh = n_ff_exp * n_shared;

    // YaRN: llama.cpp reads the type, the factor, the original context, the two betas and the log multiplier of the file
    let yarn_type = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) == Some("yarn");
    let factor = g.f64(&key("rope.scaling.factor")).unwrap_or(1.0) as f32;
    let n_ctx_orig = g.u64(&key("rope.scaling.original_context_length")).map(|x| x as usize).unwrap_or(n_ctx_train);
    let (beta_fast, beta_slow) = (g.f64(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f32, g.f64(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f32);
    let log_mul = g.f64(&key("rope.scaling.yarn_log_multiplier")).unwrap_or(0.0) as f32;
    let attn_factor = g.f64(&key("rope.scaling.attn_factor")).unwrap_or(1.0) as f32;
    let (yarn, scale) = mla::yarn_for_deepseek(qk_rope, theta, factor, n_ctx_orig, beta_fast, beta_slow, log_mul, attn_factor, yarn_type, q_head);
    let dims = MlaDims { n_head, qk_nope, qk_rope, v_head, rank, scale };
    let temp = m4::attn_temp(&g, arch, n_ctx_orig)?;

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
    // one block of the stack; `dense` = a plain SwiGLU FFN (the leading layers), else a MoE FFN. A closure so that the nextn block (`mtp.rs`) is read by the same code.
    let load_layer = |i: usize, dense: bool| -> Result<DsLayer, String> {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let q = if q_lora > 0 {
            let (a, b) = (t(&p("attn_q_a.weight"))?, t(&p("attn_q_b.weight"))?);
            let norm = v(&p("attn_q_a_norm.weight"))?;
            if a.cols != n_embd || a.rows != q_lora || b.cols != q_lora || b.rows != n_head * q_head || norm.len() != q_lora {
                return Err(err());
            }
            QProj::Lora { a, norm, b }
        } else {
            let w = t(&p("attn_q.weight"))?;
            if w.cols != n_embd || w.rows != n_head * q_head {
                return Err(err());
            }
            QProj::Plain(w)
        };
        let wkv_a = t(&p("attn_kv_a_mqa.weight"))?;
        let kv_norm = v(&p("attn_kv_a_norm.weight"))?;
        if wkv_a.cols != n_embd || wkv_a.rows != rank + qk_rope || kv_norm.len() != rank {
            return Err(err());
        }
        // the up-projections: one combined tensor (older conversions) or the split pair of newer ones
        let up = if g.tensors.contains_key(&p("attn_kv_b.weight")) {
            let kvb = t(&p("attn_kv_b.weight"))?;
            if kvb.cols != rank || kvb.rows != n_head * (qk_nope + v_head) {
                return Err(err());
            }
            MlaUp::from_combined(&dims, |r, out| deq(&kvb, r, out))
        } else {
            let (kb, vb) = (t(&p("attn_k_b.weight"))?, t(&p("attn_v_b.weight"))?);
            if kb.cols != qk_nope || kb.rows != n_head * rank || vb.cols != rank || vb.rows != n_head * v_head {
                return Err(err());
            }
            MlaUp::from_split(&dims, |r, out| deq(&kb, r, out), |r, out| deq(&vb, r, out))
        };
        let wo = t(&p("attn_output.weight"))?;
        if wo.cols != n_head * v_head || wo.rows != n_embd {
            return Err(err());
        }
        // planted defect 7 (load time): the dense first layer is expected to be a MoE layer, which its tensors cannot satisfy
        let dense = if planted(7) { false } else { dense };
        let ffn = if dense {
            let f = DsFfn::Dense { gate: t(&p("ffn_gate.weight"))?, up: t(&p("ffn_up.weight"))?, down: t(&p("ffn_down.weight"))? };
            if let DsFfn::Dense { gate, up, down } = &f {
                if !(gate.cols == n_embd && gate.rows == n_ff && up.cols == n_embd && up.rows == n_ff && down.cols == n_ff && down.rows == n_embd) {
                    return Err(err());
                }
            }
            f
        } else {
            let has_bias = g.tensors.contains_key(&p("exp_probs_b.bias")) || g.tensors.contains_key(&p("ffn_exp_probs_b.bias"));
            if has_bias != sigmoid {
                return Err("this model's router bias and its gating function do not match (the sigmoid router needs the correction bias, the softmax one has none); use the llama.cpp engine".into());
            }
            let bias: Vec<f32> = if sigmoid { v(&p("exp_probs_b.bias"))? } else { Vec::new() };
            if sigmoid && bias.len() != n_expert {
                return Err(err());
            }
            let gate_inp = v(&p("ffn_gate_inp.weight"))?;
            let experts: Vec<Expert> = if g.tensors.contains_key(&p("ffn_gate_up_exps.weight")) {
                // mistral4: gate and up of every expert in ONE tensor (`m4.rs`)
                if gate_inp.len() != n_expert * n_embd {
                    return Err(format!("unexpected expert shapes in layer {i}"));
                }
                m4::fused_experts(&g, &p("ffn_gate_up_exps.weight"), &p("ffn_down_exps.weight"), n_embd, n_ff_exp, n_expert).map_err(|e| format!("{e} in layer {i}"))?
            } else {
                let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
                if gate_inp.len() != n_expert * n_embd
                    || gate.cols != n_embd || gate.rows != n_expert * n_ff_exp
                    || up.cols != n_embd || up.rows != n_expert * n_ff_exp
                    || down.cols != n_ff_exp || down.rows != n_expert * n_embd
                {
                    return Err(format!("unexpected expert shapes in layer {i}"));
                }
                (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect()
            };
            let (sh_gate, sh_up, sh_down) = (t(&p("ffn_gate_shexp.weight"))?, t(&p("ffn_up_shexp.weight"))?, t(&p("ffn_down_shexp.weight"))?);
            if sh_gate.cols != n_embd || sh_gate.rows != n_ff_sh || sh_up.cols != n_embd || sh_up.rows != n_ff_sh || sh_down.cols != n_ff_sh || sh_down.rows != n_embd {
                return Err(format!("unexpected shared-expert shapes in layer {i}"));
            }
            DsFfn::Moe { moe: Moe { gate_inp, experts, oss: None }, sh_gate, sh_up, sh_down, bias }
        };
        let l = DsLayer { attn_norm: v(&p("attn_norm.weight"))?, q, wkv_a, kv_norm, up, wo, ffn_norm: v(&p("ffn_norm.weight"))?, ffn };
        if l.attn_norm.len() != n_embd || l.ffn_norm.len() != n_embd {
            return Err(err());
        }
        Ok(l)
    };
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        layers.push(load_layer(i, i < n_dense)?);
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }
    // the multi-token-prediction block that follows the trunk (not repacked: it stays in the mapping; a few percent of the file)
    let moe_ok = n_expert > 0 && n_expert_used > 0 && n_expert_used <= n_expert && n_expert <= 4096 && n_ff_exp > 0 && n_shared > 0 && n_shared <= 64;
    let mtp_head = mtp::load_head(&g, arch, n_layer, n_embd, n_vocab, moe_ok, &load_layer)?;

    // the same repacking as the other families: layer matrices only, never the embedding or the output. A file larger than half the
    // RAM stays in the mapping (D90), which the caller already decided (`repack` is false then).
    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = vec![&mut l.wkv_a, &mut l.wo];
            match &mut l.q {
                QProj::Plain(w) => ts.push(w),
                QProj::Lora { a, b, .. } => ts.extend([a, b]),
            }
            match &mut l.ffn {
                DsFfn::Dense { gate, up, down } => ts.extend([gate, up, down]),
                DsFfn::Moe { moe, sh_gate, sh_up, sh_down, .. } => {
                    ts.extend([sh_gate, sh_up, sh_down]);
                    for e in moe.experts.iter_mut() {
                        ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
                    }
                }
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let ds2 = Ds2 { dims, yarn, layers, n_ff_sh, weights_scale, sigmoid, temp, mtp: mtp_head };
    // `Config` follows the plain-attention fields where another part of the engine reads them: `n_kv` 1 and `head_dim` = the query width
    // keep the generic memory plans from believing in a per-head cache; the real cache is described by `Ds2`
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv: 1, head_dim: q_head, eps, n_ctx_train, n_vocab, rope_norm: true, embed_scale: 1.0, gelu: false, window: 0, n_rot: qk_rope, rope_mscale: 1.0, n_expert, n_expert_used, moe_norm: weights_norm, att_scale: scale, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq: Vec::new(),
        inv_freq_local: Vec::new(),
        inv_freq_long: Vec::new(),
        n_ctx_orig,
        sc2: None,
        q35: None,
        mrope: None,
        lora: None,
        oss: None,
        ds2: Some(ds2),
        lag: None,
        g4: None,
        attn_temp: None,
        q4x: None,
        glm: None,
        bl3: None,
        ink: None,
        ds41: None,
        nh: None,
        nc: None,
        qk: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
        kv_q4: std::sync::atomic::AtomicBool::new(false),
    })
}

impl Model {
    /// One token at `pos`: the batch path with a batch of one.
    pub(super) fn forward_ds2(&self, d: &Ds2, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_ds2(d, s, &[token], pos, want_logits)
    }

    /// MoE of a DeepSeek-V2 layer for `n` tokens: the routed experts grouped by expert (one `matmat` per expert and projection), the
    /// weighted sum in expert-index order, then the shared expert added. `out` = the FFN output (not yet added to the residual).
    fn moe_batch_ds2(&self, d: &Ds2, moe: &Moe, bias: &[f32], sh: [&Tensor; 3], xn: &[f32], n: usize, out: &mut [f32], li: usize) {
        let c = &self.cfg;
        let (n_embd, n_ff_exp) = (c.n_embd, moe.experts[0].gate.rows);
        let norm = if planted(8) { !c.moe_norm } else { c.moe_norm };
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        for i in 0..n {
            let logits = moe_logits(&moe.gate_inp, &xn[i * n_embd..(i + 1) * n_embd]);
            // the sigmoid router applies the scale itself (router::route); the V2 softmax path scales here
            let picks = if d.sigmoid {
                crate::native::laguna::router::route(&logits, Some(bias), &crate::native::laguna::router::Route { k: c.n_expert_used, norm, scale: d.weights_scale })
            } else {
                moe_select(&logits, c.n_expert_used, norm)
            };
            for (e, w) in picks {
                users[e].push((i, if d.sigmoid { w } else { w * d.weights_scale }));
            }
        }
        if crate::native::expert_load::enabled() {
            crate::native::expert_load::record_batch(li, n, c.n_expert, &users); // DS-6: read only
        }
        self.moe_hint_users(&moe.experts, &users);
        out.fill(0.0);
        for (e, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let m = list.len();
            let x = self.moe_expert(&moe.experts[e]);
            let h: Vec<f32> = list.iter().flat_map(|&(i, _)| xn[i * n_embd..(i + 1) * n_embd].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * n_ff_exp], vec![0.0f32; m * n_ff_exp], vec![0.0f32; m * n_embd]);
            self.matmat(&x.gate, &h, m, n_ff_exp, &mut gate);
            self.matmat(&x.up, &h, m, n_ff_exp, &mut up);
            gate.par_chunks_mut(n_ff_exp).zip(up.par_chunks(n_ff_exp)).for_each(|(g, u)| silu_mul(g, u));
            self.matmat(&x.down, &gate, m, n_embd, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, dv) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * dv;
                }
            }
        }
        // the shared expert: a dense SwiGLU of width n_ff_exp * n_shared on every token (planted defect 6: dropped)
        if !planted(6) {
            let nf = d.n_ff_sh;
            let (mut gate, mut up, mut down) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf], vec![0.0f32; n * n_embd]);
            self.matmat(sh[0], xn, n, nf, &mut gate);
            self.matmat(sh[1], xn, n, nf, &mut up);
            gate.par_chunks_mut(nf).zip(up.par_chunks(nf)).for_each(|(g, u)| silu_mul(g, u));
            self.matmat(sh[2], &gate, n, n_embd, &mut down);
            for (o, dv) in out.iter_mut().zip(&down) {
                *o += dv;
            }
        }
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_ds2(&self, d: &Ds2, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let dm = &d.dims;
        let (n_embd, nh, qh, cd) = (c.n_embd, dm.n_head, dm.q_head(), dm.cache_dim());
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "deepseek2: position or token out of range");

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * nh * qh];
        let mut kv = vec![0.0f32; n * cd];
        let mut att = vec![0.0f32; n * dm.out_dim()];
        let mut tmp = vec![0.0f32; n * n_embd];

        // sin/cos of every rotary pair at every position of the batch, once for all layers
        let half = dm.qk_rope / 2;
        let mut cs = vec![(0f32, 0f32); n * half];
        for i in 0..n {
            let (cos, sin) = d.yarn.cos_sin(start + i);
            for j in 0..half {
                cs[i * half + j] = (sin[j], cos[j]);
            }
        }
        // planted defect 5: NeoX pairs (i, i + half) instead of adjacent pairs (2i, 2i + 1)
        let adjacent = !planted(5);

        for (li, l) in d.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            match &l.q {
                QProj::Plain(w) => self.matmat(w, &xn, n, w.rows, &mut q),
                QProj::Lora { a, norm, b } => {
                    let ql = a.rows;
                    let mut qa = vec![0.0f32; n * ql];
                    self.matmat(a, &xn, n, ql, &mut qa);
                    let mut qn = vec![0.0f32; n * ql];
                    for i in 0..n {
                        rmsnorm(&mut qn[i * ql..(i + 1) * ql], &qa[i * ql..(i + 1) * ql], norm, c.eps);
                    }
                    self.matmat(b, &qn, n, b.rows, &mut q);
                }
            }
            self.matmat(&l.wkv_a, &xn, n, cd, &mut kv);
            for i in 0..n {
                let pos = start + i;
                let cs_i = &cs[i * half..(i + 1) * half];
                mla::cache_row(dm, &kv[i * cd..(i + 1) * cd], &l.kv_norm, c.eps, |pe| rope_cs(pe, cs_i, adjacent), rmsnorm, &mut s.k[li][pos * cd..(pos + 1) * cd]);
                if !planted(10) {
                    for h in 0..nh {
                        rope_cs(&mut q[(i * nh + h) * qh + dm.qk_nope..(i * nh + h + 1) * qh], cs_i, adjacent);
                    }
                }
                m4::scale_q(&mut q[i * nh * qh..(i + 1) * nh * qh], d.temp, pos);
            }
            // planted defect 11 exists only for a batch of more than one token: the equality test must see it
            let dims_i = if planted(11) && n > 1 { MlaDims { scale: dm.scale * 1.01, ..*dm } } else { *dm };
            let cache = mla::cache_to_f32(&s.k[li], start + n, cd);
            let t_att = std::time::Instant::now();
            mla::attend(&dims_i, &l.up, &q, &cache, start, n, &mut att);
            PH_NS[1].fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.matmat(&l.wo, &att, n, n_embd, &mut tmp);
            for (a, b) in x.iter_mut().zip(&tmp) {
                *a += b;
            }

            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            match &l.ffn {
                DsFfn::Dense { gate: wg, up: wu, down: wd } => {
                    let nf = wg.rows;
                    let (mut gate, mut up) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf]);
                    self.matmat(wg, &xn, n, nf, &mut gate);
                    self.matmat(wu, &xn, n, nf, &mut up);
                    gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| silu_mul(gc, uc));
                    self.matmat(wd, &gate, n, n_embd, &mut tmp);
                }
                DsFfn::Moe { moe, sh_gate, sh_up, sh_down, bias } => self.moe_batch_ds2(d, moe, bias, [sh_gate, sh_up, sh_down], &xn, n, &mut tmp, li),
            }
            for (a, b) in x.iter_mut().zip(&tmp) {
                *a += b;
            }
        }

        // DS-5: the speculative pass (`ds2_spec_rows`) collects the normalised final row of every token of the batch; inert otherwise
        mtp::sink_rows(&x, n, n_embd, &self.out_norm, c.eps);
        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}
