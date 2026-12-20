//! GLM-5.3 (`general.architecture = "glm-dsa"`, 753B) in the own engine: loader and forward pass. Child module of `model.rs` (it sees the
//! private `Tensor`, `Session`, `Moe`, `matmat`...), like `qwen35.rs`. Phase 2 of agent gl2, written against the `mla.rs` API with the
//! same shape as gl1's `deepseek2/ds2.rs` (the seam: `Model.glm`, `Session.gidx`, the `new_session_kv` sizing and the three dispatch
//! points are the same kind of edit as gl1's `ds2` ones; the lead merges them).
//!
//! The model (llama.cpp b12606 `glm-dsa.cpp`, read as text): every block `x += attn(rmsnorm(x))`, `x += ffn(rmsnorm(x))`;
//! - attention = MLA with a query low-rank (`attn_q_a`, `attn_q_a_norm`, `attn_q_b`), `attn_kv_a_mqa`, `attn_kv_a_norm`, the split `attn_k_b` /
//!   `attn_v_b`, RoPE of type NORM (adjacent pairs) on the 64 rotary dims, scale `1/sqrt(key_length_mla)` (no YaRN in the file);
//! - "full" indexer layers (see `glm::indexer_is_full`) score the cached indexer keys and keep the best `top_k` positions
//!   (`glm/dsa.rs`); the other layers reuse the selection of the previous full layer. The indexer keys (128 values per position and full
//!   layer, f32, after the LayerNorm and the RoPE) live in `Session.gidx`;
//! - the first `leading_dense_block_count` FFNs are dense SwiGLU; the others are sigmoid-routed MoE (`laguna/router.rs`: bias only for the
//!   selection, normalised, scaled) plus one shared expert added unscaled;
//! - the NextN/MTP block (the last of `block_count`) is not used.
//!
//! One path for a token and a batch (`forward_glm` is `forward_batch_glm` with one token); every product goes through `matmat`, the
//! attention and the expert sum are in a fixed order, so batch == token by token (tested).

use super::*;
use crate::native::{
    glm::{self, dsa},
    laguna::router::{self, Route},
    mla::{self, MlaDims, MlaUp},
};

pub(super) struct Idx {
    pub(super) q_b: Tensor,
    pub(super) k: Tensor,
    pub(super) k_norm: Vec<f32>,
    pub(super) k_norm_b: Vec<f32>,
    pub(super) proj: Tensor,
}

pub(super) enum GFfn {
    Dense { gate: Tensor, up: Tensor, down: Tensor },
    Moe { gate_inp: Vec<f32>, bias: Vec<f32>, experts: Vec<Expert>, sh_gate: Tensor, sh_up: Tensor, sh_down: Tensor },
}

pub(super) struct GLayer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) q_a: Tensor,
    pub(super) q_a_norm: Vec<f32>,
    pub(super) q_b: Tensor,
    pub(super) wkv_a: Tensor,
    pub(super) kv_norm: Vec<f32>,
    pub(super) up: MlaUp,
    pub(super) wo: Tensor,
    pub(super) ffn_norm: Vec<f32>,
    /// `Some` on the "full" indexer layers
    pub(super) idx: Option<Idx>,
    pub(super) ffn: GFfn,
}

pub(crate) struct GlmDsa {
    pub(super) dims: MlaDims,
    pub(super) yarn: crate::native::gptoss::yarn::Yarn,
    pub(super) layers: Vec<GLayer>,
    pub(super) n_ff_sh: usize,
    pub(super) route: Route,
    pub(super) idx_heads: usize,
    pub(super) idx_dim: usize,
    pub(super) top_k: usize,
    /// epsilon of the indexer-key LayerNorm (llama.cpp leaves it unset for glm-dsa; the reference model uses 1e-6)
    pub(super) ln_eps: f32,
    /// `Some` for a `glm5-next` (GLM-5.3-Flash) model: then `layers` is empty and `forward*` go to `glm_next.rs` (agent gl3)
    pub(super) next: Option<Box<super::glm_next::GlmNext>>,
}

impl GlmDsa {
    /// Bytes per position of the MLA cache (f16, every layer) plus the indexer keys (f32, full layers only).
    #[allow(dead_code)]
    /// does layer `i` keep an MLA cache? (every layer of `glm-dsa`; only the MLA layers of `glm5-next`)
    pub(super) fn has_kv(&self, i: usize) -> bool {
        self.next.as_ref().is_none_or(|n| n.has_kv(i))
    }

    pub(crate) fn cache_bytes_per_token(&self) -> usize {
        self.layers.len() * self.dims.cache_dim() * 2 + self.layers.iter().filter(|l| l.idx.is_some()).count() * self.idx_dim * 4
    }
}

/// `x -> (x - mean) / sqrt(var + eps) * w + b` (ggml_norm with a weight and a bias).
pub(super) fn layernorm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * inv * w[i] + if glm::planted(53) { 0.0 } else { b[i] };
    }
}

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let arch = "glm-dsa";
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
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let rank = g.u64(&key("attention.kv_lora_rank"))? as usize;
    let q_head = g.u64(&key("attention.key_length_mla"))? as usize;
    let v_head = g.u64(&key("attention.value_length_mla"))? as usize;
    let qk_rope = g.u64(&key("rope.dimension_count"))? as usize;
    let q_lora = g.u64(&key("attention.q_lora_rank"))? as usize;
    if n_layer == 0 || n_head == 0 || n_head > 512 || rank == 0 || rank % 8 != 0 || rank > 4096 || qk_rope == 0 || qk_rope % 2 != 0 || qk_rope >= q_head || v_head == 0 || v_head % 8 != 0 || (q_head - qk_rope) % 8 != 0 || q_lora == 0 {
        return Err(bad("attention"));
    }
    let qk_nope = q_head - qk_rope;
    let n_dense = g.u64(&key("leading_dense_block_count")).unwrap_or(0) as usize;
    if n_dense > n_layer || (n_dense > 0 && n_ff == 0) {
        return Err(bad("leading_dense_block_count"));
    }
    let n_expert = g.u64(&key("expert_count")).unwrap_or(0) as usize;
    let n_expert_used = g.u64(&key("expert_used_count")).unwrap_or(0) as usize;
    let n_shared = g.u64(&key("expert_shared_count")).unwrap_or(0) as usize;
    let n_ff_exp = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    if n_dense < n_layer && (n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || n_expert > 4096 || n_ff_exp == 0 || n_shared == 0 || n_shared > 64) {
        return Err(bad("experts"));
    }
    // the router is sigmoid in every released GLM-5 file (key absent or 2); anything else is refused
    match g.u64(&key("expert_gating_func")) {
        Ok(2) | Err(_) => {}
        Ok(x) => return Err(format!("glm-dsa.expert_gating_func = {x}: only the sigmoid router is supported by the own engine; use the llama.cpp engine")),
    }
    let scale = g.f64(&key("expert_weights_scale")).map(|x| x as f32).unwrap_or(1.0);
    let norm = g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false);
    let n_ff_sh = n_ff_exp * n_shared;
    let idx_heads = g.u64(&key("attention.indexer.head_count"))? as usize;
    let idx_dim = g.u64(&key("attention.indexer.key_length"))? as usize;
    let top_k = g.u64(&key("attention.indexer.top_k"))? as usize;
    if idx_heads == 0 || idx_heads > 256 || idx_dim < qk_rope || idx_dim % 8 != 0 || top_k == 0 {
        return Err(bad("indexer"));
    }
    // which layers own an indexer: the file's array, else llama.cpp's defaults
    let types: Option<Vec<u32>> = g.meta.get(&key("attention.indexer.types")).and_then(Value::as_arr).map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1) as u32).collect());
    let full: Vec<bool> = (0..n_layer).map(|il| glm::indexer_is_full(il, types.as_deref(), n_ctx_train as u64)).collect();
    if !full[0] {
        return Err(bad("the first layer must have its own indexer"));
    }
    // no YaRN in the GLM-5 files: plain RoPE and `scale = 1 / sqrt(q_head)`; a file that asks for YaRN goes through the same helper as deepseek2
    let yarn_type = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) == Some("yarn");
    let factor = g.f64(&key("rope.scaling.factor")).unwrap_or(1.0) as f32;
    let n_ctx_orig = g.u64(&key("rope.scaling.original_context_length")).map(|x| x as usize).unwrap_or(n_ctx_train);
    let (beta_fast, beta_slow) = (g.f64(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f32, g.f64(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f32);
    let log_mul = g.f64(&key("rope.scaling.yarn_log_multiplier")).unwrap_or(0.0) as f32;
    let attn_factor = g.f64(&key("rope.scaling.attn_factor")).unwrap_or(1.0) as f32;
    let (yarn, att_scale) = mla::yarn_for_deepseek(qk_rope, theta, factor, n_ctx_orig, beta_fast, beta_slow, log_mul, attn_factor, yarn_type, q_head);
    let dims = MlaDims { n_head, qk_nope, qk_rope, v_head, rank, scale: att_scale };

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
        let (q_a, q_b) = (t(&p("attn_q_a.weight"))?, t(&p("attn_q_b.weight"))?);
        let q_a_norm = v(&p("attn_q_a_norm.weight"))?;
        if q_a.cols != n_embd || q_a.rows != q_lora || q_b.cols != q_lora || q_b.rows != n_head * q_head || q_a_norm.len() != q_lora {
            return Err(err());
        }
        let wkv_a = t(&p("attn_kv_a_mqa.weight"))?;
        let kv_norm = v(&p("attn_kv_a_norm.weight"))?;
        if wkv_a.cols != n_embd || wkv_a.rows != rank + qk_rope || kv_norm.len() != rank {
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
        let idx = if full[i] {
            let ix = Idx { q_b: t(&p("indexer.attn_q_b.weight"))?, k: t(&p("indexer.attn_k.weight"))?, k_norm: v(&p("indexer.k_norm.weight"))?, k_norm_b: v(&p("indexer.k_norm.bias"))?, proj: t(&p("indexer.proj.weight"))? };
            if ix.q_b.cols != q_lora || ix.q_b.rows != idx_heads * idx_dim || ix.k.cols != n_embd || ix.k.rows != idx_dim || ix.k_norm.len() != idx_dim || ix.k_norm_b.len() != idx_dim || ix.proj.cols != n_embd || ix.proj.rows != idx_heads {
                return Err(err());
            }
            Some(ix)
        } else {
            None
        };
        let ffn = if i < n_dense {
            let (gate, up, down) = (t(&p("ffn_gate.weight"))?, t(&p("ffn_up.weight"))?, t(&p("ffn_down.weight"))?);
            if !(gate.cols == n_embd && gate.rows == n_ff && up.cols == n_embd && up.rows == n_ff && down.cols == n_ff && down.rows == n_embd) {
                return Err(err());
            }
            GFfn::Dense { gate, up, down }
        } else {
            let gate_inp = v(&p("ffn_gate_inp.weight"))?;
            let bias = v(&p("exp_probs_b.bias"))?;
            let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
            if gate_inp.len() != n_expert * n_embd || bias.len() != n_expert || gate.cols != n_embd || gate.rows != n_expert * n_ff_exp || up.cols != n_embd || up.rows != n_expert * n_ff_exp || down.cols != n_ff_exp || down.rows != n_expert * n_embd {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            let (sh_gate, sh_up, sh_down) = (t(&p("ffn_gate_shexp.weight"))?, t(&p("ffn_up_shexp.weight"))?, t(&p("ffn_down_shexp.weight"))?);
            if sh_gate.cols != n_embd || sh_gate.rows != n_ff_sh || sh_up.cols != n_embd || sh_up.rows != n_ff_sh || sh_down.cols != n_ff_sh || sh_down.rows != n_embd {
                return Err(format!("unexpected shared-expert shapes in layer {i}"));
            }
            GFfn::Moe { gate_inp, bias, experts, sh_gate, sh_up, sh_down }
        };
        let l = GLayer { attn_norm: v(&p("attn_norm.weight"))?, q_a, q_a_norm, q_b, wkv_a, kv_norm, up, wo, ffn_norm: v(&p("ffn_norm.weight"))?, idx, ffn };
        if l.attn_norm.len() != n_embd || l.ffn_norm.len() != n_embd {
            return Err(err());
        }
        layers.push(l);
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    if repack {
        let mut released: Vec<(usize, usize)> = Vec::new();
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = vec![&mut l.wkv_a, &mut l.wo, &mut l.q_a, &mut l.q_b];
            if let Some(ix) = &mut l.idx {
                ts.extend([&mut ix.q_b, &mut ix.k, &mut ix.proj]);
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
    let glm = GlmDsa { dims, yarn, layers, n_ff_sh, route, idx_heads, idx_dim, top_k, ln_eps: 1e-6, next: None };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv: 1, head_dim: q_head, eps, n_ctx_train, n_vocab, rope_norm: true, embed_scale: 1.0, gelu: false, window: 0, n_rot: qk_rope, rope_mscale: 1.0, n_expert, n_expert_used, moe_norm: norm, att_scale, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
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

impl Model {
    pub(super) fn forward_glm(&self, d: &GlmDsa, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_glm(d, s, &[token], pos, want_logits)
    }

    /// The routed experts grouped by expert (one `matmat` per expert and projection), summed in expert-index order, then the shared
    /// expert added unscaled. `out` = the FFN output.
    fn moe_batch_glm(&self, d: &GlmDsa, f: &GFfn, xn: &[f32], n: usize, out: &mut [f32]) {
        let GFfn::Moe { gate_inp, bias, experts, sh_gate, sh_up, sh_down } = f else { unreachable!("moe_batch_glm on a dense layer") };
        let n_embd = self.cfg.n_embd;
        let n_ff_exp = experts[0].gate.rows;
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); experts.len()];
        for i in 0..n {
            let logits = moe_logits(gate_inp, &xn[i * n_embd..(i + 1) * n_embd]);
            for (e, w) in router::route(&logits, Some(bias), &d.route) {
                users[e].push((i, w));
            }
        }
        out.fill(0.0);
        self.moe_hint_users(experts, &users);
        for (e, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let m = list.len();
            let x = self.moe_expert(&experts[e]);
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
        let nf = d.n_ff_sh;
        let (mut gate, mut up, mut down) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf], vec![0.0f32; n * n_embd]);
        self.matmat(sh_gate, xn, n, nf, &mut gate);
        self.matmat(sh_up, xn, n, nf, &mut up);
        gate.par_chunks_mut(nf).zip(up.par_chunks(nf)).for_each(|(g, u)| silu_mul(g, u));
        self.matmat(sh_down, &gate, n, n_embd, &mut down);
        for (o, dv) in out.iter_mut().zip(&down) {
            *o += dv;
        }
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_glm(&self, d: &GlmDsa, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        if let Some(nx) = &d.next {
            return self.forward_batch_gln(d, nx, s, tokens, start, want_logits);
        }
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let dm = &d.dims;
        let (n_embd, nh, qh, cd) = (c.n_embd, dm.n_head, dm.q_head(), dm.cache_dim());
        let (ih, id) = (d.idx_heads, d.idx_dim);
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "glm-dsa: position or token out of range");

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * nh * qh];
        let mut kv = vec![0.0f32; n * cd];
        let mut att = vec![0.0f32; n * dm.out_dim()];
        let mut tmp = vec![0.0f32; n * n_embd];
        let half = dm.qk_rope / 2;
        let mut cs = vec![(0f32, 0f32); n * half];
        for i in 0..n {
            let (cos, sin) = d.yarn.cos_sin(start + i);
            for j in 0..half {
                cs[i * half + j] = (sin[j], cos[j]);
            }
        }
        let mut sel: Vec<Vec<usize>> = Vec::new();

        for (li, l) in d.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            let ql = l.q_a.rows;
            let mut qa = vec![0.0f32; n * ql];
            self.matmat(&l.q_a, &xn, n, ql, &mut qa);
            let mut qn = vec![0.0f32; n * ql];
            for i in 0..n {
                rmsnorm(&mut qn[i * ql..(i + 1) * ql], &qa[i * ql..(i + 1) * ql], &l.q_a_norm, c.eps);
            }
            self.matmat(&l.q_b, &qn, n, l.q_b.rows, &mut q);
            self.matmat(&l.wkv_a, &xn, n, cd, &mut kv);
            for i in 0..n {
                let pos = start + i;
                let cs_i = &cs[i * half..(i + 1) * half];
                mla::cache_row(dm, &kv[i * cd..(i + 1) * cd], &l.kv_norm, c.eps, |pe| rope_cs(pe, cs_i, true), rmsnorm, &mut s.k[li][pos * cd..(pos + 1) * cd]);
                for h in 0..nh {
                    rope_cs(&mut q[(i * nh + h) * qh + dm.qk_nope..(i * nh + h + 1) * qh], cs_i, true);
                }
            }
            if let Some(ix) = &l.idx {
                let mut iq = vec![0.0f32; n * ih * id];
                self.matmat(&ix.q_b, &qn, n, ih * id, &mut iq);
                let mut ik = vec![0.0f32; n * id];
                self.matmat(&ix.k, &xn, n, id, &mut ik);
                let mut iw = vec![0.0f32; n * ih];
                self.matmat(&ix.proj, &xn, n, ih, &mut iw);
                sel.clear();
                for i in 0..n {
                    let pos = start + i;
                    let cs_i = &cs[i * half..(i + 1) * half];
                    // the rotary part is the FIRST `qk_rope` values of each 128-wide indexer head ([rope | nope]); planted 52 rotates the last ones
                    let rope_at = |_: usize| if glm::planted(52) { id - dm.qk_rope } else { 0 };
                    let row = &mut ik[i * id..(i + 1) * id];
                    layernorm(row, &ix.k_norm, &ix.k_norm_b, d.ln_eps);
                    let o = rope_at(0);
                    rope_cs(&mut row[o..o + dm.qk_rope], cs_i, true);
                    s.gidx[li][pos * id..(pos + 1) * id].copy_from_slice(row);
                    for h in 0..ih {
                        let o = (i * ih + h) * id + rope_at(0);
                        rope_cs(&mut iq[o..o + dm.qk_rope], cs_i, true);
                    }
                }
                for i in 0..n {
                    let pos = start + i;
                    let top_k = if glm::planted(54) { d.top_k + 1 } else { d.top_k };
                    sel.push(dsa::dsa_select(ih, id, top_k, &iq[i * ih * id..(i + 1) * ih * id], &iw[i * ih..(i + 1) * ih], &s.gidx[li], pos + 1));
                }
            }
            // planted 50: a shared layer selects everything instead of reusing the previous selection
            if glm::planted(50) && l.idx.is_none() {
                sel = (0..n).map(|i| (0..start + i + 1).collect()).collect();
            }
            assert_eq!(sel.len(), n, "glm-dsa: a shared indexer layer needs a selection from a full layer before it");
            let cache = mla::cache_to_f32(&s.k[li], start + n, cd);
            dsa::attend_selected(dm, &l.up, &q, &cache, start, n, &sel, &mut att);
            self.matmat(&l.wo, &att, n, n_embd, &mut tmp);
            for (a, b) in x.iter_mut().zip(&tmp) {
                *a += b;
            }

            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            match &l.ffn {
                GFfn::Dense { gate: wg, up: wu, down: wd } => {
                    let nf = wg.rows;
                    let (mut gate, mut up) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf]);
                    self.matmat(wg, &xn, n, nf, &mut gate);
                    self.matmat(wu, &xn, n, nf, &mut up);
                    gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| silu_mul(gc, uc));
                    self.matmat(wd, &gate, n, n_embd, &mut tmp);
                }
                f @ GFfn::Moe { .. } => self.moe_batch_glm(d, f, &xn, n, &mut tmp),
            }
            for (a, b) in x.iter_mut().zip(&tmp) {
                *a += b;
            }
        }

        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

#[cfg(test)]
#[path = "glm_dsa_tests.rs"]
mod tests;
