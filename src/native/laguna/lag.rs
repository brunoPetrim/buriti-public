//! Laguna (Poolside; `general.architecture = "laguna"`: Laguna S 2.1 118B-A8B, XS 2.1 33B-A3B, M.1) in the own engine.
//! A child module of `model.rs` (it uses the private `Tensor`, `Moe`, `Session`, `matvec`, `matmat`...), like `qwen35.rs` and
//! `gptoss/oss.rs`; `Model::forward*` come here when `lag` exists.
//!
//! What the model is, read from llama.cpp b12606 `src/models/laguna.cpp` and `llama-model.cpp` (text, MIT) and from the GGUF
//! header of Laguna XS 2.1 (IQ1_S file by mradermacher) and of S 2.1 (Unsloth UD-Q4_K_M):
//! - per layer `x += attn(rmsnorm(x, attn_norm))`, then `x += ffn(rmsnorm(x, ffn_norm))`; no post norms, no embedding scale,
//!   untied output, vocabulary 100352;
//! - attention: `n_head(il)` query heads that depend on the layer (48 on the full layers and 64 on the sliding ones in XS, 48 and
//!   72 in S), 8 KV heads, head dimension 128, no biases. `q`, `k`, `v` are projected from the normed input; RMSNorm over each
//!   head (`attn_q_norm`, `attn_k_norm`, weight of `head_dim` values); NeoX RoPE; scale `1/sqrt(head_dim)`; **a softplus output
//!   gate**: `gate = attn_gate . normed_input` (one scalar per head: `n_head(il)` rows; a file with `n_head * head_dim` rows has a
//!   gate per element, the M.1 layout), the attention output of head `h` is multiplied by `softplus(gate[h])` BEFORE `attn_output`;
//! - layer types: layer `il` is FULL attention when `il % 4 == 0` and sliding-window (`attention.sliding_window` = 512 positions,
//!   the current one included) otherwise (`load_swa_pattern(4, dense_first = true)`), unless the file carries an array
//!   `attention.sliding_window_pattern`; without a sliding window all layers are full;
//! - two RoPE settings: full layers use YaRN (base `rope.freq_base` 500000, `rope.dimension_count` 64 of the 128 dimensions of the
//!   head, factor 32 over 8192, `yarn_beta_fast` and `yarn_beta_slow` of the file, magnitude factor `1 + 0.1 ln 32`, the file's
//!   `yarn_attn_factor` is overwritten by llama.cpp's own computation), sliding layers plain RoPE (base `rope.freq_base_swa`
//!   10000, `rope.dimension_count_swa` = 128 = the whole head, no YaRN);
//! - FFN: the first `leading_dense_block_count` layers (1) are a SwiGLU of `feed_forward_length`; the others are a mixture of
//!   `expert_count` (256) experts of `expert_feed_forward_length` (1024 in S, 512 in XS), `expert_used_count` (10 and 8) per token,
//!   chosen by the sigmoid router with a correction bias (`router.rs`), PLUS one always-on shared SwiGLU expert of
//!   `expert_shared_feed_forward_length` whose output is added to the routed sum.
//!
//! One path for one token and for a batch: `forward_core` takes any number of tokens; one token uses `matvec`, a batch `matmat`
//! (equal by the kernels, D153), experts are grouped for a batch and summed in expert-index order in both, so the batch is
//! bit-identical to the token-by-token run, KV bytes included (tested).
//!
//! KV cache: every layer keeps the whole context in f16 (a sliding layer only READS its last `window` positions). A ring buffer for
//! the 3/4 sliding layers would cut the cache at long contexts (S 2.1 at 262144: 36 of 48 layers); not done (like gpt-oss), see the
//! decision draft. No 8-bit cache, no GPU, no embeddings, no LoRA, no speculative decoding for this architecture.

use super::*;
use crate::native::gptoss::yarn::Yarn;
use crate::native::laguna::planted;
use crate::native::laguna::router::{route, Route};

/// FFN of a layer.
pub(super) enum LagFfn {
    Dense { w_gate: Tensor, w_up: Tensor, w_down: Tensor },
    Moe(LagMoe),
}

pub(super) struct LagMoe {
    /// router (`gate_inp`) and the routed experts, in the engine's usual layout
    moe: Moe,
    /// `exp_probs_b.bias`: the selection bias, one value per expert
    bias: Vec<f32>,
    sh_gate: Tensor,
    sh_up: Tensor,
    sh_down: Tensor,
}

pub(super) struct LagLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    /// `attn_gate`: `n_head` rows (per head) or `n_head * head_dim` rows (per element)
    wg: Tensor,
    /// RMSNorm of each query and key head; empty = the model has none (MiniCPM5 MoE)
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// query heads of this layer
    n_head: usize,
    /// sliding-window layer?
    swa: bool,
    ffn: LagFfn,
}

pub(super) struct Lag {
    layers: Vec<LagLayer>,
    /// the output gate is a sigmoid (MiniCPM5 MoE, `mc5.rs`) instead of a softplus (Laguna)
    gate_sigmoid: bool,
    /// RoPE of the full layers (YaRN) and of the sliding ones (plain)
    yarn_full: Yarn,
    yarn_swa: Yarn,
    route: Route,
    /// routed expert width, shared expert width, dense FFN width
    n_ff_exp: usize,
    n_ff_sh: usize,
    n_ff_dense: usize,
    /// the widest layer (scratch sizes)
    max_head: usize,
}

impl Lag {
    /// The name of the model family in the messages.
    pub(super) fn family(&self) -> &'static str {
        if self.gate_sigmoid {
            "MiniCPM5 MoE"
        } else {
            "Laguna"
        }
    }
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The values of an array (`head_count`, `feed_forward_length`...) or one scalar repeated `n` times.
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

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let arch = "laguna";
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer = g.u64(&key("block_count"))? as usize;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_ff_dense = g.u64(&key("feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    let heads = per_layer(&g, &key("attention.head_count"), n_layer)?;
    let kvs = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    let n_kv = kvs[0];
    if n_layer == 0 || n_layer > 512 || kvs.iter().any(|&k| k != n_kv) || n_kv == 0 || heads.iter().any(|&h| h == 0 || h % n_kv != 0 || h > 4096) {
        return Err(bad("head counts"));
    }
    let max_head = *heads.iter().max().unwrap();
    let head_dim = g.u64(&key("attention.key_length")).map(|x| x as usize).unwrap_or(n_embd / heads[0]);
    if let Ok(vl) = g.u64(&key("attention.value_length")) {
        if vl as usize != head_dim {
            return Err(format!("{arch}.attention.value_length = {vl} differs from head_dim = {head_dim}: not supported by the own engine"));
        }
    }
    if head_dim == 0 || head_dim % 2 != 0 || head_dim > 256 {
        return Err("odd head_dim is not supported".into());
    }
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let n_rot = g.u64(&key("rope.dimension_count")).map(|x| x as usize).unwrap_or(head_dim);
    if n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
        return Err(format!("{arch}.rope.dimension_count = {n_rot} is invalid for head_dim = {head_dim}"));
    }
    let window = g.u64(&key("attention.sliding_window")).unwrap_or(0) as usize;
    let n_rot_swa = g.u64(&key("rope.dimension_count_swa")).map(|x| x as usize).unwrap_or(head_dim);
    if n_rot_swa == 0 || n_rot_swa % 2 != 0 || n_rot_swa > head_dim {
        return Err(format!("{arch}.rope.dimension_count_swa = {n_rot_swa} is invalid for head_dim = {head_dim}"));
    }
    let theta_swa = g.f64(&key("rope.freq_base_swa")).unwrap_or(theta as f64) as f32;
    // YaRN of the full layers: llama.cpp (llama-context.cpp) replaces the file's `yarn_attn_factor` by its own computation and ggml then
    // multiplies cos and sin by 1 + 0.1 ln(1/freq_scale), so `attn_factor` is 1 here exactly as for gpt-oss
    let yarn_type = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) == Some("yarn");
    let factor = g.f64(&key("rope.scaling.factor")).unwrap_or(1.0) as f32;
    if !(factor >= 1.0 && factor.is_finite()) {
        return Err("laguna: invalid rope.scaling.factor".into());
    }
    let n_ctx_orig = g.u64(&key("rope.scaling.original_context_length")).map(|x| x as usize).unwrap_or(n_ctx_train).max(1);
    let yarn_full = Yarn {
        n_dims: n_rot,
        n_ctx_orig,
        base: theta,
        freq_scale: if yarn_type { 1.0 / factor } else { 1.0 },
        ext_factor: if yarn_type { 1.0 } else { 0.0 },
        attn_factor: 1.0,
        beta_fast: g.f64(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f32,
        beta_slow: g.f64(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f32,
        truncate: true,
    };
    // the sliding layers: plain RoPE (freq_scale 1, ext_factor 0, attn_factor 1)
    let yarn_swa = Yarn { n_dims: n_rot_swa, n_ctx_orig, base: theta_swa, freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0, beta_fast: 0.0, beta_slow: 0.0, truncate: true };
    // without a sliding window every layer is a full one with the first RoPE setting (M.1)
    let yarn_swa = if window > 0 { yarn_swa } else { yarn_full };

    let n_expert = g.u64(&key("expert_count"))? as usize;
    let n_used = g.u64(&key("expert_used_count"))? as usize;
    if n_expert == 0 || n_expert > 4096 || n_used == 0 || n_used > n_expert {
        return Err(bad("experts"));
    }
    let n_dense_lead = g.u64(&key("leading_dense_block_count")).unwrap_or(0) as usize;
    let ff_exp = per_layer(&g, &key("expert_feed_forward_length"), n_layer)?;
    let n_ff_exp = ff_exp[n_dense_lead.min(n_layer - 1)];
    let n_ff_sh = g.u64(&key("expert_shared_feed_forward_length")).map(|x| x as usize).unwrap_or(n_ff_exp);
    // 1 = softmax, 2 = sigmoid in llama.cpp; absent = sigmoid (the Hugging Face reference). Anything else is refused, not guessed.
    let gating = g.u64(&key("expert_gating_func")).unwrap_or(2);
    if gating != 2 {
        return Err(format!("{arch}.expert_gating_func = {gating} is not supported by the own engine (only the sigmoid router)"));
    }
    let route_cfg = Route {
        k: n_used,
        norm: g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false),
        scale: g.f64(&key("expert_weights_scale")).unwrap_or(0.0) as f32,
    };
    // which layers slide: an array of the file, or the pattern "every 4th layer is full, starting with layer 0"
    let swa_flags: Vec<bool> = if window == 0 {
        vec![false; n_layer]
    } else if let Some(a) = g.meta.get(&key("attention.sliding_window_pattern")).and_then(Value::as_arr) {
        if a.len() < n_layer {
            return Err(bad("attention.sliding_window_pattern"));
        }
        a.iter().take(n_layer).map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect()
    } else {
        let pat = g.u64(&key("attention.sliding_window_pattern")).unwrap_or(4) as usize;
        (0..n_layer).map(|il| pat == 0 || il % pat != 0).collect()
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
    if embd.cols != n_embd || embd.rows < n_vocab || output.cols != n_embd {
        return Err("unexpected shape of token_embd/output".into());
    }

    let kv_dim = n_kv * head_dim;
    let mut layers: Vec<LagLayer> = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let n_head = heads[i];
        let q_dim = n_head * head_dim;
        let ffn = if i >= n_dense_lead {
            let gate_inp = v(&p("ffn_gate_inp.weight"))?;
            let bias = v(&p("exp_probs_b.bias"))?;
            let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
            if gate_inp.len() != n_expert * n_embd || bias.len() != n_expert
                || gate.cols != n_embd || gate.rows != n_expert * n_ff_exp
                || up.cols != n_embd || up.rows != n_expert * n_ff_exp
                || down.cols != n_ff_exp || down.rows != n_embd * n_expert
            {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            let m = LagMoe { moe: Moe { gate_inp, experts, oss: None }, bias, sh_gate: t(&p("ffn_gate_shexp.weight"))?, sh_up: t(&p("ffn_up_shexp.weight"))?, sh_down: t(&p("ffn_down_shexp.weight"))? };
            if m.sh_gate.cols != n_embd || m.sh_gate.rows != n_ff_sh || m.sh_up.cols != n_embd || m.sh_up.rows != n_ff_sh || m.sh_down.cols != n_ff_sh || m.sh_down.rows != n_embd {
                return Err(format!("unexpected shared-expert shapes in layer {i}"));
            }
            LagFfn::Moe(m)
        } else {
            let (w_gate, w_up, w_down) = (t(&p("ffn_gate.weight"))?, t(&p("ffn_up.weight"))?, t(&p("ffn_down.weight"))?);
            if !(w_gate.cols == n_embd && w_gate.rows == n_ff_dense && w_up.cols == n_embd && w_up.rows == n_ff_dense && w_down.cols == n_ff_dense && w_down.rows == n_embd) {
                return Err(err());
            }
            LagFfn::Dense { w_gate, w_up, w_down }
        };
        let l = LagLayer {
            attn_norm: v(&p("attn_norm.weight"))?,
            ffn_norm: v(&p("ffn_norm.weight"))?,
            wq: t(&p("attn_q.weight"))?,
            wk: t(&p("attn_k.weight"))?,
            wv: t(&p("attn_v.weight"))?,
            wo: t(&p("attn_output.weight"))?,
            wg: t(&p("attn_gate.weight"))?,
            q_norm: v(&p("attn_q_norm.weight"))?,
            k_norm: v(&p("attn_k_norm.weight"))?,
            n_head,
            swa: swa_flags[i],
            ffn,
        };
        // the gate has exactly one of two widths (llama.cpp aborts on any other): per head or per element
        let ok = l.wq.cols == n_embd && l.wq.rows == q_dim
            && l.wk.cols == n_embd && l.wk.rows == kv_dim
            && l.wv.cols == n_embd && l.wv.rows == kv_dim
            && l.wo.cols == q_dim && l.wo.rows == n_embd
            && l.wg.cols == n_embd && (l.wg.rows == n_head || l.wg.rows == q_dim)
            && l.q_norm.len() == head_dim && l.k_norm.len() == head_dim
            && l.attn_norm.len() == n_embd && l.ffn_norm.len() == n_embd;
        if !ok {
            return Err(err());
        }
        layers.push(l);
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    // same repacking of Q4_K/Q6_K/Q8_0... as the other families (layer matrices only, never the embedding or the output)
    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = vec![&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.wg];
            match &mut l.ffn {
                LagFfn::Dense { w_gate, w_up, w_down } => ts.extend([w_gate, w_up, w_down]),
                LagFfn::Moe(m) => {
                    ts.extend([&mut m.sh_gate, &mut m.sh_up, &mut m.sh_down]);
                    for e in m.moe.experts.iter_mut() {
                        ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
                    }
                }
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let half = n_rot / 2;
    let inv_freq: Vec<f32> = (0..half).map(|i| theta.powf(-(2.0 * i as f32) / n_rot as f32)).collect();
    let lag = Lag { layers, gate_sigmoid: false, yarn_full, yarn_swa, route: route_cfg, n_ff_exp, n_ff_sh, n_ff_dense, max_head };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff: n_ff_dense, n_head: max_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window, n_rot, rope_mscale: 1.0, n_expert, n_expert_used: n_used, moe_norm: route_cfg.norm, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq_local: inv_freq.clone(),
        inv_freq,
        inv_freq_long: Vec::new(),
        n_ctx_orig,
        sc2: None,
        q35: None,
        mrope: None,
        lora: None,
        oss: None,
        lag: Some(lag),
        g4: None,
        ds2: None,
        glm: None,
        bl3: None,
        ink: None,
        ds41: None,
        nh: None,
        nc: None,
        qk: None,
        attn_temp: None,
        q4x: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
        kv_q4: std::sync::atomic::AtomicBool::new(false),
    })
}

impl Model {
    /// One token at `pos`: the batch path with a batch of one.
    pub(super) fn forward_lag(&self, l: &Lag, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_lag(l, s, &[token], pos, want_logits)
    }

    pub(super) fn forward_batch_lag(&self, l: &Lag, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        self.forward_core_lag(l, s, tokens, start, want_logits)
    }

    /// `out[i] = W xs[i]` for the `n` rows of `xs`: `matvec` for one, `matmat` for a batch.
    fn mm_lag(&self, t: &Tensor, xs: &[f32], n: usize, out: &mut [f32], ac: &mut ActCache) {
        if n == 1 {
            self.matvec(t, xs, out, ac);
        } else {
            self.matmat(t, xs, n, t.rows, out);
        }
    }

    /// SwiGLU FFN for `n` tokens: `out = down(silu(gate x) * up x)`.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_lag(&self, w_gate: &Tensor, w_up: &Tensor, w_down: &Tensor, xn: &[f32], n: usize, n_ff: usize, out: &mut [f32]) {
        let mut ac = ActCache::default();
        let (mut gate, mut up) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
        self.mm_lag(w_gate, xn, n, &mut gate, &mut ac);
        self.mm_lag(w_up, xn, n, &mut up, &mut ac);
        for i in 0..n {
            silu_mul(&mut gate[i * n_ff..(i + 1) * n_ff], &up[i * n_ff..(i + 1) * n_ff]);
        }
        ac.clear();
        self.mm_lag(w_down, &gate, n, out, &mut ac);
    }

    /// The routed experts of `n` tokens: `out[i] = sum over the experts of token i, in expert-index order, of w * expert(x_i)`.
    /// One token goes expert by expert with `matvec`; a batch groups the tokens of each expert in a `matmat`. Both sum in the same
    /// order and the kernels agree bit for bit, so the two paths give identical numbers.
    fn moe_routed_lag(&self, lg: &LagMoe, n_ff: usize, sel: &[Vec<(usize, f32)>], xn: &[f32], n: usize, out: &mut [f32]) {
        let n_embd = self.cfg.n_embd;
        out.fill(0.0);
        if n == 1 {
            let (mut gate, mut up, mut down) = (vec![0.0f32; n_ff], vec![0.0f32; n_ff], vec![0.0f32; n_embd]);
            let mut ac_h = ActCache::default();
            self.moe_hint(&lg.moe.experts, sel[0].iter().map(|p| p.0));
            for &(e, w) in &sel[0] {
                let x = self.moe_expert(&lg.moe.experts[e]);
                self.matvec(&x.gate, xn, &mut gate, &mut ac_h);
                self.matvec(&x.up, xn, &mut up, &mut ac_h);
                silu_mul(&mut gate, &up);
                self.matvec(&x.down, &gate, &mut down, &mut ActCache::default());
                for (o, d) in out.iter_mut().zip(&down) {
                    *o += w * d;
                }
            }
            return;
        }
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.cfg.n_expert];
        for (i, list) in sel.iter().enumerate() {
            for &(e, w) in list {
                users[e].push((i, w));
            }
        }
        self.moe_hint_users(&lg.moe.experts, &users);
        for (e, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let m = list.len();
            let x = self.moe_expert(&lg.moe.experts[e]);
            let h: Vec<f32> = list.iter().flat_map(|&(i, _)| xn[i * n_embd..(i + 1) * n_embd].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * n_ff], vec![0.0f32; m * n_ff], vec![0.0f32; m * n_embd]);
            self.matmat(&x.gate, &h, m, n_ff, &mut gate);
            self.matmat(&x.up, &h, m, n_ff, &mut up);
            gate.par_chunks_mut(n_ff).zip(up.par_chunks(n_ff)).for_each(|(g, u)| silu_mul(g, u));
            self.matmat(&x.down, &gate, m, n_embd, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, d) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * d;
                }
            }
        }
    }

    fn forward_core_lag(&self, lag: &Lag, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let (hd, n_kv, n_embd) = (c.head_dim, c.n_kv, c.n_embd);
        let kv_dim = n_kv * hd;
        let mm = &self.gguf.mmap[..];
        let ctx = s.ctx;
        assert!(start + n <= ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "laguna: position or token out of range");
        let max_q = lag.max_head * hd;
        let max_group = lag.max_head / n_kv;

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut tmp = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * max_q];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        let mut att = vec![0.0f32; n * max_q];
        let mut gate_raw = vec![0.0f32; n * max_q];
        let scale = 1.0 / (hd as f32).sqrt();

        // sin/cos of every rotary pair of the batch, for both RoPE settings, once for all layers (defect 11 swaps the two sets;
        // defect 17 shifts the position of the second token of a batch only: the equality test must see it)
        let (y_full, y_swa) = if planted(11) { (lag.yarn_swa, lag.yarn_full) } else { (lag.yarn_full, lag.yarn_swa) };
        // defect 18: the YaRN factor of the full layers is doubled
        let y_full = if planted(18) { Yarn { freq_scale: y_full.freq_scale * 2.0, ..y_full } } else { y_full };
        let table = |y: &Yarn| -> (usize, Vec<(f32, f32)>) {
            let half = y.n_dims / 2;
            let mut cs = vec![(0f32, 0f32); n * half];
            for i in 0..n {
                let p = if planted(17) && n > 1 && i == 1 { start + i + 1 } else { start + i };
                let (cos, sin) = y.cos_sin(p);
                for j in 0..half {
                    cs[i * half + j] = (sin[j], cos[j]);
                }
            }
            (half, cs)
        };
        let (half_full, cs_full) = table(&y_full);
        let (half_swa, cs_swa) = table(&y_swa);

        for (li, l) in lag.layers.iter().enumerate() {
            let (n_head, q_dim) = (l.n_head, l.n_head * hd);
            let group = n_head / n_kv;
            let mut ac = ActCache::default();
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            self.mm_lag(&l.wq, &xn, n, &mut q[..n * q_dim], &mut ac);
            self.mm_lag(&l.wk, &xn, n, &mut kk, &mut ac);
            self.mm_lag(&l.wv, &xn, n, &mut vv, &mut ac);
            // the gate is projected from the SAME normed input as q, k and v (not from the attention output)
            let g_rows = l.wg.rows;
            self.mm_lag(&l.wg, &xn, n, &mut gate_raw[..n * g_rows], &mut ac);
            let (half, cs, sliding) = if l.swa { (half_swa, &cs_swa, true) } else { (half_full, &cs_full, false) };
            for i in 0..n {
                let pos = start + i;
                let (qi, ki, vi) = (&mut q[i * q_dim..(i + 1) * q_dim], &mut kk[i * kv_dim..(i + 1) * kv_dim], &vv[i * kv_dim..(i + 1) * kv_dim]);
                // RMSNorm over each head (defect 16: no query norm)
                if !planted(16) && !l.q_norm.is_empty() {
                    qi.chunks_mut(hd).for_each(|h| rmsnorm_inplace(h, &l.q_norm, c.eps));
                }
                if !l.k_norm.is_empty() {
                    ki.chunks_mut(hd).for_each(|h| rmsnorm_inplace(h, &l.k_norm, c.eps));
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
            // causal mask: token i sees 0..=start+i, so writing the K/V of the whole batch first changes nothing. A sliding layer reads the
            // last `window` positions, the current one included (defect 10: one more; defect 12 is the layer-type pattern)
            let sliding = if planted(12) { !sliding } else { sliding };
            let window = if planted(10) { c.window + 1 } else { c.window };
            let (kc, vc) = (&s.k[li], &s.v[li]);
            att[..n * q_dim].par_chunks_mut(group * hd).enumerate().for_each_init(
                || vec![0.0f32; max_group * ctx],
                |sc, (idx, out)| {
                    let (i, g) = (idx / n_kv, idx % n_kv);
                    let qg = &q[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                    let pos = start + i;
                    let t0 = if sliding && window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
                    crate::native::vmath::attend_group(qg, &kc[t0 * kv_dim..], &vc[t0 * kv_dim..], pos - t0, g, group, hd, kv_dim, scale, sc, out);
                },
            );
            // the softplus (or sigmoid) output gate (defect 13: no gate; 14: the raw projection)
            if !planted(13) {
                let gate_fn: fn(f32) -> f32 = if lag.gate_sigmoid { sigmoid } else { softplus };
                for i in 0..n {
                    let (a, gr) = (&mut att[i * q_dim..(i + 1) * q_dim], &gate_raw[i * g_rows..(i + 1) * g_rows]);
                    if g_rows == n_head {
                        for (h, ah) in a.chunks_mut(hd).enumerate() {
                            let gv = if planted(14) { gr[h] } else { gate_fn(gr[h]) };
                            ah.iter_mut().for_each(|v| *v *= gv);
                        }
                    } else {
                        for (v, &g) in a.iter_mut().zip(gr) {
                            *v *= if planted(14) { g } else { gate_fn(g) };
                        }
                    }
                }
            }
            ac.clear();
            self.mm_lag(&l.wo, &att[..n * q_dim], n, &mut tmp, &mut ac);
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += d;
            }

            // FFN
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            match &l.ffn {
                LagFfn::Dense { w_gate, w_up, w_down } => self.swiglu_lag(w_gate, w_up, w_down, &xn, n, lag.n_ff_dense, &mut tmp),
                LagFfn::Moe(m) => {
                    let sel: Vec<Vec<(usize, f32)>> = (0..n).map(|i| route(&moe_logits(&m.moe.gate_inp, &xn[i * n_embd..(i + 1) * n_embd]), Some(&m.bias), &lag.route)).collect();
                    let mut routed = vec![0.0f32; n * n_embd];
                    self.moe_routed_lag(m, lag.n_ff_exp, &sel, &xn, n, &mut routed);
                    if planted(15) {
                        tmp.copy_from_slice(&routed); // defect 15: no shared expert
                    } else {
                        self.swiglu_lag(&m.sh_gate, &m.sh_up, &m.sh_down, &xn, n, lag.n_ff_sh, &mut tmp);
                        for (t, r) in tmp.iter_mut().zip(&routed) {
                            *t += r;
                        }
                    }
                }
            }
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += d;
            }
        }

        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

/// MiniCPM5 MoE: another loader for the same forward pass
#[path = "mc5.rs"]
pub(super) mod mc5;

#[cfg(test)]
#[path = "lag_tests.rs"]
mod tests;
