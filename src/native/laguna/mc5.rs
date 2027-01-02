//! MiniCPM5 15B-A2.5B (`general.architecture = "minicpm5_moe"`, OpenBMB, Apache 2.0): a loader for the forward pass of `lag.rs`.
//!
//! Read from llama.cpp b13683, `src/models/minicpm5-moe.cpp` (the whole file, MIT) and from the header of
//! `openbmb/MiniCPM5-15B-A2.5B-GGUF` Q4_K_M. What differs from Laguna, and how it maps to the same code:
//! - 28 layers, every one full attention, one plain NeoX RoPE (base 5000000, the whole head of 128): both `Yarn` settings are the
//!   plain one and the window is 0;
//! - no RMSNorm of the query and key heads (`q_norm` / `k_norm` stay empty);
//! - the output gate is `sigmoid(attn_gate . normed_input)`, one value per ELEMENT of the attention output (`n_head * head_dim`
//!   rows), applied before `attn_output` (Laguna: a softplus, one value per head);
//! - layer 0 is a dense SwiGLU; the others are 160 experts, 16 per token, sigmoid router with a correction bias that takes part in the
//!   choice only, weights divided by their sum and multiplied by `expert_weights_scale` (3.66), plus a shared expert of
//!   `expert_feed_forward_length * expert_shared_count` added unscaled.
//!
//! Nothing here was run on the real file by the author (9.1 GB); see the cut commands in the decision text.

use super::*;

const ARCH: &str = "minicpm5_moe";

/// Planted defects (`BURITI_PLANT_A71_MC5=<n>`, tests only, read once per process):
/// 1 the softplus gate of Laguna, 2 the RoPE base of the file ignored, 3 `expert_weights_scale` ignored, 4 a softmax router accepted.
#[cfg(test)]
fn plant(id: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A71_MC5").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == id
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_id: u32) -> bool {
    false
}

pub(in crate::native::model) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let num = |k: &str| g.u64(&key(k)).map(|x| x as usize);
    let n_layer = num("block_count")?;
    let n_embd = num("embedding_length")?;
    let n_ff_dense = num("feed_forward_length").unwrap_or(0);
    let n_head = num("attention.head_count")?;
    let n_kv = num("attention.head_count_kv")?;
    if n_layer == 0 || n_layer > 512 || n_kv == 0 || n_head == 0 || n_head > 4096 || n_head % n_kv != 0 {
        return Err(bad("head counts"));
    }
    let head_dim = num("attention.key_length").unwrap_or(n_embd / n_head);
    if num("attention.value_length").is_ok_and(|v| v != head_dim) {
        return Err(format!("{ARCH}: equal key and value head sizes are required"));
    }
    if head_dim == 0 || head_dim % 2 != 0 || head_dim > 256 {
        return Err("odd head_dim is not supported".into());
    }
    let n_rot = num("rope.dimension_count").unwrap_or(head_dim);
    if n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
        return Err(format!("{ARCH}.rope.dimension_count = {n_rot} is invalid for head_dim = {head_dim}"));
    }
    // the published file has no RoPE scaling; one that does is refused, not guessed
    if let Some(t) = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) {
        if t != "none" {
            return Err(format!("{ARCH}: rope.scaling.type = {t} is not supported by the own engine"));
        }
    }
    let n_ctx_train = num("context_length").unwrap_or(4096);
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta = if plant(2) { 10000.0 } else { g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32 };
    let yarn = Yarn { n_dims: n_rot, n_ctx_orig: n_ctx_train.max(1), base: theta, freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0, beta_fast: 0.0, beta_slow: 0.0, truncate: true };

    let n_expert = num("expert_count")?;
    let n_used = num("expert_used_count")?;
    if n_expert == 0 || n_expert > 4096 || n_used == 0 || n_used > n_expert {
        return Err(bad("experts"));
    }
    let n_dense_lead = num("leading_dense_block_count")?;
    let n_ff_exp = per_layer(&g, &key("expert_feed_forward_length"), n_layer)?[n_dense_lead.min(n_layer - 1)];
    let n_shared = num("expert_shared_count")?;
    if n_shared == 0 || n_shared > 64 {
        return Err(format!("{ARCH}.expert_shared_count = {n_shared} is not supported by the own engine"));
    }
    let n_ff_sh = n_ff_exp * n_shared;
    // 1 = softmax, 2 = sigmoid; absent = sigmoid (minicpm5-moe.cpp)
    let gating = num("expert_gating_func").unwrap_or(2);
    if gating != 2 && !plant(4) {
        return Err(format!("{ARCH}.expert_gating_func = {gating} is not supported by the own engine (only the sigmoid router)"));
    }
    let route = Route {
        k: n_used,
        norm: g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).ok_or_else(|| format!("missing metadata: {ARCH}.expert_weights_norm"))?,
        scale: if plant(3) { 1.0 } else { g.f64(&key("expert_weights_scale")).ok_or_else(|| format!("missing metadata: {ARCH}.expert_weights_scale"))? as f32 },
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

    let (q_dim, kv_dim) = (n_head * head_dim, n_kv * head_dim);
    // a matrix with exactly this shape, or an error that names it
    let mat = |name: String, cols: usize, rows: usize| -> Result<Tensor, String> {
        let x = load_tensor(&g, &name)?;
        if x.cols != cols || x.rows != rows {
            return Err(format!("unexpected shape of {name}: {} x {}, expected {cols} x {rows}", x.cols, x.rows));
        }
        Ok(x)
    };
    let mut layers: Vec<LagLayer> = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}.weight");
        let ffn = if i >= n_dense_lead {
            let gate_inp = v(&p("ffn_gate_inp"))?;
            let bias = v(&format!("blk.{i}.exp_probs_b.bias"))?;
            if gate_inp.len() != n_expert * n_embd || bias.len() != n_expert {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let gate = mat(p("ffn_gate_exps"), n_embd, n_expert * n_ff_exp)?;
            let up = mat(p("ffn_up_exps"), n_embd, n_expert * n_ff_exp)?;
            let down = mat(p("ffn_down_exps"), n_ff_exp, n_embd * n_expert)?;
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            LagFfn::Moe(LagMoe {
                moe: Moe { gate_inp, experts, oss: None },
                bias,
                sh_gate: mat(p("ffn_gate_shexp"), n_embd, n_ff_sh)?,
                sh_up: mat(p("ffn_up_shexp"), n_embd, n_ff_sh)?,
                sh_down: mat(p("ffn_down_shexp"), n_ff_sh, n_embd)?,
            })
        } else {
            LagFfn::Dense { w_gate: mat(p("ffn_gate"), n_embd, n_ff_dense)?, w_up: mat(p("ffn_up"), n_embd, n_ff_dense)?, w_down: mat(p("ffn_down"), n_ff_dense, n_embd)? }
        };
        let l = LagLayer {
            attn_norm: v(&p("attn_norm"))?,
            ffn_norm: v(&p("ffn_norm"))?,
            wq: mat(p("attn_q"), n_embd, q_dim)?,
            wk: mat(p("attn_k"), n_embd, kv_dim)?,
            wv: mat(p("attn_v"), n_embd, kv_dim)?,
            wo: mat(p("attn_output"), q_dim, n_embd)?,
            wg: mat(p("attn_gate"), n_embd, q_dim)?,
            q_norm: Vec::new(),
            k_norm: Vec::new(),
            n_head,
            swa: false,
            ffn,
        };
        if l.attn_norm.len() != n_embd || l.ffn_norm.len() != n_embd {
            return Err(format!("unexpected tensor shapes in layer {i}"));
        }
        layers.push(l);
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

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

    let inv_freq: Vec<f32> = (0..n_rot / 2).map(|i| theta.powf(-(2.0 * i as f32) / n_rot as f32)).collect();
    let lag = Lag { layers, gate_sigmoid: !plant(1), yarn_full: yarn, yarn_swa: yarn, route, n_ff_exp, n_ff_sh, n_ff_dense, max_head: n_head };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff: n_ff_dense, n_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot, rope_mscale: 1.0, n_expert, n_expert_used: n_used, moe_norm: route.norm, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq_local: inv_freq.clone(),
        inv_freq,
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train.max(1),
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

#[cfg(test)]
#[path = "mc5_tests.rs"]
mod tests;
