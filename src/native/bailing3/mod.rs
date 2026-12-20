//! Ling-3.0-tiny (`general.architecture = "bailingmoe3"`, inclusionAI, MIT) in the own engine: loader, forward pass and session state.
//! Child module of `model.rs` (it sees the private `Tensor`, `Session`, `Moe`...). Round a28, ROADMAP item 29. EXPERIMENTAL: written from the
//! sources and from the header of a real file, checked against an f64 reference on synthetic models, NEVER run on real weights and
//! never compared with llama.cpp.
//!
//! Source: llama.cpp b12606 `src/models/bailingmoe3.cpp`, `delta-net-base.cpp`, `llama-graph.cpp` (`build_moe_ffn`), read as text:
//! - every layer: `y = mixer(rmsnorm(x, attn_norm)); x = x + y; x = x + ffn(rmsnorm(x, ffn_norm))`;
//! - a layer is KDA (linear attention) when `attention.head_count_kv[i] == 0`, else MLA (multi-head latent attention, `mla.rs`);
//! - KDA: `q/k/v` = causal depthwise convolution (`ssm_conv1d_*`) + SiLU of the projections; the log decay of channel `c` of head `h` is
//!   `lb * sigmoid(a[h] * (ssm_f_a x + ssm_dt)[c])` (`lb = kda.gate_lower_bound < 0`; `ssm_a` is used as stored, NOT negated, unlike `glm5-next`);
//!   `beta = sigmoid(ssm_beta x)`; `q`, `k` are L2-normalised; the recurrence is the Kimi delta rule (`qwen35::kda_head`); the output of each
//!   head is RMS-normalised with `ssm_norm` (`head_dim` values shared by the heads) and multiplied by `sigmoid(ssm_g_a x)`, then `attn_output`;
//! - MLA: query through `attn_q_a`, RMS norm, `attn_q_b`; latent + rotary key from `attn_kv_a_mqa`; NORM (adjacent pairs) RoPE; `attn_k_b` and
//!   `attn_v_b`; scale `1 / sqrt(qk head)`; the output of head `h` is multiplied by `sigmoid(attn_gate x)[h]` before `attn_output`;
//! - the first `leading_dense_block_count` layers have a plain SwiGLU FFN; the others are MoE: sigmoid router, correction bias
//!   (`exp_probs_b`) for the SELECTION only, expert groups (the `expert_group_used_count` groups with the largest sum of their two best
//!   selection scores; llama.cpp applies this because the key is in the file), `expert_weights_norm`, `expert_weights_scale`, plus the
//!   always-on shared expert.
//!
//! Not covered: tool calls (refused), the MTP block, the vision variant (3D positions), GPU, 8-bit KV cache, LoRA, embeddings, speculative
//! decoding, the pipeline split. Activations of the 2D matrices go through `matmat` like the other own-engine models.

use super::qwen35::{kda_head, l2_norm_head, new_rec_with, sigmoid, Rec, RecSlot};
use super::*;
use crate::native::mla::{self, MlaDims, MlaUp};

/// Test-only planted defects (CLAUDE.md principle 3): `BURITI_PLANT_A28_BL3=<id>` or `PLANT`; always false outside the tests.
#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
fn planted(id: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A28_BL3").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    env == id || PLANT.load(std::sync::atomic::Ordering::Relaxed) == id
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_id: u32) -> bool {
    false
}

/// The weights of a KDA layer.
pub(super) struct Kda {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    /// depthwise taps, `[h * s][d_conv]`; tap `d_conv - 1` multiplies the newest input
    conv: [Vec<f32>; 3],
    f_a: Tensor,
    beta: Tensor,
    /// one value per head
    a: Vec<f32>,
    dt: Vec<f32>,
    g_a: Tensor,
    /// `head_dim` values
    norm: Vec<f32>,
    wo: Tensor,
}

/// The weights of an MLA layer.
pub(super) struct Mla {
    qa: Tensor,
    qa_norm: Vec<f32>,
    qb: Tensor,
    wkv_a: Tensor,
    kv_norm: Vec<f32>,
    up: MlaUp,
    gate: Tensor,
    wo: Tensor,
}

pub(super) enum Mixer {
    Kda(Kda),
    Mla(Mla),
}

pub(super) enum Ffn {
    Dense { gate: Tensor, up: Tensor, down: Tensor },
    Moe { moe: Moe, bias: Vec<f32>, sh_gate: Tensor, sh_up: Tensor, sh_down: Tensor },
}

pub(super) struct Layer3 {
    attn_norm: Vec<f32>,
    pub(super) mixer: Mixer,
    ffn_norm: Vec<f32>,
    pub(super) ffn: Ffn,
}

/// The expert groups of the router.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Groups {
    pub count: usize,
    pub used: usize,
}

pub(crate) struct Bl3 {
    pub(super) layers: Vec<Layer3>,
    pub(crate) dims: MlaDims,
    /// KDA heads and head size, convolution taps
    pub(super) h: usize,
    pub(super) s: usize,
    pub(super) d_conv: usize,
    pub(super) lower_bound: f32,
    pub(super) eps: f32,
    inv_freq: Vec<f32>,
    pub(super) groups: Groups,
    pub(super) used: usize,
    pub(super) norm: bool,
    pub(super) wscale: f32,
}

impl Bl3 {
    pub(super) fn has_kv(&self, i: usize) -> bool {
        matches!(self.layers[i].mixer, Mixer::Mla(_))
    }

    /// Bytes of recurrent state one copy of a session keeps (KDA matrix and the three convolution histories of every KDA layer).
    pub(crate) fn state_bytes(&self) -> usize {
        let kda = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Kda(_))).count();
        kda * (self.h * self.s * self.s + 3 * self.h * self.s * (self.d_conv - 1)) * 4
    }
}

/// A fresh recurrent slot (zeros; the checkpoint ring is planned like Qwen3.5's).
pub(super) fn new_rec(b: &Bl3, ctx: usize) -> RecSlot {
    let hs = b.h * b.s;
    let kda = |l: &Layer3| matches!(l.mixer, Mixer::Kda(_));
    let cur = Rec {
        st: b.layers.iter().map(|l| if kda(l) { vec![0.0; b.h * b.s * b.s] } else { Vec::new() }).collect(),
        conv: b.layers.iter().map(|l| if kda(l) { vec![0.0; 3 * hs * (b.d_conv - 1)] } else { Vec::new() }).collect(),
        aux: Vec::new(),
        len: 0,
    };
    new_rec_with(cur, b.state_bytes(), ctx)
}

/// The experts of one token and their weights (llama.cpp `build_moe_ffn` with a sigmoid router): the group mask acts on the selection
/// scores `sigmoid(logit) + bias`, then `laguna/router.rs` does the selection, the unbiased weights, the normalisation and the scale.
pub(crate) fn group_route(logits: &[f32], bias: &[f32], g: Groups, k: usize, norm: bool, scale: f32) -> Vec<(usize, f32)> {
    let mut masked = bias.to_vec();
    // planted 11: the expert groups are ignored
    if g.count > 1 && !planted(11) {
        let per = logits.len() / g.count;
        let sel: Vec<f32> = logits.iter().zip(bias).map(|(&x, &b)| sigmoid(x) + b).collect();
        let mut score: Vec<(usize, f32)> = sel
            .chunks(per)
            .enumerate()
            .map(|(i, c)| {
                let mut v = c.to_vec();
                v.sort_by(|a, b| b.total_cmp(a));
                // planted 18: the best score of the group instead of the sum of its two best
                let s = if planted(18) { v[0] } else { v.iter().take(2).sum() };
                (i, s)
            })
            .collect();
        score.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let keep: Vec<usize> = score.iter().take(g.used).map(|&(i, _)| i).collect();
        for (e, m) in masked.iter_mut().enumerate() {
            if !keep.contains(&(e / per)) {
                *m = f32::NEG_INFINITY;
            }
        }
    }
    let norm = if planted(13) { false } else { norm };
    let scale = if planted(12) { 1.0 } else { scale };
    crate::native::laguna::router::route(logits, Some(&masked), &crate::native::laguna::router::Route { k, norm, scale })
}

/// Causal depthwise convolution + SiLU over `n` tokens of `ch` channels; `hist` (`ch * (k - 1)`, oldest first) is updated.
fn conv_silu(x: &[f32], n: usize, ch: usize, taps: &[f32], k: usize, hist: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; n * ch];
    let mut new_hist = vec![0f32; ch * (k - 1)];
    for c in 0..ch {
        let inp = |i: usize| if i < k - 1 { hist[c * (k - 1) + i] } else { x[(i - (k - 1)) * ch + c] };
        for t in 0..n {
            let mut acc = 0f32;
            for j in 0..k {
                // planted 16: the taps are applied in the reverse order
                let tap = if planted(16) { taps[c * k + (k - 1 - j)] } else { taps[c * k + j] };
                acc += tap * inp(t + j);
            }
            out[t * ch + c] = acc / (1.0 + (-acc).exp());
        }
        for j in 0..k - 1 {
            new_hist[c * (k - 1) + j] = inp(n + j);
        }
    }
    // planted 3: the convolution history is not carried to the next call
    if !planted(3) {
        hist.copy_from_slice(&new_hist);
    }
    out
}

/// All the values of a tensor as f32 (small vectors and the convolution taps: any stored type whose block fits a row).
fn all_values(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = load_tensor(g, name)?;
    let mm = &g.mmap[..];
    let mut out = vec![0f32; t.rows * t.cols];
    for (r, o) in out.chunks_mut(t.cols).enumerate() {
        dequant_row(t.dtype, t.row(mm, r), o);
    }
    Ok(out)
}

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let arch = "bailingmoe3";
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
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let rank = g.u64(&key("attention.kv_lora_rank"))? as usize;
    let q_lora = g.u64(&key("attention.q_lora_rank")).unwrap_or(0) as usize;
    let q_head = g.u64(&key("attention.key_length_mla"))? as usize;
    let v_head = g.u64(&key("attention.value_length_mla"))? as usize;
    let rope = g.u64(&key("rope.dimension_count"))? as usize;
    if n_layer == 0 || n_layer > 512 || n_head == 0 || n_head > 512 || rank == 0 || rank % 8 != 0 || rank > 4096 || q_lora == 0 || rope == 0 || rope % 2 != 0 || rope >= q_head || (q_head - rope) % 8 != 0 || v_head == 0 || v_head % 8 != 0 {
        return Err(bad("attention"));
    }
    if g.meta.contains_key(&key("rope.scaling.type")) || g.meta.contains_key(&key("rope.dimension_sections")) {
        return Err("bailingmoe3 with rope scaling or M-RoPE sections (the vision variant) is not supported by the own engine; use the llama.cpp engine".into());
    }
    if g.meta.contains_key(&key("swiglu_clamp_exp")) || g.meta.contains_key(&key("swiglu_clamp_shexp")) {
        return Err("bailingmoe3 with a SwiGLU clamp is not supported by the own engine; use the llama.cpp engine".into());
    }
    let kv_heads: Vec<u64> = match g.meta.get(&key("attention.head_count_kv")) {
        Some(Value::A(a)) if a.len() >= n_layer => a.iter().take(n_layer).map(|v| v.as_u64().unwrap_or(0)).collect(),
        _ => return Err(bad("attention.head_count_kv")),
    };
    let s = g.u64(&key("kda.head_dim"))? as usize;
    let d_conv = g.u64(&key("ssm.conv_kernel"))? as usize;
    let lower_bound = g.f64(&key("kda.gate_lower_bound")).ok_or_else(|| bad("kda.gate_lower_bound"))? as f32;
    if s == 0 || s % 8 != 0 || s > 1024 || !(2..=64).contains(&d_conv) || !(lower_bound < 0.0) || g.meta.get(&key("kda.safe_gate")).and_then(Value::as_bool) == Some(false) {
        return Err(bad("kda"));
    }
    let n_dense = g.u64(&key("leading_dense_block_count")).unwrap_or(0) as usize;
    let n_expert = g.u64(&key("expert_count")).unwrap_or(0) as usize;
    let used = g.u64(&key("expert_used_count")).unwrap_or(0) as usize;
    let n_shared = g.u64(&key("expert_shared_count")).unwrap_or(1).max(1) as usize;
    let n_ff_exp = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(0);
    let n_ff_sh = g.u64(&key("expert_shared_feed_forward_length")).map(|x| x as usize).unwrap_or(n_ff_exp * n_shared);
    if n_dense > n_layer || (n_dense > 0 && n_ff == 0) {
        return Err(bad("leading_dense_block_count"));
    }
    if n_dense < n_layer && (n_expert == 0 || used == 0 || used > n_expert || n_expert > 4096 || n_ff_exp == 0 || n_ff_sh == 0) {
        return Err(bad("experts"));
    }
    if g.u64(&key("expert_gating_func")).unwrap_or(0) != 2 {
        return Err("bailingmoe3 with a router that is not the sigmoid one is not supported by the own engine; use the llama.cpp engine".into());
    }
    let gcount = g.u64(&key("expert_group_count")).unwrap_or(1).max(1) as usize;
    let gused = g.u64(&key("expert_group_used_count")).unwrap_or(1) as usize;
    let groups = Groups { count: gcount, used: gused };
    if gcount > 1 && (n_expert % gcount != 0 || gused == 0 || gused > gcount || used > gused * (n_expert / gcount)) {
        return Err(bad("expert groups"));
    }
    let wscale = g.f64(&key("expert_weights_scale")).map(|x| x as f32).unwrap_or(1.0);
    let norm = g.meta.get(&key("expert_weights_norm")).and_then(Value::as_bool).unwrap_or(false);

    let dims = MlaDims { n_head, qk_nope: q_head - rope, qk_rope: rope, v_head, rank, scale: 1.0 / (q_head as f32).sqrt() };
    let hs = n_head * s;
    let inv_freq: Vec<f32> = (0..rope / 2).map(|j| 1.0 / theta.powf(2.0 * j as f32 / rope as f32)).collect();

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
        // a tensor `cols x rows` of the layer, checked
        let mat = |name: &str, cols: usize, rows: usize| -> Result<Tensor, String> {
            let t = load_tensor(&g, &p(name))?;
            if t.cols != cols || t.rows != rows {
                return Err(err());
            }
            Ok(t)
        };
        let vec_of = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let x = all_values(&g, &p(name))?;
            if x.len() != len {
                return Err(err());
            }
            Ok(x)
        };
        let mixer = if kv_heads[i] == 0 {
            Mixer::Kda(Kda {
                wq: mat("attn_q.weight", n_embd, hs)?,
                wk: mat("attn_k.weight", n_embd, hs)?,
                wv: mat("attn_v.weight", n_embd, hs)?,
                conv: [vec_of("ssm_conv1d_q.weight", hs * d_conv)?, vec_of("ssm_conv1d_k.weight", hs * d_conv)?, vec_of("ssm_conv1d_v.weight", hs * d_conv)?],
                f_a: mat("ssm_f_a.weight", n_embd, hs)?,
                beta: mat("ssm_beta.weight", n_embd, n_head)?,
                a: vec_of("ssm_a", n_head)?,
                dt: vec_of("ssm_dt.bias", hs)?,
                g_a: mat("ssm_g_a.weight", n_embd, hs)?,
                norm: vec_of("ssm_norm.weight", s)?,
                wo: mat("attn_output.weight", hs, n_embd)?,
            })
        } else {
            let qa = mat("attn_q_a.weight", n_embd, q_lora)?;
            let qb = mat("attn_q_b.weight", q_lora, n_head * q_head)?;
            let wkv_a = mat("attn_kv_a_mqa.weight", n_embd, rank + rope)?;
            let kb = mat("attn_k_b.weight", dims.qk_nope, n_head * rank)?;
            let vb = mat("attn_v_b.weight", rank, n_head * v_head)?;
            let up = MlaUp::from_split(&dims, |r, out| deq(&kb, r, out), |r, out| deq(&vb, r, out));
            Mixer::Mla(Mla {
                qa,
                qa_norm: vec_of("attn_q_a_norm.weight", q_lora)?,
                qb,
                wkv_a,
                kv_norm: vec_of("attn_kv_a_norm.weight", rank)?,
                up,
                gate: mat("attn_gate.weight", n_embd, n_head)?,
                wo: mat("attn_output.weight", n_head * v_head, n_embd)?,
            })
        };
        let ffn = if i < n_dense {
            Ffn::Dense { gate: mat("ffn_gate.weight", n_embd, n_ff)?, up: mat("ffn_up.weight", n_embd, n_ff)?, down: mat("ffn_down.weight", n_ff, n_embd)? }
        } else {
            let gate_inp = vec_of("ffn_gate_inp.weight", n_expert * n_embd)?;
            let bias = v(&p("exp_probs_b.bias"))?;
            if bias.len() != n_expert {
                return Err(err());
            }
            let gate = mat("ffn_gate_exps.weight", n_embd, n_expert * n_ff_exp)?;
            let up = mat("ffn_up_exps.weight", n_embd, n_expert * n_ff_exp)?;
            let down = mat("ffn_down_exps.weight", n_ff_exp, n_expert * n_embd)?;
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            Ffn::Moe {
                moe: Moe { gate_inp, experts, oss: None },
                bias,
                sh_gate: mat("ffn_gate_shexp.weight", n_embd, n_ff_sh)?,
                sh_up: mat("ffn_up_shexp.weight", n_embd, n_ff_sh)?,
                sh_down: mat("ffn_down_shexp.weight", n_ff_sh, n_embd)?,
            }
        };
        let l = Layer3 { attn_norm: v(&p("attn_norm.weight"))?, mixer, ffn_norm: v(&p("ffn_norm.weight"))?, ffn };
        if l.attn_norm.len() != n_embd || l.ffn_norm.len() != n_embd {
            return Err(err());
        }
        layers.push(l);
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    // the same repacking as the other families: layer matrices only, never the embedding or the output (`repack` is false for a file
    // larger than half the RAM, decided by the caller)
    if repack {
        let mut released: Vec<(usize, usize)> = Vec::new();
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = Vec::new();
            match &mut l.mixer {
                Mixer::Kda(k) => ts.extend([&mut k.wq, &mut k.wk, &mut k.wv, &mut k.f_a, &mut k.g_a, &mut k.wo]),
                Mixer::Mla(m) => ts.extend([&mut m.qa, &mut m.qb, &mut m.wkv_a, &mut m.wo]),
            }
            match &mut l.ffn {
                Ffn::Dense { gate, up, down } => ts.extend([gate, up, down]),
                Ffn::Moe { moe, sh_gate, sh_up, sh_down, .. } => {
                    ts.extend([sh_gate, sh_up, sh_down]);
                    for e in moe.experts.iter_mut() {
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

    let bl3 = Bl3 { layers, dims, h: n_head, s, d_conv, lower_bound, eps, inv_freq, groups, used, norm, wscale };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv: 1, head_dim: q_head, eps, n_ctx_train, n_vocab, rope_norm: true, embed_scale: 1.0, gelu: false, window: 0, n_rot: rope, rope_mscale: 1.0, n_expert, n_expert_used: used, moe_norm: norm, att_scale: dims.scale, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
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
        glm: None,
        ds41: None,
        bl3: Some(bl3),
        kv_q8: std::sync::atomic::AtomicBool::new(false),
    })
}

impl Model {
    pub(super) fn forward_bl3(&self, b: &Bl3, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_bl3(b, s, &[token], pos, want_logits)
    }

    /// The KDA mixer of one layer for `n` tokens of normalised inputs `x`; `st` is the `h` blocks of `s x s`, `conv` the three histories.
    fn bl3_kda(&self, b: &Bl3, l: &Kda, st: &mut [f32], conv: &mut [f32], x: &[f32], n: usize) -> Vec<f32> {
        let (h, sd) = (b.h, b.s);
        let hs = h * sd;
        // planted 4: the recurrent state is reset at every call
        if planted(4) {
            st.fill(0.0);
        }
        let hl = hs * (b.d_conv - 1);
        let mut qkv: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (which, (w, out)) in [&l.wq, &l.wk, &l.wv].into_iter().zip(qkv.iter_mut()).enumerate() {
            let mut p = vec![0f32; n * hs];
            self.matmat(w, x, n, hs, &mut p);
            *out = conv_silu(&p, n, hs, &l.conv[which], b.d_conv, &mut conv[which * hl..(which + 1) * hl]);
        }
        let [mut q, mut k, v] = qkv;
        for t in 0..n {
            for hh in 0..h {
                l2_norm_head(&mut q[t * hs + hh * sd..t * hs + (hh + 1) * sd], b.eps);
                // planted 17: the keys are not L2-normalised
                if !planted(17) {
                    l2_norm_head(&mut k[t * hs + hh * sd..t * hs + (hh + 1) * sd], b.eps);
                }
            }
        }
        let mut g = vec![0f32; n * hs];
        self.matmat(&l.f_a, x, n, hs, &mut g);
        for t in 0..n {
            for c in 0..hs {
                let z = g[t * hs + c] + l.dt[c];
                // planted 1: the sign of the per-head factor is flipped (the glm5-next convention)
                let a = if planted(1) { -l.a[c / sd] } else { l.a[c / sd] };
                // planted 2: the lower bound is ignored (bound -1 instead of the file's)
                let lb = if planted(2) { -1.0 } else { b.lower_bound };
                g[t * hs + c] = lb * sigmoid(z * a);
            }
        }
        let mut beta = vec![0f32; n * h];
        self.matmat(&l.beta, x, n, h, &mut beta);
        beta.iter_mut().for_each(|x| *x = if planted(7) { 1.0 } else { sigmoid(*x) });
        let mut outs: Vec<f32> = vec![0f32; n * hs]; // head-major: [head][token][s]
        st.par_chunks_mut(sd * sd).zip(outs.par_chunks_mut(n * sd)).enumerate().for_each(|(hh, (m, out))| {
            let beta_h: Vec<f32> = (0..n).map(|t| beta[t * h + hh]).collect();
            kda_head(sd, n, m, &q[hh * sd..], hs, &k[hh * sd..], hs, &v[hh * sd..], hs, &g[hh * sd..], hs, &beta_h, out);
        });
        let mut gate = vec![0f32; n * hs];
        self.matmat(&l.g_a, x, n, hs, &mut gate);
        let mut o = vec![0f32; n * hs];
        for t in 0..n {
            for hh in 0..h {
                let src = &outs[hh * n * sd + t * sd..hh * n * sd + (t + 1) * sd];
                let at = t * hs + hh * sd;
                rmsnorm_head(&mut o[at..at + sd], src, &l.norm, b.eps);
                for (i, val) in o[at..at + sd].iter_mut().enumerate() {
                    // planted 5: the output gate is missing
                    if !planted(5) {
                        *val *= sigmoid(gate[at + i]);
                    }
                }
            }
        }
        let mut y = vec![0f32; n * self.cfg.n_embd];
        self.matmat(&l.wo, &o, n, self.cfg.n_embd, &mut y);
        y
    }

    /// The MLA mixer of layer `li` for `n` tokens at positions `start..start + n`; writes the latent cache rows in `s.k[li]`.
    #[allow(clippy::too_many_arguments)]
    fn bl3_mla(&self, b: &Bl3, l: &Mla, s: &mut Session, li: usize, x: &[f32], start: usize, n: usize) -> Vec<f32> {
        let dm = &b.dims;
        let (nh, qh, cd) = (dm.n_head, dm.q_head(), dm.cache_dim());
        let half = dm.qk_rope / 2;
        let ql = l.qa.rows;
        let mut qa = vec![0f32; n * ql];
        self.matmat(&l.qa, x, n, ql, &mut qa);
        let mut qn = vec![0f32; n * ql];
        for i in 0..n {
            // planted 10: the query low-rank norm is skipped
            if planted(10) {
                qn[i * ql..(i + 1) * ql].copy_from_slice(&qa[i * ql..(i + 1) * ql]);
            } else {
                rmsnorm(&mut qn[i * ql..(i + 1) * ql], &qa[i * ql..(i + 1) * ql], &l.qa_norm, b.eps);
            }
        }
        let mut q = vec![0f32; n * nh * qh];
        self.matmat(&l.qb, &qn, n, nh * qh, &mut q);
        let mut kv = vec![0f32; n * cd];
        self.matmat(&l.wkv_a, x, n, cd, &mut kv);
        for i in 0..n {
            let pos = start + i;
            let cs: Vec<(f32, f32)> = (0..half).map(|j| rope_sin_cos(pos as f32 * b.inv_freq[j])).collect();
            mla::cache_row(dm, &kv[i * cd..(i + 1) * cd], &l.kv_norm, b.eps, |pe| rope_cs(pe, &cs, true), rmsnorm, &mut s.k[li][pos * cd..(pos + 1) * cd]);
            // planted 15: no rope on the query
            if !planted(15) {
                for h in 0..nh {
                    rope_cs(&mut q[(i * nh + h) * qh + dm.qk_nope..(i * nh + h + 1) * qh], &cs, true);
                }
            }
        }
        let cache = mla::cache_to_f32(&s.k[li], start + n, cd);
        let mut att = vec![0f32; n * dm.out_dim()];
        mla::attend(dm, &l.up, &q, &cache, start, n, &mut att);
        let mut gate = vec![0f32; n * nh];
        // planted 9: the head gate reads the output of the query projection instead of the normalised input
        if planted(9) {
            let e = self.cfg.n_embd;
            let other: Vec<f32> = x.iter().map(|v| v * 0.25).collect();
            self.matmat(&l.gate, &other[..n * e], n, nh, &mut gate);
        } else {
            self.matmat(&l.gate, x, n, nh, &mut gate);
        }
        for i in 0..n {
            for h in 0..nh {
                let f = sigmoid(gate[i * nh + h]);
                // planted 8: the head gate is skipped
                if !planted(8) {
                    att[(i * nh + h) * dm.v_head..(i * nh + h + 1) * dm.v_head].iter_mut().for_each(|v| *v *= f);
                }
            }
        }
        let mut y = vec![0f32; n * self.cfg.n_embd];
        self.matmat(&l.wo, &att, n, self.cfg.n_embd, &mut y);
        y
    }

    /// The MoE FFN of `n` tokens (normalised `xn`): routed experts grouped by expert, then the shared expert added.
    fn bl3_moe(&self, b: &Bl3, moe: &Moe, bias: &[f32], sh: [&Tensor; 3], xn: &[f32], n: usize, out: &mut [f32]) {
        let n_embd = self.cfg.n_embd;
        let nf = moe.experts[0].gate.rows;
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); moe.experts.len()];
        for i in 0..n {
            let logits = moe_logits(&moe.gate_inp, &xn[i * n_embd..(i + 1) * n_embd]);
            for (e, w) in group_route(&logits, bias, b.groups, b.used, b.norm, b.wscale) {
                users[e].push((i, w));
            }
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
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * nf], vec![0.0f32; m * nf], vec![0.0f32; m * n_embd]);
            self.matmat(&x.gate, &h, m, nf, &mut gate);
            self.matmat(&x.up, &h, m, nf, &mut up);
            gate.par_chunks_mut(nf).zip(up.par_chunks(nf)).for_each(|(g, u)| silu_mul(g, u));
            self.matmat(&x.down, &gate, m, n_embd, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, dv) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * dv;
                }
            }
        }
        // planted 14: the shared expert is dropped
        if !planted(14) {
            let w = sh[0].rows;
            let (mut gate, mut up, mut down) = (vec![0.0f32; n * w], vec![0.0f32; n * w], vec![0.0f32; n * n_embd]);
            self.matmat(sh[0], xn, n, w, &mut gate);
            self.matmat(sh[1], xn, n, w, &mut up);
            gate.par_chunks_mut(w).zip(up.par_chunks(w)).for_each(|(g, u)| silu_mul(g, u));
            self.matmat(sh[2], &gate, n, n_embd, &mut down);
            for (o, dv) in out.iter_mut().zip(&down) {
                *o += dv;
            }
        }
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_bl3(&self, b: &Bl3, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "bailingmoe3: position or token out of range");
        let mut rec = s.rec.take().expect("a bailingmoe3 session carries its recurrent state");
        // the recurrent state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "recurrent state is at position {} but the call starts at {start}", rec.cur.len);

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut tmp = vec![0.0f32; n * n_embd];
        for (li, l) in b.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            let y = match &l.mixer {
                Mixer::Kda(k) => {
                    let (st, conv) = (&mut rec.cur.st[li], &mut rec.cur.conv[li]);
                    self.bl3_kda(b, k, st, conv, &xn, n)
                }
                Mixer::Mla(m) => self.bl3_mla(b, m, s, li, &xn, start, n),
            };
            for (a, v) in x.iter_mut().zip(&y) {
                *a += v;
            }
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            match &l.ffn {
                Ffn::Dense { gate: wg, up: wu, down: wd } => {
                    let nf = wg.rows;
                    let (mut gate, mut up) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf]);
                    self.matmat(wg, &xn, n, nf, &mut gate);
                    self.matmat(wu, &xn, n, nf, &mut up);
                    gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| silu_mul(gc, uc));
                    self.matmat(wd, &gate, n, n_embd, &mut tmp);
                }
                Ffn::Moe { moe, bias, sh_gate, sh_up, sh_down } => self.bl3_moe(b, moe, bias, [sh_gate, sh_up, sh_down], &xn, n, &mut tmp),
            }
            for (a, v) in x.iter_mut().zip(&tmp) {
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

/// RMS norm of one head with the shared `ssm_norm` weight (planted 6: the weight is ignored).
fn rmsnorm_head(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    if planted(6) {
        let one = vec![1.0f32; w.len()];
        rmsnorm(out, x, &one, eps);
    } else {
        rmsnorm(out, x, w, eps);
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
