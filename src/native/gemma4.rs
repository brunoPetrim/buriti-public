//! Gemma 4 text (`general.architecture = "gemma4"`: E2B, E4B and the 12B "unified" model, dense; D243 draft) in the own engine.
//! A child module of `model.rs` (private `Tensor`, `Session`, `matvec`, `matmat`...), like `laguna/lag.rs`; `Model::forward*` come
//! here when `g4` exists. The 26B-A4B (MoE: experts in parallel with the dense MLP) lives in `gemma4_moe.rs` (a child module; A20 draft); the 31B is the
//! dense path of the 12B and has not been tried.
//!
//! What the model is (llama.cpp b12606 `src/models/gemma4.cpp`, the converter and the GGUF headers of the study `docs/specs/gemma4-study.md`):
//! - embedding x sqrt(n_embd), tied output, final logit softcap 30; NO attention softcap; every norm weight is used as stored (no "+1" shift);
//! - per layer `x += post_attn_norm(attn(attn_norm(x)))`, `x += post_ffw_norm(ffn(ffn_norm(x)))`, then (E2B/E4B) the per-layer embedding branch and
//!   `x *= layer_output_scale`;
//! - two layer kinds from `attention.sliding_window_pattern` (a bool array, true = sliding): sliding layers have head dimension
//!   `key_length_swa` (256), a window of `sliding_window` positions (the current one included) and NeoX RoPE over the whole head with base
//!   `rope.freq_base_swa`; global layers have head dimension `key_length` (512) and NeoX RoPE with base `rope.freq_base` whose frequencies are
//!   divided by `rope_freqs.weight` (64 ones then values of 1e30: only a quarter of the head rotates, "proportional" RoPE);
//! - attention scale 1.0 (no 1/sqrt(d)); Q and K get a weighted RMS norm per head, V an UNWEIGHTED one; a layer without `attn_v.weight` (global layers of
//!   the 12B) uses the RAW k projection as V (before the K norm and RoPE), then the V norm;
//! - KV sharing (E2B 20, E4B 18 layers): the last `shared_kv_layers` layers own no cache and read the cache of layer `n_own - 2` (sliding) or
//!   `n_own - 1` (global); they still project their own Q;
//! - per-layer embeddings (PLE): `ple[l] = rmsnorm(proj_l(x0) / sqrt(n_embd)) * w / sqrt(2) + row(token)[l] * sqrt(256) / sqrt(2)` and per layer
//!   `x += post_norm(proj(gelu(inp_gate x) * ple[l]))`; the table row comes from the quantised `per_layer_token_embd` by dequantising ONE row;
//! - the FFN width and the number of KV heads may differ per layer (arrays in the file).
//!
//! One path for one token and for a batch (`forward_core_g4` takes any number of tokens; one token uses `matvec`, a batch `matmat`, equal by the
//! kernels), so the batch is identical to the token-by-token run, KV bytes included (tested). Every layer that owns a cache keeps the whole
//! context in f16 here (no ring buffer yet: see the decision draft). No 8-bit cache, no GPU, no LoRA, no speculative decoding. Image vectors (E2B, E4B; `vision/gemma4v.rs`) enter through `forward_batch_g4_embd`.

use super::*;
use crate::native::vmath::attend_group;

// the mixture-of-experts block of the 26B-A4B (A20 draft): loader, router, experts and planted bugs in their own file, tests in `gemma4_moe_tests.rs`
#[path = "gemma4_moe.rs"]
pub(crate) mod moe;

/// Rows a sliding-window layer keeps beyond its window (D245 draft): a layer owns `min(ctx, window + chunk)` rows, the batch is cut into pieces of
/// at most `chunk` tokens and, when the rows run out, the last `window - 1` positions move to the front ("compaction").
pub(crate) const RING_CHUNK: usize = 256;

/// Per-layer embedding tensors of one layer.
pub(super) struct G4Ple {
    inp_gate: Tensor,
    proj: Tensor,
    post_norm: Vec<f32>,
}

pub(super) struct G4Layer {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    wq: Tensor,
    /// K and V projections: only the layers that own a KV cache. `wv == None` with `wk` present = K == V
    wk: Option<Tensor>,
    wv: Option<Tensor>,
    wo: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    n_ff: usize,
    /// sliding-window layer?
    swa: bool,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    /// the layer whose cache this one writes (itself) or reads (KV sharing)
    kv_src: usize,
    out_scale: f32,
    ple: Option<G4Ple>,
    /// the 26B-A4B: the experts and the three extra norms of the layer (the dense MLP above runs in parallel with them)
    moe: Option<moe::G4Moe>,
}

impl G4Layer {
    pub(super) fn owns_kv(&self, li: usize) -> bool {
        self.kv_src == li
    }
}

pub(super) struct G4 {
    layers: Vec<G4Layer>,
    /// per-layer embeddings: the table (`n_layer * n_ple` columns, one row per token), the projection of the scaled embedding and its norm weight
    ple_embd: Option<Tensor>,
    ple_proj: Option<Tensor>,
    ple_norm: Vec<f32>,
    n_ple: usize,
    window: usize,
    /// see `RING_CHUNK` (a field so that the tests can use a small one)
    pub(super) chunk: usize,
    /// inverse frequencies of the sliding layers and of the global ones (the global ones already divided by `rope_freqs`)
    inv_swa: Vec<f32>,
    inv_full: Vec<f32>,
    /// the largest query width / KV width / FFN width over the layers (scratch sizes)
    max_q: usize,
    max_kv: usize,
    max_ff: usize,
}

impl G4 {
    /// Elements of the f16 K (and of the V) cache of layer `i` for a session of `ctx` positions: 0 for a layer that reads another one's cache.
    pub(super) fn kv_len(&self, i: usize, ctx: usize) -> usize {
        let l = &self.layers[i];
        if l.owns_kv(i) {
            (if l.swa { self.ring_cap(ctx) } else { ctx }) * l.n_kv * l.hd
        } else {
            0
        }
    }

    /// Rows of a sliding-window layer for a session of `ctx` positions.
    pub(super) fn ring_cap(&self, ctx: usize) -> usize {
        (self.window + self.chunk).min(ctx)
    }

    /// Do all the layers have experts (the 26B-A4B)? Tests and the real-file check.
    pub(super) fn has_experts_in_every_layer(&self) -> bool {
        self.layers.iter().all(|l| l.moe.is_some())
    }

    /// Does a session of `ctx` positions use the sliding buffer (some sliding layer has fewer rows than positions)?
    pub(super) fn ring_on(&self, ctx: usize) -> bool {
        self.window + self.chunk < ctx
    }

    /// The window of the sliding layers, or 0 when a session of `ctx` positions does not use the sliding buffer.
    pub(super) fn ring_window(&self, ctx: usize) -> usize {
        if self.ring_on(ctx) { self.window } else { 0 }
    }

    /// What a SECOND model needs to read this model's cache (the MTP drafter, `gemma4_mtp.rs`): per layer (sliding?, KV heads, head dimension,
    /// the layer that owns the cache it reads), and the window of the sliding layers.
    pub(super) fn cache_geometry(&self) -> Vec<(bool, usize, usize, usize)> {
        self.layers.iter().map(|l| (l.swa, l.n_kv, l.hd, l.kv_src)).collect()
    }

    pub(super) fn window_len(&self) -> usize {
        self.window
    }
}

/// The values of an array (`head_count_kv`, `feed_forward_length`...) or one scalar repeated `n` times.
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

/// `x / sqrt(mean(x^2) + eps)` over `v`, in place: the unweighted RMS norm of the V heads (same arithmetic as `rmsnorm_inplace`, no weight).
fn rms_unweighted(v: &mut [f32], eps: f32) {
    let ss = dot_f32(v, v) / v.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let arch = "gemma4";
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer = g.u64(&key("block_count"))? as usize;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    if n_layer == 0 || n_layer > 512 || n_embd == 0 || n_embd % 2 != 0 {
        return Err(bad("block_count / embedding_length"));
    }
    // the 26B-A4B: 128 experts, 8 used, in parallel with a dense MLP (`gemma4_moe.rs`)
    let moe_cfg = moe::read_cfg(&g, &key)?;
    let n_ffs = per_layer(&g, &key("feed_forward_length"), n_layer)?;
    let heads = per_layer(&g, &key("attention.head_count"), n_layer)?;
    let kvs = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    let hd_full = g.u64(&key("attention.key_length"))? as usize;
    let hd_swa = g.u64(&key("attention.key_length_swa")).map(|x| x as usize).unwrap_or(hd_full);
    for (k, want) in [("attention.value_length", hd_full), ("attention.value_length_swa", hd_swa)] {
        if let Ok(v) = g.u64(&key(k)) {
            if v as usize != want {
                return Err(format!("{arch}.{k} = {v} differs from the key length {want}: not supported by the own engine"));
            }
        }
    }
    for hd in [hd_full, hd_swa] {
        if hd == 0 || hd % 2 != 0 || hd > crate::native::vmath::MAX_HEAD_DIM {
            return Err(format!("{arch}: head dimension {hd} is not supported"));
        }
    }
    let n_rot_full = g.u64(&key("rope.dimension_count")).map(|x| x as usize).unwrap_or(hd_full);
    let n_rot_swa = g.u64(&key("rope.dimension_count_swa")).map(|x| x as usize).unwrap_or(hd_swa);
    if n_rot_full != hd_full || n_rot_swa != hd_swa {
        // the converter writes the whole head as the rotary size ("proportional" RoPE is expressed by `rope_freqs.weight`); a partial size is not handled
        return Err(format!("{arch}.rope.dimension_count = {n_rot_full} / {n_rot_swa} differs from the head dimensions {hd_full} / {hd_swa}: not supported"));
    }
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(131072) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta_full = g.f64(&key("rope.freq_base")).unwrap_or(1_000_000.0) as f32;
    let theta_swa = g.f64(&key("rope.freq_base_swa")).unwrap_or(10_000.0) as f32;
    let window = g.u64(&key("attention.sliding_window"))? as usize;
    let final_softcap = g.f64(&key("final_logit_softcapping")).unwrap_or(0.0) as f32;
    let n_shared = g.u64(&key("attention.shared_kv_layers")).unwrap_or(0) as usize;
    let n_ple = g.u64(&key("embedding_length_per_layer_input")).unwrap_or(0) as usize;
    if n_shared >= n_layer || (n_shared > 0 && n_layer - n_shared < 2) {
        return Err(bad("attention.shared_kv_layers"));
    }
    let n_own = n_layer - n_shared;
    let swa_flags: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")).and_then(Value::as_arr) {
        Some(a) if a.len() >= n_layer => a.iter().take(n_layer).map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect(),
        _ => return Err(bad("attention.sliding_window_pattern")),
    };
    if window == 0 {
        return Err(bad("attention.sliding_window"));
    }

    let tok = Tokenizer::from_gguf(&g)?;
    let n_vocab = tok.vocab_size();
    let t = |name: &str| load_tensor(&g, name);
    let v = |name: &str| load_vec(&g, name);
    let embd = t("token_embd.weight")?;
    let output = t("token_embd.weight")?;
    if embd.cols != n_embd || embd.rows < n_vocab {
        return Err("unexpected shape of token_embd".into());
    }
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    // per-layer embeddings
    let (ple_embd, ple_proj, ple_norm) = if n_ple > 0 {
        let (te, tp, tn) = (t("per_layer_token_embd.weight")?, t("per_layer_model_proj.weight")?, v("per_layer_proj_norm.weight")?);
        if te.cols != n_layer * n_ple || te.rows < n_vocab || tp.cols != n_embd || tp.rows != n_layer * n_ple || tn.len() != n_ple {
            return Err("unexpected shape of the per-layer embedding tensors".into());
        }
        (Some(te), Some(tp), tn)
    } else {
        (None, None, Vec::new())
    };

    let mut layers: Vec<G4Layer> = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let swa = swa_flags[i];
        let hd = if swa { hd_swa } else { hd_full };
        let (n_head, n_kv, n_ff) = (heads[i], kvs[i], n_ffs[i]);
        if n_head == 0 || n_kv == 0 || n_head % n_kv != 0 || n_head > 4096 {
            return Err(bad("head counts"));
        }
        let kv_src = if i < n_own {
            i
        } else {
            let src = n_own - if swa { 2 } else { 1 };
            // the source must be a layer of the same kind with the same cache geometry
            if swa_flags[src] != swa || kvs[src] != n_kv {
                return Err(bad("attention.shared_kv_layers"));
            }
            src
        };
        let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
        let own = kv_src == i;
        let (wk, wv, k_norm) = if own {
            let wk = t(&p("attn_k.weight"))?;
            // no attn_v tensor = K == V (the global layers of the 12B)
            let wv = if g.tensors.contains_key(&p("attn_v.weight")) { Some(t(&p("attn_v.weight"))?) } else { None };
            (Some(wk), wv, v(&p("attn_k_norm.weight"))?)
        } else {
            (None, None, Vec::new())
        };
        let ple = if n_ple > 0 {
            Some(G4Ple { inp_gate: t(&p("inp_gate.weight"))?, proj: t(&p("proj.weight"))?, post_norm: v(&p("post_norm.weight"))? })
        } else {
            None
        };
        let out_scale = if g.tensors.contains_key(&p("layer_output_scale.weight")) {
            let s = v(&p("layer_output_scale.weight"))?;
            if s.len() != 1 {
                return Err(err());
            }
            s[0]
        } else {
            1.0
        };
        let l = G4Layer {
            attn_norm: v(&p("attn_norm.weight"))?,
            post_attn_norm: v(&p("post_attention_norm.weight"))?,
            ffn_norm: v(&p("ffn_norm.weight"))?,
            post_ffn_norm: v(&p("post_ffw_norm.weight"))?,
            wq: t(&p("attn_q.weight"))?,
            wk,
            wv,
            wo: t(&p("attn_output.weight"))?,
            q_norm: v(&p("attn_q_norm.weight"))?,
            k_norm,
            w_gate: t(&p("ffn_gate.weight"))?,
            w_up: t(&p("ffn_up.weight"))?,
            w_down: t(&p("ffn_down.weight"))?,
            n_ff,
            swa,
            n_head,
            n_kv,
            hd,
            kv_src,
            out_scale,
            ple,
            moe: match &moe_cfg {
                Some(mc) => Some(moe::load_layer(&g, i, mc, n_embd)?),
                None => None,
            },
        };
        let ok = l.wq.cols == n_embd && l.wq.rows == q_dim
            && l.wk.as_ref().is_none_or(|w| w.cols == n_embd && w.rows == kv_dim)
            && l.wv.as_ref().is_none_or(|w| w.cols == n_embd && w.rows == kv_dim)
            && l.wo.cols == q_dim && l.wo.rows == n_embd
            && l.w_gate.cols == n_embd && l.w_gate.rows == n_ff && l.w_up.cols == n_embd && l.w_up.rows == n_ff
            && l.w_down.cols == n_ff && l.w_down.rows == n_embd
            && l.q_norm.len() == hd && (!own || l.k_norm.len() == hd)
            && l.attn_norm.len() == n_embd && l.post_attn_norm.len() == n_embd && l.ffn_norm.len() == n_embd && l.post_ffn_norm.len() == n_embd
            && l.ple.as_ref().is_none_or(|q| q.inp_gate.cols == n_embd && q.inp_gate.rows == n_ple && q.proj.cols == n_ple && q.proj.rows == n_embd && q.post_norm.len() == n_embd);
        if !ok {
            return Err(err());
        }
        layers.push(l);
    }

    // RoPE: plain NeoX tables of the sliding layers; the global ones divide every frequency by `rope_freqs.weight` (one tensor for all global layers)
    let inv = |theta: f32, hd: usize| -> Vec<f32> { (0..hd / 2).map(|j| theta.powf(-(2.0 * j as f32) / hd as f32)).collect() };
    let inv_swa = inv(theta_swa, hd_swa);
    let mut inv_full = inv(theta_full, hd_full);
    if g.tensors.contains_key("rope_freqs.weight") {
        let f = v("rope_freqs.weight")?;
        if f.len() != hd_full / 2 {
            return Err(format!("rope_freqs.weight has {} values; expected {}", f.len(), hd_full / 2));
        }
        inv_full.iter_mut().zip(&f).for_each(|(a, b)| *a /= b);
    }

    if repack {
        let mut released: Vec<(usize, usize)> = Vec::new();
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = vec![&mut l.wq, &mut l.wo, &mut l.w_gate, &mut l.w_up, &mut l.w_down];
            ts.extend(l.wk.iter_mut());
            ts.extend(l.wv.iter_mut());
            ts.extend(l.moe.iter_mut().flat_map(|m| m.tensors_mut()));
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

    let max_q = layers.iter().map(|l| l.n_head * l.hd).max().unwrap();
    let max_kv = layers.iter().map(|l| l.n_kv * l.hd).max().unwrap();
    let max_ff = layers.iter().map(|l| l.n_ff).max().unwrap();
    let max_head = layers.iter().map(|l| l.n_head).max().unwrap();
    let g4 = G4 { layers, ple_embd, ple_proj, ple_norm, n_ple, window, chunk: RING_CHUNK, inv_swa: inv_swa.clone(), inv_full: inv_full.clone(), max_q, max_kv, max_ff };
    let n_kv0 = g4.layers[0].n_kv;
    Ok(Model {
        cfg: Config {
            n_layer, n_embd, n_ff: max_ff, n_head: max_head, n_kv: n_kv0, head_dim: hd_full.max(hd_swa), eps, n_ctx_train, n_vocab, rope_norm: false,
            embed_scale: (n_embd as f32).sqrt(), gelu: true, window, n_rot: hd_full, rope_mscale: 1.0, n_expert: 0, n_expert_used: 0, moe_norm: false,
            att_scale: 1.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap,
        },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq: inv_full,
        inv_freq_local: inv_swa,
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: None,
        mrope: None,
        lora: None,
        oss: None,
        lag: None,
        g4: Some(g4),
        ds2: None,
        glm: None,
        bl3: None,
        ds41: None,
        attn_temp: None,
        q4x: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
    })
}

/// Test switches: planted bugs read from the environment under `cfg(test)` (see `gemma4_tests.rs`); always false in the program.
#[cfg(test)]
pub(super) fn planted(n: u32) -> bool {
    std::env::var("BURITI_PLANT_G4").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn planted(_n: u32) -> bool {
    false
}

/// Planted bugs of the image path (a20 G4VIS; `BURITI_PLANT_A20_G4VIS=n` from the built test executable); always false in the program.
#[cfg(test)]
pub(super) fn planted_vis(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A20_G4VIS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn planted_vis(_n: u32) -> bool {
    false
}

/// Planted bugs of the real-head-dimension tests (A21-S32, `BURITI_PLANT_A21_G4DIMS=n`, run from the built test executable); always false in the program.
/// 1: the upper half of V is zeroed in a layer with head dimension above 256 (only the real 512 sees it); 2: the FFN gate is clamped to +-8.
#[cfg(test)]
fn plant_a21(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A21_G4DIMS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant_a21(_n: u32) -> bool {
    false
}

/// Planted bugs of the audio round (`BURITI_PLANT_A20_G4AUD=n`, defects 24 and 25 live here, the others in `audio/g4.rs`).
#[cfg(test)]
fn plant_a20(n: u32) -> bool {
    crate::native::audio::g4::plant() == n
}
#[cfg(not(test))]
#[inline(always)]
fn plant_a20(_n: u32) -> bool {
    false
}

impl Model {
    /// One token at `pos`: the batch path with a batch of one.
    pub(super) fn forward_g4(&self, g: &G4, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_g4(g, s, &[token], pos, want_logits)
    }

    pub(super) fn forward_batch_g4(&self, g: &G4, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        self.forward_core_g4(g, s, tokens, &[], start, want_logits)
    }

    /// With image vectors (a20 G4VIS): `embds` = (index in `tokens`, vector of `n_embd` values), as `forward_batch_embd`. Without them it is `forward_batch_g4`.
    pub(super) fn forward_batch_g4_embd(&self, g: &G4, s: &mut Session, tokens: &[u32], embds: &[(usize, &[f32])], start: usize, want_logits: bool) {
        self.forward_core_g4(g, s, tokens, embds, start, want_logits)
    }

    /// Is this the Gemma 4 text model (the only one that takes the Gemma 4 vision tower)?
    pub(crate) fn is_gemma4(&self) -> bool {
        self.g4.is_some()
    }

    /// `out[i] = W xs[i]` for the `n` rows of `xs`: `matvec` for one, `matmat` for a batch.
    fn mm_g4(&self, t: &Tensor, xs: &[f32], n: usize, out: &mut [f32]) {
        if n == 1 {
            self.matvec(t, xs, out, &mut ActCache::default());
        } else {
            self.matmat(t, xs, n, t.rows, out);
        }
    }

    /// The batch is cut into pieces of at most `chunk` tokens, each one through ALL the layers before the next (what token by token does too;
    /// the kernels give the same bits for any batch size), so a sliding layer never needs more than `window + chunk` rows.
    fn forward_core_g4(&self, g: &G4, s: &mut Session, tokens: &[u32], embds: &[(usize, &[f32])], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        assert!(embds.iter().all(|(i, v)| *i < n && v.len() == self.cfg.n_embd), "gemma4: embedding with an invalid index or size");
        if start == 0 && !planted(10) {
            s.g4_base = 0; // a new sequence: the sliding buffers start at position 0 (defect 10: not reset)
        }
        let piece = if planted(11) { g.chunk + 2 } else { g.chunk.max(1) }; // defect 11: pieces longer than the free rows
        let mut off = 0;
        while off < n {
            let m = (n - off).min(piece);
            // the image vectors that fall inside this piece, with their index inside it
            let ev: Vec<(usize, &[f32])> = embds.iter().filter(|(i, _)| *i >= off && *i < off + m).map(|&(i, v)| (if planted_vis(4) { i } else { i - off }, v)).collect();
            self.forward_piece_g4(g, s, &tokens[off..off + m], &ev, start + off, want_logits && off + m == n);
            off += m;
        }
    }

    fn forward_piece_g4(&self, g: &G4, s: &mut Session, tokens: &[u32], embds: &[(usize, &[f32])], start: usize, want_logits: bool) {
        let n = tokens.len();
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let mm = &self.gguf.mmap[..];
        let ctx = s.ctx;
        assert!(start + n <= ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "gemma4: position or token out of range");
        let n_layer = c.n_layer;

        // sliding buffer: when the rows of the sliding layers run out, the last `window - 1` positions move to the front
        if g.ring_on(ctx) && start + n - 1 - s.g4_base >= g.ring_cap(ctx) {
            let nb = start.saturating_sub(g.window - 1) + usize::from(planted(8)); // defect 8: one row too few is kept
            let (shift, keep) = (nb - s.g4_base, start - nb);
            for (li, l) in g.layers.iter().enumerate() {
                if l.swa && l.owns_kv(li) {
                    let kvd = l.n_kv * l.hd;
                    s.k[li].copy_within(shift * kvd..(shift + keep) * kvd, 0);
                    s.v[li].copy_within(shift * kvd..(shift + keep) * kvd, 0);
                }
            }
            s.g4_base = nb;
        }

        // embedding x sqrt(n_embd)
        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        x.iter_mut().for_each(|v| *v *= c.embed_scale);
        // an image vector replaces the scaled token embedding as it is (llama.cpp does not scale a raw embedding); its per-layer table row is the one of
        // token 0 (the padding row), whatever the placeholder id is; the per-layer projection below reads the vector
        let mut is_img = vec![false; n];
        let x_tok = if planted_vis(3) && !embds.is_empty() { Some(x.clone()) } else { None }; // a20 defect 3: the per-layer projection reads the token embedding
        for &(i, v) in embds {
            assert!(i < n && v.len() == n_embd, "gemma4: image vector with an invalid index or size");
            x[i * n_embd..(i + 1) * n_embd].copy_from_slice(v);
            if planted_vis(1) || plant_a20(24) { // defect 24 (audio): scaled like a token embedding
                x[i * n_embd..(i + 1) * n_embd].iter_mut().for_each(|e| *e *= c.embed_scale); // a20 defect 1: the vector is scaled like a token embedding
            }
            is_img[i] = !planted_vis(2) && !plant_a20(25); // defect 25 (audio): the per-layer row of the placeholder token itself // a20 defect 2: the table row of the placeholder token is used
        }

        // per-layer embedding inputs for every token and layer: `n_layer * n_ple` values per token
        let np = g.n_ple;
        let mut ple_in: Vec<f32> = Vec::new();
        if let (Some(te), Some(tp)) = (&g.ple_embd, &g.ple_proj) {
            let w = n_layer * np;
            ple_in = vec![0.0f32; n * w];
            let tok_scale = (np as f32).sqrt() / 2.0f32.sqrt();
            let proj_scale = 1.0 / (n_embd as f32).sqrt();
            let mut proj = vec![0.0f32; n * w];
            self.mm_g4(tp, x_tok.as_ref().unwrap_or(&x), n, &mut proj);
            let mut tmp = vec![0.0f32; np];
            for i in 0..n {
                let row = &mut ple_in[i * w..(i + 1) * w];
                dequant_row(te.dtype, te.row(mm, if is_img[i] { 0 } else { tokens[i] as usize }), row);
                row.iter_mut().for_each(|v| *v *= tok_scale);
                for l in 0..n_layer {
                    let pc: Vec<f32> = proj[i * w + l * np..i * w + (l + 1) * np].iter().map(|v| v * proj_scale).collect();
                    rmsnorm(&mut tmp, &pc, &g.ple_norm, c.eps);
                    for (r, q) in row[l * np..(l + 1) * np].iter_mut().zip(&tmp) {
                        // (projection part) + (table part), the projection part scaled by 1/sqrt(2) like the table part
                        *r = q * std::f32::consts::FRAC_1_SQRT_2 + *r;
                    }
                }
            }
            if planted(6) {
                ple_in.fill(0.0); // defect 6: the per-layer embedding input is zero
            }
        }

        let mut xn = vec![0.0f32; n * n_embd];
        let mut tmp = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * g.max_q];
        let mut kk = vec![0.0f32; n * g.max_kv];
        let mut vv = vec![0.0f32; n * g.max_kv];
        let mut att = vec![0.0f32; n * g.max_q];
        let mut gate = vec![0.0f32; n * g.max_ff];
        let mut up = vec![0.0f32; n * g.max_ff];
        let mut pg = vec![0.0f32; n * np.max(1)];

        // sin/cos of every rotary pair of the batch for both layer kinds (they have different head sizes)
        let table = |inv: &[f32]| -> (usize, Vec<(f32, f32)>) {
            let half = inv.len();
            let mut cs = vec![(0f32, 0f32); n * half];
            for i in 0..n {
                let p = if planted(17) && n > 1 && i == 1 { start + i + 1 } else { start + i };
                for j in 0..half {
                    let (sn, co) = rope_sin_cos(p as f32 * inv[j]);
                    cs[i * half + j] = (sn, co);
                }
            }
            (half, cs)
        };
        let (half_swa, cs_swa) = table(&g.inv_swa);
        let (half_full, cs_full) = table(&g.inv_full);

        for (li, l) in g.layers.iter().enumerate() {
            let (hd, n_head, n_kv) = (l.hd, l.n_head, l.n_kv);
            let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
            let group = n_head / n_kv;
            let own = l.owns_kv(li);
            // the first position held in row 0 of this layer's cache (0 for a global layer, and for every layer without the sliding buffer)
            let base = if l.swa { s.g4_base } else { 0 };
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            self.mm_g4(&l.wq, &xn, n, &mut q[..n * q_dim]);
            if own {
                self.mm_g4(l.wk.as_ref().unwrap(), &xn, n, &mut kk[..n * kv_dim]);
                match &l.wv {
                    Some(wv) => self.mm_g4(wv, &xn, n, &mut vv[..n * kv_dim]),
                    // K == V: V is the raw k projection (defect 4 takes the NORMED, roped k instead: done below)
                    None => vv[..n * kv_dim].copy_from_slice(&kk[..n * kv_dim]),
                }
            }
            let (half, cs) = if l.swa { (half_swa, &cs_swa) } else { (half_full, &cs_full) };
            for i in 0..n {
                let pos = start + i;
                let qi = &mut q[i * q_dim..(i + 1) * q_dim];
                qi.chunks_mut(hd).for_each(|h| rmsnorm_inplace(h, &l.q_norm, c.eps));
                let cs_i = &cs[i * half..(i + 1) * half];
                for h in 0..n_head {
                    rope_cs(&mut qi[h * hd..(h + 1) * hd], cs_i, false);
                }
                if own {
                    let (ki, vi) = (&mut kk[i * kv_dim..(i + 1) * kv_dim], &mut vv[i * kv_dim..(i + 1) * kv_dim]);
                    if !planted(2) {
                        vi.chunks_mut(hd).for_each(|h| rms_unweighted(h, c.eps)); // the V norm (defect 2: omitted)
                    }
                    ki.chunks_mut(hd).for_each(|h| rmsnorm_inplace(h, &l.k_norm, c.eps));
                    for h in 0..n_kv {
                        rope_cs(&mut ki[h * hd..(h + 1) * hd], cs_i, false);
                    }
                    if planted(4) && l.wv.is_none() {
                        vi.copy_from_slice(ki); // defect 4: K == V takes the normed, roped k as V
                    }
                    if plant_a21(1) && hd > 256 {
                        vi[256..].fill(0.0); // A21 defect 1: only a head dimension above 256 loses half of V
                    }
                    let row = pos - base;
                    store_f16(ki, &mut s.k[li][row * kv_dim..(row + 1) * kv_dim]);
                    store_f16(vi, &mut s.v[li][row * kv_dim..(row + 1) * kv_dim]);
                }
            }
            // the cache this layer reads (defect 1: a shared layer reads the wrong source)
            let src = if planted(1) && l.kv_src != li { if l.kv_src > 0 { l.kv_src - 1 } else { 0 } } else { l.kv_src };
            let window = g.window;
            // the scale is 1.0 (defect 3: 1/sqrt(head_dim))
            let scale = if planted(3) { 1.0 / (hd as f32).sqrt() } else { 1.0 };
            let sliding = if planted(5) { !l.swa } else { l.swa };
            let (kc, vc) = (&s.k[src], &s.v[src]);
            att[..n * q_dim].par_chunks_mut(group * hd).enumerate().for_each_init(
                || vec![0.0f32; group * ctx],
                |sc, (idx, out)| {
                    let (i, gi) = (idx / n_kv, idx % n_kv);
                    let qg = &q[i * q_dim + gi * group * hd..i * q_dim + (gi + 1) * group * hd];
                    let pos = start + i;
                    let t0 = if sliding { (pos + 1).saturating_sub(window) } else { 0 };
                    let r0 = if planted(9) { t0 } else { t0 - base }; // defect 9: the row offset of the sliding buffer is ignored
                    attend_group(qg, &kc[r0 * kv_dim..], &vc[r0 * kv_dim..], pos - t0, gi, group, hd, kv_dim, scale, sc, out);
                    #[cfg(test)]
                    {
                        // planted bug of thread_tests (BURITI_PLANT_A20_THREADS=6): sliding-window attention differs in a pool of exactly 2 threads
                        if idx == 0 && crate::native::model::a20_plant("THREADS") == 6 && rayon::current_num_threads() == 2 {
                            out[0] += 1e-2;
                        }
                    }
                },
            );
            self.mm_g4(&l.wo, &att[..n * q_dim], n, &mut tmp);
            for i in 0..n {
                let mut o = vec![0.0f32; n_embd];
                rmsnorm(&mut o, &tmp[i * n_embd..(i + 1) * n_embd], &l.post_attn_norm, c.eps);
                x[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            }

            // FFN: GeGLU with the tanh GELU, then the post norm
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            let nf = l.n_ff;
            self.mm_g4(&l.w_gate, &xn, n, &mut gate[..n * nf]);
            self.mm_g4(&l.w_up, &xn, n, &mut up[..n * nf]);
            if plant_a21(2) {
                gate[..n * nf].iter_mut().for_each(|g| *g = g.clamp(-8.0, 8.0)); // A21 defect 2: large gate values are cut
            }
            for i in 0..n {
                gelu_mul(&mut gate[i * nf..(i + 1) * nf], &up[i * nf..(i + 1) * nf]);
            }
            self.mm_g4(&l.w_down, &gate[..n * nf], n, &mut tmp);
            // the 26B-A4B: `tmp` becomes post_ffw_norm_1(dense) + post_ffw_norm_2(experts); the common post norm below follows
            if let Some(m) = &l.moe {
                self.g4_moe_ffn(m, &l.ffn_norm, &x, &mut tmp, n);
            }
            for i in 0..n {
                let mut o = vec![0.0f32; n_embd];
                rmsnorm(&mut o, &tmp[i * n_embd..(i + 1) * n_embd], &l.post_ffn_norm, c.eps);
                x[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            }

            // per-layer embedding branch: x += post_norm(proj(gelu(inp_gate x) * ple[l]))
            if let Some(p) = &l.ple {
                let w = n_layer * np;
                self.mm_g4(&p.inp_gate, &x, n, &mut pg[..n * np]);
                for i in 0..n {
                    gelu_mul(&mut pg[i * np..(i + 1) * np], &ple_in[i * w + li * np..i * w + (li + 1) * np]);
                }
                self.mm_g4(&p.proj, &pg[..n * np], n, &mut tmp);
                for i in 0..n {
                    let mut o = vec![0.0f32; n_embd];
                    rmsnorm(&mut o, &tmp[i * n_embd..(i + 1) * n_embd], &p.post_norm, c.eps);
                    x[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                }
            }
            // the learned per-layer scalar (defect 7: omitted)
            if !planted(7) && l.out_scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= l.out_scale);
            }
        }

        super::gemma4_mtp::sink_rows(&x, n, n_embd, &self.out_norm, c.eps); // the final normalized row of every token, only when the speculative pass asks (no-op otherwise)
        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
            if !planted(12) {
                self.scale_logits(&mut s.logits); // the final logit soft cap (defect 12: not applied)
            }
        }
    }
}

impl Session {
    /// Gemma 4 sliding buffer: may the cache be rewound to `common` positions? The sliding layers must still hold the last `window - 1` positions
    /// before `common` (they are read by the next token): true when the first row held (`g4_base`) is not after them. Otherwise nothing of the
    /// sliding layers can be reused: the answer is 0 (start again from position 0, the caller re-prefills). Without the buffer: `common` as it is.
    pub(crate) fn g4_clamp_rewind(&mut self, common: usize) -> usize {
        if self.g4_window == 0 || self.g4_base <= common.saturating_sub(self.g4_window - 1) {
            return common;
        }
        self.g4_base = 0;
        0
    }

    /// First position held in row 0 of the sliding layers (tests).
    #[cfg(test)]
    pub(crate) fn g4_base(&self) -> usize {
        self.g4_base
    }
}
