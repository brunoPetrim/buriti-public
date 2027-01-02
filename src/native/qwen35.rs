//! Qwen3.5 (arch `qwen35`: Gated DeltaNet linear attention in 3 of every 4 layers, full attention in the 4th) in the own
//! engine. Submodule of `model.rs` (it uses the private `Tensor`, `Session`, `matvec`, `matmat`, `rope`...), like
//! `starcoder2.rs`: the forward pass of the other families is not touched; `Model::forward*` come here when `q35` exists.
//!
//! What the model is, read from the llama.cpp b12606 sources as text (`src/models/qwen35.cpp`, `delta-net-base.cpp`,
//! `ggml/src/ggml-cpu/ops.cpp` for `ggml_gated_delta_net` and `ggml_ssm_conv`; MIT) and from the GGUF of Qwen3.5-0.8B:
//! - every layer: `x += mixer(rmsnorm(x, attn_norm))`, then `x += ffn(rmsnorm(x, post_attention_norm))` with a plain SwiGLU
//!   FFN (the `+1` of the Hugging Face norms is already folded into the GGUF weights);
//! - the mixer of layer `i` is full attention when `(i + 1) % full_attention_interval == 0`, else Gated DeltaNet;
//! - **full attention**: `attn_q` has `2 * head_dim * n_head` rows, per head `[query | gate]`; RMSNorm per head on the query
//!   and key, NeoX RoPE on the first `rope.dimension_count` dimensions (text-only IMRoPE has the same position on every
//!   axis, so it is plain NeoX), scale `1/sqrt(head_dim)`, the output is multiplied by `sigmoid(gate)` before `attn_output`;
//! - **Gated DeltaNet**: `qkv = attn_qkv(x)` (`[q | k | v]`, `2 * S * H_k + S * H_v` channels), `z = attn_gate(x)`,
//!   `beta = sigmoid(ssm_beta(x))`, `g = softplus(ssm_alpha(x) + ssm_dt.bias) * ssm_a` (`ssm_a` is `-exp(A_log)`, negative);
//!   a causal depthwise convolution of width 4 over the channels (the last 3 inputs are the conv state) and SiLU; `q` and
//!   `k` are L2-normalised per head; per value head `h` (key head `h % H_k`, as the ggml broadcast does) the state `M`
//!   (`S x S`) evolves token by token: `M *= exp(g)`, `d = (v - M k) * beta`, `M += d k^T`, `out = (M q) / sqrt(S)`; the
//!   output is `rmsnorm(out, ssm_norm) * silu(z)` per head, then `ssm_out`;
//! - tied embeddings, vocabulary 248320. Some published files keep the multi-token-prediction block after the trunk
//!   (`nextn_predict_layers`): it is not a layer of the trunk, `qwen35_mtp.rs` uses it to propose tokens (A68).
//!
//! **Liquid LFM2 (arch `lfm2`, round a21, NEVER RUN on a real file)** shares this path: the same layer skeleton (`attn_norm`, a mixer,
//! `ffn_norm`, SwiGLU), with a gated short convolution (`Mixer::Conv`) in the layers whose `head_count_kv` is 0 and plain attention (no
//! output gate, no `+1` fold; `Q35::lfm`) in the others. The convolution state (the last `L - 1` inputs of every channel) lives in
//! `Rec::conv` like the one of the Gated DeltaNet, so the checkpoint ring, the resume rules and the batch == sequential check cover it.
//!
//! Recurrent state: a KV cache can be cut at any position, a recurrent state cannot. A session keeps the state after the
//! last position it computed (`RecSlot::cur`, `cur_len`) and one **checkpoint** (the state after the prompt minus its
//! last token, taken by `run` before the last token and the generation). `RecSlot::resume` decides what a new prompt may
//! reuse: the live state when the new prompt continues exactly from it, else the checkpoint when the shared prefix covers
//! it, else nothing (state zeroed). It never returns a length the state does not have.
//!
//! Speculative decoding (A68): the batch that verifies a draft moves the recurrent state past the tokens that turn out to be wrong. Before
//! that batch the state is copied (`RecSlot::begin_undo`) and the batch logs the few inputs of the state update of every token (convolution
//! inputs, normalised q/k/v rows, the two gates). `Model::spec_rewind` puts the copy back and applies the logged updates of the accepted
//! tokens only, with the same kernel and the same inputs, so the state has the same bits as token by token and no weight is read again.
//!
//! One code path (generic Rust; the matrix products use the engine's kernels with AVX2 where they have it). Single token
//! and batch run the SAME function (`forward_core`); only the matrix product differs (`matvec` for one token, `matmat`
//! for a batch, which the engine already keeps strictly equal), so batch == sequential is bit-exact by construction and
//! is tested, state bytes included.

use super::*;

/// Only in tests: planted defects (CLAUDE.md principle 3). Outside the tests `planted` is always false and disappears.
#[cfg(test)]
pub(super) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
#[inline(always)]
fn planted(id: u32) -> bool {
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || (id >= 100 && id < 200 && a21_plant_env() == id) || (id >= 200 && a21_plant_env3() == id) || (id >= 240 && id < 350 && a24_plant_env() == id) || (id >= 350 && id < 360 && a35_plant_env() == id) || (id >= 390 && id < 400 && a39_plant_env() == id) || (id >= 400 && id < 410 && a40_plant_env() == id)
}
/// `BURITI_PLANT_A40_CLEFBB=<id>` (ids 400 to 402, only the hidden rows of every position that the Clef decision head reads; round a40): read once per process.
#[cfg(test)]
fn a40_plant_env() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A40_CLEFBB").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// `BURITI_PLANT_A39_QKVZ=<id>` (ids 390 to 393, the fused `ssm_in` of Qwen3-Next, round a39; 394 and 395, the merged Qwen3.5 tensors, round a71): read once per process.
#[cfg(test)]
fn a39_plant_env() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A39_QKVZ").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// `BURITI_PLANT_A35_LFMMOE=<id>` (ids 350 and 351, only the LFM2-MoE router and experts; round a35): read once per process.
#[cfg(test)]
fn a35_plant_env() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A35_LFMMOE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// `BURITI_PLANT_A24_LFMX=<id>` (ids from 240: the sliding window of LFM2, the sliding KV buffer, the d1 refusal; round a24, x11): read once per process.
#[cfg(test)]
fn a24_plant_env() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A24_LFMX").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// `BURITI_PLANT_A21_LFM3=<id>` (ids from 200, only the LFM3 pieces; round a21, s30): read once per process.
#[cfg(test)]
fn a21_plant_env3() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A21_LFM3").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// `BURITI_PLANT_A21_LFM2=<id>` (ids from 100, only the LFM2 pieces; round a21): read once per process, so the lead can run the test executable with a defect planted.
#[cfg(test)]
fn a21_plant_env() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A21_LFM2").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_id: u32) -> bool {
    false
}

/// The two per-head gate projections: separate tensors (Qwen3.5) or one fused `ssm_ba` (Qwen3-Next), whose rows are grouped
/// per key head: `[beta of its r value heads | alpha of its r value heads]`, `r = H_v / H_k`.
pub(super) enum Ba {
    Split { beta: Tensor, alpha: Tensor },
    Fused(Tensor),
}

/// The two big input projections of a Gated DeltaNet layer: separate tensors `attn_qkv` + `attn_gate` (Qwen3.5), or ONE fused
/// `ssm_in` (Qwen3-Next, HF `in_proj_qkvz`) of `2 * key_dim + 2 * value_dim` rows grouped per key head g:
/// `[q_g (S rows) | k_g (S rows) | v of its r value heads (r * S rows) | z of its r value heads (r * S rows)]`, `r = H_v / H_k`.
/// The fused product is computed as it is and its OUTPUT is de-interleaved (each row is its own dot product, so the numbers
/// are those of the split tensors; the weights are never copied).
pub(super) enum Qkvz {
    Split { wqkv: Tensor, wz: Tensor },
    Fused(Tensor),
}

pub(super) struct LinLayer {
    qkvz: Qkvz,
    ba: Ba,
    /// `conv_dim` rows of `conv_k` taps (tap `conv_k - 1` multiplies the newest input)
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    /// `-exp(A_log)`
    a: Vec<f32>,
    norm: Vec<f32>,
    wout: Tensor,
}

pub(super) struct AttnLayer {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// Liquid LFM3: `attn_gate` (`n_head` rows): `sigmoid(attn_gate(xn))` scales the attention output of each head before `attn_output`
    gate: Option<Tensor>,
    /// Liquid LFM3: a sliding-window layer (the last `Q35::n_swa` positions, the second RoPE base, no `rope_freqs`)
    swa: bool,
}

/// LFM2 gated short convolution: `in_proj` gives `[B | C | x]` (3 * n_embd rows); the mixer is `out_proj(C * conv(B * x))` with a causal
/// depthwise convolution of `l_cache` taps (no bias, no activation; tap `l_cache - 1` multiplies the newest input).
pub(super) struct ConvLayer {
    in_proj: Tensor,
    /// `n_embd` rows of `l_cache` taps
    conv: Vec<f32>,
    out_proj: Tensor,
}

pub(super) enum Mixer {
    Attn(AttnLayer),
    Lin(LinLayer),
    Conv(ConvLayer),
}

/// The FFN of a layer: a plain SwiGLU (Qwen3.5 dense) or routed experts plus a gated shared expert (Qwen3.5-MoE, Qwen3-Next).
pub(super) enum Ffn {
    Dense { w_gate: Tensor, w_up: Tensor, w_down: Tensor },
    Moe(MoeFfn),
    /// Liquid LFM2-MoE: routed experts with a sigmoid router and a correction bias, no shared expert
    MoeSig(SigMoe),
}

pub(super) struct SigMoe {
    moe: Moe,
    /// `exp_probs_b.bias`: one value per expert, only used to choose the experts
    bias: Vec<f32>,
    route: crate::native::laguna::router::Route,
    /// width of one expert
    n_ff: usize,
}

pub(super) struct MoeFfn {
    moe: Moe,
    sh_gate: Tensor,
    sh_up: Tensor,
    sh_down: Tensor,
    /// `ffn_gate_inp_shexp`: one vector of `n_embd`; `sigmoid(dot(x, v))` scales the shared expert's output
    sh_inp: Vec<f32>,
}

pub(super) struct Q35Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    ffn: Ffn,
    /// Liquid LFM3 sandwich norms (`post_attention_norm`, `post_ffw_norm`): applied to the output of the mixer / of the FFN before the residual add; both or none
    post_attn: Option<Vec<f32>>,
    post_ffn: Option<Vec<f32>>,
}

pub(super) struct Q35 {
    layers: Vec<Q35Layer>,
    /// state size per head (`S`), key heads, value heads, conv taps
    s: usize,
    h_k: usize,
    h_v: usize,
    conv_k: usize,
    conv_dim: usize,
    key_dim: usize,
    value_dim: usize,
    /// RoPE frequencies of the `n_rot / 2` rotary pairs
    inv_freq: Vec<f32>,
    /// value head `h` reads key head `h / (H_v / H_k)` (Qwen3-Next: llama.cpp repeats q and k "interleaved") instead of `h % H_k`
    /// (Qwen3.5: the ggml broadcast; its converter already reordered the value heads)
    interleave: bool,
    /// width of the FFN scratch: the dense FFN size, or the shared expert's
    ff_scratch: usize,
    /// Liquid LFM2: attention without the output gate (`attn_q` has `n_head * head_dim` rows) and `Mixer::Conv` layers; `s`, `h_k`, `h_v`, `conv_dim` are not used
    lfm: bool,
    /// embedding width (the size of one LFM2 convolution state: `n_embd * (conv_k - 1)`)
    n_embd: usize,
    /// Liquid LFM3: window of the sliding-window attention layers (0 = none) and their RoPE frequencies (the second base, no `rope_freqs`);
    /// `inv_freq` is then the table of the global layers (base divided by `rope_freqs`, so only part of each head rotates)
    n_swa: usize,
    inv_freq_swa: Vec<f32>,
    /// A24: rows a sliding-window layer keeps beyond its window (the sliding KV buffer, see `ring_cap`); a field so that the tests can use a small one
    chunk: usize,
    /// A68: the multi-token-prediction block of the file, used only to propose tokens (`qwen35_mtp.rs`)
    pub(super) mtp: Option<Box<mtp::Head>>,
    /// A70 (Ternary Bonsai 2): the weights of the file are rotated and their inputs need the matching transform (`hadamard.rs`); only on the trunk, `mm35` reads it there
    had: Option<crate::native::hadamard::Had>,
}

/// What a layer pass reads and writes besides the residual stream: the KV rows of the layers of one `Q35` and its recurrent state. The trunk
/// passes the caches of the session, the multi-token-prediction head its own (A68).
struct LayerCx<'a> {
    ctx: usize,
    g4_base: &'a mut usize,
    k: &'a mut [Vec<u16>],
    v: &'a mut [Vec<u16>],
    rec: &'a mut RecSlot,
}

impl Q35 {
    /// Rows of the K (and of the V) cache of a sliding-window layer for a session of `ctx` positions (A24, the ring of Gemma 4 applied to LFM2/LFM3:
    /// the batch is cut into pieces of at most `chunk` tokens and, when the rows run out, the last `window - 1` positions move to the front).
    pub(super) fn ring_cap(&self, ctx: usize) -> usize {
        (self.n_swa + self.chunk).min(ctx)
    }

    /// Does a session of `ctx` positions use the sliding buffer (a sliding layer has fewer rows than positions)?
    pub(super) fn ring_on(&self, ctx: usize) -> bool {
        self.n_swa > 0 && self.n_swa + self.chunk < ctx
    }

    /// The window of the sliding layers, or 0 when a session of `ctx` positions does not use the buffer (the value of `Session::g4_window`).
    pub(super) fn ring_window(&self, ctx: usize) -> usize {
        if self.ring_on(ctx) { self.n_swa } else { 0 }
    }

    /// Rows of the KV cache of layer `i` (an attention layer) for a session of `ctx` positions.
    pub(super) fn kv_rows(&self, i: usize, ctx: usize) -> usize {
        match &self.layers[i].mixer {
            Mixer::Attn(a) if a.swa && self.ring_on(ctx) => self.ring_cap(ctx),
            _ => ctx,
        }
    }

    /// does layer `i` keep a KV cache (full attention)?
    pub(super) fn has_kv(&self, i: usize) -> bool {
        matches!(self.layers[i].mixer, Mixer::Attn(_))
    }

    /// bytes of recurrent state one session keeps for one copy (conv + delta state of every linear layer)
    pub(super) fn state_bytes(&self) -> usize {
        let lin = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Lin(_))).count();
        let conv = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Conv(_))).count();
        lin * (self.h_v * self.s * self.s + self.conv_dim * (self.conv_k - 1)) * 4 + conv * self.n_embd * (self.conv_k - 1) * 4
    }
}

/// The recurrent state of a session: per model layer (empty for the attention layers).
#[derive(Clone)]
pub(crate) struct Rec {
    /// Gated DeltaNet state, `H_v` blocks of `S x S` (`M[j * S + i]`, `j` = value index)
    pub(super) st: Vec<Vec<f32>>,
    /// conv state: per channel the last `conv_k - 1` inputs, oldest first
    pub(super) conv: Vec<Vec<f32>>,
    /// extra recurrent vectors of a model that has more state than Qwen3.5 (Qwen3.8-Flash-Next: the n-gram window and the n-gram convolution history); empty for Qwen3.5
    pub(super) aux: Vec<Vec<f32>>,
    /// number of positions the state has absorbed
    pub(super) len: usize,
}

impl Rec {
    /// Copies `from` into the buffers of `self` (the shapes are those of the same model).
    fn copy_from(&mut self, from: &Rec) {
        for (d, s) in self.st.iter_mut().zip(&from.st).chain(self.conv.iter_mut().zip(&from.conv)).chain(self.aux.iter_mut().zip(&from.aux)) {
            d.copy_from_slice(s);
        }
        self.len = from.len;
    }

    fn zeroed(&self) -> Rec {
        Rec { st: self.st.iter().map(|v| vec![0.0; v.len()]).collect(), conv: self.conv.iter().map(|v| vec![0.0; v.len()]).collect(), aux: self.aux.iter().map(|v| vec![0.0; v.len()]).collect(), len: 0 }
    }

    /// Only for a planted defect: a zeroed state that claims the position of the live one.
    #[allow(dead_code)]
    fn zeroed_keep_len(&self) -> Rec {
        Rec { len: self.len, ..self.zeroed() }
    }
}

/// Live state + the checkpoints of a session (see the module comment).
pub(crate) struct RecSlot {
    pub(super) cur: Rec,
    /// the state right before the last prompt token (taken by `run`), so a repeated or extended prompt restarts from there
    ckpt: Option<Rec>,
    /// the checkpoint ring (D198): snapshots at every multiple of `stride` positions of the prefill, sorted by `len`; each one
    /// is valid for the first `len` tokens of the session. At most `max_slots` of them (memory = `max_slots` states).
    ring: Vec<Rec>,
    stride: usize,
    max_slots: usize,
    /// A68: the state before the last speculative batch (kept allocated between batches: a copy into touched memory costs no page faults)
    spare: Option<Rec>,
    /// A68: the logged inputs of the state updates of the last speculative batch
    undo: Option<Undo>,
}

/// The state updates of one speculative batch (A68), see `RecSlot::begin_undo`.
struct Undo {
    /// position the state was at before the batch
    start: usize,
    /// true only while the batch itself runs; a later pass that finds a closed log drops it
    open: bool,
    layers: Vec<UndoLayer>,
}

#[derive(Default)]
struct UndoLayer {
    /// inputs of the causal convolution, one row per token
    conv_in: Vec<f32>,
    /// Gated DeltaNet: the `[q | k | v]` rows the delta rule read, one per token
    qkv: Vec<f32>,
    /// Gated DeltaNet: decay and learning rate, one per token and value head
    g: Vec<f32>,
    b: Vec<f32>,
}

/// Pushes the first `m` rows of `rows` (`dim` channels each) through a convolution state of `k` values per channel, oldest first.
fn push_conv(st: &mut [f32], rows: &[f32], m: usize, dim: usize, k: usize) {
    for ch in 0..dim {
        let sc = &mut st[ch * k..(ch + 1) * k];
        for j in 0..k {
            // the window is the last `k` values of [old state, new rows]
            sc[j] = if m + j < k { sc[m + j] } else { rows[(m + j - k) * dim + ch] };
        }
    }
}

/// Memory rule of the ring: `budget` bytes (from `ring_budget_for`, derived from the free RAM; `BURITI_Q35_RING_MB` overrides it) hold at most
/// 32 snapshots of `state_bytes` each; the stride spreads them over the whole context (`ceil(ctx / slots)` rounded up to a
/// multiple of 64, at least 64), so a session never keeps more than `ctx / stride <= slots` snapshots. A model whose state
/// does not fit twice in the budget (the 27B: hundreds of MB) gets no ring (0, 0), the behaviour of before.
/// Returns `(stride, max_slots)`.
pub(super) fn ring_plan(state_bytes: usize, ctx: usize, budget: usize) -> (usize, usize) {
    let slots = if state_bytes == 0 { 0 } else { (budget / state_bytes).min(32) };
    if slots < 2 || ctx < 128 {
        return (0, 0);
    }
    let stride = ctx.div_ceil(slots).div_ceil(64) * 64;
    let stride = stride.max(64);
    (stride, (ctx / stride).min(slots))
}

/// Environment override of the ring budget in MiB (`0` switches the ring off). There is no web setting for it.
fn ring_override_mb() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_Q35_RING_MB").ok().and_then(|s| s.trim().parse::<usize>().ok()))
}

/// Requests at once the server plans for this model (`parallel::slots_plan`); the ring budget is shared between them. Set by
/// `native/mod.rs` once the plan is known (the first session is created before it and counts as 1).
static PARALLEL_HINT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// Planted 255 (A24): the recurrent state is NOT restarted when the sliding KV buffer refuses a rewind (always false outside the tests).
pub(crate) fn plant_keep_state() -> bool {
    planted(255)
}

pub(crate) fn set_parallel_hint(slots: usize) {
    PARALLEL_HINT.store(slots.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// Ring budget of ONE session, derived from the machine (the "adapt to the hardware" premise). Pure: the memory figures are
/// arguments, so the tests inject them. `total_mb` / `avail_mb` are the RAM of the machine and what is free NOW (the weights
/// and the KV caches already created are not free any more, so they are not counted twice).
/// - `override_mb` (the env variable) wins, whatever the machine;
/// - headroom = what the plans of `fit.rs` may still use (total minus the system margin, capped by the free RAM minus
///   512 MiB); under 256 MiB of headroom there is no ring (budget 0: the behaviour of before the ring);
/// - otherwise 20% of the headroom shared by the `parallel` slots (each slot has its own ring), at least 32 MiB and at
///   most 256 MiB (the fixed value of before: weak machines get less, roomy machines keep exactly what they had; a higher
///   ceiling was not measured).
pub(super) fn ring_budget_for(total_mb: u64, avail_mb: Option<u64>, parallel: usize, override_mb: Option<usize>) -> usize {
    if let Some(mb) = override_mb {
        return mb << 20;
    }
    let mut headroom = total_mb as f64 - crate::fit::system_margin_mb(total_mb as f64);
    if let Some(a) = avail_mb {
        headroom = headroom.min(a as f64 - 512.0);
    }
    if headroom < 256.0 {
        return 0;
    }
    let parallel = if planted(70) { 1 } else { parallel }; // planted: the slots are ignored
    let share = (headroom * 0.2 / parallel.max(1) as f64) as usize;
    share.clamp(32, 256) << 20
}

fn ring_budget() -> usize {
    #[cfg(test)]
    {
        // the tests must not depend on the machine they run on: the old fixed budget unless the environment sets one
        ring_override_mb().map_or(256 << 20, |mb| mb << 20)
    }
    #[cfg(not(test))]
    {
        let (total, avail) = crate::embeddings::measure_ram();
        ring_budget_for(total, avail, PARALLEL_HINT.load(std::sync::atomic::Ordering::Relaxed), ring_override_mb())
    }
}

impl RecSlot {
    pub(crate) fn len(&self) -> usize {
        self.cur.len
    }

    /// A68: before a speculative batch: keeps a copy of the live state and starts the log of its updates.
    fn begin_undo(&mut self, n_layers: usize) {
        match &mut self.spare {
            Some(sp) => sp.copy_from(&self.cur),
            None => self.spare = Some(self.cur.clone()),
        }
        self.undo = Some(Undo { start: self.cur.len, open: true, layers: (0..n_layers).map(|_| UndoLayer::default()).collect() });
    }

    /// Keeps a copy of the live state as the checkpoint (it is valid for the first `len()` positions of the session).
    pub(crate) fn checkpoint(&mut self) {
        self.ckpt = Some(self.cur.clone());
    }

    /// Ring: how far a prefill batch that starts at `start` may go (`end` as asked): not past the next multiple of
    /// `stride`, so the state can be snapshotted exactly there. Batches are bit-identical however they are split.
    pub(crate) fn cap_batch(&self, start: usize, end: usize) -> usize {
        if self.max_slots == 0 {
            return end;
        }
        end.min((start / self.stride + 1) * self.stride)
    }

    /// Ring: called after a prefill batch; snapshots the live state when it sits on a multiple of `stride` (and is not the
    /// last-token position, which `checkpoint` keeps).
    pub(crate) fn mark(&mut self, last_cut: usize) {
        let at = self.cur.len;
        if self.max_slots == 0 || at == 0 || at % self.stride != 0 || at == last_cut {
            return;
        }
        let snap = if planted(34) { self.cur.zeroed_keep_len() } else { self.cur.clone() };
        self.ring.retain(|r| r.len != at);
        self.ring.push(snap);
        self.ring.sort_by_key(|r| r.len);
        while self.ring.len() > self.max_slots {
            self.ring.remove(0);
        }
    }

    /// Snapshots held in the ring, for the tests.
    #[cfg(test)]
    pub(crate) fn ring_lens(&self) -> Vec<usize> {
        self.ring.iter().map(|r| r.len).collect()
    }

    /// Tests: a ring with a chosen stride and slot count.
    #[cfg(test)]
    pub(crate) fn set_ring(&mut self, stride: usize, max_slots: usize) {
        self.stride = stride.max(1);
        self.max_slots = max_slots;
        self.ring.clear();
    }

    /// How many positions of the session may be kept when the new prompt shares `common` leading tokens with it, and the
    /// state afterwards equals the state after exactly that many positions. `common` is already limited to leave at
    /// least the last prompt token to compute.
    /// - the live state already is at `common`: keep it;
    /// - else the newest snapshot (the last-token checkpoint or a ring entry) that is not beyond `common`: restore it;
    /// - else zero the state and start from nothing.
    /// Snapshots beyond the restored position describe tokens that are about to be replaced: they are dropped.
    pub(crate) fn resume(&mut self, common: usize) -> usize {
        if self.cur.len == common {
            return common;
        }
        let lim = if planted(32) { usize::MAX } else { common }; // planted: a snapshot beyond the edit is used
        let best = if planted(30) {
            None
        } else {
            let from_ring = if planted(33) { None } else { self.ring.iter().filter(|r| r.len <= lim).max_by_key(|r| r.len) };
            let from_ckpt = self.ckpt.as_ref().filter(|r| r.len <= lim);
            match (from_ckpt, from_ring) {
                (Some(a), Some(b)) => Some(if a.len >= b.len { a } else { b }),
                (a, b) => a.or(b),
            }
        };
        if let Some(c) = best {
            let c = c.clone();
            let n = c.len;
            self.cur = c;
            self.ring.retain(|r| r.len <= n);
            if self.ckpt.as_ref().is_some_and(|k| k.len > n) {
                self.ckpt = None;
            }
            if planted(35) {
                return (n + self.stride).min(common); // planted: the restored snapshot is claimed to sit one stride further
            }
            return n;
        }
        if planted(31) {
            // planted defect: keeps the old state while the cache is cut at 0 (a state not reset between conversations)
            self.cur.len = 0;
            return 0;
        }
        self.cur = self.cur.zeroed();
        self.ckpt = None;
        self.ring.clear();
        0
    }

    /// Starts over: a zeroed state at position 0, no checkpoint, no snapshot. Used when the sliding KV buffer cannot be rewound to the position the state was restored to.
    pub(crate) fn restart(&mut self) {
        if self.cur.len == 0 && self.ckpt.is_none() && self.ring.is_empty() {
            return;
        }
        self.cur = self.cur.zeroed();
        self.ckpt = None;
        self.ring.clear();
    }

    /// The state bytes (conv then delta state of every layer) for the tests that compare two sessions bit by bit.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for v in self.cur.conv.iter().chain(&self.cur.st).chain(&self.cur.aux) {
            for x in v {
                out.extend(x.to_le_bytes());
            }
        }
        out
    }
}

pub(super) fn new_rec(q: &Q35, ctx: usize) -> RecSlot {
    let lin = |l: &Q35Layer| matches!(l.mixer, Mixer::Lin(_));
    let is_conv = |l: &Q35Layer| matches!(l.mixer, Mixer::Conv(_));
    let cur = Rec {
        st: q.layers.iter().map(|l| if lin(l) { vec![0.0; q.h_v * q.s * q.s] } else { Vec::new() }).collect(),
        conv: q.layers.iter().map(|l| if lin(l) { vec![0.0; q.conv_dim * (q.conv_k - 1)] } else if is_conv(l) { vec![0.0; q.n_embd * (q.conv_k - 1)] } else { Vec::new() }).collect(),
        aux: Vec::new(),
        len: 0,
    };
    new_rec_with(cur, q.state_bytes(), ctx)
}

/// The ring plan and the slot of a session whose live state is `cur` (`state_bytes` per copy): shared by Qwen3.5 and Qwen3.8-Flash-Next.
pub(super) fn new_rec_with(cur: Rec, state_bytes: usize, ctx: usize) -> RecSlot {
    let budget = ring_budget();
    let (stride, max_slots) = ring_plan(state_bytes, ctx, budget);
    // one line per distinct plan (every slot of a model creates a session with the same numbers)
    static LAST: std::sync::Mutex<Option<(usize, usize, usize, usize)>> = std::sync::Mutex::new(None);
    let sig = (budget, stride, max_slots, state_bytes);
    if !cfg!(test) && LAST.lock().map(|mut l| l.replace(sig) != Some(sig)).unwrap_or(false) {
        eprintln!(
            "[native] Qwen3.5 checkpoint ring: budget {} MiB per session ({}), state {:.1} MiB, {} snapshots every {} tokens (context {})",
            budget >> 20,
            if ring_override_mb().is_some() { "BURITI_Q35_RING_MB" } else { "from free RAM" },
            state_bytes as f64 / 1048576.0,
            max_slots,
            stride,
            ctx
        );
    }
    RecSlot { cur, ckpt: None, ring: Vec::new(), stride: stride.max(1), max_slots, spare: None, undo: None }
}

// ------------------------------------------------------------------ BURITI_DIAG phase timing (time per phase of the forward)

/// Phases of `forward_core` timed with `BURITI_DIAG=1` (nanoseconds, summed over all calls of the process).
pub(super) const PH_NAMES: [&str; 11] = ["lin matmuls in", "conv+silu", "l2 norm q/k", "gates", "delta rule (gdn)", "gated norm", "lin matmul out", "attention", "ffn", "lm head", "other"];
pub(super) static PH: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

fn diag_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("BURITI_DIAG").is_some())
}

#[inline(always)]
fn ph_start() -> Option<std::time::Instant> {
    if diag_on() { Some(std::time::Instant::now()) } else { None }
}

#[inline(always)]
fn ph_end(t: Option<std::time::Instant>, i: usize) {
    if let Some(t) = t {
        PH[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

// ------------------------------------------------------------------ small math, one definition for every path

#[inline(always)]
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// ggml's softplus: `log(1 + exp(x))`, `x` itself above 20.
#[inline(always)]
pub(super) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Dot product with 8 accumulators (fixed order: lanes, then pairwise); the length is a multiple of 8 in every model.
#[inline(always)]
pub(super) fn dot8(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut tail = 0f32;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// The same sum in a different order (a planted defect: "chunked" summation that differs from the sequential one).
#[allow(dead_code)]
fn dot_reversed(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).rev().map(|(x, y)| x * y).sum()
}

/// `x / sqrt(sum(x^2) + eps)` per head (ggml: `rms_norm(x, eps / n) / sqrt(n)`).
pub(super) fn l2_norm_head(v: &mut [f32], eps: f32) {
    let ss = if planted(7) { 1.0 } else { dot8(v, v) };
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// One value head of the Gated DeltaNet over `n` tokens, state `m` updated in place. `q`/`k`/`v` are token-major with the
/// given row strides (`q`/`k`: the head's `S` values at `t * q_stride`, ...), `g`/`beta` hold the head's scalar per token.
/// Writes `out[t * S .. (t + 1) * S]`. The same function serves one token and a batch: a head is independent of the others
/// and its tokens are processed in order, so only the order of the operations inside decides the result.
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_head(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], beta: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if gdn_avx2_enabled() && !(planted(20) && n > 1) {
            assert!(m.len() >= s * s && out.len() >= n * s);
            if n > 0 {
                assert!(q.len() >= (n - 1) * q_stride + s && k.len() >= (n - 1) * k_stride + s && v.len() >= (n - 1) * v_stride + s && g.len() >= n && beta.len() >= n);
            }
            // SAFETY: AVX2 was detected at run time; the bounds the kernel reads and writes were asserted above.
            return unsafe { gdn_head_avx2(s, n, m, q, q_stride, k, k_stride, v, v_stride, g, beta, out) };
        }
    }
    // ARM64: the NEON twin of the AVX2 kernel (same operations and order as the generic path, so the bytes are identical)
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(test)]
        let forced_generic = GDN_GENERIC.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let forced_generic = false;
        // the planted defects 8, 16 and 20 live in the generic function: with one of them on, the kernel must not take the head (the x86 branch does the same for 20)
        let planted_in_generic = planted(8) || planted(16) || (planted(20) && n > 1);
        if !forced_generic && !planted_in_generic && neon_gdn::enabled() {
            // SAFETY: NEON is part of ARMv8 (aarch64); the kernel asserts the bounds it reads and writes; `enabled` ran the self-test.
            return unsafe { neon_gdn::gdn_head_neon(s, n, m, q, q_stride, k, k_stride, v, v_stride, g, beta, out) };
        }
    }
    gdn_head_generic(s, n, m, q, q_stride, k, k_stride, v, v_stride, g, beta, out)
}

/// AVX2 (no FMA, on purpose) takes the path when the CPU has it and `BURITI_FORCE_GENERIC` is not set. In tests the
/// switch `GDN_GENERIC` can force the generic function inside one process, to compare the two interleaved.
#[cfg(target_arch = "x86_64")]
fn gdn_avx2_enabled() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if GDN_GENERIC.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    *OK.get_or_init(|| !crate::native::force_generic() && std::is_x86_feature_detected!("avx2"))
}

// ARM64: NEON kernel of the recurrence; off ARM64 it is compiled for the tests only (emulated, `neon_emu.rs`).
#[cfg(any(target_arch = "aarch64", test))]
#[path = "neon_gdn.rs"]
pub(super) mod neon_gdn;

#[cfg(test)]
pub(super) static GDN_GENERIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The delta rule on AVX2. It computes EXACTLY the same float operations as `gdn_head_generic` (one multiply and one add per
/// product, never an FMA; the 8 lanes of the accumulator are the 8 accumulators of `dot8`, reduced in the same order), so the
/// result is bit-identical to the generic path; what changes is the memory traffic: the rows of `M` are independent (row `j`
/// only needs `delta[j]`, which only depends on row `j`), so each row is read once per token and, in a batch, kept in L1
/// while all the tokens go through it, instead of two passes over the whole `S x S` matrix per token.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_avx2(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], beta: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let scale = if planted(8) { 1.0 } else { 1.0 / (s as f32).sqrt() };
    let nv = s / 8;
    let tail_from = nv * 8;
    // `dot8`'s final reduction: ((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7)), then `+ tail`
    #[inline(always)]
    unsafe fn red(acc: __m256) -> f32 {
        let h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)); // [a0+a4, a1+a5, a2+a6, a3+a7]
        let p = _mm_add_ps(h, _mm_shuffle_ps(h, h, 0b10_11_00_01)); // [h0+h1, h1+h0, h2+h3, h3+h2]
        _mm_cvtss_f32(_mm_add_ss(p, _mm_movehl_ps(p, p)))
    }
    let eg: Vec<f32> = (0..n).map(|t| if planted(16) { 1.0 } else { g[t].exp() }).collect();
    for j in 0..s {
        let row = m.as_mut_ptr().add(j * s);
        for t in 0..n {
            let kt = k.as_ptr().add(t * k_stride);
            let qt = q.as_ptr().add(t * q_stride);
            let egv = _mm256_set1_ps(if planted(50) && j % 2 == 1 { 1.0 } else { eg[t] });
            // decay and `M k`
            let mut acc = _mm256_setzero_ps();
            for c in 0..nv {
                let r = _mm256_mul_ps(_mm256_loadu_ps(row.add(c * 8)), egv);
                _mm256_storeu_ps(row.add(c * 8), r);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(r, _mm256_loadu_ps(kt.add(c * 8))));
            }
            let mut tail = 0f32;
            for i in tail_from..s {
                let r = *row.add(i) * eg[t];
                *row.add(i) = r;
                tail += r * *kt.add(i);
            }
            let dot = red(acc) + tail;
            let d = (*v.get_unchecked(t * v_stride + j) - dot) * beta[t];
            // `M += d k^T` and `M q`
            let dv = _mm256_set1_ps(d);
            let mut acc = _mm256_setzero_ps();
            for c in 0..nv {
                let r = _mm256_add_ps(_mm256_loadu_ps(row.add(c * 8)), _mm256_mul_ps(dv, _mm256_loadu_ps(kt.add(c * 8))));
                _mm256_storeu_ps(row.add(c * 8), r);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(r, _mm256_loadu_ps(qt.add(c * 8))));
            }
            let mut tail = 0f32;
            for i in tail_from..s {
                let r = *row.add(i) + d * *kt.add(i);
                *row.add(i) = r;
                tail += r * *qt.add(i);
            }
            *out.get_unchecked_mut(t * s + j) = (red(acc) + tail) * scale;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gdn_head_generic(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], beta: &[f32], out: &mut [f32]) {
    let scale = if planted(8) { 1.0 } else { 1.0 / (s as f32).sqrt() };
    let mut delta = vec![0f32; s];
    for t in 0..n {
        let (qt, kt, vt) = (&q[t * q_stride..t * q_stride + s], &k[t * k_stride..t * k_stride + s], &v[t * v_stride..t * v_stride + s]);
        let eg = if planted(16) { 1.0 } else { g[t].exp() };
        let b = beta[t];
        // decay and `M k` in one pass over each row
        for j in 0..s {
            let row = &mut m[j * s..(j + 1) * s];
            for x in row.iter_mut() {
                *x *= eg;
            }
            let dot = if planted(20) && n > 1 { dot_reversed(row, kt) } else { dot8(row, kt) };
            delta[j] = (vt[j] - dot) * b;
        }
        // `M += d k^T` and `M q` in one pass
        let o = &mut out[t * s..(t + 1) * s];
        for j in 0..s {
            let row = &mut m[j * s..(j + 1) * s];
            let d = delta[j];
            for (x, kk) in row.iter_mut().zip(kt) {
                *x += d * kk;
            }
            o[j] = (if planted(20) && n > 1 { dot_reversed(row, qt) } else { dot8(row, qt) }) * scale;
        }
    }
}

// ------------------------------------------------------------------ Kimi Delta Attention (D198): SYNTHETIC ONLY

/// One value head of Kimi Delta Attention (KDA) over `n` tokens, state `m` updated in place. It is the Gated DeltaNet of
/// `gdn_head` with ONE change: the decay gate is a vector over the key channels (`g[t * g_stride + i]`, the log-decay of key
/// channel `i`, <= 0) instead of one scalar per head. With the state stored as `M[j * S + i]` (`j` = value index, `i` = key
/// index) the step is `M[j][i] *= exp(g[i])`, `d = (v - M k) * beta`, `M += d k^T`, `out = (M q) / sqrt(S)`: the operations after
/// the decay are the ones of `gdn_head`, in the same order. Written from the published description of the recurrence
/// (`S_t = (I - beta k k^T) Diag(alpha_t) S_{t-1} + beta k v^T`); no KDA model file was read or run, there is no loader and no
/// model uses it: it is tested on synthetic data only, so no model may be marked native because of it.
#[allow(clippy::too_many_arguments, dead_code)]
pub(super) fn kda_head(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], g_stride: usize, beta: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if gdn_avx2_enabled() {
            assert!(m.len() >= s * s && out.len() >= n * s);
            if n > 0 {
                assert!(q.len() >= (n - 1) * q_stride + s && k.len() >= (n - 1) * k_stride + s && v.len() >= (n - 1) * v_stride + s && g.len() >= (n - 1) * g_stride + s && beta.len() >= n);
            }
            // SAFETY: AVX2 was detected at run time; the bounds the kernel reads and writes were asserted above.
            return unsafe { kda_head_avx2(s, n, m, q, q_stride, k, k_stride, v, v_stride, g, g_stride, beta, out) };
        }
    }
    kda_head_generic(s, n, m, q, q_stride, k, k_stride, v, v_stride, g, g_stride, beta, out)
}

#[allow(clippy::too_many_arguments, dead_code)]
fn kda_head_generic(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], g_stride: usize, beta: &[f32], out: &mut [f32]) {
    let scale = 1.0 / (s as f32).sqrt();
    let mut delta = vec![0f32; s];
    let mut eg = vec![0f32; s];
    for t in 0..n {
        let (qt, kt, vt) = (&q[t * q_stride..t * q_stride + s], &k[t * k_stride..t * k_stride + s], &v[t * v_stride..t * v_stride + s]);
        for (i, e) in eg.iter_mut().enumerate() {
            // planted 61: the gate of channel 0 for every channel (a per-head scalar by mistake)
            *e = g[t * g_stride + if planted(61) { 0 } else { i }].exp();
        }
        let b = beta[t];
        for j in 0..s {
            let row = &mut m[j * s..(j + 1) * s];
            if planted(60) {
                // planted 60: the gate indexed by the value row instead of the key channel
                let e = eg[j];
                for x in row.iter_mut() {
                    *x *= e;
                }
            } else {
                for (x, e) in row.iter_mut().zip(&eg) {
                    *x *= e;
                }
            }
            delta[j] = (vt[j] - dot8(row, kt)) * b;
        }
        let o = &mut out[t * s..(t + 1) * s];
        for j in 0..s {
            let row = &mut m[j * s..(j + 1) * s];
            let d = delta[j];
            for (x, kk) in row.iter_mut().zip(kt) {
                *x += d * kk;
            }
            o[j] = dot8(row, qt) * scale;
        }
    }
}

/// AVX2 version of `kda_head_generic` (no FMA, same operations and order, so the bytes are identical): the decay vector is
/// multiplied lane by lane instead of broadcasting one scalar.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, dead_code)]
unsafe fn kda_head_avx2(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], g_stride: usize, beta: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let scale = 1.0 / (s as f32).sqrt();
    let nv = s / 8;
    let tail_from = nv * 8;
    #[inline(always)]
    unsafe fn red(acc: __m256) -> f32 {
        let h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let p = _mm_add_ps(h, _mm_shuffle_ps(h, h, 0b10_11_00_01));
        _mm_cvtss_f32(_mm_add_ss(p, _mm_movehl_ps(p, p)))
    }
    let eg: Vec<f32> = (0..n * s).map(|x| g[(x / s) * g_stride + x % s].exp()).collect();
    for j in 0..s {
        let row = m.as_mut_ptr().add(j * s);
        for t in 0..n {
            let kt = k.as_ptr().add(t * k_stride);
            let qt = q.as_ptr().add(t * q_stride);
            let et = eg.as_ptr().add(t * s);
            let mut acc = _mm256_setzero_ps();
            for c in 0..nv {
                let r = _mm256_mul_ps(_mm256_loadu_ps(row.add(c * 8)), _mm256_loadu_ps(et.add(c * 8)));
                _mm256_storeu_ps(row.add(c * 8), r);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(r, _mm256_loadu_ps(kt.add(c * 8))));
            }
            let mut tail = 0f32;
            for i in tail_from..s {
                let r = *row.add(i) * *et.add(i);
                *row.add(i) = r;
                tail += r * *kt.add(i);
            }
            let dot = red(acc) + tail;
            let d = (*v.get_unchecked(t * v_stride + j) - dot) * beta[t];
            let dv = _mm256_set1_ps(d);
            let mut acc = _mm256_setzero_ps();
            for c in 0..nv {
                let r = _mm256_add_ps(_mm256_loadu_ps(row.add(c * 8)), _mm256_mul_ps(dv, _mm256_loadu_ps(kt.add(c * 8))));
                _mm256_storeu_ps(row.add(c * 8), r);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(r, _mm256_loadu_ps(qt.add(c * 8))));
            }
            let mut tail = 0f32;
            for i in tail_from..s {
                let r = *row.add(i) + d * *kt.add(i);
                *row.add(i) = r;
                tail += r * *qt.add(i);
            }
            *out.get_unchecked_mut(t * s + j) = (red(acc) + tail) * scale;
        }
    }
}

/// `arch`: `qwen35` (dense), `qwen35moe` (routed + shared experts, same recurrence) or `qwen3next` (the same plus fused `ssm_ba`,
/// interleaved key-head mapping and no multi-axis RoPE sections).
pub(super) fn load(g: Gguf, repack: bool, arch: &str) -> Result<Model, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let is_moe = arch != "qwen35" && arch != "clef";
    let interleave = arch == "qwen3next";
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer_all = g.u64(&key("block_count"))? as usize;
    // multi-token-prediction blocks come after the trunk: never layers of the trunk, the first one can propose tokens (`mtp::load_head`)
    let n_next = g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    if n_next >= n_layer_all {
        return Err(bad("nextn_predict_layers"));
    }
    let n_layer = n_layer_all - n_next;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    // dense: the FFN width. MoE: the width of ONE routed expert (`cfg.n_ff` is what `moe_token` uses); the dense key may be absent
    let (n_expert, n_expert_used, n_ff, n_ff_sh) = if is_moe {
        let ne = g.u64(&key("expert_count"))? as usize;
        let nu = g.u64(&key("expert_used_count"))? as usize;
        if ne == 0 || nu == 0 || nu > ne || ne > 4096 {
            return Err(bad("expert_count"));
        }
        let dense = g.u64(&key("feed_forward_length")).map(|x| x as usize).unwrap_or(0);
        let fe = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(if dense > 0 { dense / nu } else { 0 });
        let fs = g.u64(&key("expert_shared_feed_forward_length")).map(|x| x as usize).unwrap_or(dense);
        if fe == 0 || fs == 0 {
            return Err(bad("expert_feed_forward_length"));
        }
        // a scale of the routing weights other than 1 is not implemented: refuse rather than compute wrong numbers
        if let Some(sc) = g.f64(&key("expert_weights_scale")) {
            if sc != 0.0 && sc != 1.0 {
                return Err(format!("{arch}.expert_weights_scale = {sc}: not supported by the own engine"));
            }
        }
        (ne, nu, fe, fs)
    } else {
        let n_ff = g.u64(&key("feed_forward_length"))? as usize;
        (0, 0, n_ff, n_ff)
    };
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
            return Err(format!("qwen35.attention.value_length = {x} differs from key_length = {head_dim}: not supported by the own engine"));
        }
    }
    // text only: the three used rotary sections add up to the number of pairs, the 4th is 0 (checked: every axis then carries the text position)
    if let Some(list) = g.meta.get(&key("rope.dimension_sections")).and_then(Value::as_arr) {
        let list: Vec<usize> = list.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("rope.dimension_sections"))).collect::<Result<_, _>>()?;
        if list.len() < 3 || list.iter().any(|&x| x > 4096) || list[3..].iter().any(|&x| x != 0) || list[..3].iter().sum::<usize>() != n_rot / 2 {
            return Err(bad("rope.dimension_sections"));
        }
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
    let had = crate::native::hadamard::Had::load(&g, h_v, h_k)?;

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
    let (q_dim, kv_dim) = (n_head * head_dim, n_kv * head_dim);
    let mut layers = Vec::with_capacity(n_layer);
    let load_layer = |i: usize, recurrent: bool| -> Result<Q35Layer, String> {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let mixer = if recurrent {
            // Qwen3-Next files store the two projections fused as `ssm_in`; the split names keep the old path (planted 393: never fused)
            let use_fused = interleave && !planted(393) && !g.tensors.contains_key(&p("attn_qkv.weight")) && g.tensors.contains_key(&p("ssm_in.weight"));
            let qkvz = if use_fused {
                let w = t(&p("ssm_in.weight"))?;
                if w.cols != n_embd || w.rows != conv_dim + value_dim {
                    return Err(format!("unexpected tensor shapes in layer {i}: ssm_in has {} rows of {} columns, expected {} rows of {n_embd} (2 * key_dim + 2 * value_dim)", w.rows, w.cols, conv_dim + value_dim));
                }
                Qkvz::Fused(w)
            } else {
                // the converter of llama.cpp b13683 writes the matrices that read the same input merged, one after the other: `[qkv | gate]`
                let merged = p("attn_qkv_gate.weight");
                if !interleave && g.tensors.contains_key(&merged) {
                    let w = t(&merged)?;
                    if w.cols != n_embd || w.rows != conv_dim + value_dim {
                        return Err(err());
                    }
                    if planted(394) {
                        Qkvz::Split { wqkv: w.slice_rows(value_dim, conv_dim), wz: w.slice_rows(0, value_dim) } // planted: the gate first
                    } else {
                        Qkvz::Split { wqkv: w.slice_rows(0, conv_dim), wz: w.slice_rows(conv_dim, value_dim) }
                    }
                } else {
                    Qkvz::Split { wqkv: t(&p("attn_qkv.weight"))?, wz: t(&p("attn_gate.weight"))? }
                }
            };
            let l = LinLayer {
                qkvz,
                ba: if interleave {
                    Ba::Fused(t(&p("ssm_ba.weight")).or_else(|_| t(&p("ssm_beta_alpha.weight")))?)
                } else if g.tensors.contains_key(&p("ssm_beta_alpha.weight")) {
                    let w = t(&p("ssm_beta_alpha.weight"))?; // `[beta | alpha]`, same converter
                    if w.cols != n_embd || w.rows != 2 * h_v {
                        return Err(err());
                    }
                    let (b, a) = if planted(395) { (h_v, 0) } else { (0, h_v) }; // planted: alpha first
                    Ba::Split { beta: w.slice_rows(b, h_v), alpha: w.slice_rows(a, h_v) }
                } else {
                    Ba::Split { beta: t(&p("ssm_beta.weight"))?, alpha: t(&p("ssm_alpha.weight"))? }
                },
                conv: v(&p("ssm_conv1d.weight"))?,
                dt_bias: v(&p("ssm_dt.bias"))?,
                a: v(&p("ssm_a"))?,
                norm: v(&p("ssm_norm.weight"))?,
                wout: t(&p("ssm_out.weight"))?,
            };
            let ok = match &l.qkvz {
                    Qkvz::Split { wqkv, wz } => wqkv.cols == n_embd && wqkv.rows == conv_dim && wz.cols == n_embd && wz.rows == value_dim,
                    Qkvz::Fused(w) => w.cols == n_embd && w.rows == conv_dim + value_dim,
                }
                && match &l.ba {
                    Ba::Split { beta, alpha } => beta.cols == n_embd && beta.rows == h_v && alpha.cols == n_embd && alpha.rows == h_v,
                    Ba::Fused(ba) => ba.cols == n_embd && ba.rows == 2 * h_v,
                }
                && l.conv.len() == conv_dim * conv_k
                && l.dt_bias.len() == h_v && l.a.len() == h_v && l.norm.len() == s
                && l.wout.cols == value_dim && l.wout.rows == n_embd;
            if !ok {
                return Err(err());
            }
            Mixer::Lin(l)
        } else {
            let l = AttnLayer { wq: t(&p("attn_q.weight"))?, wk: t(&p("attn_k.weight"))?, wv: t(&p("attn_v.weight"))?, wo: t(&p("attn_output.weight"))?, q_norm: v(&p("attn_q_norm.weight"))?, k_norm: v(&p("attn_k_norm.weight"))?, gate: None, swa: false };
            let ok = l.wq.cols == n_embd && l.wq.rows == 2 * q_dim
                && l.wk.cols == n_embd && l.wk.rows == kv_dim
                && l.wv.cols == n_embd && l.wv.rows == kv_dim
                && l.wo.cols == q_dim && l.wo.rows == n_embd
                && l.q_norm.len() == head_dim && l.k_norm.len() == head_dim;
            if !ok {
                return Err(err());
            }
            Mixer::Attn(l)
        };
        let ffn = if is_moe {
            let gate_inp = v(&p("ffn_gate_inp.weight"))?;
            let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
            if gate_inp.len() != n_expert * n_embd
                || gate.cols != n_embd || gate.rows != n_expert * n_ff
                || up.cols != n_embd || up.rows != n_expert * n_ff
                || down.cols != n_ff || down.rows != n_expert * n_embd
            {
                return Err(format!("unexpected expert shapes in layer {i}"));
            }
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff, n_ff), up: up.slice_rows(e * n_ff, n_ff), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            let m = MoeFfn { moe: Moe { gate_inp, experts, oss: None }, sh_gate: t(&p("ffn_gate_shexp.weight"))?, sh_up: t(&p("ffn_up_shexp.weight"))?, sh_down: t(&p("ffn_down_shexp.weight"))?, sh_inp: v(&p("ffn_gate_inp_shexp.weight"))? };
            if m.sh_inp.len() != n_embd
                || m.sh_gate.cols != n_embd || m.sh_gate.rows != n_ff_sh
                || m.sh_up.cols != n_embd || m.sh_up.rows != n_ff_sh
                || m.sh_down.cols != n_ff_sh || m.sh_down.rows != n_embd
            {
                return Err(format!("unexpected shared-expert shapes in layer {i}"));
            }
            Ffn::Moe(m)
        } else {
            let f = Ffn::Dense { w_gate: t(&p("ffn_gate.weight"))?, w_up: t(&p("ffn_up.weight"))?, w_down: t(&p("ffn_down.weight"))? };
            if let Ffn::Dense { w_gate, w_up, w_down } = &f {
                if !(w_gate.cols == n_embd && w_gate.rows == n_ff && w_up.cols == n_embd && w_up.rows == n_ff && w_down.cols == n_ff && w_down.rows == n_embd) {
                    return Err(format!("unexpected tensor shapes in layer {i}"));
                }
            }
            f
        };
        let l = Q35Layer { attn_norm: v(&p("attn_norm.weight"))?, post_norm: v(&p("post_attention_norm.weight"))?, mixer, ffn, post_attn: None, post_ffn: None };
        if l.attn_norm.len() != n_embd || l.post_norm.len() != n_embd {
            return Err(format!("unexpected tensor shapes in layer {i}"));
        }
        Ok(l)
    };
    for i in 0..n_layer {
        layers.push(load_layer(i, (i + 1) % interval != 0)?);
    }
    let mut head = mtp::load_head(&g, n_next, n_layer, n_embd, n_vocab, &load_layer);
    let out_norm = v("output_norm.weight")?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of output_norm".into());
    }

    // same repacking of Q4_K/Q6_K... as the other families (layer matrices only, never the embedding)
    if repack {
        for l in layers.iter_mut().chain(head.iter_mut().map(|h| h.layer_mut())) {
            let mut ts: Vec<&mut Tensor> = Vec::new();
            match &mut l.ffn {
                Ffn::Dense { w_gate, w_up, w_down } => ts.extend([w_gate, w_up, w_down]),
                Ffn::MoeSig(m) => {
                    for e in m.moe.experts.iter_mut() {
                        ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
                    }
                }
                Ffn::Moe(m) => {
                    ts.extend([&mut m.sh_gate, &mut m.sh_up, &mut m.sh_down]);
                    for e in m.moe.experts.iter_mut() {
                        ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
                    }
                }
            }
            match &mut l.mixer {
                Mixer::Attn(a) => ts.extend([&mut a.wq, &mut a.wk, &mut a.wv, &mut a.wo]),
                Mixer::Lin(a) => {
                    match &mut a.qkvz {
                        Qkvz::Split { wqkv, wz } => ts.extend([wqkv, wz]),
                        Qkvz::Fused(w) => ts.push(w),
                    }
                    ts.push(&mut a.wout);
                    match &mut a.ba {
                        Ba::Split { beta, alpha } => ts.extend([beta, alpha]),
                        Ba::Fused(ba) => ts.push(ba),
                    }
                }
                Mixer::Conv(c) => ts.extend([&mut c.in_proj, &mut c.out_proj]),
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let inv_freq: Vec<f32> = (0..n_rot / 2).map(|i| theta.powf(-(2.0 * i as f32) / n_rot as f32)).collect();
    let geometry = |layers: Vec<Q35Layer>| Q35 { layers, s, h_k, h_v, conv_k, conv_dim, key_dim, value_dim, inv_freq: inv_freq.clone(), interleave, ff_scratch: n_ff_sh, lfm: false, n_embd, n_swa: 0, inv_freq_swa: Vec::new(), chunk: super::gemma4::RING_CHUNK, mtp: None, had: None };
    let mut q35 = geometry(layers);
    q35.had = had;
    q35.mtp = head.map(|h| Box::new(h.finish(&geometry)));
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot, rope_mscale: 1.0, n_expert, n_expert_used, moe_norm: is_moe, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq_local: inv_freq.clone(),
        inv_freq,
        inv_freq_long: Vec::new(),
        attn_temp: None,
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: Some(q35),
        q4x: None,
        mrope: None,
        lora: None,
        lag: None,
        g4: None,
        oss: None,
        ds2: None,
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

/// Liquid LFM2 (arch `lfm2`, dense) and LFM2-MoE (arch `lfm2moe`, round a21 s29: the same blocks, but the layers that have `ffn_gate_inp` route over
/// experts instead of the dense SwiGLU) and Liquid LFM3 (arch `lfm3`, round a21 s30: see the comment before `is_l3`). Names and rules read from llama.cpp
/// (`src/models/lfm2.cpp`, `llama-model.cpp` LLM_ARCH_LFM2; MIT) as text, never run:
/// - keys: `lfm2.block_count`, `embedding_length`, `attention.head_count`, `attention.head_count_kv` (ONE VALUE PER LAYER, 0 = a
///   convolution layer), `shortconv.l_cache`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, optional `attention.key_length`;
/// - tensors per layer: `attn_norm` (the operator norm), `ffn_norm`, SwiGLU `ffn_gate`/`ffn_up`/`ffn_down`, then either
///   `attn_q`/`attn_k`/`attn_v`/`attn_output`/`attn_q_norm`/`attn_k_norm` or `shortconv.in_proj`/`shortconv.conv`/`shortconv.out_proj`;
/// - model: `token_embd` (tied output) and the final norm, which the converter names `token_embd_norm` (`output_norm` is accepted too).
pub(super) fn load_lfm2(g: Gguf, repack: bool, arch: &str) -> Result<Model, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({what})");
    let n_layer = g.u64(&key("block_count"))? as usize;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_head = g.u64(&key("attention.head_count"))? as usize;
    let conv_k = g.u64(&key("shortconv.l_cache"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32;
    let theta = g.f64(&key("rope.freq_base")).unwrap_or(1_000_000.0) as f32;
    if n_layer == 0 || n_layer > 512 || n_embd == 0 || n_head == 0 || n_embd % n_head != 0 || conv_k < 2 || conv_k > 16 {
        return Err(bad("lfm2"));
    }
    // one head count per layer; a single number means that every layer attends
    let per_layer: Vec<usize> = match g.meta.get(&key("attention.head_count_kv")) {
        Some(v) => match v.as_arr() {
            Some(list) => list.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("attention.head_count_kv"))).collect::<Result<_, _>>()?,
            None => vec![g.u64(&key("attention.head_count_kv"))? as usize; n_layer],
        },
        None => return Err(bad("attention.head_count_kv")),
    };
    if per_layer.len() != n_layer {
        return Err(bad("attention.head_count_kv"));
    }
    // every attention layer has the same number of key/value heads (the session allocates one width for all of them)
    let n_kv = per_layer.iter().copied().max().unwrap_or(0);
    if n_kv == 0 || n_kv > n_head || n_head % n_kv != 0 || per_layer.iter().any(|&k| k != 0 && k != n_kv) {
        return Err(bad("attention.head_count_kv"));
    }
    let head_dim = g.u64(&key("attention.key_length")).map(|x| x as usize).unwrap_or(n_embd / n_head);
    let n_rot = g.u64(&key("rope.dimension_count")).map(|x| x as usize).unwrap_or(head_dim);
    if head_dim == 0 || head_dim % 2 != 0 || head_dim > 512 || n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
        return Err(bad("attention"));
    }
    // Liquid LFM3 (arch `lfm3`, round a21 s30; names read from the header of LiquidAI/LFM3-1.7B-GGUF and from llama.cpp `src/models/lfm3.cpp`, MIT):
    // the LFM2 blocks plus sliding-window attention layers (`attention.sliding_window_pattern`, a bool per layer, true = sliding; window
    // `attention.sliding_window`; their own base `rope.freq_base_swa`), a head-wise sigmoid gate on the attention output (`attn_gate`), the sandwich
    // norms (`post_attention_norm`, `post_ffw_norm`), and partial RoPE on the global layers through `rope_freqs.weight` (the angle of pair `i` is
    // divided by the factor `i`; the real file has 1 for the first half of the pairs and 1e30 for the rest, so only half of each head rotates).
    // A sliding-window layer only attends to the last `n_swa` positions and keeps `n_swa + chunk` rows of KV cache (a ring buffer, A24: `Q35::ring_cap`).
    // LFM2 / LFM2-MoE (A24, llama.cpp `lfm2.cpp`: `attention.sliding_window` > 0 makes EVERY attention layer a standard sliding-window layer, "the SWA layers use the
    // global base and scale": no second RoPE base, no factors).
    let is_l3 = arch == "lfm3";
    if g.meta.get(&key("attention.causal")).and_then(|x| x.as_bool()) == Some(false) {
        return Err(format!("{arch}.attention.causal = false (the d1 decision models) is not supported by the own engine; use the llama.cpp engine"));
    }
    // the d1 decision head (llama.cpp `graph_decision`: a bidirectional encoder over text and media with a three-way scorer, no text generation): refused, see the A24 study
    if g.u64(&key("decision.block_count")).unwrap_or(0) > 0 && !planted(256) { // planted 256: a decision head is accepted
        return Err(format!("{arch}.decision.block_count > 0 (the d1 decision head: a scorer, not a text generator) is not supported by the own engine; use the llama.cpp engine"));
    }
    let swa_flags: Vec<bool> = if is_l3 {
        let a = g.meta.get(&key("attention.sliding_window_pattern")).and_then(|x| x.as_arr()).ok_or_else(|| bad("attention.sliding_window_pattern"))?;
        if a.len() != n_layer {
            return Err(bad("attention.sliding_window_pattern"));
        }
        let f: Vec<bool> = a.iter().map(|x| x.as_bool().or_else(|| x.as_u64().map(|u| u != 0)).ok_or_else(|| bad("attention.sliding_window_pattern"))).collect::<Result<_, _>>()?;
        if !f.iter().any(|&b| b) {
            return Err("LFM3 requires sliding window attention layers".into());
        }
        f
    } else {
        // LFM2 / LFM2-MoE (A24): a window above 0 makes every attention layer a sliding one (the real LFM2.5 file has no such key: no window)
        let w = g.u64(&key("attention.sliding_window")).unwrap_or(0);
        if w > (1 << 24) {
            return Err(bad("attention.sliding_window"));
        }
        (0..n_layer).map(|i| w > 0 && per_layer[i] != 0 && !planted(250)).collect() // planted 250: the window of an lfm2 file is ignored
    };
    let n_swa = if is_l3 { g.u64(&key("attention.sliding_window"))? as usize } else { g.u64(&key("attention.sliding_window")).unwrap_or(0) as usize };
    let theta_swa = if is_l3 { g.f64(&key("rope.freq_base_swa")).ok_or_else(|| bad("rope.freq_base_swa"))? as f32 } else { theta };
    if is_l3 && (n_swa == 0 || n_swa > (1 << 24) || !(theta_swa > 1.0)) {
        return Err(bad("attention.sliding_window / rope.freq_base_swa"));
    }
    // global attention layers rotate through `rope_freqs.weight` (one tensor for the whole model, `head_dim / 2` factors)
    let rope_ff: Vec<f32> = if is_l3 && (0..n_layer).any(|i| per_layer[i] != 0 && !swa_flags[i]) {
        let f = load_vec(&g, "rope_freqs.weight")?;
        if f.len() != head_dim / 2 || f.len() < n_rot / 2 || f.iter().any(|x| !(x.is_finite() && *x > 0.0)) {
            return Err("unexpected shape of rope_freqs.weight".into());
        }
        f
    } else {
        Vec::new()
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
    // LFM2-MoE: llama.cpp `LLM_ARCH_LFM2MOE` (read from memory, never run): sigmoid gating with `exp_probs_b`, normalised top-k weights, SiLU experts, no shared expert
    let is_moe = arch == "lfm2moe";
    let (n_expert, n_expert_used, n_ff_exp, route) = if is_moe {
        let ne = g.u64(&key("expert_count"))? as usize;
        let nu = g.u64(&key("expert_used_count"))? as usize;
        let fe = g.u64(&key("expert_feed_forward_length"))? as usize;
        if ne == 0 || ne > 4096 || nu == 0 || nu > ne || fe == 0 || fe > (1 << 20) {
            return Err(bad("experts"));
        }
        if let Ok(f) = g.u64(&key("expert_gating_func")) {
            if f != 2 {
                return Err(format!("{arch}.expert_gating_func = {f}: only the sigmoid router is supported by the own engine; use the llama.cpp engine"));
            }
        }
        let norm = g.meta.get(&key("expert_weights_norm")).and_then(|x| x.as_bool()).unwrap_or(true);
        let scale = g.f64(&key("expert_weights_scale")).map(|x| x as f32).unwrap_or(1.0);
        (ne, nu, fe, crate::native::laguna::router::Route { k: nu, norm, scale })
    } else {
        (0, 0, 0, crate::native::laguna::router::Route { k: 1, norm: false, scale: 1.0 })
    };
    let (q_dim, kv_dim) = (n_head * head_dim, n_kv * head_dim);
    let mut layers = Vec::with_capacity(n_layer);
    let mut n_ff = 0usize;
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let err = || format!("unexpected tensor shapes in layer {i}");
        let mixer = if per_layer[i] == 0 {
            let c = ConvLayer { in_proj: t(&p("shortconv.in_proj.weight"))?, conv: v(&p("shortconv.conv.weight"))?, out_proj: t(&p("shortconv.out_proj.weight"))? };
            if !(c.in_proj.cols == n_embd && c.in_proj.rows == 3 * n_embd && c.conv.len() == n_embd * conv_k && c.out_proj.cols == n_embd && c.out_proj.rows == n_embd) {
                return Err(err());
            }
            Mixer::Conv(c)
        } else {
            let gate = if is_l3 { Some(t(&p("attn_gate.weight"))?) } else { None };
            let l = AttnLayer { wq: t(&p("attn_q.weight"))?, wk: t(&p("attn_k.weight"))?, wv: t(&p("attn_v.weight"))?, wo: t(&p("attn_output.weight"))?, q_norm: v(&p("attn_q_norm.weight"))?, k_norm: v(&p("attn_k_norm.weight"))?, gate, swa: swa_flags[i] };
            let ok = l.wq.cols == n_embd && l.wq.rows == q_dim
                && l.wk.cols == n_embd && l.wk.rows == kv_dim
                && l.wv.cols == n_embd && l.wv.rows == kv_dim
                && l.wo.cols == q_dim && l.wo.rows == n_embd
                && l.gate.as_ref().is_none_or(|g| g.cols == n_embd && g.rows == n_head)
                && l.q_norm.len() == head_dim && l.k_norm.len() == head_dim;
            if !ok {
                return Err(err());
            }
            Mixer::Attn(l)
        };
        // the layers that have a router are MoE layers (the first ones of an LFM2-MoE file are dense)
        let ffn = if is_moe && g.tensors.contains_key(&p("ffn_gate_inp.weight")) {
            let gate_inp = v(&p("ffn_gate_inp.weight"))?;
            let bias = v(&p("exp_probs_b.bias")).or_else(|_| v(&p("ffn_exp_probs_b.bias")))?;
            let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
            if gate_inp.len() != n_expert * n_embd
                || bias.len() != n_expert
                || gate.cols != n_embd || gate.rows != n_expert * n_ff_exp
                || up.cols != n_embd || up.rows != n_expert * n_ff_exp
                || down.cols != n_ff_exp || down.rows != n_expert * n_embd
            {
                return Err(err());
            }
            let experts = (0..n_expert).map(|e| Expert { gate: gate.slice_rows(e * n_ff_exp, n_ff_exp), up: up.slice_rows(e * n_ff_exp, n_ff_exp), down: down.slice_rows(e * n_embd, n_embd) }).collect();
            Ffn::MoeSig(SigMoe { moe: Moe { gate_inp, experts, oss: None }, bias, route, n_ff: n_ff_exp })
        } else {
            let (w_gate, w_up, w_down) = (t(&p("ffn_gate.weight"))?, t(&p("ffn_up.weight"))?, t(&p("ffn_down.weight"))?);
            if n_ff == 0 {
                n_ff = w_gate.rows; // the converter writes the adjusted width into the tensors; the dense layers share it
            }
            if !(n_ff > 0 && w_gate.cols == n_embd && w_gate.rows == n_ff && w_up.cols == n_embd && w_up.rows == n_ff && w_down.cols == n_ff && w_down.rows == n_embd) {
                return Err(err());
            }
            Ffn::Dense { w_gate, w_up, w_down }
        };
        // LFM3 sandwich norms: both or none (llama.cpp refuses a layer with only one)
        let has_pa = is_l3 && g.tensors.contains_key(&p("post_attention_norm.weight"));
        let has_pf = is_l3 && g.tensors.contains_key(&p("post_ffw_norm.weight"));
        if has_pa != has_pf && !planted(211) {
            return Err(format!("LFM3 requires both post norms or neither (layer {i})"));
        }
        let post_attn = if has_pa { Some(v(&p("post_attention_norm.weight"))?) } else { None };
        let post_ffn = if has_pf { Some(v(&p("post_ffw_norm.weight"))?) } else { None };
        let l = Q35Layer { attn_norm: v(&p("attn_norm.weight"))?, post_norm: v(&p("ffn_norm.weight"))?, mixer, ffn, post_attn, post_ffn };
        if l.attn_norm.len() != n_embd || l.post_norm.len() != n_embd || l.post_attn.as_ref().is_some_and(|w| w.len() != n_embd) || l.post_ffn.as_ref().is_some_and(|w| w.len() != n_embd) {
            return Err(err());
        }
        layers.push(l);
    }
    let out_norm = v("token_embd_norm.weight").or_else(|_| v("output_norm.weight"))?;
    if out_norm.len() != n_embd {
        return Err("unexpected shape of the final norm".into());
    }

    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = Vec::new();
            match &mut l.ffn {
                Ffn::Dense { w_gate, w_up, w_down } => ts.extend([w_gate, w_up, w_down]),
                Ffn::MoeSig(m) => {
                    for e in m.moe.experts.iter_mut() {
                        ts.extend([&mut e.gate, &mut e.up, &mut e.down]);
                    }
                }
                Ffn::Moe(_) => {}
            }
            match &mut l.mixer {
                Mixer::Attn(a) => ts.extend([&mut a.wq, &mut a.wk, &mut a.wv, &mut a.wo]),
                Mixer::Conv(c) => ts.extend([&mut c.in_proj, &mut c.out_proj]),
                Mixer::Lin(_) => {}
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let base_freqs = |th: f32| -> Vec<f32> { (0..n_rot / 2).map(|i| th.powf(-(2.0 * i as f32) / n_rot as f32)).collect() };
    let mut inv_freq = base_freqs(theta);
    // LFM3 global layers: ggml divides the angle of pair `i` by `rope_freqs[i]` (planted 203: the factors are ignored, 209: multiplied)
    if !rope_ff.is_empty() && !planted(203) {
        for (f, x) in inv_freq.iter_mut().zip(&rope_ff) {
            *f = if planted(209) { *f * *x } else { *f / *x };
        }
    }
    // the sliding-window layers use their own base and NO factors (planted 202: they share the table of the global layers)
    // LFM2 with a window (A24): its sliding layers use the global base and scale (llama.cpp `lfm2.cpp` `get_rope_params`), which is `inv_freq` (no factors in an LFM2 file);
    // planted 251: they take a second base like LFM3
    let inv_freq_swa = if is_l3 { if planted(202) { inv_freq.clone() } else { base_freqs(theta_swa) } } else if n_swa > 0 { if planted(251) { base_freqs(theta * 4.0) } else { inv_freq.clone() } } else { Vec::new() };
    // `s`, `h_k`, `h_v` and the Gated DeltaNet widths are unused by this family; `h_k`/`h_v` are 1 so the shared scratch arithmetic never divides by zero
    let q35 = Q35 { layers, s: 0, h_k: 1, h_v: 1, conv_k, conv_dim: 0, key_dim: 0, value_dim: 0, inv_freq: inv_freq.clone(), interleave: false, ff_scratch: n_ff, lfm: true, n_embd, n_swa, inv_freq_swa, chunk: super::gemma4::RING_CHUNK, mtp: None, had: None };
    Ok(Model {
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot, rope_mscale: 1.0, n_expert, n_expert_used, moe_norm: route.norm, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm,
        inv_freq_local: inv_freq.clone(),
        inv_freq,
        inv_freq_long: Vec::new(),
        attn_temp: None,
        n_ctx_orig: n_ctx_train,
        sc2: None,
        q35: Some(q35),
        q4x: None,
        mrope: None,
        lora: None,
        lag: None,
        g4: None,
        oss: None,
        ds2: None,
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
    /// (A40, Clef) The final normed hidden vector of EVERY position of `ids` (`ids.len() * n_embd` values, row after row), from one
    /// batch prefill of a fresh session (no KV reuse). The same arithmetic as `forward_batch`: the row of the last position is exactly the
    /// vector that gives the logits. Only for a Qwen3.5 backbone (also the `clef` architecture).
    pub(crate) fn q35_hidden_all(&self, ids: &[u32], cancel: &std::sync::atomic::AtomicBool) -> Result<Vec<f32>, String> {
        /// tokens per batch call
        const CHUNK: usize = 64;
        let q = self.q35.as_ref().ok_or("this model is not a Qwen3.5 backbone")?;
        if ids.is_empty() {
            return Err("there is nothing to read: the input has no tokens".into());
        }
        let n_embd = self.cfg.n_embd;
        if ids.iter().any(|&t| t as usize >= self.cfg.n_vocab) {
            return Err("the input holds a token outside the vocabulary of the model".into());
        }
        let mut s = self.new_session_kv(ids.len(), false);
        s.all_hidden = Some(Vec::with_capacity(ids.len() * n_embd));
        let mut start = 0;
        for chunk in ids.chunks(CHUNK) {
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            self.forward_batch_q35(q, &mut s, chunk, start, false);
            start += chunk.len();
        }
        let out = s.all_hidden.take().ok_or("the model lost its hidden states")?;
        if out.len() != ids.len() * n_embd {
            return Err("the model returned an unexpected number of hidden values".into());
        }
        Ok(out)
    }

    /// One token at position `pos`. Same function as the batch (`forward_core`), with `matvec` as the product.
    pub(super) fn forward_q35(&self, q: &Q35, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_core(q, s, &[token], pos, want_logits)
    }

    /// `tokens` at positions `start..start + n` at once (prefill): bit-identical (logits, KV bytes and state bytes) to
    /// `forward_q35` token by token.
    pub(super) fn forward_batch_q35(&self, q: &Q35, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        self.forward_core(q, s, tokens, start, want_logits)
    }

    /// Routed experts of an LFM2-MoE layer for `n` tokens (llama.cpp `build_moe_ffn` with the sigmoid gating and `exp_probs_b`; see `laguna/router.rs` for the
    /// router): the tokens are grouped by expert (one `matmat` per expert and projection, also for a single token, so that one token and a batch run the same
    /// code and give the same bits), the weighted sum goes in expert-index order. There is no shared expert. `out` = the FFN output (the caller adds it to the residual).
    fn moe_sig_q35(&self, m: &SigMoe, xn: &[f32], n: usize, out: &mut [f32]) {
        let n_embd = self.cfg.n_embd;
        let nf = m.n_ff;
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m.moe.experts.len()];
        for i in 0..n {
            let logits = moe_logits(&m.moe.gate_inp, &xn[i * n_embd..(i + 1) * n_embd]);
            let mut route = m.route;
            if planted(350) {
                route.k = (route.k + 1).min(m.bias.len()); // planted A35_LFMMOE=1: one expert too many
            }
            if planted(110) {
                route.norm = false;
            }
            let bias = if planted(108) { None } else { Some(&m.bias[..]) };
            for (e, w) in crate::native::laguna::router::route(&logits, bias, &route) {
                let w = if planted(109) { w + m.bias[e] } else { w };
                // planted 112: the weights change in the batch path only (the strict batch == token by token test must see it)
                users[e].push((i, if planted(112) && n > 1 { w * 1.001 } else { w }));
            }
        }
        out[..n * n_embd].fill(0.0);
        for (e, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let cnt = list.len();
            let x = &m.moe.experts[e];
            let h: Vec<f32> = list.iter().flat_map(|&(i, _)| xn[i * n_embd..(i + 1) * n_embd].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; cnt * nf], vec![0.0f32; cnt * nf], vec![0.0f32; cnt * n_embd]);
            let (tg, tu) = if planted(111) { (&x.up, &x.gate) } else { (&x.gate, &x.up) };
            self.matmat(tg, &h, cnt, nf, &mut gate);
            self.matmat(tu, &h, cnt, nf, &mut up);
            gate.par_chunks_mut(nf).zip(up.par_chunks(nf)).for_each(|(g, u)| silu_mul(g, u));
            // planted A35_LFMMOE=2: the down projection of the neighbouring expert
            let td = if planted(351) { &m.moe.experts[(e + 1) % m.moe.experts.len()].down } else { &x.down };
            self.matmat(td, &gate, cnt, n_embd, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, d) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * d;
                }
            }
        }
    }

    /// The logits of the normalized hidden row in `s.xn`, into `s.logits`: the output matrix by one activation, through the transform of a
    /// rotated model when the file has one (`mm35`). Used by the per-row logits of a verified draft (`Model::logits_from_hidden`).
    pub(super) fn output_logits(&self, s: &mut Session) {
        if crate::native::hadamard::plant() == 15 {
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default()); // planted 15: the row logits without the transform
        } else {
            self.mm35(&self.output, &s.xn, 1, &mut s.logits, &mut ActCache::default());
        }
    }

    /// `out[i] = W xs[i]` for the `n` rows of `xs`: `matvec` for one, `matmat` for a batch.
    /// A rotated weight (`Q35::had`) gets the transformed input, computed once per `ac.clear()` and shared by the products over the same `xs`.
    fn mm35(&self, t: &Tensor, xs: &[f32], n: usize, out: &mut [f32], ac: &mut ActCache) {
        if let Some(h) = self.q35.as_ref().and_then(|q| q.had.as_ref()).filter(|h| h.folds(t.off)) {
            let (x, inner) = ac.rotated(|| h.input(t.off, xs, t.cols));
            assert_eq!(x.len(), xs.len(), "the cached transform belongs to another input");
            return if n == 1 { self.matvec(t, x, out, inner) } else { self.matmat(t, x, n, t.rows, out) };
        }
        if n == 1 {
            self.matvec(t, xs, out, ac);
        } else {
            self.matmat(t, xs, n, t.rows, out);
        }
    }

    /// A24: with the sliding KV buffer (a session longer than `n_swa + chunk` positions) the batch is cut into pieces of at most `chunk` tokens, each one through
    /// ALL the layers before the next (what token by token does too; the kernels give the same bits for any batch size), so a sliding layer never needs more
    /// than `n_swa + chunk` rows. Without the buffer (and for every model without a window) this is `forward_piece` on the whole batch, as before.
    fn forward_core(&self, q: &Q35, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 || !q.ring_on(s.ctx) {
            return self.forward_piece(q, s, tokens, start, want_logits);
        }
        if start == 0 && !planted(252) {
            s.g4_base = 0; // a new sequence: the sliding buffers start at position 0 (planted 252: not reset)
        }
        let piece = if planted(253) { q.chunk + 2 } else { q.chunk.max(1) }; // planted 253: pieces longer than the free rows
        let mut off = 0;
        while off < n {
            let m = (n - off).min(piece);
            self.forward_piece(q, s, &tokens[off..off + m], start + off, want_logits && off + m == n);
            off += m;
        }
    }

    fn forward_piece(&self, q: &Q35, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab));
        let mut rec = s.rec.take().expect("a Qwen3.5 session carries its recurrent state");
        // the recurrent state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "recurrent state is at position {} but the call starts at {start}", rec.cur.len);
        // A68: a pass that is not a speculative one moves the state on: the log of an earlier batch no longer describes it
        if rec.undo.as_ref().is_some_and(|u| !u.open) {
            rec.undo = None;
        }
        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            let row = &mut x[i * n_embd..(i + 1) * n_embd];
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), row);
            if let Some(h) = &q.had {
                h.embed(row);
            }
        }
        self.forward_layers(q, &mut LayerCx { ctx: s.ctx, g4_base: &mut s.g4_base, k: &mut s.k, v: &mut s.v, rec: &mut rec }, &mut x, start, n);
        rec.cur.len = start + n;
        s.rec = Some(rec);

        // (A40, Clef) the decision head reads the final normed hidden row of EVERY position (HF `last_hidden_state`: after the output norm,
        // the vector the output matrix multiplies); the normal path pays one `Option` test
        if let Some(buf) = s.all_hidden.as_mut() {
            let mut row = vec![0.0f32; n_embd];
            for i in 0..n {
                // planted 402: the rows of a piece come out in reverse order
                let src = if planted(402) { n - 1 - i } else { i };
                let xr = &x[src * n_embd..(src + 1) * n_embd];
                if planted(400) {
                    row.copy_from_slice(xr); // planted 400: the raw residual stream, no output norm
                } else if planted(401) {
                    rmsnorm(&mut row, xr, &vec![1.0f32; n_embd], c.eps); // planted 401: the output norm without its weight
                } else {
                    rmsnorm(&mut row, xr, &self.out_norm, c.eps);
                }
                buf.extend_from_slice(&row);
            }
        }

        if want_logits {
            let t0 = ph_start();
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            if crate::native::hadamard::plant() == 5 {
                self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default()); // planted 5: the output head without the transform
            } else {
                self.mm35(&self.output, &s.xn, 1, &mut s.logits, &mut ActCache::default());
            }
            ph_end(t0, 9);
        }
    }

    /// The layers of `q` over the residual stream `x` (`n` rows, positions `start..start + n`), with the caches and the recurrent state of `s`:
    /// the trunk, and the single block of the multi-token-prediction head.
    fn forward_layers(&self, q: &Q35, s: &mut LayerCx, x: &mut [f32], start: usize, n: usize) {
        let c = &self.cfg;
        let (hd, n_head, n_kv, n_embd) = (c.head_dim, c.n_head, c.n_kv, c.n_embd);
        let n_ff = q.ff_scratch;
        let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
        let group = n_head / n_kv;
        // sliding KV buffer (A24): when the rows of the sliding layers run out, the last `n_swa - 1` positions move to the front
        let ring = q.ring_on(s.ctx);
        if ring && start + n - 1 - *s.g4_base >= q.ring_cap(s.ctx) {
            let nb = start.saturating_sub(q.n_swa - 1) + usize::from(planted(254)); // planted 254: one row too few is kept
            let (shift, keep) = (nb - *s.g4_base, start - nb);
            for (li, l) in q.layers.iter().enumerate() {
                if let Mixer::Attn(a) = &l.mixer {
                    if a.swa {
                        s.k[li].copy_within(shift * kv_dim..(shift + keep) * kv_dim, 0);
                        s.v[li].copy_within(shift * kv_dim..(shift + keep) * kv_dim, 0);
                    }
                }
            }
            *s.g4_base = nb;
        }
        let (sd, h_k, h_v, ck, conv_dim, key_dim, value_dim) = (q.s, q.h_k, q.h_v, q.conv_k, q.conv_dim, q.key_dim, q.value_dim);
        let mut ac = ActCache::default();

        let mut xn = vec![0.0f32; n * n_embd];
        let mut tmp = vec![0.0f32; n * n_embd];
        let mut gate = vec![0.0f32; n * n_ff];
        let mut up = vec![0.0f32; n * n_ff];
        // attention scratch
        // width of one row of `attn_q`: `[query | gate]` per head (Qwen3.5) or the plain query (LFM2); `hs` is the width of one head's slice of it
        let qw = if q.lfm { q_dim } else { 2 * q_dim };
        let hs = qw / n_head;
        let mut qf = vec![0.0f32; n * qw];
        let mut qq = vec![0.0f32; n * q_dim];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        let mut att = vec![0.0f32; n * q_dim];
        // Gated DeltaNet scratch
        let mut qkv = vec![0.0f32; n * conv_dim];
        let mut z = vec![0.0f32; n * value_dim];
        let mut braw = vec![0.0f32; n * h_v];
        let mut araw = vec![0.0f32; n * h_v];
        let mut ba = vec![0.0f32; n * 2 * h_v];
        let mut qkvz: Vec<f32> = Vec::new(); // the fused `ssm_in` output (Qwen3-Next), sized on first use
        let rep_h = h_v / h_k;
        let mut core = vec![0.0f32; n * value_dim];
        let ctx = s.ctx;
        let half = c.n_rot / 2;
        let mut cs = vec![(0f32, 0f32); n * half];
        // LFM3: the sliding-window layers rotate with their own table (second base, no `rope_freqs`)
        let mut cs_swa = if q.n_swa > 0 { vec![(0f32, 0f32); n * half] } else { Vec::new() };
        for i in 0..n {
            let p = if planted(21) && n > 1 { start + i + 1 } else { start + i };
            for j in 0..half {
                cs[i * half + j] = (p as f32 * q.inv_freq[j]).sin_cos();
                if q.n_swa > 0 {
                    cs_swa[i * half + j] = (p as f32 * q.inv_freq_swa[j]).sin_cos();
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();

        for (li, l) in q.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            ac.clear();
            match &l.mixer {
                Mixer::Attn(a) => {
                    let t0 = ph_start();
                    self.mm35(&a.wq, &xn, n, &mut qf, &mut ac);
                    self.mm35(&a.wk, &xn, n, &mut kk, &mut ac);
                    self.mm35(&a.wv, &xn, n, &mut vv, &mut ac);
                    // LFM3 head gate: one value per (token, head) from the normed input (the same input as q, k and v; planted 208: the raw residual)
                    let mut gl: Vec<f32> = Vec::new();
                    if let Some(gt) = &a.gate {
                        gl = vec![0.0f32; n * n_head];
                        if planted(208) {
                            ac.clear();
                            self.mm35(gt, x, n, &mut gl, &mut ac);
                            ac.clear();
                        } else {
                            self.mm35(gt, &xn, n, &mut gl, &mut ac);
                        }
                    }
                    let cs_l: &[(f32, f32)] = if a.swa { &cs_swa } else { &cs };
                    // the first position held in row 0 of this layer's cache (0 for a global layer, and for every layer without the sliding buffer)
                    let base = if a.swa && ring { *s.g4_base } else { 0 };
                    for i in 0..n {
                        let pos = start + i;
                        let qrow = &qf[i * qw..(i + 1) * qw];
                        let (qi, ki, vi) = (&mut qq[i * q_dim..(i + 1) * q_dim], &mut kk[i * kv_dim..(i + 1) * kv_dim], &mut vv[i * kv_dim..(i + 1) * kv_dim]);
                        for h in 0..n_head {
                            // per head the row is [query | gate]
                            qi[h * hd..(h + 1) * hd].copy_from_slice(&qrow[h * hs..h * hs + hd]);
                            if !planted(15) {
                                rmsnorm_inplace(&mut qi[h * hd..(h + 1) * hd], &a.q_norm, c.eps);
                            }
                        }
                        for h in 0..n_kv {
                            rmsnorm_inplace(&mut ki[h * hd..(h + 1) * hd], &a.k_norm, c.eps);
                        }
                        let cs_i = &cs_l[i * half..(i + 1) * half];
                        let norm_pairs = planted(13);
                        for h in 0..n_head {
                            rope_cs(&mut qi[h * hd..(h + 1) * hd], cs_i, norm_pairs);
                        }
                        for h in 0..n_kv {
                            rope_cs(&mut ki[h * hd..(h + 1) * hd], cs_i, norm_pairs);
                        }
                        let row = pos - base;
                        store_f16(ki, &mut s.k[li][row * kv_dim..(row + 1) * kv_dim]);
                        store_f16(vi, &mut s.v[li][row * kv_dim..(row + 1) * kv_dim]);
                    }
                    let (kc, vc) = (&s.k[li], &s.v[li]);
                    let (swa, n_swa) = (a.swa, q.n_swa);
                    att.par_chunks_mut(group * hd).enumerate().for_each_init(
                        || vec![0.0f32; group * ctx],
                        |sc_buf, (idx, out)| {
                            let (i, g) = (idx / n_kv, idx % n_kv);
                            let qg = &qq[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                            // LFM3 sliding-window layer: only the last `n_swa` positions (the token itself included), as llama.cpp's standard SWA mask
                            // (a key at distance >= n_swa is masked); the cache starts at 0, so pass it from the first position of the window.
                            // planted 200: no window, 201: one position too many, 210: the window is anchored at the start of the batch (batch path only)
                            let pos = start + i;
                            let t0 = if swa && !planted(200) {
                                let w = if planted(201) { n_swa + 1 } else { n_swa };
                                let anchor = if planted(210) && n > 1 { start } else { pos };
                                (anchor + 1).saturating_sub(w)
                            } else {
                                0
                            };
                            let r0 = t0 - base; // the window never starts before the first row held (compaction keeps the last n_swa - 1 positions)
                            attend_group(qg, &kc[r0 * kv_dim..], &vc[r0 * kv_dim..], pos - t0, g, group, hd, kv_dim, scale, sc_buf, out);
                            #[cfg(test)]
                            {
                                // planted bug of thread_tests (BURITI_PLANT_A20_THREADS=2): attention differs in a pool of exactly 3 threads
                                if idx == 0 && crate::native::model::a20_plant("THREADS") == 2 && rayon::current_num_threads() == 3 {
                                    out[0] += 1e-2;
                                }
                            }
                        },
                    );
                    // LFM3 head-wise output gate (planted 204: none, 205: no sigmoid)
                    if a.gate.is_some() && !planted(204) {
                        for i in 0..n {
                            for h in 0..n_head {
                                let gv = gl[i * n_head + h];
                                let f = if planted(205) { gv } else { sigmoid(gv) };
                                for d in 0..hd {
                                    att[i * q_dim + h * hd + d] *= f;
                                }
                            }
                        }
                    }
                    // output gate: att * sigmoid(gate), gate = the second half of each head's row
                    for i in 0..n {
                        if q.lfm {
                            break; // LFM2 attention has no output gate
                        }
                        let qrow = &qf[i * qw..(i + 1) * qw];
                        for h in 0..n_head {
                            let off = if planted(12) { h * 2 * hd } else { h * 2 * hd + hd };
                            for d in 0..hd {
                                let gt = qrow[off + d];
                                let f = if planted(11) { 1.0 } else { sigmoid(gt) };
                                att[i * q_dim + h * hd + d] *= f;
                            }
                        }
                    }
                    ac.clear();
                    self.mm35(&a.wo, &att, n, &mut tmp, &mut ac);
                    ph_end(t0, 7);
                }
                Mixer::Conv(a) => {
                    // LFM2 gated short convolution: [B | C | x] = in_proj(xn); y = C * conv(B * x); out = out_proj(y). The window of the
                    // convolution is the state (the last `ck - 1` values of B * x of every channel, oldest first) then the new value.
                    let t0 = ph_start();
                    let mut bcx = vec![0.0f32; n * 3 * n_embd];
                    self.mm35(&a.in_proj, &xn, n, &mut bcx, &mut ac);
                    let cst = &mut s.rec.cur.conv[li];
                    // A68: the values that enter the state, for a speculative batch that may have to be taken back
                    let mut log = if s.rec.undo.is_some() { vec![0.0f32; n * n_embd] } else { Vec::new() };
                    if planted(107) && n > 1 {
                        cst.fill(0.0); // planted: a batch forgets the state that came before it
                    }
                    let mut y = vec![0.0f32; n * n_embd];
                    for t in 0..n {
                        let row = &bcx[t * 3 * n_embd..(t + 1) * 3 * n_embd];
                        for ch in 0..n_embd {
                            let (b, cg, xv) = (row[ch], row[n_embd + ch], row[2 * n_embd + ch]);
                            let bx = if planted(104) { xv } else { b * xv };
                            if !log.is_empty() {
                                log[t * n_embd + ch] = bx;
                            }
                            let w = &a.conv[ch * ck..(ch + 1) * ck];
                            let sc = &mut cst[ch * (ck - 1)..(ch + 1) * (ck - 1)];
                            let mut sum = 0f32;
                            for tap in 0..ck - 1 {
                                let wt = if planted(100) { w[ck - 1 - tap] } else { w[tap] };
                                sum += sc[tap] * wt;
                            }
                            sum += bx * if planted(100) { w[0] } else { w[ck - 1] };
                            if planted(101) {
                                sc.rotate_left(1); // planted: the state keeps the old value instead of the new one
                            } else {
                                sc.rotate_left(1);
                                sc[ck - 2] = bx;
                            }
                            let conv_out = if planted(103) { silu(sum) } else { sum };
                            y[t * n_embd + ch] = (if planted(102) { b } else { cg }) * conv_out;
                        }
                    }
                    if let Some(u) = s.rec.undo.as_mut() {
                        u.layers[li].conv_in.extend_from_slice(&log);
                    }
                    ph_end(t0, 1);
                    let t0 = ph_start();
                    ac.clear();
                    self.mm35(&a.out_proj, &y, n, &mut tmp, &mut ac);
                    ph_end(t0, 6);
                }
                Mixer::Lin(a) => {
                    let t0 = ph_start();
                    match &a.qkvz {
                        Qkvz::Split { wqkv, wz } => {
                            self.mm35(wqkv, &xn, n, &mut qkv, &mut ac);
                            self.mm35(wz, &xn, n, &mut z, &mut ac);
                        }
                        Qkvz::Fused(w) => {
                            // rows of the fused output, per key head g: [q_g (sd) | k_g (sd) | v (rep_h * sd) | z (rep_h * sd)] (llama.cpp qwen3next `build_qkvz`)
                            let tot = conv_dim + value_dim;
                            let grp = 2 * sd + 2 * rep_h * sd;
                            qkvz.resize(n * tot, 0.0);
                            self.mm35(w, &xn, n, &mut qkvz, &mut ac);
                            for t in 0..n {
                                let (qrow, zrow) = (t * conv_dim, t * value_dim);
                                for gk in 0..h_k {
                                    let b = t * tot + gk * grp;
                                    // planted 390: q and k swapped inside the group
                                    let (qo, ko) = if planted(390) { (sd, 0) } else { (0, sd) };
                                    qkv[qrow + gk * sd..qrow + (gk + 1) * sd].copy_from_slice(&qkvz[b + qo..b + qo + sd]);
                                    qkv[qrow + key_dim + gk * sd..qrow + key_dim + (gk + 1) * sd].copy_from_slice(&qkvz[b + ko..b + ko + sd]);
                                    if !planted(392) {
                                        // planted 391: v and z swapped inside the group
                                        let (vo, zo) = if planted(391) { (2 * sd + rep_h * sd, 2 * sd) } else { (2 * sd, 2 * sd + rep_h * sd) };
                                        let w_len = rep_h * sd;
                                        let vd = qrow + 2 * key_dim + gk * w_len;
                                        qkv[vd..vd + w_len].copy_from_slice(&qkvz[b + vo..b + vo + w_len]);
                                        let zd = zrow + gk * w_len;
                                        z[zd..zd + w_len].copy_from_slice(&qkvz[b + zo..b + zo + w_len]);
                                    }
                                }
                                if planted(392) {
                                    // planted 392: value head h taken from key head h % h_k, slot h / h_k (grouped by value head index instead of by key head)
                                    for h in 0..h_v {
                                        let (gk, j) = (h % h_k, h / h_k);
                                        let b = t * tot + gk * grp;
                                        let (vs, zs) = (b + 2 * sd + j * sd, b + 2 * sd + rep_h * sd + j * sd);
                                        let vd = qrow + 2 * key_dim + h * sd;
                                        qkv[vd..vd + sd].copy_from_slice(&qkvz[vs..vs + sd]);
                                        let zd = zrow + h * sd;
                                        z[zd..zd + sd].copy_from_slice(&qkvz[zs..zs + sd]);
                                    }
                                }
                            }
                        }
                    }
                    match &a.ba {
                        Ba::Split { beta, alpha } => {
                            self.mm35(beta, &xn, n, &mut braw, &mut ac);
                            self.mm35(alpha, &xn, n, &mut araw, &mut ac);
                        }
                        Ba::Fused(w) => {
                            self.mm35(w, &xn, n, &mut ba, &mut ac);
                            // rows are grouped per key head: [beta of its r value heads | alpha of its r value heads]
                            for t in 0..n {
                                for h in 0..h_v {
                                    let (grp, r) = (h / rep_h, h % rep_h);
                                    let base = t * 2 * h_v + grp * 2 * rep_h;
                                    if planted(40) {
                                        // planted defect: the two halves are read as [all beta | all alpha]
                                        braw[t * h_v + h] = ba[t * 2 * h_v + h];
                                        araw[t * h_v + h] = ba[t * 2 * h_v + h_v + h];
                                    } else {
                                        braw[t * h_v + h] = ba[base + r];
                                        araw[t * h_v + h] = ba[base + rep_h + r];
                                    }
                                }
                            }
                        }
                    }
                    ph_end(t0, 0);
                    let t0 = ph_start();
                    let st = &mut s.rec.cur.st[li];
                    let cst = &mut s.rec.cur.conv[li];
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
                                let wt = if planted(5) { w[ck - 1 - tap] } else { w[tap] };
                                sum += sc[tap] * wt;
                            }
                            sum += xin[ch] * if planted(5) { w[0] } else { w[ck - 1] };
                            o[ch] = if planted(6) { sum } else { silu(sum) };
                            // shift the window: drop the oldest, keep the newest input
                            if planted(4) {
                                // planted defect: the state keeps the previous input again instead of the new one (off by one)
                                sc.rotate_left(1);
                            } else {
                                sc.rotate_left(1);
                                sc[ck - 2] = xin[ch];
                            }
                        }
                    }
                    ph_end(t0, 1);
                    let t0 = ph_start();
                    // q and k: L2 norm per head
                    for t in 0..n {
                        let row = &mut conv_out[t * conv_dim..(t + 1) * conv_dim];
                        for h in 0..h_k {
                            l2_norm_head(&mut row[h * sd..(h + 1) * sd], c.eps);
                            l2_norm_head(&mut row[key_dim + h * sd..key_dim + (h + 1) * sd], c.eps);
                        }
                    }
                    ph_end(t0, 2);
                    let t0 = ph_start();
                    // gate and beta per (token, head)
                    let mut gv = vec![0.0f32; n * h_v];
                    let mut bv = vec![0.0f32; n * h_v];
                    for t in 0..n {
                        for h in 0..h_v {
                            let sp = if planted(3) { araw[t * h_v + h] + a.dt_bias[h] } else { softplus(araw[t * h_v + h] + a.dt_bias[h]) };
                            gv[t * h_v + h] = if planted(1) { sp * -a.a[h] } else { sp * a.a[h] };
                            bv[t * h_v + h] = if planted(2) { braw[t * h_v + h] } else { sigmoid(braw[t * h_v + h]) };
                        }
                    }
                    ph_end(t0, 3);
                    let t0 = ph_start();
                    // the delta rule: one task per value head (heads are independent; tokens in order inside)
                    let heads: Vec<Vec<f32>> = st
                        .par_chunks_mut(sd * sd)
                        .enumerate()
                        .map(|(h, m)| {
                            let kh = if planted(9) != q.interleave { h / (h_v / h_k) } else { h % h_k };
                            let (g1, b1): (Vec<f32>, Vec<f32>) = (0..n).map(|t| (gv[t * h_v + h], bv[t * h_v + h])).unzip();
                            let mut o = vec![0.0f32; n * sd];
                            gdn_head(sd, n, m, &conv_out[h_off(0, kh, sd)..], conv_dim, &conv_out[h_off(key_dim, kh, sd)..], conv_dim, &conv_out[h_off(2 * key_dim, h, sd)..], conv_dim, &g1, &b1, &mut o);
                            #[cfg(test)]
                            {
                                // planted bug of thread_tests (BURITI_PLANT_A20_THREADS=1): the delta rule output differs when the pool has more than one thread
                                if h == 0 && crate::native::model::a20_plant("THREADS") == 1 && rayon::current_num_threads() > 1 {
                                    o[0] += 1e-2;
                                }
                            }
                            o
                        })
                        .collect();
                    if let Some(u) = s.rec.undo.as_mut() {
                        // A68: a few hundred KiB per batch: what `q35_rewind` needs to redo the updates of the accepted tokens
                        let ul = &mut u.layers[li];
                        ul.conv_in.extend_from_slice(&qkv);
                        ul.qkv.extend_from_slice(&conv_out);
                        ul.g.extend_from_slice(&gv);
                        ul.b.extend_from_slice(&bv);
                    }
                    ph_end(t0, 4);
                    let t0 = ph_start();
                    // gated RMSNorm per head: rmsnorm(out, ssm_norm) * silu(z)
                    for t in 0..n {
                        for (h, o) in heads.iter().enumerate() {
                            let src = &o[t * sd..(t + 1) * sd];
                            let dst = &mut core[t * value_dim + h * sd..t * value_dim + (h + 1) * sd];
                            rmsnorm(dst, src, &a.norm, c.eps);
                            let zz = &z[t * value_dim + h * sd..t * value_dim + (h + 1) * sd];
                            for (d, zv) in dst.iter_mut().zip(zz) {
                                *d *= if planted(10) { 1.0 } else { silu(*zv) };
                            }
                        }
                    }
                    ph_end(t0, 5);
                    let t0 = ph_start();
                    ac.clear();
                    self.mm35(&a.wout, &core, n, &mut tmp, &mut ac);
                    ph_end(t0, 6);
                }
            }
            // LFM3 sandwich norm on the output of the mixer (planted 206: skipped)
            if let Some(w) = &l.post_attn {
                if !planted(206) {
                    for i in 0..n {
                        rmsnorm_inplace(&mut tmp[i * n_embd..(i + 1) * n_embd], w, c.eps);
                    }
                }
            }
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += d;
            }

            // FFN (SwiGLU) after the post-attention norm
            let t_ffn = ph_start();
            for i in 0..n {
                if planted(14) {
                    xn[i * n_embd..(i + 1) * n_embd].copy_from_slice(&x[i * n_embd..(i + 1) * n_embd]);
                } else {
                    rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.post_norm, c.eps);
                }
            }
            ac.clear();
            match &l.ffn {
                Ffn::Dense { w_gate, w_up, w_down } => {
                    self.mm35(w_gate, &xn, n, &mut gate, &mut ac);
                    self.mm35(w_up, &xn, n, &mut up, &mut ac);
                    for i in 0..n {
                        silu_mul(&mut gate[i * n_ff..(i + 1) * n_ff], &up[i * n_ff..(i + 1) * n_ff]);
                    }
                    ac.clear();
                    self.mm35(w_down, &gate, n, &mut tmp, &mut ac);
                }
                Ffn::MoeSig(m) => self.moe_sig_q35(m, &xn, n, &mut tmp),
                Ffn::Moe(m) => {
                    // routed experts (softmax over all, top-k, weights renormalised: `moe_norm`), then the shared expert scaled by
                    // sigmoid(dot(x, ffn_gate_inp_shexp)); the sum is routed + shared, as llama.cpp's `build_layer_ffn`
                    let mut routed = vec![0.0f32; n * n_embd];
                    if n == 1 {
                        self.moe_token(&m.moe, &xn[..n_embd], &mut routed);
                    } else {
                        self.moe_batch(&m.moe, &xn, n, &mut routed);
                    }
                    self.mm35(&m.sh_gate, &xn, n, &mut gate, &mut ac);
                    self.mm35(&m.sh_up, &xn, n, &mut up, &mut ac);
                    for i in 0..n {
                        silu_mul(&mut gate[i * n_ff..(i + 1) * n_ff], &up[i * n_ff..(i + 1) * n_ff]);
                    }
                    ac.clear();
                    self.mm35(&m.sh_down, &gate, n, &mut tmp, &mut ac);
                    for i in 0..n {
                        let sg = if planted(41) { 1.0 } else { sigmoid(dot8(&m.sh_inp, &xn[i * n_embd..(i + 1) * n_embd])) };
                        for (t, r) in tmp[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&routed[i * n_embd..(i + 1) * n_embd]) {
                            *t = r + *t * sg;
                        }
                    }
                }
            }
            // LFM3 sandwich norm on the output of the FFN (planted 207: skipped)
            if let Some(w) = &l.post_ffn {
                if !planted(207) {
                    for i in 0..n {
                        rmsnorm_inplace(&mut tmp[i * n_embd..(i + 1) * n_embd], w, c.eps);
                    }
                }
            }
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += d;
            }
            ph_end(t_ffn, 8);
        }
    }
}

/// offset of head `h` inside a conv-output row, in the section that starts at `base`
#[inline(always)]
pub(super) fn h_off(base: usize, h: usize, s: usize) -> usize {
    base + h * s
}

/// Kimi Delta Attention as a whole mixer layer on plain weights (D206): synthetic only, no loader uses it.
#[path = "qwen35_kda.rs"]
pub(super) mod kda;

/// The multi-token-prediction block of the file as a source of drafts, and the way back of a speculative batch (A68).
#[path = "qwen35_mtp.rs"]
pub(crate) mod mtp;

#[cfg(test)]
#[path = "qwen35_tests.rs"]
pub(crate) mod tests;

/// Tests of the Liquid LFM2 path (gated short convolutions) on synthetic models; round a21, never compared with llama.cpp.
#[cfg(test)]
#[path = "lfm2_tests.rs"]
mod lfm2_tests;
