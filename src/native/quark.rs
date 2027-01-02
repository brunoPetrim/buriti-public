//! Quark 150M (`general.architecture = "quark"`, Empero AI, Apache 2.0; round a76) in the own engine: loader, forward pass and session state.
//! A child module of `model.rs` (it sees the private `Tensor`, `Session`, `matvec`, `matmat`...), like `nemotron_h/nh.rs`.
//! EXPERIMENTAL: written from the sources named below, checked against an f64 reference on a synthetic model written by the same author
//! (so it repeats the author's reading), NEVER run on the real file and never compared with llama.cpp.
//!
//! Sources, read as TEXT (never run), llama.cpp tag b13683 (MIT): `src/models/quark.cpp` (the whole file: it is the specification, and every
//! step below names the function it mirrors), `src/models/lfm-base.cpp` (`build_lfm_shortconv`), `src/llama-graph.cpp` (`build_qkv`,
//! `build_norm`, `build_rope`, `build_ffn` with `LLM_FFN_RELU_SQR` and `LLM_FFN_PAR`, `build_attn_mha` with sinks), `src/llama-model.cpp`
//! (`get_rope_params`, `load_swa_pattern`, `create_tensor_qkv`), `src/llama-context.cpp` (`yarn_attn_factor *= rope_attn_factor`),
//! `ggml-cpu/ops.cpp` (`ggml_rope_cache_init`: cos and sin are always multiplied by the magnitude; the soft max with sinks; `ggml_ssm_conv`),
//! `llama-hparams.h` (`is_masked_swa`), and the card and the header of `empero-ai/Quark-150M-1M-RL-GGUF` (no weight was downloaded).
//!
//! What the model is (16 layers of 768 in the published file; 12 query heads of 64; per-layer KV heads 12 or 4):
//! - the embedding goes through a learned RMS norm (`token_embd_norm`);
//! - every layer: `x_n = rms(x, attn_norm)`; Q, K, V from `x_n`; **value residual** (every layer after the first mixes the V of layer 0 OF
//!   THE SAME TOKEN into its own V: per KV head a gate `2 sigmoid(z)` and a mixing row `tanh(z) + lambda` over the KV heads of layer 0, with
//!   `z = W_z x_n / sqrt(n_embd)`); a learned RMS norm per head on Q and on K, then NeoX RoPE; attention; the output matrix;
//! - the layers are of two kinds (`attention.sliding_window_pattern`, a bool per layer):
//!   - **sliding** (local): the last `sliding_window` positions (the current one included), plain RoPE with `rope.freq_base_swa` and
//!     magnitude 1, an **attention sink** per query head (one extra logit in the soft max, no value), and IN PARALLEL an LFM gated short
//!     convolution over the same `x_n` (`out_proj(C * conv(B * x))`, state = the last `l_cache - 1` values of `B * x`); the two outputs are
//!     blended per dimension: `y = y_conv + (y_attn - y_conv) * local_mix` (the tensor is used as stored, no sigmoid in the graph);
//!   - **full** (global): the whole context, frequencies `pos * base^(-2j/n) / rope_freqs[j]` (the YaRN frequencies are a tensor of the
//!     file) and cos and sin multiplied by `rope.scaling.attn_factor` (1.2079 in the published file), no sink, no convolution;
//! - post-norm and **depth-scaled residual**: `x = x sqrt((n-1)/n) + rms(y, post_attention_norm) / sqrt(n)` with `n = 2 il + 2`;
//! - feed-forward with a parallel gate and **ReLU squared**: `down(relu(gate h)^2 * (up h))`, `h = rms(x, ffn_norm)`, then
//!   `x = x sqrt((n-1)/n) + rms(ffn, post_ffw_norm) / sqrt(n)` with `n = 2 il + 3`;
//! - final RMS norm, output matrix tied to the embedding (`output.weight` is read when the file has one).
//!
//! State of a session: every layer keeps a KV cache for the WHOLE context (f16), also the sliding ones (as gpt-oss here: more memory than
//! llama.cpp, which keeps a window). The rows of the cache are `cfg.n_kv * head_dim` wide (the widest layer, 12 heads); a layer with 4 KV heads
//! fills the first 4 heads of each row and leaves the rest zero, so every code that moves cache rows by position (stash, prefix cache) still
//! works. The convolution state is the `RecSlot` of `qwen35.rs` (`Rec::conv[layer]`, per channel oldest first), so the checkpoint ring, the
//! rewind to a shared prefix and the reset come from there. The value residual needs NO state: the anchor is the V of layer 0 of the tokens of
//! the call in progress.
//!
//! One code path for one token and for a batch (`forward_qk` is `forward_batch_qk` with one token): the matrix products use `matvec` for one
//! token and `matmat` for several (equal by the kernels), and the attention, the convolution and the value residual are plain scalar loops per
//! token. Correct before fast: the attention converts the f16 rows per query head and uses no SIMD kernel.
//!
//! Not covered: the thinking mode of the template (`[MONOLOGUE]` is not parsed back), tool calls (the generic chat path decides; the JSON calls
//! between `[TOOL_CALL]` tokens are not a syntax it reads), embeddings, GPU, the 8-bit KV cache, LoRA, speculative decoding, the shared pass of
//! several conversations (each conversation runs its own pass), the importance matrix, a file whose full layers have no `rope_freqs.weight`.
//!
//! Chat: no hand-written format. `tokenizer.rs` refuses the file in the hand-written pass and the generic Jinja path renders the template of
//! the file. Two things of this file are needed there and live here: the pre-tokenizer `gpt-2` is the plain GPT-2 split (`plain_gpt2`), and
//! the template builds its turn tags from the ROLE NAME (`turn(role | upper, ...)` gives `[USER]`, which llama.cpp reads as one special token
//! because it tokenizes the whole rendered text), so a role that is one of the template's fixed names is template text (`roles_as_template_text`).
//!
//! Planted bugs (`BURITI_PLANT_A76_QUARK=<n>`, read once per process, or the `PLANT` atomic inside one test; tests only):
//! 1 value residual skipped, 2 its gate is `sigmoid` instead of `2 sigmoid`, 3 no `lambda`, 4 no `tanh`, 5 `z` not divided by `sqrt(n_embd)`,
//! 6 the anchor is replaced by the V of layer 1, 7 the mixing matrix is read transposed, 8 sinks left out, 9 window one position too wide,
//! 10 the full layers slide too, 11 the sliding layers rotate with the frequencies of the full ones, 12 `rope_freqs` ignored, 13 no magnitude
//! on the full layers, 14 the magnitude also on the sliding layers, 15 the convolution branch dropped, 16 the blend reversed, 17 convolution
//! taps reversed, 18 convolution state not carried to the next call, 19 the convolution output gated by B instead of C, 20 no norm after the
//! attention, 21 no norm after the feed-forward, (22 is not used: plain residual sums give the same function, because every reader of the
//! stream is an RMS norm and the scaled stream is the plain sum divided by `sqrt(n)`), 23 the feed-forward uses the depth count of the attention, 24 plain
//! ReLU, 25 gate and up swapped, 26 no norm on the embedding, 27 no Q/K norms, 28 Q/K norms after the rotation, 29 (batches only) every token
//! reads the anchor of the first token of the batch, 30 (batches only) a batch forgets the convolution state, 31 a query head reads KV head
//! `h % n_kv` instead of `h / group`, 32 a file without `rope_freqs.weight` is accepted, 33 `[/ASSISTANT]` and `[/TOOL_CALL]` do not end an
//! answer, 34 the role names stay user text (the turn tags are then spelled out in bytes).

use super::qwen35::{new_rec_with, Rec, RecSlot};
use super::*;

pub(crate) const ARCH: &str = "quark";
/// The pre-tokenizer name of the published file: llama.cpp b13683 maps it to `LLAMA_VOCAB_PRE_TYPE_GPT2`, the plain GPT-2 expression
/// (the one `olmo` also gets; `Tokenizer::gpt2plain` here).
pub(crate) const PRE: &str = "gpt-2";

#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The tests that touch `PLANT` (or run the engine, which reads it) take turns on this lock.
#[cfg(test)]
pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[inline(always)]
pub(crate) fn plant(id: u32) -> bool {
    // read once per process: the hot loops call this
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A76_QUARK").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env == id
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_id: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ what the tokenizer and the chat need

/// True for the pre-tokenizer of this architecture: the plain GPT-2 split, accepted for `quark` only.
pub(crate) fn plain_gpt2(arch: &str, pre: &str) -> bool {
    arch == ARCH && pre == PRE
}

const STOPS: [&str; 2] = ["[/ASSISTANT]", "[/TOOL_CALL]"];

/// Tokens that end an answer besides the EOS of the file: the card and the generation settings of the model stop at `[/ASSISTANT]`,
/// `[/TOOL_CALL]` and `<|endoftext|>`. llama.cpp stops at them only if the file names them (`eot_token_id`): the lead checks the real file.
pub(crate) fn stop_names() -> &'static [&'static str] {
    if plant(33) {
        &STOPS[..0]
    } else {
        &STOPS[..]
    }
}

/// The role names the template of the file accepts (`tool` is read as `tool_result`).
const ROLE_NAMES: [&str; 7] = ["system", "user", "monologue", "assistant", "tool_call", "tool_result", "tool"];

/// Does this template build its turn tags from the role name? (the macro call of the published template)
pub(crate) fn tags_from_roles(template: &str) -> bool {
    template.contains("turn(role | upper") && !plant(34)
}

/// The messages with every role that is one of the template's fixed names marked as template text instead of user text, so that the tag the
/// template builds from it (`[USER]`) is read as the special token, as llama.cpp reads it. Any other role string stays user text (the
/// template refuses it anyway), and the content is untouched: a user who types `[USER]` still gets plain text (the template also breaks such
/// look-alikes with a zero-width space).
pub(crate) fn roles_as_template_text(messages: &crate::jinja::Value) -> crate::jinja::Value {
    use crate::jinja::{Dict, Value as J};
    let list = match messages {
        J::List(l) => l.borrow().clone(),
        other => return other.clone(),
    };
    let fixed: Vec<J> = list
        .iter()
        .map(|m| {
            let J::Dict(d) = m else { return m.clone() };
            let mut nd = Dict::new();
            for (k, v) in d.borrow().items.iter() {
                let nv = match v {
                    J::Str(r) if k.text == "role" && ROLE_NAMES.contains(&r.text.as_str()) => J::lit(r.text.as_str()),
                    _ => v.clone(),
                };
                nd.set(k.clone(), nv);
            }
            J::dict(nd)
        })
        .collect();
    J::list(fixed)
}

// ------------------------------------------------------------------------------------------------ weights

/// `attn_value_res_z` and `attn_value_res_lambda` of a layer after the first.
pub(super) struct QkVres {
    /// `n_kv * (1 + n_kv0)` rows of `n_embd` values (F32 in every published file): first the `n_kv` gate rows, then `n_kv` blocks of `n_kv0` mixing rows
    wz: Vec<f32>,
    /// `n_kv` rows of `n_kv0` values
    lambda: Vec<f32>,
}

/// What only a sliding layer has.
pub(super) struct QkLocal {
    /// one logit per query head
    sinks: Vec<f32>,
    in_proj: Tensor,
    /// `[channel][l_cache]`; tap `l_cache - 1` multiplies the newest input
    conv: Vec<f32>,
    out_proj: Tensor,
    /// per dimension: 1 = all attention, 0 = all convolution
    mix: Vec<f32>,
}

pub(super) struct QkLayer {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    pub(super) n_kv: usize,
    vres: Option<QkVres>,
    pub(super) local: Option<QkLocal>,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
}

pub(crate) struct Quark {
    pub(super) layers: Vec<QkLayer>,
    tok_norm: Vec<f32>,
    n_embd: usize,
    /// KV heads of layer 0 (the anchor of the value residual)
    pub(super) n_kv0: usize,
    pub(super) conv_k: usize,
    pub(super) window: usize,
    /// angle per position of every rotary pair: full layers (already divided by `rope_freqs`) and sliding layers
    pub(super) freq_full: Vec<f32>,
    pub(super) freq_swa: Vec<f32>,
    /// `rope_freqs.weight` (1 per pair when a file without full layers has none)
    factors: Vec<f32>,
    /// what multiplies cos and sin in the full layers
    pub(super) mscale_full: f32,
}

impl Quark {
    /// Bytes of convolution state one copy of a session keeps (f32).
    pub(crate) fn state_bytes(&self) -> usize {
        self.layers.iter().filter(|l| l.local.is_some()).count() * self.n_embd * (self.conv_k - 1) * 4
    }
}

/// A fresh state slot (zeros; the checkpoint ring is planned like Qwen3.5's).
pub(super) fn new_rec(q: &Quark, ctx: usize) -> RecSlot {
    let cur = Rec {
        st: q.layers.iter().map(|_| Vec::new()).collect(),
        conv: q.layers.iter().map(|l| if l.local.is_some() { vec![0.0; q.n_embd * (q.conv_k - 1)] } else { Vec::new() }).collect(),
        aux: Vec::new(),
        len: 0,
    };
    new_rec_with(cur, q.state_bytes(), ctx)
}

/// An array of the file (one value per layer) or one scalar repeated `n` times.
fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Vec<usize>, String> {
    let bad = || format!("inconsistent hyperparameters in the model ({key})");
    match g.meta.get(key) {
        Some(Value::A(a)) => {
            if a.len() < n {
                return Err(format!("inconsistent hyperparameters in the model ({key} has {} values for {n} layers)", a.len()));
            }
            a.iter().take(n).map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| bad())).collect()
        }
        Some(v) => v.as_u64().map(|x| vec![x as usize; n]).ok_or_else(|| bad()),
        None => Err(format!("missing metadata: {key}")),
    }
}

/// `llama_model_quark::load_arch_hparams` and `load_arch_tensors`, with a refusal for every variant this engine would compute differently.
pub(super) fn load(g: Gguf, repack: bool) -> Result<Model, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let bad = |what: &str| format!("inconsistent hyperparameters in the model ({ARCH}.{what})");
    let missing = |what: &str| format!("missing metadata: {ARCH}.{what}");
    let n_layer = g.u64(&key("block_count"))? as usize;
    let n_embd = g.u64(&key("embedding_length"))? as usize;
    let n_ff = g.u64(&key("feed_forward_length"))? as usize;
    let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
    // load_arch_hparams: the three keys read without a default
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).ok_or_else(|| missing("attention.layer_norm_rms_epsilon"))? as f32;
    let conv_k = g.u64(&key("shortconv.l_cache"))? as usize;
    let window = g.u64(&key("attention.sliding_window"))? as usize;
    if n_layer == 0 || n_layer > 512 || n_embd == 0 || n_embd > 1 << 16 || n_ff == 0 || n_ff > 1 << 20 {
        return Err(bad("block_count / embedding_length / feed_forward_length"));
    }
    // build_lfm_shortconv: GGML_ASSERT(n_shortconv_l_cache > 1)
    if !(2..=16).contains(&conv_k) {
        return Err(bad("shortconv.l_cache"));
    }
    let heads = per_layer(&g, &key("attention.head_count"), n_layer)?;
    let kvs = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    // the builder uses the head count of layer 0 for every layer (`create_tensor_qkv(.., n_head * n_embd_head_k, ..)`, sinks of `n_head`)
    let n_head = heads[0];
    if n_head == 0 || n_head > 1024 || heads.iter().any(|&h| h != n_head) {
        return Err(bad("attention.head_count"));
    }
    let hd = match g.u64(&key("attention.key_length")) {
        Ok(k) => k as usize,
        Err(_) => {
            if n_embd % n_head != 0 {
                return Err("inconsistent hyperparameters in the model (n_embd not divisible by n_head)".into());
            }
            n_embd / n_head
        }
    };
    // llama.cpp: "quark: all layers need the same key and value head size"
    if let Ok(x) = g.u64(&key("attention.value_length")) {
        if x as usize != hd {
            return Err(format!("{ARCH}.attention.value_length = {x} differs from the key length {hd}: all layers need the same key and value head size"));
        }
    }
    if hd == 0 || hd % 2 != 0 || hd > 256 {
        return Err("odd head_dim is not supported".into());
    }
    let n_rot = g.u64(&key("rope.dimension_count")).map(|x| x as usize).unwrap_or(hd);
    if n_rot == 0 || n_rot % 2 != 0 || n_rot > hd {
        return Err(format!("{ARCH}.rope.dimension_count = {n_rot} is invalid for head_dim = {hd}"));
    }
    let half = n_rot / 2;
    // load_swa_pattern(ml, 4): a bool per layer, or a period (layer il slides when il % n < n - 1; 0 = every layer slides)
    let sliding: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")) {
        Some(Value::A(a)) => {
            if a.len() < n_layer {
                return Err(bad("attention.sliding_window_pattern"));
            }
            let mut out = Vec::with_capacity(n_layer);
            for v in a.iter().take(n_layer) {
                out.push(v.as_bool().or_else(|| v.as_u64().map(|x| x != 0)).ok_or_else(|| bad("attention.sliding_window_pattern"))?);
            }
            out
        }
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| bad("attention.sliding_window_pattern"))? as usize;
            (0..n_layer).map(|il| n == 0 || il % n < n - 1).collect()
        }
        None => (0..n_layer).map(|il| il % 4 < 3).collect(),
    };
    let has_full = sliding.iter().any(|s| !*s);
    if sliding.iter().any(|s| *s) && (window == 0 || window > i32::MAX as usize) {
        return Err(bad("attention.sliding_window"));
    }
    // get_rope_params. Sliding layers: plain RoPE, base `freq_base_swa` (read without a default), scale 1, magnitude 1.
    let base_swa = match g.f64(&key("rope.freq_base_swa")) {
        Some(v) if v.is_finite() && v > 1.0 => v as f32,
        Some(_) => return Err(bad("rope.freq_base_swa")),
        None => return Err(missing("rope.freq_base_swa")),
    };
    let base = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    if !(base.is_finite() && base > 1.0) {
        return Err(bad("rope.freq_base"));
    }
    // Full layers: the frequencies are divided by `rope_freqs`, scale 1, no YaRN blend (`ext_factor = 0`), and cos and sin are multiplied by the
    // context's `yarn_attn_factor`, which for a file without a YaRN scaling type is `rope.scaling.yarn_attn_factor` (1 when absent) times
    // `rope.scaling.attn_factor` (llama-context.cpp). A file that names a YaRN scaling type would get another magnitude there: refused.
    if let Some(t) = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) {
        if t != "none" && t != "linear" {
            return Err(format!("{ARCH}.rope.scaling.type = '{t}' is not supported by the own engine (the YaRN frequencies of this architecture come from rope_freqs.weight)"));
        }
    }
    if g.f64(&key("rope.scaling.yarn_ext_factor")).is_some_and(|v| v != 0.0) {
        return Err(format!("{ARCH}.rope.scaling.yarn_ext_factor is not supported by the own engine"));
    }
    let mscale_full = (g.f64(&key("rope.scaling.attn_factor")).unwrap_or(1.0) * g.f64(&key("rope.scaling.yarn_attn_factor")).unwrap_or(1.0)) as f32;
    if !(mscale_full.is_finite() && mscale_full > 0.0) {
        return Err(bad("rope.scaling.attn_factor"));
    }
    let factors = if g.tensors.contains_key("rope_freqs.weight") {
        let f = load_vec(&g, "rope_freqs.weight")?;
        if f.len() != half || f.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(format!("rope_freqs.weight has {} values; expected {half} positive ones", f.len()));
        }
        f
    } else if has_full && !plant(32) {
        // without the tensor llama.cpp falls back to the YaRN settings of the context: not implemented here, not guessed
        return Err(format!("a {ARCH} file without rope_freqs.weight is not supported by the own engine; use the llama.cpp engine"));
    } else {
        vec![1.0; half]
    };
    let plain = |b: f32| -> Vec<f32> { (0..half).map(|j| b.powf(-(2.0 * j as f32) / n_rot as f32)).collect() };
    let freq_full: Vec<f32> = plain(base).iter().zip(&factors).map(|(f, ff)| f / ff).collect();
    let freq_swa = plain(base_swa);

    let tok = Tokenizer::from_gguf(&g)?;
    let n_vocab = tok.vocab_size();
    let embd = load_tensor(&g, "token_embd.weight")?;
    // `output.weight` is optional: without it the head is the embedding (TENSOR_DUPLICATED)
    let output = if g.tensors.contains_key("output.weight") { load_tensor(&g, "output.weight")? } else { load_tensor(&g, "token_embd.weight")? };
    if embd.cols != n_embd || embd.rows < n_vocab || output.cols != n_embd || output.rows < n_vocab {
        return Err("unexpected shape of token_embd/output".into());
    }
    let tok_norm = load_vec(&g, "token_embd_norm.weight")?;
    let out_norm = load_vec(&g, "output_norm.weight")?;
    if tok_norm.len() != n_embd || out_norm.len() != n_embd {
        return Err("unexpected shape of token_embd_norm/output_norm".into());
    }

    let n_kv0 = kvs[0];
    let q_dim = n_head * hd;
    let mut max_kv = 0usize;
    let mut layers: Vec<QkLayer> = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        let has = |x: &str| g.tensors.contains_key(&p(x));
        let err = || format!("unexpected tensor shapes in layer {i}");
        // a matrix of `rows` outputs over `cols` inputs, checked
        let mat = |name: &str, cols: usize, rows: usize| -> Result<Tensor, String> {
            let t = load_tensor(&g, &p(name))?;
            if t.cols != cols || t.rows != rows {
                return Err(err());
            }
            Ok(t)
        };
        let vec_of = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let x = load_vec(&g, &p(name))?;
            if x.len() != len {
                return Err(err());
            }
            Ok(x)
        };
        // the builder passes no bias to the attention output or to the feed-forward; `create_tensor_qkv` would take Q/K/V biases, which this
        // forward pass does not add
        for bias in ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_qkv.bias", "attn_output.bias", "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"] {
            if has(bias) {
                return Err(format!("layer {i} has the tensor {} (a bias the own engine does not apply); use the llama.cpp engine", p(bias)));
            }
        }
        let n_kv = kvs[i];
        if n_kv == 0 || n_kv > n_head || n_head % n_kv != 0 {
            return Err(bad("attention.head_count_kv"));
        }
        max_kv = max_kv.max(n_kv);
        let kv_dim = n_kv * hd;
        // create_tensor_qkv: one fused matrix `[q | k | v]` or three
        let (wq, wk, wv) = if has("attn_qkv.weight") {
            let qkv = mat("attn_qkv.weight", n_embd, q_dim + 2 * kv_dim)?;
            (qkv.slice_rows(0, q_dim), qkv.slice_rows(q_dim, kv_dim), qkv.slice_rows(q_dim + kv_dim, kv_dim))
        } else {
            (mat("attn_q.weight", n_embd, q_dim)?, mat("attn_k.weight", n_embd, kv_dim)?, mat("attn_v.weight", n_embd, kv_dim)?)
        };
        let vres = if i > 0 {
            // {n_embd, n_kv_i * (1 + n_kv_0)} and {n_kv_0, n_kv_i}; read in f32 whatever the stored type (F32 in every published file)
            let t = mat("attn_value_res_z.weight", n_embd, n_kv * (1 + n_kv0))?;
            let mm = &g.mmap[..];
            let mut wz = vec![0f32; t.rows * t.cols];
            for (r, o) in wz.chunks_mut(t.cols).enumerate() {
                dequant_row(t.dtype, t.row(mm, r), o);
            }
            let lt = load_tensor(&g, &p("attn_value_res_lambda.weight"))?;
            if lt.cols != n_kv0 || lt.rows != n_kv {
                return Err(err());
            }
            Some(QkVres { wz, lambda: vec_of("attn_value_res_lambda.weight", n_kv0 * n_kv)? })
        } else {
            None
        };
        let local = if sliding[i] {
            let ct = load_tensor(&g, &p("shortconv.conv.weight"))?;
            if ct.cols != conv_k || ct.rows != n_embd {
                return Err(err());
            }
            Some(QkLocal {
                sinks: vec_of("attn_sinks.weight", n_head)?,
                in_proj: mat("shortconv.in_proj.weight", n_embd, 3 * n_embd)?,
                conv: vec_of("shortconv.conv.weight", n_embd * conv_k)?,
                out_proj: mat("shortconv.out_proj.weight", n_embd, n_embd)?,
                mix: vec_of("local_mix.weight", n_embd)?,
            })
        } else {
            // llama.cpp refuses a file with a tensor it did not ask for; here it would mean the layer kinds were read wrong
            for t in ["attn_sinks.weight", "shortconv.in_proj.weight", "shortconv.conv.weight", "local_mix.weight"] {
                if has(t) {
                    return Err(format!("layer {i} is a full-attention layer by {ARCH}.attention.sliding_window_pattern but has the tensor {}", p(t)));
                }
            }
            None
        };
        layers.push(QkLayer {
            attn_norm: vec_of("attn_norm.weight", n_embd)?,
            post_attn_norm: vec_of("post_attention_norm.weight", n_embd)?,
            ffn_norm: vec_of("ffn_norm.weight", n_embd)?,
            post_ffn_norm: vec_of("post_ffw_norm.weight", n_embd)?,
            wq,
            wk,
            wv,
            wo: mat("attn_output.weight", q_dim, n_embd)?,
            q_norm: vec_of("attn_q_norm.weight", hd)?,
            k_norm: vec_of("attn_k_norm.weight", hd)?,
            n_kv,
            vres,
            local,
            w_gate: mat("ffn_gate.weight", n_embd, n_ff)?,
            w_up: mat("ffn_up.weight", n_embd, n_ff)?,
            w_down: mat("ffn_down.weight", n_ff, n_embd)?,
        });
    }

    // same repacking of Q4_K/Q6_K/Q8_0... as the other families (layer matrices only, never the embedding or the output)
    if repack {
        for l in layers.iter_mut() {
            let mut ts: Vec<&mut Tensor> = vec![&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.w_gate, &mut l.w_up, &mut l.w_down];
            if let Some(c) = l.local.as_mut() {
                ts.push(&mut c.in_proj);
                ts.push(&mut c.out_proj);
            }
            for t in ts {
                t.repack_release(&g);
            }
        }
    }

    let qk = Quark { layers, tok_norm, n_embd, n_kv0, conv_k, window, freq_full, freq_swa, factors, mscale_full };
    Ok(Model {
        // `n_kv` is the widest layer: it sizes the rows of the session cache (see the module comment)
        cfg: Config { n_layer, n_embd, n_ff, n_head, n_kv: max_kv, head_dim: hd, eps, n_ctx_train, n_vocab, rope_norm: false, embed_scale: 1.0, gelu: false, window: 0, n_rot, rope_mscale: 1.0, n_expert: 0, n_expert_used: 0, moe_norm: false, att_scale: 0.0, residual_scale: 1.0, logit_scale: 0.0, att_softcap: 0.0, final_softcap: 0.0 },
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
        nh: None,
        nc: None,
        qk: Some(qk),
        attn_temp: None,
        q4x: None,
        kv_q8: std::sync::atomic::AtomicBool::new(false),
        kv_q4: std::sync::atomic::AtomicBool::new(false),
    })
}

// ------------------------------------------------------------------------------------------------ the pieces of the forward pass

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `build_value_residual` for `n` tokens: `xn` the normed layer input, `v` the values of this layer (`n_kv` heads, changed in place),
/// `v0` the values of layer 0 of the SAME tokens (`n_kv0` heads).
/// `z = W_z x / sqrt(n_embd)`; `gate[g] = 2 sigmoid(z[g])`; `mix[g][h] = tanh(z[n_kv + g * n_kv0 + h]) + lambda[g][h]`;
/// `v'[g] = gate[g] v[g] + sum_h mix[g][h] v0[h]`.
#[allow(clippy::too_many_arguments)]
fn value_residual(vr: &QkVres, xn: &[f32], v: &mut [f32], v0: &[f32], n: usize, n_embd: usize, n_kv: usize, n_kv0: usize, hd: usize) {
    let nz = n_kv * (1 + n_kv0);
    // ggml_scale(z, 1 / sqrtf(n_embd))
    let zs = if plant(5) { 1.0 } else { 1.0 / (n_embd as f32).sqrt() };
    let mut z = vec![0f32; nz];
    let mut res = vec![0f32; hd];
    for t in 0..n {
        let x = &xn[t * n_embd..(t + 1) * n_embd];
        for (j, zj) in z.iter_mut().enumerate() {
            *zj = dot_f32(&vr.wz[j * n_embd..(j + 1) * n_embd], x) * zs;
        }
        // planted 29: in a batch every token reads the anchor of the first token (v0_t is per token)
        let ta = if plant(29) && n > 1 { 0 } else { t };
        let anchor = &v0[ta * n_kv0 * hd..(ta + 1) * n_kv0 * hd];
        for g in 0..n_kv {
            let gate = sigmoid(z[g]) * if plant(2) { 1.0 } else { 2.0 };
            res.fill(0.0);
            for h in 0..n_kv0 {
                // reshape_3d(mix, n_kv_0, n_kv, n_tokens): the KV head of layer 0 is the fastest index (planted 7: transposed)
                let k = if plant(7) { h * n_kv + g } else { g * n_kv0 + h };
                let zm = z[n_kv + k];
                let m = (if plant(4) { zm } else { zm.tanh() }) + if plant(3) { 0.0 } else { vr.lambda[k] };
                for (r, a) in res.iter_mut().zip(&anchor[h * hd..(h + 1) * hd]) {
                    *r += m * a;
                }
            }
            let vg = &mut v[t * n_kv * hd + g * hd..t * n_kv * hd + (g + 1) * hd];
            for (o, r) in vg.iter_mut().zip(&res) {
                *o = gate * *o + r;
            }
        }
    }
}

/// `build_norm(Qcur / Kcur, attn_q_norm / attn_k_norm)` then `build_rope`, for one head.
fn norm_rope(h: &mut [f32], w: &[f32], eps: f32, cs: &[(f32, f32)]) {
    if plant(28) {
        rope_cs(h, cs, false);
        rmsnorm_inplace(h, w, eps);
        return;
    }
    if !plant(27) {
        rmsnorm_inplace(h, w, eps);
    }
    rope_cs(h, cs, false);
}

/// `build_attn_mha` for the `group` query heads of one token that share KV head `g`: scores `K q * kq_scale` over the `np` visible rows
/// (`kc`/`vc` start at the first visible position, rows of `row` values, head `g` at `g * hd`), soft max with the optional sink of every head
/// (`ggml_soft_max` with sinks: one more logit, used as stored, that takes probability and adds no value), then `V kq`.
/// Plain scalar code: the one-token and the batch path call it, so they agree bit for bit.
#[allow(clippy::too_many_arguments)]
fn attend(q: &[f32], kc: &[u16], vc: &[u16], np: usize, g: usize, group: usize, n_kv: usize, hd: usize, row: usize, scale: f32, sinks: Option<&[f32]>, scores: &mut [f32], out: &mut [f32]) {
    assert!(np >= 1 && q.len() >= group * hd && out.len() >= group * hd && scores.len() >= np && kc.len() >= (np - 1) * row + n_kv * hd && vc.len() >= (np - 1) * row + n_kv * hd);
    out[..group * hd].fill(0.0);
    for j in 0..group {
        // grouped-query attention: query head `g * group + j` reads KV head `g` (planted 31: the head index modulo the KV heads)
        let kh = if plant(31) { (g * group + j) % n_kv } else { g };
        let qj = &q[j * hd..(j + 1) * hd];
        let sc = &mut scores[..np];
        for (t, s) in sc.iter_mut().enumerate() {
            let kr = &kc[t * row + kh * hd..t * row + (kh + 1) * hd];
            let mut acc = 0.0f32;
            for (a, &b) in qj.iter().zip(kr) {
                acc += a * f16_to_f32(b);
            }
            *s = acc * scale;
        }
        let mut m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if let Some(sk) = sinks {
            m = m.max(sk[j]);
        }
        let mut den = 0.0f32;
        for x in sc.iter_mut() {
            *x = (*x - m).exp();
            den += *x;
        }
        if let Some(sk) = sinks {
            den += (sk[j] - m).exp();
        }
        let inv = 1.0 / den;
        let o = &mut out[j * hd..(j + 1) * hd];
        for (t, s) in sc.iter().enumerate() {
            let p = *s * inv;
            let vr = &vc[t * row + kh * hd..t * row + (kh + 1) * hd];
            for (a, &b) in o.iter_mut().zip(vr) {
                *a += p * f16_to_f32(b);
            }
        }
    }
}

impl Model {
    /// One token at `pos`: the batch path with a batch of one.
    pub(super) fn forward_qk(&self, q: &Quark, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_qk(q, s, &[token], pos, want_logits)
    }

    /// `out[i] = W xs[i]` for the `n` rows of `xs`: `matvec` for one, `matmat` for a batch.
    fn mm_qk(&self, t: &Tensor, xs: &[f32], n: usize, out: &mut [f32]) {
        if n == 1 {
            self.matvec(t, xs, out, &mut ActCache::default());
        } else {
            self.matmat(t, xs, n, t.rows, out);
        }
    }

    /// `build_lfm_shortconv` for `n` tokens of the normed input `xn`: `[B | C | x] = in_proj(xn)`; the window of the convolution is the state
    /// (the last `ck - 1` values of `B * x` of every channel, oldest first) then the new value (`ggml_concat(conv, bx)`, `ggml_ssm_conv`);
    /// `y = C * conv`; `out_proj(y)`. The state is left holding the last `ck - 1` values (`build_conv_state_store`).
    fn shortconv_qk(&self, loc: &QkLocal, st: &mut [f32], xn: &[f32], n: usize, ck: usize) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let mut bcx = vec![0.0f32; n * 3 * e];
        self.mm_qk(&loc.in_proj, xn, n, &mut bcx);
        // planted 18: the state is not carried from one call to the next; planted 30: only a batch of several tokens forgets it
        if plant(18) || (plant(30) && n > 1) {
            st.fill(0.0);
        }
        let mut y = vec![0.0f32; n * e];
        for t in 0..n {
            let row = &bcx[t * 3 * e..(t + 1) * 3 * e];
            for ch in 0..e {
                let (b, cg, xv) = (row[ch], row[e + ch], row[2 * e + ch]);
                let bx = b * xv;
                let w = &loc.conv[ch * ck..(ch + 1) * ck];
                let sc = &mut st[ch * (ck - 1)..(ch + 1) * (ck - 1)];
                let mut sum = 0f32;
                for tap in 0..ck - 1 {
                    sum += sc[tap] * if plant(17) { w[ck - 1 - tap] } else { w[tap] };
                }
                sum += bx * if plant(17) { w[0] } else { w[ck - 1] };
                sc.rotate_left(1);
                sc[ck - 2] = bx;
                y[t * e + ch] = (if plant(19) { b } else { cg }) * sum;
            }
        }
        let mut out = vec![0.0f32; n * e];
        self.mm_qk(&loc.out_proj, &y, n, &mut out);
        out
    }

    /// `llama_model_quark::graph::graph` for `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go
    /// to `s.logits`. Every step names the line of the builder it mirrors.
    pub(super) fn forward_batch_qk(&self, qk: &Quark, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let (n_embd, hd, n_head, n_ff) = (c.n_embd, c.head_dim, c.n_head, c.n_ff);
        let q_dim = n_head * hd;
        // one row of the session cache (the widest layer)
        let kv_row = c.n_kv * hd;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "quark: position or token out of range");
        let mut rec = s.rec.take().expect("a quark session carries its convolution state");
        // the state follows the session: a call that does not continue from it would compute silently wrong numbers
        assert_eq!(rec.cur.len, start, "convolution state is at position {} but the call starts at {start}", rec.cur.len);

        // cur = build_inp_embd(tok_embd); cur = build_norm(cur, tok_norm, RMS)
        let mut x = vec![0.0f32; n * n_embd];
        let mut xn = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            let (xi, ei) = (&mut x[i * n_embd..(i + 1) * n_embd], &mut xn[i * n_embd..(i + 1) * n_embd]);
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), ei);
            if plant(26) {
                xi.copy_from_slice(ei);
            } else {
                rmsnorm(xi, ei, &qk.tok_norm, c.eps);
            }
        }

        // get_rope_params: (sin, cos) of every rotary pair at every position of the batch, magnitude included, for the two kinds of layer
        let half = qk.freq_full.len();
        let table = |freq: &dyn Fn(usize) -> f32, m: f32| -> Vec<(f32, f32)> {
            let mut cs = vec![(0f32, 0f32); n * half];
            for i in 0..n {
                for j in 0..half {
                    let (sin, cos) = rope_sin_cos((start + i) as f32 * freq(j));
                    cs[i * half + j] = (sin * m, cos * m);
                }
            }
            cs
        };
        // planted 12: the frequencies of the full layers without `rope_freqs`; planted 13: no magnitude on them
        let full = |j: usize| if plant(12) { qk.freq_full[j] * qk.factors[j] } else { qk.freq_full[j] };
        let cs_full = table(&full, if plant(13) { 1.0 } else { qk.mscale_full });
        // planted 11: the sliding layers rotate with the frequencies of the full ones; planted 14: they get the magnitude too
        let swa = |j: usize| if plant(11) { qk.freq_full[j] } else { qk.freq_swa[j] };
        let cs_swa = table(&swa, if plant(14) { qk.mscale_full } else { 1.0 });

        let mut q = vec![0.0f32; n * q_dim];
        let mut kk = vec![0.0f32; n * kv_row];
        let mut vv = vec![0.0f32; n * kv_row];
        let mut att = vec![0.0f32; n * q_dim];
        let mut y = vec![0.0f32; n * n_embd];
        let mut gate = vec![0.0f32; n * n_ff];
        let mut up = vec![0.0f32; n * n_ff];
        // values of layer 0, the anchor of the value residuals (`v0_t`): of the tokens of this call only
        let mut v0: Vec<f32> = Vec::new();
        let scale = 1.0 / (hd as f32).sqrt(); // kq_scale = 1 / sqrtf(n_embd_head)
        let np_max = start + n;

        for (li, l) in qk.layers.iter().enumerate() {
            let n_kv = l.n_kv;
            let kv_dim = n_kv * hd;
            let group = n_head / n_kv;
            // "the normed embedding is write 1 of the residual, the layer writes 2*il + 2 and 2*il + 3"
            let n_mix = 2.0f32 * li as f32 + 2.0;
            let n_mlp = if plant(23) { n_mix } else { n_mix + 1.0 };

            // x = build_norm(cur, attn_norm)
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            // build_qkv(layer, x, n_embd_head, n_head, n_head_kv(il))
            let (kk, vv) = (&mut kk[..n * kv_dim], &mut vv[..n * kv_dim]);
            self.mm_qk(&l.wq, &xn, n, &mut q);
            self.mm_qk(&l.wk, &xn, n, kk);
            self.mm_qk(&l.wv, &xn, n, vv);
            // il == 0: v0_t = Vcur; else Vcur = build_value_residual(x, Vcur, v0_t, il)
            match &l.vres {
                None => v0 = vv.to_vec(),
                Some(vr) => {
                    if !plant(1) {
                        value_residual(vr, &xn, vv, &v0, n, n_embd, n_kv, qk.n_kv0, hd);
                    }
                    // planted 6: the anchor is replaced by the values of layer 1
                    if plant(6) && li == 1 && n_kv == qk.n_kv0 {
                        v0 = vv.to_vec();
                    }
                }
            }
            // Qcur = build_norm(Qcur, attn_q_norm); Kcur = build_norm(Kcur, attn_k_norm); build_rope(Qcur), build_rope(Kcur)
            let cs = if l.local.is_some() { &cs_swa } else { &cs_full };
            for i in 0..n {
                let csi = &cs[i * half..(i + 1) * half];
                for h in q[i * q_dim..(i + 1) * q_dim].chunks_mut(hd) {
                    norm_rope(h, &l.q_norm, c.eps, csi);
                }
                for h in kk[i * kv_dim..(i + 1) * kv_dim].chunks_mut(hd) {
                    norm_rope(h, &l.k_norm, c.eps, csi);
                }
                // build_attn stores K and V (after the value residual) in the cache of the layer
                let pos = start + i;
                store_f16(&kk[i * kv_dim..(i + 1) * kv_dim], &mut s.k[li][pos * kv_row..pos * kv_row + kv_dim]);
                store_f16(&vv[i * kv_dim..(i + 1) * kv_dim], &mut s.v[li][pos * kv_row..pos * kv_row + kv_dim]);
            }
            // y = build_attn(.., Qcur, Kcur, Vcur, .., layer.attn_sinks, .., 1/sqrt(n_embd_head), il). Causal mask: token i sees 0..=start+i, so
            // writing the K/V of the whole batch first changes nothing. A sliding layer reads the last `window` positions, the current one
            // included (`is_masked_swa`: masked when p1 - p0 >= n_swa), and has a sink per query head.
            let (win, sinks): (usize, Option<&[f32]>) = match &l.local {
                Some(loc) => (qk.window, if plant(8) { None } else { Some(&loc.sinks[..]) }),
                None => (if plant(10) { qk.window } else { 0 }, None),
            };
            let win = if plant(9) && win > 0 { win + 1 } else { win };
            let (kc, vc) = (&s.k[li], &s.v[li]);
            let qr = &q;
            att.par_chunks_mut(group * hd).enumerate().for_each_init(
                || vec![0.0f32; np_max],
                |sc, (idx, out)| {
                    let (i, g) = (idx / n_kv, idx % n_kv);
                    let pos = start + i;
                    let t0 = if win > 0 { (pos + 1).saturating_sub(win) } else { 0 };
                    let qg = &qr[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                    let sk = sinks.map(|sv| &sv[g * group..(g + 1) * group]);
                    attend(qg, &kc[t0 * kv_row..], &vc[t0 * kv_row..], pos - t0 + 1, g, group, n_kv, hd, kv_row, scale, sk, sc, out);
                },
            );
            // build_attn: the output matrix (`layer.wo`, no bias)
            self.mm_qk(&l.wo, &att, n, &mut y);
            // if (is_swa(il)) { y_conv = build_lfm_shortconv(.., x, il); y = y_conv + (y - y_conv) * local_mix }
            if let Some(loc) = &l.local {
                let yc = self.shortconv_qk(loc, &mut rec.cur.conv[li], &xn, n, qk.conv_k);
                if !plant(15) {
                    for (yr, cr) in y.chunks_mut(n_embd).zip(yc.chunks(n_embd)) {
                        for ((a, b), m) in yr.iter_mut().zip(cr).zip(&loc.mix) {
                            *a = if plant(16) { *a + (*b - *a) * m } else { *b + (*a - *b) * m };
                        }
                    }
                }
            }
            // y = build_norm(y, attn_post_norm); cur = cur * sqrt((n_mix - 1) / n_mix) + y / sqrt(n_mix)
            let (sa, sb) = (((n_mix - 1.0) / n_mix).sqrt(), 1.0 / n_mix.sqrt());
            for (yr, xr) in y.chunks_mut(n_embd).zip(x.chunks_mut(n_embd)) {
                if !plant(20) {
                    rmsnorm_inplace(yr, &l.post_attn_norm, c.eps);
                }
                for (a, b) in xr.iter_mut().zip(yr.iter()) {
                    *a = *a * sa + *b * sb;
                }
            }

            // h = build_norm(cur, ffn_norm); h = build_ffn(h, up, gate, down, LLM_FFN_RELU_SQR, LLM_FFN_PAR):
            // tmp = up h; cur = gate h; cur = relu(cur)^2; cur = cur * tmp; cur = down cur
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            self.mm_qk(&l.w_gate, &xn, n, &mut gate);
            self.mm_qk(&l.w_up, &xn, n, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                // planted 25: the activation on the up branch; planted 24: plain ReLU
                let (a, b) = if plant(25) { (*u, *g) } else { (*g, *u) };
                let r = a.max(0.0);
                *g = (if plant(24) { r } else { r * r }) * b;
            }
            self.mm_qk(&l.w_down, &gate, n, &mut y);
            // h = build_norm(h, ffn_post_norm); cur = cur * sqrt((n_mlp - 1) / n_mlp) + h / sqrt(n_mlp)
            let (sa, sb) = (((n_mlp - 1.0) / n_mlp).sqrt(), 1.0 / n_mlp.sqrt());
            for (yr, xr) in y.chunks_mut(n_embd).zip(x.chunks_mut(n_embd)) {
                if !plant(21) {
                    rmsnorm_inplace(yr, &l.post_ffn_norm, c.eps);
                }
                for (a, b) in xr.iter_mut().zip(yr.iter()) {
                    *a = *a * sa + *b * sb;
                }
            }
        }
        rec.cur.len = start + n;
        s.rec = Some(rec);

        // cur = build_norm(cur, output_norm); logits = output cur (the last token only: the others are never read)
        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

#[cfg(test)]
#[path = "quark_tests.rs"]
mod tests;
