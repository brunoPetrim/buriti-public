//! HRM-Text (`general.architecture = "hrm_text"`: DFM Mimir 1B v1, v1.5, v1.8 and v1.8 Mini of Danish Foundation Models, Apache 2.0 weights):
//! what the main path of `model.rs` needs to know. Round a76, EXPERIMENTAL: written from the sources, never run on a real file.
//!
//! Read from llama.cpp b13683 (MIT): `src/models/hrm-text.cpp` (the whole file), `llama_model_rope_type` (NeoX pairs), `build_inp_embd`
//! (`embedding_scale` multiplies the token embedding when the key is not zero), `llama-vocab.cpp` (the pre-tokenizer `gemma4`), and from the
//! headers of the published GGUF files (metadata read by range requests by the survey of this round; no weight was downloaded).
//!
//! THE MODE. The authors trained these models as prefix language models (`hrm_text.hrm.prefix_lm = true`: the prompt is attended in both
//! directions) and their cards ask for their own runtime. llama.cpp b13683 says in its source "prefix-LM prefill is not implemented (causal
//! attention only); kept for round-trip". THIS FILE IMPLEMENTS THAT CAUSAL MODE OF LLAMA.CPP, NOT THE PREFIX-LM MODE THE AUTHORS TRAINED.
//! Matching llama.cpp therefore proves the arithmetic of this engine, not the behaviour the authors intended: the answers may be worse than
//! the ones of their runtime, and nothing here can be compared with it.
//!
//! The layer is an ordinary one: RMS norms WITHOUT weights before the attention and before the feed-forward, Q, K and V without biases, full
//! NeoX RoPE, a sigmoid gate over the whole attention output before `attn_output` (`attn_gate.weight`, `[n_embd -> q_dim]`, fed with the
//! normed attention input: the gate of Muse Glimmer, `MuseLayer` in `model.rs`), SwiGLU. What is new is the SCHEDULE. The file holds two stacks
//! of `layers_per_stack` layers, LOW (`blk.0 ..`) and HIGH (`blk.lps ..`), and runs them like this:
//!
//! ```text
//! zH = embedding * embedding_scale          zL = hrm.z_l_init (one learned vector, the same for every position)
//! for h in 0..h_cycles:
//!     for l in 0..l_cycles:  zL = low(zH + zL)
//!     zH = high(zH + zL)
//! logits = output . zH
//! ```
//!
//! Every call of a stack (a PASS) ends with a weightless RMS norm and has its OWN KV cache slots: `block_count` of the file is the number of
//! slots, `lps * h_cycles * (l_cycles + 1)` (128 for 32 weight layers in the 1B files, 48 for 12 in the Mini), not the number of weight layers.
//! There is no `output_norm` tensor: the norm that ends the last pass is the last thing before the head.
//!
//! How it sits in `model.rs` (the Nanbeige4.3 precedent: weight sets reused, one KV slot per logical layer): `Config::n_layer` counts the slots,
//! `Model::layers` holds the `2 * lps` weight layers, `loop_plan` returns `(lps, passes, false)` so the two layer loops walk the slots, and
//! three hooks per loop do the rest: `Run::begin` (zH, zL and the first input), `Run::layer` (the weight layer of a slot) and `Run::end_slot`
//! (the norm at the end of a pass, the state it updates and the input of the next pass). The weightless norms are the ordinary ones with a
//! vector of ones (`x * inv * 1.0` is `x * inv` bit for bit), and the norm of the LAST pass is the ordinary final norm of `model.rs`.
//! The pass that serves several conversations at once (`multi.rs`) does not take this model (`multi_supported` is false for a looped layer
//! list and for a gated layer), so several conversations go through `forward` one token at a time, each with its own `Run`.
//!
//! Memory: every pass keeps a cache, so the KV cache is `slots / weight layers` (4 times) the one of an ordinary model of this depth:
//! 128 slots x 2 (K and V) x 1536 values x 2 bytes = 786 KB per position, 3.2 GB at the trained context of 4096 (1B); the Mini 48 x 2 x 1024 x 2.
//!
//! Tokenizer: the files say `tokenizer.ggml.model = "gpt2"` with `tokenizer.ggml.pre = "gemma4"`; in llama.cpp b13683 that pair is the Gemma 4
//! tokenizer (`gemma4_vocab` below). The chat is rendered from the Jinja of the file by the generic path (`chat_generic.rs`); the template is
//! an older Gemma 4 one, changed by the authors.
//!
//! Planted bugs (`BURITI_PLANT_A76_HRM=n`, tests only, read once per process): 1 the low and the high stack swapped, 2 zL is not added to the
//! input of a pass, 3 the second half of the passes writes into (and reads) the KV slots of the first half, 4 the norm at the end of a pass is
//! skipped, 5 the attention gate is not loaded, 6 the embedding scale is ignored, 7 `hrm.z_l_init` is taken as zero, 8 the high pass runs
//! first in every cycle, 9 a `block_count` that is not `lps * h_cycles * (l_cycles + 1)` is accepted, 10 adjacent-pair RoPE instead of NeoX,
//! 11 the `gpt2` + `gemma4` vocabulary is not taken as the Gemma 4 tokenizer, 12 the batch path alone skips the norm at the end of a pass,
//! 13 a file with norm weights or biases that llama.cpp does not read is accepted, 14 the float activations are not selected (the model runs
//! with 8-bit activations), 15 the repacking stays on with float activations, 16 the batched float product reads the vector of the first
//! token for every token.
//!
//! FLOAT ACTIVATIONS (decision of 2027-01-01, measured by the lead on the real files with the owner present). The engine multiplies quantized
//! weights by activations rounded to 8 bits (blocks of 32 or 256 values, one scale per block). In this architecture every norm is weightless,
//! so nothing scales down the few very large values of the residual stream, and the block that holds one rounds its neighbours away. Measured:
//! on the 1B Q4_K_M file the 8-bit path gives another first choice and almost flat probabilities (2 to 7 away from the float path of the same
//! engine), while the float path follows llama.cpp (same first choice, mean 0.4 to 0.9 on texts of 6 to 27 tokens); on the Mini nothing is
//! close to anything (0.1 to 1.3 between any two of own-int, own-float and llama.cpp). So THIS ARCHITECTURE RUNS WITH FLOAT ACTIVATIONS BY
//! DEFAULT: `float_act` is true for a loaded HRM-Text model and for no other (it reads the metadata of the model itself, so other models
//! loaded in the same process keep the 8-bit path), `Model::matvec` then takes no quantized activation (the float row product `dot_row`)
//! and `Model::matmat` goes to `matmat_float` here (the same `dot_row` per row and token, so a batch equals token by token to the bit),
//! and the loader does not repack (a repacked tensor only has 8-bit kernels). It is the computation of the diagnostic `BURITI_FLOAT_ACT=1`,
//! per model. Slower: one float product per row and token, no pass over 4 or 8 activations at once. `BURITI_HRM_INT_ACT=1` (diagnosis only,
//! environment only, read once per process, logged once) goes back to the 8-bit activations, whose output is wrong for this architecture.

use rayon::prelude::*;

use super::{load_vec, rmsnorm_inplace, Layer, Model, MuseLayer, Tensor};
use crate::native::gguf::Gguf;
use crate::native::quant::dot_row;

pub(crate) const ARCH: &str = "hrm_text";

const K_LPS: &str = "hrm_text.hrm.layers_per_stack";
const K_H: &str = "hrm_text.hrm.h_cycles";
const K_L: &str = "hrm_text.hrm.l_cycles";
const K_PREFIX: &str = "hrm_text.hrm.prefix_lm";
const K_SCALE: &str = "hrm_text.embedding_scale";
const Z_L_INIT: &str = "hrm.z_l_init";

/// The engine's own ceiling of logical layers (the one of the Nanbeige loop in `model.rs`).
const MAX_SLOTS: u64 = 1024;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A76_HRM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_: u32) -> bool {
    false
}

/// Tests only: a synthetic file with this key runs with the 8-bit activations (the environment switch is read once per process, and the tests
/// need both paths in one process).
#[cfg(test)]
pub(crate) const TEST_INT_ACT: &str = "hrm_text.test.int_act";

/// `BURITI_HRM_INT_ACT=1` (diagnosis only, environment only, read once per process): back to the 8-bit activations. Logged once.
fn int_act_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("BURITI_HRM_INT_ACT").is_some_and(|v| v != "0" && !v.is_empty());
        if on {
            eprintln!("[native] hrm_text: BURITI_HRM_INT_ACT is set: 8-bit activations (diagnosis only; the output of this architecture is wrong with them)");
        }
        on
    })
}

/// Does the model of this file multiply with FLOAT activations? True for HRM-Text (see the head of this file) and for nothing else: the
/// answer comes from the metadata of the model itself, so it is per model, not per process.
pub(crate) fn float_act(g: &Gguf) -> bool {
    if !g.meta.contains_key(K_LPS) || plant(14) {
        return false;
    }
    #[cfg(test)]
    if g.meta.contains_key(TEST_INT_ACT) {
        return false;
    }
    !int_act_asked()
}

/// The loader's `repack` for this file: off with float activations (a repacked tensor has only 8-bit kernels; `BURITI_FLOAT_ACT` does the same
/// for the whole process). Unchanged for every other model.
pub(super) fn repack_allowed(g: &Gguf, repack: bool) -> bool {
    repack && (!float_act(g) || plant(15))
}

/// `out[i] = W . xs[i]` for `n` vectors with float activations: the same `dot_row` per row as the one-token path of `Model::matvec` without a
/// quantized activation, so the bits of a batch are those of token by token. `out` is `n x rows_out`, token by token.
pub(super) fn matmat_float(mm: &[u8], t: &Tensor, xs: &[f32], n: usize, rows_out: usize, out: &mut [f32]) {
    let cols = t.cols;
    debug_assert_eq!(xs.len(), n * cols);
    debug_assert_eq!(out.len(), n * rows_out);
    debug_assert!(rows_out <= t.rows && t.rep.is_none());
    out.par_chunks_mut(rows_out.max(1)).enumerate().for_each(|(i, o)| {
        let i = if plant(16) { 0 } else { i };
        let x = &xs[i * cols..(i + 1) * cols];
        o.par_chunks_mut(16).enumerate().for_each(|(ci, chunk)| {
            for (j, v) in chunk.iter_mut().enumerate() {
                *v = dot_row(t.dtype, t.row(mm, ci * 16 + j), x);
            }
        });
    });
}

/// The schedule of the file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plan {
    /// layers of one stack (`hrm.layers_per_stack`)
    pub(crate) lps: usize,
    pub(crate) h_cycles: usize,
    pub(crate) l_cycles: usize,
    /// `embedding_scale` of the file; 1 when the key is absent or zero (llama.cpp scales only when it is not zero)
    pub(crate) embed_scale: f32,
}

impl Plan {
    /// Calls of a stack in one forward pass: `l_cycles` low ones and a high one, `h_cycles` times.
    pub(crate) fn passes(&self) -> usize {
        self.h_cycles * (self.l_cycles + 1)
    }

    /// KV cache slots (the `block_count` of the file): one per layer of every pass.
    pub(crate) fn slots(&self) -> usize {
        self.lps * self.passes()
    }

    /// Weight layers in the file: the low stack (`blk.0 ..`) and the high stack (`blk.lps ..`).
    pub(crate) fn weight_layers(&self) -> usize {
        2 * self.lps
    }

    /// Is pass `p` a call of the HIGH stack? (the last one of every cycle)
    pub(crate) fn is_high(&self, pass: usize) -> bool {
        let in_cycle = pass % (self.l_cycles + 1);
        if plant(8) {
            in_cycle == 0
        } else {
            in_cycle == self.l_cycles
        }
    }

    /// The weight layer (`blk.<n>`) that cache slot `slot` runs. llama.cpp: `blk_base = l == l_cycles ? lps : 0`, layer `blk_base + il`.
    pub(crate) fn weight_of(&self, slot: usize) -> usize {
        let high = self.is_high(slot / self.lps) != plant(1);
        slot % self.lps + if high { self.lps } else { 0 }
    }

    /// The embedding scale the loader uses (`current` is what the loader had: 1 for this architecture).
    pub(super) fn embed_scale(&self, current: f32) -> f32 {
        if plant(6) {
            current
        } else {
            self.embed_scale
        }
    }
}

fn read(g: &Gguf) -> Option<(u64, u64, u64)> {
    Some((g.meta.get(K_LPS)?.as_u64()?, g.meta.get(K_H)?.as_u64()?, g.meta.get(K_L)?.as_u64()?))
}

/// The schedule of a LOADED model, `None` for every other architecture. Three lookups in the metadata: cheap enough for once per forward pass.
pub(crate) fn plan_of(g: &Gguf) -> Option<Plan> {
    let (lps, h, l) = read(g)?;
    let scale = g.f64(K_SCALE).map_or(0.0, |v| v as f32);
    Some(Plan { lps: lps as usize, h_cycles: h as usize, l_cycles: l as usize, embed_scale: if scale != 0.0 { scale } else { 1.0 } })
}

/// Does this model run the HRM schedule?
pub(crate) fn runs(m: &Model) -> bool {
    m.gguf.meta.contains_key(K_LPS)
}

/// The loader's reading of the schedule, with the check of llama.cpp (`load_arch_hparams`: the three counts are positive and
/// `lps * h_cycles * (l_cycles + 1) == block_count`) and the refusal of every file this engine would compute differently from llama.cpp.
/// `block_count` is the key of the file (the number of cache slots).
pub(super) fn plan(g: &Gguf, block_count: usize) -> Result<Plan, String> {
    let bad = || format!("inconsistent hyperparameters in the model ({K_LPS} / h_cycles / l_cycles / block_count)");
    // llama.cpp reads the three keys without a default
    let (lps, h, l) = read(g).ok_or_else(|| format!("{K_LPS}, {K_H} or {K_L} is missing from the model file"))?;
    if lps == 0 || h == 0 || l == 0 || lps > MAX_SLOTS || h > MAX_SLOTS || l > MAX_SLOTS {
        return Err(bad());
    }
    // 64-bit, as llama.cpp computes it: a 32-bit product could wrap and match
    let slots = lps * h * (l + 1);
    if (slots != block_count as u64 && !plant(9)) || slots > MAX_SLOTS || lps >= block_count as u64 {
        return Err(bad());
    }
    let p = plan_of(g).ok_or_else(bad)?;
    if !p.embed_scale.is_finite() {
        return Err(format!("inconsistent hyperparameters in the model ({K_SCALE})"));
    }
    let n_embd = g.u64("hrm_text.embedding_length")? as usize;
    // the learned start of the low state: one vector of `n_embd` values, no suffix
    if load_vec(g, Z_L_INIT)?.len() != n_embd {
        return Err(format!("unexpected shape of {Z_L_INIT}"));
    }
    // llama.cpp creates no norm weight and no bias for this architecture (a file that has one does not load there); this engine would apply
    // the ones it knows, so such a file is refused instead of computed another way
    if !plant(13) {
        for i in 0..p.weight_layers() {
            for t in ["attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight", "post_ffw_norm.weight", "attn_qkv.bias", "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias", "attn_sinks.weight"] {
                let name = format!("blk.{i}.{t}");
                if g.tensors.contains_key(&name) {
                    return Err(format!("{ARCH}: the tensor {name} is not part of this architecture in llama.cpp; not supported by the own engine"));
                }
            }
        }
        for name in ["output_norm.weight", "rope_freqs.weight"] {
            if g.tensors.contains_key(name) {
                return Err(format!("{ARCH}: the tensor {name} is not part of this architecture in llama.cpp; not supported by the own engine"));
            }
        }
    }
    // llama.cpp would scale the rotation of a file that asks for it; no published file does, and it was never compared: refused
    if g.meta.get("hrm_text.rope.scaling.type").and_then(|v| v.as_str()).is_some_and(|t| t != "none") {
        return Err(format!("{ARCH}.rope.scaling.type is not supported by the own engine"));
    }
    if float_act(g) {
        eprintln!("[native] hrm_text: this architecture runs with float activations in the own engine (slower): with 8-bit activations its output is wrong");
    }
    // said once per load: the mode is the one of llama.cpp, not the one of the authors (see the head of this file)
    if g.meta.get(K_PREFIX).and_then(|v| v.as_bool()).unwrap_or(false) {
        eprintln!("[native] hrm_text: this file was trained as a prefix language model; the own engine runs it in the causal mode of llama.cpp (prefix-LM prefill is not implemented), so answers may be worse than with the authors' runtime");
    }
    Ok(p)
}

/// The attention gate of weight layer `i` (`blk.i.attn_gate.weight`, `[n_embd -> q_dim]`) as the gate of `model.rs`. The epsilon belongs to the
/// norms after the attention and the feed-forward of Muse Glimmer, which this architecture does not have.
pub(super) fn gate(t: Tensor, n_embd: usize, q_dim: usize, i: usize, eps: f32) -> Result<Option<MuseLayer>, String> {
    if t.cols != n_embd || t.rows != q_dim {
        return Err(format!("unexpected tensor shapes in layer {i} (attn_gate)"));
    }
    if plant(5) {
        return Ok(None);
    }
    Ok(Some(MuseLayer { gate: t, post_eps: eps }))
}

/// The KV cache slot of logical layer `slot`: its own. Planted bug 3 (tests only): the second half of the passes shares the slots of the first.
pub(super) fn kv_slot(run: Option<&Run>, slot: usize) -> usize {
    match run {
        Some(r) if plant(3) => slot % (r.plan.slots() / 2).max(1),
        _ => slot,
    }
}

/// `BURITI_HRM_TRACE=1` (diagnosis only, environment only, read once per process): one line per pass with the size of the residual stream of the
/// last row (rms, largest value and where), to see how far from a flat vector the input of the weightless norms is.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BURITI_HRM_TRACE").is_some_and(|v| v != "0" && !v.is_empty()))
}

/// (rms, largest absolute value, its index) of a row.
fn stats(row: &[f32]) -> (f32, f32, usize) {
    let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len().max(1) as f32).sqrt();
    let (at, max) = row.iter().enumerate().fold((0, 0f32), |(i, m), (j, v)| if v.abs() > m { (j, v.abs()) } else { (i, m) });
    (rms, max, at)
}

/// The two states of one forward pass (one row of `n_embd` values per token of the call). Nothing of it outlives the call: what a later token
/// needs of the earlier ones is in the KV cache of every slot.
pub(crate) struct Run {
    plan: Plan,
    n_embd: usize,
    /// the high state: the scaled embedding, then the output of the last high pass
    zh: Vec<f32>,
    /// the low state: `hrm.z_l_init` in every row, then the output of the last low pass
    zl: Vec<f32>,
}

impl Run {
    /// Called once before the layer loop with the scaled embeddings in `x` (`n` rows): keeps them as zH, sets zL to the learned vector and leaves
    /// the input of the first pass, zH + zL, in `x`. `None` (and `x` untouched) for every model that is not HRM-Text.
    pub(super) fn begin(m: &Model, x: &mut [f32]) -> Option<Run> {
        let plan = plan_of(&m.gguf)?;
        let n_embd = m.cfg.n_embd;
        // checked by the loader (`plan`): present, a float type, `n_embd` values
        let init = if plant(7) { vec![0.0; n_embd] } else { load_vec(&m.gguf, Z_L_INIT).unwrap_or_else(|_| vec![0.0; n_embd]) };
        let zh = x.to_vec();
        let mut zl = vec![0.0f32; x.len()];
        for row in zl.chunks_mut(n_embd) {
            row.copy_from_slice(&init);
        }
        let mut run = Run { plan, n_embd, zh, zl };
        if trace() {
            let (a, b) = (stats(&run.zh[run.zh.len() - n_embd..]), stats(&run.zl[run.zl.len() - n_embd..]));
            eprintln!("[hrm] begin: rows {} | zH (scaled embedding) rms {:.4} max {:.3} at {} | zL (z_l_init) rms {:.4} max {:.3} at {}", x.len() / n_embd, a.0, a.1, a.2, b.0, b.1, b.2);
        }
        run.next_input(x);
        Some(run)
    }

    /// `x = zH + zL`, the input of every pass (llama.cpp: `ggml_add(ctx0, zH, zL)`).
    fn next_input(&mut self, x: &mut [f32]) {
        if plant(2) {
            x.copy_from_slice(&self.zh);
            return;
        }
        for ((o, h), l) in x.iter_mut().zip(&self.zh).zip(&self.zl) {
            *o = *h + *l;
        }
    }

    /// The weight layer that cache slot `slot` runs.
    pub(super) fn layer<'a>(&self, m: &'a Model, slot: usize) -> &'a Layer {
        &m.layers[self.plan.weight_of(slot)]
    }

    /// Called after the feed-forward of every slot with the residual stream in `x`. At the end of a pass that is not the last: the weightless
    /// norm that ends a stack call, the result becomes zL (a low pass) or zH (a high pass), and `x` becomes the input of the next pass. The end
    /// of the LAST pass is left alone: its norm is the final norm of `model.rs` (a vector of ones, the same arithmetic) and the head reads it.
    pub(super) fn end_slot(&mut self, m: &Model, slot: usize, x: &mut [f32]) {
        let p = self.plan;
        if (slot + 1) % p.lps != 0 {
            return;
        }
        if trace() {
            // the last row, before the norm that ends the pass: a few huge values among many small ones make the int8 activations coarse
            let (rms, max, at) = stats(&x[x.len() - self.n_embd..]);
            let pass = slot / p.lps;
            eprintln!("[hrm] pass {pass} ({}) ends at slot {slot}: last row rms {rms:.4} max {max:.3} at {at} (max / rms {:.1})", if p.is_high(pass) { "high" } else { "low" }, max / rms.max(1e-30));
        }
        if slot + 1 >= p.slots() {
            return;
        }
        let batch = x.len() > self.n_embd;
        if !plant(4) && !(plant(12) && batch) {
            for row in x.chunks_mut(self.n_embd) {
                rmsnorm_inplace(row, &m.out_norm, m.cfg.eps);
            }
        }
        if p.is_high(slot / p.lps) {
            self.zh.copy_from_slice(x);
        } else {
            self.zl.copy_from_slice(x);
        }
        self.next_input(x);
    }
}

/// `tokenizer.ggml.model = "gpt2"` with `tokenizer.ggml.pre = "gemma4"` under this architecture. In llama.cpp b13683 the pair is the tokenizer
/// of `model = "gemma4"`: both are BPE with merges, and the pre-tokenizer type GEMMA4 is what sets everything else (spaces written as U+2581,
/// no word split, the text cut only at runs of newlines, a run of newlines that is a token emitted as that token, no space cleaning, and
/// `add_bos` forced to true). The model name `gemma4` there only sets the pre-tokenizer to `gemma4` and clears the default special ids, which
/// the file gives anyway. So the engine's Gemma 4 tokenizer is used; the chat format is NOT the hand-written Gemma 4 one (`tokenizer.rs`
/// refuses it for another architecture and the Jinja of the file is rendered by the generic path).
pub(crate) fn gemma4_vocab(g: &Gguf, model: &str) -> bool {
    let s = |k: &str| g.meta.get(k).and_then(|v| v.as_str());
    model == "gpt2" && s("general.architecture") == Some(ARCH) && s("tokenizer.ggml.pre") == Some("gemma4") && !plant(11)
}

/// The tokens that end an answer: the EOS of the file (`<turn|>` in the published ones) and the three texts llama.cpp b13683 marks as
/// end-of-generation by name for a Gemma 4 vocabulary (`<eos>`, `<turn|>`, `<|tool_response>`), when the vocabulary has them.
pub(crate) fn stops(eos: u32, find: impl Fn(&str) -> Option<u32>) -> Vec<u32> {
    let mut out = vec![eos];
    for t in ["<turn|>", "<eos>", "<|tool_response>"] {
        if let Some(id) = find(t) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}
