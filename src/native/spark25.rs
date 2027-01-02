//! Spark-X2.5 1.7B and 4B (`general.architecture = "spark2_5"`, XHToken, Apache 2.0; round a76, EXPERIMENTAL): what the main path of `model.rs`
//! needs to know, the pieces that path does not have (the gate of the attention heads, the exact GELU, one rotary plan per kind of layer) and the
//! pre-tokenizer of the files.
//!
//! Read from llama.cpp b13683 (MIT): `src/models/spark2-5.cpp` (the whole file), `llama-model.cpp` (`get_rope_params`, `get_rope_freq_base`: the
//! sliding layers take `rope_freq_base_train_swa`; `n_rot_full` / `n_rot_swa`), `llama-hparams.cpp` (`n_rot(il)`), `llama-hparams.h`
//! (`is_masked_swa`: a sliding layer sees the last `n_swa` positions, the current one included), `ggml-cpu/ops.cpp` (`ggml_compute_forward_rope_flt`:
//! `theta_scale = freq_base^(-2 / n_dims)`, NeoX pairs `(i, i + n_dims / 2)` inside the first `n_dims` values of a head, the rest copied),
//! `llama-graph.cpp` (`LLM_FFN_GELU_ERF` with a parallel gate: `gelu_erf(gate x) * (up x)`), `llama-vocab.cpp` (`LLAMA_VOCAB_PRE_TYPE_SPARK2_5`) and
//! `unicode.cpp` (`unicode_split_digits`, `unicode_split_cjk`, `unicode_split_digit`); and from the header of `Spark-X2.5-1.7B-Q4_K_M.gguf` of
//! `XHToken/Spark-X2.5-1.7B-GGUF` (metadata only, read by the survey of the round; no weight was downloaded). NOTHING here ran on a real file: the
//! f64 reference of the tests was written by the same hand as this file, so only the comparison with llama.cpp on the real file decides.
//!
//! The layer is a plain pre-norm one (RMS norms with weights, no bias, NO norm on Q and K, SwiGLU-shaped feed-forward, head tied to the embedding).
//! What is new:
//! - **a gate per attention head**: `blk.N.attn_gate.weight` is `[n_embd -> n_head]`; `g = sigmoid(W x)` with `x` the normed input of the attention,
//!   and the output of head `h` (its `head_dim` values) is multiplied by `g[h]` BEFORE `attn_output` (Muse Glimmer has one value per element);
//! - **two kinds of layer**, one bool per layer (`attention.sliding_window_pattern`), each with its own rotary plan: the full layers rotate only
//!   the first `rope.dimension_count` (64) values of a head of 256 with `rope.freq_base` (5,000,000), the sliding ones (window 512)
//!   `rope.dimension_count_swa` (256) values with `rope.freq_base_swa` (10,000). `Config::n_rot` is ONE number for the model, so the frequencies of
//!   each layer live here (`Extra::inv`) and the three passes ask this file for them;
//! - **the exact GELU** (`0.5 x (1 + erf(x / sqrt 2))`): the GELU of `vmath.rs` is the tanh form of Gemma (up to 4.7e-4 away).
//!
//! The KV cache keeps the whole context for every layer, also for the sliding ones (as Gemma 3, Mellum and Aion do here).
//! CPU only: the GPU pass and the LoRA trainer know none of the three pieces (`gpu_view` refuses; the trainer has its own list).
//! The chat is rendered from the Jinja of the file by the generic path (`chat_generic.rs`).
//!
//! What could move to the shared code later: `erff` and `gelu_erf_mul` to `vmath.rs` (with a SIMD form: today one scalar `exp` per value above
//! 1.25), the per-layer rotary table to `Layer` (Gemma 3, Mellum and Aion would use it too), `pieces` next to the `hunyuan-dense` cascade.
//!
//! Second reading (a76, after the first real comparison: same first choice, distance above a Q8_0, already with ONE token): the one-token path
//! was read again operation by operation (`build_inp_embd`, `build_norm` + `ggml_compute_forward_rms_norm_f32`, `build_qkv`, `build_attn_iswa_impl`
//! and `build_attn_mha`, the gate lines of the builder, `build_ffn`, `ggml_glu_impl`, and `ggml-cpu/vec.h` fetched from the tag:
//! `ggml_gelu_erf_f32`, `ggml_vec_sigmoid_f32`) and NO difference of formula was found, except that ggml takes `erfcf` below -5.5 (now done here
//! too; far too small to explain the distance). What is left is the rounding of the activations or something no source shows; the diagnosis
//! switches of `Diag` (`BURITI_SPARK_GELU`, `BURITI_SPARK_GATE`, `BURITI_SPARK_ROPE`) let one program try the variants on the real file.
//!
//! Planted bugs (`BURITI_PLANT_A76_SPARK=n`, tests only, read once per process): 1 sliding and full layers swapped, 2 the gate is not applied,
//! 3 the gates of the heads in reverse order, 4 the tanh GELU instead of the exact one, 5 the sliding layers rotate only `dimension_count` values,
//! 6 the full layers rotate with the base of the sliding ones, 7 the window is one position too wide, 8 one gate per ELEMENT (cycling through the
//! heads) instead of one per head, 9 in a batch every token gets the gate of the first one, 10 the pass of several conversations (`multi.rs`) gives
//! the sliding layers the table of the full ones, 11 a gate tensor of another shape is accepted, 12 a file with `rope.scaling.type = yarn` is
//! accepted, 13 pre-tokenizer: the final pass that isolates every digit is skipped, 14 pre-tokenizer: CR and LF stay glued to the punctuation
//! before them (the DeepSeek-V3 expression), 15 pre-tokenizer: a run of line breaks is one piece (the DeepSeek-V3 expression), 16 `erf` by the
//! Abramowitz and Stegun formula 7.1.26 (1.5e-7 away).

use super::{load_tensor, rope_sin_cos, Layer, Model, Tensor};
use crate::native::gguf::{Gguf, Value};
use crate::native::kernels::ActCache;
use crate::native::ucat;

pub(crate) const ARCH: &str = "spark2_5";
/// `tokenizer.ggml.pre` of the files.
pub(crate) const PRE: &str = "spark2_5";
/// The value `Tokenizer::code_pre` takes for this pre-tokenizer (`tokenizer.rs` routes the text to `pieces`; 1 and 2 are `code_pretok.rs`).
pub(crate) const PRE_KIND: u8 = 0xA7;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A76_SPARK").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_: u32) -> bool {
    false
}

/// DIAGNOSIS ONLY (environment only, never the page; read once per process; every default is what llama.cpp b13683 does by the reading of
/// this file). They exist so that ONE compiled program can try, on the real file next to llama-server, the variants of the pieces that are new
/// in this architecture (round a76: the first real comparison left a distance larger than a Q8_0 should):
/// - `BURITI_SPARK_GELU=erf|tanh|quick|silu`: the activation of the feed-forward (`erf` = exact, the default; `tanh` = Gemma's form;
///   `quick` = `x * sigmoid(1.702 x)`);
/// - `BURITI_SPARK_GATE=head|off|reversed|element|float`: the gate of the attention heads (`float` = the same gate computed from the
///   dequantized weights and the float input, with no 8-bit activation: tells a rounding-sensitive gate from a wrong one);
/// - `BURITI_SPARK_ROPE=file|swap|whole|onebase|iter`: `swap` = the rotary plans of the two kinds of layer exchanged (the windows stay),
///   `whole` = every layer rotates the whole head with its own base, `onebase` = the sliding layers use `rope.freq_base` too,
///   `iter` = the frequencies by repeated f32 multiplication, as ggml computes them, instead of `powf`.
/// A value that is not one of the words is ignored. One line of the log names what is switched.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum DiagGelu {
    Erf,
    Tanh,
    Quick,
    Silu,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum DiagGate {
    Head,
    Off,
    Reversed,
    Element,
    Float,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum DiagRope {
    File,
    Swap,
    Whole,
    OneBase,
    Iter,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Diag {
    pub gelu: DiagGelu,
    pub gate: DiagGate,
    pub rope: DiagRope,
}

impl Diag {
    const DEFAULT: Diag = Diag { gelu: DiagGelu::Erf, gate: DiagGate::Head, rope: DiagRope::File };

    /// The switches from three optional words (separate from the environment so that a test can call it).
    pub(crate) fn parse(gelu: Option<&str>, gate: Option<&str>, rope: Option<&str>) -> Diag {
        let d = Diag::DEFAULT;
        Diag {
            gelu: match gelu {
                Some("tanh") => DiagGelu::Tanh,
                Some("quick") => DiagGelu::Quick,
                Some("silu") => DiagGelu::Silu,
                _ => d.gelu,
            },
            gate: match gate {
                Some("off") => DiagGate::Off,
                Some("reversed") => DiagGate::Reversed,
                Some("element") => DiagGate::Element,
                Some("float") => DiagGate::Float,
                _ => d.gate,
            },
            rope: match rope {
                Some("swap") => DiagRope::Swap,
                Some("whole") => DiagRope::Whole,
                Some("onebase") => DiagRope::OneBase,
                Some("iter") => DiagRope::Iter,
                _ => d.rope,
            },
        }
    }
}

/// The switches of this process.
pub(crate) fn diag() -> Diag {
    static D: std::sync::OnceLock<Diag> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok();
        let (a, b, c) = (var("BURITI_SPARK_GELU"), var("BURITI_SPARK_GATE"), var("BURITI_SPARK_ROPE"));
        let d = Diag::parse(a.as_deref(), b.as_deref(), c.as_deref());
        if d != Diag::DEFAULT {
            eprintln!("[native] spark2_5 DIAGNOSIS switches are on (not what llama.cpp computes): gelu {:?}, gate {:?}, rope {:?}", d.gelu, d.gate, d.rope);
        }
        d
    })
}

// ---------------------------------------------------------------------------------------------------------------- the plan of the file

/// The kinds of the layers, the window and the pair frequencies of each kind.
pub(crate) struct Plan {
    sliding: Vec<bool>,
    window: usize,
    inv_full: Vec<f32>,
    inv_swa: Vec<f32>,
}

/// `base^(-2 i / n_rot)` for the `n_rot / 2` pairs (ggml: `theta_scale = powf(freq_base, -2.0f / n_dims)`).
fn pair_freqs(base: f32, n_rot: usize) -> Vec<f32> {
    (0..n_rot / 2).map(|i| base.powf(-(2.0 * i as f32) / n_rot as f32)).collect()
}

/// `pair_freqs` the way ggml walks them (`theta *= theta_scale` in f32, pair after pair): diagnosis only (`BURITI_SPARK_ROPE=iter`).
fn pair_freqs_iter(base: f32, n_rot: usize) -> Vec<f32> {
    let scale = base.powf(-2.0 / n_rot as f32);
    let mut f = 1.0f32;
    (0..n_rot / 2)
        .map(|_| {
            let v = f;
            f *= scale;
            v
        })
        .collect()
}

impl Plan {
    /// Does layer `i` slide (window and the rotary plan of the sliding layers: the two always go together)?
    pub(crate) fn sliding(&self, i: usize) -> bool {
        self.sliding[i] != plant(1)
    }

    /// Positions a sliding layer sees, the current one included.
    pub(crate) fn window(&self) -> usize {
        if plant(7) {
            self.window + 1
        } else {
            self.window
        }
    }

    /// What layer `i` carries besides the tensors of the common layer `l`: its gate and its rotary frequencies. Refuses a gate of another shape and
    /// every tensor the graph of llama.cpp does not have (the common loader would apply them: norms on Q and K, biases, norms after the blocks).
    pub(super) fn layer(&self, g: &Gguf, l: &Layer, i: usize, n_embd: usize, n_head: usize) -> Result<Extra, String> {
        let gate = load_tensor(g, &format!("blk.{i}.attn_gate.weight"))?;
        if (gate.cols != n_embd || gate.rows != n_head) && !plant(11) {
            return Err(format!("unexpected shape of blk.{i}.attn_gate.weight ({ARCH}: one row per attention head)"));
        }
        let plain = l.q_norm.is_empty() && l.k_norm.is_empty() && l.bq.is_empty() && l.bk.is_empty() && l.bv.is_empty() && l.bo.is_empty() && l.sinks.is_empty() && l.post_attn_norm.is_empty() && l.post_ffn_norm.is_empty() && l.moe.is_none() && l.xb.is_none();
        if !plain {
            return Err(format!("layer {i} has tensors the {ARCH} graph does not use (norms on Q and K, biases, sinks or experts): not supported by the own engine"));
        }
        let sliding = self.sliding(i);
        Ok(Extra { gate, sliding, inv: if sliding { self.inv_swa.clone() } else { self.inv_full.clone() } })
    }
}

/// Reads the layer kinds and the two rotary plans, and refuses every variant this engine would compute differently from llama.cpp.
/// `head_dim` is the one the common loader already validated.
pub(crate) fn plan(g: &Gguf, n_layer: usize, head_dim: usize) -> Result<Plan, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    // llama.cpp reads both without a default (`get_key`, `get_arr`); the graph asserts the standard window
    let window = g.u64(&key("attention.sliding_window")).unwrap_or(0);
    let sliding: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")).and_then(Value::as_arr) {
        Some(a) if a.len() == n_layer && window > 0 && window <= i32::MAX as u64 => a.iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect(),
        _ => return Err(format!("inconsistent hyperparameters in the model ({ARCH}.attention.sliding_window / sliding_window_pattern)")),
    };
    // No YaRN, no long-rope and no linear factor in the published headers: with any of them llama.cpp would scale the frequencies of the FULL layers
    // only (`get_rope_freq_scale`), which this file does not do. Refused, not guessed.
    let scaling = g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str);
    if scaling.is_some_and(|t| t != "none") && !plant(12) {
        return Err(format!("{ARCH}.rope.scaling.type is not supported by the own engine (only none)"));
    }
    let one = |k: &str| g.f64(&key(k)).is_none_or(|v| (v - 1.0).abs() < 1e-6 || v == 0.0);
    if !one("rope.scaling.factor") || !one("rope.scaling.attn_factor") || !one("rope.scale_linear") || g.tensors.contains_key("rope_freqs.weight") {
        return Err(format!("{ARCH}: a RoPE scaling factor in the file is not supported by the own engine"));
    }
    // llama.cpp: `rope_freq_base_train` defaults to 10000, the base of the sliding layers to the base of the full ones
    let base = |k: &str, default: f64| match g.f64(&key(k)) {
        Some(v) if v.is_finite() && v > 1.0 => Ok(v as f32),
        Some(_) => Err(format!("inconsistent hyperparameters in the model ({ARCH}.{k})")),
        None => Ok(default as f32),
    };
    let base_full = base("rope.freq_base", 10000.0)?;
    let base_swa = base("rope.freq_base_swa", base_full as f64)?;
    // llama.cpp: `n_rot_full` defaults to the head size, `n_rot_swa` to `n_rot_full`; ggml asserts an even count that fits the head
    let dims = |k: &str, default: usize| match g.meta.get(&key(k)) {
        Some(v) => match v.as_u64() {
            Some(n) if n > 0 && n % 2 == 0 && n as usize <= head_dim => Ok(n as usize),
            _ => Err(format!("{ARCH}.{k} is invalid for head_dim = {head_dim}")),
        },
        None => Ok(default),
    };
    let n_rot_full = dims("rope.dimension_count", head_dim)?;
    let n_rot_swa = dims("rope.dimension_count_swa", n_rot_full)?;
    let inv_full = pair_freqs(if plant(6) { base_swa } else { base_full }, n_rot_full);
    let inv_swa = pair_freqs(base_swa, if plant(5) { n_rot_full } else { n_rot_swa });
    // diagnosis only (`BURITI_SPARK_ROPE`, see `Diag`)
    let (inv_full, inv_swa) = match diag().rope {
        DiagRope::File => (inv_full, inv_swa),
        DiagRope::Swap => (inv_swa, inv_full),
        DiagRope::Whole => (pair_freqs(base_full, head_dim), pair_freqs(base_swa, head_dim)),
        DiagRope::OneBase => (inv_full, pair_freqs(base_full, n_rot_swa)),
        DiagRope::Iter => (pair_freqs_iter(base_full, n_rot_full), pair_freqs_iter(base_swa, n_rot_swa)),
    };
    Ok(Plan { sliding, window: window as usize, inv_full, inv_swa })
}

// ---------------------------------------------------------------------------------------------------------------- what a layer carries

/// The part of a Spark-X2.5 layer the common `Layer` has no field for.
pub(super) struct Extra {
    /// `[n_head x n_embd]`: one row per attention head. Never repacked: the plain kernels read it in the three passes (same bits for 1, 4 and 8
    /// activations, principle 1 of the engine).
    gate: Tensor,
    sliding: bool,
    /// the pair frequencies of this layer: `rope.dimension_count / 2` of them in a full layer, `rope.dimension_count_swa / 2` in a sliding one
    inv: Vec<f32>,
}

impl Extra {
    /// The pair frequencies of this layer (the one-token pass: `rope` rotates `2 * len` values of every head and leaves the rest).
    pub(super) fn inv(&self) -> &[f32] {
        &self.inv
    }

    #[cfg(test)]
    pub(super) fn is_sliding(&self) -> bool {
        self.sliding
    }

    #[cfg(test)]
    pub(super) fn gate_shape(&self) -> (usize, usize) {
        (self.gate.rows, self.gate.cols)
    }
}

/// `(sin, cos)` of every pair at every position of a batch, one table per kind of layer (the pass of a prompt and the pass of several
/// conversations; the one-token pass computes the same products with `rope`: `rope_sin_cos(pos as f32 * inv[j])`, magnitude 1).
pub(super) struct Tables {
    full: Vec<(f32, f32)>,
    swa: Vec<(f32, f32)>,
    half_full: usize,
    half_swa: usize,
    /// planted bug 10 only: the sliding layers read the table of the full ones
    cross: bool,
}

/// The pair frequencies of the first layer of a kind (all layers of a kind share them); empty when the model has no such layer.
fn kind_inv(layers: &[Layer], sliding: bool) -> &[f32] {
    let found = layers.iter().filter_map(|l| l.spark.as_ref()).find(|s| s.sliding == sliding);
    match found {
        Some(s) => &s.inv[..],
        None => &[],
    }
}

impl Tables {
    fn build(layers: &[Layer], positions: &[usize], cross: bool) -> Option<Tables> {
        if layers.iter().all(|l| l.spark.is_none()) {
            return None;
        }
        let table = |inv: &[f32]| {
            let mut t = Vec::with_capacity(positions.len() * inv.len());
            for &p in positions {
                t.extend(inv.iter().map(|f| rope_sin_cos(p as f32 * f)));
            }
            t
        };
        let (fi, si) = (kind_inv(layers, false), kind_inv(layers, true));
        Some(Tables { full: table(fi), swa: table(si), half_full: fi.len(), half_swa: si.len(), cross })
    }

    /// The tables of the positions `start .. start + n` (a prompt read in one pass). `None` for every other architecture.
    pub(super) fn batch(layers: &[Layer], start: usize, n: usize) -> Option<Tables> {
        // every other architecture: nothing is allocated
        if layers.iter().all(|l| l.spark.is_none()) {
            return None;
        }
        let positions: Vec<usize> = (start..start + n).collect();
        Tables::build(layers, &positions, false)
    }

    /// The tables of one token per conversation, each at its own position (`multi.rs`). `None` for every other architecture.
    pub(super) fn multi(layers: &[Layer], positions: &[usize]) -> Option<Tables> {
        Tables::build(layers, positions, plant(10))
    }

    /// The pairs of row `i` (the i-th position given) for the layer that carries `sp`.
    pub(super) fn row(&self, sp: &Extra, i: usize) -> &[(f32, f32)] {
        if sp.sliding && !(self.cross && self.half_full > 0) {
            &self.swa[i * self.half_swa..(i + 1) * self.half_swa]
        } else {
            &self.full[i * self.half_full..(i + 1) * self.half_full]
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- the gate of the heads

/// `att` (the outputs of the heads of ONE token, `n_head * head_dim` values) times the sigmoid of the gate of each head (`g`: `n_head` values).
fn apply_gate(g: &[f32], att: &mut [f32]) {
    let mode = diag().gate;
    if plant(2) || g.is_empty() || mode == DiagGate::Off {
        return;
    }
    let n_head = g.len();
    let hd = att.len() / n_head;
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    if plant(8) || mode == DiagGate::Element {
        att.iter_mut().enumerate().for_each(|(d, a)| *a *= sig(g[d % n_head]));
        return;
    }
    for (h, head) in att.chunks_mut(hd).enumerate() {
        let s = sig(g[if plant(3) || mode == DiagGate::Reversed { n_head - 1 - h } else { h }]);
        head.iter_mut().for_each(|a| *a *= s);
    }
}

/// One token: `xn` is the normed input of the attention (still unchanged after it), `att` the outputs of the heads, `scratch` any buffer of at
/// least `n_head` values that is free after the attention (`Session::q`). Called right before `attn_output`.
pub(super) fn gate_one(m: &Model, sp: &Extra, xn: &[f32], scratch: &mut [f32], att: &mut [f32], ac: &mut ActCache) {
    let n_head = sp.gate.rows;
    ac.clear();
    if diag().gate == DiagGate::Float {
        gate_float(m, sp, xn, 1, &mut scratch[..n_head]);
    } else {
        m.matvec(&sp.gate, xn, &mut scratch[..n_head], ac);
    }
    apply_gate(&scratch[..n_head], att);
}

/// Diagnosis only (`BURITI_SPARK_GATE=float`): the gate products of `n` rows from the dequantized weights and the float input (no 8-bit
/// activation, one plain dot product per head), the same in the three passes.
fn gate_float(m: &Model, sp: &Extra, xn: &[f32], n: usize, out: &mut [f32]) {
    let (n_head, cols) = (sp.gate.rows, sp.gate.cols);
    let mm = &m.gguf.mmap[..];
    let mut w = vec![0.0f32; cols];
    for h in 0..n_head {
        crate::native::quant::dequant_row(sp.gate.dtype, sp.gate.row(mm, h), &mut w);
        for i in 0..n {
            out[i * n_head + h] = crate::native::quant::dot_f32(&w, &xn[i * cols..(i + 1) * cols]);
        }
    }
}

/// `n` tokens (rows of a prompt, or one token of each of `n` conversations): `xn` has `n` rows of `n_embd` values, `att` the `n` rows of head
/// outputs, `scratch` at least `n * n_head` free values (the Q buffer). The products are the ones of `gate_one`, bit for bit.
pub(super) fn gate_rows(m: &Model, sp: &Extra, xn: &[f32], n: usize, scratch: &mut [f32], att: &mut [f32]) {
    let n_head = sp.gate.rows;
    if n == 0 || n_head == 0 {
        return;
    }
    let q_dim = att.len() / n;
    if diag().gate == DiagGate::Float {
        gate_float(m, sp, xn, n, &mut scratch[..n * n_head]);
    } else {
        m.matmat(&sp.gate, xn, n, n_head, &mut scratch[..n * n_head]);
    }
    for (i, row) in att.chunks_mut(q_dim).enumerate() {
        let gi = if plant(9) { 0 } else { i };
        apply_gate(&scratch[gi * n_head..(gi + 1) * n_head], row);
    }
}

// ---------------------------------------------------------------------------------------------------------------- the exact GELU

/// `erf(x)` in f64: the rational approximations of FreeBSD `s_erf.c` (Sun Microsystems, 1993: "Permission to use, copy, modify, and distribute this
/// software is freely granted, provided that this notice is preserved"), with one `exp` in the tail instead of the split that buys the last bits of
/// a double (the caller rounds to f32). Checked in round a76 against the series `2/sqrt(pi) e^(-x^2) sum 2^n x^(2n+1) / (2n+1)!!` on 200,000 points
/// of [-6.5, 6.5]: at most 3.2e-15 away (a script outside the repository; the test of this file repeats the check on a grid).
/// With `tail` it returns `erfc(|x|)` instead.
fn erf_or_tail(x: f64, tail: bool) -> f64 {
    const ERX: f64 = 8.450_629_115_104_675_292_97e-1;
    const PP: [f64; 5] = [1.283_791_670_955_125_585_61e-1, -3.250_421_072_470_014_993_70e-1, -2.848_174_957_559_851_047_66e-2, -5.770_270_296_489_441_591_57e-3, -2.376_301_665_665_016_260_84e-5];
    const QQ: [f64; 5] = [3.979_172_239_591_553_528_19e-1, 6.502_224_998_876_729_444_85e-2, 5.081_306_281_875_765_627_76e-3, 1.324_947_380_043_216_445_26e-4, -3.960_228_278_775_368_123_20e-6];
    const PA: [f64; 7] = [-2.362_118_560_752_659_440_77e-3, 4.148_561_186_837_483_316_66e-1, -3.722_078_760_357_013_238_47e-1, 3.183_466_199_011_617_536_74e-1, -1.108_946_942_823_966_774_76e-1, 3.547_830_432_561_823_593_71e-2, -2.166_375_594_868_790_843_00e-3];
    const QA: [f64; 6] = [1.064_208_804_008_442_282_86e-1, 5.403_979_177_021_710_489_37e-1, 7.182_865_441_419_626_628_68e-2, 1.261_712_198_087_616_421_12e-1, 1.363_708_391_202_905_073_62e-2, 1.198_449_984_679_910_741_70e-2];
    const RA: [f64; 8] = [-9.864_944_034_847_148_227_05e-3, -6.938_585_727_071_817_643_72e-1, -1.055_862_622_532_329_098_14e1, -6.237_533_245_032_600_603_96e1, -1.623_966_694_625_734_703_55e2, -1.846_050_929_067_110_359_94e2, -8.128_743_550_630_659_342_46e1, -9.814_329_344_169_145_485_92];
    const SA: [f64; 8] = [1.965_127_166_743_925_712_92e1, 1.376_577_541_435_190_426_00e2, 4.345_658_774_752_292_288_21e2, 6.453_872_717_332_678_803_36e2, 4.290_081_400_275_678_333_86e2, 1.086_350_055_417_794_351_34e2, 6.570_249_770_319_281_701_35, -6.042_441_521_485_809_874_38e-2];
    const RB: [f64; 7] = [-9.864_942_924_700_099_285_97e-3, -7.992_832_376_805_230_065_74e-1, -1.775_795_491_775_475_198_89e1, -1.606_363_848_558_219_160_62e2, -6.375_664_433_683_896_277_22e2, -1.025_095_131_611_077_249_54e3, -4.835_191_916_086_513_970_19e2];
    const SB: [f64; 7] = [3.033_806_074_348_245_829_24e1, 3.257_925_129_965_739_188_26e2, 1.536_729_586_084_436_959_94e3, 3.199_858_219_508_595_539_08e3, 2.553_050_406_433_164_425_83e3, 4.745_285_412_069_553_672_15e2, -2.244_095_244_658_581_833_62e1];
    // c[0] + z c[1] + z^2 c[2] + ...
    fn poly(c: &[f64], z: f64) -> f64 {
        c.iter().rev().fold(0.0, |acc, v| acc * z + v)
    }
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    // erfc(a) from 1.25 on, with no subtraction: exp(-a^2 - 0.5625 + R/S) / a
    let tail_of = |a: f64| {
        let s = 1.0 / (a * a);
        let q = if a < 1.0 / 0.35 { poly(&RA, s) / (1.0 + s * poly(&SA, s)) } else { poly(&RB, s) / (1.0 + s * poly(&SB, s)) };
        (-a * a - 0.5625 + q).exp() / a
    };
    if tail {
        // erfc of a non-negative argument; beyond 28 it is 0 in any float
        return if a < 1.25 {
            1.0 - erf_or_tail(a, false)
        } else if a < 28.0 {
            tail_of(a)
        } else {
            0.0
        };
    }
    let r = if a < 0.84375 {
        let z = a * a;
        a + a * (poly(&PP, z) / (1.0 + z * poly(&QQ, z)))
    } else if a < 1.25 {
        let s = a - 1.0;
        ERX + poly(&PA, s) / (1.0 + s * poly(&QA, s))
    } else if a >= 6.0 {
        1.0
    } else {
        1.0 - tail_of(a)
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// `erf(x)` in f64 (see `erf_or_tail`).
fn erf64(x: f64) -> f64 {
    erf_or_tail(x, false)
}

/// `erfcf(a)` for `a >= 0`: above 1.25 the complement without the subtraction `1 - erf` (the same approximations; FreeBSD's `erfc` uses them up to 28).
fn erfcf_tail(a: f32) -> f32 {
    erf_or_tail(a as f64, true) as f32
}

/// `erff` of C: the error function of an f32, rounded to f32 (ggml calls `erff`; Rust's standard library has none).
pub(super) fn erff(x: f32) -> f32 {
    if plant(16) {
        // Abramowitz and Stegun 7.1.26
        let a = x.abs() as f64;
        let t = 1.0 / (1.0 + 0.327_591_1 * a);
        let y = 1.0 - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-a * a).exp();
        return if x < 0.0 { -y as f32 } else { y as f32 };
    }
    erf64(x as f64) as f32
}

/// `gate[i] = gelu(gate[i]) * up[i]` with the exact GELU, in the f32 steps of ggml (`ggml_vec_geglu_erf_f32`:
/// `0.5f * x * (1.0f + erff(x * SQRT_2_INV)) * g`). The same function in the three passes, one value at a time: the same bits everywhere.
pub(super) fn gelu_erf_mul(gate: &mut [f32], up: &[f32]) {
    if plant(4) {
        return crate::native::vmath::gelu_mul(gate, up);
    }
    match diag().gelu {
        DiagGelu::Erf => {}
        DiagGelu::Tanh => return crate::native::vmath::gelu_mul(gate, up),
        DiagGelu::Silu => return crate::native::vmath::silu_mul(gate, up),
        DiagGelu::Quick => {
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g / (1.0 + (-1.702 * *g).exp()) * *u;
            }
            return;
        }
    }
    for (g, u) in gate.iter_mut().zip(up) {
        *g = gelu_erf(*g) * *u;
    }
}

/// `ggml_gelu_erf_f32` of b13683 (`ggml-cpu/vec.h`, read in the second pass of a76): `0.5f*x*(1.0f + erff(x*SQRT_2_INV))`, and below -5.5,
/// where that sum cancels, `0.5f*x*erfcf(-x*SQRT_2_INV)`.
fn gelu_erf(x: f32) -> f32 {
    const SQRT_2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;
    if x < -5.5 && !plant(16) {
        return 0.5 * x * erfcf_tail(-x * SQRT_2_INV);
    }
    0.5 * x * (1.0 + erff(x * SQRT_2_INV))
}

// ---------------------------------------------------------------------------------------------------------------- the pre-tokenizer

/// `\p{N}`
fn is_number(c: char) -> bool {
    ucat::category(c) == ucat::NUMBER
}

/// `[一-龥぀-ゟ゠-ヿ]` (`unicode_split_cjk`)
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

fn is_letter(c: char) -> bool {
    ucat::category(c) == ucat::LETTER
}

fn is_letter_or_mark(c: char) -> bool {
    matches!(ucat::category(c), ucat::LETTER | ucat::MARK)
}

/// Format characters (`\p{Cf}`) and the private-use planes: neither punctuation nor symbol for llama.cpp, and `ucat.rs` has no class for them.
/// (An unassigned code point is not told apart from a symbol here: a known limit, shared with the `hunyuan-dense` cascade.)
fn is_format_or_private(c: char) -> bool {
    matches!(c as u32,
        0xAD | 0x600..=0x605 | 0x61C | 0x6DD | 0x70F | 0x890..=0x891 | 0x8E2 | 0x180E | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB
        | 0x110BD | 0x110CD | 0x13430..=0x1343F | 0x1BCA0..=0x1BCA3 | 0x1D173..=0x1D17A | 0xE0001 | 0xE0020..=0xE007F
        | 0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD)
}

/// `[\p{P}\p{S}]`: what is no letter, mark, number, white space, control or format character.
fn is_punct_or_symbol(c: char) -> bool {
    ucat::category(c) == 0 && !c.is_whitespace() && !c.is_control() && !is_format_or_private(c)
}

/// One match of the third expression at `i` of the piece `c`, or `None` (ordered alternatives, the first that matches wins):
/// `[!-/:-@\[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ' '?[\p{P}\p{S}]+ | [\r\n] | \s+(?!\S) | \s+`.
/// It differs from the DeepSeek-V3 expression (`dsv41/prompt.rs`) in two places: no `[\r\n]*` after the punctuation, and ONE line break per piece
/// instead of `\s*[\r\n]+`.
fn match3(c: &[char], i: usize) -> Option<usize> {
    let n = c.len();
    let ch = c[i];
    let run = |mut k: usize, f: &dyn Fn(char) -> bool| {
        while k < n && f(c[k]) {
            k += 1;
        }
        k
    };
    let nl = |x: char| x == '\r' || x == '\n';
    // 1) one ASCII punctuation character followed by ASCII letters
    if ch.is_ascii_punctuation() && i + 1 < n && c[i + 1].is_ascii_alphabetic() {
        return Some(run(i + 1, &|x| x.is_ascii_alphabetic()));
    }
    // 2) an optional character that is no CR, LF, letter, punctuation or symbol, then letters and marks
    let prefix = !nl(ch) && !is_letter(ch) && !is_punct_or_symbol(ch);
    if prefix && i + 1 < n && is_letter_or_mark(c[i + 1]) {
        return Some(run(i + 1, &is_letter_or_mark));
    }
    if is_letter_or_mark(ch) {
        return Some(run(i, &is_letter_or_mark));
    }
    // 3) " "? punctuation or symbols
    let j = if ch == ' ' { i + 1 } else { i };
    let k = run(j, &is_punct_or_symbol);
    if k > j {
        return Some(if plant(14) { run(k, &nl) } else { k });
    }
    if plant(15) {
        // the DeepSeek-V3 tail: \s*[\r\n]+ | \s+(?!\S) | \s+
        let ws = run(i, &char::is_whitespace);
        if ws > i {
            if let Some(m) = (i..ws).rev().find(|&m| nl(c[m])) {
                return Some(m + 1);
            }
            return Some(if ws < n && ws - 1 > i { ws - 1 } else { ws });
        }
        return None;
    }
    // 4) one CR or LF
    if nl(ch) {
        return Some(i + 1);
    }
    // 5) \s+(?!\S): the white space up to the end of the piece, or all of it but the last character; 6) \s+: a single one before something else
    let ws = run(i, &char::is_whitespace);
    if ws > i {
        return Some(if ws < n && ws - 1 > i { ws - 1 } else { ws });
    }
    None
}

/// The matches of the third expression inside `c[a..b]` and the stretches between them, in order.
fn split3(c: &[char], a: usize, b: usize, out: &mut Vec<(usize, usize)>) {
    let seg = &c[a..b];
    let (mut p, mut gap) = (0, 0);
    while p < seg.len() {
        match match3(seg, p) {
            Some(e) => {
                if p > gap {
                    out.push((a + gap, a + p));
                }
                out.push((a + p, a + e));
                p = e;
                gap = e;
            }
            None => p += 1,
        }
    }
    if seg.len() > gap {
        out.push((a + gap, a + seg.len()));
    }
}

/// The pieces `(start, end)` of the `spark2_5` pre-tokenizer of llama.cpp b13683: four expressions applied in cascade, each inside the pieces the
/// ones before left (so a lookahead never sees past its piece): `\p{N}{1,3}` (digits in groups of three from the left), the CJK runs, the third
/// expression (`match3`), and `\p{N}` (every digit alone). The last pass undoes the groups of the first; both are kept as the source has them.
pub(crate) fn pieces(c: &[char]) -> Vec<(usize, usize)> {
    let n = c.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if is_number(c[i]) {
            // pass 1: up to three digits; pass 4: each of them alone (the passes between leave a piece of digits whole: nothing of the third
            // expression starts at a digit that is followed by a digit or by the end of the piece)
            let mut k = i + 1;
            while k < n && k - i < 3 && is_number(c[k]) {
                k += 1;
            }
            if plant(13) {
                out.push((i, k));
            } else {
                out.extend((i..k).map(|d| (d, d + 1)));
            }
            i = k;
            continue;
        }
        // a stretch without digits: its CJK runs and what lies between them, each through the third expression
        let mut end = i + 1;
        while end < n && !is_number(c[end]) {
            end += 1;
        }
        let mut a = i;
        while a < end {
            let cjk = is_cjk(c[a]);
            let mut b = a + 1;
            while b < end && is_cjk(c[b]) == cjk {
                b += 1;
            }
            split3(c, a, b, &mut out);
            a = b;
        }
        i = end;
    }
    out
}
