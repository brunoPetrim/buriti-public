//! The tiny model: its configuration, where every tensor lives in ONE flat parameter vector, the forward of a whole sequence with
//! its tape, the backward, and the gradient of a batch.
//!
//! The layer order is the engine's (`forward_batch_ds2`, `src/native/deepseek2/ds2.rs:428-493`):
//! `x += attn(rmsnorm(x, attn_norm))`, `x += ffn(rmsnorm(x, ffn_norm))`, the first `n_dense` layers with a plain SwiGLU and the others
//! with the MoE; then `output_norm` and the output matrix (its own, or the embedding when `tied`).
//!
//! Every tensor has the name and the shape that the loader of the family reads (`load_arch`, `src/native/deepseek2/ds2.rs:156-266`),
//! so the export of a later round is a loop over `Layout::slots`.

use rayon::prelude::*;

use super::blocks::{cross_entropy, linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd, swiglu_bwd, swiglu_fwd, SwigluTape, IGNORE};
use super::mla::{mla_bwd, mla_fwd, AttnIx, MlaShape, MlaTape, QIx};
use super::moe::{moe_bwd, moe_fwd, MoeIx, MoeShape, MoeTape};
use super::{tt_plant, Real, Rng, Span};
use crate::native::gguf::Value;

// ---------------------------------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------------------------------

/// The shape of a model. The names follow the GGUF keys of `deepseek2`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TinyConfig {
    pub n_vocab: usize,
    /// longest sequence (the rotary table is built for these positions)
    pub n_ctx: usize,
    pub n_layer: usize,
    /// `leading_dense_block_count`: the first layers have a plain SwiGLU, the others the MoE
    pub n_dense: usize,
    pub n_embd: usize,
    pub n_head: usize,
    /// dimensions of a head's query and key without rotation, and with it (`rope.dimension_count`)
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    /// `attention.kv_lora_rank`: the width of the latent
    pub kv_rank: usize,
    /// `attention.q_lora_rank`; 0 = one plain `attn_q`
    pub q_rank: usize,
    /// `feed_forward_length` of the dense layers
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_shared: usize,
    /// `expert_feed_forward_length`; the shared expert is `n_ff_exp * n_shared` wide
    pub n_ff_exp: usize,
    /// `expert_weights_norm`
    pub moe_norm: bool,
    /// `expert_weights_scale`
    pub moe_scale: f32,
    /// the output matrix is the embedding (the file then has no `output.weight`)
    pub tied: bool,
    pub eps: f32,
    pub rope_base: f32,
}

impl TinyConfig {
    /// The example size of the roadmap: 4 layers (the first one dense), hidden 64, 4 heads, a low-rank query, 4 routed experts and 1
    /// shared, 2 used; a byte vocabulary with the two text marks. About 300 thousand parameters. The engine can load it (`engine_loadable`).
    pub(crate) fn tiny() -> TinyConfig {
        TinyConfig {
            n_vocab: 258,
            n_ctx: 64,
            n_layer: 4,
            n_dense: 1,
            n_embd: 64,
            n_head: 4,
            qk_nope: 8,
            qk_rope: 8,
            v_head: 16,
            kv_rank: 16,
            q_rank: 32,
            n_ff: 128,
            n_expert: 4,
            n_expert_used: 2,
            n_shared: 1,
            n_ff_exp: 64,
            moe_norm: false,
            moe_scale: 1.0,
            tied: true,
            eps: 1e-6,
            rope_base: 10000.0,
        }
    }

    pub(crate) fn q_head(&self) -> usize {
        self.qk_nope + self.qk_rope
    }

    /// What the trainer itself needs.
    pub(crate) fn check(&self) -> Result<(), String> {
        let bad = |what: &str| Err(format!("the tiny model configuration is not valid ({what})"));
        if self.n_vocab < 2 || self.n_ctx == 0 || self.n_layer == 0 || self.n_embd == 0 {
            return bad("sizes");
        }
        if self.n_head == 0 || self.qk_nope == 0 || self.qk_rope < 2 || self.qk_rope % 2 != 0 || self.v_head == 0 || self.kv_rank == 0 {
            return bad("attention");
        }
        if self.n_dense > self.n_layer || (self.n_dense > 0 && self.n_ff == 0) {
            return bad("dense layers");
        }
        if self.n_dense < self.n_layer && (self.n_expert == 0 || self.n_expert_used == 0 || self.n_expert_used > self.n_expert || self.n_shared == 0 || self.n_ff_exp == 0) {
            return bad("experts");
        }
        if !(self.moe_scale.is_finite() && self.moe_scale != 0.0 && self.eps.is_finite() && self.eps > 0.0 && self.rope_base.is_finite() && self.rope_base > 1.0) {
            return bad("numbers");
        }
        Ok(())
    }

    /// What the engine's loader asks on top of `check` (`src/native/deepseek2/ds2.rs:110` and `:123`): a model that fails here trains,
    /// but its GGUF would be refused by the own engine.
    pub(crate) fn engine_loadable(&self) -> Result<(), String> {
        self.check()?;
        if self.n_head > 512 || self.kv_rank % 8 != 0 || self.kv_rank > 4096 || self.v_head % 8 != 0 || self.qk_nope % 8 != 0 {
            return Err("the engine needs kv_rank, v_head and qk_nope to be multiples of 8 (and at most 512 heads)".to_string());
        }
        if self.n_dense < self.n_layer && (self.n_expert > 4096 || self.n_shared > 64) {
            return Err("the engine reads at most 4096 experts and 64 shared experts".to_string());
        }
        Ok(())
    }

    /// The hyperparameter keys of a `deepseek2` GGUF for this shape, as the loader of the own engine reads them
    /// (`src/native/deepseek2/ds2.rs:92-151`). No YaRN key: a file without `rope.scaling.type = yarn` gets the plain RoPE and the scale
    /// `1 / sqrt(key_length)` (`yarn_for_deepseek`, `src/native/mla.rs:221`), which is what the trainer computes. The tokenizer keys and
    /// `general.name` are the export's (DS-8d); what llama.cpp asks on top of these keys was NOT checked here.
    pub(crate) fn gguf_hparams(&self) -> Vec<(String, Value)> {
        let u = |k: &str, v: usize| (format!("deepseek2.{k}"), Value::U(v as u64));
        let mut m = vec![
            ("general.architecture".to_string(), Value::S("deepseek2".into())),
            u("block_count", self.n_layer),
            u("context_length", self.n_ctx),
            u("embedding_length", self.n_embd),
            u("feed_forward_length", self.n_ff),
            u("attention.head_count", self.n_head),
            u("attention.head_count_kv", self.n_head),
            u("attention.key_length", self.q_head()),
            u("attention.value_length", self.v_head),
            u("attention.kv_lora_rank", self.kv_rank),
            u("leading_dense_block_count", self.n_dense),
            u("rope.dimension_count", self.qk_rope),
            ("deepseek2.attention.layer_norm_rms_epsilon".to_string(), Value::F(self.eps as f64)),
            ("deepseek2.rope.freq_base".to_string(), Value::F(self.rope_base as f64)),
        ];
        if self.q_rank > 0 {
            m.push(u("attention.q_lora_rank", self.q_rank));
        }
        if self.n_dense < self.n_layer {
            m.push(u("expert_feed_forward_length", self.n_ff_exp));
            m.push(u("expert_count", self.n_expert));
            m.push(u("expert_used_count", self.n_expert_used));
            m.push(u("expert_shared_count", self.n_shared));
            m.push(("deepseek2.expert_weights_scale".to_string(), Value::F(self.moe_scale as f64)));
            if self.moe_norm {
                m.push(("deepseek2.expert_weights_norm".to_string(), Value::B(true)));
            }
        }
        m
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Layout: every tensor in one flat vector
// ---------------------------------------------------------------------------------------------------------------------

/// How a tensor starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Init {
    /// a norm weight: 1
    One,
    /// an embedding (and an output matrix of its own): uniform with a standard deviation of 0.02
    Embed,
    /// uniform in `[-a, a)`
    Uniform(f32),
}

/// One tensor of the model.
#[derive(Clone, Debug)]
pub(crate) struct Slot {
    /// the GGUF tensor name
    pub name: String,
    /// the GGUF shape (columns first)
    pub dims: Vec<usize>,
    pub span: Span,
    /// weight decay applies (matrices; not norms, not the embedding)
    pub decay: bool,
    pub init: Init,
}

/// The feed-forward of a layer.
#[derive(Clone, Debug)]
pub(crate) enum FfnIx {
    /// `ffn_gate`, `ffn_up` (`n_ff` rows of `n_embd`), `ffn_down` (`n_embd` rows of `n_ff`)
    Dense { gate: Span, up: Span, down: Span },
    Moe(MoeIx),
}

#[derive(Clone, Debug)]
pub(crate) struct LayerIx {
    pub attn_norm: Span,
    pub attn: AttnIx,
    pub ffn_norm: Span,
    pub ffn: FfnIx,
}

#[derive(Clone, Debug)]
pub(crate) struct Layout {
    /// every tensor, in the order of the flat vector
    pub slots: Vec<Slot>,
    /// `token_embd`: `n_vocab` rows of `n_embd`
    pub embd: Span,
    /// `output.weight` when the model is not tied
    pub output: Option<Span>,
    pub out_norm: Span,
    pub layers: Vec<LayerIx>,
    pub n_params: usize,
}

impl Layout {
    pub(crate) fn new(c: &TinyConfig) -> Layout {
        let mut slots: Vec<Slot> = Vec::new();
        let mut off = 0usize;
        let mut add = |name: String, dims: &[usize], decay: bool, init: Init| -> Span {
            let cols = dims[0];
            let rows: usize = dims[1..].iter().product();
            let span = Span { off, rows, cols };
            off += rows * cols;
            slots.push(Slot { name, dims: dims.to_vec(), span, decay, init });
            span
        };
        let lin = |fan_in: usize| Init::Uniform(1.0 / (fan_in as f32).sqrt());
        // the matrices that write into the residual stream start small, a quarter of the usual range divided by sqrt(2 * layers): a new
        // model is then close to "embedding in, embedding out" and the token's own embedding (standard deviation 0.02) is not drowned
        // by the first attention. A choice by reasoning, like the whole initialisation: no alternative was measured.
        let res = 0.25 / ((2 * c.n_layer) as f32).sqrt();
        let out = |fan_in: usize| Init::Uniform(res / (fan_in as f32).sqrt());
        let (e, nh, qh, vh, rank) = (c.n_embd, c.n_head, c.q_head(), c.v_head, c.kv_rank);

        let embd = add("token_embd.weight".to_string(), &[e, c.n_vocab], false, Init::Embed);
        let output = if c.tied { None } else { Some(add("output.weight".to_string(), &[e, c.n_vocab], true, Init::Embed)) };
        let out_norm = add("output_norm.weight".to_string(), &[e], false, Init::One);
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in 0..c.n_layer {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let attn_norm = add(n("attn_norm"), &[e], false, Init::One);
            let q = if c.q_rank > 0 {
                let a = add(n("attn_q_a"), &[e, c.q_rank], true, lin(e));
                let norm = add(n("attn_q_a_norm"), &[c.q_rank], false, Init::One);
                let b = add(n("attn_q_b"), &[c.q_rank, nh * qh], true, lin(c.q_rank));
                QIx::Lora { a, norm, b }
            } else {
                QIx::Plain(add(n("attn_q"), &[e, nh * qh], true, lin(e)))
            };
            let kv_a = add(n("attn_kv_a_mqa"), &[e, rank + c.qk_rope], true, lin(e));
            let kv_norm = add(n("attn_kv_a_norm"), &[rank], false, Init::One);
            let k_b = add(n("attn_k_b"), &[c.qk_nope, rank, nh], true, lin(rank));
            let v_b = add(n("attn_v_b"), &[rank, vh, nh], true, lin(rank));
            let wo = add(n("attn_output"), &[nh * vh, e], true, out(nh * vh));
            let ffn_norm = add(n("ffn_norm"), &[e], false, Init::One);
            let ffn = if l < c.n_dense {
                let gate = add(n("ffn_gate"), &[e, c.n_ff], true, lin(e));
                let up = add(n("ffn_up"), &[e, c.n_ff], true, lin(e));
                let down = add(n("ffn_down"), &[c.n_ff, e], true, out(c.n_ff));
                FfnIx::Dense { gate, up, down }
            } else {
                let (nf, ne, nfs) = (c.n_ff_exp, c.n_expert, c.n_ff_exp * c.n_shared);
                let gate_inp = add(n("ffn_gate_inp"), &[e, ne], true, lin(e));
                let gate = add(n("ffn_gate_exps"), &[e, nf, ne], true, lin(e));
                let up = add(n("ffn_up_exps"), &[e, nf, ne], true, lin(e));
                let down = add(n("ffn_down_exps"), &[nf, e, ne], true, out(nf));
                let sh_gate = add(n("ffn_gate_shexp"), &[e, nfs], true, lin(e));
                let sh_up = add(n("ffn_up_shexp"), &[e, nfs], true, lin(e));
                let sh_down = add(n("ffn_down_shexp"), &[nfs, e], true, out(nfs));
                FfnIx::Moe(MoeIx { gate_inp, gate, up, down, sh_gate, sh_up, sh_down })
            };
            layers.push(LayerIx { attn_norm, attn: AttnIx { q, kv_a, kv_norm, k_b, v_b, wo }, ffn_norm, ffn });
        }
        Layout { slots, embd, output, out_norm, layers, n_params: off }
    }

    /// The tensor called `name`.
    pub(crate) fn slot(&self, name: &str) -> Option<&Slot> {
        self.slots.iter().find(|s| s.name == name)
    }
}

/// The `(sin, cos)` of every rotary pair at the positions `0..n_ctx` and the softmax scale, from the SAME generator the engine uses
/// for a `deepseek2` file without YaRN (`src/native/deepseek2/ds2.rs:152` calls `yarn_for_deepseek`, `src/native/mla.rs:221`; the table
/// is `Yarn::cos_sin`, `src/native/gptoss/yarn.rs:55`, read into `(sin, cos)` pairs as `ds2.rs:418-424` does).
fn rope_table(c: &TinyConfig) -> (Vec<(f32, f32)>, f32) {
    let (yarn, scale) = crate::native::mla::yarn_for_deepseek(c.qk_rope, c.rope_base, 1.0, c.n_ctx, 32.0, 1.0, 0.0, 1.0, false, c.q_head());
    let half = c.qk_rope / 2;
    let mut cs = Vec::with_capacity(c.n_ctx * half);
    for pos in 0..c.n_ctx {
        let (cos, sin) = yarn.cos_sin(pos);
        for j in 0..half {
            cs.push((sin[j], cos[j]));
        }
    }
    (cs, scale)
}

// ---------------------------------------------------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------------------------------------------------

/// One training example: the tokens that go in and, for each of them, the token that must come next (`IGNORE` = not counted).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Example {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
}

impl Example {
    /// The usual language-model example of a sequence of `n` tokens: the first `n - 1` go in, each one must predict the next.
    pub(crate) fn next_token(seq: &[u32]) -> Example {
        assert!(seq.len() >= 2, "tinytrain: a sequence needs at least two tokens");
        Example { tokens: seq[..seq.len() - 1].to_vec(), targets: seq[1..].to_vec() }
    }
    /// Targets that count.
    pub(crate) fn counted(&self) -> usize {
        self.targets.iter().filter(|&&t| t != IGNORE).count()
    }
}

pub(crate) struct TinyModel<T> {
    pub cfg: TinyConfig,
    pub lay: Layout,
    /// every parameter, in the order of `lay.slots`
    pub p: Vec<T>,
    /// `(sin, cos)` of the rotary pairs, `[position][pair]`
    pub(crate) cs: Vec<(T, T)>,
    /// the softmax scale of the attention
    pub(crate) scale: T,
    pub(crate) eps: T,
    pub(crate) moe_scale: T,
}

enum FfnTape<T> {
    Dense(SwigluTape<T>),
    Moe(MoeTape<T>),
}

struct LayerTape<T> {
    x_in: Vec<T>,
    xn1: Vec<T>,
    rstd1: Vec<T>,
    mla: MlaTape<T>,
    x_mid: Vec<T>,
    xn2: Vec<T>,
    rstd2: Vec<T>,
    ffn: FfnTape<T>,
}

/// Everything the backward needs from one forward, and the logits of every position.
pub(crate) struct Tape<T> {
    layers: Vec<LayerTape<T>>,
    x_out: Vec<T>,
    hn: Vec<T>,
    rstd_out: Vec<T>,
    /// `[position][n_vocab]`
    pub logits: Vec<T>,
}

impl<T> Tape<T> {
    /// Per MoE layer (in layer order): for every token, the experts the router chose. For the expert-load view of a later round.
    pub(crate) fn routed(&self) -> Vec<Vec<Vec<usize>>> {
        self.layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnTape::Moe(m) => Some(m.picks.iter().map(|pk| pk.iter().map(|x| x.0).collect::<Vec<usize>>()).collect::<Vec<Vec<usize>>>()),
                FfnTape::Dense(_) => None,
            })
            .collect()
    }
}

impl<T: Real> Tape<T> {
    /// For every token: how clear its router decisions were. The smallest difference, over the MoE layers, between the weakest chosen
    /// router probability and the strongest one that was not chosen (infinite when every expert is used). A token with a tiny gap is one
    /// where another arithmetic (f32 against f64, the engine's f16 cache) may choose other experts.
    pub(crate) fn router_gaps(&self) -> Vec<f64> {
        let t = self.rstd_out.len();
        let mut gaps = vec![f64::INFINITY; t];
        for l in &self.layers {
            if let FfnTape::Moe(m) = &l.ffn {
                let ne = m.probs.len() / t.max(1);
                for (i, gap) in gaps.iter_mut().enumerate() {
                    let pr = &m.probs[i * ne..(i + 1) * ne];
                    let (mut weakest_in, mut strongest_out) = (f64::INFINITY, f64::NEG_INFINITY);
                    for (e, p) in pr.iter().enumerate() {
                        let p = p.to_f64();
                        if m.picks[i].iter().any(|pk| pk.0 == e) {
                            weakest_in = weakest_in.min(p);
                        } else {
                            strongest_out = strongest_out.max(p);
                        }
                    }
                    *gap = gap.min(weakest_in - strongest_out);
                }
            }
        }
        gaps
    }
}

impl TinyModel<f32> {
    /// A new model with random weights from `seed` (`Init` of every tensor).
    pub(crate) fn init(cfg: TinyConfig, seed: u64) -> Result<TinyModel<f32>, String> {
        cfg.check()?;
        let lay = Layout::new(&cfg);
        let mut p = vec![0f32; lay.n_params];
        let mut rng = Rng::new(seed);
        for s in &lay.slots {
            let dst = &mut p[s.span.r()];
            match s.init {
                Init::One => dst.fill(1.0),
                Init::Embed => {
                    let a = 0.02 * 3f32.sqrt();
                    for x in dst.iter_mut() {
                        *x = a * rng.f();
                    }
                }
                Init::Uniform(a) => {
                    for x in dst.iter_mut() {
                        *x = a * rng.f();
                    }
                }
            }
        }
        TinyModel::from_params(cfg, p)
    }
}

impl<T: Real> TinyModel<T> {
    /// A model from its flat parameter vector (a checkpoint, the f64 twin of the tests).
    pub(crate) fn from_params(cfg: TinyConfig, p: Vec<T>) -> Result<TinyModel<T>, String> {
        cfg.check()?;
        let lay = Layout::new(&cfg);
        if p.len() != lay.n_params {
            return Err(format!("the model has {} parameters, {} were given", lay.n_params, p.len()));
        }
        let (cs32, scale32) = rope_table(&cfg);
        let scale32 = if tt_plant(32) { 1.0 / (cfg.qk_nope as f32).sqrt() } else { scale32 };
        let cs: Vec<(T, T)> = cs32.iter().map(|&(s, c)| (T::from_f32(s), T::from_f32(c))).collect();
        let (scale, eps, moe_scale) = (T::from_f32(scale32), T::from_f32(cfg.eps), T::from_f32(cfg.moe_scale));
        Ok(TinyModel { cfg, lay, p, cs, scale, eps, moe_scale })
    }

    /// The same model in another float type.
    pub(crate) fn cast<U: Real>(&self) -> TinyModel<U> {
        let p: Vec<U> = self.p.iter().map(|x| U::from_f64(x.to_f64())).collect();
        TinyModel::from_params(self.cfg.clone(), p).expect("the configuration was already checked")
    }

    pub(crate) fn mla_shape(&self) -> MlaShape {
        let c = &self.cfg;
        MlaShape { e: c.n_embd, nh: c.n_head, nope: c.qk_nope, rope: c.qk_rope, vh: c.v_head, rank: c.kv_rank }
    }

    pub(crate) fn moe_shape(&self) -> MoeShape {
        let c = &self.cfg;
        MoeShape { e: c.n_embd, ne: c.n_expert, k: c.n_expert_used, nf: c.n_ff_exp, nfs: c.n_ff_exp * c.n_shared, norm: c.moe_norm }
    }

    /// The values of the tensor called `name`.
    pub(crate) fn tensor(&self, name: &str) -> Option<&[T]> {
        self.lay.slot(name).map(|s| &self.p[s.span.r()])
    }

    /// The forward of one sequence at positions `0..tokens.len()`: the logits of every position and the tape of the backward.
    pub(crate) fn forward(&self, tokens: &[u32]) -> Tape<T> {
        let c = &self.cfg;
        let (e, t) = (c.n_embd, tokens.len());
        assert!(t >= 1 && t <= c.n_ctx && tokens.iter().all(|&k| (k as usize) < c.n_vocab), "tinytrain: the sequence is too long or a token is outside the vocabulary");
        let p = &self.p[..];
        let cs = &self.cs[..t * (c.qk_rope / 2)];
        let (sh, ms) = (self.mla_shape(), self.moe_shape());

        let embd = &p[self.lay.embd.r()];
        let mut x = vec![T::ZERO; t * e];
        for (i, &tok) in tokens.iter().enumerate() {
            let at = tok as usize * e;
            x[i * e..(i + 1) * e].copy_from_slice(&embd[at..at + e]);
        }
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in &self.lay.layers {
            let mut xn1 = vec![T::ZERO; t * e];
            let mut rstd1 = vec![T::ZERO; t];
            rmsnorm_fwd(&x, &p[l.attn_norm.r()], self.eps, &mut xn1, &mut rstd1);
            let mut y = vec![T::ZERO; t * e];
            let mla = mla_fwd(&sh, &l.attn, p, &xn1, cs, self.scale, self.eps, &mut y);
            let mut x_mid = x.clone();
            for (a, b) in x_mid.iter_mut().zip(&y) {
                *a += *b;
            }
            let mut xn2 = vec![T::ZERO; t * e];
            let mut rstd2 = vec![T::ZERO; t];
            rmsnorm_fwd(&x_mid, &p[l.ffn_norm.r()], self.eps, &mut xn2, &mut rstd2);
            let ffn = match &l.ffn {
                FfnIx::Dense { gate, up, down } => FfnTape::Dense(swiglu_fwd(&p[gate.r()], &p[up.r()], &p[down.r()], gate.rows, e, &xn2, &mut y)),
                FfnIx::Moe(ix) => FfnTape::Moe(moe_fwd(&ms, ix, p, self.moe_scale, &xn2, &mut y)),
            };
            let mut x_next = x_mid.clone();
            for (a, b) in x_next.iter_mut().zip(&y) {
                *a += *b;
            }
            layers.push(LayerTape { x_in: x, xn1, rstd1, mla, x_mid, xn2, rstd2, ffn });
            x = x_next;
        }
        let mut hn = vec![T::ZERO; t * e];
        let mut rstd_out = vec![T::ZERO; t];
        rmsnorm_fwd(&x, &p[self.lay.out_norm.r()], self.eps, &mut hn, &mut rstd_out);
        let head = self.lay.output.unwrap_or(self.lay.embd);
        let mut logits = vec![T::ZERO; t * c.n_vocab];
        linear_fwd(&p[head.r()], c.n_vocab, e, &hn, &mut logits);
        Tape { layers, x_out: x, hn, rstd_out, logits }
    }

    /// The backward of `forward`: `dlogits` (`[position][n_vocab]`) is the gradient of the logits; the gradient of every parameter is
    /// ADDED to `g` (same layout as `p`).
    pub(crate) fn backward(&self, tokens: &[u32], tp: &Tape<T>, dlogits: &[T], g: &mut [T]) {
        let c = &self.cfg;
        let (e, t) = (c.n_embd, tokens.len());
        let p = &self.p[..];
        assert!(g.len() == p.len() && dlogits.len() == t * c.n_vocab && tp.layers.len() == self.lay.layers.len() && tp.hn.len() == t * e, "tinytrain: the tape or the gradient does not belong to this sequence");
        let cs = &self.cs[..t * (c.qk_rope / 2)];
        let (sh, ms) = (self.mla_shape(), self.moe_shape());

        // the output matrix; a tied model adds this gradient to the embedding's
        let head = self.lay.output.unwrap_or(self.lay.embd);
        let mut dhn = vec![T::ZERO; t * e];
        if c.tied && tt_plant(18) {
            let mut lost = vec![T::ZERO; head.len()];
            linear_bwd(&p[head.r()], c.n_vocab, e, &tp.hn, dlogits, &mut lost, Some(&mut dhn));
        } else {
            linear_bwd(&p[head.r()], c.n_vocab, e, &tp.hn, dlogits, &mut g[head.r()], Some(&mut dhn));
        }
        let mut dx = vec![T::ZERO; t * e];
        rmsnorm_bwd(&tp.x_out, &p[self.lay.out_norm.r()], &tp.rstd_out, &dhn, &mut g[self.lay.out_norm.r()], &mut dx);

        // `dx` is the gradient of the residual stream; each branch adds its part to it
        for (l, lt) in self.lay.layers.iter().zip(&tp.layers).rev() {
            let mut dxn2 = vec![T::ZERO; t * e];
            match (&l.ffn, &lt.ffn) {
                (FfnIx::Dense { gate, up, down }, FfnTape::Dense(st)) => swiglu_bwd(&p[gate.r()], &p[up.r()], &p[down.r()], gate.rows, e, &lt.xn2, st, &dx, g, gate.off, up.off, down.off, &mut dxn2),
                (FfnIx::Moe(ix), FfnTape::Moe(mt)) => moe_bwd(&ms, ix, p, self.moe_scale, &lt.xn2, mt, &dx, g, &mut dxn2),
                _ => panic!("tinytrain: the tape does not belong to this model"),
            }
            rmsnorm_bwd(&lt.x_mid, &p[l.ffn_norm.r()], &lt.rstd2, &dxn2, &mut g[l.ffn_norm.r()], &mut dx);
            let mut dxn1 = vec![T::ZERO; t * e];
            mla_bwd(&sh, &l.attn, p, &lt.xn1, cs, self.scale, &lt.mla, &dx, g, &mut dxn1);
            rmsnorm_bwd(&lt.x_in, &p[l.attn_norm.r()], &lt.rstd1, &dxn1, &mut g[l.attn_norm.r()], &mut dx);
        }

        // the embedding lookup
        if !tt_plant(19) {
            let off = self.lay.embd.off;
            for (i, &tok) in tokens.iter().enumerate() {
                let row = off + tok as usize * e;
                for (a, b) in g[row..row + e].iter_mut().zip(&dx[i * e..(i + 1) * e]) {
                    *a += *b;
                }
            }
        }
    }

    /// The weighted loss of one example (`cross_entropy` with the weight `w` per counted target); with `g` its gradient is ADDED to `g`.
    pub(crate) fn loss_grad(&self, ex: &Example, w: T, g: Option<&mut [T]>) -> f64 {
        assert!(ex.tokens.len() == ex.targets.len(), "tinytrain: an example needs one target per token");
        let tp = self.forward(&ex.tokens);
        match g {
            None => cross_entropy(&tp.logits, self.cfg.n_vocab, &ex.targets, w, None),
            Some(g) => {
                let mut dl = vec![T::ZERO; tp.logits.len()];
                let loss = cross_entropy(&tp.logits, self.cfg.n_vocab, &ex.targets, w, Some(&mut dl));
                self.backward(&ex.tokens, &tp, &dl, g);
                loss
            }
        }
    }

    /// Mean loss per counted target of a set of examples (no gradient): the number a validation step reports.
    pub(crate) fn mean_loss(&self, batch: &[Example]) -> f64 {
        let n = count_targets(batch);
        if n == 0 {
            return 0.0;
        }
        let w = T::from_f64(1.0 / n as f64);
        batch.iter().map(|ex| self.loss_grad(ex, w, None)).sum()
    }
}

/// Targets of a batch that count in the loss.
pub(crate) fn count_targets(batch: &[Example]) -> usize {
    batch.iter().map(Example::counted).sum()
}

/// What stops a batch before any arithmetic: a plain English message for the job that feeds the trainer.
pub(crate) fn check_batch(c: &TinyConfig, batch: &[Example]) -> Result<(), String> {
    if batch.is_empty() {
        return Err("the batch is empty".to_string());
    }
    for (i, ex) in batch.iter().enumerate() {
        if ex.tokens.is_empty() || ex.tokens.len() > c.n_ctx {
            return Err(format!("example {i} has {} tokens, the model reads 1 to {}", ex.tokens.len(), c.n_ctx));
        }
        if ex.tokens.len() != ex.targets.len() {
            return Err(format!("example {i} has {} tokens and {} targets", ex.tokens.len(), ex.targets.len()));
        }
        if ex.tokens.iter().any(|&t| t as usize >= c.n_vocab) || ex.targets.iter().any(|&t| t != IGNORE && t as usize >= c.n_vocab) {
            return Err(format!("example {i} has a token outside the vocabulary of {}", c.n_vocab));
        }
    }
    if count_targets(batch) == 0 {
        return Err("no target of the batch counts in the loss".to_string());
    }
    Ok(())
}

/// The mean loss per counted target of a batch and its gradient, f32.
///
/// The batch is cut into `slots` gradient slots (example `i` goes to slot `i % slots`); a slot computes its examples one after the
/// other into its own gradient vector; the slots are then summed in order. With `par` the slots run on the rayon pool. The result has
/// the same bits with `par` or without, and for any number of threads; it changes only with `slots` (a setting of the run).
/// Returns `(loss, gradient, counted targets)`. Call `check_batch` first: a bad example panics here.
pub(crate) fn batch_grad(m: &TinyModel<f32>, batch: &[Example], slots: usize, par: bool) -> (f64, Vec<f32>, usize) {
    let n = count_targets(batch);
    let np = m.p.len();
    if n == 0 {
        return (0.0, vec![0.0; np], 0);
    }
    let w = 1.0f32 / n as f32;
    let s = slots.max(1).min(batch.len());
    let run = |j: usize| -> (f64, Vec<f32>) {
        let mut g = vec![0f32; np];
        let mut loss = 0f64;
        let mut i = j;
        while i < batch.len() {
            loss += m.loss_grad(&batch[i], w, Some(&mut g));
            i += s;
        }
        (loss, g)
    };
    let parts: Vec<(f64, Vec<f32>)> = if par { (0..s).into_par_iter().map(run).collect() } else { (0..s).map(run).collect() };
    let mut it = parts.into_iter();
    let (mut loss, mut g) = it.next().expect("at least one slot");
    for (l, gj) in it {
        loss += l;
        for (a, b) in g.iter_mut().zip(&gj) {
            *a += *b;
        }
    }
    (loss, g, n)
}
