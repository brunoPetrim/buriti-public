//! The JOINT SCHEMA HEAD of the Clef decision models (Cloudflare Clef, Clef-Flash, Clef 2).
//!
//! A port of `JointSchemaHead` in `joint_schema_model.py` of `Cloudflare/clef-flash` (read as text; the Clef 2 copy has the
//! same head, only the backbone loading differs). The backbone is the Qwen3.5 engine that already exists; this file is
//! everything after it:
//!
//! 1. `nh = LayerNorm(hidden)` for every position (`decision.hidden_norm`); `memory = nh @ proj_memory` (T x width);
//!    `global = nh[last]`; the question vector and the option context vectors are MEANS of `nh` over their token spans;
//!    the "lexical" vector of an option is the mean of the OUTPUT-EMBEDDING rows (`output.weight`) of its tokens.
//! 2. every option becomes a query `proj_option_context(ctx) + proj_option_lexical(lex) + proj_option_question(question)`;
//!    the queries of ALL questions go together through the evidence-routing layers (`dec.blk.0..R`): pre-norm
//!    cross-attention to `memory` (the memory goes through its own LayerNorm) and a GELU feed-forward. There is no
//!    self-attention between options.
//! 3. per question: the field starts as `proj_question(question) + LayerNorm(sum_o softmax_o(option . field / sqrt(width))
//!    option) + proj_global(global) + type_embedding(kind)`; the fields of ALL questions go through the decoder layers
//!    (`dec.blk.R..R+L`, the PyTorch `TransformerDecoderLayer` with `norm_first`: self-attention over the fields,
//!    cross-attention to the RAW `memory`, GELU feed-forward) and a final LayerNorm. The fields attend to each other, so a
//!    question's answer depends on the other questions of the request.
//! 4. one logit per option: `prior + sigmoid(gate) * (joint_scale * cos(field, option) + residual)`, with
//!    `prior = prior_scale * cos(lexical, question + global)`, `residual = MLP([f, o, f*o, |f-o|])`,
//!    `prior_scale = exp(min(raw, ln 100))`, `joint_scale` likewise. A softmax per question gives the probabilities.
//!
//! Everything is f32 (the head is small: T x width), the weights stay in the file's own type (Q8_0, F32, BF16 ...) and
//! are decoded row by row. Planted defects (tests only, `BURITI_PLANT_A40_CLEF=<n>`): see `super::plant`.

use super::plant;
use super::types::{Encoded, QKind, QuestionScores, Span};
use crate::native::gguf::{Dtype, Gguf, Value};
use crate::native::quant::dequant_row;
use rayon::prelude::*;

/// PyTorch `LayerNorm` default.
const LN_EPS: f32 = 1e-5;
/// `ln(100)`: the clamp of the two learned log-scales.
const LN_100: f32 = 4.605_170_2;
/// `functional.normalize` default.
const NORM_EPS: f32 = 1e-12;
/// `functional.cosine_similarity` default.
const COS_EPS: f32 = 1e-8;

/// Order of the three scalars of `decision.scales`: the Python registers `prior_logit_scale`, `joint_logit_scale`,
/// `residual_gate` in this order. NOT confirmed against the converter of llama.cpp (see the report of this lot).
const SCALE_PRIOR: usize = 0;
const SCALE_JOINT: usize = 1;
const SCALE_GATE: usize = 2;

fn ln_eps() -> f32 {
    if plant(1) {
        1e-2
    } else {
        LN_EPS
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    let (mut ca, mut cb) = (a.chunks_exact(8), b.chunks_exact(8));
    for (x, y) in (&mut ca).zip(&mut cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

/// `0.5 x (1 + erf(x / sqrt 2))` with `erfc` from Abramowitz and Stegun 7.1.26 (error below 1.5e-7): PyTorch's exact GELU.
#[inline]
fn gelu_erf(x: f32) -> f32 {
    let a = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t * (0.254_829_6 + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let erfc = poly * (-a * a).exp();
    if x >= 0.0 {
        x * (1.0 - 0.5 * erfc)
    } else {
        0.5 * x * erfc
    }
}

fn act(x: f32) -> f32 {
    if plant(14) {
        x.max(0.0)
    } else {
        gelu_erf(x)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn add_in_place(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// A weight matrix kept in the type of the file: `rows` outputs of `cols` inputs, each row decoded when used.
struct Mat {
    dtype: Dtype,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    data: Vec<u8>,
}

impl Mat {
    /// `rows` x `cols` from the tensor `name` (GGUF dims `[cols, rows]`; a vector of `cols` values is read as one row).
    fn load(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
        let info = g.tensors.get(name).ok_or_else(|| format!("the Clef head needs the tensor {name} and the file does not have it"))?;
        let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("tensor {name}: quantization type {} is not supported by the own engine yet", info.ggml_type))?;
        let shape_ok = if rows == 1 { info.dims.as_slice() == [cols] || info.dims.as_slice() == [cols, 1] } else { info.dims.as_slice() == [cols, rows] };
        if !shape_ok {
            return Err(format!("tensor {name} has the shape {:?}, the Clef head expects [{cols}, {rows}]", info.dims));
        }
        let (be, bb) = dtype.block();
        if cols == 0 || rows == 0 || cols % be != 0 {
            return Err(format!("tensor {name}: {cols} columns do not fill whole blocks of {be}"));
        }
        let row_bytes = cols / be * bb;
        let end = rows.checked_mul(row_bytes).and_then(|n| n.checked_add(info.offset)).filter(|&e| e <= g.mmap.len());
        let end = end.ok_or_else(|| format!("tensor {name} goes past the end of the file"))?;
        Ok(Mat { dtype, rows, cols, row_bytes, data: g.mmap[info.offset..end].to_vec() })
    }

    fn row_into(&self, r: usize, out: &mut [f32]) {
        dequant_row(self.dtype, &self.data[r * self.row_bytes..(r + 1) * self.row_bytes], out);
    }

    fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.row_into(r, &mut v[r * self.cols..(r + 1) * self.cols]);
        }
        v
    }

    /// `x` = `n` rows of `cols` values; the result is `n` rows of `rows` values (no bias).
    fn apply(&self, x: &[f32], n: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), n * self.cols);
        if n == 0 {
            return Vec::new();
        }
        let cols = self.cols;
        // one weight row against every input row, so each row is decoded once; the result is built transposed and turned back
        let mut t = vec![0f32; self.rows * n];
        t.par_chunks_mut(n).enumerate().for_each_init(
            || vec![0f32; cols],
            |buf, (r, outs)| {
                self.row_into(r, buf);
                for (i, o) in outs.iter_mut().enumerate() {
                    *o = dot(buf, &x[i * cols..(i + 1) * cols]);
                }
            },
        );
        if n == 1 {
            return t;
        }
        let mut out = vec![0f32; n * self.rows];
        for r in 0..self.rows {
            for i in 0..n {
                out[i * self.rows + r] = t[r * n + i];
            }
        }
        out
    }
}

fn load_vec(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>, String> {
    Ok(Mat::load(g, name, 1, len)?.to_f32())
}

/// `torch.nn.Linear`: a matrix and its bias.
struct Lin {
    w: Mat,
    b: Vec<f32>,
}

impl Lin {
    fn load(g: &Gguf, base: &str, rows: usize, cols: usize) -> Result<Lin, String> {
        Ok(Lin { w: Mat::load(g, &format!("{base}.weight"), rows, cols)?, b: load_vec(g, &format!("{base}.bias"), rows)? })
    }

    fn apply(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = self.w.apply(x, n);
        let rows = self.w.rows;
        for r in y.chunks_exact_mut(rows) {
            add_in_place(r, &self.b);
        }
        y
    }
}

/// `torch.nn.LayerNorm`.
struct Ln {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Ln {
    fn load(g: &Gguf, base: &str, len: usize) -> Result<Ln, String> {
        Ok(Ln { w: load_vec(g, &format!("{base}.weight"), len)?, b: load_vec(g, &format!("{base}.bias"), len)? })
    }

    /// Rows of `w.len()` values.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let eps = ln_eps() as f64;
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| {
            let mean = r.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = r.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps).sqrt();
            for k in 0..d {
                o[k] = (((r[k] as f64 - mean) * inv) as f32) * self.w[k] + self.b[k];
            }
        });
        out
    }
}

/// `torch.nn.MultiheadAttention` (batch of one, no mask, no dropout) with the four projections stored apart.
struct Mha {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
}

impl Mha {
    fn load(g: &Gguf, base: &str, w: usize) -> Result<Mha, String> {
        Ok(Mha {
            q: Lin::load(g, &format!("{base}_q"), w, w)?,
            k: Lin::load(g, &format!("{base}_k"), w, w)?,
            v: Lin::load(g, &format!("{base}_v"), w, w)?,
            o: Lin::load(g, &format!("{base}_o"), w, w)?,
        })
    }

    /// Queries `xq` (`nq` rows of the width), keys and values from `xkv` (`nk` rows); the result is `nq` rows.
    fn forward(&self, xq: &[f32], nq: usize, xkv: &[f32], nk: usize, heads: usize) -> Vec<f32> {
        let w = self.q.w.rows;
        let heads = if plant(2) { (heads / 2).max(1) } else { heads };
        let dh = w / heads;
        let q = self.q.apply(xq, nq);
        let k = self.k.apply(xkv, nk);
        let v = self.v.apply(xkv, nk);
        let scale = if plant(8) { 1.0 / (w as f32).sqrt() } else { 1.0 / (dh as f32).sqrt() };
        let mut ctx = vec![0f32; nq * w];
        ctx.par_chunks_mut(w).enumerate().for_each(|(i, out)| {
            let mut sc = vec![0f32; nk];
            for h in 0..heads {
                let qh = &q[i * w + h * dh..i * w + (h + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..nk {
                    let s = dot(qh, &k[j * w + h * dh..j * w + (h + 1) * dh]) * scale;
                    sc[j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let o = &mut out[h * dh..(h + 1) * dh];
                for j in 0..nk {
                    let p = sc[j] / sum;
                    let vh = &v[j * w + h * dh..j * w + (h + 1) * dh];
                    for d in 0..dh {
                        o[d] += p * vh[d];
                    }
                }
            }
        });
        self.o.apply(&ctx, nq)
    }
}

/// Linear, GELU, Linear.
struct Ffn {
    up: Lin,
    down: Lin,
}

impl Ffn {
    fn load(g: &Gguf, base: &str, w: usize, ff: usize) -> Result<Ffn, String> {
        Ok(Ffn { up: Lin::load(g, &format!("{base}_up"), ff, w)?, down: Lin::load(g, &format!("{base}_down"), w, ff)? })
    }

    fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.up.apply(x, n);
        for v in h.iter_mut() {
            *v = act(*v);
        }
        self.down.apply(&h, n)
    }
}

/// `EvidenceRoutingLayer` (`dec.blk.0` and `.1` in Clef-Flash): the options attend to the memory.
struct Routing {
    query_norm: Ln,
    memory_norm: Ln,
    attn: Mha,
    ffn_norm: Ln,
    ffn: Ffn,
}

impl Routing {
    fn forward(&self, queries: &mut [f32], n: usize, memory: &[f32], t: usize, heads: usize) {
        let nq = self.query_norm.apply(queries);
        let mm = if plant(17) { memory.to_vec() } else { self.memory_norm.apply(memory) };
        let routed = self.attn.forward(&nq, n, &mm, t, heads);
        add_in_place(queries, &routed);
        let f = self.ffn.forward(&self.ffn_norm.apply(queries), n);
        if !plant(15) {
            add_in_place(queries, &f);
        }
    }
}

/// `torch.nn.TransformerDecoderLayer(norm_first=True, activation="gelu")` (`dec.blk.2..` in Clef-Flash).
struct Dec {
    norm1: Ln,
    sa: Mha,
    norm2: Ln,
    ca: Mha,
    norm3: Ln,
    ffn: Ffn,
}

impl Dec {
    fn forward(&self, fields: &mut [f32], n: usize, memory: &[f32], t: usize, heads: usize) {
        let x1 = self.norm1.apply(fields);
        let s = self.sa.forward(&x1, n, &x1, n, heads);
        add_in_place(fields, &s);
        let x2 = self.norm2.apply(fields);
        // planted 3: the cross-attention reads the fields themselves instead of the memory of the whole sequence
        let c = if plant(3) { self.ca.forward(&x2, n, &x2, n, heads) } else { self.ca.forward(&x2, n, memory, t, heads) };
        add_in_place(fields, &c);
        let x3 = self.norm3.apply(fields);
        let f = self.ffn.forward(&x3, n);
        add_in_place(fields, &f);
    }
}

/// The head and its sizes.
pub(crate) struct ClefHead {
    h: usize,
    w: usize,
    heads: usize,
    hidden_norm: Ln,
    proj_memory: Mat,
    proj_question: Mat,
    proj_option_question: Mat,
    proj_global: Mat,
    proj_option_context: Mat,
    proj_option_lexical: Mat,
    type_emb: Vec<f32>,
    routing: Vec<Routing>,
    option_summary_norm: Ln,
    layers: Vec<Dec>,
    field_norm: Ln,
    option_norm: Ln,
    scorer: Lin,
    scorer_out: Lin,
    scales: [f32; 3],
}

fn sane(what: &str, v: u64, lo: u64, hi: u64) -> Result<usize, String> {
    if v < lo || v > hi {
        return Err(format!("inconsistent hyperparameters in the model ({what} = {v})"));
    }
    Ok(v as usize)
}

impl ClefHead {
    /// Reads the head of a Clef GGUF: the `{arch}.decision.*` keys and the `dec.blk.*`, `decision.*` and `token_types.weight`
    /// tensors. Every shape is checked; a missing or wrongly shaped tensor is an error, never a panic.
    pub(crate) fn load(g: &Gguf) -> Result<ClefHead, String> {
        let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("?").to_string();
        let key = |k: &str| format!("{arch}.{k}");
        let h = sane("embedding_length", g.u64(&key("embedding_length"))?, 1, 1 << 16)?;
        let n_layers = sane("decision.block_count", g.u64(&key("decision.block_count"))?, 1, 32)?;
        let n_routing = sane("decision.routing_block_count", g.u64(&key("decision.routing_block_count"))?, 0, 32)?;
        let heads = sane("decision.head_count", g.u64(&key("decision.head_count"))?, 1, 256)?;
        let info = g.tensors.get("decision.proj_memory.weight").ok_or("the Clef head needs the tensor decision.proj_memory.weight and the file does not have it")?;
        if info.dims.len() != 2 || info.dims[0] != h {
            return Err(format!("tensor decision.proj_memory.weight has the shape {:?}, the Clef head expects [{h}, width]", info.dims));
        }
        let w = sane("width", info.dims[1] as u64, 1, 1 << 14)?;
        if w % heads != 0 {
            return Err(format!("inconsistent hyperparameters in the model (width {w} is not a multiple of {heads} heads)"));
        }
        let ffi = g.tensors.get("dec.blk.0.ffn_up.weight").ok_or("the Clef head needs the tensor dec.blk.0.ffn_up.weight and the file does not have it")?;
        if ffi.dims.len() != 2 || ffi.dims[0] != w {
            return Err(format!("tensor dec.blk.0.ffn_up.weight has the shape {:?}, the Clef head expects [{w}, feed-forward]", ffi.dims));
        }
        let ff = sane("feed-forward width", ffi.dims[1] as u64, 1, 1 << 16)?;

        let mut routing = Vec::with_capacity(n_routing);
        for i in 0..n_routing {
            let p = |x: &str| format!("dec.blk.{i}.{x}");
            routing.push(Routing {
                query_norm: Ln::load(g, &p("cross_attn_norm"), w)?,
                memory_norm: Ln::load(g, &p("cross_attn_norm_kv"), w)?,
                attn: Mha::load(g, &p("cross_attn"), w)?,
                ffn_norm: Ln::load(g, &p("ffn_norm"), w)?,
                ffn: Ffn::load(g, &p("ffn"), w, ff)?,
            });
        }
        let mut layers = Vec::with_capacity(n_layers);
        for j in 0..n_layers {
            let i = n_routing + j;
            let p = |x: &str| format!("dec.blk.{i}.{x}");
            layers.push(Dec {
                norm1: Ln::load(g, &p("attn_norm"), w)?,
                sa: Mha::load(g, &p("attn"), w)?,
                norm2: Ln::load(g, &p("cross_attn_norm"), w)?,
                ca: Mha::load(g, &p("cross_attn"), w)?,
                norm3: Ln::load(g, &p("ffn_norm"), w)?,
                ffn: Ffn::load(g, &p("ffn"), w, ff)?,
            });
        }
        let scales = load_vec(g, "decision.scales", 3)?;
        Ok(ClefHead {
            h,
            w,
            heads,
            hidden_norm: Ln::load(g, "decision.hidden_norm", h)?,
            proj_memory: Mat::load(g, "decision.proj_memory.weight", w, h)?,
            proj_question: Mat::load(g, "decision.proj_question.weight", w, h)?,
            proj_option_question: Mat::load(g, "decision.proj_option_question.weight", w, h)?,
            proj_global: Mat::load(g, "decision.proj_global.weight", w, h)?,
            proj_option_context: Mat::load(g, "decision.proj_option_context.weight", w, h)?,
            proj_option_lexical: Mat::load(g, "decision.proj_option_lexical.weight", w, h)?,
            type_emb: Mat::load(g, "token_types.weight", 3, w)?.to_f32(),
            routing,
            option_summary_norm: Ln::load(g, "decision.option_summary_norm", w)?,
            layers,
            field_norm: Ln::load(g, "decision.field_norm", w)?,
            option_norm: Ln::load(g, "decision.option_norm", w)?,
            scorer: Lin::load(g, "decision.scorer", w, 4 * w)?,
            scorer_out: Lin::load(g, "decision.scorer_out", 1, w)?,
            scales: [scales[0], scales[1], scales[2]],
        })
    }

    /// The width of the backbone hidden vectors this head reads.
    pub(crate) fn hidden_size(&self) -> usize {
        self.h
    }

    fn mean_rows(rows: &[f32], d: usize, sp: Span) -> Vec<f32> {
        let n = sp.end - sp.start;
        let mut m = vec![0f32; d];
        for r in sp.start..sp.end {
            add_in_place(&mut m, &rows[r * d..(r + 1) * d]);
        }
        for v in m.iter_mut() {
            *v /= n as f32;
        }
        m
    }

    fn normalize(v: &mut [f32]) {
        let n = dot(v, v).sqrt().max(NORM_EPS);
        for x in v.iter_mut() {
            *x /= n;
        }
    }

    /// One logit per option and question. `hidden` = `t` rows of `hidden_size` values: the backbone output of EVERY position
    /// after its final norm; `lm_head_row(id, out)` writes the row of the output embedding matrix of token `id`.
    pub(crate) fn logits(&self, hidden: &[f32], t: usize, hidden_size: usize, enc: &Encoded, lm_head_row: &dyn Fn(u32, &mut [f32])) -> Result<Vec<Vec<f32>>, String> {
        let (h, w) = (self.h, self.w);
        if hidden_size != h {
            return Err(format!("the Clef head reads vectors of {h} values and the model gives {hidden_size}"));
        }
        if t == 0 || hidden.len() != t * h {
            return Err("the Clef head got a hidden state of the wrong size".into());
        }
        if enc.questions.is_empty() {
            return Err("at least one question is required".into());
        }
        let check = |sp: Span, what: &str| -> Result<(), String> {
            if sp.start >= sp.end || sp.end > t {
                return Err(format!("the {what} span {}..{} is empty or outside the {t} tokens of the input", sp.start, sp.end));
            }
            Ok(())
        };
        for q in &enc.questions {
            check(q.question_span, "question")?;
            if q.option_spans.is_empty() || q.option_spans.len() != q.option_token_ids.len() {
                return Err(format!("question {}: the options and their token lists do not match", q.id));
            }
            for (sp, ids) in q.option_spans.iter().zip(&q.option_token_ids) {
                check(*sp, "option")?;
                if ids.is_empty() {
                    return Err(format!("question {}: an option has no tokens", q.id));
                }
            }
        }
        let nq = enc.questions.len();

        // 1. the normalised hidden states, the memory, the global vector
        let nh = if plant(16) { hidden.to_vec() } else { self.hidden_norm.apply(hidden) };
        let memory = self.proj_memory.apply(&nh, t);
        let global: Vec<f32> = if plant(7) { nh[..h].to_vec() } else { nh[(t - 1) * h..t * h].to_vec() };

        // 2. question vectors, option context and lexical vectors, option queries
        let mean = |sp: Span| -> Vec<f32> {
            let sp = if plant(11) { Span { start: sp.start, end: (sp.end + 1).min(t) } } else { sp };
            Self::mean_rows(&nh, h, sp)
        };
        let mut qvecs = vec![0f32; nq * h];
        let mut ctx_rows: Vec<f32> = Vec::new();
        let mut lex_rows: Vec<f32> = Vec::new();
        let mut counts = Vec::with_capacity(nq);
        let mut row = vec![0f32; h];
        for (qi, q) in enc.questions.iter().enumerate() {
            qvecs[qi * h..(qi + 1) * h].copy_from_slice(&mean(q.question_span));
            counts.push(q.option_spans.len());
            for (sp, ids) in q.option_spans.iter().zip(&q.option_token_ids) {
                ctx_rows.extend_from_slice(&mean(*sp));
                let mut lex = vec![0f32; h];
                for &id in ids {
                    lm_head_row(id, &mut row);
                    add_in_place(&mut lex, &row);
                }
                for v in lex.iter_mut() {
                    *v /= ids.len() as f32;
                }
                lex_rows.extend_from_slice(&lex);
            }
        }
        let n_opt = counts.iter().sum::<usize>();
        let mut queries = self.proj_option_context.apply(&ctx_rows, n_opt);
        add_in_place(&mut queries, &self.proj_option_lexical.apply(&lex_rows, n_opt));
        let oq = self.proj_option_question.apply(&qvecs, nq);
        let mut at = 0;
        for (qi, &c) in counts.iter().enumerate() {
            for r in at..at + c {
                add_in_place(&mut queries[r * w..(r + 1) * w], &oq[qi * w..(qi + 1) * w]);
            }
            at += c;
        }
        for layer in &self.routing {
            layer.forward(&mut queries, n_opt, &memory, t, self.heads);
        }
        let routed = queries;

        // 3. the fields
        let base_fields = self.proj_question.apply(&qvecs, nq);
        let mut summaries = vec![0f32; nq * w];
        let mut at = 0;
        for (qi, &c) in counts.iter().enumerate() {
            let field = &base_fields[qi * w..(qi + 1) * w];
            let opts = &routed[at * w..(at + c) * w];
            let scale = if plant(20) { 1.0 } else { 1.0 / (w as f32).sqrt() };
            let mut sc: Vec<f32> = (0..c).map(|o| dot(&opts[o * w..(o + 1) * w], field) * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let out = &mut summaries[qi * w..(qi + 1) * w];
            for o in 0..c {
                let p = sc[o] / sum;
                for d in 0..w {
                    out[d] += p * opts[o * w + d];
                }
            }
            at += c;
        }
        let summaries = self.option_summary_norm.apply(&summaries);
        let gproj = self.proj_global.apply(&global, 1);
        let mut fields = base_fields;
        add_in_place(&mut fields, &summaries);
        for (qi, q) in enc.questions.iter().enumerate() {
            let f = &mut fields[qi * w..(qi + 1) * w];
            add_in_place(f, &gproj);
            let tid = match q.kind {
                QKind::Noul => 0,
                QKind::Choice => 1,
                QKind::Score => 2,
            };
            let tid = if plant(10) { (tid + 1) % 3 } else { tid };
            add_in_place(f, &self.type_emb[tid * w..(tid + 1) * w]);
        }
        for layer in &self.layers {
            layer.forward(&mut fields, nq, &memory, t, self.heads);
        }
        let fields = self.field_norm.apply(&fields);

        // 4. the logits
        let (ip, ij) = if plant(9) { (SCALE_JOINT, SCALE_PRIOR) } else { (SCALE_PRIOR, SCALE_JOINT) };
        let log_scale = |raw: f32| if plant(19) { raw.exp() } else { raw.min(LN_100).exp() };
        let prior_scale = log_scale(self.scales[ip]);
        let joint_scale = log_scale(self.scales[ij]);
        let gate = if plant(4) { 1.0 } else { sigmoid(self.scales[SCALE_GATE]) };
        let options = if plant(12) { routed.clone() } else { self.option_norm.apply(&routed) };
        // features of every option against the field of its question
        let mut feats = vec![0f32; n_opt * 4 * w];
        let mut cosines = vec![0f32; n_opt];
        let mut at = 0;
        for (qi, &c) in counts.iter().enumerate() {
            let f = &fields[qi * w..(qi + 1) * w];
            let fnorm = dot(f, f).sqrt();
            for o in 0..c {
                let r = at + o;
                let opt = &options[r * w..(r + 1) * w];
                let onorm = dot(opt, opt).sqrt();
                cosines[r] = dot(f, opt) / (fnorm.max(COS_EPS) * onorm.max(COS_EPS));
                let dst = &mut feats[r * 4 * w..(r + 1) * 4 * w];
                for d in 0..w {
                    dst[d] = f[d];
                    dst[w + d] = opt[d];
                    dst[2 * w + d] = f[d] * opt[d];
                    dst[3 * w + d] = if plant(13) { f[d] - opt[d] } else { (f[d] - opt[d]).abs() };
                }
            }
            at += c;
        }
        let mut hid = self.scorer.apply(&feats, n_opt);
        for v in hid.iter_mut() {
            *v = act(*v);
        }
        let residual = self.scorer_out.apply(&hid, n_opt);
        let mut out = Vec::with_capacity(nq);
        let mut at = 0;
        for (qi, &c) in counts.iter().enumerate() {
            let mut anchor = qvecs[qi * h..(qi + 1) * h].to_vec();
            if !plant(18) {
                add_in_place(&mut anchor, &global);
            }
            Self::normalize(&mut anchor);
            let mut logits = Vec::with_capacity(c);
            for o in 0..c {
                let r = at + o;
                let mut lex = lex_rows[r * h..(r + 1) * h].to_vec();
                Self::normalize(&mut lex);
                let prior = if plant(6) { 0.0 } else { prior_scale * dot(&lex, &anchor) };
                let joint = joint_scale * cosines[r] + residual[r];
                logits.push(prior + gate * joint);
            }
            out.push(logits);
            at += c;
        }
        Ok(out)
    }

    /// The probabilities per question (a softmax over the options of each question). `option_ids` of the result is left empty:
    /// the head knows positions, the caller knows the names.
    pub(crate) fn score(&self, hidden: &[f32], t: usize, hidden_size: usize, enc: &Encoded, lm_head_row: &dyn Fn(u32, &mut [f32])) -> Result<Vec<QuestionScores>, String> {
        let logits = self.logits(hidden, t, hidden_size, enc, lm_head_row)?;
        let probs = if plant(5) {
            // one softmax over the options of ALL the questions together
            let all: Vec<f32> = logits.iter().flatten().cloned().collect();
            let p = softmax(&all);
            let mut at = 0;
            logits
                .iter()
                .map(|l| {
                    let s = p[at..at + l.len()].to_vec();
                    at += l.len();
                    s
                })
                .collect::<Vec<_>>()
        } else {
            logits.iter().map(|l| softmax(l)).collect::<Vec<_>>()
        };
        Ok(enc.questions.iter().zip(probs).map(|(q, p)| QuestionScores { id: q.id.clone(), kind: q.kind, option_ids: Vec::new(), probs: p }).collect())
    }
}

fn softmax(l: &[f32]) -> Vec<f32> {
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = l.iter().map(|&x| ((x - mx) as f64).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|&x| (x / s) as f32).collect()
}
