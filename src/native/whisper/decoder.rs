//! The Whisper text decoder (A25-WHISPER, wh2): token embedding tied to the output projection, learned positions,
//! blocks of {causal self-attention, cross-attention to the encoder output, GELU MLP}, final LayerNorm, logits.
//!
//! Layout and rules: docs/specs/Whisper-in-Rust.md section 4.3 (read from whisper.cpp, not copied).
//!
//! Numerics (stated so the tests can state their tolerance):
//! - everything between the matrix products is plain f32 in a fixed order (sums ascend over the index), so feeding
//!   the prompt in one call gives bit-identical logits and KV cache to feeding it token by token (the engine's
//!   principle 1), as long as `WTensor::matmul_batch` is bit-identical to `matmul_row` (contract of wh1);
//! - the K cache and the cross-attention K carry the `head_dim^-1/4` factor and Q carries the other one, which gives
//!   the usual `1/sqrt(head_dim)` (spec 4.3); the self-attention and cross-attention caches are f32 (whisper.cpp keeps
//!   the self-attention cache in f16: a small, known source of difference, spec R4);
//! - LayerNorm statistics are f64 like `vision::ops::layer_norm`, eps 1e-5; GELU is the tanh form in f32.
//!
//! Assumption on wh1's types, to be reconciled at merge: `WTensor: Clone` (it holds an `Arc`), `WTensor::rows()` is the
//! output dimension and `cols()` the input dimension of a matrix (a ggml tensor `[cols, rows]`), `matmul_batch` writes
//! `n * rows` floats token-major, and the row `r` of a matrix is `data[r*row_bytes..]` in the file's block layout (used
//! for the embedding lookup, checked in `emb_row_matches_to_f32`).

use std::sync::Arc;

use super::{
    reader::{WKind, WTensor, WhisperBin},
    tokens::{plant, plant26},
};
use crate::native::{
    gguf::Dtype,
    quant::dequant_row,
    vision::ops::{self, GeluMode, Heads},
    vmath,
};

const EPS: f64 = 1e-5;

struct Lin {
    w: WTensor,
    b: Option<Vec<f32>>,
}

struct Block {
    attn_ln: (Vec<f32>, Vec<f32>),
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    cross_ln: (Vec<f32>, Vec<f32>),
    cq: Lin,
    ck: Lin,
    cv: Lin,
    co: Lin,
    mlp_ln: (Vec<f32>, Vec<f32>),
    m0: Lin,
    m2: Lin,
}

pub(crate) struct Weights {
    d: usize,
    n_head: usize,
    n_ctx: usize,
    n_vocab: usize,
    pos: Vec<f32>,
    emb: WTensor,
    ln: (Vec<f32>, Vec<f32>),
    blocks: Vec<Block>,
}

pub struct WhisperDecoder {
    w: Arc<Weights>,
}

pub struct DecoderSession {
    w: Arc<Weights>,
    /// per layer: `n_cross * d` (already multiplied by `head_dim^-1/4`), head after head (`[head][position][value]`), so one head is read in one run
    cross_k: Arc<Vec<Vec<f32>>>,
    cross_v: Arc<Vec<Vec<f32>>>,
    n_cross: usize,
    /// per layer: `pos * d`
    pub(crate) self_k: Vec<Vec<f32>>,
    pub(crate) self_v: Vec<Vec<f32>>,
    pos: usize,
}

fn dtype_of(k: &WKind) -> Dtype {
    match k {
        WKind::F32 => Dtype::F32,
        WKind::F16 => Dtype::F16,
        WKind::Q4_0 => Dtype::Q4_0,
        WKind::Q4_1 => Dtype::Q4_1,
        WKind::Q5_0 => Dtype::Q5_0,
        WKind::Q5_1 => Dtype::Q5_1,
        WKind::Q8_0 => Dtype::Q8_0,
    }
}

/// Row `t` of a `[cols, rows]` tensor as f32 (the embedding lookup); zeros when `t` is out of range.
pub(crate) fn emb_row(emb: &WTensor, t: usize, out: &mut [f32]) {
    out.iter_mut().for_each(|v| *v = 0.0);
    let (rows, cols) = (emb.rows(), emb.cols());
    if t >= rows || out.len() < cols {
        return;
    }
    let dt = dtype_of(&emb.kind);
    let (be, bb) = dt.block();
    if cols % be != 0 {
        return;
    }
    let rb = cols / be * bb;
    let data = &emb.data[..];
    if let Some(row) = data.get(t * rb..(t + 1) * rb) {
        dequant_row(dt, row, &mut out[..cols]);
    }
}

fn vecf(bin: &WhisperBin, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let v = bin.tensor(name)?.to_f32();
    if v.len() != n {
        return Err(format!("tensor {name}: expected {n} values, found {}", v.len()));
    }
    Ok(v)
}

fn lin(bin: &WhisperBin, base: &str, rows: usize, cols: usize, bias: bool) -> Result<Lin, String> {
    let name = format!("{base}.weight");
    let t = bin.tensor(&name)?;
    if t.rows() != rows || t.cols() != cols {
        return Err(format!("tensor {name}: expected {rows} x {cols}, found {} x {}", t.rows(), t.cols()));
    }
    let b = if bias { Some(vecf(bin, &format!("{base}.bias"), rows)?) } else { None };
    Ok(Lin { w: t.clone(), b })
}

fn norm(bin: &WhisperBin, base: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    Ok((vecf(bin, &format!("{base}.weight"), d)?, vecf(bin, &format!("{base}.bias"), d)?))
}

impl WhisperDecoder {
    pub fn new(bin: &WhisperBin) -> Result<Self, String> {
        let hp = &bin.hp;
        let d = hp.n_text_state;
        if d == 0 || hp.n_text_head == 0 || d % hp.n_text_head != 0 {
            return Err(format!("bad decoder shape: state {d}, heads {}", hp.n_text_head));
        }
        if hp.n_text_layer == 0 || hp.n_text_ctx == 0 || hp.n_vocab == 0 {
            return Err("bad decoder hyperparameters".to_string());
        }
        let emb = bin.tensor("decoder.token_embedding.weight")?;
        if emb.cols() != d || emb.rows() != hp.n_vocab {
            return Err(format!(
                "tensor decoder.token_embedding.weight: expected {} x {d}, found {} x {}",
                hp.n_vocab,
                emb.rows(),
                emb.cols()
            ));
        }
        let pos = vecf(bin, "decoder.positional_embedding", hp.n_text_ctx * d)?;
        let mut blocks = Vec::with_capacity(hp.n_text_layer);
        for i in 0..hp.n_text_layer {
            let p = format!("decoder.blocks.{i}");
            blocks.push(Block {
                attn_ln: norm(bin, &format!("{p}.attn_ln"), d)?,
                q: lin(bin, &format!("{p}.attn.query"), d, d, true)?,
                k: lin(bin, &format!("{p}.attn.key"), d, d, false)?,
                v: lin(bin, &format!("{p}.attn.value"), d, d, true)?,
                o: lin(bin, &format!("{p}.attn.out"), d, d, true)?,
                cross_ln: norm(bin, &format!("{p}.cross_attn_ln"), d)?,
                cq: lin(bin, &format!("{p}.cross_attn.query"), d, d, true)?,
                ck: lin(bin, &format!("{p}.cross_attn.key"), d, d, false)?,
                cv: lin(bin, &format!("{p}.cross_attn.value"), d, d, true)?,
                co: lin(bin, &format!("{p}.cross_attn.out"), d, d, true)?,
                mlp_ln: norm(bin, &format!("{p}.mlp_ln"), d)?,
                m0: lin(bin, &format!("{p}.mlp.0"), 4 * d, d, true)?,
                m2: lin(bin, &format!("{p}.mlp.2"), d, 4 * d, true)?,
            });
        }
        let ln = norm(bin, "decoder.ln", d)?;
        Ok(WhisperDecoder {
            w: Arc::new(Weights { d, n_head: hp.n_text_head, n_ctx: hp.n_text_ctx, n_vocab: hp.n_vocab, pos, emb: emb.clone(), ln, blocks }),
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.w.n_vocab
    }

    /// Longest sequence (prompt + generated) the positional table holds.
    pub fn n_ctx(&self) -> usize {
        self.w.n_ctx
    }

    /// A fresh sequence over one encoder output (`n_frames * d` floats, frame-major). The cross-attention K and V
    /// of every layer are computed here once; the self-attention cache starts empty.
    pub fn new_session(&self, enc_out: &[f32]) -> DecoderSession {
        let w = &self.w;
        let d = w.d;
        let n_cross = enc_out.len() / d;
        let enc = &enc_out[..n_cross * d];
        let s = scale(d / w.n_head);
        let mut cross_k = Vec::with_capacity(w.blocks.len());
        let mut cross_v = Vec::with_capacity(w.blocks.len());
        for b in &w.blocks {
            let mut k = apply_wide(&b.ck, enc, n_cross);
            k.iter_mut().for_each(|v| *v *= s);
            cross_k.push(by_head(&k, d, w.n_head));
            cross_v.push(by_head(&apply_wide(&b.cv, enc, n_cross), d, w.n_head));
        }
        DecoderSession {
            w: self.w.clone(),
            cross_k: Arc::new(cross_k),
            cross_v: Arc::new(cross_v),
            n_cross,
            self_k: vec![Vec::new(); w.blocks.len()],
            self_v: vec![Vec::new(); w.blocks.len()],
            pos: 0,
        }
    }
}

/// `head_dim^-1/4`
fn scale(head_dim: usize) -> f32 {
    (head_dim as f32).powf(-0.25)
}

/// `out = W x (+ b)` for `n` activation vectors.
fn apply(l: &Lin, x: &[f32], n: usize) -> Vec<f32> {
    let rows = l.w.rows();
    let mut out = vec![0f32; n * rows];
    if n > 0 {
        l.w.matmul_batch(x, n, &mut out);
    }
    if let Some(b) = &l.b {
        for r in out.chunks_mut(rows) {
            for (o, bb) in r.iter_mut().zip(b) {
                *o += *bb;
            }
        }
    }
    out
}

/// `apply` for the whole encoder output (computed once per window, never token by token): the faster product.
fn apply_wide(l: &Lin, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * l.w.rows()];
    if n > 0 {
        l.w.linear_wide(l.w.rows(), l.w.cols(), x, n, l.b.as_deref(), &mut out);
    }
    out
}

/// `[position][head][value]` to `[head][position][value]`.
fn by_head(x: &[f32], d: usize, n_head: usize) -> Vec<f32> {
    let hd = d / n_head;
    let mut out = Vec::with_capacity(x.len());
    for h in 0..n_head {
        for row in x.chunks_exact(d) {
            out.extend_from_slice(&row[h * hd..(h + 1) * hd]);
        }
    }
    out
}

fn layer_norm(x: &[f32], d: usize, ln: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xr, or) in x.chunks(d).zip(out.chunks_mut(d)) {
        let n = d as f64;
        let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = xr.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n;
        let inv = 1.0 / (var + EPS).sqrt();
        for i in 0..d {
            or[i] = ((xr[i] as f64 - mean) * inv) as f32 * ln.0[i] + ln.1[i];
        }
    }
    out
}

impl DecoderSession {
    /// Number of positions already in the self-attention cache.
    pub fn len(&self) -> usize {
        self.pos
    }

    /// Forget the generated sequence, keep the cross-attention K and V (a new attempt over the same window).
    pub fn reset(&mut self) {
        for v in self.self_k.iter_mut().chain(self.self_v.iter_mut()) {
            v.clear();
        }
        self.pos = 0;
    }

    /// Feeds `tokens` at the next positions (the whole prompt in the first call, then one token at a time) and returns
    /// the logits (`n_vocab` floats) of the LAST token. An empty `tokens` or a sequence longer than the positional
    /// table returns an empty vector (and changes nothing), never a panic.
    pub fn step(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.step_capture(tokens, &[], &mut [])
    }

    /// A copy of this sequence (its own self-attention cache; the cross-attention is shared): the branches of a beam search.
    pub fn branch(&self) -> DecoderSession {
        DecoderSession {
            w: self.w.clone(),
            cross_k: self.cross_k.clone(),
            cross_v: self.cross_v.clone(),
            n_cross: self.n_cross,
            self_k: self.self_k.clone(),
            self_v: self.self_v.clone(),
            pos: self.pos,
        }
    }

    /// Feeds `tokens` like `step` and returns the cross-attention probabilities of the given (layer, head) pairs as
    /// `[head][token][encoder frame]`, for the word alignment. `None` when the sequence does not fit or a pair is
    /// out of range.
    pub fn cross_probs(&mut self, tokens: &[u32], heads: &[(usize, usize)]) -> Option<Vec<Vec<Vec<f32>>>> {
        if heads.iter().any(|&(l, h)| l >= self.w.blocks.len() || h >= self.w.n_head) {
            return None;
        }
        let mut out = vec![Vec::new(); heads.len()];
        (!self.step_capture(tokens, heads, &mut out).is_empty()).then_some(out)
    }

    fn step_capture(&mut self, tokens: &[u32], heads: &[(usize, usize)], probs: &mut [Vec<Vec<f32>>]) -> Vec<f32> {
        let w = self.w.clone();
        let (d, nh) = (w.d, w.n_head);
        let n = tokens.len();
        if n == 0 || self.pos + n > w.n_ctx {
            return Vec::new();
        }
        let base = self.pos;
        let s = scale(d / nh);
        // embeddings + positions
        let mut x = vec![0f32; n * d];
        for (i, &t) in tokens.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            emb_row(&w.emb, t as usize, row);
            if !plant(14) {
                let p = &w.pos[(base + i) * d..(base + i + 1) * d];
                for (a, b) in row.iter_mut().zip(p) {
                    *a += *b;
                }
            }
        }
        for (li, b) in w.blocks.iter().enumerate() {
            // ---- causal self-attention
            let y = layer_norm(&x, d, &b.attn_ln);
            let mut q = apply(&b.q, &y, n);
            if !plant(12) {
                q.iter_mut().for_each(|v| *v *= s);
            }
            let mut k = apply(&b.k, &y, n);
            k.iter_mut().for_each(|v| *v *= s);
            let v = apply(&b.v, &y, n);
            let (ck, cv) = (&mut self.self_k[li], &mut self.self_v[li]);
            ck.resize((base + n) * d, 0.0);
            cv.resize((base + n) * d, 0.0);
            for i in 0..n {
                let slot = if plant(13) && base + i > 0 { base + i - 1 } else { base + i };
                ck[slot * d..(slot + 1) * d].copy_from_slice(&k[i * d..(i + 1) * d]);
                cv[slot * d..(slot + 1) * d].copy_from_slice(&v[i * d..(i + 1) * d]);
            }
            let mut ctx = vec![0f32; n * d];
            for i in 0..n {
                // token i sees the positions <= its own
                let limit = if plant(10) { base + n } else { base + i + 1 };
                ops::attend_query(&q[i * d..(i + 1) * d], ck, cv, limit, nh, 1.0, Heads { head: d / nh, step: d }, &mut ctx[i * d..(i + 1) * d]);
            }
            let o = apply(&b.o, &ctx, n);
            for (a, bb) in x.iter_mut().zip(&o) {
                *a += *bb;
            }
            // ---- cross-attention (the LayerNorm input is the residual stream after the self-attention)
            let y = if plant(11) { x.clone() } else { layer_norm(&x, d, &b.cross_ln) };
            let q = apply(&b.cq, &y, n);
            for (slot, &(hl, hh)) in heads.iter().enumerate() {
                if hl != li {
                    continue;
                }
                let hd = d / nh;
                let off = if plant26(19) { 0 } else { hh * hd };
                for i in 0..n {
                    let qi = &q[i * d + off..i * d + off + hd];
                    let mut sc: Vec<f32> = (0..self.n_cross)
                        .map(|j| {
                            let at = off * self.n_cross + j * hd;
                            let kj = &self.cross_k[li][at..at + hd];
                            let mut a = 0f32;
                            for e in 0..hd {
                                a += qi[e] * kj[e];
                            }
                            a * s
                        })
                        .collect();
                    vmath::softmax(&mut sc);
                    probs[slot].push(sc);
                }
            }
            let mut ctx = vec![0f32; n * d];
            let at = Heads { head: self.n_cross * (d / nh), step: d / nh };
            for i in 0..n {
                ops::attend_query(&q[i * d..(i + 1) * d], &self.cross_k[li], &self.cross_v[li], self.n_cross, nh, s, at, &mut ctx[i * d..(i + 1) * d]);
            }
            let o = apply(&b.co, &ctx, n);
            for (a, bb) in x.iter_mut().zip(&o) {
                *a += *bb;
            }
            // ---- MLP
            let y = layer_norm(&x, d, &b.mlp_ln);
            let mut h = apply(&b.m0, &y, n);
            ops::gelu(&mut h, GeluMode::Exact);
            let o = apply(&b.m2, &h, n);
            for (a, bb) in x.iter_mut().zip(&o) {
                *a += *bb;
            }
        }
        self.pos += n;
        // logits of the last token only: tied embedding (V x d) times the final LayerNorm output
        let last = layer_norm(&x[(n - 1) * d..], d, &w.ln);
        let mut logits = vec![0f32; w.n_vocab];
        w.emb.matmul_row(&last, &mut logits);
        logits
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::native::whisper::reader::{synth_bin, Hparams};

    pub(crate) fn tiny_hp(ftype: i32) -> Hparams {
        Hparams {
            n_vocab: 51865,
            n_audio_ctx: 24,
            n_audio_state: 32, // the quantised file types need a width that is a multiple of their block (32)
            n_audio_head: 2,
            n_audio_layer: 1,
            n_text_ctx: 64,
            n_text_state: 32,
            n_text_head: 2,
            n_text_layer: 2,
            n_mels: 8,
            ftype,
        }
    }

    /// `attend_query` (a69) against a plain f64 version, in both layouts of the caches, with and without SIMD, and with several thread counts. Planted bugs:
    /// `BURITI_PLANT_A69_ATTEND=1..4` (`vision/ops.rs`).
    #[test]
    fn a69_attend_query_matches_an_f64_reference_in_both_layouts() {
        let mut seed = 9u32;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        let mut worst = 0f64;
        for (n, nh, hd) in [(1, 2, 8), (2, 1, 20), (3, 3, 16), (7, 2, 24), (30, 4, 64), (1500, 6, 64)] {
            let d = nh * hd;
            let (q, k, v) = (rnd(d), rnd(n * d), rnd(n * d));
            let scale = 1.7f32;
            let mut want = vec![0f64; d];
            for h in 0..nh {
                let sc: Vec<f64> = (0..n).map(|s| (0..hd).map(|i| q[h * hd + i] as f64 * k[s * d + h * hd + i] as f64).sum::<f64>() * scale as f64).collect();
                let top = sc.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = sc.iter().map(|x| (x - top).exp()).sum();
                for i in 0..hd {
                    want[h * hd + i] = (0..n).map(|s| (sc[s] - top).exp() / sum * v[s * d + h * hd + i] as f64).sum();
                }
            }
            let (kh, vh) = (by_head(&k, d, nh), by_head(&v, d, nh));
            let run = |avx: bool, k: &[f32], v: &[f32], at: Heads, threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let mut out = vec![7f32; d];
                pool.install(|| ops::attend_query_isa(avx, &q, k, v, n, nh, scale, at, &mut out));
                out
            };
            for avx in [false, ops::has_avx2()] {
                let a = run(avx, &k, &v, Heads { head: hd, step: d }, 1);
                let b = run(avx, &kh, &vh, Heads { head: n * hd, step: hd }, 3);
                assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "layout or threads changed the result (n {n})");
                for (x, w) in a.iter().zip(&want) {
                    worst = worst.max((*x as f64 - w).abs());
                }
            }
        }
        // rounding only: scores near 15 in f32 already move exp() by a few 1e-6; the Linux ARM64 CI gave 3.15e-6 (2026-12-28), x86-64 less than 3e-6
        assert!(worst < 1e-5, "largest difference {worst:.2e}");
    }

    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// Writes a synthetic `.bin`, opens it, runs `f`, then drops the model and removes the file.
    pub(crate) fn with_synth<R>(ftype: i32, seed: u64, f: impl FnOnce(&WhisperBin) -> R) -> R {
        let bytes = synth_bin(tiny_hp(ftype), seed);
        let path = std::env::temp_dir().join(format!("buriti-wh2-{}-{}.bin", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
        std::fs::write(&path, &bytes).unwrap();
        let bin = WhisperBin::open(&path).unwrap();
        let r = f(&bin);
        drop(bin);
        let _ = std::fs::remove_file(&path);
        r
    }

    pub(crate) fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.5
            })
            .collect()
    }

    // ---- an independent f64 reference: full recompute, natural 1/sqrt(head_dim) scaling, no cache, no folding
    struct Ref<'a> {
        bin: &'a WhisperBin,
        d: usize,
        nh: usize,
        /// (layer, head, position) -> cross-attention probabilities
        probs: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize), Vec<f64>>>,
    }

    impl<'a> Ref<'a> {
        fn t(&self, name: &str) -> Vec<f64> {
            self.bin.tensor(name).unwrap().to_f32().iter().map(|&v| v as f64).collect()
        }
        fn mm(&self, w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        }
        fn lnorm(&self, x: &[f64], base: &str) -> Vec<f64> {
            let (w, b) = (self.t(&format!("{base}.weight")), self.t(&format!("{base}.bias")));
            let n = x.len() as f64;
            let m = x.iter().sum::<f64>() / n;
            let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / n;
            x.iter().enumerate().map(|(i, a)| (a - m) / (v + 1e-5).sqrt() * w[i] + b[i]).collect()
        }
        fn linear(&self, base: &str, rows: usize, cols: usize, x: &[f64], bias: bool) -> Vec<f64> {
            let mut o = self.mm(&self.t(&format!("{base}.weight")), rows, cols, x);
            if bias {
                let b = self.t(&format!("{base}.bias"));
                o.iter_mut().zip(&b).for_each(|(a, c)| *a += c);
            }
            o
        }
        fn attn(&self, q: &[f64], ks: &[Vec<f64>], vs: &[Vec<f64>]) -> Vec<f64> {
            let hd = self.d / self.nh;
            let mut out = vec![0f64; self.d];
            for h in 0..self.nh {
                let sc: Vec<f64> = ks.iter().map(|k| (0..hd).map(|e| q[h * hd + e] * k[h * hd + e]).sum::<f64>() / (hd as f64).sqrt()).collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|a| (a - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for (j, v) in vs.iter().enumerate() {
                    for e in 0..hd {
                        out[h * hd + e] += ex[j] / z * v[h * hd + e];
                    }
                }
            }
            out
        }
        fn logits(&self, enc: &[f32], toks: &[u32], n_layer: usize, n_vocab: usize) -> Vec<f64> {
            let d = self.d;
            let emb = self.t("decoder.token_embedding.weight");
            let pos = self.t("decoder.positional_embedding");
            let enc: Vec<Vec<f64>> = enc.chunks(d).map(|c| c.iter().map(|&v| v as f64).collect()).collect();
            let mut xs: Vec<Vec<f64>> = toks.iter().enumerate().map(|(i, &t)| (0..d).map(|e| emb[t as usize * d + e] + pos[i * d + e]).collect()).collect();
            for l in 0..n_layer {
                let p = format!("decoder.blocks.{l}");
                // self-attention with the causal mask written as slicing
                let ys: Vec<Vec<f64>> = xs.iter().map(|x| self.lnorm(x, &format!("{p}.attn_ln"))).collect();
                let q: Vec<Vec<f64>> = ys.iter().map(|y| self.linear(&format!("{p}.attn.query"), d, d, y, true)).collect();
                let k: Vec<Vec<f64>> = ys.iter().map(|y| self.linear(&format!("{p}.attn.key"), d, d, y, false)).collect();
                let v: Vec<Vec<f64>> = ys.iter().map(|y| self.linear(&format!("{p}.attn.value"), d, d, y, true)).collect();
                for i in 0..xs.len() {
                    let c = self.attn(&q[i], &k[..=i], &v[..=i]);
                    let o = self.linear(&format!("{p}.attn.out"), d, d, &c, true);
                    xs[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                }
                // cross-attention
                let ck: Vec<Vec<f64>> = enc.iter().map(|y| self.linear(&format!("{p}.cross_attn.key"), d, d, y, false)).collect();
                let cv: Vec<Vec<f64>> = enc.iter().map(|y| self.linear(&format!("{p}.cross_attn.value"), d, d, y, true)).collect();
                for i in 0..xs.len() {
                    let y = self.lnorm(&xs[i], &format!("{p}.cross_attn_ln"));
                    let q = self.linear(&format!("{p}.cross_attn.query"), d, d, &y, true);
                    let hd = d / self.nh;
                    for h in 0..self.nh {
                        let sc: Vec<f64> = ck.iter().map(|k| (0..hd).map(|e| q[h * hd + e] * k[h * hd + e]).sum::<f64>() / (hd as f64).sqrt()).collect();
                        let z: f64 = sc.iter().map(|a| a.exp()).sum();
                        self.probs.borrow_mut().insert((l, h, i), sc.iter().map(|a| a.exp() / z).collect());
                    }
                    let c = self.attn(&q, &ck, &cv);
                    let o = self.linear(&format!("{p}.cross_attn.out"), d, d, &c, true);
                    xs[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                }
                // MLP (tanh GELU)
                for i in 0..xs.len() {
                    let y = self.lnorm(&xs[i], &format!("{p}.mlp_ln"));
                    let mut h = self.linear(&format!("{p}.mlp.0"), 4 * d, d, &y, true);
                    for a in h.iter_mut() {
                        let u = *a;
                        *a = 0.5 * u * (1.0 + ((2.0f64 / std::f64::consts::PI).sqrt() * (u + 0.044715 * u * u * u)).tanh());
                    }
                    let o = self.linear(&format!("{p}.mlp.2"), d, 4 * d, &h, true);
                    xs[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                }
            }
            let y = self.lnorm(xs.last().unwrap(), "decoder.ln");
            self.mm(&emb, n_vocab, d, &y)
        }
    }

    fn rel_diff(ours: &[f32], reference: &[f64]) -> f64 {
        if ours.len() != reference.len() {
            return f64::INFINITY;
        }
        let size = reference.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-9);
        ours.iter().zip(reference).fold(0f64, |a, (&x, &y)| a.max((x as f64 - y).abs())) / size
    }

    const TOKS: [u32; 6] = [50258, 50267, 50359, 50364, 1234, 77];

    fn check_vs_reference(ftype: i32, tol: f64) {
        with_synth(ftype, 7, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let d = bin.hp.n_text_state;
            let enc = rand_vec(bin.hp.n_audio_ctx * d, 3);
            let r = Ref { bin, d, nh: bin.hp.n_text_head, probs: Default::default() };
            let mut s = dec.new_session(&enc);
            // the prompt in one call, then one token at a time
            let l1 = s.step(&TOKS[..4]);
            let want1 = r.logits(&enc, &TOKS[..4], bin.hp.n_text_layer, bin.hp.n_vocab);
            assert!(rel_diff(&l1, &want1) < tol, "prompt: rel diff {}", rel_diff(&l1, &want1));
            let l2 = s.step(&TOKS[4..5]);
            let want2 = r.logits(&enc, &TOKS[..5], bin.hp.n_text_layer, bin.hp.n_vocab);
            assert!(rel_diff(&l2, &want2) < tol, "step 5: rel diff {}", rel_diff(&l2, &want2));
            let l3 = s.step(&TOKS[5..6]);
            let want3 = r.logits(&enc, &TOKS[..6], bin.hp.n_text_layer, bin.hp.n_vocab);
            assert!(rel_diff(&l3, &want3) < tol, "step 6: rel diff {}", rel_diff(&l3, &want3));
            // the three sets of logits really differ (the test has teeth against a decoder that ignores its input)
            assert!(rel_diff(&l2, &want3) > 1e-3);
        });
    }

    #[test]
    fn cross_probabilities_match_the_reference_and_branches_are_independent() {
        with_synth(0, 7, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let d = bin.hp.n_text_state;
            let enc = rand_vec(bin.hp.n_audio_ctx * d, 3);
            let r = Ref { bin, d, nh: bin.hp.n_text_head, probs: Default::default() };
            r.logits(&enc, &TOKS, bin.hp.n_text_layer, bin.hp.n_vocab);
            let heads = [(0, 1), (1, 0), (1, 1)];
            let mut s = dec.new_session(&enc);
            let got = s.cross_probs(&TOKS, &heads).unwrap();
            for (k, &(l, h)) in heads.iter().enumerate() {
                assert_eq!(got[k].len(), TOKS.len());
                for i in 0..TOKS.len() {
                    let want = &r.probs.borrow()[&(l, h, i)];
                    for (a, b) in got[k][i].iter().zip(want) {
                        assert!((f64::from(*a) - b).abs() < 1e-5, "layer {l} head {h} position {i}: {a} vs {b}");
                    }
                }
            }
            assert!(dec.new_session(&enc).cross_probs(&TOKS, &[(9, 0)]).is_none());
            // a branch continues exactly like the original and does not change it
            let mut a = dec.new_session(&enc);
            a.step(&TOKS[..4]);
            let mut b = a.branch();
            let x = b.step(&TOKS[4..5]);
            assert_eq!(a.len(), 4);
            assert_eq!(a.step(&TOKS[4..5]), x);
        });
    }

    #[test]
    fn matches_f64_reference_f32_and_f16() {
        // order of summation: f32 products summed in ascending index order against an f64 reference
        check_vs_reference(0, 5e-4);
        check_vs_reference(1, 5e-4);
    }

    #[test]
    fn quantised_file_stays_close_to_reference() {
        // Q5_0 matrices: the activation may be quantised to 8 bits by the kernel, so a loose bar
        check_vs_reference(8, 0.2);
    }

    #[test]
    fn batch_prompt_equals_token_by_token_strictly() {
        with_synth(1, 11, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let enc = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 5);
            let mut a = dec.new_session(&enc);
            let la = a.step(&TOKS);
            let mut b = dec.new_session(&enc);
            let mut lb = Vec::new();
            for t in TOKS {
                lb = b.step(&[t]);
            }
            assert_eq!(la, lb, "logits must be bit-identical");
            assert_eq!(a.self_k, b.self_k, "K cache must be bit-identical");
            assert_eq!(a.self_v, b.self_v, "V cache must be bit-identical");
            assert_eq!(a.len(), TOKS.len());
            // a split into two calls is identical too
            let mut c = dec.new_session(&enc);
            c.step(&TOKS[..2]);
            assert_eq!(c.step(&TOKS[2..]), la);
        });
    }

    #[test]
    fn cached_equals_recomputed_and_reset_replays() {
        with_synth(0, 13, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let enc = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 9);
            let mut s = dec.new_session(&enc);
            s.step(&TOKS[..3]);
            let cached = s.step(&TOKS[3..4]);
            // a brand-new session fed all four tokens at once recomputes everything
            let fresh = dec.new_session(&enc).step(&TOKS[..4]);
            assert_eq!(cached, fresh);
            // reset keeps the cross-attention and forgets the sequence
            s.reset();
            assert_eq!(s.len(), 0);
            assert_eq!(s.step(&TOKS[..4]), fresh);
            // a different encoder output gives different logits (the cross-attention is used)
            let enc2 = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 10);
            let other = dec.new_session(&enc2).step(&TOKS[..4]);
            assert_ne!(other, fresh);
        });
    }

    #[test]
    fn embedding_row_matches_dequantised_tensor() {
        for ftype in [0, 1, 8] {
            with_synth(ftype, 17, |bin| {
                let emb = bin.tensor("decoder.token_embedding.weight").unwrap();
                let all = emb.to_f32();
                let d = emb.cols();
                for t in [0usize, 1, 77, 1234, 50258, bin.hp.n_vocab - 1] {
                    let mut row = vec![0f32; d];
                    emb_row(emb, t, &mut row);
                    assert_eq!(row, all[t * d..(t + 1) * d].to_vec(), "ftype {ftype} row {t}");
                }
                let mut z = vec![1f32; d];
                emb_row(emb, bin.hp.n_vocab + 5, &mut z);
                assert!(z.iter().all(|&v| v == 0.0), "out of range gives zeros");
            });
        }
    }

    #[test]
    fn context_overflow_and_empty_input_do_not_panic() {
        with_synth(0, 19, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let enc = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 1);
            let mut s = dec.new_session(&enc);
            assert!(s.step(&[]).is_empty());
            let too_long = vec![1u32; bin.hp.n_text_ctx + 1];
            assert!(s.step(&too_long).is_empty());
            assert_eq!(s.len(), 0);
            assert_eq!(s.step(&[1]).len(), bin.hp.n_vocab);
            // an id past the vocabulary is an all-zero embedding, not a panic
            assert_eq!(s.step(&[u32::MAX]).len(), bin.hp.n_vocab);
        });
    }

    #[test]
    fn loads_the_synthetic_model_and_reports_its_shape() {
        with_synth(0, 23, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            assert_eq!(dec.n_vocab(), bin.hp.n_vocab);
            assert_eq!(dec.n_ctx(), bin.hp.n_text_ctx);
        });
    }
}
