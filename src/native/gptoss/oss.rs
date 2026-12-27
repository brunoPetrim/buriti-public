//! gpt-oss in the own engine (D171, Phase B): loader helpers and the forward pass, as a child module of `model.rs` (same
//! pattern as `starcoder2.rs` and `qwen35.rs`, so it sees the private items of the model). The pure pieces (sink attention,
//! YaRN tables, clamped SwiGLU, router, Harmony) are in the sibling files; the format facts are in docs/GPT-OSS-SPEC.md.
//!
//! One path for one token and for a batch: `forward_oss` is `forward_batch_oss` with one token. The equality "batch ==
//! sequential, bytes of the KV cache included" is then a property of the kernels (1, 4 and 8 activations give identical
//! results, D153) and of the grouping by expert, and the tests check it with several chunkings.
//!
//! KV cache: every layer keeps the whole context (`ctx` positions); a sliding layer only READS the last 128 positions.
//! The ring buffer of 128 rows of the spec (section 11, item 4) is NOT implemented: it would save about 6 GB at the full
//! 131072 context, and nothing at the 2048 to 8192 the machine can hold anyway, and it would complicate the prefix reuse of
//! the slots (`reusable_prefix` cuts the cache by position).

use rayon::prelude::*;

use super::{moe_logits, rmsnorm, rope_cs, store_f16, ActCache, Model, Moe, MoeOss, Session};
use crate::native::gguf::Gguf;
use crate::native::gptoss::{attn::attend_group_sinks, moe::router_top_k, moe::swiglu_oai, planted, yarn::Yarn};
use crate::native::quant::dequant_row;

pub(crate) struct Oss {
    pub(crate) yarn: Yarn,
}

impl Oss {
    /// YaRN parameters from the file (`gpt-oss.rope.*`); `ext_factor` is 1 for the `yarn` scaling type (llama.cpp does the
    /// same) and `attn_factor` 1 (D169, spec 5.4: llama.cpp cancels its own log term and ggml applies it).
    pub(crate) fn from_gguf(g: &Gguf, key: &dyn Fn(&str) -> String, n_rot: usize, theta: f32, n_ctx_train: usize) -> Result<Oss, String> {
        let factor = g.f64(&key("rope.scaling.factor")).unwrap_or(1.0) as f32;
        if !(factor >= 1.0 && factor.is_finite()) {
            return Err("gpt-oss: invalid rope.scaling.factor".into());
        }
        let yarn_type = g.meta.get(&key("rope.scaling.type")).and_then(crate::native::gguf::Value::as_str) == Some("yarn");
        let n_ctx_orig = g.u64(&key("rope.scaling.original_context_length")).unwrap_or(n_ctx_train as u64) as usize;
        let y = Yarn {
            n_dims: n_rot,
            n_ctx_orig: n_ctx_orig.max(1),
            base: theta,
            freq_scale: 1.0 / factor,
            ext_factor: if yarn_type { 1.0 } else { 0.0 },
            attn_factor: 1.0,
            beta_fast: g.f64(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0) as f32,
            beta_slow: g.f64(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0) as f32,
            truncate: true,
        };
        Ok(Oss { yarn: y })
    }
}

/// The experts' activation, with two clamp defects available to the tests (6: the gate is not limited to 7; 15: the up value
/// is not limited). A symmetric clamp of the gate (the third thing that can go wrong) changes each activation by less than
/// 1e-4, so no logit can show it: only the unit test `gate_clamp_is_one_sided` in `moe.rs` pins that one.
#[inline]
fn act(g: f32, u: f32) -> f32 {
    if planted(6) {
        return g / (1.0 + (1.702f32 * -g).exp()) * (u.clamp(-7.0, 7.0) + 1.0);
    }
    if planted(15) {
        let x = g.min(7.0);
        return x / (1.0 + (1.702f32 * -x).exp()) * (u + 1.0);
    }
    swiglu_oai(g, u)
}

/// The experts a token uses, in expert-index order (the order of the sum, equal in every path): top-k of the biased router
/// logits (ties: the lower index), softmax over THOSE k (D169 spec 6).
fn oss_select(logits: &[f32], bias: &[f32], k: usize) -> Vec<(usize, f32)> {
    let zero;
    let bias = if planted(5) {
        zero = vec![0.0f32; bias.len()];
        &zero[..]
    } else {
        bias
    };
    let mut r = router_top_k(logits, bias, k);
    r.sort_by_key(|p| p.0);
    r
}

impl Model {
    /// One token at `pos`: the batch path with a batch of one.
    pub(super) fn forward_oss(&self, o: &Oss, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_oss(o, s, &[token], pos, want_logits)
    }

    /// MoE block of a gpt-oss layer for `n` tokens: grouped by expert (one `matmat` per expert and projection), biases on the
    /// router and on every expert projection, clamped SwiGLU, weighted sum in expert-index order.
    fn moe_batch_oss(&self, moe: &Moe, mo: &MoeOss, xn: &[f32], n: usize, out: &mut [f32]) {
        let c = &self.cfg;
        let (n_embd, n_ff) = (c.n_embd, c.n_ff);
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        for i in 0..n {
            let lg = moe_logits(&moe.gate_inp, &xn[i * n_embd..(i + 1) * n_embd]);
            for (e, w) in oss_select(&lg, &mo.router_b, c.n_expert_used) {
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
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * n_ff], vec![0.0f32; m * n_ff], vec![0.0f32; m * n_embd]);
            // defect 7: the up projection of the NEXT expert; defect 8: gate and up swapped
            let up_t = if planted(7) { &moe.experts[(e + 1) % c.n_expert].up } else { &x.up };
            if planted(8) {
                self.matmat(&x.up, &h, m, n_ff, &mut gate);
                self.matmat(&x.gate, &h, m, n_ff, &mut up);
            } else {
                self.matmat(&x.gate, &h, m, n_ff, &mut gate);
                self.matmat(up_t, &h, m, n_ff, &mut up);
            }
            let (gb, ub) = (&mo.gate_b[e * n_ff..(e + 1) * n_ff], &mo.up_b[e * n_ff..(e + 1) * n_ff]);
            gate.par_chunks_mut(n_ff).zip(up.par_chunks_mut(n_ff)).for_each(|(g, u)| {
                for k in 0..n_ff {
                    g[k] = act(g[k] + gb[k], u[k] + ub[k]);
                }
            });
            self.matmat(&x.down, &gate, m, n_embd, &mut down);
            if !planted(11) {
                let db = &mo.down_b[e * n_embd..(e + 1) * n_embd];
                for d in down.chunks_mut(n_embd) {
                    for (a, b) in d.iter_mut().zip(db) {
                        *a += b;
                    }
                }
            }
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, d) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * d;
                }
            }
        }
    }

    /// `tokens` at positions `start..start + n`; with `want_logits` the logits after the last one go to `s.logits`.
    pub(super) fn forward_batch_oss(&self, o: &Oss, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let (hd, n_head, n_kv, n_embd) = (c.head_dim, c.n_head, c.n_kv, c.n_embd);
        let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
        let group = n_head / n_kv;
        let mm = &self.gguf.mmap[..];
        let ctx = s.ctx;
        assert!(start + n <= ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab), "gpt-oss: position or token out of range");

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * q_dim];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        let mut att = vec![0.0f32; n * q_dim];
        let mut tmp = vec![0.0f32; n * n_embd];
        let scale = 1.0 / (hd as f32).sqrt(); // 1/sqrt(n_rot) = 0.125 for the real model (spec 5.1)

        // sin/cos of every rotary pair at every position of the batch (YaRN, magnitude factor included), once for all layers
        let half = c.n_rot / 2;
        let yarn = if planted(4) {
            Yarn { freq_scale: o.yarn.freq_scale * 2.0, ..o.yarn }
        } else if planted(14) {
            // defect 14: the magnitude factor 1 + 0.1 ln(32) is cancelled (what llama.cpp's own inverse would do if applied twice)
            Yarn { attn_factor: 1.0 / (1.0 + 0.1 * (1.0 / o.yarn.freq_scale).ln()), ..o.yarn }
        } else {
            o.yarn
        };
        let mut cs = vec![(0f32, 0f32); n * half];
        for i in 0..n {
            let (cos, sin) = yarn.cos_sin(start + i);
            for j in 0..half {
                cs[i * half + j] = (sin[j], cos[j]);
            }
        }

        for (li, l) in self.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            self.matmat(&l.wq, &xn, n, q_dim, &mut q);
            self.matmat(&l.wk, &xn, n, kv_dim, &mut kk);
            self.matmat(&l.wv, &xn, n, kv_dim, &mut vv);
            for i in 0..n {
                let pos = start + i;
                let (qi, ki, vi) = (&mut q[i * q_dim..(i + 1) * q_dim], &mut kk[i * kv_dim..(i + 1) * kv_dim], &mut vv[i * kv_dim..(i + 1) * kv_dim]);
                for (a, b) in qi.iter_mut().zip(&l.bq) {
                    *a += b;
                }
                for (a, b) in ki.iter_mut().zip(&l.bk) {
                    *a += b;
                }
                for (a, b) in vi.iter_mut().zip(&l.bv) {
                    *a += b;
                }
                let cs_i = &cs[i * half..(i + 1) * half];
                for h in 0..n_head {
                    rope_cs(&mut qi[h * hd..(h + 1) * hd], cs_i, false);
                }
                for h in 0..n_kv {
                    rope_cs(&mut ki[h * hd..(h + 1) * hd], cs_i, false);
                }
                store_f16(ki, &mut s.k[li][pos * kv_dim..(pos + 1) * kv_dim]);
                store_f16(vi, &mut s.v[li][pos * kv_dim..(pos + 1) * kv_dim]);
            }
            // causal mask: token i sees positions 0..=start+i, so writing the K/V of the whole batch first changes nothing.
            // Even layers slide: only the last `window` positions (the current one included) are read.
            let sliding = if planted(10) { !l.swa } else { l.swa };
            let window = if planted(3) { c.window + 1 } else { c.window };
            let (kc, vc) = (&s.k[li], &s.v[li]);
            let t_att = std::time::Instant::now();
            att.par_chunks_mut(group * hd).enumerate().for_each_init(
                || vec![0.0f32; group * ctx],
                |sc, (idx, out)| {
                    let (i, g) = (idx / n_kv, idx % n_kv);
                    let qg = &q[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                    let pos = start + i;
                    // defect 13 exists only for the second token of a batch: the equality test must see it
                    let w_i = if planted(13) && i == 1 { window + 1 } else { window };
                    let t0 = if sliding { (pos + 1).saturating_sub(w_i) } else { 0 };
                    attend_group_sinks(qg, &kc[t0 * kv_dim..], &vc[t0 * kv_dim..], pos - t0, g, group, hd, kv_dim, scale, &l.sinks[g * group..(g + 1) * group], sc, out);
                },
            );
            super::PH_NS[1].fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.matmat(&l.wo, &att, n, n_embd, &mut tmp);
            for (t, xr) in tmp.chunks_mut(n_embd).zip(x.chunks_mut(n_embd)) {
                if !planted(9) {
                    for (a, b) in t.iter_mut().zip(&l.bo) {
                        *a += b;
                    }
                }
                for (a, d) in xr.iter_mut().zip(t.iter()) {
                    *a += d;
                }
            }

            // MoE (`ffn_norm` of this layer is the file's `post_attention_norm`)
            for i in 0..n {
                rmsnorm(&mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            let moe = l.moe.as_ref().expect("gpt-oss layer without experts");
            let mo = moe.oss.as_ref().expect("gpt-oss layer without expert biases");
            self.moe_batch_oss(moe, mo, &xn, n, &mut tmp);
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += d;
            }
        }

        // A68: the hidden row of every token, for the pass that verifies a draft (the same call as the logits row below)
        if let Some(buf) = s.all_hidden.as_mut() {
            let at = buf.len();
            buf.resize(at + n * n_embd, 0.0);
            for i in 0..n {
                rmsnorm(&mut buf[at + i * n_embd..at + (i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &self.out_norm, c.eps);
            }
        }

        if want_logits {
            rmsnorm(&mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
        }
    }
}

// =====================================================================================================================
// Tests: a synthetic mini gpt-oss (same architecture string, tensor names and types as the real file, small dimensions,
// random weights). The reference is written from the spec with the Phase A float functions on the DEQUANTIZED weights; the
// engine must be close to it, far from every planted defect, and identical to itself for every chunking of the prefill.
// =====================================================================================================================
#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Mutex;

    use super::*;
    use crate::native::gguf::{Dtype, GgufBuilder, Value};
    use crate::native::gptoss::attn::{gqa_attention_ref, layer_is_sliding};
    use crate::native::gptoss::moe::{moe_block_ref, ExpertRef};
    use crate::native::gptoss::{yarn::rope_neox, PLANT};
    use crate::native::model::mxfp4_tests::encode_mxfp4;
    use crate::quantize::kernels::quantize_row;

    /// Planted defects are global: the tests that run the engine take turns.
    pub(crate) static LOCK: Mutex<()> = Mutex::new(());

    #[derive(Clone, Copy)]
    pub(crate) struct Spec {
        pub n_layer: usize,
        pub n_embd: usize,
        pub n_head: usize,
        pub n_kv: usize,
        pub hd: usize,
        pub n_ff: usize,
        pub n_expert: usize,
        pub used: usize,
        pub window: usize,
    }

    /// Q is wider than the residual stream (128 vs 64), 3 layers (sliding, full, sliding), a window of 4 positions.
    pub(crate) const MINI: Spec = Spec { n_layer: 3, n_embd: 64, n_head: 4, n_kv: 2, hd: 32, n_ff: 64, n_expert: 8, used: 3, window: 4 };

    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
        pub fn vec(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
            (0..n).map(|_| offset + scale * self.f()).collect()
        }
    }

    /// One tensor: GGUF dims (columns first), stored type, stored bytes and the values those bytes decode to.
    pub(crate) struct Tn {
        pub name: String,
        pub dims: Vec<usize>,
        pub dtype: Dtype,
        pub bytes: Vec<u8>,
        pub deq: Vec<f32>,
    }

    fn f32t(name: &str, dims: &[usize], v: Vec<f32>) -> Tn {
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tn { name: name.into(), dims: dims.to_vec(), dtype: Dtype::F32, bytes, deq: v }
    }

    /// `rows x cols` matrix (row-major) stored as Q8_0 or MXFP4, with its dequantized values.
    fn qt(name: &str, dims: &[usize], v: Vec<f32>, dtype: Dtype) -> Tn {
        let cols = dims[0];
        let bytes: Vec<u8> = match dtype {
            Dtype::Q8_0 => {
                let rs = crate::quantize::kernels::row_size(Dtype::Q8_0, cols);
                let mut out = vec![0u8; v.len() / cols * rs];
                for (r, o) in v.chunks(cols).zip(out.chunks_mut(rs)) {
                    quantize_row(Dtype::Q8_0, r, o);
                }
                out
            }
            Dtype::MXFP4 => encode_mxfp4(&v),
            _ => unreachable!(),
        };
        let mut deq = vec![0f32; v.len()];
        let rb = bytes.len() / (v.len() / cols);
        for (b, o) in bytes.chunks(rb).zip(deq.chunks_mut(cols)) {
            dequant_row(dtype, b, o);
        }
        Tn { name: name.into(), dims: dims.to_vec(), dtype, bytes, deq }
    }

    pub(crate) fn make_weights(sp: Spec, seed: u64, n_vocab: usize) -> Vec<Tn> {
        let mut r = Rng(seed);
        let (e, qd, kd, nf, ne) = (sp.n_embd, sp.n_head * sp.hd, sp.n_kv * sp.hd, sp.n_ff, sp.n_expert);
        let g = |fan_in: usize| 1.7 / (fan_in as f32).sqrt();
        let mut t = vec![
            qt("token_embd.weight", &[e, n_vocab], r.vec(e * n_vocab, 1.0, 0.0), Dtype::Q8_0),
            qt("output.weight", &[e, n_vocab], r.vec(e * n_vocab, 3.0 / (e as f32).sqrt(), 0.0), Dtype::Q8_0),
            f32t("output_norm.weight", &[e], r.vec(e, 0.2, 1.0)),
        ];
        for l in 0..sp.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            t.push(f32t(&p("attn_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
            t.push(qt(&p("attn_q.weight"), &[e, qd], r.vec(e * qd, g(e), 0.0), Dtype::Q8_0));
            t.push(f32t(&p("attn_q.bias"), &[qd], r.vec(qd, 0.4, 0.0)));
            t.push(qt(&p("attn_k.weight"), &[e, kd], r.vec(e * kd, g(e), 0.0), Dtype::Q8_0));
            t.push(f32t(&p("attn_k.bias"), &[kd], r.vec(kd, 0.4, 0.0)));
            t.push(qt(&p("attn_v.weight"), &[e, kd], r.vec(e * kd, g(e), 0.0), Dtype::Q8_0));
            t.push(f32t(&p("attn_v.bias"), &[kd], r.vec(kd, 0.4, 0.0)));
            t.push(qt(&p("attn_output.weight"), &[qd, e], r.vec(qd * e, g(qd), 0.0), Dtype::Q8_0));
            t.push(f32t(&p("attn_output.bias"), &[e], r.vec(e, 0.4, 0.0)));
            t.push(f32t(&p("attn_sinks.weight"), &[sp.n_head], r.vec(sp.n_head, 2.0, 0.0)));
            t.push(f32t(&p("post_attention_norm.weight"), &[e], r.vec(e, 0.2, 1.0)));
            t.push(f32t(&p("ffn_gate_inp.weight"), &[e, ne], r.vec(e * ne, 2.0 / (e as f32).sqrt(), 0.0)));
            t.push(f32t(&p("ffn_gate_inp.bias"), &[ne], r.vec(ne, 1.0, 0.0)));
            // gate and up pre-activations reach beyond +-7 (std about 6 and 4), so that both clamps of the SwiGLU act on real values
            t.push(qt(&p("ffn_gate_exps.weight"), &[e, nf, ne], r.vec(e * nf * ne, 6.0 * g(e), 0.0), Dtype::MXFP4));
            t.push(f32t(&p("ffn_gate_exps.bias"), &[nf, ne], r.vec(nf * ne, 0.5, 0.0)));
            t.push(qt(&p("ffn_up_exps.weight"), &[e, nf, ne], r.vec(e * nf * ne, 4.0 * g(e), 0.0), Dtype::MXFP4));
            t.push(f32t(&p("ffn_up_exps.bias"), &[nf, ne], r.vec(nf * ne, 0.5, 0.0)));
            t.push(qt(&p("ffn_down_exps.weight"), &[nf, e, ne], r.vec(nf * e * ne, g(nf), 0.0), Dtype::MXFP4));
            t.push(f32t(&p("ffn_down_exps.bias"), &[e, ne], r.vec(e * ne, 2.0, 0.0)));
        }
        t
    }

    /// Byte-level vocabulary (GPT-2 table) + the Harmony control tokens, ids 256..=263 (see the tokenizer tests).
    pub(crate) fn fake_vocab() -> (Vec<String>, Vec<i64>, Vec<String>) {
        let mut vocab: Vec<String> = Vec::new();
        for b in 0..=255u32 {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            vocab.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
        }
        let mut n = 0u32;
        for slot in vocab.iter_mut() {
            if slot.is_empty() {
                *slot = char::from_u32(256 + n).unwrap().to_string();
                n += 1;
            }
        }
        let mut types = vec![1i64; 256];
        for t in ["<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>", "<|constrain|>", "<|endoftext|>"] {
            vocab.push(t.to_string());
            types.push(3);
        }
        (vocab, types, Vec::new())
    }

    /// Metadata of the mini model; `vocab` = (tokens, types, merges, chat template).
    pub(crate) fn meta(sp: Spec, vocab: (Vec<String>, Vec<i64>, Vec<String>), template: &str) -> Vec<(String, Value)> {
        let u = |k: &str, v: usize| (format!("gpt-oss.{k}"), Value::U(v as u64));
        let (tokens, types, merges) = vocab;
        let mut m = vec![
            ("general.architecture".to_string(), Value::S("gpt-oss".into())),
            ("general.name".to_string(), Value::S("mini-gpt-oss".into())),
            ("general.file_type".to_string(), Value::U(38)),
            ("general.quantization_version".to_string(), Value::U(2)),
            u("block_count", sp.n_layer),
            u("context_length", 131072),
            u("embedding_length", sp.n_embd),
            u("feed_forward_length", sp.n_ff),
            u("expert_feed_forward_length", sp.n_ff),
            u("attention.head_count", sp.n_head),
            u("attention.head_count_kv", sp.n_kv),
            u("attention.key_length", sp.hd),
            u("attention.value_length", sp.hd),
            u("attention.sliding_window", sp.window),
            u("expert_count", sp.n_expert),
            u("expert_used_count", sp.used),
            ("gpt-oss.attention.layer_norm_rms_epsilon".to_string(), Value::F(1e-5f32 as f64)),
            ("gpt-oss.rope.freq_base".to_string(), Value::F(150000.0)),
            ("gpt-oss.rope.scaling.type".to_string(), Value::S("yarn".into())),
            ("gpt-oss.rope.scaling.factor".to_string(), Value::F(32.0)),
            u("rope.scaling.original_context_length", 4096),
            ("tokenizer.ggml.model".to_string(), Value::S("gpt2".into())),
            ("tokenizer.ggml.pre".to_string(), Value::S("gpt-4o".into())),
            ("tokenizer.ggml.tokens".to_string(), Value::A(tokens.iter().cloned().map(Value::S).collect())),
            ("tokenizer.ggml.token_type".to_string(), Value::A(types.iter().map(|t| Value::I(*t)).collect())),
            ("tokenizer.ggml.merges".to_string(), Value::A(merges.into_iter().map(Value::S).collect())),
            ("tokenizer.chat_template".to_string(), Value::S(template.into())),
        ];
        let id = |name: &str| tokens.iter().position(|t| t == name).unwrap_or(0) as u64;
        m.push(("tokenizer.ggml.bos_token_id".to_string(), Value::U(id("<|startoftext|>"))));
        m.push(("tokenizer.ggml.eos_token_id".to_string(), Value::U(id("<|return|>"))));
        m.push(("tokenizer.ggml.padding_token_id".to_string(), Value::U(id("<|endoftext|>"))));
        m
    }

    pub(crate) fn build(meta: &[(String, Value)], tensors: &[Tn]) -> crate::native::gguf::Gguf {
        let mut b = GgufBuilder::with_capacity(0);
        for (k, v) in meta {
            b.set(k, v.clone());
        }
        for t in tensors {
            b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
        }
        b.finish()
    }

    /// Writes a real GGUF file (version 3, alignment 32) so that llama.cpp can load the same model.
    pub(crate) fn write_file(meta: &[(String, Value)], tensors: &[Tn], path: &std::path::Path) {
        fn s(b: &mut Vec<u8>, v: &str) {
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        fn val(b: &mut Vec<u8>, v: &Value) -> u32 {
            match v {
                Value::U(x) if *x <= u32::MAX as u64 => {
                    b.extend((*x as u32).to_le_bytes());
                    4
                }
                Value::U(x) => {
                    b.extend(x.to_le_bytes());
                    10
                }
                Value::I(x) => {
                    b.extend((*x as i32).to_le_bytes());
                    5
                }
                Value::F(x) => {
                    b.extend((*x as f32).to_le_bytes());
                    6
                }
                Value::B(x) => {
                    b.push(*x as u8);
                    7
                }
                Value::S(x) => {
                    s(b, x);
                    8
                }
                Value::A(_) | Value::N(_) => unreachable!("nested array"),
            }
        }
        let mut kv = Vec::new();
        for (k, v) in meta {
            s(&mut kv, k);
            match v {
                Value::A(items) => {
                    kv.extend(9u32.to_le_bytes());
                    let mut body = Vec::new();
                    let mut ty = 8u32;
                    for it in items {
                        ty = val(&mut body, it);
                    }
                    kv.extend(ty.to_le_bytes());
                    kv.extend((items.len() as u64).to_le_bytes());
                    kv.extend(body);
                }
                other => {
                    let mut body = Vec::new();
                    let ty = val(&mut body, other);
                    kv.extend(ty.to_le_bytes());
                    kv.extend(body);
                }
            }
        }
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((meta.len() as u64).to_le_bytes());
        b.extend(kv);
        let mut off = 0u64;
        for t in tensors {
            s(&mut b, &t.name);
            b.extend((t.dims.len() as u32).to_le_bytes());
            t.dims.iter().for_each(|d| b.extend((*d as u64).to_le_bytes()));
            b.extend(t.dtype.ggml_id().to_le_bytes());
            b.extend(off.to_le_bytes());
            off += (t.bytes.len() as u64).div_ceil(32) * 32;
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        for t in tensors {
            b.extend(&t.bytes);
            b.resize(b.len().div_ceil(32) * 32, 0);
        }
        std::fs::write(path, &b).unwrap();
    }

    pub(crate) fn mini_model(sp: Spec, seed: u64, repack: bool) -> (Model, Vec<Tn>) {
        let vocab = fake_vocab();
        let nv = vocab.0.len();
        let w = make_weights(sp, seed, nv);
        let g = build(&meta(sp, vocab, "<|start|>x<|channel|>final<|message|>y<|end|>"), &w);
        (Model::from_gguf(g, repack).expect("load the synthetic gpt-oss"), w)
    }

    // ---------------------------------------------------------------------------------------------- reference

    fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
        let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ss + 1e-5f32).sqrt();
        x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
    }

    fn mv(w: &[f32], x: &[f32], b: &[f32]) -> Vec<f32> {
        w.chunks_exact(x.len()).zip(b).map(|(row, bb)| row.iter().zip(x).map(|(a, c)| a * c).sum::<f32>() + bb).collect()
    }

    fn gv<'a>(m: &HashMap<&str, &'a Vec<f32>>, n: &str) -> &'a Vec<f32> {
        m[n]
    }

    /// Logits after the last token, from the spec and the Phase A references, on the dequantized weights, in f32.
    pub(crate) fn ref_logits(sp: Spec, w: &[Tn], toks: &[u32]) -> Vec<f32> {
        let get: HashMap<&str, &Vec<f32>> = w.iter().map(|t| (t.name.as_str(), &t.deq)).collect();
        let g = |n: &str| gv(&get, n);
        let (e, qd, kd, nf) = (sp.n_embd, sp.n_head * sp.hd, sp.n_kv * sp.hd, sp.n_ff);
        let yarn = Yarn { n_dims: sp.hd, n_ctx_orig: 4096, base: 150000.0, freq_scale: 1.0 / 32.0, ext_factor: 1.0, attn_factor: 1.0, beta_fast: 32.0, beta_slow: 1.0, truncate: true };
        let mut kc: Vec<Vec<f32>> = vec![Vec::new(); sp.n_layer];
        let mut vc: Vec<Vec<f32>> = vec![Vec::new(); sp.n_layer];
        let mut last = Vec::new();
        for (pos, &tok) in toks.iter().enumerate() {
            let mut x: Vec<f32> = g("token_embd.weight")[tok as usize * e..(tok as usize + 1) * e].to_vec();
            let (cos, sin) = yarn.cos_sin(pos);
            for l in 0..sp.n_layer {
                let p = |s: &str| format!("blk.{l}.{s}");
                let a = rms(&x, g(&p("attn_norm.weight")));
                let mut q = mv(g(&p("attn_q.weight")), &a, g(&p("attn_q.bias")));
                let mut k = mv(g(&p("attn_k.weight")), &a, g(&p("attn_k.bias")));
                let v = mv(g(&p("attn_v.weight")), &a, g(&p("attn_v.bias")));
                q.chunks_mut(sp.hd).for_each(|h| rope_neox(h, &cos, &sin));
                k.chunks_mut(sp.hd).for_each(|h| rope_neox(h, &cos, &sin));
                kc[l].extend(&k);
                vc[l].extend(&v);
                let window = if layer_is_sliding(l) { sp.window } else { 0 };
                let o = gqa_attention_ref(&q, &kc[l], &vc[l], g(&p("attn_sinks.weight")), pos + 1, sp.n_head, sp.n_kv, sp.hd, 1.0 / (sp.hd as f32).sqrt(), window);
                let proj = mv(g(&p("attn_output.weight")), &o, g(&p("attn_output.bias")));
                x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
                let m = rms(&x, g(&p("post_attention_norm.weight")));
                let (gw, uw, dw) = (g(&p("ffn_gate_exps.weight")), g(&p("ffn_up_exps.weight")), g(&p("ffn_down_exps.weight")));
                let (gb, ub, db) = (g(&p("ffn_gate_exps.bias")), g(&p("ffn_up_exps.bias")), g(&p("ffn_down_exps.bias")));
                let experts: Vec<ExpertRef> = (0..sp.n_expert)
                    .map(|i| ExpertRef {
                        gate: &gw[i * nf * e..(i + 1) * nf * e],
                        gate_b: &gb[i * nf..(i + 1) * nf],
                        up: &uw[i * nf * e..(i + 1) * nf * e],
                        up_b: &ub[i * nf..(i + 1) * nf],
                        down: &dw[i * e * nf..(i + 1) * e * nf],
                        down_b: &db[i * e..(i + 1) * e],
                    })
                    .collect();
                let moe = moe_block_ref(&m, g(&p("ffn_gate_inp.weight")), g(&p("ffn_gate_inp.bias")), sp.used, &experts, nf);
                x.iter_mut().zip(&moe).for_each(|(a, b)| *a += b);
            }
            if pos + 1 == toks.len() {
                let xn = rms(&x, g("output_norm.weight"));
                let nv = g("output.weight").len() / e;
                last = (0..nv).map(|r| g("output.weight")[r * e..(r + 1) * e].iter().zip(&xn).map(|(a, b)| a * b).sum()).collect();
            }
        }
        let _ = (qd, kd);
        last
    }

    pub(crate) fn toks(n: usize, seed: u32) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
    }

    fn run_seq(m: &Model, t: &[u32]) -> Session {
        let mut s = m.new_session(64);
        for (i, &x) in t.iter().enumerate() {
            m.forward(&mut s, x, i, i + 1 == t.len());
        }
        s
    }

    fn run_chunks(m: &Model, t: &[u32], chunks: &[usize]) -> Session {
        let mut s = m.new_session(64);
        let mut i = 0;
        for (k, &c) in chunks.iter().enumerate() {
            let end = (i + c).min(t.len());
            m.forward_batch(&mut s, &t[i..end], i, k == chunks.len() - 1 && end == t.len());
            i = end;
        }
        assert_eq!(i, t.len());
        s
    }

    fn diff(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max)
    }

    fn with_plant<R>(id: u32, f: impl FnOnce() -> R) -> R {
        PLANT.store(id, Relaxed);
        let r = f();
        PLANT.store(0, Relaxed);
        r
    }

    #[test]
    fn the_loader_reads_the_gpt_oss_layout() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (m, _) = mini_model(MINI, 5, false);
        let c = &m.cfg;
        assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.n_expert_used, c.window), (3, 64, 4, 2, 32, 64, 8, 3, 4));
        assert!(m.oss.is_some());
        let y = &m.oss.as_ref().unwrap().yarn;
        assert_eq!((y.n_dims, y.n_ctx_orig, y.ext_factor, y.attn_factor), (32, 4096, 1.0, 1.0));
        assert_eq!(y.freq_scale, 1.0 / 32.0);
        assert_eq!(y.base, 150000.0);
        // even layers slide, odd layers do not
        assert_eq!(m.layers.iter().map(|l| l.swa).collect::<Vec<_>>(), [true, false, true]);
        for l in &m.layers {
            assert_eq!((l.sinks.len(), l.bo.len(), l.bq.len(), l.bk.len(), l.bv.len()), (4, 64, 128, 64, 64));
            assert!(l.post_attn_norm.is_empty(), "Gemma's post-attention norm must stay off: post_attention_norm is the pre-MoE norm here");
            assert_eq!(l.ffn_norm.len(), 64);
            let moe = l.moe.as_ref().unwrap();
            assert_eq!(moe.experts.len(), 8);
            let mo = moe.oss.as_ref().unwrap();
            assert_eq!((mo.router_b.len(), mo.gate_b.len(), mo.down_b.len()), (8, 8 * 64, 8 * 64));
            // MXFP4 experts sliced per expert: 64 rows of 2 blocks of 17 bytes
            assert_eq!((moe.experts[3].gate.rows, moe.experts[3].gate.row_bytes, moe.experts[3].gate.dtype), (64, 34, Dtype::MXFP4));
            assert_eq!(moe.experts[3].gate.off, moe.experts[0].gate.off + 3 * 64 * 34);
        }
        // the Harmony tokenizer came with the architecture
        assert!(m.tok.harmony_ids().is_some());
    }

    /// The engine against the spec's float references. Quantisation noise (Q8_0 weights, int8 activations, MXFP4 experts,
    /// f16 KV cache) is the only difference allowed.
    #[test]
    fn engine_matches_the_spec_reference() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (seed, n) in [(7u64, 14usize), (11, 9)] {
            let (m, w) = mini_model(MINI, seed, false);
            let t = toks(n, seed as u32);
            let want = ref_logits(MINI, &w, &t);
            let mx = want.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
            let one = run_seq(&m, &t);
            let batch = run_chunks(&m, &t, &[5, n - 5]);
            let (d1, d2) = (diff(&one.logits, &want), diff(&batch.logits, &want));
            eprintln!("seed {seed}: max |logit| {mx:.2}, one-token path {d1:.4}, batch path {d2:.4}");
            assert!(d1 < 0.05 * mx, "one token at a time is far from the reference: {d1} (max logit {mx})");
            assert!(d2 < 0.05 * mx, "batch is far from the reference: {d2}");
            let top = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(top(&one.logits), top(&want), "the best token differs");
        }
    }

    /// Principle 3: each defect planted in one operation must push the engine far away from the reference.
    #[test]
    fn planted_bugs_are_caught_by_the_reference() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (m, w) = mini_model(MINI, 7, false);
        let t = toks(14, 7);
        let want = ref_logits(MINI, &w, &t);
        let mx = want.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
        let clean = diff(&run_seq(&m, &t).logits, &want);
        let names = [
            (1, "sink sign flipped"),
            (2, "sinks left out of the softmax"),
            (3, "sliding window one position too wide (off by one)"),
            (14, "YaRN magnitude factor 1 + 0.1 ln(32) cancelled"),
            (5, "router bias missing"),
            (6, "SwiGLU gate not limited to 7"),
            (15, "SwiGLU up value not clamped"),
            (7, "up projection read from the next expert (slice offset)"),
            (8, "gate and up swapped"),
            (9, "attention output bias missing"),
            (10, "even and odd layers swapped (which ones slide)"),
            (11, "down-projection expert bias dropped"),
        ];
        let mut missed = Vec::new();
        for (id, what) in names {
            let d = with_plant(id, || diff(&run_seq(&m, &t).logits, &want));
            eprintln!("defect {id} ({what}): {d:.4} vs clean {clean:.4} (max logit {mx:.2})");
            if !(d > 2.5 * clean.max(0.002 * mx) && d > 0.01 * mx) {
                missed.push(what);
            }
        }
        assert!(missed.is_empty(), "defects NOT detected: {missed:?} (clean diff {clean})");
    }

    /// The YaRN frequency factor only matters at long positions (the high pairs turn very slowly), so this test runs 600 tokens
    /// through the mini model: the engine must stay close to the reference, and a wrong factor (x2) must not.
    #[test]
    fn yarn_factor_is_detected_at_long_positions() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (m, w) = mini_model(MINI, 9, false);
        let t = toks(600, 5);
        let want = ref_logits(MINI, &w, &t);
        let mx = want.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
        let run = || {
            let mut s = m.new_session(700);
            let mut i = 0;
            while i < t.len() {
                let end = (i + 50).min(t.len());
                m.forward_batch(&mut s, &t[i..end], i, end == t.len());
                i = end;
            }
            s.logits
        };
        let clean = diff(&run(), &want);
        let bad = with_plant(4, || diff(&run(), &want));
        eprintln!("600 tokens: max |logit| {mx:.2}, clean {clean:.4}, YaRN factor x2 {bad:.4}");
        assert!(clean < 0.05 * mx, "the engine is far from the reference at 600 positions: {clean}");
        assert!(bad > 2.5 * clean.max(0.002 * mx) && bad > 0.01 * mx, "a wrong YaRN factor was NOT detected at long positions (diff {bad}, clean {clean})");
    }

    /// Principle 1: the prefill in batches is identical to token by token, logits and the bytes of the KV cache.
    fn strict(m: &Model, t: &[u32]) -> (bool, bool) {
        let seq = run_seq(m, t);
        let kv = MINI.n_kv * MINI.hd;
        let (mut l_eq, mut kv_eq) = (true, true);
        for p in [&[14usize][..], &[8, 6], &[5, 5, 4], &[1, 13], &[4, 4, 4, 2], &[13, 1]] {
            let b = run_chunks(m, t, p);
            l_eq &= b.logits.iter().zip(&seq.logits).all(|(a, c)| a.to_bits() == c.to_bits());
            let (bk, bv) = b.kv();
            let (sk, sv) = seq.kv();
            kv_eq &= (0..MINI.n_layer).all(|l| bk[l][..t.len() * kv] == sk[l][..t.len() * kv] && bv[l][..t.len() * kv] == sv[l][..t.len() * kv]);
        }
        (l_eq, kv_eq)
    }

    #[test]
    fn batch_equals_sequential_strictly_with_and_without_repack() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for repack in [false, true] {
            let (m, _) = mini_model(MINI, 21, repack);
            let (l, kv) = strict(&m, &toks(14, 3));
            assert!(l, "batch logits differ bit for bit from token by token (repack {repack})");
            assert!(kv, "batch KV bytes differ from token by token (repack {repack})");
        }
    }

    #[test]
    fn the_strict_equality_has_teeth() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (m, _) = mini_model(MINI, 21, false);
        let (l, kv) = with_plant(13, || strict(&m, &toks(14, 3)));
        assert!(!(l && kv), "a defect that only exists in multi-token batches was NOT detected by the equality test");
    }

    /// Diagnostic (ignored): writes the mini model as a GGUF file that carries the REAL vocabulary, merges and chat template of
    /// the gpt-oss 20B file, so that llama.cpp loads it in seconds and `tools/compare-tokens.ps1` / `compare-logits.ps1` can compare
    /// both engines on token ids, the chat template and logits without the 12 GB file. Needs BURITI_GPTOSS_DATA (a folder with
    /// h2.json = tools/gguf-header.js output and v2.json = its --vocab output) and BURITI_GPTOSS_OUT (the file to write).
    #[test]
    #[ignore]
    fn write_mini_gguf_with_the_real_vocabulary() {
        let dir = std::path::PathBuf::from(std::env::var("BURITI_GPTOSS_DATA").expect("BURITI_GPTOSS_DATA"));
        let out = std::path::PathBuf::from(std::env::var("BURITI_GPTOSS_OUT").expect("BURITI_GPTOSS_OUT"));
        let seed: u64 = std::env::var("BURITI_GPTOSS_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(2024);
        let h: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("h2.json")).unwrap()).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("v2.json")).unwrap()).unwrap();
        let strs = |x: &serde_json::Value| x.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect::<Vec<_>>();
        let tokens = strs(&v["tokens"]);
        let types: Vec<i64> = v["types"].as_array().unwrap().iter().map(|t| t.as_i64().unwrap()).collect();
        let merges = strs(&v["merges"]);
        let template = h["meta"]["tokenizer.chat_template"].as_str().unwrap().to_string();
        let nv = tokens.len();
        let w = make_weights(MINI, seed, nv);
        let mut m = meta(MINI, (tokens, types, merges), &template);
        // the real file names these ids; the helper looks them up by text and falls back to 0 for the BOS (not in the list)
        for (k, id) in [("tokenizer.ggml.bos_token_id", 199998u64), ("tokenizer.ggml.eos_token_id", 200002), ("tokenizer.ggml.padding_token_id", 199999)] {
            m.retain(|(kk, _)| kk != k);
            m.push((k.to_string(), Value::U(id)));
        }
        write_file(&m, &w, &out);
        eprintln!("wrote {} ({} tensors, vocabulary {nv})", out.display(), w.len());
    }

    /// Diagnostic (ignored): ONE model load, several texts. Prints `IDS k ...` and `TOP k id logprob` (top 20) for each text of the JSON
    /// list BURITI_TEST_FILE, like `dump_logits` does for one text, then greedy-decodes BURITI_GPTOSS_GEN tokens (default 8) after the
    /// first text and prints the time per token (`GEN ...`). For the 12 GB file, where a load per text would take minutes each.
    #[test]
    #[ignore]
    fn dump_logits_multi() {
        let path = std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL");
        let file = std::env::var("BURITI_TEST_FILE").expect("BURITI_TEST_FILE");
        let texts: Vec<String> = serde_json::from_slice::<Vec<String>>(&std::fs::read(file).unwrap()).unwrap();
        let t_load = std::time::Instant::now();
        let m = Model::load(std::path::Path::new(&path)).expect("load the model");
        eprintln!("LOAD {:.1}s", t_load.elapsed().as_secs_f64());
        let gen_n: usize = std::env::var("BURITI_GPTOSS_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        for (k, text) in texts.iter().enumerate() {
            let ids = m.tok.encode_plain(text);
            let mut s = m.new_session((ids.len() + gen_n + 16).max(512));
            let t0 = std::time::Instant::now();
            let mut i = 0;
            while i < ids.len() {
                let end = (i + 32).min(ids.len());
                m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
                i = end;
            }
            let pre = t0.elapsed().as_secs_f64();
            let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
            let mut idx: Vec<usize> = (0..s.logits.len()).collect();
            idx.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
            println!("IDS {k} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            for &t in idx.iter().take(20) {
                println!("TOP {k} {t} {:.5}", s.logits[t] - lse);
            }
            eprintln!("PREFILL {k}: {} tokens in {pre:.1}s ({:.2} tok/s)", ids.len(), ids.len() as f64 / pre.max(1e-3));
            if k == 0 && gen_n > 0 {
                let mut out = Vec::new();
                let mut next = idx[0] as u32;
                let t1 = std::time::Instant::now();
                for _ in 0..gen_n {
                    out.push(next);
                    let pos = ids.len() + out.len() - 1;
                    m.forward(&mut s, next, pos, true);
                    next = s.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                }
                let dt = t1.elapsed().as_secs_f64();
                println!("GEN {}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
                eprintln!("GEN: {gen_n} tokens in {dt:.1}s ({:.3} tok/s)", gen_n as f64 / dt.max(1e-3));
            }
        }
    }
}
