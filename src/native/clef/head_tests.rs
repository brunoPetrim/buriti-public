//! Tests of the Clef joint schema head on a tiny synthetic head (seeded random weights, hidden size 32, width 32, 4 heads, 2
//! routing layers and 2 decoder layers): a naive f64 reference written for the test (per-row vectors and plain loops, nothing shared
//! with `head.rs` but the types), the same weights stored as F32 and as the mix of the real Clef-Flash file (Q8_0 matrices, F16
//! token types, BF16 `scorer_out`), the invariants the head really has (and the one it does NOT have), the loader refusals and a
//! planted defect for every piece of the head (`BURITI_PLANT_A40_CLEF=<n>`; the table is in `tools/plants.js`):
//!
//!  1 LayerNorm epsilon      2 head count halved      3 decoder cross-attention reads the fields     4 residual gate dropped
//!  5 softmax over all the questions                  6 lexical prior dropped                        7 global vector = first position
//!  8 attention scale 1/sqrt(width)                   9 prior and joint scales swapped              10 type embedding shifted
//! 11 span end one too far                           12 option LayerNorm skipped                   13 |f - o| feature without abs
//! 14 ReLU instead of GELU                           15 routing FFN residual dropped               16 hidden LayerNorm skipped
//! 17 routing memory LayerNorm skipped               18 anchor without the global vector           19 log-scale clamp dropped
//! 20 option-summary softmax without 1/sqrt(width)
//!
//! The reference repeats MY reading of `joint_schema_model.py`: it proves the port, not the reading (D421). The check against
//! llama.cpp on the real file is still to be done.

use super::head::ClefHead;
use super::types::*;
use super::PLANT_TEST;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

/// The planted defects are global: the tests of the head take turns.
static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Puts the in-process plant back to 0 even when the test panics.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        PLANT_TEST.store(0, Relaxed);
    }
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0 // [-1, 1)
}

#[derive(Clone, Copy)]
struct Dims {
    h: usize,
    w: usize,
    ff: usize,
    heads: usize,
    routing: usize,
    layers: usize,
}
/// Every size a multiple of 32, so that the matrices can be Q8_0 too.
const TINY: Dims = Dims { h: 32, w: 32, ff: 64, heads: 4, routing: 2, layers: 2 };

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Mat,
    Vec,
}

struct T {
    name: String,
    dims: Vec<usize>, // GGUF: dims[0] = columns
    vals: Vec<f32>,
    kind: Kind,
}

fn mat(out: &mut Vec<T>, s: &mut u64, name: &str, rows: usize, cols: usize) {
    let k = 1.7 / (cols as f32).sqrt();
    out.push(T { name: name.into(), dims: vec![cols, rows], vals: (0..rows * cols).map(|_| lcg(s) * k).collect(), kind: Kind::Mat });
}

fn vecf(out: &mut Vec<T>, s: &mut u64, name: &str, n: usize, base: f32, amp: f32) {
    out.push(T { name: name.into(), dims: vec![n], vals: (0..n).map(|_| base + lcg(s) * amp).collect(), kind: Kind::Vec });
}

fn lin(out: &mut Vec<T>, s: &mut u64, base: &str, rows: usize, cols: usize) {
    mat(out, s, &format!("{base}.weight"), rows, cols);
    vecf(out, s, &format!("{base}.bias"), rows, 0.0, 0.1);
}

fn norm(out: &mut Vec<T>, s: &mut u64, base: &str, n: usize) {
    vecf(out, s, &format!("{base}.weight"), n, 1.0, 0.3);
    vecf(out, s, &format!("{base}.bias"), n, 0.0, 0.2);
}

fn attn(out: &mut Vec<T>, s: &mut u64, base: &str, w: usize) {
    for x in ["q", "k", "v", "o"] {
        lin(out, s, &format!("{base}_{x}"), w, w);
    }
}

/// Every tensor of a Clef-Flash head, under the names of the real file (the dump of `Clef-Flash-Q4_K_M.gguf`).
fn make_weights(d: Dims, seed: u64, scales: [f32; 3]) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    for i in 0..d.routing {
        let p = format!("dec.blk.{i}");
        attn(&mut out, &mut s, &format!("{p}.cross_attn"), d.w);
        norm(&mut out, &mut s, &format!("{p}.cross_attn_norm"), d.w);
        norm(&mut out, &mut s, &format!("{p}.cross_attn_norm_kv"), d.w);
        norm(&mut out, &mut s, &format!("{p}.ffn_norm"), d.w);
        lin(&mut out, &mut s, &format!("{p}.ffn_up"), d.ff, d.w);
        lin(&mut out, &mut s, &format!("{p}.ffn_down"), d.w, d.ff);
    }
    for j in 0..d.layers {
        let p = format!("dec.blk.{}", d.routing + j);
        attn(&mut out, &mut s, &format!("{p}.attn"), d.w);
        norm(&mut out, &mut s, &format!("{p}.attn_norm"), d.w);
        attn(&mut out, &mut s, &format!("{p}.cross_attn"), d.w);
        norm(&mut out, &mut s, &format!("{p}.cross_attn_norm"), d.w);
        norm(&mut out, &mut s, &format!("{p}.ffn_norm"), d.w);
        lin(&mut out, &mut s, &format!("{p}.ffn_up"), d.ff, d.w);
        lin(&mut out, &mut s, &format!("{p}.ffn_down"), d.w, d.ff);
    }
    norm(&mut out, &mut s, "decision.hidden_norm", d.h);
    norm(&mut out, &mut s, "decision.field_norm", d.w);
    norm(&mut out, &mut s, "decision.option_norm", d.w);
    norm(&mut out, &mut s, "decision.option_summary_norm", d.w);
    for x in ["proj_global", "proj_memory", "proj_option_context", "proj_option_lexical", "proj_option_question", "proj_question"] {
        mat(&mut out, &mut s, &format!("decision.{x}.weight"), d.w, d.h);
    }
    lin(&mut out, &mut s, "decision.scorer", d.w, 4 * d.w);
    mat(&mut out, &mut s, "decision.scorer_out.weight", 1, d.w);
    out.last_mut().unwrap().dims = vec![d.w]; // one-dimensional in the real file (BF16)
    out.push(T { name: "decision.scorer_out.bias".into(), dims: vec![1], vals: vec![0.15], kind: Kind::Vec });
    out.push(T { name: "decision.scales".into(), dims: vec![3], vals: scales.to_vec(), kind: Kind::Vec });
    out.push(T { name: "token_types.weight".into(), dims: vec![d.w, 3], vals: (0..3 * d.w).map(|_| lcg(&mut s) * 0.5).collect(), kind: Kind::Vec });
    out
}

// ------------------------------------------------------------------ storage types

fn f16_bits(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign; // below the normal range: flushed (the tests never get here)
    }
    assert!(e < 31, "f16 overflow");
    let m = b & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn f16_val(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 {
        -v
    } else {
        v
    }
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Q8_0 blocks (`f16 d`, 32 `i8`): the bytes and the values they decode to.
fn q8_encode(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, mut deq) = (Vec::new(), Vec::new());
    for blk in vals.chunks(32) {
        let amax = blk.iter().fold(0f32, |m, &x| m.max(x.abs()));
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let dh = f16_bits(d);
        let dv = f16_val(dh);
        bytes.extend(dh.to_le_bytes());
        for &x in blk {
            let q = (x * id).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q as u8);
            deq.push(dv * q as f32);
        }
    }
    (bytes, deq)
}

#[derive(Clone, Copy, PartialEq)]
enum Store {
    /// everything F32
    F32,
    /// the mix of the real Q4_K_M file: matrices Q8_0, `scorer_out.weight` BF16, `token_types.weight` F16, the rest F32
    Real,
}

/// What `build` can break on purpose.
#[derive(Default)]
struct Breaks {
    skip: Option<&'static str>,
    dims: Option<(&'static str, Vec<usize>)>,
    heads: Option<u64>,
    no_arch_keys: bool,
}

/// The GGUF of the head and the values the file decodes to (what the reference reads).
fn build(d: Dims, w: &[T], store: Store, br: &Breaks) -> (Gguf, HashMap<String, Vec<f64>>) {
    let mut b = GgufBuilder::with_capacity(0);
    b.set("general.architecture", Value::S("clef".into()));
    if !br.no_arch_keys {
        b.set("clef.embedding_length", Value::U(d.h as u64));
        b.set("clef.decision.block_count", Value::U(d.layers as u64));
        b.set("clef.decision.routing_block_count", Value::U(d.routing as u64));
        b.set("clef.decision.head_count", Value::U(br.heads.unwrap_or(d.heads as u64)));
    }
    let mut reference = HashMap::new();
    for t in w {
        if br.skip == Some(t.name.as_str()) {
            continue;
        }
        let dims = match &br.dims {
            Some((n, dm)) if *n == t.name => dm.clone(),
            _ => t.dims.clone(),
        };
        let (dtype, bytes, deq): (Dtype, Vec<u8>, Vec<f32>) = if store == Store::Real && t.kind == Kind::Mat && t.name != "decision.scorer_out.weight" {
            let (bytes, deq) = q8_encode(&t.vals);
            (Dtype::Q8_0, bytes, deq)
        } else if store == Store::Real && t.name == "decision.scorer_out.weight" {
            let bits: Vec<u16> = t.vals.iter().map(|&x| bf16_bits(x)).collect();
            (Dtype::BF16, bits.iter().flat_map(|b| b.to_le_bytes()).collect(), bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
        } else if store == Store::Real && t.name == "token_types.weight" {
            let bits: Vec<u16> = t.vals.iter().map(|&x| f16_bits(x)).collect();
            (Dtype::F16, bits.iter().flat_map(|b| b.to_le_bytes()).collect(), bits.iter().map(|&b| f16_val(b)).collect())
        } else {
            (Dtype::F32, t.vals.iter().flat_map(|v| v.to_le_bytes()).collect(), t.vals.clone())
        };
        b.add_tensor(&t.name, &dims, dtype, &bytes).unwrap();
        reference.insert(t.name.clone(), deq.iter().map(|&v| v as f64).collect());
    }
    (b.finish(), reference)
}

// ------------------------------------------------------------------ the naive f64 reference

struct R {
    d: Dims,
    m: HashMap<String, Vec<f64>>,
    /// (prior, joint, gate) raw scalars, read in the order the Python registers them
    scales: [f64; 3],
}

impl R {
    fn v(&self, name: &str) -> &[f64] {
        &self.m[name]
    }
}

fn r_lin(x: &[f64], wt: &[f64], rows: usize, cols: usize, b: Option<&[f64]>) -> Vec<f64> {
    (0..rows)
        .map(|o| {
            let mut a = b.map_or(0.0, |b| b[o]);
            for c in 0..cols {
                a += wt[o * cols + c] * x[c];
            }
            a
        })
        .collect()
}

fn r_ln(x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / n;
    x.iter().enumerate().map(|(i, a)| (a - m) / (v + 1e-5).sqrt() * w[i] + b[i]).collect()
}

fn erf(x: f64) -> f64 {
    if x.abs() > 5.5 {
        return x.signum();
    }
    let (mut sum, mut term, mut n) = (x, x, 0.0f64);
    loop {
        n += 1.0;
        term *= -x * x / n;
        let add = term / (2.0 * n + 1.0);
        sum += add;
        if add.abs() < 1e-17 * sum.abs().max(1e-300) || n > 400.0 {
            break;
        }
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn r_gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn r_softmax(v: &[f64]) -> Vec<f64> {
    let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

fn r_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn r_mha(r: &R, base: &str, xq: &[Vec<f64>], xkv: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (w, heads) = (r.d.w, r.d.heads);
    let dh = w / heads;
    let proj = |x: &Vec<f64>, n: &str| r_lin(x, r.v(&format!("{base}_{n}.weight")), w, w, Some(r.v(&format!("{base}_{n}.bias"))));
    let q: Vec<Vec<f64>> = xq.iter().map(|x| proj(x, "q")).collect();
    let k: Vec<Vec<f64>> = xkv.iter().map(|x| proj(x, "k")).collect();
    let v: Vec<Vec<f64>> = xkv.iter().map(|x| proj(x, "v")).collect();
    q.iter()
        .map(|qi| {
            let mut ctx = vec![0.0; w];
            for h in 0..heads {
                let s: Vec<f64> = k.iter().map(|kj| (0..dh).map(|c| qi[h * dh + c] * kj[h * dh + c]).sum::<f64>() / (dh as f64).sqrt()).collect();
                let p = r_softmax(&s);
                for c in 0..dh {
                    ctx[h * dh + c] = p.iter().zip(&v).map(|(pj, vj)| pj * vj[h * dh + c]).sum();
                }
            }
            r_lin(&ctx, r.v(&format!("{base}_o.weight")), w, w, Some(r.v(&format!("{base}_o.bias"))))
        })
        .collect()
}

fn r_ffn(r: &R, base: &str, x: &[f64]) -> Vec<f64> {
    let (w, ff) = (r.d.w, r.d.ff);
    let hid: Vec<f64> = r_lin(x, r.v(&format!("{base}_up.weight")), ff, w, Some(r.v(&format!("{base}_up.bias")))).into_iter().map(r_gelu).collect();
    r_lin(&hid, r.v(&format!("{base}_down.weight")), w, ff, Some(r.v(&format!("{base}_down.bias"))))
}

fn r_ln_named(r: &R, name: &str, x: &[f64]) -> Vec<f64> {
    r_ln(x, r.v(&format!("{name}.weight")), r.v(&format!("{name}.bias")))
}

fn add_rows(x: &mut [Vec<f64>], y: &[Vec<f64>]) {
    for (a, b) in x.iter_mut().zip(y) {
        for k in 0..a.len() {
            a[k] += b[k];
        }
    }
}

/// One logit per option, in f64.
fn ref_logits(r: &R, hid: &[Vec<f64>], enc: &Encoded, lm: &dyn Fn(u32) -> Vec<f64>) -> Vec<Vec<f64>> {
    let d = r.d;
    let nh: Vec<Vec<f64>> = hid.iter().map(|x| r_ln_named(r, "decision.hidden_norm", x)).collect();
    let memory: Vec<Vec<f64>> = nh.iter().map(|x| r_lin(x, r.v("decision.proj_memory.weight"), d.w, d.h, None)).collect();
    let global = nh.last().unwrap().clone();
    let span_mean = |sp: Span| -> Vec<f64> {
        let mut m = vec![0.0; d.h];
        for p in sp.start..sp.end {
            for c in 0..d.h {
                m[c] += nh[p][c];
            }
        }
        m.iter().map(|v| v / (sp.end - sp.start) as f64).collect()
    };
    let proj = |name: &str, x: &[f64]| r_lin(x, r.v(name), d.w, d.h, None);
    let qv: Vec<Vec<f64>> = enc.questions.iter().map(|q| span_mean(q.question_span)).collect();

    let mut lex: Vec<Vec<f64>> = Vec::new();
    let mut x: Vec<Vec<f64>> = Vec::new();
    let mut owner: Vec<usize> = Vec::new();
    for (qi, q) in enc.questions.iter().enumerate() {
        for (sp, ids) in q.option_spans.iter().zip(&q.option_token_ids) {
            let ctx = span_mean(*sp);
            let mut l = vec![0.0; d.h];
            for &id in ids {
                let row = lm(id);
                for c in 0..d.h {
                    l[c] += row[c];
                }
            }
            let l: Vec<f64> = l.iter().map(|v| v / ids.len() as f64).collect();
            let (a, b, c) = (proj("decision.proj_option_context.weight", &ctx), proj("decision.proj_option_lexical.weight", &l), proj("decision.proj_option_question.weight", &qv[qi]));
            x.push((0..d.w).map(|k| a[k] + b[k] + c[k]).collect());
            lex.push(l);
            owner.push(qi);
        }
    }
    for i in 0..d.routing {
        let p = format!("dec.blk.{i}");
        let nq: Vec<Vec<f64>> = x.iter().map(|r_| r_ln_named(r, &format!("{p}.cross_attn_norm"), r_)).collect();
        let mm: Vec<Vec<f64>> = memory.iter().map(|r_| r_ln_named(r, &format!("{p}.cross_attn_norm_kv"), r_)).collect();
        let att = r_mha(r, &format!("{p}.cross_attn"), &nq, &mm);
        add_rows(&mut x, &att);
        let f: Vec<Vec<f64>> = x.iter().map(|xi| r_ffn(r, &format!("{p}.ffn"), &r_ln_named(r, &format!("{p}.ffn_norm"), xi))).collect();
        add_rows(&mut x, &f);
    }
    let routed = x;

    let nq = enc.questions.len();
    let base_fields: Vec<Vec<f64>> = qv.iter().map(|q| proj("decision.proj_question.weight", q)).collect();
    let mut summaries: Vec<Vec<f64>> = Vec::new();
    for qi in 0..nq {
        let rows: Vec<&Vec<f64>> = owner.iter().enumerate().filter(|(_, &o)| o == qi).map(|(i, _)| &routed[i]).collect();
        let s: Vec<f64> = rows.iter().map(|o| r_dot(o, &base_fields[qi]) / (d.w as f64).sqrt()).collect();
        let p = r_softmax(&s);
        let mut sum = vec![0.0; d.w];
        for (pj, o) in p.iter().zip(&rows) {
            for c in 0..d.w {
                sum[c] += pj * o[c];
            }
        }
        summaries.push(r_ln_named(r, "decision.option_summary_norm", &sum));
    }
    let gp = proj("decision.proj_global.weight", &global);
    let tt = r.v("token_types.weight");
    let mut fields: Vec<Vec<f64>> = (0..nq)
        .map(|qi| {
            let t = match enc.questions[qi].kind {
                QKind::Noul => 0,
                QKind::Choice => 1,
                QKind::Score => 2,
            };
            (0..d.w).map(|c| base_fields[qi][c] + summaries[qi][c] + gp[c] + tt[t * d.w + c]).collect()
        })
        .collect();
    for j in 0..d.layers {
        let p = format!("dec.blk.{}", d.routing + j);
        let n1: Vec<Vec<f64>> = fields.iter().map(|f| r_ln_named(r, &format!("{p}.attn_norm"), f)).collect();
        let sa = r_mha(r, &format!("{p}.attn"), &n1, &n1);
        add_rows(&mut fields, &sa);
        let n2: Vec<Vec<f64>> = fields.iter().map(|f| r_ln_named(r, &format!("{p}.cross_attn_norm"), f)).collect();
        let ca = r_mha(r, &format!("{p}.cross_attn"), &n2, &memory);
        add_rows(&mut fields, &ca);
        let ff: Vec<Vec<f64>> = fields.iter().map(|f| r_ffn(r, &format!("{p}.ffn"), &r_ln_named(r, &format!("{p}.ffn_norm"), f))).collect();
        add_rows(&mut fields, &ff);
    }
    let fields: Vec<Vec<f64>> = fields.iter().map(|f| r_ln_named(r, "decision.field_norm", f)).collect();

    let ln100 = 100f64.ln();
    let prior_scale = r.scales[0].min(ln100).exp();
    let joint_scale = r.scales[1].min(ln100).exp();
    let gate = 1.0 / (1.0 + (-r.scales[2]).exp());
    let unit = |v: &[f64]| -> Vec<f64> {
        let n = r_dot(v, v).sqrt().max(1e-12);
        v.iter().map(|x| x / n).collect()
    };
    let mut out = Vec::new();
    for qi in 0..nq {
        let anchor = unit(&(0..d.h).map(|c| qv[qi][c] + global[c]).collect::<Vec<_>>());
        let mut logits = Vec::new();
        for (i, _) in owner.iter().enumerate().filter(|(_, &o)| o == qi) {
            let prior = prior_scale * r_dot(&unit(&lex[i]), &anchor);
            let opt = r_ln_named(r, "decision.option_norm", &routed[i]);
            let f = &fields[qi];
            let cos = r_dot(f, &opt) / (r_dot(f, f).sqrt().max(1e-8) * r_dot(&opt, &opt).sqrt().max(1e-8));
            let mut feats = f.clone();
            feats.extend(&opt);
            feats.extend(f.iter().zip(&opt).map(|(a, b)| a * b));
            feats.extend(f.iter().zip(&opt).map(|(a, b)| (a - b).abs()));
            let hid: Vec<f64> = r_lin(&feats, r.v("decision.scorer.weight"), d.w, 4 * d.w, Some(r.v("decision.scorer.bias"))).into_iter().map(r_gelu).collect();
            let residual = r_lin(&hid, r.v("decision.scorer_out.weight"), 1, d.w, Some(r.v("decision.scorer_out.bias")))[0];
            logits.push(prior + gate * (joint_scale * cos + residual));
        }
        out.push(logits);
    }
    out
}

// ------------------------------------------------------------------ fixtures

fn lm_f32(id: u32, out: &mut [f32]) {
    for (k, o) in out.iter_mut().enumerate() {
        *o = (((id as usize * 31 + k * 17 + 5) % 97) as f32 / 48.5 - 1.0) * 0.8;
    }
}

fn lm_f64(id: u32, h: usize) -> Vec<f64> {
    let mut v = vec![0f32; h];
    lm_f32(id, &mut v);
    v.iter().map(|&x| x as f64).collect()
}

const T_LEN: usize = 14;

/// Three questions of the three kinds; the spans overlap on purpose in the last one.
fn encoded() -> Encoded {
    let sp = |a, b| Span { start: a, end: b };
    Encoded {
        ids: vec![0; T_LEN],
        questions: vec![
            EncQuestion { id: "a".into(), kind: QKind::Noul, question_span: sp(1, 3), option_spans: vec![sp(3, 4), sp(4, 5)], option_token_ids: vec![vec![10, 11], vec![12]] },
            EncQuestion { id: "b".into(), kind: QKind::Choice, question_span: sp(5, 7), option_spans: vec![sp(7, 8), sp(8, 10), sp(10, 11)], option_token_ids: vec![vec![20], vec![21, 22], vec![23]] },
            EncQuestion { id: "c".into(), kind: QKind::Score, question_span: sp(11, 12), option_spans: vec![sp(12, 13), sp(12, 14), sp(13, 14)], option_token_ids: vec![vec![30], vec![31, 32], vec![33]] },
        ],
    }
}

fn hidden(d: Dims, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..T_LEN * d.h).map(|i| lcg(&mut s) * 1.5 + if i % 7 == 0 { 0.4 } else { 0.0 }).collect()
}

struct Fx {
    d: Dims,
    head: ClefHead,
    r: R,
    hid: Vec<f32>,
}

impl Fx {
    fn new(d: Dims, store: Store, seed: u64, scales: [f32; 3]) -> Fx {
        let w = make_weights(d, seed, scales);
        let (g, m) = build(d, &w, store, &Breaks::default());
        let head = ClefHead::load(&g).expect("load the synthetic head");
        let r = R { d, m, scales: [scales[0] as f64, scales[1] as f64, scales[2] as f64] };
        Fx { d, head, r, hid: hidden(d, seed ^ 0x55) }
    }

    fn logits(&self, enc: &Encoded) -> Vec<Vec<f32>> {
        self.head.logits(&self.hid, T_LEN, self.d.h, enc, &lm_f32).expect("the head runs")
    }

    fn reference(&self, enc: &Encoded) -> Vec<Vec<f64>> {
        let hid: Vec<Vec<f64>> = self.hid.chunks(self.d.h).map(|c| c.iter().map(|&v| v as f64).collect()).collect();
        let h = self.d.h;
        ref_logits(&self.r, &hid, enc, &|id| lm_f64(id, h))
    }

    /// Largest difference of the logits and of the probabilities against the reference, and the scale of the logits.
    fn diff(&self, enc: &Encoded) -> (f64, f64, f64) {
        let (got, want) = (self.logits(enc), self.reference(enc));
        let scale = want.iter().flatten().fold(0f64, |m, v| m.max(v.abs()));
        let dl = got.iter().flatten().zip(want.iter().flatten()).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        let scores = self.head.score(&self.hid, T_LEN, self.d.h, enc, &lm_f32).expect("score");
        let dp = scores.iter().zip(&want).flat_map(|(s, l)| s.probs.iter().zip(r_softmax(l)).map(|(a, b)| (*a as f64 - b).abs())).fold(0f64, f64::max);
        (dl, dp, scale)
    }
}

const SCALES: [f32; 3] = [0.8, 0.5, 0.7];

fn tol(scale: f64) -> f64 {
    3e-4 * scale.max(1.0)
}

fn assert_close(fx: &Fx, what: &str) {
    let (dl, dp, scale) = fx.diff(&encoded());
    assert!(dl <= tol(scale), "{what}: the logits differ from the reference by {dl} (scale {scale})");
    assert!(dp <= 3e-4, "{what}: the probabilities differ from the reference by {dp}");
}

// ------------------------------------------------------------------ the tests

#[test]
fn a40_clef_head_matches_the_f64_reference_with_f32_weights() {
    let _g = lock();
    let fx = Fx::new(TINY, Store::F32, 11, SCALES);
    assert_close(&fx, "F32 weights");
    // the head reads its input: another hidden state gives other logits
    let mut other = Fx::new(TINY, Store::F32, 11, SCALES);
    other.hid[5 * TINY.h + 3] += 0.5;
    let (a, b) = (fx.logits(&encoded()), other.logits(&encoded()));
    assert!(a.iter().flatten().zip(b.iter().flatten()).any(|(x, y)| (x - y).abs() > 1e-4));
}

#[test]
fn a40_clef_head_matches_the_f64_reference_with_the_weight_types_of_the_real_file() {
    let _g = lock();
    let fx = Fx::new(TINY, Store::Real, 23, SCALES);
    assert_close(&fx, "Q8_0 matrices, BF16 scorer_out, F16 token types");
}

#[test]
fn a40_clef_head_log_scales_are_clamped_at_ln_100() {
    let _g = lock();
    // raw 6.0 would be e^6 = 403 unclamped; the Python clamps at ln 100, so the scale is 100
    let fx = Fx::new(TINY, Store::F32, 31, [6.0, 6.0, 0.7]);
    assert_close(&fx, "clamped log-scales");
}

#[test]
fn a40_clef_head_probabilities_are_per_question_and_sum_to_one() {
    let _g = lock();
    let fx = Fx::new(TINY, Store::F32, 11, SCALES);
    let enc = encoded();
    let scores = fx.head.score(&fx.hid, T_LEN, TINY.h, &enc, &lm_f32).unwrap();
    assert_eq!(scores.len(), 3);
    for (s, q) in scores.iter().zip(&enc.questions) {
        assert_eq!((s.id.as_str(), s.kind, s.probs.len()), (q.id.as_str(), q.kind, q.option_spans.len()));
        assert!((s.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5, "question {} does not sum to 1", s.id);
        assert!(s.probs.iter().all(|&p| p > 0.0 && p < 1.0));
        assert!(s.option_ids.is_empty(), "the head leaves the option names to the caller");
    }
}

/// What the head really has: the fields of the questions attend to each other (so the order of the questions does not matter), and
/// the options of a question are interchangeable. What it does NOT have: independence of one question from the others.
#[test]
fn a40_clef_head_invariants_and_the_coupling_between_questions() {
    let _g = lock();
    let fx = Fx::new(TINY, Store::F32, 11, SCALES);
    let enc = encoded();
    let base = fx.logits(&enc);
    let scale = base.iter().flatten().fold(0f32, |m, v| m.max(v.abs())) as f64;
    // 1. the questions in another order: the same logits in that order
    let mut shuffled = enc.clone();
    shuffled.questions = vec![enc.questions[2].clone(), enc.questions[0].clone(), enc.questions[1].clone()];
    let sh = fx.logits(&shuffled);
    for (got, want) in sh.iter().zip([&base[2], &base[0], &base[1]]) {
        for (a, b) in got.iter().zip(want.iter()) {
            assert!(((a - b) as f64).abs() <= 1e-4 * scale.max(1.0), "the order of the questions changed a logit: {a} against {b}");
        }
    }
    // 2. the options of one question in another order: the same logits in that order
    let mut rev = enc.clone();
    rev.questions[1].option_spans.reverse();
    rev.questions[1].option_token_ids.reverse();
    let rv = fx.logits(&rev);
    let want: Vec<f32> = base[1].iter().rev().cloned().collect();
    for (a, b) in rv[1].iter().zip(&want) {
        assert!(((a - b) as f64).abs() <= 1e-4 * scale.max(1.0), "the order of the options changed a logit: {a} against {b}");
    }
    for k in [0usize, 2] {
        for (a, b) in rv[k].iter().zip(&base[k]) {
            assert!(((a - b) as f64).abs() <= 1e-4 * scale.max(1.0), "reversing the options of question 1 moved question {k}");
        }
    }
    // 3. one question alone is NOT the same as in a request with two others: the fields attend to each other (decoder self-attention)
    let mut alone = enc.clone();
    alone.questions = vec![enc.questions[1].clone()];
    let al = fx.logits(&alone);
    let moved = al[0].iter().zip(&base[1]).map(|(a, b)| ((a - b) as f64).abs()).fold(0f64, f64::max);
    assert!(moved > 1e-3 * scale.max(1.0), "the answer of a question did not depend on the other questions ({moved})");
}

#[test]
fn a40_clef_head_loader_tensor_names_are_the_ones_of_the_real_file() {
    let _g = lock();
    // read from the dump of Clef-Flash-Q4_K_M.gguf (2026-12-22)
    let blk0 = ["cross_attn_k", "cross_attn_norm", "cross_attn_norm_kv", "cross_attn_o", "cross_attn_q", "cross_attn_v", "ffn_down", "ffn_norm", "ffn_up"];
    let blk2 = ["attn_k", "attn_norm", "attn_o", "attn_q", "attn_v", "cross_attn_k", "cross_attn_norm", "cross_attn_o", "cross_attn_q", "cross_attn_v", "ffn_down", "ffn_norm", "ffn_up"];
    let decision = [
        "field_norm.bias", "field_norm.weight", "hidden_norm.bias", "hidden_norm.weight", "option_norm.bias", "option_norm.weight", "option_summary_norm.bias", "option_summary_norm.weight",
        "proj_global.weight", "proj_memory.weight", "proj_option_context.weight", "proj_option_lexical.weight", "proj_option_question.weight", "proj_question.weight", "scales", "scorer.bias",
        "scorer.weight", "scorer_out.bias", "scorer_out.weight",
    ];
    let w = make_weights(TINY, 1, SCALES);
    let have: std::collections::HashSet<&str> = w.iter().map(|t| t.name.as_str()).collect();
    for n in blk0 {
        assert!(have.contains(format!("dec.blk.0.{n}.weight").as_str()) && have.contains(format!("dec.blk.0.{n}.bias").as_str()), "dec.blk.0.{n}");
    }
    for n in blk2 {
        assert!(have.contains(format!("dec.blk.2.{n}.weight").as_str()) && have.contains(format!("dec.blk.2.{n}.bias").as_str()), "dec.blk.2.{n}");
    }
    for n in decision {
        assert!(have.contains(format!("decision.{n}").as_str()), "decision.{n}");
    }
    assert!(have.contains("token_types.weight"));
    // nothing else: 18 tensors per routing block, 26 per decoder block, 19 of the decision and the type embedding (the loader of the other tests reads exactly these)
    assert_eq!(w.len(), 2 * 18 + 2 * 26 + 19 + 1);
}

#[test]
fn a40_clef_head_loader_refusals_are_messages_never_panics() {
    let _g = lock();
    let d = TINY;
    let w = make_weights(d, 5, SCALES);
    let load = |br: Breaks| -> Result<ClefHead, String> {
        let (g, _) = build(d, &w, Store::F32, &br);
        ClefHead::load(&g)
    };
    assert!(load(Breaks::default()).is_ok());
    let e = load(Breaks { skip: Some("decision.scorer.bias"), ..Default::default() }).err().expect("a missing tensor is refused");
    assert!(e.contains("decision.scorer.bias"), "{e}");
    let e = load(Breaks { skip: Some("dec.blk.3.ffn_down.weight"), ..Default::default() }).err().expect("a missing decoder tensor is refused");
    assert!(e.contains("dec.blk.3.ffn_down.weight"), "{e}");
    let e = load(Breaks { dims: Some(("decision.proj_question.weight", vec![d.h / 2, d.w * 2])), ..Default::default() }).err().expect("a wrongly shaped tensor is refused");
    assert!(e.contains("decision.proj_question.weight") && e.contains("shape"), "{e}");
    let e = load(Breaks { dims: Some(("decision.scales", vec![1, 3])), ..Default::default() }).err().expect("a wrongly shaped vector is refused");
    assert!(e.contains("decision.scales"), "{e}");
    let e = load(Breaks { heads: Some(5), ..Default::default() }).err().expect("a head count that does not divide the width is refused");
    assert!(e.contains("multiple"), "{e}");
    let e = load(Breaks { heads: Some(0), ..Default::default() }).err().expect("zero heads are refused");
    assert!(e.contains("head_count"), "{e}");
    let e = load(Breaks { no_arch_keys: true, ..Default::default() }).err().expect("missing keys are refused");
    assert!(e.contains("missing metadata"), "{e}");
}

#[test]
fn a40_clef_head_refuses_bad_input_without_panicking() {
    let _g = lock();
    let fx = Fx::new(TINY, Store::F32, 11, SCALES);
    let run = |hid: &[f32], t: usize, hs: usize, enc: &Encoded| fx.head.logits(hid, t, hs, enc, &lm_f32);
    let enc = encoded();
    assert!(run(&fx.hid, T_LEN, TINY.h, &enc).is_ok());
    assert!(run(&fx.hid, T_LEN, TINY.h + 1, &enc).unwrap_err().contains("vectors of"));
    assert!(run(&fx.hid[..fx.hid.len() - 1], T_LEN, TINY.h, &enc).unwrap_err().contains("wrong size"));
    assert!(run(&[], 0, TINY.h, &enc).is_err());
    let mut e = enc.clone();
    e.questions.clear();
    assert!(run(&fx.hid, T_LEN, TINY.h, &e).unwrap_err().contains("at least one question"));
    let mut e = enc.clone();
    e.questions[0].question_span = Span { start: 3, end: 3 };
    assert!(run(&fx.hid, T_LEN, TINY.h, &e).unwrap_err().contains("empty or outside"));
    let mut e = enc.clone();
    e.questions[1].option_spans[0] = Span { start: 7, end: T_LEN + 1 };
    assert!(run(&fx.hid, T_LEN, TINY.h, &e).unwrap_err().contains("empty or outside"));
    let mut e = enc.clone();
    e.questions[2].option_token_ids[1].clear();
    assert!(run(&fx.hid, T_LEN, TINY.h, &e).unwrap_err().contains("no tokens"));
    let mut e = enc.clone();
    e.questions[0].option_token_ids.pop();
    assert!(run(&fx.hid, T_LEN, TINY.h, &e).unwrap_err().contains("do not match"));
}

/// Teeth: every planted defect of `head.rs` makes the logits or the probabilities leave the reference.
#[test]
fn a40_clef_head_planted_bugs_are_caught() {
    let _g = lock();
    let _reset = Reset;
    let general = Fx::new(TINY, Store::F32, 11, SCALES);
    let clamp = Fx::new(TINY, Store::F32, 31, [6.0, 6.0, 0.7]);
    let enc = encoded();
    for plant in 1..=20u32 {
        let fx = if plant == 19 { &clamp } else { &general };
        PLANT_TEST.store(plant, Relaxed);
        let (dl, dp, scale) = fx.diff(&enc);
        PLANT_TEST.store(0, Relaxed);
        assert!(dl > 5e-4 * scale.max(1.0) || dp > 5e-4, "planted {plant} was not caught (logits {dl}, probabilities {dp}, scale {scale})");
    }
    // and with nothing planted both fixtures agree with the reference
    assert_close(&general, "no plant");
    assert_close(&clamp, "no plant, clamped");
}
