//! Tests of the DeepSeek-V4.1 slice on a synthetic model: an f64 reference written from the definitions (whole sequence, no caches),
//! chunk == token by token (logits bits and state), one thread == several, planted defects, refusals of the loader.

use super::*;
use crate::native::gguf::{GgufBuilder, Value};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::MutexGuard;

const L: usize = 6;
const E: usize = 8;
const H: usize = 4;
const HD: usize = 8;
const RD: usize = 4;
const QR: usize = 6;
const WIN: usize = 4;
const OG: usize = 2;
const OR: usize = 3;
const EXP: usize = 5;
const USED: usize = 2;
const FF: usize = 6;
const IH: usize = 2;
const ID: usize = 6;
const TOPK: usize = 3;
const CAND: usize = 4;
const CB: usize = 2;
const CBS: usize = 2;
const V: usize = 20;
const NG: usize = 3;
const NH: usize = 2;
const EHD: usize = 4;
const RATIO: [usize; L] = [0, 2, 2, 2, 1, 1];
const KV_SRC: [usize; 2] = [1, 4];
const IDX_SRC: [usize; 4] = [1, 3, 4, 5];
const ENG: [usize; 2] = [1, 3];
const PRIMES: [u64; 8] = [5, 7, 11, 13, 17, 19, 23, 29];
const MULT: [u64; 6] = [76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915];
const EPS: f64 = 1e-6;
const HC_EPS: f64 = 1e-6;
const ROPE_BASE: f64 = 100.0;
const COMP_BASE: f64 = 200.0;
const FACTOR: f64 = 4.0;
const CLAMP: f64 = 0.3;
const SCALE: f64 = 1.5;
const TOL: f64 = 5e-4;

fn offsets() -> [u64; 8] {
    let mut o = [0u64; 8];
    for i in 1..8 {
        o[i] = o[i - 1] + PRIMES[i - 1];
    }
    o
}

fn table_rows() -> usize {
    PRIMES.iter().sum::<u64>() as usize
}

fn token_map() -> Vec<u64> {
    (0..V as u64).map(|i| (i * 7) % 13).collect()
}

/// Locks: this module's plant switch, and GLM's (its `hc` helpers read it).
fn locks() -> (MutexGuard<'static, ()>, MutexGuard<'static, ()>) {
    let a = crate::native::glm::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    PLANT.store(0, Relaxed);
    (a, b)
}

#[derive(Clone)]
struct W {
    dims: Vec<usize>,
    v: Vec<f32>,
}

type Weights = BTreeMap<String, W>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0) as f32
    }
}

fn weights(seed: u64) -> Weights {
    let mut r = Rng(seed);
    let mut w = Weights::new();
    let mut put = |name: String, dims: &[usize], centre: f32, spread: f32| {
        let n: usize = dims.iter().product();
        let v = (0..n).map(|_| centre + spread * r.next()).collect();
        w.insert(name, W { dims: dims.to_vec(), v });
    };
    put("token_embd.weight".into(), &[E, V], 0.0, 1.0);
    put("output_norm.weight".into(), &[E], 1.0, 0.2);
    put("output.weight".into(), &[E, V], 0.0, 1.0);
    put("per_layer_token_embd.weight".into(), &[EHD, table_rows()], 0.0, 1.0);
    for il in 0..L {
        let mut p = |s: &str, dims: &[usize], centre: f32, spread: f32| put(format!("blk.{il}.{s}"), dims, centre, spread);
        p("attn_norm.weight", &[E], 1.0, 0.2);
        p("attn_sinks.weight", &[H], 0.0, 0.5);
        p("attn_q_a.weight", &[E, QR], 0.0, 0.8);
        p("attn_q_a_norm.weight", &[QR], 1.0, 0.2);
        p("attn_q_b.weight", &[QR, H * HD], 0.0, 0.8);
        p("attn_kv.weight", &[E, HD], 0.0, 0.8);
        p("attn_kv_a_norm.weight", &[HD], 1.0, 0.2);
        p("attn_output_a.weight", &[H * HD / OG, OG * OR], 0.0, 0.6);
        p("attn_output_b.weight", &[OG * OR, E], 0.0, 0.6);
        for which in ["attn", "ffn"] {
            p(&format!("hc_{which}_fn.weight"), &[4 * E, 24], 0.0, 0.6);
            p(&format!("hc_{which}_base.weight"), &[24], 0.0, 0.5);
            p(&format!("hc_{which}_scale.weight"), &[3], 1.0, 0.2);
        }
        if KV_SRC.contains(&il) {
            p("attn_compressor_kv.weight", &[E, HD], 0.0, 0.8);
            if RATIO[il] > 1 {
                p("attn_compressor_gate.weight", &[E, HD], 0.0, 1.5);
            }
            p("attn_compressor_norm.weight", &[HD], 1.0, 0.2);
            p("indexer.attn_k.weight", &[HD, ID], 0.0, 0.8);
            p("indexer.k_norm.weight", &[ID], 1.0, 0.2);
        }
        if IDX_SRC.contains(&il) {
            p("indexer.attn_q_b.weight", &[QR, IH * ID], 0.0, 0.8);
            p("indexer.proj.weight", &[E, IH], 0.0, 1.0);
        }
        if ENG.contains(&il) {
            p("engram_kv.weight", &[(NG - 1) * NH * EHD, E * 5], 0.0, 0.5);
            p("engram_gate.weight", &[E, 4], 1.0, 0.5);
        }
        p("ffn_norm.weight", &[E], 1.0, 0.2);
        p("ffn_gate_inp.weight", &[E, EXP], 0.0, 1.0);
        p("exp_probs_b.bias", &[EXP], 0.0, 0.5);
        p("ffn_gate_exps.weight", &[E, FF, EXP], 0.0, 0.8);
        p("ffn_up_exps.weight", &[E, FF, EXP], 0.0, 0.8);
        p("ffn_down_exps.weight", &[FF, E, EXP], 0.0, 0.8);
        p("ffn_gate_shexp.weight", &[E, FF], 0.0, 0.8);
        p("ffn_up_shexp.weight", &[E, FF], 0.0, 0.8);
        p("ffn_down_shexp.weight", &[FF, E], 0.0, 0.8);
    }
    w
}

fn arr_u(v: impl IntoIterator<Item = u64>) -> Value {
    Value::A(v.into_iter().map(Value::U).collect())
}

fn meta() -> Vec<(String, Value)> {
    let u = |v: usize| Value::U(v as u64);
    let f = |v: f64| Value::F(v);
    let clamp = Value::A(vec![Value::F(CLAMP); L]);
    let k: Vec<(&str, Value)> = vec![
        ("block_count", u(L)),
        ("embedding_length", u(E)),
        ("attention.head_count", u(H)),
        ("attention.head_count_kv", u(1)),
        ("attention.key_length", u(HD)),
        ("attention.value_length", u(HD)),
        ("rope.dimension_count", u(RD)),
        ("rope.scaling.type", Value::S("yarn".into())),
        ("rope.scaling.factor", f(FACTOR)),
        ("rope.scaling.original_context_length", u(64)),
        ("rope.scaling.yarn_beta_fast", u(32)),
        ("rope.scaling.yarn_beta_slow", u(1)),
        ("rope.freq_base", f(ROPE_BASE)),
        ("attention.compress_rope_freq_base", f(COMP_BASE)),
        ("attention.layer_norm_rms_epsilon", f(EPS)),
        ("attention.q_lora_rank", u(QR)),
        ("attention.sliding_window", u(WIN)),
        ("attention.output_group_count", u(OG)),
        ("attention.output_lora_rank", u(OR)),
        // longer than the trunk, like the real file (draft layers)
        ("attention.compress_ratios", arr_u(RATIO.iter().map(|&r| r as u64).chain([0, 0]))),
        ("attention.kv_source_layers", arr_u(KV_SRC.iter().map(|&r| r as u64))),
        ("attention.indexer.source_layers", arr_u(IDX_SRC.iter().map(|&r| r as u64))),
        ("attention.indexer.head_count", u(IH)),
        ("attention.indexer.key_length", u(ID)),
        ("attention.indexer.top_k", u(TOPK)),
        ("attention.indexer.candidate_source_layer", u(CAND)),
        ("attention.indexer.candidate_top_k_blocks", u(CB)),
        ("attention.indexer.candidate_block_size", u(CBS)),
        ("expert_count", u(EXP)),
        ("expert_used_count", u(USED)),
        ("expert_shared_count", u(1)),
        ("expert_gating_func", u(4)),
        ("expert_feed_forward_length", u(FF)),
        ("expert_weights_norm", Value::B(true)),
        ("expert_weights_scale", f(SCALE)),
        ("swiglu_clamp_exp", clamp.clone()),
        ("swiglu_clamp_shexp", clamp),
        ("hyper_connection.count", u(4)),
        ("hyper_connection.sinkhorn_iterations", u(20)),
        ("hyper_connection.epsilon", f(HC_EPS)),
        ("ple.layers", arr_u(ENG.iter().map(|&r| r as u64))),
        ("ple.ngram_size", u(NG)),
        ("ple.heads_per_ngram", u(NH)),
        ("embedding_length_per_layer_input", u(EHD)),
        ("ple.layer_multipliers", arr_u(MULT)),
        ("ple.head_offsets", arr_u(offsets())),
        ("ple.head_vocab_sizes", arr_u(PRIMES)),
        ("engram.pad_token_id", u(2)),
        ("engram.token_map", arr_u(token_map())),
    ];
    let mut m: Vec<(String, Value)> = k.into_iter().map(|(k, v)| (format!("deepseek41.{k}"), v)).collect();
    m.push(("general.architecture".into(), Value::S("deepseek41".into())));
    m
}

fn build(w: &Weights, meta: Vec<(String, Value)>) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in meta {
        b.set(&k, v);
    }
    for (n, t) in w {
        let bytes: Vec<u8> = t.v.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(n, &t.dims, Dtype::F32, &bytes).unwrap();
    }
    b.finish()
}

/// The weights together with the file they were bound from.
struct Model {
    g: Gguf,
    w: Dsv41,
}

impl Model {
    fn from_gguf(g: Gguf) -> Result<Model, String> {
        let w = Dsv41::bind(&g)?;
        Ok(Model { g, w })
    }

    fn session(&self) -> Session {
        self.w.session()
    }

    fn forward(&self, s: &mut Session, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        self.w.forward(&self.g.mmap[..], s, tokens, Want::All)
    }
}

fn model(seed: u64) -> (Model, Weights) {
    let w = weights(seed);
    let m = Model::from_gguf(build(&w, meta())).expect("load the synthetic deepseek41");
    (m, w)
}

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng(seed ^ 0x5555);
    (0..n).map(|_| ((r.next().abs() * 1000.0) as u32) % V as u32).collect()
}

// ------------------------------------------------------------------------------------------------ the f64 reference

fn mv(w: &W, first: usize, rows: usize, x: &[f64]) -> Vec<f64> {
    w.v[first * x.len()..(first + rows) * x.len()].chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn full(w: &W, x: &[f64]) -> Vec<f64> {
    mv(w, 0, w.v.len() / x.len(), x)
}

fn rms(x: &[f64], w: Option<&W>) -> Vec<f64> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + EPS).sqrt();
    x.iter().enumerate().map(|(i, v)| v * inv * w.map_or(1.0, |w| w.v[i] as f64)).collect()
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// (pre, post, comb[src][dst])
fn ref_mixes(w: &Weights, name: &str, h: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>, [[f64; 4]; 4]) {
    let flat: Vec<f64> = h.concat();
    let m = full(&w[&format!("{name}_fn.weight")], &rms(&flat, None));
    let base = &w[&format!("{name}_base.weight")].v;
    let scale = &w[&format!("{name}_scale.weight")].v;
    let val = |i: usize, s: usize| m[i] * scale[s] as f64 + base[i] as f64;
    let pre = (0..4).map(|i| sig(val(i, 0)) + HC_EPS).collect();
    let post = (0..4).map(|i| 2.0 * sig(val(4 + i, 1))).collect();
    let mut c = [[0f64; 4]; 4];
    for (src, row) in c.iter_mut().enumerate() {
        for (dst, v) in row.iter_mut().enumerate() {
            *v = val(8 + src * 4 + dst, 2).exp();
        }
        let s: f64 = row.iter().sum();
        row.iter_mut().for_each(|v| *v = *v / s + HC_EPS);
    }
    for it in 0..20 {
        if it > 0 {
            for row in c.iter_mut() {
                let s: f64 = row.iter().sum::<f64>() + HC_EPS;
                row.iter_mut().for_each(|v| *v /= s);
            }
        }
        for dst in 0..4 {
            let s: f64 = (0..4).map(|src| c[src][dst]).sum::<f64>() + HC_EPS;
            (0..4).for_each(|src| c[src][dst] /= s);
        }
    }
    (pre, post, c)
}

fn ref_down(h: &[Vec<f64>], pre: &[f64]) -> Vec<f64> {
    (0..E).map(|i| (0..4).map(|s| pre[s] * h[s][i]).sum()).collect()
}

fn ref_post(y: &[f64], h: &[Vec<f64>], post: &[f64], c: &[[f64; 4]; 4]) -> Vec<Vec<f64>> {
    (0..4).map(|d| (0..E).map(|i| post[d] * y[i] + (0..4).map(|s| c[s][d] * h[s][i]).sum::<f64>()).collect()).collect()
}

/// Rotates the last RD numbers of `v` for position `pos`.
fn ref_rope(v: &mut [f64], pos: usize, compressed: bool, back: bool) {
    let n = v.len();
    let base = if compressed { COMP_BASE } else { ROPE_BASE };
    for i in 0..RD / 2 {
        let mut f = base.powf(-(2.0 * i as f64) / RD as f64);
        // YaRN with these numbers: low = 0, high = 1, so pair 0 keeps its frequency and pair 1 is divided by the factor
        if compressed && i > 0 {
            f /= FACTOR;
        }
        let a = pos as f64 * f * if back { -1.0 } else { 1.0 };
        let (s, c) = a.sin_cos();
        let k = n - RD + 2 * i;
        let (x, y) = (v[k], v[k + 1]);
        v[k] = x * c - y * s;
        v[k + 1] = x * s + y * c;
    }
}

fn ref_engram(w: &Weights, il: usize, ids: &[u32], h: &mut [Vec<f64>]) {
    let module = ENG.iter().position(|&l| l == il).unwrap();
    let map = token_map();
    let p = ids.len() - 1;
    let tok = |s: usize| if s <= p { map[ids[p - s] as usize] } else { map[2] };
    let off = offsets();
    let mut rows = Vec::new();
    for n in 2..=NG {
        let mut x = 0u64;
        for s in 0..n {
            x ^= tok(s).wrapping_mul(MULT[module * NG + s]);
        }
        for head in 0..NH {
            let col = module * (NG - 1) * NH + (n - 2) * NH + head;
            let row = (x % PRIMES[col] + off[col]) as usize;
            rows.extend(w["per_layer_token_embd.weight"].v[row * EHD..(row + 1) * EHD].iter().map(|&v| v as f64));
        }
    }
    let kv = full(&w[&format!("blk.{il}.engram_kv.weight")], &rows);
    let gw = &w[&format!("blk.{il}.engram_gate.weight")].v;
    let value = kv[4 * E..].to_vec();
    for s in 0..4 {
        let key = &kv[s * E..(s + 1) * E];
        let ms = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>() / E as f64;
        let rstd = 1.0 / (ms(&h[s]) + EPS).sqrt() / (ms(key) + EPS).sqrt();
        let dot = (0..E).map(|i| h[s][i] * gw[s * E + i] as f64 * key[i]).sum::<f64>() * rstd / (E as f64).sqrt();
        let gate = sig(dot.abs().max(1e-6).sqrt().copysign(dot));
        for i in 0..E {
            h[s][i] += gate * value[i];
        }
    }
}

struct Src {
    rows: Vec<Vec<f64>>,
    keys: Vec<Vec<f64>>,
}

/// The attention of one layer over the whole sequence.
fn ref_attention(w: &Weights, il: usize, xs: &[Vec<f64>], srcs: &mut BTreeMap<usize, Src>, topk: &mut [Vec<usize>], blocks: &mut [Vec<usize>]) -> Vec<Vec<f64>> {
    let n = |s: &str| format!("blk.{il}.{s}");
    let r = RATIO[il];
    let comp = r != 0;
    let mut qrs = Vec::new();
    let mut qs = Vec::new();
    let mut kvs = Vec::new();
    for (p, x) in xs.iter().enumerate() {
        let qr = rms(&full(&w[&n("attn_q_a.weight")], x), Some(&w[&n("attn_q_a_norm.weight")]));
        let mut q = full(&w[&n("attn_q_b.weight")], &qr);
        q.chunks_mut(HD).for_each(|h| ref_rope(h, p, comp, false));
        let mut kv = rms(&full(&w[&n("attn_kv.weight")], x), Some(&w[&n("attn_kv_a_norm.weight")]));
        ref_rope(&mut kv, p, comp, false);
        qrs.push(qr);
        qs.push(q);
        kvs.push(kv);
    }
    if KV_SRC.contains(&il) {
        let mut src = Src { rows: Vec::new(), keys: Vec::new() };
        for j in 0..xs.len() / r {
            let group = &xs[j * r..(j + 1) * r];
            let vals: Vec<Vec<f64>> = group.iter().map(|x| full(&w[&n("attn_compressor_kv.weight")], x)).collect();
            let pooled: Vec<f64> = if r == 1 {
                vals[0].clone()
            } else {
                let sc: Vec<Vec<f64>> = group.iter().map(|x| full(&w[&n("attn_compressor_gate.weight")], x)).collect();
                (0..HD)
                    .map(|d| {
                        let den: f64 = sc.iter().map(|s| s[d].exp()).sum();
                        vals.iter().zip(&sc).map(|(v, s)| v[d] * s[d].exp() / den).sum()
                    })
                    .collect()
            };
            let mut latent = rms(&pooled, Some(&w[&n("attn_compressor_norm.weight")]));
            let mut key = rms(&full(&w[&n("indexer.attn_k.weight")], &latent), Some(&w[&n("indexer.k_norm.weight")]));
            ref_rope(&mut key, j * r, true, false);
            ref_rope(&mut latent, j * r, true, false);
            src.keys.push(key);
            src.rows.push(latent);
        }
        srcs.insert(il, src);
    }
    let kv_src = KV_SRC.iter().copied().filter(|&s| s <= il).max();
    if IDX_SRC.contains(&il) {
        let src = &srcs[&kv_src.unwrap()];
        for p in 0..xs.len() {
            let vis = (p + 1) / r;
            let mut iq = full(&w[&n("indexer.attn_q_b.weight")], &qrs[p]);
            iq.chunks_mut(ID).for_each(|h| ref_rope(h, p, true, false));
            let weight: Vec<f64> = full(&w[&n("indexer.proj.weight")], &xs[p]).iter().map(|v| v / (ID as f64).sqrt() / (IH as f64).sqrt()).collect();
            let mut score: Vec<f64> = src.keys[..vis]
                .iter()
                .map(|k| (0..IH).map(|h| iq[h * ID..(h + 1) * ID].iter().zip(k).map(|(a, b)| a * b).sum::<f64>().max(0.0) * weight[h]).sum())
                .collect();
            let best = |v: &[f64], k: usize| {
                let mut o: Vec<usize> = (0..v.len()).filter(|&i| v[i] > f64::NEG_INFINITY).collect();
                o.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap().then(a.cmp(&b)));
                o.truncate(k);
                o.sort();
                o
            };
            if il == CAND {
                let mut block: Vec<f64> = score.chunks(CBS).map(|c| c.iter().cloned().fold(f64::NEG_INFINITY, f64::max)).collect();
                if vis > 0 {
                    block[(vis - 1) / CBS] = f64::INFINITY;
                }
                blocks[p] = best(&block, CB);
            } else if il > CAND {
                for (i, s) in score.iter_mut().enumerate() {
                    if !blocks[p].contains(&(i / CBS)) {
                        *s = f64::NEG_INFINITY;
                    }
                }
            }
            topk[p] = best(&score, TOPK);
        }
    }
    let sinks = &w[&n("attn_sinks.weight")].v;
    (0..xs.len())
        .map(|p| {
            let mut keys: Vec<&Vec<f64>> = (p.saturating_sub(WIN - 1)..=p).map(|i| &kvs[i]).collect();
            if comp {
                keys.extend(topk[p].iter().map(|&i| &srcs[&kv_src.unwrap()].rows[i]));
            }
            let mut o = vec![0f64; H * HD];
            for h in 0..H {
                let q = &qs[p][h * HD..(h + 1) * HD];
                let e: Vec<f64> = keys.iter().map(|k| (q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f64>() / (HD as f64).sqrt()).exp()).collect();
                let den: f64 = e.iter().sum::<f64>() + (sinks[h] as f64).exp();
                for (k, &wk) in keys.iter().zip(&e) {
                    for d in 0..HD {
                        o[h * HD + d] += wk / den * k[d];
                    }
                }
                ref_rope(&mut o[h * HD..(h + 1) * HD], p, comp, true);
            }
            let gw = H * HD / OG;
            let z: Vec<f64> = (0..OG).flat_map(|g| mv(&w[&n("attn_output_a.weight")], g * OR, OR, &o[g * gw..(g + 1) * gw])).collect();
            full(&w[&n("attn_output_b.weight")], &z)
        })
        .collect()
}

fn ref_moe(w: &Weights, il: usize, x: &[f64]) -> Vec<f64> {
    let n = |s: &str| format!("blk.{il}.{s}");
    let score: Vec<f64> = full(&w[&n("ffn_gate_inp.weight")], x).iter().map(|&v| (1.0 + v.exp()).ln().sqrt()).collect();
    let bias = &w[&n("exp_probs_b.bias")].v;
    let mut order: Vec<usize> = (0..EXP).collect();
    order.sort_by(|&a, &b| (score[b] + bias[b] as f64).partial_cmp(&(score[a] + bias[a] as f64)).unwrap());
    order.truncate(USED);
    let sum: f64 = order.iter().map(|&i| score[i]).sum();
    let ffn = |suffix: &str, e: usize| {
        let gate = mv(&w[&n(&format!("ffn_gate_{suffix}.weight"))], e * FF, FF, x);
        let up = mv(&w[&n(&format!("ffn_up_{suffix}.weight"))], e * FF, FF, x);
        let mid: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| {
            let g = g.min(CLAMP);
            g * sig(g) * u.clamp(-CLAMP, CLAMP)
        }).collect();
        mv(&w[&n(&format!("ffn_down_{suffix}.weight"))], e * E, E, &mid)
    };
    let mut y = ffn("shexp", 0);
    for &i in &order {
        for (a, b) in y.iter_mut().zip(ffn("exps", i)) {
            *a += score[i] / sum * SCALE * b;
        }
    }
    y
}

fn reference(w: &Weights, ids: &[u32]) -> Vec<Vec<f64>> {
    let t = ids.len();
    let mut h: Vec<Vec<Vec<f64>>> = ids
        .iter()
        .map(|&id| {
            let emb: Vec<f64> = w["token_embd.weight"].v[id as usize * E..(id as usize + 1) * E].iter().map(|&v| v as f64).collect();
            vec![emb; 4]
        })
        .collect();
    let mut pre = vec![vec![1.0, 0.0, 0.0, 0.0]; t];
    let mut srcs = BTreeMap::new();
    let mut topk = vec![Vec::new(); t];
    let mut blocks = vec![Vec::new(); t];
    for il in 0..L {
        if ENG.contains(&il) {
            for p in 0..t {
                ref_engram(w, il, &ids[..=p], &mut h[p]);
            }
        }
        for which in ["attn", "ffn"] {
            let norm = &w[&format!("blk.{il}.{which}_norm.weight")];
            let mx: Vec<_> = h.iter().map(|x| ref_mixes(w, &format!("blk.{il}.hc_{which}"), x)).collect();
            let xs: Vec<Vec<f64>> = h.iter().zip(&pre).map(|(x, m)| rms(&ref_down(x, m), Some(norm))).collect();
            let ys = if which == "attn" {
                ref_attention(w, il, &xs, &mut srcs, &mut topk, &mut blocks)
            } else {
                xs.iter().map(|x| ref_moe(w, il, x)).collect()
            };
            for p in 0..t {
                h[p] = ref_post(&ys[p], &h[p], &mx[p].1, &mx[p].2);
                pre[p] = mx[p].0.clone();
            }
        }
    }
    (0..t).map(|p| full(&w["output.weight"], &rms(&ref_down(&h[p], &pre[p]), Some(&w["output_norm.weight"])))).collect()
}

// ------------------------------------------------------------------------------------------------------------ tests

fn run(m: &Model, ids: &[u32], chunks: &[usize]) -> (Vec<Vec<f32>>, Session) {
    let mut s = m.session();
    let mut out = Vec::new();
    let mut at = 0;
    let mut c = 0;
    while at < ids.len() {
        let n = chunks[c % chunks.len()].min(ids.len() - at);
        out.extend(m.forward(&mut s, &ids[at..at + n]).unwrap());
        at += n;
        c += 1;
    }
    (out, s)
}

fn diff(got: &[Vec<f32>], want: &[Vec<f64>]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len());
        for (&a, &b) in g.iter().zip(w) {
            let d = (a as f64 - b).abs() / b.abs().max(1.0);
            worst = if d.is_nan() { f64::INFINITY } else { worst.max(d) };
        }
    }
    worst
}

fn bits(v: &[Vec<f32>]) -> Vec<u32> {
    v.iter().flatten().map(|x| x.to_bits()).collect()
}

#[test]
fn matches_the_f64_reference() {
    let _g = locks();
    for seed in [1u64, 2, 3] {
        let (m, w) = model(seed);
        let ids = tokens(21, seed);
        let want = reference(&w, &ids);
        for chunks in [&[64usize][..], &[1]] {
            let d = diff(&run(&m, &ids, chunks).0, &want);
            assert!(d < TOL, "seed {seed}, chunks {chunks:?}: {d}");
        }
    }
}

#[test]
fn chunks_equal_token_by_token_bits_and_state() {
    let _g = locks();
    let (m, _) = model(4);
    let ids = tokens(23, 4);
    let (one, s1) = run(&m, &ids, &[1]);
    for chunks in [&[64usize][..], &[3, 1, 7], &[2, 9]] {
        let (got, s) = run(&m, &ids, chunks);
        assert_eq!(bits(&got), bits(&one), "{chunks:?}");
        assert!(s == s1, "state differs after {chunks:?}");
    }
}

#[test]
fn one_thread_equals_several() {
    let _g = locks();
    let (m, _) = model(5);
    let ids = tokens(17, 5);
    let with = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| run(&m, &ids, &[6, 1]));
    let (a, sa) = with(1);
    for n in [2, 4, 7] {
        let (b, sb) = with(n);
        assert_eq!(bits(&a), bits(&b), "{n} threads");
        assert!(sa == sb, "{n} threads: state");
    }
}

#[test]
fn hand_values_of_frequencies_and_selection() {
    let _g = locks();
    let (m, _) = model(6);
    let plain = m.w.cfg.inv_freq(0);
    let comp = m.w.cfg.inv_freq(2);
    assert!((plain[0] - 1.0).abs() < 1e-6 && (plain[1] - 0.1).abs() < 1e-6, "{plain:?}");
    assert!((comp[0] - 1.0).abs() < 1e-6 && (comp[1] as f64 - 200f64.powf(-0.5) / 4.0).abs() < 1e-7, "{comp:?}");
    // ties go to the lower index, -inf is never chosen, the result is in position order
    assert_eq!(top_indices(&[1.0, 3.0, f32::NEG_INFINITY, 3.0, 2.0], 3), vec![1, 3, 4]);
    assert_eq!(top_indices(&[f32::NEG_INFINITY, 0.5], 3), vec![1]);
}

/// Teeth: every planted defect moves the logits away from the reference.
#[test]
fn every_planted_defect_is_caught() {
    let _g = locks();
    let cases: Vec<(Model, Vec<u32>, Vec<Vec<f64>>)> = [1u64, 2, 3, 7, 8]
        .iter()
        .map(|&seed| {
            let (m, w) = model(seed);
            let ids = tokens(25, seed);
            let want = reference(&w, &ids);
            (m, ids, want)
        })
        .collect();
    for (m, ids, want) in &cases {
        assert!(diff(&run(m, ids, &[64]).0, want) < TOL);
    }
    let mut missed = Vec::new();
    for id in 1..=16u32 {
        PLANT.store(id, Relaxed);
        // plant 14 sits in the frequencies computed at load time
        let caught = if id == 14 {
            let (m, w) = model(1);
            let ids = tokens(25, 1);
            diff(&run(&m, &ids, &[64]).0, &reference(&w, &ids)) >= TOL
        } else {
            cases.iter().any(|(m, ids, want)| diff(&run(m, ids, &[64]).0, want) >= TOL)
        };
        PLANT.store(0, Relaxed);
        if !caught {
            missed.push(id);
        }
    }
    assert!(missed.is_empty(), "planted defects not caught: {missed:?}");
}

fn refusal(w: &Weights, meta: Vec<(String, Value)>) -> String {
    match Model::from_gguf(build(w, meta)) {
        Ok(_) => panic!("the loader accepted a file it must refuse"),
        Err(e) => e,
    }
}

fn with(key: &str, v: Value) -> Vec<(String, Value)> {
    let mut m = meta();
    m.retain(|(k, _)| k != key);
    m.push((key.to_string(), v));
    m
}

#[test]
fn the_loader_refuses_what_it_does_not_do() {
    let _g = locks();
    let w = weights(1);
    let e = refusal(&w, with("general.architecture", Value::S("deepseek4".into())));
    assert!(e.contains("deepseek4"), "{e}");
    let e = refusal(&w, with("deepseek41.expert_gating_func", Value::U(2)));
    assert!(e.contains("router"), "{e}");
    let e = refusal(&w, with("deepseek41.attention.head_count_kv", Value::U(2)));
    assert!(e.contains("KV head"), "{e}");
    let e = refusal(&w, with("deepseek41.hyper_connection.count", Value::U(2)));
    assert!(e.contains("hyper-connection"), "{e}");
    let e = refusal(&w, with("deepseek41.attention.compress_ratios", arr_u([0, 3, 3, 3, 1, 1])));
    assert!(e.contains("ratio"), "{e}");
    let e = refusal(&w, with("deepseek41.ple.head_vocab_sizes", arr_u([5, 7])));
    assert!(e.contains("Engram"), "{e}");
    let mut extra = weights(1);
    extra.insert("blk.0.vision_thing.weight".into(), W { dims: vec![E], v: vec![0.0; E] });
    let e = refusal(&extra, meta());
    assert!(e.contains("unexpected tensor blk.0.vision_thing.weight"), "{e}");
    let mut missing = weights(1);
    missing.remove("blk.3.indexer.proj.weight");
    let e = refusal(&missing, meta());
    assert!(e.contains("missing tensor blk.3.indexer.proj.weight"), "{e}");
    let mut shape = weights(1);
    shape.insert("blk.0.attn_sinks.weight".into(), W { dims: vec![H + 1], v: vec![0.0; H + 1] });
    let e = refusal(&shape, meta());
    assert!(e.contains("attn_sinks"), "{e}");
}

#[test]
fn a_token_outside_the_vocabulary_is_an_error() {
    let _g = locks();
    let (m, _) = model(1);
    let mut s = m.session();
    assert!(m.forward(&mut s, &[V as u32]).is_err());
}

/// A cut inside the ring gives the same logits and continues like a session that never saw the discarded tokens; a deeper cut empties it.
#[test]
fn a_rewound_session_equals_a_fresh_one() {
    let _g = locks();
    let (m, _) = model(9);
    let ids = tokens(31, 9);
    // the discarded tail is different from what comes after the cut
    let other: Vec<u32> = ids.iter().map(|&t| (t + 7) % V as u32).collect();
    for high in [5usize, 9, 14, 23] {
        for back in 0..=WIN.min(high - 1) {
            let n = high - back;
            let mut first = ids[..n].to_vec();
            first.extend_from_slice(&other[n..high]);
            let (_, mut s) = run(&m, &first, &[1]);
            assert_eq!(s.resume(n), n, "cut {high} -> {n}");
            assert_eq!(s.pos(), n);
            let got = m.forward(&mut s, &ids[n..]).unwrap();
            let (want, fresh) = run(&m, &ids, &[1]);
            assert_eq!(bits(&got), bits(&want[n..]), "cut {high} -> {n}");
            // the rings differ (stale slots), so the state is compared by one more step
            let mut s2 = fresh;
            assert_eq!(bits(&m.forward(&mut s, &[3, 4, 5]).unwrap()), bits(&m.forward(&mut s2, &[3, 4, 5]).unwrap()), "cut {high} -> {n}: later steps");
        }
    }
    // a cut deeper than the ring holds, a cut past the end and a cut to zero start over
    let (_, mut s) = run(&m, &ids[..20], &[4]);
    assert_eq!(s.resume(20 - WIN - 1), 0);
    assert!(s == m.session());
    let (_, mut s) = run(&m, &ids[..6], &[4]);
    assert_eq!(s.resume(7), 0);
    let (_, mut s) = run(&m, &ids[..6], &[4]);
    assert_eq!(s.resume(0), 0);
    // two cuts in a row: the limit is measured from the highest position reached, not from the last cut
    let (_, mut s) = run(&m, &ids[..20], &[4]);
    assert_eq!(s.resume(17), 17);
    assert_eq!(s.resume(17 - WIN), 0, "the second cut is below high - window");
}

#[test]
fn want_last_and_none_give_the_same_numbers_and_state() {
    let _g = locks();
    let (m, _) = model(10);
    let ids = tokens(13, 10);
    let (all, sa) = run(&m, &ids, &[64]);
    let mut s = m.session();
    assert!(m.w.forward(&m.g.mmap[..], &mut s, &ids[..12], Want::None).unwrap().is_empty());
    let last = m.w.forward(&m.g.mmap[..], &mut s, &ids[12..], Want::Last).unwrap();
    assert_eq!(bits(&last), bits(&all[12..]));
    assert!(s == sa);
}

/// Teeth of the rewind: plants 18, 19 and 20 break `a_rewound_session_equals_a_fresh_one`.
#[test]
fn every_planted_rewind_defect_is_caught() {
    let _g = locks();
    let (m, _) = model(9);
    let ids = tokens(31, 9);
    let other: Vec<u32> = ids.iter().map(|&t| (t + 7) % V as u32).collect();
    let (want, _) = run(&m, &ids, &[1]);
    for id in [19u32, 20] {
        let caught = [9usize, 14, 23].iter().any(|&high| {
            let n = high - 3;
            let mut first = ids[..n].to_vec();
            first.extend_from_slice(&other[n..high]);
            let (_, mut s) = run(&m, &first, &[1]);
            PLANT.store(id, Relaxed);
            let kept = s.resume(n);
            PLANT.store(0, Relaxed);
            kept != n || bits(&m.forward(&mut s, &ids[n..]).unwrap()) != bits(&want[n..])
        });
        assert!(caught, "planted {id}");
    }
    let (_, mut s) = run(&m, &ids[..20], &[4]);
    PLANT.store(18, Relaxed);
    let kept = s.resume(2);
    PLANT.store(0, Relaxed);
    assert_eq!(kept, 2, "planted 18 accepts the deep cut, which the test above refuses");
}

// ------------------------------------------------------------------------------------------------ inside `Model` (wire.rs)

/// The synthetic weights as a complete file: the tensors plus the tokenizer (12 filler tokens and the 8 markers = the vocabulary of 20).
fn engine_model(w: &Weights) -> crate::native::model::Model {
    let mut md = meta();
    let marks = [("<｜begin▁of▁sentence｜>", 3), ("<｜end▁of▁sentence｜>", 3), ("<｜System｜>", 3), ("<｜User｜>", 3), ("<｜Assistant｜>", 3), ("<think>", 4), ("</think>", 4), ("｜DSML｜", 4)];
    let filler = "abcdefghijkl".chars().map(|c| (c.to_string(), 1u64));
    let all: Vec<(String, u64)> = filler.chain(marks.iter().map(|&(t, ty)| (t.to_string(), ty))).collect();
    assert_eq!(all.len(), V);
    md.push(("tokenizer.ggml.model".into(), Value::S("gpt2".into())));
    md.push(("tokenizer.ggml.pre".into(), Value::S("joyai-llm".into())));
    md.push(("tokenizer.ggml.tokens".into(), Value::A(all.iter().map(|t| Value::S(t.0.clone())).collect())));
    md.push(("tokenizer.ggml.token_type".into(), Value::A(all.iter().map(|t| Value::U(t.1)).collect())));
    md.push(("tokenizer.ggml.merges".into(), Value::A(vec![])));
    md.push(("tokenizer.ggml.eos_token_id".into(), Value::U(13)));
    crate::native::model::Model::from_gguf(build(w, md), false).expect("load deepseek41 through Model")
}

#[test]
fn inside_the_engine_batch_token_by_token_and_prefix_reuse_agree() {
    let _g = locks();
    let w = weights(11);
    let m = engine_model(&w);
    assert!(m.is_ds41() && !m.spec_supported() && !m.supports_kv_q8());
    let direct = Model::from_gguf(build(&w, meta())).unwrap();
    let ids = tokens(18, 11);
    let (want, _) = run(&direct, &ids, &[1]);
    let row = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let mut one = m.new_session(64);
    assert_eq!(one.kv_bytes(), 0, "no plain KV cache");
    for (p, &t) in ids.iter().enumerate() {
        m.forward(&mut one, t, p, true);
        assert_eq!(row(&one.logits), row(&want[p]), "position {p}");
    }
    let mut batch = m.new_session(64);
    m.forward_batch(&mut batch, &ids[..11], 0, false);
    m.forward_batch(&mut batch, &ids[11..], 11, true);
    assert_eq!(row(&batch.logits), row(&want[17]));
    assert!(batch.ds41 == one.ds41, "the state after batches equals the state token by token");

    // the next request shares a prefix that ends inside the ring: it is kept, and the result is that of a fresh session
    batch.tokens = ids.clone();
    batch.cache_owner = 1;
    let mut next = ids[..15].to_vec();
    next.extend([(ids[15] + 1) % V as u32, 2, 3]);
    let kept = crate::native::reusable_prefix(&mut batch, &next, false, None);
    assert_eq!(kept, 15);
    m.forward_batch(&mut batch, &next[kept..], kept, true);
    let (fresh, _) = run(&direct, &next, &[1]);
    assert_eq!(row(&batch.logits), row(&fresh[next.len() - 1]));

    // a prefix deeper than the ring: everything is processed again
    batch.tokens = next.clone();
    let mut other = next[..2].to_vec();
    other.extend([4, 5, 6]);
    assert_eq!(crate::native::reusable_prefix(&mut batch, &other, false, None), 0);
    m.forward_batch(&mut batch, &other, 0, true);
    let (fresh, _) = run(&direct, &other, &[1]);
    assert_eq!(row(&batch.logits), row(&fresh[other.len() - 1]));
}
