//! f64 references (round a27, ROADMAP item 11) for the fixtures whose graphs are not the dense one of `synth_ref_tests.rs`: lfm2 (Q8_0, short
//! convolution), lfm3 (sliding window, head gate, sandwich norms, `rope_freqs`), qwen35 (Gated DeltaNet and attention), deepseek2 (MLA, YaRN,
//! dense and MoE layers) and gpt-oss (YaRN, sinks, clamped SwiGLU experts with biases). Each graph is written here from the rules of the
//! architecture; the weights are read back from the fixture; only the cache goes through f16, as in the engine. The full MLA form
//! `q . (W_k c)` is used, not the absorbed form the engine computes.
//!
//! What it does not prove: the fixtures are tiny random models, so it says the engine computes the graph as written here, not that the graph
//! equals a real model (no llama.cpp comparison). The layer kinds are written by hand from `tools/gguf-arch-table.json`.
//!
//! Planted bugs (`BURITI_PLANT_A27_SYNTH2=n`, test builds): each one breaks the reference, so the comparison must fail. 1 the sliding window
//! is ignored (lfm3), 2 the shared expert is dropped (deepseek2), 3 the decay gate is dropped (qwen35), 4 the attention sinks are dropped
//! (gpt-oss), 5 the convolution forgets its state (lfm2).

use super::reference::{float_act, round_f16, silu_mul, Weights};
use super::{batched, fixture, sequential, PROMPT};
use crate::native::model::Model;

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// RMSNorm with the weight `w` and the epsilon of the architecture.
fn rms(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(a, w)| a / (ms + eps).sqrt() * *w as f64).collect()
}

fn add(x: &mut [f64], y: &[f64]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

fn f16_row(v: &[f64]) -> Vec<f64> {
    v.iter().map(|&a| round_f16(a)).collect()
}

/// Rotates the pairs of `v` (one head) by `(cos, sin)`: adjacent pairs `(2i, 2i + 1)` or NeoX pairs `(i, i + half)`.
fn rotate(v: &mut [f64], rot: &[(f64, f64)], adjacent: bool) {
    let half = rot.len();
    for (i, &(c, s)) in rot.iter().enumerate() {
        let (ia, ib) = if adjacent { (2 * i, 2 * i + 1) } else { (i, i + half) };
        let (a, b) = (v[ia], v[ib]);
        v[ia] = a * c - b * s;
        v[ib] = a * s + b * c;
    }
}

/// `(cos, sin)` of every pair at `pos` for plain RoPE with `n` rotated dimensions; `factors` (when given) divide the angles.
fn plain_rot(pos: usize, theta: f64, n: usize, factors: Option<&[f32]>) -> Vec<(f64, f64)> {
    (0..n / 2)
        .map(|k| {
            let mut a = pos as f64 * theta.powf(-(2.0 * k as f64) / n as f64);
            if let Some(f) = factors {
                a /= f[k] as f64;
            }
            (a.cos(), a.sin())
        })
        .collect()
}

/// `(cos, sin)` of every pair at `pos` with YaRN (beta_fast 32, beta_slow 1, ramp on floored / ceiled correction dims), magnitude `mag`.
fn yarn_rot(pos: usize, theta: f64, n: usize, factor: f64, orig: f64, mag: f64) -> Vec<(f64, f64)> {
    let corr = |beta: f64| n as f64 * (orig / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
    let (lo, hi) = (corr(32.0).floor().max(0.0), corr(1.0).ceil().min(n as f64 - 1.0));
    (0..n / 2)
        .map(|k| {
            let f = theta.powf(-(2.0 * k as f64) / n as f64);
            let mix = 1.0 - ((k as f64 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
            let a = pos as f64 * f * ((1.0 - mix) / factor + mix);
            (a.cos() * mag, a.sin() * mag)
        })
        .collect()
}

/// Softmax of `scores` with one extra term `sink` in the denominator (none = plain softmax).
fn softmax_sink(scores: &[f64], sink: Option<f64>) -> Vec<f64> {
    let m = scores.iter().cloned().fold(sink.unwrap_or(f64::MIN), f64::max);
    let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let z: f64 = e.iter().sum::<f64>() + sink.map_or(0.0, |s| (s - m).exp());
    e.iter().map(|v| v / z).collect()
}

/// Causal attention of the current position: `q` = `n_head * hd`, the cache holds rows of `n_kv * hd`; only the last `window` rows
/// are seen (0 = all).
#[allow(clippy::too_many_arguments)]
fn attention(q: &[f64], ks: &[Vec<f64>], vs: &[Vec<f64>], n_head: usize, n_kv: usize, hd: usize, window: usize, sinks: Option<&[f32]>) -> Vec<f64> {
    let group = n_head / n_kv;
    let first = if window > 0 { ks.len().saturating_sub(window) } else { 0 };
    let scale = 1.0 / (hd as f64).sqrt();
    let mut out = vec![0f64; n_head * hd];
    for h in 0..n_head {
        let g = h / group;
        let sc: Vec<f64> = (first..ks.len()).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[t][g * hd + d]).sum::<f64>() * scale).collect();
        let p = softmax_sink(&sc, sinks.map(|s| s[h] as f64));
        for d in 0..hd {
            out[h * hd + d] = p.iter().enumerate().map(|(i, p)| p * vs[first + i][g * hd + d]).sum();
        }
    }
    out
}

/// What a reference leaves out, to prove that each rule matters ("" = the right graph).
type Wrong = &'static str;

/// Liquid LFM2 (`lfm3 = false`) and LFM3.
fn lfm(w: &Weights, lfm3: bool, wrong: Wrong) -> Vec<f64> {
    let (hd, n_head, n_kv, eps) = (16usize, 2usize, 1usize, 1e-5);
    // conv = short convolution, swa = sliding window of 4 positions, attn = full attention (which lfm3 rotates through `rope_freqs`)
    let kinds: [&str; 5] = if lfm3 { ["conv", "swa", "conv", "attn", "swa"] } else { ["conv", "conv", "attn", "conv", "attn"] };
    let embd = w.get("token_embd.weight");
    let n_embd = 32usize;
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); kinds.len()];
    let mut vs = ks.clone();
    let mut state: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; 2]; n_embd]; kinds.len()];
    let mut x = Vec::new();
    for (pos, &tk) in PROMPT.iter().enumerate() {
        x = embd[tk as usize * n_embd..(tk as usize + 1) * n_embd].iter().map(|&v| v as f64).collect::<Vec<f64>>();
        for (li, kind) in kinds.iter().enumerate() {
            let p = |s: &str| format!("blk.{li}.{s}");
            let xn = rms(&x, w.get(&p("attn_norm.weight")), eps);
            let mut o = if *kind == "conv" {
                let bcx = w.lin(&p("shortconv.in_proj.weight"), &xn);
                let conv = w.get(&p("shortconv.conv.weight"));
                let mut y = vec![0f64; n_embd];
                for ch in 0..n_embd {
                    let (b, c, v) = (bcx[ch], bcx[n_embd + ch], bcx[2 * n_embd + ch]);
                    let bx = b * v;
                    let st = &mut state[li][ch];
                    if wrong == "stateless convolution" {
                        st.fill(0.0);
                    }
                    // the window: the two previous values (oldest first) and the new one, weights in the same order
                    let sum = st[0] * conv[ch * 3] as f64 + st[1] * conv[ch * 3 + 1] as f64 + bx * conv[ch * 3 + 2] as f64;
                    st[0] = st[1];
                    st[1] = bx;
                    y[ch] = c * sum;
                }
                w.lin(&p("shortconv.out_proj.weight"), &y)
            } else {
                let mut q = w.lin(&p("attn_q.weight"), &xn);
                let mut k = w.lin(&p("attn_k.weight"), &xn);
                let v = w.lin(&p("attn_v.weight"), &xn);
                for (vec, name) in [(&mut q, "attn_q_norm.weight"), (&mut k, "attn_k_norm.weight")] {
                    for head in vec.chunks_mut(hd) {
                        let n = rms(head, w.get(&p(name)), eps);
                        head.copy_from_slice(&n);
                    }
                }
                // LFM2 and the sliding layers of LFM3: base 10000; the full layers of LFM3: base 50000 and the factors of the file
                let rot = if !lfm3 || *kind == "swa" {
                    plain_rot(pos, 10000.0, hd, None)
                } else {
                    let ff = w.get("rope_freqs.weight");
                    plain_rot(pos, 50000.0, hd, if wrong == "no rope_freqs" { None } else { Some(ff) })
                };
                q.chunks_mut(hd).for_each(|h| rotate(h, &rot, false));
                k.chunks_mut(hd).for_each(|h| rotate(h, &rot, false));
                ks[li].push(f16_row(&k));
                vs[li].push(f16_row(&v));
                let window = if *kind == "swa" && wrong != "no sliding window" { 4 } else { 0 };
                let mut att = attention(&q, &ks[li], &vs[li], n_head, n_kv, hd, window, None);
                if lfm3 && wrong != "no head gate" {
                    let gate = w.lin(&p("attn_gate.weight"), &xn);
                    for (h, head) in att.chunks_mut(hd).enumerate() {
                        head.iter_mut().for_each(|a| *a *= sigmoid(gate[h]));
                    }
                }
                w.lin(&p("attn_output.weight"), &att)
            };
            if lfm3 && wrong != "no sandwich norms" {
                o = rms(&o, w.get(&p("post_attention_norm.weight")), eps);
            }
            add(&mut x, &o);
            let xn = rms(&x, w.get(&p("ffn_norm.weight")), eps);
            let gate = w.lin(&p("ffn_gate.weight"), &xn);
            let up = w.lin(&p("ffn_up.weight"), &xn);
            let mut ff = w.lin(&p("ffn_down.weight"), &silu_mul(&gate, &up));
            if lfm3 && wrong != "no sandwich norms" {
                ff = rms(&ff, w.get(&p("post_ffw_norm.weight")), eps);
            }
            add(&mut x, &ff);
        }
    }
    let final_norm = if w.has("token_embd_norm.weight") { "token_embd_norm.weight" } else { "output_norm.weight" };
    w.lin("token_embd.weight", &rms(&x, w.get(final_norm), eps))
}

/// Qwen3.5: layers 0 and 2 are Gated DeltaNet, 1 and 3 gated attention (full attention interval 2).
fn qwen35(w: &Weights, wrong: Wrong) -> Vec<f64> {
    let (n_embd, hd, n_head, eps) = (32usize, 16usize, 2usize, 1e-6);
    let (s, h_k, h_v, ck) = (8usize, 2usize, 4usize, 4usize);
    let (key_dim, conv_dim) = (s * h_k, 2 * s * h_k + s * h_v);
    let embd = w.get("token_embd.weight");
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 4];
    let mut vs = ks.clone();
    let mut conv_state: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; ck - 1]; conv_dim]; 4];
    let mut m: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; s * s]; h_v]; 4];
    let mut x = Vec::new();
    for (pos, &tk) in PROMPT.iter().enumerate() {
        x = embd[tk as usize * n_embd..(tk as usize + 1) * n_embd].iter().map(|&v| v as f64).collect::<Vec<f64>>();
        for li in 0..4 {
            let p = |n: &str| format!("blk.{li}.{n}");
            let xn = rms(&x, w.get(&p("attn_norm.weight")), eps);
            let o = if li % 2 == 0 {
                let qkv = w.lin(&p("attn_qkv.weight"), &xn);
                let z = w.lin(&p("attn_gate.weight"), &xn);
                let beta = w.lin(&p("ssm_beta.weight"), &xn);
                let alpha = w.lin(&p("ssm_alpha.weight"), &xn);
                let conv = w.get(&p("ssm_conv1d.weight"));
                let mut c = vec![0f64; conv_dim];
                for ch in 0..conv_dim {
                    let st = &mut conv_state[li][ch];
                    let mut sum: f64 = st.iter().enumerate().map(|(t, v)| v * conv[ch * ck + t] as f64).sum();
                    sum += qkv[ch] * conv[ch * ck + ck - 1] as f64;
                    c[ch] = sum * sigmoid(sum);
                    st.remove(0);
                    st.push(qkv[ch]);
                }
                // L2 norm of every key head of q and k
                for h in 0..h_k {
                    for base in [h * s, key_dim + h * s] {
                        let ss: f64 = c[base..base + s].iter().map(|v| v * v).sum();
                        let inv = 1.0 / (ss + eps).sqrt();
                        c[base..base + s].iter_mut().for_each(|v| *v *= inv);
                    }
                }
                let (dt, a) = (w.get(&p("ssm_dt.bias")), w.get(&p("ssm_a")));
                let mut core = Vec::with_capacity(s * h_v);
                for h in 0..h_v {
                    // Qwen3.5 tiles the key heads over the value heads (Qwen3-Next repeats each one in a run)
                    let kh = h % h_k;
                    let (q, k) = (&c[kh * s..(kh + 1) * s], &c[key_dim + kh * s..key_dim + (kh + 1) * s]);
                    let v = &c[2 * key_dim + h * s..2 * key_dim + (h + 1) * s];
                    let arg = alpha[h] + dt[h] as f64;
                    let soft = if arg > 20.0 { arg } else { (1.0 + arg.exp()).ln() };
                    let decay = if wrong == "no decay gate" { 1.0 } else { (soft * a[h] as f64).exp() };
                    let b = sigmoid(beta[h]);
                    let st = &mut m[li][h];
                    st.iter_mut().for_each(|v| *v *= decay);
                    for j in 0..s {
                        let dot: f64 = (0..s).map(|i| st[j * s + i] * k[i]).sum();
                        let delta = (v[j] - dot) * b;
                        (0..s).for_each(|i| st[j * s + i] += delta * k[i]);
                    }
                    let out: Vec<f64> = (0..s).map(|j| (0..s).map(|i| st[j * s + i] * q[i]).sum::<f64>() / (s as f64).sqrt()).collect();
                    let normed = rms(&out, w.get(&p("ssm_norm.weight")), eps);
                    for (j, n) in normed.iter().enumerate() {
                        let zz = z[h * s + j];
                        core.push(n * if wrong == "no output gate on the state" { 1.0 } else { zz * sigmoid(zz) });
                    }
                }
                w.lin(&p("ssm_out.weight"), &core)
            } else {
                let qg = w.lin(&p("attn_q.weight"), &xn);
                let mut k = w.lin(&p("attn_k.weight"), &xn);
                let v = w.lin(&p("attn_v.weight"), &xn);
                // per head the row of `attn_q` is [query | gate]
                let mut q: Vec<f64> = (0..n_head).flat_map(|h| qg[h * 2 * hd..h * 2 * hd + hd].to_vec()).collect();
                for head in q.chunks_mut(hd) {
                    let n = rms(head, w.get(&p("attn_q_norm.weight")), eps);
                    head.copy_from_slice(&n);
                }
                for head in k.chunks_mut(hd) {
                    let n = rms(head, w.get(&p("attn_k_norm.weight")), eps);
                    head.copy_from_slice(&n);
                }
                let rot = plain_rot(pos, 10000.0, hd, None);
                q.chunks_mut(hd).for_each(|h| rotate(h, &rot, false));
                k.chunks_mut(hd).for_each(|h| rotate(h, &rot, false));
                ks[li].push(f16_row(&k));
                vs[li].push(f16_row(&v));
                let mut att = attention(&q, &ks[li], &vs[li], n_head, 1, hd, 0, None);
                if wrong != "no attention gate" {
                    for h in 0..n_head {
                        for d in 0..hd {
                            att[h * hd + d] *= sigmoid(qg[h * 2 * hd + hd + d]);
                        }
                    }
                }
                w.lin(&p("attn_output.weight"), &att)
            };
            add(&mut x, &o);
            let xn = rms(&x, w.get(&p("post_attention_norm.weight")), eps);
            let gate = w.lin(&p("ffn_gate.weight"), &xn);
            let up = w.lin(&p("ffn_up.weight"), &xn);
            add(&mut x, &w.lin(&p("ffn_down.weight"), &silu_mul(&gate, &up)));
        }
    }
    w.lin("token_embd.weight", &rms(&x, w.get("output_norm.weight"), eps))
}

/// The routed experts of one MoE layer: `picks` = `(expert, weight)`, `bias` = one vector per expert and projection (gpt-oss).
fn expert_sum(w: &Weights, li: usize, xn: &[f64], picks: &[(usize, f64)], n_ff: usize, oss: bool) -> Vec<f64> {
    let p = |n: &str| format!("blk.{li}.{n}");
    let n_embd = xn.len();
    let mut sum = vec![0f64; n_embd];
    for &(e, weight) in picks {
        let mut gate = w.mul(&p("ffn_gate_exps.weight"), xn, e * n_ff, n_ff);
        let mut up = w.mul(&p("ffn_up_exps.weight"), xn, e * n_ff, n_ff);
        let act: Vec<f64> = if oss {
            gate.iter_mut().zip(&w.get(&p("ffn_gate_exps.bias"))[e * n_ff..]).for_each(|(a, b)| *a += *b as f64);
            up.iter_mut().zip(&w.get(&p("ffn_up_exps.bias"))[e * n_ff..]).for_each(|(a, b)| *a += *b as f64);
            gate.iter().zip(&up).map(|(&g, &u)| {
                let g = g.min(7.0);
                g * sigmoid(1.702 * g) * (u.clamp(-7.0, 7.0) + 1.0)
            }).collect()
        } else {
            silu_mul(&gate, &up)
        };
        let mut down = w.mul(&p("ffn_down_exps.weight"), &act, e * n_embd, n_embd);
        if oss {
            down.iter_mut().zip(&w.get(&p("ffn_down_exps.bias"))[e * n_embd..]).for_each(|(a, b)| *a += *b as f64);
        }
        sum.iter_mut().zip(&down).for_each(|(a, b)| *a += weight * b);
    }
    sum
}

/// Indices and softmax probabilities of the `k` largest of `keys` (ties: lower index). `over_all`: the softmax runs over every expert,
/// else over the chosen ones only.
fn top_k(keys: &[f64], k: usize, over_all: bool) -> Vec<(usize, f64)> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]).then(a.cmp(&b)));
    order.truncate(k);
    let mx = keys[order[0]];
    let denom: f64 = if over_all { keys.iter().map(|v| (v - mx).exp()).sum() } else { order.iter().map(|&e| (keys[e] - mx).exp()).sum() };
    order.into_iter().map(|e| (e, (keys[e] - mx).exp() / denom)).collect()
}

/// DeepSeek-V2: MLA with a dense first layer and two MoE layers with a shared expert.
fn deepseek2(w: &Weights, wrong: Wrong) -> Vec<f64> {
    let (n_embd, n_head, nope, rope, vh, rank, eps) = (32usize, 2usize, 16usize, 8usize, 16usize, 16usize, 1e-6);
    // YaRN factor 4 over 128 positions, log multiplier 0.1 (= mscale_all_dim 1): the rotation keeps magnitude 1, the scores are scaled
    let mscale = 1.0 + 0.1 * 4f64.ln();
    let scale = if wrong == "no mscale" { 1.0 } else { mscale * mscale } / ((nope + rope) as f64).sqrt();
    let qh = nope + rope;
    let embd = w.get("token_embd.weight");
    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>)>> = vec![Vec::new(); 3];
    let mut x = Vec::new();
    for (pos, &tk) in PROMPT.iter().enumerate() {
        x = embd[tk as usize * n_embd..(tk as usize + 1) * n_embd].iter().map(|&v| v as f64).collect::<Vec<f64>>();
        for li in 0..3 {
            let p = |n: &str| format!("blk.{li}.{n}");
            let xn = rms(&x, w.get(&p("attn_norm.weight")), eps);
            let rot = if wrong == "plain RoPE" { plain_rot(pos, 10000.0, rope, None) } else { yarn_rot(pos, 10000.0, rope, 4.0, 128.0, 1.0) };
            let mut q = w.lin(&p("attn_q.weight"), &xn);
            q.chunks_mut(qh).for_each(|h| rotate(&mut h[nope..], &rot, true));
            let kv = w.lin(&p("attn_kv_a_mqa.weight"), &xn);
            let c = rms(&kv[..rank], w.get(&p("attn_kv_a_norm.weight")), eps);
            let mut pe = kv[rank..].to_vec();
            rotate(&mut pe, &rot, true);
            cache[li].push((f16_row(&c), f16_row(&pe)));
            // the key and value of head h are W_k_h c and W_v_h c (rows of attn_kv_b: per head nope key rows, then vh value rows)
            let mut att = Vec::with_capacity(n_head * vh);
            for h in 0..n_head {
                let sc: Vec<f64> = cache[li]
                    .iter()
                    .map(|(c, pe)| {
                        let key = w.mul(&p("attn_kv_b.weight"), c, h * (nope + vh), nope);
                        let a: f64 = (0..nope).map(|d| q[h * qh + d] * key[d]).sum();
                        let b: f64 = (0..rope).map(|d| q[h * qh + nope + d] * pe[d]).sum();
                        (a + b) * scale
                    })
                    .collect();
                let pr = softmax_sink(&sc, None);
                let values: Vec<Vec<f64>> = cache[li].iter().map(|(c, _)| w.mul(&p("attn_kv_b.weight"), c, h * (nope + vh) + nope, vh)).collect();
                att.extend((0..vh).map(|d| pr.iter().zip(&values).map(|(p, v)| p * v[d]).sum::<f64>()));
            }
            add(&mut x, &w.lin(&p("attn_output.weight"), &att));
            let xn = rms(&x, w.get(&p("ffn_norm.weight")), eps);
            let ff = if li == 0 {
                let gate = w.lin(&p("ffn_gate.weight"), &xn);
                let up = w.lin(&p("ffn_up.weight"), &xn);
                w.lin(&p("ffn_down.weight"), &silu_mul(&gate, &up))
            } else {
                let mut picks = top_k(&w.lin(&p("ffn_gate_inp.weight"), &xn), 2, true);
                if wrong == "renormalised experts" {
                    let s: f64 = picks.iter().map(|e| e.1).sum();
                    picks.iter_mut().for_each(|e| e.1 /= s);
                }
                let mut ff = expert_sum(w, li, &xn, &picks, 32, false);
                if wrong != "no shared expert" {
                    let gate = w.lin(&p("ffn_gate_shexp.weight"), &xn);
                    let up = w.lin(&p("ffn_up_shexp.weight"), &xn);
                    add(&mut ff, &w.lin(&p("ffn_down_shexp.weight"), &silu_mul(&gate, &up)));
                }
                ff
            };
            add(&mut x, &ff);
        }
    }
    w.lin("output.weight", &rms(&x, w.get("output_norm.weight"), eps))
}

/// gpt-oss: layer 0 slides over 4 positions, layer 1 sees everything.
fn gpt_oss(w: &Weights, wrong: Wrong) -> Vec<f64> {
    let (n_embd, n_head, n_kv, hd, n_ff, eps) = (32usize, 2usize, 1usize, 16usize, 32usize, 1e-6);
    let mag = 1.0 + 0.1 * 4f64.ln(); // YaRN factor 4: ggml's magnitude stays on the rotation
    let embd = w.get("token_embd.weight");
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 2];
    let mut vs = ks.clone();
    let mut x = Vec::new();
    for (pos, &tk) in PROMPT.iter().enumerate() {
        x = embd[tk as usize * n_embd..(tk as usize + 1) * n_embd].iter().map(|&v| v as f64).collect::<Vec<f64>>();
        for li in 0..2 {
            let p = |n: &str| format!("blk.{li}.{n}");
            let biased = |v: &mut Vec<f64>, name: &str| {
                if wrong != "no biases" {
                    v.iter_mut().zip(w.get(&p(name))).for_each(|(a, b)| *a += *b as f64);
                }
            };
            let xn = rms(&x, w.get(&p("attn_norm.weight")), eps);
            let mut q = w.lin(&p("attn_q.weight"), &xn);
            let mut k = w.lin(&p("attn_k.weight"), &xn);
            let mut v = w.lin(&p("attn_v.weight"), &xn);
            biased(&mut q, "attn_q.bias");
            biased(&mut k, "attn_k.bias");
            biased(&mut v, "attn_v.bias");
            let rot = yarn_rot(pos, 10000.0, hd, 4.0, 6.0, mag);
            q.chunks_mut(hd).for_each(|h| rotate(h, &rot, false));
            k.chunks_mut(hd).for_each(|h| rotate(h, &rot, false));
            ks[li].push(f16_row(&k));
            vs[li].push(f16_row(&v));
            let window = if li == 0 && wrong != "no sliding window" { 4 } else { 0 };
            let sinks = if wrong == "no sinks" { None } else { Some(w.get(&p("attn_sinks.weight"))) };
            let att = attention(&q, &ks[li], &vs[li], n_head, n_kv, hd, window, sinks);
            let mut o = w.lin(&p("attn_output.weight"), &att);
            biased(&mut o, "attn_output.bias");
            add(&mut x, &o);
            let xn = rms(&x, w.get(&p("post_attention_norm.weight")), eps);
            let mut logits = w.lin(&p("ffn_gate_inp.weight"), &xn);
            biased(&mut logits, "ffn_gate_inp.bias");
            let picks = top_k(&logits, 2, wrong == "softmax over all experts");
            add(&mut x, &expert_sum(w, li, &xn, &picks, n_ff, true));
        }
    }
    w.lin("output.weight", &rms(&x, w.get("output_norm.weight"), eps))
}

fn reference(arch: &str, w: &Weights, wrong: Wrong) -> Vec<f64> {
    match arch {
        "lfm2" => lfm(w, false, wrong),
        "lfm3" => lfm(w, true, wrong),
        "qwen35" => qwen35(w, wrong),
        "deepseek2" => deepseek2(w, wrong),
        "gpt-oss" => gpt_oss(w, wrong),
        _ => unreachable!("{arch}"),
    }
}

/// The largest difference of the engine (token by token, and in one batch) from the reference, and the tolerance.
fn compare(arch: &str, wrong: Wrong) -> (f64, f64) {
    let m = Model::load_with(&fixture(arch), false).unwrap_or_else(|e| panic!("{arch}: {e}"));
    let w = Weights::read(arch);
    let mut want = reference(arch, &w, wrong);
    want.truncate(m.cfg.n_vocab);
    let scale = want.iter().fold(0f64, |s, v| s.max(v.abs()));
    let diff = |l: &[f32]| {
        assert_eq!(l.len(), want.len(), "{arch}: logits length");
        l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
    };
    let d = diff(&sequential(&m, &PROMPT)).max(diff(&batched(&m, &PROMPT)));
    (d, 3e-3 * scale.max(1.0))
}

const ARCHS: [&str; 5] = ["lfm2", "lfm3", "qwen35", "deepseek2", "gpt-oss"];

#[test]
fn the_other_fixtures_match_the_f64_reference() {
    let plant: u32 = std::env::var("BURITI_PLANT_A27_SYNTH2").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for arch in ARCHS {
        if float_act() && arch == "lfm2" {
            continue; // Q8_0: no int8 activations in this mode
        }
        let wrong = match (plant, arch) {
            (1, "lfm3") => "no sliding window",
            (2, "deepseek2") => "no shared expert",
            (3, "qwen35") => "no decay gate",
            (4, "gpt-oss") => "no sinks",
            (5, "lfm2") => "stateless convolution",
            _ => "",
        };
        let (d, tol) = compare(arch, wrong);
        eprintln!("synthetic {arch}: diff from the f64 reference {d:.2e} (tol {tol:.1e})");
        assert!(d < tol, "{arch}: the engine is far from the reference: {d} (tol {tol})");
    }
}

/// Each rule of the reference has to matter: a reference without it must be far from the engine (at least 3 times the tolerance).
#[test]
fn a_wrong_rule_in_the_other_references_is_visible() {
    // "no rope_freqs" (lfm3) is not in this list: the factors only switch off pairs whose angle is tiny at base 50000 over 9
    // positions (measured with a JavaScript copy of the reference: 0.3 of the tolerance)
    let wrong: [(&str, Wrong); 14] = [
        ("lfm2", "stateless convolution"),
        ("lfm3", "stateless convolution"),
        ("lfm3", "no sliding window"),
        ("lfm3", "no head gate"),
        ("lfm3", "no sandwich norms"),
        ("qwen35", "no decay gate"),
        ("qwen35", "no output gate on the state"),
        ("qwen35", "no attention gate"),
        ("deepseek2", "no mscale"),
        ("deepseek2", "no shared expert"),
        ("deepseek2", "renormalised experts"),
        ("gpt-oss", "no sinks"),
        ("gpt-oss", "no biases"),
        ("gpt-oss", "softmax over all experts"),
    ];
    for (arch, what) in wrong {
        if float_act() && arch == "lfm2" {
            continue;
        }
        let (d, tol) = compare(arch, what);
        assert!(d > 3.0 * tol, "{arch}: the reference with '{what}' is not told apart (diff {d}, tol {tol})");
    }
}
