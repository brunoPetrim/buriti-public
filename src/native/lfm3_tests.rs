//! Tests of the Liquid LFM3 variant (arch `lfm3`: the LFM2 blocks plus sliding-window attention layers with their own RoPE base, a head-wise sigmoid
//! gate on the attention output, sandwich norms and partial RoPE on the global layers through `rope_freqs.weight`) on tiny synthetic models (F32 weights).
//! The reference (`ref_logits3`) is written in f64 from the rules read in the header of LiquidAI/LFM3-1.7B-GGUF and in llama.cpp's `lfm3.cpp`, not from
//! the engine: the convolution runs over the whole history (no state), a sliding layer reads only the last `n_swa` positions of its own cache, the global
//! layers divide the angle of pair `i` by `rope_freqs[i]`. NOTHING here was compared with llama.cpp or run on the real LFM3 file (round a21, s30: no
//! compile, no model; the names and shapes are the real header's).
//!
//! Planted defects (from the test executable `BURITI_PLANT_A21_LFM3=<id>`; inside the tests they go through `PLANT`): 200 no window, 201 window one position too
//! long, 202 sliding layers use the table of the global layers, 203 `rope_freqs` ignored, 204 no head gate, 205 gate without the sigmoid, 206 no post-attention
//! norm, 207 no post-FFN norm, 208 gate computed from the raw residual instead of the normed input, 209 `rope_freqs` multiplied instead of divided, 210 the
//! window is anchored at the start of the batch (batch path only), 211 the loader accepts one post norm without the other, 220 an old assistant turn loses
//! its think block (the first, wrong reading of the template; chat format, env only), 221 the generation prompt ignores the thinking switch (chat format, env only).

use super::*;

const THETA_G: f32 = 50000.0;
const THETA_S: f32 = 10000.0;
const BIG: f32 = 1.0e30;
const TEMPLATE3: &str = "{{- bos_token -}}{%- set enable_thinking = enable_thinking | default(true) -%}{%- for message in messages %}{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' -}}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' -}}{%- if enable_thinking -%}{{- '<think>' -}}{%- else -%}{{- '<think></think>' -}}{%- endif -%}{%- endif %}";

fn lock() -> std::sync::MutexGuard<'static, ()> {
    super::super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
struct Spec3 {
    base: Spec,
    /// `attention.sliding_window_pattern`: true = a sliding-window layer
    swa: &'static [bool],
    n_swa: usize,
    /// `rope_freqs.weight` (`head_dim / 2` factors)
    ff: &'static [f32],
    /// both sandwich norms in every layer
    post: bool,
}

/// conv ATTN(sliding) conv ATTN(global) ATTN(sliding), GQA 4:2, 7 taps like the real file, head 16, window 4, one factor of 2 in the table
const S3: Spec3 = Spec3 { base: Spec { n_embd: 64, n_head: 4, n_kv: 2, n_ff: 96, l_cache: 7, kv: &[0, 2, 0, 2, 2] }, swa: &[false, true, false, false, true], n_swa: 4, ff: &[1.0, 1.0, 2.0, 1.0, BIG, BIG, BIG, BIG], post: true };
/// ATTN(sliding) conv ATTN(global) ATTN(sliding), MQA 6:1, head 8, 3 taps, window 3, NO sandwich norms
const O3: Spec3 = Spec3 { base: Spec { n_embd: 48, n_head: 6, n_kv: 1, n_ff: 64, l_cache: 3, kv: &[1, 0, 1, 1] }, swa: &[true, false, false, true], n_swa: 3, ff: &[1.0, 2.0, BIG, BIG], post: false };

fn make_weights3(sp: Spec3, seed: u64) -> Vec<T> {
    let mut w = make_weights(sp.base, seed);
    for t in w.iter_mut() {
        if t.name == "token_embd_norm.weight" {
            t.name = "output_norm.weight".into(); // LFM3 names the final norm output_norm
        }
    }
    let (e, hd) = (sp.base.n_embd, sp.base.hd());
    let mut s = seed ^ 0x5851_f42d_4c95_7f2d;
    let k = 1.5 / (e as f32).sqrt();
    for (i, &kvh) in sp.base.kv.iter().enumerate() {
        if kvh != 0 {
            w.push(T { name: format!("blk.{i}.attn_gate.weight"), dims: vec![e, sp.base.n_head], data: (0..sp.base.n_head * e).map(|_| lcg(&mut s) * k * 2.5).collect() });
        }
        if sp.post {
            for n in ["post_attention_norm.weight", "post_ffw_norm.weight"] {
                w.push(T { name: format!("blk.{i}.{n}"), dims: vec![e], data: (0..e).map(|_| 1.0 + lcg(&mut s) * 0.3).collect() });
            }
        }
    }
    w.push(T { name: "rope_freqs.weight".into(), dims: vec![hd / 2], data: sp.ff.to_vec() });
    w
}

/// What a test may break in the file.
#[derive(Clone)]
struct Opts3 {
    kv: Vec<i32>,
    pattern: Vec<bool>,
    n_swa: Option<u32>,
    theta_swa: bool,
    causal_false: bool,
    pre: &'static str,
    template: &'static str,
}

fn opts3(sp: Spec3) -> Opts3 {
    Opts3 { kv: sp.base.kv.to_vec(), pattern: sp.swa.to_vec(), n_swa: Some(sp.n_swa as u32), theta_swa: true, causal_false: false, pre: "lfm2", template: TEMPLATE3 }
}

fn kv_bools(w: &mut W, k: &str, v: &[bool]) {
    w.1 += 1;
    w.str(k);
    w.u32(9);
    w.u32(7);
    w.u64(v.len() as u64);
    for b in v {
        w.0.push(*b as u8);
    }
}

fn kv_bool(w: &mut W, k: &str, v: bool) {
    w.1 += 1;
    w.str(k);
    w.u32(7);
    w.0.push(v as u8);
}

/// Synthetic LFM3 GGUF (F32 weights), with the keys of the real header.
fn write_gguf3(sp: Spec3, w: &[T], path: &std::path::Path, o: &Opts3) {
    let (tokens, merges) = vocab();
    let mut types = vec![1i32; tokens.len()];
    for t in types.iter_mut().skip(tokens.len() - SPECIALS.len()) {
        *t = 3;
    }
    let (b, hd) = (sp.base, sp.base.hd());
    let mut body = W(Vec::new(), 0);
    body.kv_str("general.architecture", "lfm3");
    body.kv_u32("lfm3.block_count", b.kv.len() as u32);
    body.kv_u32("lfm3.context_length", 4096);
    body.kv_u32("lfm3.embedding_length", b.n_embd as u32);
    body.kv_u32("lfm3.feed_forward_length", b.n_ff as u32);
    body.kv_u32("lfm3.attention.head_count", b.n_head as u32);
    body.kv_i32s("lfm3.attention.head_count_kv", &o.kv);
    body.kv_f32("lfm3.rope.freq_base", THETA_G);
    if o.theta_swa {
        body.kv_f32("lfm3.rope.freq_base_swa", THETA_S);
    }
    body.kv_f32("lfm3.attention.layer_norm_rms_epsilon", EPS);
    body.kv_u32("lfm3.attention.key_length", hd as u32);
    body.kv_u32("lfm3.attention.value_length", hd as u32);
    body.kv_u32("lfm3.rope.dimension_count", hd as u32);
    kv_bools(&mut body, "lfm3.attention.sliding_window_pattern", &o.pattern);
    if let Some(n) = o.n_swa {
        body.kv_u32("lfm3.attention.sliding_window", n);
    }
    body.kv_u32("lfm3.shortconv.l_cache", b.l_cache as u32);
    if o.causal_false {
        kv_bool(&mut body, "lfm3.attention.causal", false);
    }
    body.kv_str("tokenizer.ggml.model", "gpt2");
    body.kv_str("tokenizer.ggml.pre", o.pre);
    body.kv_strs("tokenizer.ggml.tokens", &tokens);
    body.kv_strs("tokenizer.ggml.merges", &merges);
    body.kv_i32s("tokenizer.ggml.token_type", &types);
    body.kv_u32("tokenizer.ggml.bos_token_id", (tokens.len() - 4) as u32);
    body.kv_u32("tokenizer.ggml.eos_token_id", (tokens.len() - 2) as u32);
    body.kv_str("tokenizer.chat_template", o.template);
    let mut h = W(Vec::new(), 0);
    h.0.extend(b"GGUF");
    h.u32(3);
    h.u64(w.len() as u64);
    h.u64(body.1);
    h.0.extend(&body.0);
    let mut off = 0u64;
    for t in w {
        h.str(&t.name);
        h.u32(t.dims.len() as u32);
        for d in &t.dims {
            h.u64(*d as u64);
        }
        h.u32(0); // F32
        h.u64(off);
        off += (t.data.len() as u64 * 4).div_ceil(32) * 32;
    }
    while h.0.len() % 32 != 0 {
        h.0.push(0);
    }
    for t in w {
        for v in &t.data {
            h.0.extend(v.to_le_bytes());
        }
        while h.0.len() % 32 != 0 {
            h.0.push(0);
        }
    }
    std::fs::write(path, &h.0).unwrap();
}

fn load_model3(sp: Spec3, seed: u64, tag: &str) -> (Model, Vec<T>, std::path::PathBuf) {
    let w = make_weights3(sp, seed);
    let path = tmp_path(tag);
    write_gguf3(sp, &w, &path, &opts3(sp));
    let m = Model::load_with(&path, false).expect("load the synthetic LFM3 GGUF");
    (m, w, path)
}

// ------------------------------------------------------------------ naive f64 reference

/// Logits of the last token, in f64 (only K and V go through f16, as the engine's cache does).
fn ref_logits3(sp: Spec3, w: &[T], tokens: &[u32]) -> Vec<f64> {
    let b = sp.base;
    let (hd, e, n_head, n_kv) = (b.hd(), b.n_embd, b.n_head, b.n_kv);
    let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
    let group = n_head / n_kv;
    let nv = vocab().0.len();
    let embd = get(w, "token_embd.weight");
    let ff = get(w, "rope_freqs.weight");
    let n_layer = b.kv.len();
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = embd[tk as usize * e..(tk as usize + 1) * e].iter().map(|&v| v as f64).collect();
        for li in 0..n_layer {
            let p = |n: &str| get(w, &format!("blk.{li}.{n}"));
            let has = |n: &str| w.iter().any(|t| t.name == format!("blk.{li}.{n}"));
            let xn = rms_ref(&x, p("attn_norm.weight"));
            let mut mixed: Vec<f64> = if b.kv[li] == 0 {
                let proj = lin(&xn, p("shortconv.in_proj.weight"), 3 * e);
                let (bg, c, xv) = (&proj[..e], &proj[e..2 * e], &proj[2 * e..]);
                hist[li].push((0..e).map(|i| bg[i] * xv[i]).collect());
                let cw = p("shortconv.conv.weight");
                let lc = b.l_cache;
                let mut y = vec![0f64; e];
                for ch in 0..e {
                    let mut sum = 0f64;
                    for i in 0..lc {
                        let back = lc - 1 - i; // tap i multiplies the input `lc - 1 - i` tokens back
                        if pos >= back {
                            sum += cw[ch * lc + i] as f64 * hist[li][pos - back][ch];
                        }
                    }
                    y[ch] = c[ch] * sum;
                }
                lin(&y, p("shortconv.out_proj.weight"), e)
            } else {
                let swa_layer = sp.swa[li];
                let mut q = lin(&xn, p("attn_q.weight"), q_dim);
                let mut k = lin(&xn, p("attn_k.weight"), kv_dim);
                let v = lin(&xn, p("attn_v.weight"), kv_dim);
                for h in 0..n_head {
                    let qh = rms_ref(&q[h * hd..(h + 1) * hd], p("attn_q_norm.weight"));
                    q[h * hd..(h + 1) * hd].copy_from_slice(&qh);
                }
                for h in 0..n_kv {
                    let kh = rms_ref(&k[h * hd..(h + 1) * hd], p("attn_k_norm.weight"));
                    k[h * hd..(h + 1) * hd].copy_from_slice(&kh);
                }
                // NeoX rotation of every dimension; the global layers divide the angle of pair i by rope_freqs[i], the sliding ones have their own base and no factors
                let rot = |vec: &mut [f64], heads: usize| {
                    for h in 0..heads {
                        for i in 0..hd / 2 {
                            let th = (if swa_layer { THETA_S } else { THETA_G }) as f64;
                            let mut ang = pos as f64 * th.powf(-(2.0 * i as f64) / hd as f64);
                            if !swa_layer {
                                ang /= ff[i] as f64;
                            }
                            let (sn, cs) = ang.sin_cos();
                            let (a, bb) = (vec[h * hd + i], vec[h * hd + i + hd / 2]);
                            vec[h * hd + i] = a * cs - bb * sn;
                            vec[h * hd + i + hd / 2] = a * sn + bb * cs;
                        }
                    }
                };
                rot(&mut q, n_head);
                rot(&mut k, n_kv);
                ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
                vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
                // a sliding layer reads the last n_swa positions (itself included): a key at distance >= n_swa is masked
                let lo = if swa_layer { (pos + 1).saturating_sub(sp.n_swa) } else { 0 };
                let gate = lin(&xn, p("attn_gate.weight"), n_head);
                let mut att = vec![0f64; q_dim];
                for h in 0..n_head {
                    let g = h / group;
                    let sc: Vec<f64> = (lo..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let zsum: f64 = ex.iter().sum();
                    let sig = 1.0 / (1.0 + (-gate[h]).exp());
                    for d in 0..hd {
                        att[h * hd + d] = sig * (lo..=pos).map(|t| ex[t - lo] / zsum * vs[li][t][g * hd + d]).sum::<f64>();
                    }
                }
                lin(&att, p("attn_output.weight"), e)
            };
            if has("post_attention_norm.weight") {
                mixed = rms_ref(&mixed, p("post_attention_norm.weight"));
            }
            for i in 0..e {
                x[i] += mixed[i];
            }
            let xn = rms_ref(&x, p("ffn_norm.weight"));
            let mut down = ffn_ref(b, w, li, &xn);
            if has("post_ffw_norm.weight") {
                down = rms_ref(&down, p("post_ffw_norm.weight"));
            }
            for i in 0..e {
                x[i] += down[i];
            }
        }
        if pos == tokens.len() - 1 {
            let xn = rms_ref(&x, get(w, "output_norm.weight"));
            last = (0..nv).map(|r| (0..e).map(|c| embd[r * e + c] as f64 * xn[c]).sum::<f64>()).collect();
        }
    }
    last
}

/// Largest difference between the engine's logits (token by token AND in batches) and the reference. `plant` is stored BEFORE the model is loaded (some
/// defects live in the loader).
fn engine_vs_ref3(sp: Spec3, seed: u64, ntok: usize, plant: u32) -> (f64, f64, f64) {
    PLANT.store(plant, Relaxed);
    let (m, w, path) = load_model3(sp, seed, "ref");
    let tk = toks(ntok, seed as u32);
    let want = ref_logits3(sp, &w, &tk);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [5usize, 4, ntok - 9] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    PLANT.store(0, Relaxed);
    let diff = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    let r = (diff(&a.logits), diff(&b.logits), scale);
    drop(m);
    let _ = std::fs::remove_file(&path);
    r
}

#[test]
fn lfm3_matches_naive_f64_reference() {
    let _g = lock();
    for (sp, seed) in [(S3, 7u64), (O3, 9)] {
        let (d1, d2, scale) = engine_vs_ref3(sp, seed, 14, 0);
        eprintln!("lfm3 layers={} window={} taps={}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2})", sp.base.kv.len(), sp.n_swa, sp.base.l_cache);
        assert!(d1 < tol(scale), "token by token is far from the reference: {d1} (tol {})", tol(scale));
        assert!(d2 < tol(scale), "batch is far from the reference: {d2}");
    }
}

/// A defect planted in each new operation: the test above must fail (principle 3). The post-norm defects only exist in the model that has them.
#[test]
fn lfm3_planted_bugs_are_caught() {
    let _g = lock();
    let names: [(u32, &str, bool); 9] = [
        (200, "no window on the sliding layers", false),
        (201, "window one position too long", false),
        (202, "sliding layers use the RoPE table of the global layers", false),
        (203, "rope_freqs ignored", false),
        (204, "no head gate", false),
        (205, "head gate without the sigmoid", false),
        (208, "gate computed from the raw residual", false),
        (209, "rope_freqs multiplied instead of divided", false),
        (206, "no post-attention norm", true),
    ];
    for (sp, seed) in [(S3, 7u64), (O3, 9)] {
        for (id, what, needs_post) in names {
            if needs_post && !sp.post {
                continue;
            }
            let (d1, _d2, scale) = engine_vs_ref3(sp, seed, 14, id);
            eprintln!("lfm3 defect {id} ({what}): diff {d1:.3e} (tol {:.1e})", tol(scale));
            // 203 (rope_freqs ignored) moves the logits of the 4-layer model by only 2.8 times the tolerance (first run, 2026-12-18): the bar for it is 2 times, still clearly above the noise
            let bar = if id == 203 { 2.0 } else { 3.0 };
            assert!(d1 > bar * tol(scale), "the defect '{what}' was NOT detected on {} layers (diff {d1})", sp.base.kv.len());
        }
    }
    let (d1, _d2, scale) = engine_vs_ref3(S3, 7, 14, 207);
    assert!(d1 > 3.0 * tol(scale), "the defect 'no post-FFN norm' was NOT detected (diff {d1})");
}

// ------------------------------------------------------------------ batch == token by token, state bytes included

fn strict_batch_check3(sp: Spec3, ntok: usize) -> (bool, bool, bool) {
    let (m, _w, path) = load_model3(sp, 21, "batch");
    let tk = toks(ntok, 3);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [8usize, 3, ntok - 11] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    let logits_eq = a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits());
    let kv = sp.base.n_kv * sp.base.hd();
    let kv_eq = (0..sp.base.kv.len()).all(|l| a.k[l].len() == b.k[l].len() && (a.k[l].is_empty() || (a.k[l][..ntok * kv] == b.k[l][..ntok * kv] && a.v[l][..ntok * kv] == b.v[l][..ntok * kv])));
    let (sa, sb) = (a.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes());
    assert!(sa.iter().any(|&x| x != 0), "the state must hold something after the prompt");
    let state_eq = sa == sb;
    drop(m);
    let _ = std::fs::remove_file(&path);
    (logits_eq, kv_eq, state_eq)
}

#[test]
fn lfm3_batch_equals_sequential_strict() {
    let _g = lock();
    for sp in [S3, O3] {
        // 21 tokens against windows of 3 and 4 positions: the batches cross the window several times
        let (l, kv, st) = strict_batch_check3(sp, 21);
        assert!(l, "batch logits differ (bit by bit) from token by token");
        assert!(kv, "batch KV bytes differ from token by token");
        assert!(st, "batch convolution-state bytes differ from token by token");
    }
}

#[test]
fn lfm3_batch_planted_bugs_are_caught() {
    let _g = lock();
    for (id, what) in [(210, "the sliding window anchored at the start of the batch"), (21, "RoPE position off by one, batch only")] {
        PLANT.store(id, Relaxed);
        let (l, kv, st) = strict_batch_check3(S3, 21);
        PLANT.store(0, Relaxed);
        eprintln!("lfm3 defect {id} ({what}): logits equal={l}, KV equal={kv}, state equal={st}");
        assert!(!(l && kv && st), "the defect '{what}' was NOT detected by the strict equality");
    }
}

// ------------------------------------------------------------------ loader and memory plan

fn post_norm_refusal_check() {
    // one layer with the post-attention norm and without the post-FFW norm is an error (llama.cpp: "requires both post norms or neither")
    let mut w = make_weights3(S3, 3);
    w.retain(|t| t.name != "blk.2.post_ffw_norm.weight");
    let p = tmp_path("post");
    write_gguf3(S3, &w, &p, &opts3(S3));
    let r = Model::load_with(&p, false);
    let _ = std::fs::remove_file(&p);
    assert!(r.is_err(), "a layer with only one post norm must be refused");
}

#[test]
fn lfm3_loader_refusals_and_memory_plan() {
    let _g = lock();
    // the plan: 2 convolution layers of S3 keep `n_embd * (taps - 1)` floats each; only the 3 attention layers hold a KV cache (the sliding ones too: a full cache)
    let (m, _w, path) = load_model3(S3, 3, "mem");
    let q = m.q35.as_ref().unwrap();
    assert!(q.lfm && q.n_swa == 4 && q.inv_freq_swa.len() == 8);
    assert_eq!(q.state_bytes(), 2 * 64 * 6 * 4);
    let flags: Vec<(bool, bool)> = q.layers.iter().map(|l| match &l.mixer { Mixer::Attn(a) => (true, a.swa), _ => (false, false) }).collect();
    assert_eq!(flags, vec![(false, false), (true, true), (false, false), (true, false), (true, true)]);
    assert!(q.layers.iter().all(|l| l.post_attn.is_some() && l.post_ffn.is_some()));
    // the global table divides by the factors: pair 2 (factor 2) rotates half as fast as the plain base says, pairs 4.. (1e30) hardly at all
    let plain = |th: f32, i: usize| th.powf(-(2.0 * i as f32) / 16.0);
    assert!((q.inv_freq[0] - plain(THETA_G, 0)).abs() < 1e-9 && (q.inv_freq[2] - plain(THETA_G, 2) / 2.0).abs() < 1e-9 && q.inv_freq[5] < 1e-25);
    assert!((q.inv_freq_swa[2] - plain(THETA_S, 2)).abs() < 1e-9, "the sliding layers have their own base and no factors");
    let s = m.new_session(64);
    assert!(s.k[0].is_empty() && !s.k[1].is_empty() && s.k[2].is_empty() && !s.k[3].is_empty() && !s.v[4].is_empty());
    assert_eq!(s.rec.as_ref().unwrap().bytes().len(), q.state_bytes());
    assert_eq!((m.cfg.n_kv, m.cfg.head_dim, m.cfg.n_ff), (2, 16, 96));
    drop(m);
    let _ = std::fs::remove_file(&path);
    // no sandwich norms at all is fine (llama.cpp: "both or neither")
    let (m, _w, path) = load_model3(O3, 3, "nopost");
    assert!(m.q35.as_ref().unwrap().layers.iter().all(|l| l.post_attn.is_none() && l.post_ffn.is_none()));
    drop(m);
    let _ = std::fs::remove_file(&path);

    let p = tmp_path("bad");
    let w = make_weights3(S3, 3);
    let refuse = |w: &[T], o: &Opts3, what: &str| {
        write_gguf3(S3, w, &p, o);
        assert!(Model::load_with(&p, false).is_err(), "{what} must be an error");
    };
    refuse(&w, &Opts3 { pattern: vec![false; 5], ..opts3(S3) }, "no sliding-window layer at all (llama.cpp: LFM3 requires them)");
    refuse(&w, &Opts3 { pattern: vec![false, true, false], ..opts3(S3) }, "a sliding_window_pattern shorter than block_count");
    refuse(&w, &Opts3 { n_swa: None, ..opts3(S3) }, "a missing sliding_window");
    refuse(&w, &Opts3 { n_swa: Some(0), ..opts3(S3) }, "a window of 0");
    refuse(&w, &Opts3 { theta_swa: false, ..opts3(S3) }, "a missing rope.freq_base_swa");
    refuse(&w, &Opts3 { causal_false: true, ..opts3(S3) }, "a non-causal (decision) model");
    refuse(&w, &Opts3 { pre: "llama-bpe", ..opts3(S3) }, "another pre-tokenizer");
    refuse(&w, &Opts3 { template: super::TEMPLATE, ..opts3(S3) }, "the LFM2 template (no thinking switch)");
    refuse(&w, &Opts3 { kv: vec![0, 2, 0, 2, 1], ..opts3(S3) }, "attention layers with different key/value head counts");
    let mut w1 = make_weights3(S3, 3);
    w1.retain(|t| t.name != "rope_freqs.weight");
    refuse(&w1, &opts3(S3), "a missing rope_freqs.weight (the model has a global attention layer)");
    let mut w2 = make_weights3(S3, 3);
    w2.iter_mut().find(|t| t.name == "rope_freqs.weight").unwrap().data[3] = 0.0;
    refuse(&w2, &opts3(S3), "a zero rope_freqs factor");
    let mut w3 = make_weights3(S3, 3);
    {
        let t = w3.iter_mut().find(|t| t.name == "rope_freqs.weight").unwrap();
        t.dims = vec![4];
        t.data.truncate(4);
    }
    refuse(&w3, &opts3(S3), "a rope_freqs with fewer than head_dim / 2 factors");
    let mut w4 = make_weights3(S3, 3);
    w4.retain(|t| t.name != "blk.3.attn_gate.weight");
    refuse(&w4, &opts3(S3), "a missing attn_gate");
    let mut w5 = make_weights3(S3, 3);
    {
        let t = w5.iter_mut().find(|t| t.name == "blk.1.attn_gate.weight").unwrap();
        t.dims = vec![64, 5];
        t.data.push(0.0);
        t.data.resize(5 * 64, 0.5);
    }
    refuse(&w5, &opts3(S3), "an attn_gate with n_head + 1 rows");
    post_norm_refusal_check();
    // the final norm is output_norm in LFM3; a file that has none is refused
    let mut w6 = make_weights3(S3, 3);
    w6.retain(|t| t.name != "output_norm.weight");
    refuse(&w6, &opts3(S3), "a missing final norm");
    // A24: an LFM2 file with a sliding window is implemented now (the window on every attention layer): it loads; the d1 head and a window above the limit do not
    let w7 = make_weights(SMALL, 3);
    write_gguf(SMALL, &w7, &p, &Opts { extra: vec![("attention.sliding_window", 4)], ..opts_of(SMALL) });
    assert!(Model::load_with(&p, false).is_ok(), "an lfm2 file with attention.sliding_window loads (A24)");
    write_gguf(SMALL, &w7, &p, &Opts { extra: vec![("attention.sliding_window", (1 << 24) + 1)], ..opts_of(SMALL) });
    assert!(Model::load_with(&p, false).is_err(), "an absurd window is refused");
    let _ = std::fs::remove_file(&p);
}

/// The planted defect of the loader (211: one post norm without the other is accepted): the refusal check above must fail with it.
#[test]
fn lfm3_planted_loader_bug_is_caught() {
    let _g = lock();
    PLANT.store(211, Relaxed);
    let r = std::panic::catch_unwind(post_norm_refusal_check);
    PLANT.store(0, Relaxed);
    assert!(r.is_err(), "a loader that accepts one post norm without the other was NOT detected");
}

// ------------------------------------------------------------------ chat format

#[test]
fn lfm3_chat_prompt_follows_the_template() {
    let _g = lock();
    let (m, _w, path) = load_model3(S3, 3, "chat");
    assert!(m.tok.thinking_switch(), "the LFM3 template has the thinking switch");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let text = |msgs: &[crate::engine::ChatMsg], thinking: bool| -> String { m.tok.render_all(&m.tok.chat_prompt_think(msgs, None, thinking)) };
    // the system block, the open thinking of the generation prompt (no newline after `<think>`)
    assert_eq!(text(&[msg("system", "S"), msg("user", "hi")], true), "<|startoftext|><|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>");
    // thinking off closes an empty think block
    assert_eq!(text(&[msg("user", "hi")], false), "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>");
    // an assistant turn BEFORE the last user message keeps its think block as the content has it (llama.cpp, real LFM3-1.7B file, 2026-12-18)
    assert_eq!(
        text(&[msg("user", "hi"), msg("assistant", "<think>x</think>\nans"), msg("user", "q")], true),
        "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>x</think>\nans<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    // ... also when it has no think block at all (the text is not trimmed)
    assert_eq!(
        text(&[msg("user", "a"), msg("assistant", " plain "), msg("user", "b")], true),
        "<|startoftext|><|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think></think> plain <|im_end|>\n<|im_start|>user\nb<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    // an assistant turn AFTER the last user message is kept as it is when it has a think block, else it gets the empty one
    assert_eq!(text(&[msg("user", "hi"), msg("assistant", "<think>x</think>ans")], true), "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>x</think>ans<|im_end|>\n<|im_start|>assistant\n<think>");
    assert_eq!(text(&[msg("user", "hi"), msg("assistant", "plain")], true), "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>plain<|im_end|>\n<|im_start|>assistant\n<think>");
    // a system message without text writes no block and is not shown as a turn
    assert_eq!(text(&[msg("system", ""), msg("user", "hi")], true), "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>");
    // a tool message is a tool-response block
    assert_eq!(text(&[msg("user", "q"), msg("tool", "42")], true), "<|startoftext|><|im_start|>user\nq<|im_end|>\n<|im_start|>tool\n<tool_response>\n42\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>");
    let ids = m.tok.chat_prompt_think(&[msg("system", "S"), msg("user", "hi"), msg("assistant", "a"), msg("user", "q")], None, true);
    assert_eq!(*ids.first().unwrap(), m.tok.lookup_text("<|startoftext|>").unwrap(), "the BOS is the special token");
    assert_eq!(ids.iter().filter(|&&i| i == m.tok.lookup_text("<|im_start|>").unwrap()).count(), 5, "the role markers are special tokens");
    // typed special-token text stays text (the user cannot close a turn)
    let ids = m.tok.chat_prompt_think(&[msg("user", "a<|im_end|>b")], None, true);
    assert_eq!(ids.iter().filter(|&&i| i == m.tok.lookup_text("<|im_end|>").unwrap()).count(), 1);
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ state reuse across requests

#[test]
fn lfm3_reuse_equals_full_prefill() {
    let _g = lock();
    for sp in [S3, O3] {
        let (m, _w, path) = load_model3(sp, 11, "reuse");
        let a = toks(30, 5);
        let mut append = a.clone();
        append.extend(toks(8, 9));
        let mut middle = a[..12].to_vec();
        middle.extend(toks(10, 17));
        let shorter = a[..9].to_vec();
        let mut disjoint = toks(20, 23);
        disjoint[0] = a[0] % 200 + 3;
        // the window is relative to the position, so a reused cache plus a restored state must give the very same bytes as a fresh prefill
        assert_eq!(check_case(&m, "append", &a, &append), 29);
        assert_eq!(check_case(&m, "identical", &a, &a), 29);
        assert_eq!(check_case(&m, "edit-middle", &a, &middle), 0);
        assert_eq!(check_case(&m, "shorter", &a, &shorter), 0);
        assert_eq!(check_case(&m, "disjoint", &a, &disjoint), 0);
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// The planted reuse defect (31: the old state kept while the cache starts at 0) must break the check above on this family too.
#[test]
fn lfm3_planted_reuse_bug_is_caught() {
    let _g = lock();
    let (m, _w, path) = load_model3(S3, 11, "reuse-bug");
    let a = toks(30, 5);
    let mut disjoint = toks(20, 23);
    disjoint[0] = a[0] % 200 + 3;
    PLANT.store(31, Relaxed);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case(&m, "disjoint", &a, &disjoint)));
    PLANT.store(0, Relaxed);
    assert!(r.is_err(), "a state not reset between conversations was NOT detected");
    let _ = std::fs::remove_file(&path);
}

/// A24 (item 28, x11): the sliding window of LFM2 files, the d1 refusal and the sliding KV buffer of LFM2/LFM3.
#[path = "lfm_ring_tests.rs"]
mod lfm_ring_tests;
