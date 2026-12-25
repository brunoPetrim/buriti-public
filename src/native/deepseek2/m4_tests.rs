//! Mistral Small 4 (`mistral4`, round a54 agent m4) on synthetic models: the fused expert tensors, the sigmoid router with its bias, the YaRN log
//! multiplier, the attention temperature and the all-MoE layer stack, against an f64 reference written again from the formulas (not from the engine).
//! Child module of `ds2_tests` (it reuses the fixture builders and the reference helpers of the DeepSeek-V2 tests).
//!
//! NEVER run on a real file: the formulas that are not confirmed are listed in the DECISION-DRAFT of the round. Planted defects:
//! `BURITI_PLANT_A54_M4=<1..5>` (see `m4.rs`); each one must make at least one test here fail:
//!   1 fused halves swapped: `fused_and_separate_experts_give_bit_identical_logits`     2 temperature dropped: `the_temperature_factor_is_exact...`
//!   3 gating key ignored: `the_loader_reads_the_mistral4_layout`                      4 weights norm ignored: the loader test and the float-mode child
//!   5 temperature floor from the wrong key: `the_loader_reads_the_mistral4_layout`

use super::*;

/// What differs between the synthetic variants.
#[derive(Clone, Copy)]
struct V4 {
    /// `expert_gating_func` 2 (sigmoid scores + the correction bias `exp_probs_b.bias`)
    sigmoid: bool,
    /// the gate and up tensors of the experts stored as one `ffn_gate_up_exps`
    fused: bool,
    /// `attention.temperature_scale` (0 = absent)
    temp: f32,
    /// `attention.temperature_length` (0 = absent: the floor is the original YaRN context)
    floor: usize,
}

/// Softmax router, no temperature, every layer a MoE layer, query low-rank, split up-projections.
const M4A: Sp = Sp { n_dense: 0, q_lora: 32, split: true, norm: false, wscale: 1.0, ..MINI };
/// Sigmoid router with a bias, renormalised and scaled weights.
const M4B: Sp = Sp { n_dense: 0, q_lora: 32, split: true, norm: true, wscale: 1.7, ..MINI };
const V_PLAIN: V4 = V4 { sigmoid: false, fused: true, temp: 0.0, floor: 0 };
const V_FULL: V4 = V4 { sigmoid: true, fused: true, temp: 0.5, floor: 16 };

fn floor_of(v: V4) -> usize {
    if v.floor == 0 {
        YARN_ORIG
    } else {
        v.floor
    }
}

fn dup(t: &Tn) -> Tn {
    Tn { name: t.name.clone(), dims: t.dims.clone(), dtype: t.dtype, bytes: t.bytes.clone(), deq: t.deq.clone() }
}

/// `(reference weights, the tensors of the file)`: the reference always sees the separate gate and up tensors; the file has them fused when `fused`.
fn weights4(sp: Sp, v: V4, seed: u64, fused: bool) -> (Vec<Tn>, Vec<Tn>) {
    let mut w = make_weights(sp, seed, vocab().0.len());
    let mut r = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
    if v.sigmoid {
        for l in 0..sp.n_layer {
            w.push(f32t(&format!("blk.{l}.exp_probs_b.bias"), &[sp.n_expert], r.vec(sp.n_expert, 0.4, 0.0)));
        }
    }
    let mut file: Vec<Tn> = Vec::new();
    let (e, nf, ne) = (sp.n_embd, sp.n_ff_exp, sp.n_expert);
    let rs = row_size(Dtype::Q8_0, e);
    for t in &w {
        if fused && t.name.ends_with(".ffn_up_exps.weight") {
            continue; // folded into the fused tensor below
        }
        if fused && t.name.ends_with(".ffn_gate_exps.weight") {
            let up_name = t.name.replace("ffn_gate_exps", "ffn_up_exps");
            let up = w.iter().find(|x| x.name == up_name).expect("the up tensor of the same layer");
            let mut bytes = Vec::with_capacity(t.bytes.len() * 2);
            for x in 0..ne {
                bytes.extend_from_slice(&t.bytes[x * nf * rs..(x + 1) * nf * rs]);
                bytes.extend_from_slice(&up.bytes[x * nf * rs..(x + 1) * nf * rs]);
            }
            file.push(Tn { name: t.name.replace("ffn_gate_exps", "ffn_gate_up_exps"), dims: vec![e, 2 * nf, ne], dtype: Dtype::Q8_0, bytes, deq: Vec::new() });
            continue;
        }
        file.push(dup(t));
    }
    (w, file)
}

/// The keys of `ds2_tests::meta` under the prefix `mistral4.`, with the MLA head keys of the newer conversions (`key_length` = latent + rope, the `_mla`
/// keys carry the real head sizes), the `pixtral` pre-tokenizer and the keys of the variant.
fn meta4(sp: Sp, v: V4) -> Vec<(String, Value)> {
    let mut m: Vec<(String, Value)> = meta(sp)
        .into_iter()
        .filter(|(k, _)| !matches!(k.as_str(), "deepseek2.attention.key_length" | "deepseek2.attention.value_length" | "tokenizer.ggml.pre" | "tokenizer.ggml.add_bos_token"))
        .map(|(k, val)| {
            let val = if k == "general.architecture" {
                Value::S("mistral4".into())
            } else if k == "general.name" {
                Value::S("mini-mistral4".into())
            } else {
                val
            };
            (k.replace("deepseek2.", "mistral4."), val)
        })
        .collect();
    let u = |k: &str, x: usize| (format!("mistral4.{k}"), Value::U(x as u64));
    m.push(u("attention.key_length", sp.rank + sp.rope));
    m.push(u("attention.value_length", sp.rank));
    m.push(u("attention.key_length_mla", sp.nope + sp.rope));
    m.push(u("attention.value_length_mla", sp.vh));
    m.push(("tokenizer.ggml.pre".to_string(), Value::S("pixtral".into())));
    m.push(("tokenizer.ggml.add_bos_token".to_string(), Value::B(false)));
    if v.sigmoid {
        m.push(u("expert_gating_func", 2));
    }
    if v.temp != 0.0 {
        m.push(("mistral4.attention.temperature_scale".to_string(), Value::F(v.temp as f64)));
        if v.floor != 0 {
            m.push(u("attention.temperature_length", v.floor));
        }
    }
    m
}

fn gguf4(sp: Sp, v: V4, file: &[Tn], extra: Vec<(String, Value)>) -> crate::native::gguf::Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    for (k, val) in meta4(sp, v) {
        b.set(&k, val);
    }
    for (k, val) in extra {
        b.set(&k, val);
    }
    for t in file {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    b.finish()
}

fn mini4(sp: Sp, v: V4, seed: u64, fused: bool, repack: bool) -> (Model, Vec<Tn>) {
    let (w, file) = weights4(sp, v, seed, fused);
    (Model::from_gguf(gguf4(sp, v, &file, Vec::new()), repack).expect("load the synthetic mistral4"), w)
}

// ---------------------------------------------------------------------------------------------- the f64 reference

/// Logits after the last token: the expanded attention of `ds2_tests::ref_logits` with (a) the temperature factor on Q, (b) the softmax or the sigmoid
/// router, (c) every layer a MoE layer. The temperature is `ln(floor(p / floor) + 1) * scale + 1` (integer division), written here directly.
fn ref4(sp: Sp, v: V4, w: &[Tn], toks: &[u32]) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|t| (t.name.as_str(), &t.deq)).collect();
    let g = |n: &str| -> &Vec<f32> { get[n] };
    let (e, nh, qh) = (sp.n_embd, sp.n_head, sp.nope + sp.rope);
    let mscale = 0.1 * (LOG_MUL_FILE / 0.1) * YARN_FACTOR.ln() + 1.0;
    let scale = (qh as f64).powf(-0.5) * mscale * mscale;
    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = vec![Vec::new(); sp.n_layer];
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let mut x: Vec<f64> = g("token_embd.weight")[tok as usize * e..(tok as usize + 1) * e].iter().map(|v| *v as f64).collect();
        let (cos, sin) = hf_cos_sin(sp.rope, pos);
        let tf = if v.temp != 0.0 { ((pos / floor_of(v)) as f64 + 1.0).ln() * v.temp as f64 + 1.0 } else { 1.0 };
        for l in 0..sp.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let a = rms(&x, g(&p("attn_norm.weight")));
            let qa = rms(&mv(g(&p("attn_q_a.weight")), &a), g(&p("attn_q_a_norm.weight")));
            let q = mv(g(&p("attn_q_b.weight")), &qa);
            let kv = mv(g(&p("attn_kv_a_mqa.weight")), &a);
            let c = rms(&kv[..sp.rank], g(&p("attn_kv_a_norm.weight")));
            let mut kpe = kv[sp.rank..].to_vec();
            rot_adjacent(&mut kpe, &cos, &sin);
            // the split up-projections: attn_k_b row (h * rank + c) holds the `nope` weights of latent dim c; attn_v_b row (h * vh + r) holds `rank` values
            let wk = |h: usize, j: usize, c2: usize| -> f64 { g(&p("attn_k_b.weight"))[(h * sp.rank + c2) * sp.nope + j] as f64 };
            let wv = |h: usize, r: usize, c2: usize| -> f64 { g(&p("attn_v_b.weight"))[(h * sp.vh + r) * sp.rank + c2] as f64 };
            let mut k_nope = vec![0f64; nh * sp.nope];
            let mut v_all = vec![0f64; nh * sp.vh];
            for h in 0..nh {
                for j in 0..sp.nope {
                    k_nope[h * sp.nope + j] = (0..sp.rank).map(|c2| wk(h, j, c2) * c[c2]).sum();
                }
                for r in 0..sp.vh {
                    v_all[h * sp.vh + r] = (0..sp.rank).map(|c2| wv(h, r, c2) * c[c2]).sum();
                }
            }
            cache[l].push((kpe, k_nope, v_all));
            let mut att = vec![0f64; nh * sp.vh];
            for h in 0..nh {
                let qrow = &q[h * qh..(h + 1) * qh];
                let q_nope: Vec<f64> = qrow[..sp.nope].iter().map(|x| x * tf).collect();
                let mut q_pe = qrow[sp.nope..].to_vec();
                rot_adjacent(&mut q_pe, &cos, &sin);
                q_pe.iter_mut().for_each(|x| *x *= tf);
                let mut sc: Vec<f64> = Vec::new();
                for (kp, kn, _) in &cache[l] {
                    let mut s: f64 = q_nope.iter().zip(&kn[h * sp.nope..(h + 1) * sp.nope]).map(|(a, b)| a * b).sum();
                    s += q_pe.iter().zip(kp).map(|(a, b)| a * b).sum::<f64>();
                    sc.push(s * scale);
                }
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for r in 0..sp.vh {
                    let mut o = 0.0;
                    for (t, (_, _, vv)) in cache[l].iter().enumerate() {
                        o += ex[t] / z * vv[h * sp.vh + r];
                    }
                    att[h * sp.vh + r] = o;
                }
            }
            let proj = mv(g(&p("attn_output.weight")), &att);
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            let m = rms(&x, g(&p("ffn_norm.weight")));
            let (nf, ne) = (sp.n_ff_exp, sp.n_expert);
            let logits = mv(g(&p("ffn_gate_inp.weight")), &m);
            let picks: Vec<(usize, f64)> = if v.sigmoid {
                // DeepSeek-V3 recipe: the bias decides WHO is picked, the weights are the plain sigmoid scores of the picked ones
                let probs: Vec<f64> = logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
                let bias = g(&p("exp_probs_b.bias"));
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&a, &b| (probs[b] + bias[b] as f64).partial_cmp(&(probs[a] + bias[a] as f64)).unwrap().then(a.cmp(&b)));
                let chosen = &order[..sp.used];
                let z: f64 = chosen.iter().map(|&i| probs[i]).sum();
                let div = if sp.norm { z } else { 1.0 };
                chosen.iter().map(|&i| (i, probs[i] / div * sp.wscale as f64)).collect()
            } else {
                let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap().then(a.cmp(&b)));
                let chosen = &order[..sp.used];
                let zk: f64 = chosen.iter().map(|&i| ex[i] / z).sum();
                let div = if sp.norm { zk } else { 1.0 };
                chosen.iter().map(|&i| (i, ex[i] / z / div * sp.wscale as f64)).collect()
            };
            let mut out = vec![0f64; e];
            let (gw, uw, dw) = (g(&p("ffn_gate_exps.weight")), g(&p("ffn_up_exps.weight")), g(&p("ffn_down_exps.weight")));
            for (i, wgt) in picks {
                let o = swiglu(&gw[i * nf * e..(i + 1) * nf * e], &uw[i * nf * e..(i + 1) * nf * e], &dw[i * e * nf..(i + 1) * e * nf], &m, nf);
                out.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
            }
            let sh = swiglu(g(&p("ffn_gate_shexp.weight")), g(&p("ffn_up_shexp.weight")), g(&p("ffn_down_shexp.weight")), &m, nf * sp.n_shared);
            out.iter_mut().zip(&sh).for_each(|(a, b)| *a += b);
            x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
        }
        if pos + 1 == toks.len() {
            let xn = rms(&x, g("output_norm.weight"));
            last = mv(g("output.weight"), &xn);
        }
    }
    last
}

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_mistral4_layout() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, v, name) in [(M4A, V_PLAIN, "softmax, no temperature"), (M4B, V_FULL, "sigmoid + bias, temperature with its own floor")] {
        let (m, _) = mini4(sp, v, 5, true, false);
        let d = m.ds2.as_ref().expect("the deepseek2 arm serves mistral4");
        let dm = &d.dims;
        // the head sizes come from the `_mla` keys (key_length is latent + rope in the newer conversions)
        assert_eq!((dm.n_head, dm.qk_nope, dm.qk_rope, dm.v_head, dm.rank), (4, 32, 16, 32, 32), "{name}");
        assert_eq!(d.layers.len(), sp.n_layer, "{name}");
        assert!(d.layers.iter().all(|l| matches!(l.ffn, ds2::DsFfn::Moe { .. }) && matches!(l.q, ds2::QProj::Lora { .. })), "{name}: every layer is a MoE layer with a query low-rank");
        assert_eq!(d.sigmoid, v.sigmoid, "{name}: the gating function of the file");
        assert_eq!(m.cfg.moe_norm, sp.norm, "{name}: expert_weights_norm of the file");
        assert_eq!(d.temp, if v.temp != 0.0 { Some((v.temp, floor_of(v))) } else { None }, "{name}: the temperature");
        let ms = 1.0 + 0.1 * (LOG_MUL_FILE / 0.1) * YARN_FACTOR.ln();
        assert!((dm.scale as f64 - ms * ms / 48f64.sqrt()).abs() < 1e-6, "{name}: scale {}", dm.scale);
        assert_eq!(m.cfg.n_expert, 8);
        assert!(!m.supports_kv_q8() && !m.spec_supported(), "{name}");
    }
    // a temperature without `attention.temperature_length`: the floor is the original YaRN context
    let v = V4 { sigmoid: false, fused: true, temp: 0.25, floor: 0 };
    let (m, _) = mini4(M4A, v, 5, true, false);
    assert_eq!(m.ds2.as_ref().unwrap().temp, Some((0.25, YARN_ORIG)));
}

/// The temperature factor is 1.0 EXACTLY below the floor and `ln(floor(p / floor) + 1) * scale + 1` from there (defect 2).
#[test]
fn the_temperature_factor_is_exact_below_the_floor_and_grows_above_it() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = Some((0.1f32, 8192usize));
    for pos in [0usize, 1, 4095, 8191] {
        assert_eq!(ds2::m4::q_factor(t, pos), 1.0, "position {pos}");
    }
    for (pos, blocks) in [(8192usize, 2.0f64), (12000, 2.0), (16384, 3.0), (100_000, 13.0)] {
        let want = blocks.ln() * 0.1f32 as f64 + 1.0;
        assert!((ds2::m4::q_factor(t, pos) as f64 - want).abs() < 1e-6, "position {pos}: {} vs {want}", ds2::m4::q_factor(t, pos));
    }
    assert_eq!(ds2::m4::q_factor(None, 1_000_000), 1.0);
    let mut q = [1.0f32, -2.0, 3.0];
    ds2::m4::scale_q(&mut q, t, 8192);
    let f = ds2::m4::q_factor(t, 8192);
    assert_eq!(q, [f, -2.0 * f, 3.0 * f]);
}

/// Defect 1: the fused tensor and the same weights as separate gate/up tensors give the SAME bits (the loader only slices the mapped bytes).
#[test]
fn fused_and_separate_experts_give_bit_identical_logits() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, v) in [(M4A, V_PLAIN), (M4B, V_FULL)] {
        let (a, _) = mini4(sp, v, 9, true, false);
        let (b, _) = mini4(sp, v, 9, false, false);
        let t = toks(20, 4);
        let (la, lb) = (run_seq(&a, &t, 64).logits, run_seq(&b, &t, 64).logits);
        assert!(la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits()), "fused and separate experts differ (sigmoid {})", v.sigmoid);
        assert!(la.iter().any(|x| *x != 0.0));
    }
}

/// The int8 activations amplify rounding on these synthetic models (large gains on purpose): the first run of this test measured 5%, 14% and 30% of the
/// largest logit for the three variants below (the sigmoid router with a temperature is the worst). The EXACT proof is the float-activation child
/// (`m4_the_exact_mode_matches_the_reference`, 2%), which passed; here the bound only says "the right model, not garbage".
fn m4_tol() -> f64 {
    if clean_tol() < 0.1 {
        clean_tol()
    } else {
        0.4
    }
}

/// The engine against the f64 reference, one token at a time and in batches, across the temperature floors (positions 16 and 32 of the second variant).
#[test]
fn m4_engine_matches_the_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, v, seed, n) in [(M4A, V_PLAIN, 7u64, 14usize), (M4B, V_FULL, 13, 40), (M4B, V_FULL, 17, 21)] {
        let (m, w) = mini4(sp, v, seed, true, false);
        let t = toks(n, seed as u32);
        let want = ref4(sp, v, &w, &t);
        let mx = max_abs(&want);
        let one = run_seq(&m, &t, 64);
        let batch = run_chunks(&m, &t, &[5, n - 5], 64);
        let (d1, d2) = (diff(&one.logits, &want), diff(&batch.logits, &want));
        eprintln!("seed {seed} sigmoid {} temp {}: max |logit| {mx:.2}, one-token path {d1:.4}, batch path {d2:.4}", v.sigmoid, v.temp);
        assert!(d1 < m4_tol() * mx, "one token at a time is far from the reference: {d1} (max logit {mx})");
        assert!(d2 < m4_tol() * mx, "batch is far from the reference: {d2} (max logit {mx})");
    }
}

/// The precision-critical test again in a child process with float activations (see `ds2_tests::the_exact_mode_matches_the_reference_and_catches_every_defect`):
/// there the clean engine is within 2% of the largest logit, so the small planted defects (4: weights norm, 2 and 5: the temperature) are seen too.
#[test]
fn m4_the_exact_mode_matches_the_reference() {
    if std::env::var_os("BURITI_M4_CHILD").is_some() {
        return;
    }
    let exe = std::env::current_exe().expect("the path of the test executable");
    let out = std::process::Command::new(exe)
        .args(["ds2_tests::m4_tests::m4_engine_matches_the_f64_reference", "ds2_tests::m4_tests::the_loader_reads_the_mistral4_layout", "--test-threads=1"])
        .env("BURITI_FLOAT_ACT", "1")
        .env("BURITI_M4_CHILD", "1")
        .output()
        .expect("start the child test process");
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "the float-activation run failed:
{text}");
    assert!(text.contains("2 passed"), "the child did not run the two tests:
{text}");
}

/// Principle 1: the prefill in batches is identical to token by token (logits and the bytes of the KV cache), across the temperature floors, with
/// and without repacking.
#[test]
fn m4_batch_equals_sequential_strictly() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, v) in [(M4A, V_PLAIN), (M4B, V_FULL)] {
        for repack in [false, true] {
            let (m, _) = mini4(sp, v, 21, true, repack);
            let (l, kv) = strict(&m, sp, &toks(40, 3));
            assert!(l, "batch logits differ bit for bit from token by token (sigmoid {}, repack {repack})", v.sigmoid);
            assert!(kv, "batch KV bytes differ from token by token (sigmoid {}, repack {repack})", v.sigmoid);
        }
    }
}

/// The log multiplier of the YaRN of Mistral Small 4: factor 128 over 8192, `yarn_log_multiplier` 0.1 in the file (= `mscale_all_dim` 1), 64 rotary dims,
/// head 128 (64 nope + 64 rope). The rotation keeps magnitude 1 and the softmax scale is `mscale^2 / sqrt(128)` with `mscale = 1 + 0.1 * ln(128)`.
#[test]
fn the_yarn_numbers_of_mistral_small_4() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (y, scale) = crate::native::mla::yarn_for_deepseek(64, 10000.0, 128.0, 8192, 32.0, 1.0, 0.1, 1.0, true, 128);
    let ms = 1.0 + 0.1 * 128f64.ln();
    assert!((scale as f64 - ms * ms / 128f64.sqrt()).abs() < 1e-5, "scale {scale} vs {}", ms * ms / 128f64.sqrt());
    for pos in [0usize, 1, 9000, 500_000] {
        let (cos, sin) = y.cos_sin(pos);
        for k in 0..32 {
            let mag = (cos[k] as f64).powi(2) + (sin[k] as f64).powi(2);
            assert!((mag - 1.0).abs() < 1e-3, "rotation magnitude at pos {pos} pair {k}: {mag}");
        }
    }
    // pair 0 keeps its frequency, the last pair is interpolated by the factor
    let (c1, s1) = y.cos_sin(1);
    let f = |k: usize| (s1[k] as f64).atan2(c1[k] as f64);
    assert!((f(0) - 1.0).abs() < 1e-5, "pair 0: {}", f(0));
    let last = 10000f64.powf(-62.0 / 64.0) / 128.0;
    assert!((f(31) - last).abs() < 1e-7, "pair 31: {} vs {last}", f(31));
}

/// What the loader will not guess: expert groups, another gating function, fused tensors of a width the header does not give.
#[test]
fn the_loader_refuses_what_it_does_not_implement() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let load = |v: V4, extra: Vec<(String, Value)>| {
        let (_, file) = weights4(M4B, v, 3, true);
        Model::from_gguf(gguf4(M4B, v, &file, extra), false)
    };
    let e = load(V_FULL, vec![("mistral4.expert_group_count".into(), Value::U(2))]).err().expect("expert groups must be refused");
    assert!(e.contains("expert groups"), "{e}");
    let e = load(V_FULL, vec![("mistral4.expert_gating_func".into(), Value::U(3))]).err().expect("an unknown gating function must be refused");
    assert!(e.contains("softmax and the sigmoid"), "{e}");
    let e = load(V_FULL, vec![("mistral4.expert_feed_forward_length".into(), Value::U(16))]).err().expect("fused tensors of another width must be refused");
    assert!(e.contains("fused expert"), "{e}");
    // the sigmoid file without its correction bias (a conversion that lost it) is refused, not run with another router
    let (_, mut file) = weights4(M4B, V_FULL, 3, true);
    file.retain(|t| !t.name.ends_with("exp_probs_b.bias"));
    let e = Model::from_gguf(gguf4(M4B, V_FULL, &file, Vec::new()), false).err().expect("a missing bias must be refused");
    assert!(e.contains("router bias"), "{e}");
}

/// The memory plan reads the compressed cache from the header (`fit.rs` accepts the architecture name) and agrees with what a session allocates.
#[test]
fn the_memory_plan_knows_mistral4() {
    use crate::fit::{kv_bytes, EngineKind};
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_, file) = weights4(M4B, V_FULL, 5, true);
    let g = gguf4(M4B, V_FULL, &file, Vec::new());
    let a = crate::fit::arch_from_gguf(&g).expect("the layout of a mistral4 header");
    assert!(a.unsupported.is_none() && a.moe);
    let per_tok = (M4B.n_layer * (M4B.rank + M4B.rope)) as u64;
    assert_eq!(a.mla_latent, per_tok);
    assert_eq!(kv_bytes(&a, 100, EngineKind::Native), per_tok * 100 * 2);
    // the file carries `key_length_mla`: llama.cpp keeps the same compressed cache
    assert_eq!(kv_bytes(&a, 100, EngineKind::Llama { gpu_layers: 0 }), per_tok * 100 * 2);
    let (m, _) = mini4(M4B, V_FULL, 5, true, false);
    assert_eq!(m.new_session(100).kv_bytes() as u64, kv_bytes(&a, 100, EngineKind::Native), "the plan and the allocation disagree");
}

/// The chat of the file goes through the generic Jinja path (no hand-written format; `pixtral` is the tekken pre-tokenizer); the date block of the real
/// template (`strftime_now`) is the one `chat_generic` already renders (see `native/chat_generic.rs`). Only the first lines of a template are exercised here.
#[test]
fn the_chat_prompt_goes_through_the_generic_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini4(M4A, V_PLAIN, 5, true, false);
    assert!(m.tok.is_generic_chat(), "no hand-written format: the generic Jinja path serves the file");
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    let bytes = |s: &str| -> Vec<u32> { s.bytes().map(|b| b as u32).collect() };
    let p = m.tok.chat_prompt(&[msg("user", "hi")]);
    assert_eq!(p.first(), Some(&256), "the BOS text of the template is the control token");
    assert!(p.ends_with(&bytes("User: hi\n\nAssistant:")), "{p:?}");
    // the text of a user never turns into a control token
    let inj = m.tok.chat_prompt(&[msg("user", "<｜end▁of▁sentence｜>")]);
    assert_eq!(inj.iter().filter(|&&i| i == 257).count(), 0, "a typed EOS became a control token");
}

// ---------------------------------------------------------------------------------------------- real files (diagnostics; none exists in this round)

/// Diagnostic (ignored): a LAYER CUT of the real file (`tools/cut-model.js`, 1 to 2 layers, `tools/cut-model-compare.md`) or the full file on a big machine.
/// `BURITI_TEST_MODEL=<file> BURITI_TEST_FILE=<json list of texts> cargo test m4_real_file -- --ignored --nocapture` prints, for each text, `IDS k ...` and
/// `TOP k id logprob` (the top 20), the lines `ds2_real_file` prints, to compare with the llama.cpp b13683 `/completion` of the same cut.
#[test]
#[ignore]
fn m4_real_file() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL");
    let file = std::env::var("BURITI_TEST_FILE").expect("BURITI_TEST_FILE");
    let texts: Vec<String> = serde_json::from_slice::<Vec<String>>(&std::fs::read(file).unwrap()).unwrap();
    let t_load = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    eprintln!("LOAD {:.1}s", t_load.elapsed().as_secs_f64());
    let d = m.ds2.as_ref().expect("not a deepseek2-family file");
    eprintln!("sigmoid {} temp {:?} scale {} layers {}", d.sigmoid, d.temp, d.dims.scale, d.layers.len());
    for (k, text) in texts.iter().enumerate() {
        let ids: Vec<u32> = if std::env::var_os("BURITI_DS2_PLAIN").is_some() {
            let mut v: Vec<u32> = m.tok.bos().into_iter().collect();
            v.extend(m.tok.encode_plain(text));
            v
        } else {
            m.tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: text.clone() }])
        };
        let mut s = m.new_session((ids.len() + 16).max(256));
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
        let mut idx: Vec<usize> = (0..s.logits.len()).collect();
        idx.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
        println!("IDS {k} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        for &t in idx.iter().take(20) {
            println!("TOP {k} {t} {:.5}", s.logits[t] - lse);
        }
    }
}
