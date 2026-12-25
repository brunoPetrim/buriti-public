//! The multi-token-prediction head of the DeepSeek-V2 family (`mtp.rs`, round a56 agent mtp, DS-5) on SYNTHETIC models: the loader of the `nextn` block, its forward step
//! against an f64 reference written again here from the formulas (not from the engine), the window of its own cache, the verifying batch rows, and the speculative loop with
//! the head as draft source (output identical to no speculation). Child module of `ds2_tests` (it reuses the fixture builders and the reference helpers).
//!
//! NOTHING here proves anything about a real DeepSeek file: the tensor roles and the formula are from memory of the DeepSeek-V3 paper, vLLM and llama.cpp (see the REPORT).
//!
//! Planted defects `BURITI_PLANT_A56_MTP=<n>` (see `mtp.rs`), each one must make at least one test of this module fail (the float child included):
//!   1 enorm/hnorm swapped, 2 concat order, 3 wrong token index, 5 trunk cache read, 8 own head ignored, 9 query rope off by one: `the_head_step_matches_the_f64_reference`
//!   4 draft accepted without verification, 6 hidden rows shifted: `the_speculative_loop_is_identical_with_the_head` (6 also `the_verifying_rows_equal_the_token_by_token_state`)
//!   7 nextn counted as a layer: `the_loader_reads_the_head`        10 rows survive a changed text: `stale_rows_and_gaps_follow_the_window`

use super::super::ds2::mtp::{self, MtpInfo};
use super::*;
use crate::native::{run, spec, Kind, Sampling, Stops};
use axum::body::Bytes;
use tokio::sync::mpsc;

/// Trunk of three layers (the first dense, two MoE) plus one extra MoE block (the nextn block, index 3).
const L: usize = 3;
const MT: Sp = Sp { n_layer: L, n_dense: 1, ..MINI };

/// Tensors of the trunk, the extra block and the head. `sep`: the head has its own `embed_tokens`, `shared_head_head` and `shared_head_norm` (else it falls back to the trunk's).
/// The two norm weights are very different on purpose (2.0 and 0.3) so that swapping them or the concat order changes the result a lot.
fn mtp_tensors(sp: Sp, seed: u64, sep: bool) -> Vec<Tn> {
    let nv = vocab().0.len();
    let mut w = make_weights(Sp { n_layer: sp.n_layer + 1, ..sp }, seed, nv);
    let mut r = Rng(seed ^ 0x0a56_0a56_0a56_0a56);
    let (e, l) = (sp.n_embd, sp.n_layer);
    let g = |fan_in: usize, gain: f32| gain / (fan_in as f32).sqrt();
    w.push(q8(&format!("blk.{l}.nextn.eh_proj.weight"), &[2 * e, e], r.vec(2 * e * e, g(2 * e, 3.0), 0.0)));
    w.push(f32t(&format!("blk.{l}.nextn.enorm.weight"), &[e], r.vec(e, 0.1, 2.0)));
    w.push(f32t(&format!("blk.{l}.nextn.hnorm.weight"), &[e], r.vec(e, 0.05, 0.3)));
    if sep {
        w.push(f32t(&format!("blk.{l}.nextn.shared_head_norm.weight"), &[e], r.vec(e, 0.3, 1.0)));
        w.push(q8(&format!("blk.{l}.nextn.embed_tokens.weight"), &[e, nv], r.vec(e * nv, 1.0, 0.0)));
        w.push(q8(&format!("blk.{l}.nextn.shared_head_head.weight"), &[e, nv], r.vec(e * nv, g(e, 3.0), 0.0)));
    }
    w
}

fn mtp_gguf(sp: Sp, seed: u64, sep: bool, tweak: impl FnOnce(&mut Vec<Tn>, &mut Vec<(String, Value)>)) -> crate::native::gguf::Gguf {
    let mut w = mtp_tensors(sp, seed, sep);
    let mut m = meta(Sp { n_layer: sp.n_layer + 1, ..sp });
    m.push(("deepseek2.nextn_predict_layers".to_string(), Value::U(1)));
    tweak(&mut w, &mut m);
    let mut b = GgufBuilder::with_capacity(0);
    for (k, v) in m {
        b.set(&k, v);
    }
    for t in &w {
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    b.finish()
}

fn mtp_model(sp: Sp, seed: u64, sep: bool) -> (Model, Vec<Tn>) {
    let g = mtp_gguf(sp, seed, sep, |_, _| {});
    (Model::from_gguf(g, false).expect("load the synthetic deepseek2 with a nextn block"), mtp_tensors(sp, seed, sep))
}

fn replace(w: &mut Vec<Tn>, name: &str, t: Tn) {
    w.retain(|x| x.name != name);
    w.push(t);
}

fn load_error(g: crate::native::gguf::Gguf) -> Option<String> {
    Model::from_gguf(g, false).err()
}

// ---------------------------------------------------------------------------------------------- the f64 reference of the head

/// Logits of the head at the position `hs.len() - 1`, in f64, expanded attention over its OWN cache of the positions `first..`: row `p` is built from the trunk's normalised hidden
/// state `hs[p]` and the token `t[p + 1]`: `eh_proj . [enorm(embed) | hnorm(h)]`, one MoE block, then `shared_head_norm` and the head matrix. The trunk hidden states are inputs
/// (the trunk itself is proved against its own reference by `ds2_tests`).
fn ref_mtp(sp: Sp, w: &[Tn], t: &[u32], hs: &[Vec<f32>], sep: bool, first: usize) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|x| (x.name.as_str(), &x.deq)).collect();
    let g = |n: &str| -> &Vec<f32> { get[n] };
    let (e, nh, qh) = (sp.n_embd, sp.n_head, sp.nope + sp.rope);
    let l = sp.n_layer;
    let p = |s: &str| format!("blk.{l}.{s}");
    let mscale = 0.1 * (LOG_MUL_FILE / 0.1) * YARN_FACTOR.ln() + 1.0;
    let scale = (qh as f64).powf(-0.5) * mscale * mscale;
    let mut cache: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
    let mut last = Vec::new();
    for pos in first..hs.len() {
        let emb_name = if sep { p("nextn.embed_tokens.weight") } else { "token_embd.weight".to_string() };
        let tok = t[pos + 1] as usize;
        let emb: Vec<f64> = g(&emb_name)[tok * e..(tok + 1) * e].iter().map(|v| *v as f64).collect();
        let en = rms(&emb, g(&p("nextn.enorm.weight")));
        let hv: Vec<f64> = hs[pos].iter().map(|v| *v as f64).collect();
        let hn = rms(&hv, g(&p("nextn.hnorm.weight")));
        let cat: Vec<f64> = en.into_iter().chain(hn).collect();
        let mut x = mv(g(&p("nextn.eh_proj.weight")), &cat);

        let (cos, sin) = hf_cos_sin(sp.rope, pos);
        let a = rms(&x, g(&p("attn_norm.weight")));
        let q = if sp.q_lora > 0 {
            let qa = rms(&mv(g(&p("attn_q_a.weight")), &a), g(&p("attn_q_a_norm.weight")));
            mv(g(&p("attn_q_b.weight")), &qa)
        } else {
            mv(g(&p("attn_q.weight")), &a)
        };
        let kv = mv(g(&p("attn_kv_a_mqa.weight")), &a);
        let c = rms(&kv[..sp.rank], g(&p("attn_kv_a_norm.weight")));
        let mut kpe = kv[sp.rank..].to_vec();
        rot_adjacent(&mut kpe, &cos, &sin);
        let wk = |h: usize, j: usize, c: usize| -> f64 {
            if sp.split {
                g(&p("attn_k_b.weight"))[(h * sp.rank + c) * sp.nope + j] as f64
            } else {
                g(&p("attn_kv_b.weight"))[(h * (sp.nope + sp.vh) + j) * sp.rank + c] as f64
            }
        };
        let wv = |h: usize, r: usize, c: usize| -> f64 {
            if sp.split {
                g(&p("attn_v_b.weight"))[(h * sp.vh + r) * sp.rank + c] as f64
            } else {
                g(&p("attn_kv_b.weight"))[(h * (sp.nope + sp.vh) + sp.nope + r) * sp.rank + c] as f64
            }
        };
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
        cache.push((kpe, k_nope, v_all));
        let mut att = vec![0f64; nh * sp.vh];
        for h in 0..nh {
            let qrow = &q[h * qh..(h + 1) * qh];
            let q_nope = &qrow[..sp.nope];
            let mut q_pe = qrow[sp.nope..].to_vec();
            rot_adjacent(&mut q_pe, &cos, &sin);
            let mut sc: Vec<f64> = Vec::new();
            for (kp, kn, _) in &cache {
                let mut s: f64 = q_nope.iter().zip(&kn[h * sp.nope..(h + 1) * sp.nope]).map(|(a, b)| a * b).sum();
                s += q_pe.iter().zip(kp).map(|(a, b)| a * b).sum::<f64>();
                sc.push(s * scale);
            }
            let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
            let z: f64 = ex.iter().sum();
            for r in 0..sp.vh {
                let mut o = 0.0;
                for (ti, (_, _, vv)) in cache.iter().enumerate() {
                    o += ex[ti] / z * vv[h * sp.vh + r];
                }
                att[h * sp.vh + r] = o;
            }
        }
        let proj = mv(g(&p("attn_output.weight")), &att);
        x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
        let m = rms(&x, g(&p("ffn_norm.weight")));
        // the nextn block is always a MoE block here (softmax router, shared expert)
        let (nf, ne) = (sp.n_ff_exp, sp.n_expert);
        let logits = mv(g(&p("ffn_gate_inp.weight")), &m);
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap().then(a.cmp(&b)));
        let chosen = &order[..sp.used];
        let zk: f64 = chosen.iter().map(|&i| ex[i] / z).sum();
        let mut ffn = vec![0f64; e];
        for &i in chosen {
            let mut wgt = ex[i] / z;
            if sp.norm {
                wgt /= zk;
            }
            wgt *= sp.wscale as f64;
            let (gw, uw, dw) = (g(&p("ffn_gate_exps.weight")), g(&p("ffn_up_exps.weight")), g(&p("ffn_down_exps.weight")));
            let o = swiglu(&gw[i * nf * e..(i + 1) * nf * e], &uw[i * nf * e..(i + 1) * nf * e], &dw[i * e * nf..(i + 1) * e * nf], &m, nf);
            ffn.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
        }
        let sh = swiglu(g(&p("ffn_gate_shexp.weight")), g(&p("ffn_up_shexp.weight")), g(&p("ffn_down_shexp.weight")), &m, nf * sp.n_shared);
        ffn.iter_mut().zip(&sh).for_each(|(a, b)| *a += b);
        x.iter_mut().zip(&ffn).for_each(|(a, b)| *a += b);

        if pos + 1 == hs.len() {
            let norm = if sep { p("nextn.shared_head_norm.weight") } else { "output_norm.weight".to_string() };
            let head = if sep { p("nextn.shared_head_head.weight") } else { "output.weight".to_string() };
            last = mv(g(&head), &rms(&x, g(&norm)));
        }
    }
    last
}

/// The trunk goes token by token; the head is called at every position `pos` of `from..=to` for which `draft(pos)` holds (the committed text is `t[..=pos]`, the trunk has forwarded
/// `t[..pos]`). `hs` collects the trunk's hidden state of every forwarded position. Returns the logits of the first head step of each call.
fn drive(m: &Model, s: &mut Session, t: &[u32], from: usize, to: usize, hs: &mut Vec<Vec<f32>>, draft: impl Fn(usize) -> bool) -> Vec<Vec<f32>> {
    let mut all = Vec::new();
    for pos in from..=to {
        let i = pos - 1;
        m.forward(s, t[i], i, true);
        s.tokens.push(t[i]);
        hs.push(s.xn.clone());
        if draft(pos) {
            let (_, lg) = m.ds_mtp_run(s, &t[..=pos], 1).expect("the head drafts");
            all.push(lg);
        }
    }
    all
}

/// int8 activations amplify the rounding of these toy models (the trunk tests measured 12% of the largest logit and the MoE variants up to 30%): the bound outside the float mode only says
/// "the right model, not garbage"; the EXACT proof is the float-activation child below (2%), where the planted defects are required to be caught.
fn mtp_tol() -> f64 {
    if clean_tol() < 0.1 {
        clean_tol()
    } else {
        0.5
    }
}

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_head() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sep in [true, false] {
        let (m, w) = mtp_model(MT, 5, sep);
        let d = m.ds2.as_ref().expect("the deepseek2 arm");
        // the nextn block is NOT a trunk layer
        assert_eq!(d.layers.len(), L, "sep {sep}: the nextn block must not be counted as a layer of the trunk");
        assert_eq!(m.cfg.n_layer, L);
        assert!(d.mtp.is_some() && m.mtp_heads() == 1, "sep {sep}: the head must be loaded");
        assert!(m.spec_supported() && m.ds_mtp_on(), "a model with a head can speculate (its trunk has a batch pass with hidden rows)");
        // the trunk still equals its own reference (the extra block changes nothing about it)
        let t = toks(9, 3);
        let want = ref_logits(MT, &w, &t);
        let mx = max_abs(&want);
        let got = run_seq(&m, &t, 64);
        assert!(diff(&got.logits, &want) < clean_tol() * mx, "the trunk with a head is far from the reference: {} (max logit {mx})", diff(&got.logits, &want));
    }
    // no head in the file: unchanged behaviour (the existing tests assert `!spec_supported()` for these)
    let (m, _) = mini_model(MINI, 5, false);
    assert!(m.ds2.as_ref().unwrap().mtp.is_none() && !m.spec_supported() && m.mtp_heads() == 0);
    // BURITI_MTP=0: the head is not even loaded, and the model does not speculate
    mtp::test_force(Some(false));
    let g = mtp_gguf(MT, 5, true, |_, _| {});
    let off = Model::from_gguf(g, false).expect("loads without the head");
    mtp::test_force(None);
    assert!(off.ds2.as_ref().unwrap().mtp.is_none() && !off.spec_supported() && !off.ds_mtp_on());
    // a loaded head switched off afterwards by the switch is not used either
    let (m, _) = mtp_model(MT, 5, true);
    mtp::test_force(Some(false));
    let (spec_off, on_off) = (m.spec_supported(), m.ds_mtp_on());
    mtp::test_force(None);
    assert!(!spec_off && !on_off);
    // the repacking path of the loader leaves the head alone
    let g = mtp_gguf(MT, 5, true, |_, _| {});
    assert!(Model::from_gguf(g, true).expect("loads with repacking").ds2.as_ref().unwrap().mtp.is_some());
}

#[test]
fn the_header_report_is_pure() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = mtp_gguf(MT, 5, true, |_, _| {});
    assert_eq!(mtp::heads_in_gguf(&g).unwrap(), MtpInfo { arch: "deepseek2".into(), block_count: L + 1, layers: 1, complete: true, usable: true });
    // the key says one head but the file has no head tensors: reported, not usable
    let g = mtp_gguf(MT, 5, true, |w, _| w.retain(|t| !t.name.contains(".nextn.")));
    let i = mtp::heads_in_gguf(&g).unwrap();
    assert!(i.layers == 1 && !i.complete && !i.usable, "{i:?}");
    // no head at all
    let g = mtp_gguf(MT, 5, true, |w, m| {
        w.retain(|t| !t.name.contains(".nextn."));
        m.push(("deepseek2.nextn_predict_layers".to_string(), Value::U(0)));
    });
    assert_eq!(mtp::heads_in_gguf(&g).unwrap().layers, 0);
    // the header contradicts itself
    let g = mtp_gguf(MT, 5, true, |_, m| m.push(("deepseek2.nextn_predict_layers".to_string(), Value::U((L + 1) as u64))));
    assert!(mtp::heads_in_gguf(&g).is_err());
    // a DeepSeek-V4.1 style header (other architecture): the heads are counted but the own engine does not use them
    let mut b = GgufBuilder::with_capacity(0);
    b.set("general.architecture", Value::S("deepseek41".into()));
    b.set("deepseek41.block_count", Value::U(5));
    b.set("deepseek41.nextn_predict_layers", Value::U(1));
    for n in ["eh_proj", "enorm", "hnorm"] {
        let t = f32t(&format!("blk.4.nextn.{n}.weight"), &[4], vec![0.0; 4]);
        b.add_tensor(&t.name, &t.dims, t.dtype, &t.bytes).unwrap();
    }
    let i = mtp::heads_in_gguf(&b.finish()).unwrap();
    assert!(i.arch == "deepseek41" && i.layers == 1 && i.complete && !i.usable, "{i:?}");
    // no architecture at all
    assert!(mtp::heads_in_gguf(&GgufBuilder::with_capacity(0).finish()).is_err());
}

#[test]
fn malformed_head_files_are_refused() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let e = MT.n_embd;
    let nv = vocab().0.len();
    let l = L;
    // the key claims that every block is a head
    let r = load_error(mtp_gguf(MT, 5, true, |_, m| m.push(("deepseek2.nextn_predict_layers".to_string(), Value::U((L + 1) as u64)))));
    assert!(r.as_deref().is_some_and(|m| m.contains("nextn_predict_layers")), "{r:?}");
    // eh_proj with the wrong shape
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| replace(w, &format!("blk.{l}.nextn.eh_proj.weight"), q8(&format!("blk.{l}.nextn.eh_proj.weight"), &[e, e], vec![0.01; e * e]))));
    assert!(r.as_deref().is_some_and(|m| m.contains("eh_proj")), "{r:?}");
    // hnorm missing
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| w.retain(|t| !t.name.ends_with("nextn.hnorm.weight"))));
    assert!(r.as_deref().is_some_and(|m| m.contains("hnorm")), "{r:?}");
    // enorm of the wrong length
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| replace(w, &format!("blk.{l}.nextn.enorm.weight"), f32t(&format!("blk.{l}.nextn.enorm.weight"), &[e / 2], vec![1.0; e / 2]))));
    assert!(r.as_deref().is_some_and(|m| m.contains("enorm")), "{r:?}");
    // shared_head_norm of the wrong length
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| replace(w, &format!("blk.{l}.nextn.shared_head_norm.weight"), f32t(&format!("blk.{l}.nextn.shared_head_norm.weight"), &[e / 2], vec![1.0; e / 2]))));
    assert!(r.as_deref().is_some_and(|m| m.contains("shared_head_norm")), "{r:?}");
    // shared_head_head with too few columns
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| replace(w, &format!("blk.{l}.nextn.shared_head_head.weight"), q8(&format!("blk.{l}.nextn.shared_head_head.weight"), &[e / 2, nv], vec![0.01; e / 2 * nv]))));
    assert!(r.as_deref().is_some_and(|m| m.contains("shared_head_head")), "{r:?}");
    // embed_tokens with fewer rows than the vocabulary
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| replace(w, &format!("blk.{l}.nextn.embed_tokens.weight"), q8(&format!("blk.{l}.nextn.embed_tokens.weight"), &[e, 100], vec![0.01; e * 100]))));
    assert!(r.as_deref().is_some_and(|m| m.contains("embed_tokens")), "{r:?}");
    // the block of the head lacks its attention norm
    let r = load_error(mtp_gguf(MT, 5, true, |w, _| w.retain(|t| t.name != format!("blk.{l}.attn_norm.weight"))));
    assert!(r.as_deref().is_some_and(|m| m.contains(&format!("blk.{l}"))), "{r:?}");
    // the key says one head but the file has none of its tensors: an ordinary model without a head, not an error
    let g = mtp_gguf(MT, 5, true, |w, _| w.retain(|t| !t.name.contains(".nextn.")));
    let m = Model::from_gguf(g, false).expect("a file without the head tensors loads");
    assert!(m.ds2.as_ref().unwrap().mtp.is_none() && !m.spec_supported());
}

/// The first step of the head against the f64 reference at every position of a short text (the head's cache grows one row per call, as in the loop).
#[test]
fn the_head_step_matches_the_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sep, seed) in [(true, 5u64), (false, 9)] {
        let (m, w) = mtp_model(MT, seed, sep);
        let t = toks(11, seed as u32);
        let mut s = m.new_session(64);
        let mut hs = Vec::new();
        let got = drive(&m, &mut s, &t, 1, 9, &mut hs, |_| true);
        assert_eq!(got.len(), 9);
        for (k, lg) in got.iter().enumerate() {
            let pos = k + 1;
            let want = ref_mtp(MT, &w, &t, &hs[..pos], sep, 0);
            let mx = max_abs(&want);
            let d = diff(lg, &want);
            eprintln!("sep {sep} pos {pos}: max |logit| {mx:.2}, head step {d:.4}");
            assert!(d < mtp_tol() * mx, "sep {sep} pos {pos}: the head step is far from the reference: {d} (max logit {mx})");
        }
    }
}

/// The cache window: rows follow the committed text (a changed text cuts them: plant 10), a skipped call restarts the window, a repeated call recomputes the same answer.
#[test]
fn stale_rows_and_gaps_follow_the_window() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, w) = mtp_model(MT, 5, true);
    let a = toks(12, 1);
    // another text that shares the first five tokens
    let mut b = a.clone();
    for x in b.iter_mut().skip(5) {
        *x = (*x + 7) % 256;
    }
    let mut sa = m.new_session(64);
    let mut hs_a = Vec::new();
    drive(&m, &mut sa, &a, 1, 9, &mut hs_a, |_| true); // the head's window now holds rows 0..=8 of text A
    // text B at position 7: the first 5 tokens agree, so rows 0..=3 are still valid, rows 4.. are not, and row 6 is the one to compute: a gap, the window restarts at 6
    let mut sb = m.new_session(64);
    let mut hs_b = Vec::new();
    for (i, &x) in b.iter().enumerate().take(6) {
        m.forward(&mut sb, x, i, true);
        sb.tokens.push(x);
        hs_b.push(sb.xn.clone());
    }
    let got = drive(&m, &mut sb, &b, 7, 7, &mut hs_b, |_| true);
    assert_eq!(hs_b.len(), 7);
    let want = ref_mtp(MT, &w, &b, &hs_b, true, 6);
    let mx = max_abs(&want);
    let d = diff(&got[0], &want);
    assert!(d < mtp_tol() * mx, "rows of the old text leaked into the window: {d} (max logit {mx})");
    // a skipped call: drafts at 1, 2, 3, then 5 (4 skipped): the window restarts at position 4
    let (m, w) = mtp_model(MT, 7, true);
    let t = toks(11, 4);
    let mut s = m.new_session(64);
    let mut hs = Vec::new();
    let got = drive(&m, &mut s, &t, 1, 5, &mut hs, |p| p != 4);
    assert_eq!(got.len(), 4);
    let want = ref_mtp(MT, &w, &t, &hs, true, 4);
    let mx = max_abs(&want);
    let d = diff(got.last().unwrap(), &want);
    assert!(d < mtp_tol() * mx, "the window did not restart after a gap: {d} (max logit {mx})");
    // the same call twice gives the same logits (the row of the position is recomputed, not appended)
    let committed = &t[..=5];
    let (d1, l1) = m.ds_mtp_run(&s, committed, 2).expect("drafts");
    let (d2, l2) = m.ds_mtp_run(&s, committed, 2).expect("drafts again");
    assert!(d1 == d2 && l1 == l2, "a repeated call changed the answer");
}

/// Edge cases of the draft entry point: nothing is proposed for an inconsistent request, never more than the cap, never an out-of-range token.
#[test]
fn the_draft_entry_point_refuses_inconsistent_requests() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mtp_model(MT, 5, true);
    let t = toks(8, 2);
    let mut s = m.new_session(64);
    let mut hs = Vec::new();
    drive(&m, &mut s, &t, 1, 5, &mut hs, |_| false);
    let committed = &t[..=5];
    assert!(m.ds_mtp_run(&s, committed, 2).is_some());
    assert!(m.ds_mtp_run(&s, committed, 0).is_none(), "max 0");
    assert!(m.ds_mtp_run(&s, &t[..=4], 2).is_none(), "the trunk has forwarded another number of tokens");
    assert!(m.ds_mtp_run(&s, &t[..1], 2).is_none(), "n < 2");
    let mut bad = committed.to_vec();
    bad[2] = m.cfg.n_vocab as u32;
    assert!(m.ds_mtp_run(&s, &bad, 2).is_none(), "a token outside the vocabulary");
    let d = m.ds_mtp_draft(&s, committed, 8);
    assert!(d.len() <= 2 && d.iter().all(|&x| (x as usize) < m.cfg.n_vocab && !m.tok.eos.contains(&x)), "{d:?}");
    // a model without a head never drafts
    let (plain, _) = mini_model(MINI, 5, false);
    let mut sp = plain.new_session(64);
    plain.forward(&mut sp, t[0], 0, true);
    sp.tokens.push(t[0]);
    assert!(plain.ds_mtp_run(&sp, &t[..2], 2).is_none());
}

/// The verifying batch: the rows it returns are bit-identical to the token-by-token state, in one batch and in two, and the KV bytes are the same (plant 6).
#[test]
fn the_verifying_rows_equal_the_token_by_token_state() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mtp_model(MT, 5, true);
    let t = toks(14, 3);
    let mut s1 = m.new_session(64);
    let mut rows_seq: Vec<f32> = Vec::new();
    for (i, &x) in t.iter().enumerate() {
        m.forward(&mut s1, x, i, true);
        rows_seq.extend_from_slice(&s1.xn);
    }
    for split in [14usize, 6, 1] {
        let mut s2 = m.new_session(64);
        let mut rows: Vec<f32> = Vec::new();
        m.forward_spec_rows(&mut s2, &t[..split], 0, &mut rows).unwrap();
        if split < t.len() {
            m.forward_spec_rows(&mut s2, &t[split..], split, &mut rows).unwrap();
        }
        assert_eq!(rows.len(), rows_seq.len());
        assert!(rows == rows_seq, "split {split}: the hidden rows of the batch differ from the token-by-token state");
        let cd = m.ds2.as_ref().unwrap().dims.cache_dim();
        for l in 0..L {
            assert!(s1.kv().0[l][..14 * cd] == s2.kv().0[l][..14 * cd], "split {split}: KV bytes of layer {l} differ");
        }
    }
    // without the sink a plain pass appends nothing anywhere (the logits path is untouched): the logits of a batch equal those of the sequence
    let mut s3 = m.new_session(64);
    m.forward_batch(&mut s3, &t, 0, true);
    assert!(s3.logits == s1.logits, "a plain batch changed its logits");
}

// ---------------------------------------------------------------------------------------------- the speculative loop

fn sampling(temperature: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k: if temperature > 0.0 { 20 } else { 0 }, top_p: if temperature > 0.0 { 0.8 } else { 1.0 }, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed, logprobs: None }
}

struct Out {
    sse: String,
    tokens: Vec<u32>,
    kv: Vec<u16>,
    stats: spec::Stats,
}

fn gen(m: &Model, prompt: &[u32], max_new: usize, s: Sampling, on: bool) -> Out {
    spec::test_force(Some(on));
    let mut sess = m.new_session(160);
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    run(m, &mut sess, prompt.to_vec(), max_new, s, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut sse = String::new();
    while let Ok(b) = rx.try_recv() {
        sse.push_str(&String::from_utf8_lossy(&b));
    }
    let stats = spec::last_stats();
    spec::test_force(None);
    let cd = m.ds2.as_ref().unwrap().dims.cache_dim();
    let n = sess.tokens.len();
    let mut kv = Vec::new();
    for l in 0..sess.kv().0.len() {
        let k = &sess.kv().0[l];
        kv.extend_from_slice(&k[..(n * cd).min(k.len())]);
    }
    Out { sse, tokens: sess.tokens.clone(), kv, stats }
}

fn same(off: &Out, on: &Out, what: &str) {
    if off.tokens != on.tokens {
        let at = off.tokens.iter().zip(&on.tokens).position(|(a, b)| a != b).unwrap_or(off.tokens.len().min(on.tokens.len()));
        panic!("{what}: token ids differ at index {at} (OFF {} tokens, ON {} tokens)", off.tokens.len(), on.tokens.len());
    }
    assert!(off.sse == on.sse, "{what}: the text / finish / usage sent to the client differ");
    assert!(off.kv == on.kv, "{what}: the KV bytes of the committed positions differ");
}

/// Speculation with the head is identical to no speculation: greedy and sampled, with a fake source that is right, half right and wrong on a schedule (so accepted AND
/// rejected drafts go through the real loop, the verifying batch and the rollback), and with the real (random, almost always wrong) head of the synthetic model.
#[test]
fn the_speculative_loop_is_identical_with_the_head() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mtp_model(MT, 5, true);
    assert!(m.spec_supported());
    let plant4 = std::env::var("BURITI_PLANT_A56_MTP").ok().as_deref() == Some("4");
    let (mut cases, mut accepted_total, mut proposed_total) = (0usize, 0usize, 0usize);
    // several prompts: a random synthetic model may meet its end token early in one of them (that case is skipped, and at least two must remain)
    for ps in 0..4u32 {
        let prompt: Vec<u32> = (0..12u32).map(|i| 4 + (i * 13 + ps * 29 + 3) % 200).collect();
        for (name, s) in [("greedy", sampling(0.0, None)), ("sampled", sampling(0.8, Some(11 + ps as u64)))] {
            let off = gen(&m, &prompt, 48, s, false);
            assert!(off.stats.drafts == 0, "the OFF run drafted");
            if off.tokens.len() < prompt.len() + 12 {
                continue;
            }
            // the fake source
            mtp::test_oracle(Some(off.tokens.clone()));
            if plant4 {
                spec::test_plant_extra_accept(1);
            }
            let on = gen(&m, &prompt, 48, s, true);
            spec::test_plant_extra_accept(0);
            mtp::test_oracle(None);
            same(&off, &on, &format!("prompt {ps} {name}, fake source"));
            eprintln!("prompt {ps} {name}: drafts {} proposed {} accepted {}", on.stats.drafts, on.stats.proposed, on.stats.accepted);
            accepted_total += on.stats.accepted;
            proposed_total += on.stats.proposed;
            // the real head
            if plant4 {
                spec::test_plant_extra_accept(1);
            }
            let real = gen(&m, &prompt, 48, s, true);
            spec::test_plant_extra_accept(0);
            same(&off, &real, &format!("prompt {ps} {name}, real head"));
            cases += 1;
        }
    }
    assert!(cases >= 2, "too few usable cases ({cases}): the synthetic model stopped early in almost every run");
    assert!(accepted_total > 0, "no draft was ever accepted: the accept path was not exercised");
    assert!(proposed_total > accepted_total, "no draft was ever rejected: the rollback path was not exercised");
    let prompt: Vec<u32> = (0..12u32).map(|i| 4 + (i * 13 + 3) % 200).collect();
    // a model WITHOUT a head is not affected: spec off and on give the same text too (the lookup path only exists for models with a head)
    let (plain, _) = mini_model(MINI, 5, false);
    let a = gen(&plain, &prompt, 24, sampling(0.0, None), false);
    let b = gen(&plain, &prompt, 24, sampling(0.0, None), true);
    same(&a, &b, "no head");
    assert!(b.stats.drafts == 0, "a DeepSeek model without a head must not speculate");
}

/// The precision-critical tests again in a child process with float activations (`BURITI_FLOAT_ACT=1`, read once per process): there the clean engine is within 2% of the
/// largest logit of the f64 reference and every planted defect of the head step is required to be caught.
#[test]
fn mtp_the_exact_mode_matches_the_reference() {
    if std::env::var_os("BURITI_A56_MTP_CHILD").is_some() {
        return; // the child runs the named tests only
    }
    let exe = std::env::current_exe().expect("the path of the test executable");
    let out = std::process::Command::new(exe)
        .args(["ds2_tests::mtp_tests::the_head_step_matches_the_f64_reference", "ds2_tests::mtp_tests::stale_rows_and_gaps_follow_the_window", "ds2_tests::mtp_tests::the_loader_reads_the_head", "--test-threads=1"])
        .env("BURITI_FLOAT_ACT", "1")
        .env("BURITI_A56_MTP_CHILD", "1")
        .output()
        .expect("start the child test process");
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "the float-activation run failed:\n{text}");
    assert!(text.contains("3 passed"), "the child did not run the three tests:\n{text}");
}
