//! Gemma 4 MTP drafter (a20): a SYNTHETIC Gemma 4 chat model and a SYNTHETIC `gemma4-assistant` file.
//!
//! What the tests prove (the real pair is only in the `#[ignore]` tests at the end, for the lead):
//! * the drafter's step against a NAIVE f64 reference of the llama.cpp graph (`drafter_matches_the_naive_reference_*`): the scaled
//!   embedding of the CHAT model, the concat order, the projections, the cache it reads (source layer, the sliding window, the ring
//!   offset, the stale rows past `pos0`), RoPE at `pos0`, the hidden state chain of steps 2 and later, the output scale;
//! * the hidden rows of a batched pass are the bits of the token-by-token hidden states and the pass without the sink gives the same
//!   KV and logits (`hidden_rows_*`): the engine hooks are inert;
//! * the whole thing through `run()`: the output (token ids, bytes to the client, committed KV rows) is IDENTICAL with the assistant
//!   and without it, with a scripted drafter that is right, wrong at the first token, wrong at the second, or mixed (`identity_*`),
//!   with the ring (sliding buffer) and without it, greedy and sampled, and at the context limit;
//! * the loader refuses what does not fit, in English (`loader_*`); the drafter never writes the chat model's cache (`propose_*`).
//!
//! Planted bugs: `BURITI_PLANT_A20_MTP=<n>` (see `gemma4_mtp::plant`), read by the built test executable; every number must make at least
//! one test here fail (the table is in the decision draft). 1 is the plant of `spec.rs` switched on by the harness below.

use super::super::gemma4_mtp::{self, Mtp, ARCH};
use super::*;
use crate::native::{draft, spec, Kind, Sampling, Stops};
use axum::body::Bytes;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use tokio::sync::mpsc;

fn plant_n() -> u32 {
    std::env::var("BURITI_PLANT_A20_MTP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

// ------------------------------------------------------------------ synthetic assistant

#[derive(Clone)]
struct ASpec {
    n_embd: usize,
    n_head: usize,
    swa: Vec<bool>,
    n_ff: usize,
    window: usize,
}

/// 3 layers (sliding, sliding, global): the sliding ones read the chat model's layer `n - 2`, the global one its layer `n - 1`.
fn a_like() -> ASpec {
    ASpec { n_embd: 16, n_head: 4, swa: vec![true, true, false], n_ff: 24, window: 5 }
}

fn a_weights(asp: &ASpec, tsp: &Spec, seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out: Vec<T> = Vec::new();
    let std_k = |cols: usize| 1.5 / (cols as f32).sqrt() * 1.7;
    let e = asp.n_embd;
    push_mat(&mut out, "token_embd.weight".into(), vocab_len(), e, std_k(e) * 1.5, &mut s);
    push_norm(&mut out, "output_norm.weight".into(), e, &mut s);
    push_mat(&mut out, "nextn.post_projection.weight".into(), tsp.n_embd, e, std_k(e), &mut s);
    push_mat(&mut out, "blk.0.nextn.pre_projection.weight".into(), e, 2 * tsp.n_embd, std_k(2 * tsp.n_embd), &mut s);
    for i in 0..asp.swa.len() {
        let p = |x: &str| format!("blk.{i}.{x}");
        let hd = if asp.swa[i] { tsp.hd_swa } else { tsp.hd_full };
        push_mat(&mut out, p("attn_q.weight"), asp.n_head * hd, e, std_k(e), &mut s);
        push_mat(&mut out, p("attn_output.weight"), e, asp.n_head * hd, std_k(asp.n_head * hd), &mut s);
        push_mat(&mut out, p("ffn_gate.weight"), asp.n_ff, e, std_k(e), &mut s);
        push_mat(&mut out, p("ffn_up.weight"), asp.n_ff, e, std_k(e), &mut s);
        push_mat(&mut out, p("ffn_down.weight"), e, asp.n_ff, std_k(asp.n_ff), &mut s);
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            push_norm(&mut out, p(&format!("{n}.weight")), e, &mut s);
        }
        push_norm(&mut out, p("attn_q_norm.weight"), hd, &mut s);
        out.push(T { name: p("layer_output_scale.weight"), dims: vec![1], data: vec![0.5 + 0.9 * (lcg(&mut s) * 0.5 + 0.5)] });
    }
    let half = tsp.hd_full / 2;
    let n_rot = tsp.hd_full / 8;
    out.push(T { name: "rope_freqs.weight".into(), dims: vec![half], data: (0..half).map(|j| if j < n_rot { 1.0 } else { 1e30 }).collect() });
    out
}

fn write_assistant(asp: &ASpec, tsp: &Spec, w: &[T], path: &std::path::Path, out_len: usize, window: usize, arch: &str) {
    let mut h = W::default();
    h.str("general.architecture", arch);
    let k = |s: &str| format!("{ARCH}.{s}");
    h.u32(&k("block_count"), asp.swa.len() as u32);
    h.u32(&k("embedding_length"), asp.n_embd as u32);
    h.u32(&k("embedding_length_out"), out_len as u32);
    h.u32(&k("nextn_predict_layers"), asp.swa.len() as u32);
    h.u32(&k("attention.head_count"), asp.n_head as u32);
    h.u32(&k("feed_forward_length"), asp.n_ff as u32);
    h.u32(&k("attention.key_length"), tsp.hd_full as u32);
    h.u32(&k("attention.key_length_swa"), tsp.hd_swa as u32);
    h.f32(&k("attention.layer_norm_rms_epsilon"), EPS);
    h.u32(&k("attention.sliding_window"), window as u32);
    h.f32(&k("rope.freq_base"), THETA_FULL as f32);
    h.f32(&k("rope.freq_base_swa"), THETA_SWA as f32);
    bools(&mut h, &k("attention.sliding_window_pattern"), &asp.swa);
    h.write(w, path);
}

fn load_mtp_with(asp: &ASpec, tsp: &Spec, w: &[T], target: &Model, out_len: usize, window: usize) -> Result<Mtp, String> {
    let path = tmp_path("a20-asst");
    write_assistant(asp, tsp, w, &path, out_len, window, ARCH);
    let r = Mtp::load(&path, target);
    let _ = std::fs::remove_file(&path);
    r
}

fn load_mtp(asp: &ASpec, tsp: &Spec, w: &[T], target: &Model) -> Mtp {
    load_mtp_with(asp, tsp, w, target, tsp.n_embd, asp.window).unwrap_or_else(|e| panic!("load the synthetic assistant: {e}"))
}

const CTX: usize = 64;

/// `T` is not `Clone`: a copy of the tensors without the ones named in `skip`.
fn dup(w: &[T], skip: &[&str]) -> Vec<T> {
    w.iter().filter(|t| !skip.contains(&t.name.as_str())).map(|t| T { name: t.name.clone(), dims: t.dims.clone(), data: t.data.clone() }).collect()
}

fn target_of(sp: &Spec, seed: u64, chunk: usize) -> Model {
    load_with_chunk(sp, &weights(sp, seed), chunk)
}

// ------------------------------------------------------------------ the naive f64 reference of the assistant graph

fn ref_step(asp: &ASpec, tsp: &Spec, aw: &[T], tw: &[T], ts: &Session, tok: u32, h: &[f64], pos0: usize) -> (Vec<f64>, Vec<f64>) {
    let (e, nb) = (asp.n_embd, tsp.n_embd);
    let emb_t = get(tw, "token_embd.weight");
    let es = (nb as f32).sqrt() as f64;
    let mut xh: Vec<f64> = emb_t[tok as usize * nb..(tok as usize + 1) * nb].iter().map(|&a| a as f64 * es).collect();
    xh.extend_from_slice(h);
    let mut cur = lin(&xh, get(aw, "blk.0.nextn.pre_projection.weight"), e);
    let freqs = get(aw, "rope_freqs.weight");
    let (kc, vc) = ts.kv();
    let n_t = tsp.n_layer();
    for i in 0..asp.swa.len() {
        let swa = asp.swa[i];
        let hd = if swa { tsp.hd_swa } else { tsp.hd_full };
        let want = if swa { n_t - 2 } else { n_t - 1 };
        let (owner, kvn) = (tsp.src(want), tsp.kv(want));
        let (q_dim, kv_dim) = (asp.n_head * hd, kvn * hd);
        let group = asp.n_head / kvn;
        let p = |s: &str| get(aw, &format!("blk.{i}.{s}.weight"));
        let xn = rms(&cur, p("attn_norm"));
        let mut q = lin(&xn, p("attn_q"), q_dim);
        let theta = if swa { THETA_SWA } else { THETA_FULL };
        for hh in 0..asp.n_head {
            let n = rms(&q[hh * hd..(hh + 1) * hd], p("attn_q_norm"));
            q[hh * hd..(hh + 1) * hd].copy_from_slice(&n);
            for j in 0..hd / 2 {
                let fac = if swa { 1.0 } else { freqs[j] as f64 };
                let ang = pos0 as f64 * theta.powf(-(2.0 * j as f64) / hd as f64) / fac;
                let (sn, cs) = ang.sin_cos();
                let (a, b) = (q[hh * hd + j], q[hh * hd + j + hd / 2]);
                q[hh * hd + j] = a * cs - b * sn;
                q[hh * hd + j + hd / 2] = a * sn + b * cs;
            }
        }
        let first = if swa { (pos0 + 1).saturating_sub(asp.window) } else { 0 };
        let base = if swa { ts.g4_base() } else { 0 };
        let f = |x: u16| crate::native::quant::f16_to_f32(x) as f64;
        let mut att = vec![0f64; q_dim];
        for hh in 0..asp.n_head {
            let g = hh / group;
            let sc: Vec<f64> = (first..pos0).map(|t| (0..hd).map(|d| q[hh * hd + d] * f(kc[owner][(t - base) * kv_dim + g * hd + d])).sum::<f64>()).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for d in 0..hd {
                att[hh * hd + d] = (first..pos0).map(|t| ex[t - first] / z * f(vc[owner][(t - base) * kv_dim + g * hd + d])).sum();
            }
        }
        let o = rms(&lin(&att, p("attn_output"), e), p("post_attention_norm"));
        cur.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        let xn = rms(&cur, p("ffn_norm"));
        let gate = lin(&xn, p("ffn_gate"), asp.n_ff);
        let up = lin(&xn, p("ffn_up"), asp.n_ff);
        let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| gelu(g) * u).collect();
        let d = rms(&lin(&m, p("ffn_down"), e), p("post_ffw_norm"));
        cur.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        let sc = p("layer_output_scale")[0] as f64;
        cur.iter_mut().for_each(|a| *a *= sc);
    }
    let hn = rms(&cur, get(aw, "output_norm.weight"));
    let logits = lin(&hn, get(aw, "token_embd.weight"), vocab_len());
    let h_next = lin(&hn, get(aw, "nextn.post_projection.weight"), nb);
    (logits, h_next)
}

fn close(a: &[f32], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = b.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    let worst = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max);
    assert!(worst <= 2e-3 * scale, "{what}: worst difference {worst} (scale {scale})");
}

fn argmax64(v: &[f64]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x >= v[best] {
            best = i;
        }
    }
    best as u32
}

/// A chat-model session at position `pos0` with `pos0` committed tokens, plus `stale` rows of a rejected tail written past them.
fn session_at(m: &Model, pos0: usize, stale: usize) -> (Session, Vec<f32>, Vec<u32>) {
    let tk = toks(pos0 + stale + 1);
    let mut s = m.new_session(CTX);
    m.forward_batch(&mut s, &tk[..pos0], 0, true);
    s.tokens = tk[..pos0].to_vec();
    let h = s.last_hidden().to_vec();
    if stale > 0 {
        // the rows of a draft that was rejected: written, never committed (`tokens` does not hold them)
        m.forward_batch(&mut s, &tk[pos0..pos0 + stale], pos0, false);
    }
    (s, h, tk)
}

#[test]
fn drafter_matches_the_naive_reference_on_every_step_cache_shape_and_ring() {
    let asp = a_like();
    // (chat model, chunk, prompt length): with the ring the window of 5 is far inside the buffer and positions 30 and 45 follow compactions
    for (sp, seed, chunk, pos0) in [(e_like(), 61u64, CTX, 3usize), (e_like(), 62, CTX, 17), (e_like(), 63, 8, 31), (b_like(), 64, 8, 46), (b_like(), 65, CTX, 22)] {
        let tw = weights(&sp, seed);
        let target = load_with_chunk(&sp, &tw, chunk);
        let aw = a_weights(&asp, &sp, seed ^ 0xabc);
        let mtp = load_mtp(&asp, &sp, &aw, &target);
        for stale in [0usize, 3] {
            let (ts, h, tk) = session_at(&target, pos0, stale);
            if chunk < CTX && pos0 > 20 {
                assert!(ts.g4_base() > 0, "the ring never compacted: the offset is not tested");
            }
            // step by step with explicit inputs (also checks the `step` argument: only a planted bug may use it)
            let mut hr: Vec<f64> = h.iter().map(|&x| x as f64).collect();
            let mut hs = h.clone();
            let mut tok = tk[pos0];
            for k in 0..3usize {
                let (rl, rh) = ref_step(&asp, &sp, &aw, &tw, &ts, tok, &hr, pos0);
                let (el, eh) = mtp.step(&target, &ts, tok, &hs, pos0, k).expect("the cache must be readable");
                close(&el, &rl, &format!("pos0 {pos0} stale {stale} step {k} logits"));
                close(&eh, &rh, &format!("pos0 {pos0} stale {stale} step {k} h_next"));
                tok = argmax64(&rl);
                hr = rh;
                hs = eh;
            }
            // the loop of `propose`: the recurrence it runs (token and hidden state fed back) against the same recurrence of the reference
            gemma4_mtp::test_trace(true);
            let mut cs = tk[..pos0].to_vec();
            cs.push(tk[pos0]);
            let got = mtp.propose(&target, &ts, &cs, 4);
            let trace = gemma4_mtp::test_trace(false);
            assert!(trace.len() == got.len() || trace.len() == got.len() + 1, "one trace entry per step (the last one may be the end-of-text that stopped the draft)");
            assert!(!trace.is_empty() && trace.len() <= 4);
            let mut hr: Vec<f64> = h.iter().map(|&x| x as f64).collect();
            let mut tok = tk[pos0];
            for (k, (tl, th)) in trace.iter().enumerate() {
                let (rl, rh) = ref_step(&asp, &sp, &aw, &tw, &ts, tok, &hr, pos0);
                close(tl, &rl, &format!("propose step {k} logits (pos0 {pos0} stale {stale})"));
                close(th, &rh, &format!("propose step {k} h_next (pos0 {pos0} stale {stale})"));
                assert_eq!(got.get(k).copied().unwrap_or(argmax64(&rl)), argmax64(&rl), "propose step {k} token");
                tok = argmax64(&rl);
                hr = rh;
            }
        }
    }
}

#[test]
fn propose_never_writes_the_cache_is_stateless_and_refuses_inconsistent_input() {
    let (asp, sp) = (a_like(), e_like());
    let target = target_of(&sp, 71, 8);
    let aw = a_weights(&asp, &sp, 72);
    let mtp = load_mtp(&asp, &sp, &aw, &target);
    let (ts, _, tk) = session_at(&target, 20, 2);
    let (k0, v0, base0, tokens0) = (ts.kv().0.to_vec(), ts.kv().1.to_vec(), ts.g4_base(), ts.tokens.clone());
    let mut cs = tk[..20].to_vec();
    cs.push(tk[20]);
    let a = mtp.propose(&target, &ts, &cs, 5);
    let b = mtp.propose(&target, &ts, &cs, 5);
    assert_eq!(a, b, "the drafter keeps no state: the same input gives the same draft");
    assert!(ts.kv().0 == &k0[..] && ts.kv().1 == &v0[..] && ts.g4_base() == base0 && ts.tokens == tokens0, "the chat model's session must not change");
    // a shorter request is a prefix of a longer one
    assert_eq!(mtp.propose(&target, &ts, &cs, 2), a[..2.min(a.len())].to_vec());
    // inconsistent input: the session must hold exactly the committed tokens but the last one
    assert!(mtp.propose(&target, &ts, &tk[..22], 3).is_empty(), "committed text longer than the session + 1");
    assert!(mtp.propose(&target, &ts, &tk[..20], 3).is_empty(), "committed text as long as the session");
    assert!(mtp.propose(&target, &ts, &cs, 0).is_empty(), "max 0");
    assert!(mtp.propose(&target, &ts, &[tk[0]], 3).is_empty(), "no committed positions: no keys");
    let mut oob = cs.clone();
    oob[3] = 1_000_000;
    assert!(mtp.propose(&target, &ts, &oob, 3).is_empty(), "a token outside the vocabulary");
}

// ------------------------------------------------------------------ hidden rows

#[test]
fn hidden_rows_are_the_sequential_hidden_states_and_the_sink_is_inert() {
    for (sp, seed) in [(e_like(), 81u64), (b_like(), 82)] {
        let m = target_of(&sp, seed, 8);
        let tk = toks(30);
        // token by token: the hidden state and the logits after every position
        let mut s1 = m.new_session(CTX);
        let (mut hid, mut lg) = (Vec::new(), Vec::new());
        for (i, &t) in tk.iter().enumerate() {
            m.forward(&mut s1, t, i, true);
            hid.push(s1.last_hidden().to_vec());
            lg.push(s1.logits.clone());
        }
        // batches of mixed sizes through the speculative pass (the sink on), then the logits from the rows
        let mut s2 = m.new_session(CTX);
        let mut at = 0;
        for n in [10usize, 7, 1, 7, 5] {
            let mut rows = Vec::new();
            m.forward_spec_rows(&mut s2, &tk[at..at + n], at, &mut rows).unwrap();
            assert_eq!(rows.len(), n * sp.n_embd);
            for i in 0..n {
                let row = &rows[i * sp.n_embd..(i + 1) * sp.n_embd];
                assert!(bits_eq(row, &hid[at + i]), "row {} of the batch starting at {at}: not the sequential hidden state", i);
                m.logits_from_hidden(&mut s2, row);
                assert!(bits_eq(&s2.logits, &lg[at + i]), "logits from the row at position {}", at + i);
            }
            at += n;
        }
        // the same batches WITHOUT the sink: same KV bytes, same ring state, same last logits
        let mut s3 = m.new_session(CTX);
        let mut at = 0;
        for n in [10usize, 7, 1, 7, 5] {
            m.forward_batch(&mut s3, &tk[at..at + n], at, true);
            at += n;
        }
        assert_eq!(s2.g4_base(), s3.g4_base());
        assert!(s2.kv().0 == s3.kv().0 && s2.kv().1 == s3.kv().1, "the sink changed the KV bytes");
        assert!(bits_eq(&s3.logits, &lg[29]));
        // the sink is off after the call: a plain pass appends nothing and leaves no state behind
        let mut rows = Vec::new();
        m.forward_batch(&mut s3, &tk[..3], 0, true);
        m.forward_spec_rows(&mut s3, &[], 0, &mut rows).unwrap();
        assert!(rows.is_empty());
    }
}

// ------------------------------------------------------------------ identity through run()

fn sampling(temperature: f32, repeat_penalty: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k: if temperature > 0.0 { 20 } else { 0 }, top_p: if temperature > 0.0 { 0.8 } else { 1.0 }, min_p: 0.0, repeat_penalty, frequency_penalty: 0.0, presence_penalty: 0.0, seed, logprobs: None }
}

struct Out {
    sse: String,
    tokens: Vec<u32>,
    kv: Vec<u16>,
    lookup: spec::Stats,
    draft: spec::Stats,
}

/// The rows of the committed positions that a later token can still read: every position of the global layers, the last `window` of the sliding ones.
fn committed_kv(m: &Model, sess: &Session) -> Vec<u16> {
    let g = m.g4.as_ref().unwrap();
    let (geo, win) = (g.cache_geometry(), g.window_len());
    let n = sess.tokens.len();
    let (k, v) = sess.kv();
    let mut out = Vec::new();
    for (l, &(swa, nkv, hd, owner)) in geo.iter().enumerate() {
        if owner != l {
            continue;
        }
        let kvd = nkv * hd;
        let first = if swa { n.saturating_sub(win) } else { 0 };
        for p in first..n {
            let row = if swa { p - sess.g4_base() } else { p };
            out.extend_from_slice(&k[l][row * kvd..(row + 1) * kvd]);
            out.extend_from_slice(&v[l][row * kvd..(row + 1) * kvd]);
        }
    }
    out
}

fn gen(m: &Model, d: Option<&Arc<draft::DraftModel>>, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling) -> Out {
    gen_with(m, d, d.is_some(), ctx, prompt, max_new, s)
}

/// `spec_on` = what the setting `speculative` says (the tests of `spec.rs` force it per thread).
fn gen_with(m: &Model, d: Option<&Arc<draft::DraftModel>>, spec_on: bool, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling) -> Out {
    spec::test_force(Some(spec_on));
    let scope = draft::enter(d.cloned());
    let mut sess = m.new_session(ctx);
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    crate::native::run(m, &mut sess, prompt.to_vec(), max_new, s, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    drop(scope);
    let mut sse = String::new();
    while let Ok(b) = rx.try_recv() {
        sse.push_str(&String::from_utf8_lossy(&b));
    }
    let (lookup, draft) = (spec::last_stats(), spec::last_draft_stats());
    spec::test_force(None);
    Out { sse, tokens: sess.tokens.clone(), kv: committed_kv(m, &sess), lookup, draft }
}

/// How the scripted drafter deviates from the true continuation `full` (the plain run's tokens).
#[derive(Clone, Copy, Debug)]
enum Script {
    Perfect,
    /// wrong at index 0 of every draft: rejected at the first position
    WrongFirst,
    /// right at index 0, wrong from index 1 on
    WrongSecond,
    /// the rejection position moves with the call number (right, wrong at 0, wrong at 2, ...)
    Mixed,
    /// the real choice of the assistant (no script)
    Real,
}

fn script_oracle(full: Vec<u32>, mode: Script) -> Option<Rc<dyn Fn(&[u32], usize, u32) -> u32>> {
    if matches!(mode, Script::Real) {
        return None;
    }
    let calls = Cell::new(0usize);
    let last_len = Cell::new(usize::MAX);
    Some(Rc::new(move |committed: &[u32], i: usize, real: u32| {
        let n = committed.len();
        if i == 0 && last_len.get() != n {
            last_len.set(n);
            calls.set(calls.get() + 1);
        }
        let Some(&truth) = full.get(n + i) else { return real };
        let mut wrong = BYTE0 + (truth + 1 + i as u32) % 250;
        if wrong == truth {
            wrong += 1;
        }
        match mode {
            Script::Perfect | Script::Real => truth,
            Script::WrongFirst => wrong,
            Script::WrongSecond => if i == 0 { truth } else { wrong },
            Script::Mixed => match calls.get() % 3 {
                0 => truth,
                1 => if i == 0 { wrong } else { truth },
                _ => if i == 2 { wrong } else { truth },
            },
        }
    }))
}

fn prompt_of(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| BYTE0 + (i * 7 + seed * 13 + (i * i) % 11) % 250).collect()
}

/// Plain run against the run with the assistant (scripted as `mode`); `Err` names the first difference.
fn compare(m: &Model, mtp: &Arc<draft::DraftModel>, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling, mode: Script) -> Result<Out, String> {
    let plain = gen(m, None, ctx, prompt, max_new, s);
    if plain.draft.drafts != 0 || plain.lookup.drafts != 0 {
        return Err("the plain run drafted".into());
    }
    gemma4_mtp::test_oracle(script_oracle(plain.tokens.clone(), mode));
    if plant_n() == 1 {
        spec::test_plant_extra_accept(1); // planted bug 1: a wrong draft token is accepted
    }
    let with = gen(m, Some(mtp), ctx, prompt, max_new, s);
    spec::test_plant_extra_accept(0);
    gemma4_mtp::test_oracle(None);
    if plain.tokens != with.tokens {
        let at = plain.tokens.iter().zip(&with.tokens).position(|(a, b)| a != b).unwrap_or(plain.tokens.len().min(with.tokens.len()));
        return Err(format!("token ids differ at index {at} ({} tokens plain, {} with the assistant)", plain.tokens.len(), with.tokens.len()));
    }
    if plain.sse != with.sse {
        return Err("the text / finish / usage sent to the client differ".into());
    }
    if plain.kv != with.kv {
        return Err("the KV bytes of the committed positions differ".into());
    }
    if with.lookup.drafts != 0 {
        return Err("the prompt lookup ran on a Gemma 4 chat model (it is off there)".into());
    }
    Ok(with)
}

fn arc_mtp(asp: &ASpec, sp: &Spec, target: &Model, seed: u64) -> Arc<draft::DraftModel> {
    let aw = a_weights(asp, sp, seed);
    Arc::new(draft::DraftModel::from_mtp(load_mtp(asp, sp, &aw, target)))
}

#[test]
fn identity_with_scripted_drafts_ring_and_no_ring_greedy_and_sampled() {
    let asp = a_like();
    let (mut accepted_perfect, mut proposed_perfect) = (0usize, 0usize);
    let mut saw = [false; 4]; // never accepted / partly accepted / all accepted / drafted at all
    for (sp, seed) in [(e_like(), 91u64), (b_like(), 92)] {
        for chunk in [8usize, CTX] {
            let target = target_of(&sp, seed, chunk);
            let d = arc_mtp(&asp, &sp, &target, seed + 1);
            assert!(d.is_mtp());
            for ps in 0..2u32 {
                let prompt = prompt_of(ps, 14 + 5 * ps as usize);
                for (sname, s) in [("greedy", sampling(0.0, 1.0, None)), ("greedy+penalty", sampling(0.0, 1.3, None)), ("sampled", sampling(0.8, 1.05, Some(5 + ps as u64)))] {
                    for mode in [Script::Perfect, Script::WrongFirst, Script::WrongSecond, Script::Mixed, Script::Real] {
                        let with = compare(&target, &d, CTX, &prompt, 38, s, mode).unwrap_or_else(|e| panic!("{} chunk {chunk} prompt {ps} {sname} {mode:?}: {e}", if sp.shared > 0 { "e_like" } else { "b_like" }));
                        let (p, a) = (with.draft.proposed, with.draft.accepted);
                        match mode {
                            Script::Perfect => {
                                accepted_perfect += a;
                                proposed_perfect += p;
                            }
                            Script::WrongFirst => assert_eq!(a, 0, "a draft wrong at its first token must never be taken"),
                            _ => {}
                        }
                        if with.draft.drafts > 0 {
                            saw[3] = true;
                            saw[if a == 0 { 0 } else if a < p { 1 } else { 2 }] = true;
                        }
                    }
                }
            }
        }
    }
    eprintln!("MTP synthetic identity: perfect script accepted {accepted_perfect} of {proposed_perfect} proposed tokens");
    assert!(proposed_perfect > 0 && accepted_perfect * 10 >= proposed_perfect * 9, "a script that proposes the true continuation must be accepted ({accepted_perfect} of {proposed_perfect})");
    assert!(saw.iter().all(|&b| b), "the cases never covered: {saw:?} (rejected at every position, partly accepted, fully accepted, drafted)");
}

#[test]
fn identity_at_the_context_limit_and_with_a_short_max_new() {
    let (asp, sp) = (a_like(), e_like());
    let target = target_of(&sp, 93, 8);
    let d = arc_mtp(&asp, &sp, &target, 94);
    let prompt = prompt_of(1, 24);
    for extra in [1usize, 2, 3, 5, 9, 17] {
        for mode in [Script::Perfect, Script::Mixed] {
            compare(&target, &d, prompt.len() + extra, &prompt, 200, sampling(0.0, 1.0, None), mode).unwrap_or_else(|e| panic!("ctx = prompt + {extra} {mode:?}: {e}"));
            compare(&target, &d, CTX, &prompt, extra, sampling(0.0, 1.0, None), mode).unwrap_or_else(|e| panic!("max_new {extra} {mode:?}: {e}"));
        }
    }
}

#[test]
fn gemma4_speculates_only_with_the_assistant() {
    let (asp, sp) = (a_like(), e_like());
    let target = target_of(&sp, 95, 8);
    // a prompt full of repeats: the lookup would find drafts on any other model
    let unit: Vec<u32> = (0..9u32).map(|i| BYTE0 + (i * 11 + 3) % 250).collect();
    let mut prompt = Vec::new();
    for r in 0..5 {
        prompt.extend_from_slice(&unit);
        prompt.push(BYTE0 + (r * 5) % 200);
    }
    prompt.extend_from_slice(&unit[..4]);
    let plain = gen_with(&target, None, true, CTX, &prompt, 30, sampling(0.0, 1.0, None));
    assert_eq!(plain.lookup.drafts, 0, "Gemma 4 without the assistant keeps the plain loop even with speculation on");
    let d = arc_mtp(&asp, &sp, &target, 96);
    let with = compare(&target, &d, CTX, &prompt, 30, sampling(0.0, 1.0, None), Script::Real).unwrap();
    assert_eq!(with.lookup.drafts, 0, "no prompt lookup beside the assistant");
    assert!(with.draft.drafts > 0, "the assistant was never asked");
}

// ------------------------------------------------------------------ loader

#[test]
fn loader_accepts_the_file_and_refuses_what_does_not_fit_in_english() {
    let (asp, sp) = (a_like(), e_like());
    let target = target_of(&sp, 101, 8);
    let aw = a_weights(&asp, &sp, 102);
    assert!(load_mtp_with(&asp, &sp, &aw, &target, sp.n_embd, asp.window).is_ok());
    // the architecture is recognised from the header; the chat model's own file is not an assistant
    let p = tmp_path("a20-isfile");
    write_assistant(&asp, &sp, &aw, &p, sp.n_embd, asp.window, ARCH);
    assert!(draft::DraftModel::is_mtp_file(&p));
    let p2 = tmp_path("a20-isfile2");
    write_model(&sp, &weights(&sp, 103), &p2);
    assert!(!draft::DraftModel::is_mtp_file(&p2) && !draft::DraftModel::is_mtp_file(&tmp_path("a20-missing")));
    // load_any: the same file as the chat model is refused; an assistant needs `Mtp::load`'s checks
    assert!(draft::DraftModel::load_any(&p, &p, &target, 32).err().unwrap().contains("itself"));
    let ok = draft::DraftModel::load_any(&p, &p2, &target, 32).unwrap_or_else(|e| panic!("{e}"));
    assert!(ok.is_mtp());
    let _ = (std::fs::remove_file(&p), std::fs::remove_file(&p2));

    let err = |r: Result<Mtp, String>| r.err().expect("must be refused");
    // a chat model of another width
    let e = err(load_mtp_with(&asp, &sp, &aw, &target, sp.n_embd + 2, asp.window));
    assert!(e.contains("width") && e.is_ascii(), "{e}");
    // a window larger than the chat model's cache keeps
    let e = err(load_mtp_with(&asp, &sp, &aw, &target, sp.n_embd, asp.window + 7));
    assert!(e.contains("window"), "{e}");
    // a missing tensor
    let cut = dup(&aw, &["nextn.post_projection.weight"]);
    let e = err(load_mtp_with(&asp, &sp, &cut, &target, sp.n_embd, asp.window));
    assert!(e.contains("missing tensor") && e.contains("post_projection"), "{e}");
    let cut = dup(&aw, &["blk.2.layer_output_scale.weight"]);
    assert!(err(load_mtp_with(&asp, &sp, &cut, &target, sp.n_embd, asp.window)).contains("layer_output_scale"));
    // a token matrix with fewer rows than the chat model's vocabulary
    let mut short = dup(&aw, &[]);
    let i = short.iter().position(|t| t.name == "token_embd.weight").unwrap();
    let cols = asp.n_embd;
    short[i].dims = vec![cols, vocab_len() - 5];
    short[i].data.truncate(cols * (vocab_len() - 5));
    let e = err(load_mtp_with(&asp, &sp, &short, &target, sp.n_embd, asp.window));
    assert!(e.contains("vocabulary"), "{e}");
    // a layer pattern whose kinds do not match the chat model's last two layers (the last layer of the chat model is global)
    let mut flipped = asp.clone();
    flipped.swa = vec![true, true, true];
    let e = err(load_mtp_with(&flipped, &sp, &aw, &target, sp.n_embd, asp.window));
    assert!(e.contains("does not match") || e.contains("unexpected"), "{e}");
    // another architecture name in the header
    let p3 = tmp_path("a20-arch");
    write_assistant(&asp, &sp, &aw, &p3, sp.n_embd, asp.window, "gemma4");
    let e = Gguf::open(&p3).map_err(|e| e).and_then(|g| Mtp::from_gguf(g, &target, target.g4.as_ref().unwrap().cache_geometry(), 5)).err().unwrap();
    let _ = std::fs::remove_file(&p3);
    assert!(e.contains("not a Gemma 4 assistant"), "{e}");
}

// ------------------------------------------------------------------ real files (ignored)

fn real_pair() -> Option<(String, String)> {
    match (std::env::var("BURITI_TEST_G4"), std::env::var("BURITI_TEST_G4_MTP")) {
        (Ok(t), Ok(a)) => Some((t, a)),
        _ => {
            eprintln!("BURITI_TEST_G4 (Gemma 4 E2B GGUF) and BURITI_TEST_G4_MTP (its assistant GGUF) are not both set: skipping");
            None
        }
    }
}

fn chat(m: &Model, user: &str) -> Vec<u32> {
    m.tok.chat_prompt(&[ChatMsg { role: "user".into(), content: user.into() }])
}

/// REAL pair, identity + acceptance + speed. Needs the chat model (Gemma 4 E2B, a file under 5 GB) and its 98 MB assistant file. Command for the lead (quiet machine,
/// one heavy job; wrap it in `night/safe-run.ps1`):
/// `$env:BURITI_TEST_G4="<E2B .gguf>"; $env:BURITI_TEST_G4_MTP="<gemma-4-E2B-it-assistant .gguf>"; cargo test --bin buriti gemma4_tests::mtp_tests::mtp_identity_acceptance_and_speed_real -- --ignored --nocapture`
/// Prints per prompt: IDENTICAL or the first difference, drafts / proposed / accepted per token position, and the speed of plain and assistant runs INTERLEAVED
/// (plain, assistant, plain, assistant: one pair per prompt; a loaded machine makes it noise). Planted bug 1 must make it fail (printed).
#[test]
#[ignore = "needs BURITI_TEST_G4 and BURITI_TEST_G4_MTP (real files)"]
fn mtp_identity_acceptance_and_speed_real() {
    let Some((tp, ap)) = real_pair() else { return };
    let max_new: usize = std::env::var("BURITI_TEST_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(96);
    let ctx = 2048;
    let target = Model::load(std::path::Path::new(&tp)).expect("load the chat model");
    let t0 = std::time::Instant::now();
    let d = Arc::new(draft::DraftModel::load_any(std::path::Path::new(&ap), std::path::Path::new(&tp), &target, ctx).expect("load the assistant"));
    eprintln!("assistant loaded in {:.1}s", t0.elapsed().as_secs_f32());
    assert!(d.is_mtp());
    let prompts = [
        ("story", chat(&target, "Write a short story about a lighthouse keeper who finds a message in a bottle.")),
        ("explain", chat(&target, "Explain in four sentences how a bicycle stays upright while it moves.")),
        ("code", chat(&target, "Write a Python function that returns the n-th Fibonacci number, with a docstring and two tests.")),
        ("list", chat(&target, "List ten countries in South America with their capitals, one per line.")),
    ];
    let (mut tp_, mut ta_, mut tn_) = (0usize, 0usize, 0usize);
    for (name, prompt) in &prompts {
        // the same ids go to llama-server's /completion for the comparison of the drafts
        eprintln!("IDS {name} {}", prompt.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
        for (sname, s) in [("greedy", sampling(0.0, 1.0, None)), ("seeded", sampling(0.7, 1.05, Some(42)))] {
            let plain = gen(&target, None, ctx, prompt, max_new, s);
            let with = gen(&target, Some(&d), ctx, prompt, max_new, s);
            let plain2 = gen(&target, None, ctx, prompt, max_new, s);
            assert_eq!(plain.tokens, with.tokens, "{name}/{sname}: token ids differ");
            assert_eq!(plain.sse, with.sse, "{name}/{sname}: bytes to the client differ");
            assert!(plain.kv == with.kv, "{name}/{sname}: committed KV differs");
            let tps = |o: &Out| o.lookup.generated as f32 / o.lookup.gen_secs.max(1e-3);
            eprintln!(
                "REAL {name}/{sname}: IDENTICAL ({} tokens). drafts {} proposed {} accepted {} ({:.0}%); tok/s plain {:.2} | assistant {:.2} | plain {:.2} (one run each, interleaved, noisy machine: not a benchmark)",
                with.lookup.generated,
                with.draft.drafts,
                with.draft.proposed,
                with.draft.accepted,
                100.0 * with.draft.accepted as f32 / with.draft.proposed.max(1) as f32,
                tps(&plain),
                tps(&with),
                tps(&plain2)
            );
            tp_ += with.draft.proposed;
            ta_ += with.draft.accepted;
            tn_ += with.lookup.generated;
        }
    }
    eprintln!("REAL total: {tn_} tokens generated with the assistant, {tp_} proposed, {ta_} accepted ({:.0}%)", 100.0 * ta_ as f32 / tp_.max(1) as f32);
    // the planted bug of spec.rs must break the identity where something was rejected, or this run proves nothing
    spec::test_plant_extra_accept(1);
    let broken = compare_real(&target, &d, ctx, &prompts[0].1, max_new);
    spec::test_plant_extra_accept(0);
    eprintln!("planted bug (accept a wrong token) {}", if broken { "CAUGHT" } else { "NOT CAUGHT (no rejected draft in this prompt)" });
}

fn compare_real(m: &Model, d: &Arc<draft::DraftModel>, ctx: usize, prompt: &[u32], max_new: usize) -> bool {
    let s = sampling(0.0, 1.0, None);
    let plain = gen(m, None, ctx, prompt, max_new, s);
    let with = gen(m, Some(d), ctx, prompt, max_new, s);
    plain.tokens != with.tokens
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// REAL chat model only (no assistant needed for the batch part), the cost that bounds the gain: the time of ONE forward over a verified batch of 1, 2, 4 and 8
/// tokens at position 64 on Gemma 4 E2B (the existing batch pass, the one `run()` uses to verify a draft), and, when `BURITI_TEST_G4_MTP` is set, the time
/// of one assistant step and of a 3-token proposal. Command (quiet machine, one heavy job):
/// `$env:BURITI_TEST_G4="<E2B .gguf>"; $env:BURITI_TEST_G4_MTP="<assistant .gguf>"; cargo test --bin buriti gemma4_tests::mtp_tests::mtp_batch_cost_real -- --ignored --nocapture`
/// Prints `n`, the median and the best of 7 repeats, the ratio to n = 1, and the speed-up an assistant with a per-token acceptance of 50 / 70 / 90 % would give
/// for drafts of length n - 1 (expected tokens per cycle `(1 - a^n) / (1 - a)`, cycle cost = verify(n) + the assistant's (n - 1) steps): a MODEL of the gain
/// from measured costs, not a measurement of it.
#[test]
#[ignore = "needs BURITI_TEST_G4 (a real Gemma 4 E2B file); BURITI_TEST_G4_MTP adds the assistant's costs"]
fn mtp_batch_cost_real() {
    let Ok(tp) = std::env::var("BURITI_TEST_G4") else {
        eprintln!("BURITI_TEST_G4 is not set: skipping");
        return;
    };
    let target = Model::load(std::path::Path::new(&tp)).expect("load the chat model");
    let tk = toks(80);
    let mut s = target.new_session(512);
    target.forward_batch(&mut s, &tk[..64], 0, true);
    s.tokens = tk[..64].to_vec();
    let mut cost = std::collections::BTreeMap::new();
    for n in [1usize, 2, 4, 8] {
        let mut ms = Vec::new();
        for rep in 0..8 {
            let t = std::time::Instant::now();
            if n == 1 {
                target.forward(&mut s, tk[64], 64, true);
            } else {
                let mut rows = Vec::new();
                target.forward_spec_rows(&mut s, &tk[64..64 + n], 64, &mut rows).unwrap();
            }
            if rep > 0 {
                ms.push(t.elapsed().as_secs_f64() * 1e3); // the first repeat warms the pages of the file
            }
        }
        let best = ms.iter().cloned().fold(f64::MAX, f64::min);
        let med = median(&mut ms);
        cost.insert(n, med);
        eprintln!("[mtp-cost] verify batch n={n}: median {med:.1} ms, best {best:.1} ms, ratio to n=1 {:.2}, per token {:.1} ms", med / cost[&1], med / n as f64);
    }
    let mut step_ms = 0.0;
    if let Ok(ap) = std::env::var("BURITI_TEST_G4_MTP") {
        let d = draft::DraftModel::load_any(std::path::Path::new(&ap), std::path::Path::new(&tp), &target, 512).expect("load the assistant");
        let mut cs = tk[..64].to_vec();
        cs.push(tk[64]);
        let mut a = Vec::new();
        let mut b = Vec::new();
        for rep in 0..8 {
            let t = std::time::Instant::now();
            let one = d.propose_with(&target, &s, &cs, 1);
            let t1 = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            let three = d.propose_with(&target, &s, &cs, 3);
            let t3 = t.elapsed().as_secs_f64() * 1e3;
            if rep > 0 {
                a.push(t1);
                b.push(t3);
            }
            let _ = (one, three);
        }
        step_ms = median(&mut a);
        eprintln!("[mtp-cost] assistant: one step {:.1} ms, a 3-token proposal {:.1} ms (medians of 7)", step_ms, median(&mut b));
    }
    for a in [0.5f64, 0.7, 0.9] {
        for n in [2usize, 4, 8] {
            let tokens = (1.0 - a.powi(n as i32)) / (1.0 - a);
            let cycle = cost[&n] + step_ms * (n - 1) as f64;
            eprintln!("[mtp-cost] model: acceptance {a:.1}, draft length {}: {tokens:.2} tokens per cycle of {cycle:.1} ms -> {:.2} x the speed of one token per {:.1} ms", n - 1, tokens * cost[&1] / cycle, cost[&1]);
        }
    }
}

// ------------------------------------------------------------------ the dump of the draft candidates (A27)

#[test]
fn top_probs_are_probabilities_among_the_kept_candidates() {
    // 12 logits: the ten largest are 11 down to 2; the two smallest do not enter the sum
    let logits: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let got = gemma4_mtp::top_probs(&logits, 10);
    assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), (2u32..12).rev().collect::<Vec<_>>());
    let sum: f32 = (0..10).map(|j| (-(j as f32)).exp()).sum();
    assert!((got[0].1 - 1.0 / sum).abs() < 1e-6, "{}", got[0].1);
    assert!((got.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-5);
    // ties go to the last token, like the greedy choice; a NaN is never a candidate
    assert_eq!(gemma4_mtp::top_probs(&[1.0, f32::NAN, 1.0], 10).iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 0]);
    assert!(gemma4_mtp::top_probs(&[], 10).is_empty());
}
