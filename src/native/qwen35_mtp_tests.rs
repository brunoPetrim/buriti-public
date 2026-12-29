//! A68: speculative decoding of the Qwen3.5 family: the way back of the recurrent state, the multi-token-prediction block and the time budget.
//! Child of `qwen35_tests` (its builders and its f64 reference). Everything is synthetic; the plants are listed in `qwen35_mtp.rs`.

use super::*;
use crate::native::model::ds2::mtp::test_force;
use crate::native::spec;
use crate::native::spec_state_tests::{ask, identical, prompts, same_session};

/// The file of `sp` with a multi-token-prediction block after the trunk: the tensors of an attention layer of another seed plus the `nextn` ones.
fn with_head(sp: Spec, seed: u64, own_matrices: bool) -> Vec<T> {
    let mut w = make_weights(sp, seed);
    let from = format!("blk.{}.", sp.interval - 1); // the first attention layer
    let to = format!("blk.{}.", sp.n_layer);
    for t in make_weights(sp, seed + 100) {
        if let Some(rest) = t.name.strip_prefix(&from) {
            w.push(T { name: format!("{to}{rest}"), dims: t.dims, data: t.data });
        }
    }
    let (mut s, e, nv) = (seed + 200, sp.n_embd, vocab().0.len());
    let mut add = |name: &str, dims: Vec<usize>, base: f32, amp: f32| {
        let n = dims.iter().product::<usize>();
        w.push(T { name: format!("{to}nextn.{name}.weight"), dims, data: (0..n).map(|_| base + amp * lcg(&mut s)).collect() });
    };
    add("eh_proj", vec![2 * e, e], 0.0, 2.5 / (2.0 * e as f32).sqrt());
    add("enorm", vec![e], 1.0, 0.4);
    add("hnorm", vec![e], 1.0, 0.4);
    add("shared_head_norm", vec![e], 1.0, 0.6);
    if own_matrices {
        add("embed_tokens", vec![e, nv], 0.0, 1.0);
        add("shared_head_head", vec![e, nv], 0.0, 1.0);
    }
    w
}

fn load_weights(sp: Spec, w: &[T], tag: &str) -> (Model, std::path::PathBuf) {
    let path = tmp_path(tag);
    write_gguf(Spec { n_layer: sp.n_layer + 1, ..sp }, w, &path, &sections_of(sp));
    test_force(Some(true)); // whatever BURITI_MTP says
    let m = Model::load_with(&path, false).expect("load the synthetic GGUF with a block");
    test_force(None);
    (m, path)
}

/// Runs `f` with the block switched on for this thread.
fn head_on<R>(f: impl FnOnce() -> R) -> R {
    test_force(Some(true));
    let r = f();
    test_force(None);
    r
}

// ---------------------------------------------------------------- the way back

/// After a verifying pass the state goes back to every possible number of accepted tokens, bit for bit, and what follows is the plain decoding.
#[test]
fn a68_the_state_goes_back_to_every_accepted_count() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, OTHER, MOE35, NEXT] {
        let (m, _w, path) = load_model(sp, 21, "a68-back");
        let t = toks(24, 3);
        let (start, batch) = (9usize, 6usize);
        for keep in 1..=batch {
            // the first `keep` tokens of the batch are the text, the rest of it are wrong guesses
            let mut guess = t[start..start + batch].to_vec();
            guess.iter_mut().skip(keep).for_each(|g| *g = *g % 200 + 7);
            let mut s = m.new_session(64);
            m.forward_batch(&mut s, &t[..start], 0, true);
            let mut rows = Vec::new();
            m.forward_spec_rows(&mut s, &guess, start, &mut rows).unwrap();
            m.spec_rewind(&mut s, start + keep);
            let mut p = m.new_session(64);
            for (i, &x) in t[..start + keep].iter().enumerate() {
                m.forward(&mut p, x, i, true);
                if i >= start {
                    let r = i - start;
                    assert!(rows[r * sp.n_embd..(r + 1) * sp.n_embd] == p.xn[..], "kind {} keep {keep}: hidden row {r}", sp.kind);
                }
            }
            assert_eq!(s.rec.as_ref().unwrap().len(), start + keep);
            assert!(s.rec.as_ref().unwrap().bytes() == p.rec.as_ref().unwrap().bytes(), "kind {} keep {keep}: the state differs from token by token", sp.kind);
            for i in start + keep..t.len() {
                m.forward(&mut s, t[i], i, true);
                m.forward(&mut p, t[i], i, true);
            }
            assert!(s.logits == p.logits, "kind {} keep {keep}: what follows differs", sp.kind);
            assert!(s.rec.as_ref().unwrap().undo.is_none(), "a plain pass drops the log");
        }
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn a68_speculation_is_identical_with_recurrent_state() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (name, sp) in [("Qwen3.5", SMALL), ("Qwen3.5, last layer recurrent", OTHER), ("Qwen3.5-MoE", MOE35), ("Qwen3-Next", NEXT)] {
        let (m, _w, path) = load_model(sp, 11, "a68-id");
        assert!(m.spec_supported() && !m.cut_supported() && !m.q35_head_on(), "{name}");
        identical(&m, name, 96, &prompts(), 40);
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

// ---------------------------------------------------------------- the block

/// The block in f64: `(logits, hidden row after its norm)` after the pairs (`toks[j + 1]`, `hs[j]`), then after one chained token when `more` is set.
fn ref_block(sp: Spec, w: &[T], toks: &[u32], hs: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let li = sp.n_layer;
    let own = |n: &str| w.iter().find(|t| t.name == format!("blk.{li}.nextn.{n}.weight")).map(|t| &t.data[..]);
    let (e, nv) = (sp.n_embd, vocab().0.len());
    let embd = own("embed_tokens").unwrap_or_else(|| get(w, "token_embd.weight"));
    let head = own("shared_head_head").unwrap_or_else(|| get(w, "token_embd.weight"));
    let xs = hs
        .iter()
        .zip(&toks[1..])
        .map(|(h, &t)| {
            let emb: Vec<f64> = embd[t as usize * e..(t as usize + 1) * e].iter().map(|&v| v as f64).collect();
            let mut cat = rms_ref(&emb, own("enorm").unwrap());
            cat.extend(rms_ref(h, own("hnorm").unwrap()));
            lin(&cat, own("eh_proj").unwrap(), e)
        })
        .collect();
    // the block is a one-layer model whose only layer is an attention layer
    let one: Vec<T> = w.iter().filter_map(|t| t.name.strip_prefix(&format!("blk.{li}.")).map(|r| T { name: format!("blk.0.{r}"), dims: t.dims.clone(), data: t.data.clone() })).collect();
    let h = rms_ref(&ref_hidden(Spec { n_layer: 1, interval: 1, ..sp }, &one, xs), own("shared_head_norm").unwrap());
    (lin(&h, head, nv), h)
}

fn argmax(v: &[f64]) -> u32 {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap() as u32
}

/// First step (logits) and the chained steps (tokens) of the block against an independent f64 reference, the cache filled in several calls.
#[test]
fn a68_the_block_matches_the_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (mut chained, mut chained_ok) = (0, 0);
    for (sp, own) in [(SMALL, false), (SMALL, true), (OTHER, false), (MOE35, false)] {
        let w = with_head(sp, 31, own);
        let (m, path) = load_weights(sp, &w, "a68-ref");
        for seed in 0..4u32 {
            let t = toks(20, seed + 1);
            let mut s = m.new_session(64);
            m.q35_head_begin(&mut s, &t[..6], 0);
            let mut rows = Vec::new();
            m.forward_spec_rows(&mut s, &t[..6], 0, &mut rows).unwrap();
            m.q35_head_note(&mut s, 0, &rows);
            let mut hs: Vec<Vec<f64>> = rows.chunks(sp.n_embd).map(|r| r.iter().map(|&v| v as f64).collect()).collect();
            for n in 6..t.len() - 1 {
                // `t[n]` is the token just sampled; the trunk has computed `n` tokens
                if n % 3 != 1 {
                    let (d, got) = m.q35_head_run(&mut s, &t[..=n], 3).expect("the block proposes");
                    let (want, h) = ref_block(sp, &w, &t[..=n], &hs);
                    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    let diff = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
                    assert!(diff < tol(scale), "kind {} own {own} n {n}: the block is {diff:.2e} away from the reference (largest logit {scale:.2})", sp.kind);
                    // the chain: the reference reads its own guess and its own hidden row after the norm
                    let (mut text, mut hh, mut lg, mut h) = (t[..=n].to_vec(), hs.clone(), want, h);
                    for &x in &d {
                        chained += 1;
                        chained_ok += usize::from(argmax(&lg) == x);
                        text.push(x);
                        hh.push(h);
                        (lg, h) = ref_block(sp, &w, &text, &hh);
                    }
                }
                m.forward(&mut s, t[n], n, true);
                m.q35_head_note_last(&mut s, n);
                hs.push(s.xn.iter().map(|&v| v as f64).collect());
            }
        }
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
    eprintln!("chained steps equal to the reference: {chained_ok} of {chained}");
    // two almost equal logits may swap in f32: nearly all, not all
    assert!(chained > 100 && chained_ok * 50 >= chained * 49, "the chain follows another path than the reference: {chained_ok} of {chained}");
}

/// The rows of the block follow the text: rejected guesses, another conversation, a text that shares only its start.
#[test]
fn a68_the_block_never_keeps_rows_of_other_text() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = with_head(SMALL, 31, false);
    let (m, path) = load_weights(SMALL, &w, "a68-rows");
    let e = SMALL.n_embd;
    let rows_of = |t: &[u32]| {
        let mut rows = Vec::new();
        m.forward_spec_rows(&mut m.new_session(64), t, 0, &mut rows).unwrap();
        rows
    };
    // what a state that only saw the positions `from ..` of `t` answers after `t` (the last token is the sampled one)
    let fresh = |t: &[u32], from: usize| {
        let n = t.len() - 1;
        let mut s = m.new_session(64);
        m.q35_head_begin(&mut s, &t[..n], 0);
        m.q35_head_note(&mut s, from, &rows_of(&t[..n])[from * e..]);
        m.q35_head_run(&mut s, t, 1).expect("a proposal").1
    };
    let a = toks(20, 1);
    let mut b = a.clone();
    b[12] = a[12] % 200 + 3;

    // a second request that shares 12 tokens, all of them still computed in the session (the block had read the 13th as its next token)
    let mut s = m.new_session(64);
    m.q35_head_begin(&mut s, &a[..19], 0);
    m.q35_head_note(&mut s, 0, &rows_of(&a[..19]));
    assert!(m.q35_head_run(&mut s, &a, 2).is_some());
    m.q35_head_begin(&mut s, &b[..19], 12);
    m.q35_head_note(&mut s, 12, &rows_of(&b[..19])[12 * e..]);
    assert_eq!(m.q35_head_run(&mut s, &b, 1).expect("a proposal").1, fresh(&b, 12), "rows of the other conversation were kept");

    // a guess rejected in the middle, through the function `run` uses
    let mut s = m.new_session(64);
    m.q35_head_begin(&mut s, &a[..10], 0);
    m.forward_batch(&mut s, &a[..10], 0, true);
    s.tokens.extend_from_slice(&a[..10]);
    m.q35_head_note(&mut s, 0, &rows_of(&a[..10]));
    assert!(m.q35_head_run(&mut s, &a[..11], 3).is_some());
    let batch = [a[10], a[11], 99, 98];
    let mut rows = Vec::new();
    m.forward_spec_rows(&mut s, &batch, 10, &mut rows).unwrap();
    s.tokens.extend_from_slice(&a[10..12]);
    let p = spec::Pending { draft: batch[1..].to_vec(), rows, a: 1, src: spec::Src::Head, secs: 0.0, start: 10 };
    crate::native::end_draft(&m, &mut s, &p, true);
    assert_eq!(m.q35_head_run(&mut s, &a[..13], 1).expect("the block goes on after a rejected guess").1, fresh(&a[..13], 0), "the rows of a rejected guess stayed");
    assert_eq!(s.mtp_shape(), Some((0, 12, 0)));

    // a long stretch without a proposal keeps only its end; a hole starts the cache again
    let mut s = m.new_session(64);
    m.q35_head_begin(&mut s, &a, 0);
    for i in 0..600 {
        m.q35_head_note(&mut s, i, &vec![0.5; e]);
    }
    let (base, rows, pend) = s.mtp_shape().unwrap();
    assert!(base + rows + pend == 600 && rows == 0 && (256..=512).contains(&pend), "{base} {rows} {pend}");
    m.q35_head_note(&mut s, 700, &vec![0.5; e]);
    assert_eq!(s.mtp_shape(), Some((700, 0, 1)));
    assert!(m.q35_head_run(&mut s, &a, 1).is_none(), "a text of another length gets no proposal");
    drop(m);
    let _ = std::fs::remove_file(&path);
}

/// The whole loop with the real (random) block and with scripted guesses on a file that has one: same answer, same state, also over several requests.
#[test]
fn a68_speculation_with_the_block_is_identical() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, MOE35, NEXT] {
        let w = with_head(sp, 31, false);
        let (m, path) = load_weights(sp, &w, "a68-loop");
        head_on(|| {
            assert!(m.q35_head_on());
            identical(&m, "with a block", 96, &prompts(), 40);
            let (mut off, mut on) = (m.new_session(256), m.new_session(256));
            let mut text = Vec::new();
            for p in prompts() {
                text.extend(p);
                let want = ask(&m, &mut off, &text, 24, false);
                assert_eq!(ask(&m, &mut on, &text, 24, true), want, "kind {}: the answer differs", sp.kind);
                same_session(&off, &on, "with the block");
                text = off.tokens.clone();
            }
            assert!(on.mtp_shape().is_some_and(|(_, rows, _)| rows > 0), "kind {}: the block was never asked", sp.kind);
            // switched off: the lookup still works, the block is not asked
            test_force(Some(false));
            assert!(!m.q35_head_on() && m.spec_supported());
        });
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// A block that cannot be used is left out and the model works as if the file had none; the header report counts it.
#[test]
fn a68_a_malformed_block_is_left_out() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let good = with_head(SMALL, 31, true);
    let t = toks(9, 2);
    let answer = |m: &Model| {
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, &t, 0, true);
        s.logits
    };
    let (m, path) = load_weights(SMALL, &good, "a68-good");
    let want = answer(&m);
    assert!(m.q35.as_ref().unwrap().mtp.is_some() && m.cfg.n_layer == SMALL.n_layer, "the block is not a layer of the trunk");
    let info = m.mtp_info().unwrap();
    assert!(info.layers == 1 && info.complete && info.usable, "{info:?}");
    drop(m);
    let _ = std::fs::remove_file(&path);
    for (what, name) in [("missing", "nextn.enorm"), ("missing", "attn_q.weight"), ("shape", "nextn.hnorm"), ("shape", "nextn.eh_proj"), ("shape", "nextn.embed_tokens"), ("missing", "nextn.eh_proj")] {
        let full = format!("blk.{}.{name}", SMALL.n_layer);
        let mut w = with_head(SMALL, 31, true);
        if what == "missing" {
            w.retain(|t| !t.name.starts_with(&full));
        } else {
            let x = w.iter_mut().find(|t| t.name.starts_with(&full)).unwrap();
            x.dims[0] /= 2;
            x.data.truncate(x.dims.iter().product());
        }
        let (m, path) = load_weights(SMALL, &w, "a68-bad");
        assert!(m.q35.as_ref().unwrap().mtp.is_none(), "{what} {name}: the block must not be used");
        assert!(answer(&m) == want, "{what} {name}: the trunk changed");
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// A70: long drafts of forced text (up to 31 tokens) with a state that has to be put back; this vocabulary cuts "the" in several ways.
#[test]
fn a70_forced_text_is_identical_with_recurrent_state() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (name, sp) in [("Qwen3.5", SMALL), ("Qwen3-Next", NEXT)] {
        let (m, _w, path) = load_model(sp, 11, "a70-forced");
        let r = crate::native::model::forced_tests::identical(&m, name, 320, 200);
        drop(m);
        let _ = std::fs::remove_file(&path);
        r.unwrap_or_else(|e| panic!("{e}"));
    }
}
