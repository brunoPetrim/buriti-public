//! A24 (item 28, agent x11): the sliding window of LFM2 / LFM2-MoE files (`lfm2.attention.sliding_window` above 0: every attention layer slides, with the
//! GLOBAL RoPE base and scale, as llama.cpp's `lfm2.cpp` does), the refusal of the d1 decision head, and the sliding KV buffer ("ring") of the LFM2/LFM3 sliding
//! layers (`Q35::ring_cap`: `n_swa + chunk` rows instead of the whole context, the scheme of Gemma 4 applied to the Qwen3.5 path).
//!
//! Everything here is synthetic (F32, tiny models) and was written WITHOUT compiling or running (round a24). References: a naive f64 reference with the window
//! (`ref_logits_w`, written from the rule, not from the engine) and the engine without the buffer (the "full" model: `chunk` so large that `ring_on` is false).
//!
//! Planted defects (`PLANT`, from the test executable also `BURITI_PLANT_A24_LFMX=<id>`): 250 the window of an LFM2 file is ignored, 251 the sliding layers of an
//! LFM2 file take another RoPE base, 252 the buffer start is not reset for a new sequence, 253 pieces longer than the free rows, 254 one row too few kept when
//! the buffer compacts, 255 the recurrent state is not restarted when the buffer refuses a rewind, 256 the loader accepts a decision head. Existing ids reused:
//! 200 (no window) and 201 (window one too long).

use super::*;

const WINDOW: usize = 6;

/// `ref_logits` of `lfm2_tests` with a sliding window on every attention layer (the global RoPE base): a key at distance >= `window` is masked.
fn ref_logits_w(sp: Spec, w: &[T], tokens: &[u32], window: usize) -> Vec<f64> {
    let (hd, e, n_head, n_kv) = (sp.hd(), sp.n_embd, sp.n_head, sp.n_kv);
    let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
    let group = n_head / n_kv;
    let nv = vocab().0.len();
    let embd = get(w, "token_embd.weight");
    let n_layer = sp.kv.len();
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = embd[tk as usize * e..(tk as usize + 1) * e].iter().map(|&v| v as f64).collect();
        for li in 0..n_layer {
            let p = |n: &str| get(w, &format!("blk.{li}.{n}"));
            let xn = rms_ref(&x, p("attn_norm.weight"));
            let mixed: Vec<f64> = if sp.kv[li] == 0 {
                let proj = lin(&xn, p("shortconv.in_proj.weight"), 3 * e);
                let (b, c, xv) = (&proj[..e], &proj[e..2 * e], &proj[2 * e..]);
                hist[li].push((0..e).map(|i| b[i] * xv[i]).collect());
                let cw = p("shortconv.conv.weight");
                let lc = sp.l_cache;
                let mut y = vec![0f64; e];
                for ch in 0..e {
                    let mut sum = 0f64;
                    for i in 0..lc {
                        let back = lc - 1 - i;
                        if pos >= back {
                            sum += cw[ch * lc + i] as f64 * hist[li][pos - back][ch];
                        }
                    }
                    y[ch] = c[ch] * sum;
                }
                lin(&y, p("shortconv.out_proj.weight"), e)
            } else {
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
                let rot = |vec: &mut [f64], heads: usize| {
                    for h in 0..heads {
                        for i in 0..hd / 2 {
                            let ang = pos as f64 * (THETA as f64).powf(-(2.0 * i as f64) / hd as f64);
                            let (sn, cs) = ang.sin_cos();
                            let (a, b) = (vec[h * hd + i], vec[h * hd + i + hd / 2]);
                            vec[h * hd + i] = a * cs - b * sn;
                            vec[h * hd + i + hd / 2] = a * sn + b * cs;
                        }
                    }
                };
                rot(&mut q, n_head);
                rot(&mut k, n_kv);
                ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
                vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
                // standard sliding window: the token itself and the `window - 1` before it
                let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
                let mut att = vec![0f64; q_dim];
                for h in 0..n_head {
                    let g = h / group;
                    let sc: Vec<f64> = (lo..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let zsum: f64 = ex.iter().sum();
                    for d in 0..hd {
                        att[h * hd + d] = (lo..=pos).map(|t| ex[t - lo] / zsum * vs[li][t][g * hd + d]).sum::<f64>();
                    }
                }
                lin(&att, p("attn_output.weight"), e)
            };
            for i in 0..e {
                x[i] += mixed[i];
            }
            let xn = rms_ref(&x, p("ffn_norm.weight"));
            let down = ffn_ref(sp, w, li, &xn);
            for i in 0..e {
                x[i] += down[i];
            }
        }
        if pos == tokens.len() - 1 {
            let xn = rms_ref(&x, get(w, "token_embd_norm.weight"));
            last = (0..nv).map(|r| (0..e).map(|c| embd[r * e + c] as f64 * xn[c]).sum::<f64>()).collect();
        }
    }
    last
}

/// An LFM2 model whose header says `attention.sliding_window = window` (0 = the key is absent); `chunk` sets the buffer rows beyond the window (after loading).
fn load_w(sp: Spec, seed: u64, window: usize, chunk: usize, tag: &str) -> (Model, Vec<T>, std::path::PathBuf) {
    let w = make_weights(sp, seed);
    let path = tmp_path(tag);
    let extra = if window > 0 { vec![("attention.sliding_window", window as u32)] } else { Vec::new() };
    write_gguf(sp, &w, &path, &Opts { extra, ..opts_of(sp) });
    let mut m = Model::load_with(&path, false).expect("load the synthetic LFM2 GGUF with a window");
    if let Some(q) = m.q35.as_mut() {
        q.chunk = chunk;
    }
    (m, w, path)
}

fn engine_vs_ref_w(sp: Spec, seed: u64, window: usize, ntok: usize, plant: u32) -> (f64, f64, f64, f64) {
    PLANT.store(plant, Relaxed);
    let (m, w, path) = load_w(sp, seed, window, 256, "w-ref");
    let tk = toks(ntok, seed as u32);
    let want = ref_logits_w(sp, &w, &tk, window);
    let no_window = ref_logits_w(sp, &w, &tk, 0);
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
    let diff = |l: &[f32], r: &[f64]| l.iter().zip(r).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    let r = (diff(&a.logits, &want), diff(&b.logits, &want), scale, want.iter().zip(&no_window).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max));
    drop(m);
    let _ = std::fs::remove_file(&path);
    r
}

#[test]
fn lfm2_sliding_window_matches_naive_f64_reference() {
    let _g = lock();
    for (sp, seed) in [(SMALL, 7u64), (OTHER, 9)] {
        let (d1, d2, scale, window_effect) = engine_vs_ref_w(sp, seed, WINDOW, 14, 0);
        eprintln!("lfm2 window {WINDOW} layers={}: token by token {d1:.2e}, batch {d2:.2e}, the window changes the reference by {window_effect:.2e} (largest logit {scale:.2})", sp.kv.len());
        assert!(window_effect > 3.0 * tol(scale), "the test model does not feel the window: the reference is the same with and without it ({window_effect})");
        assert!(d1 < tol(scale), "token by token is far from the reference: {d1} (tol {})", tol(scale));
        assert!(d2 < tol(scale), "batch is far from the reference: {d2}");
    }
}

/// Planted defects of the LFM2 window: 200 and 201 are the LFM3 ones (no window, one position too long) in the shared attention code, 250 and 251 live in the loader.
#[test]
fn lfm2_sliding_window_planted_bugs_are_caught() {
    let _g = lock();
    let names = [(200, "no window", 3.0), (201, "window one position too long", 3.0), (250, "the window of an lfm2 file ignored by the loader", 3.0), (251, "sliding layers of an lfm2 file with another RoPE base", 2.0)];
    for (sp, seed) in [(SMALL, 7u64), (OTHER, 9)] {
        for (id, what, bar) in names {
            let (d1, _d2, scale, _) = engine_vs_ref_w(sp, seed, WINDOW, 14, id);
            eprintln!("lfm2 window defect {id} ({what}): diff {d1:.3e} (tol {:.1e})", tol(scale));
            assert!(d1 > bar * tol(scale), "the defect '{what}' was NOT detected on {} layers (diff {d1})", sp.kv.len());
        }
    }
}

/// Logits (bits) after `tk`, token by token and in one batch, of an lfm2 model whose header says `window` (0 = no key).
fn logits_w(sp: Spec, seed: u64, window: usize, tk: &[u32], tag: &str) -> (Vec<u32>, Vec<u32>) {
    let (m, _w, path) = load_w(sp, seed, window, 256, tag);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    m.forward_batch(&mut b, tk, 0, true);
    drop(m);
    let _ = std::fs::remove_file(&path);
    (a.logits.iter().map(|v| v.to_bits()).collect(), b.logits.iter().map(|v| v.to_bits()).collect())
}

/// A window longer than the prompt masks nothing, and the sliding layers of an lfm2 file use the GLOBAL RoPE table: the logits are the BITS
/// of the same file without the key. No tolerance is involved. Fails with `BURITI_PLANT_A24_LFMX=251` (another base for the sliding layers).
fn long_window_changes_nothing() -> bool {
    [(SMALL, 7u64), (OTHER, 9)].iter().all(|&(sp, seed)| {
        let tk = toks(14, seed as u32);
        logits_w(sp, seed, 0, &tk, "w-long-none") == logits_w(sp, seed, 64, &tk, "w-long")
    })
}

#[test]
fn lfm2_a_window_longer_than_the_prompt_gives_the_bits_of_no_window() {
    let _g = lock();
    assert!(long_window_changes_nothing(), "a window that masks nothing changed the logits");
    PLANT.store(251, Relaxed);
    let same = long_window_changes_nothing();
    PLANT.store(0, Relaxed);
    assert!(!same, "another RoPE base on the sliding layers was NOT detected");
}

/// Attention in every layer, no convolution: nothing but the KV cache carries the past.
const ALL_ATTN: Spec = Spec { n_embd: 64, n_head: 4, n_kv: 2, n_ff: 96, l_cache: 3, kv: &[2, 2] };

/// With a window of one and no recurrent layer, every layer sees only the token itself: two prompts with different histories and the same
/// last token (at the same position) give the same BITS. Fails with `BURITI_PLANT_A21_LFM3=201` (one position too many) and `=200`.
fn window_of_one_forgets_the_past() -> bool {
    let (mut a, mut b) = (toks(8, 1), toks(8, 2));
    a[7] = 42;
    b[7] = 42;
    assert_ne!(a[..7], b[..7], "setup: the histories must differ");
    logits_w(ALL_ATTN, 5, 1, &a, "w-one-a") == logits_w(ALL_ATTN, 5, 1, &b, "w-one-b")
}

#[test]
fn lfm2_a_window_of_one_sees_only_the_token_itself() {
    let _g = lock();
    assert!(window_of_one_forgets_the_past(), "a window of one still reads earlier positions");
    for id in [200u32, 201] {
        PLANT.store(id, Relaxed);
        let same = window_of_one_forgets_the_past();
        PLANT.store(0, Relaxed);
        assert!(!same, "plant {id} (the window reads earlier positions) was NOT detected");
    }
}

/// An lfm2 file WITHOUT the key still is the old model: the window code must not touch it (the whole of `lfm2_matches_naive_f64_reference` says so; here the loader view).
#[test]
fn lfm2_window_key_sets_the_sliding_layers_only_when_present() {
    let _g = lock();
    let (m, _w, p1) = load_w(SMALL, 3, 0, 256, "w-none");
    let q = m.q35.as_ref().unwrap();
    assert!(q.n_swa == 0 && q.inv_freq_swa.is_empty() && !q.ring_on(4096) && q.ring_window(4096) == 0);
    assert!(q.layers.iter().all(|l| match &l.mixer { Mixer::Attn(a) => !a.swa, _ => true }));
    drop(m);
    let (m, _w, p2) = load_w(SMALL, 3, WINDOW, 8, "w-some");
    let q = m.q35.as_ref().unwrap();
    assert_eq!((q.n_swa, q.chunk), (WINDOW, 8));
    let flags: Vec<(bool, bool)> = q.layers.iter().map(|l| match &l.mixer { Mixer::Attn(a) => (true, a.swa), _ => (false, false) }).collect();
    assert_eq!(flags, vec![(false, false), (false, false), (true, true), (false, false), (true, true)], "every attention layer slides, no convolution layer does");
    // the sliding layers use the GLOBAL table (llama.cpp `lfm2.cpp`: "the SWA layers use the global base and scale")
    assert_eq!(q.inv_freq_swa, q.inv_freq);
    assert!(!q.ring_on(14) && q.ring_on(15) && q.ring_cap(64) == WINDOW + 8 && q.ring_window(64) == WINDOW && q.ring_window(14) == 0);
    // the layers keep window + chunk rows when the session is longer than that, the whole context when not
    let s = m.new_session(64);
    let kvd = m.cfg.n_kv * m.cfg.head_dim;
    assert_eq!((s.k[2].len(), s.v[4].len(), s.g4_window), ((WINDOW + 8) * kvd, (WINDOW + 8) * kvd, WINDOW));
    let s = m.new_session(14);
    assert_eq!((s.k[2].len(), s.g4_window), (14 * kvd, 0));
    drop(m);
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);
}

/// The d1 decision models (a scorer over text and media, no text generation; llama.cpp `graph_decision`) are refused with a message that says so, for both
/// architectures (the key is `<arch>.decision.block_count`; `attention.causal = false` is refused too, see `lfm3_loader_refusals_and_memory_plan`).
fn decision_refusal_check() -> Result<(), String> {
    let w = make_weights(SMALL, 3);
    let p = tmp_path("d1");
    write_gguf(SMALL, &w, &p, &Opts { extra: vec![("decision.block_count", 2)], ..opts_of(SMALL) });
    let r = Model::load_with(&p, false);
    let _ = std::fs::remove_file(&p);
    match r {
        Ok(_) => Err("a decision head was loaded".into()),
        Err(e) if e.contains("decision") => Ok(()),
        Err(e) => Err(format!("refused with a message that does not name the decision head: {e}")),
    }
}

#[test]
fn lfm2_d1_decision_head_is_refused() {
    let _g = lock();
    decision_refusal_check().unwrap();
    // a block count of 0 is an ordinary file
    let w = make_weights(SMALL, 3);
    let p = tmp_path("d1-zero");
    write_gguf(SMALL, &w, &p, &Opts { extra: vec![("decision.block_count", 0)], ..opts_of(SMALL) });
    assert!(Model::load_with(&p, false).is_ok());
    let _ = std::fs::remove_file(&p);
    // the planted loader that accepts it is caught
    PLANT.store(256, Relaxed);
    let r = std::panic::catch_unwind(|| decision_refusal_check().unwrap());
    PLANT.store(0, Relaxed);
    assert!(r.is_err(), "a loader that accepts a decision head was NOT detected");
}

// ------------------------------------------------------------------ the sliding KV buffer on a REAL file (ignored; ROADMAP item 28 (b))

/// The buffer against the full cache on a real LFM3 file (or an LFM2 file with a window), on a prompt of about 1200 tokens (more than four times
/// window + chunk = 512, so several compactions happen) plus 8 greedy tokens: logits bit by bit after every 32-token piece, the recurrent state, the rows
/// still held. Both runs use ONE loaded model (the full cache = `chunk` as large as the context). Does not need llama.cpp; the absolute check against llama.cpp
/// is `tools/compare-logits.ps1 -Ring`.
/// `BURITI_TEST_MODEL=<LFM3-1.7B-*.gguf> cargo test --bin buriti lfm_real_ring -- --ignored --nocapture`
#[test]
#[ignore]
fn lfm_real_ring_equals_the_full_cache() {
    const CTX: usize = 2048;
    fn feed(m: &Model, ids: &[u32]) -> (Vec<Vec<f32>>, Session) {
        let mut s = m.new_session(CTX);
        let mut seen = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, true);
            seen.push(s.logits.clone());
            i = end;
        }
        (seen, s)
    }
    let _g = lock();
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL to an LFM3 GGUF file");
    let mut m = Model::load(std::path::Path::new(&path)).expect("load the model");
    let (n_swa, chunk) = {
        let q = m.q35.as_ref().expect("not a Liquid file");
        (q.n_swa, q.chunk)
    };
    assert!(n_swa > 0, "this file has no sliding window (LFM2.5 has none): use an LFM3 file");
    assert!(n_swa + chunk < CTX, "the buffer would be off at ctx {CTX}");
    let para = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets slowly behind the distant mountains.";
    let text = (1..=44).map(|i| format!("Paragraph {i}: {para}")).collect::<Vec<_>>().join(" ") + " In summary, the fox";
    let mut ids = m.tok.encode_plain(&text);
    if let Some(b) = m.tok.bos() {
        ids.insert(0, b);
    }
    assert!(ids.len() >= 1000 && ids.len() + 16 < CTX, "the prompt has {} tokens", ids.len());

    m.q35.as_mut().unwrap().chunk = CTX; // window + chunk >= ctx: no buffer
    let (full_seen, mut a) = feed(&m, &ids);
    assert_eq!(a.g4_window, 0);
    let mut full_next = Vec::new();
    let mut steps = Vec::new();
    let mut pos = ids.len();
    for _ in 0..8 {
        let next = a.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32;
        full_next.push(next);
        m.forward(&mut a, next, pos, true);
        steps.push(a.logits.clone());
        pos += 1;
    }

    m.q35.as_mut().unwrap().chunk = chunk; // the program's own buffer
    let (ring_seen, mut b) = feed(&m, &ids);
    assert_eq!(b.g4_window, n_swa);
    for (i, (x, y)) in full_seen.iter().zip(&ring_seen).enumerate() {
        assert!(bits_eq(x, y), "piece {i} (ends at token {}): the buffer differs from the full cache", ((i + 1) * 32).min(ids.len()));
    }
    let mut pos = ids.len();
    for (i, &t) in full_next.iter().enumerate() {
        m.forward(&mut b, t, pos, true);
        assert!(bits_eq(&steps[i], &b.logits), "generated token {i}: the buffer differs from the full cache");
        pos += 1;
    }
    assert!(b.g4_base() > 0, "the run never compacted");
    assert_eq!(a.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes(), "the recurrent state differs");
    rows_equal(&m, &a, &b, pos, n_swa, "real file");
    println!("RING OK: {} prompt tokens + 8, window {n_swa}, chunk {chunk}, first held position {}, KV bytes {} (full) and {} (buffer)", ids.len(), b.g4_base(), a.kv_bytes(), b.kv_bytes());
}

// ------------------------------------------------------------------ the sliding KV buffer

const RING_CTX: usize = 64;

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A model with the buffer: `chunk` rows beyond the window (the window is 4 for `S3` and 3 for `O3`).
fn load_ring3(sp: Spec3, seed: u64, chunk: usize, tag: &str) -> (Model, std::path::PathBuf) {
    let (mut m, _w, path) = load_model3(sp, seed, tag);
    m.q35.as_mut().unwrap().chunk = chunk;
    (m, path)
}

fn is_sliding(m: &Model, l: usize) -> bool {
    match &m.q35.as_ref().unwrap().layers[l].mixer {
        Mixer::Attn(a) => a.swa,
        _ => false,
    }
}

/// The rows still held by `b` are the rows of the full cache `a`, byte for byte (K and V); the global layers hold everything.
fn rows_equal(m: &Model, a: &Session, b: &Session, n_tokens: usize, window: usize, what: &str) {
    let (ka, va) = a.kv();
    let (kb, vb) = b.kv();
    let kvd = m.cfg.n_kv * m.cfg.head_dim;
    for l in 0..m.cfg.n_layer {
        if ka[l].is_empty() {
            assert!(kb[l].is_empty(), "{what}: layer {l} keeps a cache in one run only");
            continue;
        }
        let (base, first) = if is_sliding(m, l) { (b.g4_base(), n_tokens - window) } else { (0, 0) };
        for p in first..n_tokens {
            let (ra, rb) = (p * kvd..(p + 1) * kvd, (p - base) * kvd..(p - base + 1) * kvd);
            assert!(ka[l][ra.clone()] == kb[l][rb.clone()] && va[l][ra] == vb[l][rb], "{what}: layer {l} position {p}");
        }
    }
}

/// The buffer gives, at every step, the very bits the full cache gives (the attention reads the same rows, only the addressing moves), across several
/// compactions, the state bytes are the same, and it needs much less memory.
fn ring_vs_full_at_every_step(sp: Spec3, seed: u64) {
    let (full, p1) = load_ring3(sp, seed, RING_CTX, "ring-full"); // window + chunk >= ctx: no buffer
    let (ring, p2) = load_ring3(sp, seed, 8, "ring-on");
    let (mut a, mut b) = (full.new_session(RING_CTX), ring.new_session(RING_CTX));
    assert_eq!((a.g4_window, b.g4_window), (0, sp.n_swa));
    assert!(b.kv_bytes() < a.kv_bytes() * 3 / 4, "the buffer must save memory: {} / {}", b.kv_bytes(), a.kv_bytes());
    let tk = toks(50, seed as u32);
    for (i, &t) in tk.iter().enumerate() {
        full.forward(&mut a, t, i, true);
        ring.forward(&mut b, t, i, true);
        assert!(bits_eq(&a.logits, &b.logits), "position {i}: the sliding buffer differs from the full cache");
    }
    assert!(b.g4_base() > 0, "the test never compacted: the offset is not tested");
    assert_eq!(a.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes(), "the recurrent state differs");
    rows_equal(&full, &a, &b, tk.len(), sp.n_swa, "token by token");
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);
}

#[test]
fn lfm3_sliding_buffer_equals_the_full_cache_at_every_step() {
    let _g = lock();
    ring_vs_full_at_every_step(S3, 51);
    ring_vs_full_at_every_step(O3, 52);
}

/// Principle 1 with the buffer: a batch (cut inside into pieces of `chunk`) is bit-identical to token by token, and both hold the rows of the full cache.
fn ring_batch_check(sp: Spec3, seed: u64) {
    let (full, p1) = load_ring3(sp, seed, RING_CTX, "ring-bfull");
    let (ring, p2) = load_ring3(sp, seed, 8, "ring-bon");
    let tk = toks(47, seed as u32);
    let mut f = full.new_session(RING_CTX);
    full.forward_batch(&mut f, &tk, 0, true);
    let mut a = ring.new_session(RING_CTX);
    for (i, &t) in tk.iter().enumerate() {
        ring.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = ring.new_session(RING_CTX);
    let mut i = 0;
    for chunk in [20usize, 3, 24] {
        ring.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    assert!(bits_eq(&a.logits, &b.logits) && bits_eq(&f.logits, &b.logits), "logits differ");
    assert_eq!(a.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes(), "state differs between token by token and batch");
    assert_eq!(f.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes(), "state differs from the full-cache run");
    // (the two runs may end at different bases: the compactions follow the pieces; only the rows still held are compared)
    assert!(a.g4_base() > 0 && b.g4_base() > 0, "the test never compacted");
    rows_equal(&full, &f, &a, tk.len(), sp.n_swa, "token by token");
    rows_equal(&full, &f, &b, tk.len(), sp.n_swa, "batch");
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);
}

#[test]
fn lfm3_batch_equals_sequential_with_the_sliding_buffer() {
    let _g = lock();
    ring_batch_check(S3, 61);
    ring_batch_check(O3, 62);
}

/// The same for an LFM2 file with a window (every attention layer slides).
#[test]
fn lfm2_sliding_buffer_equals_the_full_cache_and_batch_equals_sequential() {
    let _g = lock();
    for (sp, seed) in [(SMALL, 41u64), (OTHER, 42)] {
        let (full, _w, p1) = load_w(sp, seed, 4, RING_CTX, "w-ring-full");
        let (ring, _w, p2) = load_w(sp, seed, 4, 8, "w-ring-on");
        let tk = toks(50, seed as u32);
        let mut f = full.new_session(RING_CTX);
        full.forward_batch(&mut f, &tk, 0, true);
        let mut a = ring.new_session(RING_CTX);
        for (i, &t) in tk.iter().enumerate() {
            ring.forward(&mut a, t, i, i == tk.len() - 1);
        }
        let mut b = ring.new_session(RING_CTX);
        let mut i = 0;
        for chunk in [17usize, 3, 30] {
            ring.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
            i += chunk;
        }
        assert!(bits_eq(&a.logits, &b.logits) && bits_eq(&f.logits, &b.logits), "lfm2 window: logits differ");
        assert_eq!(f.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes());
        assert!(b.g4_base() > 0);
        rows_equal(&full, &f, &b, tk.len(), 4, "lfm2 batch");
        rows_equal(&full, &f, &a, tk.len(), 4, "lfm2 token by token");
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }
}

/// A new sequence from position 0 on a session that was used (the buffer had moved on) equals a fresh session.
#[test]
fn lfm3_a_new_sequence_on_a_used_session_equals_a_fresh_one() {
    let _g = lock();
    let (ring, p) = load_ring3(S3, 81, 8, "ring-new");
    let mut used = ring.new_session(RING_CTX);
    ring.forward_batch(&mut used, &toks(50, 1), 0, true);
    assert!(used.g4_base() > 0);
    // `run` resets the recurrent state before a new conversation (`reusable_prefix`); a direct call needs the same
    used.rec.as_mut().unwrap().restart();
    let tk: Vec<u32> = toks(30, 2).iter().map(|t| t + 7).collect();
    ring.forward_batch(&mut used, &tk, 0, true);
    let mut fresh = ring.new_session(RING_CTX);
    ring.forward_batch(&mut fresh, &tk, 0, true);
    assert!(bits_eq(&used.logits, &fresh.logits), "a used session answers differently from a fresh one");
    assert_eq!(used.g4_base(), fresh.g4_base());
    let _ = std::fs::remove_file(&p);
}

/// The rewind rule: allowed while the sliding layers still hold the last `window - 1` positions before the cut; otherwise the answer is 0 and the buffer
/// starts over. After an allowed rewind (the state restored to a snapshot) the continuation equals a clean run on the full cache.
#[test]
fn lfm3_rewind_rule_and_continuation_after_a_cut() {
    let _g = lock();
    let (full, p1) = load_ring3(S3, 71, RING_CTX, "ring-cutfull");
    let (ring, p2) = load_ring3(S3, 71, 8, "ring-cut");
    let tk = toks(50, 9);
    let mut b = ring.new_session(RING_CTX);
    ring.forward_batch(&mut b, &tk, 0, true);
    let base = b.g4_base();
    assert!(base > 20, "base {base}");
    let mut early = ring.new_session(RING_CTX);
    ring.forward_batch(&mut early, &tk, 0, true);
    assert_eq!(early.g4_clamp_rewind(base - 1), 0);
    assert_eq!(early.g4_base(), 0);
    let mut edge = ring.new_session(RING_CTX);
    ring.forward_batch(&mut edge, &tk, 0, true);
    assert_eq!(edge.g4_clamp_rewind(base + S3.n_swa - 2), 0, "one before the boundary");
    let mut edge = ring.new_session(RING_CTX);
    ring.forward_batch(&mut edge, &tk, 0, true);
    assert_eq!(edge.g4_clamp_rewind(base + S3.n_swa - 1), base + S3.n_swa - 1, "the boundary");
    // continuation after an allowed cut: the state has to come back to the cut too, so snapshot it there (the state of a prefill of the first `cut` tokens)
    let cut = tk.len() - 2;
    assert!(cut >= base + S3.n_swa - 1);
    let mut snap = ring.new_session(RING_CTX);
    ring.forward_batch(&mut snap, &tk[..cut], 0, false);
    b.rec = snap.rec.take();
    assert_eq!(b.g4_clamp_rewind(cut), cut);
    let tail: Vec<u32> = (0..6).map(|i| 100 + i).collect();
    ring.forward_batch(&mut b, &tail, cut, true);
    let mut f = full.new_session(RING_CTX);
    let mut seq = tk[..cut].to_vec();
    seq.extend(&tail);
    full.forward_batch(&mut f, &seq, 0, true);
    assert!(bits_eq(&f.logits, &b.logits), "the continuation after a cut differs from a clean run");
    // a session without the buffer never refuses
    let mut plain = full.new_session(RING_CTX);
    assert_eq!(plain.g4_clamp_rewind(3), 3);
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);
}

/// Through `run` and `reusable_prefix`: a prompt edited far behind the buffer restarts from nothing (kept 0, the state starts over with it), a prompt edited
/// near the end reuses the state and the rows; both give the very bits of a fresh session (text, logits, state).
fn reuse_with_the_buffer_check() {
    let (m, p) = load_ring3(S3, 91, 8, "ring-reuse");
    let a = toks(50, 5);
    let run_case = |edit_at: usize| -> (usize, usize, bool) {
        let mut b = a.clone();
        b[edit_at] = (b[edit_at] + 7) % 250 + 1;
        let mut fresh = m.new_session(RING_CTX);
        fresh.rec.as_mut().unwrap().set_ring(1, 0);
        let want = go(&m, &mut fresh, &b, 3);
        let mut s = m.new_session(RING_CTX);
        s.rec.as_mut().unwrap().set_ring(8, 10);
        go(&m, &mut s, &a, 3);
        assert!(s.g4_base() > 20, "the buffer never compacted");
        let base = s.g4_base();
        let kept = reusable_prefix(&mut s, &b, false, None);
        // right after the refused rewind the recurrent state must already be at position 0 (planted 255 leaves it at the snapshot): `go` below calls
        // `reusable_prefix` again, whose `resume(0)` would zero the state by itself and hide the defect
        if kept == 0 {
            assert_eq!(s.rec.as_ref().unwrap().cur.len, 0, "the recurrent state was not restarted after the refused rewind");
        }
        let got = go(&m, &mut s, &b, 3);
        let same = got == want && s.logits == fresh.logits && s.rec.as_ref().unwrap().bytes() == fresh.rec.as_ref().unwrap().bytes() && s.tokens == fresh.tokens;
        (kept, base, same)
    };
    // far behind the buffer: a snapshot exists (stride 8) but the sliding layers no longer hold the positions before it
    let (kept, base, same) = run_case(20);
    assert!(base > 20, "base {base}");
    assert_eq!(kept, 0, "an edit behind the buffer must start from nothing");
    assert!(same, "restart after a refused rewind differs from a fresh session");
    // near the end: the checkpoint right before the last prompt token (position 49) is inside the buffer: the sliding layers (window 4) still hold the 3 positions before it
    let (kept, base, same) = run_case(49);
    assert!(base + 3 <= 49, "setup: the buffer must still hold the window before position 49 (base {base})");
    assert_eq!(kept, 49, "an edit at the end must reuse the state (kept {kept})");
    assert!(same, "reuse inside the buffer differs from a fresh session");
    drop(m);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn lfm3_reuse_with_the_sliding_buffer_equals_a_fresh_prefill() {
    let _g = lock();
    reuse_with_the_buffer_check();
}

/// Planted defects of the buffer: every one must break at least one of the checks above (a panic counts as detected).
#[test]
fn lfm3_sliding_buffer_planted_bugs_are_caught() {
    let _g = lock();
    let caught = |id: u32, f: &dyn Fn()| -> bool {
        PLANT.store(id, Relaxed);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        PLANT.store(0, Relaxed);
        r.is_err()
    };
    assert!(caught(254, &|| ring_vs_full_at_every_step(S3, 51)), "254: one row too few kept at a compaction was NOT detected");
    assert!(caught(253, &|| ring_batch_check(S3, 61)), "253: pieces longer than the free rows were NOT detected");
    assert!(caught(252, &|| {
        // a new sequence on a used session with the base not reset
        let (ring, p) = load_ring3(S3, 81, 8, "ring-new-bug");
        let mut used = ring.new_session(RING_CTX);
        ring.forward_batch(&mut used, &toks(50, 1), 0, true);
        used.rec.as_mut().unwrap().restart();
        let tk: Vec<u32> = toks(30, 2).iter().map(|t| t + 7).collect();
        ring.forward_batch(&mut used, &tk, 0, true);
        let mut fresh = ring.new_session(RING_CTX);
        ring.forward_batch(&mut fresh, &tk, 0, true);
        let _ = std::fs::remove_file(&p);
        assert!(bits_eq(&used.logits, &fresh.logits) && used.g4_base() == fresh.g4_base(), "differs");
    }), "252: a buffer start that is not reset was NOT detected");
    assert!(caught(255, &reuse_with_the_buffer_check), "255: a recurrent state that is not restarted after a refused rewind was NOT detected");
}

// ------------------------------------------------------------------ LFM2-MoE with a window

use super::super::lfm2moe_tests::{make_weights_moe, moe_opts};

/// The MoE variant shares the loader path: a window on its attention layers matches the f64 reference too (routed experts in the layers after the dense ones).
#[test]
fn lfm2moe_sliding_window_matches_naive_f64_reference() {
    let _g = lock();
    let (sp, n_dense) = (SMALL, 2usize);
    let w = make_weights_moe(sp, n_dense, 7);
    let path = tmp_path("moe-w");
    let mut o = moe_opts(sp, n_dense);
    o.extra.push(("attention.sliding_window", WINDOW as u32));
    write_gguf(sp, &w, &path, &o);
    let m = Model::load_with(&path, false).expect("load the synthetic LFM2-MoE GGUF with a window");
    assert_eq!(m.q35.as_ref().unwrap().n_swa, WINDOW);
    let tk = toks(14, 7);
    let want = ref_logits_w(sp, &w, &tk, WINDOW);
    let plain = ref_logits_w(sp, &w, &tk, 0);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    assert!(want.iter().zip(&plain).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max) > 3.0 * tol(scale), "the test model does not feel the window");
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [5usize, 4, 5] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    let diff = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    assert!(diff(&a.logits) < tol(scale), "token by token: {}", diff(&a.logits));
    assert!(diff(&b.logits) < tol(scale), "batch: {}", diff(&b.logits));
    drop(m);
    let _ = std::fs::remove_file(&path);
}

#[path = "lfm_spec_tests.rs"]
mod lfm_spec_tests;
