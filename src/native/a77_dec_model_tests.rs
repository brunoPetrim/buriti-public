//! Round a77 (`a77_dec.rs`): the decode candidates that live in `Model::forward` and in the attention kernel give the SAME BITS as the
//! routes they replace: logits and every KV element. Both routes run in this process through `a77_dec::with_switches` (the environment
//! switches are read once per process). Synthetic models. Planted bugs (`BURITI_PLANT_A77_DEC`): 1 the rotary table uses the position
//! of the previous token, 2 the local plan uses the global frequencies (both caught by `a77_dec_rope_once_equals_the_per_head_route`),
//! 3 the parallel attention writes KV head g into the slice of head g + 1 (`a77_dec_parallel_kv_heads_equal_the_serial_loop`).

use super::golden_tests::{write_model, Gt};
use super::gpu_moe_kit::tmp_path;
use super::lora_tests::base_weights;
use super::{Model, Session};
use crate::native::a77_dec::{with_switches, Switches, PAR_LAYERS, ROPE_TABLES, TILED_CALLS};
use crate::native::f16::f32_to_f16;
use crate::native::vmath::{attend_group_capped, block_supported};

const CTX: usize = 96;
const N: usize = 41;

fn model(arch: &str, ty: Gt, repack: bool) -> Model {
    let path = tmp_path("a77dec");
    write_model(&base_weights(arch, 0x5eed_0077), ty, false, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

fn prompt(m: &Model) -> Vec<u32> {
    let span = 250u32.min(m.cfg.n_vocab as u32 - 5);
    (0..N as u32).map(|i| 4 + (i * 37 + 11 + (i * i) % 13) % span).collect()
}

/// Logits and every KV element of the first `N` positions.
fn result(m: &Model, s: &Session) -> (Vec<u32>, Vec<u16>) {
    let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
    let (k, v) = s.kv();
    let mut kv = Vec::new();
    for l in 0..k.len() {
        kv.extend_from_slice(&k[l][..N * kv_dim]);
        kv.extend_from_slice(&v[l][..N * kv_dim]);
    }
    (s.logits.iter().map(|x| x.to_bits()).collect(), kv)
}

/// The prompt token by token under the switches `sw`; also the rotary tables built and the layers whose KV heads ran in parallel.
fn token_by_token(m: &Model, sw: Switches) -> ((Vec<u32>, Vec<u16>), usize, usize) {
    with_switches(sw, || {
        ROPE_TABLES.with(|c| c.set(0));
        PAR_LAYERS.with(|c| c.set(0));
        let toks = prompt(m);
        let mut s = m.new_session(CTX);
        for (i, &t) in toks.iter().enumerate() {
            m.forward(&mut s, t, i, i + 1 == N);
        }
        (result(m, &s), ROPE_TABLES.with(|c| c.get()), PAR_LAYERS.with(|c| c.get()))
    })
}

fn batch(m: &Model) -> (Vec<u32>, Vec<u16>) {
    let toks = prompt(m);
    let mut s = m.new_session(CTX);
    let mut at = 0;
    for (i, len) in [23usize, 18].into_iter().enumerate() {
        m.forward_batch(&mut s, &toks[at..at + len], at, i == 1);
        at += len;
    }
    result(m, &s)
}

/// (name, model, rotary plans a token builds)
fn rope_cases() -> Vec<(String, Model, usize)> {
    let mut v = Vec::new();
    // dense, adjacent pairs (Llama) and split pairs (Qwen2)
    v.push(("llama Q8_0 repacked".to_string(), model("llama", Gt::Q8_0, true), 1));
    v.push(("qwen2 F32".to_string(), model("qwen2", Gt::F32, false), 1));
    // a magnitude that is not 1 (YaRN): the table holds sin * m and cos * m
    let mut m = model("llama", Gt::Q8_0, true);
    m.cfg.rope_mscale = 1.25;
    v.push(("llama, magnitude 1.25".to_string(), m, 1));
    // a global and a local plan (Gemma 3, Mellum): the second layer rotates with other frequencies and its own magnitude
    for arch in ["llama", "qwen2"] {
        let mut m = model(arch, Gt::Q8_0, false);
        m.inv_freq_local = m.inv_freq.iter().map(|f| f * 0.37 + 0.003).collect();
        m.cfg.rope_mscale = 1.5;
        m.layers[1].local = true;
        v.push((format!("{arch}, layer 1 local"), m, 2));
    }
    // a layer without rotation (SmolLM3 skips every fourth layer)
    let mut m = model("llama", Gt::Q4_0, true);
    m.layers[0].nope = true;
    v.push(("llama, layer 0 without RoPE".to_string(), m, 1));
    let mut m = model("qwen2", Gt::F32, false);
    m.layers.iter_mut().for_each(|l| l.nope = true);
    v.push(("qwen2, no layer rotates".to_string(), m, 0));
    v
}

/// The table route of `forward` (the default) against the per-head route (`BURITI_ROPE_PER_HEAD=1`) and against the batch pass.
#[test]
fn a77_dec_rope_once_equals_the_per_head_route() {
    let mut failures = Vec::new();
    for (name, m, plans) in rope_cases() {
        let (new, tables, _) = token_by_token(&m, Switches::DEFAULT);
        let (old, old_tables, _) = token_by_token(&m, Switches { rope_per_head: true, ..Switches::DEFAULT });
        let bat = batch(&m);
        if new.0 != old.0 {
            failures.push(format!("{name}: the logits of the table route differ from the per-head route"));
        }
        if new.1 != old.1 {
            failures.push(format!("{name}: the KV of the table route differs from the per-head route"));
        }
        if new.0 != bat.0 || new.1 != bat.1 {
            failures.push(format!("{name}: the table route differs from the batch pass (logits {}, KV {})", new.0 == bat.0, new.1 == bat.1));
        }
        // the routes under test really ran: one table per plan and token, none on the old route
        if tables != plans * N || old_tables != 0 {
            failures.push(format!("{name}: {tables} tables on the new route (expected {}), {old_tables} on the old one (expected 0)", plans * N));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Two layers that carry EQUAL copies of their frequencies (Spark-X2.5 clones them per layer) share one table, and a plan with another
/// magnitude or another frequency gets its own; every pair is the one `rope` computes.
#[test]
fn a77_dec_rope_once_shares_equal_plans_and_matches_rope() {
    use crate::native::a77_dec::RopeOnce;
    let inv: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 16.0)).collect();
    let copy = inv.clone();
    let other: Vec<f32> = inv.iter().map(|f| f * 0.5).collect();
    ROPE_TABLES.with(|c| c.set(0));
    for pos in [0usize, 1, 2, 77, 4095] {
        let mut once = RopeOnce::new();
        let before = ROPE_TABLES.with(|c| c.get());
        for (freqs, ms) in [(&inv, 1.0f32), (&copy, 1.0), (&other, 1.0), (&inv, 1.25), (&inv, 1.0), (&other, 1.0)] {
            let cs = once.get(pos, freqs, ms).to_vec();
            assert_eq!(cs.len(), freqs.len());
            // the head `rope` rotates with these frequencies equals the head `rope_cs` rotates with the table, adjacent and split pairs
            for norm in [false, true] {
                let head: Vec<f32> = (0..32).map(|i| ((i * 7 + 3) % 11) as f32 * 0.25 - 1.0).collect();
                let (mut a, mut b) = (head.clone(), head.clone());
                super::rope(&mut a, pos, freqs, norm, ms);
                super::rope_cs(&mut b, &cs, norm);
                assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "pos {pos} ms {ms} norm {norm}");
            }
        }
        assert_eq!(ROPE_TABLES.with(|c| c.get()) - before, 3, "pos {pos}: (inv, 1), (other, 1) and (inv, 1.25)");
    }
}

/// The KV heads of a layer as parallel tasks against the serial loop: full layers, sliding windows and soft capping; and the default
/// threshold keeps a short context serial.
#[test]
fn a77_dec_parallel_kv_heads_equal_the_serial_loop() {
    let mut failures = Vec::new();
    let serial = Switches { attn_serial: true, ..Switches::DEFAULT };
    let forced = Switches { attn_par_min: 0, ..Switches::DEFAULT };
    for (window, cap) in [(0usize, 0.0f32), (5, 0.0), (1, 0.0), (0, 3.0), (11, 3.0)] {
        for (arch, ty, repack) in [("llama", Gt::Q8_0, true), ("qwen2", Gt::F32, false)] {
            let mut m = model(arch, ty, repack);
            m.cfg.window = window;
            m.cfg.att_softcap = cap;
            if window > 0 {
                m.layers.iter_mut().for_each(|l| l.swa = true);
            }
            assert!(m.cfg.n_kv > 1, "the synthetic model must have several KV heads");
            let name = format!("{arch} window {window} cap {cap}");
            let (want, _, ser_layers) = token_by_token(&m, serial);
            let (got, _, par_layers) = token_by_token(&m, forced);
            let (dflt, _, dflt_layers) = token_by_token(&m, Switches::DEFAULT);
            if got.0 != want.0 {
                failures.push(format!("{name}: the logits of the parallel heads differ from the serial loop"));
            }
            if got.1 != want.1 {
                failures.push(format!("{name}: the KV of the parallel heads differs from the serial loop"));
            }
            if dflt != want {
                failures.push(format!("{name}: the default route differs from the serial loop"));
            }
            let layers = m.layers.len();
            if par_layers != N * layers || ser_layers != 0 || dflt_layers != 0 {
                failures.push(format!("{name}: layers on the parallel route: forced {par_layers} (expected {}), serial switch {ser_layers} (expected 0), default on a short context {dflt_layers} (expected 0)", N * layers));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The rule of the threshold: serial below it, parallel from it on, never with the serial switch, never on one thread unless forced.
#[test]
fn a77_dec_parallel_heads_threshold_rule() {
    use crate::native::a77_dec::{decode_heads_parallel, DECODE_PAR_MIN_WORK};
    with_switches(Switches::DEFAULT, || {
        assert!(!decode_heads_parallel(1, 2048, 4));
        assert!(!decode_heads_parallel(DECODE_PAR_MIN_WORK / 2048 - 1, 2048, 4));
        assert!(decode_heads_parallel(DECODE_PAR_MIN_WORK / 2048, 2048, 4));
        assert!(decode_heads_parallel(100_000, 2048, 2));
        assert!(!decode_heads_parallel(100_000, 2048, 1), "one thread: nothing to share the heads with");
        assert!(decode_heads_parallel(usize::MAX, 2048, 2), "no overflow");
    });
    with_switches(Switches { attn_serial: true, ..Switches::DEFAULT }, || assert!(!decode_heads_parallel(100_000, 2048, 8)));
    with_switches(Switches { attn_serial: true, attn_par_min: 0, ..Switches::DEFAULT }, || assert!(!decode_heads_parallel(100_000, 2048, 8)));
    with_switches(Switches { attn_par_min: 0, ..Switches::DEFAULT }, || assert!(decode_heads_parallel(1, 64, 1)));
    with_switches(Switches { attn_par_min: 4096, ..Switches::DEFAULT }, || {
        assert!(!decode_heads_parallel(63, 64, 2));
        assert!(decode_heads_parallel(64, 64, 2));
    });
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

/// `BURITI_ATTN_DECODE_TILED=1`: the one-token attention through the tiled kernel gives the bits of the old one-token kernel (scores
/// after the softmax and outputs), for head sizes with and without a tail vector, several groups, contexts of one and of many tiles,
/// a window that starts inside the cache and soft capping.
#[test]
fn a77_dec_tiled_one_token_attention_equals_the_old_kernel() {
    #[cfg(target_arch = "x86_64")]
    let wide = crate::native::x512::level().is_some();
    #[cfg(not(target_arch = "x86_64"))]
    let wide = false;
    let tiled = Switches { attn_tiled: true, ..Switches::DEFAULT };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut s = 77u64;
    let mut checked = 0;
    for hd in [8usize, 16, 24, 32, 40, 64, 128, 256, 512] {
        for group in [1usize, 2, 3, 7] {
            for pos in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 517, 1030] {
                // the longest contexts only for some shapes (the point is several tiles: 512 positions for hd 8, 8 for hd 512)
                if pos > 130 && !(group == 2 || hd == 8) {
                    continue;
                }
                let n_kv = 3usize;
                let kv_dim = n_kv * hd;
                let np = pos + 1;
                let kc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s) * 2.0)).collect();
                let vc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
                let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
                let scale = 1.0 / (hd as f32).sqrt();
                for (g, cap, t0) in [(0usize, 0.0f32, 0usize), (2, 0.0, 0), (1, 3.0, 0), (2, 0.0, pos / 3)] {
                    let rel = pos - t0;
                    let run = |sw: Switches| {
                        with_switches(sw, || {
                            TILED_CALLS.with(|c| c.set(0));
                            let mut sc = vec![5f32; group * (rel + 1)]; // stale values must never be read
                            let mut out = vec![9f32; group * hd];
                            attend_group_capped(&q, &kc[t0 * kv_dim..], &vc[t0 * kv_dim..], rel, g, group, hd, kv_dim, scale, cap, &mut sc, &mut out);
                            (bits(&sc), bits(&out), TILED_CALLS.with(|c| c.get()))
                        })
                    };
                    let (want_sc, want_out, old_calls) = run(Switches::DEFAULT);
                    let (got_sc, got_out, new_calls) = run(tiled);
                    assert_eq!(got_out, want_out, "outputs: hd={hd} group={group} pos={pos} g={g} cap={cap} t0={t0}");
                    assert_eq!(got_sc, want_sc, "scores: hd={hd} group={group} pos={pos} g={g} cap={cap} t0={t0}");
                    // the route under test really ran (AVX2 without the 512-bit loops, which already go through the tiled kernel)
                    let expect = usize::from(block_supported(hd) && !wide);
                    assert_eq!((old_calls, new_calls), (0, expect), "route: hd={hd} group={group} pos={pos}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 2000, "{checked}");
}

/// The whole one-token pass with the tiled attention: logits and KV of the old kernel.
#[test]
fn a77_dec_tiled_attention_in_the_forward_pass() {
    for (arch, ty, repack) in [("llama", Gt::Q8_0, true), ("qwen2", Gt::F32, false)] {
        let m = model(arch, ty, repack);
        let (want, _, _) = token_by_token(&m, Switches::DEFAULT);
        let (got, _, _) = token_by_token(&m, Switches { attn_tiled: true, ..Switches::DEFAULT });
        assert!(got == want, "{arch}: the tiled one-token attention changed the logits or the KV");
        // every candidate together, against every old route together
        let all_old = Switches { rope_per_head: true, attn_serial: true, sample_old: true, ..Switches::DEFAULT };
        let all_new = Switches { attn_tiled: true, attn_par_min: 0, ..Switches::DEFAULT };
        let (old, _, _) = token_by_token(&m, all_old);
        let (new, _, _) = token_by_token(&m, all_new);
        assert!(new == old && new == want, "{arch}: the candidates together changed the logits or the KV");
    }
}

/// a77 DIAG: the one-token product of the output head is counted apart (and only it).
#[test]
fn a77_dec_output_head_has_its_own_counter() {
    use std::sync::atomic::Ordering::Relaxed;
    let m = model("llama", Gt::Q8_0, true);
    let toks = prompt(&m);
    let mut s = m.new_session(CTX);
    // other tests of this process add to the same counters: only "it grew by at least the head" can be asked
    let before = super::HEAD_BYTES.load(Relaxed);
    m.forward(&mut s, toks[0], 0, false);
    let no_logits = super::HEAD_BYTES.load(Relaxed);
    m.forward(&mut s, toks[1], 1, true);
    let with_logits = super::HEAD_BYTES.load(Relaxed);
    assert!(no_logits >= before);
    assert!(with_logits > no_logits, "a pass that computes the logits counts the output head");
    assert!(m.output.rows >= m.cfg.n_vocab);
}
