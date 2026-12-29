//! A model divided between GPU and CPU (`gpu_split.rs`, a68). Without a GPU: the CPU computes both halves and the result must be BIT for BIT the one of the
//! whole model, for every division of the synthetic models, with the prompt in pieces and the answer token by token. With a GPU and a real file (ignored
//! tests, `BURITI_TEST_MODEL`): divided against the whole model on the CPU, and a benchmark. The ignored tests open ONE device per process (D229): run each
//! alone, under the GPU lock.
//!
//! Planted bugs (`BURITI_PLANT_A68_GPUSPLIT=n`): 1 to 5 in `gpu/choose.rs` (its tests `a68_split_*`); 6, 7 and 8 are caught by
//! `a68_split_halves_equal_the_whole_model`; 9 and 10 by `a68_split_cpu_half_takes_memory_only_for_its_layers`; 11 by
//! `a68_split_refuses_what_a_half_cannot_run`; 12 and 13 by `a68_split_prompt_runs_in_order_and_stops`.
//!
//! Not covered without a GPU: the GPU half itself, the engine around it (`run`, `warm.rs`), speed.

use super::gpu_split::prefill_divided;
use super::lora_tests::prompt;
use super::stage_tests::{fx, NL};
use super::*;

const CTX: usize = 64;

fn synth(arch: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join(format!("{arch}.gguf"))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The prompt and three answer tokens on the whole model and on the two halves (both on the CPU); `cap` and `batch` are the batch sizes of the two halves.
fn check(what: &str, m: &Model, g: usize, cap: usize, batch: usize, overlap: bool) {
    let what = format!("{what}: {g} layers in the first half, batches of {cap} and {batch}, overlap {overlap}");
    let toks = prompt();
    let next = [40u32, 41, 42];
    let mut whole = m.new_session(CTX);
    m.forward_batch(&mut whole, &toks, 0, true);
    let mut want = vec![bits(&whole.logits)];
    for (i, &t) in next.iter().enumerate() {
        m.forward(&mut whole, t, toks.len() + i, true);
        want.push(bits(&whole.logits));
    }

    let head = std::sync::Mutex::new(m.new_session(CTX));
    let mut tail = m.new_session(CTX);
    tail.drop_kv_below(g);
    let done = prefill_divided(&toks, 0, cap, overlap, &|| false, &|t, p| Ok(m.forward_head_cpu(&mut head.lock().unwrap(), g, t, p)), &mut |_, p, h, last| m.forward_tail(&mut tail, g, &h, p, last, batch)).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(done, "{what}");
    let mut got = vec![bits(&tail.logits)];
    for (i, &t) in next.iter().enumerate() {
        let p = toks.len() + i;
        let h = m.forward_head_cpu(&mut head.lock().unwrap(), g, &[t], p);
        m.forward_tail(&mut tail, g, &h, p, true, 1).unwrap();
        got.push(bits(&tail.logits));
    }
    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!(a == b, "{what}: the logits of step {i} differ from the whole model");
    }
    for li in g..m.cfg.n_layer {
        assert!(whole.k[li] == tail.k[li] && whole.v[li] == tail.v[li], "{what}: the KV cache of layer {li} differs");
    }
}

#[test]
fn a68_split_halves_equal_the_whole_model() {
    for (arch, seed) in [("llama", 11u64), ("qwen2", 12), ("qwen3", 13)] {
        let f = fx(arch, seed);
        for g in 1..NL {
            // plain layers in the first half and repacked ones in the second, as the engine loads a divided model
            let m = Model::load_tail_with(&f.full, g, true).unwrap_or_else(|e| panic!("{arch}: {e}"));
            check(arch, &m, g, 8, 3, false);
            check(arch, &m, g, 8, 32, true);
        }
    }
    // sliding windows and extra norms (gemma3), fused matrices and a window (phi3), experts (olmoe, qwen3moe), other RoPE (mistral3)
    for arch in ["gemma3", "phi3", "mistral3", "olmoe", "qwen3moe"] {
        let m = Model::load_tail_with(&synth(arch), 1, true).unwrap_or_else(|e| panic!("{arch}: {e}"));
        m.split_support().unwrap_or_else(|e| panic!("{arch} must be divisible: {e}"));
        check(arch, &m, 1, 8, 3, false);
        check(arch, &m, 1, 7, 32, true);
    }
}

#[test]
fn a68_split_cpu_half_takes_memory_only_for_its_layers() {
    let f = fx("llama", 21);
    let whole = Model::load_with(&f.full, true).unwrap();
    let g = 3;
    let m = Model::load_tail_with(&f.full, g, true).unwrap();
    let copies = |m: &Model, li: usize| {
        let l = &m.layers[li];
        [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().filter(|t| t.rep.is_some()).count()
    };
    for li in 0..NL {
        assert_eq!(copies(&m, li), if li < g { 0 } else { copies(&whole, li) }, "repacked matrices of layer {li}");
    }
    let mut s = m.new_session(CTX);
    let all = s.kv_bytes();
    s.drop_kv_below(g);
    assert_eq!(s.kv_bytes(), all / NL * (NL - g), "the KV cache of the first {g} layers is on the GPU");
    let mut q = m.new_session_kv(CTX, true);
    let all = q.kv_bytes();
    q.drop_kv_below(g);
    assert!(all > 0 && q.kv_bytes() == all / NL * (NL - g), "the same with the 8-bit cache");
    let mut q = m.new_session_kind(CTX, crate::native::kvq4::KvKind::Q4 { rot: false });
    let all4 = q.kv_bytes();
    q.drop_kv_below(g);
    assert!(all4 > 0 && all4 * 34 == all * 18 && q.kv_bytes() == all4 / NL * (NL - g), "the same with the 4-bit cache");

    // what the choice counts: every matrix of a layer, the embedding apart
    let c = whole.layer_costs(CTX, 32);
    let l = &whole.layers[0];
    let one: usize = [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().map(|t| t.rows * t.row_bytes).sum();
    assert_eq!((c.layers.len(), c.layers[0], c.embedding), (NL, one as u64, (whole.embd.rows * whole.embd.row_bytes) as u64));
    assert_eq!(c.kv_per_layer, (2 * CTX * whole.cfg.n_kv * whole.cfg.head_dim * 2) as u64);
    // a mixture-of-experts layer counts all its experts
    let moe = Model::load_with(&synth("olmoe"), false).unwrap();
    let e = &moe.layers[0].moe.as_ref().unwrap().experts;
    let experts: usize = e.iter().map(|x| x.gate.rows * x.gate.row_bytes + x.up.rows * x.up.row_bytes + x.down.rows * x.down.row_bytes).sum();
    assert!(experts > 0 && moe.layer_costs(CTX, 32).layers[0] > experts as u64);
}

#[test]
fn a68_split_refuses_what_a_half_cannot_run() {
    for arch in ["gemma2", "gemma4", "granite", "lfm2", "lfm3", "qwen35", "deepseek2", "gpt-oss"] {
        let m = Model::load_with(&synth(arch), false).unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert!(m.split_support().is_err(), "{arch} must run whole");
    }
    // dense Granite passed `gpu_view` although the dense shaders have neither its attention scale nor its residual scale
    let g = Model::load_with(&synth("granite"), false).unwrap();
    assert!(g.cfg.att_scale > 0.0 || g.cfg.residual_scale != 1.0, "the fixture has the scales");
    assert!(g.gpu_view().is_err(), "the GPU would compute without the scales of Granite");

    let f = fx("llama", 31);
    let m = Model::load_with(&f.full, false).unwrap();
    let ne = m.cfg.n_embd;
    let mut s = m.new_session(CTX);
    let ok = vec![0.1f32; ne * 2];
    assert!(m.forward_tail(&mut s, 0, &ok, 0, false, 8).is_err(), "no first half");
    assert!(m.forward_tail(&mut s, NL, &ok, 0, false, 8).is_err(), "no second half");
    assert!(m.forward_tail(&mut s, 2, &ok[..ne + 1], 0, false, 8).is_err(), "not a whole number of vectors");
    assert!(m.forward_tail(&mut s, 2, &[], 0, false, 8).is_err());
    assert!(m.forward_tail(&mut s, 2, &ok, CTX - 1, false, 8).is_err(), "past the context");
    let mut bad = ok.clone();
    bad[ne] = f32::NAN;
    assert!(m.forward_tail(&mut s, 2, &bad, 0, false, 8).is_err(), "a broken GPU result is an error, not an answer");
    s.drop_kv_below(4);
    assert!(gpu_split::plant(10) || m.forward_tail(&mut s, 2, &ok, 0, false, 8).is_err(), "a session made for another division");
}

#[test]
fn a68_split_prompt_runs_in_order_and_stops() {
    let toks: Vec<u32> = (100..123).collect();
    for overlap in [false, true] {
        // every batch once, in order, at its own position, only the last one marked; the hidden vectors belong to the batch
        let mut seen = Vec::new();
        let head = |t: &[u32], p: usize| -> Result<Vec<f32>, String> { Ok(vec![p as f32, t[0] as f32]) };
        let r = prefill_divided(&toks, 3, 5, overlap, &|| false, &head, &mut |t, p, h, last| {
            seen.push((p, t.to_vec(), h, last));
            Ok(())
        });
        assert_eq!(r, Ok(true));
        let want: Vec<(usize, Vec<u32>, Vec<f32>, bool)> = [3usize, 8, 13, 18].iter().map(|&p| (p, toks[p..p + 5].to_vec(), vec![p as f32, toks[p] as f32], p == 18)).collect();
        assert_eq!(seen, want, "overlap {overlap}");

        // the client leaves after two batches: the CPU half does no more, and the GPU thread ends (the scope would not return otherwise)
        let count = std::cell::Cell::new(0);
        let r = prefill_divided(&toks, 0, 5, overlap, &|| count.get() == 2, &head, &mut |_, _, _, _| {
            count.set(count.get() + 1);
            Ok(())
        });
        assert_eq!((r, count.get()), (Ok(false), 2), "overlap {overlap}");

        // an error of either half comes back, and what was done before it was counted
        let failing = |_: &[u32], p: usize| -> Result<Vec<f32>, String> { if p >= 10 { Err("lost".to_string()) } else { Ok(vec![0.0]) } };
        let mut n = 0;
        let r = prefill_divided(&toks, 0, 5, overlap, &|| false, &failing, &mut |t, _, _, _| {
            n += t.len();
            Ok(())
        });
        assert!(gpu_split::plant(13) || (r == Err("lost".to_string()) && n == 10), "overlap {overlap}: {r:?} after {n}");
        assert_eq!(prefill_divided(&toks, 0, 5, overlap, &|| false, &head, &mut |_, _, _, _| Err("cpu".into())), Err("cpu".to_string()));
    }
    // nothing left to do
    assert_eq!(prefill_divided(&toks, toks.len(), 5, true, &|| false, &|_, _| Err("not called".into()), &mut |_, _, _, _| Err("not called".into())), Ok(true));
}

// ------------------------------------------------------------------------------------------------ with a GPU and a real file (ignored)

#[cfg(feature = "gpu")]
mod gpu {
    use super::super::super::{gpu_run, prefill_batch};
    use super::super::*;
    use crate::gpu::device::GpuDevice;
    use crate::gpu::model::GpuModel;
    use crate::gpu::select::AdapterSelector;
    use std::sync::Arc;
    use std::time::Instant;

    fn device() -> Arc<GpuDevice> {
        let sel = std::env::var("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best);
        let dev = GpuDevice::shared(&sel).expect("a GPU");
        std::mem::forget(dev.clone()); // the device stays open until the process ends: closing and opening one hangs the driver (D229)
        dev
    }

    fn path() -> std::path::PathBuf {
        std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL to a .gguf file").into()
    }

    fn num(k: &str, d: usize) -> usize {
        std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()
    }

    fn log_softmax(v: &[f32]) -> Vec<f64> {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = v.iter().map(|&x| (x as f64 - m).exp()).sum();
        v.iter().map(|&x| x as f64 - m - s.ln()).collect()
    }

    /// Mean and largest logprob difference over the 10 most likely tokens of `a`.
    fn top10(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (la, lb) = (log_softmax(a), log_softmax(b));
        let mut order: Vec<usize> = (0..a.len()).collect();
        order.sort_by(|&i, &j| a[j].total_cmp(&a[i]));
        let d: Vec<f64> = order[..10].iter().map(|&i| (la[i] - lb[i]).abs()).collect();
        (d.iter().sum::<f64>() / 10.0, d.iter().cloned().fold(0.0, f64::max))
    }

    fn text_ids(m: &Model, n: usize) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        while ids.len() < n {
            ids.extend(m.tok.encode_plain("The quick brown fox jumps over the lazy dog, and then the cat sat on the warm mat by the window. "));
        }
        ids.truncate(n);
        ids
    }

    /// Divided (1 layer, half, all but one on the GPU) against the whole model on the CPU: the prompt in batches, 16 greedy tokens, and a second prompt that
    /// reuses the first part of the cache. The fair reference is `BURITI_FLOAT_ACT=1`, as in `gpu_matches_cpu_engine`: the bounds are the ones of that test.
    #[test]
    #[ignore = "needs a real GPU and BURITI_TEST_MODEL=<model.gguf>; BURITI_FLOAT_ACT=1 for the fair reference; run alone, under the GPU lock"]
    fn a68_gpu_split_matches_cpu_engine() {
        let float_act = std::env::var("BURITI_FLOAT_ACT").is_ok();
        let model = Model::load_with(&path(), false).expect("the model must load on the CPU engine");
        model.split_support().expect("this model must be divisible");
        let (n, ctx) = (model.cfg.n_layer, 256);
        let mut ids = text_ids(&model, 100);
        ids.extend(model.tok.encode_plain("The capital of France is"));
        let dev = device();

        let greedy = |first: &[f32], step: &mut dyn FnMut(u32, usize) -> Vec<f32>| {
            let (mut out, mut next) = (Vec::new(), argmax(first) as u32);
            for k in 0..16 {
                out.push(next);
                next = argmax(&step(next, ids.len() + k)) as u32;
            }
            out
        };
        let mut s = model.new_session(ctx);
        model.forward_batch(&mut s, &ids, 0, true);
        let cpu = s.logits.clone();
        let cpu_ids = greedy(&cpu, &mut |t, p| {
            model.forward(&mut s, t, p, true);
            s.logits.clone()
        });

        let mut layers = vec![1, n / 2, n - 1];
        layers.retain(|&g| g >= 1);
        layers.dedup();
        let mut failed = Vec::new();
        for g in layers {
            let mut gm = GpuModel::load_layers(dev.clone(), &model, ctx, Some(g)).expect("the first layers must load on the GPU");
            gm.enable_prefill(64).expect("prefill must build");
            assert_eq!(gm.split_at(), Some(g));
            assert!(gm.forward(ids[0], 0).is_err() && gm.prefill(&ids, 0).is_err(), "a divided model has no logits of its own");
            let mut t = model.new_session(ctx);
            t.drop_kv_below(g);
            let mut i = 0;
            while i < ids.len() {
                i = gpu_run::prefill(&model, &gm, &mut t, &ids, i, true, &|| false).expect("prompt");
            }
            assert_eq!(t.tokens, ids, "every token of the prompt is counted once");
            let first = t.logits.clone();
            let (mean, max) = top10(&cpu, &first);
            let split_ids = greedy(&first, &mut |tok, p| {
                gpu_run::decode(&model, &gm, &mut t, tok, p).expect("decode");
                t.logits.clone()
            });
            let same = cpu_ids.iter().zip(&split_ids).take_while(|(a, b)| a == b).count();
            // the next request keeps the first 40 tokens of the cache of both halves
            t.tokens.truncate(40);
            let mut i = 40;
            while i < ids.len() {
                i = gpu_run::prefill(&model, &gm, &mut t, &ids, i, true, &|| false).expect("reused prompt");
            }
            let (reused, _) = top10(&first, &t.logits);
            println!("SPLIT {g} of {n} layers: {:.1} MiB of weights and {:.1} MiB of KV on the GPU; top-1 CPU {} divided {}; top-10 logprob diff mean {mean:.5} max {max:.5}; greedy {same} of 16 the same; after reuse {reused:.5}", gm.weight_bytes as f64 / 1048576.0, gm.kv_bytes as f64 / 1048576.0, argmax(&cpu), argmax(&first));
            let ok = argmax(&cpu) == argmax(&first) && argmax(&first) == argmax(&t.logits) && reused < 0.005 && (!float_act || (mean < 0.01 && same == 16));
            if !ok {
                failed.push(g);
            }
        }
        assert!(failed.is_empty(), "divided after {failed:?} layers does not match the CPU engine");
    }

    /// Prefill and generation speed with 0, 1/4, 1/2, 3/4 and all the layers on the GPU, in the conditions of the engine (the CPU half repacked). Prints one
    /// `SPLITBENCH` line per division. `BURITI_TEST_PROMPT` (512), `BURITI_TEST_TOKENS` (64), `BURITI_TEST_REST` (seconds between two divisions, 10).
    #[test]
    #[ignore = "benchmark: needs a real GPU and BURITI_TEST_MODEL=<model.gguf>; run alone, under the GPU lock, on a quiet machine"]
    fn a68_gpu_split_bench() {
        let (plen, ntok, rest) = (num("BURITI_TEST_PROMPT", 512), num("BURITI_TEST_TOKENS", 64), num("BURITI_TEST_REST", 10));
        let ctx = plen + ntok + 16;
        let probe = Model::load_with(&path(), false).expect("the model must load on the CPU engine");
        let n = probe.cfg.n_layer;
        let ids = text_ids(&probe, plen);
        drop(probe);
        let dev = device();
        let mut layers = vec![0, n / 4, n / 2, 3 * n / 4, n];
        layers.dedup();
        for g in layers {
            std::thread::sleep(std::time::Duration::from_secs(rest as u64));
            // the GPU half is read from a plain load, like the engine does; the CPU half is then loaded with its layers repacked
            let plain = Model::load_with(&path(), false).unwrap();
            let gm = match g {
                0 => None,
                _ if g == n => Some(GpuModel::load(dev.clone(), &plain, ctx)),
                _ => Some(GpuModel::load_layers(dev.clone(), &plain, ctx, Some(g))),
            };
            let gm = match gm.map(|r| r.and_then(|mut m| m.enable_prefill(64.min(ctx)).map(|_| m))) {
                Some(Err(e)) => {
                    println!("SPLITBENCH layers={g}/{n} not run: {e}");
                    continue;
                }
                Some(Ok(m)) => Some(m),
                None => None,
            };
            let model = if g == 0 {
                drop(plain);
                Model::load(&path()).unwrap()
            } else if g == n {
                plain
            } else {
                drop(plain);
                Model::load_tail(&path(), g).unwrap()
            };
            let mut s = model.new_session(ctx);
            if g < n {
                s.drop_kv_below(g);
            }
            let fill = |s: &mut Session, ids: &[u32]| {
                s.tokens.clear();
                let mut i = 0;
                while i < ids.len() {
                    i = match &gm {
                        Some(gm) => gpu_run::prefill(&model, gm, s, ids, i, true, &|| false).unwrap(),
                        None => {
                            let end = (i + prefill_batch()).min(ids.len());
                            model.forward_batch(s, &ids[i..end], i, end == ids.len());
                            end
                        }
                    };
                }
            };
            let step = |s: &mut Session, t: u32, p: usize| match &gm {
                Some(gm) => gpu_run::decode(&model, gm, s, t, p).unwrap(),
                None => model.forward(s, t, p, true),
            };
            fill(&mut s, &ids[..64.min(plen)]); // warm-up: pipelines, prepared steps, the pages of the file
            for k in 0..4 {
                step(&mut s, ids[k], 64.min(plen) + k);
            }
            let t0 = Instant::now();
            fill(&mut s, &ids);
            let pp = plen as f64 / t0.elapsed().as_secs_f64();
            let mut next = argmax(&s.logits) as u32;
            let t1 = Instant::now();
            for k in 0..ntok {
                step(&mut s, next, plen + k);
                next = argmax(&s.logits) as u32;
            }
            let tg = ntok as f64 / t1.elapsed().as_secs_f64();
            println!("SPLITBENCH layers={g}/{n} pp{plen}={pp:.2} tg{ntok}={tg:.2} gpu_mib={:.0}", gm.as_ref().map_or(0.0, |m| (m.weight_bytes + m.kv_bytes) as f64 / 1048576.0));
        }
    }
}
