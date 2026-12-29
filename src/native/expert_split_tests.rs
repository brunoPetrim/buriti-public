//! The split of a mixture of experts by expert (`expert_split.rs`, ROADMAP item 153, round a71): the sum against the engine, bit for bit, and the ignored
//! measurement that decides whether the integration is worth writing. No model file: the measurement writes one with the sizes of OLMoE 1B-7B Q4_K_M
//! (read from the header of the real file: 2048 wide, experts of 1024, gate and up Q4_K, down Q6_K in half of the layers and Q4_K in the other half).

use super::super::expert_split::sum_in_order;
use super::gpu_moe_kit::{tmp_path, write_moe, Gt, MoeSpec, QkNorm};
use super::*;

/// Expert `e` for one token, as `moe_token_l` computes it (without adapters).
fn expert_out(m: &Model, moe: &Moe, e: usize, h: &[f32], ac_h: &mut ActCache) -> Vec<f32> {
    let x = m.moe_expert(&moe.experts[e]);
    let (mut gate, mut up, mut down) = (vec![0.0f32; m.cfg.n_ff], vec![0.0f32; m.cfg.n_ff], vec![0.0f32; m.cfg.n_embd]);
    m.matvec(&x.gate, h, &mut gate, ac_h);
    m.matvec(&x.up, h, &mut up, ac_h);
    silu_mul(&mut gate, &up);
    m.matvec(&x.down, &gate, &mut down, &mut ActCache::default());
    down
}

/// Plant `BURITI_PLANT_A71_EXPERT=3` (the sum in the opposite order) must fail here.
#[test]
fn a71_expert_sum_equals_the_engine_bit_for_bit() {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut seen = 0;
    // five experts per token: with two of them the order of the sum cannot show
    for (norm, down) in [(true, Gt::Q4_0), (false, Gt::Q8_0)] {
        let path = tmp_path("a71-expert");
        write_moe(&MoeSpec { nu: 5, ..MoeSpec::small(Gt::Q8_0, Gt::Q8_0, down, QkNorm::Off) }, &path);
        let mut m = Model::load_with(&path, true).unwrap();
        m.cfg.moe_norm = norm;
        for l in &m.layers {
            let Some(moe) = &l.moe else { continue };
            for seed in 0..8u64 {
                let h = crate::gpu::pack::gen_x(m.cfg.n_embd, 100 + seed);
                let mut want = vec![0.0f32; m.cfg.n_embd];
                m.moe_token(moe, &h, &mut want);
                let picks = moe_select(&moe_logits(&moe.gate_inp, &h), m.cfg.n_expert_used, m.cfg.moe_norm);
                // computed last to first, handed over in that order
                let mut ac = ActCache::default();
                let mut parts: Vec<(usize, Vec<f32>)> = Vec::new();
                for &(e, _) in picks.iter().rev() {
                    parts.push((e, expert_out(&m, moe, e, &h, &mut ac)));
                }
                let shuffled: Vec<(usize, f32)> = picks.iter().rev().copied().collect();
                let mut got = vec![f32::NAN; m.cfg.n_embd];
                sum_in_order(&shuffled, |e| parts.iter().find(|p| p.0 == e).map(|p| &p.1[..]), &mut got).unwrap();
                assert_eq!(bits(&got), bits(&want), "renormalised {norm}, input {seed}");
                seen += 1;
            }
        }
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
    assert!(seen == 32, "no layer with experts was compared");
}

#[cfg(feature = "gpu")]
mod measure {
    use super::super::super::expert_split::{best_share, break_even_trip, ExpertMs};
    use super::super::lora_tests::{bpe_vocab, vocab_size, write_gguf, Tn};
    use super::super::new_arch_tests::W;
    use super::*;
    use crate::gpu::device::{GpuBuffer, GpuDevice, Prepared, DEFAULT_TIMEOUT};
    use crate::gpu::matvec::{self, upload_matrix, GpuMatrix, MvKernel};
    use crate::gpu::select::AdapterSelector;
    use crate::gpu::{fast, ops, pack};
    use std::time::Instant;

    const H: usize = 2048;
    const FF: usize = 1024;
    const LAYERS: usize = 2;
    const EXPERTS: usize = 16;
    const USED: usize = 8;
    /// The milliseconds of one token of OLMoE on the processor of the development machine (16.9 tokens/s, D108) and its layers.
    const TOKEN_MS: f64 = 59.1;
    const REAL_LAYERS: f64 = 16.0;

    /// Two layers: Q6_K and Q4_K `down`. The weights are random blocks with valid scales (`pack::gen_rows`), 122 MB of experts, far above the cache.
    fn write_model(path: &std::path::Path) {
        let mut h = W::default();
        h.str("general.architecture", "qwen3moe");
        for (k, v) in [
            ("block_count", LAYERS),
            ("context_length", 512),
            ("embedding_length", H),
            ("feed_forward_length", FF * USED),
            ("expert_feed_forward_length", FF),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 16),
            ("attention.key_length", 128),
            ("expert_count", EXPERTS),
            ("expert_used_count", USED),
        ] {
            h.u32(&format!("qwen3moe.{k}"), v as u32);
        }
        h.f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5);
        h.f32("qwen3moe.rope.freq_base", 10000.0);
        bpe_vocab(&mut h, "qwen3moe");
        let mut seed = 7100u64;
        let mut t = |name: String, dims: &[usize], d: Dtype| {
            seed += 1;
            let rows: usize = dims[1..].iter().product();
            let data = if d == Dtype::F32 { vec![0x3f80_0000u32.to_le_bytes(); dims[0] * rows].concat() } else { pack::gen_rows(d, 0, rows as u64, dims[0], seed) };
            Tn { name, dims: dims.to_vec(), ty: d.ggml_id(), data }
        };
        let mut ts = vec![t("token_embd.weight".into(), &[H, vocab_size("qwen3moe")], Dtype::F32)];
        for i in 0..LAYERS {
            let p = |x: &str| format!("blk.{i}.{x}.weight");
            for x in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                ts.push(t(p(x), &[H, H], Dtype::Q4K));
            }
            for x in ["attn_norm", "ffn_norm"] {
                ts.push(t(p(x), &[H], Dtype::F32));
            }
            ts.push(t(p("ffn_gate_inp"), &[H, EXPERTS], Dtype::F32));
            ts.push(t(p("ffn_gate_exps"), &[H, FF, EXPERTS], Dtype::Q4K));
            ts.push(t(p("ffn_up_exps"), &[H, FF, EXPERTS], Dtype::Q4K));
            ts.push(t(p("ffn_down_exps"), &[FF, H, EXPERTS], if i == 0 { Dtype::Q6K } else { Dtype::Q4K }));
        }
        ts.push(t("output_norm.weight".into(), &[H], Dtype::F32));
        write_gguf(&h, &ts, path);
    }

    /// The three passes of one expert, with everything bound once. The buffers must live as long as the bindings are used.
    struct CardExpert {
        passes: [Prepared; 3],
        out: GpuBuffer,
        _keep: Vec<GpuBuffer>,
    }

    struct Card {
        dev: std::sync::Arc<GpuDevice>,
        x: GpuBuffer,
        experts: Vec<CardExpert>,
        /// A dispatch of 2.2 us: the round trip without work
        nothing: Prepared,
        idle_out: GpuBuffer,
        staging: wgpu::Buffer,
        _calls: [ops::OpCall; 2],
        _mats: Vec<[GpuMatrix; 3]>,
    }

    fn upload(dev: &GpuDevice, mm: &[u8], t: &Tensor) -> Result<GpuMatrix, String> {
        let src = |s: u64, n: u64| mm[t.off + s as usize * t.row_bytes..t.off + (s + n) as usize * t.row_bytes].to_vec();
        upload_matrix(dev, t.dtype, t.rows as u64, t.cols as u64, &src, None)
    }

    impl Card {
        fn new(m: &Model, dev: std::sync::Arc<GpuDevice>) -> Result<Card, String> {
            let mm = &m.gguf.mmap[..];
            let mut mats = Vec::new();
            for l in &m.layers {
                for e in &l.moe.as_ref().ok_or("a layer without experts")?.experts {
                    mats.push([upload(&dev, mm, &e.gate)?, upload(&dev, mm, &e.up)?, upload(&dev, mm, &e.down)?]);
                }
            }
            // the kernels a model would get on this card, chosen the same way
            let mut kernels = Vec::new();
            for d in [Dtype::Q4K, Dtype::Q6K] {
                let k = MvKernel::new(d, pack::DEFAULT_WG)?;
                let p = k.pipeline(&dev)?;
                kernels.push((d, k, p));
            }
            let mut lanes = Vec::new();
            fast::tune_matvec(&dev, &mats.iter().flatten().collect::<Vec<_>>(), &mut kernels, &mut lanes, true);
            println!("{}", fast::report());
            let x = dev.create_storage(H as u64 * 4, "a71.x")?;
            let act = ops::act(&dev, &ops::Op::act(ops::Act::SiluMul), FF as u32)?;
            let mut experts = Vec::new();
            for [gate, up, down] in &mats {
                let floats = |n: usize, what: &str| dev.create_storage(n as u64 * 4, what);
                let (g, u, a, out) = (floats(FF, "a71.g")?, floats(FF, "a71.u")?, floats(FF, "a71.a")?, floats(H, "a71.out")?);
                let steps = |w: &GpuMatrix, i: &GpuBuffer, o: &GpuBuffer| -> Result<Prepared, String> {
                    let (_, k, p) = fast::find(w, true, &kernels, &lanes).ok_or("no kernel for this format")?;
                    dev.prepare(&matvec::steps(&dev, k.rows_per_group, p, &[w], i, o)?)
                };
                let (pg, pu, pd) = (steps(gate, &x, &g)?, steps(up, &x, &u)?, steps(down, &a, &out)?);
                experts.push(CardExpert { passes: [Prepared::join(pg, pu), dev.prepare(&[act.step(&[&g, &u, &a])])?, pd], out, _keep: vec![g, u, a] });
            }
            let idle_act = ops::act(&dev, &ops::Op::act(ops::Act::SiluMul), H as u32)?;
            let idle_out = dev.create_storage(H as u64 * 4, "a71.idle")?;
            let nothing = dev.prepare(&[idle_act.step(&[&x, &x, &idle_out])])?;
            let staging = dev.new_staging((USED * H * 4) as u64)?;
            Ok(Card { dev, x, experts, nothing, idle_out, staging, _calls: [act, idle_act], _mats: mats })
        }

        /// Sends `h`, runs the experts `ids` (none = the round trip alone, with as much to read back as `back` experts) and `meanwhile` at the same time.
        /// Returns the outputs one after the other and the seconds until the card had its work.
        fn run(&self, h: &[f32], ids: &[usize], back: usize, meanwhile: impl FnOnce()) -> (Vec<f32>, f64) {
            let t0 = Instant::now();
            self.dev.upload_f32(&self.x, 0, h).unwrap();
            let (mut sets, mut outs): (Vec<&Prepared>, Vec<&GpuBuffer>) = (Vec::new(), Vec::new());
            // both products of every expert, then the activations, then the last products: independent work side by side, two barriers
            for p in 0..3 {
                for &e in ids {
                    sets.push(&self.experts[e].passes[p]);
                }
            }
            for &e in ids {
                outs.push(&self.experts[e].out);
            }
            if ids.is_empty() {
                sets.push(&self.nothing);
                outs = vec![&self.idle_out; back];
            }
            let each = (H * 4) as u64;
            let cmd = self.dev.encode_sets(&sets, &outs, &self.staging, each);
            let mut sent = 0.0;
            let raw = self.dev.submit_read(cmd, &self.staging, each * outs.len() as u64, DEFAULT_TIMEOUT, || {
                sent = t0.elapsed().as_secs_f64();
                meanwhile();
            });
            let raw = raw.unwrap_or_else(|e| panic!("the card failed: {e}"));
            (raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), sent)
        }
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// One layer of OLMoE's sizes, three ways, in the thread pool of the engine, with the attention products of the layer on the processor before every sample:
    /// all on the processor; 1 to 7 experts on the card while the processor computes the rest; the round trip alone. Under a minute of measurement.
    ///
    /// `BURITI_TEST_ADAPTER=<selector>` (default best), `BURITI_TEST_THREADS=<n>` (default all), `BURITI_EXPERT_ROUNDS=<n>` (default 40).
    /// One process, one device, nothing else running, the GPU lock taken. The synthetic file (about 145 MB) is written beside the test executable and removed.
    #[test]
    #[ignore = "measurement on a real GPU, alone in its process: a71_expert_measure_one_layer"]
    fn a71_expert_measure_one_layer() {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let sel = env("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best);
        let rounds: usize = env("BURITI_EXPERT_ROUNDS").and_then(|v| v.parse().ok()).unwrap_or(40).max(5);
        let threads = env("BURITI_TEST_THREADS").and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
        let _one = crate::gpu::device::test_gpu_lock();
        // the shared device is never dropped: dropping one is what hangs in the driver (D229)
        let dev = GpuDevice::shared(&sel).unwrap_or_else(|e| panic!("no GPU: {e}"));
        println!("adapter: {} ({}, {}); {threads} threads", dev.name(), dev.report.backend, dev.report.device_type);
        assert!(!dev.report.software, "a software adapter says nothing about a card");

        let path = std::env::current_exe().unwrap().with_file_name(format!("buriti-a71-expert-{}.gguf", std::process::id()));
        write_model(&path);
        let loaded = Model::load_with(&path, true);
        let m = loaded.unwrap_or_else(|e| {
            let _ = std::fs::remove_file(&path);
            panic!("the synthetic model does not load: {e}")
        });
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.install(|| measure(&m, dev, rounds))));
        drop(m); // the file is mapped: Windows removes it only after this
        let _ = std::fs::remove_file(&path);
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
    }

    fn measure(m: &Model, dev: std::sync::Arc<GpuDevice>, rounds: usize) {
        let card = Card::new(m, dev).unwrap_or_else(|e| panic!("the card refused the experts: {e}"));
        let moe = |l: usize| m.layers[l].moe.as_ref().unwrap();
        let h: Vec<f32> = pack::gen_x(H, 9).into_iter().map(|v| v * 0.25).collect();

        // the card must be right before it is timed: float reference from the same bytes
        let mm = &m.gguf.mmap[..];
        for (l, e) in [(0, 0), (0, EXPERTS - 1), (1, 3)] {
            let x = &moe(l).experts[e];
            let mul = |t: &Tensor, v: &[f32]| (0..t.rows).map(|r| dot_row(t.dtype, t.row(mm, r), v)).collect::<Vec<f32>>();
            let (mut g, u) = (mul(&x.gate, &h), mul(&x.up, &h));
            silu_mul(&mut g, &u);
            let want = mul(&x.down, &g);
            let (got, _) = card.run(&h, &[l * EXPERTS + e], 1, || {});
            let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let off = want.iter().zip(&got).fold(0f32, |a, (w, g)| a.max((w - g).abs()));
            assert!(top.is_finite() && top > 0.0 && off <= 1e-3 * top, "layer {l} expert {e}: the card is wrong, {off} of {top}");
        }

        // the four sets of 8 experts, one after the other, so that no cache holds the next one
        let sets: Vec<(usize, Vec<(usize, f32)>)> = (0..LAYERS * EXPERTS / USED).map(|s| (s % LAYERS, (0..USED).map(|i| (s / LAYERS * USED + i, 0.125)).collect())).collect();
        let on_cpu = |l: usize, picks: &[(usize, f32)]| -> Vec<(usize, Vec<f32>)> {
            let mut ac = ActCache::default();
            picks.iter().map(|&(e, _)| (e, expert_out(m, moe(l), e, &h, &mut ac))).collect()
        };
        let attention = |l: usize| {
            let y = &m.layers[l];
            let (mut out, mut ac) = (vec![0f32; H], ActCache::default());
            for t in [&y.wq, &y.wk, &y.wv, &y.wo] {
                m.matvec(t, &h, &mut out, &mut ac);
            }
            std::hint::black_box(&out);
        };
        // 0 all on the processor; 1..=7 that many on the card; 8 all on the card; 9 the trip alone; 10 the trip alone after a whole layer of the processor
        const KINDS: usize = 11;
        let mut ms: Vec<Vec<f64>> = vec![Vec::new(); KINDS];
        let mut sent: Vec<f64> = Vec::new();
        let start = Instant::now();
        let mut done = 0;
        for round in 0..rounds + 3 {
            if start.elapsed().as_secs() > 45 {
                break;
            }
            for (l, picks) in &sets {
                for i in 0..KINDS {
                    let kind = (i + round) % KINDS; // another one goes first in every round
                    let l = *l;
                    attention(l);
                    if kind == 10 {
                        std::hint::black_box(on_cpu(l, picks));
                    }
                    let t0 = Instant::now();
                    let mut out = vec![0f32; H];
                    let mut host = None;
                    if kind >= 9 {
                        std::hint::black_box(card.run(&h, &[], 5, || {}));
                    } else {
                        let ids: Vec<usize> = picks[..kind].iter().map(|p| l * EXPERTS + p.0).collect();
                        let mut mine = Vec::new();
                        let mut from_card = Vec::new();
                        if kind == 0 {
                            mine = on_cpu(l, picks);
                        } else {
                            let (v, s) = card.run(&h, &ids, 0, || mine = on_cpu(l, &picks[kind..]));
                            (from_card, host) = (v, Some(s));
                        }
                        let first = picks[0].0;
                        let part = |e: usize| if e - first < kind { from_card.chunks_exact(H).nth(e - first) } else { mine.iter().find(|p| p.0 == e).map(|p| &p.1[..]) };
                        sum_in_order(picks, part, &mut out).unwrap();
                        std::hint::black_box(&out);
                    }
                    let t = t0.elapsed().as_secs_f64() * 1e3;
                    if round >= 3 {
                        ms[kind].push(t);
                        sent.extend(host.map(|s| s * 1e3));
                    }
                }
            }
            done += (round >= 3) as usize;
        }
        assert!(done >= 5, "too slow for a measurement: {done} rounds in 45 s");
        let low: Vec<f64> = ms.iter_mut().map(|v| { v.sort_by(f64::total_cmp); v[v.len() / 10] }).collect();
        let mid: Vec<f64> = ms.iter_mut().map(|v| median(v)).collect();
        println!("one layer, {USED} experts of {H}x{FF}, {done} rounds of {} layers, ms: median (tenth percentile)", sets.len());
        println!("  all on the processor            {:.3} ({:.3})", mid[0], low[0]);
        for g in 1..USED {
            println!("  {g} on the card, {} beside it      {:.3} ({:.3})", USED - g, mid[g], low[g]);
        }
        println!("  all on the card                 {:.3} ({:.3})", mid[8], low[8]);
        println!("  round trip alone                {:.3} ({:.3})", mid[9], low[9]);
        println!("  round trip after a CPU layer    {:.3} ({:.3})", mid[10], low[10]);
        println!("  until the card has its work     {:.3} (part of every trip that nothing overlaps)", median(&mut sent));

        let one = ExpertMs { cpu: mid[0] / USED as f64, card: ((mid[8] - mid[9]) / USED as f64).max(0.0) };
        let (g, _) = best_share(one, USED, USED);
        println!("one expert: processor {:.3} ms, card {:.3} ms; best share by the rule {g} of {USED}; break-even trip {:.3} ms (measured {:.3})", one.cpu, one.card, break_even_trip(one, USED, USED), mid[9]);
        let best = (1..USED).min_by(|&a, &b| mid[a].total_cmp(&mid[b])).unwrap();
        let gain = REAL_LAYERS * (mid[0] - mid[best]);
        println!("VERDICT: {best} on the card is {:+.1}% on the layer; over 16 layers {gain:+.1} ms of a token of {TOKEN_MS} ms (D108), {:+.1}% if every layer has {best} hits", (mid[0] / mid[best] - 1.0) * 100.0, (TOKEN_MS / (TOKEN_MS - gain).max(1.0) - 1.0) * 100.0);
        println!("RULE: write the integration only with 10% or more on the whole token in two runs; under that, stop (item 153)");
    }
}
