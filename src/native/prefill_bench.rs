//! Measurement only (ignored test): prefill and decode speed of one real GGUF in process, with the time per phase. Used by
//! `tools/measure-prefill.js` (ROADMAP items 119 and 50), which runs it interleaved with llama-bench.
//!
//! `BURITI_TEST_MODEL=<file.gguf> cargo test --bin buriti bench_prefill_real -- --ignored --nocapture`
//! `BURITI_BENCH_TOKENS` (512), `BURITI_BENCH_GEN` (64), `BURITI_BENCH_ROUNDS` (1, after one short warm-up), `BURITI_BENCH_THREADS`
//! (the logical processors, as the server does). The speed knobs `BURITI_PREFILL_BATCH`, `BURITI_MM_BYTES`, `BURITI_MM_ROWS` and
//! `BURITI_NO_LAST_SKIP` apply as in the server. `logits=` is a hash of the final logits: it must not change with any of them.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use super::gguf::Dtype;
use super::model::{Model, MV_NS, PH_NS};

fn env_num(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn reset() {
    MV_NS.iter().for_each(|c| c.store(0, Relaxed));
    PH_NS.iter().for_each(|c| c.store(0, Relaxed));
}

/// Token ids that are the same in every run (llama-bench also uses arbitrary ids).
fn ids(n: usize, n_vocab: usize) -> Vec<u32> {
    let span = n_vocab.saturating_sub(1000).clamp(1, 20000);
    (0..n).map(|i| (1000.min(n_vocab - 1) + (i * 7919 + 13) % span).min(n_vocab - 1) as u32).collect()
}

fn hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x0100_0000_01b3))
}

#[test]
#[ignore]
fn bench_prefill_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let n_tok = env_num("BURITI_BENCH_TOKENS", 512).max(2);
    let n_gen = env_num("BURITI_BENCH_GEN", 64);
    let rounds = env_num("BURITI_BENCH_ROUNDS", 1).max(1);
    let threads = env_num("BURITI_BENCH_THREADS", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2)).max(1);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let m = Model::load(std::path::Path::new(&path)).expect("load the model");
        let batch = super::prefill_batch();
        let toks = ids(n_tok, m.cfg.n_vocab);
        let prefill = |s: &mut super::model::Session, t: &[u32]| {
            let mut i = 0;
            while i < t.len() {
                let end = (i + batch).min(t.len());
                m.forward_batch(s, &t[i..end], i, end == t.len());
                i = end;
            }
        };
        // warm-up: pages the weights in
        prefill(&mut m.new_session(64), &ids(32, m.cfg.n_vocab));
        for round in 0..rounds {
            let mut s = m.new_session(n_tok + n_gen + 16);
            reset();
            let t0 = Instant::now();
            prefill(&mut s, &toks);
            let secs = t0.elapsed().as_secs_f64();
            let mul: f64 = MV_NS.iter().map(|c| c.load(Relaxed) as f64 / 1e9).sum();
            let ph: Vec<f64> = PH_NS.iter().map(|c| c.load(Relaxed) as f64 / 1e9).collect();
            let by_format: Vec<String> = (0..Dtype::COUNT)
                .filter(|&d| MV_NS[d].load(Relaxed) > 0)
                .map(|d| format!("{}:{:.3}", Dtype::NAMES[d], MV_NS[d].load(Relaxed) as f64 / 1e9))
                .collect();
            println!(
                "PREFILL round={round} tokens={n_tok} batch={batch} threads={threads} secs={secs:.3} tok_s={:.2} mul_s={mul:.3} act_quant_s={:.3} attention_s={:.3} silu_s={:.3} rest_s={:.3} by_format={} logits={:016x}",
                n_tok as f64 / secs,
                ph[4],
                ph[1],
                ph[2],
                secs - mul - ph[1] - ph[2],
                by_format.join(","),
                hash(&s.logits)
            );
            if n_gen > 0 {
                reset();
                let t1 = Instant::now();
                for k in 0..n_gen {
                    let t = toks[k % toks.len()];
                    m.forward(&mut s, t, n_tok + k, true);
                }
                let secs = t1.elapsed().as_secs_f64();
                let by_format: Vec<String> = (0..Dtype::COUNT)
                    .filter(|&d| MV_NS[d].load(Relaxed) > 0)
                    .map(|d| format!("{}:{:.3}", Dtype::NAMES[d], MV_NS[d].load(Relaxed) as f64 / 1e9))
                    .collect();
                // a75: the decode phases too (attention grows with the context; the multiplications do not)
                let mul: f64 = MV_NS.iter().map(|c| c.load(Relaxed) as f64 / 1e9).sum();
                let att = PH_NS[1].load(Relaxed) as f64 / 1e9;
                println!("GEN round={round} tokens={n_gen} secs={secs:.3} tok_s={:.2} logits={:016x}", n_gen as f64 / secs, hash(&s.logits));
                println!("GENPH context={n_tok} mul_s={mul:.3} attention_s={att:.3} rest_s={:.3} prefetch={}", secs - mul - att, super::vmath::attn_prefetch());
                println!("GENMUL by_format=[{}]", by_format.join(","));
            }
        }
    });
}
