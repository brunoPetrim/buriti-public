//! Spike for continuous batching (phase 1): what does decoding n independent sequences at one token each cost when the
//! n tokens go through ONE batched forward (`forward_batch`-style, every weight matrix read once) against n separate
//! one-token forwards (what concurrent slots do today)?
//!
//! Proxy: the batch path processes n consecutive positions of one session (a real multi-sequence step would keep n sessions;
//! at a short context the attention is a small part, the matrices dominate). The batched side also pays for the logits of
//! ALL n rows (the real step needs one row per sequence): the extra n-1 rows go through `matmat` on the output matrix.
//! Everything runs in ONE process, interleaved (separate, batched, separate, ...), `BURITI_TEST_ROUNDS` rounds (default 5).
//!
//! `BURITI_TEST_MODELS=a.gguf;b.gguf cargo test --bin buriti batch_spike -- --ignored --nocapture`
//! (`BURITI_TEST_THREADS`, default all logical CPUs; `BURITI_TEST_STEPS`, default 16; without a model only the synthetic one runs).

use super::golden_tests::{write_model, Gt};
use super::lora_tests::base_weights;
use super::new_arch_tests::tmp_path;
use super::Model;
use std::time::Instant;

const NS: [usize; 4] = [1, 2, 4, 8];
const PREFIX: usize = 24;

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// (separate seconds, batched seconds) for `steps` steps of `n` sequences.
fn one(m: &Model, n: usize, steps: usize, sep_first: bool) -> (f64, f64) {
    let vocab = m.cfg.n_vocab;
    let ctx = PREFIX + steps * 8 + 16;
    let prompt: Vec<u32> = (0..PREFIX).map(|i| ((i * 7 + 3) % vocab.min(500)) as u32).collect();
    let tok = |j: usize, step: usize| ((j * 131 + step * 17 + 5) % vocab.min(500)) as u32;
    let mut sess: Vec<_> = (0..n).map(|_| m.new_session(ctx)).collect();
    for s in sess.iter_mut() {
        m.forward_batch(s, &prompt, 0, true);
    }
    let mut bs = m.new_session(ctx);
    m.forward_batch(&mut bs, &prompt, 0, true);
    let n_embd = m.cfg.n_embd;
    let extra = vec![0.01f32; n.saturating_sub(1).max(1) * n_embd];
    let mut extra_out = vec![0f32; n.saturating_sub(1).max(1) * vocab];
    let run_sep = |sess: &mut Vec<super::Session>| {
        let t = Instant::now();
        for step in 0..steps {
            for (j, s) in sess.iter_mut().enumerate() {
                m.forward(s, tok(j, step), PREFIX + step, true);
            }
        }
        t.elapsed().as_secs_f64()
    };
    let mut run_batch = |bs: &mut super::Session| {
        let t = Instant::now();
        for step in 0..steps {
            let toks: Vec<u32> = (0..n).map(|j| tok(j, step)).collect();
            m.forward_batch(bs, &toks, PREFIX + step * n, true);
            if n > 1 {
                m.matmat(&m.output, &extra, n - 1, vocab, &mut extra_out);
            }
        }
        t.elapsed().as_secs_f64()
    };
    if sep_first {
        let a = run_sep(&mut sess);
        let b = run_batch(&mut bs);
        (a, b)
    } else {
        let b = run_batch(&mut bs);
        let a = run_sep(&mut sess);
        (a, b)
    }
}

fn spike(label: &str, m: &Model) {
    let threads: usize = std::env::var("BURITI_TEST_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
    let steps: usize = std::env::var("BURITI_TEST_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let rounds: usize = std::env::var("BURITI_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    println!("=== {label}: {threads} threads, {steps} steps per measurement, {rounds} interleaved rounds, prefix {PREFIX} tokens");
    pool.install(|| {
        one(m, 2, 2, true); // warm up (page the weights in)
        let mut sep: Vec<Vec<f64>> = vec![Vec::new(); NS.len()];
        let mut bat: Vec<Vec<f64>> = vec![Vec::new(); NS.len()];
        for r in 0..rounds {
            for (i, &n) in NS.iter().enumerate() {
                let (a, b) = one(m, n, steps, (r + i) % 2 == 0);
                sep[i].push(a);
                bat[i].push(b);
            }
        }
        for (i, &n) in NS.iter().enumerate() {
            let toks = (steps * n) as f64;
            let (sm, bm) = (median(&mut sep[i]), median(&mut bat[i]));
            let ratios: Vec<String> = sep[i].iter().zip(&bat[i]).map(|(a, b)| format!("{:.2}", a / b)).collect();
            println!(
                "{label} n={n}: separate {:.2} ms/token ({:.1} tok/s total), batched {:.2} ms/token ({:.1} tok/s total), ratio (median of times) {:.2}x [sorted per-round times; best-pair ratios {}]",
                sm * 1e3 / toks,
                toks / sm,
                bm * 1e3 / toks,
                toks / bm,
                sm / bm,
                ratios.join(" ")
            );
        }
    });
}

#[test]
#[ignore]
fn batch_spike() {
    let m = {
        let w = base_weights("llama", 0x1234_5678);
        let path = tmp_path("spike");
        write_model(&w, Gt::Q4_0, false, "llama", &path);
        let m = Model::load_with(&path, true).unwrap();
        std::fs::remove_file(&path).ok();
        m
    };
    spike("synthetic llama Q4_0 (E=64, 2 layers)", &m);
    drop(m);
    if let Ok(paths) = std::env::var("BURITI_TEST_MODELS").or_else(|_| std::env::var("BURITI_TEST_MODEL")) {
        for p in paths.split(';').filter(|p| !p.is_empty()) {
            let m = Model::load(std::path::Path::new(p)).expect("load model");
            spike(p, &m);
        }
    }
}
