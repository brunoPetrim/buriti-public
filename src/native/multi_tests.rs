//! Continuous batching (`multi.rs`, `batch.rs`): every request must give BYTE-IDENTICAL output to running alone.
//!
//! 1. `forward_multi` against one-token `forward`: logits compared bit for bit (`f32::to_bits`) at EVERY step of every
//!    sequence, plus the KV bytes at the end, over random schedules (sequences joining, leaving, widths 1, 2, 3, 4, 5, 8, 9, 13).
//! 2. End to end through `run` (what a request does) on several threads, one pool each, like the slots of D92: 2, 3, 4 requests of
//!    different prompts, lengths and samplings, a request joining late, one leaving early, one cancelled, two models at once.
//! 3. Teeth: each planted bug (`PLANT_MODE`) must make the comparison fail.
//!
//! Synthetic models always run. Real files: `BURITI_TEST_MODELS=a.gguf;b.gguf cargo test --bin buriti multi_real -- --ignored --nocapture`
//! (identity, f16 and 8-bit KV) and `batch_bench` (throughput, ON/OFF interleaved in one process).

use super::golden_tests::{write_model, Gt};
use super::lora_tests::base_weights;
use super::new_arch_tests::tmp_path;
use super::{multi, Model, Session};
use crate::native::{batch, run, Kind, Sampling, Stops};
use axum::body::Bytes;
use std::sync::atomic::Ordering::Relaxed;
use tokio::sync::mpsc;

const CTX: usize = 240;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Resets every test switch on drop.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        multi::PLANT_MODE.store(0, Relaxed);
        multi::PLANT_MODEL.store(0, Relaxed);
        batch::TEST_FORCE.store(0, Relaxed);
        batch::TEST_WAIT_US.store(0, Relaxed);
        batch::TEST_HOLD.store(0, Relaxed);
    }
}

fn synth(arch: &str, ty: Gt, qe: bool, repack: bool, seed: u64) -> Model {
    let w = base_weights(arch, seed);
    let path = tmp_path("multi");
    write_model(&w, ty, qe, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

const SYNTH: &[(&str, Gt, bool, bool)] = &[("llama", Gt::Q8_0, false, true), ("qwen2", Gt::F32, false, false), ("llama", Gt::Q4_0, false, true), ("qwen2", Gt::Q4_1, true, false)];

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

fn prompt_for(m: &Model, j: usize, seed: u64) -> Vec<u32> {
    let mut s = seed ^ (j as u64 * 0x9e37_79b9);
    let len = 4 + (lcg(&mut s) as usize % 40);
    let v = m.cfg.n_vocab.min(250) as u64;
    (0..len).map(|_| (lcg(&mut s) % v) as u32).collect()
}

/// A real model gets a text prompt (random ids make it end at once); the synthetic ones get random ids.
fn real_or_random_prompt(m: &Model, j: usize, seed: u64) -> Vec<u32> {
    if m.cfg.n_vocab < 1000 {
        return prompt_for(m, j, seed);
    }
    const T: [&str; 5] = ["The capital of France is Paris. Tell me more about the history of the city and its famous buildings.", "Write a long story about a small robot that learns to paint pictures of the sea.", "Explain in detail why the sky is blue and why sunsets are red.", "List twenty fruits and describe the taste of each one.", "Once upon a time, in a village by the river, there lived"];
    let mut ids = m.tok.encode_plain(T[j % 5]);
    if let Some(b) = m.tok.bos() {
        ids.insert(0, b);
    }
    ids
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn kv_bytes(m: &Model, s: &Session, n: usize) -> Vec<u16> {
    let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
    let (k, v) = s.kv();
    let mut out = Vec::new();
    for l in 0..k.len() {
        out.extend_from_slice(&k[l][..(n * kv_dim).min(k[l].len())]);
        out.extend_from_slice(&v[l][..(n * kv_dim).min(v[l].len())]);
    }
    out
}

/// `k` sequences decoded `steps` tokens each: alone with `forward`, and together with `forward_multi` on a random schedule
/// (each round a random non-empty subset of the unfinished sequences). `Err` describes the first difference.
fn identity(m: &Model, k: usize, steps: usize, seed: u64, q8: bool) -> Result<(), String> {
    let prompts: Vec<Vec<u32>> = (0..k).map(|j| prompt_for(m, j, seed)).collect();
    // reference: logits after the prefill and after every step, and the final KV
    let mut want: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut want_kv: Vec<Vec<u16>> = Vec::new();
    for p in &prompts {
        let mut s = m.new_session_kv(CTX, q8);
        m.forward_batch(&mut s, p, 0, true);
        let mut rows = vec![bits(&s.logits)];
        for t in 0..steps {
            let tok = argmax(&s.logits);
            m.forward(&mut s, tok, p.len() + t, true);
            rows.push(bits(&s.logits));
        }
        if !q8 {
            want_kv.push(kv_bytes(m, &s, p.len() + steps));
        }
        want.push(rows);
    }
    // candidate
    let mut ss: Vec<Session> = prompts
        .iter()
        .map(|p| {
            let mut s = m.new_session_kv(CTX, q8);
            m.forward_batch(&mut s, p, 0, true);
            s
        })
        .collect();
    let mut done = vec![0usize; k];
    let mut rng = seed | 1;
    while done.iter().any(|&d| d < steps) {
        let open: Vec<usize> = (0..k).filter(|&j| done[j] < steps).collect();
        let mut pick: Vec<usize> = open.iter().copied().filter(|_| lcg(&mut rng) % 3 != 0).collect();
        if pick.is_empty() {
            pick.push(open[lcg(&mut rng) as usize % open.len()]);
        }
        for &j in &pick {
            if bits(&ss[j].logits) != want[j][done[j]] {
                return Err(format!("sequence {j}: logits before step {} differ from running alone (k={k})", done[j]));
            }
        }
        let tokens: Vec<u32> = pick.iter().map(|&j| argmax(&ss[j].logits)).collect();
        let pos: Vec<usize> = pick.iter().map(|&j| prompts[j].len() + done[j]).collect();
        {
            // disjoint &mut to the picked sessions
            let mut refs: Vec<(usize, &mut Session)> = ss.iter_mut().enumerate().filter(|(j, _)| pick.contains(j)).collect();
            refs.sort_by_key(|(j, _)| pick.iter().position(|p| p == j));
            let mut sl: Vec<&mut Session> = refs.into_iter().map(|(_, s)| s).collect();
            m.forward_multi(&mut sl, &tokens, &pos);
        }
        for &j in &pick {
            done[j] += 1;
        }
    }
    for j in 0..k {
        if bits(&ss[j].logits) != want[j][steps] {
            return Err(format!("sequence {j}: final logits differ (k={k})"));
        }
        if !q8 && kv_bytes(m, &ss[j], prompts[j].len() + steps) != want_kv[j] {
            return Err(format!("sequence {j}: KV bytes differ (k={k})"));
        }
    }
    Ok(())
}

#[test]
fn forward_multi_is_bit_identical_to_alone() {
    let _g = serial();
    let _r = Reset;
    let mut cases = 0;
    for &(arch, ty, qe, repack) in SYNTH {
        let m = synth(arch, ty, qe, repack, 0x1234_5678);
        assert!(m.multi_supported());
        for k in [1, 2, 3, 4, 5, 8, 9, 13] {
            identity(&m, k, 6, 77 + k as u64, false).unwrap_or_else(|e| panic!("{arch} {ty:?} repack {repack}: {e}"));
            cases += 1;
        }
    }
    eprintln!("forward_multi: {cases} schedules identical to alone");
}

#[test]
fn planted_bugs_fail_the_identity_test() {
    let _g = serial();
    let _r = Reset;
    let m = synth("llama", Gt::Q8_0, false, true, 0x1234_5678);
    multi::PLANT_MODEL.store(&m as *const Model as usize, Relaxed);
    for mode in 1..=4u8 {
        multi::PLANT_MODE.store(mode, Relaxed);
        let r = identity(&m, 3, 6, 5, false);
        assert!(r.is_err(), "planted bug {mode} was not detected");
        eprintln!("planted bug {mode}: {}", r.unwrap_err());
    }
    multi::PLANT_MODE.store(0, Relaxed);
    identity(&m, 3, 6, 5, false).expect("without the plant it is identical");
}

// ------------------------------------------------------------------ end to end through `run`

fn sampling(temperature: f32, repeat_penalty: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k: if temperature > 0.0 { 20 } else { 0 }, top_p: if temperature > 0.0 { 0.8 } else { 1.0 }, min_p: 0.0, repeat_penalty, frequency_penalty: 0.0, presence_penalty: 0.0, seed, logprobs: None }
}

#[derive(Clone)]
struct Job {
    prompt: Vec<u32>,
    max_new: usize,
    sampling: Sampling,
    /// start this many milliseconds late (joins a batch in flight)
    delay_ms: u64,
    /// the reader drops the stream after this many chunks (cancellation)
    cancel_after: Option<usize>,
}

fn job(m: &Model, j: usize, max_new: usize, s: Sampling) -> Job {
    Job { prompt: real_or_random_prompt(m, j, 99), max_new, sampling: s, delay_ms: 0, cancel_after: None }
}

/// The text a request streams (all chunks) and the tokens its session holds at the end.
type Out = (String, Vec<u32>);

fn run_job(m: &Model, pool: &rayon::ThreadPool, j: &Job) -> Out {
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    let cancel = j.cancel_after;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let mut n = 0;
        while let Some(b) = rx.blocking_recv() {
            s.push_str(&String::from_utf8_lossy(&b));
            n += 1;
            if cancel.is_some_and(|c| n >= c) {
                break; // dropping `rx` = the client left
            }
        }
        s
    });
    let mut sess = m.new_session(CTX);
    pool.install(|| run(m, &mut sess, j.prompt.clone(), j.max_new, j.sampling, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None));
    drop(tx);
    (reader.join().unwrap(), sess.tokens.clone())
}

fn alone(m: &Model, jobs: &[Job]) -> Vec<Out> {
    batch::TEST_FORCE.store(1, Relaxed);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let r = jobs.iter().map(|j| run_job(m, &pool, &Job { cancel_after: None, delay_ms: 0, ..j.clone() })).collect();
    batch::TEST_FORCE.store(0, Relaxed);
    r
}

/// Every job on its own thread with its own pool, at the same time.
fn together(jobs: &[(&Model, Job)]) -> Vec<Out> {
    // every request that starts at once waits at its first decode until all of them of its model have joined
    let mut per_model: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    for (m, j) in jobs.iter().filter(|(_, j)| j.delay_ms == 0) {
        *per_model.entry(*m as *const Model as usize).or_default() += 1;
    }
    batch::TEST_HOLD.store(per_model.values().copied().min().unwrap_or(0), Relaxed);
    let bar = std::sync::Barrier::new(jobs.len());
    let bar = &bar;
    let hs: Vec<_> = std::thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .iter()
            .map(|(m, j)| {
                sc.spawn(move || {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
                    bar.wait(); // everybody starts together (the pools are built)
                    std::thread::sleep(std::time::Duration::from_millis(j.delay_ms));
                    run_job(m, &pool, j)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    batch::TEST_HOLD.store(0, Relaxed);
    hs
}

/// Concurrent against alone; a cancelled request must be a prefix of its alone output. `Err` = the first difference.
fn check(jobs: &[(&Model, Job)]) -> Result<(), String> {
    let reference: Vec<Out> = jobs.iter().map(|(m, j)| alone(m, std::slice::from_ref(j)).remove(0)).collect();
    let got = together(jobs);
    for (i, ((_, j), (a, g))) in jobs.iter().zip(reference.iter().zip(&got)).enumerate() {
        if j.cancel_after.is_some() {
            if !a.0.starts_with(&g.0) {
                return Err(format!("job {i}: the cancelled output is not a prefix of the output alone"));
            }
        } else if a != g {
            return Err(format!("job {i}: output differs from running alone ({} vs {} bytes)", g.0.len(), a.0.len()));
        }
    }
    Ok(())
}

fn mixed_jobs(m: &Model, n: usize) -> Vec<Job> {
    let ss = [sampling(0.0, 1.0, None), sampling(0.0, 1.3, None), sampling(0.8, 1.05, Some(7)), sampling(1.0, 1.0, Some(11))];
    let lens = [150, 100, 170, 120];
    (0..n).map(|j| job(m, j, lens[j % 4], ss[j % 4])).collect()
}

#[test]
fn concurrent_requests_equal_running_alone() {
    let _g = serial();
    let _r = Reset;
    batch::TEST_WAIT_US.store(200_000, Relaxed); // the leader waits for every active peer: the rounds really are wide
    let m = synth("llama", Gt::Q8_0, false, true, 0x1234_5678);
    for n in [2, 3, 4] {
        batch::MULTI_MAX.store(0, Relaxed);
        let jobs: Vec<(&Model, Job)> = mixed_jobs(&m, n).into_iter().map(|j| (&m, j)).collect();
        check(&jobs).unwrap_or_else(|e| panic!("{n} concurrent requests: {e}"));
        let w = batch::MULTI_MAX.load(Relaxed);
        eprintln!("{n} concurrent requests identical; widest shared step: {w}");
        assert!(w >= 2, "the requests never shared a forward pass (width {w}): the test would pass with batching broken");
    }
}

#[test]
fn join_leave_cancel_and_different_lengths() {
    let _g = serial();
    let _r = Reset;
    batch::TEST_WAIT_US.store(200_000, Relaxed);
    let m = synth("qwen2", Gt::Q4_1, true, false, 0x9e37_79b9);
    let mut jobs = mixed_jobs(&m, 4);
    jobs[1].delay_ms = 3; // joins while the others generate
    jobs[2].max_new = 12; // leaves early
    jobs[3].cancel_after = Some(5); // the client of this one goes away
    jobs[3].max_new = 150;
    let jobs: Vec<(&Model, Job)> = jobs.into_iter().map(|j| (&m, j)).collect();
    check(&jobs).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn different_models_are_not_batched_together() {
    let _g = serial();
    let _r = Reset;
    batch::TEST_WAIT_US.store(200_000, Relaxed);
    let a = synth("llama", Gt::Q8_0, false, true, 0x1234_5678);
    let b = synth("qwen2", Gt::F32, false, false, 0x9e37_79b9);
    let ja = mixed_jobs(&a, 2);
    let jb = mixed_jobs(&b, 2);
    let jobs: Vec<(&Model, Job)> = vec![(&a, ja[0].clone()), (&b, jb[0].clone()), (&a, ja[1].clone()), (&b, jb[1].clone())];
    check(&jobs).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn batching_off_switch_gives_the_same_bytes() {
    let _g = serial();
    let _r = Reset;
    let m = synth("llama", Gt::Q4_0, false, true, 0x1234_5678);
    let jobs: Vec<(&Model, Job)> = mixed_jobs(&m, 3).into_iter().map(|j| (&m, j)).collect();
    batch::TEST_FORCE.store(1, Relaxed);
    let before = batch::MULTI_ROUNDS.load(Relaxed);
    let off = together(&jobs);
    assert_eq!(batch::MULTI_ROUNDS.load(Relaxed), before, "batching was off but a shared round ran");
    batch::TEST_FORCE.store(0, Relaxed);
    let alone_out: Vec<Out> = jobs.iter().map(|(m, j)| alone(m, std::slice::from_ref(j)).remove(0)).collect();
    assert_eq!(off, alone_out);
}

#[test]
fn planted_logit_mix_fails_the_end_to_end_test() {
    let _g = serial();
    let _r = Reset;
    batch::TEST_WAIT_US.store(200_000, Relaxed);
    let m = synth("llama", Gt::Q8_0, false, true, 0x1234_5678);
    let jobs: Vec<(&Model, Job)> = mixed_jobs(&m, 3).into_iter().map(|j| (&m, j)).collect();
    multi::PLANT_MODEL.store(&m as *const Model as usize, Relaxed);
    multi::PLANT_MODE.store(2, Relaxed); // the logits of one slot go to the next
    let r = check(&jobs);
    assert!(r.is_err(), "mixing the logits of two slots went unnoticed");
    eprintln!("planted logit mix: {}", r.unwrap_err());
}

// ------------------------------------------------------------------ real files (ignored)

fn real_models() -> Vec<String> {
    std::env::var("BURITI_TEST_MODELS").or_else(|_| std::env::var("BURITI_TEST_MODEL")).unwrap_or_default().split(';').filter(|p| !p.is_empty()).map(String::from).collect()
}

#[test]
#[ignore]
fn multi_real() {
    let _g = serial();
    let _r = Reset;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2)).build().unwrap();
    for p in real_models() {
        let m = Model::load(std::path::Path::new(&p)).expect("load model");
        if !m.multi_supported() {
            println!("{p}: not supported by forward_multi (skipped)");
            continue;
        }
        for q8 in [false, true] {
            if q8 && !m.supports_kv_q8() {
                continue;
            }
            for k in [2usize, 3, 5] {
                pool.install(|| identity(&m, k, 10, 3 + k as u64, q8)).unwrap_or_else(|e| panic!("{p} q8={q8}: {e}"));
            }
            println!("{p}: forward_multi bit-identical to alone (k = 2, 3, 5; 8-bit KV: {q8})");
        }
        // end to end with the sampling of a real chat
        batch::TEST_WAIT_US.store(200_000, Relaxed);
        let jobs: Vec<(&Model, Job)> = mixed_jobs(&m, 3).into_iter().map(|mut j| {
            j.max_new = 24;
            (&m, j)
        }).collect();
        check(&jobs).unwrap_or_else(|e| panic!("{p}: {e}"));
        println!("{p}: 3 concurrent requests byte-identical to alone");
    }
}

/// Aggregate throughput of `n` concurrent requests, batching ON against OFF, interleaved in one process.
#[test]
#[ignore]
fn batch_bench() {
    let _g = serial();
    let _r = Reset;
    let threads: usize = std::env::var("BURITI_TEST_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
    let rounds: usize = std::env::var("BURITI_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let new: usize = std::env::var("BURITI_TEST_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    for p in real_models() {
        let m = Model::load(std::path::Path::new(&p)).expect("load model");
        println!("=== {p}: {threads} threads per request pool, {new} tokens each, {rounds} interleaved rounds");
        for n in [1usize, 2, 4] {
            let jobs: Vec<Job> = (0..n).map(|j| Job { prompt: real_or_random_prompt(&m, j, 5), max_new: new, sampling: sampling(0.0, 1.0, None), delay_ms: 0, cancel_after: None }).collect();
            let mut res: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            for r in 0..rounds {
                for &on in if r % 2 == 0 { &[true, false] } else { &[false, true] } {
                    batch::TEST_FORCE.store(if on { 2 } else { 1 }, Relaxed);
                    let w0 = batch::MULTI_ROWS.load(Relaxed);
                    let t = std::time::Instant::now();
                    let outs: Vec<Out> = std::thread::scope(|sc| {
                        let hs: Vec<_> = jobs
                            .iter()
                            .map(|j| {
                                let m = &m;
                                sc.spawn(move || {
                                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                                    run_job(m, &pool, j)
                                })
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    let secs = t.elapsed().as_secs_f64();
                    let toks = outs.iter().zip(&jobs).map(|(o, j)| o.1.len().saturating_sub(j.prompt.len())).sum::<usize>() as f64;
                    let rows = batch::MULTI_ROWS.load(Relaxed) - w0;
                    println!("  n={n} round {r} batching {}: {:.2} s, {:.2} tok/s total ({rows} rows in shared steps)", if on { "ON " } else { "OFF" }, secs, toks / secs);
                    res[if on { 0 } else { 1 }].push(toks / secs);
                }
            }
            for v in res.iter_mut() {
                v.sort_by(|a, b| a.total_cmp(b));
            }
            let (on, off) = (res[0][res[0].len() / 2], res[1][res[1].len() / 2]);
            println!("  n={n}: median total tok/s ON {on:.2} vs OFF {off:.2} = {:.2}x (best ON {:.2}, best OFF {:.2})", on / off, res[0].last().unwrap(), res[1].last().unwrap());
        }
        batch::TEST_FORCE.store(0, Relaxed);
    }
}
