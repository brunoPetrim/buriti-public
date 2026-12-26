//! Test builds only: how much does rounding-sized noise in the attention output move the first answer token of a real model?
//! (ROADMAP 103, the SEA-LION difference on the M1.) The NEON attention there differs from the scalar one by at most about 5e-5 of the
//! size of a head's output; `noise_probe_real` puts random noise of a chosen size into the attention of the prefill and prints the
//! two best first tokens, so the same size of difference can be judged on a machine whose attention is known to be right.
//!
//! `BURITI_TEST_MODEL=<file.gguf> cargo test --bin buriti noise_probe_real -- --ignored --nocapture`
//! `BURITI_NOISE_PROMPT` (the `pt` prompt of the goldens), `BURITI_NOISE_SIZES` (comma list), `BURITI_NOISE_SEEDS` (6).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Relative size (f32 bits; 0 = off) and seed. The other tests run in the same process: only the ignored test below sets them.
static SIZE: AtomicU32 = AtomicU32::new(0);
static SEED: AtomicU64 = AtomicU64::new(0);

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Adds uniform noise to every head output (`hd` values): the L2 norm of the noise of a head is about `SIZE` times the norm of the head.
pub(super) fn disturb(att: &mut [f32], hd: usize, layer: usize, first_pos: usize) {
    let size = f32::from_bits(SIZE.load(Relaxed));
    if size == 0.0 {
        return;
    }
    let seed = mix(SEED.load(Relaxed) ^ ((layer as u64) << 40) ^ first_pos as u64);
    apply(att, hd, size, seed);
}

fn apply(att: &mut [f32], hd: usize, size: f32, seed: u64) {
    for (h, head) in att.chunks_mut(hd).enumerate() {
        let rms = (head.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / head.len() as f64).sqrt() as f32;
        for (j, v) in head.iter_mut().enumerate() {
            let u = (mix(seed ^ ((h as u64) << 20) ^ j as u64) >> 40) as f32 / (1u32 << 24) as f32; // 0..1
            *v += rms * size * (u * 2.0 - 1.0) * 1.732_050_8; // uniform in -1..1 has an rms of 1/sqrt(3)
        }
    }
}

#[test]
fn a58_noise_has_the_asked_size() {
    let base: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.1).collect();
    for size in [1e-2f32, 1e-3] {
        let mut a = base.clone();
        apply(&mut a, 64, size, 7);
        for (x, y) in a.chunks(64).zip(base.chunks(64)) {
            let d = x.iter().zip(y).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>().sqrt();
            let n = y.iter().map(|q| (*q as f64).powi(2)).sum::<f64>().sqrt();
            let r = d / n / size as f64;
            assert!((0.7..1.3).contains(&r), "size {size}: ratio {r}");
        }
        let mut b = base.clone();
        apply(&mut b, 64, size, 8);
        assert_ne!(a, b, "another seed gives other noise");
    }
}

#[test]
#[ignore]
fn noise_probe_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let text = std::env::var("BURITI_NOISE_PROMPT").unwrap_or_else(|_| "Traduza para o inglês: bom dia, como vai você?".into());
    let sizes: Vec<f32> = std::env::var("BURITI_NOISE_SIZES")
        .unwrap_or_else(|_| "1e-6,1e-5,5e-5,2e-4,1e-3".into())
        .split(',')
        .map(|s| s.trim().parse().expect("a number in BURITI_NOISE_SIZES"))
        .collect();
    let seeds: u64 = std::env::var("BURITI_NOISE_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let m = super::model::Model::load(std::path::Path::new(&path)).expect("load the model");
    let ids = m.tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: text }]);
    let run = |size: f32, seed: u64| -> Vec<f32> {
        SEED.store(seed, Relaxed);
        SIZE.store(size.to_bits(), Relaxed);
        let mut s = m.new_session(ids.len() + 8);
        let step = super::prefill_batch();
        let mut i = 0;
        while i < ids.len() {
            let end = (i + step).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        SIZE.store(0, Relaxed);
        s.logits.clone()
    };
    let name = |t: usize| String::from_utf8_lossy(&m.tok.token_bytes(t as u32)).into_owned();
    let top = |l: &[f32]| -> Vec<usize> {
        let mut o: Vec<usize> = (0..l.len()).collect();
        o.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        o.truncate(3);
        o
    };
    let base = run(0.0, 0);
    let t = top(&base);
    let (a, b) = (t[0], t[1]);
    println!("NOISE prompt_tokens={} clean: {:?}={:.4} {:?}={:.4} {:?}={:.4}", ids.len(), name(a), base[a], name(b), base[b], name(t[2]), base[t[2]]);
    assert_eq!(base.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), run(0.0, 9).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "no noise: the same bits");
    for size in sizes {
        let (mut flips, mut gaps) = (0, Vec::new());
        for seed in 1..=seeds {
            let l = run(size, seed);
            let first = top(&l)[0];
            flips += (first != a) as u32;
            gaps.push(format!("{:.3}", l[a] - l[b]));
        }
        println!("NOISE size={size:e} first token changed in {flips} of {seeds}; gap of the two (clean {:.3}): {}", base[a] - base[b], gaps.join(" "));
    }
}
