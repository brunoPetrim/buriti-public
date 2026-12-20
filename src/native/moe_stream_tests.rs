//! Tests of `moe_stream.rs` (ROADMAP item 49). Synthetic models only: nothing here says anything about speed or about the disk.
//!
//! Planted bugs (`BURITI_PLANT_A27_MOESTREAM=n`): 1 the prefetch span starts one page late (`page_span_covers_the_tensor`); 2 the newest
//! entry is evicted instead of the oldest and 3 the budget is ignored (`lru_keeps_the_budget_and_drops_the_oldest`); 4 every expert shares
//! one cache slot (`lazy_repack_equals_eager_repack`); 5 lazy repack does nothing (same test).
//!
//! `moe_stream_run` (ignored) is the measurement run that `tools/measure-moe-stream.js` drives.

use super::*;
use super::super::gpu_moe_kit::{tmp_path, write_moe, Gt, MoeSpec, QkNorm};
use super::super::Session;

const PROMPT: [u32; 12] = [72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 33];

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

fn push(out: &mut Vec<u32>, s: &Session) {
    out.extend(s.logits.iter().map(|x| x.to_bits()));
}

/// Token by token prefill, batched prefill (two pieces) and six greedy steps: the bits of every logits vector.
fn run(m: &Model) -> Vec<u32> {
    let mut out = Vec::new();
    let mut s = m.new_session(64);
    for (i, &t) in PROMPT.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == PROMPT.len());
    }
    push(&mut out, &s);
    let mut b = m.new_session(64);
    m.forward_batch(&mut b, &PROMPT[..7], 0, false);
    m.forward_batch(&mut b, &PROMPT[7..], 7, true);
    push(&mut out, &b);
    for pos in PROMPT.len()..PROMPT.len() + 6 {
        let t = argmax(&s.logits);
        m.forward(&mut s, t, pos, true);
        push(&mut out, &s);
    }
    out
}

fn synth(path: &std::path::Path, cfg: Cfg) -> Model {
    let m = Model::load_with(path, false).unwrap();
    assert!(m.gguf.moe_stream.set(Stream::new(cfg)).is_ok());
    m
}

fn cfg(prefetch: bool, cache_bytes: Option<u64>, lazy: bool) -> Cfg {
    Cfg { prefetch, cache_bytes, lazy }
}

fn stats(m: &Model) -> &Stats {
    &m.moe_stream().stats
}

/// About two experts of the synthetic model.
const SMALL: u64 = 40_000;

#[test]
fn everything_is_off_without_the_variables() {
    let env = |pairs: &'static [(&'static str, &'static str)]| move |n: &str| pairs.iter().find(|p| p.0 == n).map(|p| p.1.to_string());
    assert_eq!(Cfg::parse(env(&[]), true), Cfg::default());
    assert_eq!(Cfg::parse(env(&[("BURITI_MOE_PREFETCH", "0"), ("BURITI_MOE_CACHE_MB", "0"), ("BURITI_MOE_LAZY_REPACK", "")]), true), Cfg::default());
    assert_eq!(Cfg::parse(env(&[("BURITI_MOE_PREFETCH", "1")]), true), cfg(true, None, false));
    assert_eq!(Cfg::parse(env(&[("BURITI_MOE_CACHE_MB", "3")]), true), cfg(false, Some(3 * MB), false));
    assert_eq!(Cfg::parse(env(&[("BURITI_MOE_LAZY_REPACK", "1")]), true), cfg(false, Some(DEFAULT_LAZY_MB * MB), true));
    // BURITI_NO_REPACK / BURITI_FLOAT_ACT win over lazy repack
    assert_eq!(Cfg::parse(env(&[("BURITI_MOE_LAZY_REPACK", "1")]), false), Cfg::default());
}

#[test]
fn page_span_covers_the_tensor() {
    let (base, len) = (40960, 20000);
    for (off, n) in [(0, 1), (100, 5000), (4096, 4096), (5000, 10), (19999, 1)] {
        let (a, l) = page_span(base, len, off, n, 4096).unwrap();
        assert!(a >= base && a <= base + off && a + l == base + off + n, "off {off} n {n}: {a} {l}");
        assert_eq!(a % 4096, 0);
    }
    // a mapping that does not start on a page: never before its start
    assert_eq!(page_span(4100, 100, 0, 10, 4096), Some((4100, 10)));
    assert_eq!(page_span(base, len, 19999, 2, 4096), None);
    assert_eq!(page_span(base, len, 0, 0, 4096), None);
    assert_eq!(page_span(base, len, usize::MAX, 2, 4096), None);
}

#[test]
fn lru_keeps_the_budget_and_drops_the_oldest() {
    let mut l: Lru<u32> = Lru::default();
    assert!(l.insert(1, 10, 1, 25).is_empty());
    assert!(l.insert(2, 10, 2, 25).is_empty());
    assert_eq!(l.get(1), Some(&1)); // 2 is now the oldest
    assert_eq!(l.insert(3, 10, 3, 25), vec![2]);
    assert!(l.contains(1) && l.contains(3) && !l.contains(2));
    assert_eq!(l.used, 20);
    // the same key again is not counted twice
    assert!(l.insert(3, 10, 33, 25).is_empty());
    assert_eq!((l.used, l.get(3)), (20, Some(&33)));
    // one entry above the budget stays alone
    assert_eq!(l.insert(4, 100, 4, 25).len(), 2);
    assert_eq!(l.used, 100);
    assert_eq!(l.insert(5, 10, 5, 25), vec![4]);
}

#[test]
fn prefetch_and_cache_do_not_change_a_bit() {
    let path = tmp_path("moestream");
    write_moe(&MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q4_0, QkNorm::Off), &path);
    let off = run(&synth(&path, Cfg::default()));
    for c in [cfg(true, None, false), cfg(false, Some(SMALL), false), cfg(true, Some(SMALL), false), cfg(true, Some(1), false), cfg(true, Some(64 * MB), false)] {
        let m = synth(&path, c);
        assert_eq!(run(&m), off, "{c:?}");
        let s = stats(&m);
        if c.prefetch {
            assert!(s.hint_calls.load(Relaxed) > 0 && s.hint_bytes.load(Relaxed) > 0, "{c:?}: no hint");
            #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
            assert_eq!(s.hint_failed.load(Relaxed), 0, "{c:?}: the OS refused the hint");
        }
        match c.cache_bytes {
            Some(b) => {
                assert!(s.misses.load(Relaxed) > 0, "{c:?}");
                assert_eq!(s.evictions.load(Relaxed) > 0, b < MB, "{c:?}: {}", m.moe_stream().report());
                assert_eq!(s.repacked.load(Relaxed), 0);
            }
            None => assert_eq!(s.lookups.load(Relaxed), 0),
        }
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn lazy_repack_equals_eager_repack() {
    let path = tmp_path("moestream-lazy");
    write_moe(&MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q4_0, QkNorm::Off), &path);
    // the reference: only the experts repacked, at load (the attention stays as in the lazy models)
    let mut eager = synth(&path, Cfg::default());
    let mut n = 0;
    {
        let mm = &eager.gguf.mmap[..];
        for l in eager.layers.iter_mut() {
            for e in l.moe.iter_mut().flat_map(|m| m.experts.iter_mut()) {
                for t in [&mut e.gate, &mut e.up, &mut e.down] {
                    n += usize::from(t.try_repack(mm) > 0);
                }
            }
        }
    }
    if n == 0 {
        eprintln!("skipped: this CPU repacks nothing");
        std::fs::remove_file(&path).ok();
        return;
    }
    let want = run(&eager);
    for c in [cfg(false, Some(64 * MB), true), cfg(false, Some(1), true), cfg(true, Some(SMALL), true)] {
        let m = synth(&path, c);
        assert_eq!(run(&m), want, "{c:?}");
        let s = stats(&m);
        assert!(s.repacked.load(Relaxed) > 0, "{c:?}: nothing was repacked lazily");
        assert_eq!(s.evictions.load(Relaxed) > 0, c.cache_bytes < Some(MB), "{c:?}: {}", m.moe_stream().report());
    }
    // experts repacked at load are left alone
    let m = Model::load_with(&path, true).unwrap();
    assert!(m.gguf.moe_stream.set(Stream::new(cfg(true, Some(SMALL), true))).is_ok());
    run(&m);
    let s = stats(&m);
    assert!(s.eager.load(Relaxed) > 0 && s.repacked.load(Relaxed) == 0 && s.hint_calls.load(Relaxed) == 0);
    std::fs::remove_file(&path).ok();
}

/// Every MoE forward path that has a committed synthetic file goes through the cache and gives the same bits.
#[test]
fn every_synthetic_moe_architecture_is_wired() {
    for arch in ["qwen3moe", "olmoe", "deepseek2", "gpt-oss"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join(format!("{arch}.gguf"));
        let off = run(&synth(&path, Cfg::default()));
        let m = synth(&path, cfg(true, Some(1), false));
        assert_eq!(run(&m), off, "{arch}");
        assert!(stats(&m).lookups.load(Relaxed) > 0, "{arch}: the experts do not go through moe_expert");
        assert!(stats(&m).hint_calls.load(Relaxed) > 0, "{arch}: no prefetch hint");
    }
}

/// Bytes this process read from the block devices (Linux only; page faults of the mapping included).
fn read_bytes() -> Option<u64> {
    let io = std::fs::read_to_string("/proc/self/io").ok()?;
    io.lines().find_map(|l| l.strip_prefix("read_bytes: ")).and_then(|v| v.trim().parse().ok())
}

/// One measurement run (`tools/measure-moe-stream.js`): `BURITI_TEST_MODEL`, `BURITI_MOE_PROMPT` / `BURITI_MOE_GEN` tokens,
/// `BURITI_PREFILL_BATCH` and the three `BURITI_MOE_*` switches. Prints one `RESULT` line.
#[test]
#[ignore]
fn moe_stream_run() {
    let num = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(d);
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let (n_prompt, n_gen, batch) = (num("BURITI_MOE_PROMPT", 200), num("BURITI_MOE_GEN", 32), num("BURITI_PREFILL_BATCH", 32));
    let read0 = read_bytes();
    let t0 = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load");
    let load_s = t0.elapsed().as_secs_f64();
    let text = "The river crosses the old town, and every morning the baker opens the shop before the sun. ".repeat(n_prompt / 8 + 1);
    let mut ids = m.tok.encode_plain(&text);
    ids.truncate(n_prompt);
    let mut s = m.new_session(ids.len() + n_gen + 8);
    let t = std::time::Instant::now();
    for (i, piece) in ids.chunks(batch).enumerate() {
        m.forward_batch(&mut s, piece, i * batch, (i + 1) * batch >= ids.len());
    }
    let prefill_s = t.elapsed().as_secs_f64();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |l: &[f32]| l.iter().for_each(|x| hash = (hash ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3));
    mix(&s.logits);
    let t = std::time::Instant::now();
    for pos in ids.len()..ids.len() + n_gen {
        let next = argmax(&s.logits);
        m.forward(&mut s, next, pos, true);
        mix(&s.logits);
    }
    let gen_s = t.elapsed().as_secs_f64();
    let read_mb = match (read0, read_bytes()) {
        (Some(a), Some(b)) => format!("{:.0}", b.saturating_sub(a) as f64 / 1e6),
        _ => "na".into(),
    };
    println!(
        "RESULT load_s={load_s:.2} prompt_tokens={} prefill_tps={:.3} gen_tokens={n_gen} gen_tps={:.3} read_mb={read_mb} hash={hash:016x} {}",
        ids.len(),
        ids.len() as f64 / prefill_s,
        n_gen as f64 / gen_s,
        m.moe_stream().report()
    );
}
