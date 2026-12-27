//! Tests of the 512-bit attention (round a68): the emulated copy everywhere, the real instructions where the processor has them.
use super::super::super::x512::{self, Wide};
use super::super::{attend_block, attend_group_capped, softmax_avx2, ATTN_BLOCK};
use super::{selftest, softmax};
use crate::native::f16::f32_to_f16;

fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
}

fn with<T>(w: Option<Wide>, f: impl FnOnce() -> T) -> T {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            x512::FORCE.with(|c| c.set(None));
        }
    }
    let _b = Back;
    x512::FORCE.with(|c| c.set(Some(w)));
    f()
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn check(w: Wide) {
    let mut s = 68u64;
    let mut checked = 0;
    for hd in [8usize, 32, 40, 64, 104, 128, 256] {
        for group in [1usize, 2, 3, 5] {
            // (tokens of the block, first position, sliding window; 0 = none)
            for (nt, first, window) in [(1usize, 0usize, 0usize), (1, 4, 0), (3, 6, 0), (4, 13, 0), (5, 70, 0), (4, 70, 5), (3, 90, 41)] {
                let (n_kv, g) = (2usize, 1usize);
                let kv_dim = n_kv * hd;
                let ctx = first + nt;
                let kc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s) * 2.0)).collect();
                let vc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
                let q: Vec<f32> = (0..nt * group * hd).map(|_| lcg(&mut s)).collect();
                let spans: Vec<(usize, usize)> = (0..nt).map(|i| (if window == 0 { 0 } else { (first + i + 1).saturating_sub(window) }, first + i)).collect();
                let scale = 1.0 / (hd as f32).sqrt();
                for cap in [0.0f32, 3.0] {
                    let run = |w: Option<Wide>| {
                        with(w, || {
                            let mut out = vec![7f32; nt * group * hd];
                            let mut scores = vec![5f32; nt * group * ctx]; // stale values must never be read
                            let mut o: Vec<&mut [f32]> = out.chunks_mut(group * hd).collect();
                            attend_block(&q, group * hd, &mut o, &spans, &kc, &vc, g, group, hd, kv_dim, scale, cap, &mut scores);
                            drop(o);
                            out
                        })
                    };
                    let want = run(None);
                    let name = format!("hd={hd} group={group} nt={nt} first={first} window={window} cap={cap} {w:?}");
                    assert_eq!(bits(&run(Some(w))), bits(&want), "{name}: the block");
                    // the last token alone, by the door of the generation
                    let (lo, hi) = spans[nt - 1];
                    let one = |w: Option<Wide>| {
                        with(w, || {
                            let mut sc = vec![5f32; group * (hi - lo + 1)];
                            let mut out = vec![9f32; group * hd];
                            attend_group_capped(&q[(nt - 1) * group * hd..], &kc[lo * kv_dim..], &vc[lo * kv_dim..], hi - lo, g, group, hd, kv_dim, scale, cap, &mut sc, &mut out);
                            out
                        })
                    };
                    let last = bits(&want[(nt - 1) * group * hd..]);
                    assert_eq!(bits(&one(None)), last, "{name}: one token, AVX2");
                    assert_eq!(bits(&one(Some(w))), last, "{name}: one token");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 300, "{checked}");
    // the softmax alone, every length around the sizes of the steps, small and large scores
    for n in (0..70).chain([127, 128, 129, 1000]) {
        for mul in [0.1f32, 5.0, 200.0] {
            let x: Vec<f32> = (0..n).map(|_| lcg(&mut s) * mul).collect();
            let (mut a, mut b) = (x.clone(), x);
            // SAFETY: AVX2 was checked by the caller, and `w` is the emulation or a processor that has AVX-512.
            unsafe {
                softmax_avx2(&mut a);
                softmax(w, &mut b);
            }
            assert_eq!(bits(&b), bits(&a), "softmax of {n} scores times {mul}, {w:?}");
        }
    }
}

#[test]
fn a68_avx512_attention_equals_the_avx2_one_bit_for_bit() {
    if !has_avx2() {
        return;
    }
    check(Wide::Emu);
    if x512::detect() {
        println!("a68: the real AVX-512 attention was compared too");
        check(Wide::Real);
    } else {
        println!("a68: this processor has no AVX-512 VNNI; only the emulated attention was compared");
    }
}

#[test]
fn a68_avx512_attention_selftest_accepts_the_right_kernels() {
    if has_avx2() {
        assert!(selftest(Wide::Emu), "the self-test refuses the right kernels");
    }
    if x512::detect() {
        assert!(selftest(Wide::Real), "the self-test refuses the kernels of this processor");
    }
}

/// Part of `bench_kernels_avx512`: a block of query tokens over 512 positions, one thread, interleaved, best of 7. Counts the products of the scores and of the
/// sum of V. The caller checked AVX-512.
pub fn bench() {
    let mut s = 5u64;
    for hd in [64usize, 128] {
        let (group, n_kv, ctx) = (2usize, 2usize, 512usize);
        let kv_dim = n_kv * hd;
        let kc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
        let vc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
        let q: Vec<f32> = (0..ATTN_BLOCK * group * hd).map(|_| lcg(&mut s)).collect();
        let spans: Vec<(usize, usize)> = (0..ATTN_BLOCK).map(|i| (0, ctx - ATTN_BLOCK + i)).collect();
        let macs: usize = spans.iter().map(|&(lo, hi)| 2 * (hi - lo + 1) * group * hd).sum();
        let mut scores = Vec::new();
        let mut out = vec![0f32; ATTN_BLOCK * group * hd];
        let mut best = [f64::MAX; 2];
        for _ in 0..7 {
            for (i, w) in [None, Some(Wide::Real)].into_iter().enumerate() {
                with(w, || {
                    let t = std::time::Instant::now();
                    for _ in 0..20 {
                        let mut o: Vec<&mut [f32]> = out.chunks_mut(group * hd).collect();
                        attend_block(&q, group * hd, &mut o, &spans, &kc, &vc, 0, group, hd, kv_dim, 0.1, 0.0, &mut scores);
                    }
                    best[i] = best[i].min(t.elapsed().as_secs_f64());
                });
            }
        }
        std::hint::black_box(&out);
        let g = macs as f64 * 20.0 / 1e9;
        println!("avx512 attention hd{hd}: block AVX2 {:.1}, AVX512 {:.1} Gmac/s ({:.2}x)", g / best[0], g / best[1], best[0] / best[1]);
    }
}
