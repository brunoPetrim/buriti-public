//! Tests of the VNNI kernels (round a67). Everything runs with the emulated instructions, so it runs here too; on a machine with
//! VNNI the real instructions are compared as well, and the test says which one it was.
use super::super::kernels::Act;
use super::super::gguf::Dtype;
use super::super::repack::{Kind32, Repacked};
use super::{detect, selftest, switch_off, Vnni, FORCE};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
}

fn with<T>(v: Option<Vnni>, f: impl FnOnce() -> T) -> T {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            FORCE.with(|c| c.set(None));
        }
    }
    let _b = Back;
    FORCE.with(|c| c.set(Some(v)));
    f()
}

/// (dtype, columns of a block, bytes of a block, positions of its f16 scales)
const FORMATS: [(Dtype, usize, usize, &[usize]); 7] = [
    (Dtype::Q8_0, 32, 34, &[0]),
    (Dtype::Q4_0, 32, 18, &[0]),
    (Dtype::Q5_0, 32, 22, &[0]),
    (Dtype::IQ4NL, 32, 18, &[0]),
    (Dtype::Q4K, 256, 144, &[0, 2]),
    (Dtype::Q5K, 256, 176, &[0, 2]),
    (Dtype::Q6K, 256, 210, &[208]),
];

fn rows(rng: &mut Rng, f: usize, nb: usize, fill: Option<u8>) -> Vec<u8> {
    let (_, _, bb, sc) = FORMATS[f];
    let mut d: Vec<u8> = (0..8 * nb * bb).map(|_| fill.unwrap_or(rng.next() as u8)).collect();
    for b in 0..8 * nb {
        for &o in sc {
            let h: u16 = [0x2400, 0x2811, 0xAC07][(rng.next() % 3) as usize];
            d[b * bb + o..b * bb + o + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    d
}

fn repacked(f: usize, d: &[u8], cols: usize) -> Repacked {
    match FORMATS[f].0 {
        Dtype::Q8_0 => Repacked::new32(Kind32::Q8_0, d, 8, cols),
        Dtype::Q4_0 => Repacked::new32(Kind32::Q4_0, d, 8, cols),
        Dtype::Q5_0 => Repacked::new32(Kind32::Q5_0, d, 8, cols),
        Dtype::IQ4NL => Repacked::new32(Kind32::Iq4Nl, d, 8, cols),
        Dtype::Q4K => Repacked::new(d, 8, cols),
        Dtype::Q5K => Repacked::new_q5(d, 8, cols),
        _ => Repacked::new_q6(d, 8, cols),
    }
    .expect("repacks")
}

fn all_widths(rp: &Repacked, a: &[Act]) -> Vec<u32> {
    let mut o8 = [[0f32; 8]; 8];
    let mut o4 = [[0f32; 8]; 4];
    let mut o1 = [[0f32; 8]; 1];
    rp.gemm::<8>(0, std::array::from_fn(|k| &a[k]), &mut o8);
    rp.gemm::<4>(0, std::array::from_fn(|k| &a[k + 2]), &mut o4);
    rp.gemm::<1>(0, [&a[7]], &mut o1);
    o8.iter().chain(&o4).chain(&o1).flatten().map(|v| v.to_bits()).collect()
}

fn check(v: Vnni) {
    let mut rng = Rng(0xA67_0001_7EED);
    for f in 0..FORMATS.len() {
        let (dt, be, _, _) = FORMATS[f];
        for nb in [1usize, 2, 3, 5] {
            // random weights, then the extremes: every weight byte 0xFF or 0x00 against activations of one sign (the worst sums)
            for case in 0..6 {
                let d = rows(&mut rng, f, nb, [None, None, None, Some(0xFF), Some(0x00), Some(0x80)][case]);
                let rp = repacked(f, &d, nb * be);
                let acts: Vec<Act> = (0..8)
                    .map(|k| {
                        let x: Vec<f32> = (0..nb * be).map(|_| if case < 3 { rng.f() * [1.0, 0.01, 30.0][k % 3] } else if k % 2 == 0 { 1.0 } else { -1.0 }).collect();
                        Act::new(dt, &x).expect("a quantized activation")
                    })
                    .collect();
                let old = with(None, || all_widths(&rp, &acts));
                let new = with(Some(v), || all_widths(&rp, &acts));
                assert!(old.iter().any(|&b| f32::from_bits(b) != 0.0) || case > 2, "{dt:?}: the reference is all zero");
                assert_eq!(new, old, "{dt:?}, {nb} blocks, case {case}, {v:?}: not the bits of the AVX2 kernel");
            }
        }
    }
}

#[test]
fn a67_vnni_kernels_equal_the_avx2_ones_bit_for_bit() {
    if !has_avx2() {
        return;
    }
    check(Vnni::Emu);
    match detect() {
        Some(v) => {
            println!("a67: the real instructions were compared too ({v:?})");
            check(v);
        }
        None => println!("a67: this processor has no VNNI; only the emulated instructions were compared"),
    }
}

/// The emulated instructions themselves, against integers in plain Rust, extremes included.
#[test]
fn a67_the_emulated_instructions_are_exact() {
    if !has_avx2() {
        return;
    }
    use std::arch::x86_64::*;
    let mut rng = Rng(0xA67_0002_7EED);
    for t in 0..200 {
        let u: [u8; 32] = std::array::from_fn(|_| if t == 0 { 255 } else { rng.next() as u8 });
        let i: [i8; 32] = std::array::from_fn(|_| if t == 0 { -128 } else { rng.next() as i8 });
        let s: [i32; 8] = std::array::from_fn(|_| rng.next() as i32 >> 4);
        let mut o = [0i32; 8];
        // SAFETY: AVX2 was checked.
        unsafe {
            let r = super::dpbusd_emu(_mm256_loadu_si256(s.as_ptr() as *const _), _mm256_loadu_si256(u.as_ptr() as *const _), _mm256_loadu_si256(i.as_ptr() as *const _));
            _mm256_storeu_si256(o.as_mut_ptr() as *mut _, r);
        }
        for l in 0..8 {
            let want = s[l] + (0..4).map(|b| u[4 * l + b] as i32 * i[4 * l + b] as i32).sum::<i32>();
            assert_eq!(o[l], want, "trial {t} lane {l}");
        }
    }
}

#[test]
fn a67_selftest_and_switch() {
    if has_avx2() {
        assert!(selftest(Vnni::Emu), "the self-test refuses the right kernels");
        if let Some(v) = detect() {
            assert!(selftest(v), "the self-test refuses the kernels of this processor");
        }
    }
    for (v, off) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true)] {
        assert_eq!(switch_off(v.map(Into::into)), off, "{v:?}");
    }
}

/// AVX2 against VNNI, one thread, interleaved, best of 7, the same data: `cargo test bench_kernels -- --ignored --nocapture` runs it too; the CI has its own step.
/// A kernel figure, NOT the speed of a model. Says so and stops on a processor without VNNI.
#[test]
#[ignore]
fn bench_kernels_vnni() {
    let Some(v) = detect() else {
        println!("vnni: this processor has no VNNI, nothing to measure");
        return;
    };
    println!("vnni: {v:?}");
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for f in 0..FORMATS.len() {
        let (dt, be, _, _) = FORMATS[f];
        let nb = 1536 / be;
        let rps: Vec<Repacked> = (0..64).map(|_| repacked(f, &rows(&mut rng, f, nb, None), nb * be)).collect();
        let acts: Vec<Act> = (0..8).map(|_| Act::new(dt, &(0..nb * be).map(|_| rng.f()).collect::<Vec<_>>()).unwrap()).collect();
        let mut best = [[f64::MAX; 2]; 2];
        let mut sink = 0f32;
        for _ in 0..7 {
            for (w, lv) in [None, Some(v)].into_iter().enumerate() {
                with(lv, || {
                    let t = std::time::Instant::now();
                    for _ in 0..40 {
                        for rp in &rps {
                            let mut o = [[0f32; 8]; 8];
                            rp.gemm::<8>(0, std::array::from_fn(|k| &acts[k]), &mut o);
                            sink += o[0][0];
                        }
                    }
                    best[w][0] = best[w][0].min(t.elapsed().as_secs_f64());
                    let t = std::time::Instant::now();
                    for _ in 0..200 {
                        for rp in &rps {
                            let mut o = [[0f32; 8]; 1];
                            rp.gemm::<1>(0, [&acts[0]], &mut o);
                            sink += o[0][0];
                        }
                    }
                    best[w][1] = best[w][1].min(t.elapsed().as_secs_f64());
                });
            }
        }
        std::hint::black_box(sink);
        let macs = (64 * 8 * nb * be) as f64;
        let (g8, g1) = (macs * 8.0 * 40.0 / 1e9, macs * 200.0 / 1e9);
        println!("vnni {dt:?}: x8 AVX2 {:.1}, VNNI {:.1} Gmac/s ({:.2}x); x1 AVX2 {:.1}, VNNI {:.1} Gmac/s ({:.2}x)", g8 / best[0][0], g8 / best[1][0], best[0][0] / best[1][0], g1 / best[0][1], g1 / best[1][1], best[0][1] / best[1][1]);
    }
}
