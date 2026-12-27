//! Tests of the 512-bit kernels of the repacked formats (round a68). Everything runs with the emulated operations, so it runs without AVX-512 too; on a
//! processor that has it the real instructions are compared as well, and the test says so.
use super::super::gguf::Dtype;
use super::super::kernels::Act;
use super::super::repack::{Kind32, Repacked};
use super::super::repack_vnni::{self, Vnni};
use super::super::x512::{self, Wide};
use super::{race, selftest, Rand};

fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
}

fn unit(z: &mut Rand) -> f32 {
    (z.next() % 20001) as f32 / 10000.0 - 1.0
}

/// Runs `f` with the kernels given: 512 bits, 256-bit VNNI, or (both `None`) AVX2.
fn with<T>(w: Option<Wide>, v: Option<Vnni>, f: impl FnOnce() -> T) -> T {
    struct Back;
    impl Drop for Back {
        fn drop(&mut self) {
            x512::FORCE.with(|c| c.set(None));
            repack_vnni::FORCE.with(|c| c.set(None));
        }
    }
    let _b = Back;
    x512::FORCE.with(|c| c.set(Some(w)));
    repack_vnni::FORCE.with(|c| c.set(Some(v)));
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

fn rows(z: &mut Rand, f: usize, nb: usize, fill: Option<u8>) -> Vec<u8> {
    let (_, _, bb, sc) = FORMATS[f];
    let mut d: Vec<u8> = (0..8 * nb * bb).map(|_| fill.unwrap_or(z.next() as u8)).collect();
    for b in 0..8 * nb {
        for &o in sc {
            let h: u16 = [0x2400, 0x2811, 0xAC07, 0x2C55, 0xA013][(z.next() % 5) as usize];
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

/// 8, 4, 3 and 1 activations (3: the last pair of the kernel is half empty).
fn all_widths(rp: &Repacked, a: &[Act]) -> Vec<u32> {
    let mut o8 = [[0f32; 8]; 8];
    let mut o4 = [[0f32; 8]; 4];
    let mut o3 = [[0f32; 8]; 3];
    let mut o1 = [[0f32; 8]; 1];
    rp.gemm::<8>(0, std::array::from_fn(|k| &a[k]), &mut o8);
    rp.gemm::<4>(0, std::array::from_fn(|k| &a[k + 2]), &mut o4);
    rp.gemm::<3>(0, std::array::from_fn(|k| &a[k + 1]), &mut o3);
    rp.gemm::<1>(0, [&a[7]], &mut o1);
    o8.iter().chain(&o4).chain(&o3).chain(&o1).flatten().map(|v| v.to_bits()).collect()
}

fn check(w: Wide) {
    let mut z = Rand(0xA68_0002_7EED);
    for f in 0..FORMATS.len() {
        let (dt, be, _, _) = FORMATS[f];
        for nb in [1usize, 2, 3, 5] {
            // random weights, then the extremes: every weight byte 0xFF, 0x00, 0x80 or 0x7F against activations of one sign (the worst sums)
            for case in 0..7 {
                let d = rows(&mut z, f, nb, [None, None, None, Some(0xFF), Some(0x00), Some(0x80), Some(0x7F)][case]);
                let rp = repacked(f, &d, nb * be);
                let acts: Vec<Act> = (0..8)
                    .map(|k| {
                        let x: Vec<f32> = (0..nb * be).map(|_| if case < 3 { unit(&mut z) * [1.0, 0.01, 30.0][k % 3] } else if k % 2 == 0 { 1.0 } else { -1.0 }).collect();
                        Act::new(dt, &x).expect("a quantized activation")
                    })
                    .collect();
                let old = with(None, None, || all_widths(&rp, &acts));
                let new = with(Some(w), None, || all_widths(&rp, &acts));
                assert!(old.iter().any(|&b| f32::from_bits(b) != 0.0) || case > 2, "{dt:?}: the reference is all zero");
                assert_eq!(new, old, "{dt:?}, {nb} blocks, case {case}, {w:?}: not the bits of the AVX2 kernel");
            }
        }
    }
}

#[test]
fn a68_avx512_kernels_equal_the_avx2_ones_bit_for_bit() {
    if !has_avx2() {
        return;
    }
    check(Wide::Emu);
    if x512::detect() {
        println!("a68: the real AVX-512 instructions were compared too");
        check(Wide::Real);
    } else {
        println!("a68: this processor has no AVX-512 VNNI; only the emulated operations were compared");
    }
}

/// An activation without the sums of 16 is a contract the old Q8_0 kernel accepts: the 512-bit one must step aside, not read past the end.
#[test]
fn a68_avx512_q8_without_sums_uses_the_old_kernel() {
    if !has_avx2() {
        return;
    }
    let mut z = Rand(0xA68_0003_7EED);
    let d = rows(&mut z, 0, 2, None);
    let rp = repacked(0, &d, 64);
    let x: Vec<f32> = (0..64).map(|_| unit(&mut z)).collect();
    let mut a = Act::new(Dtype::Q8_0, &x).unwrap();
    let run = |a: &Act, w: Option<Wide>| {
        with(w, None, || {
            let mut o = [[0f32; 8]; 1];
            rp.gemm::<1>(0, [a], &mut o);
            o[0].map(f32::to_bits)
        })
    };
    let want = run(&a, None);
    assert_eq!(run(&a, Some(Wide::Emu)), want);
    a.bsums = Vec::new();
    assert_eq!(run(&a, Some(Wide::Emu)), want);
}

#[test]
fn a68_avx512_selftest_accepts_the_right_kernels() {
    if has_avx2() {
        assert!(selftest(Wide::Emu), "the self-test refuses the right kernels");
    }
    if x512::detect() {
        assert!(selftest(Wide::Real), "the self-test refuses the kernels of this processor");
        let v = repack_vnni::detect().expect("AVX-512 VNNI has the 256-bit form too");
        let r = race(v);
        println!("a68: timing of the start, {} threads: 256 bits {:.1}, 512 bits {:.1} Gmac/s", r.threads, r.g256, r.g512);
        assert!(r.threads >= 1);
    }
}

/// AVX2, 256-bit VNNI and 512 bits, one thread, interleaved, best of 7, the same data; then the attention. Kernel figures, NOT the speed of a model. Says so
/// and stops on a processor without AVX-512 VNNI.
#[test]
#[ignore]
fn bench_kernels_avx512() {
    let v = match (x512::detect(), repack_vnni::detect()) {
        (true, Some(v)) => v,
        _ => {
            println!("avx512: this processor has no AVX-512 VNNI, nothing to measure");
            return;
        }
    };
    println!("avx512: 512-bit kernels available; decision of this process: {}", x512::describe());
    let mut z = Rand(0x1234_5678_9ABC_DEF1);
    for f in 0..FORMATS.len() {
        let (dt, be, _, _) = FORMATS[f];
        let nb = 1536 / be;
        let rps: Vec<Repacked> = (0..64).map(|_| repacked(f, &rows(&mut z, f, nb, None), nb * be)).collect();
        let acts: Vec<Act> = (0..8).map(|_| Act::new(dt, &(0..nb * be).map(|_| unit(&mut z)).collect::<Vec<_>>()).unwrap()).collect();
        let mut best = [[f64::MAX; 2]; 3];
        let mut sink = 0f32;
        for _ in 0..7 {
            for (i, (w, n)) in [(None, None), (None, Some(v)), (Some(Wide::Real), None)].into_iter().enumerate() {
                with(w, n, || {
                    let t = std::time::Instant::now();
                    for _ in 0..40 {
                        for rp in &rps {
                            let mut o = [[0f32; 8]; 8];
                            rp.gemm::<8>(0, std::array::from_fn(|k| &acts[k]), &mut o);
                            sink += o[0][0];
                        }
                    }
                    best[i][0] = best[i][0].min(t.elapsed().as_secs_f64());
                    let t = std::time::Instant::now();
                    for _ in 0..200 {
                        for rp in &rps {
                            let mut o = [[0f32; 8]; 1];
                            rp.gemm::<1>(0, [&acts[0]], &mut o);
                            sink += o[0][0];
                        }
                    }
                    best[i][1] = best[i][1].min(t.elapsed().as_secs_f64());
                });
            }
        }
        std::hint::black_box(sink);
        let macs = (64 * 8 * nb * be) as f64;
        let (g8, g1) = (macs * 8.0 * 40.0 / 1e9, macs * 200.0 / 1e9);
        println!(
            "avx512 {dt:?}: x8 AVX2 {:.1}, VNNI {:.1}, AVX512 {:.1} Gmac/s ({:.2}x of VNNI); x1 AVX2 {:.1}, VNNI {:.1}, AVX512 {:.1} Gmac/s ({:.2}x of VNNI)",
            g8 / best[0][0],
            g8 / best[1][0],
            g8 / best[2][0],
            best[1][0] / best[2][0],
            g1 / best[0][1],
            g1 / best[1][1],
            g1 / best[2][1],
            best[1][1] / best[2][1]
        );
    }
    super::super::vmath::bench512();
}
