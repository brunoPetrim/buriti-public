//! Tests of the unsigned form of the grid formats (round a38, `prep_u` in `quant_ik.rs`): bounds of the bias, vector scale unpacking, and
//! the kernels of 1, 4, 8 and 8..32 activations against the scalar path and the signed form, bit for bit.

use super::*;
use crate::native::kernels::{dot_row_q, dot_row_q_x4, dot_row_q_x8};

/// The seven formats that use the unsigned form, with their type constants.
const U_FORMATS: [Dtype; 7] = [Dtype::IQ3XXS, Dtype::IQ3S, Dtype::IQ2XXS, Dtype::IQ2XS, Dtype::IQ2S, Dtype::IQ1S, Dtype::IQ1M];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Random block bytes with a finite, small f16 scale (IQ1_M keeps its f16 in the top nibbles of the four scale words).
fn random_row(dtype: Dtype, nblocks: usize, rng: &mut Rng) -> Vec<u8> {
    let (_, bb) = dtype.block();
    let mut row: Vec<u8> = (0..nblocks * bb).map(|_| (rng.next() >> 11) as u8).collect();
    for blk in row.chunks_exact_mut(bb) {
        match dtype {
            Dtype::IQ1M => {
                for (i, nib) in [0u8, 0, 8, 2].into_iter().enumerate() {
                    blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0F) | (nib << 4);
                }
            }
            _ => blk[0..2].copy_from_slice(&0x2800u16.to_le_bytes()),
        }
    }
    row
}

fn input(n: usize, rng: &mut Rng, extreme: bool) -> Vec<f32> {
    if extreme {
        (0..n).map(|i| if (rng.next() >> 7) & 1 == 0 || i % 5 == 0 { 1000.0 } else { -1000.0 }).collect()
    } else {
        (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * 1.7).collect()
    }
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn cpu_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx2()
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The bias of each format is the largest |weight| of its grids, and the unsigned bytes it makes fit the `maddubs` bound.
#[test]
fn a38_the_bias_is_the_largest_weight_of_each_grid() {
    let max_bytes = |it: &mut dyn Iterator<Item = u64>| -> i32 {
        it.map(|g| g.to_le_bytes().iter().map(|&b| (b as i8 as i32).abs()).max().unwrap()).max().unwrap()
    };
    let m4 = |t: &[u32]| t.iter().map(|g| g.to_le_bytes().iter().map(|&b| (b as i8 as i32).abs()).max().unwrap()).max().unwrap();
    assert_eq!(max_bytes(&mut IQ2XXS_GRID.iter().copied()), 43);
    assert_eq!(max_bytes(&mut IQ2XS_GRID.iter().copied()), 43);
    assert_eq!(max_bytes(&mut IQ2S_GRID.iter().copied()), 43);
    assert_eq!(m4(&IQ3XXS_GRID), 62);
    assert_eq!(m4(&IQ3S_GRID), 15);
    // IQ1: the grid holds -1, 0 or 1 and the weight is 8 * grid +- 1
    assert!(IQ1S_GRID.iter().all(|g| g.to_le_bytes().iter().all(|&b| b == 0 || b == 1 || b == 0xFF)));
    for (t, want) in [(T_IQ2XXS, 43), (T_IQ2XS, 43), (T_IQ2S, 43), (T_IQ3XXS, 62), (T_IQ3S, 15), (T_IQ1S, 9), (T_IQ1M, 9)] {
        assert_eq!(ubias(t), want);
        // (w + B) <= 2B and a pair through maddubs: 2 * 2B * 127 < 32768
        assert!(2 * 2 * ubias(t) as i32 * 127 < 32768, "bias {} overflows maddubs", ubias(t));
    }
    for t in [T_Q2K, T_Q3K, T_IQ4NL, T_IQ4XS] {
        assert_eq!(ubias(t), 0, "format {t} keeps the signed form");
    }
}

/// The unsigned form gives, for 1, 4, 8 and 16 activations, the bits of the scalar path and of the signed form that it replaces (random
/// weights, an odd number of blocks, ordinary and extreme activations). Planted defects 1, 2 and 3 of `A38_IQSPEED` break it.
#[test]
fn a38_unsigned_kernels_equal_the_scalar_path_and_the_signed_form() {
    for dtype in U_FORMATS {
        let mut rng = Rng(0xA38_0001 ^ dtype as u64);
        for trial in 0..6 {
            let nb = 1 + trial % 3;
            let row = random_row(dtype, nb, &mut rng);
            let acts: Vec<Act> = (0..16).map(|k| Act::new(dtype, &input(nb * 256, &mut rng, trial >= 4 && k % 3 == 0)).unwrap()).collect();
            let want: Vec<u32> = acts.iter().map(|a| dot_reference::<1>(dtype, &row, [a])[0].to_bits()).collect();
            for (k, a) in acts.iter().enumerate() {
                assert_eq!(dot_row_q(dtype, &row, a).to_bits(), want[k], "{dtype:?} trial {trial} act {k}: x1 vs scalar");
            }
            for g in 0..4 {
                let r4 = dot_row_q_x4(dtype, &row, std::array::from_fn(|q| &acts[4 * g + q]));
                for q in 0..4 {
                    assert_eq!(r4[q].to_bits(), want[4 * g + q], "{dtype:?} trial {trial}: x4 vs scalar");
                }
            }
            for g in 0..2 {
                let r8 = dot_row_q_x8(dtype, &row, std::array::from_fn(|q| &acts[8 * g + q]));
                for q in 0..8 {
                    assert_eq!(r8[q].to_bits(), want[8 * g + q], "{dtype:?} trial {trial}: x8 vs scalar");
                }
            }
            #[cfg(target_arch = "x86_64")]
            x86_checks(dtype, &row, &acts, &want, trial);
        }
    }
}

/// The signed form that was in use before (kept for the tests as `dot_prev`) and the wide pass, against the scalar results `want`.
#[cfg(target_arch = "x86_64")]
fn x86_checks(dtype: Dtype, row: &[u8], acts: &[Act], want: &[u32], trial: usize) {
    if !cpu_ok() {
        return;
    }
    macro_rules! prev {
        ($t:ident) => {{
            let a1: [&Act; 1] = [&acts[0]];
            // SAFETY: AVX2, FMA and F16C were detected; the lengths are asserted inside.
            let p = unsafe { x86::dot_prev::<1, $t, 8>(row, a1) };
            assert_eq!(p[0].to_bits(), want[0], "{dtype:?} trial {trial}: the signed form vs scalar");
            let a8: [&Act; 8] = std::array::from_fn(|q| &acts[q]);
            // SAFETY: as above.
            let p8 = unsafe { x86::dot_prev::<8, $t, 8>(row, a8) };
            let n8 = dot_row_q_x8(dtype, row, a8);
            for q in 0..8 {
                assert_eq!(p8[q].to_bits(), n8[q].to_bits(), "{dtype:?} trial {trial}: signed x8 vs unsigned x8");
            }
        }};
    }
    match dtype {
        Dtype::IQ3XXS => prev!(T_IQ3XXS),
        Dtype::IQ3S => prev!(T_IQ3S),
        Dtype::IQ2XXS => prev!(T_IQ2XXS),
        Dtype::IQ2XS => prev!(T_IQ2XS),
        Dtype::IQ2S => prev!(T_IQ2S),
        Dtype::IQ1S => prev!(T_IQ1S),
        _ => prev!(T_IQ1M),
    }
    // the wide pass (16 activations) as well
    let refs: Vec<&Act> = acts.iter().collect();
    let mut out = vec![0f32; 16];
    assert!(dot_wide(dtype, row, &refs, &mut out));
    for k in 0..16 {
        assert_eq!(out[k].to_bits(), want[k], "{dtype:?} trial {trial} act {k}: wide vs scalar");
    }
}

/// Extreme weights and activations: all bytes 0xFF, 0x00 and 0xAA (the largest scales, the largest grid indices) and activations of +-127.
#[test]
fn a38_unsigned_kernels_survive_the_extremes() {
    for dtype in U_FORMATS {
        let (_, bb) = dtype.block();
        for fill in [0xFFu8, 0x00, 0xAA, 0x55] {
            let mut row = vec![fill; 2 * bb];
            for blk in row.chunks_exact_mut(bb) {
                match dtype {
                    Dtype::IQ1M => {
                        for (i, nib) in [0u8, 0, 8, 2].into_iter().enumerate() {
                            blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0F) | (nib << 4);
                        }
                    }
                    _ => blk[0..2].copy_from_slice(&0x2800u16.to_le_bytes()),
                }
            }
            for (v, alt) in [(127.0f32, false), (-127.0, false), (127.0, true)] {
                let x: Vec<f32> = (0..512).map(|i| if alt && i % 2 == 1 { -v } else { v }).collect();
                let a = Act::new(dtype, &x).unwrap();
                let got = dot_row_q(dtype, &row, &a);
                let want = dot_reference::<1>(dtype, &row, [&a])[0];
                assert_eq!(got.to_bits(), want.to_bits(), "{dtype:?} fill {fill:#x} x {v} alt {alt}");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn per32_lanes<const T: u8>(blk: &[u8]) -> (f32, [i32; 8]) {
    let (d, v) = x86::per32_for_test::<T>(blk);
    let mut o = [0i32; 8];
    std::arch::x86_64::_mm256_storeu_si256(o.as_mut_ptr() as *mut std::arch::x86_64::__m256i, v);
    (d, o)
}

/// The scales that the vector code unpacks (IQ3_XXS, IQ3_S, IQ2_XXS, IQ1_S) are the ones of `scales::<T>`, chunk by chunk.
#[cfg(target_arch = "x86_64")]
#[test]
fn a38_vector_scales_equal_the_scalar_scales() {
    if !cpu_ok() {
        return;
    }
    macro_rules! check {
        ($t:ident, $dtype:expr) => {{
            let mut rng = Rng(0xA38_0002 ^ $dtype as u64);
            let row = random_row($dtype, 8, &mut rng);
            for blk in row.chunks_exact($dtype.block().1) {
                let (mut sc, mut mn) = ([0i16; 16], [0i16; 16]);
                let (d0, _) = scales::<$t>(blk, &mut sc, &mut mn);
                // SAFETY: AVX2, FMA and F16C were detected.
                let (d1, lanes) = unsafe { per32_lanes::<$t>(blk) };
                assert_eq!(d0.to_bits(), d1.to_bits(), "{:?}: float factor", $dtype);
                for c in 0..8 {
                    assert_eq!(sc[2 * c], sc[2 * c + 1], "{:?}: one scale per chunk", $dtype);
                    assert_eq!(lanes[c], sc[2 * c] as i32, "{:?}: scale of chunk {c}", $dtype);
                }
            }
        }};
    }
    check!(T_IQ3XXS, Dtype::IQ3XXS);
    check!(T_IQ3S, Dtype::IQ3S);
    check!(T_IQ2XXS, Dtype::IQ2XXS);
    check!(T_IQ1S, Dtype::IQ1S);
}
