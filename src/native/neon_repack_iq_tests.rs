//! Tests of the ARM64 kernels of the repacked IQ layout (`neon_repack_iq.rs`). Off ARM64 the instructions are emulated (`neon_emu.rs`), so
//! these tests RUN on the x86 development machine; on ARM64 the same tests run the real instructions (the `smmla` parts are skipped on a
//! CPU without i8mm, the rule of `neon_repack::flavor_runs`). The reference of every comparison is the generic path (`neon_ik::oracle`,
//! the scalar kernel of `quant_ik.rs`), the one the plain NEON kernels and the x86 kernels are proven against: strict bit equality.
//!
//! No test touches a vector type: they only call the public entry points with slices and arrays of `&Act`, so the same source compiles
//! for aarch64 (where the intrinsics take `int8x16_t`, not arrays) and for the emulator.
//!
//! Planted defects (`BURITI_PLANT_A77_IQN=<n>` for a whole run, table in tools/plants.js; or `with_plant` inside a test) and the test
//! named for each: 1 `a77_iqn_both_halves_of_a_unit_have_their_own_weights`, 2 `a77_iqn_each_group_has_its_own_scale`,
//! 3 `a77_iqn_float_step_is_two_roundings`, 4 `a77_iqn_pass_of_8_keeps_every_activation_in_its_slot`,
//! 5 `a77_iqn_self_test_accepts_good_and_refuses_broken`, 6 `a77_iqn_smmla_pairs_keep_their_activations`,
//! 7 `a77_iqn_results_are_in_row_order`, 8 `a77_iqn_wide_pass_equals_passes_of_8`, 9 `a77_iqn_selection_defaults_switches_and_legacy`.

use super::*;

use crate::native::repack_iq::fix_scales;

/// TESTS ONLY: can this CPU run the flavor (`neon_repack::flavor_runs`: the Apple M1 has dotprod and no i8mm; off ARM64 both are emulated)?
/// The path is relative on purpose: the ARM64 type-check crate loads these files at another place of the tree.
fn flavors() -> Vec<ArmFlavor> {
    [ArmFlavor::Sdot, ArmFlavor::Mmla].into_iter().filter(|f| super::super::super::neon_repack::flavor_runs(*f)).collect()
}

fn with_plant<R>(n: u32, f: impl FnOnce() -> R) -> R {
    IQN_PLANT.with(|c| c.set(n));
    let r = f();
    IQN_PLANT.with(|c| c.set(0));
    r
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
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

fn act_of(kind: IqKind, x: &[f32]) -> Act {
    Act::new(kind.dtype(), x).expect("int8 activations (BURITI_FLOAT_ACT must not be set in the tests)")
}

fn random_acts(kind: IqKind, nb: usize, n: usize, seed: u64) -> Vec<Act> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| act_of(kind, &(0..nb * 256).map(|_| rng.f()).collect::<Vec<f32>>())).collect()
}

/// Activations at the ends of the int8 range (every value +127 or -127 after the quantization), all zero, and one column alone.
fn hard_acts(kind: IqKind, nb: usize, n: usize) -> Vec<Act> {
    (0..n)
        .map(|k| {
            let x: Vec<f32> = (0..nb * 256)
                .map(|j| match k % 4 {
                    0 => 1.0,
                    1 => -1.0,
                    2 => {
                        if (j * 7 + k) % 3 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => 0.0,
                })
                .collect();
            act_of(kind, &x)
        })
        .collect()
}

/// 8 rows of `nb` blocks with every byte `fill` and a finite float scale.
fn filled_rows(kind: IqKind, nb: usize, fill: u8) -> Vec<u8> {
    let mut d = vec![fill; 8 * nb * kind.src_block()];
    fix_scales(kind, &mut d);
    d
}

/// The float scale of every block set to zero (f16 0; IQ1_M keeps it in the top nibble of its four scale words).
fn zero_float_scale(kind: IqKind, data: &mut [u8]) {
    for blk in data.chunks_exact_mut(kind.src_block()) {
        if kind == IqKind::Iq1M {
            for i in 0..4 {
                blk[49 + 2 * i] &= 0x0F;
            }
        } else {
            blk[0] = 0;
            blk[1] = 0;
        }
    }
}

const NS: [usize; 4] = [1, 4, 8, 32];

/// Repacked == generic path, bit for bit, for the passes of 1, 4, 8 and 32 activations.
fn same(kind: IqKind, fl: ArmFlavor, data: &[u8], nb: usize, acts: &[Act]) -> bool {
    matches_plain(kind, fl, data, nb, acts, &NS, &|v| v)
}

/// The products of the 8 rows with every activation through the generic path: `[activation][row]`.
fn reference(kind: IqKind, data: &[u8], nb: usize, acts: &[Act]) -> Vec<[f32; 8]> {
    let rb = nb * kind.src_block();
    acts.iter().map(|a| std::array::from_fn(|r| super::super::neon_ik::oracle(kind.dtype(), &data[r * rb..(r + 1) * rb], a))).collect()
}

fn bits(v: &[[f32; 8]]) -> Vec<[u32; 8]> {
    v.iter().map(|o| std::array::from_fn(|r| o[r].to_bits())).collect()
}

/// The core claim: the NEON kernels of the repacked layout equal the generic path bit for bit, every format, both integer products,
/// 1, 4, 8 and 32 activations at a time (33 activations: the tail of every pass goes one at a time), several lengths.
#[test]
fn a77_iqn_repacked_equals_plain_every_format() {
    for kind in IqKind::ALL {
        for fl in flavors() {
            for (nb, seed) in [(1usize, 3u64), (2, 5), (3, 7)] {
                let data = synthetic_rows(kind, 8, nb, seed.wrapping_mul(0xA076_1D64_78BD_642F) ^ kind as u64);
                let acts = random_acts(kind, nb, 33, seed ^ 0x77);
                assert!(same(kind, fl, &data, nb, &acts), "{kind:?} {fl:?} nb={nb} seed={seed}");
            }
        }
    }
}

/// Adversarial rows and activations: every byte of the rows 0x00, 0xFF, 0x55, 0xAA, 0x80, 0x7F (the ends of the grids, of the sign bytes
/// and of the scales: IQ4_XS with all zero bytes is the weight -127 with the scale -32), activations at +127 / -127 and all zero,
/// float scales of zero, and the integer scale zero of IQ4_XS.
#[test]
fn a77_iqn_adversarial_rows_and_activations() {
    for kind in IqKind::ALL {
        for fl in flavors() {
            let nb = 2;
            let mut acts = hard_acts(kind, nb, 32);
            acts.extend(random_acts(kind, nb, 9, 41));
            for fill in [0x00u8, 0xFF, 0x55, 0xAA, 0x80, 0x7F] {
                assert!(same(kind, fl, &filled_rows(kind, nb, fill), nb, &acts), "{kind:?} {fl:?} fill={fill:#04x}");
            }
            // random rows against the extreme activations
            let data = synthetic_rows(kind, 8, nb, 0x1234_5678 ^ kind as u64);
            assert!(same(kind, fl, &data, nb, &acts), "{kind:?} {fl:?} random rows, extreme activations");
            // float scale zero: every product is a zero with the sign the generic path gives it
            let mut z = data.clone();
            zero_float_scale(kind, &mut z);
            assert!(same(kind, fl, &z, nb, &acts), "{kind:?} {fl:?} float scale 0");
            if kind == IqKind::Iq4Xs {
                // ls = 32 in every chunk (scales_h = 2 in every pair of bits, scales_l = 0): the integer scale ls - 32 is zero
                let mut s = data.clone();
                for blk in s.chunks_exact_mut(kind.src_block()) {
                    blk[2] = 0xAA;
                    blk[3] = 0xAA;
                    blk[4..8].fill(0);
                }
                assert!(same(kind, fl, &s, nb, &acts), "IQ4_XS {fl:?} integer scale 0");
            }
        }
    }
}

/// One column at a time: an activation that is zero except in column `j` picks ONE weight of each row, so a weight decoded into the wrong
/// lane, step, row or sign shows at its own column (all 256 columns of a block, every format).
#[test]
fn a77_iqn_one_hot_columns_hit_the_right_weight() {
    for kind in IqKind::ALL {
        let data = synthetic_rows(kind, 8, 1, 0xC0FF_EE00 ^ kind as u64);
        let acts: Vec<Act> = (0..256)
            .map(|j| {
                let mut x = vec![0f32; 256];
                x[j] = if j % 2 == 0 { 1.0 } else { -1.0 };
                act_of(kind, &x)
            })
            .collect();
        for fl in flavors() {
            assert!(matches_plain(kind, fl, &data, 1, &acts, &[1, 8, 32], &|v| v), "{kind:?} {fl:?}");
        }
    }
}

/// Every pass size gives the same bits for an activation, whatever its slot: the passes of 2, 4, 8 and 32 over the activations in reverse
/// order against the pass of 1 in the original order (no reference involved).
#[test]
fn a77_iqn_every_pass_size_gives_the_same_bits() {
    for kind in IqKind::ALL {
        let nb = 3;
        let data = synthetic_rows(kind, 8, nb, 0xBA7C_4000 ^ kind as u64);
        let w = pack_group(kind, &data, nb);
        let acts = random_acts(kind, nb, 32, 99);
        let fwd: Vec<&Act> = acts.iter().collect();
        let rev: Vec<&Act> = acts.iter().rev().collect();
        for fl in flavors() {
            let one = bits(&products(kind, fl, &w, nb, &fwd, 1));
            for n in [2usize, 4, 8, 32] {
                let mut got = bits(&products(kind, fl, &w, nb, &rev, n));
                got.reverse();
                assert_eq!(got, one, "{kind:?} {fl:?} pass of {n}");
            }
        }
    }
}

/// Plant 1: the two 128-bit halves of a 256-bit unit are different row pairs (rows 2, 3 and 6, 7 are the second halves).
#[test]
fn a77_iqn_both_halves_of_a_unit_have_their_own_weights() {
    for kind in IqKind::ALL {
        let nb = 2;
        let data = synthetic_rows(kind, 8, nb, 0x4A1F_0001 ^ kind as u64);
        let w = pack_group(kind, &data, nb);
        let acts = random_acts(kind, nb, 8, 17);
        let refs: Vec<&Act> = acts.iter().collect();
        let want = reference(kind, &data, nb, &acts);
        for fl in flavors() {
            for n in [1usize, 8] {
                let got = products(kind, fl, &w, nb, &refs, n);
                for k in 0..8 {
                    for r in [2usize, 3, 6, 7, 0, 1, 4, 5] {
                        assert_eq!(got[k][r].to_bits(), want[k][r].to_bits(), "{kind:?} {fl:?} pass of {n}: row {r}, activation {k}");
                    }
                }
            }
        }
    }
}

/// Plant 2: rows whose scale groups all differ (the random rows of the formats have 8 or 16 scales per block) against the generic path.
#[test]
fn a77_iqn_each_group_has_its_own_scale() {
    for kind in IqKind::ALL {
        for fl in flavors() {
            for seed in [21u64, 22] {
                let data = synthetic_rows(kind, 8, 1, seed.wrapping_mul(0x9E37_79B9) ^ kind as u64);
                let acts = random_acts(kind, 1, 8, seed);
                assert!(matches_plain(kind, fl, &data, 1, &acts, &[1, 8], &|v| v), "{kind:?} {fl:?} seed={seed}");
            }
        }
    }
}

/// Plant 3: with several blocks per row the float step adds to a non-zero accumulator, where a fused multiply-add (one rounding) and
/// `acc + dx * t` (two roundings) differ in the last bit.
#[test]
fn a77_iqn_float_step_is_two_roundings() {
    for kind in IqKind::ALL {
        for fl in flavors() {
            let nb = 6;
            let data = synthetic_rows(kind, 8, nb, 0xF10A_7000 ^ kind as u64);
            let acts = random_acts(kind, nb, 16, 5);
            assert!(matches_plain(kind, fl, &data, nb, &acts, &[1, 8], &|v| v), "{kind:?} {fl:?}");
        }
    }
}

/// Plant 4: in the pass of 8 every slot reads its own activation (8 different activations, the reference per slot).
#[test]
fn a77_iqn_pass_of_8_keeps_every_activation_in_its_slot() {
    for kind in IqKind::ALL {
        let nb = 2;
        let data = synthetic_rows(kind, 8, nb, 0x8888_0000 ^ kind as u64);
        let w = pack_group(kind, &data, nb);
        let acts = random_acts(kind, nb, 8, 31);
        let refs: Vec<&Act> = acts.iter().collect();
        let want = bits(&reference(kind, &data, nb, &acts));
        for fl in flavors() {
            assert_eq!(bits(&products(kind, fl, &w, nb, &refs, 8)), want, "{kind:?} {fl:?}");
        }
    }
}

/// The self-test accepts the kernels as they are and refuses a kernel whose result is one bit off (plant 5: it would accept it).
#[test]
fn a77_iqn_self_test_accepts_good_and_refuses_broken() {
    let flip = |v: f32| f32::from_bits(v.to_bits() ^ 1);
    for kind in IqKind::ALL {
        for fl in flavors() {
            assert!(self_test(kind, fl), "{kind:?} {fl:?}: the self-test must pass");
            assert!(!self_test_with(kind, fl, &flip), "{kind:?} {fl:?}: a result one bit off must be refused");
        }
    }
    // a format whose smmla kernel fails keeps sdot; one whose kernels both fail keeps the plain layout
    assert_eq!(settle(Some(ArmFlavor::Mmla), |_| true), Some(ArmFlavor::Mmla));
    assert_eq!(settle(Some(ArmFlavor::Mmla), |f| f == ArmFlavor::Sdot), Some(ArmFlavor::Sdot));
    assert_eq!(settle(Some(ArmFlavor::Mmla), |_| false), None);
    assert_eq!(settle(Some(ArmFlavor::Sdot), |f| f == ArmFlavor::Mmla), None, "smmla is never tried when only sdot is allowed");
    assert_eq!(settle(Some(ArmFlavor::Sdot), |_| true), Some(ArmFlavor::Sdot));
    let mut asked = 0;
    assert_eq!(settle(None, |_| {
        asked += 1;
        true
    }), None);
    assert_eq!(asked, 0, "no self-test runs when the layout is not wanted");
}

/// Plant 6: the two activations of an `smmla` pair are very different (one is the other negated and shuffled) and each keeps its sums.
#[test]
fn a77_iqn_smmla_pairs_keep_their_activations() {
    if !flavors().contains(&ArmFlavor::Mmla) {
        return; // a CPU without i8mm (the Apple M1 of the CI): the smmla kernel cannot run here
    }
    for kind in IqKind::ALL {
        let nb = 2;
        let data = synthetic_rows(kind, 8, nb, 0x5151_0000 ^ kind as u64);
        let w = pack_group(kind, &data, nb);
        let acts = random_acts(kind, nb, 32, 61);
        let refs: Vec<&Act> = acts.iter().collect();
        let want = bits(&reference(kind, &data, nb, &acts));
        for n in [2usize, 4, 8, 32] {
            assert_eq!(bits(&products(kind, ArmFlavor::Mmla, &w, nb, &refs, n)), want, "{kind:?} smmla, pass of {n}");
        }
        // one activation with smmla allowed runs the sdot kernel
        assert_eq!(bits(&products(kind, ArmFlavor::Mmla, &w, nb, &refs, 1)), want, "{kind:?} smmla flavor, one activation");
    }
}

/// Plant 7: the 8 rows are different, and `out[k][r]` is row `r` (the kernel works in the lane order 0 1 4 5 2 3 6 7 of the stored form).
#[test]
fn a77_iqn_results_are_in_row_order() {
    for l in 0..8 {
        assert_eq!(PERM[PERM[l]], l, "the lane order is its own inverse");
    }
    for kind in IqKind::ALL {
        let data = synthetic_rows(kind, 8, 1, 0x0707_0000 ^ kind as u64);
        let w = pack_group(kind, &data, 1);
        let acts = random_acts(kind, 1, 1, 3);
        let want = reference(kind, &data, 1, &acts);
        for r in 0..8 {
            for q in 0..r {
                assert_ne!(want[0][r].to_bits(), want[0][q].to_bits(), "{kind:?}: the rows of this test must differ");
            }
        }
        for fl in flavors() {
            let got = products(kind, fl, &w, 1, &[&acts[0]], 1);
            for r in 0..8 {
                assert_eq!(got[0][r].to_bits(), want[0][r].to_bits(), "{kind:?} {fl:?} row {r}");
            }
        }
    }
}

/// Plant 8: the wide pass of 32 activations gives what four passes of 8 and 32 passes of 1 give, and what the generic path gives.
#[test]
fn a77_iqn_wide_pass_equals_passes_of_8() {
    for kind in IqKind::ALL {
        let nb = 2;
        let data = synthetic_rows(kind, 8, nb, 0x3232_0000 ^ kind as u64);
        let w = pack_group(kind, &data, nb);
        let acts = random_acts(kind, nb, 32, 71);
        let refs: Vec<&Act> = acts.iter().collect();
        let want = bits(&reference(kind, &data, nb, &acts));
        for fl in flavors() {
            let wide = bits(&products(kind, fl, &w, nb, &refs, 32));
            assert_eq!(wide, bits(&products(kind, fl, &w, nb, &refs, 8)), "{kind:?} {fl:?}: 32 against 4 x 8");
            assert_eq!(wide, want, "{kind:?} {fl:?}: 32 against the generic path");
        }
    }
}

/// The run-time choice (pure parts): OFF by default until the CI measures it, `BURITI_ARM_REPACK_IQ` turns it on, the off switches win,
/// a CPU without dotprod or `BURITI_NEON_MODE=legacy` never repacks (plant 9), `BURITI_NEON_MODE=dotprod` caps it at sdot.
#[test]
fn a77_iqn_selection_defaults_switches_and_legacy() {
    assert!(!wanted(false, None, false) && wanted(true, None, false), "the default is the constant");
    assert_eq!(wanted(DEFAULT_ON, None, false), DEFAULT_ON);
    assert!(wanted(false, Some("1"), false) && wanted(false, Some(" 1 "), false), "BURITI_ARM_REPACK_IQ=1 turns it on");
    assert!(!wanted(true, Some("0"), false), "BURITI_ARM_REPACK_IQ=0 turns it off");
    assert!(!wanted(false, Some("yes"), false) && wanted(true, Some("yes"), false), "any other value is the default");
    assert!(!wanted(true, Some("1"), true) && !wanted(true, None, true), "BURITI_NO_REPACK_IQ, BURITI_NO_REPACK and BURITI_FLOAT_ACT win");

    assert_eq!(choose_flavor(false, true, true), None, "not wanted");
    assert_eq!(choose_flavor(true, false, true), None, "no dotprod, BURITI_NEON_MODE=legacy or BURITI_FORCE_GENERIC: the plain kernels stay");
    assert_eq!(choose_flavor(true, false, false), None);
    assert_eq!(choose_flavor(true, true, false), Some(ArmFlavor::Sdot), "no i8mm (Apple M1) or capped: sdot");
    assert_eq!(choose_flavor(true, true, true), Some(ArmFlavor::Mmla));

    assert!(i8mm_allowed(None) && i8mm_allowed(Some("i8mm")) && i8mm_allowed(Some("")));
    assert!(!i8mm_allowed(Some("dotprod")) && !i8mm_allowed(Some(" DotProd ")) && !i8mm_allowed(Some("legacy")));

    // off ARM64 the production entry points never choose the layout (the x86-64 kernels of repack_iq.rs are the ones that run there)
    #[cfg(not(target_arch = "aarch64"))]
    {
        assert_eq!(flavor(), None);
        assert!(!can_run());
        for kind in IqKind::ALL {
            assert_eq!(enabled(kind), None);
        }
    }
}

/// The stored form the kernel reads is an existing form of `repack_iq.rs` with no correction: the block is `IqKind::bb` bytes.
#[test]
fn a77_iqn_the_arm_form_stores_no_correction() {
    assert_eq!(ARM_FORM, IqForm { lanes64: true, uact: false });
    for kind in IqKind::ALL {
        assert!(!kind.has_corr(ARM_FORM), "{kind:?}");
        assert_eq!(kind.bb_form(ARM_FORM), kind.bb(), "{kind:?}");
        assert_eq!(kind.bb() % 32, 0, "{kind:?}");
        let data = synthetic_rows(kind, 8, 3, 9);
        assert_eq!(pack_group(kind, &data, 3).len(), 3 * kind.bb(), "{kind:?}");
    }
}

#[test]
#[should_panic(expected = "repacked IQ group too short")]
fn a77_iqn_a_short_group_is_refused() {
    let kind = IqKind::Iq3S;
    let data = synthetic_rows(kind, 8, 2, 1);
    let w = pack_group(kind, &data, 2);
    let acts = random_acts(kind, 2, 1, 1);
    let mut o = [[0f32; 8]; 1];
    gemm::<1>(kind, ArmFlavor::Sdot, &w[..w.len() - 1], 2, &[&acts[0]], &mut o);
}

/// Teeth: each planted defect of the kernel changes at least one bit, in every format (so the tests above can fail on it).
#[test]
fn a77_iqn_planted_defects_are_caught() {
    let flip = |v: f32| f32::from_bits(v.to_bits() ^ 1);
    for kind in IqKind::ALL {
        let nb = 4;
        let data = synthetic_rows(kind, 8, nb, 0x7EE7_0000 ^ kind as u64);
        let acts = random_acts(kind, nb, 33, 13);
        for fl in flavors() {
            assert!(same(kind, fl, &data, nb, &acts), "{kind:?} {fl:?}: the baseline must be green");
            // 6 lives in the smmla kernel only
            for n in [1u32, 2, 3, 4, 7, 8] {
                assert!(!with_plant(n, || same(kind, fl, &data, nb, &acts)), "{kind:?} {fl:?}: planted defect {n} was not caught");
            }
            if fl == ArmFlavor::Mmla {
                assert!(!with_plant(6, || same(kind, fl, &data, nb, &acts)), "{kind:?}: planted defect 6 was not caught");
            }
            assert!(with_plant(5, || self_test_with(kind, fl, &flip)), "{kind:?} {fl:?}: plant 5 makes the self-test accept a broken kernel");
        }
    }
    assert_eq!(with_plant(9, || choose_flavor(true, false, false)), Some(ArmFlavor::Sdot), "plant 9 repacks on a CPU without dotprod");
}

/// One pass of the PLAIN kernels of `neon_ik.rs` (dotprod) over the 8 rows and `n` activations, the way the matmul calls them: one row at
/// a time, 8 activations per call, the tail one at a time.
fn plain_pass(kind: IqKind, data: &[u8], nb: usize, acts: &[&Act], n: usize) -> f32 {
    let (dtype, rb) = (kind.dtype(), nb * kind.src_block());
    let mut s = 0f32;
    for r in 0..8 {
        let row = &data[r * rb..(r + 1) * rb];
        let mut i = 0;
        while i + 8 <= n {
            let a: [&Act; 8] = std::array::from_fn(|k| acts[i + k]);
            // SAFETY: the caller checked dotprod (or the instructions are emulated)
            s += unsafe { super::super::neon_ik::dot_n_mode::<8>(Mode::Dotprod, dtype, row, a) }[0];
            i += 8;
        }
        while i < n {
            s += unsafe { super::super::neon_ik::dot_n_mode::<1>(Mode::Dotprod, dtype, row, [acts[i]]) }[0];
            i += 1;
        }
    }
    s
}

/// Micro-benchmark for the CI of ARM64 (ignored; `cargo test a77_iqn_bench_repack -- --ignored --nocapture`): the repacked kernels against
/// the plain ones on ONE group of 8 rows, one thread, best of 5. It is the time of a kernel on data that fits the cache, NOT the speed of a
/// model; off ARM64 the instructions are emulated and the numbers mean nothing (the test only proves that it runs).
#[test]
#[ignore]
fn a77_iqn_bench_repack() {
    if !flavors().contains(&ArmFlavor::Sdot) {
        println!("a77_iqn_bench_repack: no dotprod on this CPU, nothing to measure");
        return;
    }
    let real = cfg!(target_arch = "aarch64");
    let (nb, reps, rounds) = (8usize, if real { 300 } else { 1 }, if real { 5 } else { 1 });
    let best = |f: &mut dyn FnMut() -> f32| -> f64 {
        let mut b = f64::MAX;
        for _ in 0..rounds {
            let t = std::time::Instant::now();
            let mut s = 0f32;
            for _ in 0..reps {
                s += f();
            }
            std::hint::black_box(s);
            b = b.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        b
    };
    println!("a77_iqn_bench_repack ({}): ns per product (8 rows x {} columns x n activations), one thread", if real { "ARM64" } else { "EMULATED, not a speed" }, nb * 256);
    println!("format      n   plain(sdot)   repacked sdot   ratio   repacked smmla   ratio");
    for kind in IqKind::ALL {
        let data = synthetic_rows(kind, 8, nb, 5 ^ kind as u64);
        let w = pack_group(kind, &data, nb);
        let acts = random_acts(kind, nb, 32, 7);
        let refs: Vec<&Act> = acts.iter().collect();
        for n in [1usize, 8, 32] {
            let macs = (8 * nb * 256 * n) as f64;
            let plain = best(&mut || plain_pass(kind, &data, nb, &refs, n)) * 1e9 / macs;
            let sd = best(&mut || products(kind, ArmFlavor::Sdot, &w, nb, &refs[..n], n)[0][0]) * 1e9 / macs;
            let mm = if flavors().contains(&ArmFlavor::Mmla) && n >= 2 {
                let t = best(&mut || products(kind, ArmFlavor::Mmla, &w, nb, &refs[..n], n)[0][0]) * 1e9 / macs;
                format!("{t:>14.4}   {:>5.2}", plain / t)
            } else {
                "             -       -".to_string()
            };
            println!("{:<10} {n:>2} {plain:>13.4} {sd:>15.4}   {:>5.2} {mm}", format!("{:?}", kind.dtype()), plain / sd);
        }
    }
}
