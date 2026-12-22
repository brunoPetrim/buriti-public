//! Tests of the adaptive IQ layout (`repack_iq.rs`, round a38): bit-for-bit equality with the original kernels, sizes, planted bytes, the
//! self-test, the memory rule and the fit plan.

use super::*;
use crate::native::{
    kernels::Act,
    quant_ik::{dot, dot_reference},
    repack::Repacked,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn cpu_ok() -> bool {
    cpu_can()
}

/// Random rows with a finite f16 scale (1/32); `fill` forces every other byte.
fn rows(kind: IqKind, nrows: usize, nb: usize, rng: &mut Rng, fill: Option<u8>) -> Vec<u8> {
    let mut data = synthetic_rows(kind, nrows, nb, rng.next());
    if let Some(f) = fill {
        data.iter_mut().for_each(|b| *b = f);
        fix_scales(kind, &mut data);
    }
    data
}

fn input(n: usize, rng: &mut Rng, extreme: Option<f32>) -> Vec<f32> {
    match extreme {
        Some(v) => (0..n).map(|i| if i % 2 == 0 { v } else { -v }).collect(),
        None => (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * 1.7).collect(),
    }
}

/// Every activation count 1, 4 and 8 of group `g`: the bit patterns of `out[k][r]`.
fn run(rp: &Repacked, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
    let mut res = Vec::new();
    let mut i = 0;
    while i + 8 <= ac.len() {
        let mut o = [[0f32; 8]; 8];
        rp.gemm::<8>(g, std::array::from_fn(|k| &ac[i + k]), &mut o);
        res.extend(o.iter().map(|r| r.map(f32::to_bits)));
        i += 8;
    }
    while i + 4 <= ac.len() {
        let mut o = [[0f32; 8]; 4];
        rp.gemm::<4>(g, std::array::from_fn(|k| &ac[i + k]), &mut o);
        res.extend(o.iter().map(|r| r.map(f32::to_bits)));
        i += 4;
    }
    while i < ac.len() {
        let mut o = [[0f32; 8]; 1];
        rp.gemm::<1>(g, [&ac[i]], &mut o);
        res.push(o[0].map(f32::to_bits));
        i += 1;
    }
    res
}

/// The oracle: the scalar kernel of `quant_ik.rs` on the ORIGINAL layout, one row and one activation at a time.
fn oracle(kind: IqKind, data: &[u8], nb: usize, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
    let rb = nb * kind.src_block();
    ac.iter().map(|a| std::array::from_fn(|r| dot_reference::<1>(kind.dtype(), &data[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], [a])[0].to_bits())).collect()
}

/// The repacked results equal the original kernels' bit for bit, for 13 activations (8 + 4 + 1) of every format: random, all-ones,
/// all-zeros and patterned weights, and extreme activations. Planted defects 4, 5, 6 and 7 of `A38_IQSPEED` break it.
#[test]
fn a38_repacked_iq_equals_the_original_kernels_bit_for_bit() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA38_1234_5678 ^ kind as u64);
        for (trial, fill) in [None, None, None, Some(0xFFu8), Some(0x00), Some(0xAA), Some(0x55)].into_iter().enumerate() {
            let nb = 1 + trial % 4;
            let data = rows(kind, 16, nb, &mut rng, fill);
            let rp = Repacked::new_iq(kind, &data, 16, nb * 256).unwrap();
            assert_eq!(rp.size_bytes(), 2 * nb * kind.bb(), "{kind:?}: the size of the copy");
            let mut xs: Vec<Vec<f32>> = (0..9).map(|_| input(nb * 256, &mut rng, None)).collect();
            xs.extend([Some(127.0f32), Some(-127.0), Some(1.0), Some(0.0)].map(|e| input(nb * 256, &mut rng, e)));
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            let rb = nb * kind.src_block();
            for g in 0..2 {
                let got = run(&rp, g, &ac);
                let want = oracle(kind, &data, nb, g, &ac);
                assert_eq!(got, want, "{kind:?} trial {trial} group {g}: repacked differs from the original kernel");
                // the AVX2 kernel of the original layout agrees as well (so the three agree)
                for (k, a) in ac.iter().enumerate() {
                    for r in 0..8 {
                        let avx = dot::<1>(dtype, &data[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], [a])[0].to_bits();
                        assert_eq!(avx, want[k][r], "{kind:?} trial {trial} group {g} act {k} row {r}: original AVX2 vs scalar");
                    }
                }
            }
        }
    }
}

/// The wide pass of 32 activations equals four passes of 8 and the scalar kernel, slot by slot (planted defect 10 swaps two slots).
#[test]
fn a38_repacked_iq_wide_pass_equals_the_passes_of_eight() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA38_9999 ^ kind as u64);
        let nb = 2;
        let data = rows(kind, 16, nb, &mut rng, None);
        let rp = Repacked::new_iq(kind, &data, 16, nb * 256).unwrap();
        let ac: Vec<Act> = (0..32).map(|k| Act::new(dtype, &input(nb * 256, &mut rng, if k == 31 { Some(127.0) } else { None })).unwrap()).collect();
        for g in 0..2 {
            let mut wide = [[0f32; 8]; 32];
            rp.gemm_wide(g, std::array::from_fn(|k| &ac[k]), &mut wide);
            let got: Vec<[u32; 8]> = wide.iter().map(|r| r.map(f32::to_bits)).collect();
            assert_eq!(got, run(&rp, g, &ac), "{kind:?} group {g}: wide pass vs passes of 8");
            assert_eq!(got, oracle(kind, &data, nb, g, &ac), "{kind:?} group {g}: wide pass vs scalar");
        }
    }
}

/// The sizes of the layouts: every block is a multiple of 32 bytes, the extra memory is between 3% and 25%, the shapes that cannot be
/// repacked say so.
#[test]
fn a38_iq_layout_sizes_and_eligibility() {
    let want = [(IqKind::Iq1S, 480), (IqKind::Iq1M, 544), (IqKind::Iq2Xxs, 608), (IqKind::Iq2Xs, 736), (IqKind::Iq2S, 736), (IqKind::Iq3Xxs, 864), (IqKind::Iq3S, 928), (IqKind::Iq4Xs, 1120)];
    for (kind, bb) in want {
        assert_eq!(kind.bb(), bb, "{kind:?}");
        assert_eq!(kind.bb() % 32, 0, "{kind:?}: a multiple of 32 bytes");
        assert_eq!(kind.src_block(), kind.dtype().block().1, "{kind:?}: the plain block size");
        let ratio = kind.bb() as f64 / (8 * kind.src_block()) as f64;
        assert!((1.02..=1.25).contains(&ratio), "{kind:?}: ratio {ratio}");
        assert_eq!(IqKind::of(kind.dtype()), Some(kind));
        assert_eq!(sizes(kind.dtype(), 8, 256), Some((8 * kind.src_block(), kind.bb())));
        assert_eq!(sizes(kind.dtype(), 16, 512), Some((16 * 2 * kind.src_block(), 2 * 2 * kind.bb())));
        assert_eq!(sizes(kind.dtype(), 12, 256), None, "rows not a multiple of 8");
        assert_eq!(sizes(kind.dtype(), 8, 128), None, "columns not a multiple of 256");
        assert_eq!(sizes(kind.dtype(), 0, 256), None);
        assert!(Repacked::new_iq(kind, &[], 12, 256).is_none());
    }
    assert_eq!(sizes(Dtype::IQ3S, 8, 256), Some((880, 928)));
    for d in [Dtype::Q4K, Dtype::Q2K, Dtype::Q3K, Dtype::IQ4NL, Dtype::F16] {
        assert_eq!(IqKind::of(d), None, "{d:?}");
        assert_eq!(sizes(d, 8, 256), None, "{d:?}");
    }
    // the stream offsets stay inside the record
    for kind in IqKind::ALL {
        if let Some(o) = kind.sign_off() {
            assert!(o + 32 <= kind.rec(), "{kind:?}");
        }
    }
}

/// Teeth: bytes changed in the repacked copy must break the exact comparison.
#[test]
fn a38_planted_bytes_in_the_repacked_layout_are_caught() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0x0BAD_5EED_A38 ^ kind as u64);
        let nb = 2;
        let data = rows(kind, 8, nb, &mut rng, None);
        let ac: Vec<Act> = (0..9).map(|_| Act::new(dtype, &input(nb * 256, &mut rng, None)).unwrap()).collect();
        let want = oracle(kind, &data, nb, 0, &ac);
        let ok = |rp: &Repacked| run(rp, 0, &ac) == want;
        let fresh = || Repacked::new_iq(kind, &data, 8, nb * 256).unwrap();
        assert!(ok(&fresh()), "{kind:?}: control without defect");
        let (bb, d0) = (kind.bb(), kind.data_off());
        // the first byte of the index stream (row 0)
        let mut bad = fresh();
        bad.raw_bytes_mut()[d0] ^= 0xFF;
        assert!(!ok(&bad), "{kind:?}: a changed index was NOT detected");
        // the last record of the second block: rows 2 and 3 swapped in the first 8 bytes of the stream
        let mut bad = fresh();
        for e in 0..4 {
            bad.raw_bytes_mut().swap(bb + d0 + 7 * kind.rec() + 2 * 4 + e, bb + d0 + 7 * kind.rec() + 3 * 4 + e);
        }
        assert!(!ok(&bad), "{kind:?}: swapped bytes were NOT detected");
        // a sign stream: the first sign byte inverted
        if let Some(so) = kind.sign_off() {
            let mut bad = fresh();
            bad.raw_bytes_mut()[d0 + so] ^= 0xFF;
            assert!(!ok(&bad), "{kind:?}: an inverted sign byte was NOT detected");
        }
        // the scale of group 0 of row 0, and groups 3 and 4 swapped in the second block
        let mut bad = fresh();
        bad.raw_bytes_mut()[32] ^= 0x01;
        assert!(!ok(&bad), "{kind:?}: a changed scale was NOT detected");
        let mut bad = fresh();
        for r in 0..8 {
            bad.raw_bytes_mut().swap(bb + 32 + 3 * 8 + r, bb + 32 + 4 * 8 + r);
        }
        assert!(!ok(&bad), "{kind:?}: swapped scale groups were NOT detected");
        // the float factor of row 1
        let mut bad = fresh();
        bad.raw_bytes_mut()[4 + 3] ^= 0x40;
        assert!(!ok(&bad), "{kind:?}: a changed float factor was NOT detected");
        assert!(ok(&fresh()), "{kind:?}: control after the defects");
    }
}

/// The self-test passes on a CPU that can run the kernel and notices a kernel that gives one wrong bit (the fall back to the plain layout).
#[test]
fn a38_the_self_test_passes_and_notices_a_wrong_kernel() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        assert!(run_selftest(kind), "{kind:?}: the self-test must pass");
        TEST_IQ_BREAK.with(|b| b.set(true));
        let broken = run_selftest(kind);
        TEST_IQ_BREAK.with(|b| b.set(false));
        assert!(!broken, "{kind:?}: the self-test did NOT notice a wrong bit");
        assert!(run_selftest(kind), "{kind:?}: control after the defect");
        assert!(enabled_iq(kind) || switched_off(), "{kind:?}: enabled when nothing switches it off");
    }
}

/// The memory rule: the free RAM must hold the model, the extra memory and the margin (an eighth of the RAM, at least 1 GiB); a computer
/// that cannot keeps the plain layout. The extra memory of a mapped file is the growth only.
#[test]
fn a38_the_memory_rule() {
    const G: u64 = 1 << 30;
    // 16 GiB machine: margin 2 GiB
    assert_eq!(margin_bytes(16 * G), 2 * G);
    // 4 GiB machine: an eighth is 512 MiB, the floor of 1 GiB applies
    assert_eq!(margin_bytes(4 * G), G);
    let (model, extra) = (3 * G, G / 4);
    let need = model + extra + 2 * G;
    assert!(rule_allows(need, 16 * G, model, extra));
    assert!(!rule_allows(need - 1, 16 * G, model, extra), "one byte less than model + extra + margin must refuse");
    assert!(rule_allows(need + G, 16 * G, model, extra));
    // a small computer with a model that nearly fills it
    assert!(!rule_allows(3 * G, 4 * G, 2 * G, G / 2));
    assert!(rule_allows(5 * G, 4 * G, 2 * G, G / 2), "plenty of free RAM (a test number)");
    // overflow-proof
    assert!(!rule_allows(u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX));
    // extra memory
    assert_eq!(extra_bytes(880, 928, true), 48);
    assert_eq!(extra_bytes(880, 928, false), 928);
    assert_eq!(extra_bytes(1000, 900, true), 0);
}

/// The fit plan counts the extra memory of the layout in the weights, only where the loader would repack it (planted defect 9).
#[test]
fn a38_the_fit_plan_counts_the_extra_memory() {
    use crate::fit::{fit, Arch, EngineKind, Machine, ModelSpec, Processor};
    if !can_run() {
        return;
    }
    let arch = Arch::dense("t", 22, 4, 64, 2048);
    let spec = |extra: u64| ModelSpec { weights_bytes: 600 << 20, companion_bytes: 0, arch: Some(Arch { iq_extra_bytes: extra, ..arch.clone() }) };
    let big = Machine { ram_total_mb: 32 * 1024, ram_available_mb: Some(28 * 1024), gpu: None, reserved_mb: 0 };
    let none = fit(&spec(0), 2048, &big, EngineKind::Native, Processor::Cpu);
    let with = fit(&spec(100 << 20), 2048, &big, EngineKind::Native, Processor::Cpu);
    assert_eq!(with.weights_mb, none.weights_mb + 100, "100 MiB of extra memory on a machine with room");
    // llama.cpp never uses this layout
    let llama = fit(&spec(100 << 20), 2048, &big, EngineKind::Llama { gpu_layers: 0 }, Processor::Cpu);
    let llama0 = fit(&spec(0), 2048, &big, EngineKind::Llama { gpu_layers: 0 }, Processor::Cpu);
    assert_eq!(llama.weights_mb, llama0.weights_mb);
    // a small computer keeps the plain layout: nothing is added
    let small = Machine { ram_total_mb: 2048, ram_available_mb: Some(1500), gpu: None, reserved_mb: 0 };
    let a = fit(&spec(0), 2048, &small, EngineKind::Native, Processor::Cpu);
    let b = fit(&spec(100 << 20), 2048, &small, EngineKind::Native, Processor::Cpu);
    assert_eq!(a.weights_mb, b.weights_mb, "no room: the plain layout, no extra memory");
}

/// The extra memory of a file from its tensor list: only the IQ tensors that can be repacked count.
#[test]
fn a38_extra_memory_of_a_file() {
    // (dtype, rows, cols) of three layer tensors: an IQ3_S (8 rows x 256), an IQ2_XS of 16 rows x 512 and a Q4_K that does not count
    let t = [(Dtype::IQ3S, 8usize, 256usize), (Dtype::IQ2XS, 16, 512), (Dtype::Q4K, 8, 256), (Dtype::IQ2S, 12, 256)];
    let extra: u64 = t.iter().filter_map(|&(d, r, c)| sizes(d, r, c)).map(|(s, d)| (d - s) as u64).sum();
    assert_eq!(extra, (928 - 880) + (2 * 2 * 736 - 16 * 2 * 74) as u64);
}

/// Paired micro-benchmark, ONE thread, the plain kernels against the repacked layout, interleaved in this process, best of 7, 64 rows x 2048
/// columns, for 1, 4, 8 and 32 activations; Gmac/s. Run by the lead with the machine quiet:
/// `cargo test --bin buriti a38_iq_bench_repack -- --ignored --nocapture`
#[test]
#[ignore]
fn a38_iq_bench_repack() {
    use crate::native::kernels::{dot_row_q, dot_row_q_x4, dot_row_q_x8};
    use crate::native::quant_ik::dot_wide;
    if !cpu_ok() {
        return;
    }
    let (nrows, cols) = (64usize, 2048usize);
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA38_BE4C ^ kind as u64);
        let data = rows(kind, nrows, cols / 256, &mut rng, None);
        let rb = cols / 256 * kind.src_block();
        let rp = Repacked::new_iq(kind, &data, nrows, cols).unwrap();
        let acts: Vec<Act> = (0..32).map(|_| Act::new(dtype, &input(cols, &mut rng, None)).unwrap()).collect();
        let refs: Vec<&Act> = acts.iter().collect();
        let mut sink = 0f32;
        // [plain x1, rep x1, plain x4, rep x4, plain x8, rep x8, plain wide 32, rep wide 32]
        let mut best = [f64::MAX; 8];
        for _ in 0..7 {
            for slot in 0..8usize {
                let t0 = std::time::Instant::now();
                match slot {
                    0 => (0..nrows).for_each(|r| sink += dot_row_q(dtype, &data[r * rb..(r + 1) * rb], &acts[0])),
                    1 => (0..nrows / 8).for_each(|g| {
                        let mut o = [[0f32; 8]; 1];
                        rp.gemm::<1>(g, [&acts[0]], &mut o);
                        sink += o[0][3];
                    }),
                    2 => (0..nrows).for_each(|r| sink += dot_row_q_x4(dtype, &data[r * rb..(r + 1) * rb], std::array::from_fn(|k| &acts[k]))[3]),
                    3 => (0..nrows / 8).for_each(|g| {
                        let mut o = [[0f32; 8]; 4];
                        rp.gemm::<4>(g, std::array::from_fn(|k| &acts[k]), &mut o);
                        sink += o[3][3];
                    }),
                    4 => (0..nrows).for_each(|r| sink += dot_row_q_x8(dtype, &data[r * rb..(r + 1) * rb], std::array::from_fn(|k| &acts[k]))[7]),
                    5 => (0..nrows / 8).for_each(|g| {
                        let mut o = [[0f32; 8]; 8];
                        rp.gemm::<8>(g, std::array::from_fn(|k| &acts[k]), &mut o);
                        sink += o[7][3];
                    }),
                    6 => (0..nrows).for_each(|r| {
                        let mut out = [0f32; 32];
                        assert!(dot_wide(dtype, &data[r * rb..(r + 1) * rb], &refs, &mut out));
                        sink += out[31];
                    }),
                    _ => (0..nrows / 8).for_each(|g| {
                        let mut o = [[0f32; 8]; 32];
                        rp.gemm_wide(g, std::array::from_fn(|k| &acts[k]), &mut o);
                        sink += o[31][3];
                    }),
                }
                best[slot] = best[slot].min(t0.elapsed().as_secs_f64());
            }
        }
        let macs = (nrows * cols) as f64 / 1e9;
        let gm = |slot: usize, w: f64| w * macs / best[slot];
        println!(
            "{:7} x1 {:.2} -> {:.2}  x4 {:.2} -> {:.2}  x8 {:.2} -> {:.2}  x32 {:.2} -> {:.2} Gmac/s (plain -> repacked) [{sink}]",
            format!("{dtype:?}"),
            gm(0, 1.0),
            gm(1, 1.0),
            gm(2, 4.0),
            gm(3, 4.0),
            gm(4, 8.0),
            gm(5, 8.0),
            gm(6, 32.0),
            gm(7, 32.0)
        );
    }
}
