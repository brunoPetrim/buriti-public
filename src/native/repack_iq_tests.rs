//! Tests of the adaptive IQ layout (`repack_iq.rs`, round a38): bit-for-bit equality with the original kernels, sizes, planted bytes, the
//! self-test, the memory rule and the fit plan. Round a77 (`a77_iq_*`): the forms of `IqForm` (the bias on the activation with a stored
//! correction, 4 rows x 8 columns per vector) against the old form and the plain kernel; the tests of round a38 run over every form.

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

/// The pass of 32 activations of group `g` over the first 32 of `ac`.
fn run_wide(rp: &Repacked, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
    let mut wide = [[0f32; 8]; 32];
    rp.gemm_wide(g, std::array::from_fn(|k| &ac[k]), &mut wide);
    wide.iter().map(|r| r.map(f32::to_bits)).collect()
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
            let mut xs: Vec<Vec<f32>> = (0..9).map(|_| input(nb * 256, &mut rng, None)).collect();
            xs.extend([Some(127.0f32), Some(-127.0), Some(1.0), Some(0.0)].map(|e| input(nb * 256, &mut rng, e)));
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            let rb = nb * kind.src_block();
            for g in 0..2 {
                let want = oracle(kind, &data, nb, g, &ac);
                for form in IqForm::ALL {
                    let rp = Repacked::new_iq_form(kind, form, &data, 16, nb * 256).unwrap();
                    assert_eq!(rp.size_bytes(), 2 * nb * kind.bb_form(form), "{kind:?} {form:?}: the size of the copy");
                    assert_eq!(run(&rp, g, &ac), want, "{kind:?} {form:?} trial {trial} group {g}: repacked differs from the original kernel");
                }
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
        let ac: Vec<Act> = (0..32).map(|k| Act::new(dtype, &input(nb * 256, &mut rng, if k == 31 { Some(127.0) } else { None })).unwrap()).collect();
        for form in IqForm::ALL {
            let rp = Repacked::new_iq_form(kind, form, &data, 16, nb * 256).unwrap();
            for g in 0..2 {
                let got = run_wide(&rp, g, &ac);
                assert_eq!(got, run(&rp, g, &ac), "{kind:?} {form:?} group {g}: wide pass vs passes of 8");
                assert_eq!(got, oracle(kind, &data, nb, g, &ac), "{kind:?} {form:?} group {g}: wide pass vs scalar");
            }
        }
    }
}

/// The sizes of the layouts: every block is a multiple of 32 bytes, the extra memory is between 3% and 25% in the form of round a38 and
/// at most 30% with the correction of the unsigned activation (32 bytes per block of the grid formats), the shapes that cannot be repacked
/// say so.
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
        assert_eq!(sizes_form(kind.dtype(), 8, 256, IqForm::OLD), Some((8 * kind.src_block(), kind.bb())));
        assert_eq!(sizes_form(kind.dtype(), 16, 512, IqForm::OLD), Some((16 * 2 * kind.src_block(), 2 * 2 * kind.bb())));
        for form in IqForm::ALL {
            let grow = if form.uact && kind != IqKind::Iq4Xs { 32 } else { 0 };
            assert_eq!(kind.bb_form(form), bb + grow, "{kind:?} {form:?}");
            assert_eq!(kind.has_corr(form), grow != 0, "{kind:?} {form:?}");
            assert_eq!(sizes_form(kind.dtype(), 16, 512, form), Some((16 * 2 * kind.src_block(), 2 * 2 * (bb + grow))), "{kind:?} {form:?}");
            let ratio = kind.bb_form(form) as f64 / (8 * kind.src_block()) as f64;
            assert!((1.02..=1.30).contains(&ratio), "{kind:?} {form:?}: ratio {ratio}");
        }
        // what the loader and the fit plan are told is the form of this process
        assert_eq!(sizes(kind.dtype(), 16, 512), sizes_form(kind.dtype(), 16, 512, default_form()), "{kind:?}");
        assert_eq!(sizes(kind.dtype(), 12, 256), None, "rows not a multiple of 8");
        assert_eq!(sizes(kind.dtype(), 8, 128), None, "columns not a multiple of 256");
        assert_eq!(sizes(kind.dtype(), 0, 256), None);
        assert!(Repacked::new_iq(kind, &[], 12, 256).is_none());
    }
    assert_eq!(sizes_form(Dtype::IQ3S, 8, 256, IqForm::OLD), Some((880, 928)));
    assert_eq!(sizes_form(Dtype::IQ3S, 8, 256, IqForm::NEW), Some((880, 960)));
    assert_eq!(sizes_form(Dtype::IQ4XS, 8, 256, IqForm::NEW), Some((1088, 1120)), "IQ4_XS has no correction");
    // the defaults of round a77, when no variable of the environment changes them
    if std::env::var_os("BURITI_IQ_UACT").is_none() && std::env::var_os("BURITI_IQ_LANES").is_none() {
        assert_eq!(default_form(), IqForm::OLD); // 0.9.14: the new forms are opt-in until measured faster
    }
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
        for form in IqForm::ALL {
        let ok = |rp: &Repacked| run(rp, 0, &ac) == want;
        let fresh = || Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
        assert!(ok(&fresh()), "{kind:?}: control without defect");
        let (bb, d0) = (kind.bb_form(form), kind.data_off());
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
        // the correction of the unsigned activation: one bit of the first lane, in the second block
        if kind.has_corr(form) {
            let mut bad = fresh();
            bad.raw_bytes_mut()[bb + kind.corr_off()] ^= 0x01;
            assert!(!ok(&bad), "{kind:?} {form:?}: a changed correction was NOT detected");
        }
        assert!(ok(&fresh()), "{kind:?}: control after the defects");
        }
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
        let broken_forms = IqForm::ALL.map(|f| run_selftest_form(kind, f));
        TEST_IQ_BREAK.with(|b| b.set(false));
        assert!(!broken, "{kind:?}: the self-test did NOT notice a wrong bit");
        assert_eq!(broken_forms, [false; 4], "{kind:?}: the self-test of a form did NOT notice a wrong bit");
        assert_eq!(IqForm::ALL.map(|f| run_selftest_form(kind, f)), [true; 4], "{kind:?}: the self-test of every form must pass");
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
    let extra = |form: IqForm| -> u64 { t.iter().filter_map(|&(d, r, c)| sizes_form(d, r, c, form)).map(|(s, d)| (d - s) as u64).sum() };
    assert_eq!(extra(IqForm::OLD), (928 - 880) + (2 * 2 * 736 - 16 * 2 * 74) as u64);
    // the correction adds 32 bytes per block of 8 rows: 1 block and 4 blocks
    assert_eq!(extra(IqForm::NEW), extra(IqForm::OLD) + 32 + 4 * 32);
    assert_eq!(extra(IqForm { lanes64: true, uact: false }), extra(IqForm::OLD), "the layout of the lanes alone costs no memory");
}

/// Paired micro-benchmark, ONE thread, the plain kernels against the repacked layout in its four forms (round a77), interleaved in this
/// process, best of 7, the same data, 64 rows x 2048 columns, for 1, 4, 8 and 32 activations; Gmac/s. The columns of a line: the plain
/// kernel, then the forms in the order of `IqForm::ALL`: `old` (8 rows x 4 columns, bias on the weight: round a38), `8x4+ua` (bias on the
/// activation), `4x8` (4 rows x 8 columns, bias on the weight), `new` (both: the default). Run by the lead with the machine quiet:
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
    println!("Gmac/s, one thread, best of 7: plain | old | 8x4+ua | 4x8 | new   (form of this process: {:?})", default_form());
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA38_BE4C ^ kind as u64);
        let data = rows(kind, nrows, cols / 256, &mut rng, None);
        let rb = cols / 256 * kind.src_block();
        let rps: Vec<Repacked> = IqForm::ALL.iter().map(|&f| Repacked::new_iq_form(kind, f, &data, nrows, cols).unwrap()).collect();
        let acts: Vec<Act> = (0..32).map(|_| Act::new(dtype, &input(cols, &mut rng, None)).unwrap()).collect();
        let refs: Vec<&Act> = acts.iter().collect();
        let mut sink = 0f32;
        // best[n][v]: n = 0..4 for 1, 4, 8, 32 activations; v = 0 the plain kernel, 1..5 the forms
        let mut best = [[f64::MAX; 5]; 4];
        for _ in 0..7 {
            for n in 0..4usize {
                for v in 0..5usize {
                    let t0 = std::time::Instant::now();
                    if v == 0 {
                        match n {
                            0 => (0..nrows).for_each(|r| sink += dot_row_q(dtype, &data[r * rb..(r + 1) * rb], &acts[0])),
                            1 => (0..nrows).for_each(|r| sink += dot_row_q_x4(dtype, &data[r * rb..(r + 1) * rb], std::array::from_fn(|k| &acts[k]))[3]),
                            2 => (0..nrows).for_each(|r| sink += dot_row_q_x8(dtype, &data[r * rb..(r + 1) * rb], std::array::from_fn(|k| &acts[k]))[7]),
                            _ => (0..nrows).for_each(|r| {
                                let mut out = [0f32; 32];
                                assert!(dot_wide(dtype, &data[r * rb..(r + 1) * rb], &refs, &mut out));
                                sink += out[31];
                            }),
                        }
                    } else {
                        let rp = &rps[v - 1];
                        match n {
                            0 => (0..nrows / 8).for_each(|g| {
                                let mut o = [[0f32; 8]; 1];
                                rp.gemm::<1>(g, [&acts[0]], &mut o);
                                sink += o[0][3];
                            }),
                            1 => (0..nrows / 8).for_each(|g| {
                                let mut o = [[0f32; 8]; 4];
                                rp.gemm::<4>(g, std::array::from_fn(|k| &acts[k]), &mut o);
                                sink += o[3][3];
                            }),
                            2 => (0..nrows / 8).for_each(|g| {
                                let mut o = [[0f32; 8]; 8];
                                rp.gemm::<8>(g, std::array::from_fn(|k| &acts[k]), &mut o);
                                sink += o[7][3];
                            }),
                            _ => (0..nrows / 8).for_each(|g| {
                                let mut o = [[0f32; 8]; 32];
                                rp.gemm_wide(g, std::array::from_fn(|k| &acts[k]), &mut o);
                                sink += o[31][3];
                            }),
                        }
                    }
                    best[n][v] = best[n][v].min(t0.elapsed().as_secs_f64());
                }
            }
        }
        let macs = (nrows * cols) as f64 / 1e9;
        let line = |n: usize, w: f64| best[n].map(|t| format!("{:.2}", w * macs / t)).join(" | ");
        println!("{:7} x1  {}\n        x4  {}\n        x8  {}\n        x32 {}   [{sink}]", format!("{dtype:?}"), line(0, 1.0), line(1, 4.0), line(2, 8.0), line(3, 32.0));
    }
}

// ================================================================================================ round a77: the forms

/// The f16 bits of `2^-k` (k in 0..14).
fn f16_pow2_neg(k: usize) -> u16 {
    ((15 - k) as u16) << 10
}

/// Rows whose weights are as large as the format allows, all positive or all negative (`neg`), with the largest scales: the grid index
/// with the largest pair of neighbour bytes in every position (IQ1: the index and the delta of the wanted sign), every sign bit clear or set,
/// every scale field at its maximum; IQ4_XS: every nibble 0 (-127) or 15 (+113).
fn extreme_rows(kind: IqKind, nrows: usize, nb: usize, neg: bool) -> Vec<u8> {
    use crate::native::ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
    // the index whose `n` signed bytes have the largest pair of neighbours (what one `maddubs` lane adds), then the largest sum, times `sign`
    fn best(words: &[u64], n: usize, sign: i32) -> usize {
        let byte = |i: usize, j: usize| sign * ((words[i] >> (8 * j)) as u8 as i8 as i32);
        (0..words.len()).max_by_key(|&i| ((0..n / 2).map(|p| byte(i, 2 * p) + byte(i, 2 * p + 1)).max().unwrap(), (0..n).map(|j| byte(i, j)).sum::<i32>())).unwrap()
    }
    let g32 = |g: &[u32]| g.iter().map(|&v| v as u64).collect::<Vec<u64>>();
    let mut blk = vec![0u8; kind.src_block()];
    let sg: u8 = if neg { 0xFF } else { 0x00 };
    // the u32 of IQ3_XXS / IQ2_XXS: four 7-bit sign indices (0 = no sign, 127 = every sign) and the scale in the top 4 bits
    let aux: u32 = if neg { 0xFFFF_FFFF } else { 0xF000_0000 };
    match kind {
        IqKind::Iq3S => {
            let i = best(&g32(&IQ3S_GRID), 4, 1);
            blk[2..66].fill(i as u8);
            blk[66..74].fill(if i > 255 { 0xFF } else { 0 });
            blk[74..106].fill(sg);
            blk[106..110].fill(0xFF);
        }
        IqKind::Iq3Xxs => {
            let i = best(&g32(&IQ3XXS_GRID), 4, 1);
            blk[2..66].fill(i as u8);
            for c in 0..8 {
                blk[66 + 4 * c..70 + 4 * c].copy_from_slice(&aux.to_le_bytes());
            }
        }
        IqKind::Iq2Xxs => {
            let i = best(&IQ2XXS_GRID, 8, 1);
            for c in 0..8 {
                blk[2 + 8 * c..6 + 8 * c].fill(i as u8);
                blk[6 + 8 * c..10 + 8 * c].copy_from_slice(&aux.to_le_bytes());
            }
        }
        IqKind::Iq2Xs => {
            let i = best(&IQ2XS_GRID, 8, 1);
            let v = i as u16 | (if neg { 127u16 } else { 0 }) << 9;
            for j in 0..32 {
                blk[2 + 2 * j..4 + 2 * j].copy_from_slice(&v.to_le_bytes());
            }
            blk[66..74].fill(0xFF);
        }
        IqKind::Iq2S => {
            let i = best(&IQ2S_GRID, 8, 1);
            let h = (i >> 8) as u8 & 3;
            blk[2..34].fill(i as u8);
            blk[34..66].fill(sg);
            blk[66..74].fill(h | h << 2 | h << 4 | h << 6);
            blk[74..82].fill(0xFF);
        }
        IqKind::Iq1S => {
            let i = best(&IQ1S_GRID, 8, if neg { -1 } else { 1 });
            let h = ((i >> 8) & 7) as u16;
            let qh = h | h << 3 | h << 6 | h << 9 | 7 << 12 | (neg as u16) << 15;
            blk[2..34].fill(i as u8);
            for c in 0..8 {
                blk[34 + 2 * c..36 + 2 * c].copy_from_slice(&qh.to_le_bytes());
            }
        }
        IqKind::Iq1M => {
            let i = best(&IQ1S_GRID, 8, if neg { -1 } else { 1 });
            let nib = ((i >> 8) & 7) as u8 | (neg as u8) << 3;
            blk[0..32].fill(i as u8);
            blk[32..48].fill(nib | nib << 4);
            blk[48..56].fill(0xFF);
        }
        IqKind::Iq4Xs => {
            blk[2..8].fill(0xFF);
            blk[8..136].fill(if neg { 0x00 } else { 0xFF });
        }
    }
    let mut data: Vec<u8> = (0..nrows * nb).flat_map(|_| blk.iter().copied()).collect();
    fix_scales(kind, &mut data);
    data
}

/// Every form against the OLD form and the plain kernel, strict equality, for 1, 4, 8 and 32 activations (45 activations: the pass of 32,
/// five passes of 8, one of 4 and one single): random weights, patterned weights, a float factor of zero, and activations that are
/// random, +127 / -127 alternating, all ones and all zeros. Planted defects 1 to 5 of `A77_IQ` break it (6 the pass of 32).
#[test]
fn a77_iq_every_form_equals_the_old_form_and_the_plain_kernel() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_1234_5678 ^ kind as u64);
        for (trial, fill) in [None, None, None, Some(0xFFu8), Some(0x00), Some(0x5A)].into_iter().enumerate() {
            let nb = 1 + trial % 3;
            let mut data = rows(kind, 16, nb, &mut rng, fill);
            if trial == 2 && kind != IqKind::Iq1M {
                // a float factor of zero in the first block of every row
                for r in 0..16 {
                    let o = r * nb * kind.src_block();
                    data[o] = 0;
                    data[o + 1] = 0;
                }
            }
            let mut xs: Vec<Vec<f32>> = (0..41).map(|_| input(nb * 256, &mut rng, None)).collect();
            xs.extend([Some(127.0f32), Some(-127.0), Some(1.0), Some(0.0)].map(|e| input(nb * 256, &mut rng, e)));
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            let old = Repacked::new_iq_form(kind, IqForm::OLD, &data, 16, nb * 256).unwrap();
            for g in 0..2 {
                let want = oracle(kind, &data, nb, g, &ac);
                let (old1, old32) = (run(&old, g, &ac), run_wide(&old, g, &ac));
                assert_eq!(old1, want, "{kind:?} trial {trial} group {g}: the old form differs from the plain kernel");
                assert_eq!(old32[..], want[..32], "{kind:?} trial {trial} group {g}: the pass of 32 of the old form");
                for form in IqForm::ALL {
                    let rp = Repacked::new_iq_form(kind, form, &data, 16, nb * 256).unwrap();
                    assert_eq!(run(&rp, g, &ac), old1, "{kind:?} {form:?} trial {trial} group {g}: x8 / x4 / x1 differ from the old form");
                    assert_eq!(run_wide(&rp, g, &ac), old32, "{kind:?} {form:?} trial {trial} group {g}: the pass of 32 differs from the old form");
                }
            }
        }
    }
}

/// The weights at the extremes of each format (all positive and all negative, the largest scales) against activations that are all +127,
/// all -127, alternating and zero: the products sit as close to the saturation of `maddubs` as real bytes of the format allow, in every
/// form, and still equal the scalar kernel bit for bit. Planted defect 3 (the activation biased by 128) breaks it.
#[test]
fn a77_iq_extreme_weights_and_activations_stay_exact() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_E87E ^ kind as u64);
        let nb = 2;
        for neg in [false, true] {
            let data = extreme_rows(kind, 8, nb, neg);
            // the sign bits did what the test wants (IQ1 has no sign bits: the sign is in the grid word and the delta)
            if !matches!(kind, IqKind::Iq4Xs | IqKind::Iq1S | IqKind::Iq1M) {
                let w = weights_of(kind, &data[..kind.src_block()], 3);
                assert!(w.iter().all(|&v| v != 0 && (v < 0) == neg), "{kind:?} neg={neg}: every weight has the wanted sign");
            }
            let n = nb * 256;
            let mut xs: Vec<Vec<f32>> = vec![vec![3.5f32; n], vec![-3.5f32; n], input(n, &mut rng, Some(127.0)), vec![0f32; n]];
            // half of every block at +max and the other half at -max, then random ones up to the 32 of the wide pass
            xs.push((0..n).map(|i| if i % 256 < 128 { 2.0 } else { -2.0 }).collect());
            xs.extend((0..27).map(|_| input(n, &mut rng, None)));
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            assert!(ac[0].q.iter().all(|&q| q == 127) && ac[1].q.iter().all(|&q| q == -127), "{kind:?}: the activations sit at the ends");
            let want = oracle(kind, &data, nb, 0, &ac);
            for form in IqForm::ALL {
                let rp = Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
                assert_eq!(run(&rp, 0, &ac), want, "{kind:?} {form:?} neg={neg}: extreme weights, x8 / x4 / x1");
                assert_eq!(run_wide(&rp, 0, &ac), want, "{kind:?} {form:?} neg={neg}: extreme weights, the pass of 32");
            }
        }
    }
}

/// The bounds the unsigned activation relies on, read from the grids: the largest |weight| of each grid format is `ubias`, one `maddubs`
/// pair (`2 * 254 * B`) fits in an i16 for every grid format, four pairs (`8 * 254 * B`) fit for the formats that add four in i16, and
/// IQ4_XS (|w| = 127) does NOT fit, which is why it keeps `abs` / `sign` and has no correction.
#[test]
fn a77_iq_the_bounds_of_the_unsigned_activation() {
    use crate::native::ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL};
    let top64 = |g: &[u64]| g.iter().flat_map(|w| w.to_le_bytes()).map(|b| (b as i8 as i32).abs()).max().unwrap();
    let top32 = |g: &[u32]| g.iter().flat_map(|w| w.to_le_bytes()).map(|b| (b as i8 as i32).abs()).max().unwrap();
    let tops = [
        (IqKind::Iq1S, 8 * top64(&IQ1S_GRID) + 1),
        (IqKind::Iq1M, 8 * top64(&IQ1S_GRID) + 1),
        (IqKind::Iq2Xxs, top64(&IQ2XXS_GRID)),
        (IqKind::Iq2Xs, top64(&IQ2XS_GRID)),
        (IqKind::Iq2S, top64(&IQ2S_GRID)),
        (IqKind::Iq3Xxs, top32(&IQ3XXS_GRID)),
        (IqKind::Iq3S, top32(&IQ3S_GRID)),
    ];
    assert_eq!(UACT_BIAS, 127);
    let xu = 2 * UACT_BIAS; // the largest unsigned activation: 127 + 127
    for (kind, top) in tops {
        let b = ub(kind as u8) as i32;
        assert_eq!(top, b, "{kind:?}: the largest |weight| of the grid");
        assert!(2 * xu * b <= i16::MAX as i32, "{kind:?}: one pair of products ({}) saturates", 2 * xu * b);
        if sum4(kind as u8) {
            assert!(8 * xu * b <= i16::MAX as i32, "{kind:?}: four pairs in i16 ({}) saturate", 8 * xu * b);
        } else {
            assert!(4 * xu * b > i16::MAX as i32, "{kind:?}: two pairs would fit: the kernel could add them in i16");
        }
        assert!(kind.has_corr(IqForm::NEW) && !kind.has_corr(IqForm::OLD));
        // the i32 sums: a block of 256 weights with a scale byte of at most 127, and the correction
        assert!(256i64 * 127 * b as i64 * xu as i64 <= i32::MAX as i64 && 256i64 * 127 * b as i64 * 127 <= i32::MAX as i64, "{kind:?}");
    }
    assert_eq!((2 * xu * 62, 2 * xu * 43, 8 * xu * 15, 8 * xu * 9), (31496, 21844, 30480, 18288));
    let top4 = KVALUES_IQ4NL.iter().map(|&v| (v as i32).abs()).max().unwrap();
    assert_eq!((top4, ub(K_4XS)), (127, 0));
    assert!(2 * xu * top4 > i16::MAX as i32, "IQ4_XS would saturate with an unsigned activation");
    assert!(IqForm::ALL.iter().all(|&f| !IqKind::Iq4Xs.has_corr(f)));
}

/// The scalar decode used for the correction (`weights_of`) against the float reference of the format (`dequant_ref`, which follows
/// ggml): `value = d * scale of the group of 16 * weight` for every weight of random blocks.
#[test]
fn a77_iq_scalar_weights_equal_the_reference_dequantization() {
    use crate::native::quant_ik::dequant_ref;
    for kind in IqKind::ALL {
        if kind == IqKind::Iq4Xs {
            continue;
        }
        let mut rng = Rng(0xA77_DEC0DE ^ kind as u64);
        let sb = kind.src_block();
        let data = rows(kind, 1, 6, &mut rng, None);
        for blk in data.chunks_exact(sb) {
            let mut y = [0f32; 256];
            dequant_ref(kind.dtype(), blk, &mut y);
            let (mut sc, mut mn) = ([0i16; 16], [0i16; 16]);
            let d = scales_of(kind, blk, &mut sc, &mut mn);
            assert!(d != 0.0);
            for c in 0..8 {
                let w = weights_of(kind, blk, c);
                for j in 0..32 {
                    let want = d * sc[2 * c + j / 16] as f32 * w[j] as f32;
                    let got = y[32 * c + j];
                    assert!((got - want).abs() <= 1e-4 * (1.0 + want.abs()), "{kind:?} chunk {c} weight {j}: {got} against {want} (w = {})", w[j]);
                }
            }
        }
    }
}

/// The correction stored in a block is `127 * sum(scale of the group * sum of its 16 weights)` of ITS row, in the lane of that row (the
/// row itself in the 8 x 4 layout, its place in the order of the sums in the 4 x 8 layout), for every block; a form without the
/// correction has no such bytes. Planted defects 1 (the neighbour row) and 2 (no scale) break it.
#[test]
fn a77_iq_the_stored_correction_is_the_scaled_sum_of_the_weights_of_its_row() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let mut rng = Rng(0xA77_C088 ^ kind as u64);
        let nb = 3;
        let data = rows(kind, 8, nb, &mut rng, None);
        let sb = kind.src_block();
        for form in IqForm::ALL {
            let mut rp = Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
            let bbf = kind.bb_form(form);
            assert_eq!(rp.size_bytes(), nb * bbf, "{kind:?} {form:?}");
            if !kind.has_corr(form) {
                assert_eq!(bbf, kind.bb(), "{kind:?} {form:?}: no correction, no bytes");
                continue;
            }
            let raw = rp.raw_bytes_mut().to_vec();
            let mut distinct = std::collections::HashSet::new();
            for i in 0..nb {
                for r in 0..8 {
                    let blk = &data[(r * nb + i) * sb..(r * nb + i + 1) * sb];
                    let (mut sc, mut mn) = ([0i16; 16], [0i16; 16]);
                    scales_of(kind, blk, &mut sc, &mut mn);
                    let mut want = 0i64;
                    for c in 0..8 {
                        let w = weights_of(kind, blk, c);
                        for j in 0..32 {
                            want += sc[2 * c + j / 16] as i64 * w[j] as i64;
                        }
                    }
                    want *= 127;
                    let lane = if form.lanes64 { [0usize, 1, 4, 5, 2, 3, 6, 7][r] } else { r };
                    let o = i * bbf + kind.corr_off() + 4 * lane;
                    let got = i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                    assert_eq!(got as i64, want, "{kind:?} {form:?} block {i} row {r}: the stored correction");
                    distinct.insert(want);
                }
            }
            assert!(distinct.len() > 8, "{kind:?}: the rows of the test have different corrections (a swap would not show otherwise)");
        }
    }
}

/// Teeth for the new layout: bytes changed in a copy repacked with 4 rows x 8 columns and the stored correction must break the exact
/// comparison: the correction of two rows swapped, one byte of it changed, index (or nibble) bytes reversed, the two pieces of a step of
/// one row swapped (IQ3), the sign bytes of the two halves swapped, and the float factors of two lanes swapped.
#[test]
fn a77_iq_planted_bytes_in_the_new_layout_are_caught() {
    if !cpu_ok() {
        return;
    }
    let form = IqForm::NEW;
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0x0BAD_5EED_A77 ^ kind as u64);
        let nb = 2;
        let data = rows(kind, 8, nb, &mut rng, None);
        let ac: Vec<Act> = (0..32).map(|_| Act::new(dtype, &input(nb * 256, &mut rng, None)).unwrap()).collect();
        let want = oracle(kind, &data, nb, 0, &ac);
        let ok = |rp: &Repacked| run(rp, 0, &ac) == want && run_wide(rp, 0, &ac) == want;
        let fresh = || Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
        assert!(ok(&fresh()), "{kind:?}: control without defect");
        let (bb, d0, rec) = (kind.bb_form(form), kind.data_off(), kind.rec());
        if kind.has_corr(form) {
            let co = kind.corr_off();
            // the corrections of lanes 2 and 3 (rows 4 and 5) swapped in the first block
            let mut bad = fresh();
            for e in 0..4 {
                bad.raw_bytes_mut().swap(co + 2 * 4 + e, co + 3 * 4 + e);
            }
            assert!(!ok(&bad), "{kind:?}: swapped corrections were NOT detected");
            // the top byte of the correction of the last lane of the last block
            let mut bad = fresh();
            bad.raw_bytes_mut()[bb + co + 31] ^= 0x01;
            assert!(!ok(&bad), "{kind:?}: a changed correction was NOT detected");
        }
        // the first 8 index bytes of chunk 5 of the second block, reversed: other rows (IQ2, IQ1), other rows and pieces (IQ3), other
        // columns of one row (IQ4_XS)
        let mut bad = fresh();
        let o = bb + d0 + 5 * rec;
        bad.raw_bytes_mut()[o..o + 8].reverse();
        assert!(!ok(&bad), "{kind:?}: reversed index bytes were NOT detected");
        if matches!(kind, IqKind::Iq3S | IqKind::Iq3Xxs) {
            // the two pieces of step 1 of row 6 (half 1, row 2 of the half) of chunk 2 swapped
            let mut bad = fresh();
            let o = d0 + 2 * rec + 16 + 8 + 2 * 2;
            bad.raw_bytes_mut().swap(o, o + 1);
            assert!(!ok(&bad), "{kind:?}: swapped pieces were NOT detected");
        }
        if let Some(so) = kind.sign_off() {
            // the sign bytes of the two halves (rows 0..4 and 4..8) of step 3 of chunk 0 swapped
            let mut bad = fresh();
            for e in 0..4 {
                bad.raw_bytes_mut().swap(d0 + so + 3 * 8 + e, d0 + so + 3 * 8 + 4 + e);
            }
            assert!(!ok(&bad), "{kind:?}: swapped sign bytes were NOT detected");
        }
        // the float factors of lanes 1 and 2 (rows 1 and 4) swapped, with a different factor in every row
        if kind != IqKind::Iq1M {
            let mut own = data.clone();
            for r in 0..8 {
                for i in 0..nb {
                    let o = (r * nb + i) * kind.src_block();
                    own[o..o + 2].copy_from_slice(&f16_pow2_neg(3 + r).to_le_bytes());
                }
            }
            let want = oracle(kind, &own, nb, 0, &ac);
            let mut good = Repacked::new_iq_form(kind, form, &own, 8, nb * 256).unwrap();
            assert_eq!(run(&good, 0, &ac), want, "{kind:?}: control with a factor per row");
            for e in 0..4 {
                good.raw_bytes_mut().swap(4 + e, 2 * 4 + e);
            }
            assert_ne!(run(&good, 0, &ac), want, "{kind:?}: swapped float factors were NOT detected");
        }
        assert!(ok(&fresh()), "{kind:?}: control after the defects");
    }
}

/// The lanes of the 4 x 8 layout hold their own rows, without an oracle: eight rows with the SAME weights and the float factors
/// `2^-3, 2^-4, ...` give results that are exact powers of two of each other, `out[r] = out[0] * 2^-r`, in every form and for every
/// activation count. Planted defect 5 (the order of the sums is not undone) breaks it.
#[test]
fn a77_iq_the_rows_come_out_in_row_order() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        if kind == IqKind::Iq1M {
            continue; // its float factor is spread over four nibbles
        }
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_0DE2 ^ kind as u64);
        let (nb, sb) = (2, kind.src_block());
        let one = rows(kind, 1, nb, &mut rng, None);
        let mut data = Vec::new();
        for r in 0..8 {
            let mut row = one.clone();
            for i in 0..nb {
                row[i * sb..i * sb + 2].copy_from_slice(&f16_pow2_neg(3 + r).to_le_bytes());
            }
            data.extend(row);
        }
        let ac: Vec<Act> = (0..32).map(|_| Act::new(dtype, &input(nb * 256, &mut rng, None)).unwrap()).collect();
        for form in IqForm::ALL {
            let rp = Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
            for (name, got) in [("x8 / x4 / x1", run(&rp, 0, &ac)), ("x32", run_wide(&rp, 0, &ac))] {
                for (k, o) in got.iter().enumerate() {
                    let o0 = f32::from_bits(o[0]);
                    assert!(o0 != 0.0 && o0.is_finite(), "{kind:?} {form:?}: a result to compare");
                    for r in 0..8 {
                        let want = o0 * (0.5f32).powi(r as i32);
                        assert_eq!(o[r], want.to_bits(), "{kind:?} {form:?} {name} activation {k} row {r}: not the row of this lane");
                    }
                }
            }
        }
    }
}

/// The pass of 32 activations of every form equals the passes of 8, 4 and 1 of the same form and the scalar kernel, slot by slot, with a
/// different activation in every slot. Planted defect 6 (the pass of 32 of the new layout reads the next activation column) breaks it.
#[test]
fn a77_iq_wide_pass_of_every_form_equals_the_passes_of_eight() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let dtype = kind.dtype();
        let mut rng = Rng(0xA77_3232 ^ kind as u64);
        let nb = 3;
        let data = rows(kind, 8, nb, &mut rng, None);
        let ac: Vec<Act> = (0..32).map(|_| Act::new(dtype, &input(nb * 256, &mut rng, None)).unwrap()).collect();
        let want = oracle(kind, &data, nb, 0, &ac);
        for form in IqForm::ALL {
            let rp = Repacked::new_iq_form(kind, form, &data, 8, nb * 256).unwrap();
            let wide = run_wide(&rp, 0, &ac);
            assert_eq!(wide, run(&rp, 0, &ac), "{kind:?} {form:?}: the pass of 32 against the passes of 8");
            assert_eq!(wide, want, "{kind:?} {form:?}: the pass of 32 against the scalar kernel");
        }
    }
}

/// The self-test of every form accepts a good kernel and rejects one that gives a single wrong bit; and the two layouts really are
/// different bytes for the formats whose records change (IQ3, IQ4_XS), which is why the form travels with the copy.
#[test]
fn a77_iq_the_self_test_accepts_every_form_and_rejects_a_broken_kernel() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        for form in IqForm::ALL {
            assert!(run_selftest_form(kind, form), "{kind:?} {form:?}: the self-test must pass");
            TEST_IQ_BREAK.with(|b| b.set(true));
            let broken = run_selftest_form(kind, form);
            TEST_IQ_BREAK.with(|b| b.set(false));
            assert!(!broken, "{kind:?} {form:?}: the self-test did NOT notice a wrong bit");
            assert!(run_selftest_form(kind, form), "{kind:?} {form:?}: control after the defect");
        }
        if matches!(kind, IqKind::Iq3S | IqKind::Iq3Xxs | IqKind::Iq4Xs) {
            let mut rng = Rng(0xA77_F0F0 ^ kind as u64);
            let data = rows(kind, 8, 1, &mut rng, None);
            let (a, b) = (IqForm { lanes64: false, uact: false }, IqForm { lanes64: true, uact: false });
            let mut ra = Repacked::new_iq_form(kind, a, &data, 8, 256).unwrap();
            let mut rb = Repacked::new_iq_form(kind, b, &data, 8, 256).unwrap();
            assert_eq!(ra.size_bytes(), rb.size_bytes());
            assert_ne!(ra.raw_bytes_mut().to_vec(), rb.raw_bytes_mut().to_vec(), "{kind:?}: the two layouts have different bytes");
        }
    }
}

/// The size accounting equals the bytes really allocated, for every format, form and shape: `sizes_form` (what the loader's memory rule
/// and the fit plan add up), `bb_form` and `Repacked::size_bytes`; the growth of the unsigned activation is exactly 32 bytes per block of
/// 8 rows of a grid format and nothing for IQ4_XS; the layout of the lanes alone changes no size.
#[test]
fn a77_iq_size_accounting_equals_the_bytes_allocated() {
    if !cpu_ok() {
        return;
    }
    for kind in IqKind::ALL {
        let mut rng = Rng(0xA77_512E ^ kind as u64);
        for (nrows, nb) in [(8usize, 1usize), (16, 2), (24, 3)] {
            let data = rows(kind, nrows, nb, &mut rng, None);
            let mut by_form = Vec::new();
            for form in IqForm::ALL {
                let rp = Repacked::new_iq_form(kind, form, &data, nrows, nb * 256).unwrap();
                let (src, dst) = sizes_form(kind.dtype(), nrows, nb * 256, form).unwrap();
                assert_eq!(src, data.len(), "{kind:?}: the plain bytes");
                assert_eq!(dst, rp.size_bytes(), "{kind:?} {form:?} {nrows}x{nb}: the accounting against the allocation");
                assert_eq!(dst, nrows / 8 * nb * kind.bb_form(form), "{kind:?} {form:?}");
                by_form.push(dst);
            }
            let grow = if kind == IqKind::Iq4Xs { 0 } else { 32 * (nrows / 8 * nb) };
            assert_eq!(by_form, [by_form[0], by_form[0] + grow, by_form[0], by_form[0] + grow], "{kind:?} {nrows}x{nb}: the growth of each form");
            // the copy of this process (`new_iq`) and what `sizes` tells the loader agree
            let rp = Repacked::new_iq(kind, &data, nrows, nb * 256).unwrap();
            assert_eq!(sizes(kind.dtype(), nrows, nb * 256).unwrap().1, rp.size_bytes(), "{kind:?}: the form of this process");
        }
    }
}
