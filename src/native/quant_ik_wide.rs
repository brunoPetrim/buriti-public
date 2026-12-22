//! Prefill of the IQ formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS): one decode of each weight block for 16
//! tokens (up to 32) instead of 8 (round a32, ROADMAP item 135).
//!
//! These formats decode their weights through lookup grids and sign tables (about half of the work of a pass of 8 activations
//! in `quant_ik::x86::dot`), and the decode is the same for every activation. `matmat_mm` used to call the kernel with 8
//! activations per pass; here a pass takes `width` activations (default 32), so the decode is amortised over twice as many.
//! This pass works on the original layout (no extra memory, no change at load time; the adaptive repacked layout of `repack_iq.rs` has its
//! own pass of 32) and, since round a38, the grid formats use the unsigned weights of `quant_ik::ubias`. **The results are bit-identical** to the passes of
//! 8, 4 and 1: per activation the integer sum of a block is exact and the float step is the same operation in the same block order.
//!
//! `BURITI_IQ_WIDE=8|16|24|32` picks the activations per pass (read once per process; anything else gives the default 32);
//! `BURITI_NO_IQ_WIDE=1` returns to passes of 8 (diagnostic). Only x86-64 with AVX2/FMA/F16C (the other CPUs keep the
//! old path: `width` returns 8).
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use super::{
    gguf::Dtype,
    kernels::{dot_row_q_x8, Act},
    quant_ik::{dot_wide, plant},
};

/// Formats that have the wide kernel.
pub(super) fn supported(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::IQ4XS | Dtype::IQ3XXS | Dtype::IQ3S | Dtype::IQ2XXS | Dtype::IQ2XS | Dtype::IQ2S | Dtype::IQ1S | Dtype::IQ1M)
}

/// Activations per pass from the text of `BURITI_IQ_WIDE` and the verdict of `BURITI_NO_IQ_WIDE`.
pub(super) fn parse_width(v: Option<&str>, off: bool) -> usize {
    if off {
        return 8;
    }
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(w) if (8..=32).contains(&w) && w % 8 == 0 => w,
        // planted defect 6: any width from 1 to 32 is accepted
        Some(w) if plant(6) && (1..=32).contains(&w) => w,
        _ => 32,
    }
}

/// Activations per pass for this format on this CPU: 8 means "no wide pass" (the caller keeps its passes of 8).
pub(super) fn width(dtype: Dtype) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if supported(dtype) && super::quant_ik::has_avx2() {
            static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            return *V.get_or_init(|| {
                let off = std::env::var_os("BURITI_NO_IQ_WIDE").is_some_and(|v| !v.is_empty() && v != "0");
                parse_width(std::env::var("BURITI_IQ_WIDE").ok().as_deref(), off)
            });
        }
    }
    let _ = &dtype;
    8
}

/// One pass: `a.len()` activations (8, 16, 24 or 32) times `nr` rows. `row_of(j)` is row `j`; `put(k, j, v)` receives the
/// product of activation `k` of the pass with row `j`.
pub(super) fn pass<'a, R, P>(dtype: Dtype, a: &[&Act], nr: usize, row_of: &R, mut put: P)
where
    R: Fn(usize) -> &'a [u8],
    P: FnMut(usize, usize, f32),
{
    let m = a.len();
    assert!(m >= 8 && m % 8 == 0 && m <= 32);
    let p4 = plant(4);
    let mut out = [0f32; 32];
    for j in 0..nr {
        let row = row_of(j);
        if !dot_wide(dtype, row, a, &mut out[..m]) {
            // not applicable (no AVX2, other format): groups of 8, the same results
            let mut k = 0;
            while k + 8 <= m {
                let g: [&Act; 8] = std::array::from_fn(|q| a[k + q]);
                let r = dot_row_q_x8(dtype, row, g);
                out[k..k + 8].copy_from_slice(&r);
                k += 8;
            }
        }
        for k in 0..m {
            // planted defect 4: the last activation of the pass lands in the slot of the one before it
            let slot = if p4 && k == m - 1 { k - 1 } else { k };
            put(slot, j, out[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::kernels::{dot_row_q, dot_row_q_x4};

    const FORMATS: [Dtype; 8] = [Dtype::IQ4XS, Dtype::IQ3XXS, Dtype::IQ3S, Dtype::IQ2XXS, Dtype::IQ2XS, Dtype::IQ2S, Dtype::IQ1S, Dtype::IQ1M];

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
        #[cfg(target_arch = "x86_64")]
        {
            super::super::quant_ik::has_avx2()
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Random block bytes with a finite, small f16 scale (as in `quant_ik_tests.rs`).
    fn random_row(dtype: Dtype, nblocks: usize, rng: &mut Rng) -> Vec<u8> {
        let (_, bb) = dtype.block();
        let mut row: Vec<u8> = (0..nblocks * bb).map(|_| (rng.next() >> 11) as u8).collect();
        for blk in row.chunks_exact_mut(bb) {
            match dtype {
                // IQ1_M: the f16 lives in the top nibble of the four scale words (low nibble first)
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

    /// The wide kernel gives, for 8, 16, 24 and 32 activations, the bits of the one-activation kernel, of the 4-activation
    /// kernel and of the 8-activation kernel, in every one of the 8 formats (random weights, an odd number of blocks,
    /// ordinary and extreme activations).
    #[test]
    fn a32_iq_wide_equals_x8_x4_and_x1() {
        if !cpu_ok() {
            return;
        }
        for dtype in FORMATS {
            let mut rng = Rng(0xA32_0000_5EED ^ dtype as u64);
            for w in [8usize, 16, 24, 32] {
                for trial in 0..4 {
                    let nb = 1 + trial % 3;
                    let row = random_row(dtype, nb, &mut rng);
                    let acts: Vec<Act> = (0..w).map(|k| Act::new(dtype, &input(nb * 256, &mut rng, trial == 3 && k % 3 == 0)).unwrap()).collect();
                    let refs: Vec<&Act> = acts.iter().collect();
                    let mut out = vec![0f32; w];
                    assert!(dot_wide(dtype, &row, &refs, &mut out), "{dtype:?}: the wide kernel must apply here");
                    for k in 0..w {
                        let one = dot_row_q(dtype, &row, &acts[k]);
                        assert_eq!(out[k].to_bits(), one.to_bits(), "{dtype:?} width {w} trial {trial} act {k}: wide vs x1");
                    }
                    for g in 0..w / 8 {
                        let x8 = dot_row_q_x8(dtype, &row, std::array::from_fn(|q| &acts[8 * g + q]));
                        for q in 0..8 {
                            assert_eq!(out[8 * g + q].to_bits(), x8[q].to_bits(), "{dtype:?} width {w} trial {trial} act {}: wide vs x8", 8 * g + q);
                        }
                        for h in 0..2 {
                            let x4 = dot_row_q_x4(dtype, &row, std::array::from_fn(|q| &acts[8 * g + 4 * h + q]));
                            for q in 0..4 {
                                assert_eq!(out[8 * g + 4 * h + q].to_bits(), x4[q].to_bits(), "{dtype:?} width {w} trial {trial}: wide vs x4");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Formats without the wide kernel, and widths it does not take, are refused (so the caller keeps the old passes).
    #[test]
    fn a32_iq_wide_refuses_other_formats_and_widths() {
        let mut rng = Rng(0xA32_7);
        let acts: Vec<Act> = (0..16).map(|_| Act::new(Dtype::IQ3S, &input(256, &mut rng, false)).unwrap()).collect();
        let refs: Vec<&Act> = acts.iter().collect();
        let row = random_row(Dtype::IQ3S, 1, &mut rng);
        let mut out = vec![7f32; 16];
        assert!(!dot_wide(Dtype::Q4K, &row, &refs, &mut out));
        assert!(!dot_wide(Dtype::IQ4NL, &row, &refs, &mut out));
        assert!(!dot_wide(Dtype::Q2K, &row, &refs, &mut out));
        assert!(!dot_wide(Dtype::IQ3S, &row, &refs[..12], &mut out));
        assert!(!dot_wide(Dtype::IQ3S, &row, &refs[..0], &mut out));
        assert!(out.iter().all(|v| *v == 7.0), "a refused call must write nothing");
        for d in [Dtype::Q4K, Dtype::Q2K, Dtype::Q3K, Dtype::IQ4NL, Dtype::Q4_0] {
            assert!(!supported(d) && width(d) == 8, "{d:?}");
        }
    }

    /// `pass` hands every product to the right activation slot and row, for 3 widths, and equals the one-activation kernel.
    #[test]
    fn a32_iq_pass_maps_activations_and_rows() {
        let mut rng = Rng(0xA32_9);
        for dtype in [Dtype::IQ3S, Dtype::IQ2XS, Dtype::IQ1M] {
            let nb = 2;
            let rows: Vec<Vec<u8>> = (0..5).map(|_| random_row(dtype, nb, &mut rng)).collect();
            for w in [8usize, 16, 32] {
                let acts: Vec<Act> = (0..w).map(|_| Act::new(dtype, &input(nb * 256, &mut rng, false)).unwrap()).collect();
                let refs: Vec<&Act> = acts.iter().collect();
                let mut got = vec![vec![f32::NAN; 5]; w];
                let row_of = |j: usize| &rows[j][..];
                pass(dtype, &refs, 5, &row_of, |k, j, v| got[k][j] = v);
                for k in 0..w {
                    for j in 0..5 {
                        let want = dot_row_q(dtype, &rows[j], &acts[k]);
                        assert_eq!(got[k][j].to_bits(), want.to_bits(), "{dtype:?} width {w} act {k} row {j}");
                    }
                }
            }
        }
    }

    /// The width setting: 8, 16, 24 and 32 are taken, anything else gives 32 (measured best on IQ3_S and IQ2_S, level on IQ4_XS, D455), the off switch gives 8.
    #[test]
    fn a32_iq_width_setting() {
        assert_eq!(parse_width(None, false), 32);
        for (s, want) in [("8", 8), ("16", 16), ("24", 24), ("32", 32), (" 24 ", 24), ("7", 32), ("0", 32), ("12", 32), ("40", 32), ("x", 32), ("", 32)] {
            assert_eq!(parse_width(Some(s), false), want, "{s:?}");
        }
        assert_eq!(parse_width(Some("32"), true), 8);
        assert_eq!(parse_width(None, true), 8);
    }

    /// Paired micro-benchmark, ONE thread, passes of 8 against wide passes, interleaved in this process, best of 7, 64 rows x 2048
    /// columns, 32 activations (what the prefill batch gives); Gmac/s. Run by the lead with the machine quiet:
    /// `cargo test --bin buriti a32_iq_bench_wide -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn a32_iq_bench_wide() {
        if !cpu_ok() {
            return;
        }
        let (nrows, cols, nact) = (64usize, 2048usize, 32usize);
        for dtype in FORMATS {
            let mut rng = Rng(0xA32_B ^ dtype as u64);
            let rows: Vec<Vec<u8>> = (0..nrows).map(|_| random_row(dtype, cols / 256, &mut rng)).collect();
            let acts: Vec<Act> = (0..nact).map(|_| Act::new(dtype, &input(cols, &mut rng, false)).unwrap()).collect();
            let refs: Vec<&Act> = acts.iter().collect();
            let mut sink = 0f32;
            let mut best = [f64::MAX; 3]; // [x8 passes, wide 16, wide 32]
            for _ in 0..7 {
                for (slot, wd) in [(0usize, 8usize), (1, 16), (2, 32)] {
                    let t0 = std::time::Instant::now();
                    for row in &rows {
                        let mut out = [0f32; 32];
                        let mut k = 0;
                        while k + wd <= nact {
                            if wd == 8 {
                                let r = dot_row_q_x8(dtype, row, std::array::from_fn(|q| refs[k + q]));
                                sink += r[0];
                            } else {
                                assert!(dot_wide(dtype, row, &refs[k..k + wd], &mut out[..wd]));
                                sink += out[0];
                            }
                            k += wd;
                        }
                    }
                    best[slot] = best[slot].min(t0.elapsed().as_secs_f64());
                }
            }
            let macs = (nrows * cols * nact) as f64;
            println!("{dtype:?}: x8 {:.2}  wide16 {:.2}  wide32 {:.2} Gmac/s (sink {sink})", macs / best[0] / 1e9, macs / best[1] / 1e9, macs / best[2] / 1e9);
        }
    }
}
