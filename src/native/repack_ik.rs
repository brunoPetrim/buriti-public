//! Q2_K and Q3_K weights repacked into blocks of 8 interleaved rows, and the AVX2 kernel that multiplies them (task k10).
//!
//! **Results are bit-identical to `quant_ik::dot`** (the kernel of the original layout) for 1, 4 and 8 activations,
//! unlike the repacked Q4_K/Q6_K/Q4_0 layouts (D48, D52, D81), which change the float summation order. Why this one can
//! keep it: the integer sum of a block is exact whatever the order, and the float step of `quant_ik::dot` is a
//! sequence per (row, activation) over the blocks, `acc = acc + dx * (d * sum - dmin * summ)` with separate
//! multiplications (no fused multiply-add) and no horizontal float sum at the end. With one row per lane the kernel
//! runs exactly those operations, in the same order, lane-wise.
//!
//! Layout of a block of 8 rows x 256 columns (`BB2` = 672 bytes for Q2_K, `BB3` = 928 for Q3_K, both multiples of 32):
//!   Q2_K: [  0..16)  d    (f16 x 8, row order)      [ 16..32) dmin (f16 x 8)
//!         [ 32..160) sc/min bytes [group g 0..16][row 0..8] (low nibble = scale, high nibble = min, as in the file)
//!         [160..672) qs [half n 0..2][piece p 0..8][row 0..8][4 bytes] = bytes `32n + 4p ..` of the row's qs
//!   Q3_K: [  0..16)  d (f16 x 8)                    [ 16..32) padding
//!         [ 32..160) scales [group g 0..16][row 0..8] as i8, already shifted by -32
//!         [160..416) hmask [piece p 0..8][row 0..8][4 bytes] = bytes `4p ..` of the row's hmask
//!         [416..928) qs, as in Q2_K
//! A "chunk" `c` (32 elements, `c = 4n + j`) takes the 2-bit field `j` of the bytes `32n .. 32n+32` of qs (and, for
//! Q3_K, bit `c` of the hmask); its pieces `p = 0..8` are 4 consecutive elements each, and the pieces `0..4` (elements
//! 0..16 of the chunk) use scale group `2c`, the pieces `4..8` group `2c + 1`.
//!
//! Integer bounds (no overflow): `maddubs(w, x)` with w in 0..3 (Q2_K) or 0..7 (Q3_K, `w = q + 4 * hbit`, the true
//! weight is `w - 4`) and |x| <= 127 holds 2 products: <= 2*7*127 = 1778; the four pieces of a scale group are added
//! in i16: <= 7112 < 32767; `madd` with the scale (|sc| <= 32) gives <= 2*7112*32 per lane; per row and block the
//! total is <= 256*7*127*32 = 7.3e6, far from 2^31. The Q3_K offset is `-4 * sum_g sc[g] * bsum[g]` and the Q2_K
//! minimum term is `sum_g min[g] * bsum[g]`, both with `madd` over pairs of groups.

use super::{kernels::Act, quant_ik::q3k_scales};

/// Bytes of a block of 8 rows x 256 columns, repacked.
pub(super) const BB2: usize = 672;
pub(super) const BB3: usize = 928;
const OFF_SC: usize = 32;
const OFF2_QS: usize = 160;
const OFF3_HM: usize = 160;
const OFF3_QS: usize = 416;

/// Which of the two formats.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IkKind {
    Q2K,
    Q3K,
}

impl IkKind {
    /// Bytes of a block of one row in the original layout.
    pub(super) fn src_block(self) -> usize {
        match self {
            IkKind::Q2K => 84,
            IkKind::Q3K => 110,
        }
    }
    /// Bytes of a repacked block of 8 rows.
    pub(super) fn bb(self) -> usize {
        match self {
            IkKind::Q2K => BB2,
            IkKind::Q3K => BB3,
        }
    }
}

/// Is the repacking of this format enabled? `BURITI_NO_REPACK_Q2K` / `BURITI_NO_REPACK_Q3K` switch one off (diagnostic).
pub fn enabled_ik(k: IkKind) -> bool {
    #[cfg(test)]
    if super::repack::TEST_NEW_REPACK_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    static V: std::sync::OnceLock<[bool; 2]> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| {
        let set = |n: &str| std::env::var_os(n).is_some_and(|v| v != "0" && !v.is_empty());
        [!set("BURITI_NO_REPACK_Q2K"), !set("BURITI_NO_REPACK_Q3K")]
    });
    match k {
        IkKind::Q2K => v[0],
        IkKind::Q3K => v[1],
    }
}

/// Repacks 8 rows (`nb` blocks of 256 columns each) into `out` (one group, `nb * kind.bb()` bytes).
pub(super) fn repack_group_ik(kind: IkKind, rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    let (sb, bb) = (kind.src_block(), kind.bb());
    debug_assert_eq!(out.len(), nb * bb);
    for i in 0..nb {
        let o = &mut out[i * bb..(i + 1) * bb];
        let blks: [&[u8]; 8] = std::array::from_fn(|r| &rows[r][i * sb..(i + 1) * sb]);
        let (d_off, qs_src, qs_dst) = match kind {
            IkKind::Q2K => (80, 16, OFF2_QS),
            IkKind::Q3K => (108, 32, OFF3_QS),
        };
        for r in 0..8 {
            o[2 * r..2 * r + 2].copy_from_slice(&blks[r][d_off..d_off + 2]);
            if kind == IkKind::Q2K {
                o[16 + 2 * r..16 + 2 * r + 2].copy_from_slice(&blks[r][82..84]);
            }
        }
        match kind {
            IkKind::Q2K => {
                for g in 0..16 {
                    for r in 0..8 {
                        o[OFF_SC + g * 8 + r] = blks[r][g];
                    }
                }
            }
            IkKind::Q3K => {
                for r in 0..8 {
                    let sc = q3k_scales(&blks[r][96..108]);
                    for g in 0..16 {
                        o[OFF_SC + g * 8 + r] = sc[g] as i8 as u8;
                    }
                    for p in 0..8 {
                        o[OFF3_HM + p * 32 + r * 4..OFF3_HM + p * 32 + r * 4 + 4].copy_from_slice(&blks[r][4 * p..4 * p + 4]);
                    }
                }
            }
        }
        for n in 0..2 {
            for p in 0..8 {
                for r in 0..8 {
                    let to = qs_dst + (n * 8 + p) * 32 + r * 4;
                    o[to..to + 4].copy_from_slice(&blks[r][qs_src + 32 * n + 4 * p..qs_src + 32 * n + 4 * p + 4]);
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only planted defects of the kernel (CLAUDE.md principle 3): 1 = the minimum / offset term is dropped,
    /// 2 = the scale of the second group of every chunk is replaced by the first one's.
    pub(super) static PLANT_IK_KERNEL: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(target_arch = "x86_64")]
pub(in crate::native) mod x86 {
    use std::arch::x86_64::*;

    use super::*;

    /// 8 rows x `N` activations of one repacked group. `out[k][r]` = row `r` times activation `k`.
    ///
    /// # Safety
    /// The CPU must have AVX2, FMA and F16C; `w` must point to `nb` repacked blocks of the kind (`Q3` selects Q3_K);
    /// every activation must have at least `nb` blocks of `q` (256), `d` and `bsums` (16) (checked by the caller).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(in crate::native) unsafe fn gemm_ik<const N: usize, const Q3: bool>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        // test-only planted defect, read ONCE per call (a thread-local read in the loop is slow on windows-gnu: emulated TLS)
        #[cfg(test)]
        let plant = super::PLANT_IK_KERNEL.with(|p| p.get());
        let bb = if Q3 { BB3 } else { BB2 };
        let m3 = _mm256_set1_epi8(3);
        let m4 = _mm256_set1_epi8(4);
        let lo4 = _mm_set1_epi8(0x0F);
        let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
        let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
        let bsp: [*const i32; N] = std::array::from_fn(|k| a[k].bsums.as_ptr() as *const i32);
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            let blk = w.add(i * bb);
            let dv = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
            let scb = blk.add(OFF_SC);
            let (hm, qs) = if Q3 { (blk.add(OFF3_HM), blk.add(OFF3_QS)) } else { (blk, blk.add(OFF2_QS)) };
            let mut isum = [_mm256_setzero_si256(); N];
            for c in 0..8usize {
                let (n, j) = (c / 4, c % 4);
                let sh = _mm_cvtsi32_si128(2 * j as i32);
                for half in 0..2usize {
                    let mut wv = [_mm256_setzero_si256(); 4];
                    for p in 0..4 {
                        let pp = half * 4 + p;
                        let v = _mm256_loadu_si256(qs.add((n * 8 + pp) * 32) as *const __m256i);
                        let low = _mm256_and_si256(_mm256_srl_epi16(v, sh), m3);
                        wv[p] = if Q3 {
                            // bit `c` of every hmask byte moved to bit 2 (a 16-bit shift is enough: |c - 2| <= 5 keeps each
                            // byte's own bit in place for the mask 4), then masked to 0 or 4
                            let h = _mm256_loadu_si256(hm.add(pp * 32) as *const __m256i);
                            let moved = if c >= 2 { _mm256_srl_epi16(h, _mm_cvtsi32_si128(c as i32 - 2)) } else { _mm256_sll_epi16(h, _mm_cvtsi32_si128(2 - c as i32)) };
                            _mm256_or_si256(low, _mm256_and_si256(moved, m4))
                        } else {
                            low
                        };
                    }
                    // the scale of group `g`, once per row, as the i16 pair (sc, sc) in every 32-bit lane
                    let g = 2 * c + half;
                    #[cfg(test)]
                    let g = if plant == 2 { 2 * c } else { g };
                    let sc8 = _mm_loadl_epi64(scb.add(g * 8) as *const __m128i);
                    let sc32 = if Q3 { _mm256_cvtepi8_epi32(sc8) } else { _mm256_cvtepu8_epi32(_mm_and_si128(sc8, lo4)) };
                    let sv = _mm256_blend_epi16(sc32, _mm256_slli_epi32(sc32, 16), 0xAA);
                    for k in 0..N {
                        let xp = qp[k].add(i * 256 + 32 * c + 16 * half);
                        let mut t = _mm256_setzero_si256();
                        for p in 0..4 {
                            let x = _mm256_set1_epi32((xp.add(4 * p) as *const i32).read_unaligned());
                            t = _mm256_add_epi16(t, _mm256_maddubs_epi16(wv[p], x));
                        }
                        isum[k] = _mm256_add_epi32(isum[k], _mm256_madd_epi16(t, sv));
                    }
                }
            }
            // Q2_K: pairs (min[2p], min[2p+1]) per row; Q3_K: pairs (sc[2p], sc[2p+1]) per row
            let mut pairs = [_mm256_setzero_si256(); 8];
            for p in 0..8 {
                let g0 = _mm_loadl_epi64(scb.add(2 * p * 8) as *const __m128i);
                let g1 = _mm_loadl_epi64(scb.add((2 * p + 1) * 8) as *const __m128i);
                let (a0, a1) = if Q3 {
                    (_mm256_cvtepi8_epi32(g0), _mm256_cvtepi8_epi32(g1))
                } else {
                    (
                        _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(g0, 4), lo4)),
                        _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(g1, 4), lo4)),
                    )
                };
                pairs[p] = _mm256_blend_epi16(a0, _mm256_slli_epi32(a1, 16), 0xAA);
            }
            let dminv = if Q3 { _mm256_setzero_ps() } else { _mm256_cvtph_ps(_mm_loadu_si128(blk.add(16) as *const __m128i)) };
            for k in 0..N {
                let mut m = _mm256_setzero_si256();
                for p in 0..8 {
                    m = _mm256_add_epi32(m, _mm256_madd_epi16(pairs[p], _mm256_set1_epi32(bsp[k].add(i * 8 + p).read_unaligned())));
                }
                #[cfg(test)]
                let m = if plant == 1 { _mm256_setzero_si256() } else { m };
                let dx = _mm256_set1_ps(*dp[k].add(i));
                let t = if Q3 {
                    // sum - 4 * sum_g sc[g] * bsum[g] (exact integers), then `d * sum` (the original adds nothing else)
                    let s = _mm256_sub_epi32(isum[k], _mm256_slli_epi32(m, 2));
                    _mm256_mul_ps(dv, _mm256_cvtepi32_ps(s))
                } else {
                    _mm256_sub_ps(_mm256_mul_ps(dv, _mm256_cvtepi32_ps(isum[k])), _mm256_mul_ps(dminv, _mm256_cvtepi32_ps(m)))
                };
                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(dx, t));
            }
        }
        for k in 0..N {
            _mm256_storeu_ps(out[k].as_mut_ptr(), acc[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{gguf::Dtype, kernels::Act, repack::Repacked};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn dt(k: IkKind) -> Dtype {
        match k {
            IkKind::Q2K => Dtype::Q2K,
            IkKind::Q3K => Dtype::Q3K,
        }
    }

    fn cpu_ok() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Random rows with finite f16 scales (the same fixed 1/32 as the quant_ik tests); `fill` forces the quantized bytes.
    fn rows(kind: IkKind, nrows: usize, nb: usize, rng: &mut Rng, fill: Option<u8>) -> Vec<u8> {
        let sb = kind.src_block();
        let mut data: Vec<u8> = (0..nrows * nb * sb).map(|_| fill.unwrap_or((rng.next() >> 11) as u8)).collect();
        for blk in data.chunks_exact_mut(sb) {
            let set = |blk: &mut [u8], off: usize| blk[off..off + 2].copy_from_slice(&[0x00, 0x28]);
            match kind {
                IkKind::Q2K => {
                    set(blk, 80);
                    set(blk, 82);
                }
                IkKind::Q3K => set(blk, 108),
            }
        }
        data
    }

    fn input(n: usize, rng: &mut Rng, extreme: Option<f32>) -> Vec<f32> {
        match extreme {
            Some(v) => (0..n).map(|i| if i % 2 == 0 { v } else { -v }).collect(),
            None => (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * 1.7).collect(),
        }
    }

    /// Every activation count 1, 4 and 8 of group `g`: bit patterns of `out[k][r]`.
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

    /// The oracle: the scalar (generic) kernel of quant_ik.rs on the ORIGINAL layout, one row and one activation at a time.
    fn oracle(kind: IkKind, data: &[u8], nb: usize, g: usize, ac: &[Act]) -> Vec<[u32; 8]> {
        let rb = nb * kind.src_block();
        ac.iter()
            .map(|a| std::array::from_fn(|r| crate::native::quant_ik::dot_generic::<1>(dt(kind), &data[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], [a])[0].to_bits()))
            .collect()
    }

    /// Repacked results equal the original kernel's bit for bit, for 13 activations (8 + 4 + 1) of every kind: random,
    /// all-ones and all-zeros weights, and extreme activations.
    #[test]
    fn repacked_ik_equals_the_original_kernel_bit_for_bit() {
        if !cpu_ok() {
            return;
        }
        for kind in [IkKind::Q2K, IkKind::Q3K] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ kind as u64);
            for (trial, fill) in [None, None, None, Some(0xFFu8), Some(0x00), Some(0xAA)].into_iter().enumerate() {
                let nb = 1 + trial % 4;
                let data = rows(kind, 16, nb, &mut rng, fill);
                let rp = Repacked::new_ik(kind, &data, 16, nb * 256).unwrap();
                let mut xs: Vec<Vec<f32>> = (0..9).map(|_| input(nb * 256, &mut rng, None)).collect();
                xs.extend([Some(127.0f32), Some(-127.0), Some(1.0), Some(0.0)].map(|e| input(nb * 256, &mut rng, e)));
                let ac: Vec<Act> = xs.iter().map(|x| Act::new(dt(kind), x).unwrap()).collect();
                for g in 0..2 {
                    let got = run(&rp, g, &ac);
                    let want = oracle(kind, &data, nb, g, &ac);
                    assert_eq!(got, want, "{kind:?} trial {trial} group {g}: repacked differs from the original kernel");
                    // the AVX2 kernel of the original layout agrees as well (so the three agree)
                    let rb = nb * kind.src_block();
                    for (k, a) in ac.iter().enumerate() {
                        for r in 0..8 {
                            let avx = crate::native::quant_ik::dot::<1>(dt(kind), &data[(g * 8 + r) * rb..(g * 8 + r + 1) * rb], [a])[0].to_bits();
                            assert_eq!(avx, want[k][r], "{kind:?} trial {trial} group {g} act {k} row {r}: original AVX2 vs scalar");
                        }
                    }
                }
            }
        }
    }

    /// Paired micro-benchmark, ONE thread, original layout against repacked layout, interleaved in this process, best of 9,
    /// 512 rows x 2048 columns of random data (L2/L3 resident), for 1, 4 and 8 activations; Gmac/s:
    /// `cargo test --bin buriti bench_repack_ik -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_repack_ik() {
        use crate::native::{kernels::{dot_row_q, dot_row_q_x4, dot_row_q_x8}, repack::Kind32};
        if !cpu_ok() {
            return;
        }
        let (rows_n, cols) = (512usize, 2048usize);
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for (name, dtype, ik, k32) in [("Q2_K", Dtype::Q2K, Some(IkKind::Q2K), None), ("Q3_K", Dtype::Q3K, Some(IkKind::Q3K), None), ("IQ4_NL", Dtype::IQ4NL, None, Some(Kind32::Iq4Nl))] {
            let (data, rb) = match ik {
                Some(k) => (rows(k, rows_n, cols / 256, &mut rng, None), cols / 256 * k.src_block()),
                None => {
                    // IQ4_NL: blocks of 32, 18 bytes, f16 scale 1/32
                    let mut d: Vec<u8> = (0..rows_n * cols / 32 * 18).map(|_| (rng.next() >> 11) as u8).collect();
                    for b in d.chunks_exact_mut(18) {
                        b[0..2].copy_from_slice(&[0x00, 0x28]);
                    }
                    (d, cols / 32 * 18)
                }
            };
            let rp = match (ik, k32) {
                (Some(k), _) => Repacked::new_ik(k, &data, rows_n, cols).unwrap(),
                (_, Some(k)) => Repacked::new32(k, &data, rows_n, cols).unwrap(),
                _ => unreachable!(),
            };
            let acts: Vec<Act> = (0..8).map(|_| Act::new(dtype, &input(cols, &mut rng, None)).unwrap()).collect();
            let g8: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
            let g4: [&Act; 4] = std::array::from_fn(|i| &acts[i]);
            let mut sink = 0f32;
            let mut best = [f64::MAX; 6]; // [x1 orig, x1 rep, x4 orig, x4 rep, x8 orig, x8 rep]
            for _ in 0..9 {
                for (slot, width, rep) in [(0, 1, false), (1, 1, true), (2, 4, false), (3, 4, true), (4, 8, false), (5, 8, true)] {
                    let t0 = std::time::Instant::now();
                    if rep {
                        for g in 0..rows_n / 8 {
                            match width {
                                1 => {
                                    let mut o = [[0f32; 8]; 1];
                                    rp.gemm::<1>(g, [g8[0]], &mut o);
                                    sink += o[0][3];
                                }
                                4 => {
                                    let mut o = [[0f32; 8]; 4];
                                    rp.gemm::<4>(g, g4, &mut o);
                                    sink += o[3][3];
                                }
                                _ => {
                                    let mut o = [[0f32; 8]; 8];
                                    rp.gemm::<8>(g, g8, &mut o);
                                    sink += o[7][3];
                                }
                            }
                        }
                    } else {
                        for r in 0..rows_n {
                            let row = &data[r * rb..(r + 1) * rb];
                            sink += match width {
                                1 => dot_row_q(dtype, row, g8[0]),
                                4 => dot_row_q_x4(dtype, row, g4)[3],
                                _ => dot_row_q_x8(dtype, row, g8)[7],
                            };
                        }
                    }
                    best[slot] = best[slot].min(t0.elapsed().as_secs_f64());
                }
            }
            let macs = (rows_n * cols) as f64 / 1e9;
            let gm = |slot: usize, w: f64| w * macs / best[slot];
            println!(
                "{name:7} x1 {:.2} -> {:.2} ({:+.0}%)  x4 {:.2} -> {:.2} ({:+.0}%)  x8 {:.2} -> {:.2} ({:+.0}%) Gmac/s [{sink}]",
                gm(0, 1.0), gm(1, 1.0), 100.0 * (best[0] / best[1] - 1.0),
                gm(2, 4.0), gm(3, 4.0), 100.0 * (best[2] / best[3] - 1.0),
                gm(4, 8.0), gm(5, 8.0), 100.0 * (best[4] / best[5] - 1.0)
            );
        }
    }

    /// Eligibility: rows a multiple of 8, columns a multiple of 256.
    #[test]
    fn ik_eligibility_and_sizes() {
        for kind in [IkKind::Q2K, IkKind::Q3K] {
            assert_eq!(kind.bb() % 32, 0);
            assert_eq!(kind.bb(), 8 * kind.src_block() + if kind == IkKind::Q3K { 48 } else { 0 });
            assert!(Repacked::new_ik(kind, &[], 12, 256).is_none(), "rows not a multiple of 8");
            assert!(Repacked::new_ik(kind, &[0u8; 8 * 110], 8, 128).is_none(), "columns not a multiple of 256");
        }
    }

    /// Teeth: defects planted in the repacked bytes or in the kernel must break the exact comparison.
    #[test]
    fn ik_planted_defects_are_caught() {
        if !cpu_ok() {
            return;
        }
        for kind in [IkKind::Q2K, IkKind::Q3K] {
            let mut rng = Rng(0x0BAD_5EED_1234_5678 ^ kind as u64);
            let nb = 2;
            let data = rows(kind, 8, nb, &mut rng, None);
            let xs: Vec<Vec<f32>> = (0..9).map(|_| input(nb * 256, &mut rng, None)).collect();
            let ac: Vec<Act> = xs.iter().map(|x| Act::new(dt(kind), x).unwrap()).collect();
            let want = oracle(kind, &data, nb, 0, &ac);
            let ok = |rp: &Repacked| run(rp, 0, &ac) == want;
            let fresh = || Repacked::new_ik(kind, &data, 8, nb * 256).unwrap();
            assert!(ok(&fresh()), "{kind:?}: control without defect");
            let bb = kind.bb();
            let qs = if kind == IkKind::Q2K { OFF2_QS } else { OFF3_QS };
            // rows 2 and 3 swapped in one piece of the first block
            let mut bad = fresh();
            for e in 0..4 {
                bad.raw_bytes_mut().swap(qs + 2 * 4 + e, qs + 3 * 4 + e);
            }
            assert!(!ok(&bad), "{kind:?}: swapped rows were NOT detected");
            // scale groups 3 and 4 swapped for every row of the second block
            let mut bad = fresh();
            for r in 0..8 {
                bad.raw_bytes_mut().swap(bb + OFF_SC + 3 * 8 + r, bb + OFF_SC + 4 * 8 + r);
            }
            assert!(!ok(&bad), "{kind:?}: swapped scale groups were NOT detected");
            // pieces 1 and 5 swapped (two halves of a chunk)
            let mut bad = fresh();
            for e in 0..32 {
                bad.raw_bytes_mut().swap(qs + 32 + e, qs + 5 * 32 + e);
            }
            assert!(!ok(&bad), "{kind:?}: swapped pieces were NOT detected");
            if kind == IkKind::Q3K {
                // one high-bit piece of one row inverted
                let mut bad = fresh();
                for e in 0..4 {
                    bad.raw_bytes_mut()[OFF3_HM + 3 * 32 + 5 * 4 + e] ^= 0xFF;
                }
                assert!(!ok(&bad), "Q3K: inverted high bits were NOT detected");
            }
            // kernel defects (thread-local, so parallel tests are not disturbed)
            for plant in [1u8, 2] {
                PLANT_IK_KERNEL.with(|p| p.set(plant));
                let caught = !ok(&fresh());
                PLANT_IK_KERNEL.with(|p| p.set(0));
                assert!(caught, "{kind:?}: kernel defect {plant} was NOT detected");
            }
            assert!(ok(&fresh()), "{kind:?}: control after the defects");
        }
    }
}
