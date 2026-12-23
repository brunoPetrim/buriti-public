//! The IQ formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS) repacked into blocks of 8 interleaved rows, adaptively
//! (round a38, part P of `docs/specs/iq-and-arm.md`), and the AVX2 kernel that multiplies them.
//!
//! **Results are bit-identical to `quant_ik::dot`** (the kernels of the original layout) for 1, 4, 8 and 32 activations, the same rule as
//! `repack_ik.rs`: the integer sum of a block is exact whatever the order, the float step is `acc = acc + dx * (d * sum)` per (row,
//! activation) over the blocks in the same order, with separate multiplications (no fused multiply-add) and no horizontal float sum, and
//! with one row per lane the kernel runs exactly those operations lane-wise.
//!
//! What the layout buys. The original kernel decodes one row at a time: per block 8 scales unpacked by scalar code, 8 chunks of grid
//! lookups and sign masks built with `set_epi64x`, a horizontal integer sum and a scalar float step. Here the indices, signs and scales
//! of 8 rows sit side by side: the scales of a chunk are one 8-byte load for the 8 rows, the grid words of 8 rows come from ONE gather,
//! the sign expansion of 8 rows is one shuffle, the integer sums of the 8 rows are already in 8 lanes (no horizontal sum) and the float
//! step is one vector operation for 8 rows. What it does not buy: the product with the activation costs the same per weight. The gain is
//! therefore in the decode side (generation, small batches); it was NOT measured when this was written (no compiler in the round): see the
//! single constant [`DEFAULT_ON`] and the benchmark `a38_iq_bench_repack`.
//!
//! The unsigned weights: the weights of a grid format are `grid * sign` in `[-B, B]` (`quant_ik::ubias`); the kernel builds `w + B` as
//! unsigned bytes and takes the offset back through the sums of 16 activations (`Act::bsums`), exactly like the plain kernels of this round.
//! IQ4_XS keeps the signed form (`abs` / `sign`), its codebook reaches -127.
//!
//! Layout of a block of 8 rows x 256 columns (`IqKind::bb`), every stream is `[stream index][row 0..8]` (rows are the lanes):
//!   [  0..32)       d: f32 x 8, the float factor of the block of each row exactly as `quant_ik::scales` returns it
//!   [ 32..32+8*NG)  scales: i8 `[group g][row]`; NG = 8 (one scale per chunk of 32: IQ1_S, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS) or
//!                   16 (one per 16: IQ1_M, IQ2_XS, IQ2_S)
//!   then 8 chunk records of 32 columns, `IqKind::rec` bytes each:
//!     IQ3_S    idx `[piece 0..8][row]` (bits 0..7 of the 9-bit grid index), qh `[row]` (bit p = bit 8 of piece p), signs `[l 0..4][row]`
//!     IQ3_XXS  idx `[piece 0..8][row]`, signs `[l 0..4][row]` (the 7-bit sign index already turned into the 8-bit sign byte)
//!     IQ2_XXS  idx `[l 0..4][row]`, signs `[l][row]` (turned into the sign byte)
//!     IQ2_XS / IQ2_S  idx `[l][row]` (low 8 bits), qh `[row]` (2 bits per l), signs `[l][row]` (IQ2_XS: turned into the sign byte)
//!     IQ1_S / IQ1_M  idx `[l][row]` (low 8 bits), qh `[row]` as the u16 of the file (the three high bits of each index and the delta signs)
//!     IQ4_XS   qs `[piece 0..4][row][4 bytes]` (the low nibbles are the pieces 0..4 of the chunk, the high nibbles the pieces 4..8)
//! A piece is 4 consecutive columns; a grid index of IQ3 is one piece (a 32-bit grid word), an index of IQ2 / IQ1 is two pieces (a 64-bit
//! grid word, fetched with two gathers).
//!
//! Memory and the switch. The repacked copy replaces the original (the pages of a mapped file are released, as for every repack), but the
//! copy is larger by 3% (IQ4_XS) to 24% (IQ2_XS). The loader asks [`rule_allows`] before it repacks a model: the free RAM must hold the
//! model, the extra memory and a margin, otherwise the model keeps the plain layout (which works with little memory). The extra memory is
//! printed in the log of the load and counted in the fit plan (`fit.rs`, `Arch::iq_extra_bytes`). `BURITI_NO_REPACK_IQ=1` turns the layout
//! off (diagnostic, environment only, read once). A self-test at the first use compares the kernel with the plain one on a small matrix and
//! falls back to the plain layout if they differ.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use super::{
    ggml_tables::KSIGNS_IQ2XS,
    gguf::Dtype,
    kernels::Act,
    quant_ik::{plant38, scales, T_IQ1M, T_IQ1S, T_IQ2S, T_IQ2XS, T_IQ2XXS, T_IQ3S, T_IQ3XXS, T_IQ4XS},
};

/// Is the adaptive IQ layout on when nothing says otherwise? The kernel was written without a compiler in the round and its speed was not
/// measured; the lead flips this one line (or sets `BURITI_REPACK_IQ=1` to force it on) after `a38_iq_bench_repack` and the paired runs.
const DEFAULT_ON: bool = true;

/// Which of the formats.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum IqKind {
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Xs,
}

pub(super) const K_1S: u8 = IqKind::Iq1S as u8;
pub(super) const K_1M: u8 = IqKind::Iq1M as u8;
pub(super) const K_2XXS: u8 = IqKind::Iq2Xxs as u8;
pub(super) const K_2XS: u8 = IqKind::Iq2Xs as u8;
pub(super) const K_2S: u8 = IqKind::Iq2S as u8;
pub(super) const K_3XXS: u8 = IqKind::Iq3Xxs as u8;
pub(super) const K_3S: u8 = IqKind::Iq3S as u8;
pub(super) const K_4XS: u8 = IqKind::Iq4Xs as u8;

pub(super) const fn kind_of(k: u8) -> IqKind {
    match k {
        K_1S => IqKind::Iq1S,
        K_1M => IqKind::Iq1M,
        K_2XXS => IqKind::Iq2Xxs,
        K_2XS => IqKind::Iq2Xs,
        K_2S => IqKind::Iq2S,
        K_3XXS => IqKind::Iq3Xxs,
        K_3S => IqKind::Iq3S,
        _ => IqKind::Iq4Xs,
    }
}

impl IqKind {
    pub const ALL: [IqKind; 8] = [IqKind::Iq1S, IqKind::Iq1M, IqKind::Iq2Xxs, IqKind::Iq2Xs, IqKind::Iq2S, IqKind::Iq3Xxs, IqKind::Iq3S, IqKind::Iq4Xs];

    pub fn of(d: Dtype) -> Option<IqKind> {
        Some(match d {
            Dtype::IQ1S => IqKind::Iq1S,
            Dtype::IQ1M => IqKind::Iq1M,
            Dtype::IQ2XXS => IqKind::Iq2Xxs,
            Dtype::IQ2XS => IqKind::Iq2Xs,
            Dtype::IQ2S => IqKind::Iq2S,
            Dtype::IQ3XXS => IqKind::Iq3Xxs,
            Dtype::IQ3S => IqKind::Iq3S,
            Dtype::IQ4XS => IqKind::Iq4Xs,
            _ => return None,
        })
    }

    pub const fn dtype(self) -> Dtype {
        match self {
            IqKind::Iq1S => Dtype::IQ1S,
            IqKind::Iq1M => Dtype::IQ1M,
            IqKind::Iq2Xxs => Dtype::IQ2XXS,
            IqKind::Iq2Xs => Dtype::IQ2XS,
            IqKind::Iq2S => Dtype::IQ2S,
            IqKind::Iq3Xxs => Dtype::IQ3XXS,
            IqKind::Iq3S => Dtype::IQ3S,
            IqKind::Iq4Xs => Dtype::IQ4XS,
        }
    }

    /// Bytes of a block of one row in the original layout.
    pub(super) const fn src_block(self) -> usize {
        match self {
            IqKind::Iq1S => 50,
            IqKind::Iq1M => 56,
            IqKind::Iq2Xxs => 66,
            IqKind::Iq2Xs => 74,
            IqKind::Iq2S => 82,
            IqKind::Iq3Xxs => 98,
            IqKind::Iq3S => 110,
            IqKind::Iq4Xs => 136,
        }
    }

    /// Scale groups stored per block: 8 (one per chunk) or 16 (one per 16 columns).
    pub(super) const fn ng(self) -> usize {
        match self {
            IqKind::Iq2Xs | IqKind::Iq2S | IqKind::Iq1M => 16,
            _ => 8,
        }
    }

    /// Bytes of one chunk record (32 columns of 8 rows).
    pub(super) const fn rec(self) -> usize {
        match self {
            IqKind::Iq3S => 104,
            IqKind::Iq3Xxs => 96,
            IqKind::Iq2Xxs => 64,
            IqKind::Iq2Xs | IqKind::Iq2S => 72,
            IqKind::Iq1S | IqKind::Iq1M => 48,
            IqKind::Iq4Xs => 128,
        }
    }

    /// Offset of the data (the first chunk record) inside a block of 8 rows.
    pub(super) const fn data_off(self) -> usize {
        32 + self.ng() * 8
    }

    /// Bytes of a repacked block of 8 rows x 256 columns (a multiple of 32).
    pub(super) const fn bb(self) -> usize {
        self.data_off() + 8 * self.rec()
    }

    /// Offset, inside a chunk record, of the stream of sign bytes (formats with signs).
    pub(super) const fn sign_off(self) -> Option<usize> {
        match self {
            IqKind::Iq3S => Some(72),
            IqKind::Iq3Xxs => Some(64),
            IqKind::Iq2Xxs => Some(32),
            IqKind::Iq2Xs | IqKind::Iq2S => Some(40),
            _ => None,
        }
    }
}

/// The unsigned bias of the format (0 for IQ4_XS: it keeps the signed form).
const fn ub(k: u8) -> i16 {
    super::quant_ik::ubias(kind_of(k).dtype() as u8)
}

/// Do four pieces added in i16 stay below 32767? Weights `w + B` of at most 30 (IQ3_S) or 18 (IQ1): 4 pieces x 2 products x 30 x 127 = 30480.
const fn sum4(k: u8) -> bool {
    matches!(kind_of(k), IqKind::Iq3S | IqKind::Iq1S | IqKind::Iq1M)
}

// ------------------------------------------------------------------------------------------------ switch, memory rule, sizes

/// Test-only: switches the IQ layout off at run time (the environment variable is read once per process).
#[cfg(test)]
pub(crate) static TEST_IQ_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// Test-only: makes the repacked kernel give a wrong answer ON THIS THREAD, to prove that the self-test notices (a thread-local, so the
    /// tests that run beside it are not disturbed).
    pub(super) static TEST_IQ_BREAK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `BURITI_NO_REPACK_IQ=1` (diagnostic, environment only, read once) keeps every IQ tensor in the plain layout; `BURITI_REPACK_IQ=1`
/// forces the layout on when [`DEFAULT_ON`] is false.
fn switched_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let set = |n: &str| std::env::var_os(n).is_some_and(|v| v != "0" && !v.is_empty());
        set("BURITI_NO_REPACK_IQ") || (!DEFAULT_ON && !set("BURITI_REPACK_IQ"))
    })
}

/// Can this CPU run the kernel at all (AVX2, FMA and F16C, and the generic path not forced)?
fn cpu_can() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        super::quant_ik::has_avx2()
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Is the repacked layout of this format allowed in this process: not switched off, the CPU can run it and the self-test passed.
pub fn enabled_iq(kind: IqKind) -> bool {
    #[cfg(test)]
    if TEST_IQ_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    if switched_off() || !cpu_can() {
        return false;
    }
    static OK: [std::sync::OnceLock<bool>; 8] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    *OK[kind as usize].get_or_init(|| {
        let ok = run_selftest(kind);
        if !ok {
            eprintln!("[native] IQ repack self-test failed for {:?}: this format keeps the plain layout", kind.dtype());
        }
        ok
    })
}

/// Margin the free RAM must keep after the model and the extra memory (bytes): an eighth of the RAM, at least 1 GiB.
pub fn margin_bytes(total: u64) -> u64 {
    let margin = (total / 8).max(1 << 30);
    // planted defect 8: no margin
    if plant38(8) {
        0
    } else {
        margin
    }
}

/// The memory rule (pure): the free RAM must hold the model (`model`), the extra memory of the repacked layout (`extra`) and the margin.
/// A computer that cannot keep the margin keeps the plain layout.
pub fn rule_allows(free: u64, total: u64, model: u64, extra: u64) -> bool {
    free >= model.saturating_add(extra).saturating_add(margin_bytes(total))
}

/// The extra memory of repacking `src` bytes of IQ tensors into `dst` bytes: the pages of a mapped file are released tensor by tensor,
/// so only the growth stays; an in-memory model keeps both copies.
pub fn extra_bytes(src: u64, dst: u64, mapped: bool) -> u64 {
    if mapped {
        dst.saturating_sub(src)
    } else {
        dst
    }
}

/// Sizes of one tensor, `(bytes of the plain layout, bytes of the repacked layout)`, when it can be repacked (an IQ format, rows a multiple of
/// 8, columns a multiple of 256). Pure: it does not look at the CPU or the switches (the fit plan asks the CPU separately, `can_run`).
pub fn sizes(dtype: Dtype, rows: usize, cols: usize) -> Option<(usize, usize)> {
    let k = IqKind::of(dtype)?;
    if rows == 0 || rows % 8 != 0 || cols == 0 || cols % 256 != 0 {
        return None;
    }
    let nb = cols / 256;
    Some((rows * nb * k.src_block(), rows / 8 * nb * k.bb()))
}

/// Will the layout be used on this machine (CPU and switch; the self-test is run by the loader)? For the fit plan.
pub fn can_run() -> bool {
    !switched_off() && cpu_can()
}

/// Free and total RAM in bytes (0 when it cannot be read: the rule then refuses).
pub fn ram_now() -> (u64, u64) {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    (crate::memavail::available_bytes(&sys), sys.total_memory())
}

/// Test/diagnostic hook for `fit.rs`: the plan counts the extra memory of the layout only when this is true for the numbers it has.
pub fn plant_a38(n: u32) -> bool {
    plant38(n)
}

// ------------------------------------------------------------------------------------------------ repacking

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// The float factor and the scales of one block through the scalar function of `quant_ik` (the one definition of the numbers).
fn scales_of(kind: IqKind, blk: &[u8], sc: &mut [i16; 16], mn: &mut [i16; 16]) -> f32 {
    match kind {
        IqKind::Iq1S => scales::<T_IQ1S>(blk, sc, mn).0,
        IqKind::Iq1M => scales::<T_IQ1M>(blk, sc, mn).0,
        IqKind::Iq2Xxs => scales::<T_IQ2XXS>(blk, sc, mn).0,
        IqKind::Iq2Xs => scales::<T_IQ2XS>(blk, sc, mn).0,
        IqKind::Iq2S => scales::<T_IQ2S>(blk, sc, mn).0,
        IqKind::Iq3Xxs => scales::<T_IQ3XXS>(blk, sc, mn).0,
        IqKind::Iq3S => scales::<T_IQ3S>(blk, sc, mn).0,
        IqKind::Iq4Xs => scales::<T_IQ4XS>(blk, sc, mn).0,
    }
}

/// The 32 columns of chunk `c` of row `r` into the record `rc` of the 8 rows.
fn put_chunk(kind: IqKind, rc: &mut [u8], b: &[u8], c: usize, r: usize) {
    match kind {
        IqKind::Iq3S => {
            for p in 0..8 {
                rc[p * 8 + r] = b[2 + 8 * c + p];
            }
            rc[64 + r] = b[66 + c];
            for l in 0..4 {
                rc[72 + l * 8 + r] = b[74 + 4 * c + l];
            }
        }
        IqKind::Iq3Xxs => {
            for p in 0..8 {
                rc[p * 8 + r] = b[2 + 8 * c + p];
            }
            let aux = u32_at(b, 66 + 4 * c);
            for l in 0..4 {
                rc[64 + l * 8 + r] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            }
        }
        IqKind::Iq2Xxs => {
            let aux = u32_at(b, 2 + 8 * c + 4);
            for l in 0..4 {
                rc[l * 8 + r] = b[2 + 8 * c + l];
                rc[32 + l * 8 + r] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            }
        }
        IqKind::Iq2Xs => {
            let mut qh = 0u8;
            for l in 0..4 {
                let v = u16_at(b, 2 + 8 * c + 2 * l);
                rc[l * 8 + r] = v as u8;
                qh |= (((v >> 8) & 1) as u8) << (2 * l);
                rc[40 + l * 8 + r] = KSIGNS_IQ2XS[(v >> 9) as usize];
            }
            rc[32 + r] = qh;
        }
        IqKind::Iq2S => {
            for l in 0..4 {
                rc[l * 8 + r] = b[2 + 4 * c + l];
                rc[40 + l * 8 + r] = b[34 + 4 * c + l];
            }
            rc[32 + r] = b[66 + c];
        }
        IqKind::Iq1S => {
            for l in 0..4 {
                rc[l * 8 + r] = b[2 + 4 * c + l];
            }
            rc[32 + 2 * r] = b[34 + 2 * c];
            rc[33 + 2 * r] = b[35 + 2 * c];
        }
        IqKind::Iq1M => {
            for l in 0..4 {
                rc[l * 8 + r] = b[4 * c + l];
            }
            rc[32 + 2 * r] = b[32 + 2 * c];
            rc[33 + 2 * r] = b[33 + 2 * c];
        }
        IqKind::Iq4Xs => {
            let q = &b[8 + 16 * c..8 + 16 * c + 16];
            for p in 0..4 {
                rc[p * 32 + r * 4..p * 32 + r * 4 + 4].copy_from_slice(&q[4 * p..4 * p + 4]);
            }
        }
    }
    // planted defect 5: one high-bit byte of one row of one chunk is lost
    if plant38(5) && c == 2 && r == 3 {
        match kind {
            IqKind::Iq3S => rc[64 + r] = 0,
            IqKind::Iq2Xs | IqKind::Iq2S => rc[32 + r] = 0,
            _ => {}
        }
    }
}

/// Repacks 8 rows (`nb` blocks of 256 columns each) into `out` (one group, `nb * kind.bb()` bytes).
pub(super) fn repack_group_iq(kind: IqKind, rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    let (sb, bb, ng, rec, data) = (kind.src_block(), kind.bb(), kind.ng(), kind.rec(), kind.data_off());
    debug_assert_eq!(out.len(), nb * bb);
    for i in 0..nb {
        let o = &mut out[i * bb..(i + 1) * bb];
        let blks: [&[u8]; 8] = std::array::from_fn(|r| &rows[r][i * sb..(i + 1) * sb]);
        for r in 0..8 {
            let (mut sc, mut mn) = ([0i16; 16], [0i16; 16]);
            let d = scales_of(kind, blks[r], &mut sc, &mut mn);
            o[4 * r..4 * r + 4].copy_from_slice(&d.to_le_bytes());
            for g in 0..ng {
                // one scale per chunk: both halves of a chunk have the same scale
                debug_assert!(ng == 16 || sc[2 * g] == sc[2 * g + 1]);
                let mut v = if ng == 8 { sc[2 * g] } else { sc[g] };
                // planted defect 4: the scale of group 1 of row 5 is the one of group 0
                if plant38(4) && g == 1 && r == 5 {
                    v = sc[0];
                }
                debug_assert!((-128..=127).contains(&v));
                o[32 + g * 8 + r] = v as i8 as u8;
            }
        }
        for c in 0..8 {
            let rc = &mut o[data + c * rec..data + (c + 1) * rec];
            for r in 0..8 {
                put_chunk(kind, rc, blks[r], c, r);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the kernel

#[cfg(target_arch = "x86_64")]
pub(super) mod x86 {
    use std::arch::x86_64::*;

    use super::*;
    use crate::native::ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL};

    /// 8 bytes (one per row) as 8 lanes of i32.
    #[inline(always)]
    unsafe fn ld8(p: *const u8) -> __m256i {
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i))
    }

    #[inline(always)]
    unsafe fn cnt(n: usize) -> __m128i {
        _mm_cvtsi32_si128(n as i32)
    }

    /// The sign masks of the two pieces of 8 weights: `sb` has the sign byte of each row in a lane; the result has, in the 4 bytes of
    /// each lane, 0xFF where bit j (low piece) or bit 4 + j (high piece) of the sign byte is set (the weight is negated).
    #[inline(always)]
    unsafe fn sign_masks(sb: __m256i) -> (__m256i, __m256i) {
        let rep = _mm256_shuffle_epi8(sb, _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
        let lo = _mm256_set1_epi32(0x0804_0201);
        let hi = _mm256_set1_epi32(0x8040_2010u32 as i32);
        (_mm256_cmpeq_epi8(_mm256_and_si256(rep, lo), lo), _mm256_cmpeq_epi8(_mm256_and_si256(rep, hi), hi))
    }

    /// `(grid ^ m) - m + bias`: the weight with its sign, as an unsigned byte once the bias is added.
    #[inline(always)]
    unsafe fn signed_u(g: __m256i, m: __m256i, bias: __m256i) -> __m256i {
        _mm256_add_epi8(_mm256_sub_epi8(_mm256_xor_si256(g, m), m), bias)
    }

    /// One 32-bit grid word per row (IQ3).
    #[inline(always)]
    unsafe fn gather4(tbl: *const u32, idx: __m256i) -> __m256i {
        _mm256_i32gather_epi32::<4>(tbl as *const i32, idx)
    }

    /// Two 32-bit halves of a 64-bit grid word per row (IQ2, IQ1): the first four weights and the last four.
    #[inline(always)]
    unsafe fn gather8(tbl: *const u64, idx: __m256i) -> (__m256i, __m256i) {
        (_mm256_i32gather_epi32::<8>(tbl as *const i32, idx), _mm256_i32gather_epi32::<8>((tbl as *const u8).add(4) as *const i32, idx))
    }

    /// The 8 pieces (8 rows x 4 columns each, one 32-bit lane per row) of the chunk record at `rec`: `w + B` as unsigned bytes, or the signed
    /// codebook values for IQ4_XS.
    #[inline(always)]
    unsafe fn decode_chunk<const K: u8>(rec: *const u8, bias: __m256i) -> [__m256i; 8] {
        let mut w = [_mm256_setzero_si256(); 8];
        match K {
            K_3S | K_3XXS => {
                let sgo = if K == K_3S { 72 } else { 64 };
                let tbl = if K == K_3S { IQ3S_GRID.as_ptr() } else { IQ3XXS_GRID.as_ptr() };
                let qh = if K == K_3S { ld8(rec.add(64)) } else { _mm256_setzero_si256() };
                for l in 0..4 {
                    let (mlo, mhi) = sign_masks(ld8(rec.add(sgo + 8 * l)));
                    for e in 0..2 {
                        let p = 2 * l + e;
                        let mut idx = ld8(rec.add(8 * p));
                        if K == K_3S {
                            // bit p of the qh byte is bit 8 of the index
                            idx = _mm256_or_si256(idx, _mm256_and_si256(_mm256_sll_epi32(qh, cnt(8 - p)), _mm256_set1_epi32(0x100)));
                        }
                        w[p] = signed_u(gather4(tbl, idx), if e == 0 { mlo } else { mhi }, bias);
                    }
                }
            }
            K_2XXS | K_2XS | K_2S => {
                let sgo = if K == K_2XXS { 32 } else { 40 };
                let tbl = if K == K_2XXS {
                    IQ2XXS_GRID.as_ptr()
                } else if K == K_2XS {
                    IQ2XS_GRID.as_ptr()
                } else {
                    IQ2S_GRID.as_ptr()
                };
                let qh = if K == K_2XXS { _mm256_setzero_si256() } else { ld8(rec.add(32)) };
                for l in 0..4 {
                    let mut idx = ld8(rec.add(8 * l));
                    if K != K_2XXS {
                        // two bits per index (one for IQ2_XS)
                        let hb = _mm256_and_si256(_mm256_srl_epi32(qh, cnt(2 * l)), _mm256_set1_epi32(3));
                        idx = _mm256_or_si256(idx, _mm256_slli_epi32(hb, 8));
                    }
                    let (glo, ghi) = gather8(tbl, idx);
                    let (mlo, mhi) = sign_masks(ld8(rec.add(sgo + 8 * l)));
                    w[2 * l] = signed_u(glo, mlo, bias);
                    w[2 * l + 1] = signed_u(ghi, mhi, bias);
                }
            }
            K_1S | K_1M => {
                let qh = _mm256_cvtepu16_epi32(_mm_loadu_si128(rec.add(32) as *const __m128i));
                let mask7 = _mm256_set1_epi32(7);
                let one = _mm256_set1_epi32(1);
                let b = ub(K) as i32;
                let rep = _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
                let f8 = _mm256_set1_epi8(0xF8u8 as i8);
                for l in 0..4 {
                    let (hi, nf) = if K == K_1S {
                        (_mm256_and_si256(_mm256_srl_epi32(qh, cnt(3 * l)), mask7), _mm256_and_si256(_mm256_srli_epi32(qh, 15), one))
                    } else {
                        (_mm256_and_si256(_mm256_srl_epi32(qh, cnt(4 * l)), mask7), _mm256_and_si256(_mm256_srl_epi32(qh, cnt(4 * l + 3)), one))
                    };
                    let idx = _mm256_or_si256(ld8(rec.add(8 * l)), _mm256_slli_epi32(hi, 8));
                    let (glo, ghi) = gather8(IQ1S_GRID.as_ptr(), idx);
                    // weight = 8 * grid + delta (+1 or -1) and the bias B on top: the delta byte is B + 1 or B - 1, the same for both pieces
                    let dl = _mm256_sub_epi32(_mm256_set1_epi32(b + 1), _mm256_slli_epi32(nf, 1));
                    let dlb = _mm256_shuffle_epi8(dl, rep);
                    w[2 * l] = _mm256_add_epi8(times8(glo, f8), dlb);
                    w[2 * l + 1] = _mm256_add_epi8(times8(ghi, f8), dlb);
                }
            }
            _ => {
                let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
                let m4 = _mm256_set1_epi8(0x0F);
                for p in 0..4 {
                    let v = _mm256_loadu_si256(rec.add(32 * p) as *const __m256i);
                    w[p] = _mm256_shuffle_epi8(tbl, _mm256_and_si256(v, m4));
                    w[p + 4] = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
                }
            }
        }
        w
    }

    /// `8 * g` for the bytes `g` in {-1, 0, 1}: a 16-bit shift by 3 and a mask that drops the bits that crossed from the neighbour byte.
    #[inline(always)]
    unsafe fn times8(g: __m256i, f8: __m256i) -> __m256i {
        _mm256_and_si256(_mm256_slli_epi16(g, 3), f8)
    }

    /// The scale of group `g` of the 8 rows as (scale, scale) i16 pairs in the 8 lanes.
    #[inline(always)]
    unsafe fn sv_of(scb: *const u8, g: usize) -> __m256i {
        let s32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(scb.add(g * 8) as *const __m128i));
        _mm256_blend_epi16(s32, _mm256_slli_epi32(s32, 16), 0xAA)
    }

    /// 4 activation bytes in every lane.
    #[inline(always)]
    unsafe fn bc(p: *const i8) -> __m256i {
        _mm256_set1_epi32((p as *const i32).read_unaligned())
    }

    /// 8 rows (one group of the repacked matrix) x `N` activations. `out[k][r]` = row `r` times activation `k`.
    ///
    /// # Safety
    /// The CPU must have AVX2, FMA and F16C; `w` must point to `nb` repacked blocks of kind `K`; every activation must have at least `nb`
    /// blocks of `q` (256), `d` and `bsums` (16) (checked by the caller).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(in crate::native) unsafe fn gemm_iq<const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        let kk = kind_of(K);
        let (bb, ng, rec) = (kk.bb(), kk.ng(), kk.rec());
        let u = ub(K) != 0;
        let bias = _mm256_set1_epi8(ub(K) as i8);
        let bmul = _mm256_set1_epi32(ub(K) as i32);
        let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
        let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
        let bsp: [*const i32; N] = std::array::from_fn(|k| a[k].bsums.as_ptr() as *const i32);
        let mut acc = [_mm256_setzero_ps(); N];
        // planted defects 6 and 7 (read once per call)
        let (p6, p7) = (plant38(6), plant38(7));
        for i in 0..nb {
            let blk = w.add(i * bb);
            let dv = _mm256_loadu_ps(blk as *const f32);
            let scb = blk.add(32);
            let data = blk.add(32 + ng * 8);
            let mut isum = [_mm256_setzero_si256(); N];
            let mut corr = [_mm256_setzero_si256(); N];
            for c in 0..8usize {
                let wv = decode_chunk::<K>(data.add(c * rec), bias);
                let (sv0, sv1) = if ng == 8 {
                    let s = sv_of(scb, c);
                    (s, s)
                } else {
                    (sv_of(scb, 2 * c), sv_of(scb, 2 * c + 1))
                };
                // (scale of group 2c, scale of group 2c + 1) as the i16 pair of every lane: the offset term takes the sums of 16 in pairs
                let pairc = if p6 { sv0 } else { _mm256_blend_epi16(sv0, sv1, 0xAA) };
                let mut wa = [_mm256_setzero_si256(); 8];
                if K == K_4XS {
                    for p in 0..8 {
                        wa[p] = _mm256_abs_epi8(wv[p]);
                    }
                }
                for k in 0..N {
                    let xp = qp[k].add(i * 256 + 32 * c);
                    for half in 0..2usize {
                        let sv = if half == 0 { sv0 } else { sv1 };
                        let base = 4 * half;
                        if sum4(K) {
                            // four pieces of one group of 16 columns added in i16, then scaled
                            let mut t = _mm256_setzero_si256();
                            for p in 0..4 {
                                t = _mm256_add_epi16(t, _mm256_maddubs_epi16(wv[base + p], bc(xp.add(16 * half + 4 * p))));
                            }
                            isum[k] = _mm256_add_epi32(isum[k], _mm256_madd_epi16(t, sv));
                        } else if K == K_4XS {
                            for p in 0..4 {
                                let xs = _mm256_sign_epi8(bc(xp.add(16 * half + 4 * p)), wv[base + p]);
                                isum[k] = _mm256_add_epi32(isum[k], _mm256_madd_epi16(_mm256_maddubs_epi16(wa[base + p], xs), sv));
                            }
                        } else {
                            for p in 0..4 {
                                let t = _mm256_maddubs_epi16(wv[base + p], bc(xp.add(16 * half + 4 * p)));
                                isum[k] = _mm256_add_epi32(isum[k], _mm256_madd_epi16(t, sv));
                            }
                        }
                    }
                    if u && !(p7 && c == 7) {
                        corr[k] = _mm256_add_epi32(corr[k], _mm256_madd_epi16(pairc, _mm256_set1_epi32(bsp[k].add(i * 8 + c).read_unaligned())));
                    }
                }
            }
            for k in 0..N {
                let mut s = isum[k];
                if u {
                    s = _mm256_sub_epi32(s, _mm256_mullo_epi32(corr[k], bmul));
                }
                let t = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(s));
                let dx = _mm256_set1_ps(*dp[k].add(i));
                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(dx, t));
            }
        }
        for k in 0..N {
            _mm256_storeu_ps(out[k].as_mut_ptr(), acc[k]);
        }
    }

    /// The kernel of the format `kind`.
    ///
    /// # Safety
    /// As `gemm_iq`.
    #[inline]
    pub(in crate::native) unsafe fn gemm_dispatch<const N: usize>(kind: IqKind, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        match kind {
            IqKind::Iq1S => gemm_iq::<K_1S, N>(w, nb, a, out),
            IqKind::Iq1M => gemm_iq::<K_1M, N>(w, nb, a, out),
            IqKind::Iq2Xxs => gemm_iq::<K_2XXS, N>(w, nb, a, out),
            IqKind::Iq2Xs => gemm_iq::<K_2XS, N>(w, nb, a, out),
            IqKind::Iq2S => gemm_iq::<K_2S, N>(w, nb, a, out),
            IqKind::Iq3Xxs => gemm_iq::<K_3XXS, N>(w, nb, a, out),
            IqKind::Iq3S => gemm_iq::<K_3S, N>(w, nb, a, out),
            IqKind::Iq4Xs => gemm_iq::<K_4XS, N>(w, nb, a, out),
        }
        #[cfg(test)]
        if TEST_IQ_BREAK.with(|b| b.get()) {
            out[0][0] = f32::from_bits(out[0][0].to_bits() ^ 1);
        }
    }
}

// ------------------------------------------------------------------------------------------------ self-test

/// Deterministic rows of a format (finite, small scales) for the self-test and the tests.
pub(super) fn synthetic_rows(kind: IqKind, nrows: usize, nb: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let (_, bb) = kind.dtype().block();
    let mut row: Vec<u8> = (0..nrows * nb * bb).map(|_| (next() >> 11) as u8).collect();
    fix_scales(kind, &mut row);
    row
}

/// Gives every block of `data` the finite f16 scale 1/32 (0x2800); IQ1_M keeps its f16 in the top nibble of the four scale words (low nibble
/// first).
pub(super) fn fix_scales(kind: IqKind, data: &mut [u8]) {
    for blk in data.chunks_exact_mut(kind.src_block()) {
        match kind {
            IqKind::Iq1M => {
                for (i, nib) in [0u8, 0, 8, 2].into_iter().enumerate() {
                    blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0F) | (nib << 4);
                }
            }
            _ => blk[0..2].copy_from_slice(&0x2800u16.to_le_bytes()),
        }
    }
}

/// Compares the repacked kernel with the plain one on a small matrix, for 1 and 8 activations: true when every bit agrees.
fn run_selftest(kind: IqKind) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use super::quant_ik::dot;
        let (rows, nb) = (8usize, 2usize);
        let data = synthetic_rows(kind, rows, nb, 0x5E1F_7E57 ^ kind as u64);
        let dtype = kind.dtype();
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut x = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s % 20001) as f32 / 10000.0 - 1.0) * 1.7
                })
                .collect()
        };
        let acts: Vec<Act> = match (0..8).map(|_| Act::new(dtype, &x(nb * 256))).collect::<Option<Vec<_>>>() {
            Some(a) => a,
            None => return false,
        };
        let Some(rp) = super::repack::Repacked::new_iq(kind, &data, rows, nb * 256) else { return false };
        let rb = nb * kind.src_block();
        let a8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let mut o8 = [[0f32; 8]; 8];
        rp.gemm::<8>(0, a8, &mut o8);
        let mut o1 = [[0f32; 8]; 1];
        rp.gemm::<1>(0, [a8[3]], &mut o1);
        for r in 0..8 {
            let row = &data[r * rb..(r + 1) * rb];
            let want = dot::<8>(dtype, row, a8);
            if (0..8).any(|k| o8[k][r].to_bits() != want[k].to_bits()) {
                return false;
            }
            if o1[0][r].to_bits() != want[3].to_bits() {
                return false;
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kind;
        false
    }
}

#[cfg(test)]
#[path = "repack_iq_tests.rs"]
mod tests;
