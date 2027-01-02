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
//! copy is larger by 3% (IQ4_XS) to 24% (IQ2_XS) in the form of round a38, and to 30% (IQ2_XS) with the stored correction of round a77
//! (32 bytes per block of 8 rows of a grid format, 0.125 bit per weight). The loader asks [`rule_allows`] before it repacks a model: the free RAM must hold the
//! model, the extra memory and a margin, otherwise the model keeps the plain layout (which works with little memory). The extra memory is
//! printed in the log of the load and counted in the fit plan (`fit.rs`, `Arch::iq_extra_bytes`). `BURITI_NO_REPACK_IQ=1` turns the layout
//! off (diagnostic, environment only, read once). A self-test at the first use compares the kernel with the plain one on a small matrix and
//! falls back to the plain layout if they differ.
//!
//! ## The two forms of round a77 ([`IqForm`]); the text above describes the form of round a38 (`IqForm::OLD`)
//!
//! **Bias on the activation** (`uact`, the grid formats; IQ4_XS keeps `abs` / `sign`). The weights stay SIGNED and the activation is made
//! unsigned in the kernel, `x + 127` in `[0, 254]` (one `add` per 32 activation bytes loaded; nothing new is stored in the `Act`), so the
//! product is `maddubs(x + 127, w)`. Then `sum(sc * w * x) = sum(sc * w * (x + 127)) - 127 * sum(sc * sum16(w))`, exact integers, and the
//! second term depends on the weights only: it is computed when the tensor is repacked and stored as one i32 per (block, row), 32 bytes
//! at the end of the block (`IqKind::corr_off`). The kernel subtracts it once per (block, activation): the offset term per chunk (the
//! sums of 16 activations) and the bias added to every decoded piece are gone. Bounds of `maddubs` (i16 saturates at 32767), with
//! `|w| <= B` (`quant_ik::ubias`, read from the grids by a test there) and `x + 127 <= 254`: one pair is `2 * 254 * B` = 31496 (IQ3_XXS,
//! B = 62) or 21844 (IQ2_*, B = 43), so those formats go to i32 after every `maddubs`; four pairs added in i16 are `8 * 254 * B` = 30480
//! (IQ3_S, B = 15) or 18288 (IQ1_*, B = 9). The i32 sum of a block is at most `256 * 127 * 62 * 254` = 5.1e8 and the correction at
//! most `127 * 127 * 256 * 62` = 2.6e8. IQ4_XS cannot use the form (`2 * 254 * 127` saturates): it ignores the flag and has no correction.
//!
//! **4 rows x 8 columns per 256-bit vector** (`lanes64`, the shape of the repacked Q4_K kernel). A vector of weights is the 8 columns of
//! a step (4 steps per chunk of 32) of the rows `4h .. 4h + 4` (`h` = the half), one 64-bit element per row. One broadcast of 8 activation
//! bytes serves two `maddubs`; a 64-bit grid word (IQ2, IQ1) is the 8 weights of one row, fetched with ONE gather element. The two
//! 32-bit lanes of a row accumulate separately per half (`is0`, `is1`, fixed accumulators) and ONE `hadd` per (block, activation) joins
//! them, which leaves the rows in the lane order `PERM` = 0 1 4 5 2 3 6 7; the float step runs in that order and the result is put back
//! in row order once, at the end (as `repack.rs` does for Q4_K). The float operations of a row are exactly the ones of the other forms
//! (`acc = acc + dx * (d * sum)` over the blocks in order), so the bits do not change.
//! Layout of a block in this form: `d` (and the correction) in the lane order `PERM` (lane `L` holds row `PERM[L]`); the scales as before
//! (`[group][row]`); the chunk records of IQ2_* and IQ1_* byte for byte as before (only the decode differs); and
//!     IQ3_S / IQ3_XXS  idx `[step 0..4][half 0..2][row in the half 0..4][piece 0..2]` (the rest of the record as before)
//!     IQ4_XS           qs `[t 0..2][half][row in the half][8 bytes]`: bytes `8t .. 8t + 8` of the 16 of the chunk (the low nibbles are the
//!                      step `t`, the high nibbles the step `t + 2`)
//!
//! The form is chosen once per process ([`default_form`]: the OLD form of a38 is the default; `BURITI_IQ_UACT=1` puts the bias on the
//! activation, `BURITI_IQ_LANES=64` asks for 4 rows x 8 columns; diagnostic, environment only) and travels with the `Repacked`, so one
//! process can hold every form (`Repacked::new_iq_form`, the tests and the benchmark). The forms of a77 were written by instruction count
//! and then MEASURED (0.9.14, an i7-7500U): the kernel benchmark `a38_iq_bench_repack`, which prints the forms side by side, has the new
//! form 2 to 14% slower at 32 activations and 0 to 20% faster at one, and whole-model runs show no readable difference; so they are opt-in.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use super::{
    ggml_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS},
    gguf::Dtype,
    kernels::Act,
    quant_ik::{plant38, scales, T_IQ1M, T_IQ1S, T_IQ2S, T_IQ2XS, T_IQ2XXS, T_IQ3S, T_IQ3XXS, T_IQ4XS},
};

/// Is the adaptive IQ layout on when nothing says otherwise? The kernel was written without a compiler in the round and its speed was not
/// measured; the lead flips this one line (or sets `BURITI_REPACK_IQ=1` to force it on) after `a38_iq_bench_repack` and the paired runs.
const DEFAULT_ON: bool = true;

/// The bias of the unsigned activation of the `uact` form: `x + 127` (the int8 activation is in `[-127, 127]`, every quantizer clamps it).
pub(super) const UACT_BIAS: i32 = 127;

/// Lane order of the sums of the `lanes64` form after the `hadd`: lane `L` holds row `PERM[L]` (its own inverse).
const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// How an IQ tensor is repacked and multiplied (round a77, see the module text). It travels with the `Repacked`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IqForm {
    /// 4 rows x 8 columns per 256-bit vector (true) or 8 rows x 4 columns (false, the layout of round a38).
    pub lanes64: bool,
    /// The bias on the activation with a stored correction per (block, row) (true) or on the weight with the sums of 16 activations
    /// (false, round a38). IQ4_XS ignores it.
    pub uact: bool,
}

impl IqForm {
    /// The layout and kernel of round a38.
    pub const OLD: IqForm = IqForm { lanes64: false, uact: false };
    /// Both changes of round a77.
    pub const NEW: IqForm = IqForm { lanes64: true, uact: true };
    /// Every form, the old one first.
    #[cfg_attr(not(test), allow(dead_code))]
    pub const ALL: [IqForm; 4] = [IqForm::OLD, IqForm { lanes64: false, uact: true }, IqForm { lanes64: true, uact: false }, IqForm::NEW];
}

/// The form of this process: [`IqForm::OLD`] (the layout of a38) unless `BURITI_IQ_LANES=64` (4 rows x 8 columns) and / or `BURITI_IQ_UACT=1`
/// (bias on the activation) ask for the pieces of round a77. Diagnostic, environment only, read once per process.
pub fn default_form() -> IqForm {
    static V: std::sync::OnceLock<IqForm> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let is = |n: &str, v: &str| std::env::var(n).is_ok_and(|s| s.trim() == v);
        // 0.9.14, measured on an i7-7500U (AVX2): the forms of round a77 are NOT the default. The kernel benchmark has them 2 to 14% slower than the
        // form of a38 at 32 activations (the prompt, where the own engine is behind llama.cpp) and 0 to 20% faster at one activation; the whole-model
        // runs show no gain on the prompt. They stay selectable (and with them the VNNI kernels, which exist for the new form only) until a
        // measurement says otherwise: `BURITI_IQ_LANES=64` (4 rows x 8 columns) and `BURITI_IQ_UACT=1` (bias on the activation).
        let f = IqForm { lanes64: is("BURITI_IQ_LANES", "64"), uact: is("BURITI_IQ_UACT", "1") };
        if f != IqForm::OLD {
            eprintln!("[native] IQ repack form: {} per vector, bias on the {}", if f.lanes64 { "4 rows x 8 columns" } else { "8 rows x 4 columns" }, if f.uact { "activation" } else { "weight" });
        }
        f
    })
}

/// Test only: `BURITI_PLANT_A77_IQ=<n>` plants defect `n` in the forms of round a77 (the correction, the activation bias, the lanes of the
/// 4 x 8 layout); never true outside the tests. Read once per process.
#[cfg(test)]
pub(super) fn plant77(n: u32) -> bool {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A77_IQ").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant77(_n: u32) -> bool {
    false
}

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

    /// Bytes of a repacked block of 8 rows x 256 columns WITHOUT the correction of the `uact` form (a multiple of 32): the size of a
    /// block of [`IqForm::OLD`]. The size of a block of a given form is [`IqKind::bb_form`].
    pub(super) const fn bb(self) -> usize {
        self.data_off() + 8 * self.rec()
    }

    /// Does a block of this format in the form `f` end with the correction of the unsigned activation (8 x i32, one per row)? The grid
    /// formats in the `uact` form; never IQ4_XS.
    pub(super) const fn has_corr(self, f: IqForm) -> bool {
        f.uact && ub(self as u8) != 0
    }

    /// Offset of the correction inside a block (when [`IqKind::has_corr`]): right after the last chunk record.
    pub(super) const fn corr_off(self) -> usize {
        self.bb()
    }

    /// Bytes of a repacked block of 8 rows x 256 columns in the form `f` (a multiple of 32): 32 more than [`IqKind::bb`] when the block
    /// carries the correction.
    pub(super) const fn bb_form(self, f: IqForm) -> usize {
        self.bb() + if self.has_corr(f) { 32 } else { 0 }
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
pub(super) const fn ub(k: u8) -> i16 {
    super::quant_ik::ubias(kind_of(k).dtype() as u8)
}

/// Do four pieces added in i16 stay below 32767? Weights `w + B` of at most 30 (IQ3_S) or 18 (IQ1): 4 pieces x 2 products x 30 x 127 = 30480.
/// The same formats in the `uact` form: signed weights of at most 15 or 9 and activations `x + 127` of at most 254: 8 x 15 x 254 = 30480.
pub(super) const fn sum4(k: u8) -> bool {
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
/// 8, columns a multiple of 256). It does not look at the CPU or the on / off switches (the fit plan asks the CPU separately, `can_run`);
/// the repacked size is the one of the form of this process ([`default_form`]), the one the loader will allocate.
pub fn sizes(dtype: Dtype, rows: usize, cols: usize) -> Option<(usize, usize)> {
    sizes_form(dtype, rows, cols, default_form())
}

/// [`sizes`] for a given form (pure).
pub fn sizes_form(dtype: Dtype, rows: usize, cols: usize, form: IqForm) -> Option<(usize, usize)> {
    let k = IqKind::of(dtype)?;
    if rows == 0 || rows % 8 != 0 || cols == 0 || cols % 256 != 0 {
        return None;
    }
    let nb = cols / 256;
    Some((rows * nb * k.src_block(), rows / 8 * nb * k.bb_form(form)))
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

/// The 32 signed weights of chunk `c` of the block `b` of one row in the ORIGINAL layout (scalar; used once, when a tensor is repacked
/// in the `uact` form, for the correction). Not for IQ4_XS (no correction): zeros.
fn weights_of(kind: IqKind, b: &[u8], c: usize) -> [i8; 32] {
    // the eight bytes of a grid word, negated where the bit of the sign byte is set
    fn put8(w: &mut [i8; 32], l: usize, g: u64, s: u8) {
        for j in 0..8 {
            let v = (g >> (8 * j)) as u8 as i8;
            w[8 * l + j] = if s & (1 << j) != 0 { v.wrapping_neg() } else { v };
        }
    }
    let mut w = [0i8; 32];
    match kind {
        IqKind::Iq3S => {
            let h = b[66 + c] as usize;
            for l in 0..4 {
                let i1 = b[2 + 8 * c + 2 * l] as usize | (((h >> (2 * l)) & 1) << 8);
                let i2 = b[2 + 8 * c + 2 * l + 1] as usize | (((h >> (2 * l + 1)) & 1) << 8);
                put8(&mut w, l, IQ3S_GRID[i1] as u64 | (IQ3S_GRID[i2] as u64) << 32, b[74 + 4 * c + l]);
            }
        }
        IqKind::Iq3Xxs => {
            let aux = u32_at(b, 66 + 4 * c);
            for l in 0..4 {
                let (g1, g2) = (IQ3XXS_GRID[b[2 + 8 * c + 2 * l] as usize], IQ3XXS_GRID[b[2 + 8 * c + 2 * l + 1] as usize]);
                put8(&mut w, l, g1 as u64 | (g2 as u64) << 32, KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize]);
            }
        }
        IqKind::Iq2Xxs => {
            let aux = u32_at(b, 2 + 8 * c + 4);
            for l in 0..4 {
                put8(&mut w, l, IQ2XXS_GRID[b[2 + 8 * c + l] as usize], KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize]);
            }
        }
        IqKind::Iq2Xs => {
            for l in 0..4 {
                let v = u16_at(b, 2 + 8 * c + 2 * l);
                put8(&mut w, l, IQ2XS_GRID[(v & 511) as usize], KSIGNS_IQ2XS[(v >> 9) as usize]);
            }
        }
        IqKind::Iq2S => {
            let h = b[66 + c] as usize;
            for l in 0..4 {
                put8(&mut w, l, IQ2S_GRID[b[2 + 4 * c + l] as usize | (((h >> (2 * l)) & 3) << 8)], b[34 + 4 * c + l]);
            }
        }
        IqKind::Iq1S | IqKind::Iq1M => {
            // (offset of the index bytes, the 16 bits with the high bits of the indices and the delta signs)
            let (q0, h) = if kind == IqKind::Iq1S { (2 + 4 * c, u16_at(b, 34 + 2 * c) as usize) } else { (4 * c, u16_at(b, 32 + 2 * c) as usize) };
            for l in 0..4 {
                let (hi, neg) = if kind == IqKind::Iq1S { ((h >> (3 * l)) & 7, h & 0x8000 != 0) } else { ((h >> (4 * l)) & 7, (h >> (4 * l + 3)) & 1 != 0) };
                let g = IQ1S_GRID[b[q0 + l] as usize | (hi << 8)];
                let delta: i8 = if neg { -1 } else { 1 };
                for j in 0..8 {
                    w[8 * l + j] = 8 * ((g >> (8 * j)) as u8 as i8) + delta;
                }
            }
        }
        IqKind::Iq4Xs => {}
    }
    w
}

/// The correction of the `uact` form for one block of one row: `127 * sum over the 16 groups of (scale * sum of the 16 weights)`.
fn correction_of(kind: IqKind, blk: &[u8], sc: &[i16; 16]) -> i32 {
    let mut s = 0i32;
    for c in 0..8 {
        let w = weights_of(kind, blk, c);
        for half in 0..2 {
            let sum: i32 = w[16 * half..16 * half + 16].iter().map(|&v| v as i32).sum();
            // planted defect 2 (a77): the correction is computed without the scale of the group
            s += if plant77(2) { sum } else { sc[2 * c + half] as i32 * sum };
        }
    }
    UACT_BIAS * s
}

/// The 32 columns of chunk `c` of row `r` into the record `rc` of the 8 rows; `l64` = the 4 rows x 8 columns layout (it changes the
/// order of the index bytes of IQ3 and of the nibble bytes of IQ4_XS, see the module text).
fn put_chunk(kind: IqKind, l64: bool, rc: &mut [u8], b: &[u8], c: usize, r: usize) {
    // position of the index byte of piece `p` of this row
    let ip = |p: usize| if l64 { (p / 2) * 16 + (r / 4) * 8 + (r % 4) * 2 + p % 2 } else { p * 8 + r };
    match kind {
        IqKind::Iq3S => {
            for p in 0..8 {
                rc[ip(p)] = b[2 + 8 * c + p];
            }
            rc[64 + r] = b[66 + c];
            for l in 0..4 {
                rc[72 + l * 8 + r] = b[74 + 4 * c + l];
            }
        }
        IqKind::Iq3Xxs => {
            for p in 0..8 {
                rc[ip(p)] = b[2 + 8 * c + p];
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
            if l64 {
                for t in 0..2 {
                    let o = t * 64 + (r / 4) * 32 + (r % 4) * 8;
                    rc[o..o + 8].copy_from_slice(&q[8 * t..8 * t + 8]);
                }
            } else {
                for p in 0..4 {
                    rc[p * 32 + r * 4..p * 32 + r * 4 + 4].copy_from_slice(&q[4 * p..4 * p + 4]);
                }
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

/// Repacks 8 rows (`nb` blocks of 256 columns each) into `out` (one group, `nb * kind.bb_form(form)` bytes) in the form `form`.
pub(super) fn repack_group_iq(kind: IqKind, form: IqForm, rows: [&[u8]; 8], nb: usize, out: &mut [u8]) {
    let (sb, bb, ng, rec, data) = (kind.src_block(), kind.bb_form(form), kind.ng(), kind.rec(), kind.data_off());
    let (corr, co) = (kind.has_corr(form), kind.corr_off());
    // the lane of a per-row value (the float factor, the correction): the row itself, or its place in the order of the sums
    let lane = |r: usize| if form.lanes64 { PERM[r] } else { r };
    debug_assert_eq!(out.len(), nb * bb);
    for i in 0..nb {
        let o = &mut out[i * bb..(i + 1) * bb];
        let blks: [&[u8]; 8] = std::array::from_fn(|r| &rows[r][i * sb..(i + 1) * sb]);
        for r in 0..8 {
            let (mut sc, mut mn) = ([0i16; 16], [0i16; 16]);
            let d = scales_of(kind, blks[r], &mut sc, &mut mn);
            o[4 * lane(r)..4 * lane(r) + 4].copy_from_slice(&d.to_le_bytes());
            if corr {
                // planted defect 1 (a77): the correction of a row is stored in the place of its neighbour
                let lc = lane(if plant77(1) { r ^ 1 } else { r });
                o[co + 4 * lc..co + 4 * lc + 4].copy_from_slice(&correction_of(kind, blks[r], &sc).to_le_bytes());
            }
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
                put_chunk(kind, form.lanes64, rc, blks[r], c, r);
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

    /// The 8 pieces (8 rows x 4 columns each, one 32-bit lane per row) of the chunk record at `rec`: `w + B` as unsigned bytes (`bias` = B
    /// in every byte and `b` = B), the signed weights (`bias` zero, `b` = 0), or the signed codebook values for IQ4_XS.
    #[inline(always)]
    unsafe fn decode_chunk<const K: u8>(rec: *const u8, bias: __m256i, b: i32) -> [__m256i; 8] {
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

    // -------------------------------------------------------------------------------------------- 4 rows x 8 columns (a77)

    /// Byte 0 of every 64-bit element in its 8 bytes.
    #[inline(always)]
    unsafe fn rep8() -> __m256i {
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8)
    }

    /// The sign masks of 4 rows x 8 weights: `p` points to the sign bytes of the 4 rows of a half; byte `j` of the 64-bit element of a row
    /// is 0xFF where bit `j` of its sign byte is set (the weight is negated).
    #[inline(always)]
    unsafe fn sign_mask64(p: *const u8) -> __m256i {
        let sb = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128((p as *const i32).read_unaligned()));
        let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(sb, rep8()), bits), bits)
    }

    /// Rows 0..4 (`h` = 0) or 4..8 (`h` = 1) of 8 lanes of i32.
    #[inline(always)]
    unsafe fn half(v: __m256i, h: usize) -> __m128i {
        if h == 0 {
            _mm256_castsi256_si128(v)
        } else {
            _mm256_extracti128_si256(v, 1)
        }
    }

    /// The chunk record at `rec` in the 4 rows x 8 columns layout: `w[s][h]` = the 8 columns of step `s` of the rows `4h .. 4h + 4`, one
    /// 64-bit element per row. `bias` and `b` as in `decode_chunk`.
    #[inline(always)]
    pub(in crate::native) unsafe fn decode_chunk64<const K: u8>(rec: *const u8, bias: __m256i, b: i32) -> [[__m256i; 2]; 4] {
        let mut w = [[_mm256_setzero_si256(); 2]; 4];
        match K {
            K_3S | K_3XXS => {
                let sgo = if K == K_3S { 72 } else { 64 };
                let tbl = if K == K_3S { IQ3S_GRID.as_ptr() } else { IQ3XXS_GRID.as_ptr() };
                let b8 = _mm256_set1_epi32(0x100);
                for h in 0..2 {
                    // the qh byte of each of the 4 rows in both 32-bit lanes of its element
                    let qh = if K == K_3S {
                        _mm256_shuffle_epi32(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128((rec.add(64 + 4 * h) as *const i32).read_unaligned())), 0xA0)
                    } else {
                        _mm256_setzero_si256()
                    };
                    for s in 0..4usize {
                        // the 8 index bytes are (row, piece 2s), (row, piece 2s + 1) for the 4 rows: the gather leaves the 8 weights of a row together
                        let mut idx = ld8(rec.add(16 * s + 8 * h));
                        if K == K_3S {
                            // bit 2s (low lane) or 2s + 1 (high lane) of the qh byte is bit 8 of the index
                            let sh = _mm256_set1_epi64x((8 - 2 * s as i64) | ((7 - 2 * s as i64) << 32));
                            idx = _mm256_or_si256(idx, _mm256_and_si256(_mm256_sllv_epi32(qh, sh), b8));
                        }
                        w[s][h] = signed_u(gather4(tbl, idx), sign_mask64(rec.add(sgo + 8 * s + 4 * h)), bias);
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
                for l in 0..4usize {
                    let mut idx = ld8(rec.add(8 * l));
                    if K != K_2XXS {
                        let hb = _mm256_and_si256(_mm256_srl_epi32(qh, cnt(2 * l)), _mm256_set1_epi32(3));
                        idx = _mm256_or_si256(idx, _mm256_slli_epi32(hb, 8));
                    }
                    for h in 0..2 {
                        // one 64-bit grid word per row: its 8 weights
                        let g = _mm256_i32gather_epi64::<8>(tbl as *const i64, half(idx, h));
                        w[l][h] = signed_u(g, sign_mask64(rec.add(sgo + 8 * l + 4 * h)), bias);
                    }
                }
            }
            K_1S | K_1M => {
                let qh = _mm256_cvtepu16_epi32(_mm_loadu_si128(rec.add(32) as *const __m128i));
                let mask7 = _mm256_set1_epi32(7);
                let one = _mm256_set1_epi32(1);
                let f8 = _mm256_set1_epi8(0xF8u8 as i8);
                for l in 0..4usize {
                    let (hi, nf) = if K == K_1S {
                        (_mm256_and_si256(_mm256_srl_epi32(qh, cnt(3 * l)), mask7), _mm256_and_si256(_mm256_srli_epi32(qh, 15), one))
                    } else {
                        (_mm256_and_si256(_mm256_srl_epi32(qh, cnt(4 * l)), mask7), _mm256_and_si256(_mm256_srl_epi32(qh, cnt(4 * l + 3)), one))
                    };
                    let idx = _mm256_or_si256(ld8(rec.add(8 * l)), _mm256_slli_epi32(hi, 8));
                    // weight = 8 * grid + delta (+1 or -1) and the bias B on top when there is one: the low byte of `dl`
                    let dl = _mm256_sub_epi32(_mm256_set1_epi32(b + 1), _mm256_slli_epi32(nf, 1));
                    for h in 0..2 {
                        let g = _mm256_i32gather_epi64::<8>(IQ1S_GRID.as_ptr() as *const i64, half(idx, h));
                        let dlb = _mm256_shuffle_epi8(_mm256_cvtepi32_epi64(half(dl, h)), rep8());
                        w[l][h] = _mm256_add_epi8(times8(g, f8), dlb);
                    }
                }
            }
            _ => {
                let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
                let m4 = _mm256_set1_epi8(0x0F);
                for t in 0..2 {
                    for h in 0..2 {
                        let v = _mm256_loadu_si256(rec.add(64 * t + 32 * h) as *const __m256i);
                        w[t][h] = _mm256_shuffle_epi8(tbl, _mm256_and_si256(v, m4));
                        w[t + 2][h] = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
                    }
                }
            }
        }
        w
    }

    /// The scale of group `g` of the rows of a half as 4 x i16 in the 64-bit element of each row; `mask` (see `masks64`) puts the byte of
    /// the row in the high byte of every i16 and the arithmetic shift extends its sign.
    #[inline(always)]
    unsafe fn sv64(scb: *const u8, g: usize, mask: __m256i) -> __m256i {
        let v = _mm256_broadcastsi128_si256(_mm_loadl_epi64(scb.add(g * 8) as *const __m128i));
        _mm256_srai_epi16(_mm256_shuffle_epi8(v, mask), 8)
    }

    /// The `pshufb` masks of `sv64` for the two halves.
    #[inline(always)]
    unsafe fn masks64() -> [__m256i; 2] {
        let mut masks = [_mm256_setzero_si256(); 2];
        for h in 0..2 {
            let mut m = [0x80u8; 32];
            for lane in 0..2 {
                for j in 0..8 {
                    m[lane * 16 + 2 * j + 1] = (4 * h + 2 * lane + j / 4) as u8;
                }
            }
            masks[h] = _mm256_loadu_si256(m.as_ptr() as *const __m256i);
        }
        masks
    }

    /// (scale of group `ga`, scale of group `gb`) as the i16 pair of every lane (one lane per row, in row order).
    #[inline(always)]
    unsafe fn pair_of(scb: *const u8, ga: usize, gb: usize) -> __m256i {
        let a = _mm256_cvtepi8_epi32(_mm_loadl_epi64(scb.add(ga * 8) as *const __m128i));
        let b = _mm256_cvtepi8_epi32(_mm_loadl_epi64(scb.add(gb * 8) as *const __m128i));
        _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xAA)
    }

    /// `maddubs` of weights and activations, the unsigned operand first: the activation (`ua`) or the weight.
    #[inline(always)]
    unsafe fn mad(ua: bool, w: __m256i, x: __m256i) -> __m256i {
        if ua {
            _mm256_maddubs_epi16(x, w)
        } else {
            _mm256_maddubs_epi16(w, x)
        }
    }

    /// The float step of a block, the same operations in every form: `acc + dx * (d * sum)`, separate multiplications.
    #[inline(always)]
    pub(in crate::native) unsafe fn float_step(acc: __m256, dv: __m256, s: __m256i, dx: f32) -> __m256 {
        let t = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(s));
        _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(dx), t))
    }

    /// 8 rows x `N` activations in the 4 rows x 8 columns layout (`IqForm::lanes64`); `UA` = the bias on the activation (the grid formats;
    /// IQ4_XS ignores it). `out[k][r]` = row `r` times activation `k`, the same bits as `gemm_iq`.
    ///
    /// Per chunk and activation: the 32 activation bytes are loaded (and biased) once, each of the four groups of 8 goes to every 64-bit
    /// element, eight `maddubs`; the two 32-bit lanes of a row are summed per half in `is0` / `is1` and ONE `hadd` per (block, activation)
    /// joins them (lane order `PERM`); the stored correction (`UA`) is subtracted there.
    ///
    /// # Safety
    /// As `gemm_iq`, with `w` pointing to `nb` blocks of kind `K` repacked in the form (`lanes64`, `uact` = `UA`).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(in crate::native) unsafe fn gemm_iq64<const K: u8, const N: usize, const UA: bool>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        let kk = kind_of(K);
        let (ng, rec) = (kk.ng(), kk.rec());
        let b = ub(K);
        // the bias on the activation, or on the weight, or (IQ4_XS) nowhere
        let ua = UA && b != 0;
        let wb = !UA && b != 0;
        let bb = kk.bb() + if ua { 32 } else { 0 };
        let zero = _mm256_setzero_si256();
        let bias = _mm256_set1_epi8(if wb { b as i8 } else { 0 });
        let bw = if wb { b as i32 } else { 0 };
        let b16 = _mm256_set1_epi16(b);
        let masks = masks64();
        // planted defects 3 to 6 of a77 (read once per call)
        let (p3, p4, p5) = (plant77(3), plant77(4), plant77(5));
        let p6 = N == 32 && plant77(6);
        // planted defect 3: the activation is biased by 128, the stored correction is the one of 127
        let xb = _mm256_set1_epi8(if p3 { -128 } else { UACT_BIAS as i8 });
        let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
        let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
        let bsp: [*const i32; N] = std::array::from_fn(|k| a[k].bsums.as_ptr() as *const i32);
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            let blk = w.add(i * bb);
            let dv = _mm256_loadu_ps(blk as *const f32);
            let scb = blk.add(32);
            let data = blk.add(32 + ng * 8);
            let cv = if ua { _mm256_loadu_si256(data.add(8 * rec) as *const __m256i) } else { zero };
            // the sums of the rows 0..4 and 4..8, two 32-bit lanes per row
            let mut is0 = [zero; N];
            let mut is1 = [zero; N];
            // the offset term of the weight bias (never written, so never kept, in the other forms)
            let mut corr = [zero; N];
            for c in 0..8usize {
                let wv = decode_chunk64::<K>(data.add(c * rec), bias, bw);
                // the scales of the two groups of 16 columns of the chunk (the same group when the format has one scale per chunk)
                let (ga, gb) = if ng == 8 { (c, c) } else { (2 * c, 2 * c + 1) };
                let sa = [sv64(scb, ga, masks[0]), sv64(scb, ga, masks[1])];
                let sv = [sa, if ng == 8 { sa } else { [sv64(scb, gb, masks[0]), sv64(scb, gb, masks[1])] }];
                // weight bias: (B * scale of group 2c, B * scale of group 2c + 1) per row, the rows in the lane order of the sums
                let pairb = if wb { _mm256_permute4x64_epi64(_mm256_mullo_epi16(pair_of(scb, ga, gb), b16), 0xD8) } else { zero };
                let mut wa = [[zero; 2]; 4];
                if K == K_4XS {
                    for s in 0..4 {
                        wa[s] = [_mm256_abs_epi8(wv[s][0]), _mm256_abs_epi8(wv[s][1])];
                    }
                }
                // planted defect 6: the pass of 32 activations reads the activation one column ahead (not in the last chunk: the read stays inside)
                let off = if p6 && c < 7 { 1 } else { 0 };
                for k in 0..N {
                    let xp = qp[k].add(i * 256 + 32 * c + off);
                    // the four groups of 8 activations, each in every 64-bit element
                    let xs: [__m256i; 4] = if ua {
                        let xu = _mm256_add_epi8(_mm256_loadu_si256(xp as *const __m256i), xb);
                        [_mm256_permute4x64_epi64(xu, 0x00), _mm256_permute4x64_epi64(xu, 0x55), _mm256_permute4x64_epi64(xu, 0xAA), _mm256_permute4x64_epi64(xu, 0xFF)]
                    } else {
                        [
                            _mm256_set1_epi64x((xp as *const i64).read_unaligned()),
                            _mm256_set1_epi64x((xp.add(8) as *const i64).read_unaligned()),
                            _mm256_set1_epi64x((xp.add(16) as *const i64).read_unaligned()),
                            _mm256_set1_epi64x((xp.add(24) as *const i64).read_unaligned()),
                        ]
                    };
                    if K == K_4XS {
                        // |w| times x with the sign of w, to i32 after every product (|w| reaches 127)
                        let (mut t0, mut t1) = (zero, zero);
                        for s in 0..4 {
                            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(_mm256_maddubs_epi16(wa[s][0], _mm256_sign_epi8(xs[s], wv[s][0])), sv[s / 2][0]));
                            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(_mm256_maddubs_epi16(wa[s][1], _mm256_sign_epi8(xs[s], wv[s][1])), sv[s / 2][1]));
                        }
                        is0[k] = _mm256_add_epi32(is0[k], t0);
                        is1[k] = _mm256_add_epi32(is1[k], t1);
                    } else if sum4(K) {
                        // the two steps of a group of 16 columns added in i16 (and all four when the chunk has one scale), then scaled
                        let a0 = _mm256_add_epi16(mad(ua, wv[0][0], xs[0]), mad(ua, wv[1][0], xs[1]));
                        let b0 = _mm256_add_epi16(mad(ua, wv[2][0], xs[2]), mad(ua, wv[3][0], xs[3]));
                        let a1 = _mm256_add_epi16(mad(ua, wv[0][1], xs[0]), mad(ua, wv[1][1], xs[1]));
                        let b1 = _mm256_add_epi16(mad(ua, wv[2][1], xs[2]), mad(ua, wv[3][1], xs[3]));
                        if ng == 8 {
                            is0[k] = _mm256_add_epi32(is0[k], _mm256_madd_epi16(_mm256_add_epi16(a0, b0), sv[0][0]));
                            is1[k] = _mm256_add_epi32(is1[k], _mm256_madd_epi16(_mm256_add_epi16(a1, b1), sv[0][1]));
                        } else {
                            is0[k] = _mm256_add_epi32(is0[k], _mm256_add_epi32(_mm256_madd_epi16(a0, sv[0][0]), _mm256_madd_epi16(b0, sv[1][0])));
                            is1[k] = _mm256_add_epi32(is1[k], _mm256_add_epi32(_mm256_madd_epi16(a1, sv[0][1]), _mm256_madd_epi16(b1, sv[1][1])));
                        }
                    } else {
                        let (mut t0, mut t1) = (zero, zero);
                        for s in 0..4 {
                            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(mad(ua, wv[s][0], xs[s]), sv[s / 2][0]));
                            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(mad(ua, wv[s][1], xs[s]), sv[s / 2][1]));
                        }
                        is0[k] = _mm256_add_epi32(is0[k], t0);
                        is1[k] = _mm256_add_epi32(is1[k], t1);
                    }
                    if wb {
                        corr[k] = _mm256_add_epi32(corr[k], _mm256_madd_epi16(pairb, _mm256_set1_epi32(bsp[k].add(i * 8 + c).read_unaligned())));
                    }
                }
            }
            for k in 0..N {
                // planted defect 4: the second lane of a row is added to the first lane of its neighbour
                let h0 = if p4 { _mm256_shuffle_epi32(is0[k], 0x39) } else { is0[k] };
                let s = _mm256_sub_epi32(_mm256_hadd_epi32(h0, is1[k]), if ua { cv } else { corr[k] });
                acc[k] = float_step(acc[k], dv, s, *dp[k].add(i));
            }
        }
        for k in 0..N {
            // back to row order (64-bit elements 0 2 1 3); planted defect 5 leaves the lane order of the sums
            let v = if p5 { acc[k] } else { _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(acc[k]), 0xD8)) };
            _mm256_storeu_ps(out[k].as_mut_ptr(), v);
        }
    }

    /// 8 rows x `N` activations in the 8 rows x 4 columns layout with the bias on the ACTIVATION (`IqForm { lanes64: false, uact: true }`,
    /// the grid formats only): the layout and the sums of `gemm_iq`, signed weights, `x + 127` built once per 32 activation bytes, and
    /// the stored correction instead of the offset term. The same bits as `gemm_iq`.
    ///
    /// # Safety
    /// As `gemm_iq`, with `w` pointing to `nb` blocks of the grid format `K` repacked in that form (each block ends with the correction).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(in crate::native) unsafe fn gemm_iq_u<const K: u8, const N: usize>(w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        let kk = kind_of(K);
        let (bb, ng, rec) = (kk.bb() + 32, kk.ng(), kk.rec());
        let zero = _mm256_setzero_si256();
        // planted defect 3 of a77: the activation is biased by 128, the stored correction is the one of 127
        let xb = _mm256_set1_epi8(if plant77(3) { -128 } else { UACT_BIAS as i8 });
        // piece p of the 32 activation bytes in every lane
        let mut sel = [zero; 8];
        for p in 0..8 {
            sel[p] = _mm256_set1_epi32(p as i32);
        }
        let qp: [*const i8; N] = std::array::from_fn(|k| a[k].q.as_ptr());
        let dp: [*const f32; N] = std::array::from_fn(|k| a[k].d.as_ptr());
        let mut acc = [_mm256_setzero_ps(); N];
        for i in 0..nb {
            let blk = w.add(i * bb);
            let dv = _mm256_loadu_ps(blk as *const f32);
            let scb = blk.add(32);
            let data = blk.add(32 + ng * 8);
            let cv = _mm256_loadu_si256(data.add(8 * rec) as *const __m256i);
            let mut isum = [zero; N];
            for c in 0..8usize {
                let wv = decode_chunk::<K>(data.add(c * rec), zero, 0);
                let (sv0, sv1) = if ng == 8 {
                    let s = sv_of(scb, c);
                    (s, s)
                } else {
                    (sv_of(scb, 2 * c), sv_of(scb, 2 * c + 1))
                };
                for k in 0..N {
                    let xu = _mm256_add_epi8(_mm256_loadu_si256(qp[k].add(i * 256 + 32 * c) as *const __m256i), xb);
                    for half in 0..2usize {
                        let sv = if half == 0 { sv0 } else { sv1 };
                        let base = 4 * half;
                        if sum4(K) {
                            let mut t = zero;
                            for p in 0..4 {
                                t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_permutevar8x32_epi32(xu, sel[base + p]), wv[base + p]));
                            }
                            isum[k] = _mm256_add_epi32(isum[k], _mm256_madd_epi16(t, sv));
                        } else {
                            for p in 0..4 {
                                let t = _mm256_maddubs_epi16(_mm256_permutevar8x32_epi32(xu, sel[base + p]), wv[base + p]);
                                isum[k] = _mm256_add_epi32(isum[k], _mm256_madd_epi16(t, sv));
                            }
                        }
                    }
                }
            }
            for k in 0..N {
                acc[k] = float_step(acc[k], dv, _mm256_sub_epi32(isum[k], cv), *dp[k].add(i));
            }
        }
        for k in 0..N {
            _mm256_storeu_ps(out[k].as_mut_ptr(), acc[k]);
        }
    }

    /// 8 rows (one group of the repacked matrix) x `N` activations, the layout and kernel of round a38 (`IqForm::OLD`). `out[k][r]` = row
    /// `r` times activation `k`.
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
                let wv = decode_chunk::<K>(data.add(c * rec), bias, ub(K) as i32);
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

    /// The kernel of the format `kind` repacked in the form `form`. The form of round a77 (`IqForm::NEW`) has a second set of kernels for
    /// processors with AVX-VNNI or AVX-512 VNNI (`repack_iq_vnni.rs`: the same layout, the same bits); they run when that file says so (the
    /// processor has the instructions, no switch turns them off and they gave the bits of the AVX2 kernel in their self-test), else the AVX2 ones.
    ///
    /// # Safety
    /// As `gemm_iq`; `w` must have been repacked in the form `form`.
    #[inline]
    pub(in crate::native) unsafe fn gemm_dispatch<const N: usize>(kind: IqKind, form: IqForm, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        let vnni = if form == IqForm::NEW { crate::native::repack_iq_vnni::level(kind) } else { None };
        if let Some(v) = vnni {
            crate::native::repack_iq_vnni::gemm::<N>(v, kind, w, nb, a, out);
        } else {
            gemm_avx2::<N>(kind, form, w, nb, a, out);
        }
        #[cfg(test)]
        if TEST_IQ_BREAK.with(|b| b.get()) {
            out[0][0] = f32::from_bits(out[0][0].to_bits() ^ 1);
        }
    }

    /// The AVX2 kernel of the format `kind` repacked in the form `form` (what `gemm_dispatch` runs without VNNI, and the reference of the
    /// self-test of the VNNI kernels).
    ///
    /// # Safety
    /// As `gemm_dispatch`.
    #[inline]
    pub(in crate::native) unsafe fn gemm_avx2<const N: usize>(kind: IqKind, form: IqForm, w: *const u8, nb: usize, a: &[&Act; N], out: &mut [[f32; 8]; N]) {
        macro_rules! go {
            ($k:ident) => {
                match (form.lanes64, form.uact) {
                    (false, false) => gemm_iq::<$k, N>(w, nb, a, out),
                    (false, true) => gemm_iq_u::<$k, N>(w, nb, a, out),
                    (true, false) => gemm_iq64::<$k, N, false>(w, nb, a, out),
                    (true, true) => gemm_iq64::<$k, N, true>(w, nb, a, out),
                }
            };
        }
        match kind {
            IqKind::Iq1S => go!(K_1S),
            IqKind::Iq1M => go!(K_1M),
            IqKind::Iq2Xxs => go!(K_2XXS),
            IqKind::Iq2Xs => go!(K_2XS),
            IqKind::Iq2S => go!(K_2S),
            IqKind::Iq3Xxs => go!(K_3XXS),
            IqKind::Iq3S => go!(K_3S),
            // IQ4_XS has no bias anywhere: only the layout counts
            IqKind::Iq4Xs if form.lanes64 => gemm_iq64::<K_4XS, N, false>(w, nb, a, out),
            IqKind::Iq4Xs => gemm_iq::<K_4XS, N>(w, nb, a, out),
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

/// Compares the repacked kernel of the form of this process with the plain one on a small matrix: true when every bit agrees.
fn run_selftest(kind: IqKind) -> bool {
    run_selftest_form(kind, default_form())
}

/// Compares the repacked kernel of the form `form` with the plain one (the original layout, which knows nothing of the form) on a small
/// matrix, for 1, 8 and 32 activations: true when every bit agrees.
fn run_selftest_form(kind: IqKind, form: IqForm) -> bool {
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
        let acts: Vec<Act> = match (0..32).map(|_| Act::new(dtype, &x(nb * 256))).collect::<Option<Vec<_>>>() {
            Some(a) => a,
            None => return false,
        };
        let Some(rp) = super::repack::Repacked::new_iq_form(kind, form, &data, rows, nb * 256) else { return false };
        let rb = nb * kind.src_block();
        let a8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let mut o8 = [[0f32; 8]; 8];
        rp.gemm::<8>(0, a8, &mut o8);
        let mut o1 = [[0f32; 8]; 1];
        rp.gemm::<1>(0, [a8[3]], &mut o1);
        let mut o32 = [[0f32; 8]; 32];
        rp.gemm_wide(0, std::array::from_fn(|k| &acts[k]), &mut o32);
        for r in 0..8 {
            let row = &data[r * rb..(r + 1) * rb];
            let want = dot::<8>(dtype, row, a8);
            if (0..8).any(|k| o8[k][r].to_bits() != want[k].to_bits()) {
                return false;
            }
            if o1[0][r].to_bits() != want[3].to_bits() {
                return false;
            }
            // the pass of 32: the first 8 against the pass of 8, the last 8 against the plain kernel
            let last = dot::<8>(dtype, row, std::array::from_fn(|k| &acts[24 + k]));
            if (0..8).any(|k| o32[k][r].to_bits() != want[k].to_bits() || o32[24 + k][r].to_bits() != last[k].to_bits()) {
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
