//! Planted defects of the IQ quantizers (round a38, `BURITI_PLANT_A38_IQQ=<n>`; tests only; the table is in tools/plants.js). Always
//! false in a normal build. The value is read once per process, so a hot loop may ask for it. Each one is caught by a test of
//! `tests_iq.rs`.
//!
//!   1 IQ2_XXS and IQ2_XS: the fix of an odd number of negative values (the 8th sign is implied by parity) is skipped
//!   2 IQ2_XXS: the block scale is `max_scale / 30` instead of `/ 31`
//!   3 IQ2_XXS: the 4-bit sub-block scale is computed without the `- 1` (the half-step offset of the decoder)
//!   4 IQ2_XS: the second 8-group of a 16-block takes the sign pattern of the first
//!   5 neighbour search: of two candidates with the same error the LAST wins
//!   7 IQ2_S: the 9th and 10th bits of the grid index go to the wrong 2-bit slot of `qh`
//!   8 IQ3_XXS: the fudge factor 1.0125 of `d` is left out
//!   9 IQ3_XXS: the four sign groups of a 32-block are packed with shifts of 6 bits instead of 7
//!  10 IQ3_S: the fudge factor 1.033 of `d` is left out
//!  11 IQ3_S: an all-zero 32-block advances the write position of the grid indexes and signs (the C code does not)
//!  12 IQ3_S: the 9th bit of a grid index goes to the wrong bit of `qh`
//!  13 IQ1_S: the values of a block are sorted descending
//!  14 IQ1_S: the fudge factor 1.125 of `d` is left out
//!  15 IQ1_S: the sign of the shift (the -delta table) is not stored in the scale nibble
//!  16 IQ1_M: the block scale is not refined from the coded values (the first `max_scale / 15` is kept)
//!  17 IQ1_M: the masks of the two shift bits are swapped (0x08 and 0x80)
//!  18 IQ1_M: the 3-bit scales of the sixteen 16-blocks are packed in the reverse order inside each word
//!  19 neighbour tables: a list reaches one distance level too many
//!  20 neighbour tables: points at the same distance are ordered by descending index
//!  21 mixes: IQ3_XXS without a matrix gives `ffn_down` Q4_K to one layer too many
//!  22 mixes: IQ2_S and IQ2_M leave the embedding table at the default format (IQ3_S expected)
//!  23 mixes: IQ1_S and IQ1_M do not raise `attn_output` to IQ2_XXS
//!  24 `requires_imatrix` forgets IQ2_S
//!  25 mixes: the `ffn_up` layer of IQ3_XS is counted with the `ffn_gate` counter
//!  26 IQ3_XXS: the fix of an odd number of negative values is skipped
//!  27 IQ2_S: the fudge factor 0.9875 of `d` is left out
//!  28 IQ2_XS and IQ2_S: the 4-bit scales are packed with even and odd sub-blocks swapped
//!  30 `run` does not refuse a very low-bit format without an importance matrix
//!  31 `run` does not refuse a very low-bit tensor that has no entry in the matrix

#[cfg(test)]
pub(super) fn a38_iqq_plant(n: u32) -> bool {
    static VALUE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("BURITI_PLANT_A38_IQQ").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn a38_iqq_plant(_n: u32) -> bool {
    false
}
