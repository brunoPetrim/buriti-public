//! MXFP4 weight format (OCP Microscaling "MXFP4", ggml type 39), as used by gpt-oss.
//!
//! Layout of one block (17 bytes, 32 weights):
//! - byte 0: the shared scale, an E8M0 value `e` (no sign, no mantissa: the scale is `2^(e - 127)`);
//! - bytes 1..17: 32 FP4 values (E2M1), two per byte. Weight `j` (0..16) is the LOW nibble of byte `1 + j`,
//!   weight `j + 16` is the HIGH nibble of the same byte (the same pairing as Q4_0, not interleaved).
//!
//! An E2M1 nibble is `s eem`: sign, two exponent bits, one mantissa bit. The 8 magnitudes are
//! {0, 0.5, 1, 1.5, 2, 3, 4, 6}; the sign bit (bit 3) flips them (so code 8 is -0, which equals 0).
//!
//! The kernels work in integers: every E2M1 magnitude doubled is an integer (0, 1, 2, 3, 4, 6, 8, 12), so the
//! weights are the int8 table `KVALUES_MXFP4` and the block scale used in the float step is `2^(e - 127) / 2`
//! (`e8m0_half`), which makes the product exact. The activations use the same int8 `Act` as Q8_0/Q4_0.
//!
//! E8M0 `e = 255` is NaN in the OCP specification. This engine follows ggml (the validation target,
//! CLAUDE.md principle 2): `e = 255` is read as the finite value `2^127` (half scale `2^127`), like llama.cpp. No
//! real model stores 255; the choice is pinned by a test so a change is a decision, not an accident.

/// E2M1 values doubled, indexed by the 4-bit code (code 8..15 are the negatives of 0..7).
pub(super) static KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `2^(e - 127) / 2` = `2^(e - 128)`: the E8M0 block scale already halved, to pair with `KVALUES_MXFP4`.
/// `e = 0` and `e = 1` give subnormal floats (2^-128 and 2^-127); 255 gives 2^127 (see the module note).
#[inline(always)]
pub(super) fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 { 0x0020_0000u32 << e } else { (e as u32 - 1) << 23 };
    f32::from_bits(bits)
}

/// Float reference: dequantizes one 17-byte block into 32 floats.
pub(super) fn dequant_block(blk: &[u8], out: &mut [f32]) {
    let d = e8m0_half(blk[0]);
    for j in 0..16 {
        let q = blk[1 + j];
        out[j] = d * KVALUES_MXFP4[(q & 0xF) as usize] as f32;
        out[j + 16] = d * KVALUES_MXFP4[(q >> 4) as usize] as f32;
    }
}
