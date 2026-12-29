//! Tests of the Q1_0 / Q2_0 / PTQ1_0 weight formats (`lowbit.rs`; ggml types 41, 42 and 143; format layout from llama.cpp, MIT).
//!
//! The expectations do NOT come from the engine's decoder: the hand-computed blocks are written out in the tests, `spec_block`
//! re-reads the layout in another way (for PTQ1_0 the trits come from the base-3 digits of `floor(byte * 243 / 256)`, not from the
//! multiply-and-shift of the decoder), and the encoders of the round-trip tests follow the quantizers of ggml (`quantize_row_*_ref`).
//! No real file of these formats was available when the tests were written: the position of the scale `d` inside the block is an
//! ASSUMPTION (see `lowbit.rs`) that the hand-computed blocks PIN, and that the ignored `real_file_layout_sanity` checks on a real
//! file (`BURITI_TEST_MODEL=<a GGUF with such tensors> cargo test real_file_layout_sanity -- --ignored --nocapture`).
//! Plants (test-only defects, `tools/plants.js`): `BURITI_PLANT_A46_Q2` 1..8, `BURITI_PLANT_A46_Q1` 1..8, `BURITI_PLANT_A46_PTQ` 1..9.

use crate::native::gguf::{self, Dtype};
use crate::native::kernels::{dot_row_q, dot_row_q_impl, dot_row_q_x4, dot_row_q_x8, Act};
use crate::native::model::Model;
use crate::native::quant::{dequant_block, dequant_row, dot_row, f16_to_f32};

const FORMATS: [Dtype; 4] = [Dtype::Q1_0, Dtype::Q2_0, Dtype::PTQ1_0, Dtype::PQ2_0];

/// Where the f16 scale sits in a block (the layout assumption of `lowbit.rs`; the hand blocks below pin it).
fn d_off(dt: Dtype) -> usize {
    if dt == Dtype::PTQ1_0 {
        26
    } else {
        0
    }
}

fn f16le(v: f32) -> [u8; 2] {
    crate::native::f16::f32_to_f16(v).to_le_bytes()
}

struct Rng(u64);
impl Rng {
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

/// A row of `nb` random blocks with finite, ordinary scales. `pow2`: the scales are powers of two (the exact-data tests).
fn random_row(dt: Dtype, rng: &mut Rng, nb: usize, pow2: bool) -> Vec<u8> {
    let bb = dt.block().1;
    let mut row: Vec<u8> = (0..nb * bb).map(|_| (rng.next() & 0xFF) as u8).collect();
    for b in 0..nb {
        let d = if pow2 { [0.125f32, 0.25, 0.5, 1.0, 2.0][(rng.next() % 5) as usize] } else { (rng.next() % 2000 + 1) as f32 / 1000.0 };
        row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(d));
    }
    row
}

/// The base-3 digits of a PTQ1_0 byte as -1/0/+1, first trit first: `q = floor(byte * 243 / 256)` written in 5 digits.
fn spec_trits(b: u8) -> [i8; 5] {
    let mut q = (b as u32 * 243) / 256;
    let mut d = [0i8; 5];
    for n in (0..5).rev() {
        d[n] = (q % 3) as i8 - 1;
        q /= 3;
    }
    d
}

/// The elements (in element order) that byte `i` of a PTQ1_0 block feeds: bytes 0..16 and 16..24 of `qs` (stages of 16 and 8 bytes) and
/// the two bytes of `qh`.
fn ptq_elements(i: usize) -> Vec<usize> {
    if i < 16 {
        (0..5).map(|n| n * 16 + i).collect()
    } else if i < 24 {
        (0..5).map(|n| 80 + n * 8 + (i - 16)).collect()
    } else {
        (0..4).map(|n| 120 + 2 * n + (i - 24)).collect()
    }
}

/// The weights of one block, from the format description (f64).
fn spec_block(dt: Dtype, blk: &[u8]) -> Vec<f64> {
    let h = |i: usize| f16_to_f32(u16::from_le_bytes([blk[i], blk[i + 1]])) as f64;
    match dt {
        Dtype::Q2_0 => {
            let d = h(0);
            (0..64).map(|j| (((blk[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f64 * d).collect()
        }
        Dtype::PQ2_0 => {
            let d = h(0);
            (0..128).map(|j| (((blk[2 + j / 4] >> (2 * (j % 4))) & 3) as i32 - 1) as f64 * d).collect()
        }
        Dtype::Q1_0 => {
            let d = h(0);
            (0..128).map(|j| if (blk[2 + j / 8] >> (j % 8)) & 1 == 1 { d } else { -d }).collect()
        }
        _ => {
            let d = h(26);
            let mut v = vec![0f64; 128];
            for i in 0..26 {
                let t = spec_trits(blk[i]);
                for (n, e) in ptq_elements(i).into_iter().enumerate() {
                    v[e] = t[n] as f64 * d;
                }
            }
            v
        }
    }
}

fn dequant_one(dt: Dtype, blk: &[u8]) -> Vec<f32> {
    let mut out = vec![0f32; dt.block().0];
    dequant_block(dt, blk, &mut out);
    out
}

// ---- encoders following the quantizers of ggml (round-trip tests and the synthetic models; the engine has no quantizer for these) ----

/// `be` = 64 (Q2_0) or 128 (PQ2_0)
fn enc_q2(vals: &[f32], be: usize) -> Vec<u8> {
    assert_eq!(vals.len() % be, 0);
    let mut out = Vec::new();
    for blk in vals.chunks(be) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        out.extend(f16le(amax));
        let mut qs = vec![0u8; be / 4];
        for (j, v) in blk.iter().enumerate() {
            let q = ((v * id).round() as i32 + 1).clamp(0, 3) as u8;
            qs[j / 4] |= q << ((j % 4) * 2);
        }
        out.extend(qs);
    }
    out
}

fn enc_q1(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 128, 0);
    let mut out = Vec::new();
    for blk in vals.chunks(128) {
        let mut sum = 0f32;
        for v in blk {
            sum += v.abs();
        }
        out.extend(f16le(sum / 128.0));
        let mut qs = [0u8; 16];
        for (j, v) in blk.iter().enumerate() {
            if *v >= 0.0 {
                qs[j / 8] |= 1 << (j % 8);
            }
        }
        out.extend(qs);
    }
    out
}

fn enc_ptq(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 128, 0);
    let mut out = Vec::new();
    for x in vals.chunks(128) {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if amax != 0.0 { 1.0 / amax } else { 0.0 };
        let mut blk = vec![0u8; 28];
        blk[26..28].copy_from_slice(&f16le(amax));
        let tern = |v: f32| (v * id).round() as i32 + 1;
        let (mut xo, mut j) = (0usize, 0usize);
        for c in [32usize, 16, 8] {
            while j + c <= 24 {
                for m in 0..c {
                    let mut q = 0u8;
                    for n in 0..5 {
                        q = q * 3 + tern(x[xo + m + n * c]) as u8;
                    }
                    blk[j + m] = ((q as u16 * 256 + 242) / 243) as u8;
                }
                xo += 5 * c;
                j += c;
            }
        }
        for h in 0..2 {
            let mut q = 0u8;
            for m in 0..4 {
                q = q * 3 + tern(x[xo + h + m * 2]) as u8;
            }
            q *= 3;
            blk[24 + h] = ((q as u16 * 256 + 242) / 243) as u8;
        }
        out.extend(blk);
    }
    out
}

fn encode(dt: Dtype, vals: &[f32]) -> Vec<u8> {
    match dt {
        Dtype::Q1_0 => enc_q1(vals),
        Dtype::Q2_0 => enc_q2(vals, 64),
        Dtype::PQ2_0 => enc_q2(vals, 128),
        _ => enc_ptq(vals),
    }
}

// =====================================================================================================================
// the type table
// =====================================================================================================================

#[test]
fn the_types_are_ggml_41_42_142_and_143_with_the_right_blocks() {
    for (dt, id, name, block) in [(Dtype::Q1_0, 41u32, "Q1_0", (128usize, 18usize)), (Dtype::Q2_0, 42, "Q2_0", (64, 18)), (Dtype::PTQ1_0, 143, "PTQ1_0", (128, 28)), (Dtype::PQ2_0, 142, "PQ2_0", (128, 34))] {
        assert_eq!(dt.ggml_id(), id);
        assert_eq!(dt.block(), block, "{name}");
        assert_eq!(Dtype::NAMES[dt as usize], name);
        assert!(!dt.is_ik(), "{name} must not go through the Q2_K/IQ code");
        assert_eq!(Dtype::from_ggml(id), Some(dt));
        assert_eq!(crate::quantize::kernels::ggml_id(dt), id);
        // A55-QUANT: the quantizer writes Q2_0 (R119); Q1_0 and PTQ1_0 are still read-only
        assert_eq!(crate::quantize::kernels::can_produce(dt), dt == Dtype::Q2_0, "{name}: only Q2_0 is written by the quantizer");
        // the GGUF builder accepts whole blocks and refuses a row that does not tile
        let mut b = gguf::GgufBuilder::with_capacity(0);
        let (be, bb) = block;
        b.add_tensor("w", &[be * 2, 3], dt, &vec![0u8; 6 * bb]).unwrap();
        assert!(b.add_tensor("bad", &[be + 1, 1], dt, &vec![0u8; bb]).is_err(), "{name}: not whole blocks");
    }
    assert_eq!(Dtype::COUNT, Dtype::NAMES.len());
    // the old ids keep their meaning (the enum order moved: the ids must not)
    assert_eq!(Dtype::MXFP4.ggml_id(), 39);
    assert_eq!(Dtype::Q2K.ggml_id(), 10);
    assert_eq!(Dtype::IQ1M.ggml_id(), 29);
}

// =====================================================================================================================
// hand-computed blocks
// =====================================================================================================================

#[test]
fn a_hand_computed_q2_0_block() {
    // d = 0.5 (f16 0x3800); codes 0, 1, 2, 3 mean -d, 0, +d, +2d
    let mut blk = vec![0x55u8; 18]; // 01 01 01 01: every element 0
    blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    blk[2] = 0b11_10_01_00; // elements 0..4: codes 0, 1, 2, 3 (the first element is the LOW two bits)
    blk[3] = 0b00_01_10_11; // elements 4..8: codes 3, 2, 1, 0
    blk[17] = 0xFF; // elements 60..64: code 3
    let out = dequant_one(Dtype::Q2_0, &blk);
    let mut want = vec![0f32; 64];
    want[0..4].copy_from_slice(&[-0.5, 0.0, 0.5, 1.0]);
    want[4..8].copy_from_slice(&[1.0, 0.5, 0.0, -0.5]);
    want[60..64].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
    assert_eq!(out, want);
}

#[test]
fn a70_a_hand_computed_pq2_0_block() {
    // the block of Q2_0 with 32 bytes of codes: d = 0.5 (f16 0x3800) in the first two bytes, codes 0, 1, 2, 3 mean -d, 0, +d, +2d
    let mut blk = vec![0x55u8; 34];
    blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    blk[2] = 0b11_10_01_00; // elements 0..4
    blk[18] = 0b00_01_10_11; // elements 64..68: codes 3, 2, 1, 0
    blk[33] = 0xFF; // elements 124..128
    let mut want = vec![0f32; 128];
    want[0..4].copy_from_slice(&[-0.5, 0.0, 0.5, 1.0]);
    want[64..68].copy_from_slice(&[1.0, 0.5, 0.0, -0.5]);
    want[124..128].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
    assert_eq!(dequant_one(Dtype::PQ2_0, &blk), want);
}

#[test]
fn a_hand_computed_q1_0_block() {
    // d = 0.25 (f16 0x3400); a set bit is +d, a clear bit -d; element j is bit j % 8 of byte j / 8, the LOW bit first
    let mut blk = vec![0u8; 18];
    blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
    blk[2] = 0b1010_0110; // elements 0..8: - + + - - + - +
    blk[3] = 0x01; // element 8 is +
    blk[17] = 0x80; // element 127 is +
    let out = dequant_one(Dtype::Q1_0, &blk);
    let mut want = vec![-0.25f32; 128];
    for e in [1, 2, 5, 7, 8, 127] {
        want[e] = 0.25;
    }
    assert_eq!(out, want);
}

#[test]
fn a_hand_computed_ptq1_0_block() {
    // d = 2.0 (f16 0x4000, in the LAST two bytes). Bytes (computed by hand with the quantizer's rule `ceil(q * 256 / 243)`):
    //   0x55 = trits (-1, +1, +1, +1, +1)   0xFF = (+1, +1, +1, +1, +1)   0x31 = (-1, 0, +1, -1, 0)   0x00 = all -1
    let mut blk = vec![0u8; 28];
    blk[26..28].copy_from_slice(&0x4000u16.to_le_bytes());
    blk[0] = 0x55; // stage of 16 bytes: byte m feeds elements n * 16 + m
    blk[1] = 0xFF;
    blk[16] = 0x31; // stage of 8 bytes: byte 16 + m feeds elements 80 + n * 8 + m
    blk[24] = 0xFF; // qh[0]: elements 120, 122, 124, 126
    blk[25] = 0x00; // qh[1]: elements 121, 123, 125, 127
    let mut want = vec![-2.0f32; 128];
    for e in [16, 32, 48, 64, 1, 17, 33, 49, 65, 96, 120, 122, 124, 126] {
        want[e] = 2.0;
    }
    want[88] = 0.0;
    want[112] = 0.0;
    // want[0] (byte 0x55, first trit) and want[80], want[104] (0x31: first and fourth trit) stay -2
    assert_eq!(dequant_one(Dtype::PTQ1_0, &blk), want);
    // the three trit rules at once, on single bytes: 0x55, 0xFF and 0x31 read as base-3 digits
    assert_eq!(spec_trits(0x55), [-1, 1, 1, 1, 1]);
    assert_eq!(spec_trits(0xFF), [1, 1, 1, 1, 1]);
    assert_eq!(spec_trits(0x31), [-1, 0, 1, -1, 0]);
    assert_eq!(spec_trits(0x00), [-1; 5]);
}

#[test]
fn hand_computed_dot_products() {
    // an activation whose int8 values are exactly the input: every group of 32 has |max| = 127
    let x: Vec<f32> = (0..128).map(|i| if i % 32 == 0 { 127.0 } else { ((i * 7) % 11) as f32 - 5.0 }).collect();
    for dt in FORMATS {
        let be = dt.block().0;
        let act = Act::new(dt, &x[..be]).unwrap();
        // all weights -d (a zero block, d = 1 for Q1_0 / PTQ1_0) or 0 (Q2_0 code 1 everywhere)
        let (mut blk, want_w): (Vec<u8>, f64) = match dt {
            Dtype::Q2_0 | Dtype::PQ2_0 => (vec![0x55u8; dt.block().1], 0.0),
            _ => (vec![0u8; dt.block().1], -1.0),
        };
        blk[d_off(dt)..d_off(dt) + 2].copy_from_slice(&f16le(1.0));
        let sum: f64 = x[..be].iter().map(|v| *v as f64).sum();
        assert_eq!(dot_row_q(dt, &blk, &act) as f64, want_w * sum, "{dt:?} all weights equal");
    }
}

// =====================================================================================================================
// every byte of a block
// =====================================================================================================================

#[test]
fn every_byte_of_a_block_feeds_exactly_its_own_elements() {
    // Q2_0: flipping byte b of qs changes elements 4b..4b+4 (every code c becomes 3 - c, never equal); Q1_0: elements 8b..8b+8
    for (dt, per_byte) in [(Dtype::Q2_0, 4usize), (Dtype::PQ2_0, 4), (Dtype::Q1_0, 8)] {
        let n = dt.block().1 - 2;
        let mut base = vec![0u8; dt.block().1];
        base[0..2].copy_from_slice(&f16le(1.0));
        for b in 0..n {
            base[2 + b] = (b as u8).wrapping_mul(37).wrapping_add(11);
        }
        let before = dequant_one(dt, &base);
        for b in 0..n {
            let mut m = base.clone();
            m[2 + b] ^= 0xFF;
            let after = dequant_one(dt, &m);
            let changed: Vec<usize> = (0..before.len()).filter(|&e| before[e] != after[e]).collect();
            let want: Vec<usize> = (b * per_byte..(b + 1) * per_byte).collect();
            assert_eq!(changed, want, "{dt:?} byte {b}");
        }
    }
    // PTQ1_0: from an all -1 block, setting one byte to 0xFF flips exactly the elements that byte feeds
    let mut base = vec![0u8; 28];
    base[26..28].copy_from_slice(&f16le(1.0));
    assert!(dequant_one(Dtype::PTQ1_0, &base).iter().all(|v| *v == -1.0));
    for i in 0..26 {
        let mut m = base.clone();
        m[i] = 0xFF;
        let after = dequant_one(Dtype::PTQ1_0, &m);
        let changed: Vec<usize> = (0..128).filter(|&e| after[e] != -1.0).collect();
        let mut want = ptq_elements(i);
        want.sort();
        assert_eq!(changed, want, "PTQ1_0 byte {i}");
        assert!(changed.iter().all(|&e| after[e] == 1.0));
    }
    // every one of the 128 elements is fed by exactly one byte
    let mut seen = vec![0u32; 128];
    for i in 0..26 {
        for e in ptq_elements(i) {
            seen[e] += 1;
        }
    }
    assert!(seen.iter().all(|&n| n == 1));
}

#[test]
fn the_scale_bytes_scale_the_whole_block() {
    for dt in FORMATS {
        let mut rng = Rng(0x0F0F_1234_ABCD_5678);
        let mut blk = random_row(dt, &mut rng, 1, false);
        let a = dequant_one(dt, &blk);
        let o = d_off(dt);
        blk[o..o + 2].copy_from_slice(&f16le(4.0)); // a power of two: every non-zero element is a multiple
        let mut blk2 = blk.clone();
        blk2[o..o + 2].copy_from_slice(&f16le(8.0));
        let (b, c) = (dequant_one(dt, &blk), dequant_one(dt, &blk2));
        assert!(c.iter().zip(&b).all(|(x, y)| *x == 2.0 * *y), "{dt:?}: twice the scale, twice the values");
        assert!(a.iter().any(|v| *v != 0.0));
    }
}

// =====================================================================================================================
// the float reference against the spec, the encoders, the scale edge cases
// =====================================================================================================================

#[test]
fn dequantization_equals_the_spec_on_random_blocks() {
    let mut rng = Rng(0xDEAD_BEEF_0123_4567);
    for dt in FORMATS {
        let (be, bb) = dt.block();
        for trial in 0..300 {
            let row = random_row(dt, &mut rng, 1, false);
            let got = dequant_one(dt, &row);
            let want = spec_block(dt, &row);
            assert!(got.iter().zip(&want).all(|(g, w)| *g as f64 == *w), "{dt:?} trial {trial}: {got:?} vs {want:?}");
        }
        // a whole row through `dequant_row`: block after block
        let row = random_row(dt, &mut rng, 5, false);
        let mut out = vec![0f32; 5 * be];
        dequant_row(dt, &row, &mut out);
        for (b, blk) in row.chunks_exact(bb).enumerate() {
            let want = spec_block(dt, blk);
            assert!(out[b * be..(b + 1) * be].iter().zip(&want).all(|(g, w)| *g as f64 == *w), "{dt:?} block {b} of a row");
        }
    }
}

#[test]
fn the_encoders_round_trip_through_the_decoders() {
    let mut rng = Rng(0x1357_9BDF_0246_8ACE);
    for nb in [1usize, 2, 3] {
        let vals: Vec<f32> = (0..nb * 128).map(|_| rng.f() * 0.7).collect();
        for dt in FORMATS {
            let (be, bb) = dt.block();
            let enc = encode(dt, &vals);
            assert_eq!(enc.len(), vals.len() / be * bb, "{dt:?}: size");
            let mut out = vec![0f32; vals.len()];
            dequant_row(dt, &enc, &mut out);
            for (blk_v, blk_o) in vals.chunks(be).zip(out.chunks(be)) {
                let amax = blk_v.iter().fold(0f32, |m, v| m.max(v.abs()));
                let mean = blk_v.iter().map(|v| v.abs()).sum::<f32>() / be as f32;
                for (v, o) in blk_v.iter().zip(blk_o) {
                    match dt {
                        // sign of every weight (a zero counts as positive, as in ggml) and the mean magnitude
                        Dtype::Q1_0 => {
                            assert_eq!(*o >= 0.0, *v >= 0.0);
                            assert!((o.abs() - mean).abs() <= mean * 1e-3 + 1e-6, "q1_0 magnitude {o} vs {mean}");
                        }
                        // the nearest of -d, 0, +d (the quantizer clamps the code to -1..2 but amax = d keeps it in -1..1)
                        _ => assert!((o - v).abs() <= 0.5 * amax * 1.01 + 1e-6, "{dt:?}: {o} vs {v} (amax {amax})"),
                    }
                }
            }
        }
    }
    // a block of exact ternary values comes back exactly (PTQ1_0 and Q2_0): d = 0.25 is an f16
    let tern: Vec<f32> = (0..128).map(|i| [-0.25f32, 0.0, 0.25][(i * 7 + i / 5) % 3]).collect();
    for dt in [Dtype::PTQ1_0, Dtype::Q2_0, Dtype::PQ2_0] {
        let mut out = vec![0f32; 128];
        dequant_row(dt, &encode(dt, &tern), &mut out);
        assert_eq!(out, tern, "{dt:?}: ternary data is exact");
    }
}

#[test]
fn scale_edge_cases() {
    for dt in FORMATS {
        let (be, bb) = dt.block();
        // the smallest f16 subnormal (2^-24): the values are tiny and finite, and equal to the spec
        let mut row = vec![0x5Au8; bb];
        row[d_off(dt)..d_off(dt) + 2].copy_from_slice(&1u16.to_le_bytes());
        let got = dequant_one(dt, &row);
        assert!(got.iter().all(|v| v.is_finite() && v.abs() <= 2.0 * 2f32.powi(-24)), "{dt:?}");
        assert!(got.iter().zip(spec_block(dt, &row)).all(|(g, w)| *g as f64 == w));
        // a zero scale: every weight is (signed) zero and the dot product is exactly zero
        row[d_off(dt)..d_off(dt) + 2].copy_from_slice(&0u16.to_le_bytes());
        assert!(dequant_one(dt, &row).iter().all(|v| *v == 0.0), "{dt:?}");
        let x: Vec<f32> = (0..be).map(|i| (i as f32 - 20.0) * 0.3).collect();
        let act = Act::new(dt, &x).unwrap();
        assert_eq!(dot_row_q(dt, &row, &act), 0.0, "{dt:?}");
        // an all-zero activation (scale 0): the dot product is zero for any weights
        let zero = Act::new(dt, &vec![0f32; be]).unwrap();
        let mut rng = Rng(77);
        let rnd = random_row(dt, &mut rng, 1, false);
        assert_eq!(dot_row_q(dt, &rnd, &zero), 0.0, "{dt:?}");
        // an infinite scale must not panic (the result is whatever IEEE says)
        row[d_off(dt)..d_off(dt) + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
        let _ = dequant_one(dt, &row);
        let _ = dot_row_q(dt, &row, &act);
    }
}

#[test]
#[should_panic(expected = "shorter than the row")]
fn an_activation_shorter_than_the_row_is_refused() {
    let mut rng = Rng(5);
    let row = random_row(Dtype::Q2_0, &mut rng, 2, false); // 128 weights
    let act = Act::new(Dtype::Q2_0, &vec![1.0f32; 64]).unwrap();
    let _ = dot_row_q(Dtype::Q2_0, &row, &act);
}

#[test]
fn the_activation_is_the_q8_0_one_with_blocks_of_32() {
    let mut rng = Rng(99);
    let x: Vec<f32> = (0..256).map(|_| rng.f() * 2.0).collect();
    let q8 = Act::new(Dtype::Q8_0, &x).unwrap();
    for dt in FORMATS {
        let a = Act::new(dt, &x).unwrap();
        assert_eq!(a.q, q8.q, "{dt:?}");
        assert_eq!(a.d.len(), 256 / 32, "{dt:?}: one scale per 32 values");
        assert!(a.d.iter().zip(&q8.d).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}

// =====================================================================================================================
// the kernels: 1, 4 and 8 activations, strict equality; the float reference; the generic path
// =====================================================================================================================

/// Integer activations with |max| = 127 in every group of 32 give an `Act` with scale exactly 1 and the values unchanged; with
/// power-of-two weight scales every partial sum is exact, so the kernels must EQUAL the f64 reference bit for bit.
#[test]
fn kernels_equal_the_float_reference_exactly_on_exact_data() {
    let mut rng = Rng(0xA5A5_1234_9876_4321);
    for dt in FORMATS {
        let (be, bb) = dt.block();
        for nb in [1usize, 2, 3, 4, 5, 7, 8, 13] {
            for trial in 0..6 {
                let row = random_row(dt, &mut rng, nb, true);
                let x: Vec<f32> = (0..nb * be).map(|i| if i % 32 == 5 { 127.0 } else { (rng.next() % 255) as i32 as f32 - 127.0 }).collect();
                let act = Act::new(dt, &x).unwrap();
                let mut want = 0f64;
                for (b, blk) in row.chunks_exact(bb).enumerate() {
                    let w = spec_block(dt, blk);
                    for j in 0..be {
                        want += w[j] * x[b * be + j] as f64;
                    }
                }
                let want = want as f32;
                assert_eq!(dot_row(dt, &row, &x), want, "{dt:?} float path, nb {nb} trial {trial}");
                let acts: Vec<&Act> = vec![&act; 8];
                let k1 = dot_row_q(dt, &row, &act);
                let k4 = dot_row_q_x4(dt, &row, [acts[0], acts[1], acts[2], acts[3]]);
                let k8 = dot_row_q_x8(dt, &row, std::array::from_fn(|i| acts[i]));
                let kg = dot_row_q_impl(dt, &row, &act);
                assert_eq!(k1, want, "{dt:?} dispatch x1, nb {nb} trial {trial}");
                assert_eq!(kg, want, "{dt:?} generic, nb {nb} trial {trial}");
                assert!(k4.iter().all(|v| *v == want), "{dt:?} x4 {k4:?} vs {want}");
                assert!(k8.iter().all(|v| *v == want), "{dt:?} x8 {k8:?} vs {want}");
            }
        }
    }
}

/// Random activations and scales: close to the float reference (the quantization noise of the activation only); the x4 and x8
/// kernels and the generic path bit-identical to the single one, for every activation.
#[test]
fn kernels_1_4_8_are_strictly_equal_and_close_to_the_reference() {
    let mut rng = Rng(0x2468_ACE0_1357_9BDF);
    for dt in FORMATS {
        let be = dt.block().0;
        for nb in [1usize, 2, 3, 5, 6, 7, 9, 13] {
            for trial in 0..6 {
                let row = random_row(dt, &mut rng, nb, false);
                let xs: Vec<Vec<f32>> = (0..8).map(|k| (0..nb * be).map(|_| rng.f() * (1.0 + k as f32)).collect()).collect();
                let acts: Vec<Act> = xs.iter().map(|x| Act::new(dt, x).unwrap()).collect();
                let r8: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
                let r4: [&Act; 4] = std::array::from_fn(|i| &acts[i]);
                let (k4, k8) = (dot_row_q_x4(dt, &row, r4), dot_row_q_x8(dt, &row, r8));
                let mut w = vec![0f32; nb * be];
                dequant_row(dt, &row, &mut w);
                for k in 0..8 {
                    let single = dot_row_q(dt, &row, &acts[k]);
                    assert_eq!(k8[k].to_bits(), single.to_bits(), "{dt:?} x8 act {k} nb {nb} trial {trial}");
                    if k < 4 {
                        assert_eq!(k4[k].to_bits(), single.to_bits(), "{dt:?} x4 act {k} nb {nb} trial {trial}");
                    }
                    let generic = dot_row_q_impl(dt, &row, &acts[k]);
                    assert_eq!(generic.to_bits(), single.to_bits(), "{dt:?} generic vs dispatch, act {k} nb {nb} trial {trial}");
                    let reference = dot_row(dt, &row, &xs[k]);
                    let scale: f32 = w.iter().zip(&xs[k]).map(|(a, b)| (a * b).abs()).sum();
                    assert!((single - reference).abs() <= 0.02 * scale + 1e-6, "{dt:?} act {k}: kernel {single}, reference {reference}, scale {scale}");
                }
            }
        }
    }
}

/// The AVX2 kernels against the Rust code, bit for bit: every value of every byte of a block (all codes at all positions), odd block
/// counts, and the largest sums (all codes 3 or 2 against activations of +127 and -127). Without AVX2 both sides are the Rust code.
#[test]
fn a57_lbavx_equals_the_rust_code_bit_for_bit() {
    #[cfg(target_arch = "x86_64")]
    {
        let off = |k: &str| std::env::var_os(k).is_none();
        if off("BURITI_FORCE_GENERIC") && off("BURITI_NO_LOWBIT_AVX2") && ["Q2", "Q1", "PTQ"].iter().all(|f| off(&format!("BURITI_PLANT_A46_{f}"))) {
            let cpu = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c");
            assert_eq!(crate::native::kernels::lowbit_avx2_answers(), cpu, "the dispatch must use the AVX2 kernels on this CPU");
        }
    }
    // on ARM64 the same comparison runs the NEON kernels through the dispatch, on the real instructions
    #[cfg(target_arch = "aarch64")]
    {
        for (d, plant) in [(Dtype::Q2_0, "BURITI_PLANT_A46_Q2"), (Dtype::Q1_0, "BURITI_PLANT_A46_Q1"), (Dtype::PTQ1_0, "BURITI_PLANT_A46_PTQ"), (Dtype::PQ2_0, "BURITI_PLANT_A70_BONSAI")] {
            if ["BURITI_FORCE_GENERIC", "BURITI_NO_LOWBIT_NEON", plant].iter().all(|k| std::env::var_os(k).is_none()) {
                assert!(crate::native::kernels::lowbit_neon_answers(d), "the dispatch must use the NEON kernel of {d:?}");
            }
        }
    }
    fn same(dt: Dtype, row: &[u8], r8: [&Act; 8], what: &str) {
        use crate::native::kernels::lowbit_dot_generic as gen;
        let r4: [&Act; 4] = std::array::from_fn(|i| r8[i + 2]);
        let (g8, g4) = (gen::<8>(dt, row, r8), gen::<4>(dt, row, r4));
        let (k8, k4) = (dot_row_q_x8(dt, row, r8), dot_row_q_x4(dt, row, r4));
        for k in 0..8 {
            assert_eq!(k8[k].to_bits(), g8[k].to_bits(), "{dt:?} x8 act {k}, {what}: {} vs {}", k8[k], g8[k]);
            let (one, want) = (dot_row_q(dt, row, r8[k]), gen::<1>(dt, row, [r8[k]])[0]);
            assert_eq!(one.to_bits(), want.to_bits(), "{dt:?} x1 act {k}, {what}: {one} vs {want}");
            if k < 4 {
                assert_eq!(k4[k].to_bits(), g4[k].to_bits(), "{dt:?} x4 act {k}, {what}: {} vs {}", k4[k], g4[k]);
            }
        }
    }
    let mut rng = Rng(0x5717_BEEF_0A57_0001);
    for dt in FORMATS {
        let (be, bb) = dt.block();
        let acts_of = |rng: &mut Rng, n: usize| -> Vec<Act> {
            (0..8).map(|k| Act::new(dt, &(0..n).map(|_| rng.f() * (0.5 + k as f32)).collect::<Vec<f32>>()).unwrap()).collect()
        };
        let acts = acts_of(&mut rng, 3 * be);
        for pos in 0..bb {
            if (d_off(dt)..d_off(dt) + 2).contains(&pos) {
                continue;
            }
            for v in 0..=255u8 {
                let nb = 1 + (v as usize + pos) % 3;
                let mut row = random_row(dt, &mut rng, nb, false);
                row[(nb - 1) * bb + pos] = v;
                same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("byte {pos} = {v}, {nb} blocks"));
            }
        }
        for nb in 1..=17 {
            let acts = acts_of(&mut rng, nb * be);
            let row = random_row(dt, &mut rng, nb, false);
            same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("{nb} blocks"));
        }
        // the largest sums of a group: they must not wrap in i16
        for fill in [0xFFu8, 0x00, 0xAA, 0x55] {
            let mut row = vec![fill; 3 * bb];
            for b in 0..3 {
                row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(0.37));
            }
            for sign in [1.0f32, -1.0] {
                let act = Act::new(dt, &vec![sign * 3.1; 3 * be]).unwrap();
                assert!(act_q_is(&act, sign as i8 * 127));
                same(dt, &row, [&act; 8], &format!("fill {fill:#x}, sign {sign}"));
            }
        }
    }
}

fn act_q_is(a: &Act, v: i8) -> bool {
    a.q.iter().all(|q| *q == v)
}

/// A 1-token row and a batch row of the same data: the result of an activation does not depend on its neighbours.
#[test]
fn an_activation_does_not_depend_on_the_others_in_the_batch() {
    let mut rng = Rng(0x600D_F00D_1234_5678);
    for dt in FORMATS {
        let be = dt.block().0;
        let row = random_row(dt, &mut rng, 4, false);
        let acts: Vec<Act> = (0..8).map(|k| Act::new(dt, &(0..4 * be).map(|_| rng.f() * (1.0 + k as f32)).collect::<Vec<f32>>()).unwrap()).collect();
        let base: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
        let a = dot_row_q_x8(dt, &row, base);
        // the same activation 0 next to different neighbours
        let other: [&Act; 8] = std::array::from_fn(|i| if i == 0 { &acts[0] } else { &acts[7 - i] });
        let b = dot_row_q_x8(dt, &row, other);
        assert_eq!(a[0].to_bits(), b[0].to_bits(), "{dt:?}");
    }
}

// =====================================================================================================================
// a tiny model with these weights: the format end to end
// =====================================================================================================================

mod model_level {
    use super::super::lora_tests::{assert_batches_equal_sequential, bpe_vocab, prompt, vocab_size, write_gguf, Tn, F32, HD, KVH, L};
    use super::super::new_arch_tests::{lcg, tmp_path, W};
    use super::*;

    // the tiny models of the other tests have 64 columns; these formats need 64 (Q2_0) or 128 (the other two): a wider tiny model
    const E2: usize = 128;
    const H2: usize = 8;
    const FF2: usize = 128;

    fn targets(i: usize) -> [(String, usize, usize); 7] {
        let p = |x: &str| format!("blk.{i}.{x}.weight");
        [
            (p("attn_q"), H2 * HD, E2),
            (p("attn_k"), KVH * HD, E2),
            (p("attn_v"), KVH * HD, E2),
            (p("attn_output"), E2, H2 * HD),
            (p("ffn_gate"), FF2, E2),
            (p("ffn_up"), FF2, E2),
            (p("ffn_down"), E2, FF2),
        ]
    }

    fn weights(arch: &str, seed: u64) -> Vec<(String, usize, usize, Vec<f32>)> {
        let mut s = seed;
        let mut out = Vec::new();
        let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
            let k = 1.5 / (cols as f32).sqrt() * 1.7;
            out.push((name, rows, cols, (0..rows * cols).map(|_| lcg(s) * k).collect::<Vec<f32>>()));
        };
        mat("token_embd.weight".into(), vocab_size(arch), E2, &mut s);
        for i in 0..L {
            for (n, r, c) in targets(i) {
                mat(n, r, c, &mut s);
            }
        }
        let mut norm = |name: String, s: &mut u64| out.push((name, 1, E2, (0..E2).map(|_| 1.0 + lcg(s) * 0.3).collect::<Vec<f32>>()));
        norm("output_norm.weight".into(), &mut s);
        for i in 0..L {
            for n in ["attn_norm", "ffn_norm"] {
                norm(format!("blk.{i}.{n}.weight"), &mut s);
            }
        }
        out
    }

    /// Writes the model with the projections AND the tied embedding in format `dt` (`None`: F32 everywhere).
    fn write(w: &[(String, usize, usize, Vec<f32>)], dt: Option<Dtype>, arch: &str, path: &std::path::Path) {
        let mut h = W::default();
        h.str("general.architecture", arch);
        let k = |s: &str| format!("{arch}.{s}");
        h.u32(&k("block_count"), L as u32);
        h.u32(&k("context_length"), 512);
        h.u32(&k("embedding_length"), E2 as u32);
        h.u32(&k("feed_forward_length"), FF2 as u32);
        h.u32(&k("attention.head_count"), H2 as u32);
        h.u32(&k("attention.head_count_kv"), KVH as u32);
        h.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
        h.f32(&k("rope.freq_base"), 10000.0);
        bpe_vocab(&mut h, arch);
        let ts: Vec<Tn> = w
            .iter()
            .map(|(n, r, c, v)| {
                let proj = (n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm")) || n == "token_embd.weight";
                let dims = if *r == 1 && n.contains("norm") { vec![*c] } else { vec![*c, *r] };
                match dt {
                    Some(dt) if proj => Tn { name: n.clone(), dims, ty: dt.ggml_id(), data: encode(dt, v) },
                    _ => Tn { name: n.clone(), dims, ty: F32, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() },
                }
            })
            .collect();
        write_gguf(&h, &ts, path);
    }

    /// The model in format `dt`, and the same model with F32 weights holding the DEQUANTIZED values of the first.
    fn pair(dt: Dtype, arch: &str, seed: u64) -> (Model, Model) {
        let base = weights(arch, seed);
        let (pq, pf) = (tmp_path("lowbit-model"), tmp_path("lowbit-model-f32"));
        write(&base, Some(dt), arch, &pq);
        let deq: Vec<_> = base
            .iter()
            .map(|(n, r, c, v)| {
                let proj = (n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm")) || n == "token_embd.weight";
                if proj {
                    let mut o = vec![0f32; v.len()];
                    dequant_row(dt, &encode(dt, v), &mut o);
                    (n.clone(), *r, *c, o)
                } else {
                    (n.clone(), *r, *c, v.clone())
                }
            })
            .collect();
        write(&deq, None, arch, &pf);
        let m = (Model::load_with(&pq, false).unwrap(), Model::load_with(&pf, false).unwrap());
        std::fs::remove_file(&pq).ok();
        std::fs::remove_file(&pf).ok();
        m
    }

    #[test]
    fn prefill_in_batches_equals_token_by_token_strictly_with_low_bit_weights() {
        for dt in FORMATS {
            for arch in ["llama", "qwen2"] {
                let (m, _) = pair(dt, arch, 91);
                // repack on and off are the same for these formats (they are never repacked), both are loaded by `load_with`
                assert_batches_equal_sequential(&m, &format!("{dt:?} {arch}")).unwrap();
            }
        }
    }

    #[test]
    fn the_model_matches_the_same_weights_in_f32() {
        for dt in FORMATS {
            let (m, f) = pair(dt, "llama", 92);
            let toks = prompt();
            let (mut a, mut b) = (m.new_session(128), f.new_session(128));
            for (i, &t) in toks.iter().enumerate() {
                let last = i + 1 == toks.len();
                m.forward(&mut a, t, i, last);
                f.forward(&mut b, t, i, last);
            }
            let (la, lb) = (&a.logits, &b.logits);
            let top = |l: &[f32]| l.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
            let mx = lb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = la.iter().zip(lb.iter()).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(worst <= 0.08 * mx.max(1.0), "{dt:?}: worst logit gap {worst} (max |logit| {mx})");
            // the best token of one model is, in the other, within the worst gap of the best (a near tie may flip the order)
            assert!(lb[top(la)] >= lb[top(lb)] - 2.0 * worst, "{dt:?}: the best token differs by more than the gap");
            // the comparison is not empty: the low-bit path really ran (its logits are not bit-equal to F32's)
            assert!(la.iter().zip(lb.iter()).any(|(x, y)| x.to_bits() != y.to_bits()), "{dt:?}");
        }
    }
}

// =====================================================================================================================
// a real file (ignored: needs a GGUF with these tensors)
// =====================================================================================================================

/// `BURITI_TEST_MODEL=<gguf> cargo test real_file_layout_sanity -- --ignored --nocapture`: reads the first blocks of the first tensor of
/// each of the three formats and checks that the position of the scale is the assumed one (every scale a finite, small, non-negative
/// number; reading the wrong two bytes gives garbage exponents in most blocks) and prints what the quants look like.
#[test]
#[ignore]
fn real_file_layout_sanity() {
    let Ok(path) = std::env::var("BURITI_TEST_MODEL") else {
        eprintln!("set BURITI_TEST_MODEL to a GGUF file with Q1_0, Q2_0 or PTQ1_0 tensors");
        return;
    };
    let g = gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
    let mut names: Vec<&String> = g.tensors.keys().collect();
    names.sort();
    let mut checked = 0;
    for dt in FORMATS {
        let Some(name) = names.iter().find(|n| gguf::Gguf::dtype_of(&g.tensors[n.as_str()]) == Some(dt)) else { continue };
        let info = &g.tensors[name.as_str()];
        let (be, bb) = dt.block();
        let rows: usize = info.dims[1..].iter().product();
        let nblocks = (info.dims[0] / be * rows).min(4000);
        let bytes = &g.mmap[info.offset..info.offset + nblocks * bb];
        let (mut bad, mut dmax, mut dsum) = (0usize, 0f32, 0f64);
        let mut hist = [0usize; 4];
        for blk in bytes.chunks_exact(bb) {
            let d = f16_to_f32(u16::from_le_bytes([blk[d_off(dt)], blk[d_off(dt) + 1]]));
            if !(d.is_finite() && (0.0..64.0).contains(&d)) {
                bad += 1;
            } else {
                dmax = dmax.max(d);
                dsum += d as f64;
            }
            if dt == Dtype::Q2_0 {
                for j in 0..64 {
                    hist[((blk[2 + j / 4] >> (2 * (j % 4))) & 3) as usize] += 1;
                }
            }
        }
        eprintln!("{dt:?} {name}: {nblocks} blocks, {bad} scales out of range, max d {dmax}, mean d {:.5}, Q2_0 code histogram {hist:?}", dsum / nblocks.max(1) as f64);
        assert_eq!(bad, 0, "{dt:?}: the scale is not where lowbit.rs assumes it is");
        checked += 1;
    }
    assert!(checked > 0, "no tensor of the three formats in {path}");
}
