//! MXFP4 (D153) tests: the format, the float reference, the 1/4/8 kernels (strict equality), the generic fallback and a
//! tiny synthetic model that runs the format end to end. The expected values come from the OCP definition written out
//! in `spec_value` (sign, 2 exponent bits, 1 mantissa bit), NOT from the table the kernels use, so a wrong table entry
//! or a wrong nibble order fails here. No real MXFP4 model exists on the development machine: everything is synthetic.

use crate::native::gguf::{self, Dtype};
use crate::native::kernels::{dot_row_q, dot_row_q_impl, dot_row_q_x4, dot_row_q_x8, Act};
use crate::native::model::Model;
use crate::native::mxfp4::{dequant_block, e8m0_half, KVALUES_MXFP4};
use crate::native::quant::{dequant_row, dot_row};

const BLK: usize = 17;

/// The E2M1 value of a 4-bit code, straight from the format definition (independent of `KVALUES_MXFP4`).
fn spec_value(code: u8) -> f64 {
    let (s, e, m) = ((code >> 3) & 1, (code >> 1) & 3, code & 1);
    let mag = if e == 0 { m as f64 * 0.5 } else { (1.0 + m as f64 * 0.5) * 2f64.powi(e as i32 - 1) };
    if s == 1 {
        -mag
    } else {
        mag
    }
}

/// `2^(e - 127)` for the E8M0 scale, exactly (f64 holds every case, including the f32-subnormal ones).
fn spec_scale(e: u8) -> f64 {
    2f64.powi(e as i32 - 127)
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

/// Encodes `vals` (a multiple of 32) as MXFP4: per block the smallest E8M0 scale with `amax <= 6 * scale`, then the
/// nearest E2M1 magnitude with the sign bit. Used by the synthetic model (the engine has no MXFP4 quantizer).
pub(crate) fn encode_mxfp4(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::new();
    for blk in vals.chunks(32) {
        let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        let e = if amax == 0.0 { 0 } else { (127.0 + (amax / 6.0).log2().ceil()).clamp(1.0, 254.0) as u8 };
        let s = spec_scale(e);
        let code = |v: f32| -> u8 {
            let mut best = (f64::MAX, 0u8);
            for c in 0..16u8 {
                let d = (spec_value(c) * s - v as f64).abs();
                if d < best.0 {
                    best = (d, c);
                }
            }
            best.1
        };
        out.push(e);
        for j in 0..16 {
            out.push(code(blk[j]) | (code(blk[j + 16]) << 4));
        }
    }
    out
}

/// A row of `nb` random blocks: scales in a normal range, random nibbles.
fn random_row(rng: &mut Rng, nb: usize) -> Vec<u8> {
    let mut row: Vec<u8> = (0..nb * BLK).map(|_| (rng.next() & 0xFF) as u8).collect();
    for b in 0..nb {
        row[b * BLK] = 112 + (rng.next() % 24) as u8;
    }
    row
}

#[test]
fn the_type_is_ggml_39_with_17_byte_blocks_of_32() {
    assert_eq!(Dtype::MXFP4.ggml_id(), 39);
    assert_eq!(Dtype::MXFP4.block(), (32, 17));
    assert_eq!(Dtype::MXFP4 as usize, Dtype::NAMES.iter().position(|n| *n == "MXFP4").unwrap());
    assert!(!Dtype::MXFP4.is_ik(), "MXFP4 must not go through the Q2_K/IQ code");
    // the GGUF builder + reader accept the type and check whole blocks
    let mut b = gguf::GgufBuilder::with_capacity(0);
    b.add_tensor("w", &[64, 3], Dtype::MXFP4, &vec![0x77u8; 6 * BLK]).unwrap();
    assert!(b.add_tensor("bad", &[33, 1], Dtype::MXFP4, &[0u8; BLK]).is_err(), "33 is not whole blocks");
    // the quantizer module knows the id too (it reads, never writes, this type)
    assert_eq!(crate::quantize::kernels::from_ggml_id(39), Some(Dtype::MXFP4));
    assert!(!crate::quantize::kernels::can_produce(Dtype::MXFP4));
}

#[test]
fn all_16_code_points_with_the_low_nibble_first() {
    // lower half of the byte = element j, upper half = element j + 16; make the two different on purpose
    let mut blk = vec![0u8; BLK];
    blk[0] = 127; // scale 1
    for j in 0..16 {
        blk[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut out = [0f32; 32];
    dequant_block(&blk, &mut out);
    for j in 0..16 {
        assert_eq!(out[j] as f64, spec_value(j as u8), "low nibble of byte {j}");
        assert_eq!(out[j + 16] as f64, spec_value((15 - j) as u8), "high nibble of byte {j}");
    }
    // the eight magnitudes, spelled out
    let mags: Vec<f64> = (0..8).map(spec_value).collect();
    assert_eq!(mags, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
    // code 8 is -0: equal to 0
    assert_eq!(spec_value(8), 0.0);
    assert_eq!(out[16 + 7], 0.0); // element 23 = high nibble of byte 7 = code 8
    // the table the kernels use is exactly the doubled spec
    for c in 0..16u8 {
        assert_eq!(KVALUES_MXFP4[c as usize] as f64, spec_value(c) * 2.0, "table entry {c}");
    }
}

#[test]
fn e8m0_scales_including_the_extremes() {
    for e in 0..=255u8 {
        let want = spec_scale(e) / 2.0;
        let got = e8m0_half(e) as f64;
        if e == 255 {
            // OCP says NaN; ggml (and this engine) read it as the finite 2^127 (module note in mxfp4.rs)
            assert_eq!(got, 2f64.powi(127));
        } else {
            assert_eq!(got, want, "e = {e}");
        }
    }
    assert_eq!(e8m0_half(127), 0.5);
    assert!(e8m0_half(0) > 0.0, "e = 0 is a (subnormal) positive scale, not zero");
    // a block with scale 0, 1, 254 and 255 dequantizes to the product, finite everywhere
    for e in [0u8, 1, 2, 126, 127, 128, 253, 254, 255] {
        let mut blk = vec![0x5Eu8; BLK]; // low nibble 14 (-8), high nibble 5 (+3)
        blk[0] = e;
        let mut out = [0f32; 32];
        dequant_block(&blk, &mut out);
        let s = if e == 255 { 2f64.powi(128) } else { spec_scale(e) }; // 255: ggml reading, see above
        // the largest scales overflow f32 on the largest codes (to infinity, by IEEE): compare after the same rounding
        assert_eq!(out[0], (spec_value(14) * s) as f32, "e = {e}");
        assert_eq!(out[31], (spec_value(5) * s) as f32, "e = {e}");
        assert!(out.iter().all(|v| !v.is_nan()));
    }
}

/// Integer activations with |max| = 127 in every block give an `Act` with scale exactly 1 and the values unchanged, and
/// power-of-two scales keep every partial sum exact: the kernels must then EQUAL the float reference bit for bit.
#[test]
fn kernels_equal_the_float_reference_exactly_on_exact_data() {
    let mut rng = Rng(0xA5A5_1234_9876_4321);
    for nb in [1usize, 2, 3, 4, 5, 7, 8, 13] {
        for trial in 0..6 {
            let mut row = random_row(&mut rng, nb);
            for b in 0..nb {
                row[b * BLK] = 124 + (rng.next() % 5) as u8; // 2^-3 .. 2^1: every partial sum stays below 2^24 steps
            }
            let x: Vec<f32> = (0..nb * 32)
                .map(|i| if i % 32 == 5 { 127.0 } else { (rng.next() % 255) as i32 as f32 - 127.0 })
                .collect();
            let act = Act::new(Dtype::MXFP4, &x).unwrap();
            // reference: f64 over the spec definition (no table), then one rounding to f32
            let mut want = 0f64;
            for (b, blk) in row.chunks_exact(BLK).enumerate() {
                for j in 0..16 {
                    want += spec_value(blk[1 + j] & 0xF) * spec_scale(blk[0]) * x[b * 32 + j] as f64;
                    want += spec_value(blk[1 + j] >> 4) * spec_scale(blk[0]) * x[b * 32 + j + 16] as f64;
                }
            }
            let want = want as f32;
            // the engine's own float reference agrees (dequant path)
            assert_eq!(dot_row(Dtype::MXFP4, &row, &x), want, "float reference, nb {nb} trial {trial}");
            let acts: Vec<&Act> = vec![&act; 8];
            let k1 = dot_row_q(Dtype::MXFP4, &row, &act);
            let k4 = dot_row_q_x4(Dtype::MXFP4, &row, [acts[0], acts[1], acts[2], acts[3]]);
            let k8 = dot_row_q_x8(Dtype::MXFP4, &row, std::array::from_fn(|i| acts[i]));
            let kg = dot_row_q_impl(Dtype::MXFP4, &row, &act);
            assert_eq!(k1, want, "dispatch x1, nb {nb} trial {trial}");
            assert_eq!(kg, want, "generic, nb {nb} trial {trial}");
            assert!(k4.iter().all(|v| *v == want), "x4 {k4:?} vs {want}");
            assert!(k8.iter().all(|v| *v == want), "x8 {k8:?} vs {want}");
        }
    }
}

/// Random activations and scales: close to the float reference (activation quantization noise only), the x4/x8 kernels
/// bit-identical to the single one for every activation, and the generic fallback close to the dispatched kernel.
#[test]
fn kernels_1_4_8_are_strictly_equal_and_close_to_the_reference() {
    let mut rng = Rng(0x1357_9BDF_2468_ACE0);
    for nb in [1usize, 2, 3, 5, 6, 7, 9, 13, 14] {
        for trial in 0..8 {
            let row = random_row(&mut rng, nb);
            let xs: Vec<Vec<f32>> = (0..8).map(|_| (0..nb * 32).map(|_| rng.f() * 3.0).collect()).collect();
            let acts: Vec<Act> = xs.iter().map(|x| Act::new(Dtype::MXFP4, x).unwrap()).collect();
            let r8: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
            let r4: [&Act; 4] = std::array::from_fn(|i| &acts[i]);
            let k4 = dot_row_q_x4(Dtype::MXFP4, &row, r4);
            let k8 = dot_row_q_x8(Dtype::MXFP4, &row, r8);
            let mut w = vec![0f32; nb * 32];
            dequant_row(Dtype::MXFP4, &row, &mut w);
            for k in 0..8 {
                let single = dot_row_q(Dtype::MXFP4, &row, &acts[k]);
                assert_eq!(k8[k].to_bits(), single.to_bits(), "x8 act {k} nb {nb} trial {trial}");
                if k < 4 {
                    assert_eq!(k4[k].to_bits(), single.to_bits(), "x4 act {k} nb {nb} trial {trial}");
                }
                let reference = dot_row(Dtype::MXFP4, &row, &xs[k]);
                let scale: f32 = w.iter().zip(&xs[k]).map(|(a, b)| (a * b).abs()).sum();
                assert!((single - reference).abs() <= 0.02 * scale + 1e-6, "act {k}: kernel {single}, reference {reference}, scale {scale}");
                let generic = dot_row_q_impl(Dtype::MXFP4, &row, &acts[k]);
                assert!((single - generic).abs() <= 1e-5 * scale + 1e-12, "generic {generic} vs dispatch {single}");
            }
        }
    }
}

#[test]
fn a_zero_weight_block_and_extreme_scales_stay_finite_and_exact() {
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.37).collect();
    let act = Act::new(Dtype::MXFP4, &x).unwrap();
    let mut row = vec![0u8; 2 * BLK];
    row[0] = 200; // an enormous scale on all-zero codes: still exactly 0
    row[BLK] = 0;
    assert_eq!(dot_row_q(Dtype::MXFP4, &row, &act), 0.0);
    // the largest finite scale on the largest code: a big finite number, the same in every kernel
    row[0] = 254;
    row[1..17].fill(0x77);
    let v = dot_row_q(Dtype::MXFP4, &row, &act);
    assert!(v.is_finite() || v.is_infinite()); // may overflow f32 by design; must not panic
    let a4 = dot_row_q_x4(Dtype::MXFP4, &row, [&act, &act, &act, &act]);
    assert!(a4.iter().all(|r| r.to_bits() == v.to_bits()));
    // the tiniest scale (subnormal) on the largest code: tiny, finite, equal to the reference
    row[0] = 0;
    row[BLK] = 0;
    let t = dot_row_q(Dtype::MXFP4, &row, &act);
    let want = dot_row(Dtype::MXFP4, &row, &x);
    assert!(t.is_finite() && (t - want).abs() <= 0.05 * want.abs() + 1e-43, "tiny scale: kernel {t}, reference {want}");
}

// ---- a tiny model with MXFP4 projections: the format end to end (batch == sequential, and against dequantized F32) ----

mod model_level {
    use super::super::golden_tests::{write_model, Gt};
    use super::super::lora_tests::{assert_batches_equal_sequential, base_weights, prompt};
    use super::super::new_arch_tests::tmp_path;
    use super::*;

    /// Writes the same model twice: MXFP4 projections, and F32 projections holding the DEQUANTIZED MXFP4 values.
    fn pair(arch: &str, seed: u64) -> (Model, Model) {
        let base = base_weights(arch, seed);
        let (pm, pf) = (tmp_path("mxfp4-model"), tmp_path("mxfp4-model-f32"));
        write_model(&base, Gt::MXFP4, true, arch, &pm);
        let deq: Vec<_> = base
            .iter()
            .map(|(n, r, c, v)| {
                let proj = n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm");
                if proj || n == "token_embd.weight" {
                    let enc = encode_mxfp4(v);
                    let mut o = vec![0f32; v.len()];
                    dequant_row(Dtype::MXFP4, &enc, &mut o);
                    (n.clone(), *r, *c, o)
                } else {
                    (n.clone(), *r, *c, v.clone())
                }
            })
            .collect();
        write_model(&deq, Gt::F32, false, arch, &pf);
        (Model::load_with(&pm, false).unwrap(), Model::load_with(&pf, false).unwrap())
    }

    #[test]
    fn prefill_in_batches_equals_token_by_token_strictly_with_mxfp4_weights() {
        for arch in ["llama", "qwen2"] {
            let (m, _) = pair(arch, 77);
            assert_batches_equal_sequential(&m, &format!("mxfp4 {arch}")).unwrap();
        }
    }

    #[test]
    fn the_model_matches_the_same_weights_in_f32() {
        for arch in ["llama", "qwen2"] {
            let (m, f) = pair(arch, 78);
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
            assert!(worst <= 0.05 * mx.max(1.0), "{arch}: worst logit gap {worst} (max |logit| {mx})");
            assert_eq!(top(la), top(lb), "{arch}: the best token differs");
            // the comparison is not empty: the MXFP4 path really ran (its logits are not bit-equal to F32's)
            assert!(la.iter().zip(lb.iter()).any(|(x, y)| x.to_bits() != y.to_bits()));
        }
    }
}
