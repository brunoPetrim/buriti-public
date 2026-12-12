//! Reproducible noise for the image engine: the Philox 4x32-10 generator exactly as stable-diffusion.cpp's `--rng cuda`
//! (`PhiloxRNG`, an imitation of the generator of AUTOMATIC1111's `modules/rng_philox.py`), so that the same seed gives the same
//! initial latent in both programs (SPEC E.2, the image-generation study).
//!
//! One call `randn(n)` draws `n` values with the counter `(offset, 0, i, 0)` and the key `(seed lo, seed hi)`; after the call the
//! offset grows by one, so a second call (the noise of an ancestral sampler) is independent of the first. Only the `sin` branch
//! of the Box-Muller transform is used (as sd.cpp does). All arithmetic after the integer rounds is f32, like the C code.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Test-only planted defects (`BURITI_PLANT_IG3=<n>`; 20 = the key is not bumped after round 3, 21 = cos instead of sin).
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_IG3").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// The 10 rounds of Philox 4x32 on one counter (the textbook function: the Random123 known-answer vectors test it).
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut c, mut k0, mut k1) = (counter, key[0], key[1]);
    for round in 0..10 {
        let v1 = (c[0] as u64) * (M0 as u64);
        let v2 = (c[2] as u64) * (M1 as u64);
        c = [((v2 >> 32) as u32) ^ c[1] ^ k0, v2 as u32, ((v1 >> 32) as u32) ^ c[3] ^ k1, v1 as u32];
        if round < 9 && !(plant(20) && round == 3) {
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
        }
    }
    c
}

/// A seeded generator; every `randn` call uses the next offset.
pub struct Philox {
    seed: u64,
    offset: u32,
}

impl Philox {
    pub fn new(seed: u64) -> Philox {
        Philox { seed, offset: 0 }
    }

    /// Standard normal values for the flat indices `0..n` (the order of the tensor in memory: width fastest).
    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        const TWO32_INV: f32 = 2.3283064e-10;
        const TWO32_INV_2PI: f32 = 2.3283064e-10 * 6.2831855;
        let key = [(self.seed & 0xFFFF_FFFF) as u32, (self.seed >> 32) as u32];
        let off = self.offset;
        self.offset = self.offset.wrapping_add(1);
        (0..n)
            .map(|i| {
                let r = philox4x32_10([off, 0, i as u32, 0], key);
                let x = r[0] as f32;
                let y = r[1] as f32;
                let u = x * TWO32_INV + TWO32_INV / 2.0;
                let v = y * TWO32_INV_2PI + TWO32_INV_2PI / 2.0;
                let s = (-2.0f32 * u.ln()).sqrt();
                if plant(21) {
                    s * v.cos()
                } else {
                    s * v.sin()
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The known-answer vectors of the Random123 distribution (`kat_vectors`, philox4x32 10 rounds).
    #[test]
    fn philox_known_answers() {
        assert_eq!(philox4x32_10([0, 0, 0, 0], [0, 0]), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
        assert_eq!(
            philox4x32_10([0xffffffff; 4], [0xffffffff, 0xffffffff]),
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
        );
        assert_eq!(
            philox4x32_10([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0]),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    /// A one-round-at-a-time naive implementation with explicit 64-bit products, written independently of the function above.
    fn naive(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
        let mut c = counter.map(|v| v as u64);
        let mut k = key.map(|v| v as u64);
        for r in 0..10 {
            let p0 = c[0] * M0 as u64;
            let p1 = c[2] * M1 as u64;
            let n0 = (p1 >> 32) ^ c[1] ^ k[0];
            let n1 = p1 & 0xFFFF_FFFF;
            let n2 = (p0 >> 32) ^ c[3] ^ k[1];
            let n3 = p0 & 0xFFFF_FFFF;
            c = [n0, n1, n2, n3];
            if r != 9 {
                k[0] = (k[0] + W0 as u64) & 0xFFFF_FFFF;
                k[1] = (k[1] + W1 as u64) & 0xFFFF_FFFF;
            }
        }
        c.map(|v| v as u32)
    }

    #[test]
    fn philox_matches_naive_for_many_counters() {
        for seed in [0u64, 1, 42, 0xDEAD_BEEF_1234_5678] {
            let key = [(seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32];
            for off in 0..3u32 {
                for i in [0u32, 1, 7, 4095, 65535, 0x8000_0000] {
                    assert_eq!(philox4x32_10([off, 0, i, 0], key), naive([off, 0, i, 0], key));
                }
            }
        }
    }

    #[test]
    fn randn_is_deterministic_normal_and_offsets_differ() {
        let mut g = Philox::new(42);
        let a = g.randn(20000);
        let b = g.randn(20000); // the next offset: a different stream
        let mut g2 = Philox::new(42);
        assert_eq!(a, g2.randn(20000));
        assert_ne!(a[..100], b[..100]);
        assert_ne!(Philox::new(43).randn(100), a[..100].to_vec());
        for s in [&a, &b] {
            let n = s.len() as f64;
            let mean = s.iter().map(|&v| v as f64).sum::<f64>() / n;
            let var = s.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
            assert!(mean.abs() < 0.03, "mean {mean}");
            assert!((var - 1.0).abs() < 0.05, "variance {var}");
            assert!(s.iter().all(|v| v.is_finite()));
        }
    }

    /// The values themselves for seed 42, offset 0, in a naive f64 Box-Muller of the integer stream (tolerance for f32 ln/sin).
    #[test]
    fn randn_matches_f64_box_muller_of_the_integer_stream() {
        let mut g = Philox::new(42);
        let got = g.randn(64);
        for (i, &gv) in got.iter().enumerate() {
            let r = naive([0, 0, i as u32, 0], [42, 0]);
            let (x, y) = (r[0] as f32 as f64, r[1] as f32 as f64);
            let k = 2.3283064e-10f64;
            let u = x * k + k / 2.0;
            let v = y * k * 6.2831855 + k * 6.2831855 / 2.0;
            let want = (-2.0 * u.ln()).sqrt() * v.sin();
            assert!((gv as f64 - want).abs() < 2e-4 * (1.0 + want.abs()), "i={i}: {gv} vs {want}");
        }
    }
}
