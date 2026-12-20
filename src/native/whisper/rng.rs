//! The random numbers of whisper.cpp's sampling, so that beam search and temperature fallback give the same tokens as the
//! reference: `std::mt19937` seeded once per transcription per decoder slot (slot j with seed j) and
//! `std::discrete_distribution` as the MSVC and libstdc++ libraries compute it for a 32-bit generator: two draws make one
//! double in [0, 1) as `(a + b * 2^32) / 2^64`, looked up in the running sum of the normalised weights.

use std::sync::{Arc, Mutex, MutexGuard};

use super::tokens::plant28;

/// whisper.cpp's `WHISPER_MAX_DECODERS`.
pub(crate) const MAX_DECODERS: usize = 8;

/// `std::mt19937`.
#[derive(Clone)]
pub(crate) struct Mt19937 {
    s: [u32; 624],
    i: usize,
}

impl Mt19937 {
    pub(crate) fn new(seed: u32) -> Mt19937 {
        let mut s = [0u32; 624];
        s[0] = seed;
        for i in 1..624 {
            s[i] = 1_812_433_253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { s, i: 624 }
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for i in 0..624 {
                let y = (self.s[i] & 0x8000_0000) | (self.s[(i + 1) % 624] & 0x7fff_ffff);
                self.s[i] = self.s[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & if plant28(6) { 0x9d2c_0000 } else { 0x9d2c_5680 };
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// A double in [0, 1) from two draws, the low word first.
    pub(crate) fn uniform(&mut self) -> f64 {
        let a = f64::from(self.next_u32());
        let b = if plant28(7) { 0.0 } else { f64::from(self.next_u32()) };
        let v = (a + b * 4_294_967_296.0) / 18_446_744_073_709_551_616.0;
        v.min(1.0 - f64::EPSILON / 2.0)
    }
}

/// `std::discrete_distribution` over `f32` weights.
pub(crate) struct Discrete {
    cdf: Vec<f64>,
}

impl Discrete {
    pub(crate) fn new(weights: &[f32]) -> Discrete {
        let sum: f64 = weights.iter().map(|&w| f64::from(w)).sum();
        let mut acc = 0.0;
        let cdf = weights
            .iter()
            .map(|&w| {
                acc += if sum > 0.0 { f64::from(w) / sum } else { 0.0 };
                acc
            })
            .collect();
        Discrete { cdf }
    }

    /// The first index whose running sum reaches the draw (the last one when rounding leaves the sum short).
    pub(crate) fn draw(&self, rng: &mut Mt19937) -> usize {
        let u = rng.uniform();
        self.cdf.partition_point(|&c| c < u).min(self.cdf.len().saturating_sub(1))
    }
}

/// The generators of one transcription: they keep their state over all windows and temperatures (whisper.cpp seeds them
/// once per `whisper_full` call).
#[derive(Clone)]
pub struct Samplers(Arc<Mutex<Vec<Mt19937>>>);

impl Default for Samplers {
    fn default() -> Self {
        Samplers(Arc::new(Mutex::new((0..MAX_DECODERS as u32).map(|j| Mt19937::new(if plant28(2) { 0 } else { j })).collect())))
    }
}

impl Samplers {
    pub(crate) fn lock(&self) -> MutexGuard<'_, Vec<Mt19937>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_matches_the_standard() {
        let mut g = Mt19937::new(5489);
        let mut last = 0;
        for _ in 0..10_000 {
            last = g.next_u32();
        }
        assert_eq!(last, 4_123_659_995, "the value the C++ standard requires");
        assert_eq!(Mt19937::new(0).next_u32(), 2_357_136_044);
        assert_eq!(Mt19937::new(1).next_u32(), 1_791_095_845);
    }

    #[test]
    fn discrete_draws_use_two_words_each() {
        let mut g = Mt19937::new(1);
        let d = Discrete::new(&[1.0, 2.0, 1.0]);
        let got: Vec<usize> = (0..12).map(|_| d.draw(&mut g)).collect();
        assert_eq!(got, vec![2, 2, 0, 2, 0, 1, 1, 1, 2, 2, 1, 1]);
        let mut g = Mt19937::new(0);
        for want in [0.5928, 0.8443, 0.8579, 0.8473] {
            assert!((g.uniform() - want).abs() < 1e-4);
        }
    }

    #[test]
    fn each_slot_has_its_own_seed() {
        let s = Samplers::default();
        let mut g = s.lock();
        assert_eq!(g.len(), MAX_DECODERS);
        assert_eq!(g[0].next_u32(), 2_357_136_044);
        assert_eq!(g[1].next_u32(), 1_791_095_845);
    }
}
