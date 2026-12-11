//! YaRN RoPE as llama.cpp b12606 computes it for gpt-oss (`ggml_rope_yarn_corr_dims`, `rope_yarn_ramp`, `rope_yarn`,
//! `ggml_rope_cache_init` in ggml-cpu/ops.cpp). NeoX layout: pair `k` is `(x[k], x[k + n_dims/2])`.
//!
//! gpt-oss: `n_dims` 64 (= head_dim, no partial rope), base 150000, factor 32 (so `freq_scale` = 1/32), original context
//! 4096, `beta_fast` 32, `beta_slow` 1, `ext_factor` 1. llama.cpp hands ggml `attn_factor` = 1 (it cancels the log term it
//! would otherwise apply twice), and ggml multiplies cos and sin by `1 + 0.1 ln(1/freq_scale)` = 1.34657 when
//! `ext_factor != 0`. Both Q and K are rotated this way, so the attention logits carry that factor squared (1.8132).
//!
//! `truncate`: llama.cpp b12606 never calls `ggml_rope_set_truncate`, so the correction dimensions are floored/ceiled
//! ([8, 18] for gpt-oss). The Hugging Face config says `"truncate": false` ([8.09, 17.40]). The engine follows llama.cpp
//! because that is what it is validated against; `truncate: false` is kept so the difference can be measured in Phase B.

#[derive(Clone, Copy, Debug)]
pub(crate) struct Yarn {
    pub n_dims: usize,
    pub n_ctx_orig: usize,
    pub base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub truncate: bool,
}

impl Yarn {
    /// The values of `gpt-oss.rope.*` in the 20B file (the 120B has the same).
    pub(crate) fn gpt_oss() -> Yarn {
        Yarn { n_dims: 64, n_ctx_orig: 4096, base: 150000.0, freq_scale: 1.0 / 32.0, ext_factor: 1.0, attn_factor: 1.0, beta_fast: 32.0, beta_slow: 1.0, truncate: true }
    }

    fn corr_dim(&self, n_rot: f32) -> f32 {
        self.n_dims as f32 * (self.n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * self.base.ln())
    }

    /// First and last pair index of the blend zone.
    pub(crate) fn corr_dims(&self) -> [f32; 2] {
        let mut start = self.corr_dim(self.beta_fast);
        let mut end = self.corr_dim(self.beta_slow);
        if self.truncate {
            start = start.floor();
            end = end.ceil();
        }
        [start.max(0.0), end.min((self.n_dims - 1) as f32)]
    }

    /// 1 below the zone (frequency kept: extrapolation), 0 above it (frequency divided by the factor: interpolation).
    pub(crate) fn ramp(low: f32, high: f32, i0: usize) -> f32 {
        let y = ((i0 / 2) as f32 - low) / (high - low).max(0.001);
        1.0 - y.clamp(0.0, 1.0)
    }

    /// `cos` and `sin` of the `n_dims / 2` pairs at position `pos`, already multiplied by the magnitude factor. Like ggml the
    /// angle is carried by repeated multiplication with `base^(-2/n_dims)` in f32.
    pub(crate) fn cos_sin(&self, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half = self.n_dims / 2;
        let theta_scale = self.base.powf(-2.0 / self.n_dims as f32);
        let corr = self.corr_dims();
        let (mut cos, mut sin) = (Vec::with_capacity(half), Vec::with_capacity(half));
        let mut theta = pos as f32;
        for k in 0..half {
            let theta_interp = self.freq_scale * theta;
            let mut t = theta_interp;
            let mut mscale = self.attn_factor;
            if self.ext_factor != 0.0 {
                let mix = Self::ramp(corr[0], corr[1], 2 * k) * self.ext_factor;
                t = theta_interp * (1.0 - mix) + theta * mix;
                mscale *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln();
            }
            cos.push(t.cos() * mscale);
            sin.push(t.sin() * mscale);
            theta *= theta_scale;
        }
        (cos, sin)
    }
}

impl Yarn {
    /// Dense models (Qwen3 R1-0528-8B, GGUF `rope.scaling.type = yarn`): the frequency of every pair, `theta^(-2k/n) * (freq_scale * (1 - mix) + mix)`,
    /// with the same blend as `cos_sin`, plus the factor that multiplies cos and sin (`attn_factor * (1 + 0.1 ln(1/freq_scale))`, what ggml does
    /// when `ext_factor != 0`; llama.cpp passes the file's `rope.scaling.attn_factor`, 1 when absent). The engine then rotates by
    /// `pos * freq` (`model.rs::rope`) like every other dense model. `beta_fast` 32, `beta_slow` 1, `ext_factor` 1 and the floor/ceil of the
    /// correction zone are llama.cpp b12606's defaults for a file that does not carry the `yarn_*` keys.
    pub(crate) fn dense_pair_freqs(n_dims: usize, base: f32, n_ctx_orig: usize, factor: f32, attn_factor: f32) -> (Vec<f32>, f32) {
        let y = Yarn { n_dims, n_ctx_orig, base, freq_scale: 1.0 / factor, ext_factor: 1.0, attn_factor, beta_fast: 32.0, beta_slow: 1.0, truncate: true };
        let corr = y.corr_dims();
        let freqs = (0..n_dims / 2)
            .map(|k| {
                let mix = Self::ramp(corr[0], corr[1], 2 * k) * y.ext_factor;
                base.powf(-(2.0 * k as f32) / n_dims as f32) * (y.freq_scale * (1.0 - mix) + mix)
            })
            .collect();
        (freqs, attn_factor * (1.0 + 0.1 * (1.0 / y.freq_scale).ln()))
    }
}

/// Rotates one head in place with the tables of `Yarn::cos_sin` (NeoX pairs).
pub(crate) fn rope_neox(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let h = x.len() / 2;
    assert!(cos.len() == h && sin.len() == h, "rope tables must have n_dims/2 entries");
    for i in 0..h {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * cos[i] - b * sin[i];
        x[i + h] = a * sin[i] + b * cos[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(name: &str, a: f32, b: f64, tol: f64) {
        assert!(((a as f64) - b).abs() <= tol * b.abs().max(1.0), "{name}: got {a}, expected {b}");
    }

    #[test]
    fn dense_yarn_of_qwen3_r1_0528_matches_the_double_precision_reference() {
        // Qwen3 8B R1-0528 (n_dims 128, base 1e6, original context 32768, factor 4): zone [23, 40] (floor of 23.596, ceil of 39.651);
        // expected values computed in double precision by node from the same formulas (see DECISION-DRAFT of v1)
        let (f, ms) = Yarn::dense_pair_freqs(128, 1.0e6, 32768, 4.0, 1.0);
        assert_eq!(f.len(), 64);
        close("mscale", ms, 1.138629436111989, 1e-6);
        for (k, want) in [(0, 1.0), (5, 0.33982083289425596), (23, 0.0069783058485986633), (31, 0.00080295972754523034), (32, 0.00060294117647058821), (40, 0.000044456985250973067), (41, 0.000035825314255924068), (63, 3.1023444018792988e-7)] {
            assert!(((f[k] as f64) - want).abs() <= 2e-6 * want, "pair {k}: {} vs {want}", f[k]);
        }
        // the file's own attn_factor multiplies the magnitude
        close("mscale with attn_factor 0.5", Yarn::dense_pair_freqs(128, 1.0e6, 32768, 4.0, 0.5).1, 0.5 * 1.138629436111989, 1e-6);
        // and the dense frequencies agree with the table of the gpt-oss path (same formulas) at a short position
        let y = Yarn { n_dims: 128, n_ctx_orig: 32768, base: 1.0e6, freq_scale: 0.25, ext_factor: 1.0, attn_factor: 1.0, beta_fast: 32.0, beta_slow: 1.0, truncate: true };
        let (c, s) = y.cos_sin(7);
        for k in 0..64 {
            let a = 7.0 * f[k];
            assert!((c[k] - a.cos() * ms).abs() < 2e-3 && (s[k] - a.sin() * ms).abs() < 2e-3, "pair {k}");
        }
    }

    #[test]
    fn correction_zone_of_gpt_oss() {
        // 64 * ln(4096 / (32 * 2 pi)) / (2 ln 150000) = 8.0928 and with beta 1: 17.3980 (worked out by hand and by the node reference)
        let y = Yarn::gpt_oss();
        assert_eq!(y.corr_dims(), [8.0, 18.0]);
        let hf = Yarn { truncate: false, ..y }.corr_dims();
        close("hf start", hf[0], 8.092779115512402, 1e-5);
        close("hf end", hf[1], 17.39802450158856, 1e-5);
    }

    #[test]
    fn ramp_is_one_below_the_zone_half_in_the_middle_zero_above() {
        assert_eq!(Yarn::ramp(8.0, 18.0, 2 * 3), 1.0);
        assert_eq!(Yarn::ramp(8.0, 18.0, 2 * 13), 0.5);
        assert_eq!(Yarn::ramp(8.0, 18.0, 2 * 20), 0.0);
        assert_eq!(Yarn::ramp(8.0, 18.0, 2 * 8), 1.0); // the first pair of the zone is still extrapolated
        assert_eq!(Yarn::ramp(8.0, 18.0, 2 * 18), 0.0);
    }

    #[test]
    fn position_zero_is_the_magnitude_factor() {
        let ms = 1.0 + 0.1 * 32f64.ln(); // 1.3465735902799727
        let (c, s) = Yarn::gpt_oss().cos_sin(0);
        assert_eq!(c.len(), 32);
        for k in 0..32 {
            close("cos", c[k], ms, 1e-6);
            assert_eq!(s[k], 0.0);
        }
    }

    #[test]
    fn pairs_follow_the_three_regimes() {
        // pos 5, values from tools/gptoss-ref.js --vectors (double precision); f32 and the running product cost about 1e-5
        let (c, s) = Yarn::gpt_oss().cos_sin(5);
        close("pair 0 cos", c[0], 0.38197200750588006, 2e-5); // frequency 1, unscaled
        close("pair 0 sin", s[0], -1.291262103339761, 2e-5);
        close("pair 8 cos", c[8], 1.3033463922351625, 2e-5); // last unscaled pair
        close("pair 8 sin", s[8], 0.3384503152415161, 2e-5);
        close("pair 13 cos", c[13], 1.34629483769397, 2e-5); // half blend
        close("pair 13 sin", s[13], 0.027397883824536024, 2e-5);
        close("pair 18 cos", c[18], 1.3465735655776676, 2e-5); // divided by 32
        close("pair 18 sin", s[18], 0.00025792817351024105, 2e-5);
        close("pair 31 sin", s[31], 2.0356903195067294e-6, 1e-4);
    }

    /// Teeth: the same table with YaRN off (plain rope, scale 1) is a different table, so a test above cannot pass by accident.
    #[test]
    fn plain_rope_differs_from_yarn() {
        let plain = Yarn { ext_factor: 0.0, freq_scale: 1.0, ..Yarn::gpt_oss() };
        let (cp, _) = plain.cos_sin(5);
        let (cy, _) = Yarn::gpt_oss().cos_sin(5);
        assert!((cp[18] - cy[18]).abs() > 0.1, "pair 18 must differ: plain {} yarn {}", cp[18], cy[18]);
        close("plain pair 1", plain.cos_sin(2).0[1], (2.0 * 150000f64.powf(-2.0 / 64.0)).cos(), 1e-5);
    }

    #[test]
    fn rotation_uses_neox_pairs_and_scales_the_norm() {
        // pos 0: cos = mscale, sin = 0, so every component is multiplied by mscale and not mixed
        let (c, s) = Yarn::gpt_oss().cos_sin(0);
        let mut x: Vec<f32> = (0..64).map(|i| i as f32 + 1.0).collect();
        let orig = x.clone();
        rope_neox(&mut x, &c, &s);
        for i in 0..64 {
            close("x", x[i], orig[i] as f64 * 1.3465735902799727, 1e-6);
        }
        // a quarter turn on a hand-made table: (x0, x32) = (1, 0) -> (0, 1)
        let mut y = vec![0.0f32; 64];
        y[0] = 1.0;
        let (mut cc, mut ss) = (vec![1.0f32; 32], vec![0.0f32; 32]);
        cc[0] = 0.0;
        ss[0] = 1.0;
        rope_neox(&mut y, &cc, &ss);
        assert_eq!((y[0], y[32]), (0.0, 1.0));
    }
}
