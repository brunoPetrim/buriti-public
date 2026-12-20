//! The pure arithmetic of FLUX.2 klein around the DiT: the flow-matching schedule, the sinusoidal timestep embedding, the 4-axis
//! rotary position table and the latent layout changes. Read from diffusers (`pipeline_flux2_klein.py`,
//! `scheduling_flow_match_euler_discrete.py`, `transformer_flux2.py`, Apache-2.0) as a reference; no code was copied.

use super::plant;

/// Rotary base of the model (`rope_theta` of `transformer/config.json`).
pub const ROPE_THETA: f64 = 2000.0;
/// Position axes of a token: (reference image, row, column, text index).
pub const AXES: usize = 4;

/// The resolution-dependent shift of the schedule (`compute_empirical_mu`).
pub fn empirical_mu(image_tokens: usize, steps: usize) -> f64 {
    let (a1, b1) = (8.73809524e-05, 1.89833333);
    let (a2, b2) = (0.00016927, 0.45666666);
    let n = image_tokens as f64;
    if image_tokens > 4300 {
        return a2 * n + b2;
    }
    let m200 = a2 * n + b2;
    let m10 = a1 * n + b1;
    let a = (m200 - m10) / 190.0;
    let b = m200 - 200.0 * a;
    a * steps as f64 + b
}

/// `steps + 1` noise levels from 1 down to 0: `linspace(1, 1/steps, steps)` shifted by `e^mu / (e^mu + 1/s - 1)`, then 0.
pub fn sigmas(steps: usize, image_tokens: usize) -> Vec<f64> {
    let m = empirical_mu(image_tokens, steps).exp();
    let mut out: Vec<f64> = (0..steps)
        .map(|i| {
            let lo = 1.0 / steps as f64;
            let s = if steps == 1 { 1.0 } else { 1.0 + (lo - 1.0) * i as f64 / (steps - 1) as f64 };
            if plant(7) {
                s
            } else {
                m / (m + (1.0 / s - 1.0))
            }
        })
        .collect();
    out.push(0.0);
    out
}

/// Sinusoidal embedding of the timestep `t` (0..1000): `dim/2` cosines then `dim/2` sines, frequencies `10000^(-i/(dim/2))`.
pub fn timestep_embedding(t: f64, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    for i in 0..half {
        let f = (-(10000f64.ln()) * i as f64 / half as f64).exp();
        let (sin, cos) = (t * f).sin_cos();
        let (a, b) = if plant(6) { (sin, cos) } else { (cos, sin) };
        out[i] = a as f32;
        out[half + i] = b as f32;
    }
    out
}

/// The (cos, sin) of every rotary pair of every token: text tokens first (position on the last axis), then the image tokens row
/// by row (row, column on axes 1 and 2). Each of the four axes takes `head_dim / 4` dimensions.
pub struct Rope {
    pairs: usize,
    head_dim: usize,
    tokens: usize,
    table: Vec<(f32, f32)>,
}

impl Rope {
    pub fn new(head_dim: usize, text: usize, rows: usize, cols: usize) -> Result<Rope, String> {
        if head_dim == 0 || head_dim % (2 * AXES) != 0 {
            return Err(format!("RoPE: head dimension {head_dim} must be a multiple of {}", 2 * AXES));
        }
        let axis_dim = head_dim / AXES;
        let pairs = head_dim / 2;
        let tokens = text + rows * cols;
        let mut table = Vec::with_capacity(tokens * pairs);
        for t in 0..tokens {
            let pos = if t < text { [0, 0, 0, t] } else { [0, (t - text) / cols, (t - text) % cols, 0] };
            for p in pos {
                for j in 0..axis_dim / 2 {
                    let freq = 1.0 / ROPE_THETA.powf((2 * j) as f64 / axis_dim as f64);
                    let (sin, cos) = (p as f64 * freq).sin_cos();
                    table.push((cos as f32, sin as f32));
                }
            }
        }
        Ok(Rope { pairs, head_dim, tokens, table })
    }

    /// Rotates the neighbouring pairs of every head of `x [tokens, heads * head_dim]` in place.
    pub fn apply(&self, x: &mut [f32]) -> Result<(), String> {
        if self.tokens == 0 || x.len() % self.tokens != 0 || (x.len() / self.tokens) % self.head_dim != 0 {
            return Err("RoPE: the values do not fill the tokens".into());
        }
        let row = x.len() / self.tokens;
        for (t, r) in x.chunks_exact_mut(row).enumerate() {
            let tab = &self.table[t * self.pairs..(t + 1) * self.pairs];
            for head in r.chunks_exact_mut(self.head_dim) {
                for (pair, &(c, s)) in head.chunks_exact_mut(2).zip(tab) {
                    let (a, b) = (pair[0], pair[1]);
                    let s = if plant(1) { -s } else { s };
                    pair[0] = a * c - b * s;
                    pair[1] = b * c + a * s;
                }
            }
        }
        Ok(())
    }
}

/// `[channels, rows, cols]` (the noise) to `[rows * cols, channels]` tokens.
pub fn pack(x: &[f32], channels: usize, rows: usize, cols: usize) -> Vec<f32> {
    let n = rows * cols;
    let mut out = vec![0f32; n * channels];
    for c in 0..channels {
        for p in 0..n {
            out[p * channels + c] = x[c * n + p];
        }
    }
    out
}

/// The final latent tokens `[rows * cols, channels]` to the VAE latent `[channels / 4, 2 rows, 2 cols]`: each channel is brought
/// back with the batch statistics of the VAE (`z * sqrt(var + eps) + mean`), then the 2 x 2 patch is unfolded.
pub fn unpack(tokens: &[f32], mean: &[f32], var: &[f32], eps: f32, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let ch = mean.len();
    if ch == 0 || ch % 4 != 0 || var.len() != ch || tokens.len() != rows * cols * ch {
        return Err("the latent does not match the picture decoder statistics".into());
    }
    let out_ch = ch / 4;
    let (h, w) = (2 * rows, 2 * cols);
    let std: Vec<f32> = var.iter().map(|v| if plant(9) { *v } else { (v + eps).sqrt() }).collect();
    let mut out = vec![0f32; out_ch * h * w];
    for r in 0..rows {
        for c in 0..cols {
            let tok = &tokens[(r * cols + c) * ch..(r * cols + c + 1) * ch];
            for k in 0..out_ch {
                for i in 0..2 {
                    for j in 0..2 {
                        let from = if plant(8) { k * 4 + j * 2 + i } else { k * 4 + i * 2 + j };
                        out[k * h * w + (2 * r + i) * w + 2 * c + j] = tok[from] * std[from] + mean[from];
                    }
                }
            }
        }
    }
    Ok(out)
}
