//! The `prism.hadamard` activation transform of the Ternary Bonsai 2 files (arch `qwen35`), and its kernels.
//!
//! Read as text from llama.cpp b13683 (MIT; first released in b11556): `src/llama-model.cpp` (`load_hparams_hadamard`, `load_tensors_hadamard`),
//! `src/llama-model.h` (`llama_hadamard_transform::set_gdn_v_perm`), `src/llama-graph.cpp` (`build_hadamard_input`, the `build_tok` lambda) and
//! `src/llama-arch.cpp` (the key names). Written again in Rust; no code is copied.
//!
//! A folded weight is `W_f = W * D * H`: `D` = diagonal of +1/-1 signs (one vector per input width), `H` = the Sylvester matrix
//! `H[r][c] = (-1)^popcount(r & c) / sqrt(block)` repeated along the diagonal in blocks of `block_size` inputs. `H * H = I` and `D * D = I`, so
//! `W * x = W_f * (H * (D * x))`: the input of the product is first multiplied by the signs, then transformed. Which tensors are folded is listed by name
//! in the file. The token embedding (`inverse_weight_names`) stores rotated ROWS `z`: after the lookup `h = D * (H * z)` (transform first, signs last).
//! - version 1: `output.weight` is a tensor of its own (9B); version 2 with `tied_output`: the output head is the rotated embedding table (2B).
//! - `gdn_v_grouped` (9B): `ssm_out` was folded with its value heads in grouped order, so its input goes from the tiled order of the graph
//!   (`head = k + key_heads * r`) to `r + repeat * k` before the signs.
//! `ssm_alpha`, `ssm_beta` and the norms are not folded.
//!
//! `H * x` is a fast Walsh-Hadamard transform: `log2(block)` passes of `(a + b, a - b)`, then one product by `1 / sqrt(block)`. Every output is the same
//! tree of additions in the generic, the AVX2 and the NEON code (no fused operation), so the three give the same bits.

use std::collections::HashMap;

use rayon::prelude::*;

use super::gguf::{Gguf, Value};

/// Test-only planted defect (`BURITI_PLANT_A70_BONSAI=<n>`, ids in `tools/plants.js`); always 0 outside tests.
#[inline(always)]
pub(super) fn plant() -> u32 {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A70_BONSAI").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    }
    #[cfg(not(test))]
    0
}

/// What a file says about its rotated weights, checked and ready to apply.
pub(super) struct Had {
    block: usize,
    /// `1 / sqrt(block)`
    scale: f32,
    /// one vector of +1/-1 per input width; empty = the identity
    signs: HashMap<usize, Vec<f32>>,
    /// folded weights by the offset of the tensor in the file; `true` = its input also changes the order of the value heads
    folded: HashMap<usize, bool>,
    /// the rows of `token_embd.weight` are rotated
    embd: bool,
    /// value heads, key heads
    heads: (usize, usize),
}

fn refuse(why: String) -> String {
    let text = format!("The weights of this model are rotated (prism.hadamard) in a way the own engine does not support: {why}.");
    crate::errcode::coded("err_hadamard", &[&why], text)
}

/// Has the file rotated weights? Any architecture whose loader does not apply the transform must refuse it: the output would be wrong without a warning.
pub(super) fn check_arch(g: &Gguf, arch: &str) -> Result<(), String> {
    if arch != "qwen35" && g.meta.contains_key("prism.hadamard.version") && plant() != 8 {
        return Err(refuse(format!("architecture {arch}")));
    }
    Ok(())
}

impl Had {
    /// Reads and checks the metadata; `None` when the file has no rotated weights. `h_v` / `h_k` = value and key heads of the Gated DeltaNet layers.
    pub(super) fn load(g: &Gguf, h_v: usize, h_k: usize) -> Result<Option<Had>, String> {
        let key = |k: &str| format!("prism.hadamard.{k}");
        let flag = |k: &str| g.meta.get(&key(k)).and_then(Value::as_bool).unwrap_or(false);
        let text = |k: &str| g.meta.get(&key(k)).and_then(Value::as_str).unwrap_or("").to_string();
        let names = |k: &str| -> Vec<String> { g.meta.get(&key(k)).and_then(|v| v.map_arr(|x| x.as_str().unwrap_or("").to_string())).unwrap_or_default() };
        let ints = |k: &str| -> Vec<i64> { g.meta.get(&key(k)).and_then(|v| v.map_arr(|x| x.as_f64().unwrap_or(0.0) as i64)).unwrap_or_default() };
        let tied = flag("tied_output");
        if !g.meta.contains_key(&key("version")) {
            return if tied { Err(refuse("tied_output without a version".into())) } else { Ok(None) };
        }
        let version = g.u64(&key("version"))?;
        if version != 1 && version != 2 {
            return Err(refuse(format!("version {version}")));
        }
        if (version == 2) != tied || (tied && g.tensors.contains_key("output.weight")) {
            return Err(refuse(format!("version {version} with tied_output = {tied}")));
        }
        let block = g.u64(&key("block_size"))? as usize;
        if !block.is_power_of_two() || block > 1 << 20 {
            return Err(refuse(format!("block_size {block}")));
        }
        for (k, want) in [("transform", "normalized-sylvester-walsh-hadamard"), ("axis", "input-last-dimension")] {
            let v = text(k);
            if v != want {
                return Err(refuse(format!("{k} {v}")));
            }
        }
        let mut signs = HashMap::new();
        match text("sign_mode").as_str() {
            "identity" => {}
            "explicit" => {
                let (widths, values) = (ints("sign_widths"), ints("sign_values"));
                let mut off = 0usize;
                for w in &widths {
                    let w = usize::try_from(*w).unwrap_or(0);
                    if w == 0 || w % block != 0 || w > values.len() - off {
                        return Err(refuse(format!("sign width {w}")));
                    }
                    let v = &values[off..off + w];
                    if v.iter().any(|x| *x != 1 && *x != -1) || signs.insert(w, v.iter().map(|x| *x as f32).collect::<Vec<f32>>()).is_some() {
                        return Err(refuse(format!("the signs of width {w}")));
                    }
                    off += w;
                }
                if widths.is_empty() || off != values.len() {
                    return Err(refuse("the number of signs".into()));
                }
            }
            other => return Err(refuse(format!("sign_mode {other}"))),
        }
        let grouped = flag("gdn_v_grouped");
        // the input width of a listed tensor, checked against the blocks and the sign vectors
        let tensor = |name: &str| -> Result<usize, String> {
            let t = g.tensors.get(name).ok_or_else(|| refuse(format!("tensor {name} is not in the file")))?;
            let cols = t.dims[0];
            if cols == 0 || cols % block != 0 || (!signs.is_empty() && !signs.contains_key(&cols)) {
                return Err(refuse(format!("tensor {name} with {cols} inputs")));
            }
            Ok(t.offset)
        };
        let mut folded = HashMap::new();
        let list = names("weight_names");
        if list.is_empty() {
            return Err(refuse("no weight names".into()));
        }
        for name in &list {
            // only the products of `qwen35.rs` that go through `mm35`
            const KINDS: [&str; 10] = ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ssm_out"];
            let kind = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).filter(|(n, _)| n.parse::<u32>().is_ok()).and_then(|(_, k)| k.strip_suffix(".weight"));
            if name != "output.weight" && !kind.is_some_and(|k| KINDS.contains(&k)) {
                return Err(refuse(format!("tensor {name}")));
            }
            let reorder = grouped && kind == Some("ssm_out");
            if reorder && (h_k == 0 || h_v % h_k != 0 || g.tensors.get(name).is_some_and(|t| t.dims[0] % h_v != 0)) {
                return Err(refuse(format!("the heads of tensor {name}")));
            }
            if folded.insert(tensor(name)?, reorder && h_v > h_k).is_some() {
                return Err(refuse(format!("tensor {name} listed twice")));
            }
        }
        let inverse = names("inverse_weight_names");
        if inverse.len() > 1 || inverse.iter().any(|n| n != "token_embd.weight") {
            return Err(refuse(format!("inverse tensors {}", inverse.join(", "))));
        }
        let embd = !inverse.is_empty();
        if embd {
            let off = tensor("token_embd.weight")?;
            if tied {
                folded.insert(off, false);
            } else if !g.tensors.contains_key("output.weight") {
                return Err(refuse("a tied output in version 1".into()));
            }
        } else if tied {
            return Err(refuse("tied_output without a rotated embedding".into()));
        }
        let scale = if plant() == 6 { 1.0 } else { 1.0 / (block as f32).sqrt() };
        Ok(Some(Had { block, scale, signs, folded, embd, heads: (h_v, h_k) }))
    }

    /// Is the weight at offset `off` of the file folded?
    #[inline]
    pub(super) fn folds(&self, off: usize) -> bool {
        self.folded.contains_key(&off)
    }

    /// `H * (D * x)` for every row of `cols` inputs in `xs`: what the folded weight at `off` must be multiplied by.
    pub(super) fn input(&self, off: usize, xs: &[f32], cols: usize) -> Vec<f32> {
        let reorder = self.folded.get(&off).copied().unwrap_or(false) && plant() != 4;
        let signs = self.signs.get(&cols);
        let one = |o: &mut [f32], x: &[f32]| {
            if reorder {
                let (h_v, nk) = self.heads;
                let (hd, rep) = (cols / h_v, h_v / nk);
                for r in 0..rep {
                    for k in 0..nk {
                        let (mut dst, mut src) = (r + rep * k, k + nk * r);
                        if plant() == 9 {
                            std::mem::swap(&mut dst, &mut src);
                        }
                        o[dst * hd..(dst + 1) * hd].copy_from_slice(&x[src * hd..(src + 1) * hd]);
                    }
                }
            } else {
                o.copy_from_slice(x);
            }
            let after = plant() == 2; // planted 2: the transform before the signs
            if after {
                self.blocks(o);
            }
            if let Some(s) = signs.filter(|_| plant() != 1) {
                o.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
            }
            if !after {
                self.blocks(o);
            }
        };
        let mut out = vec![0f32; xs.len()];
        if xs.len() <= cols {
            one(&mut out, xs);
        } else {
            out.par_chunks_mut(cols).zip(xs.par_chunks(cols)).for_each(|(o, x)| one(o, x));
        }
        out
    }

    /// A row just read from the token embedding, back to the basis of the residual stream: `D * (H * z)`.
    pub(super) fn embed(&self, row: &mut [f32]) {
        if !self.embd {
            return;
        }
        self.blocks(row);
        if let Some(s) = self.signs.get(&row.len()).filter(|_| plant() != 3) {
            row.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
        }
    }

    fn blocks(&self, x: &mut [f32]) {
        x.chunks_exact_mut(self.block).for_each(|b| super::kernels::fwht(b, self.scale));
    }
}

/// The normalized Walsh-Hadamard transform of `b` in place (the length is a power of two), natural (Sylvester) order.
pub(super) fn fwht_generic(b: &mut [f32], scale: f32) {
    let mut h = 1;
    while h < b.len() {
        for c in b.chunks_exact_mut(2 * h) {
            let (l, r) = c.split_at_mut(h);
            for (x, y) in l.iter_mut().zip(r) {
                let (p, q) = (*x, *y);
                *x = p + q;
                *y = p - q;
            }
        }
        h *= 2;
    }
    for x in b {
        *x *= scale;
    }
}

/// `fwht_generic` on AVX2, the same bits: `p - q` inside a register is `p + (-q)`, which IEEE 754 defines to be the same number.
///
/// # Safety
/// The CPU must have AVX2; the length of `b` is a power of two.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn fwht_avx2(b: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = b.len();
    if n < 8 {
        return fwht_generic(b, scale);
    }
    assert!(n.is_power_of_two());
    let p = b.as_mut_ptr();
    let s1 = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
    let s2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
    // planted 10: the signs of the pass of 4 on the wrong half
    let s4 = if plant() == 10 { _mm256_setr_ps(-0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0) } else { _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0) };
    // passes of 1, 2 and 4 inside each register
    for i in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(p.add(i));
        let v = _mm256_add_ps(_mm256_moveldup_ps(v), _mm256_xor_ps(_mm256_movehdup_ps(v), s1));
        let v = _mm256_add_ps(_mm256_permute_ps::<0x44>(v), _mm256_xor_ps(_mm256_permute_ps::<0xEE>(v), s2));
        let v = _mm256_add_ps(_mm256_permute2f128_ps::<0x00>(v, v), _mm256_xor_ps(_mm256_permute2f128_ps::<0x11>(v, v), s4));
        _mm256_storeu_ps(p.add(i), v);
    }
    let mut h = 8;
    while h < n {
        for c in (0..n).step_by(2 * h) {
            for j in (c..c + h).step_by(8) {
                let (x, y) = (_mm256_loadu_ps(p.add(j)), _mm256_loadu_ps(p.add(j + h)));
                _mm256_storeu_ps(p.add(j), _mm256_add_ps(x, y));
                _mm256_storeu_ps(p.add(j + h), _mm256_sub_ps(x, y));
            }
        }
        h *= 2;
    }
    let s = _mm256_set1_ps(scale);
    for i in (0..n).step_by(8) {
        _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), s));
    }
}

#[cfg(test)]
#[path = "hadamard_tests.rs"]
mod tests;
