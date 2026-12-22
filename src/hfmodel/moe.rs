//! Qwen3-MoE (Qwen3-30B-A3B, Qwen3-Coder-30B-A3B and their kin) in an MLX safetensors folder (a39).
//!
//! A child module of `arch`, so it uses the planner's private pieces. It turns the tensors of `model_type = "qwen3_moe"` into the
//! SAME tensors the engine reads from a `qwen3moe` GGUF, so the one forward pass of the engine runs them:
//!
//! | folder (per layer `N`)                                       | virtual GGUF                                               |
//! |--------------------------------------------------------------|------------------------------------------------------------|
//! | `mlp.gate.{weight,scales,biases}` (router, often 8-bit)      | `blk.N.ffn_gate_inp.weight` F32 `[n_embd, n_expert]`       |
//! | `mlp.switch_mlp.gate_proj.*` `[n_expert, ff, in_packed]`     | `blk.N.ffn_gate_exps.weight` `[n_embd, ff, n_expert]`      |
//! | `mlp.switch_mlp.up_proj.*`                                   | `blk.N.ffn_up_exps.weight` `[n_embd, ff, n_expert]`        |
//! | `mlp.switch_mlp.down_proj.*` `[n_expert, n_embd, ff_packed]` | `blk.N.ffn_down_exps.weight` `[ff, n_embd, n_expert]`      |
//!
//! The leading expert dimension of a stacked tensor is just more rows: `[n_expert, out, packed]` is the same bytes as
//! `[n_expert * out, packed]`, so ONE `Kind::Quant` item (rows = `n_expert * out`) is converted by the dense MLX repack (4-bit to
//! Q4_1 exactly, 8-bit to Q8_0 requantized, D154) straight from the memory-mapped shard into the owned GGUF buffer: no expert is
//! copied twice. The router is read by the engine as a float vector, so a quantized router is dequantized to F32 (`Kind::Deq`).
//!
//! The engine routes with a softmax over all experts, the `n_used` largest, renormalized (`Config::moe_norm`); that is
//! `norm_topk_prob = true`, which a config must say. A model that mixes dense and sparse layers (`mlp_only_layers`,
//! `decoder_sparse_step`) is refused: the engine's MoE path has no per-layer choice. Shared experts do not exist in this family.
//!
//! Planted bugs: `BURITI_PLANT_A39_MOE=<n>` (read once, `cfg(test)` only; always false in the program): 1 router bias dropped,
//! 2 gate and up experts swapped, 3 `norm_topk_prob` not checked, 4 `num_experts_per_tok > num_experts` accepted, 5 dense layers
//! (`mlp_only_layers`) accepted, 6 `decoder_sparse_step` ignored, 7 q/k norms not read (arch.rs), 8 `expert_used_count` written as
//! `expert_count` (arch.rs), 9 the stacked tensor taken from the wrong shard, 10 the expert width not a multiple of 32 accepted,
//! 11 `qwen3_moe` still refused as a mixture of experts (arch.rs), 12 foreign MoE keys accepted on a `qwen3_moe` (arch.rs).

use super::*;

#[cfg(test)]
pub(super) fn a39_moe_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A39_MOE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn a39_moe_plant(_n: u32) -> bool {
    false
}

/// The expert hyper-parameters of a `qwen3_moe` config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MoeHp {
    pub(super) n_expert: usize,
    pub(super) n_used: usize,
    /// width of one expert (`moe_intermediate_size`)
    pub(super) n_ff_exp: usize,
}

/// Reads and checks the mixture-of-experts keys. Every problem is a coded `err_hf_config` (the keys of the engine's path are all
/// required: `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `norm_topk_prob`).
pub(super) fn parse_moe(cfg: &J, layers: usize) -> Result<MoeHp, String> {
    let n_expert = req_count(cfg, "num_experts")?;
    let n_used = req_count(cfg, "num_experts_per_tok")?;
    let n_ff_exp = req_count(cfg, "moe_intermediate_size")?;
    const MAX: usize = 1 << 24;
    if n_expert == 0 || n_expert > 4096 || n_used == 0 || n_ff_exp == 0 || n_ff_exp > MAX {
        return Err(bad_cfg("an expert count or the expert width is zero or out of range"));
    }
    if n_used > n_expert && !a39_moe_plant(4) {
        return Err(bad_cfg("num_experts_per_tok is larger than num_experts"));
    }
    // the blocks of the engine's formats are 32 values wide: the down projection reads `moe_intermediate_size` columns
    if n_ff_exp % 32 != 0 && !a39_moe_plant(10) {
        return Err(bad_cfg("moe_intermediate_size must be a multiple of 32"));
    }
    // the engine always renormalizes the selected experts; `norm_topk_prob` is false by default in Transformers
    if cfg.get("norm_topk_prob").and_then(J::as_bool) != Some(true) && !a39_moe_plant(3) {
        return Err(bad_cfg("norm_topk_prob must be true (the engine renormalizes the selected experts)"));
    }
    let step = opt_count(cfg, "decoder_sparse_step")?.unwrap_or(1);
    if step == 0 {
        return Err(bad_cfg("decoder_sparse_step must be positive"));
    }
    let only: Vec<usize> = match cfg.get("mlp_only_layers") {
        None | Some(J::Null) => Vec::new(),
        Some(J::Array(a)) => a.iter().map(as_count).collect::<Option<Vec<usize>>>().ok_or_else(|| bad_cfg("mlp_only_layers must list layer numbers"))?,
        Some(_) => return Err(bad_cfg("mlp_only_layers must be a list")),
    };
    for i in 0..layers {
        let dense = (!a39_moe_plant(5) && only.contains(&i)) || (!a39_moe_plant(6) && (i + 1) % step != 0);
        if dense {
            return Err(bad_cfg("a dense layer inside a mixture-of-experts model (mlp_only_layers, decoder_sparse_step) is not supported"));
        }
    }
    Ok(MoeHp { n_expert, n_used, n_ff_exp })
}

/// The tensors of the mixture-of-experts feed-forward of layer `layer` (`prefix` = `model.layers.N.mlp`).
pub(super) fn plan_layer(p: &mut Planner<'_>, prefix: &str, layer: usize, n_embd: usize, m: &MoeHp) -> Result<(), String> {
    let g = |s: &str| format!("blk.{layer}.{s}");
    p.router(&format!("{prefix}.gate"), &g("ffn_gate_inp.weight"), m.n_expert, n_embd)?;
    let (gate_src, up_src) = if a39_moe_plant(2) { ("up_proj", "gate_proj") } else { ("gate_proj", "up_proj") };
    p.stacked(&format!("{prefix}.switch_mlp.{gate_src}"), &g("ffn_gate_exps.weight"), m.n_expert, m.n_ff_exp, n_embd)?;
    p.stacked(&format!("{prefix}.switch_mlp.{up_src}"), &g("ffn_up_exps.weight"), m.n_expert, m.n_ff_exp, n_embd)?;
    p.stacked(&format!("{prefix}.switch_mlp.down_proj"), &g("ffn_down_exps.weight"), m.n_expert, n_embd, m.n_ff_exp)?;
    Ok(())
}

/// The checks every MLX triple (`weight`, `scales`, `biases`) passes before its shapes are looked at.
fn check_parts(prefix: &str, w: &StTensor, s: &StTensor, b: &StTensor) -> Result<(), String> {
    if w.dtype != StDtype::U32 {
        return Err(coded("err_st_dtype", &[&format!("{prefix}.weight")], format!("{prefix}.weight is quantized but is not U32")));
    }
    if !matches!(s.dtype, StDtype::F16 | StDtype::BF16) || s.dtype != b.dtype {
        return Err(coded("err_mlx_mode", &[prefix], format!("{prefix}: scales and biases must be f16 or bf16 (affine mode)")));
    }
    if b.shape != s.shape {
        return Err(bad_cfg(&format!("{prefix}: scales and biases differ in shape")));
    }
    Ok(())
}

impl Planner<'_> {
    /// The router `prefix` (`<prefix>.weight`, with `.scales`/`.biases` when quantized): `n_expert x n_embd`, written as F32.
    fn router(&mut self, prefix: &str, gname: &str, n_expert: usize, n_embd: usize) -> Result<(), String> {
        let wname = format!("{prefix}.weight");
        let w = self.tensor(&wname)?.clone();
        if let Some(s) = self.st.get(&format!("{prefix}.scales")).cloned() {
            let b = self.tensor(&format!("{prefix}.biases"))?.clone();
            check_parts(prefix, &w, &s, &b)?;
            if w.shape.len() != 2 || s.shape.len() != 2 || w.shape[0] != n_expert || s.shape[0] != n_expert {
                return Err(bad_cfg(&format!("{prefix}: quantized shapes do not match [{n_expert}, {n_embd}]")));
            }
            // bits and group follow from the number of input columns, as in `linear` (the router of a 4-bit model is usually 8-bit)
            let spec = mlx::spec_with_cols(&w.shape, &s.shape, n_embd)?;
            if spec.group == 0 || s.shape[1].checked_mul(spec.group) != Some(n_embd) || w.shape[1].checked_mul(32) != n_embd.checked_mul(spec.bits as usize) {
                return Err(bad_cfg(&format!("{prefix}: quantization does not match the {n_embd} input columns")));
            }
            self.items.push(Item { name: gname.to_string(), dims: vec![n_embd, n_expert], dtype: Dtype::F32, kind: Kind::Deq { w, s, b, rows: n_expert, cols: n_embd, bits: spec.bits, group: spec.group } });
            return Ok(());
        }
        if w.shape != [n_expert, n_embd] {
            return Err(bad_cfg(&format!("{wname}: shape {:?}, expected [{n_expert}, {n_embd}]", w.shape)));
        }
        let dtype = self.float_out(w.dtype, false)?;
        self.items.push(Item { name: gname.to_string(), dims: vec![n_embd, n_expert], dtype, kind: Kind::Float { t: w, rows: n_expert, cols: n_embd, perm: None } });
        Ok(())
    }

    /// A stacked expert projection `prefix` (`<prefix>.weight` `[n_expert, rows, cols]`, or the MLX triple with the packed columns
    /// last): written as ONE tensor `[cols, rows, n_expert]` of the engine's block format for the width (`mlx::target_dtype`).
    fn stacked(&mut self, prefix: &str, gname: &str, n_expert: usize, rows: usize, cols: usize) -> Result<(), String> {
        let wname = format!("{prefix}.weight");
        let w = self.tensor(&wname)?.clone();
        let total = n_expert.checked_mul(rows).ok_or_else(|| bad_cfg("tensor too large"))?;
        // `[n_expert, rows, k]` and `[n_expert * rows, k]` are the same bytes: the stack is read as `total` rows
        let flat = |t: &StTensor| StTensor { shape: vec![total, t.shape[2]], file: if a39_moe_plant(9) { 0 } else { t.file }, ..t.clone() };
        if let Some(s) = self.st.get(&format!("{prefix}.scales")).cloned() {
            let b = self.tensor(&format!("{prefix}.biases"))?.clone();
            check_parts(prefix, &w, &s, &b)?;
            let shaped = |t: &StTensor| t.shape.len() == 3 && t.shape[0] == n_expert && t.shape[1] == rows;
            if !shaped(&w) || !shaped(&s) {
                return Err(bad_cfg(&format!("{prefix}: quantized shapes do not match [{n_expert}, {rows}, {cols}]")));
            }
            let (w2, s2, b2) = (flat(&w), flat(&s), flat(&b));
            let spec = mlx::spec_with_cols(&w2.shape, &s2.shape, cols)?;
            if spec.group == 0 || s2.shape[1].checked_mul(spec.group) != Some(cols) || w2.shape[1].checked_mul(32) != cols.checked_mul(spec.bits as usize) {
                return Err(bad_cfg(&format!("{prefix}: quantization does not match the {cols} input columns")));
            }
            self.items.push(Item {
                name: gname.to_string(),
                dims: vec![cols, rows, n_expert],
                dtype: mlx::target_dtype(spec.bits)?,
                kind: Kind::Quant { w: w2, s: s2, b: b2, rows: total, cols, bits: spec.bits, group: spec.group, perm: None },
            });
            return Ok(());
        }
        if w.shape != [n_expert, rows, cols] {
            return Err(bad_cfg(&format!("{wname}: shape {:?}, expected [{n_expert}, {rows}, {cols}]", w.shape)));
        }
        let dtype = self.float_out(w.dtype, true)?;
        let t = StTensor { shape: vec![total, cols], ..w };
        self.items.push(Item { name: gname.to_string(), dims: vec![cols, rows, n_expert], dtype, kind: Kind::Float { t, rows: total, cols, perm: None } });
        Ok(())
    }
}

/// An MLX affine matrix written as little-endian F32 (`scale * q + bias`, f64 product rounded to f32 like `mlx::dequant_ref`).
#[allow(clippy::too_many_arguments)]
pub(super) fn dequant_f32(bits: u32, packed: &[u8], scales: &[u8], sdt: StDtype, biases: &[u8], bdt: StDtype, rows: usize, cols: usize, group: usize, out: &mut [u8]) -> Result<(), String> {
    let n = rows.checked_mul(cols).ok_or_else(|| bad_cfg("tensor too large"))?;
    if n.checked_mul(4) != Some(out.len()) {
        return Err(bad_cfg("tensor size does not match its shape"));
    }
    let zeros: Vec<u8>;
    let biases = if a39_moe_plant(1) {
        zeros = vec![0u8; biases.len()];
        &zeros[..]
    } else {
        biases
    };
    let mut vals = vec![0f32; n];
    mlx::dequant_ref(packed, scales, sdt, biases, bdt, rows, cols, bits, group, &mut vals)?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(coded("err_mlx_scale_range", &["router"], "an MLX router weight is not finite"));
    }
    for (o, v) in out.chunks_exact_mut(4).zip(&vals) {
        o.copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}
