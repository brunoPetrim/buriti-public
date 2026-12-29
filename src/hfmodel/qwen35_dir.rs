//! Qwen3.5 (0.8B, 4B, 9B and their text-only exports) in a safetensors folder (a71): MLX (mlx-vlm / mlx-lm) or the original Hugging Face one.
//!
//! A child module of `arch`, so it uses the planner's private pieces. It turns the tensors into the SAME ones the engine reads from a `qwen35`
//! GGUF (`src/native/qwen35.rs::load`), so the one forward pass of the engine runs them. Rules read (not run) from: llama.cpp b13683
//! `conversion/qwen.py` (`Qwen3NextModel.set_gguf_parameters`, `_LinearAttentionVReorderBase`, `Qwen3_5TextModel`) and `conversion/base.py`; mlx-lm
//! revision bd0c171d51c5791b9640688ae23b915cf3fdf4b5 `mlx_lm/models/qwen3_5/checkpoint.py` (`sanitize`).
//!
//! | folder (per layer `N`)                                | virtual GGUF                                                     |
//! |-------------------------------------------------------|------------------------------------------------------------------|
//! | `linear_attn.in_proj_qkv`                             | `attn_qkv.weight`, the V rows in tiled head order                |
//! | `linear_attn.in_proj_z`                               | `attn_gate.weight`, tiled head order                             |
//! | `linear_attn.in_proj_b`, `in_proj_a`                  | `ssm_beta.weight`, `ssm_alpha.weight`, tiled                     |
//! | `linear_attn.conv1d.weight` `[C,K,1]` or `[C,1,K]`    | `ssm_conv1d.weight` F32 `[K, C]`, the V rows tiled               |
//! | `linear_attn.A_log`, `dt_bias`                        | `ssm_a = -exp(A_log)`, `ssm_dt.bias`, tiled                      |
//! | `linear_attn.norm.weight`                             | `ssm_norm.weight` (as stored)                                    |
//! | `linear_attn.out_proj`                                | `ssm_out.weight`, the COLUMNS (blocks of one value head) tiled   |
//! | `self_attn.{q,k,v,o}_proj`, `q_norm`, `k_norm`        | `attn_{q,k,v,output}`, `attn_q_norm`, `attn_k_norm` (no permute) |
//! | `input_layernorm`, `post_attention_layernorm`         | `attn_norm`, `post_attention_norm`                               |
//!
//! Head order: Hugging Face gives key head `k` the `r = H_v / H_k` CONSECUTIVE value heads `k*r .. k*r + r` (`repeat_interleave`); the engine (like
//! llama.cpp, which broadcasts) gives value head `h` the key head `h % H_k`. So new head `j*H_k + k` is old head `k*r + j`. With `r = 1` (0.8B)
//! nothing moves.
//!
//! The two layouts: the Hugging Face files store most norms as an offset from one (`1 + w` is applied); the MLX conversion adds the one
//! and moves the axes of the convolution. The convolution shape tells them apart, exactly as mlx-lm decides it: last axis != 1 = original layout.
//! The vision tower, the projector and the multi-token-prediction block of the folder are not read (text only, like the GGUF route).
//!
//! Planted bugs: `BURITI_PLANT_A71_MLXQ=<n>` (read once, `cfg(test)` only): see `plant`.

use super::*;

/// 1 `out_proj` columns keep the grouped order, 2 `in_proj_qkv` and the convolution keep it, 3 the norms of the original layout do not get
/// their one, 4 `linear_attn.norm` gets a one too, 5 `ssm_a` without the minus sign, 6 `in_proj_z` keeps the grouped order, 7 beta, alpha,
/// `A_log` and `dt_bias` keep it, 14 the inverse head order, 13 `layer_types` not checked, 15 the MLX layout gets the one a second time;
/// `yarn_dir.rs`: 8 `attn_factor` dropped, 9 `yarn_log_multiplier` not written, 16 the attention temperature not written, 17 a foreign
/// `beta_fast` accepted on a dense model; `arch.rs`: 10 the Q/K rows of `mistral3` not permuted; `tokenizer.rs`: 11 the qwen35 pattern
/// labelled `qwen2`, 12 no BOS for the tekken tokenizer.
#[cfg(test)]
pub(in crate::hfmodel) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A71_MLXQ").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(in crate::hfmodel) fn plant(_n: u32) -> bool {
    false
}

/// The hyper-parameters only this family has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Q35Hp {
    /// size of one linear-attention head (key and value alike)
    pub(super) s: usize,
    pub(super) h_k: usize,
    pub(super) h_v: usize,
    pub(super) conv_k: usize,
    /// layer `i` is full attention when `(i + 1) % interval == 0`
    pub(super) interval: usize,
    pub(super) n_rot: usize,
    pub(super) sections: Option<[usize; 4]>,
}

impl Q35Hp {
    fn key_dim(&self) -> usize {
        self.s * self.h_k
    }
    fn value_dim(&self) -> usize {
        self.s * self.h_v
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// Reads and checks the keys of a `qwen3_5_text` config. What the engine's path does not implement is refused, never ignored.
pub(super) fn parse(cfg: &J, layers: usize, head_dim: usize, rope: Rope) -> Result<Q35Hp, String> {
    if rope != Rope::None {
        return Err(bad_rope("qwen3_5 supports only the default RoPE"));
    }
    let obj = rope_object(cfg);
    if obj.and_then(|o| o.get("rope_theta")).or_else(|| cfg.get("rope_theta")).is_none_or(J::is_null) {
        return Err(bad_cfg("rope_theta is missing"));
    }
    if !matches!(cfg.get("hidden_act").and_then(J::as_str), Some("silu") | None) {
        return Err(bad_cfg("hidden_act must be silu for qwen3_5"));
    }
    if cfg.get("attention_bias").and_then(J::as_bool) == Some(true) {
        return Err(bad_cfg("attention_bias is not supported for qwen3_5"));
    }
    if cfg.get("attn_output_gate").and_then(J::as_bool) == Some(false) {
        return Err(bad_cfg("attn_output_gate must be true for qwen3_5"));
    }
    if opt_count(cfg, "num_experts")?.unwrap_or(0) > 0 {
        return Err(bad_cfg("num_experts: only the dense qwen3_5 models are supported"));
    }
    let s = req_count(cfg, "linear_key_head_dim")?;
    let (h_k, h_v) = (req_count(cfg, "linear_num_key_heads")?, req_count(cfg, "linear_num_value_heads")?);
    let conv_k = req_count(cfg, "linear_conv_kernel_dim")?;
    if req_count(cfg, "linear_value_head_dim")? != s {
        return Err(bad_cfg("linear_value_head_dim must equal linear_key_head_dim"));
    }
    if s == 0 || s % 8 != 0 || s > 1024 || h_k == 0 || h_v == 0 || h_v > 4096 || h_v % h_k != 0 || !(2..=16).contains(&conv_k) {
        return Err(bad_cfg("the linear attention sizes are out of range"));
    }
    let interval = layer_interval(cfg, layers)?;
    // llama.cpp: rope_dim = int(head_dim * partial_rotary_factor), 0.25 when the config does not say (rope parameters first, then the top level)
    let partial = match obj.map(|o| opt_float(o, "partial_rotary_factor")).transpose()?.flatten() {
        Some(p) => p,
        None => opt_float(cfg, "partial_rotary_factor")?.unwrap_or(0.25),
    };
    if partial <= 0.0 || partial > 1.0 {
        return Err(bad_cfg("partial_rotary_factor must be in (0, 1]"));
    }
    let n_rot = (head_dim as f64 * partial) as usize;
    if n_rot == 0 || n_rot % 2 != 0 {
        return Err(bad_cfg("the rotary dimension count of qwen3_5 is not valid"));
    }
    // text only: every axis carries the text position, so the sections change nothing, but they must cover the rotated pairs
    let sections = match obj.and_then(|o| o.get("mrope_section")).filter(|v| !v.is_null()) {
        Some(v) => {
            let a: Vec<usize> = v.as_array().and_then(|a| a.iter().map(as_count).collect()).ok_or_else(|| bad_cfg("mrope_section must list whole numbers"))?;
            if a.len() != 3 || a.iter().any(|x| *x > 4096) || a.iter().sum::<usize>() != n_rot / 2 {
                return Err(bad_cfg("mrope_section does not cover the rotary dimensions"));
            }
            Some([a[0], a[1], a[2], 0])
        }
        // the upstream default, which llama.cpp's converter writes too
        None => (n_rot == 64).then_some([11, 11, 10, 0]),
    };
    Ok(Q35Hp { s, h_k, h_v, conv_k, interval, n_rot, sections })
}

/// The distance between two full-attention layers. `layer_types` is what the original code reads and `full_attention_interval` is what the GGUF
/// carries, so both must say the same thing; with neither, the upstream default 4.
fn layer_interval(cfg: &J, layers: usize) -> Result<usize, String> {
    let key = opt_count(cfg, "full_attention_interval")?;
    if key == Some(0) || key.is_some_and(|k| k > 1 << 20) {
        return Err(bad_cfg("full_attention_interval is out of range"));
    }
    let Some(types) = cfg.get("layer_types").filter(|v| !v.is_null()) else { return Ok(key.unwrap_or(4)) };
    let a = types.as_array().filter(|a| a.len() == layers).ok_or_else(|| bad_cfg("layer_types does not list every layer"))?;
    let full = |t: &J| t.as_str() == Some("full_attention");
    let interval = key.unwrap_or_else(|| a.iter().position(full).map_or(layers + 1, |i| i + 1));
    let ok = a.iter().enumerate().all(|(i, t)| t.as_str() == Some(if (i + 1) % interval == 0 { "full_attention" } else { "linear_attention" }));
    if !ok && !plant(13) {
        return Err(bad_cfg("layer_types does not follow a fixed interval of full_attention layers"));
    }
    Ok(interval)
}

pub(super) fn set_meta(b: &mut GgufBuilder, hp: &Hp, q: &Q35Hp) {
    let k = |s: &str| format!("{}.{s}", hp.arch);
    let u = |v: usize| Value::U(v as u64);
    b.set(&k("attention.key_length"), u(hp.head_dim()));
    b.set(&k("attention.value_length"), u(hp.head_dim()));
    b.set(&k("ssm.conv_kernel"), u(q.conv_k));
    b.set(&k("ssm.state_size"), u(q.s));
    b.set(&k("ssm.group_count"), u(q.h_k));
    b.set(&k("ssm.time_step_rank"), u(q.h_v));
    b.set(&k("ssm.inner_size"), u(q.value_dim()));
    b.set(&k("full_attention_interval"), u(q.interval));
    b.set(&k("rope.dimension_count"), u(q.n_rot));
    if let Some(s) = q.sections {
        // the converter writes an INT32 array
        b.set(&k("rope.dimension_sections"), Value::A(s.iter().map(|x| Value::I(*x as i64)).collect()));
    }
}

/// `order[new head] = old head`, the change from grouped (Hugging Face) to tiled (engine) value heads; `None` when nothing moves.
pub(super) fn tiled_order(h_k: usize, h_v: usize) -> Option<Vec<u32>> {
    if h_k == 0 || h_v == h_k {
        return None;
    }
    let r = h_v / h_k;
    let mut order = vec![0u32; h_v];
    for j in 0..r {
        for k in 0..h_k {
            let (new, old) = (j * h_k + k, k * r + j);
            if plant(14) {
                order[old] = new as u32;
            } else {
                order[new] = old as u32;
            }
        }
    }
    Some(order)
}

/// The row permutation that moves blocks of `block` rows by `order`, after `keep` rows that stay.
fn block_rows(order: &[u32], block: usize, keep: usize) -> Vec<u32> {
    (0..keep as u32).chain(order.iter().flat_map(|o| (0..block).map(move |i| (keep + *o as usize * block + i) as u32))).collect()
}

/// `src` (`rows` equal rows) with the equal column blocks of every row taken in `order` (`order[new] = old`).
fn reorder_cols(src: &[u8], rows: usize, order: &[u32]) -> Result<Vec<u8>, String> {
    let bad = || bad_cfg("the value heads do not divide the columns of the tensor");
    if rows == 0 || order.is_empty() || src.len() % rows != 0 {
        return Err(bad());
    }
    let row = src.len() / rows;
    if row == 0 || row % order.len() != 0 {
        return Err(bad());
    }
    let w = row / order.len();
    let mut out = Vec::with_capacity(src.len());
    for r in src.chunks_exact(row) {
        for o in order {
            let at = *o as usize * w;
            out.extend_from_slice(r.get(at..at + w).ok_or_else(bad)?);
        }
    }
    Ok(out)
}

/// Fills `out` with `inner` after its column blocks were reordered (`Kind::Cols`). The packed codes, the scales and the biases of an MLX triple move
/// together: `tiled_cols` accepted the tensor only when a value head is a whole number of quantization groups.
pub(super) fn fill_cols(st: &StDir, inner: &Kind, order: &[u32], dtype: Dtype, out: &mut [u8]) -> Result<(), String> {
    match inner {
        Kind::Float { t, rows, cols, perm } => {
            let src = reorder_cols(st.bytes(t), *rows, order)?;
            fill_rows(&src, t.dtype, *rows, *cols, perm.as_deref(), dtype, out)
        }
        Kind::Quant { w, s, b, rows, cols, bits, group, perm } => {
            let (wb, sb, bb) = (reorder_cols(st.bytes(w), *rows, order)?, reorder_cols(st.bytes(s), *rows, order)?, reorder_cols(st.bytes(b), *rows, order)?);
            mlx::convert_tensor(*bits, &wb, &sb, s.dtype, &bb, b.dtype, *rows, *cols, *group, perm.as_deref(), out).map(|_| ())
        }
        _ => Err(bad_cfg("only a weight matrix has columns to reorder")),
    }
}

/// Wraps the last planned tensor so that its column blocks (one per entry of `order`) are reordered.
fn tiled_cols(p: &mut Planner<'_>, order: &[u32]) -> Result<(), String> {
    let mut it = p.items.pop().ok_or_else(|| bad_cfg("no tensor to reorder"))?;
    if let Kind::Quant { cols, bits, group, .. } = &it.kind {
        let head = cols / order.len();
        if cols % order.len() != 0 || head % group != 0 || (head * *bits as usize) % 32 != 0 {
            return Err(coded("err_mlx_group", &[], format!("{}: a value head of {head} columns is not a whole number of quantization groups of {group}", it.name)));
        }
    }
    it.kind = Kind::Cols { inner: Box::new(it.kind), order: order.to_vec() };
    p.items.push(it);
    Ok(())
}

/// The values of a 1-D tensor as f32, taken in `order` (`order[new] = old`).
fn values(p: &Planner<'_>, hf: &str, len: usize, order: Option<&[u32]>) -> Result<Vec<f32>, String> {
    let t = p.tensor(hf)?;
    if t.shape != [len] {
        return Err(bad_cfg(&format!("{hf}: shape {:?}, expected [{len}]", t.shape)));
    }
    p.float_out(t.dtype, false)?;
    let se = t.dtype.size().ok_or_else(|| bad_cfg("unreadable dtype"))?;
    let v: Vec<f32> = p.st.bytes(t).chunks_exact(se).map(|c| rd(t.dtype, c)).collect();
    if v.len() != len || v.iter().any(|x| !x.is_finite()) {
        return Err(bad_cfg(&format!("{hf} is truncated or holds a value that is not finite")));
    }
    match order {
        None => Ok(v),
        Some(o) => o.iter().map(|i| v.get(*i as usize).copied().ok_or_else(|| bad_cfg("permutation index out of range"))).collect(),
    }
}

fn computed(p: &mut Planner<'_>, gname: String, v: Vec<f32>) {
    p.items.push(Item { name: gname, dims: vec![v.len()], dtype: Dtype::F32, kind: Kind::Gen(v) });
}

/// A norm weight; `add_one` for the original layout. llama.cpp's converter widens bf16 to f32 before it adds, so the sum is an f32 one (Gemma's
/// `norm_plus_one` rounds to the dtype of the file; the two families differ here).
fn norm(p: &mut Planner<'_>, hf: &str, gname: &str, len: usize, add_one: bool) -> Result<(), String> {
    if !add_one {
        return p.vector(hf, gname, len, None);
    }
    let v = values(p, hf, len, None)?.into_iter().map(|x| x + 1.0).collect();
    computed(p, gname.to_string(), v);
    Ok(())
}

/// Every tensor of the model, validated (names, shapes, dtypes) before a weight byte is converted.
pub(super) fn plan(p: &mut Planner<'_>, hp: &Hp, q: &Q35Hp) -> Result<(), String> {
    let (e, hd) = (hp.n_embd, hp.head_dim());
    let (q_dim, kv_dim) = (hp.n_head * hd, hp.n_kv * hd);
    let (conv_dim, value_dim) = (q.conv_dim(), q.value_dim());
    let st = p.st;
    let root = ["language_model.model", "model.language_model", "model"].into_iter().find(|r| st.get(&format!("{r}.embed_tokens.weight")).is_some()).unwrap_or("model");
    let is_full = |i: usize| (i + 1) % q.interval == 0;

    // the layout of the whole folder, from the shape of every convolution (`[C, K, 1]` MLX, `[C, 1, K]` original; K is at least 2)
    let mut original: Option<bool> = None;
    for i in (0..hp.layers).filter(|i| !is_full(*i)) {
        let name = format!("{root}.layers.{i}.linear_attn.conv1d.weight");
        let shape = &p.tensor(&name)?.shape;
        let this = if *shape == [conv_dim, 1, q.conv_k] {
            true
        } else if *shape == [conv_dim, q.conv_k, 1] {
            false
        } else {
            return Err(bad_cfg(&format!("{name}: shape {shape:?}, expected [{conv_dim}, {}, 1] or [{conv_dim}, 1, {}]", q.conv_k, q.conv_k)));
        };
        if original.is_some_and(|o| o != this) {
            return Err(bad_cfg("the convolutions of the folder mix two layouts"));
        }
        original = Some(this);
    }
    let original = original.ok_or_else(|| bad_cfg("the model has no linear attention layer"))?;
    let add_one = (original && !plant(3)) || (!original && plant(15));

    let head = ["language_model.lm_head", "lm_head", "model.lm_head"].into_iter().find(|h| st.get(&format!("{h}.weight")).is_some());
    p.linear(&format!("{root}.embed_tokens"), "token_embd.weight", hp.vocab, e, None)?;
    if !hp.tie.unwrap_or(head.is_none()) {
        p.linear(head.unwrap_or("lm_head"), "output.weight", hp.vocab, e, None)?;
    }
    norm(p, &format!("{root}.norm.weight"), "output_norm.weight", e, add_one)?;

    let order = tiled_order(q.h_k, q.h_v);
    let order = order.as_deref();
    let rows = |block: usize, keep: usize, planted: bool| order.filter(|_| !planted).map(|o| block_rows(o, block, keep));
    let v_rows = rows(q.s, 2 * q.key_dim(), plant(2)); // Q and K rows stay, the V rows move by whole heads
    let z_rows = rows(q.s, 0, plant(6));
    let heads = order.filter(|_| !plant(7));
    for i in 0..hp.layers {
        let l = |s: &str| format!("{root}.layers.{i}.{s}");
        let g = |s: &str| format!("blk.{i}.{s}");
        norm(p, &l("input_layernorm.weight"), &g("attn_norm.weight"), e, add_one)?;
        norm(p, &l("post_attention_layernorm.weight"), &g("post_attention_norm.weight"), e, add_one)?;
        if is_full(i) {
            // Q holds [query | output gate] per head; the engine slices it. No Q/K permutation (NeoX pairing, like Qwen3)
            p.linear(&l("self_attn.q_proj"), &g("attn_q.weight"), 2 * q_dim, e, None)?;
            p.linear(&l("self_attn.k_proj"), &g("attn_k.weight"), kv_dim, e, None)?;
            p.linear(&l("self_attn.v_proj"), &g("attn_v.weight"), kv_dim, e, None)?;
            p.linear(&l("self_attn.o_proj"), &g("attn_output.weight"), e, q_dim, None)?;
            norm(p, &l("self_attn.q_norm.weight"), &g("attn_q_norm.weight"), hd, add_one)?;
            norm(p, &l("self_attn.k_norm.weight"), &g("attn_k_norm.weight"), hd, add_one)?;
        } else {
            p.linear(&l("linear_attn.in_proj_qkv"), &g("attn_qkv.weight"), conv_dim, e, v_rows.as_deref())?;
            p.linear(&l("linear_attn.in_proj_z"), &g("attn_gate.weight"), value_dim, e, z_rows.as_deref())?;
            p.linear(&l("linear_attn.in_proj_b"), &g("ssm_beta.weight"), q.h_v, e, heads)?;
            p.linear(&l("linear_attn.in_proj_a"), &g("ssm_alpha.weight"), q.h_v, e, heads)?;
            // depthwise: `[C, K, 1]` and `[C, 1, K]` are the same bytes, C rows of K taps
            let t = p.tensor(&l("linear_attn.conv1d.weight"))?.clone();
            p.float_out(t.dtype, false)?;
            p.items.push(Item { name: g("ssm_conv1d.weight"), dims: vec![q.conv_k, conv_dim], dtype: Dtype::F32, kind: Kind::Float { t, rows: conv_dim, cols: q.conv_k, perm: v_rows.clone() } });
            // both computed in f32, as the converter does; the exponential is rounded once, from f64
            let sign = if plant(5) { 1.0 } else { -1.0 };
            let a = values(p, &l("linear_attn.A_log"), q.h_v, heads)?.into_iter().map(|x| (sign * (x as f64).exp()) as f32).collect();
            computed(p, g("ssm_a"), a);
            p.vector(&l("linear_attn.dt_bias"), &g("ssm_dt.bias"), q.h_v, heads)?;
            norm(p, &l("linear_attn.norm.weight"), &g("ssm_norm.weight"), q.s, add_one && plant(4))?;
            p.linear(&l("linear_attn.out_proj"), &g("ssm_out.weight"), e, value_dim, None)?;
            if let Some(o) = order.filter(|_| !plant(1)) {
                tiled_cols(p, o)?;
            }
        }
        p.linear(&l("mlp.gate_proj"), &g("ffn_gate.weight"), hp.n_ff, e, None)?;
        p.linear(&l("mlp.up_proj"), &g("ffn_up.weight"), hp.n_ff, e, None)?;
        p.linear(&l("mlp.down_proj"), &g("ffn_down.weight"), e, hp.n_ff, None)?;
    }
    Ok(())
}
