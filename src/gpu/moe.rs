//! Mixture-of-experts FFN on the GPU (mB): OLMoE, Granite-MoE and Qwen3-MoE (the models `src/native/model.rs` runs on the CPU).
//!
//! The CPU recipe, reproduced here step by step (`moe_logits`, `moe_select`, `moe_token`, `moe_batch` of `native/model.rs`):
//! the router scores of a token are `gate_inp . xn` in f32; a softmax over ALL experts (maximum subtracted); the `k` largest
//! probabilities (a tie goes to the lower expert index); renormalised to sum 1 when the model says so (Granite, Qwen3-MoE; not OLMoE),
//! the sum taken in descending-probability order; then the chosen experts in expert-INDEX order. Each chosen expert is a SwiGLU FFN
//! (`silu(gate x) * (up x)`, then `down`), the weighted results are added in that index order, and `residual_scale` multiplies the sum
//! before the residual add.
//!
//! Design (no CPU round trip, one submission per token as before):
//! * the router is a normal f32 matvec (decode) or GEMM (prefill);
//! * `moe_select.wgsl` picks the experts on the GPU (one thread per token; `n_expert * k` is a few hundred operations);
//! * the expert matrices of a layer are uploaded stacked (expert `e` owns rows `e * n_rows ..`), in groups of whole experts that
//!   respect the adapter's buffer limit (one group on the 940MX), and the matrix-vector product of the chosen experts is the existing,
//!   validated `mv_*.wgsl` kernel of the format with a few lines patched (`patch_indirect`): the workgroup reads the expert number of
//!   its slot from the selection buffer and offsets the weight rows, the activation row and the output row accordingly. One dispatch
//!   serves all `k` chosen experts of a token (all `T * k` slots of a prefill batch) and a group without the expert does nothing;
//! * `moe_combine.wgsl` adds `residual_scale * sum_j w_j * down_j` to the residual stream.
//!
//! Granite also needs three scalings the dense path does not have; they live here so the dense kernels stay untouched: the attention
//! scale (the queries are multiplied by `attention.scale * sqrt(head_dim)` after RoPE, the attention kernel multiplies the scores by
//! `1 / sqrt(head_dim)`), `residual_scale` on the attention output (`moe_scale_add.wgsl`) and the logit scale (host side, in `model.rs`).

#![allow(dead_code)]

use super::device::{GpuBuffer, GpuDevice, Step};
use super::gemm::{self, GemmKernel, GemmParams};
use super::kernels::grid_2d;
use super::moe_group::{prefill_mode, GroupedPrefill};
use super::matvec::{self, upload_matrix, GpuMatrix, MvKernel};
use super::ops::{elem_groups, make_call, Act, Op, OpCall};
use super::pack;
use crate::native::gguf::Dtype;
use crate::native::model::{Config, MoeView, TensorView};
use std::sync::Arc;

/// The selection kernel keeps the probabilities of one token in private memory.
pub(crate) const MAX_EXPERTS: usize = 512;
pub(crate) const MAX_USED: usize = 16;

const SELECT_WGSL: &str = include_str!("shaders/moe_select.wgsl");
const COMBINE_WGSL: &str = include_str!("shaders/moe_combine.wgsl");
const SCALE_WGSL: &str = include_str!("shaders/moe_scale.wgsl");
const SCALE_ADD_WGSL: &str = include_str!("shaders/moe_scale_add.wgsl");

// ---------------------------------------------------------------------------------------------------- planted bugs (tests only)

/// Test hook: when a test sets this to the number of a bug of `PLANTS`, the shader that owns the bug is built with the defect (the model
/// level tests then prove that a wrong top-k order, a dropped renormalisation, a wrong expert offset... change the logits).
#[cfg(test)]
thread_local! {
    pub(crate) static PLANT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// (number, shader, text to find, replacement). Number 0 is "no bug".
#[cfg(test)]
pub(crate) const PLANTS: &[(usize, &str, &str, &str)] = &[
    (1, "select", "if (ci[b - 1u] <= ki) { break; }", "if (true) { break; }"),
    (2, "select", "if (p[2] != 0u) {", "if (p[2] == 99u) {"),
    (3, "indirect", "let ebase = (eid - p[6]) * p[4];", "let ebase = (eid - p[6]) * p[4] + p[4];"),
    (4, "combine", "acc += wt[t * k + j] * down[(t * k + j) * n + c];", "acc += down[(t * k + j) * n + c] + 0.0 * wt[t * k + j];"),
    (5, "select", "if (pr[e] > bv) {", "if (pr[e] >= bv) {"),
    (6, "indirect", "let xo = (slot / p[8]) * (p[1] / 4u);", "let xo = (slot / p[8]) * (p[1] / 4u) + 4u;"),
    (7, "gather", "let tok = lists[e * p[2] + r] / p[3];", "let tok = lists[e * p[2] + r] / p[3] + 1u;"),
    (8, "scatter", "let slot = lists[e * p[2] + r];", "let slot = lists[e * p[2] + r] ^ 1u;"),
    (9, "gemm", "weight4(p[5] + row0 + sr, k0 + kq)", "weight4(row0 + sr, k0 + kq)"),
    (10, "group", "if (sel[s] == e) {", "if (sel[s] == e || sel[s] == e + 1u) {"),
];

#[cfg(test)]
pub(crate) fn plant(shader: &str, src: String) -> String {
    let which = PLANT.with(|p| p.get());
    match PLANTS.iter().find(|e| e.0 == which && e.1 == shader) {
        Some((_, _, from, to)) => {
            assert_eq!(src.matches(from).count(), 1, "planted-bug marker '{from}' must appear exactly once in the {shader} shader");
            src.replace(from, to)
        }
        None => src,
    }
}
#[cfg(not(test))]
pub(crate) fn plant(_shader: &str, src: String) -> String {
    src
}

/// A planted shader gets its own pipeline-cache key (the cache also compares the text, this keeps the keys honest).
fn tag_plant(op: Op) -> Op {
    #[cfg(test)]
    {
        let w = PLANT.with(|p| p.get());
        if w != 0 {
            return Op { key: format!("{}_plant{w}", op.key), wgsl: op.wgsl };
        }
    }
    op
}

pub(crate) fn trace(what: &str) {
    if std::env::var_os("BURITI_MOE_TRACE").is_some() {
        eprintln!("[moe-trace] {what}");
    }
}

fn select_op() -> Op {
    tag_plant(Op::from("op_moe_select", &plant("select", SELECT_WGSL.replace("\r\n", "\n"))))
}
fn combine_op() -> Op {
    tag_plant(Op::from("op_moe_combine", &plant("combine", COMBINE_WGSL.replace("\r\n", "\n"))))
}

// ---------------------------------------------------------------------------------------------------- the indirect matvec kernels

const HEAD_MULTI: &str = "    let rows = p[0];\n    let row0 = (wid.y * nwg.x + wid.x) * ROWS;\n";
const HEAD_SINGLE: &str = "    let rows = p[0];\n    let row = wid.y * nwg.x + wid.x;\n";

/// The lines that find the expert of a workgroup. `p` = [chunk rows, cols, 0, blocks per row, rows per expert, k, first expert of the
/// group, experts in the group, x divisor, 0...]; `cnt` = [tokens, slots]. The slot of a workgroup is `gidx / workgroups_per_expert`; its
/// expert is `sel[slot]`; the weight rows are those of that expert INSIDE this group's matrix (`ebase`); `rows` is the end of the expert's
/// rows, so the last (partial) workgroup never reads the next expert; a slot whose expert is in another group (or beyond the live
/// slots) gets `rows = 0` and writes nothing. The activation row of a slot is `slot / divisor` (divisor `k`: gate and up read the row of
/// their token; divisor 1: the down matrix reads the row of its slot) and the output row of a slot is `slot`.
fn head_common(single: bool) -> String {
    let mut s = String::new();
    s.push_str("    let gidx = wid.y * nwg.x + wid.x;\n");
    if single {
        s.push_str("    let wpe = p[4];\n");
    } else {
        s.push_str("    let wpe = (p[4] + ROWS - 1u) / ROWS;\n");
    }
    s.push_str("    let slot = gidx / wpe;\n");
    if single {
        s.push_str("    let wr = gidx - slot * wpe;\n");
    } else {
        s.push_str("    let wr = (gidx - slot * wpe) * ROWS;\n");
    }
    s.push_str("    let eid = sel[min(slot, max(cnt[1], 1u) - 1u)];\n");
    s.push_str("    let inr = slot < cnt[1] && eid >= p[6] && eid < p[6] + p[7];\n");
    s.push_str("    let ebase = (eid - p[6]) * p[4];\n");
    s.push_str("    let rows = select(0u, ebase + p[4], inr);\n");
    if single {
        s.push_str("    let row = ebase + wr;\n");
    } else {
        s.push_str("    let row0 = ebase + wr;\n");
    }
    s.push_str("    let xo = (slot / p[8]) * (p[1] / 4u);\n");
    s.push_str("    let yb = slot * p[4] + wr;\n");
    s
}

fn replace_once(src: &mut String, from: &str, to: &str, what: &str) -> Result<(), String> {
    if src.matches(from).count() != 1 {
        return Err(format!("internal error: the MoE shader patch '{what}' does not apply exactly once"));
    }
    *src = src.replace(from, to);
    Ok(())
}

/// Every `x[` that starts an identifier (not `idx[`, `fx[`...) becomes `x[xo + `. Returns how many were changed.
fn offset_x_reads(src: &mut String) -> usize {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 64);
    let (mut n, mut last, mut i) = (0, 0, 0);
    while i + 1 < b.len() {
        if b[i] == b'x' && b[i + 1] == b'[' && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')) {
            out.push_str(&src[last..i]);
            out.push_str("x[xo + ");
            last = i + 2;
            i += 2;
            n += 1;
        } else {
            i += 1;
        }
    }
    out.push_str(&src[last..]);
    *src = out;
    n
}

/// The text of the expert-indirect version of a matvec kernel. Only whole-line patches of the validated shader; an error if one does not
/// apply (a future edit of an `mv_*.wgsl` file shows up as a failing test, never as a silently wrong kernel).
pub(crate) fn patch_indirect(k: &MvKernel) -> Result<String, String> {
    let single = !pack::multi_row(k.dtype);
    let mut s = k.wgsl.clone();
    let name = pack::name(k.dtype);
    if single {
        replace_once(&mut s, HEAD_SINGLE, &plant("indirect", head_common(true)), name)?;
        replace_once(&mut s, "y[p[2] + row] = scratch[0];", "y[yb] = scratch[0];", name)?;
    } else {
        replace_once(&mut s, HEAD_MULTI, &plant("indirect", head_common(false)), name)?;
        replace_once(&mut s, "y[p[2] + row0 + lid.x] = scratch[lid.x * WG];", "y[yb + lid.x] = scratch[lid.x * WG];", name)?;
    }
    if offset_x_reads(&mut s) == 0 {
        return Err(format!("internal error: the {name} matvec shader never reads x"));
    }
    // two more bindings after the parameter buffer: the selection and the live counts
    let key = "var<storage, read> p: array<u32>;";
    let line_end = s.find(key).ok_or("internal error: no parameter binding")? + key.len();
    let line_start = s[..line_end].rfind('\n').map_or(0, |i| i + 1);
    let binding: u32 = {
        let l = &s[line_start..line_end];
        let a = l.find("@binding(").ok_or("internal error: no binding number")? + "@binding(".len();
        let b = l[a..].find(')').ok_or("internal error: bad binding number")? + a;
        l[a..b].parse().map_err(|_| "internal error: bad binding number".to_string())?
    };
    s.insert_str(line_end, &format!("\n@group(0) @binding({}) var<storage, read> sel: array<u32>;\n@group(0) @binding({}) var<storage, read> cnt: array<u32>;", binding + 1, binding + 2));
    Ok(s)
}

/// The patched kernel of a format: `(kernel, rows per workgroup)`.
pub(crate) fn indirect_kernel(dtype: Dtype) -> Result<MvKernel, String> {
    let base = MvKernel::new(dtype, pack::DEFAULT_WG)?;
    let text = patch_indirect(&base)?;
    let tag = if plant_id() != 0 { format!("moe_plant{}", plant_id()) } else { "moe".to_string() };
    Ok(base.with_wgsl(&tag, text))
}

#[cfg(test)]
pub(crate) fn plant_id() -> usize {
    PLANT.with(|p| p.get())
}
#[cfg(not(test))]
pub(crate) fn plant_id() -> usize {
    0
}

// ---------------------------------------------------------------------------------------------------- weights

pub(crate) struct ExpertGroup {
    first: u32,
    count: u32,
    m: GpuMatrix,
    params: GpuBuffer,
}

/// All experts of one projection (gate, up or down) of one layer, stacked: expert `e` owns rows `e * n_rows ..`.
pub(crate) struct ExpertSlab {
    pub dtype: Dtype,
    pub n_rows: usize,
    pub cols: usize,
    groups: Vec<ExpertGroup>,
    /// per expert, for the grouped prefill: the parameters of its GEMM (`enable_grouped`)
    eparams: Vec<GpuBuffer>,
}

impl ExpertSlab {
    /// `div` is the activation divisor of the kernel (see `head_common`): `k` for gate and up, 1 for down. `max_bytes` lowers the
    /// buffer limit (tests use it to force several groups).
    pub(crate) fn upload(dev: &GpuDevice, v: &TensorView, n_expert: usize, k: usize, div: u32, max_bytes: Option<u64>) -> Result<ExpertSlab, String> {
        if n_expert == 0 || v.rows % n_expert != 0 {
            return Err(format!("expert tensor: {} rows do not split into {n_expert} experts", v.rows));
        }
        let n_rows = v.rows / n_expert;
        pack::check_shape(v.dtype, n_rows, v.cols)?;
        let limit = dev.caps.max_buffer_size.min(dev.caps.max_storage_buffer_binding_size);
        let limit = max_bytes.map_or(limit, |m| m.min(limit));
        let rbs = pack::array_row_bytes(v.dtype, v.cols);
        let rows_fit = rbs.iter().map(|&rb| limit / rb).min().unwrap_or(0);
        let per_group = ((rows_fit / n_rows as u64) as usize).min(n_expert);
        if per_group == 0 {
            return Err(format!("one expert ({n_rows} rows of {} bytes) does not fit in a buffer of {limit} bytes", rbs.iter().max().copied().unwrap_or(0)));
        }
        let rb = v.row_bytes;
        let nb = pack::blocks_per_row(v.dtype, v.cols) as u32;
        let mut groups = Vec::new();
        let mut first = 0;
        while first < n_expert {
            let count = per_group.min(n_expert - first);
            let base = first * n_rows;
            let rows = count * n_rows;
            let src = |s: u64, c: u64| v.bytes[(base + s as usize) * rb..(base + (s + c) as usize) * rb].to_vec();
            let m = upload_matrix(dev, v.dtype, rows as u64, v.cols as u64, &src, Some(limit))?;
            if m.chunks.len() != 1 {
                return Err("internal error: an expert group was split into several buffers".into());
            }
            let words: [u32; 16] = [rows as u32, v.cols as u32, 0, nb, n_rows as u32, k as u32, first as u32, count as u32, div, 0, 0, 0, 0, 0, 0, 0];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let params = dev.storage_from_bytes(&bytes, "moe.params")?;
            groups.push(ExpertGroup { first: first as u32, count: count as u32, m, params });
            first += count;
        }
        Ok(ExpertSlab { dtype: v.dtype, n_rows, cols: v.cols, groups, eparams: Vec::new() })
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.groups.iter().map(|g| g.m.resident_bytes).sum()
    }

    /// The parameter words of the GEMM of each expert (grouped prefill): `[0, rows, cols, blocks per row, rows, first row of the expert
    /// inside its group, 0, 0]`.
    pub(crate) fn enable_grouped(&mut self, dev: &GpuDevice) -> Result<(), String> {
        if !self.eparams.is_empty() {
            return Ok(());
        }
        let nb = pack::blocks_per_row(self.dtype, self.cols) as u32;
        let n_expert: usize = self.groups.iter().map(|g| g.count as usize).sum();
        for e in 0..n_expert {
            let g = self.groups.iter().find(|g| (g.first as usize) <= e && e < (g.first + g.count) as usize).ok_or("internal error: an expert is in no group")?;
            let wbase = (e - g.first as usize) * self.n_rows;
            let words: [u32; 8] = [0, self.n_rows as u32, self.cols as u32, nb, self.n_rows as u32, wbase as u32, 0, 0];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.eparams.push(dev.storage_from_bytes(&bytes, "moe.gparams")?);
        }
        Ok(())
    }

    /// The GEMM of expert `e` for up to `cap` tokens: `y[t * n_rows + r] = W_e[r] . x[t]`; the token count is `tp[0]`.
    pub(crate) fn gemm_step<'a>(&'a self, dev: &GpuDevice, e: usize, pipe: &'a wgpu::ComputePipeline, x: &'a GpuBuffer, y: &'a GpuBuffer, tp: &'a GpuBuffer, cap: usize) -> Result<Step<'a>, String> {
        let p = self.eparams.get(e).ok_or("the grouped prefill is not enabled for this layer")?;
        let g = self.groups.iter().find(|g| (g.first as usize) <= e && e < (g.first + g.count) as usize).ok_or("internal error: an expert is in no group")?;
        let mut buffers: Vec<&GpuBuffer> = g.m.chunks[0].bufs.iter().collect();
        buffers.push(x);
        buffers.push(y);
        buffers.push(p);
        buffers.push(tp);
        Ok(Step { pipeline: pipe, buffers, groups: super::moe_group::gemm_grid(dev, self.n_rows, cap)? })
    }

    pub(crate) fn n_groups(&self) -> usize {
        self.groups.len()
    }

    /// One dispatch per group. `slots_cap` slots of `n_rows` outputs each are written into `y`; the kernel stops at the live slot count
    /// of `cnt`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn steps<'a>(&'a self, dev: &GpuDevice, pipe: &'a wgpu::ComputePipeline, rows_per_group: u32, x: &'a GpuBuffer, y: &'a GpuBuffer, sel: &'a GpuBuffer, cnt: &'a GpuBuffer, slots_cap: u64) -> Result<Vec<Step<'a>>, String> {
        if y.len < slots_cap * self.n_rows as u64 * 4 {
            return Err("moe: the output buffer is too small for the slots".into());
        }
        let wpe = (self.n_rows as u64).div_ceil(rows_per_group as u64);
        let mut out = Vec::new();
        for g in &self.groups {
            let mut buffers: Vec<&GpuBuffer> = g.m.chunks[0].bufs.iter().collect();
            buffers.push(x);
            buffers.push(y);
            buffers.push(&g.params);
            buffers.push(sel);
            buffers.push(cnt);
            out.push(Step { pipeline: pipe, buffers, groups: grid_2d(slots_cap * wpe, dev.caps.max_compute_workgroups_per_dimension)? });
        }
        Ok(out)
    }
}

/// One MoE layer on the GPU.
pub(crate) struct MoeLayer {
    router: GpuMatrix,
    router_gp: GemmParams,
    gate: ExpertSlab,
    up: ExpertSlab,
    down: ExpertSlab,
}

impl MoeLayer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(dev: &GpuDevice, v: &MoeView, n_expert: usize, k: usize, n_embd: usize, n_ff: usize, what: &str, max_bytes: Option<u64>) -> Result<MoeLayer, String> {
        if n_expert > MAX_EXPERTS || k > MAX_USED || k == 0 || k > n_expert {
            return Err(format!("{what}: {n_expert} experts with {k} used are outside what the GPU selection supports ({MAX_EXPERTS} and {MAX_USED})"));
        }
        if v.router.len() != n_expert * n_embd {
            return Err(format!("{what}: the router has {} values, expected {}", v.router.len(), n_expert * n_embd));
        }
        if v.gate.cols != n_embd || v.gate.rows != n_expert * n_ff || v.up.cols != n_embd || v.up.rows != n_expert * n_ff || v.down.cols != n_ff || v.down.rows != n_expert * n_embd {
            return Err(format!("{what}: unexpected expert shapes"));
        }
        let rb = n_embd * 4;
        let bytes: Vec<u8> = v.router.iter().flat_map(|f| f.to_le_bytes()).collect();
        let router = upload_matrix(dev, Dtype::F32, n_expert as u64, n_embd as u64, &|s, c| bytes[s as usize * rb..(s + c) as usize * rb].to_vec(), None).map_err(|e| format!("{what} router: {e}"))?;
        let router_gp = gemm::gemm_params(dev, &router)?;
        Ok(MoeLayer {
            router,
            router_gp,
            gate: ExpertSlab::upload(dev, &v.gate, n_expert, k, k as u32, max_bytes).map_err(|e| format!("{what} gate experts: {e}"))?,
            up: ExpertSlab::upload(dev, &v.up, n_expert, k, k as u32, max_bytes).map_err(|e| format!("{what} up experts: {e}"))?,
            down: ExpertSlab::upload(dev, &v.down, n_expert, k, 1, max_bytes).map_err(|e| format!("{what} down experts: {e}"))?,
        })
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.router.resident_bytes + self.gate.resident_bytes() + self.up.resident_bytes() + self.down.resident_bytes()
    }

    pub(crate) fn dtypes(&self) -> [Dtype; 3] {
        [self.gate.dtype, self.up.dtype, self.down.dtype]
    }

    /// Per-expert GEMM parameters for the grouped prefill (called when the prefill is enabled).
    pub(crate) fn enable_grouped(&mut self, dev: &GpuDevice) -> Result<(), String> {
        self.gate.enable_grouped(dev)?;
        self.up.enable_grouped(dev)?;
        self.down.enable_grouped(dev)
    }
}

/// A 1 x 4 f32 matrix standing where the dense FFN matrices of a MoE layer would be (they are never read; the model struct keeps them
/// non-optional).
pub(crate) fn placeholder(dev: &GpuDevice) -> Result<GpuMatrix, String> {
    upload_matrix(dev, Dtype::F32, 1, 4, &|_, _| vec![0u8; 16], None)
}

// ---------------------------------------------------------------------------------------------------- work buffers and calls

/// The buffers and small kernels of the MoE FFN for up to `cap` tokens (1 for decode, the batch size for prefill).
pub(crate) struct MoeBuf {
    cap: usize,
    batch: bool,
    k: usize,
    n_ff: usize,
    logits: GpuBuffer,
    sel: GpuBuffer,
    wt: GpuBuffer,
    cnt: GpuBuffer,
    tp: GpuBuffer,
    g: GpuBuffer,
    u: GpuBuffer,
    a: GpuBuffer,
    d: GpuBuffer,
    select: OpCall,
    act: OpCall,
    combine: OpCall,
}

impl MoeBuf {
    fn new(dev: &GpuDevice, c: &MoeParams, cap: usize, batch: bool) -> Result<MoeBuf, String> {
        let (ne, k, n_ff, n_embd) = (c.n_expert, c.k, c.n_ff, c.n_embd);
        let f = |n: usize, s: &str| dev.create_storage((n * 4) as u64, s);
        let slots = cap * k;
        let maxg = dev.caps.max_compute_workgroups_per_dimension;
        let b = MoeBuf {
            cap,
            batch,
            k,
            n_ff,
            logits: f(cap * ne, "moe.logits")?,
            sel: f(slots, "moe.sel")?,
            wt: f(slots, "moe.wt")?,
            cnt: dev.storage_from_bytes(&[0u8; 16], "moe.cnt")?,
            tp: gemm::token_count_buffer(dev)?,
            g: f(slots * n_ff, "moe.g")?,
            u: f(slots * n_ff, "moe.u")?,
            a: f(slots * n_ff, "moe.a")?,
            d: f(slots * n_embd, "moe.d")?,
            select: make_call(dev, &select_op(), &[ne as u32, k as u32, c.norm as u32, 0], grid_2d(cap as u64, maxg)?)?,
            act: super::ops::act(dev, &Op::act(Act::SiluMul), (slots * n_ff) as u32)?,
            combine: make_call(dev, &combine_op(), &[n_embd as u32, k as u32, c.rs.to_bits()], elem_groups(dev, (cap * n_embd) as u64, 256)?)?,
        };
        b.set_tokens(dev, cap)?;
        Ok(b)
    }

    /// The live token count of the next submission (the grids are sized for `cap`).
    fn set_tokens(&self, dev: &GpuDevice, t: usize) -> Result<(), String> {
        let t = t.min(self.cap);
        let mut w = [0u8; 16];
        w[..4].copy_from_slice(&(t as u32).to_le_bytes());
        w[4..8].copy_from_slice(&((t * self.k) as u32).to_le_bytes());
        dev.upload_bytes(&self.cnt, 0, &w)?;
        gemm::set_tokens(dev, &self.tp, t as u32)?;
        self.act.set_params(dev, &[(t * self.k * self.n_ff) as u32])
    }
}

/// What the MoE kernels need to know about the model.
#[derive(Clone, Copy)]
pub(crate) struct MoeParams {
    pub n_expert: usize,
    pub k: usize,
    pub n_ff: usize,
    pub n_embd: usize,
    /// renormalise the weights of the chosen experts (Granite, Qwen3-MoE)
    pub norm: bool,
    /// `residual_scale` of the model (1 unless Granite)
    pub rs: f32,
}

/// The MoE state of a `GpuModel`: the kernels shared by every layer and the work buffers.
pub(crate) struct MoeRuntime {
    mp: MoeParams,
    n_expert: usize,
    k: usize,
    n_embd: usize,
    n_ff: usize,
    qd: usize,
    /// one patched matvec pipeline per format used by an expert tensor: (format, rows per workgroup, pipeline)
    pipes: Vec<(Dtype, u32, Arc<wgpu::ComputePipeline>)>,
    mv_router: (MvKernel, Arc<wgpu::ComputePipeline>),
    gemm_router: Option<Arc<wgpu::ComputePipeline>>,
    dec: MoeBuf,
    pf: Option<MoeBuf>,
    grouped: Option<GroupedPrefill>,
    // Granite
    rs: f32,
    q_factor: Option<f32>,
    add_dec: Option<OpCall>,
    add_pf: Option<OpCall>,
    qs_dec: Option<OpCall>,
    qs_pf: Option<OpCall>,
}

impl MoeRuntime {
    pub(crate) fn new<'a>(dev: &GpuDevice, c: &Config, layers: impl Iterator<Item = &'a MoeLayer>) -> Result<MoeRuntime, String> {
        trace("runtime: indirect pipelines");
        let mut pipes: Vec<(Dtype, u32, Arc<wgpu::ComputePipeline>)> = Vec::new();
        for l in layers {
            for d in l.dtypes() {
                if !pipes.iter().any(|(pd, _, _)| *pd == d) {
                    let k = indirect_kernel(d)?;
                    let p = k.pipeline(dev)?;
                    pipes.push((d, k.rows_per_group, p));
                }
            }
        }
        trace("runtime: router matvec pipeline");
        let mv = MvKernel::new(Dtype::F32, pack::DEFAULT_WG)?;
        let mvp = mv.pipeline(dev)?;
        trace("runtime: decode buffers and small kernels");
        let qd = c.n_head * c.head_dim;
        let q_factor = if c.att_scale > 0.0 {
            let f = c.att_scale * (c.head_dim as f32).sqrt();
            ((f - 1.0).abs() > 1e-7).then_some(f)
        } else {
            None
        };
        let rs = c.residual_scale;
        let scale_add = Op::from("op_moe_scale_add", SCALE_ADD_WGSL);
        let scale = Op::from("op_moe_scale", SCALE_WGSL);
        let add_dec = if rs != 1.0 { Some(make_call(dev, &scale_add, &[c.n_embd as u32, rs.to_bits()], elem_groups(dev, c.n_embd as u64, 256)?)?) } else { None };
        let qs_dec = match q_factor {
            Some(f) => Some(make_call(dev, &scale, &[qd as u32, f.to_bits()], elem_groups(dev, qd as u64, 256)?)?),
            None => None,
        };
        let mp = MoeParams { n_expert: c.n_expert, k: c.n_expert_used, n_ff: c.n_ff, n_embd: c.n_embd, norm: c.moe_norm, rs };
        Ok(MoeRuntime {
            mp,
            n_expert: c.n_expert,
            k: c.n_expert_used,
            n_embd: c.n_embd,
            n_ff: c.n_ff,
            qd,
            pipes,
            mv_router: (mv, mvp),
            gemm_router: None,
            dec: MoeBuf::new(dev, &mp, 1, false)?,
            pf: None,
            grouped: None,
            rs,
            q_factor,
            add_dec,
            add_pf: None,
            qs_dec,
            qs_pf: None,
        })
    }

    /// The work buffers and small kernels of the batched prefill (`t_cap` tokens).
    pub(crate) fn enable_prefill<'a>(&mut self, dev: &GpuDevice, t_cap: usize, layers: impl Iterator<Item = &'a MoeLayer>) -> Result<(), String> {
        let mut dtypes: Vec<Dtype> = Vec::new();
        for l in layers {
            for d in l.dtypes() {
                if !dtypes.contains(&d) {
                    dtypes.push(d);
                }
            }
        }
        trace("enable_prefill: grouped");
        self.grouped = Some(GroupedPrefill::new(dev, &self.mp, t_cap, &dtypes)?);
        trace("enable_prefill: router gemm and batch buffers");
        let gk = GemmKernel::new(Dtype::F32)?;
        self.gemm_router = Some(gk.pipeline(dev)?);
        self.pf = Some(MoeBuf::new(dev, &self.mp, t_cap, true)?);
        let scale_add = Op::from("op_moe_scale_add", SCALE_ADD_WGSL);
        let scale = Op::from("op_moe_scale", SCALE_WGSL);
        self.add_pf = if self.rs != 1.0 { Some(make_call(dev, &scale_add, &[(t_cap * self.n_embd) as u32, self.rs.to_bits()], elem_groups(dev, (t_cap * self.n_embd) as u64, 256)?)?) } else { None };
        self.qs_pf = match self.q_factor {
            Some(f) => Some(make_call(dev, &scale, &[(t_cap * self.qd) as u32, f.to_bits()], elem_groups(dev, (t_cap * self.qd) as u64, 256)?)?),
            None => None,
        };
        Ok(())
    }

    /// Before each prefill batch of `t` tokens.
    pub(crate) fn set_batch(&self, dev: &GpuDevice, t: usize) -> Result<(), String> {
        if let Some(b) = &self.pf {
            b.set_tokens(dev, t)?;
        }
        if let Some(a) = &self.add_pf {
            a.set_params(dev, &[(t * self.n_embd) as u32, self.rs.to_bits()])?;
        }
        if let (Some(q), Some(f)) = (&self.qs_pf, self.q_factor) {
            q.set_params(dev, &[(t * self.qd) as u32, f.to_bits()])?;
        }
        Ok(())
    }

    /// `x += residual_scale * d` for the attention output, when the model scales it (Granite); `None` = the plain add.
    pub(crate) fn scaled_add(&self, batch: bool) -> Option<&OpCall> {
        if batch { self.add_pf.as_ref() } else { self.add_dec.as_ref() }
    }

    /// Scales the queries of Granite (after RoPE); `None` = no change.
    pub(crate) fn q_scale(&self, batch: bool) -> Option<&OpCall> {
        if batch { self.qs_pf.as_ref() } else { self.qs_dec.as_ref() }
    }

    fn pipe(&self, d: Dtype) -> Result<(&wgpu::ComputePipeline, u32), String> {
        self.pipes.iter().find(|(pd, _, _)| *pd == d).map(|(_, r, p)| (&**p, *r)).ok_or_else(|| format!("no MoE kernel for {}", pack::name(d)))
    }

    /// The steps of the MoE FFN of one layer: router, selection, the chosen experts, the weighted sum added to `x`. `xn` is the
    /// normalised input (token rows of `n_embd`), `x` the residual stream. `batch` picks the prefill buffers.
    pub(crate) fn steps<'a>(&'a self, dev: &GpuDevice, l: &'a MoeLayer, xn: &'a GpuBuffer, x: &'a GpuBuffer, batch: bool, t: usize, st: &mut Vec<Step<'a>>) -> Result<(), String> {
        let b = if batch { self.pf.as_ref().ok_or("the MoE prefill is not enabled")? } else { &self.dec };
        debug_assert_eq!(b.batch, batch);
        if batch {
            let p = self.gemm_router.as_ref().ok_or("the MoE prefill is not enabled")?;
            st.extend(gemm::gemm_steps(dev, p, &l.router, &l.router_gp, xn, &b.logits, &b.tp, b.cap as u32)?);
        } else {
            st.extend(matvec::steps(dev, self.mv_router.0.rows_per_group, &self.mv_router.1, &[&l.router], xn, &b.logits)?);
        }
        st.push(b.select.step(&[&b.logits, &b.sel, &b.wt, &b.cnt]));
        // a batch where every expert has about one token or more reads each expert once (grouped GEMMs); a small batch reads only the
        // chosen experts of each token (indirect matvec)
        let grouped = batch && match prefill_mode() {
            1 => false,
            2 => true,
            _ => t * self.k >= self.n_expert,
        };
        if grouped {
            let g = self.grouped.as_ref().ok_or("the grouped MoE prefill is not enabled")?;
            g.steps(dev, &l.gate, &l.up, &l.down, xn, &b.sel, &b.cnt, &b.d, st)?;
            st.push(b.combine.step(&[&b.d, &b.wt, x, &b.cnt]));
            return Ok(());
        }
        let slots = (b.cap * b.k) as u64;
        let (pg, rg) = self.pipe(l.gate.dtype)?;
        st.extend(l.gate.steps(dev, pg, rg, xn, &b.g, &b.sel, &b.cnt, slots)?);
        let (pu, ru) = self.pipe(l.up.dtype)?;
        st.extend(l.up.steps(dev, pu, ru, xn, &b.u, &b.sel, &b.cnt, slots)?);
        st.push(b.act.step(&[&b.g, &b.u, &b.a]));
        let (pd, rd) = self.pipe(l.down.dtype)?;
        st.extend(l.down.steps(dev, pd, rd, &b.a, &b.d, &b.sel, &b.cnt, slots)?);
        st.push(b.combine.step(&[&b.d, &b.wt, x, &b.cnt]));
        Ok(())
    }

    pub(crate) fn dims(&self) -> (usize, usize, usize, usize) {
        (self.n_expert, self.k, self.n_ff, self.n_embd)
    }
}

// ---------------------------------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::device::DEFAULT_TIMEOUT;
    use crate::gpu::pack::ErrAcc;
    use crate::gpu::select::AdapterSelector;
    use crate::native::model::moe_select;

    // The GPU tests of this file are `#[ignore]`: they need a real GPU (the 940MX of the development machine), and the software-adapter family
    // has killed the suite before (D104). Run them one at a time through the cargo queue:
    //   BURITI_MOE_GPU_TESTS=1 cargo test --bin buriti gpu::moe -- --ignored --nocapture --test-threads=1
    // and, for the real-model test, also `BURITI_TEST_MODEL=<a MoE .gguf>` (Granite 3.1 3B-A800M fits the 940MX; OLMoE and Qwen3-30B-A3B do not).
    // The guard serialises the tests inside the process (one GPU user at a time, and the global prefill-mode switch).
    pub(crate) fn gate() -> Option<std::sync::MutexGuard<'static, ()>> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        if std::env::var_os("BURITI_MOE_GPU_TESTS").is_none() {
            println!("SKIP: set BURITI_MOE_GPU_TESTS=1 to run the MoE GPU tests (they need a real GPU)");
            return None;
        }
        Some(LOCK.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The model file of the real-model test: `BURITI_TEST_MODEL`.
    pub(crate) fn gate_model() -> Option<String> {
        std::env::var("BURITI_TEST_MODEL").ok()
    }

    /// A result line (shown with `--nocapture`).
    pub(crate) fn note(line: &str) {
        println!("{line}");
    }

    fn selector() -> AdapterSelector {
        std::env::var("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best)
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn replace_once_txt(src: &str, from: &str, to: &str) -> String {
        assert_eq!(src.matches(from).count(), 1, "planted-bug marker '{from}' must appear exactly once");
        src.replace(from, to)
    }

    // ------------------------------------------------------------------ the patched kernels (no GPU needed)

    #[test]
    fn patch_applies_to_every_format_and_keeps_the_rest_of_the_kernel() {
        for d in pack::ALL_FORMATS {
            let base = MvKernel::new(d, pack::DEFAULT_WG).unwrap();
            let text = patch_indirect(&base).unwrap_or_else(|e| panic!("{}: {e}", pack::name(d)));
            assert!(text.contains("var<storage, read> sel: array<u32>;") && text.contains("var<storage, read> cnt: array<u32>;"), "{}", pack::name(d));
            assert!(text.contains("x[xo + "), "{}: x reads not offset", pack::name(d));
            assert!(!text.contains("p[2]"), "{}: the chunk row offset must be gone", pack::name(d));
            // every accumulation and reduction line of the original is still there
            for l in base.wgsl.lines().filter(|l| (l.contains("acc[") || l.contains("scratch[")) && !l.contains("p[2]")) {
                assert!(text.contains(l.trim()), "{}: line lost: {l}", pack::name(d));
            }
            // the new bindings follow the last one of the original
            let last = base.wgsl.matches("@binding(").count() as u32;
            assert!(text.contains(&format!("@binding({}) var<storage, read> sel", last)) && text.contains(&format!("@binding({}) var<storage, read> cnt", last + 1)), "{}", pack::name(d));
        }
        // a shader whose head lines changed is an error, not a wrong kernel
        let mut base = MvKernel::new(Dtype::Q4K, pack::DEFAULT_WG).unwrap();
        base.wgsl = base.wgsl.replace("let rows = p[0];", "let rows = p[1];");
        assert!(patch_indirect(&base).is_err());
    }

    #[test]
    fn x_offset_only_touches_whole_identifiers() {
        let mut s = "let a = x[i] + idx[2u] + fx[1] + x_b[0] + dot(w[b], x[xi + 1u]);".to_string();
        assert_eq!(offset_x_reads(&mut s), 2);
        assert_eq!(s, "let a = x[xo + i] + idx[2u] + fx[1] + x_b[0] + dot(w[b], x[xo + xi + 1u]);");
    }

    /// The fit numbers of the two real files in the owner's folder of test models against the 940MX (4096 MiB): the refusal comes from the existing
    /// `choose` rule, which counts the whole file (all experts are resident) plus the f16 KV cache and the 100 MiB margin.
    #[test]
    fn real_moe_files_against_the_memory_of_the_940mx() {
        const MIB: f64 = 1048576.0;
        let mem = 4096.0 * MIB;
        // OLMoE 1B-7B Q4_K_M (4213512192 bytes): 16 layers, 16 KV heads of 128, 1024 context
        let olmoe = crate::gpu::choose::need_bytes(4_213_512_192, 16, 16 * 128, 1024) as f64;
        assert!(olmoe > mem * crate::gpu::choose::AUTO_MEMORY_FRACTION, "OLMoE must not be taken in auto");
        assert!(olmoe > mem, "OLMoE must not fit even when the GPU is forced");
        // Granite 3.1 3B-A800M Q4_K_M (2016888384 bytes): 32 layers, 8 KV heads of 64
        let granite = crate::gpu::choose::need_bytes(2_016_888_384, 32, 8 * 64, 1024) as f64;
        assert!(granite <= mem * crate::gpu::choose::AUTO_MEMORY_FRACTION, "Granite must fit in auto ({:.0} MiB needed)", granite / MIB);
        println!("OLMoE needs {:.0} MiB, Granite {:.0} MiB, of {:.0} MiB (auto limit {:.0} MiB)", olmoe / MIB, granite / MIB, mem / MIB, mem * crate::gpu::choose::AUTO_MEMORY_FRACTION / MIB);
    }

    // ------------------------------------------------------------------ the selection kernel

    fn run_select(dev: &GpuDevice, op: &Op, logits: &[f32], t: usize, ne: usize, k: usize, norm: bool) -> (Vec<u32>, Vec<f32>) {
        let call = make_call(dev, op, &[ne as u32, k as u32, norm as u32, 0], grid_2d(t as u64, dev.caps.max_compute_workgroups_per_dimension).unwrap()).unwrap();
        let lg = dev.storage_from_f32(logits, "t.logits").unwrap();
        let sel = dev.create_storage((t * k * 4) as u64, "t.sel").unwrap();
        let wt = dev.create_storage((t * k * 4) as u64, "t.wt").unwrap();
        let mut c = [0u8; 16];
        c[..4].copy_from_slice(&(t as u32).to_le_bytes());
        let cnt = dev.storage_from_bytes(&c, "t.cnt").unwrap();
        call.run(dev, &[&lg, &sel, &wt, &cnt], 1).expect("the selection must run");
        let s = dev.read_back(&sel, 0, (t * k * 4) as u64, DEFAULT_TIMEOUT).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        (s, dev.read_back_f32(&wt, t * k, DEFAULT_TIMEOUT).unwrap())
    }

    /// Router scores for `t` tokens: continuous random values, one row with exact ties and one row with huge scores (the softmax must
    /// subtract the maximum).
    fn scores(t: usize, ne: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut v: Vec<f32> = (0..t * ne).map(|_| lcg(&mut s) * 3.0).collect();
        // token 1: ties among the leaders (the lower index must win)
        for e in 0..ne {
            v[ne + e] = if e % 5 == 2 { 2.5 } else { -1.0 + (e % 3) as f32 * 0.1 };
        }
        // token 2: large scores (exp would overflow without the maximum)
        for e in 0..ne {
            v[2 * ne + e] += 95.0;
        }
        v
    }

    /// 0 when the GPU selection equals the CPU one (the same experts in the same order, weights within 3e-6); the number of mismatching tokens otherwise.
    fn select_mismatches(dev: &GpuDevice, op: &Op, ne: usize, k: usize, norm: bool, t: usize) -> usize {
        let lg = scores(t, ne, 7 + ne as u64);
        let (sel, wt) = run_select(dev, op, &lg, t, ne, k, norm);
        let mut bad = 0;
        for i in 0..t {
            let want = moe_select(&lg[i * ne..(i + 1) * ne], k, norm);
            let ok = want.iter().enumerate().all(|(j, &(e, w))| sel[i * k + j] as usize == e && (wt[i * k + j] - w).abs() <= 3e-6 + 3e-6 * w.abs());
            if !ok {
                bad += 1;
            }
        }
        bad
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_MOE_GPU_TESTS=1 cargo test --bin buriti gpu::moe -- --ignored --nocapture --test-threads=1"]
    fn moe_select_kernel_matches_the_cpu_router() {
        let Some(_g) = gate() else { return };
        let dev = GpuDevice::open(&selector()).expect("an adapter");
        note(&format!("[select] adapter {}", dev.name()));
        let op = select_op();
        for (ne, k) in [(8usize, 2usize), (16, 1), (40, 8), (64, 8), (128, 8), (512, 16)] {
            for norm in [true, false] {
                let bad = select_mismatches(&dev, &op, ne, k, norm, 19);
                note(&format!("[select]   {ne} experts, {k} used, renormalised {norm}: {bad} of 19 tokens differ from the CPU router"));
                assert_eq!(bad, 0, "{ne} experts, {k} used, norm {norm}");
            }
        }
        // planted bugs: each must change the result
        let bugs: [(&str, &str, &str); 4] = [
            ("not ordered by expert index (probability order)", "if (ci[b - 1u] <= ki) { break; }", "if (true) { break; }"),
            ("ties go to the higher index", "if (pr[e] > bv) {", "if (pr[e] >= bv) {"),
            ("renormalisation dropped", "if (p[2] != 0u) {", "if (p[2] == 99u) {"),
            ("softmax without the maximum", "exp(logits[base + e] - mx)", "exp(logits[base + e])"),
        ];
        for (i, (what, from, to)) in bugs.iter().enumerate() {
            let bad_op = Op::from(&format!("op_moe_select_bug{i}"), &replace_once_txt(&SELECT_WGSL.replace("\r\n", "\n"), from, to));
            let n = select_mismatches(&dev, &bad_op, 64, 8, true, 19);
            note(&format!("[select]   planted bug '{what}': {n} of 19 tokens wrong"));
            assert!(n > 0, "planted bug '{what}' was NOT detected");
        }
    }

    // ------------------------------------------------------------------ the indirect matvec

    struct Case {
        d: Dtype,
        ne: usize,
        n_rows: usize,
        cols: usize,
        k: usize,
        t: usize,
    }

    /// Worst relative error (against the exact f64 reference of the CPU decoder) of the indirect matvec for one case. `down` = the
    /// activation row of a slot is the slot's own (divisor 1); otherwise it is the token's. `max_bytes` forces several groups.
    fn indirect_error(dev: &GpuDevice, kern: &MvKernel, c: &Case, down: bool, max_bytes: Option<u64>) -> (pack::ErrStats, usize) {
        let raw = pack::gen_rows(c.d, 0, (c.ne * c.n_rows) as u64, c.cols, 31);
        let rb = pack::native_row_bytes(c.d, c.cols) as usize;
        let view = TensorView { dtype: c.d, rows: c.ne * c.n_rows, cols: c.cols, row_bytes: rb, off: 0, bytes: &raw };
        let div = if down { 1 } else { c.k as u32 };
        let slab = ExpertSlab::upload(dev, &view, c.ne, c.k, div, max_bytes).expect("upload");
        let slots = c.t * c.k;
        // a distinct set of k experts per token, ascending, derived from a counter
        let mut s = 99u64;
        let mut sel: Vec<u32> = Vec::new();
        for _ in 0..c.t {
            let mut pick: Vec<u32> = Vec::new();
            while pick.len() < c.k {
                let e = ((lcg(&mut s) * 0.5 + 0.5) * c.ne as f32) as usize % c.ne;
                if !pick.contains(&(e as u32)) {
                    pick.push(e as u32);
                }
            }
            pick.sort_unstable();
            sel.extend(pick);
        }
        let n_x = if down { slots } else { c.t };
        let xs: Vec<Vec<f32>> = (0..n_x).map(|i| pack::gen_x(c.cols, 500 + i as u64)).collect();
        let xflat: Vec<f32> = xs.iter().flatten().copied().collect();
        let gx = dev.storage_from_f32(&xflat, "t.x").unwrap();
        let gy = dev.create_storage((slots * c.n_rows * 4) as u64, "t.y").unwrap();
        let gsel = dev.storage_from_bytes(&sel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), "t.sel").unwrap();
        let mut cn = [0u8; 16];
        cn[..4].copy_from_slice(&(c.t as u32).to_le_bytes());
        cn[4..8].copy_from_slice(&(slots as u32).to_le_bytes());
        let gcnt = dev.storage_from_bytes(&cn, "t.cnt").unwrap();
        let pipe = kern.pipeline(dev).expect("the patched kernel must compile");
        let st = slab.steps(dev, &pipe, kern.rows_per_group, &gx, &gy, &gsel, &gcnt, slots as u64).unwrap();
        dev.run_steps(&st, 1, DEFAULT_TIMEOUT).unwrap();
        let y = dev.read_back_f32(&gy, slots * c.n_rows, DEFAULT_TIMEOUT).unwrap();
        let mut acc = ErrAcc::default();
        for slot in 0..slots {
            let x = &xs[if down { slot } else { slot / c.k }];
            for r in 0..c.n_rows {
                let row = sel[slot] as usize * c.n_rows + r;
                acc.add(y[slot * c.n_rows + r], pack::reference_row(c.d, &raw[row * rb..(row + 1) * rb], x));
            }
        }
        (acc.finish(), slab.n_groups())
    }

    fn case_for(d: Dtype) -> Case {
        // n_rows is not a multiple of the rows per workgroup (4, 2 for Q6_K) so the partial last workgroup of an expert is exercised
        let cols = if pack::col_multiple(d) == 256 { 512 } else { 96 };
        Case { d, ne: 7, n_rows: 70, cols, k: 3, t: 5 }
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_MOE_GPU_TESTS=1 cargo test --bin buriti gpu::moe -- --ignored --nocapture --test-threads=1"]
    fn moe_indirect_matvec_matches_the_reference_for_every_format() {
        let Some(_g) = gate() else { return };
        let dev = GpuDevice::open(&selector()).expect("an adapter");
        note(&format!("[indirect] adapter {}", dev.name()));
        for d in pack::ALL_FORMATS {
            let c = case_for(d);
            let kern = indirect_kernel(d).unwrap();
            let rbmax = pack::array_row_bytes(d, c.cols).into_iter().max().unwrap();
            for down in [false, true] {
                // one group, and several groups of 2 experts (an expert may sit in any of them)
                for max in [None, Some(rbmax * c.n_rows as u64 * 2)] {
                    let (s, groups) = indirect_error(&dev, &kern, &c, down, max);
                    note(&format!("[indirect]   {} down={down} groups={groups}: worst error {:.2e} (CPU float kernel {:.2e})", pack::name(d), s.max_gpu, s.max_cpu));
                    if max.is_some() {
                        assert_eq!(groups, c.ne.div_ceil(2), "{}: group count", pack::name(d));
                    }
                    assert!(s.passes(pack::TOL), "{} down={down} {max:?}: {s:?}", pack::name(d));
                }
            }
        }
        // planted bugs on three formats (one single-row, two multi-row): each must be caught
        let bugs: [(&str, &str, &str); 5] = [
            ("expert offset ignores the group start", "let ebase = (eid - p[6]) * p[4];", "let ebase = eid * p[4];"),
            ("activation row ignores the slot", "let xo = (slot / p[8]) * (p[1] / 4u);", "let xo = 0u;"),
            ("output row ignores the slot", "let yb = slot * p[4] + wr;", "let yb = wr;"),
            ("wrong expert (next slot's)", "let eid = sel[min(slot, max(cnt[1], 1u) - 1u)];", "let eid = sel[min(slot + 1u, max(cnt[1], 1u) - 1u)];"),
            ("rows end of the chunk instead of the expert", "let rows = select(0u, ebase + p[4], inr);", "let rows = select(0u, p[0], inr);"),
        ];
        for d in [Dtype::F32, Dtype::Q8_0, Dtype::Q4K] {
            let c = case_for(d);
            let rbmax = pack::array_row_bytes(d, c.cols).into_iter().max().unwrap();
            let good = indirect_kernel(d).unwrap();
            for (i, (what, from, to)) in bugs.iter().enumerate() {
                let bad = good.with_wgsl(&format!("bug{i}"), replace_once_txt(&good.wgsl, from, to));
                // the group-start bug only shows with several groups; the others with any
                let mut caught = false;
                for max in [None, Some(rbmax * c.n_rows as u64 * 2)] {
                    for down in [false, true] {
                        if !indirect_error(&dev, &bad, &c, down, max).0.passes(pack::TOL) {
                            caught = true;
                        }
                    }
                }
                note(&format!("[indirect]   {} planted bug '{what}': {}", pack::name(d), if caught { "detected" } else { "not visible" }));
                // "rows end of the chunk" spills into the next expert's rows only where the race is lost: reported, not asserted
                if i != 4 {
                    assert!(caught, "{}: planted bug '{what}' was NOT detected", pack::name(d));
                }
            }
        }
    }
}

#[cfg(test)]
mod model_tests {
    use super::super::model::GpuModel;
    use super::tests::{gate, gate_model, note};
    use super::*;
    use crate::gpu::select::AdapterSelector;
    use crate::native::model::gpu_moe_kit::{tmp_path, write_moe, Gt, MoeSpec, QkNorm};
    use crate::native::model::{Config, Model};

    fn selector() -> AdapterSelector {
        std::env::var("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap()
    }

    fn log_softmax(v: &[f32]) -> Vec<f64> {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = v.iter().map(|&x| (x as f64 - m).exp()).sum();
        v.iter().map(|&x| x as f64 - m - s.ln()).collect()
    }

    /// Mean |logprob difference| over the CPU's top 10 and the maximum over the whole vocabulary.
    fn diff(cpu: &[f32], gpu: &[f32]) -> (f64, f64) {
        let (lc, lg) = (log_softmax(cpu), log_softmax(gpu));
        let mut order: Vec<usize> = (0..cpu.len()).collect();
        order.sort_by(|&a, &b| cpu[b].partial_cmp(&cpu[a]).unwrap());
        let top = order[..10].iter().map(|&i| (lc[i] - lg[i]).abs()).sum::<f64>() / 10.0;
        let all = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        (top, all)
    }

    fn set_mode(m: u8) {
        crate::gpu::moe_group::PREFILL_MODE.store(m, std::sync::atomic::Ordering::Relaxed);
    }

    struct Report {
        top1_cpu: usize,
        top1_seq: usize,
        top1_pf: usize,
        top1_pg: usize,
        mean_seq: f64,
        max_seq: f64,
        mean_pf: f64,
        max_pf: f64,
        mean_pg: f64,
        max_pg: f64,
        greedy_seq: bool,
        greedy_pf: bool,
        greedy_pg: bool,
        note: String,
    }

    /// The CPU engine (f32 activations: `BURITI_FLOAT_ACT=1` is set here, once per process, before any CPU matvec) against the GPU token by
    /// token and against the GPU batched prefill (batches of 32, so a 45-token prompt has a full and a partial batch), through both prefill
    /// paths, then 6 greedy tokens.
    fn run(sp: &MoeSpec, tweak: &dyn Fn(&mut Config)) -> Report {
        trace("run: start");
        std::env::set_var("BURITI_FLOAT_ACT", "1");
        let path = tmp_path("gpu-moe");
        write_moe(sp, &path);
        trace("run: model written");
        let mut model = Model::load_with(&path, false).expect("the synthetic MoE model must load on the CPU engine");
        tweak(&mut model.cfg);
        trace("run: CPU model loaded");
        let mut gm = GpuModel::open(&model, &selector(), 128).expect("the synthetic MoE model must load on the GPU");
        trace("run: GPU model loaded");
        gm.enable_prefill(32).expect("the prefill must build");
        trace("run: prefill enabled");
        let ids: Vec<u32> = (0..45u32).map(|i| 4 + (i * 7 + 3) % 250).collect();
        let n = ids.len();

        let mut s = model.new_session(128);
        for (i, &t) in ids.iter().enumerate() {
            model.forward(&mut s, t, i, i + 1 == n);
        }
        trace("run: CPU forward done");
        let cpu = s.logits.clone();
        let mut seq = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            seq = gm.forward(t, i).expect("GPU forward");
        }
        trace("run: GPU token by token done");
        // the two prefill paths: the indirect matvec of every (token, expert) pair, and the grouped GEMM per expert
        set_mode(1);
        let pf = gm.prefill(&ids, 0).expect("GPU prefill (indirect)");
        set_mode(2);
        let pg = gm.prefill(&ids, 0).expect("GPU prefill (grouped)");
        set_mode(0);

        let mut cpu_ids = Vec::new();
        let mut next = argmax(&cpu) as u32;
        for p in 0..6 {
            cpu_ids.push(next);
            model.forward(&mut s, next, n + p, true);
            next = argmax(&s.logits) as u32;
        }
        let greedy = |gm: &GpuModel, first: &[f32]| -> Vec<u32> {
            let (mut out, mut next) = (Vec::new(), argmax(first) as u32);
            for p in 0..6 {
                out.push(next);
                next = argmax(&gm.forward(next, n + p).unwrap()) as u32;
            }
            out
        };
        // the cache holds the last prefill (grouped): continue from it, then redo the indirect prefill and the sequential pass
        let g_pg = greedy(&gm, &pg);
        set_mode(1);
        let _ = gm.prefill(&ids, 0).unwrap();
        set_mode(0);
        let g_pf = greedy(&gm, &pf);
        for (i, &t) in ids.iter().enumerate() {
            gm.forward(t, i).unwrap();
        }
        let g_seq = greedy(&gm, &seq);
        let ((mean_seq, max_seq), (mean_pf, max_pf), (mean_pg, max_pg)) = (diff(&cpu, &seq), diff(&cpu, &pf), diff(&cpu, &pg));
        // Dropping a GpuDevice and opening another one in the same process hangs in the NVIDIA driver on the development machine (the
        // teardown hang seen with other tests too), so the device is leaked: these tests are small and the process is short-lived.
        std::mem::forget(gm);
        drop(model);
        std::fs::remove_file(&path).ok();
        Report {
            top1_cpu: argmax(&cpu),
            top1_seq: argmax(&seq),
            top1_pf: argmax(&pf),
            top1_pg: argmax(&pg),
            mean_seq,
            max_seq,
            mean_pf,
            max_pf,
            mean_pg,
            max_pg,
            greedy_seq: g_seq == cpu_ids,
            greedy_pf: g_pf == cpu_ids,
            greedy_pg: g_pg == cpu_ids,
            note: format!("CPU greedy {cpu_ids:?}"),
        }
    }

    fn passes(r: &Report) -> bool {
        r.top1_cpu == r.top1_seq && r.top1_cpu == r.top1_pf && r.top1_cpu == r.top1_pg && r.mean_seq < 0.01 && r.mean_pf < 0.01 && r.mean_pg < 0.01 && r.greedy_seq && r.greedy_pf && r.greedy_pg
    }

    fn show(label: &str, r: &Report) {
        note(&format!(
            "[model]   {label}: top-1 CPU {} / GPU {} / prefill indirect {} / grouped {}; top-10 logprob diff {:.5} (max {:.5}) token by token, {:.5} (max {:.5}) prefill indirect, {:.5} (max {:.5}) prefill grouped; greedy 6 tokens same as CPU: {} / {} / {}  [{}]",
            r.top1_cpu, r.top1_seq, r.top1_pf, r.top1_pg, r.mean_seq, r.max_seq, r.mean_pf, r.max_pf, r.mean_pg, r.max_pg, r.greedy_seq, r.greedy_pf, r.greedy_pg, r.note
        ));
    }

    struct Plant;
    impl Plant {
        fn new(id: usize) -> Plant {
            PLANT.with(|p| p.set(id));
            Plant
        }
    }
    impl Drop for Plant {
        fn drop(&mut self) {
            PLANT.with(|p| p.set(0));
        }
    }

    fn b(f: impl Fn(&mut Config) + 'static) -> Box<dyn Fn(&mut Config)> {
        Box::new(f)
    }

    fn specs() -> Vec<(&'static str, MoeSpec, Box<dyn Fn(&mut Config)>)> {
        vec![
            ("Qwen3-MoE shape, all f32, 8 experts, 3 used, per-head Q/K norms", MoeSpec::small(Gt::F32, Gt::F32, Gt::F32, QkNorm::PerHead), b(|_| {})),
            ("Qwen3-MoE shape, Q8_0 attention and gate/up, Q4_0 down", MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q4_0, QkNorm::PerHead), b(|_| {})),
            ("one expert used (top-1), Q8_0", MoeSpec { ne: 5, nu: 1, ..MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q8_0, QkNorm::Off) }, b(|_| {})),
            ("OLMoE shape: full-width Q/K norms, weights not renormalised", MoeSpec::small(Gt::F32, Gt::Q8_0, Gt::Q8_0, QkNorm::Full), b(|c| c.moe_norm = false)),
            (
                "Granite shape: residual scale, attention scale, logit scale, embedding scale",
                MoeSpec::small(Gt::F32, Gt::F32, Gt::F32, QkNorm::Off),
                b(|c| {
                    c.residual_scale = 0.22;
                    c.att_scale = 0.07;
                    c.logit_scale = 4.0;
                    c.embed_scale = 2.5;
                }),
            ),
        ]
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_MOE_GPU_TESTS=1 cargo test --bin buriti gpu::moe -- --ignored --nocapture --test-threads=1"]
    fn moe_model_matches_the_cpu_engine() {
        let Some(_g) = gate() else { return };
        for (label, sp, tweak) in specs() {
            let r = run(&sp, &*tweak);
            show(label, &r);
            assert!(passes(&r), "{label}");
        }
    }

    /// Every defect planted in a MoE kernel must change the logits of the whole model (the Q8_0/Q4_0 Qwen3-MoE shape).
    /// Bug 1 (experts in probability order instead of index order) and bug 5 (ties to the higher index) are not here: the first only
    /// changes the order of a sum and the second needs an exact tie, so both are equivalent mutants at model level; the select-kernel test
    /// (`moe_select_kernel_matches_the_cpu_router`) detects them.
    #[test]
    #[ignore = "needs a real GPU: BURITI_MOE_GPU_TESTS=1 cargo test --bin buriti gpu::moe -- --ignored --nocapture --test-threads=1"]
    fn moe_model_planted_bugs_are_detected() {
        let Some(_g) = gate() else { return };
        let (label, sp, tweak) = specs().remove(1);
        let ok = run(&sp, &*tweak);
        assert!(passes(&ok), "the unbroken model must pass first ({label})");
        for (id, what) in [
            (2usize, "renormalisation of the chosen weights dropped"),
            (3, "wrong expert offset (the next expert is read)"),
            (4, "expert weights not applied in the combine"),
            (6, "activation row offset by one vec4"),
            (7, "grouped prefill: gather takes the wrong token"),
            (8, "grouped prefill: scatter writes the wrong slot"),
            (9, "grouped prefill: GEMM ignores the expert base row"),
            (10, "grouped prefill: an expert also takes its neighbour's tokens"),
        ] {
            let _p = Plant::new(id);
            let r = run(&sp, &*tweak);
            show(&format!("planted bug {id}: {what}"), &r);
            assert!(!passes(&r), "planted bug {id} ('{what}') was NOT detected");
        }
    }

    // ------------------------------------------------------------------ the real file (Granite 3.1 3B-A800M), in child processes

    /// Runs this test binary again on `real_child` with `kind` (and the environment), returns its stdout. A child process because two of
    /// the settings are read once per process (`BURITI_FLOAT_ACT`, the repack switch) and the CPU speed must not run with f32 activations.
    fn run_child(kind: &str, model: &str, envs: &[(&str, &str)]) -> Result<String, String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["--exact", "gpu::moe::model_tests::real_child", "--nocapture", "--test-threads=1"]).env("MOE_CHILD", kind).env("MOE_MODEL", model).env_remove("BURITI_FLOAT_ACT").env_remove("BURITI_MOE_PREFILL").env_remove("BURITI_GPU_PROFILE");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let out = cmd.output().map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        if out.status.success() {
            Ok(text)
        } else {
            Err(format!("child '{kind}' failed ({}):\n{}\n{}", out.status, text.lines().rev().take(40).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n"), String::from_utf8_lossy(&out.stderr).lines().rev().take(20).collect::<Vec<_>>().join("\n")))
        }
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_MOE_GPU_TESTS=1 cargo test --bin buriti gpu::moe -- --ignored --nocapture --test-threads=1"]
    fn real_model_validation_and_speed() {
        let Some(_g) = gate() else { return };
        let Some(model) = gate_model() else {
            note("[real] no model file in the gate (model=<path>): skipped");
            return;
        };
        let mut failures = Vec::new();
        for (kind, envs) in [("parity", vec![("BURITI_FLOAT_ACT", "1")]), ("cpu", vec![]), ("gpu", vec![]), ("profile", vec![("BURITI_GPU_PROFILE", "1")])] {
            match run_child(kind, &model, &envs) {
                Ok(text) => text.lines().filter(|l| l.starts_with("REAL") || l.contains("profile") || l.starts_with("  ")).for_each(|l| note(&format!("[real:{kind}] {l}"))),
                Err(e) => {
                    note(&format!("[real:{kind}] FAILED: {e}"));
                    failures.push(kind);
                }
            }
        }
        assert!(failures.is_empty(), "children failed: {failures:?}");
    }

    fn ids_of(m: &Model, text: &str, n: usize) -> Vec<u32> {
        let mut ids = Vec::new();
        while ids.len() < n {
            ids.extend(m.tok.encode_plain(text));
        }
        ids.truncate(n);
        ids
    }

    /// The body of the child processes; does nothing unless `MOE_CHILD` is set.
    #[test]
    fn real_child() {
        let (Ok(kind), Ok(path)) = (std::env::var("MOE_CHILD"), std::env::var("MOE_MODEL")) else { return };
        let p = std::path::Path::new(&path);
        let text = "The quick brown fox jumps over the lazy dog, and then the cat sat on the warm mat by the window. ";
        match kind.as_str() {
            "parity" => {
                // CPU engine with f32 activations against the GPU: token by token, prefill through both paths, greedy continuation
                let model = Model::load_with(p, false).expect("load");
                let t0 = std::time::Instant::now();
                let mut gm = GpuModel::open(&model, &selector(), 256).expect("the model must load on the GPU");
                println!("REAL parity: adapter {}, GPU load {:.1} s, {:.0} MiB of weights, {:.0} MiB of KV cache", gm.adapter_name(), t0.elapsed().as_secs_f64(), gm.weight_bytes as f64 / 1048576.0, gm.kv_bytes as f64 / 1048576.0);
                gm.enable_prefill(64).expect("prefill");
                let ids = ids_of(&model, "The capital of France is", 5);
                let mut s = model.new_session(256);
                for (i, &t) in ids.iter().enumerate() {
                    model.forward(&mut s, t, i, i + 1 == ids.len());
                }
                let cpu = s.logits.clone();
                let mut gpu = Vec::new();
                for (i, &t) in ids.iter().enumerate() {
                    gpu = gm.forward(t, i).unwrap();
                }
                let (mean, max) = diff(&cpu, &gpu);
                println!("REAL parity token by token ({} tokens): top-1 CPU {} GPU {}; top-10 logprob diff {mean:.5}, max over the vocabulary {max:.5}", ids.len(), argmax(&cpu), argmax(&gpu));
                assert_eq!(argmax(&cpu), argmax(&gpu));
                assert!(mean < 0.01, "mean top-10 difference {mean}");
                let (mut cpu_ids, mut gpu_ids) = (Vec::new(), Vec::new());
                let (mut cn, mut gn) = (argmax(&cpu) as u32, argmax(&gpu) as u32);
                for p in 0..16 {
                    cpu_ids.push(cn);
                    model.forward(&mut s, cn, ids.len() + p, true);
                    cn = argmax(&s.logits) as u32;
                    gpu_ids.push(gn);
                    gn = argmax(&gm.forward(gn, ids.len() + p).unwrap()) as u32;
                }
                println!("REAL parity greedy 16 tokens: identical {} of 16; CPU {cpu_ids:?} GPU {gpu_ids:?}", cpu_ids.iter().zip(&gpu_ids).take_while(|(a, b)| a == b).count());
                assert_eq!(cpu_ids, gpu_ids);
                // prefill: 80 tokens in batches of 64 (a full one and a partial one), against the sequential GPU path and the CPU engine
                let ids = ids_of(&model, text, 80);
                let mut s = model.new_session(256);
                for (i, &t) in ids.iter().enumerate() {
                    model.forward(&mut s, t, i, i + 1 == ids.len());
                }
                let cpu = s.logits.clone();
                let mut cont = Vec::new();
                let mut a = argmax(&cpu) as u32;
                for p in 0..8 {
                    cont.push(a);
                    model.forward(&mut s, a, ids.len() + p, true);
                    a = argmax(&s.logits) as u32;
                }
                let mut seq = Vec::new();
                for (i, &t) in ids.iter().enumerate() {
                    seq = gm.forward(t, i).unwrap();
                }
                for (mode, name) in [(1u8, "indirect"), (2, "grouped")] {
                    set_mode(mode);
                    let pf = gm.prefill(&ids, 0).unwrap();
                    set_mode(0);
                    let (m_seq, x_seq) = diff(&seq, &pf);
                    let (m_cpu, x_cpu) = diff(&cpu, &pf);
                    println!("REAL parity prefill {name} (80 tokens): top-1 CPU {} seq {} prefill {}; top-10 diff vs sequential GPU {m_seq:.5} (max {x_seq:.5}), vs CPU {m_cpu:.5} (max {x_cpu:.5})", argmax(&cpu), argmax(&seq), argmax(&pf));
                    assert_eq!(argmax(&cpu), argmax(&pf));
                    assert!(m_cpu < 0.01 && m_seq < 0.01, "prefill {name}: {m_cpu} {m_seq}");
                    let (mut gcont, mut b) = (Vec::new(), argmax(&pf) as u32);
                    for p in 0..8 {
                        gcont.push(b);
                        b = argmax(&gm.forward(b, ids.len() + p).unwrap()) as u32;
                    }
                    println!("REAL parity prefill {name}: 8 greedy tokens after it, {} identical to the CPU continuation", cont.iter().zip(&gcont).filter(|(a, b)| a == b).count());
                    assert_eq!(cont, gcont);
                }
            }
            "cpu" => {
                let m = Model::load_with(p, true).expect("load with the repack");
                let ids = ids_of(&m, text, 128);
                let mut s = m.new_session(256);
                let t0 = std::time::Instant::now();
                m.forward_batch(&mut s, &ids, 0, true);
                let pp = ids.len() as f64 / t0.elapsed().as_secs_f64();
                let (mut next, mut pos) = (argmax(&s.logits) as u32, ids.len());
                let t1 = std::time::Instant::now();
                for _ in 0..16 {
                    m.forward(&mut s, next, pos, true);
                    next = argmax(&s.logits) as u32;
                    pos += 1;
                }
                println!("REAL cpu (int8 activations, repack): prefill 128 tokens {pp:.1} tok/s, generation 16 tokens {:.2} tok/s", 16.0 / t1.elapsed().as_secs_f64());
            }
            "gpu" | "profile" => {
                let m = Model::load_with(p, false).expect("load");
                let ids = ids_of(&m, text, 128);
                let mut gm = GpuModel::open(&m, &selector(), 256).expect("the model must load on the GPU");
                gm.enable_prefill(64).expect("prefill");
                // warm-up: one batch of each path and two tokens
                for mode in [1u8, 2] {
                    set_mode(mode);
                    let _ = gm.prefill(&ids[..64], 0).unwrap();
                }
                set_mode(0);
                for i in 0..2 {
                    let _ = gm.forward(ids[i], 64 + i).unwrap();
                }
                for (mode, name) in [(1u8, "indirect"), (2, "grouped"), (0, "auto")] {
                    set_mode(mode);
                    let t0 = std::time::Instant::now();
                    let first = gm.prefill(&ids, 0).unwrap();
                    let pp = ids.len() as f64 / t0.elapsed().as_secs_f64();
                    set_mode(0);
                    println!("REAL gpu prefill 128 tokens in batches of 64, {name}: {pp:.1} tok/s");
                    if mode == 2 && kind == "gpu" {
                        let (mut next, mut pos) = (argmax(&first) as u32, ids.len());
                        let t1 = std::time::Instant::now();
                        for _ in 0..16 {
                            next = argmax(&gm.forward(next, pos).unwrap()) as u32;
                            pos += 1;
                        }
                        println!("REAL gpu generation 16 tokens: {:.2} tok/s", 16.0 / t1.elapsed().as_secs_f64());
                    }
                    if kind == "profile" && mode != 0 {
                        // the profile prints from inside the prefill when BURITI_GPU_PROFILE is set; one decode token too
                        let _ = gm.forward(argmax(&first) as u32, ids.len()).unwrap();
                    }
                }
            }
            other => panic!("unknown child '{other}'"),
        }
        // leave without tearing the GPU device down (the driver can hang there, see `run`)
        use std::io::Write;
        let _ = std::io::stdout().flush();
        std::process::exit(0);
    }
}
