//! Grouped prefill of the MoE FFN on the GPU (mB): the tokens of a batch are sorted by expert and every expert runs ONE matrix product
//! (the batched GEMM of `gemm.rs`) over the tokens that chose it, so an expert's weights are read once per batch instead of once per
//! (token, expert) pair as in the indirect matvec of `moe.rs`. With 64 tokens, 8 of 40 experts each, an expert serves about 13 tokens.
//!
//! No CPU round trip: the number of tokens of each expert is only known on the GPU, so the grids are sized for the capacity of the batch
//! and each expert's GEMM reads its token count from a small buffer that the gather kernel fills (the GEMM leaves at once when its first
//! token is beyond the count, `tp[0]` of `gemm_main.wgsl`). Per layer and per expert: gather the rows of its tokens, gate and up GEMMs, the
//! SiLU product, the down GEMM, scatter the rows back to the slot of their (token, j) pair; then the same combine kernel as the indirect path.
//!
//! The GEMM shader is the validated one with a single line patched (`GEMM_FROM`): the first weight row of an expert inside the buffer of its
//! group (`p[5]`) is added to the row the decoder reads.

#![allow(dead_code)]

use super::device::{GpuBuffer, GpuDevice, Step};
use super::gemm::{GemmKernel, TILE};
use super::kernels::grid_2d;
use super::moe::{ExpertSlab, MoeParams};
use super::ops::{self, elem_groups, make_call, Act, Op, OpCall};
use crate::native::gguf::Dtype;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

const GROUP_WGSL: &str = include_str!("shaders/moe_group.wgsl");
const GATHER_WGSL: &str = include_str!("shaders/moe_gather.wgsl");
const SCATTER_WGSL: &str = include_str!("shaders/moe_scatter.wgsl");

const GEMM_FROM: &str = "weight4(row0 + sr, k0 + kq)";
const GEMM_TO: &str = "weight4(p[5] + row0 + sr, k0 + kq)";

/// 0 = decide per batch, 1 = always the indirect matvec, 2 = always the grouped GEMM. Tests set it; `BURITI_MOE_PREFILL=indirect|grouped`
/// sets it for a whole run (diagnostic, read once).
pub(crate) static PREFILL_MODE: AtomicU8 = AtomicU8::new(0);

pub(crate) fn prefill_mode() -> u8 {
    static ENV: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let forced = PREFILL_MODE.load(Ordering::Relaxed);
    if forced != 0 {
        return forced;
    }
    *ENV.get_or_init(|| match std::env::var("BURITI_MOE_PREFILL").as_deref() {
        Ok("indirect") => 1,
        Ok("grouped") => 2,
        _ => 0,
    })
}

struct ExpertBufs {
    xg: GpuBuffer,
    g: GpuBuffer,
    u: GpuBuffer,
    a: GpuBuffer,
    dn: GpuBuffer,
    tp: GpuBuffer,
    gather: OpCall,
    scatter: OpCall,
}

/// The work buffers, the small kernels and the patched GEMM pipelines of the grouped prefill (shared by all layers).
pub(crate) struct GroupedPrefill {
    cap: usize,
    ne: usize,
    lists: GpuBuffer,
    counts: GpuBuffer,
    group: OpCall,
    act: OpCall,
    ex: Vec<ExpertBufs>,
    gemm: Vec<(Dtype, Arc<wgpu::ComputePipeline>)>,
}

impl GroupedPrefill {
    pub(crate) fn new(dev: &GpuDevice, mp: &MoeParams, cap: usize, dtypes: &[Dtype]) -> Result<GroupedPrefill, String> {
        let f = |n: usize, s: &str| dev.create_storage((n * 4) as u64, s);
        let (ne, n_embd, n_ff, k) = (mp.n_expert, mp.n_embd, mp.n_ff, mp.k);
        let group = make_call(dev, &Op::from("op_moe_group", &super::moe::plant("group", GROUP_WGSL.replace("\r\n", "\n"))), &[ne as u32, cap as u32, 0, 0], elem_groups(dev, ne as u64, 64)?)?;
        let act = ops::act(dev, &Op::act(Act::SiluMul), (cap * n_ff) as u32)?;
        let gather_op = Op::from("op_moe_gather", &super::moe::plant("gather", GATHER_WGSL.replace("\r\n", "\n")));
        let scatter_op = Op::from("op_moe_scatter", &super::moe::plant("scatter", SCATTER_WGSL.replace("\r\n", "\n")));
        let mut ex = Vec::with_capacity(ne);
        for e in 0..ne {
            ex.push(ExpertBufs {
                xg: f(cap * n_embd, "moe.xg")?,
                g: f(cap * n_ff, "moe.eg")?,
                u: f(cap * n_ff, "moe.eu")?,
                a: f(cap * n_ff, "moe.ea")?,
                dn: f(cap * n_embd, "moe.edn")?,
                tp: dev.storage_from_bytes(&[0u8; 16], "moe.tp")?,
                gather: make_call(dev, &gather_op, &[e as u32, n_embd as u32, cap as u32, k as u32], elem_groups(dev, (cap * n_embd) as u64, 256)?)?,
                scatter: make_call(dev, &scatter_op, &[e as u32, n_embd as u32, cap as u32, 0], elem_groups(dev, (cap * n_embd) as u64, 256)?)?,
            });
        }
        let mut gemm: Vec<(Dtype, Arc<wgpu::ComputePipeline>)> = Vec::new();
        for &d in dtypes {
            if gemm.iter().any(|(gd, _)| *gd == d) {
                continue;
            }
            let k = GemmKernel::new(d)?;
            if k.wgsl.matches(GEMM_FROM).count() != 1 {
                return Err("internal error: the GEMM shader patch does not apply exactly once".into());
            }
            let text = k.wgsl.replace(GEMM_FROM, &super::moe::plant("gemm", GEMM_TO.to_string()));
            let tag = if super::moe::plant_id() != 0 { format!("moe_plant{}", super::moe::plant_id()) } else { "moe".to_string() };
            gemm.push((d, k.with_wgsl(&tag, text).pipeline(dev)?));
        }
        Ok(GroupedPrefill { cap, ne, lists: f(ne * cap, "moe.lists")?, counts: f(ne, "moe.counts")?, group, act, ex, gemm })
    }

    fn pipe(&self, d: Dtype) -> Result<&wgpu::ComputePipeline, String> {
        self.gemm.iter().find(|(gd, _)| *gd == d).map(|(_, p)| &**p).ok_or_else(|| "no grouped GEMM pipeline for this format".to_string())
    }

    /// The steps of the FFN of one layer after the selection: group, then per expert gather, three GEMMs, the activation, scatter.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn steps<'a>(&'a self, dev: &GpuDevice, gate: &'a ExpertSlab, up: &'a ExpertSlab, down: &'a ExpertSlab, xn: &'a GpuBuffer, sel: &'a GpuBuffer, cnt: &'a GpuBuffer, d: &'a GpuBuffer, st: &mut Vec<Step<'a>>) -> Result<(), String> {
        st.push(self.group.step(&[sel, cnt, &self.lists, &self.counts]));
        let (pg, pu, pd) = (self.pipe(gate.dtype)?, self.pipe(up.dtype)?, self.pipe(down.dtype)?);
        for (e, b) in self.ex.iter().enumerate() {
            st.push(b.gather.step(&[xn, &self.lists, &self.counts, &b.xg, &b.tp]));
            st.push(gate.gemm_step(dev, e, pg, &b.xg, &b.g, &b.tp, self.cap)?);
            st.push(up.gemm_step(dev, e, pu, &b.xg, &b.u, &b.tp, self.cap)?);
            st.push(self.act.step(&[&b.g, &b.u, &b.a]));
            st.push(down.gemm_step(dev, e, pd, &b.a, &b.dn, &b.tp, self.cap)?);
            st.push(b.scatter.step(&[&b.dn, &self.lists, &self.counts, d]));
        }
        Ok(())
    }

    pub(crate) fn n_experts(&self) -> usize {
        self.ne
    }
}

/// Grid of the GEMM of one expert: `n_rows` rows by the capacity of the batch.
pub(crate) fn gemm_grid(dev: &GpuDevice, n_rows: usize, cap: usize) -> Result<[u32; 3], String> {
    let _ = grid_2d(1, dev.caps.max_compute_workgroups_per_dimension)?;
    Ok([(n_rows as u32).div_ceil(TILE), (cap as u32).div_ceil(TILE), 1])
}
