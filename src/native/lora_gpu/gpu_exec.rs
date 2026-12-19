//! A25-LORAGPU: the GPU executor of the training program (`ops.rs`): compiles the WGSL kernels once, keeps the buffers, runs a list of ops as ONE compute pass
//! (one submission, with a hard time limit). Nothing here ever runs inside the server process: the GPU trainer lives in the training child process
//! (D229: one `GpuDevice` per process, never opened in the server; a hang is contained by the child and its time limit).

#![allow(dead_code)]

use super::ops::{Op, Work};
use crate::gpu::device::{GpuBuffer, GpuDevice, Step};
use crate::gpu::kernels::grid_2d;
use crate::gpu::select::AdapterSelector;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

/// Limit of one submission. A layer of the backward on a small GPU takes well under a second; this only catches a hang.
pub const RUN_TIMEOUT: Duration = Duration::from_secs(120);

pub const SHADERS: [(&str, &str); 14] = [
    ("mm", include_str!("shaders/mm.wgsl")),
    ("rms_fwd", include_str!("shaders/rms_fwd.wgsl")),
    ("rms_bwd", include_str!("shaders/rms_bwd.wgsl")),
    ("rope", include_str!("shaders/rope.wgsl")),
    ("bias", include_str!("shaders/bias.wgsl")),
    ("attn_fwd", include_str!("shaders/attn_fwd.wgsl")),
    ("attn_d", include_str!("shaders/attn_d.wgsl")),
    ("attn_bwd_q", include_str!("shaders/attn_bwd_q.wgsl")),
    ("attn_bwd_kv", include_str!("shaders/attn_bwd_kv.wgsl")),
    ("swiglu_fwd", include_str!("shaders/swiglu_fwd.wgsl")),
    ("swiglu_bwd", include_str!("shaders/swiglu_bwd.wgsl")),
    ("ew", include_str!("shaders/ew.wgsl")),
    ("ce", include_str!("shaders/ce.wgsl")),
    ("adam", include_str!("shaders/adam.wgsl")),
];

/// The device with the compiled kernels.
pub struct GpuCtx {
    pub dev: Arc<GpuDevice>,
    pipes: HashMap<&'static str, Arc<wgpu::ComputePipeline>>,
}

/// The buffers of a `Layout`: the persistent ones and the scratch ones (the scratch part is replaced when the sequence capacity grows).
pub struct GpuStore {
    pub persist: Vec<GpuBuffer>,
    pub scratch: Vec<GpuBuffer>,
    n_persist: usize,
}

impl GpuStore {
    pub fn get(&self, id: usize) -> &GpuBuffer {
        if id < self.n_persist {
            &self.persist[id]
        } else {
            &self.scratch[id - self.n_persist]
        }
    }
}

fn grid(w: Work, maxg: u32) -> Result<[u32; 3], String> {
    match w {
        Work::Elems(n) => grid_2d((n as u64).div_ceil(64).max(1), maxg),
        Work::Rows(r) => grid_2d(r.max(1) as u64, maxg),
        Work::Tiles { m, n } => {
            let (x, y) = (n.div_ceil(16).max(1) as u64, m.div_ceil(16).max(1) as u64);
            if x > maxg as u64 || y > maxg as u64 {
                return Err(format!("a product of {m} x {n} does not fit in a {maxg} x {maxg} grid of tiles"));
            }
            Ok([x as u32, y as u32, 1])
        }
    }
}

impl GpuCtx {
    /// Opens (or shares) the device the selector names and compiles every kernel. Errors are plain text (the caller falls back to the CPU).
    pub fn open(selector: &str) -> Result<GpuCtx, String> {
        let dev = GpuDevice::shared(&AdapterSelector::parse(selector))?;
        let mut pipes = HashMap::new();
        for (name, src) in SHADERS {
            let key = format!("lora_gpu.{name}");
            pipes.insert(name, dev.pipeline(&key, src, "main")?);
        }
        Ok(GpuCtx { dev, pipes })
    }

    /// Zero-filled buffers of the given sizes (floats).
    fn alloc(&self, sizes: &[usize], label: &str) -> Result<Vec<GpuBuffer>, String> {
        sizes.iter().map(|&n| self.dev.create_storage(n as u64 * 4, label)).collect()
    }

    pub fn new_store(&self, sizes: &[usize], n_persist: usize) -> Result<GpuStore, String> {
        let persist = self.alloc(&sizes[..n_persist], "lora.persist")?;
        let scratch = self.alloc(&sizes[n_persist..], "lora.scratch")?;
        Ok(GpuStore { persist, scratch, n_persist })
    }

    /// Replaces the scratch buffers (new sizes after the sequence capacity grew); the persistent ones are kept.
    pub fn renew_scratch(&self, store: &mut GpuStore, sizes: &[usize]) -> Result<(), String> {
        store.scratch = self.alloc(&sizes[store.n_persist..], "lora.scratch")?;
        Ok(())
    }

    pub fn upload(&self, store: &GpuStore, id: usize, data: &[f32]) -> Result<(), String> {
        self.dev.upload_f32(store.get(id), 0, data)
    }

    pub fn upload_u32(&self, store: &GpuStore, id: usize, data: &[u32]) -> Result<(), String> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for x in data {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        self.dev.upload_bytes(store.get(id), 0, &bytes)
    }

    pub fn read(&self, store: &GpuStore, id: usize, n: usize) -> Result<Vec<f32>, String> {
        self.dev.read_back_f32(store.get(id), n, RUN_TIMEOUT)
    }

    /// Runs the ops in order inside one compute pass (storage writes of one dispatch are visible to the next one) and waits.
    pub fn run_ops(&self, ops: &[Op], store: &GpuStore) -> Result<(), String> {
        if ops.is_empty() {
            return Ok(());
        }
        let maxg = self.dev.caps.max_compute_workgroups_per_dimension;
        let mut params: Vec<GpuBuffer> = Vec::with_capacity(ops.len());
        for op in ops {
            let mut bytes = Vec::new();
            for x in op.params() {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            params.push(self.dev.storage_from_bytes(&bytes, "lora.params")?);
        }
        let mut steps: Vec<Step> = Vec::with_capacity(ops.len());
        for (op, pb) in ops.iter().zip(params.iter()) {
            let pipe = self.pipes.get(op.kernel()).ok_or_else(|| format!("no kernel named {}", op.kernel()))?;
            let mut bufs: Vec<&GpuBuffer> = op.bufs().iter().map(|&i| store.get(i)).collect();
            bufs.push(pb);
            steps.push(Step { pipeline: &**pipe, buffers: bufs, groups: grid(op.work(), maxg)? });
        }
        self.dev.run_steps(&steps, 1, RUN_TIMEOUT)?;
        Ok(())
    }
}
