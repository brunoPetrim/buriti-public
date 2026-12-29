//! A70-GPUTRAIN: runs a whole pass (the forward or the backward of all layers) without waiting between its submissions.
//!
//! The bind groups of a pass are made once per layout and kept; only the parameters (which hold the sequence length) are written again, all in one
//! buffer. The steps are cut into submissions of bounded cost (`fused::chunks`, because Windows resets a card that works about 2 s on one). At most `MAX_QUEUED` of
//! them are ahead of the CPU, so a card that stopped is noticed after `RUN_TIMEOUT` and the card still never runs dry. The gradients come back in one
//! copy. While the CPU computes the output head a discrete card is kept at its working clock (`gpu::awake`, D528).

#![allow(dead_code)]

use super::clock;
use super::fused::{chunks, same_program, signature, Signature, MAX_COST};
use super::gpu_exec::{grid, GpuCtx, GpuStore, RUN_TIMEOUT};
use super::ops::Op;
use crate::gpu::awake::Awake;
use crate::gpu::device::{GpuBuffer, GpuDevice};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

/// Bytes bound as the parameters of one step (the longest list, AdamW, has 9 values).
const PARAM_BYTES: usize = 64;
/// Submissions the CPU may be ahead of the card.
const MAX_QUEUED: usize = 8;

struct Prog {
    sig: Signature,
    bytes: Vec<u8>,
    params: GpuBuffer,
    binds: Vec<wgpu::BindGroup>,
}

/// Timers of one submission that were not read yet: two per name.
struct Stamps {
    ticks: wgpu::Buffer,
    names: Vec<&'static str>,
}

#[derive(Default)]
pub struct Queue {
    progs: HashMap<usize, Prog>,
    ahead: VecDeque<wgpu::SubmissionIndex>,
    stamps: Vec<Stamps>,
    staging: Option<(u64, wgpu::Buffer)>,
    awake: Awake,
}

fn cause(e: &dyn std::error::Error) -> String {
    let mut s = e.to_string();
    let mut cur = e.source();
    while let Some(c) = cur {
        s.push_str(": ");
        s.push_str(&c.to_string());
        cur = c.source();
    }
    s
}

impl Queue {
    /// Forgets the kept bind groups (their buffers were replaced).
    pub fn forget(&mut self) {
        self.progs.clear();
    }

    /// Everything submitted before a finished readback is done.
    pub fn settled(&mut self) {
        self.ahead.clear();
    }

    pub fn while_cpu(&self, dev: &GpuDevice, work: &mut dyn FnMut()) {
        self.awake.run(dev, || work());
    }

    fn build(ctx: &GpuCtx, store: &GpuStore, ops: &[Op], sig: Signature, bytes: Vec<u8>, stride: usize) -> Result<Prog, String> {
        let dev = &*ctx.dev;
        let params = dev.storage_from_bytes(&bytes, "lora.program")?;
        let scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut binds = Vec::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            let bufs = op.bufs();
            let mut entries: Vec<wgpu::BindGroupEntry> = bufs
                .iter()
                .enumerate()
                .map(|(b, &id)| {
                    let g = store.get(id);
                    wgpu::BindGroupEntry { binding: b as u32, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &g.buffer, offset: 0, size: std::num::NonZeroU64::new(g.len) }) }
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: bufs.len() as u32,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params.buffer, offset: (i * stride) as u64, size: std::num::NonZeroU64::new(PARAM_BYTES as u64) }),
            });
            let layout = ctx.pipe(op.kernel())?.get_bind_group_layout(0);
            binds.push(dev.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("lora"), layout: &layout, entries: &entries }));
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("invalid training step: {}", cause(&e)));
        }
        Ok(Prog { sig, bytes, params, binds })
    }

    /// Submits the steps in order. Returns before they are done.
    pub fn run(&mut self, ctx: &GpuCtx, store: &GpuStore, key: usize, ops: &[Op]) -> Result<(), String> {
        if ops.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let dev = &*ctx.dev;
        let align = (dev.device.limits().min_storage_buffer_offset_alignment as usize).max(4);
        let stride = PARAM_BYTES.div_ceil(align) * align;
        let maxg = dev.caps.max_compute_workgroups_per_dimension;
        let mut bytes = vec![0u8; stride * ops.len()];
        let mut grids = Vec::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            let p = op.params();
            if p.len() * 4 > PARAM_BYTES {
                return Err(format!("the step {} has {} parameters", op.kernel(), p.len()));
            }
            for (j, v) in p.iter().enumerate() {
                bytes[i * stride + j * 4..i * stride + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            grids.push(grid(op.work(), maxg)?);
        }
        let sig = signature(ops);
        match self.progs.get_mut(&key) {
            Some(p) if same_program(&p.sig, &sig) => {
                if p.bytes != bytes {
                    // a write is ordered after the submissions already made and before the next one
                    dev.upload_bytes(&p.params, 0, &bytes)?;
                    p.bytes = bytes;
                }
            }
            _ => {
                let p = Self::build(ctx, store, ops, sig, bytes, stride)?;
                self.progs.insert(key, p);
            }
        }
        let mut waited = 0f64;
        for part in chunks(ops, MAX_COST) {
            let n = part.len() as u64;
            self.submit(ctx, key, ops, &grids, part)?;
            clock::note(|t| {
                t.dispatches += n;
                t.submits += 1;
            });
            if self.ahead.len() > MAX_QUEUED {
                let w = Instant::now();
                let first = self.ahead.pop_front();
                self.wait_for(dev, first)?;
                waited += w.elapsed().as_secs_f64();
            }
        }
        dev.check_health()?;
        let all = t0.elapsed().as_secs_f64();
        clock::note(|t| {
            t.encode += all - waited;
            t.wait += waited;
        });
        Ok(())
    }

    fn wait_for(&self, dev: &GpuDevice, ix: Option<wgpu::SubmissionIndex>) -> Result<(), String> {
        clock::note(|t| t.waits += 1);
        match dev.device.poll(wgpu::PollType::Wait { submission_index: ix, timeout: Some(RUN_TIMEOUT) }) {
            Ok(_) => Ok(()),
            Err(wgpu::PollError::Timeout) => Err(format!("the GPU did not finish within {:.0} s (hang?)", RUN_TIMEOUT.as_secs_f64())),
            Err(e) => Err(format!("waiting for the GPU failed: {e}")),
        }
    }

    fn submit(&mut self, ctx: &GpuCtx, key: usize, ops: &[Op], grids: &[[u32; 3]], part: std::ops::Range<usize>) -> Result<(), String> {
        let dev = &*ctx.dev;
        let prog = self.progs.get(&key).ok_or("the training program is gone")?;
        let level = if dev.caps.timestamp_query { clock::level() } else { 0 };
        let per_pass = if level >= 2 { 1 } else { part.len() };
        let passes = part.len().div_ceil(per_pass);
        let scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let query = (level > 0).then(|| dev.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("lora.ts"), ty: wgpu::QueryType::Timestamp, count: 2 * passes as u32 }));
        let mut names: Vec<&'static str> = Vec::with_capacity(passes);
        let mut enc = dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lora") });
        for n in 0..passes {
            let from = part.start + n * per_pass;
            let to = (from + per_pass).min(part.end);
            names.push(if level >= 2 { ops[from].kernel() } else { "" });
            let at = 2 * n as u32;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lora"),
                timestamp_writes: query.as_ref().map(|q| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(at), end_of_pass_write_index: Some(at + 1) }),
            });
            for i in from..to {
                pass.set_pipeline(ctx.pipe(ops[i].kernel())?);
                pass.set_bind_group(0, &prog.binds[i], &[]);
                pass.dispatch_workgroups(grids[i][0], grids[i][1], grids[i][2]);
            }
        }
        if let Some(q) = &query {
            let ticks = dev.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lora.ticks"), size: 16 * passes as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            enc.resolve_query_set(q, 0..2 * passes as u32, &ticks, 0);
            self.stamps.push(Stamps { ticks, names });
        }
        let cmd = enc.finish();
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("invalid training step: {}", cause(&e)));
        }
        crate::gpu::account::note_submit();
        self.ahead.push_back(dev.queue.submit(Some(cmd)));
        Ok(())
    }

    /// Sets whole buffers to zero, in order with the steps.
    pub fn clear(&mut self, ctx: &GpuCtx, store: &GpuStore, ids: &[(usize, usize)]) -> Result<(), String> {
        let dev = &*ctx.dev;
        let mut enc = dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lora.clear") });
        for &(id, _) in ids {
            enc.clear_buffer(&store.get(id).buffer, 0, None);
        }
        self.ahead.push_back(dev.queue.submit(Some(enc.finish())));
        clock::note(|t| t.submits += 1);
        dev.check_health()
    }

    /// The first floats of several buffers, one after the other, in one readback.
    pub fn read_many(&mut self, ctx: &GpuCtx, store: &GpuStore, parts: &[(usize, usize)]) -> Result<Vec<f32>, String> {
        let mut from: Vec<(&wgpu::Buffer, u64)> = Vec::with_capacity(parts.len());
        for &(id, n) in parts {
            let b = store.get(id);
            if n as u64 * 4 > b.len {
                return Err(format!("read of {n} floats from a buffer of {} bytes", b.len));
            }
            from.push((&b.buffer, n as u64 * 4));
        }
        let bytes = clock::span(|t| &mut t.wait, || self.gather(&ctx.dev, &from, RUN_TIMEOUT))?;
        clock::note(|t| {
            t.submits += 1;
            t.waits += 1;
        });
        self.settled();
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn gather(&mut self, dev: &GpuDevice, from: &[(&wgpu::Buffer, u64)], timeout: Duration) -> Result<Vec<u8>, String> {
        let total: u64 = from.iter().map(|f| f.1).sum();
        if total == 0 {
            return Ok(Vec::new());
        }
        // after a failure the buffer may still be mapped, so it only comes back on success
        let (cap, staging) = match self.staging.take() {
            Some(s) if s.0 >= total => s,
            _ => (total, dev.new_staging(total)?),
        };
        let mut enc = dev.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lora.read") });
        let mut at = 0u64;
        for (b, n) in from {
            enc.copy_buffer_to_buffer(b, 0, &staging, at, *n);
            at += n;
        }
        let bytes = dev.submit_read(enc.finish(), &staging, total, timeout, || {})?;
        self.staging = Some((cap, staging));
        Ok(bytes)
    }

    /// Reads the timers of the batch into the record.
    pub fn read_timers(&mut self, ctx: &GpuCtx) -> Result<(), String> {
        let stamps = std::mem::take(&mut self.stamps);
        if stamps.is_empty() {
            return Ok(());
        }
        let from: Vec<(&wgpu::Buffer, u64)> = stamps.iter().map(|s| (&s.ticks, 16 * s.names.len() as u64)).collect();
        let bytes = self.gather(&ctx.dev, &from, RUN_TIMEOUT)?;
        let period = ctx.dev.queue.get_timestamp_period() as f64 * 1e-9;
        let tick = |c: &[u8]| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let names = stamps.iter().flat_map(|s| s.names.iter().copied());
        for (name, pair) in names.zip(bytes.chunks_exact(16)) {
            let s = tick(&pair[8..]).saturating_sub(tick(&pair[..8])) as f64 * period;
            clock::note(|t| {
                t.gpu += s;
                if !name.is_empty() {
                    let k = t.kernels.entry(name).or_default();
                    k.0 += s;
                    k.1 += 1;
                }
            });
        }
        Ok(())
    }
}
