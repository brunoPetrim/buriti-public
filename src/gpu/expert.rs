//! The card's side of the split of a mixture of experts by expert (ROADMAP item 153, round a72): the weights of the chosen experts in video memory and, per
//! token and layer, one submission that computes the picked ones while the processor computes the others. Which experts, how many and what is done with
//! the result is decided in `native/expert_card.rs`; this file only knows buffers and kernels. It is the code measured by
//! `a71_expert_measure_one_layer`, with the experts of every layer and with errors instead of panics.
//!
//! What it relies on in wgpu 30.0.2 (read in the source of that version, not remembered):
//! - `Queue::write_buffer` copies the data at once into staging memory and the transfer runs at the next `submit`, just before its commands
//!   (`wgpu/src/api/queue.rs`): the hidden vector of this layer is in `x` before the first dispatch reads it.
//! - in a compute pass every dispatch is its own usage scope (`wgpu-core/src/command/compute.rs`, `flush_bindings`), so a buffer written by one dispatch and
//!   read by a later one gets its barrier without help.
//! - `map_async` accepts a range that starts at a multiple of 8 (`MAP_ALIGNMENT`) and has a length that is a multiple of 4, and PANICS on a buffer that is already
//!   mapped or waiting to be (`wgpu/src/api/buffer.rs`): after a failed read the staging buffer may still be waiting, so `Inner::broken` refuses every later call.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::device::{GpuBuffer, GpuDevice, Prepared};
use super::matvec::{self, upload_matrix, GpuMatrix, MvKernel};
use super::{fast, ops, pack};
use crate::native::gguf::Dtype;
use crate::native::model::expert_card::Side;

/// The longest a layer may take on the card before the split gives up: a layer takes a few milliseconds.
const LIMIT: Duration = Duration::from_secs(10);

/// How long the card works before it is timed. Without it the timing (about a tenth of a second) met a GeForce 940MX at its idle clock in one of
/// three loads and read 1.83 ms for an expert that takes 0.28 (2026-12-29): the split was refused where it gains.
const WARM_UP: Duration = Duration::from_millis(1500);

/// One matrix as it sits in the file: `rows` rows, one after the other.
pub struct Weight<'a> {
    pub dtype: Dtype,
    pub rows: usize,
    pub cols: usize,
    pub bytes: &'a [u8],
}

/// One expert to upload: gate, up, down.
pub struct Source<'a> {
    pub layer: usize,
    pub expert: usize,
    pub mats: [Weight<'a>; 3],
}

/// Everything of one expert that is bound once: its three passes (both products, the activation, the last product) and its output.
struct One {
    passes: [Prepared; 3],
    out: GpuBuffer,
    /// the buffers between the passes and the weights: they must live as long as the bindings are used
    _between: [GpuBuffer; 3],
    _mats: [GpuMatrix; 3],
}

struct Inner {
    x: GpuBuffer,
    staging: wgpu::Buffer,
    broken: bool,
}

pub struct CardExperts {
    /// between two layers the processor works and the card would lower its clock
    awake: Option<super::awake::Keeper>,
    dev: Arc<GpuDevice>,
    /// width of the hidden vector, and the most experts one submission may read back
    h: usize,
    most: usize,
    experts: HashMap<(usize, usize), One>,
    /// one layer at a time: requests that run side by side share `x` and `staging`
    inner: Mutex<Inner>,
    _act: ops::OpCall,
    /// bytes of weights and buffers created here
    pub bytes: u64,
}

fn upload(dev: &GpuDevice, w: &Weight) -> Result<GpuMatrix, String> {
    if w.rows == 0 || w.bytes.len() % w.rows != 0 {
        return Err("an expert matrix with an impossible size".into());
    }
    let row = w.bytes.len() / w.rows;
    upload_matrix(dev, w.dtype, w.rows as u64, w.cols as u64, &|s: u64, n: u64| w.bytes[s as usize * row..(s + n) as usize * row].to_vec(), None)
}

impl CardExperts {
    /// Uploads the experts and prepares their passes. `most` is the number of experts a token uses. An error (no memory, a format without a kernel) leaves nothing behind.
    pub fn new(dev: Arc<GpuDevice>, sources: &[Source], most: usize) -> Result<CardExperts, String> {
        let first = sources.first().ok_or("no expert to put on the card")?;
        let (h, ff) = (first.mats[0].cols, first.mats[0].rows);
        let mut mats: Vec<[GpuMatrix; 3]> = Vec::with_capacity(sources.len());
        for s in sources {
            let [g, u, d] = &s.mats;
            if (g.rows, g.cols, u.rows, u.cols, d.rows, d.cols) != (ff, h, ff, h, h, ff) {
                return Err(format!("expert {} of layer {} has another shape", s.expert, s.layer));
            }
            mats.push([upload(&dev, g)?, upload(&dev, u)?, upload(&dev, d)?]);
        }
        // the kernels a whole model would get on this card, chosen the same way (`GpuModel::load_layers`)
        let mut kernels = Vec::new();
        let mut lanes = Vec::new();
        for m in mats.iter().flatten() {
            if kernels.iter().any(|(d, _, _): &(Dtype, MvKernel, Arc<wgpu::ComputePipeline>)| *d == m.dtype) {
                continue;
            }
            let k = MvKernel::new(m.dtype, pack::DEFAULT_WG)?;
            let p = k.pipeline(&dev)?;
            kernels.push((m.dtype, k, p));
            if let Some(k) = MvKernel::lanes(m.dtype) {
                let k = k?;
                let p = k.pipeline(&dev)?;
                lanes.push((m.dtype, k, p));
            }
        }
        let lanes_on = std::env::var("BURITI_GPU_NO_LANES").is_err();
        fast::tune_matvec(&dev, &mats.iter().flatten().collect::<Vec<_>>(), &mut kernels, &mut lanes, lanes_on);

        let floats = |n: usize, what: &str| dev.create_storage(n as u64 * 4, what);
        let x = floats(h, "expert.x")?;
        let act = ops::act(&dev, &ops::Op::act(ops::Act::SiluMul), ff as u32)?;
        let mut experts = HashMap::new();
        let mut bytes = x.len + (most * h * 4) as u64;
        for (s, m) in sources.iter().zip(mats) {
            let (g, u, a, out) = (floats(ff, "expert.g")?, floats(ff, "expert.u")?, floats(ff, "expert.a")?, floats(h, "expert.out")?);
            let steps = |w: &GpuMatrix, i: &GpuBuffer, o: &GpuBuffer| -> Result<Prepared, String> {
                let (_, k, p) = fast::find(w, lanes_on, &kernels, &lanes).ok_or("no kernel for this format")?;
                dev.prepare(&matvec::steps(&dev, k.rows_per_group, p, &[w], i, o)?)
            };
            let both = Prepared::join(steps(&m[0], &x, &g)?, steps(&m[1], &x, &u)?);
            let passes = [both, dev.prepare(&[act.step(&[&g, &u, &a])])?, steps(&m[2], &a, &out)?];
            bytes += m.iter().map(|w| w.resident_bytes).sum::<u64>() + g.len + u.len + a.len + out.len;
            if experts.insert((s.layer, s.expert), One { passes, out, _between: [g, u, a], _mats: m }).is_some() {
                return Err(format!("expert {} of layer {} was given twice", s.expert, s.layer));
            }
        }
        let staging = dev.new_staging((most * h * 4) as u64)?;
        dev.check_health()?;
        Ok(CardExperts { awake: super::awake::Keeper::of(&dev), dev, h, most, experts, inner: Mutex::new(Inner { x, staging, broken: false }), _act: act, bytes })
    }
}

impl Side for CardExperts {
    fn warm_up(&self) {
        let Some(&(layer, expert)) = self.experts.keys().min() else { return };
        let h = vec![0.1f32; self.h];
        let t = std::time::Instant::now();
        while t.elapsed() < WARM_UP && self.run(layer, &[expert], &h, &mut || {}).is_ok() {}
    }

    fn run(&self, layer: usize, ids: &[usize], h: &[f32], meanwhile: &mut dyn FnMut()) -> Result<Vec<f32>, String> {
        if h.len() != self.h || ids.is_empty() || ids.len() > self.most {
            return Err(format!("a layer of {} experts and {} values does not fit what was prepared", ids.len(), h.len()));
        }
        let picked: Vec<&One> = ids.iter().map(|&e| self.experts.get(&(layer, e)).ok_or(format!("expert {e} of layer {layer} is not on the card"))).collect::<Result<_, _>>()?;
        let mut inner = self.inner.lock().unwrap_or_else(|e| {
            let mut g = e.into_inner();
            g.broken = true; // a panic in the middle of a layer: the state of the staging buffer is not known
            g
        });
        if inner.broken {
            return Err("the card stopped answering earlier".into());
        }
        if let Some(k) = &self.awake {
            k.touch();
        }
        let done = (|| -> Result<Vec<u8>, String> {
            self.dev.upload_f32(&inner.x, 0, h)?;
            // both products of every expert, then the activations, then the last products: independent work side by side
            let sets: Vec<&Prepared> = (0..3).flat_map(|p| picked.iter().map(move |e| &e.passes[p])).collect();
            let mut outs: Vec<&GpuBuffer> = picked.iter().map(|e| &e.out).collect();
            if crate::native::model::expert_card::plant(9) {
                outs.reverse();
            }
            let each = (self.h * 4) as u64;
            let cmd = self.dev.encode_sets(&sets, &outs, &inner.staging, each);
            self.dev.submit_read(cmd, &inner.staging, each * outs.len() as u64, LIMIT, meanwhile)
        })();
        match done {
            Ok(raw) => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            Err(e) => {
                inner.broken = true;
                Err(e)
            }
        }
    }
}
