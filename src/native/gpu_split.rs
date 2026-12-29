//! A model divided between the GPU and the CPU (round a68; the `-ngl` of llama.cpp in the own engine): the CPU half.
//!
//! The GPU computes the embedding and the layers `[0, G)` (`gpu::model::GpuModel::load_layers`) and gives back the hidden vectors after its last layer, for
//! one token or for a batch. The CPU takes them through the layers `[G, n)`, the output norm and the output matrix, with its own KV cache for its layers.
//!
//! The arithmetic of the CPU half is not a second implementation: it is the loop of `Model::forward_batch_core` (batches) and of `Model::forward`
//! (one token) started from the hidden vectors instead of the embedding, with the layers before `G` skipped, so it is bit for bit what the whole
//! model does in those layers (`gpu_split_tests.rs`). It is not a `Stage` (`stage.rs`) because the whole `Model` stays loaded: the layers of the GPU
//! half are only views of the mapped file (not repacked, no KV cache), and whatever else uses the loaded model on the CPU (embeddings) keeps working.
//!
//! Why the FIRST layers go to the GPU: the prompt gains the most there (batched products), every batch comes down once as `n * n_embd` floats, and the CPU
//! half ends with the logits, which every sampling, grammar and logprobs path already reads from the session.
//!
//! Switches, by environment only: `BURITI_NO_GPU_SPLIT=1` never divides (a model that does not fit computes on the CPU, as before a68);
//! `BURITI_NO_GPU_SPLIT_OVERLAP=1` makes the two halves of the prompt take turns instead of working at the same time.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use super::stage::StageIo;
use super::*;
use crate::gpu::choose::{kv_layer_bytes, scratch_bytes, LayerCosts};

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Is the division allowed at all (`BURITI_NO_GPU_SPLIT`)?
pub(crate) fn enabled() -> bool {
    !env_on("BURITI_NO_GPU_SPLIT")
}

/// Does the automatic setting (0 layers) divide a model that does not fit in the video memory? No, unless `BURITI_GPU_SPLIT_AUTO=1`. Measured on the only card
/// at hand (GeForce 940MX, i7-7500U, 2026-12-27): the prompt is read faster (Phi-4-mini 28.6 to 34.9 tokens/s with half of the layers on the card) but the answer
/// comes at half the speed (4.5 to 2.3 tokens/s; Qwen 2.5 0.5B 25 to 9). A number of layers in the settings still divides.
pub(crate) fn automatic() -> bool {
    enabled() && env_on("BURITI_GPU_SPLIT_AUTO")
}

/// Do the two halves of a long prompt work at the same time (`BURITI_NO_GPU_SPLIT_OVERLAP`)?
pub(crate) fn overlap() -> bool {
    !env_on("BURITI_NO_GPU_SPLIT_OVERLAP")
}

/// Planted bugs of the a68 tests (`BURITI_PLANT_A68_GPUSPLIT=n`, test builds only; 1 to 5 are in `gpu/choose.rs`): 6 the CPU half starts one layer too
/// late; 7 the CPU half uses the next position; 8 the output norm is applied to the hidden vectors before the CPU half; 9 every layer is repacked;
/// 10 the session keeps the KV cache of the GPU half; 11 `gpu_view` accepts dense Granite; 12 the prompt goes on after the request was cancelled;
/// 13 the batches of the prompt all start at the first position.
pub(crate) fn plant(_n: u32) -> bool {
    #[cfg(test)]
    let on = std::env::var("BURITI_PLANT_A68_GPUSPLIT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(_n);
    #[cfg(not(test))]
    let on = false;
    on
}

impl Model {
    /// Can this model be divided? It needs the GPU path (`gpu_view`) and, on the CPU, the ordinary loop of this file: every dense model of that loop (Llama,
    /// Qwen2, Qwen3, Mistral, Phi-3, Gemma 3...) and the mixture-of-experts models that the GPU accepts (OLMoE, Granite-MoE, Qwen3-MoE), which need nothing
    /// more. Gemma 3 is fine: its KV cache is kept for every position in both halves, and the sliding window only limits where the attention starts.
    pub(crate) fn split_support(&self) -> Result<(), String> {
        self.gpu_view().map(|_| ())?;
        if self.sc2.is_some() {
            return Err("StarCoder2 has its own forward pass: it runs whole on the GPU or whole on the CPU".into());
        }
        if self.loop_plan().1 != 1 || self.layers.len() != self.cfg.n_layer || self.layers.iter().any(|l| l.wq.rows == 0) {
            return Err("this model does not keep its layers in one plain list: it runs whole on the GPU or whole on the CPU".into());
        }
        if self.cfg.n_layer < 2 {
            return Err("a model with one layer cannot be divided".into());
        }
        Ok(())
    }

    /// What each layer takes on the GPU, for `gpu::choose::choose_split`; `t_cap` = the prefill batch of the GPU.
    pub(crate) fn layer_costs(&self, ctx: usize, t_cap: usize) -> LayerCosts {
        let c = &self.cfg;
        let b = |t: &Tensor| (t.rows * t.row_bytes) as u64;
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let experts: u64 = l.moe.iter().flat_map(|m| m.experts.iter()).map(|e| b(&e.gate) + b(&e.up) + b(&e.down)).sum();
                [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].into_iter().map(b).sum::<u64>() + experts
            })
            .collect();
        LayerCosts { layers, embedding: b(&self.embd), kv_per_layer: kv_layer_bytes(c.n_kv * c.head_dim, ctx), scratch: scratch_bytes(t_cap, ctx, c.n_head, c.head_dim, c.n_embd, c.n_ff) }
    }

    /// `Model::load` for a model whose layers `[0, from)` compute on the GPU: only the layers from `from` on are repacked.
    pub(crate) fn load_tail(path: &Path, from: usize) -> Result<Model, String> {
        Self::load_tail_with(path, from, crate::native::repack::enabled())
    }

    pub(super) fn load_tail_with(path: &Path, from: usize, repack: bool) -> Result<Model, String> {
        let g = if path.is_dir() { crate::hfmodel::open_dir(path)? } else { Gguf::open(path)? };
        Self::from_gguf_parts(g, repack, None, if plant(9) { 0 } else { from })
    }

    /// The layers `[from, n)`, the output norm and (with `want_logits`) the output matrix over the hidden vectors of the positions `start ..`
    /// (`n_embd` values each), in batches of `batch` tokens. Writes the KV cache of those layers and leaves the logits of the LAST position in
    /// `s.logits`. `s.tokens` is not touched. An error means that nothing was written.
    pub(crate) fn forward_tail(&self, s: &mut Session, from: usize, hidden: &[f32], start: usize, want_logits: bool, batch: usize) -> Result<(), String> {
        let ne = self.cfg.n_embd;
        if from == 0 || from >= self.layers.len() {
            return Err(format!("the CPU half cannot start at layer {from} of {}", self.layers.len()));
        }
        if hidden.is_empty() || hidden.len() % ne != 0 {
            return Err(format!("{} hidden values are not a whole number of vectors of {ne}", hidden.len()));
        }
        let n = hidden.len() / ne;
        if start + n > s.ctx {
            return Err(format!("positions {start}..{} do not fit in a context of {}", start + n, s.ctx));
        }
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err("the GPU gave back a value that is not finite".into());
        }
        if (from..self.layers.len()).any(|li| s.k[li].is_empty() && s.kq[li].is_empty() && s.k4[li].is_empty()) {
            return Err("the session has no KV cache for the layers of the CPU half".into());
        }
        let start = if plant(7) && start + n < s.ctx { start + 1 } else { start };
        let lo = if plant(6) { from + 1 } else { from };
        let batch = batch.max(1);
        let zeros = vec![0u32; batch.min(n)]; // the token ids are not read: the input is the hidden vectors
        for (k, part) in hidden.chunks(batch * ne).enumerate() {
            let (m, at) = (part.len() / ne, start + k * batch);
            let want = want_logits && at + m == start + n;
            let mut input = part.to_vec();
            if plant(8) {
                input.chunks_mut(ne).for_each(|r| rmsnorm_inplace(r, &self.out_norm, self.cfg.eps));
            }
            s.stage_io = Some(StageIo { input, output: Vec::new(), first: false, last: true, lo, hi: usize::MAX });
            if m == 1 {
                self.forward(s, 0, at, want); // the one-token path: the same numbers, less overhead per answer token
            } else {
                self.forward_batch_core(s, &zeros[..m], &[], at, want, None);
            }
            s.stage_io = None;
        }
        Ok(())
    }

    /// The CPU's own version of the GPU half (layers `[0, hi)`): the reference of the tests. `s` is a session of the whole model.
    #[cfg(test)]
    pub(crate) fn forward_head_cpu(&self, s: &mut Session, hi: usize, tokens: &[u32], start: usize) -> Vec<f32> {
        s.stage_io = Some(StageIo { input: Vec::new(), output: Vec::new(), first: true, last: false, lo: 0, hi });
        self.forward_batch_core(s, tokens, &[], start, false, None);
        s.stage_io.take().expect("the state of the call").output
    }
}

impl Session {
    /// Gives back the KV cache of the layers `[0, from)`, which live on the GPU.
    pub(crate) fn drop_kv_below(&mut self, from: usize) {
        if plant(10) {
            return;
        }
        for li in 0..from {
            for c in [&mut self.k, &mut self.v] {
                if let Some(c) = c.get_mut(li) {
                    *c = Vec::new();
                }
            }
            for c in [&mut self.kq, &mut self.vq] {
                if let Some(c) = c.get_mut(li) {
                    *c = Vec::new();
                }
            }
            for c in [&mut self.k4, &mut self.v4] {
                if let Some(c) = c.get_mut(li) {
                    *c = Vec::new();
                }
            }
        }
    }
}

/// The two halves over `tokens[from..]` (the index is the position), in batches of `cap` tokens. `head(batch, position)` is the GPU half and gives the hidden
/// vectors; `tail(batch, position, hidden, last)` is the CPU half, and the caller counts a batch as done only when it returns. With `overlap` the GPU works on
/// the next batch in its own thread while the CPU finishes the current one: the GPU cache is addressed by position, so rows written ahead of the CPU
/// half are harmless when the request stops (the next request writes them again). Returns `false` when `cancelled` said stop between two batches.
pub(crate) fn prefill_divided(tokens: &[u32], from: usize, cap: usize, overlap: bool, cancelled: &dyn Fn() -> bool, head: &(dyn Fn(&[u32], usize) -> Result<Vec<f32>, String> + Sync), tail: &mut dyn FnMut(&[u32], usize, Vec<f32>, bool) -> Result<(), String>) -> Result<bool, String> {
    let n = tokens.len();
    let cap = cap.max(1);
    let stop = || cancelled() && !plant(12);
    let at = |i: usize| if plant(13) { from } else { i };
    if !overlap || n.saturating_sub(from) <= cap {
        let mut i = from;
        while i < n {
            if stop() {
                return Ok(false);
            }
            let end = (i + cap).min(n);
            let h = head(&tokens[i..end], at(i))?;
            tail(&tokens[i..end], i, h, end == n)?;
            i = end;
        }
        return Ok(true);
    }
    std::thread::scope(|sc| {
        // one finished batch may wait: the GPU is at most two batches ahead. The receiver is dropped when this closure returns, which ends the thread
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<f32>, String>>(1);
        std::thread::Builder::new()
            .name("buriti-gpu-half".into())
            .spawn_scoped(sc, move || {
                let mut i = from;
                while i < n {
                    let end = (i + cap).min(n);
                    let r = head(&tokens[i..end], if plant(13) { from } else { i });
                    let failed = r.is_err();
                    if tx.send(r).is_err() || failed {
                        return;
                    }
                    i = end;
                }
            })
            .map_err(|e| format!("the thread of the GPU half did not start: {e}"))?;
        let mut i = from;
        while i < n {
            if stop() {
                return Ok(false);
            }
            let end = (i + cap).min(n);
            let h = rx.recv().map_err(|_| "the GPU half stopped".to_string())??;
            tail(&tokens[i..end], i, h, end == n)?;
            i = end;
        }
        Ok(true)
    })
}
