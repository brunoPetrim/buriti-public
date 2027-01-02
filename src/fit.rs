//! "Fits on this machine" per model and per context size (D132).
//!
//! `fit()` is a PURE function: the size of the weights, the layout of the attention cache (read from the GGUF header of an installed
//! file, or from the small table in `fit_data.rs` for a catalog entry that is not downloaded yet), the engine, the processor and the
//! measured machine go in; a verdict, the numbers behind it and the reason in words (a coded message the UI translates) come out.
//!
//! What it models, and what it does not:
//! - Memory for the weights is the size of the file (the own engine maps the file and, with the repack of D48/D52, copies the tensors it
//!   repacks; the pages of the file that were repacked are not read again, so the operating system can drop them: the file size is the
//!   figure that held in the calibration of D132, see `OWN_BASE_MB`). A model file larger than half of the RAM is not repacked (D90).
//! - The attention (KV) cache is f16 in both engines. The own engine allocates the whole context for every layer; llama.cpp keeps only a
//!   window (plus a batch) in the sliding-window layers of Gemma (`kv_bytes`).
//! - Mixture-of-experts: the file is mapped and must be readable at the first run; speed depends on the active experts and is NOT
//!   estimated. A file larger than the usable memory is reported as "does not fit" with a hint that it may still start, very slowly.
//! - A GPU is used when the processor setting and the adapter allow it (same rule as `gpu::choose`); the own engine refuses
//!   mixture-of-experts, Qwen3-VL and Gemma 2 on the GPU and computes them on the CPU, which the hints say.
//! - `Unknown` is returned, never a guess: the layout of the cache is not known (a catalog entry without data), the attention is MLA
//!   (a different cache, not estimated) or the RAM could not be read.
//!
//! Every number is an ESTIMATE with a stated margin; `Fits` means "with room", `Tight` "should run, little room", `NoFit` "needs more
//! than this computer can give it".

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::SystemTime,
};

use serde_json::{json, Value};

use crate::errcode::coded_owned;

const MIB: f64 = 1_048_576.0;

/// `Fits` while the needed memory is at most this fraction of what is available (after the system margin and what other parts reserved).
pub const FITS_RATIO: f64 = 0.75;
/// Own engine, CPU: process, tokenizer tables, logits, working buffers, besides the weights (the file size) and the KV cache (MiB).
/// Calibrated in D132 with 4 models at 2 or 3 context sizes (9 runs): the KV cache matched to the MiB; the weights took 70% to 84% of the
/// file (the embedding table stays mapped, only touched pages count); 80 MiB is the smallest value that never predicted less than the
/// working set after the first generation, nor less than the committed private memory, in any of the 9 runs.
pub const OWN_BASE_MB: f64 = 80.0;
/// llama.cpp, CPU: the server process, its compute buffers (MiB). D117 measured 58 MB above weights plus KV for a 0.5B model at 2048;
/// the rest is margin for larger vocabularies and compute buffers, not a fit.
pub const LLAMA_BASE_MB: f64 = 160.0;
/// Margin of the own GPU path (activations, prefill batch, attention scratch): the same 100 MiB as `gpu::choose::need_bytes`.
pub const OWN_GPU_BASE_MB: f64 = 100.0;
/// llama.cpp on a GPU: compute buffers in video memory (estimate).
pub const LLAMA_GPU_BASE_MB: f64 = 300.0;
/// Sliding-window layers in llama.cpp keep the window plus a micro-batch.
const SWA_BATCH: u64 = 512;
/// Context sizes tried when looking for one that fits.
const CTX_STEPS: [u32; 16] = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072];

// ------------------------------------------------------------------------------------------------ types

/// Layout of the attention cache of a model: what one token costs in each kind of layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arch {
    pub name: String,
    pub layers: u32,
    /// K plus V elements one token takes in the layers with full attention, summed over those layers
    pub kv_full: u64,
    /// the same for sliding-window layers (Gemma)
    pub kv_local: u64,
    /// size of the sliding window (0 = none)
    pub window: u32,
    /// longest context the model was trained for
    pub ctx_train: u32,
    pub moe: bool,
    /// bytes of recurrent state one sequence keeps whatever the context (Gated DeltaNet of Qwen3.5, Qwen3.5 MoE and Qwen3-Next, D167); 0 for the others
    pub state_bytes: u64,
    /// Encoder-only models of the own engine (`bert`, `gemma-embedding`): f32 elements of the working buffers one input token takes in
    /// the whole forward pass (they keep no KV cache). 0 for every other model.
    pub act_per_token: u64,
    /// attention head dimension (K length; 0 = unknown): decides whether an 8-bit KV cache is possible (`kvq8::eligible_arch`)
    pub head_dim: u32,
    /// the plan assumes the 8-bit KV cache (`kv_type = "q8_0"`) of the own engine on the processor; set only by `with_kv_type`
    pub kv_q8: bool,
    /// the same for the 4-bit cache (`kv_type = "q4_0"`, experimental); at most one of the two is set
    pub kv_q4: bool,
    /// MLA (DeepSeek-V2, own engine): elements of the compressed cache one token takes, summed over the layers (K only: latent + rope key);
    /// 0 = not MLA. `kv_full` then holds what llama.cpp keeps (the expanded per-head K and V of the older GGUF files).
    pub mla_latent: u64,
    /// why the cache cannot be estimated (`mla`), if so
    pub unsupported: Option<&'static str>,
    /// `header` (read from the file) or `table` (published layout of a model that is not downloaded)
    pub source: &'static str,
    /// Bytes the own engine adds in RAM when it repacks the IQ tensors of this file into the interleaved layout of `native/repack_iq.rs`
    /// (the growth over the file bytes; 0 = no IQ tensor that can be repacked, or a catalog entry that is not downloaded). Counted in the
    /// weights only when the memory rule of the layout allows it on this machine (`iq_extra_mb`).
    pub iq_extra_bytes: u64,
}

impl Arch {
    /// Dense layout: every layer has `kv_heads` heads of `head_dim` for K and for V.
    pub fn dense(name: &str, layers: u32, kv_heads: u32, head_dim: u32, ctx_train: u32) -> Arch {
        Arch { name: name.into(), layers, kv_full: layers as u64 * kv_heads as u64 * head_dim as u64 * 2, kv_local: 0, window: 0, ctx_train, moe: false, state_bytes: 0, act_per_token: 0, head_dim, kv_q8: false, kv_q4: false, mla_latent: 0, unsupported: None, source: "table", iq_extra_bytes: 0 }
    }

    /// `local_layers` of the `layers` use a sliding window of `window` tokens.
    pub fn with_swa(mut self, local_layers: u32, window: u32) -> Arch {
        let per_layer = self.kv_full / self.layers.max(1) as u64;
        let local = local_layers.min(self.layers);
        self.kv_full = per_layer * (self.layers - local) as u64;
        self.kv_local = per_layer * local as u64;
        self.window = window;
        self
    }

    pub fn moe(mut self) -> Arch {
        self.moe = true;
        self
    }

    /// Bytes of KV cache one token takes when every layer keeps the whole context (the own engine): f16, or 8-bit or 4-bit
    /// blocks when `kv_q8` or `kv_q4` (see `with_kv_type`).
    pub fn kv_bytes_per_token_full(&self) -> u64 {
        self.kv_kind().plan_bytes(self.own_kv_elements() * 2)
    }

    /// How the plan stores the cache.
    pub fn kv_kind(&self) -> crate::native::kvq4::KvKind {
        use crate::native::kvq4::KvKind;
        if self.kv_q4 {
            KvKind::Q4 { rot: false } // the rotation does not change the size
        } else if self.kv_q8 {
            KvKind::Q8
        } else {
            KvKind::F16
        }
    }

    /// Cache elements one token takes in the own engine: the compressed latent of an MLA model, else K plus V of every layer.
    pub fn own_kv_elements(&self) -> u64 {
        if self.mla_latent > 0 {
            self.mla_latent
        } else {
            self.kv_full + self.kv_local
        }
    }

    /// The plan for the `kv_type` setting (D198): `kv_q8` is true only for `"q8_0"` (`kv_q4` for `"q4_0"`) AND when the own engine can really use it for
    /// this model (`kvq8::eligible_arch`: head dimension a multiple of 32 within the scratch, not Qwen3.5/Next, not gpt-oss; an
    /// encoder has no cache). Anything else stays f16. Only the own engine on the processor uses it: `kv_bytes` and the callers
    /// apply it to that case alone.
    pub fn with_kv_type(mut self, kv_type: &str) -> Arch {
        use crate::native::kvq4::KvKind;
        let can = self.act_per_token == 0 && self.unsupported.is_none() && crate::native::kvq8::eligible_arch(&self.name, self.head_dim as u64);
        let kind = if can { KvKind::parse(kv_type) } else { KvKind::F16 };
        self.kv_q8 = kind == KvKind::Q8;
        self.kv_q4 = matches!(kind, KvKind::Q4 { .. });
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    Native,
    /// llama.cpp with this many layers offloaded to the GPU (0 = CPU)
    Llama { gpu_layers: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Processor {
    Auto,
    Cpu,
    Gpu,
}

impl Processor {
    pub fn parse(s: &str) -> Processor {
        match s {
            "cpu" => Processor::Cpu,
            "gpu" => Processor::Gpu,
            _ => Processor::Auto,
        }
    }
}

/// The adapter the settings select (`gpu_device`), with its video memory when known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuPick {
    pub name: String,
    pub vram_mb: Option<u64>,
    pub discrete: bool,
    pub software: bool,
}

#[derive(Clone, Debug)]
pub struct Machine {
    pub ram_total_mb: u64,
    /// RAM available now, with what the running engine would give back already added (the caller does that)
    pub ram_available_mb: Option<u64>,
    pub gpu: Option<GpuPick>,
    /// RAM other parts of Buriti will take: the autocomplete model, the LoRA adapters, extra simultaneous requests
    pub reserved_mb: u64,
}

#[derive(Clone, Debug)]
pub struct ModelSpec {
    /// the file, or the sum of the parts of a split model
    pub weights_bytes: u64,
    /// the image or audio companion (`.mmproj.gguf`), 0 if none
    pub companion_bytes: u64,
    pub arch: Option<Arch>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Fits,
    Tight,
    NoFit,
    Unknown,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Fits => "fits",
            Verdict::Tight => "tight",
            Verdict::NoFit => "no_fit",
            Verdict::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FitResult {
    pub verdict: Verdict,
    pub weights_mb: u64,
    pub kv_mb: u64,
    pub overhead_mb: u64,
    pub needed_mb: u64,
    pub available_mb: u64,
    /// where the numbers apply: `ram` or `vram`
    pub memory: &'static str,
    /// the reason in words: a coded message (`err_fit_*`), translated by the UI
    pub reason: String,
    /// extra remarks (coded messages): a context that would fit, the model's own limits, estimates from a table
    pub hints: Vec<String>,
}

impl FitResult {
    pub fn to_json(&self) -> Value {
        json!({ "verdict": self.verdict.name(), "weights_mb": self.weights_mb, "kv_mb": self.kv_mb, "overhead_mb": self.overhead_mb,
            "needed_mb": self.needed_mb, "available_mb": self.available_mb, "memory": self.memory, "reason": self.reason, "hints": self.hints })
    }
}

// ------------------------------------------------------------------------------------------------ formulas

/// "1.2 GB" or "340 MB".
pub fn fmt_mb(mb: f64) -> String {
    if mb >= 1000.0 {
        format!("{:.1} GB", mb / 1024.0)
    } else {
        format!("{:.0} MB", mb.max(0.0))
    }
}

/// Memory kept free for the operating system and the other programs: the larger of 15% and the smaller of 2 GiB and 40% of the RAM.
/// From 5.1 GB of RAM up this is the `max(2 GiB, 15%)` of the plans (`embeddings::plan`, `fim_plan`, `slots_plan`); below that the margin
/// shrinks so that a 4 GB computer can still be offered a small model.
pub fn system_margin_mb(total_mb: f64) -> f64 {
    (total_mb * 0.15).max((total_mb * 0.4).min(2048.0))
}

/// RAM this model may use: the total minus the margin, capped by what is free now (minus 512 MiB of room), minus what other parts reserve.
pub fn usable_ram_mb(m: &Machine) -> f64 {
    let total = m.ram_total_mb as f64;
    let mut usable = total - system_margin_mb(total);
    if let Some(a) = m.ram_available_mb {
        usable = usable.min(a as f64 - 512.0);
    }
    (usable - m.reserved_mb as f64).max(0.0)
}

/// MiB of f16 KV cache for `ctx` tokens. The own engine keeps the whole context in every layer; llama.cpp keeps only the window (plus a
/// batch) in the sliding-window layers of Gemma, so a Gemma model costs less there.
pub fn kv_bytes(a: &Arch, ctx: u32, engine: EngineKind) -> u64 {
    let ctx = ctx as u64;
    match engine {
        // an encoder of the own engine has no cache: the working buffers of one pass over `ctx` tokens (f32), nothing else grows
        EngineKind::Native if a.act_per_token > 0 => a.act_per_token * ctx * 4,
        // the own engine keeps the live state and one checkpoint of it per session (D167), llama.cpp one copy
        // (8-bit or 4-bit blocks when `a.kv_q8` or `a.kv_q4`, see `with_kv_type`; the recurrent state stays f32)
        // Gemma 4 keeps only the window (plus one chunk) in the sliding layers (D245 draft); f16 only
        EngineKind::Native if a.name == "gemma4" && a.window > 0 => (a.kv_full * ctx + a.kv_local * ctx.min(a.window as u64 + crate::native::model::gemma4::RING_CHUNK as u64)) * 2,
        // Liquid LFM2/LFM3 with a sliding window (A24): the same buffer in the sliding layers, plus the recurrent state (live and one checkpoint); f16 only
        EngineKind::Native if a.name.starts_with("lfm") && a.window > 0 && a.kv_local > 0 => (a.kv_full * ctx + a.kv_local * if plant_lfmfit() == 5 { ctx } else { ctx.min(a.window as u64 + crate::native::model::gemma4::RING_CHUNK as u64) }) * 2 + a.state_bytes * 2,
        EngineKind::Native => a.kv_kind().plan_bytes(a.own_kv_elements() * ctx * 2) + a.state_bytes * 2,
        EngineKind::Llama { .. } => {
            let local_ctx = if a.window > 0 && (a.name.starts_with("gemma") || a.name.starts_with("lfm")) { ctx.min(a.window as u64 + SWA_BATCH) } else { ctx };
            a.kv_full * ctx * 2 + a.kv_local * local_ctx * 2 + a.state_bytes
        }
    }
}

/// Does the own engine put this model on the GPU for this setting and adapter? Same rule as `gpu::choose::choose` (a unit test compares
/// them). `need_mb` is weights + KV + margin in video memory.
fn native_on_gpu(proc_: Processor, gpu: &GpuPick, need_mb: f64) -> bool {
    if proc_ == Processor::Cpu || gpu.software {
        return false;
    }
    let mem = gpu.vram_mb.map(|v| v as f64);
    if proc_ == Processor::Auto {
        let Some(m) = mem else { return false };
        gpu.discrete && need_mb <= m * crate::gpu::choose::AUTO_MEMORY_FRACTION
    } else {
        mem.is_none_or(|m| need_mb <= m)
    }
}

/// Would the own engine put the first layers of this model on the GPU and the others on the CPU (a68)? The rule is the one of `gpu::choose::choose_split` in
/// automatic mode; the size of a layer is an average here, because the catalog does not know the tensors, so near the limit the engine may decide otherwise.
fn own_gpu_divides(a: &Arch, weights_bytes: u64, ctx: u32, vram_mb: u64) -> bool {
    use crate::gpu::choose::{min_split_layers, LayerCosts, AUTO_MEMORY_FRACTION};
    let n = a.layers as usize;
    if n < 2 || a.name == "starcoder2" || !crate::native::model::gpu_split::automatic() {
        return false;
    }
    let average = weights_bytes / (n as u64 + 1); // the embedding counts as one more layer
    let costs = LayerCosts { layers: vec![average; n], embedding: average, kv_per_layer: (a.kv_full + a.kv_local) / n as u64 * ctx as u64 * 2, scratch: 100 * 1024 * 1024 };
    costs.layers_that_fit((vram_mb as f64 * AUTO_MEMORY_FRACTION * MIB) as u64) >= min_split_layers(n)
}

/// Models the own GPU path refuses (`Model::gpu_view`): mixture-of-experts, Granite without experts, Qwen3-VL (and GLM-OCR, which has the same 3D rotary
/// positions), Gemma 2, the recurrent Qwen3.5 family, and the encoders (they have no GPU path at all).
fn own_gpu_refuses(a: &Arch) -> bool {
    (a.moe && !matches!(a.name.as_str(), "olmoe" | "granitemoe" | "qwen3moe")) || a.act_per_token > 0 || a.state_bytes > 0 || matches!(a.name.as_str(), "gemma2" | "gemma4" | "granite" | "qwen3vl" | "glm4" | "deepseek41" | "qwen35" | "qwen35moe" | "qwen3next" | "lfm2" | "lfm2moe" | "lfm3" | "spark2_5" | "k2-horizon" | "hrm_text" | "maple" | "quark")
}

fn classify(needed: f64, available: f64) -> Verdict {
    if needed <= available * FITS_RATIO {
        Verdict::Fits
    } else if needed <= available {
        Verdict::Tight
    } else {
        Verdict::NoFit
    }
}

fn unknown(reason: String) -> FitResult {
    FitResult { verdict: Verdict::Unknown, weights_mb: 0, kv_mb: 0, overhead_mb: 0, needed_mb: 0, available_mb: 0, memory: "ram", reason, hints: vec![] }
}

fn c(code: &str, args: &[String], en: String) -> String {
    coded_owned(code, args.to_vec(), en)
}

/// The verdict for `ctx` tokens of context. Hints include a context that would fit when this one does not.
pub fn fit(model: &ModelSpec, ctx: u32, m: &Machine, engine: EngineKind, proc_: Processor) -> FitResult {
    let mut r = evaluate(model, ctx, m, engine, proc_);
    if matches!(r.verdict, Verdict::Tight | Verdict::NoFit) {
        // the same context with the 8-bit cache comes first: it keeps the length of the conversation
        if let Some(q) = with_q8_cache(model, ctx, m, engine, proc_, &r) {
            let (n, a) = (fmt_mb(q.needed_mb as f64), fmt_mb(q.available_mb as f64));
            r.hints.push(c("err_fit_hint_kv_q8", &[n.clone(), a.clone()], format!("With the 8-bit conversation memory (Settings, KV cache type, q8_0) it would need about {n} of the {a}, with the same context. The answers become slightly approximate.")));
        }
        if let Some(a) = &model.arch {
            let limit = if engine == EngineKind::Native { a.ctx_train.max(256) } else { u32::MAX };
            let tries = |want: &[Verdict]| CTX_STEPS.iter().rev().copied().find(|&c| c < ctx && c <= limit && want.contains(&evaluate(model, c, m, engine, proc_).verdict));
            let found = tries(&[Verdict::Fits]).or_else(|| if r.verdict == Verdict::NoFit { tries(&[Verdict::Tight]) } else { None });
            if let Some(n) = found {
                let n = n.to_string();
                r.hints.push(c("err_fit_hint_ctx", std::slice::from_ref(&n), format!("With a context of {n} tokens it would fit.")));
            }
        }
    }
    r
}

/// Test-only defects of `with_q8_cache` (listed there).
fn plant_kvhint() -> u8 {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A61_KVHINT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    }
    #[cfg(not(test))]
    0
}

/// The verdict with the 8-bit cache of the own engine, when that is worth proposing: the model keeps an f16 cache today, can use the
/// 8-bit one, computes on the processor, and its verdict gets BETTER (a smaller number that changes nothing is not a proposal).
/// Planted bugs (`BURITI_PLANT_A61_KVHINT`): 1 proposed even when the verdict stays, 2 proposed for llama.cpp, 3 proposed when it is on already.
pub fn with_q8_cache(model: &ModelSpec, ctx: u32, m: &Machine, engine: EngineKind, proc_: Processor, now: &FitResult) -> Option<FitResult> {
    let arch = model.arch.as_ref()?;
    if (engine != EngineKind::Native && plant_kvhint() != 2) || now.memory != "ram" || ((arch.kv_q8 || arch.kv_q4) && plant_kvhint() != 3) {
        return None;
    }
    let small = model.clone().with_kv_type("q8_0");
    if !small.arch.as_ref().is_some_and(|a| a.kv_q8) {
        return None;
    }
    let r = evaluate(&small, ctx, m, engine, proc_);
    let rank = |v: Verdict| match v {
        Verdict::Fits => 2,
        Verdict::Tight => 1,
        _ => 0,
    };
    (r.memory == "ram" && (rank(r.verdict) > rank(now.verdict) || plant_kvhint() == 1 || plant_kvhint() == 2 || plant_kvhint() == 3)).then_some(r)
}

fn evaluate(model: &ModelSpec, ctx: u32, m: &Machine, engine: EngineKind, proc_: Processor) -> FitResult {
    if m.ram_total_mb == 0 {
        return unknown(c("err_fit_unknown_ram", &[], "The memory of this computer could not be read.".into()));
    }
    let Some(arch) = &model.arch else {
        return unknown(c("err_fit_unknown_arch", &[], "The memory this model needs cannot be estimated: it is not downloaded yet and its layout is not in the table.".into()));
    };
    if arch.unsupported.is_some() {
        return unknown(c("err_fit_unknown_mla", &[], "This model keeps its attention memory in a different way (MLA), which is not estimated here.".into()));
    }
    let mut hints: Vec<String> = Vec::new();
    // the own engine never goes beyond what the model was trained for (and never below 256)
    let ctx_eff = if engine == EngineKind::Native { ctx.min(arch.ctx_train.max(256)).max(256) } else { ctx.max(1) };
    if engine == EngineKind::Native && ctx > ctx_eff {
        let n = ctx_eff.to_string();
        hints.push(c("err_fit_hint_ctx_clamped", std::slice::from_ref(&n), format!("This model supports up to {n} tokens; the own engine uses that.")));
    }
    if arch.source == "table" {
        hints.push(c("err_fit_hint_table", &[], "Estimated from the published layout of this model; the exact figure is read from the file once it is downloaded.".into()));
    }
    let w_mb = (model.weights_bytes + model.companion_bytes) as f64 / MIB;
    if model.companion_bytes > 0 {
        let n = fmt_mb(model.companion_bytes as f64 / MIB);
        hints.push(c("err_fit_hint_companion", std::slice::from_ref(&n), format!("Includes the image or audio file of this model ({n}).")));
    }
    if m.reserved_mb > 0 {
        let n = fmt_mb(m.reserved_mb as f64);
        hints.push(c("err_fit_hint_reserved", std::slice::from_ref(&n), format!("{n} are kept for the autocomplete model, adapters and extra simultaneous requests you chose.")));
    }
    if arch.moe {
        hints.push(c("err_fit_hint_moe", &[], "Mixture-of-experts: the whole file must be readable the first time and only some experts work for each word. Its speed is not estimated here.".into()));
    }

    // the plan the settings ask for (8-bit cache of the own engine on the processor) and the f16 one (the GPU keeps its own f16 cache, D198)
    let kv_mb_total = kv_bytes(arch, ctx_eff, engine) as f64 / MIB;
    let kv_mb_f16 = if arch.kv_q8 || arch.kv_q4 { kv_bytes(&Arch { kv_q8: false, kv_q4: false, ..arch.clone() }, ctx_eff, engine) as f64 / MIB } else { kv_mb_total };
    let ram_usable = usable_ram_mb(m);

    // ---- where does it compute?
    let mut gpu_vram_need: Option<(f64, f64, f64)> = None; // (need, available, fraction offloaded) for the summary
    let mut on_gpu = false;
    let mut gpu_note: Option<String> = None;
    if let Some(gpu) = m.gpu.as_ref().filter(|g| !g.software) {
        match engine {
            EngineKind::Native if proc_ != Processor::Cpu => {
                let need = (crate::gpu::choose::need_bytes(model.weights_bytes, 1, (arch.kv_full + arch.kv_local).div_ceil(2) as usize, ctx_eff as usize)) as f64 / MIB;
                if own_gpu_refuses(arch) {
                    gpu_note = Some(c("err_fit_hint_gpu_unsupported", &[], "The own engine does not use the GPU for mixture-of-experts, Qwen3-VL or Gemma 2 models: it computes on the processor.".into()));
                } else if model.companion_bytes > 0 && proc_ == Processor::Auto {
                    gpu_note = Some(c("err_fit_hint_gpu_companion", &[], "A model with images or audio stays on the processor in automatic mode.".into()));
                } else if gpu.vram_mb.is_none() && proc_ == Processor::Gpu {
                    gpu_note = Some(c("err_fit_hint_vram_unknown", &[], "The video memory of this adapter is unknown, so these figures are for the processor.".into()));
                } else if proc_ == Processor::Auto && !gpu.discrete {
                    gpu_note = Some(c("err_fit_hint_gpu_integrated", &[], "The chosen GPU is an integrated one, which automatic mode does not use, so it computes on the processor. Choose GPU in Settings to try it.".into()));
                } else if proc_ == Processor::Auto && gpu.vram_mb.is_none() {
                    gpu_note = Some(c("err_fit_hint_vram_unknown_auto", &[], "The video memory of the GPU is unknown, so automatic mode computes on the processor. Choose GPU in Settings to try it.".into()));
                } else if native_on_gpu(proc_, gpu, need) {
                    on_gpu = true;
                    gpu_vram_need = Some((need, gpu.vram_mb.map_or(0.0, |v| v as f64) * crate::gpu::choose::AUTO_MEMORY_FRACTION, 1.0));
                } else if gpu.vram_mb.is_some() {
                    let n = fmt_mb(gpu.vram_mb.unwrap_or(0) as f64);
                    gpu_note = Some(if own_gpu_divides(arch, model.weights_bytes, ctx_eff, gpu.vram_mb.unwrap_or(0)) {
                        c("err_fit_hint_gpu_split", std::slice::from_ref(&n), format!("It does not fit whole in the video memory ({n}): its first layers compute on the GPU and the others on the processor. These figures are for the processor."))
                    } else {
                        c("err_fit_hint_gpu_small", std::slice::from_ref(&n), format!("It does not fit in the video memory ({n}), so it computes on the processor."))
                    });
                }
            }
            EngineKind::Llama { gpu_layers } if gpu_layers > 0 => {
                if let Some(v) = gpu.vram_mb {
                    let layers = arch.layers.max(1) as f64;
                    let frac = (gpu_layers as f64 / layers).min(1.0);
                    let need = (w_mb + kv_mb_total) * frac + LLAMA_GPU_BASE_MB;
                    on_gpu = true;
                    gpu_vram_need = Some((need, v as f64 * crate::gpu::choose::AUTO_MEMORY_FRACTION, frac));
                    if frac < 1.0 {
                        let (a, b) = (gpu_layers.to_string(), arch.layers.to_string());
                        hints.push(c("err_fit_hint_gpu_layers", &[a.clone(), b.clone()], format!("{a} of {b} layers are offloaded to the GPU; the rest stays in RAM.")));
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(n) = gpu_note {
        hints.push(n);
    }

    // ---- the numbers
    let (weights_mb, kv_mb, overhead_mb, available, memory, verdict_basis_gpu) = if on_gpu {
        let (_, avail, frac) = gpu_vram_need.unwrap_or((0.0, 0.0, 1.0));
        let (base, kv_part) = match engine {
            EngineKind::Native => (OWN_GPU_BASE_MB, kv_mb_f16),
            EngineKind::Llama { .. } => (LLAMA_GPU_BASE_MB, kv_mb_total * frac),
        };
        (w_mb * frac, kv_part, base, avail, "vram", true)
    } else {
        let base = match engine {
            EngineKind::Native => OWN_BASE_MB,
            EngineKind::Llama { .. } => LLAMA_BASE_MB,
        };
        (w_mb * own_repack_factor(engine) + iq_extra_mb(arch, engine, m, w_mb), kv_mb_total, base, ram_usable, "ram", false)
    };
    let needed = weights_mb + kv_mb + overhead_mb;
    let mut verdict = classify(needed, available);

    // on a GPU the RAM must still hold the weights while they are loaded and the part that stays on the processor (same rule as the plans)
    let mut ram_extra_note = None;
    if verdict_basis_gpu {
        let frac = gpu_vram_need.map_or(1.0, |g| g.2);
        let ram_need = match engine {
            EngineKind::Native => w_mb * 0.25 + 300.0,
            EngineKind::Llama { .. } => (w_mb + kv_mb_total) * (1.0 - frac) + LLAMA_BASE_MB,
        };
        let ram_verdict = classify(ram_need, ram_usable);
        if ram_verdict == Verdict::NoFit || (ram_verdict == Verdict::Tight && verdict == Verdict::Fits) {
            verdict = if ram_verdict == Verdict::NoFit { Verdict::NoFit } else { Verdict::Tight };
            let (a, b) = (fmt_mb(ram_need), fmt_mb(ram_usable));
            ram_extra_note = Some(c("err_fit_hint_gpu_ram", &[a.clone(), b.clone()], format!("The processor memory is the limit here: about {a} needed of {b}.")));
        }
    }
    if let Some(n) = ram_extra_note {
        hints.push(n);
    }
    if verdict == Verdict::NoFit && memory == "ram" && model.weights_bytes as f64 / MIB > ram_usable {
        hints.push(c("err_fit_hint_mmap", &[], "A file this large can still be opened by reading from the disk when memory runs short, but it will be very slow and the first answer may take minutes.".into()));
    }

    let (n, a) = (fmt_mb(needed), fmt_mb(available));
    let (code, en) = match (memory, verdict) {
        ("ram", Verdict::Fits) => ("err_fit_fits", format!("Needs about {n} of the {a} this computer can give it.")),
        ("ram", Verdict::Tight) => ("err_fit_tight", format!("Needs about {n} of the {a} this computer can give it: it should run with little room. Close other programs or lower the context.")),
        ("ram", _) => ("err_fit_nofit", format!("Needs about {n} but this computer can give it only {a}.")),
        (_, Verdict::Fits) => ("err_fit_gpu_fits", format!("Needs about {n} of the {a} of video memory it can use.")),
        (_, Verdict::Tight) => ("err_fit_gpu_tight", format!("Needs about {n} of the {a} of video memory it can use: little room.")),
        (_, _) => ("err_fit_gpu_nofit", format!("Needs about {n} but only {a} of video memory can be used.")),
    };
    let reason = c(code, &[n, a], en);
    FitResult {
        verdict,
        weights_mb: weights_mb.round() as u64,
        kv_mb: kv_mb.round() as u64,
        overhead_mb: overhead_mb.round() as u64,
        needed_mb: needed.round() as u64,
        available_mb: available.round() as u64,
        memory,
        reason,
        hints,
    }
}

// ------------------------------------------------------------------------------------------------ layout from a GGUF header

fn arr_or_scalar(v: Option<&crate::native::gguf::Value>, layers: usize) -> Option<Vec<u64>> {
    let v = v?;
    if let Some(a) = v.as_arr() {
        let out: Vec<u64> = a.iter().filter_map(|x| x.as_u64()).collect();
        return (out.len() == layers).then_some(out);
    }
    v.as_u64().map(|n| vec![n; layers])
}

/// Test-only defects of the Qwen4 layout rules (`BURITI_PLANT_FITQ4=1`: the indexer cache is not counted, `2`: the MTP layer is counted as a layer).
#[cfg(test)]
fn plant_q4fit() -> u8 {
    std::env::var("BURITI_PLANT_FITQ4").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
fn plant_q4fit() -> u8 {
    0
}

/// Test-only defects of the LFM2 layout rules (`BURITI_PLANT_A21_LFMFIT=1`: the state counts l_cache taps instead of l_cache - 1, `2`: no conv state, `3`: LFM3 conv layers are not recognised,
/// `4` (A24): the window of an LFM2 file is ignored by the memory plan, `5` (A24): the sliding layers are counted for the whole context).
#[cfg(test)]
fn plant_lfmfit() -> u8 {
    std::env::var("BURITI_PLANT_A21_LFMFIT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
fn plant_lfmfit() -> u8 {
    0
}

/// Mixture of experts: the share of the experts one token uses (`<arch>.expert_used_count / <arch>.expert_count`), None for a dense model
/// or when the header does not say (used by `fit_speed`).
pub fn moe_active_fraction(g: &crate::native::gguf::Gguf) -> Option<f64> {
    let name = g.meta.get("general.architecture")?.as_str()?.to_string();
    let n = g.meta.get(&format!("{name}.expert_count"))?.as_u64()?;
    let used = g.meta.get(&format!("{name}.expert_used_count"))?.as_u64()?;
    (n > 0 && used > 0 && used <= n).then(|| used as f64 / n as f64)
}

/// The layout from the header of an open GGUF (metadata only).
pub fn arch_from_gguf(g: &crate::native::gguf::Gguf) -> Option<Arch> {
    let name = g.meta.get("general.architecture")?.as_str()?.to_string();
    let key = |k: &str| format!("{name}.{k}");
    let get = |k: &str| g.meta.get(&key(k));
    let mut layers = get("block_count")?.as_u64()? as usize;
    // GLM-OCR: the last `nextn_predict_layers` blocks are the multi-token-prediction head; neither engine runs them or gives them a cache
    // Qwen4-35B-A3B (qwen4exp) keeps its MTP layer in the trunk file (block_count 41 = 40 + 1): the own engine does not run it either
    if name == "glm4" || (name == "qwen4exp" && plant_q4fit() != 2) {
        layers = layers.saturating_sub(get("nextn_predict_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize);
    }
    // Nanbeige4.3 (A28): the weight sets run `num_loops` times and every pass keeps its own KV cache, so the plan counts the logical layers
    if name == "nanbeige" && crate::native::model::a28_plant_loader() != 9 {
        layers = layers.saturating_mul(get("num_loops").and_then(|v| v.as_u64()).unwrap_or(1).clamp(1, 64) as usize);
    }
    if layers == 0 || layers > 1000 {
        return None;
    }
    let ctx_train = get("context_length").and_then(|v| v.as_u64()).unwrap_or(4096).min(u32::MAX as u64) as u32;
    let experts = get("expert_count").and_then(|v| v.as_u64()).unwrap_or(0);
    let mut arch = Arch { name: name.clone(), layers: layers as u32, kv_full: 0, kv_local: 0, window: 0, ctx_train, moe: experts > 0, state_bytes: 0, act_per_token: 0, head_dim: 0, kv_q8: false, kv_q4: false, mla_latent: 0, unsupported: None, source: "header", iq_extra_bytes: iq_extra_of(g) };
    if let (true, Some(rank)) = (name == "deepseek2" || name == "mistral4", get("attention.kv_lora_rank").and_then(|v| v.as_u64())) {
        // DeepSeek-V2 (own engine, `native/mla.rs`): the cache is the latent plus the rope key, K only, f16. llama.cpp keeps the expanded K and V of every
        // head with the older GGUF files (no `key_length_mla`) and the same compressed cache with the newer ones.
        let (heads, rope) = (get("attention.head_count")?.as_u64()?, get("rope.dimension_count")?.as_u64()?);
        let (klen, vlen) = (get("attention.key_length")?.as_u64()?, get("attention.value_length")?.as_u64()?);
        arch.mla_latent = layers as u64 * (rank + rope);
        arch.kv_full = if get("attention.key_length_mla").is_some() { arch.mla_latent } else { layers as u64 * heads * (klen + vlen) };
        arch.head_dim = klen.min(u32::MAX as u64) as u32;
        return Some(arch);
    }
    if name == "bailingmoe3" {
        // Ling-3.0 (own engine, `native/bailing3`): MLA layers (head_count_kv = 1) keep the latent plus the rope key; KDA layers (0) a recurrent state
        let (rank, rope, h, s, k) = (get("attention.kv_lora_rank")?.as_u64()?, get("rope.dimension_count")?.as_u64()?, get("attention.head_count")?.as_u64()?, get("kda.head_dim")?.as_u64()?, get("ssm.conv_kernel")?.as_u64()?);
        let kv = get("attention.head_count_kv")?.as_arr()?;
        let mla = kv.iter().take(layers).filter(|v| v.as_u64().unwrap_or(0) > 0).count() as u64;
        arch.mla_latent = mla * (rank + rope);
        arch.kv_full = arch.mla_latent;
        arch.state_bytes = (layers as u64 - mla).saturating_mul(h * s * s + 3 * h * s * k.saturating_sub(1)) * 4;
        arch.head_dim = s.min(u32::MAX as u64) as u32;
        return Some(arch);
    }
    if name == "deepseek41" {
        // DeepSeek-V4.1 (`native/dsv41`): per token only the compressed rows of the KV source layers (f32 latent + indexer key, one row per `ratio`
        // tokens); per layer a fixed ring of twice the sliding window (counted once here, `kv_bytes` doubles `state_bytes`)
        let (kv, idx) = (get("attention.key_length")?.as_u64()?, get("attention.indexer.key_length")?.as_u64()?);
        let ratios: Vec<u64> = get("attention.compress_ratios")?.as_arr()?.iter().filter_map(|v| v.as_u64()).collect();
        let per_token: u64 = get("attention.kv_source_layers")?.as_arr()?.iter().filter_map(|v| ratios.get(v.as_u64()? as usize)).filter(|&&r| r > 0).map(|&r| (kv + idx) * 2 / r).sum();
        arch.kv_full = per_token;
        arch.state_bytes = layers as u64 * get("attention.sliding_window")?.as_u64()? * kv * 4;
        arch.head_dim = kv.min(u32::MAX as u64) as u32;
        return Some(arch);
    }
    if get("attention.kv_lora_rank").is_some() {
        arch.unsupported = Some("mla");
        return Some(arch);
    }
    let heads = arr_or_scalar(get("attention.head_count"), layers)?;
    let kv_heads = arr_or_scalar(get("attention.head_count_kv"), layers).unwrap_or_else(|| heads.clone());
    let emb = get("embedding_length").and_then(|v| v.as_u64());
    let klen = get("attention.key_length").and_then(|v| v.as_u64());
    let vlen = get("attention.value_length").and_then(|v| v.as_u64());
    // which layers slide: Gemma 2 and 3 and gpt-oss (the same rule the own engine uses)
    let window = get("attention.sliding_window").and_then(|v| v.as_u64()).unwrap_or(0);
    let pattern = get("attention.sliding_window_pattern").and_then(|v| v.as_u64()).unwrap_or(match name.as_str() {
        "gemma3" | "gemma-embedding" => 6,
        "gemma2" | "gpt-oss" => 2,
        _ => 0,
    }) as usize;
    let slides = |i: usize| -> bool {
        if window == 0 || pattern == 0 || !(name.starts_with("gemma") || name == "gpt-oss") {
            return false;
        }
        i % pattern < pattern - 1
    };
    // Qwen3.5, Qwen3.5 MoE and Qwen3-Next (D167): Gated DeltaNet layers keep a recurrent state instead of a KV cache; every
    // `full_attention_interval`-th layer is attention (4 when the file does not say, as in the own engine: the Qwen3-Next header has no key)
    let interval = if matches!(name.as_str(), "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" | "clef") { get("full_attention_interval").and_then(|v| v.as_u64()).unwrap_or(4).max(1) as usize } else { 0 };
    // Gemma 4 (D243 draft): the layer kinds come from a bool array, the head dimension differs per kind (`key_length_swa` for the sliding ones),
    // and the last `shared_kv_layers` layers read another layer's cache and keep none
    // Liquid (A24): LFM3 lists its sliding layers in `attention.sliding_window_pattern` (bools); an LFM2 file with `attention.sliding_window` > 0 slides in every attention layer
    let lfm_pattern: Vec<bool> = if name == "lfm3" { get("attention.sliding_window_pattern").and_then(|v| v.as_arr()).map(|a| a.iter().map(|x| x.as_bool().unwrap_or(false)).collect()).unwrap_or_default() } else { Vec::new() };
    let lfm_local = |i: usize| -> bool { window > 0 && ((name == "lfm3" && lfm_pattern.get(i).copied().unwrap_or(false)) || (name.starts_with("lfm2") && plant_lfmfit() != 4)) };
    let g4 = name == "gemma4";
    // Domyn Edge (a74, llama.cpp only): the same two things as Gemma 4 here, a bool per layer and a head size of their own in the sliding layers
    let dom = name == "domynedge";
    // EmbeddingGemma 2 (a76): the same two things again, in an encoder (`native::encoder::gemma2`)
    let eg2 = name == "gemma-embedding2";
    let g4_swa: Vec<bool> = if g4 || dom || eg2 { get("attention.sliding_window_pattern").and_then(|v| v.as_arr()).map(|a| a.iter().map(|x| x.as_bool().unwrap_or(false)).collect()).unwrap_or_default() } else { Vec::new() };
    let g4_shared = if g4 { get("attention.shared_kv_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize } else { 0 };
    let mut lin_layers = 0u64;
    // Liquid LFM2 (round a21): `head_count_kv` is an array with 0 for the gated short-convolution layers; they keep no KV cache, only a state
    let mut conv_layers = 0u64;
    for i in 0..layers {
        if (name.starts_with("lfm2") || (name == "lfm3" && plant_lfmfit() != 3)) && kv_heads[i] == 0 {
            conv_layers += 1;
            continue;
        }
        if g4 && i + g4_shared >= layers && g4_shared > 0 {
            continue;
        }
        let g4_local = (g4 || dom || eg2) && g4_swa.get(i).copied().unwrap_or(false);
        if interval > 0 && (i + 1) % interval != 0 {
            lin_layers += 1;
            continue;
        }
        let h = heads[i].max(1);
        let k = if g4_local { get("attention.key_length_swa").and_then(|v| v.as_u64()).or(klen)? } else { klen.or_else(|| emb.map(|e| e / h))? };
        let v = if g4 { k } else if g4_local { get("attention.value_length_swa").and_then(|v| v.as_u64()).unwrap_or(k) } else { vlen.unwrap_or(k) };
        if arch.head_dim == 0 || (g4 && k > arch.head_dim as u64) {
            arch.head_dim = k.min(u32::MAX as u64) as u32;
        }
        // Qwen4 (qwen4exp): a QSA layer also keeps the indexer cache, a raw and a pooled key of `indexer.key_length` values per position
        let qsa = if name == "qwen4exp" && plant_q4fit() != 1 && get("attention.compress_ratios").and_then(|v| v.as_arr()).and_then(|a| a.get(i)).and_then(|x| x.as_u64()).unwrap_or(0) > 0 {
            2 * get("attention.indexer.key_length").and_then(|v| v.as_u64()).unwrap_or(0)
        } else {
            0
        };
        // Mistral 5 Nano: a layer without KV heads is a delta product (counted below); an attention layer also keeps one f32 key of the indexer per position
        let qsa = if name == "nemochonk" && kv_heads[i] > 0 { 2 * get("attention.indexer.key_length")?.as_u64()? } else { qsa };
        let el = kv_heads[i] * (k + v) + qsa;
        if slides(i) || g4_local || lfm_local(i) {
            arch.kv_local += el;
        } else {
            arch.kv_full += el;
        }
    }
    if arch.kv_local > 0 {
        arch.window = window.min(u32::MAX as u64) as u32;
    }
    if lin_layers > 0 {
        let (conv_k, s, h_k, h_v) = (get("ssm.conv_kernel")?.as_u64()?, get("ssm.state_size")?.as_u64()?, get("ssm.group_count")?.as_u64()?, get("ssm.time_step_rank")?.as_u64()?);
        let conv_dim = 2 * s * h_k + s * h_v;
        arch.state_bytes = lin_layers * (h_v * s * s + conv_dim * conv_k.saturating_sub(1)) * 4;
    }
    // Nemotron-H (own engine, `native/nemotron_h`; llama.cpp reads the same rule): a layer with neither KV heads nor a feed-forward width is a Mamba-2 layer and keeps
    // the SSM state (`d_inner * d_state`) and the convolution history (`conv_dim * (conv_kernel - 1)`), f32; the attention layers keep the KV cache counted above
    if name.starts_with("nemotron_h") {
        let ff = arr_or_scalar(get("feed_forward_length"), layers).unwrap_or_else(|| vec![0; layers]);
        let mamba = (0..layers).filter(|&i| kv_heads[i] == 0 && ff[i] == 0).count() as u64;
        let (di, ds, ng, k) = (get("ssm.inner_size")?.as_u64()?, get("ssm.state_size")?.as_u64()?, get("ssm.group_count")?.as_u64()?, get("ssm.conv_kernel")?.as_u64()?);
        arch.state_bytes = mamba * (di * ds + (di + 2 * ng * ds) * k.saturating_sub(1)) * 4;
    }
    // Mistral 5 Nano (own engine, `native/nemochonk`): per delta-product layer a state of `state_size x inner_size` and `conv_kernel - 1` rows of q, 3 k and 3 v, f32
    if name == "nemochonk" {
        let gdp = kv_heads.iter().filter(|&&k| k == 0).count() as u64;
        let (h, s, inner, k) = (get("ssm.group_count")?.as_u64()?, get("ssm.state_size")?.as_u64()?, get("ssm.inner_size")?.as_u64()?, get("ssm.conv_kernel")?.as_u64()?);
        arch.state_bytes = gdp.saturating_mul(inner * s + (4 * h * s + 3 * inner) * k.saturating_sub(1)) * 4;
    }
    // LFM2: one conv state of `n_embd * (l_cache - 1)` f32 per convolution layer (the engine's `Rec::conv`; 3 taps of 2048 channels in LFM2.5-1.2B)
    if conv_layers > 0 && plant_lfmfit() != 2 {
        let (e, l_cache) = (emb?, get("shortconv.l_cache")?.as_u64()?);
        arch.state_bytes += conv_layers * e * (if plant_lfmfit() == 1 { l_cache } else { l_cache.saturating_sub(1) }) * 4;
    }
    // EmbeddingGemma 2 (a76, `native::encoder::gemma2`): x, xn, o and the kept input embeddings of d, q and ctx of the widest heads*head_dim, k and v of the
    // widest kv_heads*head_dim, gate and up of n_ff, the per-layer slice and its gate, and the projected output row
    if eg2 {
        let (d, ff, hf) = (emb?, get("feed_forward_length")?.as_u64()?, klen?);
        let hs = get("attention.key_length_swa").and_then(|v| v.as_u64()).unwrap_or(hf);
        let hd = |i: usize| if g4_swa.get(i).copied().unwrap_or(false) { hs } else { hf };
        let qd = (0..layers).map(|i| heads[i] * hd(i)).max()?;
        let kd = (0..layers).map(|i| kv_heads[i] * hd(i)).max()?;
        let np = get("embedding_length_per_layer_input")?.as_u64()?;
        let dout = get("embedding_length_out").and_then(|v| v.as_u64()).unwrap_or(d);
        arch.act_per_token = 4 * d + 2 * qd + 2 * kd + 2 * ff + 2 * np + dout;
    }
    // encoders of the own engine (`native::encoder`): the working buffers of one forward pass, in f32, as the code allocates them
    // (bert: x, y, q, k, v, ctx, o of d plus the feed-forward h; gemma-embedding: x, xn, o, out of d, q and ctx of heads*head_dim, k and v of
    // kv_heads*head_dim, gate and up of n_ff). The attention scores are one row per head and are not counted.
    if matches!(name.as_str(), "bert" | "gemma-embedding") {
        let d = emb?;
        let ff = get("feed_forward_length")?.as_u64()?;
        arch.act_per_token = if name == "bert" {
            7 * d + ff
        } else {
            let (nh, nkv, hd) = (heads[0], kv_heads[0], klen?);
            4 * d + 2 * nh * hd + 2 * nkv * hd + 2 * ff
        };
    }
    Some(arch)
}

type ArchCache = Mutex<HashMap<PathBuf, (u64, Option<SystemTime>, Option<Arc<Arch>>)>>;

/// The layout of an installed file, read once per file (and again if its size or time changes).
pub fn arch_of_file(path: &Path) -> Option<Arc<Arch>> {
    static CACHE: OnceLock<ArchCache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let md = std::fs::metadata(path).ok()?;
    let stamp = (md.len(), md.modified().ok());
    if let Some((len, mt, a)) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(path) {
        if (*len, *mt) == stamp {
            return a.clone();
        }
    }
    let opened = if path.is_dir() { crate::hfmodel::folder::meta_only(path) } else { crate::native::gguf::Gguf::open_header(path) }; // MLX/HF folders: metadata only (a split model: its first shard, no other file is opened)
    let arch = opened.ok().and_then(|g| arch_from_gguf(&g)).map(Arc::new);
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_path_buf(), (stamp.0, stamp.1, arch.clone()));
    arch
}

/// ARM64 only: the own engine copies the Q4_K and Q6_K tensors into the interleaved layout of `native/neon_repack.rs`, which is 5.6% (Q4_K) and
/// 1.0% (Q6_K) larger than the file bytes, and the file-backed pages it replaces are not counted as freed on every system. A Q4_K_M file is mostly
/// Q4_K, so the weights are counted 4.5% larger (an ESTIMATE from those two ratios, not measured on a device). 1.0 on x86-64 (the x86 repack keeps the
/// size of the calibration, D132), with `BURITI_NO_REPACK`, and for llama.cpp. The Q8_0/Q4_0/Q5_0 layouts of the same file are exactly the file size.
fn own_repack_factor(engine: EngineKind) -> f64 {
    if cfg!(target_arch = "aarch64") && matches!(engine, EngineKind::Native) && std::env::var_os("BURITI_NO_REPACK").is_none() {
        1.045
    } else {
        1.0
    }
}

/// x86-64 only: the own engine repacks the IQ tensors into the interleaved layout of `native/repack_iq.rs` when the free RAM holds the model, the
/// extra memory and a margin (`repack_iq::rule_allows`), and the repacked copy is 3% to 24% larger than the file bytes in the default form (up to 30% in the opt-in forms of round a77,
/// `BURITI_IQ_LANES=64` / `BURITI_IQ_UACT=1`). The plan counts that growth
/// in the weights under the same rule, with the RAM the machine has available now; where the rule refuses (a small computer) the plain layout is
/// used and nothing is added. Never for llama.cpp, never when the switch `BURITI_NO_REPACK_IQ` or `BURITI_NO_REPACK` is set or the CPU cannot run it.
fn iq_extra_mb(arch: &Arch, engine: EngineKind, m: &Machine, w_mb: f64) -> f64 {
    // planted defect 9: the growth is never counted
    if arch.iq_extra_bytes == 0 || !matches!(engine, EngineKind::Native) || std::env::var_os("BURITI_NO_REPACK").is_some() || crate::native::repack_iq::plant_a38(9) || !crate::native::repack_iq::can_run() {
        return 0.0;
    }
    let free = m.ram_available_mb.unwrap_or(m.ram_total_mb) * 1_048_576;
    let (total, model) = (m.ram_total_mb * 1_048_576, (w_mb * MIB) as u64);
    if crate::native::repack_iq::rule_allows(free, total, model, arch.iq_extra_bytes) {
        arch.iq_extra_bytes as f64 / MIB
    } else {
        0.0
    }
}

/// The growth of the IQ tensors of an opened GGUF header when they are repacked (see `Arch::iq_extra_bytes`): the layer weights (`blk.*`) whose
/// rows are a multiple of 8 and columns a multiple of 256; the experts of a 3D tensor count once per expert.
fn iq_extra_of(g: &crate::native::gguf::Gguf) -> u64 {
    g.tensors
        .iter()
        .filter(|(n, _)| n.starts_with("blk.") && n.ends_with(".weight"))
        .filter_map(|(_, info)| {
            let dtype = crate::native::gguf::Gguf::dtype_of(info)?;
            let (cols, rows) = (*info.dims.first()?, info.dims.get(1).copied().unwrap_or(1));
            let experts = info.dims.get(2).copied().unwrap_or(1).max(1);
            let (src, dst) = crate::native::repack_iq::sizes(dtype, rows, cols)?;
            Some(dst.saturating_sub(src) as u64 * experts as u64)
        })
        .sum()
}

/// Size of a model: the file, or the sum of the parts of a split one (`name-00001-of-00003.gguf`).
pub fn weights_bytes_of(path: &Path) -> u64 {
    if path.is_dir() {
        return crate::hfmodel::folder::weights_bytes(path); // MLX/HF model folder
    }
    let len = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    if let Some((stem, total)) = split_name(&name) {
        let sum: u64 = (1..=total).map(|i| len(&path.with_file_name(format!("{stem}-{i:05}-of-{total:05}.gguf")))).sum();
        if sum > 0 {
            return sum;
        }
    }
    len(path)
}

/// `("model", 3)` for `model-00001-of-00003.gguf`.
fn split_name(name: &str) -> Option<(String, u32)> {
    let base = name.strip_suffix(".gguf")?;
    let (rest, total) = base.rsplit_once("-of-")?;
    let (stem, idx) = rest.rsplit_once('-')?;
    if idx.len() != 5 || total.len() != 5 || !idx.bytes().all(|b| b.is_ascii_digit()) || !total.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((stem.to_string(), total.parse().ok()?))
}

impl ModelSpec {
    /// The same model planned for the `kv_type` setting (see `Arch::with_kv_type`).
    pub fn with_kv_type(mut self, kv_type: &str) -> ModelSpec {
        self.arch = self.arch.map(|a| a.with_kv_type(kv_type));
        self
    }

    /// An installed file (layout from its header; size = the file or the sum of its parts).
    pub fn of_file(path: &Path) -> ModelSpec {
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let companion = std::fs::metadata(path.with_file_name(format!("{stem}.mmproj.gguf"))).map(|m| m.len()).unwrap_or(0);
        ModelSpec { weights_bytes: weights_bytes_of(path), companion_bytes: companion, arch: arch_of_file(path).map(|a| (*a).clone()) }
    }

    /// A catalog entry: a downloaded file is read from its header; otherwise the layout comes from the table (or is unknown).
    pub fn of_catalog(e: &crate::catalog::CatalogEntry, models_dir: &Path) -> ModelSpec {
        let file = models_dir.join(e.file);
        let companion = crate::catalog::mmproj_for(e.id).map_or(0, |m| m.size);
        let arch = if file.is_file() { arch_of_file(&file).map(|a| (*a).clone()) } else { None }.or_else(|| crate::fit_data::row_for(e.id));
        ModelSpec { weights_bytes: e.size, companion_bytes: companion, arch }
    }
}

// ------------------------------------------------------------------------------------------------ the machine now

/// RAM figures for `Machine`: total and available (MiB). `release_mb` is what the running engine would give back if it stopped (the
/// plans do the same: with a model already loaded the "available" figure would count it twice).
pub fn machine_ram(release_mb: u64) -> (u64, Option<u64>) {
    let (total, avail) = crate::embeddings::measure_ram();
    (total, avail.map(|a| a + release_mb))
}

/// The adapter the settings select, with its memory, from the isolated discovery merged with `nvidia-smi` (cached for a minute).
pub async fn gpu_pick(device: &str) -> Option<GpuPick> {
    static CACHE: tokio::sync::Mutex<Option<(std::time::Instant, Vec<crate::gpu::GpuInfo>)>> = tokio::sync::Mutex::const_new(None);
    let d = crate::gpu::discover_isolated().await;
    let infos = {
        let mut g = CACHE.lock().await;
        match &*g {
            Some((t, v)) if t.elapsed() < std::time::Duration::from_secs(60) => v.clone(),
            _ => {
                let v = crate::gpu::merge(crate::gpu::detect().await, d);
                *g = Some((std::time::Instant::now(), v.clone()));
                v
            }
        }
    };
    pick_adapter(&d.adapters, &infos, device)
}

pub fn pick_adapter(adapters: &[crate::gpu::discovery::AdapterReport], infos: &[crate::gpu::GpuInfo], device: &str) -> Option<GpuPick> {
    use crate::gpu::select::{select_adapter, AdapterSelector};
    let i = select_adapter(adapters, &AdapterSelector::parse(device)).ok()?;
    let a = &adapters[i];
    let vram_mb = infos.iter().find(|g| crate::gpu::same_gpu(&g.name, &a.name)).and_then(|g| g.vram_mb);
    Some(GpuPick { name: a.name.clone(), vram_mb, discrete: a.device_type == "discrete", software: a.software })
}

/// Reads the settings the verdict depends on.
pub fn engine_of(s: &crate::config::Settings) -> EngineKind {
    if s.engine_kind == "native" {
        EngineKind::Native
    } else {
        EngineKind::Llama { gpu_layers: s.gpu_layers }
    }
}

/// RAM that other parts reserve for these settings: the autocomplete model, the draft model and the LoRA adapters (the functions the plans use) and the
/// extra requests when the user fixed a number of them (an automatic number never takes more than a quarter of what is left).
pub fn reserved_mb(s: &crate::config::Settings, paths: &crate::config::Paths, model: &ModelSpec, ctx: u32) -> u64 {
    // only the own engine has the 8-bit cache (llama.cpp's slots stay f16 here)
    let kv_type = if s.engine_kind == "native" { s.kv_type.as_str() } else { "f16" };
    let extra = model.arch.as_ref().map_or(0, |a| slots_extra_mb(&s.parallel, &a.clone().with_kv_type(kv_type), ctx));
    crate::parallel::fim_reserve_mb(s, paths) + crate::parallel::lora_reserve_mb(s) + crate::parallel::draft_reserve_mb(s) + extra
}

/// MiB of the extra requests of a fixed `parallel` setting (same arithmetic as `SlotsPlan::extra_mb`); 0 for `auto` and for 1.
pub fn slots_extra_mb(setting: &str, a: &Arch, ctx: u32) -> u64 {
    match setting.trim().parse::<u64>() {
        Ok(n) => {
            let slots = n.clamp(1, crate::parallel::MAX_SLOTS as u64);
            crate::parallel::per_slot_mb(a.kv_bytes_per_token_full(), ctx).ceil() as u64 * (slots - 1)
        }
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod unit;
