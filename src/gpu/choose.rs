//! Where the own engine computes (task G10, D69): the pure decision between the CPU and a GPU adapter. No driver is touched here; the
//! caller passes the adapters that the isolated discovery found (`gpu::discover_isolated`) and the memory of the adapters when it is known.
//!
//! The rule, in plain words:
//! - `cpu`: always the CPU.
//! - `gpu`: the adapter named by the selector, unless it is a software renderer, or its memory is known and the model does not fit.
//! - `auto` (heuristic, measured on one machine only, see D69): a GPU only if the selected adapter is a **discrete** GPU of a real vendor,
//!   its memory is **known**, and the model (weights + KV cache + working buffers) takes at most 80% of it. An integrated GPU, an unknown
//!   memory size or a software renderer means the CPU: the conservative answer when nothing was measured on that hardware.

use super::discovery::AdapterReport;
use super::select::{select_adapter, AdapterSelector};

/// Why the CPU was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuReason {
    /// The setting asked for the CPU.
    Requested,
    /// No adapter matched (none found, or the selector names none).
    NoGpu,
    /// The only match is a software renderer (WARP, lavapipe, ...).
    SoftwareOnly,
    /// `auto` and the adapter is not a discrete GPU.
    NotDiscrete,
    /// `auto` and the adapter's memory is not known.
    UnknownMemory,
    /// The model does not fit in the adapter's memory.
    DoesNotFit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Choice {
    Cpu(CpuReason),
    Gpu { index: usize, name: String },
}

/// Fraction of the adapter's memory the model may take in `auto` (the rest is for the driver, the display and other programs).
pub const AUTO_MEMORY_FRACTION: f64 = 0.8;

/// `memory_mb_of`: the memory of an adapter in MiB when known (the nvidia-smi figure merged by `gpu::merge`). `need_bytes`: weights plus KV
/// cache plus working buffers of the model at the configured context (`need_bytes` below).
pub fn choose(mode: &str, device: &str, adapters: &[AdapterReport], memory_mb_of: &dyn Fn(&AdapterReport) -> Option<u64>, need_bytes: u64) -> Choice {
    if mode == "cpu" {
        return Choice::Cpu(CpuReason::Requested);
    }
    let index = match select_adapter(adapters, &AdapterSelector::parse(device)) {
        Ok(i) => i,
        Err(_) => return Choice::Cpu(CpuReason::NoGpu),
    };
    let a = &adapters[index];
    if a.software {
        return Choice::Cpu(CpuReason::SoftwareOnly);
    }
    let mem = memory_mb_of(a).map(|mb| mb * 1024 * 1024);
    if mode == "auto" {
        if a.device_type != "discrete" {
            return Choice::Cpu(CpuReason::NotDiscrete);
        }
        let Some(m) = mem else { return Choice::Cpu(CpuReason::UnknownMemory) };
        if need_bytes as f64 > m as f64 * AUTO_MEMORY_FRACTION {
            return Choice::Cpu(CpuReason::DoesNotFit);
        }
    } else if let Some(m) = mem {
        // forced GPU: only a model that cannot fit at all is refused
        if need_bytes > m {
            return Choice::Cpu(CpuReason::DoesNotFit);
        }
    }
    Choice::Gpu { index, name: a.name.clone() }
}

/// Memory the GPU path needs: the weights as they sit in the file (the GPU keeps them in the same quantized format, repacked to nearly the
/// same size), the f16 KV cache of the whole context, and a margin for the activation buffers, the batch buffers of the prefill and the
/// attention scratch (about 100 MiB at the default settings).
pub fn need_bytes(weights_file_bytes: u64, n_layer: usize, kv_dim: usize, ctx: usize) -> u64 {
    let kv = n_layer as u64 * 2 * ctx as u64 * kv_dim as u64 * 2;
    weights_file_bytes + kv + 100 * 1024 * 1024
}

// ------------------------------------------------------------------------------------------------ a model divided between GPU and CPU (a68)

/// What each part of a model takes in video memory, for the division: the first layers go to the GPU, the rest stay on the CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerCosts {
    /// weights of each layer as they sit in the file
    pub layers: Vec<u64>,
    /// the token embedding (it goes with the first layers)
    pub embedding: u64,
    /// f16 KV cache of ONE layer at the chosen context
    pub kv_per_layer: u64,
    /// activation buffers, attention scores and a margin (`scratch_bytes`)
    pub scratch: u64,
}

impl LayerCosts {
    /// Bytes that the first `g` layers take on the GPU.
    pub fn bytes(&self, g: usize) -> u64 {
        let kv = if plant(1) { 0 } else { self.kv_per_layer };
        let fixed = if plant(2) { self.scratch } else { self.embedding + self.scratch };
        self.layers.iter().take(g).fold(fixed, |a, w| a.saturating_add(*w).saturating_add(kv))
    }

    /// How many of the first layers fit in `budget` bytes (0 = not even one).
    pub fn layers_that_fit(&self, budget: u64) -> usize {
        (1..=self.layers.len()).take_while(|&g| self.bytes(g) <= budget).count()
    }
}

/// f16 KV cache of one layer: K and V, `ctx` rows of `kv_dim` values of 2 bytes.
pub fn kv_layer_bytes(kv_dim: usize, ctx: usize) -> u64 {
    2 * ctx as u64 * kv_dim as u64 * 2
}

/// The buffers that do not depend on how many layers are on the GPU: the attention scores of the prefill and of the decode (two sets each:
/// the full and the sliding-window attention) and the activations of a prefill batch of `t_cap` tokens. Never less than the 100 MiB margin of `need_bytes`.
pub fn scratch_bytes(t_cap: usize, ctx: usize, n_head: usize, head_dim: usize, n_embd: usize, n_ff: usize) -> u64 {
    let (t, n) = (t_cap as u64, n_head as u64);
    let scores = 2 * (t + 1) * n * ctx as u64 * 4;
    let activations = t * 4 * (6 * n_embd as u64 + 7 * n * head_dim as u64 + 3 * n_ff as u64);
    (scores + activations + 32 * 1024 * 1024).max(100 * 1024 * 1024)
}

/// Fewest layers worth putting on the GPU by themselves (automatic choice): one in eight, and at least 2. With fewer than 1/8 of the layers on it, even an
/// infinitely fast GPU could shorten the work of the layers by at most 1/8 (at most 14% more tokens per second), while every token pays one submission,
/// one fence and one copy of the hidden vector back. Reasoned, not measured.
pub fn min_split_layers(n_layer: usize) -> usize {
    if plant(3) {
        return 1;
    }
    n_layer.div_ceil(8).max(2)
}

/// Where the model computes, with the division.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    Cpu(CpuReason),
    /// the whole model on the adapter
    Whole { index: usize, name: String },
    /// the first `layers` layers (and the embedding) on the adapter, the others on the CPU
    Split { index: usize, name: String, layers: usize },
}

/// `choose` plus the division (pure). `wanted`: the `native_gpu_layers` setting (0 = automatic). `costs`: `None` when this model cannot be divided
/// (or the division is switched off); the answer is then exactly the one of `choose`.
///
/// - 0: the whole model when `choose` accepts it. When it does not fit, as many of the first layers as fit in 80% of the KNOWN memory, if that is
///   at least `min_split_layers`; otherwise the CPU, as before.
/// - N: that many layers, never more than the model has nor than fit in the whole known memory (when the memory is unknown, which only a forced
///   GPU accepts, N is taken as it is). N at or above the number of layers asks for the whole model, and the most that fits when it does not fit.
///
/// The other refusals of `choose` (CPU asked for, no adapter, software renderer, and in automatic mode an integrated GPU or unknown memory) stand.
pub fn choose_split(mode: &str, device: &str, adapters: &[AdapterReport], memory_mb_of: &dyn Fn(&AdapterReport) -> Option<u64>, need_bytes: u64, wanted: usize, costs: Option<&LayerCosts>) -> Plan {
    let first = choose(mode, device, adapters, memory_mb_of, need_bytes);
    let whole = |c: Choice| match c {
        Choice::Cpu(r) => Plan::Cpu(r),
        Choice::Gpu { index, name } => Plan::Whole { index, name },
    };
    let n = costs.map_or(0, |c| c.layers.len());
    let fits = matches!(first, Choice::Gpu { .. });
    let Some(costs) = costs.filter(|_| n >= 2) else { return whole(first) };
    if !fits && first != Choice::Cpu(CpuReason::DoesNotFit) {
        return whole(first);
    }
    if fits && (wanted == 0 || wanted >= n) {
        return whole(first);
    }
    // the adapter was accepted, or refused only for its size
    let Ok(index) = select_adapter(adapters, &AdapterSelector::parse(device)) else { return whole(first) };
    let name = adapters[index].name.clone();
    let mem = memory_mb_of(&adapters[index]).map(|mb| mb * 1024 * 1024);
    let layers = if wanted == 0 {
        let fraction = if plant(5) { 1.0 } else { AUTO_MEMORY_FRACTION };
        let g = mem.map_or(0, |m| costs.layers_that_fit((m as f64 * fraction) as u64)).min(n - 1);
        if g < min_split_layers(n) {
            0
        } else {
            g
        }
    } else {
        let g = wanted.min(n - 1);
        if plant(4) {
            g
        } else {
            mem.map_or(g, |m| g.min(costs.layers_that_fit(m)))
        }
    };
    if layers == 0 {
        return Plan::Cpu(CpuReason::DoesNotFit);
    }
    Plan::Split { index, name, layers }
}

/// Planted bugs of the a68 tests (`BURITI_PLANT_A68_GPUSPLIT=n`, test builds only): 1 the KV cache is not counted; 2 the embedding is not counted;
/// 3 no minimum of layers; 4 the number of the setting is not limited to what fits; 5 automatic mode fills the whole memory. The others are in `native/gpu_split.rs`.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A68_GPUSPLIT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::super::discovery::{FeaturesReport, LimitsReport};
    use super::*;

    fn ad(name: &str, backend: &str, ty: &str, software: bool) -> AdapterReport {
        AdapterReport {
            name: name.into(),
            vendor_id: 0,
            vendor: "x".into(),
            device_id: 0,
            device_type: ty.into(),
            backend: backend.into(),
            driver: String::new(),
            driver_info: String::new(),
            software,
            limits: LimitsReport {
                max_buffer_size: 1 << 30,
                max_storage_buffer_binding_size: 1 << 30,
                max_compute_workgroup_size_x: 256,
                max_compute_workgroup_size_y: 256,
                max_compute_workgroup_size_z: 64,
                max_compute_invocations_per_workgroup: 256,
                max_compute_workgroups_per_dimension: 65535,
                max_compute_workgroup_storage_size: 16384,
                min_subgroup_size: 0,
                max_subgroup_size: 0,
            },
            features: FeaturesReport { shader_f16: false, subgroup: false },
        }
    }

    const MIB: u64 = 1024 * 1024;
    fn mem_940(a: &AdapterReport) -> Option<u64> {
        if a.name.contains("940MX") {
            Some(4096)
        } else {
            None
        }
    }
    fn machine() -> Vec<AdapterReport> {
        vec![ad("Intel HD 620", "Vulkan", "integrated", false), ad("NVIDIA 940MX", "Vulkan", "discrete", false), ad("NVIDIA 940MX", "DX12", "discrete", false), ad("WARP", "DX12", "cpu", true)]
    }

    #[test]
    fn cpu_when_asked() {
        assert_eq!(choose("cpu", "best", &machine(), &mem_940, 100 * MIB), Choice::Cpu(CpuReason::Requested));
    }

    #[test]
    fn auto_takes_the_discrete_gpu_that_fits() {
        let c = choose("auto", "best", &machine(), &mem_940, 600 * MIB);
        assert_eq!(c, Choice::Gpu { index: 1, name: "NVIDIA 940MX".into() }, "the best adapter is the discrete Vulkan one, not the integrated or the software one");
    }

    #[test]
    fn auto_refuses_what_does_not_fit_in_eighty_percent() {
        // 4096 MiB * 0.8 = 3276.8 MiB
        assert!(matches!(choose("auto", "best", &machine(), &mem_940, 3200 * MIB), Choice::Gpu { .. }));
        assert_eq!(choose("auto", "best", &machine(), &mem_940, 3300 * MIB), Choice::Cpu(CpuReason::DoesNotFit));
    }

    #[test]
    fn auto_is_conservative_without_a_discrete_gpu_or_memory_figure() {
        let only_integrated = vec![ad("Intel HD 620", "Vulkan", "integrated", false)];
        assert_eq!(choose("auto", "best", &only_integrated, &|_| Some(8192), 100 * MIB), Choice::Cpu(CpuReason::NotDiscrete));
        let unknown = vec![ad("Some GPU", "Vulkan", "discrete", false)];
        assert_eq!(choose("auto", "best", &unknown, &|_| None, 100 * MIB), Choice::Cpu(CpuReason::UnknownMemory));
    }

    #[test]
    fn forced_gpu_accepts_integrated_and_unknown_memory_but_not_software_or_impossible_models() {
        let only_integrated = vec![ad("Intel HD 620", "DX12", "integrated", false)];
        assert!(matches!(choose("gpu", "best", &only_integrated, &|_| None, 500 * MIB), Choice::Gpu { index: 0, .. }));
        assert_eq!(choose("gpu", "best", &machine(), &mem_940, 5000 * MIB), Choice::Cpu(CpuReason::DoesNotFit), "more than the whole memory is refused even when forced");
        assert!(matches!(choose("gpu", "best", &machine(), &mem_940, 3900 * MIB), Choice::Gpu { .. }), "between 80% and 100% is allowed when forced");
        let software = vec![ad("WARP", "DX12", "cpu", true)];
        assert_eq!(choose("gpu", "best", &software, &|_| None, MIB), Choice::Cpu(CpuReason::SoftwareOnly));
    }

    #[test]
    fn the_device_setting_picks_the_adapter() {
        assert!(matches!(choose("gpu", "backend:dx12", &machine(), &mem_940, 100 * MIB), Choice::Gpu { index: 2, .. }));
        assert!(matches!(choose("gpu", "intel", &machine(), &mem_940, 100 * MIB), Choice::Gpu { index: 0, .. }));
        assert_eq!(choose("gpu", "radeon", &machine(), &mem_940, 100 * MIB), Choice::Cpu(CpuReason::NoGpu));
        assert_eq!(choose("gpu", "7", &machine(), &mem_940, 100 * MIB), Choice::Cpu(CpuReason::NoGpu));
        assert_eq!(choose("auto", "best", &[], &mem_940, 100 * MIB), Choice::Cpu(CpuReason::NoGpu));
    }

    #[test]
    fn need_counts_weights_kv_and_a_margin() {
        // Qwen 2.5 0.5B: 24 layers, kv_dim 128, 2048 positions: 24 * 2 * 2048 * 128 * 2 = 25.2 MB of KV
        let n = need_bytes(463 * MIB, 24, 128, 2048);
        assert_eq!(n, 463 * MIB + 24 * 2 * 2048 * 128 * 2 + 100 * MIB);
        assert!(need_bytes(0, 24, 128, 4096) > need_bytes(0, 24, 128, 2048), "a longer context needs more");
    }

    // ------------------------------------------------------------------ the division (a68)

    /// 32 layers of 100 MiB, an embedding of 200 MiB, 10 MiB of KV per layer and 100 MiB of buffers.
    fn costs() -> LayerCosts {
        LayerCosts { layers: vec![100 * MIB; 32], embedding: 200 * MIB, kv_per_layer: 10 * MIB, scratch: 100 * MIB }
    }
    fn split(mode: &str, vram_mb: Option<u64>, wanted: usize, c: Option<&LayerCosts>) -> Plan {
        // the whole model: 32 x 110 + 200 + 100 = 3820 MiB
        choose_split(mode, "best", &machine(), &|a: &AdapterReport| if a.name.contains("940MX") { vram_mb } else { None }, 3820 * MIB, wanted, c)
    }
    fn on(layers: usize) -> Plan {
        Plan::Split { index: 1, name: "NVIDIA 940MX".into(), layers }
    }
    fn whole() -> Plan {
        Plan::Whole { index: 1, name: "NVIDIA 940MX".into() }
    }

    #[test]
    fn a68_split_automatic_takes_the_layers_that_fit_in_eighty_percent() {
        let c = costs();
        // 4096 MiB: 80% = 3276.8; (3276.8 - 300) / 110 = 27.06
        assert_eq!(split("auto", Some(4096), 0, Some(&c)), on(27));
        // 2048 MiB: 1638.4 - 300 = 1338.4 / 110 = 12.2
        assert_eq!(split("auto", Some(2048), 0, Some(&c)), on(12));
        // the whole model fits: nothing is divided, as before
        assert_eq!(split("auto", Some(8192), 0, Some(&c)), whole());
        // the forced GPU keeps the whole model up to 100% of the memory and divides by the 80% rule above it
        assert_eq!(split("gpu", Some(4096), 0, Some(&c)), whole());
        assert_eq!(split("gpu", Some(2048), 0, Some(&c)), on(12));
    }

    #[test]
    fn a68_split_needs_a_minimum_of_layers() {
        assert_eq!((min_split_layers(2), min_split_layers(16), min_split_layers(24), min_split_layers(28), min_split_layers(80)), (2, 2, 3, 4, 10));
        let c = costs();
        // 32 layers: at least 4, that is 300 + 440 = 740 MiB = 80% of 925
        assert_eq!(split("auto", Some(926), 0, Some(&c)), on(4));
        assert_eq!(split("auto", Some(900), 0, Some(&c)), Plan::Cpu(CpuReason::DoesNotFit), "3 layers are not worth the round trip");
        // asked for by number, fewer are accepted
        assert_eq!(split("auto", Some(900), 2, Some(&c)), on(2));
        assert_eq!(split("auto", Some(300), 2, Some(&c)), Plan::Cpu(CpuReason::DoesNotFit), "not even one layer fits");
    }

    #[test]
    fn a68_split_number_is_limited_to_the_model_and_to_the_memory() {
        let c = costs();
        assert_eq!(split("gpu", Some(8192), 10, Some(&c)), on(10), "fewer than fit is a choice of the user");
        assert_eq!(split("gpu", Some(8192), 32, Some(&c)), whole());
        assert_eq!(split("gpu", Some(8192), 999, Some(&c)), whole());
        // 2048 MiB: (2048 - 300) / 110 = 15.9
        assert_eq!(split("gpu", Some(2048), 20, Some(&c)), on(15));
        assert_eq!(split("gpu", Some(2048), 999, Some(&c)), on(15));
        // unknown memory: forced takes the number as it is, automatic refuses as before
        assert_eq!(split("gpu", None, 20, Some(&c)), on(20));
        assert_eq!(split("gpu", None, 0, Some(&c)), whole());
        assert_eq!(split("auto", None, 20, Some(&c)), Plan::Cpu(CpuReason::UnknownMemory));
    }

    #[test]
    fn a68_split_keeps_every_other_refusal_and_models_that_cannot_be_divided() {
        let c = costs();
        assert_eq!(split("cpu", Some(4096), 8, Some(&c)), Plan::Cpu(CpuReason::Requested));
        assert_eq!(split("auto", Some(4096), 0, None), Plan::Cpu(CpuReason::DoesNotFit), "a model that cannot be divided falls back to the CPU, as before");
        assert_eq!(split("gpu", Some(8192), 5, None), whole(), "the number means nothing for a model that cannot be divided");
        let integrated = vec![ad("Intel HD 620", "Vulkan", "integrated", false)];
        assert_eq!(choose_split("auto", "best", &integrated, &|_| Some(2048), 3820 * MIB, 8, Some(&c)), Plan::Cpu(CpuReason::NotDiscrete));
        let software = vec![ad("WARP", "DX12", "cpu", true)];
        assert_eq!(choose_split("gpu", "best", &software, &|_| None, 3820 * MIB, 8, Some(&c)), Plan::Cpu(CpuReason::SoftwareOnly));
        assert_eq!(choose_split("gpu", "best", &[], &|_| None, 3820 * MIB, 8, Some(&c)), Plan::Cpu(CpuReason::NoGpu));
        let one = LayerCosts { layers: vec![5000 * MIB], ..costs() };
        assert_eq!(split("auto", Some(2048), 0, Some(&one)), Plan::Cpu(CpuReason::DoesNotFit), "one layer cannot be divided");
    }

    #[test]
    fn a68_split_costs_follow_the_layers() {
        // uneven layers: the prefix that fits, not the average
        let c = LayerCosts { layers: vec![10, 10, 500, 10], embedding: 5, kv_per_layer: 1, scratch: 2 };
        assert_eq!((c.bytes(0), c.bytes(1), c.bytes(2), c.bytes(3)), (7, 18, 29, 530));
        assert_eq!((c.layers_that_fit(17), c.layers_that_fit(18), c.layers_that_fit(529), c.layers_that_fit(10_000)), (0, 1, 2, 4));
        assert_eq!(kv_layer_bytes(128, 2048), 1_048_576);
        assert_eq!(scratch_bytes(64, 2048, 14, 64, 896, 4864), 100 * MIB, "small models keep the margin of need_bytes");
        assert!(scratch_bytes(64, 32768, 32, 128, 4096, 14336) > 500 * MIB, "the attention scores of a long context are counted");
    }
}
