//! How many requests run at the same time (D92). A pure planning function (`slots_plan`) decides it from the measured RAM, the
//! model size and the context; both engines use it, and `GET /api/parallel` shows it to the user as a recommendation.
//!
//! Each extra slot of the own engine is a second KV cache (the weights are shared). On a CPU it lets a short request answer
//! without waiting for a long one; it does not add total throughput, because the requests share the same processor.
//! The numbers here are ESTIMATES (not measurements), conservative on purpose, as in `fim::fim_plan`.

use std::{path::Path, sync::Mutex};

use axum::{extract::State, Json};
use serde_json::{json, Value};

use crate::server::{active, Shared};

const MIB: f64 = 1_048_576.0;
/// Largest number of slots accepted from the settings.
pub const MAX_SLOTS: usize = 8;
/// Working buffers of one slot besides its KV cache (logits, activations, prefill temporaries): a generous round estimate.
const SLOT_BUFFERS_MB: f64 = 16.0;
/// Below this many CPU threads the automatic mode stays at one request.
const MIN_THREADS: usize = 4;
/// With this many threads (and the memory for it) the automatic mode goes to four.
const MANY_THREADS: usize = 16;

/// Where the model computes, as far as the slots are concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gpu {
    None,
    /// Buriti's own engine on the GPU: its KV cache in video memory is single, so one slot whatever the setting says.
    Own,
    /// llama.cpp with GPU layers: the video memory in use is not known here, so only the automatic mode stays at one.
    Llama,
}

#[derive(Clone, Copy, Debug)]
pub struct SlotsInput<'a> {
    /// `auto` or a number
    pub setting: &'a str,
    pub ram_total_mb: u64,
    /// RAM available now, measured BEFORE the model is loaded (if known)
    pub ram_available_mb: Option<u64>,
    pub model_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub ctx: u32,
    pub cpu_threads: usize,
    pub gpu: Gpu,
    /// RAM other parts will take (the dedicated autocomplete model)
    pub reserved_mb: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SlotsPlan {
    /// requests that run at the same time
    pub slots: usize,
    /// what each slot beyond the first costs (MiB, estimate)
    pub per_slot_mb: u64,
    /// `one`, `fits`, `fixed`, `low_ram`, `few_threads`, `no_memory`, `gpu`, `reduced` (the UI translates it)
    pub reason_code: &'static str,
    /// RAM left (MiB, may be negative) after the system margin, the model and the first slot
    pub free_mb: i64,
}

impl SlotsPlan {
    pub fn extra_mb(&self) -> u64 {
        self.per_slot_mb * (self.slots.saturating_sub(1)) as u64
    }
    pub fn to_json(&self) -> Value {
        json!({ "slots": self.slots, "per_slot_mb": self.per_slot_mb, "extra_mb": self.extra_mb(), "reason_code": self.reason_code, "free_mb": self.free_mb })
    }
}

/// Memory of one slot (MiB, estimate): the KV cache of the whole context plus working buffers.
pub fn per_slot_mb(kv_bytes_per_token: u64, ctx: u32) -> f64 {
    kv_bytes_per_token as f64 * ctx as f64 / MIB + SLOT_BUFFERS_MB
}

/// `auto` or 1..=`MAX_SLOTS`; anything else is `auto`.
pub fn normalize_setting(s: &str) -> String {
    let s = s.trim().to_ascii_lowercase();
    match s.parse::<usize>() {
        Ok(n) if (1..=MAX_SLOTS).contains(&n) => n.to_string(),
        _ => "auto".into(),
    }
}

/// Pure function: the number of slots for this machine and model.
pub fn slots_plan(i: &SlotsInput) -> SlotsPlan {
    let total = i.ram_total_mb as f64;
    let slot = per_slot_mb(i.kv_bytes_per_token, i.ctx);
    let model_mb = i.model_bytes as f64 / MIB * 1.15 + 256.0;
    let used = model_mb + slot + i.reserved_mb as f64;
    let mut usable = total - (total * 0.15).max(2048.0);
    if let Some(a) = i.ram_available_mb {
        usable = usable.min(a as f64 - 512.0);
    }
    let free = usable - used;
    let done = |slots: usize, reason_code| SlotsPlan { slots, per_slot_mb: slot.ceil() as u64, reason_code, free_mb: free.round() as i64 };

    if let Ok(n) = i.setting.parse::<usize>() {
        let n = n.clamp(1, MAX_SLOTS);
        if n == 1 {
            return done(1, "one");
        }
        if i.gpu == Gpu::Own {
            return done(1, "gpu");
        }
        // the user's choice is honored while it can fit in the machine at all (a failed allocation would end the process)
        if i.ram_total_mb > 0 && i.gpu == Gpu::None {
            let extra = ((total - 1024.0 - used) / slot).floor().max(0.0) as usize;
            if extra < n - 1 {
                return done(1 + extra, "reduced");
            }
        }
        return done(n, "fixed");
    }
    if i.gpu != Gpu::None {
        return done(1, "gpu");
    }
    if i.ram_total_mb == 0 || i.ram_total_mb <= crate::idle::LOW_RAM_MB {
        return done(1, "low_ram");
    }
    if i.cpu_threads < MIN_THREADS {
        return done(1, "few_threads");
    }
    let want = if i.cpu_threads >= MANY_THREADS { 4 } else { 2 };
    // the extra caches may take at most a quarter of what is left: the rest stays for the other programs
    let extra = ((free / 4.0) / slot).floor().max(0.0) as usize;
    let n = 1 + extra.min(want - 1);
    done(n, if n == 1 { "no_memory" } else { "fits" })
}

/// Bytes of f16 KV cache one token takes (K and V of every layer), from the GGUF metadata alone. `None` if the file cannot be read.
pub fn kv_bytes_per_token_of(path: &Path) -> Option<u64> {
    kv_layout_of(path).map(|l| l.0)
}

/// `(f16 bytes per token, architecture, head dimension)` from the GGUF metadata alone.
fn kv_layout_of(path: &Path) -> Option<(u64, String, u64)> {
    let g = crate::native::gguf::Gguf::open_header(path).ok()?;
    let arch = g.meta.get("general.architecture")?.as_str()?.to_string();
    let get = |k: &str| g.meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_u64());
    let layers = get("block_count")?;
    let heads = get("attention.head_count")?.max(1);
    let kv_heads = get("attention.head_count_kv").unwrap_or(heads);
    let head_dim = get("attention.key_length").unwrap_or(get("embedding_length")? / heads);
    // DeepSeek-V2 (MLA, own engine): one K row of latent + rope key per layer and position, f16 (see `native/mla.rs`)
    // Ling-3.0 (own engine): only the MLA layers (head_count_kv = 1) keep a cache, latent + rope key, f16
    if arch == "bailingmoe3" {
        if let (Some(rank), Some(rope), Some(crate::native::gguf::Value::A(a))) = (get("attention.kv_lora_rank"), get("rope.dimension_count"), g.meta.get("bailingmoe3.attention.head_count_kv")) {
            let mla = a.iter().filter(|v| v.as_u64().unwrap_or(0) > 0).count() as u64;
            return Some((mla.saturating_mul(rank + rope).saturating_mul(2), arch, head_dim));
        }
    }
    if arch == "deepseek2" || arch == "mistral4" {
        if let (Some(rank), Some(rope)) = (get("attention.kv_lora_rank"), get("rope.dimension_count")) {
            return Some((layers.saturating_mul(rank + rope).saturating_mul(2), arch, head_dim));
        }
    }
    Some((layers.saturating_mul(kv_heads).saturating_mul(head_dim).saturating_mul(4), arch, head_dim))
}

/// Pure: the KV bytes per token a slot of the ENGINE really takes. The own engine on the processor with `kv_type = "q8_0"` keeps 8-bit
/// blocks (34/64 of f16; `"q4_0"`: 4-bit blocks, 18/64) when the model can use them (`kvq8::eligible_arch`, the rule the engine applies); everything else is f16
/// (llama.cpp, the own engine on the GPU, an unknown or excluded model).
pub fn kv_plan_bytes(f16_bytes: u64, arch: &str, head_dim: u64, own_engine_on_cpu: bool, kv_type: &str) -> u64 {
    if own_engine_on_cpu && crate::native::kvq8::eligible_arch(arch, head_dim) {
        crate::native::kvq4::KvKind::parse(kv_type).plan_bytes(f16_bytes)
    } else {
        f16_bytes
    }
}

/// `kv_bytes_per_token_of` for the saved settings (what `plan_handler` and the plans must use).
pub fn kv_bytes_per_token_planned(path: &Path, s: &crate::config::Settings, on_gpu: bool) -> Option<u64> {
    let (f16, arch, head_dim) = kv_layout_of(path)?;
    Some(kv_plan_bytes(f16, &arch, head_dim, s.engine_kind == "native" && !on_gpu, &s.kv_type))
}

/// RAM the configured autocomplete model is expected to take next to the chat model (0 if none or turned off).
pub fn fim_reserve_mb(s: &crate::config::Settings, paths: &crate::config::Paths) -> u64 {
    if s.engine_kind != "native" || s.fim_mode == "off" {
        return 0;
    }
    let bytes = s.fim_file(paths).ok().flatten().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len());
    bytes.map_or(0, |b| crate::fim::resident_need_mb(b, s.ctx_size) as u64)
}

/// RAM the draft model of speculative decoding is expected to take next to the chat model (0 if none, turned off or not the own
/// engine). The same estimate as the resident autocomplete model (weights repacked, its KV cache and buffers): the draft has a
/// session of the chat model's context.
pub fn draft_reserve_mb(s: &crate::config::Settings) -> u64 {
    if s.engine_kind != "native" || s.draft_model.is_empty() || s.speculative == "off" {
        return 0;
    }
    let bytes = std::fs::metadata(&s.draft_model).ok().map(|m| m.len());
    bytes.map_or(0, |b| crate::fim::resident_need_mb(b, s.ctx_size) as u64)
}

/// RAM the LoRA adapters of the settings will take, in MiB (D127): the size of the files, doubled because an F16 adapter becomes f32
/// matrices in the own engine (an estimate: llama.cpp keeps them in the file's type).
pub fn lora_reserve_mb(s: &crate::config::Settings) -> u64 {
    let bytes: u64 = s.lora.iter().filter(|e| e.scale > 0.0).filter_map(|e| std::fs::metadata(&e.path).ok()).map(|m| m.len()).sum();
    (bytes * 2).div_ceil(1 << 20)
}

pub fn cpu_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Threads the engine will use: the configured number, or all of them.
pub fn engine_threads(configured: u32) -> usize {
    if configured > 0 {
        configured as usize
    } else {
        cpu_threads()
    }
}

// ------------------------------------------------------------------ live state (for the plan route)

/// The plan the running engine applied. Written by the engines, read by the route.
#[derive(Clone, Debug)]
pub struct Live {
    pub engine: &'static str,
    pub setting: String,
    pub ctx: u32,
    pub model: String,
    pub plan: SlotsPlan,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

pub fn set_live(l: Option<Live>) {
    *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = l;
}

/// Clears the live plan only if `engine` wrote it (stopping one engine must not erase the other's).
pub fn clear_live(engine: &str) {
    let mut l = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if l.as_ref().is_some_and(|x| x.engine == engine) {
        *l = None;
    }
}

fn live() -> Option<Live> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// `GET /api/parallel`: the recommendation for the saved settings (what `auto` does on this computer) and, while a model is
/// loaded, the plan the engine actually applied.
pub async fn plan_handler(State(st): State<Shared>) -> Json<Value> {
    // the engine that really serves (the automatic fall back may have llama.cpp running a model the built-in engine refused)
    let s = crate::fallback::effective(&st.engines, &*st.settings.read().await);
    let state = active(&st).await.status().await.state;
    let running = matches!(state, "ready" | "starting");
    let kind = if s.engine_kind == "native" { "native" } else { "llama" };
    let model_file = s.model_file(&st.paths).ok();
    let model = model_file.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let live = live().filter(|l| running && l.engine == kind && l.model == model);
    // while loaded, the RAM available now already misses the model: the plan made before loading is the honest one
    if let Some(l) = live.as_ref().filter(|l| l.setting == "auto" && l.ctx == s.ctx_size) {
        return Json(json!({ "engine": kind, "recommended": l.plan.to_json(), "live": l.plan.to_json() }));
    }
    let paths = st.paths.clone();
    // only the loaded engine knows whether it ended up on the GPU
    let on_gpu = live.as_ref().is_some_and(|l| l.plan.reason_code == "gpu");
    let recommended = tokio::task::spawn_blocking(move || {
        let path = model_file?;
        let kv = kv_bytes_per_token_planned(&path, &s, on_gpu)?;
        let (ram_total_mb, available) = crate::embeddings::measure_ram();
        let model_bytes = crate::fit::weights_bytes_of(&path); // every shard of a split model
        let gpu = match s.engine_kind == "native" {
            true if on_gpu => Gpu::Own,
            false if s.gpu_layers > 0 => Gpu::Llama,
            _ => Gpu::None,
        };
        Some(slots_plan(&SlotsInput {
            setting: "auto",
            ram_total_mb,
            // with a model already resident the available figure would count it twice
            ram_available_mb: if running { None } else { available },
            model_bytes,
            kv_bytes_per_token: kv,
            ctx: s.ctx_size,
            cpu_threads: engine_threads(s.threads),
            gpu,
            reserved_mb: fim_reserve_mb(&s, &paths) + lora_reserve_mb(&s) + draft_reserve_mb(&s),
        }))
    })
    .await
    .ok()
    .flatten();
    Json(json!({ "engine": kind, "recommended": recommended.map(|p| p.to_json()), "live": live.map(|l| l.plan.to_json()) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1024 * 1024 * 1024;

    fn input(total_gb: u64) -> SlotsInput<'static> {
        // Qwen 2.5 1.5B Q4_K_M: about 1 GiB and 28 KiB of KV per token
        SlotsInput { setting: "auto", ram_total_mb: total_gb * 1024, ram_available_mb: None, model_bytes: GB, kv_bytes_per_token: 28 * 1024, ctx: 2048, cpu_threads: 8, gpu: Gpu::None, reserved_mb: 0 }
    }

    #[test]
    fn auto_is_one_on_low_memory_and_few_threads() {
        for gb in [2, 4, 8] {
            let p = slots_plan(&input(gb));
            assert_eq!((p.slots, p.reason_code, p.extra_mb()), (1, "low_ram", 0), "{gb} GB");
        }
        assert_eq!(slots_plan(&SlotsInput { ram_total_mb: 0, ..input(16) }).slots, 1, "unknown RAM");
        let p = slots_plan(&SlotsInput { cpu_threads: 2, ..input(32) });
        assert_eq!((p.slots, p.reason_code), (1, "few_threads"));
    }

    #[test]
    fn auto_grows_with_the_machine_and_states_the_cost() {
        let p = slots_plan(&input(16));
        assert_eq!((p.slots, p.reason_code), (2, "fits"));
        assert_eq!(p.per_slot_mb, 72, "56 MiB of KV + 16 MiB of buffers");
        assert_eq!(p.extra_mb(), 72);
        assert_eq!(slots_plan(&SlotsInput { cpu_threads: 32, ..input(64) }).slots, 4);
        // a context so large that the second cache is more than a quarter of what is left: stay at one
        let p = slots_plan(&SlotsInput { ctx: 32768, kv_bytes_per_token: 128 * 1024, model_bytes: 5 * GB, ..input(16) });
        assert_eq!((p.slots, p.reason_code), (1, "no_memory"), "free={} slot={}", p.free_mb, p.per_slot_mb);
        // 16 GB but almost all in use now
        assert_eq!(slots_plan(&SlotsInput { ram_available_mb: Some(1900), ..input(16) }).slots, 1);
        // the autocomplete model takes its share first
        assert_eq!(slots_plan(&SlotsInput { reserved_mb: 12_400, ..input(16) }).slots, 1);
    }

    #[test]
    fn gpu_keeps_the_own_engine_at_one() {
        for setting in ["auto", "4"] {
            let p = slots_plan(&SlotsInput { setting, gpu: Gpu::Own, ..input(32) });
            assert_eq!((p.slots, p.reason_code), (1, "gpu"), "{setting}");
        }
        // llama.cpp manages its own GPU memory: automatic stays at one, an explicit number is passed on
        assert_eq!(slots_plan(&SlotsInput { gpu: Gpu::Llama, ..input(32) }).slots, 1);
        assert_eq!(slots_plan(&SlotsInput { setting: "4", gpu: Gpu::Llama, ..input(32) }).slots, 4);
    }

    #[test]
    fn a_fixed_number_is_honored_while_it_fits_in_the_machine() {
        let p = slots_plan(&SlotsInput { setting: "4", ..input(4) });
        assert_eq!((p.slots, p.reason_code), (4, "fixed"), "the user's choice, even on a small machine");
        assert_eq!(slots_plan(&SlotsInput { setting: "1", ..input(64) }).slots, 1);
        assert_eq!(slots_plan(&SlotsInput { setting: "99", ..input(64) }).slots, MAX_SLOTS);
        let p = slots_plan(&SlotsInput { setting: "8", ctx: 32768, kv_bytes_per_token: 128 * 1024, model_bytes: 5 * GB, ..input(16) });
        assert_eq!(p.reason_code, "reduced");
        assert!(p.slots < 8 && p.slots >= 1, "{}", p.slots);
        assert!(p.extra_mb() < 16 * 1024);
    }

    #[test]
    fn settings_text_is_normalized() {
        for (given, want) in [("auto", "auto"), (" 2 ", "2"), ("8", "8"), ("0", "auto"), ("9", "auto"), ("-1", "auto"), ("many", "auto"), ("", "auto")] {
            assert_eq!(normalize_setting(given), want, "{given:?}");
        }
    }

    #[test]
    fn live_state_is_cleared_only_by_its_engine() {
        let plan = slots_plan(&input(16));
        set_live(Some(Live { engine: "test-a", setting: "auto".into(), ctx: 1, model: "m".into(), plan }));
        clear_live("test-b");
        assert!(live().is_some_and(|l| l.engine == "test-a"), "another engine's stop erased it");
        clear_live("test-a");
        assert!(live().is_none());
    }

    /// The KV bytes a slot is planned with (D198): 34/64 only for the own engine on the processor, `q8_0`, and a model that can use it.
    #[test]
    fn slot_kv_bytes_follow_the_8_bit_cache_rule() {
        let f16 = 64 * 1024u64;
        // (architecture, head_dim, own engine on the CPU, kv_type, expected)
        let table: [(&str, u64, bool, &str, u64); 16] = [
            ("llama", 64, true, "f16", f16),
            ("llama", 64, true, "q8_0", f16 * 34 / 64),
            ("llama", 64, true, " Q8_0 ", f16 * 34 / 64),
            ("llama", 64, true, "q4_0", f16 * 18 / 64),
            ("llama", 64, false, "q4_0", f16),
            ("phi3", 80, true, "q4_0", f16),
            ("llama", 64, true, "q4_1", f16),
            ("llama", 64, false, "q8_0", f16),     // llama.cpp or the GPU
            ("gemma3", 256, true, "q8_0", f16 * 34 / 64),
            ("phi3", 80, true, "q8_0", f16),       // not a multiple of 32
            ("qwen35", 256, true, "q8_0", f16),    // recurrent layers
            ("qwen3next", 256, true, "q8_0", f16),
            ("qwen4exp", 256, true, "q8_0", f16),  // recurrent layers and the indexer cache
            ("gpt-oss", 64, true, "q8_0", f16),
            ("llama", 0, true, "q8_0", f16),
            ("llama", 576, true, "q8_0", f16),     // above the attention scratch (MAX_HEAD_DIM is 512 since Gemma 4)
        ];
        for (arch, hd, cpu, kv, want) in table {
            assert_eq!(kv_plan_bytes(f16, arch, hd, cpu, kv), want, "{arch} hd {hd} cpu {cpu} kv_type {kv:?}");
        }
        // the slot plan sees the smaller cache: the same machine fits at least as many requests and an extra one costs less
        let a = SlotsInput { kv_bytes_per_token: 128 * 1024, ctx: 32768, model_bytes: 5 * GB, ..input(16) };
        let b = SlotsInput { kv_bytes_per_token: kv_plan_bytes(128 * 1024, "llama", 128, true, "q8_0"), ..a };
        assert!(slots_plan(&b).per_slot_mb < slots_plan(&a).per_slot_mb);
        assert!(slots_plan(&b).slots >= slots_plan(&a).slots);
    }

    #[test]
    fn the_draft_model_reserves_memory_only_when_it_will_be_used() {
        // any existing file stands in for the draft model: only its size matters here
        let exe = std::env::current_exe().unwrap().to_string_lossy().to_string();
        let on = crate::config::Settings { engine_kind: "native".into(), draft_model: exe.clone(), ..Default::default() };
        assert!(draft_reserve_mb(&on) > 400, "weights + KV + buffers: at least the 400 MiB of buffers");
        assert_eq!(draft_reserve_mb(&crate::config::Settings { speculative: "off".into(), ..on.clone() }), 0, "speculative decoding off: never loaded");
        assert_eq!(draft_reserve_mb(&crate::config::Settings { engine_kind: "llama".into(), ..on.clone() }), 0, "llama.cpp: not used");
        assert_eq!(draft_reserve_mb(&crate::config::Settings { draft_model: String::new(), ..on.clone() }), 0, "none chosen");
        assert_eq!(draft_reserve_mb(&crate::config::Settings { draft_model: format!("{exe}.missing"), ..on }), 0, "a missing file reserves nothing");
    }
}
