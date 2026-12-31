//! Step 1: the machine. The facts are the ones `/api/system` and the CI machine block give, plus the CPU model and the instruction-set
//! extensions the kernels pick from. Also the plain facts the plan shows (`basic`), so both read the same numbers.

use serde_json::{json, Value};

use super::Ctx;
use crate::{
    gpu,
    helpme::report::Status,
    server::Shared,
};

pub struct Basic {
    pub os: &'static str,
    pub arch: &'static str,
    pub cores: usize,
    pub ram_mb: u64,
    /// what a load may count on (`memavail::available_bytes`): every step decides with this one
    pub ram_free_mb: u64,
    /// what the system says is available (`memavail::reading_bytes`): only printed
    pub ram_read_mb: u64,
    pub free_disk_mb: Option<u64>,
}

/// The memory line of the machine block. When the two numbers differ (macOS with no memory pressure) both are printed with the reason.
pub fn ram_line(total_mb: u64, read_mb: u64, counted_mb: u64) -> String {
    if counted_mb > read_mb && !crate::memavail::plant73(5) {
        format!("RAM: {total_mb} MB total, {read_mb} MB read as available now; {counted_mb} MB counted for the tests (the system reports no memory pressure, so it can make room)")
    } else {
        format!("RAM: {total_mb} MB total, {counted_mb} MB available now")
    }
}

#[cfg(test)]
mod a73_mem_tests {
    #[test]
    fn a73_mem_the_report_prints_the_reading_and_what_is_counted() {
        let l = super::ram_line(16384, 638, 4096);
        assert!(l.contains("638 MB read as available now") && l.contains("4096 MB counted") && l.contains("no memory pressure"), "{l}");
        assert_eq!(super::ram_line(16384, 9000, 9000), "RAM: 16384 MB total, 9000 MB available now");
    }
}

pub fn basic(st: &Shared) -> Basic {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let free = (st.downloads.free_space_fn())(&st.paths.models);
    Basic {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        ram_mb: sys.total_memory() / 1_048_576,
        ram_free_mb: crate::memavail::available_bytes(&sys) / 1_048_576,
        ram_read_mb: crate::memavail::reading_bytes(&sys) / 1_048_576,
        free_disk_mb: free.map(|b| b / 1_048_576),
    }
}

/// The adapters as the plan shows them: `[{name, backend, vram_mb|null, software}]` (the discovery runs in a child process and is cached).
pub async fn gpus_json() -> Vec<Value> {
    let (legacy, adapters) = tokio::join!(gpu::detect(), gpu::discover_isolated());
    let infos = gpu::merge(legacy, adapters);
    let aj = crate::gpu_ui::adapters_json(&adapters.adapters, &infos);
    aj.as_array().map(|a| a.iter().map(|g| json!({ "name": g["name"], "backend": g["backend"], "vram_mb": g["vram_mb"], "software": g["software"] })).collect()).unwrap_or_default()
}

pub fn cpu_brand() -> String {
    let mut sys = sysinfo::System::new();
    sys.refresh_cpu_all();
    sys.cpus().first().map(|c| c.brand().trim().to_string()).filter(|b| !b.is_empty()).unwrap_or_else(|| "unknown".to_string())
}

/// The instruction-set extensions the engine's kernels choose between, found at run time.
pub fn extensions() -> String {
    let mut v: Vec<&str> = vec![];
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! chk {
            ($($f:tt),*) => { $( if std::is_x86_feature_detected!($f) { v.push($f); } )* };
        }
        chk!("sse4.2", "avx", "avx2", "fma", "f16c", "bmi2", "avxvnni", "avx512f", "avx512bw", "avx512vl", "avx512vnni");
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! chk {
            ($($f:tt),*) => { $( if std::arch::is_aarch64_feature_detected!($f) { v.push($f); } )* };
        }
        chk!("neon", "dotprod", "i8mm");
    }
    if v.is_empty() {
        "none detected (or an architecture without a probe)".to_string()
    } else {
        v.join(" ")
    }
}

/// Which kernel family the own engine uses on this CPU (the same choice the engine makes; `BURITI_FORCE_GENERIC` is a diagnostic variable).
pub fn simd_path() -> String {
    if crate::native::force_generic() {
        return "generic (scalar) kernels: forced by the diagnostic variable BURITI_FORCE_GENERIC".to_string();
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            return "AVX2 + F16C kernels".to_string();
        }
        "generic (scalar) kernels: this CPU lacks AVX2 or F16C".to_string()
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "NEON kernels (dotprod 'sdot' available; the engine self-tests them at the first load and falls back to the older NEON kernels if they fail)".to_string();
        }
        "NEON kernels (legacy 'vmull'; this CPU has no dotprod)".to_string()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "generic (scalar) kernels".to_string()
    }
}

pub async fn run(ctx: &Ctx) {
    let j = &ctx.job;
    j.step("machine", "Machine");
    let b = basic(&ctx.st);
    let s = ctx.st.settings.read().await.clone();
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let os_ver = sysinfo::System::long_os_version().unwrap_or_else(|| "unknown".into());
    j.line("machine", &format!("Buriti version: {}", env!("CARGO_PKG_VERSION")));
    j.line("machine", &format!("OS: {} ({})", b.os, os_ver));
    j.line("machine", &format!("Architecture: {}", b.arch));
    j.line("machine", &format!("CPU: {}", cpu_brand()));
    j.line("machine", &format!("CPU threads: {}", b.cores));
    j.line("machine", &format!("CPU extensions: {}", extensions()));
    j.line("machine", &format!("Kernel path in use: {}", simd_path()));
    // what the engine really picked in this process (decided once, the same answers the start-up lines print) and the diagnostic switches set
    for l in crate::native::kernel_state_lines() {
        j.line("machine", &l);
    }
    j.line("machine", &ram_line(b.ram_mb, b.ram_read_mb, b.ram_free_mb));
    j.line("machine", &format!("Free disk (models folder): {}", b.free_disk_mb.map_or("unknown".to_string(), |m| format!("{m} MB"))));
    for g in gpus_json().await {
        j.line(
            "machine",
            &format!("GPU adapter: {} ({}){}{}", g["name"].as_str().unwrap_or("?"), g["backend"].as_str().unwrap_or("?"), g["vram_mb"].as_u64().map_or(String::new(), |v| format!(", {v} MB video memory")), if g["software"] == true { ", software renderer (never used as the GPU)" } else { "" }),
        );
    }
    j.line("machine", &format!("Settings that matter (before the battery): engine={} processor={} gpu_device={} kv_type={} parallel={} ctx_size={} idle_unload={}", s.engine_kind, s.processor, s.gpu_device, s.kv_type, s.parallel, s.ctx_size, s.idle_unload));
    j.item("machine", Status::Pass, "machine facts collected", "", None);
    j.line("machine", "The engine's own start-up lines ([native] kernel self-tests) go to the program's console, not to this report; the kernel path above is what the CPU supports.");
}
