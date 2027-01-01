//! The names the step "speed" takes from other parts of the program (round a68): environment switches, settings and log lines that other files
//! own. Everything here is a name or a one-line call, so that a part that is missing or renamed is adjusted in THIS file only. A switch that no
//! code reads changes nothing: its row then shows "no difference above the noise".

use std::path::Path;

/// x86-64: the 256-bit VNNI kernels off (`src/native/repack_vnni.rs`).
pub const NO_VNNI: &str = "BURITI_NO_VNNI";
/// x86-64: the 512-bit kernels off (round a68).
pub const NO_AVX512: &str = "BURITI_NO_AVX512";
/// Tokens read per pass of the prompt (`src/native/mod.rs`).
pub const PREFILL_BATCH: &str = "BURITI_PREFILL_BATCH";
/// macOS: the prompt goes through Apple's Accelerate library (`src/native/blas.rs`, 256 tokens per pass unless PREFILL_BATCH says otherwise).
pub const ACCELERATE: &str = "BURITI_ACCELERATE";
/// macOS on Apple Silicon: no trial at the load, so the engine's own kernels read the prompt (`src/native/macauto.rs`, round a72).
pub const NO_MAC_TRIAL: &str = "BURITI_NO_MAC_TRIAL";
/// How the engine's line starts (after `[native]`) when the trial at the load chose Apple's library for the prompts of a model.
pub const MAC_LIBRARY_MARK: &str = crate::native::model::macauto::LIBRARY_MARK;
/// The fast GPU kernels off, all of them (`src/gpu/fast.rs`, round a68).
pub const NO_GPU_FAST: &str = "BURITI_NO_GPU_FAST";
/// ARM64: no rearranged copies at all, and the older rearranging of the cores without i8mm (`src/native/repack.rs`; ROADMAP item 117).
pub const NO_REPACK: &str = "BURITI_NO_REPACK";
pub const ARM_REPACK_ALL: &str = "BURITI_ARM_REPACK_ALL";
/// macOS: the NEON attention, off there by default (`src/native/neon_attn.rs`).
pub const NO_NEON_ATTN: &str = "BURITI_NO_NEON_ATTN";
/// macOS: `=1` keeps the NEON attention and takes away its runtime check against the scalar code (`check_enabled` in `src/native/neon_attn.rs`;
/// the check is what can switch the attention off in the middle of a process, a75).
pub const NEON_ATTN: &str = "BURITI_NEON_ATTN";
/// How the engine's line starts (after `[native]`) when it timed two numbers of threads at the load of a model (`settle` in
/// `src/native/threadtune.rs`); the line ends with `; using <n>`.
pub const TWO_KINDS_MARK: &str = "two kinds of cores";
/// Words of an engine line that says a kernel is not the fast one any more (`Guard::attend` and `enabled` in `src/native/neon_attn.rs`,
/// `attention_state` in `src/native/vmath.rs`, the self-tests of the kernels). Compared without regard to case.
pub const SLOW_MARKS: [&str; 5] = ["switched off", "fell back", "the scalar attention runs", "failed the self-test", "self-test failed"];

/// Does this engine line say that a slower path runs?
pub fn slow_path(line: &str) -> bool {
    let l = line.to_lowercase();
    SLOW_MARKS.iter().any(|m| l.contains(m))
}

/// The number of threads the engine says it chose, from its line `two kinds of cores: ...; using <n>`.
pub fn threads_chosen(line: &str) -> Option<u32> {
    if !line.contains(TWO_KINDS_MARK) {
        return None;
    }
    let rest = &line[line.rfind("; using ")? + "; using ".len()..];
    rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}
/// The engine's own default of PREFILL_BATCH (without Accelerate).
pub const DEFAULT_BATCH: u32 = 32;

/// Set in every child: the background preparation of the fixed prompt prefix would run at the same time as the measurement.
pub const QUIET: &[(&str, &str)] = &[("BURITI_NO_WARM", "1"), ("BURITI_NO_PREFIX_CACHE", "1")];

/// Where the own engine says it computes, from its line `computing on the GPU: <name> (...)` (whole) or `computing on the GPU: <name>, 12 of 24 layers (...)`
/// (`pick_backend` in `src/native/mod.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnGpu {
    #[default]
    No,
    Whole,
    Part(u32, u32),
}

pub fn on_gpu(log: &str) -> OnGpu {
    let Some(l) = log.lines().rev().find(|l| l.contains("[native] computing on the GPU")) else { return OnGpu::No };
    let w: Vec<&str> = l.split_whitespace().collect();
    w.windows(4)
        .find_map(|x| match (x[0].parse(), x[1], x[2].parse(), x[3]) {
            (Ok(on), "of", Ok(all), "layers") => Some(OnGpu::Part(on, all)),
            _ => None,
        })
        .unwrap_or(OnGpu::Whole)
}
/// How a counter line of speculative decoding is recognised (`run` in `src/native/mod.rs`: prompt lookup, draft model, MTP head).
pub const SPEC_MARK: &str = "tokens proposed";

/// Settings of the own engine for `n` layers on the GPU and the rest on the processor (0 = the engine decides).
pub fn set_gpu_layers(s: &mut crate::config::Settings, n: u32) {
    s.native_gpu_layers = n;
}

/// The GPU kernel variants measured one by one, in a child process of their own (`src/gpu/fast.rs`).
pub async fn gpu_kernel_lines() -> Vec<String> {
    match crate::gpu::fast::bench_isolated("best", std::time::Duration::from_secs(120)).await {
        Ok(b) => b.lines(),
        Err(e) => vec![format!("not measured: {e}")],
    }
}

pub struct Cores {
    pub logical: usize,
    pub physical: Option<usize>,
    /// logical processors of the fast class, only when the cores are not all alike
    pub perf_logical: Option<usize>,
}

pub fn cores() -> Cores {
    let t = crate::native::threadtune::topology();
    Cores { logical: t.logical, physical: t.physical, perf_logical: t.perf_logical }
}

/// The threads the own engine uses when the setting is "automatic".
pub fn default_threads() -> usize {
    crate::native::threadtune::auto_threads()
}

/// The number of layers of a GGUF file, from its header alone.
pub fn layers_of(path: &Path) -> Option<u32> {
    shape_of(path).map(|s| s.1)
}

/// Its architecture and its number of layers.
pub fn shape_of(path: &Path) -> Option<(String, u32)> {
    let g = crate::native::gguf::Gguf::open_header(path).ok()?;
    let arch = g.meta.get("general.architecture")?.as_str()?.to_string();
    g.meta.get(&format!("{arch}.block_count"))?.as_u64().and_then(|n| u32::try_from(n).ok()).filter(|&n| n > 0).map(|n| (arch, n))
}

/// `(has VNNI, has AVX-512)` of this processor.
pub fn x86_wide() -> (bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let vnni = std::is_x86_feature_detected!("avxvnni") || (std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl"));
        let wide = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl");
        (vnni, wide)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (false, false)
    }
}
