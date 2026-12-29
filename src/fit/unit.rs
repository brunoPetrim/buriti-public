use super::*;

const GB: u64 = 1024 * 1024 * 1024;
const MB: u64 = 1024 * 1024;

fn qwen05() -> Arch {
    Arch::dense("qwen2", 24, 2, 64, 32768)
}
fn llama1b() -> Arch {
    Arch::dense("llama", 16, 8, 64, 131072)
}
fn gemma1b() -> Arch {
    Arch::dense("gemma3", 26, 1, 256, 32768).with_swa(22, 512)
}
fn spec(bytes: u64, a: Option<Arch>) -> ModelSpec {
    ModelSpec { weights_bytes: bytes, companion_bytes: 0, arch: a }
}
fn pc(total_gb: u64) -> Machine {
    Machine { ram_total_mb: total_gb * 1024, ram_available_mb: None, gpu: None, reserved_mb: 0 }
}
fn mx940() -> GpuPick {
    GpuPick { name: "NVIDIA GeForce 940MX".into(), vram_mb: Some(4096), discrete: true, software: false }
}
fn code(r: &str) -> String {
    crate::errcode::code_of(r).unwrap_or_default()
}
fn has(r: &FitResult, c: &str) -> bool {
    r.hints.iter().any(|h| code(h) == c)
}
const NATIVE: EngineKind = EngineKind::Native;
const LLAMA: EngineKind = EngineKind::Llama { gpu_layers: 0 };

#[test]
fn kv_cache_of_known_architectures_by_hand() {
    // Qwen2.5 0.5B: 24 layers x 2 heads x 64 x (K and V) x 2 bytes = 12 KiB per token; 2048 tokens = 24 MiB
    assert_eq!(qwen05().kv_bytes_per_token_full(), 12 * 1024);
    assert_eq!(kv_bytes(&qwen05(), 2048, NATIVE), 24 * MB);
    // Llama 3.2 1B: 16 x 8 x 64 x 2 x 2 = 32 KiB per token; 8192 tokens = 256 MiB in both engines
    assert_eq!(kv_bytes(&llama1b(), 8192, NATIVE), 256 * MB);
    assert_eq!(kv_bytes(&llama1b(), 8192, LLAMA), 256 * MB);
    // Gemma 3 1B: layers 5, 11, 17, 23 are global (4 x 512 elements), 22 slide (22 x 512), window 512
    let g = gemma1b();
    assert_eq!((g.kv_full, g.kv_local), (4 * 512, 22 * 512));
    // the own engine keeps the whole context everywhere: (2048 + 11264) x 8192 x 2 = 208 MiB
    assert_eq!(kv_bytes(&g, 8192, NATIVE), 208 * MB);
    // llama.cpp: global 2048 x 8192 x 2 = 32 MiB, sliding 11264 x (512 + 512) x 2 = 22 MiB
    assert_eq!(kv_bytes(&g, 8192, LLAMA), 54 * MB);
    // below the window nothing is saved
    assert_eq!(kv_bytes(&g, 512, LLAMA), kv_bytes(&g, 512, NATIVE));
}

#[test]
fn kv_matches_the_figures_the_plans_already_use() {
    // `parallel::kv_bytes_per_token_of` is layers x kv_heads x head_dim x 4
    let a = llama1b();
    assert_eq!(a.kv_bytes_per_token_full(), 16 * 8 * 64 * 4);
    // the GPU plan's `need_bytes` and ours agree on the own GPU path
    let need = crate::gpu::choose::need_bytes(GB, 1, (a.kv_full + a.kv_local).div_ceil(2) as usize, 4096);
    assert_eq!(need, GB + kv_bytes(&a, 4096, NATIVE) + 100 * MB);
}

#[test]
fn margin_matches_the_plans_from_5gb_and_shrinks_below() {
    for gb in [8.0, 16.0, 32.0, 64.0] {
        let t = gb * 1024.0;
        assert_eq!(system_margin_mb(t), (t * 0.15).max(2048.0), "{gb} GB");
    }
    assert!((system_margin_mb(4096.0) - 1638.4).abs() < 1e-6);
    assert!((system_margin_mb(2048.0) - 819.2).abs() < 1e-6);
}

#[test]
fn thresholds_are_the_documented_boundaries() {
    assert_eq!(classify(75.0, 100.0), Verdict::Fits, "exactly 75% still fits");
    assert_eq!(classify(75.1, 100.0), Verdict::Tight);
    assert_eq!(classify(100.0, 100.0), Verdict::Tight, "exactly all of it is tight, not over");
    assert_eq!(classify(100.1, 100.0), Verdict::NoFit);
}

#[test]
fn a_small_model_fits_a_normal_pc_and_a_huge_one_does_not() {
    // Qwen 0.5B Q4_K_M, 491,400,032 bytes = 468.6 MiB, 2048 tokens, own engine, 16 GB: 469 + 24 + 120 = 613 of 13926 MiB
    let r = fit(&spec(491_400_032, Some(qwen05())), 2048, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!(r.verdict, Verdict::Fits);
    // 469 MiB of file on x86-64; on ARM64 the own engine also counts the repacked copy (file size times 1.045, see own_repack_factor): the CI of 2026-12-11 failed here on Linux ARM64
    let w = 491_400_032f64 / MB as f64 * own_repack_factor(NATIVE);
    assert_eq!((r.weights_mb, r.kv_mb, r.overhead_mb), (w.round() as u64, 24, OWN_BASE_MB as u64));
    assert_eq!(r.needed_mb, (w + 24.0 + OWN_BASE_MB).round() as u64);
    assert_eq!(r.memory, "ram");
    assert_eq!(code(&r.reason), "err_fit_fits");
    let r = fit(&spec(40 * GB, Some(llama1b())), 2048, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!(r.verdict, Verdict::NoFit);
    assert_eq!(code(&r.reason), "err_fit_nofit");
    assert!(has(&r, "err_fit_hint_mmap"));
}

#[test]
fn tight_sits_between_75_and_100_percent() {
    // 16 GB: usable = 16384 - 2457.6 = 13926.4; Llama-1B shape, 2048 tokens: KV 64 MiB
    let a = llama1b();
    let base = 64.0 + OWN_BASE_MB;
    let f = own_repack_factor(NATIVE); // 1.045 on ARM64: the counted weights are the file size times it
    let at = |w_mb: f64| fit(&spec((w_mb * MB as f64 / f) as u64, Some(a.clone())), 2048, &pc(16), NATIVE, Processor::Cpu);
    let u = 13926.4;
    assert_eq!(at(0.74 * u - base).verdict, Verdict::Fits);
    assert_eq!(at(0.76 * u - base).verdict, Verdict::Tight);
    assert_eq!(code(&at(0.9 * u - base).reason), "err_fit_tight");
    assert_eq!(at(1.01 * u - base).verdict, Verdict::NoFit);
}

#[test]
fn memory_in_use_now_lowers_what_is_available() {
    let m = Machine { ram_available_mb: Some(3000), ..pc(16) };
    assert!((usable_ram_mb(&m) - 2488.0).abs() < 1e-6, "min(13926, 3000 - 512)");
    // 2 GiB + 64 KV + base = about 2232 of 2488 = 90%
    assert_eq!(fit(&spec(2 * GB, Some(llama1b())), 2048, &m, NATIVE, Processor::Cpu).verdict, Verdict::Tight);
    assert_eq!(fit(&spec(3 * GB, Some(llama1b())), 2048, &m, NATIVE, Processor::Cpu).verdict, Verdict::NoFit);
}

#[test]
fn a_bigger_context_changes_the_verdict_and_a_hint_says_which_would_fit() {
    // 8 GB: usable 6144. 1 GiB of weights at 131072 tokens: KV 4096 MiB -> 1024 + 4096 + base = about 85%: tight
    let a = llama1b();
    let m = pc(8);
    let big = fit(&spec(GB, Some(a.clone())), 131072, &m, LLAMA, Processor::Cpu);
    assert_eq!(big.verdict, Verdict::Tight, "{big:?}");
    let hint = big.hints.iter().find(|h| code(h) == "err_fit_hint_ctx").expect("a context that fits is suggested");
    let (_, args, _) = crate::errcode::parse(hint).unwrap();
    let n: u32 = args[0].parse().unwrap();
    assert!(n < 131072);
    assert_eq!(fit(&spec(GB, Some(a.clone())), n, &m, LLAMA, Processor::Cpu).verdict, Verdict::Fits);
    let next = CTX_STEPS.iter().copied().find(|&c| c > n).unwrap();
    assert_ne!(fit(&spec(GB, Some(a)), next, &m, LLAMA, Processor::Cpu).verdict, Verdict::Fits, "the largest step that fits");
}

#[test]
fn the_own_engine_clamps_the_context_to_what_the_model_was_trained_for() {
    let a = Arch::dense("llama", 16, 8, 64, 4096);
    let r = fit(&spec(GB, Some(a.clone())), 32768, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!(r.kv_mb, 128, "4096 tokens x 32 KiB");
    assert!(has(&r, "err_fit_hint_ctx_clamped"));
    // llama.cpp is told the number as it is
    assert_eq!(fit(&spec(GB, Some(a)), 32768, &pc(16), LLAMA, Processor::Cpu).kv_mb, 1024);
}

#[test]
fn unknown_is_never_a_guess() {
    let r = fit(&spec(GB, None), 2048, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!((r.verdict, code(&r.reason).as_str()), (Verdict::Unknown, "err_fit_unknown_arch"));
    let mut mla = qwen05();
    mla.unsupported = Some("mla");
    let r = fit(&spec(GB, Some(mla)), 2048, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!((r.verdict, code(&r.reason).as_str()), (Verdict::Unknown, "err_fit_unknown_mla"));
    let r = fit(&spec(GB, Some(qwen05())), 2048, &pc(0), NATIVE, Processor::Cpu);
    assert_eq!((r.verdict, code(&r.reason).as_str()), (Verdict::Unknown, "err_fit_unknown_ram"));
    assert_eq!(r.needed_mb, 0, "no number is invented");
}

#[test]
fn a_table_estimate_says_so() {
    let r = fit(&spec(GB, Some(qwen05())), 2048, &pc(16), NATIVE, Processor::Cpu);
    assert!(has(&r, "err_fit_hint_table"), "Arch::dense is a table layout");
    let mut from_file = qwen05();
    from_file.source = "header";
    assert!(!has(&fit(&spec(GB, Some(from_file)), 2048, &pc(16), NATIVE, Processor::Cpu), "err_fit_hint_table"));
}

#[test]
fn gpu_versus_cpu() {
    let mut m = pc(16);
    m.gpu = Some(mx940());
    let a = llama1b();
    // 800 MiB + 64 KV + 100 = 964 <= 0.8 x 4096: auto goes to the GPU
    let r = fit(&spec(800 * MB, Some(a.clone())), 2048, &m, NATIVE, Processor::Auto);
    assert_eq!((r.memory, r.verdict), ("vram", Verdict::Fits));
    assert_eq!(r.available_mb, 3277);
    assert_eq!(code(&r.reason), "err_fit_gpu_fits");
    assert_eq!(fit(&spec(800 * MB, Some(a.clone())), 2048, &m, NATIVE, Processor::Cpu).memory, "ram");
    // 4 GiB does not fit in 4 GiB of video memory: automatic mode computes on the CPU (dividing it was slower, a68) and says why
    let r = fit(&spec(4 * GB, Some(a.clone())), 2048, &m, NATIVE, Processor::Auto);
    assert_eq!(r.memory, "ram");
    assert!(has(&r, "err_fit_hint_gpu_small") && !has(&r, "err_fit_hint_gpu_split"));
    // a card too small for two of its layers, or a model with its own forward pass: the CPU, and why
    m.gpu = Some(GpuPick { vram_mb: Some(512), ..mx940() });
    assert!(has(&fit(&spec(4 * GB, Some(a.clone())), 2048, &m, NATIVE, Processor::Auto), "err_fit_hint_gpu_small"));
    m.gpu = Some(mx940());
    let sc = Arch::dense("starcoder2", 30, 2, 128, 16384);
    assert!(has(&fit(&spec(4 * GB, Some(sc)), 2048, &m, NATIVE, Processor::Auto), "err_fit_hint_gpu_small"));
    // Granite without experts has no GPU path (its attention and residual scales are not in the dense shaders)
    let granite = Arch::dense("granite", 40, 8, 64, 131072);
    let r = fit(&spec(800 * MB, Some(granite)), 2048, &m, NATIVE, Processor::Gpu);
    assert!(r.memory == "ram" && has(&r, "err_fit_hint_gpu_unsupported"));
    // mixture-of-experts and Gemma 2 never go to the GPU of the own engine, even when forced
    let r = fit(&spec(800 * MB, Some(a.clone().moe())), 2048, &m, NATIVE, Processor::Gpu);
    assert_eq!(r.memory, "ram");
    assert!(has(&r, "err_fit_hint_gpu_unsupported"));
    let g2 = Arch::dense("gemma2", 26, 4, 256, 8192);
    assert_eq!(fit(&spec(800 * MB, Some(g2)), 2048, &m, NATIVE, Processor::Gpu).memory, "ram");
    // a model with an image or audio companion stays on the CPU in automatic mode
    let with_proj = ModelSpec { companion_bytes: 100 * MB, ..spec(800 * MB, Some(a.clone())) };
    let r = fit(&with_proj, 2048, &m, NATIVE, Processor::Auto);
    assert!(r.memory == "ram" && has(&r, "err_fit_hint_gpu_companion"));
    // forced GPU with unknown video memory: the figures are for the processor, and it says so
    m.gpu = Some(GpuPick { vram_mb: None, ..mx940() });
    let r = fit(&spec(800 * MB, Some(a.clone())), 2048, &m, NATIVE, Processor::Gpu);
    assert!(r.memory == "ram" && has(&r, "err_fit_hint_vram_unknown"));
    // a software renderer is not a GPU
    m.gpu = Some(GpuPick { software: true, ..mx940() });
    assert_eq!(fit(&spec(800 * MB, Some(a)), 2048, &m, NATIVE, Processor::Gpu).memory, "ram");
}

#[test]
fn automatic_mode_says_why_it_leaves_a_real_gpu_alone() {
    let mut m = pc(16);
    let a = llama1b();
    // an integrated GPU with a known memory figure: the reason is "integrated", not "does not fit" (which was wrong before)
    m.gpu = Some(GpuPick { name: "Intel HD 620".into(), vram_mb: Some(4096), discrete: false, software: false });
    let r = fit(&spec(800 * MB, Some(a.clone())), 2048, &m, NATIVE, Processor::Auto);
    assert!(r.memory == "ram" && has(&r, "err_fit_hint_gpu_integrated") && !has(&r, "err_fit_hint_gpu_small"));
    // forced GPU on the same adapter uses it
    assert_eq!(fit(&spec(800 * MB, Some(a.clone())), 2048, &m, NATIVE, Processor::Gpu).memory, "vram");
    // a discrete GPU of unknown memory: automatic keeps the processor and says so
    m.gpu = Some(GpuPick { vram_mb: None, ..mx940() });
    let r = fit(&spec(800 * MB, Some(a)), 2048, &m, NATIVE, Processor::Auto);
    assert!(r.memory == "ram" && has(&r, "err_fit_hint_vram_unknown_auto"));
}

#[test]
fn the_gpu_rule_is_the_one_of_gpu_choose() {
    use crate::gpu::{choose::*, discovery::*};
    let adapter = |discrete: bool, software: bool| AdapterReport {
        name: "X".into(),
        vendor_id: 0,
        vendor: "x".into(),
        device_id: 0,
        device_type: if discrete { "discrete" } else { "integrated" }.into(),
        backend: "Vulkan".into(),
        driver: String::new(),
        driver_info: String::new(),
        software,
        limits: LimitsReport { max_buffer_size: 1, max_storage_buffer_binding_size: 1, max_compute_workgroup_size_x: 1, max_compute_workgroup_size_y: 1, max_compute_workgroup_size_z: 1, max_compute_invocations_per_workgroup: 1, max_compute_workgroups_per_dimension: 1, max_compute_workgroup_storage_size: 1, min_subgroup_size: 0, max_subgroup_size: 0 },
        features: FeaturesReport { shader_f16: false, subgroup: false },
    };
    for mode in ["auto", "gpu", "cpu"] {
        for (discrete, software) in [(true, false), (false, false), (true, true)] {
            for vram in [None, Some(4096u64)] {
                for need_mb in [500u64, 3000, 3500, 5000] {
                    let ad = [adapter(discrete, software)];
                    let mem = |_: &AdapterReport| vram;
                    let want = matches!(choose(mode, "best", &ad, &mem, need_mb * MB), Choice::Gpu { .. });
                    let pick = GpuPick { name: "X".into(), vram_mb: vram, discrete, software };
                    let got = native_on_gpu(Processor::parse(mode), &pick, need_mb as f64);
                    assert_eq!(got, want, "mode={mode} discrete={discrete} software={software} vram={vram:?} need={need_mb}");
                }
            }
        }
    }
}

#[test]
fn llama_cpp_with_layers_on_the_gpu_splits_the_memory() {
    let mut m = pc(16);
    m.gpu = Some(mx940());
    let a = llama1b(); // 16 layers
    // 8 of 16 layers: half of 2 GiB + half of the KV (64 MiB) + 300 = 1024 + 32 + 300 = 1356 of 3277
    let r = fit(&spec(2 * GB, Some(a.clone())), 2048, &m, EngineKind::Llama { gpu_layers: 8 }, Processor::Auto);
    assert_eq!(r.memory, "vram");
    assert_eq!((r.weights_mb, r.kv_mb, r.overhead_mb, r.needed_mb), (1024, 32, 300, 1356));
    assert!(has(&r, "err_fit_hint_gpu_layers"));
    let r = fit(&spec(2 * GB, Some(a.clone())), 2048, &m, EngineKind::Llama { gpu_layers: 99 }, Processor::Auto);
    assert_eq!((r.weights_mb, r.kv_mb), (2048, 64), "more layers than the model has: everything");
    assert!(!has(&r, "err_fit_hint_gpu_layers"));
    assert_eq!(fit(&spec(2 * GB, Some(a)), 2048, &m, LLAMA, Processor::Auto).memory, "ram", "zero layers: the processor");
}

#[test]
fn the_processor_memory_can_still_be_the_limit_on_a_gpu_machine() {
    let mut m = Machine { ram_total_mb: 2048, ram_available_mb: None, gpu: Some(GpuPick { vram_mb: Some(24_000), ..mx940() }), reserved_mb: 0 };
    // 2 GB computer: usable RAM 1229. The own GPU path wants 0.25 x 3000 + 300 = 1050 (85%): tight although the card is huge
    let r = fit(&spec(3000 * MB, Some(llama1b())), 2048, &m, NATIVE, Processor::Gpu);
    assert_eq!((r.memory, r.verdict), ("vram", Verdict::Tight), "{r:?}");
    assert!(has(&r, "err_fit_hint_gpu_ram"));
    m.ram_total_mb = 1024;
    assert_eq!(fit(&spec(3000 * MB, Some(llama1b())), 2048, &m, NATIVE, Processor::Gpu).verdict, Verdict::NoFit);
}

#[test]
fn reserved_memory_of_the_other_parts_is_taken_from_what_is_available() {
    let base = usable_ram_mb(&pc(16));
    let m = Machine { reserved_mb: 4000, ..pc(16) };
    assert!((base - usable_ram_mb(&m) - 4000.0).abs() < 1e-6);
    assert!(has(&fit(&spec(GB, Some(llama1b())), 2048, &m, NATIVE, Processor::Cpu), "err_fit_hint_reserved"));
}

#[test]
fn extra_requests_cost_what_the_slot_plan_says() {
    let a = llama1b();
    for setting in ["1", "2", "4", "8", "99"] {
        let plan = crate::parallel::slots_plan(&crate::parallel::SlotsInput { setting, ram_total_mb: 1 << 20, ram_available_mb: None, model_bytes: GB, kv_bytes_per_token: a.kv_bytes_per_token_full(), ctx: 4096, cpu_threads: 8, gpu: crate::parallel::Gpu::None, reserved_mb: 0 });
        assert_eq!(slots_extra_mb(setting, &a, 4096), plan.extra_mb(), "setting {setting}");
    }
    assert_eq!(slots_extra_mb("auto", &a, 4096), 0, "an automatic number never decides the verdict");
}

#[test]
fn split_models_are_summed() {
    assert_eq!(split_name("Big-Q4_K_M-00001-of-00003.gguf"), Some(("Big-Q4_K_M".to_string(), 3)));
    assert_eq!(split_name("plain.gguf"), None);
    assert_eq!(split_name("x-1-of-3.gguf"), None);
    let dir = std::env::temp_dir().join(format!("buriti-fit-split-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (i, n) in [100usize, 200, 300].iter().enumerate() {
        std::fs::write(dir.join(format!("m-{:05}-of-00003.gguf", i + 1)), vec![0u8; *n]).unwrap();
    }
    assert_eq!(weights_bytes_of(&dir.join("m-00001-of-00003.gguf")), 600);
    std::fs::write(dir.join("single.gguf"), vec![0u8; 50]).unwrap();
    assert_eq!(weights_bytes_of(&dir.join("single.gguf")), 50);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_table_row_belongs_to_a_catalog_entry_and_is_consistent() {
    for r in crate::fit_data::ROWS {
        assert!(crate::catalog::find(r.id).is_some(), "row for an unknown id {}", r.id);
        // a row with explicit K+V elements per kind of layer (Gemma 4, D248) carries its window without a layer count
        assert!(r.local_layers <= r.layers && ((r.local_layers == 0) == (r.window == 0) || r.kv_local_el > 0), "{}", r.id);
        assert!(["header", "config"].contains(&r.src), "{}", r.id);
        let a = crate::fit_data::row_for(r.id).unwrap();
        assert_eq!(a.layers, r.layers);
        assert!(a.kv_bytes_per_token_full() > 0);
    }
    let ids: std::collections::HashSet<_> = crate::fit_data::ROWS.iter().map(|r| r.id).collect();
    assert_eq!(ids.len(), crate::fit_data::ROWS.len(), "duplicate rows");
}

/// Gemma 4 rows (D248): the K+V bytes per token of the layers that keep a cache must equal the arithmetic of the study (section 5.2: E2B 18,432,
/// E4B 57,344, 12B 344,064 bytes per token at full context) and the memory check must see the sliding window of the own engine.
#[test]
fn gemma4_rows_carry_the_kv_sizes_of_the_study() {
    for (id, bytes, window) in [("gemma4-e2b", 18_432u64, 512u32), ("gemma4-e4b", 57_344, 512), ("gemma4-12b", 344_064, 1024)] {
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("no row for {id}"));
        assert_eq!(a.name, "gemma4");
        assert_eq!((a.kv_full + a.kv_local) * 2, bytes, "{id}: K+V bytes per token");
        assert_eq!(a.window, window, "{id}");
        assert!(a.kv_local > 0 && a.kv_full > 0, "{id}");
    }
}

/// Table rows read from headers must equal what the Gguf reader gives for the same file (only when the test folder exists).
#[test]
fn header_rows_equal_the_files_they_came_from() {
    let dir = std::path::Path::new("models-dir-for-diagnostics");
    let mut checked = 0;
    for r in crate::fit_data::ROWS.iter().filter(|r| r.src == "header") {
        let Some(e) = crate::catalog::find(r.id) else { continue };
        let p = dir.join(e.file);
        if !p.is_file() {
            continue;
        }
        let row = crate::fit_data::row_for(r.id).unwrap();
        let f = arch_of_file(&p).expect("readable header");
        assert_eq!((f.layers, f.kv_full, f.kv_local, f.window, f.moe, f.ctx_train), (row.layers, row.kv_full, row.kv_local, row.window, row.moe, row.ctx_train), "{}", r.id);
        checked += 1;
    }
    eprintln!("header rows compared with the files: {checked}");
}

/// What the page recommends today (`recommended()` in index.html: chat models only, `min_ram_gb <= ram / 2`, a size cap by threads, not
/// non-commercial) must never be a model that does not fit the machine, for the default context of 2048.
#[test]
fn what_the_page_recommends_today_never_becomes_no_fit() {
    for (ram_gb, threads) in [(4u64, 4u32), (8, 4), (8, 8), (16, 4), (16, 8), (32, 16), (64, 32)] {
        let cap = if threads <= 4 { 1.2e9 } else if threads <= 8 { 2.2e9 } else { 1e13 };
        let ok: Vec<_> = crate::catalog::CATALOG.iter().filter(|e| !e.coding && !e.embedding && crate::catalog::mmproj_for(e.id).is_none() && e.min_ram_gb as f64 <= ram_gb as f64 / 2.0 && (e.size as f64) <= cap && !e.non_commercial).collect();
        let Some(pick) = ok.iter().max_by_key(|e| e.size) else { continue };
        for engine in [NATIVE, LLAMA] {
            let r = fit(&ModelSpec::of_catalog(pick, std::path::Path::new("Z:\\none")), 2048, &pc(ram_gb), engine, Processor::Cpu);
            assert_ne!(r.verdict, Verdict::NoFit, "{} on {ram_gb} GB would be recommended and does not fit: {r:?}", pick.id);
        }
    }
}

/// A catalog entry without a row answers "unknown" (never a guess); the entries with a row never do.
#[test]
fn catalog_entries_without_data_are_unknown_not_guessed() {
    let none = std::path::Path::new("Z:\none");
    let mut missing = vec![];
    for e in crate::catalog::CATALOG {
        let r = fit(&ModelSpec::of_catalog(e, none), 2048, &pc(64), NATIVE, Processor::Cpu);
        if crate::fit_data::row_for(e.id).is_none() {
            missing.push(e.id);
            assert_eq!(r.verdict, Verdict::Unknown, "{}", e.id);
        } else {
            assert_ne!(r.verdict, Verdict::Unknown, "{}", e.id);
        }
    }
    eprintln!("catalog entries without a layout row: {missing:?}");
}

// ------------------------------------------------------------------------------------------------ models added to the own engine on 2026-12-06
// The metadata below are the REAL header numbers read (data only) from the GGUF files: Qwen3.5-27B, Qwen3.5-35B-A3B and Qwen3-Next-80B-A3B
// (unsloth Q4_K_M headers, a local folder of header files), GLM-OCR Q8_0, bge-m3 Q8_0 and EmbeddingGemma 300M Q8_0 (a local models folder).

fn header(arch: &str, kvs: &[(&str, u64)]) -> Arch {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S(arch.to_string()));
    for (k, v) in kvs {
        meta.insert(format!("{arch}.{k}"), Value::U(*v));
    }
    let g = Gguf::from_parts(meta, Default::default(), Vec::new());
    arch_from_gguf(&g).expect("layout")
}

fn q35_moe_35b() -> Arch {
    header("qwen35moe", &[("block_count", 40), ("context_length", 262144), ("embedding_length", 2048), ("attention.head_count", 16), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("expert_count", 256), ("expert_used_count", 8), ("expert_feed_forward_length", 512), ("expert_shared_feed_forward_length", 512), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 32), ("ssm.inner_size", 4096), ("full_attention_interval", 4)])
}

#[test]
fn qwen35_moe_35b_a3b_keeps_a_kv_cache_in_one_layer_of_four_and_a_state_in_the_rest() {
    let a = q35_moe_35b();
    assert_eq!((a.name.as_str(), a.layers, a.moe, a.ctx_train, a.source), ("qwen35moe", 40, true, 262144, "header"));
    // 10 layers with full attention (layers 3, 7, ..., 39) x 2 kv heads x (256 + 256)
    assert_eq!(a.kv_full, 10 * 2 * 512);
    assert_eq!(a.kv_local, 0);
    // 30 Gated DeltaNet layers x (32 x 128 x 128 + conv_dim 8192 x 3) f32; conv_dim = 2 x 128 x 16 + 128 x 32
    assert_eq!(a.state_bytes, 30 * (32 * 128 * 128 + 8192 * 3) * 4);
    assert_eq!(a.state_bytes, 65_863_680);
    // the own engine: f16 cache of 10240 elements per token + the live state and one checkpoint of it (D167)
    assert_eq!(kv_bytes(&a, 4096, NATIVE), 10240 * 4096 * 2 + 2 * 65_863_680);
    // llama.cpp: one copy of the state
    assert_eq!(kv_bytes(&a, 4096, LLAMA), 10240 * 4096 * 2 + 65_863_680);
    // it is a mixture of experts: the hint says so, and the own engine keeps it off the GPU
    let f = fit(&spec(22 * GB, Some(a)), 4096, &Machine { gpu: Some(mx940()), ..pc(64) }, NATIVE, Processor::Auto);
    assert!(has(&f, "err_fit_hint_moe") && has(&f, "err_fit_hint_gpu_unsupported"), "{:?}", f.hints);
    assert_eq!(f.memory, "ram");
}

#[test]
fn qwen3_next_80b_a3b_has_no_interval_key_and_uses_four_like_the_engine() {
    // the real Qwen3-Next header has no `full_attention_interval` (nor `rope.dimension_sections`); the engine reads 4 then
    let a = header("qwen3next", &[("block_count", 48), ("context_length", 262144), ("embedding_length", 2048), ("feed_forward_length", 5120), ("attention.head_count", 16), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("expert_count", 512), ("expert_used_count", 10), ("expert_feed_forward_length", 512), ("expert_shared_feed_forward_length", 512), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 32), ("ssm.inner_size", 4096)]);
    assert_eq!((a.layers, a.moe), (48, true));
    assert_eq!(a.kv_full, 12 * 2 * 512, "12 of the 48 layers use attention");
    assert_eq!(a.state_bytes, 36 * (32 * 128 * 128 + 8192 * 3) * 4);
    assert_eq!(a.state_bytes, 79_036_416);
    // 4 GiB context in the own engine: 12288 x 4096 x 2 bytes + two copies of the state
    assert_eq!(kv_bytes(&a, 4096, NATIVE), 12288 * 4096 * 2 + 2 * 79_036_416);
    // a 45 GB file does not fit a 16 GB computer, with the hint about reading from disk
    let f = fit(&spec(45 * GB, Some(a)), 4096, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!(f.verdict, Verdict::NoFit);
    assert!(has(&f, "err_fit_hint_mmap"), "{:?}", f.hints);
}

#[test]
fn qwen35_dense_27b_keeps_its_state_estimate() {
    // 64 layers, 48 value heads: 16 attention layers x 4 kv heads x 512, 48 recurrent layers x (48 x 128 x 128 + 10240 x 3) f32
    let a = header("qwen35", &[("block_count", 64), ("context_length", 262144), ("embedding_length", 5120), ("feed_forward_length", 17408), ("attention.head_count", 24), ("attention.head_count_kv", 4), ("attention.key_length", 256), ("attention.value_length", 256), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 48), ("ssm.inner_size", 6144), ("full_attention_interval", 4)]);
    assert_eq!((a.kv_full, a.moe), (16 * 4 * 512, false));
    assert_eq!(a.state_bytes, 48 * (48 * 128 * 128 + 10240 * 3) * 4);
    assert_eq!(a.state_bytes, 156_893_184);
}

#[test]
fn glm_ocr_does_not_count_the_prediction_head_block() {
    // 17 blocks in the file, `nextn_predict_layers = 1`: the engine runs 16 and gives the last one no cache
    let a = header("glm4", &[("block_count", 17), ("context_length", 131072), ("embedding_length", 1536), ("feed_forward_length", 4608), ("attention.head_count", 16), ("attention.head_count_kv", 8), ("attention.key_length", 128), ("attention.value_length", 128), ("nextn_predict_layers", 1)]);
    assert_eq!((a.layers, a.kv_full, a.act_per_token), (16, 16 * 8 * 256, 0));
    // the same figures as the table row (so the estimate does not change when the file is downloaded)
    let row = crate::fit_data::row_for("glm-ocr").unwrap();
    assert_eq!((row.layers, row.kv_full, row.ctx_train), (a.layers, a.kv_full, a.ctx_train));
    // a file without the key is counted as it is
    assert_eq!(header("glm4", &[("block_count", 17), ("embedding_length", 1536), ("attention.head_count", 16), ("attention.head_count_kv", 8), ("attention.key_length", 128)]).layers, 17);
    // GLM-OCR has 3D rotary positions: the own GPU path refuses it, so the estimate is for the processor
    let f = fit(&spec(GB, Some(a)), 2048, &Machine { gpu: Some(mx940()), ..pc(16) }, NATIVE, Processor::Auto);
    assert!(has(&f, "err_fit_hint_gpu_unsupported"), "{:?}", f.hints);
}

fn bge_m3() -> Arch {
    header("bert", &[("block_count", 24), ("context_length", 8192), ("embedding_length", 1024), ("feed_forward_length", 4096), ("attention.head_count", 16)])
}
fn embedding_gemma() -> Arch {
    header("gemma-embedding", &[("block_count", 24), ("context_length", 2048), ("embedding_length", 768), ("feed_forward_length", 1152), ("attention.head_count", 3), ("attention.head_count_kv", 1), ("attention.key_length", 256), ("attention.value_length", 256), ("attention.sliding_window", 512)])
}

#[test]
fn encoders_of_the_own_engine_cost_their_working_buffers_not_a_cache() {
    // bert: x, y, q, k, v, ctx, o (7 x 1024) + the feed-forward h (4096) f32 per token
    let b = bge_m3();
    assert_eq!(b.act_per_token, 7 * 1024 + 4096);
    assert_eq!(kv_bytes(&b, 8192, NATIVE), 11264 * 8192 * 4);
    // it grows with the length of the input only, never with generation: half the length, half the memory
    assert_eq!(kv_bytes(&b, 4096, NATIVE) * 2, kv_bytes(&b, 8192, NATIVE));
    // llama.cpp keeps the estimate of a cache (24 x 16 x 128 elements per token): not claimed to be smaller there
    assert_eq!(kv_bytes(&b, 8192, LLAMA), 24 * 16 * 128 * 8192 * 2);
    // gemma-embedding: x, xn, o, out (4 x 768) + q, ctx (2 x 3 x 256) + k, v (2 x 1 x 256) + gate, up (2 x 1152)
    let g = embedding_gemma();
    assert_eq!(g.act_per_token, 4 * 768 + 2 * 3 * 256 + 2 * 256 + 2 * 1152);
    assert_eq!(g.act_per_token, 7424);
    // layers 5, 11, 17, 23 are global, 20 slide with a window of 512 (pattern 6, as the engine)
    assert_eq!((g.kv_full, g.kv_local, g.window), (4 * 512, 20 * 512, 512));
    // the own engine never goes beyond the 2048 the model was trained for
    let f = fit(&spec(320 * MB, Some(g.clone())), 8192, &pc(8), NATIVE, Processor::Cpu);
    assert_eq!(f.kv_mb, (7424u64 * 2048 * 4).div_ceil(MB));
    assert_eq!(f.verdict, Verdict::Fits);
    // an encoder is never offered the GPU of the own engine
    let f = fit(&spec(320 * MB, Some(g)), 2048, &Machine { gpu: Some(mx940()), ..pc(16) }, NATIVE, Processor::Auto);
    assert!(has(&f, "err_fit_hint_gpu_unsupported") && f.memory == "ram", "{:?}", f.hints);
}

#[test]
fn table_rows_of_the_new_models_equal_what_their_headers_give() {
    for (id, h) in [("bge-m3", bge_m3()), ("bge-reranker-v2-m3", bge_m3()), ("embeddinggemma-300m", embedding_gemma())] {
        let row = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("no row for {id}"));
        assert_eq!((row.layers, row.kv_full, row.kv_local, row.window, row.ctx_train, row.act_per_token, row.moe), (h.layers, h.kv_full, h.kv_local, h.window, h.ctx_train, h.act_per_token, h.moe), "{id}");
        assert_eq!(kv_bytes(&row, 2048, NATIVE), kv_bytes(&h, 2048, NATIVE), "{id}");
    }
    // Qwen3.5 2B (hybrid, in the table since D172) against its real header
    let a = header("qwen35", &[("block_count", 24), ("context_length", 262144), ("embedding_length", 2048), ("attention.head_count", 8), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 16), ("ssm.inner_size", 2048), ("full_attention_interval", 4)]);
    let row = crate::fit_data::row_for("qwen3.5-2b").unwrap();
    assert_eq!((row.kv_full, row.state_bytes, row.ctx_train), (a.kv_full, a.state_bytes, a.ctx_train));
}

// ------------------------------------------------------------------------------------------------ the 8-bit KV cache (D198)

/// With `kv_type = "q8_0"` the own engine keeps 34 bytes per 32 values instead of 64: the plan must say 34/64 of the f16 cache, for the
/// own engine only, and the f16 plan must stay exactly what it was.
#[test]
fn the_8_bit_kv_cache_is_planned_at_34_over_64() {
    let (q, l) = (qwen05(), llama1b());
    for a in [&q, &l] {
        let f16 = kv_bytes(a, 8192, NATIVE);
        let q8 = kv_bytes(&a.clone().with_kv_type("q8_0"), 8192, NATIVE);
        assert_eq!(q8, f16 * 34 / 64, "exactly the block size ratio");
        assert_eq!(a.clone().with_kv_type("q8_0").kv_bytes_per_token_full(), a.kv_bytes_per_token_full() * 34 / 64);
        // the default, an unknown value and any other spelling of f16 change nothing
        for v in ["f16", "", "q4_1", "Q8"] {
            assert_eq!(kv_bytes(&a.clone().with_kv_type(v), 8192, NATIVE), f16, "kv_type {v:?}");
        }
        // llama.cpp has no 8-bit cache here: its plan stays f16 even when the flag is on
        assert_eq!(kv_bytes(&a.clone().with_kv_type("q8_0"), 8192, LLAMA), kv_bytes(a, 8192, LLAMA));
    }
    // the spelling the engine accepts (`kvq8::is_q8`: trimmed, any case)
    assert!(qwen05().with_kv_type(" Q8_0 ").kv_q8);
    // Qwen2.5 0.5B at 2048: 24 MiB f16 -> 12.75 MiB
    assert_eq!(kv_bytes(&qwen05().with_kv_type("q8_0"), 2048, NATIVE), 24 * MB * 34 / 64);
}

/// The 4-bit cache (experimental): 18 bytes per 32 values instead of 64, under the same rule as the 8-bit one; choosing one type
/// leaves the other, and a plan already in 4 bits gets no advice to use 8.
#[test]
fn a70_kvq4_the_4_bit_cache_is_planned_at_18_over_64() {
    let a = llama1b();
    let q = a.clone().with_kv_type("q4_0");
    assert!(q.kv_q4 && !q.kv_q8);
    assert_eq!(kv_bytes(&q, 8192, NATIVE), kv_bytes(&a, 8192, NATIVE) * 18 / 64);
    assert_eq!(kv_bytes(&q, 8192, LLAMA), kv_bytes(&a, 8192, LLAMA));
    let back = q.clone().with_kv_type("q8_0");
    assert!(back.kv_q8 && !back.kv_q4);
    let none = q.clone().with_kv_type("f16");
    assert!(!none.kv_q8 && !none.kv_q4);
    for no in [Arch::dense("phi3", 32, 8, 80, 4096), Arch::dense("qwen35", 8, 2, 256, 262144), Arch::dense("gpt-oss", 24, 8, 64, 131072)] {
        assert!(!no.with_kv_type("q4_0").kv_q4);
    }
    let f = fit(&spec(GB, Some(q.clone())), 8192, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!(f.kv_mb, 72, "256 MiB f16, 72 MiB in 4-bit blocks");
    for gb in 2..=8 {
        let r = fit(&spec(GB, Some(q.clone())), 131072, &pc(gb), NATIVE, Processor::Cpu);
        assert!(!r.hints.iter().any(|h| code(h) == "err_fit_hint_kv_q8"), "{gb} GB");
    }
}

/// The models that cannot use the 8-bit cache stay f16 in the plan: head_dim not a multiple of 32, Qwen3.5 and Qwen3-Next, gpt-oss,
/// encoders, and a layout whose head dimension is unknown.
#[test]
fn models_that_cannot_use_the_8_bit_cache_stay_f16_in_the_plan() {
    let stays = |a: Arch| {
        let f16 = kv_bytes(&a, 4096, NATIVE);
        let p = a.with_kv_type("q8_0");
        assert!(!p.kv_q8);
        assert_eq!(kv_bytes(&p, 4096, NATIVE), f16);
    };
    stays(Arch::dense("phi3", 32, 8, 80, 4096)); // 80 is not a multiple of 32
    stays(Arch::dense("qwen35", 8, 2, 256, 262144)); // recurrent layers
    stays(Arch::dense("qwen35moe", 8, 2, 256, 262144));
    stays(Arch::dense("qwen3next", 12, 2, 256, 262144));
    stays(Arch::dense("gpt-oss", 24, 8, 64, 131072));
    stays(Arch::dense("llama", 16, 8, 544, 4096)); // above the attention scratch
    stays(Arch::dense("gemma4", 35, 1, 512, 131072)); // Gemma 4 keeps the f16 cache
    stays(Arch { head_dim: 0, ..llama1b() }); // unknown
    stays(Arch { unsupported: Some("mla"), ..llama1b() });
    stays(Arch { act_per_token: 1000, ..llama1b() });
    // a head dimension of 96 or 128 or 256 does use it
    for hd in [32u32, 96, 128, 256] {
        assert!(Arch::dense("llama", 16, 8, hd, 4096).with_kv_type("q8_0").kv_q8, "head_dim {hd}");
    }
    // header layouts carry the head dimension: Gemma 3 (256) yes, Qwen3.5 header no
    let g = header("gemma3", &[("block_count", 26), ("context_length", 32768), ("embedding_length", 1152), ("attention.head_count", 4), ("attention.head_count_kv", 1), ("attention.key_length", 256), ("attention.sliding_window", 512)]);
    assert_eq!(g.head_dim, 256);
    assert!(g.with_kv_type("q8_0").kv_q8);
    let q = header("qwen35", &[("block_count", 24), ("context_length", 262144), ("embedding_length", 2048), ("attention.head_count", 8), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 16), ("ssm.inner_size", 2048), ("full_attention_interval", 4)]);
    assert_eq!(q.head_dim, 256);
    assert!(!q.with_kv_type("q8_0").kv_q8);
}

/// The verdict: on the processor the KV figure drops to 34/64 and the other figures do not move; on the GPU (its own f16 cache) the
/// figure stays; the extra requests cost what the 8-bit slot plan says.
#[test]
fn the_verdict_uses_the_8_bit_cache_only_where_it_applies() {
    let a = llama1b();
    let f = fit(&spec(GB, Some(a.clone())), 8192, &pc(16), NATIVE, Processor::Cpu);
    let q = fit(&spec(GB, Some(a.clone()).map(|a| a.with_kv_type("q8_0"))), 8192, &pc(16), NATIVE, Processor::Cpu);
    assert_eq!((f.kv_mb, q.kv_mb), (256, 136), "256 MiB f16, 136 MiB in 8-bit blocks");
    assert_eq!((f.weights_mb, f.overhead_mb), (q.weights_mb, q.overhead_mb));
    assert_eq!(f.needed_mb - q.needed_mb, 120);
    // llama.cpp is unchanged
    let l = fit(&spec(GB, Some(a.clone().with_kv_type("q8_0"))), 8192, &pc(16), LLAMA, Processor::Cpu);
    assert_eq!(l.kv_mb, 256);
    // on the video memory the own engine keeps its f16 cache
    let mut m = pc(16);
    m.gpu = Some(mx940());
    let g = fit(&spec(800 * MB, Some(a.clone().with_kv_type("q8_0"))), 2048, &m, NATIVE, Processor::Gpu);
    assert_eq!(g.memory, "vram");
    assert_eq!(g.kv_mb, fit(&spec(800 * MB, Some(a.clone())), 2048, &m, NATIVE, Processor::Gpu).kv_mb);
    // extra simultaneous requests: same arithmetic as the slot plan with the 8-bit bytes
    let a8 = a.clone().with_kv_type("q8_0");
    let plan = crate::parallel::slots_plan(&crate::parallel::SlotsInput { setting: "4", ram_total_mb: 1 << 20, ram_available_mb: None, model_bytes: GB, kv_bytes_per_token: a8.kv_bytes_per_token_full(), ctx: 4096, cpu_threads: 8, gpu: crate::parallel::Gpu::None, reserved_mb: 0 });
    assert_eq!(slots_extra_mb("4", &a8, 4096), plan.extra_mb());
    assert!(slots_extra_mb("4", &a8, 4096) < slots_extra_mb("4", &a, 4096));
}

/// The 8-bit cache is proposed exactly when it changes the verdict, and only where the own engine would use it.
#[test]
fn the_8_bit_cache_is_proposed_only_when_it_helps() {
    let a = llama1b();
    let says = |r: &FitResult| r.hints.iter().any(|h| code(h) == "err_fit_hint_kv_q8");
    let run = |a: &Arch, gb: u64, ctx: u32, e: EngineKind| fit(&spec(GB, Some(a.clone())), ctx, &pc(gb), e, Processor::Cpu);
    let q8 = a.clone().with_kv_type("q8_0");
    let rank = |v: Verdict| match v { Verdict::Fits => 2, Verdict::Tight => 1, _ => 0 };
    let (mut helped, mut useless) = (0, 0);
    for gb in 2..=16 {
        for ctx in [4096u32, 16384, 32768, 65536, 131072] {
            let (f, q) = (run(&a, gb, ctx, NATIVE), run(&q8, gb, ctx, NATIVE));
            let better = rank(q.verdict) > rank(f.verdict);
            assert_eq!(says(&f), better, "{gb} GB, {ctx} tokens: {:?} to {:?}", f.verdict, q.verdict);
            assert!(!says(&q), "already on");
            assert!(!says(&run(&a, gb, ctx, LLAMA)), "llama.cpp does not use this setting");
            helped += usize::from(better);
            useless += usize::from(!better && f.verdict != Verdict::Fits);
        }
    }
    assert!(helped > 0 && useless > 0, "the table must hold both cases: {helped} helped, {useless} short but not helped");
    // a model that cannot keep 8-bit blocks (head size) never gets the advice
    let mut odd = a.clone();
    odd.head_dim = 80;
    for gb in 2..=16 {
        assert!(!says(&run(&odd, gb, 131072, NATIVE)), "{gb} GB");
    }
}

// ------------------------------------------------------------------------------------------------ Qwen4-35B-A3B (qwen4exp), qx2 2026-12-13
// The numbers are the real first-shard header of unsloth/Qwen4-35B-A3B-GGUF UD-IQ1_S (data only).

fn qwen4_35b() -> Arch {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S("qwen4exp".to_string()));
    for (k, v) in [("block_count", 41u64), ("nextn_predict_layers", 1), ("context_length", 1048576), ("embedding_length", 2048), ("attention.head_count", 16), ("attention.head_count_kv", 2), ("attention.key_length", 256), ("attention.value_length", 256), ("expert_count", 256), ("expert_used_count", 8), ("expert_feed_forward_length", 512), ("expert_shared_feed_forward_length", 512), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 32), ("ssm.inner_size", 4096), ("full_attention_interval", 4), ("attention.indexer.key_length", 128)] {
        meta.insert(format!("qwen4exp.{k}"), Value::U(v));
    }
    // 40 trunk layers (a QSA layer every fourth) and the MTP layer, which is QSA too
    let ratios: Vec<Value> = (0..41).map(|i| Value::U(if (i + 1) % 4 == 0 || i == 40 { 4 } else { 0 })).collect();
    meta.insert("qwen4exp.attention.compress_ratios".to_string(), Value::A(ratios));
    arch_from_gguf(&Gguf::from_parts(meta, Default::default(), Vec::new())).expect("layout")
}

#[test]
fn qwen4_35b_a3b_counts_the_trunk_the_state_and_the_indexer_cache() {
    let a = qwen4_35b();
    // the MTP layer in the file (block_count 41) is not a layer of the own engine
    assert_eq!((a.name.as_str(), a.layers, a.moe, a.ctx_train, a.source), ("qwen4exp", 40, true, 1048576, "header"));
    // 10 QSA attention layers x (2 kv heads x (256 + 256) + the indexer's raw and pooled key of 128 values)
    assert_eq!(a.kv_full, 10 * (2 * 512 + 2 * 128));
    // 30 Gated DeltaNet layers, as the Qwen3.5 35B-A3B has them
    assert_eq!(a.state_bytes, 65_863_680);
    assert_eq!(a.head_dim, 256);
    // a 128k context in the own engine: the cache and the state
    assert_eq!(kv_bytes(&a, 131072, NATIVE), 12800 * 131072 * 2 + 2 * 65_863_680);
}

// ------------------------------------------------------------------------------------------------ Liquid LFM2 (round a21, header numbers written from the
// published LFM2.5-1.2B layout, not read from a real file): `head_count_kv` is an array with 0 for the gated short-convolution layers

fn lfm2_header() -> Arch {
    lfm2_header_of("lfm2", 0)
}

fn lfm2_header_of(name: &str, experts: u64) -> Arch {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    let u = |n: u64| Value::U(n);
    meta.insert("general.architecture".to_string(), Value::S(name.to_string()));
    if experts > 0 {
        meta.insert(format!("{name}.expert_count"), u(experts));
    }
    for (k, v) in [("block_count", 16u64), ("context_length", 128000), ("embedding_length", 2048), ("attention.head_count", 32), ("shortconv.l_cache", 3)] {
        meta.insert(format!("{name}.{k}"), u(v));
    }
    // attention in layers 2, 5, 8, 10, 12, 14 (6 of 16), 8 kv heads of 64
    let kv: Vec<Value> = (0..16usize).map(|i| u(if [2usize, 5, 8, 10, 12, 14].contains(&i) { 8 } else { 0 })).collect();
    meta.insert(format!("{name}.attention.head_count_kv"), Value::A(kv));
    arch_from_gguf(&Gguf::from_parts(meta, Default::default(), Vec::new())).expect("layout")
}

fn lfm2_header_with_window(window: u64) -> Arch {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    let u = |n: u64| Value::U(n);
    meta.insert("general.architecture".to_string(), Value::S("lfm2".to_string()));
    for (k, v) in [("block_count", 16u64), ("context_length", 128000), ("embedding_length", 2048), ("attention.head_count", 32), ("shortconv.l_cache", 3), ("attention.sliding_window", window)] {
        meta.insert(format!("lfm2.{k}"), u(v));
    }
    let kv: Vec<Value> = (0..16usize).map(|i| u(if [2usize, 5, 8, 10, 12, 14].contains(&i) { 8 } else { 0 })).collect();
    meta.insert("lfm2.attention.head_count_kv".to_string(), Value::A(kv));
    arch_from_gguf(&Gguf::from_parts(meta, Default::default(), Vec::new())).expect("layout")
}

/// A convolution layer costs state memory (n_embd x (l_cache - 1) f32 each) and no KV cache; an attention layer the other way round.
#[test]
fn lfm2_conv_layers_cost_state_and_no_kv() {
    let a = lfm2_header();
    assert_eq!((a.name.as_str(), a.layers, a.moe, a.source), ("lfm2", 16, false, "header"));
    assert_eq!(a.kv_full, 6 * 8 * (64 + 64), "only the 6 attention layers keep K and V");
    assert_eq!(a.kv_local, 0);
    assert_eq!(a.head_dim, 64);
    assert_eq!(a.state_bytes, 10 * 2048 * 2 * 4, "10 convolution layers x 2048 channels x (3 - 1) taps x 4 bytes");
    // the own engine: f16 cache + the live state and one checkpoint of it; llama.cpp one copy of the state
    assert_eq!(kv_bytes(&a, 4096, NATIVE), 6144 * 4096 * 2 + 2 * 163_840);
    assert_eq!(kv_bytes(&a, 4096, LLAMA), 6144 * 4096 * 2 + 163_840);
    // a longer context grows only the attention part; the state stays
    assert_eq!(kv_bytes(&a, 8192, NATIVE) - kv_bytes(&a, 4096, NATIVE), 6144 * 4096 * 2);
    // the own GPU path refuses it, and it cannot keep the 8-bit cache (the engine's `q35.is_some()` rule)
    assert!(own_gpu_refuses(&a));
    assert!(!crate::native::kvq8::eligible_arch("lfm2", 64));
    let p = a.clone().with_kv_type("q8_0");
    assert!(!p.kv_q8);
    // even with no state counted the architecture name alone keeps the GPU out
    assert!(own_gpu_refuses(&Arch { state_bytes: 0, ..a }));
}

/// An all-attention-looking array (no zeros) is not a convolution model: no state.
#[test]
fn lfm2_without_conv_layers_has_no_state() {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S("lfm2".to_string()));
    for (k, v) in [("block_count", 4u64), ("embedding_length", 256), ("attention.head_count", 4), ("attention.head_count_kv", 2), ("shortconv.l_cache", 3)] {
        meta.insert(format!("lfm2.{k}"), Value::U(v));
    }
    let a = arch_from_gguf(&Gguf::from_parts(meta, Default::default(), Vec::new())).expect("layout");
    assert_eq!((a.state_bytes, a.kv_full), (0, 4 * 2 * 128));
}

/// LFM2-MoE has the same conv and attention layers: the MoE flag comes from `expert_count`, the state and the cache are the dense ones, and the own GPU path refuses it.
#[test]
fn lfm2moe_layout_is_the_dense_one_plus_the_moe_flag() {
    let (d, m) = (lfm2_header(), lfm2_header_of("lfm2moe", 32));
    assert!(m.moe && !d.moe);
    assert_eq!((m.kv_full, m.state_bytes, m.head_dim), (d.kv_full, d.state_bytes, d.head_dim));
    assert_eq!(m.state_bytes, 10 * 2048 * 2 * 4);
    assert!(own_gpu_refuses(&m));
    assert!(!crate::native::kvq8::eligible_arch("lfm2moe", 64));
}

// ------------------------------------------------------------------------------------------------ Liquid LFM3 (round a21 s30): the numbers are the header of
// LiquidAI/LFM3-1.7B-GGUF (read over HTTP on 2026-12-18): 24 layers, 13 convolution layers (head_count_kv 0), 11 attention layers of 4 kv heads (5 of them sliding)

fn lfm3_header() -> Arch {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    let u = |n: u64| Value::U(n);
    meta.insert("general.architecture".to_string(), Value::S("lfm3".to_string()));
    for (k, v) in [("block_count", 24u64), ("context_length", 262144), ("embedding_length", 2048), ("feed_forward_length", 7680), ("attention.head_count", 16), ("attention.key_length", 128), ("attention.value_length", 128), ("rope.dimension_count", 128), ("attention.sliding_window", 256), ("shortconv.l_cache", 7)] {
        meta.insert(format!("lfm3.{k}"), u(v));
    }
    // head_count_kv = [0,0,4,0,4,0,4,...]: attention in the even layers from 2 on; sliding_window_pattern true in layers 4, 8, 12, 16, 20
    let kv: Vec<Value> = (0..24usize).map(|i| u(if i >= 2 && i % 2 == 0 { 4 } else { 0 })).collect();
    meta.insert("lfm3.attention.head_count_kv".to_string(), Value::A(kv));
    let swa: Vec<Value> = (0..24usize).map(|i| Value::B(i % 4 == 0 && i > 0)).collect();
    meta.insert("lfm3.attention.sliding_window_pattern".to_string(), Value::A(swa));
    arch_from_gguf(&Gguf::from_parts(meta, Default::default(), Vec::new())).expect("layout")
}

/// A24: the 5 sliding layers of the own engine keep a buffer of `window + chunk` rows (not the whole context), so the plan counts 6 global and 5 sliding attention layers;
/// the 13 convolution layers keep a state of `n_embd * (l_cache - 1)` f32 and no cache; the own GPU path and the 8-bit cache refuse the family.
#[test]
fn lfm3_layout_counts_the_cache_of_attention_layers_and_the_state_of_conv_layers() {
    let a = lfm3_header();
    assert_eq!((a.name.as_str(), a.layers, a.moe, a.source), ("lfm3", 24, false, "header"));
    assert_eq!(a.kv_full, 6 * 4 * (128 + 128), "6 global attention layers x 4 kv heads x (K + V of 128)");
    assert_eq!((a.kv_local, a.window), (5 * 4 * (128 + 128), 256), "5 sliding layers");
    assert_eq!(a.head_dim, 128);
    assert_eq!(a.state_bytes, 13 * 2048 * 6 * 4, "13 convolution layers x 2048 channels x (7 - 1) taps x 4 bytes");
    let ring = crate::native::model::gemma4::RING_CHUNK as u64;
    assert_eq!(kv_bytes(&a, 4096, NATIVE), (6144 * 4096 + 5120 * (256 + ring)) * 2 + 2 * 638_976);
    // inside the window the buffer is the whole context
    assert_eq!(kv_bytes(&a, 128, NATIVE), 11264 * 128 * 2 + 2 * 638_976);
    // llama.cpp keeps the window plus a batch in the sliding layers too
    assert_eq!(kv_bytes(&a, 4096, LLAMA), (6144 * 4096 + 5120 * (256 + SWA_BATCH)) * 2 + 638_976);
    // the table row says the same as the header
    let row = crate::fit_data::row_for("lfm3-1.7b").unwrap();
    assert_eq!((row.kv_full, row.kv_local, row.window, row.state_bytes), (a.kv_full, a.kv_local, a.window, a.state_bytes));
    // an LFM2 file with a window slides in every attention layer (A24); without the key nothing slides
    let w = lfm2_header_with_window(512);
    assert_eq!((w.kv_full, w.kv_local, w.window), (0, 6 * 8 * 128, 512));
    assert_eq!(lfm2_header().kv_local, 0);
    assert_eq!(kv_bytes(&w, 4096, NATIVE), (6144 * (512 + ring)) * 2 + 2 * 163_840);
    assert!(own_gpu_refuses(&a));
    assert!(!crate::native::kvq8::eligible_arch("lfm3", 128));
    assert!(!a.clone().with_kv_type("q8_0").kv_q8);
}

/// A40 (D491): a Clef GGUF has the architecture name "clef" (a Qwen3.5 backbone plus a decision head). The reader of a downloaded file must treat it like Qwen3.5:
/// an attention layer every `full_attention_interval`-th layer and a recurrent state in the others. The header numbers are those of Clef-Flash-Q4_K_M.gguf (2026-12-22).
#[test]
fn a40_clefcat_flash_header_counts_a_cache_in_one_layer_of_four_and_a_state_in_the_rest() {
    let a = header("clef", &[("block_count", 32), ("context_length", 262144), ("embedding_length", 4096), ("attention.head_count", 16), ("attention.head_count_kv", 4), ("attention.key_length", 256), ("attention.value_length", 256), ("ssm.conv_kernel", 4), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 32), ("ssm.inner_size", 4096), ("full_attention_interval", 4)]);
    assert_eq!((a.name.as_str(), a.layers, a.ctx_train, a.source), ("clef", 32, 262144, "header"));
    // 8 attention layers (3, 7, ..., 31) x 4 kv heads x (256 + 256)
    assert_eq!(a.kv_full, 8 * 4 * 512);
    // 24 Gated DeltaNet layers x (32 x 128 x 128 + conv_dim 8192 x 3) f32, the same recurrent state as the Qwen3.5 9B
    assert_eq!(a.state_bytes, 24 * (32 * 128 * 128 + 8192 * 3) * 4);
    assert_eq!(a.state_bytes, 52_690_944);
    // the catalog row (a model that is not downloaded yet) says the same as the header of the file
    let row = crate::fit_data::row_for("clef-flash").expect("a row");
    assert_eq!((row.layers, row.kv_full, row.state_bytes), (a.layers, a.kv_full, a.state_bytes));
    assert!(own_gpu_refuses(&a), "a recurrent model has no own GPU path");
}
