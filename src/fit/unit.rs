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
    assert_eq!((r.weights_mb, r.kv_mb, r.overhead_mb), (469, 24, OWN_BASE_MB as u64));
    assert_eq!(r.needed_mb, 469 + 24 + OWN_BASE_MB as u64);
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
    let at = |w_mb: f64| fit(&spec((w_mb * MB as f64) as u64, Some(a.clone())), 2048, &pc(16), NATIVE, Processor::Cpu);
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
    // 4 GiB does not fit in 4 GiB of video memory: automatic falls back to the CPU and says why
    let r = fit(&spec(4 * GB, Some(a.clone())), 2048, &m, NATIVE, Processor::Auto);
    assert_eq!(r.memory, "ram");
    assert!(has(&r, "err_fit_hint_gpu_small"));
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
        assert!(r.local_layers <= r.layers && (r.local_layers == 0) == (r.window == 0), "{}", r.id);
        assert!(["header", "config"].contains(&r.src), "{}", r.id);
        let a = crate::fit_data::row_for(r.id).unwrap();
        assert_eq!(a.layers, r.layers);
        assert!(a.kv_bytes_per_token_full() > 0);
    }
    let ids: std::collections::HashSet<_> = crate::fit_data::ROWS.iter().map(|r| r.id).collect();
    assert_eq!(ids.len(), crate::fit_data::ROWS.len(), "duplicate rows");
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
