//! Tests of `gpu::fast`. The pure ones and the naga validation run everywhere; the numbers run on the software adapter for a few formats and, in
//! the `#[ignore]` tests, on a real GPU for all of them (`BURITI_TEST_ADAPTER=<selector>`, default best).

use super::*;

fn cand(name: &str, ms: Option<f64>) -> Cand {
    Cand { name: name.into(), ms, note: String::new() }
}

#[test]
fn a_variant_must_be_clearly_faster_to_win() {
    let p = |v: &[Option<f64>]| pick(&v.iter().enumerate().map(|(i, t)| cand(&i.to_string(), *t)).collect::<Vec<_>>());
    assert_eq!(p(&[Some(1.0), Some(0.98), Some(1.2)]), 0, "2% is noise");
    assert_eq!(p(&[Some(1.0), Some(0.9), Some(0.8), Some(0.85)]), 2);
    assert_eq!(p(&[Some(1.0), None, Some(1.1)]), 0, "a variant without a time never wins");
    assert_eq!(p(&[Some(1.0), None, Some(0.5)]), 2);
    assert_eq!(p(&[None, Some(0.1)]), 0, "nothing to compare with: the plain kernel stays");
    assert_eq!(p(&[Some(1.0), Some(f64::NAN), Some(0.0), Some(f64::INFINITY)]), 0);
    assert_eq!(p(&[]), 0);
}

#[test]
fn a_switch_turns_its_kind_off() {
    std::env::set_var("BURITI_TEST_A68_GPUFAST_OFF", "1");
    assert!(switched_off("BURITI_TEST_A68_GPUFAST_OFF"));
    assert!(!switched_off("BURITI_TEST_A68_GPUFAST_NOT_SET"));
}

fn point(kind: &str, variant: &str, value: f64, ok: bool) -> FastPoint {
    FastPoint { kind: kind.into(), format: "Q4_K".into(), rows: 8, cols: 256, variant: variant.into(), value, unit: "GB/s".into(), err: 1e-7, ok, note: String::new() }
}

#[test]
fn the_bench_reports_what_ran_and_what_did_not() {
    let mut points = vec![point("matvec", "plain", 10.0, true), point("matvec", "u8", 15.0, true), point("matvec", "f16x", 99.0, false), point("matvec", "sg", 0.0, false)];
    points[3].note = "no subgroups on this adapter".into();
    points.push(point("fused", "separate", 20.0, true));
    points.push(point("prefill", "all", 0.0, false));
    let b = FastBench { adapter: "GPU \u{e9}".into(), backend: "Vulkan".into(), choices: best_of(&points), points, ..Default::default() };
    assert_eq!(b.choices.len(), 2, "{:?}", b.choices);
    assert!(b.choices[0].contains("u8 15.00 GB/s (1.50x of plain)"), "a variant outside the tolerance must not win: {:?}", b.choices);
    let l = b.lines();
    assert!(l.iter().all(|s| s.is_ascii()), "{l:?}");
    let sg = l.iter().find(|s| s.contains(" sg ")).unwrap();
    assert!(sg.contains("not run") && sg.contains("no subgroups") && !sg.contains("0.00"), "{sg}");
    let back: FastBench = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
    assert_eq!(back, b);
}

#[test]
fn the_report_names_the_adapter_the_candidates_and_the_choice() {
    begin_report("Card \u{2122}".into(), "Vulkan, f16 no, subgroup yes".into());
    add_entry(&Entry { what: "matvec Q4_K long rows".into(), cands: vec![cand("plain", Some(1.0)), cand("u8", Some(0.5)), Cand::refused("sg_u8", "switched off".into())], choice: "u8".into() });
    let r = report();
    assert!(r.is_ascii() && r.contains("Card ?") && r.contains("chose u8; plain 1.000 ms, u8 0.500 ms, sg_u8 (switched off)"), "{r}");
    let l = log_line().unwrap();
    assert!(l.starts_with("[native] GPU kernels: ") && l.lines().count() == 1 && l.contains("matvec Q4_K long rows = u8"), "{l}");
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::super::gpu_side::*;
    use crate::gpu::device::{open_serialized, Caps, GpuDevice, TestGpu};
    use crate::gpu::gemm::GemmKernel;
    use crate::gpu::matvec::{upload_matrix, GpuMatrix, MvKernel};
    use crate::gpu::pack::{self, ALL_FORMATS, TOL};
    use crate::gpu::select::AdapterSelector;
    use crate::native::gguf::Dtype;

    fn gemm_names(d: Dtype) -> Vec<String> {
        let mut v = vec!["plain".to_string(), "nz".to_string()];
        if d != Dtype::F32 {
            for n in &GEMM_VARIANTS[1..] {
                v.push(n.to_string());
                v.push(format!("{n}_wide"));
            }
        }
        v
    }

    fn mv_names(d: Dtype) -> Vec<&'static str> {
        let v = mv_variants(d, true);
        assert!(auto_mv(d, v.contains(&"lanes")).iter().all(|n| v.contains(n)), "{}: a variant is chosen that the bench does not measure", pack::name(d));
        v
    }

    // ---------------------------------------------------------------- naga, no GPU

    /// Parses, validates and translates a shader with the compiler inside wgpu, for the backends this platform is built with.
    fn validate(src: &str, what: &str) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{what}: {}\n{src}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src)));
        #[cfg(any(windows, target_os = "linux"))]
        {
            let o = naga::back::spv::Options { lang_version: (1, 3), ..Default::default() };
            let words = naga::back::spv::write_vec(&module, &info, &o, None).unwrap_or_else(|e| panic!("{what}: SPIR-V: {e}"));
            assert!(words.len() > 100, "{what}: empty SPIR-V");
        }
        #[cfg(windows)]
        {
            let o = naga::back::hlsl::Options { shader_model: naga::back::hlsl::ShaderModel::V6_2, ..Default::default() };
            let po = naga::back::hlsl::PipelineOptions::default();
            let mut text = String::new();
            naga::back::hlsl::Writer::new(&mut text, &o, &po).write(&module, &info, None).unwrap_or_else(|e| panic!("{what}: HLSL: {e}"));
            assert!(text.contains("numthreads"), "{what}: HLSL without an entry point");
        }
        #[cfg(target_os = "macos")]
        {
            let o = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            let (text, _) = naga::back::msl::write_string(&module, &info, &o, &Default::default()).unwrap_or_else(|e| panic!("{what}: MSL: {e}"));
            assert!(text.contains("kernel void"), "{what}: MSL without an entry point");
        }
    }

    #[test]
    fn every_variant_is_a_valid_shader_on_every_backend() {
        for d in ALL_FORMATS {
            for n in gemm_names(d) {
                let k = gemm_kernel(d, &n).unwrap();
                assert!(!k.wgsl.lines().any(|l| !l.trim_start().starts_with("//") && ["@X@", "@Y@", "@TM@", "@WY@", "@WN@", "@STEP@", "@APPLY@"].iter().any(|m| l.contains(m))), "{} {n}: an unreplaced marker", pack::name(d));
                validate(&k.wgsl, &format!("prefill {} {n}", pack::name(d)));
            }
            for n in mv_names(d) {
                validate(&mv_kernel(d, n).unwrap().wgsl, &format!("matvec {} {n}", pack::name(d)));
            }
        }
    }

    /// The kernel with matrix instructions: valid for every format (Metal text on a Mac; the numbers need an Apple GPU, `--gpu-fast` proves them),
    /// refused without the feature, and its load of the activations covers the 64 x 16 of the tile exactly once.
    #[test]
    fn a69_the_matrix_kernel_is_valid_and_needs_the_feature() {
        use wgpu::naga;
        let metal = Caps { coop_matrix: true, ..caps(1024, 32768, true, true) };
        for d in ALL_FORMATS.into_iter().filter(|d| *d != Dtype::F32) {
            for n in COOP_VARIANTS {
                let k = gemm_kernel(d, n).unwrap();
                assert!(!k.wgsl.contains("@INIT@") && !k.wgsl.contains("@STEP@") && !k.wgsl.contains("@STORE@") && !k.wgsl.contains("@LA@") && !k.wgsl.contains("(@Y@)"));
                let module = naga::front::wgsl::parse_str(&k.wgsl).unwrap_or_else(|e| panic!("{} {n}: {}", pack::name(d), e.emit_to_string(&k.wgsl)));
                let _info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{} {n}: {}", pack::name(d), e.emit_to_string(&k.wgsl)));
                #[cfg(target_os = "macos")]
                {
                    let o = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                    let (text, _) = naga::back::msl::write_string(&module, &_info, &o, &Default::default()).unwrap_or_else(|e| panic!("{} {n}: MSL: {e}", pack::name(d)));
                    assert!(text.contains("simdgroup_multiply_accumulate"));
                }
                let col = if n == "coop" { "coopLoad<CB>(&xt[" } else { "coopLoadT<CB>(&xt[" };
                let mut at: Vec<u32> = k.wgsl.split(col).skip(1).map(|s| s.split('u').next().unwrap().parse().unwrap()).collect();
                at.sort();
                assert_eq!(at, (0..8).flat_map(|t| [t * 128, t * 128 + 8]).collect::<Vec<u32>>());
                assert!(gemm_allowed(&metal, d, n).is_ok());
                assert!(gemm_allowed(&caps(1024, 32768, true, true), d, n).is_err(), "no matrix instructions");
                assert!(gemm_allowed(&Caps { max_compute_workgroup_storage_size: 16384, ..metal }, d, n).is_err(), "too little shared memory");
                assert!(!k.zero_init && k.tile_rows == 64);
            }
        }
        assert!(gemm_kernel(Dtype::F32, "coop").is_err() && gemm_kernel(Dtype::Q4K, "coop_wide").is_err());
    }

    #[test]
    fn only_the_plain_kernels_clear_the_shared_memory() {
        for d in ALL_FORMATS {
            for n in gemm_names(d) {
                assert_eq!(gemm_kernel(d, &n).unwrap().zero_init, n == "plain", "{} {n}", pack::name(d));
            }
            let mut keys = std::collections::HashSet::new();
            for n in mv_names(d) {
                let k = mv_kernel(d, n).unwrap();
                assert_eq!(k.zero_init, matches!(n, "plain" | "lanes"), "{} {n}", pack::name(d));
                assert!(keys.insert(k.key), "{} {n}: two variants share a pipeline key", pack::name(d));
            }
        }
    }

    #[test]
    fn the_signed_formats_remove_their_offset() {
        for (d, k) in [(Dtype::Q4_0, 0x0808_0808u32), (Dtype::Q5_0, 0x1010_1010), (Dtype::Q6K, 0x2020_2020)] {
            let src = gemm_kernel(d, "pk").unwrap().wgsl;
            assert!(src.contains(&format!("- 0x{k:08X}u) ^ 0x80808080u")), "{}", pack::name(d));
            // the identity the shaders rely on, for every byte value of the format, with neighbours that would show a borrow
            for v in 0..=(2 * (k & 255) - 1) {
                for other in [0u32, 2 * (k & 255) - 1] {
                    let word = v | other << 8 | v << 16 | other << 24;
                    let out = ((word | 0x8080_8080).wrapping_sub(k) ^ 0x8080_8080).to_le_bytes();
                    let want = [v, other, v, other].map(|b| (b as i32 - (k & 255) as i32) as i8 as u8);
                    assert_eq!(out, want, "{} {v} {other}", pack::name(d));
                }
            }
        }
    }

    fn caps(threads: u32, storage: u32, f16: bool, subgroup: bool) -> Caps {
        Caps {
            shader_f16: f16,
            subgroup,
            coop_matrix: false,
            timestamp_query: false,
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 30,
            max_compute_workgroups_per_dimension: 65535,
            max_compute_invocations_per_workgroup: threads,
            max_compute_workgroup_size_x: threads,
            max_compute_workgroup_size_y: threads,
            max_storage_buffers_per_shader_stage: 8,
            max_compute_workgroup_storage_size: storage,
        }
    }

    #[test]
    fn the_adapter_limits_decide_what_may_run() {
        let old = caps(256, 16384, false, false);
        let new = caps(1024, 32768, true, true);
        assert!(gemm_allowed(&old, Dtype::Q4K, "pk").is_ok() && gemm_allowed(&new, Dtype::Q4K, "split_wide").is_ok());
        assert!(gemm_allowed(&old, Dtype::Q4K, "pk_wide").is_err(), "512 threads on an adapter with 256");
        assert!(gemm_allowed(&old, Dtype::Q4K, "f16").is_err() && gemm_allowed(&new, Dtype::Q4K, "f16_wide").is_ok());
        assert!(gemm_allowed(&caps(1024, 8192, true, true), Dtype::Q4K, "split_wide").is_err(), "more shared memory than the adapter has");
        assert!(mv_allowed(&old, "sg_u8").is_err() && mv_allowed(&old, "f16_sg").is_err() && mv_allowed(&old, "lanes_u8").is_ok());
        assert!(mv_allowed(&new, "f16_sg").is_ok());
        assert!(gemm_kernel(Dtype::F32, "pk").is_err() && gemm_kernel(Dtype::Q4K, "nz_wide").is_err() && mv_kernel(Dtype::Q4K, "f16").is_err() && mv_kernel(Dtype::Q4K, "lanes").is_err());
    }

    #[test]
    fn a_fused_shader_divides_the_groups_and_is_valid() {
        let k = mv_kernel(Dtype::Q4K, "nz").unwrap(); // 4 rows per group
        let (src, total) = fused_wgsl(&[(&k, 1024, 512), (&k, 130, 512), (&k, 64, 512)]).unwrap();
        assert_eq!(total, 256 + 33 + 16);
        for t in ["if (gw < 256u)", "else if (gw < 289u)", "let gi = gw - 0u;", "let gi = gw - 256u;", "let gi = gw - 289u;", "array<u32, 8>(130u, 512u, 0u, 2u,", "@binding(6) var<storage, read_write> y_m2"] {
            assert_eq!(src.matches(t).count(), 1, "{t}\n{src}");
        }
        assert!(!src.contains("num_subgroups"));
        for d in ALL_FORMATS {
            for n in mv_names(d) {
                let k = mv_kernel(d, n).unwrap();
                for parts in [vec![(&k, 256, 2048), (&k, 64, 2048), (&k, 64, 2048)], vec![(&k, 512, 2048), (&k, 512, 2048)]] {
                    validate(&fused_wgsl(&parts).unwrap().0, &format!("fused {} {n}", pack::name(d)));
                }
            }
        }
        // different formats in one dispatch
        let (a, b) = (mv_kernel(Dtype::Q6K, "sg_u8").unwrap(), mv_kernel(Dtype::F16, "f16").unwrap());
        validate(&fused_wgsl(&[(&a, 64, 256), (&k, 64, 256), (&b, 64, 256)]).unwrap().0, "fused, mixed formats");
        assert!(fused_wgsl(&[(&k, 64, 256), (&MvKernel::new(Dtype::Q4K, 64).unwrap(), 64, 256)]).is_err(), "two workgroup sizes");
    }

    // ---------------------------------------------------------------- numbers

    fn open_or_skip(sel: &AdapterSelector, what: &str) -> Option<TestGpu> {
        match open_serialized(sel) {
            Ok(d) => {
                println!("[{what}] adapter: {} ({}), {:?}", d.name(), d.report.backend, d.caps);
                Some(d)
            }
            Err(e) => {
                println!("SKIP [{what}]: no GPU device could be created: {e}");
                None
            }
        }
    }

    fn real() -> Option<TestGpu> {
        open_or_skip(&std::env::var("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best), "real")
    }

    /// Every variant the adapter can run, for `formats`: all are measured before the verdict.
    fn check(dev: &GpuDevice, formats: &[Dtype], few: bool) {
        let mut bad = Vec::new();
        for &d in formats {
            let probe = GemmProbe::new(dev, d).unwrap();
            for n in gemm_names(d) {
                if few && !matches!(n.as_str(), "pk" | "f16") {
                    continue;
                }
                if let Err(e) = gemm_allowed(&dev.caps, d, &n) {
                    println!("  {:>5} prefill {n:<12} not run: {e}", pack::name(d));
                    continue;
                }
                let k = gemm_kernel(d, &n).unwrap();
                let r = k.pipeline(dev).and_then(|p| probe.error(dev, &k, &p));
                println!("  {:>5} prefill {n:<12} {r:?}", pack::name(d));
                if n.starts_with("f16x") {
                    continue; // outside the tolerance by design, never chosen
                }
                if !r.as_ref().is_ok_and(|e| *e < TOL) {
                    bad.push(format!("prefill {} {n}: {r:?}", pack::name(d)));
                }
            }
            let probe = MvProbe::new(dev, d).unwrap();
            for n in mv_names(d) {
                if few && !matches!(n, "sg_u8" | "f16" | "lanes_u8") {
                    continue;
                }
                if let Err(e) = mv_allowed(&dev.caps, n) {
                    println!("  {:>5} matvec  {n:<12} not run: {e}", pack::name(d));
                    continue;
                }
                let k = mv_kernel(d, n).unwrap();
                let r = k.pipeline(dev).and_then(|p| probe.error(dev, &k, &p));
                println!("  {:>5} matvec  {n:<12} {r:?}", pack::name(d));
                if !r.as_ref().is_ok_and(|e| *e < TOL) {
                    bad.push(format!("matvec {} {n}: {r:?}", pack::name(d)));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    fn mats(dev: &GpuDevice, d: Dtype, shapes: &[(u64, u64)]) -> Vec<GpuMatrix> {
        shapes.iter().map(|&(r, c)| upload_matrix(dev, d, r, c, &move |s, n| pack::gen_rows(d, s, n, c as usize, r), None).unwrap()).collect()
    }

    /// The combined dispatch gives the numbers of the separate ones, and a broken one is refused.
    fn check_fused(dev: &GpuDevice, formats: &[Dtype]) {
        for &d in formats {
            let m = mats(dev, d, &[(300, 512), (70, 512), (66, 512)]);
            let set: Vec<&GpuMatrix> = m.iter().collect();
            let k = mv_kernel(d, "nz").unwrap();
            let p = k.pipeline(dev).unwrap();
            let kernels = vec![(d, k, p)];
            let r = FusedSet::make(dev, &[&set], false, &kernels, &[], true);
            assert!(r.is_ok(), "{}: {:?}", pack::name(d), r.err());
        }
    }

    fn replace_once(src: &str, from: &str, to: &str) -> String {
        assert_eq!(src.matches(from).count(), 1, "planted-bug marker '{from}' must appear exactly once");
        src.replace(from, to)
    }

    fn planted(dev: &GpuDevice, limit: usize) {
        let k = gemm_kernel(Dtype::Q4K, "pk").unwrap();
        let probe = GemmProbe::new(dev, Dtype::Q4K).unwrap();
        let error = |k: &GemmKernel| k.pipeline(dev).and_then(|p| probe.error(dev, k, &p));
        let clean = error(&k).unwrap();
        assert!(clean < TOL, "the kernel without a planted bug is already wrong ({clean:e}): the bugs below would prove nothing");
        let bugs = [
            ("scale_of_the_next_row", "sm[rs + 1u].x", "sm[rs + 2u].x"),
            ("minimum_dropped", " + sm[rs + 2u].y * sx", ""),
            ("token_group_shifted", "xt[96u + lid.x]", "xt[80u + lid.x]"),
            ("high_nibble_ignored", ">> ((g & 1u) * 4u)", ">> 0u"),
            ("last_columns_skipped", "k0 < cols; k0", "k0 + KC < cols; k0"),
            ("chunk_start_dropped", "yout[t * m_total + base + r]", "yout[t * m_total + r]"),
        ];
        for (tag, from, to) in bugs.into_iter().take(limit) {
            let e = error(&k.with_wgsl(tag, replace_once(&k.wgsl, from, to)));
            assert!(!e.as_ref().is_ok_and(|e| *e < TOL), "planted bug '{tag}' was not detected: {e:?}");
        }
        let probe = MvProbe::new(dev, Dtype::Q4K).unwrap();
        let mut bugs = vec![("u8", "low_nibble_twice", "(v >> sh) & 0x0F0F0F0Fu", "v & 0x0F0F0F0Fu")];
        if dev.caps.subgroup {
            bugs.push(("sg", "rows_swapped", "scratch[sgid * ROWS + r] = v", "scratch[sgid * ROWS + (r ^ 1u)] = v"));
        }
        for (variant, tag, from, to) in bugs.into_iter().take(limit) {
            let k = mv_kernel(Dtype::Q4K, variant).unwrap();
            let k = k.with_wgsl(tag, replace_once(&k.wgsl, from, to));
            let e = k.pipeline(dev).and_then(|p| probe.error(dev, &k, &p));
            assert!(!e.as_ref().is_ok_and(|e| *e < TOL), "planted bug '{tag}' was not detected: {e:?}");
        }
    }

    #[test]
    fn software_adapter_fast_kernels() {
        let Some(dev) = open_or_skip(&AdapterSelector::Software, "software") else { return };
        check(&dev, &[Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4K, Dtype::Q6K, Dtype::F16], true);
        check_fused(&dev, &[Dtype::Q4K]);
        planted(&dev, 1);
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_fast_kernels() {
        let Some(dev) = real() else { return };
        check(&dev, &ALL_FORMATS, false);
        check_fused(&dev, &ALL_FORMATS);
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_fast_planted_bugs() {
        let Some(dev) = real() else { return };
        planted(&dev, usize::MAX);
    }

    /// What `buriti --gpu-fast` prints, for the CI of the Mac: every variant with its speed and its error. A variant with a wrong result is never
    /// chosen, so it does not fail here, except `coop`: on Metal with matrix instructions it must be right.
    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_fast_bench() {
        let b = super::super::bench_here(&std::env::var("BURITI_TEST_ADAPTER").unwrap_or_else(|_| "best".into()));
        println!("[real] adapter: {} ({}), {}", b.adapter, b.backend, b.features);
        for l in b.lines() {
            println!("gpu-fast | {l}");
        }
        assert!(b.error.is_none(), "{:?}", b.error);
        assert!(b.points.iter().any(|p| p.variant == "plain" && p.ok), "the plain kernels were not measured");
        let wrong: Vec<String> = b.points.iter().filter(|p| p.variant == "coop" && p.value > 0.0 && !p.ok).map(|p| format!("{} {:.1e}", p.format, p.err)).collect();
        assert!(wrong.is_empty(), "the matrix instructions gave a wrong result (the order of the memory? see coop_t): {wrong:?}");
    }

    /// The whole choice on matrices like those of a small model: prints the report and proves the kernels it chose.
    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_fast_choice() {
        let Some(dev) = real() else { return };
        let d = Dtype::Q4K;
        let m = mats(&dev, d, &[(2048, 2048), (512, 2048), (512, 2048), (6144, 2048), (6144, 2048), (2048, 6144)]);
        let all: Vec<&GpuMatrix> = m.iter().collect();
        let k = MvKernel::new(d, pack::DEFAULT_WG).unwrap();
        let p = k.pipeline(&dev).unwrap();
        let g = GemmKernel::new(d).unwrap();
        let gp = g.pipeline(&dev).unwrap();
        let (mut kernels, mut lanes, mut gemms) = (vec![(d, k, p)], Vec::new(), vec![(d, g, gp)]);
        for round in ["first model", "second model"] {
            let t = std::time::Instant::now();
            tune_matvec(&dev, &all, &mut kernels, &mut lanes, true);
            let fused = FusedSet::build(&dev, &[all[..3].to_vec(), all[3..5].to_vec()], true, &kernels, &lanes);
            tune_gemm(&dev, &all, &mut gemms, 64);
            println!("{round}: {} ms, {} fused\n{}", t.elapsed().as_millis(), fused.len(), super::super::report());
        }
        let probe = MvProbe::new(&dev, d).unwrap();
        for (_, k, p) in kernels.iter().chain(&lanes) {
            assert!(probe.error(&dev, k, p).unwrap() < TOL, "{}", k.key);
        }
        let probe = GemmProbe::new(&dev, d).unwrap();
        assert!(probe.error(&dev, &gemms[0].1, &gemms[0].2).unwrap() < TOL, "{}", gemms[0].1.key);
        assert!(super::super::report().contains("prefill Q4_K: chose "));
    }
}
