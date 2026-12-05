//! Three ignored "tests" that only PRINT facts for the CI report (`tools/ci-report.js`). They assert nothing about
//! speed or correctness: they run in CI with `-- --ignored --nocapture` and print one line starting with a marker.
//! Nothing here is OS specific without a fallback: every detection sits behind `cfg(target_arch)`.

/// What the program itself sees: architecture, the CPU features its kernels use, cores and memory.
#[test]
#[ignore = "prints one JSON line for the CI report (tools/ci-report.js)"]
fn ci_machine_report() {
    let mut features = serde_json::Map::new();
    #[cfg(target_arch = "x86_64")]
    {
        features.insert("avx2".into(), std::is_x86_feature_detected!("avx2").into());
        features.insert("fma".into(), std::is_x86_feature_detected!("fma").into());
        features.insert("f16c".into(), std::is_x86_feature_detected!("f16c").into());
    }
    #[cfg(target_arch = "aarch64")]
    {
        features.insert("neon".into(), std::arch::is_aarch64_feature_detected!("neon").into());
    }
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let v = serde_json::json!({
        "arch": std::env::consts::ARCH,
        "os": std::env::consts::OS,
        "family": std::env::consts::FAMILY,
        "pointer_bits": usize::BITS,
        "logical_cores": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "ram_total_bytes": sys.total_memory(),
        "features": features,
        "gpu_feature_compiled": cfg!(feature = "gpu"),
    });
    println!("BURITI-CI-MACHINE {v}");
}

/// The adapters the program can list offline (a CI runner normally has none, or only a software renderer).
/// Separate from the test above so that a crash of a graphics library cannot lose the machine facts.
#[test]
#[ignore = "prints one JSON line for the CI report (tools/ci-report.js)"]
fn ci_gpu_adapters() {
    let d = crate::gpu::discovery::discover();
    let v = serde_json::to_value(&d).unwrap_or(serde_json::Value::Null);
    println!("BURITI-CI-GPU {v}");
}

/// Operating-system facts for code that had only ever run on Windows (D158): the battery rule of the documents watcher (a runner
/// has no battery: the answer must be "unknown" or "on mains", never a crash), a rename over an existing file (the converter and
/// the downloads finish with one), a memory map of a file (GGUF and safetensors loading), the file mode that the key file gets on
/// Unix, and whether the temp folder is case-insensitive (macOS default). Prints one JSON line; asserts nothing.
#[test]
#[ignore = "prints one JSON line for the CI report (tools/ci-report.js)"]
fn ci_platform_report() {
    let battery = crate::search::watch::on_battery();
    #[cfg(target_os = "linux")]
    let supplies: Vec<serde_json::Value> = std::fs::read_dir("/sys/class/power_supply")
        .map(|rd| {
            rd.flatten()
                .map(|e| {
                    let read = |f: &str| std::fs::read_to_string(e.path().join(f)).unwrap_or_default().trim().to_string();
                    serde_json::json!({ "name": e.file_name().to_string_lossy().to_string(), "type": read("type"), "status": read("status") })
                })
                .collect()
        })
        .unwrap_or_default();
    #[cfg(not(target_os = "linux"))]
    let supplies: Vec<serde_json::Value> = Vec::new();

    let mut probes = serde_json::Map::new();
    let dir = std::env::temp_dir().join(format!("buriti-ci-platform-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let created = std::fs::create_dir_all(&dir).is_ok();
    probes.insert("temp_dir_writable".into(), created.into());
    if created {
        let (a, b) = (dir.join("a.tmp"), dir.join("b.tmp"));
        let renamed = std::fs::write(&a, b"one").is_ok() && std::fs::write(&b, b"two").is_ok() && std::fs::rename(&a, &b).is_ok() && std::fs::read(&b).map(|v| v == b"one").unwrap_or(false);
        probes.insert("rename_over_existing_file".into(), renamed.into());
        // SAFETY: the file is only read and nothing else touches it while it is mapped.
        let mapped = std::fs::File::open(&b).ok().and_then(|f| unsafe { memmap2::Mmap::map(&f) }.ok()).map(|m| &m[..] == b"one").unwrap_or(false);
        probes.insert("mmap_reads_the_file".into(), mapped.into());
        let _ = std::fs::write(dir.join("Case.tmp"), b"x");
        probes.insert("case_insensitive_fs".into(), dir.join("case.tmp").exists().into());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let p = dir.join("key.bin");
            let _ = std::fs::write(&p, b"k");
            let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
            let mode = std::fs::metadata(&p).map(|m| m.permissions().mode() & 0o777).unwrap_or(0);
            probes.insert("key_file_mode_octal".into(), format!("{mode:o}").into());
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let v = serde_json::json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "on_battery": battery,
        "power_supplies": supplies,
        "probes": probes,
    });
    println!("BURITI-CI-PLATFORM {v}");
}
