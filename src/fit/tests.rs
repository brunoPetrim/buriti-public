use super::*;

/// Diagnostic (reads GGUF headers only): `FIT_DUMP_DIR=<models-dir> cargo test fit_dump_headers -- --ignored --nocapture`
#[test]
#[ignore]
fn fit_dump_headers() {
    let dir = std::env::var("FIT_DUMP_DIR").expect("FIT_DUMP_DIR");
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).collect();
    names.sort();
    for p in names {
        let file = p.file_name().unwrap().to_string_lossy().to_string();
        let id = crate::catalog::CATALOG.iter().find(|e| e.file == file).map(|e| e.id).unwrap_or("-");
        match crate::native::gguf::Gguf::open(&p).ok().and_then(|g| arch_from_gguf(&g)) {
            Some(a) => println!("ROW {id:28} {file:50} arch={} layers={} kv_full={} kv_local={} window={} ctx_train={} moe={} unsupported={:?}", a.name, a.layers, a.kv_full, a.kv_local, a.window, a.ctx_train, a.moe, a.unsupported),
            None => println!("ROW {id:28} {file:50} UNREADABLE"),
        }
    }
}

/// The ARM64 repack of Q4_K/Q6_K is a copy 4.5% larger than the file: the weights of the own engine are counted so on ARM64 only
/// (x86-64 keeps the file size of the D132 calibration; llama.cpp is never scaled).
#[test]
fn own_engine_weights_count_the_arm64_repack_copy() {
    let want = if cfg!(target_arch = "aarch64") && std::env::var_os("BURITI_NO_REPACK").is_none() { 1.045 } else { 1.0 };
    assert_eq!(own_repack_factor(EngineKind::Native), want);
    assert_eq!(own_repack_factor(EngineKind::Llama { gpu_layers: 0 }), 1.0);
}
