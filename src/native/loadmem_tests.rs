//! Tests of the peak memory of loading (ROADMAP P26, `loadmem.rs`). Planted bug: `BURITI_PLANT_A30_LOADMEM=1`.

use super::golden_tests::{write_model, Gt};
use super::lora_tests::base_weights;
use super::new_arch_tests::tmp_path;
use super::Model;
use crate::native::loadmem::{LoadMeter, TEST_EVENTS};

/// ROADMAP 117: an ARM64 core without i8mm keeps Q8_0 un-repacked (the plain sdot kernel is faster there), so the test has nothing to check on it.
fn q8_repacks_here() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        crate::native::kernels::neon_repack::flavor().is_some() && crate::native::kernels::neon_repack::tensor_repack_here(crate::native::repack::ArmKind::Q8_0)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        true
    }
}

fn load(ty: Gt, repack: bool) -> (Model, Vec<(char, usize)>) {
    let w = base_weights("llama", 0x1234_5678);
    let path = tmp_path("loadmem");
    write_model(&w, ty, false, "llama", &path);
    TEST_EVENTS.with(|e| e.borrow_mut().clear());
    let m = Model::load_with(&path, repack).unwrap();
    let events = TEST_EVENTS.with(|e| e.borrow_mut().split_off(0));
    std::fs::remove_file(&path).ok();
    (m, events)
}

#[test]
fn the_original_pages_are_released_right_after_each_tensor() {
    let (_m, events) = load(Gt::Q8_0, true);
    if events.is_empty() && (!crate::native::repack::enabled() || !q8_repacks_here()) {
        eprintln!("this CPU repacks nothing: not checked");
        return;
    }
    assert!(events.len() >= 4, "several tensors were repacked: {events:?}");
    for pair in events.chunks(2) {
        assert!(pair.len() == 2 && pair[0].0 == 'R' && pair[1].0 == 'F' && pair[0].1 == pair[1].1, "repack, then release of the same tensor, before the next one: {events:?}");
    }
}

#[test]
fn every_loader_releases_as_it_repacks() {
    // the loaders that the synthetic model of this file does not go through
    for (name, src) in [
        ("bailing3", include_str!("bailing3/mod.rs")),
        ("deepseek2", include_str!("deepseek2/ds2.rs")),
        ("gemma4", include_str!("gemma4.rs")),
        ("glm_dsa", include_str!("glm/glm_dsa.rs")),
        ("glm_next", include_str!("glm/glm_next.rs")),
        ("laguna", include_str!("laguna/lag.rs")),
        ("minicpm5_moe", include_str!("laguna/mc5.rs")),
        ("qwen35", include_str!("qwen35.rs")),
        ("qwen4exp", include_str!("qwen4exp/q4x.rs")),
        ("starcoder2", include_str!("starcoder2.rs")),
        ("encoder", include_str!("encoder/mod.rs")),
        ("umt5", include_str!("encoder/umt5.rs")),
    ] {
        assert!(src.contains(".repack_release("), "{name}: must repack with repack_release");
        assert!(!src.contains(".try_repack("), "{name}: try_repack keeps the original pages resident");
    }
}

#[test]
fn the_meter_sees_memory_that_is_taken_and_given_back() {
    let meter = LoadMeter::start();
    let block = vec![7u8; 64 << 20];
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(std::hint::black_box(&block)[block.len() - 1], 7);
    drop(block);
    let p = meter.finish().expect("the sampling thread ends");
    assert!(p.rss_highest >= 64 << 20, "{}", p.line());
    assert!(p.free_lowest <= p.free_before, "{}", p.line());
}

/// Peak of one real load: `BURITI_TEST_MODEL=file.gguf [BURITI_TEST_REPACK=0] cargo test --bin buriti measure_load_peak -- --ignored
/// --nocapture`. One mode per process (the pages of an earlier load would still be around).
#[test]
#[ignore]
fn measure_load_peak() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL");
    let repack = std::env::var("BURITI_TEST_REPACK").map_or(true, |v| v != "0") && crate::native::repack::enabled();
    let meter = LoadMeter::start();
    let t = std::time::Instant::now();
    let _m = Model::load_with(std::path::Path::new(&path), repack).expect("load");
    let secs = t.elapsed().as_secs_f64();
    let p = meter.finish().expect("meter");
    eprintln!("repack: {repack}, {secs:.1} s, {}", p.line());
}
