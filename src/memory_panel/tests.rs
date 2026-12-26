//! Tests of the memory panel (DS-1) and of the expert-load view (DS-6). The test that the numbers equal the allocation of a real session
//! of the engine is `memory_panel_equals_the_allocation_of_a_session` in `native/deepseek2/ds2_tests.rs` (it needs the synthetic
//! DeepSeek-V2 model built there); the one of the counts against the f64 router is in the same file and in `native/synth_ref_tests.rs`.
//!
//! Planted bugs (`BURITI_PLANT_A55_MEMPANEL=n`): 1 the compressed cache in 32-bit, 2 the window layers for the whole context, 3 the recurrent
//! state counted once, 4 the plain number without the values. Each is caught by a test below or in `ds2_tests.rs`.

use super::*;
use crate::fit::{kv_bytes, Arch};
use crate::native::gguf::{GgufBuilder, Value};

fn archs() -> Vec<(&'static str, Arch)> {
    let mut mla = Arch::dense("deepseek2", 4, 4, 40, 4096);
    mla.mla_latent = 4 * (32 + 16);
    mla.moe = true;
    let mut state = Arch::dense("qwen35", 12, 2, 128, 32768);
    state.state_bytes = 123_456;
    let mut lfm = Arch::dense("lfm3", 10, 2, 64, 32768).with_swa(6, 512);
    lfm.state_bytes = 7_777;
    let mut enc = Arch::dense("bert", 6, 12, 64, 512);
    enc.act_per_token = 1000;
    vec![
        ("dense", Arch::dense("llama", 32, 8, 128, 8192)),
        ("dense q8", Arch::dense("llama", 32, 8, 128, 8192).with_kv_type("q8_0")),
        ("gemma3 sliding", Arch::dense("gemma3", 26, 4, 256, 32768).with_swa(22, 1024)),
        ("gemma4 sliding", Arch::dense("gemma4", 30, 8, 256, 131072).with_swa(25, 1024)),
        ("lfm3 sliding and state", lfm),
        ("mla", mla),
        ("recurrent state", state),
        ("encoder", enc),
    ]
}

#[test]
fn the_rows_add_up_to_the_memory_plan() {
    for (name, a) in archs() {
        for engine in [EngineKind::Native, EngineKind::Llama { gpu_layers: 0 }] {
            for ctx in [1u32, 100, 700, 4000, 70_000] {
                let sum: u64 = parts(&a, ctx, engine).iter().map(|p| p.bytes).sum();
                assert_eq!(sum, kv_bytes(&a, ctx, engine), "{name} {engine:?} ctx {ctx}: the rows of the panel and the memory plan disagree");
            }
        }
    }
}

#[test]
fn every_kind_of_layer_gets_its_own_row() {
    let kinds = |a: &Arch, e: EngineKind| parts(a, 4000, e).iter().map(|p| p.kind).collect::<Vec<_>>();
    let all = archs();
    let get = |n: &str| all.iter().find(|(k, _)| *k == n).map(|(_, a)| a.clone()).unwrap();
    assert_eq!(kinds(&get("mla"), EngineKind::Native), vec!["latent"]);
    assert_eq!(kinds(&get("dense"), EngineKind::Native), vec!["full"]);
    assert_eq!(kinds(&get("gemma4 sliding"), EngineKind::Native), vec!["full", "window"]);
    assert_eq!(kinds(&get("lfm3 sliding and state"), EngineKind::Native), vec!["full", "window", "state"]);
    assert_eq!(kinds(&get("recurrent state"), EngineKind::Native), vec!["full", "state"]);
    assert_eq!(kinds(&get("encoder"), EngineKind::Native), vec!["buffers"]);
    // the sliding layers of Gemma 3 keep only the window in llama.cpp, so the window row is smaller than the full-context one
    // (the own engine keeps the whole context in every layer of Gemma 3, so it has no window row)
    let g3 = get("gemma3 sliding");
    let win = parts(&g3, 4000, EngineKind::Llama { gpu_layers: 0 }).into_iter().find(|p| p.kind == "window").unwrap().bytes;
    assert_eq!(win, g3.kv_local * (1024 + 512) * 2);
    assert_eq!(kinds(&g3, EngineKind::Native), vec!["full"]);
    // MLA: the compressed cache next to the expanded one llama.cpp keeps for the older files
    let m = get("mla");
    let (own, llama) = (parts(&m, 100, EngineKind::Native)[0].bytes, parts(&m, 100, EngineKind::Llama { gpu_layers: 0 })[0].bytes);
    assert_eq!(own, 4 * 48 * 100 * 2);
    assert_eq!(llama, 4 * 4 * 80 * 100 * 2);
}

fn header(arch: &str, kv: &[(&str, Value)]) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    b.set("general.architecture", Value::S(arch.into()));
    for (k, v) in kv {
        b.set(&format!("{arch}.{k}"), v.clone());
    }
    b.finish()
}

#[test]
fn the_plain_number_comes_from_the_header() {
    // a per-layer head count with a layer without attention heads: 8 + 8 + 0 + 8 heads of (64 + 64)
    let g = header("llama", &[("attention.head_count", Value::A(vec![Value::U(8), Value::U(8), Value::U(0), Value::U(8)])), ("attention.key_length", Value::U(64))]);
    assert_eq!(plain_mha_elements(&g, 4), Some(24 * 128));
    // no key length: the embedding width over the heads; a scalar head count; the values default to the key length
    let g = header("qwen2", &[("attention.head_count", Value::U(8)), ("embedding_length", Value::U(512))]);
    assert_eq!(plain_mha_elements(&g, 3), Some(3 * 8 * (64 + 64)));
    // separate value length, and the expanded lengths of an MLA file win over the compressed ones
    let g = header("deepseek2", &[("attention.head_count", Value::U(16)), ("attention.key_length", Value::U(576)), ("attention.value_length", Value::U(512)), ("attention.key_length_mla", Value::U(192)), ("attention.value_length_mla", Value::U(128))]);
    assert_eq!(plain_mha_elements(&g, 2), Some(2 * 16 * (192 + 128)));
    // not enough in the header: nothing is invented
    let g = header("llama", &[("attention.head_count", Value::A(vec![Value::U(8)]))]);
    assert_eq!(plain_mha_elements(&g, 4), None);
    assert_eq!(plain_mha_elements(&header("llama", &[]), 4), None);
}

#[test]
fn the_page_gets_rows_total_and_the_plain_cache() {
    let all = archs();
    let mla = all.iter().find(|(k, _)| *k == "mla").unwrap().1.clone();
    let v = conversation_json("m.gguf", &mla, 100, EngineKind::Native, Some(4 * 4 * 80));
    assert_eq!(v["available"], true);
    assert_eq!(v["total"], 4 * 48 * 100 * 2);
    assert_eq!(v["plain"], 4 * 4 * 80 * 100 * 2);
    assert_eq!(v["rows"][0]["kind"], "latent");
    assert_eq!(v["engine"], "native");
    assert_eq!(v["moe"], true);
    assert!(conversation_json("m.gguf", &mla, 100, EngineKind::Native, None)["plain"].is_null());
    assert_eq!(unavailable("no_model")["available"], false);
}

#[test]
fn the_toggle_body_is_read_leniently() {
    assert_eq!(parse_toggle(br#"{"on":true,"reset":true}"#), (Some(true), true));
    assert_eq!(parse_toggle(br#"{"on":false}"#), (Some(false), false));
    assert_eq!(parse_toggle(br#"{"on":"yes","reset":1}"#), (None, false));
    assert_eq!(parse_toggle(b"[1]"), (None, false));
    assert_eq!(parse_toggle(b"not json"), (None, false));
}

#[test]
fn the_expert_json_lists_only_the_layers_with_experts() {
    let _g = expert_load::test_guard();
    expert_load::record_token(3, 4, &[(1, 0.5), (2, 0.5)]);
    let v = experts_json(true, true, &expert_load::snapshot());
    assert_eq!(v["on"], true);
    assert_eq!(v["layers"].as_array().unwrap().len(), 1);
    assert_eq!(v["layers"][0]["layer"], 3);
    assert_eq!(v["layers"][0]["tokens"], 1);
    assert_eq!(v["layers"][0]["counts"], json!([0, 1, 1, 0]));
}

/// The offer of the 8-bit cache: its size is the plan of that cache, "short" only when it changes the verdict, and none where the
/// setting would do nothing.
#[test]
fn the_8_bit_cache_is_offered_only_where_it_works() {
    use crate::fit::{Machine, ModelSpec, Processor};
    let a = Arch::dense("llama", 16, 8, 64, 131072);
    let spec = |a: &Arch| ModelSpec { weights_bytes: 1 << 30, companion_bytes: 0, arch: Some(a.clone()) };
    let pc = |gb: u64| Machine { ram_total_mb: gb * 1024, ram_available_mb: None, gpu: None, reserved_mb: 0 };
    let own = |a: &Arch, ctx: u32, gb: u64| q8_offer(&spec(a), ctx, &pc(gb), EngineKind::Native, Processor::Cpu);
    let q8 = a.clone().with_kv_type("q8_0");
    let roomy = own(&a, 4096, 64);
    assert_eq!(roomy["bytes"], kv_bytes(&q8, 4096, EngineKind::Native));
    assert_eq!(roomy["short"], false, "a machine with room is not told that memory is short");
    assert!((2..=16).any(|gb| own(&a, 65536, gb)["short"] == true), "some machine must be short and helped");
    assert!(own(&q8, 65536, 4).is_null(), "on already");
    assert!(q8_offer(&spec(&a), 65536, &pc(4), EngineKind::Llama { gpu_layers: 0 }, Processor::Cpu).is_null(), "llama.cpp ignores the setting");
    let mut odd = a.clone();
    odd.head_dim = 80;
    assert!(own(&odd, 65536, 4).is_null(), "a head size that cannot keep 8-bit blocks");
}
