//! a64 (ROADMAP 94): the row of the dedicated translation model. The size, address and hash are the ones the Hugging Face hub answered on
//! 2026-12-26; the model only translates, stays experimental until it was compared on the real file, and the text says so.
use super::*;

#[test]
fn a64_mt_the_catalog_row_is_what_the_hub_said() {
    let e = find("madlad400-3b-mt").expect("the row");
    assert_eq!((e.size, e.sha256), (1_858_124_864, "fc56f16d215db71e856de3c3770974c867e3d95a782d415d4cfabc9fb470b8e4"));
    assert_eq!(e.url, format!("https://huggingface.co/mtsdurica/madlad400-3b-mt-Q4_K_M-GGUF/resolve/main/{}", e.file));
    assert!(e.license == "Apache 2.0" && !e.non_commercial && e.provider == "Google" && e.released == "2023-11");
    assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size && e.size < 5_000_000_000);
    assert!(parts_for(e.id).is_none() && mmproj_for(e.id).is_none());
}

#[test]
fn a64_mt_the_model_only_translates_and_is_experimental() {
    let e = find("madlad400-3b-mt").expect("the row");
    assert!(e.translation && e.embedding && !e.rerank && !e.decision && !e.thinking && !e.coding);
    assert!(!e.native && native_state(e) == "experimental", "native: true needs a comparison on the real file");
    assert!(crate::search::embedders::entries().all(|x| x.id != e.id), "not an embedder of the document search");
    for needle in ["does NOT chat", "EXPERIMENTAL", "12 of 14 short sentences", "not assessed for production", "one sentence at a time", "Community conversion", "Apache 2.0"] {
        assert!(e.desc.contains(needle), "the text must say \"{needle}\"");
    }
    let r = crate::fit_data::row_for(e.id).expect("a layout row");
    assert_eq!((r.layers, r.kv_full), (32, 32 * 2 * 16 * 128));
}
