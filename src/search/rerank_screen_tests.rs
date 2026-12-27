//! Tests of what the screen of the relevance check needs from the server (A63, ROADMAP 29). No model runs here: the decision on the scores is
//! tested in `rerank_cut.rs` and the reranking itself was measured with real files (D518). Planted bugs: `BURITI_PLANT_A63_RRSCREEN=<n>`
//! (1 is caught in `rerank_stage.rs`, 2 to 4 here).

use super::{rerank_waits, reranker_entry, QueryBody};

#[test]
fn a63_the_reranker_runs_once_after_the_update_of_the_index() {
    assert!(rerank_waits(true, true), "an index out of date is updated first");
    assert!(!rerank_waits(true, false), "a fresh index is judged at once");
    assert!(!rerank_waits(false, true), "a caller that did not ask to wait gets the pass (the API as it was)");
    assert!(!rerank_waits(false, false));
}

#[test]
fn a63_the_new_fields_are_optional_and_off() {
    let old: QueryBody = serde_json::from_str(r#"{"question":"q"}"#).unwrap();
    assert!(!old.rerank && !old.rerank_cut && !old.rerank_if_fresh && old.rerank_model.is_none());
    let new: QueryBody = serde_json::from_str(r#"{"question":"q","rerank":true,"rerank_cut":true,"rerank_model":"a.gguf","rerank_if_fresh":true}"#).unwrap();
    assert!(new.rerank && new.rerank_cut && new.rerank_if_fresh);
    assert_eq!(new.rerank_model.as_deref(), Some("a.gguf"));
}

#[test]
fn a63_only_an_installed_reranker_that_fits_and_has_its_engine_is_usable() {
    let e = crate::catalog::CATALOG.iter().find(|e| e.rerank).expect("the catalog has a reranker");
    for (installed, fits, engine) in [(false, true, true), (true, false, true), (true, true, false), (true, true, true)] {
        let v = reranker_entry(e, installed, fits, engine);
        assert_eq!(v["usable"].as_bool(), Some(installed && fits && engine), "{v}");
        assert_eq!(v["file"], e.file);
        assert_eq!(v["installed"].as_bool(), Some(installed));
    }
}
