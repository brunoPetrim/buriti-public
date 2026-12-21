//! The window of "make a model smaller" (A33-UI): the options of the estimates route and of the start route (per-tensor choices,
//! importance matrix), the provenance field of the list of models and its cache. A synthetic float GGUF written by
//! `download::quantize_tests`; no model and no third-party program.
//!
//! Planted bugs (`BURITI_PLANT_A33_UI=<n>`, see `download::quantize_job::plant`): 1 the overrides of a request are dropped, 2 the name
//! of the importance matrix is not passed on, 3 the provenance cache ignores size and time, 4 the estimates ignore the overrides,
//! 5 the output of a job with an importance matrix is not marked `-imat`. Each one is caught by a test below.

use std::{collections::HashMap, path::Path, sync::Arc};

use serde_json::{json, Value};

use crate::{
    config::Paths,
    download::{
        quantize_job::{self, ProvCache},
        quantize_tests::{rig, urlenc, write_synthetic, Rig},
    },
    errcode,
    native::gguf::{Dtype, Gguf},
    quantize::{imatrix as qim, QType},
};

fn paths_of(rig: &Rig) -> Paths {
    Paths { home: rig.dir.clone(), models: rig.models.clone(), engine_dir: rig.dir.join("engine"), history: rig.dir.join("history"), settings_file: rig.dir.join("settings.json") }
}

fn size_of(v: &Value, ty: &str) -> u64 {
    v["types"].as_array().unwrap().iter().find(|t| t["type"] == ty).unwrap_or_else(|| panic!("no {ty} in {v}"))["output_bytes"].as_u64().unwrap()
}

/// An importance matrix for the synthetic model of `download::quantize_tests` (hidden 256, ffn 512): every weight with ones.
fn write_imatrix(p: &Path, layers: usize, h: u64, f: u64) {
    let mut entries: HashMap<String, qim::Entry> = HashMap::new();
    let mut add = |name: String, ne0: u64| {
        entries.insert(name, qim::Entry { sums: vec![1.0; ne0 as usize], counts: vec![1] });
    };
    add("output.weight".into(), h);
    for l in 0..layers {
        for (n, ne0) in [("attn_q", h), ("attn_k", h), ("attn_v", h), ("attn_output", h), ("ffn_gate", h), ("ffn_up", h), ("ffn_down", f)] {
            add(format!("blk.{l}.{n}.weight"), ne0);
        }
    }
    qim::write_gguf(p, &qim::Imatrix { entries, chunks: 4, dataset: "test".into() }).unwrap();
}

// ------------------------------------------------------------------------------------------------ the parts that need no server

#[test]
fn the_comma_list_and_the_array_become_overrides_and_bad_ones_are_coded_refusals() {
    let v = quantize_job::parse_overrides_param("output=Q8_0,token_embd=Q8_0").unwrap();
    assert_eq!(v.len(), 2, "both choices of the list are kept");
    assert_eq!((v[0].target.as_str(), v[0].to.as_str()), ("output", "Q8_0"));
    assert_eq!(quantize_job::override_string(&v[1]), "token_embd=Q8_0");
    let n = quantize_job::parse_overrides(&["name:blk.0.ffn_down=Q6_K".to_string()]).unwrap();
    assert_eq!(n.len(), 1, "a name: choice is kept");
    assert_eq!(quantize_job::override_string(&n[0]), "name:blk.0.ffn_down=Q6_K", "the string round-trips");
    // empty pieces are skipped, nothing at all is fine
    assert!(quantize_job::parse_overrides_param("").unwrap().is_empty());
    assert_eq!(quantize_job::parse_overrides_param(" output=Q8_0 ,, ").unwrap().len(), 1);
    // an unknown target or format is a coded refusal of the quantizer
    let e = quantize_job::parse_overrides_param("nothing=Q8_0").unwrap_err();
    assert!(errcode::code_of(&e).is_some_and(|c| c.starts_with("err_quant_")), "{e}");
    // more than the limit
    let many: Vec<String> = (0..quantize_job::MAX_OVERRIDES + 1).map(|_| "output=Q8_0".to_string()).collect();
    assert_eq!(errcode::code_of(&quantize_job::parse_overrides(&many).unwrap_err()).as_deref(), Some("err_quant_override_limit"));
}

#[test]
fn the_provenance_cache_reads_a_file_once_per_size_and_time() {
    let cache = ProvCache::default();
    let reads = std::cell::Cell::new(0u32);
    let read = |_: &Path| -> Option<Value> {
        reads.set(reads.get() + 1);
        Some(json!({ "n": reads.get() }))
    };
    let p = Path::new("model.gguf");
    assert_eq!(cache.get(p, (100, 5), &read), Some(json!({ "n": 1 })));
    assert_eq!(cache.get(p, (100, 5), &read), Some(json!({ "n": 1 })), "the same file is not read again");
    assert_eq!(reads.get(), 1);
    // a file that was replaced: another size, or another time
    assert_eq!(cache.get(p, (101, 5), &read), Some(json!({ "n": 2 })), "a new size is read again");
    assert_eq!(cache.get(p, (101, 6), &read), Some(json!({ "n": 3 })), "a new time is read again");
    // "not made here" is remembered too
    let none = |_: &Path| -> Option<Value> {
        reads.set(reads.get() + 1);
        None
    };
    assert_eq!(cache.get(Path::new("other.gguf"), (1, 1), &none), None);
    assert_eq!(cache.get(Path::new("other.gguf"), (1, 1), &none), None);
    assert_eq!(reads.get(), 4, "the answer none is cached as well");
}

#[test]
fn the_options_of_a_job_carry_what_was_asked() {
    let ov = quantize_job::parse_overrides(&["output=Q8_0".to_string()]).unwrap();
    let p = quantize_job::Prepared {
        source: std::path::PathBuf::from("/x/src-model.gguf"),
        output: std::path::PathBuf::from("/x/out.gguf"),
        out_name: "out.gguf".into(),
        input_bytes: 10,
        overrides: ov,
        imatrix_name: "m.imatrix.gguf".into(),
        imatrix: None,
    };
    let o = quantize_job::make_options(&p, 3, true, Arc::new(std::sync::atomic::AtomicBool::new(false)), None);
    assert_eq!((o.threads, o.allow_requantize), (3, true));
    assert_eq!(o.overrides.len(), 1, "the choices reach the quantizer");
    assert_eq!(o.source_name, "src-model.gguf");
    assert_eq!(o.imatrix_name, "m.imatrix.gguf");
}

// ------------------------------------------------------------------------------------------------ through the server

#[tokio::test]
async fn estimates_offer_every_format_with_bits_hint_and_presets_and_follow_the_overrides() {
    let rig = rig(0).await;
    rig.small("tiny.gguf");
    let plain = rig.json("/quantize/estimates?model=tiny.gguf").await;
    let types = plain["types"].as_array().unwrap();
    assert_eq!(types.len(), QType::ALL.len());
    for t in types {
        assert!(t["bits"].as_str().is_some_and(|s| !s.is_empty()) && t["hint"].as_str().is_some_and(|s| !s.is_empty()), "bits and hint of {t}");
    }
    let presets = plain["presets"].as_array().unwrap();
    assert!(presets.len() >= 2);
    for p in presets {
        assert!(p["id"].as_str().is_some_and(|s| !s.is_empty()) && p["label"].as_str().is_some() && p["overrides"].as_array().is_some_and(|o| !o.is_empty()), "{p}");
    }
    assert!(presets.iter().any(|p| p["id"] == "keep_output_embd_q8"), "the preset of the contract");
    assert_eq!(plain["overrides"], json!([]));
    // with the output and the embedding kept at 8 bits the 4-bit files get bigger (the 8-bit one does not change)
    let q = rig.json(&format!("/quantize/estimates?model=tiny.gguf&overrides={}", urlenc("output=Q8_0,token_embd=Q8_0"))).await;
    assert_eq!(q["overrides"], json!(["output=Q8_0", "token_embd=Q8_0"]));
    assert!(size_of(&q, "Q4_K_M") > size_of(&plain, "Q4_K_M"), "the estimate follows the overrides");
    assert!(size_of(&q, "Q4_0") > size_of(&plain, "Q4_0"));
    assert!(QType::ALL.iter().all(|t| size_of(&q, t.name()) >= size_of(&plain, t.name())), "a choice of more bits never makes a file smaller");
    // a bad choice is a coded refusal, a long list too
    let (st, body) = rig.get(&format!("/quantize/estimates?model=tiny.gguf&overrides={}", urlenc("nothing=Q8_0"))).await;
    assert_eq!(st, 400, "{body}");
    assert!(errcode::code_of(&body).unwrap().starts_with("err_quant_"), "{body}");
    let long = vec!["output=Q8_0"; quantize_job::MAX_OVERRIDES + 1].join(",");
    let (st, body) = rig.get(&format!("/quantize/estimates?model=tiny.gguf&overrides={}", urlenc(&long))).await;
    assert_eq!((st, errcode::code_of(&body).as_deref()), (400, Some("err_quant_override_limit")));
}

#[tokio::test]
async fn a_conversion_with_overrides_and_an_importance_matrix_is_marked_in_the_list_of_models() {
    let rig = rig(0).await;
    rig.small("tiny.gguf");
    let paths = paths_of(&rig);
    // without anything: the list says nothing about a quantizer
    let list = rig.json("/models").await;
    assert!(list["models"][0]["quantized"].is_null(), "{list}");
    // overrides only
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q4_K_M", "overrides": ["output=Q8_0"], "imatrix": "" })).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
    let g = Gguf::open(&rig.models.join("tiny-Q4_K_M.gguf")).unwrap();
    assert!(Gguf::dtype_of(&g.tensors["output.weight"]).unwrap() == Dtype::Q8_0, "the choice reached the file");
    drop(g);
    let list = rig.json("/models").await;
    let m = list["models"].as_array().unwrap().iter().find(|m| m["name"] == "tiny-Q4_K_M.gguf").unwrap();
    assert_eq!(m["quantized"]["qtype"], "Q4_K_M", "{m}");
    assert_eq!(m["quantized"]["from"], "tiny.gguf");
    assert_eq!(m["quantized"]["overrides"], "output=Q8_0");
    assert_eq!(m["quantized"]["imatrix"], "");
    assert!(list["models"].as_array().unwrap().iter().find(|m| m["name"] == "tiny.gguf").unwrap()["quantized"].is_null(), "the source is not marked");
    // with an importance matrix of the folder of matrices
    std::fs::create_dir_all(crate::imatrix::dir(&paths)).unwrap();
    write_imatrix(&crate::imatrix::dir(&paths).join("tiny.imatrix.gguf"), 2, 256, 512);
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q4_K_M", "overrides": [], "imatrix": "tiny.imatrix.gguf" })).await;
    assert_eq!(st, 200, "{body}");
    let r: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(r["output"], "tiny-Q4_K_M-imat.gguf", "a file made with an importance matrix says so in its name");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
    let list = rig.json("/models").await;
    let m = list["models"].as_array().unwrap().iter().find(|m| m["name"] == "tiny-Q4_K_M-imat.gguf").unwrap();
    assert_eq!(m["quantized"]["imatrix"], "tiny.imatrix.gguf", "{m}");
    // a name that is not there, or that is a path, is refused before anything is written
    let before = rig.files();
    for bad in ["nope.imatrix.gguf", "../tiny.imatrix.gguf"] {
        let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q5_0", "imatrix": bad })).await;
        assert_eq!(st, 400, "{bad}: {body}");
        assert!(errcode::code_of(&body).unwrap().starts_with("err_imatrix_"), "{bad}: {body}");
    }
    assert_eq!(rig.files(), before);
}

#[tokio::test]
async fn the_provenance_of_a_replaced_file_is_read_again() {
    let rig = rig(0).await;
    rig.small("tiny.gguf");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(rig.finished("quantize:tiny.gguf").await["state"], "done");
    let find = |l: &Value, n: &str| l["models"].as_array().unwrap().iter().find(|m| m["name"] == n).unwrap().clone();
    assert_eq!(find(&rig.json("/models").await, "tiny-Q8_0.gguf")["quantized"]["qtype"], "Q8_0");
    // the same name now holds a plain float file of another size: it is no longer "made here"
    write_synthetic(&rig.models.join("tiny-Q8_0.gguf"), 1, 256, 512);
    assert!(find(&rig.json("/models").await, "tiny-Q8_0.gguf")["quantized"].is_null(), "the cache is keyed by size and time");
}

#[tokio::test]
async fn an_importance_matrix_job_in_progress_blocks_a_conversion() {
    let rig = rig(0).await;
    rig.small("tiny.gguf");
    rig.downloads.test_mark_running("imatrix:x.imatrix.gguf", "imatrix");
    let (st, body) = rig.post("/quantize/start", &json!({ "model": "tiny.gguf", "type": "Q8_0" })).await;
    assert_eq!(st, 409, "{body}");
    assert_eq!(errcode::code_of(&body).as_deref(), Some("err_quant_imatrix_running"));
    assert_eq!(rig.files(), vec!["tiny.gguf"], "nothing was written");
}
