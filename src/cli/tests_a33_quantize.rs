//! Tests of `buriti quantize` (formats, per-tensor choices, presets, importance matrix) and `buriti imatrix list|delete|...` (A33-UI):
//! the pure helpers, the argument parser and the commands against the real HTTP server of `download::quantize_tests` with a synthetic
//! float model. Planted bugs (`BURITI_PLANT_A33_UI=<n>`): 6 only the last --tensor-type is kept -> a_conversion_from_the_command_line_carries_the_choices;
//! 7 the presets are ignored -> a_preset_is_resolved_by_its_id_and_an_unknown_one_lists_the_ids and the conversion test.

use std::collections::HashMap;

use serde_json::{json, Value};

use super::{
    args::parse,
    ctx::{CliError, Ctx, LineReader},
    dispatch,
    quantize_cmd::{collect_overrides, estimate_table, pick_imatrix, provenance_text},
    registry,
};
use crate::{
    config::Paths,
    download::quantize_tests::{rig, Rig},
    native::gguf::{Dtype, Gguf},
    quantize::imatrix as qim,
};

fn s(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

fn paths_of(r: &Rig) -> Paths {
    Paths { home: r.dir.clone(), models: r.models.clone(), engine_dir: r.dir.join("engine"), history: r.dir.join("history"), settings_file: r.dir.join("settings.json") }
}

async fn cmd(r: &Rig, argv: &[&str]) -> (Result<(), CliError>, String) {
    let (mut ctx, buf) = Ctx::for_test(paths_of(r), r.port, "t");
    ctx.set_lines(LineReader::from_lines(&[] as &[&str]));
    let words = s(argv);
    let res = dispatch(&mut ctx, &words[0], &words[1..]).await;
    let out = buf.lock().unwrap().clone();
    (res, out)
}

fn presets() -> Vec<Value> {
    vec![json!({ "id": "keep_output_embd_q8", "label": "x", "overrides": ["output=Q8_0", "token_embd=Q8_0"] }), json!({ "id": "more_bits_sensitive", "label": "y", "overrides": ["attn_v=Q6_K", "ffn_down=Q6_K"] })]
}

fn items() -> Vec<Value> {
    vec![json!({ "name": "llama.imatrix.gguf" }), json!({ "name": "qwen-a.imatrix.gguf" }), json!({ "name": "qwen-b.imatrix.gguf" })]
}

// ------------------------------------------------------------------------------------------------ pure

#[test]
fn a_preset_is_resolved_by_its_id_and_an_unknown_one_lists_the_ids() {
    let v = collect_overrides(&presets(), &["keep_output_embd_q8"], &[]).unwrap();
    assert_eq!(v, vec!["output=Q8_0", "token_embd=Q8_0"], "the preset gives the strings the server listed");
    // presets first, then the lines of --tensor-type, nothing twice
    let v = collect_overrides(&presets(), &["keep_output_embd_q8", "more_bits_sensitive"], &["output=Q8_0", "name:blk.0.ffn_down=Q5_K"]).unwrap();
    assert_eq!(v, vec!["output=Q8_0", "token_embd=Q8_0", "attn_v=Q6_K", "ffn_down=Q6_K", "name:blk.0.ffn_down=Q5_K"]);
    let e = collect_overrides(&presets(), &["nope"], &[]).unwrap_err();
    assert_eq!(e.code, 2);
    assert!(e.msg.contains("nope") && e.msg.contains("keep_output_embd_q8") && e.msg.contains("more_bits_sensitive"), "{}", e.msg);
}

#[test]
fn a_tensor_type_needs_both_sides() {
    for bad in ["output", "=Q8_0", "output=", " = "] {
        let e = collect_overrides(&[], &[], &[bad]).unwrap_err();
        assert_eq!(e.code, 2, "{bad}");
        assert!(e.msg.contains("target=TYPE"), "{bad}: {}", e.msg);
    }
    assert_eq!(collect_overrides(&[], &[], &[" output = Q8_0 "]).unwrap(), vec!["output=Q8_0"], "blanks around the sides are dropped");
}

#[test]
fn an_importance_matrix_is_picked_by_name_or_a_unique_start() {
    assert_eq!(pick_imatrix(&items(), "llama.imatrix.gguf").unwrap(), "llama.imatrix.gguf");
    assert_eq!(pick_imatrix(&items(), "llama").unwrap(), "llama.imatrix.gguf");
    let amb = pick_imatrix(&items(), "qwen").unwrap_err();
    assert_eq!(amb.code, 2, "two matrices start with qwen");
    assert!(amb.msg.contains("qwen-a") && amb.msg.contains("qwen-b"));
    assert_eq!(pick_imatrix(&items(), "qwen-b").unwrap(), "qwen-b.imatrix.gguf");
    assert_eq!(pick_imatrix(&items(), "zzz").unwrap_err().code, 4);
    assert_eq!(pick_imatrix(&items(), "  ").unwrap_err().code, 2);
}

#[test]
fn the_estimate_table_shows_bits_and_the_effect_of_the_options() {
    let t = |ty: &str, bytes: u64| json!({ "type": ty, "bits": "about 4.8 bits", "output_bytes": bytes, "fits": true, "warnings": [] });
    let base = json!({ "input_bytes": 2_000_000_000u64, "types": [t("Q4_K_M", 600_000_000), t("Q8_0", 1_000_000_000)] });
    let with = json!({ "input_bytes": 2_000_000_000u64, "types": [t("Q4_K_M", 700_000_000), t("Q8_0", 1_000_000_000)] });
    let plain = estimate_table(&base, None);
    assert!(plain.contains("BITS") && plain.contains("about 4.8 bits") && plain.contains("600 MB") && plain.contains("1.00 GB"), "{plain}");
    assert!(!plain.contains("WITHOUT"));
    let both = estimate_table(&base, Some(&with));
    assert!(both.contains("WITHOUT") && both.contains("WITH OPTIONS"), "{both}");
    let q4 = both.lines().find(|l| l.starts_with("Q4_K_M")).unwrap();
    let (i, j) = (q4.find("700 MB").expect("the size with the options"), q4.find("600 MB").expect("the size without"));
    assert!(i < j, "the size with the options comes first: {q4}");
}

#[test]
fn the_provenance_of_a_model_is_one_readable_line() {
    let q = json!({ "by": "Buriti 0.9.0", "from": "m-f16.gguf", "qtype": "Q4_K_M", "imatrix": "m.imatrix.gguf", "overrides": "output=Q8_0,token_embd=Q8_0", "requantized": false });
    assert_eq!(provenance_text(&q).unwrap(), "Q4_K_M from m-f16.gguf; importance matrix m.imatrix.gguf; output=Q8_0, token_embd=Q8_0");
    let plain = json!({ "from": "a.gguf", "qtype": "Q8_0", "imatrix": "", "overrides": "", "requantized": true });
    assert_eq!(provenance_text(&plain).unwrap(), "Q8_0 from a.gguf; made from an already quantized model");
    assert!(provenance_text(&Value::Null).is_none());
}

#[test]
fn the_flags_can_be_repeated_and_the_new_command_is_documented() {
    let c = registry::find("quantize").unwrap();
    let a = parse(c, &s(&["m.gguf", "Q4_K_M", "--tensor-type", "output=Q8_0", "--tensor-type=token_embd=Q8_0", "--preset", "p1", "--imatrix", "x"])).unwrap();
    assert_eq!(a.all("tensor-type"), vec!["output=Q8_0", "token_embd=Q8_0"]);
    assert_eq!(a.all("preset"), vec!["p1"]);
    assert_eq!((a.get("imatrix"), a.pos.len()), (Some("x"), 2));
    assert!(a.all("nothing").is_empty());
    let i = registry::find("imatrix").expect("imatrix is in the registry");
    let a = parse(i, &s(&["list"])).unwrap();
    assert_eq!(a.pos, vec!["list"]);
    assert!(parse(i, &s(&["m", "--chunks", "5", "--ctx", "256", "--text", "a.txt"])).is_ok());
    assert!(parse(i, &s(&["m", "--nothing"])).is_err(), "an unknown option is refused");
}

// ------------------------------------------------------------------------------------------------ against the server

#[tokio::test]
async fn estimate_with_options_json_has_the_default_size_beside_the_new_one() {
    let r = rig(0).await;
    r.small("tiny.gguf");
    let (res, out) = cmd(&r, &["quantize", "tiny.gguf", "--estimate", "--json"]).await;
    res.unwrap();
    let plain: Value = serde_json::from_str(out.trim()).unwrap();
    assert!(plain["types"][0]["bits"].is_string() && plain["presets"].is_array());
    let (res, out) = cmd(&r, &["quantize", "tiny.gguf", "--estimate", "--json", "--tensor-type", "output=Q8_0", "--tensor-type", "token_embd=Q8_0"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    let get = |v: &Value, ty: &str, key: &str| v["types"].as_array().unwrap().iter().find(|t| t["type"] == ty).unwrap()[key].as_u64().unwrap();
    assert_eq!(get(&v, "Q4_K_M", "default_output_bytes"), get(&plain, "Q4_K_M", "output_bytes"));
    assert!(get(&v, "Q4_K_M", "output_bytes") > get(&v, "Q4_K_M", "default_output_bytes"), "the estimate follows the options");
    // the human table has the two columns
    let (res, out) = cmd(&r, &["quantize", "tiny.gguf", "--estimate", "--preset", "keep_output_embd_q8"]).await;
    res.unwrap();
    assert!(out.contains("WITHOUT") && out.contains("With: output=Q8_0, token_embd=Q8_0"), "{out}");
    // an unknown preset is a usage error and nothing was converted
    let (res, _) = cmd(&r, &["quantize", "tiny.gguf", "Q4_K_M", "--preset", "nope"]).await;
    assert_eq!(res.unwrap_err().code, 2);
    assert_eq!(r.files(), vec!["tiny.gguf"]);
}

#[tokio::test]
async fn a_conversion_from_the_command_line_carries_the_choices() {
    let r = rig(0).await;
    r.small("tiny.gguf");
    let (res, out) = cmd(&r, &["quantize", "tiny.gguf", "Q4_K_M", "--tensor-type", "output=Q8_0", "--tensor-type", "token_embd=Q8_0"]).await;
    res.unwrap();
    assert!(out.contains("Done: tiny-Q4_K_M.gguf"), "{out}");
    let g = Gguf::open(&r.models.join("tiny-Q4_K_M.gguf")).unwrap();
    assert!(Gguf::dtype_of(&g.tensors["output.weight"]).unwrap() == Dtype::Q8_0, "the first --tensor-type reached the file");
    assert!(Gguf::dtype_of(&g.tensors["token_embd.weight"]).unwrap() == Dtype::Q8_0, "the second one too");
    drop(g);
    // a preset
    let (res, out) = cmd(&r, &["quantize", "tiny.gguf", "Q5_0", "--preset", "keep_output_embd_q8", "--json"]).await;
    res.unwrap();
    let last: Value = serde_json::from_str(out.lines().last().unwrap()).unwrap();
    assert_eq!((last["status"].as_str(), last["output"].as_str()), (Some("done"), Some("tiny-Q5_0.gguf")), "{out}");
    let g = Gguf::open(&r.models.join("tiny-Q5_0.gguf")).unwrap();
    assert!(Gguf::dtype_of(&g.tensors["output.weight"]).unwrap() == Dtype::Q8_0, "the preset reached the file");
    drop(g);
    // show names the way it was made
    let (res, out) = cmd(&r, &["show", "tiny-Q4_K_M.gguf"]).await;
    res.unwrap();
    assert!(out.contains("quantized") && out.contains("Q4_K_M from tiny.gguf") && out.contains("output=Q8_0"), "{out}");
    let (res, out) = cmd(&r, &["show", "tiny.gguf"]).await;
    res.unwrap();
    assert!(!out.contains("quantized"), "the source is not marked: {out}");
}

#[tokio::test]
async fn imatrix_list_delete_and_the_checks_before_a_job() {
    let r = rig(0).await;
    r.small("tiny.gguf");
    let paths = paths_of(&r);
    let (res, out) = cmd(&r, &["imatrix", "list"]).await;
    res.unwrap();
    assert!(out.contains("No importance matrices yet"), "{out}");
    std::fs::create_dir_all(crate::imatrix::dir(&paths)).unwrap();
    let file = crate::imatrix::dir(&paths).join("tiny.imatrix.gguf");
    let mut entries = HashMap::new();
    entries.insert("output.weight".to_string(), qim::Entry { sums: vec![1.0; 256], counts: vec![1] });
    qim::write_gguf(&file, &qim::Imatrix { entries, chunks: 3, dataset: "t".into() }).unwrap();
    let (res, out) = cmd(&r, &["imatrix", "list", "--json"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["items"][0]["name"], "tiny.imatrix.gguf", "{out}");
    let (res, out) = cmd(&r, &["imatrix", "list"]).await;
    res.unwrap();
    assert!(out.contains("NAME") && out.contains("tiny.imatrix.gguf"), "{out}");
    // quantizing with a name that is not there is refused with the way to see the names
    let (res, _) = cmd(&r, &["quantize", "tiny.gguf", "Q4_K_M", "--imatrix", "nothing"]).await;
    assert_eq!(res.unwrap_err().code, 4);
    assert_eq!(r.files(), vec!["tiny.gguf"]);
    // numbers and files are checked before anything starts
    for argv in [vec!["imatrix", "tiny.gguf", "--chunks", "0"], vec!["imatrix", "tiny.gguf", "--chunks", "401"], vec!["imatrix", "tiny.gguf", "--ctx", "10"], vec!["imatrix", "tiny.gguf", "--ctx", "4096"]] {
        assert_eq!(cmd(&r, &argv).await.0.unwrap_err().code, 2, "{argv:?}");
    }
    assert_eq!(cmd(&r, &["imatrix", "tiny.gguf", "--text", "missing-file.txt"]).await.0.unwrap_err().code, 4);
    // delete: needs the name; --yes skips the question
    assert_eq!(cmd(&r, &["imatrix", "delete"]).await.0.unwrap_err().code, 2);
    assert_eq!(cmd(&r, &["imatrix", "delete", "nothing", "--yes"]).await.0.unwrap_err().code, 4);
    assert!(file.exists());
    let (res, out) = cmd(&r, &["imatrix", "delete", "tiny", "--yes"]).await;
    res.unwrap();
    assert!(out.contains("Deleted: tiny.imatrix.gguf"), "{out}");
    assert!(!file.exists());
}
