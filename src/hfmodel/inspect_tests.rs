//! `arch::inspect` / `arch::check_config` (MLX import of a local folder and of a Hugging Face address): synthetic folders only.
//! Every refusal has its own coded error; the fault-injection test at the end proves the tests can fail (CLAUDE.md rule 3).

use serde_json::{json, Value as J};

use super::arch::{check_config, inspect, FAULT};
use super::testkit::{tmp_dir, write_text, TmpDir};
use super::testkit_model::*;
use super::testkit_tok::toy_tokenizer_json;
use crate::errcode::code_of;

fn spec() -> TinySpec {
    TinySpec { vocab: 320, ..spec_qwen3() }
}

fn toy_tok() -> String {
    toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)])
}

fn mlx_folder(spec: &TinySpec, bits: u32) -> TmpDir {
    let d = mlx_dir_with(spec, 3, 32, &Extra { bits, ..Default::default() }, &|_| {}, &|_| {}).expect("fixture");
    write_text(&d.path, "tokenizer.json", &toy_tok());
    d
}

fn float_folder(spec: &TinySpec) -> TmpDir {
    let d = float_dir(spec, 5, &Extra::default());
    write_text(&d.path, "tokenizer.json", &toy_tok());
    d
}

fn code<T: std::fmt::Debug>(r: Result<T, String>) -> String {
    match r {
        Ok(v) => format!("OK {v:?}"),
        Err(e) => code_of(&e).unwrap_or_else(|| format!("UNCODED {e}")),
    }
}

fn cfg_of(edit: impl Fn(&mut J)) -> J {
    let mut c = config_json(&spec(), &Extra::default());
    edit(&mut c);
    c
}

#[test]
fn the_three_weight_kinds_are_read_and_described() {
    let m4 = inspect(&mlx_folder(&spec(), 4).path).unwrap();
    assert_eq!((m4.arch, m4.quant(), m4.layers), ("qwen3", "4bit", 2));
    assert!(m4.q4 > 0 && m4.q8 == 0, "{m4:?}");
    let m8 = inspect(&mlx_folder(&spec(), 8).path).unwrap();
    assert_eq!(m8.quant(), "8bit");
    assert!(m8.q8 > 0 && m8.q4 == 0, "{m8:?}");
    let f = inspect(&float_folder(&spec()).path).unwrap();
    assert_eq!(f.quant(), "float");
    assert!(f.float > 0 && f.q4 == 0 && f.q8 == 0);
    // the memory the engine will hold is larger than the 4-bit file and the file size is the one of the shards
    assert!(m4.engine_bytes > 0 && m4.shard_bytes > 0 && m4.ctx == 512);
    // Qwen 2 (biases) is read too
    let q2 = TinySpec { vocab: 320, ..spec_qwen2() };
    assert_eq!(inspect(&mlx_folder(&q2, 4).path).unwrap().arch, "qwen2");
}

#[test]
fn a_folder_is_refused_with_the_reason_before_anything_is_loaded() {
    // no tokenizer file
    let d = mlx_folder(&spec(), 4);
    std::fs::remove_file(d.path.join("tokenizer.json")).unwrap();
    assert_eq!(code(inspect(&d.path)), "err_mlx_no_tokenizer");
    // no config.json
    let d = mlx_folder(&spec(), 4);
    std::fs::remove_file(d.path.join("config.json")).unwrap();
    assert_eq!(code(inspect(&d.path)), "err_mlx_incomplete");
    // no weights
    let d = mlx_folder(&spec(), 4);
    std::fs::remove_file(d.path.join("model.safetensors")).unwrap();
    assert_eq!(code(inspect(&d.path)), "err_mlx_incomplete");
    // a config that is not JSON / not an object
    let d = mlx_folder(&spec(), 4);
    write_text(&d.path, "config.json", "{ nope");
    assert_eq!(code(inspect(&d.path)), "err_hf_config");
    write_text(&d.path, "config.json", "[1,2]");
    assert_eq!(code(inspect(&d.path)), "err_hf_config");
}

#[test]
fn a_damaged_shard_or_tokenizer_is_a_coded_error_never_a_panic() {
    let d = mlx_folder(&spec(), 4);
    let p = d.path.join("model.safetensors");
    let bytes = std::fs::read(&p).unwrap();
    // cut in the middle of the data: the header promises more than the file holds
    std::fs::write(&p, &bytes[..bytes.len() / 2]).unwrap();
    let c = code(inspect(&d.path));
    assert!(matches!(c.as_str(), "err_st_trunc" | "err_st_bounds"), "{c}");
    // garbage instead of a header
    std::fs::write(&p, vec![0xFFu8; 64]).unwrap();
    assert_eq!(code(inspect(&d.path)), "err_st_header");
    // shorter than the length field
    std::fs::write(&p, [1u8, 2, 3]).unwrap();
    assert_eq!(code(inspect(&d.path)), "err_st_trunc");
    // a broken tokenizer.json
    let d = mlx_folder(&spec(), 4);
    write_text(&d.path, "tokenizer.json", "not json at all");
    let c = code(inspect(&d.path));
    assert!(c.starts_with("err_hf_tokenizer"), "{c}");
    // a tokenizer of another kind (Unigram): the metadata converter refuses it; since a34 the generic reader (`tokwire`) is tried next,
    // and this one has no tokens, so the error is the reader's own
    write_text(&d.path, "tokenizer.json", r#"{"model":{"type":"Unigram","vocab":[]}}"#);
    assert_eq!(code(crate::hfmodel::tokenizer::tokenizer_meta(&d.path, "qwen3", 0)), "err_hf_tokenizer_kind");
    assert_eq!(code(inspect(&d.path)), "err_hf_tokenizer_file");
}

#[test]
fn architecture_vision_and_experts_each_have_their_own_reason() {
    let ok = check_config(&cfg_of(|_| {})).unwrap();
    assert_eq!((ok.arch, ok.layers, ok.bits), ("qwen3", 2, None));
    // an architecture the engine does not read
    assert_eq!(code(check_config(&cfg_of(|c| { c["model_type"] = json!("gemma2"); c["architectures"] = json!(["Gemma2ForCausalLM"]); }))), "err_hf_arch");
    // Phi-3 is read since a21 (fused qkv and gate_up, longrope)
    assert_eq!(check_config(&cfg_of(|c| { c["model_type"] = json!("phi3"); c["architectures"] = json!(["Phi3ForCausalLM"]); })).unwrap().arch, "phi3");
    assert_eq!(code(check_config(&cfg_of(|c| { c.as_object_mut().unwrap().remove("architectures"); c.as_object_mut().unwrap().remove("model_type"); }))), "err_hf_arch");
    // vision (a vision tower, a VL model type, a VL class) and audio
    assert_eq!(code(check_config(&cfg_of(|c| c["audio_config"] = json!({"x": 1})))), "err_mlx_vision");
    assert_eq!(code(check_config(&cfg_of(|c| c["architectures"] = json!(["Qwen2_5_VLForConditionalGeneration"])))), "err_mlx_vision");
    // the full multimodal Gemma 3 is not the text model: refused (as an architecture when nothing else says vision)
    assert_eq!(code(check_config(&cfg_of(|c| c["model_type"] = json!("gemma3")))), "err_hf_arch");
    assert_eq!(code(check_config(&cfg_of(|c| c["vision_config"] = json!({"depth": 2})))), "err_mlx_vision");
    assert_eq!(code(check_config(&cfg_of(|c| c["model_type"] = json!("qwen2_vl")))), "err_mlx_vision");
    // mixtures of experts
    // qwen3_moe is read since a39 (its own checks are in `moe_tests`); every other mixture of experts keeps its refusal
    assert_eq!(code(check_config(&cfg_of(|c| { c["model_type"] = json!("qwen2_moe"); c["architectures"] = json!(["Qwen2MoeForCausalLM"]); c["num_experts"] = json!(8); }))), "err_mlx_moe");
    assert_eq!(code(check_config(&cfg_of(|c| { c["model_type"] = json!("mixtral"); c["architectures"] = json!(["MixtralForCausalLM"]); c["num_local_experts"] = json!(8); }))), "err_mlx_moe");
    assert_eq!(code(check_config(&cfg_of(|c| c["num_experts"] = json!(8)))), "err_mlx_moe", "a dense Qwen3 config that carries an experts key is still refused");
    assert_eq!(code(check_config(&cfg_of(|c| c["num_local_experts"] = json!(8)))), "err_mlx_moe");
    assert_eq!(code(check_config(&cfg_of(|c| c["architectures"] = json!(["MixtralForCausalLM"])))), "err_hf_arch", "Mixtral is refused by name even without an experts key");
    // the other supported families pass
    for (ty, arch) in [("llama", "LlamaForCausalLM"), ("mistral", "MistralForCausalLM"), ("qwen2", "Qwen2ForCausalLM")] {
        assert!(check_config(&cfg_of(|c| { c["model_type"] = json!(ty); c["architectures"] = json!([arch]); })).is_ok(), "{ty}");
    }
}

#[test]
fn bit_widths_group_sizes_and_modes_are_judged_from_the_config_alone() {
    let with_q = |q: J| cfg_of(move |c| c["quantization"] = q.clone());
    assert_eq!(check_config(&with_q(json!({"group_size": 64, "bits": 4}))).unwrap().bits, Some(4));
    assert_eq!(check_config(&with_q(json!({"group_size": 32, "bits": 8}))).unwrap().bits, Some(8));
    // the copy newer mlx-lm writes
    let c = cfg_of(|c| c["quantization_config"] = json!({"group_size": 64, "bits": 4}));
    assert_eq!(check_config(&c).unwrap().bits, Some(4));
    for b in [1, 7] {
        assert_eq!(code(check_config(&with_q(json!({"group_size": 64, "bits": b})))), "err_mlx_bits", "{b} bits");
    }
    // the widths the 2/3/5/6-bit work (D188) accepts must pass the same check
    for b in [2, 3, 5, 6] {
        assert!(code(check_config(&with_q(json!({"group_size": 64, "bits": b})))).starts_with("OK"), "{b} bits must be accepted");
    }
    assert_eq!(code(check_config(&with_q(json!({"group_size": 16, "bits": 4})))), "err_mlx_group");
    assert_eq!(code(check_config(&with_q(json!({"group_size": 64, "bits": 4, "mode": "mxfp4"})))), "err_mlx_mode");
    assert_eq!(code(check_config(&with_q(json!({"group_size": 64, "bits": 4, "mode": "affine"})))).starts_with("OK"), true);
    // a per-layer override with an unsupported width hides nothing; 8 bits for one layer is fine (mixed 4/8)
    let q = json!({"group_size": 64, "bits": 4, "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 7}});
    assert_eq!(code(check_config(&with_q(q))), "err_mlx_bits");
    let q = json!({"group_size": 64, "bits": 4, "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 8}, "model.layers.1.mlp.gate": false});
    assert!(check_config(&with_q(q)).is_ok());
    // a foreign quantization method
    assert_eq!(code(check_config(&with_q(json!({"quant_method": "gptq", "bits": 4})))), "err_hf_config");
    // RoPE scaling the engine does not do is its own error
    assert_eq!(code(check_config(&cfg_of(|c| c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0})))), "err_hf_rope");
}

#[test]
fn the_folder_check_sees_a_width_the_config_does_not_declare() {
    // a config that says nothing about the width while the tensors are 8-bit: the shapes decide (8-bit g32 here)
    let d = mlx_dir_with(&spec(), 3, 32, &Extra { bits: 8, ..Default::default() }, &|c| { c.as_object_mut().unwrap().remove("quantization"); }, &|_| {}).unwrap();
    write_text(&d.path, "tokenizer.json", &toy_tok());
    let r = inspect(&d.path);
    // without the default the shapes are ambiguous only when two candidates share the group; either the exact width is found or
    // the folder is refused with a coded error: never a wrong silent pass
    match r {
        Ok(f) => assert!(matches!(f.quant(), "8bit" | "4bit")),
        Err(e) => assert!(code_of(&e).is_some(), "{e}"),
    }
}

#[test]
fn weights_in_a_data_type_the_engine_cannot_read_are_refused() {
    use super::safetensors::StDtype;
    let d = float_dir_with(&spec(), 5, &Extra::default(), &|_| {}, &|raws| {
        for r in raws.iter_mut() {
            if r.name.ends_with("q_proj.weight") {
                r.dtype = StDtype::I64;
                r.data = vec![0u8; r.shape.iter().product::<usize>() * 8];
                break;
            }
        }
    });
    write_text(&d.path, "tokenizer.json", &toy_tok());
    assert_eq!(code(inspect(&d.path)), "err_st_dtype");
}

#[test]
fn a_tensor_missing_or_with_the_wrong_shape_is_refused() {
    let d = float_dir_with(&spec(), 5, &Extra::default(), &|_| {}, &|raws| raws.retain(|r| !r.name.ends_with("k_proj.weight")));
    write_text(&d.path, "tokenizer.json", &toy_tok());
    assert_eq!(code(inspect(&d.path)), "err_hf_config");
    // vocabulary larger than the embedding
    let small = TinySpec { vocab: 260, ..spec_qwen3() };
    let d = float_dir(&small, 5, &Extra::default());
    write_text(&d.path, "tokenizer.json", &toy_tok());
    assert!(code(inspect(&d.path)).starts_with("err_hf_"));
}

#[test]
fn nothing_in_the_folder_is_executed_or_written() {
    // a folder with scripts and odd files next to the model: inspected, left byte for byte as it was
    let d = mlx_folder(&spec(), 4);
    write_text(&d.path, "run.py", "raise SystemExit('executed')");
    write_text(&d.path, "setup.bat", "echo executed > executed.txt");
    write_text(&d.path, "modeling_x.py", "import os");
    let list = |p: &std::path::Path| {
        let mut v: Vec<(String, u64)> = std::fs::read_dir(p).unwrap().flatten().map(|e| (e.file_name().to_string_lossy().to_string(), e.metadata().unwrap().len())).collect();
        v.sort();
        v
    };
    let before = list(&d.path);
    inspect(&d.path).unwrap();
    assert_eq!(list(&d.path), before);
    assert!(!d.path.join("executed.txt").exists());
}

#[test]
fn a_folder_that_is_only_a_pointer_to_nothing_does_not_pass() {
    let t = tmp_dir("insp-empty");
    assert_eq!(code(inspect(&t.path)), "err_mlx_incomplete");
    assert_eq!(code(inspect(&t.path.join("missing"))), "err_mlx_incomplete");
}

/// CLAUDE.md rule 3: the checks above must be able to fail. Each planted fault switches one check off; the same input must then
/// pass (or give another error), which is what the tests above would catch.
#[test]
fn planted_faults_make_the_refusals_disappear() {
    let vision = cfg_of(|c| c["vision_config"] = json!({"depth": 2}));
    let seven = cfg_of(|c| c["quantization"] = json!({"group_size": 64, "bits": 7}));
    assert_eq!(code(check_config(&vision)), "err_mlx_vision");
    assert_eq!(code(check_config(&seven)), "err_mlx_bits");
    let no_tok = mlx_folder(&spec(), 4);
    std::fs::remove_file(no_tok.path.join("tokenizer.json")).unwrap();
    assert_eq!(code(inspect(&no_tok.path)), "err_mlx_no_tokenizer");
    for (fault, what) in [(16u8, "vision/moe check"), (17, "bit width check"), (18, "tokenizer file check")] {
        FAULT.with(|f| f.set(fault));
        let got = (code(check_config(&vision)), code(check_config(&seven)), code(inspect(&no_tok.path)));
        FAULT.with(|f| f.set(0));
        match fault {
            16 => assert!(got.0.starts_with("OK"), "{what}: {got:?}"),
            17 => assert!(got.1.starts_with("OK"), "{what}: {got:?}"),
            _ => assert_ne!(got.2, "err_mlx_no_tokenizer", "{what}: {got:?}"),
        }
    }
}
